# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact per-layer q / k / v transforms for Jet-QSparse (``transform_file``; accuracy option F2).

TRANSFORM FILE FORMAT (``torch.save``; the contract with the offline screen): ::

    {"attn_layers": [layer_idx, ...],                 # the model's attention layers, in order
     "per_layer": {ordinal: {"mu": f32 [KV, D] or None, "s": f32 [KV, D] or None,
                             "hadamard_seed": int or None, "rotate_v": bool,
                             # optional (global_scale="tensor"): calibrated amax of k' / v' per KV head
                             "k_amax": f32 [KV], "v_amax": f32 [KV]}},
     "notes": str}

``ordinal`` indexes ``attn_layers`` (int or str keys). Per layer, with ``H`` the randomized Hadamard matrix of the
seed (``hadamard_matrix``):

    k' = H((k - mu) / s)       per KV head (that head's mu and s)
    q' = H(q * s)              every query head with its KV group's s
    v' = H v,  o = H^T o'      when rotate_v

``H = W diag(signs)``: ``W`` the orthonormal Sylvester-Walsh-Hadamard matrix of size D in natural order
(``W[i, j] = (-1)^popcount(i & j) / sqrt(D)``, i.e. ``W_1 = [1]``, ``W_2n = [[W_n, W_n], [W_n, -W_n]]``, divided by
sqrt(D)), ``signs = 2 * torch.randint(0, 2, (D,), generator=torch.Generator().manual_seed(seed)) - 1`` (CPU
generator) -- the convention of the offline screen that writes transform files (not published);
``hadamard_seed=None`` means ``H = I``. In real arithmetic
the transform is exact: ``q' . k' = q . k - q . mu`` (H orthonormal) and ``q . mu`` is the same for every key of a
query, so the softmax, the tau rule and the top-N selection are unchanged, and ``o' = sum p v' = H o``. Only the
quantisation sees different values.

It is applied outside every kernel: one Triton pass per tensor (``_jqs_xform_kernel``: the affine part in fp32, the
signs, a radix-2 fast Walsh-Hadamard transform in registers, the 1/sqrt(D) scale) writes f32 q' / k' / v', which
every consumer then reads -- the K / V pack into the pool, the query packs of the scan and of the
NVFP4 QK, the full-precision query of ``q_precision="full"``, native and FMHA prefill, on both decode kernel families
-- and the attention output (written in f32) is rotated back into the layer's output before the output gate. The
TensorRT-LLM integration serves only the MEAN-ONLY transform (``key_mean_file``), which the K store kernel applies,
and refuses the others.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

#: the transform kernel's modes
MODE_K, MODE_Q, MODE_V, MODE_O = 0, 1, 2, 3
_ROWS = 16
_FILES: dict = {}


# --------------------------------------------------------------------------------------------
# the matrix (definition; tests and the screen use it, the engine uses the fast transform)
# --------------------------------------------------------------------------------------------
def hadamard_signs(seed: int, d: int) -> torch.Tensor:
    """The random signs of ``H``: ``2 * randint(0, 2, (d,)) - 1`` from ``torch.Generator().manual_seed(seed)`` (CPU),
    f32 -- the offline screen's convention."""
    g = torch.Generator().manual_seed(int(seed))
    return (torch.randint(0, 2, (d,), generator=g) * 2 - 1).to(torch.float32)


def walsh_hadamard(d: int, dtype=torch.float64) -> torch.Tensor:
    """The orthonormal Sylvester-Walsh-Hadamard matrix of size ``d`` (a power of two), natural order."""
    if d <= 0 or d & (d - 1):
        raise ValueError(f"the Walsh-Hadamard transform needs a power-of-two size, got {d}")
    i = torch.arange(d)
    x = i[:, None] & i[None, :]
    par = torch.zeros_like(x)
    while bool(x.any()):
        par ^= x & 1
        x = x >> 1
    return (1 - 2 * par).to(dtype) / math.sqrt(d)


def hadamard_matrix(seed: Optional[int], d: int, dtype=torch.float64) -> torch.Tensor:
    """``H = W diag(signs(seed))`` (orthonormal), or the identity for ``seed=None``."""
    if seed is None:
        return torch.eye(d, dtype=dtype)
    return walsh_hadamard(d, dtype) * hadamard_signs(seed, d).to(dtype)[None, :]


def reference_transform(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mu: Optional[torch.Tensor],
                        s: Optional[torch.Tensor], seed: Optional[int], rotate_v: bool):
    """float64 definition: ``q [N, H, D]``, ``k / v [N, KV, D]`` -> ``(q', k', v')``."""
    d = q.shape[-1]
    kv = k.shape[1]
    g = q.shape[1] // kv
    hm = hadamard_matrix(seed, d).to(q.device)
    qd, kd, vd = q.double(), k.double(), v.double()
    if mu is not None:
        kd = kd - mu.double().to(q.device)[None]
    if s is not None:
        sd = s.double().to(q.device)
        kd = kd / sd[None]
        qd = qd * sd.repeat_interleave(g, 0)[None]
    return qd @ hm.T, kd @ hm.T, (vd @ hm.T if rotate_v else vd)


def reference_inverse_output(o_t: torch.Tensor, seed: Optional[int]) -> torch.Tensor:
    """float64 ``o = H^T o'`` of ``o_t [N, H, D]``."""
    return o_t.double() @ hadamard_matrix(seed, o_t.shape[-1]).to(o_t.device)


# --------------------------------------------------------------------------------------------
# the fast transform
# --------------------------------------------------------------------------------------------
@triton.jit
def _wht_rows(x, R: tl.constexpr, D: tl.constexpr, LOG2D: tl.constexpr):
    """Unnormalised Sylvester-Walsh-Hadamard transform (natural order) of each row of ``x [R, D]``: ``log2(D)``
    radix-2 stages, each pairing element ``j`` with ``j + D/2`` and writing the sum to ``2j`` and the difference to
    ``2j + 1`` -- H2 on the top index bit, then that bit rotated to the bottom; after ``log2(D)`` stages every bit has
    had its H2 once and is back in place, which is ``H2 (x) ... (x) H2`` (one fp32 add per element per stage)."""
    for _ in tl.static_range(LOG2D):
        y = tl.permute(tl.reshape(x, (R, 2, D // 2)), (0, 2, 1))  # [R, D/2, 2]: (x[j], x[j + D/2])
        a, b = tl.split(y)
        x = tl.reshape(tl.join(a + b, a - b), (R, D))
    return x


@triton.jit
def _xf_kv_rows(x, role, mu_ptr, s_ptr, sg_ptr, c, R: tl.constexpr, D: tl.constexpr, LOG2D: tl.constexpr,
                INV_SQRT_D: tl.constexpr, HAS_MU: tl.constexpr, HAS_S: tl.constexpr, ROT_K: tl.constexpr,
                ROT_V: tl.constexpr):
    """The K / V half of the transform on fp32 rows ``x [R, D]`` of KV head ``c``, FUSED into a store kernel: role 0
    (K) ``H((x - mu) / s)``, role 1 (V) ``H x`` (``ROT_V``) -- ``_jqs_xform_kernel``'s operations in its order (the same
    fp32 results: a transform pass then the store, or the store alone, write the same bytes)."""
    d = tl.arange(0, D)
    if role == 0:
        if HAS_MU:
            x = x - tl.load(mu_ptr + c * D + d)[None, :]
        if HAS_S:
            x = tl.math.div_rn(x, tl.load(s_ptr + c * D + d)[None, :] + tl.zeros_like(x))
        if ROT_K:
            x = x * tl.load(sg_ptr + d)[None, :]
            x = _wht_rows(x, R, D, LOG2D) * INV_SQRT_D
    else:
        if ROT_V:
            x = x * tl.load(sg_ptr + d)[None, :]
            x = _wht_rows(x, R, D, LOG2D) * INV_SQRT_D
    return x


@triton.jit
def _rot_back_row(o, sg_ptr, D: tl.constexpr, LOG2D: tl.constexpr, INV_SQRT_D: tl.constexpr):
    """``o = H^T o'`` of one fp32 row ``o [D]`` inside a merge kernel: ``_jqs_xform_kernel``'s MODE_O operations in its
    order (the radix-2 transform, the 1/sqrt(D) scale, then the signs: the values of the separate pass)."""
    x = _wht_rows(tl.reshape(o, (1, D)), 1, D, LOG2D) * INV_SQRT_D
    return tl.reshape(x, (D,)) * tl.load(sg_ptr + tl.arange(0, D))


@triton.jit
def _jqs_xform_kernel(
    x_ptr,  # [N, NH, D] (row / head strides free, unit stride over D)
    y_ptr,  # [N, NH, D] (any float dtype)
    mu_ptr,  # [KV, D] f32 (HAS_MU)
    s_ptr,  # [KV, D] f32 (HAS_S)
    sg_ptr,  # [D] f32 signs (ROT)
    N,
    stride_x_n,
    stride_x_h,
    stride_y_n,
    stride_y_h,
    GROUP: tl.constexpr,  # query heads per KV head (MODE_Q), else 1
    D: tl.constexpr,
    LOG2D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    MODE: tl.constexpr,
    HAS_MU: tl.constexpr,
    HAS_S: tl.constexpr,
    ROT: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
):
    """One head, ``BLOCK_R`` rows: K ``H((x - mu) / s)``, Q ``H(x * s)``, V ``H x``, O ``H^T x = signs * (W x)``."""
    pid = tl.program_id(0)
    h = tl.program_id(1)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = rows < N
    d = tl.arange(0, D)
    r64 = rows.to(tl.int64)
    x = tl.load(x_ptr + r64[:, None] * stride_x_n + h * stride_x_h + d[None, :], mask=rm[:, None],
                other=0.0).to(tl.float32)
    c = h // GROUP
    if MODE == 0:
        if HAS_MU:
            x = x - tl.load(mu_ptr + c * D + d)[None, :]
        if HAS_S:
            x = tl.math.div_rn(x, tl.load(s_ptr + c * D + d)[None, :] + tl.zeros_like(x))
    if MODE == 1:
        if HAS_S:
            x = x * tl.load(s_ptr + c * D + d)[None, :]
    if ROT:
        if MODE != 3:
            x = x * tl.load(sg_ptr + d)[None, :]
        x = _wht_rows(x, BLOCK_R, D, LOG2D) * INV_SQRT_D
        if MODE == 3:
            x = x * tl.load(sg_ptr + d)[None, :]
    tl.store(y_ptr + r64[:, None] * stride_y_n + h * stride_y_h + d[None, :], x.to(y_ptr.dtype.element_ty),
             mask=rm[:, None])


class JQSLayerTransform:
    """One attention layer's transform on ``device`` (f32 ``mu`` / ``s`` ``[KV, D]``, ``signs [D]``), built once at
    the layer's first forward (stable addresses under CUDA graphs)."""

    def __init__(self, *, head_dim: int, num_kv_heads: int, device, mu: Optional[torch.Tensor] = None,
                 s: Optional[torch.Tensor] = None, seed: Optional[int] = None, rotate_v: bool = False,
                 k_amax: Optional[torch.Tensor] = None, v_amax: Optional[torch.Tensor] = None, ordinal: int = -1):
        d, kv = int(head_dim), int(num_kv_heads)
        self.d, self.kv, self.ordinal = d, kv, ordinal
        self.device = torch.device(device)
        self._dummy_t = None
        if seed is not None and (d & (d - 1)):
            raise ValueError(f"Jet-QSparse transform: the Hadamard rotation needs a power-of-two head_dim, got {d}")

        def dev(x, name, shape):
            if x is None:
                return None
            x = torch.as_tensor(x).to(torch.float32)
            if tuple(x.shape) != shape:
                raise ValueError(f"Jet-QSparse transform layer {ordinal}: {name} has shape {tuple(x.shape)}, "
                                 f"expected {shape}")
            if not bool(torch.isfinite(x).all()):
                raise ValueError(f"Jet-QSparse transform layer {ordinal}: {name} has non-finite values")
            return x.to(device).contiguous()

        self.mu = dev(mu, "mu", (kv, d))
        self.s = dev(s, "s", (kv, d))
        if self.s is not None and bool((self.s == 0).any()):
            raise ValueError(f"Jet-QSparse transform layer {ordinal}: s has zeros")
        self.seed = None if seed is None else int(seed)
        self.signs = None if self.seed is None else hadamard_signs(self.seed, d).to(device).contiguous()
        self.rotate_v = bool(rotate_v) and self.seed is not None
        self.k_amax = None if k_amax is None else torch.as_tensor(k_amax).to(torch.float32).reshape(-1).cpu()
        self.v_amax = None if v_amax is None else torch.as_tensor(v_amax).to(torch.float32).reshape(-1).cpu()
        for name, a in (("k_amax", self.k_amax), ("v_amax", self.v_amax)):
            if a is not None and (a.numel() != kv or not bool(torch.isfinite(a).all()) or bool((a < 0).any())):
                raise ValueError(f"Jet-QSparse transform layer {ordinal}: {name} must be {kv} finite values >= 0")
        self._log2d = int(round(math.log2(d))) if d > 0 else 0

    @property
    def transforms_q(self) -> bool:
        return self.s is not None or self.signs is not None

    @property
    def transforms_k(self) -> bool:
        return self.mu is not None or self.s is not None or self.signs is not None

    def describe(self) -> str:
        return (f"ordinal={self.ordinal} mu={'yes' if self.mu is not None else 'no'} "
                f"s={'yes' if self.s is not None else 'no'} hadamard_seed={self.seed} rotate_v={self.rotate_v}")

    def _apply(self, x: torch.Tensor, mode: int, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        n, nh, d = x.shape
        if d != self.d:
            raise ValueError(f"Jet-QSparse transform: head_dim {d} != {self.d}")
        if out is None:
            out = torch.empty((n, nh, d), dtype=torch.float32, device=x.device)
        if n == 0:
            return out
        if x.stride(-1) != 1:
            x = x.contiguous()
        group = nh // self.kv if mode == MODE_Q else 1
        if mode == MODE_Q and nh % self.kv:
            raise ValueError(f"Jet-QSparse transform: {nh} query heads are not a multiple of {self.kv} KV heads")
        if mode in (MODE_K, MODE_V) and nh != self.kv:
            raise ValueError(f"Jet-QSparse transform: {nh} KV heads != {self.kv}")
        has_mu = mode == MODE_K and self.mu is not None
        has_s = mode in (MODE_K, MODE_Q) and self.s is not None
        rot = self.signs is not None
        # rows per program: 1-4 for decode sizes (a 16-row program's latency dominates a decode step; the per-row
        # operations, hence the values, do not depend on the tile), the shipped 16 for long prefill chunks
        rows = 1 if n <= 16 else (2 if n <= 64 else (4 if n <= 256 else _ROWS))
        _jqs_xform_kernel[(triton.cdiv(n, rows), nh)](
            x, out, self.mu if has_mu else x, self.s if has_s else x, self.signs if rot else x, n,
            x.stride(0), x.stride(1), out.stride(0), out.stride(1),
            GROUP=max(group, 1), D=d, LOG2D=self._log2d, BLOCK_R=rows, MODE=mode, HAS_MU=has_mu, HAS_S=has_s,
            ROT=rot, INV_SQRT_D=1.0 / math.sqrt(d), num_warps=4)
        return out

    def forward_qkv(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        """``(q', k', v')``: f32 ``[N, *, D]`` for the transformed ones, the inputs themselves otherwise."""
        q2 = self._apply(q, MODE_Q) if self.transforms_q else q
        k2 = self._apply(k, MODE_K) if self.transforms_k else k
        v2 = self._apply(v, MODE_V) if self.rotate_v else v
        return q2, k2, v2

    def apply_q(self, q: torch.Tensor) -> torch.Tensor:
        """``q'`` (f32; one launch), or ``q`` itself when the transform leaves the query alone (no ``s``, no
        Hadamard: e.g. the mean-only transform)."""
        return self._apply(q, MODE_Q) if self.transforms_q else q

    def forward_kv(self, k: torch.Tensor, v: torch.Tensor):
        """``(k', v')`` as ``forward_qkv`` (what the fused store packs; diagnostics and tests)."""
        k2 = self._apply(k, MODE_K) if self.transforms_k else k
        v2 = self._apply(v, MODE_V) if self.rotate_v else v
        return k2, v2

    @property
    def mean_only(self) -> bool:
        """Only a key mean: the query, the value and the output are untouched (the K store subtracts it)."""
        return self.mu is not None and self.s is None and self.signs is None

    def _dummy(self) -> torch.Tensor:
        """A 1-element f32 tensor on the transform's device: the pointer of an absent operand (never read)."""
        if self._dummy_t is None:
            self._dummy_t = torch.zeros(1, dtype=torch.float32, device=self.device)
        return self._dummy_t

    def store_kernel_args(self) -> dict:
        """Keyword arguments of the K / V store kernels' FUSED transform (``XF``: ``kernels._jqs_pack_store_kernel``,
        ``bf16_blocks._bf16_store_kernel``; the operations of ``_xf_kv_rows`` == ``_jqs_xform_kernel``'s)."""
        z = self._dummy()
        return dict(xmu_ptr=self.mu if self.mu is not None else z, xs_ptr=self.s if self.s is not None else z,
                    xsg_ptr=self.signs if self.signs is not None else z, XF=True, HAS_MU=self.mu is not None,
                    HAS_S=self.s is not None, ROT_K=self.signs is not None, ROT_V=self.rotate_v,
                    LOG2D=self._log2d, INV_SQRT_D=1.0 / math.sqrt(self.d))

    def merge_kernel_args(self) -> dict:
        """Keyword arguments of the decode merge kernels' FUSED output rotation (``ROT``: ``kernels._jqs_merge_kernel``,
        ``cute_decode._jqs_merge_cute_kernel``; ``_rot_back_row`` == ``inverse_output``'s operations)."""
        if not self.rotate_v:
            raise RuntimeError("merge_kernel_args without rotate_v")
        return dict(rsg_ptr=self.signs, ROT=True, LOG2D=self._log2d, INV_SQRT_D=1.0 / math.sqrt(self.d))

    def folded_residual(self) -> "JQSLayerTransform":
        """``transform_fold``: what stays at runtime once ``H diag(s)`` / ``H diag(1/s)`` / ``H`` are folded into the
        q / k / v projections at weight load: the MEAN-ONLY transform with the rotated mean ``mu' = H diag(1/s) mu``
        (float64, rounded to f32; ``k'' = (folded k) - mu' = H((k - mu) / s)``), no ``s``, no Hadamard, no output
        rotation (folded into o_proj)."""
        mu2 = None
        if self.mu is not None:
            m = self.mu.double().cpu()
            if self.s is not None:
                m = m / self.s.double().cpu()
            m = m @ hadamard_matrix(self.seed, self.d).T  # rows: (H m_c)^T = m_c^T H^T
            mu2 = m.float()
        return JQSLayerTransform(head_dim=self.d, num_kv_heads=self.kv, device=self.device, mu=mu2, s=None, seed=None,
                                 rotate_v=False, k_amax=self.k_amax, v_amax=self.v_amax, ordinal=self.ordinal)

    def inverse_output(self, o_t: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """``out = H^T o_t`` per row and head (``o_t`` f32 ``[N, H, D]``, ``out`` the layer's output dtype)."""
        if not self.rotate_v:
            raise RuntimeError("inverse_output without rotate_v")
        return self._apply(o_t, MODE_O, out=out)


# --------------------------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------------------------
def load_layer_file(path: str):
    """``(attn_layers, per_layer {int ordinal: entry}, notes)`` of a transform / global-scale file (cached)."""
    hit = _FILES.get(path)
    if hit is not None:
        return hit
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001 - re-raised with the contract
        raise ValueError(f"Jet-QSparse: cannot load {path!r} as a per-layer transform file ({e})") from e
    if not isinstance(obj, dict) or "attn_layers" not in obj or "per_layer" not in obj:
        raise ValueError(f"Jet-QSparse: {path!r} is not a per-layer transform file (needs 'attn_layers' and "
                         f"'per_layer')")
    layers = [int(x) for x in obj["attn_layers"]]
    per = {int(k): v for k, v in dict(obj["per_layer"]).items()}
    for o, e in per.items():
        if not isinstance(e, dict):
            raise ValueError(f"Jet-QSparse: {path!r} per_layer[{o}] is not a dict")
    out = (layers, per, str(obj.get("notes", "")))
    _FILES[path] = out
    return out


def _local_heads(x, name: str, kv_local: int, tp_size: int, tp_rank: int):
    """The local KV heads of a per-KV-head array (leading axis) under tensor parallelism."""
    if x is None:
        return None
    x = torch.as_tensor(x)
    n = x.shape[0]
    if n == kv_local:
        return x
    if tp_size > 1 and n == kv_local * tp_size:
        return x[tp_rank * kv_local:(tp_rank + 1) * kv_local]
    if tp_size > 1 and kv_local == 1 and n < tp_size and tp_size % n == 0:  # replicated KV heads
        h = tp_rank // (tp_size // n)
        return x[h:h + 1]
    raise ValueError(f"Jet-QSparse: {name} has {n} KV heads, the layer has {kv_local} (tp_size={tp_size})")


def layer_entry(path: str, model_layers: Sequence[int], layer_idx: int):
    """``(ordinal, entry)`` of ``layer_idx`` in a per-layer file whose ``attn_layers`` must be the model's."""
    layers, per, _ = load_layer_file(path)
    want = [int(x) for x in model_layers]
    if layers != want:
        raise ValueError(f"Jet-QSparse: {path!r} is for attention layers {layers} but the model's are {want} -- "
                         f"wrong file for this model")
    ordinal = want.index(int(layer_idx))
    if ordinal not in per:
        raise ValueError(f"Jet-QSparse: {path!r} has no per_layer entry for ordinal {ordinal} (layer {layer_idx})")
    return ordinal, per[ordinal]


def load_layer_transform(path: str, model_layers: Sequence[int], layer_idx: int, *, head_dim: int, num_kv_heads: int,
                         device, tp_size: int = 1, tp_rank: int = 0) -> JQSLayerTransform:
    """The layer's ``JQSLayerTransform`` from a transform file (validated against the TRANSFORM FILE FORMAT)."""
    ordinal, e = layer_entry(path, model_layers, layer_idx)
    known = {"mu", "s", "hadamard_seed", "rotate_v", "k_amax", "v_amax"}
    extra = set(e) - known
    if extra:
        raise ValueError(f"Jet-QSparse transform {path!r} layer {ordinal}: unknown keys {sorted(extra)}")
    seed = e.get("hadamard_seed")
    if isinstance(seed, torch.Tensor):
        seed = int(seed.item())
    if seed is not None and not isinstance(seed, int):
        raise ValueError(f"Jet-QSparse transform {path!r} layer {ordinal}: hadamard_seed must be an int or None")
    rot = e.get("rotate_v", False)
    if isinstance(rot, torch.Tensor):
        rot = bool(rot.item())
    if not isinstance(rot, bool):
        raise ValueError(f"Jet-QSparse transform {path!r} layer {ordinal}: rotate_v must be a bool")
    loc = lambda name: _local_heads(e.get(name), f"{path} layer {ordinal} {name}", num_kv_heads, tp_size, tp_rank)  # noqa: E731
    return JQSLayerTransform(head_dim=head_dim, num_kv_heads=num_kv_heads, device=device, mu=loc("mu"), s=loc("s"),
                             seed=seed, rotate_v=rot, k_amax=loc("k_amax"), v_amax=loc("v_amax"), ordinal=ordinal)


def load_layer_amax(path: str, model_layers: Sequence[int], layer_idx: int, *, num_kv_heads: int, tp_size: int = 1,
                    tp_rank: int = 0):
    """``(k_amax [KV], v_amax [KV])`` f32 CPU of the layer from a per-layer file (a ``global_scale_file`` or a
    transform file), or ``None`` if the layer's entry has neither."""
    ordinal, e = layer_entry(path, model_layers, layer_idx)
    ka, va = e.get("k_amax"), e.get("v_amax")
    if ka is None and va is None:
        return None
    if ka is None or va is None:
        raise ValueError(f"Jet-QSparse: {path!r} layer {ordinal} has only one of k_amax / v_amax")
    out = []
    for name, a in (("k_amax", ka), ("v_amax", va)):
        a = _local_heads(torch.as_tensor(a).reshape(-1), f"{path} layer {ordinal} {name}", num_kv_heads, tp_size,
                         tp_rank).to(torch.float32)
        if not bool(torch.isfinite(a).all()) or bool((a < 0).any()):
            raise ValueError(f"Jet-QSparse: {path!r} layer {ordinal} {name} must be finite and >= 0")
        out.append(a)
    return out[0], out[1]


def save_layer_file(path: str, attn_layers: Sequence[int], per_layer: dict, notes: str = "") -> None:
    """Write a per-layer file (atomic rename)."""
    import os

    tmp = f"{path}.tmp{os.getpid()}"
    torch.save({"attn_layers": [int(x) for x in attn_layers], "per_layer": per_layer, "notes": notes}, tmp)
    os.replace(tmp, path)


__all__ = [
    "JQSLayerTransform", "MODE_K", "MODE_O", "MODE_Q", "MODE_V", "hadamard_matrix", "hadamard_signs",
    "layer_entry", "load_layer_amax", "load_layer_file", "load_layer_transform", "reference_inverse_output",
    "reference_transform", "save_layer_file", "walsh_hadamard",
]
