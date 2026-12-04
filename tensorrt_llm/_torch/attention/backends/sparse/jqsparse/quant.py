# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 packing exactly as Jet-QSparse stores the KV cache, and the budget table's rho -> tau map.

The packer is vendored from the reference, the authors' research implementation (not published): its eager
packer ``_pack_eager`` and its E2M1 / E4M3 roundings ``e2m1_round`` / ``to_e4m3``, with the operations in the same
order, because the packed nibbles ARE the KV cache: the Triton packer in ``kernels.py`` is tested bit-for-bit
against ``nvfp4_pack_reference``.

Format, per row ``x[..., D]`` (one row = one (token, head)):

    s_g = amax_row(x) / (6 * 448)                   fp32, per row (1.0 for an all-zero row)
    s_b = E4M3(block_amax / 6 / s_g)                per 16 contiguous elements (1.0 if zero)
    q   = RNE_to_E2M1(clamp(x / (s_g * s_b), -6, 6))
    nibble = sign << 3 | index into (0, .5, 1, 1.5, 2, 3, 4, 6); LOW nibble = even element

and the value a kernel reconstructs is ``e2m1(q) * s_b * s_g``.

``budget_from_table`` is the reference's ``_sparse_budget``: the rho -> per-head tau POWER map
``tau = 1 - (1 - tau0) ** s`` with ``s`` bisected so that ``mean(tau) = 1 - rho``, clamped to ``1 - 1e-6`` in double
before the fp32 cast.
"""

from __future__ import annotations

import json
from typing import Optional

import torch

BLOCK = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0

_E2M1_ABS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# round-half-to-EVEN target at each midpoint (the neighbour whose E2M1 mantissa bit is 0)
_E2M1_TIE_EVEN = (0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0)
_CONSTS: dict = {}


def _consts(device, dtype):
    key = (device, dtype)
    c = _CONSTS.get(key)
    if c is None:
        c = (torch.tensor(_E2M1_ABS, device=device, dtype=dtype),
             torch.tensor(_E2M1_MIDS, device=device, dtype=dtype),
             torch.tensor(_E2M1_TIE_EVEN, device=device, dtype=dtype))
        _CONSTS[key] = c
    return c


def e2m1_round(u: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest-even into the signed E2M1 codebook; saturate at +-6 (``nvfp4.e2m1_round``)."""
    sign = torch.sign(u)
    a = u.abs()
    cb, mids, even = _consts(u.device, u.dtype)
    idx = torch.bucketize(a, mids, right=False)
    q = cb[idx]
    for j in range(mids.numel()):
        q = torch.where(a == mids[j], even[j], q)
    return sign * q


def to_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Quantize to E4M3 (RNE) and back, clamping to [0, 448] first (``nvfp4.to_e4m3``)."""
    out_dtype = x.dtype
    return x.clamp(min=0.0, max=E4M3_MAX).to(torch.float8_e4m3fn).float().to(out_dtype)


def q_full_f16(q: torch.Tensor) -> torch.Tensor:
    """``q_precision="full"``: the query as the kernels' f16 operand -- RNE, saturated at +-65504 (f16's max finite)
    where f16 would overflow to inf, NaN kept (``kernels._q_f16``)."""
    return q.to(torch.float16).clamp(-65504.0, 65504.0)


#: clip ratios of the block amax that ``scale_search="mse"`` tries, in this order (the first of equal errors wins, so
#: a block whose plain scale is already the best keeps the bytes of ``scale_search="none"``)
MSE_CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8)


def nvfp4_pack_reference(x: torch.Tensor, block_size: int = BLOCK, *, scale_search: str = "none",
                         gscale: Optional[torch.Tensor] = None):
    """The reference's ``_pack_eager``: ``x[..., D]`` -> (codes uint8 [..., D/2], bscale e4m3
    [..., D/16], gscale fp32 [..., 1]).

    Jet-QSparse accuracy options (the Triton packer ``kernels._pack_rows`` follows them operation for operation):
    ``scale_search="mse"``: each block's scale is ``E4M3(r * block_amax / 6 / s_g)`` for the ratio ``r`` of
    ``MSE_CLIP_RATIOS`` with the least squared reconstruction error over the block, ``sum (|x| / s_g - |q| * s_b)^2``
    (``q`` the E2M1 value of the clamped ``x / (s_g * s_b)``; the error in units of the global scale has the argmin of
    ``sum (|x| - |q| s_g s_b)^2`` and does not underflow fp32 on tiny rows; the first ratio wins ties); ``gscale``: a
    FIXED global scale (broadcastable to ``x[..., :1]``, 0 -> 1) instead of the row's ``amax / (6 * 448)``
    (``global_scale="tensor"``).
    """
    if x.shape[-1] % block_size:
        raise ValueError(f"head dim {x.shape[-1]} not a multiple of block {block_size}")
    if scale_search not in ("none", "mse"):
        raise ValueError(f"scale_search must be 'none' or 'mse', got {scale_search!r}")
    xf = x.float()
    if gscale is None:
        s_g = xf.abs().amax(dim=-1, keepdim=True) / (E2M1_MAX * E4M3_MAX)
    else:
        s_g = torch.broadcast_to(gscale.to(device=xf.device, dtype=torch.float32), xf.shape[:-1] + (1,)).clone()
    s_g = torch.where(s_g == 0, torch.ones_like(s_g), s_g)
    blk = xf.unflatten(-1, (xf.shape[-1] // block_size, block_size))
    b_amax = blk.abs().amax(dim=-1, keepdim=True)
    if scale_search == "mse":
        best_err = best_sb = None
        y = blk.abs() / s_g.unsqueeze(-1)  # errors in units of s_g: the same argmin, no fp32 underflow on tiny rows
        for r in MSE_CLIP_RATIOS:
            sb_r = to_e4m3((b_amax * r) / E2M1_MAX / s_g.unsqueeze(-1))
            sb_r = torch.where(sb_r == 0, torch.ones_like(sb_r), sb_r)
            den = s_g.unsqueeze(-1) * sb_r
            q_r = e2m1_round((blk / den).clamp(-E2M1_MAX, E2M1_MAX))
            err = ((y - q_r.abs() * sb_r) ** 2).sum(-1, keepdim=True)
            if best_err is None:
                best_err, best_sb = err, sb_r
            else:
                better = err < best_err
                best_err = torch.where(better, err, best_err)
                best_sb = torch.where(better, sb_r, best_sb)
        s_b = best_sb
    else:
        s_b = to_e4m3(b_amax / E2M1_MAX / s_g.unsqueeze(-1))
        s_b = torch.where(s_b == 0, torch.ones_like(s_b), s_b)
    codes = e2m1_round((blk / (s_g.unsqueeze(-1) * s_b)).clamp(-E2M1_MAX, E2M1_MAX))
    mids = _consts(x.device, torch.float32)[1]
    mag = codes.abs().flatten(-2)
    idx = torch.bucketize(mag, mids).to(torch.uint8)
    nib = idx | ((codes.flatten(-2) < 0).to(torch.uint8) << 3)
    packed = (nib[..., 0::2] | (nib[..., 1::2] << 4)).contiguous()
    return packed, s_b.squeeze(-1).to(torch.float8_e4m3fn).contiguous(), s_g.float()


def nvfp4_unpack_reference(codes: torch.Tensor, bscale: torch.Tensor, gscale: torch.Tensor,
                           block_size: int = BLOCK, dtype=torch.float32) -> torch.Tensor:
    """Dequantize (the reference's ``nvfp4_unpack_reference``): ``e2m1 * (bscale * gscale)``.

    ``gscale`` may be ``[..., 1]`` or ``[...]``.
    """
    if gscale.dim() == codes.dim() - 1:
        gscale = gscale.unsqueeze(-1)
    lo = codes & 0x0F
    hi = (codes >> 4) & 0x0F
    nib = torch.stack((lo, hi), dim=-1).flatten(-2)
    cb = _consts(codes.device, dtype)[0]
    mag = cb[(nib & 0x7).long()]
    val = torch.where((nib & 0x8) > 0, -mag, mag)
    eff = bscale.to(dtype).repeat_interleave(block_size, dim=-1) * gscale.to(dtype)
    return val * eff


def nvfp4x2_pack_reference(x: torch.Tensor, block_size: int = BLOCK):
    """``q_precision="nvfp4x2"``: the TWO-TERM NVFP4 query of rows ``x[..., D]`` -> ``(pack1, pack2)``, each ``(codes,
    bscale, gscale)`` as ``nvfp4_pack_reference``. ``pack1`` is the plain pack of ``x`` (the scan's query); ``pack2``
    is the plain pack of the residual ``r = x - q4``, ``q4 = e2m1 * (s_b * s_g)`` in fp32 (``nvfp4_unpack_reference``:
    the value a kernel reconstructs), with its own per-row global scale. The kernels (``kernels._pack_rows_x2``) follow
    it operation for operation, so both packs are bit-identical."""
    p1 = nvfp4_pack_reference(x, block_size)
    q4 = nvfp4_unpack_reference(*p1, block_size=block_size, dtype=torch.float32)
    p2 = nvfp4_pack_reference(x.float() - q4, block_size)
    return p1, p2


def nvfp4x2_dequant(pack1, pack2, dtype=torch.float64) -> torch.Tensor:
    """The two-term query a kernel's QK computes with: ``dequant(pack1) + dequant(pack2)`` in ``dtype``."""
    return nvfp4_unpack_reference(*pack1, dtype=dtype) + nvfp4_unpack_reference(*pack2, dtype=dtype)


def e2m1_values(codes: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """The unscaled E2M1 values of packed codes ``[..., D/2]`` -> ``[..., D]``."""
    lo = codes & 0x0F
    hi = (codes >> 4) & 0x0F
    nib = torch.stack((lo, hi), dim=-1).flatten(-2)
    cb = _consts(codes.device, dtype)[0]
    mag = cb[(nib & 0x7).long()]
    return torch.where((nib & 0x8) > 0, -mag, mag)


# --------------------------------------------------------------------------------------------
# budget table: rho -> tau (the reference's _sparse_budget)
# --------------------------------------------------------------------------------------------
_TAU_MAX = 1.0 - 1e-6


def budget_from_table(tau0: torch.Tensor, rho: Optional[float], tau_map: str = "power"):
    """``(tau, s, rho, warnings)`` for a certified per-(layer, head) omitted-mass table ``tau0``.

    ``rho`` = attention mass retained; ``None`` -> ``1 - mean(tau0)`` (``s = 1``, the table itself).
    """
    tau0 = tau0.float()
    tau_mean = float(tau0.mean())
    rho = (1.0 - tau_mean) if rho is None else float(rho)
    if not 0.0 <= rho < 1.0:
        raise ValueError(f"rho is a retained-mass fraction in [0, 1); got {rho}")
    if tau_map != "power":
        raise ValueError(f"tau_map must be 'power', got {tau_map!r}")
    notes = []
    target = 1.0 - rho
    c = (1.0 - tau0).clamp_min(1e-12).double()
    lo, hi = 1e-9, 1.0
    while float((1.0 - c**hi).mean()) < target and hi < 1e9:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if float((1.0 - c**mid).mean()) < target:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    tau_d = (1.0 - c**scale).clamp_max(_TAU_MAX)
    nclamp = int((tau_d >= _TAU_MAX).sum())
    if nclamp:
        miss = abs(float(tau_d.mean()) - target)
        notes.append(f"{nclamp} of {tau_d.numel()} cells clamped at tau = {_TAU_MAX}; mean(tau) "
                     f"misses the rho target by {miss:.3e}")
        if miss > 1e-3:
            raise ValueError(
                f"rho={rho} is below what this table can express: {nclamp} cells saturate the tau "
                f"clamp and mean(tau)={float(tau_d.mean()):.6f} instead of {target:.6f}")
    tau = tau_d.to(tau0.dtype)
    if float(tau.max()) >= 1.0:
        raise AssertionError(f"tau.max() = {float(tau.max())} >= 1: heads would be DISABLED")
    near = int((tau >= 0.95).sum())
    if near:
        notes.append(f"{near} of {tau.numel()} cells have tau >= 0.95 (max {float(tau.max()):.4f})")
    return tau, scale, rho, notes


def load_budget_table(path: str):
    """``(tau0 [layers, Hq], cap_tok [layers, Hq], meta)`` float32 tensors from a JSON table."""
    with open(path) as f:
        d = json.load(f)
    tau0 = torch.tensor(d["tau"], dtype=torch.float32)
    cap = torch.tensor(d["cap_tok"], dtype=torch.float32)
    if tau0.shape != cap.shape or tau0.dim() != 2:
        raise ValueError(f"{path}: tau {tuple(tau0.shape)} and cap_tok {tuple(cap.shape)} must be "
                         "[attention layers, query heads]")
    return tau0, cap, d.get("meta", {})


__all__ = [
    "BLOCK", "E2M1_MAX", "E4M3_MAX", "MSE_CLIP_RATIOS", "budget_from_table", "e2m1_round", "e2m1_values",
    "load_budget_table", "nvfp4_pack_reference", "nvfp4_unpack_reference", "nvfp4x2_dequant", "nvfp4x2_pack_reference",
    "q_full_f16", "to_e4m3",
]
