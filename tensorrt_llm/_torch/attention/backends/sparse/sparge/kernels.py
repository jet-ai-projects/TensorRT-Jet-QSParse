# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for SpargeAttn on packed variable-length prefill batches.

See ``reference.py`` for the algorithm, its provenance, and the deliberate differences
from the released implementation. The kernels here reproduce that reference:

* ``_pool_sim_kernel``: per (block, head) mean token and self-similarity score. The
  release sums the full normalized Gram matrix; ``sum_ij <x_i, x_j> = ||sum_i x_i||^2``
  gives the same value with O(BS*D) work.
* compressed scores: a bf16/fp16 batched GEMM, the same op sequence as the release.
* ``_select_kernel``: per (query block, head) softmax, TopCdf / top-k selection, fix
  blocks, block-causal rule and attention sink; emits the selected key blocks in
  ascending order (the order the sparse loop must visit them in).
* ``_sparge_attn_kernel``: block-sparse FlashAttention over the selected blocks with
  exact causal masking and the release's stage-2 P~V skip rule (per 128-row tile, never
  applied to the last two selected blocks, only valid rows vote).

Tensors use the packed token layout of the TRT-LLM context phase: ``q [T, Hq, D]``,
``k/v [T, Hkv, D]`` (any strides with a contiguous last dim), and ``cu_seqlens [B + 1]``.
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:  # older Triton: pointer loads only
    TensorDescriptor = None

BLOCK_Q = 128
BLOCK_K = 64
LOG2E = 1.4426950408889634
# Default stage-2 kernel shape, see sparge_attention(pv_kernel=...).
PV_KERNEL = "mask"


@dataclass
class SpargeBatchLayout:
    """Host-built block bookkeeping for one packed prefill batch (self-attention)."""

    seq_lens: List[int]
    cu_seqlens_list: List[int]
    cu_seqlens: torch.Tensor  # [B + 1] int32
    qb_req: torch.Tensor  # [NQB] int32 request of each query block
    qb_idx: torch.Tensor  # [NQB] int32 block index within its request
    qb_start: torch.Tensor  # [NQB] int32 first token (packed index)
    qb_len: torch.Tensor  # [NQB] int32 valid rows
    kb_req: torch.Tensor  # [NKB] int32
    kb_start: torch.Tensor  # [NKB] int32
    kb_len: torch.Tensor  # [NKB] int32
    req_qb_off: List[int]
    req_kb_off_list: List[int]
    req_kb_off: torch.Tensor  # [B] int32 first global key block of each request
    req_nk: torch.Tensor  # [B] int32 key blocks per request
    num_q_blocks: int
    num_k_blocks: int
    nk_max: int
    block_q: int
    block_k: int

    @staticmethod
    def build(
        seq_lens: Sequence[int],
        device: torch.device,
        block_q: int = BLOCK_Q,
        block_k: int = BLOCK_K,
    ) -> "SpargeBatchLayout":
        seq_lens = [int(x) for x in seq_lens]
        cu = [0]
        qb_req, qb_idx, qb_start, qb_len = [], [], [], []
        kb_req, kb_start, kb_len = [], [], []
        req_qb_off, req_kb_off, req_nk = [], [], []
        for r, n in enumerate(seq_lens):
            s = cu[-1]
            nq = (n + block_q - 1) // block_q
            nk = (n + block_k - 1) // block_k
            req_qb_off.append(len(qb_req))
            req_kb_off.append(len(kb_req))
            req_nk.append(nk)
            for i in range(nq):
                qb_req.append(r)
                qb_idx.append(i)
                qb_start.append(s + i * block_q)
                qb_len.append(min(block_q, n - i * block_q))
            for j in range(nk):
                kb_req.append(r)
                kb_start.append(s + j * block_k)
                kb_len.append(min(block_k, n - j * block_k))
            cu.append(s + n)

        def t(x):
            return torch.tensor(x, dtype=torch.int32).to(device, non_blocking=True)

        return SpargeBatchLayout(
            seq_lens=seq_lens,
            cu_seqlens_list=cu,
            cu_seqlens=t(cu),
            qb_req=t(qb_req),
            qb_idx=t(qb_idx),
            qb_start=t(qb_start),
            qb_len=t(qb_len),
            kb_req=t(kb_req),
            kb_start=t(kb_start),
            kb_len=t(kb_len),
            req_qb_off=req_qb_off,
            req_kb_off_list=req_kb_off,
            req_kb_off=t(req_kb_off),
            req_nk=t(req_nk),
            num_q_blocks=len(qb_req),
            num_k_blocks=len(kb_req),
            nk_max=max(req_nk) if req_nk else 0,
            block_q=block_q,
            block_k=block_k,
        )

    def valid_blocks(self, is_causal: bool) -> int:
        """Causally valid (query block, key block) pairs summed over requests (one head)."""
        ratio = self.block_q // self.block_k
        total = 0
        for n in self.seq_lens:
            nq = (n + self.block_q - 1) // self.block_q
            nk = (n + self.block_k - 1) // self.block_k
            if is_causal:
                total += sum(min((i + 1) * ratio, nk) for i in range(nq))
            else:
                total += nq * nk
        return total


@triton.jit
def _pool_sim_kernel(
    X,
    stride_xt,
    stride_xh,
    MEAN,
    stride_mb,
    stride_mh,
    BLK_START,
    BLK_LEN,
    BLK_REQ,
    POOL,
    stride_pb,
    stride_ph,
    SCORE,
    stride_sb,
    HAS_MEAN: tl.constexpr,
    BS: tl.constexpr,
    D: tl.constexpr,
):
    blk = tl.program_id(0)
    h = tl.program_id(1)
    start = tl.load(BLK_START + blk)
    n = tl.load(BLK_LEN + blk)
    rows = tl.arange(0, BS)
    cols = tl.arange(0, D)
    rmask = rows < n
    ptrs = X + (start + rows).to(tl.int64)[:, None] * stride_xt + h * stride_xh + cols[None, :]
    x = tl.load(ptrs, mask=rmask[:, None], other=0.0)
    if HAS_MEAN:
        req = tl.load(BLK_REQ + blk)
        m = tl.load(MEAN + req * stride_mb + h * stride_mh + cols)
        # subtraction rounded to the input dtype, like the release
        x = (x.to(tl.float32) - m.to(tl.float32)[None, :]).to(x.dtype)
        x = tl.where(rmask[:, None], x, 0.0)
    xf = x.to(tl.float32)
    nf = n.to(tl.float32)
    pool = tl.sum(xf, axis=0) / nf
    tl.store(POOL + blk * stride_pb + h * stride_ph + cols, pool.to(POOL.dtype.element_ty))
    sq = tl.sum(xf * xf, axis=1)
    has_zero = tl.sum(tl.where(sq == 0.0, 1, 0), axis=0) > 0
    xn = (xf / tl.sqrt(tl.where(sq == 0.0, 1.0, sq))[:, None]).to(tl.float16).to(tl.float32)
    s = tl.sum(xn, axis=0)
    score = tl.sum(s * s, axis=0) / (nf * nf)
    # a zero row (incl. the padding of a partial block) makes the release's score NaN
    score = tl.where(has_zero, float("nan"), score)
    tl.store(SCORE + blk * stride_sb + h, score)


@triton.jit
def _select_kernel(
    SCORES,
    stride_sh,
    stride_sq,
    SIMQ,
    stride_qb,
    SIMK,
    stride_kb,
    THETA,
    TAU,
    TOPK,
    QB_REQ,
    QB_IDX,
    REQ_KB_OFF,
    REQ_NK,
    LUT,
    stride_lb,
    stride_lh,
    LUT_LEN,
    stride_nb,
    GROUP: tl.constexpr,
    NK_POW2: tl.constexpr,
    USE_TOPK: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    ATTN_SINK: tl.constexpr,
    RATIO: tl.constexpr,
):
    qb = tl.program_id(0)
    h = tl.program_id(1)
    req = tl.load(QB_REQ + qb)
    i = tl.load(QB_IDX + qb)
    kb_off = tl.load(REQ_KB_OFF + req)
    nk = tl.load(REQ_NK + req)
    theta = tl.load(THETA + h)
    offs = tl.arange(0, NK_POW2)
    in_range = offs < nk
    s = tl.load(
        SCORES + h * stride_sh + qb * stride_sq + offs, mask=in_range, other=float("-inf")
    ).to(tl.float32)
    simk = tl.load(SIMK + (kb_off + offs) * stride_kb + h // GROUP, mask=in_range, other=0.0)
    sim_k = simk > theta  # NaN compares false: never self-similar
    sim_q = tl.load(SIMQ + qb * stride_qb + h) > theta
    if IS_CAUSAL:
        visible = in_range & (offs < (i + 1) * RATIO)
    else:
        visible = in_range
    s = tl.where(sim_k & visible, s, float("-inf"))
    # softmax in fp32, output rounded to the score dtype (torch bf16/fp16 softmax)
    mx = tl.max(s, axis=0)
    mx = tl.where(mx == float("-inf"), 0.0, mx)
    e = tl.exp(s - mx)
    den = tl.sum(e, axis=0)
    p = e / tl.where(den == 0.0, 1.0, den)
    p = p.to(SCORES.dtype.element_ty).to(tl.float32)
    ps = tl.sort(p, dim=0, descending=True)
    if USE_TOPK:
        frac = tl.load(TOPK + h)
        n_sel = (frac * nk.to(tl.float32)).to(tl.int32)
    else:
        tau = tl.load(TAU + h)
        # cumsum accumulated in fp32, each prefix rounded to the score dtype (torch cumsum)
        cdf = tl.cumsum(ps, axis=0).to(SCORES.dtype.element_ty).to(tl.float32)
        n_sel = tl.sum((cdf <= tau).to(tl.int32), axis=0)
    n_sel = tl.maximum(n_sel, 1)
    # the n_sel largest entries; ties at the cut resolved towards lower block index
    v_cut = tl.sum(tl.where(offs == n_sel - 1, ps, 0.0), axis=0)
    gt = p > v_cut
    n_gt = tl.sum(gt.to(tl.int32), axis=0)
    eq = p == v_cut
    eq_rank = tl.cumsum(eq.to(tl.int32), axis=0)
    picked = gt | (eq & (eq_rank <= n_sel - n_gt))
    row = picked | (~sim_k) | (~sim_q)
    row = row & visible
    if ATTN_SINK:
        row = row | (offs == 0)
    pos = tl.cumsum(row.to(tl.int32), axis=0) - 1
    tl.store(LUT + qb * stride_lb + h * stride_lh + pos, offs, mask=row)
    tl.store(LUT_LEN + qb * stride_nb + h, tl.sum(row.to(tl.int32), axis=0))


@triton.jit
def _sparge_attn_kernel(
    Q,
    stride_qt,
    stride_qh,
    K,
    stride_kt,
    stride_kh,
    V,
    stride_vt,
    stride_vh,
    OUT,
    stride_ot,
    stride_oh,
    LUT,
    stride_lb,
    stride_lh,
    LUT_LEN,
    stride_nb,
    PVTH,
    QB_REQ,
    QB_IDX,
    CU_SEQLENS,
    PV_COUNT,
    stride_cb,
    sm_scale_log2,
    K_DESC,
    V_DESC,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    PV_MODE: tl.constexpr,
    COUNT_PV: tl.constexpr,
    USE_TMA: tl.constexpr,
):
    qb = tl.program_id(0)
    h = tl.program_id(1)
    req = tl.load(QB_REQ + qb)
    i = tl.load(QB_IDX + qb)
    seq_start = tl.load(CU_SEQLENS + req)
    seq_len = tl.load(CU_SEQLENS + req + 1) - seq_start
    kvh = h // GROUP
    offs_m = i * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    m_valid = offs_m < seq_len
    q = tl.load(
        Q
        + (seq_start + offs_m).to(tl.int64)[:, None] * stride_qt
        + h * stride_qh
        + offs_d[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )
    n_blk = tl.load(LUT_LEN + qb * stride_nb + h)
    lut_ptr = LUT + qb * stride_lb + h * stride_lh
    k_base = K + seq_start.to(tl.int64) * stride_kt + kvh * stride_kh
    v_base = V + seq_start.to(tl.int64) * stride_vt + kvh * stride_vh
    if PV_MODE != "none":
        pvth = tl.load(PVTH + h)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    q_lo = i * BLOCK_M
    pv_done = 0
    for p in range(0, n_blk):
        kb = tl.load(lut_ptr + p)
        offs_n = kb * BLOCK_N + tl.arange(0, BLOCK_N)
        n_valid = offs_n < seq_len
        if USE_TMA:
            # rows past the request (next request / zero fill past T) are masked below
            k = K_DESC.load([seq_start + kb * BLOCK_N, kvh, 0]).reshape(BLOCK_N, D)
        else:
            k = tl.load(
                k_base + offs_n.to(tl.int64)[:, None] * stride_kt + offs_d[None, :],
                mask=n_valid[:, None],
                other=0.0,
            )
        s = tl.dot(q, tl.trans(k)) * sm_scale_log2
        tail = kb * BLOCK_N + BLOCK_N > seq_len
        diag = kb * BLOCK_N + BLOCK_N - 1 > q_lo
        if IS_CAUSAL:
            need_mask = tail | diag
        else:
            need_mask = tail
        if need_mask:
            valid = n_valid[None, :]
            if IS_CAUSAL:
                valid = valid & (offs_n[None, :] <= offs_m[:, None])
            s = tl.where(valid, s, float("-inf"))
        m_blk = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        acc = acc * alpha[:, None]
        l_i = l_i * alpha
        # Stage 2. 'branch' skips the P~V product in a real branch (fewer FLOPs, but the branch
        # costs more on GB200 than the work it saves); 'mask' zeroes the skipped P instead, which
        # is the same arithmetic (a zero row adds nothing to l or to the accumulator) and keeps the
        # loop branch-free; 'none' is stage 2 off. See jqs/sparge/tests/exp_kernel_headroom.py.
        if PV_MODE == "branch":
            diff = tl.where(m_blk == float("-inf"), float("-inf"), m_blk - m_i)
            diff = tl.where(m_valid, diff, float("-inf"))
            if (tl.max(diff, axis=0) + pvth > 0) | (p >= n_blk - 2):
                pexp = tl.exp2(s - m_safe[:, None])
                l_i += tl.sum(pexp, axis=1)
                if USE_TMA:
                    v = V_DESC.load([seq_start + kb * BLOCK_N, kvh, 0]).reshape(BLOCK_N, D)
                else:
                    v = tl.load(
                        v_base + offs_n.to(tl.int64)[:, None] * stride_vt + offs_d[None, :],
                        mask=n_valid[:, None],
                        other=0.0,
                    )
                acc += tl.dot(pexp.to(v.dtype), v)
                pv_done += 1
        else:
            if PV_MODE == "mask":
                diff = tl.where(m_blk == float("-inf"), float("-inf"), m_blk - m_i)
                diff = tl.where(m_valid, diff, float("-inf"))
                keep = (tl.max(diff, axis=0) + pvth > 0) | (p >= n_blk - 2)
            else:
                keep = True
            pexp = tl.exp2(s - m_safe[:, None])
            if PV_MODE == "mask":
                pexp = tl.where(keep, pexp, 0.0)
            l_i += tl.sum(pexp, axis=1)
            if USE_TMA:
                # rows past the request carry p = 0 (finite neighbours or TMA zero fill); masking the
                # loaded tile here would serialize the TMA load and cost the whole TMA speedup
                v = V_DESC.load([seq_start + kb * BLOCK_N, kvh, 0]).reshape(BLOCK_N, D)
            else:
                v = tl.load(
                    v_base + offs_n.to(tl.int64)[:, None] * stride_vt + offs_d[None, :],
                    mask=n_valid[:, None],
                    other=0.0,
                )
            acc += tl.dot(pexp.to(v.dtype), v)
            if COUNT_PV:
                pv_done += tl.where(keep, 1, 0)
        m_i = m_new
    o = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
    tl.store(
        OUT
        + (seq_start + offs_m).to(tl.int64)[:, None] * stride_ot
        + h * stride_oh
        + offs_d[None, :],
        o.to(OUT.dtype.element_ty),
        mask=m_valid[:, None],
    )
    if COUNT_PV:
        tl.store(PV_COUNT + qb * stride_cb + h, pv_done)


def _unit_last_dim(x: torch.Tensor) -> torch.Tensor:
    """The kernels index head_dim with unit stride (true for TRT-LLM's fused-QKV views)."""
    return x if x.stride(-1) == 1 else x.contiguous()


def _tma_descriptor(x: torch.Tensor, block_rows: int):
    """Host TMA descriptor over ``x [T, H, D]`` loading ``[block_rows, 1, D]`` boxes, or None.

    TMA needs sm90+, 16-byte aligned base and strides, and a box of at most 256 per dim.
    On GB200 it speeds the attention kernel up by 22-27% (d=128 and 256) over pointer loads.
    """
    if TensorDescriptor is None or torch.cuda.get_device_capability(x.device)[0] < 9:
        return None
    esz = x.element_size()
    if (
        x.data_ptr() % 16
        or (x.stride(0) * esz) % 16
        or (x.stride(1) * esz) % 16
        or x.shape[-1] > 256
        or (x.shape[-1] * esz) % 16
    ):
        return None
    return TensorDescriptor(x, list(x.shape), list(x.stride()), [block_rows, 1, x.shape[-1]])


def _per_head(value, num_heads: int, device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = value.to(device=device, dtype=torch.float32).flatten()
    else:
        t = torch.as_tensor(value, dtype=torch.float32, device=device).flatten()
    if t.numel() == 1:
        t = t.expand(num_heads)
    if t.numel() != num_heads:
        raise ValueError(f"expected 1 or {num_heads} per-head values, got {t.numel()}")
    return t.contiguous()


def sparge_predict(
    q: torch.Tensor,
    k: torch.Tensor,
    layout: SpargeBatchLayout,
    *,
    simthreshd1,
    cdfthreshd=None,
    topk=None,
    is_causal: bool = True,
    attention_sink: bool = False,
    smooth_k: bool = True,
    exact_selection: bool = True,
):
    """Stage-1 prediction for a packed batch.

    Block statistics come from the Triton pooling kernel. With ``exact_selection`` (default,
    ``selection='release'``) the selection runs the release's torch op sequence
    (``reference.select_blocks``), bit-exact on real Q/K. ``exact_selection=False``
    (``selection='fp32'``) uses the fused Triton selector: same bf16 rounding of the
    probabilities and prefix sums, but the running sum is accumulated in fp32. torch's bf16
    cumsum rounds every partial sum, so at tau ~ 0.98 and thousands of key blocks the
    release's cdf stalls below tau and the cut drifts towards dense; the fp32 sum does not
    (83-96% block agreement between the two at 32K, far less at 128K).

    Returns ``(lut [NQB, Hq, nk_max] int32, lut_len [NQB, Hq] int32)``; row ``(b, h)``
    lists the selected key blocks of query block ``b`` in ascending order.
    """
    if (cdfthreshd is None) == (topk is None):
        raise ValueError("exactly one of cdfthreshd and topk must be set")
    q, k = _unit_last_dim(q), _unit_last_dim(k)
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group = num_q_heads // num_kv_heads
    device = q.device
    bq, bk = layout.block_q, layout.block_k
    nqb, nkb, nk_max = layout.num_q_blocks, layout.num_k_blocks, layout.nk_max
    theta = _per_head(simthreshd1, num_q_heads, device)

    if smooth_k:
        km = torch.stack(
            [
                k[s:e].mean(dim=0)
                for s, e in zip(layout.cu_seqlens_list[:-1], layout.cu_seqlens_list[1:])
            ]
        )  # [B, Hkv, D], same op/dtype as the release (k.mean over the sequence)
    else:
        km = None

    pooled_q = torch.empty(nqb, num_q_heads, head_dim, device=device, dtype=q.dtype)
    simq = torch.empty(nqb, num_q_heads, device=device, dtype=torch.float32)
    _pool_sim_kernel[(nqb, num_q_heads)](
        q,
        q.stride(0),
        q.stride(1),
        q,
        0,
        0,
        layout.qb_start,
        layout.qb_len,
        layout.qb_req,
        pooled_q,
        pooled_q.stride(0),
        pooled_q.stride(1),
        simq,
        simq.stride(0),
        HAS_MEAN=False,
        BS=bq,
        D=head_dim,
        num_warps=8,
    )
    pooled_k = torch.empty(nkb, num_kv_heads, head_dim, device=device, dtype=k.dtype)
    simk = torch.empty(nkb, num_kv_heads, device=device, dtype=torch.float32)
    mean_arg = km if km is not None else k
    _pool_sim_kernel[(nkb, num_kv_heads)](
        k,
        k.stride(0),
        k.stride(1),
        mean_arg,
        mean_arg.stride(0) if km is not None else 0,
        mean_arg.stride(1) if km is not None else 0,
        layout.kb_start,
        layout.kb_len,
        layout.kb_req,
        pooled_k,
        pooled_k.stride(0),
        pooled_k.stride(1),
        simk,
        simk.stride(0),
        HAS_MEAN=km is not None,
        BS=bk,
        D=head_dim,
        num_warps=4,
    )

    if exact_selection:
        from .reference import select_blocks

        lut = torch.zeros(nqb, num_q_heads, max(nk_max, 1), device=device, dtype=torch.int32)
        lut_len = torch.empty(nqb, num_q_heads, device=device, dtype=torch.int32)
        for r, n in enumerate(layout.seq_lens):
            q0, nq = layout.req_qb_off[r], (n + bq - 1) // bq
            k0, nk = layout.req_kb_off_list[r], (n + bk - 1) // bk
            block_map = select_blocks(
                pooled_q[q0 : q0 + nq].transpose(0, 1),
                simq[q0 : q0 + nq].transpose(0, 1),
                pooled_k[k0 : k0 + nk].transpose(0, 1),
                simk[k0 : k0 + nk].transpose(0, 1),
                head_dim=head_dim,
                simthreshd1=simthreshd1,
                cdfthreshd=cdfthreshd,
                topk=topk,
                is_causal=is_causal,
                attention_sink=attention_sink,
                block_q=bq,
                block_k=bk,
            )
            # compact each row's selected blocks, ascending, via scatter to their rank
            rank = torch.cumsum(block_map, dim=-1, dtype=torch.int32) - 1
            rows = torch.zeros(num_q_heads, nq, nk + 1, device=device, dtype=torch.int32)
            cols = torch.arange(nk, device=device, dtype=torch.int32).expand(num_q_heads, nq, nk)
            rows.scatter_(2, torch.where(block_map, rank, nk).long(), cols)
            lut[q0 : q0 + nq, :, :nk] = rows[..., :nk].transpose(0, 1)
            lut_len[q0 : q0 + nq] = block_map.sum(-1, dtype=torch.int32).transpose(0, 1)
        return lut, lut_len

    # compressed attention scores, bf16/fp16 GEMM exactly as in the release
    scores = torch.empty(num_q_heads, nqb, nk_max, device=device, dtype=q.dtype)
    scale = head_dim**-0.5
    for r, n in enumerate(layout.seq_lens):
        q0 = layout.req_qb_off[r]
        nq = (n + bq - 1) // bq
        k0 = layout.req_kb_off_list[r]
        nk = (n + bk - 1) // bk
        pq = pooled_q[q0 : q0 + nq].transpose(0, 1)  # [Hq, nq, D]
        pk = pooled_k[k0 : k0 + nk].transpose(0, 1).repeat_interleave(group, dim=0)  # [Hq, nk, D]
        scores[:, q0 : q0 + nq, :nk] = torch.matmul(pq, pk.transpose(-1, -2)) * scale

    lut = torch.empty(nqb, num_q_heads, max(nk_max, 1), device=device, dtype=torch.int32)
    lut_len = torch.empty(nqb, num_q_heads, device=device, dtype=torch.int32)
    use_topk = topk is not None
    tau = _per_head(cdfthreshd if not use_topk else 0.0, num_q_heads, device)
    frac = _per_head(topk if use_topk else 0.0, num_q_heads, device)
    nk_pow2 = max(16, triton.next_power_of_2(max(nk_max, 1)))
    _select_kernel[(nqb, num_q_heads)](
        scores,
        scores.stride(0),
        scores.stride(1),
        simq,
        simq.stride(0),
        simk,
        simk.stride(0),
        theta,
        tau,
        frac,
        layout.qb_req,
        layout.qb_idx,
        layout.req_kb_off,
        layout.req_nk,
        lut,
        lut.stride(0),
        lut.stride(1),
        lut_len,
        lut_len.stride(0),
        GROUP=group,
        NK_POW2=nk_pow2,
        USE_TOPK=use_topk,
        IS_CAUSAL=is_causal,
        ATTN_SINK=attention_sink,
        RATIO=bq // bk,
        num_warps=4 if nk_pow2 <= 1024 else 8,
    )
    return lut, lut_len


def sparge_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lut: torch.Tensor,
    lut_len: torch.Tensor,
    layout: SpargeBatchLayout,
    *,
    pvthreshd=None,
    is_causal: bool = True,
    sm_scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    count_pv: bool = False,
    pv_kernel: str = PV_KERNEL,
):
    """Block-sparse attention over the stage-1 LUT with the stage-2 P~V skip.

    ``pv_kernel`` picks how stage 2 is applied when ``pvthreshd`` is set: ``'mask'`` (default)
    zeroes the skipped P, ``'branch'`` skips the product in a branch. Both give the same output
    and the same skip counts; 'mask' computes the skipped products but is faster on GB200
    (the branch costs ~30% of the kernel, more than the skipped work is worth).

    Returns ``out [T, Hq, D]`` (and ``pv_count [NQB, Hq]`` if ``count_pv``).
    """
    q, k, v = _unit_last_dim(q), _unit_last_dim(k), _unit_last_dim(v)
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group = num_q_heads // num_kv_heads
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    if out is None:
        out = torch.empty(num_tokens, num_q_heads, head_dim, device=q.device, dtype=q.dtype)
    pv_mode = "none" if pvthreshd is None else pv_kernel
    if pv_mode not in ("none", "mask", "branch"):
        raise ValueError(f"pv_kernel must be 'mask' or 'branch', got {pv_kernel!r}")
    pvth = _per_head(pvthreshd if pvthreshd is not None else 0.0, num_q_heads, q.device)
    pv_count = torch.empty(
        layout.num_q_blocks if count_pv else 1, num_q_heads, device=q.device, dtype=torch.int32
    )
    grid = (layout.num_q_blocks, num_q_heads)
    k_desc = _tma_descriptor(k, layout.block_k)
    v_desc = _tma_descriptor(v, layout.block_k)
    use_tma = k_desc is not None and v_desc is not None
    _sparge_attn_kernel[grid](
        q,
        q.stride(0),
        q.stride(1),
        k,
        k.stride(0),
        k.stride(1),
        v,
        v.stride(0),
        v.stride(1),
        out,
        out.stride(0),
        out.stride(1),
        lut,
        lut.stride(0),
        lut.stride(1),
        lut_len,
        lut_len.stride(0),
        pvth,
        layout.qb_req,
        layout.qb_idx,
        layout.cu_seqlens,
        pv_count,
        pv_count.stride(0),
        sm_scale * LOG2E,
        k_desc if use_tma else k,
        v_desc if use_tma else v,
        GROUP=group,
        D=head_dim,
        BLOCK_M=layout.block_q,
        BLOCK_N=layout.block_k,
        IS_CAUSAL=is_causal,
        PV_MODE=pv_mode,
        COUNT_PV=count_pv,
        USE_TMA=use_tma,
        # measured on GB200 (full LUT, 32K): d<=128 -> 4 warps (562 TF vs 415),
        # d=256 -> 8 warps (497 TF vs 125)
        num_warps=4 if head_dim <= 128 else 8,
        num_stages=2,
    )
    if count_pv:
        return out, pv_count
    return out
