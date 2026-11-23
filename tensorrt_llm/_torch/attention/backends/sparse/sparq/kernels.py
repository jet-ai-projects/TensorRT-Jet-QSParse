# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for SparQ Attention decode (arXiv 2312.04985v6, Algorithm 1).

One decode step of one sparse layer runs, per (decode row ``t``, KV head ``c``):

1. component selection (PyTorch, tiny): ``i1`` = top-``r`` of ``sum_{h in group} |q_h|``, and the
   per-head scale ``sm_scale / sqrt(coverage_h)`` (the paper's ``1 / tau``);
2. :func:`_sparq_score_kernel`: approximate logits ``q_h[i1] . K[:, i1]`` over every cached position
   of the request, from the SEQUENCE-contiguous key copy (``k_layout="twice"``: ``r`` rows of 32
   contiguous tokens per page) or gathered from the regular key cache (``"once"``); per-head softmax
   statistics (pass 0) and the per-position group score with the local window forced (pass 1);
3. an exact per-row top-``k`` by radix select over the order-preserving 32-bit image of the fp32
   group scores: three histogram passes (11 + 11 + 10 bits, ``tl.histogram``), each followed by a
   one-program-per-row scan, then a count and an ordered compaction pass. ``k`` differs per row
   (it is a function of the row's length), which a bare ``torch.topk`` cannot express, and every
   pass loops only over the row's own positions, so a short row costs little inside a CUDA graph
   sized for 256K tokens. Ties at the threshold go to the lower positions (the reference's rule);
4. :func:`_sparq_attn_kernel` + :func:`_sparq_merge_kernel`: flash-decoding over the selected
   token positions, gathering each key / value row through the block table, and (reallocation)
   the mix with the mean value vector from the per-page value sums.

Every launch has a grid that depends only on tensor shapes and reads lengths from device memory,
so the whole step is CUDA-graph capturable. Scratch comes from the persistent buffer arena.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers

__all__ = [
    "SparQDecodeBuffers",
    "sparq_decode_attention",
    "sparq_prepare_query",
    "sparq_refresh_max_blocks",
    "sparq_refresh_ranges",
    "sparq_select_positions",
]

LOG2E = 1.4426950408889634
_NUM_BINS = 2048
_SELECT_BLOCK = 2048
# the fused one-program-per-row top-k (2026-09-27): block of scores per iteration, pipeline depth, warps
_SELECT_FUSED = False   # the one-program-per-row form is 2-8x SLOWER above 32K (tl.histogram is compute-bound per program): kept for reference
_SELECT_ROW_BLOCK = 4096
_SELECT_ROW_STAGES = 3
_SELECT_ROW_WARPS = 8
# score kernel tiling (tuned on GB300, 2026-09-24: sparq_dev/sparq_profile.py)
_SCORE_PPI = 8
_SCORE_STAGES = 2
_SCORE_WARPS = 8
# attention kernel tiling: BLOCK_N per head_dim class, loop stages, warps
_ATTN_BLOCK_N = {128: 128, 256: 64}
_ATTN_STAGES = 3
_ATTN_WARPS = {128: 4, 256: 4}
_NUM_SMS: Optional[int] = None


def _num_sms() -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _NUM_SMS


def _pow2_floor(x: int) -> int:
    return 1 << (max(1, int(x)).bit_length() - 1)


def _num_splits(rows: int, per_sm: int = 4, cap: int = 128) -> int:
    """Split factor over the sequence for ``rows`` (row, KV head) pairs; shape-only, so frozen per
    captured graph."""
    return max(1, min(cap, _pow2_floor((per_sm * _num_sms()) // max(1, rows))))


# --------------------------------------------------------------------------------------------
# side buffers: K stored sequence-contiguous, per-page value sums
# --------------------------------------------------------------------------------------------
@triton.jit
def _sparq_refresh_kernel(
    k_ptr,  # [slots, KV, TPB, D]
    v_ptr,  # [slots, KV, TPB, D]
    kt_ptr,  # [slots, KV, D, TPB]
    vsum_ptr,  # [slots, KV, D] fp32
    block_table_ptr,  # [num_reqs, max_blocks] raw slot ids
    lo_ptr,  # [num_reqs] first position written this step
    hi_ptr,  # [num_reqs] kv_len after the step
    stride_k_b,
    stride_k_h,
    stride_k_t,
    stride_v_b,
    stride_v_h,
    stride_v_t,
    stride_kt_b,
    stride_kt_h,
    stride_kt_d,
    stride_vs_b,
    stride_vs_h,
    stride_bt_r,
    TPB: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WRITE_KT: tl.constexpr,
    WRITE_VSUM: tl.constexpr,
):
    """One program rebuilds one PAGE of one (request, KV head) that intersects ``[lo, hi)``.

    The whole page is rebuilt from the cache (positions below ``hi``; the rest zero), so the same
    kernel serves prefill chunks and decode steps and the result never depends on what the page
    held before (preemption, page reuse).
    """
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)
    lo = tl.load(lo_ptr + pid_r)
    hi = tl.load(hi_ptr + pid_r)
    blk = lo // TPB + pid_b
    if (lo < hi) & (blk * TPB < hi):
        page = tl.load(block_table_ptr + pid_r * stride_bt_r + blk).to(tl.int64)
        off_t = tl.arange(0, TPB)
        off_d = tl.arange(0, BLOCK_D)
        d_mask = off_d < HEAD_DIM
        t_valid = blk * TPB + off_t < hi
        m = t_valid[:, None] & d_mask[None, :]
        if WRITE_KT:
            k = tl.load(
                k_ptr
                + page * stride_k_b
                + pid_h * stride_k_h
                + off_t[:, None] * stride_k_t
                + off_d[None, :],
                mask=m,
                other=0.0,
            )
            tl.store(
                kt_ptr
                + page * stride_kt_b
                + pid_h * stride_kt_h
                + off_d[None, :] * stride_kt_d
                + off_t[:, None],
                k,
                mask=d_mask[None, :],
            )
        if WRITE_VSUM:
            v = tl.load(
                v_ptr
                + page * stride_v_b
                + pid_h * stride_v_h
                + off_t[:, None] * stride_v_t
                + off_d[None, :],
                mask=m,
                other=0.0,
            ).to(tl.float32)
            tl.store(
                vsum_ptr + page * stride_vs_b + pid_h * stride_vs_h + off_d,
                tl.sum(v, axis=0),
                mask=d_mask,
            )


def sparq_refresh_max_blocks(new_tokens: int, tokens_per_block: int) -> int:
    """Most pages ``new_tokens`` consecutive positions can touch (grid bound, host value)."""
    if new_tokens <= 0:
        return 0
    return (new_tokens + 2 * tokens_per_block - 2) // tokens_per_block


def sparq_refresh_ranges(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kt: Optional[torch.Tensor],
    vsum: Optional[torch.Tensor],
    block_table: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    max_blocks_in_range: int,
) -> None:
    """Rebuild the SparQ side buffers of every page intersecting ``[lo[r], hi[r])``.

    ``k_cache``/``v_cache``: ``[slots, KV, TPB, D]``; ``kt``: ``[slots, KV, D, TPB]`` or ``None``;
    ``vsum``: ``[slots, KV, D]`` float32 or ``None``; ``lo``/``hi``: int32 ``[num_reqs]``.
    """
    if kt is None and vsum is None:
        return
    num_reqs = block_table.shape[0]
    if num_reqs == 0 or max_blocks_in_range <= 0:
        return
    _, num_kv_heads, tpb, head_dim = k_cache.shape
    if k_cache.stride(3) != 1 or v_cache.stride(3) != 1:
        raise ValueError("SparQ refresh needs unit-stride head_dim K/V views")
    if kt is not None and (kt.stride(3) != 1 or tuple(kt.shape[1:]) != (num_kv_heads, head_dim, tpb)):
        raise ValueError(f"kt must be [slots, {num_kv_heads}, {head_dim}, {tpb}] with unit token stride")
    if vsum is not None and (vsum.dtype != torch.float32 or vsum.stride(2) != 1):
        raise ValueError("vsum must be float32 with unit-stride head_dim")
    dummy_kt = kt if kt is not None else k_cache
    dummy_vs = vsum if vsum is not None else k_cache
    _sparq_refresh_kernel[(num_reqs, num_kv_heads, max_blocks_in_range)](
        k_cache,
        v_cache,
        dummy_kt,
        dummy_vs,
        block_table,
        lo,
        hi,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        dummy_kt.stride(0),
        dummy_kt.stride(1),
        dummy_kt.stride(2),
        dummy_vs.stride(0),
        dummy_vs.stride(1),
        block_table.stride(0),
        TPB=tpb,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        WRITE_KT=kt is not None,
        WRITE_VSUM=vsum is not None,
    )


# --------------------------------------------------------------------------------------------
# step 1: component selection (PyTorch; [T, H, D] sized)
# --------------------------------------------------------------------------------------------
@triton.jit
def _sparq_prepare_kernel(
    q_ptr,  # [T, H, D]
    idx_ptr,  # [T, KV, R] int32
    qsel_ptr,  # [T, H, R] (q dtype)
    hs_ptr,  # [T, H] fp32
    scale_log2,
    stride_q_t,
    stride_q_h,
    stride_ix_t,
    stride_ix_c,
    stride_qs_t,
    stride_qs_h,
    stride_hs_t,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    R: tl.constexpr,
):
    """One program per (row, KV head): step 1 of Algorithm 1 in one launch. ``|q|`` summed over the group's
    heads ranks the channels; the top ``R`` are taken in descending order, ties by the lower channel (as
    ``torch.argsort(descending=True, stable=True)``); ``qsel`` gathers them; ``hscale`` = scale / sqrt(coverage)."""
    t = tl.program_id(0)
    c = tl.program_id(1)
    off_h = tl.arange(0, BLOCK_H)
    h_mask = off_h < GROUP
    heads = c * GROUP + off_h
    off_d = tl.arange(0, BLOCK_D)
    d_mask = off_d < HEAD_DIM
    hd_mask = h_mask[:, None] & d_mask[None, :]
    q = tl.load(q_ptr + t * stride_q_t + heads[:, None] * stride_q_h + off_d[None, :], mask=hd_mask, other=0.0)
    qa = tl.abs(q.to(tl.float32))
    tot = tl.sum(qa, axis=0)  # [BLOCK_D] group-summed |q| per channel (0 past HEAD_DIM)
    den = tl.sum(qa, axis=1)  # [BLOCK_H]
    avail = d_mask
    num = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for i in tl.static_range(R):
        cand = tl.where(avail, tot, -1.0)
        m = tl.max(cand, axis=0)
        j = tl.min(tl.where(cand == m, off_d, BLOCK_D), axis=0)
        sel = off_d == j
        avail = avail & (off_d != j)
        col = tl.sum(tl.where(sel[None, :], q, 0.0), axis=1)  # [BLOCK_H] q[:, j] in q's dtype semantics
        num += tl.sum(tl.where(sel[None, :], qa, 0.0), axis=1)
        tl.store(idx_ptr + t * stride_ix_t + c * stride_ix_c + i, j.to(tl.int32))
        tl.store(qsel_ptr + t * stride_qs_t + heads * stride_qs_h + i, col.to(qsel_ptr.dtype.element_ty),
                 mask=h_mask)
    tiny = 1.1754943508222875e-38
    cov = tl.where(den > 0, num / tl.maximum(den, tiny), 1.0)
    hs = scale_log2 * tl.rsqrt(tl.maximum(cov, tiny))
    tl.store(hs_ptr + t * stride_hs_t + heads, hs, mask=h_mask)


def sparq_prepare_query(
    q: torch.Tensor, num_kv_heads: int, rank: int, sm_scale: float, need_masked_q: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Step 1 of Algorithm 1 for ``q [T, H, D]``.

    Returns ``(idx1 [T, KV, r] int32, qsel [T, H, r] (q dtype), hscale [T, H] float32,
    q_masked [T, H, D] or None)``. ``hscale = sm_scale * log2(e) / sqrt(coverage)`` turns a raw
    ``q[i1] . k[i1]`` into a log2-unit approximate logit. ``q_masked`` (reallocation only) is ``q``
    with every component outside ``i1`` zeroed, for re-scoring gathered keys.

    One fused Triton launch (2026-09-27; the ten-op torch version, kept as ``_sparq_prepare_query_torch``
    for the reference tests, cost ~50 us per layer at every size); ``need_masked_q`` takes the torch path.
    """
    if need_masked_q:
        return _sparq_prepare_query_torch(q, num_kv_heads, rank, sm_scale, need_masked_q)
    t, h, d = q.shape
    g = h // num_kv_heads
    reserve = torch.cuda.is_current_stream_capturing()
    mb = get_memory_buffers()
    idx = mb.get_buffer([t, num_kv_heads, rank], torch.int32, buffer_name="sparq_idx1", reserve_buffer=reserve)
    qsel = mb.get_buffer([t, h, rank], q.dtype, buffer_name="sparq_qsel", reserve_buffer=reserve)
    hscale = mb.get_buffer([t, h], torch.float32, buffer_name="sparq_hscale", reserve_buffer=reserve)
    _sparq_prepare_kernel[(t, num_kv_heads)](
        q, idx, qsel, hscale, sm_scale * LOG2E, q.stride(0), q.stride(1), idx.stride(0), idx.stride(1),
        qsel.stride(0), qsel.stride(1), hscale.stride(0),
        GROUP=g, BLOCK_H=max(16, triton.next_power_of_2(g)), HEAD_DIM=d, BLOCK_D=triton.next_power_of_2(d),
        R=rank, num_warps=4)
    return idx, qsel, hscale, None


def _sparq_prepare_query_torch(
    q: torch.Tensor, num_kv_heads: int, rank: int, sm_scale: float, need_masked_q: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """The torch form of ``sparq_prepare_query`` (the reference; also the reallocation path)."""
    t, h, d = q.shape
    g = h // num_kv_heads
    qa = q.float().abs().view(t, num_kv_heads, g, d)
    idx = torch.argsort(qa.sum(2), dim=-1, descending=True, stable=True)[..., :rank]  # [T,KV,r]
    idx_g = idx[:, :, None, :].expand(t, num_kv_heads, g, rank)
    qsel = q.view(t, num_kv_heads, g, d).gather(-1, idx_g).reshape(t, h, rank).contiguous()
    num = qa.gather(-1, idx_g).sum(-1)
    den = qa.sum(-1)
    coverage = torch.where(den > 0, num / den.clamp_min(torch.finfo(torch.float32).tiny), 1.0)
    hscale = (sm_scale * LOG2E) * torch.rsqrt(coverage.clamp_min(torch.finfo(torch.float32).tiny))
    q_masked = None
    if need_masked_q:
        keep = torch.zeros((t, num_kv_heads, d), dtype=torch.bool, device=q.device)
        keep.scatter_(-1, idx, True)
        q_masked = torch.where(
            keep[:, :, None, :], q.view(t, num_kv_heads, g, d), torch.zeros_like(q.view(t, num_kv_heads, g, d))
        ).reshape(t, h, d).contiguous()
    return idx.to(torch.int32).contiguous(), qsel, hscale.reshape(t, h).contiguous(), q_masked


# --------------------------------------------------------------------------------------------
# step 1 (cont.) + step 2 scores
# --------------------------------------------------------------------------------------------
@triton.jit
def _k_rule(S, FIXED_K: tl.constexpr, MIN_K: tl.constexpr, RATIO: tl.constexpr):
    if FIXED_K > 0:
        k = S * 0 + FIXED_K
    else:
        k = tl.maximum((S + RATIO) // (2 * RATIO), MIN_K)
    return k


@triton.jit
def _sparq_score_kernel(
    qsel_ptr,  # [T, H, R]
    idx_ptr,  # [T, KV, R] int32
    hs_ptr,  # [T, H] fp32 log2-unit scale
    kx_ptr,  # twice: kt [slots, KV, D, TPB]; once: k [slots, KV, TPB, D]
    bt_ptr,  # [num_reqs, max_blocks]
    req_ptr,  # [T] int32 request row of each decode token
    len_ptr,  # [T] int32 kv length (current token included)
    stats_ptr,  # [T, H, 2] fp32 merged (m, log2 Z)            (pass 1, PROB)
    part_ptr,  # [T, H, NSPLIT, 2] fp32 partial (m, Z)        (pass 0)
    score_ptr,  # [KV, T, SMAX] fp32 group score               (pass 1)
    stride_qs_t,
    stride_qs_h,
    stride_ix_t,
    stride_ix_c,
    stride_hs_t,
    stride_kx_b,
    stride_kx_h,
    stride_kx_x,
    stride_bt_r,
    stride_st_t,
    stride_st_h,
    stride_pt_t,
    stride_pt_h,
    stride_pt_s,
    stride_sc_c,
    stride_sc_t,
    GROUP: tl.constexpr,
    R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TPB: tl.constexpr,
    NSPLIT: tl.constexpr,
    PASS: tl.constexpr,  # 0 = per-head softmax statistics, 1 = group scores
    PROB: tl.constexpr,  # 1 = "sum_prob" group score, 0 = "sum_logit"
    LAYOUT_TWICE: tl.constexpr,
    FIXED_K: tl.constexpr,
    MIN_K: tl.constexpr,
    RATIO: tl.constexpr,
    LOC_NUM: tl.constexpr,
    LOC_DEN: tl.constexpr,
    PPI: tl.constexpr,  # pages per loop iteration
    NUM_STAGES: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    req = tl.load(req_ptr + t)
    n_blocks = (S + TPB - 1) // TPB
    per = ((n_blocks + NSPLIT - 1) // NSPLIT + PPI - 1) // PPI * PPI
    b0 = sp * per
    b1 = tl.minimum(b0 + per, n_blocks)

    off_h = tl.arange(0, BLOCK_H)
    h_mask = off_h < GROUP
    heads = c * GROUP + off_h
    off_r = tl.arange(0, R)
    off_t = tl.arange(0, TPB)
    q = tl.load(
        qsel_ptr + t * stride_qs_t + heads[:, None] * stride_qs_h + off_r[None, :],
        mask=h_mask[:, None],
        other=0.0,
    )
    idx = tl.load(idx_ptr + t * stride_ix_t + c * stride_ix_c + off_r).to(tl.int64)
    hs = tl.load(hs_ptr + t * stride_hs_t + heads, mask=h_mask, other=0.0)

    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    z_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    st_m = tl.zeros((BLOCK_H,), dtype=tl.float32)
    st_lz = tl.zeros((BLOCK_H,), dtype=tl.float32)
    loc_start = S
    if PASS == 1:
        if PROB:
            st_m = tl.load(stats_ptr + t * stride_st_t + heads * stride_st_h, mask=h_mask, other=0.0)
            st_lz = tl.load(
                stats_ptr + t * stride_st_t + heads * stride_st_h + 1, mask=h_mask, other=0.0
            )
        k_row = _k_rule(S, FIXED_K, MIN_K, RATIO)
        loc = tl.minimum(k_row * LOC_NUM // LOC_DEN, tl.minimum(k_row, S))
        loc_start = S - loc

    kx_base = kx_ptr + c * stride_kx_h
    off_p = tl.arange(0, PPI)
    for b in tl.range(b0, b1, PPI, num_stages=NUM_STAGES):
        pb = b + off_p
        pmask = pb < b1
        page = tl.load(bt_ptr + req * stride_bt_r + pb, mask=pmask, other=0).to(tl.int64)
        pos = tl.reshape(pb[:, None] * TPB + off_t[None, :], (PPI * TPB,))
        t_valid = pos < S
        if LAYOUT_TWICE:
            ks = tl.load(
                kx_base
                + page[None, :, None] * stride_kx_b
                + idx[:, None, None] * stride_kx_x
                + off_t[None, None, :],
                mask=pmask[None, :, None],
                other=0.0,
            )
            ks = tl.reshape(ks, (R, PPI * TPB))
        else:
            ks = tl.load(
                kx_base
                + page[:, None, None] * stride_kx_b
                + off_t[None, :, None] * stride_kx_x
                + idx[None, None, :],
                mask=pmask[:, None, None],
                other=0.0,
            )
            ks = tl.trans(tl.reshape(ks, (PPI * TPB, R)))
        if R >= 16:
            logit = tl.dot(q, ks)
        else:
            logit = tl.sum(q.to(tl.float32)[:, :, None] * ks.to(tl.float32)[None, :, :], axis=1)
        logit = logit * hs[:, None]
        logit = tl.where(t_valid[None, :], logit, float("-inf"))
        if PASS == 0:
            m_new = tl.maximum(m_i, tl.max(logit, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            z_i = z_i * tl.exp2(m_i - m_safe) + tl.sum(tl.exp2(logit - m_safe[:, None]), axis=1)
            m_i = m_new
        else:
            if PROB:
                a = logit - st_m[:, None] - st_lz[:, None]
                a = tl.where(h_mask[:, None], a, float("-inf"))
                a_max = tl.max(a, axis=0)
                a_safe = tl.where(a_max == float("-inf"), 0.0, a_max)
                u = a_safe + tl.log2(tl.sum(tl.exp2(a - a_safe[None, :]), axis=0))
            else:
                u = tl.sum(tl.where(h_mask[:, None], logit, 0.0), axis=0)
            u = tl.where(pos >= loc_start, float("inf"), u)
            tl.store(score_ptr + c * stride_sc_c + t * stride_sc_t + pos, u, mask=t_valid)
    if PASS == 0:
        p_base = part_ptr + t * stride_pt_t + heads * stride_pt_h + sp * stride_pt_s
        tl.store(p_base, m_i, mask=h_mask)
        tl.store(p_base + 1, z_i, mask=h_mask)


# --------------------------------------------------------------------------------------------
# step 2: exact per-row top-k (radix select on order-preserving keys)
# --------------------------------------------------------------------------------------------
@triton.jit
def _ordered_key(x):
    """fp32 -> uint32 with the same order (negative values flipped, sign bit set on the rest)."""
    b = x.to(tl.int32, bitcast=True)
    k = b ^ ((b >> 31) | -2147483648)
    return k.to(tl.uint32, bitcast=True)


@triton.jit
def _row_range(S, sp, NSPLIT: tl.constexpr, BLOCK: tl.constexpr):
    nblk = (S + BLOCK - 1) // BLOCK
    per = ((nblk + NSPLIT - 1) // NSPLIT) * BLOCK
    p0 = sp * per
    p1 = tl.minimum(p0 + per, S)
    return p0, p1


@triton.jit
def _scan_digit(hist_row_ptr, k_rem, NB: tl.constexpr):
    """The radix-select step on one digit's histogram: the bin holding the k_rem-th largest element and
    how many elements sit strictly above that bin (``k_rem`` shrinks by that many)."""
    bins = tl.arange(0, NB)
    cnt = tl.load(hist_row_ptr + bins)
    total = tl.sum(cnt, axis=0)
    ge = total - tl.cumsum(cnt, axis=0) + cnt  # elements whose digit is >= bin
    b_star = tl.max(tl.where(ge >= k_rem, bins, -1), axis=0)
    above = tl.sum(tl.where(bins > b_star, cnt, 0), axis=0)
    return b_star, above


@triton.jit
def _sparq_hist_kernel(
    score_ptr,
    len_ptr,
    state_ptr,  # [KV, T, 4] int32: prefix bits, k remaining, k_eff, (unused)
    hist_ptr,  # [KV, T, NB] int32 (this digit)
    prev_ptr,  # [KV, T, NB] int32 the previous digit's histogram (DIGIT >= 1: its scan is done here)
    nsel_ptr,  # [KV, T] int32 (written at DIGIT 1)
    stride_sc_c,
    stride_sc_t,
    stride_s_c,
    stride_s_t,
    stride_h_c,
    stride_h_t,
    stride_n_c,
    DIGIT: tl.constexpr,
    NSPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
    FIXED_K: tl.constexpr,
    MIN_K: tl.constexpr,
    RATIO: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    p0, p1 = _row_range(S, sp, NSPLIT, BLOCK)
    st = state_ptr + c * stride_s_c + t * stride_s_t
    # the previous digit's scan, recomputed by every program of the row (2048 bins: cheaper than a launch);
    # program 0 of the row records it for the next kernels
    if DIGIT == 0:
        prefix = tl.zeros((), dtype=tl.int32).to(tl.uint32, bitcast=True)
    elif DIGIT == 1:
        k_eff = tl.minimum(_k_rule(S, FIXED_K, MIN_K, RATIO), S)
        b0, above0 = _scan_digit(prev_ptr + c * stride_h_c + t * stride_h_t, k_eff, NB)
        prefix_i = b0 << 21
        prefix = prefix_i.to(tl.uint32, bitcast=True)
        if sp == 0:
            tl.store(nsel_ptr + c * stride_n_c + t, k_eff)
            tl.store(st + 2, k_eff)
            tl.store(st, prefix_i)
            tl.store(st + 1, k_eff - above0)
    else:
        prefix0 = tl.load(st)
        k_rem1 = tl.load(st + 1)
        b1, above1 = _scan_digit(prev_ptr + c * stride_h_c + t * stride_h_t, k_rem1, NB)
        prefix_i = prefix0 | (b1 << 10)
        prefix = prefix_i.to(tl.uint32, bitcast=True)
        if sp == 0:
            tl.store(st, prefix_i)
            tl.store(st + 1, k_rem1 - above1)
    acc = tl.zeros((NB,), dtype=tl.int32)
    row = score_ptr + c * stride_sc_c + t * stride_sc_t
    for p in range(p0, p1, BLOCK):
        offs = p + tl.arange(0, BLOCK)
        m = offs < p1
        key = _ordered_key(tl.load(row + offs, mask=m, other=0.0))
        if DIGIT == 0:
            d = key >> 21
            match = m
        elif DIGIT == 1:
            d = (key >> 10) & 2047
            match = m & ((key >> 21) == (prefix >> 21))
        else:
            d = key & 1023
            match = m & ((key >> 10) == (prefix >> 10))
        acc += tl.histogram(d.to(tl.int32), NB, mask=match)
    bins = tl.arange(0, NB)
    tl.atomic_add(hist_ptr + c * stride_h_c + t * stride_h_t + bins, acc, mask=acc > 0)


@triton.jit
def _sparq_scan_kernel(
    hist_ptr,
    len_ptr,
    state_ptr,
    nsel_ptr,  # [KV, T] int32
    stride_h_c,
    stride_h_t,
    stride_s_c,
    stride_s_t,
    stride_n_c,
    DIGIT: tl.constexpr,
    NB: tl.constexpr,
    FIXED_K: tl.constexpr,
    MIN_K: tl.constexpr,
    RATIO: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1)
    st = state_ptr + c * stride_s_c + t * stride_s_t
    if DIGIT == 0:
        S = tl.load(len_ptr + t)
        k_eff = tl.minimum(_k_rule(S, FIXED_K, MIN_K, RATIO), S)
        k_rem = k_eff
        prefix = tl.zeros((), dtype=tl.int32)
        tl.store(nsel_ptr + c * stride_n_c + t, k_eff)
        tl.store(st + 2, k_eff)
    else:
        prefix = tl.load(st)
        k_rem = tl.load(st + 1)
    if DIGIT == 0:
        shift = 21
    elif DIGIT == 1:
        shift = 10
    else:
        shift = 0
    bins = tl.arange(0, NB)
    cnt = tl.load(hist_ptr + c * stride_h_c + t * stride_h_t + bins)
    total = tl.sum(cnt, axis=0)
    ge = total - tl.cumsum(cnt, axis=0) + cnt  # elements whose digit is >= bin
    b_star = tl.max(tl.where(ge >= k_rem, bins, -1), axis=0)
    above = tl.sum(tl.where(bins > b_star, cnt, 0), axis=0)
    tl.store(st, prefix | (b_star << shift))
    tl.store(st + 1, k_rem - above)


@triton.jit
def _sparq_count_kernel(
    score_ptr,
    len_ptr,
    state_ptr,
    count_ptr,  # [KV, T, NSPLIT, 2] int32
    prev_ptr,  # [KV, T, NB] int32 the last digit's histogram (its scan is done here)
    stride_sc_c,
    stride_sc_t,
    stride_s_c,
    stride_s_t,
    stride_ct_c,
    stride_ct_t,
    stride_h_c,
    stride_h_t,
    NSPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    p0, p1 = _row_range(S, sp, NSPLIT, BLOCK)
    st = state_ptr + c * stride_s_c + t * stride_s_t
    prefix1 = tl.load(st)
    k_rem2 = tl.load(st + 1)
    b2, above2 = _scan_digit(prev_ptr + c * stride_h_c + t * stride_h_t, k_rem2, NB)
    thr_i = prefix1 | b2
    thr = thr_i.to(tl.uint32, bitcast=True)
    if sp == 0:
        tl.store(st, thr_i)
        tl.store(st + 1, k_rem2 - above2)
    row = score_ptr + c * stride_sc_c + t * stride_sc_t
    n_gt = tl.zeros((), dtype=tl.int32)
    n_eq = tl.zeros((), dtype=tl.int32)
    for p in range(p0, p1, BLOCK):
        offs = p + tl.arange(0, BLOCK)
        m = offs < p1
        key = _ordered_key(tl.load(row + offs, mask=m, other=0.0))
        n_gt += tl.sum((m & (key > thr)).to(tl.int32), axis=0)
        n_eq += tl.sum((m & (key == thr)).to(tl.int32), axis=0)
    base = count_ptr + c * stride_ct_c + t * stride_ct_t + sp * 2
    tl.store(base, n_gt)
    tl.store(base + 1, n_eq)


@triton.jit
def _sparq_write_kernel(
    score_ptr,
    len_ptr,
    state_ptr,
    count_ptr,
    out_ptr,  # [KV, T, KCAP] int32 selected positions
    stride_sc_c,
    stride_sc_t,
    stride_s_c,
    stride_s_t,
    stride_ct_c,
    stride_ct_t,
    stride_o_c,
    stride_o_t,
    KCAP,
    NSPLIT: tl.constexpr,
    NSPLIT_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    p0, p1 = _row_range(S, sp, NSPLIT, BLOCK)
    st = state_ptr + c * stride_s_c + t * stride_s_t
    thr = tl.load(st).to(tl.uint32, bitcast=True)
    k_rem = tl.load(st + 1)
    k_eff = tl.load(st + 2)
    splits = tl.arange(0, NSPLIT_P2)
    cbase = count_ptr + c * stride_ct_c + t * stride_ct_t + splits * 2
    gts = tl.load(cbase, mask=splits < NSPLIT, other=0)
    eqs = tl.load(cbase + 1, mask=splits < NSPLIT, other=0)
    gt_off = tl.sum(tl.where(splits < sp, gts, 0), axis=0)
    eq_before = tl.sum(tl.where(splits < sp, eqs, 0), axis=0)
    eq_quota = tl.maximum(k_rem - eq_before, 0)
    tie_off = (k_eff - k_rem) + eq_before
    row = score_ptr + c * stride_sc_c + t * stride_sc_t
    out = out_ptr + c * stride_o_c + t * stride_o_t
    gt_run = tl.zeros((), dtype=tl.int32)
    eq_run = tl.zeros((), dtype=tl.int32)
    for p in range(p0, p1, BLOCK):
        offs = p + tl.arange(0, BLOCK)
        m = offs < p1
        key = _ordered_key(tl.load(row + offs, mask=m, other=0.0))
        is_gt = m & (key > thr)
        is_eq = m & (key == thr)
        gi = is_gt.to(tl.int32)
        ei = is_eq.to(tl.int32)
        dst = gt_off + gt_run + tl.cumsum(gi, axis=0) - 1
        tl.store(out + dst, offs, mask=is_gt & (dst < KCAP))
        eq_rank = eq_run + tl.cumsum(ei, axis=0) - 1
        take = is_eq & (eq_rank < eq_quota)
        dst_eq = tie_off + eq_rank
        tl.store(out + dst_eq, offs, mask=take & (dst_eq < KCAP))
        gt_run += tl.sum(gi, axis=0)
        eq_run += tl.sum(ei, axis=0)


@triton.jit
def _sparq_topk_row_kernel(
    score_ptr,
    len_ptr,
    out_ptr,  # [KV, T, KCAP] int32 selected positions
    nsel_ptr,  # [KV, T] int32
    stride_sc_c,
    stride_sc_t,
    stride_o_c,
    stride_o_t,
    stride_n_c,
    KCAP,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
    FIXED_K: tl.constexpr,
    MIN_K: tl.constexpr,
    RATIO: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """The exact per-row top-k in ONE program per (row, KV head): three radix digits (11 / 11 / 10 bits of the
    order-preserving key, 2048 bins) and the final write, four passes over the row's fp32 scores, no atomics and
    no inter-program state. Same result as the split form (strictly-greater positions in order, then ties in
    order): the selection rule is untouched, only its cost (2026-09-27)."""
    t = tl.program_id(0)
    c = tl.program_id(1)
    S = tl.load(len_ptr + t)
    k_eff = tl.minimum(_k_rule(S, FIXED_K, MIN_K, RATIO), S)
    row = score_ptr + c * stride_sc_c + t * stride_sc_t
    bins = tl.arange(0, NB)
    offs0 = tl.arange(0, BLOCK)
    prefix = tl.zeros((), dtype=tl.int32)
    k_rem = k_eff
    for digit in tl.static_range(3):
        acc = tl.zeros((NB,), dtype=tl.int32)
        pre = prefix.to(tl.uint32, bitcast=True)
        for p in tl.range(0, S, BLOCK, num_stages=NUM_STAGES):
            offs = p + offs0
            m = offs < S
            key = _ordered_key(tl.load(row + offs, mask=m, other=0.0))
            if digit == 0:
                d = key >> 21
                match = m
            elif digit == 1:
                d = (key >> 10) & 2047
                match = m & ((key >> 21) == (pre >> 21))
            else:
                d = key & 1023
                match = m & ((key >> 10) == (pre >> 10))
            acc += tl.histogram(d.to(tl.int32), NB, mask=match)
        total = tl.sum(acc, axis=0)
        ge = total - tl.cumsum(acc, axis=0) + acc
        b_star = tl.max(tl.where(ge >= k_rem, bins, -1), axis=0)
        above = tl.sum(tl.where(bins > b_star, acc, 0), axis=0)
        if digit == 0:
            prefix = prefix | (b_star << 21)
        elif digit == 1:
            prefix = prefix | (b_star << 10)
        else:
            prefix = prefix | b_star
        k_rem = k_rem - above
    thr = prefix.to(tl.uint32, bitcast=True)
    tie_off = k_eff - k_rem
    out = out_ptr + c * stride_o_c + t * stride_o_t
    gt_run = tl.zeros((), dtype=tl.int32)
    eq_run = tl.zeros((), dtype=tl.int32)
    for p in tl.range(0, S, BLOCK, num_stages=NUM_STAGES):
        offs = p + offs0
        m = offs < S
        key = _ordered_key(tl.load(row + offs, mask=m, other=0.0))
        is_gt = m & (key > thr)
        is_eq = m & (key == thr)
        gi = is_gt.to(tl.int32)
        ei = is_eq.to(tl.int32)
        dst = gt_run + tl.cumsum(gi, axis=0) - 1
        tl.store(out + dst, offs, mask=is_gt & (dst < KCAP))
        eq_rank = eq_run + tl.cumsum(ei, axis=0) - 1
        take = is_eq & (eq_rank < k_rem)
        dst_eq = tie_off + eq_rank
        tl.store(out + dst_eq, offs, mask=take & (dst_eq < KCAP))
        gt_run += tl.sum(gi, axis=0)
        eq_run += tl.sum(ei, axis=0)
    tl.store(nsel_ptr + c * stride_n_c + t, k_eff)


# --------------------------------------------------------------------------------------------
# step 2 (cont.) + step 3: attention over the selected positions, mean-value mixing
# --------------------------------------------------------------------------------------------
@triton.jit
def _sparq_vmean_kernel(
    vsum_ptr,  # [slots, KV, D] fp32
    bt_ptr,
    req_ptr,
    len_ptr,
    vbar_ptr,  # [T, KV, D] fp32
    stride_vs_b,
    stride_vs_h,
    stride_bt_r,
    stride_vb_t,
    stride_vb_c,
    TPB: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1)
    S = tl.load(len_ptr + t)
    req = tl.load(req_ptr + t)
    nb = (S + TPB - 1) // TPB
    off_d = tl.arange(0, BLOCK_D)
    off_p = tl.arange(0, BLOCK_P)
    d_mask = off_d < HEAD_DIM
    acc = tl.zeros((BLOCK_P, BLOCK_D), dtype=tl.float32)
    for b in range(0, nb, BLOCK_P):
        pm = b + off_p < nb
        pages = tl.load(bt_ptr + req * stride_bt_r + b + off_p, mask=pm, other=0).to(tl.int64)
        acc += tl.load(
            vsum_ptr + pages[:, None] * stride_vs_b + c * stride_vs_h + off_d[None, :],
            mask=pm[:, None] & d_mask[None, :],
            other=0.0,
        )
    vbar = tl.sum(acc, axis=0) / tl.maximum(S, 1).to(tl.float32)
    tl.store(vbar_ptr + t * stride_vb_t + c * stride_vb_c + off_d, vbar, mask=d_mask)


@triton.jit
def _sparq_attn_kernel(
    q_ptr,  # [T, H, D]
    qm_ptr,  # [T, H, D] q restricted to i1 (REALLOC)
    hs_ptr,  # [T, H] fp32 log2-unit approximate scale (REALLOC)
    stats_ptr,  # [T, H, 2] fp32 (m, log2 Z) of the approximate softmax (REALLOC)
    k_ptr,  # [slots, KV, TPB, D]
    v_ptr,
    bt_ptr,
    req_ptr,
    idx_ptr,  # [KV, T, KCAP] int32
    nsel_ptr,  # [KV, T] int32
    o_ptr,  # [NCHUNK, T, H, D] fp32 partial outputs (normalised)
    lse_ptr,  # [NCHUNK, T, H] fp32 (log2)
    a_ptr,  # [NCHUNK, T, H] fp32 partial alpha (REALLOC)
    sm_scale_log2,
    T,
    stride_q_t,
    stride_q_h,
    stride_hs_t,
    stride_st_t,
    stride_st_h,
    stride_k_b,
    stride_k_h,
    stride_k_t,
    stride_v_b,
    stride_v_h,
    stride_v_t,
    stride_bt_r,
    stride_ix_c,
    stride_ix_t,
    stride_n_c,
    stride_o_ch,
    stride_o_t,
    stride_o_h,
    stride_l_ch,
    stride_l_t,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TPB: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NCHUNK: tl.constexpr,
    REALLOC: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    c = tl.program_id(1)
    t = pid % T
    ch = pid // T
    n = tl.load(nsel_ptr + c * stride_n_c + t)
    req = tl.load(req_ptr + t)
    nblk = (n + BLOCK_N - 1) // BLOCK_N
    per = ((nblk + NCHUNK - 1) // NCHUNK) * BLOCK_N
    j0 = ch * per
    j1 = tl.minimum(j0 + per, n)

    off_h = tl.arange(0, BLOCK_H)
    h_mask = off_h < GROUP
    heads = c * GROUP + off_h
    off_d = tl.arange(0, BLOCK_D)
    d_mask = off_d < HEAD_DIM
    hd_mask = h_mask[:, None] & d_mask[None, :]
    q = tl.load(q_ptr + t * stride_q_t + heads[:, None] * stride_q_h + off_d[None, :], mask=hd_mask, other=0.0)
    if REALLOC:
        qm = tl.load(
            qm_ptr + t * stride_q_t + heads[:, None] * stride_q_h + off_d[None, :], mask=hd_mask, other=0.0
        )
        hs = tl.load(hs_ptr + t * stride_hs_t + heads, mask=h_mask, other=0.0)
        st_m = tl.load(stats_ptr + t * stride_st_t + heads * stride_st_h, mask=h_mask, other=0.0)
        st_lz = tl.load(stats_ptr + t * stride_st_t + heads * stride_st_h + 1, mask=h_mask, other=0.0)
    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
    alpha = tl.zeros((BLOCK_H,), dtype=tl.float32)
    idx_row = idx_ptr + c * stride_ix_c + t * stride_ix_t
    bt_row = bt_ptr + req * stride_bt_r
    off_n = tl.arange(0, BLOCK_N)
    for j in tl.range(j0, j1, BLOCK_N, num_stages=NUM_STAGES):
        jn = j + off_n
        valid = jn < j1
        pos = tl.load(idx_row + jn, mask=valid, other=0)
        page = tl.load(bt_row + pos // TPB, mask=valid, other=0).to(tl.int64)
        slot = pos % TPB
        kv_mask = valid[:, None] & d_mask[None, :]
        k = tl.load(
            k_ptr + page[:, None] * stride_k_b + c * stride_k_h + slot[:, None] * stride_k_t + off_d[None, :],
            mask=kv_mask,
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        qk = tl.where(valid[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(qk - m_safe[:, None])
        corr = tl.exp2(m_i - m_safe)
        l_i = l_i * corr + tl.sum(p, axis=1)
        acc = acc * corr[:, None]
        v = tl.load(
            v_ptr + page[:, None] * stride_v_b + c * stride_v_h + slot[:, None] * stride_v_t + off_d[None, :],
            mask=kv_mask,
            other=0.0,
        )
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new
        if REALLOC:
            la = tl.dot(qm, tl.trans(k)) * hs[:, None]
            pa = tl.exp2(la - st_m[:, None] - st_lz[:, None])
            alpha += tl.sum(tl.where(valid[None, :], pa, 0.0), axis=1)
    has = l_i > 0
    out = acc / tl.where(has, l_i, 1.0)[:, None]
    lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
    tl.store(
        o_ptr + ch * stride_o_ch + t * stride_o_t + heads[:, None] * stride_o_h + off_d[None, :],
        out,
        mask=hd_mask,
    )
    tl.store(lse_ptr + ch * stride_l_ch + t * stride_l_t + heads, lse, mask=h_mask)
    if REALLOC:
        tl.store(a_ptr + ch * stride_l_ch + t * stride_l_t + heads, alpha, mask=h_mask)


@triton.jit
def _sparq_merge_kernel(
    o_ptr,
    lse_ptr,
    a_ptr,
    vbar_ptr,  # [T, KV, D] fp32
    out_ptr,  # [T, H, D]
    stride_o_ch,
    stride_o_t,
    stride_o_h,
    stride_l_ch,
    stride_l_t,
    stride_vb_t,
    stride_vb_c,
    stride_out_t,
    stride_out_h,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NCHUNK: tl.constexpr,
    REALLOC: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    off_c = tl.arange(0, NCHUNK)
    off_d = tl.arange(0, BLOCK_D)
    d_mask = off_d < HEAD_DIM
    o = tl.load(
        o_ptr + off_c[:, None] * stride_o_ch + t * stride_o_t + h * stride_o_h + off_d[None, :],
        mask=d_mask[None, :],
        other=0.0,
    )
    lse = tl.load(lse_ptr + off_c * stride_l_ch + t * stride_l_t + h)
    lmax = tl.max(lse, axis=0)
    lmax = tl.where(lmax == float("-inf"), 0.0, lmax)
    w = tl.exp2(lse - lmax)
    den = tl.sum(w, axis=0)
    w = w / tl.where(den > 0, den, 1.0)
    y = tl.sum(o * w[:, None], axis=0)
    if REALLOC:
        alpha = tl.sum(tl.load(a_ptr + off_c * stride_l_ch + t * stride_l_t + h), axis=0)
        vbar = tl.load(vbar_ptr + t * stride_vb_t + (h // GROUP) * stride_vb_c + off_d, mask=d_mask, other=0.0)
        y = alpha * y + (1.0 - alpha) * vbar
    tl.store(out_ptr + t * stride_out_t + h * stride_out_h + off_d, y.to(out_ptr.dtype.element_ty), mask=d_mask)


# --------------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------------
class SparQDecodeBuffers:
    """Scratch for one decode step, from the persistent arena (stable addresses under graphs)."""

    def __init__(self, *, t: int, h: int, kv: int, smax: int, kcap: int, nsplit: int, nchunk: int, d: int, device):
        reserve = torch.cuda.is_current_stream_capturing()
        mb = get_memory_buffers()

        def buf(shape, dtype, name):
            return mb.get_buffer(list(shape), dtype, buffer_name=f"sparq_{name}", reserve_buffer=reserve)

        self.scores = buf((kv, t, smax), torch.float32, "scores")
        self.part = buf((t, h, nsplit, 2), torch.float32, "stats_part")
        self.stats = buf((t, h, 2), torch.float32, "stats")
        self.hist = buf((3, kv, t, _NUM_BINS), torch.int32, "hist")
        self.state = buf((kv, t, 4), torch.int32, "state")
        self.counts = buf((kv, t, nsplit, 2), torch.int32, "counts")
        self.idx = buf((kv, t, kcap), torch.int32, "idx")
        self.nsel = buf((kv, t), torch.int32, "nsel")
        self.o_part = buf((nchunk, t, h, d), torch.float32, "o_part")
        self.lse_part = buf((nchunk, t, h), torch.float32, "lse_part")
        self.a_part = buf((nchunk, t, h), torch.float32, "a_part")
        self.vbar = buf((t, kv, d), torch.float32, "vbar")


def _merge_stats(part: torch.Tensor, stats: torch.Tensor) -> None:
    """``part [T, H, NSPLIT, 2]`` (m, Z) -> ``stats [T, H, 2]`` (m, log2 Z) in place."""
    m = part[..., 0].amax(dim=-1)
    m_safe = torch.where(torch.isinf(m), torch.zeros_like(m), m)
    z = (part[..., 1] * torch.exp2(part[..., 0] - m_safe[..., None])).sum(-1)
    stats[..., 0].copy_(m_safe)
    stats[..., 1].copy_(torch.log2(z))


def sparq_select_positions(
    scores: torch.Tensor,
    kv_lens: torch.Tensor,
    bufs: SparQDecodeBuffers,
    *,
    fixed_k: int,
    min_k: int,
    ratio: int,
    nsplit: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-row top-k of ``scores [KV, T, SMAX]`` over each row's first ``kv_lens[t]`` entries.

    Returns ``(idx [KV, T, KCAP] int32, nsel [KV, T] int32)``: the first ``nsel`` entries of each row
    are the selected positions (strictly-greater ones in position order, then threshold ties in
    position order).
    """
    kv, t, _ = scores.shape
    kcap = bufs.idx.shape[-1]
    if _SELECT_FUSED:
        # one program per (row, KV head): four passes over the row's scores, one launch (2026-09-27)
        _sparq_topk_row_kernel[(t, kv)](
            scores, kv_lens, bufs.idx, bufs.nsel, scores.stride(0), scores.stride(1), bufs.idx.stride(0),
            bufs.idx.stride(1), bufs.nsel.stride(0), kcap, BLOCK=_SELECT_ROW_BLOCK, NB=_NUM_BINS, FIXED_K=fixed_k,
            MIN_K=min_k, RATIO=ratio, NUM_STAGES=_SELECT_ROW_STAGES, num_warps=_SELECT_ROW_WARPS)
        return bufs.idx, bufs.nsel
    bufs.hist.zero_()
    grid_split = (t, kv, nsplit)
    # 6 launches (2026-09-27; was 10): each digit's scan runs in the prologue of the next pass, by every program
    # of the row (2048 bins), instead of in its own launch; the selection is unchanged
    common_hist = dict(NSPLIT=nsplit, BLOCK=_SELECT_BLOCK, NB=_NUM_BINS, FIXED_K=fixed_k, MIN_K=min_k, RATIO=ratio,
                       num_warps=8)
    for digit in range(3):
        hist = bufs.hist[digit]
        prev = bufs.hist[max(digit - 1, 0)]
        _sparq_hist_kernel[grid_split](
            scores,
            kv_lens,
            bufs.state,
            hist,
            prev,
            bufs.nsel,
            scores.stride(0),
            scores.stride(1),
            bufs.state.stride(0),
            bufs.state.stride(1),
            hist.stride(0),
            hist.stride(1),
            bufs.nsel.stride(0),
            DIGIT=digit,
            **common_hist,
        )
    _sparq_count_kernel[grid_split](
        scores,
        kv_lens,
        bufs.state,
        bufs.counts,
        bufs.hist[2],
        scores.stride(0),
        scores.stride(1),
        bufs.state.stride(0),
        bufs.state.stride(1),
        bufs.counts.stride(0),
        bufs.counts.stride(1),
        bufs.hist.stride(1),
        bufs.hist.stride(2),
        NSPLIT=nsplit,
        BLOCK=_SELECT_BLOCK,
        NB=_NUM_BINS,
        num_warps=8,
    )
    _sparq_write_kernel[grid_split](
        scores,
        kv_lens,
        bufs.state,
        bufs.counts,
        bufs.idx,
        scores.stride(0),
        scores.stride(1),
        bufs.state.stride(0),
        bufs.state.stride(1),
        bufs.counts.stride(0),
        bufs.counts.stride(1),
        bufs.idx.stride(0),
        bufs.idx.stride(1),
        kcap,
        NSPLIT=nsplit,
        NSPLIT_P2=triton.next_power_of_2(nsplit),
        BLOCK=_SELECT_BLOCK,
        num_warps=8,
    )
    return bufs.idx, bufs.nsel


def sparq_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    kt: Optional[torch.Tensor],
    vsum: Optional[torch.Tensor],
    block_table: torch.Tensor,
    req_idx: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    rank: int,
    fixed_k: int,
    min_k: int,
    ratio: int,
    local_num: int,
    local_den: int,
    gqa_selection: str,
    reallocation: bool,
    sm_scale: float,
    kcap: int,
    output: torch.Tensor,
    return_selection: bool = False,
):
    """SparQ Attention for single-token decode rows, written into ``output [T, H, D]``.

    Args:
        q: ``[T, H, D]`` post-RoPE queries, one per decode row.
        k_cache, v_cache: ``[slots, KV, TPB, D]`` slot-indexed paged views (current token stored).
        kt: ``[slots, KV, D, TPB]`` sequence-contiguous key copy, or ``None`` for ``k_layout="once"``.
        vsum: ``[slots, KV, D]`` float32 per-page value sums (required iff ``reallocation``).
        block_table: ``[num_reqs, max_blocks]`` raw slot ids; ``req_idx``/``kv_lens``: int32 ``[T]``.
        fixed_k: a fixed ``k`` (> 0), or 0 for the ratio rule ``max(min_k, round(S / (2 ratio)))``.
        kcap: width of the selection buffer (>= the largest ``k`` any row can take).
    """
    t, h, d = q.shape
    _, kv, tpb, _ = k_cache.shape
    g = h // kv
    if h % kv:
        raise ValueError(f"num_heads ({h}) must be a multiple of num_kv_heads ({kv})")
    if reallocation and vsum is None:
        raise ValueError("reallocation needs the per-page value sums")
    prob = gqa_selection == "sum_prob"
    need_stats = prob or reallocation
    smax = block_table.shape[1] * tpb
    rows = t * kv
    nsplit = _num_splits(rows)
    nchunk = max(1, min(64, _pow2_floor((2 * _num_sms()) // max(1, rows))))
    bufs = SparQDecodeBuffers(
        t=t, h=h, kv=kv, smax=smax, kcap=kcap, nsplit=nsplit, nchunk=nchunk, d=d, device=q.device
    )
    idx1, qsel, hscale, q_masked = sparq_prepare_query(q, kv, rank, sm_scale, reallocation)
    if kt is not None:
        kx, sx = kt, (kt.stride(0), kt.stride(1), kt.stride(2))
    else:
        kx, sx = k_cache, (k_cache.stride(0), k_cache.stride(1), k_cache.stride(2))
    block_h = max(16, triton.next_power_of_2(g))
    score_common = dict(
        GROUP=g,
        R=rank,
        BLOCK_H=block_h,
        TPB=tpb,
        NSPLIT=nsplit,
        PROB=1 if prob else 0,
        LAYOUT_TWICE=kt is not None,
        FIXED_K=fixed_k,
        MIN_K=min_k,
        RATIO=ratio,
        LOC_NUM=local_num,
        LOC_DEN=local_den,
        PPI=_SCORE_PPI,
        NUM_STAGES=_SCORE_STAGES,
        num_warps=_SCORE_WARPS,
    )
    score_args = (
        qsel,
        idx1,
        hscale,
        kx,
        block_table,
        req_idx,
        kv_lens,
        bufs.stats,
        bufs.part,
        bufs.scores,
        qsel.stride(0),
        qsel.stride(1),
        idx1.stride(0),
        idx1.stride(1),
        hscale.stride(0),
        *sx,
        block_table.stride(0),
        bufs.stats.stride(0),
        bufs.stats.stride(1),
        bufs.part.stride(0),
        bufs.part.stride(1),
        bufs.part.stride(2),
        bufs.scores.stride(0),
        bufs.scores.stride(1),
    )
    grid = (t, kv, nsplit)
    if need_stats:
        _sparq_score_kernel[grid](*score_args, PASS=0, **score_common)
        _merge_stats(bufs.part, bufs.stats)
    _sparq_score_kernel[grid](*score_args, PASS=1, **score_common)

    idx, nsel = sparq_select_positions(
        bufs.scores, kv_lens, bufs, fixed_k=fixed_k, min_k=min_k, ratio=ratio, nsplit=nsplit
    )

    block_d = triton.next_power_of_2(d)
    if reallocation:
        _sparq_vmean_kernel[(t, kv)](
            vsum,
            block_table,
            req_idx,
            kv_lens,
            bufs.vbar,
            vsum.stride(0),
            vsum.stride(1),
            block_table.stride(0),
            bufs.vbar.stride(0),
            bufs.vbar.stride(1),
            TPB=tpb,
            HEAD_DIM=d,
            BLOCK_D=block_d,
            BLOCK_P=16,
            num_warps=4,
        )
    dclass = 128 if d <= 128 else 256
    block_n = _ATTN_BLOCK_N[dclass]
    _sparq_attn_kernel[(t * nchunk, kv)](
        q,
        q_masked if reallocation else q,
        hscale,
        bufs.stats,
        k_cache,
        v_cache,
        block_table,
        req_idx,
        idx,
        nsel,
        bufs.o_part,
        bufs.lse_part,
        bufs.a_part,
        sm_scale * LOG2E,
        t,
        q.stride(0),
        q.stride(1),
        hscale.stride(0),
        bufs.stats.stride(0),
        bufs.stats.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        block_table.stride(0),
        idx.stride(0),
        idx.stride(1),
        nsel.stride(0),
        bufs.o_part.stride(0),
        bufs.o_part.stride(1),
        bufs.o_part.stride(2),
        bufs.lse_part.stride(0),
        bufs.lse_part.stride(1),
        GROUP=g,
        BLOCK_H=block_h,
        HEAD_DIM=d,
        BLOCK_D=block_d,
        TPB=tpb,
        BLOCK_N=block_n,
        NCHUNK=nchunk,
        REALLOC=reallocation,
        NUM_STAGES=_ATTN_STAGES,
        num_warps=_ATTN_WARPS[dclass],
    )
    _sparq_merge_kernel[(t, h)](
        bufs.o_part,
        bufs.lse_part,
        bufs.a_part,
        bufs.vbar,
        output,
        bufs.o_part.stride(0),
        bufs.o_part.stride(1),
        bufs.o_part.stride(2),
        bufs.lse_part.stride(0),
        bufs.lse_part.stride(1),
        bufs.vbar.stride(0),
        bufs.vbar.stride(1),
        output.stride(0),
        output.stride(1),
        GROUP=g,
        HEAD_DIM=d,
        BLOCK_D=block_d,
        NCHUNK=nchunk,
        REALLOC=reallocation,
        num_warps=4,
    )
    if return_selection:
        return output, dict(idx1=idx1, idx=idx, nsel=nsel, stats=bufs.stats, hscale=hscale, scores=bufs.scores)
    return output

