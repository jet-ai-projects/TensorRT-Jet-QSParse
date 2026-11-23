# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for Loki (arXiv 2406.02542v2, Algorithm 1).

* :func:`loki_rotate_` -- ``x <- x P`` in place, per head, with the head's KV-group projection
  (Algorithm 1 line 3). ``P`` is split into a bf16 (or fp16) high part and a residual low part, so
  two tensor-core products with fp32 accumulation reproduce the fp32 rotation to ~2^-16 relative
  before the result is rounded to the cache dtype.

One decode step of one Loki layer then runs, per decode row ``t``:

1. :func:`_loki_score_kernel` (per KV head ``c``, split over the sequence): the approximate logits
   ``q_hat_h[:d] . K_hat[:, :d]`` of every query head ``h`` of the group over every cached position,
   reading only the first ``d`` of the ``D`` components of each rotated key (Algorithm 1 line 5; the
   principal components come first, so this is a contiguous prefix of each key row);
2. an exact per-(query head, row) top-``k`` by radix select over the order-preserving 32-bit image
   of the fp32 scores (lines 6-7): three histogram passes (11 + 11 + 10 bits, ``tl.histogram``),
   each followed by a one-program-per-row scan, then a count and an ordered compaction pass. ``k =
   floor(k_f * S)`` differs per row, and every pass loops only over the row's own positions. Ties at
   the threshold go to the lower positions (the reference's rule). Besides the position lists, the
   compaction pass writes a 0/1 byte per (query head, position) for every position of the row
   (``sel``: no atomics, nothing to zero between steps);
3. exact attention of each query head over ITS selected tokens (lines 8-9), flash-decoding over
   splits of the row that :func:`_loki_merge_kernel` combines:

   * :func:`_loki_attn_union_kernel` (default, ``attn="union"``): one program per (row, split, KV
     head) walks its positions in order and loads a key/value row through the block table only if
     ANY query head of the group selected it (predicated loads); one tensor-core product gives all
     heads' logits, and each head is masked to its own ``sel`` bytes. The K/V bytes read are the
     union of the group's selections, never more than dense;
   * :func:`_loki_attn_kernel` (``attn="gather"``): every query head gathers its own ``k`` rows --
     the reference code's data movement (``g * k_f`` of dense's K/V bytes under GQA); kept for A/B,
     same result.

Group rules (``gqa_selection`` ``"sum_prob"`` / ``"max_prob"``, LABELLED DEVIATIONS from the paper for the
fair-comparison study, 2026-09-27): the score kernel also emits per-(head, row, split) softmax
statistics; :func:`_loki_pool_kernel` turns the per-head scores into one pooled, per-head-normalised score
per KV head (sum or max over the group); the same radix top-k runs on ``[KV, T, S]``; and
:func:`_loki_attn_list_kernel` attends all query heads of the group over that ONE list, reading exactly
``k`` rows of K and V per KV head.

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
    "LokiDecodeBuffers",
    "loki_decode_attention",
    "loki_rotate_",
    "loki_select_positions",
    "loki_split_projection",
]

LOG2E = 1.4426950408889634
_NUM_BINS = 2048
_SELECT_BLOCK = 2048
# score kernel tiling: pages per loop iteration, pipeline stages, warps (swept 2026-09-27: 3 stages / 4 warps take
# 12-15% off the step of the group rules, whose score kernel also keeps the softmax statistics; neutral for per_head)
_SCORE_PPI = 8
_SCORE_STAGES = 3
_SCORE_WARPS = 4
# attention kernel tiling: tokens per iteration per head_dim class, loop stages, warps
_ATTN_BLOCK_N = {128: 64, 256: 32}
_ATTN_STAGES = 2
_ATTN_WARPS = {128: 4, 256: 4}
# union attention kernel (the position walk with predicated loads; ``attn="union"``): positions per iteration,
# stages, warps
_UNION_BLOCK_N = {128: 128, 256: 64}
_UNION_STAGES = 2
_UNION_WARPS = {128: 4, 256: 4}
# list attention kernel (the default ``attn="list"`` for the paper's rule -- over the compacted UNION list with
# per-head masks -- and the group rules' shared list): list entries per iteration, stages, warps, and how many
# programs per SM the sequence chunking aims for (the gather is latency-bound: it needs many programs in flight)
# (swept 2026-09-27 on 32x32K / 16x128K / 4x250K, Qwen3.8 and Nemotron geometries: 4 stages and 16 programs per SM
# take 10-20% off the gather; 128-row tiles win at D=128, 64-row tiles at D=256)
_LIST_BLOCK_N = {128: 128, 256: 64}
_LIST_STAGES = 4
_LIST_WARPS = {128: 4, 256: 4}
_LIST_PROGS_PER_SM = 16
_UNION_LIST_BLOCK = 2048
# rotation kernel tiling
_ROT_BLOCK_T = 16
_ROT_BLOCK_N = 64
_NUM_SMS: Optional[int] = None


def _num_sms() -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _NUM_SMS


def _pow2_floor(x: int) -> int:
    return 1 << (max(1, int(x)).bit_length() - 1)


def _num_splits(rows: int, per_sm: int = 4, cap: int = 128) -> int:
    """Split factor over the sequence for ``rows`` programs; shape-only, so frozen per captured graph."""
    return max(1, min(cap, _pow2_floor((per_sm * _num_sms()) // max(1, rows))))


# --------------------------------------------------------------------------------------------
# Algorithm 1 line 3: rotation into the PCA basis
# --------------------------------------------------------------------------------------------
def loki_split_projection(proj: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """``proj [KV, D, D]`` (float, columns = principal axes) -> ``(hi, lo)`` in ``dtype`` with
    ``hi + lo ~= proj`` to ~2^-16 relative."""
    p = proj.float()
    hi = p.to(dtype)
    lo = (p - hi.float()).to(dtype)
    return hi.contiguous(), lo.contiguous()


@triton.jit
def _loki_rotate_kernel(
    x_ptr,  # [N, heads, D] (row and head strides free, unit stride over D)
    phi_ptr,  # [KV, D, D]
    plo_ptr,  # [KV, D, D]
    N,
    stride_x_n,
    stride_x_h,
    stride_p_c,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    c = h // GROUP
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = offs_t < N
    offs_d = tl.arange(0, D)
    row = x_ptr + offs_t.to(tl.int64)[:, None] * stride_x_n + h * stride_x_h
    # the whole [BLOCK_T, D] tile is read before any column is written back
    x = tl.load(row + offs_d[None, :], mask=t_mask[:, None], other=0.0)
    for n0 in tl.static_range(0, D, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        p_off = c * stride_p_c + offs_d[:, None] * D + offs_n[None, :]
        acc = tl.dot(x, tl.load(phi_ptr + p_off))
        acc += tl.dot(x, tl.load(plo_ptr + p_off))
        tl.store(row + offs_n[None, :], acc.to(x.dtype), mask=t_mask[:, None])


def loki_rotate_(x: torch.Tensor, proj_hi: torch.Tensor, proj_lo: torch.Tensor, group: int) -> torch.Tensor:
    """In place ``x[n, h] <- x[n, h] @ P[h // group]`` for ``x [N, heads, D]`` (any row / head
    strides, unit stride over ``D``); returns ``x``."""
    n, heads, d = x.shape
    if n == 0:
        return x
    if x.stride(2) != 1:
        raise ValueError("loki_rotate_ needs a unit stride over head_dim")
    if proj_hi.dtype != x.dtype or proj_lo.dtype != x.dtype:
        raise ValueError(f"projection dtype {proj_hi.dtype} != activation dtype {x.dtype}")
    if heads != proj_hi.shape[0] * group or tuple(proj_hi.shape[1:]) != (d, d):
        raise ValueError(f"projection {tuple(proj_hi.shape)} does not fit {heads} heads x {d} (group {group})")
    if d & (d - 1) or d < _ROT_BLOCK_N:
        raise ValueError(f"loki_rotate_ supports power-of-two head_dim >= {_ROT_BLOCK_N}, got {d}")
    grid = (triton.cdiv(n, _ROT_BLOCK_T), heads)
    _loki_rotate_kernel[grid](
        x,
        proj_hi,
        proj_lo,
        n,
        x.stride(0),
        x.stride(1),
        proj_hi.stride(0),
        GROUP=group,
        D=d,
        BLOCK_T=_ROT_BLOCK_T,
        BLOCK_N=_ROT_BLOCK_N,
        num_warps=4,
    )
    return x


# --------------------------------------------------------------------------------------------
# Algorithm 1 line 5: approximate scores from the leading principal components
# --------------------------------------------------------------------------------------------
@triton.jit
def _loki_score_kernel(
    q_ptr,  # [T, H, D] rotated queries
    k_ptr,  # [slots, KV, TPB, D] rotated keys
    bt_ptr,  # [num_reqs, max_blocks]
    req_ptr,  # [T] int32 request row of each decode token
    len_ptr,  # [T] int32 kv length (current token included)
    score_ptr,  # [H, T, SMAX] fp32
    sm_scale,
    stride_q_t,
    stride_q_h,
    stride_k_b,
    stride_k_h,
    stride_k_t,
    stride_bt_r,
    stride_sc_h,
    stride_sc_t,
    stat_ptr,  # [H, T, NSPLIT, 2] fp32 per-(head, row, split) running (max, sum exp2) in log2 units (STATS only)
    T,
    GROUP: tl.constexpr,
    R: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_H: tl.constexpr,
    TPB: tl.constexpr,
    NSPLIT: tl.constexpr,
    PPI: tl.constexpr,  # pages per loop iteration
    NUM_STAGES: tl.constexpr,
    STATS: tl.constexpr,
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
    off_r = tl.arange(0, BLOCK_R)
    r_mask = off_r < R
    off_t = tl.arange(0, TPB)
    q = tl.load(
        q_ptr + t * stride_q_t + heads[:, None] * stride_q_h + off_r[None, :],
        mask=h_mask[:, None] & r_mask[None, :],
        other=0.0,
    )
    k_base = k_ptr + c * stride_k_h
    off_p = tl.arange(0, PPI)
    m_run = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_run = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for b in tl.range(b0, b1, PPI, num_stages=NUM_STAGES):
        pb = b + off_p
        pmask = pb < b1
        page = tl.load(bt_ptr + req * stride_bt_r + pb, mask=pmask, other=0).to(tl.int64)
        ks = tl.load(
            k_base
            + page[:, None, None] * stride_k_b
            + off_t[None, :, None] * stride_k_t
            + off_r[None, None, :],
            mask=pmask[:, None, None] & r_mask[None, None, :],
            other=0.0,
        )
        ks = tl.reshape(ks, (PPI * TPB, BLOCK_R))
        if BLOCK_R >= 16:
            logit = tl.dot(q, tl.trans(ks))
        else:
            logit = tl.sum(q.to(tl.float32)[:, None, :] * ks.to(tl.float32)[None, :, :], axis=2)
        logit = logit * sm_scale
        pos = tl.reshape(pb[:, None] * TPB + off_t[None, :], (PPI * TPB,))
        smask = h_mask[:, None] & (pos < S)[None, :]
        tl.store(
            score_ptr + heads[:, None] * stride_sc_h + t * stride_sc_t + pos[None, :],
            logit,
            mask=smask,
        )
        if STATS:
            # per-head softmax statistics of this split, for the group rules' per-head normalisation
            lg = tl.where(smask, logit * 1.4426950408889634, float("-inf"))
            m_new = tl.maximum(m_run, tl.max(lg, axis=1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            l_run = l_run * tl.exp2(m_run - m_safe) + tl.sum(tl.exp2(lg - m_safe[:, None]), axis=1)
            m_run = m_new
    if STATS:
        sbase = stat_ptr + ((heads * T + t) * NSPLIT + sp) * 2
        tl.store(sbase, m_run, mask=h_mask)
        tl.store(sbase + 1, l_run, mask=h_mask)


# --------------------------------------------------------------------------------------------
# Algorithm 1 lines 6-7: exact per-(query head, row) top-k (radix select on order-preserving keys)
# --------------------------------------------------------------------------------------------
@triton.jit
def _k_rule(S, FIXED_K: tl.constexpr, K_NUM: tl.constexpr, K_DEN: tl.constexpr):
    if FIXED_K > 0:
        k = S * 0 + FIXED_K
    else:
        k = (S.to(tl.int64) * K_NUM // K_DEN).to(tl.int32)
    return tl.minimum(tl.maximum(k, 1), S)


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
def _loki_hist_kernel(
    score_ptr,
    len_ptr,
    state_ptr,  # [H, T, 4] int32: prefix bits, k remaining, k_eff, (unused)
    hist_ptr,  # [H, T, NB] int32 (this digit)
    stride_sc_h,
    stride_sc_t,
    stride_s_h,
    stride_s_t,
    stride_h_h,
    stride_h_t,
    DIGIT: tl.constexpr,
    NSPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    NB: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    p0, p1 = _row_range(S, sp, NSPLIT, BLOCK)
    prefix = tl.load(state_ptr + h * stride_s_h + t * stride_s_t).to(tl.uint32, bitcast=True)
    acc = tl.zeros((NB,), dtype=tl.int32)
    row = score_ptr + h * stride_sc_h + t * stride_sc_t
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
    tl.atomic_add(hist_ptr + h * stride_h_h + t * stride_h_t + bins, acc, mask=acc > 0)


@triton.jit
def _loki_scan_kernel(
    hist_ptr,
    len_ptr,
    state_ptr,
    nsel_ptr,  # [H, T] int32
    stride_h_h,
    stride_h_t,
    stride_s_h,
    stride_s_t,
    stride_n_h,
    DIGIT: tl.constexpr,
    NB: tl.constexpr,
    FIXED_K: tl.constexpr,
    K_NUM: tl.constexpr,
    K_DEN: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    st = state_ptr + h * stride_s_h + t * stride_s_t
    if DIGIT == 0:
        S = tl.load(len_ptr + t)
        k_eff = _k_rule(S, FIXED_K, K_NUM, K_DEN)
        k_rem = k_eff
        prefix = tl.zeros((), dtype=tl.int32)
        tl.store(nsel_ptr + h * stride_n_h + t, k_eff)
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
    cnt = tl.load(hist_ptr + h * stride_h_h + t * stride_h_t + bins)
    total = tl.sum(cnt, axis=0)
    ge = total - tl.cumsum(cnt, axis=0) + cnt  # elements whose digit is >= bin
    b_star = tl.max(tl.where(ge >= k_rem, bins, -1), axis=0)
    above = tl.sum(tl.where(bins > b_star, cnt, 0), axis=0)
    tl.store(st, prefix | (b_star << shift))
    tl.store(st + 1, k_rem - above)


@triton.jit
def _loki_count_kernel(
    score_ptr,
    len_ptr,
    state_ptr,
    count_ptr,  # [H, T, NSPLIT, 2] int32
    stride_sc_h,
    stride_sc_t,
    stride_s_h,
    stride_s_t,
    stride_ct_h,
    stride_ct_t,
    NSPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    p0, p1 = _row_range(S, sp, NSPLIT, BLOCK)
    thr = tl.load(state_ptr + h * stride_s_h + t * stride_s_t).to(tl.uint32, bitcast=True)
    row = score_ptr + h * stride_sc_h + t * stride_sc_t
    n_gt = tl.zeros((), dtype=tl.int32)
    n_eq = tl.zeros((), dtype=tl.int32)
    for p in range(p0, p1, BLOCK):
        offs = p + tl.arange(0, BLOCK)
        m = offs < p1
        key = _ordered_key(tl.load(row + offs, mask=m, other=0.0))
        n_gt += tl.sum((m & (key > thr)).to(tl.int32), axis=0)
        n_eq += tl.sum((m & (key == thr)).to(tl.int32), axis=0)
    base = count_ptr + h * stride_ct_h + t * stride_ct_t + sp * 2
    tl.store(base, n_gt)
    tl.store(base + 1, n_eq)


@triton.jit
def _loki_write_kernel(
    score_ptr,
    len_ptr,
    state_ptr,
    count_ptr,
    out_ptr,  # [H, T, KCAP] int32 selected positions
    sel_ptr,  # [H, T, SMAX] int8: 1 where query head h selected the position (every position < S written)
    stride_sc_h,
    stride_sc_t,
    stride_s_h,
    stride_s_t,
    stride_ct_h,
    stride_ct_t,
    stride_o_h,
    stride_o_t,
    stride_sel_h,
    stride_sel_t,
    KCAP,
    NSPLIT: tl.constexpr,
    NSPLIT_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)
    srow = sel_ptr + h * stride_sel_h + t * stride_sel_t
    S = tl.load(len_ptr + t)
    p0, p1 = _row_range(S, sp, NSPLIT, BLOCK)
    st = state_ptr + h * stride_s_h + t * stride_s_t
    thr = tl.load(st).to(tl.uint32, bitcast=True)
    k_rem = tl.load(st + 1)
    k_eff = tl.load(st + 2)
    splits = tl.arange(0, NSPLIT_P2)
    cbase = count_ptr + h * stride_ct_h + t * stride_ct_t + splits * 2
    gts = tl.load(cbase, mask=splits < NSPLIT, other=0)
    eqs = tl.load(cbase + 1, mask=splits < NSPLIT, other=0)
    gt_off = tl.sum(tl.where(splits < sp, gts, 0), axis=0)
    eq_before = tl.sum(tl.where(splits < sp, eqs, 0), axis=0)
    eq_quota = tl.maximum(k_rem - eq_before, 0)
    tie_off = (k_eff - k_rem) + eq_before
    row = score_ptr + h * stride_sc_h + t * stride_sc_t
    out = out_ptr + h * stride_o_h + t * stride_o_t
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
        tl.store(srow + offs, (is_gt | take).to(tl.int8), mask=m)
        gt_run += tl.sum(gi, axis=0)
        eq_run += tl.sum(ei, axis=0)


# --------------------------------------------------------------------------------------------
# Algorithm 1 lines 8-9: exact attention of each query head over its own selection
# --------------------------------------------------------------------------------------------
@triton.jit
def _loki_attn_kernel(
    q_ptr,  # [T, H, D] rotated queries
    k_ptr,  # [slots, KV, TPB, D] rotated keys
    v_ptr,
    bt_ptr,
    req_ptr,
    idx_ptr,  # [H, T, KCAP] int32
    nsel_ptr,  # [H, T] int32
    o_ptr,  # [NCHUNK, T, H, D] fp32 partial outputs (normalised)
    lse_ptr,  # [NCHUNK, T, H] fp32 (log2)
    sm_scale_log2,
    T,
    stride_q_t,
    stride_q_h,
    stride_k_b,
    stride_k_h,
    stride_k_t,
    stride_v_b,
    stride_v_h,
    stride_v_t,
    stride_bt_r,
    stride_ix_h,
    stride_ix_t,
    stride_n_h,
    stride_o_ch,
    stride_o_t,
    stride_o_h,
    stride_l_ch,
    stride_l_t,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TPB: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NCHUNK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    # query heads vary fastest, so the heads of one KV head run side by side on the same
    # stretch of their (position-ordered) selections and share the gathered rows through L2
    h = tl.program_id(0)
    pid = tl.program_id(1)
    t = pid % T
    ch = pid // T
    c = h // GROUP
    n = tl.load(nsel_ptr + h * stride_n_h + t)
    req = tl.load(req_ptr + t)
    nblk = (n + BLOCK_N - 1) // BLOCK_N
    per = ((nblk + NCHUNK - 1) // NCHUNK) * BLOCK_N
    j0 = ch * per
    j1 = tl.minimum(j0 + per, n)

    off_d = tl.arange(0, BLOCK_D)
    d_mask = off_d < HEAD_DIM
    q = tl.load(q_ptr + t * stride_q_t + h * stride_q_h + off_d, mask=d_mask, other=0.0).to(tl.float32)
    m_i = tl.full((), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((), dtype=tl.float32)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    idx_row = idx_ptr + h * stride_ix_h + t * stride_ix_t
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
        qk = tl.sum(k.to(tl.float32) * q[None, :], axis=1) * sm_scale_log2
        qk = tl.where(valid, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(qk - m_safe)
        corr = tl.exp2(m_i - m_safe)
        l_i = l_i * corr + tl.sum(p, axis=0)
        v = tl.load(
            v_ptr + page[:, None] * stride_v_b + c * stride_v_h + slot[:, None] * stride_v_t + off_d[None, :],
            mask=kv_mask,
            other=0.0,
        )
        acc = acc * corr + tl.sum(p[:, None] * v.to(tl.float32), axis=0)
        m_i = m_new
    has = l_i > 0
    out = acc / tl.where(has, l_i, 1.0)
    lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
    tl.store(o_ptr + ch * stride_o_ch + t * stride_o_t + h * stride_o_h + off_d, out, mask=d_mask)
    tl.store(lse_ptr + ch * stride_l_ch + t * stride_l_t + h, lse)


@triton.jit
def _loki_attn_union_kernel(
    q_ptr,  # [T, H, D] rotated queries
    k_ptr,  # [slots, KV, TPB, D] rotated keys
    v_ptr,
    bt_ptr,
    req_ptr,
    len_ptr,
    sel_ptr,  # [H, T, SMAX] int8 per-(query head, position) selection
    o_ptr,  # [NCHUNK, T, H, D] fp32 partial outputs (normalised)
    lse_ptr,  # [NCHUNK, T, H] fp32 (log2)
    sm_scale_log2,
    T,
    stride_q_t,
    stride_q_h,
    stride_k_b,
    stride_k_h,
    stride_k_t,
    stride_v_b,
    stride_v_h,
    stride_v_t,
    stride_bt_r,
    stride_sel_h,
    stride_sel_t,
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
    NUM_STAGES: tl.constexpr,
):
    """All query heads of one KV head over one stretch of the row's positions, in position order: a
    position's key and value rows are loaded once if ANY head of the group selected it (predicated
    loads: unselected rows are never read), and each head's logits are masked to its OWN selection --
    exactly per-query-head top-k attention, reading the union of the group's selections."""
    pid = tl.program_id(0)
    c = tl.program_id(1)
    t = pid % T
    ch = pid // T
    S = tl.load(len_ptr + t)
    req = tl.load(req_ptr + t)
    nblk = (S + BLOCK_N - 1) // BLOCK_N
    per = ((nblk + NCHUNK - 1) // NCHUNK) * BLOCK_N
    j0 = ch * per
    j1 = tl.minimum(j0 + per, S)

    off_h = tl.arange(0, BLOCK_H)
    h_mask = off_h < GROUP
    heads = c * GROUP + off_h
    off_d = tl.arange(0, BLOCK_D)
    d_mask = off_d < HEAD_DIM
    hd_mask = h_mask[:, None] & d_mask[None, :]
    q = tl.load(q_ptr + t * stride_q_t + heads[:, None] * stride_q_h + off_d[None, :], mask=hd_mask, other=0.0)
    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
    sel_rows = sel_ptr + heads[:, None] * stride_sel_h + t * stride_sel_t
    bt_row = bt_ptr + req * stride_bt_r
    off_n = tl.arange(0, BLOCK_N)
    for j in tl.range(j0, j1, BLOCK_N, num_stages=NUM_STAGES):
        pos = j + off_n
        valid = pos < j1
        selt = tl.load(sel_rows + pos[None, :], mask=h_mask[:, None] & valid[None, :], other=0)
        sel = selt != 0
        on = tl.max(selt.to(tl.int32), axis=0) > 0
        page = tl.load(bt_row + pos // TPB, mask=on, other=0).to(tl.int64)
        slot = pos % TPB
        kv_mask = on[:, None] & d_mask[None, :]
        k = tl.load(
            k_ptr + page[:, None] * stride_k_b + c * stride_k_h + slot[:, None] * stride_k_t + off_d[None, :],
            mask=kv_mask,
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
        qk = tl.where(sel, qk, float("-inf"))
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
    has = l_i > 0
    out = acc / tl.where(has, l_i, 1.0)[:, None]
    lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
    tl.store(
        o_ptr + ch * stride_o_ch + t * stride_o_t + heads[:, None] * stride_o_h + off_d[None, :],
        out,
        mask=hd_mask,
    )
    tl.store(lse_ptr + ch * stride_l_ch + t * stride_l_t + heads, lse, mask=h_mask)


@triton.jit
def _loki_pool_kernel(
    score_ptr,  # [H, T, SMAX] fp32 per-head approximate logits
    stat_ptr,  # [H, T, NSPLIT_SC, 2] fp32 per-(head, row, split) (max, sum exp2) of the score kernel
    len_ptr,
    pooled_ptr,  # [KV, T, SMAX] fp32: the group's pooled, per-head-normalised scores
    T,
    stride_sc_h,
    stride_sc_t,
    stride_po_c,
    stride_po_t,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NSPLIT_SC: tl.constexpr,
    NSPLIT_SC_P2: tl.constexpr,
    NSPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,  # 0 = sum over the group's heads, 1 = max
):
    """The group rules (LABELLED DEVIATIONS from the paper): ``pooled[c, t, s] = sum_h softmax_h(approx)[s]``
    (``MODE`` 0, SparQ's GQA rule) or ``max_h`` (``MODE`` 1), each head normalised by its own softmax over the
    row's positions (statistics merged from the score kernel's splits). One top-k per KV head is then taken on
    ``pooled`` and every query head of the group attends to those ``k`` positions."""
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    p0, p1 = _row_range(S, sp, NSPLIT, BLOCK)
    off_h = tl.arange(0, BLOCK_H)
    h_mask = off_h < GROUP
    heads = c * GROUP + off_h
    off_s = tl.arange(0, NSPLIT_SC_P2)
    s_mask = off_s < NSPLIT_SC
    hs_mask = h_mask[:, None] & s_mask[None, :]
    sbase = stat_ptr + ((heads[:, None] * T + t) * NSPLIT_SC + off_s[None, :]) * 2
    ms = tl.load(sbase, mask=hs_mask, other=float("-inf"))
    ls = tl.load(sbase + 1, mask=hs_mask, other=0.0)
    m_h = tl.max(ms, axis=1)
    m_safe = tl.where(m_h == float("-inf"), 0.0, m_h)
    l_h = tl.sum(ls * tl.exp2(ms - m_safe[:, None]), axis=1)
    inv_l = 1.0 / tl.where(l_h > 0, l_h, 1.0)
    rows = score_ptr + heads[:, None] * stride_sc_h + t * stride_sc_t
    out = pooled_ptr + c * stride_po_c + t * stride_po_t
    for p in range(p0, p1, BLOCK):
        offs = p + tl.arange(0, BLOCK)
        m = offs < p1
        sc = tl.load(rows + offs[None, :], mask=h_mask[:, None] & m[None, :], other=float("-inf"))
        w = tl.exp2(sc * 1.4426950408889634 - m_safe[:, None]) * inv_l[:, None]
        w = tl.where(h_mask[:, None], w, 0.0)
        if MODE == 0:
            pooled = tl.sum(w, axis=0)
        else:
            pooled = tl.max(w, axis=0)
        tl.store(out + offs, pooled, mask=m)


@triton.jit
def _loki_attn_list_kernel(
    q_ptr,  # [T, H, D] rotated queries
    k_ptr,  # [slots, KV, TPB, D] rotated keys
    v_ptr,
    bt_ptr,
    req_ptr,
    idx_ptr,  # [KV, T, KCAP] int32: the group's selected positions
    nsel_ptr,  # [KV, T] int32
    o_ptr,  # [NCHUNK, T, H, D] fp32 partial outputs (normalised)
    lse_ptr,  # [NCHUNK, T, H] fp32 (log2)
    sm_scale_log2,
    T,
    stride_q_t,
    stride_q_h,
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
    sel_ptr,  # [H, T, SMAX] int8 per-(query head, position) selection (MASKED only)
    stride_sel_h,
    stride_sel_t,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TPB: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NCHUNK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    MASKED: tl.constexpr,
):
    """All query heads of one KV head over ONE list of positions: every listed key / value row is read once and
    all heads' logits come from one tensor-core product. ``MASKED`` = 0 (the group rules' shared list): no per-head
    mask, the bytes are exactly ``k`` rows of K and V per KV head. ``MASKED`` = 1 (the paper's rule over the
    compacted UNION of the group's per-head selections): each head is masked to its own ``sel`` bytes at the listed
    positions -- exactly per-query-head top-k attention, walking only the union instead of every position."""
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
    m_i = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
    idx_row = idx_ptr + c * stride_ix_c + t * stride_ix_t
    bt_row = bt_ptr + req * stride_bt_r
    sel_rows = sel_ptr + heads[:, None] * stride_sel_h + t * stride_sel_t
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
        if MASKED:
            selt = tl.load(sel_rows + pos[None, :], mask=h_mask[:, None] & valid[None, :], other=0)
            qk = tl.where((selt != 0) & valid[None, :], qk, float("-inf"))
        else:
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
    has = l_i > 0
    out = acc / tl.where(has, l_i, 1.0)[:, None]
    lse = tl.where(has, m_i + tl.log2(tl.where(has, l_i, 1.0)), float("-inf"))
    tl.store(
        o_ptr + ch * stride_o_ch + t * stride_o_t + heads[:, None] * stride_o_h + off_d[None, :],
        out,
        mask=hd_mask,
    )
    tl.store(lse_ptr + ch * stride_l_ch + t * stride_l_t + heads, lse, mask=h_mask)


@triton.jit
def _loki_union_count_kernel(
    sel_ptr,  # [H, T, SMAX] int8 per-(query head, position) selection
    len_ptr,
    cnt_ptr,  # [KV, T, NSPLIT] int32: positions selected by ANY head of the group, per split
    stride_sel_h,
    stride_sel_t,
    stride_c_c,
    stride_c_t,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NSPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    p0, p1 = _row_range(S, sp, NSPLIT, BLOCK)
    off_h = tl.arange(0, BLOCK_H)
    h_mask = off_h < GROUP
    rows = sel_ptr + (c * GROUP + off_h)[:, None] * stride_sel_h + t * stride_sel_t
    n = tl.zeros((), dtype=tl.int32)
    for p in range(p0, p1, BLOCK):
        offs = p + tl.arange(0, BLOCK)
        m = offs < p1
        selt = tl.load(rows + offs[None, :], mask=h_mask[:, None] & m[None, :], other=0)
        on = tl.max(selt.to(tl.int32), axis=0) > 0
        n += tl.sum(on.to(tl.int32), axis=0)
    tl.store(cnt_ptr + c * stride_c_c + t * stride_c_t + sp, n)


@triton.jit
def _loki_union_write_kernel(
    sel_ptr,
    len_ptr,
    cnt_ptr,
    out_ptr,  # [KV, T, SMAX] int32: the union list, in position order
    nsel_ptr,  # [KV, T] int32
    stride_sel_h,
    stride_sel_t,
    stride_c_c,
    stride_c_t,
    stride_o_c,
    stride_o_t,
    stride_n_c,
    GROUP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    NSPLIT: tl.constexpr,
    NSPLIT_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    p0, p1 = _row_range(S, sp, NSPLIT, BLOCK)
    splits = tl.arange(0, NSPLIT_P2)
    cnts = tl.load(cnt_ptr + c * stride_c_c + t * stride_c_t + splits, mask=splits < NSPLIT, other=0)
    base = tl.sum(tl.where(splits < sp, cnts, 0), axis=0)
    if sp == 0:
        tl.store(nsel_ptr + c * stride_n_c + t, tl.sum(cnts, axis=0))
    off_h = tl.arange(0, BLOCK_H)
    h_mask = off_h < GROUP
    rows = sel_ptr + (c * GROUP + off_h)[:, None] * stride_sel_h + t * stride_sel_t
    out = out_ptr + c * stride_o_c + t * stride_o_t
    run = tl.zeros((), dtype=tl.int32)
    for p in range(p0, p1, BLOCK):
        offs = p + tl.arange(0, BLOCK)
        m = offs < p1
        selt = tl.load(rows + offs[None, :], mask=h_mask[:, None] & m[None, :], other=0)
        on = tl.max(selt.to(tl.int32), axis=0) > 0
        oi = on.to(tl.int32)
        dst = base + run + tl.cumsum(oi, axis=0) - 1
        tl.store(out + dst, offs, mask=on)
        run += tl.sum(oi, axis=0)


@triton.jit
def _loki_merge_kernel(
    o_ptr,
    lse_ptr,
    out_ptr,  # [T, H, D]
    stride_o_ch,
    stride_o_t,
    stride_o_h,
    stride_l_ch,
    stride_l_t,
    stride_out_t,
    stride_out_h,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NCHUNK: tl.constexpr,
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
    tl.store(out_ptr + t * stride_out_t + h * stride_out_h + off_d, y.to(out_ptr.dtype.element_ty), mask=d_mask)


# --------------------------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------------------------
class LokiDecodeBuffers:
    """Scratch for one decode step, from the persistent arena (stable addresses under graphs)."""

    def __init__(
        self,
        *,
        t: int,
        h: int,
        smax: int,
        kcap: int,
        nsplit: int,
        nchunk: int,
        d: int,
        hsel: Optional[int] = None,
        nsplit_score: int = 1,
        group: bool = False,
        kv: Optional[int] = None,
        nsplit_union: int = 1,
    ):
        """``hsel`` = rows of the selection (``h`` for the paper's per-query-head rule, ``kv`` for the group
        rules); ``group`` adds the per-head softmax statistics and the pooled scores the group rules need;
        otherwise the union-list scratch of the paper's rule (``kv`` KV heads, ``nsplit_union`` splits)."""
        reserve = torch.cuda.is_current_stream_capturing()
        mb = get_memory_buffers()
        hsel = h if hsel is None else hsel
        kv = hsel if kv is None else kv

        def buf(shape, dtype, name):
            return mb.get_buffer(list(shape), dtype, buffer_name=f"loki_{name}", reserve_buffer=reserve)

        self.scores = buf((h, t, smax), torch.float32, "scores")
        self.stats = buf((h, t, nsplit_score, 2), torch.float32, "stats") if group else None
        self.pooled = buf((hsel, t, smax), torch.float32, "pooled") if group else None
        self.hist = buf((3, hsel, t, _NUM_BINS), torch.int32, "hist")
        self.state = buf((hsel, t, 4), torch.int32, "state")
        self.counts = buf((hsel, t, nsplit, 2), torch.int32, "counts")
        self.idx = buf((hsel, t, kcap), torch.int32, "idx")
        self.nsel = buf((hsel, t), torch.int32, "nsel")
        self.sel = buf((hsel, t, smax), torch.int8, "sel")
        # the paper's rule on the list kernel: the union of the group's selections, compacted per KV head
        self.ucount = None if group else buf((kv, t, nsplit_union), torch.int32, "ucount")
        self.uidx = None if group else buf((kv, t, smax), torch.int32, "uidx")
        self.unsel = None if group else buf((kv, t), torch.int32, "unsel")
        self.o_part = buf((nchunk, t, h, d), torch.float32, "o_part")
        self.lse_part = buf((nchunk, t, h), torch.float32, "lse_part")


def loki_select_positions(
    scores: torch.Tensor,
    kv_lens: torch.Tensor,
    bufs: LokiDecodeBuffers,
    *,
    fixed_k: int,
    k_num: int,
    k_den: int,
    nsplit: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact per-row top-k of ``scores [H, T, SMAX]`` over each row's first ``kv_lens[t]`` entries.

    Returns ``(idx [H, T, KCAP] int32, nsel [H, T] int32)``: the first ``nsel`` entries of each row
    are the selected positions (strictly-greater ones in position order, then threshold ties in
    position order).
    """
    h, t, _ = scores.shape
    kcap = bufs.idx.shape[-1]
    bufs.hist.zero_()
    bufs.state.zero_()
    grid_split = (t, h, nsplit)
    grid_row = (t, h)
    for digit in range(3):
        hist = bufs.hist[digit]
        _loki_hist_kernel[grid_split](
            scores,
            kv_lens,
            bufs.state,
            hist,
            scores.stride(0),
            scores.stride(1),
            bufs.state.stride(0),
            bufs.state.stride(1),
            hist.stride(0),
            hist.stride(1),
            DIGIT=digit,
            NSPLIT=nsplit,
            BLOCK=_SELECT_BLOCK,
            NB=_NUM_BINS,
            num_warps=8,
        )
        _loki_scan_kernel[grid_row](
            hist,
            kv_lens,
            bufs.state,
            bufs.nsel,
            hist.stride(0),
            hist.stride(1),
            bufs.state.stride(0),
            bufs.state.stride(1),
            bufs.nsel.stride(0),
            DIGIT=digit,
            NB=_NUM_BINS,
            FIXED_K=fixed_k,
            K_NUM=k_num,
            K_DEN=k_den,
            num_warps=4,
        )
    _loki_count_kernel[grid_split](
        scores,
        kv_lens,
        bufs.state,
        bufs.counts,
        scores.stride(0),
        scores.stride(1),
        bufs.state.stride(0),
        bufs.state.stride(1),
        bufs.counts.stride(0),
        bufs.counts.stride(1),
        NSPLIT=nsplit,
        BLOCK=_SELECT_BLOCK,
        num_warps=8,
    )
    _loki_write_kernel[grid_split](
        scores,
        kv_lens,
        bufs.state,
        bufs.counts,
        bufs.idx,
        bufs.sel,
        scores.stride(0),
        scores.stride(1),
        bufs.state.stride(0),
        bufs.state.stride(1),
        bufs.counts.stride(0),
        bufs.counts.stride(1),
        bufs.idx.stride(0),
        bufs.idx.stride(1),
        bufs.sel.stride(0),
        bufs.sel.stride(1),
        kcap,
        NSPLIT=nsplit,
        NSPLIT_P2=triton.next_power_of_2(nsplit),
        BLOCK=_SELECT_BLOCK,
        num_warps=8,
    )
    return bufs.idx, bufs.nsel


def loki_decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    req_idx: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    reduced_dim: int,
    fixed_k: int,
    k_num: int,
    k_den: int,
    sm_scale: float,
    kcap: int,
    output: torch.Tensor,
    return_selection: bool = False,
    attn: str = "list",
    gqa_selection: str = "per_head",
    stage_events: Optional[list] = None,
):
    """Loki for single-token decode rows, written into ``output [T, H, D]``.

    Args:
        q: ``[T, H, D]`` queries already in the PCA basis, one per decode row.
        k_cache, v_cache: ``[slots, KV, TPB, D]`` slot-indexed paged views; the keys are in the PCA
            basis and the current token is stored.
        block_table: ``[num_reqs, max_blocks]`` raw slot ids; ``req_idx``/``kv_lens``: int32 ``[T]``.
        reduced_dim: ``d``; fixed_k: a fixed ``k`` (> 0), or 0 for ``k = S * k_num // k_den``.
        kcap: width of the selection buffer (>= the largest ``k`` any row can take).
        attn (the paper's rule only; the group rules always use the shared-list kernel): ``"list"``
            (default) -- the union of the group's per-head selections is compacted into one list per KV head
            and one program per (row, KV head, chunk) walks that list, reading each union row once and
            masking every head to its own selection (tensor cores; bytes = the union, never more than
            dense); ``"union"`` -- the same bytes by walking EVERY position with predicated loads (the
            first implementation, kept for A/B); ``"gather"`` -- every query head gathers its own ``k``
            rows (the reference code's data movement). Same result.
        gqa_selection: ``"per_head"`` (the paper's rule; default) or the LABELLED DEVIATIONS
            ``"sum_prob"`` / ``"max_prob"`` (``params.GqaSelection``): one top-k per KV head on the group's
            pooled, per-head-normalised scores, then every query head attends to those ``k`` positions
            (``_loki_attn_list_kernel``: exactly ``k`` rows of K and V per KV head).
        stage_events: when a list is given, a ``(name, cuda event)`` is appended after every stage
            (eager profiling only).
    """
    t, h, d = q.shape
    _, kv, tpb, _ = k_cache.shape
    if h % kv:
        raise ValueError(f"num_heads ({h}) must be a multiple of num_kv_heads ({kv})")
    g = h // kv
    smax = block_table.shape[1] * tpb
    if attn not in ("list", "union", "gather"):
        raise ValueError(f"unknown Loki attention path {attn!r}")
    if gqa_selection not in ("per_head", "sum_prob", "max_prob"):
        raise ValueError(f"unknown Loki gqa_selection {gqa_selection!r}")
    group = gqa_selection != "per_head"

    def mark(name):
        if stage_events is not None:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            stage_events.append((name, e))

    hsel = kv if group else h
    nsplit = _num_splits(t * kv)
    nsplit_sel = _num_splits(t * hsel)
    attn_rows = t * kv if (group or attn != "gather") else t * h
    pps = _LIST_PROGS_PER_SM if (group or attn == "list") else 2
    nchunk = max(1, min(64, _pow2_floor((pps * _num_sms()) // max(1, attn_rows))))
    bufs = LokiDecodeBuffers(
        t=t, h=h, smax=smax, kcap=kcap, nsplit=nsplit_sel, nchunk=nchunk, d=d, hsel=hsel,
        nsplit_score=nsplit, group=group, kv=kv, nsplit_union=nsplit,
    )
    block_h = max(16, triton.next_power_of_2(g))
    block_r = max(16, triton.next_power_of_2(reduced_dim))
    mark("start")
    _loki_score_kernel[(t, kv, nsplit)](
        q,
        k_cache,
        block_table,
        req_idx,
        kv_lens,
        bufs.scores,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        block_table.stride(0),
        bufs.scores.stride(0),
        bufs.scores.stride(1),
        bufs.stats if group else bufs.scores,
        t,
        GROUP=g,
        R=reduced_dim,
        BLOCK_R=block_r,
        BLOCK_H=block_h,
        TPB=tpb,
        NSPLIT=nsplit,
        PPI=_SCORE_PPI,
        NUM_STAGES=_SCORE_STAGES,
        STATS=group,
        num_warps=_SCORE_WARPS,
    )
    mark("score")
    if group:
        _loki_pool_kernel[(t, kv, nsplit_sel)](
            bufs.scores,
            bufs.stats,
            kv_lens,
            bufs.pooled,
            t,
            bufs.scores.stride(0),
            bufs.scores.stride(1),
            bufs.pooled.stride(0),
            bufs.pooled.stride(1),
            GROUP=g,
            BLOCK_H=block_h,
            NSPLIT_SC=nsplit,
            NSPLIT_SC_P2=triton.next_power_of_2(nsplit),
            NSPLIT=nsplit_sel,
            BLOCK=_SELECT_BLOCK,
            MODE=0 if gqa_selection == "sum_prob" else 1,
            num_warps=8,
        )
        mark("pool")
        sel_scores = bufs.pooled
    else:
        sel_scores = bufs.scores
    idx, nsel = loki_select_positions(
        sel_scores, kv_lens, bufs, fixed_k=fixed_k, k_num=k_num, k_den=k_den, nsplit=nsplit_sel
    )
    mark("select")
    block_d = triton.next_power_of_2(d)
    dclass = 128 if d <= 128 else 256
    if not group and attn == "list":
        # the paper's rule: compact the union of the group's per-head selections into one list per KV head
        _loki_union_count_kernel[(t, kv, nsplit)](
            bufs.sel, kv_lens, bufs.ucount, bufs.sel.stride(0), bufs.sel.stride(1), bufs.ucount.stride(0),
            bufs.ucount.stride(1), GROUP=g, BLOCK_H=block_h, NSPLIT=nsplit, BLOCK=_UNION_LIST_BLOCK, num_warps=4,
        )
        _loki_union_write_kernel[(t, kv, nsplit)](
            bufs.sel, kv_lens, bufs.ucount, bufs.uidx, bufs.unsel, bufs.sel.stride(0), bufs.sel.stride(1),
            bufs.ucount.stride(0), bufs.ucount.stride(1), bufs.uidx.stride(0), bufs.uidx.stride(1),
            bufs.unsel.stride(0), GROUP=g, BLOCK_H=block_h, NSPLIT=nsplit,
            NSPLIT_P2=triton.next_power_of_2(nsplit), BLOCK=_UNION_LIST_BLOCK, num_warps=4,
        )
        mark("union")
    if group or attn == "list":
        lidx, lnsel = (idx, nsel) if group else (bufs.uidx, bufs.unsel)
        _loki_attn_list_kernel[(t * nchunk, kv)](
            q,
            k_cache,
            v_cache,
            block_table,
            req_idx,
            lidx,
            lnsel,
            bufs.o_part,
            bufs.lse_part,
            sm_scale * LOG2E,
            t,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            block_table.stride(0),
            lidx.stride(0),
            lidx.stride(1),
            lnsel.stride(0),
            bufs.o_part.stride(0),
            bufs.o_part.stride(1),
            bufs.o_part.stride(2),
            bufs.lse_part.stride(0),
            bufs.lse_part.stride(1),
            bufs.sel,
            bufs.sel.stride(0),
            bufs.sel.stride(1),
            GROUP=g,
            BLOCK_H=block_h,
            HEAD_DIM=d,
            BLOCK_D=block_d,
            TPB=tpb,
            BLOCK_N=_LIST_BLOCK_N[dclass],
            NCHUNK=nchunk,
            NUM_STAGES=_LIST_STAGES,
            MASKED=not group,
            num_warps=_LIST_WARPS[dclass],
        )
    elif attn == "union":
        _loki_attn_union_kernel[(t * nchunk, kv)](
            q,
            k_cache,
            v_cache,
            block_table,
            req_idx,
            kv_lens,
            bufs.sel,
            bufs.o_part,
            bufs.lse_part,
            sm_scale * LOG2E,
            t,
            q.stride(0),
            q.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            block_table.stride(0),
            bufs.sel.stride(0),
            bufs.sel.stride(1),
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
            BLOCK_N=_UNION_BLOCK_N[dclass],
            NCHUNK=nchunk,
            NUM_STAGES=_UNION_STAGES,
            num_warps=_UNION_WARPS[dclass],
        )
    else:
        _loki_attn_kernel[(h, t * nchunk)](
            q,
            k_cache,
            v_cache,
            block_table,
            req_idx,
            idx,
            nsel,
            bufs.o_part,
            bufs.lse_part,
            sm_scale * LOG2E,
            t,
            q.stride(0),
            q.stride(1),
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
            HEAD_DIM=d,
            BLOCK_D=block_d,
            TPB=tpb,
            BLOCK_N=_ATTN_BLOCK_N[dclass],
            NCHUNK=nchunk,
            NUM_STAGES=_ATTN_STAGES,
            num_warps=_ATTN_WARPS[dclass],
        )
    mark("attn")
    _loki_merge_kernel[(t, h)](
        bufs.o_part,
        bufs.lse_part,
        output,
        bufs.o_part.stride(0),
        bufs.o_part.stride(1),
        bufs.o_part.stride(2),
        bufs.lse_part.stride(0),
        bufs.lse_part.stride(1),
        output.stride(0),
        output.stride(1),
        HEAD_DIM=d,
        BLOCK_D=block_d,
        NCHUNK=nchunk,
        num_warps=4,
    )
    mark("merge")
    if return_selection:
        return output, dict(idx=idx, nsel=nsel, scores=bufs.scores, sel=bufs.sel, pooled=bufs.pooled,
                            gqa_selection=gqa_selection, uidx=bufs.uidx, unsel=bufs.unsel)
    return output
