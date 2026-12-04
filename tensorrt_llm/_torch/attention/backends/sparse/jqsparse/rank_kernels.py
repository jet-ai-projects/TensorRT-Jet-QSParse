# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Level-1 block ranking from per-block KEY SUMMARIES (``ranking="cen16"``): the eight 16-key sub-centroids of
every block (``summary.py``, ``pool.summ`` = NVFP4-packed 8-row pages, uint8 ``[num_slots, KV, page_bytes]``)
scored against the packed query of each head exactly as the scan scores keys (E2M1 x E4M3 dequantised to f16, dot,
times the fp32 global scales); a block's score is the max over its eight rows, written as scan-like statistics
``(m = score, l = 1)`` so the shortlist selector (``select._union_topn``) ranks the blocks exactly as it ranks
scan statistics. Reads 8 packed rows per block instead of 128 (16 blocks per 128-row tile): 1/16 of the exact
scan's K traffic and compute."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .kernels import (_DECODE_WARPS, _SCAN_PER_SM, _SPLIT_CAP, JQSPool, _e2m1_f16, _e4m3_f32, _load_q_tile, _scale16,
                      _splits, qk_scale_of)
from .summary import SUMMARY_ROWS, summary_page_bytes, summary_views


@triton.jit
def _jqs_rank_summ_kernel(
    qc_ptr, qs_ptr, qg_ptr,  # packed Q [T, H, *]
    summ_u8, summ_f32,  # packed summary pages [SLOTS, KV, PAGE_BYTES] (u8 view, f32 view of the same bytes)
    bt_ptr, req_ptr, len_ptr,
    bm_ptr, bl_ptr,  # [T, KV, MAXB, NQ] f32
    fbm_ptr, fbl_ptr,  # FILL: the level-2 statistics [T, KV, MAXB, NQ] to pre-fill with (-3e38, 0) for every live block
    qk_scale,
    stride_bt,
    stride_summ,
    MAXB,
    H: tl.constexpr, KV: tl.constexpr, GROUP: tl.constexpr, NQ: tl.constexpr, BLOCK_H: tl.constexpr,
    D: tl.constexpr, ROWS: tl.constexpr, PAGE_BYTES: tl.constexpr, PER_TILE: tl.constexpr, NSPLIT: tl.constexpr,
    FILL: tl.constexpr,
):
    """Per (row, KV head): the max summary score of every live block for each query head of the group. The
    summaries of ``PER_TILE`` consecutive blocks (16 blocks x 8 packed rows = one 128-row operand, the exact scan's
    tile shape at 1/16 of its bytes) are dequantised and scored per dot; a split's block range is tile-aligned.
    ``FILL``: the same pass writes ``(-3e38, 0)`` into the level-2 statistics of every live block (the value the
    LISTED scan leaves for blocks outside the shortlist), replacing two fill launches of the decode step."""
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    req = tl.load(req_ptr + t).to(tl.int64)
    nb = (S + 127) // 128
    per = ((nb + NSPLIT - 1) // NSPLIT + PER_TILE - 1) // PER_TILE * PER_TILE
    b0 = sp * per
    b1 = tl.minimum(b0 + per, nb)
    off_h = tl.arange(0, BLOCK_H)
    hm = off_h < GROUP
    qd, qg = _load_q_tile(qc_ptr, qs_ptr, qg_ptr, t, c * GROUP + off_h, hm, H, D, BLOCK_H)
    gq = qg * qk_scale
    TR: tl.constexpr = PER_TILE * ROWS
    rr = tl.arange(0, TR)
    blk_of = rr // ROWS
    row_of = rr % ROWS
    ccol = tl.arange(0, D // 2)
    scol = tl.arange(0, D // 16)
    j = tl.arange(0, PER_TILE)
    stat = bm_ptr + ((t.to(tl.int64) * KV + c) * MAXB) * NQ
    statl = bl_ptr + ((t.to(tl.int64) * KV + c) * MAXB) * NQ
    ones = tl.full((BLOCK_H, PER_TILE), 1.0, tl.float32)
    if FILL:
        fstat = fbm_ptr + ((t.to(tl.int64) * KV + c) * MAXB) * NQ
        fstatl = fbl_ptr + ((t.to(tl.int64) * KV + c) * MAXB) * NQ
        neg = tl.full((BLOCK_H, PER_TILE), -3.0e38, tl.float32)
        zeros = tl.zeros((BLOCK_H, PER_TILE), tl.float32)
    for b in range(b0, b1, PER_TILE):
        bids = b + blk_of
        valid = bids < b1
        slots = tl.load(bt_ptr + req * stride_bt + bids, mask=valid, other=0).to(tl.int64)
        page = slots * stride_summ + c * PAGE_BYTES  # [TR] byte offset of each row's page
        codes = tl.load(summ_u8 + (page + row_of * (D // 2))[:, None] + ccol[None, :], mask=valid[:, None], other=0)
        sc = tl.load(summ_u8 + (page + ROWS * (D // 2) + row_of * (D // 16))[:, None] + scol[None, :],
                     mask=valid[:, None], other=0)
        kg = tl.load(summ_f32 + (page + ROWS * (D // 2 + D // 16)) // 4 + row_of, mask=valid, other=0.0)  # [TR]
        kd = _scale16(_e2m1_f16(codes), _e4m3_f32(sc).to(tl.float16), TR, D)  # [TR, D] f16, exact
        s = tl.dot(qd, tl.trans(kd))
        s = s * (kg[None, :] * gq[:, None])  # [BLOCK_H, TR], log2 units like the scan
        s = tl.where(valid[None, :], s, float("-inf"))
        m = tl.max(tl.reshape(s, (BLOCK_H, PER_TILE, ROWS)), axis=2)  # [BLOCK_H, PER_TILE]
        okm = hm[:, None] & ((b + j) < b1)[None, :]
        off = (b + j)[None, :] * NQ + off_h[:, None]
        tl.store(stat + off, m, mask=okm)
        tl.store(statl + off, ones, mask=okm)
        if FILL:
            tl.store(fstat + off, neg, mask=okm)
            tl.store(fstatl + off, zeros, mask=okm)


def jqs_rank_summaries(qc: torch.Tensor, qs: torch.Tensor, qg: torch.Tensor, pool: JQSPool,
                       block_table: torch.Tensor, req_idx: torch.Tensor, kv_lens: torch.Tensor,
                       bm: torch.Tensor, bl: torch.Tensor, *, sm_scale: float, h: int, kv: int, nq: int,
                       block_h: int, fill=None) -> None:
    """Fill ``bm / bl [T, KV, MAXB, NQ]`` with the summary scores of every live block (``bl = 1``), the level-1
    statistics of the ``cen16`` ranking. ``qc / qs / qg`` = the standard-layout packed Q ``[T, H, *]``.
    ``fill = (bm2, bl2)``: also pre-fill those level-2 statistics with ``(-3e38, 0)`` for every live block."""
    if getattr(pool, "summ", None) is None:
        raise ValueError("ranking='cen16' needs the layer's key summaries (pool.summ; cache manager with "
                         "ranking='cen16')")
    summ_u8, summ_f32 = summary_views(pool)
    if pool.num_kv_heads != kv:
        raise ValueError(f"pool has {pool.num_kv_heads} KV heads, the call {kv}")
    t = qc.shape[0]
    d = pool.head_dim
    rows = SUMMARY_ROWS
    nsplit = _splits(t * kv, _SCAN_PER_SM, _SPLIT_CAP)
    fbm, fbl = fill if fill is not None else (bm, bl)
    _jqs_rank_summ_kernel[(t, kv, nsplit)](
        qc, qs, qg, summ_u8, summ_f32, block_table, req_idx, kv_lens, bm, bl, fbm, fbl, qk_scale_of(sm_scale),
        block_table.stride(0), summ_u8.stride(0), block_table.shape[1],
        H=h, KV=kv, GROUP=h // kv, NQ=nq, BLOCK_H=block_h, D=d, ROWS=rows, PAGE_BYTES=summary_page_bytes(d),
        PER_TILE=128 // rows, NSPLIT=nsplit, FILL=fill is not None, num_warps=_DECODE_WARPS, num_stages=2)


__all__ = ["jqs_rank_summaries"]
