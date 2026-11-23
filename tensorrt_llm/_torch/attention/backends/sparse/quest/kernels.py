# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for Quest: metadata construction and page scoring.

Metadata layout (``meta``): ``[num_blocks, num_kv_heads, 2, logical_per_block, head_dim]`` in the
KV dtype, where index 0 of the ``2`` axis is the per-channel MAX and index 1 the MIN. One
(block, kv-head) slab is contiguous, so a scoring program reads it as a single tile.

Cost is ``2 * head_dim`` per (block, kv-head, logical page) = **1/logical_page_size of the K+V
cache** (6.25% at 16). Quest trades VRAM for bandwidth; it does not save memory.

The scoring kernel fuses four steps that would otherwise be four passes:
  1. the bound ``sum_i max(q_i m_i, q_i M_i)`` per (query head, logical page),
  2. the GQA group reduction to one score per KV head,
  3. the hierarchical pool from logical pages to the physical block the decode kernel fetches,
  4. validity masking (``-inf``) and forced blocks (``+inf``),
and writes ``[num_kv_heads, total_q, num_blocks]`` -- blocks last, so :func:`quest_select_blocks`
is one bare ``topk``.

The metadata kernel (:func:`build_quest_meta` / :func:`update_quest_meta_step`) recomputes a
page's bounds from the cache over a per-request position range, so one kernel serves the
prefill-time build and the per-step decode refresh.
"""

from __future__ import annotations

from typing import Optional

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - exercised only where triton is absent
    _HAS_TRITON = False

import os

# QUEST_SCORE_IMPL=dot|classic: the scoring kernel (2026-09-27; "dot" = tensor-core tiles, memory-bound on the
# metadata; "classic" = the elementwise kernel it replaces, kept as the cross-check)
_SCORE_IMPL = os.environ.get("QUEST_SCORE_IMPL", "dot")
# tuning knobs of the dot kernel (blocks per program, warps, pipeline stages); the defaults are the measured best
_SCORE_TB = int(os.environ.get("QUEST_SCORE_TB", "0") or 0)
_SCORE_CB = int(os.environ.get("QUEST_SCORE_CB", "0") or 0)
_SCORE_WARPS = int(os.environ.get("QUEST_SCORE_WARPS", "4"))
_SCORE_STAGES = int(os.environ.get("QUEST_SCORE_STAGES", "3"))
# QUEST_TOPK_IMPL=triton|torch: the top-k over the block scores (2026-09-27; "triton" = one bisection program per
# (KV head, query) row, "torch" = torch.topk, kept as the cross-check; the same set except at exact score ties)
_TOPK_IMPL = os.environ.get("QUEST_TOPK_IMPL", "triton")

__all__ = [
    "build_quest_meta",
    "build_quest_meta_torch",
    "quest_block_scores",
    "quest_block_scores_torch",
    "quest_meta_max_blocks_in_range",
    "quest_select_blocks",
    "refresh_quest_meta_ranges",
    "update_quest_meta_step",
]


if _HAS_TRITON:

    @triton.jit
    def _quest_score_kernel(
        q_ptr,  # [total_q, num_q_heads, head_dim]
        meta_ptr,  # [num_blocks, num_kv_heads, 2, LOGICAL_PER_BLOCK, head_dim]
        block_table_ptr,  # [num_reqs, max_blocks]
        req_id_ptr,  # [total_q]
        n_valid_blocks_ptr,  # [total_q]
        n_valid_logical_ptr,  # [total_q]
        out_ptr,  # [num_kv_heads, total_q, num_blocks]
        stride_q_t,
        stride_q_h,
        stride_m_b,
        stride_m_h,
        stride_m_x,
        stride_m_l,
        stride_bt_r,
        stride_o_h,
        stride_o_t,
        max_blocks,
        GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        LOGICAL_PER_BLOCK: tl.constexpr,
        BLOCKS_PER_PROGRAM: tl.constexpr,
        REDUCTION: tl.constexpr,  # 0 = max over group, 1 = sum over group
        FORCE_LOCAL: tl.constexpr,  # trailing blocks pinned to +inf (Quest: the current page)
        FORCE_INIT: tl.constexpr,  # leading blocks pinned to +inf (sinks; Quest forces none)
    ):
        """One program scores BLOCKS_PER_PROGRAM physical blocks for one (query, KV head).

        q IS LOADED ONCE per program and reused across every block it covers. The obvious
        one-program-per-block version reloads q for each of them and launches total_q x kv_heads x
        num_blocks tiny programs; measured 2026-09-21 at L=128K/B=32 that cost 177 us against a
        dense attention of 329 us, i.e. 0.54 of dense for a pass that only touches 1/16 of the
        bytes. The work is memory-bound on the metadata, so the grid has to be coarse enough for
        each program to amortise its own setup.
        """
        pid_q = tl.program_id(0)
        pid_kh = tl.program_id(1)
        pid_chunk = tl.program_id(2)

        off_d = tl.arange(0, BLOCK_D)
        off_h = tl.arange(0, BLOCK_H)
        d_mask = off_d < HEAD_DIM
        h_mask = off_h < GROUP

        q = tl.load(
            q_ptr
            + pid_q * stride_q_t
            + (pid_kh * GROUP + off_h[:, None]) * stride_q_h
            + off_d[None, :],
            mask=h_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        # max(q*m, q*M) == relu(q)*M + (q-relu(q))*m, exactly, because M >= m
        q_pos = tl.maximum(q, 0.0)
        q_neg = q - q_pos

        req = tl.load(req_id_ptr + pid_q)
        n_valid = tl.load(n_valid_blocks_ptr + pid_q)
        n_logical = tl.load(n_valid_logical_ptr + pid_q)
        out_row = out_ptr + pid_kh * stride_o_h + pid_q * stride_o_t

        for i in tl.static_range(BLOCKS_PER_PROGRAM):
            blk = pid_chunk * BLOCKS_PER_PROGRAM + i
            if blk < max_blocks:
                if blk >= n_valid:
                    tl.store(out_row + blk, float("-inf"))
                elif (FORCE_INIT > 0) and (blk < FORCE_INIT):
                    tl.store(out_row + blk, float("inf"))
                elif (FORCE_LOCAL > 0) and (blk >= n_valid - FORCE_LOCAL):
                    tl.store(out_row + blk, float("inf"))
                else:
                    # int64 BEFORE the multiply. block_id * stride_m_b is 32767 * 65536 on the
                    # MHA shape at L=128K/B=32 -- 65,535 short of wrapping int32. The published
                    # 2026-09-21 run was correct by that margin, not by design.
                    block_id = tl.load(block_table_ptr + req * stride_bt_r + blk).to(tl.int64)
                    base = meta_ptr + block_id * stride_m_b + pid_kh * stride_m_h
                    acc = float("-inf")
                    for li in tl.static_range(LOGICAL_PER_BLOCK):
                        mx = tl.load(
                            base + 0 * stride_m_x + li * stride_m_l + off_d, mask=d_mask, other=0.0
                        ).to(tl.float32)
                        mn = tl.load(
                            base + 1 * stride_m_x + li * stride_m_l + off_d, mask=d_mask, other=0.0
                        ).to(tl.float32)
                        per_head = tl.sum(q_pos * mx[None, :] + q_neg * mn[None, :], axis=1)
                        per_head = tl.where(
                            h_mask, per_head, float("-inf") if REDUCTION == 0 else 0.0
                        )
                        if REDUCTION == 0:
                            page_score = tl.max(per_head, axis=0)
                        else:
                            page_score = tl.sum(per_head, axis=0)
                        logical_id = blk * LOGICAL_PER_BLOCK + li
                        page_score = tl.where(logical_id < n_logical, page_score, float("-inf"))
                        acc = tl.maximum(acc, page_score)
                    tl.store(out_row + blk, acc)


    @triton.jit
    def _quest_score_dot_kernel(
        q_ptr,  # [total_q, num_q_heads, head_dim] bf16 / f16
        meta_ptr,  # [num_blocks, num_kv_heads, 2, LOGICAL_PER_BLOCK, head_dim]
        block_table_ptr,  # [num_reqs, max_blocks]
        req_id_ptr,  # [total_q]
        n_valid_blocks_ptr,  # [total_q]
        n_valid_logical_ptr,  # [total_q]
        out_ptr,  # [num_kv_heads, total_q, num_blocks] f32
        stride_q_t,
        stride_q_h,
        stride_m_b,
        stride_m_h,
        stride_m_x,
        stride_m_l,
        stride_bt_r,
        stride_o_h,
        stride_o_t,
        max_blocks,
        num_meta_blocks,
        GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_H: tl.constexpr,  # >= 16, the MMA's M
        LOGICAL_PER_BLOCK: tl.constexpr,
        TB: tl.constexpr,  # physical blocks per program
        CB: tl.constexpr,  # physical blocks per MMA chunk (the loop body); TB % CB == 0
        CP: tl.constexpr,  # = CB * LOGICAL_PER_BLOCK logical pages per chunk (the MMA's N)
        REDUCTION: tl.constexpr,  # 0 = max over group, 1 = sum over group
        FORCE_LOCAL: tl.constexpr,
        FORCE_INIT: tl.constexpr,
    ):
        """The bandwidth version of ``_quest_score_kernel``: one program scores TB physical blocks of one (query,
        KV head), CB blocks (CP logical pages) per loop iteration with two tensor-core MMAs; the loop lets Triton
        pipeline the next chunk's metadata loads behind the current chunk's MMA (``num_stages``).

        The bound ``sum_d max(q_d m_d, q_d M_d)`` is ``relu(q) . M + (q - relu(q)) . m`` exactly (``M >= m``), so
        for a tile of pages it is ``[q_pos; q_neg] x [M; m]^T``: two ``[BLOCK_H, D] x [D, CP]`` MMAs on the bf16
        operands (``relu(q)`` and ``q - relu(q)`` are exact in bf16, and a bf16 x bf16 product is exact in fp32, so
        the only difference from the elementwise kernel is the fp32 summation order). Each page's metadata
        (``2 x D`` values) is read once, contiguously; the group reduction, the logical -> physical max, the validity
        masks and the forced blocks are applied on the ``[BLOCK_H, CP]`` result in registers.
        """
        pid_q = tl.program_id(0)
        pid_kh = tl.program_id(1)
        pid_tile = tl.program_id(2)

        off_d = tl.arange(0, HEAD_DIM)
        off_h = tl.arange(0, BLOCK_H)
        h_mask = off_h < GROUP
        q = tl.load(
            q_ptr + pid_q * stride_q_t + (pid_kh * GROUP + off_h[:, None]) * stride_q_h + off_d[None, :],
            mask=h_mask[:, None],
            other=0.0,
        )
        zero = tl.zeros_like(q)
        q_pos = tl.where(q > zero, q, zero)  # relu(q), exact in the input dtype (the MMA operands stay bf16)
        q_neg = tl.where(q > zero, zero, q)  # q - relu(q)

        req = tl.load(req_id_ptr + pid_q)
        n_valid = tl.load(n_valid_blocks_ptr + pid_q)
        n_logical = tl.load(n_valid_logical_ptr + pid_q)
        out_row = out_ptr + pid_kh * stride_o_h + pid_q * stride_o_t
        bt_row = block_table_ptr + req * stride_bt_r
        meta_kh = meta_ptr + pid_kh * stride_m_h

        off_p = tl.arange(0, CP)
        p_blk = off_p // LOGICAL_PER_BLOCK
        li_of_p = off_p % LOGICAL_PER_BLOCK
        off_c = tl.arange(0, CB)
        for c in range(TB // CB):
            blk0 = pid_tile * TB + c * CB
            blk_of_p = blk0 + p_blk
            p_ok = (blk_of_p < max_blocks) & (blk_of_p < n_valid)
            # block ids of the chunk's pages (int64 before the multiply); invalid pages read block 0, masked
            bid = tl.load(bt_row + blk_of_p, mask=p_ok, other=0).to(tl.int64)
            bid = tl.minimum(tl.maximum(bid, 0), num_meta_blocks - 1)
            page_base = meta_kh + bid * stride_m_b + li_of_p * stride_m_l  # [CP]
            m_mask = p_ok[:, None] & (off_d[None, :] < HEAD_DIM)
            mx = tl.load(page_base[:, None] + 0 * stride_m_x + off_d[None, :], mask=m_mask, other=0.0)  # [CP, D]
            mn = tl.load(page_base[:, None] + 1 * stride_m_x + off_d[None, :], mask=m_mask, other=0.0)
            sc = tl.dot(q_pos, tl.trans(mx)) + tl.dot(q_neg, tl.trans(mn))  # [BLOCK_H, CP] fp32
            if REDUCTION == 0:
                sc = tl.where(h_mask[:, None], sc, float("-inf"))
                page_score = tl.max(sc, axis=0)
            else:
                sc = tl.where(h_mask[:, None], sc, 0.0)
                page_score = tl.sum(sc, axis=0)
            logical_id = blk_of_p * LOGICAL_PER_BLOCK + li_of_p
            page_score = tl.where(p_ok & (logical_id < n_logical), page_score, float("-inf"))
            block_score = tl.max(tl.reshape(page_score, (CB, LOGICAL_PER_BLOCK)), axis=1)  # [CB]

            off_b = blk0 + off_c
            b_ok = off_b < max_blocks
            valid = off_b < n_valid
            block_score = tl.where(valid, block_score, float("-inf"))
            if FORCE_INIT > 0:
                block_score = tl.where(valid & (off_b < FORCE_INIT), float("inf"), block_score)
            if FORCE_LOCAL > 0:
                block_score = tl.where(valid & (off_b >= n_valid - FORCE_LOCAL), float("inf"), block_score)
            tl.store(out_row + off_b, block_score, mask=b_ok)

def quest_block_scores(
    q: torch.Tensor,
    meta: torch.Tensor,
    block_table: torch.Tensor,
    req_ids: torch.Tensor,
    n_valid_blocks: torch.Tensor,
    n_valid_logical: torch.Tensor,
    num_kv_heads: int,
    group_reduction: str = "max",
    force_local: int = 0,
    force_init: int = 0,
    blocks_per_program: int = 8,
    impl: Optional[str] = None,
) -> torch.Tensor:
    """Per-(KV head, query, physical block) Quest score, ready for a bare top-k.

    ``impl``: ``"dot"`` (default; env ``QUEST_SCORE_IMPL``) = the tensor-core tile kernel
    (:func:`_quest_score_dot_kernel`, 2026-09-27: memory-bound on the metadata), ``"classic"`` = the
    elementwise per-block kernel it replaces (kept as the cross-check; same scores up to fp32 summation order).

    Args:
        q: ``[total_q, num_q_heads, head_dim]`` post-RoPE queries.
        meta: ``[num_blocks, num_kv_heads, 2, logical_per_block, head_dim]``.
        block_table: ``[num_reqs, max_blocks]``.
        req_ids / n_valid_blocks / n_valid_logical: ``[total_q]``.

    Returns:
        ``[num_kv_heads, total_q, max_blocks]`` float32: ``-inf`` past each query's valid range and
        ``+inf`` on forced blocks, so :func:`quest_select_blocks` is one ``topk`` and nothing else.
        Blocks are the last, contiguous axis because ``topk`` reduces over it.
    """
    if not _HAS_TRITON:
        return quest_block_scores_torch(
            q,
            meta,
            block_table,
            req_ids,
            n_valid_blocks,
            n_valid_logical,
            num_kv_heads,
            group_reduction,
            force_local,
            force_init,
        )
    total_q, num_q_heads, head_dim = q.shape
    logical_per_block = meta.shape[3]
    group = num_q_heads // num_kv_heads
    max_blocks = block_table.shape[1]

    out = torch.empty((num_kv_heads, total_q, max_blocks), device=q.device, dtype=torch.float32)
    impl = impl or _SCORE_IMPL
    if impl == "dot" and q.dtype in (torch.bfloat16, torch.float16) and meta.dtype == q.dtype \
            and head_dim & (head_dim - 1) == 0 and 16 <= head_dim <= 256 and logical_per_block & (logical_per_block - 1) == 0:
        # CB physical blocks per MMA chunk (CP = CB * logical_per_block pages = the MMA's N, >= 16); TB blocks per
        # program = a loop of TB // CB chunks that Triton pipelines
        cb = _SCORE_CB or max(16 // logical_per_block, 16)  # measured best: 16 blocks = 32 pages per MMA chunk
        tb = max(cb, _SCORE_TB or 4 * cb)  # 64 blocks per program, 4 pipelined chunks
        tb = (tb // cb) * cb
        cp = cb * logical_per_block
        grid = (total_q, num_kv_heads, (max_blocks + tb - 1) // tb)
        _quest_score_dot_kernel[grid](
            q,
            meta,
            block_table,
            req_ids,
            n_valid_blocks,
            n_valid_logical,
            out,
            q.stride(0),
            q.stride(1),
            meta.stride(0),
            meta.stride(1),
            meta.stride(2),
            meta.stride(3),
            block_table.stride(0),
            out.stride(0),
            out.stride(1),
            max_blocks,
            meta.shape[0],
            GROUP=group,
            HEAD_DIM=head_dim,
            BLOCK_H=max(16, triton.next_power_of_2(group)),
            LOGICAL_PER_BLOCK=logical_per_block,
            TB=tb,
            CB=cb,
            CP=cp,
            REDUCTION=0 if group_reduction == "max" else 1,
            FORCE_LOCAL=force_local,
            FORCE_INIT=force_init,
            num_warps=_SCORE_WARPS,
            num_stages=_SCORE_STAGES,
        )
        return out
    bpp = max(1, min(blocks_per_program, max_blocks))
    grid = (total_q, num_kv_heads, (max_blocks + bpp - 1) // bpp)
    _quest_score_kernel[grid](
        q,
        meta,
        block_table,
        req_ids,
        n_valid_blocks,
        n_valid_logical,
        out,
        q.stride(0),
        q.stride(1),
        meta.stride(0),
        meta.stride(1),
        meta.stride(2),
        meta.stride(3),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        max_blocks,
        GROUP=group,
        HEAD_DIM=head_dim,
        BLOCK_H=max(1, triton.next_power_of_2(group)),
        BLOCK_D=triton.next_power_of_2(head_dim),
        LOGICAL_PER_BLOCK=logical_per_block,
        BLOCKS_PER_PROGRAM=bpp,
        REDUCTION=0 if group_reduction == "max" else 1,
        FORCE_LOCAL=force_local,
        FORCE_INIT=force_init,
    )
    return out


def quest_block_scores_torch(
    q: torch.Tensor,
    meta: torch.Tensor,
    block_table: torch.Tensor,
    req_ids: torch.Tensor,
    n_valid_blocks: torch.Tensor,
    n_valid_logical: torch.Tensor,
    num_kv_heads: int,
    group_reduction: str = "max",
    force_local: int = 0,
    force_init: int = 0,
) -> torch.Tensor:
    """Reference for :func:`quest_block_scores`. Same contract, plain PyTorch, runs on CPU."""
    total_q, num_q_heads, head_dim = q.shape
    logical_per_block = meta.shape[3]
    group = num_q_heads // num_kv_heads
    max_blocks = block_table.shape[1]
    device = q.device

    ids = block_table[req_ids.long()]  # [total_q, max_blocks]
    # padding slots in a block table are not guaranteed to be real ids; clamp before the
    # gather. Their scores are masked to -inf below, so the value read never matters.
    ids = ids.clamp(0, meta.shape[0] - 1)
    slab = meta[ids.reshape(-1).long()].float()  # [total_q*max_blocks, Hkv, 2, L, D]
    slab = slab.view(total_q, max_blocks, num_kv_heads, 2, logical_per_block, head_dim)
    mx, mn = slab[:, :, :, 0], slab[:, :, :, 1]

    qf = q.float().view(total_q, num_kv_heads, group, head_dim)
    q_pos = torch.relu(qf)
    q_neg = qf - q_pos
    # [total_q, max_blocks, Hkv, group, L]
    per_head = torch.einsum("tkgd,tbkld->tbkgl", q_pos, mx) + torch.einsum(
        "tkgd,tbkld->tbkgl", q_neg, mn
    )
    reduced = per_head.amax(dim=3) if group_reduction == "max" else per_head.sum(dim=3)

    logical_id = torch.arange(max_blocks * logical_per_block, device=device).view(
        1, max_blocks, 1, logical_per_block
    )
    reduced = reduced.masked_fill(logical_id >= n_valid_logical.view(-1, 1, 1, 1), float("-inf"))
    scores = reduced.amax(dim=-1)  # [total_q, max_blocks, Hkv]

    block_id = torch.arange(max_blocks, device=device).view(1, max_blocks, 1)
    nvb = n_valid_blocks.view(-1, 1, 1)
    scores = scores.masked_fill(block_id >= nvb, float("-inf"))
    if force_init > 0:
        scores = scores.masked_fill((block_id < force_init) & (block_id < nvb), float("inf"))
    if force_local > 0:
        scores = scores.masked_fill(
            (block_id >= nvb - force_local) & (block_id < nvb), float("inf")
        )
    return scores.permute(2, 0, 1).contiguous()


if _HAS_TRITON:

    @triton.jit
    def _quest_meta_kernel(
        k_ptr,  # [num_blocks, num_kv_heads, block_size, head_dim]
        meta_ptr,  # [num_blocks, num_kv_heads, 2, LOGICAL_PER_BLOCK, head_dim]
        block_table_ptr,  # [num_reqs, max_blocks]
        lo_ptr,  # [num_reqs] first position whose page must be refreshed
        hi_ptr,  # [num_reqs] one past the last VALID position -- the request's kv_len
        stride_k_b,
        stride_k_h,
        stride_k_t,
        stride_m_b,
        stride_m_h,
        stride_m_x,
        stride_m_l,
        stride_bt_r,
        BLOCK_SIZE: tl.constexpr,
        LOGICAL_PAGE: tl.constexpr,
        LOGICAL_PER_BLOCK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """One program refreshes ONE physical block's logical pages for one (request, KV head).

        A page is recomputed when it intersects the request's ``[lo, hi)`` range, and it is
        recomputed over ALL of its valid keys (every position below ``hi``), not just the range:
        the range says which pages changed, the bound is a property of the whole page. The same
        kernel therefore serves the full build (``lo = 0``) and the per-step refresh
        (``lo = kv_len - new_tokens``); only the grid differs.
        """
        pid_r = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        lo = tl.load(lo_ptr + pid_r)
        hi = tl.load(hi_ptr + pid_r)
        blk = lo // BLOCK_SIZE + pid_b
        if (lo < hi) & (blk * BLOCK_SIZE < hi):
            # int64 before the multiply: block_id * stride_k_b exceeds int32 at 32K blocks
            block_id = tl.load(block_table_ptr + pid_r * stride_bt_r + blk).to(tl.int64)
            k_base = k_ptr + block_id * stride_k_b + pid_h * stride_k_h
            m_base = meta_ptr + block_id * stride_m_b + pid_h * stride_m_h
            off_d = tl.arange(0, BLOCK_D)
            d_mask = off_d < HEAD_DIM
            off_t = tl.arange(0, LOGICAL_PAGE)
            for li in tl.static_range(LOGICAL_PER_BLOCK):
                page_start = blk * BLOCK_SIZE + li * LOGICAL_PAGE
                if (page_start < hi) & (page_start + LOGICAL_PAGE > lo):
                    t_mask = (page_start + off_t) < hi
                    mask = t_mask[:, None] & d_mask[None, :]
                    ptrs = (
                        k_base + (li * LOGICAL_PAGE + off_t)[:, None] * stride_k_t + off_d[None, :]
                    )
                    k = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
                    kmax = tl.max(tl.where(mask, k, float("-inf")), axis=0)
                    kmin = tl.min(tl.where(mask, k, float("inf")), axis=0)
                    tl.store(
                        m_base + 0 * stride_m_x + li * stride_m_l + off_d,
                        kmax.to(meta_ptr.dtype.element_ty),
                        mask=d_mask,
                    )
                    tl.store(
                        m_base + 1 * stride_m_x + li * stride_m_l + off_d,
                        kmin.to(meta_ptr.dtype.element_ty),
                        mask=d_mask,
                    )


def _meta_geometry(
    k_paged: torch.Tensor, logical_page_size: int, meta: Optional[torch.Tensor]
) -> tuple[torch.Tensor, int]:
    num_blocks, num_kv_heads, block_size, head_dim = k_paged.shape
    if block_size % logical_page_size:
        raise ValueError(
            f"block_size ({block_size}) must be a multiple of logical_page_size "
            f"({logical_page_size})"
        )
    logical_per_block = block_size // logical_page_size
    if meta is None:
        meta = torch.empty(
            (num_blocks, num_kv_heads, 2, logical_per_block, head_dim),
            device=k_paged.device,
            dtype=k_paged.dtype,
        )
    # The page axis is compared loosely: an engine-owned metadata pool is a view over V2 storage
    # whose page count is its own (K/V share one pool and halve theirs), and a coalesced pool's
    # view may be non-contiguous along that axis. Everything the kernels index by is a stride.
    elif tuple(meta.shape[1:]) != (num_kv_heads, 2, logical_per_block, head_dim):
        raise ValueError(
            f"meta has per-page shape {tuple(meta.shape[1:])}, expected "
            f"{(num_kv_heads, 2, logical_per_block, head_dim)}"
        )
    return meta, logical_per_block


def _triton_meta_ok(k_paged: torch.Tensor, logical_page_size: int, meta: torch.Tensor) -> bool:
    # tl.arange needs a power of two; the kernel indexes head_dim with a unit stride
    pow2 = logical_page_size > 0 and logical_page_size & (logical_page_size - 1) == 0
    return _HAS_TRITON and pow2 and k_paged.stride(3) == 1 and meta.stride(4) == 1


def _refresh_meta_ranges(
    k_paged: torch.Tensor,
    block_table: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    logical_page_size: int,
    meta: torch.Tensor,
    max_blocks_in_range: int,
) -> torch.Tensor:
    """Launch the refresh kernel over per-request ``[lo, hi)`` position ranges."""
    num_blocks, num_kv_heads, block_size, head_dim = k_paged.shape
    logical_per_block = block_size // logical_page_size
    num_reqs = block_table.shape[0]
    if num_reqs == 0 or max_blocks_in_range <= 0:
        return meta
    grid = (num_reqs, num_kv_heads, max_blocks_in_range)
    _quest_meta_kernel[grid](
        k_paged,
        meta,
        block_table,
        lo,
        hi,
        k_paged.stride(0),
        k_paged.stride(1),
        k_paged.stride(2),
        meta.stride(0),
        meta.stride(1),
        meta.stride(2),
        meta.stride(3),
        block_table.stride(0),
        BLOCK_SIZE=block_size,
        LOGICAL_PAGE=logical_page_size,
        LOGICAL_PER_BLOCK=logical_per_block,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
    )
    return meta


def refresh_quest_meta_ranges(
    k_paged: torch.Tensor,
    block_table: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    logical_page_size: int,
    meta: torch.Tensor,
    max_blocks_in_range: int,
) -> torch.Tensor:
    """Refresh every logical page intersecting ``[lo[r], hi[r])`` for each request ``r``.

    The engine's entry point: after a prefill chunk or a decode step the touched range of request
    ``r`` is ``[kv_len - new_tokens, kv_len)`` and ``hi`` is its ``kv_len``. ``max_blocks_in_range``
    bounds the grid's third axis and must be a host value the caller derives from the largest
    ``new_tokens`` in the batch (``1`` block for single-token decode). ``lo``/``hi`` must be
    int32 CUDA tensors of length ``block_table.shape[0]``.
    """
    meta, _ = _meta_geometry(k_paged, logical_page_size, meta)
    if not _triton_meta_ok(k_paged, logical_page_size, meta):
        raise RuntimeError(
            "refresh_quest_meta_ranges needs the Triton path: power-of-two "
            "logical_page_size and unit-stride head_dim on k_paged and meta"
        )
    return _refresh_meta_ranges(
        k_paged,
        block_table,
        lo,
        hi,
        logical_page_size,
        meta,
        max_blocks_in_range=max_blocks_in_range,
    )


def quest_meta_max_blocks_in_range(new_tokens: int, block_size: int) -> int:
    """Most physical blocks ``new_tokens`` consecutive positions can touch (grid bound)."""
    if new_tokens <= 0:
        return 0
    return (new_tokens + 2 * block_size - 2) // block_size


def build_quest_meta(
    k_paged: torch.Tensor,
    block_table: torch.Tensor,
    kv_lens: torch.Tensor,
    logical_page_size: int,
    meta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build/refresh min-max metadata for every page of every request, from the paged K cache.

    Args:
        k_paged: ``[num_blocks, num_kv_heads, block_size, head_dim]``.
        block_table: ``[num_reqs, max_blocks]``.
        kv_lens: ``[num_reqs]`` valid length per request.

    This is the PREFILL-time cost: one pass over the keys the prefill just wrote. Blocks past
    each request's length are left untouched; the scorer masks them by ``n_valid_blocks`` and
    never reads their metadata. Recomputes each page from the cache rather than folding a
    single new key into a running bound as upstream does (``decode_page.cuh:422-446``):
    mathematically identical, and exact regardless of preemption, cache reuse or block
    eviction, which this engine all does. Per-step decode refresh is
    :func:`update_quest_meta_step`.
    """
    meta, _ = _meta_geometry(k_paged, logical_page_size, meta)
    if not _triton_meta_ok(k_paged, logical_page_size, meta):
        return build_quest_meta_torch(k_paged, block_table, kv_lens, logical_page_size, meta)
    lo = torch.zeros_like(kv_lens)
    return _refresh_meta_ranges(
        k_paged,
        block_table,
        lo,
        kv_lens,
        logical_page_size,
        meta,
        max_blocks_in_range=int(block_table.shape[1]),
    )


def update_quest_meta_step(
    k_paged: torch.Tensor,
    block_table: torch.Tensor,
    kv_lens: torch.Tensor,
    logical_page_size: int,
    meta: torch.Tensor,
    new_tokens: int = 1,
) -> torch.Tensor:
    """Refresh only the logical pages holding each request's last ``new_tokens`` positions.

    This is the DECODE-time cost that the 2026-09-21 self-attention benchmark left outside the
    timed region. ``kv_lens`` is the length AFTER the append, so the refreshed pages are those
    intersecting ``[kv_len - new_tokens, kv_len)``; each is recomputed over all of its valid keys
    (``logical_page_size`` rows of ``head_dim``), so the read is O(page) and exact whatever the
    page held before. The grid is a static function of ``new_tokens`` and ``block_size`` -- no
    device-to-host sync -- so it captures into a CUDA graph.
    """
    meta, _ = _meta_geometry(k_paged, logical_page_size, meta)
    if new_tokens <= 0:
        return meta
    if not _triton_meta_ok(k_paged, logical_page_size, meta):
        return build_quest_meta_torch(k_paged, block_table, kv_lens, logical_page_size, meta)
    block_size = int(k_paged.shape[2])
    lo = (kv_lens - new_tokens).clamp_(min=0)
    return _refresh_meta_ranges(
        k_paged,
        block_table,
        lo,
        kv_lens,
        logical_page_size,
        meta,
        max_blocks_in_range=quest_meta_max_blocks_in_range(new_tokens, block_size),
    )


def build_quest_meta_torch(
    k_paged: torch.Tensor,
    block_table: torch.Tensor,
    kv_lens: torch.Tensor,
    logical_page_size: int,
    meta: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference for :func:`build_quest_meta`: the same result, as a plain PyTorch loop.

    Kept as the definition the Triton kernel is tested against, and as the fallback where
    Triton is absent or the page size is not a power of two.
    """
    meta, logical_per_block = _meta_geometry(k_paged, logical_page_size, meta)
    num_blocks, num_kv_heads, block_size, head_dim = k_paged.shape
    num_reqs, max_blocks = block_table.shape
    pos = torch.arange(block_size, device=k_paged.device)
    for r in range(num_reqs):
        length = int(kv_lens[r])
        nb = (length + block_size - 1) // block_size
        for b in range(nb):
            bid = int(block_table[r, b])
            valid = (b * block_size + pos) < length  # [block_size]
            kb = k_paged[bid].float()  # [Hkv, block_size, D]
            vm = valid.view(1, block_size, 1)
            kmax = torch.where(vm, kb, torch.full_like(kb, float("-inf")))
            kmin = torch.where(vm, kb, torch.full_like(kb, float("inf")))
            shape = (num_kv_heads, logical_per_block, logical_page_size, head_dim)
            meta[bid, :, 0] = kmax.view(shape).amax(dim=2).to(meta.dtype)
            meta[bid, :, 1] = kmin.view(shape).amin(dim=2).to(meta.dtype)
    return meta


if _HAS_TRITON:

    @triton.jit
    def _quest_topk_kernel(
        scores_ptr,  # [num_kv_heads * total_q, num_blocks] f32 (-inf past the valid range, +inf forced)
        idx_ptr,  # [num_kv_heads * total_q, K] int32 out: the selected block ids (ascending), -1 padding
        num_blocks,
        stride_s,
        stride_i,
        K: tl.constexpr,
        NB: tl.constexpr,  # >= num_blocks, power of two
        ITERS: tl.constexpr,
    ):
        """Top-K of one score row: the largest threshold ``t`` with ``count(v > t) <= K`` by bisection over the
        finite range, then every ``v > t`` plus the lowest-index ``v == t`` until K (``+inf`` first, ``-inf``
        never). Same set as ``torch.topk`` except at exact ties, where torch's order is unspecified."""
        row = tl.program_id(0)
        off = tl.arange(0, NB)
        ok = off < num_blocks
        v = tl.load(scores_ptr + row * stride_s + off, mask=ok, other=float("-inf"))
        finite = ok & (v > float("-inf")) & (v < float("inf"))
        n_pos_inf = tl.sum((ok & (v == float("inf"))).to(tl.int32), 0)
        n_fin = tl.sum(finite.to(tl.int32), 0)
        need = tl.minimum(K, n_pos_inf + n_fin)  # never select -inf
        hi = tl.max(tl.where(finite, v, float("-inf")), 0)
        lo = tl.min(tl.where(finite, v, float("inf")), 0)
        # largest t in [lo, hi] with count(finite v > t) <= need - n_pos_inf; if need <= n_pos_inf nothing finite
        want = need - n_pos_inf
        t_lo = lo - 1.0
        t_hi = hi + 1.0
        for _ in tl.static_range(ITERS):
            mid = 0.5 * (t_lo + t_hi)
            c = tl.sum((finite & (v > mid)).to(tl.int32), 0)
            t_lo = tl.where(c <= want, t_lo, mid)
            t_hi = tl.where(c <= want, mid, t_hi)
        strict = (ok & (v == float("inf"))) | (finite & (v > t_hi))
        n_strict = tl.sum(strict.to(tl.int32), 0)
        band = finite & (v <= t_hi) & (v > t_lo)
        bpos = tl.cumsum(band.to(tl.int32), 0) - 1
        sel = strict | (band & (bpos < need - n_strict))
        pos = tl.cumsum(sel.to(tl.int32), 0) - 1
        tl.store(idx_ptr + row * stride_i + pos, off.to(tl.int32), mask=sel & (pos < K))
        n_sel = tl.sum(sel.to(tl.int32), 0)
        pad = tl.arange(0, K)
        tl.store(idx_ptr + row * stride_i + pad, tl.full((K,), -1, tl.int32), mask=pad >= n_sel)


def quest_select_blocks(scores: torch.Tensor, topk: int, impl: Optional[str] = None) -> torch.Tensor:
    """Top-k over ``[num_kv_heads, total_q, num_blocks]`` -> ``[num_kv_heads, total_q, topk]``.

    Validity masking and forced blocks are already baked into ``scores`` by
    :func:`quest_block_scores`, so this is one ``topk`` and a ``-1`` fill for the padding the
    downstream expansion drops.

    It exists instead of the compiled ``minimax_m3_select_blocks`` because that op accepts only
    ``topk=16`` (``MSA_REQUIRED_TOPK``). Quest's evaluation is a budget SWEEP -- the paper reports
    32 through 4096 -- so a fixed top-k would have silently pinned every arm to one budget.
    """
    num_kv_heads, total_q, num_blocks = scores.shape
    k = min(topk, num_blocks)
    if _HAS_TRITON and (impl or _TOPK_IMPL) == "triton" and scores.is_cuda and scores.dtype == torch.float32 \
            and k & (k - 1) == 0 and k >= 16:
        idx = torch.empty((num_kv_heads, total_q, topk), device=scores.device, dtype=torch.int32)
        rows = num_kv_heads * total_q
        nb2 = max(16, triton.next_power_of_2(num_blocks))
        _quest_topk_kernel[(rows,)](
            scores.reshape(rows, num_blocks), idx.view(rows, topk), num_blocks, num_blocks, topk,
            K=k, NB=nb2, ITERS=32, num_warps=4 if nb2 <= 4096 else 8)
        if topk > k:
            idx[..., k:] = -1
        return idx
    top = scores.topk(k, dim=-1)
    idx = torch.where(top.values > float("-inf"), top.indices, torch.full_like(top.indices, -1)).to(
        torch.int32
    )
    if k < topk:  # keep the caller's width so downstream shapes stay static under CUDA graphs
        idx = torch.cat(
            [
                idx,
                torch.full(
                    (num_kv_heads, total_q, topk - k), -1, device=scores.device, dtype=torch.int32
                ),
            ],
            dim=-1,
        )
    return idx
