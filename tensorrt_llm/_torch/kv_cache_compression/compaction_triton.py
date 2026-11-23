# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton in-place KV-page mover: the native ``sparse_kv_cache_compact_layers`` for
geometries it does not ship (head size 256, non-bf16, other page sizes).

Contract (identical to the native op): for request r and KV head h, move
``count = offsets[r+1] - offsets[r]`` tokens, ``source = indices[h, offsets[r] + j]``
-> ``destination = bases[r] + j`` for ``j < count``, for both the K and the V plane,
inside the request's paged sequence (``page_table[r, pos // tpb] // 2`` is the
physical page). Sources are ascending with ``source[j] >= destination[j]`` (kept
ordinals are sorted; the protected tail follows them), so one program per
(request, head) walking the moves in ascending blocks, loading a block before
storing it, never clobbers a source it still needs.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import triton
import triton.language as tl

# The hole-filling mover (compaction_holefill.py) is re-exported here: callers that only know this
# module (the fair per-layer bench) probe for ``build_holefill_plan``.
from .compaction_holefill import HoleFillPlan, build_holefill_plan  # noqa: F401

K_PLANES_PER_POOL_PAGE = tl.constexpr(2)

# Geometries the native op ships kernels for (bf16 only; see sparseKvCacheCompactOp.cpp).
_NATIVE_HEAD_DIMS = (64, 128)
_NATIVE_TOKENS_PER_BLOCK = (32, 128)


def native_compaction_supported(pool: torch.Tensor) -> bool:
    _, kv_factor, _, tokens_per_block, head_dim = (int(v) for v in pool.shape)
    return (
        pool.dtype == torch.bfloat16
        and kv_factor == 2
        and head_dim in _NATIVE_HEAD_DIMS
        and tokens_per_block in _NATIVE_TOKENS_PER_BLOCK
    )


@triton.jit
def _tri_move_kernel(
    pool,
    s_page,
    s_plane,
    s_kv,
    s_tok,
    page_table,  # int32 [reqcap, staged] (K entries)
    pt_stride_req,
    move_indices,  # int32 [rows, total]
    mi_stride_row,
    row_base,  # decision row of this launch's layer slot (0 or slot * num_kv_heads)
    move_offsets,  # int32 [reqcap + 1]
    destination_bases,  # int32 [reqcap]
    TOKENS_PER_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BROADCAST: tl.constexpr,
):
    request = tl.program_id(0)
    head = tl.program_id(1)
    begin = tl.load(move_offsets + request)
    end = tl.load(move_offsets + request + 1)
    count = end - begin
    dest_base = tl.load(destination_bases + request)
    if BROADCAST:
        row = move_indices + head.to(tl.int64) * mi_stride_row
    else:
        row = move_indices + (row_base + head).to(tl.int64) * mi_stride_row
    table = page_table + request.to(tl.int64) * pt_stride_req
    d = tl.arange(0, D_BLOCK)
    for m0 in range(0, count, BLOCK_M):
        m = m0 + tl.arange(0, BLOCK_M)
        valid = m < count
        src = tl.load(row + begin + m, mask=valid, other=0)
        dst = dest_base + m
        src_page = (
            tl.load(table + src // TOKENS_PER_BLOCK, mask=valid, other=0) // K_PLANES_PER_POOL_PAGE
        ).to(tl.int64)
        dst_page = (
            tl.load(table + dst // TOKENS_PER_BLOCK, mask=valid, other=0) // K_PLANES_PER_POOL_PAGE
        ).to(tl.int64)
        src_off = src_page * s_page + head * s_kv + (src % TOKENS_PER_BLOCK).to(tl.int64) * s_tok
        dst_off = dst_page * s_page + head * s_kv + (dst % TOKENS_PER_BLOCK).to(tl.int64) * s_tok
        # Same-row moves are no-ops; skipping them keeps identical bytes without a read-write hazard.
        moving = valid & (src != dst)
        for plane in tl.static_range(0, 2):
            for d0 in tl.static_range(0, HEAD_DIM, D_BLOCK):
                col = d0 + d
                mask = moving[:, None] & (col < HEAD_DIM)[None, :]
                values = tl.load(
                    pool + plane * s_plane + src_off[:, None] + col[None, :], mask=mask
                )
                # The tile is spread over the CTA's threads: every thread must finish loading
                # before any thread stores (a destination row of this block can be another
                # move's source row), and every store must land before the next block loads.
                tl.debug_barrier()
                tl.store(
                    pool + plane * s_plane + dst_off[:, None] + col[None, :], values, mask=mask
                )
                tl.debug_barrier()


def compact_triton(
    pools: Sequence[torch.Tensor],
    page_table: torch.Tensor,
    move_indices: torch.Tensor,
    move_offsets: torch.Tensor,
    destination_bases: torch.Tensor,
    source_layer_indices: Optional[torch.Tensor],
    *,
    request_count: int,
) -> None:
    """Move packed sources in place for every pool of one geometry group.

    Mirrors the native op's arguments: ``move_indices`` is ``[Hkv, total]`` (one
    decision row per head, shared by every layer) or ``[L * Hkv, total]`` when
    ``source_layer_indices[i]`` names the decision-row slot of ``pools[i]``.
    """
    first = pools[0]
    _, kv_factor, num_kv_heads, tokens_per_block, head_dim = (int(v) for v in first.shape)
    if kv_factor != 2:
        raise ValueError("compact_triton expects K/V-interleaved pools")
    if first.stride(4) != 1 or first.stride(3) != head_dim:
        raise ValueError("compact_triton expects contiguous [tokens, head_dim] pages")
    if request_count == 0:
        return
    per_layer = source_layer_indices is not None
    slots = source_layer_indices.tolist() if per_layer else [0] * len(pools)
    d_block = min(128, triton.next_power_of_2(head_dim))
    for pool, slot in zip(pools, slots):
        _tri_move_kernel[(request_count, num_kv_heads)](
            pool,
            int(pool.stride(0)),
            int(pool.stride(1)),
            int(pool.stride(2)),
            int(pool.stride(3)),
            page_table,
            int(page_table.stride(0)),
            move_indices,
            int(move_indices.stride(-2)) if move_indices.ndim >= 2 else int(move_indices.shape[-1]),
            int(slot) * num_kv_heads,
            move_offsets,
            destination_bases,
            TOKENS_PER_BLOCK=tokens_per_block,
            HEAD_DIM=head_dim,
            D_BLOCK=d_block,
            BLOCK_M=32,
            BROADCAST=not per_layer,
            num_warps=4,
        )


def compact_dispatch(
    compact_args: Sequence[tuple],
    *,
    request_count: int,
    compactor: str = "auto",
) -> List[str]:
    """Run each pool group's move with the native op when it can, else the Triton mover.

    ``compact_args`` entries are the tuples ``build_compaction_params`` produced:
    ``(pools, pool_pointers, page_table, move_indices, move_offsets, destination_bases,
    source_layer_indices)``. Returns the mover used per group (for logging/tests).
    """
    used = []
    for (
        pools,
        pool_pointers,
        page_table,
        move_indices,
        move_offsets,
        destination_bases,
        slots,
    ) in compact_args:
        use_native = compactor == "native" or (
            compactor == "auto" and native_compaction_supported(pools[0])
        )
        if compactor == "native" and not native_compaction_supported(pools[0]):
            raise ValueError(
                f"native compaction does not support pools of shape {tuple(pools[0].shape)} / {pools[0].dtype}"
            )
        if use_native:
            torch.ops.trtllm.sparse_kv_cache_compact_layers(
                pools,
                pool_pointers,
                page_table,
                move_indices,
                move_offsets,
                destination_bases,
                slots,
            )
            used.append("native")
        else:
            compact_triton(
                pools,
                page_table,
                move_indices,
                move_offsets,
                destination_bases,
                slots,
                request_count=request_count,
            )
            used.append("triton")
    return used
