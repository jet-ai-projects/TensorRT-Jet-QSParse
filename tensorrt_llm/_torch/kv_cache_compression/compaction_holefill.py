# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hole-filling KV-page compaction for TriAttention's Triton path.

The shift-down mover (``compaction_triton.py``, the native op's contract) rewrites
every kept row above the first evicted one: with ``beta = 128`` evictions spread over
a 4,224-token window ~4,060 of the 4,096 kept rows move per (request, head, layer)
each round -- 34 GB per round on Qwen3.8-27B at batch 64, for 128 evicted tokens.

The selection rule fixes the keep SET; the cache ORDER is free: stored keys carry
their own RoPE rotation (no re-RoPE), decode attention over the compacted cache is
order-invariant, and the scorer uses a token's cache position only to address it.
So this mover leaves the kept rows of the low zone ``[pinned, pinned + keep)`` where
they are and moves only

* the kept rows that sit ABOVE the low zone into the holes (evicted rows) inside it,
  ascending on both sides, then
* the protected tail ``[valid_len, valid_len + tail)`` down to
  ``[pinned + keep, pinned + keep + tail)``,

i.e. ``h + tail`` rows with ``h`` = evicted rows inside the low zone (``<=`` the
evicted count, ~beta). The kept set after the round is identical to the shift
mover's; only the order of the kept rows -- hence the lowest-index tie-break of a
later round and dump ordinals -- may differ. SWA layers (whose order matters) are
not on the Triton path and are refused.

Hazards: hole-fill pairs have ``source >= pinned + keep > target`` and distinct
targets, so they are mutually independent. A tail target can coincide with a
hole-fill source (a kept row just above the low zone) or with an earlier tail
source; the tail is listed after the hole-fill pairs and one program per (request,
head, layer) walks its pairs in ascending blocks, loading a block before storing it
(``tl.debug_barrier``), so every source is read before a later pair overwrites it.

One launch moves every layer of a pool group (grid ``(requests, KV heads, layers)``
over a pool-pointer table) where the shift mover launches once per layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import triton
import triton.language as tl

K_PLANES_PER_POOL_PAGE = tl.constexpr(2)
_INT32_MAX = 2147483647


@triton.jit
def _tri_pack_hole_moves_kernel(
    kept_ordinal_rows,  # int32 [rows, KEEP_CAPACITY]: ascending absolute ordinals, keep_count valid
    valid_seq_lens,  # int32 [reqcap]
    row_keep_counts,  # int32 [reqcap]
    destination_bases,  # int32 [reqcap]: the pinned prefix length
    move_offsets,  # int32 [reqcap + 1]: cumulative (evicted + tail) per request
    move_sources,  # int32 [out_rows, TOTAL]
    move_targets,  # int32 [out_rows, TOTAL]
    KEEP_CAPACITY: tl.constexpr,
    DECISION_ROWS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per (request, decision row): (source, target) pairs = high kept rows -> low-zone
    holes (both ascending), then the protected tail, then no-op padding up to the
    request's capacity. A decision row of 1 (union) feeds every KV head's row."""
    BROADCAST: tl.constexpr = DECISION_ROWS == 1
    request = tl.program_id(0)
    decision_row = tl.program_id(1)
    row = request * DECISION_ROWS + decision_row
    kept_row = kept_ordinal_rows + row.to(tl.int64) * KEEP_CAPACITY
    keep = tl.load(row_keep_counts + request)
    pinned = tl.load(destination_bases + request)
    valid_len = tl.load(valid_seq_lens + request)
    begin = tl.load(move_offsets + request)
    end = tl.load(move_offsets + request + 1)
    capacity = end - begin
    low_end = pinned + keep
    evicted = valid_len - low_end
    tail = capacity - evicted
    lane = tl.arange(0, BLOCK)

    # Kept rows above the low zone form a suffix of the ascending kept row.
    high = 0
    for start in range(0, KEEP_CAPACITY, BLOCK):
        index = start + lane
        present = index < keep
        ordinal = tl.load(kept_row + index, mask=present, other=0)
        high += tl.sum((present & (ordinal >= low_end)).to(tl.int32), axis=0)
    first_high = keep - high

    # Walk the low zone: a hole is a position no low-zone kept entry names. The kept
    # entries inside a block are a contiguous slice of the (sorted) low-zone kept
    # entries starting at ``consumed``, at most BLOCK of them.
    holes = 0
    consumed = 0
    for block_start in range(pinned, low_end, BLOCK):
        position = block_start + lane
        in_zone = position < low_end
        candidate = tl.load(
            kept_row + consumed + lane, mask=(consumed + lane) < first_high, other=2147483647
        )
        member = tl.sum((position[:, None] == candidate[None, :]).to(tl.int32), axis=1)
        hole = in_zone & (member == 0)
        hole_i32 = hole.to(tl.int32)
        rank = holes + tl.cumsum(hole_i32, axis=0) - hole_i32
        source = tl.load(kept_row + first_high + rank, mask=hole, other=0)
        if BROADCAST:
            for head in tl.static_range(0, NUM_KV_HEADS):
                out = head * TOTAL + begin.to(tl.int64) + rank
                tl.store(move_sources + out, source, mask=hole)
                tl.store(move_targets + out, position, mask=hole)
        else:
            out = decision_row.to(tl.int64) * TOTAL + begin.to(tl.int64) + rank
            tl.store(move_sources + out, source, mask=hole)
            tl.store(move_targets + out, position, mask=hole)
        holes += tl.sum(hole_i32, axis=0)
        consumed += tl.sum((candidate < block_start + BLOCK).to(tl.int32), axis=0)

    # The protected tail follows the hole fills; no-op pairs pad to the capacity.
    for tail_start in range(0, capacity - high, BLOCK):
        index = tail_start + lane
        valid = index < capacity - high
        is_tail = index < tail
        source = tl.where(is_tail, valid_len + index, pinned)
        target = tl.where(is_tail, low_end + index, pinned)
        if BROADCAST:
            for head in tl.static_range(0, NUM_KV_HEADS):
                out = head * TOTAL + begin.to(tl.int64) + high + index
                tl.store(move_sources + out, source, mask=valid)
                tl.store(move_targets + out, target, mask=valid)
        else:
            out = decision_row.to(tl.int64) * TOTAL + begin.to(tl.int64) + high + index
            tl.store(move_sources + out, source, mask=valid)
            tl.store(move_targets + out, target, mask=valid)


@triton.jit
def _tri_move_pairs_kernel(
    pool_pointers,  # int64 [layers]: bf16 pool base of each layer of the group
    s_page,
    s_plane,
    s_kv,
    s_tok,
    page_table,  # int32 [reqcap, staged] (K entries: physical_page * 2)
    pt_stride_req,
    layer_slots,  # int32 [layers]: decision-row slot of each layer (0 when rows are shared)
    move_sources,  # int32 [rows, TOTAL]
    move_targets,
    total,  # row stride of the pair tables
    move_offsets,  # int32 [reqcap + 1]
    NUM_KV_HEADS: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    D_BLOCK: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    request = tl.program_id(0)
    head = tl.program_id(1)
    layer = tl.program_id(2)
    pool = tl.load(pool_pointers + layer).to(tl.pointer_type(tl.bfloat16))
    slot = tl.load(layer_slots + layer)
    row = (slot * NUM_KV_HEADS + head).to(tl.int64) * total
    begin = tl.load(move_offsets + request)
    end = tl.load(move_offsets + request + 1)
    count = end - begin
    table = page_table + request.to(tl.int64) * pt_stride_req
    d = tl.arange(0, D_BLOCK)
    for m0 in range(0, count, BLOCK_M):
        m = m0 + tl.arange(0, BLOCK_M)
        valid = m < count
        src = tl.load(move_sources + row + begin + m, mask=valid, other=0)
        dst = tl.load(move_targets + row + begin + m, mask=valid, other=0)
        src_page = (
            tl.load(table + src // TOKENS_PER_BLOCK, mask=valid, other=0) // K_PLANES_PER_POOL_PAGE
        ).to(tl.int64)
        dst_page = (
            tl.load(table + dst // TOKENS_PER_BLOCK, mask=valid, other=0) // K_PLANES_PER_POOL_PAGE
        ).to(tl.int64)
        src_off = src_page * s_page + head * s_kv + (src % TOKENS_PER_BLOCK).to(tl.int64) * s_tok
        dst_off = dst_page * s_page + head * s_kv + (dst % TOKENS_PER_BLOCK).to(tl.int64) * s_tok
        moving = valid & (src != dst)
        for plane in tl.static_range(0, 2):
            for d0 in tl.static_range(0, HEAD_DIM, D_BLOCK):
                col = d0 + d
                mask = moving[:, None] & (col < HEAD_DIM)[None, :]
                values = tl.load(pool + plane * s_plane + src_off[:, None] + col[None, :], mask=mask)
                # Every thread finishes loading before any thread stores (a target row of this
                # block can be a later pair's source), and every store lands before the next load.
                tl.debug_barrier()
                tl.store(pool + plane * s_plane + dst_off[:, None] + col[None, :], values, mask=mask)
                tl.debug_barrier()


@dataclass
class HoleFillPlan:
    """One compacted cache's hole-filling launch bindings (built once, replayed every round)."""

    decision_rows: int
    num_kv_heads: int
    keep_capacity: int
    request_capacity: int
    move_sources: torch.Tensor
    move_targets: torch.Tensor
    pack_args: Tuple[torch.Tensor, ...] = ()
    groups: List[Tuple[object, ...]] = field(default_factory=list)

    @property
    def launches_per_round(self) -> int:
        return 1 + len(self.groups)

    def pack(self, row_keep_counts: torch.Tensor, *, request_count: int) -> None:
        if request_count == 0:
            return
        kept, valid_seq_lens, destination_bases, move_offsets = self.pack_args
        _tri_pack_hole_moves_kernel[(request_count, self.decision_rows)](
            kept,
            valid_seq_lens,
            row_keep_counts,
            destination_bases,
            move_offsets,
            self.move_sources,
            self.move_targets,
            KEEP_CAPACITY=self.keep_capacity,
            DECISION_ROWS=self.decision_rows,
            NUM_KV_HEADS=self.num_kv_heads,
            TOTAL=int(self.move_sources.shape[1]),
            BLOCK=128,
            num_warps=4,
        )

    def move(self, *, request_count: int) -> None:
        if request_count == 0:
            return
        move_offsets = self.pack_args[3]
        for pools, pool_pointers, strides, page_table, layer_slots in self.groups:
            _, kv_factor, num_kv_heads, tokens_per_block, head_dim = (int(v) for v in pools[0].shape)
            s_page, s_plane, s_kv, s_tok = strides
            _tri_move_pairs_kernel[(request_count, num_kv_heads, len(pools))](
                pool_pointers,
                s_page,
                s_plane,
                s_kv,
                s_tok,
                page_table,
                int(page_table.stride(0)),
                layer_slots,
                self.move_sources,
                self.move_targets,
                int(self.move_sources.shape[1]),
                move_offsets,
                NUM_KV_HEADS=num_kv_heads,
                TOKENS_PER_BLOCK=tokens_per_block,
                HEAD_DIM=head_dim,
                D_BLOCK=min(128, triton.next_power_of_2(head_dim)),
                BLOCK_M=32,
                num_warps=4,
            )

    def compact(self, row_keep_counts: torch.Tensor, *, request_count: int) -> None:
        self.pack(row_keep_counts, request_count=request_count)
        self.move(request_count=request_count)


def build_holefill_plan(
    layout: Dict[str, object],
    *,
    block_offsets: torch.Tensor,
    kept_ordinals: torch.Tensor,
    source_lengths: torch.Tensor,
    dense_destination_bases: torch.Tensor,
    dense_move_offsets: torch.Tensor,
    protected_tail_capacity: int,
    selection_width: int,
) -> HoleFillPlan:
    """Pre-bind the hole-filling mover of one cache (same inputs as ``build_compaction_params``
    plus the selection width, which bounds a request's evicted count).

    ``dense_move_offsets[r]`` must hold the cumulative ``evicted + tail`` per request (the
    shift mover's offsets count ``keep + tail`` instead); ``kept_ordinals`` rows are read
    up to the request's keep count at pack time.
    """
    layer_pools = layout["layer_pools"]
    dense_layers = tuple(int(layer) for layer in layout["dense_layers"])
    layer_pool_ids = tuple(int(pool_id) for pool_id in layout["layer_pool_ids"])
    if layout.get("swa_layers"):
        raise NotImplementedError("hole-filling compaction does not support SWA layers")
    first_pool = layer_pools[dense_layers[0]]
    device = first_pool.device
    max_requests = int(source_lengths.shape[0])
    keep_capacity = int(kept_ordinals.shape[1])
    num_kv_heads = int(first_pool.shape[2])
    decision_rows = int(kept_ordinals.shape[0]) // max_requests
    if decision_rows * max_requests != int(kept_ordinals.shape[0]):
        raise ValueError("kept_ordinal_rows rows must be a multiple of max_requests")
    if decision_rows not in (1, num_kv_heads, len(dense_layers) * num_kv_heads):
        raise ValueError(
            f"unsupported decision layout: {decision_rows} rows for "
            f"{num_kv_heads} heads x {len(dense_layers)} dense layers"
        )
    per_layer = len(dense_layers) > 1 and decision_rows == len(dense_layers) * num_kv_heads
    out_rows = len(dense_layers) * num_kv_heads if per_layer else num_kv_heads
    # A request evicts at most its window (<= selection width) rows, plus its tail.
    total = max_requests * (int(selection_width) + int(protected_tail_capacity))
    move_sources = torch.empty((out_rows, total), dtype=torch.int32, device=device)
    move_targets = torch.empty((out_rows, total), dtype=torch.int32, device=device)
    plan = HoleFillPlan(
        decision_rows=decision_rows,
        num_kv_heads=num_kv_heads,
        keep_capacity=keep_capacity,
        request_capacity=max_requests,
        move_sources=move_sources,
        move_targets=move_targets,
        pack_args=(kept_ordinals, source_lengths, dense_destination_bases, dense_move_offsets),
    )
    grouped: Dict[tuple, List[Tuple[int, torch.Tensor, torch.Tensor]]] = {}
    for slot, layer in enumerate(dense_layers):
        pool = layer_pools[layer]
        if pool.dtype != torch.bfloat16:
            raise ValueError("hole-filling compaction expects bf16 K/V-interleaved pools")
        if int(pool.shape[1]) != 2 or int(pool.stride(4)) != 1 or int(pool.stride(3)) != int(pool.shape[4]):
            raise ValueError("hole-filling compaction expects contiguous [tokens, head_dim] K/V pages")
        page_table = block_offsets[layer_pool_ids[layer], :max_requests, 0]
        key = (
            layer_pool_ids[layer],
            str(pool.device),
            tuple(int(v) for v in pool.shape[1:]),
            tuple(int(v) for v in pool.stride()),
            tuple(int(v) for v in page_table.shape),
        )
        grouped.setdefault(key, []).append((slot if per_layer else 0, pool, page_table))
    for entries in grouped.values():
        pools = [entry[1] for entry in entries]
        plan.groups.append(
            (
                pools,
                torch.tensor([pool.data_ptr() for pool in pools], dtype=torch.int64, device=device),
                tuple(int(pools[0].stride(i)) for i in (0, 1, 2, 3)),
                entries[0][2],
                torch.tensor([entry[0] for entry in entries], dtype=torch.int32, device=device),
            )
        )
    return plan


def holefill_oracle(
    pool: torch.Tensor,
    page_table: torch.Tensor,
    kept: torch.Tensor,
    *,
    head: int,
    pinned: int,
    valid_len: int,
    tail: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torch reference of the pairs one (request, head) program emits: ``(sources, targets)``."""
    kept = kept.to(torch.int64).cpu()
    keep = int(kept.numel())
    low_end = pinned + keep
    high = kept[kept >= low_end]
    low_kept = set(kept[kept < low_end].tolist())
    holes = torch.tensor([p for p in range(pinned, low_end) if p not in low_kept], dtype=torch.int64)
    assert holes.numel() == high.numel()
    tail_src = torch.arange(valid_len, valid_len + tail, dtype=torch.int64)
    tail_dst = torch.arange(low_end, low_end + tail, dtype=torch.int64)
    return torch.cat((high, tail_src)), torch.cat((holes, tail_dst))
