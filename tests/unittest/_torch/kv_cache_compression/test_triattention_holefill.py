# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the hole-filling mover of the Triton TriAttention path (``compaction_holefill.py``).

* the packed (source, target) pairs equal a torch oracle: high kept rows -> low-zone holes, both ascending,
  then the protected tail, then no-op padding to the request's capacity;
* after the move, per (request, layer, head, plane): the pinned prefix is untouched, the low zone
  ``[pinned, pinned + keep)`` holds exactly the kept rows (as a set: every kept row once, nothing else), the
  kept rows that were already inside it did not move, and the tail lands in order at ``pinned + keep``;
* the keep SET equals the shift mover's on the same selection (the two movers differ only in row order).
"""

import pytest
import torch
from conftest import encode_block_offsets as _encode_block_offsets
from conftest import make_ramp_pools as _make_ramp_pools

from tensorrt_llm._torch.kv_cache_compression import compaction_holefill as HF
from tensorrt_llm._torch.kv_cache_compression import compaction_triton
from tensorrt_llm._torch.kv_cache_compression.compaction import build_compaction_params
from tensorrt_llm._torch.kv_cache_compression.triattention.triattention_triton_score import (
    pack_move_sources,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _logical(pool, page_table, length, plane, head):
    tokens_per_block = int(pool.shape[3])
    blocks = (length + tokens_per_block - 1) // tokens_per_block
    pages = page_table[:blocks].to(device=pool.device, dtype=torch.long)
    gathered = pool.index_select(0, pages)[:, plane].permute(1, 0, 2, 3)
    return gathered.reshape(int(pool.shape[2]), -1, int(pool.shape[4]))[head, :length]


def _row_multiset(rows):
    """Rows as a sorted list of tuples (the ramp pools repeat a row every 251 rows, so no uniqueness is assumed)."""
    return sorted(tuple(row) for row in rows.float().cpu().tolist())


@requires_cuda
@pytest.mark.parametrize("head_dim,tokens_per_block", [(128, 32), (256, 32), (64, 128), (256, 128)])
@pytest.mark.parametrize("decision", ["per_head", "per_layer", "broadcast"])
@pytest.mark.parametrize("seed", [0, 1])
def test_holefill_mover_pairs_and_keep_set(head_dim, tokens_per_block, decision, seed):
    torch.manual_seed(seed)
    device = torch.device("cuda", torch.cuda.current_device())
    num_layers, num_kv_heads, request_count = 2, 2, 3
    pages_per_request = 4
    seq_len = pages_per_request * tokens_per_block - 3
    tails = [2, 1, 0]
    prompts = [7, 13, 0]  # request 2: an evictable prompt (pinned 0)
    keeps = [40, 25, 60]
    num_pages = request_count * pages_per_request
    page_tables = torch.randperm(num_pages).view(request_count, pages_per_request).to(torch.int32).to(device)
    initial = _make_ramp_pools(
        num_layers, num_kv_heads=num_kv_heads, pages=num_pages, tokens_per_block=tokens_per_block,
        head_dim=head_dim, device=device,
    )
    rows = 1 if decision == "broadcast" else (num_layers * num_kv_heads if decision == "per_layer" else num_kv_heads)
    keep_capacity = max(keeps)
    kept = torch.zeros(request_count, rows, keep_capacity, dtype=torch.int32, device=device)
    for r in range(request_count):
        for row in range(rows):
            choice = torch.randperm(seq_len - prompts[r])[: keeps[r]].sort().values + prompts[r]
            kept[r, row, : keeps[r]] = choice.to(torch.int32).to(device)
    valid = torch.tensor([seq_len] * request_count, dtype=torch.int32, device=device)
    bases = torch.tensor(prompts, dtype=torch.int32, device=device)
    keep_counts = torch.tensor(keeps, dtype=torch.int32, device=device)
    evicted = [seq_len - prompts[r] - keeps[r] for r in range(request_count)]
    offsets = [0]
    for r in range(request_count):
        offsets.append(offsets[-1] + evicted[r] + tails[r])
    layout = dict(layer_pools=None, dense_layers=[0, 1], swa_layers=[], swa_window=None, layer_pool_ids=[0, 0])
    block_offsets = _encode_block_offsets(page_tables.unsqueeze(0))
    tail_capacity = max(tails)

    def decision_row(layer, head):
        if decision == "broadcast":
            return 0
        return layer * num_kv_heads + head if decision == "per_layer" else head

    pools = [p.clone() for p in initial]
    plan = HF.build_holefill_plan(
        dict(layout, layer_pools=pools), block_offsets=block_offsets,
        kept_ordinals=kept.reshape(-1, keep_capacity), source_lengths=valid, dense_destination_bases=bases,
        dense_move_offsets=torch.tensor(offsets, dtype=torch.int32, device=device),
        protected_tail_capacity=tail_capacity, selection_width=seq_len,
    )
    assert plan.launches_per_round == 2  # one pack + one move for the two layers of one pool group
    plan.pack(keep_counts, request_count=request_count)
    torch.cuda.synchronize(device)
    # (a) packed pairs vs the oracle
    for r in range(request_count):
        for layer in range(num_layers):
            for head in range(num_kv_heads):
                out_row = layer * num_kv_heads + head if decision == "per_layer" else head
                sources, targets = HF.holefill_oracle(
                    None, None, kept[r, decision_row(layer, head), : keeps[r]], head=head, pinned=prompts[r],
                    valid_len=seq_len, tail=tails[r],
                )
                n = sources.numel()
                assert n == len([t for t in kept[r, decision_row(layer, head), : keeps[r]].tolist()
                                 if t >= prompts[r] + keeps[r]]) + tails[r]
                got_s = plan.move_sources[out_row, offsets[r] : offsets[r] + n].cpu().to(torch.int64)
                got_t = plan.move_targets[out_row, offsets[r] : offsets[r] + n].cpu().to(torch.int64)
                assert torch.equal(got_s, sources), (r, layer, head)
                assert torch.equal(got_t, targets), (r, layer, head)
                pad_s = plan.move_sources[out_row, offsets[r] + n : offsets[r + 1]].cpu()
                pad_t = plan.move_targets[out_row, offsets[r] + n : offsets[r + 1]].cpu()
                assert torch.equal(pad_s, pad_t), "padding must be no-op pairs"
    plan.move(request_count=request_count)
    torch.cuda.synchronize(device)
    # (b) the pools after the move: prefix untouched, every oracle pair landed (after[target] == before[source],
    #     which covers the tail), the kept rows already inside the low zone did not move
    for r in range(request_count):
        for layer in range(num_layers):
            for head in range(num_kv_heads):
                selected = kept[r, decision_row(layer, head), : keeps[r]].to(torch.int64)
                low_end = prompts[r] + keeps[r]
                sources, targets = HF.holefill_oracle(
                    None, None, selected, head=head, pinned=prompts[r], valid_len=seq_len, tail=tails[r]
                )
                sources, targets = sources.to(device), targets.to(device)
                stay = selected[selected < low_end].to(device)
                for plane in (0, 1):
                    before = _logical(initial[layer], page_tables[r], seq_len + tails[r], plane, head)
                    after = _logical(pools[layer], page_tables[r], seq_len + tails[r], plane, head)
                    assert torch.equal(after[: prompts[r]], before[: prompts[r]]), (r, layer, head, plane, "prefix")
                    landed = (after.index_select(0, targets) == before.index_select(0, sources)).all(-1)
                    assert bool(landed.all()), (r, layer, head, plane, "pairs", targets[~landed][:8].tolist())
                    assert torch.equal(after.index_select(0, stay), before.index_select(0, stay)), (
                        r, layer, head, plane, "kept rows inside the low zone moved",
                    )
                    assert torch.equal(after[low_end : low_end + tails[r]], before[seq_len : seq_len + tails[r]])
    # (c) the same keep set as the shift mover
    shift_pools = [p.clone() for p in initial]
    shift_offsets = [0]
    for r in range(request_count):
        shift_offsets.append(shift_offsets[-1] + keeps[r] + tails[r])
    params = build_compaction_params(
        dict(layout, layer_pools=shift_pools), block_offsets=block_offsets,
        kept_ordinals=kept.reshape(-1, keep_capacity), source_lengths=valid, dense_destination_bases=bases,
        dense_move_offsets=torch.tensor(shift_offsets, dtype=torch.int32, device=device),
        protected_tail_capacity=tail_capacity,
    )
    pack_move_sources(
        params.pack_args[0], params.pack_args[1], keep_counts, params.pack_args[2], params.pack_args[3],
        request_count=request_count, decision_rows=params.decision_rows, keep_capacity=keep_capacity,
        move_capacity=int(params.pack_constexprs["MOVE_CAPACITY"]), num_kv_heads=num_kv_heads,
    )
    compaction_triton.compact_dispatch(params.compact_args, request_count=request_count, compactor="triton")
    torch.cuda.synchronize(device)
    for r in range(request_count):
        for layer in range(num_layers):
            for head in range(num_kv_heads):
                span = slice(prompts[r], prompts[r] + keeps[r] + tails[r])
                for plane in (0, 1):
                    a = _logical(pools[layer], page_tables[r], seq_len + tails[r], plane, head)[span]
                    b = _logical(shift_pools[layer], page_tables[r], seq_len + tails[r], plane, head)[span]
                    assert _row_multiset(a) == _row_multiset(b), "hole-fill and shift keep sets differ"


@requires_cuda
def test_holefill_moves_only_evicted_plus_tail_rows():
    """The move count per (request, head) is h + tail with h = evicted rows inside the low zone (<= evicted)."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(3)
    num_kv_heads, tokens_per_block, head_dim = 2, 32, 128
    seq_len, prompt, keep, tail = 4224 + 64, 64, 4096, 1
    pages = (seq_len + tail + tokens_per_block - 1) // tokens_per_block
    pools = _make_ramp_pools(1, num_kv_heads=num_kv_heads, pages=pages, tokens_per_block=tokens_per_block,
                             head_dim=head_dim, device=device)
    page_table = torch.arange(pages, dtype=torch.int32, device=device).unsqueeze(0)
    kept = torch.stack([
        (torch.randperm(seq_len - prompt)[:keep].sort().values + prompt).to(torch.int32) for _ in range(num_kv_heads)
    ]).to(device)
    layout = dict(layer_pools=pools, dense_layers=[0], swa_layers=[], swa_window=None, layer_pool_ids=[0])
    evicted = seq_len - prompt - keep
    plan = HF.build_holefill_plan(
        layout, block_offsets=_encode_block_offsets(page_table.unsqueeze(0)), kept_ordinals=kept,
        source_lengths=torch.tensor([seq_len], dtype=torch.int32, device=device),
        dense_destination_bases=torch.tensor([prompt], dtype=torch.int32, device=device),
        dense_move_offsets=torch.tensor([0, evicted + tail], dtype=torch.int32, device=device),
        protected_tail_capacity=tail, selection_width=4352,
    )
    plan.pack(torch.tensor([keep], dtype=torch.int32, device=device), request_count=1)
    torch.cuda.synchronize(device)
    for head in range(num_kv_heads):
        moves = int((plan.move_sources[head, : evicted + tail] != plan.move_targets[head, : evicted + tail]).sum())
        high = int((kept[head] >= prompt + keep).sum())
        assert moves == high + tail
        assert high <= evicted
