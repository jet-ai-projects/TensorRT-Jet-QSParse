# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the generic Triton TriAttention path (gate 6.3 on device, gate 6.4 ii).

* the Triton scorer reproduces the float64 stored-key reference scores (<= 1e-4 rel);
* scorer + reduce + top-k + tie settling return the reference keep sets in the three
  eviction modes at the three target geometries (Nemotron NoPE D128/G16, Qwen3.6
  partial-rotary D256/G8, Qwen3 full-rotary D128/G4) plus G2;
* the Triton mover is byte-identical to the native op (D128) and to a torch oracle (D256);
* one full manager round (real ``_execute_round_chunk``) leaves the pools byte-equal to
  the reference-selected tokens, with the pinned prefix and the protected tail intact,
  under the default, ``budget_includes_prompt`` and ``evict_prompt`` accountings.
"""

from types import SimpleNamespace

import pytest
import torch
from conftest import encode_block_offsets as _encode_block_offsets
from conftest import make_ramp_pools as _make_ramp_pools

from tensorrt_llm._torch.kv_cache_compression import compaction_triton
from tensorrt_llm._torch.kv_cache_compression.compaction import build_compaction_params
from tensorrt_llm._torch.kv_cache_compression.triattention import tri_bands, tri_reference
from tensorrt_llm._torch.kv_cache_compression.triattention.triattention import (
    TriAttentionCompressionManager,
    _EvictionRequest,
    _MeanPhaseTable,
    geometric_offsets,
)
from tensorrt_llm._torch.kv_cache_compression.triattention.triattention_triton_score import (
    TritonScorePipeline,
    pack_move_sources,
    reduce_scores,
    select_and_settle,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
requires_sm100 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the native compaction op requires SM100",
)

GEOMETRIES = {
    # name: (head_dim, num_q_heads, num_kv_heads, tokens_per_block, band kwargs)
    "nemotron_nope_d128_g16": (128, 32, 2, 32, dict(model_type="nemotron_h", rope_theta=10000)),
    "qwen36_partial_d256_g8": (
        256,
        16,
        2,
        32,
        dict(
            model_type="qwen3_5_moe_text",
            rope_parameters=dict(partial_rotary_factor=0.25, rope_theta=1e7, rope_type="default"),
        ),
    ),
    "qwen3_full_d128_g4": (128, 8, 2, 32, dict(model_type="qwen3", rope_theta=1e6)),
    "qwen3_1p7b_full_d128_g2": (128, 4, 2, 64, dict(model_type="qwen3", rope_theta=1e6)),
    # Qwen3.8-27B: 24 q / 4 kv heads (group 6), D256, partial rotary 64 -- the study's served geometry
    "qwen38_partial_d256_g6": (
        256,
        24,
        4,
        32,
        dict(
            model_type="qwen3_5_moe_text",
            rope_parameters=dict(partial_rotary_factor=0.25, rope_theta=1e7, rope_type="default"),
        ),
    ),
}


def _band(name):
    head_dim, _, _, _, cfg = GEOMETRIES[name]
    return tri_bands.band_table_from_config(dict(head_dim=head_dim, **cfg))


def _paged_pools(keys_by_layer, page_tables, tokens_per_block, num_pages, device):
    """Scatter per-request stored keys [Hkv, N, D] into HND pools through page tables."""
    num_layers = len(keys_by_layer[0])
    num_kv_heads, _, head_dim = keys_by_layer[0][0].shape
    pools = []
    for layer in range(num_layers):
        pool = torch.zeros(
            num_pages,
            2,
            num_kv_heads,
            tokens_per_block,
            head_dim,
            dtype=torch.bfloat16,
            device=device,
        )
        for request, keys in enumerate(keys_by_layer):
            k = keys[layer].to(device=device, dtype=torch.bfloat16)
            length = int(k.shape[1])
            for block in range((length + tokens_per_block - 1) // tokens_per_block):
                page = int(page_tables[request, block])
                start = block * tokens_per_block
                stop = min(start + tokens_per_block, length)
                pool[page, 0, :, : stop - start] = k[:, start:stop]
                # V: a distinct ramp so moves are checked on both planes.
                pool[page, 1, :, : stop - start] = k[:, start:stop] * 0.5 + 1.0
        pools.append(pool)
    return pools


def _logical_keys(pool, page_table, length, plane=0):
    """[Hkv, length, D] gathered through a page table."""
    tokens_per_block = int(pool.shape[3])
    blocks = (length + tokens_per_block - 1) // tokens_per_block
    pages = page_table[:blocks].to(device=pool.device, dtype=torch.long)
    gathered = pool.index_select(0, pages)[:, plane].permute(1, 0, 2, 3)
    return gathered.reshape(int(pool.shape[2]), -1, int(pool.shape[4]))[:, :length]


@requires_cuda
@pytest.mark.parametrize("geometry", list(GEOMETRIES))
@pytest.mark.parametrize("mode", ["per_head", "union", "per_layer_perhead"])
def test_triton_scorer_and_selection_match_reference(geometry, mode):
    torch.manual_seed(0)
    device = torch.device("cuda", torch.cuda.current_device())
    head_dim, num_q_heads, num_kv_heads, tokens_per_block, _ = GEOMETRIES[geometry]
    band = _band(geometry)
    num_layers = 2
    lengths = [300, 517]
    pinned = [40, 0]
    keep = 100
    width = 768
    e_q, e_q_norm = tri_reference.synthetic_calibration(num_layers, num_q_heads, band, seed=1)
    keys_by_request = [
        tri_reference.synthetic_cache(
            num_layers, num_kv_heads, length, band, seed=10 + r, dtype=torch.bfloat16
        )
        for r, length in enumerate(lengths)
    ]
    blocks = [(length + tokens_per_block - 1) // tokens_per_block for length in lengths]
    staged = ((max(blocks) + 3) // 4) * 4
    num_pages = sum(blocks) + 2
    perm = torch.randperm(num_pages)
    page_tables = torch.zeros(2, staged, dtype=torch.int32)
    cursor = 0
    for request in range(2):
        page_tables[request, : blocks[request]] = perm[cursor : cursor + blocks[request]].to(
            torch.int32
        )
        cursor += blocks[request]
    pools = _paged_pools(keys_by_request, page_tables, tokens_per_block, num_pages, device)
    block_offsets = _encode_block_offsets(page_tables.unsqueeze(0)).to(device)  # [1, 2, 2, staged]

    layout = dict(
        layer_pools=pools,
        dense_layers=[0, 1],
        swa_layers=[],
        swa_window=None,
        layer_pool_ids=[0, 0],
    )
    request_capacity = 2
    source_lengths = torch.tensor(lengths, dtype=torch.int32, device=device)
    pinned_lengths = torch.tensor(pinned, dtype=torch.int32, device=device)
    offsets = torch.tensor(geometric_offsets(65536), dtype=torch.float64)
    wc, ws = tri_reference.mean_phase(band.omega, torch.tensor(lengths), offsets)
    mean_cos = wc.to(device=device, dtype=torch.float32).contiguous()
    mean_sin = ws.to(device=device, dtype=torch.float32).contiguous()
    q_real = e_q.real.float().contiguous().to(device)
    q_imag = e_q.imag.float().contiguous().to(device)
    mlr = (e_q_norm - e_q.abs()).float().contiguous().to(device)
    pipeline = TritonScorePipeline(
        layout,
        block_offsets=block_offsets,
        source_lengths=source_lengths,
        pinned_lengths=pinned_lengths,
        mean_cos=mean_cos,
        mean_sin=mean_sin,
        q_real=q_real,
        q_imag=q_imag,
        mlr_coef=mlr,
        freq_scale_sq=band.freq_scale_sq.to(device),
        band_dims=band.band_dims,
        selection_width=width,
        round_capacity=request_capacity,
    )
    pipeline.launch(request_capacity, batched=False)
    torch.cuda.synchronize(device)
    per_layer_scratch = pipeline.score_scratch.clone()
    pipeline.launch(request_capacity)  # the default: one launch over every scored layer
    torch.cuda.synchronize(device)
    # One launch over all layers and one launch per layer run the same kernel body: bit-identical scores.
    assert torch.equal(per_layer_scratch, pipeline.score_scratch), (geometry, "batched scorer launch differs")

    # (i) raw scores vs the float64 reference on the stored (bf16) keys.
    group = num_q_heads // num_kv_heads
    scratch = pipeline.score_scratch.view(
        num_kv_heads * group, request_capacity * num_layers, width
    )
    references = []
    for request in range(request_capacity):
        stored = [
            _logical_keys(pools[layer], page_tables[request], lengths[request])
            for layer in range(num_layers)
        ]
        evictable = [k[:, pinned[request] :].float().cpu() for k in stored]
        ref = tri_reference.tri_scores_stored(
            evictable, lengths[request], e_q, e_q_norm, band
        )  # [L, H, N]
        references.append(ref)
        for layer in range(num_layers):
            got = scratch[:, request * num_layers + layer, : ref.shape[-1]].cpu().double()
            scale = ref[layer].abs().amax().clamp_min(1e-6)
            assert (got - ref[layer]).abs().amax() <= 1e-4 * scale, (geometry, request, layer)

    # (ii) selection through reduce + topk + settle vs the reference keep sets.
    selection_rows = (
        1
        if mode == "union"
        else (num_layers * num_kv_heads if mode == "per_layer_perhead" else num_kv_heads)
    )
    rows = request_capacity * selection_rows
    row_mean = torch.empty(request_capacity, num_layers, num_q_heads, 1, device=device)
    row_inv_std = torch.empty_like(row_mean)
    selection_scores = torch.empty(rows, width, device=device)
    row_lengths = torch.empty(rows, dtype=torch.int32, device=device)
    window_lengths = source_lengths - pinned_lengths
    reduce_scores(
        pipeline.score_scratch,
        window_lengths,
        row_mean,
        row_inv_std,
        selection_scores,
        row_lengths,
        request_count=request_capacity,
        num_layers=num_layers,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        width=width,
        mode=mode,
        normalize=True,
    )
    kept = torch.zeros(rows, keep, dtype=torch.int32, device=device)
    thresholds = torch.empty(rows, device=device)
    keep_counts = torch.full((request_capacity,), keep, dtype=torch.int32, device=device)
    select_and_settle(
        selection_scores,
        row_lengths,
        pinned_lengths,
        keep_counts,
        kept,
        thresholds,
        request_count=request_capacity,
        selection_rows_per_request=selection_rows,
        keep_capacity=keep,
    )
    torch.cuda.synchronize(device)
    for request in range(request_capacity):
        ref_sel = tri_reference.select_keep(
            references[request],
            mode=mode,
            num_kv_heads=num_kv_heads,
            pinned_length=pinned[request],
            keep_count=keep,
            normalize=True,
        )
        ours = kept[request * selection_rows : (request + 1) * selection_rows].cpu().to(torch.int64)
        ref_keep = ref_sel.keep.reshape(selection_rows, -1)[:, pinned[request] :]  # evictable part
        report = tri_reference.compare_keep_sets(
            ours, ref_keep, ref_sel.aggregated, pinned_length=pinned[request], rel_tol=1e-4
        )
        assert report["mismatch_rows"] == 0, (geometry, mode, request, report)
        # settled ordinals are ascending
        assert bool((ours[:, 1:] > ours[:, :-1]).all())


@requires_cuda
@pytest.mark.parametrize(
    "geometry",
    ["qwen38_partial_d256_g6", "qwen36_partial_d256_g8", "qwen3_full_d128_g4", "nemotron_nope_d128_g16"],
)
@pytest.mark.parametrize("mode", ["per_head", "union", "per_layer_perhead"])
def test_stream_scorer_matches_gather_scorer_and_reference(geometry, mode):
    """The row-streaming scorer (the default) vs the per-band gather scorer on the same keys: scores
    within fp32 tolerance, keep sets identical except at threshold ties, and both match the float64
    reference; the reference test above already runs the default kernel at every geometry."""
    torch.manual_seed(5)
    device = torch.device("cuda", torch.cuda.current_device())
    head_dim, num_q_heads, num_kv_heads, tokens_per_block, _ = GEOMETRIES[geometry]
    band = _band(geometry)
    num_layers = 3
    lengths = [1200, 2050]
    pinned = [100, 0]
    keep = 700
    width = 2304
    e_q, e_q_norm = tri_reference.synthetic_calibration(num_layers, num_q_heads, band, seed=6)
    keys_by_request = [
        tri_reference.synthetic_cache(
            num_layers, num_kv_heads, length, band, seed=30 + r, dtype=torch.bfloat16
        )
        for r, length in enumerate(lengths)
    ]
    blocks = [(length + tokens_per_block - 1) // tokens_per_block for length in lengths]
    staged = ((max(blocks) + 3) // 4) * 4
    num_pages = sum(blocks) + 2
    perm = torch.randperm(num_pages)
    page_tables = torch.zeros(2, staged, dtype=torch.int32)
    cursor = 0
    for request in range(2):
        page_tables[request, : blocks[request]] = perm[cursor : cursor + blocks[request]].to(torch.int32)
        cursor += blocks[request]
    pools = _paged_pools(keys_by_request, page_tables, tokens_per_block, num_pages, device)
    block_offsets = _encode_block_offsets(page_tables.unsqueeze(0)).to(device)
    layout = dict(layer_pools=pools, dense_layers=[0, 1, 2], swa_layers=[], swa_window=None, layer_pool_ids=[0, 0, 0])
    source_lengths = torch.tensor(lengths, dtype=torch.int32, device=device)
    pinned_lengths = torch.tensor(pinned, dtype=torch.int32, device=device)
    offsets = torch.tensor(geometric_offsets(65536), dtype=torch.float64)
    wc, ws = tri_reference.mean_phase(band.omega, torch.tensor(lengths), offsets)
    common = dict(
        block_offsets=block_offsets, source_lengths=source_lengths, pinned_lengths=pinned_lengths,
        mean_cos=wc.to(device=device, dtype=torch.float32).contiguous(),
        mean_sin=ws.to(device=device, dtype=torch.float32).contiguous(),
        q_real=e_q.real.float().contiguous().to(device), q_imag=e_q.imag.float().contiguous().to(device),
        mlr_coef=(e_q_norm - e_q.abs()).float().contiguous().to(device),
        freq_scale_sq=band.freq_scale_sq.to(device), band_dims=band.band_dims, selection_width=width,
        round_capacity=2,
    )
    pipelines = {k: TritonScorePipeline(layout, kernel=k, **common) for k in ("gather", "stream")}
    assert pipelines["stream"].scorer_kernel == "stream" and pipelines["gather"].scorer_kernel == "gather"
    assert TritonScorePipeline(layout, **common).scorer_kernel == "stream"  # the default at this geometry
    group = num_q_heads // num_kv_heads
    selection_rows = 1 if mode == "union" else (num_layers * num_kv_heads if mode == "per_layer_perhead" else num_kv_heads)
    rows = 2 * selection_rows
    results = {}
    for name, pipeline in pipelines.items():
        pipeline.launch(2)
        torch.cuda.synchronize(device)
        row_mean = torch.empty(2, num_layers, num_q_heads, 1, device=device)
        row_inv_std = torch.empty_like(row_mean)
        selection_scores = torch.empty(rows, width, device=device)
        row_lengths = torch.empty(rows, dtype=torch.int32, device=device)
        reduce_scores(
            pipeline.score_scratch, source_lengths - pinned_lengths, row_mean, row_inv_std, selection_scores,
            row_lengths, request_count=2, num_layers=num_layers, num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads, width=width, mode=mode, normalize=True,
        )
        kept = torch.zeros(rows, keep, dtype=torch.int32, device=device)
        thresholds = torch.empty(rows, device=device)
        select_and_settle(
            selection_scores, row_lengths, pinned_lengths, torch.full((2,), keep, dtype=torch.int32, device=device),
            kept, thresholds, request_count=2, selection_rows_per_request=selection_rows, keep_capacity=keep,
        )
        torch.cuda.synchronize(device)
        scratch = pipeline.score_scratch.view(num_kv_heads * group, 2 * num_layers, width).clone()
        results[name] = (scratch, selection_scores.clone(), kept.clone())
    # (i) raw scores: fp32 tolerance (same products, a different FMA order)
    for request in range(2):
        for layer in range(num_layers):
            n = lengths[request] - pinned[request]
            a = results["gather"][0][:, request * num_layers + layer, :n].double()
            b = results["stream"][0][:, request * num_layers + layer, :n].double()
            scale = a.abs().amax().clamp_min(1e-6)
            assert (a - b).abs().amax() <= 1e-5 * scale, (geometry, request, layer, float((a - b).abs().amax() / scale))
    # (ii) keep sets: identical except at threshold ties (judged on the gather scorer's aggregated scores)
    for request in range(2):
        n = lengths[request] - pinned[request]
        sl = slice(request * selection_rows, (request + 1) * selection_rows)
        report = tri_reference.compare_keep_sets(
            results["stream"][2][sl].cpu().to(torch.int64), results["gather"][2][sl].cpu().to(torch.int64),
            results["gather"][1][sl, :n], pinned_length=pinned[request], rel_tol=1e-6,
        )
        assert report["mismatch_rows"] == 0, (geometry, mode, request, report)
        # (iii) both vs the float64 reference
        stored = [_logical_keys(pools[layer], page_tables[request], lengths[request]) for layer in range(num_layers)]
        ref_sel, _ = tri_reference.reference_round(
            [k.float().cpu() for k in stored], logical_length=lengths[request], pinned_length=pinned[request],
            keep_count=keep, e_q=e_q, e_q_norm=e_q_norm, band=band, mode=mode,
        )
        ref_keep = ref_sel.keep.reshape(selection_rows, -1)[:, pinned[request] :]
        for name in ("gather", "stream"):
            report = tri_reference.compare_keep_sets(
                results[name][2][sl].cpu().to(torch.int64), ref_keep, ref_sel.aggregated,
                pinned_length=pinned[request], rel_tol=1e-4,
            )
            assert report["mismatch_rows"] == 0, (geometry, mode, request, name, report)


@requires_cuda
@pytest.mark.parametrize("head_dim,tokens_per_block", [(128, 32), (256, 32), (64, 128), (256, 128)])
@pytest.mark.parametrize("per_layer", [False, True])
def test_triton_mover_matches_native_or_oracle(head_dim, tokens_per_block, per_layer):
    device = torch.device("cuda", torch.cuda.current_device())
    num_layers, num_kv_heads, request_count = 2, 2, 2
    pages_per_request = 3
    seq_len = pages_per_request * tokens_per_block - 5
    page_tables = torch.tensor([[2, 0, 1], [5, 3, 4]], dtype=torch.int32, device=device)
    initial = _make_ramp_pools(
        num_layers,
        num_kv_heads=num_kv_heads,
        tokens_per_block=tokens_per_block,
        head_dim=head_dim,
        device=device,
    )
    prompt = [7, 13]
    keep_count = 20
    tails = [2, 1]
    torch.manual_seed(1)
    rows = num_layers * num_kv_heads if per_layer else num_kv_heads
    kept = torch.empty(request_count, rows, keep_count, dtype=torch.int32, device=device)
    for r in range(request_count):
        for row in range(rows):
            choice = torch.randperm(seq_len - prompt[r])[:keep_count].sort().values + prompt[r]
            kept[r, row] = choice.to(torch.int32).to(device)
    valid = torch.tensor([seq_len, seq_len], dtype=torch.int32, device=device)
    bases = torch.tensor(prompt, dtype=torch.int32, device=device)
    offsets = torch.tensor(
        [0, keep_count + tails[0], keep_count + tails[0] + keep_count + tails[1]],
        dtype=torch.int32,
        device=device,
    )
    keep_counts = torch.full((request_count,), keep_count, dtype=torch.int32, device=device)
    layout = dict(
        layer_pools=None, dense_layers=[0, 1], swa_layers=[], swa_window=None, layer_pool_ids=[0, 0]
    )

    def run(compactor):
        pools = [p.clone() for p in initial]
        params = build_compaction_params(
            dict(layout, layer_pools=pools),
            block_offsets=_encode_block_offsets(page_tables.unsqueeze(0)),
            kept_ordinals=kept.reshape(-1, keep_count),
            source_lengths=valid,
            dense_destination_bases=bases,
            dense_move_offsets=offsets,
            protected_tail_capacity=max(tails),
        )
        pack_move_sources(
            params.pack_args[0],
            params.pack_args[1],
            keep_counts,
            params.pack_args[2],
            params.pack_args[3],
            request_count=request_count,
            decision_rows=params.decision_rows,
            keep_capacity=keep_count,
            move_capacity=int(params.pack_constexprs["MOVE_CAPACITY"]),
            num_kv_heads=num_kv_heads,
        )
        used = compaction_triton.compact_dispatch(
            params.compact_args, request_count=request_count, compactor=compactor
        )
        torch.cuda.synchronize(device)
        return pools, used

    triton_pools, used = run("triton")
    assert used == ["triton"] * len(used)
    # Expected: kept rows then tail rows land at prompt.., everything before prompt untouched.
    for layer in range(num_layers):
        for r in range(request_count):
            before = initial[layer]
            after = triton_pools[layer]
            for head in range(num_kv_heads):
                sel = kept[r, layer * num_kv_heads + head] if per_layer else kept[r, head]
                tail = torch.arange(seq_len, seq_len + tails[r], device=device)
                source = torch.cat((sel.to(torch.int64), tail))
                for plane in (0, 1):
                    logical_before = _logical_keys(
                        before, page_tables[r], pages_per_request * tokens_per_block, plane
                    )[head]
                    logical_after = _logical_keys(
                        after, page_tables[r], pages_per_request * tokens_per_block, plane
                    )[head]
                    assert torch.equal(logical_after[: prompt[r]], logical_before[: prompt[r]])
                    dest = torch.arange(prompt[r], prompt[r] + source.numel(), device=device)
                    assert torch.equal(
                        logical_after.index_select(0, dest), logical_before.index_select(0, source)
                    ), (layer, r, head, plane)
    if (
        compaction_triton.native_compaction_supported(initial[0])
        and torch.cuda.get_device_capability()[0] == 10
    ):
        native_pools, used = run("native")
        assert used == ["native"] * len(used)
        for a, b in zip(native_pools, triton_pools):
            assert torch.equal(a, b)


class _FakeIndexMapper:
    def __init__(self, table):
        self.table = table  # [pools, slots, 2, blocks] host int32 page ids (K = V = page id)

    def gather_k_block_offsets(self, host_table, out, request_ids, width):
        for i, request_id in enumerate(request_ids):
            out[:, i, :, :width] = self.table[:, request_id, :, :width]


def _bare_triton_manager(
    *,
    pools,
    page_tables_host,
    band,
    e_q,
    e_q_norm,
    mode,
    budget,
    beta,
    tokens_per_block,
    evict_prompt=False,
    budget_includes_prompt=False,
    max_seq_len=2048,
    request_capacity=2,
    tail_capacity=1,
    compactor="auto",
):
    device = pools[0].device
    num_layers = len(pools)
    num_kv_heads = int(pools[0].shape[2])
    num_q_heads = int(e_q.shape[1])
    m = TriAttentionCompressionManager.__new__(TriAttentionCompressionManager)
    staged = int(page_tables_host.shape[-1])
    host_table = torch.zeros(1, request_capacity, 2, staged, dtype=torch.int32)
    host_table[0, :, 0] = page_tables_host
    host_table[0, :, 1] = page_tables_host
    m.kv_cache_manager = SimpleNamespace(
        num_pools=1,
        tokens_per_block=tokens_per_block,
        max_blocks_per_seq=staged,
        host_kv_cache_block_offsets=host_table,
        index_mapper=_FakeIndexMapper(host_table),
        index_scales=torch.full((1,), 2, dtype=torch.int32, pin_memory=True),
        kv_offset=torch.ones(1, dtype=torch.int32, pin_memory=True),
        mapping=SimpleNamespace(tp_size=1, tp_rank=0, enable_attention_dp=False),
        _stream=torch.cuda.current_stream(device),
        max_seq_len=max_seq_len,
        kv_cache_map={},
    )
    m.draft_kv_cache_manager = None
    m.pretrained_config = None
    m.budget, m.beta, m.eviction_mode = budget, beta, mode
    m.normalize_scores = True
    m.evict_prompt, m.budget_includes_prompt = evict_prompt, budget_includes_prompt
    m._hf_cadence = evict_prompt or budget_includes_prompt
    m.scorer_choice = "triton"
    m._use_triton = True
    m._compactor_choice = compactor
    m._compactors_used = None
    m._offsets = geometric_offsets(65536)
    m._band = band
    m._request_capacity = request_capacity
    m._round_capacity = request_capacity
    m._max_seq_len = max_seq_len
    m._num_extra_kv_tokens = 0
    m._overlap_tail_length = 1
    m._protected_tail_capacity = tail_capacity
    m._draft_protected_tail_capacity = 0
    width = max_seq_len + 1 if evict_prompt else budget + beta + 1
    m._selection_width_capacity = ((width + 255) // 256) * 256
    m._freq_scale_sq = band.freq_scale_sq.to(device)
    m._omega = band.omega
    m._score_q_real = e_q.real.float().contiguous().to(device)
    m._score_q_imag = e_q.imag.float().contiguous().to(device)
    m._score_mlr_coef = (e_q_norm - e_q.abs()).float().contiguous().to(device)
    m._target_layout = dict(
        layer_pools=pools,
        dense_layers=list(range(num_layers)),
        swa_layers=[],
        swa_window=None,
        layer_pool_ids=[0] * num_layers,
    )
    m._draft_layout = None
    m._num_layers, m._num_q_heads, m._num_kv_heads = num_layers, num_q_heads, num_kv_heads
    m._union_tp_mapping = None
    m._swa_window, m._swa_layers = None, []
    m._phase = _MeanPhaseTable(band.omega, device, offsets=m._offsets)
    m._phase.reserve(max_seq_len + 1)
    m.stats = dict(
        rounds=0,
        round_chunks=0,
        evicted_tokens=0,
        requests_compacted=0,
        requests_exempt=0,
        requests_finished=0,
    )
    m._request_rounds, m._exempt_requests = {}, set()
    m._prepared_generation_batch = None
    m._allocate_metadata_buffers(device, num_freqs=band.num_bands)
    m._allocate_selection_buffers(device, tp_size=1)
    m._staging_reuse_event = torch.cuda.Event()
    m._staging_reuse_event.record(torch.cuda.current_stream(device))
    m._compaction_done_event = torch.cuda.Event()
    m._compaction_done_event.record(torch.cuda.current_stream(device))
    m._build_triton_runtime()
    return m


def _rows_match_as_set(zone, expected):
    """Every zone row is exactly one expected row and every expected row appears once."""
    eq = (zone[:, None, :] == expected[None, :, :]).all(-1)
    return bool(eq.any(1).all()) and torch.equal(
        eq.sum(0), torch.ones(int(expected.shape[0]), dtype=torch.long, device=zone.device)
    )


@requires_cuda
@pytest.mark.parametrize("geometry", ["nemotron_nope_d128_g16", "qwen36_partial_d256_g8"])
@pytest.mark.parametrize("mode", ["per_head", "union", "per_layer_perhead"])
@pytest.mark.parametrize("accounting", ["default", "budget_includes_prompt", "evict_prompt"])
@pytest.mark.parametrize("compactor", ["triton", "holefill"])
def test_manager_round_compacts_reference_keep_set(geometry, mode, accounting, compactor):
    """The shift mover ("triton") leaves the kept rows in ascending order; the hole-filling mover
    ("holefill", the Triton path's default) leaves the same keep SET in a different order."""
    torch.manual_seed(2)
    device = torch.device("cuda", torch.cuda.current_device())
    head_dim, num_q_heads, num_kv_heads, tokens_per_block, _ = GEOMETRIES[geometry]
    band = _band(geometry)
    num_layers, budget, beta = 2, 64, 16
    prompts = [40, 24]
    evict_prompt = accounting == "evict_prompt"
    hf = accounting == "budget_includes_prompt"
    # Cache state at a due round: window == keep + beta (+ a few deferred tokens for request 1).
    if evict_prompt:
        keeps = [budget, budget]
        lengths = [budget + beta, budget + beta + 3]
        pinned = [0, 0]
    elif hf:
        keeps = [budget - prompts[0], budget - prompts[1]]
        lengths = [prompts[0] + keeps[0] + beta, prompts[1] + keeps[1] + beta + 2]
        pinned = list(prompts)
    else:
        keeps = [budget, budget]
        lengths = [prompts[0] + budget + beta, prompts[1] + budget + beta + 5]
        pinned = list(prompts)
    tails = [1, 0]
    e_q, e_q_norm = tri_reference.synthetic_calibration(num_layers, num_q_heads, band, seed=3)
    keys_by_request = [
        tri_reference.synthetic_cache(
            num_layers, num_kv_heads, lengths[r] + tails[r], band, seed=20 + r, dtype=torch.bfloat16
        )
        for r in range(2)
    ]
    blocks = [(lengths[r] + tails[r] + tokens_per_block - 1) // tokens_per_block for r in range(2)]
    staged = ((max(blocks) + 3) // 4) * 4
    num_pages = sum(blocks) + 1
    perm = torch.randperm(num_pages)
    page_tables = torch.zeros(2, staged, dtype=torch.int32)
    cursor = 0
    for r in range(2):
        page_tables[r, : blocks[r]] = perm[cursor : cursor + blocks[r]].to(torch.int32)
        cursor += blocks[r]
    pools = _paged_pools(keys_by_request, page_tables, tokens_per_block, num_pages, device)
    before = [p.clone() for p in pools]
    manager = _bare_triton_manager(
        pools=pools,
        page_tables_host=page_tables,
        band=band,
        e_q=e_q,
        e_q_norm=e_q_norm,
        mode=mode,
        budget=budget,
        beta=beta,
        tokens_per_block=tokens_per_block,
        evict_prompt=evict_prompt,
        budget_includes_prompt=hf,
        max_seq_len=512,
        compactor=compactor,
    )
    assert manager._holefill == (compactor == "holefill")
    items = []
    for r in range(2):
        request = SimpleNamespace(
            py_request_id=r, py_prompt_len=prompts[r], py_num_compressed_tokens=0
        )
        items.append(
            _EvictionRequest(
                request=request,
                target_cache=None,
                draft_cache=None,
                source_length=lengths[r],
                target_tail_length=tails[r],
                pinned_length=pinned[r],
                keep_count=keeps[r],
            )
        )
    manager._execute_round_chunk(items)
    torch.cuda.synchronize(device)

    for r in range(2):
        stored = [
            _logical_keys(before[layer], page_tables[r], lengths[r]) for layer in range(num_layers)
        ]
        selection, _ = tri_reference.reference_round(
            [k.float().cpu() for k in stored],
            logical_length=lengths[r],
            pinned_length=pinned[r],
            keep_count=keeps[r],
            e_q=e_q,
            e_q_norm=e_q_norm,
            band=band,
            mode=mode,
        )
        for layer in range(num_layers):
            for head in range(num_kv_heads):
                if mode == "union":
                    ref = selection.keep
                elif mode == "per_head":
                    ref = selection.keep[head]
                else:
                    ref = selection.keep[layer, head]
                ref = ref.to(device)
                tail = torch.arange(lengths[r], lengths[r] + tails[r], device=device)
                source = torch.cat((ref, tail))
                for plane in (0, 1):
                    logical_before = _logical_keys(
                        before[layer], page_tables[r], lengths[r] + tails[r], plane
                    )[head]
                    logical_after = _logical_keys(
                        pools[layer], page_tables[r], lengths[r] + tails[r], plane
                    )[head]
                    expected = logical_before.index_select(0, source)
                    got = logical_after[: source.numel()]
                    if compactor == "holefill":
                        p, k = pinned[r], ref.numel()
                        assert torch.equal(got[:p], expected[:p]), (geometry, mode, accounting, r, layer, head, plane)
                        assert _rows_match_as_set(got[p:k], expected[p:k]), (geometry, mode, accounting, r, layer, head, plane)
                        assert torch.equal(got[k:], expected[k:]), (geometry, mode, accounting, r, layer, head, plane)
                        continue
                    if not torch.equal(got, expected):
                        # Allow threshold ties only: the differing rows must carry tied aggregated scores.
                        diff = [
                            i for i in range(source.numel()) if not torch.equal(got[i], expected[i])
                        ]
                        assert False, (geometry, mode, accounting, r, layer, head, plane, diff[:8])
    assert manager.stats["round_chunks"] == 0  # _execute_round_chunk is below the stats counters
