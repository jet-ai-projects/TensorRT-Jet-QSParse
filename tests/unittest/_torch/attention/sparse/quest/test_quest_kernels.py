# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Quest Triton scorer must agree with the plain-PyTorch definition.

``selector.py`` is the reference for what Quest *is* (and is itself pinned against upstream in
``test_quest_fidelity.py``). These tests close the loop from that definition to the paged,
fused kernel the engine actually runs: same scores, same hierarchical pooling, same masking.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.quest.kernels import (
    build_quest_meta,
    quest_block_scores,
    quest_block_scores_torch,
)
from tensorrt_llm._torch.attention.backends.sparse.quest.selector import (
    group_reduce_scores,
    page_bound_scores,
    page_minmax,
    pool_logical_to_physical,
)


def _make_case(num_reqs, kv_heads, group, head_dim, block_size, max_blocks, dtype, device):
    torch.manual_seed(7)
    num_blocks = num_reqs * max_blocks
    k_paged = torch.randn(num_blocks, kv_heads, block_size, head_dim, dtype=dtype, device=device)
    # a non-identity block table, so an indexing bug cannot pass by coincidence
    block_table = (
        torch.arange(num_blocks, device=device, dtype=torch.int32)
        .view(num_reqs, max_blocks)
        .flip(1)
        .contiguous()
    )
    kv_lens = torch.tensor(
        [block_size * max_blocks, block_size * (max_blocks - 1) + 5][:num_reqs]
        * ((num_reqs + 1) // 2),
        device=device,
        dtype=torch.int32,
    )[:num_reqs]
    q = torch.randn(num_reqs, kv_heads * group, head_dim, dtype=dtype, device=device)
    return k_paged, block_table, kv_lens, q


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("group", [1, 8, 16])
@pytest.mark.parametrize("logical_page", [16, 128])
@pytest.mark.parametrize("reduction", ["max", "sum"])
def test_triton_scores_match_torch_reference(head_dim, group, logical_page, reduction):
    device, dtype = "cuda", torch.bfloat16
    num_reqs, kv_heads, block_size, max_blocks = 3, 2, 128, 4
    k_paged, block_table, kv_lens, q = _make_case(
        num_reqs, kv_heads, group, head_dim, block_size, max_blocks, dtype, device
    )
    meta = build_quest_meta(k_paged, block_table, kv_lens, logical_page)

    req_ids = torch.arange(num_reqs, device=device, dtype=torch.int32)
    n_valid_blocks = ((kv_lens + block_size - 1) // block_size).to(torch.int32)
    n_valid_logical = ((kv_lens + logical_page - 1) // logical_page).to(torch.int32)

    got = quest_block_scores(
        q, meta, block_table, req_ids, n_valid_blocks, n_valid_logical, kv_heads, reduction
    )
    want = quest_block_scores_torch(
        q, meta, block_table, req_ids, n_valid_blocks, n_valid_logical, kv_heads, reduction
    )
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3, equal_nan=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("logical_page", [16, 128])
def test_paged_scorer_matches_contiguous_selector(logical_page):
    """The paged kernel must reproduce ``selector.py`` on the same logical keys.

    This is the step where a block-table or stride mistake would otherwise hide: the selector
    sees one contiguous ``[B, H_kv, L, D]`` tensor, the kernel sees scattered blocks.
    """
    device, dtype = "cuda", torch.bfloat16
    num_reqs, kv_heads, group, head_dim = 2, 2, 8, 128
    block_size, max_blocks = 128, 4
    k_paged, block_table, kv_lens, q = _make_case(
        num_reqs, kv_heads, group, head_dim, block_size, max_blocks, dtype, device
    )
    meta = build_quest_meta(k_paged, block_table, kv_lens, logical_page)
    req_ids = torch.arange(num_reqs, device=device, dtype=torch.int32)
    n_valid_blocks = ((kv_lens + block_size - 1) // block_size).to(torch.int32)
    n_valid_logical = ((kv_lens + logical_page - 1) // logical_page).to(torch.int32)
    got = quest_block_scores(
        q, meta, block_table, req_ids, n_valid_blocks, n_valid_logical, kv_heads, "max"
    )

    # rebuild the same sequences contiguously, in block-table order
    length = block_size * max_blocks
    k_flat = torch.empty(num_reqs, kv_heads, length, head_dim, dtype=dtype, device=device)
    for r in range(num_reqs):
        for b in range(max_blocks):
            k_flat[r, :, b * block_size : (b + 1) * block_size] = k_paged[int(block_table[r, b])]

    page_min, page_max = page_minmax(k_flat, logical_page, kv_lens.long(), store_dtype=dtype)
    scores = page_bound_scores(q, page_min, page_max)
    scores = group_reduce_scores(scores, kv_heads, "max")
    n_valid_logical_t = ((kv_lens + logical_page - 1) // logical_page).long()
    scores = pool_logical_to_physical(
        scores, block_size // logical_page, valid_logical=n_valid_logical_t
    )

    block_id = torch.arange(max_blocks, device=device).view(1, 1, max_blocks)
    scores = scores.masked_fill(block_id >= n_valid_blocks.view(-1, 1, 1), float("-inf"))
    torch.testing.assert_close(
        got, scores.permute(1, 0, 2).contiguous(), rtol=2e-3, atol=2e-3, equal_nan=True
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_hierarchical_scoring_beats_coarse_scoring_on_recall():
    """Scoring at 16 and fetching at 128 should rank blocks better than scoring at 128.

    This is the reason the two granularities are decoupled at all (LServe arXiv 2502.14866 §3.5;
    MagicPIG RULER 82.1 at page 16 vs 80.2 at page 64). If this ever fails, the hierarchical path
    is not earning its metadata and the simpler P128 variant should be preferred.
    """
    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(11)
    num_reqs, kv_heads, group, head_dim = 4, 2, 8, 128
    block_size, max_blocks, topk = 128, 16, 4
    k_paged, block_table, kv_lens, q = _make_case(
        num_reqs, kv_heads, group, head_dim, block_size, max_blocks, dtype, device
    )
    kv_lens = torch.full_like(kv_lens, block_size * max_blocks)
    req_ids = torch.arange(num_reqs, device=device, dtype=torch.int32)
    n_valid_blocks = ((kv_lens + block_size - 1) // block_size).to(torch.int32)

    # oracle: the true max logit per physical block, per KV head (max over the group)
    length = block_size * max_blocks
    k_flat = torch.empty(num_reqs, kv_heads, length, head_dim, dtype=dtype, device=device)
    for r in range(num_reqs):
        for b in range(max_blocks):
            k_flat[r, :, b * block_size : (b + 1) * block_size] = k_paged[int(block_table[r, b])]
    kq = k_flat.repeat_interleave(group, dim=1).float()
    logits = torch.einsum("bhd,bhld->bhl", q.float(), kq)
    oracle = (
        logits.view(num_reqs, kv_heads, group, max_blocks, block_size).amax(-1).amax(2)
    )  # [B, Hkv, blocks]
    oracle_top = oracle.topk(topk, dim=-1).indices

    def recall(logical_page):
        meta = build_quest_meta(k_paged, block_table, kv_lens, logical_page)
        nvl = ((kv_lens + logical_page - 1) // logical_page).to(torch.int32)
        s = quest_block_scores(q, meta, block_table, req_ids, n_valid_blocks, nvl, kv_heads, "max")
        picked = s.permute(1, 0, 2).topk(topk, dim=-1).indices  # [B, Hkv, topk]
        hit = (picked.unsqueeze(-1) == oracle_top.unsqueeze(-2)).any(-1).float()
        return hit.mean().item()

    fine, coarse = recall(16), recall(128)
    assert fine >= coarse, f"hierarchical 16/128 recall {fine:.3f} < flat 128 recall {coarse:.3f}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("topk", [1, 4, 8, 16])
def test_forced_current_page_and_topk_match_the_kernel_convention(topk):
    """Scorer forcing + bare top-k must equal upstream's kernel selection rule.

    That rule is: the CURRENT page is always included and the remaining ``budget - 1`` slots go to
    the highest-scoring history pages. Checked against ``select_pages(convention='kernel')``, which
    ``test_quest_fidelity.py`` ties back to upstream's own code.

    Written because the compiled ``minimax_m3_select_blocks`` accepts only topk=16, which would
    have pinned every Quest arm to a single token budget with no error at the config layer.
    """
    from tensorrt_llm._torch.attention.backends.sparse.quest.kernels import quest_select_blocks
    from tensorrt_llm._torch.attention.backends.sparse.quest.selector import select_pages

    device, dtype = "cuda", torch.bfloat16
    num_reqs, kv_heads, group, head_dim = 3, 2, 4, 64
    block_size, max_blocks, logical_page = 128, 8, 16
    k_paged, block_table, kv_lens, q = _make_case(
        num_reqs, kv_heads, group, head_dim, block_size, max_blocks, dtype, device
    )
    meta = build_quest_meta(k_paged, block_table, kv_lens, logical_page)
    req_ids = torch.arange(num_reqs, device=device, dtype=torch.int32)
    nvb = ((kv_lens + block_size - 1) // block_size).to(torch.int32)
    nvl = ((kv_lens + logical_page - 1) // logical_page).to(torch.int32)

    forced = quest_block_scores(
        q, meta, block_table, req_ids, nvb, nvl, kv_heads, "max", force_local=1, force_init=0
    )
    got = quest_select_blocks(forced, topk)

    plain = quest_block_scores(q, meta, block_table, req_ids, nvb, nvl, kv_heads, "max")
    want_mask = select_pages(
        plain.permute(1, 0, 2).contiguous(), topk, nvb.long(), convention="kernel"
    )

    for qi in range(num_reqs):
        for h in range(kv_heads):
            picked = {int(i) for i in got[h, qi] if int(i) >= 0}
            expected = {int(i) for i in torch.nonzero(want_mask[qi, h]).flatten()}
            assert picked == expected, (
                f"q={qi} h={h} topk={topk}: got {sorted(picked)}, want {sorted(expected)}"
            )
            assert int(nvb[qi]) - 1 in picked, "the current page must always be selected"


# ---------------------------------------------------------------------------------------------
# Metadata construction and the per-step refresh.
#
# The 2026-09-21 throughput study built the metadata ONCE, outside the timed region, with a
# Python loop. A real decode step must refresh the page the new key landed in, every step, on
# every KV layer. These tests pin the Triton builder to the loop reference and pin the per-step
# refresh to "exactly the touched pages, and nothing else".
# ---------------------------------------------------------------------------------------------


def _defined_pages(kv_len, block_size, logical_page):
    """(block index, logical index, page start) for every page holding at least one valid key.

    Pages past ``kv_len`` inside the last block are UNSPECIFIED by contract: the scorer masks them
    by ``n_valid_logical`` before they can influence a score, so neither builder promises what it
    leaves there and the tests do not compare them.
    """
    out = []
    for b in range((kv_len + block_size - 1) // block_size):
        for li in range(block_size // logical_page):
            start = b * block_size + li * logical_page
            if start < kv_len:
                out.append((b, li, start))
    return out


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("kv_heads", [1, 2])
@pytest.mark.parametrize("logical_page", [16, 128])
def test_triton_meta_build_matches_torch_loop(head_dim, kv_heads, logical_page):
    """Bit-identical to the loop reference on every defined page, including the partial tail."""
    from tensorrt_llm._torch.attention.backends.sparse.quest.kernels import build_quest_meta_torch

    device, dtype = "cuda", torch.bfloat16
    num_reqs, group, block_size, max_blocks = 3, 4, 128, 4
    k_paged, block_table, kv_lens, _ = _make_case(
        num_reqs, kv_heads, group, head_dim, block_size, max_blocks, dtype, device
    )
    got = build_quest_meta(k_paged, block_table, kv_lens, logical_page)
    want = build_quest_meta_torch(k_paged, block_table, kv_lens, logical_page)
    assert got.shape == want.shape and got.dtype == dtype
    checked = 0
    for r in range(num_reqs):
        for b, li, _ in _defined_pages(int(kv_lens[r]), block_size, logical_page):
            bid = int(block_table[r, b])
            assert torch.equal(got[bid, :, :, li], want[bid, :, :, li]), (
                f"req {r} block {b} (id {bid}) logical page {li} differs"
            )
            checked += 1
    assert checked > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("new_tokens", [1, 3, 17, 130])
def test_step_update_refreshes_exactly_the_touched_pages(new_tokens):
    """After an append, the pages holding the last ``new_tokens`` positions -- and ONLY those --
    must match a full rebuild.

    Every key is overwritten between the build and the refresh, so a page the kernel re-reads
    changes and a page it does not read keeps its stale value. Both directions are asserted: a
    kernel that quietly refreshed the whole block would pass the first check and fail the second,
    and that is the difference between the O(page) cost being claimed and an O(block) one.
    Lengths are chosen so the tail sits mid-page, on a page boundary, on a block boundary, and in
    a sequence shorter than the refresh window.
    """
    from tensorrt_llm._torch.attention.backends.sparse.quest.kernels import (
        build_quest_meta_torch,
        update_quest_meta_step,
    )

    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(3)
    num_reqs, kv_heads, head_dim, block_size, max_blocks, logical_page = 4, 2, 128, 128, 4, 16
    num_blocks = num_reqs * max_blocks
    k_paged = torch.randn(num_blocks, kv_heads, block_size, head_dim, dtype=dtype, device=device)
    block_table = (
        torch.arange(num_blocks, device=device, dtype=torch.int32)
        .view(num_reqs, max_blocks)
        .flip(1)
        .contiguous()
    )
    kv_lens = torch.tensor(
        [block_size * max_blocks - 7, block_size * 2 + 1, block_size * 3 + 16, 5],
        device=device,
        dtype=torch.int32,
    )

    meta = build_quest_meta(k_paged, block_table, kv_lens, logical_page)
    before = meta.clone()
    k_paged.copy_(torch.randn_like(k_paged))
    update_quest_meta_step(k_paged, block_table, kv_lens, logical_page, meta, new_tokens=new_tokens)
    fresh = build_quest_meta_torch(k_paged, block_table, kv_lens, logical_page)

    touched_n = stale_n = 0
    for r in range(num_reqs):
        kv_len = int(kv_lens[r])
        lo = max(0, kv_len - new_tokens)
        for b, li, start in _defined_pages(kv_len, block_size, logical_page):
            bid = int(block_table[r, b])
            if start + logical_page > lo:
                assert torch.equal(meta[bid, :, :, li], fresh[bid, :, :, li]), (
                    f"req {r} page at {start} was in the refresh window but is stale"
                )
                touched_n += 1
            else:
                assert torch.equal(meta[bid, :, :, li], before[bid, :, :, li]), (
                    f"req {r} page at {start} was outside the refresh window but changed"
                )
                # the check above is only evidence if a rebuild WOULD have changed it
                assert not torch.equal(before[bid, :, :, li], fresh[bid, :, :, li])
                stale_n += 1
    assert touched_n > 0
    if new_tokens < block_size:
        assert stale_n > 0, "no untouched page existed, so scoping was not tested"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_step_update_captures_into_a_cuda_graph():
    """The per-step refresh must replay under CUDA graphs, which is how the engine runs decode.

    The grid is a static function of ``new_tokens`` and no device-to-host sync happens, so the
    capture is legal; this pins that a replay against NEW keys produces the eager result.
    """
    from tensorrt_llm._torch.attention.backends.sparse.quest.kernels import (
        build_quest_meta_torch,
        update_quest_meta_step,
    )

    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(5)
    num_reqs, kv_heads, head_dim, block_size, max_blocks, logical_page = 2, 1, 128, 128, 2, 16
    k_paged = torch.randn(
        num_reqs * max_blocks, kv_heads, block_size, head_dim, dtype=dtype, device=device
    )
    block_table = (
        torch.arange(num_reqs * max_blocks, device=device, dtype=torch.int32)
        .view(num_reqs, max_blocks)
        .contiguous()
    )
    kv_lens = torch.tensor([block_size + 9, 2 * block_size], device=device, dtype=torch.int32)
    meta = build_quest_meta(k_paged, block_table, kv_lens, logical_page)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):  # warm the kernel cache on the side stream before capture
            update_quest_meta_step(k_paged, block_table, kv_lens, logical_page, meta)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update_quest_meta_step(k_paged, block_table, kv_lens, logical_page, meta)

    k_paged.copy_(torch.randn_like(k_paged))
    graph.replay()
    torch.cuda.synchronize()
    fresh = build_quest_meta_torch(k_paged, block_table, kv_lens, logical_page)
    for r in range(num_reqs):
        kv_len = int(kv_lens[r])
        b, li = (kv_len - 1) // block_size, ((kv_len - 1) % block_size) // logical_page
        bid = int(block_table[r, b])
        assert torch.equal(meta[bid, :, :, li], fresh[bid, :, :, li])


# ---------------------------------------------------------------------------------------------
# 32-token pages: the engine's native geometry. The MiniMax-M3 sparse decode kernel shipped with
# page_size pinned to 128; Quest runs it at 32, so the kernel is checked against a plain-torch
# reference at that size, and the Quest scorer/metadata are checked with 2 logical pages per
# block instead of 8.
# ---------------------------------------------------------------------------------------------


def _sparse_decode_reference(q, k_paged, v_paged, topk_idx, block_table, seq_lens, sm_scale):
    """Exact attention over the selected blocks' valid tokens, softmax over that set only."""
    total_q, num_heads, head_dim = q.shape
    num_kv_heads, page = k_paged.shape[1], k_paged.shape[2]
    group = num_heads // num_kv_heads
    out = torch.zeros_like(q, dtype=torch.float32)
    for t in range(total_q):
        kv_len = int(seq_lens[t])
        for kh in range(num_kv_heads):
            ks, vs = [], []
            for blk in topk_idx[kh, t].tolist():
                if blk < 0 or blk * page >= kv_len:
                    continue
                pid = int(block_table[t, blk])
                n = min(page, kv_len - blk * page)
                ks.append(k_paged[pid, kh, :n].float())
                vs.append(v_paged[pid, kh, :n].float())
            if not ks:
                continue
            K, V = torch.cat(ks), torch.cat(vs)
            for g in range(group):
                h = kh * group + g
                logits = (K @ q[t, h].float()) * sm_scale
                out[t, h] = torch.softmax(logits, dim=0) @ V
    return out.to(q.dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("page", [32, 128])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_sparse_decode_kernel_at_native_page_size(page, head_dim):
    from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.triton_sparse_decode import (
        minimax_m3_sparse_attn_decode,
    )

    device, dtype = "cuda", torch.bfloat16
    torch.manual_seed(2)
    num_reqs, num_kv_heads, group, max_blocks, topk = 3, 2, 8, 12, 5
    num_heads = num_kv_heads * group
    num_pages = num_reqs * max_blocks
    k_paged = torch.randn(num_pages, num_kv_heads, page, head_dim, dtype=dtype, device=device)
    v_paged = torch.randn_like(k_paged)
    block_table = (
        torch.arange(num_pages, device=device, dtype=torch.int32)
        .view(num_reqs, max_blocks)
        .flip(1)
        .contiguous()
    )
    seq_lens = torch.tensor(
        [page * max_blocks, page * 7 + 3, page * 2], device=device, dtype=torch.int32
    )
    q = torch.randn(num_reqs, num_heads, head_dim, dtype=dtype, device=device)
    # a valid, de-duplicated selection per (kv head, request), -1 padded past the valid range
    topk_idx = torch.full((num_kv_heads, num_reqs, topk), -1, device=device, dtype=torch.int32)
    for t in range(num_reqs):
        nb = (int(seq_lens[t]) + page - 1) // page
        for kh in range(num_kv_heads):
            pick = torch.randperm(nb)[: min(topk, nb)].sort().values
            topk_idx[kh, t, : len(pick)] = pick.to(torch.int32).to(device)
    sm_scale = 1.0 / head_dim**0.5
    out = torch.empty_like(q)
    minimax_m3_sparse_attn_decode(
        q,
        k_paged,
        v_paged,
        topk_idx,
        block_table,
        seq_lens,
        sm_scale=sm_scale,
        output=out,
        decode_query_len=1,
    )
    want = _sparse_decode_reference(q, k_paged, v_paged, topk_idx, block_table, seq_lens, sm_scale)
    torch.testing.assert_close(out.float(), want.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("block_size", [32, 128])
def test_scorer_and_metadata_at_32_token_blocks(block_size):
    """Scorer == torch reference and Triton build == loop reference with 2 logical pages/block."""
    from tensorrt_llm._torch.attention.backends.sparse.quest.kernels import build_quest_meta_torch

    device, dtype = "cuda", torch.bfloat16
    num_reqs, kv_heads, group, head_dim, max_blocks, logical_page = 3, 2, 8, 128, 6, 16
    k_paged, block_table, kv_lens, q = _make_case(
        num_reqs, kv_heads, group, head_dim, block_size, max_blocks, dtype, device
    )
    meta = build_quest_meta(k_paged, block_table, kv_lens, logical_page)
    want_meta = build_quest_meta_torch(k_paged, block_table, kv_lens, logical_page)
    assert meta.shape[3] == block_size // logical_page
    for r in range(num_reqs):
        for b, li, _ in _defined_pages(int(kv_lens[r]), block_size, logical_page):
            bid = int(block_table[r, b])
            assert torch.equal(meta[bid, :, :, li], want_meta[bid, :, :, li])
    req_ids = torch.arange(num_reqs, device=device, dtype=torch.int32)
    nvb = ((kv_lens + block_size - 1) // block_size).to(torch.int32)
    nvl = ((kv_lens + logical_page - 1) // logical_page).to(torch.int32)
    got = quest_block_scores(
        q, meta, block_table, req_ids, nvb, nvl, kv_heads, "max", force_local=1
    )
    want = quest_block_scores_torch(
        q, meta, block_table, req_ids, nvb, nvl, kv_heads, "max", force_local=1
    )
    torch.testing.assert_close(got, want, rtol=2e-3, atol=2e-3, equal_nan=True)
