# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bandwidth kernels of the Quest step (2026-09-27) must reproduce the elementwise scorer and ``torch.topk``.

``_quest_score_dot_kernel`` (``QUEST_SCORE_IMPL=dot``) computes the bound ``relu(q).M + (q - relu(q)).m`` with
tensor-core MMAs over tiles of pages; ``_quest_topk_kernel`` (``QUEST_TOPK_IMPL=triton``) is a per-row bisection
top-k. Neither changes what Quest selects: same scores up to fp32 summation order, the same set of blocks.
"""

from __future__ import annotations

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.quest.kernels import (
    build_quest_meta,
    quest_block_scores,
    quest_block_scores_torch,
    quest_select_blocks,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _case(num_reqs, kv_heads, group, head_dim, block_size, max_blocks, logical_page, seed=11):
    torch.manual_seed(seed)
    device, dtype = "cuda", torch.bfloat16
    num_blocks = num_reqs * max_blocks + 3
    k_paged = torch.randn(num_blocks, kv_heads, block_size, head_dim, dtype=dtype, device=device)
    block_table = torch.randperm(num_blocks, device=device)[: num_reqs * max_blocks].view(
        num_reqs, max_blocks).to(torch.int32).contiguous()
    # lengths: full, partial last block, a short one (fewer blocks than the budget), one cutting a logical page
    full = block_size * max_blocks
    lens = [full, full - block_size + 5, block_size + 1, full - 3][:num_reqs]
    kv_lens = torch.tensor(lens, device=device, dtype=torch.int32)
    q = torch.randn(num_reqs, kv_heads * group, head_dim, dtype=dtype, device=device)
    meta = build_quest_meta(k_paged, block_table, kv_lens, logical_page)
    req = torch.arange(num_reqs, device=device, dtype=torch.int32)
    n_valid = (kv_lens + block_size - 1) // block_size
    n_logical = (kv_lens + logical_page - 1) // logical_page
    return q, meta, block_table, req, n_valid, n_logical


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("group", [1, 6, 8, 16])
@pytest.mark.parametrize("block_size,logical_page", [(32, 16), (128, 16), (32, 32)])
@pytest.mark.parametrize("reduction", ["max", "sum"])
@pytest.mark.parametrize("force_local", [0, 1])
def test_dot_scorer_matches_classic_and_torch(head_dim, group, block_size, logical_page, reduction, force_local):
    num_reqs, kv_heads, max_blocks = 4, 2, 37  # 37 blocks: not a multiple of any tile
    q, meta, bt, req, nvb, nvl = _case(num_reqs, kv_heads, group, head_dim, block_size, max_blocks, logical_page)
    dot = quest_block_scores(q, meta, bt, req, nvb, nvl, kv_heads, reduction, force_local=force_local, impl="dot")
    classic = quest_block_scores(q, meta, bt, req, nvb, nvl, kv_heads, reduction, force_local=force_local,
                                 impl="classic")
    ref = quest_block_scores_torch(q, meta, bt, req, nvb, nvl, kv_heads, reduction, force_local, 0)
    assert dot.shape == classic.shape == ref.shape
    for other, name in ((classic, "classic"), (ref, "torch")):
        assert torch.equal(torch.isinf(dot), torch.isinf(other)), name
        assert torch.equal(dot == float("inf"), other == float("inf")), name
        fin = torch.isfinite(dot)
        scale = other[fin].abs().max().clamp_min(1.0)
        assert torch.allclose(dot[fin], other[fin], atol=float(2e-3 * scale), rtol=0), (
            name, (dot[fin] - other[fin]).abs().max().item(), scale.item())
    # the same selection
    topk = min(16, max_blocks)
    a = quest_select_blocks(dot, topk, impl="torch")
    b = quest_select_blocks(classic, topk, impl="torch")
    assert torch.equal(a.sort(-1).values, b.sort(-1).values)


@pytest.mark.parametrize("num_blocks", [37, 64, 1000, 4096])
@pytest.mark.parametrize("topk", [16, 64, 128])
def test_triton_topk_matches_torch_topk(num_blocks, topk):
    torch.manual_seed(3)
    kv, total_q = 2, 5
    scores = torch.randn(kv, total_q, num_blocks, device="cuda") * 50
    # Quest's contract: -inf past each row's valid range, +inf on forced blocks
    valid = torch.tensor([num_blocks, num_blocks // 2, 3, 1, num_blocks - 1], device="cuda")[:total_q]
    ar = torch.arange(num_blocks, device="cuda")
    scores = scores.masked_fill(ar[None, None, :] >= valid[None, :, None], float("-inf"))
    scores[:, 0, num_blocks - 1] = float("inf")
    scores[:, 1, 0] = float("inf")
    tri = quest_select_blocks(scores, topk, impl="triton")
    ref = quest_select_blocks(scores, topk, impl="torch")
    assert tri.shape == ref.shape == (kv, total_q, topk)
    for kh in range(kv):
        for t in range(total_q):
            a = set(tri[kh, t].tolist()) - {-1}
            b = set(ref[kh, t].tolist()) - {-1}
            assert a == b, (kh, t, sorted(a ^ b)[:8])
            # padding: -1 only after the selected ids
            row = tri[kh, t].tolist()
            n = len(a)
            assert all(x >= 0 for x in row[:n]) and all(x == -1 for x in row[n:])


def test_triton_topk_ties_select_the_right_count_and_values():
    kv, total_q, num_blocks, topk = 1, 2, 300, 64
    scores = torch.zeros(kv, total_q, num_blocks, device="cuda")
    scores[0, 0, :200] = 1.0  # 200 tied blocks above the rest: any 64 of them are a valid answer
    scores[0, 1, :10] = 5.0
    scores[0, 1, 10:] = float("-inf")  # only 10 valid blocks
    tri = quest_select_blocks(scores, topk, impl="triton")
    ids0 = tri[0, 0].tolist()
    assert -1 not in ids0 and len(set(ids0)) == topk and all(i < 200 for i in ids0)
    ids1 = [i for i in tri[0, 1].tolist() if i >= 0]
    assert sorted(ids1) == list(range(10))


def test_fast_kernels_capture_into_a_cuda_graph():
    q, meta, bt, req, nvb, nvl = _case(4, 2, 8, 256, 32, 130, 16)
    eager_s = quest_block_scores(q, meta, bt, req, nvb, nvl, 2, "max", force_local=1, impl="dot")
    eager_i = quest_select_blocks(eager_s, 64, impl="triton")
    out_s = torch.empty_like(eager_s)
    out_i = torch.empty_like(eager_i)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            out_s.copy_(quest_block_scores(q, meta, bt, req, nvb, nvl, 2, "max", force_local=1, impl="dot"))
            out_i.copy_(quest_select_blocks(out_s, 64, impl="triton"))
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_s.copy_(quest_block_scores(q, meta, bt, req, nvb, nvl, 2, "max", force_local=1, impl="dot"))
        out_i.copy_(quest_select_blocks(out_s, 64, impl="triton"))
    out_s.zero_()
    out_i.fill_(-7)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_s, eager_s)
    assert torch.equal(out_i, eager_i)
