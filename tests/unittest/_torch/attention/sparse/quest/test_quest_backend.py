# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end checks for QuestVanillaAttention against the paged KV cache.

``test_quest_fidelity.py`` pins the algorithm against upstream and ``test_quest_kernels.py`` pins
the kernel against the definition. What is still unproven at that point is the PLUMBING: that the
backend gathers the right keys out of the paged pool, emits page ids the expansion interprets the
way it intends, and normalises the softmax over exactly the selected tokens. A mistake in any of
those is invisible to the earlier tests and produces a plausible-looking but wrong model.
"""

from __future__ import annotations

import pytest
import torch

import tensorrt_llm
from tensorrt_llm._torch.attention.backends import VanillaAttention, VanillaAttentionMetadata
from tensorrt_llm._torch.attention.backends.sparse.quest import QuestParams, QuestVanillaAttention
from tensorrt_llm._torch.attention.backends.sparse.quest.selector import quest_attention_reference
from tensorrt_llm._torch.metadata import KVCacheParams
from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
from tensorrt_llm.bindings.executor import KvCacheConfig
from tensorrt_llm.mapping import Mapping

NUM_HEADS, NUM_KV_HEADS, HEAD_DIM = 8, 2, 64
TOKENS_PER_BLOCK, NUM_BLOCKS = 128, 64
DTYPE = torch.bfloat16


def _make_kv_cache_manager(seed: int):
    torch.manual_seed(seed)
    max_seq_len = NUM_BLOCKS * TOKENS_PER_BLOCK
    mgr = KVCacheManager(
        KvCacheConfig(max_tokens=NUM_BLOCKS * TOKENS_PER_BLOCK),
        tensorrt_llm.bindings.internal.batch_manager.CacheType.SELF,
        num_layers=1,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        tokens_per_block=TOKENS_PER_BLOCK,
        max_seq_len=max_seq_len,
        max_batch_size=4,
        mapping=Mapping(world_size=1, tp_size=1, rank=0),
        dtype=tensorrt_llm.bindings.DataType.BF16,
    )
    return mgr


def _run_decode(backend_cls, sparse_params, past_seen: int, seed: int = 0):
    """One decode step for a single request; returns (output, gathered K, gathered V, q)."""
    mgr = _make_kv_cache_manager(seed)
    request_ids, seq_lens = [0], [1]
    mgr.add_dummy_requests(request_ids, [past_seen + 1])
    torch.manual_seed(seed + 100)
    buf = mgr.get_buffers(0)
    torch.nn.init.normal_(buf)

    torch.manual_seed(seed + 200)
    device = torch.device("cuda")
    q = torch.randn(1, NUM_HEADS * HEAD_DIM, dtype=DTYPE, device=device)
    k = torch.randn(1, NUM_KV_HEADS * HEAD_DIM, dtype=DTYPE, device=device)
    v = torch.randn(1, NUM_KV_HEADS * HEAD_DIM, dtype=DTYPE, device=device)

    kwargs = {} if sparse_params is None else {"sparse_params": sparse_params}
    attn = backend_cls(
        layer_idx=0, num_heads=NUM_HEADS, head_dim=HEAD_DIM, num_kv_heads=NUM_KV_HEADS, **kwargs
    )
    md = VanillaAttentionMetadata(
        seq_lens=torch.tensor(seq_lens, dtype=torch.int),
        num_contexts=0,
        kv_cache_params=KVCacheParams(use_cache=True, num_cached_tokens_per_seq=[past_seen]),
        max_num_requests=4,
        max_num_tokens=8192,
        kv_cache_manager=mgr,
        request_ids=request_ids,
    )
    md.prepare()
    out = attn.forward(q, k, v, md)

    # gather what the cache holds AFTER the append, which is what the backend selected over
    kv_len = past_seen + 1
    block_ids = md.block_ids_per_seq[0]
    cache = mgr.get_buffers(0)
    keys = VanillaAttention._gather_paged_kv(cache, block_ids, 0, kv_len, TOKENS_PER_BLOCK)
    vals = VanillaAttention._gather_paged_kv(cache, block_ids, 1, kv_len, TOKENS_PER_BLOCK)
    return out, keys.clone(), vals.clone(), q


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_sparse_decode_matches_selector_reference():
    """The backend's output must equal the reference algorithm on the cache it actually read."""
    past_seen = 511
    params = QuestParams(token_budget=128, logical_page_size=16, physical_block_size=128)
    out, keys, vals, q = _run_decode(QuestVanillaAttention, params, past_seen)

    kv_len = past_seen + 1
    k_ref = keys.permute(1, 0, 2).unsqueeze(0).float()  # [1, Hkv, L, D]
    v_ref = vals.permute(1, 0, 2).unsqueeze(0).float()
    q_ref = q.view(1, NUM_HEADS, HEAD_DIM).float()
    want, selected = quest_attention_reference(
        q_ref,
        k_ref,
        v_ref,
        token_budget=params.token_budget,
        page_size=params.logical_page_size,
        kv_lens=torch.tensor([kv_len], device=q.device),
        group_reduction=params.group_reduction,
        convention=params.selection_convention,
        store_dtype=DTYPE,
    )
    # it must actually be sparse, or the test proves nothing
    assert int(selected.sum()) == params.page_budget * NUM_KV_HEADS, (
        f"expected {params.page_budget} pages per KV head, got {int(selected.sum())}"
    )
    torch.testing.assert_close(out.view(1, NUM_HEADS, HEAD_DIM).float(), want, rtol=3e-2, atol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_budget_covering_the_context_equals_dense():
    """With a budget at least as large as the context, Quest must be exactly dense attention."""
    past_seen = 255
    params = QuestParams(token_budget=4096, logical_page_size=16)
    sparse_out, _, _, _ = _run_decode(QuestVanillaAttention, params, past_seen, seed=3)
    dense_out, _, _, _ = _run_decode(VanillaAttention, None, past_seen, seed=3)
    torch.testing.assert_close(sparse_out.float(), dense_out.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_dense_layer_is_bypassed_even_at_a_tiny_budget():
    """A layer listed in ``dense_layer_ids`` runs dense, which is the paper's first-two-layers rule."""
    past_seen = 511
    params = QuestParams(token_budget=32, logical_page_size=16, dense_layer_ids=(0,))
    sparse_out, _, _, _ = _run_decode(QuestVanillaAttention, params, past_seen, seed=5)
    dense_out, _, _, _ = _run_decode(VanillaAttention, None, past_seen, seed=5)
    torch.testing.assert_close(sparse_out.float(), dense_out.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_tiny_budget_actually_changes_the_output():
    """Guard against a silent fallback to dense.

    Every other test here would still pass if the sparse path quietly never engaged, so this one
    requires the tiny-budget output to DIFFER from dense. A sparse method that accidentally runs
    dense is the most expensive kind of wrong: it reports perfect accuracy and no speedup.
    """
    past_seen = 511
    params = QuestParams(token_budget=32, logical_page_size=16)
    sparse_out, _, _, _ = _run_decode(QuestVanillaAttention, params, past_seen, seed=7)
    dense_out, _, _, _ = _run_decode(VanillaAttention, None, past_seen, seed=7)
    assert not torch.allclose(sparse_out.float(), dense_out.float(), rtol=1e-2, atol=1e-2), (
        "a 32-token budget over a 512-token context produced dense output; "
        "the sparse path did not engage"
    )
