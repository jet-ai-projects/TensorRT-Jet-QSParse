# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage-2 wiring: config -> params -> manager / backend / metadata classes, on the CPU.

These pin the plumbing that has no kernel in it and that a silent mis-wire would turn into a
dense run with a "quest" label: which layers are dense, which manager class the executor gets,
which backend and metadata class the engine gets, and the fused-path geometry constraints.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.attention.backends.sparse.quest.kernels import (
    quest_meta_max_blocks_in_range,
)
from tensorrt_llm._torch.attention.backends.sparse.quest.params import (
    attention_layer_ids_from_config,
)

NANO_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
NEMOTRON_ATTENTION = (5, 12, 19, 26, 33, 42)


def _nemotron_cfg():
    return SimpleNamespace(
        model_type="nemotron_h",
        num_hidden_layers=52,
        hybrid_override_pattern=NANO_PATTERN,
        num_key_value_heads=2,
        head_dim=128,
    )


def _lightning_cfg():
    types = ["mamba"] * 52
    for i in NEMOTRON_ATTENTION:
        types[i] = "attention"
    return SimpleNamespace(model_type="nemotron_h", num_hidden_layers=52, layers_block_type=types)


def _qwen36_cfg():
    types = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]
    return SimpleNamespace(
        model_type="qwen3_5_moe_text",
        num_hidden_layers=40,
        layer_types=types,
        full_attention_interval=4,
    )


def test_attention_layer_ids_nemotron_pattern_and_block_types():
    assert attention_layer_ids_from_config(_nemotron_cfg()) == NEMOTRON_ATTENTION
    assert attention_layer_ids_from_config(_lightning_cfg()) == NEMOTRON_ATTENTION


def test_attention_layer_ids_qwen3_hybrid_and_interval_only():
    want = tuple(range(3, 40, 4))
    assert attention_layer_ids_from_config(_qwen36_cfg()) == want
    assert (
        attention_layer_ids_from_config(
            SimpleNamespace(num_hidden_layers=40, full_attention_interval=4)
        )
        == want
    )


def test_attention_layer_ids_dense_and_composite():
    assert attention_layer_ids_from_config(SimpleNamespace(num_hidden_layers=28)) == tuple(
        range(28)
    )
    composite = SimpleNamespace(text_config=_qwen36_cfg())
    assert attention_layer_ids_from_config(composite) == tuple(range(3, 40, 4))
    assert attention_layer_ids_from_config(None) == ()


def test_to_sparse_params_resolves_the_dense_layers_from_the_config():
    """The engine passes pretrained_config= and layer_idx=; the paper's control must resolve."""
    from tensorrt_llm.llmapi.llm_args import QuestSparseAttentionConfig

    cfg = QuestSparseAttentionConfig(token_budget=2048)
    params = cfg.to_sparse_params(pretrained_config=_nemotron_cfg(), layer_idx=5)
    assert params.dense_layer_ids == (5, 12)
    params = cfg.to_sparse_params(pretrained_config=_qwen36_cfg())
    assert params.dense_layer_ids == (3, 7)
    # an explicit list still wins, and zero dense layers is expressible
    assert cfg.to_sparse_params(attention_layer_ids=(9, 8, 7)).dense_layer_ids == (9, 8)
    assert (
        QuestSparseAttentionConfig(dense_attention_layers=0)
        .to_sparse_params(pretrained_config=_nemotron_cfg())
        .dense_layer_ids
        == ()
    )
    # and with no config at all the control is simply off (nothing to resolve against)
    assert cfg.to_sparse_params().dense_layer_ids == ()


def test_registry_returns_the_quest_classes():
    from tensorrt_llm._torch.attention.backends.sparse.quest import (
        QuestAttentionMetadata,
        QuestKVCacheManagerV2,
        QuestMambaHybridCacheManagerV2,
        QuestTrtllmAttention,
    )
    from tensorrt_llm._torch.attention.backends.sparse.registry import (
        get_sparse_attn_kv_cache_manager,
        get_trtllm_sparse_attn_attention_backend,
    )
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager
    from tensorrt_llm.llmapi.llm_args import QuestSparseAttentionConfig

    cfg = QuestSparseAttentionConfig()
    assert (
        get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=True, hybrid=True)
        is QuestMambaHybridCacheManagerV2
    )
    assert (
        get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=True) is QuestKVCacheManagerV2
    )
    # V1 is the eager VANILLA arm's manager: no side pool, bounds recomputed from the cache
    assert get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=False) is KVCacheManager
    with pytest.raises(ValueError):
        get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=False, hybrid=True)
    backend = get_trtllm_sparse_attn_attention_backend(cfg.to_sparse_params())
    assert backend is QuestTrtllmAttention
    assert backend.Metadata is QuestAttentionMetadata


def test_refresh_grid_bound():
    """Most physical blocks n consecutive positions can touch, for the static refresh grid."""
    assert quest_meta_max_blocks_in_range(0, 128) == 0
    assert quest_meta_max_blocks_in_range(1, 128) == 1
    assert quest_meta_max_blocks_in_range(2, 128) == 2
    assert quest_meta_max_blocks_in_range(128, 128) == 2
    assert quest_meta_max_blocks_in_range(129, 128) == 2
    assert quest_meta_max_blocks_in_range(130, 128) == 3
    assert quest_meta_max_blocks_in_range(256, 128) == 3


def test_manager_mixin_geometry_and_refusals():
    """The side buffer is registered on sparse attention layers only, sized per rank, and the
    two silent-failure geometries (block-size mismatch, block-scaled cache) are refused."""
    from tensorrt_llm._torch.attention.backends.sparse.quest.cache_manager import QuestMetaPoolMixin
    from tensorrt_llm.bindings import DataType
    from tensorrt_llm.llmapi.llm_args import QuestSparseAttentionConfig

    m = QuestMetaPoolMixin.__new__(QuestMetaPoolMixin)
    mask = [i in NEMOTRON_ATTENTION for i in range(52)]
    # the engine's native geometry: 32-token cache blocks, 2 logical pages each
    m._quest_setup(
        sparse_attention_config=QuestSparseAttentionConfig(token_budget=2048),
        pretrained_config=_nemotron_cfg(),
        layer_mask=mask,
        num_kv_heads=2,
        head_dim=128,
        dtype=DataType.BF16,
        tokens_per_block=32,
        tp_size=8,
    )
    assert m.quest_sparse_layer_ids == [19, 26, 33, 42]  # first two attention layers dense
    m.layer_offsets = {i: n for n, i in enumerate(NEMOTRON_ATTENTION)}
    # the base manager's per-rank share: under attention-DP a rank holds ALL kv heads (2), under
    # tensor-parallel attention over TP8 it holds 1 -- the side buffer must follow the base, not
    # recompute from tp_size (that mismatch failed the first stage-3 cell)
    m.num_kv_heads_per_layer = [2] * len(NEMOTRON_ATTENTION)
    m.head_dim_per_layer = [128] * len(NEMOTRON_ATTENTION)
    assert m.quest_local_sparse_layer_ids() == [19, 26, 33, 42]
    assert m.quest_meta_page_shape(19) == [2, 2, 2, 128]
    extra = m._extra_buffers_per_layer(tokens_per_block=32)
    assert sorted(extra) == [2, 3, 4, 5]
    assert extra[2][0].size == 2 * 2 * 2 * 128 * 2  # bytes per block, bf16
    # and that is exactly 1/16 of one block of K+V for the same layer
    assert extra[2][0].size * 16 == 2 * 2 * 32 * 128 * 2

    # the two silent-failure geometries are refused at construction
    with pytest.raises(ValueError, match="tokens_per_block"):
        QuestMetaPoolMixin.__new__(QuestMetaPoolMixin)._quest_setup(
            sparse_attention_config=QuestSparseAttentionConfig(),
            pretrained_config=_nemotron_cfg(),
            layer_mask=mask,
            num_kv_heads=2,
            head_dim=128,
            dtype=DataType.BF16,
            tokens_per_block=128,
            tp_size=1,
        )
    with pytest.raises(ValueError, match="BF16 or FP16"):
        QuestMetaPoolMixin.__new__(QuestMetaPoolMixin)._quest_setup(
            sparse_attention_config=QuestSparseAttentionConfig(),
            pretrained_config=_nemotron_cfg(),
            layer_mask=mask,
            num_kv_heads=2,
            head_dim=128,
            dtype=DataType.FP8,
            tokens_per_block=32,
            tp_size=1,
        )


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="needs a GPU")
def test_kv_views_are_slot_indexed_in_a_coalesced_pool():
    """The regression test for the 2026-09-21 fused-path garbage.

    V2 coalesces every layer of a layer group into one slot: with L layers and K/V per layer a
    slot is ``scale = 2L`` pages, layer ``l``'s K page sits at ``slot * scale + 2l`` and its V at
    ``+ 2l + 1`` (PageIndexMode.SHARED: shared index list, per-layer base pointer). The view the
    hook indexes by raw slot ids must therefore be slot-strided. ``get_buffers()`` is not, and
    reading it by slot id returned other slots' pages -- self-consistently, so nothing that wrote
    and read through the same view could notice. The pool here is a real tensor laid out exactly
    that way and the fake ``impl`` answers the same queries the V2 backend does, so the assertion
    is against an independent oracle: the page the layer's kernels would have written.
    """
    import torch

    from tensorrt_llm._torch.attention.backends.sparse.quest.cache_manager import QuestMetaPoolMixin
    from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

    layers, hkv, tpb, D = 4, 2, 32, 128
    scale = 2 * layers
    num_slots = 7
    page_shape = (hkv, tpb, D)
    page_elems = hkv * tpb * D
    pool = torch.arange(num_slots * scale * page_elems, dtype=torch.float32, device="cuda")
    pool = pool.to(torch.bfloat16).view(num_slots, scale, *page_shape)
    elem = pool.element_size()
    page_stride = page_elems * elem

    class Conv:
        def __init__(self, layer_offset):
            self.scale, self.expansion, self.layer_offset = scale, 1, layer_offset

    class FakeImpl:
        def get_page_stride(self, local, role):
            return page_stride

        def get_mem_pool_base_address(self, local, role, mode=None):
            assert mode == PageIndexMode.SHARED
            off = 2 * local + (0 if role == "key" else 1)
            return pool.data_ptr() + off * page_stride

        def get_page_index_converter(self, local, role):
            return Conv(2 * local)

        def get_page_index_upper_bound(self, local, role):
            # max page index from THIS layer's base, as V2 reports it
            return num_slots * scale - 2 * local

    m = QuestMetaPoolMixin.__new__(QuestMetaPoolMixin)
    m.impl = FakeImpl()
    m.layer_offsets = {i: i for i in range(layers)}
    m.num_kv_heads_per_layer = [hkv] * layers
    m.head_dim_per_layer = [D] * layers
    m.tokens_per_block = tpb
    m._quest_torch_dtype = torch.bfloat16

    for layer in range(layers):
        K, V = m.get_quest_kv_views(layer)
        assert K.shape == (num_slots, *page_shape) and V.shape == (num_slots, *page_shape)
        for s in (0, 3, num_slots - 1):
            assert torch.equal(K[s], pool[s, 2 * layer]), (
                f"layer {layer} slot {s}: K view is not slot-indexed"
            )
            assert torch.equal(V[s], pool[s, 2 * layer + 1]), (
                f"layer {layer} slot {s}: V view is not slot-indexed"
            )
