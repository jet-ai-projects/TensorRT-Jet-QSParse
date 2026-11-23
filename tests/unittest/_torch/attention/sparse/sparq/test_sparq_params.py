# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SparQ config -> params -> manager / backend / hooks wiring (no GPU)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter, ValidationError

from tensorrt_llm._torch.attention.backends.sparse.sparq.params import SparQParams
from tensorrt_llm.llmapi.llm_args import SparQSparseAttentionConfig, SparseAttentionConfig

NEMOTRON_ATTENTION = (5, 12, 19, 26, 33, 42)


def _nemotron_cfg():
    pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
    return SimpleNamespace(
        model_type="nemotron_h",
        num_hidden_layers=52,
        hybrid_override_pattern=pattern,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
    )


def test_config_parses_through_the_discriminated_union():
    cfg = TypeAdapter(SparseAttentionConfig).validate_python({"algorithm": "sparq", "compression_ratio": 4})
    assert isinstance(cfg, SparQSparseAttentionConfig)
    assert cfg.compression_ratio == 4 and cfg.k_layout == "twice" and cfg.gqa_selection == "sum_prob"
    for bad in (
        {"algorithm": "sparq", "compression_ratio": 0},
        {"algorithm": "sparq", "local_fraction": 1.0},
        {"algorithm": "sparq", "gqa_selection": "max"},
        {"algorithm": "sparq", "k_layout": "thrice"},
        {"algorithm": "sparq", "bogus": 1},
    ):
        with pytest.raises(ValidationError):
            TypeAdapter(SparseAttentionConfig).validate_python(bad)


def test_defaults_are_the_paper_at_ratio_8():
    p = SparQSparseAttentionConfig().to_sparse_params()
    assert isinstance(p, SparQParams)
    assert p.algorithm == "sparq" and p.indices_block_size == 1
    assert p.rank_for(128) == 16 and p.rank_for(256) == 32  # r = d_h / 8
    assert p.top_k_for(100) == 128  # floor: the paper's k = 128 recipe
    assert p.top_k_for(2048) == 128 and p.top_k_for(4096) == 256
    assert p.top_k_for(262144) == 16384  # k = S / 16
    assert p.local_ratio == (1, 4) and p.local_for(128) == 32 and p.local_for(16384) == 4096
    assert p.max_top_k(262144) == 16384 and p.max_top_k(64) == 64
    assert p.reallocation == "auto" and p.dense_layer_ids == ()


def test_fixed_rank_and_k_override_the_ratio_rule():
    p = SparQSparseAttentionConfig(rank=8, top_k=512, local_fraction=0.0).to_sparse_params()
    assert p.rank_for(256) == 8 and p.top_k_for(10**6) == 512 and p.local_for(512) == 0
    assert p.max_top_k(1000) == 512


def test_reallocation_auto_is_mha_only():
    p = SparQParams()
    assert p.uses_reallocation(32, 32) is True
    assert p.uses_reallocation(32, 2) is False  # the paper omits step 3 for GQA models
    assert SparQParams(reallocation="on").uses_reallocation(32, 2) is True
    assert SparQParams(reallocation="off").uses_reallocation(8, 8) is False


def test_dense_attention_layers_resolve_over_attention_layers():
    p = SparQSparseAttentionConfig(dense_attention_layers=2).to_sparse_params(pretrained_config=_nemotron_cfg())
    assert p.dense_layer_ids == NEMOTRON_ATTENTION[:2]
    assert SparQSparseAttentionConfig().to_sparse_params(pretrained_config=_nemotron_cfg()).dense_layer_ids == ()


def test_registry_and_hooks():
    from tensorrt_llm._torch.attention.backends.sparse.hooks import (
        _get_sparse_attention_hooks_for_algorithm,
    )
    from tensorrt_llm._torch.attention.backends.sparse.registry import (
        get_sparse_attn_kv_cache_manager,
        get_trtllm_sparse_attn_attention_backend,
    )
    from tensorrt_llm._torch.attention.backends.sparse.sparq import (
        SparQAttentionMetadata,
        SparQKVCacheManagerV2,
        SparQMambaHybridCacheManagerV2,
        SparQTrtllmAttention,
    )
    from tensorrt_llm._torch.attention.backends.sparse.sparq.module import SparQHooks

    cfg = SparQSparseAttentionConfig()
    assert get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=True, hybrid=True) is (
        SparQMambaHybridCacheManagerV2
    )
    assert get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=True) is SparQKVCacheManagerV2
    with pytest.raises(ValueError):
        get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=False)
    backend = get_trtllm_sparse_attn_attention_backend(cfg.to_sparse_params())
    assert backend is SparQTrtllmAttention and backend.Metadata is SparQAttentionMetadata
    assert _get_sparse_attention_hooks_for_algorithm("sparq") is SparQHooks
    md = cfg.to_sparse_metadata_params()
    assert md.k_layout == "twice" and md.reallocation == "auto"


@pytest.mark.parametrize(
    "k_layout,reallocation,heads", [("twice", "auto", 32), ("twice", "on", 32), ("once", "on", 32), ("once", "auto", 32), ("twice", "auto", 2)]
)
def test_aux_page_is_never_a_k_page(k_layout, reallocation, heads):
    """KV manager V2 coalesces equal-sized buffers of a life cycle into one pool; a SparQ page the size of a
    K page would sit between the layers' K/V pages and break the attention op's uniform layer stride."""
    from tensorrt_llm._torch.attention.backends.sparse.sparq.cache_manager import SparQPoolMixin
    from tensorrt_llm._torch.attention.backends.sparse.sparq.constants import SPARQ_AUX_TAG_BYTES
    from tensorrt_llm.bindings import DataType

    cfg = SimpleNamespace(**{**vars(_nemotron_cfg()), "num_attention_heads": heads})
    m = SparQPoolMixin()
    m._sparq_setup(
        sparse_attention_config=SparQSparseAttentionConfig(k_layout=k_layout, reallocation=reallocation),
        pretrained_config=cfg,
        layer_mask=[i in NEMOTRON_ATTENTION for i in range(52)],
        num_kv_heads=2,
        dtype=DataType.BF16,
        tokens_per_block=32,
    )
    m.layer_offsets = {lid: i for i, lid in enumerate(NEMOTRON_ATTENTION)}
    m.num_kv_heads_per_layer = [2] * 6
    m.head_dim_per_layer = [128] * 6
    assert m.sparq_sparse_layer_ids == list(NEMOTRON_ATTENTION)
    kt, vs, total = m._sparq_aux_layout(5)
    k_page = 2 * 128 * 32 * 2
    realloc = reallocation == "on" or (reallocation == "auto" and heads == 2)
    assert m.sparq_reallocation is realloc
    assert kt == (k_page if k_layout == "twice" else 0)
    assert vs == (2 * 128 * 4 if realloc else 0)
    want = kt + vs + (SPARQ_AUX_TAG_BYTES if kt and not vs else 0)
    assert total == want and total != k_page
    bufs = m._extra_buffers_per_layer(tokens_per_block=32)
    assert (len(bufs) == 6) == bool(total)
