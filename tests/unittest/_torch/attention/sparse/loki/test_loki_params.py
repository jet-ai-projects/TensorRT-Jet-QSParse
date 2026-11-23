# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loki config -> params -> manager / backend / hooks wiring (no GPU)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter, ValidationError

from tensorrt_llm._torch.attention.backends.sparse.loki.params import LokiParams
from tensorrt_llm.llmapi.llm_args import LokiSparseAttentionConfig, SparseAttentionConfig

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
    cfg = TypeAdapter(SparseAttentionConfig).validate_python(
        {"algorithm": "loki", "top_k_fraction": 0.125, "reduced_dim_fraction": 0.5, "calibration_file": "/x.pt"}
    )
    assert isinstance(cfg, LokiSparseAttentionConfig)
    assert cfg.top_k_fraction == 0.125 and cfg.reduced_dim_fraction == 0.5 and cfg.calibration_file == "/x.pt"
    for bad in (
        {"algorithm": "loki", "top_k_fraction": 0.0},
        {"algorithm": "loki", "top_k_fraction": 1.5},
        {"algorithm": "loki", "reduced_dim_fraction": 0.0},
        {"algorithm": "loki", "top_k": 0},
        {"algorithm": "loki", "reduced_dim": 0},
        {"algorithm": "loki", "bogus": 1},
    ):
        with pytest.raises(ValidationError):
            TypeAdapter(SparseAttentionConfig).validate_python(bad)


def test_defaults_are_the_paper_k25_d25():
    p = LokiSparseAttentionConfig(calibration_file="/x.pt").to_sparse_params()
    assert isinstance(p, LokiParams)
    assert p.algorithm == "loki" and p.indices_block_size == 1 and p.calibration_file == "/x.pt"
    assert p.reduced_dim_for(128) == 32 and p.reduced_dim_for(256) == 64  # d = d_f * D
    assert p.k_ratio == (1, 4)
    assert p.top_k_for(1) == 1 and p.top_k_for(3) == 1 and p.top_k_for(4) == 1 and p.top_k_for(8) == 2
    assert p.top_k_for(262144) == 65536  # k = S / 4
    assert p.max_top_k(262144) == 65536 and p.dense_layer_ids == ()


def test_fixed_k_and_d_override_the_fractions():
    p = LokiSparseAttentionConfig(top_k=512, reduced_dim=16).to_sparse_params()
    assert p.reduced_dim_for(256) == 16 and p.top_k_for(10**6) == 512 and p.top_k_for(100) == 100
    assert p.max_top_k(1000) == 512
    assert LokiParams(reduced_dim=999).reduced_dim_for(128) == 128


def test_dense_attention_layers_resolve_over_attention_layers():
    p = LokiSparseAttentionConfig(dense_attention_layers=2).to_sparse_params(pretrained_config=_nemotron_cfg())
    assert p.dense_layer_ids == NEMOTRON_ATTENTION[:2]
    assert LokiSparseAttentionConfig().to_sparse_params(pretrained_config=_nemotron_cfg()).dense_layer_ids == ()


def test_registry_and_hooks():
    from tensorrt_llm._torch.attention.backends.sparse.hooks import (
        _get_sparse_attention_hooks_for_algorithm,
    )
    from tensorrt_llm._torch.attention.backends.sparse.loki import (
        LokiAttentionMetadata,
        LokiKVCacheManagerV2,
        LokiMambaHybridCacheManagerV2,
        LokiTrtllmAttention,
    )
    from tensorrt_llm._torch.attention.backends.sparse.loki.module import LokiHooks
    from tensorrt_llm._torch.attention.backends.sparse.registry import (
        get_sparse_attn_kv_cache_manager,
        get_trtllm_sparse_attn_attention_backend,
    )

    cfg = LokiSparseAttentionConfig()
    assert get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=True, hybrid=True) is (
        LokiMambaHybridCacheManagerV2
    )
    assert get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=True) is LokiKVCacheManagerV2
    with pytest.raises(ValueError):
        get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=False)
    backend = get_trtllm_sparse_attn_attention_backend(cfg.to_sparse_params())
    assert backend is LokiTrtllmAttention and backend.Metadata is LokiAttentionMetadata
    assert _get_sparse_attention_hooks_for_algorithm("loki") is LokiHooks


def test_manager_adds_no_buffers_and_covers_every_attention_layer():
    """Loki stores the rotated keys in place of the keys: no side buffer, same KV bytes as dense."""
    from tensorrt_llm._torch.attention.backends.sparse.loki.cache_manager import LokiPoolMixin
    from tensorrt_llm.bindings import DataType

    m = LokiPoolMixin()
    m._loki_setup(
        sparse_attention_config=LokiSparseAttentionConfig(),
        pretrained_config=_nemotron_cfg(),
        layer_mask=[i in NEMOTRON_ATTENTION for i in range(52)],
        dtype=DataType.BF16,
        tokens_per_block=32,
    )
    assert m.loki_sparse_layer_ids == list(NEMOTRON_ATTENTION)
    assert not hasattr(LokiPoolMixin, "_extra_buffers_per_layer")
    with pytest.raises(ValueError):
        LokiPoolMixin()._loki_setup(
            sparse_attention_config=LokiSparseAttentionConfig(),
            pretrained_config=_nemotron_cfg(),
            layer_mask=None,
            dtype=DataType.FP8,
            tokens_per_block=32,
        )


def test_gqa_selection_rules_parse_and_default_to_the_paper():
    """The group rules are labelled deviations: off by default, explicit when on, rejected when unknown."""
    p = LokiSparseAttentionConfig(calibration_file="/x.pt").to_sparse_params()
    assert p.gqa_selection == "per_head" and not p.group_selection
    for rule in ("sum_prob", "max_prob"):
        cfg = TypeAdapter(SparseAttentionConfig).validate_python(
            {"algorithm": "loki", "calibration_file": "/x.pt", "gqa_selection": rule}
        )
        q = cfg.to_sparse_params()
        assert q.gqa_selection == rule and q.group_selection
    with pytest.raises(ValidationError):
        TypeAdapter(SparseAttentionConfig).validate_python({"algorithm": "loki", "gqa_selection": "union"})
    with pytest.raises(ValueError):
        LokiParams(gqa_selection="bogus")

