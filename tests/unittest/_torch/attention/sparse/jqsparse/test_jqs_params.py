# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse config, parameters, registry wiring and the budget map."""

import json

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.jqsparse import quant as Q
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.params import JQSparseParams, jqs_row_bytes
from tensorrt_llm.llmapi.llm_args import JetQSparseAttentionConfig, TorchLlmArgs


def test_row_bytes():
    assert jqs_row_bytes(256) == 148 and jqs_row_bytes(128) == 76
    assert 512 / jqs_row_bytes(256) == pytest.approx(3.459, abs=1e-3)


def test_config_defaults_and_lowering(tmp_path):
    table = tmp_path / "t.json"
    table.write_text(json.dumps({"tau": [[0.1, 0.2]], "cap_tok": [[1.0, 0.5]]}))
    cfg = JetQSparseAttentionConfig(budget_file=str(table), rho=0.6)
    p = cfg.to_sparse_params()
    assert isinstance(p, JQSparseParams)
    assert (p.algorithm, p.decode, p.rho, p.union_blocks, p.select_iters) == ("jqsparse", "sparse", 0.6, 0, 16)
    assert p.indices_block_size == 128
    dense = JetQSparseAttentionConfig(decode="dense").to_sparse_params()
    assert dense.decode == "dense" and not dense.sparse_decode
    fixed = JetQSparseAttentionConfig(union_blocks=16).to_sparse_params()
    assert fixed.union_blocks == 16
    # prefill: the trtllm-gen FMHA on the NVFP4 values by default, the Triton native kernel on request;
    # the metadata carries it (it builds the FMHA page plan only when needed)
    assert p.prefill == "fmha" and cfg.to_sparse_metadata_params().prefill == "fmha"
    native = JetQSparseAttentionConfig(decode="dense", prefill="native")
    assert native.to_sparse_params().prefill == "native" and native.to_sparse_metadata_params().prefill == "native"
    # decode kernels: CuTe where it is the faster of the two by default, either on request
    assert p.decode_kernels == "auto"
    for k in ("triton", "cute"):
        assert JetQSparseAttentionConfig(decode="dense", decode_kernels=k).to_sparse_params().decode_kernels == k


def test_validation():
    with pytest.raises(ValueError):
        JetQSparseAttentionConfig().to_sparse_params()  # sparse needs a table or a block budget
    with pytest.raises(Exception):
        JetQSparseAttentionConfig(rho=1.0)
    with pytest.raises(Exception):
        JetQSparseAttentionConfig(union_blocks=-1)
    with pytest.raises(ValueError):
        JQSparseParams(decode="other")
    with pytest.raises(Exception):
        JetQSparseAttentionConfig(decode="dense", prefill="flash")
    with pytest.raises(ValueError):
        JQSparseParams(decode="dense", prefill="other")
    with pytest.raises(Exception):
        JetQSparseAttentionConfig(decode="dense", decode_kernels="cuda")
    with pytest.raises(ValueError):
        JQSparseParams(decode="dense", decode_kernels="other")


def test_union_parsing():
    args = TorchLlmArgs(model="dummy", skip_tokenizer_init=True,
                        sparse_attention_config={"algorithm": "jqsparse", "decode": "dense"})
    assert isinstance(args.sparse_attention_config, JetQSparseAttentionConfig)
    args = TorchLlmArgs(model="dummy", skip_tokenizer_init=True,
                        sparse_attention_config={"algorithm": "jqsparse", "union_frac": 0.05, "union_min": 16})
    p = args.sparse_attention_config.to_sparse_params()
    assert (p.union_frac, p.union_min) == (0.05, 16)


def test_union_frac_config():
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import union_budget

    p = JetQSparseAttentionConfig(union_frac=0.05, union_min=8).to_sparse_params()
    assert (p.union_frac, p.union_min, p.union_blocks, p.budget_file) == (0.05, 8, 0, None)
    assert p.sparse_decode and p.static_budget            # validates without a table
    fixed = JetQSparseAttentionConfig(union_blocks=16).to_sparse_params()
    assert fixed.static_budget and fixed.union_frac == 0.0 and fixed.union_min == 0
    assert not JetQSparseAttentionConfig(decode="dense").to_sparse_params().static_budget
    with pytest.raises(ValueError):                        # fixed and proportional are exclusive
        JetQSparseAttentionConfig(union_blocks=16, union_frac=0.05).to_sparse_params()
    with pytest.raises(ValueError):
        JQSparseParams(union_blocks=4, union_frac=0.1)
    for bad in (dict(union_frac=1.0), dict(union_frac=-0.1), dict(union_min=-1)):
        with pytest.raises(Exception):
            JetQSparseAttentionConfig(**bad)
    with pytest.raises(ValueError):
        JQSparseParams(union_frac=1.5)
    with pytest.raises(ValueError):
        JQSparseParams(union_frac=0.1, union_min=-1)
    # the count arithmetic the kernel, the live check and the tests share (fp32 product, ceil 1e-4 below it)
    assert union_budget(20, union_frac=0.05) == 1 and union_budget(21, union_frac=0.05) == 2
    assert union_budget(20, union_frac=0.05, union_min=16) == 16 and union_budget(8, union_frac=0.05, union_min=16) == 8
    assert union_budget(1000, union_blocks=64) == 64 and union_budget(30, union_blocks=64) == 30
    assert union_budget(1, union_frac=0.0001) == 1


def test_shortlist_omit_config():
    """The adaptive shortlist's knob: off by default, lowered, validated; only the tau / cap rule uses it."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import adaptive_shortlist

    p = JetQSparseAttentionConfig(decode="dense").to_sparse_params()
    assert p.shortlist_omit == 0.0
    p = JetQSparseAttentionConfig(union_frac=0.05, ranking="cen16", shortlist_omit=0.05).to_sparse_params()
    assert (p.shortlist_omit, p.ranking, p.shortlist_min) == (0.05, "cen16", 256) and p.static_budget  # 256 = the default floor (2026-09-26)
    args = TorchLlmArgs(model="dummy", skip_tokenizer_init=True,
                        sparse_attention_config={"algorithm": "jqsparse", "decode": "dense", "shortlist_omit": 0.02})
    assert args.sparse_attention_config.to_sparse_params().shortlist_omit == 0.02
    for bad in (dict(shortlist_omit=1.0), dict(shortlist_omit=-0.1)):
        with pytest.raises(Exception):
            JetQSparseAttentionConfig(decode="dense", **bad)
        with pytest.raises(ValueError):
            JQSparseParams(decode="dense", **bad)
    # the rule applies with the tau / cap rule only (a static budget's shortlist is factor x budget)
    assert adaptive_shortlist(0, 0.0, 0.05) and not adaptive_shortlist(0, 0.0, 0.0)
    assert not adaptive_shortlist(64, 0.0, 0.05) and not adaptive_shortlist(0, 0.05, 0.05)


def test_tail_mass_config():
    """The tail-mass correction's knob: on by default, lowered, validated; applied to two-level tau / cap arms only."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import tail_correction

    assert JetQSparseAttentionConfig(decode="dense").to_sparse_params().tail_mass == "l1bottom"
    p = JetQSparseAttentionConfig(union_frac=0.05, ranking="cen16", tail_mass="none").to_sparse_params()
    assert p.tail_mass == "none"
    args = TorchLlmArgs(model="dummy", skip_tokenizer_init=True,
                        sparse_attention_config={"algorithm": "jqsparse", "decode": "dense", "tail_mass": "none"})
    assert args.sparse_attention_config.to_sparse_params().tail_mass == "none"
    with pytest.raises(Exception):
        JetQSparseAttentionConfig(decode="dense", tail_mass="l1top")
    with pytest.raises(ValueError):
        JQSparseParams(decode="dense", tail_mass="l1top")
    assert tail_correction(0, 0.0, "cen16", "l1bottom") and tail_correction(0, 0.0, "sub4", "l1bottom")
    assert not tail_correction(0, 0.0, "cen16", "none")
    assert not tail_correction(0, 0.0, "exact", "l1bottom")           # the exact scan has no tail
    assert not tail_correction(64, 0.0, "cen16", "l1bottom")          # the top-N rule does not normalise
    assert not tail_correction(0, 0.05, "cen16", "l1bottom")
    with pytest.raises(ValueError):
        tail_correction(0, 0.0, "cen16", "other")


def test_shortlist_blocks_config():
    """The fixed budget's explicit shortlist size: off by default (the factor / floor rule), lowered, validated
    (a fixed budget only, N' >= N); ``shortlist_budget`` honours it and the tau rule ignores it."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import shortlist_budget

    p = JetQSparseAttentionConfig(union_blocks=64, ranking="cen16").to_sparse_params()
    assert p.static_budget and p.budget_file is None and p.shortlist_blocks == 0   # no table needed
    assert (p.union_blocks, p.ranking, p.shortlist_factor, p.shortlist_min) == (64, "cen16", 4.0, 256)
    # the rule: max(ceil(N x factor), floor) -> N = 32 / 64 -> 256, N = 128 -> 512
    assert shortlist_budget(32, 0, 0, 4.0, 0.25, 256) == (256, 0.0, 0)
    assert shortlist_budget(64, 0, 0, 4.0, 0.25, 256) == (256, 0.0, 0)
    assert shortlist_budget(128, 0, 0, 4.0, 0.25, 256) == (512, 0.0, 0)
    # explicit N': replaces the rule (no floor)
    p = JetQSparseAttentionConfig(union_blocks=128, ranking="cen16", shortlist_blocks=256).to_sparse_params()
    assert (p.union_blocks, p.shortlist_blocks) == (128, 256)
    assert shortlist_budget(128, 0, 0, 4.0, 0.25, 256, blocks=256) == (256, 0.0, 0)
    assert shortlist_budget(128, 0, 0, 4.0, 0.25, 256, blocks=128) == (128, 0.0, 0)
    assert shortlist_budget(0, 0.05, 8, 4.0, 0.25, 256, blocks=300) == shortlist_budget(0, 0.05, 8, 4.0, 0.25, 256)
    assert shortlist_budget(0, 0, 0, 4.0, 0.25, 256, blocks=300) == (0, 0.25, 256)   # the tau rule ignores it
    args = TorchLlmArgs(model="dummy", skip_tokenizer_init=True,
                        sparse_attention_config={"algorithm": "jqsparse", "union_blocks": 128, "ranking": "cen16",
                                                 "shortlist_blocks": 256})
    assert args.sparse_attention_config.to_sparse_params().shortlist_blocks == 256
    # validation: >= 0, a fixed budget only, N' >= N
    with pytest.raises(Exception):
        JetQSparseAttentionConfig(union_blocks=64, shortlist_blocks=-1)
    with pytest.raises(ValueError):
        JQSparseParams(union_blocks=64, shortlist_blocks=-1)
    for bad in (dict(union_blocks=64, shortlist_blocks=32), dict(decode="dense", shortlist_blocks=64),
                dict(union_frac=0.05, shortlist_blocks=64)):
        with pytest.raises(ValueError):
            JetQSparseAttentionConfig(**bad).to_sparse_params()
        with pytest.raises(ValueError):
            JQSparseParams(**bad)
    with pytest.raises(ValueError):
        shortlist_budget(64, 0, 0, 4.0, 0.25, 256, blocks=32)


def test_registry_and_hooks():
    from tensorrt_llm._torch.attention.backends.sparse import registry
    from tensorrt_llm._torch.attention.backends.sparse.hooks import _ATTENTION_HOOK_MODULE_PATHS
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse import (JQSparseKVCacheManagerV2,
                                                                          JQSparseMambaHybridCacheManagerV2,
                                                                          JQSparseTrtllmAttention)

    cfg = JetQSparseAttentionConfig(decode="dense")
    assert registry.get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=True, hybrid=True) \
        is JQSparseMambaHybridCacheManagerV2
    assert registry.get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=True, hybrid=False) \
        is JQSparseKVCacheManagerV2
    with pytest.raises(ValueError):
        registry.get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=False, hybrid=False)
    assert registry.get_trtllm_sparse_attn_attention_backend(cfg.to_sparse_params()) is JQSparseTrtllmAttention
    assert _ATTENTION_HOOK_MODULE_PATHS["jqsparse"] == ".jqsparse.module"


@pytest.mark.parametrize("rho", [None, 0.875, 0.6, 0.4, 0.05])
def test_budget_power_map(rho):
    torch.manual_seed(0)
    tau0 = torch.rand(10, 16) * 0.44 + 0.06
    tau, s, r, _ = Q.budget_from_table(tau0, rho)
    if rho is None:
        assert s == pytest.approx(1.0, abs=1e-6) and torch.allclose(tau, tau0, atol=1e-6)
        assert r == pytest.approx(1 - float(tau0.mean()))
    else:
        assert float(tau.double().mean()) == pytest.approx(1 - rho, abs=1e-5)
    assert float(tau.max()) < 1.0
    # the calibrated per-head ORDER is preserved
    o0 = torch.argsort(tau0.flatten())
    assert torch.all(tau.flatten()[o0][1:] >= tau.flatten()[o0][:-1])


def test_budget_unreachable_rho_raises():
    tau0 = torch.full((2, 4), 1e-9)
    tau0[0, 0] = 0.9
    with pytest.raises(ValueError):
        Q.budget_from_table(tau0, 1e-9)
