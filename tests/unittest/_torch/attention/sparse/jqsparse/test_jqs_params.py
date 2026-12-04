# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse config, its lowering, the registry wiring and the budget map (no GPU needed)."""

import json
from types import SimpleNamespace

import pytest
import torch
from pydantic import ValidationError

from tensorrt_llm._torch.attention.backends.sparse.jqsparse import quant as Q
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.cache_manager import (
    attention_layer_ids_from_config,
    check_served_params,
)
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.params import (
    JQSparseParams,
    jqs_row_bytes,
)
from tensorrt_llm.llmapi.llm_args import JetQSparseAttentionConfig, KvCacheConfig, TorchLlmArgs

pytestmark = pytest.mark.cpu_only


def _args(sparse, **kv) -> TorchLlmArgs:
    kv = {"tokens_per_block": 128, **kv}
    return TorchLlmArgs(
        model="dummy",
        skip_tokenizer_init=True,
        kv_cache_config=KvCacheConfig(**kv),
        sparse_attention_config=sparse,
    )


def test_row_bytes():
    assert jqs_row_bytes(256) == 148 and jqs_row_bytes(128) == 76
    assert 512 / jqs_row_bytes(256) == pytest.approx(3.459, abs=1e-3)


def test_lowering(tmp_path):
    table = tmp_path / "budget.json"
    table.write_text(json.dumps({"tau": [[0.1, 0.2]], "cap_tok": [[1.0, 0.5]]}))
    p = JetQSparseAttentionConfig(budget_file=str(table), rho=0.6).to_sparse_params()
    assert isinstance(p, JQSparseParams)
    assert (p.algorithm, p.decode, p.rho, p.union_blocks, p.select_iters) == (
        "jqsparse",
        "sparse",
        0.6,
        0,
        16,
    )
    assert p.sparse_decode and not p.static_budget and p.indices_block_size == 128
    fixed = JetQSparseAttentionConfig(union_blocks=64).to_sparse_params()
    assert fixed.union_blocks == 64 and fixed.static_budget and fixed.budget_file is None
    frac = JetQSparseAttentionConfig(union_frac=0.05, union_min=16).to_sparse_params()
    assert (frac.union_frac, frac.union_min, frac.union_blocks) == (
        0.05,
        16,
        0,
    ) and frac.static_budget
    dense = JetQSparseAttentionConfig(decode="dense").to_sparse_params()
    assert not dense.sparse_decode and not dense.static_budget
    # the experimental options of the reference implementation stay at their defaults
    assert (
        fixed.ranking,
        fixed.q_precision,
        fixed.scale_search,
        fixed.global_scale,
        fixed.transform_fold,
    ) == ("exact", "nvfp4", "none", "row", False)
    check_served_params(fixed)


def test_lowering_prefill_and_options(tmp_path):
    mean = tmp_path / "mean.pt"
    mean.write_bytes(b"")  # existence is checked at lowering; the content when the layer first runs
    cfg = JetQSparseAttentionConfig(
        union_blocks=64,
        key_mean_file=str(mean),
        bf16_blocks="sink_current",
        prefill="fp8",
        prefill_fp8_tokens=4096,
        decode_kernels="cute",
    )
    p = cfg.to_sparse_params()
    assert (
        p.transform_file,
        p.bf16_blocks,
        p.prefill,
        p.prefill_fp8_mode,
        p.prefill_fp8_tokens,
        p.decode_kernels,
    ) == (str(mean), "sink_current", "fp8", "dual", 4096, "cute")
    assert cfg.to_sparse_metadata_params().prefill == "fp8"
    check_served_params(p)
    for prefill in ("fmha", "native"):
        q = JetQSparseAttentionConfig(decode="dense", prefill=prefill)
        assert (
            q.to_sparse_params().prefill == prefill
            and q.to_sparse_params().prefill_fp8_mode == "convert"
        )
        assert q.to_sparse_metadata_params().prefill == prefill
    with pytest.raises(ValueError):
        JetQSparseAttentionConfig(
            decode="dense", key_mean_file=str(tmp_path / "missing.pt")
        ).to_sparse_params()


@pytest.mark.parametrize(
    "kwargs",
    [
        {},  # decode="sparse" needs a budget
        {"union_blocks": 16, "union_frac": 0.05},
        {"union_blocks": 16, "budget_file": "t.json"},
        {"union_blocks": 16, "rho": 0.5},
        {"decode": "dense", "rho": 0.5},
        {"decode": "dense", "prefill_fp8_tokens": 1024},
        {"decode": "dense", "prefill_fp8_scales": "s.json"},
        {"union_blocks": -1},
        {"union_frac": 1.0},
        {"union_frac": 0.05, "union_min": -1},
        {"decode": "dense", "select_iters": 0},
        {"budget_file": "t.json", "rho": 1.0},
        {"decode": "other"},
        {"decode": "dense", "prefill": "flash"},
        {"decode": "dense", "decode_kernels": "cuda"},
        {"decode": "dense", "bf16_blocks": "sink_window"},
        {"decode": "dense", "ranking": "cen16"},  # not a field of this integration
    ],
)
def test_validation(kwargs):
    with pytest.raises(ValidationError):
        JetQSparseAttentionConfig(**kwargs)


def test_llm_args():
    args = _args({"algorithm": "jqsparse", "decode": "dense"})
    assert isinstance(args.sparse_attention_config, JetQSparseAttentionConfig)
    p = _args(
        {"algorithm": "jqsparse", "union_frac": 0.05, "union_min": 16}
    ).sparse_attention_config
    assert (p.union_frac, p.union_min) == (0.05, 16)
    sparse = {"algorithm": "jqsparse", "union_blocks": 64}
    unset = TorchLlmArgs(model="dummy", skip_tokenizer_init=True, sparse_attention_config=sparse)
    assert (
        unset.kv_cache_config.tokens_per_block == 128
    )  # an unset page size defaults to the selection block
    with pytest.raises(ValidationError, match="tokens_per_block=128"):
        _args(sparse, tokens_per_block=32)
    with pytest.raises(ValidationError, match="use_kv_cache_manager_v2"):
        _args(sparse, use_kv_cache_manager_v2=False)
    with pytest.raises(ValidationError, match="pipeline parallelism"):
        TorchLlmArgs(
            model="dummy",
            skip_tokenizer_init=True,
            pipeline_parallel_size=2,
            kv_cache_config=KvCacheConfig(tokens_per_block=128),
            sparse_attention_config={**sparse, "prefill": "fp8"},
        )


@pytest.mark.parametrize(
    "extra,match",
    [
        ({"attn_backend": "FLASHINFER"}, "attn_backend"),
        ({"max_beam_width": 2}, "beam search"),
        (
            {"speculative_config": {"decoding_type": "NGram", "max_draft_len": 2}},
            "speculative_config",
        ),
        ({"cache_transceiver_config": {"backend": "UCX"}}, "disaggregated serving"),
        ({"lora_config": {"max_lora_rank": 8}}, "lora_config"),
        ({"prefill_cuda_graph_backend": "piecewise"}, "prefill CUDA graphs"),
        (
            {
                "kv_connector_config": {
                    "connector_module": "tests.connector",
                    "connector_scheduler_class": "Scheduler",
                    "connector_worker_class": "Worker",
                }
            },
            "kv_connector_config",
        ),
    ],
)
def test_llm_args_unsupported(extra, match):
    with pytest.raises(ValidationError, match=match):
        TorchLlmArgs(
            model="dummy",
            skip_tokenizer_init=True,
            kv_cache_config=KvCacheConfig(tokens_per_block=128),
            sparse_attention_config={"algorithm": "jqsparse", "union_blocks": 64},
            **extra,
        )


@pytest.mark.parametrize(
    "kv,match",
    [
        ({"max_attention_window": [4096]}, "max_attention_window"),
        ({"enable_swa_scratch_reuse": True}, "enable_swa_scratch_reuse"),
    ],
)
def test_llm_args_unsupported_kv_cache(kv, match):
    with pytest.raises(ValidationError, match=match):
        _args({"algorithm": "jqsparse", "union_blocks": 64}, **kv)


def test_llm_args_auto_selects_kv_cache_manager_v2():
    args = _args({"algorithm": "jqsparse", "union_blocks": 64}, use_kv_cache_manager_v2="auto")
    assert args.kv_cache_config.use_kv_cache_manager_v2 is True


def test_backend_applies_rope_before_the_hooks():
    """The cache stores post-RoPE keys: the attention module must apply RoPE itself, not fuse it into the backend."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse import JQSparseTrtllmAttention

    assert JQSparseTrtllmAttention.support_fused_rope() is False


@pytest.mark.parametrize(
    "env,value",
    [
        ("JQS_Q_PRECISION", "full"),
        ("JQS_SCALE_SEARCH", "mse"),
        ("JQS_GLOBAL_SCALE", "tensor"),
        ("JQS_BF16_BLOCKS", "sink"),
        ("JQS_BF16_BLOCKS", "sink_current"),
        ("JQS_BF16_BLOCKS", "none"),
        ("JQS_TRANSFORM_FILE", "none"),
        ("JQS_TRANSFORM_FILE", "<file>"),
    ],
)
def test_experimental_overrides_refused(monkeypatch, tmp_path, env, value):
    """Every ``JQS_*`` option override of the kernel modules is refused, also for a served option and value."""
    mean = tmp_path / "mean.pt"
    mean.write_bytes(b"")
    if value == "<file>":
        other = tmp_path / "other.pt"
        other.write_bytes(b"")
        value = str(other)
    monkeypatch.setenv(env, value)
    p = JetQSparseAttentionConfig(union_blocks=64, key_mean_file=str(mean)).to_sparse_params()
    with pytest.raises(ValueError, match="not supported by this integration"):
        check_served_params(p)


def test_attention_layer_ids_from_config():
    hybrid = SimpleNamespace(hybrid_override_pattern="M-M*-M*", num_hidden_layers=7)
    assert attention_layer_ids_from_config(hybrid) == (3, 6)
    typed = SimpleNamespace(
        layer_types=["linear_attention", "full_attention"] * 2, num_hidden_layers=4
    )
    assert attention_layer_ids_from_config(typed) == (1, 3)
    interval = SimpleNamespace(full_attention_interval=4, num_hidden_layers=8)
    assert attention_layer_ids_from_config(interval) == (3, 7)
    dense = SimpleNamespace(num_hidden_layers=3)
    assert attention_layer_ids_from_config(dense) == (0, 1, 2)
    wrapped = SimpleNamespace(text_config=hybrid)
    assert attention_layer_ids_from_config(wrapped) == (3, 6)
    assert attention_layer_ids_from_config(None) == ()


def test_registry_and_hooks():
    from tensorrt_llm._torch.attention.backends.sparse import registry
    from tensorrt_llm._torch.attention.backends.sparse.hooks import _ATTENTION_HOOK_MODULE_PATHS
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse import (
        JQSparseKVCacheManagerV2,
        JQSparseTrtllmAttention,
        jqs_hybrid_cache_manager,
    )
    from tensorrt_llm._torch.modules.fla.cache_manager import Qwen35HybridCacheManager
    from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager

    cfg = JetQSparseAttentionConfig(decode="dense")
    assert (
        registry.get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=True)
        is JQSparseKVCacheManagerV2
    )
    with pytest.raises(ValueError):
        registry.get_sparse_attn_kv_cache_manager(cfg, use_kv_cache_manager_v2=False)
    for base in (NemotronHybridCacheManager, Qwen35HybridCacheManager):
        cls = registry.get_sparse_attn_kv_cache_manager(
            cfg, use_kv_cache_manager_v2=True, hybrid_base=base
        )
        assert issubclass(cls, base) and cls.__name__ == f"JQSparse{base.__name__}"
        assert jqs_hybrid_cache_manager(base) is cls  # one class per base
    with pytest.raises(ValueError):
        jqs_hybrid_cache_manager(JQSparseKVCacheManagerV2)
    assert (
        registry.get_trtllm_sparse_attn_attention_backend(cfg.to_sparse_params())
        is JQSparseTrtllmAttention
    )
    assert _ATTENTION_HOOK_MODULE_PATHS["jqsparse"] == ".jqsparse.module"


def _route(monkeypatch, *, family=None, model_cls=None, mla=False):
    """The KV cache manager class the executor selects for a stand-in Jet-QSparse model."""
    from tensorrt_llm._torch.pyexecutor import _util

    monkeypatch.setattr(_util, "is_hybrid_linear", lambda config: family is not None)
    monkeypatch.setattr(_util, "resolve_recurrent_kv_cache_manager_cls", lambda config: family)
    monkeypatch.setattr(_util, "declares_recurrent_state", lambda config: family is not None)
    monkeypatch.setattr(_util, "resolve_model_class", lambda config: model_cls)
    monkeypatch.setattr(_util, "is_mla", lambda config: mla)
    monkeypatch.setattr(_util, "is_kimi_linear", lambda config: False)
    monkeypatch.delenv("TLLM_MAMBA_MANAGER_PREFERENCE", raising=False)
    monkeypatch.delenv("TRTLLM_USE_PY_MAMBA", raising=False)
    model_config = SimpleNamespace(
        pretrained_config=SimpleNamespace(architectures=["StandIn"], model_type="stand_in"),
        sparse_attention_config=JetQSparseAttentionConfig(union_blocks=64),
        quant_config=None,
        mapping=None,
        spec_config=None,
        attn_backend="TRTLLM",
        is_encoder_decoder=False,
        get_num_mamba_layers=lambda: 2 if family is not None else 0,
    )
    kv_cache_config = KvCacheConfig(tokens_per_block=128, enable_block_reuse=False)
    return _util.get_kv_cache_manager_cls(model_config, kv_cache_config)


def test_manager_routing(monkeypatch):
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse import JQSparseKVCacheManagerV2
    from tensorrt_llm._torch.modules.fla.cache_manager import Qwen35HybridCacheManager
    from tensorrt_llm._torch.modules.mamba.cache_manager import NemotronHybridCacheManager
    from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
        MambaHybridCacheManagerV2,
    )

    class RequiresV2:
        @staticmethod
        def requires_kv_cache_manager_v2(config):
            return True

    assert _route(monkeypatch) is JQSparseKVCacheManagerV2
    for base in (NemotronHybridCacheManager, Qwen35HybridCacheManager):
        name = f"JQSparse{base.__name__}"
        assert _route(monkeypatch, family=base).__name__ == name
        assert _route(monkeypatch, family=base, model_cls=RequiresV2).__name__ == name
    for cls in (None, RequiresV2):
        with pytest.raises(ValueError, match="does not support hybrid models served by"):
            _route(monkeypatch, family=MambaHybridCacheManagerV2, model_cls=cls)
    with pytest.raises(ValueError, match="MLA models are not supported"):
        _route(monkeypatch, mla=True)


def test_unbounded_windows():
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.cache_manager import JQSPoolMixin

    manager = SimpleNamespace(
        max_attention_window_vec=[None, 256],
        layer_offsets={3: 0, 7: 1},
        max_seq_len=1024,
        jqs_local_sparse_layer_ids=lambda: [3, 7],
    )
    with pytest.raises(ValueError, match="sliding-window attention"):
        JQSPoolMixin._jqs_check_unbounded_windows(manager)
    for windows in ([None, None], [None, 1024], [2048, None]):
        manager.max_attention_window_vec = windows
        JQSPoolMixin._jqs_check_unbounded_windows(manager)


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
    # the calibrated per-head order is preserved
    o0 = torch.argsort(tau0.flatten())
    assert torch.all(tau.flatten()[o0][1:] >= tau.flatten()[o0][:-1])


def test_budget_unreachable_rho_raises():
    tau0 = torch.full((2, 4), 1e-9)
    tau0[0, 0] = 0.9
    with pytest.raises(ValueError):
        Q.budget_from_table(tau0, 1e-9)
