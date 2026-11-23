# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING, Type, Union

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.backends.interface import AttentionBackend
    from tensorrt_llm.llmapi.llm_args import SparseAttentionConfig as LlmSparseAttentionConfig
    from tensorrt_llm.visual_gen.args import SparseAttentionConfig as VisualGenSparseAttentionConfig

    from .params import SparseParams

    SparseAttentionConfig = Union[LlmSparseAttentionConfig, VisualGenSparseAttentionConfig]

# Imports of the concrete backends / cache managers are kept local to each
# function: they pull in ``trtllm`` and ``resource_manager``, which import
# ``interface`` and would otherwise form an import cycle when this package is
# loaded.


def get_sparse_attn_kv_cache_manager(
    sparse_attention_config: "SparseAttentionConfig",
    use_kv_cache_manager_v2: bool = False,
    hybrid: bool = False,
) -> type:
    """``hybrid`` selects the Mamba-hybrid manager family for algorithms that ship both."""
    from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

    from .deepseek_v4 import DeepseekV4CacheManager
    from .dsa import DSACacheManager, DSACacheManagerV2
    from .minimax_m3 import MiniMaxM3KVCacheManagerV2
    from .qsa import QSAMambaHybridCacheManagerV2
    from .rocket import RocketKVCacheManager

    if sparse_attention_config.algorithm == "rocket":
        return RocketKVCacheManager
    elif sparse_attention_config.algorithm == "dsa":
        return DSACacheManagerV2 if use_kv_cache_manager_v2 else DSACacheManager
    elif sparse_attention_config.algorithm == "deepseek_v4":
        return DeepseekV4CacheManager
    elif sparse_attention_config.algorithm in ("skip_softmax", "sparge"):
        return KVCacheManager
    elif sparse_attention_config.algorithm == "quest":
        # Quest keeps the FULL KV cache -- it reduces memory movement, not capacity (paper §3.5,
        # and Sparse Frontier arXiv 2504.17768 §2 classifies it as full-retention). The fused
        # path adds a min/max side buffer that shares the K/V lifecycle, which only V2 can
        # register; the V1 manager serves the eager VANILLA arm, which recomputes bounds from
        # the cache each step and needs no pool.
        import os

        from .quest import QuestKVCacheManagerV2, QuestMambaHybridCacheManagerV2

        if os.environ.get("QUEST_BISECT_PLAIN_MANAGER") == "1":
            # diagnostic only: Quest backend/metadata + plain V2 manager (no side buffer)
            from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
            from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
                MambaHybridCacheManagerV2,
            )

            return MambaHybridCacheManagerV2 if hybrid else KVCacheManagerV2
        if hybrid:
            if not use_kv_cache_manager_v2:
                raise ValueError("Quest on a hybrid Mamba model requires KV cache manager V2")
            return QuestMambaHybridCacheManagerV2
        return QuestKVCacheManagerV2 if use_kv_cache_manager_v2 else KVCacheManager
    elif sparse_attention_config.algorithm == "sparq":
        # SparQ keeps the full KV cache and adds its side buffers (the sequence-contiguous key copy,
        # optional per-page value sums) through V2 extra buffers; there is no V1 path.
        from .sparq import SparQKVCacheManagerV2, SparQMambaHybridCacheManagerV2

        if not use_kv_cache_manager_v2:
            raise ValueError("SparQ requires KV cache manager V2 (use_kv_cache_manager_v2=True)")
        return SparQMambaHybridCacheManagerV2 if hybrid else SparQKVCacheManagerV2
    elif sparse_attention_config.algorithm == "loki":
        # Loki keeps the full KV cache, holding the keys rotated into the PCA basis; the V2
        # managers only expose the paged layout to its decode kernels. There is no V1 path.
        from .loki import LokiKVCacheManagerV2, LokiMambaHybridCacheManagerV2

        if not use_kv_cache_manager_v2:
            raise ValueError("Loki requires KV cache manager V2 (use_kv_cache_manager_v2=True)")
        return LokiMambaHybridCacheManagerV2 if hybrid else LokiKVCacheManagerV2
    elif sparse_attention_config.algorithm == "jqsparse":
        # Jet-QSparse stores the KV cache as packed NVFP4 rows in 128-token pages; the V2 managers
        # size the K/V pages for that layout. There is no V1 path.
        from .jqsparse import JQSparseKVCacheManagerV2, JQSparseMambaHybridCacheManagerV2

        if not use_kv_cache_manager_v2:
            raise ValueError("Jet-QSparse requires KV cache manager V2 (use_kv_cache_manager_v2=True)")
        return JQSparseMambaHybridCacheManagerV2 if hybrid else JQSparseKVCacheManagerV2
    elif sparse_attention_config.algorithm == "minimax_m3":
        return MiniMaxM3KVCacheManagerV2
    elif sparse_attention_config.algorithm == "qsa":
        if not use_kv_cache_manager_v2:
            raise ValueError("QSA sparse attention requires KV cache manager V2")
        return QSAMambaHybridCacheManagerV2
    else:
        raise ValueError(
            f"Unsupported sparse attention algorithm: {sparse_attention_config.algorithm}"
        )


def _resolve_minimax_m3_backend_cls(sparse_params: "SparseParams") -> Type["AttentionBackend"]:
    """Select the MiniMax-M3 sparse backend from the lowered params.

    The Triton reference is the default. When implementation is 'msa' the MSA
    (fmha_sm100) backend is used instead, gated on SM100 availability so an
    unsupported system fails early rather than at kernel launch.
    """
    from .minimax_m3 import MiniMaxM3SparseRuntimeBackend

    if getattr(sparse_params, "implementation", "triton") == "msa":
        from .minimax_m3 import MiniMaxM3MsaSparseAttention
        from .minimax_m3.msa_availability import ensure_msa_available

        ensure_msa_available()
        return MiniMaxM3MsaSparseAttention
    return MiniMaxM3SparseRuntimeBackend


def get_vanilla_sparse_attn_attention_backend(
    sparse_params: "SparseParams",
) -> Type["AttentionBackend"]:
    from .quest import QuestVanillaAttention
    from .rocket import RocketVanillaAttention

    if sparse_params.algorithm == "rocket":
        return RocketVanillaAttention
    elif sparse_params.algorithm == "quest":
        return QuestVanillaAttention
    elif sparse_params.algorithm == "minimax_m3":
        return _resolve_minimax_m3_backend_cls(sparse_params)
    else:
        raise ValueError(
            f"Unsupported sparse attention algorithm in vanilla attention backend: {sparse_params.algorithm}"
        )


def get_trtllm_sparse_attn_attention_backend(
    sparse_params: "SparseParams",
) -> Type["AttentionBackend"]:
    from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention

    from .deepseek_v4 import DeepseekV4TrtllmAttention
    from .dsa import DSATrtllmAttention
    from .qsa import QSATrtllmAttention
    from .quest import QuestTrtllmAttention
    from .rocket import RocketTrtllmAttention

    if sparse_params.algorithm == "rocket":
        return RocketTrtllmAttention
    elif sparse_params.algorithm == "qsa":
        return QSATrtllmAttention
    elif sparse_params.algorithm == "quest":
        import os

        if os.environ.get("QUEST_BISECT_PLAIN_BACKEND") == "1":
            # diagnostic only: Quest cache manager + plain TRTLLM backend/metadata
            return TrtllmAttention
        # Dense-vs-sparse is decided per step by QuestHooks; this class installs the metadata
        # both paths need (unscaled block table, per-row request map, refresh ranges).
        return QuestTrtllmAttention
    elif sparse_params.algorithm == "sparq":
        # Dense-vs-SparQ is decided per step by SparQHooks; this class installs the metadata.
        from .sparq import SparQTrtllmAttention

        return SparQTrtllmAttention
    elif sparse_params.algorithm == "loki":
        # Dense-vs-Loki is decided per step by LokiHooks; this class installs the metadata.
        from .loki import LokiTrtllmAttention

        return LokiTrtllmAttention
    elif sparse_params.algorithm == "jqsparse":
        # Every Jet-QSparse attention call is served by JQSparseHooks; this class installs the metadata.
        from .jqsparse import JQSparseTrtllmAttention

        return JQSparseTrtllmAttention
    elif sparse_params.algorithm == "dsa":
        return DSATrtllmAttention
    elif sparse_params.algorithm == "deepseek_v4":
        return DeepseekV4TrtllmAttention
    elif sparse_params.algorithm in ("skip_softmax", "sparge"):
        return TrtllmAttention
    elif sparse_params.algorithm == "minimax_m3":
        # The MiniMax-M3 sparse algorithm runs in Python through the
        # model-layer override; this backend exists so the standard
        # `create_attention(...)` dispatch in `Attention.__init__`
        # returns an instantiable AttentionBackend under the trtllm
        # attention backend slot.
        return _resolve_minimax_m3_backend_cls(sparse_params)
    else:
        raise ValueError(
            f"Unsupported sparse attention algorithm in trtllm attention backend: {sparse_params.algorithm}"
        )


def get_flashinfer_sparse_attn_attention_backend(
    sparse_params: "SparseParams",
) -> Type["AttentionBackend"]:
    if sparse_params.algorithm == "minimax_m3":
        return _resolve_minimax_m3_backend_cls(sparse_params)
    raise ValueError(
        f"Unsupported sparse attention algorithm in flashinfer attention backend: {sparse_params.algorithm}"
    )
