# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 cache managers for Loki.

Loki adds NO memory to the KV cache (paper Sec. 4.3: "The memory requirement of the KV-cache is the
same as the original attention, with a small overhead of storing the PCA transformation matrix"):
the cache holds the keys rotated into the PCA basis instead of the raw keys. These managers only
expose what the decode kernels index by -- slot-indexed K/V views and the attention pool's
page-index scale -- with the same construction as the Quest and SparQ managers.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, List, Optional, Sequence

import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType

from ..quest.params import attention_layer_ids_from_config
from .params import LokiParams

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import SparseAttentionConfig

_IDENTITY_PAGE_INDEX_EXPANSION = 1
LOKI_TORCH_DTYPES = {DataType.HALF: torch.float16, DataType.BF16: torch.bfloat16}


class LokiPoolMixin:
    """Exposes the paged K/V layout of a V2 cache manager to the Loki kernels."""

    loki_params: LokiParams
    loki_sparse_layer_ids: List[int]

    def _loki_setup(
        self,
        *,
        sparse_attention_config: Optional["SparseAttentionConfig"],
        pretrained_config: Optional[object],
        layer_mask: Optional[Sequence[bool]],
        dtype: DataType,
        tokens_per_block: int,
    ) -> None:
        if sparse_attention_config is None:
            raise ValueError("sparse_attention_config is required for the Loki cache manager")
        params = sparse_attention_config.to_sparse_params(pretrained_config=pretrained_config)
        if not isinstance(params, LokiParams):
            raise ValueError(f"Loki cache manager requires LokiParams, got {type(params).__name__}")
        if dtype not in LOKI_TORCH_DTYPES:
            raise ValueError(f"Loki needs a BF16 or FP16 KV cache, got {dtype}")
        if tokens_per_block & (tokens_per_block - 1) or tokens_per_block < 16:
            raise ValueError(
                f"Loki kernels need a power-of-two tokens_per_block >= 16, got {tokens_per_block}"
            )
        self.loki_params = params
        self._loki_torch_dtype = LOKI_TORCH_DTYPES[dtype]
        attention_ids = list(attention_layer_ids_from_config(pretrained_config))
        if layer_mask is not None:
            masked = [i for i, on in enumerate(layer_mask) if on]
            attention_ids = [i for i in (attention_ids or masked) if i in set(masked)]
        self.loki_sparse_layer_ids = [i for i in attention_ids if i not in params.dense_layer_ids]

    def loki_local_sparse_layer_ids(self) -> List[int]:
        return [i for i in self.loki_sparse_layer_ids if i in self.layer_offsets]

    def get_loki_kv_views(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Slot-indexed ``(K, V)`` views ``[num_slots, num_kv_heads, tokens_per_block, head_dim]``
        (see ``QuestMetaPoolMixin.get_quest_kv_views`` for why not ``get_buffers``)."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

        local = self.layer_offsets[layer_idx]
        hkv = self.num_kv_heads_per_layer[local]
        head_dim = self.head_dim_per_layer[local]
        page_shape = [hkv, self.tokens_per_block, head_dim]
        elem = torch.empty((), dtype=self._loki_torch_dtype).element_size()
        page_stride = self.impl.get_page_stride(local, Role.KEY)
        assert page_stride == math.prod(page_shape) * elem, (
            f"K page stride {page_stride} != {page_shape} x {elem} B for layer {layer_idx}"
        )
        addr_k = self.impl.get_mem_pool_base_address(local, Role.KEY, PageIndexMode.SHARED)
        addr_v = self.impl.get_mem_pool_base_address(local, Role.VALUE, PageIndexMode.SHARED)
        assert addr_v == addr_k + page_stride, "K and V of one layer are expected adjacent in the slot"
        conv = self.impl.get_page_index_converter(local, Role.KEY)
        scale = int(conv.scale)
        assert int(conv.expansion) == _IDENTITY_PAGE_INDEX_EXPANSION
        page_upper = self.impl.get_page_index_upper_bound(local, Role.KEY)
        total = page_upper + int(conv.layer_offset)
        assert total % scale == 0, f"V2 storage inconsistency for K/V of layer {layer_idx}"
        full = convert_to_torch_tensor(
            TensorWrapper(addr_k, self._loki_torch_dtype, [total // scale, scale, *page_shape])
        )
        return full[:, 0], full[:, 1]

    def get_loki_attention_pool_layout(self) -> tuple[int, int]:
        """``(pool_id, page_index_scale)`` shared by every local Loki layer's main-K role."""
        local_ids = self.loki_local_sparse_layer_ids()
        if not local_ids:
            raise RuntimeError("Loki cache manager has no local sparse layer")
        first = self.layer_offsets[local_ids[0]]
        pool_id = self.layer_to_pool_mapping_dict[first]
        if pool_id >= self.num_attention_op_pools:
            raise RuntimeError(
                f"Loki K/V pool {pool_id} is not represented in the attention block table "
                f"({self.num_attention_op_pools} pools)"
            )
        scale = int(self.impl.get_page_index_converter(first, Role.KEY).scale)
        for layer_id in local_ids:
            local = self.layer_offsets[layer_id]
            conv = self.impl.get_page_index_converter(local, Role.KEY)
            if self.layer_to_pool_mapping_dict[local] != pool_id or int(conv.scale) != scale:
                raise RuntimeError(
                    f"Loki local layers do not share one attention page mapping: layer {layer_id}"
                )
            if int(conv.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION:
                raise RuntimeError("Loki does not support expanded V2 page indices")
        if scale <= 0:
            raise RuntimeError(f"invalid V2 page-index scale for Loki: {scale}")
        return pool_id, scale


class LokiMambaHybridCacheManagerV2(LokiPoolMixin, MambaHybridCacheManagerV2):
    """Hybrid Mamba / linear-attention manager serving Loki on the attention layers."""

    def __init__(
        self,
        *args,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config: Optional[object] = None,
        layer_mask: Optional[List[bool]] = None,
        **kwargs,
    ) -> None:
        if layer_mask is None:
            raise ValueError("Loki hybrid cache allocation requires the full-attention layer mask")
        self._loki_setup(
            sparse_attention_config=sparse_attention_config,
            pretrained_config=pretrained_config,
            layer_mask=layer_mask,
            dtype=kwargs.get("dtype", DataType.HALF),
            tokens_per_block=kwargs["tokens_per_block"],
        )
        super().__init__(*args, layer_mask=layer_mask, **kwargs)


class LokiKVCacheManagerV2(LokiPoolMixin, KVCacheManagerV2):
    """Dense-model V2 manager serving Loki on every sparse attention layer."""

    def __init__(
        self,
        *args,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config: Optional[object] = None,
        layer_mask: Optional[List[bool]] = None,
        **kwargs,
    ) -> None:
        self._loki_setup(
            sparse_attention_config=sparse_attention_config,
            pretrained_config=pretrained_config,
            layer_mask=layer_mask,
            dtype=kwargs.get("dtype", DataType.HALF),
            tokens_per_block=kwargs["tokens_per_block"],
        )
        super().__init__(*args, layer_mask=layer_mask, **kwargs)


__all__ = ["LokiKVCacheManagerV2", "LokiMambaHybridCacheManagerV2", "LokiPoolMixin"]
