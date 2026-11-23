# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 cache managers carrying SparQ's side buffers.

Per SparQ attention layer and KV page (``tokens_per_block`` tokens):

* key copy -- the page's keys again, laid out ``[num_kv_heads, head_dim, tokens_per_block]``
  (sequence-contiguous), so step 1 reads ``r`` rows of ``tokens_per_block`` contiguous elements
  instead of touching every key row. This is the paper's "store K twice" (Sec. 5, App. E), the
  default of sparq-gpt-fast, and costs one extra K per token: +50% KV bytes on the attention layers.
* value sums -- float32 ``[num_kv_heads, head_dim]`` sum of the page's values, only when mean-value
  reallocation is on (the paper leaves it off for GQA models; every model of the study is GQA).

Both live in one ``sparq_aux`` role per layer (``constants.py``: why one role, and why never exactly
the size of a K page), registered through ``_extra_buffers_per_layer`` like Quest's bounds, so they share the K/V
allocation, eviction and reuse lifecycle and are counted by the engine's KV sizer: at a fixed memory
fraction the extra keys displace KV blocks, and the manager's token capacity reports it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import torch

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig
from tensorrt_llm.runtime.kv_cache_manager_v2._config import DataRole

from ..quest.params import attention_layer_ids_from_config
from .constants import SPARQ_AUX_ROLE, SPARQ_AUX_TAG_BYTES, SPARQ_TORCH_DTYPES
from .params import SparQParams

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import SparseAttentionConfig

_IDENTITY_PAGE_INDEX_EXPANSION = 1


def _num_attention_heads(pretrained_config: Optional[object]) -> Optional[int]:
    if pretrained_config is None:
        return None
    inner = getattr(pretrained_config, "text_config", None)
    if inner is not None and getattr(pretrained_config, "num_attention_heads", None) is None:
        pretrained_config = inner
    n = getattr(pretrained_config, "num_attention_heads", None)
    return int(n) if n else None


class SparQPoolMixin:
    """Registers and exposes the SparQ side buffers on a V2 cache manager."""

    sparq_params: SparQParams
    sparq_sparse_layer_ids: List[int]

    def _sparq_setup(
        self,
        *,
        sparse_attention_config: Optional["SparseAttentionConfig"],
        pretrained_config: Optional[object],
        layer_mask: Optional[Sequence[bool]],
        num_kv_heads,
        dtype: DataType,
        tokens_per_block: int,
    ) -> None:
        """Resolve the SparQ geometry BEFORE the base constructor builds the pool config."""
        if sparse_attention_config is None:
            raise ValueError("sparse_attention_config is required for the SparQ cache manager")
        params = sparse_attention_config.to_sparse_params(pretrained_config=pretrained_config)
        if not isinstance(params, SparQParams):
            raise ValueError(f"SparQ cache manager requires SparQParams, got {type(params).__name__}")
        if dtype not in SPARQ_TORCH_DTYPES:
            raise ValueError(f"SparQ needs a BF16 or FP16 KV cache, got {dtype}")
        if tokens_per_block & (tokens_per_block - 1) or tokens_per_block < 16:
            raise ValueError(
                f"SparQ kernels need a power-of-two tokens_per_block >= 16, got {tokens_per_block}"
            )
        self.sparq_params = params
        self._sparq_torch_dtype = SPARQ_TORCH_DTYPES[dtype]
        self._sparq_tokens_per_block = int(tokens_per_block)
        kv0 = num_kv_heads if isinstance(num_kv_heads, int) else next(
            (int(x) for x in num_kv_heads if x), 0
        )
        heads = _num_attention_heads(pretrained_config)
        self.sparq_reallocation = params.uses_reallocation(heads or kv0, kv0) if kv0 else False
        attention_ids = list(attention_layer_ids_from_config(pretrained_config))
        if layer_mask is not None:
            masked = [i for i, on in enumerate(layer_mask) if on]
            attention_ids = [i for i in (attention_ids or masked) if i in set(masked)]
        self.sparq_sparse_layer_ids = [i for i in attention_ids if i not in params.dense_layer_ids]

    # ------------------------------------------------------------------------ registration --
    def sparq_local_sparse_layer_ids(self) -> List[int]:
        return [i for i in self.sparq_sparse_layer_ids if i in self.layer_offsets]

    def _sparq_geometry(self, layer_idx: int) -> tuple[int, int]:
        local = self.layer_offsets[layer_idx]
        return int(self.num_kv_heads_per_layer[local]), int(self.head_dim_per_layer[local])

    def _sparq_aux_layout(self, layer_idx: int) -> tuple[int, int, int]:
        """``(key-copy bytes, value-sum bytes, total bytes)`` of one page of ``layer_idx``'s aux buffer."""
        hkv, d = self._sparq_geometry(layer_idx)
        elem = torch.empty((), dtype=self._sparq_torch_dtype).element_size()
        kt = hkv * d * self._sparq_tokens_per_block * elem if self.sparq_params.k_layout == "twice" else 0
        vs = hkv * d * 4 if self.sparq_reallocation else 0
        total = kt + vs
        if total and vs == 0:
            total += SPARQ_AUX_TAG_BYTES
        return kt, vs, total

    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> Dict[int, List[BufferConfig]]:
        assert tokens_per_block == self._sparq_tokens_per_block
        result: Dict[int, List[BufferConfig]] = {}
        for layer_id in self.sparq_local_sparse_layer_ids():
            hkv, _ = self._sparq_geometry(layer_id)
            if hkv <= 0:
                continue
            _, _, total = self._sparq_aux_layout(layer_id)
            if total:
                result[self.layer_offsets[layer_id]] = [BufferConfig(role=SPARQ_AUX_ROLE, size=total)]
        return result

    def get_disagg_role_mapper_kinds(self) -> Dict[DataRole, MapperKind]:
        return {**super().get_disagg_role_mapper_kinds(), SPARQ_AUX_ROLE: MapperKind.INDEXED}

    # ------------------------------------------------------------------------------- views --
    def _sparq_aux_view(
        self, layer_idx: int, dtype: torch.dtype, offset_bytes: int, page_shape: List[int]
    ) -> Optional[torch.Tensor]:
        """``[num_pages, *page_shape]`` view of one region of ``layer_idx``'s aux pages, page axis
        indexed by the same lifecycle slot ids as the K/V views (as ``get_quest_meta_buffer``)."""
        if layer_idx not in self.layer_offsets or layer_idx not in self.sparq_sparse_layer_ids:
            return None
        local = self.layer_offsets[layer_idx]
        try:
            addr = self.impl.get_mem_pool_base_address(local, SPARQ_AUX_ROLE)
        except (KeyError, IndexError):
            return None
        _, _, aux = self._sparq_aux_layout(layer_idx)
        page_stride = self.impl.get_page_stride(local, SPARQ_AUX_ROLE)
        assert page_stride == aux, (
            f"SparQ aux page stride mismatch for layer {layer_idx}: V2 reports {page_stride}, "
            f"registered {aux}"
        )
        page_upper = self.impl.get_page_index_upper_bound(local, SPARQ_AUX_ROLE)
        converter = self.impl.get_page_index_converter(local, SPARQ_AUX_ROLE)
        scale = int(converter.scale)
        total = page_upper + int(converter.layer_offset)
        assert total % scale == 0, f"V2 storage inconsistency for SparQ aux of layer {layer_idx}"
        num_slots = total // scale
        elem = torch.empty((), dtype=dtype).element_size()
        slot_bytes = scale * aux
        assert slot_bytes % elem == 0 and offset_bytes % elem == 0
        flat = convert_to_torch_tensor(TensorWrapper(addr, dtype, [num_slots * slot_bytes // elem]))
        strides, acc = [], 1
        for n in reversed(page_shape):
            strides.append(acc)
            acc *= n
        return flat.as_strided(
            (num_slots, *page_shape), (slot_bytes // elem, *reversed(strides)), offset_bytes // elem
        )

    def get_sparq_kt_buffer(self, layer_idx: int) -> Optional[torch.Tensor]:
        """``[num_pages, num_kv_heads, head_dim, tokens_per_block]`` or ``None``."""
        if self.sparq_params.k_layout != "twice" or layer_idx not in self.layer_offsets:
            return None
        hkv, d = self._sparq_geometry(layer_idx)
        return self._sparq_aux_view(
            layer_idx, self._sparq_torch_dtype, 0, [hkv, d, self._sparq_tokens_per_block]
        )

    def get_sparq_vsum_buffer(self, layer_idx: int) -> Optional[torch.Tensor]:
        """``[num_pages, num_kv_heads, head_dim]`` float32 or ``None``."""
        if not self.sparq_reallocation or layer_idx not in self.layer_offsets:
            return None
        hkv, d = self._sparq_geometry(layer_idx)
        kt_bytes, _, _ = self._sparq_aux_layout(layer_idx)
        return self._sparq_aux_view(layer_idx, torch.float32, kt_bytes, [hkv, d])

    def get_sparq_kv_views(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Slot-indexed ``(K, V)`` views ``[num_slots, num_kv_heads, tokens_per_block, head_dim]``
        (see ``QuestMetaPoolMixin.get_quest_kv_views`` for why not ``get_buffers``)."""
        from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

        local = self.layer_offsets[layer_idx]
        hkv = self.num_kv_heads_per_layer[local]
        head_dim = self.head_dim_per_layer[local]
        page_shape = [hkv, self.tokens_per_block, head_dim]
        elem = torch.empty((), dtype=self._sparq_torch_dtype).element_size()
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
            TensorWrapper(addr_k, self._sparq_torch_dtype, [total // scale, scale, *page_shape])
        )
        return full[:, 0], full[:, 1]

    def get_sparq_attention_pool_layout(self) -> tuple[int, int]:
        """``(pool_id, page_index_scale)`` shared by every local SparQ layer's main-K role."""
        local_ids = self.sparq_local_sparse_layer_ids()
        if not local_ids:
            raise RuntimeError("SparQ cache manager has no local sparse layer")
        first = self.layer_offsets[local_ids[0]]
        pool_id = self.layer_to_pool_mapping_dict[first]
        if pool_id >= self.num_attention_op_pools:
            raise RuntimeError(
                f"SparQ K/V pool {pool_id} is not represented in the attention block table "
                f"({self.num_attention_op_pools} pools)"
            )
        scale = int(self.impl.get_page_index_converter(first, Role.KEY).scale)
        for layer_id in local_ids:
            local = self.layer_offsets[layer_id]
            conv = self.impl.get_page_index_converter(local, Role.KEY)
            if self.layer_to_pool_mapping_dict[local] != pool_id or int(conv.scale) != scale:
                raise RuntimeError(
                    f"SparQ local layers do not share one attention page mapping: layer {layer_id}"
                )
            if int(conv.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION:
                raise RuntimeError("SparQ does not support expanded V2 page indices")
        if scale <= 0:
            raise RuntimeError(f"invalid V2 page-index scale for SparQ: {scale}")
        return pool_id, scale


class SparQMambaHybridCacheManagerV2(SparQPoolMixin, MambaHybridCacheManagerV2):
    """Hybrid Mamba / linear-attention manager with the SparQ side buffers on attention layers."""

    def __init__(
        self,
        *args,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config: Optional[object] = None,
        layer_mask: Optional[List[bool]] = None,
        **kwargs,
    ) -> None:
        if layer_mask is None:
            raise ValueError("SparQ hybrid cache allocation requires the full-attention layer mask")
        self._sparq_setup(
            sparse_attention_config=sparse_attention_config,
            pretrained_config=pretrained_config,
            layer_mask=layer_mask,
            num_kv_heads=kwargs["num_kv_heads"],
            dtype=kwargs.get("dtype", DataType.HALF),
            tokens_per_block=kwargs["tokens_per_block"],
        )
        super().__init__(*args, layer_mask=layer_mask, **kwargs)


class SparQKVCacheManagerV2(SparQPoolMixin, KVCacheManagerV2):
    """Dense-model V2 manager with the SparQ side buffers on every sparse attention layer."""

    def __init__(
        self,
        *args,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config: Optional[object] = None,
        layer_mask: Optional[List[bool]] = None,
        **kwargs,
    ) -> None:
        self._sparq_setup(
            sparse_attention_config=sparse_attention_config,
            pretrained_config=pretrained_config,
            layer_mask=layer_mask,
            num_kv_heads=kwargs["num_kv_heads"],
            dtype=kwargs.get("dtype", DataType.HALF),
            tokens_per_block=kwargs["tokens_per_block"],
        )
        super().__init__(*args, layer_mask=layer_mask, **kwargs)


__all__ = ["SparQKVCacheManagerV2", "SparQMambaHybridCacheManagerV2", "SparQPoolMixin"]
