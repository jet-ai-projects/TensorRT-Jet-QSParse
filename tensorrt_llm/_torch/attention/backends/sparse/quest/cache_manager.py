# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 cache managers that carry Quest's per-page min/max Key bounds as a side buffer.

The bounds are registered through ``_extra_buffers_per_layer`` on every Quest-sparse attention
layer, so they share the K/V allocation, eviction and prefix-reuse lifecycle and are counted by
the engine's own KV sizer. That is what makes the VRAM cost a measurement instead of an
arithmetic identity: at a fixed free-memory fraction the side buffer displaces KV blocks, and
the manager's token capacity reports the displacement directly.

Two concrete classes: :class:`QuestMambaHybridCacheManagerV2` for hybrid Mamba / linear-attention
models (all three production models) and :class:`QuestKVCacheManagerV2` for dense ones. Both are
the shared mixin over the respective V2 base; the mixin precedes the base in the MRO so its
``_extra_buffers_per_layer`` is the one ``_build_base_config`` calls.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Union

import torch

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig
from tensorrt_llm.runtime.kv_cache_manager_v2._config import DataRole

from .constants import QUEST_META_ROLE, QUEST_TORCH_DTYPES
from .params import QuestParams, attention_layer_ids_from_config

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import SparseAttentionConfig

_IDENTITY_PAGE_INDEX_EXPANSION = 1


class QuestMetaPoolMixin:
    """Registers and exposes the Quest min/max side buffer on a V2 cache manager."""

    quest_params: QuestParams
    quest_sparse_layer_ids: List[int]

    def _quest_setup(
        self,
        *,
        sparse_attention_config: Optional["SparseAttentionConfig"],
        pretrained_config: Optional[object],
        layer_mask: Optional[Sequence[bool]],
        num_kv_heads: Union[int, Sequence[Optional[int]]],
        head_dim: Union[int, Sequence[int]],
        dtype: DataType,
        tokens_per_block: int,
        tp_size: int,
    ) -> None:
        """Resolve the Quest geometry BEFORE the base constructor builds the pool config."""
        if sparse_attention_config is None:
            raise ValueError("sparse_attention_config is required for the Quest cache manager")
        params = sparse_attention_config.to_sparse_params(pretrained_config=pretrained_config)
        if not isinstance(params, QuestParams):
            raise ValueError(
                f"Quest cache manager requires QuestParams, got {type(params).__name__}"
            )
        if params.physical_block_size != tokens_per_block:
            raise ValueError(
                f"Quest physical_block_size ({params.physical_block_size}) must equal "
                f"kv_cache_config.tokens_per_block ({tokens_per_block}): the fused decode kernel "
                "fetches whole cache blocks and the scorer ranks physical blocks"
            )
        if dtype not in QUEST_TORCH_DTYPES:
            raise ValueError(f"Quest metadata needs a BF16 or FP16 KV cache, got {dtype}")
        self.quest_params = params
        self._quest_torch_dtype = QUEST_TORCH_DTYPES[dtype]
        self._quest_tokens_per_block = int(tokens_per_block)

        attention_ids = list(attention_layer_ids_from_config(pretrained_config))
        if layer_mask is not None:
            # the executor's full-attention mask is authoritative for which layers hold KV
            masked = [i for i, on in enumerate(layer_mask) if on]
            attention_ids = [i for i in (attention_ids or masked) if i in set(masked)]
        self.quest_sparse_layer_ids = [i for i in attention_ids if i not in params.dense_layer_ids]
        # Per-rank head geometry is NOT recomputed here. The base manager sets
        # num_kv_heads_per_layer / head_dim_per_layer before it calls _build_base_config (and so
        # before _extra_buffers_per_layer), and it alone knows the rank's true share: under
        # attention-DP every rank holds ALL KV heads, so ceil(kv_heads / tp_size) sized the side
        # buffer at 1 head where the K view had 2 (first stage-3 cell, 2026-09-21).

    # ------------------------------------------------------------------------ registration --
    def quest_local_sparse_layer_ids(self) -> List[int]:
        """Global ids of the Quest-sparse attention layers this PP rank owns."""
        return [i for i in self.quest_sparse_layer_ids if i in self.layer_offsets]

    def quest_meta_page_shape(self, layer_idx: int) -> List[int]:
        """``[num_kv_heads, 2, logical_per_block, head_dim]`` -- one block's bounds, per rank."""
        lpb = self._quest_tokens_per_block // self.quest_params.logical_page_size
        local = self.layer_offsets[layer_idx]
        return [
            int(self.num_kv_heads_per_layer[local]),
            2,
            lpb,
            int(self.head_dim_per_layer[local]),
        ]

    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> Dict[int, List[BufferConfig]]:
        elem = torch.empty((), dtype=self._quest_torch_dtype).element_size()
        result: Dict[int, List[BufferConfig]] = {}
        for layer_id in self.quest_local_sparse_layer_ids():
            shape = self.quest_meta_page_shape(layer_id)
            if shape[0] <= 0:
                continue
            size = math.prod(shape) * elem  # bytes per BLOCK, as the base's own buffers
            result[self.layer_offsets[layer_id]] = [BufferConfig(role=QUEST_META_ROLE, size=size)]
        return result

    def get_disagg_role_mapper_kinds(self) -> Dict[DataRole, MapperKind]:
        # the bounds are head-sharded like K, so they transfer like K (INDEXED), not replicated
        return {**super().get_disagg_role_mapper_kinds(), QUEST_META_ROLE: MapperKind.INDEXED}

    # ------------------------------------------------------------------------------- views --
    def get_quest_meta_buffer(self, layer_idx: int) -> Optional[torch.Tensor]:
        """``[num_pages, num_kv_heads, 2, logical_per_block, head_dim]`` view over the pool, or
        ``None`` for a layer without the buffer (dense layer, non-local layer).

        Same construction as ``KVCacheManagerV2.get_index_k_buffer``: a zero-copy view whose
        page axis is indexed by the SAME lifecycle slot ids as the K/V views, including the
        coalesced-pool case where the per-page stride is ``scale`` buffers wide.
        """
        if layer_idx not in self.layer_offsets or layer_idx not in self.quest_sparse_layer_ids:
            return None
        local = self.layer_offsets[layer_idx]
        try:
            addr = self.impl.get_mem_pool_base_address(local, QUEST_META_ROLE)
        except (KeyError, IndexError):
            return None
        page_stride = self.impl.get_page_stride(local, QUEST_META_ROLE)
        page_upper = self.impl.get_page_index_upper_bound(local, QUEST_META_ROLE)
        converter = self.impl.get_page_index_converter(local, QUEST_META_ROLE)
        page_shape = self.quest_meta_page_shape(layer_idx)
        elem = torch.empty((), dtype=self._quest_torch_dtype).element_size()
        expected = math.prod(page_shape) * elem
        assert page_stride == expected, (
            f"Quest metadata page stride mismatch for layer {layer_idx}: V2 reports "
            f"{page_stride}, registered {expected}"
        )
        scale = int(converter.scale)
        total = page_upper + int(converter.layer_offset)
        assert total % scale == 0, (
            f"V2 storage inconsistency for Quest metadata of layer {layer_idx}"
        )
        if scale == 1:
            return convert_to_torch_tensor(
                TensorWrapper(addr, self._quest_torch_dtype, [page_upper, *page_shape])
            )
        full = convert_to_torch_tensor(
            TensorWrapper(addr, self._quest_torch_dtype, [total // scale, scale, *page_shape])
        )
        return full[:, 0]

    def get_quest_kv_views(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Slot-indexed ``(K, V)`` views over this layer's paged cache, each
        ``[num_slots, num_kv_heads, tokens_per_block, head_dim]``.

        NOT ``get_buffers()``. That view is ``kv_factor`` pages per row, which is only the slot
        stride when a pool holds a single layer. V2 coalesces every layer of a layer group into
        one slot (``PageIndexMode.SHARED``: "index list shared across layers; base pointer is
        per-layer"), so the attention op addresses page ``slot * scale`` from the per-layer base
        with ``scale`` = buffers per slot (2 x layers here). Indexing the ``get_buffers`` view by
        raw slot ids then lands ``scale / 2`` x too early -- on other slots' pages, or unallocated
        (zeroed) memory -- while staying perfectly self-consistent for anything the caller both
        writes and reads through it. That is how the first engine smoke produced garbage from the
        first sparse step with every unit test and self-referential check green (2026-09-21).
        Same construction as ``KVCacheManagerV2.get_index_k_buffer`` for a coalesced pool.
        """
        from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

        local = self.layer_offsets[layer_idx]
        hkv = self.num_kv_heads_per_layer[local]
        head_dim = self.head_dim_per_layer[local]
        page_shape = [hkv, self.tokens_per_block, head_dim]
        elem = torch.empty((), dtype=self._quest_torch_dtype).element_size()
        page_stride = self.impl.get_page_stride(local, Role.KEY)
        assert page_stride == math.prod(page_shape) * elem, (
            f"K page stride {page_stride} != {page_shape} x {elem} B for layer {layer_idx}"
        )
        addr_k = self.impl.get_mem_pool_base_address(local, Role.KEY, PageIndexMode.SHARED)
        addr_v = self.impl.get_mem_pool_base_address(local, Role.VALUE, PageIndexMode.SHARED)
        assert addr_v == addr_k + page_stride, (
            "K and V of one layer are expected adjacent in the slot"
        )
        conv = self.impl.get_page_index_converter(local, Role.KEY)
        scale = int(conv.scale)
        assert int(conv.expansion) == _IDENTITY_PAGE_INDEX_EXPANSION
        page_upper = self.impl.get_page_index_upper_bound(local, Role.KEY)
        total = page_upper + int(conv.layer_offset)
        assert total % scale == 0, f"V2 storage inconsistency for K/V of layer {layer_idx}"
        num_slots = total // scale
        full = convert_to_torch_tensor(
            TensorWrapper(addr_k, self._quest_torch_dtype, [num_slots, scale, *page_shape])
        )
        return full[:, 0], full[:, 1]

    def get_quest_attention_pool_layout(self) -> tuple[int, int]:
        """``(pool_id, page_index_scale)`` shared by every local Quest layer's main-K role.

        One graph-stable block table serves all local sparse layers, so they must resolve
        lifecycle slots through the same attention pool and converter (as QSA requires).
        """
        local_ids = self.quest_local_sparse_layer_ids()
        if not local_ids:
            raise RuntimeError("Quest cache manager has no local sparse layer")
        first = self.layer_offsets[local_ids[0]]
        pool_id = self.layer_to_pool_mapping_dict[first]
        if pool_id >= self.num_attention_op_pools:
            raise RuntimeError(
                f"Quest K/V pool {pool_id} is not represented in the attention block table "
                f"({self.num_attention_op_pools} pools)"
            )
        scale = int(self.impl.get_page_index_converter(first, Role.KEY).scale)
        for layer_id in local_ids:
            local = self.layer_offsets[layer_id]
            conv = self.impl.get_page_index_converter(local, Role.KEY)
            if self.layer_to_pool_mapping_dict[local] != pool_id or int(conv.scale) != scale:
                raise RuntimeError(
                    f"Quest local layers do not share one attention page mapping: layer "
                    f"{layer_id} uses pool/scale {self.layer_to_pool_mapping_dict[local]}/"
                    f"{int(conv.scale)}, expected {pool_id}/{scale}"
                )
            if int(conv.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION:
                raise RuntimeError("Quest does not support expanded V2 page indices")
        if scale <= 0:
            raise RuntimeError(f"invalid V2 page-index scale for Quest: {scale}")
        return pool_id, scale


def _tp_size(mapping: object) -> int:
    return int(getattr(mapping, "tp_size", 1) or 1)


class QuestMambaHybridCacheManagerV2(QuestMetaPoolMixin, MambaHybridCacheManagerV2):
    """Hybrid Mamba / linear-attention manager with the Quest side buffer on attention layers."""

    def __init__(
        self,
        *args,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config: Optional[object] = None,
        layer_mask: Optional[List[bool]] = None,
        **kwargs,
    ) -> None:
        if layer_mask is None:
            raise ValueError("Quest hybrid cache allocation requires the full-attention layer mask")
        self._quest_setup(
            sparse_attention_config=sparse_attention_config,
            pretrained_config=pretrained_config,
            layer_mask=layer_mask,
            num_kv_heads=kwargs["num_kv_heads"],
            head_dim=kwargs["head_dim"],
            dtype=kwargs.get("dtype", DataType.HALF),
            tokens_per_block=kwargs["tokens_per_block"],
            tp_size=_tp_size(kwargs.get("mapping")),
        )
        super().__init__(*args, layer_mask=layer_mask, **kwargs)


class QuestKVCacheManagerV2(QuestMetaPoolMixin, KVCacheManagerV2):
    """Dense-model V2 manager with the Quest side buffer on every non-dense attention layer."""

    def __init__(
        self,
        *args,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config: Optional[object] = None,
        layer_mask: Optional[List[bool]] = None,
        **kwargs,
    ) -> None:
        self._quest_setup(
            sparse_attention_config=sparse_attention_config,
            pretrained_config=pretrained_config,
            layer_mask=layer_mask,
            num_kv_heads=kwargs["num_kv_heads"],
            head_dim=kwargs["head_dim"],
            dtype=kwargs.get("dtype", DataType.HALF),
            tokens_per_block=kwargs["tokens_per_block"],
            tp_size=_tp_size(kwargs.get("mapping")),
        )
        super().__init__(*args, layer_mask=layer_mask, **kwargs)


__all__ = ["QuestKVCacheManagerV2", "QuestMambaHybridCacheManagerV2", "QuestMetaPoolMixin"]
