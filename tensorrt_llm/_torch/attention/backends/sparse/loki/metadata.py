# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention metadata for the Loki decode path.

Extends the TRT-LLM metadata with the graph-stable device tensors the Loki kernels index by -- the
same contract as ``QuestAttentionMetadata`` / ``SparQAttentionMetadata``: an UNSCALED block table
(raw V2 slot ids), and a per-token request index, position and kv length. Everything is refilled in
``prepare()`` / ``on_update_kv_lens`` outside the CUDA graph, into buffers whose addresses the
captured kernels read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

from ..qsa.kernels import triton_qsa_decode_token_mapping, triton_qsa_unscale_block_table
from .cache_manager import LokiPoolMixin
from .params import LokiMetadataParams


@dataclass(init=False)
class LokiAttentionMetadata(TrtllmAttentionMetadata):
    """TRT-LLM metadata plus the graph-stable Loki page and row mappings."""

    sparse_metadata_params: Optional[LokiMetadataParams] = None
    loki_has_local_layers: bool = field(init=False, default=False, repr=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        sparse_attention_config = kwargs.pop("sparse_attention_config", None)
        if kwargs.get("sparse_metadata_params") is None and sparse_attention_config is not None:
            kwargs["sparse_metadata_params"] = sparse_attention_config.to_sparse_metadata_params()
        super().__init__(*args, **kwargs)

    def __post_init__(self) -> None:
        super().__post_init__()
        manager = self.kv_cache_manager
        if manager is None:
            return
        if not isinstance(manager, LokiPoolMixin):
            raise TypeError(
                "Loki attention requires a Loki KV cache manager (set "
                "kv_cache_config.use_kv_cache_manager_v2=True); got "
                f"{type(manager).__name__}"
            )
        self.loki_has_local_layers = bool(manager.loki_local_sparse_layer_ids())
        if not self.loki_has_local_layers:
            return
        capture_graph = self.is_cuda_graph
        buffers = self.cuda_graph_buffers
        self._loki_pool_id, self._loki_page_scale = manager.get_loki_attention_pool_layout()

        def empty(shape, name, dtype):
            return self.get_empty(buffers, shape, cache_name=name, dtype=dtype, capture_graph=capture_graph)

        self.loki_block_table = empty(
            (self.max_num_sequences, manager.max_blocks_per_seq), "loki_block_table", torch.int32
        )
        self.loki_req_idx = empty((self.max_num_tokens,), "loki_req_idx", torch.int32)
        self.loki_positions = empty((self.max_num_tokens,), "loki_positions", torch.int64)
        self.loki_kv_lens_per_token = empty((self.max_num_tokens,), "loki_kv_lens_per_token", torch.int32)
        self._loki_scratch = empty((self.max_num_tokens,), "loki_scratch", torch.int32)
        self._loki_cu_seq_lens = empty((self.max_num_sequences + 1,), "loki_cu_seq_lens", torch.int64)
        self._loki_cu_seq_lens.zero_()
        self._loki_token_arange = empty((self.max_num_tokens,), "loki_token_arange", torch.int64)
        self._loki_token_arange.copy_(
            torch.arange(self.max_num_tokens, device=self._loki_token_arange.device, dtype=torch.int64)
        )

    # ------------------------------------------------------------------ per-step refresh --
    def _refresh_loki_block_table(self) -> None:
        num_seqs = self.num_seqs
        if num_seqs <= 0:
            return
        from ..quest.constants import QUEST_KEY_ROLE_INDEX

        scaled = self.kv_cache_block_offsets[self._loki_pool_id, :num_seqs, QUEST_KEY_ROLE_INDEX, :]
        triton_qsa_unscale_block_table(
            scaled_block_table=scaled,
            block_table=self.loki_block_table[:num_seqs],
            page_index_scale=self._loki_page_scale,
        )

    def _refresh_loki_token_mapping(self) -> None:
        num_seqs, num_tokens = self.num_seqs, self.num_tokens
        if num_seqs <= 0 or num_tokens <= 0:
            return
        kv_lens = self.kv_lens_cuda_runtime[:num_seqs]
        seq_lens = self.seq_lens_cuda[:num_seqs]
        if self.num_contexts == 0 and num_tokens == num_seqs:
            triton_qsa_decode_token_mapping(
                kv_lens=kv_lens,
                seq_lens=seq_lens,
                request_indices=self.loki_req_idx[:num_tokens],
                logical_positions=self.loki_positions[:num_tokens],
                sequence_lengths=self.loki_kv_lens_per_token[:num_tokens],
                visible_blocks=self._loki_scratch[:num_tokens],
                compress_ratio=1,
            )
        else:
            torch.cumsum(
                seq_lens, dim=0, dtype=torch.int64, out=self._loki_cu_seq_lens[1 : num_seqs + 1]
            )
            token_ids = self._loki_token_arange[:num_tokens]
            req_idx = torch.searchsorted(self._loki_cu_seq_lens[1 : num_seqs + 1], token_ids, right=True)
            self.loki_req_idx[:num_tokens].copy_(req_idx.to(torch.int32))
            seq_starts = self._loki_cu_seq_lens[:num_seqs]
            cached = kv_lens.to(torch.int64) - seq_lens.to(torch.int64)
            self.loki_positions[:num_tokens].copy_(cached[req_idx] + token_ids - seq_starts[req_idx])
            self.loki_kv_lens_per_token[:num_tokens].copy_(kv_lens[req_idx])

    def prepare(self) -> None:
        super().prepare()
        if not self.loki_has_local_layers:
            return
        self._refresh_loki_block_table()
        self._refresh_loki_token_mapping()

    def on_update_kv_lens(self) -> None:
        super().on_update_kv_lens()
        if not self.loki_has_local_layers:
            return
        self._refresh_loki_token_mapping()


__all__ = ["LokiAttentionMetadata"]
