# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention metadata for the fused Quest decode path.

Extends the TRT-LLM metadata with the graph-stable device tensors the Quest kernels index by:
an UNSCALED block table (raw V2 page ids -- the parent stores attention-operator-encoded
offsets), a per-token request index, per-token valid-block counts for the scorer, and the
per-request position range each step appends (for the metadata refresh). Everything is refilled
in ``prepare()`` -- outside the CUDA graph -- into buffers whose addresses the captured kernels
read, which is the same contract ``QSAAttentionMetadata`` follows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata

from ..qsa.kernels import triton_qsa_decode_token_mapping, triton_qsa_unscale_block_table
from .cache_manager import QuestMetaPoolMixin
from .constants import QUEST_KEY_ROLE_INDEX
from .kernels import quest_meta_max_blocks_in_range
from .params import QuestMetadataParams


@dataclass(init=False)
class QuestAttentionMetadata(TrtllmAttentionMetadata):
    """TRT-LLM metadata plus the graph-stable Quest page and row mappings."""

    sparse_metadata_params: Optional[QuestMetadataParams] = None
    quest_has_local_layers: bool = field(init=False, default=False, repr=False)

    def __init__(self, *args: object, **kwargs: object) -> None:
        # The engine passes sparse_metadata_params (engine/metadata.py); tests may pass the user
        # config instead. Accept both, like QSA.
        sparse_attention_config = kwargs.pop("sparse_attention_config", None)
        if kwargs.get("sparse_metadata_params") is None and sparse_attention_config is not None:
            kwargs["sparse_metadata_params"] = sparse_attention_config.to_sparse_metadata_params()
        super().__init__(*args, **kwargs)

    def __post_init__(self) -> None:
        super().__post_init__()
        manager = self.kv_cache_manager
        if manager is None:
            # no-cache attention (e.g. encoder-only); nothing for Quest to index
            return
        if not isinstance(manager, QuestMetaPoolMixin):
            import os

            if os.environ.get("QUEST_BISECT_PLAIN_MANAGER") == "1":
                return  # diagnostic: no local Quest layers, every layer dense-served
            raise TypeError(
                "Quest fused attention requires a Quest KV cache manager (set "
                "kv_cache_config.use_kv_cache_manager_v2=True); got "
                f"{type(manager).__name__}"
            )
        if not isinstance(self.sparse_metadata_params, QuestMetadataParams):
            raise TypeError("Quest fused attention requires QuestMetadataParams")
        self.quest_has_local_layers = bool(manager.quest_local_sparse_layer_ids())
        if not self.quest_has_local_layers:
            # a PP rank owning only dense / recurrent layers keeps the parent metadata as is
            return
        capture_graph = self.is_cuda_graph
        buffers = self.cuda_graph_buffers
        self._quest_pool_id, self._quest_page_scale = manager.get_quest_attention_pool_layout()
        self._quest_tokens_per_block = int(manager.tokens_per_block)
        self._quest_logical_page = int(self.sparse_metadata_params.logical_page_size)

        # raw page ids, one row per sequence, same width as the parent's offsets table
        self.quest_block_table = self.get_empty(
            buffers,
            (self.max_num_sequences, manager.max_blocks_per_seq),
            cache_name="quest_block_table",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        # per packed row (token)
        self.quest_req_idx = self.get_empty(
            buffers,
            (self.max_num_tokens,),
            cache_name="quest_req_idx",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.quest_positions = self.get_empty(
            buffers,
            (self.max_num_tokens,),
            cache_name="quest_positions",
            dtype=torch.int64,
            capture_graph=capture_graph,
        )
        self.quest_kv_lens_per_token = self.get_empty(
            buffers,
            (self.max_num_tokens,),
            cache_name="quest_kv_lens_per_token",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.quest_n_valid_blocks = self.get_empty(
            buffers,
            (self.max_num_tokens,),
            cache_name="quest_n_valid_blocks",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self.quest_n_valid_logical = self.get_empty(
            buffers,
            (self.max_num_tokens,),
            cache_name="quest_n_valid_logical",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self._quest_scratch = self.get_empty(
            buffers,
            (self.max_num_tokens,),
            cache_name="quest_scratch",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        # per request: first position this step appends (refresh range is [lo, kv_len))
        self.quest_range_lo = self.get_empty(
            buffers,
            (self.max_num_sequences,),
            cache_name="quest_range_lo",
            dtype=torch.int32,
            capture_graph=capture_graph,
        )
        self._quest_cu_seq_lens = self.get_empty(
            buffers,
            (self.max_num_sequences + 1,),
            cache_name="quest_cu_seq_lens",
            dtype=torch.int64,
            capture_graph=capture_graph,
        )
        self._quest_cu_seq_lens.zero_()
        self._quest_token_arange = self.get_empty(
            buffers,
            (self.max_num_tokens,),
            cache_name="quest_token_arange",
            dtype=torch.int64,
            capture_graph=capture_graph,
        )
        self._quest_token_arange.copy_(
            torch.arange(
                self.max_num_tokens, device=self._quest_token_arange.device, dtype=torch.int64
            )
        )
        # host bound for the refresh grid; 1 block for single-token decode
        self.quest_refresh_max_blocks = 1

    # ------------------------------------------------------------------ per-step refresh --
    def _refresh_quest_block_table(self) -> None:
        num_seqs = self.num_seqs
        if num_seqs <= 0:
            return
        scaled = self.kv_cache_block_offsets[
            self._quest_pool_id, :num_seqs, QUEST_KEY_ROLE_INDEX, :
        ]
        triton_qsa_unscale_block_table(
            scaled_block_table=scaled,
            block_table=self.quest_block_table[:num_seqs],
            page_index_scale=self._quest_page_scale,
        )

    def _refresh_quest_token_mapping(self) -> None:
        num_seqs, num_tokens = self.num_seqs, self.num_tokens
        if num_seqs <= 0 or num_tokens <= 0:
            return
        kv_lens = self.kv_lens_cuda_runtime[:num_seqs]
        seq_lens = self.seq_lens_cuda[:num_seqs]
        # the range each request appends this step: [kv_len - new_tokens, kv_len)
        torch.sub(kv_lens, seq_lens, out=self.quest_range_lo[:num_seqs])
        host_new = self.seq_lens[:num_seqs]
        self.quest_refresh_max_blocks = quest_meta_max_blocks_in_range(
            int(host_new.max()), self._quest_tokens_per_block
        )

        if self.num_contexts == 0 and num_tokens == num_seqs:
            # one row per request: the QSA decode mapping kernel writes exactly what we need
            # (request index, cached length as the row's position, kv_len per row)
            triton_qsa_decode_token_mapping(
                kv_lens=kv_lens,
                seq_lens=seq_lens,
                request_indices=self.quest_req_idx[:num_tokens],
                logical_positions=self.quest_positions[:num_tokens],
                sequence_lengths=self.quest_kv_lens_per_token[:num_tokens],
                visible_blocks=self._quest_scratch[:num_tokens],
                compress_ratio=1,
            )
        else:
            torch.cumsum(
                seq_lens, dim=0, dtype=torch.int64, out=self._quest_cu_seq_lens[1 : num_seqs + 1]
            )
            token_ids = self._quest_token_arange[:num_tokens]
            req_idx = torch.searchsorted(
                self._quest_cu_seq_lens[1 : num_seqs + 1], token_ids, right=True
            )
            self.quest_req_idx[:num_tokens].copy_(req_idx.to(torch.int32))
            seq_starts = self._quest_cu_seq_lens[:num_seqs]
            cached = kv_lens.to(torch.int64) - seq_lens.to(torch.int64)
            self.quest_positions[:num_tokens].copy_(
                cached[req_idx] + token_ids - seq_starts[req_idx]
            )
            self.quest_kv_lens_per_token[:num_tokens].copy_(kv_lens[req_idx])

        kl = self.quest_kv_lens_per_token[:num_tokens]
        tpb, lp = self._quest_tokens_per_block, self._quest_logical_page
        torch.div(
            kl + (tpb - 1), tpb, rounding_mode="floor", out=self.quest_n_valid_blocks[:num_tokens]
        )
        torch.div(
            kl + (lp - 1), lp, rounding_mode="floor", out=self.quest_n_valid_logical[:num_tokens]
        )

    def prepare(self) -> None:
        super().prepare()
        if not self.quest_has_local_layers:
            return
        self._refresh_quest_block_table()
        self._refresh_quest_token_mapping()

    def on_update_kv_lens(self) -> None:
        super().on_update_kv_lens()
        if not self.quest_has_local_layers:
            return
        self._refresh_quest_token_mapping()


__all__ = ["QuestAttentionMetadata"]
