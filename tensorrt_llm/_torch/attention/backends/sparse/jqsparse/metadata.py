# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Attention metadata for Jet-QSparse.

Extends the TRT-LLM metadata with the graph-stable device tensors the Jet-QSparse kernels index by: an unscaled block
table (raw V2 slot ids), a per-token request index / logical position / KV length, and per context request its row,
first token, chunk length and cached length (the prefill kernel's work list), and, for ``prefill="fmha"``, the step's
FMHA page plan built from the host lengths. With ``bf16_blocks="sink_current"`` also ``jqs_side_slot[batch row]``:
each request's bf16 side-buffer slot (its V2 IndexMapper index, ``cache_manager.jqs_bf16_slots``). For
``prefill="fp8"`` a step whose context requests use the transient FP8 arena gets ``jqs_fp8_plan``
(``prefill_fp8.JQSFp8Plan``: the FP8-served requests and the FMHA plan of the ones that fall back); a step without such
a request gets the FMHA plan. Everything is refilled in ``prepare()`` / ``on_update_kv_lens`` outside the CUDA graph;
the per-step copies into the graph-stable buffers go through ``device_copy`` with the sites of ``JQSCopySite``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
from tensorrt_llm._torch.pyexecutor import device_copy
from tensorrt_llm._torch.pyexecutor.device_copy import CopySiteEnum, Direction

from ..qsa.kernels import triton_qsa_decode_token_mapping, triton_qsa_unscale_block_table
from .cache_manager import JQSPoolMixin
from .kernels import JQSFmhaPlan
from .params import JQS_BLOCK, JQSparseMetadataParams

# Index of the K plane in ``kv_cache_block_offsets[pool, sequence, plane, block]`` (K first, then V).
_KEY_PLANE_INDEX = 0


class JQSCopySite(CopySiteEnum):
    """The per-step copies of ``JQSparseAttentionMetadata`` into its graph-stable buffers."""

    # Steps with context requests: per-token request index, logical position and KV length.
    REQ_IDX = ("jqsparse.req_idx", Direction.D2D)
    POSITIONS = ("jqsparse.positions", Direction.D2D)
    KV_LENS_PER_TOKEN = ("jqsparse.kv_lens_per_token", Direction.D2D)
    # The context work list: each context request's row, first token, chunk length and cached length.
    CTX_REQ = ("jqsparse.ctx_req", Direction.D2D)
    CTX_CU = ("jqsparse.ctx_cu", Direction.D2D)
    CTX_LEN = ("jqsparse.ctx_len", Direction.D2D)
    CTX_CACHED = ("jqsparse.ctx_cached", Direction.D2D)
    # bf16_blocks="sink_current": each batch row's side-buffer slot, from the host.
    SIDE_SLOT = ("jqsparse.side_slot", Direction.H2D)


@dataclass(init=False)
class JQSparseAttentionMetadata(TrtllmAttentionMetadata):
    """TRT-LLM metadata plus the Jet-QSparse page and row mappings."""

    sparse_metadata_params: Optional[JQSparseMetadataParams] = None
    jqs_has_local_layers: bool = field(init=False, default=False, repr=False)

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
        if not isinstance(manager, JQSPoolMixin):
            raise TypeError(
                "Jet-QSparse attention requires a Jet-QSparse KV cache manager (set "
                "kv_cache_config.use_kv_cache_manager_v2=True and tokens_per_block=128); got "
                f"{type(manager).__name__}"
            )
        self.jqs_has_local_layers = bool(manager.jqs_local_sparse_layer_ids())
        if not self.jqs_has_local_layers:
            return
        capture_graph = self.is_cuda_graph
        buffers = self.cuda_graph_buffers
        self._jqs_pool_id, self._jqs_page_scale = manager.get_jqs_attention_pool_layout()

        def empty(shape, name, dtype):
            return self.get_empty(
                buffers, shape, cache_name=name, dtype=dtype, capture_graph=capture_graph
            )

        self.jqs_block_table = empty(
            (self.max_num_sequences, manager.max_blocks_per_seq), "jqs_block_table", torch.int32
        )
        self.jqs_req_idx = empty((self.max_num_tokens,), "jqs_req_idx", torch.int32)
        self.jqs_positions = empty((self.max_num_tokens,), "jqs_positions", torch.int64)
        self.jqs_kv_lens_per_token = empty(
            (self.max_num_tokens,), "jqs_kv_lens_per_token", torch.int32
        )
        self._jqs_scratch = empty((self.max_num_tokens,), "jqs_scratch", torch.int32)
        self._jqs_cu_seq_lens = empty((self.max_num_sequences + 1,), "jqs_cu_seq_lens", torch.int64)
        self._jqs_cu_seq_lens.zero_()
        self._jqs_token_arange = empty((self.max_num_tokens,), "jqs_token_arange", torch.int64)
        self._jqs_token_arange.copy_(
            torch.arange(
                self.max_num_tokens, device=self._jqs_token_arange.device, dtype=torch.int64
            )
        )
        # context work list (prefill runs eagerly; sized for every sequence being a context)
        self.jqs_ctx_req = empty((self.max_num_sequences,), "jqs_ctx_req", torch.int32)
        self.jqs_ctx_cu = empty((self.max_num_sequences,), "jqs_ctx_cu", torch.int32)
        self.jqs_ctx_len = empty((self.max_num_sequences,), "jqs_ctx_len", torch.int32)
        self.jqs_ctx_cached = empty((self.max_num_sequences,), "jqs_ctx_cached", torch.int32)
        self.jqs_max_ctx_len = 0
        self.jqs_fmha_plan: Optional[JQSFmhaPlan] = None
        self.jqs_fp8_plan = (
            None  # prefill_fp8.JQSFp8Plan of a prefill="fp8" step that uses the FP8 arena
        )
        # every row's block count is bounded by the manager's max_seq_len (asserted on the host each step
        # by the TRT-LLM metadata); the block table itself is wider (generation headroom, padded to 4)
        self.jqs_max_live_blocks = -(-int(manager.max_seq_len) // JQS_BLOCK)
        # bf16_blocks="sink_current": batch row -> the request's bf16 side-buffer slot (graph-stable)
        self.jqs_side_slot: Optional[torch.Tensor] = None
        if manager.jqs_bf16_enabled():
            self.jqs_side_slot = empty((self.max_num_sequences,), "jqs_side_slot", torch.int32)
            self.jqs_side_slot.zero_()

    # ------------------------------------------------------------------ per-step refresh --
    def _refresh_jqs_block_table(self) -> None:
        num_seqs = self.num_seqs
        if num_seqs <= 0:
            return
        scaled = self.kv_cache_block_offsets[self._jqs_pool_id, :num_seqs, _KEY_PLANE_INDEX, :]
        triton_qsa_unscale_block_table(
            scaled_block_table=scaled,
            block_table=self.jqs_block_table[:num_seqs],
            page_index_scale=self._jqs_page_scale,
        )

    def _refresh_jqs_token_mapping(self, build_plans: bool = True) -> None:
        """The per-token tables on the device, and with ``build_plans`` the step's context plans (built from host
        lengths, which a kv_lens update does not change)."""
        num_seqs, num_tokens = self.num_seqs, self.num_tokens
        if num_seqs <= 0 or num_tokens <= 0:
            return
        kv_lens = self.kv_lens_cuda_runtime[:num_seqs]
        seq_lens = self.seq_lens_cuda[:num_seqs]
        if self.num_contexts == 0 and num_tokens == num_seqs:
            self.jqs_fp8_plan = None
            triton_qsa_decode_token_mapping(
                kv_lens=kv_lens,
                seq_lens=seq_lens,
                request_indices=self.jqs_req_idx[:num_tokens],
                logical_positions=self.jqs_positions[:num_tokens],
                sequence_lengths=self.jqs_kv_lens_per_token[:num_tokens],
                visible_blocks=self._jqs_scratch[:num_tokens],
                compress_ratio=1,
            )
            return
        torch.cumsum(
            seq_lens, dim=0, dtype=torch.int64, out=self._jqs_cu_seq_lens[1 : num_seqs + 1]
        )
        token_ids = self._jqs_token_arange[:num_tokens]
        req_idx = torch.searchsorted(self._jqs_cu_seq_lens[1 : num_seqs + 1], token_ids, right=True)
        device_copy.copy(
            JQSCopySite.REQ_IDX, self.jqs_req_idx[:num_tokens], req_idx.to(torch.int32)
        )
        seq_starts = self._jqs_cu_seq_lens[:num_seqs]
        cached = kv_lens.to(torch.int64) - seq_lens.to(torch.int64)
        device_copy.copy(
            JQSCopySite.POSITIONS,
            self.jqs_positions[:num_tokens],
            cached[req_idx] + token_ids - seq_starts[req_idx],
        )
        device_copy.copy(
            JQSCopySite.KV_LENS_PER_TOKEN, self.jqs_kv_lens_per_token[:num_tokens], kv_lens[req_idx]
        )
        nctx = self.num_contexts
        if nctx > 0:
            device_copy.copy(
                JQSCopySite.CTX_REQ,
                self.jqs_ctx_req[:nctx],
                torch.arange(nctx, device=kv_lens.device, dtype=torch.int32),
            )
            device_copy.copy(
                JQSCopySite.CTX_CU, self.jqs_ctx_cu[:nctx], seq_starts[:nctx].to(torch.int32)
            )
            device_copy.copy(
                JQSCopySite.CTX_LEN, self.jqs_ctx_len[:nctx], seq_lens[:nctx].to(torch.int32)
            )
            device_copy.copy(
                JQSCopySite.CTX_CACHED, self.jqs_ctx_cached[:nctx], cached[:nctx].to(torch.int32)
            )
            if not build_plans:
                return
            host_lens = self.seq_lens[:nctx] if self.seq_lens is not None else None
            self.jqs_max_ctx_len = int(host_lens.max()) if host_lens is not None and nctx else 0
            params = self.sparse_metadata_params
            self.jqs_fmha_plan = None
            self.jqs_fp8_plan = None
            if host_lens is not None and (params is None or params.prefill == "fmha"):
                cached_host = list(self.kv_cache_params.num_cached_tokens_per_seq[:nctx])
                self.jqs_fmha_plan = JQSFmhaPlan(host_lens.tolist(), cached_host, kv_lens.device)
            elif host_lens is not None and params.prefill == "fp8":
                self._refresh_jqs_fp8_plan(host_lens.tolist(), kv_lens.device)
        else:
            self.jqs_fmha_plan = None
            self.jqs_fp8_plan = None

    def _refresh_jqs_fp8_plan(self, host_lens: list, device) -> None:
        """``prefill="fp8"``: the FP8 plan when a context request of the step uses the FP8 arena (``JQSFp8Plan``),
        else the FMHA plan for every context request (estimation runs, warm-up dummies, all-fallback steps)."""
        nctx = self.num_contexts
        cached_host = list(self.kv_cache_params.num_cached_tokens_per_seq[:nctx])
        arena = getattr(self.kv_cache_manager, "jqs_prefill_arena", None)
        plan = None
        if arena is not None and self.request_ids is not None and len(self.request_ids) >= nctx:
            from .prefill_fp8 import JQSFp8Plan

            plan = JQSFp8Plan.build(
                arena,
                list(self.request_ids[:nctx]),
                host_lens,
                cached_host,
                num_tokens=self.num_tokens,
                device=device,
            )
        if plan is None:
            self.jqs_fmha_plan = JQSFmhaPlan(host_lens, cached_host, device)
        else:
            self.jqs_fp8_plan = plan

    def _refresh_jqs_side_slots(self) -> None:
        num_seqs = self.num_seqs
        if num_seqs <= 0:
            return
        if self.request_ids is None or len(self.request_ids) < num_seqs:
            raise RuntimeError(
                "Jet-QSparse bf16_blocks='sink_current' needs the step's request ids"
            )
        slots = self.kv_cache_manager.jqs_bf16_slots(self.request_ids[:num_seqs])
        # a pageable source: the copy is staged before it returns, so the list may go at once
        device_copy.copy(
            JQSCopySite.SIDE_SLOT,
            self.jqs_side_slot[:num_seqs],
            torch.tensor(slots, dtype=torch.int32),
        )

    def prepare(self) -> None:
        super().prepare()
        if not self.jqs_has_local_layers:
            return
        self._refresh_jqs_block_table()
        self._refresh_jqs_token_mapping()
        if self.jqs_side_slot is not None:
            self._refresh_jqs_side_slots()

    def on_update_kv_lens(self) -> None:
        super().on_update_kv_lens()
        if not self.jqs_has_local_layers:
            return
        self._refresh_jqs_token_mapping(build_plans=False)


__all__ = ["JQSparseAttentionMetadata"]
