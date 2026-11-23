# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quest attention backends.

``QuestVanillaAttention`` is the ACCURACY arm: an eager, per-request path that runs exactly the
algorithm pinned by ``tests/.../quest/test_quest_fidelity.py`` against upstream. It selects at the
logical page size, so it runs paper-faithful Quest-P16 with no 128-token block constraint. It is
not fast and is not meant to be -- upstream ships the same split, a PyTorch simulation for accuracy
(``evaluation/quest_attention.py``) and kernels for efficiency.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttention
from tensorrt_llm._torch.attention.backends.vanilla import (
    VanillaAttention,
    VanillaAttentionMetadata,
)

from ..params import SparseParams
from . import diagnostics
from .metadata import QuestAttentionMetadata
from .params import QuestParams
from .selector import (
    group_reduce_scores,
    page_bound_scores,
    page_minmax,
    pool_logical_to_physical,
    select_pages,
)

__all__ = ["QuestTrtllmAttention", "QuestVanillaAttention"]


class QuestTrtllmAttention(TrtllmAttention):
    """TRT-LLM backend carrying Quest's metadata -- the FUSED arm.

    Dense-versus-sparse execution is decided per step by ``QuestHooks`` (``module.py``); this
    class only installs the metadata both paths need. Everything below it is the eager arm.
    """

    Metadata = QuestAttentionMetadata


class QuestVanillaAttention(VanillaAttention):
    """Eager Quest decode over the paged KV cache.

    Prefill and the configured dense layers fall through to the dense path, which is what Quest
    does: the metadata is built during prefill and only decode is sparse (paper §3.4; upstream
    ``quest_attention.py:84`` returns ``flash_forward`` for ``q_len > 1 or layer_id < 2``).
    """

    Metadata = VanillaAttentionMetadata

    def __init__(
        self,
        layer_idx: int,
        num_heads: int,
        head_dim: int,
        num_kv_heads: Optional[int] = None,
        sparse_params: Optional[SparseParams] = None,
        **kwargs,
    ):
        if sparse_params is None:
            raise ValueError("sparse_params is required for QuestVanillaAttention")
        if not isinstance(sparse_params, QuestParams):
            raise TypeError(f"expected QuestParams, got {type(sparse_params).__name__}")
        super().__init__(
            layer_idx,
            num_heads,
            head_dim,
            num_kv_heads=num_kv_heads,
            sparse_params=sparse_params,
            **kwargs,
        )

    @property
    def _quest(self) -> QuestParams:
        return self.sparse_params

    def _is_dense_layer(self) -> bool:
        """Whether this layer is excluded from Quest.

        The paper leaves the first two layers dense for Quest AND every baseline (§3.4, Fig. 3),
        calling it "orthogonal to the KV cache selection algorithm". The layer set is explicit
        rather than "layer_idx < 2" because on a hybrid model the two are not the same thing:
        Nemotron-3.5-Lightning carries KV on 6 of 52 layers, so "the first two layers" would be a
        third of all attention, and the KV-bearing layers are 5, 12, 19, 26, 33 and 42 -- none of
        which is below 2.
        """
        return self.layer_idx in self._quest.dense_layer_ids

    def _single_request_sparse_kv_predict(
        self,
        q: Optional[torch.Tensor],
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        metadata: VanillaAttentionMetadata,
        past_seen_token: int,
        sample_idx: int,
        **kwargs,
    ) -> tuple[Optional[torch.Tensor], int]:
        """Quest stores every token: return ``None`` so the cache write is unfiltered.

        This hook is where an EVICTION method (RocketKV, H2O, TOVA) drops KV before it is written.
        Quest is a full-retention method -- it reduces memory movement per step, not cache
        capacity (paper §3.5; Sparse Frontier arXiv 2504.17768 §2) -- so declining here is the
        algorithm, not a stub. The base class raises ``NotImplementedError``, so a backend that
        sets ``sparse_params`` MUST answer it.
        """
        return None, 0 if k is None else k.size(1)

    def _single_request_sparse_attn_predict(
        self,
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        kv_cache_tensor: torch.Tensor,
        metadata: VanillaAttentionMetadata,
        past_seen_token: int,
        sample_idx: int,
        **kwargs,
    ) -> tuple[Optional[torch.Tensor], int]:
        """Return ``([num_kv_heads, topk]`` logical-page ids, kv_len)``, or ``(None, kv_len)``.

        ``None`` means "run dense", used for prefill, dense layers, and any sequence short enough
        that the budget already covers it (where selection would be pure overhead).
        """
        if k is None or v is None:
            return None, 0
        # `kv_len` here feeds only the attention-mask builder, so it keeps the base class's
        # convention of the NEW-token count. The selection is applied inside the forward override,
        # which gathers nothing and therefore does not shorten the key sequence.
        new_tokens = k.size(1)
        kv_len = past_seen_token + new_tokens
        if past_seen_token == 0:  # Quest leaves prefill dense
            return None, new_tokens
        if self._is_dense_layer():
            return None, new_tokens

        params = self._quest
        page = params.logical_page_size
        if kv_len <= max(params.token_budget, params.min_seq_len_for_sparse):
            return None, new_tokens

        block_ids = metadata.block_ids_per_seq[sample_idx]
        tokens_per_block = kv_cache_tensor.shape[2]
        keys = self._gather_paged_kv(kv_cache_tensor, block_ids, 0, kv_len, tokens_per_block)
        # [kv_len, num_kv_heads, head_dim] -> [1, num_kv_heads, kv_len, head_dim]
        keys = keys.permute(1, 0, 2).unsqueeze(0)

        # q arrives as [1, num_heads, q_len, head_dim]; decode has q_len == 1
        q_vec = q[:, :, -1, :]
        # torch.full, NOT torch.tensor([kv_len], device=cuda): the latter copies a host list to the
        # device, and under CUDA graph capture that raises "Cannot copy between CPU and CUDA
        # tensors ... unless the CPU tensor is pinned". torch.full passes the value as a kernel
        # argument and launches a device-side fill, so it captures cleanly.
        lens = torch.full((1,), kv_len, device=keys.device, dtype=torch.long)

        if params.group_reduction == "mean_query":
            q_vec = q_vec.view(1, self.num_kv_heads, self.num_key_value_groups, self.head_dim).mean(
                dim=2
            )

        page_min, page_max = page_minmax(keys, page, lens, store_dtype=keys.dtype)
        scores = page_bound_scores(q_vec, page_min, page_max)
        if params.group_reduction not in ("per_q_head", "mean_query"):
            scores = group_reduce_scores(scores, self.num_kv_heads, params.group_reduction)

        n_logical = (kv_len + page - 1) // page
        valid_logical = torch.full((1,), n_logical, device=keys.device, dtype=torch.long)
        scores = pool_logical_to_physical(scores, 1, valid_logical=valid_logical)

        selected = select_pages(
            scores, params.page_budget, valid_logical, convention=params.selection_convention
        )
        # [1, H, P] bool -> [H, topk] ids, -1 padded, as the vanilla expansion expects
        if diagnostics.enabled():
            # opt-in only; computes exact attention over the same keys to score the selection
            diagnostics.record_selection(
                layer_idx=self.layer_idx,
                q=q[0, :, -1, :],
                keys=keys,
                selected=selected,
                page_size=page,
                kv_len=kv_len,
            )

        indices = self._mask_to_padded_indices(selected[0], params.page_budget)
        return indices, new_tokens

    @staticmethod
    def _mask_to_padded_indices(mask: torch.Tensor, width: int) -> torch.Tensor:
        """``[H, P]`` bool -> ``[H, width]`` int32 ascending ids with ``-1`` padding.

        Fewer than ``width`` pages can be selected when the sequence is barely longer than the
        budget; ``-1`` entries are dropped by the expansion, and duplicates would be collapsed by
        its ``torch.unique``, so neither can double-count a key in the softmax.
        """
        heads, pages = mask.shape
        order = torch.arange(pages, device=mask.device).expand(heads, pages)
        ids = torch.where(mask, order, torch.full_like(order, pages))
        ids, _ = ids.sort(dim=1)
        ids = ids[:, :width]
        return torch.where(ids >= pages, torch.full_like(ids, -1), ids).to(torch.int32)

    def _single_request_attn_forward(
        self, q, key_states, value_states, is_causal, attn_mask, sparse_indices=None
    ):
        """Dispatch Quest's BLOCK ids to the block-expanding path.

        The base implementation treats ``sparse_indices`` as per-head TOKEN ids and feeds them to
        ``triton_index_gather``; Quest emits page ids, so it must go through
        ``_single_token_sparse_attn_forward``, which multiplies by the block size, drops
        out-of-range ids and de-duplicates before the softmax.
        """
        if sparse_indices is None:
            return super()._single_request_attn_forward(
                q, key_states, value_states, is_causal, attn_mask, None
            )
        scale = 1.0 / math.sqrt(self.head_dim)
        if self.q_scaling is not None:
            scale = 1.0 / (math.sqrt(self.head_dim) * self.q_scaling)
        num_heads, head_dim = q.shape[1], q.shape[3]
        out = VanillaAttention._single_token_sparse_attn_forward(
            q[0, :, -1, :],
            key_states[0] if key_states.dim() == 4 else key_states,
            value_states[0] if value_states.dim() == 4 else value_states,
            sparse_indices,
            indices_block_size=self._quest.logical_page_size,
            qk_scale=scale,
        )
        return out.view(1, num_heads, 1, head_dim).to(q.dtype)
