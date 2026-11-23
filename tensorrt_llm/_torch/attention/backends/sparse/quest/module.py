# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quest module-layer integration: the fused decode path and the metadata upkeep.

Division of labour per attention layer and step:

* **decode-only batch on a sparse layer** -- ``forward`` takes over: it stores this step's K/V
  into the paged cache, refreshes the bounds of the pages just written, scores every physical
  block against the post-RoPE query, selects the top-k, runs the block-sparse decode kernel and
  applies the output gate. Every kernel is graph-capturable, so under the engine's CUDA graphs
  the whole step replays with no host work -- the regime stage 1 showed is the only one in which
  the kernel verdict is visible at all.
* **a batch with prefill rows AND decode rows** (in-flight batching: another request's chunk is
  prefilled in the same iteration) -- ``_forward_mixed`` runs the regular backend over the whole
  batch (K/V stores, exact context rows), refreshes the bounds of every page written, then
  recomputes the decode rows from Quest's selection and overwrites them. Every decode token is thus
  sparse whatever it is co-scheduled with (``QUEST_MIXED_DECODE=0``: the old whole-batch-dense
  behaviour). Added 2026-09-23: before it, a long-prompt workload decoded mostly dense.
* **anything else** (a prefill-only batch, a dense layer, multi-token rows) -- ``forward``
  returns ``None`` and the regular backend runs dense; ``project_output`` then refreshes the
  bounds of every page the backend just wrote, from the cache, so the metadata is complete by the
  time those pages become history. Quest is prefill-dense by definition (paper §3.4).

The path is chosen by batch SHAPE, never by sequence length: a captured graph would otherwise
freeze a length-dependent host decision at capture time. Short sequences on the sparse path get
exact attention (fewer valid blocks than the budget selects them all).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.attention.backends.sparse.minimax_m3.kernels.triton_sparse_decode import (
    minimax_m3_sparse_attn_decode,
)
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from ..hooks import AttentionSparseHooks, register_attention_sparse_hooks
from ..qsa.kernels import triton_qsa_paged_kv_store
from .constants import QUEST_KV_CACHE_DTYPES
from .kernels import quest_block_scores, quest_select_blocks, refresh_quest_meta_ranges
from .metadata import QuestAttentionMetadata

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.attention.backends.interface import AttentionMask, AttentionMetadata


class QuestHooks(AttentionSparseHooks):
    """Typed Quest adapter for the shared Attention module."""

    def __init__(self) -> None:
        self._served_sparse = False

    def initialize(self, attention: "Attention") -> None:
        params = attention.sparse_params
        if params.group_reduction not in ("max", "sum"):
            raise NotImplementedError(
                f"the fused Quest scorer supports group_reduction 'max' or 'sum', got "
                f"{params.group_reduction!r}; the eager VANILLA backend supports the rest"
            )
        # Quest scores the post-RoPE query against bounds over post-RoPE keys (upstream applies
        # RoPE in place before append_kv, QuestAttention.py:98-111). If the backend fuses RoPE,
        # this hook sees the pre-rotation query and every selection is silently wrong. Do not
        # flip attention.rope_fusion here: it is resolved (and rotary_emb built) in __init__,
        # and flipping it afterwards would skip RoPE altogether.
        if attention.rope_fusion and getattr(attention, "pos_embd_params", None) is not None:
            raise ValueError(
                "Quest needs the post-RoPE query in Python, but this attention module fuses RoPE "
                "into the backend. Use an attention class that applies RoPE before the backend "
                "(QKNormRoPEAttention with fuse_qk_norm_rope, or rope_fusion=False at construction)."
            )

    # ---------------------------------------------------------------------------- helpers --
    @staticmethod
    def _quest_metadata(attn_metadata: "AttentionMetadata") -> Optional[QuestAttentionMetadata]:
        if not isinstance(attn_metadata, QuestAttentionMetadata):
            return None  # another backend (e.g. VANILLA) owns its own Quest path
        if not attn_metadata.quest_has_local_layers:
            return None
        return attn_metadata

    @staticmethod
    def _kv_views(attention: "Attention", attn_metadata: QuestAttentionMetadata):
        # slot-indexed views (see QuestMetaPoolMixin.get_quest_kv_views for why not get_buffers)
        return attn_metadata.kv_cache_manager.get_quest_kv_views(attention.layer_idx)

    @staticmethod
    def _refresh(
        attention: "Attention",
        attn_metadata: QuestAttentionMetadata,
        k_cache: torch.Tensor,
        meta: torch.Tensor,
    ) -> None:
        num_seqs = attn_metadata.num_seqs
        refresh_quest_meta_ranges(
            k_cache,
            attn_metadata.quest_block_table[:num_seqs],
            attn_metadata.quest_range_lo[:num_seqs],
            attn_metadata.kv_lens_cuda_runtime[:num_seqs],
            attention.sparse_params.logical_page_size,
            meta,
            attn_metadata.quest_refresh_max_blocks,
        )

    # ---------------------------------------------------------------------------- forward --
    def forward(
        self,
        attention: "Attention",
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        attn_metadata: "AttentionMetadata",
        attention_mask: "AttentionMask",
        attention_window_size: Optional[int],
        attention_mask_data: Optional[torch.Tensor],
        mrope_config: Optional[dict[str, object]],
        attention_sinks: Optional[torch.Tensor],
        relative_attention_bias: Optional[torch.Tensor],
        relative_attention_max_distance: int,
        has_lora: bool,
        output_gate: Optional[torch.Tensor],
        **kwargs: object,
    ) -> Optional[torch.Tensor]:
        self._served_sparse = False
        md = self._quest_metadata(attn_metadata)
        if md is None:
            return None
        params = attention.sparse_params
        if attention.layer_idx in params.dense_layer_ids:
            return None
        if md.num_tokens == 0:
            return None
        if md.num_contexts != 0:
            # prefill rows present: dense for them, sparse for the batch's decode rows
            return self._forward_mixed(
                attention,
                q,
                k,
                v,
                md,
                attention_mask,
                attention_window_size,
                attention_mask_data,
                mrope_config,
                attention_sinks,
                relative_attention_bias,
                relative_attention_max_distance,
                has_lora,
                output_gate,
            )
        # multi-token rows (speculative decoding) -> the dense backend serves the whole batch
        if md.num_tokens != md.num_seqs:
            return None
        manager = md.kv_cache_manager
        if manager.dtype not in QUEST_KV_CACHE_DTYPES:
            logger.warning_once(
                f"Quest fused decode does not support a {manager.dtype} KV cache; using the "
                "regular attention backend",
                key=f"quest_dense_fallback_{manager.dtype}",
            )
            return None
        meta = manager.get_quest_meta_buffer(attention.layer_idx)
        if meta is None:
            return None
        if attention_mask is not PredefinedAttentionMask.CAUSAL:
            raise NotImplementedError("Quest supports only a causal mask")
        unsupported = {
            "attention_window_size": attention_window_size,
            "attention_mask_data": attention_mask_data,
            "attention_sinks": attention_sinks,
            "relative_attention_bias": relative_attention_bias,
        }
        active = [name for name, value in unsupported.items() if value is not None]
        if relative_attention_max_distance:
            active.append("relative_attention_max_distance")
        if has_lora:
            active.append("lora")
        if active:
            raise NotImplementedError("Quest fused decode does not support: " + ", ".join(active))
        del mrope_config  # RoPE (incl. mRoPE) was applied before this hook; see initialize()

        num_tokens, num_seqs = md.num_tokens, md.num_seqs
        num_heads, num_kv_heads, head_dim = (
            attention.num_heads,
            attention.num_key_value_heads,
            attention.head_dim,
        )
        q, k, v = attention.split_qkv(q, k, v)
        q = q[:num_tokens].reshape(num_tokens, num_heads, head_dim)
        k = k[:num_tokens].reshape(num_tokens, num_kv_heads, head_dim)
        v = v[:num_tokens].reshape_as(k)
        if not q.is_contiguous():
            q = q.contiguous()

        k_cache, v_cache = self._kv_views(attention, md)
        block_table = md.quest_block_table[:num_seqs]
        req_idx = md.quest_req_idx[:num_tokens]
        kv_lens = md.kv_lens_cuda_runtime[:num_seqs]

        # 1. this step's K/V into the paged cache (the dense backend is not running)
        triton_qsa_paged_kv_store(
            k=k,
            v=v,
            k_cache=k_cache,
            v_cache=v_cache,
            request_indices=req_idx,
            logical_positions=md.quest_positions[:num_tokens],
            block_table=block_table,
            tokens_per_block=manager.tokens_per_block,
        )
        # 2. bounds of the pages just written (8-16 us of device time, stage 1)
        self._refresh(attention, md, k_cache, meta)
        # 3. score every physical block, force the current one, take the top-k
        kernel_convention = params.selection_convention == "kernel"
        scores = quest_block_scores(
            q,
            meta,
            block_table,
            req_idx,
            md.quest_n_valid_blocks[:num_tokens],
            md.quest_n_valid_logical[:num_tokens],
            num_kv_heads,
            params.group_reduction,
            force_local=1 if kernel_convention else 0,
            force_init=0,
        )
        topk = max(1, params.token_budget // params.physical_block_size)
        topk_idx = quest_select_blocks(scores, topk)
        # 4. block-sparse attention over the selection
        out = torch.empty((num_tokens, num_heads, head_dim), dtype=q.dtype, device=q.device)
        minimax_m3_sparse_attn_decode(
            q,
            k_cache,
            v_cache,
            topk_idx,
            block_table,
            kv_lens,
            sm_scale=1.0 / (attention.q_scaling * head_dim**0.5),
            output=out,
            decode_query_len=1,
        )
        if _CHECK and not torch.cuda.is_current_stream_capturing():
            _reference_check(
                attention,
                md,
                q,
                k,
                k_cache,
                v_cache,
                block_table,
                topk_idx,
                kv_lens,
                out,
                1.0 / (attention.q_scaling * head_dim**0.5),
            )
        out = out.reshape(num_tokens, -1)
        if output_gate is not None:
            out = attention.apply_output_gate(out, output_gate)
        self._served_sparse = True
        return out

    # ---------------------------------------------------------------------- mixed batches --
    def _forward_mixed(
        self,
        attention: "Attention",
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        md: QuestAttentionMetadata,
        attention_mask: "AttentionMask",
        attention_window_size: Optional[int],
        attention_mask_data: Optional[torch.Tensor],
        mrope_config: Optional[dict[str, object]],
        attention_sinks: Optional[torch.Tensor],
        relative_attention_bias: Optional[torch.Tensor],
        relative_attention_max_distance: int,
        has_lora: bool,
        output_gate: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """A batch with prefill rows AND decode rows: prefill dense, every decode row sparse.

        Quest is prefill-dense and decode-sparse (paper §3.4). Under in-flight batching most decode
        tokens of a long-prompt workload are produced in iterations that also prefill another
        request's chunk; serving the whole batch dense there (the original behaviour) made those
        decode steps dense, so a RULER-style score measured mostly dense decode. Here the regular
        backend runs the WHOLE batch first -- it stores every row's K/V and computes the context rows
        exactly as before -- then the bounds of every page written this step are refreshed and the
        decode rows are recomputed from Quest's selection and overwrite their dense rows. Mixed
        batches are never CUDA-graph captured, so this runs eagerly. ``QUEST_MIXED_DECODE=0``
        restores the old whole-batch-dense behaviour.
        """
        if not _MIXED_DECODE:
            return None
        num_ctx_tokens, num_tokens = md.num_ctx_tokens, md.num_tokens
        num_ctx_reqs, num_seqs = md.num_contexts, md.num_seqs
        num_gen = num_seqs - num_ctx_reqs
        # one row per generation request; speculative (multi-token) rows keep the batch dense
        if num_gen <= 0 or num_tokens - num_ctx_tokens != num_gen:
            return None
        # The backend's in-place custom op (torch.compile / breakable CUDA graphs) and quantized
        # attention outputs follow paths this hook does not replicate: keep those batches dense.
        if (
            attention.register_to_config
            and attention.attn_backend in ("TRTLLM", "FLASHINFER")
            and (is_torch_compiling() or is_in_breakable_cuda_graph())
            and not attention.is_marlin_enabled
        ) or attention._use_quantize_output():
            return None
        manager = md.kv_cache_manager
        if manager.dtype not in QUEST_KV_CACHE_DTYPES:
            return None
        meta = manager.get_quest_meta_buffer(attention.layer_idx)
        if meta is None:
            return None
        if attention_mask is not PredefinedAttentionMask.CAUSAL:
            raise NotImplementedError("Quest supports only a causal mask")
        if (
            attention_window_size is not None
            or attention_mask_data is not None
            or attention_sinks is not None
            or relative_attention_bias is not None
            or relative_attention_max_distance
            or has_lora
        ):
            raise NotImplementedError(
                "Quest fused decode does not support windowed / masked / sink / relative-bias / "
                "LoRA attention"
            )

        # 1. the regular backend over the whole batch (K/V stores, exact context rows)
        mrope_cos_sin = mrope_deltas = None
        if mrope_config is not None:
            mrope_cos_sin = mrope_config.get("mrope_rotary_cos_sin")
            mrope_deltas = mrope_config.get("mrope_position_deltas")
        out, out_sf = attention._attn_impl(
            q,
            k,
            v,
            md,
            attention_mask,
            mrope_cos_sin,
            mrope_deltas,
            attention_window_size,
            attention_mask_data,
            attention_sinks=attention_sinks,
            relative_attention_bias=relative_attention_bias,
            relative_attention_max_distance=relative_attention_max_distance,
            has_lora=has_lora,
        )
        if out_sf is not None:  # NVFP4 output: cannot patch rows of a block-scaled tensor
            raise RuntimeError("Quest mixed-batch decode got a quantized attention output")

        # 2. bounds of every page written this step (the context chunks and the decode tokens)
        k_cache, v_cache = self._kv_views(attention, md)
        self._refresh(attention, md, k_cache, meta)

        # 3. the decode rows: score, select, block-sparse decode; they overwrite their dense rows
        params = attention.sparse_params
        num_heads, num_kv_heads, head_dim = (
            attention.num_heads,
            attention.num_key_value_heads,
            attention.head_dim,
        )
        qs, ks, _ = attention.split_qkv(q, k, v)
        rows = slice(num_ctx_tokens, num_tokens)
        reqs = slice(num_ctx_reqs, num_seqs)
        q_dec = qs[rows].reshape(num_gen, num_heads, head_dim).contiguous()
        block_table = md.quest_block_table[:num_seqs]
        scores = quest_block_scores(
            q_dec,
            meta,
            block_table,
            md.quest_req_idx[rows],
            md.quest_n_valid_blocks[rows],
            md.quest_n_valid_logical[rows],
            num_kv_heads,
            params.group_reduction,
            force_local=1 if params.selection_convention == "kernel" else 0,
            force_init=0,
        )
        topk_idx = quest_select_blocks(scores, max(1, params.token_budget // params.physical_block_size))
        dec = torch.empty((num_gen, num_heads, head_dim), dtype=q_dec.dtype, device=q_dec.device)
        sm_scale = 1.0 / (attention.q_scaling * head_dim**0.5)
        # the decode kernel indexes requests by row: hand it the generation requests' rows only
        minimax_m3_sparse_attn_decode(
            q_dec,
            k_cache,
            v_cache,
            topk_idx,
            md.quest_block_table[reqs],
            md.kv_lens_cuda_runtime[reqs],
            sm_scale=sm_scale,
            output=dec,
            decode_query_len=1,
        )
        if _CHECK and not torch.cuda.is_current_stream_capturing():
            _reference_check(
                attention,
                md,
                q_dec,
                ks[rows].reshape(num_gen, num_kv_heads, head_dim),
                k_cache,
                v_cache,
                md.quest_block_table[reqs],
                topk_idx,
                md.kv_lens_cuda_runtime[reqs],
                dec,
                sm_scale,
                req_row=num_ctx_reqs,
                tag="mixed",
            )
        out[rows] = dec.reshape(num_gen, -1).to(out.dtype)
        logger.info_once(
            "Quest: decode rows of mixed prefill+decode batches are served sparse",
            key="quest_mixed_decode_active",
        )
        if output_gate is not None:
            out = attention.apply_output_gate(out, output_gate)
        self._served_sparse = True  # bounds already refreshed for this step
        return out

    # --------------------------------------------------------------------- project_output --
    def project_output(self, attention, attn_output, attn_metadata, all_reduce_params, lora_params):
        """After a DENSE-served step, refresh the bounds of every page the backend wrote."""
        if self._served_sparse:
            self._served_sparse = False
            return None
        md = self._quest_metadata(attn_metadata)
        if md is None or md.num_seqs == 0:
            return None
        meta = md.kv_cache_manager.get_quest_meta_buffer(attention.layer_idx)
        if meta is None:
            return None  # dense layer: no bounds are kept for it
        k_cache, _ = self._kv_views(attention, md)
        self._refresh(attention, md, k_cache, meta)
        return None  # keep the default output projection


# ------------------------------------------------------------------------------ diagnostics --
# QUEST_CHECK=1 compares, on request 0 of every sparse step, (a) the K row the hook just stored
# against the k it was given, (b) the kernel output against exact attention over the same cache
# and lengths, and (c) against exact attention restricted to the selected blocks. Eager only
# (run with CUDA graphs off): it syncs. It exists because the first engine smoke produced garbage
# from the first sparse step on two models while every kernel passed its unit test in isolation.

# QUEST_CHECK_FAST=1: in every check also compare the fast kernels' selection with the classic kernels' (2026-09-27)
_CHECK_FAST = os.environ.get("QUEST_CHECK_FAST", "0") == "1"
_CHECK = os.environ.get("QUEST_CHECK") == "1"
# Serve the decode rows of mixed prefill+decode batches sparse (default on; "0" = old behaviour).
_MIXED_DECODE = os.environ.get("QUEST_MIXED_DECODE", "1") != "0"
_CHECK_MAX_STEPS = int(os.environ.get("QUEST_CHECK_STEPS", "4"))
# QUEST_CHECK_EVERY=N checks every N-th sparse step of a layer instead of its first
# QUEST_CHECK_STEPS steps (still capped at QUEST_CHECK_STEPS checks): the selection oracle below
# is only informative deep into a generation, when the recently written pages are the ones a
# stale refresh would misplace.
_CHECK_EVERY = int(os.environ.get("QUEST_CHECK_EVERY", "0"))
_check_counts: dict[int, int] = {}
_step_counts: dict[int, int] = {}


def _reference_check(
    attention, md, q, k, k_cache, v_cache, block_table, topk_idx, kv_lens, out, sm_scale,
    req_row=0, tag="decode"
) -> None:
    """Row 0 of ``q`` / ``block_table`` / ``kv_lens`` is request ``req_row`` of the batch
    (0 on a decode-only batch; the first generation request of a mixed batch)."""
    layer = attention.layer_idx
    kv_len = int(kv_lens[0])
    if kv_len <= 64:
        return  # warmup's dummy requests; they consumed the whole budget on the first attempt
    n = _check_counts.get(layer, 0)
    if n >= _CHECK_MAX_STEPS:
        return
    step_no = _step_counts.get(layer, 0)
    _step_counts[layer] = step_no + 1
    if _CHECK_EVERY and step_no % _CHECK_EVERY != 0:
        return
    _check_counts[layer] = n + 1
    with torch.no_grad():
        tpb = k_cache.shape[2]
        nb = (kv_len + tpb - 1) // tpb
        blocks = block_table[0, :nb].long()
        K = (
            k_cache[blocks]
            .permute(1, 0, 2, 3)
            .reshape(k_cache.shape[1], nb * tpb, -1)[:, :kv_len]
            .float()
        )
        V = (
            v_cache[blocks]
            .permute(1, 0, 2, 3)
            .reshape(v_cache.shape[1], nb * tpb, -1)[:, :kv_len]
            .float()
        )
        hkv, D = K.shape[0], K.shape[2]
        H = q.shape[1]
        group = H // hkv
        q0 = q[0].float()  # [H, D]
        store_err = (K[:, kv_len - 1] - k[0].float()).abs().max().item()
        Kq = K.repeat_interleave(group, dim=0)  # [H, L, D]
        Vq = V.repeat_interleave(group, dim=0)
        logits = torch.einsum("hd,hld->hl", q0, Kq) * sm_scale
        ref_full = torch.einsum("hl,hld->hd", torch.softmax(logits, -1), Vq)
        # restricted to the selected blocks (per kv head)
        sel_mask = torch.zeros(hkv, nb * tpb, dtype=torch.bool, device=q.device)
        for kh in range(hkv):
            ids = topk_idx[kh, 0]
            ids = ids[(ids >= 0) & (ids < nb)].long()
            pos = (ids[:, None] * tpb + torch.arange(tpb, device=q.device)[None, :]).reshape(-1)
            sel_mask[kh, pos] = True
        sel_mask = sel_mask[:, :kv_len].repeat_interleave(group, dim=0)
        logits_sel = logits.masked_fill(~sel_mask, float("-inf"))
        ref_sel = torch.einsum("hl,hld->hd", torch.softmax(logits_sel, -1), Vq)
        got = out[0].float()
        full_err = (got - ref_full).abs().max().item()
        sel_err = (got - ref_sel).abs().max().item()
        scale_ref = ref_full.abs().max().item()
        n_sel = int((topk_idx[:, 0] >= 0).sum().item())
        blk_min, blk_max = int(blocks.min().item()), int(blocks.max().item())
        # (d) SELECTION ORACLE. The kernel scored the MAINTAINED metadata (min/max per logical page,
        # refreshed one page range per step); this recomputes Quest's bound from the TRUE keys in
        # the cache -- per-logical-page min/max, sum_d max(q_d*min_d, q_d*max_d), physical block =
        # max over its logical pages, GQA reduction over the group's query heads, current block
        # forced under the kernel convention, top-k -- and compares the two selections per kv
        # head. Near-ties at the top-k boundary may swap a block (different fp32 summation order);
        # a STALE refresh shows as a recently written block the oracle ranks well inside the
        # budget but the kernel did not select, so the rank of every disagreement is reported.
        selo = "sel_oracle=n/a"
        try:
            sp = attention.sparse_params
            lp = int(md._quest_logical_page)
            n_lp = (kv_len + lp - 1) // lp
            Kmin = K.new_full((hkv, n_lp * lp, D), float("inf"))
            Kmin[:, :kv_len] = K
            Kmax = K.new_full((hkv, n_lp * lp, D), float("-inf"))
            Kmax[:, :kv_len] = K
            pmin = Kmin.view(hkv, n_lp, lp, D).amin(2)  # [hkv, n_lp, D]
            pmax = Kmax.view(hkv, n_lp, lp, D).amax(2)
            qh = q0.view(hkv, group, D)
            sc = torch.maximum(
                qh[:, :, None, :] * pmin[:, None, :, :], qh[:, :, None, :] * pmax[:, None, :, :]
            ).sum(-1)  # [hkv, group, n_lp]
            sc = sc.amax(1) if sp.group_reduction == "max" else sc.sum(1)  # [hkv, n_lp]
            lpb = tpb // lp
            sb = sc.new_full((hkv, nb * lpb), float("-inf"))
            sb[:, :n_lp] = sc
            sb = sb.view(hkv, nb, lpb).amax(2)  # [hkv, nb]
            cur = (kv_len - 1) // tpb
            if sp.selection_convention == "kernel":
                sb[:, cur] = float("inf")
            kk = min(int(topk_idx.shape[-1]), nb)
            order = sb.argsort(dim=1, descending=True)  # [hkv, nb]
            rank = torch.empty_like(order)
            rank.scatter_(1, order, torch.arange(nb, device=order.device).expand(hkv, nb))
            matches, worst_missed_rank, recent_missed, tot = [], -1, 0, 0
            for kh in range(hkv):
                ids = topk_idx[kh, 0]
                ids = ids[(ids >= 0) & (ids < nb)].long()
                osel = set(order[kh, :kk].tolist())
                ksel = set(ids.tolist())
                matches.append(len(osel & ksel) / max(1, kk))
                tot += kk
                missed = [b for b in osel if b not in ksel]  # oracle wants, kernel skipped
                for b in missed:
                    r = int(rank[kh, b])
                    worst_missed_rank = max(
                        worst_missed_rank, kk - 1 - r
                    )  # depth inside the budget
                    if b >= nb - 8:
                        recent_missed += 1
            selo = (
                f"sel_oracle_match={min(matches):.3f}/{sum(matches) / len(matches):.3f} (min/mean over kv heads) "
                f"missed_max_depth={worst_missed_rank} recent_missed={recent_missed} k={kk} nb={nb} cur={cur}"
            )
        except Exception as e:  # noqa: BLE001
            selo = f"sel_oracle_err={type(e).__name__}:{str(e)[:80]}"
        # (e) FAST vs CLASSIC KERNELS (2026-09-27): the tensor-core scorer + the Triton top-k against the
        # elementwise scorer + torch.topk on the SAME metadata, for every row and KV head of the batch: the
        # fraction of (row, kv head) selections that are identical, and, where they differ, the classic scores'
        # gap between the k-th and (k+1)-th block (a difference is a near-tie flip when that gap is ~1e-4 x scale).
        fast = ""
        if _CHECK_FAST:
            try:
                sp = attention.sparse_params
                meta = md.kv_cache_manager.get_quest_meta_buffer(layer)
                nt = q.shape[0]
                bt_all = block_table if tag == "decode" else md.quest_block_table[: md.num_seqs]
                req_all = md.quest_req_idx[:nt] if tag == "decode" else None
                if req_all is not None and meta is not None:
                    kw = dict(group_reduction=sp.group_reduction,
                              force_local=1 if sp.selection_convention == "kernel" else 0, force_init=0)
                    s_fast = quest_block_scores(q, meta, bt_all, req_all, md.quest_n_valid_blocks[:nt],
                                                md.quest_n_valid_logical[:nt], hkv, impl="dot", **kw)
                    s_cls = quest_block_scores(q, meta, bt_all, req_all, md.quest_n_valid_blocks[:nt],
                                               md.quest_n_valid_logical[:nt], hkv, impl="classic", **kw)
                    kk2 = int(topk_idx.shape[-1])
                    i_fast = quest_select_blocks(s_fast, kk2, impl="triton")
                    i_cls = quest_select_blocks(s_cls, kk2, impl="torch")
                    same, gaps, sdiff = 0, [], (s_fast - s_cls)
                    fin = torch.isfinite(s_cls)
                    sdiff_max = sdiff[fin].abs().max().item() if fin.any() else 0.0
                    for kh in range(hkv):
                        for t in range(nt):
                            a = set(i_fast[kh, t].tolist()) - {-1}
                            b = set(i_cls[kh, t].tolist()) - {-1}
                            if a == b:
                                same += 1
                            else:
                                srt = torch.sort(s_cls[kh, t][torch.isfinite(s_cls[kh, t])], descending=True).values
                                kb = min(len(b), srt.numel()) - 1
                                gap = (srt[kb] - srt[kb + 1]).item() if 0 <= kb < srt.numel() - 1 else float("nan")
                                gaps.append((gap, len(a ^ b)))
                    fast = (f"fast_vs_classic_same={same}/{hkv * nt} score_absdiff_max={sdiff_max:.2e} "
                            f"flip_gaps={[(round(g, 5), d) for g, d in gaps[:4]]}")
            except Exception as e:  # noqa: BLE001
                fast = f"fast_vs_classic_err={type(e).__name__}:{str(e)[:80]}"
        # The stores above are tautological (written and read through the same view). These are
        # not: the PROMPT region was written by the dense prefill kernels, so its statistics say
        # whether the view/table point at real pages, and the manager's own page ids for this
        # request are an independent oracle for the unscaled block table.
        v_prompt_absmean = V[:, : max(1, kv_len - 1)].abs().mean().item()
        Kp = K[:, : max(1, kv_len - 1)]
        k_prompt_absmean = Kp.abs().mean().item()
        k_prompt_zero_frac = (Kp == 0).float().mean().item()
        k_cur_absmean = K[:, kv_len - 1].abs().mean().item()
        oracle = "n/a"
        if n == 0:
            try:  # pool geometry, printed once per layer: the view must be built from these
                mgr = md.kv_cache_manager
                lo_ = mgr.layer_offsets[layer]
                from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role

                conv = mgr.impl.get_page_index_converter(lo_, Role.KEY)
                elem = k_cache.element_size()
                pool_mapping = (
                    mgr.kv_cache_pool_mapping[lo_].tolist()
                    if hasattr(mgr, "kv_cache_pool_mapping")
                    else "n/a"
                )
                print(
                    f"QUEST_LAYOUT layer={layer} local={lo_} num_pools={mgr.num_pools} "
                    f"attn_op_pools={mgr.num_attention_op_pools} "
                    f"pool_of_layer={mgr.layer_to_pool_mapping_dict[lo_]} "
                    f"index_scale={int(mgr.index_scales[mgr.layer_to_pool_mapping_dict[lo_]])} "
                    f"conv.scale={int(conv.scale)} conv.layer_offset={int(conv.layer_offset)} "
                    f"conv.expansion={int(conv.expansion)} "
                    f"page_stride={mgr.impl.get_page_stride(lo_, Role.KEY)} "
                    f"page_upper={mgr.impl.get_page_index_upper_bound(lo_, Role.KEY)} "
                    f"kv_factor={mgr.kv_factor} view_page_bytes={k_cache.stride(0) * elem} "
                    f"view_pages={k_cache.shape[0]} "
                    f"pool_mapping={pool_mapping}",
                    flush=True,
                )
            except Exception as e:  # noqa: BLE001
                print(
                    f"QUEST_LAYOUT layer={layer} err={type(e).__name__}:{str(e)[:80]}", flush=True
                )
        try:
            mgr = md.kv_cache_manager
            rid = int(md.request_ids[req_row])
            kvc = mgr.kv_cache_map[rid]
            pool_id = md._quest_pool_id
            base = list(kvc.get_base_page_indices(pool_id))[:nb]
            mine = blocks.tolist()
            same = base == mine
            oracle = f"oracle_match={same} oracle[:3]={base[:3]} mine[:3]={mine[:3]}"
        except Exception as e:  # noqa: BLE001
            oracle = f"oracle_err={type(e).__name__}:{str(e)[:60]}"
        print(
            f"QUEST_CHECK layer={layer} step={n} batch={tag} kv_len={kv_len} nb={nb} blocks[{blk_min}..{blk_max}] "
            f"sel={n_sel}/{topk_idx.shape[-1]} store_err={store_err:.3e} full_err={full_err:.3e} "
            f"sel_err={sel_err:.3e} ref_scale={scale_ref:.3e} q_absmax={q0.abs().max().item():.3e} "
            f"k_prompt_absmean={k_prompt_absmean:.3e} k_prompt_zero_frac={k_prompt_zero_frac:.3f} "
            f"k_cur_absmean={k_cur_absmean:.3e} v_prompt_absmean={v_prompt_absmean:.3e} {oracle} {selo} {fast}",
            flush=True,
        )


register_attention_sparse_hooks("quest", QuestHooks)

__all__ = ["QuestHooks"]
