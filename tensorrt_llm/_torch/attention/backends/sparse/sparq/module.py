# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SparQ module-layer integration: the decode path and the side-buffer upkeep.

Per attention layer and step (same division of labour as Quest's ``module.py``):

* **decode-only batch** -- ``forward`` takes over: it stores this step's K/V into the paged cache,
  rebuilds the side buffers of the pages just written, and runs SparQ (step 1 scores from the
  sequence-contiguous key copy, exact per-row top-k, attention over the selected tokens, optional
  mean-value mixing). Every kernel is graph-capturable.
* **prefill rows AND decode rows** (in-flight batching) -- ``_forward_mixed`` runs the regular
  backend over the whole batch (K/V stores, exact prefill rows), rebuilds the side buffers of every
  page written, then recomputes the decode rows with SparQ and overwrites them. Every generated
  token is SparQ-served whatever it is co-scheduled with.
* **anything else** (prefill-only batches, dense layers, multi-token rows) -- the regular backend
  runs dense and ``project_output`` rebuilds the side buffers of the pages it wrote. SparQ is a
  generation-phase method (paper Sec. 4: the prompt is processed densely); prefill's part is to
  build the state the decode steps read.

The path is chosen by batch shape, never by sequence length: short sequences simply select every
position (``k >= S``), which is exact attention.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph import is_in_breakable_cuda_graph
from tensorrt_llm._torch.utils import is_torch_compiling
from tensorrt_llm.logger import logger

from ..hooks import AttentionSparseHooks, register_attention_sparse_hooks
from ..qsa.kernels import triton_qsa_paged_kv_store
from . import reference as ref
from .constants import SPARQ_KV_CACHE_DTYPES
from .kernels import sparq_decode_attention, sparq_refresh_ranges
from .metadata import SparQAttentionMetadata

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata


class SparQHooks(AttentionSparseHooks):
    """Typed SparQ adapter for the shared Attention module."""

    def __init__(self) -> None:
        self._served_sparse = False

    def initialize(self, attention: "Attention") -> None:
        # SparQ scores the post-RoPE query against post-RoPE cached keys; a backend that fuses RoPE
        # would hand this hook the pre-rotation query (same constraint as Quest).
        if attention.rope_fusion and getattr(attention, "pos_embd_params", None) is not None:
            raise ValueError(
                "SparQ needs the post-RoPE query in Python, but this attention module fuses RoPE "
                "into the backend. Use an attention class that applies RoPE before the backend."
            )

    # ---------------------------------------------------------------------------- helpers --
    @staticmethod
    def _sparq_metadata(attn_metadata: "AttentionMetadata") -> Optional[SparQAttentionMetadata]:
        if not isinstance(attn_metadata, SparQAttentionMetadata):
            return None
        if not attn_metadata.sparq_has_local_layers:
            return None
        return attn_metadata

    @staticmethod
    def _buffers(attention: "Attention", md: SparQAttentionMetadata):
        manager = md.kv_cache_manager
        k_cache, v_cache = manager.get_sparq_kv_views(attention.layer_idx)
        kt = manager.get_sparq_kt_buffer(attention.layer_idx)
        vsum = manager.get_sparq_vsum_buffer(attention.layer_idx)
        return k_cache, v_cache, kt, vsum

    @staticmethod
    def _refresh(md: SparQAttentionMetadata, k_cache, v_cache, kt, vsum) -> None:
        num_seqs = md.num_seqs
        sparq_refresh_ranges(
            k_cache,
            v_cache,
            kt,
            vsum,
            md.sparq_block_table[:num_seqs],
            md.sparq_range_lo[:num_seqs],
            md.kv_lens_cuda_runtime[:num_seqs],
            md.sparq_refresh_max_blocks,
        )

    @staticmethod
    def _check_supported(
        attention_mask,
        attention_window_size,
        attention_mask_data,
        attention_sinks,
        relative_attention_bias,
        relative_attention_max_distance,
        has_lora,
    ) -> None:
        if attention_mask is not PredefinedAttentionMask.CAUSAL:
            raise NotImplementedError("SparQ supports only a causal mask")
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
            raise NotImplementedError("SparQ decode does not support: " + ", ".join(active))

    def _sparq_rows(
        self,
        attention: "Attention",
        md: SparQAttentionMetadata,
        q_dec: torch.Tensor,
        rows: slice,
        k_cache,
        v_cache,
        kt,
        vsum,
    ) -> torch.Tensor:
        """SparQ output ``[n_rows, H, D]`` for the decode rows ``rows`` of the packed batch."""
        params = attention.sparse_params
        manager = md.kv_cache_manager
        num_heads, head_dim = attention.num_heads, attention.head_dim
        num_seqs = md.num_seqs
        block_table = md.sparq_block_table[:num_seqs]
        smax = block_table.shape[1] * manager.tokens_per_block
        num, den = params.local_ratio
        sm_scale = 1.0 / (attention.q_scaling * head_dim**0.5)
        realloc = bool(manager.sparq_reallocation)
        out = torch.empty((q_dec.shape[0], num_heads, head_dim), dtype=q_dec.dtype, device=q_dec.device)
        check = _CHECK and not torch.cuda.is_current_stream_capturing()
        res = sparq_decode_attention(
            q_dec,
            k_cache,
            v_cache,
            kt,
            vsum,
            block_table,
            md.sparq_req_idx[rows],
            md.sparq_kv_lens_per_token[rows],
            rank=params.rank_for(head_dim),
            fixed_k=params.top_k or 0,
            min_k=params.min_top_k,
            ratio=params.compression_ratio,
            local_num=num,
            local_den=den,
            gqa_selection=params.gqa_selection,
            reallocation=realloc,
            sm_scale=sm_scale,
            kcap=params.max_top_k(smax),
            output=out,
            return_selection=check,
        )
        if check:
            out, sel = res
            _reference_check(attention, md, q_dec, rows, k_cache, v_cache, kt, vsum, sel, out, sm_scale, realloc)
        logger.info_once(
            f"SparQ: decode served by SparQ kernels (r={params.rank_for(head_dim)}, "
            f"k={'fixed ' + str(params.top_k) if params.top_k else f'max({params.min_top_k}, S/{2 * params.compression_ratio})'}, "
            f"local={params.local_fraction}k, gqa={params.gqa_selection}, reallocation={realloc}, "
            f"k_layout={params.k_layout})",
            key="sparq_decode_active",
        )
        return out

    # ---------------------------------------------------------------------------- forward --
    def forward(
        self,
        attention: "Attention",
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        attn_metadata: "AttentionMetadata",
        attention_mask,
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
        md = self._sparq_metadata(attn_metadata)
        if md is None:
            return None
        params = attention.sparse_params
        if attention.layer_idx in params.dense_layer_ids:
            return None
        if md.num_tokens == 0:
            return None
        if md.num_contexts != 0:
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
        if md.num_tokens != md.num_seqs:  # speculative (multi-token) rows: dense
            return None
        manager = md.kv_cache_manager
        if manager.dtype not in SPARQ_KV_CACHE_DTYPES:
            logger.warning_once(
                f"SparQ does not support a {manager.dtype} KV cache; using the regular backend",
                key=f"sparq_dense_fallback_{manager.dtype}",
            )
            return None
        self._check_supported(
            attention_mask,
            attention_window_size,
            attention_mask_data,
            attention_sinks,
            relative_attention_bias,
            relative_attention_max_distance,
            has_lora,
        )
        del mrope_config  # RoPE was applied before this hook; see initialize()

        num_tokens = md.num_tokens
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
        k_cache, v_cache, kt, vsum = self._buffers(attention, md)
        # 1. this step's K/V into the paged cache (the dense backend is not running)
        triton_qsa_paged_kv_store(
            k=k,
            v=v,
            k_cache=k_cache,
            v_cache=v_cache,
            request_indices=md.sparq_req_idx[:num_tokens],
            logical_positions=md.sparq_positions[:num_tokens],
            block_table=md.sparq_block_table[: md.num_seqs],
            tokens_per_block=manager.tokens_per_block,
        )
        # 2. side buffers of the pages just written
        self._refresh(md, k_cache, v_cache, kt, vsum)
        # 3. SparQ
        out = self._sparq_rows(attention, md, q, slice(0, num_tokens), k_cache, v_cache, kt, vsum)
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
        md: SparQAttentionMetadata,
        attention_mask,
        attention_window_size: Optional[int],
        attention_mask_data: Optional[torch.Tensor],
        mrope_config: Optional[dict[str, object]],
        attention_sinks: Optional[torch.Tensor],
        relative_attention_bias: Optional[torch.Tensor],
        relative_attention_max_distance: int,
        has_lora: bool,
        output_gate: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """A batch with prefill rows AND decode rows: prefill dense, every decode row SparQ."""
        if not _MIXED_DECODE:
            return None
        num_ctx_tokens, num_tokens = md.num_ctx_tokens, md.num_tokens
        num_ctx_reqs, num_seqs = md.num_contexts, md.num_seqs
        num_gen = num_seqs - num_ctx_reqs
        if num_gen <= 0 or num_tokens - num_ctx_tokens != num_gen:
            return None  # prefill-only (project_output refreshes) or speculative rows
        if (
            attention.register_to_config
            and attention.attn_backend in ("TRTLLM", "FLASHINFER")
            and (is_torch_compiling() or is_in_breakable_cuda_graph())
            and not attention.is_marlin_enabled
        ) or attention._use_quantize_output():
            return None
        manager = md.kv_cache_manager
        if manager.dtype not in SPARQ_KV_CACHE_DTYPES:
            return None
        self._check_supported(
            attention_mask,
            attention_window_size,
            attention_mask_data,
            attention_sinks,
            relative_attention_bias,
            relative_attention_max_distance,
            has_lora,
        )
        # 1. the regular backend over the whole batch (K/V stores, exact prefill rows)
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
        if out_sf is not None:
            raise RuntimeError("SparQ mixed-batch decode got a quantized attention output")
        # 2. side buffers of every page written this step (prefill chunks and decode tokens)
        k_cache, v_cache, kt, vsum = self._buffers(attention, md)
        self._refresh(md, k_cache, v_cache, kt, vsum)
        # 3. the decode rows, recomputed with SparQ, overwrite their dense rows
        num_heads, head_dim = attention.num_heads, attention.head_dim
        qs, _, _ = attention.split_qkv(q, k, v)
        rows = slice(num_ctx_tokens, num_tokens)
        q_dec = qs[rows].reshape(num_gen, num_heads, head_dim).contiguous()
        dec = self._sparq_rows(attention, md, q_dec, rows, k_cache, v_cache, kt, vsum)
        out[rows] = dec.reshape(num_gen, -1).to(out.dtype)
        logger.info_once(
            "SparQ: decode rows of mixed prefill+decode batches are served by SparQ",
            key="sparq_mixed_decode_active",
        )
        if output_gate is not None:
            out = attention.apply_output_gate(out, output_gate)
        self._served_sparse = True
        return out

    # --------------------------------------------------------------------- project_output --
    def project_output(self, attention, attn_output, attn_metadata, all_reduce_params, lora_params):
        """After a DENSE-served step, rebuild the side buffers of every page the backend wrote."""
        if self._served_sparse:
            self._served_sparse = False
            return None
        md = self._sparq_metadata(attn_metadata)
        if md is None or md.num_seqs == 0:
            return None
        if attention.layer_idx in attention.sparse_params.dense_layer_ids:
            return None
        k_cache, v_cache, kt, vsum = self._buffers(attention, md)
        if kt is None and vsum is None:
            return None
        self._refresh(md, k_cache, v_cache, kt, vsum)
        return None


# ------------------------------------------------------------------------------ diagnostics --
# SPARQ_CHECK=1 compares, on the first decode row of every SparQ step of a layer (eager only: it
# syncs; run with CUDA graphs off), the engine against the float64 definition (reference.py)
# computed from the TRUE cache contents: the side buffers vs the cache, the component and position
# selections, the output vs exact attention over the kernel's own selection, vs the reference
# SparQ output, and vs dense attention (the method's own error).
_CHECK = os.environ.get("SPARQ_CHECK") == "1"
_MIXED_DECODE = os.environ.get("SPARQ_MIXED_DECODE", "1") != "0"
_CHECK_MAX_STEPS = int(os.environ.get("SPARQ_CHECK_STEPS", "4"))
_CHECK_EVERY = int(os.environ.get("SPARQ_CHECK_EVERY", "0"))
_CHECK_MIN_LEN = int(os.environ.get("SPARQ_CHECK_MIN_LEN", "256"))
_check_counts: dict[int, int] = {}
_step_counts: dict[int, int] = {}


def _reference_check(attention, md, q_dec, rows, k_cache, v_cache, kt, vsum, sel, out, sm_scale, realloc):
    layer = attention.layer_idx
    t0 = rows.start
    kv_len = int(md.sparq_kv_lens_per_token[t0])
    if kv_len < _CHECK_MIN_LEN:
        return
    n = _check_counts.get(layer, 0)
    if n >= _CHECK_MAX_STEPS:
        return
    step_no = _step_counts.get(layer, 0)
    _step_counts[layer] = step_no + 1
    if _CHECK_EVERY and step_no % _CHECK_EVERY != 0:
        return
    _check_counts[layer] = n + 1
    params = attention.sparse_params
    with torch.no_grad():
        req = int(md.sparq_req_idx[t0])
        bt = md.sparq_block_table[req]
        kk, vv = ref.gather_request_kv(k_cache, v_cache, bt, kv_len)
        hkv, _, d = kk.shape
        # side buffers vs the cache
        kt_exact = "n/a"
        if kt is not None:
            ktt, _ = ref.gather_request_kv(kt.transpose(2, 3), kt.transpose(2, 3), bt, kv_len)
            kt_exact = str(bool(torch.equal(ktt, kk)))
        vsum_err = "n/a"
        if vsum is not None:
            tpb = k_cache.shape[2]
            nb = (kv_len + tpb - 1) // tpb
            pages = bt[:nb].long()
            vsum_err = f"{(vsum[pages].sum(0) - vv.float().sum(1)).abs().max().item():.2e}"
        k_row = params.top_k_for(kv_len)
        want = ref.sparq_reference(
            q_dec[0],
            kk,
            vv,
            rank=params.rank_for(d),
            top_k=k_row,
            local=params.local_for(k_row),
            sm_scale=sm_scale,
            gqa_selection=params.gqa_selection,
            reallocation=realloc,
        )
        i1_match = bool(
            torch.equal(sel["idx1"][0].long().sort(-1).values, want.i1.sort(-1).values)
        )
        matches, sets = [], []
        for c in range(hkv):
            nsel = int(sel["nsel"][c, 0])
            got = set(sel["idx"][c, 0, :nsel].tolist())
            sets.append(got)
            matches.append(len(got & set(want.i2[c].tolist())) / max(1, want.k_eff))
        # exact attention over the kernel's own selection (+ step 3 with the reference s_hat)
        h = q_dec.shape[1]
        g = h // hkv
        qf = q_dec[0].double().view(hkv, g, d)
        ys = []
        for c in range(hkv):
            ids = torch.tensor(sorted(sets[c]), dtype=torch.long, device=q_dec.device)
            w = torch.softmax(qf[c] @ kk[c, ids].double().T * sm_scale, -1)
            y = w @ vv[c, ids].double()
            if realloc:
                a = want.s_hat.view(hkv, g, -1)[c][:, ids].sum(-1, keepdim=True)
                y = a * y + (1 - a) * vv[c].double().mean(0)
            ys.append(y)
        on_sel = torch.stack(ys).reshape(h, d)
        dense = ref.dense_reference(q_dec[0], kk, vv, sm_scale)
        got = out[0].double()
        scale_ = dense.abs().max().item()
        err_sel = (got - on_sel).abs().max().item()
        err_ref = (got - want.out).abs().max().item()
        method = ((want.out - dense).abs().sum() / dense.abs().sum()).item()
        mass = want.alpha.mean().item()
        print(
            f"SPARQ_CHECK layer={layer} step={n} kv_len={kv_len} k={want.k_eff} l={want.local} "
            f"r={params.rank_for(d)} rows={q_dec.shape[0]} kt_exact={kt_exact} vsum_err={vsum_err} "
            f"i1_match={i1_match} sel_match={min(matches):.4f}/{sum(matches) / len(matches):.4f} "
            f"err_vs_own_selection={err_sel:.3e} err_vs_reference={err_ref:.3e} ref_scale={scale_:.3e} "
            f"method_rel_l1_vs_dense={method:.4f} approx_mass_selected={mass:.4f}",
            flush=True,
        )


register_attention_sparse_hooks("sparq", SparQHooks)

__all__ = ["SparQHooks"]
