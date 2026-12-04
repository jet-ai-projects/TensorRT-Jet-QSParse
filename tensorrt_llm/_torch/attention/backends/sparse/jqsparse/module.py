# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse module-layer integration: every attention call of every attention layer.

The KV cache of these layers holds packed NVFP4 rows (``cache_manager.py``), so the regular attention kernels never
run on them. Per call:

1. the rows' post-RoPE K and V are NVFP4-packed and written into the pool (with ``key_mean_file`` the layer's key mean
   is subtracted inside the store kernel; with ``bf16_blocks="sink_current"`` the same launch writes the rows of
   block 0 and of the current block into the layer's bf16 side buffer);
2. context rows: causal attention over the pool (prefix + chunk), through the trtllm-gen context FMHA on f16
   expansions of the NVFP4 values (``prefill="fmha"``) or the Triton kernel (``prefill="native"``);
   ``prefill="fp8"`` (``prefill_fp8.py``): the raw K/V of the context rows of requests that hold arena pages also go
   to the transient FP8 arena, and those requests attend their FP8 prefix + chunk with the trtllm-gen FP8 context
   attention; the other requests run the ``fmha`` path;
3. generation rows: dense NVFP4 decode (``decode="dense"``), or scan -> select -> gather (``decode="sparse"``): the
   dense NVFP4 QK statistics of every 128-key block rank the blocks, the selection keeps a per-(request, KV head)
   union of blocks, and PV runs over that union with the softmax renormalised over it. A pure decode step stores its
   K/V inside the decode's query-pack launch;
4. the model's output gate, if any.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm._utils import get_sm_version
from tensorrt_llm.logger import logger

from ..hooks import AttentionSparseHooks, register_attention_sparse_hooks
from . import quant as Q
from .cache_manager import check_served_params
from .kernels import (
    jqs_decode_attention,
    jqs_prefill_attention,
    jqs_prefill_attention_fmha,
    jqs_store_kv,
    pack_store_fused_enabled,
)
from .metadata import JQSparseAttentionMetadata
from .params import JQS_BLOCK

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata

# (budget_file, rho, tau_map, device) -> (tau [L, Hq], cap_tok [L, Hq])
_BUDGET_TABLES: dict = {}


def _has_rope(attention: "Attention") -> bool:
    pe = getattr(attention, "pos_embd_params", None)
    return pe is not None and (pe.type.is_rope() or pe.type.is_mrope())


def _budget_table(params, device) -> tuple:
    """``(tau [L, Hq], cap_tok [L, Hq])`` on ``device`` for the params' budget table and ``rho`` (cached)."""
    key = (params.budget_file, params.rho, params.tau_map, str(device))
    hit = _BUDGET_TABLES.get(key)
    if hit is not None:
        return hit
    tau0, cap, meta = Q.load_budget_table(params.budget_file)
    tau, s, rho, notes = Q.budget_from_table(tau0, params.rho, params.tau_map)
    for note in notes:
        logger.warning(f"Jet-QSparse budget: {note}")
    logger.info(
        f"Jet-QSparse budget table {params.budget_file}: rho={rho:.6f} (retained attention mass) "
        f"map={params.tau_map} s={s:.6f} mean_tau={float(tau.mean()):.6f} max_tau={float(tau.max()):.6f} "
        f"mean_cap_tok={float(cap.mean()):.4f} meta={meta}"
    )
    out = (tau.to(device).contiguous(), cap.to(device).contiguous())
    _BUDGET_TABLES[key] = out
    return out


def _store_fp8_step(layer_idx: int, md, pool, arena, plan, k3, v3, store: dict) -> None:
    """``prefill="fp8"`` step 1: the ``prefill="fmha"`` path's pool write (``store``) for every row of the step, and
    the raw K/V of the FP8-served context rows into the arena (they serve only the prefill attention)."""
    from .prefill_fp8 import jqs_fp8_store

    if not plan.dual:
        raise RuntimeError("Jet-QSparse prefill='fp8' runs the dual-store mode")
    jqs_store_kv(pool=pool, **store)
    if plan.n_fp8:
        _, s_k, s_v = arena.scales(layer_idx)
        jqs_fp8_store(
            k3,
            v3,
            arena.layer(layer_idx),
            plan.fbt,
            plan.fon,
            md.jqs_req_idx,
            md.jqs_positions,
            md.num_ctx_tokens,
            s_k=s_k,
            s_v=s_v,
            counters=arena.counter_row(layer_idx),
        )


def _prefill_fp8_step(attention, md, pool, arena, plan, q3, out, sm_scale, fmha_kw: dict) -> None:
    """``prefill="fp8"`` context attention: the requests without arena pages through the FMHA prefill over the pool
    (the ``fmha`` path's call on their rows), the FP8-served ones through the trtllm-gen FP8 context attention over
    the arena."""
    from .prefill_fp8 import jqs_prefill_attention_fp8

    if plan.fb_plan is not None:
        rows = plan.fb_rows
        if isinstance(rows, slice):
            jqs_prefill_attention_fmha(
                q3[rows],
                pool,
                md.jqs_block_table,
                plan.fb_req,
                plan.fb_plan,
                sm_scale=sm_scale,
                output=out[rows],
                **fmha_kw,
            )
        else:
            h, d = q3.shape[1], q3.shape[2]
            o = torch.empty((rows.numel(), h, d), dtype=out.dtype, device=out.device)
            jqs_prefill_attention_fmha(
                q3.index_select(0, rows),
                pool,
                md.jqs_block_table,
                plan.fb_req,
                plan.fb_plan,
                sm_scale=sm_scale,
                output=o,
                **fmha_kw,
            )
            out.index_copy_(0, rows, o)
    if plan.n_fp8:
        layer = attention.layer_idx
        jqs_prefill_attention_fp8(
            q3,
            arena.layer(layer),
            plan,
            sm_scale=sm_scale,
            scales=arena.scales(layer),
            output=out,
            counters=arena.counter_row(layer),
        )


class JQSparseHooks(AttentionSparseHooks):
    """Typed Jet-QSparse adapter for the shared Attention module."""

    def __init__(self) -> None:
        self._budget: Optional[tuple] = None
        # the layer's key mean (a mean-only ``transform.JQSLayerTransform``); False = none, None = not loaded yet
        self._key_mean = None

    def initialize(self, attention: "Attention") -> None:
        # The budget table and the key mean are read at the layer's first forward: initialize() runs during
        # meta-device construction.
        check_served_params(attention.sparse_params)
        h, kvh, d = attention.num_heads, attention.num_key_value_heads, attention.head_dim
        if d not in (64, 128, 256):
            raise ValueError(f"Jet-QSparse supports head_dim 64, 128 or 256, got {d}")
        if kvh < 1 or h % kvh or h // kvh > 16:
            raise ValueError(
                f"Jet-QSparse supports at most 16 query heads per KV head, got {h} query and {kvh} KV heads"
            )
        chunk = getattr(attention, "attention_chunk_size", None)
        if chunk:
            raise NotImplementedError(
                f"Jet-QSparse does not support chunked attention (attention_chunk_size={chunk})"
            )
        if torch.cuda.is_available():
            sm = get_sm_version()
            if sm < 100:
                raise ValueError(f"Jet-QSparse needs a Blackwell GPU (SM100 or newer), got SM{sm}")
            prefill = attention.sparse_params.prefill
            if prefill in ("fmha", "fp8") and sm not in (100, 103, 107):
                raise ValueError(
                    f"Jet-QSparse prefill={prefill!r} runs the trtllm-gen context attention, available on "
                    f"SM100 / SM103 / SM107 (got SM{sm}); use prefill='native'"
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
            raise NotImplementedError("Jet-QSparse supports only a causal mask")
        unsupported = {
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
            raise NotImplementedError("Jet-QSparse does not support: " + ", ".join(active))

    def _layer_budget(self, attention: "Attention", manager, device) -> tuple:
        """``(tau [Hq], cap_tok [Hq])`` of this layer: its row of the budget table, or zeros / ones (unused by the
        kernels) for a fixed or proportional budget and the dense decode. Built once (stable addresses)."""
        if self._budget is not None:
            return self._budget
        params = attention.sparse_params
        if params.static_budget or not params.sparse_decode:
            h = attention.num_heads
            self._budget = (
                torch.zeros(h, dtype=torch.float32, device=device),
                torch.ones(h, dtype=torch.float32, device=device),
            )
            return self._budget
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Jet-QSparse budget first requested inside CUDA-graph capture")
        tau, cap = _budget_table(params, device)
        layers = sorted(manager.jqs_sparse_layer_ids)
        if tau.shape[0] != len(layers):
            raise ValueError(
                f"Jet-QSparse budget table {params.budget_file} has {tau.shape[0]} layer rows but the "
                f"model has {len(layers)} attention layers {layers[:12]}"
            )
        # The table covers the model's query heads; a tensor-parallel rank serves a contiguous slice of them.
        h = attention.num_heads
        tp_size = int(getattr(attention, "tp_size", 1) or 1)
        tp_rank = int(getattr(attention, "tp_rank", 0) or 0)
        if tau.shape[1] != h * tp_size:
            raise ValueError(
                f"Jet-QSparse budget table has {tau.shape[1]} query-head columns per row; the model has "
                f"{h * tp_size}" + (f" ({h} per tensor-parallel rank)" if tp_size > 1 else "")
            )
        heads = slice(tp_rank * h, (tp_rank + 1) * h)
        ordinal = layers.index(attention.layer_idx)
        self._budget = (tau[ordinal, heads].contiguous(), cap[ordinal, heads].contiguous())
        return self._budget

    def _layer_key_mean(self, attention: "Attention", manager, device):
        """This layer's key mean (``key_mean_file``) as a mean-only ``JQSLayerTransform``, or None. Built once."""
        if self._key_mean is not None:
            return self._key_mean or None
        params = attention.sparse_params
        if not params.transform_file:
            self._key_mean = False
            return None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Jet-QSparse key mean first requested inside CUDA-graph capture")
        from .transform import load_layer_transform

        tp_size = int(getattr(attention, "tp_size", 1) or 1)
        tp_rank = int(getattr(attention, "tp_rank", 0) or 0)
        xf = load_layer_transform(
            params.transform_file,
            sorted(manager.jqs_sparse_layer_ids),
            attention.layer_idx,
            head_dim=attention.head_dim,
            num_kv_heads=attention.num_key_value_heads,
            device=device,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )
        if xf.s is not None or xf.seed is not None or xf.rotate_v:
            raise ValueError(
                f"Jet-QSparse key_mean_file {params.transform_file!r}: the entry of layer "
                f"{attention.layer_idx} is not a key mean (it sets s / hadamard_seed / rotate_v)"
            )
        if not xf.transforms_k:
            self._key_mean = False
            return None
        logger.info(
            f"Jet-QSparse key mean, layer {attention.layer_idx}: {xf.describe()} ({params.transform_file})"
        )
        self._key_mean = xf
        return xf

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
        manager = attn_metadata.kv_cache_manager
        if manager is None:
            return None  # no KV cache: the dense path runs and nothing is cached
        if (
            not isinstance(attn_metadata, JQSparseAttentionMetadata)
            or not attn_metadata.jqs_has_local_layers
        ):
            raise RuntimeError(
                "Jet-QSparse layers need JQSparseAttentionMetadata (the pool is packed NVFP4)"
            )
        md = attn_metadata
        if attention.rope_fusion and _has_rope(attention):
            raise ValueError(
                "Jet-QSparse packs the post-RoPE key, but this attention module fuses RoPE into the "
                "backend. Use an attention class that applies RoPE before the backend."
            )
        self._check_supported(
            attention_mask,
            attention_window_size,
            attention_mask_data,
            attention_sinks,
            relative_attention_bias,
            relative_attention_max_distance,
            has_lora,
        )
        if attention_window_size is not None and attention_window_size < manager.max_seq_len:
            raise NotImplementedError(
                "Jet-QSparse does not support sliding-window attention "
                f"(attention_window_size={attention_window_size})"
            )
        windows = [
            name
            for name in ("variable_window_token_starts", "variable_window_token_ends")
            if kwargs.get(name) is not None
        ]
        if windows:
            raise NotImplementedError("Jet-QSparse does not support: " + ", ".join(windows))
        if k is None and v is None and q.shape[-1] == getattr(attention, "q_size", -1):
            raise NotImplementedError(
                "Jet-QSparse needs each attention layer's own K / V; KV-shared (Q-only) layers are not supported"
            )
        params = attention.sparse_params
        num_tokens = md.num_tokens
        h, kvh, d = attention.num_heads, attention.num_key_value_heads, attention.head_dim
        out = torch.empty((num_tokens, h, d), dtype=q.dtype, device=q.device)
        if num_tokens == 0:
            return out.reshape(0, h * d)
        qs, ks, vs = attention.split_qkv(q, k, v)
        q3 = qs[:num_tokens].unflatten(-1, (h, d))
        k3 = ks[:num_tokens].unflatten(-1, (kvh, d))
        v3 = vs[:num_tokens].unflatten(-1, (kvh, d))
        pool = manager.get_jqs_pool(attention.layer_idx)
        sm_scale = 1.0 / (attention.q_scaling * d**0.5)
        key_mean = self._layer_key_mean(attention, manager, q.device)
        bf_slot = None
        if params.bf16_blocks != "none":
            bf_slot = md.jqs_side_slot
            if bf_slot is None or pool.bf16 is None:
                raise RuntimeError(
                    f"Jet-QSparse bf16_blocks={params.bf16_blocks!r} needs the cache manager's bf16 "
                    "side buffer and the metadata's jqs_side_slot"
                )
        bfk = {"bf16_slot": bf_slot} if bf_slot is not None else {}
        fp8_plan = md.jqs_fp8_plan if (params.prefill == "fp8" and md.num_contexts > 0) else None

        # 1. this call's K/V rows, packed, into the pool (and the kept blocks' rows into the bf16 side buffer)
        store = dict(
            k=k3,
            v=v3,
            block_table=md.jqs_block_table,
            req_idx=md.jqs_req_idx[:num_tokens],
            positions=md.jqs_positions[:num_tokens],
            scale_search=params.scale_search,
            gscale=None,
            **({"xform": key_mean} if key_mean is not None else {}),
            **(
                {"side": (bf_slot, md.jqs_kv_lens_per_token[:num_tokens])}
                if bf_slot is not None
                else {}
            ),
        )
        # A pure decode step (no context row reads the pool before the decode): the store runs inside the decode's
        # query-pack launch.
        fuse_store = pack_store_fused_enabled() and md.num_ctx_tokens == 0 and md.num_contexts == 0
        if fp8_plan is not None:
            _store_fp8_step(
                attention.layer_idx, md, pool, manager.jqs_prefill_arena, fp8_plan, k3, v3, store
            )
        elif not fuse_store:
            jqs_store_kv(pool=pool, **store)

        # 2. context rows: causal attention over the pool
        nctx_tok, nctx = md.num_ctx_tokens, md.num_contexts
        if nctx > 0 and nctx_tok > 0:
            if fp8_plan is not None:
                _prefill_fp8_step(
                    attention, md, pool, manager.jqs_prefill_arena, fp8_plan, q3, out, sm_scale, bfk
                )
            elif params.prefill in ("fmha", "fp8"):
                if md.jqs_fmha_plan is None:
                    raise RuntimeError(
                        "Jet-QSparse prefill='fmha' needs the step's FMHA page plan (metadata)"
                    )
                jqs_prefill_attention_fmha(
                    q3[:nctx_tok],
                    pool,
                    md.jqs_block_table,
                    md.jqs_ctx_req[:nctx],
                    md.jqs_fmha_plan,
                    sm_scale=sm_scale,
                    output=out[:nctx_tok],
                    **bfk,
                )
            else:
                jqs_prefill_attention(
                    q3[:nctx_tok],
                    pool,
                    md.jqs_block_table,
                    md.jqs_ctx_req[:nctx],
                    md.jqs_ctx_cu[:nctx],
                    md.jqs_ctx_len[:nctx],
                    md.jqs_ctx_cached[:nctx],
                    md.jqs_max_ctx_len,
                    sm_scale=sm_scale,
                    output=out[:nctx_tok],
                    **bfk,
                )
            if fp8_plan is not None and fp8_plan.n_fp8:
                logger.info_once(
                    f"Jet-QSparse: prefill served by the trtllm-gen FP8 context attention over the "
                    f"transient FP8 arena (D={d})",
                    key="jqs_prefill_fp8_active",
                )
            else:
                how = (
                    "the trtllm-gen context FMHA on f16 expansions of the NVFP4 values"
                    if params.prefill in ("fmha", "fp8")
                    else "the native NVFP4 Triton kernel"
                )
                logger.info_once(
                    f"Jet-QSparse: prefill served by {how} (row {pool.head_bytes // JQS_BLOCK} B per "
                    f"token and KV head, D={d})",
                    key="jqs_prefill_active",
                )

        # 3. generation rows
        ngen_tok, ngen = num_tokens - nctx_tok, md.num_seqs - nctx
        if ngen_tok > 0:
            if ngen_tok != ngen:
                raise NotImplementedError(
                    "Jet-QSparse decode serves one token per generation request (speculative "
                    "multi-token rows are not supported)"
                )
            rows = slice(nctx_tok, num_tokens)
            tau, cap = self._layer_budget(attention, manager, q.device)
            jqs_decode_attention(
                q3[rows],
                pool,
                md.jqs_block_table,
                md.jqs_req_idx[rows],
                md.jqs_kv_lens_per_token[rows],
                sm_scale=sm_scale,
                output=out[rows],
                sparse=params.sparse_decode,
                tau=tau,
                cap_tok=cap,
                union_blocks=params.union_blocks,
                union_frac=params.union_frac,
                union_min=params.union_min,
                select_iters=params.select_iters,
                max_live_blocks=md.jqs_max_live_blocks,
                **bfk,
                **({"kv_store": store} if fuse_store else {}),
            )
            logger.info_once(
                f"Jet-QSparse: decode served by "
                f"{'scan -> select -> gather' if params.sparse_decode else 'the dense NVFP4 decode'} on the "
                f"{'CuTe DSL' if pool.kernels == 'cute' else 'Triton'} kernels (D={d}, union_blocks="
                f"{params.union_blocks}, union_frac={params.union_frac}, budget_file={params.budget_file}, "
                f"rho={params.rho})",
                key="jqs_decode_active",
            )

        o = out.reshape(num_tokens, h * d)
        if output_gate is not None:
            o = attention.apply_output_gate(o, output_gate)
        return o


register_attention_sparse_hooks("jqsparse", JQSparseHooks)

__all__ = ["JQSparseHooks"]
