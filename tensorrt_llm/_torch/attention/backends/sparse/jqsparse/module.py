# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse module-layer integration: every attention call of every attention layer.

The KV cache of these layers holds packed NVFP4 rows (``cache_manager.py``), so the regular
attention kernels never run on them. Per call:

1. the rows' post-RoPE K and V are NVFP4-packed and written into the pool (the reference's
   ``write_prefill_kv`` / ``append_decode_kv``: the K/V a later step reads are exactly these bytes);
2. the queries are NVFP4-packed (the reference packs Q every step and in prefill);
3. context rows: native NVFP4 causal attention over the pool (prefix + chunk; the reference's
   native prefill, ``SMPA_PREFILL_BACKEND=native``), through the trtllm-gen context FMHA on f16
   expansions of the NVFP4 values (``prefill="fmha"``) or the Triton kernel (``prefill="native"``);
   ``prefill="fp8"`` (``prefill_fp8.py``): the context rows of requests served in FP8 go to the transient FP8
   arena instead of step 1's pool write, attend their FP8 prefix + chunk with the trtllm-gen FP8 context
   attention, and the step of a request's last chunk converts its FP8 rows into its NVFP4 pool pages; requests
   without arena pages run the ``fmha`` path; ``prefill_fp8_mode="dual"``: step 1's pool write is kept for every
   row (exactly the ``fmha`` path's) next to the FP8 arena write, and nothing is converted;
4. generation rows: dense NVFP4 decode, or scan -> select -> gather (``decode="sparse"``);
5. the model's output gate, if any.

``JQS_CHECK=1`` (eager only; run without CUDA graphs) compares the first decode row of the first
``JQS_CHECK_STEPS`` checked steps of each layer against float64 references built from the pool
contents; ``JQS_LOG_KAPPA=<n>`` keeps device counters of fetched / live blocks (and, two-level, of the
shortlisted blocks: ``KAPPA1``) and prints the running kappa every ``n`` eager attention calls of layer 0's
ordinal.

Accuracy options (``params.JQSparseParams``; all off = the steps above, unchanged): ``transform_file`` transforms
q right after the split and k / v INSIDE the store kernels of step 1 (``transform.py``; the mean-only transform
touches no query and no output: no extra launch at all) -- everything below sees q' / k' / v' -- and, with
``rotate_v``, the decode merges write ``o = H^T o'`` directly (fused) while the prefill writes o' in f32 and it is
rotated back into the output; ``transform_fold`` folds the
Hadamard (and ``s``) into the projections at weight load (``fold.py``, ``post_load_weights``) and keeps only the
rotated mean at runtime; ``scale_search`` / ``global_scale`` change the
K / V pack (step 1); ``q_precision="full"`` gives steps 3-4 the full-precision query except the scan;
``q_precision="nvfp4x2"`` gives step 4's gather / dense decode the two-term NVFP4 query and step 3 the full-precision
query;
``bf16_blocks`` (``sink`` / ``current`` / ``sink_current`` / ``sink_window`` R) also copies the rows of the kept blocks
(block 0 and / or the W most recent blocks, ``params.bf16_layout``) into the layer's bf16 side buffer at step 1
(``bf16_blocks.py``; slot table ``jqs_side_slot`` from the metadata) and steps 3-4 read those blocks from it.
``prefill="fp8"`` with ``prefill_fp8_mode="dual"`` composes with every option: step 1 is the store above, verbatim (the
NVFP4 pool and the bf16 side buffer get exactly the fmha path's bytes), the FP8 arena gets the RAW k / v and the FP8
prefill attention runs on the RAW query (no inverse rotation of its rows); ``"convert"`` refuses every option (its
conversion would skip them; ``params.py``).
``JQS_GS_CALIB_OUT=<path>`` (a calibration pass at tensor-parallel size 1; eager runs recommended) records the running
amax of the K / V rows each attention layer packs (per KV head, after any transform: what ``global_scale="tensor"``
needs) and writes a ``global_scale_file`` every 64 eager calls and at exit; ``JQS_GS_MARGIN`` scales a calibrated amax
before it becomes a global scale.
``JQS_POOL_HASH=1`` (eager) prints, at each request's first decode step, a digest of its packed prompt rows
per layer (``JQS_POOL_HASH``: the decode cache that prefill left, comparable across prefill modes);
``JQS_MEM_PROBE=1`` prints, per context step, the CUDA caching allocator's peak over the step's attention layers and
the largest transient of one attention block (store + prefill attention) (``JQS_MEM_PROBE``; not in the KV-cache
estimation run).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

import torch

from tensorrt_llm._torch.attention.backends.interface import PredefinedAttentionMask
from tensorrt_llm.logger import logger

from ..hooks import AttentionSparseHooks, register_attention_sparse_hooks
from . import quant as Q
from .kernels import (_RCP_2688, jqs_decode_attention, jqs_page_stats, jqs_prefill_attention,
                      jqs_prefill_attention_fmha, jqs_store_kv, pack_store_fused_enabled, shortlist_tensors)
from .bf16_blocks import bf16_key_mask, kept_blocks, pool_layout, reference_overlay
from .metadata import JQSparseAttentionMetadata
from .params import JQS_BLOCK
from .summary import jqs_summarize
from .select import union_budget

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata

_CHECK = os.environ.get("JQS_CHECK") == "1"
_CHECK_MAX_STEPS = int(os.environ.get("JQS_CHECK_STEPS", "4"))
_CHECK_EVERY = int(os.environ.get("JQS_CHECK_EVERY", "0"))
_CHECK_MIN_LEN = int(os.environ.get("JQS_CHECK_MIN_LEN", "256"))
_LOG_KAPPA = int(os.environ.get("JQS_LOG_KAPPA", "0") or 0)
# JQS_CALIB_DIR=<dir> (eager run): per decode row and query head, the fraction of the context, in
# 16-key pages, needed to keep the omitted attention mass <= tau (the reference's "per-head token
# demand" at "page 16"), for each tau of JQS_CALIB_TAUS; samples saved per layer (calibrate.py fits it)
_CALIB_DIR = os.environ.get("JQS_CALIB_DIR") or None
_CALIB_TAUS = [float(x) for x in os.environ.get("JQS_CALIB_TAUS", "0.0625,0.125,0.25,0.5").split(",")]
_CALIB_MIN_LEN = int(os.environ.get("JQS_CALIB_MIN_LEN", "1024"))
_CALIB_PAGE = 16
_calib: dict = {}
if _CALIB_DIR:
    import atexit

    atexit.register(lambda: flush_calibration())

# JQS_FP8_AUDIT=1 (prefill="fp8"): per attention layer, the range of the q / k / v rows that go to FP8 -- amax / s,
# the fraction of elements that saturate (> 448 after the scale) or land in e4m3's subnormal range (< 2^-6), and the
# power-of-two scale that would put the amax in (112, 224] -- printed at exit (device accumulators, no host syncs)
_FP8_AUDIT = os.environ.get("JQS_FP8_AUDIT") == "1"
_fp8_audit: dict = {}
if _FP8_AUDIT:
    import atexit

    atexit.register(lambda: _print_fp8_audit())

# JQS_POOL_HASH=1 (eager): per layer, a digest of each request's packed prompt rows at its first decode step
_POOL_HASH = os.environ.get("JQS_POOL_HASH") == "1"
_pool_hashed: dict = {}
# JQS_MEM_PROBE=1: per context step, the allocator's peak over the step's attention layers and the largest transient
# of one attention block (printed at the step's last attention layer)
_MEM_PROBE = os.environ.get("JQS_MEM_PROBE") == "1"
_mem_step: dict = {}

_TABLES: dict = {}
_KAPPA: dict = {}
_check_counts: dict = {}
_step_counts: dict = {}
# global-scale calibration pass (JQS_GS_CALIB_OUT): per layer the running amax of the packed K / V rows per KV head
_GS_CALIB_OUT = os.environ.get("JQS_GS_CALIB_OUT") or None
_GS_MARGIN = float(os.environ.get("JQS_GS_MARGIN", "1.0") or 1.0)
_gs_calib: dict = {}
_gs_layers: list = []
if _GS_CALIB_OUT:
    import atexit

    atexit.register(lambda: flush_gs_calibration())
if _LOG_KAPPA:
    import atexit

    # the periodic print needs JQS_LOG_KAPPA context steps; short-prompt workloads batch many prefills per step,
    # so a process can end before its first print: report the totals at exit as well
    atexit.register(lambda: _print_kappa("final"))


def _has_rope(attention: "Attention") -> bool:
    pe = getattr(attention, "pos_embd_params", None)
    return pe is not None and (pe.type.is_rope() or pe.type.is_mrope())


def _budget_table(params, device):
    """``(tau [L, Hq], cap [L, Hq])`` on ``device`` for the params' table and rho (cached)."""
    key = (params.budget_file, params.rho, params.tau_map, str(device))
    hit = _TABLES.get(key)
    if hit is not None:
        return hit
    tau0, cap, meta = Q.load_budget_table(params.budget_file)
    tau, s, rho, notes = Q.budget_from_table(tau0, params.rho, params.tau_map)
    for n in notes:
        logger.warning(f"Jet-QSparse budget: {n}")
    logger.info(
        f"Jet-QSparse: SPARSE decode ON: table={params.budget_file} RHO={rho:.6f} (attention mass retained, "
        f"REQUESTED) map={params.tau_map} s={s:.6f} tau{tuple(tau.shape)} mean_tau={float(tau.mean()):.6f} "
        f"max_tau={float(tau.max()):.6f} mean_tau0={float(tau0.mean()):.4f} cap_tok mean={float(cap.mean()):.4f} "
        f"(binds => realised < rho) meta={meta}")
    out = (tau.to(device).contiguous(), cap.to(device).contiguous())
    _TABLES[key] = out
    return out


class JQSparseHooks(AttentionSparseHooks):
    """Typed Jet-QSparse adapter for the shared Attention module."""

    def __init__(self) -> None:
        self._budget: Optional[tuple] = None
        self._shortlist: Optional[tuple] = None
        self._dummy: Optional[torch.Tensor] = None
        # accuracy options, resolved at the layer's first forward: the transform (False = none), the file's own entry
        # (its k_amax / v_amax serve global_scale="tensor" even when the runtime transform is the identity) and the
        # fixed global scales [2, KV] of global_scale="tensor"
        self._xf = None
        self._xf_src = None
        self._gs: Optional[torch.Tensor] = None
        # transform_fold: what fold.fold_attention_weights did to this layer's weights at load (None = not folded)
        self._fold: Optional[dict] = None

    def initialize(self, attention: "Attention") -> None:
        # tables are read at the first forward: initialize() runs during meta-device construction
        self._layer_idx = attention.layer_idx

    def post_load_weights(self, attention: "Attention") -> None:
        """``transform_fold``: fold the transform file's Hadamard (and ``s``) of this layer into its qkv / o
        projections, once the checkpoint weights are loaded (``Attention.post_load_weights``; ``fold.py``)."""
        params = attention.sparse_params
        if not getattr(params, "transform_fold", False) or self._fold is not None:
            return
        from .fold import fold_attention_weights

        tp_size, tp_rank = self._tp(attention)
        self._fold = fold_attention_weights(attention, params.transform_file, tp_size=tp_size, tp_rank=tp_rank)
        st = self._fold["stats"]
        logger.info(f"Jet-QSparse transform_fold layer {attention.layer_idx}: folded ordinal={self._fold['ordinal']} "
                    f"hadamard_seed={self._fold['seed']} rotate_v={self._fold['rotate_v']} s={self._fold['has_s']} "
                    f"into qkv_proj{' / o_proj' if self._fold['rotate_v'] else ''}; weight rounding (rel. Frobenius "
                    f"error of the {attention.qkv_proj.weight.dtype} weights vs float64): "
                    + " ".join(f"{k}={v['rel_fro']:.2e}" for k, v in st.items()))

    # ------------------------------------------------------------------------ helpers --
    @staticmethod
    def _check_supported(attention_mask, attention_window_size, attention_mask_data, attention_sinks,
                         relative_attention_bias, relative_attention_max_distance, has_lora) -> None:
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

    def _layer_budget(self, attention: "Attention", manager, device):
        params = attention.sparse_params
        if self._budget is not None:
            return self._budget
        if params.static_budget or not params.sparse_decode:
            h = attention.num_heads
            z = torch.zeros(h, dtype=torch.float32, device=device)
            self._budget = (z, torch.ones(h, dtype=torch.float32, device=device))
            return self._budget
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Jet-QSparse budget first requested inside CUDA-graph capture")
        tau, cap = _budget_table(params, device)
        layers = sorted(manager.jqs_sparse_layer_ids)
        if tau.shape[0] != len(layers):
            raise ValueError(
                f"Jet-QSparse budget table {params.budget_file} has {tau.shape[0]} layer rows but the model has "
                f"{len(layers)} attention layers {layers[:12]} -- wrong table for this model")
        if tau.shape[1] != attention.num_heads:
            raise ValueError(f"budget table has {tau.shape[1]} heads per row, layer has {attention.num_heads}")
        ordinal = layers.index(attention.layer_idx)
        self._budget = (tau[ordinal].contiguous(), cap[ordinal].contiguous())
        return self._budget

    def _layer_shortlist(self, attention: "Attention", device):
        """``(tau, cap_tok)`` of the adaptive shortlist's level-1 rule (``shortlist_omit`` per head, no cap), built
        once per layer so that the decode graph replays stable addresses; ``(None, None)`` when not adaptive."""
        params = attention.sparse_params
        if self._shortlist is not None:
            return self._shortlist
        if params.ranking == "exact" or params.static_budget or params.shortlist_omit <= 0.0:
            self._shortlist = (None, None)
        else:
            self._shortlist = shortlist_tensors(attention.num_heads, params.shortlist_omit, device)
        return self._shortlist

    @staticmethod
    def _tp(attention: "Attention") -> tuple:
        return int(getattr(attention, "tp_size", 1) or 1), int(getattr(attention, "tp_rank", 0) or 0)

    def _layer_transform(self, attention: "Attention", manager, device):
        """The layer's ``JQSLayerTransform`` (``transform_file``), or None; built once (stable addresses)."""
        if self._xf is not None:
            return self._xf or None
        params = attention.sparse_params
        if not params.transform_file:
            self._xf = False
            return None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Jet-QSparse transform first requested inside CUDA-graph capture")
        from .transform import load_layer_transform

        tp_size, tp_rank = self._tp(attention)
        xf = load_layer_transform(params.transform_file, sorted(manager.jqs_sparse_layer_ids), attention.layer_idx,
                                  head_dim=attention.head_dim, num_kv_heads=attention.num_key_value_heads,
                                  device=device, tp_size=tp_size, tp_rank=tp_rank)
        self._xf_src = xf
        if getattr(params, "transform_fold", False):
            # the projections already apply H diag(s) / H diag(1/s) / H (and o_proj H^T): only the rotated mean stays
            if self._fold is None:
                raise RuntimeError(
                    f"Jet-QSparse transform_fold=True but layer {attention.layer_idx}'s weights were not folded at load "
                    f"(Attention.post_load_weights -> JQSparseHooks.post_load_weights did not run): refusing to apply "
                    f"the folded runtime transform to unfolded projections")
            if self._fold["ordinal"] != xf.ordinal or self._fold["seed"] != xf.seed:
                raise RuntimeError(f"Jet-QSparse transform_fold layer {attention.layer_idx}: folded {self._fold} but the "
                                   f"file's entry is ordinal {xf.ordinal} seed {xf.seed}")
            full = xf
            xf = full.folded_residual()
            logger.info(f"Jet-QSparse transform layer {attention.layer_idx}: FOLDED ({full.describe()}); runtime = "
                        f"{xf.describe()} ({params.transform_file})")
        else:
            logger.info(f"Jet-QSparse transform layer {attention.layer_idx}: {xf.describe()} ({params.transform_file})")
        if not (xf.transforms_q or xf.transforms_k or xf.rotate_v):  # the identity: nothing to run
            self._xf = False
            return None
        self._xf = xf
        return xf

    def _layer_gscale(self, attention: "Attention", manager, device) -> Optional[torch.Tensor]:
        """``global_scale="tensor"``: the layer's fixed global scales f32 ``[2, KV]`` (K, V) = ``margin * amax / 2688``
        from the calibrated amax: an explicit ``global_scale_file``'s, else the transform file's ``k_amax`` /
        ``v_amax`` (the source is logged)."""
        params = attention.sparse_params
        if params.global_scale != "tensor":
            return None
        if self._gs is not None:
            return self._gs
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Jet-QSparse global scales first requested inside CUDA-graph capture")
        from .transform import load_layer_amax

        tp_size, tp_rank = self._tp(attention)
        layers = sorted(manager.jqs_sparse_layer_ids)
        kvh = attention.num_key_value_heads
        amax, src = None, None
        if params.global_scale_file:  # explicit: wins over the amax a transform file may carry
            amax = load_layer_amax(params.global_scale_file, layers, attention.layer_idx, num_kv_heads=kvh,
                                   tp_size=tp_size, tp_rank=tp_rank)
            src = params.global_scale_file
        if amax is None:
            self._layer_transform(attention, manager, device)
            xf = self._xf_src  # the file's entry (the runtime transform may be the identity / the folded residual)
            if xf is not None and xf.k_amax is not None and xf.v_amax is not None:
                amax, src = (xf.k_amax, xf.v_amax), params.transform_file
        if amax is None:
            raise ValueError(f"Jet-QSparse global_scale='tensor': no k_amax / v_amax for layer {attention.layer_idx} "
                             f"(transform_file={params.transform_file}, global_scale_file={params.global_scale_file})")
        a = torch.stack([amax[0].float(), amax[1].float()]) * _GS_MARGIN  # [2, KV]
        gs = a * float(_RCP_2688)  # the packer's amax / (6 * 448)
        gs = torch.where(gs > 0, gs, torch.ones_like(gs))
        logger.info(f"Jet-QSparse global_scale='tensor' layer {attention.layer_idx}: k_amax={amax[0].tolist()} "
                    f"v_amax={amax[1].tolist()} margin={_GS_MARGIN} ({src})")
        self._gs = gs.to(device=device, dtype=torch.float32).contiguous()
        return self._gs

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
        manager = attn_metadata.kv_cache_manager
        if manager is None:
            return None  # no KV cache (e.g. a profiling forward): dense, nothing cached
        if not isinstance(attn_metadata, JQSparseAttentionMetadata) or not attn_metadata.jqs_has_local_layers:
            raise RuntimeError("Jet-QSparse layers need JQSparseAttentionMetadata (the pool is packed NVFP4)")
        md = attn_metadata
        if attention.rope_fusion and _has_rope(attention):
            raise ValueError("Jet-QSparse packs the post-RoPE key, but this attention module fuses RoPE into "
                             "the backend. Use an attention class that applies RoPE before the backend.")
        self._check_supported(attention_mask, attention_window_size, attention_mask_data, attention_sinks,
                              relative_attention_bias, relative_attention_max_distance, has_lora)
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
        # accuracy options (all off: every value below is the plain path's)
        xf = self._layer_transform(attention, manager, q.device)
        # the model's own query (prefill="fp8": the FP8 prefill attention runs on the raw q / k / v -- the transform is
        # exact, so the raw attention is the transformed one rotated back: no inverse rotation on those rows)
        q_raw = q3
        if xf is not None:  # q' (f32) for every consumer below; k' / v' inside the store kernels (fused, no launch)
            q3 = xf.apply_q(q3)
        # with rotate_v: the decode merges write o = H^T o' straight into `out` (fused); the prefill writes o' (f32) and
        # it is rotated back into `out` after
        rot = xf is not None and xf.rotate_v
        q_full = params.q_precision == "full"
        q_x2 = params.q_precision == "nvfp4x2"
        gscale = self._layer_gscale(attention, manager, q.device)
        if params.accuracy_options:
            logger.info_once(f"Jet-QSparse accuracy options: {params.accuracy_options}", key="jqs_accuracy_options")
        eager = not torch.cuda.is_current_stream_capturing()
        if _GS_CALIB_OUT and eager:
            _gs_calib_update(attention, manager, *(xf.forward_kv(k3, v3) if xf is not None else (k3, v3)))
        k_raw = None
        if _CHECK and eager:  # the current row's key as packed (after any transform)
            k_raw = k3[md.num_ctx_tokens:num_tokens][:1]
            k_raw = (xf.forward_kv(k_raw, v3[md.num_ctx_tokens:num_tokens][:1])[0] if xf is not None else k_raw).clone()
        # bf16_blocks: block 0 and / or each request's most recent blocks also in the bf16 side buffer
        bf_slot = None
        if params.bf16_blocks != "none":
            bf_slot = getattr(md, "jqs_side_slot", None)
            if bf_slot is None or getattr(pool, "bf16", None) is None:
                raise RuntimeError(f"Jet-QSparse bf16_blocks={params.bf16_blocks!r} needs the cache manager's bf16 side "
                                   "buffer and the metadata's jqs_side_slot (a Jet-QSparse V2 manager built with the "
                                   "option)")
        bfk = {"bf16_slot": bf_slot} if bf_slot is not None else {}
        # prefill="fp8": the step's FP8 plan when a context request uses the transient FP8 arena (else None: the step
        # is today's path, with the FMHA plan for every context request)
        fp8_plan = md.jqs_fp8_plan if (params.prefill == "fp8" and md.num_contexts > 0) else None
        probe = (_MEM_PROBE and md.num_ctx_tokens > 0 and eager
                 and not getattr(manager, "is_estimating_kv_cache", False))
        if probe:
            a0 = _mem_probe_begin(md, manager)
        # 1. this call's K/V rows, packed, into the pool (+ the block summaries of the touched blocks)
        # (with bf16_blocks the same launch writes the rows of the kept blocks into the bf16 side buffer)
        store = dict(k=k3, v=v3, block_table=md.jqs_block_table, req_idx=md.jqs_req_idx[:num_tokens],
                     positions=md.jqs_positions[:num_tokens], scale_search=params.scale_search, gscale=gscale,
                     **({"xform": xf} if xf is not None else {}),
                     **({"side": (bf_slot, md.jqs_kv_lens_per_token[:num_tokens])} if bf_slot is not None else {}))
        # a pure decode step (no context rows read the pool before the decode; no block summaries to refresh after the
        # store): the store runs inside the decode's query-pack launch (kernels.jqs_qpack_store, the CuTe
        # _jqs_cute_qpack_store_kernel; the same bytes, one launch less)
        fuse_store = (pack_store_fused_enabled() and md.num_ctx_tokens == 0 and md.num_contexts == 0
                      and pool.summ is None)
        if fp8_plan is not None:
            # dual: this exact store (every option) + the raw rows into the FP8 arena; convert: the FP8-served context
            # rows into the arena, the other rows packed (convert refuses every accuracy option, params.py)
            _store_fp8_step(attention.layer_idx, md, pool, manager.jqs_prefill_arena, fp8_plan, k3, v3, num_tokens,
                            store)
        elif not fuse_store:
            jqs_store_kv(pool=pool, **store)
            if pool.summ is not None:
                _summarize_stored(md, pool, num_tokens)
        # 2-3. context rows: native NVFP4 attention over the pool
        nctx_tok, nctx = md.num_ctx_tokens, md.num_contexts
        if nctx > 0 and nctx_tok > 0:
            qf = {"q_full": True} if (q_full or q_x2) else {}  # nvfp4x2: prefill precision is free -> full query
            if fp8_plan is not None:
                # the requests that fall back: exactly the fmha path's call on their rows (q', options, bf16 blocks,
                # the output rotated back with rotate_v); the FP8-served ones: FP8 attention on the raw q / k / v
                _prefill_fp8_step(attention, md, pool, manager.jqs_prefill_arena, fp8_plan, q3, q_raw, out, sm_scale,
                                  inverse=xf if rot else None, fmha_kw=dict(**qf, **bfk))
                if _CHECK and eager:
                    _prefill_check_fp8(attention, md, pool, manager.jqs_prefill_arena, fp8_plan, q_raw, k3, v3, out,
                                       sm_scale, xf=xf, gscale=gscale, bf_slot=bf_slot)
            else:
                o_ctx = out[:nctx_tok] if not rot else torch.empty((nctx_tok, h, d), dtype=torch.float32,
                                                                     device=q.device)
                if params.prefill in ("fmha", "fp8"):
                    if md.jqs_fmha_plan is None:
                        raise RuntimeError("Jet-QSparse prefill='fmha' needs the step's FMHA page plan (metadata)")
                    jqs_prefill_attention_fmha(q3[:nctx_tok], pool, md.jqs_block_table, md.jqs_ctx_req[:nctx],
                                               md.jqs_fmha_plan, sm_scale=sm_scale, output=o_ctx, **qf, **bfk)
                else:
                    jqs_prefill_attention(
                        q3[:nctx_tok], pool, md.jqs_block_table, md.jqs_ctx_req[:nctx], md.jqs_ctx_cu[:nctx],
                        md.jqs_ctx_len[:nctx], md.jqs_ctx_cached[:nctx], md.jqs_max_ctx_len, sm_scale=sm_scale,
                        output=o_ctx, **qf, **bfk)
                if _CHECK and eager:
                    _prefill_check(attention, md, pool, q3, o_ctx, sm_scale, q_full or q_x2, bf_slot)
                if rot:  # o = H^T o'
                    xf.inverse_output(o_ctx, out[:nctx_tok])
            if fp8_plan is not None and fp8_plan.n_fp8:
                s_q, s_k, s_v = manager.jqs_prefill_arena.scales(attention.layer_idx)
                how = ("converted to the NVFP4 pool at the end of each request's prefill"
                       if manager.jqs_prefill_arena.mode == "convert" else
                       "the NVFP4 pool (and the bf16 side buffer) written at store time as prefill='fmha' writes them "
                       "(dual, every accuracy option), no conversion")
                logger.info_once(
                    f"Jet-QSparse: prefill served by the trtllm-gen FP8 context attention (Q/K/V e4m3, O bf16) over "
                    f"the transient FP8 arena of the raw K/V (D={d}, layer {attention.layer_idx} scales q/k/v = "
                    f"{s_q}/{s_k}/{s_v}); {how}", key="jqs_prefill_fp8_active")
            else:
                how = ("the trtllm-gen context FMHA on f16 expansions of the NVFP4 values"
                       if params.prefill in ("fmha", "fp8") else "native NVFP4 attention (Triton)")
                logger.info_once(
                    f"Jet-QSparse: prefill served by {how} over the packed pool "
                    f"(row {pool.head_bytes // JQS_BLOCK} B per token and KV head, D={d})",
                    key="jqs_prefill_active")
        if probe:
            _mem_probe_end(md, manager, attention.layer_idx, a0, fp8_plan)
        # 4. generation rows
        ngen_tok, ngen = num_tokens - nctx_tok, md.num_seqs - nctx
        if ngen_tok > 0:
            if _POOL_HASH and not torch.cuda.is_current_stream_capturing():
                _pool_hash(attention.layer_idx, md, pool, nctx, ngen)
            if ngen_tok != ngen:
                raise NotImplementedError("Jet-QSparse decode serves one token per generation request "
                                          "(speculative multi-token rows are not supported)")
            rows = slice(nctx_tok, num_tokens)
            tau, cap = self._layer_budget(attention, manager, q.device)
            sl_tau, sl_cap = self._layer_shortlist(attention, q.device)
            check = _CHECK and not torch.cuda.is_current_stream_capturing()
            res = jqs_decode_attention(
                q3[rows], pool, md.jqs_block_table, md.jqs_req_idx[rows], md.jqs_kv_lens_per_token[rows],
                sm_scale=sm_scale, output=out[rows], sparse=params.sparse_decode, tau=tau, cap_tok=cap,
                union_blocks=params.union_blocks, union_frac=params.union_frac, union_min=params.union_min,
                select_iters=params.select_iters,
                return_selection=check or bool(_LOG_KAPPA), max_live_blocks=md.jqs_max_live_blocks,
                ranking=params.ranking, shortlist_factor=params.shortlist_factor,
                shortlist_frac=params.shortlist_frac, shortlist_min=params.shortlist_min,
                shortlist_omit=params.shortlist_omit, shortlist_tau=sl_tau, shortlist_cap=sl_cap,
                tail_mass=params.tail_mass, shortlist_blocks=params.shortlist_blocks,
                **({"q_full": True} if q_full else {}), **({"q_x2": True} if q_x2 else {}), **bfk,
                **({"inverse": xf} if rot else {}), **({"kv_store": store} if fuse_store else {}))
            if _CALIB_DIR and not torch.cuda.is_current_stream_capturing():
                _calibrate(attention, md, pool, q3[rows], rows, sm_scale)
            if check or _LOG_KAPPA:
                _, sel = res
                if _LOG_KAPPA and params.sparse_decode:
                    _accumulate_kappa(attention.layer_idx, sel["cnt"][:ngen], md.jqs_kv_lens_per_token[rows], kvh,
                                      sel["cnt1"][:ngen] if "cnt1" in sel else None)
                if check:
                    _reference_check(attention, md, pool, q3[rows], out[rows], sel, sm_scale, tau, cap, k_raw,
                                     q_full=q_full, gscale=gscale, bf_slot=bf_slot, q_x2=q_x2,
                                     inv_seed=xf.seed if rot else None)
            logger.info_once(
                f"Jet-QSparse: decode served by {'scan -> select -> gather (sparse PV)' if params.sparse_decode else 'dense NVFP4'} "
                f"on the {'CuTe-DSL tcgen05' if pool.kernels == 'cute' else 'Triton'} kernels "
                f"(decode_kernels={params.decode_kernels}, D={d}; union_blocks={params.union_blocks}, "
                f"union_frac={params.union_frac}, union_min={params.union_min}, ranking={params.ranking}, "
                f"shortlist_factor={params.shortlist_factor}, shortlist_blocks={params.shortlist_blocks}, "
                f"shortlist_frac={params.shortlist_frac}, "
                f"shortlist_min={params.shortlist_min}, shortlist_omit={params.shortlist_omit}, "
                f"tail_mass={params.tail_mass}, "
                f"iters={params.select_iters}, table={params.budget_file}, rho={params.rho})",
                key="jqs_decode_active")
            if nctx > 0:
                logger.info_once("Jet-QSparse: decode rows of mixed prefill+decode batches are served by Jet-QSparse",
                                 key="jqs_mixed_decode_active")
        if _LOG_KAPPA and nctx > 0 and not torch.cuda.is_current_stream_capturing():
            _maybe_print_kappa(attention.layer_idx)
        o = out.reshape(num_tokens, h * d)
        if output_gate is not None:
            o = attention.apply_output_gate(o, output_gate)
        return o


# ------------------------------------------------------------------------------ kappa --
def _accumulate_kappa(layer: int, cnt: torch.Tensor, kv_lens: torch.Tensor, kvh: int,
                      cnt1: Optional[torch.Tensor] = None) -> None:
    """Per layer: fetched blocks, live blocks, layer-steps, shortlisted blocks (two-level; else 0), layer-steps
    with a shortlist."""
    st = _KAPPA.get(layer)
    if st is None:
        if torch.cuda.is_current_stream_capturing():
            return
        st = torch.zeros(5, dtype=torch.float64, device=cnt.device)
        _KAPPA[layer] = st
    st[0] += cnt.to(torch.float64).sum()
    st[1] += ((kv_lens.to(torch.int64) + JQS_BLOCK - 1) // JQS_BLOCK).to(torch.float64).sum() * kvh
    st[2] += 1.0
    if cnt1 is not None:
        st[3] += cnt1.to(torch.float64).sum()
        st[4] += 1.0


def _maybe_print_kappa(layer: int) -> None:
    first = min(_KAPPA) if _KAPPA else None
    if first is None or layer != first:
        return
    n = _step_counts.get("kappa_prints", 0) + 1
    _step_counts["kappa_prints"] = n
    if n % _LOG_KAPPA:
        return
    _print_kappa()


def _print_kappa(tag: str = "") -> None:
    if not _KAPPA:
        return
    try:
        tot = torch.stack(list(_KAPPA.values())).sum(0).tolist()
    except RuntimeError:  # CUDA context already gone at interpreter exit
        return
    # KAPPA1 = shortlisted / live blocks (the two-level ranking's level-1 pick; every layer-step of such runs
    # has a shortlist, so the live-block denominator is the same)
    sl = f" KAPPA1 = {tot[3] / max(tot[1], 1.0):.4f} (shortlisted blocks / live blocks)" if tot[4] > 0 else ""
    print(f"[jqsparse] KAPPA = {tot[0] / max(tot[1], 1.0):.4f}  (fetched blocks / live blocks, "
          f"{int(tot[2])} layer-steps){sl}{' ' + tag if tag else ''}", flush=True)


def kappa_totals() -> Optional[tuple]:
    """(fetched blocks, live blocks, layer-steps, shortlisted blocks, layer-steps with a shortlist) so far, or
    None."""
    if not _KAPPA:
        return None
    t = torch.stack(list(_KAPPA.values())).sum(0).tolist()
    return tuple(t)


# ------------------------------------------------------------------------ calibration --
def _calibrate(attention, md, pool, q_dec, rows, sm_scale) -> None:
    kvl = md.jqs_kv_lens_per_token[rows]
    keep = (kvl >= _CALIB_MIN_LEN).nonzero().flatten()
    if keep.numel() == 0:
        return
    h, kvh = attention.num_heads, attention.num_key_value_heads
    g = h // kvh
    bm, bl = jqs_page_stats(q_dec[keep], pool, md.jqs_block_table, md.jqs_req_idx[rows][keep], kvl[keep],
                            sm_scale=sm_scale, sub=_CALIB_PAGE)
    m = bm[..., :g].double()  # [n, KV, NP, g]
    l = bl[..., :g].double()
    w = torch.exp2(m - m.amax(2, keepdim=True)) * l
    P = (w / w.sum(2, keepdim=True).clamp_min(1e-300)).permute(0, 1, 3, 2).reshape(keep.numel(), h, -1)
    Ps, _ = P.sort(-1, descending=True)
    omitted = (1.0 - Ps.cumsum(-1)).clamp_min(0.0)
    L = kvl[keep].double()[:, None]
    frac = [(((omitted > tau).sum(-1) + 1) * _CALIB_PAGE).double().clamp(max=L) / L for tau in _CALIB_TAUS]
    sample = torch.stack(frac, -1).float().cpu()  # [n, H, ntau]
    st = _calib.setdefault(attention.layer_idx, {"samples": [], "lens": [], "calls": 0})
    st["samples"].append(sample)
    st["lens"].append(kvl[keep].cpu())
    st["calls"] += 1
    if st["calls"] % 8 == 0:
        _save_calib(attention.layer_idx)


def _save_calib(layer: int) -> None:
    st = _calib[layer]
    os.makedirs(_CALIB_DIR, exist_ok=True)
    path = os.path.join(_CALIB_DIR, f"layer_{layer}.pt")
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save({"layer": layer, "taus": _CALIB_TAUS, "page": _CALIB_PAGE,
                "samples": torch.cat(st["samples"]), "lens": torch.cat(st["lens"])}, tmp)
    os.replace(tmp, path)


def flush_calibration() -> None:
    for layer in list(_calib):
        _save_calib(layer)


# ------------------------------------------------------------ global-scale calibration pass --
def _gs_calib_update(attention, manager, k3: torch.Tensor, v3: torch.Tensor) -> None:
    """``JQS_GS_CALIB_OUT``: fold this call's K / V rows (after any transform: the values the packer sees) into the
    layer's running amax per KV head (device-side; written out by ``flush_gs_calibration``)."""
    if k3.shape[0] == 0:
        return
    if not _gs_layers:
        if int(getattr(attention, "tp_size", 1) or 1) > 1:
            # every rank would write its local KV heads to the one path, and a file of local heads loads silently
            # on the other ranks of the same tp_size; the tp_size 1 file (all KV heads) serves any tp_size
            raise RuntimeError("Jet-QSparse JQS_GS_CALIB_OUT: run the global-scale calibration pass at "
                               "tensor_parallel_size 1 (its per-KV-head amax file serves any tp_size)")
        _gs_layers.extend(sorted(manager.jqs_sparse_layer_ids))
    cur = torch.stack([k3.detach().abs().amax(dim=(0, 2)).float(), v3.detach().abs().amax(dim=(0, 2)).float()])
    st = _gs_calib.get(attention.layer_idx)
    if st is None:
        _gs_calib[attention.layer_idx] = [cur, 0]
        st = _gs_calib[attention.layer_idx]
    else:
        torch.maximum(st[0], cur, out=st[0])
    st[1] += int(k3.shape[0])
    calls = _step_counts.get("gs_calib", 0) + 1
    _step_counts["gs_calib"] = calls
    if calls % 64 == 0:  # often: atexit may not run in a launcher-managed worker
        flush_gs_calibration()


def flush_gs_calibration() -> None:
    """Write the ``global_scale_file`` of the calibration pass: ``{"attn_layers": [...], "per_layer": {ordinal:
    {"k_amax": [KV], "v_amax": [KV], "rows": n}}}`` (layers that never ran are left out)."""
    if not _GS_CALIB_OUT or not _gs_calib or not _gs_layers:
        return
    from .transform import save_layer_file

    try:
        per = {}
        for layer, (a, n) in _gs_calib.items():
            a = a.cpu()
            per[_gs_layers.index(layer)] = {"k_amax": a[0].clone(), "v_amax": a[1].clone(), "rows": int(n)}
    except RuntimeError:  # CUDA context already gone at interpreter exit
        return
    d = os.path.dirname(_GS_CALIB_OUT)
    if d:
        os.makedirs(d, exist_ok=True)
    save_layer_file(_GS_CALIB_OUT, _gs_layers, per,
                    notes=f"Jet-QSparse global-scale calibration pass (JQS_GS_CALIB_OUT): running amax of the packed "
                          f"K / V rows per KV head; layers {sorted(_gs_calib)}")


# ------------------------------------------------------------------------ diagnostics --
def _gather_rows(pool, block_table_row: torch.Tensor, n: int, role: int):
    """Packed rows ``[0, n)`` of one request, role 0 = K, 1 = V -> (codes [KV, n, D/2], sc e4m3
    [KV, n, D/16], gs [KV, n])."""
    d, kvh = pool.head_dim, pool.num_kv_heads
    nb = (n + JQS_BLOCK - 1) // JQS_BLOCK
    slots = block_table_row[:nb].long()
    page = pool.u8.view(pool.u8.shape[0], -1)[slots]  # [nb, slot_bytes]
    page = page[:, role * pool.page_bytes:(role + 1) * pool.page_bytes].reshape(nb, kvh, pool.head_bytes)
    cb = JQS_BLOCK * (d // 2)
    sb = JQS_BLOCK * (d // 16)
    codes = page[:, :, :cb].reshape(nb, kvh, JQS_BLOCK, d // 2)
    sc = page[:, :, cb:cb + sb]
    if role == 0 and getattr(pool, "sfk_chunked", False):  # BlockScaledBasicChunk order -> row-major
        r = torch.arange(JQS_BLOCK, device=page.device)[:, None]
        j = torch.arange(d // 16, device=page.device)[None, :]
        sc = sc[:, :, ((j // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + (j % 4)).flatten()]
    sc = sc.reshape(nb, kvh, JQS_BLOCK, d // 16)
    gs = page[:, :, cb + sb:cb + sb + 4 * JQS_BLOCK].contiguous().view(torch.float32).reshape(nb, kvh, JQS_BLOCK)
    flat = lambda x: x.permute(1, 0, 2, *range(3, x.dim())).reshape(kvh, nb * JQS_BLOCK, *x.shape[3:])[:, :n]  # noqa: E731
    return flat(codes), flat(sc).view(torch.float8_e4m3fn), flat(gs)


def _reference_check(attention, md, pool, q_dec, out, sel, sm_scale, tau, cap, k_raw, q_full: bool = False,
                     gscale: Optional[torch.Tensor] = None, bf_slot: Optional[torch.Tensor] = None,
                     q_x2: bool = False, inv_seed: Optional[int] = None) -> None:
    """``inv_seed`` (a transform with rotate_v): ``out`` is the output rotated back (the merge's fused ``H^T``), so the
    float64 references (built in the transformed basis) are rotated back with the same seed before the comparison."""
    layer = attention.layer_idx
    kv_len = int(md.jqs_kv_lens_per_token[md.num_ctx_tokens])
    if kv_len < _CHECK_MIN_LEN:
        return
    n = _check_counts.get(layer, 0)
    if n >= _CHECK_MAX_STEPS:
        return
    step_no = _step_counts.get(layer, 0)
    _step_counts[layer] = step_no + 1
    if _CHECK_EVERY and step_no % _CHECK_EVERY:
        return
    _check_counts[layer] = n + 1
    params = attention.sparse_params
    h, kvh, d = attention.num_heads, attention.num_key_value_heads, attention.head_dim
    g = h // kvh
    with torch.no_grad():
        req = int(md.jqs_req_idx[md.num_ctx_tokens])
        bt = md.jqs_block_table[req]
        kc, ksc, kgs = _gather_rows(pool, bt, kv_len, 0)
        vc, vsc, vgs = _gather_rows(pool, bt, kv_len, 1)
        # stored current key == reference pack of the raw key (the K pack's options: scale search, fixed global scale)
        pack_ok = "n/a"
        if k_raw is not None:
            rc, rs, rg = Q.nvfp4_pack_reference(k_raw[0], scale_search=params.scale_search,
                                                gscale=None if gscale is None else gscale[0][:, None])  # [KV, D]
            pack_ok = bool(torch.equal(rc, kc[:, kv_len - 1]) and torch.equal(rs.view(torch.uint8), ksc[:, kv_len - 1].view(torch.uint8))
                           and torch.equal(rg.squeeze(-1), kgs[:, kv_len - 1]))
        khat = Q.nvfp4_unpack_reference(kc, ksc, kgs, dtype=torch.float64)  # [KV, S, D]
        vhat = Q.nvfp4_unpack_reference(vc, vsc, vgs, dtype=torch.float64)
        khat_nv = khat  # the pool's own keys (the key summaries are built from them)
        if bf_slot is not None:  # bf16_blocks: the kept blocks are attended from their bf16 copies
            khat, vhat = reference_overlay(pool.bf16, int(bf_slot[req]), khat, vhat, kv_len, *pool_layout(pool))
        qhat = Q.nvfp4_unpack_reference(sel["qc"][0], sel["qs"][0].view(torch.float8_e4m3fn), sel["qg"][0],
                                        dtype=torch.float64)  # [H, D]: the scan's (selection's) query
        # the gather's query: the NVFP4 one, or (q_precision="full") the full-precision row rounded to f16, or
        # (q_precision="nvfp4x2") the two-term NVFP4 query -- the bytes the step packed (sel qc2 / qs2 / qg2)
        if q_x2:
            q_out = qhat + Q.nvfp4_unpack_reference(sel["qc2"][0], sel["qs2"][0].view(torch.float8_e4m3fn),
                                                    sel["qg2"][0], dtype=torch.float64)
            p1, p2 = Q.nvfp4x2_pack_reference(q_dec[0])  # == the kernel's pack of the same row
            x2_ok = bool(torch.equal(p2[0], sel["qc2"][0]) and torch.equal(p2[1].view(torch.uint8),
                                                                              sel["qs2"][0].view(torch.uint8))
                         and torch.equal(p2[2].squeeze(-1), sel["qg2"][0]))
        else:
            q_out = Q.q_full_f16(q_dec[0]).double() if q_full else qhat
        logits = torch.einsum("cgd,csd->cgs", q_out.view(kvh, g, d), khat) * sm_scale  # natural units
        if q_x2 and bf_slot is not None:
            # the bf16 blocks' QK takes the full-precision query (their K is not FP4): block 0 and the current block
            lg_full = torch.einsum("cgd,csd->cgs", Q.q_full_f16(q_dec[0]).double().view(kvh, g, d), khat) * sm_scale
            on_bf = bf16_key_mask(kv_len, *pool_layout(pool), device=khat.device)
            logits = torch.where(on_bf[None, None, :], lg_full, logits)
        dense = torch.einsum("cgs,csd->cgd", torch.softmax(logits, -1), vhat).reshape(h, d)
        if inv_seed is not None:
            from .transform import reference_inverse_output
            dense = reference_inverse_output(dense[None], inv_seed)[0]
        got = out[0].double()
        scale_ = dense.abs().max().item()
        err_dense = (got - dense).abs().max().item()
        msg = (f"JQS_CHECK layer={layer} step={n} kv_len={kv_len} decode={params.decode} pack_exact={pack_ok}"
               f" err_vs_dense_nvfp4={err_dense:.3e} ref_scale={scale_:.3e}")
        if q_x2:  # the two-term query: its residual pack == the reference, and its distance from the full query
            q64 = q_dec[0].double()
            rel_x2 = ((q_out - q64).norm() / q64.norm().clamp_min(1e-30)).item()
            rel_x1 = ((qhat - q64).norm() / q64.norm().clamp_min(1e-30)).item()
            msg += f" q_x2_pack_exact={x2_ok} q_rel_err_x2={rel_x2:.3e} q_rel_err_nvfp4={rel_x1:.3e}"
        if bf_slot is not None:  # the side buffer holds the current key (if its block is kept): == the raw key in bf16
            slot = int(bf_slot[req])
            cur = (kv_len - 1) // JQS_BLOCK
            sink, win = pool_layout(pool)
            ent = dict(kept_blocks(kv_len, sink, win)).get(cur)
            raw_ok = "n/a"
            if k_raw is not None and ent is not None:
                side_k = pool.bf16[slot, ent, 0, :, (kv_len - 1) % JQS_BLOCK]
                raw_ok = bool(torch.equal(side_k, k_raw[0].to(torch.bfloat16)))
            msg += (f" bf16_blocks={params.bf16_blocks}(sink={sink},W={win}) side_slot={slot} "
                    f"bf16_blocks_kept={[b for b, _ in kept_blocks(kv_len, sink, win)]} side_cur_key_exact={raw_ok}")
        summ = getattr(pool, "summ", None)
        if summ is not None:  # the served key summaries vs the sub-centroids of the pool's own keys
            from .summary import unpack_summary_pages
            nb_ = (kv_len + JQS_BLOCK - 1) // JQS_BLOCK
            stored = unpack_summary_pages(summ[bt[:nb_].long()], d).permute(1, 0, 2, 3)  # [KV, nb, 8, D]
            pad = nb_ * JQS_BLOCK - kv_len
            kp = torch.nn.functional.pad(khat_nv.float(), (0, 0, 0, pad)).view(kvh, nb_, 8, 16, d)
            valid = torch.zeros(nb_ * JQS_BLOCK, dtype=torch.bool, device=khat.device)
            valid[:kv_len] = True
            v16 = valid.view(nb_, 8, 16)
            means = (kp * v16[None, :, :, :, None]).sum(3) / v16.sum(-1).clamp_min(1)[None, :, :, None]
            rel = ((stored - means.double()).abs().amax(dim=(2, 3)) / means.abs().amax(dim=(2, 3)).clamp_min(1e-6))
            bad = rel > 0.1
            nbad = int(bad.sum())
            first_bad = int(bad.any(0).nonzero()[0]) if nbad else -1
            msg += (f" summ_ptr={summ.data_ptr():#x} summ_rel_max={rel.max().item():.3f} summ_bad_blocks={nbad}/{kvh * nb_}"
                    f" first_bad_block={first_bad} cur_block_rel={rel[:, nb_ - 1].max().item():.3f}")
            if "idx1" in sel and params.sparse_decode:
                # the kernel's shortlist vs the one the STORED summaries define, vs the one the f32 centroids define,
                # vs the ideal shortlist (top-k blocks by exact attention mass): kernel bugs / NVFP4 rounding /
                # the ranking's own quality, separated
                k1 = [int(x) for x in sel["cnt1"][0].tolist()]
                own1 = torch.zeros(kvh, nb_, dtype=torch.bool, device=khat.device)
                for c in range(kvh):
                    own1[c, sel["idx1"][0, c, :k1[c]].long()] = True
                qh64 = qhat.view(kvh, g, d)

                def topk_mask(score):  # score [KV, g, nb] -> per KV head the top-k1 by softmax-normalised group max
                    r = torch.softmax(score, -1).amax(1)
                    r[:, nb_ - 1] = 2.0
                    m_ = torch.zeros(kvh, nb_, dtype=torch.bool, device=r.device)
                    for c in range(kvh):
                        m_[c, r[c].topk(min(k1[c], nb_)).indices] = True
                    return m_

                def adaptive_mask(score):  # score [KV, g, nb] (natural units) -> the adaptive shortlist's definition
                    from .reference import LOG2E, adaptive_shortlist_ref
                    m_ = torch.zeros(kvh, nb_, dtype=torch.bool, device=score.device)
                    for c in range(kvh):
                        m1 = (score[c].t() * LOG2E).double().cpu()  # [nb, g] log2 units, l = 1 (the summary scores)
                        kt, kf, _, _, _ = adaptive_shortlist_ref(m1, torch.ones_like(m1), kv_len, params.shortlist_omit,
                                                                 params.shortlist_min)
                        m_[c] = (kt | kf).to(score.device)
                    return m_

                # the size rule's shortlist is a top-k1 set; the adaptive rule's is the level-1 tau sets + the floor
                mask_of = adaptive_mask if (params.shortlist_omit > 0 and not params.static_budget) else topk_mask
                s_stored = mask_of(torch.einsum("cgd,cbrd->cgbr", qh64, stored).amax(-1) * sm_scale)
                s_f32 = mask_of(torch.einsum("cgd,cbrd->cgbr", qh64, means.double()).amax(-1) * sm_scale)
                p_all = torch.softmax(torch.einsum("cgd,csd->cgs", qh64, khat) * sm_scale, -1)
                mass_b = torch.nn.functional.pad(p_all, (0, pad)).view(kvh, g, nb_, JQS_BLOCK).sum(-1)
                s_mass = mask_of(torch.log(mass_b.clamp_min(1e-30)))
                jac = lambda a_, b_: ((a_ & b_).sum(1).double() / (a_ | b_).sum(1).clamp_min(1).double()).mean().item()  # noqa: E731
                msg += (f" sl_kernel_vs_stored={jac(own1, s_stored):.3f} sl_stored_vs_f32={jac(s_stored, s_f32):.3f}"
                        f" sl_f32_vs_massTop={jac(s_f32, s_mass):.3f} sl_kernel_vs_massTop={jac(own1, s_mass):.3f}")
                # the current block has no summary until it completes: its level-1 score is whatever the page holds
                # (0 on a fresh page); the tail-mass ratio excludes it, the shortlist forces it in
                msg += (f" cur_l1_score={float(sel['bm1'][0, :, nb_ - 1, :g].amax()):.3g}"
                        f"(excluded_from_tail_ratio={params.tail_mass == 'l1bottom' and not params.static_budget})")
        if params.sparse_decode:
            nb = (kv_len + JQS_BLOCK - 1) // JQS_BLOCK
            cnt = sel["cnt"][0].tolist()
            own = torch.zeros(kvh, nb, dtype=torch.bool, device=q_dec.device)
            for c in range(kvh):
                own[c, sel["idx"][0, c, :cnt[c]].long()] = True
            # output == exact attention over the kernel's own selection (renormalised)
            keymask = own.repeat_interleave(JQS_BLOCK, dim=1)[:, :kv_len]  # [KV, S]
            lg = logits.masked_fill(~keymask[:, None, :], float("-inf"))
            on_sel = torch.einsum("cgs,csd->cgd", torch.softmax(lg, -1), vhat).reshape(h, d)
            if inv_seed is not None:
                on_sel = reference_inverse_output(on_sel[None], inv_seed)[0]
            err_sel = (got - on_sel).abs().max().item()
            # selection == the reference rule on the dequantised tensors (+ forced current block)
            ref = _ref_sets(qhat, khat, kv_len, tau, cap, g, kvh, sm_scale, params)
            jac = [((own[c] & ref[c]).sum() / (own[c] | ref[c]).sum().clamp_min(1)).item() for c in range(kvh)]
            if "bm1" in sel and not params.static_budget and params.tail_mass == "l1bottom":
                # ... and == the corrected two-level rule on the kernel's own statistics (the rule it ran)
                from .reference import tail_select_from_stats
                corr, _, _ = tail_select_from_stats(sel["bm"][0, :, :nb, :g], sel["bl"][0, :, :nb, :g],
                                                    sel["bm1"][0, :, :nb, :g], sel["bl1"][0, :, :nb, :g], kv_len,
                                                    tau, cap)
                corr = corr.to(own.device)
                jc = [((own[c] & corr[c]).sum() / (own[c] | corr[c]).sum().clamp_min(1)).item() for c in range(kvh)]
                msg += f" sel_vs_corrected_jaccard={min(jc):.4f}/{sum(jc) / len(jc):.4f}"
            kap = sum(cnt) / (kvh * nb)
            method = ((on_sel - dense).abs().sum() / dense.abs().sum()).item()
            mass = []
            p = torch.softmax(logits, -1)  # [KV, g, S]
            for c in range(kvh):
                mass.append(p[c][:, keymask[c]].sum(-1).min().item())
            msg += (f" kappa={kap:.4f} blocks={cnt} sel_vs_ref_jaccard={min(jac):.4f}/{sum(jac) / len(jac):.4f}"
                    f" err_vs_own_selection={err_sel:.3e} method_rel_l1_vs_dense={method:.4f}"
                    f" min_mass_kept={min(mass):.4f}")
        print(msg, flush=True)


def _prefill_check(attention, md, pool, q3, out, sm_scale, q_full: bool = False,
                   bf_slot: Optional[torch.Tensor] = None) -> None:
    """Last row of the first context request's chunk vs float64 causal attention over every key of the
    pool (the cached prefix included); the query is the row's NVFP4 pack, or (``q_precision="full"``) the row
    rounded to f16; with ``bf_slot`` (``bf16_blocks="sink_current"``) block 0 and the current block are the side
    buffer's bf16 rows."""
    layer = attention.layer_idx
    key = ("prefill", layer)
    n = _check_counts.get(key, 0)
    if n >= _CHECK_MAX_STEPS:
        return
    cu, clen, cached = int(md.jqs_ctx_cu[0]), int(md.jqs_ctx_len[0]), int(md.jqs_ctx_cached[0])
    total = cached + clen
    if total < _CHECK_MIN_LEN:
        return
    _check_counts[key] = n + 1
    h, kvh, d = attention.num_heads, attention.num_key_value_heads, attention.head_dim
    g = h // kvh
    with torch.no_grad():
        row = cu + clen - 1
        if q_full:
            qhat = Q.q_full_f16(q3[row]).double()
        else:
            qc, qs, qg = Q.nvfp4_pack_reference(q3[row])  # [H, D]
            qhat = Q.nvfp4_unpack_reference(qc, qs, qg, dtype=torch.float64)
        bt = md.jqs_block_table[0]
        kc, ksc, kgs = _gather_rows(pool, bt, total, 0)
        vc, vsc, vgs = _gather_rows(pool, bt, total, 1)
        khat = Q.nvfp4_unpack_reference(kc, ksc, kgs, dtype=torch.float64)
        vhat = Q.nvfp4_unpack_reference(vc, vsc, vgs, dtype=torch.float64)
        if bf_slot is not None:
            khat, vhat = reference_overlay(pool.bf16, int(bf_slot[int(md.jqs_ctx_req[0])]), khat, vhat, total,
                                           *pool_layout(pool))
        lg = torch.einsum("cgd,csd->cgs", qhat.view(kvh, g, d), khat) * sm_scale
        ref = torch.einsum("cgs,csd->cgd", torch.softmax(lg, -1), vhat).reshape(h, d)
        got = out[row].double()
        err = (got - ref).abs().max().item()
        print(f"JQS_CHECK_PREFILL layer={layer} step={n} cached={cached} chunk={clen} kv_len={total} "
              f"err_vs_f64={err:.3e} ref_scale={ref.abs().max().item():.3e}", flush=True)


def _store_fp8_step(layer_idx: int, md, pool, arena, plan, k3, v3, num_tokens: int, store: dict) -> None:
    """``prefill="fp8"`` step 1. ``dual``: ``store`` -- the ``prefill="fmha"`` path's ``jqs_store_kv`` arguments, every
    accuracy option included (the fused transform, the scale options, the bf16 side store) -- verbatim for every row
    of the step, its summaries, and the FP8-served context rows' RAW k / v into the arena (they serve only the prefill
    attention). ``convert`` (no accuracy option: ``params.py`` refuses them): the FP8-served context rows into the arena,
    every other row (generation rows, the context rows of requests on the FMHA path) packed into the pool as today,
    then the FP8 -> NVFP4 conversion of this step's finishing requests (``[0, cached + chunk)``, the chunk just stored
    included) and demoted requests (their FP8 prefix ``[0, cached)``, before their FMHA attention reads it), then the
    summaries (cen16)."""
    from .prefill_fp8 import jqs_fp8_convert, jqs_fp8_store

    _, s_k, s_v = arena.scales(layer_idx)
    al = arena.layer(layer_idx)
    if plan.dual:
        # prefill_fp8_mode="dual": the pool (and bf16 side buffer) write of prefill="fmha", verbatim (every row of the
        # step, every option) and its summaries; the FP8 rows below serve only the prefill attention
        jqs_store_kv(pool=pool, **store)
        if pool.summ is not None:
            _summarize_stored(md, pool, num_tokens)
    if plan.n_fp8:
        # the FP8 rows (saturation / NaN counted on the GPU); the attention's Q cast zeroes the last pages' tails
        jqs_fp8_store(k3, v3, al, plan.fbt, plan.fon, md.jqs_req_idx, md.jqs_positions, md.num_ctx_tokens,
                      s_k=s_k, s_v=s_v, counters=arena.counter_row(layer_idx))
        if _FP8_AUDIT and not torch.cuda.is_current_stream_capturing():
            rows = plan.fp8_rows
            _audit_fp8(layer_idx, "k", k3[rows] if isinstance(rows, slice) else k3.index_select(0, rows), s_k)
            _audit_fp8(layer_idx, "v", v3[rows] if isinstance(rows, slice) else v3.index_select(0, rows), s_v)
    if plan.dual:
        return
    if store.get("xform") is not None or store.get("side") is not None or store.get("gscale") is not None or \
            store.get("scale_search", "none") != "none":
        raise RuntimeError("Jet-QSparse prefill_fp8_mode='convert' with accuracy options (params.py refuses them)")
    rows = plan.nvfp4_rows
    if isinstance(rows, slice):
        if rows.stop > rows.start:
            jqs_store_kv(k3[rows], v3[rows], pool, md.jqs_block_table, md.jqs_req_idx[rows], md.jqs_positions[rows])
    elif rows.numel():
        jqs_store_kv(k3.index_select(0, rows), v3.index_select(0, rows), pool, md.jqs_block_table,
                     md.jqs_req_idx.index_select(0, rows), md.jqs_positions.index_select(0, rows))
    if plan.n_convert:
        jqs_fp8_convert(al, pool, md.jqs_block_table, plan.cv_req, plan.cv_page, plan.cv_j, plan.cv_n,
                        plan.n_convert, s_k=s_k, s_v=s_v)
    if pool.summ is not None:
        _summarize_fp8_step(md, pool, plan, num_tokens)


def _prefill_fp8_step(attention, md, pool, arena, plan, q3, q_raw, out, sm_scale, *, inverse=None,
                      fmha_kw: Optional[dict] = None) -> None:
    """``prefill="fp8"`` context attention: the requests that fall back through today's FMHA prefill over the pool --
    the fmha path's call on their rows: the (transformed) query ``q3``, ``fmha_kw`` (``q_full``, ``bf16_slot``), and
    with ``inverse`` (a transform with rotate_v) the output rotated back -- and the FP8-served ones through the
    trtllm-gen FP8 context attention over the arena on the RAW query ``q_raw`` (the arena holds the raw k / v: their
    output is already in the model's basis)."""
    from .prefill_fp8 import jqs_prefill_attention_fp8

    fmha_kw = fmha_kw or {}
    if plan.fb_plan is not None:
        rows = plan.fb_rows
        h, d = q3.shape[1], q3.shape[2]
        if isinstance(rows, slice) and inverse is None:
            jqs_prefill_attention_fmha(q3[rows], pool, md.jqs_block_table, plan.fb_req, plan.fb_plan,
                                       sm_scale=sm_scale, output=out[rows], **fmha_kw)
        else:
            n = (rows.stop - rows.start) if isinstance(rows, slice) else rows.numel()
            qx = q3[rows] if isinstance(rows, slice) else q3.index_select(0, rows)
            o = torch.empty((n, h, d), dtype=torch.float32 if inverse is not None else out.dtype, device=out.device)
            jqs_prefill_attention_fmha(qx, pool, md.jqs_block_table, plan.fb_req, plan.fb_plan, sm_scale=sm_scale,
                                       output=o, **fmha_kw)
            if inverse is not None:  # o = H^T o' (the fmha path's rotation, on the fallback rows)
                if isinstance(rows, slice):
                    inverse.inverse_output(o, out[rows])
                    o = None
                else:
                    o2 = torch.empty((n, h, d), dtype=out.dtype, device=out.device)
                    inverse.inverse_output(o, o2)
                    o = o2
            if o is not None:
                if isinstance(rows, slice):
                    out[rows].copy_(o)
                else:
                    out.index_copy_(0, rows, o.to(out.dtype))
    if plan.n_fp8:
        jqs_prefill_attention_fp8(q_raw, arena.layer(attention.layer_idx), plan, sm_scale=sm_scale,
                                  scales=arena.scales(attention.layer_idx), output=out,
                                  counters=arena.counter_row(attention.layer_idx))
        if _FP8_AUDIT and not torch.cuda.is_current_stream_capturing():
            rows = plan.fp8_rows
            _audit_fp8(attention.layer_idx, "q",
                       q_raw[rows] if isinstance(rows, slice) else q_raw.index_select(0, rows),
                       arena.scales(attention.layer_idx)[0])


def _audit_fp8(layer: int, name: str, x: torch.Tensor, s: float) -> None:
    """``JQS_FP8_AUDIT``: accumulate the FP8 range statistics of rows ``x`` (stored as x / s)."""
    if x.numel() == 0:
        return
    st = _fp8_audit.get((layer, name))
    if st is None:
        st = _fp8_audit[(layer, name)] = torch.zeros(5, dtype=torch.float64, device=x.device)
    a = x.float().abs() / s
    st[0] = torch.maximum(st[0], a.max().double())
    st[1] += (a > 448.0).sum().double()
    st[2] += ((a > 0) & (a < 2.0**-6)).sum().double()
    st[3] += a.numel()
    st[4] += (a > 0).sum().double()


def _print_fp8_audit() -> None:
    if not _fp8_audit:
        return
    try:
        rows = {k: v.tolist() for k, v in sorted(_fp8_audit.items())}
    except RuntimeError:  # CUDA context already gone at interpreter exit
        return
    import math

    suggest = {"q": [], "k": [], "v": []}
    for (layer, name), (amax, sat, sub, n, nz) in rows.items():
        # power-of-two scale with amax / s in (112, 224]: one binade of headroom over the audited amax
        e = math.ceil(math.log2(amax / 224.0)) if amax > 0 else 0
        suggest[name].append(2.0 ** e)
        print(f"[jqsparse] FP8_AUDIT layer={layer} {name}: amax/s={amax:.4g} saturated={sat / max(n, 1):.3e} "
              f"subnormal={sub / max(nz, 1):.3e} (of nonzero) elements={int(n)} suggested_pow2_scale={2.0 ** e:g}",
              flush=True)
    import json

    print(f"[jqsparse] FP8_AUDIT_SCALES {json.dumps(suggest)}", flush=True)


def _summarize_fp8_step(md, pool, plan, num_tokens: int) -> None:
    """Summaries (``ranking="cen16"``) of a ``prefill="fp8"`` step: the chunk blocks of the requests on the FMHA path
    (a demoted request's converted prefix too), every block of the requests converted this step, the current block
    of each generation row (as ``_summarize_stored``). An FP8-served request's blocks are summarised when it is
    converted: until then its pool pages are not written."""
    reqs, lens, first, last = [], [], [], []
    conv = dict(plan.converted)
    for i in plan.fb_ids:
        c, n = plan.host_cached[i], plan.host_lens[i]
        reqs.append(i)
        lens.append(c + n)
        first.append(0 if i in conv else c // JQS_BLOCK)
        last.append((c + n - 1) // JQS_BLOCK)
    for i, n in plan.converted:
        if i in plan.fb_ids:
            continue
        reqs.append(i)
        lens.append(n)
        first.append(0)
        last.append((n - 1) // JQS_BLOCK)
    if reqs:
        t = torch.tensor(reqs + lens + first + last, dtype=torch.int32).to(pool.u8.device, non_blocking=True)
        r = len(reqs)
        jqs_summarize(pool, md.jqs_block_table, t[:r], t[r:2 * r], t[2 * r:3 * r], t[3 * r:],
                      max_touched=max(b - a + 1 for a, b in zip(first, last)))
    nctx_tok = md.num_ctx_tokens
    if num_tokens > nctx_tok:
        rows = slice(nctx_tok, num_tokens)
        lens_ = md.jqs_kv_lens_per_token[rows]
        cur = torch.div(lens_ - 1, JQS_BLOCK, rounding_mode="floor")
        done = torch.where(torch.remainder(lens_, JQS_BLOCK) == 0, cur, cur - 1)
        jqs_summarize(pool, md.jqs_block_table, md.jqs_req_idx[rows], lens_, cur, done, max_touched=1)


def _prefill_check_fp8(attention, md, pool, arena, plan, q3, k3, v3, out, sm_scale, *, xf=None, gscale=None,
                       bf_slot=None) -> None:
    """``JQS_CHECK=1``, ``prefill="fp8"``: the last row of the step's first FP8-served request vs float64 causal
    attention over its FP8 arena rows (dequantized) with the e4m3 Q (``q3`` = the RAW query, ``k3 / v3`` the raw rows);
    at its conversion step also the pool's NVFP4 rows vs the packer's NVFP4 of the FP8-dequantized rows (must be
    bit-identical); ``dual``: the pool rows of the request's chunk vs the packer's NVFP4 of the step's K/V rows after
    the store's options (``xf``: the transform's K / V half; the scale search; ``gscale``) -- what ``prefill="fmha"``
    stores (``dual_pool_exact``, must be bit-identical; ``n/a`` under ``scale_search="mse"``, whose 16-term error sums
    the reference orders differently) -- and, with ``bf_slot`` (``bf16_blocks``), the side buffer's rows of the chunk's
    kept blocks vs bf16 of the same rows (``dual_side_exact``)."""
    layer = attention.layer_idx
    key = ("prefill_fp8", layer)
    n = _check_counts.get(key, 0)
    if n >= _CHECK_MAX_STEPS or not plan.n_fp8:
        return
    i = plan.fp8_ids[0]
    cached, clen, cu = plan.host_cached[i], plan.host_lens[i], plan.host_cu[i]
    total = cached + clen
    if total < _CHECK_MIN_LEN:
        return
    _check_counts[key] = n + 1
    h, kvh, d = attention.num_heads, attention.num_key_value_heads, attention.head_dim
    g = h // kvh
    s_q, s_k, s_v = arena.scales(layer)
    with torch.no_grad():
        st = arena.view(md.request_ids[i])
        npg = (total + JQS_BLOCK - 1) // JQS_BLOCK
        pages = torch.tensor(st.pages[:npg], dtype=torch.int64, device=q3.device)
        kv8 = arena.layer(layer)[pages]  # [npg, 2, KV, 128, D]
        kf = kv8[:, 0].permute(1, 0, 2, 3).reshape(kvh, npg * JQS_BLOCK, d)[:, :total].double() * s_k
        vf = kv8[:, 1].permute(1, 0, 2, 3).reshape(kvh, npg * JQS_BLOCK, d)[:, :total].double() * s_v
        row = cu + clen - 1
        q8 = (q3[row].float() / s_q).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).double() * s_q
        lg = torch.einsum("cgd,csd->cgs", q8.view(kvh, g, d), kf) * sm_scale
        ref = torch.einsum("cgs,csd->cgd", torch.softmax(lg, -1), vf).reshape(h, d)
        got = out[row].double()
        err = (got - ref).abs().max().item()
        rel = ((got - ref).norm() / ref.norm().clamp_min(1e-30)).item()
        msg = (f"JQS_CHECK_PREFILL_FP8 layer={layer} step={n} cached={cached} chunk={clen} kv_len={total} "
               f"err_vs_f64_fp8={err:.3e} rel_l2={rel:.3e} ref_scale={ref.abs().max().item():.3e}")
        if any(j == i for j, _ in plan.converted):
            kc, ksc, kgs = _gather_rows(pool, md.jqs_block_table[i], total, 0)
            vc, vsc, vgs = _gather_rows(pool, md.jqs_block_table[i], total, 1)
            rk = Q.nvfp4_pack_reference(kf.float())
            rv = Q.nvfp4_pack_reference(vf.float())
            exact = (torch.equal(kc, rk[0]) and torch.equal(ksc.view(torch.uint8), rk[1].view(torch.uint8))
                     and torch.equal(kgs, rk[2].squeeze(-1)) and torch.equal(vc, rv[0])
                     and torch.equal(vsc.view(torch.uint8), rv[1].view(torch.uint8))
                     and torch.equal(vgs, rv[2].squeeze(-1)))
            msg += f" converted_pool_exact={exact}"
        if plan.dual:
            params = attention.sparse_params
            kc, ksc, kgs = _gather_rows(pool, md.jqs_block_table[i], total, 0)
            vc, vsc, vgs = _gather_rows(pool, md.jqs_block_table[i], total, 1)
            kx, vx = k3[cu:cu + clen], v3[cu:cu + clen]
            if xf is not None:  # the store's fused transform (k' / v')
                kx, vx = xf.forward_kv(kx, vx)
            gk = None if gscale is None else gscale[0][:, None, None]
            gv = None if gscale is None else gscale[1][:, None, None]
            rk = Q.nvfp4_pack_reference(kx.transpose(0, 1), scale_search=params.scale_search, gscale=gk)
            rv = Q.nvfp4_pack_reference(vx.transpose(0, 1), scale_search=params.scale_search, gscale=gv)
            sl = slice(cached, total)
            u8 = lambda x: x.view(torch.uint8)  # noqa: E731
            exact = (torch.equal(kc[:, sl], rk[0]) and torch.equal(u8(ksc[:, sl]), u8(rk[1]))
                     and torch.equal(kgs[:, sl], rk[2].squeeze(-1)) and torch.equal(vc[:, sl], rv[0])
                     and torch.equal(u8(vsc[:, sl]), u8(rv[1])) and torch.equal(vgs[:, sl], rv[2].squeeze(-1)))
            msg += f" dual_pool_exact={'n/a(mse)' if params.scale_search == 'mse' else exact}"
            if bf_slot is not None:
                slot = int(bf_slot[i])
                sink, win = pool_layout(pool)
                side_ok, nrows = True, 0
                for b, e in kept_blocks(total, sink, win):
                    a, z = max(b * JQS_BLOCK, cached), min((b + 1) * JQS_BLOCK, total)
                    if z <= a:
                        continue
                    r0 = a - b * JQS_BLOCK
                    want_k = kx[a - cached:z - cached].transpose(0, 1).float().to(torch.bfloat16)
                    want_v = vx[a - cached:z - cached].transpose(0, 1).float().to(torch.bfloat16)
                    got_k = pool.bf16[slot, e, 0, :, r0:r0 + (z - a)]
                    got_v = pool.bf16[slot, e, 1, :, r0:r0 + (z - a)]
                    side_ok &= bool(torch.equal(got_k.view(torch.int16), want_k.view(torch.int16))
                                    and torch.equal(got_v.view(torch.int16), want_v.view(torch.int16)))
                    nrows += z - a
                msg += f" dual_side_exact={side_ok} side_rows_checked={nrows}"
        print(msg, flush=True)


def _pool_hash(layer: int, md, pool, nctx: int, ngen: int) -> None:
    """``JQS_POOL_HASH``: at a request's first decode step (first time this layer sees it as a generation row), a
    sha256 of its packed prompt rows ``[0, kv_len - 1)`` (K and V codes, scales, global scales) -- the decode cache
    that prefill left behind; equal digests across prefill modes = byte-identical caches."""
    import hashlib

    ids = getattr(md, "request_ids", None)
    if ids is None:
        return
    seen = _pool_hashed.setdefault(layer, set())
    lens = md.jqs_kv_lens_per_token[md.num_ctx_tokens:md.num_ctx_tokens + ngen].tolist()
    for j in range(ngen):
        rid = int(ids[nctx + j])
        if rid in seen:
            continue
        seen.add(rid)
        n = int(lens[j]) - 1
        if n <= 0:
            continue
        h = hashlib.sha256()
        for role in (0, 1):
            for t in _gather_rows(pool, md.jqs_block_table[nctx + j], n, role):
                h.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        print(f"JQS_POOL_HASH layer={layer} request={rid} rows={n} sha256={h.hexdigest()[:24]}", flush=True)


def _mem_probe_begin(md, manager) -> int:
    """``JQS_MEM_PROBE``: open the attention block's window (fold the allocator's peak since the last reset into the
    step's record first; a new step starts at the first attention layer of the step's plan)."""
    plan = md.jqs_fp8_plan if md.jqs_fp8_plan is not None else md.jqs_fmha_plan
    rec = _mem_step.get("rec")
    if rec is None or rec["plan"] is not plan:
        torch.cuda.reset_peak_memory_stats()
        rec = _mem_step["rec"] = dict(plan=plan, calls=0, base=torch.cuda.memory_allocated(), peak=0, attn=0,
                                      attn_layer=-1, ctx=int(md.num_ctx_tokens))
    rec["peak"] = max(rec["peak"], torch.cuda.max_memory_allocated())
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


def _mem_probe_end(md, manager, layer: int, a0: int, fp8_plan) -> None:
    rec = _mem_step["rec"]
    pk = torch.cuda.max_memory_allocated()
    rec["peak"] = max(rec["peak"], pk)
    if pk - a0 > rec["attn"]:
        rec["attn"], rec["attn_layer"] = pk - a0, layer
    torch.cuda.reset_peak_memory_stats()
    rec["calls"] += 1
    if rec["calls"] == len(manager.jqs_local_sparse_layer_ids()):
        g = 2.0**30
        path = "fmha" if fp8_plan is None else ("fp8_dual" if fp8_plan.dual else "fp8_convert")
        print(f"[jqsparse] JQS_MEM_PROBE ctx_tokens={rec['ctx']} contexts={md.num_contexts} path={path} "
              f"layers={rec['calls']} base_alloc_gib={rec['base'] / g:.3f} step_peak_gib={rec['peak'] / g:.3f} "
              f"step_peak_over_base_gib={(rec['peak'] - rec['base']) / g:.3f} attn_transient_max_gib="
              f"{rec['attn'] / g:.3f} attn_transient_layer={rec['attn_layer']}", flush=True)


def _summarize_stored(md, pool, num_tokens: int) -> None:
    """Refresh the summaries (``summary.py``) of every block this call's store touched: the chunk's blocks of
    each context request (the grid bound comes from the host-side max context length, blocks past a request's
    last are masked in the kernel), and the current block of each generation row (CUDA-graph safe: fixed grid,
    no host syncs)."""
    nctx_tok, nctx = md.num_ctx_tokens, md.num_contexts
    if nctx > 0:
        cached = md.jqs_ctx_cached[:nctx]
        total = cached + md.jqs_ctx_len[:nctx]
        first = torch.div(cached, JQS_BLOCK, rounding_mode="floor")
        last = torch.div(total - 1, JQS_BLOCK, rounding_mode="floor")
        jqs_summarize(pool, md.jqs_block_table, md.jqs_ctx_req[:nctx], total, first, last,
                      max_touched=(md.jqs_max_ctx_len + JQS_BLOCK - 1) // JQS_BLOCK + 1)
    if num_tokens > nctx_tok:
        # generation rows: the current block is always selected (forced by the selector), so its summary is never
        # consulted; a block is summarized once, at the step that completes it (kv_len % 128 == 0). Rows whose
        # block is still filling get last < first and the kernel skips them (fixed grid: CUDA-graph safe)
        rows = slice(nctx_tok, num_tokens)
        lens = md.jqs_kv_lens_per_token[rows]
        cur = torch.div(lens - 1, JQS_BLOCK, rounding_mode="floor")
        done = torch.where(torch.remainder(lens, JQS_BLOCK) == 0, cur, cur - 1)
        jqs_summarize(pool, md.jqs_block_table, md.jqs_req_idx[rows], lens, cur, done, max_touched=1)


def _ref_sets(qhat, khat, kv_len, tau, cap, g, kvh, sm_scale, params):
    """Reference union per KV head: per query head the tau/cap rule on 128-key block masses (the
    selector's definition, computed with sort instead of bisection), union, + current block. Fixed
    budget (``union_blocks = N``) or proportional budget (``union_frac`` / ``union_min``): the
    ``union_budget(nb)`` blocks of largest group-max mass max_r P_b, the current block counted in
    (``_union_topn``'s definition, with sort instead of bisection)."""
    nb = (kv_len + JQS_BLOCK - 1) // JQS_BLOCK
    cur = (kv_len - 1) // JQS_BLOCK
    out = torch.zeros(kvh, nb, dtype=torch.bool, device=qhat.device)
    static = params.static_budget
    for c in range(kvh):
        umass = torch.zeros(nb, dtype=torch.float64, device=qhat.device)
        for r in range(g):
            hh = c * g + r
            s = (khat[c] @ qhat[hh]) * sm_scale
            p = torch.softmax(s, -1)
            P = torch.nn.functional.pad(p, (0, nb * JQS_BLOCK - kv_len)).view(nb, JQS_BLOCK).sum(-1)
            if static:
                umass = torch.maximum(umass, P.double())
                continue
            order = P.argsort(descending=True)
            omitted = (1.0 - P[order].cumsum(0)).clamp_min(0.0)
            need = int((omitted > float(tau[hh])).sum().item()) + 1
            cap_b = max(1, min(nb, int(torch.ceil(cap[hh].double() * kv_len / JQS_BLOCK).item())))
            out[c, order[:min(max(need, 1), cap_b, nb)]] = True
        if static:
            umass[cur] = 2.0
            n = union_budget(nb, params.union_blocks, params.union_frac, params.union_min)
            out[c, umass.argsort(descending=True)[:n]] = True
        out[c, cur] = True
    return out


register_attention_sparse_hooks("jqsparse", JQSparseHooks)

__all__ = ["JQSparseHooks", "flush_calibration", "flush_gs_calibration", "kappa_totals"]
