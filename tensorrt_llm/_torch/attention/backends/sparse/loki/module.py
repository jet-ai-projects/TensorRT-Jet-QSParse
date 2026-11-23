# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loki module-layer integration: the PCA rotation and the decode path.

Per Loki layer and step (paper Algorithm 1):

* **every batch** -- the post-RoPE query and key are rotated into the layer's PCA basis IN PLACE
  (line 3), so whatever attention runs next reads and writes the cache in that basis;
* **decode-only batch** -- ``forward`` takes over: it stores this step's rotated K and V into the
  paged cache and runs Loki (approximate scores from the first ``d`` principal components of every
  cached key, exact per-query-head top-``k``, attention over the selected tokens). Every kernel is
  graph-capturable;
* **prefill rows AND decode rows** (in-flight batching) -- ``_forward_mixed`` runs the regular
  backend over the whole batch (exact prefill rows, cache writes), then recomputes the decode rows
  with Loki and overwrites them, so every generated token is Loki-served;
* **anything else** (prefill-only batches, multi-token rows) -- the regular backend runs dense on the
  rotated tensors: exact attention (Lemma 4.1), and the prompt's keys land in the cache rotated.

Layers listed in ``dense_layer_ids`` are left untouched (no rotation, no selection).

``LOKI_CALIB_DIR=<dir>`` (with no ``calibration_file``) turns every Loki layer into a calibration
probe instead: dense, unrotated, accumulating the moments of its pre- and post-RoPE prefill keys
(``calibrate.py``).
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
from .calibrate import LokiKeyMoments, load_components, rotary_type_of
from .kernels import loki_decode_attention, loki_rotate_, loki_split_projection
from .metadata import LokiAttentionMetadata

if TYPE_CHECKING:
    from tensorrt_llm._torch.attention.attention import Attention
    from tensorrt_llm._torch.attention.backends.interface import AttentionMetadata


def _has_rope(attention: "Attention") -> bool:
    pe = getattr(attention, "pos_embd_params", None)
    return pe is not None and (pe.type.is_rope() or pe.type.is_mrope())


class LokiHooks(AttentionSparseHooks):
    """Typed Loki adapter for the shared Attention module."""

    def __init__(self) -> None:
        self._components: Optional[torch.Tensor] = None  # [KV, D, D] rows, CPU float32 (lazy)
        self._layer = None
        self._proj: dict = {}  # (device, dtype) -> (hi, lo) [KV, D, D], columns = principal axes
        self._proj64: Optional[torch.Tensor] = None  # [KV, D, D] float64 columns (diagnostics)
        self._moments: Optional[LokiKeyMoments] = None
        self._pre_rope_k: Optional[torch.Tensor] = None

    # ----------------------------------------------------------------------- initialisation --
    def initialize(self, attention: "Attention") -> None:
        params = attention.sparse_params
        if attention.layer_idx in params.dense_layer_ids:
            return
        if _CALIB_DIR:
            if params.calibration_file is not None:
                raise ValueError("LOKI_CALIB_DIR collects moments for a NEW calibration; unset calibration_file")
            self._install_pre_rope_capture(attention)
            logger.info_once(
                f"Loki: CALIBRATION mode -- attention layers run dense and unrotated, key moments go to {_CALIB_DIR}",
                key="loki_calibration_mode",
            )
            return
        if params.calibration_file is None:
            raise ValueError(
                "Loki needs sparse_attention_config.calibration_file: the per-layer PCA transforms "
                "written by tensorrt_llm/_torch/attention/backends/sparse/loki/calibrate.py"
            )
        # the transform is read at the first forward: initialize() runs during meta-device model
        # construction, where creating real tensors aborts the meta init
        self._layer = (attention.layer_idx, attention.num_key_value_heads, attention.head_dim,
                       int(getattr(attention.mapping, "tp_rank", 0)), params.calibration_file)

    def _install_pre_rope_capture(self, attention: "Attention") -> None:
        """Calibration only: keep the pre-RoPE keys (after the model's key norm) of each batch."""
        if not _has_rope(attention):
            return  # no RoPE: pre-rotary keys are the post-rotary keys
        orig = attention.preprocess_qkv
        hooks = self

        def preprocess_qkv(qkv, position_ids):
            off = attention.q_size * (2 if attention.attn_output_gate else 1)
            kraw = qkv[..., off : off + attention.kv_size].clone()
            if getattr(attention, "is_qk_norm", False) and getattr(attention, "k_norm", None) is not None:
                kraw = attention.k_norm(kraw.reshape(-1, attention.head_dim)).reshape(-1, attention.kv_size)
            hooks._pre_rope_k = kraw
            return orig(qkv, position_ids)

        attention.preprocess_qkv = preprocess_qkv

    # ---------------------------------------------------------------------------- helpers --
    @staticmethod
    def _loki_metadata(attn_metadata: "AttentionMetadata") -> Optional[LokiAttentionMetadata]:
        if not isinstance(attn_metadata, LokiAttentionMetadata):
            return None
        if not attn_metadata.loki_has_local_layers:
            return None
        return attn_metadata

    def _load_components(self) -> None:
        layer, kv, d, tp_rank, path = self._layer
        comps = load_components(path, layer)
        if comps.shape[0] != kv:
            if comps.shape[0] % kv:
                raise ValueError(f"Loki calibration of layer {layer} has {comps.shape[0]} KV heads; this rank serves {kv}")
            comps = comps[tp_rank * kv : (tp_rank + 1) * kv]
        if tuple(comps.shape) != (kv, d, d):
            raise ValueError(f"Loki calibration of layer {layer} is {tuple(comps.shape)}, expected {(kv, d, d)}")
        self._components = comps.contiguous()

    def _projection(self, device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        p = self._proj.get(key)
        if p is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Loki projection first requested inside CUDA-graph capture")
            if self._components is None:
                self._load_components()
            cols = self._components.transpose(-1, -2).to(device)
            p = loki_split_projection(cols, dtype)
            self._proj[key] = p
            if self._proj64 is None:
                self._proj64 = self._components.double().transpose(-1, -2).to(device)
        return p

    def _rotate(self, attention: "Attention", q, k, v, n: int) -> None:
        """Algorithm 1 line 3 on the first ``n`` rows, in place (q may hold the fused QKV)."""
        qs, ks, _ = attention.split_qkv(q, k, v)
        if n == 0:
            return
        h, kv, d = attention.num_heads, attention.num_key_value_heads, attention.head_dim
        hi, lo = self._projection(qs.device, qs.dtype)
        loki_rotate_(qs[:n].unflatten(-1, (h, d)), hi, lo, h // kv)
        loki_rotate_(ks[:n].unflatten(-1, (kv, d)), hi, lo, 1)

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
            raise NotImplementedError("Loki supports only a causal mask")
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
            raise NotImplementedError("Loki decode does not support: " + ", ".join(active))

    def _loki_rows(
        self,
        attention: "Attention",
        md: LokiAttentionMetadata,
        q_dec: torch.Tensor,
        rows: slice,
        k_cache,
        v_cache,
        k_raw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Loki output ``[n_rows, H, D]`` for the (rotated) decode rows ``rows`` of the batch."""
        params = attention.sparse_params
        manager = md.kv_cache_manager
        num_heads, head_dim = attention.num_heads, attention.head_dim
        num_seqs = md.num_seqs
        block_table = md.loki_block_table[:num_seqs]
        smax = block_table.shape[1] * manager.tokens_per_block
        num, den = params.k_ratio
        sm_scale = 1.0 / (attention.q_scaling * head_dim**0.5)
        out = torch.empty((q_dec.shape[0], num_heads, head_dim), dtype=q_dec.dtype, device=q_dec.device)
        check = _CHECK and not torch.cuda.is_current_stream_capturing()
        res = loki_decode_attention(
            q_dec,
            k_cache,
            v_cache,
            block_table,
            md.loki_req_idx[rows],
            md.loki_kv_lens_per_token[rows],
            reduced_dim=params.reduced_dim_for(head_dim),
            fixed_k=params.top_k or 0,
            k_num=num,
            k_den=den,
            sm_scale=sm_scale,
            kcap=params.max_top_k(smax),
            output=out,
            return_selection=check,
            attn=_ATTN,
            gqa_selection=params.gqa_selection,
        )
        if check:
            out, sel = res
            _reference_check(self, attention, md, q_dec, rows, k_cache, v_cache, sel, out, sm_scale, k_raw)
        rule = ("per query head (the paper's rule)" if params.gqa_selection == "per_head" else
                f"per KV head on the group's {params.gqa_selection} pooled scores (a LABELLED DEVIATION from the paper)")
        logger.info_once(
            f"Loki: decode served by Loki kernels (d={params.reduced_dim_for(head_dim)} of {head_dim}, "
            f"k={'fixed ' + str(params.top_k) if params.top_k else f'{num}/{den} of S'} {rule}, "
            f"transform={rotary_type_of(params.calibration_file)}, file={params.calibration_file})",
            key="loki_decode_active",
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
        params = attention.sparse_params
        if attention.layer_idx in params.dense_layer_ids:
            return None
        if attention.rope_fusion and _has_rope(attention):
            raise ValueError(
                "Loki rotates the post-RoPE query and key, but this attention module fuses RoPE "
                "into the backend. Use an attention class that applies RoPE before the backend."
            )
        md = self._loki_metadata(attn_metadata)
        num_tokens = attn_metadata.num_tokens
        if num_tokens == 0:
            return None
        if _CALIB_DIR:
            self._accumulate(attention, q, k, v, attn_metadata)
            return None
        k_raw = None
        if _CHECK and md is not None and not torch.cuda.is_current_stream_capturing():
            k_raw = attention.split_qkv(q, k, v)[1][:num_tokens].clone()
        # line 3: rotate this step's queries and keys, whatever serves the step
        self._rotate(attention, q, k, v, num_tokens)
        if md is None:
            return None  # dense on the rotated tensors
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
                k_raw,
            )
        if md.num_tokens != md.num_seqs:  # speculative (multi-token) rows: dense, rotated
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
        del mrope_config  # RoPE was applied before this hook
        num_heads, num_kv_heads, head_dim = (
            attention.num_heads,
            attention.num_key_value_heads,
            attention.head_dim,
        )
        manager = md.kv_cache_manager
        qs, ks, vs = attention.split_qkv(q, k, v)
        q_dec = qs[:num_tokens].reshape(num_tokens, num_heads, head_dim)
        k_new = ks[:num_tokens].reshape(num_tokens, num_kv_heads, head_dim)
        v_new = vs[:num_tokens].reshape(num_tokens, num_kv_heads, head_dim)
        if not q_dec.is_contiguous():
            q_dec = q_dec.contiguous()
        k_cache, v_cache = manager.get_loki_kv_views(attention.layer_idx)
        # this step's rotated K and V into the paged cache (the dense backend is not running)
        triton_qsa_paged_kv_store(
            k=k_new,
            v=v_new,
            k_cache=k_cache,
            v_cache=v_cache,
            request_indices=md.loki_req_idx[:num_tokens],
            logical_positions=md.loki_positions[:num_tokens],
            block_table=md.loki_block_table[: md.num_seqs],
            tokens_per_block=manager.tokens_per_block,
        )
        out = self._loki_rows(attention, md, q_dec, slice(0, num_tokens), k_cache, v_cache, k_raw)
        out = out.reshape(num_tokens, -1)
        if output_gate is not None:
            out = attention.apply_output_gate(out, output_gate)
        return out

    # ---------------------------------------------------------------------- mixed batches --
    def _forward_mixed(
        self,
        attention: "Attention",
        q: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        md: LokiAttentionMetadata,
        attention_mask,
        attention_window_size: Optional[int],
        attention_mask_data: Optional[torch.Tensor],
        mrope_config: Optional[dict[str, object]],
        attention_sinks: Optional[torch.Tensor],
        relative_attention_bias: Optional[torch.Tensor],
        relative_attention_max_distance: int,
        has_lora: bool,
        output_gate: Optional[torch.Tensor],
        k_raw: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """A batch with prefill rows AND decode rows: prefill dense, every decode row Loki."""
        if not _MIXED_DECODE:
            return None
        num_ctx_tokens, num_tokens = md.num_ctx_tokens, md.num_tokens
        num_ctx_reqs, num_seqs = md.num_contexts, md.num_seqs
        num_gen = num_seqs - num_ctx_reqs
        if num_gen <= 0 or num_tokens - num_ctx_tokens != num_gen:
            return None  # prefill-only (dense on the rotated tensors) or speculative rows
        if (
            attention.register_to_config
            and attention.attn_backend in ("TRTLLM", "FLASHINFER")
            and (is_torch_compiling() or is_in_breakable_cuda_graph())
            and not attention.is_marlin_enabled
        ) or attention._use_quantize_output():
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
        # 1. the regular backend over the whole (rotated) batch: exact prefill rows, cache writes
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
            raise RuntimeError("Loki mixed-batch decode got a quantized attention output")
        # 2. the decode rows, recomputed with Loki, overwrite their dense rows
        num_heads, head_dim = attention.num_heads, attention.head_dim
        qs, _, _ = attention.split_qkv(q, k, v)
        rows = slice(num_ctx_tokens, num_tokens)
        q_dec = qs[rows].reshape(num_gen, num_heads, head_dim).contiguous()
        k_cache, v_cache = md.kv_cache_manager.get_loki_kv_views(attention.layer_idx)
        dec = self._loki_rows(
            attention, md, q_dec, rows, k_cache, v_cache, None if k_raw is None else k_raw[rows]
        )
        out[rows] = dec.reshape(num_gen, -1).to(out.dtype)
        logger.info_once(
            "Loki: decode rows of mixed prefill+decode batches are served by Loki",
            key="loki_mixed_decode_active",
        )
        if output_gate is not None:
            out = attention.apply_output_gate(out, output_gate)
        return out

    # ------------------------------------------------------------------------ calibration --
    def _accumulate(self, attention: "Attention", q, k, v, attn_metadata) -> None:
        n_ctx = int(getattr(attn_metadata, "num_ctx_tokens", 0) or 0)
        pre = self._pre_rope_k
        self._pre_rope_k = None
        if n_ctx <= 0 or torch.cuda.is_current_stream_capturing():
            return
        kv, d = attention.num_key_value_heads, attention.head_dim
        k_post = attention.split_qkv(q, k, v)[1][:n_ctx].reshape(n_ctx, kv, d)
        k_pre = k_post if pre is None else pre[:n_ctx].reshape(n_ctx, kv, d)
        if self._moments is None:
            self._moments = LokiKeyMoments(attention.layer_idx, kv, d, k_post.device)
        self._moments.add(k_post, k_pre)
        os.makedirs(_CALIB_DIR, exist_ok=True)
        rank = int(getattr(attention.mapping, "tp_rank", 0))
        name = f"layer_{attention.layer_idx}.pt" if rank == 0 else f"layer_{attention.layer_idx}_rank{rank}.pt"
        self._moments.save(os.path.join(_CALIB_DIR, name))


# ------------------------------------------------------------------------------ diagnostics --
# LOKI_CHECK=1 compares, on the first decode row of every Loki step of a layer (eager only: it
# syncs; run with CUDA graphs off), the engine against the float64 definition (reference.py)
# computed from the TRUE cache contents: the stored key vs the float64 rotation of the raw key,
# the per-head selections, the output vs exact attention over the kernel's own selection, vs the
# reference Loki output, and vs dense attention (the method's own error); plus how well the
# approximate top-k matches the exact top-k (Jaccard, paper Fig. 5) and the exact attention mass
# the selection holds.
_CHECK = os.environ.get("LOKI_CHECK") == "1"
# "list" (default): the union of the group's selections compacted into one list per KV head, read once per row;
# "union": the same bytes by walking every position with predicated loads (the first implementation); "gather": every query
# head gathers its own k rows (the reference code's data movement). Same result.
_ATTN = os.environ.get("LOKI_ATTN", "list")
_MIXED_DECODE = os.environ.get("LOKI_MIXED_DECODE", "1") != "0"
_CALIB_DIR = os.environ.get("LOKI_CALIB_DIR") or None
_CHECK_MAX_STEPS = int(os.environ.get("LOKI_CHECK_STEPS", "4"))
_CHECK_EVERY = int(os.environ.get("LOKI_CHECK_EVERY", "0"))
_CHECK_MIN_LEN = int(os.environ.get("LOKI_CHECK_MIN_LEN", "256"))
# LOKI_CHECK_ALT=<another calibration file>: also score the same query/keys under that transform
_CHECK_ALT = os.environ.get("LOKI_CHECK_ALT") or None
_check_counts: dict[int, int] = {}
_step_counts: dict[int, int] = {}


def _reference_check(hooks, attention, md, q_dec, rows, k_cache, v_cache, sel, out, sm_scale, k_raw):
    layer = attention.layer_idx
    t0 = rows.start
    kv_len = int(md.loki_kv_lens_per_token[t0])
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
        req = int(md.loki_req_idx[t0])
        bt = md.loki_block_table[req]
        kk, vv = ref.gather_request_kv(k_cache, v_cache, bt, kv_len)  # rotated keys
        hkv, _, d = kk.shape
        h = q_dec.shape[1]
        g = h // hkv
        # the stored current key vs the float64 rotation of the raw key
        rot_err = "n/a"
        if k_raw is not None:
            raw = k_raw[0].reshape(hkv, d)
            want_k = ref.rotate(raw[None], hooks._proj64, 1)[0]
            rot_err = f"{((kk[:, kv_len - 1].double() - want_k).abs().max() / want_k.abs().max().clamp_min(1e-30)).item():.2e}"
        orth = (hooks._proj64.transpose(-1, -2) @ hooks._proj64 - torch.eye(d, dtype=torch.float64, device=kk.device)).abs().max().item()
        k_row = params.top_k_for(kv_len)
        r = params.reduced_dim_for(d)
        rule = params.gqa_selection
        want = ref.loki_reference(q_dec[0], kk, vv, reduced_dim=r, top_k=k_row, sm_scale=sm_scale,
                                  gqa_selection=rule)
        matches, jac, mass, ys = [], [], [], []
        qf = q_dec[0].double()
        grouped = sel["idx"].shape[0] == hkv  # the group rules select once per KV head
        for hh in range(h):
            srow = hh // g if grouped else hh
            nsel = int(sel["nsel"][srow, 0])
            got = sel["idx"][srow, 0, :nsel].long()
            gs = set(got.tolist())
            matches.append(len(gs & set(want.i2[hh].tolist())) / max(1, want.k_eff))
            exact_top = set(torch.argsort(want.exact[hh], descending=True, stable=True)[: want.k_eff].tolist())
            jac.append(len(gs & exact_top) / max(1, len(gs | exact_top)))
            p = torch.softmax(want.exact[hh], -1)
            mass.append(p[got].sum().item())
            c = hh // g
            w = torch.softmax(qf[hh] @ kk[c, got].double().T * sm_scale, -1)
            ys.append(w @ vv[c, got].double())
        on_sel = torch.stack(ys)
        dense = ref.dense_reference(q_dec[0], kk, vv, sm_scale)
        got_o = out[0].double()
        scale_ = dense.abs().max().item()
        err_sel = (got_o - on_sel).abs().max().item()
        err_ref = (got_o - want.out).abs().max().item()
        method = ((want.out - dense).abs().sum() / dense.abs().sum()).item()
        # positions any query head of a KV group selected: the rows the attention kernel reads (the
        # union of g per-head sets under the paper's rule; exactly k / S under the group rules)
        if grouped:
            union = [int(sel["nsel"][c, 0]) / kv_len for c in range(hkv)]
        else:
            sel8 = sel["sel"][:, 0, :kv_len].view(hkv, g, kv_len)
            union = [(sel8[c] != 0).any(0).float().mean().item() for c in range(hkv)]
        alt = ""
        if _CHECK_ALT:
            # the SAME query and keys under another transform (paired A/B): un-rotate, re-rotate
            cols_alt = load_components(_CHECK_ALT, layer).double().transpose(-1, -2).to(kk.device)
            back = hooks._proj64.transpose(-1, -2)
            k_alt = torch.einsum("csd,cde->cse", torch.einsum("csd,cde->cse", kk.double(), back), cols_alt)
            q_alt = ref.rotate(ref.rotate(q_dec[0].double(), back, g), cols_alt, g)
            w_alt = ref.loki_reference(q_alt, k_alt, vv, reduced_dim=r, top_k=k_row, sm_scale=sm_scale)
            jac_a, mass_a = [], []
            for hh in range(h):
                ga = set(w_alt.i2[hh].tolist())
                ex = set(torch.argsort(want.exact[hh], descending=True, stable=True)[: want.k_eff].tolist())
                jac_a.append(len(ga & ex) / max(1, len(ga | ex)))
                mass_a.append(torch.softmax(want.exact[hh], -1)[w_alt.i2[hh]].sum().item())
            meth_a = ((w_alt.out - dense).abs().sum() / dense.abs().sum()).item()
            alt = (
                f" ALT[{rotary_type_of(_CHECK_ALT)}] jaccard={min(jac_a):.4f}/{sum(jac_a) / len(jac_a):.4f} "
                f"mass={min(mass_a):.4f}/{sum(mass_a) / len(mass_a):.4f} method_rel_l1_vs_dense={meth_a:.4f}"
            )
        print(
            f"LOKI_CHECK layer={layer} step={n} kv_len={kv_len} k={want.k_eff} d={r} rows={q_dec.shape[0]} gqa={rule} "
            f"key_rot_err={rot_err} proj_orth_err={orth:.1e} "
            f"sel_match={min(matches):.4f}/{sum(matches) / len(matches):.4f} "
            f"jaccard_vs_exact_topk={min(jac):.4f}/{sum(jac) / len(jac):.4f} "
            f"exact_mass_selected={min(mass):.4f}/{sum(mass) / len(mass):.4f} "
            f"union_frac={min(union):.4f}/{sum(union) / len(union):.4f} "
            f"err_vs_own_selection={err_sel:.3e} err_vs_reference={err_ref:.3e} ref_scale={scale_:.3e} "
            f"method_rel_l1_vs_dense={method:.4f}{alt}",
            flush=True,
        )


register_attention_sparse_hooks("loki", LokiHooks)

__all__ = ["LokiHooks"]
