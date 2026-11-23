# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse ``transform_fold``: the transform file's per-layer randomized Hadamard folded into the attention
projections at weight load, so that only the rotated mean subtraction runs per step.

The runtime transform (``transform.py``) of KV head ``c`` and its query heads ``h`` is ::

    q'_h = H diag(s_c) q_h,    k'_c = H diag(1/s_c) (k_c - mu_c),    v'_c = H v_c (rotate_v),    o_h = H^T o'_h

with ``q_h = W_qh x (+ b_qh)``, ``k_c = W_kc x``, ``v_c = W_vc x`` the rows of the fused qkv projection and ``out =
sum_h Wo_h o_h`` the o_proj. Without RoPE / QK-norm / output gate between the projection and the attention (the
Nemotron-H attention layers), the linear parts fold into the weights (and biases) once:

    W_qh <- H diag(s_c) W_qh,    W_kc <- H diag(1/s_c) W_kc,    W_vc <- H W_vc,    Wo_h <- Wo_h H^T

and the runtime keeps ``k'' = W_kc x - mu'_c`` with ``mu'_c = H diag(1/s_c) mu_c`` (``JQSLayerTransform.
folded_residual``: the mean-only transform, fused into the K store) -- the same q' / k' / v' / output in real
arithmetic. The folded weights are computed in float64 and rounded to the checkpoint dtype once
(``fold_attention_weights`` reports that rounding error); the per-step q / k / v then come out of the projection GEMM
in its output dtype (bf16), where the runtime transform worked on the bf16 projections in f32.

Refused (``check_foldable``): RoPE (a rotation does not commute with the position-dependent RoPE rotation),
QK-norm (an RMS norm over the head dim is not rotation-equivariant with its per-channel weight), an attention output
gate (elementwise on o, the unrotated basis), quantized projection weights, LoRA, helix context parallelism.
"""

from __future__ import annotations

from typing import Optional

import torch

from .transform import JQSLayerTransform, hadamard_matrix, load_layer_file, load_layer_transform

_FLOAT_WEIGHTS = (torch.bfloat16, torch.float16, torch.float32)


def check_foldable(attention) -> None:
    """Raise ``ValueError`` unless the attention layer's projections can absorb the transform (module docstring)."""
    why = []
    pe = getattr(attention, "pos_embd_params", None)
    if pe is not None and (pe.type.is_rope() or pe.type.is_mrope()):
        why.append("RoPE")
    if getattr(attention, "rotary_emb", None) is not None:
        why.append("a rotary embedding")
    if getattr(attention, "q_norm", None) is not None or getattr(attention, "k_norm", None) is not None:
        why.append("QK-norm")
    else:
        from tensorrt_llm._torch.attention.attention import Attention

        if isinstance(attention, Attention) and type(attention).apply_qk_norm is not Attention.apply_qk_norm:
            why.append(f"QK-norm ({type(attention).__name__}.apply_qk_norm)")
    if getattr(attention, "attn_output_gate", False):
        why.append("an attention output gate")
    mapping = getattr(attention, "mapping", None)
    if mapping is not None and int(getattr(mapping, "cp_size", 1) or 1) > 1:
        why.append("context parallelism")
    for name in ("qkv_proj", "o_proj"):
        lin = getattr(attention, name, None)
        w = getattr(lin, "weight", None)
        if w is None or w.dim() != 2 or w.dtype not in _FLOAT_WEIGHTS:
            why.append(f"{name} weight {None if w is None else (w.dtype, tuple(w.shape))} (needs a dense float matrix)")
            continue
        qc = getattr(lin, "quant_config", None)
        if qc is not None and qc.layer_quant_mode.has_any_quant(exclude_kv_cache=True):
            why.append(f"{name} is quantized")
        if getattr(lin, "lora", None) is not None and name == "qkv_proj":
            why.append("LoRA on qkv_proj")
    if why:
        raise ValueError(f"Jet-QSparse transform_fold refused on attention layer {getattr(attention, 'layer_idx', '?')} "
                         f"({type(attention).__name__}): {', '.join(why)}. The fold needs a plain linear map from the "
                         f"projections to the attention (the Nemotron-H attention layers); use the runtime transform "
                         f"(transform_fold=False) instead.")


def fold_matrices(xf: JQSLayerTransform, num_heads: int):
    """float64 CPU ``(Mq [H, D, D], Mk [KV, D, D], Mv [D, D] or None, Mo [D, D] or None)``: per query head / KV head
    the map folded into its projection rows (``W <- M W``), and the right factor of an o_proj column block (``Wo_h <-
    Wo_h Mo``); ``None`` = untouched."""
    d, kv = xf.d, xf.kv
    if num_heads % kv:
        raise ValueError(f"{num_heads} query heads are not a multiple of {kv} KV heads")
    g = num_heads // kv
    hm = hadamard_matrix(xf.seed, d)  # identity for hadamard_seed=None
    s = xf.s.double().cpu() if xf.s is not None else torch.ones(kv, d, dtype=torch.float64)
    mk = hm[None] * (1.0 / s)[:, None, :]  # H diag(1/s_c)
    mq_c = hm[None] * s[:, None, :]  # H diag(s_c)
    mq = mq_c.repeat_interleave(g, 0)
    mv = hm if xf.rotate_v else None
    mo = hm.T.contiguous() if xf.rotate_v else None
    return mq, mk, mv, mo


def _rows_fold(w: torch.Tensor, m: torch.Tensor, d: int):
    """``w [n * d, cols]`` (n heads of d rows) -> float64 ``m[i] @ w_i`` for each head i (m ``[n, d, d]`` float64)."""
    n = m.shape[0]
    return torch.einsum("hij,hjk->hik", m.to(w.device), w.double().view(n, d, -1)).reshape(n * d, -1)


def _rounding(exact: torch.Tensor, stored: torch.Tensor) -> dict:
    e = (stored.double() - exact)
    return dict(rel_fro=float(e.norm() / exact.norm().clamp_min(1e-300)),
                max_abs=float(e.abs().max()), max_rel_elem=float((e.abs() / exact.abs().clamp_min(1e-30)).max()))


@torch.no_grad()
def fold_into_weights(qkv_weight: torch.Tensor, qkv_bias: Optional[torch.Tensor], o_weight: torch.Tensor,
                      xf: JQSLayerTransform, num_heads: int) -> dict:
    """Fold ``xf`` (local heads) IN PLACE into the fused qkv projection ``qkv_weight [(H + 2 KV) D, hidden]`` (rows q,
    k, v), its bias, and ``o_weight [hidden, H D]`` (o_proj; only with ``rotate_v``). Returns the rounding error of
    the folded weights vs their float64 values (``rel_fro`` = ||rounded - exact||_F / ||exact||_F, per matrix)."""
    d, kv = xf.d, xf.kv
    qs, ks = num_heads * d, kv * d
    if qkv_weight.shape[0] != qs + 2 * ks:
        raise ValueError(f"qkv weight has {qkv_weight.shape[0]} rows, expected {qs + 2 * ks} (H={num_heads}, KV={kv}, "
                         f"D={d})")
    if o_weight.shape[1] != qs:
        raise ValueError(f"o_proj weight has {o_weight.shape[1]} input columns, expected {qs}")
    mq, mk, mv, mo = fold_matrices(xf, num_heads)
    stats = {}
    parts = [("q", slice(0, qs), mq), ("k", slice(qs, qs + ks), mk)]
    if mv is not None:
        parts.append(("v", slice(qs + ks, qs + 2 * ks), mv[None].expand(kv, d, d)))
    for name, rows, m in parts:
        exact = _rows_fold(qkv_weight[rows], m, d)
        qkv_weight[rows].copy_(exact.to(qkv_weight.dtype))
        stats[f"w{name}"] = _rounding(exact, qkv_weight[rows])
        if qkv_bias is not None:
            eb = _rows_fold(qkv_bias[rows].view(-1, 1), m, d).view(-1)
            qkv_bias[rows].copy_(eb.to(qkv_bias.dtype))
    if mo is not None:
        n = num_heads
        exact = torch.einsum("ohj,jk->ohk", o_weight.double().view(o_weight.shape[0], n, d),
                             mo.to(o_weight.device)).reshape(o_weight.shape[0], n * d)
        o_weight.copy_(exact.to(o_weight.dtype))
        stats["wo"] = _rounding(exact, o_weight)
    return stats


def layer_transform_for_fold(path: str, layer_idx: int, *, head_dim: int, num_kv_heads: int, device,
                             tp_size: int = 1, tp_rank: int = 0) -> JQSLayerTransform:
    """The layer's transform from ``path`` by its own ``attn_layers`` (the model's attention layer ids are checked
    against them at the layer's first forward, ``transform.layer_entry``)."""
    layers, _, _ = load_layer_file(path)
    if int(layer_idx) not in layers:
        raise ValueError(f"Jet-QSparse transform_fold: {path!r} has no entry for attention layer {layer_idx} (its "
                         f"layers: {layers[:12]}{'...' if len(layers) > 12 else ''}) -- wrong file for this model")
    return load_layer_transform(path, layers, layer_idx, head_dim=head_dim, num_kv_heads=num_kv_heads, device=device,
                                tp_size=tp_size, tp_rank=tp_rank)


def fold_attention_weights(attention, path: str, *, tp_size: int = 1, tp_rank: int = 0) -> dict:
    """``transform_fold`` at weight load: check the layer (``check_foldable``), fold its transform from ``path`` into
    ``attention.qkv_proj`` / ``attention.o_proj`` in place; returns ``{"ordinal", "seed", "rotate_v", "stats"}``."""
    check_foldable(attention)
    w = attention.qkv_proj.weight
    xf = layer_transform_for_fold(path, attention.layer_idx, head_dim=attention.head_dim,
                                  num_kv_heads=attention.num_key_value_heads, device=w.device, tp_size=tp_size,
                                  tp_rank=tp_rank)
    bias = getattr(attention.qkv_proj, "bias", None)
    stats = fold_into_weights(w.data, None if bias is None else bias.data, attention.o_proj.weight.data, xf,
                              attention.num_heads)
    return dict(ordinal=xf.ordinal, seed=xf.seed, rotate_v=xf.rotate_v, has_s=xf.s is not None,
                has_mu=xf.mu is not None, stats=stats)


__all__ = ["check_foldable", "fold_attention_weights", "fold_into_weights", "fold_matrices",
           "layer_transform_for_fold"]
