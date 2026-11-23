# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-torch reference of TriAttention scoring and selection (the fidelity oracle).

Semantics follow the paper's HF implementation (github.com/WeianMao/triattention,
``methods/triattention.py`` + ``methods/pruning_utils.py``) in the configuration behind
the paper's tables: scores over the evictable window only, z-normalized per (layer,
query head) with population std clamped at 1e-6, GQA max over the query group,
``per_head`` = mean over layers of the per-layer group max, one top-k per KV head.

Scores are computed on the keys **as stored in the KV cache** (post-RoPE): with the
key rotated by its own position p, the paper's offset-averaged phase reduces to one
complex weight per band at the round position L:

    W_f(L) = mean_d exp(i omega_f (L + d)),   d in {1, 2, 4, ..., 2^16}
    S(k)   = sum_f s_f Re(E[q_f] conj(k_f) W_f(L)) + sum_f s_f (E|q_f| - |E q_f|) |k_f|

which equals the HF path's ``mean_d cos(omega_f (L - p + d) + phi_f)`` term exactly
(the HF path un-rotates the key first; see the follow-up note arXiv 2607.13051).
Non-rotary bands have omega = 0 and therefore W_f = 1.

Everything here is float64 by default so that it can adjudicate between fp32
implementations (the HF path evaluates cos of arguments up to ~1e5 rad in fp32).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch

from .tri_bands import BandTable, split_bands

STD_EPSILON = 1e-6


def geometric_offsets(max_length: int = 65536) -> torch.Tensor:
    """{1, 2, 4, ..., <= max_length} as float64 (the reference's ``build_geometric_offsets``)."""
    if max_length < 1:
        raise ValueError("offset_max_length must be >= 1")
    values = []
    value = 1
    while value <= max_length:
        values.append(float(value))
        value *= 2
    return torch.tensor(values, dtype=torch.float64)


def mean_phase(
    omega: torch.Tensor, positions: torch.Tensor, offsets: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(mean_d cos(omega (p + d)), mean_d sin(omega (p + d)))`` -> two ``[P, F]`` float64 tensors."""
    omega = omega.to(torch.float64)
    positions = positions.to(torch.float64)
    offsets = offsets.to(torch.float64)
    angle = (positions[:, None, None] + offsets[None, :, None]) * omega[None, None, :]
    return torch.cos(angle).mean(dim=1), torch.sin(angle).mean(dim=1)


def apply_rope_bands(
    keys: torch.Tensor, positions: torch.Tensor, band: BandTable, *, inverse: bool = False
) -> torch.Tensor:
    """Rotate ``keys[..., N, D]`` at ``positions[N]`` band-wise (the model's own RoPE in band form).

    Only rotary bands (omega > 0) move; attention scaling (freq_scale) is applied to
    rotary bands like the HF rotary does (cos/sin carry ``attention_scaling``).
    """
    real, imag = split_bands(keys.to(torch.float64), band.band_dims)
    angle = positions.to(torch.float64)[:, None] * band.omega.to(torch.float64)[None, :]
    if inverse:
        angle = -angle
    cos, sin = torch.cos(angle), torch.sin(angle)
    scale = torch.sqrt(band.freq_scale_sq.to(torch.float64))[None, :]
    if inverse:
        scale = 1.0 / scale
    rot_real = (real * cos - imag * sin) * scale
    rot_imag = (imag * cos + real * sin) * scale
    out = keys.to(torch.float64).clone()
    dims = band.band_dims.to(keys.device)
    out[..., dims[:, 0]] = rot_real
    out[..., dims[:, 1]] = rot_imag
    return out


def tri_scores_stored(
    keys_by_layer: Sequence[torch.Tensor],
    round_position: int,
    e_q: torch.Tensor,
    e_q_norm: torch.Tensor,
    band: BandTable,
    offsets: Optional[torch.Tensor] = None,
    *,
    disable_mlr: bool = False,
    disable_trig: bool = False,
) -> torch.Tensor:
    """Raw scores ``[L, H, N]`` (float64) from stored keys ``keys_by_layer[l]: [Hkv, N, D]``.

    ``e_q``: complex ``[L, H, F]`` query centers, ``e_q_norm``: ``[L, H, F]`` mean |q_f|,
    both indexed by the scored-layer position ``l`` (not the global layer id).
    """
    if offsets is None:
        offsets = geometric_offsets()
    num_layers = len(keys_by_layer)
    num_q_heads = int(e_q.shape[1])
    wc, ws = mean_phase(band.omega, torch.tensor([round_position]), offsets)
    wc, ws = wc[0], ws[0]  # [F]
    scale = band.freq_scale_sq.to(torch.float64)
    q_real = e_q.real.to(torch.float64)
    q_imag = e_q.imag.to(torch.float64)
    mlr_coef = e_q_norm.to(torch.float64) - e_q.abs().to(torch.float64)
    if disable_mlr:
        mlr_coef = e_q_norm.to(torch.float64)
    out = []
    for layer in range(num_layers):
        keys = keys_by_layer[layer].to(torch.float64)
        num_kv_heads = int(keys.shape[0])
        group = num_q_heads // num_kv_heads
        k_real, k_imag = split_bands(keys, band.band_dims)  # [Hkv, N, F]
        k_abs = torch.sqrt(k_real.square() + k_imag.square())
        head_scores = []
        for head in range(num_q_heads):
            kv = head // group
            qr, qi = q_real[layer, head], q_imag[layer, head]
            # z = E[q] conj(k):  Re = qr kr + qi ki ; Im = qi kr - qr ki
            z_real = qr * k_real[kv] + qi * k_imag[kv]
            z_imag = qi * k_real[kv] - qr * k_imag[kv]
            trig = (scale * (z_real * wc - z_imag * ws)).sum(dim=-1)
            norm = (scale * mlr_coef[layer, head] * k_abs[kv]).sum(dim=-1)
            head_scores.append(norm if disable_trig else trig + norm)
        out.append(torch.stack(head_scores))
    return torch.stack(out)  # [L, H, N]


def znorm_rows(scores: torch.Tensor) -> torch.Tensor:
    """HF normalization: per row over the last dim, population std clamped at 1e-6."""
    mean = scores.mean(dim=-1, keepdim=True)
    std = scores.std(dim=-1, unbiased=False, keepdim=True).clamp_min(STD_EPSILON)
    return (scores - mean) / std


@dataclass
class Selection:
    """Keep sets in absolute cache ordinals (pinned prefix first, then sorted kept tokens)."""

    mode: str
    keep: torch.Tensor  # union: [K]; per_head: [Hkv, K]; per_layer_perhead: [L, Hkv, K]
    aggregated: torch.Tensor  # the scores the top-k ran on (same leading dims, [.., N_evictable])


def select_keep(
    scores: torch.Tensor,
    *,
    mode: str,
    num_kv_heads: int,
    pinned_length: int,
    keep_count: int,
    normalize: bool = True,
    layer_perhead_aggregation: str = "max",
    noise: Optional[torch.Tensor] = None,
) -> Selection:
    """Turn raw ``[L, H, N]`` scores over the evictable window into keep sets.

    ``scores`` must cover only the evictable tokens (positions ``pinned_length ..``
    of the cache), exactly like the HF path scores ``cache[decode_start:]``.
    ``keep_count`` is the number of evictable tokens to keep (``min(decode_budget,
    decode_count)`` in HF terms). ``noise`` (optional, same shape as ``scores``)
    reproduces HF's uniform 1e-6 tie noise when a seeded comparison is wanted.
    """
    num_layers, num_q_heads, width = scores.shape
    group = num_q_heads // num_kv_heads
    keep_count = min(int(keep_count), int(width))
    prefix = torch.arange(pinned_length, dtype=torch.int64)

    if mode == "per_layer_perhead":
        # Independent per layer: normalize per layer, aggregate the group, top-k per (layer, head).
        rows = []
        aggregated = []
        for layer in range(num_layers):
            layer_scores = scores[layer]
            if normalize:
                layer_scores = znorm_rows(layer_scores)
            if noise is not None:
                layer_scores = layer_scores + noise[layer]
            grouped = layer_scores.view(num_kv_heads, group, width)
            agg = (
                grouped.mean(dim=1)
                if layer_perhead_aggregation == "mean"
                else grouped.max(dim=1).values
            )
            aggregated.append(agg)
            top = agg.topk(keep_count, dim=-1, largest=True).indices + pinned_length
            top = torch.sort(top, dim=-1).values
            rows.append(torch.cat([prefix[None].expand(num_kv_heads, -1), top], dim=1))
        return Selection(mode, torch.stack(rows), torch.stack(aggregated))

    head_matrix = scores.reshape(num_layers * num_q_heads, width)
    if normalize:
        head_matrix = znorm_rows(head_matrix)
    if noise is not None:
        head_matrix = head_matrix + noise.reshape(num_layers * num_q_heads, width)

    if mode == "per_head":
        per_layer_max = head_matrix.view(num_layers, num_kv_heads, group, width).max(dim=2).values
        aggregated = per_layer_max.mean(dim=0)  # [Hkv, width]
        top = aggregated.topk(keep_count, dim=-1, largest=True).indices + pinned_length
        top = torch.sort(top, dim=-1).values
        keep = torch.cat([prefix[None].expand(num_kv_heads, -1), top], dim=1)
        return Selection(mode, keep, aggregated)

    if mode == "union":
        # HF: union of per-row top-k re-ranked by the row max == top-k of the row max.
        combined = head_matrix.max(dim=0).values  # [width]
        top = combined.topk(keep_count, largest=True).indices + pinned_length
        keep = torch.sort(torch.cat([prefix, top])).values
        return Selection(mode, keep, combined)

    raise ValueError(f"unknown eviction mode {mode!r}")


def hf_keep_count(
    *, budget: int, pinned_length: int, cache_length: int, budget_includes_prompt: bool
) -> int:
    """How many evictable tokens survive a round.

    HF/paper accounting (``budget_includes_prompt=True``): the whole cache (prompt +
    decode) fits in ``budget``. Upstream TRT-LLM accounting: ``budget`` decode tokens
    on top of the pinned prompt.
    """
    evictable = max(0, cache_length - pinned_length)
    if budget_includes_prompt:
        return max(0, min(budget - pinned_length, evictable))
    return min(budget, evictable)


def compare_keep_sets(
    ours: torch.Tensor,
    reference: torch.Tensor,
    aggregated_reference: torch.Tensor,
    *,
    pinned_length: int,
    rel_tol: float = 1e-6,
) -> dict:
    """Compare keep sets row by row; differences confined to threshold ties are not failures.

    Returns ``{"rows": R, "exact_rows": e, "tie_only_rows": t, "mismatch_rows": m, "worst": ...}``.
    """
    ours = ours.reshape(-1, ours.shape[-1]).cpu()
    reference = reference.reshape(-1, reference.shape[-1]).cpu()
    agg = aggregated_reference.reshape(reference.shape[0], -1).to(torch.float64).cpu()
    if ours.shape != reference.shape:
        raise ValueError(f"keep-set shape mismatch {tuple(ours.shape)} vs {tuple(reference.shape)}")
    exact = tie_only = mismatch = 0
    worst = None
    for row in range(reference.shape[0]):
        a = set(ours[row].tolist())
        b = set(reference[row].tolist())
        if a == b:
            exact += 1
            continue
        only_ours = sorted(a - b)
        only_ref = sorted(b - a)
        # Threshold = lowest kept reference score among evictable tokens.
        kept_evictable = [t - pinned_length for t in b if t >= pinned_length]
        threshold = agg[row][kept_evictable].min()
        scale = max(float(agg[row].abs().max()), 1.0)
        tied = all(
            abs(float(agg[row][t - pinned_length]) - float(threshold)) <= rel_tol * scale
            for t in only_ours + only_ref
            if t >= pinned_length
        ) and all(t >= pinned_length for t in only_ours + only_ref)
        if tied:
            tie_only += 1
        else:
            mismatch += 1
            gap = max(
                abs(float(agg[row][t - pinned_length]) - float(threshold))
                for t in only_ours + only_ref
                if t >= pinned_length
            )
            if worst is None or gap > worst[0]:
                worst = (gap, row, only_ours[:8], only_ref[:8])
    return dict(
        rows=int(reference.shape[0]),
        exact_rows=exact,
        tie_only_rows=tie_only,
        mismatch_rows=mismatch,
        worst=worst,
    )


def reference_round(
    keys_by_layer: Sequence[torch.Tensor],
    *,
    logical_length: int,
    pinned_length: int,
    keep_count: int,
    e_q: torch.Tensor,
    e_q_norm: torch.Tensor,
    band: BandTable,
    mode: str,
    normalize: bool = True,
    offsets: Optional[torch.Tensor] = None,
    layer_perhead_aggregation: str = "max",
) -> Tuple[Selection, torch.Tensor]:
    """One full reference eviction round on stored keys. Returns (selection, raw scores [L,H,N_evictable])."""
    evictable = [keys[:, pinned_length:] for keys in keys_by_layer]
    scores = tri_scores_stored(evictable, logical_length, e_q, e_q_norm, band, offsets)
    selection = select_keep(
        scores,
        mode=mode,
        num_kv_heads=int(keys_by_layer[0].shape[0]),
        pinned_length=pinned_length,
        keep_count=keep_count,
        normalize=normalize,
        layer_perhead_aggregation=layer_perhead_aggregation,
    )
    return selection, scores


def synthetic_calibration(
    num_layers: int,
    num_q_heads: int,
    band: BandTable,
    *,
    concentration: float = 0.9,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Random but plausible (E[q_f], E|q_f|) with |E q| <= E|q| (mean resultant length <= 1)."""
    gen = torch.Generator().manual_seed(seed)
    F = band.num_bands
    e_q = torch.randn(num_layers, num_q_heads, F, 2, generator=gen)
    e_q = torch.complex(e_q[..., 0], e_q[..., 1]).to(torch.complex64)
    resultant = (
        torch.rand(num_layers, num_q_heads, F, generator=gen) * (1 - concentration) + concentration
    )
    e_q_norm = (e_q.abs() / resultant).to(torch.float32)
    return e_q, e_q_norm


def synthetic_cache(
    num_layers: int,
    num_kv_heads: int,
    length: int,
    band: BandTable,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> List[torch.Tensor]:
    """Stored keys ``[Hkv, N, D]`` per layer: random pre-RoPE keys rotated at positions 0..N-1."""
    gen = torch.Generator().manual_seed(seed)
    positions = torch.arange(length)
    out = []
    for _ in range(num_layers):
        raw = torch.randn(num_kv_heads, length, band.head_dim, generator=gen)
        out.append(apply_rope_bands(raw, positions, band).to(dtype))
    return out
