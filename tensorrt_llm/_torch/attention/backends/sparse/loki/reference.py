# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plain-PyTorch definition of Loki for one decode query per request, and of its PCA calibration.

This is the specification the Triton kernels are tested against and what ``LOKI_CHECK`` compares
the engine with. It follows paper Algorithm 1 (arXiv 2406.02542v2) with the details of the authors'
code (see ``params.py``): the rotation is applied after RoPE without mean subtraction, every query
head ranks the tokens of its KV head on its own, and ties go to the LOWER position (stable sort) --
the kernels use the same rule, so the two agree exactly whenever the scores themselves do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class LokiReferenceResult:
    out: torch.Tensor  # [H, D] (dtype of the computation)
    i2: torch.Tensor  # [H, k_eff] selected positions (int64), in selection order
    approx: torch.Tensor  # [H, S] approximate logits (reduced-dimension scores * sm_scale)
    exact: torch.Tensor  # [H, S] exact logits (q_hat . k_hat * sm_scale)
    k_eff: int
    # the group rules (labelled deviations): the pooled, per-head-normalised scores [KV, S] and the one
    # selection per KV head [KV, k_eff] (``i2`` then repeats it to every query head of the group)
    pooled: Optional[torch.Tensor] = None
    i2_group: Optional[torch.Tensor] = None


def rotate(x: torch.Tensor, proj: torch.Tensor, group: int) -> torch.Tensor:
    """``x [..., heads, D] @ P`` with ``P = proj[head // group]`` (``proj``: [KV, D, D], columns =
    principal axes). Computed in float64."""
    heads, d = x.shape[-2], x.shape[-1]
    kv = proj.shape[0]
    assert heads == kv * group, (heads, kv, group)
    xf = x.double().reshape(*x.shape[:-2], kv, group, d)
    out = torch.einsum("...cgd,cde->...cge", xf, proj.double())
    return out.reshape(x.shape)


def loki_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    reduced_dim: int,
    top_k: int,
    proj: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    compute_dtype: torch.dtype = torch.float64,
    gqa_selection: str = "per_head",
) -> LokiReferenceResult:
    """Loki for ONE decode query.

    Args:
        q: ``[H, D]`` post-RoPE query of the token being generated.
        k, v: ``[KV, S, D]`` the request's whole key / value history, the current token included.
        reduced_dim: ``d``, the number of leading principal components used for ranking.
        top_k: ``k`` (clipped to ``[1, S]``).
        proj: ``[KV, D, D]`` projection (columns = principal axes) applied to ``q`` and ``k``; None
            when both are already in the PCA basis (the engine's cache holds rotated keys).
        sm_scale: the model's softmax scale (default ``D ** -0.5``, the reference code's).
        gqa_selection: ``"per_head"`` (the paper: every query head its own top-k) or the labelled
            deviations ``"sum_prob"`` / ``"max_prob"``: one top-k per KV head on the sum / max over the
            group of the heads' softmax-normalised approximate scores (``params.GqaSelection``).
    """
    h, d = q.shape
    kv, s, _ = k.shape
    g = h // kv
    if sm_scale is None:
        sm_scale = d**-0.5
    if proj is not None:
        q = rotate(q, proj, g)
        k = torch.einsum("csd,cde->cse", k.double(), proj.double())  # [KV, S, D], per KV head
    qf = q.to(compute_dtype).view(kv, g, d)
    kf = k.to(compute_dtype)
    vf = v.to(compute_dtype)
    r = max(1, min(int(reduced_dim), d))
    # line 5: approximate scores from the first r principal components
    approx = torch.einsum("cgr,csr->cgs", qf[..., :r], kf[..., :r]) * sm_scale  # [KV, g, S]
    exact = torch.einsum("cgd,csd->cgs", qf, kf) * sm_scale
    # lines 6-7: top-k per QUERY head (the paper) -- or, for the group rules, one top-k per KV head
    k_eff = max(1, min(int(top_k), s))
    pooled = None
    i2_group = None
    if gqa_selection == "per_head":
        i2 = torch.argsort(approx, dim=-1, descending=True, stable=True)[..., :k_eff]  # [KV, g, k]
    elif gqa_selection in ("sum_prob", "max_prob"):
        prob = torch.softmax(approx, dim=-1)  # each head normalised over the row's positions
        pooled = prob.sum(1) if gqa_selection == "sum_prob" else prob.amax(1)  # [KV, S]
        i2_group = torch.argsort(pooled, dim=-1, descending=True, stable=True)[..., :k_eff]  # [KV, k]
        i2 = i2_group[:, None, :].expand(kv, g, k_eff)
    else:
        raise ValueError(f"unknown gqa_selection {gqa_selection!r}")
    # lines 8-9: exact attention over the selected keys and values
    w = torch.softmax(exact.gather(-1, i2), dim=-1)  # [KV, g, k]
    vsel = vf[:, None].expand(kv, g, s, d).gather(2, i2[..., None].expand(kv, g, k_eff, d))
    y = torch.einsum("cgk,cgkd->cgd", w, vsel)
    return LokiReferenceResult(
        out=y.reshape(h, d),
        i2=i2.reshape(h, k_eff),
        approx=approx.reshape(h, s),
        exact=exact.reshape(h, s),
        k_eff=k_eff,
        pooled=pooled,
        i2_group=i2_group,
    )


def dense_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: Optional[float] = None,
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Exact attention of one query over ``[KV, S, D]`` keys / values -> ``[H, D]``."""
    h, d = q.shape
    kv = k.shape[0]
    g = h // kv
    if sm_scale is None:
        sm_scale = d**-0.5
    qf = q.to(compute_dtype).view(kv, g, d)
    w = torch.softmax(torch.einsum("cgd,csd->cgs", qf, k.to(compute_dtype)) * sm_scale, dim=-1)
    return torch.einsum("cgs,csd->cgd", w, v.to(compute_dtype)).reshape(h, d)


def gather_request_kv(
    k_cache: torch.Tensor, v_cache: torch.Tensor, block_ids: torch.Tensor, kv_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[slots, KV, tpb, D]`` paged views + one request's page ids -> ``[KV, kv_len, D]`` K and V."""
    tpb = k_cache.shape[2]
    nb = (kv_len + tpb - 1) // tpb
    blocks = block_ids[:nb].long()
    kk = k_cache[blocks].permute(1, 0, 2, 3).reshape(k_cache.shape[1], nb * tpb, -1)[:, :kv_len]
    vv = v_cache[blocks].permute(1, 0, 2, 3).reshape(v_cache.shape[1], nb * tpb, -1)[:, :kv_len]
    return kk, vv


def pca_from_moments(
    n: int, total: torch.Tensor, outer: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PCA of ``n`` key vectors per head from their moments, as ``sklearn.decomposition.PCA().fit``
    (the reference ``pca_analysis/pca.py``): centred covariance, components sorted by explained
    variance, rows = principal axes, sign fixed so each axis' largest-magnitude entry is positive.

    Args:
        total: ``[heads, D]`` sum of the vectors; outer: ``[heads, D, D]`` sum of their outer products.

    Returns:
        ``(components [heads, D, D] (rows), mean [heads, D], explained_variance_ratio [heads, D])``,
        float64.
    """
    if n < 2:
        raise ValueError(f"PCA needs at least 2 vectors, got {n}")
    total = total.double()
    outer = outer.double()
    mean = total / n
    cov = (outer - n * mean[:, :, None] * mean[:, None, :]) / (n - 1)
    cov = 0.5 * (cov + cov.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(cov)  # ascending
    evals = evals.flip(-1).clamp_min(0.0)
    comps = evecs.flip(-1).transpose(-1, -2).contiguous()  # rows, descending variance
    idx = comps.abs().argmax(-1, keepdim=True)
    sign = torch.sign(comps.gather(-1, idx))
    sign[sign == 0] = 1.0
    comps = comps * sign
    ratio = evals / evals.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
    return comps, mean, ratio


__all__ = [
    "LokiReferenceResult",
    "dense_reference",
    "gather_request_kv",
    "loki_reference",
    "pca_from_moments",
    "rotate",
]
