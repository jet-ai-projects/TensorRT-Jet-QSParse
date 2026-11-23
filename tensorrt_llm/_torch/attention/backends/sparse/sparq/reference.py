# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plain-PyTorch definition of SparQ Attention for one decode query per request.

This is the specification the Triton kernels are tested against and what ``SPARQ_CHECK`` compares
the engine with. It follows the paper (arXiv 2312.04985v6, Algorithm 1 plus the GQA rules of
Sec. 4) and exposes each point where the two reference implementations differ as an option (see
``params.py``). Ties are broken toward the LOWER index (stable sort) for both the component
selection and the position selection -- the kernels use the same rule, so the two agree exactly
whenever the scores themselves do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class SparQReferenceResult:
    out: torch.Tensor  # [H, D] (dtype of the computation)
    i1: torch.Tensor  # [KV, r] component indices (int64)
    i2: torch.Tensor  # [KV, k_eff] selected positions (int64), in selection order
    alpha: torch.Tensor  # [H] total approximate score of the selection
    s_hat: torch.Tensor  # [H, S] approximate softmax scores
    logits_hat: torch.Tensor  # [H, S] approximate logits (softmax input)
    k_eff: int
    local: int


def sparq_components(
    q: torch.Tensor, num_kv_heads: int, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Step 1 component selection for a batch of rows.

    Args:
        q: ``[T, H, D]``.

    Returns:
        ``(i1 [T, KV, rank] int64, coverage [T, H] float32)`` where ``coverage =
        ||q_h[i1]||_1 / ||q_h||_1`` (1 for an all-zero query head). ``|q|`` is summed over each
        GQA group in float32 before the top-``rank`` (paper Sec. 4); ties go to the lower index.
    """
    t, h, d = q.shape
    g = h // num_kv_heads
    qa = q.float().abs().view(t, num_kv_heads, g, d)
    i1 = torch.argsort(qa.sum(2), dim=-1, descending=True, stable=True)[..., :rank]
    sel = qa.gather(-1, i1[:, :, None, :].expand(t, num_kv_heads, g, rank))
    num = sel.sum(-1)
    den = qa.sum(-1)
    coverage = torch.where(den > 0, num / den.clamp_min(torch.finfo(torch.float32).tiny), 1.0)
    return i1, coverage.reshape(t, h)


def sparq_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    rank: int,
    top_k: int,
    local: int,
    sm_scale: Optional[float] = None,
    gqa_selection: str = "sum_prob",
    reallocation: bool = False,
    compute_dtype: torch.dtype = torch.float64,
    i1: Optional[torch.Tensor] = None,
) -> SparQReferenceResult:
    """SparQ Attention for ONE decode query.

    Args:
        q: ``[H, D]`` post-RoPE query of the token being generated.
        k, v: ``[KV, S, D]`` the request's whole key / value history, the current token included.
        rank: ``r``; top_k: ``k`` (clipped to ``S``); local: ``l`` (last ``l`` positions forced).
        sm_scale: the model's softmax scale (default ``D ** -0.5``). The approximate scores use
            ``sm_scale / sqrt(coverage)``, i.e. the paper's ``1 / tau`` when ``sm_scale = D**-0.5``.
        gqa_selection: ``"sum_prob"`` (paper) or ``"sum_logit"`` (llm-inference-research).
        reallocation: step 3 (mean-value mixing).
        i1: optional precomputed component indices ``[KV, r]`` (to isolate later steps in tests).
    """
    h, d = q.shape
    kv, s, _ = k.shape
    g = h // kv
    if sm_scale is None:
        sm_scale = d**-0.5
    qf = q.to(compute_dtype).view(kv, g, d)
    kf = k.to(compute_dtype)
    vf = v.to(compute_dtype)

    # ---- step 1: r largest components of |q| (summed over the group), approximate scores
    if i1 is None:
        i1 = torch.argsort(qf.abs().sum(1), dim=-1, descending=True, stable=True)[:, :rank]
    i1 = i1.long()
    qsel = qf.gather(-1, i1[:, None, :].expand(kv, g, rank))  # [KV, g, r]
    den = qf.abs().sum(-1)
    coverage = torch.where(den > 0, qsel.abs().sum(-1) / den.clamp_min(1e-300), 1.0)  # [KV, g]
    ksel = kf.gather(-1, i1[:, None, :].expand(kv, s, rank))  # [KV, S, r]
    logits_hat = torch.einsum("cgr,csr->cgs", qsel, ksel) * (sm_scale / coverage.sqrt())[..., None]
    s_hat = torch.softmax(logits_hat, dim=-1)  # [KV, g, S]

    # ---- step 2: top-k positions of the group score, the last `local` forced
    k_eff = min(top_k, s)
    local = min(local, k_eff)
    if gqa_selection == "sum_prob":
        group_score = s_hat.sum(1)
    elif gqa_selection == "sum_logit":
        group_score = logits_hat.sum(1)
    else:
        raise ValueError(f"unknown gqa_selection {gqa_selection!r}")
    if local > 0:
        group_score = group_score.clone()
        group_score[:, s - local :] = math.inf
    i2 = torch.argsort(group_score, dim=-1, descending=True, stable=True)[:, :k_eff]  # [KV, k]

    ksub = kf.gather(1, i2[..., None].expand(kv, k_eff, d))  # [KV, k, D]
    vsub = vf.gather(1, i2[..., None].expand(kv, k_eff, d))
    w = torch.softmax(torch.einsum("cgd,ckd->cgk", qf, ksub) * sm_scale, dim=-1)
    y = torch.einsum("cgk,ckd->cgd", w, vsub)

    # ---- step 3: mean value reallocation
    alpha = s_hat.gather(-1, i2[:, None, :].expand(kv, g, k_eff)).sum(-1)  # [KV, g]
    if reallocation:
        v_bar = vf.mean(1)  # [KV, D]
        y = alpha[..., None] * y + (1 - alpha[..., None]) * v_bar[:, None, :]
    return SparQReferenceResult(
        out=y.reshape(h, d),
        i1=i1,
        i2=i2,
        alpha=alpha.reshape(h),
        s_hat=s_hat.reshape(h, s),
        logits_hat=logits_hat.reshape(h, s),
        k_eff=k_eff,
        local=local,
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


__all__ = [
    "SparQReferenceResult",
    "dense_reference",
    "gather_request_kv",
    "sparq_components",
    "sparq_reference",
]
