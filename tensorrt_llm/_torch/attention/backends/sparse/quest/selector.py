# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quest page selection, in plain PyTorch.

This is the reference definition of the algorithm for this repository: the Triton kernels in
``kernels.py`` are tested against it, and it is what the fidelity tests compare with the upstream
simulation. It is deliberately written for clarity over speed and runs on CPU.

The algorithm (Tang et al., ICML 2024, arXiv 2406.10774, Algorithm 1):

  * on append, keep the per-channel min ``m`` and max ``M`` of the post-RoPE Keys in each page;
  * at decode, score every page by ``sum_i max(q_i * m_i, q_i * M_i)`` -- an upper bound on
    ``q . k`` for every key ``k`` in the page, whatever the sign of ``q_i``;
  * attend only to the top-K pages, normalising softmax over those pages alone.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F

from .params import GroupReduction, SelectionConvention

__all__ = [
    "group_reduce_scores",
    "page_bound_scores",
    "page_bound_scores_matmul",
    "page_minmax",
    "pool_logical_to_physical",
    "quest_attention_reference",
    "select_pages",
]


def _position_valid(
    kv_lens: Optional[torch.Tensor], total: int, batch: int, device: torch.device
) -> Optional[torch.Tensor]:
    """``[B, total]`` mask of real key positions, or ``None`` when every position is real."""
    if kv_lens is None:
        return None
    pos = torch.arange(total, device=device).unsqueeze(0).expand(batch, total)
    return pos < kv_lens.to(device).view(batch, 1)


def page_minmax(
    k: torch.Tensor,
    page_size: int,
    kv_lens: Optional[torch.Tensor] = None,
    store_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel min/max Key bounds per page.

    Args:
        k: ``[B, H_kv, L, D]`` post-RoPE keys, exactly as they are stored in the cache.
        page_size: tokens per page.
        kv_lens: ``[B]`` real length per sequence. Positions at or past it are excluded.
        store_dtype: cast the bounds to this dtype, modelling the real metadata cache. The
            production cache holds them in the KV dtype, so scores are computed from rounded
            bounds; passing ``torch.bfloat16`` here reproduces that.

    Returns:
        ``(m, M)``, each ``[B, H_kv, P, D]`` with ``P = ceil(L / page_size)``.

    A page with no real keys gets ``m = +inf`` and ``M = -inf``; such pages are masked out of the
    scores by :func:`select_pages`, never selected, and must not be fetched.

    Masking rather than padding is deliberate. Upstream's simulation pads with ``finfo.min`` and
    takes a single ``amax`` of ``k * sign(q)``, which is neutral for a max; with separate ``m`` and
    ``M`` the same padding would make the bound ``+inf`` for either sign of ``q`` and every tail
    page would win the top-K.
    """
    batch, heads, length, dim = k.shape
    pages = (length + page_size - 1) // page_size
    padded = pages * page_size
    kf = k.float()
    if padded != length:
        kf = F.pad(kf, (0, 0, 0, padded - length))

    valid = _position_valid(kv_lens, padded, batch, k.device)
    if valid is None and padded != length:
        valid = _position_valid(
            torch.full((batch,), length, device=k.device, dtype=torch.long), padded, batch, k.device
        )
    if valid is not None:
        vmask = valid.view(batch, 1, padded, 1)
        kmax = torch.where(vmask, kf, torch.full_like(kf, float("-inf")))
        kmin = torch.where(vmask, kf, torch.full_like(kf, float("inf")))
    else:
        kmax = kmin = kf

    shape = (batch, heads, pages, page_size, dim)
    page_max = kmax.view(shape).amax(dim=3)
    page_min = kmin.view(shape).amin(dim=3)
    if store_dtype is not None:
        page_max = page_max.to(store_dtype)
        page_min = page_min.to(store_dtype)
    return page_min, page_max


def page_bound_scores(
    q: torch.Tensor, page_min: torch.Tensor, page_max: torch.Tensor
) -> torch.Tensor:
    """``sum_i max(q_i m_i, q_i M_i)`` for every (query head, page).

    Args:
        q: ``[B, H_q, D]`` post-RoPE query for the decoded token.
        page_min / page_max: ``[B, H_kv, P, D]``.

    Returns:
        ``[B, H_q, P]`` in float32.

    ``H_q`` may exceed ``H_kv`` (GQA); query head ``h`` reads KV head ``h // (H_q // H_kv)``.
    No ``1/sqrt(d)`` is applied: upstream omits it too and it cannot change a ranking.
    """
    batch, q_heads, dim = q.shape
    kv_heads, pages = page_min.shape[1], page_min.shape[2]
    if q_heads % kv_heads:
        raise ValueError(f"H_q ({q_heads}) must be a multiple of H_kv ({kv_heads})")
    rep = q_heads // kv_heads

    qf = q.float().view(batch, kv_heads, rep, 1, dim)
    mn = page_min.float().view(batch, kv_heads, 1, pages, dim)
    mx = page_max.float().view(batch, kv_heads, 1, pages, dim)
    scores = torch.maximum(qf * mn, qf * mx).sum(dim=-1)
    return scores.view(batch, q_heads, pages)


def page_bound_scores_matmul(
    q: torch.Tensor, page_min: torch.Tensor, page_max: torch.Tensor
) -> torch.Tensor:
    """Identical to :func:`page_bound_scores`, as two matmuls instead of a ``[B,H,P,D]`` tensor.

    Because ``M >= m``, ``max(q m, q M)`` is ``q M`` when ``q > 0`` and ``q m`` otherwise, so

        score = relu(q) . M + (q - relu(q)) . m

    exactly. This is the form the Triton kernel uses; the elementwise version above is the
    definition, and ``test_quest_selector.py`` asserts they agree.
    """
    batch, q_heads, dim = q.shape
    kv_heads = page_min.shape[1]
    rep = q_heads // kv_heads

    qf = q.float().view(batch, kv_heads, rep, dim)
    q_pos = torch.relu(qf)
    q_neg = qf - q_pos
    mn = page_min.float()
    mx = page_max.float()
    scores = torch.einsum("bkrd,bkpd->bkrp", q_pos, mx) + torch.einsum("bkrd,bkpd->bkrp", q_neg, mn)
    return scores.reshape(batch, q_heads, -1)


def group_reduce_scores(scores: torch.Tensor, kv_heads: int, mode: GroupReduction) -> torch.Tensor:
    """Reduce ``[B, H_q, P]`` per-query-head scores to ``[B, H_kv, P]``.

    Quest is MHA-only upstream and selects per query head, so every GQA reduction here is a
    third-party choice. ``mean_query`` is not expressible at this point -- it scores the averaged
    query and must be applied before scoring -- and raises.
    """
    batch, q_heads, pages = scores.shape
    rep = q_heads // kv_heads
    grouped = scores.view(batch, kv_heads, rep, pages)
    if mode == "max":
        return grouped.amax(dim=2)
    if mode == "sum":
        return grouped.sum(dim=2)
    if mode == "per_q_head":
        return scores
    if mode == "mean_query":
        raise ValueError(
            "mean_query averages the QUERY before scoring; call page_bound_scores with the "
            "group-averaged q instead of reducing scores"
        )
    raise ValueError(f"unknown group reduction: {mode}")


def pool_logical_to_physical(
    scores: torch.Tensor, logical_per_physical: int, valid_logical: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Reduce logical-page scores to physical-block scores by MAX.

    ``max`` is the correct reduction because each logical score is already an upper bound on
    ``q . k`` within its page, so the max over sub-pages is the tightest available bound for the
    physical block. This is LServe's hierarchical paging (arXiv 2502.14866 §3.5.2) and it is what
    lets Quest keep 16-token estimation quality while fetching at the kernel's block size.

    ``valid_logical`` (``[B]``, the number of logical pages holding at least one real key) is
    required whenever the tail block is partially filled. A fully empty page has ``m = +inf`` and
    ``M = -inf``, so its bound is ``0 * -inf = NaN`` in any channel where ``q`` is exactly zero --
    and a NaN survives ``amax`` and then makes ``topk`` pick arbitrary blocks. Masking here is the
    only place that can be fixed cheaply, so it is not left to the caller.
    """
    if valid_logical is not None:
        ids = torch.arange(scores.shape[-1], device=scores.device).view(1, 1, -1)
        keep = ids < valid_logical.to(scores.device).view(-1, 1, 1)
        scores = torch.where(
            keep,
            torch.nan_to_num(scores, nan=float("-inf")),
            torch.full_like(scores, float("-inf")),
        )
    if logical_per_physical == 1:
        return scores
    batch, heads, pages = scores.shape
    pad = (-pages) % logical_per_physical
    if pad:
        scores = F.pad(scores, (0, pad), value=float("-inf"))
    return scores.view(batch, heads, -1, logical_per_physical).amax(dim=-1)


def select_pages(
    scores: torch.Tensor,
    page_budget: int,
    valid_pages: torch.Tensor,
    convention: SelectionConvention = "kernel",
) -> torch.Tensor:
    """Top-K page selection.

    Args:
        scores: ``[B, H, P]``.
        page_budget: pages to attend, INCLUDING the current page under the ``kernel`` convention.
        valid_pages: ``[B]`` number of pages holding at least one real key.
        convention: which of upstream's two selection rules to follow. They differ, and both are
            in the same repository:
              ``kernel`` force-includes the current (last) page and takes ``page_budget - 1`` from
                  history -- ``quest/models/llama.py:536``, ``quest/utils/__init__.py:193-228``;
              ``eval`` forces nothing and floors the count at 3 pages --
                  ``evaluation/quest_attention.py:55-57``.

    Returns:
        ``[B, H, P]`` bool mask of selected pages. Invalid pages are never selected. When fewer
        valid pages exist than the budget, all of them are selected and the result is dense.
    """
    batch, heads, pages = scores.shape
    device = scores.device
    page_ids = torch.arange(pages, device=device).view(1, 1, pages)
    valid = page_ids < valid_pages.to(device).view(batch, 1, 1)

    masked = scores.masked_fill(~valid, float("-inf"))
    selected = torch.zeros(batch, heads, pages, dtype=torch.bool, device=device)

    if convention == "kernel":
        last = (valid_pages.to(device) - 1).clamp(min=0).view(batch, 1, 1).expand(batch, heads, 1)
        selected.scatter_(2, last, True)
        # the forced page must not also consume a top-k slot
        masked = masked.scatter(2, last, float("-inf"))
        k = max(0, page_budget - 1)
    elif convention == "eval":
        k = max(3, page_budget)
    else:
        raise ValueError(f"unknown selection convention: {convention}")

    k = min(k, pages)
    if k > 0:
        top = masked.topk(k, dim=2).indices
        # topk over an all -inf row still returns indices; drop those
        keep = masked.gather(2, top) > float("-inf")
        # OR into the forced set, never scatter over it. `top` can contain the forced page (its
        # score was set to -inf so it would not win a slot, but topk still returns the index once
        # k reaches the row width), and a plain scatter_ would write keep=False straight over the
        # forced True -- silently dropping the current page, which is the one page Quest's kernel
        # convention guarantees.
        extra = torch.zeros_like(selected)
        extra.scatter_(2, top, keep)
        selected = selected | extra
    return selected & valid


def quest_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    token_budget: int,
    page_size: int,
    kv_lens: Optional[torch.Tensor] = None,
    group_reduction: GroupReduction = "max",
    convention: SelectionConvention = "kernel",
    store_dtype: Optional[torch.dtype] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One sparse decode step: select pages, then attend to those pages only.

    Args:
        q: ``[B, H_q, D]`` -- a single decoded token. Quest leaves prefill dense.
        k, v: ``[B, H_kv, L, D]``.

    Returns:
        ``(out, selected)`` with ``out`` ``[B, H_q, D]`` and ``selected`` ``[B, H_kv or H_q, P]``.

    Softmax is normalised over the selected pages ONLY, which is what upstream does (it writes
    ``finfo.min`` into unselected logits before the softmax) and is a structural difference from
    methods that renormalise against the full key set.
    """
    batch, q_heads, dim = q.shape
    kv_heads, length = k.shape[1], k.shape[2]
    rep = q_heads // kv_heads
    if kv_lens is None:
        kv_lens = torch.full((batch,), length, device=k.device, dtype=torch.long)

    if group_reduction == "mean_query":
        q_score = q.view(batch, kv_heads, rep, dim).mean(dim=2)
    else:
        q_score = q

    page_min, page_max = page_minmax(k, page_size, kv_lens, store_dtype=store_dtype)
    scores = page_bound_scores(q_score, page_min, page_max)
    if group_reduction not in ("per_q_head", "mean_query"):
        scores = group_reduce_scores(scores, kv_heads, group_reduction)

    pages = page_min.shape[2]
    valid_pages = ((kv_lens + page_size - 1) // page_size).clamp(max=pages)
    page_budget = max(1, token_budget // page_size)
    selected = select_pages(scores, page_budget, valid_pages, convention)

    # expand the page mask to a token mask
    token_mask = selected.repeat_interleave(page_size, dim=2)[:, :, :length]
    if token_mask.shape[1] != q_heads:
        token_mask = token_mask.repeat_interleave(rep, dim=1)

    pos_valid = _position_valid(kv_lens, length, batch, k.device).view(batch, 1, length)
    token_mask = token_mask & pos_valid

    kq = k.repeat_interleave(rep, dim=1) if rep > 1 else k
    vq = v.repeat_interleave(rep, dim=1) if rep > 1 else v
    logits = torch.einsum("bhd,bhld->bhl", q.float(), kq.float()) / math.sqrt(dim)
    logits = logits.masked_fill(~token_mask, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    out = torch.einsum("bhl,bhld->bhd", probs, vq.float()).to(q.dtype)
    return out, selected
