# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loki parameter types.

Loki (Singhania, Singh, He, Feizi and Bhatele, "Loki: Low-rank Keys for Efficient Sparse
Attention", NeurIPS 2024, arXiv 2406.02542v2) ranks the cached tokens of every decode step with
attention scores computed in a low-dimensional PCA space of the keys, then attends exactly to the
top-``k`` tokens (paper Algorithm 1):

1. offline, per (layer, KV head): ``P`` = the principal axes of the keys of a calibration set,
   sorted by explained variance (a ``D x D`` orthogonal matrix);
2. per token: ``q_hat = q P``, ``k_hat = k P``; the KV cache stores ``k_hat`` (Lemma 4.1: any
   orthogonal ``P`` leaves ``q k^T`` unchanged, so exact attention can run in the rotated space);
3. per decode step: ``a_approx = q_hat[:d] . K_hat[:, :d]^T`` over every cached token, ``indices =
   topk(a_approx, k)``, ``y = softmax(q_hat . K_hat[indices]^T / sqrt(D)) . V[indices]``.

Details the paper leaves open follow the authors' code (hpcgroup/loki @005913b,
``methods/pca_topk/modify_llama.py`` and ``utils.py``):

* ``P`` is applied to the query and key AFTER RoPE, whichever keys it was fitted on ("pre-rotary"
  or "post-rotary" PCA -- the paper evaluates both and keeps the better one per model);
* it is a pure rotation: the PCA mean is stored but never subtracted;
* GQA: each KV head's ``P`` and keys are repeated to its query heads (``repeat_kv``) and every
  QUERY head selects its own top-``k`` -- no pooling over the group;
* ``k = int(k_f * S)`` with ``S`` the number of keys (the current one included), capped at ``S``;
  no local window and no mean-value reallocation (``alpha`` is computed there but unused).

Prefill is dense: Algorithm 1 is the generation step, and the prompt's keys enter the cache in the
PCA basis (the authors' kernel benchmark starts from a cache of rotated prompt keys).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from ..params import SparseMetadataParams, SparseParams

# GQA rule of the selection (fair-comparison round, 2026-09-27):
#   "per_head" -- the paper / authors' code: every QUERY head selects its own top-k, so the group's
#                 exact attention reads the UNION of g per-head sets (47-57% of the positions on live
#                 caches at k_f = 0.25);
#   "sum_prob" -- a LABELLED DEVIATION from the paper: one top-k per KV head, ranked by the SUM over the
#                 group's query heads of their softmax-normalised approximate scores (the GQA rule SparQ
#                 Attention adopted, Ribar et al. 2023 Sec. 4: per-head normalisation makes heads with
#                 different logit scales commensurable), so the group reads exactly k rows;
#   "max_prob" -- the same with the MAX over the group instead of the sum (a position any one head
#                 wants is kept; the rule Jet-QSparse's block selection uses). Also a deviation.
GqaSelection = Literal["per_head", "sum_prob", "max_prob"]


@dataclass(frozen=True)
class LokiMetadataParams(SparseMetadataParams):
    """Loki metadata geometry (nothing beyond the dense layout: Loki adds no side buffers)."""


@dataclass(frozen=True)
class LokiParams(SparseParams):
    """Loki backend parameters.

    ``top_k_fraction`` is the paper's ``k_f`` and ``reduced_dim_fraction`` its ``d_f``; the defaults
    (0.25, 0.25) are the setting of the paper's comparison tables (Table 3, Figure 5). Fixed
    ``top_k`` / ``reduced_dim`` override the fractions (the reference code's ``--top-k`` > 1 and
    ``--top-r``).
    """

    algorithm: Literal["loki"] = field(init=False, default="loki")

    top_k_fraction: float = 0.25
    top_k: Optional[int] = None
    reduced_dim_fraction: float = 0.25
    reduced_dim: Optional[int] = None
    # PCA transforms written by ``loki/calibrate.py`` (per attention layer: [KV, D, D] principal
    # axes as rows, sorted by explained variance). Required to serve; None only while calibrating.
    calibration_file: Optional[str] = None
    # Layers left dense (and unrotated). The paper applies Loki to every layer; kept for ablations.
    dense_attention_layers: int = 0
    dense_layer_ids: tuple[int, ...] = ()
    # The GQA rule (see ``GqaSelection``). The default is the authors' rule; the group rules are
    # labelled deviations for the fair-comparison study and are never the paper's method.
    gqa_selection: GqaSelection = "per_head"

    @property
    def group_selection(self) -> bool:
        """True when one selection per KV head serves the whole group (the deviating rules)."""
        return self.gqa_selection != "per_head"

    @property
    def indices_block_size(self) -> int:
        """Loki selects individual tokens."""
        return 1

    def reduced_dim_for(self, head_dim: int) -> int:
        """Number of principal components ``d`` used for the approximate scores."""
        d = self.reduced_dim if self.reduced_dim is not None else int(self.reduced_dim_fraction * head_dim)
        return max(1, min(int(d), head_dim))

    @property
    def k_ratio(self) -> tuple[int, int]:
        """``top_k_fraction`` as an exact ``(numerator, denominator)``; host and device both compute
        ``k = S * num // den`` (for the paper's dyadic fractions 0.5 / 0.25 / 0.125 this is exactly
        the reference code's ``int(top_k * S)``)."""
        from fractions import Fraction

        f = Fraction(self.top_k_fraction).limit_denominator(1 << 12)
        return f.numerator, f.denominator

    def top_k_for(self, seq_len: int) -> int:
        """Tokens attended per query head for a sequence of ``seq_len`` keys (1 <= k <= seq_len)."""
        if seq_len <= 0:
            return 0
        if self.top_k is not None:
            k = int(self.top_k)
        else:
            num, den = self.k_ratio
            k = seq_len * num // den
        # the reference code would select nothing (and produce NaN) for k = 0; attend to one token
        return max(1, min(k, seq_len))

    def max_top_k(self, max_seq_len: int) -> int:
        """Largest ``k`` any request up to ``max_seq_len`` keys can select (static buffer width)."""
        return max(1, self.top_k_for(max(1, max_seq_len)))

    def with_dense_layers(self, attention_layer_ids: "tuple[int, ...]") -> "LokiParams":
        import dataclasses

        n = max(0, self.dense_attention_layers)
        return dataclasses.replace(self, dense_layer_ids=tuple(attention_layer_ids[:n]))

    def __post_init__(self) -> None:
        if not 0.0 < self.top_k_fraction <= 1.0:
            raise ValueError(f"top_k_fraction must be in (0, 1], got {self.top_k_fraction}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if not 0.0 < self.reduced_dim_fraction <= 1.0:
            raise ValueError(
                f"reduced_dim_fraction must be in (0, 1], got {self.reduced_dim_fraction}"
            )
        if self.reduced_dim is not None and self.reduced_dim < 1:
            raise ValueError(f"reduced_dim must be >= 1, got {self.reduced_dim}")
        if self.dense_attention_layers < 0:
            raise ValueError("dense_attention_layers must be >= 0")
        if self.gqa_selection not in ("per_head", "sum_prob", "max_prob"):
            raise ValueError(
                f"gqa_selection must be one of per_head / sum_prob / max_prob, got {self.gqa_selection!r}"
            )


__all__ = ["GqaSelection", "LokiMetadataParams", "LokiParams"]
