# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SparQ Attention parameter types.

SparQ Attention (Ribar et al., ICML 2024, arXiv 2312.04985v6) approximates decode-time attention in
three steps per KV head (paper Algorithm 1, Sec. 4 "Grouped query attention"):

1. ``i1`` = the ``r`` largest components of ``|q|`` (summed over the query heads of a GQA group); the
   approximate scores ``s_hat = softmax(q[i1] . K[:, i1]^T / tau)`` with ``tau = sqrt(d_h *
   ||q[i1]||_1 / ||q||_1)`` read only ``r`` of the ``d_h`` key components.
2. ``i2`` = the top ``k`` positions of ``s_hat`` (summed over the group), the last ``l`` positions always
   included; exact attention over those ``k`` keys and values only.
3. Optionally (``reallocation``) mix in the mean value vector: ``y = alpha * y_topk + (1 - alpha) *
   v_bar`` with ``alpha = sum(s_hat[i2])``. The paper omits this step for GQA models.

Prefill is dense (the method applies to generation only); prefill writes the state SparQ needs --
the key cache stored a second time with the sequence axis contiguous, and per-page value sums when
reallocation is on.

Three references disagree on details; each choice below names the one it follows:

* paper (text, Algorithm 1, Appendix B code) -- the default everywhere;
* graphcore-research/llm-inference-research @ tag 2024-05-sparq (``ann_attention.py``), the code
  behind the paper's accuracy tables;
* graphcore-research/sparq-gpt-fast (``sparq.py``), the end-to-end speed implementation, which
  supplies the compression-ratio rule for ``r`` and ``k``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

from ..params import SparseMetadataParams, SparseParams

# How the per-query-head approximate scores of a GQA group become one ranking per KV head.
#   "sum_prob"  -- sum of the heads' softmax probabilities s_hat (paper Sec. 4 "summing the
#                  approximate attention scores within each group"; Appendix B code
#                  ``topk(s_hat.sum(dim=2))``). Ranked in log space (logsumexp over heads of
#                  log s_hat), which is monotone in the sum and cannot underflow.
#   "sum_logit" -- sum of the heads' approximate LOGITS (llm-inference-research ann_attention.py:
#                  ``score.masked_fill(is_local, max).sum(dim=2)``).
GqaSelection = Literal["sum_prob", "sum_logit"]
# "twice": the key cache is stored a second time, sequence-contiguous, so step 1 reads only r of
#          the d_h components of every key (paper Sec. 5 and App. E "Storing K twice";
#          sparq-gpt-fast ``K_mode="store_twice"``, its default). Costs one extra K per token.
# "once":  step 1 gathers the r components from the regular (d_h-contiguous) key cache; no extra
#          memory, but every key row is touched (paper Table 2 "SparQ (Triton, 1 x K)").
KLayout = Literal["twice", "once"]
# "auto": step 3 on for MHA models, off for GQA models -- the paper: "we found that GQA models
#         obtained better performance without it, so we omitted this step for Llama 3 and Mistral".
Reallocation = Literal["auto", "on", "off"]


@dataclass(frozen=True)
class SparQMetadataParams(SparseMetadataParams):
    """SparQ metadata geometry, needed before any weights exist."""

    k_layout: KLayout = "twice"
    reallocation: Reallocation = "auto"


@dataclass(frozen=True)
class SparQParams(SparseParams):
    """SparQ backend parameters.

    ``r`` and ``k`` default to the compression-ratio rule of sparq-gpt-fast
    (``get_r_k_for_compression_ratio``): ``r = round(d_h / ratio)`` and ``k = round(S / (2 ratio))``,
    which makes the attention transfers of a step ``S r + 2 k d_h ~= 2 S d_h / ratio`` -- the
    paper's compression ratio. gpt-fast evaluates ``k`` at its fixed cache length; a serving engine
    has a different ``S`` per request and step, so ``k`` is re-evaluated from each request's current
    length (the paper's own sequence-length experiments keep the ratio fixed the same way, Sec. 5.3).
    ``min_top_k`` (default 128, the paper's recipe ``k = 128``, Sec. 5.4) is the floor: sequences up
    to it are served exactly. A fixed ``top_k`` / ``rank`` overrides the rule.
    """

    algorithm: Literal["sparq"] = field(init=False, default="sparq")

    compression_ratio: int = 8
    rank: Optional[int] = None
    top_k: Optional[int] = None
    min_top_k: int = 128
    # Local window l = floor(local_fraction * k): the last l positions (the current token included)
    # are always selected (Algorithm 1 ``m``; paper Table A1 ``l = k/4``). 0 disables it, as in
    # sparq-gpt-fast and the Appendix B code.
    local_fraction: float = 0.25
    reallocation: Reallocation = "auto"
    gqa_selection: GqaSelection = "sum_prob"
    k_layout: KLayout = "twice"
    # Layers left dense. The paper applies SparQ to every layer; kept for ablations.
    dense_attention_layers: int = 0
    dense_layer_ids: tuple[int, ...] = ()

    @property
    def indices_block_size(self) -> int:
        """SparQ selects individual tokens."""
        return 1

    def rank_for(self, head_dim: int) -> int:
        """Number of query components ``r`` used by step 1 (at least 1, at most ``head_dim``)."""
        r = self.rank if self.rank is not None else round(head_dim / self.compression_ratio)
        return max(1, min(int(r), head_dim))

    def top_k_for(self, seq_len: int) -> int:
        """``k`` for a sequence of ``seq_len`` tokens, BEFORE clipping to ``seq_len``."""
        if self.top_k is not None:
            return int(self.top_k)
        # round half up; sparq-gpt-fast uses Python round() (half to even), which differs only when
        # seq_len is an odd multiple of ratio.
        k = (seq_len + self.compression_ratio) // (2 * self.compression_ratio)
        return max(int(self.min_top_k), int(k))

    @property
    def local_ratio(self) -> tuple[int, int]:
        """``local_fraction`` as an exact ``(numerator, denominator)``; the kernels compute
        ``l = k * num // den`` on the device, so host and device agree bit for bit."""
        from fractions import Fraction

        f = Fraction(self.local_fraction).limit_denominator(1 << 12)
        return f.numerator, f.denominator

    def local_for(self, k: int) -> int:
        num, den = self.local_ratio
        return k * num // den

    def max_top_k(self, max_seq_len: int) -> int:
        """Largest ``k`` any request up to ``max_seq_len`` can select (static buffer width)."""
        return max(1, min(max_seq_len, self.top_k_for(max_seq_len)))

    def uses_reallocation(self, num_heads: int, num_kv_heads: int) -> bool:
        if self.reallocation == "auto":
            return num_heads == num_kv_heads
        return self.reallocation == "on"

    def with_dense_layers(self, attention_layer_ids: "tuple[int, ...]") -> "SparQParams":
        import dataclasses

        n = max(0, self.dense_attention_layers)
        return dataclasses.replace(self, dense_layer_ids=tuple(attention_layer_ids[:n]))

    def __post_init__(self) -> None:
        if self.compression_ratio < 1:
            raise ValueError(f"compression_ratio must be >= 1, got {self.compression_ratio}")
        if self.rank is not None and self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        if self.min_top_k < 1:
            raise ValueError(f"min_top_k must be >= 1, got {self.min_top_k}")
        if not 0.0 <= self.local_fraction < 1.0:
            raise ValueError(f"local_fraction must be in [0, 1), got {self.local_fraction}")
        if self.gqa_selection not in ("sum_prob", "sum_logit"):
            raise ValueError(f"unknown gqa_selection {self.gqa_selection!r}")
        if self.k_layout not in ("twice", "once"):
            raise ValueError(f"unknown k_layout {self.k_layout!r}")
        if self.reallocation not in ("auto", "on", "off"):
            raise ValueError(f"unknown reallocation {self.reallocation!r}")


__all__ = ["GqaSelection", "KLayout", "Reallocation", "SparQMetadataParams", "SparQParams"]
