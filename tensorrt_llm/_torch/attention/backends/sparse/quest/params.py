# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quest parameter types.

Quest (Tang et al., ICML 2024, arXiv 2406.10774) keeps the per-channel minimum and maximum Key
vector of every KV page and, at decode time, scores each page against the current query with

    score(page) = sum_i max(q_i * m_i, q_i * M_i)

an upper bound on ``q . k`` for every key in the page. The top-K pages by that bound are the only
ones attended to. Reference: paper Algorithm 1; kernel
``kernels/include/decode/decode_attn.cuh:155-158`` of https://github.com/mit-han-lab/Quest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..params import SparseMetadataParams, SparseParams

GroupReduction = Literal["max", "mean_query", "sum", "per_q_head"]
SelectionConvention = Literal["kernel", "eval"]


@dataclass(frozen=True)
class QuestMetadataParams(SparseMetadataParams):
    """Quest metadata geometry, needed before any weights exist."""

    token_budget: int
    logical_page_size: int
    physical_block_size: int


@dataclass(frozen=True)
class QuestParams(SparseParams):
    """Quest backend parameters.

    ``logical_page_size`` is the granularity at which min/max bounds are kept and scored;
    ``physical_block_size`` is the granularity at which the decode kernel fetches. Quest is a
    16-token-page method and degrades as pages grow -- LServe (arXiv 2502.14866 Fig. 6) and
    MagicPIG (arXiv 2410.16179 Table 3: RULER 82.1 at page 16 vs 80.2 at page 64, against a
    full-cache 88.7) -- so the two are deliberately decoupled. A physical block takes the MAX over
    its logical sub-pages, which is the correct reduction because the score is already an upper
    bound, and is what LServe's hierarchical paging does.
    """

    algorithm: Literal["quest"] = field(init=False, default="quest")

    # Number of TOKENS attended per (sequence, KV head), including the current page. The paper's
    # "Token Budget" (§3.4). Page budget is token_budget // logical_page_size.
    token_budget: int = 2048
    logical_page_size: int = 16
    # 32 = the engine's native KV page size, and the only one with trtllm-gen dense kernels on
    # sm_100 (128 falls back to unfused MHA, which cannot even allocate its workspace). The
    # fused arm therefore scores 16-token pages and fetches 32-token blocks -- 2 logical pages
    # per block, closer to paper P16 than the 128-block harness geometry was.
    physical_block_size: int = 32

    # Quest is MHA-only upstream and selects per query head. Every GQA reduction is a third-party
    # choice that changes accuracy and cost, so it is named explicitly. "max" matches our own
    # selector; "mean_query" is SGLang/PRR; "sum" is sparse-frontier; "per_q_head" is faithful to
    # the original but fetches up to n_rep x budget per KV head and so breaks budget parity.
    group_reduction: GroupReduction = "max"

    # Upstream contains BOTH conventions and they differ; see doc/quest_trtllm_plan_2026-09-21.md.
    #   "kernel": force-include the current page, take budget_pages-1 from history
    #             (quest/models/llama.py:536, quest/utils/__init__.py:193-228)
    #   "eval"  : nothing forced, floor of 3 pages
    #             (evaluation/quest_attention.py:55-57)
    selection_convention: SelectionConvention = "kernel"

    # Layers left dense. The paper uses the first two (§3.4, Fig. 3) and calls the choice
    # "orthogonal to the KV cache selection algorithm". On hybrid models "first two layers" is
    # ill-defined -- Nemotron-3.5-Lightning carries KV on 6 of 52 layers, at global indices
    # 5/12/19/26/33/42, none of which is below 2 -- so the count is over ATTENTION layers and
    # `dense_layer_ids` holds the resolved GLOBAL indices the backend actually compares against.
    dense_attention_layers: int = 2
    dense_layer_ids: tuple[int, ...] = ()

    # Sequences at or below this length run dense: with a short context the budget covers
    # everything and selection is pure overhead.
    min_seq_len_for_sparse: int = 0

    @property
    def indices_block_size(self) -> int:
        """Granularity of the page ids this algorithm emits.

        LOGICAL, not physical: the eager path expands ids by this factor to reach tokens, and it
        can gather at any granularity. The fused path fetches at ``physical_block_size`` and reads
        that field directly.
        """
        return self.logical_page_size

    @property
    def page_budget(self) -> int:
        """Number of LOGICAL pages in the budget, including the current one."""
        return max(1, self.token_budget // self.logical_page_size)

    @property
    def logical_per_physical(self) -> int:
        return self.physical_block_size // self.logical_page_size

    def with_dense_layers(self, attention_layer_ids: "tuple[int, ...]") -> "QuestParams":
        """Return a copy whose ``dense_layer_ids`` are the first N entries of the model's
        ATTENTION layers. ``attention_layer_ids`` must be the global indices of the KV-bearing
        layers, in order."""
        import dataclasses

        n = max(0, self.dense_attention_layers)
        return dataclasses.replace(self, dense_layer_ids=tuple(attention_layer_ids[:n]))

    def __post_init__(self) -> None:
        if self.logical_page_size <= 0 or self.physical_block_size <= 0:
            raise ValueError("Quest page sizes must be positive")
        if self.physical_block_size % self.logical_page_size:
            raise ValueError(
                f"physical_block_size ({self.physical_block_size}) must be a multiple of "
                f"logical_page_size ({self.logical_page_size})"
            )
        if self.token_budget < self.logical_page_size:
            raise ValueError(
                f"token_budget ({self.token_budget}) is smaller than one logical page "
                f"({self.logical_page_size}); nothing could be selected"
            )


def attention_layer_ids_from_config(config) -> tuple[int, ...]:
    """Global indices of the KV-bearing (full-attention) layers, in order, from a HF config.

    The engine calls ``to_sparse_params(pretrained_config=..., layer_idx=...)`` and nothing else,
    so "the first N attention layers" has to be resolved from the config itself. Accepted forms:
    nemotron_h ``hybrid_override_pattern`` ('*' = attention; transformers >= 5.13 derives it
    from ``layers_block_type``, and a re-saved checkpoint may carry only the latter); qwen3
    hybrids ``layer_types`` / ``full_attention_interval``; anything else is dense and every layer
    carries KV. On Nemotron-3-Nano and Lightning this returns (5, 12, 19, 26, 33, 42); on
    Qwen3.6-35B-A3B (3, 7, ..., 39).
    """
    if config is None:
        return ()
    inner = getattr(config, "text_config", None)
    if inner is not None and getattr(config, "num_hidden_layers", None) is None:
        config = inner
    pattern = getattr(config, "hybrid_override_pattern", None)
    if pattern:
        return tuple(i for i, t in enumerate(pattern) if t == "*")
    n = getattr(config, "num_hidden_layers", None)
    for attr in ("layer_types", "layers_block_type"):
        types = getattr(config, attr, None)
        if types:
            ids = tuple(i for i, t in enumerate(types) if t in ("attention", "full_attention", "*"))
            if ids:
                return ids
    interval = getattr(config, "full_attention_interval", None)
    if isinstance(interval, int) and interval > 0 and n:
        return tuple(i for i in range(n) if i % interval == interval - 1)
    return tuple(range(n)) if n else ()


__all__ = [
    "QuestMetadataParams",
    "QuestParams",
    "GroupReduction",
    "SelectionConvention",
    "attention_layer_ids_from_config",
]
