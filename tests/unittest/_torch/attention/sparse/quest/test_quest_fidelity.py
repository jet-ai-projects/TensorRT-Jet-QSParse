# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fidelity of our Quest selector against the ORIGINAL implementation.

These tests run upstream's own code -- ``evaluation/quest_attention.py`` from
https://github.com/mit-han-lab/Quest @ 01c1623b -- and require our selector to make the same
choices on the same inputs. That is the point: a re-implementation that merely looks like the
paper is not evidence, and upstream contains details (a 3-page floor, no 1/sqrt(d) on the score,
padding with ``finfo.min``) that only reading the code reveals.

The upstream checkout is not part of this repository, so these tests skip when it is absent. Point
``QUEST_UPSTREAM_DIR`` at it to run them.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.quest.selector import (
    page_bound_scores,
    page_bound_scores_matmul,
    page_minmax,
    select_pages,
)

_DEFAULT_UPSTREAM = None  # set QUEST_UPSTREAM_DIR to a checkout of the Quest repository


def _upstream_dir() -> Path | None:
    env = os.environ.get("QUEST_UPSTREAM_DIR")
    path = Path(env) if env else _DEFAULT_UPSTREAM
    return path if path is not None and (path / "evaluation" / "quest_attention.py").is_file() else None


def _load_upstream_module():
    """Import upstream ``quest_attention`` with its transformers imports stubbed.

    The module only needs those symbols at import time; the functions under test
    (``local_heavy_hitter_mask``) are pure torch. Stubbing unconditionally keeps the test
    independent of the installed transformers version -- upstream pins 4.45.2 and this tree has 5.x.
    """
    src = _upstream_dir()
    if src is None:
        pytest.skip("upstream Quest checkout not found; set QUEST_UPSTREAM_DIR")

    saved = {}

    def _stub(name: str, **attrs):
        saved[name] = sys.modules.get(name)
        mod = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        sys.modules[name] = mod

    class _Attn:  # placeholder base classes; never instantiated here
        pass

    _stub(
        "transformers.models.llama.modeling_llama",
        LlamaAttention=_Attn,
        apply_rotary_pos_emb=lambda *a, **k: a[:2],
        repeat_kv=lambda x, n: x.repeat_interleave(n, dim=1),
    )
    _stub("transformers.cache_utils", DynamicCache=_Attn)
    _stub("transformers.models.mistral.modeling_mistral", MistralAttention=_Attn)

    try:
        spec = importlib.util.spec_from_file_location(
            "quest_upstream_eval", src / "evaluation" / "quest_attention.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


def _upstream_scores(q: torch.Tensor, k: torch.Tensor, chunk: int) -> torch.Tensor:
    """Upstream's per-token criticality, transcribed from ``quest_attention.py:148-184``.

    ``sign = +1 where q > 0 else -1``; ``max_key = k * sign``; per-chunk ``amax``; dotted with
    ``|q|``. Kept as a transcription (not a call) because upstream fuses it into ``forward``
    alongside HF plumbing we cannot construct here -- but the SELECTION function it feeds,
    ``local_heavy_hitter_mask``, is called for real below.
    """
    query = q.unsqueeze(2)  # [B, H, 1, D]
    sign = (query > 0).to(query.dtype) * 2 - 1
    max_key = k * sign
    positive_query = query * sign

    seq_len = max_key.shape[-2]
    pad = chunk - ((seq_len - 1) % chunk + 1)
    if pad:
        max_key = torch.cat(
            [
                max_key,
                torch.ones(
                    (max_key.shape[0], max_key.shape[1], pad, max_key.shape[3]),
                    device=max_key.device,
                    dtype=max_key.dtype,
                )
                * torch.finfo(max_key.dtype).min,
            ],
            dim=-2,
        )
    chunk_max_key = max_key.reshape(
        max_key.shape[0], max_key.shape[1], max_key.shape[2] // chunk, chunk, max_key.shape[3]
    ).amax(dim=-2)
    chunk_max_key = chunk_max_key.unsqueeze(-2).repeat(1, 1, 1, chunk, 1)
    chunk_max_key = chunk_max_key.reshape(
        chunk_max_key.shape[0], chunk_max_key.shape[1], -1, chunk_max_key.shape[-1]
    )[:, :, :seq_len, :]
    return torch.matmul(positive_query.float(), chunk_max_key.transpose(2, 3).float())


@pytest.mark.parametrize("q_heads,kv_heads", [(8, 8), (8, 2)])
@pytest.mark.parametrize("seq_len", [128, 200])
@pytest.mark.parametrize("chunk", [16])
def test_scores_match_upstream_sign_trick(q_heads, kv_heads, seq_len, chunk):
    """Our ``sum_i max(q_i m_i, q_i M_i)`` equals upstream's sign-trick score.

    They are the same quantity: for ``q_i > 0`` the sign trick gives ``q_i * max_j k_ji`` and for
    ``q_i <= 0`` it gives ``q_i * min_j k_ji``. If this drifts, the selector is no longer Quest.
    """
    torch.manual_seed(0)
    batch, dim = 2, 64
    rep = q_heads // kv_heads
    q = torch.randn(batch, q_heads, dim, dtype=torch.float32)
    k_kv = torch.randn(batch, kv_heads, seq_len, dim, dtype=torch.float32)
    k_expanded = k_kv.repeat_interleave(rep, dim=1)

    ours = page_bound_scores(q, *page_minmax(k_kv, chunk))
    theirs = _upstream_scores(q, k_expanded, chunk).squeeze(2)

    n_pages = (seq_len + chunk - 1) // chunk
    theirs_per_page = theirs[:, :, ::chunk][:, :, :n_pages]
    torch.testing.assert_close(ours, theirs_per_page, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("seq_len", [128, 200, 1024])
@pytest.mark.parametrize("budget", [64, 256])
def test_selection_matches_upstream_topk(seq_len, budget):
    """Our ``eval``-convention selection equals upstream's ``local_heavy_hitter_mask``.

    This calls upstream's real function, including its ``max(3, ...)`` floor.
    """
    upstream = _load_upstream_module()
    torch.manual_seed(1)
    batch, q_heads, dim, chunk = 1, 4, 64, 16
    q = torch.randn(batch, q_heads, dim)
    k = torch.randn(batch, q_heads, seq_len, dim)

    scores_per_token = _upstream_scores(q, k, chunk)  # [B, H, 1, L]
    their_mask = upstream.local_heavy_hitter_mask(scores_per_token, budget, chunk)
    n_pages = (seq_len + chunk - 1) // chunk
    their_pages = their_mask.squeeze(2)[:, :, ::chunk][:, :, :n_pages]

    page_min, page_max = page_minmax(k, chunk)
    our_scores = page_bound_scores(q, page_min, page_max)
    valid = torch.full((batch,), n_pages, dtype=torch.long)
    our_pages = select_pages(our_scores, budget // chunk, valid, convention="eval")

    assert torch.equal(our_pages, their_pages), (
        f"selection diverged: ours {our_pages.sum().item()} pages, "
        f"upstream {their_pages.sum().item()}"
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("page_size", [16, 128])
def test_score_is_a_true_upper_bound(dtype, page_size):
    """The whole method rests on ``score(page) >= max_k in page (q . k)``. Check it holds.

    Checked in float32 bounds; with bf16 bounds the rounding can cut the max down by an ulp, so
    that case is allowed a tolerance proportional to the magnitude rather than being exact.
    """
    torch.manual_seed(2)
    batch, heads, seq_len, dim = 2, 4, 512, 128
    q = torch.randn(batch, heads, dim, dtype=torch.float32)
    k = torch.randn(batch, heads, seq_len, dim, dtype=dtype)

    page_min, page_max = page_minmax(k, page_size)
    bound = page_bound_scores(q, page_min, page_max)

    logits = torch.einsum("bhd,bhld->bhl", q, k.float())
    n_pages = (seq_len + page_size - 1) // page_size
    true_max = logits.view(batch, heads, n_pages, page_size).amax(dim=-1)

    slack = 1e-3 if dtype is torch.float32 else 5e-2 * bound.abs().clamp(min=1.0)
    assert torch.all(bound + slack >= true_max), (
        f"bound violated by {(true_max - bound).max().item():.4f}"
    )


def test_matmul_form_equals_elementwise_definition():
    """``relu(q).M + (q-relu(q)).m`` is the kernel form; it must equal the definition exactly."""
    torch.manual_seed(3)
    q = torch.randn(2, 8, 128)
    k = torch.randn(2, 2, 640, 128)
    page_min, page_max = page_minmax(k, 16)
    torch.testing.assert_close(
        page_bound_scores(q, page_min, page_max),
        page_bound_scores_matmul(q, page_min, page_max),
        rtol=1e-5,
        atol=1e-4,
    )


@pytest.mark.parametrize("budget_pages,pages", [(16, 8), (8, 8), (3, 40), (40, 40)])
def test_kernel_convention_always_keeps_the_current_page(budget_pages, pages):
    """The forced current page must survive top-k, including when k reaches the row width.

    Regression: ``select_pages`` used ``scatter_`` for the top-k result after forcing the current
    page. Once ``k`` is large enough that top-k returns the forced index too, that scatter wrote
    ``keep=False`` over the forced ``True`` and the current page was dropped -- the one page
    upstream's kernel path guarantees (``quest/utils/__init__.py:193-228``). Caught by the
    cross-check against the Triton selector, not by any single-implementation test.
    """
    from tensorrt_llm._torch.attention.backends.sparse.quest.selector import select_pages

    torch.manual_seed(23)
    batch, heads = 2, 3
    scores = torch.randn(batch, heads, pages)
    valid = torch.full((batch,), pages, dtype=torch.long)
    sel = select_pages(scores, budget_pages, valid, convention="kernel")
    assert sel[:, :, pages - 1].all(), "current page dropped by the top-k scatter"
    assert int(sel[0, 0].sum()) == min(budget_pages, pages)
