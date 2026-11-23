# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The selector-quality diagnostics must be off by default and correct when on.

These two numbers are the accuracy result for Quest, so they need to be right for reasons that do
not depend on the model: a selection covering everything must retain all the mass and all the
oracle pages, and an empty selection must retain none.
"""

from __future__ import annotations

import json

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.quest import diagnostics


def _case(num_heads=4, kv_heads=2, head_dim=32, kv_len=128, page=16, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(num_heads, head_dim)
    keys = torch.randn(1, kv_heads, kv_len, head_dim)
    n_pages = kv_len // page
    return q, keys, n_pages


def test_disabled_by_default_and_records_nothing(monkeypatch):
    """No env var -> the production path must not compute exact attention behind your back."""
    monkeypatch.delenv("QUEST_RECALL_DUMP", raising=False)
    assert not diagnostics.enabled()
    q, keys, n_pages = _case()
    diagnostics.record_selection(
        layer_idx=0,
        q=q,
        keys=keys,
        selected=torch.ones(1, 2, n_pages, dtype=torch.bool),
        page_size=16,
        kv_len=128,
    )
    assert diagnostics.flush() == 0


def test_full_selection_retains_everything(tmp_path, monkeypatch):
    monkeypatch.setenv("QUEST_RECALL_DUMP", str(tmp_path / "d.jsonl"))
    monkeypatch.setattr(diagnostics, "_RECORDS", [], raising=False)
    monkeypatch.setattr(diagnostics, "_PATH", None, raising=False)

    q, keys, n_pages = _case()
    diagnostics.record_selection(
        layer_idx=3,
        q=q,
        keys=keys,
        selected=torch.ones(1, 2, n_pages, dtype=torch.bool),
        page_size=16,
        kv_len=128,
    )
    n = diagnostics.flush()
    assert n == 1
    row = json.loads((tmp_path / "d.jsonl").read_text().strip())
    assert row["layer"] == 3
    assert row["mass_retained"] == pytest.approx(1.0, abs=1e-5)
    assert row["top_recall"] == pytest.approx(1.0, abs=1e-5)


def test_empty_selection_retains_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("QUEST_RECALL_DUMP", str(tmp_path / "e.jsonl"))
    monkeypatch.setattr(diagnostics, "_RECORDS", [], raising=False)
    monkeypatch.setattr(diagnostics, "_PATH", None, raising=False)

    q, keys, n_pages = _case(seed=1)
    diagnostics.record_selection(
        layer_idx=0,
        q=q,
        keys=keys,
        selected=torch.zeros(1, 2, n_pages, dtype=torch.bool),
        page_size=16,
        kv_len=128,
    )
    diagnostics.flush()
    row = json.loads((tmp_path / "e.jsonl").read_text().strip())
    assert row["mass_retained"] == pytest.approx(0.0, abs=1e-6)
    assert row["top_recall"] == pytest.approx(0.0, abs=1e-6)


def test_partial_selection_is_between_and_beats_a_random_page(tmp_path, monkeypatch):
    """Selecting the single highest-logit page must retain more mass than an arbitrary one.

    Cheap sanity that mass is computed against the RIGHT keys: if the page axis were transposed or
    the GQA expansion were wrong, the best page would not beat a random one reliably.
    """
    monkeypatch.setenv("QUEST_RECALL_DUMP", str(tmp_path / "p.jsonl"))
    monkeypatch.setattr(diagnostics, "_RECORDS", [], raising=False)
    monkeypatch.setattr(diagnostics, "_PATH", None, raising=False)

    q, keys, n_pages = _case(seed=2)
    kq = keys[0].repeat_interleave(2, dim=0)
    logits = torch.einsum("hd,hld->hl", q, kq)
    best = int(logits.view(4, n_pages, 16).amax(-1).mean(0).argmax())

    for pick in (best, (best + n_pages // 2) % n_pages):
        sel = torch.zeros(1, 2, n_pages, dtype=torch.bool)
        sel[:, :, pick] = True
        diagnostics.record_selection(
            layer_idx=0, q=q, keys=keys, selected=sel, page_size=16, kv_len=128
        )
    diagnostics.flush()
    rows = [json.loads(line) for line in (tmp_path / "p.jsonl").read_text().splitlines()]
    assert rows[0]["mass_retained"] > rows[1]["mass_retained"]
    assert 0.0 < rows[0]["mass_retained"] < 1.0
