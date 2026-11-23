# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Quest parameter geometry, including the hybrid-model dense-layer trap."""

from __future__ import annotations

import pytest

from tensorrt_llm._torch.attention.backends.sparse.quest.params import QuestParams


def test_budget_and_granularity_arithmetic():
    p = QuestParams(token_budget=2048, logical_page_size=16, physical_block_size=128)
    assert p.page_budget == 128  # 2048 tokens / 16-token pages
    assert p.logical_per_physical == 8
    # the eager path emits LOGICAL ids and expands by this factor to reach tokens
    assert p.indices_block_size == 16
    assert p.algorithm == "quest"


def test_paper_faithful_p16_needs_no_hierarchy():
    p = QuestParams(token_budget=1024, logical_page_size=16, physical_block_size=16)
    assert p.logical_per_physical == 1
    assert p.page_budget == 64


@pytest.mark.parametrize("logical,physical", [(16, 24), (32, 16), (0, 128)])
def test_rejects_incompatible_page_geometry(logical, physical):
    with pytest.raises(ValueError):
        QuestParams(logical_page_size=logical, physical_block_size=physical)


def test_rejects_budget_smaller_than_one_page():
    """A budget under one page can select nothing; fail loudly instead of attending to zero keys."""
    with pytest.raises(ValueError):
        QuestParams(token_budget=8, logical_page_size=16)


def test_dense_layers_resolve_over_attention_layers_not_decoder_layers():
    """The paper's "first two layers" is ill-defined on a hybrid model.

    Nemotron-3.5-Lightning carries KV on 6 of 52 layers, at global indices 5/12/19/26/33/42.
    "layer_idx < 2" would leave NOTHING dense there, silently dropping the paper's control; the
    first two ATTENTION layers are 5 and 12.
    """
    nemotron_attention_layers = (5, 12, 19, 26, 33, 42)
    p = QuestParams(dense_attention_layers=2).with_dense_layers(nemotron_attention_layers)
    assert p.dense_layer_ids == (5, 12)
    assert p.algorithm == "quest"  # frozen-dataclass replace must preserve init=False fields
    assert not any(i < 2 for i in p.dense_layer_ids)

    qwen36_attention_layers = tuple(range(3, 40, 4))
    q = QuestParams(dense_attention_layers=2).with_dense_layers(qwen36_attention_layers)
    assert q.dense_layer_ids == (3, 7)


def test_dense_layers_can_be_disabled():
    p = QuestParams(dense_attention_layers=0).with_dense_layers((5, 12, 19))
    assert p.dense_layer_ids == ()
