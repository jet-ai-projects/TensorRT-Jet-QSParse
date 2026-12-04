# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2024, Parallel Software and Systems Group, University of Maryland.
# SPDX-FileCopyrightText: Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
#
# This file is licensed under the Apache License, Version 2.0, except for the code copied from hpcgroup/loki @ 005913b
# into ``mask_attn_pca_topk``, ``_authors_components`` and ``_authors_attention``, which is under the MIT licence:
#
#   MIT License
#
#   Copyright (c) 2024, Parallel Software and Systems Group, University of Maryland.
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
"""Loki's definition (``loki/reference.py``) and calibration against the authors' code.

``_authors_*`` below is copied verbatim from hpcgroup/loki @005913b (``methods/pca_topk/utils.py``
``mask_attn_pca_topk``; ``methods/pca_topk/modify_llama.py`` lines 78-104 of the attention forward;
``methods/pca_topk/utils.py`` ``get_pca_components`` reshaping), with only the logger stubbed out,
so a failure here means the engine's Loki no longer computes what the paper's code computes.
"""

from __future__ import annotations

import math
import types

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.loki import reference as ref
from tensorrt_llm._torch.attention.backends.sparse.loki.calibrate import (
    LokiKeyMoments,
    fit,
    load_components,
    rotary_type_of,
)
from tensorrt_llm._torch.attention.backends.sparse.loki.params import LokiParams

methods = types.SimpleNamespace(LOGGER=None)


# ---------------------------------------------------------------- verbatim: methods/pca_topk/utils.py
# hpcgroup/loki @ 005913b; MIT licence (notice in the header).
def mask_attn_pca_topk(args, layer_idx, attn_weights, attention_mask, query_states, key_states, pca_comps_full, pca_comps, top_r, top_k, l=-1):
    head_dim = key_states.shape[-1]
    if top_r == -1:
        top_r = head_dim

    if hasattr(args, "recent_ratio"):
        if args.recent_ratio == -1:
            l = 0
        else:
            l = int(args.recent_ratio * key_states.shape[-2])

    key_states_pca = torch.matmul(key_states, pca_comps_full).to(query_states.dtype)
    key_states_sparse = torch.matmul(key_states, pca_comps).to(query_states.dtype)
    query_states_sparse = torch.matmul(query_states, pca_comps).to(query_states.dtype)

    # TODO: Experiment with different scaling factors
    #scaling_factor = head_dim * torch.sqrt((torch.square(key_states_sparse).sum(-1 , keepdim=True) / torch.square(key_states_pca).sum(-1, keepdim = True)))
    #scaling_factor = scaling_factor.transpose(-1, -2)

    # Compute attention with the query_states and key_states_sparse
    attn_weights_s_hat = torch.matmul(query_states_sparse, key_states_sparse.transpose(-1, -2)) / math.sqrt(head_dim)
    if methods.LOGGER is not None:
        methods.LOGGER.update_config({"scaling_factor": "fixed"})
    if attention_mask is not None:  # no matter the length, we just slice it
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights_s_hat = attn_weights_s_hat + causal_mask

    s_hat = torch.nn.functional.softmax(attn_weights_s_hat, dim=-1, dtype=torch.float32).to(query_states.dtype)

    if (top_k >= key_states.shape[-2]):
        top_k = key_states.shape[-2]

    # Get top-k keys based on the s_hat_recent score matrix
    i2 = torch.topk(attn_weights_s_hat, top_k, dim=-1).indices

    # Based on the top-k indices, change the original attn_weights to zero out the non-top-k indices
    mask = torch.full_like(attn_weights, fill_value=float('-inf'))
    mask.scatter_(-1, i2, attn_weights.gather(-1, i2))

    # Caclulate alpha which is the sum of the probabilities of the top-k scores
    # TODO: Not used anymore in the code but we can experiment with this
    alpha = torch.sum(torch.gather(s_hat, -1, i2), -1, True)

    return mask, alpha


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    # transformers v4.40.0, models/llama/modeling_llama.py ``repeat_kv``: Copyright 2022 EleutherAI and the
    # HuggingFace Inc. team. All rights reserved. Licensed under the Apache License, Version 2.0.
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


# hpcgroup/loki @ 005913b; MIT licence (notice in the header).
# hpcgroup/loki @ 005913b; MIT licence (notice in the header).
def _authors_components(pca_components, head_dim, top_r, num_key_value_groups):
    # methods/pca_topk/utils.py get_pca_components, lines 41 and 57-61 (the file layout: rows = axes)
    pca_components = pca_components.reshape(1, -1, head_dim, head_dim).transpose(2, 3)
    top_correct_r = int(top_r)
    pca_components_r_key = pca_components[:, :, :, :top_correct_r]
    pca_components_r_key = repeat_kv(pca_components_r_key, num_key_value_groups)
    pca_components = repeat_kv(pca_components, num_key_value_groups)
    return pca_components, pca_components_r_key


# hpcgroup/loki @ 005913b; MIT licence (notice in the header).
# hpcgroup/loki @ 005913b; MIT licence (notice in the header).
def _authors_attention(query_states, key_states, value_states, pca_components, pca_components_r_key, top_r, top_k_arg, num_key_value_groups, head_dim):
    # methods/pca_topk/modify_llama.py lines 78-104 (after RoPE and the cache update)
    key_states = repeat_kv(key_states, num_key_value_groups)
    value_states = repeat_kv(value_states, num_key_value_groups)
    args = types.SimpleNamespace(top_k=top_k_arg)
    attention_mask = None  # one decode query: nothing to mask

    # Compute attention after projecting the key_states and query_states to PCA space
    key_states_pca  = torch.matmul(key_states, pca_components)
    query_states_pca = torch.matmul(query_states, pca_components)
    attn_weights = (torch.matmul(query_states_pca, key_states_pca.transpose(2, 3))) / math.sqrt(head_dim)

    if args.top_k <= 1:
        topk = int(args.top_k * attn_weights.shape[-1])
    else:
        topk = int(args.top_k)
    attn_weights, alpha = mask_attn_pca_topk(args, 0, attn_weights, attention_mask, query_states, key_states, pca_components, pca_components_r_key, top_r, topk)

    # upcast attention to fp32
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output, topk


def _pca_axes(kv, d, gen):
    """Principal axes (rows) of synthetic keys with a decaying spectrum, as the file stores them."""
    x = torch.randn((kv, 4096, d), generator=gen, dtype=torch.float64)
    x = x * torch.exp(-torch.arange(d, dtype=torch.float64) / (d / 8)) + 0.3
    m = LokiKeyMoments(0, kv, d, "cpu")
    m.add(x.transpose(0, 1), x.transpose(0, 1))
    comps, _, _ = ref.pca_from_moments(m.n, m.sum["postrotary"], m.outer["postrotary"])
    return comps


@pytest.mark.parametrize("geom", [(32, 2, 128), (24, 4, 256), (16, 2, 256), (8, 8, 128)], ids=lambda g: f"h{g[0]}kv{g[1]}d{g[2]}")
@pytest.mark.parametrize("kf_df", [(0.25, 0.25), (0.125, 0.5), (0.5, 0.125)], ids=lambda x: f"k{x[0]}_d{x[1]}")
@pytest.mark.parametrize("s", [7, 64, 1000, 4097])
def test_reference_equals_authors_code(geom, kf_df, s):
    h, kv, d = geom
    k_f, d_f = kf_df
    g = h // kv
    gen = torch.Generator().manual_seed(h * 1000 + s)
    rows = _pca_axes(kv, d, gen)  # [KV, D, D] rows, sorted by variance
    top_r = int(d_f * d)
    q = torch.randn((1, h, 1, d), generator=gen, dtype=torch.float64)
    k = torch.randn((1, kv, s, d), generator=gen, dtype=torch.float64)
    v = torch.randn((1, kv, s, d), generator=gen, dtype=torch.float64)
    comps_full, comps_r = _authors_components(rows, d, top_r, g)
    want_out, topk = _authors_attention(q, k, v, comps_full, comps_r, top_r, k_f, g, d)
    # the same selection, independently, from the authors' approximate scores
    qs = torch.matmul(q, comps_r)
    ks = torch.matmul(repeat_kv(k, g), comps_r)
    want_sel = torch.topk(torch.matmul(qs, ks.transpose(-1, -2)) / math.sqrt(d), min(topk, s), dim=-1).indices[0, :, 0]

    params = LokiParams(top_k_fraction=k_f, reduced_dim_fraction=d_f)
    assert params.reduced_dim_for(d) == top_r
    assert params.top_k_for(s) == max(1, min(topk, s))
    got = ref.loki_reference(
        q[0, :, 0], k[0], v[0], reduced_dim=top_r, top_k=params.top_k_for(s), proj=rows.transpose(-1, -2)
    )
    if topk == 0:
        # int(k_f * S) = 0: the authors' code selects nothing and returns NaN; the engine attends to
        # the single best token instead
        assert torch.isnan(want_out).all() and got.k_eff == 1
        return
    for hh in range(h):
        assert set(got.i2[hh].tolist()) == set(want_sel[hh].tolist()), hh
    # the authors' final softmax runs in float32 (softmax(..., dtype=torch.float32)); the rest is float64
    torch.testing.assert_close(got.out, want_out[0, :, 0], rtol=0, atol=1e-6)


def test_k_rule_matches_reference_code():
    for k_f in (0.5, 0.25, 0.125, 1.0):
        params = LokiParams(top_k_fraction=k_f)
        for s in range(1, 70000, 37):
            assert params.top_k_for(s) == max(1, min(int(k_f * s), s)), (k_f, s)
    assert LokiParams(top_k=100).top_k_for(50) == 50
    assert LokiParams(top_k=100).top_k_for(5000) == 100


def test_pca_matches_sklearn():
    decomposition = pytest.importorskip("sklearn.decomposition")
    gen = torch.Generator().manual_seed(5)
    kv, n, d = 2, 3000, 64
    x = torch.randn((kv, n, d), generator=gen, dtype=torch.float64)
    x = x @ torch.randn((d, d), generator=gen, dtype=torch.float64) + 2.0
    m = LokiKeyMoments(3, kv, d, "cpu")
    for part in x.split(700, dim=1):  # batches, as prefill steps arrive
        m.add(part.transpose(0, 1), part.transpose(0, 1))
    comps, mean, ratio = ref.pca_from_moments(m.n, m.sum["postrotary"], m.outer["postrotary"])
    for c in range(kv):
        pca = decomposition.PCA()
        pca.fit(x[c].numpy())
        sk = torch.from_numpy(pca.components_)
        # the engine sums each prefill batch in float32 (bf16 keys) before accumulating in float64
        torch.testing.assert_close(mean[c], torch.from_numpy(pca.mean_), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(ratio[c], torch.from_numpy(pca.explained_variance_ratio_), rtol=1e-5, atol=1e-6)
        # same axes up to sign
        torch.testing.assert_close((comps[c] * sk).sum(-1).abs(), torch.ones(d, dtype=torch.float64), rtol=0, atol=1e-4)


def test_calibration_file_roundtrip(tmp_path):
    gen = torch.Generator().manual_seed(6)
    stats = tmp_path / "stats"
    stats.mkdir()
    for layer, kv, d in ((3, 4, 256), (7, 4, 256)):
        m = LokiKeyMoments(layer, kv, d, "cpu")
        post = torch.randn((1000, kv, d), generator=gen, dtype=torch.float64)
        pre = torch.randn((1000, kv, d), generator=gen, dtype=torch.float64) * 0.5
        m.add(post, pre)
        m.save(str(stats / f"layer_{layer}.pt"))
    summary = fit(str(stats), str(tmp_path / "out"), {"model": "unit"})
    for r in ("prerotary", "postrotary"):
        path = summary["files"][r]
        assert rotary_type_of(path) == r
        rows = load_components(path, 7)
        assert rows.shape == (4, 256, 256)
        eye = torch.eye(256)
        torch.testing.assert_close(rows @ rows.transpose(-1, -2), eye.expand(4, 256, 256), rtol=0, atol=1e-5)
        # the engine's columns are the authors' `pca_components.reshape(1, -1, D, D).transpose(2, 3)`
        authors, _ = _authors_components(rows, 256, 64, 1)
        torch.testing.assert_close(rows.transpose(-1, -2), authors[0], rtol=0, atol=0)
    with pytest.raises(KeyError):
        load_components(summary["files"]["postrotary"], 5)
