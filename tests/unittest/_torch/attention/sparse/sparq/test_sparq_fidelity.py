# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``sparq/reference.py`` against the three published SparQ implementations, verbatim.

* PAPER: arXiv 2312.04985v6, Appendix B "Code" (``algorithms/code_snippet.py`` of the arXiv
  source) -- GQA by summing ``|q|`` and the approximate probabilities over each group, no local
  window, reallocation always on.
* RESEARCH: graphcore-research/llm-inference-research @ tag 2024-05-sparq (MIT),
  ``llminference/methods/ann_attention.py`` ``SparseQ`` + ``AnnAttention`` -- the code behind the
  paper's accuracy tables: ``k + 1`` positions with the current token and ``local_k`` previous ones
  forced, GQA by summing approximate LOGITS, reallocation optional.
* GPT-FAST: graphcore-research/sparq-gpt-fast @ f2eeb9d (BSD-3), ``sparq.py`` ``sparq_attn`` -- the
  end-to-end speed code; KV repeated to every query head (per-head selection), no local window.

Each is copied below with only its imports adapted, run in float64, and compared with the
reference configured the same way. Ties cannot occur with the continuous random inputs used, so
``torch.topk``'s unspecified tie order does not matter.
"""

from __future__ import annotations

from functools import partial

import pytest
import torch
from torch import Tensor

from tensorrt_llm._torch.attention.backends.sparse.sparq import reference as ref

DT = torch.float64


# ------------------------------------------------------------------------------------ PAPER --
def paper_gather(t, dim, i):
    dim += (dim < 0) * t.ndim
    return t.gather(dim, i.expand(*t.shape[:dim], i.shape[dim], *t.shape[dim + 1 :]))


def paper_attn(Q, K, V, M):
    s = (Q @ K.transpose(-1, -2)) / torch.sqrt(torch.tensor(Q.shape[-1], dtype=Q.dtype)) + M
    y = torch.softmax(s, dim=-1) @ V
    return y


def paper_sparq_attn(Q, K, V, V_mean, M, r, k):
    # Q -- (batch_size, n_kv_heads, n_heads // n_kv_heads, 1, head_size)
    # K, V -- (batch_size, n_kv_heads, 1, seq_len, head_size)

    # 1. Approximate attention scores using r largest components of Q
    i1 = torch.topk(abs(Q).sum(dim=2, keepdim=True), r, -1).indices
    Q_hat, K_hat = paper_gather(Q, -1, i1), paper_gather(K, -1, i1)
    scale = torch.sqrt(
        Q.shape[-1] * abs(Q_hat).sum(dim=-1, keepdim=True) / abs(Q).sum(dim=-1, keepdim=True)
    )
    s_hat = torch.softmax(Q_hat @ K_hat.transpose(-1, -2) / scale + M, dim=-1)

    # 2. Gather top k positions based on approximate attention scores & run attention
    i2 = torch.topk(s_hat.sum(dim=2, keepdim=True), k, -1).indices
    iKV = i2[..., 0, :, None]
    K, V, M = paper_gather(K, -2, iKV), paper_gather(V, -2, iKV), paper_gather(M, -1, i2)
    y_ = paper_attn(Q, K, V, M)

    # 3. Estimate the total score of the top k, and interpolate with V_mean
    alpha = paper_gather(s_hat, -1, i2).sum(-1, keepdim=True)
    y = alpha * y_ + (1 - alpha) * V_mean
    return y


# --------------------------------------------------------------------------------- RESEARCH --
def research_gather(t: Tensor, dim: int, i: Tensor) -> Tensor:
    """A broadcasting version of torch.gather."""
    dim += (dim < 0) * t.ndim
    return t.gather(dim, i.expand(*t.shape[:dim], i.shape[dim], *t.shape[dim + 1 :]))


def research_causal_index(score: Tensor) -> Tensor:
    mask = score != torch.finfo(score.dtype).min  # score_to_mask
    cumsum = mask.flip(-1).cumsum(-1, dtype=torch.int32).flip(-1)
    return cumsum.sub_(1).masked_fill_(mask.logical_not_(), -1)


def research_sparse_q(query: Tensor, key: Tensor, rank: int) -> Tensor:
    """SparseQ.forward."""
    assert query.shape[-2] == 1, "no support for multiple queries"
    head_size = query.shape[-1]
    topk = query.abs().sum(dim=2, keepdim=True).topk(dim=-1, k=rank)
    query_proj = research_gather(query, -1, topk.indices)
    key_proj = research_gather(key, -1, topk.indices)
    scale = (
        query_proj.abs().sum(-1).div_(query.abs().sum(-1)).mul_(head_size).pow_(0.5).unsqueeze(-1)
    )
    return query_proj.div(scale) @ key_proj.transpose(-1, -2)


def research_ann_attention(query, key, value, logmask, *, rank, k, local_k, reallocate_to_mean_value):
    """AnnAttention.forward + AnnAttention._attention (SparseQ score)."""
    batch, n_kv_heads, seq, head_size = key.shape
    query, key, value, logmask = map(
        partial(torch.unflatten, dim=1, sizes=(n_kv_heads, -1)), [query, key, value, logmask]
    )
    score = (research_sparse_q(query, key, rank) + logmask).float() if query.dtype != DT else (
        research_sparse_q(query, key, rank) + logmask
    )
    causal_index = research_causal_index(logmask)
    is_local = (0 <= causal_index) & (causal_index < local_k + 1)
    topk_score = score.masked_fill(is_local, torch.finfo(score.dtype).max).sum(dim=2, keepdim=True)
    indices = topk_score.topk(min(k + 1, score.shape[-1]), -1).indices
    value_mask = logmask[:, :, :1].squeeze(-2).unsqueeze(-1).exp()
    mean_value = (
        (value * value_mask)
        .sum(-2, dtype=value.dtype, keepdim=True)
        .div_(value_mask.sum(-2, dtype=value.dtype, keepdim=True))
        .to(value.dtype)
    )
    kv_weight = torch.tensor(1.0, device=query.device, dtype=value.dtype)
    if reallocate_to_mean_value:
        kv_weight = research_gather(torch.softmax(score, -1), -1, indices).sum(-1).to(value.dtype)
    kv_indices = indices.squeeze(-2).unsqueeze(-1)
    q, kk, vv, lm = (
        query,
        research_gather(key, -2, kv_indices),
        research_gather(value, -2, kv_indices),
        research_gather(logmask, -1, indices),
    )
    scores = (q.div(q.shape[-1] ** 0.5) @ kk.transpose(-1, -2)).add_(lm)
    weights = torch.softmax(scores, -1, dtype=vv.dtype).to(vv.dtype)
    weights *= kv_weight[..., None]
    output = weights @ vv
    output += (1 - kv_weight[..., None]) * mean_value
    return output.flatten(1, 2), indices


# --------------------------------------------------------------------------------- GPT-FAST --
def gptfast_gather(t: Tensor, dim: int, i: Tensor) -> Tensor:
    dim += (dim < 0) * t.ndim
    return t.gather(dim, i.expand(*t.shape[:dim], i.shape[dim], *t.shape[dim + 1 :]))


def gptfast_sparq_attn(Q, K1, K2, V, V_mean, mask, r, k):
    # 1. Approximate attention scores using r largest components of Q
    absQ = torch.abs(Q)
    absQ_hat, i1 = torch.topk(absQ, r, dim=-1, sorted=False)
    QK_hat = gptfast_gather(Q, -1, i1) @ gptfast_gather(K1, -1, i1).transpose(-1, -2)
    masked_QK_hat = torch.where(mask, QK_hat, float("-inf"))
    scale = torch.sqrt(Q.shape[-1] * absQ_hat.sum(dim=-1, keepdim=True) / absQ.sum(dim=-1, keepdim=True))
    s_hat = torch.softmax(masked_QK_hat / scale, dim=-1)

    # 2. Gather top k2 positions based on approximate attention scores & run attention
    k = min(k, V.shape[-2])
    s_hat_i2, i2 = torch.topk(s_hat, k, dim=-1, sorted=False)
    iKV = i2[..., 0, :, None]
    QK = Q @ gptfast_gather(K2, -2, iKV).transpose(2, 3)
    masked_QK = torch.where(gptfast_gather(mask.expand_as(QK_hat), -1, i2), QK, float("-inf"))
    s = torch.softmax(masked_QK / Q.shape[-1] ** 0.5, dim=-1)
    y_ = s @ gptfast_gather(V, -2, iKV)

    # 3. Estimate the total score of the top k, and interpolate with V_mean
    if V_mean is not None:
        return torch.lerp(V_mean, y_, s_hat_i2.sum(-1, keepdim=True))
    return y_


# -------------------------------------------------------------------------------------- tests --
def _inputs(h, kv, d, s, seed):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(h, d, generator=g, dtype=DT) * (1 + 3 * (torch.rand(h, d, generator=g) < 0.1))
    k = torch.randn(kv, s, d, generator=g, dtype=DT)
    k[..., : d // 16] *= 4
    v = torch.randn(kv, s, d, generator=g, dtype=DT)
    return q, k, v


GEOMS = [(32, 2, 128, 700), (24, 4, 256, 500), (8, 8, 64, 300), (6, 2, 32, 90)]


@pytest.mark.parametrize("geom", GEOMS, ids=lambda x: f"h{x[0]}kv{x[1]}d{x[2]}s{x[3]}")
@pytest.mark.parametrize("r,k", [(8, 16), (16, 64), (4, 7)])
def test_reference_equals_paper_appendix_code(geom, r, k):
    h, kv, d, s = geom
    r = min(r, d)
    q, kk, vv = _inputs(h, kv, d, s, seed=10 + r + k)
    g = h // kv
    Q = q.view(1, kv, g, 1, d)
    K = kk.view(1, kv, 1, s, d)
    V = vv.view(1, kv, 1, s, d)
    V_mean = V.mean(-2, keepdim=True)
    M = torch.zeros(1, kv, 1, 1, s, dtype=DT)
    y_paper = paper_sparq_attn(Q, K, V, V_mean, M, r, k).reshape(h, d)
    mine = ref.sparq_reference(
        q, kk, vv, rank=r, top_k=k, local=0, gqa_selection="sum_prob", reallocation=True
    )
    torch.testing.assert_close(mine.out, y_paper, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("geom", GEOMS, ids=lambda x: f"h{x[0]}kv{x[1]}d{x[2]}s{x[3]}")
@pytest.mark.parametrize("realloc", [False, True])
@pytest.mark.parametrize("r,k,local_k", [(8, 16, 4), (16, 64, 16), (4, 7, 1)])
def test_reference_equals_research_code(geom, realloc, r, k, local_k):
    h, kv, d, s = geom
    r = min(r, d)
    q, kk, vv = _inputs(h, kv, d, s, seed=20 + r + k)
    logmask = torch.zeros(1, h, 1, s, dtype=DT)
    y_res, idx = research_ann_attention(
        q.view(1, h, 1, d),
        kk.view(1, kv, s, d),
        vv.view(1, kv, s, d),
        logmask,
        rank=r,
        k=k,
        local_k=local_k,
        reallocate_to_mean_value=realloc,
    )
    # research: k + 1 positions, the current one and local_k previous forced
    mine = ref.sparq_reference(
        q,
        kk,
        vv,
        rank=r,
        top_k=k + 1,
        local=local_k + 1,
        gqa_selection="sum_logit",
        reallocation=realloc,
    )
    got_sets = [set(mine.i2[c].tolist()) for c in range(kv)]
    want_sets = [set(idx[0, c, 0, 0].tolist()) for c in range(kv)]
    assert got_sets == want_sets
    torch.testing.assert_close(mine.out, y_res.reshape(h, d), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("d,s", [(128, 600), (64, 250)])
@pytest.mark.parametrize("realloc", [False, True])
def test_reference_equals_gpt_fast_on_mha(d, s, realloc):
    """sparq-gpt-fast selects per query head; on MHA (g = 1) that is the paper's algorithm."""
    h = kv = 8
    r, k = d // 8, s // 16
    q, kk, vv = _inputs(h, kv, d, s, seed=30 + d)
    Q = q.view(1, h, 1, d)
    K = kk.view(1, kv, s, d)
    V = vv.view(1, kv, s, d)
    mask = torch.ones(1, 1, 1, s, dtype=torch.bool)
    V_mean = V.mean(-2, keepdim=True) if realloc else None
    y_gf = gptfast_sparq_attn(Q, K, K, V, V_mean, mask, r, k).reshape(h, d)
    mine = ref.sparq_reference(
        q, kk, vv, rank=r, top_k=k, local=0, gqa_selection="sum_prob", reallocation=realloc
    )
    torch.testing.assert_close(mine.out, y_gf, rtol=1e-10, atol=1e-10)


def test_gpt_fast_rk_rule_matches_params():
    """``SparQParams`` reproduces sparq-gpt-fast ``get_r_k_for_compression_ratio`` (the ratio rule)."""
    from tensorrt_llm._torch.attention.backends.sparse.sparq.params import SparQParams

    def get_r_k_for_compression_ratio(ratio, sequence_length, head_dim):  # sparq.py:42-48
        r = round(head_dim / ratio)
        k = round(sequence_length / (2 * ratio))
        return r, k

    for ratio in (2, 4, 8, 16):
        p = SparQParams(compression_ratio=ratio, min_top_k=1)
        for d in (64, 128, 256):
            for s in (100, 4096, 10_000, 131_072, 262_144):
                r, k = get_r_k_for_compression_ratio(ratio, s, d)
                assert p.rank_for(d) == r
                # half-way cases differ: ours rounds half up, Python rounds half to even
                if (s / (2 * ratio)) % 1 != 0.5:
                    assert p.top_k_for(s) == k
