# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loki Triton kernels against the plain-PyTorch definition (``loki/reference.py``)."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.loki import reference as ref
from tensorrt_llm._torch.attention.backends.sparse.loki.kernels import (
    LokiDecodeBuffers,
    loki_decode_attention,
    loki_rotate_,
    loki_select_positions,
    loki_split_projection,
)
from tensorrt_llm._torch.attention.backends.sparse.loki.params import LokiParams

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

TPB = 32


def _orthogonal(kv, d, gen):
    """Random orthogonal [KV, D, D] (columns) with a decaying spectrum ordering irrelevant here."""
    a = torch.randn((kv, d, d), generator=gen, dtype=torch.float64)
    qm, r = torch.linalg.qr(a)
    return (qm * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]).float()


def _paged(seq_lens, kv, d, gen, dtype=torch.bfloat16, spare=5):
    """Random paged K/V: [slots, KV, TPB, D] views, a shuffled block table, lengths. The keys have a
    decaying variance over the components, like keys expressed in their PCA basis."""
    nbs = [max(1, math.ceil(s / TPB)) for s in seq_lens]
    slots = sum(nbs) + spare
    perm = torch.randperm(slots, generator=gen, device="cpu").tolist()
    width = max(nbs) + 2
    bt = torch.zeros((len(seq_lens), width), dtype=torch.int32)
    o = 0
    for r, nb in enumerate(nbs):
        bt[r, :nb] = torch.tensor(perm[o : o + nb], dtype=torch.int32)
        o += nb
    scale = torch.exp(-torch.arange(d, dtype=torch.float32) / (d / 6))
    k = torch.randn((slots, kv, TPB, d), generator=gen, device="cpu") * 3 * scale
    v = torch.randn((slots, kv, TPB, d), generator=gen, device="cpu")
    return (
        k.to(dtype).cuda(),
        v.to(dtype).cuda(),
        bt.cuda(),
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
    )


def _query(t, h, d, gen):
    scale = torch.exp(-torch.arange(d, dtype=torch.float32) / (d / 6))
    q = torch.randn((t, h, d), generator=gen, device="cpu") * 2 * scale
    return q.to(torch.bfloat16).cuda()


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("fused", [False, True])
def test_rotate_in_place_matches_float64(d, fused):
    gen = torch.Generator().manual_seed(0)
    h, kv, n = 24, 4, 37
    proj = _orthogonal(kv, d, gen).cuda()
    hi, lo = loki_split_projection(proj, torch.bfloat16)
    q = torch.randn((n, h * d), generator=gen).to(torch.bfloat16).cuda()
    k = torch.randn((n, kv * d), generator=gen).to(torch.bfloat16).cuda()
    v = torch.randn((n, kv * d), generator=gen).to(torch.bfloat16).cuda()
    want_q = ref.rotate(q.view(n, h, d), proj, h // kv)
    want_k = ref.rotate(k.view(n, kv, d), proj, 1)
    # an orthogonal rotation preserves every dot product (Lemma 4.1)
    dot_before = torch.einsum("nd,nd->n", q.view(n, h, d)[:, 0].double(), k.view(n, kv, d)[:, 0].double())
    dot_after = torch.einsum("nd,nd->n", want_q[:, 0], want_k[:, 0])
    torch.testing.assert_close(dot_before, dot_after, rtol=1e-5, atol=1e-5)
    if fused:  # views into one fused QKV tensor, as the attention module hands them over
        qkv = torch.cat([q, k, v], dim=-1)
        qs, ks, vs = qkv.split([h * d, kv * d, kv * d], dim=-1)
        v_before = vs.clone()
    else:
        qs, ks = q, k
    loki_rotate_(qs.unflatten(-1, (h, d)), hi, lo, h // kv)
    loki_rotate_(ks.unflatten(-1, (kv, d)), hi, lo, 1)
    for got, want in ((qs.unflatten(-1, (h, d)), want_q), (ks.unflatten(-1, (kv, d)), want_k)):
        # the only error left is the final rounding to bf16 (plus ~2^-16 from the hi/lo split)
        err = (got.double() - want).abs()
        assert (err <= want.abs() * 2**-8 + 2e-5 * want.abs().amax()).all(), err.max().item()
    if fused:
        assert torch.equal(vs, v_before)  # values untouched


def _select_reference(scores, lens, k_of):
    out = []
    for hh in range(scores.shape[0]):
        row = []
        for t, s in enumerate(lens):
            k = k_of(s)
            o = torch.argsort(scores[hh, t, :s].double(), descending=True, stable=True)[:k]
            row.append(set(o.tolist()))
        out.append(row)
    return out


@pytest.mark.parametrize("variant", [dict(), dict(top_k_fraction=0.125), dict(top_k=7)], ids=["kf25", "kf125", "fixed7"])
def test_select_positions_is_exact_top_k_with_low_index_ties(variant):
    gen = torch.Generator().manual_seed(1)
    lens = [1, 3, 5, 100, 129, 2048, 4097, 40000]
    h, t = 3, len(lens)
    smax = 40960
    scores = torch.randn((h, t, smax), generator=gen)
    scores = (scores * 4).round() / 4  # coarse quantisation: many exact ties
    scores = scores.cuda()
    L = torch.tensor(lens, dtype=torch.int32, device="cuda")
    params = LokiParams(**variant)
    num, den = params.k_ratio
    kcap = params.max_top_k(smax)
    bufs = LokiDecodeBuffers(t=t, h=h, smax=smax, kcap=kcap, nsplit=8, nchunk=1, d=16)
    bufs.scores.copy_(scores)
    idx, nsel = loki_select_positions(
        bufs.scores, L, bufs, fixed_k=params.top_k or 0, k_num=num, k_den=den, nsplit=8
    )
    want = _select_reference(scores.cpu(), lens, params.top_k_for)
    for hh in range(h):
        for r, s in enumerate(lens):
            n = int(nsel[hh, r])
            assert n == params.top_k_for(s)
            got = idx[hh, r, :n].tolist()
            assert len(set(got)) == n, "duplicate positions"
            assert set(got) == want[hh][r], (hh, r, s)


def _run(q, k, v, bt, L, params, sm_scale, **kw):
    t, h, d = q.shape
    out = torch.empty_like(q)
    smax = bt.shape[1] * TPB
    num, den = params.k_ratio
    return loki_decode_attention(
        q,
        k,
        v,
        bt,
        torch.arange(t, dtype=torch.int32, device="cuda"),
        L,
        reduced_dim=params.reduced_dim_for(d),
        fixed_k=params.top_k or 0,
        k_num=num,
        k_den=den,
        sm_scale=sm_scale,
        kcap=params.max_top_k(smax),
        output=out,
        **kw,
    )


GEOMS = [
    # (num_heads, num_kv_heads, head_dim) -- Nemotron-3 (Nano, Lightning), Qwen3.8-27B, Qwen3.6-35B-A3B, MHA
    (32, 2, 128),
    (24, 4, 256),
    (16, 2, 256),
    (8, 8, 128),
]


@pytest.mark.parametrize("attn", ["list", "union", "gather"])
@pytest.mark.parametrize("geom", GEOMS, ids=lambda g: f"h{g[0]}kv{g[1]}d{g[2]}")
@pytest.mark.parametrize(
    "variant",
    [
        dict(),
        dict(top_k_fraction=0.125, reduced_dim_fraction=0.5),
        dict(top_k=64, reduced_dim=16),
    ],
    ids=["k25d25", "k125d50", "fixed_k64_d16"],
)
def test_decode_matches_reference(geom, variant, attn):
    h, kv, d = geom
    gen = torch.Generator().manual_seed(2)
    lens = [3, 128, 129, 777, 5000, 20000]
    k, v, bt, L = _paged(lens, kv, d, gen)
    params = LokiParams(**variant)
    q = _query(len(lens), h, d, gen)
    sm_scale = d**-0.5
    out, sel = _run(q, k, v, bt, L, params, sm_scale, return_selection=True, attn=attn)
    r = params.reduced_dim_for(d)
    g = h // kv
    for row, s in enumerate(lens):
        kk, vv = ref.gather_request_kv(k, v, bt[row], s)
        want = ref.loki_reference(q[row], kk, vv, reduced_dim=r, top_k=params.top_k_for(s), sm_scale=sm_scale)
        n_ok = 0
        ys = []
        for hh in range(h):
            n = int(sel["nsel"][hh, row])
            assert n == want.k_eff
            got = sel["idx"][hh, row, :n].long()
            n_ok += len(set(got.tolist()) & set(want.i2[hh].tolist()))
            c = hh // g
            w = torch.softmax(q[row, hh].double() @ kk[c, got].double().T * sm_scale, -1)
            ys.append(w @ vv[c, got].double())
        agree = n_ok / (h * want.k_eff)
        # fp32 kernel scores vs float64 reference: only near-ties at the k-th score may swap
        assert agree >= 0.995, (row, s, agree)
        # the kernel output equals exact attention over the kernel's own selection
        on_sel = torch.stack(ys)
        err = (out[row].double() - on_sel).abs().max().item()
        assert err < 1e-2 * max(1.0, on_sel.abs().max().item()), (row, s, err)
        if agree == 1.0:
            err_full = (out[row].double() - want.out).abs().max().item()
            assert err_full < 1e-2 * max(1.0, want.out.abs().max().item()), (row, s, err_full)


def test_selection_bytes_encode_every_heads_selection():
    """The union kernel's per-(head, position) selection bytes are exactly the per-query-head top-k lists."""
    gen = torch.Generator().manual_seed(7)
    h, kv, d = 24, 4, 256
    lens = [5, 1000, 9000]
    k, v, bt, L = _paged(lens, kv, d, gen)
    q = _query(len(lens), h, d, gen)
    _, sel = _run(q, k, v, bt, L, LokiParams(), d**-0.5, return_selection=True)
    for r, s in enumerate(lens):
        for hh in range(h):
            want = set(sel["idx"][hh, r, : int(sel["nsel"][hh, r])].tolist())
            got = set(torch.nonzero(sel["sel"][hh, r, :s]).flatten().tolist())
            assert got == want, (r, hh)


def test_full_budget_is_dense_attention():
    gen = torch.Generator().manual_seed(3)
    lens = [1, 2, 17, 64, 300, 4000]
    h, kv, d = 16, 2, 256
    k, v, bt, L = _paged(lens, kv, d, gen)
    q = _query(len(lens), h, d, gen)
    out = _run(q, k, v, bt, L, LokiParams(top_k_fraction=1.0), d**-0.5)
    for r, s in enumerate(lens):
        kk, vv = ref.gather_request_kv(k, v, bt[r], s)
        dense = ref.dense_reference(q[r], kk, vv)
        torch.testing.assert_close(out[r].double(), dense, rtol=1e-2, atol=1e-2)


def test_cuda_graph_replay_matches_eager():
    gen = torch.Generator().manual_seed(4)
    h, kv, d = 24, 4, 256
    lens = [300, 5000, 9000, 20000]
    k, v, bt, L = _paged(lens, kv, d, gen)
    params = LokiParams()
    q = _query(len(lens), h, d, gen)
    eager = _run(q, k, v, bt, L, params, d**-0.5).clone()
    q_static = q.clone()
    L_static = L.clone()
    out_static = torch.empty_like(q)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _run(q_static, k, v, bt, L_static, params, d**-0.5)  # warm up / compile
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        res = _run(q_static, k, v, bt, L_static, params, d**-0.5)
        out_static.copy_(res)
    graph.replay()
    torch.testing.assert_close(out_static, eager, rtol=0, atol=0)
    # replay with shorter lengths (same shapes) must equal a fresh eager run
    L2 = torch.tensor([100, 4000, 9000, 1], dtype=torch.int32, device="cuda")
    L_static.copy_(L2)
    graph.replay()
    fresh = _run(q, k, v, bt, L2, params, d**-0.5)
    torch.testing.assert_close(out_static, fresh, rtol=0, atol=0)


# ------------------------------------------------------------------------------------------------
# the group rules (gqa_selection sum_prob / max_prob): LABELLED DEVIATIONS from the paper -- one top-k per
# KV head on the pooled, per-head-normalised approximate scores; every head of the group attends to it
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rule", ["sum_prob", "max_prob"])
@pytest.mark.parametrize("geom", GEOMS, ids=lambda g: f"h{g[0]}kv{g[1]}d{g[2]}")
@pytest.mark.parametrize(
    "variant",
    [dict(), dict(top_k_fraction=0.125, reduced_dim_fraction=0.5), dict(top_k=64, reduced_dim=16)],
    ids=["k25d25", "k125d50", "fixed_k64_d16"],
)
def test_group_rules_match_reference(geom, variant, rule):
    h, kv, d = geom
    gen = torch.Generator().manual_seed(11)
    lens = [3, 128, 129, 777, 5000, 20000]
    k, v, bt, L = _paged(lens, kv, d, gen)
    params = LokiParams(gqa_selection=rule, **variant)
    q = _query(len(lens), h, d, gen)
    sm_scale = d**-0.5
    out, sel = _run(q, k, v, bt, L, params, sm_scale, return_selection=True, gqa_selection=rule)
    assert sel["idx"].shape[0] == kv and sel["nsel"].shape[0] == kv and sel["pooled"] is not None
    r = params.reduced_dim_for(d)
    g = h // kv
    for row, s in enumerate(lens):
        kk, vv = ref.gather_request_kv(k, v, bt[row], s)
        want = ref.loki_reference(
            q[row], kk, vv, reduced_dim=r, top_k=params.top_k_for(s), sm_scale=sm_scale, gqa_selection=rule
        )
        # the kernel's pooled scores vs the float64 definition (fp32 scores, fp32 softmax statistics)
        got_pool = sel["pooled"][:, row, :s].double()
        assert (got_pool - want.pooled).abs().max().item() < 2e-3 * max(1.0, want.pooled.abs().max().item()), (row, s)
        n_ok = 0
        ys = []
        for c in range(kv):
            n = int(sel["nsel"][c, row])
            assert n == want.k_eff
            got = sel["idx"][c, row, :n].long()
            assert len(set(got.tolist())) == n, "duplicate positions"
            n_ok += len(set(got.tolist()) & set(want.i2_group[c].tolist()))
            for gi in range(g):
                hh = c * g + gi
                w = torch.softmax(q[row, hh].double() @ kk[c, got].double().T * sm_scale, -1)
                ys.append(w @ vv[c, got].double())
        agree = n_ok / (kv * want.k_eff)
        # fp32 pooled scores vs float64: only near-ties at the k-th score may swap
        assert agree >= 0.995, (row, s, agree)
        # every query head's output equals exact attention over ITS GROUP's selection
        on_sel = torch.stack(ys)
        err = (out[row].double() - on_sel).abs().max().item()
        assert err < 1e-2 * max(1.0, on_sel.abs().max().item()), (row, s, err)
        if agree == 1.0:
            err_full = (out[row].double() - want.out).abs().max().item()
            assert err_full < 1e-2 * max(1.0, want.out.abs().max().item()), (row, s, err_full)


def test_group_rule_selection_bytes_are_the_groups_list():
    gen = torch.Generator().manual_seed(8)
    h, kv, d = 24, 4, 256
    lens = [5, 1000, 9000]
    k, v, bt, L = _paged(lens, kv, d, gen)
    q = _query(len(lens), h, d, gen)
    _, sel = _run(q, k, v, bt, L, LokiParams(gqa_selection="sum_prob"), d**-0.5, return_selection=True,
                  gqa_selection="sum_prob")
    for r, s in enumerate(lens):
        for c in range(kv):
            want = set(sel["idx"][c, r, : int(sel["nsel"][c, r])].tolist())
            got = set(torch.nonzero(sel["sel"][c, r, :s]).flatten().tolist())
            assert got == want, (r, c)
            assert len(want) == LokiParams().top_k_for(s)  # exactly k rows per KV head


def test_group_rule_full_budget_is_dense_attention():
    gen = torch.Generator().manual_seed(5)
    lens = [1, 2, 17, 64, 300, 4000]
    h, kv, d = 16, 2, 256
    k, v, bt, L = _paged(lens, kv, d, gen)
    q = _query(len(lens), h, d, gen)
    out = _run(q, k, v, bt, L, LokiParams(top_k_fraction=1.0, gqa_selection="max_prob"), d**-0.5,
               gqa_selection="max_prob")
    for r, s in enumerate(lens):
        kk, vv = ref.gather_request_kv(k, v, bt[r], s)
        dense = ref.dense_reference(q[r], kk, vv)
        torch.testing.assert_close(out[r].double(), dense, rtol=1e-2, atol=1e-2)


def test_group_rule_cuda_graph_replay_matches_eager():
    gen = torch.Generator().manual_seed(6)
    h, kv, d = 32, 2, 128
    lens = [300, 5000, 9000, 20000]
    k, v, bt, L = _paged(lens, kv, d, gen)
    params = LokiParams(gqa_selection="sum_prob")
    q = _query(len(lens), h, d, gen)
    eager = _run(q, k, v, bt, L, params, d**-0.5, gqa_selection="sum_prob").clone()
    q_static = q.clone()
    L_static = L.clone()
    out_static = torch.empty_like(q)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _run(q_static, k, v, bt, L_static, params, d**-0.5, gqa_selection="sum_prob")
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        res = _run(q_static, k, v, bt, L_static, params, d**-0.5, gqa_selection="sum_prob")
        out_static.copy_(res)
    graph.replay()
    torch.testing.assert_close(out_static, eager, rtol=0, atol=0)
    L2 = torch.tensor([100, 4000, 9000, 1], dtype=torch.int32, device="cuda")
    L_static.copy_(L2)
    graph.replay()
    fresh = _run(q, k, v, bt, L2, params, d**-0.5, gqa_selection="sum_prob")
    torch.testing.assert_close(out_static, fresh, rtol=0, atol=0)

