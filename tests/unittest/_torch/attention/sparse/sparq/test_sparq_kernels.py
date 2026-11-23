# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SparQ Triton kernels against the plain-PyTorch definition (``sparq/reference.py``)."""

from __future__ import annotations

import math

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.sparq import reference as ref
from tensorrt_llm._torch.attention.backends.sparse.sparq.kernels import (
    SparQDecodeBuffers,
    sparq_decode_attention,
    sparq_refresh_ranges,
    sparq_select_positions,
)
from tensorrt_llm._torch.attention.backends.sparse.sparq.params import SparQParams

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

TPB = 32


def _paged(seq_lens, kv, d, gen, dtype=torch.bfloat16, spare=5):
    """Random paged K/V: [slots, KV, TPB, D] views, a shuffled block table, lengths."""
    nbs = [max(1, math.ceil(s / TPB)) for s in seq_lens]
    slots = sum(nbs) + spare
    perm = torch.randperm(slots, generator=gen, device="cpu").tolist()
    width = max(nbs) + 2
    bt = torch.zeros((len(seq_lens), width), dtype=torch.int32)
    o = 0
    for r, nb in enumerate(nbs):
        bt[r, :nb] = torch.tensor(perm[o : o + nb], dtype=torch.int32)
        o += nb
    # keys with heavy-tailed channels and local correlation, like real post-RoPE keys
    k = torch.randn((slots, kv, TPB, d), generator=gen, device="cpu")
    k[..., : d // 16] *= 4.0
    v = torch.randn((slots, kv, TPB, d), generator=gen, device="cpu")
    return (
        k.to(dtype).cuda(),
        v.to(dtype).cuda(),
        bt.cuda(),
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
    )


def _side_buffers(k, v, bt, lens, with_kt=True, with_vsum=True):
    slots, kv, tpb, d = k.shape
    kt = torch.zeros((slots, kv, d, tpb), dtype=k.dtype, device=k.device) if with_kt else None
    vsum = torch.zeros((slots, kv, d), dtype=torch.float32, device=k.device) if with_vsum else None
    lo = torch.zeros_like(lens)
    sparq_refresh_ranges(k, v, kt, vsum, bt, lo, lens, int(bt.shape[1]))
    return kt, vsum


def _query(t, h, d, gen):
    q = torch.randn((t, h, d), generator=gen, device="cpu")
    # heavy-tailed components (the property step 1 relies on, paper Fig. 3c)
    q = q * (1 + 4 * (torch.rand((t, h, d), generator=gen) < 0.1))
    return q.to(torch.bfloat16).cuda()


def test_refresh_builds_transposed_keys_and_value_sums():
    gen = torch.Generator().manual_seed(0)
    lens = [1, 31, 32, 33, 200]
    k, v, bt, L = _paged(lens, 2, 128, gen)
    kt, vsum = _side_buffers(k, v, bt, L)
    for r, s in enumerate(lens):
        kk, vv = ref.gather_request_kv(k, v, bt[r], s)
        ktt, _ = ref.gather_request_kv(kt.transpose(2, 3), kt.transpose(2, 3), bt[r], s)
        assert torch.equal(ktt, kk)
        nb = math.ceil(s / TPB)
        for b in range(nb):
            page = int(bt[r, b])
            n = min(TPB, s - b * TPB)
            want = v[page, :, :n].float().sum(1)
            torch.testing.assert_close(vsum[page], want, rtol=1e-5, atol=1e-5)
    # a decode step: overwrite the last position and refresh only its page
    r = 4
    s = lens[r]
    page = int(bt[r, (s - 1) // TPB])
    k[page, :, (s - 1) % TPB] = 7.0
    v[page, :, (s - 1) % TPB] = -3.0
    lo = (L - 1).clamp_min(0)
    sparq_refresh_ranges(k, v, kt, vsum, bt, lo, L, 1)
    assert torch.equal(kt[page, :, :, (s - 1) % TPB], k[page, :, (s - 1) % TPB])
    n = (s - 1) % TPB + 1
    torch.testing.assert_close(vsum[page], v[page, :, :n].float().sum(1), rtol=1e-5, atol=1e-5)


def _select_reference(scores, lens, k_of):
    out = []
    for c in range(scores.shape[0]):
        row = []
        for t, s in enumerate(lens):
            k = min(k_of(s), s)
            o = torch.argsort(scores[c, t, :s].double(), descending=True, stable=True)[:k]
            row.append(set(o.tolist()))
        out.append(row)
    return out


@pytest.mark.parametrize("fixed_k", [0, 7])
def test_select_positions_is_exact_top_k_with_low_index_ties(fixed_k):
    gen = torch.Generator().manual_seed(1)
    lens = [0, 1, 5, 100, 129, 2048, 4097, 40000]
    kv, t = 2, len(lens)
    smax = 40960
    scores = torch.randn((kv, t, smax), generator=gen)
    # coarse quantisation makes many exact ties, +inf entries mimic the local window
    scores = (scores * 4).round() / 4
    scores[0, 6, 4090:4097] = math.inf
    scores = scores.cuda()
    L = torch.tensor(lens, dtype=torch.int32, device="cuda")
    ratio, min_k = 8, 3
    params = SparQParams(compression_ratio=ratio, min_top_k=min_k, top_k=fixed_k or None)
    kcap = params.max_top_k(smax)
    bufs = SparQDecodeBuffers(t=t, h=kv, kv=kv, smax=smax, kcap=kcap, nsplit=8, nchunk=1, d=16, device="cuda")
    bufs.scores.copy_(scores)
    idx, nsel = sparq_select_positions(
        bufs.scores, L, bufs, fixed_k=fixed_k, min_k=min_k, ratio=ratio, nsplit=8
    )
    want = _select_reference(scores.cpu(), lens, params.top_k_for)
    for c in range(kv):
        for r, s in enumerate(lens):
            n = int(nsel[c, r])
            assert n == min(params.top_k_for(s), s)
            got = idx[c, r, :n].tolist()
            assert len(set(got)) == n, "duplicate positions"
            assert set(got) == want[c][r], (c, r, s)


def _run(q, k, v, kt, vsum, bt, L, params, sm_scale, **kw):
    t, h, d = q.shape
    kv = k.shape[1]
    out = torch.empty_like(q)
    smax = bt.shape[1] * TPB
    num, den = params.local_ratio
    realloc = params.uses_reallocation(h, kv)
    res = sparq_decode_attention(
        q,
        k,
        v,
        kt,
        vsum if realloc else None,
        bt,
        torch.arange(t, dtype=torch.int32, device="cuda"),
        L,
        rank=params.rank_for(d),
        fixed_k=params.top_k or 0,
        min_k=params.min_top_k,
        ratio=params.compression_ratio,
        local_num=num,
        local_den=den,
        gqa_selection=params.gqa_selection,
        reallocation=realloc,
        sm_scale=sm_scale,
        kcap=params.max_top_k(smax),
        output=out,
        **kw,
    )
    return res


def _reference_on_selection(q, kk, vv, sel, i1, sm_scale, realloc):
    """Exact attention restricted to ``sel`` (per KV head), plus step 3 with alpha from s_hat."""
    h, d = q.shape
    kv, s, _ = kk.shape
    g = h // kv
    r = ref.sparq_reference(q, kk, vv, rank=i1.shape[-1], top_k=s, local=0, sm_scale=sm_scale, i1=i1)
    qf = q.double().view(kv, g, d)
    outs = []
    for c in range(kv):
        ids = torch.tensor(sorted(sel[c]), dtype=torch.long, device=q.device)
        w = torch.softmax(qf[c] @ kk[c, ids].double().T * sm_scale, -1)
        y = w @ vv[c, ids].double()
        if realloc:
            a = r.s_hat.view(kv, g, s)[c][:, ids].sum(-1, keepdim=True)
            y = a * y + (1 - a) * vv[c].double().mean(0)
        outs.append(y)
    return torch.stack(outs).reshape(h, d)


GEOMS = [
    # (num_heads, num_kv_heads, head_dim) -- Nemotron-3 (Nano, Lightning), Qwen3.8-27B, Qwen3.6-35B-A3B, MHA
    (32, 2, 128),
    (24, 4, 256),
    (16, 2, 256),
    (8, 8, 128),
]


@pytest.mark.parametrize("geom", GEOMS, ids=lambda g: f"h{g[0]}kv{g[1]}d{g[2]}")
@pytest.mark.parametrize(
    "variant",
    [
        dict(),
        dict(gqa_selection="sum_logit"),
        dict(reallocation="on"),
        dict(k_layout="once"),
        dict(top_k=64, local_fraction=0.0),
    ],
    ids=["paper", "sum_logit", "realloc", "k_once", "fixed_k64"],
)
def test_decode_matches_reference(geom, variant):
    h, kv, d = geom
    gen = torch.Generator().manual_seed(2)
    lens = [3, 128, 129, 777, 5000, 20000]
    k, v, bt, L = _paged(lens, kv, d, gen)
    params = SparQParams(**variant)
    kt, vsum = _side_buffers(k, v, bt, L, with_kt=params.k_layout == "twice")
    q = _query(len(lens), h, d, gen)
    sm_scale = d**-0.5
    out, sel = _run(q, k, v, kt, vsum, bt, L, params, sm_scale, return_selection=True)
    realloc = params.uses_reallocation(h, kv)
    rank = params.rank_for(d)
    for r, s in enumerate(lens):
        kk, vv = ref.gather_request_kv(k, v, bt[r], s)
        k_row = params.top_k_for(s)
        want = ref.sparq_reference(
            q[r],
            kk,
            vv,
            rank=rank,
            top_k=k_row,
            local=params.local_for(k_row),
            sm_scale=sm_scale,
            gqa_selection=params.gqa_selection,
            reallocation=realloc,
        )
        # step 1: identical component sets
        got_i1 = sel["idx1"][r].long()
        assert torch.equal(got_i1.sort(-1).values, want.i1.sort(-1).values), (r, s)
        # step 2: the selected positions
        n_ok = 0
        sets = []
        for c in range(kv):
            n = int(sel["nsel"][c, r])
            assert n == want.k_eff
            got = set(sel["idx"][c, r, :n].tolist())
            sets.append(got)
            n_ok += len(got & set(want.i2[c].tolist()))
        agree = n_ok / (kv * want.k_eff)
        # fp32 kernel scores vs float64 reference: only near-ties at the k-th score may swap
        assert agree >= 0.995, (r, s, agree)
        # the kernel output equals exact attention over the kernel's own selection
        on_sel = _reference_on_selection(q[r], kk, vv, sets, got_i1, sm_scale, realloc)
        err = (out[r].double() - on_sel).abs().max().item()
        assert err < 2e-2 * max(1.0, on_sel.abs().max().item()), (r, s, err)
        if agree == 1.0:
            err_full = (out[r].double() - want.out).abs().max().item()
            assert err_full < 2e-2 * max(1.0, want.out.abs().max().item()), (r, s, err_full)


def test_short_sequences_are_dense():
    gen = torch.Generator().manual_seed(3)
    lens = [1, 17, 64, 128]
    h, kv, d = 16, 2, 128
    k, v, bt, L = _paged(lens, kv, d, gen)
    params = SparQParams()
    kt, vsum = _side_buffers(k, v, bt, L)
    q = _query(len(lens), h, d, gen)
    out = _run(q, k, v, kt, vsum, bt, L, params, d**-0.5)
    for r, s in enumerate(lens):
        kk, vv = ref.gather_request_kv(k, v, bt[r], s)
        dense = ref.dense_reference(q[r], kk, vv)
        torch.testing.assert_close(out[r].double(), dense, rtol=2e-2, atol=2e-2)


def test_cuda_graph_replay_matches_eager():
    gen = torch.Generator().manual_seed(4)
    h, kv, d = 24, 4, 256
    lens = [300, 5000, 9000, 20000]
    k, v, bt, L = _paged(lens, kv, d, gen)
    params = SparQParams()
    kt, vsum = _side_buffers(k, v, bt, L)
    q = _query(len(lens), h, d, gen)
    eager = _run(q, k, v, kt, vsum, bt, L, params, d**-0.5).clone()
    q_static = q.clone()
    L_static = L.clone()
    out_static = torch.empty_like(q)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _run(q_static, k, v, kt, vsum, bt, L_static, params, d**-0.5)  # warm up / compile
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        res = _run(q_static, k, v, kt, vsum, bt, L_static, params, d**-0.5)
        out_static.copy_(res)
    graph.replay()
    torch.testing.assert_close(out_static, eager, rtol=0, atol=0)
    # replay with shorter lengths (same shapes) must equal a fresh eager run
    L2 = torch.tensor([100, 4000, 9000, 1], dtype=torch.int32, device="cuda")
    L_static.copy_(L2)
    graph.replay()
    fresh = _run(q, k, v, kt, vsum, bt, L2, params, d**-0.5)
    torch.testing.assert_close(out_static, fresh, rtol=0, atol=0)
