# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse CuTe-DSL decode kernels (``decode_kernels="cute"``): the chunk-ordered K-scale pool, every Triton
reader on it, the CuTe dense / scan / gather decode vs the float64 definition and vs the Triton kernels, CUDA-graph
replay across batch sizes (one compile), and block-table rows through the request index."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU (tcgen05)")

from tensorrt_llm._torch.attention.backends.sparse.jqsparse import reference as R  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.cute_decode import cute_decode_available  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import (  # noqa: E402
    JQSFmhaPlan, jqs_decode_attention, jqs_page_stats, jqs_prefill_attention, jqs_prefill_attention_fmha)
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.params import resolve_decode_kernels  # noqa: E402

if not cute_decode_available():
    pytest.skip("CuTe DSL not importable", allow_module_level=True)

DEV = "cuda"
GEOMS = [(24, 4, 256), (16, 2, 256), (32, 2, 128)]  # Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron-3


def _mk2(slots, lens, kv, d, seed=0, kernels=("triton", "cute")):
    """The same random K/V in one pool per kernel family (identical page tables); pools start as random bytes."""
    torch.manual_seed(seed)
    maxb = max((n + 127) // 128 for n in lens) + 2
    slots = max(slots, len(lens) * maxb + 8)
    pools = {k: R.build_paged_pool(slots, kv, d, DEV, kernels=k) for k in kernels}
    perm = torch.randperm(slots, device=DEV)[:len(lens) * maxb].view(len(lens), maxb).to(torch.int32)
    for b, n in enumerate(lens):
        k = (torch.randn(n, kv, d, device=DEV) * 2).to(torch.bfloat16)
        k[:, :, :8] += 4.0 * torch.randn(1, kv, 8, device=DEV).to(torch.bfloat16)  # peaked attention
        v = torch.randn(n, kv, d, device=DEV).to(torch.bfloat16)
        for p in pools.values():
            R.write_sequence(p, perm[b], k, v)
    return pools, perm


def _hat(pool, bt_row, n):
    kc, ksc, kgs = R.read_sequence(pool, bt_row, n, 0)
    vc, vsc, vgs = R.read_sequence(pool, bt_row, n, 1)
    return R.dequant(kc, ksc, kgs), R.dequant(vc, vsc, vgs)


def _rel(a, b):
    return ((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30)).item()


def _summarize(pool, bt, lens, kv, d):
    """The engine's key summaries of every complete block of every row (the current block's page stays zero, as the
    served engine has it): ``ranking="cen16"`` needs them."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.summary import jqs_summarize, summary_page_bytes

    pool.summ = torch.zeros(pool.u8.shape[0], kv, summary_page_bytes(d), dtype=torch.uint8, device=DEV)
    t = len(lens)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    nbs = torch.tensor([(n + 127) // 128 for n in lens], device=DEV, dtype=torch.int32)
    jqs_summarize(pool, bt, req, kvl, torch.zeros_like(nbs), nbs - 1, int(nbs.max()))


def _as_triton(pool):
    """A chunk-ordered pool served by the Triton kernels (every Triton K-scale reader in chunked mode)."""
    p = R.build_paged_pool(1, pool.num_kv_heads, pool.head_dim, DEV)
    p.u8, p.f32, p.slot_bytes, p.sfk_chunked = pool.u8, pool.f32, pool.slot_bytes, True
    return p


def test_resolve_decode_kernels():
    assert resolve_decode_kernels("triton", 256) == "triton"
    assert resolve_decode_kernels("auto", 256) == "cute"
    assert resolve_decode_kernels("auto", 128) == "triton"
    assert resolve_decode_kernels("cute", 128) == "cute"
    with pytest.raises(ValueError):
        resolve_decode_kernels("cute", 64)


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_chunked_pool_same_values(h, kv, d):
    """Chunk-ordered K scales: the same values for the readers, a different byte order in the page."""
    lens = [300, 128, 1, 4097]
    pools, bt = _mk2(128, lens, kv, d, seed=1)
    for b, n in enumerate(lens):
        for role in (0, 1):
            a = R.read_sequence(pools["triton"], bt[b], n, role)
            c = R.read_sequence(pools["cute"], bt[b], n, role)
            for x, y in zip(a, c):
                assert torch.equal(x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x,
                                   y.view(torch.uint8) if y.dtype == torch.float8_e4m3fn else y)
    # the K scale block itself is permuted (V is not)
    slot = int(bt[3, 0])
    base = slot * pools["cute"].slot_bytes + 128 * (d // 2)
    k_rm = pools["triton"].u8.view(-1)[base:base + 128 * (d // 16)]
    k_ch = pools["cute"].u8.view(-1)[base:base + 128 * (d // 16)]
    assert not torch.equal(k_rm, k_ch)
    vb = base + pools["cute"].page_bytes
    assert torch.equal(pools["triton"].u8.view(-1)[vb:vb + 128 * (d // 16)],
                       pools["cute"].u8.view(-1)[vb:vb + 128 * (d // 16)])


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_triton_readers_on_chunked_pool(h, kv, d):
    """Every Triton K-scale reader (scan, gather, dense decode, page stats, native and FMHA prefill) returns the
    same bits on a chunk-ordered pool as on the row-major one."""
    lens = [1000, 4097, 129]
    pools, bt = _mk2(256, lens, kv, d, seed=2)
    rm, ch = pools["triton"], _as_triton(pools["cute"])
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.2, device=DEV)
    cap = torch.full((h,), 0.5, device=DEV)
    for sparse in (False, True):
        o1 = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        o2 = torch.empty_like(o1)
        jqs_decode_attention(q, rm, bt, req, kvl, sm_scale=d**-0.5, output=o1, sparse=sparse, tau=tau, cap_tok=cap)
        jqs_decode_attention(q, ch, bt, req, kvl, sm_scale=d**-0.5, output=o2, sparse=sparse, tau=tau, cap_tok=cap)
        assert torch.equal(o1, o2)
    s1 = jqs_page_stats(q, rm, bt, req, kvl, sm_scale=d**-0.5)
    s2 = jqs_page_stats(q, ch, bt, req, kvl, sm_scale=d**-0.5)
    assert torch.equal(s1[0], s2[0]) and torch.equal(s1[1], s2[1])
    # prefill: the last 200 rows of each sequence as the chunk, the rest cached
    chunk = [200, 200, 129]
    cached = [n - c for n, c in zip(lens, chunk)]
    rows = sum(chunk)
    qp = torch.randn(rows, h, d, device=DEV).to(torch.bfloat16)
    creq = torch.arange(t, device=DEV, dtype=torch.int32)
    cu = torch.tensor([0, chunk[0], chunk[0] + chunk[1]], device=DEV, dtype=torch.int32)
    clen = torch.tensor(chunk, device=DEV, dtype=torch.int32)
    ccached = torch.tensor(cached, device=DEV, dtype=torch.int32)
    p1 = torch.empty(rows, h, d, device=DEV, dtype=torch.bfloat16)
    p2 = torch.empty_like(p1)
    jqs_prefill_attention(qp, rm, bt, creq, cu, clen, ccached, max(chunk), sm_scale=d**-0.5, output=p1)
    jqs_prefill_attention(qp, ch, bt, creq, cu, clen, ccached, max(chunk), sm_scale=d**-0.5, output=p2)
    assert torch.equal(p1, p2)
    native = p1.clone()
    p1.fill_(float("nan"))
    p2.fill_(-1.0)
    plan = JQSFmhaPlan(chunk, cached, DEV)
    jqs_prefill_attention_fmha(qp, rm, bt, creq, plan, sm_scale=d**-0.5, output=p1)
    jqs_prefill_attention_fmha(qp, ch, bt, creq, plan, sm_scale=d**-0.5, output=p2)
    assert torch.isfinite(p1).all() and torch.equal(p1, p2)
    assert _rel(p1, native) < 1.5e-2


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_cute_dense_decode(h, kv, d):
    lens = [1, 127, 128, 129, 1000, 4097, 20000, 300]
    pools, bt = _mk2(512, lens, kv, d, seed=3, kernels=("cute",))
    pool = pools["cute"]
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 2).to(torch.bfloat16)
    out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=False)
    assert torch.isfinite(out).all()
    qh = R.pack_dequant(q)
    for b, n in enumerate(lens):
        kh, vh = _hat(pool, bt[b], n)
        ref = R.decode_dense(qh[b], kh, vh, d**-0.5)
        assert _rel(out[b], ref) < 1e-2, (b, n, _rel(out[b], ref))


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_cute_scan_selection_gather(h, kv, d):
    lens = [129, 1000, 4097, 9000, 20000]
    pools, bt = _mk2(768, lens, kv, d, seed=4, kernels=("cute",))
    pool = pools["cute"]
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.2, device=DEV)
    cap = torch.full((h,), 1.0, device=DEV)
    _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=tau,
                                  cap_tok=cap, return_selection=True)
    assert torch.isfinite(out).all()
    qh = R.pack_dequant(q)
    g = h // kv
    for b, n in enumerate(lens):
        kh, vh = _hat(pool, bt[b], n)
        m, l = R.block_stats(qh[b], kh, d**-0.5)
        nb = m.shape[1]
        km = sel["bm"][b, :, :nb, :g].double()
        kl = sel["bl"][b, :, :nb, :g].double()
        mass_ref = torch.exp2(m - m.amax(1, keepdim=True)) * l
        mass_k = torch.exp2(km - km.amax(1, keepdim=True)) * kl
        mass_ref = mass_ref / mass_ref.sum(1, keepdim=True)
        mass_k = mass_k / mass_k.sum(1, keepdim=True)
        assert (mass_ref - mass_k).abs().max().item() < 1e-5
        own = torch.zeros(kv, nb, dtype=torch.bool, device=DEV)
        cnt = sel["cnt"][b].tolist()
        for c in range(kv):
            ids = sel["idx"][b, c, :cnt[c]].long()
            assert torch.all(ids[1:] > ids[:-1])
            own[c, ids] = True
        want = R.select_from_stats(km, kl, n, tau, cap)
        assert torch.all(own | ~want)
        assert (own & ~want).sum().item() <= max(1, int(0.02 * own.sum().item()))
        ref = R.decode_blocks(qh[b], kh, vh, d**-0.5, own)
        assert _rel(out[b], ref) < 1e-2, (b, n, _rel(out[b], ref))


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_cute_matches_triton(h, kv, d):
    """Same data, same query: CuTe vs Triton decode outputs (fp32 summation order apart) and selections."""
    lens = [1000, 4097, 20000, 129]
    pools, bt = _mk2(512, lens, kv, d, seed=5)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.1, device=DEV)
    cap = torch.full((h,), 0.5, device=DEV)
    outs, sels = {}, {}
    for k, p in pools.items():
        o = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        jqs_decode_attention(q, p, bt, req, kvl, sm_scale=d**-0.5, output=o, sparse=False)
        o2 = torch.empty_like(o)
        _, s = jqs_decode_attention(q, p, bt, req, kvl, sm_scale=d**-0.5, output=o2, sparse=True, tau=tau,
                                    cap_tok=cap, return_selection=True)
        outs[k] = (o, o2)
        sels[k] = (s["idx"].clone(), s["cnt"].clone())
    assert _rel(outs["cute"][0], outs["triton"][0]) < 1e-2
    inter = union = 0
    for b in range(t):
        for c in range(kv):
            a = set(sels["triton"][0][b, c, :int(sels["triton"][1][b, c])].tolist())
            z = set(sels["cute"][0][b, c, :int(sels["cute"][1][b, c])].tolist())
            inter += len(a & z)
            union += len(a | z)
    assert inter / union > 0.98
    if inter == union:
        assert _rel(outs["cute"][1], outs["triton"][1]) < 1e-2


@pytest.mark.parametrize("sparse", [False, True])
def test_cute_cuda_graph_replay_batches(sparse):
    """Graphs at two batch sizes replay the one compiled kernel; replay == eager, also after new lengths."""
    h, kv, d = 16, 2, 256
    lens = [1000, 4097, 300, 20000, 129]
    pools, bt = _mk2(512, lens, kv, d, seed=6, kernels=("cute",))
    pool = pools["cute"]
    tau = torch.full((h,), 0.1, device=DEV)
    cap = torch.full((h,), 0.5, device=DEV)
    kw = dict(sm_scale=d**-0.5, sparse=sparse, tau=tau, cap_tok=cap)
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse import cute_decode as CD

    compiled = []
    for t in (5, 2):
        q = torch.randn(t, h, d, device=DEV).to(torch.bfloat16)
        out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        req = torch.arange(t, device=DEV, dtype=torch.int32)
        kvl = torch.tensor(lens[:t], device=DEV, dtype=torch.int32)
        jqs_decode_attention(q, pool, bt[:t], req, kvl, output=out, **kw)
        eager = out.clone()
        graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            jqs_decode_attention(q, pool, bt[:t], req, kvl, output=out, **kw)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(graph):
            jqs_decode_attention(q, pool, bt[:t], req, kvl, output=out, **kw)
        out.zero_()
        graph.replay()
        assert torch.equal(out, eager)
        kvl.copy_(torch.tensor([n - 1 for n in lens[:t]], device=DEV, dtype=torch.int32))
        q.copy_(torch.randn(t, h, d, device=DEV).to(torch.bfloat16))
        graph.replay()
        ref = torch.empty_like(out)
        jqs_decode_attention(q, pool, bt[:t], req, kvl, output=ref, **kw)
        assert torch.equal(out, ref)
        compiled.append(len(CD._state().compiled))
    assert compiled[0] == compiled[1]  # the second batch size replays the kernels the first one compiled


def test_cute_request_index():
    """Decode rows read their block-table row through req_idx (mixed prefill + decode batches)."""
    h, kv, d = 24, 4, 256
    lens = [700, 3000, 129, 5000]
    pools, bt = _mk2(256, lens, kv, d, seed=7, kernels=("cute",))
    pool = pools["cute"]
    q = torch.randn(2, h, d, device=DEV).to(torch.bfloat16)
    kvl = torch.tensor(lens[2:], device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.1, device=DEV)
    cap = torch.full((h,), 0.5, device=DEV)
    for sparse in (False, True):
        o1 = torch.empty(2, h, d, device=DEV, dtype=torch.bfloat16)
        o2 = torch.empty_like(o1)
        jqs_decode_attention(q, pool, bt, torch.tensor([2, 3], device=DEV, dtype=torch.int32), kvl,
                             sm_scale=d**-0.5, output=o1, sparse=sparse, tau=tau, cap_tok=cap)
        jqs_decode_attention(q, pool, bt[2:].contiguous(), torch.arange(2, device=DEV, dtype=torch.int32), kvl,
                             sm_scale=d**-0.5, output=o2, sparse=sparse, tau=tau, cap_tok=cap)
        assert torch.equal(o1, o2)


def test_cute_pool_reused_at_the_same_address():
    """A pool freed and re-allocated at the same address for another head_dim (hybrid models, tests) must not reuse
    the launcher's cached pointer offsets (the K-scale / row-scale pointers are base + head_dim-dependent offsets)."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import JQSPool
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.params import jqs_row_bytes

    torch.manual_seed(8)
    slots, lens = 64, [1000, 3000]
    raw = torch.empty(slots * 2 * 4 * 128 * jqs_row_bytes(256), dtype=torch.uint8, device=DEV)
    for h, kv, d in ((16, 2, 256), (32, 2, 128)):          # same bytes, same base address, two geometries
        slot_bytes = 2 * kv * 128 * jqs_row_bytes(d)
        u8 = raw[: slots * slot_bytes].view(slots, slot_bytes)
        u8.random_(0, 256)
        pool = JQSPool(u8, u8.view(torch.float32), slot_bytes, kv, d, kernels="cute")
        bt = torch.randperm(slots, device=DEV)[:2 * 24].view(2, 24).to(torch.int32)
        for b, n in enumerate(lens):
            R.write_sequence(pool, bt[b], (torch.randn(n, kv, d, device=DEV) * 2).to(torch.bfloat16),
                             torch.randn(n, kv, d, device=DEV).to(torch.bfloat16))
        q = (torch.randn(2, h, d, device=DEV) * 2).to(torch.bfloat16)
        out = torch.empty_like(q)
        jqs_decode_attention(q, pool, bt, torch.arange(2, device=DEV, dtype=torch.int32),
                             torch.tensor(lens, device=DEV, dtype=torch.int32), sm_scale=d**-0.5, output=out,
                             sparse=False)
        qh = R.pack_dequant(q)
        for b, n in enumerate(lens):
            kh, vh = _hat(pool, bt[b], n)
            assert _rel(out[b], R.decode_dense(qh[b], kh, vh, d**-0.5)) < 1e-2, (d, b)


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("ranking", ["sub2", "sub4"])
def test_cute_two_level_ranking(h, kv, d, ranking):
    """The two-level ranking on the CuTe pool: the Triton sub-sampled scan on the chunk-ordered pool ranks, the CuTe
    scan with a block list (``scanlist``) gives the shortlist's exact statistics, the pick obeys the contract and
    equals the Triton pick on the same data; the output is the attention over the pick."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import union_budget

    lens = [1000, 4097, 20000]
    g = h // kv
    pools, bt = _mk2(512, lens, kv, d, seed=21)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    z, o = torch.zeros(h, device=DEV), torch.ones(h, device=DEV)
    sels, outs = {}, {}
    for fam in ("cute", "triton"):
        out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        _, sels[fam] = jqs_decode_attention(q, pools[fam], bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True,
                                            tau=z, cap_tok=o, union_frac=0.05, union_min=4, ranking=ranking,
                                            shortlist_factor=4.0, shortlist_min=0, return_selection=True)
        outs[fam] = out
    R.two_level_contract(sels["cute"], lens, kv, g, lambda nb: (union_budget(nb, 0, 0.05, 4), union_budget(nb, 0, 0.2, 16)))
    for b, n in enumerate(lens):
        for c in range(kv):
            k = int(sels["cute"]["cnt"][b, c])
            assert k == int(sels["triton"]["cnt"][b, c])
            a_, b_ = set(sels["cute"]["idx"][b, c, :k].tolist()), set(sels["triton"]["idx"][b, c, :k].tolist())
            assert len(a_ & b_) >= k - 1, (b, c, k, len(a_ & b_))  # one swap at a near-tie of the fp32 statistics
        kh, vh = _hat(pools["cute"], bt[b], n)
        own = torch.zeros(kv, (n + 127) // 128, dtype=torch.bool, device=DEV)
        for c in range(kv):
            own[c, sels["cute"]["idx"][b, c, :int(sels["cute"]["cnt"][b, c])].long()] = True
        assert _rel(outs["cute"][b], R.decode_blocks(R.pack_dequant(q)[b], kh, vh, d**-0.5, own)) < 1.5e-2


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_cute_two_level_adaptive_shortlist(h, kv, d):
    """The adaptive shortlist (``shortlist_omit``) on the CuTe pool under the tau / cap rule: the contract holds on
    the CuTe selection, the pick agrees with the Triton pick on the same data, the output is the attention over it."""
    lens = [1000, 4097, 20000]
    g = h // kv
    pools, bt = _mk2(512, lens, kv, d, seed=23)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.3, device=DEV)
    cap = torch.full((h,), 0.5, device=DEV)
    sels, outs = {}, {}
    for fam in ("cute", "triton"):
        out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        _, sels[fam] = jqs_decode_attention(q, pools[fam], bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True,
                                            tau=tau, cap_tok=cap, ranking="sub4", shortlist_omit=0.05,
                                            shortlist_min=16, return_selection=True)
        outs[fam] = out
    R.two_level_contract(sels["cute"], lens, kv, g, lambda nb: (None, None), adaptive=(0.05, 16))
    inter = union = 0
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        for c in range(kv):
            a_ = set(sels["cute"]["idx"][b, c, :int(sels["cute"]["cnt"][b, c])].tolist())
            b_ = set(sels["triton"]["idx"][b, c, :int(sels["triton"]["cnt"][b, c])].tolist())
            inter += len(a_ & b_)
            union += len(a_ | b_)
        kh, vh = _hat(pools["cute"], bt[b], n)
        own = torch.zeros(kv, nb, dtype=torch.bool, device=DEV)
        for c in range(kv):
            own[c, sels["cute"]["idx"][b, c, :int(sels["cute"]["cnt"][b, c])].long()] = True
        want = R.select_from_stats(sels["cute"]["bm"][b, :, :nb, :g].double(), sels["cute"]["bl"][b, :, :nb, :g].double(),
                                   n, tau, cap)
        assert torch.all(own | ~want)
        assert _rel(outs["cute"][b], R.decode_blocks(R.pack_dequant(q)[b], kh, vh, d**-0.5, own)) < 1e-2
    assert inter / union > 0.98, (inter, union)


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("shortlist", ["size", "adaptive"])
def test_cute_tail_correction(h, kv, d, shortlist):
    """The tail-mass correction on the CuTe pool (level 2 = the CuTe ``scanlist``): the corrected-rule contract holds
    on the CuTe pick, the pick agrees with the Triton pick on the same data, the output is the attention over it."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import union_budget

    lens = [102400, 20000, 4097]
    g = h // kv
    pools, bt = _mk2(512, lens, kv, d, seed=29)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.3, device=DEV)
    cap = torch.ones(h, device=DEV)
    if shortlist == "size":
        kw = dict(shortlist_frac=0.25, shortlist_min=128)
        budget_of = lambda nb: (None, union_budget(nb, 0, 0.25, 128))  # noqa: E731
        adaptive = None
    else:
        kw = dict(shortlist_omit=0.05, shortlist_min=128)
        budget_of = lambda nb: (None, None)  # noqa: E731
        adaptive = (0.05, 128)
    sels, outs = {}, {}
    for fam in ("cute", "triton"):
        out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        _, sels[fam] = jqs_decode_attention(q, pools[fam], bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True,
                                            tau=tau, cap_tok=cap, ranking="sub4", tail_mass="l1bottom",
                                            return_selection=True, **kw)
        outs[fam] = out
    R.two_level_contract(sels["cute"], lens, kv, g, budget_of, adaptive=adaptive, tail=(tau, cap))
    inter = union = 0
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        for c in range(kv):
            a_ = set(sels["cute"]["idx"][b, c, :int(sels["cute"]["cnt"][b, c])].tolist())
            b_ = set(sels["triton"]["idx"][b, c, :int(sels["triton"]["cnt"][b, c])].tolist())
            inter += len(a_ & b_)
            union += len(a_ | b_)
        kh, vh = _hat(pools["cute"], bt[b], n)
        own = torch.zeros(kv, nb, dtype=torch.bool, device=DEV)
        for c in range(kv):
            own[c, sels["cute"]["idx"][b, c, :int(sels["cute"]["cnt"][b, c])].long()] = True
        assert _rel(outs["cute"][b], R.decode_blocks(R.pack_dequant(q)[b], kh, vh, d**-0.5, own)) < 1e-2
    assert inter / union > 0.98, (inter, union)


@pytest.mark.parametrize("N", [32, 64, 128])
def test_cute_fixed_n_matches_triton(N):
    """The fixed budget through the two-level cen16 path (engine defaults: factor 4, floor 256) on the CuTe pool vs
    the Triton pool with the same data: the shortlists are identical (the same Triton level-1 kernel on the same
    summaries), the picks agree up to one swap per (row, KV head) at a near-tie of the two scans' fp32 statistics, the
    contract holds on the CuTe selection, the output is the attention over it."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.summary import unpack_summary_pages

    h, kv, d = 24, 4, 256
    lens = [1000, 20000, 40000]
    g = h // kv
    pools, bt = _mk2(1024, lens, kv, d, seed=31)
    for p in pools.values():
        _summarize(p, bt, lens, kv, d)
    assert torch.equal(unpack_summary_pages(pools["cute"].summ, d), unpack_summary_pages(pools["triton"].summ, d))
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    z, o = torch.zeros(h, device=DEV), torch.ones(h, device=DEV)
    sels, outs = {}, {}
    for fam in ("cute", "triton"):
        out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        _, sel = jqs_decode_attention(q, pools[fam], bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=z,
                                      cap_tok=o, union_blocks=N, ranking="cen16", shortlist_factor=4.0,
                                      shortlist_min=256, return_selection=True)
        sels[fam] = {k: v.clone() if torch.is_tensor(v) else v for k, v in sel.items()}  # the arena is reused
        outs[fam] = out
    shortlist = max(4 * N, 256)
    R.two_level_contract(sels["cute"], lens, kv, g, lambda nb: (min(N, nb), min(shortlist, nb)))
    assert torch.equal(sels["cute"]["cnt1"], sels["triton"]["cnt1"])
    for b, n in enumerate(lens):
        for c in range(kv):
            k1 = int(sels["cute"]["cnt1"][b, c])
            assert torch.equal(sels["cute"]["idx1"][b, c, :k1], sels["triton"]["idx1"][b, c, :k1]), (b, c)
            k = int(sels["cute"]["cnt"][b, c])
            assert k == int(sels["triton"]["cnt"][b, c]) == min(N, (n + 127) // 128)
            a_, b_ = set(sels["cute"]["idx"][b, c, :k].tolist()), set(sels["triton"]["idx"][b, c, :k].tolist())
            assert len(a_ & b_) >= k - 1, (b, c, k, len(a_ & b_))
        kh, vh = _hat(pools["cute"], bt[b], n)
        own = torch.zeros(kv, (n + 127) // 128, dtype=torch.bool, device=DEV)
        for c in range(kv):
            own[c, sels["cute"]["idx"][b, c, :int(sels["cute"]["cnt"][b, c])].long()] = True
        assert _rel(outs["cute"][b], R.decode_blocks(R.pack_dequant(q)[b], kh, vh, d**-0.5, own)) < 1.5e-2


def test_cute_cuda_graph_replay_fixed_two_level():
    """The fixed two-level path (cen16, N = 64, one fused Q pack) under CUDA graphs on the CuTe pool: graphs at two
    batch sizes replay == eager, also after new lengths and queries, from one compile."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse import cute_decode as CD

    h, kv, d = 16, 2, 256
    lens = [1000, 4097, 300, 40000, 129]
    pools, bt = _mk2(512, lens, kv, d, seed=37, kernels=("cute",))
    pool = pools["cute"]
    _summarize(pool, bt, lens, kv, d)
    z, o = torch.zeros(h, device=DEV), torch.ones(h, device=DEV)
    kw = dict(sm_scale=d**-0.5, sparse=True, tau=z, cap_tok=o, union_blocks=64, ranking="cen16", shortlist_min=256)
    compiled = []
    for t in (5, 2):
        q = torch.randn(t, h, d, device=DEV).to(torch.bfloat16)
        out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        req = torch.arange(t, device=DEV, dtype=torch.int32)
        kvl = torch.tensor(lens[:t], device=DEV, dtype=torch.int32)
        jqs_decode_attention(q, pool, bt[:t], req, kvl, output=out, **kw)
        eager = out.clone()
        graph = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            jqs_decode_attention(q, pool, bt[:t], req, kvl, output=out, **kw)
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(graph):
            jqs_decode_attention(q, pool, bt[:t], req, kvl, output=out, **kw)
        out.zero_()
        graph.replay()
        assert torch.equal(out, eager)
        kvl.copy_(torch.tensor([n - 1 for n in lens[:t]], device=DEV, dtype=torch.int32))
        q.copy_(torch.randn(t, h, d, device=DEV).to(torch.bfloat16))
        graph.replay()
        ref = torch.empty_like(out)
        jqs_decode_attention(q, pool, bt[:t], req, kvl, output=ref, **kw)
        assert torch.equal(out, ref)
        compiled.append(len(CD._state().compiled))
    assert compiled[0] == compiled[1]
