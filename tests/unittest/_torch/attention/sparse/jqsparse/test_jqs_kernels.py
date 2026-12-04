# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse Triton kernels vs the plain-PyTorch definition (``jqsparse/reference.py``)."""

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs a Blackwell GPU (cvt.rn.f16x2.e2m1x2)")

from tensorrt_llm._torch.attention.backends.sparse.jqsparse import quant as Q  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.jqsparse import reference as R  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.jqsparse import kernels as K  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import (  # noqa: E402
    JQSFmhaPlan, jqs_decode_attention, jqs_pack_rows, jqs_prefill_attention, jqs_prefill_attention_fmha)
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import select_blocks, union_budget  # noqa: E402

DEV = "cuda"
GEOMS = [(24, 4, 256), (16, 2, 256), (32, 2, 128)]  # Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron-3


def _pack_equal(x):
    n, h, d = x.shape
    codes = torch.empty((n, h, d // 2), dtype=torch.uint8, device=DEV)
    sc = torch.empty((n, h, d // 16), dtype=torch.uint8, device=DEV)
    gs = torch.empty((n, h), dtype=torch.float32, device=DEV)
    jqs_pack_rows(x, codes, sc, gs)
    rc, rs, rg = Q.nvfp4_pack_reference(x)
    return (torch.equal(codes, rc), torch.equal(sc, rs.view(torch.uint8)), torch.equal(gs, rg.squeeze(-1)))


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("dist", ["normal", "heavy", "tiny", "wide"])
def test_pack_bit_exact(d, dist):
    torch.manual_seed(1)
    n, h = 1537, 3
    x = torch.randn(n, h, d, device=DEV)
    if dist == "heavy":
        x = x * torch.exp(torch.randn(n, h, 1, device=DEV) * 3) * torch.exp(torch.randn(n, h, d, device=DEV))
    elif dist == "tiny":
        x = x * 1e-30
    elif dist == "wide":
        x = x * torch.exp(torch.randn(n, h, d, device=DEV) * 6)
    x = x.to(torch.bfloat16)
    x[0] = 0  # all-zero rows
    x[1, :, :16] = 0  # a zero block
    assert _pack_equal(x) == (True, True, True)
    assert _pack_equal(x.to(torch.float16).clamp(-6e4, 6e4)) == (True, True, True)


def test_pack_exact_ties():
    """Rows whose scaled values hit every E2M1 midpoint exactly (round-half-to-even)."""
    d = 128
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0], device=DEV)
    # a block amax of 6 * s_b * s_g with s_b = 1 needs amax = 6 * s_g, i.e. s_g = amax/2688 -> x in units of 448/6
    base = mids.repeat(d // 8) * (448.0 / 6.0)
    rows = torch.stack([base, -base, base * 2, base * 0.5, base.roll(3)]).view(5, 1, d)
    assert _pack_equal(rows.to(torch.bfloat16)) == (True, True, True)
    assert _pack_equal(rows) == (True, True, True)


def _mk(pool_slots, lens, kv, d, seed=0):
    """Random K/V for ``len(lens)`` sequences stored in a shuffled paged pool."""
    torch.manual_seed(seed)
    maxb = max((n + 127) // 128 for n in lens) + 1
    pool = R.build_paged_pool(pool_slots, kv, d, DEV)
    perm = torch.randperm(pool_slots, device=DEV)[:len(lens) * maxb].view(len(lens), maxb).to(torch.int32)
    ks, vs = [], []
    for b, n in enumerate(lens):
        k = (torch.randn(n, kv, d, device=DEV) * 2).to(torch.bfloat16)
        v = torch.randn(n, kv, d, device=DEV).to(torch.bfloat16)
        R.write_sequence(pool, perm[b], k, v)
        ks.append(k)
        vs.append(v)
    return pool, perm, ks, vs


def _hat(pool, bt_row, n):
    kc, ksc, kgs = R.read_sequence(pool, bt_row, n, 0)
    vc, vsc, vgs = R.read_sequence(pool, bt_row, n, 1)
    return R.dequant(kc, ksc, kgs), R.dequant(vc, vsc, vgs)


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_store_roundtrip(h, kv, d):
    pool, bt, ks, vs = _mk(64, [300, 128, 1], kv, d)
    for b, (k, v) in enumerate(zip(ks, vs)):
        n = k.shape[0]
        kc, ksc, kgs = R.read_sequence(pool, bt[b], n, 0)
        rc, rs, rg = Q.nvfp4_pack_reference(k.transpose(0, 1))
        assert torch.equal(kc, rc) and torch.equal(ksc.view(torch.uint8), rs.view(torch.uint8))
        assert torch.equal(kgs, rg.squeeze(-1))
        vc, _, _ = R.read_sequence(pool, bt[b], n, 1)
        assert torch.equal(vc, Q.nvfp4_pack_reference(v.transpose(0, 1))[0])


def _q_hat(q):
    return R.pack_dequant(q)


def _rel(a, b):
    return ((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-30)).item()


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_dense_decode(h, kv, d):
    lens = [1, 127, 128, 129, 1000, 4097]
    pool, bt, _, _ = _mk(256, lens, kv, d, seed=2)
    t = len(lens)
    q = torch.randn(t, h, d, device=DEV).to(torch.bfloat16)
    out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=False)
    qh = _q_hat(q)
    for b, n in enumerate(lens):
        kh, vh = _hat(pool, bt[b], n)
        ref = R.decode_dense(qh[b], kh, vh, d**-0.5)
        assert _rel(out[b], ref) < 1.5e-2, (b, n, _rel(out[b], ref))


def _sparse_run(h, kv, d, lens, tau_v, cap_v, union_blocks=0, seed=3, union_frac=0.0, union_min=0, slots=512):
    pool, bt, _, _ = _mk(slots, lens, kv, d, seed=seed)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), tau_v, device=DEV)
    cap = torch.full((h,), cap_v, device=DEV)
    _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=tau,
                                  cap_tok=cap, union_blocks=union_blocks, union_frac=union_frac,
                                  union_min=union_min, return_selection=True)
    return pool, bt, q, out, sel, tau, cap, kvl


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_scan_stats_and_selection(h, kv, d):
    lens = [129, 1000, 4097, 9000]
    pool, bt, q, out, sel, tau, cap, kvl = _sparse_run(h, kv, d, lens, 0.2, 1.0)
    qh = _q_hat(q)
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
        assert (mass_ref - mass_k).abs().max().item() < 2e-3
        # selection == the rule on the kernel's OWN statistics (sort instead of bisection)
        own = torch.zeros(kv, nb, dtype=torch.bool, device=DEV)
        cnt = sel["cnt"][b].tolist()
        for c in range(kv):
            ids = sel["idx"][b, c, :cnt[c]].long()
            assert torch.all(ids[1:] > ids[:-1])  # ascending, unique
            own[c, ids] = True
        want = R.select_from_stats(km, kl, n, tau, cap)
        assert torch.all(own | ~want), "bisection must return a superset of the exact rule"
        assert (own & ~want).sum().item() <= max(1, int(0.02 * own.sum().item()))
        # output == attention over the kernel's own selection
        ref = R.decode_blocks(qh[b], kh, vh, d**-0.5, own)
        assert _rel(out[b], ref) < 1.5e-2


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_select_split_equals_fused(h, kv, d):
    lens = [1000, 4097, 129]
    pool, bt, q, out, sel, tau, cap, kvl = _sparse_run(h, kv, d, lens, 0.3, 0.2)
    t = len(lens)
    maxb = bt.shape[1]
    nq = sel["nq"]
    idx2 = torch.zeros_like(sel["idx"])
    cnt2 = torch.zeros_like(sel["cnt"])
    theta = torch.empty(t * h, device=DEV)
    select_blocks(sel["bm"], sel["bl"], tau, cap, kvl, hkv=kv, n_rep=h // kv, n_q=nq, num_splits=maxb,
                  max_blocks=maxb, blk_idx=idx2, blk_cnt=cnt2, theta=theta, fused=True)
    assert torch.equal(cnt2, sel["cnt"])
    for b in range(t):
        for c in range(kv):
            n = int(cnt2[b, c])
            assert torch.equal(idx2[b, c, :n], sel["idx"][b, c, :n])


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_tau_zero_is_dense_and_union_blocks(h, kv, d):
    lens = [1000, 4097]
    pool, bt, q, out, sel, _, _, kvl = _sparse_run(h, kv, d, lens, 0.0, 1.0)
    dense = torch.empty_like(out)
    req = torch.arange(len(lens), device=DEV, dtype=torch.int32)
    jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=dense, sparse=False)
    for b, n in enumerate(lens):
        assert sel["cnt"][b].tolist() == [(n + 127) // 128] * kv
    assert _rel(out, dense) < 2e-3
    # fixed budget: exactly min(N, nb) blocks, the current block among them
    for nfix in (1, 5, 64):
        _, _, _, _, s2, _, _, _ = _sparse_run(h, kv, d, lens, 0.0, 1.0, union_blocks=nfix)
        for b, n in enumerate(lens):
            nb = (n + 127) // 128
            assert s2["cnt"][b].tolist() == [min(nfix, nb)] * kv
            for c in range(kv):
                assert (n - 1) // 128 in s2["idx"][b, c, :min(nfix, nb)].tolist()


def _group_max_mass(sel, b, nb, g, cur):
    """``max_r P_b`` per KV head from the kernel's own scan statistics, the current block set to 2 (forced)."""
    km = sel["bm"][b, :, :nb, :g].double()
    kl = sel["bl"][b, :, :nb, :g].double()
    w = torch.exp2(km - km.amax(1, keepdim=True)) * kl
    umass = (w / w.sum(1, keepdim=True)).amax(-1)
    umass[:, cur] = 2.0
    return umass


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_union_blocks_keep_the_top_n(h, kv, d):
    # the fixed budget keeps the min(N, nb) blocks of largest group-max mass (the current block counted in): no
    # dropped block outranks a kept one beyond the bisection's resolution (3 / 2^16), and budgets nest
    lens = [1000, 4097, 9000]
    g = h // kv
    kept = {}
    for nfix in (1, 5, 16, 17, 32):
        _, _, _, _, sel, _, _, _ = _sparse_run(h, kv, d, lens, 0.0, 1.0, union_blocks=nfix)
        for b, n in enumerate(lens):
            nb = (n + 127) // 128
            umass = _group_max_mass(sel, b, nb, g, (n - 1) // 128)
            for c in range(kv):
                k = int(sel["cnt"][b, c])
                assert k == min(nfix, nb)
                own = torch.zeros(nb, dtype=torch.bool, device=DEV)
                own[sel["idx"][b, c, :k].long()] = True
                kept[nfix, b, c] = own
                if k < nb:
                    assert umass[c][own].min() >= umass[c][~own].max() - 1e-4, (nfix, n, c)
    for b in range(len(lens)):
        for c in range(kv):
            assert torch.all(kept[17, b, c] | ~kept[16, b, c])  # sel(16) within sel(17)


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("frac,nmin", [(0.05, 4), (0.25, 0)])
def test_union_frac_keeps_a_fraction_of_the_live_blocks(h, kv, d, frac, nmin):
    # the proportional budget: exactly min(max(nmin, ceil(frac * nb)), nb) blocks per request and KV head (the
    # kernel's fp32 arithmetic == union_budget), the current block among them, ranked like the fixed budget
    lens = [1000, 4097, 9000, 20000]
    g = h // kv
    # the pool needs len(lens) x (max blocks + 1) slots (_mk): 4 x 158 here
    _, _, _, _, sel, _, _, _ = _sparse_run(h, kv, d, lens, 0.0, 1.0, union_frac=frac, union_min=nmin, slots=1024)
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        want = union_budget(nb, union_frac=frac, union_min=nmin)
        assert want == min(max(nmin, math.ceil(frac * nb - 1e-4), 1), nb)
        umass = _group_max_mass(sel, b, nb, g, (n - 1) // 128)
        for c in range(kv):
            k = int(sel["cnt"][b, c])
            assert k == want, (n, c, k, want)
            ids = sel["idx"][b, c, :k].long()
            assert torch.all(ids[1:] > ids[:-1]) and (n - 1) // 128 in ids.tolist()
            own = torch.zeros(nb, dtype=torch.bool, device=DEV)
            own[ids] = True
            if k < nb:
                assert umass[c][own].min() >= umass[c][~own].max() - 1e-4, (frac, n, c)


def _two_level_run(h, kv, d, lens, ranking, seed=5, slots=1024, **kw):
    """One two-level decode on a fresh random pool: (pool, bt, q, out, sel)."""
    pool, bt, _, _ = _mk(slots, lens, kv, d, seed=seed)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    kw.setdefault("tau", torch.zeros(h, device=DEV))
    kw.setdefault("cap_tok", torch.ones(h, device=DEV))
    kw.setdefault("shortlist_min", 0)
    _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, ranking=ranking,
                                  return_selection=True, **kw)
    return pool, bt, q, out, sel


def _own_sets(sel, b, kv, nb):
    own = torch.zeros(kv, nb, dtype=torch.bool, device=DEV)
    for c in range(kv):
        own[c, sel["idx"][b, c, :int(sel["cnt"][b, c])].long()] = True
    return own


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("ranking", ["sub2", "sub4", "sub8"])
def test_two_level_static_budgets(h, kv, d, ranking):
    """Two-level ranking with a fixed and with a proportional budget: the shortlist is factor x budget of the blocks
    ranked by the sub-sampled scan, the final pick is the exact rule on the exact statistics of the shortlist, and
    the output is the attention over the pick."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import union_budget

    lens = [1000, 4097, 20000]
    g = h // kv
    cases = [(dict(union_blocks=16, shortlist_factor=4.0), lambda nb: (min(16, nb), min(64, nb))),
             (dict(union_frac=0.05, union_min=4, shortlist_factor=4.0),
              lambda nb: (union_budget(nb, 0, 0.05, 4), union_budget(nb, 0, 0.2, 16)))]
    for kw, budget_of in cases:
        pool, bt, q, out, sel = _two_level_run(h, kv, d, lens, ranking, **kw)
        R.two_level_contract(sel, lens, kv, g, budget_of)
        qh = _q_hat(q)
        for b, n in enumerate(lens):
            kh, vh = _hat(pool, bt[b], n)
            own = _own_sets(sel, b, kv, (n + 127) // 128)
            assert _rel(out[b], R.decode_blocks(qh[b], kh, vh, d**-0.5, own)) < 1.5e-2


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_two_level_tau_rule(h, kv, d):
    """Two-level ranking under the tau / cap rule: shortlist = shortlist_frac of the live blocks (floor 1), the
    selection is a superset of the exact rule on the shortlist's exact statistics (blocks outside it have zero
    mass), and the output is the attention over the selection."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import union_budget

    lens = [1000, 4097, 20000]
    g = h // kv
    tau = torch.full((h,), 0.3, device=DEV)
    cap = torch.full((h,), 0.5, device=DEV)
    pool, bt, q, out, sel = _two_level_run(h, kv, d, lens, "sub4", tau=tau, cap_tok=cap, shortlist_frac=0.25)
    R.two_level_contract(sel, lens, kv, g, lambda nb: (None, union_budget(nb, 0, 0.25, 1)))
    qh = _q_hat(q)
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        own = _own_sets(sel, b, kv, nb)
        want = R.select_from_stats(sel["bm"][b, :, :nb, :g].double(), sel["bl"][b, :, :nb, :g].double(), n, tau, cap)
        assert torch.all(own | ~want), "the tau rule on the shortlist's statistics must be a subset of the selection"
        kh, vh = _hat(pool, bt[b], n)
        assert _rel(out[b], R.decode_blocks(qh[b], kh, vh, d**-0.5, own)) < 1.5e-2


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_two_level_recovers_the_exact_pick_on_peaked_data(h, kv, d):
    """With clearly peaked attention (six planted blocks holding most of the mass) every sub-sampled ranking's 4x
    shortlist contains them, so the two-level pick of 7 blocks (the six + the current block) equals the exact
    single-level pick. (A larger budget would add blocks chosen among near-equal random ones, where the exact and
    the sub-sampled rankings legitimately differ.)"""
    lens = [4097, 20000]
    g = h // kv
    torch.manual_seed(9)
    pool, bt, _, _ = _mk(1024, lens, kv, d, seed=9)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    # plant strong keys: per KV group, 6 blocks (never the current one) get every key equal to the query of one of
    # the group's heads, so that head's mass on its block dwarfs every random block for any ranking that reads
    # the block's keys (all 128 are the same key, so the sub-sampled scan sees exactly what the full scan sees)
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        kh, vh = _hat(pool, bt[b], n)
        k = kh.clone().to(torch.bfloat16).permute(1, 0, 2).contiguous()  # [S, KV, D]
        v = vh.clone().to(torch.bfloat16).permute(1, 0, 2).contiguous()
        for c in range(kv):
            for i, blk in enumerate(torch.randperm(nb - 1)[:6].tolist()):
                rows = slice(blk * 128, blk * 128 + 128)
                k[rows, c] = q[b, c * g + i]
        R.write_sequence(pool, bt[b], k, v)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    z, o = torch.zeros(h, device=DEV), torch.ones(h, device=DEV)
    picks = {}
    for ranking in ("exact", "sub2", "sub4", "sub8"):
        out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=z,
                                      cap_tok=o, union_blocks=7, ranking=ranking, shortlist_factor=4.0,
                                      shortlist_min=0, return_selection=True)
        picks[ranking] = [[sorted(sel["idx"][b, c, :int(sel["cnt"][b, c])].tolist()) for c in range(kv)]
                          for b in range(t)]
    for ranking in ("sub2", "sub4", "sub8"):
        assert picks[ranking] == picks["exact"], ranking


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_select_min_blocks_floor(h, kv, d):
    """``select_blocks(min_blocks=N)`` under the tau / cap rule: the rule's union plus the top ``min(N, nb)`` blocks
    by group-max mass (current block first); ``0`` is bit-identical to the plain rule; the fused form agrees."""
    lens = [1000, 4097, 20000, 129]
    pool, bt, q, out, sel, tau, cap, kvl = _sparse_run(h, kv, d, lens, 0.3, 1.0, slots=768)
    t = len(lens)
    maxb = bt.shape[1]
    nq = sel["nq"]
    g = h // kv

    def run(nmin, fused=False):
        idx2 = torch.zeros_like(sel["idx"])
        cnt2 = torch.zeros_like(sel["cnt"])
        theta = torch.empty(t * h, device=DEV)
        select_blocks(sel["bm"], sel["bl"], tau, cap, kvl, hkv=kv, n_rep=g, n_q=nq, num_splits=maxb,
                      max_blocks=maxb, blk_idx=idx2, blk_cnt=cnt2, theta=theta, fused=fused, min_blocks=nmin)
        return idx2, cnt2

    idx0, cnt0 = run(0)
    assert torch.equal(cnt0, sel["cnt"])
    for b in range(t):
        for c in range(kv):
            n = int(cnt0[b, c])
            assert torch.equal(idx0[b, c, :n], sel["idx"][b, c, :n])
    for nmin in (8, 40, 4096):
        idxf, cntf = run(nmin)
        idxz, cntz = run(nmin, fused=True)
        assert torch.equal(cntf, cntz)
        for b, n in enumerate(lens):
            nb = (n + 127) // 128
            cur = (n - 1) // 128
            for c in range(kv):
                k = int(cntf[b, c])
                assert torch.equal(idxf[b, c, :k], idxz[b, c, :k])
                assert k >= min(nmin, nb)
                ids = idxf[b, c, :k].long()
                assert torch.all(ids[1:] > ids[:-1])
                have = torch.zeros(nb, dtype=torch.bool, device=DEV)
                have[ids] = True
                base = torch.zeros(nb, dtype=torch.bool, device=DEV)
                base[idx0[b, c, :int(cnt0[b, c])].long()] = True
                assert torch.all(have | ~base), "the floor never removes a block of the rule's union"
                km = sel["bm"][b, c, :nb, :g].double()
                kl = sel["bl"][b, c, :nb, :g].double()
                w = torch.exp2(km - km.amax(0, keepdim=True)) * kl
                um = (w / w.sum(0, keepdim=True)).amax(1)
                um[cur] = 2.0
                top = torch.zeros(nb, dtype=torch.bool, device=DEV)
                top[um.argsort(descending=True, stable=True)[:min(nmin, nb)]] = True
                thr = um[top].min()
                missing = top & ~have
                extra = have & ~(base | top)
                if missing.any():  # only inside the bisection's band at the floor's threshold
                    assert um[missing].max() <= thr + 1e-4, (nmin, b, c)
                if extra.any():
                    assert um[extra].min() >= thr - 1e-4, (nmin, b, c)


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("omit,floor", [(0.05, 0), (0.05, 128), (0.2, 0), (0.2, 16)])
def test_two_level_adaptive_shortlist(h, kv, d, omit, floor):
    """The ADAPTIVE shortlist under the tau / cap rule (``shortlist_omit``): the level-1 statistics through the tau
    rule with ``omit`` as every head's allowance, the top ``floor`` blocks by group-max level-1 mass, the current
    block; the final pick is a superset of the exact rule on the shortlist's exact statistics and the output is the
    attention over it."""
    lens = [1000, 4097, 20000]
    g = h // kv
    tau = torch.full((h,), 0.3, device=DEV)
    cap = torch.full((h,), 0.5, device=DEV)
    pool, bt, q, out, sel = _two_level_run(h, kv, d, lens, "sub4", tau=tau, cap_tok=cap, shortlist_omit=omit,
                                           shortlist_min=floor)
    R.two_level_contract(sel, lens, kv, g, lambda nb: (None, None), adaptive=(omit, floor))
    qh = _q_hat(q)
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        own = _own_sets(sel, b, kv, nb)
        want = R.select_from_stats(sel["bm"][b, :, :nb, :g].double(), sel["bl"][b, :, :nb, :g].double(), n, tau, cap)
        assert torch.all(own | ~want), "the tau rule on the shortlist's statistics must be a subset of the selection"
        kh, vh = _hat(pool, bt[b], n)
        assert _rel(out[b], R.decode_blocks(qh[b], kh, vh, d**-0.5, own)) < 1.5e-2
        # the rule's meaning: per query head the shortlist holds at least 1 - omit of the level-1 mass
        for c in range(kv):
            listed = torch.zeros(nb, dtype=torch.bool, device=DEV)
            listed[sel["idx1"][b, c, :int(sel["cnt1"][b, c])].long()] = True
            m1 = sel["bm1"][b, c, :nb, :g].double()
            l1 = sel["bl1"][b, c, :nb, :g].double()
            w = torch.exp2(m1 - m1.amax(0, keepdim=True)) * l1
            P1 = w / w.sum(0, keepdim=True)
            assert float(P1[listed].sum(0).min()) >= 1.0 - omit - 1e-3, (b, c)


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_adaptive_shortlist_recovers_the_exact_tau_pick(h, kv, d):
    """Where the size rule truncates, the adaptive shortlist does not. One request of 400 blocks per KV head: 200
    STRONG blocks (every key = one head's query, round-robin over the group, scaled by 1 - 0.002 i / 200 so that
    the masses are distinct but within ~30%) and 200 WEAK blocks (every key = -0.5 x the group's summed query:
    ~2^-100 of any head's mass). At tau 0.25 every head keeps ~75% of its own strong blocks, so the exact union is
    ~150 blocks -- more than 25% of the blocks and more than the 128 floor. The size-rule shortlist (25%, floor 128)
    cuts the pick to 128; the adaptive shortlist holds every strong block and the two-level pick EQUALS the exact
    single-level pick (the excluded mass underflows, so the level-2 statistics normalise identically)."""
    g = h // kv
    nb = 400
    n = nb * 128
    pool, bt, _, _ = _mk(nb + 16, [n], kv, d, seed=13)
    torch.manual_seed(13)
    q = (torch.randn(1, h, d, device=DEV) * 3).to(torch.bfloat16)
    kh, vh = _hat(pool, bt[0], n)
    k = kh.to(torch.bfloat16).permute(1, 0, 2).contiguous()  # [S, KV, D]
    v = vh.to(torch.bfloat16).permute(1, 0, 2).contiguous()
    strong = list(range(0, nb - 1, 2))  # even blocks: 200 of them, never the current (odd) block
    for c in range(kv):
        qsum = q[0, c * g:(c + 1) * g].float().sum(0)
        weak = (-0.5 * qsum).to(torch.bfloat16)
        for blk in range(nb):
            k[blk * 128:(blk + 1) * 128, c] = weak
        for i, blk in enumerate(strong):
            k[blk * 128:(blk + 1) * 128, c] = (q[0, c * g + i % g].float() * (1.0 - 0.002 * i / len(strong))).to(
                torch.bfloat16)
    R.write_sequence(pool, bt[0], k, v)
    req = torch.zeros(1, device=DEV, dtype=torch.int32)
    kvl = torch.tensor([n], device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.25, device=DEV)
    cap = torch.ones(h, device=DEV)

    def pick(**kw):
        out = torch.empty(1, h, d, device=DEV, dtype=torch.bfloat16)
        _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=tau,
                                      cap_tok=cap, return_selection=True, **kw)
        return [sorted(sel["idx"][0, c, :int(sel["cnt"][0, c])].tolist()) for c in range(kv)], sel

    exact, _ = pick()
    for c in range(kv):
        assert 128 < len(exact[c]) < nb, (c, len(exact[c]))  # the setting: a tau set beyond the floor and the 25%
        assert set(exact[c]) <= set(strong) | {nb - 1}
    old, _ = pick(ranking="sub4", shortlist_frac=0.25, shortlist_min=128)
    for c in range(kv):
        assert len(old[c]) <= 128 < len(exact[c]), (c, len(old[c]), len(exact[c]))  # the size rule truncates
    new, sel = pick(ranking="sub4", shortlist_omit=0.02, shortlist_min=128)
    R.two_level_contract(sel, [n], kv, g, lambda nb_: (None, None), adaptive=(0.02, 128))
    for c in range(kv):
        assert new[c] == exact[c], (c, len(new[c]), len(exact[c]))


def _plant_tail_case(h, kv, d, nb=800, seed=17, qscale=3.0, cur_heavy=False):
    """A request of ``nb`` blocks whose mass has a STRONG part and a TAIL, per KV head. Every informative key is an
    EXACT copy of one head's query (identical packed values: its logit is |q_hat|^2, free of quantisation drift),
    so a block's mass for a head is its COUNT of that head's keys. 96 strong blocks (the even ids below 192): block
    i holds 128 - 4 (i // g) keys of head i mod g (128, 124, ... -- distinct masses), the rest noise keys of ~zero
    mass; the other blocks are MEDIUM: 4 keys of head (id mod g) plus noise, ~20% of every head's mass in all. Keys
    of a head sit at the front of the block in multiples of 4, so the sub4 scan samples exactly a quarter of them:
    the level-1 mass is exactly a quarter of the exact one for every block. The current block (nb - 1) is a medium
    one (``cur_heavy``: it holds 128 / g keys of every head instead -- heavy for every head). ``qscale`` sets the
    logit scale (|q|^2 / sqrt(d) ~ 16 qscale^2 nats). Returns (pool, bt, q, req, kvl, strong ids)."""
    g = h // kv
    n = nb * 128
    pool, bt, _, _ = _mk(nb + 16, [n], kv, d, seed=seed)
    torch.manual_seed(seed)
    q = (torch.randn(1, h, d, device=DEV) * qscale).to(torch.bfloat16)
    kh, vh = _hat(pool, bt[0], n)
    k = torch.empty(nb, 128, kv, d, device=DEV, dtype=torch.bfloat16)
    v = vh.to(torch.bfloat16).permute(1, 0, 2).contiguous()
    strong = list(range(0, 192, 2))
    heads = torch.arange(nb, device=DEV) % g
    pos = torch.arange(128, device=DEV)
    for c in range(kv):
        qg = q[0, c * g:(c + 1) * g]  # [g, D] bf16: the keys are these rows themselves
        k[:, :, c] = (-0.5 * qg.float().sum(0)).to(torch.bfloat16)  # noise keys: logit ~ -|q|^2 / (2 sqrt(d))
        k[:, :4, c] = qg[heads][:, None, :]  # medium: 4 keys of head (id mod g)
        for i, blk in enumerate(strong):
            m_i = 128 - 4 * (i // g)
            k[blk, :, c] = torch.where((pos < m_i)[:, None], qg[i % g][None, :], k[blk, :, c])
        if cur_heavy:
            k[nb - 1, :, c] = qg[pos % g]
    R.write_sequence(pool, bt[0], k.view(n, kv, d), v)
    req = torch.zeros(1, device=DEV, dtype=torch.int32)
    kvl = torch.tensor([n], device=DEV, dtype=torch.int32)
    return pool, bt, q, req, kvl, strong


def _picks(sel, kv, b=0):
    return [sorted(sel["idx"][b, c, :int(sel["cnt"][b, c])].tolist()) for c in range(kv)]


def _snap(sel):
    """A selection dict's tensors are the persistent arena's scratch: the next decode overwrites them. Copy."""
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sel.items()}


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("shortlist", ["size", "adaptive"])
def test_tail_correction_matches_emulation(h, kv, d, shortlist):
    """The tail-mass correction (``tail_mass="l1bottom"``) on random data, ~800 / 157 / 33 blocks, with the size-rule
    shortlist (25%, floor 128) and with the adaptive one: the kernel's pick is the float64 emulation of the corrected
    rule on the kernel's own statistics (ties within 1e-4 of the thresholds), a superset of the uncorrected rule, and
    the output is the attention over it."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import union_budget

    lens = [102400, 20000, 4097]
    g = h // kv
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
    pool, bt, q, out, sel = _two_level_run(h, kv, d, lens, "sub4", slots=2600, tau=tau, cap_tok=cap,
                                           tail_mass="l1bottom", **kw)
    R.two_level_contract(sel, lens, kv, g, budget_of, adaptive=adaptive, tail=(tau, cap))
    qh = _q_hat(q)
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        own = _own_sets(sel, b, kv, nb)
        want = R.select_from_stats(sel["bm"][b, :, :nb, :g].double(), sel["bl"][b, :, :nb, :g].double(), n, tau, cap)
        assert torch.all(own | ~want), "the corrected rule keeps at least the uncorrected rule's blocks"
        kh, vh = _hat(pool, bt[b], n)
        assert _rel(out[b], R.decode_blocks(qh[b], kh, vh, d**-0.5, own)) < 1.5e-2


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_tail_correction_recovers_the_exact_tau_pick(h, kv, d):
    """THE PROPERTY: with a shortlist that holds the exact pick and level-1 statistics that are a fixed multiple of
    the exact ones (the planted data: the sub4 scan sees a quarter of every head's keys of every block, so w1 = w / 4
    and the estimator's ratio is exactly 4), the corrected two-level pick EQUALS the exact single-level pick, while
    the uncorrected rule -- normalising over the shortlist alone, ~85% of the mass -- picks strictly fewer. The
    same through ``select_blocks`` with the EXACT statistics as level 1 (ratio 1, outside = the true tail)."""
    g = h // kv
    nb = 800
    pool, bt, q, req, kvl, strong = _plant_tail_case(h, kv, d, nb)
    tau = torch.full((h,), 0.4, device=DEV)
    cap = torch.ones(h, device=DEV)

    def run(**kw):
        out = torch.empty(1, h, d, device=DEV, dtype=torch.bfloat16)
        _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=tau,
                                      cap_tok=cap, return_selection=True, **kw)
        return _snap(sel)

    exact = run()
    ex = _picks(exact, kv)
    for c in range(kv):
        assert 40 < len(ex[c]) < 96, (c, len(ex[c]))  # the heaviest ~3/4 of every head's strong blocks, united
        assert set(ex[c]) <= set(strong) | {nb - 1}
    size = dict(ranking="sub4", shortlist_frac=0.25, shortlist_min=128)
    none = run(tail_mass="none", **size)
    corr = run(tail_mass="l1bottom", **size)
    R.two_level_contract(corr, [nb * 128], kv, g, lambda nb_: (None, 200), tail=(tau, cap))
    no, co = _picks(none, kv), _picks(corr, kv)
    for c in range(kv):
        assert set(ex[c]) <= set(corr["idx1"][0, c, :int(corr["cnt1"][0, c])].tolist()), c  # shortlist holds it
        assert len(no[c]) < len(ex[c]), (c, len(no[c]), len(ex[c]))  # the uncorrected rule stops early
        assert co[c] == ex[c], (c, len(co[c]), len(ex[c]))
    # select_blocks with the exact statistics as level 1: the shortlist's statistics from the exact ones
    maxb, nq = bt.shape[1], exact["nq"]
    listed = torch.zeros(1, kv, maxb, 1, dtype=torch.bool, device=DEV)
    for c in range(kv):
        listed[0, c, corr["idx1"][0, c, :int(corr["cnt1"][0, c])].long()] = True
    bm2 = torch.where(listed, exact["bm"], torch.tensor(-3.0e38, device=DEV))
    bl2 = torch.where(listed, exact["bl"], torch.tensor(0.0, device=DEV))
    for tail_on, want in ((True, ex), (False, no)):
        idx2 = torch.zeros_like(exact["idx"])
        cnt2 = torch.zeros_like(exact["cnt"])
        theta = torch.empty(h, device=DEV)
        select_blocks(bm2, bl2, tau, cap, kvl, hkv=kv, n_rep=g, n_q=nq, num_splits=maxb, max_blocks=maxb,
                      blk_idx=idx2, blk_cnt=cnt2, theta=theta, pm1=exact["bm"], pl1=exact["bl"], tail_mass=tail_on)
        got = [sorted(idx2[0, c, :int(cnt2[0, c])].tolist()) for c in range(kv)]
        if tail_on:
            assert got == ex, [(len(a), len(b)) for a, b in zip(got, ex)]
        else:
            assert all(len(a) < len(b) for a, b in zip(got, ex))
    with pytest.raises(NotImplementedError):
        select_blocks(bm2, bl2, tau, cap, kvl, hkv=kv, n_rep=g, n_q=nq, num_splits=maxb, max_blocks=maxb,
                      blk_idx=torch.zeros_like(exact["idx"]), blk_cnt=torch.zeros_like(exact["cnt"]),
                      theta=torch.empty(h, device=DEV), pm1=exact["bm"], pl1=exact["bl"], tail_mass=True, fused=True)


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_tail_ratio_ignores_the_current_block(h, kv, d):
    """The served engine summarises a block when it completes, so the CURRENT block's level-1 score is 0 (l1 = 1)
    while its exact mass is among the row's largest. Inside the ratio's bottom half that pair (large exact mass over
    a vanishing level-1 mass) inflates the tail estimate by orders of magnitude; the ratio therefore excludes the
    current block. Count-coded data at a realistic logit scale (|q|^2 / sqrt(d) ~ 16 nats, so a score of 0 is
    inside fp32's range and lands in the bottom half), the current block heavy for every head; level 1 = the exact
    statistics except the current block's (0, 1): the naive ratio over-estimates the tail > 10x, the kernel's
    corrected two-level pick EQUALS the exact single-level pick."""
    g = h // kv
    nb = 800
    pool, bt, q, req, kvl, strong = _plant_tail_case(h, kv, d, nb, qscale=1.0, cur_heavy=True)
    tau = torch.full((h,), 0.4, device=DEV)
    cap = torch.ones(h, device=DEV)
    cur = nb - 1

    def run(**kw):
        out = torch.empty(1, h, d, device=DEV, dtype=torch.bfloat16)
        _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=tau,
                                      cap_tok=cap, return_selection=True, **kw)
        return _snap(sel)

    exact = run()
    ex = _picks(exact, kv)
    short = run(ranking="sub4", shortlist_frac=0.25, shortlist_min=128, tail_mass="none")  # the size-rule shortlist
    maxb, nq = bt.shape[1], exact["nq"]
    listed = torch.zeros(1, kv, maxb, 1, dtype=torch.bool, device=DEV)
    for c in range(kv):
        listed[0, c, short["idx1"][0, c, :int(short["cnt1"][0, c])].long()] = True
        assert set(ex[c]) <= set(short["idx1"][0, c, :int(short["cnt1"][0, c])].tolist()), c
    bm2 = torch.where(listed, exact["bm"], torch.tensor(-3.0e38, device=DEV))
    bl2 = torch.where(listed, exact["bl"], torch.tensor(0.0, device=DEV))
    bm1, bl1 = exact["bm"].clone(), exact["bl"].clone()
    bm1[0, :, cur] = 0.0  # the served level-1 statistics of the current block: score 0, l = 1
    bl1[0, :, cur] = 1.0
    # the naive ratio (the current block inside the bottom half) vs the true tail, in float64
    for c in range(kv):
        m = exact["bm"][0, c, :nb, :g].double()
        l = exact["bl"][0, c, :nb, :g].double()
        w = torch.exp2(m - m.amax(0, keepdim=True)) * l
        m1 = bm1[0, c, :nb, :g].double()
        l1 = bl1[0, c, :nb, :g].double()
        w1 = torch.exp2(m1 - m1.amax(0, keepdim=True)) * l1
        S = listed[0, c, :nb, 0]
        assert 1e-30 <= w1[cur].min() < 1e-3, "the current block's level-1 mass must be small but representable"
        for r in range(g):
            inf = S & (w1[:, r] >= 1e-30)
            order = w1[inf, r].argsort()
            bot = inf.nonzero().flatten()[order[:int(inf.sum()) // 2]]
            assert cur in bot.tolist(), (c, r, "the current block must land in the bottom half for the trap")
            naive = (w[bot, r].sum() / w1[bot, r].sum()) * w1[~S, r].sum()
            assert naive > 10 * w[~S, r].sum(), (c, r, float(naive / w[~S, r].sum()))  # 95-4600x in practice
    idx2 = torch.zeros_like(exact["idx"])
    cnt2 = torch.zeros_like(exact["cnt"])
    select_blocks(bm2, bl2, tau, cap, kvl, hkv=kv, n_rep=g, n_q=nq, num_splits=maxb, max_blocks=maxb,
                  blk_idx=idx2, blk_cnt=cnt2, theta=torch.empty(h, device=DEV), pm1=bm1, pl1=bl1, tail_mass=True)
    got = [sorted(idx2[0, c, :int(cnt2[0, c])].tolist()) for c in range(kv)]
    assert got == ex, [(len(a), len(b)) for a, b in zip(got, ex)]
    # and the emulation agrees with the kernel on these statistics
    sel = dict(bm=bm2, bl=bl2, bm1=bm1, bl1=bl1, idx=idx2, cnt=cnt2, idx1=short["idx1"], cnt1=short["cnt1"])
    R.two_level_contract(sel, [nb * 128], kv, g, lambda nb_: (None, int(short["cnt1"][0, 0])), tail=(tau, cap))


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_tail_correction_is_identity_on_a_full_shortlist(h, kv, d):
    """A shortlist of every live block (``shortlist_frac=1``) has no tail: the corrected rule is bit-identical to
    the uncorrected one, through ``select_blocks`` and through the decode; both equal the exact single-level pick."""
    lens = [1000, 4097, 20000, 129]
    g = h // kv
    tau = torch.full((h,), 0.3, device=DEV)
    cap = torch.full((h,), 0.5, device=DEV)
    sels = {}
    for tail in ("none", "l1bottom"):
        _, _, _, _, sel_ = _two_level_run(h, kv, d, lens, "sub4", tau=tau, cap_tok=cap, shortlist_frac=1.0,
                                          shortlist_min=0, tail_mass=tail)
        sels[tail] = _snap(sel_)
    _, _, _, _, sel_ = _two_level_run(h, kv, d, lens, "exact", tau=tau, cap_tok=cap)
    sels["exact"] = _snap(sel_)
    t, maxb, nq = len(lens), sels["exact"]["idx"].shape[2], sels["exact"]["nq"]
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    picks = {k: [_picks(v, kv, b) for b in range(t)] for k, v in sels.items()}
    assert picks["l1bottom"] == picks["none"] == picks["exact"]
    sel = sels["l1bottom"]
    for b, n in enumerate(lens):
        for c in range(kv):
            assert int(sel["cnt1"][b, c]) == (n + 127) // 128
    outs = {}
    for tail in (False, True):
        idx2 = torch.zeros_like(sel["idx"])
        cnt2 = torch.zeros_like(sel["cnt"])
        select_blocks(sel["bm"], sel["bl"], tau, cap, kvl, hkv=kv, n_rep=g, n_q=nq, num_splits=maxb,
                      max_blocks=maxb, blk_idx=idx2, blk_cnt=cnt2, theta=torch.empty(t * h, device=DEV),
                      pm1=sel["bm1"], pl1=sel["bl1"], tail_mass=tail)
        outs[tail] = (idx2, cnt2)
    assert torch.equal(outs[True][1], outs[False][1])
    for b in range(t):
        for c in range(kv):
            k = int(outs[True][1][b, c])
            assert torch.equal(outs[True][0][b, c, :k], outs[False][0][b, c, :k])


@pytest.mark.parametrize("sparse", [False, True])
def test_cuda_graph_replay(sparse):
    h, kv, d = 16, 2, 256
    lens = [1000, 4097, 300]
    pool, bt, _, _ = _mk(256, lens, kv, d, seed=4)
    t = len(lens)
    q = torch.randn(t, h, d, device=DEV).to(torch.bfloat16)
    out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.1, device=DEV)
    cap = torch.full((h,), 0.5, device=DEV)
    kw = dict(sm_scale=d**-0.5, sparse=sparse, tau=tau, cap_tok=cap)
    jqs_decode_attention(q, pool, bt, req, kvl, output=out, **kw)
    eager = out.clone()
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        jqs_decode_attention(q, pool, bt, req, kvl, output=out, **kw)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(graph):
        jqs_decode_attention(q, pool, bt, req, kvl, output=out, **kw)
    out.zero_()
    graph.replay()
    assert torch.equal(out, eager)
    # new lengths and queries through the same graph
    kvl.copy_(torch.tensor([999, 2000, 300], device=DEV, dtype=torch.int32))
    q.copy_(torch.randn(t, h, d, device=DEV).to(torch.bfloat16))
    graph.replay()
    ref = torch.empty_like(out)
    jqs_decode_attention(q, pool, bt, req, kvl, output=ref, **kw)
    assert torch.equal(out, ref)


def test_cuda_graph_replay_fixed_two_level():
    """The fixed two-level path (cen16, N = 64) under CUDA graphs at two batch sizes: replay == eager, also after new
    lengths and queries."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.summary import jqs_summarize, summary_page_bytes

    h, kv, d = 16, 2, 256
    lens = [1000, 4097, 300, 40000, 129]
    pool, bt, _, _ = _mk(1600, lens, kv, d, seed=14)  # >= 5 rows x 314 slots
    pool.summ = torch.zeros(pool.u8.shape[0], kv, summary_page_bytes(d), dtype=torch.uint8, device=DEV)
    req = torch.arange(len(lens), device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    nbs = torch.tensor([(n + 127) // 128 for n in lens], device=DEV, dtype=torch.int32)
    jqs_summarize(pool, bt, req, kvl, torch.zeros_like(nbs), nbs - 1, int(nbs.max()))
    z, o = torch.zeros(h, device=DEV), torch.ones(h, device=DEV)
    kw = dict(sm_scale=d**-0.5, sparse=True, tau=z, cap_tok=o, union_blocks=64, ranking="cen16", shortlist_min=256)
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


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_prefill_chunked(h, kv, d):
    """Two requests: one with a cached prefix (chunked prefill), one fresh; keys read from the pool."""
    torch.manual_seed(5)
    cached = [300, 0]
    chunk = [200, 257]
    tot = [c + n for c, n in zip(cached, chunk)]
    pool = R.build_paged_pool(64, kv, d, DEV)
    bt = torch.randperm(64, device=DEV)[:2 * 8].view(2, 8).to(torch.int32)
    ks = [(torch.randn(n, kv, d, device=DEV) * 2).to(torch.bfloat16) for n in tot]
    vs = [torch.randn(n, kv, d, device=DEV).to(torch.bfloat16) for n in tot]
    for b in range(2):
        R.write_sequence(pool, bt[b], ks[b], vs[b])  # prefix and chunk rows already in the pool
    q = [torch.randn(n, h, d, device=DEV).to(torch.bfloat16) for n in chunk]
    qcat = torch.cat(q)
    out = torch.zeros(sum(chunk), h, d, device=DEV, dtype=torch.bfloat16)
    jqs_prefill_attention(
        qcat, pool, bt, torch.tensor([0, 1], device=DEV, dtype=torch.int32),
        torch.tensor([0, chunk[0]], device=DEV, dtype=torch.int32), torch.tensor(chunk, device=DEV, dtype=torch.int32),
        torch.tensor(cached, device=DEV, dtype=torch.int32), max(chunk), sm_scale=d**-0.5, output=out)
    off = 0
    for b in range(2):
        kh, vh = _hat(pool, bt[b], tot[b])
        pos = torch.arange(cached[b], tot[b], device=DEV)
        ref = R.prefill(R.pack_dequant(q[b]), kh, vh, pos, d**-0.5)
        got = out[off:off + chunk[b]]
        err = ((got.double() - ref).abs().max() / ref.abs().max()).item()
        assert err < 1.5e-2, (b, err)
        off += chunk[b]


def _prefill_case(h, kv, d, cached, chunk, rows, seed=5):
    """Context requests at block-table rows ``rows`` (not 0..R-1), prefix + chunk already in a pool of
    random bytes (stale rows past a length may hold NaN bit patterns)."""
    torch.manual_seed(seed)
    tot = [c + n for c, n in zip(cached, chunk)]
    nbs = [(n + 127) // 128 for n in tot]
    slots = sum(nbs) + 8
    pool = R.build_paged_pool(slots, kv, d, DEV)
    perm = torch.randperm(slots, device=DEV).to(torch.int32)
    bt = torch.zeros(max(rows) + 1, max(nbs) + 1, dtype=torch.int32, device=DEV)
    o = 0
    for b, r in enumerate(rows):
        bt[r, :nbs[b]] = perm[o:o + nbs[b]]
        o += nbs[b]
    for b, r in enumerate(rows):
        R.write_sequence(pool, bt[r], (torch.randn(tot[b], kv, d, device=DEV) * 2).to(torch.bfloat16),
                         torch.randn(tot[b], kv, d, device=DEV).to(torch.bfloat16))
    q = [torch.randn(n, h, d, device=DEV).to(torch.bfloat16) for n in chunk]
    i32 = lambda v: torch.tensor(v, device=DEV, dtype=torch.int32)  # noqa: E731
    cu = [sum(chunk[:b]) for b in range(len(chunk))]
    args = (torch.cat(q), pool, bt, i32(rows), i32(cu), i32(chunk), i32(cached), max(chunk))
    refs = []
    for b, r in enumerate(rows):
        kh, vh = _hat(pool, bt[r], tot[b])
        refs.append(R.prefill(_q_hat(q[b]), kh, vh, torch.arange(cached[b], tot[b], device=DEV), d**-0.5))
    return args, refs


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_prefill_fmha(h, kv, d):
    """The FMHA prefill computes the native prefill's function: vs float64 on the NVFP4 values like the
    native kernel, vs the native kernel within bf16 rounding; mixed cached / fresh / tiny requests."""
    cached, chunk = [300, 0, 8192, 5], [200, 257, 1000, 3]
    args, refs = _prefill_case(h, kv, d, cached, chunk, rows=[2, 0, 3, 5])
    q, pool, bt, ctx_req = args[0], args[1], args[2], args[3]
    native = torch.zeros(q.shape, device=DEV, dtype=torch.bfloat16)
    fmha = torch.zeros_like(native)
    jqs_prefill_attention(*args, sm_scale=d**-0.5, output=native)
    plan = JQSFmhaPlan(chunk, cached, DEV)
    assert len(plan.groups) == 1
    jqs_prefill_attention_fmha(q, pool, bt, ctx_req, plan, sm_scale=d**-0.5, output=fmha)
    assert torch.isfinite(fmha).all()
    off = 0
    for b, n in enumerate(chunk):
        sl = slice(off, off + n)
        assert _rel(fmha[sl], refs[b]) < 1.5e-2, (b, _rel(fmha[sl], refs[b]))
        assert _rel(fmha[sl], native[sl]) < 1.5e-2, (b, _rel(fmha[sl], native[sl]))
        off += n


def test_prefill_fmha_groups(monkeypatch):
    """A batch longer than one FMHA call's token budget is split into groups (requests whole): same output."""
    h, kv, d = 16, 2, 256
    cached, chunk = [300, 0, 1500, 5], [200, 257, 100, 3]
    args, refs = _prefill_case(h, kv, d, cached, chunk, rows=[1, 0, 2, 3], seed=6)
    q, pool, bt, ctx_req = args[0], args[1], args[2], args[3]
    one = torch.zeros(q.shape, device=DEV, dtype=torch.bfloat16)
    many = torch.zeros_like(one)
    jqs_prefill_attention_fmha(q, pool, bt, ctx_req, JQSFmhaPlan(chunk, cached, DEV), sm_scale=d**-0.5, output=one)
    monkeypatch.setattr(K, "_FMHA_GROUP_TOKENS", 800)
    plan = JQSFmhaPlan(chunk, cached, DEV)
    assert [(g["r0"], g["r1"]) for g in plan.groups] == [(0, 2), (2, 3), (3, 4)]
    jqs_prefill_attention_fmha(q, pool, bt, ctx_req, plan, sm_scale=d**-0.5, output=many)
    assert torch.equal(one, many)


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_select_width_bound(h, kv, d):
    """The selector's vector length from max_live_blocks (not the padded block-table width): identical
    selections and outputs."""
    lens = [1000, 4097, 300, 20000]
    pool, bt, _, _ = _mk(1024, lens, kv, d, seed=8)
    wide = torch.zeros(len(lens), 2052, dtype=torch.int32, device=DEV)  # the V2 width at max_seq_len 262144
    wide[:, :bt.shape[1]] = bt
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.3, device=DEV)
    cap = torch.full((h,), 0.4, device=DEV)
    res = []
    for mlb in (None, 2048, (max(lens) + 127) // 128):
        out = torch.empty(t, h, d, device=DEV, dtype=torch.bfloat16)
        _, sel = jqs_decode_attention(q, pool, wide, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=tau,
                                      cap_tok=cap, return_selection=True, max_live_blocks=mlb)
        res.append((out.clone(), sel["cnt"].clone(), sel["idx"].clone()))
    for out, cnt, idx in res[1:]:
        assert torch.equal(cnt, res[0][1]) and torch.equal(out, res[0][0])
        for b in range(t):
            for c in range(kv):
                n = int(cnt[b, c])
                assert torch.equal(idx[b, c, :n], res[0][2][b, c, :n])


def test_prefill_fmha_query_windows(monkeypatch):
    """Query rows attended in windows (a window cut inside a request attends to that request's first cached + b
    keys): the same attention as one call, vs float64 too."""
    h, kv, d = 16, 2, 256
    cached, chunk = [300, 0, 1500, 5], [200, 257, 100, 3]
    args, refs = _prefill_case(h, kv, d, cached, chunk, rows=[1, 0, 2, 3], seed=9)
    q, pool, bt, ctx_req = args[0], args[1], args[2], args[3]
    one = torch.zeros(q.shape, device=DEV, dtype=torch.bfloat16)
    many = torch.zeros_like(one)
    jqs_prefill_attention_fmha(q, pool, bt, ctx_req, JQSFmhaPlan(chunk, cached, DEV), sm_scale=d**-0.5, output=one)
    monkeypatch.setattr(K, "_FMHA_Q_ROWS", 96)
    plan = JQSFmhaPlan(chunk, cached, DEV)
    assert len(plan.groups) == 1 and len(plan.groups[0]["windows"]) == -(-sum(chunk) // 96)
    jqs_prefill_attention_fmha(q, pool, bt, ctx_req, plan, sm_scale=d**-0.5, output=many)
    assert _rel(many, one) < 1e-2
    off = 0
    for b, n in enumerate(chunk):
        assert _rel(many[off:off + n], refs[b]) < 1.5e-2
        off += n
