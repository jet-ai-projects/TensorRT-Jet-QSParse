# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The level-1 summary ranking kernel (``rank_kernels.jqs_rank_summaries``, ``ranking="cen16"``): block scores from
the eight 16-key sub-centroids of every block vs the float64 definition, on both pool families; blocks past a
row's length untouched; the fixed budget through the two-level path."""

import functools

import pytest
import torch

from tensorrt_llm._torch.attention.backends.sparse.jqsparse import reference as R
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import jqs_pack_rows, qk_scale_of
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.rank_kernels import jqs_rank_summaries
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.summary import (pack_summary_pages, summary_page_bytes,
                                                                            unpack_summary_pages)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="needs a Blackwell GPU (cvt.rn.f16x2.e2m1x2)")

DEV = "cuda"
GEOMS = [(24, 4, 256), (16, 2, 256), (32, 2, 128)]  # Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron-3


def _pool_with_summaries(lens, kv, d, seed, kernels, cur_zero=True):
    """A random paged pool and its summaries: the float64 sub-centroids of the dequantised K, NVFP4-packed into
    the kernel's pages as the cache manager keeps them (zeros for 16-key groups without a valid key; with
    ``cur_zero`` the CURRENT block's page is all zero, as the served engine has it: a block is summarised when it
    completes, so its level-1 score is 0). Returns the pool (``pool.summ`` set), the block table and the
    DEQUANTISED summaries ``[slots, KV, 8, D]`` float64."""
    torch.manual_seed(seed)
    maxb = max((n + 127) // 128 for n in lens) + 1
    slots = len(lens) * maxb + 8
    pool = R.build_paged_pool(slots, kv, d, DEV, kernels=kernels)
    bt = torch.randperm(slots, device=DEV)[:len(lens) * maxb].view(len(lens), maxb).to(torch.int32)
    summ = torch.zeros(slots, kv, summary_page_bytes(d), dtype=torch.uint8, device=DEV)
    for b, n in enumerate(lens):
        k = (torch.randn(n, kv, d, device=DEV) * 2).to(torch.bfloat16)
        v = torch.randn(n, kv, d, device=DEV).to(torch.bfloat16)
        R.write_sequence(pool, bt[b], k, v)
        kc, ksc, kgs = R.read_sequence(pool, bt[b], n, 0)
        kh = R.dequant(kc, ksc, kgs)  # [KV, n, D] float64
        nb = (n + 127) // 128
        pad = nb * 128 - n
        kp = torch.nn.functional.pad(kh, (0, 0, 0, pad)).view(kv, nb, 8, 16, d)
        valid = torch.zeros(nb * 128, dtype=torch.bool, device=DEV)
        valid[:n] = True
        v16 = valid.view(nb, 8, 16)
        cnt = v16.sum(-1).clamp_min(1).double()
        cen = (kp * v16[None, :, :, :, None]).sum(3) / cnt[None, :, :, None]  # [KV, nb, 8, D]
        if cur_zero:
            cen[:, nb - 1] = 0.0
        summ[bt[b, :nb].long()] = pack_summary_pages(cen.permute(1, 0, 2, 3).float())
    pool.summ = summ
    return pool, bt, unpack_summary_pages(summ, d)


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("kernels", ["triton", "cute"])
def test_rank_summaries_matches_reference(h, kv, d, kernels):
    lens = [300, 4097, 9000]
    g = h // kv
    nq = max(8, (g + 7) // 8 * 8)
    pool, bt, summ = _pool_with_summaries(lens, kv, d, seed=31, kernels=kernels)
    t = len(lens)
    maxb = bt.shape[1]
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    qc = torch.empty((t, h, d // 2), dtype=torch.uint8, device=DEV)
    qs = torch.empty((t, h, d // 16), dtype=torch.uint8, device=DEV)
    qg = torch.empty((t, h), dtype=torch.float32, device=DEV)
    jqs_pack_rows(q, qc, qs, qg)
    bm = torch.full((t, kv, maxb, nq), -7.0, device=DEV)
    bl = torch.full((t, kv, maxb, nq), -7.0, device=DEV)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    sm_scale = d**-0.5
    jqs_rank_summaries(qc, qs, qg, pool, bt, req, kvl, bm, bl, sm_scale=sm_scale, h=h, kv=kv, nq=nq,
                       block_h=16 if g <= 16 else 32)
    qh = R.pack_dequant(q)  # [T, H, D] float64: the dequantised query the kernel scores with
    scale = qk_scale_of(sm_scale)
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        cen = summ[bt[b, :nb].long()].double()  # [nb, KV, 8, D]
        for c in range(kv):
            want = torch.einsum("gd,brd->gbr", qh[b, c * g:(c + 1) * g], cen[:, c]).amax(-1) * scale  # [g, nb]
            got = bm[b, c, :nb, :g].double().t()
            tol = 2e-2 * want.abs().amax().clamp_min(1.0)
            assert torch.allclose(got, want, atol=float(tol)), (b, c, (got - want).abs().max().item())
            assert torch.all(bl[b, c, :nb, :g] == 1.0)
            assert torch.all(bm[b, c, nb:, :] == -7.0) and torch.all(bl[b, c, nb:, :] == -7.0)  # untouched


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("kernels", ["triton", "cute"])
def test_two_level_cen16_through_decode(h, kv, d, kernels):
    """``ranking="cen16"`` end to end: the summary scores rank, a 4x shortlist is scanned exactly, the pick obeys the
    two-level contract and the output is the attention over the pick, on both kernel families."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import jqs_decode_attention
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import union_budget

    lens = [1000, 4097, 20000]
    g = h // kv
    pool, bt, _ = _pool_with_summaries(lens, kv, d, seed=41, kernels=kernels)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    out = torch.empty_like(q)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    z, o = torch.zeros(h, device=DEV), torch.ones(h, device=DEV)
    _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=z, cap_tok=o,
                                  union_frac=0.05, union_min=4, ranking="cen16", shortlist_factor=4.0,
                                  shortlist_min=0, return_selection=True)
    R.two_level_contract(sel, lens, kv, g, lambda nb: (union_budget(nb, 0, 0.05, 4), union_budget(nb, 0, 0.2, 16)))
    qh = R.pack_dequant(q)
    for b, n in enumerate(lens):
        kc, ksc, kgs = R.read_sequence(pool, bt[b], n, 0)
        vc, vsc, vgs = R.read_sequence(pool, bt[b], n, 1)
        kh, vh = R.dequant(kc, ksc, kgs), R.dequant(vc, vsc, vgs)
        own = torch.zeros(kv, (n + 127) // 128, dtype=torch.bool, device=DEV)
        for c in range(kv):
            own[c, sel["idx"][b, c, :int(sel["cnt"][b, c])].long()] = True
        ref = R.decode_blocks(qh[b], kh, vh, d**-0.5, own)
        assert ((out[b].double() - ref).abs().max() / ref.abs().max()).item() < 1.5e-2


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("kernels", ["triton", "cute"])
def test_two_level_cen16_adaptive_through_decode(h, kv, d, kernels):
    """``ranking="cen16"`` under the tau / cap rule with the ADAPTIVE shortlist (``shortlist_omit``): the summary
    scores go through the tau rule with the allowance, the floor and the current block make the shortlist, the
    shortlist is scanned exactly, the pick is a superset of the rule on those statistics, the output is the
    attention over the pick; both kernel families."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import jqs_decode_attention

    lens = [1000, 4097, 20000]
    g = h // kv
    pool, bt, _ = _pool_with_summaries(lens, kv, d, seed=43, kernels=kernels)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    out = torch.empty_like(q)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.3, device=DEV)
    cap = torch.ones(h, device=DEV)
    _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=tau,
                                  cap_tok=cap, ranking="cen16", shortlist_omit=0.05, shortlist_min=16,
                                  return_selection=True)
    R.two_level_contract(sel, lens, kv, g, lambda nb: (None, None), adaptive=(0.05, 16))
    qh = R.pack_dequant(q)
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        own = torch.zeros(kv, nb, dtype=torch.bool, device=DEV)
        for c in range(kv):
            own[c, sel["idx"][b, c, :int(sel["cnt"][b, c])].long()] = True
        want = R.select_from_stats(sel["bm"][b, :, :nb, :g].double(), sel["bl"][b, :, :nb, :g].double(), n, tau, cap)
        assert torch.all(own | ~want)
        kc, ksc, kgs = R.read_sequence(pool, bt[b], n, 0)
        vc, vsc, vgs = R.read_sequence(pool, bt[b], n, 1)
        ref = R.decode_blocks(qh[b], R.dequant(kc, ksc, kgs), R.dequant(vc, vsc, vgs), d**-0.5, own)
        assert ((out[b].double() - ref).abs().max() / ref.abs().max()).item() < 1.5e-2


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("kernels", ["triton", "cute"])
def test_two_level_cen16_tail_through_decode(h, kv, d, kernels):
    """``ranking="cen16"`` under the tau / cap rule with the size-rule shortlist and the tail-mass correction: the
    summary scores are the level-1 statistics the correction reads; the pick is the corrected rule on the kernel's
    own statistics (contract), a superset of the uncorrected rule, the output the attention over it; both families."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import jqs_decode_attention
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.select import union_budget

    lens = [1000, 4097, 20000]
    g = h // kv
    pool, bt, _ = _pool_with_summaries(lens, kv, d, seed=47, kernels=kernels)
    t = len(lens)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    out = torch.empty_like(q)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    tau = torch.full((h,), 0.3, device=DEV)
    cap = torch.ones(h, device=DEV)
    _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=tau,
                                  cap_tok=cap, ranking="cen16", shortlist_frac=0.25, shortlist_min=16,
                                  tail_mass="l1bottom", return_selection=True)
    R.two_level_contract(sel, lens, kv, g, lambda nb: (None, union_budget(nb, 0, 0.25, 16)), tail=(tau, cap))
    qh = R.pack_dequant(q)
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        own = torch.zeros(kv, nb, dtype=torch.bool, device=DEV)
        for c in range(kv):
            own[c, sel["idx"][b, c, :int(sel["cnt"][b, c])].long()] = True
        want = R.select_from_stats(sel["bm"][b, :, :nb, :g].double(), sel["bl"][b, :, :nb, :g].double(), n, tau, cap)
        assert torch.all(own | ~want)
        kc, ksc, kgs = R.read_sequence(pool, bt[b], n, 0)
        vc, vsc, vgs = R.read_sequence(pool, bt[b], n, 1)
        ref = R.decode_blocks(qh[b], R.dequant(kc, ksc, kgs), R.dequant(vc, vsc, vgs), d**-0.5, own)
        assert ((out[b].double() - ref).abs().max() / ref.abs().max()).item() < 1.5e-2


@functools.lru_cache(maxsize=None)
def _fixed_n_case(h, kv, d, kernels):
    """One pool with summaries per (geometry, family), shared by the N = 32 / 64 / 128 cases: rows of 8, 157 and 547
    blocks (the last one past the 256-block floor and past the 512-block shortlist of N = 128) and their float64
    dequantised K / V and block statistics."""
    lens = [1000, 20000, 70000]
    pool, bt, _ = _pool_with_summaries(lens, kv, d, seed=53, kernels=kernels)
    torch.manual_seed(54)
    q = (torch.randn(len(lens), h, d, device=DEV) * 3).to(torch.bfloat16)
    qh = R.pack_dequant(q)
    rows = []
    for b, n in enumerate(lens):
        kc, ksc, kgs = R.read_sequence(pool, bt[b], n, 0)
        vc, vsc, vgs = R.read_sequence(pool, bt[b], n, 1)
        kh, vh = R.dequant(kc, ksc, kgs), R.dequant(vc, vsc, vgs)
        rows.append((kh, vh, R.block_stats(qh[b], kh, d**-0.5)))
    return lens, pool, bt, q, qh, rows


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("N", [32, 64, 128])
@pytest.mark.parametrize("kernels", ["triton", "cute"])
def test_two_level_cen16_fixed_n(h, kv, d, N, kernels):
    """The fixed budget through the two-level path at the engine defaults (``union_blocks: N``, ``ranking: cen16``,
    ``shortlist_factor: 4``, ``shortlist_min: 256``): a row whose blocks all fit the shortlist (nb <= max(4N, 256))
    gets the exact sort-based top-N of the reference on the dequantised keys (``select_from_stats(union_blocks=N)``;
    a swap only inside the 1e-4 band of group-max mass, the bisection's resolution over fp32 statistics); a longer
    row obeys the two-level contract (a shortlist of exactly max(4N, 256) blocks, the pick of N inside it, no
    shortlisted block outranking a picked one); the output is the attention over the pick; both kernel families."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import jqs_decode_attention

    lens, pool, bt, q, qh, rows = _fixed_n_case(h, kv, d, kernels)
    g = h // kv
    t = len(lens)
    out = torch.empty_like(q)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(lens, device=DEV, dtype=torch.int32)
    z, o = torch.zeros(h, device=DEV), torch.ones(h, device=DEV)
    _, sel = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=z, cap_tok=o,
                                  union_blocks=N, ranking="cen16", shortlist_factor=4.0, shortlist_min=256,
                                  return_selection=True)
    sel = {k: v.clone() if torch.is_tensor(v) else v for k, v in sel.items()}  # the arena is reused by the next call
    shortlist = max(4 * N, 256)
    R.two_level_contract(sel, lens, kv, g, lambda nb: (min(N, nb), min(shortlist, nb)))
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        cur = (n - 1) // 128
        kh, vh, (m, l) = rows[b]
        own = torch.zeros(kv, nb, dtype=torch.bool, device=DEV)
        for c in range(kv):
            ids = sel["idx"][b, c, :int(sel["cnt"][b, c])].long()
            assert torch.all(ids[1:] > ids[:-1]) and int(sel["cnt"][b, c]) == min(N, nb)
            own[c, ids] = True
        if nb <= shortlist:
            # every block was scanned exactly: the pick is the reference's sort-based top-N (ties in the band apart)
            want = R.select_from_stats(m, l, n, z, o, union_blocks=N)
            w = torch.exp2(m - m.amax(1, keepdim=True)) * l
            um = (w / w.sum(1, keepdim=True)).amax(-1)  # [KV, nb] group-max mass, float64
            um[:, cur] = 2.0
            for c in range(kv):
                diff = own[c] ^ want[c]
                if diff.any():
                    thr = um[c][want[c]].min()
                    assert torch.all((um[c][diff] - thr).abs() <= 1e-4), (N, n, c, int(diff.sum()))
        ref = R.decode_blocks(qh[b], kh, vh, d**-0.5, own)
        assert ((out[b].double() - ref).abs().max() / ref.abs().max()).item() < 1.5e-2, (N, n)
