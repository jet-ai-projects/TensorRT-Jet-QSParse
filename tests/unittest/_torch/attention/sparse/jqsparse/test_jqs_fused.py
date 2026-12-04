# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fused Q pack of a two-level CuTe decode step (``JQS_FUSED_PACK``: ``_jqs_q_pack_cute_kernel(STD=True)`` writes
the kernel layout and the standard layout the Triton level-1 kernels read in one launch): the standard-layout
bytes equal ``jqs_pack_rows``'s, a step with the fusion on selects the same blocks and writes the same output as with
two packs (static budgets and the tau rule), and it launches one kernel fewer."""

import functools

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU (tcgen05)")

from tensorrt_llm._torch.attention.backends.sparse.jqsparse import kernels as K  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.jqsparse import reference as R  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.cute_decode import cute_decode_available  # noqa: E402
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.kernels import (  # noqa: E402
    jqs_decode_attention, jqs_pack_rows)
from tensorrt_llm._torch.attention.backends.sparse.jqsparse.summary import (  # noqa: E402
    jqs_summarize, summary_page_bytes)

if not cute_decode_available():
    pytest.skip("CuTe DSL not importable", allow_module_level=True)

DEV = "cuda"
GEOMS = [(24, 4, 256), (16, 2, 256), (32, 2, 128)]  # Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron-3
LENS = [1000, 20000, 40000, 129]  # 8 / 157 / 313 / 2 blocks: below and above the 256-block floor
CASES = {
    "cen16_u64": dict(union_blocks=64, ranking="cen16"),
    "cen16_u128_shortlist256": dict(union_blocks=128, ranking="cen16", shortlist_blocks=256),
    "cen16_p5": dict(union_frac=0.05, union_min=8, ranking="cen16"),
    "cen16_tau": dict(ranking="cen16", tau=0.3),
    "sub4_u64": dict(union_blocks=64, ranking="sub4", shortlist_min=0),
}
SEL_KEYS = ("idx", "cnt", "bm", "bl", "idx1", "cnt1", "bm1", "bl1")


@functools.lru_cache(maxsize=None)
def _case(h, kv, d):
    """A random CuTe pool with the engine's key summaries (one per geometry, shared by the cases) and a query batch."""
    torch.manual_seed(61)
    maxb = max((n + 127) // 128 for n in LENS) + 1
    slots = len(LENS) * maxb + 8
    pool = R.build_paged_pool(slots, kv, d, DEV, kernels="cute")
    bt = torch.randperm(slots, device=DEV)[:len(LENS) * maxb].view(len(LENS), maxb).to(torch.int32)
    for b, n in enumerate(LENS):
        k = (torch.randn(n, kv, d, device=DEV) * 2).to(torch.bfloat16)
        k[:, :, :8] += 4.0 * torch.randn(1, kv, 8, device=DEV).to(torch.bfloat16)  # peaked attention
        R.write_sequence(pool, bt[b], k, torch.randn(n, kv, d, device=DEV).to(torch.bfloat16))
    pool.summ = torch.zeros(slots, kv, summary_page_bytes(d), dtype=torch.uint8, device=DEV)
    req = torch.arange(len(LENS), device=DEV, dtype=torch.int32)
    kvl = torch.tensor(LENS, device=DEV, dtype=torch.int32)
    nbs = torch.tensor([(n + 127) // 128 for n in LENS], device=DEV, dtype=torch.int32)
    jqs_summarize(pool, bt, req, kvl, torch.zeros_like(nbs), nbs - 1, int(nbs.max()))
    q = (torch.randn(len(LENS), h, d, device=DEV) * 3).to(torch.bfloat16)
    return pool, bt, q


def _decode(pool, bt, q, monkeypatch, fused, selection=True, **kw):
    """One CuTe decode step with the pack fusion on or off; the selection dict cloned (the arena is reused)."""
    monkeypatch.setattr(K, "_FUSED_PACK", fused)
    kw = dict(kw)
    t, h, d = q.shape
    out = torch.empty_like(q)
    req = torch.arange(t, device=DEV, dtype=torch.int32)
    kvl = torch.tensor(LENS[:t], device=DEV, dtype=torch.int32)
    tau = torch.full((h,), kw.pop("tau", 0.0), device=DEV)
    o = torch.ones(h, device=DEV)
    res = jqs_decode_attention(q, pool, bt, req, kvl, sm_scale=d**-0.5, output=out, sparse=True, tau=tau, cap_tok=o,
                               return_selection=selection, **kw)
    torch.cuda.synchronize()
    if not selection:
        return dict(out=out.clone())
    _, sel = res
    return dict(out=out.clone(), **{k: sel[k].clone() for k in SEL_KEYS})


def _same(a, b):
    """``torch.equal`` with NaN == NaN at the same positions. The statistics tensors span the selector's whole vector
    length; past a sequence's live blocks they are don't-care entries of a reused scratch arena, which may hold NaN bit
    patterns left by an earlier test. Both paths read the same arena, so they agree there except that NaN != NaN."""
    if not a.is_floating_point():
        return torch.equal(a, b)
    na, nb = torch.isnan(a), torch.isnan(b)
    return torch.equal(na, nb) and torch.equal(a[~na], b[~nb])


@pytest.mark.parametrize("h,kv,d", GEOMS)
@pytest.mark.parametrize("case", list(CASES))
def test_fused_pack_equals_two_packs(h, kv, d, case, monkeypatch):
    """One Q pack vs two: the shortlist, both levels' statistics, the pick and the output are identical -- fixed and
    proportional budgets, the tau rule, the summary and the sub-sampled level 1."""
    pool, bt, q = _case(h, kv, d)
    fused = _decode(pool, bt, q, monkeypatch, True, **CASES[case])
    split = _decode(pool, bt, q, monkeypatch, False, **CASES[case])
    for k in ("cnt1", "cnt", "bm1", "bl1", "bm", "bl", "out"):
        assert _same(fused[k], split[k]), k
    for b in range(len(LENS)):
        for c in range(kv):
            for lk, ck in (("idx1", "cnt1"), ("idx", "cnt")):
                n = int(fused[ck][b, c])
                assert torch.equal(fused[lk][b, c, :n], split[lk][b, c, :n]), (lk, b, c)


def test_fused_pack_saves_a_launch(monkeypatch):
    """A two-level CuTe step launches one kernel fewer with the fusion: the standard-layout pack is gone."""
    from torch.profiler import ProfilerActivity, profile

    h, kv, d = GEOMS[0]
    pool, bt, q = _case(h, kv, d)
    kw = dict(union_blocks=64, ranking="cen16")
    names = {}
    for fused in (False, True):
        _decode(pool, bt, q, monkeypatch, fused, selection=False, **kw)  # compiles
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            _decode(pool, bt, q, monkeypatch, fused, selection=False, **kw)  # (return_selection adds a check pack)
        names[fused] = [e.name.split("(")[0] for e in prof.events() if e.device_type.name == "CUDA"]
    assert len(names[True]) == len(names[False]) - 1, names
    assert sum("_jqs_pack_rows_kernel" in n for n in names[False]) == 1
    assert not any("_jqs_pack_rows_kernel" in n for n in names[True])


@pytest.mark.parametrize("h,kv,d", GEOMS)
def test_fused_q_pack_matches_jqs_pack_rows(h, kv, d):
    """The CuTe Q pack's standard-layout outputs are the bytes ``jqs_pack_rows`` writes, and its own layout is
    unchanged by the extra outputs."""
    from tensorrt_llm._torch.attention.backends.sparse.jqsparse.cute_decode import _jqs_q_pack_cute_kernel

    torch.manual_seed(71)
    t, g = 7, h // kv
    nq = max(8, (g + 7) // 8 * 8)
    q = (torch.randn(t, h, d, device=DEV) * 3).to(torch.bfloat16)
    qc = torch.empty(t, kv * nq, d // 2, dtype=torch.uint8, device=DEV)
    qg = torch.empty(t, kv * nq, device=DEV)
    qsf = torch.empty(t * kv, 128 * (d // 16), dtype=torch.uint8, device=DEV)
    sc = torch.full((t, h, d // 2), 7, dtype=torch.uint8, device=DEV)
    ss = torch.full((t, h, d // 16), 7, dtype=torch.uint8, device=DEV)
    sg = torch.full((t, h), 7.0, device=DEV)
    _jqs_q_pack_cute_kernel[(t, kv, 8)](q, qc, qg, qsf, q.stride(0), q.stride(1), NREP=g, NQ=nq, HKV=kv, D=d,
                                        RCP_2688=K._RCP_2688, RCP_6=K._RCP_6, sc_ptr=sc, ss_ptr=ss, sg_ptr=sg,
                                        STD=True, num_warps=4)
    rc, rs, rg = torch.empty_like(sc), torch.empty_like(ss), torch.empty_like(sg)
    jqs_pack_rows(q, rc, rs, rg)
    assert torch.equal(sc, rc) and torch.equal(ss, rs) and torch.equal(sg, rg)
    qc2, qg2, qsf2 = torch.empty_like(qc), torch.empty_like(qg), torch.empty_like(qsf)
    _jqs_q_pack_cute_kernel[(t, kv, 8)](q, qc2, qg2, qsf2, q.stride(0), q.stride(1), NREP=g, NQ=nq, HKV=kv, D=d,
                                        RCP_2688=K._RCP_2688, RCP_6=K._RCP_6, num_warps=4)
    assert torch.equal(qc, qc2) and torch.equal(qg, qg2) and torch.equal(qsf, qsf2)
