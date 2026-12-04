# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plain-PyTorch definition of Jet-QSparse attention, what the Triton kernels are tested against.

All references work on the DEQUANTISED packed tensors (``quant.nvfp4_unpack_reference``: the exact
values a kernel reconstructs) in float64:

* ``decode_dense``: softmax over every key of ``q_hat . k_hat * sm_scale`` times ``v_hat``;
* ``block_stats``: per 128-key block and query head, ``(m, l)`` in log2 units -- the scan's output;
* ``select_from_stats``: the selector's rule on those statistics, computed by SORTING instead of
  bisection (the bisection returns a superset within 2^-ITERS of the threshold);
* ``decode_blocks``: attention over a block set, softmax renormalised over it (the gather);
* ``prefill``: causal attention of query rows at given positions over keys ``[0, n)``.

``build_paged_pool`` makes a fake V2 slot array in the kernels' page layout for tests.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from . import quant as Q
from .kernels import JQSPool, jqs_store_kv
from .params import JQS_BLOCK, jqs_row_bytes

LOG2E = 1.4426950408889634


def dequant(codes, scales_e4m3, gscale, dtype=torch.float64):
    return Q.nvfp4_unpack_reference(codes, scales_e4m3, gscale, dtype=dtype)


def pack_dequant(x: torch.Tensor, dtype=torch.float64) -> torch.Tensor:
    c, s, g = Q.nvfp4_pack_reference(x)
    return dequant(c, s, g, dtype)


def decode_dense(q_hat, k_hat, v_hat, sm_scale):
    """``q_hat [H, D]``, ``k_hat/v_hat [KV, S, D]`` -> ``[H, D]``."""
    h, d = q_hat.shape
    kv = k_hat.shape[0]
    g = h // kv
    s = torch.einsum("cgd,csd->cgs", q_hat.view(kv, g, d).double(), k_hat.double()) * sm_scale
    return torch.einsum("cgs,csd->cgd", torch.softmax(s, -1), v_hat.double()).reshape(h, d)


def block_stats(q_hat, k_hat, sm_scale, block=JQS_BLOCK):
    """Per (kv head, block, query head in group): ``(m, l)`` log2 units -> ``[KV, nb, g]`` each."""
    h, d = q_hat.shape
    kv, S, _ = k_hat.shape
    g = h // kv
    nb = (S + block - 1) // block
    s = torch.einsum("cgd,csd->cgs", q_hat.view(kv, g, d).double(), k_hat.double()) * (sm_scale * LOG2E)
    s = torch.nn.functional.pad(s, (0, nb * block - S), value=float("-inf")).view(kv, g, nb, block)
    m = s.amax(-1)
    l = torch.exp2(s - m[..., None]).sum(-1)
    return m.permute(0, 2, 1), l.permute(0, 2, 1)


def select_from_stats(m, l, lens_one, tau, cap_tok, block=JQS_BLOCK, union_blocks=0):
    """The selector's rule for one sequence of length ``lens_one``: ``m, l [KV, nb, g]`` ->
    ``[KV, nb]`` bool (union over query heads + the current block)."""
    kv, nb, g = m.shape
    L = int(lens_one)
    out = torch.zeros(kv, nb, dtype=torch.bool, device=m.device)
    cur = (L - 1) // block
    for c in range(kv):
        um = torch.zeros(nb, dtype=torch.float64, device=m.device)
        for r in range(g):
            M = m[c, :, r].max()
            w = torch.exp2(m[c, :, r].double() - M) * l[c, :, r].double()
            P = w / w.sum().clamp_min(1e-30)
            um = torch.maximum(um, P)
            if union_blocks:
                continue
            order = P.argsort(descending=True)
            omitted = (1.0 - P[order].cumsum(0)).clamp_min(0.0)
            need = int((omitted > float(tau[c * g + r])).sum().item()) + 1
            cap_b = max(1, min(nb, int(torch.ceil(torch.tensor(float(cap_tok[c * g + r]) * L / block)).item())))
            out[c, order[:min(max(need, 1), cap_b, nb)]] = True
        if union_blocks:
            um[cur] = 2.0
            keep = um.argsort(descending=True, stable=True)[:min(union_blocks, nb)]
            out[c, keep] = True
        out[c, cur] = True
    return out


def decode_blocks(q_hat, k_hat, v_hat, sm_scale, blocks, block=JQS_BLOCK):
    """Attention over ``blocks [KV, nb]`` (bool) with the softmax renormalised over them."""
    h, d = q_hat.shape
    kv, S, _ = k_hat.shape
    g = h // kv
    keymask = blocks.repeat_interleave(block, dim=1)[:, :S]
    s = torch.einsum("cgd,csd->cgs", q_hat.view(kv, g, d).double(), k_hat.double()) * sm_scale
    s = s.masked_fill(~keymask[:, None, :], float("-inf"))
    return torch.einsum("cgs,csd->cgd", torch.softmax(s, -1), v_hat.double()).reshape(h, d)


def prefill(q_hat, k_hat, v_hat, positions, sm_scale):
    """``q_hat [T, H, D]`` at ``positions [T]`` over keys ``k_hat/v_hat [KV, N, D]`` -> ``[T, H, D]``."""
    t, h, d = q_hat.shape
    kv, n, _ = k_hat.shape
    g = h // kv
    s = torch.einsum("tcgd,cnd->tcgn", q_hat.view(t, kv, g, d).double(), k_hat.double()) * sm_scale
    key = torch.arange(n, device=q_hat.device)
    mask = key[None, :] <= positions[:, None]
    s = s.masked_fill(~mask[:, None, None, :], float("-inf"))
    return torch.einsum("tcgn,cnd->tcgd", torch.softmax(s, -1), v_hat.double()).reshape(t, h, d)


def build_paged_pool(num_slots: int, kv: int, d: int, device, *, scale: int = 2, fill: Optional[int] = None,
                     kernels: str = "triton") -> JQSPool:
    """A fake V2 slot array: ``num_slots`` slots of ``scale`` pages (K, V, spare), laid out for ``kernels``."""
    page = kv * JQS_BLOCK * jqs_row_bytes(d)
    slot_bytes = scale * page
    u8 = torch.empty((num_slots, slot_bytes), dtype=torch.uint8, device=device)
    if fill is None:
        u8.random_(0, 256)
    else:
        u8.fill_(fill)
    return JQSPool(u8, u8.view(torch.float32), slot_bytes, kv, d, kernels=kernels)


def write_sequence(pool: JQSPool, block_table_row: torch.Tensor, k: torch.Tensor, v: torch.Tensor, start: int = 0) -> None:
    """Store ``k/v [N, KV, D]`` at positions ``start..start+N`` of one sequence (block-table row)."""
    n = k.shape[0]
    bt = block_table_row.view(1, -1).to(torch.int32)
    req = torch.zeros(n, dtype=torch.int32, device=k.device)
    pos = torch.arange(start, start + n, dtype=torch.int64, device=k.device)
    jqs_store_kv(k, v, pool, bt, req, pos)


def read_sequence(pool: JQSPool, block_table_row: torch.Tensor, n: int, role: int):
    """Packed rows ``[0, n)`` of one sequence: (codes [KV, n, D/2], scales e4m3 [KV, n, D/16], gs [KV, n])."""
    pass  # _gather_rows: defined below
    return _gather_rows(pool, block_table_row, n, role)


__all__ = [
    "adaptive_shortlist_ref", "block_stats", "build_paged_pool", "decode_blocks", "decode_dense", "dequant",
    "pack_dequant", "prefill", "read_sequence", "select_from_stats", "tail_select_from_stats", "write_sequence",
    "two_level_contract",
]


def adaptive_shortlist_ref(m1, l1, n: int, omit: float, floor: int, block: int = JQS_BLOCK):
    """The adaptive shortlist's definition for one (row, KV head): ``m1, l1 [nb, g]`` level-1 statistics (log2
    units) -> ``(keep_tau [nb] bool, keep_floor [nb] bool, thr [g] float64, floor_thr float64, um [nb] float64)``.
    ``keep_tau``: per query head the tau rule with ``omit`` as the omitted-mass allowance (sort instead of
    bisection; ``thr[r]`` = the smallest kept P of head ``r``), the union, plus the current block. ``keep_floor``:
    the top ``floor`` blocks by group-max P ``um`` with the current block first (``floor_thr`` = the smallest kept
    group-max P, -1 without a floor). The shortlist is their union."""
    nb, g = m1.shape
    cur = (n - 1) // block
    keep = torch.zeros(nb, dtype=torch.bool, device=m1.device)
    um = torch.zeros(nb, dtype=torch.float64, device=m1.device)
    thr = torch.zeros(g, dtype=torch.float64)
    for r in range(g):
        M = m1[:, r].max()
        w = torch.exp2(m1[:, r].double() - M) * l1[:, r].double()
        P = w / w.sum().clamp_min(1e-30)
        um = torch.maximum(um, P)
        order = P.argsort(descending=True)
        omitted = (1.0 - P[order].cumsum(0)).clamp_min(0.0)
        need = min(int((omitted > omit).sum().item()) + 1, nb)
        keep[order[:need]] = True
        thr[r] = P[order[need - 1]]
    keep[cur] = True
    keep_floor = torch.zeros(nb, dtype=torch.bool, device=m1.device)
    floor_thr = -1.0
    um[cur] = 2.0
    if floor:
        top = um.argsort(descending=True, stable=True)[:min(floor, nb)]
        keep_floor[top] = True
        floor_thr = float(um[top[-1]])
    return keep, keep_floor, thr, floor_thr, um


def tail_select_from_stats(m, l, m1, l1, lens_one, tau, cap_tok, block=JQS_BLOCK, iters=16):
    """The tau / cap rule WITH the tail-mass correction (``select.select_blocks(tail_mass=True)``) for one
    sequence, mirrored in float64 step for step (the same three bisections, ``iters`` deep, the band at a
    threshold filled in index order): ``m, l [KV, nb, g]`` = the shortlist's exact statistics (``l = 0`` outside
    it), ``m1, l1 [KV, nb, g]`` = the level-1 statistics of every block. Returns ``(union [KV, nb] bool, P [KV, g,
    nb] float64 corrected block masses, theta [KV, g] float64 thresholds in that scale)``: the kernel's pick is
    ``P >= theta`` per head, united, plus the current block. The ratio's population excludes the current block
    (its level-1 score is 0 in the served engine: no summary until the block completes). ``P`` and ``theta`` are
    in the shortlist's own scale ``w / sum_S w`` with the tail as extra omitted mass, as the kernel runs it."""
    kv, nb, g = m.shape
    L = int(lens_one)
    cur = (L - 1) // block
    notcur = torch.ones(nb, dtype=torch.bool)
    notcur[cur] = False
    out = torch.zeros(kv, nb, dtype=torch.bool, device=m.device)
    P_all = torch.zeros(kv, g, nb, dtype=torch.float64)
    th = torch.zeros(kv, g, dtype=torch.float64)
    for c in range(kv):
        for r in range(g):
            mm, ll = m[c, :, r].double().cpu(), l[c, :, r].double().cpu()
            w = torch.exp2(mm - mm.max()) * ll
            mm1, ll1 = m1[c, :, r].double().cpu(), l1[c, :, r].double().cpu()
            w1 = torch.exp2(mm1 - mm1.max()) * ll1
            inf = (ll > 0) & (w1 >= 1e-30) & notcur
            nbot = int(inf.sum()) // 2
            v = torch.where(inf, w1 / max(float(w1.sum()), 1e-30), torch.tensor(2.0, dtype=torch.float64))
            lo, hi = -1.0, 2.0
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                if int((v < mid).sum()) <= nbot:
                    lo = mid
                else:
                    hi = mid
            strict = v < lo
            need = nbot - int(strict.sum())
            band = (v >= lo) & (v < hi)
            bpos = band.long().cumsum(0) - 1
            bot = strict | (band & (bpos < need))
            sw, sw1 = float(w[bot].sum()), float(w1[bot].sum())
            ratio = sw / max(sw1, 1e-30) if sw1 > 0 else 0.0
            outside = ratio * float(w1[ll <= 0].sum())
            denom = max(float(w.sum()), 1e-30)
            P = w / denom
            excess = outside / denom
            tau_r, cap_r = float(tau[c * g + r]), float(cap_tok[c * g + r])
            tau_eff = tau_r * (1.0 + excess)
            lo, hi = 0.0, 1.0
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                if float(P[P < mid].sum()) + excess <= tau_eff:
                    lo = mid
                else:
                    hi = mid
            theta_tau = lo
            cap_b = max(1, min(nb, int(math.ceil(cap_r * L / block))))
            lo2, hi2 = 0.0, 1.0
            for _ in range(iters):
                mid = 0.5 * (lo2 + hi2)
                if int((P >= mid).sum()) <= cap_b:
                    hi2 = mid
                else:
                    lo2 = mid
            theta = max(theta_tau, hi2)
            out[c] |= (P >= theta).to(out.device)
            P_all[c, r] = P
            th[c, r] = theta
        out[c, cur] = True
    return out, P_all, th


def two_level_contract(sel: dict, lens, kv: int, g: int, budget_of, tie: float = 1e-4, adaptive=None,
                       tail=None) -> None:
    """The structural contract of a two-level selection (``ranking="sub<s>"``), asserted from the selection dict of
    ``jqs_decode_attention(..., return_selection=True)``: per (row, KV head) the shortlist holds exactly
    ``budget_of(nb)[1]`` distinct blocks including the current one; the final pick holds ``budget_of(nb)[0]``
    blocks (``None`` = any count, the tau / cap rule), lies inside the shortlist and keeps the current block; the
    level-2 statistics give zero mass to every block outside the shortlist; and, for a static budget, no shortlisted
    block outside the pick outranks a picked one by more than ``tie`` of group-max mass (the selector's rule on its
    own exact statistics).

    ``adaptive = (omit, floor)``: the ADAPTIVE shortlist (``shortlist_omit = omit``, ``shortlist_min = floor``) --
    ``budget_of(nb)[1]`` is ignored; the kernel's shortlist must contain every block of ``adaptive_shortlist_ref``'s
    per-head tau sets, may miss a floor block only within ``tie`` of the floor's threshold, and every block it has
    beyond the reference set must sit within ``tie`` of a head's threshold or of the floor's threshold (the
    bisection's resolution).

    ``tail = (tau, cap_tok)``: the final pick ran the tau rule WITH the tail-mass correction: it must hold every
    block some head puts ``tie`` or more above its threshold of ``tail_select_from_stats`` and no block every head
    puts ``tie`` or more below its threshold (the current block apart)."""
    for b, n in enumerate(lens):
        nb = (n + 127) // 128
        cur = (n - 1) // 128
        n_final, n_short = budget_of(nb)
        for c in range(kv):
            k1 = int(sel["cnt1"][b, c])
            short = sel["idx1"][b, c, :k1].tolist()
            assert len(set(short)) == k1 and cur in short, (b, c, k1)
            if adaptive is None:
                assert k1 == n_short, (b, c, k1, n_short)
            else:
                omit, floor = adaptive
                m1 = sel["bm1"][b, c, :nb, :g].double().cpu()
                l1 = sel["bl1"][b, c, :nb, :g].double().cpu()
                want_tau, want_floor, thr, floor_thr, um = adaptive_shortlist_ref(m1, l1, n, omit, floor)
                have = torch.zeros(nb, dtype=torch.bool)
                have[short] = True
                miss_tau = want_tau & ~have
                assert not miss_tau.any(), (b, c, int(miss_tau.sum()), "the shortlist misses tau-set blocks")
                miss_floor = want_floor & ~have
                if miss_floor.any():  # only inside the bisection's band at the floor's threshold
                    assert float(um[miss_floor].max()) <= floor_thr + tie, (b, c, "a floor block missing")
                extra = (have & ~(want_tau | want_floor)).nonzero().flatten().tolist()
                if extra:
                    w = torch.exp2(m1 - m1.amax(0, keepdim=True)) * l1
                    P = w / w.sum(0, keepdim=True).clamp_min(1e-30)  # [nb, g]
                    for e in extra:
                        near_head = bool((P[e] >= thr - tie).any())
                        near_floor = floor > 0 and float(um[e]) >= floor_thr - tie
                        assert near_head or near_floor, (b, c, e, "an extra shortlisted block far from every threshold")
            k = int(sel["cnt"][b, c])
            pick = sel["idx"][b, c, :k].tolist()
            assert set(pick) <= set(short) and cur in pick, (b, c)
            if n_final is not None:
                assert k == n_final, (b, c, k, n_final)
            if tail is not None:
                tau, cap = tail
                _, Pc, th = tail_select_from_stats(sel["bm"][b, :, :nb, :g], sel["bl"][b, :, :nb, :g],
                                                   sel["bm1"][b, :, :nb, :g], sel["bl1"][b, :, :nb, :g], n, tau, cap)
                have = torch.zeros(nb, dtype=torch.bool)
                have[pick] = True
                must = ((Pc[c] >= th[c][:, None] + tie).any(0))
                may = ((Pc[c] >= th[c][:, None] - tie).any(0))
                may[cur] = True
                assert not (must & ~have).any(), (b, c, int((must & ~have).sum()), "pick misses corrected-rule blocks")
                assert not (have & ~may).any(), (b, c, int((have & ~may).sum()), "pick has blocks below every threshold")
            km = sel["bm"][b, c, :nb, :g].double().cpu()
            kl = sel["bl"][b, c, :nb, :g].double().cpu()
            listed = torch.zeros(nb, dtype=torch.bool)
            listed[short] = True
            assert torch.all(kl[~listed] == 0), (b, c)
            w = torch.exp2(km - km.amax(0, keepdim=True)) * kl
            umass = (w / w.sum(0, keepdim=True).clamp_min(1e-30)).amax(1)
            umass[cur] = 2.0
            kept = torch.zeros(nb, dtype=torch.bool)
            kept[pick] = True
            if n_final is not None and k < k1:
                assert umass[kept].min() >= umass[listed & ~kept].max() - tie, (b, c)

# Packed pool rows of one request (``read_sequence``'s helper).
def _gather_rows(pool, block_table_row: torch.Tensor, n: int, role: int):
    """Packed rows ``[0, n)`` of one request, role 0 = K, 1 = V -> (codes [KV, n, D/2], sc e4m3
    [KV, n, D/16], gs [KV, n])."""
    d, kvh = pool.head_dim, pool.num_kv_heads
    nb = (n + JQS_BLOCK - 1) // JQS_BLOCK
    slots = block_table_row[:nb].long()
    page = pool.u8.view(pool.u8.shape[0], -1)[slots]  # [nb, slot_bytes]
    page = page[:, role * pool.page_bytes:(role + 1) * pool.page_bytes].reshape(nb, kvh, pool.head_bytes)
    cb = JQS_BLOCK * (d // 2)
    sb = JQS_BLOCK * (d // 16)
    codes = page[:, :, :cb].reshape(nb, kvh, JQS_BLOCK, d // 2)
    sc = page[:, :, cb:cb + sb]
    if role == 0 and getattr(pool, "sfk_chunked", False):  # BlockScaledBasicChunk order -> row-major
        r = torch.arange(JQS_BLOCK, device=page.device)[:, None]
        j = torch.arange(d // 16, device=page.device)[None, :]
        sc = sc[:, :, ((j // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + (j % 4)).flatten()]
    sc = sc.reshape(nb, kvh, JQS_BLOCK, d // 16)
    gs = page[:, :, cb + sb:cb + sb + 4 * JQS_BLOCK].contiguous().view(torch.float32).reshape(nb, kvh, JQS_BLOCK)
    flat = lambda x: x.permute(1, 0, 2, *range(3, x.dim())).reshape(kvh, nb * JQS_BLOCK, *x.shape[3:])[:, :n]  # noqa: E731
    return flat(codes), flat(sc).view(torch.float8_e4m3fn), flat(gs)
