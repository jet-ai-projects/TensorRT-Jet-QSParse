# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse block selection: per-block (max, sum-exp) statistics -> a KV block list.

Vendored from the deployed selector of the reference, the authors' research implementation (not published; the
kernels are unchanged). Differences from the host function there: every buffer is supplied by the
caller (stable addresses under CUDA-graph capture) and the environment knobs are arguments.

Semantics (log2 units: the scan's scores already carry LOG2E):

* per QUERY head ``r``: ``P_b = exp2(m_b - M) * l_b / sum(...)`` over the live blocks;
  bisection 1 (``ITERS`` steps) = the largest ``theta`` with ``sum(P_b : P_b < theta) <= tau_r``;
  bisection 2 = the smallest ``theta`` with ``count(P_b >= theta) <= cap_b``,
  ``cap_b = clamp(ceil(cap_tok_r * L / 128), 1, nb)``; ``theta_r = max(both)`` (the cap wins);
* union over the group's ``n_rep`` heads, the block of the current token ``(L - 1) // 128``
  always kept, compacted to ascending block ids;
* ``min_blocks = N`` (the tau / cap rule only; the two-level ranking's adaptive shortlist): the top
  ``min(N, nb)`` blocks by ``max_r P_b^(r)`` (current block first, ties by lowest index -- the fixed
  budget's ranking) are kept as well, so the union never has fewer than ``min(N, nb)`` blocks;
* ``tail_mass`` (the two-level tau / cap rule: ``(m, l)`` are the exact statistics of the shortlist ``S``
  only, ``m = -3e38, l = 0`` outside it, and ``(m1, l1)`` are the level-1 statistics of every block): the
  mass outside ``S`` counts as OMITTED. Its estimate per query head, with ``w_b = exp2(m_b - M) l_b`` and
  ``w1_b = exp2(m1_b - M1) l1_b`` each relative to its own maximum: ``r`` = ``sum w / sum w1`` over the
  half of ``S`` with the smallest ``w1`` (among the blocks of ``S`` whose ``w1 >= 1e-30``, the CURRENT block
  excluded: it is summarised only once complete, so its level-1 score is 0 while its exact mass is the row's
  largest -- inside the ratio it inflated the tail by multiples; fewer than two such blocks -> ``r = 0``);
  ``outside = r * sum(w1_b : b not in S)``; the rule is ``P_b = w_b / (sum_S w + outside)``, ``P_out =
  outside / (sum_S w + outside)``, bisection 1 on ``omitted(theta) = sum(P_b : P_b < theta) + P_out <= tau``
  (``P_out > tau`` alone -> ``theta_tau = 0``: all of ``S``), bisection 2 counting ``S`` as before. The kernel
  runs it in the shortlist's own scale, the one ``_union_compact`` applies the thresholds to: ``P'_b = w_b /
  sum_S w``, ``e = outside / sum_S w``, ``omitted'(theta) = sum(P'_b : P'_b < theta) + e <= tau (1 + e)`` -- the
  same rule (multiply through by ``(sum_S w + outside) / sum_S w``), and the thresholds are compared against
  exactly the values the bisection saw. ``r`` is frame-free (it carries ``exp2(M1 - M)``); with ``S`` = every
  live block, ``outside = 0`` and the rule is bit-identical to the plain one.
* fixed budget (``union_blocks = N``): rank by ``max_r P_b^(r)``, keep exactly ``min(N, nb)``; the
  proportional budget (``union_frac = f``, floor ``union_min``) keeps ``min(max(union_min, ceil(f * nb)), nb)``
  by the same ranking (``union_budget`` is the exact arithmetic)
  (the current block first), ties by lowest index.

``ref_select`` is the independent PyTorch reference of the research implementation's selector gate test.

Kernels (``JQS_SELECT_BITS=0`` restores the earlier pair, bit-identical selections):

* tau / cap rule: ``_theta_bits`` -- one program per (slot, kv-head, query head) -- runs ``_theta_per_head``'s
  operations verbatim and also writes the head's selected blocks ``(P >= theta) & live`` as ``NB / 32`` bit words
  (and, with the ``min_blocks`` floor, its block masses ``P``); ``_union_bits`` ORs the group's words, forces the
  current block, (floor: ranks the group-max of the stored ``P`` rows) and compacts. ``_union_compact`` recomputed
  every head's ``P`` serially in one program per (slot, kv-head) (255 registers and spills, 37-55 us per layer at the
  Nemotron decode shapes);
* fixed / proportional budget: ``_theta_bits`` (P rows only) + ``_union_topn_p`` (group max of the stored rows, the
  top-N bisection, compaction) instead of ``_union_topn``'s serial per-head loop -- GATED per GQA geometry and decode
  batch (``topn_bits_enabled``): the rewrite spreads ``_union_topn``'s per-(row, KV head)
  work over the group's heads, which wins while the old kernel's ``B x HKV`` programs leave the GPU idle and loses
  once they fill it (an extra launch and the P rows' round trip); measured in one process, bit-identical lists in all
  756 cells: total
  time over 1K-250K uniform + mixed lengths x N 32 / 64 / 128, rewrite / old = Qwen3.8 (6 x 4) 0.88-0.99 up to B 16,
  1.05-1.25 from B 24; Qwen3.6 (8 x 2) 0.81-0.99 up to B 56, 1.05 at 64; Nemotron (16 x 2) 0.53-0.92 up to B 64.
Every float the selection compares is computed by the same operations on the same values in the same vector layout
as before (strided accesses only: no vectorised store can re-lay the reductions), so the block lists are
bit-identical; the union writes every count, so ``blk_cnt`` needs no zero fill.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers

#: ``JQS_SELECT_BITS=0``: the earlier selection kernels (``_theta_per_head`` + ``_union_compact`` after a
#: ``blk_cnt.zero_()``; ``_union_topn``) -- the same block lists, slower (A/B and cross-checks).
_SELECT_BITS = os.environ.get("JQS_SELECT_BITS", "1") != "0"
#: The fixed / proportional budget's rewrite (``_theta_bits`` P rows + ``_union_topn_p``) per (n_rep, HKV): used for
#: decode batches of at most this many rows, ``_union_topn`` above (the larger total time over the measured lengths;
#: module docstring); unmeasured geometries take the smallest measured bound. ``JQS_TOPN_GATE=0``: the
#: rewrite at every batch. Either kernel gives the same block lists.
_TOPN_BITS_MAX_ROWS = {(6, 4): 16, (8, 2): 56, (16, 2): 64}
_TOPN_BITS_MAX_ROWS_DEFAULT = 16
_TOPN_GATE = os.environ.get("JQS_TOPN_GATE", "1") != "0"


def select_bits_enabled() -> bool:
    return _SELECT_BITS


def topn_bits_enabled(rows: int, n_rep: int, hkv: int) -> bool:
    """The fixed / proportional budget runs the rewrite (``_theta_bits`` P rows + ``_union_topn_p``) for ``rows``
    decode rows of a (n_rep, HKV) geometry, else ``_union_topn`` (``_TOPN_BITS_MAX_ROWS``; same block lists)."""
    if not _TOPN_GATE:
        return True
    return int(rows) <= _TOPN_BITS_MAX_ROWS.get((int(n_rep), int(hkv)), _TOPN_BITS_MAX_ROWS_DEFAULT)


@triton.jit
def _botn_mask(v, n, NB: tl.constexpr, ITERS: tl.constexpr):
    """``[NB]`` bool mask of the ``n`` SMALLEST entries of ``v`` (entries to exclude carry ``2.0``): the mirror of
    ``_topn_mask`` -- bisection on the threshold, the band at the threshold filled in index order."""
    nf = n.to(tl.float32)
    lo = -1.0
    hi = 2.0
    for _ in tl.static_range(ITERS):
        mid = 0.5 * (lo + hi)
        c = tl.sum(tl.where(v < mid, 1.0, 0.0), 0)
        lo = tl.where(c <= nf, mid, lo)
        hi = tl.where(c <= nf, hi, mid)
    strict = v < lo
    a = tl.sum(strict.to(tl.int32), 0)
    need = n - a
    band = (v >= lo) & (v < hi)
    bpos = tl.cumsum(band.to(tl.int32), 0) - 1
    return strict | (band & (bpos < need))


@triton.jit
def _theta_per_head(PM, PL, PM1, PL1, TAU, CAPT, LENS, THETA,
                    HKV, NSPL,
                    NQ: tl.constexpr, NREP: tl.constexpr, KS: tl.constexpr,
                    NB: tl.constexpr, ITERS: tl.constexpr, TAIL: tl.constexpr):
    """One program per (slot, kv-head, QUERY HEAD): the bisection, and only the bisection. ``TAIL``: the two-level
    tau rule's tail-mass correction from the level-1 statistics ``PM1 / PL1`` (module docstring)."""
    pid = tl.program_id(0)
    r = pid % NREP
    bg = pid // NREP
    b = bg // HKV
    g = bg % HKV
    L = tl.load(LENS + b).to(tl.int32)
    nb = tl.cdiv(L, KS)
    idx = tl.arange(0, NB)
    ok = idx < nb
    base = ((bg * NSPL) + idx) * NQ + r
    m = tl.load(PM + base, mask=ok, other=float("-inf"))
    l = tl.load(PL + base, mask=ok, other=0.0)
    M = tl.max(tl.where(ok, m, float("-inf")), 0)
    w = tl.where(ok, tl.exp2(m - M) * l, 0.0)
    P = w / tl.maximum(tl.sum(w, 0), 1e-30)
    tau = tl.load(TAU + g * NREP + r)
    capt = tl.load(CAPT + g * NREP + r)
    cap_b = tl.minimum(tl.maximum(tl.ceil(capt * L / KS), 1.0), nb * 1.0)
    if TAIL:
        # the shortlist S = the scanned blocks (l >= 1); every other live block holds level-1 mass the rule must
        # count as omitted: that mass, scaled by the exact / level-1 ratio of the low-mass half of S
        m1 = tl.load(PM1 + base, mask=ok, other=float("-inf"))
        l1 = tl.load(PL1 + base, mask=ok, other=0.0)
        M1 = tl.max(tl.where(ok, m1, float("-inf")), 0)
        w1 = tl.where(ok, tl.exp2(m1 - M1) * l1, 0.0)
        # the ratio's population: S, less the blocks whose level-1 mass is below fp32's range and less the CURRENT
        # block (no summary until it completes: level-1 score 0 against the row's largest exact mass)
        cur = (L - 1) // KS
        inf = ok & (l > 0.0) & (w1 >= 1e-30) & (idx != cur)
        nbot = tl.sum(inf.to(tl.int32), 0) // 2
        v = tl.where(inf, w1 / tl.maximum(tl.sum(w1, 0), 1e-30), 2.0)
        bot = _botn_mask(v, nbot, NB, ITERS)
        sw = tl.sum(tl.where(bot, w, 0.0), 0)
        sw1 = tl.sum(tl.where(bot, w1, 0.0), 0)
        ratio = tl.where(sw1 > 0.0, sw / tl.maximum(sw1, 1e-30), 0.0)
        outside = ratio * tl.sum(tl.where(ok & (l <= 0.0), w1, 0.0), 0)
        # in the shortlist's own scale (module docstring): the tail is extra omitted mass, tau grows with it
        excess = outside / tl.maximum(tl.sum(w, 0), 1e-30)
        tau_eff = tau * (1.0 + excess)
    else:
        excess = 0.0
        tau_eff = tau

    lo = 0.0
    hi = 1.0
    for _ in tl.static_range(ITERS):
        mid = 0.5 * (lo + hi)
        omit = tl.sum(tl.where(P >= mid, 0.0, P), 0) + excess
        lo = tl.where(omit <= tau_eff, mid, lo)
        hi = tl.where(omit <= tau_eff, hi, mid)
    theta_tau = lo
    lo2 = 0.0
    hi2 = 1.0
    for _ in tl.static_range(ITERS):
        mid = 0.5 * (lo2 + hi2)
        nsel = tl.sum(tl.where((P >= mid) & ok, 1.0, 0.0), 0)
        hi2 = tl.where(nsel <= cap_b, mid, hi2)
        lo2 = tl.where(nsel <= cap_b, lo2, mid)
    tl.store(THETA + pid, tl.maximum(theta_tau, hi2))


@triton.jit
def _topn_mask(umass, n, NB: tl.constexpr, ITERS: tl.constexpr):
    """``[NB]`` int32 mask of the ``n`` largest entries of ``umass`` (bisection on the threshold, the band at
    the threshold filled in index order: exactly ``n`` entries when ``n`` of them are > -1)."""
    nf = n.to(tl.float32)
    lo = -1.0
    hi = 2.0
    for _ in tl.static_range(ITERS):
        mid = 0.5 * (lo + hi)
        c = tl.sum(tl.where(umass > mid, 1.0, 0.0), 0)
        hi = tl.where(c <= nf, mid, hi)
        lo = tl.where(c <= nf, lo, mid)
    strict = umass > hi
    a = tl.sum(strict.to(tl.int32), 0)
    need = n - a
    band = (umass > lo) & (umass <= hi)
    bpos = tl.cumsum(band.to(tl.int32), 0) - 1
    return (strict | (band & (bpos < need))).to(tl.int32)


@triton.jit
def _union_compact(PM, PL, THETA, LENS, BLKIDX, BLKCNT, NMIN,
                   HKV, NSPL, MAXB,
                   NQ: tl.constexpr, NREP: tl.constexpr, KS: tl.constexpr,
                   NB: tl.constexpr, ITERS: tl.constexpr, FLOOR: tl.constexpr):
    """One program per (slot, kv-head): apply the per-head thresholds, union, compact. ``FLOOR``: also keep the
    top ``min(NMIN, nb)`` blocks by the group-max mass (``_union_topn``'s ranking) -- the union never falls below
    ``min(NMIN, nb)`` blocks."""
    bg = tl.program_id(0)
    b = bg // HKV
    L = tl.load(LENS + b).to(tl.int32)
    nb = tl.cdiv(L, KS)
    idx = tl.arange(0, NB)
    ok = idx < nb
    u = tl.zeros((NB,), dtype=tl.int32)
    umass = tl.zeros((NB,), dtype=tl.float32)
    for r in tl.static_range(NREP):
        base = ((bg * NSPL) + idx) * NQ + r
        m = tl.load(PM + base, mask=ok, other=float("-inf"))
        l = tl.load(PL + base, mask=ok, other=0.0)
        M = tl.max(tl.where(ok, m, float("-inf")), 0)
        w = tl.where(ok, tl.exp2(m - M) * l, 0.0)
        P = w / tl.maximum(tl.sum(w, 0), 1e-30)
        theta = tl.load(THETA + bg * NREP + r)
        u = u | ((P >= theta) & ok).to(tl.int32)
        if FLOOR:
            umass = tl.maximum(umass, tl.where(ok, P, 0.0))
    # the block holding the CURRENT token is always kept (causality; an empty union NaNs the output)
    cur = (L - 1) // KS
    u = tl.where(idx == cur, 1, u)
    if FLOOR:
        umass = tl.where(idx == cur, 2.0, umass)
        umass = tl.where(ok, umass, -1.0)
        u = u | _topn_mask(umass, tl.minimum(NMIN, nb), NB, ITERS)
    pos = tl.cumsum(u, 0) - 1
    tl.store(BLKIDX + bg * MAXB + pos, idx, mask=(u > 0))
    tl.store(BLKCNT + bg, tl.sum(u, 0))


@triton.jit
def _union_topn(PM, PL, LENS, BLKIDX, BLKCNT, NFIX, FRAC, NMIN,
                HKV, NSPL, MAXB,
                NQ: tl.constexpr, NREP: tl.constexpr, KS: tl.constexpr,
                NB: tl.constexpr, ITERS: tl.constexpr):
    """One program per (slot, kv-head): the FIXED-BUDGET operator. Exactly min(NFIX, nb) blocks, or with
    ``FRAC > 0`` the proportional budget min(max(NMIN, ceil(FRAC * nb)), nb) (``union_budget``)."""
    bg = tl.program_id(0)
    b = bg // HKV
    L = tl.load(LENS + b).to(tl.int32)
    nb = tl.cdiv(L, KS)
    idx = tl.arange(0, NB)
    ok = idx < nb
    umass = tl.zeros((NB,), dtype=tl.float32)
    for r in tl.static_range(NREP):
        base = ((bg * NSPL) + idx) * NQ + r
        m = tl.load(PM + base, mask=ok, other=float("-inf"))
        l = tl.load(PL + base, mask=ok, other=0.0)
        M = tl.max(tl.where(ok, m, float("-inf")), 0)
        w = tl.where(ok, tl.exp2(m - M) * l, 0.0)
        P = w / tl.maximum(tl.sum(w, 0), 1e-30)
        umass = tl.maximum(umass, tl.where(ok, P, 0.0))
    cur = (L - 1) // KS
    umass = tl.where(idx == cur, 2.0, umass)
    umass = tl.where(ok, umass, -1.0)
    # the proportional count: ceil of the fp32 product, 1e-4 below it so that an exact integer stays itself
    nprop = tl.ceil(FRAC * nb.to(tl.float32) - 1e-4).to(tl.int32)
    nprop = tl.minimum(tl.maximum(tl.maximum(NMIN, nprop), 1), nb)
    n = tl.where(FRAC > 0.0, nprop, tl.minimum(NFIX, nb))
    u = _topn_mask(umass, n, NB, ITERS)
    pos = tl.cumsum(u, 0) - 1
    tl.store(BLKIDX + bg * MAXB + pos, idx, mask=(u > 0))
    tl.store(BLKCNT + bg, tl.sum(u, 0))


@triton.jit
def _select_blocks(PM, PL, TAU, CAPT, LENS, BLKIDX, BLKCNT, NMIN,
                   HKV, NSPL, MAXB,
                   NQ: tl.constexpr, NREP: tl.constexpr, KS: tl.constexpr,
                   NB: tl.constexpr, ITERS: tl.constexpr, FLOOR: tl.constexpr):
    """The fused one-program-per-(slot, kv-head) form, kept (as in the reference) as a cross-check."""
    bg = tl.program_id(0)
    b = bg // HKV
    g = bg % HKV
    L = tl.load(LENS + b).to(tl.int32)
    nb = tl.cdiv(L, KS)
    idx = tl.arange(0, NB)
    ok = idx < nb
    u = tl.zeros((NB,), dtype=tl.int32)
    umass = tl.zeros((NB,), dtype=tl.float32)
    for r in tl.static_range(NREP):
        base = ((bg * NSPL) + idx) * NQ + r
        m = tl.load(PM + base, mask=ok, other=float("-inf"))
        l = tl.load(PL + base, mask=ok, other=0.0)
        M = tl.max(tl.where(ok, m, float("-inf")), 0)
        w = tl.where(ok, tl.exp2(m - M) * l, 0.0)
        P = w / tl.maximum(tl.sum(w, 0), 1e-30)
        tau = tl.load(TAU + g * NREP + r)
        capt = tl.load(CAPT + g * NREP + r)
        cap_b = tl.minimum(tl.maximum(tl.ceil(capt * L / KS), 1.0), nb * 1.0)
        lo = 0.0
        hi = 1.0
        for _ in tl.static_range(ITERS):
            mid = 0.5 * (lo + hi)
            omit = tl.sum(tl.where(P >= mid, 0.0, P), 0)
            lo = tl.where(omit <= tau, mid, lo)
            hi = tl.where(omit <= tau, hi, mid)
        theta_tau = lo
        lo2 = 0.0
        hi2 = 1.0
        for _ in tl.static_range(ITERS):
            mid = 0.5 * (lo2 + hi2)
            nsel = tl.sum(tl.where((P >= mid) & ok, 1.0, 0.0), 0)
            hi2 = tl.where(nsel <= cap_b, mid, hi2)
            lo2 = tl.where(nsel <= cap_b, lo2, mid)
        theta = tl.maximum(theta_tau, hi2)
        u = u | ((P >= theta) & ok).to(tl.int32)
        if FLOOR:
            umass = tl.maximum(umass, tl.where(ok, P, 0.0))
    cur = (L - 1) // KS
    u = tl.where(idx == cur, 1, u)
    if FLOOR:
        umass = tl.where(idx == cur, 2.0, umass)
        umass = tl.where(ok, umass, -1.0)
        u = u | _topn_mask(umass, tl.minimum(NMIN, nb), NB, ITERS)
    pos = tl.cumsum(u, 0) - 1
    tl.store(BLKIDX + bg * MAXB + pos, idx, mask=(u > 0))
    tl.store(BLKCNT + bg, tl.sum(u, 0))


@triton.jit
def _theta_bits(PM, PL, PM1, PL1, TAU, CAPT, LENS, THETA, MASK, PROW,
                HKV, NSPL,
                NQ: tl.constexpr, NREP: tl.constexpr, KS: tl.constexpr,
                NB: tl.constexpr, ITERS: tl.constexpr, TAIL: tl.constexpr,
                RULE: tl.constexpr, BITS: tl.constexpr, WRITE_P: tl.constexpr, NW: tl.constexpr = 1):
    """One program per (slot, kv-head, QUERY HEAD). ``RULE``: ``_theta_per_head``'s bisections, verbatim (the same
    operations on the same values; THETA written as there) and, with ``BITS``, the head's selection ``(P >= theta) &
    live`` -- the comparison ``_union_compact`` made for every head -- as ``NW = max(NB / 32, 1)`` int32 words (bit ``j``
    of word ``w`` = block ``32 w + j``) at ``MASK [(bg * NW + w) * NREP + r]``. ``WRITE_P``: the head's block masses ``P``
    of the live blocks at ``PROW [(bg * NB + b) * NREP + r]`` (the group-max ranking of the floor / the fixed budget).
    Both layouts are strided over the vector (``NREP`` apart), like the statistics' loads: no vectorised store
    re-lays the vector, so the reductions behind ``P`` and ``theta`` run in ``_theta_per_head``'s layout and order."""
    pid = tl.program_id(0)
    r = pid % NREP
    bg = pid // NREP
    b = bg // HKV
    g = bg % HKV
    L = tl.load(LENS + b).to(tl.int32)
    nb = tl.cdiv(L, KS)
    idx = tl.arange(0, NB)
    ok = idx < nb
    base = ((bg * NSPL) + idx) * NQ + r
    m = tl.load(PM + base, mask=ok, other=float("-inf"))
    l = tl.load(PL + base, mask=ok, other=0.0)
    M = tl.max(tl.where(ok, m, float("-inf")), 0)
    w = tl.where(ok, tl.exp2(m - M) * l, 0.0)
    P = w / tl.maximum(tl.sum(w, 0), 1e-30)
    if WRITE_P:
        tl.store(PROW + (bg.to(tl.int64) * NB + idx) * NREP + r, P, mask=ok)
    if RULE:
        tau = tl.load(TAU + g * NREP + r)
        capt = tl.load(CAPT + g * NREP + r)
        cap_b = tl.minimum(tl.maximum(tl.ceil(capt * L / KS), 1.0), nb * 1.0)
        if TAIL:
            m1 = tl.load(PM1 + base, mask=ok, other=float("-inf"))
            l1 = tl.load(PL1 + base, mask=ok, other=0.0)
            M1 = tl.max(tl.where(ok, m1, float("-inf")), 0)
            w1 = tl.where(ok, tl.exp2(m1 - M1) * l1, 0.0)
            cur = (L - 1) // KS
            inf = ok & (l > 0.0) & (w1 >= 1e-30) & (idx != cur)
            nbot = tl.sum(inf.to(tl.int32), 0) // 2
            v = tl.where(inf, w1 / tl.maximum(tl.sum(w1, 0), 1e-30), 2.0)
            bot = _botn_mask(v, nbot, NB, ITERS)
            sw = tl.sum(tl.where(bot, w, 0.0), 0)
            sw1 = tl.sum(tl.where(bot, w1, 0.0), 0)
            ratio = tl.where(sw1 > 0.0, sw / tl.maximum(sw1, 1e-30), 0.0)
            outside = ratio * tl.sum(tl.where(ok & (l <= 0.0), w1, 0.0), 0)
            excess = outside / tl.maximum(tl.sum(w, 0), 1e-30)
            tau_eff = tau * (1.0 + excess)
        else:
            excess = 0.0
            tau_eff = tau

        lo = 0.0
        hi = 1.0
        for _ in tl.static_range(ITERS):
            mid = 0.5 * (lo + hi)
            omit = tl.sum(tl.where(P >= mid, 0.0, P), 0) + excess
            lo = tl.where(omit <= tau_eff, mid, lo)
            hi = tl.where(omit <= tau_eff, hi, mid)
        theta_tau = lo
        lo2 = 0.0
        hi2 = 1.0
        for _ in tl.static_range(ITERS):
            mid = 0.5 * (lo2 + hi2)
            nsel = tl.sum(tl.where((P >= mid) & ok, 1.0, 0.0), 0)
            hi2 = tl.where(nsel <= cap_b, mid, hi2)
            lo2 = tl.where(nsel <= cap_b, lo2, mid)
        theta = tl.maximum(theta_tau, hi2)
        tl.store(THETA + pid, theta)
        if BITS:
            sel = ((P >= theta) & ok).to(tl.int32)
            if NW == 1:  # NB <= 32: one word
                tl.store(MASK + bg.to(tl.int64) * NREP + r, tl.sum(sel << idx, 0))
            else:
                words = tl.sum(tl.reshape(sel, (NW, 32)) << tl.arange(0, 32)[None, :], 1)
                tl.store(MASK + (bg.to(tl.int64) * NW + tl.arange(0, NW)) * NREP + r, words)


@triton.jit
def _or_combine(a, b):
    return a | b


@triton.jit
def _group_max_p(PROW, bg, ok, NREP: tl.constexpr, NB: tl.constexpr):
    """``max_r where(live, P_r, 0)`` over the group's stored rows (``_union_compact`` / ``_union_topn``'s ``umass``
    before the current-block / dead-block marks; a max is exact in any order)."""
    idx = tl.arange(0, NB)
    umass = tl.zeros((NB,), dtype=tl.float32)
    for r in tl.range(NREP):
        p = tl.load(PROW + (bg.to(tl.int64) * NB + idx) * NREP + r, mask=ok, other=0.0)
        umass = tl.maximum(umass, tl.where(ok, p, 0.0))
    return umass


@triton.jit
def _union_bits(MASK, PROW, LENS, BLKIDX, BLKCNT, NMIN,
                HKV, MAXB,
                NREP: tl.constexpr, NREP_P2: tl.constexpr, KS: tl.constexpr,
                NB: tl.constexpr, ITERS: tl.constexpr, FLOOR: tl.constexpr, NW: tl.constexpr = 1):
    """One program per (slot, kv-head): the OR of the group's selection words (``_theta_bits``), the current block
    forced, (``FLOOR``: the top ``min(NMIN, nb)`` blocks by the group-max of the stored ``P`` rows, ``_topn_mask``),
    compacted -- ``_union_compact``'s block list and count."""
    bg = tl.program_id(0)
    b = bg // HKV
    L = tl.load(LENS + b).to(tl.int32)
    nb = tl.cdiv(L, KS)
    rr = tl.arange(0, NREP_P2)
    idx = tl.arange(0, NB)
    if NW == 1:  # NB <= 32: one word per head
        words = tl.load(MASK + bg.to(tl.int64) * NREP + rr, mask=rr < NREP, other=0)
        u = (tl.reduce(words, 0, _or_combine) >> idx) & 1
    else:
        wi = tl.arange(0, NW)
        words = tl.load(MASK + (bg.to(tl.int64) * NW + wi[:, None]) * NREP + rr[None, :], mask=(rr < NREP)[None, :],
                        other=0)
        acc = tl.reduce(words, 1, _or_combine)
        u = tl.reshape((acc[:, None] >> tl.arange(0, 32)[None, :]) & 1, (NB,))
    ok = idx < nb
    # the block holding the CURRENT token is always kept (causality; an empty union NaNs the output)
    cur = (L - 1) // KS
    u = tl.where(idx == cur, 1, u)
    if FLOOR:
        umass = _group_max_p(PROW, bg, ok, NREP, NB)
        umass = tl.where(idx == cur, 2.0, umass)
        umass = tl.where(ok, umass, -1.0)
        u = u | _topn_mask(umass, tl.minimum(NMIN, nb), NB, ITERS)
    pos = tl.cumsum(u, 0) - 1
    tl.store(BLKIDX + bg * MAXB + pos, idx, mask=(u > 0))
    tl.store(BLKCNT + bg, tl.sum(u, 0))


@triton.jit
def _union_topn_p(PROW, LENS, BLKIDX, BLKCNT, NFIX, FRAC, NMIN,
                  HKV, MAXB,
                  NREP: tl.constexpr, KS: tl.constexpr,
                  NB: tl.constexpr, ITERS: tl.constexpr):
    """``_union_topn`` from the per-head ``P`` rows of ``_theta_bits(WRITE_P)``: the group max (exact), the current
    block first, the fixed / proportional count, the top-N bisection, compaction -- the same block list."""
    bg = tl.program_id(0)
    b = bg // HKV
    L = tl.load(LENS + b).to(tl.int32)
    nb = tl.cdiv(L, KS)
    idx = tl.arange(0, NB)
    ok = idx < nb
    umass = _group_max_p(PROW, bg, ok, NREP, NB)
    cur = (L - 1) // KS
    umass = tl.where(idx == cur, 2.0, umass)
    umass = tl.where(ok, umass, -1.0)
    nprop = tl.ceil(FRAC * nb.to(tl.float32) - 1e-4).to(tl.int32)
    nprop = tl.minimum(tl.maximum(tl.maximum(NMIN, nprop), 1), nb)
    n = tl.where(FRAC > 0.0, nprop, tl.minimum(NFIX, nb))
    u = _topn_mask(umass, n, NB, ITERS)
    pos = tl.cumsum(u, 0) - 1
    tl.store(BLKIDX + bg * MAXB + pos, idx, mask=(u > 0))
    tl.store(BLKCNT + bg, tl.sum(u, 0))


def _sel_scratch(shape, dtype, name):
    """Selection scratch from the persistent arena (stable addresses under CUDA graphs; every element a kernel reads
    is written earlier in the same call)."""
    return get_memory_buffers().get_buffer(list(shape), dtype, buffer_name=f"jqs_sel_{name}",
                                           reserve_buffer=torch.cuda.is_current_stream_capturing())


def select_blocks(pm, pl, tau, cap_tok, lens, *, hkv, n_rep, n_q, num_splits, max_blocks,
                  blk_idx, blk_cnt, theta, keys_per_block=128, iters=16, union_blocks=0,
                  union_frac=0.0, union_min=0, nb_axis=None, fused=False, min_blocks=0,
                  pm1=None, pl1=None, tail_mass=False):
    """(pm, pl) partials ``[B, HKV, num_splits, n_q]`` -> ``blk_idx [B, HKV, max_blocks]`` (ascending
    block ids in the first ``blk_cnt`` entries) and ``blk_cnt [B, HKV]`` (>= 1), in place.

    ``tau`` / ``cap_tok`` are per QUERY head ``[Hq]`` (kv-group ``g`` owns ``[g*n_rep, (g+1)*n_rep)``);
    ``theta`` is ``[B*HKV*n_rep]`` scratch. ``nb_axis`` = the Triton vector length's block count
    (default ``max_blocks``; any value >= every live ``nb`` gives bit-identical selections).
    ``min_blocks = N`` (tau / cap rule only; ``0`` = off, bit-identical to the plain rule): the union also keeps
    the top ``min(N, nb)`` blocks by group-max mass (the static budgets' ranking) -- the floor of the two-level
    ranking's adaptive shortlist. A static budget's floor is ``union_min``.
    ``tail_mass=True`` (tau / cap rule, split form only): ``(pm, pl)`` are a shortlist's exact statistics
    (``-3e38 / 0`` outside it) and ``(pm1, pl1)`` the level-1 statistics of every block, same layout; the mass
    outside the shortlist counts as omitted (module docstring). Off: bit-identical to the plain rule.
    """
    B = lens.shape[0]
    NB = max(16, triton.next_power_of_2(min(nb_axis, max_blocks) if nb_axis else max_blocks))
    nw = 4 if NB <= 4096 else (8 if NB <= 8192 else 16)
    # the per-head kernels (bit words / P rows) need a group of at least two heads (the strided layouts of their
    # stores; n_rep 1 would make them contiguous)
    bits = _SELECT_BITS and not fused and n_rep > 1
    nwords = max(NB // 32, 1)
    if union_blocks or union_frac:
        if bits and topn_bits_enabled(B, n_rep, hkv):
            prow = _sel_scratch((B * hkv * NB * n_rep,), torch.float32, "prow")
            _theta_bits[(B * hkv * n_rep,)](
                pm, pl, pm, pl, lens, lens, lens, theta, prow, prow, hkv, num_splits,
                NQ=n_q, NREP=n_rep, KS=keys_per_block, NB=NB, ITERS=iters, TAIL=False, RULE=False, BITS=False,
                WRITE_P=True, num_warps=nw)
            _union_topn_p[(B * hkv,)](
                prow, lens, blk_idx, blk_cnt, int(union_blocks), float(union_frac), int(union_min), hkv, max_blocks,
                NREP=n_rep, KS=keys_per_block, NB=NB, ITERS=iters, num_warps=nw)
            return blk_idx, blk_cnt
        _union_topn[(B * hkv,)](
            pm, pl, lens, blk_idx, blk_cnt, int(union_blocks), float(union_frac), int(union_min), hkv, num_splits,
            max_blocks, NQ=n_q, NREP=n_rep, KS=keys_per_block, NB=NB, ITERS=iters, num_warps=nw)
        return blk_idx, blk_cnt
    nmin = int(min_blocks)
    tail = bool(tail_mass)
    if bits:
        if tail and (pm1 is None or pl1 is None):
            raise ValueError("tail_mass needs the level-1 statistics (pm1, pl1)")
        if blk_cnt.numel() != B * hkv:  # the union writes the B x HKV counts; anything past them keeps the old zeros
            blk_cnt.zero_()
        mask = _sel_scratch((B * hkv * nwords * n_rep,), torch.int32, "mask")
        prow = _sel_scratch((B * hkv * NB * n_rep,), torch.float32, "prow") if nmin > 0 else mask
        _theta_bits[(B * hkv * n_rep,)](
            pm, pl, pm1 if tail else pm, pl1 if tail else pl, tau, cap_tok, lens, theta, mask, prow, hkv, num_splits,
            NQ=n_q, NREP=n_rep, KS=keys_per_block, NB=NB, ITERS=iters, TAIL=tail, RULE=True, BITS=True,
            WRITE_P=nmin > 0, NW=nwords, num_warps=nw)
        _union_bits[(B * hkv,)](
            mask, prow, lens, blk_idx, blk_cnt, nmin, hkv, max_blocks, NREP=n_rep,
            NREP_P2=triton.next_power_of_2(n_rep), KS=keys_per_block, NB=NB, ITERS=iters, FLOOR=nmin > 0,
            NW=nwords, num_warps=nw)
        return blk_idx, blk_cnt
    blk_cnt.zero_()
    if fused:
        if tail:
            raise NotImplementedError("the fused selector has no tail-mass correction (use fused=False)")
        _select_blocks[(B * hkv,)](
            pm, pl, tau, cap_tok, lens, blk_idx, blk_cnt, nmin, hkv, num_splits, max_blocks,
            NQ=n_q, NREP=n_rep, KS=keys_per_block, NB=NB, ITERS=iters, FLOOR=nmin > 0, num_warps=4)
        return blk_idx, blk_cnt
    if tail and (pm1 is None or pl1 is None):
        raise ValueError("tail_mass needs the level-1 statistics (pm1, pl1)")
    _theta_per_head[(B * hkv * n_rep,)](
        pm, pl, pm1 if tail else pm, pl1 if tail else pl, tau, cap_tok, lens, theta, hkv, num_splits,
        NQ=n_q, NREP=n_rep, KS=keys_per_block, NB=NB, ITERS=iters, TAIL=tail, num_warps=nw)
    _union_compact[(B * hkv,)](
        pm, pl, theta, lens, blk_idx, blk_cnt, nmin, hkv, num_splits, max_blocks,
        NQ=n_q, NREP=n_rep, KS=keys_per_block, NB=NB, ITERS=iters, FLOOR=nmin > 0, num_warps=nw)
    return blk_idx, blk_cnt


def union_budget(nb: int, union_blocks: int = 0, union_frac: float = 0.0, union_min: int = 0) -> int:
    """Blocks the fixed / proportional budget keeps for a request with ``nb`` live blocks -- the kernel's
    arithmetic: ``min(union_blocks, nb)``, or ``min(max(union_min, ceil(f32(union_frac) * nb - 1e-4), 1), nb)``."""
    if union_frac:
        x = torch.tensor(float(union_frac), dtype=torch.float32) * nb
        n = max(int(union_min), int(torch.ceil(x - 1e-4).item()), 1)
        return min(n, nb)
    return min(int(union_blocks), nb)


def ref_select(k_hat, q_hat, lens, tau, cap_tok, n_rep, hkv, ks, scale):
    """The gate test's reference rule in plain PyTorch on dequantised K (float32).

    ``k_hat [B, HKV, L, D]``, ``q_hat [B, Hq, D]`` -> per batch row a ``[hkv, nb]`` bool mask.
    NOTE: this is the per-head rule WITHOUT the forced current block (the gate compares sets on
    full-length pools where the forced block is also selected); ``ref_select_union`` adds it.
    """
    out = []
    B = q_hat.shape[0]
    for b in range(B):
        L = int(lens[b])
        nb = (L + ks - 1) // ks
        sel = torch.zeros(hkv, nb, dtype=torch.bool, device=q_hat.device)
        for g in range(hkv):
            kk = k_hat[b, g, :L].float()
            for r in range(n_rep):
                s = (kk @ q_hat[b, g * n_rep + r].float()) * scale
                p = torch.softmax(s, -1)
                P = torch.nn.functional.pad(p, (0, nb * ks - L)).view(nb, ks).sum(-1)
                order = P.argsort(descending=True)
                omitted = (1.0 - P[order].cumsum(0)).clamp_min(0.0)
                need = int((omitted > float(tau[g * n_rep + r])).sum().item()) + 1
                cap_b = max(1, min(nb, int(torch.ceil(cap_tok[g * n_rep + r] * L / ks).item())))
                sel[g, order[:min(max(need, 1), cap_b, nb)]] = True
        out.append(sel)
    return out


def ref_select_union(k_hat, q_hat, lens, tau, cap_tok, n_rep, hkv, ks, scale):
    """``ref_select`` plus the always-kept current block, as the deployed union returns it."""
    out = ref_select(k_hat, q_hat, lens, tau, cap_tok, n_rep, hkv, ks, scale)
    for b, sel in enumerate(out):
        L = int(lens[b])
        sel[:, (L - 1) // ks] = True
    return out


__all__ = ["ref_select", "ref_select_union", "select_bits_enabled", "select_blocks", "topn_bits_enabled", "union_budget"]
