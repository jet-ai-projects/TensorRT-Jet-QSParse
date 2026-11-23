# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse ``bf16_blocks``: some blocks of every sequence also kept -- and read -- in bf16.

``sink_current``: block 0 and the CURRENT block. The layout is general
(``params.bf16_layout``): ``sink`` = block 0 alone, ``current`` = the current block alone (the ablation of
sink_current; while a sequence has one block, block 0 is its current block), ``sink_window`` R = block 0, the current
block and the R full blocks before it. Two numbers describe every choice: ``sink`` (block 0 is always bf16) and ``W``
(the W most recent blocks, the current one included, are bf16: blocks ``lo = max(cur - W + 1, 1) .. cur``; block 0 is
bf16 too while it lies in the window, ``cur < W``). sink_current = (True, 1), sink = (True, 0), current = (False, 1),
sink_window R = (True, R + 1).

The NVFP4 pool keeps receiving every K / V row (the cache stays NVFP4, its memory saving realised); next to it each
attention layer keeps a small bf16 SIDE BUFFER ``[slots, NBUF, 2, KV, 128, D]`` (``cache_manager.py``), ``NBUF = 1 +
W``:

* slot ``s`` = the request's V2 IndexMapper index (stable from its first context chunk to its release; the metadata
  ships ``jqs_side_slot[batch row]`` every step, ``metadata.py``);
* entry 0 = block 0 (tokens 0..127, the attention sink); block ``b >= 1`` at entry ``1 + (b - 1) % W`` -- a ring over
  the W most recent blocks (sink_current: entry 1 = the current block ``cur = (L - 1) // 128``); row ``r`` of an entry
  = token ``b * 128 + r`` (rows past ``L`` are stale and always masked); ``[s, e, 0]`` K, ``[s, e, 1]`` V. At most
  ``(1 + W) x 128`` bf16 tokens per sequence and layer.

What reads it (every QK / PV that touches a kept block):

* store (``jqs_bf16_store``, or -- what the module runs -- the NVFP4 store kernel itself, ``kernels.jqs_store_kv(side=)``
  in the same launch): row ``p`` of a request whose length after this step is ``L`` goes to the side buffer iff its
  block is kept at length ``L`` (``kernels._bf_kept``) -- chunked prefill and decode alike; when the current block
  moves on, the next block's rows overwrite the ring entry of the block that left the window, row by row. A block in
  the window at length ``L`` was in the window whenever one of its rows was stored (the window only moves forward),
  so every kept block holds all its rows. Fixed grid, lengths from device memory: CUDA-graph capturable.
* decode scan (``jqs_bf16_scan_fix``): after the NVFP4 scan, the ``(m, l)`` statistics of the kept blocks are
  recomputed from bf16 (with the scan's NVFP4 query: the selection stays on the dense scan); a listed (two-level)
  scan only for the blocks of its shortlist.
* gather / dense decode: the NVFP4 kernels skip the kept blocks (``EXCL`` of ``kernels._jqs_gather_kernel``, or -- CuTe
  -- a compacted block list, written by the bf16 partial's own launch, ``jqs_bf16_partial(lists=True)``) and
  ``_bf16_partial_kernel`` attends to them (block 0 / a window block when selected -- always in the dense decode --, the
  current block always; one program per sub-tile of a kept block, ``bf16_subtiles``), its partials joining the split-K
  merge as more splits (``EXTRA`` of the merge kernels). (Reading the blocks inside the Triton loops, or peeled after
  them, measured slower for sink_current: an in-loop branch costs the loop its software pipelining, a peeled pair
  lengthens split 0.)
* prefill: the FMHA scratch pages of the kept blocks (at the request's length after the chunk) are re-expanded from
  bf16 (``jqs_bf16_expand_fix``); the native kernel loads those blocks from bf16 (``BF16`` of
  ``kernels._jqs_prefill_kernel``).

QK / PV on the bf16 rows: converted to f16 for the f16 tensor-core product exactly as the full-precision query is
(``kernels._q_f16``: RNE -- exact for bf16 in f16's normal range --, saturated at +-65504), no K / V global scale;
P rounded to f16 as in the NVFP4 gather. ``reference_overlay`` is the float64 definition (tests, ``JQS_CHECK``).
Every kernel compiles sink_current's code path as before for ``(sink, W) = (True, 1)`` (bit-identical outputs).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers

from .kernels import (JQSPool, _bf_entry, _bf_kept, _bf_nvfp4_range, _load_q_tile, _q_f16, _side_tile_f16,
                      bf16_kernel_layout, qk_scale_of)
from .params import JQS_BF16_BLOCKS, JQS_BLOCK, bf16_layout
from .transform import _xf_kv_rows

BF16_BLOCKS = JQS_BF16_BLOCKS
_STORE_ROWS = 16
_LIST_BLOCK = 1024
_SCANFIX_WARPS = 4
_PARTIAL_WARPS = 4


def side_buffer_shape(num_slots: int, num_kv_heads: int, head_dim: int, nbuf: int = 2) -> tuple:
    """``[slots, NBUF (block 0, the ring of the W most recent blocks), 2 (K, V), KV, 128, D]``; sink_current: NBUF 2."""
    return (int(num_slots), int(nbuf), 2, int(num_kv_heads), JQS_BLOCK, int(head_dim))


def side_bytes_per_slot(num_kv_heads: int, head_dim: int, nbuf: int = 2) -> int:
    """bf16 bytes one request slot holds in one layer's side buffer (NBUF blocks x K, V)."""
    return int(nbuf) * 2 * int(num_kv_heads) * JQS_BLOCK * int(head_dim) * 2


def pool_layout(pool: JQSPool) -> Tuple[bool, int]:
    """``(sink, W)`` of a pool's side buffer (``JQSPool.bf16_sink`` / ``bf16_window``; sink_current's by default)."""
    return bool(getattr(pool, "bf16_sink", True)), int(getattr(pool, "bf16_window", 1))


def side_nbuf(pool: JQSPool) -> int:
    """Blocks per request slot of a pool's side buffer: ``1 + W``."""
    return 1 + pool_layout(pool)[1]


def kept_blocks(n: int, sink: bool = True, window: int = 1) -> List[Tuple[int, int]]:
    """``[(block, side entry)]`` of the blocks a sequence of length ``n`` keeps in bf16 (ascending)."""
    if n <= 0:
        return []
    cur = (n - 1) // JQS_BLOCK
    out = []
    if sink or (window > 0 and cur < window):
        out.append((0, 0))
    if window > 0:
        for b in range(max(cur - window + 1, 1), cur + 1):
            out.append((b, 1 + (b - 1) % window))
    return out


def bf16_key_mask(n: int, sink: bool = True, window: int = 1, device=None) -> torch.Tensor:
    """bool ``[n]``: the keys of a sequence of length ``n`` that are read from bf16."""
    m = torch.zeros(n, dtype=torch.bool, device=device)
    for b, _ in kept_blocks(n, sink, window):
        m[b * JQS_BLOCK:min(n, (b + 1) * JQS_BLOCK)] = True
    return m


def _check_side(pool: JQSPool, slot_table: torch.Tensor) -> torch.Tensor:
    side = getattr(pool, "bf16", None)
    if side is None:
        raise RuntimeError("Jet-QSparse bf16_blocks is on but the layer's pool has no bf16 side buffer "
                           "(cache_manager.get_jqs_pool attaches it)")
    want = side_buffer_shape(1, pool.num_kv_heads, pool.head_dim, side_nbuf(pool))[1:]
    if side.dtype != torch.bfloat16 or tuple(side.shape[1:]) != want:
        raise ValueError(f"bf16 side buffer must be bfloat16 [slots, {', '.join(map(str, want))}] (layout sink/W "
                         f"{pool_layout(pool)}), got {side.dtype} {tuple(side.shape)}")
    if not side.is_contiguous():
        raise ValueError("bf16 side buffer must be contiguous")
    if slot_table.dtype != torch.int32:
        raise ValueError(f"bf16 slot table must be int32, got {slot_table.dtype}")
    return side


def _wp2(pool: JQSPool) -> int:
    return triton.next_power_of_2(max(pool_layout(pool)[1], 1))


# --------------------------------------------------------------------------------------------
# store
# --------------------------------------------------------------------------------------------
@triton.jit
def _bf16_store_kernel(k_ptr, v_ptr, side_ptr, slot_ptr, req_ptr, pos_ptr, len_ptr, N,
                       stride_k_n, stride_k_h, stride_v_n, stride_v_h,
                       KV: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr,
                       xmu_ptr=None, xs_ptr=None, xsg_ptr=None, XF: tl.constexpr = False,
                       HAS_MU: tl.constexpr = False, HAS_S: tl.constexpr = False, ROT_K: tl.constexpr = False,
                       ROT_V: tl.constexpr = False, LOG2D: tl.constexpr = 0, INV_SQRT_D: tl.constexpr = 1.0,
                       BF_SINK: tl.constexpr = True, BF_W: tl.constexpr = 1):
    """Rows ``[N, KV, D]`` of K (role 0) / V (role 1) -> the side buffer: the rows of the blocks kept at the request's
    length after this step ``L`` (sink_current: block 0's rows to entry 0, the current block's (``(L - 1) // 128 >
    0``) to entry 1; ``kernels._bf_kept`` / ``_bf_entry``). ``XF``: the rows are the untransformed k / v and the
    transform's K / V half is applied first (``transform._xf_kv_rows``, as the NVFP4 store does)."""
    pid = tl.program_id(0)
    h = tl.program_id(1)
    role = tl.program_id(2)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = rows < N
    r64 = rows.to(tl.int64)
    d = tl.arange(0, D)
    # K and V may differ in dtype (a transform that rotates K but not V): one f32 type for both branches
    if role == 0:
        x = tl.load(k_ptr + r64[:, None] * stride_k_n + h * stride_k_h + d[None, :], mask=rm[:, None],
                    other=0.0).to(tl.float32)
    else:
        x = tl.load(v_ptr + r64[:, None] * stride_v_n + h * stride_v_h + d[None, :], mask=rm[:, None],
                    other=0.0).to(tl.float32)
    if XF:
        x = _xf_kv_rows(x, role, xmu_ptr, xs_ptr, xsg_ptr, h, BLOCK_R, D, LOG2D, INV_SQRT_D, HAS_MU, HAS_S, ROT_K,
                        ROT_V)
    req = tl.load(req_ptr + rows, mask=rm, other=0)
    pos = tl.load(pos_ptr + rows, mask=rm, other=0).to(tl.int64)
    L = tl.load(len_ptr + rows, mask=rm, other=1).to(tl.int64)
    slot = tl.load(slot_ptr + req, mask=rm, other=0).to(tl.int64)
    blk = pos // 128
    cur = (L - 1) // 128
    if BF_SINK and BF_W == 1:
        which = (blk != 0).to(tl.int64)
        keep = rm & ((blk == 0) | (blk == cur))
    else:
        which = _bf_entry(blk, BF_W).to(tl.int64)
        keep = rm & _bf_kept(blk, cur, BF_SINK, BF_W)
    base = ((((slot * (1 + BF_W) + which) * 2 + role) * KV + h) * 128 + pos % 128) * D
    tl.store(side_ptr + base[:, None] + d[None, :], x.to(tl.bfloat16), mask=keep[:, None])


def jqs_bf16_store(k: torch.Tensor, v: torch.Tensor, pool: JQSPool, slot_table: torch.Tensor, req_idx: torch.Tensor,
                   positions: torch.Tensor, kv_lens: torch.Tensor, xform=None) -> None:
    """Copy the rows of ``k`` / ``v`` ``[N, KV, D]`` (any float dtype, unit stride over D) that belong to a kept block
    of their request (the pool's layout, ``pool_layout``) into the layer's bf16 side buffer (``pool.bf16``). Row ``n``
    is at logical position ``positions[n]`` of batch row ``req_idx[n]``, whose length after this step is
    ``kv_lens[n]``; ``slot_table[batch row]`` = the request's side slot. ``xform`` (``transform.JQSLayerTransform``):
    the rows are untransformed and the kernel applies the transform's K / V half first (``kernels.jqs_store_kv``'s
    fused transform)."""
    n, kv, d = k.shape
    if n == 0:
        return
    side = _check_side(pool, slot_table)
    if k.stride(2) != 1 or v.stride(2) != 1:
        raise ValueError("jqs_bf16_store needs a unit stride over head_dim")
    xopts = xform.store_kernel_args() if (xform is not None and (xform.transforms_k or xform.rotate_v)) else {}
    grid = (triton.cdiv(n, _STORE_ROWS), kv, 2)
    _bf16_store_kernel[grid](k, v, side, slot_table, req_idx, positions, kv_lens, n, k.stride(0), k.stride(1),
                             v.stride(0), v.stride(1), KV=kv, D=d, BLOCK_R=_STORE_ROWS, num_warps=4, **xopts,
                             **bf16_kernel_layout(pool))


# --------------------------------------------------------------------------------------------
# decode: scan statistics of the kept blocks, their attention partial, the NVFP4 kernels' block lists
# --------------------------------------------------------------------------------------------
@triton.jit
def _bf16_in_tail(lst, n, b, W: tl.constexpr, WP2: tl.constexpr):
    """Block ``b`` is among the last ``min(W, n)`` entries of the ascending list ``lst`` of ``n`` entries (every entry
    of the window ``lo .. cur`` sits there)."""
    jj = tl.arange(0, WP2)
    jm = (jj < W) & (jj < n)
    tail = tl.load(lst + tl.maximum(n - 1 - jj, 0), mask=jm, other=-1)
    return tl.max(((tail == b) & jm).to(tl.int32), 0) > 0


@triton.jit
def _bf16_scan_fix_kernel(qc_ptr, qs_ptr, qg_ptr, side_ptr, slot_ptr, req_ptr, len_ptr, idx_ptr, cnt_ptr,
                          bm_ptr, bl_ptr, qk_scale, MAXB,
                          H: tl.constexpr, KV: tl.constexpr, GROUP: tl.constexpr, NQ: tl.constexpr,
                          BLOCK_H: tl.constexpr, D: tl.constexpr, LISTED: tl.constexpr,
                          BF_SINK: tl.constexpr = True, BF_W: tl.constexpr = 1, BF_WP2: tl.constexpr = 1):
    """Per (row, KV head, w): the scan's ``(m, l)`` (log2 units, ``kernels._jqs_scan_kernel``'s definition) of a kept
    block from its bf16 rows, written over the NVFP4 scan's -- ``w = 0`` block 0 (when kept), ``w >= 1`` the block ``cur
    - (w - 1)`` (when it is >= 1; sink_current: ``w = 1`` the current block); ``LISTED`` (a two-level step's exact scan
    of a shortlist): only if the block is in the list ``idx / cnt`` (ascending; block 0 is its first entry, the window's
    blocks its last ones)."""
    t = tl.program_id(0)
    c = tl.program_id(1)
    w = tl.program_id(2)
    S = tl.load(len_ptr + t)
    req = tl.load(req_ptr + t).to(tl.int64)
    slot = tl.load(slot_ptr + req).to(tl.int64)
    cur = (S - 1) // 128
    if BF_SINK and BF_W == 1:
        b = tl.where(w == 0, 0, cur)
        valid = (w == 0) | (cur > 0)
        if LISTED:
            lst = idx_ptr + (t.to(tl.int64) * KV + c) * MAXB
            n = tl.load(cnt_ptr + t * KV + c)
            first = tl.load(lst)
            last = tl.load(lst + tl.maximum(n - 1, 0))
            valid = valid & (n > 0) & tl.where(w == 0, first == 0, last == cur)
        e = w
    else:
        # the slot's block (< 1 for a slot past the window's start: masked; its address clamped to entry 0)
        b = tl.where(w == 0, 0, tl.maximum(cur - (w - 1), 0))
        if BF_SINK:
            v0 = cur >= 0
        else:
            v0 = cur < BF_W
        valid = tl.where(w == 0, v0, cur - (w - 1) >= 1)
        if LISTED:
            lst = idx_ptr + (t.to(tl.int64) * KV + c) * MAXB
            n = tl.load(cnt_ptr + t * KV + c)
            first = tl.load(lst)
            if BF_W == 0:
                inl = first == 0
            else:
                inl = tl.where(w == 0, first == 0, _bf16_in_tail(lst, n, b, BF_W, BF_WP2))
            valid = valid & (n > 0) & inl
        e = _bf_entry(b, BF_W)
    off_h = tl.arange(0, BLOCK_H)
    hm = off_h < GROUP
    qd, qg = _load_q_tile(qc_ptr, qs_ptr, qg_ptr, t, c * GROUP + off_h, hm, H, D, BLOCK_H)
    gq = qg * qk_scale
    kd = _side_tile_f16(side_ptr, slot, e, 0, c, KV, D, 1 + BF_W)
    s = tl.dot(qd, tl.trans(kd))
    s = s * gq[:, None]
    r = tl.arange(0, 128)
    live = (b * 128 + r) < S
    s = tl.where(live[None, :], s, float("-inf"))
    m = tl.maximum(tl.max(s, axis=1), -3.0e38)
    l = tl.sum(tl.exp2(s - m[:, None]), axis=1)
    stat = ((t.to(tl.int64) * KV + c) * MAXB + b) * NQ
    tl.store(bm_ptr + stat + off_h, m, mask=hm & valid)
    tl.store(bl_ptr + stat + off_h, l, mask=hm & valid)


#: sub-tiles of the bf16 partial (sink_current): blocks 0 and current x two halves of 64 keys, one program each
#: (latency: 4x the programs of a whole-block kernel and a quarter of the operand tile per program)
BF16_SUBTILES = 4
_SUB_ROWS = 64


def bf16_subtiles(t: int, kv: int, nbuf: int = 2) -> int:
    """Partials ``NX`` of the bf16 partial for ``t`` decode rows x ``kv`` KV heads over ``nbuf`` kept-block entries:
    sink_current (``nbuf`` 2) 8 (32-key quarters of the two blocks) while that grid is small, else 4 (64-key halves)
    -- measured on GB300: t x kv <= 32 -> 3.5 vs 4.7 us at head_dim 256 (2.9 vs 3.3 at 128); 64 -> 7.2 vs
    6.6 us; other layouts: 64-key halves of every entry (``2 nbuf``; quarters, ``4 nbuf``, for t x kv <= 8) -- a sweep
    (dense decode, every entry attended, 3 geometries, t 1..64): the fastest of {128, 64, 32}-key sub-tiles
    x {4, 8} warps in 11 of 12 sink_window 7 cells (nemotron t 8: 1.06x the fastest), <= 1.19x at sink_window 3."""
    if nbuf == 2:
        return 8 if t * kv <= 32 else BF16_SUBTILES
    return (4 if t * kv <= 8 else 2) * nbuf


@triton.jit
def _bf16_partial_tile(qd, gq, side_ptr, slot, e, b, r, d, S, ok, xo_ptr, xm_ptr, xl_ptr, o_row, hm, KV: tl.constexpr,
                       c, NBUF: tl.constexpr, D: tl.constexpr):
    """One sub-tile of a kept bf16 block (side entry ``e``, block ``b``, keys ``r``): the unnormalised attention
    partial ``(O, m, l)`` (``_bf16_partial_kernel``)."""
    kbase = (((slot * NBUF + e) * 2 + 0) * KV + c) * (128 * D)
    kd = _q_f16(tl.load(side_ptr + kbase + r[:, None] * D + d[None, :]))
    s = tl.dot(qd, tl.trans(kd))
    s = s * gq[:, None]
    live = ((b * 128 + r) < S) & ok
    s = tl.where(live[None, :], s, float("-inf"))
    m = tl.maximum(tl.max(s, axis=1), -3.0e38)
    p = tl.exp2(s - m[:, None])
    l = tl.sum(p, axis=1)
    vbase = (((slot * NBUF + e) * 2 + 1) * KV + c) * (128 * D)
    vd = _q_f16(tl.load(side_ptr + vbase + r[:, None] * D + d[None, :]))
    vd = tl.where(live[:, None], vd, 0.0)
    o = tl.dot(p.to(tl.float16), vd)
    tl.store(xo_ptr + o_row[:, None] * D + d[None, :], o, mask=hm[:, None])
    tl.store(xm_ptr + o_row, m, mask=hm)
    tl.store(xl_ptr + o_row, l, mask=hm)


@triton.jit
def _bf16_partial_kernel(qc_ptr, qs_ptr, qg_ptr, side_ptr, slot_ptr, req_ptr, len_ptr, idx_ptr, cnt_ptr,
                         xo_ptr, xm_ptr, xl_ptr, qk_scale, MAXB,
                         H: tl.constexpr, KV: tl.constexpr, GROUP: tl.constexpr, BLOCK_H: tl.constexpr,
                         D: tl.constexpr, DENSE: tl.constexpr, NX: tl.constexpr, SUB: tl.constexpr,
                         qf_ptr=None, stride_qf_t=None, stride_qf_h=None, QFULL: tl.constexpr = False,
                         idx2_ptr=None, cnt2_ptr=None, LISTS: tl.constexpr = False, LBLOCK: tl.constexpr = 1024,
                         BF_SINK: tl.constexpr = True, BF_W: tl.constexpr = 1, BF_WP2: tl.constexpr = 1):
    """Per (row, KV head, sub-tile x): the unnormalised attention partial ``(O [GROUP, D], m, l)`` (log2 units, the
    gather's online-softmax state) over ``SUB`` keys of a kept bf16 block -- entry ``w = x // (NX / NBUF)``: block 0
    (``w = 0``; if ``DENSE`` or selected: the first entry of the ascending list ``idx / cnt``) or the block ``cur - (w -
    1)`` (``w >= 1``, if it is >= 1; the current block is always selected, an older window block if it is among the
    list's last entries) -- written to ``xo [T, NX, H, D]``, ``xm / xl [T, NX, H]``; a masked sub-tile writes the
    neutral ``(0, -3e38, 0)``. The split-K merge folds the NX partials in (``EXTRA``)."""
    t = tl.program_id(0)
    c = tl.program_id(1)
    x = tl.program_id(2)
    S = tl.load(len_ptr + t)
    req = tl.load(req_ptr + t).to(tl.int64)
    slot = tl.load(slot_ptr + req).to(tl.int64)
    cur = (S - 1) // 128
    SPB: tl.constexpr = NX // (1 + BF_W)
    w = x // SPB
    off_h = tl.arange(0, BLOCK_H)
    hm = off_h < GROUP
    heads = c * GROUP + off_h
    if QFULL:
        qd = _q_f16(tl.load(qf_ptr + t.to(tl.int64) * stride_qf_t + heads[:, None] * stride_qf_h
                            + tl.arange(0, D)[None, :], mask=hm[:, None], other=0.0))
        gq = tl.full((BLOCK_H,), 1.0, tl.float32) * qk_scale
    else:
        qd, qg = _load_q_tile(qc_ptr, qs_ptr, qg_ptr, t, heads, hm, H, D, BLOCK_H)
        gq = qg * qk_scale
    lst = idx_ptr + (t.to(tl.int64) * KV + c) * MAXB
    if DENSE:
        inc0 = S > 0
    else:
        n = tl.load(cnt_ptr + t * KV + c)
        inc0 = (n > 0) & (tl.load(lst) == 0)
    if BF_SINK and BF_W == 1:
        ok = tl.where(w == 0, inc0, cur > 0)
        b = tl.where(w == 0, 0, cur)
        e = w
    else:
        # the slot's block (< 1 for a slot past the window's start: masked; its address clamped to entry 0)
        b = tl.where(w == 0, 0, tl.maximum(cur - (w - 1), 0))
        if BF_SINK:
            ok0 = inc0
        else:
            ok0 = inc0 & (cur < BF_W)
        okw = cur - (w - 1) >= 1
        if not DENSE:
            if BF_W > 1:  # a window block before the current one: only if selected
                okw = okw & ((w <= 1) | _bf16_in_tail(lst, n, b, BF_W, BF_WP2))
        ok = tl.where(w == 0, ok0, okw)
        e = _bf_entry(b, BF_W)
    r = (x % SPB) * SUB + tl.arange(0, SUB)
    d = tl.arange(0, D)
    if BF_SINK and BF_W == 1:
        # sink_current: the original sink_current code statement for statement (the same PTX)
        kbase = (((slot * (1 + BF_W) + e) * 2 + 0) * KV + c) * (128 * D)
        kd = _q_f16(tl.load(side_ptr + kbase + r[:, None] * D + d[None, :]))
        s = tl.dot(qd, tl.trans(kd))
        s = s * gq[:, None]
        live = ((b * 128 + r) < S) & ok
        s = tl.where(live[None, :], s, float("-inf"))
        m = tl.maximum(tl.max(s, axis=1), -3.0e38)
        p = tl.exp2(s - m[:, None])
        l = tl.sum(p, axis=1)
        vbase = (((slot * (1 + BF_W) + e) * 2 + 1) * KV + c) * (128 * D)
        vd = _q_f16(tl.load(side_ptr + vbase + r[:, None] * D + d[None, :]))
        vd = tl.where(live[:, None], vd, 0.0)
        o = tl.dot(p.to(tl.float16), vd)
        o_row = (t.to(tl.int64) * NX + x) * H + heads
        tl.store(xo_ptr + o_row[:, None] * D + d[None, :], o, mask=hm[:, None])
        tl.store(xm_ptr + o_row, m, mask=hm)
        tl.store(xl_ptr + o_row, l, mask=hm)
    else:
        # a slot that attends nothing (an unselected window block / block 0, a slot past the window's start) skips its
        # loads and writes the neutral partial (0, -3e38, 0) -- the values the masked computation produces
        o_row = (t.to(tl.int64) * NX + x) * H + heads
        if ok:
            _bf16_partial_tile(qd, gq, side_ptr, slot, e, b, r, d, S, ok, xo_ptr, xm_ptr, xl_ptr, o_row, hm, KV, c,
                               1 + BF_W, D)
        else:
            tl.store(xo_ptr + o_row[:, None] * D + d[None, :], tl.zeros((BLOCK_H, D), tl.float32), mask=hm[:, None])
            tl.store(xm_ptr + o_row, tl.full((BLOCK_H,), -3.0e38, tl.float32), mask=hm)
            tl.store(xl_ptr + o_row, tl.zeros((BLOCK_H,), tl.float32), mask=hm)
    if LISTS:
        # the CuTe kernels' block list without the bf16 blocks (_bf16_list_kernel), by sub-tile 0's program: one
        # launch less per step
        if x == 0:
            _bf16_list_body(idx_ptr, cnt_ptr, idx2_ptr, cnt2_ptr, S, t, c, MAXB, KV, DENSE, LBLOCK, BF_SINK, BF_W,
                            BF_WP2)


@triton.jit
def _bf16_list_body(idx_ptr, cnt_ptr, idx2_ptr, cnt2_ptr, S, t, c, MAXB, KV: tl.constexpr, DENSE: tl.constexpr,
                    BLOCK: tl.constexpr, BF_SINK: tl.constexpr = True, BF_W: tl.constexpr = 1,
                    BF_WP2: tl.constexpr = 1):
    """``_bf16_list_kernel``'s work for one (row t, KV head c) of length ``S``."""
    nb = (S + 127) // 128
    cur = (S - 1) // 128
    row = (t.to(tl.int64) * KV + c) * MAXB
    if BF_SINK and BF_W == 1:
        if DENSE:
            n2 = tl.maximum(nb - 2, 0)
            for j0 in range(0, n2, BLOCK):
                j = j0 + tl.arange(0, BLOCK)
                tl.store(idx2_ptr + row + j, j + 1, mask=j < n2)
        else:
            n = tl.load(cnt_ptr + t * KV + c)
            s0 = (tl.load(idx_ptr + row) == 0).to(tl.int32)
            last = tl.load(idx_ptr + row + tl.maximum(n - 1, 0))
            n2 = tl.maximum(n - s0 - (last == cur).to(tl.int32), 0)
            for j0 in range(0, n2, BLOCK):
                j = j0 + tl.arange(0, BLOCK)
                jm = j < n2
                tl.store(idx2_ptr + row + j, tl.load(idx_ptr + row + s0 + j, mask=jm, other=0), mask=jm)
    else:
        if DENSE:
            s0, n2 = _bf_nvfp4_range(idx_ptr + row, nb, S, True, BF_SINK, BF_W, BF_WP2)
            for j0 in range(0, n2, BLOCK):
                j = j0 + tl.arange(0, BLOCK)
                tl.store(idx2_ptr + row + j, j + s0, mask=j < n2)
        else:
            n = tl.load(cnt_ptr + t * KV + c)
            s0, n2 = _bf_nvfp4_range(idx_ptr + row, n, S, False, BF_SINK, BF_W, BF_WP2)
            for j0 in range(0, n2, BLOCK):
                j = j0 + tl.arange(0, BLOCK)
                jm = j < n2
                tl.store(idx2_ptr + row + j, tl.load(idx_ptr + row + s0 + j, mask=jm, other=0), mask=jm)
    tl.store(cnt2_ptr + t * KV + c, n2)


@triton.jit
def _bf16_list_kernel(idx_ptr, cnt_ptr, len_ptr, idx2_ptr, cnt2_ptr, MAXB,
                      KV: tl.constexpr, DENSE: tl.constexpr, BLOCK: tl.constexpr, BF_SINK: tl.constexpr = True,
                      BF_W: tl.constexpr = 1, BF_WP2: tl.constexpr = 1):
    """Per (row, KV head) the block list of the NVFP4 kernel under ``bf16_blocks``: sink_current ``DENSE`` = blocks 1
    .. nb - 2; else the ascending list ``idx / cnt`` without its first entry if that is block 0 and without its last
    if that is the current block -> ``idx2 / cnt2`` (same layout); other layouts: the blocks ``[s0, lo)`` /
    the list less a leading bf16 block 0 and its trailing window entries (``kernels._bf_nvfp4_range``)."""
    t = tl.program_id(0)
    c = tl.program_id(1)
    S = tl.load(len_ptr + t)
    _bf16_list_body(idx_ptr, cnt_ptr, idx2_ptr, cnt2_ptr, S, t, c, MAXB, KV, DENSE, BLOCK, BF_SINK, BF_W, BF_WP2)


class JQSBf16Buffers:
    """Decode scratch of ``bf16_blocks`` from the persistent arena (stable addresses under CUDA graphs): the bf16
    blocks' partials ``xo [T, NX, H, D]``, ``xm / xl [T, NX, H]`` (f32, ``NX = bf16_subtiles``) and, for the CuTe
    kernels, the compacted block list ``idx2 [T, KV, MAXB]`` / ``cnt2 [T, KV]``."""

    def __init__(self, *, t: int, h: int, kv: int, d: int, maxb: int, lists: bool = False, nx: int = BF16_SUBTILES):
        reserve = torch.cuda.is_current_stream_capturing()
        mb = get_memory_buffers()

        def buf(shape, dtype, name):
            return mb.get_buffer(list(shape), dtype, buffer_name=f"jqs_bf16_{name}", reserve_buffer=reserve)

        if nx < 1:
            raise ValueError(f"bf16 partial sub-tiles must be >= 1, got {nx}")
        self.nx = nx
        self.xo = buf((t, nx, h, d), torch.float32, "xo")
        self.xm = buf((t, nx, h), torch.float32, "xm")
        self.xl = buf((t, nx, h), torch.float32, "xl")
        if lists:
            self.idx2 = buf((t, kv, maxb), torch.int32, "idx2")
            self.cnt2 = buf((t, kv), torch.int32, "cnt2")


def bf16_merge_args(xb: JQSBf16Buffers) -> dict:
    """The merge kernels' arguments that fold the bf16 partials in as more splits (``EXTRA``; ``NXP2`` for a count that
    is not a power of two)."""
    nx = int(xb.nx)
    p2 = triton.next_power_of_2(nx)
    return dict(xo_ptr=xb.xo, xm_ptr=xb.xm, xl_ptr=xb.xl, EXTRA=True, NX=nx, **({"NXP2": p2} if p2 != nx else {}))


def _block_h(g: int) -> int:
    return max(16, triton.next_power_of_2(g))


def jqs_bf16_scan_fix(qc: torch.Tensor, qs: torch.Tensor, qg: torch.Tensor, pool: JQSPool, slot_table: torch.Tensor,
                      req_idx: torch.Tensor, kv_lens: torch.Tensor, bm: torch.Tensor, bl: torch.Tensor, *,
                      sm_scale: float, h: int, nq: int, listed: Optional[tuple] = None) -> None:
    """Overwrite the scan statistics ``bm / bl [T, KV, MAXB, NQ]`` of the kept blocks with their bf16 values; ``qc /
    qs / qg`` = the step's NVFP4 query in the standard layout (``kernels.jqs_pack_rows``); ``listed = (idx, cnt)``: a
    two-level step's shortlist (only listed blocks hold statistics)."""
    side = _check_side(pool, slot_table)
    t = qc.shape[0]
    kv, d = pool.num_kv_heads, pool.head_dim
    g = h // kv
    idx, cnt = listed if listed is not None else (kv_lens, kv_lens)
    _bf16_scan_fix_kernel[(t, kv, side_nbuf(pool))](
        qc, qs, qg, side, slot_table, req_idx, kv_lens, idx, cnt, bm, bl, qk_scale_of(sm_scale), bm.shape[2],
        H=h, KV=kv, GROUP=g, NQ=nq, BLOCK_H=_block_h(g), D=d, LISTED=listed is not None, num_warps=_SCANFIX_WARPS,
        **bf16_kernel_layout(pool, wp2=True))


def jqs_bf16_partial(qpack: Optional[tuple], q: Optional[torch.Tensor], pool: JQSPool, slot_table: torch.Tensor,
                     req_idx: torch.Tensor, kv_lens: torch.Tensor, idx: Optional[torch.Tensor],
                     cnt: Optional[torch.Tensor], bufs: JQSBf16Buffers, *, sm_scale: float, h: int,
                     sparse: bool, q_full: bool = False, lists: bool = False) -> None:
    """The bf16 blocks' attention partial into ``bufs.xo / xm / xl``: the query is ``qpack = (qc, qs, qg)`` (NVFP4,
    standard layout) or, with ``q_full``, the full-precision ``q [T, H, D]``; ``sparse``: block 0 / an older window
    block only if the selection ``idx / cnt`` holds it. ``lists``: the same launch also writes the CuTe kernels' block
    list without the bf16 blocks into ``bufs.idx2 / cnt2`` (``jqs_bf16_lists``)."""
    side = _check_side(pool, slot_table)
    t = kv_lens.shape[0] if q is None else q.shape[0]
    kv, d = pool.num_kv_heads, pool.head_dim
    g = h // kv
    maxb = idx.shape[2] if (sparse and idx is not None) else 1
    if not sparse:
        idx = cnt = kv_lens  # unused placeholders
    if q_full:
        if q is None or q.stride(-1) != 1:
            raise ValueError("bf16 partial with q_full needs the full-precision query (unit stride over head_dim)")
        qc = qs = qg = q
        extra = dict(qf_ptr=q, stride_qf_t=q.stride(0), stride_qf_h=q.stride(1), QFULL=True)
    else:
        qc, qs, qg = qpack
        extra = {}
    if lists:
        # the list's MAXB is the block-table width (idx's when sparse)
        maxb = bufs.idx2.shape[2]
        extra.update(idx2_ptr=bufs.idx2, cnt2_ptr=bufs.cnt2, LISTS=True, LBLOCK=_LIST_BLOCK)
    nx = bufs.nx
    nbuf = side_nbuf(pool)
    if nx % nbuf or (JQS_BLOCK // (nx // nbuf)) * (nx // nbuf) != JQS_BLOCK:
        raise ValueError(f"bf16 partial: {nx} sub-tiles do not split {nbuf} blocks of {JQS_BLOCK} keys evenly")
    _bf16_partial_kernel[(t, kv, nx)](
        qc, qs, qg, side, slot_table, req_idx, kv_lens, idx, cnt, bufs.xo, bufs.xm, bufs.xl, qk_scale_of(sm_scale),
        maxb, H=h, KV=kv, GROUP=g, BLOCK_H=_block_h(g), D=d, DENSE=not sparse, NX=nx, SUB=JQS_BLOCK * nbuf // nx,
        num_warps=_PARTIAL_WARPS, **extra, **bf16_kernel_layout(pool, wp2=True))


def jqs_bf16_lists(kv_lens: torch.Tensor, idx: Optional[torch.Tensor], cnt: Optional[torch.Tensor],
                   bufs: JQSBf16Buffers, *, kv: int, sparse: bool, pool: Optional[JQSPool] = None) -> None:
    """The NVFP4 kernels' block lists without the bf16 blocks into ``bufs.idx2 / cnt2`` (the CuTe kernels, which walk a
    list): the selection less the kept blocks, or (dense) the blocks before the window less a bf16 block 0 (``pool``
    gives the layout; sink_current when omitted)."""
    t = kv_lens.shape[0]
    maxb = bufs.idx2.shape[2]
    if not sparse:
        idx = cnt = kv_lens  # unused placeholders
    lay = bf16_kernel_layout(pool, wp2=True) if pool is not None else {}
    _bf16_list_kernel[(t, kv)](idx, cnt, kv_lens, bufs.idx2, bufs.cnt2, maxb, KV=kv, DENSE=not sparse,
                               BLOCK=_LIST_BLOCK, num_warps=4, **lay)


# --------------------------------------------------------------------------------------------
# prefill through the FMHA: the scratch pages of the kept blocks from bf16
# --------------------------------------------------------------------------------------------
@triton.jit
def _bf16_expand_fix_kernel(side_ptr, slot_ptr, creq_ptr, preq_ptr, pidx_ptr, plen_ptr, out_ptr,
                            KV: tl.constexpr, D: tl.constexpr, BF_SINK: tl.constexpr = True, BF_W: tl.constexpr = 1):
    """Scratch page ``p`` (request ``creq[preq[p]]``, page ``pidx[p]``, attended length ``plen[p]``) of the FMHA's f16
    paged layout ``[P, 2, KV, 128, D]``: if it is a block kept at that length (sink_current: block 0 or the request's
    current block), overwrite it with the bf16 rows (``_q_f16``; rows past the length 0, as
    ``kernels._jqs_expand_pages_kernel`` writes them)."""
    p = tl.program_id(0)
    c = tl.program_id(1)
    role = tl.program_id(2)
    j = tl.load(pidx_ptr + p)
    n = tl.load(plen_ptr + p)
    cur = (n - 1) // 128
    if BF_SINK and BF_W == 1:
        on = (j == 0) | (j == cur)
        which = (j != 0).to(tl.int64)
    else:
        on = _bf_kept(j, cur, BF_SINK, BF_W)
        which = _bf_entry(j, BF_W).to(tl.int64)
    req = tl.load(creq_ptr + tl.load(preq_ptr + p))
    slot = tl.load(slot_ptr + req).to(tl.int64)
    r = tl.arange(0, 128)
    d = tl.arange(0, D)
    base = (((slot * (1 + BF_W) + which) * 2 + role) * KV + c) * (128 * D)
    live = on & ((j * 128 + r) < n)
    x = tl.load(side_ptr + base + r[:, None] * D + d[None, :], mask=live[:, None], other=0.0)
    y = _q_f16(x)
    o = out_ptr + ((p.to(tl.int64) * 2 + role) * KV + c) * 128 * D
    tl.store(o + r[:, None] * D + d[None, :], y, mask=(on & (r >= 0))[:, None])


def jqs_bf16_expand_fix(pool: JQSPool, slot_table: torch.Tensor, ctx_req: torch.Tensor, group: dict,
                        scratch: torch.Tensor) -> None:
    """After ``kernels._jqs_expand_pages_kernel`` filled ``scratch [P, 2, KV, 128, D]`` (f16) for a group of the FMHA
    plan: the pages of the kept blocks of each request from the bf16 side buffer."""
    side = _check_side(pool, slot_table)
    if group["pages"] == 0:
        return
    kv, d = pool.num_kv_heads, pool.head_dim
    _bf16_expand_fix_kernel[(group["pages"], kv, 2)](side, slot_table, ctx_req, group["preq"], group["pidx"],
                                                     group["plen"], scratch, KV=kv, D=d, num_warps=4,
                                                     **bf16_kernel_layout(pool))


# --------------------------------------------------------------------------------------------
# float64 definition
# --------------------------------------------------------------------------------------------
def reference_overlay(side: torch.Tensor, slot: int, k_hat: torch.Tensor, v_hat: torch.Tensor, n: int,
                      sink: bool = True, window: int = 1):
    """``k_hat / v_hat [KV, n, D]`` = one sequence's dequantised NVFP4 rows ``[0, n)`` -> float64 copies whose rows of
    the kept blocks (``kept_blocks(n, sink, window)``; default sink_current: block 0 and the current block ``(n - 1) //
    128``) are the side buffer's bf16 values (what ``bf16_blocks`` attends to)."""
    k = k_hat.double().clone()
    v = v_hat.double().clone()
    for b, e in kept_blocks(n, sink, window):
        a = b * JQS_BLOCK
        z = min(n, a + JQS_BLOCK)
        k[:, a:z] = side[slot, e, 0, :, :z - a].double()
        v[:, a:z] = side[slot, e, 1, :, :z - a].double()
    return k, v


__all__ = [
    "BF16_BLOCKS", "BF16_SUBTILES", "JQSBf16Buffers", "bf16_key_mask", "bf16_layout", "bf16_merge_args",
    "bf16_subtiles", "jqs_bf16_expand_fix", "jqs_bf16_lists", "jqs_bf16_partial", "jqs_bf16_scan_fix",
    "jqs_bf16_store", "kept_blocks", "pool_layout", "reference_overlay", "side_buffer_shape", "side_bytes_per_slot",
    "side_nbuf",
]
