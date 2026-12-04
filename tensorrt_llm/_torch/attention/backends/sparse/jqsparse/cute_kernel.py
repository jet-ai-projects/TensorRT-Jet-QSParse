# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse NVFP4 split-K DECODE attention on the PAGED pool, CuTe-DSL, sm_100a / sm_103a.

VENDORED from the reference implementation's ``nvfp4_decode_sparse_kernel.py`` (an internal commit of 2026-09-25, not
published; the deployed scan / gather kernel; one class serves the dense decode, the scan and the gather). The
datapath -- block-scaled MXF4NVF4 QK with keys on M, the softmax, the V dequant, PV, split-K partials, the per-block
scan statistics, every round-6 schedule choice -- is the reference's, verbatim; so are the numerics. Changes:

  * PAGED: the KV cache is TRT-LLM's V2 pool: one 128-token page per (slot, K|V), per KV head a region of
    ``head_bytes = 128 * (D/2 + D/16 + 4)``: codes [128, D/2], K block scales in BlockScaledBasicChunk order
    (the TMA feeds SFA directly; the reference keeps a second, chunk-ordered copy instead), V block scales
    row-major, fp32 row scales [128]. Region index ``(page * page_scale + role) * HKV + g``, stride
    ``head_bytes``; decode row ``b`` reads block-table row ``req[b]``;
  * a split owns ``per = max(cdiv(n_blocks, num_splits), min_per)`` list slots of its (row, kv head); the
    batch, the split count and ``min_per`` are RUNTIME arguments (one compile serves every CUDA-graph batch
    size); a CTA whose share is empty returns at once and the merge reads only the splits that own blocks;
  * ``identity_list``: the scan and the dense decode walk blocks 0..nb-1 without an index buffer;
  * the fp32 row scales of a block's K and V regions are TMA'd with its pipeline stage (512 B each) instead
    of being loaded by every consumer thread through the block table -- that dependent GMEM chain was 28%
    of a dense step (identical values, so the numerics are unchanged);
  * the softmax thread that owns a key writes its probabilities straight into the PV B operand (K-major, one
    wavefront per store) instead of staging P^T and moving it with a 256-thread coordinate copy (same values at
    the same addresses: bit-identical output, 1.1x / 1.3x faster dense decode at head_dim 256 / 128);
  * the V dequant of a round is phased (every code / scale load first, then the converts, scales and stores:
    the compiler cannot prove the code and f16 buffers disjoint) and, at head_dim 256, each 8-lane group reads a
    rotating quarter of its key's 128-B code row, so a load instruction touches 32 distinct banks instead of
    4 keys x the same 32 B (bit-identical output, 1.2x faster dense decode at head_dim 256);
  * a scan split owns whole rounds of ``bpr`` blocks (the reference sized bpr for static 128-block splits; a runtime
    share of 4-8 blocks left up to 25% dead slots): the scan 1.04-1.15x faster at 8K-32K;
  * rows past a sequence's length in its last page are dead AND may hold stale bytes (the reference's pool is
    zero-initialised and never paged): the V scales of dead rows are zeroed by selection, not multiplication
    (NaN * 0 is NaN); dead scores were already selected to -inf;
  * ``q_terms=2`` (the gather and the dense decode under ``q_precision="nvfp4x2"``; the scan never): the Q tile holds
    TWO NVFP4 query terms per KV group -- rows [0, n_q) the query's pack, rows [n_q, 2 n_q) the pack of its residual,
    one 128-row SFQ block with both terms' scales -- so the block-scaled QK MMA runs with N = 2 n_q against the same K
    tile and its SFK; the softmax threads combine the two S column groups with their own global scales, ``s = S1 *
    (gk * gq1) + S2 * (gk * gq2)``. TMEM: an S buffer is 2 n_q columns (16 -> 32 at n_q 16; the allocation stays 128
    columns); nothing after the score (softmax, P, V, PV, partials) changes.

--- reference docstring ---
SPARSE NVFP4 split-K DECODE attention, CuTe-DSL, sm_100a.

DERIVED FROM `nvfp4_decode_cute_kernel.py` (same commit tree). Everything about the datapath --
the tcgen05 block-scaled MXF4NVF4 QK, the transposed [128 keys x n_q] tiling, the V dequant, the
split-K partials, the pipeline and barrier layout -- is UNCHANGED and must stay that way: the dense
kernel is the numerics reference this one is gated against.

WHAT IS ADDED: the KV blocks a CTA visits are read from a per-(slot, kv-head) INDEX LIST instead of
being the contiguous range [k0, k0 + keys_per_split). One line in the producer loop:

    dense :  kb = k0 // n_block_size + n_blk
    sparse:  kb = mBlkIdx[slot, g, blk_base + n_blk]

and the count comes from mBlkCnt. That is the whole sparse PV path, because this kernel already
indexes KV by BLOCK for TMA -- so "gather" is a change of index, not of pipeline.

WHY THE SELECTION IS NOT COMPUTED HERE. Page mass P_b needs the softmax normaliser over ALL keys,
and split-K gives each CTA only its own `keys_per_split`. A CTA therefore cannot know whether its
blocks are in the top set. Selection is a separate pass over the per-block (max, sumexp) partials
this kernel already emits -- the same two-pass structure the Triton prototype arrived at.

THE GRANULARITY THIS COSTS, measured before the kernel was written
------------------------------------------------------------------
`n_block_size = 128` keys is the MMA M axis and the TMA box, so the smallest fetchable unit is 128
keys, while the budget was certified at page size g = 16. Measured on Qwen RULER-32k at the
certified lambda = 1 (`workspace/stage1/box_occupancy.py`): the selected 16-key pages are clustered
enough that 128-key boxes cost 1.82x the traffic, not the 8x worst case --

    g = 16 pages   kappa 0.392  eta 0.981  ->  1.43x     (what the budget certifies)
    128-key boxes  kappa 0.714  eta 1.000  ->  1.17x     (what THIS kernel can fetch)

so block-granular selection keeps a real but smaller win. Fetching 16-key pages into a 128-key tile
would need 8 TMA issues per tile instead of 1, and this kernel is issue-bound rather than
bandwidth-bound, so that trade is a measurement, not an obvious improvement. Block granularity
first; page-granular gather is the upside path, not the baseline.
"""
import os

import torch   # sf_to_cutlass_chunks only

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import Boolean, Float32, Int32, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05

from . import cute_dsl_compat as _dsl_compat

FP4 = cutlass.Float4E2M1FN
E4M3 = cutlass.Float8E4M3FN
F16 = cutlass.Float16
U8 = cutlass.Uint8
LOG2E = 1.4426950408889634

V_UNROLL = 8


# ---------------------------------------------------------------- ROUND-6 GATHER-BODY KNOBS
# Read ONCE at import.  Every one of them is a trace-time constant: an arm compiles exactly the
# code the corresponding hand-written variant would.
#
# ROUND-6 SHIP POINT: HM/HL/XR/PT DEFAULT TO 1.  All four are BIT-PRESERVING (fmax selects an
# operand and never rounds; the tail-first halving sum reproduces _bfly_sum's tree node for
# node; xr and pt move the same values to the same addresses), so the served output is
# unchanged: gather MD5(OUT) == 50eee1ad8878 with all four on, verified at every shape in
# r6c/gate_*.json.  Setting any of them to 0 reproduces the pre-round-6 kernel exactly, which
# is how the null was measured.
def _gk(name, d=0):
    return d            # the reference's round-6 ship defaults, frozen (no environment knobs)


G_MB = _gk("MB", 0)      # CLASS A  min_blocks_per_mp on the gather launch
G_KVD = _gk("KVD", 0)    # CLASS A  extra KV stages over the gather's 2*bpr+1 floor
G_HM = _gk("HM", 1)      # CLASS A  halving-butterfly warp max (fmax is reorder-EXACT)
G_HL = _gk("HL", 1)      # CLASS A  tail-first halving sum (reproduces _bfly_sum's tree)
G_XR = _gk("XR", 1)      # CLASS A  lane-parallel cross-warp folds, row_sum stays on lane q
G_PT = _gk("PT", 1)      # CLASS A  vector store for the P^T row
G_BPR = _gk("BPR", 1)    # CLASS B  blocks per handshake round on the gather
G_HLB = _gk("HLB", 0)    # CLASS B  plain halving sum (8,4,2,1,16) -- the scan's `vr`
# Jet-QSparse port v3.  CLASS A (same P values at the same B-operand addresses): the softmax thread that owns key k writes
# its n_q probabilities straight into the PV B operand at ((q, k % 16), 0, k // 16) -- K-major, so for a fixed q a
# warp's 32 keys are 64 contiguous bytes, one wavefront per store -- instead of staging P^T in sPT and moving it with
# a 256-thread coordinate copy after the barrier (measured 10% of a D256 and 22% of a D128 dense step).
G_DP = 1
# Jet-QSparse port v4.  CLASS A (same values, same addresses): the V dequant of a round is PHASED -- every code / scale load of
# the round first, then the converts, scales and stores -- so the loads issue back to back instead of each one
# waiting behind the previous chunk's store (the compiler cannot prove sVc and sV disjoint).
G_VP = 1
# Jet-QSparse port v5.  CLASS A (same values, same addresses), head_dim 256: the phased dequant ROTATES the quarter of the key's
# 128-B code row each 8-lane group reads (quarter (g + s) % 4 at slot s), so one load instruction of a warp touches
# 32 distinct banks (the cotiled order has 4 keys x the same 32 B -> 4-way conflicts); the matching store goes to the
# quarter's d-tile stage and the cotiled chunk of its 64-d half (rr = 2 m + half).
G_VQ = 1
# Jet-QSparse port v6.  The SCAN's list share per split is rounded up to whole rounds of bpr blocks (bpr 4-5 was sized for the
# reference's static 128-block splits; a runtime share of 4-8 blocks left up to 25% dead slots per CTA). Scan-only;
# the per-block statistics are unchanged up to the round max each block is referenced to.
G_SR = 1
# Ablations. These BREAK NUMERICS on purpose -- they exist to attribute the per-key-block
# cost, which measured ~9,300 cycles, identical to the prefill kernel despite decode's
# softmax and O rescale being 16x smaller. Something common to both dominates.
#   ABL=nov    skip the V dequant entirely (sV keeps whatever it had)
#   ABL=noscale  dequant but skip the f32 widen / scale / narrow round trip
#   ABL=nopv   skip the PV MMA
#   ABL=nosm   skip the cross-thread softmax reduction
#   ABL=noqk   skip the QK MMAs (leaves TMA + every handshake): the TMA ceiling
#   ABL=novtma the SCAN pass -- V and SFV are never FETCHED (nov only skips the dequant, so the
#              bytes still move). tx_count shrinks with them; combine with nov,nopv for a pure
#              "what does it cost to score every key" measurement.
ABL = set()
# `noo` (O rescale) and `nop` (P transpose) complete the attribution; ABL=nov,nosm,nopv,
# noo,nop leaves TMA + QK + the pipeline handshakes, i.e. the pure memory floor.

BLOCK = 16


def _vprint(kern, *a):
    if kern.verbose:
        print(*a)


def sf_to_cutlass_chunks(bscale: torch.Tensor) -> torch.Tensor:
    """[L, R, D//16] e4m3 row-major  ->  the byte order that
    tile_atom_to_shape_SF((R, D, L), 16) addresses.

    BlockScaledBasicChunk(16).layout = ((32,4),(16,4)):((16,4),(0,1))
      => byte_offset(mn, k) = 16*(mn%32) + 4*(mn//32) + (k//16)
      => one 512-B chunk is a row-major [32][4][4] array [mn%32][(mn%128)//32][k_sf%4]
    tile_to_shape(..., order=(2,1,3)) then orders chunks K-fastest, then MN, then L:
      GMEM order = [L][R/128][D/64][32][4][4].
    (This permutation was checked element-by-element against the stride formula.)"""
    L, R, NSF = bscale.shape
    D = NSF * BLOCK
    assert R % 128 == 0, "SF atom MN extent is 128 rows"
    assert D % 64 == 0, "SF atom K extent is 64 elements (= 4 SF)"
    x = bscale.reshape(L, R // 128, 4, 32, D // 64, 4)     # l, rb, i1, i0, kb, k1
    return x.permute(0, 1, 4, 3, 2, 5).contiguous()        # l, rb, kb, i0, i1, k1


def _sf_smem_layout(tiled_mma, mma_tiler_mnk, sf_vec_size, num_stages, *, is_a: bool,
                    k_insts=None, stage_stride=None):
    """``make_smem_layout_sf{a,b}`` with the instruction-k count DERIVED, and paddable.

    The library hardcodes ``mma_tile_inst_k = 4`` (blockscaled_layout.py:130, :195); with FP4's
    64-wide instruction that pins head_dim to 256. Deriving ``K // 64`` reproduces the library
    BYTE-IDENTICALLY at K=256 and is correct at K=128 (verified by printing both layouts).

    ``k_insts`` can override the derived count to PAD the region, and ``stage_stride`` lets a
    real (TMA-destination) layout carry a padded per-stage stride so both views agree on where
    stage i begins. Neither is needed today and both default to the real extent.

    Recorded because it cost a debugging cycle: the head_dim 128 fault was NOT this. Every
    tcgen05 SF copy atom (Cp4x32x128b, Cp2x64x128b, Cp128x128b) does move a fixed 2048 B against
    a 1024 B region at head_dim 128, which looks damning -- but padding SMEM and TMEM to four
    k-blocks changed nothing. Bisecting with the ablation flags showed the fault survived even
    with the QK MMA and every consumer removed, and disappeared only when the SF TMA loads were
    dropped: it was the SFV TMA box's 8-byte innermost extent. See mSFV in __call__.
    """
    inst_k = 256 // FP4.width                                  # 64
    n_k = k_insts if k_insts is not None else mma_tiler_mnk[2] // inst_k
    tiler_k = inst_k * n_k
    if is_a:
        tile_shape = (mma_tiler_mnk[0] // cute.size(tiled_mma.thr_id.shape), tiler_k)
    else:
        tile_shape = (cute.round_up(mma_tiler_mnk[1], 128), tiler_k)
    layout = cute.tile_to_shape(
        blockscaled_utils.BlockScaledBasicChunk(sf_vec_size).layout, tile_shape, (2, 1))
    tile_shape = cute.shape_div(tile_shape, (1, n_k))
    layout = cute.tiled_divide(layout, tile_shape)
    layout = cute.logical_divide(layout, ((128, sf_vec_size),))
    stride = stage_stride if stage_stride is not None else cute.cosize(cute.filter_zeros(layout))
    return cute.append(layout, cute.make_layout(num_stages, stride=stride))


def _bfly_max(v):
    """Full-warp butterfly max. Every lane ends with the warp's maximum."""
    for off in (16, 8, 4, 2, 1):
        v = cute.arch.fmax(
            v, cute.arch.shuffle_sync_bfly(v, offset=off, mask=-1, mask_and_clamp=31))
    return v


def _bfly_sum(v):
    for off in (16, 8, 4, 2, 1):
        v = v + cute.arch.shuffle_sync_bfly(v, offset=off, mask=-1, mask_and_clamp=31)
    return v


def _hb_plan(n):
    """Halving-butterfly plan for reducing a per-lane n-vector over all 32 lanes.

    `_bfly_*` above all-reduces ONE value in 5 shuffles, so reducing n of them costs 5n and
    then discards 31 of the 32 identical copies.  The halving butterfly instead exchanges only
    the half of the vector a lane is giving up: at the step with half-size k, lane l keeps the
    values whose index bit k is (l & k) and ships the rest to lane l^k.  That is k shuffles
    for a step, n-1 for the whole ladder, and it leaves query q in lane q -- which is where
    the cross-warp merge and the mBM/mBL publish want it anyway.

    Returns (halves, tails).  `halves` is n/2, n/4, ... 1 and consumes lane bits 0..log2(n)-1;
    `tails` is n, 2n, ... 16, the plain all-reduce steps that fold the lane bits left over once
    the vector is a scalar (none when n == 32).
    """
    assert 1 <= n <= 32 and (n & (n - 1)) == 0, f"n_q {n} must be a power of two <= 32"
    halves, k = [], n // 2
    while k >= 1:
        halves.append(k)
        k //= 2
    tails, o = [], n
    while o < 32:
        tails.append(o)
        o *= 2
    return tuple(halves), tuple(tails)


class NVFP4PagedDecodeSplitK:
    """One (key-split, slot, kv-head) per CTA.  head_dim == head_dim_v == 256."""

    @staticmethod
    def p_dtype_width():
        return F16.width

    def __init__(self, *, n_rep, num_kvheads, head_dim, max_blocks, n_heads_total, head_bytes,
                 page_scale, bt_stride, scan_mode=False, identity_list=False,
                 keys_per_split=16384, kv_stage=None, verbose=False, q_terms=1):
        # PAGED: the pool geometry and a FIXED split count (see the module docstring)
        self.n_heads_total = int(n_heads_total)
        self.head_bytes = int(head_bytes)
        self.page_scale = int(page_scale)
        self.bt_stride = int(bt_stride)
        self.identity_list = bool(identity_list)
        assert self.head_bytes == 128 * (head_dim // 2 + head_dim // 16 + 4)
        # head_dim: any whole number of FP4 instruction-k blocks (64). Nemotron-H is 128,
        # both Qwen3.6 models are 256. n_d_tile falls out as head_dim // 128.
        # % 128, not % 64: the V block-scale widening below converts EIGHT E4M3 scales per
        # vector op, and there are head_dim/16 of them per key, so head_dim/16 must be a multiple
        # of 8. 128 -> 8 scales (one op), 256 -> 16 (two). This was hardcoded to 16 and read 8
        # scales past the end of every key row at head_dim 128: an illegal instruction, surfacing
        # much later inside an unrelated Triton load_binary.
        assert head_dim % 128 == 0, f"head_dim must be a multiple of 128 (got {head_dim})"
        # head_dim 128 works since the SF SMEM/TMEM regions are padded to four k-blocks --
        # every tcgen05 SF copy atom moves a fixed 2048 B, and at 128 the real region is 1024.
        # See _sf_smem_layout. Bisected before the fix: (D=256, n_rep=16) passed, so it was
        # head_dim, not n_rep.

        # The Q tile index is `g` directly, which needs n_rep == the MMA's N.  MmaMXF4NVF4Op
        # wants N % 8 == 0 (mma.py:350-358).  Qwen3.6-35B is 16q/2kv -> n_rep = 8.
        # n_rep NEED NOT be a multiple of 8. MmaMXF4NVF4Op's N must be (mma.py:350-358), so the
        # MMA N is rounded up and the extra query columns are simply never stored -- each column
        # of S^T is an independent query, so padding columns cannot contaminate real ones.
        # CALLER CONTRACT: Q must then be laid out 8-ALIGNED PER KV-GROUP, i.e. kv-group g owns
        # rows [g*n_q, g*n_q + n_q) of the Q pack, because the Q tile index IS g. Qwen3.6-27B is
        # 24q/4kv -> n_rep 6, n_q 8, so the Q pack carries 32 rows of which 24 are real.
        assert 0 < n_rep <= 256, f"n_rep={n_rep} out of range"
        # SCAN MODE. The selector needs per-block (max, sum-exp) of the scores and NOTHING else.
        # Serving got them by setting keys_per_split = n_block_size so that a split IS a block and
        # the merge partials ARE the statistics -- which made the scan grid 131072 CTAs and cost
        # 4.91 ms against a 1.90 ms dense step (report_0819 §1.5). In scan mode the kernel runs at
        # the DEPLOYED split size and writes the statistics directly from the consumer, where they
        # already exist, and skips everything a scan does not need: V is never fetched, never
        # dequantised, the PV MMA does not run, and neither does the O rescale or the P transpose.
        # report_0819 §1.7 prices that stripped pass at 1.3856 ms, i.e. 0.729x of a dense step.
        self.scan_mode = bool(scan_mode)
        assert keys_per_split % 128 == 0

        self.head_dim = head_dim
        self.verbose = bool(verbose)
        self.n_rep, self.num_kvheads = n_rep, num_kvheads
        self.num_qheads = n_rep * num_kvheads
        self.n_q = ((n_rep + 7) // 8) * 8     # MMA N, rounded up to the 8 the op requires
        # Jet-QSparse port s2fast. q_precision="nvfp4x2": the QK MMA's N carries the query's two NVFP4 terms (rows [0, n_q) and
        # [n_q, 2 n_q) of the group's Q tile); everything after the score is per query (n_q). The scan keeps one term.
        self.q_terms = int(q_terms)
        assert self.q_terms in (1, 2), f"q_terms={q_terms}"
        assert self.q_terms == 1 or not scan_mode, "the scan keeps the single NVFP4 query"
        self.n_qk = self.q_terms * self.n_q
        self.keys_per_split = keys_per_split
        # The grid covers `grid_len` keys, NOT the whole pool. The scheduler knows every running
        # sequence's length on the HOST, so an exact bound is free -- whereas sizing the grid from
        # pool.max_len launches CTAs for keys no sequence has (16,384 of them at L=4096 in the
        # Triton kernel, measured worth 2.33x). CALLER CONTRACT: grid_len >= max(lens).
        # PAGED v2: the split count, the batch and the minimum blocks per split are RUNTIME arguments
        # BLOCKS PER HANDSHAKE ROUND. Kept at 1 -- 2 was MEASURED WORSE AT BOTH head_dims.
        # The hypothesis was that the per-key-block fixed costs (TMA group, s2t copy, the
        # s_full/mma_go/pv_done round trips, the 256-thread barrier) dominate, so amortising them
        # over two blocks would help; the CuTe decode runs at ~1200 GB/s at head_dim 128 against
        # ~2400 at 256, exactly the head_dim ratio, which looked like exactly that. It is not:
        #     head_dim 256, bpr 2 : 3x slower (SMEM forced kv_stage down to 2)
        #     head_dim 128, bpr 2 : 0.63-0.85x FA2 against 0.81-1.06x at bpr 1, 932 vs 1207 GB/s
        #       -- and here SMEM was NOT the constraint (145 KB of 232, kv_stage 5).
        # So the round's extra live state (tSrS2 is bpr*n_q registers per thread) and doubled
        # sV/sP/sPT/sSFVf traffic cost more than the halved handshakes save. The parameterised
        # path is retained because bpr=1 provably reproduces the single-block schedule (gated:
        # rel 3.688e-03 at D=256, identical to before the refactor) and it is the natural place
        # to retry if the fixed costs ever become dominant.
        # BLOCKS PER HANDSHAKE ROUND, SCAN ONLY.  Read the paragraph above as what it is:
        # a measurement of the GATHER.  The gather stages 101,376 B of V and had to drop
        # kv_stage to pay for bpr=2, and that is where "0.63-0.85x FA2 against 0.81-1.06x"
        # comes from.  Scan mode shrinks sV/sSFV/sP/sSFVf to one element each (`_z`) and
        # allocates 36,864 B at bpr=1, so the constraint does not exist on this path.  Two
        # paths share one constructor; the number above belongs to the other one.
        #
        # WHY 3 AND NOT 2.  bpr=2 is the optimum against the OLD softmax epilogue: on the
        # shipped kernel, bpr 1/2/3/4 measured scan/dense 0.693/0.530/0.563/0.597, a clean
        # minimum at 2, because the live-state cost is linear in bpr and overtakes the
        # 1-1/bpr saving immediately.  The r1/r2lb/f3b hunks below delete most of that
        # per-round live state (three [BPR*num_warps x n_q] SMEM walks become one lane
        # register each), which moves the optimum: with them, bpr 2/3/4 measure
        # 0.462/0.432/0.457 at B=64 and 0.445/0.413/0.439 at B=128.  Still a clean minimum,
        # now at 3.  THE OPTIMUM IS A FUNCTION OF THE EPILOGUE -- re-sweep it if the round
        # body ever changes again, and do not carry 2 or 3 forward as a constant.
        #
        # What bpr actually buys is NOT fewer barriers.  Halving the handshakes moved the
        # barrier stall 42.00 -> 41.35%, i.e. it fell in step with the duration rather than
        # faster; the term is a fixed fraction of warp-cycles on this kernel.  It buys ISSUE
        # RATE: N QK MMAs per commit give the scheduler independent work to cover the
        # TMEM/TMA latency (sm__throughput 29.8 -> 46.8%, IPC/smsp 0.25 -> 0.36,
        # long_scoreboard 30.8 -> 26.6%).  A kv_stage=5-at-bpr=1 control is a null (1.011x),
        # so it is the WIDER ROUND, not the deeper K prefetch.
        #
        # The publish is legal at any bpr: a round's sub-blocks share ONE reference (the
        # round max) and each keeps its OWN 4-warp sum, and the selector's
        # mass_b = exp2(m_b - M) * l_b is invariant to any reference common to the (m, l)
        # pair.  `verify_bpr_tail.py` is the gate this needs -- bench_prop's configs all land
        # on per in {8,16,128} so the "last round carries a fully dead sub-block" path is
        # unreachable there at ANY bpr.
        # ROUND 4.  The optimum MOVED AGAIN, from 3 to 5, because the halving
        # butterfly below deletes most of the round's issue cost, so the 1-1/bpr saving runs
        # further before bpr's linear live-state term catches it.
        # MEASURED, scan/dense at B=64 / L=131072 (B=128 in brackets):
        #   THIS body (`sv`: shipped schedule, halving reduce)
        #     bpr   2      3      4      5      6      8
        #         0.335  0.285  0.251  0.244  0.277  0.337  [0.315 0.264 0.230 0.223 0.256 0.315]
        #   the LOCAL-SOFTMAX variant (`lv`), which also deletes tSrS2 and one barrier
        #         0.333  0.318  0.275  0.259  0.278  0.290  [0.313 0.298 0.255 0.237 0.255 0.265]
        # Both are a clean minimum at 5, and `sv` wins there by 5.5%: the local-softmax
        # restructure is a NET TAX below bpr=6 even though it is what rescues bpr=8 (0.290
        # against 0.337) by taking bpr*n_q registers out of the round.  The optimum sits
        # below where that bites, so the simpler body ships.  On the shipped softmax
        # epilogue the same ladder was 0.693/0.530/0.563/0.597 (optimum 2) and after round
        # 3's hunks 0.691/0.462/0.432/0.457 (optimum 3).
        # THE OPTIMUM IS A FUNCTION OF THE EPILOGUE.  Re-sweep it; never carry it forward.
        #
        # THE CEILING, since it bounds this axis and round 3 could not reach past 8.
        # TMEM was the first wall: S is n_sbuf = 2*bpr buffers of 16 columns, so bpr=8 needs
        # 256 for S alone and the kernel's own assert fired at high water 296 of a 256-column
        # allocation.  Raising the allocation to 512 (see num_tmem_alloc_cols) clears it and
        # costs nothing, because the second CTA it would have bought does not exist -- 15.6%
        # sm__warps_active in every arm ever profiled.  The NEXT wall is dynamic SMEM:
        # kv_stage = 2*bpr+1 stages of K+SFK at 9,216 B each, so scan SMEM runs
        #     bpr   2      3      4      5      6      8      12
        #        56,320 74,752 94,208 112,640 132,096 169,984 245,760 B  (cap 232,448)
        # and bpr=12 fails at LAUNCH with CUDA_ERROR_INVALID_VALUE.  bpr <= 11 fits.
        #
        # WHY NOT ALWAYS 5.  `n_block_even = ceil(per/bpr)*bpr` and the LOAD warp fetches every
        # one of those blocks -- the rounded-up ones clamp onto a live index and are
        # dead-masked, but the TMA bytes still move -- so a CTA wastes
        # ceil(per/bpr)*bpr/per - 1 of its K traffic.  `per = blocks_per_split` is a
        # constructor-time constant and `ks` is in the driver's compile-cache key, so the
        # choice below is a trace-time constant fold.
        #     per = 128 (L >= 16384):  bpr 5 -> 130 blocks,  1.6% waste  -> take 5
        #     per =  16 (ks = 2048):   bpr 5 ->  20 blocks, 25.0% waste  -> fall back to 4
        #     per =   8 (L <=  8192):  bpr 5 ->  10 blocks, 25.0% waste  -> fall back to 4
        # 4 divides 8, 16 and 128 exactly, which is why it is the second rung and not 6.
        #
        # THE HALVING BUTTERFLY NEEDS n_q TO BE A POWER OF TWO (it consumes one LANE bit per
        # QUERY-index bit).  n_q = ceil(n_rep/8)*8 is 16 here and 8 on Qwen3.6-35B, but a model
        # with n_rep 24 lands on 24.  Gate, do not assert: a non-power-of-two n_q takes the
        # ORIGINAL per-query body, which is what shipped before this round and is still correct,
        # and bpr falls back to that body's optimum of 3 with it.
        self.lsq = self.scan_mode and (self.n_q & (self.n_q - 1)) == 0
        # ROUND-6.  The gather's own gate, with the SAME requirement as `lsq`: the halving
        # butterfly consumes one LANE bit per QUERY-index bit, so n_q must be a power of two
        # <= 32.  Nemotron is 16 and Qwen3.6-35B is 8; an n_rep-24 model lands on 24 and takes
        # the original per-query body, which is correct and is what ships today.
        _gh = (not self.scan_mode) and (self.n_q & (self.n_q - 1)) == 0 and self.n_q <= 32
        self.ghm = _gh and bool(G_HM)
        self.ghl = _gh and bool(G_HL)
        self.ghlb = _gh and bool(G_HLB)
        self.ghb = self.ghm or self.ghl or self.ghlb
        # XR only needs "query q rides on lane q", i.e. n_q <= 32.  It does not need a power
        # of two -- nothing in it halves a vector.
        self.gxr = (not self.scan_mode) and bool(G_XR) and self.n_q <= 32
        # 128 bits is the generic ld/st width; n_q F16 lanes go out in that many chunks.
        self.gpt = ((not self.scan_mode) and bool(G_PT)
                    and self.n_q % (128 // self.p_dtype_width()) == 0)
        self.gdp = (not self.scan_mode) and bool(G_DP)
        self.gvp = (not self.scan_mode) and bool(G_VP)
        self.gvq = self.gvp and bool(G_VQ) and head_dim == 256
        _per = keys_per_split // 128          # == self.blocks_per_split, asserted below
        self.bpr = 3 if self.scan_mode else max(1, G_BPR)
        if self.lsq:
            self.bpr = 1
            for _b in (5, 4, 3, 2):           # measured-fastest first, 2% waste budget
                if -(-_per // _b) * _b * 100 <= _per * 102:
                    self.bpr = _b
                    break

        self.n_sbuf = 2 * self.bpr            # S buffers: BPR in flight + BPR being reduced
        # The consumer holds BPR stages pending PV plus BPR already QK'd, so a prefetch
        # slot needs 2*BPR + 1.
        # ROUND-5.  2*bpr+1 is the DEADLOCK FLOOR (the consumer holds BPR stages pending PV
        # plus BPR already QK'd), not a tuning point -- but the scan can afford to prefetch
        # DEEPER than the floor, and after `vr` deleted 42% of the round's instructions the K
        # prefetch is what the round waits on.  Measured (scan device time at
        # L=131072, B=64 / B=128, against the same file at the floor):
        #     THIS body (ten warps):  +4 -> -1.65% / -1.69%,  +8 -> -1.16% / -1.39%
        #     six-warp body:          +2 -> -0.69% / -0.66%,  +4 -> -1.93% / -1.95%
        # so +4 is the ladder's minimum on both CTA shapes, and ncu agrees (603,680 ns at +4 vs
        # 607,648 at +8 and 613,088 at the floor).  On the SHIPPED bpr=3 body the same +2 was
        # only -0.31% / -0.36% -- a hunk whose value GREW with the body.  Carry the
        # DELTA, never the number 9: the floor at bpr=5 is 11 and 9 would not even be legal.
        # It is shape-dependent: at B=32 / L=32768 (128 CTAs, not 1024) it is -0.13%, a null.
        # The mechanism is that with one CTA per SM and 15.6% warps_active there is nothing but
        # the pipeline depth to hide K's latency with -- see the round-5 run-log entry.
        # CEILING: AT head_dim 128 a scan stage is K + SFK = 9,216 B and the rest of the scan's
        # SharedStorage is ~11 KB, so the 232,448 B dynamic cap allows 24 stages.  Both numbers
        # are head_dim-DEPENDENT and the "24" was long written here as if it were not -- see the
        # derived clamp below.  Past the cap the kernel does not assert -- it fails at LAUNCH
        # with CUDA_ERROR_INVALID_VALUE (round 4's bpr=12) -- hence the clamp and the size
        # assert on SharedStorage below.
        _kv_floor = 2 * self.bpr + 1
        # ROUND-6 KVD.  The gather's floor is THREE stages against the scan's eleven, and a
        # gather stage is K+SFK+Vc+SFV = 18,432 B against the scan's 9,216.  Deeper prefetch is
        # bit-preserving (same bytes, same order; only the SMEM stage index moves) but it is
        # NOT free: at 4 stages the CTA passes 116,224 B and the second CTA per SM -- which on
        # this kernel, unlike the scan, actually exists -- is gone.  Swept against MB.
        # SCAN-STAGE CEILING -- DERIVED, not the literal 24 it replaced.  That constant was the
        # head_dim 128 answer baked in as a number: a scan stage is K + SFK = 128*(D/2 + D/16) B,
        # which is 9,216 at D128 but DOUBLES to 18,432 at D256, so the literal permitted 13
        # stages there -- 250,880 B against a 232,448 B cap -- and the kernel could not LAUNCH at
        # all on either Qwen 3.6 model (both are head_dim 256).  That is what forced the isolated
        # `shadow_d256` source fork with its hand-set cap of 11 on 2026-09-12, and why no Qwen
        # decode number was ever produced by the live kernel.
        #
        # Both constants below are MEASURED, not estimated.  Two D256 points from this kernel's
        # own SMEM print, 13 stages -> 250,880 B and 12 -> 232,448 B, give a per-stage delta of
        # exactly 18,432 and an intercept of 250,880 - 13*18,432 = 11,264 B, which is precisely
        # the scan's fixed SharedStorage as documented above.  So:
        #     D128 -> (232448 - 11264) // 9216  = 24   (unchanged; floor+4 is 13-15 in practice)
        #     D256 -> (232448 - 11264) // 18432 = 12   (one stage DEEPER than the shadow's 11)
        # The SharedStorage size assert below stays as the backstop: this arithmetic predicts,
        # that one measures.  Re-derive both numbers if the scan's fixed allocations change.
        _scan_stage_b = 128 * (head_dim // 2 + head_dim // 16 + 4)     # v2: + the TMA'd fp32 row scales
        _scan_stage_max = (232448 - 11264) // _scan_stage_b
        self.kv_stage = kv_stage if kv_stage else (
            min(_kv_floor + 4, _scan_stage_max) if self.scan_mode
            else (_kv_floor + G_KVD))
        # bpr > 1 DEADLOCKS on a shallower pipeline: the consumer holds BPR stages
        # pending PV plus BPR already QK'd.  The default above computes it and no
        # caller in the tree passes kv_stage, but an explicit one must not sneak under.
        assert self.kv_stage >= 2 * self.bpr + 1, \
            f"kv_stage {self.kv_stage} < 2*bpr+1 = {2 * self.bpr + 1}"

        self.ab_dtype, self.sf_dtype = FP4, E4M3
        self.p_dtype = F16                    # P and dequantised V
        self.acc_dtype = Float32
        self.sf_vec_size = 16
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape_mnk = (1, 1, 1)

        self.n_block_size = 128               # KEYS per MMA -- the M axis
        # SPARSE sizing. A split still owns a fixed number of LIST SLOTS, not a key range, so the
        # grid is unchanged and the merge's trip count arithmetic carries over verbatim.
        self.blocks_per_split = keys_per_split // self.n_block_size
        # the adaptive bpr above computed this before n_block_size existed
        assert not self.lsq or self.blocks_per_split == _per, \
            (self.blocks_per_split, _per)
        # The index list is provisioned for the WHOLE pool: report_0813 §12.4 measured the union
        # p99 at 0.758-1.000 of the cache, so a smaller list would overflow at p99. The saving
        # here is bandwidth, never capacity.
        self.max_blocks = int(max_blocks)           # PAGED: the block-table / list width
        mma_inst_k = 256 // FP4.width         # 64
        # QK: A = K [128 keys, 256 d], B = Q [n_q, 256 d] (q_terms 2: [2 n_q, 256 d], the two terms stacked)
        self.mma_inst_qk = (128, self.n_qk, mma_inst_k)
        self.k_insts = head_dim // mma_inst_k        # 4 at D=256, 2 at D=128
        self.mma_tiler_qk = (128, self.n_qk, mma_inst_k * self.k_insts)
        n_sfb = ((self.n_qk + 127) // 128) * 128                     # 128
        self.mma_inst_sfq = (128, n_sfb, mma_inst_k)
        self.mma_tiler_sfq = (128, n_sfb, mma_inst_k * self.k_insts)
        # PV: A = V^T [128 d, 128 keys] MN-major, B = P^T [n_q, 128 keys] K-major
        self.d_tile = min(128, head_dim)
        self.n_d_tile = head_dim // self.d_tile                      # 2 at 256, 1 at 128
        self.mma_tiler_pv = (self.d_tile, self.n_q, self.n_block_size)

        assert not self.scan_mode or self.n_q <= 32, \
            "lane-parallel cross-warp reduce puts query q on lane q"
        # ---- schedule ---------------------------------------------------------
        # EIGHT compute warps, not four. The V dequant is 33% of runtime and the P transpose
        # another 8%, and both are pure instruction throughput over a 128-key tile -- with only
        # 4 warps there is also just one warp per scheduler, so any stall is unhidden. Threads
        # 0..127 keep the TMEM-bound work (one thread per key row, which the tcgen05 lane
        # mapping fixes at 128); all 256 do the dequant and the transpose.
        self.compute_warp_ids = (0, 1, 2, 3, 4, 5, 6, 7)
        self.mma_warp_id = 8
        self.load_warp_id = 9
        self.threads_per_cta = 32 * 10
        self.num_compute_threads = 256
        self.softmax_threads = 128            # ONE THREAD PER KEY ROW
        self.num_warps = 4                    # warps that reduce into sRedM/sRedL
        self.tmem_alloc_bar_id = 1
        self.compute_bar_id = 2
        self.softmax_bar_id = 3
        self.buffer_align_bytes = 1024

        # ---- TMEM map (fp32 columns) -- asserted for real at trace time -------
        # S is DOUBLE BUFFERED so QK(n+1) can be issued while block n is still being reduced.
        self.tmem_s = 0                       # S^T, n_sbuf buffers
        # q_terms 2: an S buffer holds both terms' columns (2 n_q); q_terms 1 keeps the shipped 16
        self.tmem_s_stride = 16 if self.q_terms == 1 else max(16, ((self.n_qk + 15) // 16) * 16)
        self.tmem_o = self.n_sbuf * self.tmem_s_stride
        _o_cols = ((self.n_d_tile * self.n_q + 15) // 16) * 16
        self.tmem_sfk = self.tmem_o + _o_cols
        self.tmem_sfq = self.tmem_sfk + 16
        # 128, not 512: TMEM is 512 columns per SM, so a small allocation is what would let a
        # second CTA co-reside. Must be a power of two (tmem_allocator.py:165-183).
        _hi = self.tmem_sfq + 16
        # 512 IS REACHABLE, AND IT IS WHAT bpr=8 HIT.  S is n_sbuf = 2*bpr buffers of 16
        # columns, so bpr=8 needs 256 for S alone and SFK/SFQ have nowhere to go -- the
        # kernel's own assert fired at high water 296 of 256.  TMEM is 512 columns per SM and
        # the allocation must be a power of two (tmem_allocator.py:165-183), so 512 is legal;
        # it costs the second CTA, which round 3 measured DOES NOT EXIST on this kernel
        # (sm__warps_active pinned at 15.6% = 320/2048 threads in every arm ever profiled).
        # ARITHMETICALLY INERT below bpr=8: for every _hi <= 256 this is the old expression.
        # The gather is bpr=1 (_hi = 80) and cannot reach either new branch.
        self.num_tmem_alloc_cols = 128 if _hi <= 128 else (256 if _hi <= 256 else 512)

        # ---- mbarriers --------------------------------------------------------
        self.mbar_q_full = 0       # TMA -> MMA, one-shot Q/SFQ load
        self.mbar_s_full = 1       # MMA -> compute, 1 arrival, TWO (block parity)
        self.mbar_mma_go = 3       # compute -> MMA, 128 arrivals, TWO (block parity)
        self.mbar_pv_done = 5      # MMA -> compute, 1 arrival: PV(n-1) has retired
        self.mbar_o_full = 6       # MMA -> compute, 1 arrival
        self.mbar_total = 7

    # ==================================================================== host
    @cute.jit
    def __call__(self, ptr_qc, ptr_sfq, ptr_gq,
                 ptr_kc, ptr_sfk, ptr_gk,
                 ptr_vc, ptr_sfv, ptr_gv,
                 ptr_bt, ptr_req, ptr_lens, ptr_blkidx, ptr_blkcnt,
                 ptr_po, ptr_pm, ptr_pl, ptr_bm, ptr_bl,
                 htot: cutlass.Constexpr, batch: Int32, bt_rows: Int32, num_splits: Int32, min_per: Int32,
                 sm_scale: Float32, stream):
        D = self.head_dim
        B, HKV = batch, self.num_kvheads
        NQ, NSPL = self.n_q, num_splits
        NH, HB = self.n_heads_total, self.head_bytes

        # ---- Q ----------------------------------------------------------------
        # FP4 strides are in FP4 ELEMENTS (2x the uint8 strides).
        mQ = cute.make_tensor(ptr_qc, cute.make_layout((htot, D, B), stride=(D, 1, htot * D)))
        # SFQ is the B-side SF: its MN atom extent is 128 whatever N is, so the host hands us a
        # 128-row chunk-ordered block per (batch, kv-head).
        mSFQ = cute.make_tensor(
            ptr_sfq, blockscaled_utils.tile_atom_to_shape_SF((self.n_qk, D, B * HKV), self.sf_vec_size))
        mGQ = cute.make_tensor(ptr_gq, cute.make_layout((htot, B), stride=(1, htot)))

        # ---- K / V pool, PAGED: one [128-row] region per (page, K|V, kv-head), stride HB --------
        # FP4 strides are in FP4 ELEMENTS: a row is D elements (D/2 bytes), a region is 2*HB elements.
        mK = cute.make_tensor(ptr_kc, cute.make_layout(((128, NH), D, 1), stride=((D, 2 * HB), 1, 0)))
        # K's scales are chunk-ordered per region: tile_atom_to_shape_SF((128*NH, D, 1)) is
        # (((32,4),NH),((16,4),D/64),(1,1)):(((16,4),128*D/16),((0,1),512),(0,0)) -- the SF of NH
        # stacked 128-row tiles; the tile stride becomes the region stride HB.
        mSFK = cute.make_tensor(ptr_sfk, cute.make_layout(
            (((32, 4), NH), ((16, 4), D // 64), (1, 1)),
            stride=(((16, 4), HB), ((0, 1), 512), (0, 0))))
        # 64-bit region stride: region * HB exceeds 2^31 on a real engine pool (100+ GB)
        mGK = cute.make_tensor(ptr_gk, cute.make_layout((128, NH), stride=(1, cutlass.Int64(HB // 4))))
        # V is read by SOFTWARE. uint8 view for the TMA (TMA has no sub-byte element type), and
        # the dequant recasts the SMEM pointer to FP4 so offsets become element offsets.
        mVc = cute.make_tensor(ptr_vc, cute.make_layout(((128, NH), D // 2, 1), stride=((D // 2, HB), 1, 0)))
        # SFV is TMA'd as a FLAT 1-D run, not a (keys, D/16) box. A TMA tile's innermost extent
        # must be at least 16 BYTES; D/16 E4M3 scales is exactly 16 B at head_dim 256 and only
        # 8 B at 128, which produced a malformed descriptor and an ILLEGAL_INSTRUCTION at launch
        # (SFK is unaffected -- it is chunk-ordered in 512 B chunks). One key block's scales are
        # 128*(D/16) CONTIGUOUS bytes, so flattening makes the innermost extent 1024 B at D=128
        # and 2048 B at D=256 -- comfortably legal at both, and the software reader below already
        # indexes this region flat.
        mSFV = cute.make_tensor(ptr_sfv, cute.make_layout(((128 * (D // 16), NH), 1), stride=((1, HB), 0)))
        mGV = cute.make_tensor(ptr_gv, cute.make_layout((128, NH), stride=(1, cutlass.Int64(HB // 4))))
        # v2: the same fp32 row scales as a TMA source -- a region's 128 floats are one contiguous 512 B run at
        # its tail, so a block's K (and V) row scales ride its pipeline stage instead of being loaded by every
        # consumer thread through the block table (a dependent GMEM chain measured at 28% of a dense step)
        mGS = cute.make_tensor(ptr_gk, cute.make_layout(((128, NH), 1), stride=((1, HB // 4), 0)))

        # PAGED: the block table, raw slot ids [B, >= max_blocks]
        mBT = cute.make_tensor(ptr_bt, cute.make_layout((bt_rows, self.max_blocks), stride=(self.bt_stride, 1)))
        # decode row b's block-table row (the engine's per-token request index)
        mReq = cute.make_tensor(ptr_req, cute.make_layout((B,), stride=(1,)))
        mLens = cute.make_tensor(ptr_lens, cute.make_layout((B,), stride=(1,)))
        # SPARSE: the ordered list of KV BLOCK indices this (batch, kv-head) must visit, and how
        # many are live. Sized [B, HKV, max_blocks]; entries >= mBlkCnt are never read because the
        # consumer dead-masks on `blk < n_sel`, so the tail needs no sentinel value.
        MAXB = self.max_blocks
        mBlkIdx = cute.make_tensor(
            ptr_blkidx, cute.make_layout((B, HKV, MAXB), stride=(HKV * MAXB, MAXB, 1)))
        mBlkCnt = cute.make_tensor(
            ptr_blkcnt, cute.make_layout((B, HKV), stride=(HKV, 1)))
        # SCAN MODE outputs: per-block (max, sum-exp) per query row, [B, HKV, MAXB, NQ]. Indexed
        # by the GLOBAL block rather than by split, so the selector reads one contiguous run per
        # (sequence, kv-head) whatever split geometry produced it. The pointers are always bound
        # -- a real allocation in both modes, so the signature does not fork -- but written only
        # when self.scan_mode, and only for live blocks.
        mBM = cute.make_tensor(ptr_bm, cute.make_layout(
            (B, HKV, MAXB, NQ), stride=(HKV * MAXB * NQ, MAXB * NQ, NQ, 1)))
        mBL = cute.make_tensor(ptr_bl, cute.make_layout(
            (B, HKV, MAXB, NQ), stride=(HKV * MAXB * NQ, MAXB * NQ, NQ, 1)))

        # ---- partials: [B*HKV*NSPL, NQ, D] ------------------------------------
        n_part = B * HKV * NSPL
        mPO = cute.make_tensor(ptr_po, cute.make_layout((NQ, D, n_part), stride=(D, 1, NQ * D)))
        mPM = cute.make_tensor(ptr_pm, cute.make_layout((NQ, n_part), stride=(1, NQ)))
        mPL = cute.make_tensor(ptr_pl, cute.make_layout((NQ, n_part), stride=(1, NQ)))

        # ---- tiled MMAs -------------------------------------------------------
        tiled_mma_qk = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.ab_dtype, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            self.sf_dtype, self.sf_vec_size, self.cta_group, self.mma_inst_qk[:2])
        tiled_mma_sfq = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.ab_dtype, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            self.sf_dtype, self.sf_vec_size, tcgen05.CtaGroup.ONE, self.mma_inst_sfq[:2])
        tiled_mma_pv = sm100_utils.make_trivial_tiled_mma(
            self.p_dtype, tcgen05.OperandMajorMode.MN, tcgen05.OperandMajorMode.K,
            self.acc_dtype, self.cta_group, self.mma_tiler_pv[:2],
            tcgen05.OperandSource.SMEM)
        cl_vmnk = cute.tiled_divide(cute.make_layout(self.cluster_shape_mnk),
                                    (tiled_mma_qk.thr_id.shape,))
        cl_sfq_vmnk = cute.tiled_divide(cute.make_layout(self.cluster_shape_mnk),
                                        (tiled_mma_sfq.thr_id.shape,))

        # ---- SMEM layouts -----------------------------------------------------
        k_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma_qk, self.mma_tiler_qk, self.ab_dtype, self.kv_stage)
        q_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_qk, self.mma_tiler_qk, self.ab_dtype, 1)
        # The padded/real split below is retained because it is free (SF_K_PAD == k_insts makes
        # the two views identical) and because the plumbing is the natural place to reintroduce
        # padding if a future SF copy atom needs it. It is NOT needed today: the head_dim 128
        # fault was the SFV TMA box, not the s2t atom. Measured both ways at D=128 -- SF_K_PAD
        # 4 and 2 give the same rel = 3.608e-03 -- so the smaller one is kept.
        SF_K_PAD = self.k_insts        # no padding needed -- see the note above
        sfk_pad_staged = _sf_smem_layout(
            tiled_mma_qk, self.mma_tiler_qk, self.sf_vec_size, self.kv_stage,
            is_a=True, k_insts=SF_K_PAD)
        sfq_pad_staged = _sf_smem_layout(
            tiled_mma_qk, self.mma_tiler_qk, self.sf_vec_size, 1,
            is_a=False, k_insts=SF_K_PAD)
        _sfk_stage_stride = cute.cosize(cute.filter_zeros(
            cute.slice_(sfk_pad_staged, (None, None, None, 0))))
        _sfq_stage_stride = cute.cosize(cute.filter_zeros(
            cute.slice_(sfq_pad_staged, (None, None, None, 0))))
        sfk_smem_layout_staged = _sf_smem_layout(
            tiled_mma_qk, self.mma_tiler_qk, self.sf_vec_size, self.kv_stage, is_a=True,
            stage_stride=_sfk_stage_stride)
        sfq_smem_layout_staged = _sf_smem_layout(
            tiled_mma_qk, self.mma_tiler_qk, self.sf_vec_size, 1, is_a=False,
            stage_stride=_sfq_stage_stride)
        # V^T is the PV A operand; the n_d_tile "stages" are the two 128-d halves of head_dim.
        # BPR sub-blocks x n_d_tile halves of head_dim, indexed (j * n_d_tile + dt).
        v_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma_pv, self.mma_tiler_pv, self.p_dtype, self.n_d_tile * self.bpr)
        p_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma_pv, self.mma_tiler_pv, self.p_dtype, self.bpr)

        k_smem_layout = cute.slice_(k_smem_layout_staged, (None, None, None, 0))
        q_smem_layout = cute.slice_(q_smem_layout_staged, (None, None, None, 0))
        sfk_smem_layout = cute.slice_(sfk_smem_layout_staged, (None, None, None, 0))   # TMA
        sfq_smem_layout = cute.slice_(sfq_smem_layout_staged, (None, None, None, 0))   # TMA
        sfk_pad_layout = cute.slice_(sfk_pad_staged, (None, None, None, 0))            # s2t/TMEM
        sfq_pad_layout = cute.slice_(sfq_pad_staged, (None, None, None, 0))

        # Raw V codes / V scales: PLAIN staged layouts, TMA'd as uint8 / e4m3.
        vc_smem_layout_staged = cute.make_layout(
            (self.n_block_size, D // 2, self.kv_stage),
            stride=(D // 2, 1, self.n_block_size * (D // 2)))
        _sfv_tile = self.n_block_size * (D // 16)      # one key block's scales, flat
        sfv_smem_layout_staged = cute.make_layout(
            (_sfv_tile, self.kv_stage), stride=(1, _sfv_tile))
        vc_smem_layout = cute.slice_(vc_smem_layout_staged, (None, None, 0))
        sfv_smem_layout = cute.slice_(sfv_smem_layout_staged, (None, 0))
        gs_smem_layout_staged = cute.make_layout((self.n_block_size, self.kv_stage), stride=(1, self.n_block_size))
        gs_smem_layout = cute.slice_(gs_smem_layout_staged, (None, 0))

        # ---- TMA atoms --------------------------------------------------------
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mnk,
                                                      tiled_mma_qk.thr_id)
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mnk,
                                                      tiled_mma_qk.thr_id)
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(self.cluster_shape_mnk,
                                                          tiled_mma_qk.thr_id)
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mK, k_smem_layout, self.mma_tiler_qk, tiled_mma_qk, cl_vmnk.shape)
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, mQ, q_smem_layout, self.mma_tiler_qk, tiled_mma_qk, cl_vmnk.shape)
        tma_atom_sfk, tma_tensor_sfk = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, mSFK, sfk_smem_layout, self.mma_tiler_qk, tiled_mma_qk, cl_vmnk.shape,
            internal_type=cutlass.Int16)                 # MANDATORY for SF
        tma_atom_sfq, tma_tensor_sfq = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op, mSFQ, sfq_smem_layout, self.mma_tiler_sfq, tiled_mma_sfq,
            cl_sfq_vmnk.shape, internal_type=cutlass.Int16)
        tma_atom_vc, tma_tensor_vc = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mVc, vc_smem_layout,
            (self.n_block_size, D // 2))
        tma_atom_sfv, tma_tensor_sfv = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mSFV, sfv_smem_layout, (_sfv_tile,))
        tma_atom_gs, tma_tensor_gs = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mGS, gs_smem_layout, (self.n_block_size,))

        # ABL=nosf drops the two SMALL transfers (SFK 2 KB, SFV 2 KB) from the group. They are
        # 11% of the bytes but 50% of the TRANSACTIONS, so the size of the resulting speedup
        # separates "bound by bytes" from "bound by per-transaction cost". tx_count must shrink
        # with them or the mbarrier never completes.
        # A conditional EXPRESSION, not an `if`. `__call__` is @cute.jit, so a statement-level
        # `if` here is traced into a DSL conditional and `kv_tx` comes out a dynamic Boolean-
        # dependent value -- it printed as "tx_count = ?" and then failed at the first use.
        # EXPRESSIONS ONLY, per the note above: a statement-level `if` here is traced into a DSL
        # conditional and kv_tx becomes dynamic -- it prints as "tx_count = ?" and dies at first
        # use. (Written as an `if` first; the file had already documented the failure.)
        _sf_tx = (0 if "nosf" in ABL else
                  cute.size_in_bytes(self.sf_dtype, sfk_smem_layout)
                  + (0 if ("novtma" in ABL or self.scan_mode)
                     else cute.size_in_bytes(self.sf_dtype, sfv_smem_layout)))
        # ABL=novtma is the SCAN pass: V and its scales are not fetched AT ALL (ABL=nov only
        # skips the dequant, so the bytes still move and the measurement is meaningless as a scan
        # cost). Like nosf, tx_count must shrink with the dropped copies or the mbarrier waits
        # forever for bytes nobody sends.
        _v_tx = (0 if ("novtma" in ABL or self.scan_mode)
                 else cute.size_in_bytes(U8, vc_smem_layout))
        # ABL=noktma models a STORE-P pass 2: K and SFK are never fetched, because the scores
        # would come back from HBM instead of being recomputed. Combined with noqk,nosm it is an
        # upper bound on what store-P could save, before paying for the P traffic itself.
        _k_tx = (0 if "noktma" in ABL
                 else cute.size_in_bytes(self.ab_dtype, k_smem_layout))
        _sfk_tx = (0 if ("nosf" in ABL or "noktma" in ABL)
                   else cute.size_in_bytes(self.sf_dtype, sfk_smem_layout))
        _gs_tx = cute.size_in_bytes(Float32, gs_smem_layout) * (1 if self.scan_mode else 2)
        kv_tx = (_k_tx + _v_tx + (_sf_tx - (0 if "nosf" in ABL else
                                            cute.size_in_bytes(self.sf_dtype, sfk_smem_layout)))
                 + _sfk_tx + _gs_tx)
        q_tx = (cute.size_in_bytes(self.ab_dtype, q_smem_layout)
                + cute.size_in_bytes(self.sf_dtype, sfq_smem_layout))
        self.num_tma_load_bytes = kv_tx
        self.q_tma_bytes = q_tx

        # ---- SMEM struct ------------------------------------------------------
        kv_stage, mbar_total = self.kv_stage, self.mbar_total
        k_size = cute.cosize(k_smem_layout_staged.outer)
        q_size = cute.cosize(q_smem_layout_staged.outer)
        sfk_size = cute.cosize(sfk_pad_staged)   # PADDED: the s2t atom writes all of it
        sfq_size = cute.cosize(sfq_pad_staged)
        v_size = cute.cosize(v_smem_layout_staged.outer)
        p_size = cute.cosize(p_smem_layout_staged.outer)
        vc_size = cute.cosize(vc_smem_layout_staged)
        sfv_size = cute.cosize(sfv_smem_layout_staged)
        # SCAN MODE OCCUPANCY. The V staging is 129024 of the kernel's 188416 B of SMEM, which
        # pins it at ONE CTA per SM (cap 232448). A scan touches none of it: V is never fetched,
        # never dequantised, and the PV MMA never runs. Shrinking these to a single element drops
        # the footprint to ~59 KB and lets THREE CTAs share an SM. The layouts and TMA atoms are
        # still built -- they are pure address arithmetic and nothing executes through them -- so
        # only the buffers that are genuinely written need to be full size.
        _sc = self.scan_mode
        def _z(n):
            return 1 if _sc else n          # MemRange of 0 is not a legal struct field
        nbs, nq_c, bpr = self.n_block_size, self.n_q, self.bpr
        gdp = self.gdp
        n_sf = D // 16                       # E4M3 block scales per key
        nwarp = self.num_warps
        ab_dtype, sf_dtype, p_dtype = self.ab_dtype, self.sf_dtype, self.p_dtype
        align = self.buffer_align_bytes

        @cute.struct
        class SharedStorage:
            kv_pipeline_array_ptr: cute.struct.MemRange[cutlass.Int64, kv_stage * 2]
            mbar_ptr: cute.struct.MemRange[cutlass.Int64, mbar_total]
            tmem_holding_buf: Int32
            sRedM: cute.struct.MemRange[Float32, bpr * nwarp * nq_c]
            sRedL: cute.struct.MemRange[Float32, bpr * nwarp * nq_c]
            # V's E4M3 block scales widened to f32 AND premultiplied by the per-key gscale, once
            # per key block. A SCALAR e4m3 -> f32 lowers to `nvgpu.cvt_fpext`, which demands a
            # 32-bit-aligned 1-D vector operand and fails IR verification on one element; doing
            # it as 8-wide vectors here is both legal and 16x less work than per-chunk.
            sSFVf: cute.struct.Align[cute.struct.MemRange[p_dtype, _z(bpr * nbs * n_sf)], align]
            # P^T staging, PLAIN [key, q]. The PV B operand's SMEM layout is an
            # MMA-format 4-mode swizzled layout whose linearisation order is not (q, key),
            # so it cannot be indexed by coordinate from the key-owning thread. Stage the
            # transpose here, then move it with the same coordinate-partition machinery
            # the V dequant uses. 1024 fp16 = 8 elements per thread; the cost is noise.
            sPT: cute.struct.Align[cute.struct.MemRange[p_dtype, 1 if gdp else _z(bpr * nbs * nq_c)], align]
            sQ: cute.struct.Align[cute.struct.MemRange[ab_dtype, q_size], align]
            sSFQ: cute.struct.Align[cute.struct.MemRange[sf_dtype, sfq_size], align]
            sK: cute.struct.Align[cute.struct.MemRange[ab_dtype, k_size], align]
            sSFK: cute.struct.Align[cute.struct.MemRange[sf_dtype, sfk_size], align]
            sVc: cute.struct.Align[cute.struct.MemRange[U8, _z(vc_size)], align]
            sSFV: cute.struct.Align[cute.struct.MemRange[sf_dtype, _z(sfv_size)], align]
            sV: cute.struct.Align[cute.struct.MemRange[p_dtype, _z(v_size)], align]
            sP: cute.struct.Align[cute.struct.MemRange[p_dtype, _z(p_size)], align]
            # v2: per-stage fp32 row scales of the block's K and V regions (TMA destinations)
            sGK: cute.struct.Align[cute.struct.MemRange[Float32, nbs * kv_stage], 128]
            sGV: cute.struct.Align[cute.struct.MemRange[Float32, _z(nbs * kv_stage)], 128]

        self.shared_storage = SharedStorage
        _vprint(self, f"[nvfp4-decode] kv tx_count = {kv_tx} B/stage (x{kv_stage}), q tx = {q_tx} B")
        _vprint(self, f"[nvfp4-decode] SMEM = {SharedStorage.size_in_bytes()} B (cap 232448 on sm_100)")
        assert SharedStorage.size_in_bytes() <= 232448, (
            f"SMEM {SharedStorage.size_in_bytes()} B over the sm_100 dynamic "
            f"cap 232448 -- this fails at LAUNCH, not here, without the assert")
        _vprint(self, f"[nvfp4-decode] R6 scan={int(self.scan_mode)} mb={G_MB} kvd={G_KVD} "
              f"hm={int(self.ghm)} hl={int(self.ghl)} hlb={int(self.ghlb)} "
              f"xr={int(self.gxr)} pt={int(self.gpt)} bpr={self.bpr} "
              f"kv_stage={self.kv_stage}")

        self.kernel(
            tiled_mma_qk, tiled_mma_sfq, tiled_mma_pv,
            tma_atom_k, tma_tensor_k, tma_atom_q, tma_tensor_q,
            tma_atom_sfk, tma_tensor_sfk, tma_atom_sfq, tma_tensor_sfq,
            tma_atom_vc, tma_tensor_vc, tma_atom_sfv, tma_tensor_sfv, tma_atom_gs, tma_tensor_gs,
            mGQ, mGK, mGV, mBT, mReq, mLens, mBlkIdx, mBlkCnt, mPO, mPM, mPL,
            k_smem_layout_staged, q_smem_layout_staged,
            sfk_pad_staged, sfq_pad_staged,
            sfk_smem_layout_staged, sfq_smem_layout_staged,
            vc_smem_layout_staged, sfv_smem_layout_staged,
            v_smem_layout_staged, p_smem_layout_staged, gs_smem_layout_staged,
            mBM, mBL,
            num_splits, min_per, sm_scale,
        ).launch(
            grid=(num_splits, 1, B * HKV),
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            # LOAD-BEARING, NOT A TUNING KNOB.  Delete this line and the scan kernel below
            # is +42% (B=64) / +43% (B=128) -- SLOWER than before any of round 3's hunks.
            # Mechanism: ptxas sees a 320-thread CTA and shrinks it from 161 registers to 78
            # to buy 2 CTAs/SM, the live fragments spill (short_scoreboard 4.7 -> 16.7%,
            # sm__throughput 42.5 -> 19.2%), and the occupancy it bought DOES NOT EXIST --
            # sm__warps_active is 15.6% in every arm ever measured on this kernel because the
            # binding limit is TMEM (high water 136 of a 256-column allocation; a second CTA
            # cannot be allocated) and ncu does not model TMEM in launch__occupancy_limit_*.
            # nvvm.minctasm=1 tells ptxas the truth.  On the shipped kernel ALONE it is a null
            # (0.530 -> 0.530 at bpr=2), so it is an ENABLER: it costs nothing until a hunk
            # raises register pressure, and then it is worth 2.1x.
            # ROUND-6 MB: the gather half of this attribute has never been measured.  See the
            # mkg.py header -- the scan's second CTA does not exist, the gather's does.
            min_blocks_per_mp=(1 if self.scan_mode else G_MB),
        )

    # ================================================================== device
    @cute.kernel
    def kernel(
        self,
        tiled_mma_qk: cute.TiledMma, tiled_mma_sfq: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
        tma_atom_k: cute.CopyAtom, mK: cute.Tensor,
        tma_atom_q: cute.CopyAtom, mQ: cute.Tensor,
        tma_atom_sfk: cute.CopyAtom, mSFK: cute.Tensor,
        tma_atom_sfq: cute.CopyAtom, mSFQ: cute.Tensor,
        tma_atom_vc: cute.CopyAtom, mVc: cute.Tensor,
        tma_atom_sfv: cute.CopyAtom, mSFV: cute.Tensor,
        tma_atom_gs: cute.CopyAtom, mGS: cute.Tensor,
        mGQ: cute.Tensor, mGK: cute.Tensor, mGV: cute.Tensor,
        mBT: cute.Tensor, mReq: cute.Tensor, mLens: cute.Tensor,
        mBlkIdx: cute.Tensor, mBlkCnt: cute.Tensor,
        mPO: cute.Tensor, mPM: cute.Tensor, mPL: cute.Tensor,
        k_smem_layout: cute.ComposedLayout, q_smem_layout: cute.ComposedLayout,
        sfk_smem_layout: cute.Layout, sfq_smem_layout: cute.Layout,        # PADDED
        sfk_tma_layout: cute.Layout, sfq_tma_layout: cute.Layout,          # REAL
        vc_smem_layout: cute.Layout, sfv_smem_layout: cute.Layout,
        v_smem_layout: cute.ComposedLayout, p_smem_layout: cute.ComposedLayout,
        gs_smem_layout: cute.Layout,
        mBM: cute.Tensor, mBL: cute.Tensor,
        num_splits: Int32, min_per: Int32, sm_scale: Float32,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.load_warp_id:
            cpasync.prefetch_descriptor(tma_atom_k)
            cpasync.prefetch_descriptor(tma_atom_q)
            cpasync.prefetch_descriptor(tma_atom_sfk)
            cpasync.prefetch_descriptor(tma_atom_sfq)
            cpasync.prefetch_descriptor(tma_atom_vc)
            cpasync.prefetch_descriptor(tma_atom_sfv)
            cpasync.prefetch_descriptor(tma_atom_gs)

        tidx, _, _ = cute.arch.thread_idx()
        split, _, bidz = cute.arch.block_idx()
        HKV = self.num_kvheads
        b_idx = bidz // HKV
        g_idx = bidz % HKV

        seqlen = mLens[b_idx]
        bt_row = mReq[b_idx]
        l_sfq = b_idx * HKV + g_idx

        # ---- this CTA's key range ---------------------------------------------
        # SPARSE: this CTA owns a slice of the LIST, not a key range.
        #
        # The slice must be BALANCED across splits, not packed into the leading ones. Packing
        # (blk_base = split * blocks_per_split) leaves the first ceil(n_sel/bps) CTAs doing a FULL
        # quota while the rest idle, so the critical path is identical to dense and the kernel
        # saturates: measured 0.0676 ms at every kappa from 0.67 down to 0.25, i.e. three quarters
        # of the traffic removed bought exactly nothing. Splitting evenly shortens every CTA.
        if const_expr(self.identity_list):
            n_sel_all = (seqlen + Int32(self.n_block_size - 1)) // Int32(self.n_block_size)
        else:
            n_sel_all = mBlkCnt[b_idx, g_idx]
        # Spread over only the splits the MERGE will read. Its trip count is cdiv(seqlen,
        # keys_per_split) -- the DENSE geometry -- so blocks placed in a higher split are silently
        # dropped: at L=1025 the merge reads 2 splits while a naive even spread put blocks in 5,
        # costing 19% of the output. Balancing within the live splits keeps both properties: every
        # CTA gets a short list, and every list is read.
        # PAGED: every split of the fixed grid is read by the merge (empty ones are neutral: O=0, l=0)
        n_live = num_splits
        # v2: at least `min_per` list slots per split, so a short list runs in few CTAs instead of many
        # one-block CTAs (each pays the whole prologue / pipeline fill / epilogue); the merge derives the same
        # live-split count from the same three numbers
        per = cutlass.max((n_sel_all + n_live - Int32(1)) // n_live, min_per)
        if const_expr(self.scan_mode and bool(G_SR)):
            # v6: a scan split owns whole rounds of bpr blocks (the round's dead slots still move TMA bytes)
            per = ((per + Int32(self.bpr - 1)) // Int32(self.bpr)) * Int32(self.bpr)
        blk_base = split * per
        # No explicit guard for split >= n_live is needed: per = ceil(n_sel_all / n_live), so
        # n_live * per >= n_sel_all and any split at or past n_live has blk_base >= n_sel_all,
        # which the clamp already turns into an empty list.
        n_sel = cutlass.max(cutlass.min(n_sel_all - blk_base, per), Int32(0))
        k0 = Int32(0)               # retained: the epilogue's partial index arithmetic uses split
        k_end = seqlen
        n_keys = n_sel * self.n_block_size
        # max(1, ...): every CTA runs at least one key block so the MMA warp's prologue/loop/tail
        # structure needs no guards. A split past this sequence's end has no live key, so its
        # partial comes out (O=0, m=-inf, l=0) -- and the merge's trip count never reads it.
        n_block_max = cutlass.max(
            (n_keys + self.n_block_size - 1) // self.n_block_size, Int32(1))
        # Rounds of self.bpr blocks; an odd tail block is simply all-dead-masked. keys_per_split
        # is a multiple of bpr*n_block_size so the rounded-up count stays inside this split.
        n_round_max = (n_block_max + self.bpr - 1) // self.bpr
        n_block_even = n_round_max * self.bpr
        # Splits past this sequence's length simply run zero key blocks and write a zero/-inf
        # partial. The merge's trip count is cdiv(seqlen, keys_per_split), so it never reads them
        # -- no early return needed, and none wanted (it would skip the TMEM free).

        # v2: a CTA whose list share is empty does nothing at all (no TMEM, no barriers, no partial); the merge
        # reads only the splits that own blocks
        if n_sel > Int32(0):
            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)
            mbar_ptr = storage.mbar_ptr.data_ptr()
            if warp_idx == 0:
                cute.arch.mbarrier_init(mbar_ptr + self.mbar_q_full, 1)
                for _i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(mbar_ptr + self.mbar_s_full + _i, 1)
                    cute.arch.mbarrier_init(mbar_ptr + self.mbar_mma_go + _i,
                                            self.num_compute_threads)
                cute.arch.mbarrier_init(mbar_ptr + self.mbar_pv_done, 1)
                cute.arch.mbarrier_init(mbar_ptr + self.mbar_o_full, 1)

            kv_pipeline = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.kv_pipeline_array_ptr.data_ptr(),
                num_stages=self.kv_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.num_tma_load_bytes,
            )

            sK = storage.sK.get_tensor(k_smem_layout.outer, swizzle=k_smem_layout.inner)
            sQ = storage.sQ.get_tensor(q_smem_layout.outer, swizzle=q_smem_layout.inner)
            # TWO VIEWS OF THE SAME BYTES. The padded view is what the s2t copy and the TMEM
            # layout use (the SF copy atom moves a fixed 2048 B); the real view is the TMA
            # destination, so the TMA fetches only the scales GMEM actually holds. Identical at
            # head_dim 256; at 128 the real view is the first half of each padded stage.
            sSFK = storage.sSFK.get_tensor(sfk_smem_layout)     # SF layouts are PLAIN
            sSFQ = storage.sSFQ.get_tensor(sfq_smem_layout)
            sSFK_tma = storage.sSFK.get_tensor(sfk_tma_layout)
            sSFQ_tma = storage.sSFQ.get_tensor(sfq_tma_layout)
            sVc = storage.sVc.get_tensor(vc_smem_layout)
            sSFV = storage.sSFV.get_tensor(sfv_smem_layout)   # flat [n_block_size*(D/16)]
            sV = storage.sV.get_tensor(v_smem_layout.outer, swizzle=v_smem_layout.inner)
            sP = storage.sP.get_tensor(p_smem_layout.outer, swizzle=p_smem_layout.inner)
            sGK = storage.sGK.get_tensor(gs_smem_layout)       # [128 rows, kv_stage] fp32
            sGV = storage.sGV.get_tensor(gs_smem_layout)
            n_sf = self.head_dim // 16           # scales per key: 8 at D=128, 16 at D=256
            # Per-sub-block views are made from a FLAT base pointer, not by slicing a 3-D tensor:
            # a constexpr leading index mixed with dynamic coords is rejected ("coordinate ... weakly
            # congruent to the layout"). This is the same pattern the SFV widening already uses.
            _sfvf_lay = cute.make_layout((self.n_block_size, n_sf), stride=(n_sf, 1))   # F16
            _pt_lay = cute.make_layout((self.n_block_size, self.n_q), stride=(self.n_q, 1))
            sRedM = storage.sRedM.get_tensor(
                cute.make_layout(self.bpr * self.num_warps * self.n_q))
            sRedL = storage.sRedL.get_tensor(
                cute.make_layout(self.bpr * self.num_warps * self.n_q))
            # Every `storage.*` access must happen BEFORE the warp-role branches. The DSL flattens
            # each traced `if` body's live values, and a `@cute.struct` instance is not a
            # DynamicExpression:
            #   DSLRuntimeError: The 'if' statement encountered a user-defined Python object
            # naming `SharedStorage`. Raw base pointers are plain values and cross the branch fine.
            spt_base = storage.sPT.data_ptr()
            sVc4 = cute.recast_ptr(storage.sVc.data_ptr(), dtype=FP4)
            sfv_base = storage.sSFV.data_ptr()
            sfvf_base = storage.sSFVf.data_ptr()

            thr_mma_qk = tiled_mma_qk.get_slice(0)
            thr_mma_sfq = tiled_mma_sfq.get_slice(0)
            thr_mma_pv = tiled_mma_pv.get_slice(0)
            tStS_fake = thr_mma_qk.make_fragment_C(
                thr_mma_qk.partition_shape_C((self.mma_tiler_qk[0], self.mma_tiler_qk[1])))
            tOtO_fake = thr_mma_pv.make_fragment_C(
                thr_mma_pv.partition_shape_C((self.mma_tiler_pv[0], self.mma_tiler_pv[1])))

            tmem_alloc_barrier = pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_bar_id,
                num_threads=cute.arch.WARP_SIZE * (len(self.compute_warp_ids) + 1))
            compute_barrier = pipeline.NamedBarrier(
                barrier_id=self.compute_bar_id, num_threads=self.num_compute_threads)
            # A SEPARATE 128-thread barrier for the softmax reduction. Using the 256-thread barrier
            # inside `if tidx < softmax_threads` would deadlock: only half the CTA arrives.
            softmax_barrier = pipeline.NamedBarrier(
                barrier_id=self.softmax_bar_id, num_threads=self.softmax_threads)
            tmem = cutlass.utils.TmemAllocator(
                storage.tmem_holding_buf, barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.compute_warp_ids[0], is_two_cta=False)

            # ============================================================== LOAD warp
            if warp_idx == self.load_warp_id:
                gK = cute.local_tile(mK[None, None, 0],
                                     cute.select(self.mma_tiler_qk, [0, 2]), (None, 0))
                gSFK = cute.local_tile(mSFK[None, None, 0],
                                       cute.select(self.mma_tiler_qk, [0, 2]), (None, 0))
                gQ = cute.local_tile(mQ[None, None, b_idx],
                                     cute.select(self.mma_tiler_qk, [1, 2]), (g_idx, None))
                # mma_tiler_sfq, NOT mma_tiler_qk: the SF MN atom extent is 128 whatever N is, and at
                # N < 128 the two tilers disagree. probe_n8.py is where this was caught.
                gSFQ = cute.local_tile(mSFQ[None, None, l_sfq],
                                       cute.select(self.mma_tiler_sfq, [1, 2]), (0, None))
                gVc = cute.local_tile(mVc[None, None, 0],
                                      (self.n_block_size, self.head_dim // 2), (None, 0))
                gSFV = cute.local_tile(mSFV[None, 0],
                                       (self.n_block_size * (self.head_dim // 16),), (None,))

                tCgK = thr_mma_qk.partition_A(gK)
                tCgSFK = thr_mma_qk.partition_A(gSFK)
                tCgQ = thr_mma_qk.partition_B(gQ)
                tCgSFQ = thr_mma_sfq.partition_B(gSFQ)

                one = cute.make_layout(1)
                tKsK, tKgK = cpasync.tma_partition(
                    tma_atom_k, 0, one, cute.group_modes(sK, 0, 3), cute.group_modes(tCgK, 0, 3))
                tQsQ, tQgQ = cpasync.tma_partition(
                    tma_atom_q, 0, one, cute.group_modes(sQ, 0, 3), cute.group_modes(tCgQ, 0, 3))
                sfk_s, sfk_g = cpasync.tma_partition(
                    tma_atom_sfk, 0, one,
                    cute.group_modes(sSFK_tma, 0, 3), cute.group_modes(tCgSFK, 0, 3))
                sfq_s, sfq_g = cpasync.tma_partition(
                    tma_atom_sfq, 0, one,
                    cute.group_modes(sSFQ_tma, 0, 3), cute.group_modes(tCgSFQ, 0, 3))
                # the sf_vec_size mode has stride 0 -> MUST be filtered
                sfk_s, sfk_g = cute.filter_zeros(sfk_s), cute.filter_zeros(sfk_g)
                sfq_s, sfq_g = cute.filter_zeros(sfq_s), cute.filter_zeros(sfq_g)
                vc_s, vc_g = cpasync.tma_partition(
                    tma_atom_vc, 0, one, cute.group_modes(sVc, 0, 2), cute.group_modes(gVc, 0, 2))
                sfv_s, sfv_g = cpasync.tma_partition(
                    tma_atom_sfv, 0, one, cute.group_modes(sSFV, 0, 1), cute.group_modes(gSFV, 0, 1))
                gGS = cute.local_tile(mGS[None, 0], (self.n_block_size,), (None,))
                gk_s, gs_g = cpasync.tma_partition(
                    tma_atom_gs, 0, one, cute.group_modes(sGK, 0, 1), cute.group_modes(gGS, 0, 1))
                gv_s, _gv_g = cpasync.tma_partition(
                    tma_atom_gs, 0, one, cute.group_modes(sGV, 0, 1), cute.group_modes(gGS, 0, 1))

                # ---- Q is loaded ONCE, on its own barrier ------------------------
                # The prefill kernel re-loads Q on every key block for loop simplicity; here that
                # would be 3 KB against 37 KB of KV per block -- an 8% bandwidth tax on a kernel
                # whose entire thesis is bandwidth.
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbar_ptr + self.mbar_q_full, self.q_tma_bytes)
                cute.copy(tma_atom_q, tQgQ[None, 0], tQsQ[None, 0],
                          tma_bar_ptr=mbar_ptr + self.mbar_q_full)
                cute.copy(tma_atom_sfq, sfq_g[None, 0], sfq_s[None, 0],
                          tma_bar_ptr=mbar_ptr + self.mbar_q_full)

                # Conditional EXPRESSION again: a statement-level `if` inside @cute.kernel is traced
                # even when its condition is a plain Python bool, and the DSL then rejects the list
                # as "list<2> prior to this `if`, and updated".
                # PAGED: the 4th field says which region (K or V) of the block the copy reads
                kv_copies = (([] if "noktma" in ABL else [(tma_atom_k, tKgK, tKsK, False)])
                             + ([] if ("novtma" in ABL or self.scan_mode)
                                else [(tma_atom_vc, vc_g, vc_s, True)])
                             + ([] if "nosf" in ABL else
                                ([] if "noktma" in ABL else [(tma_atom_sfk, sfk_g, sfk_s, False)])
                                + ([] if ("novtma" in ABL or self.scan_mode)
                                   else [(tma_atom_sfv, sfv_g, sfv_s, True)]))
                             + [(tma_atom_gs, gs_g, gk_s, False)]
                             + ([] if self.scan_mode else [(tma_atom_gs, gs_g, gv_s, True)]))

                producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.kv_stage)
                peek_empty = Boolean(True)
                if 0 < n_block_even:
                    peek_empty = kv_pipeline.producer_try_acquire(producer_state)
                for n_blk in cutlass.range(n_block_even, unroll=1):
                    kv_pipeline.producer_acquire(producer_state, peek_empty)
                    bar = kv_pipeline.producer_get_barrier(producer_state)
                    si = producer_state.index
                    # SPARSE: the ONE line that makes this a gather. `n_blk` remains the pipeline
                    # position (SMEM stage, barrier phase); only the KV ADDRESS is indirected.
                    # Slots past n_sel are clamped to a live entry so the TMA is always in-bounds --
                    # the consumer dead-masks them, so the fetched bytes are simply discarded.
                    sl = cutlass.min(blk_base + n_blk, cutlass.max(n_sel_all - 1, Int32(0)))
                    kb = self._kb(mBlkIdx, b_idx, g_idx, sl)
                    # PAGED: block -> page -> the K and V regions of this kv-head
                    hk = self._hk(mBT, bt_row, g_idx, kb)
                    hv = hk + Int32(HKV)
                    # Python-level list, unrolled at trace time. A DSL `if` here trips the loop's
                    # carried-variable analysis (`peek_empty` is a dynamic Boolean) and dies with
                    # "Unable to convert dynamic `Boolean` value to bool".
                    for _atom, _g, _s, _isv in kv_copies:
                        cute.copy(_atom, _g[None, hv if _isv else hk], _s[None, si], tma_bar_ptr=bar)
                    kv_pipeline.producer_commit(producer_state)
                    producer_state.advance()
                    peek_empty = Boolean(True)
                    if n_blk + 1 < n_block_even:
                        peek_empty = kv_pipeline.producer_try_acquire(producer_state)
                kv_pipeline.producer_tail(producer_state)

            # =============================================================== MMA warp
            if warp_idx == self.mma_warp_id:
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)

                tCrK = tiled_mma_qk.make_fragment_A(sK)       # (MMA, MMA_M, MMA_K, STAGE)
                tCrQ = tiled_mma_qk.make_fragment_B(sQ)
                tStS = cute.make_tensor(tmem_ptr + self.tmem_s, tStS_fake.layout)

                sfk_tmem_ptr = cute.recast_ptr(tmem_ptr + self.tmem_sfk, dtype=self.sf_dtype)
                tCtSFK = cute.make_tensor(
                    sfk_tmem_ptr,
                    blockscaled_utils.make_tmem_layout_sfa(
                        tiled_mma_qk, self.mma_tiler_qk, self.sf_vec_size,
                        # PADDED slice: the SF TMEM region must match what the fixed-size s2t
                        # copy atom writes, not the smaller real extent at head_dim 128.
                        cute.slice_(sfk_smem_layout, (None, None, None, 0))))
                sfq_tmem_ptr = cute.recast_ptr(tmem_ptr + self.tmem_sfq, dtype=self.sf_dtype)
                tCtSFQ = cute.make_tensor(
                    sfq_tmem_ptr,
                    blockscaled_utils.make_tmem_layout_sfb(
                        tiled_mma_qk, self.mma_tiler_qk, self.sf_vec_size,
                        # PADDED slice: the SF TMEM region must match what the fixed-size s2t
                        # copy atom writes, not the smaller real extent at head_dim 128.
                        cute.slice_(sfq_smem_layout, (None, None, None, 0))))

                s_cols = tcgen05.find_tmem_tensor_col_offset(tStS)
                o_cols = tcgen05.find_tmem_tensor_col_offset(
                    cute.make_tensor(tmem_ptr + self.tmem_o, tOtO_fake.layout))
                sfk_cols = tcgen05.find_tmem_tensor_col_offset(tCtSFK)
                sfq_cols = tcgen05.find_tmem_tensor_col_offset(tCtSFQ)
                _vprint(self, f"[nvfp4-decode] TMEM: S={s_cols}@{self.tmem_s} "
                      f"O={o_cols}x{self.n_d_tile}@{self.tmem_o} "
                      f"SFK={sfk_cols}@{self.tmem_sfk} SFQ={sfq_cols}@{self.tmem_sfq} "
                      f"-> high water {self.tmem_sfq + sfq_cols} / {self.num_tmem_alloc_cols}")
                assert self.tmem_s + self.tmem_s_stride + s_cols <= self.tmem_o
                assert self.tmem_o + o_cols * self.n_d_tile <= self.tmem_sfk
                assert self.tmem_sfk + sfk_cols <= self.tmem_sfq
                assert self.tmem_sfq + sfq_cols <= self.num_tmem_alloc_cols

                tc_sfk, sfk_s2t_s, sfk_s2t_t = self._make_s2t(sSFK, tCtSFK)
                tc_sfq, sfq_s2t_s, sfq_s2t_t = self._make_s2t(sSFQ, tCtSFQ)

                # One fragment per sub-block / d-tile, built from the SLICED smem tensor. Indexing a
                # staged fragment with a 4th coordinate is not portable: make_fragment_B elides the
                # stage mode when there is only one (BPR=1), so the same expression is 3-mode there
                # and 4-mode at BPR=2. Slicing first is unambiguous at any BPR, and jb/dt are
                # constexpr so these lists cost nothing at runtime.
                # SCAN MODE allocates sV/sP as MemRange[1] (`_z`), so only stage 0 is backed by
                # real SMEM; every PV loop below is `range(0 if scan_mode else ...)` and none of
                # these fragments is ever read there.  Build one, not BPR.
                _pv_bufs = 1 if self.scan_mode else self.bpr
                tOrV_l = [tiled_mma_pv.make_fragment_A(sV[None, None, None, i])
                          for i in range(self.n_d_tile * _pv_bufs)]
                tOrP_l = [tiled_mma_pv.make_fragment_B(sP[None, None, None, j])
                          for j in range(_pv_bufs)]
                tOrP = tOrP_l[0]                              # for the k-block count below
                num_qk_k = cute.size(tCrK, mode=[2])          # 4  (head_dim 256 / inst_k 64)
                num_pv_k = cute.size(tOrP, mode=[2])          # 8  (n_block 128 / inst_k 16)
                _vprint(self, f"[nvfp4-decode] QK k-blocks = {num_qk_k} (expect {self.k_insts}), "
                      f"PV k-blocks = {num_pv_k} (expect 8)")
                assert num_qk_k == self.k_insts

                # SFQ is loaded once; push it to TMEM once.
                cute.arch.mbarrier_wait(mbar_ptr + self.mbar_q_full, Int32(0))
                cute.copy(tc_sfq, sfq_s2t_s[(None, None, None, None, 0)], sfq_s2t_t)

                # ---- QK runs ONE ROUND AHEAD of PV --------------------------------------
                # Without this the chain per key block is strictly serial --
                #     TMA -> QK -> s_full -> compute -> mma_go -> PV -> next QK
                # so neither the TMA wait nor the QK ever overlaps the compute. Issuing the next
                # round's QK BEFORE blocking on mma_go hides both behind this round's softmax and
                # V dequant. Needs S buffered n_sbuf = 2*BPR deep (else the next round's QK clobbers
                # the S this round is still reading) and an explicit mbar_pv_done, because the old
                # "PV retired" guarantee came from s_full being committed after it in tcgen05 issue
                # order -- exactly the ordering this breaks, and sP/sV are single-buffered per round.
                qk_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.kv_stage)
                pv_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.kv_stage)
                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                BPR, NSB = self.bpr, self.n_sbuf

                # "PV(round -1) has retired", so the compute warp's first pv_done wait falls through.
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(mbar_ptr + self.mbar_pv_done)

                # ---- prologue: QK of round 0 ---------------------------------------
                for jb in cutlass.range_constexpr(BPR):
                    kv_pipeline.consumer_wait(qk_state)
                    stage = qk_state.index
                    cute.copy(tc_sfk, sfk_s2t_s[(None, None, None, None, stage)], sfk_s2t_t)
                    # Int32, not a Python int: the same name is rebound in the round loop below with
                    # a DYNAMIC offset, and a static/dynamic mix makes the DSL reject the variable as
                    # "structured different after this `for`".
                    tStS_n = cute.make_tensor(
                        tmem_ptr + self.tmem_s + Int32(jb) * self.tmem_s_stride, tStS_fake.layout)
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                    for k_blk in cutlass.range_constexpr(0 if "noqk" in ABL else num_qk_k):
                        tiled_mma_qk.set(tcgen05.Field.SFA, tCtSFK[(None, None, k_blk)].iterator)
                        tiled_mma_qk.set(tcgen05.Field.SFB, tCtSFQ[(None, None, k_blk)].iterator)
                        cute.gemm(tiled_mma_qk, tStS_n,
                                  tCrK[(None, None, k_blk, stage)],
                                  tCrQ[(None, None, k_blk, 0)], tStS_n)
                        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                    qk_state.advance()
                with cute.arch.elect_one():
                    tcgen05.commit(mbar_ptr + self.mbar_s_full)

                for r in cutlass.range(n_round_max - 1, unroll=1):
                    # ---- QK of round r+1, issued BEFORE blocking on mma_go(r) --------
                    for jb in cutlass.range_constexpr(BPR):
                        kv_pipeline.consumer_wait(qk_state)
                        stage = qk_state.index
                        cute.copy(tc_sfk, sfk_s2t_s[(None, None, None, None, stage)], sfk_s2t_t)
                        tStS_n = cute.make_tensor(
                            tmem_ptr + self.tmem_s
                            + (((r + 1) * BPR + jb) % NSB) * self.tmem_s_stride, tStS_fake.layout)
                        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                        for k_blk in cutlass.range_constexpr(0 if "noqk" in ABL else num_qk_k):
                            tiled_mma_qk.set(tcgen05.Field.SFA, tCtSFK[(None, None, k_blk)].iterator)
                            tiled_mma_qk.set(tcgen05.Field.SFB, tCtSFQ[(None, None, k_blk)].iterator)
                            cute.gemm(tiled_mma_qk, tStS_n,
                                      tCrK[(None, None, k_blk, stage)],
                                      tCrQ[(None, None, k_blk, 0)], tStS_n)
                            tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                        qk_state.advance()
                    with cute.arch.elect_one():
                        tcgen05.commit(mbar_ptr + self.mbar_s_full + ((r + 1) & 1))
                    # ---- PV of round r ----------------------------------------------
                    cute.arch.mbarrier_wait(mbar_ptr + self.mbar_mma_go + (r & 1), (r >> 1) & 1)
                    for jb in cutlass.range_constexpr(BPR):
                        kv_pipeline.consumer_release(pv_state)
                        pv_state.advance()
                    for jb in cutlass.range_constexpr(BPR):
                        for dt in cutlass.range_constexpr(
                                0 if ("nopv" in ABL or self.scan_mode) else self.n_d_tile):
                            tOtO_s = cute.make_tensor(
                                tmem_ptr + self.tmem_o + dt * self.n_q, tOtO_fake.layout)
                            for k_blk in cutlass.range_constexpr(num_pv_k):
                                cute.gemm(tiled_mma_pv, tOtO_s,
                                          tOrV_l[jb * self.n_d_tile + dt][None, None, k_blk],
                                          tOrP_l[jb][None, None, k_blk], tOtO_s)
                    with cute.arch.elect_one():
                        tcgen05.commit(mbar_ptr + self.mbar_pv_done)

                # ---- tail: PV of the last round -------------------------------------
                r_last = n_round_max - 1
                cute.arch.mbarrier_wait(mbar_ptr + self.mbar_mma_go + (r_last & 1),
                                        (r_last >> 1) & 1)
                for jb in cutlass.range_constexpr(BPR):
                    kv_pipeline.consumer_release(pv_state)
                    pv_state.advance()
                for jb in cutlass.range_constexpr(BPR):
                    for dt in cutlass.range_constexpr(
                                0 if ("nopv" in ABL or self.scan_mode) else self.n_d_tile):
                        tOtO_s = cute.make_tensor(
                            tmem_ptr + self.tmem_o + dt * self.n_q, tOtO_fake.layout)
                        for k_blk in cutlass.range_constexpr(num_pv_k):
                            cute.gemm(tiled_mma_pv, tOtO_s,
                                      tOrV_l[jb * self.n_d_tile + dt][None, None, k_blk],
                                      tOrP_l[jb][None, None, k_blk], tOtO_s)
                with cute.arch.elect_one():
                    tcgen05.commit(mbar_ptr + self.mbar_pv_done)

                with cute.arch.elect_one():
                    tcgen05.commit(mbar_ptr + self.mbar_o_full)
                tmem_alloc_barrier.arrive()

            # ======================================================= COMPUTE warpgroup
            if warp_idx < self.mma_warp_id:
                tmem.allocate(self.num_tmem_alloc_cols)
                tmem.wait_for_alloc()
                tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
                tStS = cute.make_tensor(tmem_ptr + self.tmem_s, tStS_fake.layout)

                lane = tidx % 32
                warp_of = tidx // 32

                # ---------- S^T: TMEM -> registers. One thread owns one KEY row. ----
                tScS = thr_mma_qk.partition_C(cute.make_identity_tensor(
                    (self.mma_tiler_qk[0], self.mma_tiler_qk[1])))
                t2r_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(self.n_qk)), Float32)
                thr_t2r = tcgen05.make_tmem_copy(t2r_atom, tStS).get_slice(tidx)
                tStS_t2r = thr_t2r.partition_S(tStS)
                tScS_t2r = thr_t2r.partition_D(tScS)
                # the S columns a thread loads (q_terms x n_q); every per-query loop below runs over the n_q queries
                assert cute.size(tScS_t2r.shape) == self.n_qk, (cute.size(tScS_t2r.shape), self.n_qk)
                n_col = self.n_q
                tSrS = cute.make_rmem_tensor(tScS_t2r.shape, Float32)

                # ---------- O^T rescale machinery (n_d_tile accumulators) -----------
                tOcO = thr_mma_pv.partition_C(cute.make_identity_tensor(
                    (self.mma_tiler_pv[0], self.mma_tiler_pv[1])))
                o_ld_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(self.n_q)), Float32)
                o_st_atom = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(self.n_q)), Float32)
                tOtO0 = cute.make_tensor(tmem_ptr + self.tmem_o, tOtO_fake.layout)
                tiled_o_ld = tcgen05.make_tmem_copy(o_ld_atom, tOtO0)
                tiled_o_st = tcgen05.make_tmem_copy(o_st_atom, tOtO0)
                thr_o_ld = tiled_o_ld.get_slice(tidx)
                thr_o_st = tiled_o_st.get_slice(tidx)
                tOtO_t2r = thr_o_ld.partition_S(tOtO0)
                tOtO_r2t = thr_o_st.partition_D(tOtO0)
                o_frg = cute.make_rmem_tensor(thr_o_ld.partition_D(tOcO).shape, Float32)

                # ---------- V dequant partitioning (smem fp4 -> smem fp16) ----------
                sV0 = sV[None, None, None, 0]
                cV = cute.make_identity_tensor((self.mma_tiler_pv[0], self.mma_tiler_pv[2]))  # (d,key)
                tOcV = thr_mma_pv.partition_A(cV)
                assert cute.size(tOcV) == cute.size(sV0), "V coord/data profiles disagree"
                v_copy_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.p_dtype, num_bits_per_copy=128)
                v_tiled = cute.make_cotiled_copy(
                    v_copy_atom,
                    cute.make_layout((self.num_compute_threads, 8), stride=(8, 1)), sV0.layout)
                v_thr = v_tiled.get_slice(tidx)
                v_dst = cute.group_modes(v_thr.partition_D(sV0), 1)
                v_crd = cute.group_modes(v_thr.partition_D(tOcV), 1)
                v_rest = cute.size(v_dst, mode=[1])
                v_vec = cute.size(v_dst, mode=[0])
                nct = self.num_compute_threads
                _vprint(self, f"[nvfp4-decode] V dequant: {v_vec} elems x {v_rest} chunks x {nct} thr "
                      f"x {self.n_d_tile} d-tiles = {v_vec * v_rest * nct * self.n_d_tile} "
                      f"(want {self.head_dim * self.n_block_size})")
                assert v_vec * v_rest * nct * self.n_d_tile == self.head_dim * self.n_block_size

                sP0 = sP[None, None, None, 0]
                cP = cute.make_identity_tensor(
                    (self.mma_tiler_pv[1], self.mma_tiler_pv[2]))        # (q, key)
                tPcP = thr_mma_pv.partition_B(cP)
                assert cute.size(tPcP) == cute.size(sP0), "P coord/data profiles disagree"
                p_vec_n = (self.n_q * self.n_block_size) // self.num_compute_threads
                p_copy_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.p_dtype,
                    num_bits_per_copy=p_vec_n * self.p_dtype.width)
                p_tiled = cute.make_cotiled_copy(
                    p_copy_atom,
                    cute.make_layout((self.num_compute_threads, p_vec_n), stride=(p_vec_n, 1)),
                    sP0.layout)
                p_thr = p_tiled.get_slice(tidx)
                p_dst = cute.group_modes(p_thr.partition_D(sP0), 1)
                p_crd = cute.group_modes(p_thr.partition_D(tPcP), 1)
                p_rest = cute.size(p_dst, mode=[1])
                p_vec = cute.size(p_dst, mode=[0])

                # ---------- zero both O accumulators --------------------------------
                o_frg.fill(0.0)
                if tidx < self.softmax_threads:
                    for dt in cutlass.range_constexpr(self.n_d_tile):
                        cute.copy(tiled_o_st, o_frg,
                                  cute.make_tensor(tOtO_r2t.iterator + dt * self.n_q,
                                                   tOtO_r2t.layout))
                    cute.arch.fence_view_async_tmem_store()

                # ---------- per-QUERY softmax state (replicated in every thread) ----
                key_row = tScS_t2r[0][0]                       # == tidx
                _pkin = key_row % Int32(16)                    # v3: key -> (k % 16, k // 16) of the P operand
                _pkblk = key_row // Int32(16)
                gq = cute.make_rmem_tensor(self.n_q, Float32)
                for j in cutlass.range_constexpr(self.n_q):
                    gq[j] = mGQ[g_idx * self.n_qk + j, b_idx] * (sm_scale * Float32(LOG2E))
                if const_expr(self.q_terms == 2):
                    # the residual term's global scales: rows [n_q, 2 n_q) of the group
                    gq2 = cute.make_rmem_tensor(self.n_q, Float32)
                    for j in cutlass.range_constexpr(self.n_q):
                        gq2[j] = mGQ[g_idx * self.n_qk + self.n_q + j, b_idx] * (sm_scale * Float32(LOG2E))
                # SCAN MODE CARRIES NO SOFTMAX STATE under the local-softmax round below.
                # `alpha` only ever rescales the O accumulator and row_sum, both of which are
                # const_expr(not scan_mode); `row_sum` is read only by the mPM/mPL epilogue, also
                # const_expr(not scan_mode); and `row_max` stops being a RUNNING max because the
                # publish uses the block's own.  Round 3 measured a case where the backend
                # re-materialised provably dead work instead of deleting it (+10.6% instructions
                # retired on 8 fewer registers), so this is asserted rather than hoped for.
                _nsq = 1 if self.lsq else self.n_q
                # ROUND-6 XR.  row_sum's ONLY reader is the mPL epilogue, and XR moves that to
                # lane q, so the replicated n_q array is DELETED rather than left computed-and-dead
                # -- round 3 measured the backend RE-MATERIALISING provably dead work (+10.6%
                # instructions retired on 8 fewer registers), so "it will be optimised out" is a
                # hypothesis this round does not get to assume.
                _nsr = 1 if (self.lsq or self.gxr) else self.n_q
                alpha = cute.make_rmem_tensor(_nsq, Float32)
                row_max = cute.make_rmem_tensor(_nsq, Float32)
                row_sum = cute.make_rmem_tensor(_nsr, Float32)
                # lane q's own running (max, sum).  Identical values to row_max[q] / row_sum[q]:
                # `mml` in lane q IS the fold for query q, and the recurrences are the same ops on
                # the same operands.  Gated so that "all knobs 0" traces the deployed body exactly,
                # down to the register allocation -- an arm that is meant to be a null has to BE a
                # null, or the whole table is measured against the wrong reference.
                if const_expr(self.gxr):
                    _gxm = cute.make_rmem_tensor(1, Float32)
                    _gxs = cute.make_rmem_tensor(1, Float32)
                    _gxm[0] = Float32(-cutlass.Float32.inf)
                    _gxs[0] = Float32(0.0)
                for j in cutlass.range_constexpr(_nsq):
                    row_max[j] = Float32(-cutlass.Float32.inf)
                for j in cutlass.range_constexpr(_nsr):
                    row_sum[j] = Float32(0.0)
                if const_expr(self.gpt):
                    _PVW = 128 // self.p_dtype.width       # F16 lanes per 16-B generic store
                    _ptf = cute.make_rmem_tensor(_PVW, self.p_dtype)
                    _pt1_lay = cute.make_layout((_PVW,), stride=(1,))

                # ---- one handshake ROUND covers self.bpr key blocks ---------------------
                # The round's sub-blocks form ONE softmax block: a single running max, a single
                # alpha, a single O rescale. That is algebraically identical to processing them
                # sequentially --
                #     ((O*a0 + PV0)*a1 + PV1)  ==  O*a + PV0' + PV1'
                # when both P are exponentiated against the shared m_round -- and it is what makes
                # BPR=1 reproduce the previous schedule exactly.
                # THE ROUND'S LIVE STATE, and at bpr=3 the whole of it: bpr * n_q = 48 Float32
                # registers per thread, held across the cross-warp barrier because the
                # exponentiation needs a max that no warp knows until every warp has published.
                # The local-softmax round below removes that dependence, so SCAN MODE produces and
                # consumes each sub-block inside one `jb` iteration and carries nothing.  This is
                # the entire reason bpr's live-state cost collapses -- re-sweep bpr, do not carry
                # 3 forward.
                _b2 = 1 if self.lsq else self.bpr
                _q2 = 1 if self.lsq else self.n_q
                tSrS2 = cute.make_rmem_tensor((_b2, _q2), Float32)
                pv_phase = Int32(0)
                BPR, NSB = self.bpr, self.n_sbuf
                if const_expr(self.lsq):
                    # query q rides on lane q from the reduction all the way to mBM/mBL; lanes
                    # past n_col clamp so they read a LEGAL sRedM address and publish nothing.
                    _ql = cutlass.min(lane, Int32(n_col - 1))
                    # lane bit k as a Boolean (the halving butterfly's partner select) and the
                    # ladder itself, both loop-invariant.
                    _lbit = ((lane % 2) == Int32(1), ((lane // 2) % 2) == Int32(1),
                             ((lane // 4) % 2) == Int32(1), ((lane // 8) % 2) == Int32(1),
                             ((lane // 16) % 2) == Int32(1))
                    _HB, _HT = _hb_plan(n_col)
                if const_expr(self.ghb):
                    # Same loop-invariants as the scan's, for the GATHER body.
                    _glb = ((lane % 2) == Int32(1), ((lane // 2) % 2) == Int32(1),
                            ((lane // 4) % 2) == Int32(1), ((lane // 8) % 2) == Int32(1),
                            ((lane // 16) % 2) == Int32(1))
                    _GHB, _GHT = _hb_plan(n_col)
                for r in cutlass.range(n_round_max, unroll=1):
                    cute.arch.mbarrier_wait(mbar_ptr + self.mbar_s_full + (r & 1), (r >> 1) & 1)

                    if tidx < self.softmax_threads:
                        if const_expr(self.lsq):
                            # ============ SCAN MODE: shipped schedule, halving reductions =========
                            softmax_barrier.arrive_and_wait()      # protect sRedM/sRedL reuse
                            _VV = []
                            for jb in cutlass.range_constexpr(BPR):
                                blk = r * BPR + jb
                                sl_c = cutlass.min(blk_base + blk,
                                                   cutlass.max(n_sel_all - 1, Int32(0)))
                                kb_c = self._kb(mBlkIdx, b_idx, g_idx, sl_c)
                                key_g = kb_c * self.n_block_size + key_row
                                live = (key_g < k_end) & (blk < n_sel)
                                # PAGED: this key's fp32 row scale, from its block's K region (a dead row
                                # may read stale bytes; its score is SELECTED to -inf below)
                                if const_expr("nogk" in ABL):
                                    gk = Float32(1.0)
                                else:
                                    gk = sGK[key_row, blk % self.kv_stage]     # v2: TMA'd with the stage
                                cute.copy(thr_t2r,
                                          cute.make_tensor(tStS_t2r.iterator
                                                           + ((blk % NSB) * self.tmem_s_stride),
                                                           tStS_t2r.layout), tSrS)
                                _vv = []
                                for q in cutlass.range_constexpr(n_col):
                                    _t = tSrS[q] * (gk * gq[q])
                                    _vv.append(_t if live else -cutlass.Float32.inf)
                                _VV.append(_vv)
                                _cur = _vv
                                for _k in _HB:
                                    _bt = _lbit[_k.bit_length() - 1]
                                    _nx = []
                                    for _i in cutlass.range_constexpr(_k):
                                        _sn = _cur[_i] if _bt else _cur[_i + _k]
                                        _kp = _cur[_i + _k] if _bt else _cur[_i]
                                        _nx.append(cute.arch.fmax(
                                            _kp, cute.arch.shuffle_sync_bfly(
                                                _sn, offset=_k, mask=-1, mask_and_clamp=31)))
                                    _cur = _nx
                                _mw = _cur[0]
                                for _o in _HT:
                                    _mw = cute.arch.fmax(_mw, cute.arch.shuffle_sync_bfly(
                                        _mw, offset=_o, mask=-1, mask_and_clamp=31))
                                if lane < n_col:
                                    sRedM[(jb * self.num_warps + warp_of) * self.n_q + lane] = _mw
                            softmax_barrier.arrive_and_wait()

                            # ROUND max, exactly as shipped (r1): lane-parallel over the
                            # [BPR*num_warps x n_q] table, floored, then broadcast once per round.
                            _mml = sRedM[_ql]
                            for w in cutlass.range_constexpr(1, BPR * self.num_warps):
                                _mml = cute.arch.fmax(_mml, sRedM[w * self.n_q + _ql])
                            _mml = cute.arch.fmax(_mml, Float32(-3.0e38))
                            _rm = []
                            for q in cutlass.range_constexpr(n_col):
                                _rm.append(cute.arch.shuffle_sync(_mml, offset=q, mask=-1,
                                                                  mask_and_clamp=31))
                            for jb in cutlass.range_constexpr(BPR):
                                _cur = []
                                for q in cutlass.range_constexpr(n_col):
                                    _cur.append(cute.arch.exp2(_VV[jb][q] - _rm[q]))
                                for _k in _HB:
                                    _bt = _lbit[_k.bit_length() - 1]
                                    _nx = []
                                    for _i in cutlass.range_constexpr(_k):
                                        _sn = _cur[_i] if _bt else _cur[_i + _k]
                                        _kp = _cur[_i + _k] if _bt else _cur[_i]
                                        _nx.append(_kp + cute.arch.shuffle_sync_bfly(
                                            _sn, offset=_k, mask=-1, mask_and_clamp=31))
                                    _cur = _nx
                                _lw = _cur[0]
                                for _o in _HT:
                                    _lw = _lw + cute.arch.shuffle_sync_bfly(
                                        _lw, offset=_o, mask=-1, mask_and_clamp=31)
                                if lane < n_col:
                                    sRedL[(jb * self.num_warps + warp_of) * self.n_q + lane] = _lw
                            softmax_barrier.arrive_and_wait()
                            for jb in cutlass.range_constexpr(BPR):
                                blk_s = r * BPR + jb
                                _t = Float32(0.0)
                                for w in cutlass.range_constexpr(self.num_warps):
                                    _t = _t + sRedL[(jb * self.num_warps + w) * self.n_q + _ql]
                                if (warp_of == 0) & (lane < n_col) & (blk_s < n_sel):
                                    sl_s = cutlass.min(blk_base + blk_s,
                                                       cutlass.max(n_sel_all - 1, Int32(0)))
                                    kb_s = self._kb(mBlkIdx, b_idx, g_idx, sl_s)
                                    mBM[b_idx, g_idx, kb_s, lane] = _mml
                                    mBL[b_idx, g_idx, kb_s, lane] = _t
                        else:
                            softmax_barrier.arrive_and_wait()      # protect sRedM/sRedL reuse
                            for jb in cutlass.range_constexpr(BPR):
                                blk = r * BPR + jb
                                # SPARSE: key position comes from the GATHERED block, and a slot past
                                # n_sel is dead regardless of what its clamped index points at.
                                sl_c = cutlass.min(blk_base + blk, cutlass.max(n_sel_all - 1, Int32(0)))
                                kb_c = self._kb(mBlkIdx, b_idx, g_idx, sl_c)
                                key_g = kb_c * self.n_block_size + key_row
                                # `&`, not `and`: Python's `and` calls __bool__, which a dynamic DSL
                                # Boolean cannot answer at trace time.
                                live = (key_g < k_end) & (blk < n_sel)
                                # PAGED: this key's fp32 row scales from its block's K / V regions
                                stage = blk % self.kv_stage
                                if const_expr("nogk" in ABL):
                                    gk = Float32(1.0)
                                    gv = Float32(1.0)
                                else:
                                    gk = sGK[key_row, stage]                   # v2: TMA'd with the stage
                                    gv = sGV[key_row, stage]
                                cute.copy(thr_t2r,
                                          cute.make_tensor(tStS_t2r.iterator
                                                           + ((blk % NSB) * self.tmem_s_stride),
                                                           tStS_t2r.layout), tSrS)
                                # V's E4M3 scales -> p_dtype, premultiplied by the key's gscale, so the
                                # dequant does ONE smem load per chunk.
                                # Scan mode never fetched sSFV, so this would widen garbage into a
                                # buffer that scan mode does not even allocate.
                                if const_expr(not self.scan_mode):
                                    for i in cutlass.range_constexpr(n_sf // 8):
                                        src = cute.make_tensor(
                                            sfv_base + stage * self.n_block_size * n_sf
                                            + key_row * n_sf + i * 8,
                                            cute.make_layout((8,), stride=(1,)))
                                        dst = cute.make_tensor(
                                            sfvf_base + (jb * self.n_block_size + key_row) * n_sf + i * 8,
                                            cute.make_layout((8,), stride=(1,)))
                                        _w = (src.load().to(Float32) * gv).to(self.p_dtype)
                                        # PAGED: a dead row's scale bytes may be stale (NaN * 0 is NaN):
                                        # SELECT zero, so its dequantised V row is exactly 0 for PV
                                        if live:
                                            dst.store(_w)
                                        else:
                                            dst.store(cute.zeros_like(_w))
                                for q in cutlass.range_constexpr(n_col):
                                    if const_expr(self.q_terms == 2):
                                        # nvfp4x2: S column q (term 1) and n_q + q (the residual term)
                                        v = (tSrS[q] * (gk * gq[q])
                                             + tSrS[self.n_q + q] * (gk * gq2[q]))
                                    else:
                                        v = tSrS[q] * (gk * gq[q])
                                    tSrS2[jb, q] = v if live else -cutlass.Float32.inf
                                if const_expr("nosm" not in ABL):
                                    if const_expr(self.ghm):
                                        # CLASS A.  fmax is EXACT -- it selects an operand, it does
                                        # not round -- and it is associative and commutative, so
                                        # every reduction tree over the same 32 lanes returns the
                                        # same bits.  5*n_q shuffles become n_q-1+|tails|, and
                                        # query q lands on LANE q, which is where the cross-warp
                                        # fold and the publish want it.  (-inf is a fine fmax
                                        # operand; the only value that would break this is NaN,
                                        # and a score is -inf or finite by construction.)
                                        _cur = []
                                        for q in cutlass.range_constexpr(n_col):
                                            _cur.append(tSrS2[jb, q])
                                        for _k in _GHB:
                                            _bt = _glb[_k.bit_length() - 1]
                                            _nx = []
                                            for _i in cutlass.range_constexpr(_k):
                                                _sn = _cur[_i] if _bt else _cur[_i + _k]
                                                _kp = _cur[_i + _k] if _bt else _cur[_i]
                                                _nx.append(cute.arch.fmax(
                                                    _kp, cute.arch.shuffle_sync_bfly(
                                                        _sn, offset=_k, mask=-1, mask_and_clamp=31)))
                                            _cur = _nx
                                        _mw = _cur[0]
                                        for _o in _GHT:
                                            _mw = cute.arch.fmax(_mw, cute.arch.shuffle_sync_bfly(
                                                _mw, offset=_o, mask=-1, mask_and_clamp=31))
                                        if lane < n_col:
                                            sRedM[(jb * self.num_warps + warp_of) * self.n_q
                                                  + lane] = _mw
                                    else:
                                        for q in cutlass.range_constexpr(n_col):
                                            mw = _bfly_max(tSrS2[jb, q])
                                            if lane == 0:
                                                sRedM[(jb * self.num_warps + warp_of) * self.n_q
                                                      + q] = mw
                            softmax_barrier.arrive_and_wait()

                            # ---- LANE-PARALLEL CROSS-WARP MAX (scan only) ----------------------
                            # The loop below ran on all 128 softmax threads and walked the whole
                            # [BPR*num_warps x n_q] table: for n_q == 16 that is 64 LDS + 48 FMAX per
                            # warp, and every lane loaded the SAME address, so the warp computed one
                            # value 32 times. Put query q on LANE q: 4 LDS + 3 FMAX, then one
                            # shfl.sync.idx per q to hand the answer back to every lane.
                            # BIT-IDENTICAL: for lane == q this is the same left fold over the same
                            # addresses in the same order, and the -3.0e38 floor is idempotent so
                            # hoisting it above the broadcast cannot change the value.
                            # Lanes >= n_col clamp to column n_col-1: they must still read a LEGAL
                            # address (w * n_q + lane would run off the end of sRedM at w == 3), and
                            # nothing ever broadcasts from them.
                            if const_expr(self.scan_mode or self.gxr):
                                ql = cutlass.min(lane, Int32(n_col - 1))
                                mml = sRedM[ql]                         # (jb=0, warp=0); the loop covers the rest
                                for w in cutlass.range_constexpr(1, BPR * self.num_warps):
                                    mml = cute.arch.fmax(mml, sRedM[w * self.n_q + ql])
                                mml = cute.arch.fmax(mml, Float32(-3.0e38))

                            # ONE max / ONE alpha / ONE O rescale for the whole round
                            for q in cutlass.range_constexpr(n_col):
                                if const_expr(self.scan_mode):
                                    mm = cute.arch.shuffle_sync(mml, offset=q, mask=-1,
                                                                mask_and_clamp=31)
                                else:
                                    if const_expr(self.gxr):
                                        # CLASS A, and it is the scan's r1 argument verbatim: for
                                        # lane == q this is the same left fold over the same
                                        # addresses in the same order, the -3.0e38 floor is
                                        # idempotent so hoisting it above the broadcast cannot
                                        # change the value, and fmax is associative so taking the
                                        # RUNNING max last is the same number.  128 threads each
                                        # walking a 4-entry table, all 32 lanes of a warp loading
                                        # the SAME address, become 4 loads and one broadcast.
                                        mm = cute.arch.fmax(row_max[q], cute.arch.shuffle_sync(
                                            mml, offset=q, mask=-1, mask_and_clamp=31))
                                    else:
                                        mm = row_max[q]
                                        for w in cutlass.range_constexpr(BPR * self.num_warps):
                                            mm = cute.arch.fmax(mm, sRedM[w * self.n_q + q])
                                # FLOOR the running max to a finite value. `exp2(-inf) == 0` holds for
                                # `-inf - finite`, but a split with ZERO live keys has row_max == mm ==
                                # -inf and then `exp2(-inf - -inf) == exp2(NaN) == NaN`, which poisons O
                                # for that split. The merge reads it and every logit becomes NaN.
                                #
                                # It is reachable in the SPARSE path only, and only for some (len, count)
                                # pairs: blocks are spread over n_live splits as per = cdiv(n_sel, n_live),
                                # so 33 blocks over 8 splits gives per = 5 and leaves split 7 with slots
                                # [35,40) against 33 selected -- empty -- while the merge's trip count is
                                # cdiv(seqlen, keys_per_split) = 8 and reads it anyway. Measured: at
                                # L=8192 with 33 of 64 blocks, 4096 of 4096 outputs non-finite; the engine
                                # then dies in multinomial with "probability tensor contains inf, nan".
                                # The dense path cannot hit it -- every split the merge reads has k0 <
                                # seqlen and therefore at least one live key.
                                #
                                # Flooring keeps l == 0 for such a split, so its merge weight is still 0.
                                if const_expr(not self.scan_mode and not self.gxr):
                                    mm = cute.arch.fmax(mm, Float32(-3.0e38))
                                alpha[q] = cute.arch.exp2(row_max[q] - mm)   # exp2(-inf) == 0
                                row_max[q] = mm
                            for jb in cutlass.range_constexpr(BPR):
                                for q in cutlass.range_constexpr(n_col):
                                    tSrS2[jb, q] = cute.arch.exp2(tSrS2[jb, q] - row_max[q])
                                if const_expr(self.ghl or self.ghlb):
                                    # CLASS A **only in the tail-first order**.  `_bfly_sum` folds
                                    # lane offsets 16,8,4,2,1 and at every node computes
                                    # own + partner.  Running the `tails` offsets as FULL exchanges
                                    # first and then halving over the remaining bits reproduces
                                    # that tree node for node, operand order included, so the fp32
                                    # result is bit-identical -- not merely equal in exact
                                    # arithmetic.  31 shuffles at n_q=16 against 80.
                                    # HLB is the scan's plain plan (8,4,2,1 then 16): 16 shuffles,
                                    # a DIFFERENT tree, and therefore CLASS B.  Float addition is
                                    # not associative; this distinction is the whole round.
                                    _cur = []
                                    for q in cutlass.range_constexpr(n_col):
                                        _cur.append(tSrS2[jb, q])
                                    if const_expr(self.ghl):
                                        for _o in sorted(_GHT, reverse=True):
                                            _nx = []
                                            for _i in cutlass.range_constexpr(len(_cur)):
                                                _nx.append(_cur[_i] + cute.arch.shuffle_sync_bfly(
                                                    _cur[_i], offset=_o, mask=-1,
                                                    mask_and_clamp=31))
                                            _cur = _nx
                                    for _k in _GHB:
                                        _bt = _glb[_k.bit_length() - 1]
                                        _nx = []
                                        for _i in cutlass.range_constexpr(_k):
                                            _sn = _cur[_i] if _bt else _cur[_i + _k]
                                            _kp = _cur[_i + _k] if _bt else _cur[_i]
                                            _nx.append(_kp + cute.arch.shuffle_sync_bfly(
                                                _sn, offset=_k, mask=-1, mask_and_clamp=31))
                                        _cur = _nx
                                    _lw = _cur[0]
                                    if const_expr(self.ghlb):
                                        for _o in _GHT:
                                            _lw = _lw + cute.arch.shuffle_sync_bfly(
                                                _lw, offset=_o, mask=-1, mask_and_clamp=31)
                                    if lane < n_col:
                                        sRedL[(jb * self.num_warps + warp_of) * self.n_q
                                              + lane] = _lw
                                else:
                                    for q in cutlass.range_constexpr(n_col):
                                        lw = _bfly_sum(tSrS2[jb, q])
                                        if lane == 0:
                                            sRedL[(jb * self.num_warps + warp_of) * self.n_q
                                                  + q] = lw
                            softmax_barrier.arrive_and_wait()
                            if const_expr(self.scan_mode):
                                lslj = cute.make_rmem_tensor(BPR, Float32)
                                for jb in cutlass.range_constexpr(BPR):
                                    t = Float32(0.0)
                                    for w in cutlass.range_constexpr(self.num_warps):
                                        t = t + sRedL[(jb * self.num_warps + w) * self.n_q + ql]
                                    lslj[jb] = t
                            else:
                                if const_expr(self.gxr):
                                    # CLASS A.  Query q's BPR*num_warps partials are summed in
                                    # exactly the same left-to-right order, just on lane q instead
                                    # of identically in all 32 lanes of all 4 warps; and the
                                    # running (max, sum) recurrence is the same two ops on the same
                                    # operands, because `mml` in lane q IS the fold for query q.
                                    # row_sum then never leaves lane q -- the mPL epilogue is
                                    # re-laid out to match, so nothing has to be broadcast back.
                                    _lsl = Float32(0.0)
                                    for w in cutlass.range_constexpr(BPR * self.num_warps):
                                        _lsl = _lsl + sRedL[w * self.n_q + ql]
                                    _mmn = cute.arch.fmax(_gxm[0], mml)
                                    _gxs[0] = _gxs[0] * cute.arch.exp2(_gxm[0] - _mmn) + _lsl
                                    _gxm[0] = _mmn
                                else:
                                    for q in cutlass.range_constexpr(n_col):
                                        ls = Float32(0.0)
                                        for w in cutlass.range_constexpr(BPR * self.num_warps):
                                            ls = ls + sRedL[w * self.n_q + q]
                                        row_sum[q] = row_sum[q] * alpha[q] + ls

                            # ---- SCAN MODE: publish this round's per-BLOCK statistics ----------------
                            # sRedL is still laid out per (sub-block, warp) here -- the reduction above
                            # consumed it but did not clobber it -- so a block's own sum-exp is the sum
                            # over ITS four warps only. Paired with `row_max`, the reference those
                            # exponentials were taken against, (m, l) satisfies
                            #     block mass = exp2(m - M) * l
                            # for the global max M, which is exactly what `nvfp4_decode_select` computes.
                            # row_max is the RUNNING max at this round, not the block's own; the identity
                            # holds for any common reference, so that is fine.
                            if const_expr(self.scan_mode):
                                for jb in cutlass.range_constexpr(BPR):
                                    blk_s = r * BPR + jb
                                    # ATOMIC WITH `lslj` ABOVE -- do not land one without the other.
                                    # r2lb on its own (this publish left as a per-q SMEM reduction)
                                    # measures +9.8% / +10.1%: it leaves `lslj` computed and dead, and
                                    # the backend re-materialises the work it was deleting for free.
                                    # Together they are -34.5% / -35.0%.  Measured, both ways.
                                    # NO REDUCTION AT ALL -- and unlike `f3` this one is legal at any
                                    # bpr, because r2lb kept a SEPARATE lane partial per sub-block.
                                    # r1 left this lane's floored round max in `mml` (== row_max[lane]).
                                    # Dead slots clamp their INDEX onto a live block, so writing one
                                    # would overwrite a real block's statistics with a masked-out round.
                                    if (warp_of == 0) & (lane < n_col) & (blk_s < n_sel):
                                        sl_s = cutlass.min(blk_base + blk_s,
                                                           cutlass.max(n_sel_all - 1, Int32(0)))
                                        kb_s = self._kb(mBlkIdx, b_idx, g_idx, sl_s)
                                        mBM[b_idx, g_idx, kb_s, lane] = mml
                                        mBL[b_idx, g_idx, kb_s, lane] = lslj[jb]


                        # PV of the PREVIOUS round reads sP/sV and accumulates into O, all of which
                        # the writes below overwrite. The softmax above deliberately precedes this
                        # wait -- it is the only work that can overlap PV.
                        cute.arch.mbarrier_wait(mbar_ptr + self.mbar_pv_done, pv_phase)
                        pv_phase ^= 1

                        # P^T staging feeds the PV MMA, which scan mode does not run.
                        if const_expr(not self.scan_mode):
                            for jb in cutlass.range_constexpr(BPR):
                                if const_expr(self.gdp):
                                    sPj = sP[None, None, None, jb]
                                    for q in cutlass.range_constexpr(n_col):
                                        sPj[((Int32(q), _pkin), 0, _pkblk)] = tSrS2[jb, q].to(self.p_dtype)
                                elif const_expr(self.gpt):
                                    # CLASS A: same values, same addresses.  `_pt_lay` is
                                    # (key, q) with stride (n_q, 1), so one thread's whole P^T row
                                    # is n_q CONTIGUOUS F16 -- 2-byte scalar stores for no reason.
                                    for c in cutlass.range_constexpr(n_col // _PVW):
                                        for q in cutlass.range_constexpr(_PVW):
                                            _ptf[q] = tSrS2[jb, c * _PVW + q].to(self.p_dtype)
                                        cute.make_tensor(
                                            spt_base
                                            + (jb * self.n_block_size + key_row) * self.n_q
                                            + c * _PVW, _pt1_lay).store(_ptf.load())
                                else:
                                    sPT_j = cute.make_tensor(
                                        spt_base + jb * self.n_block_size * self.n_q, _pt_lay)
                                    for q in cutlass.range_constexpr(n_col):
                                        sPT_j[key_row, q] = tSrS2[jb, q].to(self.p_dtype)
                        for dt in cutlass.range_constexpr(
                                0 if ("noo" in ABL or self.scan_mode) else self.n_d_tile):
                            cute.copy(tiled_o_ld,
                                      cute.make_tensor(tOtO_t2r.iterator + dt * self.n_q,
                                                       tOtO_t2r.layout), o_frg)
                            for q in cutlass.range_constexpr(cute.size(o_frg)):
                                o_frg[q] = o_frg[q] * alpha[q]
                            cute.copy(tiled_o_st, o_frg,
                                      cute.make_tensor(tOtO_r2t.iterator + dt * self.n_q,
                                                       tOtO_r2t.layout))
                        cute.arch.fence_view_async_tmem_store()

                    # ---- 256-thread region ---------------------------------------------
                    # Publishes sSFVf/sPT to warps 4-7 AND keeps them from writing sV before PV
                    # retired: only warps 0-3 waited on mbar_pv_done, and 4-7 inherit that here.
                    compute_barrier.arrive_and_wait()
                    for jb in cutlass.range_constexpr(BPR):
                        for rr in cutlass.range_constexpr(
                                0 if ("nop" in ABL or self.scan_mode or self.gdp) else p_rest):
                            crd_p = p_crd[None, rr]
                            dst_p = cute.group_modes(
                                p_thr.partition_D(sP[None, None, None, jb]), 1)[None, rr]
                            sPT_j = cute.make_tensor(
                                spt_base + jb * self.n_block_size * self.n_q, _pt_lay)
                            for v in cutlass.range_constexpr(p_vec):
                                cp = crd_p[v]
                                dst_p[v] = sPT_j[cp[1], cp[0]]
                    for jb in cutlass.range_constexpr(BPR):
                        sSFVf_j = cute.make_tensor(
                            sfvf_base + jb * self.n_block_size * n_sf, _sfvf_lay)
                        stage_j = (r * BPR + jb) % self.kv_stage
                        if const_expr(self.gvq and "nov" not in ABL):
                            # quarter q of key k: d-tile q // 2, 64-d half q % 2; rr and rr + 4 of the cotiled
                            # order are the two halves of the same key (the V^T layout's d // 64 mode is rr bit 2)
                            _grp = (lane >> Int32(3)) & Int32(3)
                            _vdt0 = cute.group_modes(
                                v_thr.partition_D(sV[None, None, None, jb * self.n_d_tile]), 1)
                            _qld, _qsc, _qdst = [], [], []
                            for _rp in cutlass.range_constexpr(v_rest // 2):
                                # the cotiled rest order is by mode, colex: rr bit 0 is the V^T d // 64 mode, so
                                # rr = 2 m / 2 m + 1 are the two 64-d halves of the same key
                                _c0 = v_crd[None, 2 * _rp][0]
                                _kl = _c0[1]
                                _d0 = _c0[0]
                                for _s in cutlass.range_constexpr(4):
                                    _q = (_grp + Int32(_s)) & Int32(3)
                                    _qdt = _q >> Int32(1)
                                    _qh = _q & Int32(1)
                                    _dg = _q * Int32(64) + _d0          # quarter q = elements [64 q, 64 q + 64)
                                    _qld.append(cute.make_tensor(
                                        sVc4 + cute.assume((stage_j * self.n_block_size + _kl) * self.head_dim
                                                           + _dg, divby=8),
                                        cute.make_layout((v_vec,), stride=(1,))).load())
                                    _qsc.append(sSFVf_j[_kl, _dg // 16])
                                    _qdst.append(cute.group_modes(v_thr.partition_D(
                                        sV[None, None, None, Int32(jb * self.n_d_tile) + _qdt]), 1)[
                                        None, Int32(2 * _rp) + _qh])
                            for _i in cutlass.range_constexpr(len(_qld)):
                                _f16 = _dsl_compat.cvt_f4e2m1_f16_intrinsic(_qld[_i], v_vec)
                                _qdst[_i].store(cute.TensorSSA(_f16, (v_vec,), F16) * _qsc[_i])
                        if const_expr(self.gvp and not self.gvq and "nov" not in ABL):
                            _vld, _vsc, _vdst = [], [], []
                            for _dt in cutlass.range_constexpr(self.n_d_tile):
                                _vdt = cute.group_modes(
                                    v_thr.partition_D(sV[None, None, None, jb * self.n_d_tile + _dt]), 1)
                                for _rr in cutlass.range_constexpr(v_rest):
                                    _c0 = v_crd[None, _rr][0]
                                    _dg = _dt * self.d_tile + _c0[0]
                                    _kl = _c0[1]
                                    _vld.append(cute.make_tensor(
                                        sVc4 + (stage_j * self.n_block_size + _kl * (0 if "vcf" in ABL else 1))
                                        * self.head_dim + _dg,
                                        cute.make_layout((v_vec,), stride=(1,))).load())
                                    _vsc.append(sSFVf_j[_kl, _dg // 16])
                                    _vdst.append(_vdt[None, _rr])
                            for _i in cutlass.range_constexpr(len(_vld)):
                                _f16 = _dsl_compat.cvt_f4e2m1_f16_intrinsic(_vld[_i], v_vec)
                                _vdst[_i].store(cute.TensorSSA(_f16, (v_vec,), F16) * _vsc[_i])
                        for dt in cutlass.range_constexpr(
                                0 if ("nov" in ABL or self.scan_mode or self.gvp) else self.n_d_tile):
                            dst_t = sV[None, None, None, jb * self.n_d_tile + dt]
                            v_dst_t = cute.group_modes(v_thr.partition_D(dst_t), 1)
                            for rr in cutlass.range(v_rest, unroll=V_UNROLL):
                                crd_r = v_crd[None, rr]
                                cc0 = crd_r[0]
                                d_g = dt * self.d_tile + cc0[0]
                                key_l = cc0[1]
                                vsrc = cute.make_tensor(
                                    sVc4 + (stage_j * self.n_block_size + (key_l * (0 if "vcf" in ABL else 1))) * self.head_dim
                                    + d_g, cute.make_layout((v_vec,), stride=(1,)))
                                f16v = _dsl_compat.cvt_f4e2m1_f16_intrinsic(vsrc.load(), v_vec)
                                vssa = cute.TensorSSA(f16v, (v_vec,), F16)
                                v_dst_t[None, rr].store(vssa * sSFVf_j[key_l, d_g // 16])
                    # generic-proxy stores must be visible to the async proxy (UMMA)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_ptr + self.mbar_mma_go + (r & 1))

                # ================================================== epilogue =========
                cute.arch.mbarrier_wait(mbar_ptr + self.mbar_o_full, Int32(0))
                po_l = (b_idx * HKV + g_idx) * num_splits + split
                # SCAN MODE reads its answer from mBM/mBL and skips the merge, so mPO/mPM/mPL are
                # written and never read: a TMEM->register->GMEM round trip for 8 KB per CTA, 8 MB
                # across the 1024-CTA grid, plus the TMEM reads. The mbarrier wait above is KEPT --
                # it is the MMA warp's handshake and removing it would change the pipeline, not just
                # the stores.
                if const_expr(not self.scan_mode) and tidx < self.softmax_threads:
                    for dt in cutlass.range_constexpr(self.n_d_tile):
                        cute.copy(tiled_o_ld,
                                  cute.make_tensor(tOtO_t2r.iterator + dt * self.n_q,
                                                   tOtO_t2r.layout), o_frg)
                        d_g = dt * self.d_tile + key_row   # thread t owns TMEM lane t == dim t
                        for j in cutlass.range_constexpr(self.n_rep):
                            mPO[j, d_g, po_l] = o_frg[j]        # padded columns are not stored
                    if const_expr(self.gxr):
                        # row_sum lives on lane q now, so the publish moves with it.  Same values:
                        # _gxm[0] tracks row_max[lane] and _gxs[0] tracks row_sum[lane] through
                        # the identical recurrences.  n_rep <= n_q <= 32, so one warp covers it.
                        if (warp_of == 0) & (lane < Int32(self.n_rep)):
                            mPM[lane, po_l] = _gxm[0]
                            mPL[lane, po_l] = _gxs[0]
                    else:
                        if tidx == 0:
                            for j in cutlass.range_constexpr(self.n_rep):
                                mPM[j, po_l] = row_max[j]
                                mPL[j, po_l] = row_sum[j]

                tmem.relinquish_alloc_permit()
                tmem_alloc_barrier.arrive_and_wait()
                tmem.free(tmem_ptr)

    # ------------------------------------------------------------------ helpers
    def _kb(self, mBlkIdx, b, g, sl):
        """List slot -> KV block of the sequence (trace-time Python: identity for the scan / dense)."""
        return sl if self.identity_list else mBlkIdx[b, g, sl]

    def _hk(self, mBT, b, g, kb):
        """KV block -> index of its K region for kv-head g, ``(page * page_scale) * HKV + g``."""
        return (mBT[b, kb] * Int32(self.page_scale)) * Int32(self.num_kvheads) + g

    def _make_s2t(self, sSF: cute.Tensor, tSF: cute.Tensor):
        """m1_v2.py:468-482 == quack/gemm_sm100.py:1655-1688, verbatim."""
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_s2t_)
        tCtSF_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_s2t, tCtSF_s2t
