# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse decode on the CuTe-DSL tcgen05 kernels (``decode_kernels="cute"``): host side.

``cute_kernel.NVFP4PagedDecodeSplitK`` is the reference's deployed scan / gather kernel (block-scaled MXF4NVF4 QK,
the V dequant to f16, PV in fp32, split-K partials; one class also serves the dense decode) on the paged pool.
Same math as the Triton kernels (``kernels.py``): the same Q/K/V bytes, the block-scaled FP4 product (the
Triton kernels form it as an exact f16 product of the dequantised tiles), the same fp32 global-scale order,
softmax, P / V rounding to f16 and log2 merge -- up to fp32 summation order. What it needs:

* the K block scales of every page in BlockScaledBasicChunk order (``JQSPool.sfk_chunked``: the pack/store kernel
  writes them so, every K-scale reader follows the flag);
* the query in the kernel's pack: per KV group ``NQ = ceil(n_rep / 8) * 8`` rows of codes and global scales
  (padding rows: zero codes, scale 1) and, per (row, kv head), the E4M3 scales as one 128-row chunk-ordered block
  (padding rows 1.0) -- the ``nvfp4_pack`` bytes ``jqs_pack_rows`` writes, relaid.

One compile per (mode, geometry) at the first eager call; batch, split count and minimum list share per split
are runtime arguments, so every CUDA-graph batch size replays the same code. Scratch comes from the persistent
arena (stable addresses under capture). Split rule (measured, ``doc/JetQSparse.md`` 4.3): ``n0 = pow2 <= 16 *
SMs / (rows * KV heads)`` (the Triton rule), dense and scan ``n0 / 2`` splits, gather ``n0 / 4``; a split owns
at least 4 list slots in the scan and the gather.

``q_precision="full"`` (full-precision query in the gather / dense decode; the scan keeps the NVFP4 query): the CuTe
scan and selection run as always, the gather / dense decode FALL BACK to the Triton kernel (``kernels.
jqs_gather_full``; it reads the chunk-ordered K scales) with a logged warning. DESIGN NOTE -- why not in CuTe now: the
QK of ``NVFP4PagedDecodeSplitK`` is one tcgen05 block-scaled ``MmaMXF4NVF4Op`` (A = K codes FP4 [128 keys x D], B = Q
codes FP4 [n_q x D], E4M3 scales of both through TMEM: SFK TMA'd chunk-ordered, SFQ from the 128-row chunked Q pack),
with the two fp32 global scales applied to S by the softmax threads. A full-precision Q cannot enter that MMA: the
block-scaled kinds need both operands block-scaled (mxf4nvf4: E2M1 x E2M1 with E4M3 / 16; mxf8f6f4 mixes FP8 x FP4 but
only with UE8M0 scales per 32 elements, which the pool's E4M3 / 16 K scales are not), and K's per-key per-block scales
vary along the reduction axis, so they cannot be folded into Q. The gather therefore needs a kind::f16 QK: A = K
dequantised in software to f16 ``e2m1 x e4m3`` (exact; the way V already is: TMA the codes + scales, the 256 compute
threads convert into an MMA-layout SMEM tile), B = Q f16 [n_q x D] (one TMA per CTA, no SFQ), S in the same TMEM
columns; drop the SFK / SFQ TMEM copies and the qg factor of the score scale. Costs: (1) SMEM -- an f16 K tile is 128 x
D x 2 B = 64 KB at D = 256 on top of the gather's ~188 KB (cap 232,448 B), so it must be split into two 128-d halves (32
KB, the QK accumulated over two kind::f16 MMAs into S) or kv_stage cut from 3 to 2, plus Q f16 8 KB at n_q 16 (vs 2 KB
FP4 codes + 2 KB SFQ) -- or the dequantised K goes to TMEM instead (tcgen05.mma takes A from TMEM: 128 lanes x D/2
32-bit columns, 128 columns at D = 256, written by the compute threads with tcgen05.st), which needs no SMEM for K but
raises the gather's TMEM allocation from 128 to 256 columns (high water ~80 today, - 32 SFK / SFQ, + 128; a second CTA
per SM was never measured on this kernel class, so ESTIMATE: no occupancy cost); (2) a new handshake: the MMA warp may
issue QK only after the compute warps dequantised K (today QK issues straight off the TMA barrier), so the K dequant
joins the V dequant on the compute warps' critical path (the V dequant alone measured 33% of a gather step: ESTIMATE,
not measured, ~1.3-1.5x slower gather, which would still be ahead of the Triton gather's 1.5-2.2x gap at D 256); (3) the
dense decode is the same class (identity list), so it inherits the change; the scan (scan_mode) keeps the FP4 MMA.
Validation would follow ``test_jqs_cute.py`` (vs float64 on the dequantised K / V with the f16 query, vs the Triton
QFULL gather to fp32 summation order).

``bf16_blocks="sink_current"`` (``bf16_blocks.py``) is NATIVE here: the CuTe kernels keep serving every NVFP4 block and
small Triton kernels serve the two bf16 blocks around them -- after the CuTe scan the statistics of block 0 and of the
current block are recomputed from bf16 (``jqs_bf16_scan_fix``; the CuTe scan's are overwritten before the selection),
the CuTe gather walks the selection less those two blocks (a compacted list written by the bf16 partial's launch,
``jqs_bf16_partial(lists=True)``, which runs before the gather; the dense decode runs
the CuTe gather kernel over the list 1 .. nb - 2 with the dense split rule), and the bf16 blocks' partial
(``jqs_bf16_partial``) joins the merge as more splits (``EXTRA``). The fused Q pack also writes the standard layout
the Triton kernels read. With ``q_precision="full"`` the gather falls back to the Triton kernel as above (``EXCL``).
The other layouts (``sink``, ``current``, ``sink_window`` R; ``params.bf16_layout``) run the same way over
their kept blocks: the scan fix and the partial cover block 0 (when kept) and the window's blocks, the compacted list
drops a bf16 block 0 and the selected window blocks (``kernels._bf_nvfp4_range``; dense: the blocks before the window).

GQA groups above 16 query heads (n_q 24 / 32) are refused (``jqs_decode_attention_cute``): the q_terms=1 scan's S tiles
are 16 TMEM columns apart, so n_q 32 overlapped them (corrupt, run-to-run varying statistics) and n_q 24
does not compile.

``q_precision="nvfp4x2"`` is NATIVE (the cheap alternative to the design above): the query's NVFP4 pack q4 plus the
NVFP4 pack of the residual q - q4 (``kernels._pack_rows_x2``) both enter the block-scaled MMA -- stacked as one Q tile
of 2 n_q rows per KV group (one TMA, one 128-row SFQ block holding both terms' scales, ``_jqs_q_pack_cute_kernel(X2)``)
-- so a K tile's QK is ONE tcgen05 MMA of N = 2 n_q instead of n_q, and the softmax threads combine the two column
groups with their own global scales (``cute_kernel.NVFP4PagedDecodeSplitK(q_terms=2)``); the scan keeps q_terms=1.
"""

from __future__ import annotations

import importlib.util
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers

from .kernels import (_DECODE_WARPS, _RCP_2688, _RCP_6, _SCAN_PER_SM, _SCAN_STAGES, _SPLIT_CAP, JQSPool,
                      _jqs_scan_kernel, _num_sms, _pack_rows, _pack_rows_x2, _splits, _store_kv_body, _store_kv_plan,
                      adaptive_shortlist, fused_pack_enabled, jqs_gather_full, jqs_pack_rows, jqs_store_kv,
                      qk_scale_of, shortlist_budget, shortlist_tensors, tail_correction)
from .bf16_blocks import JQSBf16Buffers, bf16_merge_args, bf16_subtiles, jqs_bf16_partial, jqs_bf16_scan_fix, side_nbuf
from .params import JQS_BLOCK
from .transform import _rot_back_row
from .select import select_blocks

_MIN_PER = {"dense": 1, "scan": 4, "scanlist": 4, "gather": 4}
# the LISTED scan reads a quarter of the blocks with the same per-split fixed cost: half the scan's splits
# (measured: 32 rows x KV heads at 128K, 32 -> 16 splits 0.047 -> 0.041 ms; 64 rows, 16 -> 8 splits 0.074 -> 0.071)
_SPLIT_DIV = {"dense": 2, "scan": 2, "scanlist": 4, "gather": 4}
_AVAILABLE: Optional[bool] = None


def cute_decode_available() -> bool:
    """SM100-family GPU and an importable CuTe DSL (``nvidia-cutlass-dsl``)."""
    global _AVAILABLE
    if _AVAILABLE is None:
        ok = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10
        if ok:
            try:
                ok = importlib.util.find_spec("cutlass") is not None
                if ok:
                    import cutlass.cute  # noqa: F401
            except Exception:  # noqa: BLE001 - any import failure means "not available"
                ok = False
        _AVAILABLE = bool(ok)
    return _AVAILABLE


def cute_splits(rows_kv: int, mode: str) -> int:
    return max(1, _splits(rows_kv, 16, 64) // _SPLIT_DIV[mode])


#: The CuTe SCAN's split count on GB300 (152 SMs) per (head dim, decode rows x KV heads), MEASURED
#: (2026-10-01): L2-cold kernel time of every split count 1..152 at batch 1..64 x context 1K..250K (Nemotron 3 at head
#: dim 128; Qwen3.8 and Qwen3.6 at 256); per key the count with the least total time over the measured lengths:
#: 0.77-1.00x of the served rule's total, 1.00-1.05x of the per-length optimum. The statistics are bit-identical at
#: every split count (a split owns whole bpr-block rounds from a multiple of bpr, so every block's (m, l) is referenced
#: to the max of the same global slot triple; checked on every measured row). Mostly one wave (rows x splits <= 152),
#: or a whole number of waves at long contexts (e.g. 64 x 7 = 448 ~ 3 x 152).
_SCAN_SPLITS_GB300 = {
    128: {2: 76, 4: 38, 8: 19, 16: 9, 24: 6, 32: 9, 48: 3, 64: 2, 80: 5, 96: 3, 112: 4, 128: 1},
    256: {2: 76, 4: 38, 8: 19, 16: 9, 24: 6, 32: 9, 48: 3, 64: 7, 80: 5, 96: 3, 112: 4, 128: 1, 160: 6, 192: 3,
          224: 2, 256: 4},
}
_SCAN_TABLE_SMS = 152
#: ``JQS_SCAN_TABLE=1`` (experiments only): the measured table above instead of the served split rule for the scans
#: (``cute_splits(.., "scan")``, ``kernels._splits``). OFF by default: the table's one-wave
#: split counts leave the longest row's CTAs as the critical path once a batch's lengths differ -- a speed
#: review measured mixed-length batches 1.08-1.14x slower end to end on both Qwens and the CuTe
#: scan up to 2.4x slower per layer; the served rule gives bit-identical statistics (n_q 8 / 16).
_SCAN_TABLE = os.environ.get("JQS_SCAN_TABLE", "0") == "1"


def cute_scan_splits(rows_kv: int, head_dim: int, nq: int) -> int:
    """The CuTe scan's split count for ``rows_kv`` = decode rows x KV heads: the served rule (``cute_splits(..,
    "scan")``) -- or, with ``JQS_SCAN_TABLE=1``, the measured table (``_SCAN_SPLITS_GB300``) on the measured part, where
    the scan's statistics do not depend on the split count (``nq`` 8 or 16: the shipped scan schedule, a round's blocks
    referenced to the round max; at ``nq`` 32 they do depend on it); a rows x KV value the table lacks
    takes the table's structure: one full wave (``SMs // rows_kv``) up to the SM count, else the next smaller measured
    key's count."""
    served = cute_splits(rows_kv, "scan")
    tab = _SCAN_SPLITS_GB300.get(int(head_dim))
    if not _SCAN_TABLE or tab is None or nq & (nq - 1) or nq > 16 or _num_sms() != _SCAN_TABLE_SMS:
        return served
    if rows_kv in tab:
        return tab[rows_kv]
    if rows_kv <= _SCAN_TABLE_SMS:
        return max(1, _SCAN_TABLE_SMS // rows_kv)
    return tab[max(k for k in tab if k < rows_kv)]


# --------------------------------------------------------------------------------------------
# Q pack and merge (Triton)
# --------------------------------------------------------------------------------------------
@triton.jit
def _jqs_q_pack_cute_kernel(x_ptr, qc_ptr, qg_ptr, qsf_ptr, stride_x_t, stride_x_h, NREP: tl.constexpr,
                            NQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, RCP_2688: tl.constexpr,
                            RCP_6: tl.constexpr, sc_ptr=None, ss_ptr=None, sg_ptr=None, STD: tl.constexpr = False,
                            qc2_ptr=None, qg2_ptr=None, qsf2_ptr=None, X2: tl.constexpr = False,
                            ONE: tl.constexpr = True):
    """Q [T, H, D] -> codes [T, HKV*NQ, D/2], gscale [T, HKV*NQ] (group g owns rows [g*NQ, g*NQ+NQ); padding rows
    zero codes / gscale 1) and SFQ [T*HKV, 128-row chunk-ordered block] (rows >= n_rep scale 1.0). One program per
    (t, g, 16-row slab of the 128-row scale block); every byte of the three buffers is written. ``STD``: the same
    pack also written in the standard layout ``jqs_pack_rows`` produces (``sc / ss / sg`` = codes [T, H, D/2],
    E4M3 scale bits [T, H, D/16], gscale [T, H]; the Triton level-1 kernels read it) -- per row the same operations
    as ``_jqs_pack_rows_kernel`` (per-row maxima, elementwise rounding), so the same bytes in one launch.
    ``X2`` (``q_precision="nvfp4x2"``; ``kernels._pack_rows_x2``): the TWO-TERM pack for the q_terms=2 gather / dense
    kernel -- ``qc2 [T, HKV*2NQ, D/2]``, ``qg2 [T, HKV*2NQ]``, ``qsf2 [T*HKV, 128-row block]``: group g's rows [0, NQ)
    hold term 1 (the query's pack), rows [NQ, 2 NQ) term 2 (the residual's pack), padding rows zero codes / scale 1.0
    / gscale 1; ``ONE`` writes the single-term layout too (the scan's query, the same bytes as without X2)."""
    t = tl.program_id(0)
    g = tl.program_id(1)
    slab = tl.program_id(2)
    j = slab * 16 + tl.arange(0, 16)  # row inside the group's 128-row scale block
    real = j < NREP
    d = tl.arange(0, D)
    jj = tl.arange(0, D // 16)
    off = (jj[None, :] // 4) * 512 + (j[:, None] % 32) * 16 + (j[:, None] // 32) * 4 + (jj[None, :] % 4)
    if X2:
        # row j of the two-term block: term 1 of query j (j < NQ) or term 2 of query j - NQ (NQ <= j < 2 NQ)
        hj = tl.where(j < NQ, j, j - NQ)
        realx = (hj < NREP) & (j < 2 * NQ)
        x = tl.load(x_ptr + t.to(tl.int64) * stride_x_t + (g * NREP + hj)[:, None] * stride_x_h + d[None, :],
                    mask=realx[:, None], other=0.0)
        codes, sb, sg, c2, s2, g2 = _pack_rows_x2(x.to(tl.float32), 16, D, RCP_2688, RCP_6)
        is2 = j >= NQ
        cx = tl.where(realx[:, None], tl.where(is2[:, None], c2, codes), 0)
        sx = tl.where(realx[:, None], tl.where(is2[:, None], s2, sb), 0x38)  # E4M3 1.0
        gx = tl.where(realx, tl.where(is2, g2, sg), 1.0)
        inx = j < 2 * NQ
        rowx = (t.to(tl.int64) * HKV + g) * (2 * NQ) + j
        tl.store(qc2_ptr + rowx[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], cx, mask=inx[:, None])
        tl.store(qg2_ptr + rowx, gx, mask=inx)
        tl.store(qsf2_ptr + (t.to(tl.int64) * HKV + g) * (128 * (D // 16)) + off, sx)
        # below: the single-term layouts from term 1 of rows j < NREP (hj == j there)
    else:
        x = tl.load(x_ptr + t.to(tl.int64) * stride_x_t + (g * NREP + j)[:, None] * stride_x_h + d[None, :],
                    mask=real[:, None], other=0.0)
        codes, sb, sg = _pack_rows(x.to(tl.float32), 16, D, RCP_2688, RCP_6)
    codes = tl.where(real[:, None], codes, 0)
    sb = tl.where(real[:, None], sb, 0x38)  # E4M3 1.0
    sg = tl.where(real, sg, 1.0)
    if ONE:
        inq = j < NQ
        row = (t.to(tl.int64) * HKV + g) * NQ + j
        tl.store(qc_ptr + row[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], codes, mask=inq[:, None])
        tl.store(qg_ptr + row, sg, mask=inq)
        tl.store(qsf_ptr + (t.to(tl.int64) * HKV + g) * (128 * (D // 16)) + off, sb)
    if STD:
        row_s = t.to(tl.int64) * (HKV * NREP) + g * NREP + j
        tl.store(sc_ptr + row_s[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], codes, mask=real[:, None])
        tl.store(ss_ptr + row_s[:, None] * (D // 16) + jj[None, :], sb, mask=real[:, None])
        tl.store(sg_ptr + row_s, sg, mask=real)


@triton.jit
def _jqs_q_pack_cute_rows_kernel(x_ptr, qc_ptr, qg_ptr, qsf_ptr, stride_x_t, stride_x_h, NREP: tl.constexpr,
                                 NQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, RCP_2688: tl.constexpr,
                                 RCP_6: tl.constexpr, sc_ptr=None, ss_ptr=None, sg_ptr=None, STD: tl.constexpr = False,
                                 qc2_ptr=None, qg2_ptr=None, qsf2_ptr=None, X2: tl.constexpr = False,
                                 ONE: tl.constexpr = True, R: tl.constexpr = 1):
    """``_jqs_q_pack_cute_kernel``'s bytes (every buffer, every layout: ONE, STD, X2), packed by the REAL query rows
    only: programs ``p < ceil(NREP / R)`` pack ``R`` query rows of group ``g`` (the per-row operations of
    ``_pack_rows`` / ``_pack_rows_x2``: the same bytes), program ``p = ceil(NREP / R)`` writes the group's padding
    (codes 0 / gscale 1 of the rows past NREP, E4M3 1.0 in every scale row that holds no query). The slab kernel packs
    all 128 scale-block rows (7 of its 8 programs on padding) in 16-row tiles, whose latency dominated a decode step
    (9-36 us, 20-156 us with X2, vs 1.7-2.3 us for a 1-row program)."""
    _q_pack_cute_rows_body(tl.program_id(0), tl.program_id(1), tl.program_id(2), x_ptr, qc_ptr, qg_ptr, qsf_ptr,
                           stride_x_t, stride_x_h, NREP, NQ, HKV, D, RCP_2688, RCP_6, sc_ptr, ss_ptr, sg_ptr, STD,
                           qc2_ptr, qg2_ptr, qsf2_ptr, X2, ONE, R)


@triton.jit
def _q_pack_cute_rows_body(t, g, p, x_ptr, qc_ptr, qg_ptr, qsf_ptr, stride_x_t, stride_x_h, NREP: tl.constexpr,
                           NQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, RCP_2688: tl.constexpr,
                           RCP_6: tl.constexpr, sc_ptr, ss_ptr, sg_ptr, STD: tl.constexpr, qc2_ptr, qg2_ptr, qsf2_ptr,
                           X2: tl.constexpr, ONE: tl.constexpr, R: tl.constexpr):
    """Program ``(t, g, p)`` of ``_jqs_q_pack_cute_rows_kernel`` (also the Q half of ``_jqs_cute_qpack_store_kernel``)."""
    NPROG: tl.constexpr = (NREP + R - 1) // R
    d = tl.arange(0, D)
    jj = tl.arange(0, D // 16)
    sfb = (t.to(tl.int64) * HKV + g) * (128 * (D // 16))
    if p < NPROG:
        j = p * R + tl.arange(0, R)  # query rows of the group
        real = j < NREP
        x = tl.load(x_ptr + t.to(tl.int64) * stride_x_t + (g * NREP + j)[:, None] * stride_x_h + d[None, :],
                    mask=real[:, None], other=0.0)
        off = (jj[None, :] // 4) * 512 + (j[:, None] % 32) * 16 + (j[:, None] // 32) * 4 + (jj[None, :] % 4)
        if X2:
            codes, sb, sg, c2, s2, g2 = _pack_rows_x2(x.to(tl.float32), R, D, RCP_2688, RCP_6)
            rowx = (t.to(tl.int64) * HKV + g) * (2 * NQ) + j
            tl.store(qc2_ptr + rowx[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], codes, mask=real[:, None])
            tl.store(qc2_ptr + (rowx + NQ)[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], c2,
                     mask=real[:, None])
            tl.store(qg2_ptr + rowx, sg, mask=real)
            tl.store(qg2_ptr + rowx + NQ, g2, mask=real)
            j2 = j + NQ
            off2 = (jj[None, :] // 4) * 512 + (j2[:, None] % 32) * 16 + (j2[:, None] // 32) * 4 + (jj[None, :] % 4)
            tl.store(qsf2_ptr + sfb + off, sb, mask=real[:, None])
            tl.store(qsf2_ptr + sfb + off2, s2, mask=real[:, None])
        else:
            codes, sb, sg = _pack_rows(x.to(tl.float32), R, D, RCP_2688, RCP_6)
        if ONE:
            row = (t.to(tl.int64) * HKV + g) * NQ + j
            tl.store(qc_ptr + row[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], codes, mask=real[:, None])
            tl.store(qg_ptr + row, sg, mask=real)
            tl.store(qsf_ptr + sfb + off, sb, mask=real[:, None])
        if STD:
            row_s = t.to(tl.int64) * (HKV * NREP) + g * NREP + j
            tl.store(sc_ptr + row_s[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], codes, mask=real[:, None])
            tl.store(ss_ptr + row_s[:, None] * (D // 16) + jj[None, :], sb, mask=real[:, None])
            tl.store(sg_ptr + row_s, sg, mask=real)
    else:
        # the group's padding: every scale row that holds no query = E4M3 1.0; code rows past NREP = 0, gscale 1
        r = tl.arange(0, 128)
        offr = (jj[None, :] // 4) * 512 + (r[:, None] % 32) * 16 + (r[:, None] // 32) * 4 + (jj[None, :] % 4)
        ones = tl.full((128, D // 16), 0x38, tl.uint8)
        zc = tl.zeros((128, D // 2), tl.uint8)
        if ONE:
            pad = r >= NREP
            tl.store(qsf_ptr + sfb + offr, ones, mask=pad[:, None])
            prow = (t.to(tl.int64) * HKV + g) * NQ + r
            pc = pad & (r < NQ)
            tl.store(qc_ptr + prow[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], zc, mask=pc[:, None])
            tl.store(qg_ptr + prow, tl.full((128,), 1.0, tl.float32), mask=pc)
        if X2:
            # rows [NREP, NQ) and [NQ + NREP, 2 NQ) of the two-term block, and every scale row from 2 NQ on
            pad2 = ((r >= NREP) & (r < NQ)) | ((r >= NQ + NREP) & (r < 2 * NQ)) | (r >= 2 * NQ)
            tl.store(qsf2_ptr + sfb + offr, ones, mask=pad2[:, None])
            prow2 = (t.to(tl.int64) * HKV + g) * (2 * NQ) + r
            pc2 = pad2 & (r < 2 * NQ)
            tl.store(qc2_ptr + prow2[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], zc, mask=pc2[:, None])
            tl.store(qg2_ptr + prow2, tl.full((128,), 1.0, tl.float32), mask=pc2)


@triton.jit
def _jqs_cute_qpack_store_kernel(
    x_ptr, qc_ptr, qg_ptr, qsf_ptr, stride_x_t, stride_x_h, T,  # the decode query and its CuTe pack (as the rows kernel)
    k_ptr, v_ptr, pool_u8, pool_f32, bt_ptr, req_ptr, pos_ptr, N, stride_k_n, stride_k_h, stride_v_n, stride_v_h,
    stride_bt, slot_bytes,  # the K / V store's arguments (kernels._jqs_pack_store_kernel's)
    NREP: tl.constexpr, NQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, RCP_2688: tl.constexpr,
    RCP_6: tl.constexpr, HEAD_BYTES: tl.constexpr, PAGE_BYTES: tl.constexpr, BLOCK_R: tl.constexpr,
    sc_ptr=None, ss_ptr=None, sg_ptr=None, STD: tl.constexpr = False,
    qc2_ptr=None, qg2_ptr=None, qsf2_ptr=None, X2: tl.constexpr = False, ONE: tl.constexpr = True,
    R: tl.constexpr = 1,
    SFK_CHUNKED: tl.constexpr = False, gs_ptr=None, MSE: tl.constexpr = False, FIXED_GS: tl.constexpr = False,
    xmu_ptr=None, xs_ptr=None, xsg_ptr=None,
    XF: tl.constexpr = False, HAS_MU: tl.constexpr = False, HAS_S: tl.constexpr = False,
    ROT_K: tl.constexpr = False, ROT_V: tl.constexpr = False, LOG2D: tl.constexpr = 0,
    INV_SQRT_D: tl.constexpr = 1.0,
    side_ptr=None, sslot_ptr=None, slen_ptr=None, SIDE: tl.constexpr = False, BF_SINK: tl.constexpr = True,
    BF_W: tl.constexpr = 1,
):
    """ONE launch for a decode step's CuTe query pack and its new tokens' K / V store: programs ``[0, T * HKV *
    (cdiv(NREP, R) + 1))`` are ``_jqs_q_pack_cute_rows_kernel`` programs ``(t, g, p)`` (every layout it writes: ONE /
    STD / X2), the rest ``kernels._jqs_pack_store_kernel`` programs ``(tile, KV head, K | V)`` -- the same device code
    on the same tiles, so the Q buffers and the pool / side-buffer bytes are those of the two launches."""
    pid = tl.program_id(0)
    NZ: tl.constexpr = (NREP + R - 1) // R + 1
    nqp = T * (HKV * NZ)
    if pid < nqp:
        _q_pack_cute_rows_body(pid // (HKV * NZ), (pid // NZ) % HKV, pid % NZ, x_ptr, qc_ptr, qg_ptr, qsf_ptr,
                               stride_x_t, stride_x_h, NREP, NQ, HKV, D, RCP_2688, RCP_6, sc_ptr, ss_ptr, sg_ptr, STD,
                               qc2_ptr, qg2_ptr, qsf2_ptr, X2, ONE, R)
    else:
        p = pid - nqp
        _store_kv_body(p // (2 * HKV), (p // 2) % HKV, p % 2, HKV,
                       k_ptr, v_ptr, pool_u8, pool_f32, bt_ptr, req_ptr, pos_ptr, N, stride_k_n, stride_k_h,
                       stride_v_n, stride_v_h, stride_bt, slot_bytes, D, HEAD_BYTES, PAGE_BYTES, BLOCK_R, RCP_2688,
                       RCP_6, SFK_CHUNKED, gs_ptr, MSE, FIXED_GS, xmu_ptr, xs_ptr, xsg_ptr, XF, HAS_MU, HAS_S, ROT_K,
                       ROT_V, LOG2D, INV_SQRT_D, side_ptr, sslot_ptr, slen_ptr, SIDE, BF_SINK, BF_W)


@triton.jit
def _jqs_merge_cute_kernel(po_ptr, pm_ptr, pl_ptr, out_ptr, len_ptr, cnt_ptr, nspl, min_per, stride_out_t,
                           stride_out_h, NSPL_P2: tl.constexpr, NQ: tl.constexpr, NREP: tl.constexpr,
                           HKV: tl.constexpr, D: tl.constexpr, GATHER: tl.constexpr,
                           xo_ptr=None, xm_ptr=None, xl_ptr=None, EXTRA: tl.constexpr = False, NX: tl.constexpr = 4,
                           rsg_ptr=None, ROT: tl.constexpr = False, LOG2D: tl.constexpr = 0,
                           INV_SQRT_D: tl.constexpr = 1.0, NXP2: tl.constexpr = 0):
    """``_merge_exp2`` over the splits that own blocks (the kernel's share rule; the others wrote nothing):
    out[t, g*NREP + j] = sum_s w_s O_s / sum_s w_s l_s, w_s = exp2(m_s - M) (0 -> 1). ``EXTRA``
    (``bf16_blocks="sink_current"``): the bf16 blocks' NX partials ``xo [T, NX, H, D]`` / ``xm, xl [T, NX, H]`` are NX
    more splits."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    g = h // NREP
    j = h % NREP
    if GATHER:
        n_all = tl.load(cnt_ptr + t * HKV + g)
    else:
        n_all = (tl.load(len_ptr + t) + 127) // 128
    per = tl.maximum((n_all + nspl - 1) // nspl, min_per)
    nlive = (n_all + per - 1) // per
    s = tl.arange(0, NSPL_P2)
    sm = s < nlive
    row = ((t.to(tl.int64) * HKV + g) * nspl + s) * NQ + j
    m = tl.load(pm_ptr + row, mask=sm, other=float("-inf"))
    l = tl.load(pl_ptr + row, mask=sm, other=0.0)
    if EXTRA:
        if NXP2 == 0:
            xr = (t.to(tl.int64) * NX + tl.arange(0, NX)) * (HKV * NREP) + h
            mx = tl.load(xm_ptr + xr)
            lx = tl.load(xl_ptr + xr)
        else:
            # a non-power-of-two count of bf16 partials (sink_window): padded lanes carry the neutral (-inf, 0, 0)
            xi = tl.arange(0, NXP2)
            xmask = xi < NX
            xr = (t.to(tl.int64) * NX + xi) * (HKV * NREP) + h
            mx = tl.load(xm_ptr + xr, mask=xmask, other=float("-inf"))
            lx = tl.load(xl_ptr + xr, mask=xmask, other=0.0)
        M = tl.maximum(tl.max(m, axis=0), tl.max(mx, axis=0))
        alive = M != float("-inf")
        w = tl.where(sm & (m != float("-inf")) & alive, tl.exp2(tl.where(alive, m - M, 0.0)), 0.0)
        wx = tl.where(alive & (mx != float("-inf")), tl.exp2(tl.where(alive, mx - M, 0.0)), 0.0)
        o = tl.load(po_ptr + row[:, None] * D + tl.arange(0, D)[None, :], mask=sm[:, None], other=0.0)
        if NXP2 == 0:
            ox = tl.load(xo_ptr + xr[:, None] * D + tl.arange(0, D)[None, :])
        else:
            ox = tl.load(xo_ptr + xr[:, None] * D + tl.arange(0, D)[None, :], mask=xmask[:, None], other=0.0)
        num = tl.sum(o * w[:, None], axis=0) + tl.sum(ox * wx[:, None], axis=0)
        den = tl.sum(l * w, axis=0) + tl.sum(lx * wx, axis=0)
    else:
        M = tl.max(m, axis=0)
        w = tl.where(sm & (m != float("-inf")), tl.exp2(m - M), 0.0)
        o = tl.load(po_ptr + row[:, None] * D + tl.arange(0, D)[None, :], mask=sm[:, None], other=0.0)
        num = tl.sum(o * w[:, None], axis=0)
        den = tl.sum(l * w, axis=0)
    out = num / tl.where(den == 0.0, 1.0, den)
    if ROT:  # transform_file with rotate_v: o = H^T o' (transform._rot_back_row)
        out = _rot_back_row(out, rsg_ptr, D, LOG2D, INV_SQRT_D)
    tl.store(out_ptr + t.to(tl.int64) * stride_out_t + h * stride_out_h + tl.arange(0, D),
             out.to(out_ptr.dtype.element_ty))


# --------------------------------------------------------------------------------------------
# launch
# --------------------------------------------------------------------------------------------
class _Cute:
    """CuTe DSL handles, imported once; compiled kernels, pointer tuples and stream handles cached (the eager
    per-call host cost is what the kernel call itself costs)."""

    def __init__(self):
        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass import Float32, Int32
        from cutlass.cute.runtime import make_ptr

        from .cute_kernel import NVFP4PagedDecodeSplitK

        self.cuda, self.cutlass, self.cute = cuda, cutlass, cute
        self.Float32, self.Int32, self.make_ptr = Float32, Int32, make_ptr
        self.Kernel = NVFP4PagedDecodeSplitK
        self.compiled: dict = {}
        self.ptrs: dict = {}
        self.streams: dict = {}

    def stream(self):
        s = torch.cuda.current_stream().cuda_stream
        h = self.streams.get(s)
        if h is None:
            h = self.streams[s] = self.cuda.CUstream(s)
        return h


_STATE: Optional[_Cute] = None


def _state() -> _Cute:
    global _STATE
    if _STATE is None:
        _STATE = _Cute()
    return _STATE


class JQSCuteBuffers:
    """CuTe decode scratch from the persistent arena (stable addresses under CUDA graphs). Every byte a kernel
    reads is written earlier in the same step, so the arena's stale contents never matter."""

    def __init__(self, *, t: int, h: int, kv: int, d: int, maxb: int, nq: int, nspl: int, sparse: bool,
                 two_level: bool = False, std_pack: bool = False, x2: bool = False):
        reserve = torch.cuda.is_current_stream_capturing()
        mb = get_memory_buffers()

        def buf(shape, dtype, name):
            return mb.get_buffer(list(shape), dtype, buffer_name=f"jqs_cute_{name}", reserve_buffer=reserve)

        self.qc = buf((t, kv * nq, d // 2), torch.uint8, "qc")
        self.qg = buf((t, kv * nq), torch.float32, "qg")
        self.qsf = buf((t * kv, 128 * (d // 16)), torch.uint8, "qsf")
        if x2:  # q_precision="nvfp4x2": the two-term pack of the q_terms=2 gather / dense kernel
            self.qc2 = buf((t, kv * 2 * nq, d // 2), torch.uint8, "qc2")
            self.qg2 = buf((t, kv * 2 * nq), torch.float32, "qg2")
            self.qsf2 = buf((t * kv, 128 * (d // 16)), torch.uint8, "qsf2")
        self.po = buf((t * kv * nspl, nq, d), torch.float32, "po")
        self.pm = buf((t * kv * nspl, nq), torch.float32, "pm")
        self.pl = buf((t * kv * nspl, nq), torch.float32, "pl")
        if sparse:
            self.bm = buf((t, kv, maxb, nq), torch.float32, "bm")
            self.bl = buf((t, kv, maxb, nq), torch.float32, "bl")
            self.idx = buf((t, kv, maxb), torch.int32, "idx")
            self.cnt = buf((t, kv), torch.int32, "cnt")
            self.theta = buf((t * h,), torch.float32, "theta")
        if two_level or std_pack:  # the standard-layout packed Q (the Triton level 1; the bf16-block kernels)
            self.qc_t = buf((t, h, d // 2), torch.uint8, "qc_t")
            self.qs_t = buf((t, h, d // 16), torch.uint8, "qs_t")
            self.qg_t = buf((t, h), torch.float32, "qg_t")
        if two_level:  # first-level statistics (the Triton sub-sampled scan) + shortlist
            self.bm1 = buf((t, kv, maxb, nq), torch.float32, "bm1")
            self.bl1 = buf((t, kv, maxb, nq), torch.float32, "bl1")
            self.idx1 = buf((t, kv, maxb), torch.int32, "idx1")
            self.cnt1 = buf((t, kv), torch.int32, "cnt1")


def _launch(mode: str, st: _Cute, bufs: JQSCuteBuffers, pool: JQSPool, block_table: torch.Tensor,
            req_idx: torch.Tensor, kv_lens: torch.Tensor, idx: torch.Tensor, cnt: torch.Tensor, bm: torch.Tensor,
            bl: torch.Tensor, *, t: int, h: int, nq: int, nspl: int, min_per: int, sm_scale: float,
            x2: bool = False) -> None:
    """``x2`` (``q_precision="nvfp4x2"``; gather / dense only): the ``q_terms=2`` kernel on the two-term pack
    ``bufs.qc2 / qg2 / qsf2``."""
    kv, d = pool.num_kv_heads, pool.head_dim
    maxb = block_table.shape[1]
    base = pool.u8.data_ptr()
    if x2 and mode.startswith("scan"):
        raise ValueError("the scan keeps the single NVFP4 query (q_terms=1)")
    q_c, q_g, q_sf = (bufs.qc2, bufs.qg2, bufs.qsf2) if x2 else (bufs.qc, bufs.qg, bufs.qsf)
    # the K-scale / row-scale pointers are base + head_dim-dependent offsets: the geometry is part of the key (a pool
    # freed and re-allocated at the same address for another head_dim must not reuse the old offsets)
    pkey = (mode, x2, base, d, pool.head_bytes, q_c.data_ptr(), q_g.data_ptr(), q_sf.data_ptr(),
            bufs.po.data_ptr(), bufs.pm.data_ptr(), bufs.pl.data_ptr(), bm.data_ptr(), bl.data_ptr(),
            block_table.data_ptr(), req_idx.data_ptr(), kv_lens.data_ptr(), idx.data_ptr(), cnt.data_ptr())
    ptrs = st.ptrs.get(pkey)
    if ptrs is None:
        c = st.cutlass
        fp4, e4m3, u8, f32, i32 = c.Float4E2M1FN, c.Float8E4M3FN, c.Uint8, st.Float32, c.Int32
        gm = st.cute.AddressSpace.gmem
        p16 = lambda addr, dt: st.make_ptr(dt, addr, gm, assumed_align=16)  # noqa: E731
        p4 = lambda addr, dt: st.make_ptr(dt, addr, gm, assumed_align=4)  # noqa: E731
        ptrs = (p16(q_c.data_ptr(), fp4), p16(q_sf.data_ptr(), e4m3), p16(q_g.data_ptr(), f32),
                p16(base, fp4), p16(base + JQS_BLOCK * (d // 2), e4m3),
                p16(base + JQS_BLOCK * (d // 2 + d // 16), f32),
                p16(base, u8), p16(base + JQS_BLOCK * (d // 2), e4m3),
                p16(base + JQS_BLOCK * (d // 2 + d // 16), f32),
                p4(block_table.data_ptr(), i32), p4(req_idx.data_ptr(), i32), p4(kv_lens.data_ptr(), i32),
                p4(idx.data_ptr(), i32), p4(cnt.data_ptr(), i32),
                p16(bufs.po.data_ptr(), f32), p16(bufs.pm.data_ptr(), f32), p16(bufs.pl.data_ptr(), f32),
                p16(bm.data_ptr(), f32), p16(bl.data_ptr(), f32))
        if len(st.ptrs) > 4096:
            st.ptrs.clear()
        st.ptrs[pkey] = ptrs
    stream = st.stream()
    ps = pool.slot_bytes // pool.page_bytes
    nh = pool.u8.numel() // pool.head_bytes
    key = (mode, x2, h, kv, d, maxb, nh, pool.head_bytes, ps, block_table.stride(0))
    fn = st.compiled.get(key)
    I32, F32 = st.Int32, st.Float32
    if fn is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Jet-QSparse CuTe decode kernel first requested inside CUDA-graph capture "
                               "(the eager warm-up step compiles it)")
        if ps * pool.page_bytes != pool.slot_bytes:
            raise ValueError(f"slot {pool.slot_bytes} B is not a whole number of {pool.page_bytes} B pages")
        kern = st.Kernel(n_rep=h // kv, num_kvheads=kv, head_dim=d, max_blocks=maxb, n_heads_total=nh,
                         head_bytes=pool.head_bytes, page_scale=ps, bt_stride=block_table.stride(0),
                         scan_mode=mode.startswith("scan"), identity_list=(mode in ("scan", "dense")),
                         **({"q_terms": 2} if x2 else {}))
        fn = st.compiled[key] = st.cute.compile(kern, *ptrs, kv * nq * (2 if x2 else 1), I32(t),
                                                I32(block_table.shape[0]), I32(nspl), I32(min_per), F32(sm_scale),
                                                stream)
    fn(*ptrs, I32(t), I32(block_table.shape[0]), I32(nspl), I32(min_per), F32(sm_scale), stream)


def _bf16_partial_and_lists(qstd, q, pool, bf16_slot, req_idx, kv_lens, idx, cnt, xb, *, sm_scale, h, sparse, x2):
    """``sink_current`` on CuTe: the bf16 blocks' partial (the step's NVFP4 query in the standard layout, or --
    nvfp4x2: the bf16 blocks' K is not FP4 -- the full-precision query) and the CuTe kernels' block list without the
    two bf16 blocks, in one launch (``jqs_bf16_partial(lists=True)``)."""
    if x2:
        jqs_bf16_partial(None, q, pool, bf16_slot, req_idx, kv_lens, idx, cnt, xb, sm_scale=sm_scale, h=h,
                         sparse=sparse, q_full=True, lists=True)
    else:
        jqs_bf16_partial(qstd, None, pool, bf16_slot, req_idx, kv_lens, idx, cnt, xb, sm_scale=sm_scale, h=h,
                         sparse=sparse, lists=True)


def jqs_decode_attention_cute(
    q: torch.Tensor,
    pool: JQSPool,
    block_table: torch.Tensor,
    req_idx: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    sm_scale: float,
    output: torch.Tensor,
    sparse: bool,
    tau: Optional[torch.Tensor] = None,
    cap_tok: Optional[torch.Tensor] = None,
    union_blocks: int = 0,
    union_frac: float = 0.0,
    union_min: int = 0,
    select_iters: int = 16,
    return_selection: bool = False,
    max_live_blocks: Optional[int] = None,
    ranking: str = "exact",
    shortlist_factor: float = 4.0,
    shortlist_frac: float = 0.25,
    shortlist_min: int = 256,
    shortlist_omit: float = 0.0,
    shortlist_tau: Optional[torch.Tensor] = None,
    shortlist_cap: Optional[torch.Tensor] = None,
    tail_mass: str = "l1bottom",
    shortlist_blocks: int = 0,
    q_full: bool = False,
    bf16_slot: Optional[torch.Tensor] = None,
    q_x2: bool = False,
    inverse=None,
    kv_store: Optional[dict] = None,
):
    """``jqs_decode_attention`` on the CuTe kernels (same contract; ``pool.sfk_chunked`` required; ``kv_store``: the
    step's K / V store in the CuTe query pack's launch, ``_jqs_cute_qpack_store_kernel``). ``q_x2``
    (``q_precision="nvfp4x2"``): the gather / dense decode run NATIVELY on the q_terms=2 kernel (the two-term pack,
    one block-scaled MMA of N = 2 n_q per K tile); the scan keeps the single NVFP4 query; the bf16 blocks use the
    full-precision query. The two-level
    ranking's first level (the sub-sampled scan) runs the Triton scan kernel on the chunk-ordered pool; the exact
    scan of the shortlist is the CuTe scan kernel with a block list (``scanlist``: ``scan_mode`` without the
    identity list). ``q_full`` (``q_precision="full"``): scan and selection as always (NVFP4 query), the gather /
    dense decode on the Triton kernel with the full-precision query (see the module docstring's design note).
    ``bf16_slot`` (``bf16_blocks="sink_current"``): block 0 and the current block from the bf16 side buffer (module
    docstring)."""
    if not pool.sfk_chunked:
        raise ValueError("the CuTe decode kernels read chunk-ordered K scales (JQSPool(kernels='cute'))")
    t, h, d = q.shape
    kv = pool.num_kv_heads
    g = h // kv
    if h % kv or g > 16:
        # n_q = ceil(g / 8) * 8 > 16: the q_terms=1 scan's S tiles sit 16 TMEM columns apart (cute_kernel.py
        # tmem_s_stride), so at n_q 32 adjacent S slots overlap and the scan statistics come back corrupt and
        # nondeterministic; n_q 24 does not compile ("24 is not a valid Repetition")
        raise ValueError(f"Jet-QSparse CuTe decode supports GQA groups of up to 16 query heads (n_q <= 16); got H={h}, "
                         f"KV={kv} (group {h // max(kv, 1)}, n_q {max(8, (h // max(kv, 1) + 7) // 8 * 8)}). Groups of "
                         f"17-32 heads would need the CuTe scan's S-tile TMEM stride sized to n_q: use fewer query heads "
                         f"per KV head (e.g. tensor parallelism) -- the Triton kernels cap groups at 16 as well")
    if d % 128:
        raise ValueError(f"Jet-QSparse CuTe decode needs head_dim % 128 == 0 (got {d})")
    if q.stride(2) != 1:
        raise ValueError("Jet-QSparse CuTe decode needs a unit stride over head_dim")
    if q_full and q_x2:
        raise ValueError("q_full and q_x2 are exclusive query precisions")
    if kv_store is not None and q_full and not sparse:
        # this path packs no query (the Triton full-query gather below): the store keeps its own launch
        jqs_store_kv(pool=pool, **kv_store)
        kv_store = None
    if q_full:
        from tensorrt_llm.logger import logger

        logger.warning_once(
            "Jet-QSparse q_precision='full' on a CuTe-served layer: the scan and the selection run on the CuTe kernels "
            "(NVFP4 query), the gather / dense decode FALL BACK to the Triton kernel with the full-precision query (the "
            "CuTe QK is a block-scaled FP4 MMA; design note in cute_decode.py)", key="jqs_qfull_cute_fallback")
        if not sparse:
            # dense: every block through the Triton gather; no CuTe launch, no CuTe query pack
            jqs_gather_full(q, pool, block_table, req_idx, kv_lens, None, None, sm_scale=sm_scale, output=output,
                            sparse=False, **({"bf16_slot": bf16_slot} if bf16_slot is not None else {}),
                            **({"inverse": inverse} if inverse is not None else {}))
            if return_selection:
                qc = torch.empty((t, h, d // 2), dtype=torch.uint8, device=q.device)
                qs = torch.empty((t, h, d // 16), dtype=torch.uint8, device=q.device)
                qg = torch.empty((t, h), dtype=torch.float32, device=q.device)
                jqs_pack_rows(q, qc, qs, qg)
                return output, dict(qc=qc, qs=qs, qg=qg)
            return output
    nq = max(8, (g + 7) // 8 * 8)
    maxb = block_table.shape[1]
    st = _state()
    mode = "gather" if sparse else "dense"
    nspl = cute_splits(t * kv, mode)
    two_level = sparse and ranking != "exact"
    tail_on = two_level and tail_correction(union_blocks, union_frac, ranking, tail_mass)
    stride = int(ranking[3:]) if ranking.startswith("sub") else 0
    bf = bf16_slot is not None
    x2 = bool(q_x2)
    # the standard-layout pack: the Triton level 1 of a two-level step; sink_current's bf16 scan fix (sparse) and,
    # unless nvfp4x2 hands them the full-precision query, its bf16 partial
    need_std = two_level or (bf and (sparse or not x2))
    bufs = JQSCuteBuffers(t=t, h=h, kv=kv, d=d, maxb=maxb, nq=nq, nspl=nspl, sparse=sparse, two_level=two_level,
                          std_pack=need_std, **({"x2": True} if x2 else {}))
    # a two-level step packs Q once for both consumers: the kernel's layout and, for the Triton level 1, the
    # standard layout (the same bytes jqs_pack_rows writes; one launch instead of two); sink_current's bf16-block
    # kernels read the standard layout too; nvfp4x2 writes the two-term pack of the gather / dense kernel in the
    # same launch (and the single-term layout only for a scan)
    fuse_pack = need_std and fused_pack_enabled()
    std = dict(sc_ptr=bufs.qc_t, ss_ptr=bufs.qs_t, sg_ptr=bufs.qg_t, STD=True) if fuse_pack else {}
    if x2:
        std.update(qc2_ptr=bufs.qc2, qg2_ptr=bufs.qg2, qsf2_ptr=bufs.qsf2, X2=True, ONE=sparse)
    # one program per real query row (+ one writing the padding): _jqs_q_pack_cute_kernel's bytes, a fraction of its
    # latency at decode sizes
    plan = _store_kv_plan(pool=pool, **kv_store) if kv_store is not None else None
    if plan is not None:
        # ... and the step's K / V store in the same launch (_jqs_cute_qpack_store_kernel: the same bytes)
        args, kw, n_st, _, rows_st = plan
        grid = (t * kv * (g + 1) + triton.cdiv(n_st, rows_st) * kv * 2,)
        _jqs_cute_qpack_store_kernel[grid](q, bufs.qc, bufs.qg, bufs.qsf, q.stride(0), q.stride(1), t, *args, NREP=g,
                                           NQ=nq, HKV=kv, R=1, **std, num_warps=4, **kw)
    else:
        _jqs_q_pack_cute_rows_kernel[(t, kv, g + 1)](q, bufs.qc, bufs.qg, bufs.qsf, q.stride(0), q.stride(1), NREP=g,
                                                     NQ=nq, HKV=kv, D=d, RCP_2688=_RCP_2688, RCP_6=_RCP_6, R=1, **std,
                                                     num_warps=4)
    if need_std and not two_level and not fuse_pack:
        jqs_pack_rows(q, bufs.qc_t, bufs.qs_t, bufs.qg_t)
    qstd = (bufs.qc_t, bufs.qs_t, bufs.qg_t) if need_std else None
    common = dict(t=t, h=h, nq=nq, sm_scale=sm_scale)
    if sparse:
        if two_level:
            # level 1 ranks the blocks: the Triton sub-sampled scan (every `stride`-th key of every block) or the
            # key-summary scores (cen16); the shortlist is its top set
            if not fuse_pack:
                jqs_pack_rows(q, bufs.qc_t, bufs.qs_t, bufs.qg_t)
            bh = 16 if g <= 16 else 32
            if stride:
                nsplit_scan = _splits(t * kv, _SCAN_PER_SM, _SPLIT_CAP)
                _jqs_scan_kernel[(t, kv, nsplit_scan)](
                    bufs.qc_t, bufs.qs_t, bufs.qg_t, pool.u8, pool.f32, block_table, req_idx, kv_lens, kv_lens,
                    kv_lens, bufs.bm1, bufs.bl1, qk_scale_of(sm_scale), block_table.stride(0), pool.slot_bytes, maxb,
                    H=h, KV=kv, GROUP=g, NQ=nq, BLOCK_H=bh, D=d, HEAD_BYTES=pool.head_bytes,
                    NSPLIT=nsplit_scan, SFK_CHUNKED=pool.sfk_chunked, STRIDE=stride, num_warps=_DECODE_WARPS,
                    num_stages=_SCAN_STAGES)
            else:
                from .rank_kernels import jqs_rank_summaries

                # the summary pass also pre-fills the level-2 statistics of every live block with (-3e38, 0)
                jqs_rank_summaries(bufs.qc_t, bufs.qs_t, bufs.qg_t, pool, block_table, req_idx, kv_lens, bufs.bm1,
                                   bufs.bl1, sm_scale=sm_scale, h=h, kv=kv, nq=nq, block_h=bh,
                                   fill=(bufs.bm, bufs.bl))
            if adaptive_shortlist(union_blocks, union_frac, shortlist_omit):
                # the adaptive shortlist (kernels.py): the level-1 statistics through the tau rule with
                # shortlist_omit as the omitted-mass allowance, no cap, floor shortlist_min by group-max mass
                sl_tau, sl_cap = shortlist_tensors(h, shortlist_omit, q.device, shortlist_tau, shortlist_cap)
                select_blocks(bufs.bm1, bufs.bl1, sl_tau, sl_cap, kv_lens, hkv=kv, n_rep=g, n_q=nq,
                              num_splits=maxb, max_blocks=maxb, blk_idx=bufs.idx1, blk_cnt=bufs.cnt1,
                              theta=bufs.theta, keys_per_block=JQS_BLOCK, iters=select_iters,
                              min_blocks=shortlist_min, nb_axis=max_live_blocks)
            else:
                sl_blocks, sl_frac, sl_min = shortlist_budget(union_blocks, union_frac, union_min, shortlist_factor,
                                                              shortlist_frac, shortlist_min, shortlist_blocks)
                select_blocks(bufs.bm1, bufs.bl1, tau, cap_tok, kv_lens, hkv=kv, n_rep=g, n_q=nq,
                              num_splits=maxb, max_blocks=maxb, blk_idx=bufs.idx1, blk_cnt=bufs.cnt1,
                              theta=bufs.theta, keys_per_block=JQS_BLOCK, iters=select_iters,
                              union_blocks=sl_blocks, union_frac=sl_frac, union_min=sl_min, nb_axis=max_live_blocks)
            # level 2: the exact CuTe scan of the shortlist only; every other live block keeps zero mass (filled by
            # the summary pass, or here for the sub-sampled level 1)
            if stride:
                bufs.bm.fill_(-3.0e38)
                bufs.bl.zero_()
            _launch("scanlist", st, bufs, pool, block_table, req_idx, kv_lens, bufs.idx1, bufs.cnt1, bufs.bm,
                    bufs.bl, nspl=cute_splits(t * kv, "scanlist"), min_per=_MIN_PER["scanlist"], **common)
        else:
            # the scan's partial pointers are bound but never written; bm / bl are its output
            _launch("scan", st, bufs, pool, block_table, req_idx, kv_lens, kv_lens, kv_lens, bufs.bm, bufs.bl,
                    nspl=cute_scan_splits(t * kv, d, nq), min_per=_MIN_PER["scan"], **common)
        if bf:
            # sink_current: the statistics of block 0 and of the current block from bf16 (listed: if shortlisted)
            jqs_bf16_scan_fix(*qstd, pool, bf16_slot, req_idx, kv_lens, bufs.bm, bufs.bl, sm_scale=sm_scale, h=h,
                              nq=nq, listed=(bufs.idx1, bufs.cnt1) if two_level else None)
        select_blocks(bufs.bm, bufs.bl, tau, cap_tok, kv_lens, hkv=kv, n_rep=g, n_q=nq,
                      num_splits=maxb, max_blocks=maxb, blk_idx=bufs.idx, blk_cnt=bufs.cnt,
                      theta=bufs.theta, keys_per_block=JQS_BLOCK, iters=select_iters,
                      union_blocks=union_blocks, union_frac=union_frac, union_min=union_min,
                      nb_axis=max_live_blocks, pm1=bufs.bm1 if tail_on else None, pl1=bufs.bl1 if tail_on else None,
                      tail_mass=tail_on)
        idx, cnt = bufs.idx, bufs.cnt
        if q_full:
            # the full-precision query's gather: the Triton kernel over the CuTe selection (and the Triton merge)
            jqs_gather_full(q, pool, block_table, req_idx, kv_lens, idx, cnt, sm_scale=sm_scale, output=output,
                            sparse=True, **({"bf16_slot": bf16_slot} if bf else {}),
                            **({"inverse": inverse} if inverse is not None else {}))
        elif bf:
            # sink_current: the bf16 blocks' partial + the selection less block 0 and the current block (one launch),
            # then the CuTe gather over that list
            xb = JQSBf16Buffers(t=t, h=h, kv=kv, d=d, maxb=maxb, lists=True, nx=bf16_subtiles(t, kv, side_nbuf(pool)))
            _bf16_partial_and_lists(qstd, q, pool, bf16_slot, req_idx, kv_lens, idx, cnt, xb, sm_scale=sm_scale, h=h,
                                    sparse=True, x2=x2)
            _launch("gather", st, bufs, pool, block_table, req_idx, kv_lens, xb.idx2, xb.cnt2, bufs.po, bufs.pl,
                    nspl=nspl, min_per=_MIN_PER["gather"], x2=x2, **common)
        else:
            _launch("gather", st, bufs, pool, block_table, req_idx, kv_lens, idx, cnt, bufs.po, bufs.pl,
                    nspl=nspl, min_per=_MIN_PER["gather"], x2=x2, **common)
    elif bf:
        # sink_current, dense: the bf16 blocks' partial + the list 1 .. nb - 2 (one launch), then the CuTe gather kernel
        # over that list with the dense decode's split rule
        idx = cnt = kv_lens
        xb = JQSBf16Buffers(t=t, h=h, kv=kv, d=d, maxb=maxb, lists=True, nx=bf16_subtiles(t, kv, side_nbuf(pool)))
        _bf16_partial_and_lists(qstd, q, pool, bf16_slot, req_idx, kv_lens, None, None, xb, sm_scale=sm_scale, h=h,
                                sparse=False, x2=x2)
        _launch("gather", st, bufs, pool, block_table, req_idx, kv_lens, xb.idx2, xb.cnt2, bufs.po, bufs.pl,
                nspl=nspl, min_per=_MIN_PER["dense"], x2=x2, **common)
    else:
        # identity list: no index buffer is read, the block statistics pointers are never written
        idx = cnt = kv_lens
        _launch("dense", st, bufs, pool, block_table, req_idx, kv_lens, idx, cnt, bufs.po, bufs.pl,
                nspl=nspl, min_per=_MIN_PER["dense"], x2=x2, **common)
    if not q_full and bf:
        # the CuTe splits over the compacted list + the bf16 blocks' partials (computed above) as more splits
        _jqs_merge_cute_kernel[(t, h)](bufs.po, bufs.pm, bufs.pl, output, kv_lens, xb.cnt2, nspl, _MIN_PER[mode],
                                       output.stride(0), output.stride(1), NSPL_P2=triton.next_power_of_2(nspl),
                                       NQ=nq, NREP=g, HKV=kv, D=d, GATHER=True, **bf16_merge_args(xb), num_warps=4,
                                       **(inverse.merge_kernel_args() if inverse is not None else {}))
    elif not q_full:
        _jqs_merge_cute_kernel[(t, h)](bufs.po, bufs.pm, bufs.pl, output, kv_lens, cnt, nspl, _MIN_PER[mode],
                                       output.stride(0), output.stride(1), NSPL_P2=triton.next_power_of_2(nspl),
                                       NQ=nq, NREP=g, HKV=kv, D=d, GATHER=sparse, num_warps=4,
                                       **(inverse.merge_kernel_args() if inverse is not None else {}))
    if return_selection:
        # the standard-layout pack of the same query (the float64 checks and the kappa counters read it)
        qc = torch.empty((t, h, d // 2), dtype=torch.uint8, device=q.device)
        qs = torch.empty((t, h, d // 16), dtype=torch.uint8, device=q.device)
        qg = torch.empty((t, h), dtype=torch.float32, device=q.device)
        sel = {}
        if x2:  # and the residual's (the two-term query of the gather), in the same layout
            from .kernels import jqs_pack_rows_x2

            qc2, qs2, qg2 = torch.empty_like(qc), torch.empty_like(qs), torch.empty_like(qg)
            jqs_pack_rows_x2(q, qc, qs, qg, qc2, qs2, qg2)
            sel.update(qc2=qc2, qs2=qs2, qg2=qg2)
        else:
            jqs_pack_rows(q, qc, qs, qg)
        sel.update(qc=qc, qs=qs, qg=qg)
        if sparse:
            sel.update(idx=bufs.idx, cnt=bufs.cnt, bm=bufs.bm, bl=bufs.bl, nq=nq)
        if two_level:
            sel.update(idx1=bufs.idx1, cnt1=bufs.cnt1, bm1=bufs.bm1, bl1=bufs.bl1)
        return output, sel
    return output


__all__ = ["JQSCuteBuffers", "cute_decode_available", "cute_scan_splits", "cute_splits", "jqs_decode_attention_cute"]
