# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Triton kernels for Jet-QSparse (design: doc/JetQSparse.md) on a paged NVFP4 KV pool.

Pool layout (``cache_manager.py``): one KV page = 128 tokens = one selection block. A layer's K page
and V page sit in the same V2 slot (V at ``+page_bytes``); inside a page, per KV head ``h`` at
``h * 128 * row_bytes``: E2M1 codes ``[128, D/2]`` (low nibble = even element), E4M3 block scales
``[128, D/16]``, fp32 global scales ``[128]`` (``row_bytes = D/2 + D/16 + 4``). A pool that serves the CuTe
decode kernels (``JQSPool(kernels="cute")``, ``cute_decode.py``) keeps a K page's block scales in the
BlockScaledBasicChunk order the tcgen05 block-scaled MMA reads, ``(j // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 +
j % 4`` for row ``r`` and scale ``j`` (V pages stay row-major); every K-scale reader here follows ``SFK_CHUNKED``.

Numerics follow the reference CuTe kernels operation for operation, up to fp32 summation order:

* ``_pack_rows``: ``nvfp4_pack`` bit for bit (``tl.math.div_rn`` where torch divides tensor by
  tensor, a multiply by the fp32 reciprocal where torch divides by a Python scalar, hardware RNE
  to E4M3, round-half-to-even into E2M1);
* QK (scan, gather, prefill): ``e2m1 * e4m3`` is exact in f16, so the f16 tensor-core product of
  the dequantised Q and K tiles, accumulated in fp32, computes the block-scaled FP4 MMA's sum (up to
  fp32 summation order); the two fp32 global scales are applied to the score: decode ``s = S * (gk *
  (gq * sm_scale * log2e))``, prefill ``s = S * (gk * ((sm_scale * log2e) * gq))``. (``tl.dot_scaled``
  -- the FP4 MMA itself -- agrees to 6e-6 and is 1.5x faster at D=256 on Triton 3.8 / sm_103, but only
  when its result is accumulated across the loop; a fresh score tile per block, which every kernel here
  needs, fails in TritonGPUOptimizeAccumulatorInit -- the limitation the reference records for 3.6);
* decode (gather): per block ``m = max(m_old, max(s))`` floored at -3e38, ``p = exp2(s - m)`` in
  fp32, ``l = l * exp2(m_old - m) + sum(p)``, P rounded to f16, ``V = f16(e2m1) * f16(e4m3 *
  gv)`` (an f16 product), PV in fp32; partials (unnormalised O, m, l) merged in log2 units;
* scan: per block ``(m_b, l_b)`` with ``l_b = sum exp2(s - m_b)`` (the selector's block mass
  ``exp2(m_b - M) * l_b`` is invariant to the reference max, as in the reference's round max);
* prefill (``prefill="native"``): running max with the all-dead guard, P f16, ``V = f16(e2m1 * (e4m3 *
  gv))``, output ``O * (1 / l)``; ``prefill="fmha"`` runs the same attention through the trtllm-gen context
  FMHA on f16 expansions of the NVFP4 values (``jqs_prefill_attention_fmha``).

E2M1 -> f16 uses the Blackwell ``cvt.rn.f16x2.e2m1x2`` instruction (the reference kernel's
``cvt_f4e2m1x8_to_f16x8``). Every decode launch has a shape-only grid and reads lengths from
device memory, so the decode step is CUDA-graph capturable.

Accuracy options (``params.JQSparseParams``; every one off compiles exactly the code above): ``QFULL`` (gather,
dense decode, native prefill; ``q_precision="full"``) reads the full-precision query rows and rounds them to f16 for
the tensor-core product with the exact f16 K tile, ``s = S * (gk * (sm_scale * log2e))`` (no query scale); the scan
keeps the packed query. ``MSE`` / ``FIXED_GS`` (the K/V pack only; ``scale_search="mse"`` /
``global_scale="tensor"``) change how ``_pack_rows`` picks the block scales / the global scale, not the format.
``bf16_blocks="sink_current"`` (``bf16_blocks.py``): ``EXCL`` (gather) skips block 0 and the current block, whose
bf16 partials join the merge as more splits (``EXTRA``); ``BF16`` (native prefill) loads those two blocks from the
bf16 side buffer. The other ``bf16_blocks`` choices (``sink``, ``current``, ``sink_window`` R) set the
constexprs ``BF_SINK`` (block 0 always bf16) and ``BF_W`` (the W most recent blocks, the current one included, in
bf16; the side buffer holds ``NBUF = 1 + W`` blocks: block 0 at entry 0, block ``b >= 1`` at ``1 + (b - 1) % W``);
``BF_SINK=True, BF_W=1`` (the defaults) is ``sink_current`` and compiles the same code as before.
``QX2`` (gather, dense decode; ``q_precision="nvfp4x2"``): the second NVFP4 query term -- the pack
of the residual ``q - q4`` (``_pack_rows_x2``) -- joins the first ONCE per program, ``f16(q4 * gq1 + r4 * gq2)``, and
the block loop multiplies that f16 query (one MMA per block, as ``QFULL``); the CuTe kernels multiply the two FP4
terms exactly (one block-scaled MMA of N = 2 n_q).
``XF`` (the K / V store; ``transform_file``): the K / V half of the transform (``transform._xf_kv_rows``: the mean,
``s``, the randomized Hadamard) applied in the store kernel itself, bit-identical to transforming first.
"""

from __future__ import annotations

from typing import Optional

import math
import os

import numpy as np

import torch
import triton
import triton.language as tl

try:  # Triton >= 3.2: the backend-dispatching libdevice
    from triton.language.extra import libdevice as _libdevice
except ImportError:  # pragma: no cover - older Triton
    from triton.language.extra.cuda import libdevice as _libdevice

from tensorrt_llm._torch.memory_buffer_utils import get_memory_buffers

from .params import JQS_BLOCK, jqs_row_bytes
from .select import select_blocks
from .transform import _rot_back_row, _xf_kv_rows

#: ``JQS_FUSED_PACK=0``: a two-level CuTe step packs Q twice (the kernel layout, then the standard layout for the
#: Triton level 1) instead of once (``cute_decode._jqs_q_pack_cute_kernel(STD=True)``: the same bytes, -5 us per step).
#: The selections stay their own launches: running a static budget's top-N inside the level kernels' last-arriving
#: split was bit-identical but slower on GB300 (2026-09-28: the selector's NB-wide vectors need ~144 registers and
#: cut the streaming kernels' occupancy, or spill under a cap; the bisection's latency is on the critical path anyway).
_FUSED_PACK = os.environ.get("JQS_FUSED_PACK", "1") != "0"
#: ``JQS_PACK_STORE_FUSED=0``: a pure decode step stores the new tokens' K / V and packs the query in two launches
#: (``jqs_store_kv`` from the module, then the decode's pack) instead of one (``jqs_qpack_store`` / the CuTe
#: ``_jqs_cute_qpack_store_kernel``; the same bytes).
_PACK_STORE_FUSED = os.environ.get("JQS_PACK_STORE_FUSED", "1") != "0"

LOG2E = 1.4426950408889634
_RCP_2688 = float(np.float32(1.0) / np.float32(2688.0))  # torch: x / (6 * 448) = x * fp32(1/2688)
_RCP_6 = float(np.float32(1.0) / np.float32(6.0))  # torch: x / 6.0 = x * fp32(1/6)
_NUM_SMS: Optional[int] = None


def _num_sms() -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    return _NUM_SMS


def _pow2_floor(x: int) -> int:
    return 1 << (max(1, int(x)).bit_length() - 1)


def _splits(rows: int, per_sm: int, cap: int = 64) -> int:
    return max(1, min(cap, _pow2_floor((per_sm * _num_sms()) // max(1, rows))))


def qk_scale_of(sm_scale: float) -> float:
    """``sm_scale * LOG2E`` rounded as the reference kernel forms it (fp32 x fp32)."""
    return float(np.float32(sm_scale) * np.float32(LOG2E))


# --------------------------------------------------------------------------------------------
# device helpers
# --------------------------------------------------------------------------------------------
@triton.jit
def _e2m1_f16(codes):
    """Packed E2M1 bytes ``[R, C]`` -> f16 values ``[R, 2C]`` (low nibble = even element)."""
    y = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b8 b0, b1, b2, b3;
        mov.b32 {b0, b1, b2, b3}, $4;
        cvt.rn.f16x2.e2m1x2 $0, b0;
        cvt.rn.f16x2.e2m1x2 $1, b1;
        cvt.rn.f16x2.e2m1x2 $2, b2;
        cvt.rn.f16x2.e2m1x2 $3, b3;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[codes],
        dtype=tl.int32,
        is_pure=True,
        pack=4,
    )
    lo = y.to(tl.int16).to(tl.float16, bitcast=True)
    hi = (y >> 16).to(tl.int16).to(tl.float16, bitcast=True)
    R: tl.constexpr = codes.shape[0]
    C: tl.constexpr = codes.shape[1]
    return tl.reshape(tl.join(lo, hi), (R, 2 * C))


@triton.jit
def _e4m3_f32(b):
    return b.to(tl.float8e4nv, bitcast=True).to(tl.float32)


@triton.jit
def _sf_off(r, D: tl.constexpr, CHUNKED: tl.constexpr):
    """Byte offsets ``[len(r), D/16]`` of rows ``r``' E4M3 scales inside a page region's scale block: row-major,
    or (``CHUNKED``, K pages of a CuTe-served pool) BlockScaledBasicChunk order."""
    j = tl.arange(0, D // 16)[None, :]
    if CHUNKED:
        return (j // 4) * 512 + (r[:, None] % 32) * 16 + (r[:, None] // 32) * 4 + (j % 4)
    else:
        return r[:, None] * (D // 16) + j


@triton.jit
def _scale16(x, sc, R: tl.constexpr, D: tl.constexpr):
    """``x [R, D] * sc [R, D/16]`` broadcast over each 16-element block (same dtype)."""
    return tl.reshape(tl.reshape(x, (R, D // 16, 16)) * sc[:, :, None], (R, D))


@triton.jit
def _e2m1_mag(a):
    """``|E2M1(u)|`` for ``a = |u|``, ``u`` already clamped to [-6, 6]: round to nearest, ties to even (the index
    rule of ``_pack_rows``)."""
    idx = ((a > 0.25).to(tl.int32) + (a > 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
           + (a > 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a > 3.5).to(tl.int32)
           + (a > 5.0).to(tl.int32)
           + (a == 0.75).to(tl.int32) + (a == 1.75).to(tl.int32) + (a == 3.5).to(tl.int32))
    return tl.where(idx < 4, idx.to(tl.float32) * 0.5,
                    tl.where(idx == 4, 2.0, tl.where(idx == 5, 3.0, tl.where(idx == 6, 4.0, 6.0))))


@triton.jit
def _q_f16(q):
    """``q_precision="full"``: the query (bf16 / f16 / fp32) as the f16 MMA operand -- RNE (exact for bf16 in f16's
    normal range), saturated at +-65504 where f16 would overflow to inf (an inf query gives inf * 0 = NaN scores),
    NaN kept (``quant.q_full_f16``)."""
    x = q.to(tl.float32)
    return tl.where(x != x, x, tl.minimum(tl.maximum(x, -65504.0), 65504.0)).to(tl.float16)


@triton.jit
def _side_tile_f16(side_ptr, slot, which, role, h, KV: tl.constexpr, D: tl.constexpr, NBUF: tl.constexpr = 2):
    """``bf16_blocks``: rows ``[128, D]`` of the bf16 side buffer ``[slots, NBUF, 2, KV, 128, D]`` at (slot, entry
    ``which`` (sink_current: 0 block 0 / 1 the current block; ``_bf_entry``), role = 0 K / 1 V, KV head h) as the f16
    MMA operand (``_q_f16``: exact for bf16 in f16's normal range, saturated at +-65504)."""
    base = (((slot.to(tl.int64) * NBUF + which) * 2 + role) * KV + h) * (128 * D)
    r = tl.arange(0, 128)
    return _q_f16(tl.load(side_ptr + base + r[:, None] * D + tl.arange(0, D)[None, :]))


@triton.jit
def _bf_entry(b, W: tl.constexpr):
    """``bf16_blocks``: the side-buffer entry of block ``b`` -- 0 for block 0, ``1 + (b - 1) % W`` (the ring of the W
    most recent blocks) for ``b >= 1`` (W = 0: block 0 only)."""
    if W == 0:
        return b * 0
    else:
        return tl.where(b == 0, 0, 1 + (b - 1) % W)


@triton.jit
def _bf_kept(b, cur, SINK: tl.constexpr, W: tl.constexpr):
    """``bf16_blocks``: block ``b <= cur`` of a sequence whose current block is ``cur`` is kept in bf16 -- block 0 if
    ``SINK`` or while it lies in the window (``cur < W``), block ``b >= 1`` if ``b >= cur - W + 1``."""
    if SINK:
        k0 = b == 0
    else:
        k0 = (b == 0) & (cur < W)
    if W == 0:
        return k0
    else:
        return k0 | ((b >= 1) & (b >= cur - W + 1))


@triton.jit
def _bf_nvfp4_range(lst0, cnt, S, DENSE: tl.constexpr, SINK: tl.constexpr, W: tl.constexpr, WP2: tl.constexpr):
    """``bf16_blocks`` (a general layout): ``(s0, n)`` of the blocks the NVFP4 kernels walk for a row of length ``S``
    -- dense: blocks ``[s0, lo)``; sparse (the ascending list at ``lst0`` of ``cnt`` entries): entries ``[s0, s0 +
    n)``, i.e. less a leading block 0 when it is bf16 and less the trailing entries ``>= lo`` (the selected blocks of
    the window ``lo .. cur``; they are the list's last entries, at most W). ``s0`` = 1 when block 0 is bf16."""
    cur = (S - 1) // 128
    if SINK:
        b0 = cur >= 0
    else:
        b0 = cur < W
    if W == 0:
        lo = cur + 1
    else:
        lo = tl.maximum(cur - W + 1, 1)
    if DENSE:
        s0 = b0.to(tl.int32)
        n = tl.maximum(lo - s0, 0)
    else:
        s0 = ((tl.load(lst0) == 0) & b0).to(tl.int32)
        if W == 0:
            ntail = 0
        else:
            jj = tl.arange(0, WP2)
            jm = (jj < W) & (jj < cnt)
            tail = tl.load(lst0 + tl.maximum(cnt - 1 - jj, 0), mask=jm, other=-1)
            ntail = tl.sum(((tail >= lo) & jm).to(tl.int32), 0)
        n = tl.maximum(cnt - s0 - ntail, 0)
    return s0, n


@triton.jit
def _mse_eval(blk, y, b_amax, s_g, r, RCP_6: tl.constexpr):
    """``scale_search="mse"``: the block scale ``E4M3(r * amax / 6 / s_g)`` of every block of ``blk [R, NB, 16]`` and
    its squared reconstruction error IN UNITS OF THE GLOBAL SCALE, ``sum (|x| / s_g - |q| * s_b)^2`` with ``y = |x| /
    s_g`` (the same argmin as in x's units, which would underflow fp32 for tiny rows) -> ``(err [R, NB], val [R, NB])``,
    val = the E4M3 value in fp32 before the 0 -> 1 guard (``quant.nvfp4_pack_reference`` operation for operation, up
    to the order of the 16-term error sum)."""
    t = tl.math.div_rn((b_amax * r) * RCP_6, s_g[:, None] + tl.zeros_like(b_amax))
    t = tl.minimum(tl.maximum(t, 0.0), 448.0)
    val = t.to(tl.float8e4nv).to(tl.float32)
    s_b = tl.where(val == 0.0, 1.0, val)
    den = s_g[:, None] * s_b
    u = tl.math.div_rn(blk, den[:, :, None] + tl.zeros_like(blk))
    u = tl.minimum(tl.maximum(u, -6.0), 6.0)
    e = y - _e2m1_mag(tl.abs(u)) * s_b[:, :, None]
    err = tl.sum(e * e, axis=2)
    return err, val


@triton.jit
def _mse_candidate(blk, y, b_amax, s_g, r, best_err, best_val, RCP_6: tl.constexpr):
    """The next ratio ``r`` of the search: ``(best_err, best_val)`` keep, per block, the least error so far and its
    E4M3 value -- strictly less, so the first ratio wins ties, and a NaN error never replaces the incumbent (as in
    the reference)."""
    err, val = _mse_eval(blk, y, b_amax, s_g, r, RCP_6)
    better = err < best_err
    return tl.where(better, err, best_err), tl.where(better, val, best_val)


@triton.jit
def _pack_rows(x, R: tl.constexpr, D: tl.constexpr, RCP_2688: tl.constexpr, RCP_6: tl.constexpr,
               MSE: tl.constexpr = False, FIXED_GS: tl.constexpr = False, gs_row=None):
    """``nvfp4_pack`` of fp32 rows ``x [R, D]`` -> (codes u8 [R, D/2], scale bits u8 [R, D/16],
    global scale fp32 [R]). Accuracy options (``quant.nvfp4_pack_reference``): ``MSE`` = each block's scale is the
    least-squared-error one of ``MSE_CLIP_RATIOS x`` its amax; ``FIXED_GS`` = the global scale is ``gs_row [R]``
    (a per-(layer, KV head) constant, ``global_scale="tensor"``) instead of the row's ``amax / 2688``."""
    if FIXED_GS:
        s_g = gs_row
    else:
        amax = tl.max(tl.abs(x), axis=1)
        s_g = amax * RCP_2688
    s_g = tl.where(s_g == 0.0, 1.0, s_g)
    blk = tl.reshape(x, (R, D // 16, 16))
    b_amax = tl.max(tl.abs(blk), axis=2)
    if MSE:
        # the ratios of quant.MSE_CLIP_RATIOS, in order; errors in units of s_g (y = |x| / s_g)
        y = tl.math.div_rn(tl.abs(blk), s_g[:, None, None] + tl.zeros_like(blk))
        # the first ratio is taken unconditionally, as in the reference: an inf / NaN error (|x| / s_g past fp32 under
        # a far too small fixed global scale) keeps r = 1's scale instead of falling back to the 0 -> 1.0 guard
        best_err, best_val = _mse_eval(blk, y, b_amax, s_g, 1.0, RCP_6)
        best_err, best_val = _mse_candidate(blk, y, b_amax, s_g, 0.95, best_err, best_val, RCP_6)
        best_err, best_val = _mse_candidate(blk, y, b_amax, s_g, 0.9, best_err, best_val, RCP_6)
        best_err, best_val = _mse_candidate(blk, y, b_amax, s_g, 0.85, best_err, best_val, RCP_6)
        best_err, best_val = _mse_candidate(blk, y, b_amax, s_g, 0.8, best_err, best_val, RCP_6)
        sb8 = best_val.to(tl.float8e4nv)  # exact: best_val is an E4M3 value
    else:
        t = tl.math.div_rn(b_amax * RCP_6, s_g[:, None] + tl.zeros_like(b_amax))
        t = tl.minimum(tl.maximum(t, 0.0), 448.0)
        sb8 = t.to(tl.float8e4nv)
    s_b = sb8.to(tl.float32)
    s_b = tl.where(s_b == 0.0, 1.0, s_b)
    sb_bits = tl.where(sb8.to(tl.float32) == 0.0, 0x38, sb8.to(tl.uint8, bitcast=True))  # 1.0 = 0x38
    den = s_g[:, None] * s_b
    u = tl.math.div_rn(blk, den[:, :, None] + tl.zeros_like(blk))
    u = tl.minimum(tl.maximum(u, -6.0), 6.0)
    a = tl.abs(u)
    idx = ((a > 0.25).to(tl.int32) + (a > 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
           + (a > 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a > 3.5).to(tl.int32)
           + (a > 5.0).to(tl.int32)
           + (a == 0.75).to(tl.int32) + (a == 1.75).to(tl.int32) + (a == 3.5).to(tl.int32))
    neg = (u < 0.0) & (idx > 0)
    nib = idx | (neg.to(tl.int32) << 3)
    nib = tl.reshape(nib, (R, D // 2, 2))
    even, odd = tl.split(nib)
    codes = (even | (odd << 4)).to(tl.uint8)
    return codes, sb_bits.to(tl.uint8), s_g


@triton.jit
def _dequant_rows(codes, sb_bits, s_g, R: tl.constexpr, D: tl.constexpr):
    """The fp32 value a kernel reconstructs from a pack: ``e2m1 * (s_b * s_g)`` (``quant.nvfp4_unpack_reference``,
    operation for operation: the E2M1 values and E4M3 scales are exact in fp32). Both products are ``mul.rn``: a
    consumer's subtraction must not contract with them into an FMA (one rounding instead of the reference's two)."""
    eff = _libdevice.mul_rn(_e4m3_f32(sb_bits), s_g[:, None] + tl.zeros_like(sb_bits.to(tl.float32)))
    val = tl.reshape(_e2m1_f16(codes).to(tl.float32), (R, D // 16, 16))
    return tl.reshape(_libdevice.mul_rn(val, eff[:, :, None] + tl.zeros_like(val)), (R, D))


@triton.jit
def _pack_rows_x2(x, R: tl.constexpr, D: tl.constexpr, RCP_2688: tl.constexpr, RCP_6: tl.constexpr):
    """``q_precision="nvfp4x2"``: the two-term NVFP4 pack of fp32 rows ``x [R, D]`` (``quant.nvfp4x2_pack_reference``)
    -> (codes1, scales1, gs1, codes2, scales2, gs2): term 1 = ``_pack_rows(x)`` (the same bytes as the single pack),
    term 2 = ``_pack_rows`` of the residual ``x - dequant(term 1)`` with its own per-row global scale."""
    c1, s1, g1 = _pack_rows(x, R, D, RCP_2688, RCP_6)
    r = x - _dequant_rows(c1, s1, g1, R, D)
    c2, s2, g2 = _pack_rows(r, R, D, RCP_2688, RCP_6)
    return c1, s1, g1, c2, s2, g2


# --------------------------------------------------------------------------------------------
# packing: Q into a scratch buffer, K/V into the paged pool
# --------------------------------------------------------------------------------------------
@triton.jit
def _pack_q_rows_body(pid, h, x_ptr, codes_ptr, sc_ptr, gs_ptr, N, stride_x_n, stride_x_h,
                      H: tl.constexpr, D: tl.constexpr, BLOCK_R: tl.constexpr, RCP_2688: tl.constexpr,
                      RCP_6: tl.constexpr, codes2_ptr=None, sc2_ptr=None, gs2_ptr=None, X2: tl.constexpr = False):
    """One program of the query pack: rows ``[pid * BLOCK_R, +BLOCK_R)`` of head ``h`` (``_jqs_pack_rows_kernel``;
    ``X2``: ``_jqs_pack_rows_x2_kernel``, term 2 into ``codes2 / sc2 / gs2``). Also the Q half of the fused pack +
    store launch (``_jqs_qpack_store_kernel``): the same tile, the same per-row operations, the same bytes."""
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = rows < N
    d = tl.arange(0, D)
    x = tl.load(x_ptr + rows.to(tl.int64)[:, None] * stride_x_n + h * stride_x_h + d[None, :],
                mask=rm[:, None], other=0.0).to(tl.float32)
    r64 = rows.to(tl.int64) * H + h
    if X2:
        c1, s1, g1, c2, s2, g2 = _pack_rows_x2(x, BLOCK_R, D, RCP_2688, RCP_6)
        oc = r64[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :]
        osf = r64[:, None] * (D // 16) + tl.arange(0, D // 16)[None, :]
        tl.store(codes_ptr + oc, c1, mask=rm[:, None])
        tl.store(sc_ptr + osf, s1, mask=rm[:, None])
        tl.store(gs_ptr + r64, g1, mask=rm)
        tl.store(codes2_ptr + oc, c2, mask=rm[:, None])
        tl.store(sc2_ptr + osf, s2, mask=rm[:, None])
        tl.store(gs2_ptr + r64, g2, mask=rm)
    else:
        codes, sb, sg = _pack_rows(x, BLOCK_R, D, RCP_2688, RCP_6)
        tl.store(codes_ptr + r64[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], codes, mask=rm[:, None])
        tl.store(sc_ptr + r64[:, None] * (D // 16) + tl.arange(0, D // 16)[None, :], sb, mask=rm[:, None])
        tl.store(gs_ptr + r64, sg, mask=rm)


@triton.jit
def _jqs_pack_rows_kernel(
    x_ptr,  # [N, H, D] (row / head strides free, unit stride over D)
    codes_ptr,  # [N, H, D/2] u8
    sc_ptr,  # [N, H, D/16] u8 (E4M3 bits)
    gs_ptr,  # [N, H] f32
    N,
    stride_x_n,
    stride_x_h,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RCP_2688: tl.constexpr,
    RCP_6: tl.constexpr,
):
    _pack_q_rows_body(tl.program_id(0), tl.program_id(1), x_ptr, codes_ptr, sc_ptr, gs_ptr, N, stride_x_n, stride_x_h,
                      H, D, BLOCK_R, RCP_2688, RCP_6)


@triton.jit
def _jqs_pack_rows_x2_kernel(
    x_ptr,  # [N, H, D] (row / head strides free, unit stride over D)
    codes_ptr, sc_ptr, gs_ptr,  # term 1: [N, H, D/2] u8, [N, H, D/16] u8, [N, H] f32 (== _jqs_pack_rows_kernel's)
    codes2_ptr, sc2_ptr, gs2_ptr,  # term 2 (the residual's pack), same layouts
    N,
    stride_x_n,
    stride_x_h,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RCP_2688: tl.constexpr,
    RCP_6: tl.constexpr,
):
    _pack_q_rows_body(tl.program_id(0), tl.program_id(1), x_ptr, codes_ptr, sc_ptr, gs_ptr, N, stride_x_n, stride_x_h,
                      H, D, BLOCK_R, RCP_2688, RCP_6, codes2_ptr, sc2_ptr, gs2_ptr, True)


@triton.jit
def _store_kv_body(
    pid, h, role, KVH,  # row tile, KV head, 0 = K / 1 = V, the number of KV heads
    k_ptr, v_ptr, pool_u8, pool_f32, bt_ptr, req_ptr, pos_ptr, N, stride_k_n, stride_k_h, stride_v_n, stride_v_h,
    stride_bt, slot_bytes,
    D: tl.constexpr, HEAD_BYTES: tl.constexpr, PAGE_BYTES: tl.constexpr, BLOCK_R: tl.constexpr,
    RCP_2688: tl.constexpr, RCP_6: tl.constexpr, SFK_CHUNKED: tl.constexpr,
    gs_ptr, MSE: tl.constexpr, FIXED_GS: tl.constexpr,
    xmu_ptr, xs_ptr, xsg_ptr, XF: tl.constexpr, HAS_MU: tl.constexpr, HAS_S: tl.constexpr,
    ROT_K: tl.constexpr, ROT_V: tl.constexpr, LOG2D: tl.constexpr, INV_SQRT_D: tl.constexpr,
    side_ptr, sslot_ptr, slen_ptr, SIDE: tl.constexpr, BF_SINK: tl.constexpr = True, BF_W: tl.constexpr = 1,
):
    """One program of the K / V store (``_jqs_pack_store_kernel``): rows ``[pid * BLOCK_R, +BLOCK_R)``, KV head ``h``,
    ``role`` 0 = K / 1 = V; also the store half of the fused pack + store launches (``_jqs_qpack_store_kernel``,
    ``cute_decode._jqs_cute_qpack_store_kernel``)."""
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = rows < N
    d = tl.arange(0, D)
    r64 = rows.to(tl.int64)
    if role == 0:
        x = tl.load(k_ptr + r64[:, None] * stride_k_n + h * stride_k_h + d[None, :], mask=rm[:, None], other=0.0)
    else:
        x = tl.load(v_ptr + r64[:, None] * stride_v_n + h * stride_v_h + d[None, :], mask=rm[:, None], other=0.0)
    if XF:
        # transform_file: the K / V half of the transform on the rows before the pack (transform._xf_kv_rows)
        x = _xf_kv_rows(x.to(tl.float32), role, xmu_ptr, xs_ptr, xsg_ptr, h, BLOCK_R, D, LOG2D, INV_SQRT_D, HAS_MU,
                        HAS_S, ROT_K, ROT_V)
    if FIXED_GS:
        g = tl.load(gs_ptr + role * KVH + h)
        codes, sb, sg = _pack_rows(x.to(tl.float32), BLOCK_R, D, RCP_2688, RCP_6, MSE, True,
                                   g + tl.zeros((BLOCK_R,), tl.float32))
    elif MSE:
        codes, sb, sg = _pack_rows(x.to(tl.float32), BLOCK_R, D, RCP_2688, RCP_6, True)
    else:
        codes, sb, sg = _pack_rows(x.to(tl.float32), BLOCK_R, D, RCP_2688, RCP_6)
    req = tl.load(req_ptr + rows, mask=rm, other=0)
    pos = tl.load(pos_ptr + rows, mask=rm, other=0).to(tl.int64)
    blk = pos // 128
    row = pos % 128
    slot = tl.load(bt_ptr + req.to(tl.int64) * stride_bt + blk, mask=rm, other=0).to(tl.int64)
    base = slot * slot_bytes + role * PAGE_BYTES + h * HEAD_BYTES
    tl.store(pool_u8 + (base + row * (D // 2))[:, None] + tl.arange(0, D // 2)[None, :], codes, mask=rm[:, None])
    if SFK_CHUNKED:
        sf = tl.where(role == 0, _sf_off(row, D, True), _sf_off(row, D, False))
    else:
        sf = _sf_off(row, D, False)
    tl.store(pool_u8 + (base + 128 * (D // 2))[:, None] + sf, sb, mask=rm[:, None])
    tl.store(pool_f32 + (base + 128 * (D // 2 + D // 16)) // 4 + row, sg, mask=rm)
    if SIDE:
        # bf16_blocks: the rows of the request's kept blocks (sink_current: block 0 and the current block) also into the
        # bf16 side buffer (bf16_blocks._bf16_store_kernel's rule and values, in the same launch)
        L = tl.load(slen_ptr + rows, mask=rm, other=1).to(tl.int64)
        sslot = tl.load(sslot_ptr + req, mask=rm, other=0).to(tl.int64)
        cur = (L - 1) // 128
        if BF_SINK and BF_W == 1:
            which = (blk != 0).to(tl.int64)
            keep = rm & ((blk == 0) | (blk == cur))
        else:
            which = _bf_entry(blk, BF_W).to(tl.int64)
            keep = rm & _bf_kept(blk, cur, BF_SINK, BF_W)
        sbase = ((((sslot * (1 + BF_W) + which) * 2 + role) * KVH + h) * 128 + row) * D
        tl.store(side_ptr + sbase[:, None] + d[None, :], x.to(tl.float32).to(tl.bfloat16), mask=keep[:, None])


@triton.jit
def _jqs_pack_store_kernel(
    k_ptr,  # [N, KV, D]
    v_ptr,
    pool_u8,
    pool_f32,
    bt_ptr,  # [num_reqs, max_blocks] int32 slot ids
    req_ptr,  # [N] int32
    pos_ptr,  # [N] int64 logical position
    N,
    stride_k_n,
    stride_k_h,
    stride_v_n,
    stride_v_h,
    stride_bt,
    slot_bytes,
    D: tl.constexpr,
    HEAD_BYTES: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RCP_2688: tl.constexpr,
    RCP_6: tl.constexpr,
    SFK_CHUNKED: tl.constexpr = False,
    gs_ptr=None,  # [2, KV] f32: the fixed global scales of K (row 0) and V (row 1) when FIXED_GS
    MSE: tl.constexpr = False,
    FIXED_GS: tl.constexpr = False,
    xmu_ptr=None, xs_ptr=None, xsg_ptr=None,  # the transform's K mean / K scale [KV, D] f32, Hadamard signs [D] (XF)
    XF: tl.constexpr = False, HAS_MU: tl.constexpr = False, HAS_S: tl.constexpr = False,
    ROT_K: tl.constexpr = False, ROT_V: tl.constexpr = False, LOG2D: tl.constexpr = 0,
    INV_SQRT_D: tl.constexpr = 1.0,
    side_ptr=None, sslot_ptr=None, slen_ptr=None,  # bf16 side buffer [slots, NBUF, 2, KV, 128, D], slot table, lengths
    SIDE: tl.constexpr = False, BF_SINK: tl.constexpr = True, BF_W: tl.constexpr = 1,
):
    _store_kv_body(tl.program_id(0), tl.program_id(1), tl.program_id(2), tl.num_programs(1),
                   k_ptr, v_ptr, pool_u8, pool_f32, bt_ptr, req_ptr, pos_ptr, N, stride_k_n, stride_k_h, stride_v_n,
                   stride_v_h, stride_bt, slot_bytes, D, HEAD_BYTES, PAGE_BYTES, BLOCK_R, RCP_2688, RCP_6, SFK_CHUNKED,
                   gs_ptr, MSE, FIXED_GS, xmu_ptr, xs_ptr, xsg_ptr, XF, HAS_MU, HAS_S, ROT_K, ROT_V, LOG2D,
                   INV_SQRT_D, side_ptr, sslot_ptr, slen_ptr, SIDE, BF_SINK, BF_W)


@triton.jit
def _jqs_qpack_store_kernel(
    q_ptr, qc_ptr, qs_ptr, qg_ptr, qc2_ptr, qs2_ptr, qg2_ptr,  # the decode query [T, H, D] and its pack (X2: term 2)
    T, stride_q_n, stride_q_h,
    k_ptr, v_ptr, pool_u8, pool_f32, bt_ptr, req_ptr, pos_ptr, N, stride_k_n, stride_k_h, stride_v_n, stride_v_h,
    stride_bt, slot_bytes,  # the K / V store's arguments (_jqs_pack_store_kernel's)
    H: tl.constexpr, KVH: tl.constexpr, QBLOCK_R: tl.constexpr, X2: tl.constexpr,
    D: tl.constexpr, HEAD_BYTES: tl.constexpr, PAGE_BYTES: tl.constexpr, BLOCK_R: tl.constexpr,
    RCP_2688: tl.constexpr, RCP_6: tl.constexpr, SFK_CHUNKED: tl.constexpr = False,
    gs_ptr=None, MSE: tl.constexpr = False, FIXED_GS: tl.constexpr = False,
    xmu_ptr=None, xs_ptr=None, xsg_ptr=None,
    XF: tl.constexpr = False, HAS_MU: tl.constexpr = False, HAS_S: tl.constexpr = False,
    ROT_K: tl.constexpr = False, ROT_V: tl.constexpr = False, LOG2D: tl.constexpr = 0,
    INV_SQRT_D: tl.constexpr = 1.0,
    side_ptr=None, sslot_ptr=None, slen_ptr=None, SIDE: tl.constexpr = False, BF_SINK: tl.constexpr = True,
    BF_W: tl.constexpr = 1,
):
    """ONE launch for a decode step's query pack and its new tokens' K / V store (Triton-family decode): programs
    ``[0, cdiv(T, QBLOCK_R) * H)`` are ``_jqs_pack_rows_kernel`` (``X2``: ``_jqs_pack_rows_x2_kernel``) programs
    ``(tile, head)``, the rest ``_jqs_pack_store_kernel`` programs ``(tile, KV head, K | V)`` -- the same device code on
    the same tiles, so the Q scratch and the pool / side-buffer bytes are those of the two launches."""
    pid = tl.program_id(0)
    nqp = tl.cdiv(T, QBLOCK_R) * H
    if pid < nqp:
        _pack_q_rows_body(pid // H, pid % H, q_ptr, qc_ptr, qs_ptr, qg_ptr, T, stride_q_n, stride_q_h, H, D,
                          QBLOCK_R, RCP_2688, RCP_6, qc2_ptr, qs2_ptr, qg2_ptr, X2)
    else:
        p = pid - nqp
        _store_kv_body(p // (2 * KVH), (p // 2) % KVH, p % 2, KVH,
                       k_ptr, v_ptr, pool_u8, pool_f32, bt_ptr, req_ptr, pos_ptr, N, stride_k_n, stride_k_h,
                       stride_v_n, stride_v_h, stride_bt, slot_bytes, D, HEAD_BYTES, PAGE_BYTES, BLOCK_R, RCP_2688,
                       RCP_6, SFK_CHUNKED, gs_ptr, MSE, FIXED_GS, xmu_ptr, xs_ptr, xsg_ptr, XF, HAS_MU, HAS_S, ROT_K,
                       ROT_V, LOG2D, INV_SQRT_D, side_ptr, sslot_ptr, slen_ptr, SIDE, BF_SINK, BF_W)


# --------------------------------------------------------------------------------------------
# tile loaders
# --------------------------------------------------------------------------------------------
@triton.jit
def _load_q_tile(qc_ptr, qs_ptr, qg_ptr, row, heads, hm, H: tl.constexpr, D: tl.constexpr, BLOCK_H: tl.constexpr):
    """Dequantised f16 Q tile ``[BLOCK_H, D]`` (codes x E4M3 scale, exact) and its fp32 global scales."""
    r = row.to(tl.int64) * H + heads
    qc = tl.load(qc_ptr + r[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :], mask=hm[:, None], other=0)
    qs = _e4m3_f32(tl.load(qs_ptr + r[:, None] * (D // 16) + tl.arange(0, D // 16)[None, :],
                           mask=hm[:, None], other=0))
    qd = _scale16(_e2m1_f16(qc), qs.to(tl.float16), BLOCK_H, D)
    qg = tl.load(qg_ptr + r, mask=hm, other=0.0)
    return qd, qg


@triton.jit
def _load_k_tile(pool_u8, pool_f32, base, D: tl.constexpr, SFK_CHUNKED: tl.constexpr = False,
                 STRIDE: tl.constexpr = 1):
    """Dequantised f16 K page ``[128 / STRIDE, D]`` (exact; rows ``0, STRIDE, 2 STRIDE, ...``: the sub-sampled
    scan reads every STRIDE-th key of the block) and its fp32 global scales ``[128 / STRIDE]``."""
    R: tl.constexpr = 128 // STRIDE
    r = tl.arange(0, R) * STRIDE
    kc = tl.load(pool_u8 + base + r[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :])
    ks = _e4m3_f32(tl.load(pool_u8 + base + 128 * (D // 2) + _sf_off(r, D, SFK_CHUNKED)))
    kd = _scale16(_e2m1_f16(kc), ks.to(tl.float16), R, D)
    kg = tl.load(pool_f32 + (base + 128 * (D // 2 + D // 16)) // 4 + r)
    return kd, kg


@triton.jit
def _load_v_raw(pool_u8, pool_f32, base, D: tl.constexpr):
    """V page: f16 E2M1 values ``[128, D]``, fp32 block scales ``[128, D/16]``, fp32 gscales ``[128]``."""
    r = tl.arange(0, 128)
    vc = tl.load(pool_u8 + base + r[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :])
    vs = _e4m3_f32(tl.load(pool_u8 + base + 128 * (D // 2) + r[:, None] * (D // 16)
                           + tl.arange(0, D // 16)[None, :]))
    vg = tl.load(pool_f32 + (base + 128 * (D // 2 + D // 16)) // 4 + r)
    return _e2m1_f16(vc), vs, vg


# --------------------------------------------------------------------------------------------
# decode: scan -> (select) -> gather -> merge
# --------------------------------------------------------------------------------------------
@triton.jit
def _jqs_scan_kernel(
    qc_ptr, qs_ptr, qg_ptr,  # packed Q [T, H, *]
    pool_u8, pool_f32,
    bt_ptr, req_ptr, len_ptr,
    idx_ptr, cnt_ptr,  # [T, KV, MAXB] / [T, KV] int32: the block list of a LISTED scan (unused otherwise)
    bm_ptr, bl_ptr,  # [T, KV, MAXB, NQ] f32
    qk_scale,
    stride_bt,
    slot_bytes,
    MAXB,
    H: tl.constexpr, KV: tl.constexpr, GROUP: tl.constexpr, NQ: tl.constexpr, BLOCK_H: tl.constexpr,
    D: tl.constexpr, HEAD_BYTES: tl.constexpr, NSPLIT: tl.constexpr, SUB: tl.constexpr = 128,
    SFK_CHUNKED: tl.constexpr = False, LISTED: tl.constexpr = False, STRIDE: tl.constexpr = 1,
):
    """Per (row, KV head): ``(m, l)`` of every ``SUB``-key sub-block of every live block, for each
    query head of the group; ``bm/bl`` are ``[T, KV, MAXB * 128 / SUB, NQ]``. ``SUB = 128`` is the
    serving scan; ``SUB = 16`` gives the 16-key page statistics the budget table is calibrated on.
    ``LISTED``: only the blocks of the ``idx / cnt`` list (the two-level ranking's shortlist; the others keep
    whatever ``bm / bl`` hold -- the caller pre-fills ``-3e38 / 0``). ``STRIDE``: the statistics of every
    ``STRIDE``-th key of each block only (the cheap first-level ranking: ``1 / STRIDE`` of the K traffic)."""
    tl.static_assert(SUB == 128 or STRIDE == 1, "sub-block statistics need every key")
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    req = tl.load(req_ptr + t).to(tl.int64)
    nb = (S + 127) // 128
    if LISTED:
        n = tl.load(cnt_ptr + t * KV + c)
    else:
        n = nb
    per = (n + NSPLIT - 1) // NSPLIT
    b0 = sp * per
    b1 = tl.minimum(b0 + per, n)
    off_h = tl.arange(0, BLOCK_H)
    hm = off_h < GROUP
    # QK on the dequantised tiles (E2M1 x E4M3 is exact in f16). tl.dot_scaled (the block-scaled FP4 MMA)
    # compiles on Triton 3.8 / sm_103 only when its result is accumulated across the loop; a fresh score
    # tile per block fails in TritonGPUOptimizeAccumulatorInit ('ttng.tmem_alloc' op uninitialized alloc),
    # the limitation the reference records for Triton 3.6
    qd, qg = _load_q_tile(qc_ptr, qs_ptr, qg_ptr, t, c * GROUP + off_h, hm, H, D, BLOCK_H)
    gq = qg * qk_scale
    r = tl.arange(0, 128 // STRIDE) * STRIDE
    NS: tl.constexpr = 128 // SUB
    stat = bm_ptr + ((t.to(tl.int64) * KV + c) * MAXB * NS) * NQ
    statl = bl_ptr + ((t.to(tl.int64) * KV + c) * MAXB * NS) * NQ
    for j in range(b0, b1):
        if LISTED:
            b = tl.load(idx_ptr + (t.to(tl.int64) * KV + c) * MAXB + j)
        else:
            b = j
        slot = tl.load(bt_ptr + req * stride_bt + b).to(tl.int64)
        kd, kg = _load_k_tile(pool_u8, pool_f32, slot * slot_bytes + c * HEAD_BYTES, D, SFK_CHUNKED, STRIDE)
        s = tl.dot(qd, tl.trans(kd))
        s = s * (kg[None, :] * gq[:, None])
        live = (b * 128 + r) < S
        s = tl.where(live[None, :], s, float("-inf"))
        if SUB == 128:
            m = tl.maximum(tl.max(s, axis=1), -3.0e38)
            l = tl.sum(tl.exp2(s - m[:, None]), axis=1)
            tl.store(stat + b * NQ + off_h, m, mask=hm)
            tl.store(statl + b * NQ + off_h, l, mask=hm)
        else:
            s3 = tl.reshape(s, (BLOCK_H, NS, SUB))
            m = tl.maximum(tl.max(s3, axis=2), -3.0e38)
            l = tl.sum(tl.exp2(s3 - m[:, :, None]), axis=2)
            j = tl.arange(0, NS)
            off = (b * NS + j)[None, :] * NQ + off_h[:, None]
            tl.store(stat + off, m, mask=hm[:, None])
            tl.store(statl + off, l, mask=hm[:, None])


@triton.jit
def _jqs_gather_kernel(
    qc_ptr, qs_ptr, qg_ptr,
    pool_u8, pool_f32,
    bt_ptr, req_ptr, len_ptr,
    idx_ptr, cnt_ptr,  # [T, KV, MAXB] / [T, KV] int32 (unused when DENSE)
    o_ptr, m_ptr, l_ptr,  # [NSPLIT, T, H, D] / [NSPLIT, T, H] f32
    qk_scale,
    T,
    stride_bt,
    slot_bytes,
    MAXB,
    H: tl.constexpr, KV: tl.constexpr, GROUP: tl.constexpr, BLOCK_H: tl.constexpr,
    D: tl.constexpr, HEAD_BYTES: tl.constexpr, PAGE_BYTES: tl.constexpr, NSPLIT: tl.constexpr,
    DENSE: tl.constexpr, SFK_CHUNKED: tl.constexpr = False,
    qf_ptr=None, stride_qf_t=None, stride_qf_h=None,  # the full-precision query [T, H, D] (QFULL)
    QFULL: tl.constexpr = False,
    EXCL: tl.constexpr = False,
    qc2_ptr=None, qs2_ptr=None, qg2_ptr=None,  # the residual's NVFP4 pack [T, H, *] (QX2)
    QX2: tl.constexpr = False,
    BF_SINK: tl.constexpr = True, BF_W: tl.constexpr = 1, BF_WP2: tl.constexpr = 1,  # bf16_blocks' layout (EXCL)
):
    t = tl.program_id(0)
    c = tl.program_id(1)
    sp = tl.program_id(2)
    S = tl.load(len_ptr + t)
    req = tl.load(req_ptr + t).to(tl.int64)
    nb = (S + 127) // 128
    if DENSE:
        cnt = nb
    else:
        cnt = tl.load(cnt_ptr + t * KV + c)
    if EXCL:
        # bf16_blocks="sink_current": block 0 and the current block are attended from their bf16 copies
        # (bf16_blocks._bf16_partial_kernel, merged as more splits); this kernel walks the other blocks -- the dense
        # blocks 1 .. nb - 2, or the ascending list less its first entry if that is block 0 and less its last if that
        # is the current block (always selected). Other layouts (BF_SINK / BF_W): the NVFP4 blocks are [s0, lo) --
        # s0 = 1 when block 0 is bf16, lo = the window's first block -- the dense range, or the ascending list less a
        # leading block 0 (if bf16) and less its trailing entries >= lo (the selected window blocks)
        lst0 = idx_ptr + (t.to(tl.int64) * KV + c) * MAXB
        if BF_SINK and BF_W == 1:
            if DENSE:
                s0 = 1
                cnt = tl.maximum(nb - 2, 0)
            else:
                s0 = (tl.load(lst0) == 0).to(tl.int32)
                last = tl.load(lst0 + tl.maximum(cnt - 1, 0))
                cnt = tl.maximum(cnt - s0 - (last == (S - 1) // 128).to(tl.int32), 0)
        else:
            s0, cnt = _bf_nvfp4_range(lst0, cnt, S, DENSE, BF_SINK, BF_W, BF_WP2)
    per = (cnt + NSPLIT - 1) // NSPLIT
    j0 = sp * per
    j1 = tl.minimum(j0 + per, cnt)
    off_h = tl.arange(0, BLOCK_H)
    hm = off_h < GROUP
    heads = c * GROUP + off_h
    if QFULL:
        # q_precision="full": the query in f16 (_q_f16) against the exact f16 e2m1 x e4m3 K tile; the K global
        # scale stays on the score, the query has none
        qd = _q_f16(tl.load(qf_ptr + t.to(tl.int64) * stride_qf_t + heads[:, None] * stride_qf_h
                            + tl.arange(0, D)[None, :], mask=hm[:, None], other=0.0))
        gq = tl.full((BLOCK_H,), 1.0, tl.float32) * qk_scale
    else:
        qd, qg = _load_q_tile(qc_ptr, qs_ptr, qg_ptr, t, heads, hm, H, D, BLOCK_H)
        gq = qg * qk_scale
        if QX2:
            # q_precision="nvfp4x2": the residual's NVFP4 term with its own global scales, combined with term 1 ONCE per
            # program -- f16(q4 * gq1 + r4 * gq2) (fp32, then RNE / saturating, _q_f16) -- and the block loop runs the
            # one f16 MMA of the full-precision query (the Triton QK multiplies dequantised tiles anyway; a second
            # dot per block cost +56% at 128K x 16, D 256). The f16 rounding of the combined query (2^-11)
            # is ~16x below the two-term approximation's own error; the CuTe kernel keeps the two FP4 terms exact.
            qd2, qg2 = _load_q_tile(qc2_ptr, qs2_ptr, qg2_ptr, t, heads, hm, H, D, BLOCK_H)
            qd = _q_f16(qd.to(tl.float32) * qg[:, None] + qd2.to(tl.float32) * qg2[:, None])
            gq = tl.full((BLOCK_H,), 1.0, tl.float32) * qk_scale
    r = tl.arange(0, 128)
    m_i = tl.full((BLOCK_H,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, D), tl.float32)
    lst = idx_ptr + (t.to(tl.int64) * KV + c) * MAXB
    if EXCL:
        lst = lst + s0
    for j in range(j0, j1):
        if DENSE:
            b = j
            if EXCL:
                b = j + s0
        else:
            b = tl.load(lst + j)
        slot = tl.load(bt_ptr + req * stride_bt + b).to(tl.int64)
        base = slot * slot_bytes + c * HEAD_BYTES
        # QK on the dequantised tiles (E2M1 x E4M3 is exact in f16); see the scan for why not tl.dot_scaled
        kd, kg = _load_k_tile(pool_u8, pool_f32, base, D, SFK_CHUNKED)
        s = tl.dot(qd, tl.trans(kd))
        s = s * (kg[None, :] * gq[:, None])
        live = (b * 128 + r) < S
        s = tl.where(live[None, :], s, float("-inf"))
        mml = tl.maximum(tl.max(s, axis=1), -3.0e38)
        m_new = tl.maximum(m_i, mml)
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v16, vs, vg = _load_v_raw(pool_u8, pool_f32, base + PAGE_BYTES, D)
        sfv = (vs * vg[:, None]).to(tl.float16)
        vd = _scale16(v16, sfv, 128, D)
        # rows past the live length hold whatever the page held before (possibly NaN bit patterns):
        # P is 0 there, but 0 * NaN is NaN in the PV product
        vd = tl.where(live[:, None], vd, 0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vd)
        m_i = m_new
    o_row = (sp * T + t).to(tl.int64) * H + heads
    tl.store(o_ptr + o_row[:, None] * D + tl.arange(0, D)[None, :], acc, mask=hm[:, None])
    tl.store(m_ptr + o_row, m_i, mask=hm)
    tl.store(l_ptr + o_row, l_i, mask=hm)


@triton.jit
def _jqs_merge_kernel(
    o_ptr, m_ptr, l_ptr,  # [NSPLIT, T, H, D] / [NSPLIT, T, H]
    out_ptr,  # [T, H, D] (output dtype)
    T,
    stride_out_t,
    stride_out_h,
    H: tl.constexpr, D: tl.constexpr, NSPLIT: tl.constexpr,
    xo_ptr=None, xm_ptr=None, xl_ptr=None,  # [T, NX, H, D] / [T, NX, H] f32: NX more partials (EXTRA)
    EXTRA: tl.constexpr = False, NX: tl.constexpr = 4,
    rsg_ptr=None, ROT: tl.constexpr = False, LOG2D: tl.constexpr = 0, INV_SQRT_D: tl.constexpr = 1.0,
    NXP2: tl.constexpr = 0,  # NX rounded up to a power of two when it is not one (bf16_blocks="sink_window"), else 0
):
    """``_merge_exp2``: log2-domain merge of split partials; out = o_acc / l_acc (0 -> 1). ``EXTRA``
    (``bf16_blocks="sink_current"``): the bf16 blocks' NX partials ``xo / xm / xl`` are NX more splits. ``ROT``
    (``transform_file`` with rotate_v): the row is rotated back, ``o = H^T o'`` (``transform._rot_back_row``), before
    the store -- the values of a merge to f32 followed by ``JQSLayerTransform.inverse_output``."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.arange(0, NSPLIT)
    row = (s * T + t).to(tl.int64) * H + h
    m = tl.load(m_ptr + row)
    l = tl.load(l_ptr + row)
    if EXTRA:
        if NXP2 == 0:
            xr = (t.to(tl.int64) * NX + tl.arange(0, NX)) * H + h
            mx = tl.load(xm_ptr + xr)
            lx = tl.load(xl_ptr + xr)
        else:
            # a non-power-of-two count of bf16 partials (sink_window): padded lanes carry the neutral (-inf, 0, 0)
            xi = tl.arange(0, NXP2)
            xmask = xi < NX
            xr = (t.to(tl.int64) * NX + xi) * H + h
            mx = tl.load(xm_ptr + xr, mask=xmask, other=float("-inf"))
            lx = tl.load(xl_ptr + xr, mask=xmask, other=0.0)
        M = tl.maximum(tl.max(m, axis=0), tl.max(mx, axis=0))
        alive = M != float("-inf")
        w = tl.where(alive, tl.exp2(tl.where(alive, m - M, 0.0)), 0.0)
        w = tl.where(m != float("-inf"), w, 0.0)
        wx = tl.where(alive & (mx != float("-inf")), tl.exp2(tl.where(alive, mx - M, 0.0)), 0.0)
        o = tl.load(o_ptr + row[:, None] * D + tl.arange(0, D)[None, :])
        if NXP2 == 0:
            ox = tl.load(xo_ptr + xr[:, None] * D + tl.arange(0, D)[None, :])
        else:
            ox = tl.load(xo_ptr + xr[:, None] * D + tl.arange(0, D)[None, :], mask=xmask[:, None], other=0.0)
        num = tl.sum(o * w[:, None], axis=0) + tl.sum(ox * wx[:, None], axis=0)
        den = tl.sum(l * w, axis=0) + tl.sum(lx * wx, axis=0)
    else:
        M = tl.max(m, axis=0)
        alive = M != float("-inf")
        w = tl.where(alive, tl.exp2(tl.where(alive, m - M, 0.0)), 0.0)
        w = tl.where(m != float("-inf"), w, 0.0)
        o = tl.load(o_ptr + row[:, None] * D + tl.arange(0, D)[None, :])
        num = tl.sum(o * w[:, None], axis=0)
        den = tl.sum(l * w, axis=0)
    out = num / tl.where(den == 0.0, 1.0, den)
    if ROT:
        out = _rot_back_row(out, rsg_ptr, D, LOG2D, INV_SQRT_D)
    tl.store(out_ptr + t.to(tl.int64) * stride_out_t + h * stride_out_h + tl.arange(0, D),
             out.to(out_ptr.dtype.element_ty))


# --------------------------------------------------------------------------------------------
# prefill (native NVFP4 flash attention over the pool: cached prefix + this chunk)
# --------------------------------------------------------------------------------------------
@triton.jit
def _jqs_prefill_kernel(
    qc_ptr, qs_ptr, qg_ptr,  # packed Q of the context tokens, flat token index
    pool_u8, pool_f32,
    bt_ptr,
    creq_ptr, ccu_ptr, clen_ptr, ccached_ptr,  # per context request [R] int32
    out_ptr,
    qk_scale,
    stride_bt,
    slot_bytes,
    stride_out_t,
    stride_out_h,
    H: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr, HEAD_BYTES: tl.constexpr,
    PAGE_BYTES: tl.constexpr, BLOCK_M: tl.constexpr, SFK_CHUNKED: tl.constexpr = False,
    qf_ptr=None, stride_qf_t=None, stride_qf_h=None,  # the full-precision query rows (QFULL)
    QFULL: tl.constexpr = False,
    side_ptr=None, sslot_ptr=None,  # bf16 side buffer [slots, NBUF, 2, KV, 128, D], batch row -> slot (BF16)
    BF16: tl.constexpr = False, BF_SINK: tl.constexpr = True, BF_W: tl.constexpr = 1,
):
    pid_m = tl.program_id(0)
    rq = tl.program_id(1)
    h = tl.program_id(2)
    L = tl.load(clen_ptr + rq)
    start = pid_m * BLOCK_M
    cu = tl.load(ccu_ptr + rq)
    cached = tl.load(ccached_ptr + rq)
    req = tl.load(creq_ptr + rq).to(tl.int64)
    rows = start + tl.arange(0, BLOCK_M)
    rm = rows < L
    tok = (cu + rows).to(tl.int64)
    if QFULL:
        # q_precision="full": the query rows in f16 (_q_f16) against the exact f16 e2m1 x e4m3 K tiles (no query
        # scale)
        qd = _q_f16(tl.load(qf_ptr + tok[:, None] * stride_qf_t + h * stride_qf_h + tl.arange(0, D)[None, :],
                            mask=rm[:, None], other=0.0))
        sc = tl.full((BLOCK_M,), 1.0, tl.float32) * qk_scale
    else:
        qd, qg = _load_q_tile(qc_ptr, qs_ptr, qg_ptr, tok, h + tl.zeros((BLOCK_M,), tl.int32), rm, H, D, BLOCK_M)
        sc = qk_scale * qg
    qpos = cached + rows
    kv_total = cached + L
    last = tl.minimum(cached + start + BLOCK_M, kv_total)
    nblk = tl.where(start < L, (last + 127) // 128, 0)
    c = h // GROUP
    r = tl.arange(0, 128)
    row_max = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    row_sum = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    if BF16:
        # bf16_blocks="sink_current": block 0 and the request's current block from their bf16 copies (no K / V global
        # scale: kg = 1)
        sslot = tl.load(sslot_ptr + req).to(tl.int64)
        cur = (kv_total - 1) // 128
    for b in range(0, nblk):
        slot = tl.load(bt_ptr + req * stride_bt + b).to(tl.int64)
        base = slot * slot_bytes + c * HEAD_BYTES
        if BF16:
            if BF_SINK and BF_W == 1:
                on_bf = (b == 0) | (b == cur)
                which = (b != 0).to(tl.int32)
            else:
                on_bf = _bf_kept(b, cur, BF_SINK, BF_W)
                which = _bf_entry(b, BF_W).to(tl.int32)
            if on_bf:
                kd = _side_tile_f16(side_ptr, sslot, which, 0, c, H // GROUP, D, 1 + BF_W)
                kg = tl.full((128,), 1.0, tl.float32)
            else:
                kd, kg = _load_k_tile(pool_u8, pool_f32, base, D, SFK_CHUNKED)
        else:
            kd, kg = _load_k_tile(pool_u8, pool_f32, base, D, SFK_CHUNKED)
        s = tl.dot(qd, tl.trans(kd))
        s = s * (kg[None, :] * sc[:, None])
        key = b * 128 + r
        valid = (key[None, :] <= qpos[:, None]) & (key[None, :] < kv_total)
        s = tl.where(valid, s, float("-inf"))
        row_max_new = tl.maximum(row_max, tl.max(s, axis=1))
        safe = tl.where(row_max_new == float("-inf"), 0.0, row_max_new)
        alpha = tl.exp2(row_max - safe)
        p = tl.exp2(s - safe[:, None])
        row_sum = row_sum * alpha + tl.sum(p, axis=1)
        row_max = row_max_new
        if BF16:
            if on_bf:
                vd = _side_tile_f16(side_ptr, sslot, which, 1, c, H // GROUP, D, 1 + BF_W)
            else:
                v16, vs, vg = _load_v_raw(pool_u8, pool_f32, base + PAGE_BYTES, D)
                eff = vs * vg[:, None]
                vd = _scale16(v16.to(tl.float32), eff, 128, D).to(tl.float16)
        else:
            v16, vs, vg = _load_v_raw(pool_u8, pool_f32, base + PAGE_BYTES, D)
            eff = vs * vg[:, None]
            vd = _scale16(v16.to(tl.float32), eff, 128, D).to(tl.float16)
        vd = tl.where((key < kv_total)[:, None], vd, 0.0)  # unwritten rows may hold NaN patterns
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vd)
    bad = (row_sum == 0.0) | (row_sum != row_sum)
    o = acc * (1.0 / tl.where(bad, 1.0, row_sum))[:, None]
    tl.store(out_ptr + tok[:, None] * stride_out_t + h * stride_out_h + tl.arange(0, D)[None, :],
             o.to(out_ptr.dtype.element_ty), mask=rm[:, None])


# --------------------------------------------------------------------------------------------
# host side
# --------------------------------------------------------------------------------------------
_PACK_ROWS = 16
_PACK_ROWS_MSE = 4  # rows per program of the K/V store under scale_search="mse" (jqs_store_kv)


def pack_rows_for(n: int, cap: int = _PACK_ROWS) -> int:
    """Rows per program of the NVFP4 pack / store / transform kernels for ``n`` rows. A program's latency grows with
    its tile (the 16-row tile measured 12 us at decode sizes on GB300, 1 row 1.7-1.9 us), so a decode step
    (a few rows) takes 1-4 rows per program and only long prefill chunks the shipped 16; every row is packed by the
    same per-row operations whatever the tile, so the bytes do not depend on this choice."""
    r = 1 if n <= 16 else (2 if n <= 64 else (4 if n <= 256 else 16))
    return min(r, cap)
_DECODE_WARPS = 4
_GATHER_STAGES = 2
_SCAN_STAGES = 2
# sequence splits: pow2 <= per_sm * SMs / (rows * KV heads), capped
_SCAN_PER_SM = 16
_GATHER_PER_SM = 16
_SPLIT_CAP = 64
_PREFILL_BLOCK_M = {128: 128, 256: 64}
_PREFILL_WARPS = {128: 8, 256: 8}
#: The exact (single-level) Triton SCAN's (NSPLIT, num_stages) on GB300 (152 SMs) per (head dim, decode rows x KV
#: heads), MEASURED (2026-10-01): L2-cold kernel time of NSPLIT 8..512 x num_stages 2..4 at num_warps
#: 4 for batch 1..64 x context 1K..250K (Nemotron 3 at head dim 128; Qwen3.8 and Qwen3.6 at 256); per key the
#: configuration with the least total time over the measured lengths: 0.47-1.00x of the served rule's total,
#: 1.00-1.05x of the per-length optimum. The statistics are bit-identical for every NSPLIT / num_stages at num_warps 4
#: (each block's (m, l) is computed by one program from the same MMA tile; checked on every measured row; num_warps 8
#: changes the MMA layout and the bits), so only the speed depends on this table.
_TRITON_SCAN_GB300 = {
    128: {2: (256, 4), 4: (128, 4), 8: (64, 4), 16: (256, 2), 24: (128, 2), 32: (128, 2), 48: (128, 2), 64: (64, 2),
          80: (64, 2), 96: (64, 2), 112: (16, 4), 128: (32, 3)},
    256: {2: (256, 2), 4: (128, 3), 8: (256, 4), 16: (128, 4), 24: (128, 2), 32: (128, 4), 48: (64, 4), 64: (64, 3),
          80: (32, 2), 96: (32, 3), 112: (16, 2), 128: (32, 3), 160: (32, 4), 192: (32, 4), 224: (8, 4),
          256: (16, 4)},
}
_SCAN_TABLE_SMS = 152
#: ``JQS_SCAN_TABLE=1`` (experiments only): the measured table above instead of the served split rule for the scans
#: (``_splits(.., _SCAN_PER_SM, _SPLIT_CAP)``, 2 stages). OFF by default: the table was
#: fitted on uniform-length batches, and a speed review measured it slower than the served rule at short
#: contexts on the served D128 family (Nemotron 24 x 1K 1.93x, 8 x 1K-4K 1.5x scan time; 33 of 67 cells slower).
#: Either rule gives bit-identical statistics.
_SCAN_TABLE = os.environ.get("JQS_SCAN_TABLE", "0") == "1"


def triton_scan_config(rows_kv: int, head_dim: int) -> tuple:
    """``(NSPLIT, num_stages)`` of the exact Triton scan for ``rows_kv`` = decode rows x KV heads: the measured table
    (``_TRITON_SCAN_GB300``) on the measured part, the nearest measured key (log scale) for a rows x KV value it
    lacks; otherwise the served rule."""
    served = (_splits(rows_kv, _SCAN_PER_SM, _SPLIT_CAP), _SCAN_STAGES)
    tab = _TRITON_SCAN_GB300.get(int(head_dim))
    if not _SCAN_TABLE or tab is None or _num_sms() != _SCAN_TABLE_SMS:
        return served
    if rows_kv in tab:
        return tab[rows_kv]
    key = min(tab, key=lambda k: (abs(math.log2(k) - math.log2(max(1, rows_kv))), k))
    return tab[key]


class JQSPool:
    """One layer's NVFP4 pages: byte and fp32 views of the slot array plus the page geometry. ``kernels`` names
    the decode kernels that serve it (``"triton"`` or ``"cute"``); a CuTe-served pool keeps its K block scales in
    BlockScaledBasicChunk order (``sfk_chunked``)."""

    def __init__(self, u8: torch.Tensor, f32: torch.Tensor, slot_bytes: int, num_kv_heads: int, head_dim: int,
                 kernels: str = "triton"):
        if kernels not in ("triton", "cute"):
            raise ValueError(f"JQSPool kernels must be 'triton' or 'cute', got {kernels!r}")
        self.u8 = u8
        self.f32 = f32
        self.slot_bytes = int(slot_bytes)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.head_bytes = JQS_BLOCK * jqs_row_bytes(head_dim)
        self.page_bytes = self.num_kv_heads * self.head_bytes
        self.kernels = kernels
        self.sfk_chunked = kernels == "cute"
        # per-block key summaries (``summary.py``; f16 ``[num_slots, KV, SUMMARY_ROWS, D]``), or None
        self.summ: Optional[torch.Tensor] = None
        # bf16_blocks: the bf16 side buffer ``[slots, 1 + bf16_window, 2, KV, 128, D]`` (``bf16_blocks.py``), or None;
        # its layout (``params.bf16_layout``): block 0 always bf16 (``bf16_sink``), the ``bf16_window`` most recent blocks
        # (the current one included) in bf16 -- the defaults are sink_current's (the cache manager sets them)
        self.bf16: Optional[torch.Tensor] = None
        self.bf16_sink: bool = True
        self.bf16_window: int = 1


def jqs_pack_rows(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, gscale: torch.Tensor) -> None:
    """NVFP4-pack ``x [N, H, D]`` (unit stride over D) into ``codes [N, H, D/2]`` u8, ``scales
    [N, H, D/16]`` u8 (E4M3 bits) and ``gscale [N, H]`` f32, bit-identical to ``nvfp4_pack``."""
    n, h, d = x.shape
    if n == 0:
        return
    if x.stride(2) != 1:
        raise ValueError("jqs_pack_rows needs a unit stride over head_dim")
    rows = pack_rows_for(n)
    grid = (triton.cdiv(n, rows), h)
    _jqs_pack_rows_kernel[grid](
        x, codes, scales, gscale, n, x.stride(0), x.stride(1),
        H=h, D=d, BLOCK_R=rows, RCP_2688=_RCP_2688, RCP_6=_RCP_6, num_warps=4)


def jqs_pack_rows_x2(x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, gscale: torch.Tensor,
                     codes2: torch.Tensor, scales2: torch.Tensor, gscale2: torch.Tensor) -> None:
    """``q_precision="nvfp4x2"``: the two-term NVFP4 pack of ``x [N, H, D]`` (``quant.nvfp4x2_pack_reference``) in one
    launch -- term 1 into ``codes / scales / gscale`` (the bytes ``jqs_pack_rows`` writes), the residual's pack into
    ``codes2 / scales2 / gscale2`` (same layouts)."""
    n, h, d = x.shape
    if n == 0:
        return
    if x.stride(2) != 1:
        raise ValueError("jqs_pack_rows_x2 needs a unit stride over head_dim")
    rows = pack_rows_for(n)
    grid = (triton.cdiv(n, rows), h)
    _jqs_pack_rows_x2_kernel[grid](
        x, codes, scales, gscale, codes2, scales2, gscale2, n, x.stride(0), x.stride(1),
        H=h, D=d, BLOCK_R=rows, RCP_2688=_RCP_2688, RCP_6=_RCP_6, num_warps=4)


def jqs_store_kv(k: torch.Tensor, v: torch.Tensor, pool: JQSPool, block_table: torch.Tensor,
                 req_idx: torch.Tensor, positions: torch.Tensor, *, scale_search: str = "none",
                 gscale: Optional[torch.Tensor] = None, xform=None, side: Optional[tuple] = None) -> None:
    """Pack ``k``/``v`` ``[N, KV, D]`` and write row ``n`` at logical position ``positions[n]`` of
    request ``req_idx[n]`` (page ``block_table[req, pos // 128]``, row ``pos % 128``).

    Accuracy options (same storage format): ``scale_search="mse"`` picks each block's scale by least squared error
    (``quant.MSE_CLIP_RATIOS``); ``gscale`` (f32 ``[2, KV]``: K row 0, V row 1) is a fixed global scale per KV head
    for every row (``global_scale="tensor"``) instead of the row's own; ``xform`` (a ``transform.JQSLayerTransform``):
    the rows are the UNTRANSFORMED k / v and the store applies the transform's K / V half itself (``k' = H((k - mu) /
    s)``, ``v' = H v`` with rotate_v) before the pack -- the bytes of ``xform.forward_qkv`` followed by this store;
    ``side = (slot_table, kv_lens)`` (``bf16_blocks="sink_current"``): the same launch also writes the rows of block 0
    and of each request's current block into the bf16 side buffer ``pool.bf16`` (``bf16_blocks.jqs_bf16_store``'s
    values and rule)."""
    plan = _store_kv_plan(k, v, pool, block_table, req_idx, positions, scale_search=scale_search, gscale=gscale,
                          xform=xform, side=side)
    if plan is None:
        return
    args, kw, n, kv, rows = plan
    _jqs_pack_store_kernel[(triton.cdiv(n, rows), kv, 2)](*args, num_warps=4, **kw)


def _store_kv_plan(k: torch.Tensor, v: torch.Tensor, pool: JQSPool, block_table: torch.Tensor, req_idx: torch.Tensor,
                   positions: torch.Tensor, *, scale_search: str = "none", gscale: Optional[torch.Tensor] = None,
                   xform=None, side: Optional[tuple] = None):
    """``jqs_store_kv``'s host side: ``(args, kwargs, n, kv, rows)`` of ``_jqs_pack_store_kernel`` (rows per program
    ``rows``, grid ``(cdiv(n, rows), kv, 2)``), or None for no rows. The fused pack + store launches take the same
    arguments for their store programs."""
    n, kv, d = k.shape
    if n == 0:
        return None
    if xform is not None and (xform.transforms_k or xform.rotate_v):
        if k.dtype != v.dtype:  # both branches of the kernel load in one dtype (the transform works in f32 anyway)
            k, v = k.float(), v.float()
        xopts = xform.store_kernel_args()
    else:
        xopts = {}
    if scale_search not in ("none", "mse"):
        raise ValueError(f"scale_search must be 'none' or 'mse', got {scale_search!r}")
    if k.dtype != v.dtype:
        # a transform without rotate_v hands over k' in f32 and v as the model gave it: the kernel's K / V branches
        # need one dtype (the packer works in f32 either way, so the bytes are those of k' and v in f32)
        k, v = k.float(), v.float()
    opts = {}
    rows = pack_rows_for(n)
    if scale_search == "mse":
        # the search holds five candidates' [rows, D] tiles: 4 rows per program keeps it at ~73 registers instead of
        # 248 at 16 (measured on GB300, 2026-10-01: a decode store 45 -> 10 us at head_dim 256, prefill within 7%)
        opts["MSE"] = True
        rows = pack_rows_for(n, _PACK_ROWS_MSE)
    if gscale is not None:
        if tuple(gscale.shape) != (2, kv) or gscale.dtype != torch.float32 or not gscale.is_contiguous():
            raise ValueError(f"gscale must be a contiguous float32 [2, {kv}] tensor, got {tuple(gscale.shape)} "
                             f"{gscale.dtype}")
        opts.update(gs_ptr=gscale, FIXED_GS=True)
    if side is not None:
        from .bf16_blocks import _check_side

        slot_table, kv_lens = side
        sbuf = _check_side(pool, slot_table)
        if k.stride(2) != 1 or v.stride(2) != 1:
            raise ValueError("the bf16 side store needs a unit stride over head_dim")
        opts.update(side_ptr=sbuf, sslot_ptr=slot_table, slen_ptr=kv_lens, SIDE=True, **bf16_kernel_layout(pool))
    args = (k, v, pool.u8, pool.f32, block_table, req_idx, positions, n,
            k.stride(0), k.stride(1), v.stride(0), v.stride(1), block_table.stride(0), pool.slot_bytes)
    kw = dict(D=d, HEAD_BYTES=pool.head_bytes, PAGE_BYTES=pool.page_bytes, BLOCK_R=rows, RCP_2688=_RCP_2688,
              RCP_6=_RCP_6, SFK_CHUNKED=pool.sfk_chunked, **opts, **xopts)
    return args, kw, n, kv, rows


def jqs_qpack_store(q: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, gscale: torch.Tensor, pool: JQSPool,
                    store: dict, *, x2: Optional[tuple] = None) -> None:
    """ONE launch for a decode step (Triton-family decode): the query pack of ``q [T, H, D]`` (``jqs_pack_rows``'s
    bytes into ``codes / scales / gscale``; ``x2 = (codes2, scales2, gscale2)``: ``jqs_pack_rows_x2``'s two terms) and
    the K / V store ``jqs_store_kv(**store)`` into ``pool`` (``store``: ``k, v, block_table, req_idx, positions`` and
    the store's options) -- the same programs on the same tiles as the two launches (``_jqs_qpack_store_kernel``)."""
    t, h, d = q.shape
    if q.stride(2) != 1:
        raise ValueError("jqs_qpack_store needs a unit stride over head_dim")
    plan = _store_kv_plan(pool=pool, **store)
    if plan is None or t == 0:
        if t:
            (jqs_pack_rows_x2(q, codes, scales, gscale, *x2) if x2 is not None else
             jqs_pack_rows(q, codes, scales, gscale))
        if plan is not None:
            jqs_store_kv(pool=pool, **store)
        return
    args, kw, n, kv, rows = plan
    qrows = pack_rows_for(t)
    c2, s2, g2 = x2 if x2 is not None else (None, None, None)
    grid = (triton.cdiv(t, qrows) * h + triton.cdiv(n, rows) * kv * 2,)
    _jqs_qpack_store_kernel[grid](q, codes, scales, gscale, c2, s2, g2, t, q.stride(0), q.stride(1), *args,
                                  H=h, KVH=kv, QBLOCK_R=qrows, X2=x2 is not None, num_warps=4, **kw)


class JQSDecodeBuffers:
    """Decode scratch from the persistent arena (stable addresses under CUDA graphs)."""

    def __init__(self, *, t: int, h: int, kv: int, d: int, maxb: int, nq: int, nsplit: int, sparse: bool,
                 two_level: bool = False, x2: bool = False):
        reserve = torch.cuda.is_current_stream_capturing()
        mb = get_memory_buffers()

        def buf(shape, dtype, name):
            return mb.get_buffer(list(shape), dtype, buffer_name=f"jqs_{name}", reserve_buffer=reserve)

        self.qc = buf((t, h, d // 2), torch.uint8, "qc")
        self.qs = buf((t, h, d // 16), torch.uint8, "qs")
        self.qg = buf((t, h), torch.float32, "qg")
        if x2:  # q_precision="nvfp4x2": the residual's pack
            self.qc2 = buf((t, h, d // 2), torch.uint8, "qc2")
            self.qs2 = buf((t, h, d // 16), torch.uint8, "qs2")
            self.qg2 = buf((t, h), torch.float32, "qg2")
        self.o_part = buf((nsplit, t, h, d), torch.float32, "o_part")
        self.m_part = buf((nsplit, t, h), torch.float32, "m_part")
        self.l_part = buf((nsplit, t, h), torch.float32, "l_part")
        if sparse:
            self.bm = buf((t, kv, maxb, nq), torch.float32, "bm")
            self.bl = buf((t, kv, maxb, nq), torch.float32, "bl")
            self.idx = buf((t, kv, maxb), torch.int32, "idx")
            self.cnt = buf((t, kv), torch.int32, "cnt")
            self.theta = buf((t * h,), torch.float32, "theta")
        if two_level:  # the first-level (cheap) statistics and the shortlist they rank
            self.bm1 = buf((t, kv, maxb, nq), torch.float32, "bm1")
            self.bl1 = buf((t, kv, maxb, nq), torch.float32, "bl1")
            self.idx1 = buf((t, kv, maxb), torch.int32, "idx1")
            self.cnt1 = buf((t, kv), torch.int32, "cnt1")


RANKINGS = ("exact", "sub2", "sub4", "sub8", "cen16")


def ranking_stride(ranking: str) -> int:
    """``"sub<s>"`` -> s (the first-level scan reads every s-th key); ``"exact"`` and ``"cen16"`` (first level from
    the key summaries, ``rank_kernels.py``) -> 0."""
    if ranking not in RANKINGS:
        raise ValueError(f"Jet-QSparse ranking must be one of {RANKINGS}, got {ranking!r}")
    return int(ranking[3:]) if ranking.startswith("sub") else 0


def shortlist_budget(union_blocks: int, union_frac: float, union_min: int, factor: float, frac: float,
                     floor: int = 256, blocks: int = 0):
    """``(union_blocks, union_frac, union_min)`` of the SHORTLIST for ``select_blocks``: ``factor`` x the static
    budget (fixed or proportional), or ``frac`` of the live blocks when the final rule is tau / cap; never fewer
    than ``floor`` blocks (clamped to the live blocks by the selector). ``blocks = N' > 0`` (fixed budget only) is
    an explicit shortlist size that replaces the factor / floor rule (``params.shortlist_blocks``)."""
    if union_blocks:
        if blocks:
            if blocks < union_blocks:
                raise ValueError(f"shortlist_blocks must be >= union_blocks ({union_blocks}), got {blocks}")
            return int(blocks), 0.0, 0
        return max(int(math.ceil(union_blocks * factor)), floor, 1), 0.0, 0
    if union_frac:
        return 0, min(union_frac * factor, 1.0 - 1e-6), max(int(math.ceil(union_min * factor)), floor)
    return 0, frac, max(floor, 1)


def fused_pack_enabled() -> bool:
    """A two-level CuTe step packs Q once for both layouts (``JQS_FUSED_PACK``; default on)."""
    return _FUSED_PACK


def pack_store_fused_enabled() -> bool:
    """A pure decode step stores K / V in the query pack's launch (``JQS_PACK_STORE_FUSED``; default on)."""
    return _PACK_STORE_FUSED


def bf16_kernel_layout(pool: "JQSPool", wp2: bool = False) -> dict:
    """The ``BF_SINK`` / ``BF_W`` (/ ``BF_WP2``) constexprs of a pool's bf16 side buffer (``bf16_blocks``; the defaults,
    True / 1, are sink_current's: the kernels then compile the code they had before the other layouts)."""
    sink, w = bool(getattr(pool, "bf16_sink", True)), int(getattr(pool, "bf16_window", 1))
    out = dict(BF_SINK=sink, BF_W=w)
    if wp2:
        out["BF_WP2"] = triton.next_power_of_2(max(w, 1))
    return out


TAIL_MASS = ("none", "l1bottom")


def adaptive_shortlist(union_blocks: int, union_frac: float, shortlist_omit: float) -> bool:
    """The two-level shortlist is the ADAPTIVE one: the final rule is tau / cap (no static budget) and
    ``shortlist_omit > 0``."""
    return not (union_blocks or union_frac) and shortlist_omit > 0.0


def tail_correction(union_blocks: int, union_frac: float, ranking: str, tail_mass: str) -> bool:
    """The final selection runs the tau rule's TAIL-MASS CORRECTION (``select.select_blocks(tail_mass=True)``):
    a two-level ranking, the tau / cap rule (no static budget: the top-N rule does not normalise) and
    ``tail_mass="l1bottom"``."""
    if tail_mass not in TAIL_MASS:
        raise ValueError(f"Jet-QSparse tail_mass must be one of {TAIL_MASS}, got {tail_mass!r}")
    return ranking != "exact" and not (union_blocks or union_frac) and tail_mass == "l1bottom"


def shortlist_tensors(h: int, shortlist_omit: float, device, shortlist_tau=None, shortlist_cap=None):
    """The per-query-head ``(tau, cap_tok)`` of the adaptive shortlist's level-1 rule: ``shortlist_omit`` omitted
    level-1 mass, no cap. Callers under CUDA graphs pass buffers built once (``module.py``); eager callers may let
    this allocate."""
    if shortlist_tau is None:
        shortlist_tau = torch.full((h,), float(shortlist_omit), dtype=torch.float32, device=device)
    if shortlist_cap is None:
        shortlist_cap = torch.ones(h, dtype=torch.float32, device=device)
    return shortlist_tau, shortlist_cap


def _bf16_extra(q: Optional[torch.Tensor], qpack: Optional[tuple], pool: JQSPool, bf16_slot: torch.Tensor,
                req_idx: torch.Tensor, kv_lens: torch.Tensor, idx, cnt, *, sm_scale: float, h: int, maxb: int,
                sparse: bool, q_full: bool) -> dict:
    """``bf16_blocks="sink_current"``: the bf16 blocks' attention partial (``bf16_blocks.jqs_bf16_partial``; 8 or 4
    sub-tiles, ``bf16_subtiles``) and the merge kernel's arguments that fold its partials in as more splits."""
    from .bf16_blocks import JQSBf16Buffers, bf16_merge_args, bf16_subtiles, jqs_bf16_partial, side_nbuf

    t = kv_lens.shape[0] if q is None else q.shape[0]
    xb = JQSBf16Buffers(t=t, h=h, kv=pool.num_kv_heads, d=pool.head_dim, maxb=maxb,
                        nx=bf16_subtiles(t, pool.num_kv_heads, side_nbuf(pool)))
    jqs_bf16_partial(qpack, q, pool, bf16_slot, req_idx, kv_lens, idx, cnt, xb, sm_scale=sm_scale, h=h, sparse=sparse,
                     q_full=q_full)
    return bf16_merge_args(xb)


def _qx2_args(qc2: torch.Tensor, qs2: torch.Tensor, qg2: torch.Tensor) -> dict:
    """Gather-kernel arguments of the residual's NVFP4 pack (``q_precision="nvfp4x2"``)."""
    return dict(qc2_ptr=qc2, qs2_ptr=qs2, qg2_ptr=qg2, QX2=True)


def _qfull_args(q: torch.Tensor) -> dict:
    """Kernel arguments of the full-precision query (``q_precision="full"``): ``q [T, H, D]``, unit stride over D."""
    if q.stride(-1) != 1:
        raise ValueError("Jet-QSparse q_precision='full' needs a unit stride over head_dim")
    return dict(qf_ptr=q, stride_qf_t=q.stride(0), stride_qf_h=q.stride(1), QFULL=True)


def jqs_gather_full(q: torch.Tensor, pool: JQSPool, block_table: torch.Tensor, req_idx: torch.Tensor,
                    kv_lens: torch.Tensor, idx: Optional[torch.Tensor], cnt: Optional[torch.Tensor], *,
                    sm_scale: float, output: torch.Tensor, sparse: bool,
                    bf16_slot: Optional[torch.Tensor] = None, inverse=None) -> torch.Tensor:
    """The Triton gather (``sparse``: over the block list ``idx [T, KV, MAXB]`` / ``cnt [T, KV]``; else every block)
    and merge with the FULL-PRECISION query (``q_precision="full"``), on a pool of either K-scale layout: what a
    CuTe-served pool runs for its gather / dense decode under ``q_precision="full"`` (``cute_decode.py``). Scratch
    from the persistent arena (stable addresses under CUDA graphs). ``bf16_slot`` (``bf16_blocks="sink_current"``):
    block 0 and the current block from the bf16 side buffer (``bf16_blocks.py``)."""
    t, h, d = q.shape
    kv = pool.num_kv_heads
    g = h // kv
    if h % kv or g > 16:
        raise ValueError(f"Jet-QSparse q_precision='full' gather supports GQA groups of up to 16 query heads "
                         f"(H={h}, KV={kv})")
    maxb = block_table.shape[1]
    nsplit = _splits(t * kv, _GATHER_PER_SM, _SPLIT_CAP)
    reserve = torch.cuda.is_current_stream_capturing()
    mb = get_memory_buffers()
    o_part = mb.get_buffer([nsplit, t, h, d], torch.float32, buffer_name="jqs_qf_o_part", reserve_buffer=reserve)
    m_part = mb.get_buffer([nsplit, t, h], torch.float32, buffer_name="jqs_qf_m_part", reserve_buffer=reserve)
    l_part = mb.get_buffer([nsplit, t, h], torch.float32, buffer_name="jqs_qf_l_part", reserve_buffer=reserve)
    if not sparse:
        idx = cnt = kv_lens  # unused placeholders
    bf = bf16_slot is not None
    _jqs_gather_kernel[(t, kv, nsplit)](
        q, q, q, pool.u8, pool.f32, block_table, req_idx, kv_lens, idx, cnt,
        o_part, m_part, l_part, qk_scale_of(sm_scale), t, block_table.stride(0), pool.slot_bytes, maxb,
        H=h, KV=kv, GROUP=g, BLOCK_H=16, D=d, HEAD_BYTES=pool.head_bytes, PAGE_BYTES=pool.page_bytes,
        NSPLIT=nsplit, DENSE=not sparse, SFK_CHUNKED=pool.sfk_chunked, num_warps=_DECODE_WARPS,
        num_stages=_GATHER_STAGES, **_qfull_args(q),
        **(dict(EXCL=True, **bf16_kernel_layout(pool, wp2=True)) if bf else {}))
    extra = (_bf16_extra(q, None, pool, bf16_slot, req_idx, kv_lens, idx, cnt, sm_scale=sm_scale, h=h, maxb=maxb,
                         sparse=sparse, q_full=True) if bf else {})
    _jqs_merge_kernel[(t, h)](
        o_part, m_part, l_part, output, t, output.stride(0), output.stride(1), H=h, D=d, NSPLIT=nsplit, num_warps=4,
        **extra, **(inverse.merge_kernel_args() if inverse is not None else {}))
    return output


def jqs_decode_attention(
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
    """Jet-QSparse decode for single-token rows ``q [T, H, D]`` (bf16/f16, post-RoPE), written to
    ``output [T, H, D]``. The current token's K/V must already be in the pool; ``kv_lens`` counts it -- or
    ``kv_store`` (a pure decode step: nothing reads the pool between the store and this call) holds the arguments of
    the step's ``jqs_store_kv`` call (``k, v, block_table, req_idx, positions`` + its options) and the store runs in
    the same launch as the query pack (``jqs_qpack_store``; CuTe: ``cute_decode``), before anything reads the pool.

    ``inverse`` (a ``transform.JQSLayerTransform`` with rotate_v): the merge writes ``H^T o'`` (the output rotated
    back) instead of ``o'`` -- the values of a merge to f32 followed by ``inverse.inverse_output``, without that pass.

    ``q_x2`` (``q_precision="nvfp4x2"``): the gather (and the dense decode) compute QK with the two-term NVFP4 query --
    the pack of ``q`` plus the pack of its residual (``jqs_pack_rows_x2``), two FP4 products against the same K tile
    with their own global scales; the scan and every ranking keep the single NVFP4 pack (its term 1); the bf16 blocks
    of ``bf16_slot`` are attended with the full-precision query (their K is not FP4).

    ``bf16_slot`` (``bf16_blocks="sink_current"``; ``int32 [batch rows]``, the request side slots): block 0 and the
    current block are read from the bf16 side buffer ``pool.bf16`` (``bf16_blocks.py``): their scan statistics are
    recomputed from bf16 before the selection, the gather / dense decode attends to them from bf16.

    ``q_full`` (``q_precision="full"``): the gather (and the dense decode) compute QK with the full-precision ``q``
    (rounded to f16) against the dequantised NVFP4 K; the scan and every ranking keep the NVFP4-packed ``q``.

    ``ranking``: ``"exact"`` = the reference's single-level scan of every block; ``"sub<s>"`` = TWO-LEVEL: a
    scan of every s-th key of every block ranks the blocks, the top ``shortlist_factor`` x budget of them (or
    ``shortlist_frac`` of the live blocks for the tau / cap rule; or exactly ``shortlist_blocks`` of them for a
    fixed budget) are scanned exactly, and the selection rule
    runs on those exact statistics (blocks outside the shortlist have zero mass). ``shortlist_omit > 0`` (tau /
    cap rule only) replaces the ``shortlist_frac`` rule by the ADAPTIVE shortlist: the level-1 statistics through
    the selector's own tau rule with ``shortlist_omit`` as every head's omitted-mass allowance and no cap (per
    query head, union over the group, the current block kept), plus the top ``shortlist_min`` blocks by group-max
    level-1 mass -- the shortlist sizes itself to the mass the level-1 ranking sees, so the final rule's tail is
    never cut by a size rule. ``shortlist_tau`` / ``shortlist_cap`` are that rule's per-head tensors (built once
    by the module: stable addresses under CUDA graphs; eager callers may leave them None).
    ``tail_mass`` (two-level, tau / cap rule): ``"l1bottom"`` = the final rule counts the mass OUTSIDE the
    shortlist as omitted -- estimated from the level-1 statistics of the unlisted blocks, scaled by the exact /
    level-1 mass ratio of the low-mass half of the shortlist (``select.py``); without it the rule normalises
    over the shortlist alone and stops early whenever the tail holds real mass. ``"none"`` = the uncorrected
    rule (cross-checks). Ignored by ``ranking="exact"`` and by the static budgets.

    ``sparse=False`` is the dense NVFP4 decode (every block); ``sparse=True`` runs scan -> select ->
    gather with the per-query-head ``tau``/``cap_tok`` ``[H]`` (or ``union_blocks`` blocks, or the proportional
    ``union_frac`` / ``union_min`` budget). A CuTe-served pool
    (``pool.kernels == "cute"``) runs the same steps on the tcgen05 kernels (``cute_decode.py``).
    ``max_live_blocks`` bounds every row's block count (``ceil(max_seq_len / 128)``): the selector's
    vector length. It defaults to the block-table width, which the V2 manager pads past a power of two
    (2052 columns at max_seq_len 262144 -> 4096-wide vectors, several times slower than 2048); any
    bound >= every live block count gives bit-identical selections.
    """
    if q_full and q_x2:
        raise ValueError("q_full and q_x2 are exclusive query precisions")
    if pool.kernels == "cute":
        from .cute_decode import jqs_decode_attention_cute

        return jqs_decode_attention_cute(
            q, pool, block_table, req_idx, kv_lens, sm_scale=sm_scale, output=output, sparse=sparse, tau=tau,
            cap_tok=cap_tok, union_blocks=union_blocks, union_frac=union_frac, union_min=union_min,
            select_iters=select_iters, return_selection=return_selection, max_live_blocks=max_live_blocks,
            ranking=ranking, shortlist_factor=shortlist_factor, shortlist_frac=shortlist_frac,
            shortlist_min=shortlist_min, shortlist_omit=shortlist_omit, shortlist_tau=shortlist_tau,
            shortlist_cap=shortlist_cap, tail_mass=tail_mass, shortlist_blocks=shortlist_blocks,
            **({"q_full": True} if q_full else {}), **({"bf16_slot": bf16_slot} if bf16_slot is not None else {}),
            **({"q_x2": True} if q_x2 else {}), **({"inverse": inverse} if inverse is not None else {}),
            **({"kv_store": kv_store} if kv_store is not None else {}))
    t, h, d = q.shape
    kv = pool.num_kv_heads
    g = h // kv
    if h % kv or g > 16:
        raise ValueError(f"Jet-QSparse decode supports GQA groups of up to 16 query heads (H={h}, KV={kv})")
    block_h = 16
    nq = max(8, (g + 7) // 8 * 8)
    maxb = block_table.shape[1]
    nsplit_scan = _splits(t * kv, _SCAN_PER_SM, _SPLIT_CAP)
    nsplit = _splits(t * kv, _GATHER_PER_SM, _SPLIT_CAP)
    stride = ranking_stride(ranking)
    two_level = sparse and ranking != "exact"
    tail_on = two_level and tail_correction(union_blocks, union_frac, ranking, tail_mass)
    bufs = JQSDecodeBuffers(t=t, h=h, kv=kv, d=d, maxb=maxb, nq=nq, nsplit=nsplit, sparse=sparse,
                            two_level=two_level, **({"x2": True} if q_x2 else {}))
    if kv_store is not None:  # the step's K / V store in the same launch as the query pack (the same bytes)
        jqs_qpack_store(q, bufs.qc, bufs.qs, bufs.qg, pool, kv_store,
                        x2=(bufs.qc2, bufs.qs2, bufs.qg2) if q_x2 else None)
    elif q_x2:  # term 1 = the bytes of jqs_pack_rows (the scan's query), term 2 = the residual's pack
        jqs_pack_rows_x2(q, bufs.qc, bufs.qs, bufs.qg, bufs.qc2, bufs.qs2, bufs.qg2)
    else:
        jqs_pack_rows(q, bufs.qc, bufs.qs, bufs.qg)
    qk_scale = qk_scale_of(sm_scale)
    bf = bf16_slot is not None
    if sparse:
        scan = dict(H=h, KV=kv, GROUP=g, NQ=nq, BLOCK_H=block_h, D=d, HEAD_BYTES=pool.head_bytes,
                    NSPLIT=nsplit_scan, SFK_CHUNKED=pool.sfk_chunked, num_warps=_DECODE_WARPS,
                    num_stages=_SCAN_STAGES)
        args = (bufs.qc, bufs.qs, bufs.qg, pool.u8, pool.f32, block_table, req_idx, kv_lens)
        tail = (qk_scale, block_table.stride(0), pool.slot_bytes, maxb)
        if not two_level:
            # the exact single-level scan: (NSPLIT, num_stages) from the measured table (statistics identical)
            nsplit_x, stages_x = triton_scan_config(t * kv, d)
            scan_x = dict(scan, NSPLIT=nsplit_x, num_stages=stages_x)
        if two_level:
            # level 1: the cheap ranking of every block -- a scan of every `stride`-th key, or the key-summary
            # scores (cen16); its top blocks are the shortlist
            if stride:
                _jqs_scan_kernel[(t, kv, nsplit_scan)](*args, kv_lens, kv_lens, bufs.bm1, bufs.bl1, *tail,
                                                       STRIDE=stride, **scan)
            else:
                from .rank_kernels import jqs_rank_summaries

                # the summary pass also pre-fills the level-2 statistics of every live block with (-3e38, 0)
                jqs_rank_summaries(bufs.qc, bufs.qs, bufs.qg, pool, block_table, req_idx, kv_lens, bufs.bm1,
                                   bufs.bl1, sm_scale=sm_scale, h=h, kv=kv, nq=nq, block_h=block_h,
                                   fill=(bufs.bm, bufs.bl))
            if adaptive_shortlist(union_blocks, union_frac, shortlist_omit):
                # the adaptive shortlist: the level-1 statistics through the tau rule itself (omitted level-1 mass
                # <= shortlist_omit per head, no cap), the top shortlist_min blocks by group-max level-1 mass kept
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
            # level 2: the exact statistics of the shortlist; every other live block keeps zero mass (the fill: the
            # summary pass above, or two fills for the sub-sampled level 1; columns past a row's live blocks are
            # never read -- every consumer masks them)
            if stride:
                bufs.bm.fill_(-3.0e38)
                bufs.bl.zero_()
            _jqs_scan_kernel[(t, kv, nsplit_scan)](*args, bufs.idx1, bufs.cnt1, bufs.bm, bufs.bl, *tail,
                                                   LISTED=True, **scan)
        else:
            _jqs_scan_kernel[(t, kv, nsplit_x)](*args, kv_lens, kv_lens, bufs.bm, bufs.bl, *tail, **scan_x)
        if bf:
            # sink_current: the statistics of block 0 and of the current block from bf16 (listed: if shortlisted)
            from .bf16_blocks import jqs_bf16_scan_fix

            jqs_bf16_scan_fix(bufs.qc, bufs.qs, bufs.qg, pool, bf16_slot, req_idx, kv_lens, bufs.bm, bufs.bl,
                              sm_scale=sm_scale, h=h, nq=nq, listed=(bufs.idx1, bufs.cnt1) if two_level else None)
        # the final rule; two-level tau arms count the mass outside the shortlist as omitted (tail_mass)
        select_blocks(bufs.bm, bufs.bl, tau, cap_tok, kv_lens, hkv=kv, n_rep=g, n_q=nq,
                      num_splits=maxb, max_blocks=maxb, blk_idx=bufs.idx, blk_cnt=bufs.cnt,
                      theta=bufs.theta, keys_per_block=JQS_BLOCK, iters=select_iters,
                      union_blocks=union_blocks, union_frac=union_frac, union_min=union_min,
                      nb_axis=max_live_blocks, pm1=bufs.bm1 if tail_on else None, pl1=bufs.bl1 if tail_on else None,
                      tail_mass=tail_on)
        idx, cnt = bufs.idx, bufs.cnt
    else:
        idx = cnt = kv_lens  # unused placeholders
    _jqs_gather_kernel[(t, kv, nsplit)](
        bufs.qc, bufs.qs, bufs.qg, pool.u8, pool.f32, block_table, req_idx, kv_lens, idx, cnt,
        bufs.o_part, bufs.m_part, bufs.l_part, qk_scale, t, block_table.stride(0), pool.slot_bytes, maxb,
        H=h, KV=kv, GROUP=g, BLOCK_H=block_h, D=d, HEAD_BYTES=pool.head_bytes, PAGE_BYTES=pool.page_bytes,
        NSPLIT=nsplit, DENSE=not sparse, SFK_CHUNKED=pool.sfk_chunked, num_warps=_DECODE_WARPS,
        num_stages=_GATHER_STAGES, **(_qfull_args(q) if q_full else {}),
        **(dict(EXCL=True, **bf16_kernel_layout(pool, wp2=True)) if bf else {}),
        **(_qx2_args(bufs.qc2, bufs.qs2, bufs.qg2) if q_x2 else {}))
    # the bf16 blocks' partial: the gather's query, or (nvfp4x2: their K is bf16, not FP4) the full-precision one
    extra = (_bf16_extra(q, (bufs.qc, bufs.qs, bufs.qg), pool, bf16_slot, req_idx, kv_lens, idx, cnt,
                         sm_scale=sm_scale, h=h, maxb=maxb, sparse=sparse, q_full=q_full or q_x2) if bf else {})
    _jqs_merge_kernel[(t, h)](
        bufs.o_part, bufs.m_part, bufs.l_part, output, t, output.stride(0), output.stride(1),
        H=h, D=d, NSPLIT=nsplit, num_warps=4, **extra,
        **(inverse.merge_kernel_args() if inverse is not None else {}))
    if return_selection:
        sel = dict(qc=bufs.qc, qs=bufs.qs, qg=bufs.qg)
        if q_x2:
            sel.update(qc2=bufs.qc2, qs2=bufs.qs2, qg2=bufs.qg2)
        if sparse:
            sel.update(idx=bufs.idx, cnt=bufs.cnt, bm=bufs.bm, bl=bufs.bl, nq=nq)
        if two_level:
            sel.update(idx1=bufs.idx1, cnt1=bufs.cnt1, bm1=bufs.bm1, bl1=bufs.bl1)
        return output, sel
    return output


def jqs_page_stats(q: torch.Tensor, pool: JQSPool, block_table: torch.Tensor, req_idx: torch.Tensor,
                   kv_lens: torch.Tensor, *, sm_scale: float, sub: int = 16):
    """Per ``sub``-key page statistics of decode rows ``q [T, H, D]``: ``(m, l)`` each
    ``[T, KV, maxb * 128 / sub, NQ]`` (log2 units; pages past a row's length have ``l = 0``)."""
    t, h, d = q.shape
    kv = pool.num_kv_heads
    g = h // kv
    nq = max(8, (g + 7) // 8 * 8)
    maxb = block_table.shape[1]
    ns = JQS_BLOCK // sub
    qc = torch.empty((t, h, d // 2), dtype=torch.uint8, device=q.device)
    qs = torch.empty((t, h, d // 16), dtype=torch.uint8, device=q.device)
    qg = torch.empty((t, h), dtype=torch.float32, device=q.device)
    jqs_pack_rows(q, qc, qs, qg)
    bm = torch.full((t, kv, maxb * ns, nq), -3.0e38, dtype=torch.float32, device=q.device)
    bl = torch.zeros((t, kv, maxb * ns, nq), dtype=torch.float32, device=q.device)
    nsplit = _splits(t * kv, 4)
    _jqs_scan_kernel[(t, kv, nsplit)](
        qc, qs, qg, pool.u8, pool.f32, block_table, req_idx, kv_lens, kv_lens, kv_lens, bm, bl,
        qk_scale_of(sm_scale), block_table.stride(0), pool.slot_bytes, maxb,
        H=h, KV=kv, GROUP=g, NQ=nq, BLOCK_H=16, D=d, HEAD_BYTES=pool.head_bytes,
        NSPLIT=nsplit, SUB=sub, SFK_CHUNKED=pool.sfk_chunked, num_warps=_DECODE_WARPS, num_stages=_SCAN_STAGES)
    return bm, bl


def jqs_prefill_attention(
    q: torch.Tensor,
    pool: JQSPool,
    block_table: torch.Tensor,
    ctx_req: torch.Tensor,
    ctx_cu: torch.Tensor,
    ctx_len: torch.Tensor,
    ctx_cached: torch.Tensor,
    max_ctx_len: int,
    *,
    sm_scale: float,
    output: torch.Tensor,
    qpack: Optional[tuple] = None,
    q_full: bool = False,
    bf16_slot: Optional[torch.Tensor] = None,
):
    """Native NVFP4 causal attention for context rows ``q [N, H, D]`` (flat over the context
    requests; request ``r`` owns rows ``[ctx_cu[r], ctx_cu[r] + ctx_len[r])`` at positions
    ``ctx_cached[r] + i``). Every key, the chunk's own included, is read from the pool. ``q_full``
    (``q_precision="full"``): QK with the full-precision query (f16) instead of its NVFP4 pack. ``bf16_slot``
    (``bf16_blocks="sink_current"``, ``int32 [batch rows]``): block 0 and each request's current block (its last,
    ``(ctx_cached + ctx_len - 1) // 128``) from the bf16 side buffer ``pool.bf16``."""
    n, h, d = q.shape
    kv = pool.num_kv_heads
    if n == 0:
        return output
    extra = {}
    if q_full:
        qc = qs = qg = q  # unused: the kernel reads the full-precision rows
        extra = _qfull_args(q)
    elif qpack is None:
        qc = torch.empty((n, h, d // 2), dtype=torch.uint8, device=q.device)
        qs = torch.empty((n, h, d // 16), dtype=torch.uint8, device=q.device)
        qg = torch.empty((n, h), dtype=torch.float32, device=q.device)
        jqs_pack_rows(q, qc, qs, qg)
    else:
        qc, qs, qg = qpack
    if bf16_slot is not None:
        if getattr(pool, "bf16", None) is None:
            raise RuntimeError("Jet-QSparse bf16_blocks='sink_current' but the pool has no bf16 side buffer")
        extra = dict(extra, side_ptr=pool.bf16, sslot_ptr=bf16_slot, BF16=True, **bf16_kernel_layout(pool))
    bm = _PREFILL_BLOCK_M[128 if d <= 128 else 256]
    grid = (triton.cdiv(max_ctx_len, bm), ctx_req.shape[0], h)
    _jqs_prefill_kernel[grid](
        qc, qs, qg, pool.u8, pool.f32, block_table, ctx_req, ctx_cu, ctx_len, ctx_cached, output,
        qk_scale_of(sm_scale), block_table.stride(0), pool.slot_bytes, output.stride(0), output.stride(1),
        H=h, GROUP=h // kv, D=d, HEAD_BYTES=pool.head_bytes, PAGE_BYTES=pool.page_bytes, BLOCK_M=bm,
        SFK_CHUNKED=pool.sfk_chunked, num_warps=_PREFILL_WARPS[128 if d <= 128 else 256], num_stages=2, **extra)
    return output


# --------------------------------------------------------------------------------------------
# prefill through the trtllm-gen context FMHA (``prefill="fmha"``) on the NVFP4 values
# --------------------------------------------------------------------------------------------
@triton.jit
def _jqs_q_hat_kernel(
    x_ptr,  # [N, H, D] (row / head strides free, unit stride over D)
    out_ptr,  # [N, H, D] f16
    N,
    stride_x_n,
    stride_x_h,
    stride_o_n,
    stride_o_h,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RCP_2688: tl.constexpr,
    RCP_6: tl.constexpr,
):
    """``f16(e2m1 * e4m3 * g)`` of the rows' NVFP4 pack (the native path's Q, global scale folded)."""
    pid = tl.program_id(0)
    h = tl.program_id(1)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = rows < N
    d = tl.arange(0, D)
    r64 = rows.to(tl.int64)
    x = tl.load(x_ptr + r64[:, None] * stride_x_n + h * stride_x_h + d[None, :], mask=rm[:, None], other=0.0)
    codes, sb, sg = _pack_rows(x.to(tl.float32), BLOCK_R, D, RCP_2688, RCP_6)
    sc = _e4m3_f32(sb) * sg[:, None]
    y = _scale16(_e2m1_f16(codes).to(tl.float32), sc, BLOCK_R, D).to(tl.float16)
    tl.store(out_ptr + r64[:, None] * stride_o_n + h * stride_o_h + d[None, :], y, mask=rm[:, None])


@triton.jit
def _jqs_q_f16_kernel(
    x_ptr,  # [N, H, D] (row / head strides free, unit stride over D)
    out_ptr,  # [N, H, D] f16
    N,
    stride_x_n,
    stride_x_h,
    stride_o_n,
    stride_o_h,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """``q_precision="full"``: the rows as the FMHA's f16 query (``_q_f16``: RNE, saturated, NaN kept), one pass."""
    pid = tl.program_id(0)
    h = tl.program_id(1)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = rows < N
    d = tl.arange(0, D)
    r64 = rows.to(tl.int64)
    x = tl.load(x_ptr + r64[:, None] * stride_x_n + h * stride_x_h + d[None, :], mask=rm[:, None], other=0.0)
    tl.store(out_ptr + r64[:, None] * stride_o_n + h * stride_o_h + d[None, :], _q_f16(x), mask=rm[:, None])


@triton.jit
def _jqs_expand_pages_kernel(
    pool_u8,
    pool_f32,
    bt_ptr,  # [num_reqs, max_blocks] int32 slot ids
    preq_ptr,  # [P] int32 block-table row of scratch page p
    pidx_ptr,  # [P] int32 page index within that request
    plen_ptr,  # [P] int32 that request's attended length
    out_ptr,  # [P, 2, KV, 128, D] f16 (the FMHA's HND paged layout)
    stride_bt,
    slot_bytes,
    KV: tl.constexpr,
    D: tl.constexpr,
    HEAD_BYTES: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    SFK_CHUNKED: tl.constexpr = False,
):
    """Pool page -> f16 scratch page: ``K = f16(e2m1 * e4m3 * g_k)``, ``V = f16(e2m1 * (e4m3 * g_v))``
    (the reference prefill's V rule); rows past the request's length are 0 (a stale page may hold NaN
    bit patterns, and 0 * NaN poisons PV)."""
    p = tl.program_id(0)
    c = tl.program_id(1)
    role = tl.program_id(2)
    req = tl.load(preq_ptr + p).to(tl.int64)
    j = tl.load(pidx_ptr + p)
    n = tl.load(plen_ptr + p)
    slot = tl.load(bt_ptr + req * stride_bt + j).to(tl.int64)
    base = slot * slot_bytes + role * PAGE_BYTES + c * HEAD_BYTES
    r = tl.arange(0, 128)
    codes = tl.load(pool_u8 + base + r[:, None] * (D // 2) + tl.arange(0, D // 2)[None, :])
    if SFK_CHUNKED:
        sf = tl.where(role == 0, _sf_off(r, D, True), _sf_off(r, D, False))
    else:
        sf = _sf_off(r, D, False)
    sc = _e4m3_f32(tl.load(pool_u8 + base + 128 * (D // 2) + sf))
    g = tl.load(pool_f32 + (base + 128 * (D // 2 + D // 16)) // 4 + r)
    y = _scale16(_e2m1_f16(codes).to(tl.float32), sc * g[:, None], 128, D).to(tl.float16)
    y = tl.where(((j * 128 + r) < n)[:, None], y, 0.0)
    o = out_ptr + ((p.to(tl.int64) * 2 + role) * KV + c) * 128 * D
    tl.store(o + r[:, None] * D + tl.arange(0, D)[None, :], y)


# The K/V of one group of context requests (whole requests, <= _FMHA_GROUP_TOKENS attended tokens unless a single
# request is longer) is expanded once into the f16 scratch (2 x KV x D x 2 B per token); the group's query rows are
# attended in windows of <= _FMHA_Q_ROWS rows (a window cut inside a request attends to that request's first
# cached + b keys, which keeps the causal mask bottom-right aligned), so the f16 copies of Q and of the output stay
# small whatever the chunk size. Temporaries come from the caching allocator: a context step is never graph-captured.
_FMHA_GROUP_TOKENS = 262144 + 8192
_FMHA_Q_ROWS = 32768
_FMHA_WORKSPACE_BYTES = 256 * 1024 * 1024
_FMHA_WORKSPACE: dict = {}


class JQSFmhaPlan:
    """Per step (host lengths of the context requests -> device tensors, built once per forward step): per group of
    context requests the scratch pages to expand, and per query window the FMHA's ragged-batch arguments."""

    def __init__(self, ctx_len, ctx_cached, device):
        lens = [int(x) for x in ctx_len]
        cached = [int(x) for x in ctx_cached]
        self.groups = []
        r0, q0 = 0, 0
        while r0 < len(lens):
            r1, tot = r0, 0
            while r1 < len(lens) and (r1 == r0 or tot + lens[r1] + cached[r1] <= _FMHA_GROUP_TOKENS):
                tot += lens[r1] + cached[r1]
                r1 += 1
            self.groups.append(self._group(r0, r1, q0, lens[r0:r1], cached[r0:r1], device))
            q0 += sum(lens[r0:r1])
            r0 = r1

    @staticmethod
    def _group(r0, r1, q0, lens, cached, device):
        tot = [a + b for a, b in zip(lens, cached)]
        npg = [(t + JQS_BLOCK - 1) // JQS_BLOCK for t in tot]
        preq, pidx, plen, first = [], [], [], []
        off = 0
        for i in range(r1 - r0):
            preq += [r0 + i] * npg[i]
            pidx += list(range(npg[i]))
            plen += [tot[i]] * npg[i]
            first.append(off)
            off += npg[i]
        meta = torch.tensor(preq + pidx + plen, dtype=torch.int32).to(device, non_blocking=True)
        group = dict(r0=r0, r1=r1, pages=off, preq=meta[:off], pidx=meta[off:2 * off], plen=meta[2 * off:], windows=[])
        # query windows over the group's flat rows [q0, q0 + sum(lens))
        starts = [q0 + sum(lens[:i]) for i in range(len(lens))]
        w0, end = q0, q0 + sum(lens)
        while w0 < end:
            w1 = min(w0 + _FMHA_Q_ROWS, end)
            subs = []  # (request i in group, first row a, last row b) of its chunk inside [w0, w1)
            for i, (s0, n) in enumerate(zip(starts, lens)):
                a, b = max(w0, s0) - s0, min(w1, s0 + n) - s0
                if a < b:
                    subs.append((i, a, b))
            q_lens = [b - a for _, a, b in subs]
            kv_lens = [cached[i] + b for i, _, b in subs]
            npw = [(t + JQS_BLOCK - 1) // JQS_BLOCK for t in kv_lens]
            sbt = torch.zeros((len(subs), max(npw)), dtype=torch.int32)
            for j, ((i, _, _), n) in enumerate(zip(subs, npw)):
                sbt[j, :n] = torch.arange(first[i], first[i] + n, dtype=torch.int32)
            cu_q, cu_k = [0], [0]
            for a, t in zip(q_lens, kv_lens):
                cu_q.append(cu_q[-1] + a)
                cu_k.append(cu_k[-1] + t)
            m = len(subs)
            dev = torch.tensor(kv_lens + cu_q + cu_k, dtype=torch.int32).to(device, non_blocking=True)
            group["windows"].append(dict(q0=w0, q1=w1, batch=m, max_q=max(q_lens), max_kv=max(kv_lens),
                                         seq_lens=dev[:m], cu_q=dev[m:2 * m + 1], cu_k=dev[2 * m + 1:],
                                         sbt=sbt.to(device, non_blocking=True)))
            w0 = w1
        return group


def _fmha_workspace(device) -> torch.Tensor:
    key = torch.device(device)
    ws = _FMHA_WORKSPACE.get(key)
    if ws is None:
        ws = torch.zeros(_FMHA_WORKSPACE_BYTES, dtype=torch.uint8, device=key)
        _FMHA_WORKSPACE[key] = ws
    return ws


def jqs_prefill_attention_fmha(
    q: torch.Tensor,
    pool: JQSPool,
    block_table: torch.Tensor,
    ctx_req: torch.Tensor,
    plan: JQSFmhaPlan,
    *,
    sm_scale: float,
    output: torch.Tensor,
    q_full: bool = False,
    bf16_slot: Optional[torch.Tensor] = None,
):
    """Causal attention of the context rows ``q [N, H, D]`` (flat over the context requests in plan
    order) through TensorRT-LLM's trtllm-gen context FMHA (FlashInfer entry point), on the NVFP4 values:
    Q packed then expanded to f16 with its global scale folded, every page ``[0, cached + chunk)`` of the
    request expanded from the pool into an f16 paged scratch. The native path's function up to the f16
    rounding of ``e2m1 * e4m3 * g`` (<= 2^-12 relative per element) and the FMHA's rounding. ``q_full``
    (``q_precision="full"``): the query is the full-precision rows rounded to f16 instead of its NVFP4 pack.
    ``bf16_slot`` (``bf16_blocks="sink_current"``, ``int32 [batch rows]``): the scratch pages of block 0 and of each
    request's current block are expanded from the bf16 side buffer ``pool.bf16`` instead."""
    import flashinfer

    n, h, d = q.shape
    kv = pool.num_kv_heads
    if n == 0:
        return output
    bt_ctx = block_table.index_select(0, ctx_req.long())
    for g in plan.groups:
        scratch = torch.empty((g["pages"], 2, kv, JQS_BLOCK, d), dtype=torch.float16, device=q.device)
        _jqs_expand_pages_kernel[(g["pages"], kv, 2)](
            pool.u8, pool.f32, bt_ctx, g["preq"], g["pidx"], g["plen"], scratch, bt_ctx.stride(0), pool.slot_bytes,
            KV=kv, D=d, HEAD_BYTES=pool.head_bytes, PAGE_BYTES=pool.page_bytes, SFK_CHUNKED=pool.sfk_chunked,
            num_warps=4)
        if bf16_slot is not None:
            from .bf16_blocks import jqs_bf16_expand_fix

            jqs_bf16_expand_fix(pool, bf16_slot, ctx_req, g, scratch)
        for w in g["windows"]:
            rows = w["q1"] - w["q0"]
            qw = q[w["q0"]:w["q1"]]
            qh = torch.empty((rows, h, d), dtype=torch.float16, device=q.device)
            if q_full:
                _jqs_q_f16_kernel[(triton.cdiv(rows, _PACK_ROWS), h)](
                    qw, qh, rows, qw.stride(0), qw.stride(1), qh.stride(0), qh.stride(1), D=d, BLOCK_R=_PACK_ROWS,
                    num_warps=4)
            else:
                _jqs_q_hat_kernel[(triton.cdiv(rows, _PACK_ROWS), h)](
                    qw, qh, rows, qw.stride(0), qw.stride(1), qh.stride(0), qh.stride(1), D=d, BLOCK_R=_PACK_ROWS,
                    RCP_2688=_RCP_2688, RCP_6=_RCP_6, num_warps=4)
            o16 = torch.empty((rows, h, d), dtype=torch.float16, device=q.device)
            flashinfer.prefill.trtllm_batch_context_with_kv_cache(
                qh, scratch, _fmha_workspace(q.device), w["sbt"], w["seq_lens"], w["max_q"], w["max_kv"],
                float(sm_scale), 1.0, w["batch"], w["cu_q"], w["cu_k"], out=o16, kv_layout="HND")
            output[w["q0"]:w["q1"]].copy_(o16)
    return output


__all__ = [
    "JQSDecodeBuffers", "JQSFmhaPlan", "JQSPool", "jqs_decode_attention", "jqs_gather_full", "jqs_pack_rows",
    "jqs_pack_rows_x2", "jqs_page_stats", "jqs_prefill_attention", "jqs_prefill_attention_fmha", "jqs_qpack_store",
    "jqs_store_kv", "pack_store_fused_enabled", "qk_scale_of",
]
