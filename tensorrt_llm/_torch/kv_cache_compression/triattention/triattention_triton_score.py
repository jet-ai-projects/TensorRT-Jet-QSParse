# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generic (any geometry) Triton score + selection kernels for TriAttention.

The SM100 CuTe scorer (``triattention_cute_score_fused.py``) is specialised to head
size 64/128, GQA group 4/8 and 32/128-token pages, and pins the prompt. This module
covers everything else: any head size, any group size (incl. 16 for Nemotron-3 and
2 for Qwen3-1.7B), any page size, an explicit band table (partial rotary / NoPE),
an evictable prompt, and a per-request keep count (paper budget accounting).

Layout of the score scratch (float32), *evictable-window relative*::

    scratch[(kv_head * G + g) * segment_tokens + (request * L + layer) * W + t]

``G`` = query heads per KV head, ``W`` = selection width capacity, ``t`` = offset of
the token inside the evictable window (absolute position ``pinned + t``),
``segment_tokens = request_count * L * W`` with ``request_count`` the size of the
round. Scores are fp32 throughout (bf16 keys upcast, fp32 coefficients, fp32
accumulation) so that they track the paper's fp32 reference; the CuTe path uses
bf16 MMA operands.

Score of key k (stored, post-RoPE) for query head h at round position P::

    S = sum_f s_f [Re(z_f) Wc_f - Im(z_f) Ws_f] + sum_f s_f m_f |k_f|
    z_f = E[q_f] conj(k_f),  k_f = k[d0_f] + i k[d1_f],
    Wc_f/Ws_f = mean over offsets d of cos/sin(omega_f (P + d)),  m_f = E|q_f| - |E q_f|

Rewritten per band as ``A_f k[d0_f] + B_f k[d1_f] + C_f |k_f|`` with
``A = s (qr Wc - qi Ws)``, ``B = s (qi Wc + qr Ws)``, ``C = s m``.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch
import triton
import triton.language as tl

from .tri_bands import build_band_dims
from .triattention_kernels import STD_EPSILON

# Block-offset entries encode physical_page * K_PLANES + plane (K = even, V = odd).
K_PLANES_PER_POOL_PAGE = tl.constexpr(2)


# ---------------------------------------------------------------------------
# Score kernel
# ---------------------------------------------------------------------------


@triton.jit
def _tri_score_kernel(
    pool_pointers,  # int64 [L]: bf16 pool base of each scored layer, [pages, 2, Hkv, tpb, D]
    s_page,
    s_kv,
    s_tok,
    block_offsets,  # int32 [num_pools, reqcap, 2, staged]
    bo_stride_pool,
    bo_stride_req,
    bo_stride_plane,
    pool_ids,  # int32 [L]: page-table slot of each scored layer
    source_lengths,  # int32 [reqcap]
    pinned_lengths,  # int32 [reqcap]
    mean_cos,  # fp32 [reqcap, F]
    mean_sin,
    q_real,  # fp32 [L, H, F]  (layer-sliced pointer passed by the host)
    q_imag,
    mlr_coef,
    freq_scale_sq,  # fp32 [F]
    band_d0,  # int32 [F]
    band_d1,
    score_scratch,  # fp32
    segment_tokens,  # int64: request_count * L * W
    layer_base,  # first scored-layer index of this launch (0 when one launch covers every layer)
    TILES: tl.constexpr,  # token tiles per layer: program_id(2) = (layer - layer_base) * TILES + tile
    NUM_LAYERS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    NUM_FREQS: tl.constexpr,
    F_BLOCK: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    request = tl.program_id(0)
    kv_head = tl.program_id(1)
    layer = layer_base + tl.program_id(2) // TILES
    tile = tl.program_id(2) % TILES
    k_pool = tl.load(pool_pointers + layer).to(tl.pointer_type(tl.bfloat16))
    pool_id = tl.load(pool_ids + layer)

    source_length = tl.load(source_lengths + request)
    pinned = tl.load(pinned_lengths + request)
    window = source_length - pinned
    t = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    valid_t = t < window
    if tile * BLOCK_T >= window:
        return
    position = pinned + t
    entry = tl.load(
        block_offsets
        + pool_id * bo_stride_pool
        + request * bo_stride_req
        + 0 * bo_stride_plane
        + position // TOKENS_PER_BLOCK,
        mask=valid_t,
        other=0,
    )
    physical_page = (entry // K_PLANES_PER_POOL_PAGE).to(tl.int64)
    row = (
        physical_page * s_page + kv_head * s_kv + (position % TOKENS_PER_BLOCK).to(tl.int64) * s_tok
    )

    g = tl.arange(0, G_PAD)
    valid_g = g < GROUP
    head = kv_head * GROUP + g
    wc_base = mean_cos + request * NUM_FREQS
    ws_base = mean_sin + request * NUM_FREQS
    q_base = (layer * NUM_Q_HEADS + head).to(tl.int64) * NUM_FREQS  # [G_PAD]

    acc = tl.zeros((G_PAD, BLOCK_T), dtype=tl.float32)
    for f0 in tl.static_range(0, NUM_FREQS, F_BLOCK):
        f = f0 + tl.arange(0, F_BLOCK)
        valid_f = f < NUM_FREQS
        d0 = tl.load(band_d0 + f, mask=valid_f, other=0)
        d1 = tl.load(band_d1 + f, mask=valid_f, other=0)
        # Transposed key tile [F_BLOCK, BLOCK_T]: row = band, column = token.
        k_mask = valid_f[:, None] & valid_t[None, :]
        k_re = tl.load(k_pool + row[None, :] + d0[:, None], mask=k_mask, other=0.0).to(tl.float32)
        k_im = tl.load(k_pool + row[None, :] + d1[:, None], mask=k_mask, other=0.0).to(tl.float32)
        k_abs = tl.sqrt(k_re * k_re + k_im * k_im)

        s = tl.load(freq_scale_sq + f, mask=valid_f, other=0.0)
        wc = tl.load(wc_base + f, mask=valid_f, other=0.0)
        ws = tl.load(ws_base + f, mask=valid_f, other=0.0)
        c_mask = valid_g[:, None] & valid_f[None, :]
        qr = tl.load(q_real + q_base[:, None] + f[None, :], mask=c_mask, other=0.0)
        qi = tl.load(q_imag + q_base[:, None] + f[None, :], mask=c_mask, other=0.0)
        m = tl.load(mlr_coef + q_base[:, None] + f[None, :], mask=c_mask, other=0.0)
        coef_a = s[None, :] * (qr * wc[None, :] - qi * ws[None, :])
        coef_b = s[None, :] * (qi * wc[None, :] + qr * ws[None, :])
        coef_c = s[None, :] * m
        acc = tl.dot(coef_a, k_re, acc, input_precision="ieee")
        acc = tl.dot(coef_b, k_im, acc, input_precision="ieee")
        acc = tl.dot(coef_c, k_abs, acc, input_precision="ieee")

    plane = (kv_head * GROUP + g).to(tl.int64)
    segment = (request * NUM_LAYERS + layer).to(tl.int64) * WIDTH
    out = score_scratch + plane[:, None] * segment_tokens + segment + t[None, :]
    tl.store(out, acc, mask=valid_g[:, None] & valid_t[None, :])


@triton.jit
def _tri_score_stream_block(
    acc,
    k_pool,
    row,  # int64 [BLOCK_T]: pool offset of each token's K row (kv head included)
    valid_t,
    q_real,
    q_imag,
    mlr_coef,
    q_base,  # int64 [G_PAD]
    valid_g,
    freq_scale_sq,
    wc_base,
    ws_base,
    f0,  # first band of this block (constexpr)
    d_re0,  # dim of band f0's real component (constexpr)
    d_im0,  # dim of band f0's imaginary component (constexpr)
    NUM_FREQS: tl.constexpr,
    F_BLOCK: tl.constexpr,
):
    """Accumulate one band block: K read as [BLOCK_T tokens, F_BLOCK contiguous dims] (row streaming,
    vectorised loads), coefficients as [F_BLOCK, G_PAD], ``acc`` [BLOCK_T, G_PAD] += k @ coef."""
    f = f0 + tl.arange(0, F_BLOCK)
    valid_f = f < NUM_FREQS
    d = tl.arange(0, F_BLOCK)
    k_mask = valid_t[:, None] & valid_f[None, :]
    k_re = tl.load(k_pool + row[:, None] + (d_re0 + d)[None, :], mask=k_mask, other=0.0).to(tl.float32)
    k_im = tl.load(k_pool + row[:, None] + (d_im0 + d)[None, :], mask=k_mask, other=0.0).to(tl.float32)
    k_abs = tl.sqrt(k_re * k_re + k_im * k_im)
    s = tl.load(freq_scale_sq + f, mask=valid_f, other=0.0)
    wc = tl.load(wc_base + f, mask=valid_f, other=0.0)
    ws = tl.load(ws_base + f, mask=valid_f, other=0.0)
    c_mask = valid_f[:, None] & valid_g[None, :]
    qr = tl.load(q_real + q_base[None, :] + f[:, None], mask=c_mask, other=0.0)
    qi = tl.load(q_imag + q_base[None, :] + f[:, None], mask=c_mask, other=0.0)
    m = tl.load(mlr_coef + q_base[None, :] + f[:, None], mask=c_mask, other=0.0)
    coef_a = s[:, None] * (qr * wc[:, None] - qi * ws[:, None])
    coef_b = s[:, None] * (qi * wc[:, None] + qr * ws[:, None])
    coef_c = s[:, None] * m
    acc = tl.dot(k_re, coef_a, acc, input_precision="ieee")
    acc = tl.dot(k_im, coef_b, acc, input_precision="ieee")
    acc = tl.dot(k_abs, coef_c, acc, input_precision="ieee")
    return acc


@triton.jit
def _tri_score_stream_kernel(
    pool_pointers,  # int64 [L]: bf16 pool base of each scored layer, [pages, 2, Hkv, tpb, D]
    s_page,
    s_kv,
    s_tok,
    block_offsets,  # int32 [num_pools, reqcap, 2, staged]
    bo_stride_pool,
    bo_stride_req,
    bo_stride_plane,
    pool_ids,  # int32 [L]
    source_lengths,  # int32 [reqcap]
    pinned_lengths,  # int32 [reqcap]
    mean_cos,  # fp32 [reqcap, F]
    mean_sin,
    q_real,  # fp32 [L, H, F]
    q_imag,
    mlr_coef,
    freq_scale_sq,  # fp32 [F]
    score_scratch,  # fp32
    segment_tokens,  # int64: request_count * L * W
    layer_base,
    TILES: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    G_PAD: tl.constexpr,
    NUM_FREQS: tl.constexpr,
    ROTARY_HALF: tl.constexpr,  # rotary bands; the two-zone half-style band table (tri_bands.build_band_dims)
    F_BLOCK: tl.constexpr,
    TOKENS_PER_BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """The same score as ``_tri_score_kernel`` for the two-zone half-style band table every
    model of the study has (rotary bands pair dims ``(f, f + R)`` inside ``[0, 2R)``, pass-through bands pair
    ``(2R + j, 2R + P + j)`` inside ``[2R, D)``): K is read as contiguous row segments along the dim
    axis instead of per-band gathers, the dot is oriented tokens x bands @ bands x group so the
    group axis is the (narrow) N side, and the same fp32-ieee dots accumulate in the same band order."""
    request = tl.program_id(0)
    kv_head = tl.program_id(1)
    layer = layer_base + tl.program_id(2) // TILES
    tile = tl.program_id(2) % TILES
    k_pool = tl.load(pool_pointers + layer).to(tl.pointer_type(tl.bfloat16))
    pool_id = tl.load(pool_ids + layer)

    source_length = tl.load(source_lengths + request)
    pinned = tl.load(pinned_lengths + request)
    window = source_length - pinned
    t = tile * BLOCK_T + tl.arange(0, BLOCK_T)
    valid_t = t < window
    if tile * BLOCK_T >= window:
        return
    position = pinned + t
    entry = tl.load(
        block_offsets
        + pool_id * bo_stride_pool
        + request * bo_stride_req
        + 0 * bo_stride_plane
        + position // TOKENS_PER_BLOCK,
        mask=valid_t,
        other=0,
    )
    physical_page = (entry // K_PLANES_PER_POOL_PAGE).to(tl.int64)
    row = (
        physical_page * s_page + kv_head * s_kv + (position % TOKENS_PER_BLOCK).to(tl.int64) * s_tok
    )

    g = tl.arange(0, G_PAD)
    valid_g = g < GROUP
    head = kv_head * GROUP + g
    wc_base = mean_cos + request * NUM_FREQS
    ws_base = mean_sin + request * NUM_FREQS
    q_base = (layer * NUM_Q_HEADS + head).to(tl.int64) * NUM_FREQS  # [G_PAD]

    acc = tl.zeros((BLOCK_T, G_PAD), dtype=tl.float32)
    # Zone A: rotary bands f < ROTARY_HALF pair dims (f, f + ROTARY_HALF).
    for f0 in tl.static_range(0, ROTARY_HALF, F_BLOCK):
        acc = _tri_score_stream_block(
            acc, k_pool, row, valid_t, q_real, q_imag, mlr_coef, q_base, valid_g, freq_scale_sq,
            wc_base, ws_base, f0, f0, f0 + ROTARY_HALF, NUM_FREQS, F_BLOCK,
        )
    # Zone B: pass-through bands f >= ROTARY_HALF pair dims (2R + j, 2R + P + j), j = f - R, P = F - R.
    for f0 in tl.static_range(ROTARY_HALF, NUM_FREQS, F_BLOCK):
        acc = _tri_score_stream_block(
            acc, k_pool, row, valid_t, q_real, q_imag, mlr_coef, q_base, valid_g, freq_scale_sq,
            wc_base, ws_base, f0, f0 + ROTARY_HALF, f0 + NUM_FREQS, NUM_FREQS, F_BLOCK,
        )

    plane = (kv_head * GROUP + g).to(tl.int64)
    segment = (request * NUM_LAYERS + layer).to(tl.int64) * WIDTH
    out = score_scratch + plane[None, :] * segment_tokens + segment + t[:, None]
    tl.store(out, acc, mask=valid_t[:, None] & valid_g[None, :])


# ---------------------------------------------------------------------------
# Row statistics, reduction (per_head / per_layer_perhead / union), tie settling
# and per-request move packing. Derived from ``triattention_kernels.py`` with
# (a) evictable-window-relative scratch addressing, (b) run-time ``range`` loops
# so a 131K-token evictable prompt does not unroll into thousands of tiles,
# (c) a UNION reduction, (d) a per-request keep count.
# ---------------------------------------------------------------------------


@triton.jit
def _tri_row_stats_kernel(
    score_scratch,
    window_lengths,  # int32 [reqcap]
    row_mean,
    row_inv_std,
    segment_tokens,
    ROWS: tl.constexpr,  # L * H
    NUM_LAYERS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    EPSILON: tl.constexpr,
):
    flat_row = tl.program_id(0)
    request = flat_row // ROWS
    row_in_request = flat_row % ROWS
    layer = row_in_request // NUM_Q_HEADS
    query_head = row_in_request % NUM_Q_HEADS
    plane = (query_head // GROUP) * GROUP + query_head % GROUP  # == query_head
    window = tl.load(window_lengths + request)
    score_row = (
        score_scratch
        + plane.to(tl.int64) * segment_tokens
        + ((request * NUM_LAYERS + layer) * WIDTH).to(tl.int64)
    )
    lane = tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, WIDTH, BLOCK):
        token = start + lane
        valid = token < window
        total += tl.load(score_row + token, mask=valid, other=0.0)
    mean = tl.sum(total, axis=0) / window
    square = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, WIDTH, BLOCK):
        token = start + lane
        valid = token < window
        value = tl.load(score_row + token, mask=valid, other=0.0)
        centered = tl.where(valid, value - mean, 0.0)
        square += centered * centered
    std = tl.sqrt(tl.sum(square, axis=0) / window)
    tl.store(row_mean + flat_row, mean)
    tl.store(row_inv_std + flat_row, 1.0 / tl.maximum(std, EPSILON))


@triton.jit
def _tri_reduce_kernel(
    score_scratch,
    window_lengths,
    row_mean,
    row_inv_std,
    selection_scores,
    selection_row_lengths,
    segment_tokens,
    NUM_LAYERS: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    MODE: tl.constexpr,  # 0 = per_head (mean over layers of group max), 1 = per_layer_perhead, 2 = union
    NORMALIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    SELECTION_ROWS: tl.constexpr = (
        1 if MODE == 2 else (NUM_LAYERS * NUM_KV_HEADS if MODE == 1 else NUM_KV_HEADS)
    )
    request = tl.program_id(0)
    selection_row = tl.program_id(1)
    token_block = tl.program_id(2)
    token = token_block * BLOCK + tl.arange(0, BLOCK)
    window = tl.load(window_lengths + request)
    valid = token < window
    if token_block == 0:
        tl.store(selection_row_lengths + request * SELECTION_ROWS + selection_row, window)

    if MODE == 1:
        kv_head = selection_row % NUM_KV_HEADS
        layer = selection_row // NUM_KV_HEADS
        reduced = tl.full((BLOCK,), -float("inf"), tl.float32)
        for query_in_group in tl.static_range(0, GROUP):
            query_head = kv_head * GROUP + query_in_group
            flat_row = (request * NUM_LAYERS + layer) * NUM_Q_HEADS + query_head
            value = tl.load(
                score_scratch
                + query_head.to(tl.int64) * segment_tokens
                + ((request * NUM_LAYERS + layer) * WIDTH).to(tl.int64)
                + token,
                mask=valid,
                other=-float("inf"),
            )
            if NORMALIZE:
                value = tl.where(
                    valid,
                    (value - tl.load(row_mean + flat_row)) * tl.load(row_inv_std + flat_row),
                    -float("inf"),
                )
            reduced = tl.maximum(reduced, value)
    elif MODE == 0:
        kv_head = selection_row
        reduced = tl.zeros((BLOCK,), tl.float32)
        for layer in tl.static_range(0, NUM_LAYERS):
            layer_max = tl.full((BLOCK,), -float("inf"), tl.float32)
            for query_in_group in tl.static_range(0, GROUP):
                query_head = kv_head * GROUP + query_in_group
                flat_row = (request * NUM_LAYERS + layer) * NUM_Q_HEADS + query_head
                value = tl.load(
                    score_scratch
                    + query_head.to(tl.int64) * segment_tokens
                    + ((request * NUM_LAYERS + layer) * WIDTH).to(tl.int64)
                    + token,
                    mask=valid,
                    other=-float("inf"),
                )
                if NORMALIZE:
                    value = tl.where(
                        valid,
                        (value - tl.load(row_mean + flat_row)) * tl.load(row_inv_std + flat_row),
                        -float("inf"),
                    )
                layer_max = tl.maximum(layer_max, value)
            reduced += layer_max
        reduced /= NUM_LAYERS
        reduced = tl.where(valid, reduced, -float("inf"))
    else:
        reduced = tl.full((BLOCK,), -float("inf"), tl.float32)
        for layer in tl.static_range(0, NUM_LAYERS):
            for query_head in tl.static_range(0, NUM_Q_HEADS):
                flat_row = (request * NUM_LAYERS + layer) * NUM_Q_HEADS + query_head
                # static_range yields Python ints; route through a tensor for the int64 cast.
                plane = (selection_row * 0 + query_head).to(tl.int64)
                value = tl.load(
                    score_scratch
                    + plane * segment_tokens
                    + ((request * NUM_LAYERS + layer) * WIDTH).to(tl.int64)
                    + token,
                    mask=valid,
                    other=-float("inf"),
                )
                if NORMALIZE:
                    value = tl.where(
                        valid,
                        (value - tl.load(row_mean + flat_row)) * tl.load(row_inv_std + flat_row),
                        -float("inf"),
                    )
                reduced = tl.maximum(reduced, value)

    out = (request * SELECTION_ROWS + selection_row).to(tl.int64) * WIDTH + token
    tl.store(selection_scores + out, reduced, mask=token < WIDTH)


@triton.jit
def _tri_settle_ties_kernel(
    selection_scores_rows,
    selection_row_lengths,
    pinned_lengths,
    row_keep_counts,  # int32 [reqcap]: evictable tokens kept per request
    thresholds,  # fp32 [rows]: the keep-count-th largest score of the row
    kept_ordinal_rows,
    WIDTH: tl.constexpr,
    KEEP_CAPACITY: tl.constexpr,
    SELECTION_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Settle threshold ties by lowest index; write ascending absolute ordinals.

    Entries past the row's keep count are left untouched (the packer never reads them).
    """
    request = tl.program_id(0)
    selection_domain = tl.program_id(1)
    row = request * SELECTION_ROWS + selection_domain
    row_output = kept_ordinal_rows + row.to(tl.int64) * KEEP_CAPACITY
    row_scores = selection_scores_rows + row.to(tl.int64) * WIDTH
    pinned = tl.load(pinned_lengths + request)
    keep_count = tl.load(row_keep_counts + request)
    threshold = tl.load(thresholds + row)
    row_length = tl.load(selection_row_lengths + row)

    greater_count = 0
    for start in range(0, WIDTH, BLOCK):
        token_index = start + tl.arange(0, BLOCK)
        valid = (token_index < WIDTH) & (token_index < row_length)
        score = tl.load(row_scores + token_index, mask=valid, other=float("-inf"))
        greater_count += tl.sum((valid & (score > threshold)).to(tl.int32), axis=0)

    tie_quota = keep_count - greater_count
    output_count = 0
    ties_seen = 0
    for start in range(0, WIDTH, BLOCK):
        token_index = start + tl.arange(0, BLOCK)
        valid = (token_index < WIDTH) & (token_index < row_length)
        score = tl.load(row_scores + token_index, mask=valid, other=float("-inf"))
        greater = valid & (score > threshold)
        tied = valid & (score == threshold)
        tied_i32 = tied.to(tl.int32)
        tie_rank = ties_seen + tl.cumsum(tied_i32, axis=0) - tied_i32
        selected = greater | (tied & (tie_rank < tie_quota))
        selected_i32 = selected.to(tl.int32)
        write_offset = output_count + tl.cumsum(selected_i32, axis=0) - selected_i32
        tl.store(row_output + write_offset, token_index + pinned, mask=selected)
        output_count += tl.sum(selected_i32, axis=0)
        ties_seen += tl.sum(tied_i32, axis=0)


@triton.jit
def _tri_pack_move_sources_kernel(
    kept_ordinal_rows,
    valid_seq_lens,
    row_keep_counts,
    dense_move_offsets,
    dense_move_indices,
    KEEP_CAPACITY: tl.constexpr,
    DECISION_ROWS: tl.constexpr,
    MOVE_CAPACITY: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    DENSE_TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per request: kept ordinals (keep_count of them) then the protected tail, in ascending order."""
    BROADCAST: tl.constexpr = DECISION_ROWS == 1
    request = tl.program_id(0)
    decision_row = tl.program_id(1)
    row = request * DECISION_ROWS + decision_row
    kept_row = kept_ordinal_rows + row.to(tl.int64) * KEEP_CAPACITY
    dense_begin = tl.load(dense_move_offsets + request)
    dense_end = tl.load(dense_move_offsets + request + 1)
    dense_count = dense_end - dense_begin
    keep_count = tl.load(row_keep_counts + request)
    valid_len = tl.load(valid_seq_lens + request)
    for move_start in range(0, MOVE_CAPACITY, BLOCK):
        move = move_start + tl.arange(0, BLOCK)
        kept = tl.load(kept_row + move, mask=move < keep_count, other=0)
        dense_source = tl.where(move < keep_count, kept, valid_len + move - keep_count)
        if BROADCAST:
            for head in tl.static_range(0, NUM_KV_HEADS):
                tl.store(
                    dense_move_indices + head * DENSE_TOTAL + dense_begin.to(tl.int64) + move,
                    dense_source,
                    mask=move < dense_count,
                )
        else:
            tl.store(
                dense_move_indices
                + decision_row.to(tl.int64) * DENSE_TOTAL
                + dense_begin.to(tl.int64)
                + move,
                dense_source,
                mask=move < dense_count,
            )


# ---------------------------------------------------------------------------
# Host side
# ---------------------------------------------------------------------------


def _next_pow2(value: int) -> int:
    return 1 << max(int(value) - 1, 0).bit_length()


def two_zone_rotary_half(band_dims: torch.Tensor, head_dim: int) -> Optional[int]:
    """``R`` (rotary bands) when ``band_dims`` is ``build_band_dims(head_dim, 2R)`` -- rotary pairs
    ``(f, f + R)`` then pass-through pairs ``(2R + j, 2R + P + j)`` -- else ``None``."""
    dims = band_dims.detach().cpu().to(torch.int64)
    num_bands = int(dims.shape[0])
    candidates = {0, num_bands}
    if num_bands:
        candidates.add(int(dims[0, 1] - dims[0, 0]))
    for half in sorted(candidates):
        if 0 <= half <= num_bands and torch.equal(dims, build_band_dims(int(head_dim), 2 * half)):
            return half
    return None


class TritonScorePipeline:
    """One scored-layer set's launch bindings for the Triton score path.

    ``launch(request_count)`` scores every scored layer of the first
    ``request_count`` staged requests into ``score_scratch``.
    """

    def __init__(
        self,
        layout: Dict[str, object],
        *,
        block_offsets: torch.Tensor,
        source_lengths: torch.Tensor,
        pinned_lengths: torch.Tensor,
        mean_cos: torch.Tensor,
        mean_sin: torch.Tensor,
        q_real: torch.Tensor,
        q_imag: torch.Tensor,
        mlr_coef: torch.Tensor,
        freq_scale_sq: torch.Tensor,
        band_dims: torch.Tensor,
        selection_width: int,
        round_capacity: int,
        kernel: str = "auto",
        block_t: int = 64,
        num_warps: Optional[int] = None,
    ) -> None:
        layer_pools = list(layout["layer_pools"])
        scored_layers = [int(layer) for layer in layout["dense_layers"]]
        layer_pool_ids = [int(slot) for slot in layout["layer_pool_ids"]]
        if layout.get("swa_layers"):
            raise NotImplementedError("the Triton TriAttention path does not support SWA layers")
        anchor = layer_pools[scored_layers[0]]
        device = anchor.device
        _, kv_factor, num_kv_heads, tokens_per_block, head_dim = (int(v) for v in anchor.shape)
        if kv_factor != 2:
            raise ValueError("TriAttention expects K/V-interleaved pools (kv_factor 2)")
        num_layers = len(scored_layers)
        num_q_heads = int(q_real.shape[1])
        num_freqs = int(q_real.shape[2])
        if num_q_heads % num_kv_heads:
            raise ValueError(
                f"{num_q_heads} query heads do not divide into {num_kv_heads} KV heads"
            )
        if int(band_dims.shape[0]) != num_freqs or num_freqs * 2 != head_dim:
            raise ValueError(
                f"band table ({int(band_dims.shape[0])} bands) does not match calibration "
                f"({num_freqs} bands) / head_dim {head_dim}"
            )
        for layer in scored_layers:
            pool = layer_pools[layer]
            if tuple(int(v) for v in pool.shape[1:]) != (
                2,
                num_kv_heads,
                tokens_per_block,
                head_dim,
            ):
                raise ValueError("TriAttention requires uniform scored-layer pool geometry")
            if int(pool.stride(4)) != 1 or int(pool.stride(3)) != head_dim:
                raise ValueError("K pages must be contiguous [tokens_per_block, head_dim]")
            if pool.dtype != torch.bfloat16:
                raise ValueError("the Triton TriAttention scorer expects bf16 KV pools")

        self.device = device
        self.num_layers = num_layers
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.group = num_q_heads // num_kv_heads
        self.group_pad = max(16, _next_pow2(self.group))
        self.num_freqs = num_freqs
        # tl.dot needs every operand dim >= 16; tiny test geometries are masked up to it.
        self.f_block = max(16, min(32, _next_pow2(num_freqs)))
        self.tokens_per_block = tokens_per_block
        self.head_dim = head_dim
        self.width = int(selection_width)
        self.round_capacity = int(round_capacity)
        _choice = os.environ.get("TRI_SCORER_KERNEL", "auto") if kernel == "auto" else kernel
        self._kernel_choice_is_stream = _choice != "gather" and two_zone_rotary_half(band_dims, head_dim) is not None
        # Token tile and warps per program. Sweep on GB300 at the Qwen3.8 geometry (2026-09-28):
        # the streaming kernel is fastest at 32 tokens per warp (64 x 2: 0.84 ms per layer at B 64 vs 1.13 at
        # 64 x 4 and 1.26 for the gather kernel at 64 x 4); the gather kernel keeps 64 x 4. The FMA lowering's
        # K-loop order, hence bit-identity between kernels and configurations, was verified for these
        # defaults (a 1-warp program lowers differently and is NOT bit-identical).
        self.block_t = int(block_t)
        if num_warps is None:
            num_warps = 2 if self._kernel_choice_is_stream else 4
        self.num_warps = int(num_warps)
        self._pools = [layer_pools[layer] for layer in scored_layers]
        self._pool_ids = [layer_pool_ids[layer] for layer in scored_layers]
        self._block_offsets = block_offsets
        self._source_lengths = source_lengths
        self._pinned_lengths = pinned_lengths
        self._mean_cos = mean_cos
        self._mean_sin = mean_sin
        self._q_real = q_real
        self._q_imag = q_imag
        self._mlr_coef = mlr_coef
        self._freq_scale_sq = freq_scale_sq
        self._band_d0 = band_dims[:, 0].to(device=device, dtype=torch.int32).contiguous()
        self._band_d1 = band_dims[:, 1].to(device=device, dtype=torch.int32).contiguous()
        # One launch scores every layer through this pointer table (the strides are uniform: checked above
        # for the page geometry; the page stride is checked here).
        strides = {(int(p.stride(0)), int(p.stride(2)), int(p.stride(3))) for p in self._pools}
        if len(strides) != 1:
            raise ValueError("TriAttention requires uniform scored-layer pool strides")
        self._pool_strides = strides.pop()
        self._pool_pointers = torch.tensor(
            [p.data_ptr() for p in self._pools], dtype=torch.int64, device=device
        )
        self._pool_ids_device = torch.tensor(self._pool_ids, dtype=torch.int32, device=device)
        self.batched = True
        # Scorer kernel: "stream" (row-streaming K loads, tokens x bands @ bands x group) whenever the band
        # table is two-zone half-style and the band block divides both zones; "gather" (per-band K gathers,
        # group padded to 16) otherwise. TRI_SCORER_KERNEL=stream|gather overrides "auto" for A/B runs.
        self.rotary_half = two_zone_rotary_half(band_dims, head_dim)
        self.stream_ok = self.rotary_half is not None and (
            self.rotary_half % self.f_block == 0 and (num_freqs - self.rotary_half) % self.f_block == 0
        )
        if kernel == "auto":
            kernel = os.environ.get("TRI_SCORER_KERNEL", "auto")
        if kernel not in ("auto", "stream", "gather"):
            raise ValueError(f"unknown TriAttention scorer kernel {kernel!r}: auto, stream or gather")
        if kernel == "stream" and not self.stream_ok:
            raise ValueError("the streaming scorer needs a two-zone half-style band table")
        self.scorer_kernel = "gather" if kernel == "gather" else ("stream" if self.stream_ok else "gather")
        # tl.dot's N side: 8 when this Triton allows it (probed on the first launch), else 16.
        self.group_pad_stream = max(8, _next_pow2(self.group))
        self._stream_pad_probed = False
        max_segments = self.round_capacity * num_layers
        self.scratch_elements = num_kv_heads * self.group * max_segments * self.width
        if self.scratch_elements >= 2**62:
            raise ValueError("score scratch overflows int64 indexing")
        self.score_scratch = torch.empty(self.scratch_elements, dtype=torch.float32, device=device)

    @property
    def padded_head_columns(self) -> int:
        return self.group

    def scratch_bytes(self) -> int:
        return self.scratch_elements * 4

    def launch(
        self, request_count: int, *, batched: Optional[bool] = None, kernel: Optional[str] = None
    ) -> None:
        """Score the first ``request_count`` staged requests: one launch over every scored layer
        (``batched``, the default) or one launch per layer; ``kernel`` = "stream" | "gather"
        (default: the pipeline's choice). Batched and per-layer launches are bit-identical."""
        if request_count > self.round_capacity:
            raise ValueError(f"round of {request_count} exceeds capacity {self.round_capacity}")
        if batched is None:
            batched = self.batched
        kernel = kernel or self.scorer_kernel
        if kernel == "stream" and not self.stream_ok:
            raise ValueError("the streaming scorer needs a two-zone half-style band table")
        segment_tokens = request_count * self.num_layers * self.width
        tiles = triton.cdiv(self.width, self.block_t)
        s_page, s_kv, s_tok = self._pool_strides
        if batched:
            launches = [(0, self.num_layers * tiles)]
        else:
            launches = [(layer, tiles) for layer in range(self.num_layers)]
        common = (
            self._pool_pointers,
            s_page,
            s_kv,
            s_tok,
            self._block_offsets,
            int(self._block_offsets.stride(0)),
            int(self._block_offsets.stride(1)),
            int(self._block_offsets.stride(2)),
            self._pool_ids_device,
            self._source_lengths,
            self._pinned_lengths,
            self._mean_cos,
            self._mean_sin,
            self._q_real,
            self._q_imag,
            self._mlr_coef,
            self._freq_scale_sq,
        )
        for layer_base, grid_z in launches:
            grid = (request_count, self.num_kv_heads, grid_z)
            if kernel == "stream":
                self._launch_stream(grid, common, segment_tokens, layer_base, tiles)
            else:
                _tri_score_kernel[grid](
                    *common,
                    self._band_d0,
                    self._band_d1,
                    self.score_scratch,
                    segment_tokens,
                    layer_base,
                    TILES=tiles,
                    NUM_LAYERS=self.num_layers,
                    NUM_Q_HEADS=self.num_q_heads,
                    GROUP=self.group,
                    G_PAD=self.group_pad,
                    NUM_FREQS=self.num_freqs,
                    F_BLOCK=self.f_block,
                    TOKENS_PER_BLOCK=self.tokens_per_block,
                    WIDTH=self.width,
                    BLOCK_T=self.block_t,
                    num_warps=self.num_warps if self.scorer_kernel == "gather" else 4,
                )

    def _launch_stream(self, grid, common, segment_tokens, layer_base, tiles) -> None:
        def run():
            _tri_score_stream_kernel[grid](
                *common,
                self.score_scratch,
                segment_tokens,
                layer_base,
                TILES=tiles,
                NUM_LAYERS=self.num_layers,
                NUM_Q_HEADS=self.num_q_heads,
                GROUP=self.group,
                G_PAD=self.group_pad_stream,
                NUM_FREQS=self.num_freqs,
                ROTARY_HALF=int(self.rotary_half),
                F_BLOCK=self.f_block,
                TOKENS_PER_BLOCK=self.tokens_per_block,
                WIDTH=self.width,
                BLOCK_T=self.block_t,
                num_warps=self.num_warps,
            )

        if self._stream_pad_probed or self.group_pad_stream >= 16:
            run()
            return
        try:
            run()
        except Exception as error:  # noqa: BLE001 - Triton's shape assertion arrives as a CompilationError
            if "16" not in str(error):
                raise
            self.group_pad_stream = 16
            run()
        self._stream_pad_probed = True


_MODE_CODES = {"per_head": 0, "per_layer_perhead": 1, "union": 2}


def reduce_scores(
    score_scratch: torch.Tensor,
    window_lengths: torch.Tensor,
    row_mean: torch.Tensor,
    row_inv_std: torch.Tensor,
    selection_scores_rows: torch.Tensor,
    selection_row_lengths: torch.Tensor,
    *,
    request_count: int,
    num_layers: int,
    num_q_heads: int,
    num_kv_heads: int,
    width: int,
    mode: str,
    normalize: bool,
) -> None:
    """Normalize (optional) and reduce the round's scratch into selection rows."""
    group = num_q_heads // num_kv_heads
    rows = num_layers * num_q_heads
    segment_tokens = request_count * num_layers * width
    block = 256
    if normalize:
        _tri_row_stats_kernel[(request_count * rows,)](
            score_scratch,
            window_lengths,
            row_mean,
            row_inv_std,
            segment_tokens,
            ROWS=rows,
            NUM_LAYERS=num_layers,
            NUM_Q_HEADS=num_q_heads,
            GROUP=group,
            WIDTH=width,
            BLOCK=block,
            EPSILON=STD_EPSILON,
        )
    mode_code = _MODE_CODES[mode]
    selection_rows = (
        1
        if mode == "union"
        else (num_layers * num_kv_heads if mode == "per_layer_perhead" else num_kv_heads)
    )
    _tri_reduce_kernel[(request_count, selection_rows, triton.cdiv(width, block))](
        score_scratch,
        window_lengths,
        row_mean,
        row_inv_std,
        selection_scores_rows,
        selection_row_lengths,
        segment_tokens,
        NUM_LAYERS=num_layers,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        GROUP=group,
        WIDTH=width,
        MODE=mode_code,
        NORMALIZE=normalize,
        BLOCK=block,
    )


def select_and_settle(
    selection_scores_rows: torch.Tensor,
    selection_row_lengths: torch.Tensor,
    pinned_lengths: torch.Tensor,
    row_keep_counts: torch.Tensor,
    kept_ordinal_rows: torch.Tensor,
    thresholds: torch.Tensor,
    *,
    request_count: int,
    selection_rows_per_request: int,
    keep_capacity: int,
) -> None:
    """Top-k threshold per row (torch.topk) then tie settling into ascending ordinals.

    ``thresholds[row]`` is the keep-count-th largest score of the row; ties at the
    threshold are broken by lowest index (the reference breaks them with noise).
    """
    rows = request_count * selection_rows_per_request
    width = int(selection_scores_rows.shape[1])
    k = min(keep_capacity, width)
    values = torch.topk(selection_scores_rows[:rows], k=k, dim=1, largest=True, sorted=True).values
    request_of_row = torch.arange(rows, device=values.device) // selection_rows_per_request
    keep = row_keep_counts[request_of_row].clamp_(min=1, max=k).to(torch.int64)
    thresholds[:rows].copy_(values.gather(1, (keep - 1)[:, None]).squeeze(1))
    _tri_settle_ties_kernel[(request_count, selection_rows_per_request)](
        selection_scores_rows,
        selection_row_lengths,
        pinned_lengths,
        row_keep_counts,
        thresholds,
        kept_ordinal_rows,
        WIDTH=width,
        KEEP_CAPACITY=keep_capacity,
        SELECTION_ROWS=selection_rows_per_request,
        BLOCK=256,
    )


def pack_move_sources(
    kept_ordinal_rows: torch.Tensor,
    valid_seq_lens: torch.Tensor,
    row_keep_counts: torch.Tensor,
    dense_move_offsets: torch.Tensor,
    dense_move_indices: torch.Tensor,
    *,
    request_count: int,
    decision_rows: int,
    keep_capacity: int,
    move_capacity: int,
    num_kv_heads: int,
) -> None:
    _tri_pack_move_sources_kernel[(request_count, decision_rows)](
        kept_ordinal_rows,
        valid_seq_lens,
        row_keep_counts,
        dense_move_offsets,
        dense_move_indices,
        KEEP_CAPACITY=keep_capacity,
        DECISION_ROWS=decision_rows,
        MOVE_CAPACITY=move_capacity,
        NUM_KV_HEADS=num_kv_heads,
        DENSE_TOTAL=int(dense_move_indices.shape[-1]),
        BLOCK=256,
    )
