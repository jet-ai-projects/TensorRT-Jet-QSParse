# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-block key summaries for the two-level block ranking (``ranking="cen16"``).

Every 128-key block of every attention layer keeps, per KV head, the eight 16-key sub-centroids of its
dequantised NVFP4 keys, NVFP4-PACKED like the keys themselves: one 8-row "page" per (slot, KV head) in the K-page
layout at 8 rows -- E2M1 codes ``[8, D/2]``, then E4M3 block scales ``[8, D/16]`` (row-major), then fp32 global
scales ``[8]`` -- ``summary_bytes_per_block`` = ``num_kv_heads * 8 * jqs_row_bytes(D)`` bytes per block, i.e.
``summary_bytes_per_token`` = 9.25 B per token and KV head at D = 256 (4.75 B at D = 128) next to the 148 B (76 B)
packed K row. An offline ranking study found that ranking blocks by
max over these sub-centroids of ``q . c`` recovers the exact selection as well as a scan of every 4th key, at 1/16
of the K traffic; packing the summaries cuts their traffic and storage another 3.5x over f16 rows.

The summaries live in the pool's summary buffer (``JQSPool.summ``: uint8 ``[slots, KV, summary_page_bytes(D)]``,
indexed by the same slot ids as the K/V pages). ``JQS_SUMMARY_ROLE`` is the V2 data role for registering it as an
extra buffer next to the K/V pages of the layer, so that allocation, reuse and prefix sharing follow the K/V
lifecycle; the TensorRT-LLM integration serves ``ranking="exact"`` only and registers no such buffer. The caller
(re)computes the summaries from the pool right after every store: the chunk's blocks of each context request at
prefill, the current block of each generation row at decode (``jqs_summarize``). The means are accumulated in
float64 (the f32 dequantised keys summed exactly) and rounded once to f32 before the pack, so the stored bytes
equal ``quant.nvfp4_pack_reference`` of the float64 means cast to f32; a group with no valid key packs a zero row.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole

from .kernels import _RCP_2688, _RCP_6, JQSPool, _e2m1_f16, _e4m3_f32, _pack_rows, _scale16, _sf_off
from .params import JQS_BLOCK, jqs_row_bytes

#: sub-centroids per 128-key block (16 keys each)
SUMMARY_ROWS = 8
#: the V2 buffer role of the summaries (bytes per block = num_kv_heads * SUMMARY_ROWS * jqs_row_bytes(head_dim))
JQS_SUMMARY_ROLE = DataRole("jqs_summary")


def summary_row_bytes(head_dim: int) -> int:
    """Bytes of one packed summary row (the packed K row: codes D/2 + E4M3 scales D/16 + fp32 global scale)."""
    return jqs_row_bytes(head_dim)


def summary_page_bytes(head_dim: int) -> int:
    """Bytes of one (slot, KV head) summary page: ``SUMMARY_ROWS`` packed rows."""
    return SUMMARY_ROWS * summary_row_bytes(head_dim)


def summary_bytes_per_block(num_kv_heads: int, head_dim: int) -> int:
    """Bytes of summary per 128-key block over all KV heads (the V2 ``BufferConfig.size``)."""
    return num_kv_heads * summary_page_bytes(head_dim)


def summary_bytes_per_token(head_dim: int) -> float:
    """Bytes of summary per token and KV head (a block's page amortised over its 128 keys; 9.25 at D = 256)."""
    return summary_page_bytes(head_dim) / JQS_BLOCK


@triton.jit
def _jqs_summarize_kernel(
    pool_u8, pool_f32, summ_u8, summ_f32,
    bt_ptr, req_ptr, len_ptr, first_ptr, last_ptr,
    stride_bt, slot_bytes, stride_summ,
    KV: tl.constexpr, D: tl.constexpr, HEAD_BYTES: tl.constexpr, ROWS: tl.constexpr, PAGE_BYTES: tl.constexpr,
    SFK_CHUNKED: tl.constexpr, RCP_2688: tl.constexpr, RCP_6: tl.constexpr,
):
    """Program ``(t, jj, c * ROWS + grp)``: 16-key group ``grp`` of block ``first[t] + jj`` (when ``<= last[t]``)
    of batch row ``t``, KV head ``c``: the mean of the group's valid keys (``block * 128 + r < len[t]``), f32 sum
    of the f32 keys (the NVFP4 packing of the mean dwarfs the f32 summation error), NVFP4-packed into the group's
    row of the block's summary page. One group per program: a ``[16, D]`` tile (16 KB of f32) stays in registers,
    while one program per block holding the ``[128, D]`` block as f32 (128 KB) spilled to local memory and made
    the launch cost ~0.2 ms whenever any row completed a block -- a per-step tax of 3-14% end to end at B = 16-64
    (0.06 ms with a per-group loop, ~0.01 ms with the groups spread over programs)."""
    t = tl.program_id(0)
    jj = tl.program_id(1)
    cg = tl.program_id(2)
    c = cg // ROWS
    grp = cg % ROWS
    first = tl.load(first_ptr + t)
    last = tl.load(last_ptr + t)
    j = first + jj
    if j <= last:
        req = tl.load(req_ptr + t).to(tl.int64)
        S = tl.load(len_ptr + t)
        slot = tl.load(bt_ptr + req * stride_bt + j).to(tl.int64)
        base_k = slot * slot_bytes + c * HEAD_BYTES
        base = slot * stride_summ + c * PAGE_BYTES
        GROUP: tl.constexpr = 128 // ROWS
        r = grp * GROUP + tl.arange(0, GROUP)
        dcol = tl.arange(0, D // 2)
        scol = tl.arange(0, D // 16)
        kc = tl.load(pool_u8 + base_k + r[:, None] * (D // 2) + dcol[None, :])
        ks = _e4m3_f32(tl.load(pool_u8 + base_k + 128 * (D // 2) + _sf_off(r, D, SFK_CHUNKED)))
        kd = _scale16(_e2m1_f16(kc), ks.to(tl.float16), GROUP, D)
        kg = tl.load(pool_f32 + (base_k + 128 * (D // 2 + D // 16)) // 4 + r)
        k = kd.to(tl.float32) * kg[:, None]  # the dequantised keys: one f32 rounding of the exact product
        valid = (j * 128 + r) < S
        k = tl.where(valid[:, None], k, 0.0)
        cnt = tl.sum(valid.to(tl.float32), axis=0)
        mean = tl.sum(k, axis=0) / tl.maximum(cnt, 1.0)  # [D] f32; no valid key -> a zero row
        codes, sb, sg = _pack_rows(tl.reshape(mean, (1, D)), 1, D, RCP_2688, RCP_6)
        tl.store(summ_u8 + base + grp * (D // 2) + tl.reshape(dcol, (1, D // 2)), codes)
        tl.store(summ_u8 + base + ROWS * (D // 2) + grp * (D // 16) + tl.reshape(scol, (1, D // 16)), sb)
        tl.store(summ_f32 + (base + ROWS * (D // 2 + D // 16)) // 4 + grp + tl.arange(0, 1), sg)


def summary_views(pool: JQSPool):
    """``(u8, f32)`` views of the pool's summary buffer (``[num_slots, KV, page_bytes]`` uint8, and the same bytes
    as float32 for the global scales), after checking its layout."""
    summ = getattr(pool, "summ", None)
    if summ is None:
        raise ValueError("this pool has no block summaries (ranking != 'cen16')")
    kv, d = pool.num_kv_heads, pool.head_dim
    pb = summary_page_bytes(d)
    if summ.dtype != torch.uint8 or summ.dim() != 3 or summ.shape[1:] != (kv, pb):
        raise ValueError(f"summary buffer must be uint8 [slots, {kv}, {pb}], got {summ.dtype} {tuple(summ.shape)}")
    if summ.stride(2) != 1 or summ.stride(1) != pb or summ.stride(0) % 4:
        raise ValueError("summary pages must be contiguous within a slot (and slots 4-byte aligned)")
    return summ, summ.view(torch.float32)


def jqs_summarize(pool: JQSPool, block_table: torch.Tensor, req_idx: torch.Tensor, kv_lens: torch.Tensor,
                  first_block: torch.Tensor, last_block: torch.Tensor, max_touched: int) -> None:
    """Recompute the summaries of blocks ``first_block[t] .. last_block[t]`` (inclusive) of request
    ``req_idx[t]`` for every batch row ``t`` (all int32 ``[T]``; ``kv_lens[t]`` = the request's live keys, which
    bounds the valid rows of its last block). ``max_touched`` is a host-side upper bound of ``last - first + 1``
    over the rows (the grid's second axis; larger values are masked). CUDA-graph safe: no host syncs."""
    summ_u8, summ_f32 = summary_views(pool)
    t = int(req_idx.shape[0])
    if t == 0 or max_touched <= 0:
        return
    kv, d = pool.num_kv_heads, pool.head_dim
    _jqs_summarize_kernel[(t, int(max_touched), kv * SUMMARY_ROWS)](
        pool.u8, pool.f32, summ_u8, summ_f32, block_table, req_idx, kv_lens, first_block, last_block,
        block_table.stride(0), pool.slot_bytes, summ_u8.stride(0),
        KV=kv, D=d, HEAD_BYTES=pool.head_bytes, ROWS=SUMMARY_ROWS, PAGE_BYTES=summary_page_bytes(d),
        SFK_CHUNKED=pool.sfk_chunked, RCP_2688=_RCP_2688, RCP_6=_RCP_6, num_warps=4)


def pack_summary_pages(means: torch.Tensor) -> torch.Tensor:
    """Reference packing (torch): f32 sub-centroids ``[..., SUMMARY_ROWS, D]`` -> summary pages ``[..., page_bytes]``
    uint8 in the kernel's layout (``quant.nvfp4_pack_reference`` row by row)."""
    from . import quant as Q

    codes, sb, sg = Q.nvfp4_pack_reference(means.float())
    lead = means.shape[:-2]
    return torch.cat([codes.reshape(*lead, -1), sb.view(torch.uint8).reshape(*lead, -1),
                      sg.reshape(*lead, SUMMARY_ROWS).contiguous().view(torch.uint8).reshape(*lead, -1)], dim=-1)


def unpack_summary_pages(pages: torch.Tensor, head_dim: int, dtype=torch.float64) -> torch.Tensor:
    """Summary pages ``[..., page_bytes]`` uint8 -> the dequantised sub-centroids ``[..., SUMMARY_ROWS, D]``."""
    from . import quant as Q

    lead = pages.shape[:-1]
    d = head_dim
    cb, sbb = SUMMARY_ROWS * (d // 2), SUMMARY_ROWS * (d // 16)
    codes = pages[..., :cb].reshape(*lead, SUMMARY_ROWS, d // 2)
    sb = pages[..., cb:cb + sbb].reshape(*lead, SUMMARY_ROWS, d // 16).view(torch.float8_e4m3fn)
    sg = pages[..., cb + sbb:].contiguous().view(torch.float32).reshape(*lead, SUMMARY_ROWS)
    return Q.nvfp4_unpack_reference(codes, sb, sg, dtype=dtype)


__all__ = ["JQS_SUMMARY_ROLE", "SUMMARY_ROWS", "jqs_summarize", "pack_summary_pages", "summary_bytes_per_block",
           "summary_bytes_per_token", "summary_page_bytes", "summary_row_bytes", "summary_views",
           "unpack_summary_pages"]
