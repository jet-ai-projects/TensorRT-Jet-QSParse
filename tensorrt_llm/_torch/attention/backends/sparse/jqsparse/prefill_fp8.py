# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse ``prefill="fp8"``: FP8 prefill attention over a TRANSIENT FP8 KV arena; decode reads the NVFP4 pool.

Two modes (``prefill_fp8_mode``). ``"dual"``, the mode the TensorRT-LLM integration serves (it lowers
``prefill="fp8"`` to it): every row of the step is packed into the NVFP4 pool directly from bf16 -- the very
``jqs_store_kv`` call of ``prefill="fmha"`` -- and step 3 below never runs: the FP8 arena serves only the prefill
attention, and the decode cache is byte-identical to the fmha path's for the same K/V. ``"convert"`` (the default of
``JQSparseParams`` and of ``JQSPrefillArena``; not served by the integration): the FP8-served context rows go to the
arena only and are converted into the NVFP4 pool at the end of each request's prefill (step 3). The device memory is
the same in both modes (the arena reservation; NVFP4 pages are allocated per chunk); ``convert`` vs ``dual`` isolates
the double rounding bf16 -> e4m3 -> NVFP4 of the decode cache.

Data path of one context chunk of a request served in FP8 (``module.py`` drives it per attention layer):

1. ``jqs_fp8_store``: the chunk's post-RoPE K/V rows go to the request's FP8 arena pages (``e4m3(sat(x / s))``).
   The NVFP4 pool receives every row of the step (``"dual"``), or every other row of the step (``"convert"``:
   generation rows, context rows of requests that fall back), packed as today (``kernels.jqs_store_kv``).
   ``jqs_fp8_store`` counts, on the GPU, the elements that saturate (``|x / s| > 448``) or are NaN per layer and
   kind (``JQSPrefillArena.counters``).
2. ``jqs_prefill_attention_fp8``: Q -> e4m3 (``x / s_q``, saturating, counted); the same launch zeroes the rows of
   each attended request's last arena page past its length (``[cached + chunk, page end)``): a recycled page keeps
   its previous owner's rows, and the FP8 attention multiplies P = 0 into every row of the pages it reads, so a stale
   non-finite row would poison the new owner (``0 * NaN``); rows below the length are always the request's own.
   Then the trtllm-gen FP8 context-
   attention (FlashInfer entry point, Q e4m3 + paged KV e4m3 -> O bf16) over the FP8-served requests of the step:
   each attends its FP8 prefix + its chunk through its arena page table (``bmm1_scale = sm_scale * s_q * s_k``,
   ``bmm2_scale = s_v``), written straight into the layer's output rows. One call per SEGMENT: a run of contiguous
   FP8-served requests, or a window of one long chunk, of at most ``FP8_Q_ROWS`` query rows -- the FP8 Q buffer is
   bounded (below the FMHA path's own Q-hat window + expansion scratch, which the KV-cache estimation measures) and
   no row is gathered or scattered.
3. ``jqs_fp8_convert`` (``"convert"`` only): in the step of the request's LAST chunk, after
   its rows are stored, every layer converts the request's FP8 rows ``[0, len)`` into its NVFP4 pool pages:
   ``kernels._pack_rows`` (the packer's math, bit for bit) applied to ``fp32(e4m3) * s`` -- with power-of-two scales
   that is exactly the packer's NVFP4 of the FP8-dequantized rows. The arena pages are released after the step
   (``JQSPoolMixin.update_context_resources``), so decode reads the NVFP4 pool exactly as today, and a request is
   never decoded before all of its layers are converted (its first decode step is a later forward on the same
   stream).

Arena (``JQSPrefillArena``): per local attention layer one e4m3 tensor ``[P, 2, KV, 128, D]`` (page = 128 tokens,
K then V, HND: the trtllm-gen paged layout); one page id covers the same 128 tokens in every layer. Pages are handed
out by the scheduler path (``JQSPoolMixin.resize_context``) when a context chunk is admitted:

* first chunk: pages for the chunk, or the request runs today's FMHA prefill for its whole prefill (``fallback``);
* later chunk: the arena grows to cover it, or the request is DEMOTED: this step converts its FP8 prefix into the
  pool first (``dual``: nothing to convert, the pool holds every row) and the request continues on the FMHA path (no
  replay, no half-converted cache);
* a chunk that leaves exactly ONE prompt token ends the request's FP8 prefill with its step (``convert``: its rows
  are converted then; the engine may run a 1-token final chunk as a decode row under a CUDA graph, which reads the
  NVFP4 pool); the 1-token chunk then runs on the fallback path; a 1-token prompt never uses the arena;
* dummy / warm-up requests and requests whose prefix is already cached (block reuse) never use the arena;
* lifecycle: the pages are released when the request's prefill ends (``after_step``), when its KV cache is freed
  (``release``: finish, cancel, recompute pause -- the destructive eviction -- and a dropped context allocation);
  a SUSPENDED request (the V2 scheduler's eviction ``_try_evict_for_gen``, the pool rebalance) keeps them: V2
  suspension keeps the request's KV ("evict buffers from GPU, but don't drop them") and the request resumes its
  prefill at the same position, attending its FP8 prefix (``on_suspend`` only counts it); a context allocation
  reverted after admission undoes the chunk's step state (``revert_chunk``).

Observability: ``JQSPrefillArena.report`` prints one greppable ``JQS_FP8_SUMMARY`` line -- requests prefilled in FP8,
converted / released, fallbacks (by reason), demotions, suspensions, FP8 tokens, peak arena pages / capacity, the
saturated and NaN element counts per kind (q / k / v) with the worst layer -- at shutdown and every
``JQS_FP8_SUMMARY_EVERY`` seconds (default 120, 0 = off) when the counters changed.

The arena is real pool memory: ``cache_manager`` carves it out of the KV-cache byte quota before the V2 manager maps
its pool (``max_gpu_total_bytes``), sized ``prefill_fp8_tokens`` (default ``max_seq_len + max_num_tokens``: one
maximal prompt mid-prefill plus one step of chunks -- the FCFS chunked scheduler carries at most one request's
prefix into a step -- plus page-rounding slack for the step's short prompts). Pipeline parallelism is refused
(``llm_args`` and the manager): the PP executor orders a chunk's ``after_step`` after the next chunk's admission and
only PP rank 0 schedules.
"""

from __future__ import annotations

import atexit
import json
import math
import os
import time
import weakref
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

from tensorrt_llm.logger import logger

from .kernels import _PACK_ROWS, _RCP_2688, _RCP_6, JQSPool, _fmha_workspace, _pack_rows, _sf_off
from .params import JQS_BLOCK, JQS_FP8_MODES

E4M3 = torch.float8_e4m3fn
E4M3_MAX = 448.0
#: page-rounding slack of the default arena: pages for up to this many short context requests in one step
ARENA_SLACK_REQUESTS = 128
#: individual fallback / demotion events logged before switching to one line per 100
_LOG_EVENTS = 32
#: query rows per trtllm-gen FP8 call (a segment): bounds the FP8 Q buffer like the FMHA path's 32K-row windows
FP8_Q_ROWS = 32768
#: rows zeroed per sub-tile by the store's tail programs
_ZERO_ROWS = 32
#: per-layer device counters: saturated q, k, v elements, then NaN q, k, v elements
COUNTER_NAMES = ("sat_q", "sat_k", "sat_v", "nan_q", "nan_k", "nan_v")
_KINDS = ("q", "k", "v")


# --------------------------------------------------------------------------------------------
# kernels
# --------------------------------------------------------------------------------------------
@triton.jit
def _sat_e4m3(y):
    """Saturating RNE cast to e4m3, returned as its byte (|y| > 448 -> +-448; NaN stays NaN: the comparisons are
    false for NaN)."""
    y = tl.where(y > 448.0, 448.0, y)
    y = tl.where(y < -448.0, -448.0, y)
    return y.to(tl.float8e4nv).to(tl.uint8, bitcast=True)


@triton.jit
def _count_fp8(y, cnt_ptr, sat_slot, nan_slot):
    """Add the saturating (``|y| > 448``, +-inf included) and NaN elements of ``y`` to the layer's counters."""
    nsat = tl.sum(tl.sum((tl.abs(y) > 448.0).to(tl.int32), axis=1), axis=0)
    nnan = tl.sum(tl.sum((y != y).to(tl.int32), axis=1), axis=0)
    tl.atomic_add(cnt_ptr + sat_slot, nsat.to(tl.int64), mask=nsat > 0)
    tl.atomic_add(cnt_ptr + nan_slot, nnan.to(tl.int64), mask=nnan > 0)


# The per-step integers (row counts, the arena page-table width, the first row) are not specialised: Triton would
# otherwise recompile a kernel the first time a value changes divisibility by 16 (e.g. the warm-up request's 4-page
# table vs a 32K prompt's 256 pages: ~0.1 s inside that request's TTFT).
@triton.jit(do_not_specialize=["N", "stride_fbt"])
def _jqs_fp8_store_kernel(
    k_ptr,  # [N, KV, D] (row / head strides free, unit stride over D)
    v_ptr,
    arena_ptr,  # [P, 2, KV, 128, D] e4m3 bytes (uint8 view)
    fbt_ptr,  # [R, max_pages] int32 arena page ids, row = context request index
    fon_ptr,  # [R] int32 1 = the request's rows go to the arena
    req_ptr,  # [N] int32 batch request index of the row
    pos_ptr,  # [N] int64 logical position
    cnt_ptr,  # [6] int64 the layer's counters (COUNT)
    N,
    stride_k_n,
    stride_k_h,
    stride_v_n,
    stride_v_h,
    stride_fbt,
    inv_sk,
    inv_sv,
    KV: tl.constexpr,
    D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    COUNT: tl.constexpr,
):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    role = tl.program_id(2)  # 0 = K, 1 = V
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = rows < N
    req = tl.load(req_ptr + rows, mask=rm, other=0)
    on = tl.load(fon_ptr + req, mask=rm, other=0)
    rm = rm & (on != 0)
    pos = tl.load(pos_ptr + rows, mask=rm, other=0).to(tl.int64)
    page = tl.load(fbt_ptr + req.to(tl.int64) * stride_fbt + pos // 128, mask=rm, other=0).to(tl.int64)
    r64 = rows.to(tl.int64)
    d = tl.arange(0, D)
    if role == 0:
        x = tl.load(k_ptr + r64[:, None] * stride_k_n + h * stride_k_h + d[None, :], mask=rm[:, None], other=0.0)
        y = x.to(tl.float32) * inv_sk
    else:
        x = tl.load(v_ptr + r64[:, None] * stride_v_n + h * stride_v_h + d[None, :], mask=rm[:, None], other=0.0)
        y = x.to(tl.float32) * inv_sv
    dst = ((page * 2 + role) * KV + h) * (128 * D) + (pos % 128) * D
    tl.store(arena_ptr + dst[:, None] + d[None, :], _sat_e4m3(y), mask=rm[:, None])
    if COUNT:
        _count_fp8(y, cnt_ptr, 1 + role, 4 + role)


@triton.jit(do_not_specialize=["N", "NBLK", "row0", "stride_tbt"])
def _jqs_q_fp8_kernel(
    x_ptr,  # [N_src, H, D] (row / head strides free, unit stride over D)
    src_ptr,  # [N] int64 source row of output row i (GATHER), unused otherwise
    out_ptr,  # [N, H, D] e4m3 bytes (uint8), contiguous
    cnt_ptr,  # [6] int64 the layer's counters (COUNT)
    arena_ptr,  # [P, 2, KV, 128, D] e4m3 bytes (uint8 view) (ZERO_TAIL)
    tbt_ptr,  # [R, max_pages] int32 arena page table of the attended requests (ZERO_TAIL)
    tend_ptr,  # [R] int32 their lengths (0 = not attended) (ZERO_TAIL)
    N,
    NBLK,  # cast programs (cdiv(N, BLOCK_R)); programs >= NBLK zero the last-page tail of request pid - NBLK
    row0,
    stride_x_n,
    stride_x_h,
    stride_tbt,
    inv_s,
    H: tl.constexpr,
    D: tl.constexpr,
    KV: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_Z: tl.constexpr,
    GATHER: tl.constexpr,
    COUNT: tl.constexpr,
    ZERO_TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    if pid < NBLK:
        rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
        rm = rows < N
        if GATHER:
            src = tl.load(src_ptr + rows, mask=rm, other=0).to(tl.int64)
        else:
            src = rows.to(tl.int64) + row0
        x = tl.load(x_ptr + src[:, None] * stride_x_n + h * stride_x_h + d[None, :], mask=rm[:, None], other=0.0)
        y = x.to(tl.float32) * inv_s
        tl.store(out_ptr + (rows.to(tl.int64) * H + h)[:, None] * D + d[None, :], _sat_e4m3(y), mask=rm[:, None])
        if COUNT:
            _count_fp8(y, cnt_ptr, 0, 3)
    else:
        if ZERO_TAIL:
            # rows [end, page end) of the request's last arena page, K and V of every KV head (spread over the H
            # programs of this request): the attention reads whole pages and multiplies P = 0 into every row
            r = pid - NBLK
            end = tl.load(tend_ptr + r).to(tl.int64)
            t0 = end % 128
            if t0 != 0:
                page = tl.load(tbt_ptr + r.to(tl.int64) * stride_tbt + (end - 1) // 128).to(tl.int64)
                for t in range(h, 2 * KV, H):
                    base = ((page * 2 + t // KV) * KV + t % KV) * (128 * D)
                    for s in tl.static_range(128 // BLOCK_Z):
                        rr = s * BLOCK_Z + tl.arange(0, BLOCK_Z)
                        tl.store(arena_ptr + base + rr.to(tl.int64)[:, None] * D + d[None, :],
                                 tl.zeros((BLOCK_Z, D), dtype=tl.uint8), mask=(rr >= t0)[:, None])


@triton.jit
def _jqs_fp8_to_nvfp4_kernel(
    arena_ptr,  # [P, 2, KV, 128, D] e4m3 bytes (uint8 view)
    pool_u8,
    pool_f32,
    bt_ptr,  # [num_reqs, max_blocks] int32 NVFP4 slot ids (the pool's block table)
    wreq_ptr,  # [W] int32 block-table row of work page w
    wpage_ptr,  # [W] int32 arena page
    wj_ptr,  # [W] int32 page index within the request
    wn_ptr,  # [W] int32 rows of the request to convert ([0, n))
    stride_bt,
    slot_bytes,
    s_k,
    s_v,
    KV: tl.constexpr,
    D: tl.constexpr,
    HEAD_BYTES: tl.constexpr,
    PAGE_BYTES: tl.constexpr,
    BLOCK_R: tl.constexpr,
    RCP_2688: tl.constexpr,
    RCP_6: tl.constexpr,
    SFK_CHUNKED: tl.constexpr = False,
):
    """FP8 arena page -> NVFP4 pool page: ``kernels._pack_rows(fp32(e4m3) * s)`` stored exactly as
    ``_jqs_pack_store_kernel`` stores a packed row (rows ``>= n`` of the request untouched)."""
    SUBS: tl.constexpr = 128 // BLOCK_R
    w = tl.program_id(0) // SUBS
    sub = tl.program_id(0) % SUBS
    h = tl.program_id(1)
    role = tl.program_id(2)
    req = tl.load(wreq_ptr + w).to(tl.int64)
    apage = tl.load(wpage_ptr + w).to(tl.int64)
    j = tl.load(wj_ptr + w)
    n = tl.load(wn_ptr + w)
    row = sub * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = (j * 128 + row) < n
    d = tl.arange(0, D)
    src = ((apage * 2 + role) * KV + h) * (128 * D) + row.to(tl.int64) * D
    x = tl.load(arena_ptr + src[:, None] + d[None, :], mask=rm[:, None], other=0)
    x = x.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    if role == 0:
        x = x * s_k
    else:
        x = x * s_v
    codes, sb, sg = _pack_rows(x, BLOCK_R, D, RCP_2688, RCP_6)
    slot = tl.load(bt_ptr + req * stride_bt + j).to(tl.int64)
    base = slot * slot_bytes + role * PAGE_BYTES + h * HEAD_BYTES
    tl.store(pool_u8 + (base + row * (D // 2))[:, None] + tl.arange(0, D // 2)[None, :], codes, mask=rm[:, None])
    if SFK_CHUNKED:
        sf = tl.where(role == 0, _sf_off(row, D, True), _sf_off(row, D, False))
    else:
        sf = _sf_off(row, D, False)
    tl.store(pool_u8 + (base + 128 * (D // 2))[:, None] + sf, sb, mask=rm[:, None])
    tl.store(pool_f32 + (base + 128 * (D // 2 + D // 16)) // 4 + row, sg, mask=rm)


# --------------------------------------------------------------------------------------------
# scales
# --------------------------------------------------------------------------------------------
def _is_pow2(x: float) -> bool:
    return x > 0.0 and math.isfinite(x) and math.frexp(x)[0] == 0.5


def load_fp8_scales(path: Optional[str], attention_layer_ids: Sequence[int]) -> Dict[int, Tuple[float, float, float]]:
    """``{layer_id: (s_q, s_k, s_v)}`` for every attention layer. ``path`` = JSON ``{"q": [...], "k": [...], "v":
    [...]}`` with one entry per attention layer in layer order (the budget table's row order); ``None`` = unit scales.
    Scales must be powers of two (the FP8 -> NVFP4 conversion then equals the packer's NVFP4 of the FP8-dequantized
    rows bit for bit, and the scale multiply is exact)."""
    layers = sorted(int(i) for i in attention_layer_ids)
    if path is None:
        return {i: (1.0, 1.0, 1.0) for i in layers}
    with open(path) as f:
        data = json.load(f)
    out = {}
    for role in ("q", "k", "v"):
        vals = data.get(role)
        if vals is None or len(vals) != len(layers):
            raise ValueError(f"Jet-QSparse prefill_fp8_scales {path}: '{role}' needs {len(layers)} entries (one per "
                             f"attention layer {layers[:8]}...), got {None if vals is None else len(vals)}")
        bad = [x for x in vals if not _is_pow2(float(x))]
        if bad:
            raise ValueError(f"Jet-QSparse prefill_fp8_scales {path}: '{role}' scales must be powers of two, "
                             f"got {bad[:4]}")
    for o, i in enumerate(layers):
        out[i] = (float(data["q"][o]), float(data["k"][o]), float(data["v"][o]))
    return out


def pow2_scale_for(amax: float) -> float:
    """The audit's target-zone rule: the power-of-two scale ``s`` with ``amax / s`` in ``(112, 224]`` (one binade of
    headroom below e4m3's 448); 1.0 for an all-zero tensor."""
    if not amax > 0.0:
        return 1.0
    return 2.0 ** math.ceil(math.log2(amax / 224.0))


# --------------------------------------------------------------------------------------------
# arena
# --------------------------------------------------------------------------------------------
@dataclass
class _ReqState:
    mode: str  # "fp8" | "fallback"
    pages: List[int] = field(default_factory=list)
    written: int = 0  # FP8 rows [0, written) are in the arena (all layers) after the executed steps
    stored: int = 0  # high-water mark of the rows the planned FP8 stores write ([0, stored) by the latest plan)
    step_start: int = 0  # the scheduled chunk [step_start, step_end)
    step_end: int = 0
    step_finish: bool = False  # convert [0, step_end) at the end of this step's store, release after it
    step_demote: bool = False  # convert [0, step_start) before this step, run the chunk on the FMHA path
    reason: str = ""


def default_arena_tokens(max_seq_len: int, max_num_tokens: int) -> int:
    return int(max_seq_len) + int(max_num_tokens)


def arena_pages_for(tokens: int, max_batch_size: int) -> int:
    """Pages of an arena that holds ``tokens`` tokens of in-flight prompts plus page-rounding slack for the short
    context requests of one step."""
    return -(-int(tokens) // JQS_BLOCK) + min(int(max_batch_size), ARENA_SLACK_REQUESTS)


def _exit_report(ref) -> None:
    arena = ref()
    if arena is not None:
        arena.final_report("exit")


class JQSPrefillArena:
    """The transient FP8 KV arena of ``prefill="fp8"`` (one e4m3 ``[P, 2, KV, 128, D]`` tensor per local attention
    layer), its host-side page allocator / per-request state, the per-layer saturation / NaN counters and the
    ``JQS_FP8_SUMMARY`` report."""

    def __init__(self, layers: Dict[int, Tuple[int, int]], num_pages: int, device, scales: Dict[int, tuple],
                 *, reserved_bytes: int = 0, mode: str = "convert", report_every: Optional[float] = None):
        if num_pages <= 0:
            raise ValueError(f"Jet-QSparse FP8 arena needs at least one page, got {num_pages}")
        if mode not in JQS_FP8_MODES:
            raise ValueError(f"Jet-QSparse FP8 arena mode must be one of {JQS_FP8_MODES}, got {mode!r}")
        self.mode = mode
        self.num_pages = int(num_pages)
        self.bufs: Dict[int, torch.Tensor] = {}
        for lid, (kv, d) in sorted(layers.items()):
            # zeroed once; afterwards every FP8 store zeroes its requests' last-page tails, and rows below a
            # request's length are always its own, so the attention never reads a previous owner's rows
            raw = torch.zeros(self.num_pages * 2 * kv * JQS_BLOCK * d, dtype=torch.uint8, device=device)
            self.bufs[lid] = raw.view(E4M3).view(self.num_pages, 2, kv, JQS_BLOCK, d)
        self._geom = {lid: (kv, d) for lid, (kv, d) in layers.items()}
        self._ord = {lid: o for o, lid in enumerate(sorted(self.bufs))}
        self.counters = torch.zeros((max(len(self.bufs), 1), len(COUNTER_NAMES)), dtype=torch.int64, device=device)
        self._scales = {lid: scales.get(lid, (1.0, 1.0, 1.0)) for lid in self.bufs}
        self._free: List[int] = list(range(self.num_pages - 1, -1, -1))  # pop() hands out low ids first
        self._req: Dict[int, _ReqState] = {}
        self.reserved_bytes = int(reserved_bytes)
        self.stats = dict(fp8=0, fallback=0, demoted=0, converted=0, released=0, aborted=0, suspended=0, rewound=0,
                          errors=0, fp8_tokens=0, peak_pages=0, events=0)
        self.fallback_reasons: Dict[str, int] = {}
        every = os.environ.get("JQS_FP8_SUMMARY_EVERY", "120") if report_every is None else report_every
        self._report_every = float(every or 0)
        self._last_report = time.monotonic()
        self._reported_sig = None
        self._final = False
        atexit.register(_exit_report, weakref.ref(self))

    # ---------------------------------------------------------------- geometry --
    @property
    def nbytes(self) -> int:
        return sum(b.numel() for b in self.bufs.values())

    @property
    def bytes_per_token(self) -> int:
        return sum(b.shape[2] * b.shape[4] * 2 for b in self.bufs.values())

    @property
    def free_pages(self) -> int:
        return len(self._free)

    def layer(self, layer_idx: int) -> torch.Tensor:
        return self.bufs[layer_idx]

    def scales(self, layer_idx: int) -> Tuple[float, float, float]:
        return self._scales[layer_idx]

    def counter_row(self, layer_idx: int) -> torch.Tensor:
        """The layer's ``[6]`` int64 device counters (``COUNTER_NAMES``) the store / Q-cast kernels add to."""
        return self.counters[self._ord[layer_idx]]

    def view(self, request_id: int) -> Optional[_ReqState]:
        return self._req.get(int(request_id))

    # ---------------------------------------------------------------- allocator --
    def _grow(self, st: _ReqState, pages_needed: int) -> bool:
        k = pages_needed - len(st.pages)
        if k <= 0:
            return True
        if k > len(self._free):
            return False
        st.pages.extend(self._free[-k:][::-1])
        del self._free[-k:]
        used = self.num_pages - len(self._free)
        if used > self.stats["peak_pages"]:
            self.stats["peak_pages"] = used
        return True

    def _release_pages(self, st: _ReqState) -> None:
        if st.pages:
            self._free.extend(reversed(st.pages))
            st.pages = []

    def _event(self, msg: str) -> None:
        self.stats["events"] += 1
        n = self.stats["events"]
        if n <= _LOG_EVENTS or n % 100 == 0:
            logger.info(f"Jet-QSparse prefill='fp8': {msg} [{self.summary()}]")

    def summary(self) -> str:
        reasons = ", ".join(f"{k}: {v}" for k, v in sorted(self.fallback_reasons.items()))
        done = self.stats["converted"] if self.mode == "convert" else self.stats["released"]
        return (f"arena {self.num_pages} pages ({self.nbytes / 2**30:.2f} GiB, mode {self.mode}), {self.free_pages} "
                f"free, peak {self.stats['peak_pages']}; requests fp8={self.stats['fp8']} fallback="
                f"{self.stats['fallback']}{' (' + reasons + ')' if reasons else ''} demoted={self.stats['demoted']} "
                f"{'converted' if self.mode == 'convert' else 'released'}={done}")

    # ---------------------------------------------------------------- scheduler / executor hooks --
    def on_context_chunk(self, req, num_tokens: int) -> None:
        """The scheduler admitted a context chunk of ``req`` (its NVFP4 pages are allocated): decide how THIS chunk
        is served and grow the request's arena pages to cover it."""
        rid = int(req.py_request_id)
        p = int(req.context_current_position)
        rem = int(req.context_remaining_length)
        c = max(0, min(int(num_tokens), rem))
        end, rem_after = p + c, rem - c
        st = self._req.get(rid)
        if st is None:
            reason = ""
            if getattr(req, "is_dummy_request", False) or getattr(req, "is_attention_dp_dummy", False):
                reason = "dummy"
            elif p != 0:
                reason = "prefix already cached"
            elif rem_after == 0 and c <= 1:
                reason = "1-token prompt (decode path)"
            if not reason:
                st = _ReqState(mode="fp8")
                if not self._grow(st, -(-end // JQS_BLOCK)):
                    reason = "arena full"
            if reason:
                st = _ReqState(mode="fallback", reason=reason)
                self._req[rid] = st
                if reason != "dummy":
                    self.stats["fallback"] += 1
                    self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
                    self._event(f"request {rid} ({rem} prompt tokens) runs the FMHA prefill: {reason}")
                return
            self._req[rid] = st
            self.stats["fp8"] += 1
        if st.mode != "fp8":
            return
        if p < st.written or p < st.stored:
            # the request's context position moved back while it kept its arena pages (its KV was rewound): FP8
            # rows [0, p) are still its own, the rows past p are rewritten by the coming chunks
            self.stats["rewound"] += 1
            self._event(f"request {rid} rewound to position {p} (FP8 rows written up to {st.written})")
            st.written = min(st.written, p)
            st.stored = min(st.stored, p)
        st.step_start, st.step_end = p, end
        if not self._grow(st, -(-end // JQS_BLOCK)):
            st.step_demote, st.step_finish = True, False
            self._event(f"request {rid} demoted at position {p}: the arena cannot hold its next chunk ({c} tokens); "
                        + ("its FP8 prefix is converted to NVFP4 and " if self.mode == "convert" else "")
                        + "the rest of its prefill runs the FMHA path")
            return
        st.step_demote = False
        # a 1-token remainder may run as a decode row (CUDA-graph promotion), which reads the NVFP4 pool: convert now
        st.step_finish = rem_after <= 1

    def after_step(self, req) -> None:
        """The step that ran ``req``'s context chunk has been enqueued (``update_context_resources``; the request's
        context position has moved): release the pages of a converted / demoted / finished request; forget finished
        ones."""
        rid = int(req.py_request_id)
        st = self._req.get(rid)
        if st is None:
            return
        done = int(req.context_remaining_length) == 0
        if st.mode == "fp8":
            if not st.step_demote:
                # the chunk ran: its rows up to the request's actual position (a chunk shrunk after admission ends
                # early); a step whose plan did not store them in FP8 leaves ``stored`` behind ``written``, which the
                # next plan detects (it then converts only the FP8-stored rows)
                pos = int(getattr(req, "context_current_position", st.step_end))
                new = max(st.step_start, min(st.step_end, pos))
                self.stats["fp8_tokens"] += new - st.step_start
                st.written = new
            if st.step_finish or st.step_demote or done:
                if done and not (st.step_finish or st.step_demote) and self.mode == "convert":
                    self.stats["errors"] += 1
                    logger.error(f"Jet-QSparse prefill='fp8': request {rid} ended its prefill without its FP8 -> "
                                 f"NVFP4 conversion ({st.written} FP8 rows)")
                self._release_pages(st)
                if st.step_demote:
                    self.stats["demoted"] += 1
                elif self.mode == "convert":
                    self.stats["converted"] += 1
                else:
                    self.stats["released"] += 1
                st.mode = "fallback"
                st.step_finish = st.step_demote = False
        if done:
            self._req.pop(rid, None)

    def on_suspend(self, req) -> None:
        """The scheduler suspends the request's KV cache (eviction, pool rebalance). V2 suspension keeps the KV --
        the pages may migrate to a lower tier but are not dropped -- and the request resumes its prefill at the same
        position, so its FP8 prefix stays in the arena (counted only)."""
        st = self._req.get(int(req.py_request_id))
        if st is not None and st.mode == "fp8":
            self.stats["suspended"] += 1

    def revert_chunk(self, req) -> None:
        """The context allocation of the admitted chunk was reverted (the chunk does not run this step): forget the
        chunk's step state; the pages stay for its next admission."""
        st = self._req.get(int(req.py_request_id))
        if st is not None and st.mode == "fp8":
            st.step_start = st.step_end = st.written
            st.stored = st.written
            st.step_finish = st.step_demote = False

    def release(self, request_id: int) -> None:
        """The request's KV cache is freed (finished, cancelled, recompute-paused, dropped): drop its pages and
        state."""
        st = self._req.pop(int(request_id), None)
        if st is not None:
            if st.mode == "fp8":
                self.stats["aborted"] += 1
            self._release_pages(st)

    # ---------------------------------------------------------------- report --
    def _signature(self) -> tuple:
        s = self.stats
        return (s["fp8"], s["fallback"], s["demoted"], s["converted"], s["released"], s["aborted"], s["suspended"],
                s["rewound"], s["errors"], s["fp8_tokens"])

    def report(self, when: str) -> str:
        """Print (and return) the ``JQS_FP8_SUMMARY`` line. Reads the device counters (a device sync)."""
        s = self.stats
        try:
            if self.counters.is_cuda:
                torch.cuda.synchronize(self.counters.device)
            cnt = self.counters.tolist()
        except Exception:  # noqa: BLE001 - CUDA context gone (interpreter exit): host counters only
            cnt = None
        ids = sorted(self._ord, key=self._ord.get)
        parts = []
        if cnt is None:
            parts.append("counters=unavailable")
        else:
            for c, name in enumerate(COUNTER_NAMES):
                col = [row[c] for row in cnt[:len(ids)]]
                tot = int(sum(col))
                parts.append(f"{name}={tot}")
            for c, kind in enumerate(_KINDS):
                col = [row[c] for row in cnt[:len(ids)]]
                if col and max(col) > 0:
                    o = max(range(len(col)), key=col.__getitem__)
                    parts.append(f"worst_sat_{kind}=L{ids[o]}:{int(col[o])}")
                else:
                    parts.append(f"worst_sat_{kind}=-")
            kv_el = s["fp8_tokens"] * sum(kv * d for kv, d in self._geom.values())
            for c, kind in ((1, "k"), (2, "v")):
                tot = sum(row[c] for row in cnt[:len(ids)])
                parts.append(f"sat_frac_{kind}={tot / kv_el if kv_el else 0.0:.3e}")
        reasons = json.dumps(self.fallback_reasons, sort_keys=True).replace(" ", "")
        used = self.num_pages - len(self._free)
        line = (f"[jqsparse] JQS_FP8_SUMMARY when={when} mode={self.mode} pid={os.getpid()} requests_fp8={s['fp8']} "
                f"converted={s['converted']} released={s['released']} fallback={s['fallback']} "
                f"fallback_reasons={reasons} demoted={s['demoted']} aborted={s['aborted']} suspended={s['suspended']} "
                f"rewound={s['rewound']} errors={s['errors']} fp8_tokens={s['fp8_tokens']} in_flight={len(self._req)} "
                f"pages_used={used} peak_pages={s['peak_pages']} capacity_pages={self.num_pages} "
                f"peak_frac={s['peak_pages'] / self.num_pages:.3f} arena_gib={self.nbytes / 2**30:.3f} "
                + " ".join(parts))
        print(line, flush=True)
        self._reported_sig = self._signature()
        return line

    def maybe_report(self) -> None:
        """Every ``JQS_FP8_SUMMARY_EVERY`` seconds (from the scheduler hooks), when the counters changed."""
        if self._report_every <= 0 or self._final:
            return
        now = time.monotonic()
        if now - self._last_report < self._report_every:
            return
        self._last_report = now
        if self._signature() != self._reported_sig:
            self.report("periodic")

    def final_report(self, when: str = "shutdown") -> None:
        if self._final:
            return
        self._final = True
        try:
            self.report(when)
        except Exception as e:  # noqa: BLE001 - never fail a shutdown on a report
            print(f"[jqsparse] JQS_FP8_SUMMARY when={when} failed: {e!r}", flush=True)


# --------------------------------------------------------------------------------------------
# per-step plan (built in the metadata's prepare() from the host lengths)
# --------------------------------------------------------------------------------------------
def _rows_of(ids: Sequence[int], cu: Sequence[int], lens: Sequence[int], device):
    """Flat context rows of requests ``ids`` (in order): a ``slice`` when contiguous, else an int64 index tensor."""
    if not ids:
        return slice(0, 0)
    contiguous = all(cu[b] == cu[a] + lens[a] for a, b in zip(ids, ids[1:]))
    if contiguous:
        return slice(cu[ids[0]], cu[ids[-1]] + lens[ids[-1]])
    idx = torch.cat([torch.arange(cu[i], cu[i] + lens[i], dtype=torch.int64) for i in ids])
    return idx.to(device, non_blocking=True)


def _segments(fp8: Sequence[int], cu, lens, cached, q_rows: int) -> List[dict]:
    """The FP8 attention calls of a step: runs of batch-contiguous FP8-served requests of at most ``q_rows`` query
    rows, a chunk longer than ``q_rows`` split into windows of its own (window ``[a, b)`` of the chunk attends keys
    ``[0, cached + b)``: the kernel's bottom-right causal alignment). Each: flat rows ``[r0, r1)``, the requests'
    arena page-table rows ``[b0, b1)``, per entry (query rows, key rows)."""
    segs, cur, prev = [], None, None
    for i in fp8:
        n, c = lens[i], cached[i]
        if cur is not None and (prev != i - 1 or (cur["r1"] - cur["r0"]) + n > q_rows):
            segs.append(cur)
            cur = None
        if n > q_rows:
            a = 0
            while a < n:
                b = min(a + q_rows, n)
                segs.append(dict(r0=cu[i] + a, r1=cu[i] + b, b0=i, b1=i + 1, q=[b - a], kv=[c + b]))
                a = b
        else:
            if cur is None:
                cur = dict(r0=cu[i], r1=cu[i], b0=i, b1=i, q=[], kv=[])
            cur["r1"] += n
            cur["b1"] = i + 1
            cur["q"].append(n)
            cur["kv"].append(c + n)
        prev = i
    if cur is not None:
        segs.append(cur)
    return segs


class JQSFp8Plan:
    """One step's FP8 work: which context requests are served in FP8 (and their arena page tables, lengths, rows and
    attention segments), which fall back to the FMHA prefill (its plan), which pages to convert FP8 -> NVFP4
    (``convert``: finishing requests ``[0, cached + chunk)``; demoted requests their FP8 prefix), and the rows the
    NVFP4 store packs (``convert``: every row but the FP8-served ones; ``dual``: every row)."""

    def __init__(self):
        self.n_fp8 = 0
        self.fp8_ids: List[int] = []
        self.fb_ids: List[int] = []
        self.n_convert = 0
        self.converted: List[Tuple[int, int]] = []
        self.segs: List[dict] = []
        self.dual = False

    @classmethod
    def build(cls, arena: JQSPrefillArena, request_ids: Sequence[int], ctx_lens: Sequence[int],
              ctx_cached: Sequence[int], *, num_tokens: int, device,
              q_rows: int = FP8_Q_ROWS) -> Optional["JQSFp8Plan"]:
        """``None`` when no context request of the step touches the arena (the step is today's FMHA prefill)."""
        from .kernels import JQSFmhaPlan

        nctx = len(ctx_lens)
        lens = [int(x) for x in ctx_lens]
        cached = [int(x) for x in ctx_cached]
        cu = [0] * nctx
        for i in range(1, nctx):
            cu[i] = cu[i - 1] + lens[i - 1]
        nctx_tok = cu[-1] + lens[-1] if nctx else 0
        dual = arena.mode == "dual"
        fp8, fb, demote, finish = [], [], [], []
        for i in range(nctx):
            st = arena.view(int(request_ids[i]))
            if st is None or st.mode != "fp8":
                fb.append(i)
                continue
            total = cached[i] + lens[i]
            # FP8-served iff the arena holds exactly the request's rows [0, cached): every executed chunk stored in
            # FP8 (``written``: after_step; ``stored``: the plans -- == total when this step's plan is built again,
            # e.g. prepare() then on_update_kv_lens()), this chunk admitted (``step_start``) and covered by pages
            ok = (not st.step_demote and st.written == cached[i] and st.stored in (cached[i], total)
                  and st.step_start == cached[i] and len(st.pages) * JQS_BLOCK >= total)
            if not ok and not st.step_demote:
                arena.stats["errors"] += 1
                logger.error(f"Jet-QSparse prefill='fp8': request {request_ids[i]} arena state does not match the "
                             f"step (cached {cached[i]}, chunk {lens[i]}, written {st.written}, stored {st.stored}, "
                             f"scheduled [{st.step_start}, {st.step_end}), {len(st.pages)} pages): demoting it")
                st.step_demote, st.step_finish = True, False
            if st.step_demote:
                fb.append(i)
                if not dual:
                    # the request's rows [0, cached) that the FP8 stores wrote (every planned FP8 chunk: also one
                    # whose after_step has not run yet); rows past them were packed into the pool directly
                    n = min(cached[i], st.stored, len(st.pages) * JQS_BLOCK)
                    if n < min(cached[i], st.stored):
                        logger.error(f"Jet-QSparse prefill='fp8': request {request_ids[i]} lost FP8 rows "
                                     f"[{n}, {min(cached[i], st.stored)}) (arena pages {len(st.pages)})")
                    if n > 0:
                        demote.append((i, n))
                continue
            fp8.append(i)
            st.stored = max(st.stored, total)
            if st.step_finish and not dual:
                finish.append((i, total))
        if not fp8 and not demote:
            return None
        plan = cls()
        plan.dual = dual
        plan.fp8_ids, plan.fb_ids = fp8, fb
        plan.n_fp8 = len(fp8)
        plan.nctx, plan.nctx_tok, plan.num_tokens = nctx, nctx_tok, int(num_tokens)
        maxp = max([-(-(cached[i] + lens[i]) // JQS_BLOCK) for i in fp8] + [1])
        # host -> device in one copy: fbt [nctx, maxp], fon [nctx], fend [nctx], conversion work list, per segment
        # seq_lens / cu_q / cu_kv
        fbt = torch.zeros((nctx, maxp), dtype=torch.int32)
        fon = [0] * nctx
        fend = [0] * nctx
        for i in fp8:
            st = arena.view(int(request_ids[i]))
            npg = -(-(cached[i] + lens[i]) // JQS_BLOCK)
            fbt[i, :npg] = torch.tensor(st.pages[:npg], dtype=torch.int32)
            fon[i] = 1
            fend[i] = cached[i] + lens[i]
        wreq, wpage, wj, wn = [], [], [], []
        for i, n in finish + demote:
            st = arena.view(int(request_ids[i]))
            npg = -(-n // JQS_BLOCK)
            wreq += [i] * npg
            wpage += st.pages[:npg]
            wj += list(range(npg))
            wn += [n] * npg
        plan.n_convert = len(wreq)
        plan.converted = [(i, n) for i, n in finish + demote]
        segs = _segments(fp8, cu, lens, cached, int(q_rows))
        seg_arrays = []
        for sg in segs:
            cu_q, cu_k = [0], [0]
            for a, t in zip(sg["q"], sg["kv"]):
                cu_q.append(cu_q[-1] + a)
                cu_k.append(cu_k[-1] + t)
            seg_arrays += [sg["kv"], cu_q, cu_k]
        # one host -> device copy; every array starts at a 16-byte offset (pointer alignment is part of Triton's
        # specialisation key: an unaligned view would compile a second variant of the kernel that reads it)
        arrays = [fbt.flatten().tolist(), fon, fend, wreq, wpage, wj, wn] + seg_arrays
        flat, offs = [], []
        for arr in arrays:
            offs.append(len(flat))
            flat += arr + [0] * (-len(arr) % 4)
        dev = torch.tensor(flat, dtype=torch.int32).to(device, non_blocking=True)
        w = plan.n_convert
        plan.fbt = dev[offs[0]:offs[0] + nctx * maxp].view(nctx, maxp)
        plan.fon = dev[offs[1]:offs[1] + nctx]
        plan.fend = dev[offs[2]:offs[2] + nctx]
        plan.cv_req, plan.cv_page = dev[offs[3]:offs[3] + w], dev[offs[4]:offs[4] + w]
        plan.cv_j, plan.cv_n = dev[offs[5]:offs[5] + w], dev[offs[6]:offs[6] + w]
        for j, sg in enumerate(segs):
            m = len(sg["q"])
            o_kv, o_q, o_k = offs[7 + 3 * j], offs[8 + 3 * j], offs[9 + 3 * j]
            sg.update(batch=m, max_q=max(sg["q"]), max_kv=max(sg["kv"]), seq_lens=dev[o_kv:o_kv + m],
                      cu_q=dev[o_q:o_q + m + 1], cu_kv=dev[o_k:o_k + m + 1], bt=plan.fbt[sg["b0"]:sg["b1"]])
        plan.segs = segs
        plan.max_q = max([lens[i] for i in fp8] + [0])
        plan.max_kv = max([cached[i] + lens[i] for i in fp8] + [0])
        plan.fp8_rows = _rows_of(fp8, cu, lens, device)
        plan.fp8_tokens = sum(lens[i] for i in fp8)
        # the FMHA prefill of the requests that fall back (today's path, its own plan over the subset)
        plan.fb_plan = plan.fb_req = None
        plan.fb_rows = slice(0, 0)
        if fb:
            plan.fb_plan = JQSFmhaPlan([lens[i] for i in fb], [cached[i] for i in fb], device)
            plan.fb_req = torch.tensor(fb, dtype=torch.int32).to(device, non_blocking=True)
            plan.fb_rows = _rows_of(fb, cu, lens, device)
        # rows the NVFP4 store packs in "convert" mode: the fallback context rows + every generation row ("dual"
        # packs every row of the step, as prefill="fmha" does)
        if dual:
            plan.nvfp4_rows = slice(0, int(num_tokens))
        elif not fb:
            plan.nvfp4_rows = slice(nctx_tok, int(num_tokens))
        else:
            fb_rows = plan.fb_rows
            if isinstance(fb_rows, slice) and fb_rows.stop == nctx_tok:
                plan.nvfp4_rows = slice(fb_rows.start, int(num_tokens))
            else:
                parts = [torch.arange(cu[i], cu[i] + lens[i], dtype=torch.int64) for i in fb]
                parts.append(torch.arange(nctx_tok, int(num_tokens), dtype=torch.int64))
                plan.nvfp4_rows = torch.cat(parts).to(device, non_blocking=True)
        # host copies for the summaries / diagnostics
        plan.host_cached, plan.host_lens, plan.host_cu = cached, lens, cu
        return plan


# --------------------------------------------------------------------------------------------
# host wrappers
# --------------------------------------------------------------------------------------------
def jqs_fp8_store(k: torch.Tensor, v: torch.Tensor, arena_layer: torch.Tensor, fbt: torch.Tensor, fon: torch.Tensor,
                  req_idx: torch.Tensor, positions: torch.Tensor, n_rows: int, *, s_k: float = 1.0,
                  s_v: float = 1.0, counters: Optional[torch.Tensor] = None) -> None:
    """Rows ``[0, n_rows)`` of ``k``/``v [N, KV, D]`` whose request ``req_idx[row]`` has ``fon[req] != 0`` go to the
    arena as ``e4m3(sat(x / s))`` at page ``fbt[req, pos // 128]``, row ``pos % 128``. ``counters`` (the layer's
    ``[6]`` int64 row): saturated / NaN elements are added on the GPU (slots 1-2 / 4-5)."""
    if n_rows <= 0:
        return
    kv, d = k.shape[1], k.shape[2]
    if k.stride(2) != 1 or v.stride(2) != 1:
        raise ValueError("jqs_fp8_store needs a unit stride over head_dim")
    grid = (triton.cdiv(n_rows, _PACK_ROWS), kv, 2)
    _jqs_fp8_store_kernel[grid](
        k, v, arena_layer.view(torch.uint8), fbt, fon, req_idx, positions, counters if counters is not None else fon,
        n_rows, k.stride(0), k.stride(1), v.stride(0), v.stride(1), fbt.stride(0), 1.0 / s_k, 1.0 / s_v, KV=kv, D=d,
        BLOCK_R=_PACK_ROWS, COUNT=counters is not None, num_warps=4)


def jqs_q_to_fp8(q: torch.Tensor, rows, *, s_q: float = 1.0, counters: Optional[torch.Tensor] = None,
                 tails: Optional[tuple] = None) -> torch.Tensor:
    """``e4m3(sat(q[rows] / s_q))`` as a contiguous ``[n, H, D]`` tensor (``rows``: a slice or an index tensor);
    ``counters``: saturated / NaN elements added to slots 0 / 3. ``tails = (arena_layer, page_table [R, P], ends
    [R])``: the same launch zeroes, for every request ``r`` with ``ends[r] % 128 != 0``, the rows ``[ends[r], page
    end)`` of its page ``page_table[r, (ends[r] - 1) // 128]`` (K and V, every KV head) -- the tail of its last
    arena page."""
    h, d = q.shape[1], q.shape[2]
    if isinstance(rows, slice):
        n, row0, src, gather = rows.stop - rows.start, rows.start, q, False
    else:
        n, row0, src, gather = int(rows.numel()), 0, rows, True
    out = torch.empty((n, h, d), dtype=torch.uint8, device=q.device)
    if n == 0 and tails is None:
        return out.view(E4M3)
    if q.stride(2) != 1:
        raise ValueError("jqs_q_to_fp8 needs a unit stride over head_dim")
    nblk = triton.cdiv(n, _PACK_ROWS)
    if tails is not None:
        arena_layer, tbt, tend = tails
        au8, ntail, kv, stride_tbt = arena_layer.view(torch.uint8), int(tbt.shape[0]), int(arena_layer.shape[2]), \
            tbt.stride(0)
        if arena_layer.shape[4] != d:
            raise ValueError(f"arena head_dim {arena_layer.shape[4]} != query head_dim {d}")
    else:
        au8, tbt, tend, ntail, kv, stride_tbt = out, out, out, 0, 1, 0
    if nblk + ntail == 0:
        return out.view(E4M3)
    _jqs_q_fp8_kernel[(nblk + ntail, h)](
        q, src, out, counters if counters is not None else out, au8, tbt, tend, n, nblk, row0, q.stride(0),
        q.stride(1), stride_tbt, 1.0 / s_q, H=h, D=d, KV=kv, BLOCK_R=_PACK_ROWS, BLOCK_Z=_ZERO_ROWS, GATHER=gather,
        COUNT=counters is not None, ZERO_TAIL=ntail > 0, num_warps=4)
    return out.view(E4M3)


def jqs_fp8_convert(arena_layer: torch.Tensor, pool: JQSPool, block_table: torch.Tensor, cv_req: torch.Tensor,
                    cv_page: torch.Tensor, cv_j: torch.Tensor, cv_n: torch.Tensor, n_work: int, *, s_k: float = 1.0,
                    s_v: float = 1.0) -> None:
    """Convert the work list's arena pages into the NVFP4 pool: work page ``w`` = rows ``[0, cv_n[w])`` of page
    ``cv_j[w]`` of block-table row ``cv_req[w]``, read from arena page ``cv_page[w]``."""
    if n_work <= 0:
        return
    kv, d = pool.num_kv_heads, pool.head_dim
    grid = (n_work * (JQS_BLOCK // _PACK_ROWS), kv, 2)
    _jqs_fp8_to_nvfp4_kernel[grid](
        arena_layer.view(torch.uint8), pool.u8, pool.f32, block_table, cv_req, cv_page, cv_j, cv_n,
        block_table.stride(0), pool.slot_bytes, s_k, s_v, KV=kv, D=d, HEAD_BYTES=pool.head_bytes,
        PAGE_BYTES=pool.page_bytes, BLOCK_R=_PACK_ROWS, RCP_2688=_RCP_2688, RCP_6=_RCP_6,
        SFK_CHUNKED=pool.sfk_chunked, num_warps=4)


def _fp8_call(q8, arena_layer, bt, seq_lens, max_q, max_kv, batch, cu_q, cu_kv, out, bmm1, bmm2) -> None:
    import flashinfer

    flashinfer.prefill.trtllm_batch_context_with_kv_cache(
        q8, arena_layer, _fmha_workspace(q8.device), bt, seq_lens, max_q, max_kv, bmm1, bmm2, batch, cu_q, cu_kv,
        out=out, kv_layout="HND")


def jqs_prefill_attention_fp8(q: torch.Tensor, arena_layer: torch.Tensor, plan, *, sm_scale: float,
                              scales: Tuple[float, float, float], output: torch.Tensor,
                              counters: Optional[torch.Tensor] = None, zero_tails: bool = True) -> torch.Tensor:
    """Causal attention of the FP8-served context rows of ``q [N, H, D]`` over their arena pages through the
    trtllm-gen FP8 context kernel (Q e4m3 + paged KV e4m3 -> O bf16), written to the same rows of ``output``: one
    call per plan segment (contiguous rows, at most ``FP8_Q_ROWS``; the FP8 Q of one segment at a time). The first
    segment's Q-cast launch also zeroes the rows of every attended request's last arena page past the request's
    length (``zero_tails``): the kernel multiplies P = 0 into every row of the pages it reads, and a recycled page
    keeps its previous owner's rows -- one stale NaN would poison the new owner. A plan without segments
    (``fp8_rows``, ``bt_att``, ``seq_lens``, ``cu_q``, ``cu_kv``, ``max_q``, ``max_kv``, ``n_fp8``) is served by one
    call over all of its rows."""
    if plan.n_fp8 == 0:
        return output
    s_q, s_k, s_v = scales
    h, d = q.shape[1], q.shape[2]
    bmm1, bmm2 = float(sm_scale) * s_q * s_k, float(s_v)
    segs = getattr(plan, "segs", None)
    if segs is None:
        segs = [dict(rows=plan.fp8_rows, bt=plan.bt_att, seq_lens=plan.seq_lens, max_q=plan.max_q,
                     max_kv=plan.max_kv, batch=plan.n_fp8, cu_q=plan.cu_q, cu_kv=plan.cu_kv)]
        tails = (arena_layer, plan.bt_att, plan.seq_lens)
    else:
        # every FP8-served request's true length (a window of a long chunk must not zero the chunk's later rows)
        tails = (arena_layer, plan.fbt, plan.fend)
    for j, sg in enumerate(segs):
        rows = sg["rows"] if "rows" in sg else slice(sg["r0"], sg["r1"])
        q8 = jqs_q_to_fp8(q, rows, s_q=s_q, counters=counters, tails=tails if (j == 0 and zero_tails) else None)
        direct = isinstance(rows, slice) and output.dtype == torch.bfloat16 and output[rows].is_contiguous()
        o = output[rows] if direct else torch.empty((q8.shape[0], h, d), dtype=torch.bfloat16, device=q.device)
        _fp8_call(q8, arena_layer, sg["bt"], sg["seq_lens"], sg["max_q"], sg["max_kv"], sg["batch"], sg["cu_q"],
                  sg["cu_kv"], o, bmm1, bmm2)
        if not direct:
            if isinstance(rows, slice):
                output[rows].copy_(o)
            else:
                output.index_copy_(0, rows, o.to(output.dtype))
    return output


__all__ = [
    "ARENA_SLACK_REQUESTS", "COUNTER_NAMES", "FP8_Q_ROWS", "JQSFp8Plan", "JQSPrefillArena", "arena_pages_for",
    "default_arena_tokens", "jqs_fp8_convert", "jqs_fp8_store", "jqs_prefill_attention_fp8", "jqs_q_to_fp8",
    "load_fp8_scales", "pow2_scale_for",
]
