# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Jet-QSparse parameter types.

Jet-QSparse (as specified by the reference, the authors' research implementation, which is not published) is two
independent levers on long-context decode attention:

* **native NVFP4 KV**: every cached key and value row is stored as packed E2M1 codes with one E4M3
  scale per 16 elements along the head dimension and one fp32 global scale per (token, kv-head)
  row (``nvfp4_pack``); the query is packed the same way every step, so QK is FP4 x FP4 with the
  two global scales applied to the score, and V is dequantised to f16 for PV;
* **sparse PV** (decode only): SCAN scores every 128-key block and emits per-block (max, sum-exp)
  in log2 units; SELECT keeps, per QUERY head, the blocks whose mass is not in the omitted tail
  (``omit <= tau``) under a count cap (``cap_tok``; the cap wins), unions them over the GQA group
  and always keeps the block of the current token; GATHER attends to the union only, with the
  softmax renormalised over the kept set.

``tau`` and ``cap_tok`` are per (attention layer, query head), read from a budget table and mapped
from the requested retained mass ``rho`` by the reference's power map. ``union_blocks = N`` is the
reference's fixed-budget operator (exactly ``min(N, nb)`` blocks, tau/cap ignored); ``union_frac = f``
(floor ``union_min``) is its proportional form, ``min(max(union_min, ceil(f * nb)), nb)`` blocks -- the
reference's advice for a static budget ("a fraction of the live blocks, not a constant").

Prefill attention is native NVFP4 attention over the pool: ``prefill="native"`` runs it in the Triton
kernel that follows the reference's native prefill operation for operation; ``prefill="fmha"`` runs the
same attention through the trtllm-gen context FMHA on f16 expansions of the NVFP4 values (the operands
rounded to f16 once, <= 2^-12 relative per element), 4-7x faster at long context.

Decode runs on the Triton kernels or on the reference's CuTe-DSL tcgen05 kernels (``decode_kernels``; same
math, 1.5-2.2x faster per layer at head_dim 256); ``"auto"`` takes CuTe at head_dim 256 on an SM100-family GPU
with the CuTe DSL installed (``JQS_CUTE_AUTO_HEAD_DIMS``) and Triton otherwise.

``prefill="fp8"`` (``prefill_fp8.py``): while a request is in its context phase its K/V rows go to a TRANSIENT FP8
(e4m3) page arena, and every context chunk attends the request's FP8 prefix + the chunk with the trtllm-gen FP8
context attention (Q e4m3, KV e4m3, O bf16); the arena pages are freed at the end of the request's prefill. A
request that cannot get arena pages runs today's FMHA prefill (``prefill="fmha"``). ``prefill_fp8_mode="dual"``,
the mode the TensorRT-LLM integration serves (it lowers ``prefill="fp8"`` to it), also packs every chunk's K/V rows
into the NVFP4 pool at store time, directly from bf16 exactly as ``prefill="fmha"`` does: the FP8 arena serves only
the prefill attention, the decode cache is the fmha path's, byte for byte. ``prefill_fp8_mode="convert"`` (the
parameter's default; not served by the integration) keeps the context K/V rows in the arena only, and at the end
of the request's prefill each layer converts the request's FP8 rows into its NVFP4 pool pages (the packer's math on
the FP8-dequantized values), with the same device memory as ``"dual"``; ``convert`` vs ``dual`` isolates the cost
of the double rounding bf16 -> e4m3 -> NVFP4.

``"dual"`` composes with every accuracy option below: the
NVFP4 store of every chunk is the ``"fmha"`` path's store verbatim (the fused key mean / transform, the MSE scale
search / fixed global scales, the bf16 side store of ``bf16_blocks``), while the FP8 arena receives the RAW
(untransformed) K/V and the FP8 prefill attention runs on the raw query, so its output needs no inverse rotation.
``"convert"`` refuses every accuracy option at construction: its FP8 -> NVFP4 conversion packs the dequantized FP8 rows
with the plain packer, which would skip the transform, the scale options and the bf16 side store.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal, Optional

from ..params import SparseMetadataParams, SparseParams

#: Keys per block: the unit of selection, the KV page (tokens_per_block) and the reference's TMA box.
JQS_BLOCK = 128
#: Elements per E4M3 block scale along the head dimension.
JQS_SF_VEC = 16

#: Environment overrides of the ACCURACY OPTIONS (quick experiments without a new config fragment). They are applied
#: when the parameters are built (``JQSparseParams.__post_init__``), so the cache manager, the module and the logs all
#: see the effective value; an empty variable is ignored, ``none`` / ``off`` clears a file option.
JQS_OPTION_ENV = {
    "q_precision": "JQS_Q_PRECISION",
    "transform_file": "JQS_TRANSFORM_FILE",
    "scale_search": "JQS_SCALE_SEARCH",
    "global_scale": "JQS_GLOBAL_SCALE",
    "global_scale_file": "JQS_GLOBAL_SCALE_FILE",
    "bf16_blocks": "JQS_BF16_BLOCKS",
    "bf16_window_blocks": "JQS_BF16_WINDOW_BLOCKS",
    "transform_fold": "JQS_TRANSFORM_FOLD",
}
#: their defaults: every option off reproduces the engine without them bit for bit
JQS_OPTION_DEFAULTS = {"q_precision": "nvfp4", "transform_file": None, "scale_search": "none", "global_scale": "row",
                       "global_scale_file": None, "bf16_blocks": "none", "bf16_window_blocks": 0,
                       "transform_fold": False}
#: the query precisions of QK (``q_precision``)
JQS_Q_PRECISIONS = ("nvfp4", "full", "nvfp4x2")
#: ``bf16_blocks`` choices: which blocks of each sequence are also kept (and read) in bf16 -- block 0 (``sink``), the
#: current block (``current``), both (``sink_current``), or block 0 + the current block + the ``bf16_window_blocks``
#: full blocks before it (``sink_window``)
JQS_BF16_BLOCKS = ("none", "sink", "current", "sink_current", "sink_window")


def bf16_layout(bf16_blocks: str, window_blocks: int = 0) -> tuple:
    """``(sink, window)`` of a ``bf16_blocks`` choice: ``sink`` = block 0 is always bf16; ``window`` = W, the number of
    the most recent blocks kept in bf16 counting the CURRENT block (blocks ``max(cur - W + 1, 1) .. cur``; block 0 is
    bf16 too while it lies in the window, i.e. ``cur < W``). The side buffer holds ``1 + W`` blocks per request and
    layer (block 0 at entry 0, block ``b >= 1`` at entry ``1 + (b - 1) % W``; ``bf16_blocks.py``). ``none`` -> (False,
    0), ``sink`` -> (True, 0), ``current`` -> (False, 1), ``sink_current`` -> (True, 1), ``sink_window`` R -> (True,
    R + 1)."""
    if bf16_blocks == "none":
        return False, 0
    if bf16_blocks == "sink":
        return True, 0
    if bf16_blocks == "current":
        return False, 1
    if bf16_blocks == "sink_current":
        return True, 1
    if bf16_blocks == "sink_window":
        if int(window_blocks) < 1:
            raise ValueError(f"bf16_blocks='sink_window' needs bf16_window_blocks >= 1, got {window_blocks}")
        return True, int(window_blocks) + 1
    raise ValueError(f"bf16_blocks must be one of {JQS_BF16_BLOCKS}, got {bf16_blocks!r}")
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off", "none")


def jqs_row_bytes(head_dim: int) -> int:
    """Bytes of one packed (token, kv-head) row: codes D/2 + E4M3 scales D/16 + fp32 global scale."""
    return head_dim // 2 + head_dim // JQS_SF_VEC + 4


#: ``prefill`` choices: the Triton native NVFP4 kernel, the trtllm-gen FMHA on f16 expansions of the NVFP4 values,
#: or the FP8 prefill attention over a transient FP8 arena (``prefill_fp8_mode``).
JQS_PREFILL_CHOICES = ("native", "fmha", "fp8")
#: ``prefill_fp8_mode`` choices: ``"convert"`` (the FP8 rows are converted into the NVFP4 pool at the end of the
#: request's prefill; not served by the TensorRT-LLM integration) or ``"dual"`` (the NVFP4 pool is also written from
#: bf16 at store time, as ``prefill="fmha"`` writes it, and no conversion runs; the mode the integration serves).
JQS_FP8_MODES = ("convert", "dual")


@dataclass(frozen=True)
class JQSparseMetadataParams(SparseMetadataParams):
    """Jet-QSparse metadata geometry (the pool layout is fixed by the cache manager); ``prefill`` says
    whether a step's context requests need the FMHA page plan (``"fmha"``) or the FP8 plan plus the FMHA plan of
    the requests that fall back (``"fp8"``)."""

    prefill: Literal["native", "fmha", "fp8"] = "fmha"


@dataclass(frozen=True)
class JQSparseParams(SparseParams):
    """Jet-QSparse backend parameters.

    ``decode``: ``"sparse"`` = scan -> select -> gather (the reference's ``-sparse`` arms);
    ``"dense"`` = attention over every block of the NVFP4 cache (the reference's dense NVFP4 arm).
    ``budget_file``: JSON with ``"tau"`` and ``"cap_tok"``, each ``[attention layers][query heads]``
    (the reference's tau table); ``rho``: attention mass retained (the reference's rho setting;
    ``None`` = ``1 - mean(tau0)``, the table's own certified point).
    ``prefill``: ``"fmha"`` (trtllm-gen context FMHA on the NVFP4 values), ``"native"`` (the Triton
    kernel that follows the reference's native prefill operation for operation) or ``"fp8"`` (trtllm-gen FP8
    context attention over a transient FP8 KV arena, whose pages a request holds until the end of its prefill;
    requests without arena pages run ``"fmha"``). ``prefill_fp8_tokens``: the arena's capacity in tokens
    (all attention layers; 0 = ``max_seq_len + max_num_tokens``, one maximal prompt in flight plus one step of
    chunks, the most the FCFS chunked scheduler keeps in prefill at once). ``prefill_fp8_scales``: JSON with
    per-attention-layer power-of-two scales ``{"q": [...], "k": [...], "v": [...]}`` (FP8 value = x / s; the
    trtllm-gen call folds ``s_q * s_k`` into the softmax scale and ``s_v`` into the output scale; ``None`` = unit
    scales). ``prefill_fp8_mode``: ``"convert"`` (default, not served by the TensorRT-LLM integration: the decode
    cache is the NVFP4 conversion of the FP8 rows; refuses every accuracy option below) or ``"dual"`` (the mode the
    integration serves, which lowers ``prefill="fp8"`` to it: the decode cache -- and the bf16 side buffer of
    ``bf16_blocks`` -- is written at store time exactly as ``"fmha"`` writes it, with every accuracy option; the arena
    holds the raw K/V and serves only the prefill attention, on the raw query; no conversion).
    ``decode_kernels``: ``"triton"``, ``"cute"`` (the reference's tcgen05 kernels on the paged pool) or
    ``"auto"`` (CuTe for head_dim 256 when available, see ``resolve_decode_kernels``).
    ``union_blocks``: fixed block budget (exactly ``min(N, nb)`` blocks per sequence and KV head, tau /
    cap_tok not read); ``union_frac`` / ``union_min``: the proportional budget, ``min(max(union_min,
    ceil(union_frac * nb)), nb)`` blocks, same ranking (``select.union_budget`` is the exact arithmetic).
    ``ranking``: ``"exact"`` = the reference's scan of every block; ``"sub<s>"`` = TWO-LEVEL ranking: a scan of
    every s-th key of every block ranks the blocks, the top ``shortlist_factor`` x budget of them (a static
    budget) or ``shortlist_frac`` of the live blocks (the tau / cap rule) are scanned exactly, and the selection
    rule runs on those exact statistics (``kernels.jqs_decode_attention``); ``shortlist_blocks = N'`` (fixed budget
    ``union_blocks = N`` only, ``N' >= N``) sets the shortlist size explicitly instead of ``max(ceil(N x
    shortlist_factor), shortlist_min)`` (e.g. 256 blocks for N = 128, where the rule would scan 512);
    ``shortlist_min`` floors the shortlist
    (blocks): at short contexts the tau rule keeps a large share of the blocks and a shortlist below that share
    truncates it, and even a shortlist above that share misses 1-6% of the exact set, which cost ~1-2 LCB points
    on Qwen3.8 with a 128-block floor (2026-09-26); 256 blocks = 32K keys: the exact pick up to 32K, half of the
    blocks at 64K, 25% of the blocks at 128K+ with the default frac, where the two-level step pays off); ``"cen16"`` = the same two levels
    with the first level scored from per-block key summaries (eight 16-key sub-centroids per block, kept by the
    reference implementation's cache manager: 1/16 of the scan's traffic, no scan of the full pool; this
    integration serves ``ranking="exact"`` only).
    ``shortlist_omit > 0`` (tau / cap rule only): the ADAPTIVE shortlist replaces the ``shortlist_frac`` size rule
    -- the level-1 statistics go through the selector's own tau rule with ``shortlist_omit`` as every head's
    omitted-mass allowance (no cap; union over the group; the current block kept) plus the top ``shortlist_min``
    blocks by group-max level-1 mass, so the shortlist grows with the mass the ranking sees instead of a fixed
    share of the blocks: a size rule cuts the final rule's tail when the tau set approaches the shortlist (the
    two-level loss of the size rule at reasoning contexts), the adaptive rule leaves at most ``shortlist_omit`` of
    the level-1 mass outside. ``0`` = the size rule (the fragments measured with it stay reproducible).
    ``tail_mass`` (two-level, tau / cap rule): the rule sees the exact statistics of the shortlist only, so
    without a correction the mass outside the shortlist never counts as omitted and the rule stops early
    (kappa 0.5-0.9 of the exact rule's at 16K-160K keys). ``"l1bottom"`` (default) counts it: the unlisted
    blocks' level-1 mass, scaled by the exact / level-1 mass ratio measured on the low-mass half of the
    shortlist, per (row, KV head, query head) -- the estimator that reproduced the exact selection in the
    offline study; ``"none"`` = the uncorrected rule (cross-checks). Ignored by ``ranking="exact"`` and by the
    static budgets (the top-N rule does not normalise).

    ACCURACY OPTIONS (all off by default; every one off = the engine without them, bit for bit; each has an
    environment override, ``JQS_OPTION_ENV``):

    ``q_precision``: ``"nvfp4"`` = every QK uses the query packed to NVFP4; ``"full"`` = the GATHER over the selected
    blocks, the dense decode and the prefill (native and FMHA) compute QK with the full-precision query (rounded to
    f16 for the f16 tensor-core product; bf16 -> f16 is exact in f16's normal range) against the dequantised NVFP4 K
    (``e2m1 x e4m3`` is exact in f16; the K global scale is applied to the score), while the dense SCAN that ranks
    the blocks keeps the packed NVFP4 query (the method's NVFP4 dense QK). On the CuTe decode kernels the gather /
    dense decode fall back to the Triton kernels (the CuTe QK is a block-scaled FP4 MMA; ``cute_decode.py``).
    ``"nvfp4x2"`` = the gather and the dense decode use a TWO-TERM NVFP4 query ``q4 + r4``: ``q4`` the query's NVFP4 pack
    (the scan's), ``r4`` the NVFP4 pack of the residual ``q - q4`` with its own per-row global scale. On the CuTe
    kernels QK is two block-scaled FP4 products against the same K tile (one tcgen05 MMA of N = 2 n_q over the stacked
    query tile), each with its own global scales, ``s = S1 * (gk * gq1) + S2 * (gk * gq2)``; the Triton kernels
    (which multiply dequantised tiles in f16 anyway) combine the two terms once per program into the f16 query
    ``f16(q4 * gq1 + r4 * gq2)`` (its rounding, 2^-11, is ~16x below the two-term approximation's own error). The scan
    keeps the single NVFP4 query (the method's NVFP4 dense QK); prefill uses the full-precision query (prefill precision
    is free); the two bf16 blocks of ``bf16_blocks`` use the full-precision query (their K is bf16, not FP4).
    ``transform_file``: an exact per-layer transform of q / k / v (``transform.py``: ``k' = H((k - mu) / s)``,
    ``q' = H(q * s)``, optionally ``v' = H v`` with the output rotated back ``o = H^T o'``; H a randomized Hadamard),
    applied before every pack and to the attention output after, in prefill and decode on both kernel families.
    ``scale_search``: ``"mse"`` = at pack time each 16-element block of a K / V row takes, among the E4M3 scales of
    ``{1.0, 0.95, 0.9, 0.85, 0.8} x`` its amax, the one with the least squared reconstruction error (the query pack is
    unchanged); the storage format is the same.
    ``global_scale``: ``"tensor"`` = every K (V) row of a (layer, KV head) stores the same fp32 global scale ``amax /
    (6 * 448)`` from a calibrated amax (``global_scale_file``'s when given, else the transform file's ``k_amax`` /
    ``v_amax``) instead of its own row amax; values beyond the calibrated amax saturate. The query keeps its per-row
    scale.
    ``bf16_blocks``: ``"sink_current"`` = the K / V of block 0 (the first 128 tokens: the attention sink) and of each
    sequence's CURRENT block are also kept in bf16, in a per-layer side buffer of at most 2 x 128 tokens per sequence
    (``bf16_blocks.py``; the NVFP4 pool still receives every row), and every QK / PV that touches those two blocks reads
    the bf16 copy -- the dense scan's statistics of the two blocks (the selection stays on the dense scan), the gather,
    the dense decode, and the prefill (native and FMHA). Needs block reuse off (a reused prefix has no bf16 copy).
    ``"sink"`` / ``"current"``: block 0 alone / the current block alone (the ablation of sink_current; while a sequence
    has one block, block 0 IS its current block). ``"sink_window"`` with ``bf16_window_blocks = R >= 1``: block 0, the
    current block and the R full blocks before it (``(R + 2) x 128`` bf16 rows per sequence and layer); the same
    readers (scan statistics, gather, dense decode, prefill) on every kept block (``params.bf16_layout``).
    ``transform_fold``: the transform file's per-layer randomized Hadamard (and ``s``) is FOLDED into the attention
    projections at weight load (the q / k / v output rows of the qkv projection, the o_proj input columns
    when ``rotate_v``), leaving only the rotated mean subtraction ``k'' = k' - H diag(1/s) mu`` at runtime (fused into
    the K store). Exact in real arithmetic (the folded weights are rounded to the checkpoint dtype once); only for
    attention without RoPE, QK-norm or an output gate (the Nemotron-H layers); needs ``transform_file``. The
    TensorRT-LLM integration does not fold weights and refuses ``transform_fold``.
    A transform without a Hadamard (``hadamard_seed=None``) and without ``s`` -- the MEAN-ONLY transform -- touches
    neither the query nor the output (``q . mu`` is the same for every key of a query: the softmax is unchanged): the
    mean is subtracted inside the K store kernel, no extra launch.
    """

    algorithm: Literal["jqsparse"] = field(init=False, default="jqsparse")

    decode: Literal["sparse", "dense"] = "sparse"
    prefill: Literal["native", "fmha", "fp8"] = "fmha"
    prefill_fp8_tokens: int = 0
    prefill_fp8_scales: Optional[str] = None
    prefill_fp8_mode: Literal["convert", "dual"] = "convert"
    decode_kernels: Literal["auto", "triton", "cute"] = "auto"
    budget_file: Optional[str] = None
    rho: Optional[float] = None
    tau_map: Literal["power"] = "power"
    union_blocks: int = 0
    union_frac: float = 0.0
    union_min: int = 0
    select_iters: int = 16
    ranking: Literal["exact", "sub2", "sub4", "sub8", "cen16"] = "exact"
    shortlist_factor: float = 4.0
    shortlist_blocks: int = 0
    shortlist_frac: float = 0.25
    shortlist_min: int = 256
    shortlist_omit: float = 0.0
    tail_mass: Literal["none", "l1bottom"] = "l1bottom"
    q_precision: Literal["nvfp4", "full", "nvfp4x2"] = "nvfp4"
    transform_file: Optional[str] = None
    scale_search: Literal["none", "mse"] = "none"
    global_scale: Literal["row", "tensor"] = "row"
    global_scale_file: Optional[str] = None
    bf16_blocks: Literal["none", "sink", "current", "sink_current", "sink_window"] = "none"
    bf16_window_blocks: int = 0
    transform_fold: bool = False

    @property
    def indices_block_size(self) -> int:
        return JQS_BLOCK

    @property
    def accuracy_options(self) -> dict:
        """The accuracy options that differ from their defaults (empty = the engine without them)."""
        return {k: getattr(self, k) for k, v in JQS_OPTION_DEFAULTS.items() if getattr(self, k) != v}

    def _apply_env_overrides(self) -> None:
        for name, env in JQS_OPTION_ENV.items():
            raw = os.environ.get(env)
            if raw is None or raw.strip() == "":
                continue
            val = raw.strip()
            if name in ("transform_file", "global_scale_file") and val.lower() in ("none", "off"):
                val = None
            elif name == "transform_fold":
                if val.lower() not in _TRUE + _FALSE:
                    raise ValueError(f"{env} must be one of {_TRUE + _FALSE}, got {raw!r}")
                val = val.lower() in _TRUE
            elif name == "bf16_window_blocks":
                try:
                    val = int(val)
                except ValueError as e:
                    raise ValueError(f"{env} must be an integer, got {raw!r}") from e
            object.__setattr__(self, name, val)

    @property
    def bf16_sink_window(self) -> tuple:
        """``(sink, window)`` of ``bf16_blocks`` (``bf16_layout``)."""
        return bf16_layout(self.bf16_blocks, self.bf16_window_blocks)

    @property
    def sparse_decode(self) -> bool:
        return self.decode == "sparse"

    @property
    def static_budget(self) -> bool:
        """A fixed or proportional block budget is set (the budget table is not read)."""
        return bool(self.union_blocks or self.union_frac)

    def __post_init__(self) -> None:
        self._apply_env_overrides()
        if self.q_precision not in JQS_Q_PRECISIONS:
            raise ValueError(f"q_precision must be one of {JQS_Q_PRECISIONS}, got {self.q_precision!r}")
        if self.scale_search not in ("none", "mse"):
            raise ValueError(f"scale_search must be 'none' or 'mse', got {self.scale_search!r}")
        if self.global_scale not in ("row", "tensor"):
            raise ValueError(f"global_scale must be 'row' or 'tensor', got {self.global_scale!r}")
        if self.bf16_blocks not in JQS_BF16_BLOCKS:
            raise ValueError(f"bf16_blocks must be one of {JQS_BF16_BLOCKS}, got {self.bf16_blocks!r}")
        if not isinstance(self.bf16_window_blocks, int) or isinstance(self.bf16_window_blocks, bool):
            raise ValueError(f"bf16_window_blocks must be an int, got {self.bf16_window_blocks!r}")
        if self.bf16_blocks == "sink_window":
            if not 1 <= self.bf16_window_blocks <= 64:
                raise ValueError(f"bf16_blocks='sink_window' keeps block 0, the current block and the "
                                 f"bf16_window_blocks = R full blocks before it in bf16: R must be in [1, 64], got "
                                 f"{self.bf16_window_blocks}")
        elif self.bf16_window_blocks != 0:
            raise ValueError(f"bf16_window_blocks applies to bf16_blocks='sink_window' only (got {self.bf16_window_blocks} "
                             f"with bf16_blocks={self.bf16_blocks!r})")
        for name in ("transform_file", "global_scale_file"):
            path = getattr(self, name)
            if path is not None and not os.path.isfile(path):
                raise ValueError(f"Jet-QSparse {name} {path!r} does not exist")
        if not isinstance(self.transform_fold, bool):
            raise ValueError(f"transform_fold must be a bool, got {self.transform_fold!r}")
        if self.transform_fold and self.transform_file is None:
            raise ValueError("transform_fold=True folds the transform_file's Hadamard into the attention projections: "
                             "it needs a transform_file")
        if self.global_scale == "tensor" and self.transform_file is None and self.global_scale_file is None:
            raise ValueError("global_scale='tensor' needs a calibrated amax per (attention layer, KV head): a "
                             "global_scale_file, or a transform_file whose layers carry k_amax / v_amax")
        if self.decode not in ("sparse", "dense"):
            raise ValueError(f"decode must be 'sparse' or 'dense', got {self.decode!r}")
        if self.prefill not in JQS_PREFILL_CHOICES:
            raise ValueError(f"prefill must be 'native', 'fmha' or 'fp8', got {self.prefill!r}")
        if self.prefill_fp8_tokens < 0:
            raise ValueError(f"prefill_fp8_tokens must be >= 0 (0 = max_seq_len + max_num_tokens), "
                             f"got {self.prefill_fp8_tokens}")
        if self.prefill_fp8_mode not in JQS_FP8_MODES:
            raise ValueError(f"prefill_fp8_mode must be 'convert' or 'dual', got {self.prefill_fp8_mode!r}")
        if self.prefill != "fp8" and (self.prefill_fp8_tokens or self.prefill_fp8_scales
                                      or self.prefill_fp8_mode != "convert"):
            raise ValueError("prefill_fp8_tokens / prefill_fp8_scales / prefill_fp8_mode apply to prefill='fp8' only")
        if self.prefill == "fp8" and self.prefill_fp8_mode == "convert" and self.accuracy_options:
            # the conversion packs the dequantized FP8 rows with the plain packer: it would skip the K/V transform
            # (transform_file / transform_fold), the scale options (scale_search / global_scale) and the bf16 side
            # store (bf16_blocks) -- and q_precision is refused with them (the final method pairs them with dual)
            raise ValueError(
                f"Jet-QSparse prefill='fp8' with prefill_fp8_mode='convert' cannot be combined with the accuracy "
                f"options {self.accuracy_options}: the FP8 -> NVFP4 conversion of a request's prefill rows packs the "
                f"dequantized FP8 rows with the plain NVFP4 packer, so the converted rows would skip the K/V transform, "
                f"the scale options and the bf16 side store. Use prefill_fp8_mode='dual' (the NVFP4 cache and the bf16 "
                f"side buffer are written at store time exactly as prefill='fmha' writes them) or drop the options")
        if self.decode_kernels not in ("auto", "triton", "cute"):
            raise ValueError(f"decode_kernels must be 'auto', 'triton' or 'cute', got {self.decode_kernels!r}")
        if self.rho is not None and not 0.0 <= self.rho < 1.0:
            raise ValueError(f"rho is a retained-mass fraction in [0, 1); got {self.rho}")
        if self.union_blocks < 0:
            raise ValueError(f"union_blocks must be >= 0, got {self.union_blocks}")
        if not 0.0 <= self.union_frac < 1.0:
            raise ValueError(f"union_frac is a fraction of the live blocks in [0, 1); got {self.union_frac}")
        if self.union_min < 0:
            raise ValueError(f"union_min must be >= 0, got {self.union_min}")
        if self.union_blocks and self.union_frac:
            raise ValueError("union_blocks (fixed budget) and union_frac (proportional budget) are mutually exclusive")
        if self.select_iters < 1:
            raise ValueError(f"select_iters must be >= 1, got {self.select_iters}")
        if self.ranking not in ("exact", "sub2", "sub4", "sub8", "cen16"):
            raise ValueError(f"ranking must be 'exact', 'sub2', 'sub4', 'sub8' or 'cen16', got {self.ranking!r}")
        if self.shortlist_factor < 1.0:
            raise ValueError(f"shortlist_factor must be >= 1, got {self.shortlist_factor}")
        if self.shortlist_blocks < 0:
            raise ValueError(f"shortlist_blocks must be >= 0, got {self.shortlist_blocks}")
        if self.shortlist_blocks and not self.union_blocks:
            raise ValueError("shortlist_blocks (an explicit shortlist size) needs a fixed block budget (union_blocks)")
        if self.shortlist_blocks and self.shortlist_blocks < self.union_blocks:
            raise ValueError(f"shortlist_blocks must be >= union_blocks ({self.union_blocks}), "
                             f"got {self.shortlist_blocks}")
        if not 0.0 < self.shortlist_frac <= 1.0:
            raise ValueError(f"shortlist_frac must be in (0, 1], got {self.shortlist_frac}")
        if self.shortlist_min < 0:
            raise ValueError(f"shortlist_min must be >= 0, got {self.shortlist_min}")
        if not 0.0 <= self.shortlist_omit < 1.0:
            raise ValueError(f"shortlist_omit is an omitted level-1 mass fraction in [0, 1); got {self.shortlist_omit}")
        if self.tail_mass not in ("none", "l1bottom"):
            raise ValueError(f"tail_mass must be 'none' or 'l1bottom', got {self.tail_mass!r}")
        if self.sparse_decode and not self.static_budget and self.budget_file is None:
            raise ValueError(
                "Jet-QSparse sparse decode needs a budget table (budget_file: tau/cap_tok per "
                "attention layer and query head), a fixed block budget (union_blocks) or a proportional one "
                "(union_frac)")


#: head_dims where ``decode_kernels="auto"`` takes the CuTe kernels (measured faster than Triton at every
#: context length). At 128 CuTe is also faster end to end on the Nemotron models (32K-250K contexts), but ``auto``
#: keeps Triton there; ``decode_kernels="cute"`` selects it (``README.md`` 4.4).
JQS_CUTE_AUTO_HEAD_DIMS = (256,)


def resolve_decode_kernels(choice: str, head_dim: int) -> str:
    """``"triton"`` or ``"cute"`` for a layer of ``head_dim`` under ``decode_kernels=choice``."""
    if choice == "triton":
        return "triton"
    from .cute_decode import cute_decode_available

    if choice == "cute":
        if head_dim % 128:
            raise ValueError(f"Jet-QSparse decode_kernels='cute' needs head_dim % 128 == 0 (got {head_dim})")
        if not cute_decode_available():
            raise RuntimeError("Jet-QSparse decode_kernels='cute' needs an SM100-family GPU and the CuTe DSL "
                               "(nvidia-cutlass-dsl)")
        return "cute"
    return "cute" if head_dim in JQS_CUTE_AUTO_HEAD_DIMS and cute_decode_available() else "triton"


__all__ = [
    "JQS_BF16_BLOCKS", "JQS_BLOCK", "JQS_CUTE_AUTO_HEAD_DIMS", "JQS_FP8_MODES", "JQS_OPTION_DEFAULTS", "JQS_OPTION_ENV",
    "JQS_PREFILL_CHOICES", "JQS_Q_PRECISIONS", "JQS_SF_VEC", "JQSparseMetadataParams", "JQSparseParams", "bf16_layout",
    "jqs_row_bytes", "resolve_decode_kernels",
]
