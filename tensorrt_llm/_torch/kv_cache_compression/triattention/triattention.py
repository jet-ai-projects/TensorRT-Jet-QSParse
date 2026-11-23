# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TriAttention KV-cache compression: periodic physical KV eviction during generation.

Every ``beta`` confirmed tokens, cached tokens are scored with a trigonometric
importance score from offline calibration and tokens outside the top-``budget``
keep set are physically deleted; decode runs the model's standard attention over
the compacted cache. Kept keys keep their original RoPE rotation (no re-RoPE).
KV pools must be read with ``kv_layout="HND"``.

Two score paths share this manager:

* the SM100 CuTe path (upstream): head size 64/128, GQA group 4/8, 32/128-token
  pages, full half-style RoPE, prompt pinned, ``budget`` decode tokens kept;
* the Triton path (``triattention_triton_score.py``): any geometry, an explicit
  band table (partial rotary / NoPE), optional prompt eviction
  (``evict_prompt``) and the paper's total-cache budget accounting
  (``budget_includes_prompt``), per-request keep counts, rounds chunked to a
  scratch budget, compaction through the native op or the Triton mover.

Calibration comes either from the official tool (``{metadata, stats}`` layout,
full-rotary models only) or from ``qt-eval/tri/calibrate_tri.py`` (flat layout
with a band table).
"""

import os
from typing import TYPE_CHECKING, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import torch
import triton

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)
from tensorrt_llm.logger import logger

from ...distributed import allgather
from ...modules.top_k import TopK, TopKImplementation
from ...pyexecutor.llm_request import LlmRequestState
from ...pyexecutor.resource_manager import KVCacheCompressionManager
from ...utils import next_positive_power_of_2
from ..compaction import build_compaction_params, compact
from ..compaction_holefill import build_holefill_plan
from ..compaction_triton import compact_dispatch, native_compaction_supported
from .tri_bands import BandTable, band_table_from_config, half_style_band_dims
from .triattention_cute_score_fused import PADDED_HEAD_COLUMNS, build_score_pipeline
from .triattention_kernels import (
    fold_union_ranks,
    gather_mean_phase,
    reduce_per_head_scores,
    settle_ties,
)
from .triattention_triton_score import (
    TritonScorePipeline,
    pack_move_sources,
    reduce_scores,
    select_and_settle,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from tensorrt_llm.llmapi.llm_args import TriAttentionKvCacheCompressionConfig

    from ...pyexecutor.llm_request import LlmRequest
    from ...pyexecutor.scheduler import ScheduledRequests


# Required keys for the flat calibration ``.pt`` consumed by TriAttention.
_REQUIRED_CALIBRATION_KEYS = frozenset({"E_q", "E_q_norm", "omega", "freq_scale_sq"})
# Optional band-table keys of the flat layout written by calibrate_tri.py.
_BAND_TABLE_KEYS = ("band_dims", "head_dim", "rotary_dim")

# Physical TopK rows follow the 256-token reduce/tie kernel tiles.
_SELECTION_WIDTH_ALIGNMENT = 256

# Device scratch the Triton score path may use per eviction round; rounds with
# more due requests than fit are processed in chunks.
_TRITON_ROUND_SCRATCH_BYTES = 1 << 30

# Debug round dumps for offline fidelity checks (see qt-eval/tri/probe_k_vs_hf.py).
_DUMP_DIR = os.environ.get("TRI_DUMP_DIR", "")
_DUMP_MAX_ROUNDS = int(os.environ.get("TRI_DUMP_MAX_ROUNDS", "4"))


def geometric_offsets(max_length: int) -> Tuple[float, ...]:
    """{1, 2, 4, ..., <= max_length}: the paper's future-offset set."""
    offsets = []
    value = 1
    while value <= max_length:
        offsets.append(float(value))
        value *= 2
    return tuple(offsets)


_MEAN_PHASE_OFFSETS = geometric_offsets(65536)


class _EvictionRequest(NamedTuple):
    """One due request and the cache state needed by its eviction round."""

    request: "LlmRequest"
    target_cache: object
    draft_cache: Optional[object]
    source_length: int
    target_tail_length: int
    # Defaults reproduce upstream: prompt pinned, ``budget`` decode tokens kept.
    pinned_length: Optional[int] = None
    keep_count: Optional[int] = None


_BLOCK_OFFSET_ALIGNMENT = 4


def _allocate_block_offset_snapshot(
    manager: KVCacheManagerV2,
    anchor_pool: torch.Tensor,
    *,
    request_capacity: int,
    token_capacity: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Allocate the bounded V2 page-table snapshot used by an eviction round."""
    required_blocks = triton.cdiv(token_capacity, int(manager.tokens_per_block))
    staged_blocks = min(
        triton.cdiv(required_blocks, _BLOCK_OFFSET_ALIGNMENT) * _BLOCK_OFFSET_ALIGNMENT,
        int(manager.max_blocks_per_seq),
    )
    snapshot_shape = (int(manager.num_pools), request_capacity, 2, staged_blocks)
    block_offsets_host = torch.empty(
        snapshot_shape, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
    )
    block_offsets_device = torch.empty(snapshot_shape, dtype=torch.int32, device=anchor_pool.device)
    return block_offsets_host, block_offsets_device


_MEAN_PHASE_MAX_ROWS = 1 << 24


class _MeanPhaseTable:
    """Admission-sized mean-phase lookup used by every eviction round.

    Row p holds ``mean_d cos/sin(omega (p + d))`` over the geometric offsets. Built
    in float64 and stored as float32: fp32 evaluation of ``cos`` at arguments of
    ~1e5 rad (high-frequency bands, long contexts) loses two digits.
    """

    def __init__(
        self,
        omega: torch.Tensor,
        device: torch.device,
        offsets: Sequence[float] = _MEAN_PHASE_OFFSETS,
    ) -> None:
        self._omega = omega.to(device=device, dtype=torch.float64).contiguous()
        self._offsets = tuple(float(offset) for offset in offsets)
        self.cos: Optional[torch.Tensor] = None
        self.sin: Optional[torch.Tensor] = None
        self.rows = 0
        self.num_freqs = int(self._omega.numel())

    def reserve(self, rows: int) -> None:
        """Cover positions ``[0, rows)`` with a power-of-two table."""
        rows = int(rows)
        if rows <= self.rows:
            return
        if rows > _MEAN_PHASE_MAX_ROWS:
            raise ValueError(f"a {rows}-row mean-phase table exceeds the supported position range")
        target = next_positive_power_of_2(rows)
        target = min(max(target, 2 * self.rows), _MEAN_PHASE_MAX_ROWS)
        positions = torch.arange(target, device=self._omega.device, dtype=torch.float64)
        cos_table = torch.zeros(
            (target, self.num_freqs), dtype=torch.float64, device=self._omega.device
        )
        sin_table = torch.zeros_like(cos_table)
        # Fixed summation order keeps table rebuilds bit-stable.
        for offset in self._offsets:
            angle = torch.outer(positions + offset, self._omega)
            cos_table += torch.cos(angle)
            sin_table += torch.sin(angle)
        scale = 1.0 / len(self._offsets)
        self.cos = cos_table.mul_(scale).to(torch.float32).contiguous()
        self.sin = sin_table.mul_(scale).to(torch.float32).contiguous()
        self.rows = target


def _is_attention_layer(manager: KVCacheManagerV2, layer: int) -> bool:
    """Hybrid V2 managers list recurrent (Mamba / GDN) layers in pp_layers; only attention layers own KV pools."""
    probe = getattr(manager, "is_attention_layer", None)
    if probe is None:
        return True
    try:
        return bool(probe(layer))
    except (KeyError, IndexError, AttributeError, TypeError):
        # Test doubles without a layer config table: every layer is attention.
        return True


class TriAttentionCompressionManager(KVCacheCompressionManager):
    """KV-cache compression manager for periodic TriAttention eviction."""

    # Defaults for managers assembled without ``_initialize_eviction_state`` (tests).
    _use_triton = False
    _compactor_choice = "auto"
    _compactors_used = None
    # Triton-path mover: hole filling (compaction_holefill.py) unless TRI_COMPACTOR selects a shift mover.
    _holefill = False
    _holefill_plan = None
    evict_prompt = False
    budget_includes_prompt = False
    _hf_cadence = False

    # ---- construction ----

    def __init__(
        self,
        config: "TriAttentionKvCacheCompressionConfig",
        *,
        pretrained_config: "PretrainedConfig",
    ) -> None:
        super().__init__(config, pretrained_config=pretrained_config)
        self.budget = config.budget
        self.beta = config.beta
        self.eviction_mode = config.eviction_mode
        if self.eviction_mode == "union" and not config.normalize_scores:
            logger.warning("TriAttention union mode enables score normalization")
        self.normalize_scores = self.eviction_mode == "union" or config.normalize_scores
        self.calibration_path = config.calibration_path
        # Our additions (defaults reproduce upstream behaviour exactly).
        self.scorer_choice = getattr(config, "scorer", "auto")
        self.evict_prompt = bool(getattr(config, "evict_prompt", False))
        self.budget_includes_prompt = bool(getattr(config, "budget_includes_prompt", False))
        self.offset_max_length = int(getattr(config, "offset_max_length", 65536))
        self._offsets = geometric_offsets(self.offset_max_length)
        # HF cadence (compress when the evictable window reaches keep + beta) for
        # the two paper-accounting modes; upstream's beta-aligned watermark otherwise.
        self._hf_cadence = self.evict_prompt or self.budget_includes_prompt
        self._band: Optional[BandTable] = None
        self._load_calibration()

        self._prepared_generation_batch: Optional["ScheduledRequests"] = None
        self._exempt_requests: Set[int] = set()
        self._request_rounds: Dict[int, List[int]] = {}
        self.stats: Dict[str, int] = dict(
            rounds=0,
            round_chunks=0,
            evicted_tokens=0,
            requests_compacted=0,
            requests_exempt=0,
            requests_finished=0,
        )

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: KVCacheManagerV2,
        draft_kv_cache_manager: Optional[KVCacheManagerV2] = None,
    ) -> None:
        """Finalize state whose geometry is owned by the constructed KVCMs."""
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        # Manager-lifetime constants.
        self._num_extra_kv_tokens = int(kv_cache_manager.num_extra_kv_tokens)
        self._protected_tail_capacity = (
            self._num_extra_kv_tokens + int(kv_cache_manager._kv_reserve_draft_tokens) + 1
        )
        self._draft_protected_tail_capacity = 0
        if draft_kv_cache_manager is not None:
            self._draft_protected_tail_capacity = (
                int(draft_kv_cache_manager.num_extra_kv_tokens)
                + int(draft_kv_cache_manager._kv_reserve_draft_tokens)
                + 1
            )
        # The next-step reservation size is fixed; overlap only changes which
        # requests have it.
        self._overlap_tail_length = 1 + int(kv_cache_manager._kv_reserve_draft_tokens)
        # Fixed buffer geometry. These are TriAttention scratch dimensions,
        # not KV capacities owned by KVCacheManagerV2.
        self._request_capacity = int(kv_cache_manager.max_batch_size)
        self._max_seq_len = int(kv_cache_manager.max_seq_len)
        max_draft_tokens = int(kv_cache_manager.max_total_draft_tokens)
        if self.evict_prompt:
            # The evictable window is the whole cache.
            required_selection_width = self._max_seq_len + 1
        else:
            # Crossing a cadence can overshoot by D accepted draft tokens; one
            # suspended due round may resume with another 1 + D confirmed tokens.
            required_selection_width = self.budget + self.beta + 2 * max_draft_tokens + 1
        self._selection_width_capacity = (
            triton.cdiv(required_selection_width, _SELECTION_WIDTH_ALIGNMENT)
            * _SELECTION_WIDTH_ALIGNMENT
        )
        max_tail_capacity = max(
            self._protected_tail_capacity,
            self._draft_protected_tail_capacity,
        )
        if self._request_capacity * (self.budget + max_tail_capacity) >= 2**31:
            raise ValueError("TriAttention compaction offsets exceed the int32 range")
        # Manager-lifetime layer facts, resolved once: V2 fixes pp_layers at
        # construction and the model config is immutable on disk. Hybrid
        # (Mamba / linear-attention) managers list their recurrent layers in
        # pp_layers too; only attention layers own KV pools and are scored.
        all_layers = [int(layer) for layer in kv_cache_manager.pp_layers]
        self._global_layers = [
            layer for layer in all_layers if _is_attention_layer(kv_cache_manager, layer)
        ]
        if all_layers and not self._global_layers:
            raise ValueError("TriAttention found no attention layers on this rank")
        if len(self._global_layers) != len(all_layers):
            logger.info(
                f"TriAttention: hybrid cache manager; scoring {len(self._global_layers)} attention "
                f"layers of {len(list(kv_cache_manager.pp_layers))} local layers"
            )
        (
            self._dense_layers,
            self._swa_layers,
            self._swa_window,
        ) = self._resolve_attention_layers()
        self._initialize_eviction_state()

    def _resolve_attention_layers(self) -> Tuple[List[int], List[int], Optional[int]]:
        """SWA layers here are stored at full length; the window applies only in the kernel."""
        global_layers = self._global_layers
        num_layers = len(global_layers)

        config_values = self.pretrained_config.get_text_config().to_dict()
        layer_types = config_values.get("layer_types")
        if not layer_types:
            use_sliding_window = config_values.get("use_sliding_window")
            has_swa_signal = (
                use_sliding_window
                if isinstance(use_sliding_window, bool)
                else any(
                    config_values.get(field)
                    for field in (
                        "sliding_window",
                        "sliding_window_size",
                        "sliding_window_pattern",
                        "max_window_layers",
                    )
                )
            )
            if has_swa_signal:
                raise ValueError(
                    "Model config exposes sliding-window metadata but no layer_types; "
                    "TriAttention cannot classify kernel-masked SWA layers safely"
                )
            return (list(range(num_layers)), [], None)
        if global_layers and max(global_layers) >= len(layer_types):
            raise ValueError(
                f"Model config has {len(layer_types)} layer_types entries, "
                f"but this PP rank references global layer {max(global_layers)}"
            )

        swa_layers = [
            local_layer
            for local_layer, global_layer in enumerate(global_layers)
            if "sliding" in str(layer_types[global_layer]).lower()
        ]
        swa_set = set(swa_layers)
        dense_layers = [layer for layer in range(num_layers) if layer not in swa_set]
        # GPT-OSS SWA keeps full-length V2 pools and masks in the kernel; native
        # sliding-eviction layouts such as Gemma 4 remain unsupported.
        if not dense_layers:
            raise ValueError("TriAttention requires at least one full-attention layer")
        window_size = None
        if swa_layers:
            raw_window = config_values.get("sliding_window")
            if not isinstance(raw_window, int) or raw_window <= 0:
                raise ValueError(
                    "TriAttention requires a positive integer model sliding_window "
                    "when layer_types contains sliding attention"
                )
            if self.budget < raw_window:
                raise ValueError(
                    f"TriAttention budget={self.budget} must be at least "
                    f"the kernel-masked SWA window size {raw_window}"
                )
            window_size = raw_window
        return (dense_layers, swa_layers, window_size)

    # ---- calibration ----

    def _model_band_table(self, head_dim: Optional[int] = None) -> Optional[BandTable]:
        if self.pretrained_config is None:
            return None
        return band_table_from_config(self.pretrained_config, head_dim=head_dim)

    def _load_calibration(self) -> None:
        raw = torch.load(self.calibration_path, map_location="cpu", weights_only=False)
        band: Optional[BandTable] = None
        if isinstance(raw, dict) and _REQUIRED_CALIBRATION_KEYS <= set(raw):
            e_q = raw["E_q"]
            e_q_norm = raw["E_q_norm"]
            omega = raw["omega"].to(torch.float32)
            freq_scale_sq = raw["freq_scale_sq"].to(torch.float32)
            freq_count = int(omega.numel())
            if all(key in raw for key in _BAND_TABLE_KEYS):
                band = BandTable.from_dict(
                    dict(
                        band_dims=raw["band_dims"],
                        omega=omega,
                        freq_scale_sq=freq_scale_sq,
                        head_dim=raw["head_dim"],
                        rotary_dim=raw["rotary_dim"],
                        kind=str(raw.get("meta", {}).get("band_kind", "")),
                    )
                )
                model_band = self._model_band_table(head_dim=band.head_dim)
                if model_band is not None and not model_band.same_geometry(band):
                    raise ValueError(
                        f"Calibration band table ({band.kind}, head_dim {band.head_dim}, rotary_dim "
                        f"{band.rotary_dim}) does not match the model ({model_band.kind}, head_dim "
                        f"{model_band.head_dim}, rotary_dim {model_band.rotary_dim}); recalibrate "
                        f"with qt-eval/tri/calibrate_tri.py"
                    )
            else:
                # Flat layout without a band table: upstream's implicit half-style full rotary.
                band = BandTable(
                    band_dims=half_style_band_dims(2 * freq_count),
                    omega=omega.clone(),
                    freq_scale_sq=freq_scale_sq.clone(),
                    head_dim=2 * freq_count,
                    rotary_dim=2 * freq_count if bool((omega > 0).all()) else 0,
                    kind="full_rotary" if bool((omega > 0).all()) else "nope",
                )
            layer_ids = raw.get("layer_ids")
            if layer_ids is not None:
                self._calibrated_layer_ids = {
                    int(layer) for layer in torch.as_tensor(layer_ids).tolist()
                }
            else:
                self._calibrated_layer_ids = None
        elif isinstance(raw, dict) and {"metadata", "stats"} <= set(raw):
            stats = raw["stats"]
            metadata = raw["metadata"]
            if "sampled_heads" in metadata:
                heads = [(int(layer), int(head)) for layer, head in metadata["sampled_heads"]]
            else:
                heads = [
                    (
                        int(key[len("layer") : key.index("_head")]),
                        int(key[key.index("_head") + len("_head") :]),
                    )
                    for key in stats
                ]
            num_layers = max(layer for layer, _ in heads) + 1
            num_heads = max(head for _, head in heads) + 1
            freq_count = int(next(iter(stats.values()))["q_mean_real"].numel())
            e_q = torch.zeros(num_layers, num_heads, freq_count, dtype=torch.complex64)
            e_q_norm = torch.zeros(num_layers, num_heads, freq_count, dtype=torch.float32)
            for layer, head in heads:
                head_stats = stats[f"layer{layer:02d}_head{head:02d}"]
                e_q[layer, head] = torch.complex(
                    head_stats["q_mean_real"].float(),
                    head_stats["q_mean_imag"].float(),
                )
                e_q_norm[layer, head] = head_stats["q_abs_mean"].float()
            self._calibrated_layer_ids = {layer for layer, _ in heads}

            # The official layout pairs dims (f, f + D/2) and assumes every band is
            # rotary: derive omega / attention scaling from the model's RoPE and
            # refuse models whose bands this layout cannot express.
            band = self._model_band_table(head_dim=2 * freq_count)
            if band is None:
                base = 10000.0
                positions = torch.arange(0, 2 * freq_count, 2, dtype=torch.float32)
                band = BandTable(
                    band_dims=half_style_band_dims(2 * freq_count),
                    omega=(1.0 / (base ** (positions / (2 * freq_count)))).clone(),
                    freq_scale_sq=torch.ones(freq_count),
                    head_dim=2 * freq_count,
                    rotary_dim=2 * freq_count,
                    kind="full_rotary",
                )
            elif not band.is_half_style_full_rotary:
                raise ValueError(
                    f"The official calibration layout assumes full half-style RoPE, but the model "
                    f"is {band.kind} (head_dim {band.head_dim}, rotary_dim {band.rotary_dim}); "
                    f"calibrate with qt-eval/tri/calibrate_tri.py (flat layout with a band table)"
                )
            omega = band.omega
            freq_scale_sq = band.freq_scale_sq
            logger.info(
                f"TriAttention: converted official calibration {self.calibration_path}"
                f" -> E_q[L={num_layers}, H={num_heads}, F={freq_count}]"
            )
        else:
            got = sorted(raw) if isinstance(raw, dict) else type(raw).__name__
            raise ValueError(
                f"Unrecognized calibration at {self.calibration_path}: expected the "
                f"official {{metadata, stats}} layout or "
                f"{sorted(_REQUIRED_CALIBRATION_KEYS)}; got {got}."
            )

        self._band = band
        self._freq_scale_sq = freq_scale_sq.to(dtype=torch.float32)
        self._omega = omega.to(dtype=torch.float32)
        # Pre-split query stats + MLR coefficient, shapes [L, H, F].
        self._calibration_q_real = e_q.real.to(torch.float32).contiguous()
        self._calibration_q_imag = e_q.imag.to(torch.float32).contiguous()
        self._calibration_mlr_coef = (
            e_q_norm.to(torch.float32) - e_q.abs().to(torch.float32)
        ).contiguous()

    # ---- budget accounting ----

    def _keep_count_for(self, prompt_length: int) -> Optional[int]:
        """Evictable tokens kept per round for a request, or None if it is exempt."""
        if self.evict_prompt:
            return self.budget
        if self.budget_includes_prompt:
            keep = self.budget - int(prompt_length)
            return keep if keep > 0 else None
        return self.budget

    def _pinned_length_for(self, prompt_length: int) -> int:
        return 0 if self.evict_prompt else int(prompt_length)

    # ---- framework hooks (call order) ----

    def on_request_init(self, request: "LlmRequest", **kwargs) -> None:
        """Grow scorer state only when this request raises its capacity high-water mark."""
        manager = self.kv_cache_manager
        prompt_length = int(request.py_prompt_len)
        request_id = request.py_request_id
        keep = self._keep_count_for(prompt_length)
        if keep is None:
            # Paper accounting with a prompt that already fills the budget: the
            # reference truncates the prompt; we keep the request dense instead.
            self._exempt_requests.add(request_id)
            self.stats["requests_exempt"] += 1
            logger.warning(
                f"TriAttention: request {request_id} prompt ({prompt_length} tokens) is not "
                f"shorter than budget {self.budget} under budget_includes_prompt; running it dense"
            )
            return
        max_decode_tokens = min(
            int(request.py_max_new_tokens),
            max(int(manager.max_seq_len) - prompt_length, 0),
        )
        pinned = self._pinned_length_for(prompt_length)
        if self._hf_cadence:
            # First round when the evictable window reaches keep + beta.
            first_evict_step = max(keep + self.beta - (prompt_length - pinned), 1)
        else:
            first_evict_step = (self.budget // self.beta + 1) * self.beta
        if max_decode_tokens < first_evict_step:
            return
        self._phase.reserve(prompt_length + max_decode_tokens + 1)
        if self._use_triton:
            return
        max_source_tokens = prompt_length + min(max_decode_tokens, self._selection_width_capacity)
        if max_source_tokens <= self._score_token_capacity:
            return

        # CuTe launches capture score buffers; retire the old capacity before replacing it.
        if self._launch_score is not None:
            self._compaction_done_event.synchronize()

        new_score_capacity = next_positive_power_of_2(max(max_source_tokens, 1024))
        new_score_capacity = min(new_score_capacity, int(manager.max_seq_len))
        score_tile_size = max(64, int(manager.tokens_per_block))
        new_score_capacity = triton.cdiv(new_score_capacity, score_tile_size) * score_tile_size
        self._build_score_runtime(score_token_capacity=new_score_capacity)

    def on_generation_step_begin(self, scheduled_batch: "ScheduledRequests", **kwargs) -> None:
        """Remember the next batch: overlap prepares it before updating the previous batch."""
        self._prepared_generation_batch = scheduled_batch

    def on_generation_step_end(self, scheduled_batch: "ScheduledRequests", **kwargs) -> None:
        """Compact after native KV-cache updates finalize the iteration.

        KVCacheManagerV2 must run first so capacity includes the written token and any rewind.
        """
        self._evict_due_requests(scheduled_batch)

    def on_request_finish(self, request: "LlmRequest", **kwargs) -> None:
        request_id = request.py_request_id
        self._exempt_requests.discard(request_id)
        rounds = self._request_rounds.pop(request_id, None)
        self.stats["requests_finished"] += 1
        if rounds:
            self.stats["requests_compacted"] += 1
            logger.info(
                f"TriAttention: request {request_id} finished after {len(rounds)} eviction rounds, "
                f"{sum(rounds)} tokens evicted, {int(request.py_num_compressed_tokens)} compressed; "
                f"totals rounds={self.stats['rounds']} evicted={self.stats['evicted_tokens']} "
                f"compacted_requests={self.stats['requests_compacted']} exempt={self.stats['requests_exempt']}"
            )

    # ---- eviction round ----

    def _evict_due_requests(
        self,
        scheduled_batch: "ScheduledRequests",
    ) -> None:
        """Collect due requests, execute one eviction round, publish, and resize."""
        manager = self.kv_cache_manager
        eviction_requests: List[_EvictionRequest] = []
        # With overlap, the next batch reserves KV before the previous batch is
        # compacted. Those reserved slots are a byte-preserved tail, not score input.
        prepared_batch = self._prepared_generation_batch
        overlap_request_ids = (
            {request.py_request_id for request in prepared_batch.generation_requests}
            if prepared_batch is not None and prepared_batch is not scheduled_batch
            else set()
        )
        for request in scheduled_batch.generation_requests:
            if request.is_dummy or request.state in (
                LlmRequestState.GENERATION_COMPLETE,
                LlmRequestState.CONTEXT_INIT,
            ):
                continue
            request_id = request.py_request_id
            if request_id in self._exempt_requests:
                continue
            target_cache = manager.kv_cache_map.get(request_id)
            if target_cache is None or not target_cache.is_active:
                # Overlap scheduling may suspend a cache mid-flight; defer
                # this request (pre-launch) instead of failing the batch.
                continue
            draft_cache = None
            if self.has_independent_draft_kv_cache:
                # A missing draft cache is a wiring bug: keep the precise KeyError.
                draft_cache = self.draft_kv_cache_manager.kv_cache_map[request_id]
                if not draft_cache.is_active:
                    continue
            target_tail_length = self._num_extra_kv_tokens + (
                self._overlap_tail_length if request_id in overlap_request_ids else 0
            )
            source_length = int(target_cache.capacity) - target_tail_length
            if source_length < target_cache.history_length:
                raise RuntimeError(
                    f"Request {request_id} KV length {source_length} is below "
                    f"finalized history {target_cache.history_length}"
                )
            prompt_length = int(request.py_prompt_len)
            keep_count = self._keep_count_for(prompt_length)
            if keep_count is None:
                continue
            pinned_length = self._pinned_length_for(prompt_length)
            # Restore the logical length from the physical cache and the
            # eviction count already published to the model runtime.
            compressed_tokens = int(request.py_num_compressed_tokens)
            logical_source_length = source_length + compressed_tokens
            confirmed_tokens = logical_source_length - prompt_length
            window = source_length - pinned_length
            if self._hf_cadence:
                # Paper trigger: compress once the evictable cache reaches keep + beta.
                if window < keep_count + self.beta:
                    continue
            else:
                # The last compact ended at budget + compressed_tokens. This
                # watermark catches a beta boundary deferred by cache suspension.
                if (self.budget + compressed_tokens) // self.beta >= (
                    confirmed_tokens // self.beta
                ):
                    continue
                if source_length <= prompt_length + self.budget:
                    # Selection would be an identity: nothing to evict yet.
                    continue
            if window > self._selection_width_capacity:
                raise RuntimeError(
                    f"Request {request_id} TriAttention selection width "
                    f"{window} exceeds compiled capacity "
                    f"{self._selection_width_capacity}"
                )
            eviction_requests.append(
                _EvictionRequest(
                    request=request,
                    target_cache=target_cache,
                    draft_cache=draft_cache,
                    source_length=source_length,
                    target_tail_length=target_tail_length,
                    pinned_length=pinned_length,
                    keep_count=keep_count,
                )
            )
        if not eviction_requests:
            return

        self._execute_eviction_round(eviction_requests)
        self.stats["rounds"] += 1
        for item in eviction_requests:
            pinned, keep = self._resolved_accounting(item)
            evicted = item.source_length - pinned - keep
            # The manager's only channel to the runtime (feeds num_cached_tokens_per_seq).
            item.request.py_num_compressed_tokens += evicted
            self.stats["evicted_tokens"] += evicted
            self._request_rounds.setdefault(item.request.py_request_id, []).append(evicted)
        self._resize_compacted_caches(eviction_requests)

    def _resolved_accounting(self, item: _EvictionRequest) -> Tuple[int, int]:
        """(pinned prefix length, evictable tokens kept) with upstream defaults for None."""
        pinned = (
            int(item.request.py_prompt_len)
            if item.pinned_length is None
            else int(item.pinned_length)
        )
        keep = self.budget if item.keep_count is None else int(item.keep_count)
        return pinned, keep

    def _execute_eviction_round(
        self,
        eviction_requests: Sequence[_EvictionRequest],
    ) -> None:
        """Score, select, and compact one due request group (chunked to the round capacity)."""
        capacity = getattr(self, "_round_capacity", None) or len(eviction_requests)
        stats = getattr(self, "stats", None)
        for start in range(0, len(eviction_requests), capacity):
            self._execute_round_chunk(eviction_requests[start : start + capacity])
            if stats is not None:
                stats["round_chunks"] += 1

    def _execute_round_chunk(
        self,
        eviction_requests: Sequence[_EvictionRequest],
    ) -> None:
        manager = self.kv_cache_manager
        draft_manager = self.draft_kv_cache_manager
        stream = torch.cuda.current_stream(self._block_offsets_device.device)
        # PyExecutor already joins its execution stream before the final
        # compression resource update, so the round can use caller current.
        try:
            request_ids = [item.request.py_request_id for item in eviction_requests]
            logical_source_lengths = [
                item.source_length + int(item.request.py_num_compressed_tokens)
                for item in eviction_requests
            ]
            accounting = [self._resolved_accounting(item) for item in eviction_requests]
            pinned_lengths = [pinned for pinned, _ in accounting]
            source_lengths = [item.source_length for item in eviction_requests]
            keep_counts = [keep for _, keep in accounting]
            dense_move_offsets, swa_move_offsets, draft_move_offsets = (
                self._compute_compaction_move_offsets(eviction_requests)
            )
            metadata_rows = (
                logical_source_lengths,
                source_lengths,
                pinned_lengths,
                dense_move_offsets,
                swa_move_offsets,
                draft_move_offsets,
                keep_counts,
            )
            # CPU may rewrite pinned staging only after its prior H2D completes.
            self._staging_reuse_event.synchronize()
            host_table = self._request_metadata_host_np
            for row, values in enumerate(metadata_rows):
                if values is not None and row < host_table.shape[0]:
                    host_table[row, : len(values)] = values
            # Native compaction keeps fixed-capacity metadata views; make
            # their unused request rows explicit no-ops.
            host_table[:3, len(eviction_requests) :] = 0
            if host_table.shape[0] > 6:
                host_table[6, len(eviction_requests) :] = 0
            try:
                self._stage_block_offset_snapshot(
                    manager,
                    request_ids,
                    self._block_offsets_host,
                    self._block_offsets_device,
                )
                if draft_manager is not None:
                    self._stage_block_offset_snapshot(
                        draft_manager,
                        request_ids,
                        self._draft_block_offsets_host,
                        self._draft_block_offsets_device,
                    )
                self._request_metadata_device.copy_(self._request_metadata_host, non_blocking=True)
            finally:
                self._staging_reuse_event.record(stream)

            request_count = len(eviction_requests)
            union = self.eviction_mode == "union"
            # In-place refresh: the compiled score launches captured these pointers.
            gather_mean_phase(
                self._logical_source_lengths_device,
                self._phase.cos,
                self._phase.sin,
                self._source_lengths_device,
                self._pinned_lengths_device,
                self._mean_cos,
                self._mean_sin,
                self._decode_lengths_device,
                self._swa_destination_bases,
                request_count=request_count,
                swa_rebase_delta=self._swa_rebase_delta,
            )
            if self._use_triton:
                self._triton_score.launch(request_count)
                reduce_scores(
                    self._triton_score.score_scratch,
                    self._decode_lengths_device,
                    self._row_mean,
                    self._row_inv_std,
                    self._selection_scores_rows,
                    self._selection_row_lengths,
                    request_count=request_count,
                    num_layers=self._num_layers,
                    num_q_heads=self._num_q_heads,
                    num_kv_heads=self._num_kv_heads,
                    width=self._selection_width_capacity,
                    mode=self.eviction_mode,
                    normalize=self.normalize_scores,
                )
            else:
                self._launch_score(request_count)
            if union and self._union_tp_mapping is not None:
                # Max is order-free, so every TP rank keeps the same ordinals.
                gathered = allgather(
                    self._selection_scores_rows[:request_count],
                    self._union_tp_mapping,
                    dim=0,
                )
                fold_union_ranks(
                    gathered,
                    self._selection_scores_rows,
                    request_count=request_count,
                )
            if not union and not self._use_triton:
                reduce_per_head_scores(
                    self._score_scratch,
                    self._decode_lengths_device,
                    self._pinned_lengths_device,
                    self._row_mean,
                    self._row_inv_std,
                    self._selection_scores_rows,
                    self._selection_row_lengths,
                    request_count=request_count,
                    padded_head_columns=PADDED_HEAD_COLUMNS,
                    score_token_capacity=self._score_token_capacity,
                    per_layer=self.eviction_mode == "per_layer_perhead",
                    normalize_scores=self.normalize_scores,
                )
            self._select_kept_ordinals(request_count)
            if _DUMP_DIR:
                self._dump_round(eviction_requests, request_count)
            if self._use_triton:
                self._compact_triton_path(request_count)
            else:
                compact(self._compaction_params, request_count)
        finally:
            # Target and draft V2 managers share this execution stream.
            self._compaction_done_event.record(stream)
            if manager._stream != stream:
                manager._stream.wait_event(self._compaction_done_event)

    def _dump_round(
        self, eviction_requests: Sequence[_EvictionRequest], request_count: int
    ) -> None:
        """Debug: save the round's inputs and decisions (env TRI_DUMP_DIR) for offline fidelity checks."""
        import os

        self._dump_rounds_seen = getattr(self, "_dump_rounds_seen", 0) + 1
        if self._dump_rounds_seen > _DUMP_MAX_ROUNDS:
            return
        torch.cuda.synchronize(self._block_offsets_device.device)
        os.makedirs(_DUMP_DIR, exist_ok=True)
        layout = self._target_layout
        pools = layout["layer_pools"]
        scored = list(layout["dense_layers"])
        pool_ids = layout["layer_pool_ids"]
        tokens_per_block = int(pools[scored[0]].shape[3])
        rows = self._selection_rows_per_request
        for i, item in enumerate(eviction_requests[:request_count]):
            pinned, keep = self._resolved_accounting(item)
            blocks = (
                item.source_length + item.target_tail_length + tokens_per_block - 1
            ) // tokens_per_block
            keys = []
            for layer in scored:
                entries = self._block_offsets_device[pool_ids[layer], i, 0, :blocks].to(torch.long)
                pages = entries // 2
                gathered = pools[layer].index_select(0, pages)[:, 0].permute(1, 0, 2, 3)
                gathered = gathered.reshape(
                    int(pools[layer].shape[2]), -1, int(pools[layer].shape[4])
                )
                keys.append(gathered[:, : item.source_length].clone().cpu())
            payload = dict(
                request_id=int(item.request.py_request_id),
                round_index=self._dump_rounds_seen,
                prompt_len=int(item.request.py_prompt_len),
                compressed_tokens=int(item.request.py_num_compressed_tokens),
                source_length=int(item.source_length),
                logical_length=int(item.source_length + int(item.request.py_num_compressed_tokens)),
                pinned_length=int(pinned),
                keep_count=int(keep),
                tail=int(item.target_tail_length),
                scored_global_layers=[int(self._global_layers[layer]) for layer in scored],
                keys=keys,
                kept_ordinals=self._kept_ordinal_rows[i * rows : (i + 1) * rows, :keep]
                .clone()
                .cpu(),
                selection_scores=self._selection_scores_rows[
                    i * rows : (i + 1) * rows, : item.source_length - pinned
                ]
                .clone()
                .cpu(),
                eviction_mode=self.eviction_mode,
                scorer="triton" if self._use_triton else "cute",
            )
            torch.save(
                payload,
                os.path.join(
                    _DUMP_DIR, f"round{self._dump_rounds_seen:03d}_req{payload['request_id']}.pt"
                ),
            )
        logger.info(
            f"TriAttention: dumped round {self._dump_rounds_seen} ({request_count} requests) to {_DUMP_DIR}"
        )

    def _compute_compaction_move_offsets(
        self,
        eviction_requests: Sequence[_EvictionRequest],
    ) -> Tuple[List[int], Optional[List[int]], Optional[List[int]]]:
        """Build padded cumulative dense, SWA, and draft move offsets."""

        def cumulative_offsets(move_counts: List[int]) -> List[int]:
            offsets = [0]
            for count in move_counts:
                offsets.append(offsets[-1] + count)
            offsets.extend(offsets[-1:] * (self._request_capacity - len(move_counts)))
            return offsets

        tails = [int(item.target_tail_length) for item in eviction_requests]
        accounting = [self._resolved_accounting(item) for item in eviction_requests]
        keeps = [keep for _, keep in accounting]
        if self._holefill:
            # Hole filling moves only the evicted count (+ tail) per request, not the kept count.
            dense_counts = [
                max(int(item.source_length) - pinned - keep, 0) + tail
                for item, (pinned, keep), tail in zip(eviction_requests, accounting, tails)
            ]
        else:
            dense_counts = [keep + tail for keep, tail in zip(keeps, tails)]
        dense_offsets = cumulative_offsets(dense_counts)
        swa_offsets = None
        if self._swa_window is not None:
            swa_offsets = cumulative_offsets([self._swa_window + tail for tail in tails])
        draft_offsets = None
        if self.has_independent_draft_kv_cache:
            draft_offsets = cumulative_offsets(
                [keep + self._draft_protected_tail_capacity for keep in keeps]
            )
        return dense_offsets, swa_offsets, draft_offsets

    def _stage_block_offset_snapshot(
        self,
        manager: KVCacheManagerV2,
        request_ids: List[int],
        host_block_offsets: torch.Tensor,
        device_block_offsets: torch.Tensor,
    ) -> None:
        """Snapshot host block offsets before their asynchronous device copy."""
        manager.index_mapper.gather_k_block_offsets(
            manager.host_kv_cache_block_offsets,
            host_block_offsets,
            request_ids,
            host_block_offsets.shape[-1],
        )
        copy_batch_block_offsets_to_device(
            host_block_offsets,
            device_block_offsets,
            self._identity_copy_indices_host[: len(request_ids)],
            manager.index_scales,
            manager.kv_offset,
            torch.cuda.current_stream(device_block_offsets.device).cuda_stream,
        )

    def _select_kept_ordinals(self, request_count: int) -> None:
        """Select top-k tokens and settle score ties into kept-ordinal rows."""
        if self._use_triton:
            select_and_settle(
                self._selection_scores_rows,
                self._selection_row_lengths,
                self._pinned_lengths_device,
                self._keep_counts_device,
                self._kept_ordinal_rows,
                self._thresholds,
                request_count=request_count,
                selection_rows_per_request=self._selection_rows_per_request,
                keep_capacity=self.budget,
            )
            return
        rows = request_count * self._selection_rows_per_request
        # The trailing 1 is next_n: decode scores one query token per request.
        self._selection_top_k(
            self._selection_scores_rows[:rows],
            self._provisional_rows[:rows],
            is_prefill=False,
            sequence_lengths=self._selection_row_lengths[:rows],
            scan_lengths=self._selection_row_lengths[:rows],
            next_n=1,
        )
        settle_ties(
            self._selection_scores_rows,
            self._selection_row_lengths,
            self._pinned_lengths_device,
            self._provisional_rows,
            self._kept_ordinal_rows,
            request_count=request_count,
            selection_rows_per_request=self._selection_rows_per_request,
        )

    def _compact_triton_path(self, request_count: int) -> None:
        """Pack per-request move sources (per-request keep counts) and move pages."""
        if self._holefill_plan is not None:
            # Hole filling: only the kept rows above ``pinned + keep`` and the tail move (~beta rows
            # per (request, head, layer)); one pack launch + one move launch per pool group.
            self._holefill_plan.compact(self._keep_counts_device, request_count=request_count)
            if self._compactors_used is None:
                self._compactors_used = ("holefill",)
                logger.info(f"TriAttention compaction movers: {self._compactors_used}")
            return
        for cache_params in self._compaction_params:
            pack_move_sources(
                self._kept_ordinal_rows,
                cache_params.pack_args[1],  # valid_seq_lens
                self._keep_counts_device,
                cache_params.pack_args[2],  # dense_move_offsets
                cache_params.pack_args[3],  # dense_move_indices
                request_count=request_count,
                decision_rows=cache_params.decision_rows,
                keep_capacity=self.budget,
                move_capacity=int(cache_params.pack_constexprs["MOVE_CAPACITY"]),
                num_kv_heads=int(cache_params.pack_constexprs["NUM_KV_HEADS"]),
            )
            used = compact_dispatch(
                cache_params.compact_args,
                request_count=request_count,
                compactor=self._compactor_choice,
            )
            if self._compactors_used is None:
                self._compactors_used = tuple(used)
                logger.info(f"TriAttention compaction movers: {self._compactors_used}")

    def _resize_compacted_caches(self, eviction_requests: Sequence[_EvictionRequest]) -> None:
        for item in eviction_requests:
            pinned, keep = self._resolved_accounting(item)
            target_capacity = pinned + keep + item.target_tail_length
            if not item.target_cache.resize(target_capacity, None):
                raise RuntimeError(
                    "Failed to resize compacted target KV cache for "
                    f"request {item.request.py_request_id} to "
                    f"{target_capacity} tokens"
                )
        if self.draft_kv_cache_manager is None:
            return
        for item in eviction_requests:
            pinned, keep = self._resolved_accounting(item)
            draft_capacity = pinned + keep + self._draft_protected_tail_capacity
            if not item.draft_cache.resize(draft_capacity, None):
                raise RuntimeError(
                    "Failed to resize compacted draft KV cache for "
                    f"request {item.request.py_request_id} to "
                    f"{draft_capacity} tokens"
                )

    # ---- persistent state + score runtime ----

    def _cute_geometry_supported(
        self, anchor_pool: torch.Tensor, num_q_heads: int
    ) -> Tuple[bool, str]:
        _, _, num_kv_heads, tokens_per_block, head_dim = (int(v) for v in anchor_pool.shape)
        num_freqs = head_dim // 2
        group = num_q_heads // num_kv_heads if num_kv_heads else 0
        reasons = []
        if num_freqs not in (32, 64):
            reasons.append(f"head_dim {head_dim}")
        if tokens_per_block not in (32, 128):
            reasons.append(f"tokens_per_block {tokens_per_block}")
        if group not in (4, 8):
            reasons.append(f"GQA group {group}")
        if self._band is not None and not self._band.is_half_style_full_rotary:
            reasons.append(f"band table {self._band.kind}")
        if self.evict_prompt:
            reasons.append("evict_prompt")
        if self.budget_includes_prompt:
            reasons.append("budget_includes_prompt")
        if anchor_pool.dtype != torch.bfloat16:
            reasons.append(f"dtype {anchor_pool.dtype}")
        return (not reasons, ", ".join(reasons))

    def _initialize_eviction_state(self) -> None:
        """Create manager-lifetime state once."""
        target_layout = self._create_kv_layout()
        draft_layout = (
            self._create_kv_layout(draft=True) if self.has_independent_draft_kv_cache else None
        )
        self._target_layout = target_layout
        self._draft_layout = draft_layout

        layer_pools = target_layout["layer_pools"]
        dense_layers = target_layout["dense_layers"]
        anchor_pool = layer_pools[dense_layers[0]]
        device = anchor_pool.device
        _, _, num_kv_heads, tokens_per_block, head_dim = anchor_pool.shape

        self._block_offsets_host = None
        self._block_offsets_device = None
        self._draft_block_offsets_host = None
        self._draft_block_offsets_device = None
        self._compactors_used = None

        global_layers = self._global_layers
        if global_layers and max(global_layers) >= self._calibration_q_real.shape[0]:
            raise ValueError(
                f"TriAttention calibration has {self._calibration_q_real.shape[0]} layers, "
                f"but this PP rank references global layer {max(global_layers)}"
            )
        if self._calibrated_layer_ids is not None:
            missing = [layer for layer in global_layers if layer not in self._calibrated_layer_ids]
            if missing:
                raise ValueError(
                    f"TriAttention calibration {self.calibration_path} has no statistics for "
                    f"attention layers {missing}; recalibrate"
                )
        if self._band is not None and self._band.head_dim != int(head_dim):
            raise ValueError(
                f"TriAttention calibration head_dim {self._band.head_dim} does not match the "
                f"KV pool head_dim {int(head_dim)}"
            )
        layer_ids = torch.as_tensor(
            global_layers,
            device=self._calibration_q_real.device,
            dtype=torch.long,
        )
        q_real = self._calibration_q_real.index_select(0, layer_ids)
        q_imag = self._calibration_q_imag.index_select(0, layer_ids)
        mlr_coef = self._calibration_mlr_coef.index_select(0, layer_ids)
        if bool((mlr_coef.abs().sum(dim=(1, 2)) + q_real.abs().sum(dim=(1, 2)) == 0).any()):
            zero_layers = [
                global_layers[i]
                for i in range(len(global_layers))
                if float(mlr_coef[i].abs().sum() + q_real[i].abs().sum()) == 0.0
            ]
            raise ValueError(
                f"TriAttention calibration rows are all zero for scored layers {zero_layers}"
            )
        mapping = self.kv_cache_manager.mapping
        tp_size = 1 if mapping.enable_attention_dp else int(mapping.tp_size)
        if tp_size > 1:
            local_q_heads = int(q_real.shape[1]) // tp_size
            heads = slice(mapping.tp_rank * local_q_heads, (mapping.tp_rank + 1) * local_q_heads)
            q_real, q_imag, mlr_coef = q_real[:, heads], q_imag[:, heads], mlr_coef[:, heads]
        q_real, q_imag, mlr_coef, self._freq_scale_sq = (
            tensor.to(device=device, dtype=torch.float32).contiguous()
            for tensor in (q_real, q_imag, mlr_coef, self._freq_scale_sq)
        )
        self._union_tp_mapping = (
            mapping if (self.eviction_mode == "union" and tp_size > 1) else None
        )
        num_q_heads = int(q_real.shape[1])
        num_freqs = int(q_real.shape[2])
        if num_q_heads % int(num_kv_heads):
            raise ValueError(
                f"TriAttention: {num_q_heads} local query heads do not divide into "
                f"{int(num_kv_heads)} KV heads"
            )
        self._score_q_real = q_real
        self._score_q_imag = q_imag
        self._score_mlr_coef = mlr_coef

        self._phase = _MeanPhaseTable(self._omega, device, offsets=self._offsets)
        self._num_layers = len(dense_layers)
        self._num_q_heads = num_q_heads
        self._num_kv_heads = int(num_kv_heads)

        # Scorer selection.
        cute_ok, cute_reason = self._cute_geometry_supported(anchor_pool, num_q_heads)
        if self.scorer_choice == "cute":
            if not cute_ok:
                raise ValueError(
                    f"TriAttention scorer='cute' cannot serve this configuration: {cute_reason}"
                )
            self._use_triton = False
        elif self.scorer_choice == "triton":
            self._use_triton = True
        else:
            self._use_triton = not cute_ok
        if self._use_triton and self._swa_layers:
            raise NotImplementedError("the Triton TriAttention path does not support SWA layers")
        if self._use_triton and self.has_independent_draft_kv_cache:
            raise NotImplementedError(
                "the Triton TriAttention path does not support a draft KV cache"
            )
        # Mover on the Triton path: auto = hole filling; TRI_COMPACTOR=holefill|triton|native
        # (the two shift movers) for A/B runs. The CuTe path always compacts with the native op.
        self._compactor_choice = os.environ.get("TRI_COMPACTOR", "auto")
        if self._compactor_choice not in ("auto", "holefill", "triton", "native"):
            raise ValueError(
                f"TRI_COMPACTOR={self._compactor_choice!r}: expected auto, holefill, triton or native"
            )

        # Round chunking: the Triton scratch is [Hkv * G, chunk * L, W] fp32.
        if self._use_triton:
            per_request = (
                self._num_kv_heads * (num_q_heads // self._num_kv_heads) * self._num_layers
            )
            per_request *= self._selection_width_capacity * 4
            self._round_capacity = max(
                1, min(self._request_capacity, _TRITON_ROUND_SCRATCH_BYTES // per_request)
            )
        else:
            self._round_capacity = self._request_capacity

        self._allocate_metadata_buffers(
            device,
            num_freqs=num_freqs,
        )
        self._allocate_selection_buffers(device, tp_size=tp_size)

        self._compaction_params = ()
        self._score_scratch = None
        self._score_token_capacity = 0
        self._launch_score = None
        self._triton_score = None

        self._staging_reuse_event = torch.cuda.Event()
        self._staging_reuse_event.record(torch.cuda.current_stream(device))
        self._compaction_done_event = torch.cuda.Event()
        self._compaction_done_event.record(torch.cuda.current_stream(device))

        if self._use_triton:
            self._build_triton_runtime()

        native = native_compaction_supported(anchor_pool)
        if self._use_triton:
            mover = "holefill" if self._holefill else ("native" if native else "triton")
        else:
            mover = "native" if native else "triton"
        logger.info(
            f"TriAttention configured: scorer={'triton' if self._use_triton else 'cute'}"
            f"{'' if cute_ok else f' (cute unavailable: {cute_reason})'}, mode={self.eviction_mode}, "
            f"budget={self.budget}, beta={self.beta}, evict_prompt={self.evict_prompt}, "
            f"budget_includes_prompt={self.budget_includes_prompt}, {self._num_q_heads}q/"
            f"{self._num_kv_heads}kv heads, {num_freqs} bands "
            f"({self._band.kind if self._band else 'implicit'}, rotary_dim "
            f"{self._band.rotary_dim if self._band else 2 * num_freqs}), head_dim {int(head_dim)}, "
            f"{int(tokens_per_block)}-token pages, {self._num_layers} scored layers, "
            f"round capacity {self._round_capacity} of {self._request_capacity}, "
            f"compaction {mover}"
        )

    def _allocate_metadata_buffers(
        self,
        device: torch.device,
        *,
        num_freqs: int,
    ) -> None:
        """Allocate fixed manager-lifetime host staging and device metadata."""
        row_count = 7
        request_capacity = self._request_capacity
        self._request_metadata_host = torch.empty(
            (row_count, request_capacity + 1),
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self._request_metadata_host_np = self._request_metadata_host.numpy()
        self._identity_copy_indices_host = torch.arange(
            request_capacity,
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self._request_metadata_device = torch.zeros(
            (row_count, request_capacity + 1), dtype=torch.int32, device=device
        )
        self._logical_source_lengths_device = self._request_metadata_device[0, :request_capacity]
        self._source_lengths_device = self._request_metadata_device[1, :request_capacity]
        # Row 2 holds the pinned prefix length (the prompt, or 0 under evict_prompt).
        self._pinned_lengths_device = self._request_metadata_device[2, :request_capacity]
        self._dense_move_offsets_device = self._request_metadata_device[3]
        self._swa_move_offsets_device = self._request_metadata_device[4]
        self._draft_move_offsets_device = self._request_metadata_device[5]
        self._keep_counts_device = self._request_metadata_device[6, :request_capacity]

        self._swa_destination_bases = (
            torch.empty_like(self._pinned_lengths_device) if self._swa_window is not None else None
        )
        self._swa_rebase_delta = (
            self.budget - self._swa_window if self._swa_window is not None else 0
        )
        self._mean_cos = torch.empty(
            (request_capacity, num_freqs), dtype=torch.float32, device=device
        )
        self._mean_sin = torch.empty_like(self._mean_cos)

    # Upstream name kept for the CuTe path and tests.
    @property
    def _prompt_lengths_device(self) -> torch.Tensor:
        return self._pinned_lengths_device

    @_prompt_lengths_device.setter
    def _prompt_lengths_device(self, value: torch.Tensor) -> None:
        self._pinned_lengths_device = value

    def _allocate_selection_buffers(self, device: torch.device, *, tp_size: int) -> None:
        """Allocate fixed manager-lifetime TopK inputs and outputs."""
        request_capacity = self._request_capacity
        rows_capacity = self._round_capacity if self._use_triton else request_capacity
        selection_width = self._selection_width_capacity
        union = self.eviction_mode == "union"
        self._selection_rows_per_request = (
            1
            if union
            else self._num_kv_heads
            * (self._num_layers if self.eviction_mode == "per_layer_perhead" else 1)
        )
        selection_rows = rows_capacity * self._selection_rows_per_request
        selection_rect = selection_rows * selection_width
        if union:
            selection_rect = max(
                selection_rect,
                tp_size * rows_capacity * selection_width,
            )
        if selection_rect >= 2**31:
            raise ValueError(f"selection rectangle overflows 32-bit indexing: {selection_rect}")

        self._decode_lengths_device = torch.full(
            (request_capacity,), selection_width, dtype=torch.int32, device=device
        )
        score_shape = (rows_capacity, self._num_layers, self._num_q_heads, 1)
        if union and not self._use_triton:
            self._selection_scores_rows = torch.empty(
                (rows_capacity, selection_width),
                dtype=torch.float32,
                device=device,
            )
            self._selection_row_lengths = self._decode_lengths_device
            self._row_mean = None
            self._row_inv_std = None
        else:
            self._row_mean = torch.empty(score_shape, dtype=torch.float32, device=device)
            self._row_inv_std = torch.empty_like(self._row_mean)
            self._selection_scores_rows = torch.empty(
                (selection_rows, selection_width),
                dtype=torch.float32,
                device=device,
            )
            self._selection_row_lengths = torch.full(
                (selection_rows,),
                selection_width,
                dtype=torch.int32,
                device=device,
            )

        if self._use_triton:
            self._selection_top_k = None
            self._provisional_rows = None
            self._thresholds = torch.empty((selection_rows,), dtype=torch.float32, device=device)
        else:
            self._selection_top_k = TopK(
                self.budget,
                decode_implementation=TopKImplementation.CUTE_DSL_RADIX,
            )
            self._provisional_rows = torch.zeros(
                (selection_rows, self.budget), dtype=torch.int32, device=device
            )
            self._thresholds = None
        self._kept_ordinal_rows = torch.zeros(
            (selection_rows, self.budget), dtype=torch.int32, device=device
        )

    def _build_triton_runtime(self) -> None:
        """Bind the generic Triton scorer and the compaction plan once (no regrowth)."""
        dense_layer = self._target_layout["dense_layers"][0]
        anchor_pool = self._target_layout["layer_pools"][dense_layer]
        round_capacity = self._round_capacity
        block_offsets_host, block_offsets_device = _allocate_block_offset_snapshot(
            self.kv_cache_manager,
            anchor_pool,
            request_capacity=round_capacity,
            token_capacity=self._max_seq_len + self._protected_tail_capacity,
        )
        band_dims = (
            self._band.band_dims
            if self._band is not None
            else half_style_band_dims(2 * int(self._score_q_real.shape[2]))
        )
        self._triton_score = TritonScorePipeline(
            self._target_layout,
            block_offsets=block_offsets_device,
            source_lengths=self._source_lengths_device[:round_capacity],
            pinned_lengths=self._pinned_lengths_device[:round_capacity],
            mean_cos=self._mean_cos,
            mean_sin=self._mean_sin,
            q_real=self._score_q_real,
            q_imag=self._score_q_imag,
            mlr_coef=self._score_mlr_coef,
            freq_scale_sq=self._freq_scale_sq,
            band_dims=band_dims,
            selection_width=self._selection_width_capacity,
            round_capacity=round_capacity,
        )
        compaction_params = [
            build_compaction_params(
                self._target_layout,
                block_offsets=block_offsets_device,
                kept_ordinals=self._kept_ordinal_rows,
                source_lengths=self._source_lengths_device[:round_capacity],
                dense_destination_bases=self._pinned_lengths_device[:round_capacity],
                dense_move_offsets=self._dense_move_offsets_device[: round_capacity + 1],
                protected_tail_capacity=self._protected_tail_capacity,
            )
        ]
        self._holefill = self._compactor_choice in ("auto", "holefill")
        self._holefill_plan = None
        if self._holefill:
            self._holefill_plan = build_holefill_plan(
                self._target_layout,
                block_offsets=block_offsets_device,
                kept_ordinals=self._kept_ordinal_rows,
                source_lengths=self._source_lengths_device[:round_capacity],
                dense_destination_bases=self._pinned_lengths_device[:round_capacity],
                dense_move_offsets=self._dense_move_offsets_device[: round_capacity + 1],
                protected_tail_capacity=self._protected_tail_capacity,
                selection_width=self._selection_width_capacity,
            )
        self._block_offsets_host = block_offsets_host
        self._block_offsets_device = block_offsets_device
        self._compaction_params = tuple(compaction_params)
        self._score_token_capacity = self._selection_width_capacity

    def _build_score_runtime(
        self,
        *,
        score_token_capacity: int,
    ) -> None:
        """Build one CuTe scorer span and refresh its page-table bindings."""
        dense_layer = self._target_layout["dense_layers"][0]
        anchor_pool = self._target_layout["layer_pools"][dense_layer]
        request_capacity = self._request_capacity
        block_offsets_host, block_offsets_device = _allocate_block_offset_snapshot(
            self.kv_cache_manager,
            anchor_pool,
            request_capacity=request_capacity,
            token_capacity=score_token_capacity + self._protected_tail_capacity,
        )
        draft_block_offsets_host = None
        draft_block_offsets_device = None
        if self._draft_layout is not None:
            draft_anchor_pool = self._draft_layout["layer_pools"][0]
            draft_block_offsets_host, draft_block_offsets_device = _allocate_block_offset_snapshot(
                self.draft_kv_cache_manager,
                draft_anchor_pool,
                request_capacity=request_capacity,
                token_capacity=(score_token_capacity + self._draft_protected_tail_capacity),
            )

        score_scratch, launch_score = build_score_pipeline(
            self._target_layout,
            block_offsets=block_offsets_device,
            source_lengths=self._source_lengths_device,
            prompt_lengths=self._pinned_lengths_device,
            mean_cos=self._mean_cos,
            mean_sin=self._mean_sin,
            q_real=self._score_q_real,
            q_imag=self._score_q_imag,
            mlr_coef=self._score_mlr_coef,
            freq_scale_sq=self._freq_scale_sq,
            score_token_capacity=score_token_capacity,
            union_scores=(self._selection_scores_rows if self.eviction_mode == "union" else None),
        )

        compaction_params = [
            build_compaction_params(
                self._target_layout,
                block_offsets=block_offsets_device,
                kept_ordinals=self._kept_ordinal_rows,
                source_lengths=self._source_lengths_device,
                dense_destination_bases=self._pinned_lengths_device,
                dense_move_offsets=self._dense_move_offsets_device,
                protected_tail_capacity=self._protected_tail_capacity,
                swa_move_offsets=self._swa_move_offsets_device,
                swa_destination_bases=self._swa_destination_bases,
            )
        ]
        if self._draft_layout is not None:
            compaction_params.append(
                build_compaction_params(
                    self._draft_layout,
                    block_offsets=draft_block_offsets_device,
                    kept_ordinals=self._kept_ordinal_rows,
                    source_lengths=self._source_lengths_device,
                    dense_destination_bases=self._pinned_lengths_device,
                    dense_move_offsets=self._draft_move_offsets_device,
                    protected_tail_capacity=self._draft_protected_tail_capacity,
                )
            )

        # Publish new score state only after every allocation and compile succeeds.
        self._block_offsets_host = block_offsets_host
        self._block_offsets_device = block_offsets_device
        self._draft_block_offsets_host = draft_block_offsets_host
        self._draft_block_offsets_device = draft_block_offsets_device
        self._score_scratch = score_scratch
        self._score_token_capacity = score_token_capacity
        self._launch_score = launch_score
        self._compaction_params = tuple(compaction_params)

    def _create_kv_layout(self, *, draft: bool = False) -> Dict[str, object]:
        """Resolve one manager-lifetime V2 pool layout."""
        manager = self.draft_kv_cache_manager if draft else self.kv_cache_manager

        if draft:
            global_layers = [int(layer) for layer in manager.pp_layers]
            # The draft is never scored: all draft layers compact as dense.
            dense_layers: List[int] = list(range(len(global_layers)))
            swa_layers: List[int] = []
            swa_window: Optional[int] = None
        else:
            global_layers = self._global_layers
            dense_layers = self._dense_layers
            swa_layers = self._swa_layers
            swa_window = self._swa_window
        layer_pools = [manager.get_buffers(layer, kv_layout="HND") for layer in global_layers]
        # Canonical pool IDs come from V2; its lookup errors are the precise ones.
        layer_offsets = manager.layer_offsets
        layer_to_pool = manager.layer_to_pool_mapping_dict
        layer_pool_ids = tuple(
            int(layer_to_pool[layer_offsets[global_layer]]) for global_layer in global_layers
        )
        return dict(
            layer_pools=layer_pools,
            dense_layers=dense_layers,
            swa_layers=swa_layers,
            swa_window=swa_window,
            layer_pool_ids=layer_pool_ids,
        )
