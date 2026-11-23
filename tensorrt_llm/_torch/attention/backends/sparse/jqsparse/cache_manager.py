# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 cache managers holding a packed NVFP4 KV cache for Jet-QSparse.

Every attention layer's K and V pages hold NVFP4 rows instead of bf16 rows: per token and KV head,
``D/2`` bytes of E2M1 codes, ``D/16`` E4M3 block scales and one fp32 global scale
(``jqs_row_bytes``: 148 B at D=256, 76 B at D=128, against 512 / 256 B of bf16 -- 3.46x / 3.37x
smaller). The page is the selection block: ``tokens_per_block`` must be 128. Only the byte size of
the K/V roles changes (``get_layer_bytes_per_token``), so the V2 storage, block tables, page-index
conversion and pool mapping are the standard ones; the dense attention op never touches these
layers (``JQSparseHooks`` serves prefill and decode), and ``get_buffers`` refuses the bf16 view.
With ``ranking="cen16"`` every attention layer also registers a V2 extra buffer of per-block key
summaries (``summary.py``: 8 NVFP4-packed sub-centroid rows per block and KV head, ``JQS_SUMMARY_ROLE``), indexed by
the same slot ids as the K/V pages and counted in the cache cost.

With ``bf16_blocks`` (any choice but ``"none"``) every attention layer also owns a bf16 SIDE BUFFER ``[slots, NBUF, 2,
KV, 128, D]`` (``bf16_blocks.py``; ``NBUF = 1 + W`` blocks: block 0 and a ring of the W most recent blocks,
``params.bf16_layout``): ``sink_current`` keeps block 0 and the current block of each request, at most 2 x 128 tokens per
request and layer, ``sink_window`` R keeps (R + 2) x 128 tokens. It is
per REQUEST, not per block -- a V2 extra buffer (``BufferConfig``) is a page of every block (the summaries' mechanism),
which for bf16 K/V would cost 3.4x the NVFP4 pool and undo the memory saving -- so the manager allocates it once next to
the pool, one slot per V2 IndexMapper index (the request's stable index while its KV cache lives; the metadata maps
each batch row to it every step, ``jqs_bf16_slots``). It is a torch allocation made when the manager is built, so the
KV-capacity estimation (which builds a manager of the same capacity before its profiling forward) counts it as
non-pool memory. Block reuse, disaggregated KV transfer and KV connectors are refused with it: a prefix restored
from elsewhere would have no bf16 copy.

``prefill="fp8"`` (``prefill_fp8.py``): the manager also owns the TRANSIENT FP8 KV arena (``jqs_prefill_arena``)
that holds a request's K/V while it is in its context phase. It is real pool memory, accounted in the KV-cache
budget: its bytes are carved out of ``max_gpu_total_bytes`` before the V2 base manager maps its pool, so the NVFP4
pool shrinks by the arena and the total stays inside the budget the KV-cache estimation computed (one
``JQS_FP8_MEMORY`` line at init: the quota before / after the carve, the arena's pages, tokens and bytes, the FP8 and
NVFP4 bytes per token, the decode capacity the arena costs). The estimation run itself has no arena: its context
steps run the FMHA prefill; the FP8 path's activation memory per attention call (the FP8 Q of one segment of at most
``FP8_Q_ROWS`` rows) stays below that path's Q-hat window + expansion scratch. The scheduler accounts the arena
through ``resize_context`` (every admitted context chunk grows its request's arena pages, or the request is served by
the FMHA prefill / demoted, see ``prefill_fp8.py``); ``update_context_resources`` (the end of a request's prefill)
and ``free_resources`` (finish, cancel, recompute pause) release the pages; ``suspend_request`` keeps them (V2
suspension keeps the KV); ``revert_allocate_context`` undoes the chunk's step state. ``shutdown`` prints the final
``JQS_FP8_SUMMARY``. Pipeline parallelism is refused at construction.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import torch

from tensorrt_llm._torch.disaggregation.resource.page import MapperKind
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.logger import logger
from tensorrt_llm.runtime.kv_cache_manager_v2 import BufferConfig
from tensorrt_llm.runtime.kv_cache_manager_v2._config import DataRole

from ..quest.params import attention_layer_ids_from_config
from .kernels import JQSPool
from .params import JQS_BLOCK, JQSparseParams, jqs_row_bytes, resolve_decode_kernels
from .summary import JQS_SUMMARY_ROLE, summary_bytes_per_block, summary_bytes_per_token, summary_page_bytes

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import SparseAttentionConfig


def _wants_summaries(params) -> bool:
    """``ranking="cen16"`` keeps per-block key summaries next to the K/V pages."""
    return getattr(params, "ranking", "exact") == "cen16"

_IDENTITY_PAGE_INDEX_EXPANSION = 1
_SUPPORTED_KV_DTYPES = (DataType.HALF, DataType.BF16)


def _dense_and_packed_bytes_per_token(model_config, mapping, num_layers: int) -> tuple[int, int]:
    """(bf16 K+V bytes, packed NVFP4 K+V bytes) per token over ``num_layers`` attention layers."""
    config = model_config.pretrained_config
    kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
    if not isinstance(kv_heads, int):
        kv_heads = int(round(sum(kv_heads) / len(kv_heads)))
    tp = 1 if mapping.enable_attention_dp else mapping.tp_size
    kv_heads = max(1, kv_heads // tp)
    head_dim = getattr(config, "head_dim", None)
    if not isinstance(head_dim, int):
        head_dim = config.hidden_size // config.num_attention_heads
    dense = 2 * kv_heads * head_dim * 2 * num_layers
    packed = 2 * kv_heads * jqs_row_bytes(head_dim) * num_layers
    sparse_cfg = getattr(model_config, "sparse_attention_config", None)
    if _wants_summaries(sparse_cfg):  # the per-block key summaries ride along with K (summary.py; packed rows)
        packed += math.ceil(kv_heads * summary_bytes_per_token(head_dim) * num_layers)
    return dense, packed


def _replace_attention_bytes(raw, dense: int, packed: int):
    """Swap the bf16 attention bytes of a cache-cost estimate for the packed ones."""
    delta = dense - packed
    if isinstance(raw, tuple):
        return (raw[0] - delta, raw[1])
    if hasattr(raw, "slope") and hasattr(raw, "intercept"):
        return type(raw)(slope=raw.slope - delta, intercept=raw.intercept)
    return raw - delta


class JQSPoolMixin:
    """NVFP4 page sizes for every attention layer, and the pool views the kernels index."""

    jqs_params: JQSparseParams
    jqs_sparse_layer_ids: List[int]

    def _jqs_setup(
        self,
        *,
        sparse_attention_config: Optional["SparseAttentionConfig"],
        pretrained_config: Optional[object],
        layer_mask: Optional[Sequence[bool]],
        dtype: DataType,
        tokens_per_block: int,
    ) -> None:
        if sparse_attention_config is None:
            raise ValueError("sparse_attention_config is required for the Jet-QSparse cache manager")
        params = sparse_attention_config.to_sparse_params(pretrained_config=pretrained_config)
        if not isinstance(params, JQSparseParams):
            raise ValueError(f"Jet-QSparse cache manager requires JQSparseParams, got {type(params).__name__}")
        if dtype not in _SUPPORTED_KV_DTYPES:
            raise ValueError(
                f"Jet-QSparse packs the KV cache itself from bf16/fp16 activations; the KV cache dtype must "
                f"be the model's bf16/fp16 (got {dtype})")
        if tokens_per_block != JQS_BLOCK:
            raise ValueError(
                f"Jet-QSparse needs kv_cache_config.tokens_per_block == {JQS_BLOCK} (one page = one 128-key "
                f"selection block); got {tokens_per_block}")
        self.jqs_params = params
        attention_ids = list(attention_layer_ids_from_config(pretrained_config))
        if layer_mask is not None:
            masked = [i for i, on in enumerate(layer_mask) if on]
            attention_ids = [i for i in (attention_ids or masked) if i in set(masked)]
        self.jqs_sparse_layer_ids = attention_ids
        self.jqs_prefill_arena = None
        self._jqs_arena_reserved = None

    # ---------------------------------------------------------------- prefill="fp8": the transient FP8 arena --
    def _jqs_arena_reserve(self, args: tuple, kwargs: dict, pretrained_config) -> tuple:
        """``prefill="fp8"``, before the V2 base manager is built: size the FP8 arena and carve its bytes out of
        the KV-cache byte quota (``kv_cache_config.max_gpu_total_bytes``; V2 maps its whole quota at construction).
        Returns ``(args, kwargs)`` with the reduced config. No arena in the KV-cache estimation run or a draft
        manager."""
        params = self.jqs_params
        if params.prefill != "fp8":
            return args, kwargs
        mapping = kwargs.get("mapping")
        pp = int(getattr(mapping, "pp_size", 1) or 1) if mapping is not None else 1
        if pp > 1:
            # the arena is driven by the scheduler's per-chunk hooks: the PP executor runs a chunk's
            # update_context_resources after the next chunk's admission, and only PP rank 0 schedules
            raise ValueError(f"Jet-QSparse prefill='fp8' does not support pipeline parallelism (pp_size={pp}); use "
                             f"prefill='fmha' or pipeline_parallel_size=1")
        if kwargs.get("is_draft", False):
            return args, kwargs
        if kwargs.get("is_estimating_kv_cache", False):
            logger.info("Jet-QSparse prefill='fp8': no FP8 arena in the KV-cache estimation run (its context steps "
                        "run the FMHA prefill; the FP8 path's per-call FP8 Q, at most FP8_Q_ROWS = 32768 rows, is "
                        "below that path's Q-hat window + expansion scratch)")
            return args, kwargs
        from tensorrt_llm.llmapi.llm_args import KvCacheConfig

        from .prefill_fp8 import arena_pages_for, default_arena_tokens

        max_seq_len = int(kwargs["max_seq_len"])
        max_num_tokens = int(kwargs.get("max_num_tokens", 8192) or 8192)
        max_batch_size = int(kwargs.get("max_batch_size", 1) or 1)
        if params.prefill_fp8_tokens:
            tokens = int(params.prefill_fp8_tokens)
            pages = -(-tokens // JQS_BLOCK)
        else:
            tokens = default_arena_tokens(max_seq_len, max_num_tokens)
            pages = arena_pages_for(tokens, max_batch_size)
        per_token = self._jqs_arena_bytes_per_token(pretrained_config, kwargs.get("mapping"))
        nbytes = pages * JQS_BLOCK * per_token
        self._jqs_arena_reserved = dict(pages=pages, tokens=tokens, bytes=nbytes, per_token=per_token,
                                        quota_before=None, quota_after=None)
        where = None
        for i, a in enumerate(args):
            if isinstance(a, KvCacheConfig):
                where = ("arg", i)
                break
        if where is None and isinstance(kwargs.get("kv_cache_config"), KvCacheConfig):
            where = ("kw", "kv_cache_config")
        cfg = None if where is None else (args[where[1]] if where[0] == "arg" else kwargs[where[1]])
        if cfg is not None and getattr(cfg, "enable_block_reuse", False):
            # a block committed for reuse while its request is still in FP8 prefill would hold unconverted NVFP4
            # pages (the ALL_REUSABLE policy commits after every chunk), and a reused prefix exists only as NVFP4
            logger.warning("Jet-QSparse prefill='fp8' with kv_cache_config.enable_block_reuse: the FP8 arena is "
                           "disabled and every request runs the FMHA prefill (set enable_block_reuse: false)")
            self._jqs_arena_reserved = None
            return args, kwargs
        quota = getattr(cfg, "max_gpu_total_bytes", None) if cfg is not None else None
        if quota is not None and quota > 0:
            new_quota = int(quota) - int(nbytes)
            if new_quota < int(quota) // 4:
                raise ValueError(
                    f"Jet-QSparse prefill='fp8': the FP8 arena ({nbytes / 2**30:.2f} GiB for {pages} pages of 128 "
                    f"tokens, {per_token} B per token) would leave {new_quota / 2**30:.2f} GiB of the "
                    f"{quota / 2**30:.2f} GiB KV-cache budget; lower prefill_fp8_tokens or max_seq_len")
            new_cfg = cfg.model_copy(update={"max_gpu_total_bytes": new_quota})
            if where[0] == "arg":
                args = tuple(new_cfg if i == where[1] else a for i, a in enumerate(args))
            else:
                kwargs = {**kwargs, where[1]: new_cfg}
            self._jqs_arena_reserved.update(quota_before=int(quota), quota_after=new_quota)
        else:
            logger.warning(
                f"Jet-QSparse prefill='fp8': no KV-cache byte quota (max_gpu_total_bytes) to carve the FP8 arena "
                f"({nbytes / 2**30:.2f} GiB) from; it is allocated on top of the pool sized by max_tokens")
        return args, kwargs

    def _jqs_arena_bytes_per_token(self, pretrained_config, mapping) -> int:
        """FP8 K+V bytes per token over this rank's attention layers (from the checkpoint geometry, before the V2
        base manager exists; ``_jqs_arena_build`` checks it against the built layers)."""
        config = pretrained_config
        kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
        if not isinstance(kv_heads, int):
            kv_heads = max(int(x) for x in kv_heads if x)
        tp = 1 if (mapping is None or mapping.enable_attention_dp) else mapping.tp_size
        kv_heads = max(1, kv_heads // tp)
        head_dim = getattr(config, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = config.hidden_size // config.num_attention_heads
        layers = list(self.jqs_sparse_layer_ids)
        if mapping is not None and getattr(mapping, "pp_size", 1) > 1:
            try:
                local = set(mapping.pp_layers(int(config.num_hidden_layers)))
                layers = [i for i in layers if i in local]
            except Exception:  # noqa: BLE001 - fall back to every attention layer (an upper bound)
                pass
        return 2 * kv_heads * head_dim * len(layers)

    def _jqs_arena_build(self) -> None:
        """After the V2 base manager is built: allocate the arena (``_jqs_arena_reserve`` sized it)."""
        from .prefill_fp8 import JQSPrefillArena, load_fp8_scales

        plan = self._jqs_arena_reserved
        if plan is None:
            return
        layers = {}
        for layer_id in self.jqs_local_sparse_layer_ids():
            local = self.layer_offsets[layer_id]
            kv, d = int(self.num_kv_heads_per_layer[local]), int(self.head_dim_per_layer[local])
            if kv > 0:
                layers[layer_id] = (kv, d)
        exact = sum(2 * kv * d for kv, d in layers.values())
        if exact != plan["per_token"]:
            logger.warning(f"Jet-QSparse prefill='fp8': the arena's FP8 bytes per token are {exact}, the reservation "
                           f"assumed {plan['per_token']} (checkpoint geometry); the KV budget is off by "
                           f"{(exact - plan['per_token']) * plan['pages'] * JQS_BLOCK / 2**30:.3f} GiB")
        scales = load_fp8_scales(self.jqs_params.prefill_fp8_scales, self.jqs_sparse_layer_ids)
        device = torch.device("cuda", torch.cuda.current_device())
        mode = self.jqs_params.prefill_fp8_mode
        self.jqs_prefill_arena = JQSPrefillArena(layers, plan["pages"], device, scales, reserved_bytes=plan["bytes"],
                                                 mode=mode)
        q0, q1 = plan["quota_before"], plan["quota_after"]
        carve = (f"carved out of the KV-cache quota {q0 / 2**30:.2f} -> {q1 / 2**30:.2f} GiB" if q0 is not None
                 else "allocated on top of the KV pool (no byte quota)")
        logger.info(
            f"Jet-QSparse prefill='fp8': transient FP8 KV arena of {plan['pages']} pages x 128 tokens "
            f"({plan['tokens']} tokens{'' if self.jqs_params.prefill_fp8_tokens else ' = max_seq_len + max_num_tokens'}"
            f"{'' if self.jqs_params.prefill_fp8_tokens else ', + page slack'}) "
            f"over {len(layers)} attention layers, {exact} B per token, "
            f"{self.jqs_prefill_arena.nbytes / 2**30:.2f} GiB, {carve}; scales "
            f"{self.jqs_params.prefill_fp8_scales or 'unit'}; mode {mode}")
        self._jqs_memory_report(plan, layers, exact)

    def _jqs_memory_report(self, plan: dict, layers: dict, fp8_per_token: int) -> str:
        """Print (once, at init) the ``JQS_FP8_MEMORY`` accounting line of the reservation: the KV-cache quota before
        / after the carve (the NVFP4 pool's bytes), the arena's pages / tokens / bytes, the FP8, NVFP4 (decode cache,
        summaries included) and bf16 bytes per token over the local attention layers, and the decode capacity the
        arena takes (NVFP4 tokens = arena bytes / NVFP4 bytes per token; share of the quota). A prompt in flight
        holds FP8 + NVFP4 pages (NVFP4 pages are allocated per chunk): (fp8 + nvfp4) / bf16 per token."""
        from .summary import summary_bytes_per_token

        nvfp4 = 0
        for kv, d in layers.values():
            nvfp4 += 2 * kv * jqs_row_bytes(d)
            if self.jqs_summaries_enabled():
                nvfp4 += math.ceil(kv * summary_bytes_per_token(d))
        bf16 = sum(2 * kv * d * 2 for kv, d in layers.values())
        arena_bytes = int(self.jqs_prefill_arena.nbytes)
        q0, q1 = plan["quota_before"], plan["quota_after"]
        g = 2.0**30
        q0s = f"{q0 / g:.3f}" if q0 is not None else "none"
        q1s = f"{q1 / g:.3f}" if q1 is not None else "none"
        share = f"{arena_bytes / q0:.4f}" if q0 else "n/a"
        cap0 = f"{q0 // nvfp4}" if (q0 and nvfp4) else "n/a"
        cap1 = f"{q1 // nvfp4}" if (q1 and nvfp4) else "n/a"
        line = (f"[jqsparse] JQS_FP8_MEMORY mode={self.jqs_params.prefill_fp8_mode} quota_before_gib={q0s} "
                f"quota_after_gib={q1s} arena_gib={arena_bytes / g:.3f} arena_bytes={arena_bytes} "
                f"arena_pages={plan['pages']} arena_tokens={plan['pages'] * JQS_BLOCK} "
                f"requested_tokens={plan['tokens']} "
                f"attn_layers={len(layers)} fp8_B_per_token={fp8_per_token} nvfp4_B_per_token={nvfp4} "
                f"bf16_B_per_token={bf16} arena_share_of_quota={share} arena_in_nvfp4_tokens="
                f"{arena_bytes // nvfp4 if nvfp4 else 'n/a'} nvfp4_tokens_quota_before={cap0} "
                f"nvfp4_tokens_quota_after={cap1} in_flight_prompt_vs_bf16={(fp8_per_token + nvfp4) / bf16:.3f}")
        print(line, flush=True)
        return line

    # the scheduler admits a context chunk -> grow the request's arena pages (or fall back / demote)
    def resize_context(self, req, num_tokens: int) -> bool:  # type: ignore[override]
        ok = super().resize_context(req, num_tokens)
        arena = getattr(self, "jqs_prefill_arena", None)
        if ok and arena is not None:
            arena.on_context_chunk(req, num_tokens)
        return ok

    # the step that ran the context chunks is enqueued -> release converted / demoted / finished requests' pages
    def update_context_resources(self, scheduled_batch):  # type: ignore[override]
        arena = getattr(self, "jqs_prefill_arena", None)
        if arena is not None:
            for req in scheduled_batch.context_requests:
                arena.after_step(req)
            arena.maybe_report()
        return super().update_context_resources(scheduled_batch)

    # the request's KV cache is freed (finish, cancel, recompute pause = the destructive eviction, a dropped context
    # allocation) -> release its arena pages
    def free_resources(self, request, pin_on_release: bool = False):  # type: ignore[override]
        arena = getattr(self, "jqs_prefill_arena", None)
        if arena is not None:
            arena.release(request.py_request_id)
        return super().free_resources(request, pin_on_release)

    # eviction / pool rebalance: V2 suspension keeps the request's KV (pages may migrate to a lower tier, never
    # dropped) and the request resumes its prefill where it stopped -> its FP8 prefix keeps its arena pages
    def suspend_request(self, req) -> None:  # type: ignore[override]
        arena = getattr(self, "jqs_prefill_arena", None)
        if arena is not None:
            arena.on_suspend(req)
        return super().suspend_request(req)

    # the admitted chunk's allocation is reverted (the chunk does not run): undo its arena step state; a dropped
    # cache (False) went through free_resources
    def revert_allocate_context(self, req) -> bool:  # type: ignore[override]
        ok = super().revert_allocate_context(req)
        arena = getattr(self, "jqs_prefill_arena", None)
        if arena is not None and ok:
            arena.revert_chunk(req)
        return ok

    # shutdown (the final JQS_FP8_SUMMARY, then the side buffers / pool views go): see the bf16 section below

    # ---------------------------------------------------------------- page sizes --
    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: Role):  # type: ignore[override]
        if data_role in (Role.KEY, Role.VALUE, Role.ALL):
            hkv = self.num_kv_heads_per_layer[local_layer_idx]
            head_dim = self.head_dim_per_layer[local_layer_idx]
            if head_dim % 64:
                raise ValueError(f"Jet-QSparse needs head_dim % 64 == 0, got {head_dim}")
            per_role = hkv * jqs_row_bytes(head_dim)
            return per_role * (self.kv_factor if data_role == Role.ALL else 1)
        return super().get_layer_bytes_per_token(local_layer_idx, data_role)

    def get_buffers(self, layer_idx: int, *args, **kwargs):  # type: ignore[override]
        raise NotImplementedError(
            "Jet-QSparse layers store a packed NVFP4 KV cache; there is no bf16 buffer view "
            "(use get_jqs_pool)")

    def _iter_cache_buffers_for_invalid_check(self):
        """The warm-up NaN/Inf scan (and zero scrub): the attention layers' own K/V pages as bytes
        (a bf16-shaped view would run past the packed pool); other buffers (SSM state) as the base
        manager yields them."""
        jqs_layers = set(self.jqs_local_sparse_layer_ids())
        if isinstance(self, MambaHybridCacheManagerV2):  # SSM / conv state tensors
            for layer_id, buffer in super()._iter_cache_buffers_for_invalid_check():
                if layer_id in jqs_layers:
                    continue
                yield layer_id, buffer
        for layer_id in sorted(jqs_layers):
            # a fresh view, not the cached one: that was made inside inference mode by the first forward,
            # and the scrub (zero_) runs outside it
            pool = self._jqs_pool_view(layer_id)
            yield layer_id, pool.u8[:, : 2 * pool.page_bytes]

    # ---------------------------------------------------------------- summaries (extra buffer) --
    def jqs_summaries_enabled(self) -> bool:
        return _wants_summaries(self.jqs_params)

    def _extra_buffers_per_layer(self, *, tokens_per_block: int) -> Optional[Dict[int, List[BufferConfig]]]:
        """The per-block key summaries as a V2 extra buffer of every local attention layer (``ranking="cen16"``):
        ``num_kv_heads`` NVFP4-packed 8-row pages per block (``summary_bytes_per_block``), allocated / reused /
        shared with the K/V pages (the base manager counts it in the block cost, so the quota accounts for it)."""
        base = super()._extra_buffers_per_layer(tokens_per_block=tokens_per_block) or {}
        if not self.jqs_summaries_enabled():
            return base or None
        result = dict(base)
        for layer_id in self.jqs_local_sparse_layer_ids():
            local = self.layer_offsets[layer_id]
            hkv = int(self.num_kv_heads_per_layer[local])
            head_dim = int(self.head_dim_per_layer[local])
            if hkv <= 0:
                continue
            result.setdefault(local, []).append(
                BufferConfig(role=JQS_SUMMARY_ROLE, size=summary_bytes_per_block(hkv, head_dim)))
        return result

    def get_disagg_role_mapper_kinds(self) -> Dict[DataRole, MapperKind]:
        # the summaries are head-sharded like K, so they transfer like K (INDEXED), not replicated
        return {**super().get_disagg_role_mapper_kinds(), JQS_SUMMARY_ROLE: MapperKind.INDEXED}

    def get_jqs_summary_buffer(self, layer_idx: int) -> Optional[torch.Tensor]:
        """``[num_slots, num_kv_heads, summary_page_bytes]`` uint8 view of ``layer_idx``'s packed summary pages,
        indexed by the same slot ids as the K/V pages (the ``get_quest_meta_buffer`` construction), or ``None``."""
        if not self.jqs_summaries_enabled() or layer_idx not in self.layer_offsets:
            return None
        local = self.layer_offsets[layer_idx]
        try:
            addr = self.impl.get_mem_pool_base_address(local, JQS_SUMMARY_ROLE)
        except (KeyError, IndexError):
            return None
        hkv = int(self.num_kv_heads_per_layer[local])
        head_dim = int(self.head_dim_per_layer[local])
        page_shape = [hkv, summary_page_bytes(head_dim)]
        page_stride = self.impl.get_page_stride(local, JQS_SUMMARY_ROLE)
        assert page_stride == summary_bytes_per_block(hkv, head_dim), (
            f"Jet-QSparse summary page stride mismatch for layer {layer_idx}: V2 reports {page_stride}, "
            f"registered {summary_bytes_per_block(hkv, head_dim)}")
        converter = self.impl.get_page_index_converter(local, JQS_SUMMARY_ROLE)
        scale = int(converter.scale)
        page_upper = self.impl.get_page_index_upper_bound(local, JQS_SUMMARY_ROLE)
        total = page_upper + int(converter.layer_offset)
        assert total % scale == 0, f"V2 storage inconsistency for the summaries of layer {layer_idx}"
        assert addr % 16 == 0
        if scale == 1:
            return convert_to_torch_tensor(TensorWrapper(addr, torch.uint8, [page_upper, *page_shape]))
        full = convert_to_torch_tensor(TensorWrapper(addr, torch.uint8, [total // scale, scale, *page_shape]))
        return full[:, 0]

    # ---------------------------------------------------------------- bf16 side buffers (bf16_blocks) --
    def jqs_bf16_enabled(self) -> bool:
        return getattr(self.jqs_params, "bf16_blocks", "none") != "none"

    def jqs_bf16_layout(self) -> tuple:
        """``(sink, window)`` of the manager's ``bf16_blocks`` (``params.bf16_layout``)."""
        from .params import bf16_layout

        return bf16_layout(getattr(self.jqs_params, "bf16_blocks", "none"),
                           int(getattr(self.jqs_params, "bf16_window_blocks", 0) or 0))

    def _jqs_setup_bf16(self) -> None:
        """``bf16_blocks``: one bf16 side buffer per local attention layer (``1 + W`` blocks per request slot), one
        slot per IndexMapper index (built after the base manager, whose IndexMapper fixes the slot count)."""
        self._jqs_bf16: Dict[int, torch.Tensor] = {}
        if not self.jqs_bf16_enabled():
            return
        from tensorrt_llm.logger import logger

        from .bf16_blocks import side_buffer_shape, side_bytes_per_slot

        refused = {"kv_cache_config.enable_block_reuse": bool(getattr(self, "enable_block_reuse", False)),
                   "disaggregated serving": bool(getattr(self, "is_disagg", False)),
                   "a KV cache connector": getattr(self, "kv_connector_manager", None) is not None}
        bad = [k for k, v in refused.items() if v]
        mode = self.jqs_params.bf16_blocks
        if bad:
            raise ValueError(f"Jet-QSparse bf16_blocks={mode!r} keeps blocks of each request in a bf16 side buffer "
                             "filled by the request's own prefill; it cannot be combined with "
                             + ", ".join(bad) + " (a restored prefix has no bf16 copy)")
        sink, window = self.jqs_bf16_layout()
        nbuf = 1 + window
        mapper = self.index_mapper
        slots = int(mapper.num_free_slots()) + int(mapper.size())
        device = torch.device("cuda", torch.cuda.current_device())
        total = 0
        for layer_id in self.jqs_local_sparse_layer_ids():
            local = self.layer_offsets[layer_id]
            hkv = int(self.num_kv_heads_per_layer[local])
            head_dim = int(self.head_dim_per_layer[local])
            if hkv <= 0:
                continue
            self._jqs_bf16[layer_id] = torch.zeros(side_buffer_shape(slots, hkv, head_dim, nbuf),
                                                   dtype=torch.bfloat16, device=device)
            total += slots * side_bytes_per_slot(hkv, head_dim, nbuf)
        logger.info(f"Jet-QSparse bf16_blocks={mode!r} (sink={sink}, window={window} blocks incl. the current one): "
                    f"bf16 side buffers of {nbuf} blocks for {len(self._jqs_bf16)} attention layers x {slots} request "
                    f"slots = {total / 2**20:.1f} MiB (the NVFP4 pool holds every row)")

    def jqs_bf16_slots(self, request_ids) -> List[int]:
        """The side-buffer slot of each request: its V2 IndexMapper index (stable while its KV cache lives)."""
        mapper = self.index_mapper
        return [int(mapper.get_index(int(r))) for r in request_ids]

    def shutdown(self):  # type: ignore[override]
        # prefill="fp8": the final JQS_FP8_SUMMARY
        arena = getattr(self, "jqs_prefill_arena", None)
        if arena is not None:
            arena.final_report("shutdown")
        # the side buffers go with the manager (the KV-capacity estimation builds and drops one before the real one)
        self._jqs_bf16 = {}
        self._jqs_pools = {}
        return super().shutdown()

    # ---------------------------------------------------------------- views --
    def jqs_local_sparse_layer_ids(self) -> List[int]:
        return [i for i in self.jqs_sparse_layer_ids if i in self.layer_offsets]

    def get_jqs_pool(self, layer_idx: int) -> JQSPool:
        """Byte / fp32 views of ``layer_idx``'s slot array: slot ``s`` holds the K page at
        ``s * slot_bytes`` and the V page right after it (cached per layer)."""
        cache = getattr(self, "_jqs_pools", None)
        if cache is None:
            cache = self._jqs_pools = {}
        pool = cache.get(layer_idx)
        if pool is None:
            pool = self._jqs_pool_view(layer_idx)
            if self.jqs_summaries_enabled():
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Jet-QSparse summary view first requested inside CUDA-graph capture "
                                       "(the eager warm-up step creates it)")
                summ = self.get_jqs_summary_buffer(layer_idx)
                if summ is None:
                    raise RuntimeError(f"Jet-QSparse ranking='cen16' but layer {layer_idx} has no summary buffer")
                if summ.shape[0] != pool.u8.shape[0]:
                    raise RuntimeError(f"Jet-QSparse summary slots {summ.shape[0]} != K/V slots {pool.u8.shape[0]} "
                                       f"for layer {layer_idx}")
                pool.summ = summ
            side = getattr(self, "_jqs_bf16", {}).get(layer_idx)
            if self.jqs_bf16_enabled() and side is None:
                raise RuntimeError(f"Jet-QSparse bf16_blocks={self.jqs_params.bf16_blocks!r} but layer {layer_idx} has "
                                   f"no bf16 side buffer")
            pool.bf16 = side
            if side is not None:
                pool.bf16_sink, pool.bf16_window = self.jqs_bf16_layout()
            cache[layer_idx] = pool
        return pool

    def _jqs_pool_view(self, layer_idx: int) -> JQSPool:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

        local = self.layer_offsets[layer_idx]
        hkv = self.num_kv_heads_per_layer[local]
        head_dim = self.head_dim_per_layer[local]
        page_bytes = hkv * JQS_BLOCK * jqs_row_bytes(head_dim)
        page_stride = self.impl.get_page_stride(local, Role.KEY)
        assert page_stride == page_bytes, (
            f"K page stride {page_stride} != packed NVFP4 page {page_bytes} B for layer {layer_idx}")
        addr_k = self.impl.get_mem_pool_base_address(local, Role.KEY, PageIndexMode.SHARED)
        addr_v = self.impl.get_mem_pool_base_address(local, Role.VALUE, PageIndexMode.SHARED)
        assert addr_v == addr_k + page_stride, "K and V of one layer are expected adjacent in the slot"
        conv = self.impl.get_page_index_converter(local, Role.KEY)
        scale = int(conv.scale)
        assert int(conv.expansion) == _IDENTITY_PAGE_INDEX_EXPANSION
        page_upper = self.impl.get_page_index_upper_bound(local, Role.KEY)
        total = page_upper + int(conv.layer_offset)
        assert total % scale == 0, f"V2 storage inconsistency for K/V of layer {layer_idx}"
        slot_bytes = scale * page_bytes
        assert slot_bytes % 16 == 0 and addr_k % 16 == 0
        num_slots = total // scale
        u8 = convert_to_torch_tensor(TensorWrapper(addr_k, torch.uint8, [num_slots, slot_bytes]))
        kernels = resolve_decode_kernels(self.jqs_params.decode_kernels, head_dim)
        return JQSPool(u8, u8.view(torch.float32), slot_bytes, hkv, head_dim, kernels=kernels)

    def get_jqs_attention_pool_layout(self) -> tuple[int, int]:
        """``(pool_id, page_index_scale)`` shared by every local attention layer's K role."""
        local_ids = self.jqs_local_sparse_layer_ids()
        if not local_ids:
            raise RuntimeError("Jet-QSparse cache manager has no local attention layer")
        first = self.layer_offsets[local_ids[0]]
        pool_id = self.layer_to_pool_mapping_dict[first]
        if pool_id >= self.num_attention_op_pools:
            raise RuntimeError(
                f"Jet-QSparse K/V pool {pool_id} is not in the attention block table "
                f"({self.num_attention_op_pools} pools)")
        scale = int(self.impl.get_page_index_converter(first, Role.KEY).scale)
        for layer_id in local_ids:
            local = self.layer_offsets[layer_id]
            conv = self.impl.get_page_index_converter(local, Role.KEY)
            if self.layer_to_pool_mapping_dict[local] != pool_id or int(conv.scale) != scale:
                raise RuntimeError(f"Jet-QSparse layers do not share one attention page mapping: layer {layer_id}")
            if int(conv.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION:
                raise RuntimeError("Jet-QSparse does not support expanded V2 page indices")
        if scale <= 0:
            raise RuntimeError(f"invalid V2 page-index scale for Jet-QSparse: {scale}")
        return pool_id, scale


class JQSparseMambaHybridCacheManagerV2(JQSPoolMixin, MambaHybridCacheManagerV2):
    """Hybrid Mamba / linear-attention manager with a packed NVFP4 KV cache on the attention layers."""

    def __init__(self, *args, sparse_attention_config: Optional["SparseAttentionConfig"] = None,
                 pretrained_config: Optional[object] = None, layer_mask: Optional[List[bool]] = None, **kwargs) -> None:
        if layer_mask is None:
            raise ValueError("Jet-QSparse hybrid cache allocation requires the full-attention layer mask")
        self._jqs_setup(sparse_attention_config=sparse_attention_config, pretrained_config=pretrained_config,
                        layer_mask=layer_mask, dtype=kwargs.get("dtype", DataType.HALF),
                        tokens_per_block=kwargs["tokens_per_block"])
        args, kwargs = self._jqs_arena_reserve(args, kwargs, pretrained_config)
        super().__init__(*args, layer_mask=layer_mask, **kwargs)
        self._jqs_setup_bf16()
        self._jqs_arena_build()

    @classmethod
    def get_cache_size_per_token(cls, model_config, mapping, *args, **kwargs):  # type: ignore[override]
        raw = super().get_cache_size_per_token(model_config, mapping, *args, **kwargs)
        from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import _get_local_mamba_cache_layout

        _, _, n_attn = _get_local_mamba_cache_layout(
            model_config, mapping, spec_config=kwargs.get("spec_config"),
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False))
        if n_attn <= 0:
            return raw
        dense, packed = _dense_and_packed_bytes_per_token(model_config, mapping, n_attn)
        return _replace_attention_bytes(raw, dense, packed)


class JQSparseKVCacheManagerV2(JQSPoolMixin, KVCacheManagerV2):
    """Dense-model V2 manager with a packed NVFP4 KV cache on every attention layer."""

    def __init__(self, *args, sparse_attention_config: Optional["SparseAttentionConfig"] = None,
                 pretrained_config: Optional[object] = None, layer_mask: Optional[List[bool]] = None, **kwargs) -> None:
        self._jqs_setup(sparse_attention_config=sparse_attention_config, pretrained_config=pretrained_config,
                        layer_mask=layer_mask, dtype=kwargs.get("dtype", DataType.HALF),
                        tokens_per_block=kwargs["tokens_per_block"])
        args, kwargs = self._jqs_arena_reserve(args, kwargs, pretrained_config)
        super().__init__(*args, layer_mask=layer_mask, **kwargs)
        self._jqs_setup_bf16()
        self._jqs_arena_build()

    @classmethod
    def get_cache_size_per_token(cls, model_config, mapping, num_layers: Optional[int] = None, *args, **kwargs):  # type: ignore[override]
        raw = super().get_cache_size_per_token(model_config, mapping, num_layers, *args, **kwargs)
        if num_layers is None:
            num_layers = model_config.get_num_attention_layers()
            num_layers = math.ceil(num_layers / max(1, mapping.pp_size))
        dense, packed = _dense_and_packed_bytes_per_token(model_config, mapping, num_layers)
        return _replace_attention_bytes(raw, dense, packed)


__all__ = ["JQSPoolMixin", "JQSparseKVCacheManagerV2", "JQSparseMambaHybridCacheManagerV2"]
