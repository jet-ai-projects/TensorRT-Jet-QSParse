# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V2 cache managers holding a packed NVFP4 KV cache for Jet-QSparse.

Every attention layer's K and V pages hold NVFP4 rows instead of bf16 rows: per token and KV head, ``D/2`` bytes of
E2M1 codes, ``D/16`` E4M3 block scales and one fp32 global scale (``jqs_row_bytes``: 148 B at D=256, 76 B at D=128,
against 512 / 256 B of bf16). The page is the selection block, so ``tokens_per_block`` must be 128. Only the byte size
of the K/V roles changes (``get_layer_bytes_per_token``); the V2 storage, block tables, page-index conversion and pool
mapping are the standard ones. The dense attention op never touches these layers (``JQSparseHooks`` serves prefill and
decode), and ``get_buffers`` refuses the bf16 view.

``bf16_blocks="sink_current"``: every attention layer also owns a bf16 side buffer ``[slots, 2, 2, KV, 128, D]``
(``bf16_blocks.py``) that keeps block 0 and the current block of each request. It is per request, not per block, so
the manager allocates it next to the pool, one slot per V2 IndexMapper index (the request's stable index while its KV
cache lives; the metadata maps each batch row to it every step, ``jqs_bf16_slots``). It is a torch allocation made when
the manager is built, so the KV-capacity estimation, which builds a manager of the same capacity before its profiling
forward, counts it as non-pool memory. Block reuse, disaggregated KV transfer and KV connectors are refused with it: a
prefix restored from elsewhere would have no bf16 copy.

``prefill="fp8"`` (``prefill_fp8.py``): the manager also owns the transient FP8 KV arena (``jqs_prefill_arena``) that
holds a request's raw K/V while it is in its context phase. Its bytes are carved out of ``max_gpu_total_bytes`` before
the V2 base manager maps its pool, so the NVFP4 pool shrinks by the arena and the total stays inside the KV-cache
budget. The KV-capacity estimation run has no arena (its context steps run the FMHA prefill). The scheduler drives the
arena through ``resize_context`` (an admitted context chunk grows its request's arena pages, or the request runs the
FMHA prefill), ``update_context_resources`` and ``free_resources`` (release), ``suspend_request`` (V2 suspension keeps
the KV, so the arena pages stay) and ``revert_allocate_context``. Pipeline parallelism is refused.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import torch

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2, Role
from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import MambaHybridCacheManagerV2
from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
from tensorrt_llm.bindings import DataType
from tensorrt_llm.logger import logger

from . import quant as Q
from .kernels import JQSPool
from .params import JQS_BLOCK, JQS_OPTION_ENV, JQSparseParams, jqs_row_bytes, resolve_decode_kernels

if TYPE_CHECKING:
    from tensorrt_llm.llmapi.llm_args import SparseAttentionConfig

_IDENTITY_PAGE_INDEX_EXPANSION = 1
_SUPPORTED_KV_DTYPES = (DataType.HALF, DataType.BF16)

# Options of ``JQSparseParams`` this integration serves, at the values outside of which it refuses to run; every other
# value belongs to the reference implementation's experimental options. ``check_served_params`` refuses their ``JQS_*``
# environment overrides (``params.JQS_OPTION_ENV``) before it reads this table.
_SERVED_OPTION_VALUES = {
    "ranking": ("exact",),
    "q_precision": ("nvfp4",),
    "scale_search": ("none",),
    "global_scale": ("row",),
    "global_scale_file": (None,),
    "bf16_blocks": ("none", "sink_current"),
    "bf16_window_blocks": (0,),
    "transform_fold": (False,),
}


def check_served_params(params: JQSparseParams) -> None:
    """Refuse a set ``JQS_*`` option environment variable (``params.JQS_OPTION_ENV``: this integration takes its
    options from ``sparse_attention_config`` only), lowered params that carry an option it does not serve, and an FP8
    prefill outside the ``dual`` mode."""
    env = [name for name in JQS_OPTION_ENV.values() if os.environ.get(name, "").strip()]
    if env:
        raise ValueError(
            "Jet-QSparse option environment variables are not supported by this integration: "
            f"{', '.join(env)} (unset them and set the options in sparse_attention_config)"
        )
    bad = {
        k: getattr(params, k)
        for k, ok in _SERVED_OPTION_VALUES.items()
        if getattr(params, k) not in ok
    }
    if params.prefill == "fp8" and params.prefill_fp8_mode != "dual":
        bad["prefill_fp8_mode"] = params.prefill_fp8_mode
    if bad:
        raise ValueError(f"Jet-QSparse options not supported by this integration: {bad}")
    files = {
        "budget_file": params.budget_file
        if params.sparse_decode and not params.static_budget
        else None,
        "key_mean_file": params.transform_file,
        "prefill_fp8_scales": params.prefill_fp8_scales if params.prefill == "fp8" else None,
    }
    for name, path in files.items():
        if path is not None and not os.path.isfile(path):
            raise ValueError(f"Jet-QSparse {name} {path!r} does not exist")


def check_budget_table(params: JQSparseParams, pretrained_config) -> None:
    """Refuse a budget table that does not cover the model's attention layers and query heads, holds values out of
    range, or cannot reach ``rho``."""
    path = params.budget_file
    tau0, cap, _ = Q.load_budget_table(path)
    config = getattr(pretrained_config, "text_config", None) or pretrained_config
    layers = attention_layer_ids_from_config(pretrained_config)
    heads = getattr(config, "num_attention_heads", None)
    if layers and isinstance(heads, int) and tuple(tau0.shape) != (len(layers), heads):
        raise ValueError(
            f"Jet-QSparse budget_file {path}: tau is {list(tau0.shape)}, the model has {len(layers)} attention "
            f"layers x {heads} query heads"
        )
    if not (torch.isfinite(tau0).all() and ((tau0 >= 0) & (tau0 < 1)).all()):
        raise ValueError(f"Jet-QSparse budget_file {path}: tau must be finite and in [0, 1)")
    if not (torch.isfinite(cap).all() and ((cap > 0) & (cap <= 1)).all()):
        raise ValueError(
            f"Jet-QSparse budget_file {path}: cap_tok, a fraction of the request's tokens, must be finite and in (0, 1]"
        )
    Q.budget_from_table(tau0, params.rho, params.tau_map)


def attention_layer_ids_from_config(config) -> tuple[int, ...]:
    """Global indices of the KV-bearing (full-attention) layers, in order, from a Hugging Face config.

    ``hybrid_override_pattern`` (``'*'`` = attention), ``layer_types`` / ``layers_block_type``, or
    ``full_attention_interval``; any other model is dense and every layer carries KV.
    """
    if config is None:
        return ()
    inner = getattr(config, "text_config", None)
    if inner is not None and getattr(config, "num_hidden_layers", None) is None:
        config = inner
    pattern = getattr(config, "hybrid_override_pattern", None)
    if pattern:
        return tuple(i for i, t in enumerate(pattern) if t == "*")
    n = getattr(config, "num_hidden_layers", None)
    for attr in ("layer_types", "layers_block_type"):
        types = getattr(config, attr, None)
        if types:
            ids = tuple(i for i, t in enumerate(types) if t in ("attention", "full_attention", "*"))
            if ids:
                return ids
    interval = getattr(config, "full_attention_interval", None)
    if isinstance(interval, int) and interval > 0 and n:
        return tuple(i for i in range(n) if i % interval == interval - 1)
    return tuple(range(n)) if n else ()


def _packed_attention_bytes(bf16_bytes: int, model_config) -> int:
    """A bf16 K/V-cache estimate (bytes per token) with every row packed: the same layers and heads, each K or V row
    ``jqs_row_bytes(head_dim)`` bytes instead of ``2 * head_dim``."""
    config = model_config.pretrained_config
    head_dim = getattr(config, "head_dim", None)
    if not isinstance(head_dim, int):
        head_dim = config.hidden_size // config.num_attention_heads
    return -(-int(bf16_bytes) * jqs_row_bytes(head_dim) // (2 * head_dim))


class JQSPoolMixin:
    """NVFP4 page sizes for every attention layer, the pool views the kernels index, the bf16 side buffers and the
    FP8 prefill arena."""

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
            raise ValueError(
                "sparse_attention_config is required for the Jet-QSparse cache manager"
            )
        params = sparse_attention_config.to_sparse_params(pretrained_config=pretrained_config)
        if not isinstance(params, JQSparseParams):
            raise ValueError(
                f"Jet-QSparse cache manager requires JQSparseParams, got {type(params).__name__}"
            )
        check_served_params(params)
        if params.sparse_decode and not params.static_budget:
            check_budget_table(params, pretrained_config)
        if dtype not in _SUPPORTED_KV_DTYPES:
            raise ValueError(
                "Jet-QSparse packs the KV cache itself from bf16/fp16 activations; the KV cache dtype "
                f"must be the model's bf16/fp16 (got {dtype})"
            )
        if tokens_per_block != JQS_BLOCK:
            raise ValueError(
                f"Jet-QSparse needs kv_cache_config.tokens_per_block == {JQS_BLOCK} (one page = one "
                f"{JQS_BLOCK}-key selection block); got {tokens_per_block}"
            )
        self.jqs_params = params
        attention_ids = list(attention_layer_ids_from_config(pretrained_config))
        if layer_mask is not None:
            masked = [i for i, on in enumerate(layer_mask) if on]
            attention_ids = [i for i in (attention_ids or masked) if i in set(masked)]
        self.jqs_sparse_layer_ids = attention_ids
        self.jqs_prefill_arena = None
        self._jqs_arena_reserved = None
        self._jqs_bf16: Dict[int, torch.Tensor] = {}
        self._jqs_pools: Dict[int, JQSPool] = {}

    # ------------------------------------------------------------- prefill="fp8": the transient FP8 arena --
    def _jqs_arena_reserve(self, args: tuple, kwargs: dict, pretrained_config) -> tuple:
        """Before the V2 base manager is built: size the FP8 arena and carve its bytes out of the KV-cache byte quota
        (``kv_cache_config.max_gpu_total_bytes``; V2 maps its whole quota at construction). Returns ``(args, kwargs)``
        with the reduced config. No arena in the KV-capacity estimation run or a draft manager."""
        params = self.jqs_params
        if params.prefill != "fp8":
            return args, kwargs
        mapping = kwargs.get("mapping")
        pp = int(getattr(mapping, "pp_size", 1) or 1) if mapping is not None else 1
        if pp > 1:
            # The arena follows the scheduler's per-chunk hooks, which only PP rank 0 runs in order.
            raise ValueError(
                f"Jet-QSparse prefill='fp8' does not support pipeline parallelism (pp_size={pp}); use "
                "prefill='fmha' or pipeline_parallel_size=1"
            )
        if kwargs.get("is_draft", False) or kwargs.get("is_estimating_kv_cache", False):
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
        per_token = self._jqs_arena_bytes_per_token(pretrained_config, mapping)
        nbytes = pages * JQS_BLOCK * per_token
        self._jqs_arena_reserved = dict(
            pages=pages,
            tokens=tokens,
            bytes=nbytes,
            per_token=per_token,
            quota_before=None,
            quota_after=None,
        )
        where = None
        for i, a in enumerate(args):
            if isinstance(a, KvCacheConfig):
                where = ("arg", i)
                break
        if where is None and isinstance(kwargs.get("kv_cache_config"), KvCacheConfig):
            where = ("kw", "kv_cache_config")
        cfg = None if where is None else (args[where[1]] if where[0] == "arg" else kwargs[where[1]])
        if cfg is not None and getattr(cfg, "enable_block_reuse", False):
            # A block committed for reuse while its request is still in FP8 prefill would hold unconverted pages.
            logger.warning(
                "Jet-QSparse prefill='fp8' with kv_cache_config.enable_block_reuse: the FP8 arena is "
                "disabled and every request runs the FMHA prefill (set enable_block_reuse: false)"
            )
            self._jqs_arena_reserved = None
            return args, kwargs
        quota = getattr(cfg, "max_gpu_total_bytes", None) if cfg is not None else None
        if quota is not None and quota > 0:
            new_quota = int(quota) - int(nbytes)
            if new_quota < int(quota) // 4:
                raise ValueError(
                    f"Jet-QSparse prefill='fp8': the FP8 arena ({nbytes / 2**30:.2f} GiB for {pages} pages of "
                    f"{JQS_BLOCK} tokens, {per_token} B per token) would leave {new_quota / 2**30:.2f} GiB of the "
                    f"{quota / 2**30:.2f} GiB KV-cache budget; lower prefill_fp8_tokens or max_seq_len"
                )
            new_cfg = cfg.model_copy(update={"max_gpu_total_bytes": new_quota})
            if where[0] == "arg":
                args = tuple(new_cfg if i == where[1] else a for i, a in enumerate(args))
            else:
                kwargs = {**kwargs, where[1]: new_cfg}
            self._jqs_arena_reserved.update(quota_before=int(quota), quota_after=new_quota)
        else:
            logger.warning(
                f"Jet-QSparse prefill='fp8': no KV-cache byte quota (max_gpu_total_bytes) to carve the "
                f"FP8 arena ({nbytes / 2**30:.2f} GiB) from; it is allocated on top of the pool"
            )
        return args, kwargs

    def _jqs_arena_bytes_per_token(self, pretrained_config, mapping) -> int:
        """FP8 K+V bytes per token over this rank's attention layers, from the checkpoint geometry (before the V2 base
        manager exists; ``_jqs_arena_build`` checks it against the built layers)."""
        config = pretrained_config
        kv_heads = getattr(config, "num_key_value_heads", None) or config.num_attention_heads
        if not isinstance(kv_heads, int):
            kv_heads = max(int(x) for x in kv_heads if x)
        tp = 1 if (mapping is None or mapping.enable_attention_dp) else mapping.tp_size
        kv_heads = max(1, kv_heads // tp)
        head_dim = getattr(config, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = config.hidden_size // config.num_attention_heads
        return 2 * kv_heads * head_dim * len(self.jqs_sparse_layer_ids)

    def _jqs_arena_build(self) -> None:
        """After the V2 base manager is built: allocate the arena that ``_jqs_arena_reserve`` sized."""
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
            logger.warning(
                f"Jet-QSparse prefill='fp8': the arena's FP8 bytes per token are {exact}, the reservation "
                f"assumed {plan['per_token']}; the KV budget is off by "
                f"{(exact - plan['per_token']) * plan['pages'] * JQS_BLOCK / 2**30:.3f} GiB"
            )
        scales = load_fp8_scales(self.jqs_params.prefill_fp8_scales, self.jqs_sparse_layer_ids)
        device = torch.device("cuda", torch.cuda.current_device())
        self.jqs_prefill_arena = JQSPrefillArena(
            layers,
            plan["pages"],
            device,
            scales,
            reserved_bytes=plan["bytes"],
            mode=self.jqs_params.prefill_fp8_mode,
        )
        q0, q1 = plan["quota_before"], plan["quota_after"]
        carve = (
            f"carved out of the KV-cache quota {q0 / 2**30:.2f} -> {q1 / 2**30:.2f} GiB"
            if q0 is not None
            else "allocated on top of the KV pool (no byte quota)"
        )
        logger.info(
            f"Jet-QSparse prefill='fp8': transient FP8 KV arena of {plan['pages']} pages x {JQS_BLOCK} tokens "
            f"({plan['tokens']} tokens requested) over {len(layers)} attention layers, {exact} B per token, "
            f"{self.jqs_prefill_arena.nbytes / 2**30:.2f} GiB, {carve}; scales "
            f"{self.jqs_params.prefill_fp8_scales or 'unit'}"
        )

    def resize_context(self, req, num_tokens: int) -> bool:  # type: ignore[override]
        ok = super().resize_context(req, num_tokens)
        if ok and self.jqs_prefill_arena is not None:
            self.jqs_prefill_arena.on_context_chunk(req, num_tokens)
        return ok

    def update_context_resources(self, scheduled_batch):  # type: ignore[override]
        arena = self.jqs_prefill_arena
        if arena is not None:
            for req in scheduled_batch.context_requests:
                arena.after_step(req)
            arena.maybe_report()
        return super().update_context_resources(scheduled_batch)

    def free_resources(self, request, pin_on_release: bool = False):  # type: ignore[override]
        if self.jqs_prefill_arena is not None:
            self.jqs_prefill_arena.release(request.py_request_id)
        return super().free_resources(request, pin_on_release)

    def suspend_request(self, req) -> None:  # type: ignore[override]
        if self.jqs_prefill_arena is not None:
            self.jqs_prefill_arena.on_suspend(req)
        return super().suspend_request(req)

    def revert_allocate_context(self, req) -> bool:  # type: ignore[override]
        ok = super().revert_allocate_context(req)
        if ok and self.jqs_prefill_arena is not None:
            self.jqs_prefill_arena.revert_chunk(req)
        return ok

    def revert_unexecuted_context_chunk(self, req) -> None:  # type: ignore[override]
        super().revert_unexecuted_context_chunk(req)
        if self.jqs_prefill_arena is not None:
            self.jqs_prefill_arena.revert_chunk(req)

    # ------------------------------------------------------------------------------- page sizes --
    def get_layer_bytes_per_token(self, local_layer_idx: int, data_role: Role):  # type: ignore[override]
        if data_role in (Role.KEY, Role.VALUE, Role.ALL):
            hkv = self.num_kv_heads_per_layer[local_layer_idx]
            head_dim = self.head_dim_per_layer[local_layer_idx]
            if head_dim not in (64, 128, 256):
                raise ValueError(f"Jet-QSparse supports head_dim 64, 128 or 256, got {head_dim}")
            per_role = hkv * jqs_row_bytes(head_dim)
            return per_role * (self.kv_factor if data_role == Role.ALL else 1)
        return super().get_layer_bytes_per_token(local_layer_idx, data_role)

    def get_buffers(self, layer_idx: int, *args, **kwargs):  # type: ignore[override]
        raise NotImplementedError(
            "Jet-QSparse layers store a packed NVFP4 KV cache; there is no bf16 buffer view "
            "(use get_jqs_pool)"
        )

    def _iter_guard_candidate_buffers(self):  # type: ignore[override]
        logger.warning_once(
            "TRTLLM_KV_GUARD_PAGE does not apply to a Jet-QSparse KV cache (packed NVFP4 pages, no bf16 view): "
            "no guard page is reserved",
            key="jqs_guard_page",
        )
        return iter(())

    def _fill_fresh_kv_pages(self, request_id: int) -> None:  # type: ignore[override]
        if getattr(self, "_fresh_page_fill", None) is not None:
            logger.warning_once(
                "TRTLLM_KV_FRESH_PAGE_FILL does not apply to a Jet-QSparse KV cache (packed NVFP4 pages): fresh "
                "pages are not filled",
                key="jqs_fresh_page_fill",
            )

    def _iter_cache_buffers_for_invalid_check(self):
        """The warm-up NaN/Inf scan (and zero scrub): the attention layers' own K/V pages as bytes (a bf16-shaped view
        would run past the packed pool); other buffers (SSM state) as the base manager yields them."""
        jqs_layers = set(self.jqs_local_sparse_layer_ids())
        if isinstance(self, MambaHybridCacheManagerV2):
            for layer_id, buffer in super()._iter_cache_buffers_for_invalid_check():
                if layer_id not in jqs_layers:
                    yield layer_id, buffer
        for layer_id in sorted(jqs_layers):
            # A fresh view: the cached one was made inside inference mode by the first forward, and the scrub
            # (zero_) runs outside it.
            pool = self._jqs_pool_view(layer_id)
            yield layer_id, pool.u8[:, : 2 * pool.page_bytes]

    # ------------------------------------------------------------------- bf16 side buffers (bf16_blocks) --
    def jqs_bf16_enabled(self) -> bool:
        return self.jqs_params.bf16_blocks != "none"

    def jqs_bf16_layout(self) -> tuple:
        """``(sink, window)`` of the manager's ``bf16_blocks`` (``params.bf16_layout``)."""
        from .params import bf16_layout

        return bf16_layout(self.jqs_params.bf16_blocks, int(self.jqs_params.bf16_window_blocks))

    def _jqs_setup_bf16(self) -> None:
        """One bf16 side buffer per local attention layer (``1 + W`` blocks per request slot), one slot per
        IndexMapper index (built after the base manager, whose IndexMapper fixes the slot count)."""
        if not self.jqs_bf16_enabled():
            return
        from .bf16_blocks import side_buffer_shape, side_bytes_per_slot

        refused = {
            "kv_cache_config.enable_block_reuse": bool(getattr(self, "enable_block_reuse", False)),
            "disaggregated serving": bool(getattr(self, "is_disagg", False)),
            "a KV cache connector": getattr(self, "kv_connector_manager", None) is not None,
        }
        bad = [k for k, v in refused.items() if v]
        mode = self.jqs_params.bf16_blocks
        if bad:
            raise ValueError(
                f"Jet-QSparse bf16_blocks={mode!r} keeps blocks of each request in a bf16 side buffer "
                "filled by the request's own prefill; it cannot be combined with "
                + ", ".join(bad)
                + " (a restored prefix has no bf16 copy)"
            )
        _, window = self.jqs_bf16_layout()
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
            self._jqs_bf16[layer_id] = torch.zeros(
                side_buffer_shape(slots, hkv, head_dim, nbuf), dtype=torch.bfloat16, device=device
            )
            total += slots * side_bytes_per_slot(hkv, head_dim, nbuf)
        logger.info(
            f"Jet-QSparse bf16_blocks={mode!r}: bf16 side buffers of {nbuf} blocks for {len(self._jqs_bf16)} "
            f"attention layers x {slots} request slots = {total / 2**20:.1f} MiB"
        )

    def jqs_bf16_slots(self, request_ids) -> List[int]:
        """The side-buffer slot of each request: its V2 IndexMapper index (stable while its KV cache lives)."""
        mapper = self.index_mapper
        return [int(mapper.get_index(int(r))) for r in request_ids]

    def shutdown(self):  # type: ignore[override]
        if self.jqs_prefill_arena is not None:
            self.jqs_prefill_arena.final_report("shutdown")
        # The side buffers and the FP8 arena go with the manager (the KV-capacity estimation builds and drops one
        # before the real one).
        self.jqs_prefill_arena = None
        self._jqs_bf16 = {}
        self._jqs_pools = {}
        return super().shutdown()

    def _jqs_check_unbounded_windows(self) -> None:
        """Every attention layer Jet-QSparse serves keeps its whole KV cache: its kernels read from block 0."""
        windows = getattr(self, "max_attention_window_vec", None)
        if not windows:
            return
        bounded = {}
        for layer in self.jqs_local_sparse_layer_ids():
            window = windows[self.layer_offsets[layer]]
            if window is not None and window < self.max_seq_len:
                bounded[layer] = window
        if bounded:
            raise ValueError(
                f"Jet-QSparse does not support sliding-window attention: the KV cache keeps a window on layers "
                f"{bounded} (layer: tokens), from kv_cache_config.max_attention_window or the model's sliding "
                "layer types"
            )

    # ------------------------------------------------------------------------------------ views --
    def jqs_local_sparse_layer_ids(self) -> List[int]:
        return [i for i in self.jqs_sparse_layer_ids if i in self.layer_offsets]

    def get_jqs_pool(self, layer_idx: int) -> JQSPool:
        """Byte / fp32 views of ``layer_idx``'s slot array: slot ``s`` holds the K page at ``s * slot_bytes`` and the V
        page right after it (cached per layer), with the layer's bf16 side buffer when ``bf16_blocks`` is set."""
        pool = self._jqs_pools.get(layer_idx)
        if pool is None:
            pool = self._jqs_pool_view(layer_idx)
            side = self._jqs_bf16.get(layer_idx)
            if self.jqs_bf16_enabled() and side is None:
                raise RuntimeError(
                    f"Jet-QSparse bf16_blocks={self.jqs_params.bf16_blocks!r} but layer {layer_idx} "
                    "has no bf16 side buffer"
                )
            pool.bf16 = side
            if side is not None:
                pool.bf16_sink, pool.bf16_window = self.jqs_bf16_layout()
            self._jqs_pools[layer_idx] = pool
        return pool

    def _jqs_pool_view(self, layer_idx: int) -> JQSPool:
        from tensorrt_llm.runtime.kv_cache_manager_v2 import PageIndexMode

        local = self.layer_offsets[layer_idx]
        hkv = self.num_kv_heads_per_layer[local]
        head_dim = self.head_dim_per_layer[local]
        page_bytes = hkv * JQS_BLOCK * jqs_row_bytes(head_dim)
        page_stride = self.impl.get_page_stride(local, Role.KEY)
        if page_stride != page_bytes:
            raise RuntimeError(
                f"K page stride {page_stride} != packed NVFP4 page {page_bytes} B for layer {layer_idx}"
            )
        addr_k = self.impl.get_mem_pool_base_address(local, Role.KEY, PageIndexMode.SHARED)
        addr_v = self.impl.get_mem_pool_base_address(local, Role.VALUE, PageIndexMode.SHARED)
        if addr_v != addr_k + page_stride:
            raise RuntimeError(
                f"Jet-QSparse expects the K and V pages of layer {layer_idx} adjacent in one slot"
            )
        conv = self.impl.get_page_index_converter(local, Role.KEY)
        scale = int(conv.scale)
        if int(conv.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION:
            raise RuntimeError("Jet-QSparse does not support expanded V2 page indices")
        page_upper = self.impl.get_page_index_upper_bound(local, Role.KEY)
        total = page_upper + int(conv.layer_offset)
        if total % scale:
            raise RuntimeError(f"V2 storage inconsistency for K/V of layer {layer_idx}")
        slot_bytes = scale * page_bytes
        if slot_bytes % 16 or addr_k % 16:
            raise RuntimeError(f"Jet-QSparse pool of layer {layer_idx} is not 16-byte aligned")
        num_slots = total // scale
        u8 = convert_to_torch_tensor(TensorWrapper(addr_k, torch.uint8, [num_slots, slot_bytes]))
        kernels = resolve_decode_kernels(self.jqs_params.decode_kernels, head_dim)
        return JQSPool(u8, u8.view(torch.float32), slot_bytes, hkv, head_dim, kernels=kernels)

    def get_jqs_attention_pool_layout(self) -> tuple[int, int]:
        """``(pool_id, page_index_scale)`` shared by every local attention layer's K role."""
        if getattr(self, "_use_per_layer_page_tables", False):
            raise RuntimeError(
                "Jet-QSparse reads one shared attention page table per lifecycle group, but this KV cache manager "
                "builds per-layer page tables (kv_cache_config.enable_swa_scratch_reuse, explicit layer specs, or "
                "attention pages of different sizes in one lifecycle group)"
            )
        local_ids = self.jqs_local_sparse_layer_ids()
        if not local_ids:
            raise RuntimeError("Jet-QSparse cache manager has no local attention layer")
        first = self.layer_offsets[local_ids[0]]
        pool_id = self.layer_to_pool_mapping_dict[first]
        if pool_id >= self.num_attention_op_pools:
            raise RuntimeError(
                f"Jet-QSparse K/V pool {pool_id} is not in the attention block table "
                f"({self.num_attention_op_pools} pools)"
            )
        scale = int(self.impl.get_page_index_converter(first, Role.KEY).scale)
        for layer_id in local_ids:
            local = self.layer_offsets[layer_id]
            conv = self.impl.get_page_index_converter(local, Role.KEY)
            if self.layer_to_pool_mapping_dict[local] != pool_id or int(conv.scale) != scale:
                raise RuntimeError(
                    f"Jet-QSparse layers do not share one attention page mapping: layer {layer_id}"
                )
            if int(conv.expansion) != _IDENTITY_PAGE_INDEX_EXPANSION:
                raise RuntimeError("Jet-QSparse does not support expanded V2 page indices")
        if scale <= 0:
            raise RuntimeError(f"invalid V2 page-index scale for Jet-QSparse: {scale}")
        return pool_id, scale


class _JQSHybridMixin(JQSPoolMixin):
    """The Jet-QSparse layer of a model's V2 hybrid (Mamba / linear-attention) cache manager: the attention layers'
    pages hold the packed NVFP4 KV cache, the recurrent state stays the model manager's own."""

    def __init__(
        self,
        *args,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config: Optional[object] = None,
        layer_mask: Optional[List[bool]] = None,
        **kwargs,
    ) -> None:
        if layer_mask is None:
            raise ValueError(
                "Jet-QSparse hybrid cache allocation requires the full-attention layer mask"
            )
        if pretrained_config is None:
            # The V2 hybrid managers are built from the model config; they take the HF config from it.
            pretrained_config = getattr(kwargs.get("model_config"), "pretrained_config", None)
        self._jqs_setup(
            sparse_attention_config=sparse_attention_config,
            pretrained_config=pretrained_config,
            layer_mask=layer_mask,
            dtype=kwargs.get("dtype", DataType.HALF),
            tokens_per_block=kwargs["tokens_per_block"],
        )
        args, kwargs = self._jqs_arena_reserve(args, kwargs, pretrained_config)
        super().__init__(
            *args, layer_mask=layer_mask, pretrained_config=pretrained_config, **kwargs
        )
        self._jqs_check_unbounded_windows()
        self._jqs_setup_bf16()
        self._jqs_arena_build()

    @classmethod
    def _estimate_attention_cache_cost(  # type: ignore[override]
        cls, model_config, mapping, *, max_batch_size: int, tokens_per_block: int, **kwargs
    ):
        from tensorrt_llm._torch.pyexecutor.kv_cache.mamba_cache_manager import (
            _get_local_mamba_cache_layout,
        )
        from tensorrt_llm._torch.pyexecutor.resource_manager import KVCacheManager

        _, _, n_attn = _get_local_mamba_cache_layout(
            model_config,
            mapping,
            spec_config=kwargs.get("spec_config"),
            is_draft=kwargs.get("is_draft", False),
            use_separate_draft_kv_cache=kwargs.get("use_separate_draft_kv_cache", False),
        )
        if n_attn <= 0:
            return None, 0, 0
        bf16 = KVCacheManager.get_cache_size_per_token(model_config, mapping, num_layers=n_attn)
        return _packed_attention_bytes(bf16, model_config), 0, 0


# The hybrid cache managers Jet-QSparse serves (by class name): Nemotron-H (Mamba2) and Qwen3.5 / Qwen3-Next (GDN).
_SUPPORTED_HYBRID_MANAGERS = ("NemotronHybridCacheManager", "Qwen35HybridCacheManager")
_HYBRID_MANAGERS: Dict[type, type] = {}


def jqs_hybrid_cache_manager(base: type) -> type:
    """The Jet-QSparse variant of the model's V2 hybrid cache manager ``base`` (created once per base, and bound in
    this module under its name)."""
    if (
        not issubclass(base, MambaHybridCacheManagerV2)
        or base.__name__ not in _SUPPORTED_HYBRID_MANAGERS
    ):
        raise ValueError(
            f"Jet-QSparse does not support hybrid models served by {base.__name__} (supported: "
            f"{', '.join(_SUPPORTED_HYBRID_MANAGERS)})"
        )
    cls = _HYBRID_MANAGERS.get(base)
    if cls is None:
        name = f"JQSparse{base.__name__}"
        cls = type(
            name,
            (_JQSHybridMixin, base),
            {
                "__doc__": f"``{base.__name__}`` with a packed NVFP4 KV cache on the attention layers (Jet-QSparse).",
                "__module__": __name__,
                "__init__": _JQSHybridMixin.__init__,
            },
        )
        globals()[name] = cls
        _HYBRID_MANAGERS[base] = cls
    return cls


class JQSparseKVCacheManagerV2(JQSPoolMixin, KVCacheManagerV2):
    """Dense-model V2 manager with a packed NVFP4 KV cache on every attention layer."""

    def __init__(
        self,
        *args,
        sparse_attention_config: Optional["SparseAttentionConfig"] = None,
        pretrained_config: Optional[object] = None,
        layer_mask: Optional[List[bool]] = None,
        **kwargs,
    ) -> None:
        self._jqs_setup(
            sparse_attention_config=sparse_attention_config,
            pretrained_config=pretrained_config,
            layer_mask=layer_mask,
            dtype=kwargs.get("dtype", DataType.HALF),
            tokens_per_block=kwargs["tokens_per_block"],
        )
        args, kwargs = self._jqs_arena_reserve(args, kwargs, pretrained_config)
        super().__init__(
            *args, layer_mask=layer_mask, pretrained_config=pretrained_config, **kwargs
        )
        self._jqs_check_unbounded_windows()
        self._jqs_setup_bf16()
        self._jqs_arena_build()

    @classmethod
    def get_cache_size_per_token(
        cls, model_config, mapping, num_layers: Optional[int] = None, *args, **kwargs
    ):  # type: ignore[override]
        raw = super().get_cache_size_per_token(model_config, mapping, num_layers, *args, **kwargs)
        if isinstance(raw, tuple):
            return (_packed_attention_bytes(raw[0], model_config), raw[1])
        return _packed_attention_bytes(raw, model_config)


__all__ = [
    "JQSPoolMixin",
    "JQSparseKVCacheManagerV2",
    "attention_layer_ids_from_config",
    "check_served_params",
    "jqs_hybrid_cache_manager",
]
