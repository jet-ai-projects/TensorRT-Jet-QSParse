# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lowered SpargeAttn parameters and optional sparsity statistics."""

import atexit
import json
import os
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch

from ..params import SparseParams

PerHeadValue = Union[float, List[float]]


@dataclass(kw_only=True)
class SpargeParams(SparseParams):
    """Per-layer SpargeAttn settings consumed by ``SpargeFmha``.

    ``simthreshd1`` (theta), ``cdfthreshd`` (tau), ``topk`` and ``pvthreshd`` (stage-2
    threshold magnitude in log2 units; ``None`` disables stage 2) are scalars or
    per-query-head lists. Exactly one of ``cdfthreshd`` and ``topk`` is set.
    """

    algorithm: str = "sparge"
    layer_idx: int = -1
    simthreshd1: PerHeadValue = -0.1
    cdfthreshd: Optional[PerHeadValue] = None
    topk: Optional[PerHeadValue] = 0.5
    pvthreshd: Optional[PerHeadValue] = None
    attention_sink: bool = False
    smooth_k: bool = True
    min_seq_len: int = 0
    implementation: str = "triton"
    selection: str = "release"
    collect_stats: bool = False
    # Unused by SpargeAttn; read by the shared sparse hooks when indices are present.
    indices_block_size: int = 0

    def use_sparse_prefill(self, metadata) -> bool:
        """Whether this batch's context phase runs SpargeAttn (host-side, graph-invariant).

        Requires every context request to attend only to its own new tokens (no reused
        or chunked prefix in the KV cache) and at least one prompt of ``min_seq_len``
        tokens or more.
        """
        num_contexts = metadata.num_contexts
        if num_contexts <= 0:
            return False
        prompt_lens = metadata.prompt_lens_cpu_runtime[:num_contexts]
        kv_lens = metadata.kv_lens_runtime[:num_contexts]
        if not torch.equal(prompt_lens, kv_lens):
            return False
        return int(prompt_lens.max()) >= self.min_seq_len


class SpargeStats:
    """Process-wide per-layer block counters, dumped as JSON at exit.

    Enabled by ``collect_stats``; written to ``$TRTLLM_SPARGE_STATS_DIR`` (default: cwd).
    Counters stay on the GPU until exit, so collection adds no host synchronization.
    """

    _lock = threading.Lock()
    _layers: Dict[int, Dict[str, torch.Tensor]] = {}
    _registered = False
    _calls = 0
    # Executor workers are often torn down without running atexit hooks, so also flush
    # periodically (one host sync per flush).
    FLUSH_EVERY = 64

    @classmethod
    def record(
        cls,
        layer_idx: int,
        *,
        valid_blocks: int,
        qk_blocks: torch.Tensor,
        pv_blocks: Optional[torch.Tensor],
        tokens: int,
    ) -> None:
        with cls._lock:
            entry = cls._layers.get(layer_idx)
            if entry is None:
                device = qk_blocks.device
                entry = {
                    name: torch.zeros((), dtype=torch.int64, device=device)
                    for name in ("valid_blocks", "qk_blocks", "pv_blocks", "tokens", "calls")
                }
                cls._layers[layer_idx] = entry
                if not cls._registered:
                    atexit.register(cls.dump)
                    cls._registered = True
            entry["valid_blocks"] += valid_blocks
            entry["qk_blocks"] += qk_blocks.to(torch.int64)
            entry["pv_blocks"] += (pv_blocks if pv_blocks is not None else qk_blocks).to(
                torch.int64
            )
            entry["tokens"] += tokens
            entry["calls"] += 1
            cls._calls += 1
            flush = cls._calls % cls.FLUSH_EVERY == 0
        if flush:
            cls.dump()

    @classmethod
    def summary(cls) -> Dict[str, dict]:
        out = {}
        tot = {"valid_blocks": 0, "qk_blocks": 0, "pv_blocks": 0}
        for layer_idx, entry in sorted(cls._layers.items()):
            vals = {k: int(v.item()) for k, v in entry.items()}
            valid = max(vals["valid_blocks"], 1)
            vals["qk_sparsity"] = 1.0 - vals["qk_blocks"] / valid
            vals["pv_sparsity"] = 1.0 - vals["pv_blocks"] / valid
            vals["sparsity"] = 1.0 - (vals["qk_blocks"] + vals["pv_blocks"]) / (2 * valid)
            out[str(layer_idx)] = vals
            for key in tot:
                tot[key] += vals[key]
        valid = max(tot["valid_blocks"], 1)
        out["all"] = dict(
            tot,
            qk_sparsity=1.0 - tot["qk_blocks"] / valid,
            pv_sparsity=1.0 - tot["pv_blocks"] / valid,
            sparsity=1.0 - (tot["qk_blocks"] + tot["pv_blocks"]) / (2 * valid),
        )
        return out

    @classmethod
    def dump(cls) -> None:
        if not cls._layers:
            return
        out_dir = os.environ.get("TRTLLM_SPARGE_STATS_DIR", ".")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"sparge_stats_pid{os.getpid()}.json")
        with open(path, "w") as f:
            json.dump(cls.summary(), f, indent=1)
