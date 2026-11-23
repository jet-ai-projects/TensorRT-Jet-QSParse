# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loki PCA calibration (paper Sec. 3 and 5; reference ``pca_analysis/pca.py``).

The reference code saves the keys of every layer while evaluating perplexity on a calibration set
(``evaluate_tasks.py --save-tensors``: WikiText-2 validation, 4096-token windows, dense attention),
then fits ``sklearn.decomposition.PCA()`` per (layer, KV head) on the "pre-rotary" keys (before
RoPE) and on the "post-rotary" keys (after RoPE). Here the same two steps run on the serving engine
itself, so the keys are exactly the vectors the engine caches:

1. **collect** -- serve the calibration prompts with ``sparse_attention_config: {algorithm: loki}``
   (no ``calibration_file``) and ``LOKI_CALIB_DIR=<dir>`` in the environment. Every Loki layer then
   runs dense and unrotated and, over every PREFILL token, accumulates per KV head the count, the
   sum and the sum of outer products of its post-RoPE keys and of its pre-RoPE keys (after the
   model's key normalisation, if any), rewriting ``<dir>/layer_<idx>.pt`` after each prefill step.
2. **fit** -- ``python -m tensorrt_llm._torch.attention.backends.sparse.loki.calibrate --stats-dir
   <dir> --out-dir <out>`` computes the PCA of each (layer, KV head) from those moments (centred
   covariance, eigen-decomposition in float64 -- the principal axes sklearn's PCA returns) and writes
   ``loki_pca_prerotary.pt`` and ``loki_pca_postrotary.pt``: the ``calibration_file`` Loki serves with.

File format (``torch.save``): ``{"format": "loki-pca-v1", "rotary_type": ..., "meta": {...},
"layers": {layer_idx: {"components": [KV, D, D] float32 (rows = principal axes, descending
variance), "mean": [KV, D], "explained_variance_ratio": [KV, D], "num_keys": int}}}``.
"""

from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import re
from typing import Optional

import torch

from .reference import pca_from_moments

FORMAT = "loki-pca-v1"
ROTARY_TYPES = ("prerotary", "postrotary")


class LokiKeyMoments:
    """Running per-KV-head moments of one layer's keys (float64 on the device)."""

    def __init__(self, layer_idx: int, num_kv_heads: int, head_dim: int, device) -> None:
        self.layer_idx = int(layer_idx)
        self.n = 0
        z1 = lambda: torch.zeros((num_kv_heads, head_dim), dtype=torch.float64, device=device)  # noqa: E731
        z2 = lambda: torch.zeros(  # noqa: E731
            (num_kv_heads, head_dim, head_dim), dtype=torch.float64, device=device
        )
        self.sum = {r: z1() for r in ROTARY_TYPES}
        self.outer = {r: z2() for r in ROTARY_TYPES}

    @torch.no_grad()
    def add(self, k_post: torch.Tensor, k_pre: torch.Tensor) -> None:
        """Add ``[N, KV, D]`` post-RoPE and pre-RoPE keys of the same ``N`` tokens."""
        if k_post.shape != k_pre.shape:
            raise ValueError(f"pre/post key shapes differ: {tuple(k_pre.shape)} vs {tuple(k_post.shape)}")
        n = k_post.shape[0]
        if n == 0:
            return
        for name, x in (("postrotary", k_post), ("prerotary", k_pre)):
            xf = x.float().transpose(0, 1)  # [KV, N, D]
            self.sum[name] += xf.sum(1).double()
            self.outer[name] += torch.bmm(xf.transpose(1, 2), xf).double()
        self.n += n

    def save(self, path: str) -> None:
        state = {
            "layer_idx": self.layer_idx,
            "n": self.n,
            **{f"sum_{r}": self.sum[r].cpu() for r in ROTARY_TYPES},
            **{f"outer_{r}": self.outer[r].cpu() for r in ROTARY_TYPES},
        }
        tmp = f"{path}.tmp{os.getpid()}"
        torch.save(state, tmp)
        os.replace(tmp, path)


def fit(stats_dir: str, out_dir: str, meta: Optional[dict] = None) -> dict:
    """Moments in ``stats_dir`` -> ``out_dir/loki_pca_{prerotary,postrotary}.pt``; returns a summary."""
    files = sorted(glob.glob(os.path.join(stats_dir, "layer_*.pt")))
    if not files:
        raise FileNotFoundError(f"no layer_*.pt moment files in {stats_dir}")
    os.makedirs(out_dir, exist_ok=True)
    per_type: dict = {r: {} for r in ROTARY_TYPES}
    summary: dict = {"layers": {}}
    for path in files:
        m = re.search(r"layer_(\d+)\.pt$", path)
        if m is None:
            continue
        st = torch.load(path, map_location="cpu", weights_only=True)
        layer = int(st["layer_idx"])
        n = int(st["n"])
        summary["layers"][layer] = {"num_keys": n}
        for r in ROTARY_TYPES:
            comps, mean, ratio = pca_from_moments(n, st[f"sum_{r}"], st[f"outer_{r}"])
            per_type[r][layer] = {
                "components": comps.float(),
                "mean": mean.float(),
                "explained_variance_ratio": ratio.float(),
                "num_keys": n,
            }
            cum = ratio.cumsum(-1)
            rank90 = (cum < 0.90).sum(-1) + 1  # Rank_{l,h}@90 (paper Eq. 2)
            summary["layers"][layer][f"rank90_{r}"] = rank90.tolist()
            d = comps.shape[-1]
            summary["layers"][layer][f"var_first_quarter_{r}"] = cum[:, d // 4 - 1].tolist()
    written = {}
    for r in ROTARY_TYPES:
        out = os.path.join(out_dir, f"loki_pca_{r}.pt")
        data = {"format": FORMAT, "rotary_type": r, "meta": dict(meta or {}), "layers": per_type[r]}
        tmp = f"{out}.tmp{os.getpid()}"
        torch.save(data, tmp)
        os.replace(tmp, out)
        written[r] = out
    summary["files"] = written
    with open(os.path.join(out_dir, "loki_pca_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


@functools.lru_cache(maxsize=4)
def _load(path: str) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a Loki PCA file ({FORMAT}); write it with loki/calibrate.py")
    return data


def load_components(path: str, layer_idx: int) -> torch.Tensor:
    """``[KV, D, D]`` float32 principal axes (rows, descending variance) of ``layer_idx``."""
    layers = _load(path)["layers"]
    entry = layers.get(int(layer_idx), layers.get(str(layer_idx)))
    if entry is None:
        raise KeyError(f"Loki calibration {path} has no layer {layer_idx} (has {sorted(layers)})")
    return entry["components"].float()


def rotary_type_of(path: str) -> str:
    return str(_load(path).get("rotary_type", "?"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stats-dir", required=True, help="LOKI_CALIB_DIR of the collect run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--meta", default="{}", help="JSON object stored in the files' meta")
    args = ap.parse_args(argv)
    summary = fit(args.stats_dir, args.out_dir, json.loads(args.meta))
    for layer, info in sorted(summary["layers"].items()):
        print(
            f"layer {layer}: keys={info['num_keys']} "
            + " ".join(f"rank90_{r}={info[f'rank90_{r}']}" for r in ROTARY_TYPES)
        )
    print(json.dumps(summary["files"]))


if __name__ == "__main__":
    main()
