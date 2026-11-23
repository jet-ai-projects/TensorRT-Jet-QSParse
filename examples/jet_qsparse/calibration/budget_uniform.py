#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The uniform budget table a budget calibration run serves with: tau = 0.125 and cap_tok = 1 (cap lifted) for every
attention layer and query head of a model.

    python3 examples/jet_qsparse/calibration/budget_uniform.py --model-dir <HF model dir> --out budget_uniform.json

Attention layers: the KV-bearing layers of the model's ``config.json`` (``hybrid_override_pattern`` ``*`` positions;
``layer_types`` / ``layers_block_type``; ``full_attention_interval``; else every layer), the rule of the engine's
``attention_layer_ids_from_config``. Query heads: ``num_attention_heads``.
"""
import argparse
import json
from pathlib import Path

TAU0 = 0.125


def attention_layers(cfg: dict) -> list:
    if cfg.get("text_config") is not None and cfg.get("num_hidden_layers") is None:
        cfg = cfg["text_config"]
    pattern = cfg.get("hybrid_override_pattern")
    if pattern:
        return [i for i, t in enumerate(pattern) if t == "*"]
    n = cfg.get("num_hidden_layers")
    for attr in ("layer_types", "layers_block_type"):
        types = cfg.get(attr)
        if types:
            ids = [i for i, t in enumerate(types) if t in ("attention", "full_attention", "*")]
            if ids:
                return ids
    interval = cfg.get("full_attention_interval")
    if isinstance(interval, int) and interval > 0 and n:
        return [i for i in range(n) if i % interval == interval - 1]
    return list(range(n)) if n else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    cfg = json.loads((a.model_dir / "config.json").read_text())
    inner = cfg["text_config"] if cfg.get("text_config") is not None and cfg.get("num_attention_heads") is None else cfg
    layers, heads = attention_layers(cfg), int(inner["num_attention_heads"])
    table = {"tau": [[TAU0] * heads for _ in layers], "cap_tok": [[1.0] * heads for _ in layers],
             "meta": {"kind": "uniform calibration table (tau0 = 0.125, cap lifted)", "attention_layers": layers,
                      "num_q_heads": heads}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(table))
    print(f"{a.out}: {len(layers)} attention layers x {heads} query heads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
