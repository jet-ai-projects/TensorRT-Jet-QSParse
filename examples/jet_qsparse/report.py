#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read one wave of ``bench.py`` runs: the decode TPOT of every arm against the same wave's dense bf16 arm, and every
run's KV pool.

    python3 examples/jet_qsparse/report.py <run dir> [<run dir> ...]

A run dir holds ``<arm>.json`` (``bench.py --out``) and ``<arm>.log`` (its output, for the pool sizes) per arm, the
``dense`` arm among them. TPOT ratio = dense TPOT / arm TPOT (> 1: the arm decodes faster). Pool tokens = (the KV
manager's device quota - its fixed per-request state) / KV bytes per token, from the engine log.
"""
import json
import re
import sys
from pathlib import Path


def pool(log: Path):
    per_tok = fixed = quota = None
    if not log.is_file():
        return None
    for line in log.read_text(errors="replace").splitlines():
        m = re.search(r"kv size per token is (\d+) bytes/token \+ (\d+)", line)
        if m:
            per_tok, fixed = int(m.group(1)), int(m.group(2))
        m = re.search(r"KV cache manager v2 device quota set to ([\d.]+)GiB", line)
        if m:
            quota = float(m.group(1))
    if per_tok is None or quota is None:
        return None
    return per_tok, (quota * 2 ** 30 - fixed) / per_tok


def main() -> int:
    for d in map(Path, sys.argv[1:]):
        runs = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}
        if "dense" not in runs:
            print(f"{d}: no dense arm")
            continue
        model = runs["dense"]["model"]
        dense = {(c["kind"], c["isl"], c["batch"]): c for c in runs["dense"]["cells"]}
        dpool = pool(d / "dense.log")
        print(f"## {d.name} ({model})")
        print("| arm | cell | TPOT ms | dense TPOT ms | TPOT x dense | KV B/token | pool tokens | pool x dense |")
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for arm, r in runs.items():
            p = pool(d / f"{arm}.log")
            for c in r["cells"]:
                key = (c["kind"], c["isl"], c["batch"])
                if "tpot_ms" not in c or key not in dense:
                    continue
                ratio = dense[key]["tpot_ms"] / c["tpot_ms"]
                ps = f"{p[0]:,} | {p[1] / 1e6:.2f}M | " if p else "- | - | "
                px = f"{p[1] / dpool[1]:.2f}" if p and dpool else "-"
                print(f"| {arm} | {c['kind']} {c['isl'] // 1024}K x {c['batch']} | {c['tpot_ms']:.2f} | "
                      f"{dense[key]['tpot_ms']:.2f} | {ratio:.2f} | {ps}{px} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
