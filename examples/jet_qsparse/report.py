#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report one wave of ``bench.py`` runs: decode TPOT against the wave's dense bf16 arm, and the KV pools.

    python3 examples/jet_qsparse/report.py <run dir> [<run dir> ...]

A run dir holds ``<arm>.json`` (``bench.py --out``) and ``<arm>.log`` (its output, for the pool sizes) per arm, the
``dense`` arm among them. Per cell, against the same cell of the dense arm: decode cells the TPOT, prefill cells the
TTFT, capacity cells the output rate, each as a speedup (> 1: the arm is faster). Batch in window = the mean
number of requests decoding while the measured request decodes (``bench.py``'s ``batch_during_tpot``). Pool tokens
(est.) = (the KV manager's device quota - its fixed per-request state) / KV bytes per token, from the engine log: the
memory estimator's linear cost, not a count of allocated pages.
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
        m = re.search(
            r"kv size per token is (\d+) bytes/token(?: \+ (\d+) bytes fixed cost)?", line
        )
        if m:
            per_tok, fixed = int(m.group(1)), int(m.group(2) or 0)
        m = re.search(r"KV cache manager v2 device quota set to ([\d.]+)GiB", line)
        if m:
            quota = float(m.group(1))
    if per_tok is None or quota is None:
        return None
    return per_tok, (quota * 2**30 - fixed) / per_tok


def main() -> int:
    for d in map(Path, sys.argv[1:]):
        runs = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}
        if "dense" not in runs:
            print(f"{d}: no dense arm")
            continue
        model = runs["dense"]["model"]
        dense = {(c["kind"], c["isl"], c["osl"], c["batch"]): c for c in runs["dense"]["cells"]}
        dpool = pool(d / "dense.log")
        print(f"## {d.name} ({model})")
        print(
            "| arm | cell | metric | arm | dense | x dense | batch in window | KV B/token | "
            "pool tokens (est.) | pool x dense |"
        )
        print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm, r in runs.items():
            p = pool(d / f"{arm}.log")
            ps = f"{p[0]:,} | {p[1] / 1e6:.2f}M | " if p else "- | - | "
            px = f"{p[1] / dpool[1]:.2f}" if p and dpool else "-"
            for c in r["cells"]:
                ref = dense.get((c["kind"], c["isl"], c["osl"], c["batch"]))
                if ref is None:
                    continue
                # decode cells: TPOT (lower is better); prefill: TTFT; capacity: output rate (higher is better)
                if c["kind"] in ("decode", "longgen") and "tpot_ms" in c:
                    metric, a_val, d_val = "TPOT ms", c["tpot_ms"], ref["tpot_ms"]
                    ratio = d_val / a_val
                elif c["kind"] == "prefill":
                    metric, a_val, d_val = "TTFT s", c["ttft_s"], ref["ttft_s"]
                    ratio = d_val / a_val
                else:
                    metric, a_val, d_val = "out tok/s", c["out_tok_s"], ref["out_tok_s"]
                    ratio = a_val / d_val
                cell = f"{c['kind']} {c['isl'] // 1024}K x {c['batch']}"
                bw = c.get("batch_during_tpot", "-")
                print(
                    f"| {arm} | {cell} | {metric} | {a_val:.2f} | {d_val:.2f} | {ratio:.2f} | {bw} | {ps}{px} |"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
