#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The FP8 prefill scale file (``prefill_fp8_scales``, v2) from FP8 audit logs.

    python3 examples/jet_qsparse/calibration/fp8_scales.py --out <model>.json <audit log> [<audit log> ...]

An audit log is the output of a run with ``prefill: fp8`` at unit scales and ``JQS_FP8_AUDIT=1`` (``capture.py``):
at exit the engine prints one ``FP8_AUDIT layer=<L> <q|k|v>: amax/s=<x> ...`` line per attention layer and kind.

* v1 (the audit rule): per (layer, kind) the largest amax over all logs, and the power-of-two scale ``s`` with
  ``amax / s`` in (112, 224] -- one binade of headroom below e4m3's 448.
* v2 (the file the paper served): K at unit scale (scaling K never helped, and the audited K scale clipped one model's
  keys on 256K prompts); Q and V at 2 x their v1 scale, one more binade of headroom.

Written as ``{"q": [...], "k": [...], "v": [...], "meta": {...}}``, one entry per attention layer in layer order.
"""
import argparse
import json
import math
import re
from pathlib import Path

LINE = re.compile(r"FP8_AUDIT layer=(\d+) ([qkv]): amax/s=([0-9.eE+-]+)")


def pow2_scale(amax: float) -> float:
    return 2.0 ** math.ceil(math.log2(amax / 224.0)) if amax > 0 else 1.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("logs", nargs="+", type=Path)
    a = ap.parse_args()
    amax = {}
    for lg in a.logs:
        for m in LINE.finditer(lg.read_text(errors="replace")):
            key = (int(m.group(1)), m.group(2))
            amax[key] = max(amax.get(key, 0.0), float(m.group(3)))
    layers = sorted({l for l, _ in amax})
    missing = [(l, k) for l in layers for k in "qkv" if (l, k) not in amax]
    if not layers or missing:
        raise SystemExit(f"no complete audit in the logs (missing {missing[:6]})")
    v1 = {k: [pow2_scale(amax[(l, k)]) for l in layers] for k in "qkv"}
    v2 = {"q": [2.0 * s for s in v1["q"]], "k": [1.0] * len(layers), "v": [2.0 * s for s in v1["v"]],
          "meta": {"attention_layers": layers, "rule": "v2: K unit; Q and V 2 x the audit scale (amax/s in (112, 224])",
                   "v1": v1, "amax": {f"{l}.{k}": amax[(l, k)] for l in layers for k in "qkv"}}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(v2, indent=1))
    print(f"{a.out}: {len(layers)} attention layers; q={v2['q']} v={v2['v']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
