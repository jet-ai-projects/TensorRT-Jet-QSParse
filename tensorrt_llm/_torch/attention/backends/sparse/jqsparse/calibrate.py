# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fit a Jet-QSparse budget table (``tau``, ``cap_tok`` per attention layer and query head).

The reference's certified tables for Qwen and Nemotron are not published; the notes of the reference (the authors'
research implementation, not published) record their statistics (mean tau0 0.1249 / 0.1260, cap_tok mean 0.404 /
0.593) and their provenance: "page 16; p99 of measured per-head token demand, cap-lifted run". This module rebuilds
a table by that rule from the samples of a calibration run of the sparse operator with the cap lifted, one
``layer_<idx>.pt`` file per attention layer (the TensorRT-LLM integration does not record these samples; the
capture is part of the paper's pinned engine snapshot):

* ``tau0`` = a uniform omitted-mass budget (default 0.125, the certified tables' mean; the rule that
  shaped their per-head tau0 is not documented);
* ``cap_tok`` = per (layer, head), the p99 over decode steps of the fraction of the context (16-key
  pages) the head needs to keep its omitted mass <= tau0.

    python -m tensorrt_llm._torch.attention.backends.sparse.jqsparse.calibrate \\
        --samples-dir <dir> --out budget.json [--tau0 0.125 --quantile 0.99]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import torch


def fit(samples_dir: str, tau0: float = 0.125, quantile: float = 0.99, meta: dict | None = None) -> dict:
    files = sorted(glob.glob(os.path.join(samples_dir, "layer_*.pt")),
                   key=lambda f: int(re.search(r"layer_(\d+)\.pt$", f).group(1)))
    if not files:
        raise FileNotFoundError(f"no layer_*.pt calibration samples in {samples_dir}")
    taus, caps, summary = [], [], {}
    for f in files:
        st = torch.load(f, map_location="cpu", weights_only=True)
        grid = [float(x) for x in st["taus"]]
        if tau0 not in grid:
            raise ValueError(f"{f}: tau0={tau0} not in the calibrated grid {grid}")
        k = grid.index(tau0)
        x = st["samples"][:, :, k].double()  # [head-steps rows, H]
        cap = torch.quantile(x, quantile, dim=0).clamp(1e-4, 1.0)
        taus.append([tau0] * x.shape[1])
        caps.append([round(float(c), 6) for c in cap])
        summary[int(st["layer"])] = {
            "rows": int(x.shape[0]),
            "demand_mean_by_tau": {str(t): round(float(st["samples"][:, :, i].mean()), 5) for i, t in enumerate(grid)},
            "cap_mean": round(float(cap.mean()), 5), "cap_min": round(float(cap.min()), 5),
            "cap_max": round(float(cap.max()), 5),
            "len_p50": int(st["lens"].double().median()), "len_max": int(st["lens"].max()),
        }
    table = {
        "tau": taus,
        "cap_tok": caps,
        "meta": dict(meta or {}, rule=f"tau0 uniform {tau0}; cap_tok = p{int(round(quantile * 100))} of per-head "
                     "16-key-page token demand at tau0, cap-lifted run", layers=sorted(summary),
                     head_steps=sum(v["rows"] for v in summary.values()) * len(taus[0])),
    }
    return {"table": table, "summary": summary}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--samples-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau0", type=float, default=0.125)
    ap.add_argument("--quantile", type=float, default=0.99)
    ap.add_argument("--meta", default="{}")
    a = ap.parse_args(argv)
    res = fit(a.samples_dir, a.tau0, a.quantile, json.loads(a.meta))
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res["table"], f)
    os.replace(tmp, a.out)
    with open(os.path.splitext(a.out)[0] + "_summary.json", "w") as f:
        json.dump(res["summary"], f, indent=1)
    caps = [c for row in res["table"]["cap_tok"] for c in row]
    print(f"JQS_CALIB_FIT layers={len(res['table']['tau'])} heads={len(res['table']['tau'][0])} "
          f"cap_tok mean={sum(caps) / len(caps):.4f} min={min(caps):.4f} max={max(caps):.4f} -> {a.out}")


if __name__ == "__main__":
    main()
