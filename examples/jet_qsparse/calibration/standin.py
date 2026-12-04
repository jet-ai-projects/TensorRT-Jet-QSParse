#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Speed-only stand-ins for the two calibration files every final Jet-QSparse arm reads.

For a model whose real calibration files you do not have. They are not a calibration: never use them for accuracy.

    python3 examples/jet_qsparse/calibration/standin.py --model-dir <HF model dir> --model-name <key> \
        --calib-root <dir>

writes, under ``--calib-root`` (``JQS_CALIB_ROOT``), the layout the method fragments read:

* ``qtransforms/<key>/mean_sel.pt``: the transform-file format with a zero key mean on every attention layer and KV
  head -- the same fused K-store path as a calibrated mean, numerically the identity;
* ``s3_impl/fp8_scales/v2/<key>.json``: unit FP8 prefill scales (the engine's default without a scale file).

A fixed block budget (``union_blocks``) and the dense NVFP4 decode select the same number of blocks and run the same
kernels whatever these values are, so stand-ins serve their decode-speed runs; the tau / cap arms (``rho``,
``budget.json``) need a real budget table. Existing files are kept unless ``--force`` is given: the stand-ins take the
calibrated files' names. The attention layers
follow the engine's rule (``attention_layer_ids_from_config``): ``hybrid_override_pattern`` ``*`` positions,
``layer_types`` / ``layers_block_type``, ``full_attention_interval``, else every layer.
"""

import argparse
import json
import os
from pathlib import Path

import torch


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


NOTE = (
    "SPEED-ONLY STAND-IN (examples/jet_qsparse/calibration/standin.py): {what}. Not a calibration: valid for "
    "decode-speed runs of the fixed-budget / dense-NVFP4 arms only, never for accuracy."
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", type=Path, default=os.environ.get("JQS_MODEL_DIR"))
    ap.add_argument("--model-name", default=os.environ.get("JQS_MODEL_NAME"))
    ap.add_argument("--calib-root", type=Path, default=os.environ.get("JQS_CALIB_ROOT"))
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    a = ap.parse_args()
    if not (a.model_dir and a.model_name and a.calib_root):
        ap.error(
            "needs --model-dir, --model-name and --calib-root (or JQS_MODEL_DIR, JQS_MODEL_NAME, JQS_CALIB_ROOT)"
        )
    cfg = json.loads((a.model_dir / "config.json").read_text())
    text = (
        cfg["text_config"]
        if cfg.get("text_config") is not None and cfg.get("num_hidden_layers") is None
        else cfg
    )
    ids = attention_layers(cfg)
    kv = int(text.get("num_key_value_heads") or text["num_attention_heads"])
    d = int(text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"])
    per_layer = {
        o: {
            "mu": torch.zeros(kv, d, dtype=torch.float32),
            "s": None,
            "hadamard_seed": None,
            "rotate_v": False,
        }
        for o in range(len(ids))
    }
    tdir = a.calib_root / "qtransforms" / a.model_name
    sdir = a.calib_root / "s3_impl" / "fp8_scales" / "v2"
    existing = [p for p in (tdir / "mean_sel.pt", sdir / f"{a.model_name}.json") if p.exists()]
    if existing and not a.force:
        ap.error("refusing to overwrite " + ", ".join(map(str, existing)) + " (pass --force)")
    tdir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"attn_layers": ids, "per_layer": per_layer, "notes": NOTE.format(what="zero key mean")},
        tdir / "mean_sel.pt",
    )
    sdir.mkdir(parents=True, exist_ok=True)
    one = [1.0] * len(ids)
    (sdir / f"{a.model_name}.json").write_text(
        json.dumps(
            {
                "q": one,
                "k": one,
                "v": one,
                "meta": {"note": NOTE.format(what="unit FP8 prefill scales"), "attn_layers": ids},
            },
            indent=1,
        )
    )
    print(
        f"{a.model_name}: attention layers {ids} ({len(ids)}), KV heads {kv}, head_dim {d} -> {a.calib_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
