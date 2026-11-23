#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SPEED-ONLY stand-ins for the two calibration files every final Jet-QSparse arm reads, for a model whose real
calibration files you do not have. They are not a calibration: never use them for accuracy.

    python3 examples/jet_qsparse/calibration/standin.py --model-dir <HF model dir> --model-name <key> \\
        --calib-root <dir>

writes, under ``--calib-root`` (``JQS_CALIB_ROOT``), the layout the method fragments read:

* ``qtransforms/<key>/mean_sel.pt``: the transform-file format with a zero key mean on every attention layer and KV
  head -- the same fused K-store path as a calibrated mean, numerically the identity;
* ``s3_impl/fp8_scales/v2/<key>.json``: unit FP8 prefill scales (the engine's default without a scale file).

A fixed block budget (``union_blocks``) and the dense NVFP4 decode do the same work whatever these values are, so their
decode speed is unaffected; the tau / cap arms (``rho``, ``budget.json``) need a real budget table. The attention layers
are the engine's (``budget_uniform.attention_layers``).
"""
import argparse
import json
import os
from pathlib import Path

import torch
from budget_uniform import attention_layers

NOTE = ("SPEED-ONLY STAND-IN (examples/jet_qsparse/calibration/standin.py): {what}. Not a calibration: valid for "
        "decode-speed runs of the fixed-budget / dense-NVFP4 arms only, never for accuracy.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", type=Path, default=os.environ.get("JQS_MODEL_DIR"))
    ap.add_argument("--model-name", default=os.environ.get("JQS_MODEL_NAME"))
    ap.add_argument("--calib-root", type=Path, default=os.environ.get("JQS_CALIB_ROOT"))
    a = ap.parse_args()
    if not (a.model_dir and a.model_name and a.calib_root):
        ap.error("needs --model-dir, --model-name and --calib-root (or JQS_MODEL_DIR, JQS_MODEL_NAME, JQS_CALIB_ROOT)")
    cfg = json.loads((a.model_dir / "config.json").read_text())
    text = cfg["text_config"] if cfg.get("text_config") is not None and cfg.get("num_hidden_layers") is None else cfg
    ids = attention_layers(cfg)
    kv = int(text.get("num_key_value_heads") or text["num_attention_heads"])
    d = int(text.get("head_dim") or text["hidden_size"] // text["num_attention_heads"])
    per_layer = {o: {"mu": torch.zeros(kv, d, dtype=torch.float32), "s": None, "hadamard_seed": None,
                     "rotate_v": False} for o in range(len(ids))}
    tdir = a.calib_root / "qtransforms" / a.model_name
    tdir.mkdir(parents=True, exist_ok=True)
    torch.save({"attn_layers": ids, "per_layer": per_layer, "notes": NOTE.format(what="zero key mean")},
               tdir / "mean_sel.pt")
    sdir = a.calib_root / "s3_impl" / "fp8_scales" / "v2"
    sdir.mkdir(parents=True, exist_ok=True)
    one = [1.0] * len(ids)
    (sdir / f"{a.model_name}.json").write_text(json.dumps(
        {"q": one, "k": one, "v": one, "meta": {"note": NOTE.format(what="unit FP8 prefill scales"),
                                               "attn_layers": ids}}, indent=1))
    print(f"{a.model_name}: attention layers {ids} ({len(ids)}), KV heads {kv}, head_dim {d} -> {a.calib_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
