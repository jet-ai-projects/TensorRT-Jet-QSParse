#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
r"""Write the ``trtllm-serve --config`` file of one Jet-QSparse arm of Table 1, or of its dense bf16 reference.

The serving settings of the paper's accuracy runs, plus the arm's method fragment (``configs/methods/<arm>.yaml``)
with its calibration paths filled in.

    python3 examples/jet_qsparse/serve_config.py --arm jqs_f_u64 --model-name qwen3.8-27b \
        --calib-root <dir> --out serve.yaml
    trtllm-serve <HF model dir> --backend pytorch --tp_size 1 --max_seq_len 262144 --max_num_tokens 8192 \
        --max_batch_size 64 --trust_remote_code --config serve.yaml

``--arm dense`` writes the dense bf16 reference (no method block, 32-token pages). Options also read ``JQS_ARM``,
``JQS_MODEL_NAME``, ``JQS_CALIB_ROOT`` and ``JQS_OUT``. Jet-QSparse arms run 128-token pages (its selection block),
the dense reference 32-token pages, as in the paper.
"""

import argparse
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

COMMON = """\
enable_chunked_prefill: true
kv_cache_config:
  free_gpu_memory_fraction: 0.85
  enable_block_reuse: false
  avg_seq_len: 16384
{method_kv}scheduler_config:
  capacity_scheduler_policy: MAX_UTILIZATION
enable_iter_perf_stats: true
cuda_graph_config:
  enable_padding: true
  max_batch_size: 64
"""


def main() -> int:
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--arm", default=env("JQS_ARM"), help="dense, or a configs/methods/<arm>.yaml stem"
    )
    ap.add_argument(
        "--model-name", default=env("JQS_MODEL_NAME"), help="the calibration files' model key"
    )
    ap.add_argument("--calib-root", default=env("JQS_CALIB_ROOT", ""))
    ap.add_argument("--out", default=env("JQS_OUT"))
    a = ap.parse_args()
    if not (a.arm and a.out):
        ap.error("needs --arm and --out (or JQS_ARM, JQS_OUT)")
    if a.arm == "dense":
        text = COMMON.format(method_kv="")
    else:
        frag = "".join(
            line
            for line in (HERE / "configs" / "methods" / f"{a.arm}.yaml")
            .read_text()
            .splitlines(True)
            if not line.startswith("# SPDX-")
        )
        if ("__CALIB__" in frag and not a.calib_root) or ("__MODEL__" in frag and not a.model_name):
            ap.error(f"arm {a.arm} reads calibration files: needs --calib-root and --model-name")
        tpb = 128 if a.arm.startswith("jqs") else 32
        text = COMMON.format(
            method_kv=f"  use_kv_cache_manager_v2: true\n  tokens_per_block: {tpb}\n"
        )
        text += f"# ---- method {a.arm}\n" + frag.replace("__MODEL__", a.model_name or "").replace(
            "__CALIB__", a.calib_root
        )
    Path(a.out).write_text(text)
    print(f"wrote {a.out} ({a.arm})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
