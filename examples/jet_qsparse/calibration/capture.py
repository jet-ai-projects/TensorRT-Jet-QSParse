#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Serve calibration prompts once, eagerly, so that the engine's calibration hooks record what they record.

    JQS_CALIB_DIR=<dir> python3 examples/jet_qsparse/calibration/capture.py --model-dir <HF model dir> \\
        --config <yaml with sparse_attention_config> --prompts <prompts.jsonl> [--max-tokens 1024]

* budget table: ``--config`` = the arm with ``budget_file: budget_uniform.json`` (``budget_uniform.py``) and
  ``decode: sparse`` and ``rho`` unset, ``JQS_CALIB_DIR=<dir>``; then
  ``python3 -m tensorrt_llm._torch.attention.backends.sparse.jqsparse.calibrate --samples-dir <dir> --out budget.json``.
* FP8 prefill scales: ``--config`` with ``prefill: fp8`` and ``prefill_fp8_mode: convert`` (unit scales),
  ``JQS_FP8_AUDIT=1``; the audit lines are printed at exit (``fp8_scales.py`` reads them).

``prompts.jsonl``: one object per line, ``{"messages": [...]}`` (chat-templated; ``"thinking": true`` turns thinking on
for templates that have it) or ``{"prompt": "..."}`` (raw text). Prefill runs in 8,192-token chunks and decode without
CUDA graphs, the geometry of the paper's calibration runs.
"""
import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--prompts", required=True, type=Path)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--max-seq-len", type=int, default=262144)
    a = ap.parse_args()

    import yaml
    from transformers import AutoTokenizer

    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig

    cfg = yaml.safe_load(a.config.read_text()) or {}
    tok = AutoTokenizer.from_pretrained(str(a.model_dir), trust_remote_code=True)
    prompts = []
    for line in a.prompts.read_text().splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        if "messages" in p:
            prompts.append(tok.apply_chat_template(p["messages"], tokenize=True, add_generation_prompt=True,
                                                   enable_thinking=bool(p.get("thinking", False))))
        else:
            prompts.append(tok(p["prompt"], add_special_tokens=False)["input_ids"])
    prompts = [list(x["input_ids"]) if hasattr(x, "keys") else list(x) for x in prompts]
    kv = KvCacheConfig(free_gpu_memory_fraction=0.85, use_kv_cache_manager_v2=True, tokens_per_block=128,
                       enable_block_reuse=False)
    llm = LLM(model=str(a.model_dir), tensor_parallel_size=1, max_seq_len=a.max_seq_len, max_num_tokens=8192,
              max_batch_size=8, trust_remote_code=True, enable_chunked_prefill=True, kv_cache_config=kv,
              cuda_graph_config=None, **cfg)
    for i, ids in enumerate(prompts):  # one request at a time
        out = llm.generate([ids], sampling_params=SamplingParams(max_tokens=a.max_tokens, temperature=0.0))
        print(f"CAPTURE prompt {i}: {len(ids)} tokens -> {len(out[0].outputs[0].token_ids)} new", flush=True)
    llm.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
