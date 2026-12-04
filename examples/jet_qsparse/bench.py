#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Speed / memory benchmark of one arm on one GPU (TP1), fixed-shape cells: the protocol of the paper's speed tables.

    python3 examples/jet_qsparse/bench.py --model-dir <HF model dir> --model-name <key> --arm <arm> --out <json>
        [--cells 4] [--prompt-source text --corpus <gutenberg.json>] [--calib-root <dir>]

Every option also reads an environment variable (an explicit option wins): ``JQS_MODEL_DIR``, ``JQS_MODEL_NAME``,
``JQS_ARM``, ``JQS_OUT``, ``JQS_CELLS``, ``JQS_CALIB_ROOT``, ``JQS_BENCH_PROMPT``, ``JQS_BENCH_CORPUS``; with them set,
``python3 examples/jet_qsparse/bench.py`` runs alone (``README.md``).

``--arm``: ``dense`` (no sparse configuration: the dense bf16 reference) or a fragment ``configs/methods/<arm>.yaml``;
in it ``__CALIB__`` becomes ``--calib-root`` (default ``$JQS_CALIB_ROOT``) and ``__MODEL__`` becomes ``--model-name``
(the calibration files' model key, e.g. ``qwen3.8-27b``).

Every cell submits B requests of ISL-token prompts that generate exactly OSL tokens (``ignore_eos``, greedy) and reads
the executor's per-request timings (``return_perf_metrics``):

* decode cells: ``tpot_ms`` = the LAST-prefilled request's (last - first token) / (OSL - 1). Once it has its first
  token every other request is already decoding, so this is the decode step time at batch B and context ~ISL;
  ``batch_during_tpot`` is the mean number of requests decoding over that window (B when none finishes first).
  ``out_tok_s`` = B x OSL / (max last token - min arrival) includes prefill;
* prefill cells (B = 1): ``ttft_s`` = first token - arrival for one ISL-token prompt in ONE chunk
  (max_num_tokens 262,144);
* capacity cells: more concurrent KV than a bf16 pool holds; the gain shows as ``wall_s`` / ``out_tok_s``.

Every cell also records ``all_osl`` (every request generated OSL tokens) and, in the JSON, ``requests``: each request's
arrival, first- and last-token times (seconds from the cell's first arrival) and token count.

Every arm shares the engine settings (KV manager V2, no block reuse, CUDA graphs with padding to batch 64, KV pool
fraction 0.85 -- ``JQS_BENCH_KV_FRACTION`` overrides it -- max_seq_len 262,144, max_num_tokens 262,144); Jet-QSparse
arms run 128-token pages (its selection block), the others 32-token pages; arms differ only by the method fragment.
``--prompt-source text`` (``JQS_BENCH_PROMPT=text``): real-text prompts, a window of a text corpus (``--corpus``, JSON
``{"text": ...}``; the paper used the RULER haystack's Gutenberg essays) at a distinct offset per request, ending in a
short instruction. The tau-rule arms select differently on random tokens than on text, so read them on text; the
fixed-budget and dense arms do the same work on either.
"""

import argparse
import json
import os
import random
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEXT_QUESTION = "\n\nSummarise the text above in detail, section by section."
CELLS = [  # (kind, ISL, OSL, B)
    ("prefill", 32768, 8, 1),
    ("prefill", 131072, 8, 1),
    ("prefill", 250000, 8, 1),
    ("decode", 32768, 1024, 32),
    ("decode", 131072, 1024, 16),
    ("longgen", 1024, 16384, 64),
    ("decode", 250000, 512, 4),
    ("capacity", 131072, 8192, 48),
    ("capacity", 131072, 8192, 64),
]


def arm_config(arm: str, model_name: str, calib_root: str) -> dict:
    import yaml

    if arm == "dense":
        return {}
    frag = (HERE / "configs" / "methods" / f"{arm}.yaml").read_text()
    if "__CALIB__" in frag and not calib_root:
        raise SystemExit(
            f"arm {arm} reads calibration files: pass --calib-root or set JQS_CALIB_ROOT"
        )
    return (
        yaml.safe_load(frag.replace("__MODEL__", model_name).replace("__CALIB__", calib_root)) or {}
    )


class TextPrompts:
    """ISL-token prompts cut from a text corpus.

    Request ``i`` of a cell of ``batch`` starts at offset ``i * span / batch`` (``span`` = corpus length minus the
    window), so the requests are distinct; the window ends with ``TEXT_QUESTION``.
    """

    def __init__(self, model_dir: Path, corpus: Path):
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        self.corpus = tok(json.loads(corpus.read_text())["text"], add_special_tokens=False)[
            "input_ids"
        ]
        self.question = tok(TEXT_QUESTION, add_special_tokens=False)["input_ids"]
        self.n = len(self.corpus)

    def cell(self, isl: int, batch: int) -> list:
        body = isl - len(self.question)
        span = max(1, self.n - body)
        out = []
        for i in range(batch):
            off = (i * span) // batch
            ids = self.corpus[off : off + body]
            if len(ids) < body:  # the corpus is shorter than the window: wrap around
                ids = (ids + self.corpus * (body // self.n + 1))[:body]
            out.append(ids + self.question)
        assert all(len(x) == isl for x in out)
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    env = os.environ.get
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=env("JQS_MODEL_DIR"),
        help="the Hugging Face model directory (JQS_MODEL_DIR)",
    )
    ap.add_argument(
        "--model-name",
        default=env("JQS_MODEL_NAME"),
        help="the model key of the calibration files, __MODEL__ (JQS_MODEL_NAME)",
    )
    ap.add_argument(
        "--arm",
        default=env("JQS_ARM"),
        help="dense, or a configs/methods/<arm>.yaml stem (JQS_ARM)",
    )
    ap.add_argument("--out", default=env("JQS_OUT"), help="the result JSON (JQS_OUT)")
    ap.add_argument(
        "--cells",
        default=env("JQS_CELLS", ""),
        help="comma-separated cell indices (JQS_CELLS; default: all)",
    )
    ap.add_argument("--calib-root", default=os.environ.get("JQS_CALIB_ROOT", ""))
    ap.add_argument(
        "--prompt-source",
        default=os.environ.get("JQS_BENCH_PROMPT", "random"),
        choices=["random", "text"],
    )
    ap.add_argument(
        "--corpus",
        type=Path,
        default=os.environ.get("JQS_BENCH_CORPUS"),
        help='JSON {"text": ...} for --prompt-source text',
    )
    a = ap.parse_args()
    missing = [
        f"--{k.replace('_', '-')} (JQS_{k.upper()})"
        for k in ("model_dir", "model_name", "arm", "out")
        if not getattr(a, k)
    ]
    if missing:
        ap.error("missing " + ", ".join(missing))

    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

    cfg = arm_config(a.arm, a.model_name, a.calib_root)
    tpb = (
        128 if a.arm.startswith("jqs") else 32
    )  # Jet-QSparse's page is its 128-key selection block
    frac = float(os.environ.get("JQS_BENCH_KV_FRACTION", "0.85"))
    kv = KvCacheConfig(
        free_gpu_memory_fraction=frac,
        use_kv_cache_manager_v2=True,
        tokens_per_block=tpb,
        enable_block_reuse=False,
        avg_seq_len=16384,
    )
    t0 = time.time()
    llm = LLM(
        model=str(a.model_dir),
        tensor_parallel_size=1,
        max_seq_len=262144,
        max_num_tokens=262144,
        max_batch_size=64,
        trust_remote_code=True,
        enable_chunked_prefill=True,
        kv_cache_config=kv,
        cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=64),
        **cfg,
    )
    init_s = time.time() - t0
    vocab = 32000  # random token ids from a range every model's vocabulary covers
    rng = random.Random(0)
    cells = [c for i, c in enumerate(CELLS) if not a.cells or str(i) in a.cells.split(",")]
    results = []
    text = None
    if a.prompt_source == "text":
        if a.corpus is None:
            raise SystemExit("--prompt-source text needs --corpus (or JQS_BENCH_CORPUS)")
        text = TextPrompts(a.model_dir, a.corpus)
        print(f"BENCH_PROMPTS text corpus={a.corpus.name} tokens={text.n}", flush=True)
    # one short warm-up request so the first cell does not pay one-time JIT / allocation costs
    llm.generate(
        [[rng.randrange(1000, vocab - 1000) for _ in range(512)]],
        sampling_params=SamplingParams(max_tokens=16, temperature=0.0, ignore_eos=True),
    )
    for kind, isl, osl, batch in cells:
        if text is not None:
            prompts = text.cell(isl, batch)
        else:
            prompts = [
                [rng.randrange(1000, vocab - 1000) for _ in range(isl)] for _ in range(batch)
            ]
        sp = SamplingParams(
            max_tokens=osl, temperature=0.0, ignore_eos=True, return_perf_metrics=True
        )
        t0 = time.time()
        outs = llm.generate(prompts, sampling_params=sp)
        wall = time.time() - t0
        timing = []
        for o in outs:
            m = o.outputs[0].request_perf_metrics.timing_metrics
            timing.append(
                dict(
                    arrival=m.arrival_time.total_seconds(),
                    first=m.first_token_time.total_seconds(),
                    last=m.last_token_time.total_seconds(),
                    n=len(o.outputs[0].token_ids),
                )
            )
        last_prefilled = max(timing, key=lambda t: t["first"])
        t_start = min(t["arrival"] for t in timing)
        row = dict(
            kind=kind,
            isl=isl,
            osl=osl,
            batch=batch,
            prompt_source=a.prompt_source,
            wall_s=round(wall, 2),
            n_tokens=[t["n"] for t in timing][:4],
            all_osl=all(t["n"] == osl for t in timing),
            ttft_s=round(statistics.median(t["first"] - t["arrival"] for t in timing), 4),
            out_tok_s=round(
                sum(t["n"] for t in timing) / (max(t["last"] for t in timing) - t_start), 1
            ),
        )
        if osl > 1:
            first, last = last_prefilled["first"], last_prefilled["last"]
            row["tpot_ms"] = round(1e3 * (last - first) / max(1, last_prefilled["n"] - 1), 3)
            row["tpot_ms_median_all"] = round(
                statistics.median(
                    1e3 * (t["last"] - t["first"]) / max(1, t["n"] - 1) for t in timing
                ),
                3,
            )
            # the mean number of requests decoding over the window that tpot_ms measures
            row["batch_during_tpot"] = round(
                sum(max(0.0, min(t["last"], last) - max(t["first"], first)) for t in timing)
                / max(last - first, 1e-9),
                2,
            )
        print("BENCH_CELL", json.dumps(row), flush=True)
        row["requests"] = [
            dict(
                arrival_s=round(t["arrival"] - t_start, 4),
                first_s=round(t["first"] - t_start, 4),
                last_s=round(t["last"] - t_start, 4),
                n=t["n"],
            )
            for t in timing
        ]
        results.append(row)
    Path(a.out).write_text(
        json.dumps(
            dict(
                model=a.model_name,
                arm=a.arm,
                config=cfg,
                kv_fraction=frac,
                prompt_source=a.prompt_source,
                init_s=round(init_s, 1),
                cells=results,
            )
        )
    )
    print(f"BENCH_DONE model={a.model_name} arm={a.arm}", flush=True)
    llm.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
