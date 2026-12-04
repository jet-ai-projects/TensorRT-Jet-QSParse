<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Jet-QSparse: benchmark and serving kit

This directory measures, on this tree, the decode speed and KV-pool size of the Jet-QSparse configurations of
*Jet-QSparse: Accelerating Agentic LLM Inference with 4-Bit Sparse Attention*
([arXiv:2611.01022](https://arxiv.org/abs/2611.01022)), and writes their `trtllm-serve` configuration. Everything is
driven by environment variables; nothing here assumes a scheduler or a particular file system.

| file | what it does |
|---|---|
| `bench.py` | one arm on one GPU, the fixed-shape cells of the paper's speed tables |
| `report.py` | the decode TPOT of each arm against the same run's dense bf16 arm, and the KV pools |
| `serve_config.py` | the `trtllm-serve` configuration of one arm |
| `configs/methods/<arm>.yaml` | the `sparse_attention_config` of each arm (`__CALIB__` / `__MODEL__` are filled in by the scripts) |
| `configs/calib_artifacts.md5` | md5 of the calibration files the paper's results were served with |
| `calibration/standin.py` | stand-in calibration files for speed runs |

The method and its options: [Sparse Attention](../../docs/source/features/sparse-attention.md#jet-qsparse) and the
backend's [implementation guide](../../tensorrt_llm/_torch/attention/backends/sparse/jqsparse/README.md).

The paper's numbers were measured with the engine frozen for Table 1. Its public copy is commit `3113ea4772`, the
pinned snapshot on the `main` branch of
[jet-ai-projects/TensorRT-Jet-QSParse](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse): `tensorrt_llm/` there
equals the frozen engine except for edits to comments, docstrings and one option description and a rewrite of the
E2M1 -> f16 conversion that emits the same PTX. That branch also carries the baselines of Table 1 (Quest, SparQ, Loki,
TriAttention), the tools that regenerate the budget table and the FP8 scales, the key-mean recipe, the full results
([`doc/JetQSparse_results.md`](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse/blob/81a4035ea6b23622b73cbc45271c7aa524c7c9ef/doc/JetQSparse_results.md))
and the design notes ([`doc/JetQSparse.md`](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse/blob/81a4035ea6b23622b73cbc45271c7aa524c7c9ef/doc/JetQSparse.md)).
This kit is the Jet-QSparse part of that branch's kit, written in this tree's configuration syntax.

## 1. Hardware and build

- **GPU.** An SM100-family GPU (the paper used GB300, SM103). Every Jet-QSparse kernel needs a Blackwell GPU (the
  E2M1 conversion uses `cvt.rn.f16x2.e2m1x2`); the CuTe DSL decode kernels and the FP8 prefill (FlashInfer
  trtllm-gen) need SM100.
- **Build.** Build this checkout from source
  ([Building from source](../../docs/source/installation/build-from-source.md)), for example inside the TensorRT-LLM
  container of the same revision (arm64 for GB300), for the architectures of the GPUs in use (`100`: B200 / GB200,
  `103`: B300 / GB300). Every command below runs inside that container, from the root of this checkout:

  ```bash
  python3 scripts/build_wheel.py --cuda_architectures "100;103" --use_ccache --skip-stubs --no-venv \
      --nvrtc_dynamic_linking --skip_building_wheel
  export PYTHONPATH=$PWD        # the engine of this checkout, with its native build
  ```

  In a TensorRT-LLM release container the entry points (`trtllm-serve`, `trtllm-llmapi-launch`) come with the
  installed package, and `PYTHONPATH=$PWD` selects this checkout; in a devel container, `pip install -e .` after the
  build installs them. Jet-QSparse itself is Python (Triton and CuTe DSL kernels, compiled at first use); it changes
  no C++ file.
- **Offline GPU nodes.** FlashInfer downloads its kernel binaries at first use. On a node without network access, set
  `FLASHINFER_WORKSPACE_BASE` to a directory that a run with network access has already populated.

## 2. Environment variables

| variable | read by | meaning |
|---|---|---|
| `JQS_MODEL_DIR` | `bench.py`, `calibration/standin.py` | the Hugging Face model directory |
| `JQS_MODEL_NAME` | `bench.py`, `serve_config.py`, `calibration/standin.py` | the model key of the calibration files (`qwen3.8-27b`, `qwen3.6-35b-a3b`, `nemotron3-nano`, `nemotron3.5-lightning`) |
| `JQS_ARM` | `bench.py`, `serve_config.py` | `dense`, or a `configs/methods/<arm>.yaml` stem |
| `JQS_OUT` | `bench.py`, `serve_config.py` | the output file |
| `JQS_CELLS` | `bench.py` | comma-separated cell indices (default: all; `4` = decode 128K x 16) |
| `JQS_CALIB_ROOT` | `bench.py`, `serve_config.py`, `calibration/standin.py` | the root of the calibration files (section 4) |
| `JQS_BENCH_PROMPT` | `bench.py` | `random` (default) or `text` |
| `JQS_BENCH_CORPUS` | `bench.py` | JSON `{"text": ...}`, the corpus of `JQS_BENCH_PROMPT=text` |
| `JQS_BENCH_KV_FRACTION` | `bench.py` | KV pool fraction of the free GPU memory (default 0.85) |

Each script option overrides its variable.

## 3. Speed and memory

`bench.py` serves one arm with the engine settings every arm shares (KV cache manager V2, no block reuse, CUDA graphs
captured up to batch 64 with padding to the next captured size, KV pool fraction 0.85, `max_seq_len` 262,144,
`max_num_tokens` 262,144); Jet-QSparse arms use 128-token pages (its selection block), the dense bf16 reference
32-token pages. The serving configuration of section 5 uses `max_num_tokens` 8,192, which changes the FP8 arena and the
pools. A decode cell submits B requests of an ISL-token prompt that generate exactly OSL tokens and reports the decode
step time (TPOT) of the last request to start decoding.

The calibration files of the paper's Table 1 are not published: without them, a speed run first writes stand-ins
with `calibration/standin.py` (section 4), once per model and calibration root. It refuses to overwrite existing files
(`--force` overwrites them).

```bash
export JQS_MODEL_DIR=<HF model dir> JQS_MODEL_NAME=qwen3.8-27b JQS_CALIB_ROOT=<calibration root> JQS_CELLS=4
python3 examples/jet_qsparse/calibration/standin.py     # once per model and root, without the real files (section 4)
mkdir -p run
JQS_ARM=dense     JQS_OUT=run/dense.json     python3 examples/jet_qsparse/bench.py > run/dense.log 2>&1
JQS_ARM=jqs_f_u64 JQS_OUT=run/jqs_f_u64.json python3 examples/jet_qsparse/bench.py > run/jqs_f_u64.log 2>&1
python3 examples/jet_qsparse/report.py run      # TPOT ratio vs dense, KV bytes per token, pool tokens
```

Keep each arm's log next to its JSON: `report.py` reads the pool sizes from it. Run each arm on its own GPU (for
example `CUDA_VISIBLE_DEVICES`); inside a TensorRT-LLM container launched by a scheduler, start the script through
`trtllm-llmapi-launch`. In the paper (GB300, real-text prompts), the 128K x 16 cell gives, for N = 64 against dense
bf16, 1.94x on Qwen3.8-27B, 1.57x on Qwen3.6-35B-A3B, 1.11x on Nemotron 3 Nano and 1.13x on Nemotron 3.5 Lightning. In
this bench configuration the pinned snapshot's estimated NVFP4 pool (`report.py`) holds 3.00x (Qwen3.8-27B), 3.37x
(Qwen3.6-35B-A3B) and 3.35x (Nemotron 3 Nano) the tokens of the bf16 pool; the paper's measured pools hold 2.58x and
2.76x on the two Qwen models. The tau / cap arms (`jqs_f_r40`, `jqs_f_r60`) select differently on random tokens than on
text: read them with `JQS_BENCH_PROMPT=text`.

## 4. Calibration files

Three files per model serve the Jet-QSparse arms. Under `JQS_CALIB_ROOT`:

| file | read by | option |
|---|---|---|
| `jqs_calib/<model>/budget.json` | `jqs_f_r40`, `jqs_f_r60` | `budget_file` |
| `qtransforms/<model>/mean_sel.pt` | every `jqs_f_*` arm | `key_mean_file` |
| `s3_impl/fp8_scales/v2/<model>.json` | every `jqs_f_*` arm | `prefill_fp8_scales` |

Their formats are in the backend's implementation guide (section 5). The paper's results were served with the files
whose md5 is in `configs/calib_artifacts.md5`
(`(cd "$JQS_CALIB_ROOT" && md5sum -c <checkout>/examples/jet_qsparse/configs/calib_artifacts.md5)`); these files are
not published. A regenerated file follows the same rules but not the same bytes.

**Stand-ins for speed runs.** Without the files, `calibration/standin.py` writes a zero key mean and unit FP8 scales
for one model, under the calibrated files' names (it keeps existing files unless given `--force`). The fixed-budget
arms (`jqs_f_u32/u64/u128`) and the dense NVFP4 arm select the same number of blocks and run the same kernels whatever
these values are, so stand-ins serve their speed runs; never use stand-ins for accuracy, and the tau / cap arms need a
real budget table.

```bash
python3 examples/jet_qsparse/calibration/standin.py     # JQS_MODEL_DIR, JQS_MODEL_NAME, JQS_CALIB_ROOT
```

**Regenerating the files.** The pinned snapshot can regenerate two of the three files: the budget table, fitted from
the per-head token demand that the sparse decode records during a calibration run, and the FP8 scales, from the
per-layer amax that the FP8 prefill records. Both recording hooks and the scripts that drive them are part of the
snapshot, not of this tree; for the key mean the snapshot has a documented recipe only (its tools are not published).
See section 4 of its kit, [`examples/jet_qsparse/README.md`](https://github.com/jet-ai-projects/TensorRT-Jet-QSParse/blob/81a4035ea6b23622b73cbc45271c7aa524c7c9ef/examples/jet_qsparse/README.md).
The fit itself is in this tree:
`python -m tensorrt_llm._torch.attention.backends.sparse.jqsparse.calibrate --samples-dir <samples> --out budget.json`.

## 5. Serving the arms

```bash
python3 examples/jet_qsparse/serve_config.py --arm jqs_f_u64 --model-name qwen3.8-27b --out serve.yaml
trtllm-serve $JQS_MODEL_DIR --backend pytorch --tp_size 1 --max_seq_len 262144 --max_num_tokens 8192 \
    --max_batch_size 64 --trust_remote_code --config serve.yaml
```

The arms: `dense` (bf16 reference), `jqs_f_dense` (dense NVFP4 decode), `jqs_f_u32` / `jqs_f_u64` / `jqs_f_u128`
(fixed budgets of N blocks) and `jqs_f_r40` / `jqs_f_r60` (the tau / cap rule at rho = 0.40 / 0.60). The final method
(`jqs_f_u64`): NVFP4 KV cache, dense NVFP4 QK over every key and sparse PV over N = 64 blocks, the key mean, block 0 and
the current block kept in bf16, FP8 prefill, CuTe decode kernels. Every accuracy row of Table 1 was served by one TP1
replica per GPU with these settings and sampled with each model's recommended parameters.

The snapshot's configuration syntax differs in two options: its `transform_file` is `key_mean_file` here, and its
`prefill: fp8` with `prefill_fp8_mode: dual` (the FP8 copy of the prefilling requests next to the NVFP4 cache) is what
`prefill: fp8` runs here.
