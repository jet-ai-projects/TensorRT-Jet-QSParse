# Jet-QSparse: reproduction kit

This directory reproduces the measurements of *Jet-QSparse: Accelerating Agentic LLM Inference with 4-Bit Sparse
Attention* (arXiv:2611.01022) on this snapshot of TensorRT-LLM: the decode speed and KV-pool size of every Table 1 arm
and the serving configuration of the accuracy rows. The calibration files Table 1 was served with are not published
yet. Section 4 has stand-ins for the speed runs, the tools that regenerate the budget tables, the FP8 prefill scales
and the TriAttention calibration, and the recipe of the key mean; the key-mean tools and Loki's calibration driver are
not part of this snapshot. Everything is driven by environment variables; nothing here assumes a scheduler or a
particular file system.

| file | what it does |
|---|---|
| `bench.py` | one arm on one GPU, the fixed-shape cells of the paper's speed tables |
| `report.py` | the decode TPOT of each arm against the same wave's dense bf16 arm, and the KV pools |
| `serve_config.py` | the `trtllm-serve` configuration of one Table 1 arm |
| `configs/methods/<arm>.yaml` | the method block of each arm (`__CALIB__` / `__MODEL__` are filled in by the scripts) |
| `configs/calib_artifacts.md5` | md5 of the calibration files Table 1 was served with |
| `calibration/` | stand-ins for speed runs, and the tools that regenerate the budget table and the FP8 prefill scales |

The design of the method and its options: `doc/JetQSparse.md`. The results: `doc/JetQSparse_results.md`.

## 1. Hardware, container, build

- **GPU.** An SM100-family GPU (the paper used GB300, SM103). Every Jet-QSparse kernel needs a Blackwell GPU (the
  E2M1 conversion uses `cvt.rn.f16x2.e2m1x2`); the CuTe DSL decode kernels and the FP8 prefill (FlashInfer
  trtllm-gen) need SM100.
- **Container.** The TensorRT-LLM release container `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc27` (arm64 for GB300).
  Every command below runs inside it, from the root of this checkout.
- **Build.** The C++ / CUDA extensions are built into the checkout once (about 25 minutes on 96 cores for `103-real`
  alone; no GPU needed). The command below builds for SM100 and SM103; `--cuda_architectures` may instead name only
  the GPU in use:

  ```bash
  python3 scripts/build_wheel.py --cuda_architectures "100-real;103-real" --use_ccache --skip-stubs --no-venv \
      --nvrtc_dynamic_linking --skip_building_wheel
  export PYTHONPATH=$PWD        # the engine of this checkout, with its native build
  ```

  Jet-QSparse itself is Python (Triton and CuTe DSL kernels, compiled at first use); it changes no C++ file.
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
| `JQS_CALIB_DIR` | the engine | budget calibration: where the decode records each head's token demand |
| `JQS_FP8_AUDIT` | the engine | `1`: print the per-layer Q / K / V amax of the FP8 prefill at exit |

Each script option overrides its variable.

## 3. Speed and memory

`bench.py` serves one arm with the engine settings every arm shares (KV cache manager V2, no block reuse, CUDA graphs
padded to batch 64, KV pool fraction 0.85, `max_seq_len` 262,144); Jet-QSparse arms use 128-token pages (its
selection block), the baselines 32-token pages. A decode cell submits B requests of an ISL-token prompt that generate
exactly OSL tokens and reports the decode step time (TPOT) of the last request to start decoding. The calibration
files Table 1 was served with are not published yet, so a speed run first writes stand-ins (`calibration/standin.py`,
section 4):

```bash
export JQS_MODEL_DIR=<HF model dir> JQS_MODEL_NAME=qwen3.8-27b JQS_CALIB_ROOT=<calibration root> JQS_CELLS=4
export TLLM_LOG_LEVEL=INFO      # the engine's INFO lines carry the pool sizes that report.py reads
python3 examples/jet_qsparse/calibration/standin.py     # skip it if JQS_CALIB_ROOT holds the real files: it overwrites them
mkdir -p run
JQS_ARM=dense     JQS_OUT=run/dense.json     python3 examples/jet_qsparse/bench.py > run/dense.log 2>&1
JQS_ARM=jqs_f_u64 JQS_OUT=run/jqs_f_u64.json python3 examples/jet_qsparse/bench.py > run/jqs_f_u64.log 2>&1
python3 examples/jet_qsparse/report.py run      # TPOT ratio vs dense, KV bytes per token, pool tokens
```

Keep each arm's log next to its JSON: `report.py` reads the pool sizes from two INFO lines of the engine in it
(without `TLLM_LOG_LEVEL=INFO` its pool columns print `-`). Run each arm on its own GPU (for example
`CUDA_VISIBLE_DEVICES`); inside a TensorRT-LLM container launched by a scheduler, start the script through
`trtllm-llmapi-launch`. On GB300 the 128K x 16 cell gives, for N = 64 against dense bf16, 1.94x on Qwen3.8-27B,
1.57x on Qwen3.6-35B-A3B, 1.11x on Nemotron 3 Nano and 1.13x on Nemotron 3.5 Lightning; the NVFP4 pool holds 3.00x
(Qwen3.8-27B) and 3.35x (Nemotron 3 Nano) the tokens of the bf16 pool, the bench configuration's estimate (the
paper's measured Qwen pools are lower: `doc/JetQSparse.md` 3.3). The tau / cap arms (`jqs_f_r40`, `jqs_f_r60`)
select differently on random tokens than on text: read them with `JQS_BENCH_PROMPT=text`.

## 4. Calibration files

Three files per model serve the Jet-QSparse arms, two more the Loki and TriAttention baselines. Under
`JQS_CALIB_ROOT`:

| file | read by | option |
|---|---|---|
| `jqs_calib/<model>/budget.json` | `jqs_f_r40`, `jqs_f_r60` | `budget_file` |
| `qtransforms/<model>/mean_sel.pt` | every `jqs_f_*` arm | `transform_file` (the key mean) |
| `s3_impl/fp8_scales/v2/<model>.json` | every `jqs_f_*` arm | `prefill_fp8_scales` |
| `loki_calib/<model>/loki_pca_selected.pt` | `loki_k25_d25` | `calibration_file` |
| `calib/<model>.pt` | `tri_b4096` | `calibration_path` |

Table 1 was served with the files whose md5 is in `configs/calib_artifacts.md5`
(`(cd "$JQS_CALIB_ROOT" && md5sum -c <checkout>/examples/jet_qsparse/configs/calib_artifacts.md5)`); they are not
published yet. A regenerated file follows the same rule but not the same bytes.

**Stand-ins for speed runs.** Without the files, `calibration/standin.py` writes a zero key mean and unit FP8 scales
for one model. The fixed-budget arms (`jqs_f_u32/u64/u128`) and the dense NVFP4 arm do the same work whatever these
values are, so their speed is unaffected; never use stand-ins for accuracy, and the tau / cap arms need a real budget
table.

```bash
python3 examples/jet_qsparse/calibration/standin.py     # JQS_MODEL_DIR, JQS_MODEL_NAME, JQS_CALIB_ROOT
```

**Budget table** (`budget.json`). Serve calibration prompts (the paper used RULER at a held-out seed, five tasks at
32K and 128K, and eight LiveCodeBench problems dated before the evaluation window, up to 16,384 new tokens) with the
sparse decode at a uniform table (`tau` = 0.125, count cap lifted); the decode records each head's token demand;
`cap_tok` is the per-head p99:

```bash
python3 examples/jet_qsparse/calibration/budget_uniform.py --model-dir $JQS_MODEL_DIR --out uniform.json
# calib.yaml: sparse_attention_config {algorithm: jqsparse, decode: sparse, budget_file: uniform.json}
JQS_CALIB_DIR=samples python3 examples/jet_qsparse/calibration/capture.py --model-dir $JQS_MODEL_DIR \
    --config calib.yaml --prompts prompts.jsonl --max-tokens 16384    # shorter answers stop at EOS
mkdir -p $JQS_CALIB_ROOT/jqs_calib/$JQS_MODEL_NAME
python3 -m tensorrt_llm._torch.attention.backends.sparse.jqsparse.calibrate --samples-dir samples \
    --out $JQS_CALIB_ROOT/jqs_calib/$JQS_MODEL_NAME/budget.json
```

**FP8 prefill scales.** Serve audit prompts (the paper used six RULER 32K, two RULER 128K, two GPQA and one AIME25
prompt) with `prefill: fp8`, `prefill_fp8_mode: convert`, unit scales and `JQS_FP8_AUDIT=1`, at 8K chunks; the
audit lines are printed at exit. `calibration/fp8_scales.py` turns them into the served (v2) file: per layer the
power of two that puts amax / s in (112, 224] (v1), then K at unit scale and Q / V at twice the v1 scale:

```bash
JQS_FP8_AUDIT=1 python3 examples/jet_qsparse/calibration/capture.py --model-dir $JQS_MODEL_DIR \
    --config audit.yaml --prompts audit.jsonl > audit.log 2>&1
python3 examples/jet_qsparse/calibration/fp8_scales.py --out $JQS_CALIB_ROOT/s3_impl/fp8_scales/v2/$JQS_MODEL_NAME.json audit.log
```

**Key mean** (`mean_sel.pt`; documented, the tools are not part of this snapshot). Per attention layer and KV head,
the equal-weight mean of the post-RoPE keys of a few long requests (two AIME25 problems and a 128K Gutenberg window,
prefilled at 8K chunks; a 32K window was dumped too but dropped as a prefix copy of the 128K one), stored in the
transform-file format (`{"attn_layers": [...], "per_layer": {ordinal:
{"mu": [KV, D], "s": None, "hadamard_seed": None, "rotate_v": False}}}`); then a screen on dumped Q / K / V zeroes the
mean on the KV heads where subtracting it raised the NVFP4 attention error (`doc/JetQSparse.md`).

**Loki and TriAttention.** `doc/Loki.md` and `doc/TriAttention.md` describe their calibration; TriAttention's script
is `examples/kv_cache_compression/calibrate_triattention.py`.

## 5. Serving the Table 1 arms

```bash
python3 examples/jet_qsparse/serve_config.py --arm jqs_f_u64 --model-name qwen3.8-27b --out serve.yaml
trtllm-serve $JQS_MODEL_DIR --backend pytorch --tp_size 1 --max_seq_len 262144 --max_num_tokens 8192 \
    --max_batch_size 64 --trust_remote_code --config serve.yaml
```

The arms: `dense` (bf16 reference), `jqs_f_dense` (dense NVFP4 decode), `jqs_f_u32` / `jqs_f_u64` / `jqs_f_u128` (fixed
budgets of N blocks), `jqs_f_r40` / `jqs_f_r60` (the tau / cap rule at rho = 0.40 / 0.60), and the baselines
`quest_b2048`, `sparq_c8`, `loki_k25_d25`, `tri_b4096`. The final method (`jqs_f_u64`): NVFP4 KV cache, dense NVFP4 QK
over every key and sparse PV over N = 64 blocks, the key mean, block 0 and the current block kept in bf16, FP8 prefill
in dual mode, CuTe decode kernels. Every accuracy row of Table 1 except those of Qwen3.8-2.4T-A95B (served on 8-node
attention-DP copies, `doc/JetQSparse.md` 2.1) was served by one TP1 replica per GPU with these
settings and sampled with each model's recommended parameters, except that the RULER rows were served with
`avg_seq_len: 81920` instead of 16,384: for them, edit that line of `kv_cache_config` in the generated YAML.
