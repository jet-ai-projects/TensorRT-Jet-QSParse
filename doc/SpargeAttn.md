# SpargeAttn — training-free block-sparse prefill attention

Status (2026-09-23): integrated in the development repository (not published) next to Quest and TriAttention from a
separate development branch (one commit on the same base as the other two), with two
manager fixes found during integration (section 4), unit-tested and smoke-tested on GB200 (sm_100) with
Qwen3-1.7B, Qwen3.6-35B-A3B, NVIDIA-Nemotron-3-Nano-30B-A3B and NVIDIA-Nemotron-3.5-Lightning-30B-A3B.
Sections: (1) the method, (2) how to use it and what it measures, (3) how it is implemented, what to watch out
for, and what is left to do, (4) the integration and how it was verified.

Status (2026-09-24): SpargeAttn is no longer developed or evaluated in this study. The integration stays as
committed then (an internal commit, not published; its code is the `sparge/` package of this tree) with two notes from the 2026-09-23 test campaign (3.3, items 5 and
6b). A faithful INT8 (SageAttention-1) path with the paper's calibration was built on 2026-09-24 and then reverted;
section 5 keeps its findings.

SpargeAttn is not among the methods of Table 1 (`doc/JetQSparse_results.md`).

---

## 1. The method

SpargeAttn (Zhang et al., *SpargeAttention: Accurate and Training-free Sparse Attention Accelerating Any
Model Inference*, ICML 2025, arXiv 2502.18137) makes prefill attention block-sparse with a two-stage online
filter on top of FlashAttention tiling. It predicts, per input and per head, which `(query block, key block)`
tiles to compute; it neither trains nor assumes a pattern.

**Stage 1 — block-mask prediction (`M_g`).** Q and K are tiled into 128-query and 64-key blocks. Each block is
summarised by its mean token and a self-similarity score (the mean pairwise cosine similarity of its tokens).
A compressed attention map `softmax(q̄ k̄ᵀ / √d)` over block means is thresholded per row with `TopCdf(τ)`
(keep the largest entries until their cumulative probability reaches τ) or a fixed top-k fraction of key
blocks. Blocks whose self-similarity is not above θ have no good representative token and are always computed
("fix blocks"): their rows / columns of `M_g` are forced to 1. Tiles with `M_g = 0` skip both `Q_i K_jᵀ` and
`P̃_ij V_j`.

**Stage 2 — sparse online softmax (`M_pv`).** Inside the FlashAttention loop a selected tile's `P̃_ij V_j`
product is skipped when every row's block maximum is more than λ (log2 units) below its running maximum,
because `exp(S_ij − m_ij) ≈ 0` for the whole tile.

**Hyper-parameters.** θ (self-similarity gate), τ or top-k (stage 1), λ (stage 2), per layer and per head,
found by a grid / binary search on a few calibration inputs under a relative-L1 error budget against dense
attention (paper Sec. 3.6). Decode is untouched; the KV cache is written in full, so there is no memory
saving — the gain is prefill attention FLOPs on long prompts.

**What this integration adds beyond the published implementation** (documented deviations, all in the
module docstrings):
- exact causal masking inside diagonal tiles (the release's SageAttention-2 wrappers mask only at block
  granularity and leak future tokens);
- GQA: per-KV-head key statistics are broadcast to their query heads (the release needs `Hq == Hkv`);
- stage-2 decisions taken by valid rows only (the release lets stale rows of a partial trailing tile vote);
- packed variable-length batches, a Triton kernel with TMA loads on sm90+, a FlashAttention-4 path on
  SM100, a `selection` switch between the release's bf16 TopCdf numerics and an fp32-accumulated cumulative
  sum (the release's bf16 prefix sum stalls near τ ≈ 1 on long prompts), and hybrid Mamba/GDN models.

---

## 2. How to use it

### 2.1 Configuration

SpargeAttn is a `sparse_attention_config` of the PyTorch backend and applies to the **context phase only**:
a context request runs SpargeAttn when it attends only to its own new tokens (no reused or chunked prefix in
the KV cache) and the batch's longest prompt reaches `min_seq_len`; generation, later chunks of chunked
prefill, block-reuse hits and short batches stay on the dense kernels. It needs the TRTLLM attention backend,
bf16/fp16 Q/K/V and a bf16/fp16 KV cache, head_dim in {64, 128, 256}, no MLA, no attention sinks, no custom
masks.

YAML (`--extra_llm_api_options` for `trtllm-serve` / `trtllm-bench`):
```yaml
sparse_attention_config:
  algorithm: sparge
  topk: 0.5                 # fraction of key blocks kept per query block (release's plug-and-play default)
  # cdfthreshd: 0.9         # TopCdf tau instead of topk (takes precedence when set)
  simthreshd1: -0.1         # theta: blocks with mean cosine similarity <= theta are always computed
  pvthreshd: null           # |lambda| in log2 units for stage 2; null disables stage 2
  attention_sink: false     # always keep key block 0
  smooth_k: true            # subtract the sequence mean of K before pooling (SageAttention smoothing)
  min_seq_len: 0            # batches whose longest prompt is shorter run dense
  implementation: triton    # or fa4 (FlashAttention-4 block-sparse on SM100, head_dim <= 128, stage 1 only)
  selection: release        # TopCdf numerics: release (bit-exact) or fp32 (no stall on long prompts)
  # calibration_file: calib.json   # per-layer, per-head overrides written by calibrate.py
  collect_stats: false      # per-layer block sparsity dumped as JSON at exit ($TRTLLM_SPARGE_STATS_DIR)
```

Python:
```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig
llm = LLM(model=..., tensor_parallel_size=1,
          kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.8, use_kv_cache_manager_v2=True,
                                        tokens_per_block=32, enable_block_reuse=False),
          sparse_attention_config={"algorithm": "sparge", "cdfthreshd": 0.9, "simthreshd1": 0.6,
                                   "pvthreshd": 20.0, "selection": "fp32", "collect_stats": True},
          max_num_tokens=32768, cuda_graph_config=CudaGraphConfig(enable_padding=True))
```

Values may be per query head (`[h0, h1, ...]`); `calibration_file` holds per-layer overrides
(`{"layers": {"<idx>": {"simthreshd1": [...], "cdfthreshd": [...], "pvthreshd": [...]}}}`) produced by
```bash
TRTLLM_SPARGE_DUMP_MAX=8 TRTLLM_SPARGE_DUMP_DIR=dump python run_prompts.py          # saves post-RoPE Q/K/V
python -m tensorrt_llm._torch.attention.backends.sparse.sparge.calibrate --dump-dir dump --out calib.json \
       --l1 0.08 --pv-l1 0.09 [--selection fp32] [--block-q 256 --block-k 128]   # the release's search, per head
```
Calibrate with the `selection` (and, for fa4, the block geometry) that is deployed. When a scheduler launches the
process, the LLM API runs through `trtllm-llmapi-launch`; several engines in one launch step without MPI run as MPI
singletons.

**Choosing hyper-parameters.** The knobs interact, and this haystack smoke (Qwen3-1.7B, a 13.5K-token log of
random records with one needle, greedy) shows the shape of the trade-off; a real workload needs the
calibration above:

| setting | needle | measured block sparsity |
|---|---|---|
| `topk 0.5, θ −0.1` (release plug-and-play default) | found | 24.7% |
| `τ 0.98, θ 0.6, λ 50` (release calibrated-API defaults; `selection` release / fp32) | found | 6.2% / 6.3% |
| `τ 0.9, θ 0.6, λ 20, fp32` | found | 49.6% (46% stage 1 + 7pt stage 2) |
| `τ 0.95, θ −0.1, λ 20, fp32` | found | 65.7% |
| `τ 0.9, θ −0.1, λ 20, fp32` (13.5K and 30K prompts) | **lost** | 88-89% |

θ is the safety net: at θ = 0.6 most blocks of this random filler are "fix" blocks (low sparsity, correct); at
θ = −0.1 every block is treated as compressible and τ alone decides, which at 0.9 drops the needle. Text with
real locality (documents, code) has more self-similar blocks and therefore more usable sparsity at the same
error.

### 2.2 Supported models and configurations

| model | attention layers (KV) | per-layer shape (TP1) | SpargeAttn path | status |
|---|---|---|---|---|
| Qwen3-1.7B (dense) | 28, 8 KV heads × D128 | 16 q / 8 kv / D128 | Triton (128×64, stages 1+2) or FA4 (256×128, stage 1) | smoked: dense/full/topk/cdf/fa4/chunked, batches, 30K prompts |
| Qwen3.6-35B-A3B (Qwen3-Next hybrid GDN + attention) | 10 of 40 (3, 7, …, 39), 2 KV × D256 | 16 q / 2 kv / D256 | Triton (head_dim 256: no FA4) | smoked: dense vs topk |
| NVIDIA-Nemotron-3-Nano-30B-A3B (Nemotron-H hybrid, NoPE) | 6 of 52 (5, 12, 19, 26, 33, 42), 2 KV × D128 | 32 q / 2 kv / D128 | Triton (FA4 possible at D128, not smoked) | smoked: dense vs topk |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B (same geometry) | 6 of 52 | 32 q / 2 kv / D128 | Triton (FA4 possible at D128, not smoked) | smoked: batch of 2, dense vs topk |

Hybrid models route through the plain V2 KV-cache manager (`_util.py` allowlist, like `skip_softmax` and
`quest`); only the attention layers carry a `SpargeFmha`. Refused or dense at setup / per batch, with the
reason in the log: MLA, head_dim outside {64, 128, 256}, FP8/NVFP4 KV cache, attention sinks, custom masks,
non-fused QKV, cross attention, `implementation: fa4` on head_dim > 128 or off SM100 (falls back to Triton
with a warning).

### 2.3 What was measured

**Unit tests** (`tests/unittest/_torch/attention/sparse/test_sparge.py`, 12 cases, GPU): stage-1 prediction
vs the PyTorch reference of the release on two geometries (> 99% block agreement), `selection='fp32'` vs the
reference's fp32 numerics (> 99.9%), attention vs the reference with and without stage 2 (relative L1 < 5e-3
and identical PV skip counts), full LUT == dense causal SDPA, config lowering with a calibration file.

**Engine smokes** (greedy, `max_num_tokens 32768`, no block reuse): a
needle-in-a-haystack prompt must be answered, `collect_stats` proves which prefills ran through SpargeAttn.
Results on the integrated tree:

| smoke | result |
|---|---|
| Qwen3-1.7B 13.5K prompt, `full` (topk 1.0, θ −1: every block) | SpargeAttn served the prefill (its counters ran, sparsity 0 by construction), output **token-identical to dense** over 48 tokens |
| Qwen3-1.7B `topk 0.5` | needle found, 24.7% block sparsity |
| Qwen3-1.7B `implementation: fa4` | needle found through FlashAttention-4 (no fallback) |
| Qwen3-1.7B with chunked prefill (2048-token chunks) | needle found, text == dense (later chunks dense by design) |
| Qwen3-1.7B 30K prompt, `topk 0.5` | needle found |
| Nemotron-3-Nano 13.9K, `topk 0.5` | needle found, text == dense, exactly the 6 attention layers counted |
| Qwen3.6-35B-A3B 13.9K, `topk 0.5` (head_dim 256) | needle found, text == dense, exactly the 10 attention layers counted |
| Nemotron-3.5-Lightning batch of 2, `topk 0.5` | both needles found |
| Qwen3-1.7B batch of 3 (13.5K / 10.4K / 7.4K), dense vs `full` | all needles; all three prefills through SpargeAttn after the manager fix (per-layer tokens 242,843 → 260,632 = the three prompts); `full` text identical to dense on two prompts, the third diverges after 148 of 174 characters (kernel numerics, answer identical) |
| Qwen3-1.7B batch of 3, `topk 0.5` (short and 160-token generations) | all needles found, every prompt counted |

The original SpargeAttn commit reports, on GB200 with the three 30B-class models: RULER 32K and 128K within 0.3
points of dense, SWE-bench Verified 71.4% vs 69.8% dense, KV-cache and activation memory unchanged, and
attention 1.8-2.6x faster than the dense kernels at 128K. Those runs predate the mixed-batch fix of section
4 and no tooling for them was found; they are not reproduced here.

### 2.4 Reproducing

The smoke tooling (single prompts with the arms dense / full / topk / cdf / fa4, chunked prefill and stats
directories; batches of prompts of different lengths with any config) and the test steps of section 4 lived
outside this repository and are not released; they ran against an overlay environment that mirrors this tree's
Quest, TriAttention and SpargeAttn files over the installed package. Unit tests:
`cd tests/unittest && python -m pytest _torch/attention/sparse/test_sparge.py _torch/attention/test_fmha_manager.py -q`
(run from `tests/unittest`, not the repository root, so the installed package with the compiled bindings is
the one imported). Reference
implementation for comparison: thu-ml/SpargeAttn @ ae5b629.

---

## 3. Implementation

### 3.1 Files

`tensorrt_llm/_torch/attention/backends/sparse/sparge/` (~2,000 lines; tests ~200 + 50):

| file | role |
|---|---|
| `params.py` | `SpargeParams` (dataclass lowering of the config; `use_sparse_prefill(metadata)`: the host-side per-batch predicate) and `SpargeStats` (process-wide per-layer block counters, JSON at exit / every 64 calls) |
| `fmha.py` | `SpargeFmha(PhasedFmha)`: the `"sparge"` context-phase FMHA library — availability and per-batch support checks, `run_context` (trtllm-gen preprocessing writes K/V into the paged cache and applies RoPE, then prediction + block-sparse attention over the packed context tokens into the backend's output buffer), Q/K/V dumps for calibration |
| `kernels.py` | Triton: `_pool_sim_kernel` (block mean + self-similarity via ‖Σx‖², NaN rule for zero rows), `_select_kernel` (fp32 softmax rounded to the score dtype, sort, TopCdf with fp32-accumulated cumsum or top-k, fix blocks, block-causal rule, attention sink, ascending LUT), `_sparge_attn_kernel` (block-sparse FlashAttention over the LUT, packed `cu_seqlens`, exact causal masking, TMA loads on sm90+, stage 2 in branch-free `'mask'` mode with per-tile decisions, never the last two blocks, valid rows only); host `SpargeBatchLayout`, `sparge_predict` (`exact_selection` runs the release's torch op sequence per request), `sparge_attention` |
| `fa4.py` | FlashAttention-4 block-sparse forward on SM100 (256×128 tiles, full vs masked tiles, head_dim ≤ 128, stage 1 only); restores FA4's `WorkTileInfo` after TRT-LLM's PrimsTS import patches it process-wide |
| `reference.py` | float32 PyTorch port of the release (prediction, SageAttention-1 quantisation, sparse loop with the stage-2 rule, effective mask, block statistics) with the deliberate deviations of section 1 |
| `calibrate.py` | per-layer, per-head search (`autotune` ported onto these kernels; all heads in lockstep): θ ∈ {−1, …, 15/16}, binary search of τ (L1 < `l1`) then of λ (L1 < `pv_l1`), release's grouping and dense-head rule; reads `TRTLLM_SPARGE_DUMP_DIR` files |
| `tests/unittest/_torch/attention/sparse/test_sparge.py` | the 12 GPU cases of 2.3 |

Shared files touched: `fmha/registry.py` (`"sparge"` first in the library order: it only ever claims the
context phase), `fmha/manager.py` (`_FmhaCacheKey.sparse_prefill` from the algorithm's host predicate; the
two fixes of section 4), `fmha/flashinfer_trtllm_gen.py` (`sparge` exempt from the "sparse config demotes to
the NVRTC fallback" rule, like `quest`), `sparse/registry.py` (plain `KVCacheManager` and plain
`TrtllmAttention` for `sparge`, like `skip_softmax`), `pyexecutor/_util.py` (hybrid-manager allowlist),
`llmapi/llm_args.py` (`SpargeAttentionConfig`, the `SparseAttentionConfig` union), `llmapi/__init__.py`,
the golden manifest and the API-stability reference.

### 3.2 One context batch on a SpargeAttn layer (`SpargeFmha.run_context`)

1. The FMHA manager selected `SpargeFmha` for the context phase: `use_sparse_prefill(metadata)` is true
   (every context request has `prompt_lens == kv_lens`, longest prompt ≥ `min_seq_len`) and the batch
   passed the support checks; the predicate is part of the manager's cache key, so it is re-evaluated per
   batch shape. In a mixed batch the generation phase goes to the next library that accepts it (trtllm-gen
   in the tested configuration) through a `CombinedFmha`.
2. `thop.trtllm_gen_context_preprocess` stores this batch's K/V into the paged cache (RoPE applied when the
   backend owns it) and returns processed Q; K and V are views of the packed QKV buffer.
3. `SpargeBatchLayout.build(seq_lens)`: host-side block bookkeeping (query/key block starts, lengths,
   request ids, per-request offsets) at 128×64 (Triton) or 256×128 (FA4) geometry.
4. `sparge_predict`: pooling kernel over Q blocks and (mean-smoothed) K blocks → per-request compressed score
   GEMM → selection (`_select_kernel`, or the release's exact torch sequence) → LUT of selected key blocks
   per (query block, query head) in ascending order plus counts.
5. `sparge_attention` (Triton, with stage 2 when `pvthreshd` is set) or `fa4_block_sparse_attention`
   writes the output in place; `collect_stats` accumulates valid / QK / PV block counts on the GPU.

### 3.3 Things to watch out for

1. **Mixed batches used to bypass SpargeAttn** (section 4): under in-flight batching most prompts arrive
   while other requests decode; before the manager fix only context-only iterations were sparse. Prove
   routing with `collect_stats` per request, never with "the answer was right".
2. **`FmhaManager.__init__` read `attn.sparse_params` unconditionally** in the branch; attention objects
   without the attribute (the upstream test doubles) crashed 33 manager tests. Fixed with a tolerant lookup.
3. **θ decides more than τ**: θ = −0.1 (the plug-and-play default) disables the fix-block safety net;
   combined with an aggressive τ it drops the answer (2.1). Calibrate, or keep θ high on prompts without
   locality.
4. **The release's bf16 TopCdf stalls** near τ ≈ 1 on long prompts (`selection: release` reproduces it
   bit-exactly; `fp32` follows the paper). At the release defaults the two agree on the smoke because θ, not
   the stall, sets the sparsity there.
5. **Chunked prefill and block reuse make prompts dense** after the first chunk / for reused prefixes: size
   `max_num_tokens` to the prompts that should be sparse, or accept dense prefill for them. The predicate
   (`SpargeParams.use_sparse_prefill`) is **per batch**: ONE context request with a cached or chunked prefix makes
   every prompt of that batch dense. Under in-flight batching the scheduler keeps splitting prompts to fill each
   iteration, so with chunked prefill on, most batches carry a later chunk: measured (2026-09-23,
   `collect_stats` tokens vs prompt tokens served) on RULER 32K-256K with 64 streams per replica and
   `max_num_tokens 262144`, only 15-26% of prompt tokens went through SpargeAttn. Evaluate / serve it with
   `enable_chunked_prefill: false` and `max_num_tokens` >= the longest prompt + a batch of decode rows (this study:
   270336 for 262,128-token prompts).
6. **`max_num_tokens` bounds the prompt**: a 37K-token prompt against a 32K engine is rejected at the request
   check (`RequestError`), before any attention code runs.
6b. **One-chunk prefills > 2^31 / conv_dim tokens on GDN models** (2026-09-23): the Mamba/GDN prefill
   transpose kernels (`modules/mamba/fuse_elementwise_ops.py`) indexed with int32 and crashed with an illegal
   address on Qwen3.8-27B (conv_dim 10240) above 209,715 tokens -- a one-chunk 256K prefill, which is exactly what
   SpargeAttn needs. Fixed with int64 offsets (regression-tested outside this repository).
7. **FA4 coexistence**: FA4 needs `flash_attn.cute`, cutlass-dsl 4.8 and quack; TRT-LLM's PrimsTS import
   patches `cutlass.utils.WorkTileInfo` process-wide and `fa4.py` restores FA4's 4-axis version.
8. **Deviation from the attention developer guide**: it prefers lowering block-sparse routes to the shared
   `PrimsTSBlockSparseFmha`; SpargeAttn keeps its own library because stage 2, exact causality on packed
   variable-length batches and the FA4 path have no equivalent there.

### 3.4 TODO / next steps

1. Measure the prefill speedup on this tree (dense vs `topk`/`cdf` at 32K-128K with `trtllm-bench` or the
   executor-timed harness) and re-run the RULER / SWE-bench evaluations with the mixed-batch fix, since the
   branch's numbers predate it.
2. Calibrate per layer/head for the three 30B models (`calibrate.py` on dumped Q/K/V) and report
   sparsity vs accuracy; the smokes only used the release defaults.
3. Consider lowering the stage-1 mask to `BlockSparseForwardInputs` so the shared block-sparse library
   serves SpargeAttn (stage 1 only) as the developer guide prefers, keeping the Triton kernel for stage 2.
4. Stage-2 statistics on real prompts (the PV counters exist; the smokes barely exercised λ).

---

## 4. Integration in the development repository (2026-09-23)

**What was merged.** The SpargeAttn commit (17 files, +2,391) applied to the development repository's main
branch, which then had TriAttention committed (these development commits are not published): 11 files cleanly, 5
merged by hand where Quest and TriAttention had touched the same lines (`flashinfer_trtllm_gen.py` sparge exempt
next to quest, `sparse/registry.py`, `_util.py` hybrid allowlist, `llm_args.py` class + union,
`api_stability/references/llm.yaml` union), the golden manifest regenerated (+49/−3), pre-commit clean on every
file. Two manager changes were made during integration: the mixed-batch selection fix and the tolerant
`sparse_params` lookup (3.3, items 1-2), each with a unit test or covered by the existing suites.

**How it was verified** (an overlay environment = installed package + this tree's Quest, TriAttention and
SpargeAttn files; one GB200):

| check | result |
|---|---|
| `tests/unittest/_torch/attention/sparse/test_sparge.py` | 12 passed |
| `tests/unittest/_torch/attention/test_fmha_manager.py`, `test_combined_fmha.py`, `test_fmha_registry.py` (incl. the new mixed-batch test) | 47 passed |
| Quest suite `_torch/attention/sparse/quest` | 93 passed |
| `_torch/kv_cache_compression` (TriAttention + upstream) | 161 passed |
| `usage/test_llmapi_config_telemetry_docs.py` + `api_stability` | 83 passed |
| `llmapi/test_llm_args.py -k "kv_cache_compression or sparse_attention"` | 2 passed |
| NVFP4 module kernels (`test_fp4_num_tokens_slice`, `test_fused_rmsnorm_fp4_quantize`, `test_fused_activation_quant`) | 135 passed |
| SpargeAttn engine smokes of 2.3 (single prompts, batches, hybrids, head_dim 256, FA4, chunked, 30K) | all needles found; `full` token-identical to dense; every prompt counted after the fix |
| TriAttention smoke (Qwen3-1.7B budget 512) and Quest smoke (quest arm, budget 2048) on the same tree, before and after the manager fix | SMOKE_OK / needle found |

Nothing in the SpargeAttn change set is reachable unless `sparse_attention_config.algorithm == "sparge"`.
The manager fix changes selection only when an earlier *phased* library has claimed exactly one phase of a
mixed batch and a later *phased* library accepts the whole batch. Today only `SpargeFmha` meets that
against `flashinfer_trtllm_gen`: `FallbackFmha` is not phased and still takes whole batches as before,
`TritonCustomMaskFmha`'s context claims are never overridden because trtllm-gen declines custom masks, the
MiniMax-M3 prefill/decode pair resolves among itself before any later library is reached, and MLA layers use
a separate selector; the upstream ordering tests keep their expectations.

---

## 5. The faithful INT8 attempt, reverted (2026-09-24)

None of the code described here is in the tree any more. The change set (an engine patch against the committed
integration, its scripts, the calibration JSONs and the grid's per-seed summaries) is archived outside this
repository and is not released; the Q/K/V dumps, build copy and raw results were deleted.

- **Why it was tried.** The paper ran every SpargeAttn experiment on SageAttention (footnote 1): INT8 Q and K
  per block (K smoothed by its sequence mean), FP16 P~V, and per-layer, per-head (theta, tau, lambda) from the
  Sec. 3.6 calibration. The study's 4 x 4 grid had served this repository's bf16 kernel at the plug-and-play top-k 0.5.
- **What was built.** `qk_quant: int8` in the Triton kernel with the release's numerics: scale `max|x| / 127 + 1e-7`,
  round half away from zero, `P~V` in fp16 accumulated per 64-key block. On sm_103 the INT8 products ran exactly on
  bf16 tensor cores. `calibrate.py` was rewritten to the release's `autotune` + `fill_results` protocol with that kernel.
- **Checked against the release itself.** thu-ml/SpargeAttn @ae5b629, built for sm80 + PTX with two build fixes
  (`+PTX` stripped from its gencode names; the forced `-include cassert` dropped for gcc 13 / CUDA 13.4), runs on
  GB300 through driver JIT, so its own CUDA kernel was the reference. Quantization was bit-exact, stage-1 block maps
  were identical, and kernel outputs agreed to relative L1 0.7-5.3e-6. One difference: a query row whose selected
  key blocks all lie in its future outputs 0 here, and the mean of those future V in the release (its finite -5e6
  mask).
- **Calibration** (l1 0.08 / l2 0.09, five held-out 32K RULER prompts per model): dense heads 3/384 (Qwen3.8-27B),
  6/160 (Qwen3.6-35B-A3B), 49/192 (Nemotron-3-Nano), 60/192 (Nemotron-3.5-Lightning); stage-1 tiles skipped on those
  prompts 40 / 38 / 10 / 11%. The release keeps a tuned lambda on the heads it declares dense (relative L1 0.4-0.8 on
  Nemotron heads); this attempt set lambda = 50 there.
- **Speed on GB300.** Triton's INT8 `tl.dot` ran at ~150 TOPS against ~1,130-1,370 TFLOPS bf16, and the
  fp16-accumulated P~V adds work. Calibrated INT8 prefill ran at 0.38-0.44x dense speed at 256K on real RULER
  prompts. With every block computed it ran at 0.32-0.45x.
- **Accuracy.** The 48-job grid (4 models x 4 benchmarks x 3 seeds) was cancelled at ~10:45 with 7 of 16 cells
  final, all within 2 standard errors of dense (Qwen3.6 GPQA +1.2; Nano GPQA -1.5, AIME25 +0.3, LCB +1.0;
  Lightning GPQA -1.4, AIME25 -0.4, LCB -0.1).
