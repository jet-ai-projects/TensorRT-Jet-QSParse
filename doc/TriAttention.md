# TriAttention — calibrated KV-cache eviction for long reasoning

Status (2026-10-03): TriAttention is one of the four baselines of Table 1 (`doc/JetQSparse_results.md`; reproduction:
[`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md)). The code in this tree is the code the Table 1
rows ran. On the study models it takes the Triton path, with the streamed scorer and the hole-filling mover (2.2, 3.1, 6); 2.5 has the speed on the Table 1
engine. Sections 2.3 and 4-5 are dated records of the first integration; 2.4 names the first-integration tooling as
history.

**Operating point in Table 1** (`tri_b4096`):

- `eviction_mode: per_head`, `budget: 4096`, `beta: 128`, prompt pinned (upstream accounting); `scorer: auto`, which
  resolves to Triton on all four models (head dim 256, or GQA group 16);
- `calibration_path: <calib>/calib/<model>.pt`, built from each model's own 48 LiveCodeBench traces (2.4).

Served with KV-cache manager V2, 32-token pages, block reuse off, chunked prefill at 8,192 tokens, max_seq_len 262,144,
`avg_seq_len` 16,384 (81,920 for RULER) as for every row of Table 1, and 4 x TP1 replicas per GB300 node. The budget
counts only the tokens generated within one request: an agent's history is re-sent as the prompt and pinned, so on the
agentic benchmarks most requests never reach an eviction round.

History (2026-09-23): implemented as a generic path beside upstream's SM100 CuTe integration, engine-integrated
on the PyTorch backend (KV-cache manager V2, dense and hybrid Mamba/GDN models), validated for fidelity against
the paper's HF implementation, measured for throughput, KV capacity and accuracy on Qwen3.6-35B-A3B,
NVIDIA-Nemotron-3-Nano-30B-A3B and NVIDIA-Nemotron-3.5-Lightning-30B-A3B on GB200 (sm_100), and integrated
in the development repository (not published) next to Quest (section 4: every suite and smoke re-run on the
integrated tree, Quest and the NVFP4 / quantization paths unchanged).
Sections: (1) the method, (2) how to use it and what it measures, (3) how it is implemented, what to watch out
for, and what is left to do, (4) the integration and how it was verified.

---

## 1. The method

TriAttention (Mao et al., *TriAttention: Efficient Long Reasoning with Trigonometric KV Compression*,
arXiv 2604.04921) bounds the KV cache of a decoding sequence by periodically **evicting** the generated tokens
that future queries are least likely to attend to. Unlike page-sparsity methods (Quest) it physically frees
memory: after each round the cache holds `budget` decode tokens (plus whatever is pinned).

**Calibration (offline, per model).** Over a small corpus, for every layer, query head and RoPE band (a pair
of rotated dimensions) the mean *pre-RoPE* query `E[q]` and the mean query norm `E‖q‖` are recorded. The
official tool writes one `.pt` per model; TensorRT-LLM never computes calibration itself.

**Scoring.** A stored key `k` at position `p` is scored by the expected dot product with the queries that will
follow. Per band `f` with rotary frequency `ω_f`, the calibrated mean query is rotated by the average phase
over 17 geometric future offsets `δ ∈ {1, 2, 4, …, offset_max_length}` — a per-band complex weight
`W_f(L) = mean_δ e^{iω_f(L+δ)}` at round position `L` — and dotted with the key band; a key-norm term weighted
by `E‖q‖ − ‖E[q]‖` recovers the query magnitude the mean loses. Bands without rotation (NoPE models, the
pass-through dimensions of partial-RoPE models) use the identity phase. Scores are **z-normalized** per
(layer, query head) over the evictable region so heads and layers are comparable.

**Selection and eviction.** Every `beta` confirmed generation tokens (128), once a sequence is over budget,
the tokens with the highest scores are kept: `per_head` (each KV head keeps its own set, the score being the
mean over layers of the max over the head's query group; the paper's reasoning setting), `union` (the union of
every head's top set, re-ranked by the per-token max; upstream's default) or `per_layer_perhead` (independent
per layer). The kept keys and values are **compacted in place** and the sequence's physical length shrinks.

**Accounting.** Upstream pins the prompt and budgets the decode tokens (`keep = budget`). The paper's HF
runner budgets the *whole* cache (`budget_includes_prompt`: `keep = budget − prompt_len`, a prompt at or
over the budget is left dense) and, for long-input tasks, can evict prompt tokens too (`evict_prompt`:
nothing is pinned).

**What this integration adds beyond upstream's CuTe path** (third-party choices, all reachable only through
new config fields at non-default values or by geometry):
- *Any geometry.* Upstream's SM100 scorer covers head size 64/128, GQA group 4/8, 32/128-token pages and
  half-style full RoPE, and its native compaction op covers bf16 at head 64/128. The generic Triton scorer,
  Triton in-place mover and a band table derived from the HF config (`rope_parameters`, `partial_rotary_factor`,
  `rope_type`; mrope is plain RoPE for text) cover Qwen3.6 (head 256, rotary 64 of 256: 32 rotary bands +
  96 pass-through pairs, group 8), Nemotron-H (NoPE, group 16) and anything in between.
- *Calibration for models the official tool cannot handle* (partial-RoPE, NoPE, hybrid, QK-norm):
  `examples/kv_cache_compression/calibrate_triattention.py` records the model's actual pre-RoPE query after
  QK-norm through forward hooks and writes the flat layout with the band table.
- *Both paper accountings* (`budget_includes_prompt`, `evict_prompt`) next to upstream's, with the paper's
  trigger cadence (`window ≥ keep + beta`) under them.
- *Hybrid models.* Only the attention layers of `MambaHybridCacheManagerV2` are scored and compacted; the
  recurrent state is untouched.

---

## 2. How to use it

### 2.1 Configuration

TriAttention is a `kv_cache_compression_config` of the PyTorch backend. It requires the KV-cache manager V2 and
a calibration file; block reuse is supported except under `evict_prompt`; speculative decoding is supported
only with `union` on the CuTe path (upstream); chunked prefill and CUDA graphs are fine.

YAML (`--extra_llm_api_options` for `trtllm-serve` / `trtllm-bench`):
```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  tokens_per_block: 32
  enable_block_reuse: false      # required only with evict_prompt
  avg_seq_len: 8192              # hybrid models: sizes the KV / recurrent-state split; keep it equal across arms
kv_cache_compression_config:
  algorithm: triattention
  eviction_mode: per_head        # paper's reasoning setting (upstream default: union)
  budget: 4096                   # decode tokens kept per round (prompt pinned; see accounting below)
  beta: 128                      # eviction period in confirmed generation tokens
  calibration_path: /path/to/<model>_calibration.pt
  scorer: auto                   # cute where its geometry fits, triton otherwise
  budget_includes_prompt: false  # paper's HF accounting: budget covers prompt + generation
  evict_prompt: false            # paper's long-input mode: nothing pinned (needs triton, no block reuse)
  offset_max_length: 65536       # largest geometric future offset (17 offsets)
```

Python:
```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig
llm = LLM(model=..., tensor_parallel_size=1, kv_cache_config=KvCacheConfig(
              free_gpu_memory_fraction=0.8, use_kv_cache_manager_v2=True, tokens_per_block=32,
              enable_block_reuse=False),
          kv_cache_compression_config={"algorithm": "triattention", "eviction_mode": "per_head",
                                       "budget": 4096, "beta": 128, "scorer": "triton",
                                       "calibration_path": "/path/to/qwen36_calibration.pt"},
          cuda_graph_config=CudaGraphConfig(enable_padding=True), enable_chunked_prefill=True)
```

When a scheduler launches the processes, the LLM API runs through `trtllm-llmapi-launch`; several TP1 engines in
one launch step without MPI must be MPI singletons (with the scheduler's and the MPI launcher's environment
variables unset, e.g. `PMIX_*`, `PMI_*`, `OMPI_*`, `PRTE_*`), and importing `tensorrt_llm` from a plain python in
such a step aborts before `MPI_INIT` (see 3.6).

Sampling matters for reasoning models: `TorchLlmArgs.generation_config` defaults to `"trtllm"`, which ignores
the model's `generation_config.json` (Qwen3's `top_k = 20`); pass `top_k` explicitly when reproducing the
paper's protocol.

Calibration for a new model (the official tool handles only half-style full-RoPE models; our tool any model):
```bash
python examples/kv_cache_compression/calibrate_triattention.py --model <hf_path> \
    --inputs traces/*.txt --max-length 16384 --output <model>_calibration.pt \
    [--summary-json <model>_summary.json] [--official-output ...]   # --trust-remote-code for custom modeling code
```
Inputs are reasoning traces (`.txt`, one per file, or `.jsonl`, optionally rendered through the chat template
with `--chat-template`); `--qpath actual` (default) captures the query the model really uses (after QK-norm),
`--rotary-dim 0` forces NoPE. It writes `E_q`, `E_q_norm` `[layers, q_heads, bands]`, `omega`, `freq_scale_sq`,
`band_dims [bands, 2]`, `head_dim`, `rotary_dim`, `layer_ids` and a metadata dict, plus the official layout
on request for full-rotary models; the manager also reads the official layout and refuses it for models that
are not half-style full RoPE.

### 2.2 Supported models and configurations

| model | attention layers (KV) | per-layer shape (TP1) | RoPE / bands | scorer / compactor | status |
|---|---|---|---|---|---|
| Qwen3.8-27B (hybrid: GDN + attention, dense FFN) | 16 of 64 (3, 7, …, 63), 4 KV heads × D256 | 24 q / 4 kv / D256 | partial rotary 64 | Triton (streamed) / hole-filling mover | Table 1 |
| Qwen3.6-35B-A3B (Qwen3-Next hybrid: GDN + attention, QK-norm, output gate) | 10 of 40 (3, 7, …, 39), 2 KV heads × D256 | 16 q / 2 kv / D256 | partial rotary 64: 32 rotary + 96 pass-through bands | Triton (streamed) / hole-filling mover | measured (fidelity, bench, evals); Table 1 |
| NVIDIA-Nemotron-3-Nano-30B-A3B (Nemotron-H hybrid, no RoPE) | 6 of 52 (5, 12, 19, 26, 33, 42), 2 KV heads × D128 | 32 q / 2 kv / D128 | NoPE: 64 pass-through bands | Triton (streamed) / hole-filling mover | measured; Table 1 |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B (same geometry) | 6 of 52 | 32 q / 2 kv / D128 | NoPE | Triton (streamed) / hole-filling mover | measured; Table 1 |
| Qwen3-8B (paper anchor, official calibration) | 36, 8 KV heads × D128 | 32 q / 8 kv / D128 | full rotary, half-style | Triton (per_head + `budget_includes_prompt`) | anchor only |
| Qwen3-1.7B (dense, correctness model) | 28, 8 KV heads × D128 | 16 q / 8 kv / D128 | full rotary, half-style | CuTe or Triton / native op | controls only |

Requirements: PyTorch backend, KV manager V2, one of the three eviction modes, a calibration whose band table
matches the model (`BandTable.same_geometry`, checked at load). Hybrid Mamba / GDN models go through
`MambaHybridCacheManagerV2` (attention layers filtered by `_is_attention_layer`; the recurrent state is never
touched); pure-attention models through `KVCacheManagerV2`. TP: attention-DP with TP1 replicas is the validated
serving mode; under plain TP the union mode all-gathers the keep set, and with `tp_size > num_key_value_heads`
each rank scores a partial GQA group (documented limitation). Refused at setup with a message naming the
reason: `evict_prompt` with `scorer="cute"`, `evict_prompt` together with `budget_includes_prompt`,
`evict_prompt` with block reuse, speculative decoding outside `union` (validated only on the CuTe path), a
non-V2 KV manager, a calibration whose band table does not match the model, the official calibration layout
on a non-half-style model.

### 2.3 What was measured (2026-09-22/23, history)

These are the first integration's measurements, under its own protocol: GB200, a 131,072-token cap, the original
shift movers and the gather scorer. Table 1 supersedes the accuracy part: `tri_b4096` on six benchmarks, three seeds,
the Table 1 serving protocol. For the eviction round's cost on the current kernels, see section 6.

**Fidelity gates** (all closed):
band tables match HF's rotary embedding to 1e-3; our calibration tool reproduces the official tool's output on
Qwen3-8B to 1.5e-5; keep sets computed by the engine on real dumped caches are **identical** to the float64
reference and to the paper's own `compute_keep_indices`; the engine's stored keys match HF's post-RoPE keys
(cosine ≥ 0.9992 on Qwen3-1.7B, ≥ 0.996 on Qwen3.6); with a budget the sequence never reaches, TriAttention
is token-identical to dense on Qwen3-1.7B and Qwen3.6 with CUDA graphs on (Nemotron decode is not
deterministic run to run, so its control is the dense-vs-dense spread); live eviction at tight budgets,
`budget_includes_prompt` and `evict_prompt` each ran on all families.

**Paper anchor.** Qwen3-8B, AIME-2025, the reference runner's protocol (plain prompt, no chat
template, T 0.6 / top_p 0.95 / top_k 20, 32K cap, 8 samples × 30 problems, last-\boxed{} grading), official
calibration, `per_head`, `budget_includes_prompt`, budget 2048: **TriAttention 31.2 vs the paper's 32.9;
dense 44.6 vs 40.8** (problem-level SE 5.6–6.1pp). Nearly every sample of both arms hits the 32K cap under
this protocol, in the reference runner too — the anchor certifies the eviction path, not the cost of eviction.

**TP1 throughput and KV capacity** (the first integration's bench: B requests of ISL random tokens, N generated tokens,
executor-timed pure-decode step of the last-prefilled request; dense and TriAttention arms share the same
V2 pool; peak VRAM is fraction-governed and identical on every arm, so the memory effect is capacity):

ISL 1024, N 16384, `per_head`, beta 128 — `dense / b2048 / b4096` step ms, footprint tokens per request
17408 / 3200 / 5248 (5.4× / 3.3× capacity):

| model | batch 32 | batch 64 | batch 128 | cap_req dense / b2048 / b4096 |
|---|---|---|---|---|
| Qwen3.6 | 8.78 / 8.38 / 8.66 | 11.43 / 11.30 / 11.46 | 15.22 / 13.37 / 13.94 | 271 / 1474 / 898 |
| Nemotron-3-Nano | 6.25 / 6.43 / 6.81 | 8.30 / 7.99 / 7.85 | 10.43 / 10.19 / 10.17 | 967 / 5262 / 3207 |
| Nemotron-3.5-Lightning | 5.51 / 5.83 / 5.27 | 6.97 / 7.17 / 6.87 | 10.46 / 9.99 / 10.19 | 967 / 5262 / 3207 |

Attention over ≤ 17K tokens is a small share of a TP1 step (MoE and the host loop dominate; the Nemotrons have
6 attention layers, Qwen3.6 10), so step time moves within ±5% (Qwen3.6 b2048 at batch 128: 1.14×; Nano at
batch 32: 0.92–0.97×, the per-round scoring cost exceeding the attention saved).

ISL 32768, N 4096 — with the prompt pinned there is nothing to save (footprint 36864 vs 34944 / 36992) and the
step stays within ±5% of dense; with `evict_prompt` (b4096, footprint 4224 = **8.7× capacity**):

| model | dense b32 / b64 ms | evict_prompt b4096 b32 / b64 ms (×) |
|---|---|---|
| Qwen3.6 | 11.30 / 16.12 | 8.96 (1.26×) / 11.95 (1.35×) |
| Nemotron-3-Nano | 6.59 / 9.60 | 6.54 (1.01×) / 8.60 (1.12×) |
| Nemotron-3.5-Lightning | 6.18 / 8.63 | 5.70 (1.08×) / 7.27 (1.19×) |

**Accuracy** (the evaluation harness through `trtllm-serve` TP1 replicas, thinking on, 131072-token cap,
GPQA-Diamond 198 × 3, AIME-2025 30 × 8; `per_head`, prompt pinned, beta 128; 0 error rows; "capped" = samples
at the cap, which score 0):

| model | task | dense | b2048 | b4096 | b8192 | b16384 |
|---|---|---|---|---|---|---|
| Qwen3.6 | GPQA | **83.5** (1.2% capped) | 76.9 (14.1%) | 79.3 (9.3%) | 81.1 (5.4%) | 83.5 (4.4%) |
| Qwen3.6 | AIME25 | **90.0** (9.6%) | 8.8 (85.0%) | 16.2 (81.7%) | 31.2 (65.4%) | 55.8 (43.3%) |
| Nemotron-3-Nano | GPQA | **73.2** (0.2%) | 68.4 (12.5%) | 72.7 (5.2%) | | |
| Nemotron-3-Nano | AIME25 | **89.6** (1.7%) | 54.2 (35.0%) | 69.6 (21.7%) | | |
| Nemotron-3.5-Lightning | GPQA | **76.1** (0.0%) | 69.4 (2.2%) | 77.6 (0.2%) | | |
| Nemotron-3.5-Lightning | AIME25 | **89.6** (0.0%) | 35.0 (53.3%) | 68.8 (19.2%) | | |

The dense controls reproduce the V1-served 3-seed baselines (GPQA 83.5 / 73.9 / 75.6). The loss at the paper's
budgets is **termination**, not wrong answers: on the terminated samples accuracy stays near dense (Qwen3.6
AIME 88.6 at b16384 vs 99.1; GPQA within 1–6pp everywhere), while the capped fraction goes from ≤ 10% to
35–85% at b2048 on AIME and the mean generation length doubles — a capped Qwen3.6 trace ends in an endless
"Wait, check the calculation" loop around an answer it already had, because its own verification passes were
evicted. The effect is monotone in `budget / trace length`: Qwen3.6 GPQA (16K-token traces) is back at dense
at b16384, AIME (55K traces) still −34pp there; b4096 is within noise on GPQA for the Nemotrons and −4.2 on
Qwen3.6, and costs 20pp on the Nemotrons' AIME. Hybrids degrade less than Qwen3.6 at the same budget (their
recurrent state is never evicted; Lightning b2048 is the one arm that loses on terminated GPQA samples, 70.2 vs
76.1). The paper's protocol cannot see any of this (32K cap on both arms, last-\boxed{} grading); the anchor
above shows the implementation reproduces it. Rule of thumb for prompt-pinned serving: keep the budget at or
above the workload's mean thinking length.

### 2.4 Reproducing

- **Table 1 rows:** the serving configuration of `tri_b4096` is in
  [`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md) section 5, its calibration file in section 4.
- **Calibrations of the study models** (`calib/<model>.pt`):
  - the corpus is each model's own 48 finished LiveCodeBench reasoning traces from its dense bf16 seed-42 run, rendered
    exactly as the model saw them (chat template, thinking on);
  - `examples/kv_cache_compression/calibrate_triattention.py --max-length 16384` (`--qpath actual`, the default)
    turns them into the calibration;
  - LCB traces are used, not GPQA / AIME traces, so the calibration text never contains an evaluated GPQA / AIME25
    problem. Table 1 also evaluates LiveCodeBench v6: 48 of its 454 problems (their seed-42 dense bf16 traces) are in
    the corpus. The calibration file stores per-band query statistics (the mean query and the mean query norm), no text.
- **Unit tests:** `cd tests/unittest && python -m pytest _torch/kv_cache_compression -q`, run with this checkout on
  `PYTHONPATH` (`export PYTHONPATH=$PWD` at its root, as in
  [`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md) section 1), so that this tree's engine, with
  its native build, is the one imported. On 2026-09-28, with the hole-filling mover and the streamed scorer, 194
  passed and 25 were skipped (the CuTe / native tests are pinned to capability (10,0)).
  - The CPU subset runs on a CPU-only host without MPI: `python -m pytest --noconftest -c /dev/null --rootdir=.
    test_tri_reference_cpu.py` from that directory (15 tests, pure torch through `tri_cpu_shim.py`).
  - The paper's reference implementation (`compute_keep_indices`, the HF eviction cache) is the comparison target of
    those tests.
- **First-integration tooling** (history, not released). It lived outside this repository: the calibration inputs,
  the engine controls and accounting-mode smokes, the stored-keys-vs-HF probe, the TP1 bench cells, the paper anchor,
  the GPQA / AIME evaluations through a TP1 fleet, and the reference runner under the paper's protocol.

### 2.5 On the Table 1 engine (GB300, 2026-10-01)

Same code as this tree: the Triton path, the streamed scorer and the hole-filling mover. TP1, CUDA graphs, real-text
prompts. Each value is the mean of two runs on different nodes; every TriAttention ratio agreed within +/-0.03x.

Decode TPOT, x the same job's dense bf16 (> 1 = faster), at the Table 1 operating point (`tri_b4096`):

| model | 32K x 32 | 128K x 16 | 1K -> 16K x 64 | 250K x 4 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B | 1.00 | 1.00 | 1.14 | 1.00 |
| Qwen3.6-35B-A3B | 1.00 | 1.00 | 1.02 | 1.02 |
| Nemotron 3 Nano | 1.00 | 1.00 | 1.01 | 0.99 |
| Nemotron 3.5 Lightning | 1.00 | 1.00 | 0.96 | 1.00 |

Only the 1K -> 16K generation runs eviction rounds. The other three cells generate 1,024 / 1,024 / 512 tokens, fewer
than the 4,224 at which the first round runs, so the step there is dense bf16's (section 6 has the round's cost).

---

## 3. Implementation

### 3.1 Files

`tensorrt_llm/_torch/kv_cache_compression/` (new code ~3,000 lines, manager rewrite +714/−136; tests ~740):

| file | role |
|---|---|
| `triattention/triattention.py` | `TriAttentionCompressionManager` (1,545 lines): lifecycle hooks, accounting, round cadence, chunked rounds, CuTe / Triton dispatch, TP union all-gather, compaction and resize, dumps |
| `triattention/tri_bands.py` | `BandTable` (band_dims, omega, freq_scale_sq, head_dim, rotary_dim, kind), `band_table_from_config` (HF `rope_parameters` / `partial_rotary_factor` / `rope_type`; NoPE model types), `split_bands`, half-style detection |
| `triattention/tri_reference.py` | float64 oracle: `apply_rope_bands`, `tri_scores_stored`, `znorm_rows`, `select_keep` (three modes), `hf_keep_count`, `compare_keep_sets`, `reference_round`, synthetic calibration / cache builders |
| `triattention/triattention_triton_score.py` | Triton: `_tri_score_stream_kernel` (default whenever the band table is two-zone half-style, i.e. every study model: contiguous K row segments, the GQA group on the narrow side of the dot; scores bit-identical to the gather kernel; `TRI_SCORER_KERNEL=gather` restores it), `_tri_score_kernel` (the per-band gather kernel and the fallback for other band tables: paged K, fp32 ieee dot, band weights, G_PAD / F_BLOCK padding), one scorer launch over every layer through a pool-pointer table (`TritonScorePipeline.launch(batched=True)`, default), `_tri_row_stats_kernel` (z-norm statistics), `_tri_reduce_kernel` (per_head / per_layer / union), `_tri_settle_ties_kernel` (per-request keep counts + thresholds), `_tri_pack_move_sources_kernel`; host `TritonScorePipeline`, `reduce_scores`, `select_and_settle`, `pack_move_sources` |
| `compaction_holefill.py` | the hole-filling mover, default on the Triton path (`TRI_COMPACTOR=auto`): `_tri_pack_hole_moves_kernel` (explicit (source, target) pairs), `_tri_move_pairs_kernel` (one launch per pool group over every layer); moves only the kept rows above the low zone into the evicted holes inside it, plus the protected tail (section 6) |
| `compaction_triton.py` | `native_compaction_supported`, `_tri_move_kernel` (in-place shift-down page mover, any head size / page size), `compact_triton`, `compact_dispatch` (native op where it exists); the Triton path uses them with `TRI_COMPACTOR=triton` / `native`, the CuTe path always compacts with the native op |
| `triattention/triattention_cute_score_fused.py`, `triattention_cute_selection.py`, `triattention_kernels.py`, `compaction.py` | upstream's SM100 CuTe scorer, radix selection and native compaction (unchanged) |
| `examples/kv_cache_compression/calibrate_triattention.py` | calibration tool for any model (hooks on the pre-RoPE, post-QK-norm query), flat layout with band table |
| `tests/unittest/_torch/kv_cache_compression/test_triattention_holefill.py` | 25 tests of the hole-filling mover: pairs vs a torch oracle, exact row placement, keep set identical to the shift mover's, per_head / per_layer / union rows, D64-256, 32 / 128-token pages |
| `tests/unittest/_torch/kv_cache_compression/test_tri_reference_cpu.py`, `test_triattention_triton_path.py`, `tri_cpu_shim.py` | 15 CPU tests vs the paper's code and HF rotary; 38 GPU tests of the kernels, mover and manager rounds over four geometries |

Shared files touched (additive; default behaviour unchanged): `llmapi/llm_args.py`
(`TriAttentionKvCacheCompressionConfig.scorer / budget_includes_prompt / evict_prompt / offset_max_length`,
`supports_block_reuse`, `supports_speculative_decoding`), `pyexecutor/_util.py` (validators),
`pyexecutor/resource_manager.py` (`kv_compression_evicts_prompt` handed to the KV managers at bind),
`pyexecutor/kv_cache/kv_cache_manager_v2.py` and `mamba_cache_manager.py` (the history-marker hook,
3.6 item 3), `usage/llm_args_golden_manifest.json` (regenerated), the two docs
(`docs/source/features/kv-cache-compression.md`, `examples/kv_cache_compression/triattention.md`).

### 3.2 One eviction round (`_evict_due_requests` → `_execute_eviction_round`)

Runs from `on_generation_step_end` after the executor has written the step's tokens.

1. **Who is due.** For every tracked request the manager knows the pinned length (prompt, or 0 under
   `evict_prompt`), the keep count (`budget`, or `budget − prompt_len` under `budget_includes_prompt`; a prompt
   at or over the budget is exempt at init) and the logical source length. Upstream's watermark cadence applies
   in the default accounting; the paper's `window ≥ keep + beta` under the two paper modes. Speculative
   acceptance can cross several periods; they coalesce into one round.
2. **Chunking.** Due requests are processed in chunks of `_round_capacity` rows (scratch is sized to
   `_TRITON_ROUND_SCRATCH_BYTES`, 1 GiB); each chunk stages a snapshot of the requests' page tables
   (`gather_k_block_offsets` + `copy_batch_block_offsets_to_device`; device K entries are
   `physical_page · 2 + plane`) and a 7-row metadata table (source / pinned / keep lengths, offsets).
3. **Score.** CuTe when `_cute_geometry_supported` (head 64/128, group 4/8, page 32/128, prompt pinned) and
   `scorer` allows it, otherwise the Triton pipeline (every study model): the streamed scorer
   `_tri_score_stream_kernel`, one launch over every layer (the per-band `_tri_score_kernel` for other band
   tables, same scores), walks the evictable window of every
   (request, KV head) tile over the paged K pool, applying per band the coefficients derived from the
   calibration and the mean-phase table (`A·k_re + B·k_im + C·‖k‖`), into a window-relative scratch
   `[q_head planes][request·L segments][W]`; `_tri_row_stats_kernel` produces the per-(layer, q-head)
   population mean / std; `_tri_reduce_kernel` folds query heads into the mode's per-token score
   (per_head: mean over layers of the group max; union: per-token max; per_layer_perhead: none).
4. **Select.** `torch.topk` on the reduced rows, then `_tri_settle_ties_kernel` turns the k-th value into a
   per-request threshold and resolves ties so every request keeps exactly its keep count; under `union` on
   TP the keep sets are all-gathered and max-folded so every rank compacts identically.
5. **Compact.** On the Triton path, by default, the hole-filling mover (`compaction_holefill.py`).
   `_tri_pack_hole_moves_kernel` emits (source, target) pairs, and `_tri_move_pairs_kernel` moves only the kept rows
   above the low zone `[pinned, pinned + keep)` into the evicted holes inside it, then the protected tail. The keep
   set is unchanged, the cache order of the kept rows differs, and about 125 rows move instead of about 4,063
   (section 6).
   With `TRI_COMPACTOR=triton | native`, and always on the CuTe path, the shift movers run instead:
   `_tri_pack_move_sources_kernel` lists the kept ordinals in order, and `compact_dispatch` moves their K/V rows down
   onto the pinned prefix with the native op (bf16, head 64/128, pages 32/128) or `_tri_move_kernel` (loads a block,
   `tl.debug_barrier()`, stores; sources are always at or above their destinations, so later blocks never read
   overwritten rows).
6. **Resize.** `_resize_compacted_caches` sets each cache to `pinned + keep + tail` and advances
   `py_num_compressed_tokens` by the evicted count, so the executor's `num_cached_tokens_per_seq`
   (`past_seen − compressed`) and the attention kernels' `sequence_lengths` stay consistent.

Everything on the device runs on the executor stream with recorded staging / compaction events; the host
only issues launches (no per-request sync).

### 3.3 Data: calibration, band table, buffers

- **Calibration layouts.** Official: per layer / head `E[q]` for half-style full-RoPE models (the manager
  converts it and refuses other models). Flat (our tool): `E_q`, `E_q_norm` `[layers, q_heads, bands]`,
  `omega [bands]` (0 on pass-through bands), `freq_scale_sq`, `band_dims [bands, 2]`, `head_dim`,
  `rotary_dim`, `layer_ids`, `meta`. `layer_ids` lets a hybrid model carry entries only for its attention
  layers.
- **Band table** (`BandTable`): the model's pairing of dimensions (half-style `(i, i + D/2)` over the rotary
  part, pass-through pairs over the rest) with the per-band frequency; `same_geometry` is checked against the
  calibration at load.
- **Mean-phase table** (`_MeanPhaseTable`, float64): `W_f(L)` for every round position up to
  `max_seq_len` (+ tail; rounded to 256 under `evict_prompt`), built once from the 17 offsets.
- **Metadata buffers**: 7 int32 rows per request slot (upstream's 6 plus keep counts); block-offset snapshot
  sized `max_seq_len + tail` per round-capacity row; selection buffers sized by `_selection_width_capacity`.
- **History marker**: `kv_compression_evicts_prompt` on the V2 managers keeps the context history marker at
  0 while the prompt is evictable, so a compaction below `prompt_len` is legal.

### 3.4 Where it plugs in

Same lifecycle as upstream: `resource_manager.KVCacheCompressionManager.bind_kv_cache_managers` binds the
manager to the (draft and target) KV managers and hands them `kv_compression_evicts_prompt`; the manager's
`on_request_init` / `on_generation_step_begin` / `on_generation_step_end` / `on_request_finish` hooks are
called by the executor; `_util.py` validates the config combination at engine build; `llm_args.py` exposes the
fields and answers `supports_block_reuse` / `supports_speculative_decoding`. The KV managers' generation-side
history updates are already deferred to the compression manager upstream (`kv_compression_manages_history`);
the context-side update goes through `_resize_context_history` on both the dense and the hybrid manager.

### 3.5 Tests and diagnostics — what is verified

- The compression unit suite: 194 passed and 25 skipped on 2026-09-28 (CuTe / native tests pinned to capability
  (10,0)). That count includes the hole-filling mover's 25 tests and the streamed-scorer tests (section 6). The
  breakdown below is the 2026-09-23 count, 161 tests (upstream's 108 unchanged: CuTe scorer,
  union fusion, draft co-compaction, settle/pack, pipeline, selection/compaction, cold-page quantization;
  15 CPU: band tables for the four families vs HF rotary embeddings, keep sets vs the paper's
  `compute_keep_indices` in three modes × three settings, score-level agreement with the HF cache to 5e-3;
  38 GPU: scorer + selection vs the float64 reference on four geometries (Nemotron NoPE D128 g16, Qwen3.6
  partial D256 g8, Qwen3 full D128 g4, Qwen3-1.7B g2), Triton mover vs the native op / oracle, manager rounds
  under the three accountings through `_execute_round_chunk`).
- Real-cache replay: `TRI_DUMP_DIR=<dir>` (and `TRI_DUMP_MAX_ROUNDS`) saves each round's staged keys, scores
  and kept ordinals; `tri_reference.reference_round` replays them in float64 and the paper's code grades the
  same dump — identical keep sets on Qwen3-1.7B, Qwen3.6 and Nano dumps.
- Engine controls (the first integration's smokes): no-round budget → token-identical to dense (Qwen3-1.7B, Qwen3.6);
  tight budget → rounds logged, output differs (the negative control); `budget_includes_prompt` and
  `evict_prompt` rounds on every family; a probe compares the pool's stored keys with HF's.
- An independent read-only review of the diff (2026-09-22) found one defect (3.6 item 3), fixed and
  re-verified by the hybrid smokes, the 32K `evict_prompt` bench cells and the full test suite.

### 3.6 Things to watch out for (each one cost a debugging round)

1. **`generation_config` is ignored by default.** `TorchLlmArgs.generation_config = "trtllm"` drops the
   model's `top_k = 20`; the first anchor pass ran top_k-free (dense 49.2 / tri 25.8 vs 44.6 / 31.2 with it).
2. **MPI under a scheduler.** `import tensorrt_llm` needs `libmpi` (impossible on a host without MPI — the CPU
   tests go through `tri_cpu_shim.py`); one MPI process per MPI launch step; several engines in one launch step
   without MPI only as singletons with the scheduler's / PMIx environment stripped, and a plain `python` in such a
   step dies with "Local abort before MPI_INIT" (the golden-manifest step did).
3. **The hybrid manager bypassed the evict_prompt history guard.** `MambaHybridCacheManagerV2.
   update_context_resources` resized the history marker directly, so the first compaction below `prompt_len`
   raised "History length cannot be greater than capacity" on Nano / Lightning / Qwen3.6 — invisible to the
   dense-manager smoke. It now routes through the guarded `_resize_context_history`; the dense manager's
   generation-side updates were already deferred (`kv_compression_manages_history`).
4. **The Triton in-place mover needs a barrier** between the block load and the block store: without
   `tl.debug_barrier()` the D256 / 128-page tile produced sporadic wrong rows across threads.
5. **The golden-manifest generator pins its own repo root** at the front of `sys.path`, which has no compiled
   bindings; run a copy from a layout whose root holds only `tensorrt_llm/usage/`, then copy the JSON back.
   The api-stability / telemetry tests must likewise run with a cwd outside the source tree.
6. **Nemotron decode is not deterministic run to run** (dense ≠ dense at token 33), so the token-identical
   control exists only on the Qwen families; Nemotron fidelity rests on the dump replay and the probes.
7. **Runaway generation at small budgets is the method's behaviour** (2.3): decompose every accuracy delta by
   finish reason and report the capped fraction and mean length; the paper's protocol hides it.
8. **Pinned-prompt accounting saves nothing at long prompts** (5b): a 32K prompt is the footprint. Use
   `evict_prompt` (Triton scorer, block reuse off) for long-input capacity; its accuracy is not certified by
   the paper (its own accounting leaves such prompts dense).
9. **CuTe geometry is narrow** (head 64/128, group 4/8, page 32/128, pinned prompt). `scorer: auto` falls to
   Triton with a log line; `scorer: cute` on an unsupported geometry, `evict_prompt` or
   `budget_includes_prompt` is refused, never silently downgraded.
10. **Preemptible allocations.** A preempted and requeued allocation terminates its running steps and refuses new
    ones with a generic error: every long unit of the first integration was idempotent and driven by a reconcile
    loop that re-found the running allocation.
11. **`kv_pool_tokens` is parsed from the engine log** ("available KV cache memory when calculating max
    tokens"); the hybrid pool also carves recurrent state out of the same fraction, so `avg_seq_len` must be
    equal across the arms being compared.
12. **Plain TP with `tp_size > num_key_value_heads`** scores a partial GQA group per rank (self-consistent, not
    the reference's selection); keep `tp_size ≤ num_key_value_heads` or use attention-DP.

### 3.7 TODO / next steps

1. **Budget policy for reasoning models**: the loss at the paper's budgets is termination on long chains of
   thought. Candidates: a budget that grows with the generated length, a local window of the last N tokens kept
   on top of the top-k, per-layer budgets; `TRI_DUMP_DIR` and the float64 reference make them cheap to compare.
2. **`evict_prompt` accuracy** on long-input tasks (RULER / LongBench) — the capacity win of 5c is measured,
   its accuracy is not.
3. **CuTe kernels for head 256 and group 16** (Qwen3.6, Nemotron-H): the Triton scorer is ~15 rounds × 32K
   keys per 4K generation at 4–8% of a batch-32 step on Nano; a fused SM100 scorer would remove it.
4. **Speculative decoding on the Triton path** (today only `union` + CuTe) and the disaggregated-generation
   init path under `evict_prompt` (sets `history = prompt_len` unconditionally).
5. **Whole-group scoring under plain TP** when `tp_size > num_key_value_heads` (all-gather the group's rows
   before the z-norm / group max).
6. Understand Lightning's b2048 GPQA behaviour (terminated-sample loss with doubled thinking length; b4096 is
   at parity) and extend the extra-budget sweep (8192 / 16384) to the Nemotrons.

---

## 4. Integration in the development repository (2026-09-23)

**What was merged.** The change set was developed in a separate fork (base commit `0816dd81b8`, the base of the
Quest integration too) and applied as a patch to the development repository (not published), next to Quest: 8
modified tracked files (`llmapi/llm_args.py`, `pyexecutor/_util.py`, `pyexecutor/resource_manager.py`,
`pyexecutor/kv_cache/kv_cache_manager_v2.py`, `pyexecutor/kv_cache/mamba_cache_manager.py`,
`kv_cache_compression/triattention/triattention.py`, the two docs) and 9 new files (the four TriAttention
modules of 3.1, the calibration tool, three test files, this document). `git apply --check` was clean: the
only files Quest also touches are `llm_args.py` and `_util.py`, in disjoint hunks (Quest adds
`QuestSparseAttentionConfig` and the hybrid sparse-manager route; TriAttention adds four config fields and two
validators). The golden manifest was regenerated on the integrated tree (+25 lines: `scorer`,
`budget_includes_prompt`, `evict_prompt`, `offset_max_length` next to Quest's entries) and the repository's
pre-commit hooks (isort, yapf / ruff-format, ruff, autoflake, codespell, …) pass on every integrated file; the
formatted files were copied back to the fork so both trees are identical.

**How it was verified** (one GB200, an overlay environment = the installed package + this tree's Quest and
TriAttention files; every python process an MPI singleton):

| check | result |
|---|---|
| `tests/unittest/_torch/kv_cache_compression` (upstream 108 + TriAttention 53) | 161 passed (before and after formatting) |
| `tests/unittest/_torch/attention/sparse/quest` (Quest's suite) | 93 passed (before and after formatting) |
| `tests/unittest/usage/test_llmapi_config_telemetry_docs.py` + `api_stability` | 83 passed, golden manifest matches |
| `tests/unittest/llmapi/test_llm_args.py -k "kv_cache_compression or sparse_attention"` (`LLM_MODELS_ROOT` must be set for the module to import) | 2 passed |
| quantization config: `test_hf_quant_config.py`, `test_model_config.py` | 25 passed |
| FP4 attention: `attention/test_fp4_mla.py` | 16 passed, 12 skipped (hardware-gated) |
| NVFP4 module kernels: `modules/test_fp4_num_tokens_slice.py`, `test_fused_rmsnorm_fp4_quantize.py`, `test_fused_activation_quant.py` | 135 passed |
| TriAttention engine smokes: Qwen3-1.7B budget 8192 no-round control (token-identical to dense), Qwen3-1.7B budget 512 (rounds), Qwen3.6 budget 1024 `evict_prompt`, Nemotron-Nano budget 1024 | SMOKE_OK ×4 |
| Quest engine smokes (Qwen3-1.7B, 9019-token needle prompt): dense arm and quest arm at budget 2048 | both alive, needle found |

The CPU reference tests (`test_tri_reference_cpu.py`, 15) also pass on a CPU-only host without MPI. Nothing in the
TriAttention change set is reachable unless `kv_cache_compression_config.algorithm == "triattention"`, and the
new fields default to upstream behaviour (CuTe scorer where its geometry fits, prompt pinned), so Quest
(`sparse_attention_config`) and the NVFP4 / FP8 quantization paths are untouched by construction; the runs
above are the evidence.

---

## 5. Validation on the study models, GB300 (sm_103), 2026-09-23

Models: Qwen3.8-27B (geometry in 2.2: 16 of 64 layers attention, 24 q / 4 kv heads =
GQA group 6, D256, partial rotary 64 -> Triton scorer + Triton mover), Qwen3.6-35B-A3B, Nemotron-3-Nano,
Nemotron-3.5-Lightning; TP1 replicas, KV manager V2 (explicit for Qwen3.8, whose automatic choice is V1).
- Calibrations (none were available here): each model's own 48 finished LiveCodeBench reasoning traces (prompt
  through the chat template + completion, 0.53-0.71M tokens) through `calibrate_triattention.py --qpath actual`
  -> `calib/<model>.pt` under the calibration root (`$JQS_CALIB_ROOT`); band tables match the configs
  (partial_rotary 64 / NoPE).
- Unit: this suite 136 passed / 25 skipped (the CuTe / native tests are pinned to capability (10,0));
  `test_tri_reference_cpu.py` 15/15 against WeianMao/triattention @a4bc3c8; per-model tests kept outside this
  repository (scorer + selection vs the float64 reference in all modes, manager rounds in all accountings) at each
  real geometry.
- Engine: a budget no request reaches is token-identical to dense on Qwen3.8 (deterministic run to run); tight
  budgets diverge right after the first round; 24 real round dumps (6 per model) replayed through
  `tri_reference.reference_round`: 24/24 identical keep sets.
- Throughput / VRAM / accuracy: recorded outside this repository; on the Table 1 protocol, 2.5 and Table 1.

---

## 6. The eviction round's cost, and the hole-filling mover (2026-09-28)

Measured with a unified per-layer bench (its `triattention_round` entry; not part of this repository) on one GB300, Qwen3.8-27B geometry (24 q / 4 kv heads, D 256, 16
attention layers, bf16, 32-token pages), the served `tri_b4096` rule (per_head, budget 4096, beta 128, prompt
pinned). A round scores the 4,224-token evictable window (the pinned prompt is never read), keeps 4,096 and evicts
128; everything below is CUDA-graph replay time on random data, whose values do not change the cost.

**Where the time goes** (B = 64 requests, the 1K -> 16K generation cell; per layer unless stated):

| stage | before: shift-down mover | after: hole-filling mover |
|---|---|---|
| Triton scorer, one layer (0.580 GB read) | 1.261 ms | 1.261 ms |
| row stats + reduce | 0.012 ms | 0.012 ms |
| topk + tie settling (per round) | 0.113 ms | 0.113 ms |
| pack (per round) | 0.008 ms | 0.137 ms |
| mover, one layer (rows moved per request and head) | 0.564 ms (4063 rows, 2.13 GB, 3.8 TB/s) | 0.042 ms (125 rows, 0.066 GB) |
| host staging (per round, CPU + H2D; not graphable) | 0.135 ms | 0.135 ms |
| **round share per layer** = scorer + reduce + mover + per-round / 16 | **1.846 ms** | **1.331 ms** |
| whole round, 16 layers | 29.5 ms (16 scorer + 16 mover launches) | 21.3 ms (16 scorer + 1 pack + 1 mover launch) |
| per generated token, per layer: dense over the 5,248 kept tokens (0.2098 ms) + round / 128 | 0.2242 ms (+6.9 %) | 0.2202 ms (+5.0 %) |

Against FlashInfer dense over the cell's mean 8,576-token context (0.3343 ms) the per-token figure is
1.49x before and 1.52x after (the kept-context decode alone is
1.59x). The round cost is independent of the context length; it scales with the batch
(it was also measured at B = 4 / 16 / 32). The three decode cells of the speed
bench (OSL 1,024 / 1,024 / 512 < 4,224) never evict: there TriAttention is dense, exactly. Over 16 layers the round
costs 231 us -> 166 us
per token, 1.5 % -> 1.0 % of
the cell's 15.87 ms TPOT.

**The full 16-layer round in one process** (16 real pools; the one-layer numbers above are one layer's launch x 16): scorer 20.14 ms as 16 launches vs 19.92 ms as ONE launch over every layer through a pool-pointer table (`TritonScorePipeline.launch(batched=True)`, the default since this change; the kernel body is unchanged and the scratch is bit-identical -- asserted in the bench and in `test_triton_scorer_and_selection_match_reference`); reduce over 16 layers 0.167 ms; mover 8.99 ms as 16 shift launches vs 0.610 ms as one hole-filling launch; whole round as one graph 29.4 -> 20.9 ms; per-layer share 1.839 -> 1.310 ms, i.e. 0.2242 -> 0.2200 ms per token per layer (+6.8 % -> +4.9 % on the kept-context decode; 1.49x -> 1.52x FlashInfer dense).

**The hole-filling mover** (`kv_cache_compression/compaction_holefill.py`, the Triton path's default; `TRI_COMPACTOR=
triton|native` restores the shift movers, `holefill` forces it). The shift-down contract rewrites every kept row
above the first evicted one -- 4063 of 4,096 rows per (request, head, layer), 34.1 GB per
round -- to evict 128 tokens. The selection rule fixes the keep SET; the cache ORDER is free: stored keys keep their
own RoPE rotation (no re-RoPE), decode attention over the compacted cache is order-invariant, and the scorer uses a
token's cache position only to address it. The new mover therefore leaves the kept rows of the low zone
`[pinned, pinned + keep)` in place and moves only the kept rows above it into the evicted holes inside it (both
ascending), then the protected tail down to `pinned + keep`: `h + tail` rows with `h` = evicted rows inside the low
zone (<= 128; 125 measured). Pack: `_tri_pack_hole_moves_kernel` emits explicit (source,
target) pairs per (request, decision row) -- the shift pack listed sources only, the mover deriving contiguous
targets. Move: `_tri_move_pairs_kernel`, one launch per pool group over every layer (grid = requests x KV heads x
layers through an int64 pool-pointer table; the shift mover launched once per layer), the same load -> barrier ->
store -> barrier block walk. Hazards: hole-fill pairs have source >= pinned + keep > target, so they are mutually
independent; a tail target can coincide with a hole-fill source or an earlier tail source, and the tail is listed
last and walked in ascending blocks that load before they store. The move offsets now count `evicted + tail` per
request (`_compute_compaction_move_offsets`). SWA layers keep their order requirement and are not on the Triton
path; the CuTe path still compacts with the native op.

**What changes observably, and what was checked.** The keep set is identical; the cache order of the kept rows
differs, so (a) the lowest-index tie-break of a later round can pick a different token among exactly tied scores,
(b) dump ordinals differ, (c) the attention kernels sum the same rows in a different order, which moves the bf16
hidden states by rounding noise and, as with any run-to-run non-determinism, can flip a greedy argmax after many
steps (the GPQA smoke pair: prompt 0, no round due, token-identical; prompt 1 identical for 1,530 tokens = three
rounds, then diverges). Verified: the compression unit suite + 25 new mover tests (`test_triattention_holefill.py`:
pairs vs a torch oracle, exact row placement, keep set identical to the shift mover's, per_head / per_layer /
union rows, D64-256, 32/128-token pages) and the manager-round test in both movers -- 129 passed; six real
Qwen3.8-27B rounds dumped from the engine with the hole-filling mover (`TRI_DUMP_DIR`) and replayed through the
float64 reference: 24 rows, 23 exact + 1 threshold tie, 0 mismatches; consecutive dumps:
every kept row of round r is in round r + 1's cache, the pinned prefix untouched, exactly 128 new rows per (layer,
head).

**What is left.** After this change the scorer is 95 % of the round: 1.26 ms per layer for
0.58 GB (0.46 TB/s effective), i.e. ~11 TFLOPS of fp32-ieee `tl.dot` with the group-6 -> 16
padding on 64-byte transposed gathers; streaming 512-byte K rows (no padding waste, same
numerics contract) is the next lever, a native D256 mover is moot at 1.05 GB per round, and
the host staging (0.14 ms per round, sized to max_seq_len) remains.

**The streaming scorer (second pass).** `_tri_score_stream_kernel` (the default whenever the band table is
two-zone half-style, i.e. every study model; `TRI_SCORER_KERNEL=gather` restores the per-band gather kernel, which
stays as the fallback for any other band table) reads K as contiguous row segments along the dim axis -- the band
table pairs dims `(f, f + R)` inside the rotary zone `[0, 2R)` and `(2R + j, 2R + P + j)` inside the pass-through zone,
so a 32-band block is two 64-byte segments of each token's row and the loads vectorise -- and orients the fp32-ieee
dots as tokens x bands @ bands x group, so the GQA group is the narrow N side of the dot, padded to
8 instead of 16 (62 % of the old MMA rows were padding at group 6). Same products, same band
order: the scores are bit-identical to the gather kernel's (0.0 max relative difference on this bench and on the
12 real round dumps), so the keep sets are identical by construction (12 dumps: 48/48 rows exact vs the gather
kernel and vs the engine's own ordinals; 47 exact + 1 threshold tie vs the float64 reference). At B = 64 the scorer
drops from 1.261 to 0.837 ms per layer (0.69 TB/s effective,
1.51x), the 16-layer scorer launch from 19.93 to 13.23 ms, the per-layer
round share (hole-fill mover, full round) from 1.311 to 0.893 ms, and the per-token figure from 0.2175 to
0.2143 ms per layer (+4.9 % -> +3.4 % on the kept-context decode;
1.51x -> 1.54x FlashInfer dense). Over 16 layers the round is 112 us per
token (0.70 % of the cell's TPOT), down from 231 us with the shift mover and the
gather scorer. Verified: the whole compression test directory (194 passed / 25 skipped) including
`test_stream_scorer_matches_gather_scorer_and_reference` (D256 partial-rotary at group 6 and 8, D128 full rotary,
D128 NoPE; three modes) and the scorer-vs-float64 test at the same geometries, plus the engine smoke with the
streaming scorer replayed through the reference (one run at 64 x 4 warps, one at the shipped 64 x 2: 24 rows = 23 exact + 1 threshold tie, 0 mismatches each; round dumps and generated tokens identical to the gather-scorer run).
