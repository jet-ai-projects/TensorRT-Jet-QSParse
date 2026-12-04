# Loki

Loki (Singhania, Singh, He, Feizi, Bhatele; "Loki: Low-rank Keys for Efficient Sparse Attention", NeurIPS 2024,
arXiv 2406.02542v2) observes that attention keys lie in a low-dimensional subspace, and uses it to rank the cached
tokens cheaply at every generation step (paper Algorithm 1):

1. offline, per (layer, KV head): `P` = the principal axes of the keys of a calibration set, sorted by explained
   variance (a `D x D` orthogonal matrix);
2. per token: `q_hat = q P`, `k_hat = k P`; the KV cache holds `k_hat` (Lemma 4.1: an orthogonal `P` leaves every
   `q k^T` unchanged, so exact attention can run in the rotated basis);
3. per decode step: `a_approx = q_hat[:d] . K_hat[:, :d]^T` over every cached token (`d = d_f D`), `indices =
   topk(a_approx, k)` (`k = k_f S`), `y = softmax(q_hat . K_hat[indices]^T / sqrt(D)) . V[indices]`.

No KV memory is added or removed (the rotated keys replace the keys; `P` is `D x D` per KV head and layer).

Status (2026-10-03): Loki is one of the four baselines of Table 1 (`doc/JetQSparse_results.md`; reproduction:
[`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md)). The code in this tree is the code the Table 1 rows ran. Sections 4 and 5 are dated
measurements of the first integration (2026-09-25); 4.0 has the speed on the Table 1 engine.

**Operating point in Table 1** (`loki_k25_d25`):

- `top_k_fraction: 0.25`, `reduced_dim_fraction: 0.25`;
- `calibration_file: <calib>/loki_calib/<model>/loki_pca_selected.pt`, the post-rotary PCA on all four models (3.3);
- `gqa_selection: per_head` (the default, the paper's rule): 64 of 256 principal components on the Qwens, 32 of 128
  on the Nemotrons; every query head attends to its own top `floor(S / 4)` tokens.

Served with KV-cache manager V2, 32-token pages, block reuse off, chunked prefill at 8,192 tokens, max_seq_len 262,144,
as 4 x TP1 replicas per GB300 node.

- Algorithm: `tensorrt_llm/_torch/attention/backends/sparse/loki/` (params, reference, kernels, calibrate,
  cache manager, metadata, backend, module hooks).
- Config: `sparse_attention_config: {algorithm: loki, calibration_file: <pca file>, top_k_fraction: 0.25,
  reduced_dim_fraction: 0.25}` (`LokiSparseAttentionConfig` in `llmapi/llm_args.py`). `gqa_selection` is the GQA rule
  of the selection:
  - `per_head` (default, the paper's): every query head selects its own top-k, and a KV group reads the union of its
    heads' sets;
  - `sum_prob` / `max_prob` are labelled deviations from the paper: one top-k per KV head on the sum / max over the
    group of the heads' softmax-normalised approximate scores, so the group reads exactly k rows.
- Tests: `tests/unittest/_torch/attention/sparse/loki/` (kernels vs the float64 reference; the reference and the
  PCA against the authors' code, vendored verbatim, and sklearn; config / registry wiring) and a model-geometry suite
  kept outside this repository (every kernel at the real geometry of Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron-3-Nano,
  Nemotron-3.5-Lightning, plus the real calibrations).

## 1. What "faithful" means here

Sources read: the paper (LaTeX source of v2, incl. appendices and the NeurIPS reviews) and the authors' code,
hpcgroup/loki @005913b (`methods/pca_topk/modify_llama.py`, `modify_mistral.py`, `utils.py`, `kernel/pca_topk.py`,
`attention_benchmark.py`, `pca_analysis/pca.py`, `methods/common/ppl.py`, `evaluate_tasks.py`).

| point | paper / authors' code | here |
|---|---|---|
| PCA | per layer and KV head, `sklearn.decomposition.PCA().fit` on all calibration keys (centred), components sorted by explained variance | same, from the keys' moments (centred covariance, float64 eigen-decomposition; tested against sklearn) |
| calibration data | WikiText (the README's `--dataset wikitext-valid` = WikiText-2 raw validation, identical to WikiText-103's), `--sequence-length 4096` windows of the tokenized text joined with `"\n\n"`, last window dropped | same data and windowing, each window served as one prompt by this engine (dense), keys captured in the attention layers themselves |
| pre- vs post-rotary | the paper evaluates both transforms (fitted on keys before / after RoPE) and "for subsequent results, we only show the better-performing transformation for each model" | both fitted; per model the one whose selection holds more exact attention mass and gives the lower attention error on identical live queries/keys (section 3.3) |
| where `P` applies | always after RoPE (`modify_llama.py`: rotary, then `key_states @ pca_components`), whichever keys it was fitted on; no mean subtraction | same |
| cache | stores the rotated keys (Algorithm 1 lines 3-4; `attention_benchmark.py` appends projected keys) | same: every layer's queries and keys are rotated in place before any attention runs |
| `d` | `d = d_f D` leading components (`--top-r`) | `reduced_dim_fraction` (default 0.25) or `reduced_dim` |
| `k` | `int(top_k * S)` with `S` = keys incl. the current one, capped at `S` | `floor(k_f S)` with `k_f` as an exact fraction (identical for 0.5 / 0.25 / 0.125), at least 1 (`k = 0` gives NaN there) |
| GQA | keys, values and `P` repeated to every query head (`repeat_kv`); each QUERY head takes its own top-k | same selection (per query head, no pooling over the group) |
| scores | `q_hat[:d] . K_hat[:, :d]^T / sqrt(D)` in the model dtype, `torch.topk` | same formula in fp32, exact radix top-k, ties to the lower position |
| local window / sinks / reallocation | none (`recent_ratio` is parsed and unused; `alpha` computed and unused) | none |
| prefill | Algorithm 1 is the generation step; the speed benchmark starts from a cache of rotated prompt keys. The accuracy harness (HF `forward` over whole sequences, for perplexity and log-likelihood tasks) also masks every PROMPT query to its top `k_f` of the whole sequence | dense prefill, exact in the rotated basis; generation-only sparsity (the engine never masks prompt queries) |
| settings | `(k_f, d_f) = (0.25, 0.25)` for the comparison tables; `(0.125, 0.5)` the speed-leaning point | grid: `(0.25, 0.25)`; `(0.125, 0.5)` benchmarked |

## 2. Engine integration

- **No side buffers.** `LokiKVCacheManagerV2` / `LokiMambaHybridCacheManagerV2` only expose slot-indexed K/V views
  and the attention pool's page-index scale to the kernels; the KV bytes per token equal dense.
- **Rotation** (`LokiHooks.forward`, every Loki layer, every batch): the post-RoPE query and key are rotated in place
  (`loki_rotate_`, one Triton launch each; `P` split into a bf16 high part and a bf16 residual so two tensor-core
  products with fp32 accumulation reproduce the fp32 rotation to ~2^-16 before rounding to bf16). Whatever attention
  runs next -- the regular backend or Loki -- reads and writes the cache in the PCA basis.
- **Decode-only batch**: store the rotated K/V (`triton_qsa_paged_kv_store`), then `loki_decode_attention`.
- **Mixed prefill + decode batch** (`_forward_mixed`): the regular backend over the whole (rotated) batch, then the
  decode rows recomputed with Loki overwrite their rows (`LOKI_MIXED_DECODE=0` turns this off).
- **Prefill-only batches, multi-token rows**: the regular backend, dense, on the rotated tensors.
- `dense_attention_layers` (default 0) leaves leading attention layers unrotated and dense.
- The PCA file is read at a layer's first forward (eager: the engine's KV-sizing / warm-up passes run before any CUDA
  graph is captured), not in `initialize()`, which runs during meta-device model construction (loading real tensors
  there made the engine fall back to regular model init -- harmless, but it was every replica's start-up path during
  the grid below; fixed 09-25 01:15, re-verified: 91 unit + 36 model tests, eager checks and a CUDA-graph smoke).

### 2.1 Decode kernels (`kernels.py`)

1. `_loki_score_kernel` (grid rows x KV heads x sequence splits): approximate logits of every query head of the
   group over every cached position, reading only the first `d` components of each rotated key (a contiguous prefix
   of the row: no second copy of the keys, unlike SparQ), `tl.dot` on tensor cores, fp32 scores `[H, T, S]`.
2. Exact per-(query head, row) top-`k` (radix select, three 11/11/10-bit histogram passes + scan, count, ordered
   compaction; the design validated for SparQ). The compaction pass also writes a 0/1 byte per (query head,
   position) for every position of the row.
3. Attention: exactly per-query-head top-k attention, with bytes bounded by the union of the group's selections
   (never more than dense). Three paths give the same result (`LOKI_ATTN`):
   - **`list`** (default since 2026-09-27): `_loki_union_count_kernel` + `_loki_union_write_kernel` compact the union
     of the group's per-head selections into one list per (row, KV head). `_loki_attn_list_kernel` (`MASKED=1`) then
     walks that list, reads each union row once through the block table, computes all heads' logits on tensor cores
     and masks each head to ITS OWN selection.
   - **`union`** (the first implementation, kept for A/B): `_loki_attn_union_kernel` walks every position with
     predicated loads: a key/value row is loaded only if ANY query head of the group selected it.
   - **`gather`**: the reference code's data movement, every query head gathering its own `k` rows.

   Under the group rules (`gqa_selection: sum_prob | max_prob`), `_loki_pool_kernel` turns the per-head scores into one
   pooled, per-head-normalised score per KV head. One top-k per KV head follows, and `_loki_attn_list_kernel`
   (`MASKED=0`) attends all heads over that one list.
4. `_loki_merge_kernel`: split-K merge.

Everything is shape-static and reads lengths from device memory: CUDA-graph capturable.

### 2.2 Calibration (`calibrate.py`)

`LOKI_CALIB_DIR=<dir>` with `sparse_attention_config: {algorithm: loki}` (no `calibration_file`) turns every Loki layer
into a probe: dense, unrotated, accumulating per KV head the count, sum and sum of outer products of its prefill keys
after RoPE ("postrotary", the cached vectors) and before RoPE ("prerotary": the key projection after the model's key
norm, captured by wrapping `preprocess_qkv`). The engine's own start-up prefills (KV sizing, warm-up) also pass the
probes; the calibration driver (not part of this repository) subtracts the moments present when `LLM()` returns
(moments are additive) and checks the key count per layer. `python -m ...loki.calibrate --stats-dir <dir> --out-dir <out>` then writes `loki_pca_prerotary.pt`,
`loki_pca_postrotary.pt` and `loki_pca_summary.json` (rank at 90% explained variance per head, variance in the first
`D/4` components).

## 3. Verification

### 3.1 Unit and fidelity tests (GB300, Triton 3.8)

The suite `tests/unittest/_torch/attention/sparse/loki/` passed 131 / 131 on 2026-09-27. That run includes the list
attention path and the group rules, added after the counts below. The table gives the 2026-09-25 counts.

| suite | result |
|---|---|
| `test_loki_fidelity.py`: the reference against the authors' `mask_attn_pca_topk` + attention forward (vendored verbatim, `repeat_kv`, their `get_pca_components` reshaping) on the four geometries x (k_f, d_f) in {(0.25, 0.25), (0.125, 0.5), (0.5, 0.125)} x S in {7, 64, 1000, 4097}; the k rule vs `int(k_f S)`; PCA from moments vs `sklearn.decomposition.PCA` (fed in batches); calibration-file round trip | 51 / 51 (identical selections; outputs to 1e-6, the authors' softmax runs in fp32) |
| `test_loki_kernels.py`: in-place rotation (plain and fused-QKV views) vs float64; exact top-k with ties for three k rules and lengths 1..40000; the decode step vs the reference on the Nemotron / Qwen3.8 / Qwen3.6 / MHA geometries x three settings x both attention paths (union, gather); the selection bytes == the per-head lists; k_f = 1 == dense; CUDA-graph replay == eager | 34 / 34 |
| `test_loki_params.py`: config union, validation, defaults, registry / hooks / metadata, no side buffers | 6 / 6 |
| the model-geometry suite (kept outside this repository): each model's real geometry, the real calibrations (orthonormal, every attention layer, NoPE pre == post), the real-PCA rotation | 36 / 36 |
| regression of the shared files: Quest, SpargeAttn, SparQ, Loki, sparse framework, usage / telemetry docs, config capture, API stability; llm_args `-k "sparse_attention or kv_cache_compression"` | 381 + 2 passed |

### 3.2 Live-cache checks (`LOKI_CHECK`, eager, float64 reference computed from the true cache contents)

Engine smokes (11 greedy prompts per model: RULER 6 x 32K + 2 x 128K, GPQA x 2,
AIME25 x 1; arms dense / a k_f = 1 control / post- and pre-rotary transforms / (0.125, 0.5) / checks on 2 prompts,
on every prompt, and with the eval's 8,192-token prefill chunks). With the final kernels (and the
paired A/B runs): 8,907 checks over the four models, kv_len 257-32,684, decode-only
and mixed batches:
- the stored key equals the float64 rotation of the raw key to bf16 rounding (max 3.9e-3 relative); the stored basis
  is orthonormal to 1e-7;
- every query head's selection equals the float64 reference's in 8,891 of 8,907 checks; the rest are near-ties of
  the k-th score (worst 0.990 of one head's positions at kv_len 411);
- the output equals exact attention over the kernel's own selection to 0.48% of max|out| (bf16).
Every arm of every model served its decode steps through Loki, mixed prefill+decode batches included. The k_f = 1
control reproduces dense on 6-8 of 11 prompts token for token and diverges late on the rest (bf16 rounding of the
rotated q / k in the dense prefill and Triton's attention instead of trtllm-gen's).

What the selection keeps (paper Fig. 5 measures Jaccard with the exact top-k): over the checks, the approximate top-k
holds 89-93% of the exact attention mass on average (Jaccard with the exact top-k 0.60-0.66), and the Loki output is
within 5-12% relative L1 of dense attention.

### 3.3 Choosing the transform (pre- or post-rotary PCA)

The paper keeps, per model, whichever transform performs better. Here both were scored on IDENTICAL live queries and
keys (`LOKI_CHECK_ALT`: the served basis is undone and the other applied, float64), in both directions:

| model | Jaccard with exact top-k (post / pre) | post better in | exact mass kept (post / pre) | output L1 vs dense (post / pre) |
|---|---|---:|---|---|
| Qwen3.8-27B (764 checks) | 0.655 / 0.613 | 90% | 0.927 / 0.917 | 0.059 / 0.066 |
| Qwen3.6-35B-A3B (477) | 0.644 / 0.615 | 83% | 0.896 / 0.890 | 0.077 / 0.080 |

Post-rotary wins on both Qwens (the reverse runs agree: 94% / 84%); the Nemotrons have no RoPE, so the two transforms
are the same matrix. `loki_pca_selected.pt` = the post-rotary transform for all four models. (The paper found
pre-rotary better for Llama3 and Mistral; these models rotate only 64 of 256 channels.)

Calibration (WikiText-2 validation, 4096-token windows; 258,048 keys per KV head on the Qwens, 262,144 on the
Nemotrons): rank at 90% explained variance 102-174 of 256 on the Qwens, 65-94 of 128 on the Nemotrons (the paper
reports ~80 of 128 for its models); the first `D/4` components hold 58-86% (Qwens) / 53-79% (Nemotrons) of the key
variance. Pre-rotary ranks are lower than post-rotary ones in most layers, as in the paper.

## 4. Speed and memory

### 4.0 On the Table 1 engine (GB300, 2026-10-01)

Same code as this tree, with the list attention path. TP1, CUDA graphs, real-text prompts. Each value is the mean of
two runs on different nodes; every Loki ratio agreed within +/-0.03x.

Decode TPOT, x the same job's dense bf16 (> 1 = faster):

| model | 32K x 32 | 128K x 16 | 1K -> 16K x 64 | 250K x 4 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B | 0.77 | 0.69 | 0.81 | 0.73 |
| Qwen3.6-35B-A3B | 0.77 | 0.69 | 0.85 | 0.71 |
| Nemotron 3 Nano | 0.74 | 0.58 | 0.79 | 0.61 |
| Nemotron 3.5 Lightning | 0.74 | 0.57 | 0.83 | 0.60 |

One attention layer (paper rule), CUDA-graph replay on random data, x FlashInfer's bf16 paged decode:

| geometry | 32K x 32 | 128K x 16 | 250K x 4 | 8.5K x 64 |
|---|---:|---:|---:|---:|
| Qwen3.8 (24 q / 4 kv / D256) | 0.49 | 0.48 | 0.44 | 0.47 |
| Qwen3.6 (16 / 2 / D256) | 0.41 | 0.42 | 0.41 | 0.39 |
| Nemotron (32 / 2 / D128) | 0.23 | 0.21 | 0.21 | 0.22 |

Loki stays slower than dense on every model, for the reasons of 4.1: per-query-head selection and scoring under GQA. It
moves its bytes at 5.2-6.4 TB/s, but they are more bytes than the dense step's. Sections 4.1-4.2 below are the first
integration's measurements (2026-09-25, before the list path).

### 4.1 Per attention layer (CUDA-graph replay, random bf16 K/V and queries)

ms per decode step of one layer, B requests all at length S; FlashInfer = its paged tensor-core decode (dense):

| geometry | B x S | Loki 0.25 / 0.25 | Loki 0.125 / 0.5 | same kernels, every token | FlashInfer dense | Loki vs dense |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B (24q/4kv, D256) | 1 x 32K | 0.080 | 0.078 | 0.076 | 0.037 | 0.47x |
| | 8 x 128K | 1.436 | 1.504 | 1.456 | 0.604 | 0.42x |
| | 32 x 256K | 10.611 | 11.187 | 10.764 | 4.817 | 0.45x |
| Qwen3.6-35B-A3B (16q/2kv, D256) | 1 x 32K | 0.060 | 0.062 | 0.056 | 0.025 | 0.42x |
| | 8 x 128K | 0.765 | 0.794 | 0.765 | 0.311 | 0.41x |
| | 32 x 256K | 5.862 | 6.117 | 5.900 | 2.431 | 0.41x |
| Nemotron-3 (32q/2kv, D128) | 1 x 32K | 0.056 | 0.057 | 0.051 | 0.017 | 0.30x |
| | 8 x 128K | 0.765 | 0.763 | 0.759 | 0.164 | 0.21x |
| | 32 x 256K | 5.321 | 5.313 | 5.299 | 1.234 | 0.23x |

Loki is slower than dense decode on every GQA geometry here, for
three reasons that follow from the method as the authors define it:
- **Per-query-head selection.** Every query head of a GQA group selects its own `k = S/4` tokens, so the exact
  attention needs the union of up to `g` different sets. The reference code's data movement -- each head gathers its
  own rows -- reads `g k_f` of dense's K/V bytes: 1.5x on Qwen3.8 (g = 6), 2x on Qwen3.6 (g = 8), 4x on the Nemotrons
  (g = 16); the first kernel written that way ran at 0.15-0.39x of dense. The union kernel reads each selected row
  once (bounded by dense) and uses tensor cores; on live caches the union of a group's selections is 47-57% of the
  positions (`LOKI_CHECK` `union_frac`), on the random data of this table it is ~all of them (hence "every token" ~=
  the (0.25, 0.25) column).
- **Scoring and selection per query head.** The approximate scores are `H x S` fp32 values (not `KV x S`), and the
  exact top-k reads them ~5 times (radix passes): for the Nemotrons (32 query heads on 2 KV heads) that traffic is
  comparable to reading the whole K/V once. The `d`-dimensional key prefix itself is cheap (1/8 of the K+V bytes at
  d_f = 0.25).
- **No fused kernel.** FlashInfer / trtllm-gen dense decode runs at ~7 TB/s here; the Triton gather-attention path
  reaches ~5 TB/s effective.
The paper's measured gains (up to 45% over HF attention, Llama2-13B, MHA, batch 16, 3K prompts) are against an
unfused PyTorch baseline on a model without GQA; its complexity model `1 / (d_f / 2 + k_f)` (2.67x at 0.25 / 0.25) counts
one read of `k` keys per head, which GQA with per-head selection does not have.
The per-step rotation of the decode rows' q and k costs 0.008-0.016 ms per layer.

### 4.2 End to end (the single-GPU speed bench, the forerunner of `examples/jet_qsparse/bench.py`; TP1, one GPU per arm)

Speed vs dense (> 1 = faster); random-token prompts (the same cells for every method):

| model | TTFT 32K / 128K / 250K | TPOT 32K x 32 | TPOT 128K x 16 | long-gen 1K -> 16K x 64 | TPOT 250K x 4 | tokens in KV quota |
|---|---|---:|---:|---:|---:|---|
| Qwen3.8-27B | 1.03 / 1.04 / 1.05 | 0.61x (33.5 vs 20.4 ms) | 0.52x (55.2 vs 28.7 ms) | 0.70x | 0.59x | 2.48M vs 2.52M |
| Qwen3.6-35B-A3B | 0.97 / 1.00 / 1.00 | 0.67x | 0.55x | 0.78x | 0.53x | 7.52M vs 7.50M |
| Nemotron-3-Nano | 1.02 / 1.08 / 1.07 | 0.68x | 0.50x | 0.75x | 0.57x | 25.83M vs 26.11M |
| Nemotron-3.5-Lightning | 1.00 / 1.01 / 1.02 | 0.66x | 0.42x | 0.78x | 0.57x | 25.83M vs 26.11M |

(0.125 / 0.5 is within 3% of these.) Prefill is unchanged: dense in the rotated basis plus a per-token rotation.
Memory: KV bytes per token equal dense; the pool quota differs by at most 1.6% (Loki's decode scratch -- `H x B x S`
fp32 scores, selection bytes and index lists, ~2-3 GB at 64 requests x 256K -- lives outside the KV pool); peak GPU
memory unchanged.

## 5. Accuracy (first-integration grid: 3 seeds, 256K context, card sampling; vs the dense 256K baselines; 2026-09-25, history)

Table 1 supersedes this section. It reports `loki_k25_d25` on six benchmarks (GPQA-Diamond, AIME25, LCB v6,
Terminal-Bench 2.1, SWE-bench Verified, RULER) as mean ± SD over seeds, on the dense bf16 reference's engine (an
internal commit, not published; `doc/JetQSparse_results.md` section 6) and against the same dense bf16 reference as
every other row. The table below is the first integration's grid against the dense runs of that time, with the ±2 SE
marks then in use.

Served exactly like the other sparse methods (4 x TP1 replicas per node, one node per (model, benchmark, seed); KV
manager V2, 32-token pages, chunked prefill at 8,192 tokens); 48 jobs submitted at once (19:30 -> 01:16 on 09-25).
Mean ± std, change vs dense, `*` = outside ±2 SE:

| Model | GPQA-Diamond | LiveCodeBench v6 | AIME25 | RULER (32k / 128k / 256k) |
|---|---|---|---|---|
| Qwen3.8-27B | 89.23 ± 0.77, -1.18* | 87.52 ± 1.09, -0.44 | 98.33 ± 0.55, -0.28 | 92.46 ± 0.98 (90.1 / 94.8 / 92.5), +0.08 |
| Qwen3.6-35B-A3B | 83.67 ± 0.77, -0.34 | 77.90 ± 0.89, -1.76 | 91.67 ± 0.21, -0.14 | 96.57 ± 0.06 (97.0 / 96.4 / 96.3), +0.04 |
| Nemotron 3 Nano | 72.73 ± 2.02, -1.35 | 68.58 ± 0.99, -0.15 | 88.40 ± 0.84, +0.07 | 94.10 ± 0.70 (95.6 / 93.8 / 92.8), -0.11 |
| Nemotron 3.5 Lightning | 74.92 ± 0.29, -2.36* | 80.03 ± 1.65, +0.29 | 87.64 ± 1.03, -0.49 | 96.18 ± 0.13 (97.2 / 96.3 / 95.0), +0.03 |

- RULER equals dense on every model and length: its answers are <= 128 generated tokens after a dense prefill.
- Reasoning: no runaway generation (capped answers <= 1.5% on GPQA / AIME25; generation length -1% to +10%); the two
  losses outside 2 SE are on GPQA (Lightning -2.4, Qwen3.8 -1.2) and are on finished answers. Qwen3.6 LCB -1.8 (within
  2 SE) comes with more capped repetition loops (16.7% vs 12.0%, the model's own failure mode at T 0.6; SparQ 19%,
  TriAttention 19%, Quest 46%).
- At every step each query head attends to a quarter of the context chosen by 64 (Qwens) / 32 (Nemotrons) principal
  components; on the live caches that keeps ~90% of the exact attention mass (section 3.2).

## 6. Usage

```yaml
sparse_attention_config:
  algorithm: loki
  calibration_file: /path/to/<model>/loki_pca_selected.pt
  top_k_fraction: 0.25        # k_f
  reduced_dim_fraction: 0.25  # d_f
  # gqa_selection: per_head   # default (the paper); sum_prob / max_prob = labelled deviations
kv_cache_config:
  use_kv_cache_manager_v2: true
  tokens_per_block: 32
```

Environment variables:

| variable | effect |
|---|---|
| `LOKI_CHECK=1` | eager float64 comparison on the live cache; `LOKI_CHECK_STEPS`, `LOKI_CHECK_EVERY`, `LOKI_CHECK_MIN_LEN` set its sampling |
| `LOKI_CHECK_ALT=<other pca file>` | also scores the same query / keys under another transform |
| `LOKI_ATTN` | `list` (default), `union` or `gather`: the attention path, same result (2.1) |
| `LOKI_MIXED_DECODE=0` | serve mixed prefill + decode batches dense |
| `LOKI_CALIB_DIR` | calibration probes (2.2) |
