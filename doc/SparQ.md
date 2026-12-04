# SparQ Attention

SparQ Attention (Ribar, Chelombiev, Hudlass-Galley, Blake, Luschi, Orr; ICML 2024; arXiv 2312.04985v6) reduces
the data a decode step reads from the KV cache. For each KV head it:

1. picks the `r` largest components of `|q|` (summed over the GQA group) and scores every cached position with
   only those components: `s_hat = softmax(q[i1] . K[:, i1]^T / tau)`, `tau = sqrt(d_h * ||q[i1]||_1 / ||q||_1)`;
2. attends exactly to the top `k` positions of `s_hat` (summed over the group), the last `l` positions always
   included;
3. optionally mixes in the mean value vector: `y = alpha * y_topk + (1 - alpha) * v_bar`,
   `alpha = sum(s_hat[i2])` ("reallocation"; the paper omits it for GQA models).

Data read per head and step: `S r + 2 k d_h + 4 d_h` elements instead of `2 S d_h`. The whole KV cache stays in
memory (no eviction); SparQ saves bandwidth, not capacity. Prefill is dense: the method applies to generation.

Status (2026-10-03): SparQ is one of the four baselines of Table 1 (`doc/JetQSparse_results.md`; reproduction:
[`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md)). The code in this tree is the code the Table 1 rows ran. Sections 4 and 5 are dated
measurements of the first integration (2026-09-24); 4.1 has the speed on the Table 1 engine.

**Operating point in Table 1** (`sparq_c8`): `compression_ratio: 8`, every other field at its default (`sum_prob`
GQA rule, `local_fraction: 0.25`, `min_top_k: 128`, reallocation off for these GQA models, keys stored twice). On the
study models: `r` = 32 of 256 components on the Qwens and 16 of 128 on the Nemotrons; `k = max(128, round(S / 16))`.
Served with KV-cache manager V2, 32-token pages, block reuse off, chunked prefill at 8,192 tokens, max_seq_len
262,144, as 4 x TP1 replicas per GB300 node.

- Algorithm: `tensorrt_llm/_torch/attention/backends/sparse/sparq/` (params, reference, kernels, cache manager,
  metadata, backend, module hooks).
- Config: `sparse_attention_config: {algorithm: sparq, ...}` (`SparQSparseAttentionConfig` in `llmapi/llm_args.py`).
- Tests: `tests/unittest/_torch/attention/sparse/sparq/` (kernels vs reference, reference vs the three published
  implementations, config / registry wiring) and a model-geometry suite kept outside this repository (every kernel at
  the real geometry of Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron-3-Nano, Nemotron-3.5-Lightning).

## 1. Sources and where they disagree

Three published implementations exist; they differ in ways that change results, so each choice is explicit.

| | paper (text, Algorithm 1, App. B code) | llm-inference-research @ 2024-05-sparq (the paper's accuracy code) | sparq-gpt-fast @ f2eeb9d (the speed code) |
|---|---|---|---|
| GQA, step 1 | sum `|q|` over the group, one `i1` per KV head | same | none: K/V repeated to every query head, `i1` per query head |
| GQA, step 2 | sum the heads' approximate PROBABILITIES `s_hat` | sum the heads' approximate LOGITS | per query head |
| local window | last `l = k/4` positions forced (Algorithm 1, Table A1); App. B code has none | current token + `local_k` previous forced, `k + 1` positions | none |
| reallocation | on; "omitted for Llama 3 and Mistral" (all GQA models) | option (`reallocate_to_mean_value`) | on (running mean) |
| `r`, `k` | `r` in {8..64}, `k = 128`; long-context runs keep the ratio fixed | per experiment | ratio rule: `r = d_h / ratio`, `k = S / (2 ratio)` |
| K layout | stored twice (Sec. 5, App. E) | n/a (accuracy only) | stored twice by default |

This implementation's defaults (`SparQParams`):

| setting | default | follows |
|---|---|---|
| `compression_ratio` | 8 (`r = d_h / 8`, `k = round(S / 16)` per request and step) | paper headline 1/8, sparq-gpt-fast's ratio rule |
| `min_top_k` | 128 (`k >= 128`; sequences up to 128 tokens are exact) | paper recipe `k = 128` (Sec. 5.4) |
| `local_fraction` | 0.25 (`l = floor(k / 4)`, current token included) | paper Algorithm 1, Table A1 |
| `gqa_selection` | `sum_prob` | paper Sec. 4 + App. B code (`sum_logit` = the research code) |
| `reallocation` | `auto` = on for MHA, off for GQA | paper Sec. 4 ("omitted for Llama 3 and Mistral") |
| `k_layout` | `twice` | paper Sec. 5, sparq-gpt-fast default |
| dense layers | none | paper (SparQ on every layer) |

`k` depends on the request's current length `S` because a serving engine has no fixed sequence length:
gpt-fast evaluates its rule at its cache length, which equals the benchmark's sequence length. Re-evaluating
it per step keeps every step at the same compression ratio, which is also how the paper's sequence-length
experiment is set up (Sec. 5.3: `r = 32` fixed, `k` grown with `S`). At the operating point on the study
models: Qwens (`d_h = 256`) `r = 32`; Nemotrons (`d_h = 128`) `r = 16`; `k` = 128 up to 2K tokens, 2,048 at
32K, 8,192 at 128K, 16,384 at 256K.

## 2. Engine integration

Same structure as Quest (`doc/QUEST.md`): a module hook decides per step and per layer, a V2 cache manager
carries the side buffers, the metadata carries graph-stable page tables.

- **Side buffers** (`cache_manager.py`, role `sparq_aux`, one page per KV page, same life cycle as K/V):
  the page's keys again as `[num_kv_heads, head_dim, tokens_per_block]` (sequence-contiguous: step 1 reads
  `r` rows of 32 contiguous keys), plus float32 per-page value sums when reallocation is on. One role whose
  page size is never exactly a K page: KV manager V2 coalesces equal-sized buffers of a life cycle into one
  pool, and a key copy the size of a K page landed between the layers' K/V pages, which breaks the uniform
  layer stride the dense attention op addresses by (first engine smoke, 2026-09-24; a 128-byte tag is
  appended when there are no value sums). Cost: +50% KV bytes on the attention layers (keys twice), counted
  by the engine's KV sizer, so the token capacity at a fixed memory fraction drops by one third.
- **Maintenance** (`sparq_refresh_ranges`): after K/V of positions `[lo, kv_len)` are written -- a prefill
  chunk, a decode token, both in a mixed batch -- every page touched is rebuilt from the cache (key copy and
  value sum over the page's valid positions). Idempotent, so preemption, page reuse and chunked prefill need
  no special handling.
- **Decode-only batch** (`SparQHooks.forward`): store K/V, refresh, then `sparq_decode_attention`.
- **Mixed prefill + decode batch** (`_forward_mixed`): the regular backend serves the whole batch (prefill
  rows exact), the side buffers of every written page are rebuilt, the decode rows are recomputed with SparQ
  and overwrite their dense rows -- every generated token is SparQ-served whatever it is co-scheduled with
  (`SPARQ_MIXED_DECODE=0` turns this off).
- **Prefill-only batches, dense layers, speculative rows**: the regular backend; `project_output` rebuilds
  the side buffers of the pages it wrote.

### 2.1 The decode kernels (`kernels.py`)

Per decode row and KV head, all graph-capturable (grids depend on shapes only; lengths are read on device):

1. component selection, one Triton launch per step (`_sparq_prepare_kernel`, since 2026-09-27): the top `r` channels
   of `sum_group |q|` (ties to the lower channel, as `argsort(descending, stable)`), the selected query components,
   the coverage, and the per-head scale `sm_scale / sqrt(coverage)` (the paper's `1 / tau` when
   `sm_scale = d_h^-1/2`). The ten-op PyTorch version (`_sparq_prepare_query_torch`) remains as the tests' reference
   and serves the reallocation path, which needs the masked query;
2. `_sparq_score_kernel`: approximate logits for every cached position from the key copy (bf16 inputs,
   fp32 accumulation); pass 0 = per-head softmax statistics (for `sum_prob` and reallocation), pass 1 = the
   group score (`sum_prob`: `log2 sum_h s_hat_h`, the log-sum-exp of the heads' log-probabilities, monotone
   in the paper's sum and free of underflow; `sum_logit`: the sum of logits) with the local window forced;
3. exact per-row top-`k`: radix select over the order-preserving 32-bit image of the fp32 scores (histogram
   passes over 11 + 11 + 10 bits with `tl.histogram`, a one-program scan after each), then a count pass and an
   ordered compaction. `k` is a device-side function of each row's length, and every pass loops only over
   the row's own positions. Ties at the threshold go to the lower positions (the reference's rule). Since
   2026-09-27 each digit's scan runs in the prologue of the next pass, so the selection takes 6 launches instead of
   10 and is unchanged. A one-program-per-row form (`_SELECT_FUSED`) is kept off: it was 2-8x slower above 32K;
4. `_sparq_attn_kernel` + `_sparq_merge_kernel`: flash-decoding over the selected positions, gathering each
   key / value row through the block table; with reallocation the kernel re-scores the gathered keys for
   `alpha` and the merge mixes in `v_bar` (from the page sums, `_sparq_vmean_kernel`).

## 3. Verification

All on GB300 (sm_103), Triton 3.8, in the TensorRT-LLM 1.3.0rc27 container. The unit suite
(`tests/unittest/_torch/attention/sparse/sparq/`) has 77 tests: fidelity 41, kernels 25, params 11. All 77 passed on
2026-09-27 with the current kernels.

- **Reference vs the published code** (`test_sparq_fidelity.py`, 41 tests, float64): `reference.py` reproduces the
  paper's Appendix B code (`local = 0`, `sum_prob`, reallocation on) and the research code's `SparseQ` +
  `AnnAttention` (`k + 1` positions, `local_k + 1` forced, `sum_logit`, reallocation on and off; identical
  selected sets) to 1e-10, and sparq-gpt-fast's `sparq_attn` on MHA (where its per-head selection is the
  paper's); `SparQParams` reproduces gpt-fast's `get_r_k_for_compression_ratio` (half-way cases aside).
- **Kernels vs the reference** (`test_sparq_kernels.py`, 25 tests): side-buffer refresh (bit-exact key copy,
  value sums), the exact top-k (ties included, per-row `k` from both rules), and the whole decode step on
  Nemotron (32 q / 2 kv, d 128), Qwen3.8 (24 / 4, d 256), Qwen3.6 (16 / 2, d 256) and MHA geometries, for the
  paper configuration, `sum_logit`, reallocation, `k_layout="once"` and a fixed `k`: the component sets equal
  the reference's, >= 99.5% of selected positions agree (fp32 kernel scores vs float64 reference: only
  near-ties at the k-th score can swap; in practice 100%), and the output equals exact attention over the
  kernel's own selection to bf16 precision. Short sequences (`S <= 128`) equal dense attention. A CUDA graph
  captured once replays bit-identically to eager, also after the lengths change.
- **Model geometries** (the model-geometry suite kept outside this repository, 20 tests): the same
  checks at each model's config.json geometry; `r` = 32 / 16; no dense layers; all four models GQA, so no
  reallocation by default.
- **Engine, real cache state** (`SPARQ_CHECK=1`, eager): on every SparQ layer the engine's key copy equals the
  cache bit for bit, the component selection and the position selection equal the float64 reference computed
  from the true cache, and the output equals exact attention over the selection to bf16 precision.
  Smokes on all four models (eager runs): 2,318 checks, kv_len
  257-32,683, decode-only and mixed prefill+decode batches -- all of them exact in key copy, component selection
  and position selection; output vs exact attention over the selection within 0.6% of its largest value. With
  the eval's 8,192-token prefill chunks: 1,809 checks, key copy and
  component selection exact in all, position selection exact in all but one near-tie (Qwen3.8, one of 2,001
  positions of one KV head at 32K).

## 4. Kernel speed (per attention layer, CUDA-graph replay, GB300)

### 4.1 On the Table 1 engine (2026-10-01)

Same code as this tree. TP1, CUDA graphs, real-text prompts. Each value is the mean of two runs on different nodes,
every SparQ ratio within +/-0.01x.

Decode TPOT, x the same job's dense bf16 (> 1 = faster):

| model | 32K x 32 | 128K x 16 | 1K -> 16K x 64 | 250K x 4 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B | 1.13 | 1.77 | 1.02 | 1.09 |
| Qwen3.6-35B-A3B | 1.01 | 1.09 | 0.97 | 0.97 |
| Nemotron 3 Nano | 0.97 | 0.99 | 0.97 | 0.94 |
| Nemotron 3.5 Lightning | 0.97 | 0.97 | 0.93 | 0.94 |

One sparse attention layer (paper rule), CUDA-graph replay on random data, x FlashInfer's bf16 paged decode:

| geometry | 32K x 32 | 128K x 16 | 250K x 4 | 8.5K x 64 |
|---|---:|---:|---:|---:|
| Qwen3.8 (24 q / 4 kv / D256) | 1.42 | 1.59 | 1.34 | 1.16 |
| Qwen3.6 (16 / 2 / D256) | 1.05 | 1.22 | 1.01 | 0.88 |
| Nemotron (32 / 2 / D128) | 0.85 | 0.96 | 0.80 | 0.74 |

The sections below (4.2 and 5) are the first integration's measurements (2026-09-24).

### 4.2 First integration (2026-09-24)

A per-layer graph bench (not part of this repository): B requests
at length S, random bf16 K/V in 32-token pages behind a shuffled block table. "all positions" = SparQ's own kernels
with `k = S` (dense flash-decoding through the gather path); FlashInfer = its paged decode (tensor-core path), an
independent dense reference. The model's bytes (`S r + 2 k d_h` vs `2 S d_h` per KV head) are 1/8 of dense in
every cell.

| geometry | B | S | k | SparQ (paper) ms | SparQ sum_logit ms | all positions ms | FlashInfer dense ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.8 (24/4, d 256) | 1 | 32K | 2048 | 0.104 | 0.084 | 0.114 | 0.037 |
| | 8 | 128K | 8192 | 0.447 | 0.282 | 1.087 | 0.617 |
| | 8 | 256K | 16384 | 0.777 | 0.470 | 2.079 | 1.220 |
| | 32 | 32K | 2048 | 0.450 | 0.285 | 1.095 | 0.628 |
| | 32 | 128K | 8192 | 1.439 | 0.846 | 4.095 | 2.460 |
| | 32 | 256K | 16384 | 2.789 | 1.629 | 8.129 | 4.886 |
| Qwen3.6 (16/2, d 256) | 1 | 32K | 2048 | 0.104 | 0.084 | 0.096 | 0.025 |
| | 32 | 128K | 8192 | 0.894 | 0.472 | 2.013 | 1.243 |
| | 32 | 256K | 16384 | 1.666 | 0.846 | 3.932 | 2.462 |
| Nemotron-3 (32/2, d 128) | 1 | 32K | 2048 | 0.084 | 0.068 | 0.068 | 0.019 |
| | 32 | 128K | 8192 | 0.602 | 0.340 | 1.012 | 0.638 |
| | 32 | 256K | 16384 | 1.100 | 0.598 | 1.943 | 1.253 |

Reading: at long context and large batch the paper configuration is 1.5-1.8x faster than FlashInfer's dense
decode on the Qwens and 1.1x on the Nemotrons; `sum_logit` (one scoring pass instead of two) is 2-3x. Below
~32K x 8 SparQ is slower than dense: ~30 small kernels cost ~0.08 ms per layer whatever the size. The gap to the
8x byte reduction: `sum_prob` reads the `r` key components twice (softmax statistics, then scores); the fp32
scores are written once and read four times by the exact top-k; and the token-gather attention kernel moves
~4 TB/s against FlashInfer's ~7 TB/s on contiguous pages. The paper's own GPU microbenchmark (A100, B 64,
S 4096, r 32, k 128) reports 3.02x for its Triton kernels.

End to end (the single-GPU speed bench, the forerunner of `examples/jet_qsparse/bench.py`; TP1, KV manager V2,
32-token pages, CUDA graphs, free fraction 0.85; speed vs dense, > 1 = faster):

| model | TTFT 32K / 128K / 250K | TPOT 32K x 32 | TPOT 128K x 16 | long-gen 1K->16K x 64 | TPOT 250K x 4 | tokens in KV quota |
|---|---|---:|---:|---:|---:|---|
| Qwen3.8-27B | 1.01x / 1.01x / 1.01x | 1.10x | 1.71x (16.50 vs 28.18 ms) | 0.98x | 1.07x | 1.66M vs 2.52M |
| Qwen3.6-35B-A3B | 0.82x / 1.01x / 1.00x | 0.96x | 1.05x | 0.95x | 0.97x | 5.05M vs 7.50M |
| Nemotron-3-Nano | 1.02x / 1.06x / 1.08x | 0.98x | 0.94x | 0.86x | 0.88x | 17.37M vs 26.11M |
| Nemotron-3.5-Lightning | 1.03x / 1.02x / 1.02x | 0.97x | 0.98x | 0.87x | 0.91x | 17.37M vs 26.11M |

Prefill is unchanged (the side-buffer rebuild is one pass over the keys just written). Peak GPU memory is unchanged;
the key copy costs one third of the KV capacity. The gain follows how much of a decode step is attention: Qwen3.8
(16 attention layers, 4 KV heads x 256) gains 1.71x at 128K x 16; Qwen3.6 (10 layers, 2 KV heads) and the Nemotrons
(6 of 52 layers, 2 KV heads x 128) are at or below parity, where SparQ's fixed per-layer cost matches the
attention time it saves.

## 5. Accuracy on the study models (2026-09-24, history)

Table 1 supersedes this section. It reports `sparq_c8` on six benchmarks (GPQA-Diamond, AIME25, LCB v6,
Terminal-Bench 2.1, SWE-bench Verified, RULER) as mean ± SD over seeds, on the dense bf16 reference's engine (an
internal commit, not published; `doc/JetQSparse_results.md` section 6) and against the same dense bf16 reference as
every other row. The table below is the first integration's grid against the dense runs of that time, with the ±2 SE
marks then in use.

`sparse_attention_config: {algorithm: sparq, compression_ratio: 8}` on Qwen3.8-27B, Qwen3.6-35B-A3B,
Nemotron-3-Nano and Nemotron-3.5-Lightning, 256K context, each model card's sampling, 3 seeds (42/43/44), served
like the dense baselines (4 x TP1 replicas per GB300 node, KV manager V2, 32-token pages, chunked prefill at 8,192
tokens). Mean ± std, change vs dense, `*` = outside ±2 SE of the difference; RULER also per length (32K / 128K /
256K).

| Model | GPQA-Diamond | LiveCodeBench v6 | AIME25 | RULER (32k / 128k / 256k) |
|---|---|---|---|---|
| Qwen3.8-27B | 90.74 ± 0.29, +0.34 | 87.59 ± 1.13, -0.37 | 98.96 ± 0.21, +0.35 | 92.38 ± 0.98 (90.0 / 94.8 / 92.4), +0.00 |
| Qwen3.6-35B-A3B | 83.50 ± 1.17, -0.51 | 76.21 ± 1.14, -3.45* | 90.97 ± 0.43, -0.83* | 96.57 ± 0.07 (97.1 / 96.5 / 96.1), +0.03 |
| Nemotron 3 Nano | 72.73 ± 0.51, -1.35* | 67.47 ± 1.04, -1.25 | 86.94 ± 0.64, -1.39* | 92.71 ± 0.88 (94.5 / 92.5 / 91.1), -1.50* |
| Nemotron 3.5 Lightning | 77.44 ± 1.46, +0.17 | 77.17 ± 0.64, -2.57* | 87.08 ± 1.10, -1.04 | 96.09 ± 0.07 (97.1 / 96.2 / 95.0), -0.05 |

Within noise on 10 of 16 cells, every Qwen3.8 cell among them. Largest loss: Qwen3.6 LCB -3.45, where capped
answers (repetition loops at T 0.6) rise from 12% to 19%. The rest are small losses in finished answers (Nemotron-3-Nano
-1.3 to -1.5 on GPQA, AIME25 and RULER; Lightning LCB -2.6); generation lengths move by -2% to +7%.

## 6. Usage

```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  tokens_per_block: 32
sparse_attention_config:
  algorithm: sparq
  compression_ratio: 8        # r = head_dim / 8, k = max(128, S / 16), l = k / 4
  # gqa_selection: sum_logit  # the research code's GQA rule
  # reallocation: on          # step 3 (off for GQA models by default)
  # k_layout: once            # no key copy: no extra memory, slower step 1
```
