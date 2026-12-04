# Quest — query-aware KV-cache page sparsity for decode

Status (2026-10-03): Quest is one of the four baselines of Table 1 (`doc/JetQSparse_results.md`; reproduction:
[`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md)). The code in this tree is the code the Table 1 rows ran. The measurements of 2.3 date
from the first integration (2026-09-22, GB200) and predate the current scoring and top-k kernels; 2.5 has the numbers
on the Table 1 engine.

**Operating point in Table 1** (`quest_b2048`): `token_budget: 2048`, every other field at its default
(`logical_page_size: 16`, `physical_block_size: 32`, `group_reduction: max`, `selection_convention: kernel`,
`dense_attention_layers: 2`). Served with KV-cache manager V2, 32-token pages, block reuse off, chunked prefill at
8,192 tokens, max_seq_len 262,144, as 4 x TP1 replicas per GB300 node.

History (2026-09-22): implemented, engine-integrated on the PyTorch backend, validated for
fidelity, and measured for throughput, VRAM and accuracy on Qwen3.6-35B-A3B,
NVIDIA-Nemotron-3-Nano-30B-A3B and NVIDIA-Nemotron-3.5-Lightning-30B-A3B on GB200 (sm_100).
Sections: (1) the method, (2) how to use it and what it measures, (3) how it is implemented,
what to watch out for, and what is left to do.

---

## 1. The method

Quest (Tang et al., *Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference*,
ICML 2024, arXiv 2406.10774) reduces decode-time attention cost by attending only to the KV
pages that matter for the current query, chosen per query and per step.

**Metadata.** The KV cache is divided into logical pages of `logical_page_size` tokens (16, the
paper's value). For every page and KV head the element-wise minimum and maximum of the keys in
the page are kept: two `head_dim` vectors per page, 1/16 of the K bytes at page 16.

**Scoring (the bound).** For a query `q`, a page's score is
`score(page) = Σ_d max(q_d · min_d, q_d · max_d)`,
an upper bound on `q · k` for every key `k` in the page. It is cheap (one pass over the metadata,
1/16 of the KV bytes) and never underestimates a page's best key, so a page with a high-scoring
key cannot be missed by the bound.

**Selection.** The pages with the highest scores are kept up to a token budget
(`token_budget`, e.g. 2048 tokens = 128 pages of 16); the current page is always kept
(the *kernel* convention in upstream's CUDA path; upstream's evaluation path instead forces
nothing and floors at 3 pages — both are exposed as `selection_convention`). The paper leaves
the first two attention layers dense (`dense_attention_layers`).

**Attention.** Standard attention over the selected pages only. The cost of that attention is
constant in context length (it depends on the budget), while the scan over the metadata grows
with context at 1/16 of the dense bytes.

**What this integration adds beyond the paper** (documented as third-party choices, not
upstream behaviour):
- *GQA.* Upstream is MHA-only. With several query heads per KV head, per-query-head page scores
  are reduced to one score per KV head (`group_reduction`: `max` is the default and matches
  our own selector; `sum`, `mean_query`, `per_q_head` exist for comparison).
- *Two page granularities.* Scoring uses 16-token logical pages; fetching uses the engine's
  32-token physical blocks (`physical_block_size`, which must equal
  `kv_cache_config.tokens_per_block`). A physical block scores as the max over its two logical
  pages (LServe-style hierarchical paging), so `token_budget=2048` selects 64 blocks of 32.
- *Hybrid models.* Nemotron-H models carry KV on 6 of 52 layers (the rest are Mamba mixers);
  the dense-layer rule is applied over the attention layers (5 and 12 stay dense on the
  Nemotrons; 3 and 7 on Qwen3.6), not over the leading decoder layers.

---

## 2. How to use it

### 2.1 Configuration

Quest is a `sparse_attention_config` of the PyTorch backend. It requires the KV-cache manager
V2 (the min/max side buffer is registered through it), 32-token pages (the only size with
trtllm-gen dense kernels on sm_100, see 3.6), block reuse off, and a BF16/FP16 KV cache.

YAML (`--extra_llm_api_options` for `trtllm-serve` / `trtllm-bench`):
```yaml
kv_cache_config:
  use_kv_cache_manager_v2: true
  tokens_per_block: 32
  enable_block_reuse: false
sparse_attention_config:
  algorithm: quest
  token_budget: 2048          # tokens attended per (sequence, KV head), current block included
  logical_page_size: 16       # scoring granularity (paper: 16)
  physical_block_size: 32     # fetch granularity; must equal tokens_per_block
  group_reduction: max        # GQA reduction of per-query-head scores
  selection_convention: kernel   # force-keep the current block (upstream kernel path)
  dense_attention_layers: 2   # leading ATTENTION layers left dense
```

Python:
```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig
llm = LLM(model=..., tensor_parallel_size=8, enable_attention_dp=True, gpus_per_node=4,
          attn_backend="TRTLLM",
          kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.85,
                                        use_kv_cache_manager_v2=True, tokens_per_block=32,
                                        enable_block_reuse=False),
          sparse_attention_config={"algorithm": "quest", "token_budget": 2048,
                                   "logical_page_size": 16, "physical_block_size": 32,
                                   "group_reduction": "max", "selection_convention": "kernel",
                                   "dense_attention_layers": 2},
          cuda_graph_config=CudaGraphConfig(enable_padding=True),
          enable_chunked_prefill=True, trust_remote_code=True)
```

When a scheduler launches the process, the LLM API must run through `trtllm-llmapi-launch` (it
spawns MPI ranks and otherwise hangs ~25 min before `MPI_ERR_SPAWN`).

`min_seq_len_for_sparse` (default 0) makes the eager VANILLA backend serve sequences at or
below that length dense; the fused path does not read it — a sequence whose context fits the
budget selects every block anyway, which reproduces dense output token for token (that is the
correctness control, see 3.5).

### 2.2 Supported models and configurations

| model | attention layers (KV) | per-rank shape under attention-DP | status |
|---|---|---|---|
| Qwen3.8-27B (gated delta net + attention, dense FFN) | 16 of 64 (3, 7, …, 63), 4 KV heads × D256; dense layers 3 and 7 | 24 q / 4 kv / D256 (TP1) | Table 1 (GB300) |
| Qwen3.6-35B-A3B (Qwen3-Next: QK-norm + RoPE + output gate) | 10 of 40, 2 KV heads × D256 | 16 q / 2 kv / D256 | measured (2.3); Table 1 |
| NVIDIA-Nemotron-3-Nano-30B-A3B (Nemotron-H hybrid, no RoPE) | 6 of 52 (5,12,19,26,33,42), 2 KV heads × D128 | 32 q / 2 kv / D128 | measured (2.3); Table 1 |
| NVIDIA-Nemotron-3.5-Lightning-30B-A3B (same geometry) | 6 of 52 | 32 q / 2 kv / D128 | measured (2.3, without accuracy); Table 1 (its accuracy) |
| Qwen3-1.7B (dense, used as the correctness model) | 28 | 16 q / 8 kv / D128 | controls only |

Requirements: PyTorch backend, TRTLLM attention backend (the hooks sit on
`TrtllmAttention`), TP with or without attention-DP (the side buffer sizes itself from the
manager's per-layer KV-head count, which under attention-DP is the full head set), CUDA graphs
on or off. Hybrid Mamba models go through `QuestMambaHybridCacheManagerV2`; pure-attention
models through `QuestKVCacheManagerV2`. Any model whose attention layers can be identified from
its config (`hybrid_override_pattern`, `layer_types` / `layers_block_type`,
`full_attention_interval`, or all layers) is accepted; the VANILLA backend cannot run the
hybrid models at all (an upstream defect: `vanilla.py` "Writing new KV into an evicted/invalid
page"), so the eager accuracy path exists only for dense models.

### 2.3 What was measured (2026-09-22, history)

These measurements come from the first integration: GB200, TP8 + attention-DP, the original scoring kernel and
`torch.topk`, and mixed prefill + decode batches served dense. They are superseded:

- the scan's cost by the current kernels (3.1, 3.7 item 1) and by 2.5;
- the RULER figures, which are upper bounds (3.2b);
- the accuracy table, by Table 1 (all four models, six benchmarks, three seeds).

All engine numbers below are against a dense arm that differs only by the absent
`sparse_attention_config`: TP8 + attention-DP per replica (EP8 Nemotrons, EP1 Qwen3.6), KV
manager V2, 32-token pages, free fraction 0.85, `max_batch_size 64`, `max_num_tokens 32768`,
CUDA graphs with padding, chunked prefill. Under attention-DP the per-rank batch is
`concurrency / 8`; that, not the concurrency, is what the attention kernels see.

**Pure-decode step time** (executor-timed last-prefilled request, N = 1024 tokens; 108 cells +
repeats; `dense / quest2048` ms, ratio):

| model | 32K × 16 req/rank | 128K × 8 req/rank | 128K × 16 req/rank | 128K × 32 req/rank |
|---|---|---|---|---|
| Qwen3.6 | 8.62 / 8.51 (1.01×) | 9.08 / 8.40 (1.08×) | 12.76 / 11.02 (**1.15×**, CV < 0.3%) | 18.76 / 14.89 (**1.26×**) |
| Nemotron-3-Nano | 4.52 / 4.81 (0.94×) | 4.74 / 4.99 (0.95×) | 5.74 / 6.08 (0.95×, CV ≤ 1.3%) | 7.75 / 8.03 (0.97×) |
| Nemotron-3.5-Lightning | 4.40 / 4.66 (0.94×) | 4.74 / 4.97 (0.95×) | 5.77 / 6.06 (0.95×) | 7.82 / 8.08 (0.97×) |

At ≤ 8 requests per rank every cell is 1.0× within the host jitter on every model: the
iteration is bound by a 6–7 ms (Qwen3.6) / 3.5–4 ms (Nemotron) floor of MoE weight reads and
the executor loop, under which attention hides (Qwen3.6 dense grows only 6.86 → 7.23 ms from
32K to 128K at 4 req/rank although its KV bytes quadruple). Budgets 1024 / 2048 / 4096 are
indistinguishable at every one of the 108 cells.

**Where Quest's time goes** (torch-profiler window of one decode iteration at 128K × 16
req/rank): Qwen3.6 dense FMHA 5.77 ms (43 GB of KV at 7.4 TB/s, 43% of kernel time); Quest
replaces the 8 sparse layers' 4.62 ms with 2.84 ms, of which the scan kernel
`_quest_score_kernel` is **2.36 ms (91%)**, the sparse decode 0.17, top-k 0.25, refresh + store
0.06. Nemotron-Nano: FMHA 1.80 ms; Quest chain 1.39 ms on 4 layers vs the 1.20 ms it replaces
(scan 1.17 ms, 93%). The scan takes the same ~292 µs per layer at D128 (134 MB) and D256
(268 MB): its cost is per page visit, not per byte — 0.46 / 0.91 TB/s, 16× / 8× below the FMHA
it displaces. At the FMHA's bandwidth the same cells would be ~1.19× (Nano) / ~1.42× (Qwen3.6).

**End-to-end throughput** (trtllm-bench, ROUNDS = 2, `quest2048 / dense` output tok/s):

| model | OSL 1024, 32K c32/c64/c128 | OSL 1024, 128K c32/c64/c128 | OSL 8192, 32K | OSL 8192, 128K |
|---|---|---|---|---|
| Qwen3.6 | 0.98 / 1.02 / 0.97 | 1.01 / 1.04 / 1.04 | 0.96 / 0.98 / 1.01 | 0.99 / 1.06 / **1.09** |
| Nemotron-Nano | 0.99 / 0.97 / 0.97 | 0.99 / 0.99 / 1.01 | 0.95 / 0.94 / 0.95 | 0.94 / 0.96 / 0.99 |
| Lightning | 0.96 / 0.96 / 0.98 | 0.99 / 1.00 / 1.01 | 0.94 / 0.94 / 0.96 | 0.95 / 0.95 / 0.97 |

At 32:1 / 128:1 the wall clock is prefill by construction (chunked prefill co-schedules a 32K
chunk with almost every decode token, and those mixed iterations are served dense, see 3.6);
at 4:1 / 16:1 the decode-phase verdict shows through, diluted by the prefill rounds.

**KV-token capacity at fixed VRAM**: 0.95× (Qwen3.6) / 0.96× (Nemotrons). The side buffer adds
1/16 of K+V on the sparse layers (8 of 10, 4 of 6); Quest keeps the full KV, so it never saves
memory. Peak VRAM is fraction-governed and identical on both arms.

**Kernel-level** (self-attention harness, CUDA-graph replay, B = 32, budget 1024, block 32
against dense at its best page): Qwen3.6-TP8 128K 3.95×, Nemotron-TP8 1.38×, Llama-2-7B-MHA
3.61×; the scan is 81–93% of the graphed step at 128K. Never quote the eager bracket: ~200 µs of
launch overhead per step made every TP8 cell look like a loss.

**Accuracy** (3 seeds, pass@1 %, one-sided band = 2.132 × pooled across-seed SE; dense
baselines from the V1-served 3-seed evaluation; a dense V2 control with the same serving as
the Quest arms reproduces them: Qwen3.6 GPQA 84.68, RULER 96.52; Nano GPQA 74.75, RULER 95.55):

| model / budget | GPQA-Diamond | LiveCodeBench | RULER | LCB cap-hit rate |
|---|---|---|---|---|
| Qwen3.6 dense | 83.50 ± 1.21 | 80.84 ± 0.76 | 96.60 ± 0.12 | 8.4% |
| Qwen3.6 1024 | 80.47 (−3.0, fail by 0.01) | 37.67 (−43.2, **fail**) | 94.56 (−2.0, fail) | 26.4% |
| Qwen3.6 2048 | 81.99 (−1.5, pass) | 60.72 (−20.1, **fail**) | 96.17 (−0.4, pass) | 31.9% |
| Qwen3.6 4096 | 83.33 (−0.2, pass) | 75.92 (−4.9, fail) | 96.59 (0.0, pass) | 17.1% |
| Nano dense | 73.91 ± 1.50 | 68.80 ± 0.32 | 94.78 ± 0.40 | 0.0% |
| Nano 1024 | 70.37 (−3.5, pass by 0.01) | 64.46 (−4.3, fail) | 93.70 (−1.1, pass) | 0.6% |
| Nano 2048 | 71.89 (−2.0, pass) | 67.91 (−0.9, pass) | 94.36 (−0.4, pass) | 0.4% |
| Nano 4096, Lightning ×4 | not run here: the exhaustive sweep is deferred to a larger cluster | | | |

On Qwen3.6 the LCB loss is **termination**: capped rows score 0, and accuracy conditional on
finishing is 0.89 (2048) / 0.92 (4096) against 0.88 dense; a 2048-token budget over a
10–50K-token reasoning trace keeps 5–10% of the context and the model loses its stopping point.
At 1024 the finished answers degrade too (0.51). The Nemotrons show no runaway: Quest touches
4 of their 52 layers. Retrieval (RULER, 32K/128K prompts) tolerates budgets ≥ 2048.

This is Quest's behaviour, not the implementation's (3.5): the selection was checked against a
from-the-keys oracle deep into a generation at a binding budget and agreed exactly.

### 2.4 Reproducing

- **Table 1 rows** (accuracy on six benchmarks, three seeds): the serving configuration of `quest_b2048` is in
  [`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md) section 5.
- **Measurements of 2.3:** they came from tooling outside this repository, which is not released.
- **Unit tests:** `cd tests/unittest && python -m pytest _torch/attention/sparse/quest -q`. There are 203 tests: the 93
  of 3.5 plus 110 in `test_quest_fast_kernels.py`. All passed on 2026-09-28, on the merged tree. Run them with this
  checkout on `PYTHONPATH` (`export PYTHONPATH=$PWD` at its root, as in
  [`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md) section 1), so that this tree's engine, with
  its native build, is the one imported.

### 2.5 On the Table 1 engine (GB300, 2026-10-01)

Same code as this tree. TP1, CUDA graphs, real-text prompts (RULER's Gutenberg haystack). Each value is the mean of two
runs on different nodes; every Quest ratio agreed within +/-0.02x.

Decode TPOT, x the same job's dense bf16 (> 1 = faster):

| model | 32K x 32 | 128K x 16 | 1K -> 16K x 64 | 250K x 4 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B | 1.07 | 1.68 | 0.69 | 1.38 |
| Qwen3.6-35B-A3B | 0.97 | 1.32 | 0.81 | 1.15 |
| Nemotron 3 Nano | 0.96 | 1.07 | 0.86 | 1.00 |
| Nemotron 3.5 Lightning | 0.96 | 1.05 | 0.91 | 0.98 |

One sparse attention layer, CUDA-graph replay on random data, x FlashInfer's bf16 paged decode:

| geometry | 32K x 32 | 128K x 16 | 250K x 4 | 8.5K x 64 |
|---|---:|---:|---:|---:|
| Qwen3.8 (24 q / 4 kv / D256) | 4.95 | 7.46 | 4.83 | 2.04 |
| Qwen3.6 (16 / 2 / D256) | 4.21 | 5.52 | 3.15 | 1.89 |
| Nemotron (32 / 2 / D128) | 3.02 | 3.86 | 3.05 | 1.31 |

**Per layer vs end to end.** Per layer, Quest is the fastest single step of the methods measured on that engine at
32K-128K. End to end its gain is smaller, and the 1K -> 16K long generation is slower than dense. By design its first
two attention layers stay dense; the rest of the end-to-end step was not decomposed.

Quest keeps the full bf16 cache plus its page bounds, so it saves no KV memory. Accuracy: Table 1.

---

## 3. Implementation

### 3.1 Files

`tensorrt_llm/_torch/attention/backends/sparse/quest/` (~2,950 lines after the repo's
formatter; tests ~1,450):

| file | role |
|---|---|
| `params.py` | `QuestParams` (dataclass form of the config) and `attention_layer_ids_from_config` (which layers carry KV: Nemotron-H `hybrid_override_pattern`, Qwen3-Next `layer_types`, `full_attention_interval`, else all) |
| `constants.py` | the side-buffer `DataRole("quest_meta")`, role indices, allowed KV dtypes |
| `kernels.py` | Triton: `_quest_meta_kernel` (min/max bounds for the pages intersecting a per-request token range — one kernel for the initial build and the per-step refresh); the scorer, i.e. the bound over every valid block for every query with the GQA reduction and the forced current block: `_quest_score_dot_kernel` (default since 2026-09-27, tensor-core tiles, memory-bound on the metadata; `QUEST_SCORE_IMPL=classic` selects `_quest_score_kernel`, kept as the cross-check); `quest_select_blocks`, the top-k: `_quest_topk_kernel`, one bisection program per (KV head, query) row (default for power-of-two k >= 16 on fp32 scores; `QUEST_TOPK_IMPL=torch` = `torch.topk`, the same set except at exact score ties); plus torch references |
| `selector.py` | the eager selector (the accuracy backend): upstream-faithful page selection, both conventions |
| `cache_manager.py` | `QuestMetaPoolMixin` + `QuestMambaHybridCacheManagerV2` / `QuestKVCacheManagerV2`: registers the side buffer through `_extra_buffers_per_layer`, builds slot-indexed views of it and of K/V (see 3.6) |
| `metadata.py` | `QuestAttentionMetadata(TrtllmAttentionMetadata)`: graph-stable buffers (unscaled block table, per-token request/position mapping, kv lengths, valid block counts, refresh ranges) refreshed in `prepare()` |
| `module.py` | `QuestHooks`: the per-layer sparse decode path (3.2), the dense-served bound refresh in `project_output`, the env-gated diagnostics |
| `backend.py` | `QuestTrtllmAttention` (fused, `Metadata = QuestAttentionMetadata`) and `QuestVanillaAttention` (eager accuracy backend) |
| `diagnostics.py` | selector-quality records (mass retained, oracle recall) for the accuracy study |

Shared files touched (all additive, reachable only with `algorithm: quest`):
`llmapi/llm_args.py` (`QuestSparseAttentionConfig`, dense-layer derivation from the pretrained
config), `sparse/registry.py` (manager and backend dispatch), `sparse/hooks.py` (hook
registration), `pyexecutor/_util.py` (hybrid-manager route: V2 + `QuestMambaHybridCacheManagerV2`,
kwargs on both the Nemotron and Qwen3 branches), `fmha/flashinfer_trtllm_gen.py` (Quest exempt
from the sparse-config demotion, 3.6), `sparse/minimax_m3/kernels/triton_sparse_decode.py`
(page size taken from the cache instead of a pinned 128).

### 3.2 One decode step on a sparse layer (`QuestHooks.forward`)

Runs when the batch is decode-only (`num_contexts == 0`, one token per sequence), the layer is
not a dense layer, and the side buffer exists. A batch that also carries prefill rows goes to
`QuestHooks._forward_mixed` (3.2b); anything else (prefill-only, spec-decode rows) returns `None`
and the dense backend serves the step.

1. `split_qkv`, reshape to `[tokens, heads, D]`. RoPE / QK-norm (Qwen3-Next) have already been
   applied by the model; the hook sees post-RoPE q/k on both families (Nemotron-H has no RoPE).
2. **Store** this step's K/V into the paged cache (`triton_qsa_paged_kv_store`) through
   slot-indexed views of the V2 pool — the dense backend is not running for this layer.
3. **Refresh** the bounds of the pages written this step (`_quest_meta_kernel` over
   `[kv_len − new_tokens, kv_len)`; 8–16 µs of device time).
4. **Score** every valid block from the metadata (`_quest_score_dot_kernel`, GQA reduction, current
   block forced) and **select** the top `token_budget / physical_block_size` blocks per KV head
   (`_quest_topk_kernel`; 64 blocks of 32 at budget 2048).
5. **Attend** over the selection with `minimax_m3_sparse_attn_decode` (block-sparse paged decode,
   page size 32), scale `1 / (q_scaling · √D)`.
6. Apply the output gate (Qwen3-Next) and return. The output projection runs as usual;
   only the bound refresh in `project_output` is skipped after a sparse step. When a step was
   served dense instead, `project_output` refreshes the bounds of everything the dense
   backend wrote (this also covers prefill).

Everything in 2–6 is captured into the CUDA graph; per-step host work is `prepare()` only
(two Triton launches, a handful of element-wise ops, no device sync).

### 3.2b A mixed prefill + decode batch (`QuestHooks._forward_mixed`, added 2026-09-23)

Under in-flight batching a decode token is usually produced in an iteration that also prefills
another request's chunk. Serving those batches whole-dense (the original behaviour, 3.6 item 5)
made most decode steps of long-prompt workloads dense. Now:

1. the regular backend (`attention._attn_impl`) runs the WHOLE batch: it stores every row's K/V and
   computes the context rows exactly as before (Quest is prefill-dense);
2. the bounds of every page written this step are refreshed (`_quest_meta_kernel` over each
   request's `[kv_len - new_tokens, kv_len)`, the context chunks included);
3. the decode rows (the last `num_seqs - num_contexts` rows, one per generation request) are scored,
   selected and attended exactly as in 3.2 steps 4-5, and overwrite their dense rows;
4. the output gate is applied and the result returned (no second refresh in `project_output`).

Mixed batches are never CUDA-graph captured, so this runs eagerly; its cost is one extra sparse
decode over the generation rows. It is skipped (whole batch dense, as before) for spec-decode rows,
the backend's torch.compile / breakable-graph custom op, and quantized attention outputs.
`QUEST_MIXED_DECODE=0` restores the old behaviour. `QUEST_CHECK` covers these rows too (its lines
carry `batch=mixed`). Verified on the four study models (Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron-3
Nano / 3.5 Lightning): the control (budget >= context) stays at the dense output, and the eager
check shows kernel-vs-exact-attention-over-selection errors at bf16 level, selection identical to
the from-the-keys oracle, page tables identical to the manager's.

Consequence for accuracy: with every decode step sparse, RULER at budget 2048 loses clearly more than 2.3 shows
(those runs decoded most answer tokens dense). Study runs, 3 seeds, 256K context, 32K+128K+256K: Nemotron-3-Nano
89.96 vs 94.21 dense, Lightning 94.02 vs 96.15, Qwen3.6 88.55 vs 96.54, worst on `niah_multikey_3` and growing
with length. A/B on Nano `niah_multikey_3` at 128K (50 prompts): dense 100, Quest with mixed rows dense (old) 98,
Quest with mixed rows sparse 68, Quest with one request at a time (original decode-only path only) 66 -- the loss
is the method's, and the old behaviour hid it.

### 3.3 The side buffer

Registered per local sparse layer as `BufferConfig(role=QUEST_META_ROLE, size=hkv·2·lpb·D·elem)`
through `_extra_buffers_per_layer(tokens_per_block)`, so it is allocated, paged and mapped
alongside K/V (`get_disagg_role_mapper_kinds` marks it INDEXED). Page layout
`[hkv, 2 (min, max), logical_pages_per_block, D]` in the KV dtype. It follows the block table
of the K pages exactly, so no separate bookkeeping exists. Cost: 1/16 of K+V per sparse layer.
Geometry (KV heads, head_dim per layer) is read from the base manager, never recomputed from
TP: under attention-DP every rank holds the full head set.

### 3.4 Where it plugs in

Same three sites as QSA: the registry returns `QuestMambaHybridCacheManagerV2` (hybrid, V2
required) / `QuestKVCacheManagerV2` (V2) / plain `KVCacheManager` (V1, eager only);
`_util.py` routes hybrid models with `qsa` or `quest` to the V2 sparse manager and passes the
sparse and pretrained configs on both hybrid branches; `registry.get_trtllm_sparse_attn_attention_backend`
returns `QuestTrtllmAttention`. Two bisect knobs remain for debugging
(`QUEST_BISECT_PLAIN_MANAGER=1`, `QUEST_BISECT_PLAIN_BACKEND=1` swap in the plain classes).

### 3.5 Tests and diagnostics — what is verified

- 203 unit tests (`tests/unittest/_torch/attention/sparse/quest/`; 203 passed on 2026-09-28).
  `test_quest_fast_kernels.py` (110) checks:
  - the dot scorer against the classic kernel and torch (head dim 128 / 256; groups 1 / 6 / 8 / 16; three page
    geometries; max / sum reduction; with and without the forced block);
  - the Triton top-k against `torch.topk`, ties included;
  - their CUDA-graph capture.

  The other 93 check that the selector reproduces
  upstream's own `local_heavy_hitter_mask` bit-identically (eval convention); Triton build /
  per-step refresh vs the torch loop (exactly the touched pages, graph-capturable); the sparse
  decode kernel at native page sizes; the scorer at 32-token blocks; the config → params
  derivation; the wiring (attention-layer ids for both families, manager geometry and refusals,
  registry classes); and a regression test that the K/V views are slot-indexed in a coalesced
  pool.
- Engine controls: budget ≥ context is token-identical to dense on Qwen3-1.7B (48/48 tokens)
  and Nemotron-Nano (14/14), CUDA graphs on; a tight budget diverges (the negative control that
  proves the sparse path engages).
- `QUEST_CHECK=1` (eager only; it syncs) compares, on request 0 of every checked sparse step,
  the stored K row, the kernel output against exact attention over the whole cache and over
  the selected blocks, the block table against the manager's own page ids, and — the
  **selection oracle** — the kernel's top-k against a recomputation of the bound from the true
  keys (per-page min/max, GQA reduction, forced current block). `QUEST_CHECK_EVERY=N` samples
  every N-th step so late generation is covered. Result on Qwen3-1.7B at budget 2048 over a
  9.3K-token prompt + 3,000 generated tokens: 1,222 checks, exact agreement at every one, no
  oracle-selected block skipped, zero recently written blocks missed, kernel attention within
  0.46% of exact attention over the selection.
- Environment variables (none is needed to serve Quest):

  | variable | effect |
  |---|---|
  | `QUEST_SCORE_IMPL` | `dot` (default) or `classic`: the scoring kernel |
  | `QUEST_SCORE_TB`, `QUEST_SCORE_CB`, `QUEST_SCORE_WARPS`, `QUEST_SCORE_STAGES` | tiling of the dot scorer; the defaults are the measured best |
  | `QUEST_TOPK_IMPL` | `triton` (default) or `torch`: the top-k |
  | `QUEST_MIXED_DECODE` | `0`: serve mixed prefill + decode batches dense, the pre-3.2b behaviour |
  | `QUEST_CHECK`, `QUEST_CHECK_STEPS`, `QUEST_CHECK_EVERY` | the eager checks above |
  | `QUEST_CHECK_FAST` | `1`: every check also compares the dot / Triton kernels' selection with the classic kernels' |
  | `QUEST_RECALL_DUMP=<file>` | append selector-quality records (mass retained, oracle recall; `diagnostics.py`) |
  | `QUEST_BISECT_PLAIN_MANAGER`, `QUEST_BISECT_PLAIN_BACKEND` | debugging (3.4) |

### 3.6 Things to watch out for (each one cost a debugging round)

1. **`KVCacheManagerV2.get_buffers()` is not slot-indexed in a coalesced pool.** V2 coalesces all
   layers of a group into one slot (`conv.scale = 2 × layers`, `layer_offset = 2l`); indexing its
   rows by raw slot id reads other slots' pages *self-consistently* (own stores read back, the
   kernel matches exact attention on the same wrong pages, the block table matches the oracle)
   while the prompt region is all zeros. `get_quest_kv_views` builds `[num_slots, scale, hkv,
   tpb, D]` views like `get_index_k_buffer`; a regression test covers it.
2. **Any non-skip_softmax sparse config demoted every attention layer to the NVRTC-compiled
   `FallbackFmha`** (`fmha/flashinfer_trtllm_gen.py`), so the Quest arm's dense layers ran a
   different kernel than the dense arm (and needed nvJitLink ≥ 13.4: pip's
   `nvidia-nvjitlink 13.3.33` shadowed the env; 13.4.92 installed). Quest is exempted; compare
   backends, not configs.
3. **`tokens_per_block = 128` has no trtllm-gen kernel on sm_100** ("Trtllm-gen kernels not
   found… Fall back to unfused MHA", a 3.4 TB workspace, OOM). 32 is the only fast page;
   `physical_block_size` must match it, and the MiniMax sparse decode kernel now takes its page
   size from the cache.
4. **Attention-DP puts the full head set on every rank**; sizing the side buffer as
   `ceil(kv_heads / tp)` gave one head and an rc=137 on the first engine cell. Read the
   manager's per-layer head count.
5. **Mixed prefill + decode batches used to be served dense** (fixed 2026-09-23, 3.2b; the text
   below describes the old behaviour and why it mattered). The hook required a decode-only
   batch. With chunked prefill at ISL:OSL 32:1 / 128:1 most decode tokens are produced inside
   an iteration that also runs another request's 32K chunk, so end-to-end throughput is flat
   and RULER-style workloads (long prompts, ~100-token answers) get a sizeable share of their
   decode steps dense — their Quest accuracy numbers are upper bounds. Spec-decode rows
   (more than one token per sequence) also fall back to dense.
6. **The decode step is host-bound below ~16 requests per rank.** No attention sparsity can
   show there; per-rank batch under attention-DP is `concurrency / 8`.
7. **trtllm-bench `--streaming` starves the engine at long outputs** (OSL 8192 × conc 32: GPU
   utilisation median 0%, TPOT minima of 1 ms and per-request 984 tok/s that are client
   bursts): the streaming consumer's work grows with OSL². Drop `--streaming` for
   decode-heavy cells; always read the sampled utilisation before a report. Its average TPOT
   at 32:1 also blends prefill co-scheduling: the pure-decode step comes from the executor's
   per-request `first_token_time` / `last_token_time` of the last-prefilled request
   (`SamplingParams(return_perf_metrics=True)`), not from `LLM(return_perf_metrics=True)`,
   which synchronised every iteration in the first integration (GB200, TP8). On the Table 1
   engine that flag moved TPOT by at most 0.3% on Qwen3.8 and by up to 2-4% on Nano (single
   runs); it is what makes TTFT count from submission
   ([`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md) section 3).
8. **CUDA graphs bake buffer addresses**: every per-step value the captured kernels read lives
   in a `get_empty` buffer refreshed by `prepare()`. Triton specialises on integer arguments
   (`== 1`, `% 16 == 0`), so the first graph capture per batch size compiles several variants;
   they persist in the Triton cache (`~/.triton/cache`).
9. **Runaway generation at small budgets on long reasoning traces** is Quest's behaviour (2.3):
   decompose any accuracy delta by `finish_reason` (capped rows) before reading it.
10. **V2 logs no realised pool size** — KV-token capacity is derived from the per-rank device
    quota (identical on both arms; read the *last* "device quota set to" line, the first is the
    estimation pass) and each arm's bytes per token.
11. Refused at setup, with a message naming the reason: `physical_block_size ≠
    tokens_per_block`; a KV cache that is not BF16/FP16; a `group_reduction` other than
    `max` / `sum` on the fused path (the eager backend takes the rest); an attention module that
    fuses RoPE into the backend while carrying `pos_embd_params` (the hook needs the post-RoPE
    query); a hybrid manager without the full-attention layer mask; a non-V2 KV manager under
    the fused backend; expanded (non-identity) V2 page indices.

### 3.7 TODO / next steps

1. ~~**Rewrite the scan kernel for bandwidth**~~ (done 2026-09-27: `_quest_score_dot_kernel` and the Triton top-k,
   3.1). The classic `_quest_score_kernel` was 91–93% of Quest's own time, with its cost per page visit. On the Table 1
   engine one sparse layer's step is now 3.0–7.5x faster than FlashInfer's dense decode at 32K–250K contexts (2.5).
2. ~~Serve decode rows sparse inside mixed batches~~ (done 2026-09-23, 3.2b). Spec-decode rows remain dense. RULER was
   re-run with every decode step sparse: Table 1.
3. **Budget policy for reasoning models**: the loss at ≤ 4096 is termination on long chains of
   thought. Candidates: a budget that grows with the generated length, keeping the last N
   blocks (a local window) in addition to the top-k, or per-layer budgets; the selector-quality
   diagnostics in `diagnostics.py` and the selection oracle make these cheap to compare.
4. Fewer out-of-graph launches in `prepare()` (Quest adds 5 per iteration; ~1 ms of GPU idle
   at 16 req/rank).
5. Remove the `QUEST_BISECT_*` knobs once no longer needed; keep `QUEST_CHECK`.
6. Accuracy beyond the first integration's grid: budget 2048 on all four models and six benchmarks is in Table 1.
   Other budgets (e.g. 4096 on the Nemotrons) were not run on the Table 1 protocol.
