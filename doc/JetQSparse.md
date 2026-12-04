# Jet-QSparse

Jet-QSparse serves long-context decode attention from an NVFP4 KV cache. At every decode step the NVFP4 query scores
every cached key in NVFP4 (a dense scan over the cache), and the attention over values then reads only the 128-token
blocks that the scan selects. This document describes the final method as implemented in this tree:

- what it computes (section 1);
- how to configure it (2);
- how it sits in the engine (3) and its kernels (4);
- its calibration files (5) and how it was verified (6);
- its measured speed and memory (7);
- its diagnostics (8), the options outside the method (9) and its limits (10).

It was run on five models (the table below): the four study models on one GPU per engine and Qwen3.8-2.4T-A95B on
8-node copies with attention data parallelism (multi-GPU serving and its validation: 2.4 and 6).

Related documents:

- [`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md): the reproduction kit (the decode speed and
  KV-pool size of every Table 1 arm, the serving configuration of the accuracy rows, the calibration files).
- `doc/JetQSparse_results.md`: Table 1 and the final speed and memory tables.
- `doc/QUEST.md`, `doc/SparQ.md`, `doc/Loki.md`, `doc/TriAttention.md`: the four baselines of Table 1.

| | |
|---|---|
| Code | `tensorrt_llm/_torch/attention/backends/sparse/jqsparse/`; config class `JetQSparseAttentionConfig` in `tensorrt_llm/llmapi/llm_args.py`; a weight-load hook `Attention.post_load_weights` in `tensorrt_llm/_torch/attention/attention.py` (used only by `transform_fold`) |
| Final method | an explicit recipe (section 2.1): NVFP4 cache, exact dense NVFP4 scan, sparse PV, plus a calibrated key mean, block 0 and the current block kept in bf16, FP8 prefill in dual mode, CuTe decode kernels |
| Defaults | every option the final method added is off by default; with all of them off the engine reproduces the reference engine (next row) bit for bit (2,346 of 2,346 dumped entries, section 6) |
| Provenance | the Jet-QSparse rows of Table 1 (2026-10-02) were served by the engine frozen for Table 1. Its public copy is commit `3113ea4772` of this repository: `tensorrt_llm/` there equals the frozen engine except for edits to comments, docstrings and one option description (19 files) and a rewrite of the E2M1 -> f16 conversion in `cute_dsl_compat.py` that emits the same PTX at its call sites; the later commits of this branch change only documentation, comments and docstrings. The dense bf16 reference (2026-10-01) and the four baselines (2026-10-03) ran on the frozen engine's parent, the reference engine (an internal commit, not published); their code paths are unchanged in this tree |
| Models | the four study models, Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron 3 Nano and Nemotron 3.5 Lightning (one GPU per engine), and Qwen3.8-2.4T-A95B ("the 2.4T") on the Qwen FP8 checkpoint `Qwen/Qwen3.8-2.4T-A95B-FP8` (8-node copies with attention data parallelism; 2.1, 6). Table 1 covers the five models; the 2.4T's five rows, its dense bf16 reference included, ran on the same frozen copy (2026-10-06..20). In this document "Qwen3.8" alone is Qwen3.8-27B, and "the Qwens" are Qwen3.8-27B and Qwen3.6-35B-A3B |

## 1. The method

### 1.1 Role

Five rules define the method. An option that breaks one of them is not part of the method (section 9).

1. **NVFP4 KV cache in decode, with the memory saving realized.** The cache that decode reads holds every key and value
   row in NVFP4: 0.289x the bf16 bytes at head dim 256, 0.297x at 128. No bf16 or FP8 shadow copy of the cache exists
   (rule 5 allows two blocks per sequence).
2. **NVFP4 dense QK.** At every decode step the NVFP4 query scores every cached key, read from the NVFP4 cache (the
   "scan"; `ranking: exact`). The selection is decided on these scores.
3. **Sparse PV.** Only the selected 128-token blocks are attended, with the softmax renormalised over them. The PV
   precision is free.
4. **Decode only.** The prefill precision is free (the final method prefills with FP8 attention). What prefill leaves
   behind is the NVFP4 cache.
5. **At most two higher-precision pages.** At most two 128-token blocks per sequence and attention layer may be held in
   higher precision: block 0 (the attention sink) and the current block. A wider window erodes the realized saving
   and is outside the method.

The two-level rankings (`ranking: sub2 | sub4 | sub8 | cen16`) score only a shortlist of the blocks exactly once a
context exceeds 32K tokens, so they break rule 2. They remain in the tree as experimental options.

### 1.2 Storage format

Per (token, KV head), K and V each take one packed row of three parts: D/2 bytes of E2M1 codes, D/16 E4M3 block
scales (one per 16 elements along the head dimension) and one fp32 global scale.

- `s_g = amax / (6 * 448)` per row; `s_b = E4M3(block_amax / 6 / s_g)` per 16 elements; code
  `q = RNE_E2M1(x / (s_g * s_b))`. A zero row or block takes scale 1, and the low nibble holds the even element. These
  are the reference packer's bytes (`nvfp4_pack` of the reference implementation, 1.7, reproduced bit for bit and
  tested).
- A row is 148 B at D = 256 and 76 B at D = 128, against 512 / 256 B in bf16.
- One 128-token KV page is one selection block: `tokens_per_block` must be 128. Codes, scales and global scales are
  stored per page and KV head. The K block scales are stored once: row-major in a Triton-served pool, in the 128-row
  chunk order that the tcgen05 TMA reads in a CuTe-served pool. Every reader follows the pool's layout.
- The query is packed the same way at every step, row by row.

### 1.3 One decode step

Per attention layer and decode step, with `decode: sparse`:

1. **Store.** The new token's K, minus the calibrated key mean (1.5), and its V are packed into the pool. Rows that lie
   in block 0 or in the current block are also written in bf16 to the layer's side buffer, in the same launch (the
   same centred key, so both copies score in one frame). On a pure decode step the query pack and this store are one
   launch.
2. **Scan.** The NVFP4 query is scored against every live 128-key block of the NVFP4 cache. Per block and query head
   this gives the block max and the sum of exponentials, in log2 units.
3. **bf16 refinement.** The statistics of block 0 and of the current block are recomputed from their bf16 copies with
   the same NVFP4 query.
4. **Select.** Per query head the budget rule (1.4) picks blocks. The picks are unioned over the GQA group, the
   current block is always kept, and the list is compacted to ascending block ids.
5. **Gather.** NVFP4 QK and PV run over the selected blocks, except the two bf16 blocks, as split-K partials.
6. **bf16 partial.** A separate kernel attends to the bf16 copies of the current block (always) and of block 0 (when
   selected). It uses the NVFP4 query in f16. Its partials join the split-K merge as extra splits.
7. **Merge.** The partials are combined in log2 units. The model's output gate (Qwen3-Next layers) is applied after.

`decode: dense` skips steps 2-4 and attends to every block: the "dense NVFP4 decode" row of Table 1, i.e. the cost of
the NVFP4 cache alone.

### 1.4 Budgets

kappa = fetched / live 128-key blocks of one sequence and KV head at one decode step.

| rule | config | blocks kept per (sequence, KV head) |
|---|---|---|
| dense | `decode: dense` | every block (kappa = 1) |
| tau / cap | `budget_file` + `rho` | per query head: the blocks outside its omitted-mass tail `tau`, at most a count cap (the cap wins); union over the GQA group plus the current block |
| fixed | `union_blocks: N` | exactly min(N, live blocks): the top N by the group max of the block mass, current block first, ties to the lower block |
| proportional | `union_frac: f`, `union_min` | min(max(union_min, ceil(f x live)), live), ranked like the fixed budget |

**The tau / cap rule.**

- For query head r, the mass of block b is `P_b = exp2(m_b - M) l_b / sum(...)` over the live blocks.
- Bisection 1 finds the largest theta with `sum(P_b : P_b < theta) <= tau_r`.
- Bisection 2 finds the smallest theta with `count(P_b >= theta) <= cap_b`, where
  `cap_b = clamp(ceil(cap_tok_r * L / 128), 1, nb)`.
- The rule uses `theta_r = max(both)`, so the cap wins. Each bisection runs `select_iters` steps (16).
- `tau_r` and `cap_tok_r` are per (attention layer, query head), read from the budget table (5.1).
- `rho` maps the table's `tau0` by the reference's power map `tau = 1 - (1 - tau0)^s`, with s solved so that
  `mean(tau) = 1 - rho`. The tables of this release use `tau0 = 0.125` for every head, so `tau = 1 - rho` for every
  head. For example, `rho = 0.40` lets each head omit up to 60% of its attention mass, subject to the cap.
- Without `rho` the table's own point applies: `1 - mean(tau0) = 0.875`.

**Fixed budgets.**

- kappa is arithmetic: `min(N, nb) / nb`.
- A context of at most N x 128 tokens is attended densely.
- The share kept falls as the context grows: N = 32 keeps 3.1% of the blocks at 128K and 1.6% at 250K.

**Table 1 operating points.** Dense NVFP4 decode; rho = 0.40; rho = 0.60; N = 32 / 64 / 128 (4,096 / 8,192 / 16,384
keys). On real text (the bench cells of section 7), rho = 0.40 serves these shares of the blocks:

- 3-6% on the Qwens and 4-9% on the Nemotrons at 32K-250K contexts;
- 17-32% in the 1K -> 16K long generation.

On Qwen3.8-2.4T-A95B Table 1 has the dense NVFP4 decode and N = 32 / 64 / 128 only: no rho rows, so no budget table.

### 1.5 The two accuracy fixes in the final method

**Key mean** (`transform_file: <model>/mean_sel.pt`, a mean-only transform).

- Each attention layer and KV head has a calibrated mean `mu`, and the cache stores `k - mu` (section 5.2).
- The scores are exact: `q . (k - mu) = q . k - q . mu`, and `q . mu` is the same for every key of a query. So the
  softmax, the tau rule and the top-N selection are unchanged.
- The query and the output are untouched. Only the quantizer sees different values: the centred keys.
- The subtraction runs inside the K store kernel: no extra launch.
- `mean_sel.pt` sets `mu = 0` on the KV heads where the offline screen found the subtraction harmful: 16 of 64
  (Qwen3.8), 6 of 20 (Qwen3.6), 2 of 12 (Nemotron 3 Nano) and 3 of 12 (Nemotron 3.5 Lightning).
- Qwen3.8-2.4T-A95B's `mean_sel.pt`, calibrated on its serving mesh (5.5), sets `mu = 0` on 40 of its 92 KV heads.

**Block 0 and the current block in bf16** (`bf16_blocks: sink_current`).

- The NVFP4 pool still receives every row. Next to it, each attention layer keeps a bf16 side buffer
  `[slots, 2, 2, KV, 128, D]` (block 0 and the current block of each request; K and V).
- Readers:
  - the scan statistics of the two blocks are recomputed from bf16, with the NVFP4 query, so the selection is still
    made by the dense NVFP4 scan;
  - the gather and the dense decode attend to the two blocks in a separate bf16 partial (K and V converted
    bf16 -> f16, exact in f16's normal range; query = the NVFP4 query in f16);
  - on the FMHA prefill path (the fallback of the FP8 prefill) the scratch pages of the two blocks are re-expanded from
    bf16.
- A slot belongs to a request from its first context chunk until its KV cache is freed. When the current block moves
  on, the new block's rows overwrite the ring entry row by row.
- Needs `enable_block_reuse: false`, because a reused prefix would have no bf16 copy.

The final method does not use a full-precision or two-term query, a Hadamard rotation, MSE block scales or a per-tensor
global scale. They are options of this tree (section 9).

### 1.6 Prefill: FP8 attention, dual write (`prefill: fp8`, `prefill_fp8_mode: dual`)

`dual` was introduced as the ablation of the `convert` mode below; it is the mode of the final method.

**Per context chunk:**

- The chunk's K and V rows are packed into the NVFP4 pool, and into the bf16 side buffer, at store time. These are
  exactly the bytes that `prefill: fmha` writes, key mean included (tested byte for byte, section 6).
- The raw post-RoPE K and V (no key mean) also go to a transient FP8 (e4m3) arena.
- The chunk attends to its FP8 prefix plus itself with trtllm-gen's FP8 context attention (FlashInfer entry point; Q
  e4m3, paged KV e4m3, output bf16), on the raw query.
- Scales are per attention layer and powers of two (`prefill_fp8_scales`): the FP8 value is `x / s`. The call folds
  `s_q * s_k` into the softmax scale and `s_v` into the output scale.
- Nothing is converted. The arena serves only the prefill attention, and decode reads the NVFP4 pool exactly as after
  an FMHA prefill.

**The arena.**

- Each attention layer holds one e4m3 tensor `[P, 2, KV, 128, D]`.
- Default capacity (`prefill_fp8_tokens: 0`): `max_seq_len + max_num_tokens` tokens plus page slack. This is one
  maximal prompt mid-prefill plus one step of chunks.
- The arena is carved out of the KV-cache byte quota before the V2 pool is mapped, so the NVFP4 pool shrinks by it
  (3.3). The manager refuses an arena that would leave less than a quarter of the quota.

**Lifecycle.** Pages are handed out when a context chunk is admitted:

- A request whose first chunk gets no pages runs the FMHA prefill for its whole prefill (*fallback*).
- A request whose later chunk cannot grow the arena continues on the FMHA path (*demoted*). In dual mode nothing needs
  converting, because the pool already holds every row.
- A chunk that leaves exactly one prompt token finishes on the fallback path: the engine may run a 1-token final chunk
  as a decode row.
- Dummy and warm-up requests and requests with a reused prefix never use the arena.
- Pages are released when the request's prefill ends, and when its KV cache is freed (finish, cancel, recompute pause).
- A suspended request keeps its pages, and a reverted allocation undoes its chunk.

**Observability.** One `JQS_FP8_MEMORY` line at initialisation reports the quota before and after the carve, the arena
and the bytes per token. A `JQS_FP8_SUMMARY` line at shutdown and every `JQS_FP8_SUMMARY_EVERY` seconds (on a step
that carries a context chunk, when the counters changed) reports requests served, fallbacks by reason, demotions,
suspensions, and saturated and NaN elements per kind with the worst layer.

**Restrictions.** Pipeline parallelism is refused. With block reuse on, the arena is disabled with a warning and every
request runs the FMHA prefill.

**Why trtllm-gen.** FA4's FP8 kernel was silently wrong for paged lengths at head dim 256 and needed a source patch at
head dim 128. trtllm-gen's FP8 context kernel handles both head dims with paged KV, within 4% of FA4 at D128 and
faster elsewhere.

**The other prefill modes.**

- `prefill_fp8_mode: convert` (the default when `prefill: fp8`) leaves the K/V rows in the arena during prefill and
  converts them into the NVFP4 pool at the request's last chunk (bf16 -> e4m3 -> NVFP4). It refuses every accuracy
  option, because its conversion uses the plain packer.
- `prefill: fmha` (the engine default) runs trtllm-gen's context FMHA on f16 expansions of the NVFP4 Q/K/V.
- `prefill: native` runs a Triton kernel that follows the reference's native NVFP4 prefill operation for operation.

### 1.7 Against the reference implementation

Reference: the authors' research implementation of Jet-QSparse and its design document, as of 2026-09-25 (internal
commits, not published).

| point | reference | here |
|---|---|---|
| KV storage | `nvfp4_pack` | the same bytes |
| pool | per-slot head-major arena, K scales also in CUTLASS chunk order | the V2 paged pool, one 128-token page per selection block, K scales once in the reader's layout; plus, in the final recipe, a 2-block bf16 side buffer per sequence and layer and a transient FP8 arena that exists only during prefill |
| Q | packed per step | packed per step, same packer |
| QK | tcgen05 block-scaled MXF4NVF4 MMA | CuTe kernels: the same MMA. Triton kernels: an f16 tensor-core dot of the dequantised tiles with fp32 accumulation; the E2M1 x E4M3 products are exact either way |
| softmax / PV | per 128-key round, P in f16, `V = f16(e2m1) * f16(e4m3 * gv)`, split-K merge in log2 units | the same operations; the split order differs (fp32 summation order only) |
| selector | two 16-step bisections per query head, union, current block forced; fixed budget `_union_topn` | the same rule. The kernels are rewritten as per-head bit-word kernels with bit-identical block lists. The vector length is `next_pow2(ceil(max_seq_len / 128))`, because a CUDA graph cannot follow the running max length |
| budget | table `[layers][heads]` of `tau0`, `cap_tok`; power map | the same map; the tables are rebuilt by the documented rule (5.1) |
| prefill | whole-sequence attention; native NVFP4 until 2026-09-17, then FA4 fp8 on the bf16 q/k/v | chunked (the engine chunks attention). The final recipe uses FP8 attention on the raw q/k/v through trtllm-gen, close to the reference's FA4 path; `fmha` and `native` remain |
| decode kernel | CuTe-DSL scan / gather at compile-time split geometry | the same kernel ported to the paged pool, with batch, split count and list share as runtime arguments (4.3), or the Triton kernels |
| additions | none | the key mean (1.5), the two bf16 blocks (1.5), the FP8 dual prefill (1.6) |

## 2. Configuration

### 2.1 The final recipe

```yaml
# extra LLM API options (trtllm-serve --extra_llm_api_options <file>, or the LLM(...) keyword arguments)
enable_chunked_prefill: true
kv_cache_config:
  use_kv_cache_manager_v2: true
  tokens_per_block: 128            # the page is the 128-key selection block
  enable_block_reuse: false        # required by bf16_blocks; block reuse also switches the FP8 arena off
  free_gpu_memory_fraction: 0.85
sparse_attention_config:
  algorithm: jqsparse
  decode: sparse                   # 'dense' = every block (the "dense NVFP4 decode" row)
  budget_file: <calib>/jqs_calib/<model>/budget.json   # tau / cap rule; omit for union_blocks
  rho: 0.40                        # or, instead of budget_file + rho: union_blocks: 32 | 64 | 128
  transform_file: <calib>/qtransforms/<model>/mean_sel.pt
  bf16_blocks: sink_current
  prefill: fp8
  prefill_fp8_mode: dual
  prefill_fp8_scales: <calib>/s3_impl/fp8_scales/v2/<model>.json
  decode_kernels: cute             # CuTe at both head dims; 'auto' would serve Triton at head dim 128
```

`<calib>` is the calibration-artifact root (section 5.4). `<model>` is one of `qwen3.8-27b`, `qwen3.6-35b-a3b`,
`nemotron3-nano`, `nemotron3.5-lightning` or `qwen3.8-2.4t-a95b-fp8` (no `budget.json`: fixed budgets only, 5.5). The
Table 1 runs of the four study models used this configuration plus the evaluation fleet's serving options (max_seq_len
262,144, max_num_tokens 8,192, batch 64, CUDA graphs with padding; listed in full in
[`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md) section 5). Qwen3.8-2.4T-A95B's serving options
are at the end of this section.

The same with the LLM API:

```python
from tensorrt_llm import LLM
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

llm = LLM(
    model="/path/to/Qwen3.8-27B", max_seq_len=262144, max_num_tokens=8192, max_batch_size=64,
    enable_chunked_prefill=True,
    kv_cache_config=KvCacheConfig(use_kv_cache_manager_v2=True, tokens_per_block=128,
                                  enable_block_reuse=False, free_gpu_memory_fraction=0.85),
    sparse_attention_config={
        "algorithm": "jqsparse", "decode": "sparse", "union_blocks": 64,
        "transform_file": "<calib>/qtransforms/qwen3.8-27b/mean_sel.pt", "bf16_blocks": "sink_current",
        "prefill": "fp8", "prefill_fp8_mode": "dual",
        "prefill_fp8_scales": "<calib>/s3_impl/fp8_scales/v2/qwen3.8-27b.json", "decode_kernels": "cute"},
    cuda_graph_config=CudaGraphConfig(enable_padding=True, max_batch_size=64))
```

When a scheduler launches the engine, run the LLM API or `trtllm-serve` through `trtllm-llmapi-launch`, one MPI launch
step per engine.

**On several GPUs (Qwen3.8-2.4T-A95B).** Its Jet-QSparse rows used the same `sparse_attention_config` (`decode: dense`
or `union_blocks`, no budget file) on 8-node copies (8 x 4 GB300 in one NVL72 rack, 32 ranks); every row of this model
had these serving options in place of the fleet's: `enable_attention_dp: true` with tensor and expert parallel size 32
(`--tp_size 32 --ep_size 32`), the TRTLLM MoE backend (`moe_config: {backend: TRTLLM}`), max_seq_len 262,144,
max_num_tokens 2,048, max batch 24 per rank (CUDA graphs padded to 24), KV fraction 0.85, `avg_seq_len: 262144`
(which puts the gated delta net state pool at its floor of 28 slots per rank), block reuse and KV pool rebalancing off.
One copy is one MPI launch step over its 8 nodes with one task per GPU: `trtllm-llmapi-launch` makes task 0 the server
and the other tasks its workers.

### 2.2 The Table 1 rows

Every Jet-QSparse row shares the recipe of 2.1 and differs only in the budget:

| Table 1 row | budget fields | fragment (`examples/jet_qsparse/configs/methods/`) |
|---|---|---|
| Jet-QSparse, dense NVFP4 decode | `decode: dense` | `jqs_f_dense.yaml` |
| Jet-QSparse, rho = 0.40 | `decode: sparse`, `budget_file`, `rho: 0.40` | `jqs_f_r40.yaml` |
| Jet-QSparse, rho = 0.60 | `decode: sparse`, `budget_file`, `rho: 0.60` | `jqs_f_r60.yaml` |
| Jet-QSparse, N = 32 / 64 / 128 | `decode: sparse`, `union_blocks: 32 / 64 / 128` | `jqs_f_u32.yaml`, `jqs_f_u64.yaml`, `jqs_f_u128.yaml` |
| Dense bf16 (reference) | no `sparse_attention_config`; the engine's default KV manager and page size | none |

Qwen3.8-2.4T-A95B has the dense bf16 row and four of these rows (dense NVFP4 decode, N = 32 / 64 / 128), from the same
fragments. Only its routed experts are FP8, so its dense bf16 row is a bf16 KV cache on the FP8 checkpoint; on this
model the engine's default KV manager is V2, with 32-token pages.

### 2.3 Every field of `JetQSparseAttentionConfig`

"T1" is the value in the Table 1 rows. Fields marked *option* have an environment override (section 8.2) that
replaces the configured value when the parameters are built.

**The method:**

| field | default | values | meaning | T1 |
|---|---|---|---|---|
| `algorithm` | `jqsparse` | | selects Jet-QSparse | `jqsparse` |
| `decode` | `sparse` | `sparse`, `dense` | scan -> select -> gather, or attend to every block | `dense` / `sparse` |
| `budget_file` | none | path | JSON `{"tau": [L][H], "cap_tok": [L][H], "meta": ...}`, L attention layers x H query heads; required by `decode: sparse` unless `union_blocks` or `union_frac` is set | rho rows |
| `rho` | none | [0, 1) | attention mass each head must keep, through the power map; none = the table's own point `1 - mean(tau0)` | 0.40 / 0.60 |
| `union_blocks` | 0 | >= 0 | fixed budget: exactly min(N, live) blocks per (sequence, KV head); tau and cap not read | 32 / 64 / 128 |
| `union_frac` | 0.0 | [0, 1) | proportional budget, exclusive with `union_blocks` | 0.0 |
| `union_min` | 0 | >= 0 | floor of the proportional budget, in blocks | 0 |
| `select_iters` | 16 | >= 1 | bisection steps of the selector | 16 |
| `decode_kernels` | `auto` | `auto`, `triton`, `cute` | decode kernel family (same math); `auto` = CuTe at head dim 256 when available, Triton otherwise | `cute` |

**Prefill:**

| field | default | values | meaning | T1 |
|---|---|---|---|---|
| `prefill` | `fmha` | `fmha`, `native`, `fp8` | prefill attention path (1.6) | `fp8` |
| `prefill_fp8_mode` | `convert` | `convert`, `dual` | `dual`: the NVFP4 pool written at store time, the FP8 arena for the prefill attention only | `dual` |
| `prefill_fp8_scales` | none (unit) | path | JSON `{"q": [...], "k": [...], "v": [...]}`, one power of two per attention layer, FP8 value = x / s | v2 file (5.3) |
| `prefill_fp8_tokens` | 0 | >= 0 | arena capacity in tokens, the same in every attention layer; 0 = `max_seq_len + max_num_tokens` plus page slack | 0 |

**Accuracy options:**

| field | default | values | meaning | T1 |
|---|---|---|---|---|
| `transform_file` | none | path | *option.* Torch file of an exact per-layer transform `{"attn_layers": [...], "per_layer": {ordinal: {"mu", "s", "hadamard_seed", "rotate_v"}}}`: `k' = H((k - mu) / s)`, `q' = H(q * s)`, optionally `v' = H v` and `o = H^T o'`. Mean-only (no `s`, no Hadamard) = the key mean | `mean_sel.pt` |
| `bf16_blocks` | `none` | `none`, `sink`, `current`, `sink_current`, `sink_window` | *option.* Blocks also kept and read in bf16 | `sink_current` |
| `bf16_window_blocks` | 0 | 1-64 with `sink_window`, else 0 | *option.* R full blocks before the current one (`sink_window` only; out of budget) | 0 |
| `q_precision` | `nvfp4` | `nvfp4`, `full`, `nvfp4x2` | *option.* Query precision of the gather, the dense decode and the prefill; the scan always uses the NVFP4 query | `nvfp4` |
| `scale_search` | `none` | `none`, `mse` | *option.* `mse`: each 16-element block takes the E4M3 scale of {1.0, 0.95, 0.9, 0.85, 0.8} x amax with the least squared error | `none` |
| `global_scale` | `row` | `row`, `tensor` | *option.* `tensor`: one calibrated global scale per (layer, KV head) instead of one per row | `row` |
| `global_scale_file` | none | path | *option.* Calibrated amax for `global_scale: tensor` | none |
| `transform_fold` | false | bool | *option.* Fold the transform's Hadamard (and `s`) into the qkv and o projections at weight load; attention without RoPE, QK-norm or output gate only | false |

**Two-level ranking (experimental, outside the method):**

| field | default | values | meaning | T1 |
|---|---|---|---|---|
| `ranking` | `exact` | `exact`, `sub2`, `sub4`, `sub8`, `cen16` | `exact` = the scan of every block; the others rank blocks from every s-th key or from per-block key summaries and scan only a shortlist | `exact` |
| `shortlist_factor` | 4.0 | >= 1 | shortlist = factor x a static budget | |
| `shortlist_blocks` | 0 | >= `union_blocks` | explicit shortlist size for a fixed budget | |
| `shortlist_frac` | 0.25 | (0, 1] | shortlist share of the live blocks under the tau rule | |
| `shortlist_min` | 256 | >= 0 | shortlist floor in blocks | |
| `shortlist_omit` | 0.0 | [0, 1) | > 0: the adaptive shortlist | |
| `tail_mass` | `l1bottom` | `none`, `l1bottom` | how the mass outside the shortlist counts under the tau rule | |

Inherited from the sparse-attention base class: `seq_len_threshold` (not read by Jet-QSparse).

### 2.4 Requirements and refusals

**Requirements:**

- The PyTorch backend with the TRTLLM attention backend (the default). Jet-QSparse layers are served by its hooks.
- KV cache manager V2 (`use_kv_cache_manager_v2: true`), `tokens_per_block: 128`, and a KV cache in the model's bf16
  or fp16 dtype (the method packs the cache itself).
- Pure-attention models (`JQSparseKVCacheManagerV2`) and the hybrid layouts of Qwen3-Next (gated delta net) and
  Nemotron-H (Mamba) (`JQSparseMambaHybridCacheManagerV2`). Only the hybrid models listed below were evaluated end to
  end.
- A head dim of 64, 128 or 256, and at most 16 query heads per KV head (both kernel families). The setup check asks
  only `head_dim % 64 == 0`, but the Triton kernels need a power of two: 192 passes the check and then fails when they
  compile.
- `decode_kernels: cute` needs an SM100-family GPU (sm_100 / sm_103), the CuTe DSL (`nvidia-cutlass-dsl`) and a head
  dim of 128 or 256 (the setup check asks `head_dim % 128 == 0`). `auto` falls back to Triton when these are missing.
- Hadamard transforms need a power-of-two head dim.
- Several GPUs per engine: attention data parallelism ("attention-DP", `enable_attention_dp: true`), with tensor and
  expert parallelism for the rest of the model. Each rank then serves its own requests with every query and KV head of
  the attention layers and loads the calibration files unsliced: it runs the single-GPU computation, and Jet-QSparse
  adds no collective. Validated on Qwen3.6-35B-A3B (tp / ep 4, one node) and on Qwen3.8-2.4T-A95B (tp / ep 32,
  8 nodes), which it served (section 6). Attention tensor parallelism is not validated (10).

**Refused at setup:**

- Attention: a mask other than causal, attention sinks, custom mask data, relative attention bias, LoRA on attention,
  and an attention module that fuses RoPE into the backend (the cache needs the post-RoPE key).
- Speculative decoding, i.e. generation rows of more than one token.
- `bf16_blocks` other than `none` together with block reuse, disaggregated serving or a KV-cache connector: a prefix
  restored from elsewhere has no bf16 copy.
- `prefill: fp8` with pipeline parallelism (in `llm_args` and in the manager).
- `prefill_fp8_mode`, `prefill_fp8_scales` or `prefill_fp8_tokens` with a prefill other than `fp8`.
- `prefill_fp8_mode: convert` with any accuracy option.
- `decode: sparse` with no budget: it needs a `budget_file`, `union_blocks` or `union_frac`. `union_blocks` and
  `union_frac` exclude each other.
- A `transform_file` or `global_scale_file` that does not exist; `global_scale: tensor` without a calibrated amax (a
  `global_scale_file`, or a `transform_file` that carries `k_amax` / `v_amax`).
- `transform_fold` without a `transform_file`; on a layer with RoPE, QK-norm or an output gate; with quantized
  projection weights, LoRA or helix context parallelism.
- `shortlist_blocks` without `union_blocks`, or smaller than it (two-level ranking only).

**Tested geometries** (query / KV heads / head dim of the attention layers):

- Qwen3.8-27B: 24 / 4 / 256, 16 of 64 layers.
- Qwen3.6-35B-A3B: 16 / 2 / 256, 10 of 40 layers.
- Nemotron 3 Nano and Nemotron 3.5 Lightning: 32 / 2 / 128, 6 of 52 layers.
- Qwen3.8-2.4T-A95B: 64 / 4 / 256 (16 query heads per KV head, the kernels' limit), 23 of 92 layers.

## 3. Engine integration

### 3.1 Files

| file | role |
|---|---|
| `params.py` | `JQSparseParams` (the lowered config, validation, the environment overrides of the accuracy options), `resolve_decode_kernels` |
| `quant.py` | the NVFP4 reference packer and the rho -> tau power map, vendored from the reference |
| `kernels.py` | Triton: K/V store (with the fused key mean and bf16 side store), Q pack, the fused Q pack + store, scan, gather, dense decode, merge, FMHA expansion, native prefill; the pool view `JQSPool`; the decode entry `jqs_decode_attention` |
| `select.py` | block selection: tau / cap rule, fixed and proportional budgets (bit-word kernels, 4.2) |
| `cute_kernel.py`, `cute_decode.py`, `cute_dsl_compat.py` | the CuTe-DSL tcgen05 decode kernels on the paged pool and their launcher (4.3) |
| `bf16_blocks.py` | `bf16_blocks`: side store, scan refinement, bf16 partial, the CuTe block lists without the bf16 blocks, the float64 overlay |
| `prefill_fp8.py` | `prefill: fp8`: arena, FP8 store, trtllm-gen FP8 context attention, conversion, counters and summary |
| `transform.py` | the per-layer q / k / v transforms (key mean, scale, Hadamard) |
| `fold.py` | `transform_fold`: the Hadamard folded into the projections at weight load |
| `cache_manager.py` | V2 managers with the packed pool, the bf16 side buffers, the arena reservation and the refusals |
| `metadata.py` | graph-stable per-step tables: block table, lengths, request index, side-buffer slots, FMHA and FP8 page plans |
| `module.py` | `JQSparseHooks`: every attention call of a Jet-QSparse layer (store, prefill, decode, checks, kappa counters, calibration hooks) |
| `backend.py` | `JQSparseTrtllmAttention`: installs the metadata |
| `reference.py` | float64 definitions the kernels are tested against |
| `calibrate.py` | the budget-table fit (`python -m tensorrt_llm._torch.attention.backends.sparse.jqsparse.calibrate`) |
| `summary.py`, `rank_kernels.py`, `rank_study.py` | two-level ranking (key summaries, level-1 scores) and the ranking-study dumps; experimental |

Shared files touched, reachable only with `algorithm: jqsparse`:

- `llmapi/llm_args.py`: the config class and the pipeline-parallel guard of the FP8 prefill.
- `sparse/registry.py`, `sparse/hooks.py`: manager, backend and hook dispatch.
- `pyexecutor/_util.py`: the V2 sparse-manager route for hybrid models.
- `fmha/flashinfer_trtllm_gen.py`: exempts the algorithm from the sparse-config demotion to the fallback FMHA op, as for
  the baselines.
- `attention/attention.py`: the `post_load_weights` hook, a no-op unless `transform_fold` is set.

### 3.2 Every attention call

Jet-QSparse layers never run the regular attention kernels: their pool holds packed rows. Per call, `JQSparseHooks`:

1. packs and stores the call's K/V rows, with the transform and the bf16 side store;
2. serves context rows with the prefill path of 1.6;
3. serves generation rows with the decode of 1.3. A mixed prefill + decode batch serves its decode rows with Jet-QSparse
   too;
4. applies the model's output gate.

Dead rows (bytes past a sequence's length in its last page) may hold anything, NaN included. Their keys are masked and
their V rows zeroed before PV, because `0 * NaN` would poison the output.

### 3.3 Memory

| item | size | where it is accounted |
|---|---|---|
| NVFP4 K+V | per token: attention layers x KV heads x 2 x (D/2 + D/16 + 4) B; Qwen3.8 18,944 B (bf16: 65,536), Qwen3.6 5,920 (20,480), Nemotrons 1,824 (6,144) | the KV pool |
| bf16 side buffer (`sink_current`) | per layer `[slots, 2, 2, KV, 128, D]` bf16, slots = the V2 index mapper's capacity (129 at max batch 64): Qwen3.8 2,064 MiB, Qwen3.6 645 MiB, Nemotrons 193.5 MiB | a torch allocation made with the manager; the KV-capacity estimation profiles it as non-pool memory, so the pool shrinks by about the fraction times its bytes |
| FP8 arena (`prefill: fp8`) | per layer e4m3 `[P, 2, KV, 128, D]`; at max_seq_len 262,144: 8.50 / 2.66 / 0.80 GiB at max_num_tokens 8,192 (Qwen3.8 / Qwen3.6 / Nemotrons; 4.6% / 1.5% / 0.4% of the KV quota), 16.25 / 5.08 / 1.52 GiB at 262,144 (10.8% / 3.5% / 1.0%) | carved out of the KV-cache byte quota before the pool is mapped |
| FMHA prefill scratch (fallback path) | f16 pages of the attended prefix, 2 x KV x D x 2 B per attended token (1.07 GB for one 256K Qwen3.8 request), plus a 256 MB FMHA workspace | transient |

At pool fraction 0.85 and max_num_tokens 262,144 (the bench configuration) the KV pool holds 7.33M (Qwen3.8), 24.94M
(Qwen3.6) and 85.78M (Nemotrons) tokens, against 2.44M / 7.40M / 25.59M for dense bf16: 3.00x / 3.37x / 3.35x, the
bench configuration's estimate. Without the arena and side buffer it would be 3.42x / 3.51x / 3.39x. At the served
max_num_tokens 8,192 the final arm's pool holds 9.75M / 30.66M / 104.76M tokens. The paper's measured Qwen pools, on the
served engines, are 2.58x (Qwen3.8) and 2.76x (Qwen3.6): like the 2.4T pools below, they stay under the ~3.4x byte
ratio because of the recurrent-state and FP8-arena reservations.

Qwen3.8-2.4T-A95B, per rank of an attention-DP copy (every rank holds all KV heads of its own requests, so the bytes
per token are the single-GPU ones): 27,232 B per token in NVFP4 against 94,208 B in bf16 (23 attention layers). At the
served options (KV fraction 0.85, max_seq_len 262,144, max_num_tokens 2,048, max batch 24) the FP8 arena takes
11.725 GiB (2,088 pages, 14.8% of the 79.391 GiB KV quota), the bf16 side buffer 1,150.0 MiB (50 index-mapper slots)
and the gated delta net state pool 7.768 GiB (28 slots, the same in every arm). The pool then holds 2,360,832 NVFP4
tokens against 835,584 for dense bf16: 2.825x, and 2.892x the tokens a bf16 cache would hold at the same quota. The
arena and the state pool keep it below the 3.46x byte ratio (per-rank pool logs; the speed jobs' engines report the
same pools).

### 3.4 CUDA graphs and the host

- **Decode** runs inside TRT-LLM's decode CUDA graphs. Grids depend on shapes only, lengths are read from device
  memory, and the selector's vector length is bounded by `ceil(max_seq_len / 128)`. Steps with context requests run
  eagerly.
- **CuTe compile.** The CuTe kernels compile each mode on the first eager call (about 0.8 s per mode). A first call
  inside a graph capture raises. The engine's warm-up passes are eager, which covers it.
- **Files.** The budget table and the transform files are loaded at a layer's first eager call. Loading them inside a
  capture raises.
- **Host cost.** The FP8 arena's periodic summary synchronises the device (section 10). The kappa counters
  (`JQS_LOG_KAPPA`) add a query pack per layer on the CuTe path.

## 4. Kernels

### 4.1 Triton family

- Store and pack:
  - the K/V store packs rows into the pool's page layout, with the key mean fused in and the bf16 side rows written in
    the same launch;
  - the Q pack produces the standard layout;
  - on a pure decode step one launch packs Q and stores the new token (`JQS_PACK_STORE_FUSED`, default on; the same
    bytes as two launches).
- Scan, gather, dense decode and merge:
  - QK is an f16 tensor-core dot of the dequantised E2M1 x E4M3 tiles with fp32 accumulation, which is exact for these
    products;
  - P is rounded to f16, and V is dequantised to f16 for PV;
  - the gather skips the bf16 blocks (`EXCL`), and the merge takes the bf16 partial as extra splits.
- Prefill: the FMHA expansion of the pool into f16 pages, and the native NVFP4 flash-attention kernel.

### 4.2 Selection kernels

- **Tau / cap rule.** `_theta_bits` runs the reference's per-head bisections and writes each head's selection as
  `NB / 32` bit words. `_union_bits` ORs the group's words, forces the current block and compacts the list.
- **Fixed and proportional budgets.** `_theta_bits` writes P rows and `_union_topn_p` takes the top N of the group
  max. This rewrite is gated per GQA geometry and decode batch, because it wins only while the older `_union_topn`
  leaves the GPU idle: it runs up to 16 rows (24 query / 4 KV heads), 56 rows (16 / 2) and 64 rows (32 / 2), and up to
  16 rows on other geometries.
- **Identity.** Every variant gives bit-identical block lists. `JQS_SELECT_BITS=0` and `JQS_TOPN_GATE=0` restore the
  earlier kernels, or the ungated rewrite, for A/B checks.
- **Qwen3.8-2.4T-A95B** (64 query / 4 KV heads) takes the default bound of 16 rows; there the gated, ungated and earlier
  kernels gave identical block lists and counts at batch 1-80 (section 6).

### 4.3 The CuTe decode kernels (`decode_kernels: cute`)

**Origin and structure.** The reference's deployed decode kernel (one class serves the dense decode, the scan and the
gather) is ported to the paged pool as `cute_kernel.NVFP4PagedDecodeSplitK`.

- Per CTA: one (split, row, KV head), 10 warps (8 compute, 1 tcgen05 MMA, 1 TMA load).
- Loads: K, its E4M3 scales (chunk order) and the V codes and scales come in by TMA per 128-key block, into a
  multi-stage pipeline.
- QK is the block-scaled MXF4NVF4 MMA with keys on M (`S^T [128 keys x n_q]` in TMEM).
- Softmax runs in registers with P in f16. V is dequantised to f16 in shared memory (`V = f16(e2m1) * f16(e4m3 * gv)`),
  and PV is computed as `O^T = V^T P^T`.
- Split-K partials are merged in log2 units (`_jqs_merge_cute_kernel`). The scan publishes per-block `(m, l)` for the
  shared selector.

The math is the Triton kernels': the same bytes, the same exact FP4 products, the same fp32 scale order, P / V rounding
and merge. Only the fp32 summation order differs.

**What the port changed:**

- the page-region addressing and the request index of the block table;
- batch, split count and the minimum list share per split are runtime arguments, so one compile per mode serves every
  CUDA-graph batch size;
- CTAs with no block return at once, and the merge reads only the splits that own blocks;
- dead rows' V scales are selected to zero.

**Optimization steps.** Each step was A/B-tested for speed and, from v3 on, for bit-identical dense and gather outputs
(measured during the port with ablation knobs; performance counters were not available on the nodes):

| step | Qwen3.8 dense, 128K x 32 | Nemotron dense, 128K x 32 |
|---|---:|---:|
| Triton (reference point) | 2.77 ms | 0.70 ms |
| v1: the reference kernel on the paged pool | 1.88 ms | 0.91 ms |
| v2: the fp32 row scales TMA'd with the block's pipeline stage; runtime geometry, empty CTAs return | 1.40 ms | 0.65 ms |
| v3: the softmax thread that owns a key writes its P row straight into the PV B operand | 1.25 ms | 0.50 ms |
| v4: phased V dequantisation (every code / scale load of the round first) | 1.18 ms | 0.49 ms |
| v5 (D = 256): each 8-lane group reads a rotating quarter of its key's code row (32 banks per load) | **1.04 ms** | 0.49 ms |
| every compute stage ablated (the TMA + pipeline floor, 6.7 TB/s) | 0.74 ms | 0.29 ms |

v6 (scan only): a scan split owns whole rounds of 4-5 blocks, which makes the scan 1.04-1.15x faster at 8K-32K.

In the final release the kernel class gained only a two-term query path for `q_precision: nvfp4x2`; its single-query
path is unchanged. The fused Q pack + store and the block list without the two bf16 blocks are separate launches around
it (`cute_decode.py`, `bf16_blocks.py`).

**Launch rule.** It was swept over 6 cells x 3 geometries; the worst case is within 1.12x of the best setting.

- `n0` = the power of two <= 16 x SMs / (rows x KV heads), the Triton rule;
- the dense decode and the scan use `n0 / 2` splits, the gather `n0 / 4`;
- the scan and the gather take at least 4 list slots per split.
- Host side: pointer tuples and stream handles are cached (about 20 us per eager kernel call), and scratch comes from
  the persistent arena.

Which head dims `decode_kernels: auto` serves with CuTe, and the measurements behind that choice: 4.4.

### 4.4 Which family serves

- **`decode_kernels: auto`** (the default) serves CuTe at head dim 256 when the GPU and the CuTe DSL allow it, and
  Triton otherwise.
- **At head dim 128 CuTe is the faster family end to end**, measured with the dense scan on the Nemotrons:
  - +1-6% on the sparse arms at 32K / 128K / 250K contexts;
  - +4-14% on the dense NVFP4 decode;
  - -3% .. +4% in the short-context long generation.
- **`auto` still keeps Triton at head dim 128**, so that the defaults reproduce the reference engine. The final recipe
  sets `decode_kernels: cute` at both head dims. (The comment at `JQS_CUTE_AUTO_HEAD_DIMS` in `params.py`, "at 128
  they are faster only past ~64K keys", quotes the per-layer measurement in the earlier version of this document; the
  end-to-end numbers above are the final method's and supersede it.)
- **Both families** support GQA groups of up to 16 query heads per KV head. CuTe additionally needs a head dim of 128
  or 256.

## 5. Calibration artifacts

Each model needs three files for the final method (two when it runs only the fixed budgets, which read no budget
table); the baselines need two more (their documents). [`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md)
section 4 has the regeneration commands. Sections 5.1-5.4 describe the four study models' files; 5.5 the two of
Qwen3.8-2.4T-A95B.

### 5.1 Budget table (`budget_file`, the rho rows)

The reference serves certified tables (`tau_{qwen,nemotron}_p99.json`) that are not in its repository. Its
document gives their statistics and provenance ("page 16; p99 of measured per-head token demand, cap-lifted run"), but
not the rule that shaped the per-head `tau0`. The tables here are rebuilt by that rule
(`calibrate.py`):

- `tau0` = 0.125 for every (layer, head), the published tables' mean.
- `cap_tok` = per (layer, head), the p99 over decode steps of the fraction of the context, in 16-key pages, that the
  head needs to keep its omitted mass <= `tau0`. It is measured with the sparse operator at `tau0`, the cap lifted
  (`cap_tok = 1`), eager, at the evaluation's prefill geometry (8,192-token chunks).
- Prompts are ones no evaluation uses:
  - RULER at the held-out dataset seed 7: 5 tasks at 32K and 128K, thinking off;
  - 8 LiveCodeBench problems dated 2023-05..2024-07, before the evaluation window, thinking on, up to 16,384 new tokens.
- The calibration run of this release was stopped early, when every (layer, head) held at least 4.6 times the samples
  of the reference's calibration (recorded in each table's `meta`). A new run records new traffic, so it reproduces
  the rule, not the bytes. Use the files Table 1 was served with for exact reproduction (5.4).

### 5.2 Key mean (`transform_file`)

- **Source data.** Raw Q/K/V dumps of each model served with the dense NVFP4 decode, eager, 8,192-token chunks (about
  21 GB for the four models):
  - two AIME25 problems (doc ids 9 and 12), sampled as the evaluation samples them, up to 24,576 new tokens;
  - one 32K and one 128K window of the RULER Gutenberg corpus.
- **`mean.pt`.** Per (attention layer, KV head), `mu` = the equal-weight mean of the source requests' key means. The 32K
  window is dropped as a prefix copy of the 128K one.
- **`mean_sel.pt`.** `mean.pt` with `mu = 0` on the KV heads where the offline screen found the subtraction harmful:
  the per-request attention-output error got worse with it (counts in 1.5).
- The dump hook (`qkv_dump.py`) is not part of the engine package, and the key-mean tools are not part of this
  repository; [`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md) section 4 documents the procedure.

### 5.3 FP8 prefill scales (`prefill_fp8_scales`, v2)

- **Audit.** A smoke run with `prefill: fp8` (convert mode, unit scales), `JQS_FP8_AUDIT=1` and 8K chunks prints, per
  attention layer, the amax / s of the Q / K / V rows. The prompts: 6 RULER 32K, 2 RULER 128K, 2 GPQA, 1 AIME25.
- **v1.** Per layer, the power-of-two `s` that puts amax / s in (112, 224].
- **v2** (the files Table 1 was served with):
  - K at unit scale: scaling K never helped, and the audited K scale clipped one Nemotron layer's keys on 256K prompts;
  - Q and V at 2x their v1 scale, one binade more headroom.
- With v2, 256K RULER prompts saturate no value on any of the four models.

### 5.4 Files and checksums

The artifact root is a setting of the reproduction scripts (`JQS_CALIB_ROOT`; the method fragments write it as
`__CALIB__`). Paths below are relative to it. The set Table 1 was served with, including the two baseline
calibrations, is 20 files and 29.9 MB. It is not published yet; the md5 of every file is below and in
`examples/jet_qsparse/configs/calib_artifacts.md5`.

| model | `jqs_calib/<model>/budget.json` | `qtransforms/<model>/mean_sel.pt` | `s3_impl/fp8_scales/v2/<model>.json` |
|---|---|---|---|
| `qwen3.8-27b` | `e641e2939adde97e45773f6db5cf3409` | `0588f25e0326f7b6dac8dc3cce0335ee` | `1672b4f05cdf8f19047468315dca7dc9` |
| `qwen3.6-35b-a3b` | `2fac46031719e10a58532b37aaf0445b` | `2f0293338ebc2feda7166f65c78bc2f2` | `654652f7e5d2f9112e09f86cd74cfdaa` |
| `nemotron3-nano` | `ac1e3a26e69e20e44b2651cb17eed67e` | `a2d5998ce130dda4113dc7b6657e873c` | `ec9669baf82bab853d44b0ec6eb41db7` |
| `nemotron3.5-lightning` | `d4e9f48b93ed957c5ba05719cd8d173e` | `b65ed5e47093869e398c615ea702fca6` | `64c5a6b11594d29170924d5e4269bfb2` |

(md5.)

### 5.5 Qwen3.8-2.4T-A95B: calibration at the serving mesh

Only the fixed budgets ran on this model, so it has no budget table. Its key mean and FP8 scales follow 5.2 and 5.3,
run on its own 8-node serving mesh (tp / ep 32, attention-DP, max_num_tokens 2,048) with outputs per rank:

- **Key mean.** Q/K/V dumps under the dense NVFP4 decode: AIME25 doc ids 9 and 12 (up to 24,576 new tokens) and a 32K
  and a 128K Gutenberg window, 20 GB. `mean.pt` comes from the two AIME25 requests and the 128K window (the 32K window
  is dropped as a prefix copy), the screen ran on one node, and `mean_sel.pt` keeps the mean on 52 of the 92 KV heads.
- **FP8 scales.** An audit at unit scales (6 x 32K and 2 x 128K Gutenberg windows, 2 GPQA and 1 AIME25 prompts); per
  layer the largest amax over every serving rank's audit lines; then the v2 rule (K unit, Q and V at twice the audited
  scale).
- **256K check.** The dense NVFP4 decode with both files on 5 prompts of 261,120 tokens: no saturated value, NaN,
  fallback or error on any of the 32 ranks; the largest amax / s at exit is 152.0 (V), against e4m3's 448.
- As in the recipe of 5.2 and 5.3, the prompts include 2 of the 30 AIME25 problems and, in the audit, 3 benchmark
  items; the files hold activation statistics only.
- The dumps, the audit and the 256K check ran on a copy of the frozen engine that adds a rank-aware Q/K/V dump hook, a
  per-rank audit flush, a per-rank pool log and a finite-row check, all inert when unset (a development copy, which
  served no evaluation row). These hooks are not part of this tree (10), nor are the dump and check jobs. The v2 rule
  over every rank's audit lines is `examples/jet_qsparse/calibration/fp8_scales.py`, given one audit log per rank.

| file (under `<calib>`) | md5 |
|---|---|
| `qtransforms/qwen3.8-2.4t-a95b-fp8/mean_sel.pt` | `f77c8bd824965c4bfcae3c446a77e61d` |
| `s3_impl/fp8_scales/v2/qwen3.8-2.4t-a95b-fp8.json` | `141739486cf37adf0247809f0beaece3` |

Neither file is in the 20-file set of 5.4 or in `examples/jet_qsparse/configs/calib_artifacts.md5`.

## 6. Verification

**The base path** (every option off) is the method as verified on 2026-09-25..28 in this tree's test suite
`tests/unittest/_torch/attention/sparse/jqsparse/`. Its 230 tests passed again on the final engine during its
validation (2026-10-02).

- Packer, rho map and selector are bit-identical to the vendored reference functions.
- Kernels are checked against float64 attention on three geometries.
- CuTe is checked against Triton on the same data, and CUDA-graph replay against eager.
- Live `JQS_CHECK` runs on the four models found:
  - the stored key equal to the reference pack in every check;
  - the selection within a near-tie of the reference rule (mean Jaccard >= 0.999);
  - the output within 5.3e-3 of max|out| of exact attention over the kernel's own selection.

**The final code** was checked against the earlier engines and with feature suites:

| check | result |
|---|---|
| every new option off vs the reference engine | bit-identical, 2,346 / 2,346 dumped entries |
| key mean + bf16 blocks + the other options added for the final method vs the engine they were developed on | bit-identical, about 1.1M dumped entries (kernel, store, module, CUDA graph and selection dumps) |
| FP8 dual vs `prefill: fmha` | byte-identical NVFP4 pool, bf16 side buffer and key summaries at every step; decode rows bitwise equal: 78 / 78 cases (13 option sets x 3 geometries x 2 kernel families) |
| feature suites | bf16 blocks 401 / 401; the dual-mode merge 86 / 86; review regressions 153 / 153; FP8 prefill 85 + 61; arena canaries and counters 21; arena lifecycle fuzz 144 (seeds 0-47); the suites of those added options 206 + 294 + 1,314 (one by-design expected failure) |
| end-to-end smokes, four models | 56 runs (CUDA graphs and eager `JQS_CHECK`), rc 0, no traceback |
| FP8 arena during the smokes | 48 summaries with fallback 0, demoted 0, errors 0, saturated 0, NaN 0 |
| FP8 prefill checks during the smokes | 2,736 checks with `dual_pool_exact` and `dual_side_exact` true |
| live decode checks | stored key == reference pack and bf16 current-block key exact in every check; dense decode within 3.8e-3 of the float64 reference's scale; final rho = 0.40 arm (eager runs on real prompts) within 4.0e-3 of exact attention over the kernel's own selection |
| FP8 prefill vs float64 on the raw e4m3 operands | relative L2 <= 9.7e-3 (Qwen3.8), 8.8e-3 (Qwen3.6), 3.5e-2 (Nano), 2.5e-2 (Lightning) |
| adversarial reviews | two each of the accuracy fixes, the FP8 prefill and the merged final engine; findings fixed before each freeze |

The feature suites are kept outside this repository; they are not yet in its `tests/unittest/`.

**Multi-GPU serving (attention-DP).** Before the method served Qwen3.8-2.4T-A95B it was validated under attention-DP
in levels (L0-L2 below, then A2 on that model's own mesh), each decided by pass rules registered before its runs.

| level | what ran | result |
|---|---|---|
| L0, host | the cache sizing and the transform loader's head mapping: 59 cases, 30 of them on a CPU-only host and all 59 in the container with the engine's own `Mapping` | all pass: attention-DP gives the single-GPU bytes per token at every tp of 1-64 (bf16 / NVFP4 / FP8: Qwen3.6-35B-A3B 20,480 / 5,920 / 10,240 B, Qwen3.8-2.4T-A95B 94,208 / 27,232 / 47,104 B); under attention tensor parallelism (tp 2 / 4 / 8 / 16) the loader picks the heads that the weight split gives each rank |
| L1, one GPU | the kernels at the 2.4T geometry, 64 / 4 / 256 | this repository's unit suite 230 / 230 and 77 / 77 gating cases: CuTe and Triton fixed-budget block lists identical in every (row, KV head) at N = 32 / 64 / 128 (192 lists, lengths up to 250,000 and a forced tie); scan statistics bitwise identical for 4-256 rows x KV heads; the three top-N kernels identical at batch 1-80; FP8 prefill within 0.0159 relative L2 of float64, its dual-mode pool and side buffer byte-identical to `prefill: fmha`'s; FMHA prefill within 3.65e-3 |
| L2a: Qwen3.6-35B-A3B at tp / ep 4 with attention-DP, one node | bring-up of dense bf16 and the four arms run on the 2.4T (dense NVFP4 decode, N = 32 / 64 / 128) | 5 / 5 arms healthy on all 4 ranks, 0 tracebacks, serve options equal to the single-GPU runs' |
| L2b: the same | stress, with CUDA graphs and eagerly with `JQS_CHECK`: one request (three ranks run only padding dummies), one 250K prompt with 63 short ones, a small pool (pauses), cancellations | 40 / 40 jobs pass: 1,560 sparse-decode checks within 5.26e-3 of exact attention over the kernel's own selection (bound 1e-2), stored keys and bf16 current-block keys equal to the reference, every dummy row finite, every arena released; the selection's Jaccard with the float64 reference ranking reported, not gated (min 0.9394) |
| L2c: the same | 256 prefix probes per arm, 248-250 of them eligible (2 greedy tokens, top-20 log-probs), attention-DP against single-GPU, with a second single-GPU run as the noise floor | 4 / 4 Jet-QSparse arms pass: top-1 agreement 0.980-0.992 (bounds 0.956-0.964), log-prob differences within their bounds, no probe with KL > 1, the method effect (Jet-QSparse - bf16) equal on both meshes within 2 SE |
| L2d: the same, reported, not a gate | paired accuracy of the five arms on GPQA-Diamond / AIME25 / LCB v6, three seeds (42, 43, 44), attention-DP against the single-GPU runs | no difference detected in 27 contrasts (one BH); equivalence of the method effect across meshes shown on GPQA-Diamond and AIME25, not on LCB v6 (below) |
| A2: Qwen3.8-2.4T-A95B at tp / ep 32 with attention-DP, 8 nodes | N = 64 and the dense NVFP4 decode at unit FP8 scales without the key mean: eager `JQS_CHECK` with a prompt on each of the 32 ranks, then CUDA graphs | per arm 5,888 decode, 13,248 FP8-prefill and 2,208 FMHA checks within tolerance (N = 64's own-selection error <= 4.94e-3, dense decode <= 3.83e-3, FP8 relative L2 <= 1.203e-2, FMHA <= 3.82e-3; selection Jaccard reported, min 0.8824); a 262,016-token prompt prefilled and decoded under CUDA graphs; the V2 pool matching its replay on every rank (2,360,832 NVFP4 tokens per rank, from the per-rank pool logs of the engine copy of 5.5) |

- L1's first full run hit a defect of the new test harness, not of the engine, and was repeated with the fix; no rule
  changed.
- L2b's first run has no valid verdict: its registered scoring compared the sparse decode with dense attention over
  every key (ruled a defect of the check), and a later scoring that required a Jaccard of exactly 1 failed on that
  requirement alone. The standard of the table was registered before a fresh re-run of all of L2b, whose eager half ran
  on the engine copy of 5.5 for its dummy-row check.
- In L2d, the method effect (Jet-QSparse - bf16) at attention-DP minus that at single-GPU, pooled over the four arms, is
  -2.39 points on LCB v6 (90% CI -4.35 to -0.43 against the equivalence margin 4.2; p 0.048, nominal; none of the 12
  per-arm differences of differences was detected after BH): a possible interaction of attention-DP serving with the
  method on Qwen3.6-35B-A3B, neither established nor excluded, and the open point of this validation.
- On the 2.4T the accuracy contrasts compare every arm with dense bf16 on the same 8-node mesh, so they measure the
  deployed configuration directly. Its 52 evaluation runs all used one engine manifest with the registered serve
  options and calibration md5s (coverage audit: PASS), and the FP8 summaries of every Jet-QSparse speed
  job read fallback, errors, saturation and NaN 0.

**How to check a deployment:**

- `JQS_CHECK=1` prints float64 comparisons for the first decode rows of each layer and for prefill rows:
  `JQS_CHECK_PREFILL` lines, and `JQS_CHECK_PREFILL_FP8` with `dual_pool_exact` / `dual_side_exact`. Run it without
  CUDA graphs. With them, only eager steps are checked, and the engine's 262,143-token warm-up request uses up the
  `JQS_CHECK_STEPS` decode checks of every layer before a real prompt arrives.
- The log lines `Jet-QSparse: decode served by ...` and `... decode rows of mixed prefill+decode batches are served by
  Jet-QSparse` confirm the served path. They are INFO lines: `trtllm-serve` prints them at its default log level
  (`--log_level info`), an LLM-API script only with `TLLM_LOG_LEVEL=INFO`. A process that shuts down cleanly
  (`LLM.shutdown()`, interpreter exit) ends with a `JQS_FP8_SUMMARY` line. A server that is killed prints only the
  periodic ones: the evaluation fleet is torn down that way, and a short run can print none.
- On a multi-rank engine every rank prints its own `JQS_FP8_MEMORY`, served-by and `JQS_FP8_SUMMARY` lines and checks
  only the rows it serves: keep one log per rank, read all of them, and give every rank a request under `JQS_CHECK`.

## 7. Results

Measured on this engine; full tables in `doc/JetQSparse_results.md`.

The four study models (one GPU per engine):

- **Decode TPOT vs dense bf16** (real-text prompts, two replicate jobs per arm):
  - Qwen3.8: 1.27-1.98x at 32K-250K contexts and 1.03-1.14x in the 1K -> 16K long generation;
  - Qwen3.6: 1.12-1.59x and 0.99-1.07x;
  - Nemotrons: 0.95-1.14x over all cells (attention is 6 of their 52 layers).
- **Time to first token** of one 250K prompt: 1.35x (Qwen3.8), 1.46x (Qwen3.6) and 1.25x (Nemotrons) faster than dense
  bf16, from the FP8 prefill.
- **KV pool:** 3.00x / 3.37x / 3.35x the bf16 tokens at the same memory, the bench configuration's estimate (3.3); the
  paper's measured Qwen pools are 2.58x / 2.76x, under the ~3.4x byte ratio because of the served engines'
  recurrent-state and FP8-arena reservations. Where a batch outgrows the bf16 pool, rho = 0.40 delivers 1.98-2.16x the dense bf16 output
  rate (128K prompts + 8K generation, 48 or 64 at once).
- **Accuracy:** Table 1 (`doc/JetQSparse_results.md`), mean ± SD over seeds 42-44. The verdicts of the paired
  item-level tests are in `doc/JetQSparse_results.md` section 1.

Qwen3.8-2.4T-A95B (tables in `doc/JetQSparse_results.md` section 7; speed cells from one engine per 8-node job with
attention-DP, built in process at the copies' serving options of 2.1, sized per rank on real-text prompts with every
rank under the same load; two replicate jobs per arm, and a third for N = 32 and N = 64 under a registered rule):

- **Decode TPOT vs dense bf16:** 1.05-1.08x at 32K x 23 requests per rank, 1.16-1.30x at 128K x 6 and 1.09-1.18x at
  250K x 3; the NVFP4 cache alone (dense NVFP4 decode) gives 1.06x / 1.16x / 1.09x. N = 32 and N = 64 are not resolved
  at 128K x 6 (their replicates overlap). The dense bf16 step shortens with the batch at nearly the same KV per rank
  (69.2 / 59.7 / 47.2 ms), so work outside the KV cache (the experts and the collectives) is a large part of this
  model's decode step (a reading: no per-layer bench was run on it).
- **Time to first token** of one prompt: 1.03x at 32K, 1.10-1.11x at 128K and 1.17-1.19x at 250K-262K faster than dense
  bf16 (59.5-59.8 s against 70.7 s at 262,016 tokens), at the served 2,048-token chunks. It is a prefill effect: the
  four arms share the FP8 prefill, and no FMHA-prefill twin was run on this model.
- **KV pool:** 2.825x the dense bf16 tokens per rank (3.3). A batch that needs twice the dense bf16 pool (12 x (128K +
  8K) per rank) runs at 1.42-1.49x the dense bf16 output rate, prefill included, with every request admitted at once.
- **Accuracy:** Table 1, mean ± SD over seeds 42-43. With two seeds an SD over 2 runs has 1 degree of freedom; dense
  bf16 pools 4 runs on the grids (two replicates per seed) and 2 on Terminal-Bench. In the paired item-level tests
  (one Benjamini-Hochberg correction over the 16 contrasts) each of the four arms shows no detected loss on the four
  benchmarks run (GPQA-Diamond, AIME25, LCB v6, Terminal-Bench 2.1; SWE-bench Verified not run: future plan), with
  MDD80 2.62 / 0.80 / 2.00 / 6.77 points (dense NVFP4 decode), 2.47 / 0.78 / 2.36 / 8.38 (N = 32),
  2.11 / 0.95 / 2.25 / 8.99 (N = 64) and 2.45 / 0.44 / 2.25 / 7.74 (N = 128); no contrast is below dense bf16 at
  p < 0.05. AIME25 is at its ceiling (dense bf16 99.3; 4-5 of the 30 problems informative). The Terminal-Bench means
  of the four arms are 1.1-3.9 points below dense bf16 (78.7-81.5 against 82.6), none detected (MDD80 6.8-9.0). RULER
  is not run on this model (thinking-only). The registered protocol and its disclosures: `doc/JetQSparse_results.md`
  section 1.

## 8. Diagnostics and environment variables

### 8.1 Knobs

None of these is needed to serve the recipe.

| variable | default | effect |
|---|---|---|
| `JQS_CHECK` | off | `1`: eager float64 checks (section 6) |
| `JQS_CHECK_STEPS` | 4 | checked decode steps per layer |
| `JQS_CHECK_EVERY` | 0 | `n > 0`: check every n-th step instead |
| `JQS_CHECK_MIN_LEN` | 256 | shortest kv length checked |
| `JQS_LOG_KAPPA` | 0 | `n > 0`: device counters of fetched / live blocks inside the decode graphs; prints `[jqsparse] KAPPA = ...` every n-th context step of the first attention layer and at exit. On the CuTe path it adds a standard-layout query pack per layer and step. The Table 1 runs used 20 |
| `JQS_FP8_SUMMARY_EVERY` | 120 | seconds between `JQS_FP8_SUMMARY` prints, which synchronise the device; `0` = at shutdown only. Set 0 when timing |
| `JQS_FP8_AUDIT` | off | `1` with `prefill: fp8`: per-layer amax / s, saturated and subnormal shares, and the power-of-two scale that would put the amax in (112, 224], printed at exit (input of 5.3) |
| `JQS_POOL_HASH` | off | `1` (eager): a digest of each request's packed prompt rows per layer at its first decode step |
| `JQS_MEM_PROBE` | off | `1`: per context step, the allocator peak over the attention layers and the largest transient of one attention block |
| `JQS_CALIB_DIR` | unset | budget calibration: record per-head token demand samples (eager) |
| `JQS_CALIB_TAUS` | `0.0625,0.125,0.25,0.5` | the taus recorded |
| `JQS_CALIB_MIN_LEN` | 1024 | shortest context recorded |
| `JQS_GS_CALIB_OUT` | unset | write a `global_scale_file` (tensor global scale calibration; TP1, eager) |
| `JQS_GS_MARGIN` | 1.0 | factor on a calibrated amax |
| `JQS_DUMP_DIR` | unset | ranking-study dumps (eager), with `JQS_DUMP_WINDOW` (24), `JQS_DUMP_PERIOD` (256), `JQS_DUMP_WINDOWS` (6), `JQS_DUMP_MIN_LEN` (4096), `JQS_DUMP_MAX_ROWS` (6) |
| `JQS_FUSED_PACK` | 1 | `0`: a two-level CuTe step packs Q twice (same bytes) |
| `JQS_PACK_STORE_FUSED` | 1 | `0`: store and Q pack as two launches on pure decode steps (same bytes) |
| `JQS_SELECT_BITS` | 1 | `0`: the earlier selection kernels (same block lists) |
| `JQS_TOPN_GATE` | 1 | `0`: the fixed-budget rewrite at every batch size (same block lists) |
| `JQS_SCAN_TABLE` | 0 | `1`: measured scan split tables instead of the split rule (experiments; slower on mixed-length batches) |

### 8.2 Overrides of the accuracy options

`JQS_Q_PRECISION`, `JQS_TRANSFORM_FILE`, `JQS_SCALE_SEARCH`, `JQS_GLOBAL_SCALE`, `JQS_GLOBAL_SCALE_FILE`,
`JQS_BF16_BLOCKS`, `JQS_BF16_WINDOW_BLOCKS` and `JQS_TRANSFORM_FOLD` replace the configured value of their option when
the parameters are built, so the logs show the effective value.

- An empty variable is ignored.
- `none` or `off` clears a file option.

Keep all eight unset to serve a configuration as written.

## 9. Outside the method

These options are in this tree as experiments or ablations. None is part of the Jet-QSparse rows of Table 1.

- **Two-level ranking** (`ranking: sub<s> | cen16` with the `shortlist_*` and `tail_mass` fields): breaks rule 2 of 1.1.
- **`q_precision: full | nvfp4x2`:** no detected accuracy effect, neither for the full query in the fix ablation nor
  for the two-term query (with the folded Hadamard) on the Nemotrons. On the CuTe kernels the full-precision gather
  falls back to Triton.
- **Hadamard rotation** (a `transform_file` with `hadamard_seed`, `rotate_v`) and **`transform_fold`:** dropped. On
  Qwen3.8 they made RULER variable-tracking answers echo the prefix into the answer cap. On the Nemotrons, folded, they
  showed no detected effect.
- **`scale_search: mse` and `global_scale: tensor`:** no gain in the offline screen.
- **`bf16_blocks: sink` or `current` alone** (ablations of `sink_current`), and **`sink_window`** (outside the 2-page
  budget).
- **`prefill: fmha | native`** and **`prefill_fp8_mode: convert`:** earlier prefill paths. `fmha` remains the FP8
  prefill's fallback.
- **`union_frac` / `union_min`:** not evaluated in Table 1.

Evaluated and not in this tree:

- the two bf16 blocks stored as FP8 instead;
- a Qwen3.8-only change of the FP8 prefill for RULER variable tracking at 256K;
- a fused rank -> top-N -> scan -> pick launch, bit-identical but slower, removed.

## 10. Known issues and limits

- **RULER variable tracking at 256K on Qwen3.8.** The FP8 prefill lowers this cell by 10-14 points: answers echo the
  answer prefix into RULER's 30-token cap. RULER is a long-context diagnostic and does not decide the lossless verdict.
- **Batch TTFT on the Qwens.**
  - With four 250K prompts in one batch, launching a 250K Jet-QSparse prefill step holds the executor's host thread for
    seconds under the overlap scheduler. First tokens leave late: the median TTFT from submission is 0.86x of dense
    bf16's on Qwen3.8 and 0.73x on Qwen3.6, against 0.74x and 0.68x at batch 1.
  - With the overlap scheduler off, the Qwen3.8 batch ratio is 0.774x. What inside the launch holds the host was not
    isolated.
- **The FP8 summary syncs the device.** The periodic `JQS_FP8_SUMMARY` (every 120 s by default) calls
  `torch.cuda.synchronize` on the scheduler path. Set `JQS_FP8_SUMMARY_EVERY=0` for timing.
- **The arena is a fixed reservation.** `max_seq_len + max_num_tokens` tokens of FP8 are taken from the KV quota whatever
  the traffic: up to 10.8% of it on Qwen3.8 at max_num_tokens 262,144.
- **A fixed N does not adapt.**
  - Below N x 128 tokens every block is attended.
  - At long contexts the kept share falls (1.6% of the blocks at 250K for N = 32). On Qwen3.6 and the Nemotrons the
    RULER losses of the fixed budgets at 128K-256K are long-context costs of the budget.
- **Nemotron long generation.** In the 1K -> 16K generation the sparse arms run at 0.96-0.98x of dense bf16 on Lightning;
  on Nano the cell reads to about +/- 5%.
- **`decode_kernels: auto` at head dim 128** keeps the slower Triton family (4.4). Set `cute` explicitly.
- **Qwen3.8-2.4T-A95B: what was not run.** SWE-bench Verified (moved to a future plan), RULER (a thinking-only model),
  the rho budgets and the four baselines; two seeds (42-43) instead of three. Its agentic evidence is Terminal-Bench 2.1
  alone, the least sensitive cell (MDD80 6.8-9.0 points). Every result holds for one checkpoint (the Qwen FP8
  checkpoint) on one copy size (8 nodes).
- **The FP8 arena on Qwen3.8-2.4T-A95B** takes 11.725 GiB per rank, 14.8% of the KV quota at max_num_tokens 2,048;
  with the state pool it keeps the pool at 2.825x the dense bf16 tokens against a 3.46x byte ratio (3.3).
- **Attention tensor parallelism is not validated end to end.** It splits the query heads over the ranks. A budget
  table holds every query head, and its loader refuses a layer with fewer; with more ranks than KV heads each rank holds
  part of a KV head's query group, and the fixed budgets rank blocks by that part only, not by the group's maximum.
  Multi-GPU serving was validated with attention-DP (section 6).
- **Calibration and audit outputs are per process, not per rank.** On a multi-rank engine `JQS_FP8_AUDIT` prints at
  interpreter exit, which a launcher-managed worker may not reach; every rank writes its `JQS_CALIB_DIR` samples to the
  same `layer_<L>.pt`, so the last writer wins; `JQS_GS_CALIB_OUT` refuses attention tensor parallelism, but under
  attention-DP every rank writes the same file. Qwen3.8-2.4T-A95B was calibrated with rank-aware hooks outside this tree
  (5.5).

## 11. History and evidence

An earlier version of this document (2026-09-25..28) described the engine before the final method: Triton and CuTe v5
kernels, FMHA or native prefill, the rho 0.875 and 0.40 points of that time, and the two-level ranking with its accuracy
and speed tables. The results behind the final method, on the four study models and on Qwen3.8-2.4T-A95B, with the
verdicts of the paired item-level tests and the disclosures of the registered protocol, are in
`doc/JetQSparse_results.md`; the underlying study records (ablations, per-contrast statistics, run logs) are not part
of this repository.
