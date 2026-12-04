<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Jet-QSparse implementation guide

Jet-QSparse ([arXiv:2611.01022](https://arxiv.org/abs/2611.01022)) serves the decode phase of long-context GQA models
from an NVFP4 KV cache: dense NVFP4 QK over every cached key, then PV over a selected set of 128-token blocks. This
guide describes the method as implemented here, the engine integration and the kernels. User-facing configuration:
[Sparse Attention](../../../../../../docs/source/features/sparse-attention.md#jet-qsparse).

The kernel modules of this directory (`quant`, `select`, `kernels`, `bf16_blocks`, `transform`, `cute_decode`,
`cute_kernel`, `cute_dsl_compat`, `prefill_fp8`, `params`, `reference`, `calibrate`, `summary`, `rank_kernels`) are
kept identical, up to import paths, with a standalone jet-qsparse package (not yet public); the engine glue (`module`,
`cache_manager`, `metadata`, `backend`) is specific to TensorRT-LLM.

## 1. The method

### 1.1 Rules

1. **NVFP4 KV cache in decode.** The cache that decode reads holds every key and value row in NVFP4: 0.289x the bf16
   bytes at head dim 256, 0.297x at 128. No bf16 or FP8 copy of the cache exists, except the two blocks of rule 5.
2. **NVFP4 dense QK.** At every decode step the NVFP4 query scores every cached key (the "scan"); the selection is
   decided on these scores.
3. **Sparse PV.** Only the selected 128-token blocks are attended, with the softmax renormalised over them.
4. **Decode only.** Prefill attends densely; what it leaves behind is the NVFP4 cache.
5. **At most two higher-precision blocks** per sequence and attention layer: block 0 (the attention sink) and the
   current block (`bf16_blocks="sink_current"`).

### 1.2 Storage format

Per (token, KV head), K and V each take one packed row: `D/2` bytes of E2M1 codes (the low nibble holds the even
element), `D/16` E4M3 block scales (one per 16 elements) and one fp32 global scale:

```
s_g = amax(row) / (6 * 448)                      (1 for an all-zero row)
s_b = E4M3(amax(block of 16) / 6 / s_g)          (1 for an all-zero block)
q   = round_half_even_to_E2M1(x / (s_g * s_b))
```

A row is 148 B at `D` = 256 and 76 B at `D` = 128 (512 / 256 B in bf16). One 128-token KV page is one selection
block, so `tokens_per_block` is 128. Inside a page, per KV head: codes `[128, D/2]`, block scales `[128, D/16]`,
global scales `[128]`. The K block scales are stored row-major in a Triton-served pool and in the chunk order the
tcgen05 block-scaled MMA reads (`(j // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + j % 4`) in a CuTe-served pool; every
reader follows the pool's layout. The query is packed the same way at every step. `quant.nvfp4_pack_reference` is the
definition; the Triton packer matches it bit for bit.

### 1.3 One decode step

Per attention layer, with `decode="sparse"`:

1. **Store.** The new token's K (minus the key mean, 1.5) and V are packed into the pool. Rows of block 0 and of the
   current block are also written in bf16 to the layer's side buffer, in the same launch. On a pure decode step the
   query pack and this store are one launch.
2. **Scan.** The NVFP4 query is scored against every live 128-key block: per block and query head the block max and
   the sum of exponentials, in log2 units.
3. **bf16 refinement.** The statistics of block 0 and of the current block are recomputed from their bf16 copies.
4. **Select.** Per query head the budget rule (1.4) picks blocks; the picks are unioned over the GQA group, the
   current block is always kept, and the list is compacted.
5. **Gather.** NVFP4 QK and PV over the selected blocks, except the two bf16 blocks, as split-K partials.
6. **bf16 partial.** The bf16 copies of the current block (always) and block 0 (when selected) are attended in a
   separate kernel whose partials join the merge.
7. **Merge.** The partials are combined in log2 units; the model's output gate, if any, is applied after.

`decode="dense"` skips steps 2-4 and attends to every block: the cost of the NVFP4 cache alone.

### 1.4 Budgets

| rule | config | blocks kept per (sequence, KV head) |
|---|---|---|
| dense | `decode="dense"` | every block |
| fixed | `union_blocks=N` | `min(N, live)`: the top N by the group max of the block mass, the current block first |
| proportional | `union_frac=f`, `union_min=m` | `min(max(m, ceil(f * live - 1e-4), 1), live)` (`f * live` in fp32), ranked like the fixed budget |
| calibrated | `budget_file`, `rho` | per query head the blocks outside its omitted-mass tail `tau`, at most `clamp(ceil(cap_tok * L / 128), 1, live)` (`cap_tok` is a fraction of the request's `L` tokens); union over the group plus the current block |

The calibrated rule: the mass of block `b` for query head `r` is `P_b = exp2(m_b - M) l_b / sum(...)`; one bisection
finds the largest `theta` with `sum(P_b : P_b < theta) <= tau_r`, a second the smallest `theta` with
`count(P_b >= theta) <= cap_b` (`cap_b = clamp(ceil(cap_tok_r * L / 128), 1, nb)`); the head keeps `P_b >= max(both)`,
each bisection running `select_iters` steps. `tau` and `cap_tok` come per (attention layer, query head) from the table;
`rho` maps the table's `tau0` by `tau = 1 - (1 - tau0) ** s`, `s` solved over the whole table so that
`mean(tau) = 1 - rho`.

### 1.5 Key mean and the bf16 blocks

**Key mean** (`key_mean_file`). Each attention layer and KV head has a calibrated mean `mu`; the cache stores
`k - mu`. Every score of a query shifts by the same `q . mu`, so the exact softmax and block ranking are unchanged; the
NVFP4 codes and scales are those of the centred keys, which lowers the quantization error. The subtraction runs inside
the K store kernel. The file is a transform file whose entries hold only `mu`; entries with other transforms are
refused.

**Block 0 and the current block in bf16** (`bf16_blocks="sink_current"`). Each attention layer keeps a bf16 side
buffer `[request slots, 2, 2, KV, 128, D]` next to the pool (block 0 and the current block of each request; K and V).
The scan statistics of the two blocks are recomputed from bf16, the gather and the dense decode attend to them in a
bf16 partial, and the FMHA prefill re-expands them from bf16. A slot belongs to a request from its first context
chunk until its KV cache is freed (its V2 IndexMapper index). The buffer is preallocated when the cache manager is
built, for every slot of the IndexMapper (about 2 x `max_batch_size` + 1 with the default overlap scheduler, about
`max_batch_size` + 1 without it): 16 MiB per slot on Qwen3.8-27B (16 attention layers, 4 KV heads, `D` = 256), about
64 GiB at the default `max_batch_size` of 2048 and about 2 GiB at 64, so `max_batch_size` should be set to the batch
actually served.

### 1.6 Prefill

- `prefill="fmha"` (default): the trtllm-gen context FMHA on f16 expansions of the NVFP4 pages.
- `prefill="native"`: a Triton kernel that attends natively over NVFP4.
- `prefill="fp8"`: each chunk's K/V rows are written to the NVFP4 pool exactly as with `fmha` (the "dual" write),
  and the raw K/V also go to a transient e4m3 arena `[P, 2, KV, 128, D]` per attention layer; the chunk attends to
  its FP8 prefix plus itself with the trtllm-gen FP8 context attention, with per-layer power-of-two scales
  (`prefill_fp8_scales`). The arena is carved out of the KV-cache byte quota before V2 maps its pool; pages are given
  per admitted chunk and released at the end of the request's prefill. A request that gets no pages runs the `fmha`
  path. Decode reads the NVFP4 pool in every mode.

## 2. Configuration

| field | default | meaning |
|---|---|---|
| `decode` | `"sparse"` | `"sparse"` (scan, select, gather) or `"dense"` |
| `union_blocks` | 0 | fixed budget N |
| `union_frac`, `union_min` | 0.0, 0 | proportional budget |
| `budget_file`, `rho` | None | calibrated budget table and retained mass |
| `select_iters` | 16 | bisection steps of the selection: the calibrated rule's thresholds and the fixed / proportional top-N threshold |
| `key_mean_file` | None | key-mean file |
| `bf16_blocks` | `"none"` | `"sink_current"`: block 0 and the current block in bf16 |
| `prefill` | `"fmha"` | `"fmha"`, `"native"` or `"fp8"` |
| `prefill_fp8_tokens`, `prefill_fp8_scales` | 0, None | FP8 arena capacity, rounded up to 128-token pages (0 = `ceil((max_seq_len + max_num_tokens) / 128) + min(max_batch_size, 128)` pages) and scales |
| `decode_kernels` | `"auto"` | `"cute"`, `"triton"`, or `"auto"` (4.4) |

`decode="sparse"` needs one budget rule. Requirements (checked by `TorchLlmArgs`, the hooks and the cache manager): the
PyTorch backend with the TRTLLM attention backend, KV cache manager V2 (`"auto"` selects it), `tokens_per_block=128`
(set when unset), a bf16 / fp16 KV-cache dtype, `head_dim` 64, 128 or 256, at most 16 query heads per KV head, a causal
mask, RoPE applied before the backend (the backend declines fused RoPE), one token per generation request, one shared
attention page table per lifecycle group. Refused: speculative decoding, beam search, sliding-window attention
(`max_attention_window`), SWA scratch reuse, KV-cache compression, attention sinks, LoRA, KV-cache connectors,
disaggregated serving, prefill CUDA graphs; `bf16_blocks` with block reuse; `prefill="fp8"` with pipeline parallelism
(under block reuse its arena is disabled). The kernel modules also carry experimental options of the reference
implementation, the authors' research implementation (not published): two-level rankings, other transforms, scale
searches; they are not part of the configuration. Every `JQS_*` option override of the kernel modules
(`params.JQS_OPTION_ENV`, including `JQS_TRANSFORM_FILE` and `JQS_BF16_BLOCKS`, which would replace `key_mean_file`
and `bf16_blocks`) is refused when set (`cache_manager.check_served_params`).

## 3. Engine integration

### 3.1 Files

| file | role |
|---|---|
| `llmapi/llm_args.py` | `JetQSparseAttentionConfig`, its lowering to `JQSparseParams` / `JQSparseMetadataParams`, `TorchLlmArgs.validate_jqsparse` |
| `sparse/registry.py`, `sparse/hooks.py` | the cache manager and TRTLLM backend of `"jqsparse"`; the hook module path |
| `pyexecutor/_util.py` | hybrid models: the model's V2 hybrid manager becomes the base of the Jet-QSparse manager |
| `cache_manager.py` | `JQSparseKVCacheManagerV2`; `jqs_hybrid_cache_manager(base)` for `NemotronHybridCacheManager` and `Qwen35HybridCacheManager`; packed page sizes (`get_layer_bytes_per_token`), pool views, bf16 side buffers, the FP8 arena and its scheduler hooks |
| `metadata.py` | `JQSparseAttentionMetadata`: graph-stable unscaled block table, per-token request index / position / length, the context work list, the step's FMHA and FP8 plans, side-buffer slots |
| `backend.py` | `JQSparseTrtllmAttention`: the TRTLLM backend that installs the metadata |
| `module.py` | `JQSparseHooks`: every attention call of a Jet-QSparse layer |

### 3.2 Every attention call

`JQSparseHooks.forward` splits Q/K/V, stores the step's K/V rows (fused into the decode's query pack on a pure decode
step), runs the context rows' attention (FP8 arena, FMHA or native), then the generation rows' decode, and applies the
output gate. Without a KV cache it returns `None` and the dense path runs (the KV-capacity profiling forward runs
with a temporary Jet-QSparse cache manager).

### 3.3 Memory

The K/V pages are packed (`2 * KV * row_bytes` per token and layer); the V2 storage, block tables, page-index
conversion and pools are otherwise standard. V2 sizes the KV pool in bytes from the profiled peak, and the packed page
size (`get_layer_bytes_per_token`) sets how many tokens it holds. The class-level estimate (`get_cache_size_per_token`
of the dense manager, `_estimate_attention_cache_cost` of the hybrid ones) scales the bf16 attention bytes of the
upstream estimate to the packed row size; it gives the logged `kv size per token` and the draft / cross budget splits.
The bf16 side buffers (one slot per IndexMapper index, 1.5) are torch allocations made with the manager, counted as
non-pool memory by the estimation run (with `TRTLLM_SKIP_KV_CACHE_ESTIMATION=1` they come out of the free-memory
headroom instead); the FP8 arena is carved out of the byte quota. The FMHA prefill (`prefill="fmha"`, and the fallback
of `prefill="fp8"`) expands the attended pages of each chunk into transient f16 K/V (`2 * KV * D * 2` bytes per
attended token and layer, about 1 GiB for one 256K-token Qwen3.8-27B request), which the free-memory headroom must
cover.

### 3.4 CUDA graphs and the host

Every decode launch has a shape-only grid and reads lengths, tables and slots from device memory; the selector's
vectors use `ceil(max_seq_len / 128)`. Budget tensors and the key mean are built once per layer (stable addresses) and
refused inside a capture; the first forward (the warm-up) compiles the CuTe kernels. The metadata refills its tables in
`prepare()` / `on_update_kv_lens()` outside the graph. Prefill runs eagerly.

## 4. Kernels

### 4.1 Triton family

- Store and pack: the K/V store writes the page layout, with the key mean and the bf16 side rows in the same launch;
  the Q pack produces the standard layout.
- Scan, gather, dense decode and merge: QK is an f16 tensor-core dot of the dequantised E2M1 x E4M3 tiles with fp32
  accumulation (exact for these products); P is rounded to f16 and V dequantised to f16 for PV.
- Prefill: the FMHA expansion of the pool into f16 pages, and the native NVFP4 attention kernel.
- Every kernel converts E2M1 with `cvt.rn.f16x2.e2m1x2`: a Blackwell GPU is required.

### 4.2 Selection kernels

The calibrated rule runs the per-head bisections and writes each head's selection as bit words that one kernel ORs
over the group, forcing the current block and compacting. The fixed / proportional budgets take the top N of the
group max; a rewrite that spreads the work over the group's heads is used while the older per-(row, KV head) kernel
leaves the GPU idle (up to 16 rows at 24 / 4 heads, 56 at 16 / 2, 64 at 32 / 2). Every variant gives bit-identical
block lists.

### 4.3 The CuTe decode kernels (`decode_kernels="cute"`)

The reference implementation's decode kernel (one class serves the dense decode, the scan and the gather) ported to
the paged pool as `cute_kernel.NVFP4PagedDecodeSplitK`:

- per CTA one (split, row, KV head), 10 warps (8 compute, 1 tcgen05 MMA, 1 TMA load);
- K, its E4M3 scales (chunk order) and the V codes and scales come in by TMA per 128-key block into a multi-stage
  pipeline;
- QK is the block-scaled MXF4NVF4 MMA with keys on M; softmax in registers with P in f16; V dequantised to f16 in
  shared memory; PV as `O^T = V^T P^T`;
- split-K partials merged in log2 units; the scan publishes per-block `(m, l)` for the shared selector.

The math is the Triton kernels': the same bytes, the same exact FP4 products, the same scale order, P / V rounding and
merge; only the fp32 summation order differs. Batch, split count and the minimum list share per split are runtime
arguments, so one compile per mode serves every CUDA-graph batch size; CTAs without a block return at once.

**Split rule** (measured on GB300 over 6 cells x 3 geometries; the worst case within 1.12x of the best setting): `n0` =
min(64, the power of two `<= 16 * SMs / (rows * KV heads)`), at least 1; the dense decode and the scan use
`max(1, n0 / 2)` splits, the gather `max(1, n0 / 4)`; the scan and the gather take at least 4 list slots per split.
Measured per-step dense decode at 128K x 32: Qwen3.8 (D = 256) 1.04 ms against 2.77 ms on Triton; Nemotron (D = 128)
0.49 ms against 0.70 ms. Which head dims `decode_kernels="auto"` serves with CuTe: 4.4.

### 4.4 Which family serves

`decode_kernels="auto"` serves CuTe at head dim 256 when the GPU and the CuTe DSL allow it, Triton otherwise. At head
dim 128 CuTe is also faster end to end on the Nemotron models (+1-6% on the sparse budgets at 32K-250K contexts,
+4-14% on the dense NVFP4 decode); set `decode_kernels="cute"` to use it there. Both families support GQA groups of up
to 16 query heads per KV head; CuTe needs `head_dim % 128 == 0`.

## 5. Calibration files

| file | option | format |
|---|---|---|
| budget table | `budget_file` | JSON `{"tau": [[...]], "cap_tok": [[...]]}`, `[attention layers][query heads]` |
| key mean | `key_mean_file` | `torch.save` dict `{"attn_layers": [...], "per_layer": {ordinal: {"mu": [KV, D], "s": None, "hadamard_seed": None, "rotate_v": False}}}` |
| FP8 scales | `prefill_fp8_scales` | JSON `{"q": [...], "k": [...], "v": [...]}`, one power of two per attention layer |

The fixed and proportional budgets need no file. `calibrate.py` fits a budget table from per-head token-demand
samples (`python -m tensorrt_llm._torch.attention.backends.sparse.jqsparse.calibrate --samples-dir <dir> --out
budget.json`). This tree does not record the samples: the calibration capture and the tool that writes the FP8 scales
are part of the paper's pinned snapshot (`examples/jet_qsparse/README.md`, section 4); for the key mean the snapshot
documents the recipe, but its tools are not published.

## 6. Tests

`tests/unittest/_torch/attention/sparse/jqsparse/`: the kernels against the float64 reference (`reference.py`), CuTe
against Triton, the fused paths, CUDA-graph replay, the selection kernels; `test_jqs_params.py` (`cpu_only`) covers the
configuration, its lowering and validation, the registry and the hybrid manager factory.

## 7. Results (paper, GB300)

Decode TPOT at 128K tokens x 16 requests, N = 64 against dense bf16: 1.94x (Qwen3.8-27B), 1.57x (Qwen3.6-35B-A3B),
1.11x (Nemotron 3 Nano), 1.13x (Nemotron 3.5 Lightning). The measured NVFP4 pools hold 2.58x (Qwen3.8-27B) and 2.76x
(Qwen3.6-35B-A3B) the tokens of the bf16 pools; the recurrent state and the FP8 prefill arena keep them below the
packed-row ratio (3.46x at head dim 256).
