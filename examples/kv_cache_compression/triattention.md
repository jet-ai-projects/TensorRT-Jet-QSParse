# TriAttention KV-Cache Compression

This document describes enabling TriAttention KV-cache compression in TensorRT-LLM.

For an overview of all available compression methods, see
[KV Cache Compression](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/kv-cache-compression.md).

TriAttention is a training-free, decode-time KV-cache eviction method for long-context LLM inference. During generation it periodically scores the cached tokens by a trigonometric importance measure derived from offline per-head query statistics (calibration), keeps the most important `budget` tokens, and physically compacts the cache — reducing KV-cache memory so more sequences fit on a GPU at once.

For technical details see the paper [TriAttention](https://arxiv.org/abs/2604.04921) and the official implementation [github.com/WeianMao/triattention](https://github.com/WeianMao/triattention).

## Overview

TriAttention runs entirely in the generation phase and reuses the standard dense attention kernel over the compacted cache:

1. **Calibration (offline, one-time per model).** The importance score needs each attention head's mean and magnitude of the pre-RoPE query, gathered over a small calibration corpus. **TensorRT-LLM does not compute calibration** — you produce it once with the official tool and pass the resulting `.pt` file. TensorRT-LLM loads and converts it when the compression manager is created.
2. **Periodic eviction (during generation).** Every `beta` confirmed generation tokens, once a sequence is over budget, TriAttention scores the evictable decode region, selects `budget` decode tokens to keep, preserves the prompt, and physically compacts the KV cache down to that set. A speculative iteration may confirm multiple tokens; crossing multiple periods in one update is coalesced into one eviction.

TriAttention is integrated into TensorRT-LLM as a KV-cache compression manager on top of the `KVCacheManagerV2`. Scoring runs on CuTe DSL (SM100) and Triton kernels; compaction is a native CUDA kernel.

## Support Matrix

* NVIDIA SM100- or SM103-family GPU
* Paged KV Cache (`KVCacheManagerV2`)
* PyTorch backend

**Notes:**
1. TriAttention supports KV-cache block reuse. V2 reuses the committed prompt prefix, while TriAttention preserves that prefix and compacts only the generation suffix.
2. TriAttention requires the V2 KV-cache manager (`use_kv_cache_manager_v2=True`).
3. TriAttention does not compute calibration inside the engine. Bring the official tool's calibration `.pt` (full half-style RoPE models) or the flat calibration written by `calibrate_triattention.py` in this directory (any model, including partial-RoPE, NoPE and hybrid models); see [Calibration](#calibration).
4. Two score kernels serve the same manager. The SM100 CuTe scorer covers head size 64/128, GQA group 4/8 and 32/128-token pages with the prompt pinned; the generic Triton scorer (`scorer="triton"`, chosen automatically otherwise) covers any head size, group size, page size and band table (partial rotary / NoPE), prompt eviction and the paper's total-cache budget accounting. Compaction uses the native op where it exists (bf16, head 64/128, pages 32/128) and a Triton mover elsewhere (e.g. head 256).
5. Hybrid models (Mamba-2 / gated-delta-net + attention, `MambaHybridCacheManagerV2`) are supported: only the attention layers' KV pages are scored and compacted; recurrent state is untouched. MLA and native sliding-eviction layouts such as Gemma 4 are not supported. The current SWA path covers models such as GPT-OSS whose V2 pools remain full length and whose attention kernel applies the window (CuTe scorer only).
6. Speculative decoding is supported for one-model MTP and EAGLE3 with `eviction_mode="union"` and the CuTe scorer. Tensor parallelism beyond TP1 (without attention DP) and disaggregated serving have not been validated end to end; attention DP with TP1 replicas is the validated serving mode. With plain tensor parallelism and `tp_size > num_key_value_heads` (replicated KV heads) each rank scores only its own slice of a GQA group, so the per-head z-normalization and group maximum run over a partial group and ranks holding replicas of one KV head can keep different token sets; the selection is self-consistent per rank but is not the reference's whole-group selection. Keep `tp_size <= num_key_value_heads` or use attention DP.

## Calibration

The calibration file is produced once per model with the official tool, then reused for every inference run with that model.

Generate the calibration file for your model with the official repository (for
example `qwen3-8b-calibration.pt` for Qwen3-8B), keep it anywhere on disk, and
point `calibration_path` at it:

```bash
# Clone + install the official tool
git clone https://github.com/WeianMao/triattention.git
cd triattention && pip install -e .

# Calibrate (writes the official {metadata, stats} .pt)
python3 scripts/calibrate.py \
    --model <path_to_model> \
    --input data/calibration_text.txt \
    --output <model>_calibration.pt \
    --max-length 32768 \
    --device cuda
```

TensorRT-LLM accepts that file directly: it reads the official `{metadata, stats}` layout and derives the model's RoPE tables from the model config, then converts everything to its runtime schema at load. (An already-converted flat `.pt` is also accepted.)

### Models the official tool cannot calibrate

The official script assumes every head dimension is a rotary band paired half-style
(`k[f]`, `k[f + D/2]`), takes the raw `q_proj` output (no QK-norm, no output-gate split) and
expects `model.model.layers[i].self_attn`. That excludes partial-RoPE models (Qwen3.5/3.6:
25% of the head is rotated), NoPE models (Nemotron-3 Nano / 3.5 Lightning attention has no
rotary at all) and hybrid layouts (attention only on some layers). For those, and for a
calibration of the query that really enters attention (after `q_norm`), use the tool shipped
here, which writes the flat layout together with the model's **band table** (which dims form
each band, the band's frequency -- zero on pass-through / NoPE bands -- and attention scaling):

```bash
# traces.jsonl: one trace per line, {"text": ...} or {"prompt": ..., "response": ...}
python3 examples/kv_cache_compression/calibrate_triattention.py \
    --model <path_to_model> \
    --inputs traces.jsonl \
    --output <model>_calibration.pt \
    --summary-json <model>_calibration_summary.json \
    --qpath actual --max-length 16384 --max-traces 12 --device cuda --dtype bfloat16
```

`--qpath official` reproduces the official script on full-RoPE models (used as a tooling
check; `--official-output` writes the official layout). The engine validates the calibration's
band table against the model it loads and refuses a mismatch. The summary reports the paper's
concentration statistic (mean resultant length per head and band), which is the premise of the
method: on NoPE attention the trigonometric term degenerates to a static dot product and the
method is a NoPE eviction heuristic rather than the paper's RoPE-aware score.

## Usage

To enable TriAttention, pass a `TriAttentionKvCacheCompressionConfig` (the eviction knobs + the calibration file) to the `LLM` constructor. TriAttention is a pure compression method — there is **no** sparse-attention config and no custom attention backend; decode runs the model's standard attention over the compacted cache.

### Python API

```python
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import (KvCacheConfig,
                                 TriAttentionKvCacheCompressionConfig)

# 1. Configure the eviction manager + point it at the calibration file.
compression_config = TriAttentionKvCacheCompressionConfig(
    budget=2048,            # tokens kept at each eviction (prompt is kept on top)
    beta=64,               # eviction period, in confirmed generation tokens
    eviction_mode="union",
    calibration_path="/path/to/qwen3-8b-calibration.pt",  # official tool's output
)

# 2. TriAttention needs the V2 KV-cache manager and supports block reuse.
kv_config = KvCacheConfig(enable_block_reuse=True, use_kv_cache_manager_v2=True)

llm = LLM(
    model="<path_to_model>",
    backend="pytorch",
    kv_cache_compression_config=compression_config,
    kv_cache_config=kv_config,
)

# 3. Generate
prompts = ["To be or not to be, that is the question."]
sampling_params = SamplingParams(max_tokens=128)
outputs = llm.generate(prompts, sampling_params)
```

### Usage with `trtllm-bench` and `trtllm-serve`

Pass the configs via `--config config.yaml`. The field names match the Python configs:

```yaml
backend: pytorch
kv_cache_compression_config:
  algorithm: triattention
  budget: 2048
  beta: 64
  eviction_mode: union
  calibration_path: /path/to/qwen3-8b-calibration.pt
kv_cache_config:
  enable_block_reuse: true
  use_kv_cache_manager_v2: true
```

```bash
trtllm-eval --model <path_to_model> --config config.yaml longbench_v2 --max_output_length 1024 ...
```

## Configuration Arguments

`TriAttentionKvCacheCompressionConfig` controls the compression ratio and the eviction algorithm:

* **`budget`** (int, default=2048): Tokens kept at each eviction. Prompt tokens are always preserved on top of this. Smaller `budget` → more compression.
* **`beta`** (int, default=128): Eviction period, in confirmed generation tokens (the upstream `divide_length`). Speculative acceptance advances the counter by `1 + accepted_draft_tokens`; at most one eviction is coalesced per final update.
* **`eviction_mode`** (str, default=`union`): Which token set each eviction keeps.
    * `union`: union of each KV head's top-B, re-ranked by the per-token max score. Matches the official base setting.
    * `per_head`: each KV head keeps its own set, shared across layers (mean of per-layer maxima).
    * `per_layer_perhead`: each head keeps its own set, fully independent per layer.
* **`normalize_scores`** (bool, default=True): Z-normalize each head's scores over the decode region before selection (upstream default). `union` eviction always z-normalizes: `False` is overridden to `True` with a warning.
* **`calibration_path`** (str): Path to the calibration `.pt` (official layout, or the flat layout with a band table from `calibrate_triattention.py`). Required — TensorRT-LLM does not compute calibration. The RoPE tables needed for the official-layout conversion are derived from the model TensorRT-LLM is loading; no extra model path is required.
* **`scorer`** (str, default=`auto`): `cute` (SM100 CuTe scorer: head 64/128, group 4/8, pages 32/128, prompt pinned), `triton` (generic paged-K scorer, fp32 accumulation, any geometry, needed for `evict_prompt` and `budget_includes_prompt`) or `auto` (CuTe when its geometry fits and no paper-accounting option is set, Triton otherwise).
* **`budget_includes_prompt`** (bool, default=False): The paper's HF reference accounting: the whole cache (prompt + generation) must fit in `budget`, so `budget - prompt_len` generation tokens survive a round and rounds fire once the evictable window reaches `budget - prompt_len + beta`. Requests whose prompt is not shorter than `budget` run without eviction (the reference truncates the prompt instead). Default accounting keeps `budget` generation tokens on top of the pinned prompt.
* **`evict_prompt`** (bool, default=False): Score and evict prompt tokens too (the reference's `allow_prefill_compression`, used for its LongBench/RULER results): nothing is pinned and the cache is compacted to `budget` tokens whenever it reaches `budget + beta`, including at the first decode step after a long prompt. Requires `KvCacheConfig.enable_block_reuse=False` and the Triton scorer. The V2 cache's history marker (the committed-prefix length used by block reuse) is then left at 0 for the request's lifetime, because the backend never lowers it and compaction shrinks the cache below the prompt length.
* **`offset_max_length`** (int, default=65536): Largest geometric future offset; scores average the phase over `{1, 2, 4, ..., <= offset_max_length}` (17 offsets by default, the paper's setting).

Debugging: `TRI_DUMP_DIR=<dir>` (and `TRI_DUMP_MAX_ROUNDS`, default 4) makes the manager save each eviction round's staged keys, selection scores and kept ordinals; the reference implementation in `tensorrt_llm/_torch/kv_cache_compression/triattention/tri_reference.py` replays a round in float64 for keep-set comparisons. Per-request eviction counts are logged at INFO level when a request finishes.
