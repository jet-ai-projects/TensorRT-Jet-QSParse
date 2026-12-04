# Jet-QSparse: results

This document collects the measured results of the final Jet-QSparse method (`doc/JetQSparse.md`) on four models and
on Qwen3.8-2.4T-A95B:

- Table 1, accuracy against dense bf16 and four sparse-attention baselines (section 1);
- the final method's speed and memory (sections 2-5);
- Qwen3.8-2.4T-A95B (the Qwen FP8 checkpoint, served on 8-node copies): its five Table 1 rows, dense bf16 and four
  Jet-QSparse operating points on GPQA-Diamond, AIME25, LCB v6 and Terminal-Bench 2.1 (SWE-bench Verified not run:
  future plan), with their paired verdicts (section 1); its model and licence, speed and memory (section 7).

The reproduction kit, [`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md), reproduces the speed and
memory cells and the serving configuration of every accuracy row; sections 6 and 7.6 give the provenance of the numbers.

## 1. Table 1: accuracy

<!-- TABLE1:BEGIN -->
Generated from the raw result files by the authors' Table 1 generator (single-reference mode); copied on 2026-10-20 14:58 PDT. In the notes below, the final engine is the engine frozen for Table 1, whose public copy is this repository's commit `3113ea4772`, and the reference engine is the frozen engine's parent, an internal commit (not published); section 6 has the provenance.

### Table 1. Accuracy: Jet-QSparse vs dense bf16 and four sparse-attention baselines

Mean over runs ± sample standard deviation across runs (%). Jet-QSparse rows: the final method (doc/JetQSparse.md): NVFP4 KV cache in decode, NVFP4 query and a dense NVFP4 QK scan over every key, sparse PV; plus a calibrated key-mean subtraction fused into the K store, block 0 and the current block also held in bf16 (2 pages per sequence and layer; the NVFP4 pool keeps every row), and FP8 prefill (dual mode). 'Dense NVFP4 decode' = the same engine and cache with every block attended (no selection: the NVFP4 cache's own cost). N = number of 128-token blocks attended per sequence and KV head at each decode step (the top N of the dense scan by group-max block mass, the current block included; every block while the context has fewer): N = 32 / 64 / 128 = 4,096 / 8,192 / 16,384 keys. rho = the share of each query head's attention mass (from the dense scan) that its kept blocks must cover -- the head omits at most 1 - rho, within its block cap from the model's budget table; the kept sets are unioned over the GQA group plus the current block. One dense bf16 reference per model, its first row: every Jet-QSparse and baseline row is compared with it. The baseline rows are the single-reference rerun on the reference's engine. RULER is a diagnostic and is not part of the lossless criterion.

| Model | Method | GPQA-Diamond | AIME25 | LCB v6 | Terminal-Bench 2.1 | SWE-bench Verified | RULER (diagnostic) |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8-27B | Dense bf16 (reference) | 90.1 ± 0.9 | 99.0 ± 0.4 | 86.7 ± 0.8 | 70.0 ± 2.6 | 82.7 ± 3.7 | 92.4 ± 0.9 |
| Qwen3.8-27B | Jet-QSparse, dense NVFP4 decode | 90.6 ± 1.1 | 98.7 ± 1.0 | 86.6 ± 1.2 | 75.7 ± 3.6 | 82.8 ± 3.6 | 92.8 ± 1.1 |
| Qwen3.8-27B | Jet-QSparse, rho = 0.40 | 89.1 ± 0.8 | 98.9 ± 0.3 | 86.6 ± 0.3 | 69.7 ± 3.0 | 81.6 ± 4.3 | 93.0 ± 0.9 |
| Qwen3.8-27B | Jet-QSparse, rho = 0.60 | 89.9 ± 0.5 | 98.9 ± 0.1 | 87.9 ± 0.0 | 74.2 ± 4.1 | 83.6 ± 2.5 | 92.6 ± 0.9 |
| Qwen3.8-27B | Jet-QSparse, N = 32 | 91.1 ± 1.1 | 99.0 ± 0.4 | 88.9 ± 0.6 | 73.0 ± 3.0 | 82.7 ± 2.3 | 92.5 ± 1.0 |
| Qwen3.8-27B | Jet-QSparse, N = 64 | 90.9 ± 1.7 | 98.3 ± 0.3 | 88.5 ± 1.7 | 71.9 ± 1.1 | 83.5 ± 4.3 | 92.6 ± 0.8 |
| Qwen3.8-27B | Jet-QSparse, N = 128 | 90.7 ± 0.8 | 98.5 ± 0.6 | 87.4 ± 0.8 | 74.9 ± 4.7 | 83.0 ± 2.0 | 92.7 ± 0.9 |
| Qwen3.8-27B | Quest (2048-token budget) | 89.1 ± 1.1 | 98.1 ± 0.4 | 81.5 ± 0.4 | 27.7 ± 3.6 | 4.7 ± 0.2 | 77.6 ± 0.8 |
| Qwen3.8-27B | SparQ (r = d/8, k = S/16) | 89.2 ± 1.1 | 98.7 ± 0.4 | 87.6 ± 0.6 | 72.3 ± 1.7 | 83.7 ± 2.9 | 92.6 ± 1.0 |
| Qwen3.8-27B | Loki (k_f = d_f = 0.25) | 90.4 ± 0.9 | 98.1 ± 0.6 | 86.8 ± 0.8 | 72.7 ± 1.7 | 82.8 ± 3.5 | 92.3 ± 1.0 |
| Qwen3.8-27B | TriAttention (4096 decode tokens) | 88.4 ± 0.5 | 79.0 ± 1.8 | 66.4 ± 0.8 | 73.0 ± 5.6 | 82.7 ± 2.3 | 92.4 ± 1.1 |
| Qwen3.6-35B-A3B | Dense bf16 (reference) | 84.8 ± 1.4 | 91.8 ± 0.6 | 79.5 ± 1.5 | 41.6 ± 4.1 | 68.5 ± 1.4 | 96.5 ± 0.1 |
| Qwen3.6-35B-A3B | Jet-QSparse, dense NVFP4 decode | 83.5 ± 1.6 | 92.2 ± 0.7 | 80.2 ± 1.9 | 40.8 ± 2.6 | 70.5 ± 0.3 | 96.5 ± 0.1 |
| Qwen3.6-35B-A3B | Jet-QSparse, rho = 0.40 | 84.5 ± 1.1 | 90.5 ± 0.7 | 75.3 ± 0.7 | 39.0 ± 5.1 | 69.2 ± 1.3 | 96.4 ± 0.1 |
| Qwen3.6-35B-A3B | Jet-QSparse, rho = 0.60 | 82.8 ± 0.5 | 91.1 ± 1.1 | 79.0 ± 0.1 | 42.7 ± 4.1 | 68.9 ± 1.1 | 96.6 ± 0.1 |
| Qwen3.6-35B-A3B | Jet-QSparse, N = 32 | 82.8 ± 1.3 | 91.2 ± 0.6 | 77.0 ± 2.1 | 43.4 ± 6.2 | 68.5 ± 1.1 | 95.7 ± 0.1 |
| Qwen3.6-35B-A3B | Jet-QSparse, N = 64 | 83.3 ± 2.2 | 91.2 ± 0.6 | 78.5 ± 0.3 | 41.2 ± 1.7 | 70.6 ± 1.6 | 96.4 ± 0.1 |
| Qwen3.6-35B-A3B | Jet-QSparse, N = 128 | 84.3 ± 0.9 | 91.6 ± 0.9 | 79.1 ± 1.0 | 41.9 ± 2.8 | 68.6 ± 1.0 | 96.5 ± 0.2 |
| Qwen3.6-35B-A3B | Quest (2048-token budget) | 82.0 ± 2.0 | 76.1 ± 2.1 | 59.6 ± 1.0 | 22.1 ± 0.6 | 19.4 ± 0.8 | 88.6 ± 0.5 |
| Qwen3.6-35B-A3B | SparQ (r = d/8, k = S/16) | 83.0 ± 0.6 | 91.1 ± 0.3 | 77.7 ± 0.8 | 40.1 ± 1.7 | 69.3 ± 0.5 | 96.6 ± 0.1 |
| Qwen3.6-35B-A3B | Loki (k_f = d_f = 0.25) | 84.3 ± 1.3 | 92.3 ± 1.0 | 77.2 ± 1.6 | 39.3 ± 4.1 | 69.3 ± 1.7 | 96.6 ± 0.1 |
| Qwen3.6-35B-A3B | TriAttention (4096 decode tokens) | 81.1 ± 1.1 | 63.7 ± 1.3 | 72.8 ± 0.6 | 41.9 ± 2.3 | 69.3 ± 1.4 | 96.6 ± 0.1 |
| Nemotron 3 Nano | Dense bf16 (reference) | 72.5 ± 2.2 | 88.9 ± 1.0 | 69.6 ± 0.6 | 4.1 ± 1.7 | 21.9 ± 1.8 | 94.3 ± 0.6 |
| Nemotron 3 Nano | Jet-QSparse, dense NVFP4 decode | 72.4 ± 0.8 | 87.9 ± 1.7 | 68.8 ± 0.7 | 4.5 ± 1.1 | 20.6 ± 3.1 | 94.1 ± 0.6 |
| Nemotron 3 Nano | Jet-QSparse, rho = 0.40 | 71.9 ± 0.6 | 86.9 ± 0.4 | 67.4 ± 0.4 | 3.7 ± 0.6 | 18.5 ± 0.6 | 93.9 ± 0.6 |
| Nemotron 3 Nano | Jet-QSparse, rho = 0.60 | 73.4 ± 3.4 | 87.2 ± 1.4 | 67.9 ± 2.2 | 4.9 ± 2.3 | 21.6 ± 1.6 | 94.1 ± 0.5 |
| Nemotron 3 Nano | Jet-QSparse, N = 32 | 71.9 ± 2.0 | 86.8 ± 2.1 | 68.4 ± 0.7 | 5.2 ± 3.4 | 19.0 ± 0.8 | 93.5 ± 0.5 |
| Nemotron 3 Nano | Jet-QSparse, N = 64 | 72.7 ± 1.8 | 86.9 ± 0.5 | 68.3 ± 1.4 | 5.2 ± 1.7 | 20.7 ± 1.7 | 93.8 ± 0.6 |
| Nemotron 3 Nano | Jet-QSparse, N = 128 | 73.1 ± 2.0 | 87.5 ± 0.6 | 68.9 ± 1.9 | 4.9 ± 0.6 | 21.2 ± 2.3 | 94.0 ± 0.7 |
| Nemotron 3 Nano | Quest (2048-token budget) | 72.4 ± 1.9 | 85.5 ± 0.8 | 67.4 ± 0.6 | 4.9 ± 1.7 | 19.3 ± 1.7 | 90.1 ± 0.4 |
| Nemotron 3 Nano | SparQ (r = d/8, k = S/16) | 71.2 ± 1.7 | 87.2 ± 0.4 | 68.6 ± 0.3 | 2.6 ± 1.7 | 17.7 ± 1.3 | 92.8 ± 1.0 |
| Nemotron 3 Nano | Loki (k_f = d_f = 0.25) | 73.4 ± 1.9 | 88.4 ± 0.7 | 68.6 ± 1.3 | 3.7 ± 3.9 | 20.5 ± 2.1 | 94.2 ± 0.8 |
| Nemotron 3 Nano | TriAttention (4096 decode tokens) | 70.7 ± 0.9 | 71.8 ± 1.0 | 59.1 ± 1.3 | 7.1 ± 1.3 | 21.6 ± 2.1 | 94.2 ± 0.8 |
| Nemotron 3.5 Lightning | Dense bf16 (reference) | 76.3 ± 2.0 | 87.6 ± 0.6 | 79.8 ± 0.9 | 24.0 ± 0.6 | 48.4 ± 0.2 | 96.2 ± 0.1 |
| Nemotron 3.5 Lightning | Jet-QSparse, dense NVFP4 decode | 77.1 ± 2.1 | 87.2 ± 0.2 | 80.1 ± 0.3 | 22.8 ± 1.7 | 48.0 ± 1.5 | 96.0 ± 0.1 |
| Nemotron 3.5 Lightning | Jet-QSparse, rho = 0.40 | 75.6 ± 1.8 | 85.5 ± 0.9 | 78.4 ± 0.6 | 21.3 ± 2.2 | 48.1 ± 1.2 | 95.9 ± 0.2 |
| Nemotron 3.5 Lightning | Jet-QSparse, rho = 0.60 | 73.1 ± 1.6 | 87.1 ± 0.8 | 78.2 ± 1.2 | 21.3 ± 2.2 | 49.2 ± 1.4 | 95.9 ± 0.1 |
| Nemotron 3.5 Lightning | Jet-QSparse, N = 32 | 75.8 ± 1.3 | 86.5 ± 0.9 | 78.6 ± 0.8 | 22.1 ± 2.8 | 46.7 ± 1.3 | 94.7 ± 0.1 |
| Nemotron 3.5 Lightning | Jet-QSparse, N = 64 | 77.6 ± 0.8 | 86.6 ± 1.7 | 79.1 ± 0.4 | 24.3 ± 1.7 | 48.8 ± 0.9 | 95.4 ± 0.1 |
| Nemotron 3.5 Lightning | Jet-QSparse, N = 128 | 75.3 ± 1.8 | 87.9 ± 0.2 | 78.9 ± 1.3 | 20.2 ± 3.0 | 49.5 ± 1.0 | 95.8 ± 0.1 |
| Nemotron 3.5 Lightning | Quest (2048-token budget) | 74.4 ± 0.8 | 85.8 ± 1.9 | 77.5 ± 0.1 | 20.6 ± 1.7 | 43.1 ± 1.0 | 94.1 ± 0.1 |
| Nemotron 3.5 Lightning | SparQ (r = d/8, k = S/16) | 75.1 ± 1.1 | 88.2 ± 0.3 | 79.0 ± 0.3 | 21.3 ± 4.1 | 38.2 ± 1.0 | 96.1 ± 0.1 |
| Nemotron 3.5 Lightning | Loki (k_f = d_f = 0.25) | 75.4 ± 3.0 | 88.1 ± 0.4 | 78.6 ± 0.3 | 26.6 ± 2.3 | 49.8 ± 1.8 | 96.1 ± 0.1 |
| Nemotron 3.5 Lightning | TriAttention (4096 decode tokens) | 72.9 ± 1.8 | 72.7 ± 1.2 | 69.4 ± 0.7 | 23.2 ± 3.9 | 47.8 ± 2.1 | 96.2 ± 0.1 |
| Qwen3.8-2.4T-A95B | Dense bf16 (reference) | 92.2 ± 0.7 | 99.3 ± 0.3 | 89.2 ± 0.4 | 82.6 ± 5.6 | n/a (future plan) | n/a (thinking-only) |
| Qwen3.8-2.4T-A95B | Jet-QSparse, dense NVFP4 decode | 91.7 ± 0.4 | 99.6 ± 0.3 | 89.2 ± 0.9 | 81.5 ± 2.4 | n/a (future plan) | n/a (thinking-only) |
| Qwen3.8-2.4T-A95B | Jet-QSparse, N = 32 | 91.7 ± 0.4 | 99.0 ± 0.3 | 88.7 ± 0.5 | 78.7 ± 1.6 | n/a (future plan) | n/a (thinking-only) |
| Qwen3.8-2.4T-A95B | Jet-QSparse, N = 64 | 92.4 ± 0.7 | 99.0 ± 0.0 | 89.6 ± 0.9 | 79.8 ± 3.2 | n/a (future plan) | n/a (thinking-only) |
| Qwen3.8-2.4T-A95B | Jet-QSparse, N = 128 | 92.7 ± 1.1 | 99.2 ± 0.0 | 90.5 ± 0.0 | 80.3 ± 0.8 | n/a (future plan) | n/a (thinking-only) |

**Notes.**
- One dense bf16 reference. 'Dense bf16 (reference)' = the bf16 runs on the frozen reference engine (10-01; Lightning dense bf16 Terminal-Bench (value changed; seed 44 rewritten 10-04: its 4 Terminal-Bench rows that had failed on the node before any model call re-run)): 6 runs on GPQA-Diamond / AIME25 / LCB / RULER (dense_s1 and dense_s1b, seeds 42-44 each; RULER decodes greedily, so the two runs at one seed are near-replicates), 3 runs on Terminal-Bench / SWE-bench (dense_s1). Every Jet-QSparse and baseline row of a model is compared with it. The baselines' earlier rows from the first baseline campaign (09-23..09-28) and that campaign's own dense bf16 reference are kept with the study's records (not part of this repository), with their provenance and how that reference differs from this one.
- Same-window control: dense_s1c = bf16 on the reference engine, Qwen3.8 SWE-bench, seeds 42-44, run in the rerun window to measure a date / sandbox effect on the single bf16 run there; pre-registered rule (md5-checked): no window effect detected (MDD80 2.38 points): dense_s1 stays the single reference (dense_s1c 83.1 ± 2.1, dense_s1 82.7 ± 3.7).
- Error bar = sample standard deviation across runs; Jet-QSparse and the baselines: 3 seeds (42-44).
- Scoring: GPQA-Diamond 198 questions (1 sample); AIME25 30 problems x 16 samples (mean accuracy); LiveCodeBench v6 = release_v6 problems dated 2024-08..2025-05, 454 (1 sample, every test must pass); Terminal-Bench 2.1 pass@1 over 89 tasks; SWE-bench Verified resolved / 500; RULER 13 tasks x 32K / 128K / 256K x 100 (mean of the 39 cell scores, 0-100). On the agentic benchmarks a task without a passing verified row counts as failed, including SWE-bench's zero-token rows and 7 Terminal-Bench rows lost to sandbox errors before any model call (Lightning SparQ seed 42); the 8 rows of that kind that the Lightning dense bf16 (seed 44: 4) and Lightning N = 32 (seed 42: 4) runs had were re-run on their engines on 10-04 and count as model attempts. The same node incidents also ended Terminal-Bench tasks after the first model call; these count as failures and were not re-run: Lightning dense bf16 seed 44: 8, N = 32 seed 42: 14, SparQ seed 42: 19. 3 Terminal-Bench rows of the table's runs had a score that the node or the harness, not a test, had set: Qwen3.8 rho 0.40 seed 42 rstan-to-pystan (scored 0 after its verifier's download of its test runner failed; 0 -> 1); Lightning N = 32 seed 42 sanitize-git-repo (scored by the harness's exit-code fallback after its verifier hit a node error; 1 -> 0); Lightning SparQ seed 42 multi-source-data-merger (scored 0 after its verifier hit a node error and ran no test; 0 -> 1); they were re-run on their engines on 10-04 / 10-05 (the verifier-failure rule: every row scored by the exit-code fallback or by a verifier that failed on the node, its storage or a download was re-run, passes and fails alike) and count as scored by their tests. 23 more rows of the table's runs have no test result for a reason the verifier-failure rule leaves to the agent or the test and count as scored, not re-run: pip refusing to install the test runner (PEP 668) Nano 9; dpkg locks held by the agent's own apt-get Nano 1, Lightning 1; configure-git-webserver DNS / connect failures of the agent's own dnsmasq Qwen3.6 5; verifier time-outs (test_exit_code -1, the test's own run time) Nano 4, Lightning 3. One of them is a pass: Lightning dense bf16 seed 42 pytorch-model-cli (a verifier time-out).
- Lossless criterion (the study's rule): no detected loss vs dense bf16 on GPQA-Diamond, AIME25, LCB, Terminal-Bench and SWE-bench with the paired item-level test; the per-cell verdicts of the Jet-QSparse rows are in "Verdicts of the paired tests" below, not in this table. The baseline rows are tested against the same reference with the same test (one Benjamini-Hochberg correction over their 80 non-RULER contrasts, RULER separately); their verdicts are the second table of that section; the lossless criterion is Jet-QSparse's.
- Baselines at their papers' operating points (examples/jet_qsparse/configs/methods/*.yaml): Quest, 2048 tokens attended per (sequence, KV head) per decode step (first two attention layers dense); SparQ, compression 1/8: r = head_dim / 8 query components rank the keys, exact attention over the top k = S / 16 positions; Loki, k_f = d_f = 0.25 (PCA-rotated keys, top 25% positions by a 25%-dimension approximate score); TriAttention, KV eviction keeping 4096 decode tokens per head (prompt pinned). All four are decode-only, with dense prefill. Their rows are the single-reference rerun: arms quest_b2048_s1, sparq_c8_s1, loki_k25_d25_s1, tri_b4096_s1 on the reference engine with the reference's harness and seeds, finished 10-03 / 10-04. Their fragments are byte-identical copies of the campaign's (checked at render time: 4 of 4 <base>_s1.yaml fragments of the rerun byte-identical to <base>.yaml; the method_yaml of all 628 run_config.json files of the finished rerun cells equals the campaign fragment), so the operating points are the campaign's. TriAttention runs the reference engine's default compaction, the hole-filling mover with the streamed scorer: its kept set is identical to the campaign's shift mover up to ties and its scores are bit-identical (doc/TriAttention.md section 6). TriAttention's budget counts only the tokens generated within one request (an agent's history is re-sent as the prompt and pinned), so it evicts only in requests that generate at least 4,224 tokens (its first round fires once 4,096 + 128 decode tokens are cached; doc/TriAttention.md 2.5): on SWE-bench in 10.0% / 0.1% / 5.0% / 0.0% of Qwen3.8 / Qwen3.6 / Nano / Lightning requests (31.8% / 1.2% / 39.4% / 0.6% of their generated tokens follow an eviction round), on Terminal-Bench in 15.9% / 10.9% / 15.6% / n/a (39.2% / 50.0% / 57.9% / n/a of the tokens) (seed 42; n/a = traffic log incomplete); it is effectively dense (under 5% of the generated tokens follow an eviction round) on Qwen3.6 / Lightning SWE-bench.
- Engines: Jet-QSparse rows on the frozen final engine (10-02; Qwen3.8 rho 0.40 Terminal-Bench (value changed; seed 42 rewritten 10-05: its rstan-to-pystan (scored 0 after its verifier's download of its test runner failed) re-run and scored by its tests, verifier-failure rule); Lightning N = 32 Terminal-Bench (value changed; seed 42 rewritten 10-04: its 4 Terminal-Bench rows that had failed on the node before any model call re-run, and its sanitize-git-repo (scored by the harness's exit-code fallback after its verifier hit a node error) re-run and scored by its tests, verifier-failure rule)); the dense bf16 reference on the frozen reference engine (10-01; Lightning dense bf16 Terminal-Bench (value changed; seed 44 rewritten 10-04: its 4 Terminal-Bench rows that had failed on the node before any model call re-run)); the baseline rows on the reference engine too (the rerun, finished 10-03 / 10-04; Lightning SparQ Terminal-Bench (value changed; seed 42 rewritten 10-05: its multi-source-data-merger (scored 0 after its verifier hit a node error and ran no test) re-run and scored by its tests, verifier-failure rule)).
- Settings: within each model and benchmark all rows use the same harness configuration, sampling settings (the model's profile on the grids, greedy RULER, T 0.6 / top-p 0.95 / top-k 20 with 16K tokens per call on Terminal-Bench / SWE-bench), max context (max_seq_len 262,144) and the strict tool-call / reasoning parsers. The campaign rows (kept with the study's records) had one exception, which the rerun removes: on Qwen3.6 and Nemotron 3 Nano SWE-bench they were served with the lenient parsers of an earlier engine build. Lenient parsing yields fewer responses without a parsed tool call (seed 42, dense bf16: Nano 6.0% lenient vs 12.0% strict, Qwen3.6 1.4% lenient vs 3.8% strict); every row here is on the strict side (Jet-QSparse: Nano 13.2-14.1%, Qwen3.6 3.8-4.5%; the rerun baselines, Quest / SparQ / Loki / TriAttention: Nano 13.9% / 12.0% / 12.5% / 12.9%, Qwen3.6 5.9% / 4.8% / 4.1% / 3.8%).
- Checked extremes: Quest's Qwen3.8 SWE-bench 4.7 is what the runs scored (500 graded rows per seed, 22-24 resolved; seed 42: 467 patches fail the tests, 9 zero-token rows, median 54 min and 19.3M tokens per instance vs 16 min / 2.4M for dense bf16). Runaway generations: TriAttention's AIME25 samples reach the 256K cap at 20.4% / 30.6% / 4.2% / 0.1% (Qwen3.8 / Qwen3.6 / Nano / Lightning; dense bf16 at most 1.0%). SparQ's Lightning SWE-bench is broken tool-call syntax (47.3-51.8% of its responses carry no parsed tool call (seeds 42-44; dense bf16 S1 0.3-0.8%; the campaign runs 52.2-55.2%)). The ± 0.0 cells (Qwen3.8 rho 0.60 LCB 399 / 454 in every seed) are equal per-seed totals with different per-item outcomes, not repeated runs. Nano's Terminal-Bench is at the floor (0-8 of 89 tasks per seed; a third of its requests overflow the 256K context).
- Independent check: the dense bf16 and Jet-QSparse cells (all but the cells named next) were recomputed from the raw result files by separate code (the 10-03 09:43 table, frozen for the check): 0 mismatches; changed since that check and recomputed again (verifier-failure regeneration: the independent recheck re-run after the verifier-failure Terminal-Bench re-run, own code: 156 Table 1 cells, 108 extra cells, 96 baseline (B10) contrasts, the control; 0 mismatches): Qwen3.8 rho 0.40 Terminal-Bench (value changed; seed 42 rewritten 10-05); Lightning dense bf16 Terminal-Bench (value changed; seed 44 rewritten 10-04); Lightning N = 32 Terminal-Bench (value changed; seed 42 rewritten 10-04); the rerun baseline cells were recomputed independently (verifier-failure regeneration: the independent recheck re-run after the verifier-failure Terminal-Bench re-run, own code: 156 Table 1 cells, 108 extra cells, 96 baseline (B10) contrasts, the control; 0 mismatches).
- Qwen3.8-2.4T-A95B rows (Qwen/Qwen3.8-2.4T-A95B-FP8, the Qwen FP8 checkpoint for every row; dense bf16 = a bf16 KV cache on those weights): one dense bf16 reference, its first row; dense bf16 on GPQA-Diamond / AIME25 / LCB = the 4 pooled runs dense_s1 (seeds 42-43) + dense_s1b (run seeds 142-143, independent request seeds), on Terminal-Bench = dense_s1 (2 runs); Jet-QSparse arms 2 seeds (42-43); the registered two-seed run design, 52 runs; an SD over 2 runs (every Jet-QSparse cell, dense bf16 on Terminal-Bench) has 1 degree of freedom; the 6 slot-44 bf16 grid runs (dense_s1 seed 44 and dense_s1b run seed 144 on GPQA / AIME25 / LCB) are runs of the design outside the bf16 reference (the design's bf16 grid reference: 'four' runs): the coverage audit counts them; they enter no Table 1 cell, contrast or diagnostic; the error-bar note above gives the four study models' seeds; 8-node copies (mesh adp32), the frozen final engine; RULER is not run on this model (thinking-only). SWE-bench Verified is not run on this model in this study (moved to a future plan on 2026-10-18, as registered with the run design): its cells read n/a (future plan), and no 2.4T result is a lossless verdict in the sense of the lossless criterion; the family covers the four benchmarks run (16 contrasts, one BH over 16). Table 1 rule of this model registered on 2026-10-19 (the earlier two-seed Table 1 rule, unchanged for every measured cell, plus the SWE-bench cell; registered after the 2026-10-16 early read of the grid cells); the dense bf16 Terminal-Bench cell's seed-42 run was read on 2026-10-18, before that registration; cells from the final Table 1 file of this model (status FINAL, coverage audit PASS), verdicts from its final family file (status FINAL). Independent recheck: 0 mismatches.
- Generated 2026-10-20 14:35 PDT by the authors' Table 1 generator in single-reference mode (read-only on the result files).
<!-- TABLE1:END -->

**The Qwen3.8-2.4T-A95B rows** and their note were added to the generated table from that model's final analysis files
(section 7.6); the block above is a copy of that table.

**Errata (2026-10-28).** Under the registered Terminal-Bench rule P, three Qwen3.8-27B Terminal-Bench cells of the table
above (Jet-QSparse N = 64 and N = 128, Loki) and the affected paired readings are corrected in
[`accepted_results_errata.md`](accepted_results_errata.md), which supersedes the values quoted here; no verdict label
changes.

**Conventions of Table 1.** These hold whatever the numbers.

- **Cells.** Each cell is the mean over runs ± the sample standard deviation across runs. On the four study models:
  - Jet-QSparse rows and baselines: 3 seeds (42, 43, 44);
  - dense bf16 on GPQA-Diamond, AIME25, LCB v6 and RULER: 6 runs, two runs per seed on the same engine (independent
    samples on GPQA / AIME25 / LCB; near-replicates on greedy RULER);
  - dense bf16 on Terminal-Bench 2.1 and SWE-bench Verified: 3 runs.
- **Cells of the Qwen3.8-2.4T-A95B rows** (every row on the Qwen FP8 checkpoint; dense bf16 = a bf16 KV cache on those
  weights; section 7.1):
  - Jet-QSparse rows: 2 seeds (42, 43);
  - dense bf16 on GPQA-Diamond, AIME25 and LCB v6: 4 runs, `dense_s1` at seeds 42-43 and `dense_s1b` at run seeds
    142-143 (independent request seeds);
  - dense bf16 on Terminal-Bench 2.1: 2 runs (`dense_s1`, seeds 42-43);
  - an SD over 2 runs (every Jet-QSparse cell, dense bf16 on Terminal-Bench) has 1 degree of freedom;
  - SWE-bench Verified is not run on this model (moved to a future plan on 2026-10-18): its cells read n/a (future
    plan). RULER is not run either (a thinking-only model): n/a (thinking-only). The model has no baseline or rho rows.
- **Reference.** One dense bf16 reference per model; the rows' engines differ only in the method's own code. On the
  four study models the dense reference and the baselines ran on the reference engine, the Jet-QSparse rows on the
  final engine; on Qwen3.8-2.4T-A95B every row, dense bf16 included, ran on the final engine (section 7.1). The two
  engines differ only in the Jet-QSparse package, its config fields, and a weight-load hook that is a no-op without
  `transform_fold`. The reference ran two days before the baselines; a pre-registered repeat of dense bf16 on Qwen3.8
  SWE-bench in the baselines' window differs from it by +0.67 points (95% CI -0.99 to +2.34, p = 0.48; the only cell
  with such a control), so one reference serves every row.
- **Scoring.**
  - GPQA-Diamond: 198 questions, 1 sample.
  - AIME25: 30 problems x 16 samples.
  - LCB v6: 454 problems dated 2024-08..2025-05, 1 sample; every test must pass.
  - Terminal-Bench 2.1: pass@1 over 89 tasks.
  - SWE-bench Verified: resolved / 500.
  - RULER: 13 tasks x 32K / 128K / 256K x 100 rows, the mean of the 39 cell scores. RULER is a long-context diagnostic.
- **No statistics in the table.** It has no delta or confidence-interval columns and no significance marks.
- **Lossless criterion.** "No detected loss" against dense bf16 on GPQA-Diamond, AIME25, LCB v6, Terminal-Bench 2.1 and
  SWE-bench Verified, with a paired item-level test (problem-clustered sign-flip permutation test; Benjamini-Hochberg
  over the non-RULER contrasts):
  - loss detected = p < 0.05 and q < 0.10;
  - p < 0.05 alone = nominal;
  - otherwise no detected loss, stated with its minimum detectable difference (MDD80).
- **Qwen3.8-2.4T-A95B.** SWE-bench Verified was not run on this model, so no row of it has a verdict under the
  criterion above. On this model a row with none of its four cells below bf16 at p < 0.05 reads "no detected loss on
  the four benchmarks run (GPQA-Diamond, AIME25, LCB v6, Terminal-Bench 2.1; SWE-bench Verified not run: future plan)",
  always with the MDD80 of each cell. The test is the same, with one Benjamini-Hochberg correction of the model's own
  over its 16 contrasts (the four Jet-QSparse rows x the four benchmarks run).
- **Where the statistics are.** Not in the table. The verdict of every row follows below; every contrast, with its
  per-seed values, is in the authors' evidence appendix, which is not part of this repository (Qwen3.8-2.4T-A95B: the
  paired deltas of its 16 contrasts are listed below).

### Verdicts of the paired tests

<!-- VERDICTS:BEGIN -->
Generated by the authors' verdict generator from its verdict file of 2026-10-05T13:21:09-0700, filled in on 2026-10-05 16:42 PDT and checked against the cells of Table 1 as it then stood. The copy of Table 1 above adds the Qwen3.8-2.4T-A95B rows and leaves those cells unchanged; the verdict file of 2026-10-20T14:36:16-0700, which adds that model's family, gives the two tables below line for line.

Verdict of a row = its five cells against dense bf16: *loss detected* if a cell is below bf16 with p < 0.05 and q < 0.10; *nominal only* if cells are below at p < 0.05 but none at q < 0.10; otherwise *no detected loss*, which bounds a loss only by the MDD80 of each cell (the smallest difference the test detects with 80% power). Deltas are in points.

**Jet-QSparse rows** (120 contrasts in one Benjamini-Hochberg correction). 16 of the 24 configurations show no detected loss on all five benchmarks, 7 have nominal cells only, and 1 has a detected loss. Above bf16: 5 cells at p < 0.05, 0 at q < 0.10. RULER, with its own correction and no say in the verdict: 13 of 24 contrasts below bf16 and 4 above at q < 0.10.

| Model | Method | Verdict on the five benchmarks | Cells below dense bf16 at p < 0.05: delta [95% CI], p, q | MDD80 of its cells, points: GPQA / AIME25 / LCB / Terminal-Bench / SWE-bench |
|---|---|---|---|---|
| Qwen3.8-27B | Jet-QSparse, dense NVFP4 decode | no detected loss | none | 2.4 / 1.0 / 2.1 / 7.1 / 2.4 |
| Qwen3.8-27B | Jet-QSparse, rho = 0.40 | no detected loss | none | 2.3 / 0.9 / 2.2 / 7.4 / 2.6 |
| Qwen3.8-27B | Jet-QSparse, rho = 0.60 | no detected loss | none | 2.4 / 0.9 / 2.3 / 8.2 / 2.5 |
| Qwen3.8-27B | Jet-QSparse, N = 32 | no detected loss | none | 2.4 / 0.9 / 2.1 / 8.4 / 2.4 |
| Qwen3.8-27B | Jet-QSparse, N = 64 | no detected loss | none | 2.0 / 1.2 / 2.4 / 8.6 / 2.6 |
| Qwen3.8-27B | Jet-QSparse, N = 128 | no detected loss | none | 1.7 / 0.8 / 2.2 / 8.2 / 2.7 |
| Qwen3.6-35B-A3B | Jet-QSparse, dense NVFP4 decode | no detected loss | none | 3.1 / 0.8 / 2.4 / 7.0 / 2.3 |
| Qwen3.6-35B-A3B | Jet-QSparse, rho = 0.40 | loss detected | LCB -4.15 [-6.12, -2.19], p 0.0001, q 0.012 (detected) | 3.0 / 2.1 / 2.8 / 7.4 / 2.5 |
| Qwen3.6-35B-A3B | Jet-QSparse, rho = 0.60 | no detected loss | none | 3.3 / 1.6 / 2.4 / 7.5 / 2.1 |
| Qwen3.6-35B-A3B | Jet-QSparse, N = 32 | nominal only | LCB -2.46 [-4.38, -0.54], p 0.014, q 0.17 (nominal) | 3.0 / 2.7 / 2.7 / 7.2 / 2.3 |
| Qwen3.6-35B-A3B | Jet-QSparse, N = 64 | no detected loss | none | 3.3 / 1.4 / 2.6 / 7.7 / 2.4 |
| Qwen3.6-35B-A3B | Jet-QSparse, N = 128 | no detected loss | none | 3.0 / 1.4 / 2.5 / 7.7 / 2.2 |
| Nemotron 3 Nano | Jet-QSparse, dense NVFP4 decode | no detected loss | none | 4.3 / 1.4 / 2.2 / 4.4 / 3.0 |
| Nemotron 3 Nano | Jet-QSparse, rho = 0.40 | nominal only | AIME25 -1.98 [-3.70, -0.40], p 0.011, q 0.17 (nominal); LCB -2.20 [-3.68, -0.73], p 0.003, q 0.11 (nominal); SWE-bench -3.40 [-5.58, -1.22], p 0.003, q 0.11 (nominal) | 3.9 / 2.4 / 2.1 / 4.1 / 3.1 |
| Nemotron 3 Nano | Jet-QSparse, rho = 0.60 | nominal only | AIME25 -1.70 [-3.26, -0.16], p 0.032, q 0.27 (nominal); LCB -1.69 [-3.22, -0.15], p 0.037, q 0.30 (nominal) | 3.9 / 2.2 / 2.2 / 5.2 / 3.0 |
| Nemotron 3 Nano | Jet-QSparse, N = 32 | nominal only | SWE-bench -2.93 [-5.08, -0.79], p 0.010, q 0.16 (nominal) | 4.1 / 3.3 / 2.4 / 4.8 / 3.1 |
| Nemotron 3 Nano | Jet-QSparse, N = 64 | nominal only | AIME25 -1.98 [-3.77, -0.37], p 0.009, q 0.16 (nominal) | 4.5 / 2.4 / 2.2 / 4.6 / 2.9 |
| Nemotron 3 Nano | Jet-QSparse, N = 128 | no detected loss | none | 3.8 / 2.2 / 2.2 / 4.7 / 3.0 |
| Nemotron 3.5 Lightning | Jet-QSparse, dense NVFP4 decode | no detected loss | none | 3.5 / 1.3 / 2.0 / 6.1 / 3.0 |
| Nemotron 3.5 Lightning | Jet-QSparse, rho = 0.40 | nominal only | AIME25 -2.12 [-3.79, -0.46], p 0.007, q 0.16 (nominal) | 3.4 / 2.4 / 2.1 / 7.3 / 2.9 |
| Nemotron 3.5 Lightning | Jet-QSparse, rho = 0.60 | nominal only | GPQA -3.20 [-5.82, -0.58], p 0.019, q 0.19 (nominal) | 3.7 / 1.6 / 2.2 / 5.9 / 2.9 |
| Nemotron 3.5 Lightning | Jet-QSparse, N = 32 | no detected loss | none | 3.6 / 2.1 / 1.8 / 7.9 / 2.9 |
| Nemotron 3.5 Lightning | Jet-QSparse, N = 64 | no detected loss | none | 3.8 / 2.0 / 2.2 / 6.2 / 2.8 |
| Nemotron 3.5 Lightning | Jet-QSparse, N = 128 | no detected loss | none | 3.8 / 1.5 / 2.0 / 6.8 / 3.0 |

**Baseline rows**, tested against the same reference with the same test (80 contrasts in one Benjamini-Hochberg correction). 5 of the 16 rows show no detected loss on all five benchmarks, 0 have nominal cells only, and 11 have a detected loss.

| Model | Method | Verdict on the five benchmarks | Cells below dense bf16 at p < 0.05: delta [95% CI], p, q | MDD80 of its cells, points: GPQA / AIME25 / LCB / Terminal-Bench / SWE-bench |
|---|---|---|---|---|
| Qwen3.8-27B | Quest (2048-token budget) | loss detected | LCB -5.18 [-7.16, -3.19], p 0.0001, q 0.0006 (detected); Terminal-Bench -42.32 [-50.79, -34.04], p 0.0001, q 0.0006 (detected); SWE-bench -78.21 [-81.25, -75.16], p 0.0001, q 0.0006 (detected) | 2.5 / 2.0 / 2.8 / 12.0 / 4.4 |
| Qwen3.8-27B | SparQ (r = d/8, k = S/16) | no detected loss | none | 2.3 / 1.3 / 2.4 / 7.4 / 2.6 |
| Qwen3.8-27B | Loki (k_f = d_f = 0.25) | no detected loss | none | 2.1 / 1.5 / 2.0 / 8.1 / 2.5 |
| Qwen3.8-27B | TriAttention (4096 decode tokens) | loss detected | AIME25 -19.97 [-31.70, -8.33], p 0.0002, q 0.0009 (detected); LCB -20.30 [-23.61, -17.03], p 0.0001, q 0.0006 (detected) | 2.9 / 16.7 / 4.7 / 7.6 / 2.4 |
| Qwen3.6-35B-A3B | Quest (2048-token budget) | loss detected | GPQA -2.78 [-5.19, -0.35], p 0.027, q 0.085 (detected); AIME25 -15.69 [-24.83, -6.65], p 0.0001, q 0.0006 (detected); LCB -19.86 [-22.77, -16.96], p 0.0001, q 0.0006 (detected); Terminal-Bench -19.48 [-25.58, -13.33], p 0.0001, q 0.0006 (detected); SWE-bench -49.07 [-52.82, -45.31], p 0.0001, q 0.0006 (detected) | 3.5 / 13.0 / 4.2 / 8.8 / 5.4 |
| Qwen3.6-35B-A3B | SparQ (r = d/8, k = S/16) | no detected loss | none | 3.6 / 2.5 / 2.6 / 8.0 / 2.5 |
| Qwen3.6-35B-A3B | Loki (k_f = d_f = 0.25) | loss detected | LCB -2.24 [-4.09, -0.38], p 0.020, q 0.066 (detected) | 3.5 / 0.9 / 2.7 / 5.6 / 2.3 |
| Qwen3.6-35B-A3B | TriAttention (4096 decode tokens) | loss detected | GPQA -3.62 [-6.38, -0.87], p 0.011, q 0.040 (detected); AIME25 -28.12 [-39.77, -16.67], p 0.0001, q 0.0006 (detected); LCB -6.64 [-8.95, -4.35], p 0.0001, q 0.0006 (detected) | 3.9 / 16.5 / 3.3 / 6.9 / 2.5 |
| Nemotron 3 Nano | Quest (2048-token budget) | loss detected | AIME25 -3.44 [-5.97, -0.89], p 0.001, q 0.006 (detected); LCB -2.20 [-3.82, -0.58], p 0.009, q 0.035 (detected); SWE-bench -2.60 [-4.52, -0.68], p 0.010, q 0.037 (detected) | 4.1 / 3.6 / 2.3 / 4.0 / 2.7 |
| Nemotron 3 Nano | SparQ (r = d/8, k = S/16) | loss detected | SWE-bench -4.20 [-6.35, -2.07], p 0.0003, q 0.001 (detected) | 4.1 / 2.8 / 2.1 / 3.5 / 3.1 |
| Nemotron 3 Nano | Loki (k_f = d_f = 0.25) | no detected loss | none | 4.0 / 1.5 / 2.2 / 3.8 / 2.9 |
| Nemotron 3 Nano | TriAttention (4096 decode tokens) | loss detected | AIME25 -17.12 [-26.24, -8.12], p 0.0002, q 0.0009 (detected); LCB -10.50 [-12.82, -8.18], p 0.0001, q 0.0006 (detected) | 4.3 / 12.9 / 3.3 / 5.3 / 3.0 |
| Nemotron 3.5 Lightning | Quest (2048-token budget) | loss detected | LCB -2.31 [-4.04, -0.59], p 0.009, q 0.035 (detected); SWE-bench -5.27 [-7.61, -2.95], p 0.0001, q 0.0006 (detected) | 4.2 / 2.6 / 2.5 / 8.2 / 3.3 |
| Nemotron 3.5 Lightning | SparQ (r = d/8, k = S/16) | loss detected | SWE-bench -10.20 [-12.82, -7.56], p 0.0001, q 0.0006 (detected) | 3.5 / 1.8 / 2.2 / 6.6 / 3.8 |
| Nemotron 3.5 Lightning | Loki (k_f = d_f = 0.25) | no detected loss | none | 3.7 / 1.3 / 2.0 / 6.9 / 2.9 |
| Nemotron 3.5 Lightning | TriAttention (4096 decode tokens) | loss detected | GPQA -3.37 [-5.99, -0.73], p 0.013, q 0.043 (detected); AIME25 -14.90 [-24.11, -5.76], p 0.0002, q 0.0009 (detected); LCB -10.39 [-12.57, -8.22], p 0.0001, q 0.0006 (detected) | 3.8 / 13.1 / 3.1 / 6.2 / 2.9 |
<!-- VERDICTS:END -->

**Qwen3.8-2.4T-A95B rows**, the registered family `q24t_f16`: the four Jet-QSparse rows against dense bf16 on
GPQA-Diamond, AIME25, LCB v6 and Terminal-Bench 2.1, 16 contrasts in one Benjamini-Hochberg correction of their own
(SWE-bench Verified not run: future plan). Taken from the verdict file of 2026-10-20T14:36:16-0700, rendered from the
FINAL family file of this model. That file was written on 2026-10-20 at 14:04 PDT, after the coverage audit had found
all 52 runs of the design; the independent recheck of every cell and contrast found 0 mismatches. The test is the one above, with 10,000 seeded sign
flips at the registered seeds. Items are (seed, problem / task) pairs at seed slots 42 and 43; the GPQA-Diamond /
AIME25 / LCB v6 reference is the per-item mean of `dense_s1` and `dense_s1b`, the Terminal-Bench reference `dense_s1`.
This part sits outside the two generated blocks above: it was copied from those files, not generated into this
document.

4 of the 4 configurations show no detected loss on the four benchmarks run (GPQA-Diamond, AIME25, LCB v6,
Terminal-Bench 2.1; SWE-bench Verified not run: future plan). No cell is below or above dense bf16 at p < 0.05, and the
smallest q is 0.93.

| Model | Method | Verdict on the benchmarks run | Cells below dense bf16 at p < 0.05: delta [95% CI], p, q | MDD80 of its cells, points: GPQA / AIME25 / LCB / Terminal-Bench (SWE-bench Verified: n/a (future plan)) |
|---|---|---|---|---|
| Qwen3.8-2.4T-A95B | Jet-QSparse, dense NVFP4 decode | no detected loss on the four benchmarks run (SWE-bench Verified not run) | none | 2.6 / 0.8 / 2.0 / 6.8 |
| Qwen3.8-2.4T-A95B | Jet-QSparse, N = 32 | no detected loss on the four benchmarks run (SWE-bench Verified not run) | none | 2.5 / 0.8 / 2.4 / 8.4 |
| Qwen3.8-2.4T-A95B | Jet-QSparse, N = 64 | no detected loss on the four benchmarks run (SWE-bench Verified not run) | none | 2.1 / 1.0 / 2.2 / 9.0 |
| Qwen3.8-2.4T-A95B | Jet-QSparse, N = 128 | no detected loss on the four benchmarks run (SWE-bench Verified not run) | none | 2.5 / 0.4 / 2.3 / 7.7 |

- **The paired deltas** (Jet-QSparse - dense bf16, points; dense NVFP4 decode / N = 32 / N = 64 / N = 128):
  GPQA-Diamond -0.51 / -0.51 / +0.25 / +0.51; AIME25 +0.26 / -0.36 / -0.36 / -0.16; LCB v6 +0.06 / -0.50 / +0.50 /
  +1.38; Terminal-Bench 2.1 -1.12 / -3.93 / -2.81 / -2.25. The smallest p of the 16 is 0.098 (N = 128 on LCB v6, above
  bf16).
- **Terminal-Bench 2.1.** The Jet-QSparse means are 1.1-3.9 points below bf16 (81.5 / 78.7 / 79.8 / 80.3 against 82.6),
  none detected (p 0.25-0.81; MDD80 6.8-9.0). With two seeds a Terminal-Bench loss smaller than about 7-9 points can go
  undetected.
- **AIME25** is at its ceiling on this model (bf16 99.3; 4-5 of the 30 problems informative), so its small MDD80s
  reflect saturation rather than a sharp test.
- **LCB v6 and attention-DP.** These contrasts compare the arms on the same 8-node mesh, so they measure the deployed
  configuration directly. On Qwen3.6-35B-A3B the attention-DP validation did not show that the method's effect on
  LCB v6 is the same under attention-DP as on one GPU (the effect under attention-DP minus the effect on one GPU,
  pooled over the four arms: -2.39 points, 90% CI -4.35 to -0.43 against the equivalence margin 4.2; p 0.048, nominal;
  `doc/JetQSparse.md` section 6). Read this model's LCB v6 cells with that open point in mind.
- **Power.** With 16 contrasts a lone loss of exactly its MDD80 is detected about 53% of the time, and 80% power needs
  1.28 x MDD80. A contrast pairs two seeds, so its MDD80 is about 1.22x that of a three-seed design.
- **Beside the verdicts (they decide none).** The two bf16 replicates against each other (`dense_s1b` - `dense_s1` at
  seed slots 42-43): GPQA-Diamond +0.00, AIME25 -0.31, LCB v6 -0.55 points (p 1.00 / 0.88 / 0.62). No verdict changes
  without the 28 Terminal-Bench items on which an episode of some row ended at its time limit, nor under one correction
  over the study's 120 final-method contrasts plus these 16.
- **Registration order.** The two-seed run design was registered on 2026-10-12, before the fan-out;
  its dense bf16 grid reference of 4 runs per grid was chosen at about 19:30 PDT that day, after the registered pilot
  reading and with the bf16 grid runs' scores known. That choice changes only the three dense bf16 grid cells and the
  replicate comparison above, no contrast, p, q, MDD80 or verdict. The Terminal-Bench-only run design, this family of
  16 and its Table 1 rule were registered on 2026-10-19: after the 42 grid runs had been read early
  (2026-10-16; every grid p >= 0.05, so no grid verdict depends on the family size) and dense bf16's Terminal-Bench
  seed-42 run had been read (2026-10-18), and 1200 min after the first Jet-QSparse Terminal-Bench task had started.
  Two Jet-QSparse Terminal-Bench runs had started by then, one of them finished; no row of them had been read. The
  readers of this design were registered on 2026-10-20, before the final reading. Under the registered
  alternative (m = 20, the four SWE-bench contrasts at p = 1) every q would be min(1, 1.25 q): no verdict would differ.

## 2. Decode speed

Sections 2-5 are the four study models, one GPU per arm; Qwen3.8-2.4T-A95B, served on 8-node copies, is in section 7.

**Protocol.** One GB300 per arm, TP1, KV manager V2, no block reuse, CUDA graphs (padding, batch <= 64),
max_num_tokens 262,144, pool fraction 0.85; 128-token pages for Jet-QSparse, 32-token pages for dense bf16; real-text
prompts (RULER's Gutenberg haystack). Measured on 2026-10-02 on the frozen final engine (section 6).

- **Jobs.** Four arms per job, and every job carries its own dense bf16 arm. Every arm ran in two replicate jobs, on
  different nodes in 15 of 16 job pairs.
- **TPOT** = (last - first token) / (OSL - 1) of the request prefilled last: the pure decode step at batch B and context
  about ISL.
- **Cells:**
  - 32K x 32: ISL 32,768, OSL 1,024, batch 32;
  - 128K x 16;
  - 1K -> 16K x 64: ISL 1,024, OSL 16,384, batch 64;
  - 250K x 4: OSL 512.

Dense bf16, absolute TPOT in ms (mean over the model's 8 jobs):

| model | 32K x 32 | 128K x 16 | 1K -> 16K x 64 | 250K x 4 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B | 20.09 | 28.26 | 17.43 | 18.30 |
| Qwen3.6-35B-A3B | 9.88 | 11.34 | 11.28 | 6.45-6.50 (a) |
| Nemotron 3 Nano | 8.77 | 7.93 | 8.23 (d) | 4.52 |
| Nemotron 3.5 Lightning | 8.88 | 7.90 | 10.00 | 4.49 |

Final arms, TPOT x the same job's dense bf16 (> 1 = faster; mean of the two replicates):

| model | arm | 32K x 32 | 128K x 16 | 1K -> 16K x 64 | 250K x 4 |
|---|---|---:|---:|---:|---:|
| Qwen3.8-27B | dense NVFP4 | 1.28 | 1.50 | 1.14 | 1.27 |
| | rho = 0.40 | 1.46 | 1.97 | 1.14 | 1.52 |
| | rho = 0.60 | 1.42 | 1.89 | 1.11 | 1.48 |
| | N = 32 | 1.44 | 1.98 | 1.13 | 1.56 |
| | N = 64 | 1.38 | 1.94 | 1.08 | 1.54 |
| | N = 128 | 1.28 | 1.87 | 1.03 | 1.53 |
| Qwen3.6-35B-A3B | dense NVFP4 | 1.13 (c) | 1.36 | 1.07 | 1.24 |
| | rho = 0.40 | 1.18 (c) | 1.58 | 1.06 | 1.37 |
| | rho = 0.60 | 1.21 (c) | 1.55 | 1.06 | 1.34 |
| | N = 32 | 1.19 | 1.59 | 1.03 | 1.41 (a) |
| | N = 64 | 1.16 | 1.57 | 1.01 | 1.43 (a) |
| | N = 128 | 1.12 | 1.53 | 0.99 | 1.41 (a) |
| Nemotron 3 Nano | dense NVFP4 | 1.01 | 1.04 | 1.00 (d) | 1.02 |
| | rho = 0.40 | 1.02 | 1.13 | 0.95 (d) | 1.09 |
| | rho = 0.60 | 1.01 | 1.11 | 0.95 (d) | 1.06 |
| | N = 32 | 1.03 | 1.13 | 0.97 (d) | 1.08 |
| | N = 64 | 1.02 | 1.11 | 0.98 (d) | 1.09 |
| | N = 128 | 1.00 | 1.12 | 0.95 (d) | 1.08 |
| Nemotron 3.5 Lightning | dense NVFP4 | 1.01 | 1.03 | 0.99 | 1.01 |
| | rho = 0.40 | 1.02 | 1.12 | 0.97 | 1.07 |
| | rho = 0.60 | 1.02 | 1.09 | 0.97 | 1.05 |
| | N = 32 | 1.02 | 1.14 | 0.98 | 1.08 |
| | N = 64 | 1.02 | 1.13 | 0.97 | 1.08 |
| | N = 128 | 1.00 | 1.11 | 0.96 | 1.07 |

Outside the three footnoted cells the two replicates agree within ±0.03x. The footnoted cells:

- (a) Qwen3.6 250K x 4: one dense bf16 run took 8.50 ms, against 6.45-6.50 ms in the other 7 jobs. The clean replicate
  is quoted, and the absolute row gives the range of the 7 normal jobs.
- (c) Qwen3.6 32K x 32: one replicate of these three arms ran slow, with the same dense bf16 as the other replicate. The
  other replicate is quoted.
- (d) Nano 1K -> 16K x 64: one dense bf16 run is an outlier (7.37 ms against 7.86-8.33 ms), and the arms' own TPOT
  differs by 2.5-10.6% between replicates. Quoted is each arm's mean over its replicates against the median dense bf16
  of the other 7 jobs (8.23 ms). Read this cell to about ±5%.

**Why the models differ.** Attention is 69% / 54% / 24% / 24% of the dense bf16 decode step at 128K x 16 (Qwen3.8 /
Qwen3.6 / Nano / Lightning). On the Nemotrons even free attention would cap the step at about 1.3x.

Served kappa (fetched / live 128-key blocks) in the same cells:

| model | rho = 0.40 | rho = 0.60 |
|---|---|---|
| Qwen3.8-27B | 0.051 / 0.034 / 0.233 / 0.029 | 0.114 / 0.086 / 0.391 / 0.075 |
| Qwen3.6-35B-A3B | 0.056 / 0.044 / 0.170 / 0.045 | 0.125 / 0.112 / 0.285 / 0.120 |
| Nemotron 3 Nano | 0.067 / 0.045 / 0.315 / 0.044 | 0.150 / 0.096 / 0.493 / 0.087 |
| Nemotron 3.5 Lightning | 0.090 / 0.063 / 0.296 / 0.062 | 0.197 / 0.153 / 0.440 / 0.163 |

Cells in the order 32K x 32 / 128K x 16 / 1K -> 16K x 64 / 250K x 4. A fixed budget's kappa is arithmetic:
`min(N, nb) / nb`.

| N | 32K x 32 | 128K x 16 | 1K -> 16K x 64 (mean over the generation) | 250K x 4 |
|---|---:|---:|---:|---:|
| 32 | 0.125 | 0.031 | 0.549 | 0.016 |
| 64 | 0.250 | 0.062 | 0.814 | 0.033 |
| 128 | 0.500 | 0.125 | 0.998 | 0.066 |

## 3. Time to first token

**Batch 1.** One prompt prefilled in one chunk (max_num_tokens 262,144), real text, median of 3 repeats; x = dense
bf16 TTFT / the arm's TTFT (> 1 = faster). "Dense FP8 KV" is TRT-LLM's own FP8 KV cache.

| model | context | dense bf16, s | dense FP8 KV | final rho = 0.40 (FP8 prefill, dual) |
|---|---|---:|---:|---:|
| Qwen3.8-27B | 32K / 128K / 250K | 1.206 / 6.614 / 16.989 | 1.06 / 1.21 / 1.33x | 1.05 / 1.20 / 1.35x |
| Qwen3.6-35B-A3B | 32K / 128K / 250K | 0.262 / 1.674 / 4.718 | 1.08 / 1.31 / 1.40x | 1.08 / 1.32 / 1.46x |
| Nemotron 3 Nano | 32K / 128K / 250K | 0.205 / 1.156 / 3.065 | 1.06 / 1.17 / 1.26x | 1.06 / 1.17 / 1.25x |
| Nemotron 3.5 Lightning | 32K / 128K / 250K | 0.205 / 1.164 / 3.099 | 1.07 / 1.20 / 1.29x | 1.05 / 1.17 / 1.25x |

- The FP8 prefill runs at the speed of dense with an FP8 KV cache (0.97-1.05x of it).
- At the served 8K-token chunks the Qwen3.8 250K gain is 1.25x (one job).

**Whole batches.** Median TTFT of each decode cell's batch, measured from submission, as a fraction of dense bf16's
(< 1 = faster). The last column is four 250K prompts submitted at once:

| model | 32K x 32 | 128K x 16 | 1K -> 16K x 64 | 250K x 4 |
|---|---:|---:|---:|---:|
| Qwen3.8-27B | 1.06 | 0.90 | 0.99 | 0.86 |
| Qwen3.6-35B-A3B | 0.96 | 0.79 | 0.98 | 0.73 |
| Nemotron 3 Nano | 0.87 | 0.86 | 0.99 | 0.81 |
| Nemotron 3.5 Lightning | 0.85 | 0.87 | 1.00 | 0.83 |

(The final rho = 0.40 arm. Each value is derived from the same jobs as the TPOT, and is within -0.11..+0.08 s of a
direct measurement.) The prompts of a batch are prefilled one after another. On the Qwens, launching a 250K Jet-QSparse
prefill step holds the executor's host thread for seconds, so the batch gain is smaller than at batch 1
(`doc/JetQSparse.md` section 10).

## 4. Memory

Pool fraction 0.85, max batch 64, max_num_tokens 262,144 (the bench configuration):

| model | attention layers x KV heads x head dim | KV bytes / token: bf16 / NVFP4 | KV-pool tokens: dense bf16 / final (x bf16) | FP8 arena, GiB (share of the KV quota) | bf16 side buffer | peak GPU GiB: dense bf16 / final |
|---|---|---|---|---|---|---|
| Qwen3.8-27B | 16 x 4 x 256 | 65,536 / 18,944 (0.289x) | 2.44M / 7.33M (3.00x) | 16.25 (10.8%) | 2,064 MiB | 269.4 / 275.5 |
| Qwen3.6-35B-A3B | 10 x 2 x 256 | 20,480 / 5,920 (0.289x) | 7.40M / 24.94M (3.37x) | 5.08 (3.5%) | 645 MiB | 253.1 / 254.6 |
| Nemotron 3 Nano | 6 x 2 x 128 | 6,144 / 1,824 (0.297x) | 25.59M / 85.78M (3.35x) | 1.52 (1.0%) | 193.5 MiB | 256.2 / 259.9 |
| Nemotron 3.5 Lightning | 6 x 2 x 128 | 6,144 / 1,824 (0.297x) | 25.59M / 85.78M (3.35x) | 1.52 (1.0%) | 193.5 MiB | 256.2 / 259.9 |

- **The served configuration** (max_num_tokens 8,192): the arena takes 8.50 / 2.66 / 0.80 GiB (4.6% / 1.5% / 0.4% of
  the quota), and the final arm's pool holds 9.75M / 30.66M / 104.76M tokens (Qwen3.8 / Qwen3.6 / Nemotrons). The
  paper's measured Qwen pools, on the served engines, are 2.58x (Qwen3.8) and 2.76x (Qwen3.6): under the ~3.4x byte
  ratio because of their recurrent-state and FP8-arena reservations (the table's 3.00x / 3.37x are the bench
  configuration's estimate).
- **Without the arena and the bf16 side buffer** the NVFP4 pool holds 3.42x / 3.51x / 3.39x the bf16 tokens.
- **Peak GPU memory** is set by the pool fraction, so the saving shows as tokens, not as a lower peak.

## 5. Capacity

128K-token prompts generating 8,192 tokens each, 48 or 64 submitted at once. The value is the output rate x dense bf16,
from the wall time of the whole cell (prefill included); one run per model.

| model | cell | batch KV at full length | kind | final dense NVFP4 | final rho = 0.40 | final N = 64 |
|---|---|---:|---|---:|---:|---:|
| Qwen3.8-27B | 128K + 8K x 48 | 6.68M | capacity (exceeds the bf16 pool) | 1.64x | 1.98x | 1.99x |
| Qwen3.8-27B | 128K + 8K x 64 | 8.91M | capacity (exceeds both pools) | 1.75x | 2.15x | 2.16x |
| Qwen3.6-35B-A3B | 128K + 8K x 48 | 6.68M | throughput (fits the bf16 pool) | 1.45x | 1.80x | 1.80x |
| Qwen3.6-35B-A3B | 128K + 8K x 64 | 8.91M | capacity | 1.75x | 2.16x | 2.14x |
| Nemotron 3 Nano | 128K + 8K x 48 / x 64 | 6.68M / 8.91M | throughput | 1.10x / 1.10x | 1.23x / 1.28x | 1.28x / 1.29x |
| Nemotron 3.5 Lightning | 128K + 8K x 48 / x 64 | 6.68M / 8.91M | throughput | 1.09x / 1.11x | 1.24x / 1.27x | 1.26x / 1.28x |

## 6. Provenance

- **Engine.** The numbers of sections 2-5 and the Jet-QSparse rows of Table 1 were measured with the engine frozen
  for Table 1 (the copy that the 2026-10-02 runs imported). Its public copy is commit `3113ea4772` of this
  repository: `tensorrt_llm/` there equals the frozen engine except for edits to comments, docstrings and one option
  description (19 files) and a rewrite of the E2M1 -> f16 conversion in `cute_dsl_compat.py` that emits the same PTX
  at its call sites; the later commits of this branch change only documentation, comments and docstrings. The dense
  bf16 reference and the baselines of Table 1 ran on the frozen engine's parent, the reference engine (an internal
  commit, not published); their code paths are unchanged in this tree.
- **Where the numbers come from.** The speed, memory, TTFT and capacity numbers of sections 2-5 are the study's final
  speed matrix (section 7 has its own provenance, 7.6). The matrix was
  generated from the raw bench JSONs and cross-checked in the 2026-10-02/03 reviews; a 2026-10-03 audit corrected the
  batch TTFT to be measured from submission. [`examples/jet_qsparse/README.md`](../examples/jet_qsparse/README.md)
  section 3 runs the same bench cells.
- **Table 1.** Its notes, written when it is generated, name the engines, the run dates and the checks. The calibration
  checksums are in `doc/JetQSparse.md` 5.4 and `examples/jet_qsparse/configs/calib_artifacts.md5`; those of the
  Qwen3.8-2.4T-A95B rows, and their run dates, are in 7.6.

## 7. Qwen3.8-2.4T-A95B on 8-node copies

Qwen3.8-2.4T-A95B runs the final method unchanged, on the frozen copy that served the four study models' Jet-QSparse
rows (the final engine, section 6); one serving copy of the model spans 8 nodes. Its five Table 1 rows and their
verdicts are in section 1; this section gives the model, the serving copy, and the speed and memory measured with one
bench engine per 8-node job at the copy's serving values (7.2). They are per-rank numbers on an attention-data-parallel
mesh, not comparable cell for cell with the one-GPU tables of sections 2-5.

### 7.1 Model and serving copy

| model | checkpoint (repository @ revision) | attention layers | query / KV heads / head dim | MoE | max positions | weights | licence |
|---|---|---|---|---|---|---|---|
| Qwen3.8-2.4T-A95B | `Qwen/Qwen3.8-2.4T-A95B-FP8` @ `d2dc35658bcf77e66643428cb52e774cc3b5bd29` (224 files, 2,496,154,395,007 bytes) | 23 full-attention of 92 (the other 69 are linear-attention GDN layers) | 64 / 4 / 256 | 512 routed experts, 10 per token | 262,144 | FP8 routed experts (128 x 128 weight blocks, dynamic activations), the rest bf16 | Qwen3.8-Max License (`license_name: qwen3.8-max`) |

- **Every row loads these weights.** "Dense bf16" on this model is a bf16 KV cache on the FP8 checkpoint, not bf16
  weights.
- **Where Jet-QSparse acts.** On the 23 full-attention layers only. The GDN layers keep a fixed-size recurrent state
  per sequence (the GDN state pool) and are the same in every row.
- **Not run on this model:** RULER (the model is thinking-only), the rho rows, the four baselines, and SWE-bench
  Verified (moved to a future plan on 2026-10-18).
- **The serving copy.** One `trtllm-serve` over 8 nodes x 4 GB300 = 32 ranks, all 8 nodes in one NVL72 rack: tensor
  and expert parallel 32 with attention data parallelism (mesh `adp32`: every rank holds the KV cache of its own
  requests), MoE backend TRTLLM; max_seq_len 262,144, max_num_tokens 2,048 (chunked prefill), max_batch_size 24 per
  rank with CUDA graphs, KV memory fraction 0.85, block reuse off; KV manager V2 in every row, with 128-token pages for
  Jet-QSparse and 32-token pages for dense bf16.
- **Engine and method.** Every row ran on the frozen final engine (section 6). The Jet-QSparse rows served the
  fragments of Table 1's dense NVFP4 decode and N = 32 / 64 / 128 rows
  (`examples/jet_qsparse/configs/methods/jqs_f_{dense,u32,u64,u128}.yaml`, the fragments these runs served), with
  this model's own calibration files: a key mean and FP8 prefill scales, calibrated on this mesh (7.6).
- **Sampling** is the study's: the model's own profile on the grids; T 0.6 / top-p 0.95 / top-k 20 with 16K tokens per
  call on Terminal-Bench 2.1 (the terminus-2 agent). **The Terminal-Bench time limits** per episode are the study's
  (3,600 / 14,400 / 1,800 s run / sandbox / request timeout) scaled by 3.5 from the copy's measured slowdown per
  episode: 12,600 / 50,400 / 6,300 s, the same for every row and registered before the runs.

### 7.2 Decode speed

**Protocol.** The registered speed gate's bench, measured 2026-10-06..11: one engine per 8-node job, built in process
with the serving values of the copy above (the study's multi-node bench, not part of this repository, under
`trtllm-llmapi-launch`, no `trtllm-serve`); one arm per job, each job on one rack. Greedy decoding with ignore_eos, real-text prompts (RULER's Gutenberg haystack),
every request pinned to its attention-DP rank.

- **Jobs.** Dense bf16 (the engine without Jet-QSparse) and the four Jet-QSparse rows each ran in two replicate jobs,
  on different racks. N = 32 and N = 64 got one registered third replicate each, because their two 128K x 6 replicates
  missed the gate, which allows a replicate half-spread |r1 - r2| / (r1 + r2) of at most 0.03; every cell of those two
  rows quotes the median of its three replicates.
- **TPOT** = (last - first token) / (n - 1) of the request prefilled last: the pure decode step at B requests per rank
  and context about ISL.
- **Cells**, per rank (every rank carries the same load), sized to fill 89.9-94.4% of the dense bf16 pool so that every
  row serves the same batch without pausing: 32K x 23 (ISL 32,768, 23 requests per rank), 128K x 6 and 250K x 3.

Dense bf16, absolute TPOT in ms (mean of its two replicates):

| model | 32K x 23 | 128K x 6 | 250K x 3 |
|---|---:|---:|---:|
| Qwen3.8-2.4T-A95B | 69.170 | 59.651 | 47.202 |

Jet-QSparse rows, dense bf16 TPOT / the row's TPOT (> 1 = faster):

| arm | 32K x 23 | 128K x 6 | 250K x 3 |
|---|---:|---:|---:|
| dense NVFP4 | 1.058 | 1.161 | 1.094 |
| N = 32 | 1.076 | 1.297 | 1.177 |
| N = 64 | 1.074 | 1.216 | 1.149 |
| N = 128 | 1.046 | 1.234 | 1.154 |

- **Noise.** After the third replicates every decode cell's half-spread is at most 2.00% (N = 128 at 128K x 6). At
  128K x 6 the replicates of N = 32 (45.929-48.915 ms) and N = 64 (45.816-49.415 ms) overlap: the difference between
  those two rows there is not resolved.
- **The cache and the selection.** Dense NVFP4 (the cache alone, every block attended) gives 1.06x / 1.16x / 1.09x; the
  best fixed budget (N = 32 in every cell) adds about 1.02x / 1.12x / 1.08x on top.
- **What limits the gain.** The three cells hold nearly the same KV per rank (91.2 / 94.4 / 89.9% of the dense bf16
  pool), yet the dense bf16 step takes 69.2 / 59.7 / 47.2 ms at 23 / 6 / 3 requests per rank: per-request work outside
  the KV cache (the MoE experts, the mesh collectives) is a large part of this model's step, and it caps what a KV-cache
  method can save. This is a reading of the cells, not a decomposition: no per-layer bench was run on this model.

### 7.3 Time to first token

**Batch 1.** One request on rank 0 (the other ranks idle), prefilled in the served 2,048-token chunks, 8 new tokens;
x = dense bf16 TTFT / the row's TTFT (> 1 = faster).

| prompt tokens | dense bf16, s | dense NVFP4 | N = 32 | N = 64 | N = 128 |
|---|---:|---:|---:|---:|---:|
| 32,768 | 6.003 | 1.033x | 1.030x | 1.029x | 1.032x |
| 131,072 | 28.812 | 1.108x | 1.104x | 1.102x | 1.108x |
| 250,000 | 66.319 | 1.177x | 1.171x | 1.170x | 1.176x |
| 262,016 | 70.683 | 1.184x | 1.183x | 1.182x | 1.187x |

- The four Jet-QSparse rows share one prefill, the FP8 prefill in dual mode, and differ in decode only: their TTFTs
  agree within 0.58% in every cell. No run on this model separates the FP8 prefill from the rest of the fragment.
- At 262,016 tokens dense bf16 takes 70.7 s and the Jet-QSparse rows 59.5-59.8 s. Replicate half-spreads are at most
  0.73%.
- Section 3's batch-1 table prefills each prompt in one chunk; these numbers are at the served 2,048-token chunks.

### 7.4 Capacity

12 requests of 128K tokens per rank (384 over the copy), each generating 8,192 tokens: 1,671,168 KV tokens per rank at
full length, 2.00x the dense bf16 pool and 0.71x the Jet-QSparse pool. The value is the output rate of the whole copy
over the cell's wall time, prefill included; the mean of two replicate jobs (the median of three for N = 32 and N = 64).

| | dense bf16 | dense NVFP4 | N = 32 | N = 64 | N = 128 |
|---|---:|---:|---:|---:|---:|
| output tokens / s, whole copy | 1,722.30 | 2,451.35 | 2,549.00 | 2,560.90 | 2,535.70 |
| x dense bf16 | - | 1.423x | 1.480x | 1.487x | 1.472x |

- Dense bf16 admits the 384 requests in two waves (median TTFT from submission 687.51 / 694.66 s in its two
  replicates; 96 requests skip one scheduler iteration in each); every Jet-QSparse row admits them at once (median TTFT
  417.0-422.8 s, no request skipped, no paused row).
- The cell's wall time falls from 1,812-1,841 s to 1,228-1,287 s, its prefill part from 1,324-1,338 s to 786-796 s.
  Replicate half-spreads are at most 0.78%.

### 7.5 Memory per rank

At the served options:

| per rank | dense bf16 | Jet-QSparse (each of the four rows) |
|---|---:|---:|
| attention layers x KV heads x head dim | 23 x 4 x 256 | 23 x 4 x 256 |
| KV bytes / token | 94,208 | 27,232 (0.289x) |
| KV quota before the FP8 arena, GiB | 81.117 | 79.391 |
| FP8 prefill arena, GiB (share of that quota) | - | 11.725 (14.8%) |
| GDN state pool, GiB (slots) | 7.768 (28) | 7.768 (28) |
| KV-pool tokens (x dense bf16) | 835,584 | 2,360,832 (2.825x) |
| bf16 side buffers (block 0 and the current block), MiB (request slots) | - | 1,150.0 (50) |
| non-KV peak of the memory profile, GiB | 181.19 | 183.22 |

- **The pool holds 2.825x the dense bf16 pool's tokens** per rank: 9 sequences of 262,144 tokens instead of 3. Against
  the tokens a bf16 cache would hold at the Jet-QSparse rows' own quota (816,326) the ratio is 2.892x; that quota is
  1.73 GiB smaller than dense bf16's because the non-KV peak is 2.03 GiB higher.
- **Why not 3.46x**, the per-token byte ratio: the FP8 prefill reserves its arena inside the KV quota (a fixed
  reservation for one maximal prompt plus one step of chunks), and the GDN state pool is the same fixed cost in every
  row.
- **The two bf16 pages** of every sequence and layer live outside the pool, in side buffers of 1.12 GiB per rank (1.4%
  of the quota); the NVFP4 pool still holds every row.
- **Peak memory** is set by the pool fraction: every row takes its pool from the free memory after the profile, so the
  saving shows as tokens and as capacity (7.4), not as a lower peak.

### 7.6 Provenance

- **Accuracy.** The five Table 1 rows, their note and the verdicts of family `q24t_f16` (section 1) come from the FINAL
  analysis files of this model, all written on 2026-10-20 between 14:04 and 14:06 PDT, after the last of the 52 runs
  (2026-10-06 to 2026-10-20) had finished:
  - the coverage audit: PASS, 52 of 52 runs of the design;
  - the Table 1 rows;
  - the 16 contrasts and the verdicts;
  - the two sensitivities;
  - the independent recheck: 25 of 25 Table 1 cells and 16 of 16 contrasts recomputed by its own code, 0 mismatches.

  The analysis tools, the registered protocol they read and the authors' evidence appendix, which gives the whole
  reading (the registrations, the sensitivities and the caveats), are not part of this repository.
- **Harness and calibration.** The harness is the evaluation harness at an internal commit (not published) that
  carries this model's profile. The calibration files are the key mean `mean_sel.pt` (md5
  `f77c8bd824965c4bfcae3c446a77e61d`) and the FP8 prefill scales v2 (md5 `141739486cf37adf0247809f0beaece3`), both
  calibrated on the serving mesh (2026-10-06; `doc/JetQSparse.md` 5.5) and checked for every Jet-QSparse run by the
  coverage audit.
- **Speed and memory.** Generated with a trace of every number from the result and table files of the registered speed
  gate, which were written on 2026-10-11 at 14:10 PDT. The bench (the study's multi-node bench under
  `trtllm-llmapi-launch`) and its checker are not part of this repository. The speed gate passed on 2026-10-11 (12 speed
  jobs, all valid, and 4 pool loads). Every speed number comes from the frozen final engine; the memory table's pool
  slots come from the pool-group logs of a copy of that engine with inert logging hooks that served no row of the study
  (`doc/JetQSparse.md` 5.5), and the speed jobs' own engines report the same pools.
