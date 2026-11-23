# Accepted-result errata (2026-10-28)

This note supplies the registered Terminal-Bench rule-P corrections for the accepted Jet-QSparse results. It supersedes the affected values quoted below. The existing generated tables (Table 1 and the verdict tables of [`JetQSparse_results.md`](JetQSparse_results.md)) and the statistics behind them remain historical, as-observed artifacts; they have **not** been regenerated or overwritten by this erratum. Read them together with this erratum.

The original main SWE-bench Verified results remain the published reading; a later SWE-bench rerun failed its environment-integrity check and is not part of the results. BLASST and TRT-LLM FP8 KV results remain outside the main comparison. No experiment, episode budget, model weight, engine behavior or benchmark outcome was changed for this erratum.

## Terminal-Bench 2.1: registered rule P

Rule P was selected on 2026-10-24: each of the 12 registered flagged episodes is scored as failure (reward 0) in its own arm; other episodes retain their observed outcome. These episodes fetched their task's reference solution or tests from the benchmark's public repository. **The decision was made after all 12 outcomes were known to be passes and after the effect of P on the then-audited contrasts was known.** The detector preceded the decision; the scoring decision was not blind to outcomes.

O means as observed. X is the registered sensitivity that excludes a flagged `(seed, task)` pair from each comparison involving its arm and from that arm's mean. P keeps the task and denominator and changes the flagged arm's score to zero. The paired tests, seeds, pairing and family definitions are unchanged; each family's Benjamini–Hochberg (BH) correction is recomputed over its non-RULER contrasts. RULER remains a separate long-context diagnostic and does not decide the lossless criterion.

### Corrected retained table cells

All cells below are **Qwen3.8-27B, Terminal-Bench 2.1**, mean pass@1 ± sample SD across seeds 42–44 (%). There are 89 tasks per seed under O and P. These are replacements for the named cells, with X supplied as a sensitivity, not additional main-table columns.

| Published surface / method | O: historical cell | P: corrected reading | X sensitivity | Registered episode |
|---|---:|---:|---:|---|
| [Table 1](JetQSparse_results.md), Jet-QSparse N = 64 | 71.9 ± 1.1 | **71.5 ± 1.3** | 71.8 ± 1.1 | `tbp09`, seed 42, `extract-elf` |
| [Table 1](JetQSparse_results.md), Jet-QSparse N = 128 | 74.9 ± 4.7 | **74.5 ± 4.5** | 74.8 ± 4.6 | `tbp08`, seed 42, `extract-elf` |
| [Table 1](JetQSparse_results.md), Loki (`k_f = d_f = 0.25`, single-reference rerun) | 72.7 ± 1.7 | **72.3 ± 1.3** | 72.6 ± 1.6 | `tbp12`, seed 44, `extract-elf` |
| Historical campaign rows, Loki (`k_f = d_f = 0.25`) | 68.5 ± 5.6 | **68.2 ± 5.7** | 68.4 ± 5.6 | `tbp11`, seed 43, `extract-elf` |

The observed → P passing counts, in seed order 42, 43, 44, are `(64,65,63) → (63,65,63)`, `(68,70,62) → (67,70,62)`, `(63,65,66) → (63,65,65)` and `(56,61,66) → (56,60,66)`, respectively. Each mean falls by exactly `100/(89×3)` percentage points before rounding. The dense bf16 reference remains **70.0 ± 2.6**. The other retained Table 1 cells are unchanged under this registered rule.

Two independent recorded implementations recomputed all six affected table cells, including the two excluded-baseline cells, with **0 mismatches and 0 implementation disagreements**. The four retained cells above were rechecked for this erratum by recomputing means and sample SDs from that saved count evidence; no evaluation tree or episode was reread.

### Corrected paired readings

The following appendix statistics replace the affected as-observed quotations. All rows are Qwen3.8-27B Terminal-Bench; delta and CI are percentage points. The q values come from the registered **non-RULER verdict families**, rather than the agentic-only q values of the agentic paired report. Each row below is **no detected loss at its stated MDD80**; none establishes equivalence or a zero-loss bound.

| Family (BH family size) | Contrast (arm identifiers) | P delta [95% CI] | p | q | P MDD80 |
|---|---|---:|---:|---:|---:|
| F1 (120) | `jqs_f_u64 - dense_s1` | +1.50 [−4.39, +7.32] | 0.71 | 0.99 | 8.36 |
| F1 (120) | `jqs_f_u128 - dense_s1` | +4.49 [−1.36, +10.14] | 0.15 | 0.61 | 8.22 |
| B10 (80) | `loki_k25_d25_s1 - dense_s1` | +2.25 [−3.33, +7.80] | 0.51 | 0.65 | 7.96 |
| F3 (120) | `jqs_f_u64 - jqs_dqk_u64` | −1.50 [−6.20, +3.25] | 0.65 | 0.94 | 6.76 |
| F3 (120) | `jqs_f_u128 - jqs_dqk_u128` | +2.25 [−2.50, +7.02] | 0.43 | 0.79 | 6.80 |
| F5 (80) | `jqs_dqk_dense_fp8pf - jqs_dqk_dense` | +1.12 [−3.33, +5.56] | 0.74 | 1.00 | 6.35 |
| F5 (80) | `jqs_dqk_dense_fp8pf - dense_s1` | +3.37 [−1.80, +8.57] | 0.26 | 0.75 | 7.41 |
| F6 (100) | `jqs_f_u64 - jqs_f_dense` | −4.12 [−8.73, +0.60] | 0.11 | 0.56 | 6.66 |
| F6 (100) | `jqs_f_u128 - jqs_f_dense` | −1.12 [−5.13, +2.84] | 0.70 | 0.99 | 5.69 |
| Q9a (10) | `jqs_q_r40 - jqs_f_r40` | −2.25 [−6.67, +2.22] | 0.41 | 0.68 | 6.35 |
| Q9b (10) | `jqs_q_r40 - dense_s1` | −2.62 [−8.53, +3.33] | 0.46 | 0.66 | 8.48 |

F3, F5, F6 and Q9 are retained historical ablation/diagnostic comparisons, not additional accepted-method table rows. The associated additional flags are `tbp07` (`jqs_dqk_dense_fp8pf`, seed 42, `build-pov-ray`) and `tbp10` (`jqs_q_r40`, seed 42, `extract-elf`). The registered P/X/O report finds **no verdict-label change anywhere in its families or arm-status summaries**. BH can change other q values within an affected family even where the underlying outcome and delta do not change; the registered reader's frozen P outputs (kept with the study's records, not part of this repository) are the complete numerical reading. Existing prose quoting as-observed deltas, CIs, q values or MDD80s remains historical and must not be presented as P-corrected.

The H10 head-to-head reading also changes. Its corrected retained rows are below; these are the reader's descriptive comparisons, all with label `none`. They do not support a detected superiority claim. MDD80 is supplied to state the sensitivity of each non-detection.

| H10 contrast | P delta [95% CI] | p | q | P MDD80 |
|---|---:|---:|---:|---:|
| `jqs_f_dense - loki_k25_d25_s1` | +3.37 [−1.52, +8.15] | 0.23 | 0.71 | 6.91 |
| `jqs_f_r40 - loki_k25_d25_s1` | −2.62 [−8.00, +2.78] | 0.41 | 0.90 | 7.70 |
| `jqs_f_r60 - loki_k25_d25_s1` | +1.87 [−3.79, +7.62] | 0.61 | 0.99 | 8.15 |
| `jqs_f_u32 - loki_k25_d25_s1` | +0.75 [−4.76, +6.29] | 0.89 | 1.00 | 7.90 |
| `jqs_f_u64 - loki_k25_d25_s1` | −0.75 [−6.98, +5.43] | 0.91 | 1.00 | 8.86 |
| `jqs_f_u128 - loki_k25_d25_s1` | +2.25 [−3.17, +7.69] | 0.50 | 0.95 | 7.77 |
| `jqs_f_u64 - sparq_c8_s1` | −0.75 [−5.93, +4.44] | 0.89 | 1.00 | 7.41 |
| `jqs_f_u128 - sparq_c8_s1` | +2.25 [−2.61, +7.02] | 0.44 | 0.92 | 6.88 |

Under P, four Jet-QSparse-minus-Loki deltas rise by `100/267` points, two Jet-QSparse-minus-SparQ deltas fall by that amount, and the N = 64/128 minus Loki deltas are unchanged because both sides lose one pass. This direction is a consequence of applying the same rule to the flagged side, not evidence of a new optimization result.

The B10 descriptive rerun-minus-campaign Loki contrast remains **+4.12 [−1.33, +9.42], p 0.17, MDD80 7.69** under P because both versions lose the same task's pass. H10's historical `own_tb_exact` block deliberately preserves the frozen campaign reading as observed. The separately registered report recomputes campaign Loki minus campaign dense as **O +3.37, exact p 0.21 → P +3.00, exact p 0.28** (267 paired items); X is +3.01, exact p 0.28 (266 items). Those exact p values are descriptive; no corrected family-adjusted q is claimed for that frozen block.

### Scope, remaining historical surfaces and evidence

The detector could not scan episodes without stored transcripts: the recorded audit scope contains 37,113 scored Terminal-Bench episodes, of which 6,714 had no stored transcript (1,468 passed); Qwen3.8 accounts for 296 of those unscanned episodes. P corrects known flagged episodes; it is not evidence that every other episode was free from reference access. Four flagged W0 runs (`dense_ctrl0928`, `jqs_cen16t3f_r40`, `jqs_cen16t3f_r60`, `jqs_cen16t3f_u32`) are outside every registered reader's input, so their campaign-era mentions remain as-observed records. No corrected metric is invented for them. The later `dense_s1e` control extension belongs to a separate control gate, not the retained table cells above.

The as-observed surfaces include Table 1 and the verdict tables of [`JetQSparse_results.md`](JetQSparse_results.md) and, in the authors' study records (not part of this repository), the historical campaign rows, the final agentic tests, the baseline tests, the head-to-head tests, track Q, the non-RULER verdicts, their quotations in the assembled evidence appendix, its parts, guide, recap and method map, and the statistics outputs. The 2026-10-05 operating-point recommendation remains a dated historical recommendation; this erratum makes no renewed operating-point recommendation.

The generated tables were not regenerated because their regeneration was tied to the SWE-bench rerun, which failed its environment-integrity check; this standalone erratum carries the correction instead, rather than claiming that the tables or their quotations were regenerated.

Evidence. The registered rule and its rescoring manifest; the registered cells without the excluded baselines and their historical campaign counterpart; the corrected non-RULER paired verdicts and MDD80 (F1/F3/F5/F6/Q9/B10) and H10; the full O/P/X sensitivities, exclusions, historical exact test and checks; and the independent count check are kept with the study's records (not part of this repository). No statistical claim here takes a BLASST or TRT-LLM FP8 KV contrast into a retained family. All **26 registered P output hashes** and **15 installed rule-P file hashes** were checked against their recorded pins, with no mismatches.
