# Independent Final-Results Audit Report (C-7, 6,300 Runs)

## 1. Scope and Integrity Summary

An independent audit was performed over the complete `C-7` lineage (`final_test_prompts_6300.jsonl` -> `final_test_manifest_6300.csv` -> `raw_generations.jsonl` -> `per_run_scoring.csv` -> aggregate CSV tables -> `final_test_6300_analysis_report.md`). All `27 / 27` automated verification checks in [independent_audit_checks.csv](./independent_audit_checks.csv) passed with zero discrepancies in extraction, EM, F1, language compliance, or bootstrap confidence intervals.

- **Prompt JSONL SHA-256:** `760d28c0e66ff5bf731b6d48c36a97b64c5c7e900d049bbe30d4d1efc1e0743e` (exact match).
- **Raw generations SHA-256:** `f72552457f1a7e176b9df54f61f58859990ba7b8133510abdd5668052cd39149` (`6,300` unique lines, `0` error/quarantined records).
- **Configuration & model SHA-256:** `81731acfdd41953003d8254aa5b1530351c245cd226aad4ed0fb5064109a2652` and `608cf36dc3f79d608a6d4f7c41c81e663bd919c44ac2d61af4029a0c2322c937` verified across `6,300 / 6,300` runs.
- **Balanced design & parity:** `7` conditions × `900` runs, `10` languages × `630` runs, `3` evidence positions × `2,100` runs, and `2,700 / 2,700` paired `Native` vs `YaRN` prompt hashes matching `final_test_paired_parity_2700.csv`.

## 2. Independent Recomputation of Scoring

A standalone reference implementation of Unicode `NFC`, `.casefold()`, Unicode `P*` punctuation stripping, EM, and multiset Token F1 was run against all `6,300` rows of `raw_generations.jsonl` and compared against `per_run_scoring.csv`:

- Extraction mismatches: `0 / 6,300`.
- EM max absolute difference: `0.0`.
- Token F1 max absolute difference: `0.0`.
- Language-compliance category mismatches: `0 / 6,300`.
- Primary denominator: all `6,300` runs are retained, with empty/malformed/repetitive runs scoring `0.0` EM and `0.0` F1.

## 3. Statistical Audit (`G = 30`, `B = 10,000`, `seed = 20261125`)

### A. Confidence Intervals
Per-condition EM, F1, and `acceptable_lc_rate` CIs aggregate within each `evidence_group_id` first (`30` cluster means) and resample the `30` clusters with replacement (`10,000` replicates, `2.5` / `97.5` percentiles). Independent recomputation in [independent_recomputed_metrics.csv](./independent_recomputed_metrics.csv) matched `per_condition_metrics.csv` to `0.0` (`< 1e-6`).

### B. Paired Contrasts
Paired `YaRN - Native` (`8K`, `12K`, `16K`, pooled `2,700`) and context-length (`8K - 4K`, `12K - 8K`, `16K - 8K`) contrasts join identically on `(evidence_group_id, question_id, language_code, requested_position_pct)` and bootstrap the cluster-level paired differences directly. Because `evidence_group_id` and `question_id` are a verified `1:1` bijection (`30` clusters), grouping by `question_id` in `analyze_pilot_900.clustered_paired_stats` resamples the exact `30` passage groups (`0.0` difference when sorted by `question_id`; `4.8e-4` Monte Carlo CI jitter if sorted by `evidence_group_id`).

### C. Position × Condition Interaction
The pooled recency gradient (`90%`: `F1=0.1697` > `50%`: `F1=0.1037` > `10%`: `F1=0.0745`) is driven by the three conditions with active retrieval:
- `4096_native`: `p10=0.2392` < `p50=0.3669` < `p90=0.4381` (monotonic recency, not U-shaped).
- `8192_native`: `p10=0.1048` < `p50=0.1968` < `p90=0.4211`.
- `8192_yarn_scale2`: `p10=0.1256` < `p50=0.1487` < `p90=0.3025`.
- At `12,288` and `16,384` tokens, retrieval collapses across all positions (`0.0006` to `0.0442` F1).

### D. Cross-Language & Shared-Devanagari Audit
All 10 languages have `630` runs each. `uncertain_shared_script` is strictly isolated to Devanagari (`hi`: `202`, `mr`: `227`, all other 8 scripts: `0`), with `0` opposite-language Devanagari mismatches (`uncertain_shared_script_cross_language = 0`).

### E. Subgroup Sensitivity
`exact_substring_true` (`5,355`) + `exact_substring_false` (`945`) = `6,300`; `ambiguous_short_true` (`819`) + `ambiguous_short_false` (`5,481`) = `6,300`. Conclusions do not change under sensitivity subsets:
- `exact_substring_true`: `8K - 4K` `ΔF1 = -0.1015` `[-0.1516, -0.0557]`; `8K YaRN - Native` `ΔF1 = -0.0543` `[-0.0825, -0.0257]`.
- `valid_only`: `8K - 4K` `ΔF1 = -0.1054` `[-0.1553, -0.0596]`; `8K YaRN - Native` `ΔF1 = -0.0514` `[-0.0776, -0.0249]`.

## 4. Runtime & Outlier Audit

Exact reconciliation of all `6,300` runs: `1,255,494.69 s` (`348.75 h`), `127` retries, `3,407 MiB` max host RAM, `82` early-EOS runs (`<64` tokens), `939` raw `U+FFFD` runs. Three extreme wall-time outliers (> `1,000 s`) all completed on the first try (`retries = 0`, `prior_attempt_errors = []`) with inflated `load_ms` (`total_llama_ms` within `10–15 s` of `runtime_wall_sec`), consistent with host sleep/hibernation or heavy CPU throttling during `llama-completion.exe` execution rather than retry loops:
- `sched=5581` (`16384_yarn_scale2`, `ta`): `12,170.26 s` (`load=12,140.83 s`).
- `sched=4815` (`16384_yarn_scale2`, `pa`): `2,359.81 s` (`load=2,323.69 s`).
- `sched=2041` (`12288_yarn_scale2`, `mr`): `2,151.95 s` (`load=2,123.48 s`).

## 5. Evaluation of the 8 Research Claims

1. **Native QA degrades between 4K and 8K:** Supported (`ΔF1 = -0.1071` `[-0.1569, -0.0617]`, `ΔEM = -0.0811`).
2. **YaRN scale 2 at 8K slightly degrades native QA:** Supported (`ΔF1 = -0.0486` `[-0.0735, -0.0237]`, `ΔEM = -0.0378`).
3. **Native RoPE extrapolation to 12K and 16K is severely degraded:** Supported (`12K` `F1=0.0009`, `48.78%` `U+FFFD`; `16K` `F1=0.0017`, `52.67%` malformed, `52.44%` loops).
4. **YaRN improves morphology and compliance at 12K–16K:** Supported (`LC` rises `+35.67 pp` at `12K` and `+73.11 pp` at `16K`; `U+FFFD` drops to `2.67%–2.78%`).
5. **Improved morphology does not restore useful multi-document QA retrieval:** Supported (`12K YaRN` `EM=0.0056`, `F1=0.0226`; `16K YaRN` `EM=0.0000`, `F1=0.0055`).
6. **Evidence near the end performs better than near the beginning:** Supported within `4K–8K` (`90%` `F1=0.3025–0.4381` vs `10%` `0.1048–0.2392`), while `12K–16K` collapses across all positions.
7. **Performance varies across the ten Indic languages:** Supported (`0.0832` F1 in `mr` to `0.1387` F1 in `hi`), though confounded partly by token fertility / distractor count differences (`mr` packs more distractors per token budget than `or`).
8. **EM/F1 underestimates some valid translated answers:** Supported (`exact_substring_false` `n=945` scores `0.0765` F1 vs `0.1186` for `exact_substring_true` `n=5,355`), though `exact_substring_true` alone still confirms every primary conclusion.
