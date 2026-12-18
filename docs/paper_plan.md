# Proposed Paper Outline

**Working Title:** *Does Inference-Time YaRN Extend Usable Long-Context QA in Sarvam-1? A Ten-Language Indic Evaluation*

## Section 1: Introduction
- **Argument:** Compact Indic foundation models like `sarvam-1` (`2.53B`, `L_max = 8,192`) reduce token fertility across Indian languages, but practical long-context applications require understanding effective context decay within `8K` and whether inference-time RoPE scaling (`YaRN scale=2.0`) extends *usable* retrieval to `12K–16K`. Preview the core dissociation: YaRN substantially reduces `U+FFFD` corruption and raises language compliance at `12K–16K`, **not** constructed multi-passage QA retrieval.
- **Artifact support:** `README.md`, `docs/research-overview.md`, `results/analysis/final_test_6300/per_condition_metrics.csv`.

## Section 2: Related Work
- **Argument:** Situate `C-7` across long-context benchmarks (RULER, HELMET, LongBench, LOFT), RoPE/YaRN/LongRoPE scaling, positional recency/U-curve studies (Lost in the Middle, Found in the Middle), Indic benchmarks (IndicGenBench, ONERULER, Indic-QA), and 4-bit long-context quantization (Mekala et al., 2025).
- **Artifact support:** `docs/related_work.md`, `docs/paper_comparison.csv`, `docs/references.bib`.

## Section 3: Experimental Design and Benchmark Construction
- **Argument:** Detail `30` selected evidence passage groups vs. `210` aligned XQuAD-IN test passage groups forming the distractor pool under a strict cross-language contamination filter (`171` to `210` clean distractor groups per evidence target), exact GGUF `llama-tokenize` parity (`64`-token reserve), `10% / 50% / 90%` offset placement, `6,300` total inference runs including `2,700` matched Native–YaRN prompt pairs across `8K`, `12K`, and `16K`, and frozen `Variant B` selection from `ablation_v3` + 8-group dev validation.
- **Planned Tables/Figures:** Table 1 (`C-7` 7-condition matrix & frozen parameters); Figure 1 (Constructed multi-passage QA pipeline & paired prompt parity diagram).
- **Artifact support:** Committed: `results/analysis/final_test_design_v2/{g30_selected_evidence_manifest.csv,pool_210_distractor_inventory.csv,strict_cross_lang_contamination.csv,c7_execution_cost_report.csv}`, `results/analysis/final_test_readiness_v2/{token_and_position_summary_by_cond.csv,token_and_position_summary_by_lang.csv}`, `results/analysis/ablation_v3/per_variant_summary.csv`, `results/inference/ablation_v3_validation/analysis/validation_summary.csv`. Local-only (gitignored): `data/generated/final_test_6300/*`.
- **Limitations to note:** Model-assisted `Variant B` checks for 7 languages; cross-script distractor count differences (`mr` vs `or`).

## Section 4: Evaluation Protocol and Statistical Methodology
- **Argument:** Define Protocol v3 multilingual extraction (`answer_extraction_v3_multilingual.py`), Unicode NFC + `P*` normalization (`scoring_metrics.py`), script-aware compliance separating Devanagari `hi/mr` ambiguity across ten languages in nine writing systems (`language_compliance_v3_10lang.py`), retention of all `6,300` runs in the primary denominator, and `G = 30` passage-group clustered bootstrap (`10,000` replicates, `seed = 20261125`).
- **Artifact support:** Committed: `results/analysis/final_test_6300/reproducibility_manifest.json`, `results/analysis/final_test_6300/independent_audit_checks.csv` (`27/27` checks).

## Section 5: Results
- **5.1 Native Decay and YaRN Morphology-vs-Retrieval Dissociation:** Present Table 2 (`per_condition_metrics.csv`: `4K` `0.3480` -> `8K` `0.2409` -> `12K/16K` floor), Table 3 (`paired_comparisons_summary.csv`: `8K-4K` `-0.1071`, `8K YaRN-Nat` `-0.0486`, `12K/16K` compliance jumps `+35.67/+73.11 pp` vs `0.0226/0.0055` F1), and **Figure 2 (Dedicated Generation-Stability vs. Retrieval-Accuracy Plot)** comparing `U+FFFD` incidence (`12K`: `48.78%` -> `2.67%`; `16K`: `42.22%` -> `2.78%`) and language compliance against EM/F1 across `4K–16K`.
- **5.2 Evidence Position x Condition Interaction:** Present **Figure 3 (Prominent Evidence-Position × Condition Plot)** and Table 4 (`evidence_position_comparison.csv`: monotonic `90% > 50% > 10%` in `4K` Native, `8K` Native, and `8K` YaRN scale 2; collapse across all positions at `12K–16K` with F1 `0.0006–0.0442`). Contrast explicitly with Liu et al.'s U-shape.
- **5.3 Cross-Language Breakdown & Devanagari Uncertainty:** Present Figure 4 / Table 5 (`per_language_metrics.csv`: `mr` `0.0832` to `hi` `0.1387`; `hi=202`, `mr=227` `uncertain_shared_script`).
- **5.4 Sensitivity Analysis:** Present `exact_substring_true` (`n=5,355`) vs `false` (`n=945`) (`subgroup_sensitivity_summary.csv`) and `valid_only` sensitivity.

## Section 6: Discussion, Limitations, and Conclusion
- **Argument:** Explain why nominal context acceptance (`n_ctx=16384`), reduced `U+FFFD` corruption, and script compliance are insufficient proxies for multi-passage QA retrieval; discuss base-model completion recency (`90%`), `Q4_K_M` quantization caveat (citing Mekala et al., 2025 without claiming causality), single YaRN schedule scope, and automated EM/F1 limits on non-substring translations.
- **Reproducibility and Data-Availability Statement:** Document public availability of code, prompt builders, and aggregate/audit CSVs on GitHub (`YugSrivastav/sarvam-long-context-research`), while noting that raw `XQuAD-IN` splits, Dakshina archives, `sarvam-1` GGUF weights, `final_test_prompts_6300.jsonl`, `raw_generations.jsonl`, and `per_run_scoring.csv` are excluded under upstream dataset/model license terms and regenerated locally via the documented scripts and SHA-256 manifests.
- **Artifact support:** `docs/limitations.md`, `docs/research_gap.md`, `results/analysis/final_test_6300/independent_audit_report.md`.

## Appendix: Runtime Diagnostics
- Summarize total CPU execution (`1,255,494.69 s` / `348.75 h`), `127` retries, `3,407 MiB` peak host RAM, `82` early-EOS runs, and the three >`1,000 s` host-sleep/throttle outliers (`sched=5581`, `4815`, `2041`, all `retries=0`).
- **Artifact support:** Local-only (gitignored) `results/inference/final_test_6300/runtime_diagnostics_summary.csv` and `results/inference/final_test_6300/completion_report.md` (with key totals verified in committed `results/analysis/final_test_6300/independent_audit_checks.csv`).
