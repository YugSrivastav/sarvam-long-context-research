# File Index and Reorganization Proposal

This inventory catalogs verified scripts, configurations, and key documentation files across the repository. Nothing is moved or renamed during the active `6,300`-run inference campaign to keep paths, manifests, and running imports intact.

## Status Definitions

| Status | Meaning |
| :--- | :--- |
| `Active` | Currently executing in production inference or required unaltered for post-run verification |
| `Frozen Protocol` | Immutable evaluation, extraction, scoring, or configuration artifact used by downstream pipelines |
| `Completed Experiment` | Executed script or verified summary artifact from completed development phases |
| `Historical Audit` | Read-only early dataset, leakage, tokenization, or corpus feasibility script/report |
| `Experimental / Deprecated` | Superseded prototype or retained solely for historical reproducibility |

## Core Python Modules (`src/`)

| File | Purpose | Inputs | Outputs | Status |
| :--- | :--- | :--- | :--- | :--- |
| [src/run_final_test_6300.py](../src/run_final_test_6300.py) | Single-runner sequential executor for 6,300 `C-7` runs | `data/generated/final_test_6300/*`, `frozen_inference_config_v2.json` | `results/inference/final_test_6300/raw_generations.jsonl`, logs | `Active` |
| [src/check_final_test_progress.py](../src/check_final_test_progress.py) | Read-only progress and remaining-time reporter for `C-7` runs | `results/inference/final_test_6300/runs_manifest.csv` | Console summary (`4,099 / 6,300` as of `2026-12-11`) | `Active` (read-only) |
| [src/run_sarvam_inference.py](../src/run_sarvam_inference.py) | Shared config/RoPE verification and `Pilot-900` inference runner | `data/generated/pilot_tracks/*`, GGUF model | `results/inference/pilot_900/*`, `frozen_inference_config_v2.json` | `Active` (shared helper) |
| [src/validate_final_test_6300_completion.py](../src/validate_final_test_6300_completion.py) | Non-scoring completion and RoPE telemetry validator | `results/inference/final_test_6300/raw_generations.jsonl`, parity CSV | `runtime_diagnostics_summary.csv`, `completion_report.md` | `Active` (post-run) |
| [src/answer_extraction.py](../src/answer_extraction.py) | Frozen extraction Protocol v1 (`Pilot-900`) | Raw model answer text, token count | Extracted span and structural flags | `Frozen Protocol` |
| [src/answer_extraction_v2.py](../src/answer_extraction_v2.py) | Frozen extraction Protocol v2 (`ablation_v3` & validation) | Raw model answer text, token count | Extracted span and v2 flags | `Frozen Protocol` |
| [src/answer_extraction_v3_multilingual.py](../src/answer_extraction_v3_multilingual.py) | 10-language + English deterministic answer extractor (`v3`) | Raw model answer text, token count | Extracted span and multilingual flags | `Frozen Protocol` |
| [src/scoring_metrics.py](../src/scoring_metrics.py) | NFC + casefold + `P*` punctuation normalization, EM, whitespace F1 | Extracted span, reference answer | `em`, `token_f1`, normalized lengths | `Frozen Protocol` |
| [src/language_compliance_v2.py](../src/language_compliance_v2.py) | Source-entity-preserving compliance scorer (`bn`, `hi`, `ta`) | Extracted span, question, passage, gold | Compliance category and script counts | `Frozen Protocol` |
| [src/language_compliance_v3_10lang.py](../src/language_compliance_v3_10lang.py) | 10-language compliance & Devanagari ambiguity classifier (`v3`) | Extracted span, lang, question, passage | Compliance and uncertainty labels | `Frozen Protocol` |
| [src/variant_b_10lang.py](../src/variant_b_10lang.py) | Unified 3-clause Variant B headers/footers across 10 languages | [src/build_ablation_prompts_v2.py](../src/build_ablation_prompts_v2.py) (`bn`, `hi`, `ta`) | `VARIANT_B_10LANG` templates | `Frozen Protocol` |
| [src/test_scoring_metrics.py](../src/test_scoring_metrics.py) | Unit tests for normalized EM and token F1 (`3` tests) | Synthetic Indic & Latin answers | Unittest pass/fail (`exit 0`) | `Completed Experiment` |
| [src/test_answer_extraction_v2.py](../src/test_answer_extraction_v2.py) | Unit tests for Extraction Protocol v2 (`10` tests) | Synthetic completions | Unittest pass/fail (`exit 0`) | `Completed Experiment` |
| [src/test_answer_extraction_v3_multilingual.py](../src/test_answer_extraction_v3_multilingual.py) | Unit tests for 10-language Extraction v3 (`7` tests) | Synthetic multilingual completions | Unittest pass/fail (`exit 0`) | `Completed Experiment` |
| [src/test_language_compliance_v2.py](../src/test_language_compliance_v2.py) | Unit tests for Language Compliance v2 (`7` tests) | Synthetic answers and passages | Unittest pass/fail (`exit 0`) | `Completed Experiment` |
| [src/test_language_compliance_v3_10lang.py](../src/test_language_compliance_v3_10lang.py) | Unit tests for 10-language Compliance v3 (`4` tests) | Synthetic answers across 10 scripts | Unittest pass/fail (`exit 0`) | `Completed Experiment` |
| [src/generate_long_context_datasets.py](../src/generate_long_context_datasets.py) | Track A/B prompt assembly + `proxy_encode` GGUF mirror | `data/raw/xquad_in/*`, `data/clean/dakshina/*` | `data/generated/pilot_tracks/*`, shared helper functions | `Frozen Protocol` (helper) |
| [src/validate_long_context_dataset.py](../src/validate_long_context_dataset.py) | Independent Track A/B GGUF token and offset validator | `data/generated/*` | `metadata/pilot_540_validation_report.csv`, summaries | `Completed Experiment` |
| [src/validate_inference_900.py](../src/validate_inference_900.py) | Post-run integrity checker for `Pilot-900` | `results/inference/pilot_900/*` | `validation_diagnostics.csv` | `Completed Experiment` |
| [src/analyze_pilot_900.py](../src/analyze_pilot_900.py) | Canonical 900-run scoring & clustered bootstrap pipeline | `results/inference/pilot_900/raw_generations.jsonl` | [results/analysis/pilot_900/](../results/analysis/pilot_900/) | `Completed Experiment` |
| [src/audit_prompt_diagnostics.py](../src/audit_prompt_diagnostics.py) | English drift and failure classification audit on Pilot-900 | `results/analysis/pilot_900/per_run_scoring.csv` | [results/analysis/prompt_diagnostic_audit/](../results/analysis/prompt_diagnostic_audit/) | `Completed Experiment` |
| [src/build_ablation_prompts_v3.py](../src/build_ablation_prompts_v3.py) | Build shared-context 270-run `A/B/C` prompts (v3) | `data/raw/xquad_in/*`, Dakshina, `build_ablation_prompts_v2.py` | `results/ablation_v3/prompt_variants_v3.jsonl`, manifest | `Completed Experiment` |
| [src/verify_ablation_preflight_v3.py](../src/verify_ablation_preflight_v3.py) | Verify `ablation_v3` hashes and shared-context parity | `results/ablation_v3/*` | [results/ablation_v3/ablation_config_hashes_v3.json](../results/ablation_v3/ablation_config_hashes_v3.json) | `Completed Experiment` |
| [src/run_ablation_v3_inference.py](../src/run_ablation_v3_inference.py) | Frozen executor for 270-run `ablation_v3` experiment | `results/ablation_v3/prompt_variants_v3.jsonl` | `results/inference/ablation_v3/*` | `Completed Experiment` |
| [src/validate_ablation_v3_completion.py](../src/validate_ablation_v3_completion.py) | Post-run diagnostic verification for `ablation_v3` | `results/inference/ablation_v3/raw_generations.jsonl` | `verification_summary.json`, `completion_report.md` | `Completed Experiment` |
| [src/analyze_ablation_v3.py](../src/analyze_ablation_v3.py) | Score `A/B/C` & compute paired contrasts (`N_clusters=10`) | `results/inference/ablation_v3/raw_generations.jsonl` | [results/analysis/ablation_v3/](../results/analysis/ablation_v3/) | `Completed Experiment` |
| [src/build_validation_prompts_v3.py](../src/build_validation_prompts_v3.py) | Build 258-run Variant B reserved 8-group dev prompts | `data/raw/xquad_in/*`, Dakshina | `results/inference/ablation_v3_validation/validation_prompts_258.jsonl` | `Completed Experiment` |
| [src/run_ablation_v3_validation.py](../src/run_ablation_v3_validation.py) | Frozen one-time executor for 258-run reserved validation | `validation_prompts_258.jsonl` | `results/inference/ablation_v3_validation/raw_generations.jsonl` | `Completed Experiment` |
| [src/analyze_ablation_v3_validation.py](../src/analyze_ablation_v3_validation.py) | Reserved-group generalization analysis (`N_clusters=8`) | `results/inference/ablation_v3_validation/*` | [results/inference/ablation_v3_validation/analysis/](../results/inference/ablation_v3_validation/analysis/) | `Completed Experiment` |
| [src/design_final_test_sample.py](../src/design_final_test_sample.py) | Passage-stratified `G=30` sample selector and feasibility audit | `data/raw/xquad_in_test/*` (read-only) | [results/analysis/final_test_design/](../results/analysis/final_test_design/) | `Completed Experiment` |
| [src/audit_xquad_test_common_pool.py](../src/audit_xquad_test_common_pool.py) | Audit 210-group common XQuAD-IN pool and GGUF capacities | `data/raw/xquad_in_test/*`, `final_test_design/*` | [results/analysis/final_test_design_v2/](../results/analysis/final_test_design_v2/) | `Completed Experiment` |
| [src/verify_final_test_readiness_invariants.py](../src/verify_final_test_readiness_invariants.py) | Verify 10-language Variant B wrappers & build `C-7` manifest spec | `results/analysis/final_test_design_v2/*`, [src/variant_b_10lang.py](../src/variant_b_10lang.py) | [results/analysis/final_test_readiness/](../results/analysis/final_test_readiness/) | `Completed Experiment` |
| [src/build_final_test_6300.py](../src/build_final_test_6300.py) | Generate 6,300 `C-7` prompts with 4-worker `llama-tokenize` check | `final_test_readiness/*`, `data/raw/xquad_in_test/*` | `data/generated/final_test_6300/*` | `Completed Experiment` |
| `src/validate_final_test_6300.py` | Local validator for 6,300 prompts (excluded in `.gitignore` due to local report links) | `data/generated/final_test_6300/*` | `results/analysis/final_test_readiness_v2/*` | `Completed Experiment` (local-only) |

## Audit and Deprecated Scripts (`src/`)

| File | Purpose | Inputs | Outputs | Status |
| :--- | :--- | :--- | :--- | :--- |
| [src/audit_xquad.py](../src/audit_xquad.py) | Download and inventory XQuAD-IN `dev` across 10 languages | HF `google/IndicGenBench_xquad_in` | `data/raw/xquad_in/*`, [metadata/xquad_inventory.csv](../metadata/xquad_inventory.csv) | `Historical Audit` |
| [src/audit_xquad_test.py](../src/audit_xquad_test.py) | Download and token-audit XQuAD-IN `test` across 10 languages | HF `google/IndicGenBench_xquad_in` | `data/raw/xquad_in_test/*`, [metadata/xquad_test_inventory.csv](../metadata/xquad_test_inventory.csv) | `Historical Audit` |
| [src/test_alignment_audit.py](../src/test_alignment_audit.py) | Audit XQuAD-IN `test` QID & passage-group alignment (`240` groups) | `data/raw/xquad_in_test/*` | [metadata/test_alignment_audit.csv](../metadata/test_alignment_audit.csv) | `Historical Audit` |
| [src/audit_xquad_train.py](../src/audit_xquad_train.py) | Inspect XQuAD-IN `train` split & combined `train+dev` capacity | `data/raw/xquad_in_train/*` | [metadata/xquad_train_inventory.csv](../metadata/xquad_train_inventory.csv) | `Historical Audit` |
| [src/check_split_leakage.py](../src/check_split_leakage.py) | Check exact normalized overlap between XQuAD-IN `dev` and `test` | `data/raw/xquad_in/*`, `xquad_in_test/*` | Console summary (`0` overlaps) | `Historical Audit` |
| [src/token_audit.py](../src/token_audit.py) | Audit per-example Sarvam-1 token counts on XQuAD-IN `dev` | `data/raw/xquad_in/*` | [metadata/token_audit_summary.csv](../metadata/token_audit_summary.csv) | `Historical Audit` |
| [src/alignment_audit.py](../src/alignment_audit.py) | Cross-language question ID alignment on token audit | [metadata/token_audit_examples.csv](../metadata/token_audit_examples.csv) | [metadata/aligned_token_comparison.csv](../metadata/aligned_token_comparison.csv) | `Historical Audit` |
| [src/paired_analysis.py](../src/paired_analysis.py) | Pivot matched cross-language token counts | [metadata/token_audit_examples.csv](../metadata/token_audit_examples.csv) | [metadata/paired_token_counts.csv](../metadata/paired_token_counts.csv) | `Historical Audit` |
| [src/answer_alignment_audit.py](../src/answer_alignment_audit.py) | Check exact-substring alignment between answers and passages | `data/raw/xquad_in/*` | [metadata/answer_alignment_audit.csv](../metadata/answer_alignment_audit.csv) | `Historical Audit` |
| [src/passage_audit.py](../src/passage_audit.py) | Count unique NFC passages per language on `dev` | `data/raw/xquad_in/*` | Console summary (`18` groups) | `Historical Audit` |
| [src/unique_passage_audit.py](../src/unique_passage_audit.py) | Summarize unique dev passage token lengths | `data/raw/xquad_in/*` | [metadata/unique_passage_audit.csv](../metadata/unique_passage_audit.csv) | `Historical Audit` |
| [src/audit_dev_methodology.py](../src/audit_dev_methodology.py) | First-stage dev capacity & contamination audit | `xquad_in`, `xquad_in_train`, `indicnews` | `metadata/dev_methodology_audit_report.md` | `Experimental / Deprecated` |
| [src/audit_dev_methodology_v2.py](../src/audit_dev_methodology_v2.py) | Corrected dev methodology & complete-prompt offset audit | `xquad_in`, `xquad_in_train` | [metadata/dev_methodology_v2_report.md](../metadata/dev_methodology_v2_report.md) | `Historical Audit` |
| [src/audit_dakshina.py](../src/audit_dakshina.py) | Initial Dakshina archive integrity & contamination audit | `data/raw/dakshina/*` | [metadata/dakshina_audit_report.md](../metadata/dakshina_audit_report.md) | `Historical Audit` |
| [src/audit_dakshina_policy.py](../src/audit_dakshina_policy.py) | Audit `text_freq` & build clean Dakshina distractor JSONLs | `data/raw/dakshina/*` | `data/clean/dakshina/*`, [metadata/dakshina_policy_report.md](../metadata/dakshina_policy_report.md) | `Historical Audit` |
| [src/inspect_indicnews.py](../src/inspect_indicnews.py) | Inspect HF `ayushbagaria17/indic-nlp` repository tree | Remote HF Hub API | [metadata/indicnews_ldc_inventory.csv](../metadata/indicnews_ldc_inventory.csv) | `Historical Audit` |
| [src/download_indicnews_pilot.py](../src/download_indicnews_pilot.py) | Download `bn`, `hi`, `ta` IndicNews validation CSVs | HF `ayushbagaria17/indic-nlp` | `data/raw/indicnews_valid/*` | `Historical Audit` |
| [src/audit_indicnews.py](../src/audit_indicnews.py) | Audit IndicNews length and script distribution | `data/raw/indicnews_valid/*` | [metadata/indicnews_quality_audit.csv](../metadata/indicnews_quality_audit.csv) | `Historical Audit` |
| [src/clean_indicnews.py](../src/clean_indicnews.py) | Filter/deduplicate IndicNews distractors (`>=100` tok) | `data/raw/indicnews_valid/*` | `data/clean/indicnews/*`, [metadata/indicnews_cleaning_report.csv](../metadata/indicnews_cleaning_report.csv) | `Historical Audit` |
| [src/score_extraction_v2_sensitivity.py](../src/score_extraction_v2_sensitivity.py) | Re-score `Pilot-900` under Extraction v2 as sensitivity check | `results/analysis/pilot_900/per_run_scoring.csv` | [results/ablation_v2/extraction_v2_sensitivity_summary.json](../results/ablation_v2/extraction_v2_sensitivity_summary.json) | `Completed Experiment` |
| [src/build_ablation_prompts_v2.py](../src/build_ablation_prompts_v2.py) | Early v2 ablation builder; `VARIANT_SPECS` imported by `v3` and `variant_b_10lang` | `data/raw/xquad_in/*`, Dakshina | `results/ablation_v2/*` | `Frozen Protocol` (`bn/hi/ta` `VARIANT_SPECS`) |
| [src/verify_ablation_preflight.py](../src/verify_ablation_preflight.py) | Preflight checker for superseded `ablation_v2` prompts | `results/ablation_v2/*` | `results/ablation_v2/preflight_validation_report.md` (local-only) | `Experimental / Deprecated` |
| [src/generate_ablation_docs_and_sheets.py](../src/generate_ablation_docs_and_sheets.py) | Generate `ablation_v2` blinded review sheet and hash manifest | `results/analysis/prompt_diagnostic_audit/*` | `results/ablation_v2/*` | `Experimental / Deprecated` |
| [src/build_long_context_dataset.py](../src/build_long_context_dataset.py) | Incomplete early prompt prototype | `data/raw/xquad_in/*` | `data/generated/pilot/*` (unused) | `Experimental / Deprecated` |
| [src/build_long_context_dataset.backup.py](../src/build_long_context_dataset.backup.py) | Backup of early incomplete prompt prototype | `data/raw/xquad_in/*` | `data/generated/pilot/*` (unused) | `Experimental / Deprecated` |

## Documentation and Configuration Files

| File | Purpose | Inputs | Outputs | Status |
| :--- | :--- | :--- | :--- | :--- |
| [README.md](../README.md) | Repository overview, setup, status, and license framing | Verified codebase and dev reports | GitHub landing page | `Active` |
| [AGENTS.md](../AGENTS.md) | Active invariants and AI agent safety protections | [AGENT.md](../AGENT.md), active runner state | Agent operational guardrails | `Active` |
| [configs/frozen_inference_config_v2.example.json](../configs/frozen_inference_config_v2.example.json) | Path-scrubbed reference copy of frozen inference config v2 | Local `frozen_inference_config_v2.json` | Public config template | `Frozen Protocol` |

## Proposed Post-Inference Reorganization and Rename Plan

No renames or directory moves should occur until [src/run_final_test_6300.py](../src/run_final_test_6300.py) and final scoring finish. Once all active runs are closed out, only genuinely ambiguous filenames or structural bottlenecks warrant changes:

| Current Path | Proposed Post-Campaign Action | Rationale |
| :--- | :--- | :--- |
| `src/test_alignment_audit.py` | Rename to `src/data/audit_xquad_test_alignment.py` | Prevents `pytest` discovery from executing a dataset audit script that writes CSVs |
| `src/build_long_context_dataset.backup.py` | Remove or move to `src/archive/` | Redundant backup superseded by [src/generate_long_context_datasets.py](../src/generate_long_context_datasets.py) |
| `src/build_long_context_dataset.py` | Move to `src/archive/` | Prevents confusion with `generate_long_context_datasets.py` |
| `src/test_*.py` (`5` unittest modules) | Move to `tests/` | Follows standard Python layout once `pyproject.toml` or `PYTHONPATH=src` is configured |
| `src/*.py` (audit, prompt, inference, eval, analysis) | Group into `src/{data,tokenization,inference,evaluation,analysis}/` | Separates flat scripts by pipeline stage once cross-script imports are updated |
| `src/validate_final_test_6300.py` | Replace local report links with relative paths | Enables committing validator safely after `final_test_6300` completion |
