# Changelog

All notable research and software milestones in this repository are recorded chronologically using verified artifact dates.

## 2026-12-18

- Drafted and validated the first complete working manuscript ([docs/manuscript.md](./docs/manuscript.md); [docs/manuscript_checks.md](./docs/manuscript_checks.md))—a working draft that has not been externally peer-reviewed.
- Added the `31`-source literature review ([docs/related_work.md](./docs/related_work.md)), structured comparison matrix ([docs/paper_comparison.csv](./docs/paper_comparison.csv)), research-gap analysis ([docs/research_gap.md](./docs/research_gap.md)), paper plan ([docs/paper_plan.md](./docs/paper_plan.md)), and verified BibTeX bibliography ([docs/references.bib](./docs/references.bib)).
- Conducted an internal three-perspective simulated academic review (distinct from external peer review) and applied targeted scientific revisions: upfront study-scope qualifiers, `4K` anchor vs. `8K–16K` paired framing, Table 3 clustered-bootstrap 95% F1 intervals, Table 4 distractor-density and Devanagari attribution breakdowns, exploratory/small-cluster (`G = 5`) labels, and `12K/16K` floor-effect tie framing.
- Generated and verified three data-driven vector figures (`experiment_pipeline.svg`, `qa_results_by_context.svg`, `evidence_position_results.svg`) via [create_paper_figures.py](./docs/paper_assets/create_paper_figures.py).
- Updated [README.md](./README.md) and [ROADMAP.md](./ROADMAP.md) for public release of the manuscript and supporting research documentation.

## 2026-12-17

- Completed all `6,300` sequential CPU runs for the ten-language held-out `C-7` evaluation (`348.75 h` total wall time, `0` quarantined lines) and verified hashes via [validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py).
- Added [analyze_final_test_6300.py](./src/analyze_final_test_6300.py) and generated final summary tables, paired contrasts, and `G = 30` clustered bootstrap intervals under `results/analysis/final_test_6300/`.
- Completed an independent reproducibility and statistical audit passing `27 / 27` checks, with exact per-run recomputation (`0.0` max EM/F1 difference) and validated passage-group bootstrap intervals ([independent_audit_report.md](./results/analysis/final_test_6300/independent_audit_report.md)).
- Updated [README.md](./README.md) and [ROADMAP.md](./ROADMAP.md) with verified `C-7` results and post-evaluation stages.

## 2026-12-11

- Checkpointed `4,099 / 6,300` (`65.06%`, `0` errors) held-out `C-7` runs (`~121.3` hours remaining at current CPU throughput).
- Added unit tests for normalized EM/F1 ([test_scoring_metrics.py](./src/test_scoring_metrics.py)) and a read-only runtime progress reporter ([check_final_test_progress.py](./src/check_final_test_progress.py)).
- Updated project roadmap, limitations, and technical docs with remaining post-inference steps and plain prose style cleanup.
- Launched sequential single-runner inference for the 6,300-run ten-language `C-7` evaluation (`4096_native`, `8192_native`, `8192_yarn_scale2`, `12288_native`, `12288_yarn_scale2`, `16384_native`, `16384_yarn_scale2`) in [run_final_test_6300.py](./src/run_final_test_6300.py).

## 2026-11-29

- Built and validated `6,300` frozen `C-7` prompts across 10 Indic languages (`bn`, `gu`, `hi`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`, `te`) and `2,700` byte-identical `Native` vs `YaRN` prompt pairs in [build_final_test_6300.py](./src/build_final_test_6300.py) and `src/validate_final_test_6300.py` (local-only).
- Implemented 10-language Variant B templates ([variant_b_10lang.py](./src/variant_b_10lang.py)), multilingual Extraction Protocol v3 ([answer_extraction_v3_multilingual.py](./src/answer_extraction_v3_multilingual.py)), and script-aware Compliance v3 ([language_compliance_v3_10lang.py](./src/language_compliance_v3_10lang.py)) with unit tests.
- Added post-inference verifier [validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py).

## 2026-11-28

- Completed 258-run reserved 8-group Variant B development validation ([run_ablation_v3_validation.py](./src/run_ablation_v3_validation.py), [analyze_ablation_v3_validation.py](./src/analyze_ablation_v3_validation.py)).
- Completed the 10-language common XQuAD-IN 210-group distractor pool audit and `C-7` feasibility analysis ([audit_xquad_test_common_pool.py](./src/audit_xquad_test_common_pool.py), [design_final_test_sample.py](./src/design_final_test_sample.py)).

## 2026-11-27

- Executed and scored the 270-run `ablation_v3` experiment across Variants A, B, and C ([run_ablation_v3_inference.py](./src/run_ablation_v3_inference.py), [analyze_ablation_v3.py](./src/analyze_ablation_v3.py)); selected Variant B.
- Implemented Extraction Protocol v2 ([answer_extraction_v2.py](./src/answer_extraction_v2.py)), Entity-Preserving Language Compliance v2 ([language_compliance_v2.py](./src/language_compliance_v2.py)), and full `Pilot-900` statistical analysis ([analyze_pilot_900.py](./src/analyze_pilot_900.py)).

## 2026-11-25

- Audited Dakshina (`bn`, `hi`, `ta`) provenance and cross-split contamination ([audit_dakshina.py](./src/audit_dakshina.py), [audit_dakshina_policy.py](./src/audit_dakshina_policy.py)).
- Built Track A and Track B prompt benchmarks verified via live `llama-tokenize.exe` ([generate_long_context_datasets.py](./src/generate_long_context_datasets.py), [validate_long_context_dataset.py](./src/validate_long_context_dataset.py)).
- Froze `sarvam1_inference_config_v2` and launched 900-run pilot inference ([run_sarvam_inference.py](./src/run_sarvam_inference.py)).

## 2026-11-24

- Audited XQuAD-IN `dev` and `test` splits, zero dev/test normalized overlap, and Sarvam-1 tokenization profiles across 10 languages ([audit_xquad.py](./src/audit_xquad.py), [check_split_leakage.py](./src/check_split_leakage.py), [token_audit.py](./src/token_audit.py)).
- Ran initial CPU `llama.cpp` latency baselines (`results/baseline.md`, `results/native-context-depth.md`).
