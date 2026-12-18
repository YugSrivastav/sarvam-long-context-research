# Evaluating and Extending the Effective Long-Context Capacity of Sarvam-1 Across Indic Languages

Empirical study measuring context-grounded question answering on `sarvamai/sarvam-1` across ten Indic languages (`bn`, `gu`, `hi`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`, `te`), context lengths (`4,096` to `16,384` tokens), and evidence placements (`10%`, `50%`, `90%`). The project tests whether inference-time RoPE scaling (`YaRN scale=2.0`) extends usable context beyond Sarvam-1's native `8,192`-token pretraining limit without hurting native-range accuracy.

See [AGENTS.md](./AGENTS.md) for active experiment protections, [ROADMAP.md](./ROADMAP.md) for current milestones, [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) for implementation details, and [docs/file-index.md](./docs/file-index.md) for the script inventory.

## How It Works

![Research workflow](./docs/assets/workflow.svg)

Source datasets from XQuAD-IN and Dakshina undergo normalized split-isolation checks, cross-language answer-contamination filtering, and GGUF tokenization checks (`llama-tokenize`) keeping a `64`-token generation reserve. Prompt builders place intact evidence passages inside distractor contexts (`[Document <id>]`), run greedy CPU inference via `llama.cpp`, extract spans without mutating raw outputs, and score Normalized Exact Match, whitespace-token F1, script-aware language compliance, and clustered bootstrap confidence intervals.

## Architecture

![Research architecture](./docs/assets/architecture.svg)

Verified source modules and supporting artifacts in this repository:

- [src/variant_b_10lang.py](./src/variant_b_10lang.py): Frozen 3-clause localized prompt instructions (`Variant B`) across all 10 target Indic scripts.
- [src/generate_long_context_datasets.py](./src/generate_long_context_datasets.py): Track A/B prompt assembly, HF-to-GGUF `proxy_encode` mirror, and sentence-boundary packing helpers.
- [src/build_ablation_prompts_v3.py](./src/build_ablation_prompts_v3.py): Builds shared-context three-variant (`A/B/C`) development ablation prompts (`270` runs).
- [src/build_validation_prompts_v3.py](./src/build_validation_prompts_v3.py): Builds frozen Variant B prompts across 8 reserved development passage groups (`258` runs).
- [src/build_final_test_6300.py](./src/build_final_test_6300.py): Generates the 6,300-run `C-7` held-out prompt dataset (`3,600` unique contexts verified via `llama-tokenize`, `2,700` paired `Native/YaRN` parity hashes).
- [src/run_sarvam_inference.py](./src/run_sarvam_inference.py): Frozen greedy CPU inference runner (`seed=20261125`, `n_predict=64`) and `llama.cpp` `stderr` RoPE/KV verifier.
- [src/run_final_test_6300.py](./src/run_final_test_6300.py): Sequential single-runner byte-offset executor for the 6,300-run `C-7` evaluation (`fcntl` and `tasklist` locks).
- [src/check_final_test_progress.py](./src/check_final_test_progress.py): Read-only runtime telemetry reporter for `runs_manifest.csv`.
- [src/validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py): Post-inference non-scoring verifier checking unique IDs, hash parity, RoPE scales, and quarantine records.
- [src/analyze_final_test_6300.py](./src/analyze_final_test_6300.py): Final `C-7` extraction (`v3`), EM/F1 scoring, 10-language compliance, and passage-group clustered bootstrap pipeline (`G = 30`).
- [src/answer_extraction_v3_multilingual.py](./src/answer_extraction_v3_multilingual.py): Deterministic Protocol v3 span extractor across all 10 Indic scripts and English (`v1` and `v2` frozen separately).
- [src/scoring_metrics.py](./src/scoring_metrics.py): Unicode `NFC` + casefold + `P*` punctuation normalization, Exact Match, and whitespace-token F1.
- [src/language_compliance_v3_10lang.py](./src/language_compliance_v3_10lang.py): Passage-allowlist script compliance scorer separating shared Devanagari uncertainty (`hi` vs `mr`) from script errors.
- [src/analyze_pilot_900.py](./src/analyze_pilot_900.py), [src/analyze_ablation_v3.py](./src/analyze_ablation_v3.py), and [src/analyze_ablation_v3_validation.py](./src/analyze_ablation_v3_validation.py): Clustered bootstrap evaluation (`10,000` replicates) over question IDs and passage groups.
- [configs/frozen_inference_config_v2.example.json](./configs/frozen_inference_config_v2.example.json): Path-scrubbed public reference copy of frozen decoding and YaRN parameters.

## Getting Started

Reproducing model inference or re-running corpus builders requires external downloads not bundled in this repository: Python `3.12`, the quantized `bartowski/sarvam-1-GGUF` checkpoint (`sarvam-1-Q4_K_M.gguf`), `google/IndicGenBench_xquad_in` and `google-research-datasets/dakshina` datasets, and a CPU build of `llama.cpp` (`llama-completion` / `llama-tokenize`, verified against build `10034 (505b1ed15)`). Paths to the external `llama.cpp` binary are configured in [src/run_sarvam_inference.py](./src/run_sarvam_inference.py).

| Component | Verified Version | Purpose |
| :--- | :--- | :--- |
| Python | `3.12.3` | Core runtime and standard library unit tests |
| `transformers` / `tokenizers` | `5.24.1` / `0.23.3` | Sarvam-1 tokenizer inspection and `proxy_encode` |
| `huggingface_hub` / `datasets` | `2.4.0` / `5.2.0` | Dataset retrieval and local HF cache lookup |
| `pandas` / `numpy` / `pyarrow` | `3.1.1` / `2.5.5` / `26.0.1` | Manifest processing and bootstrap intervals |

Environment setup:

```bash
python3.12 -m venv .venv
.venv/bin/pip install huggingface_hub datasets pandas numpy pyarrow transformers tokenizers sentencepiece safetensors
```

Dataset download and split-leakage audits:

```bash
.venv/bin/python src/audit_xquad.py
.venv/bin/python src/audit_xquad_test.py
.venv/bin/python src/check_split_leakage.py
```

Running offline unit tests (`31` test cases across scoring, Extraction v2/v3, and Language Compliance v2/v3):

```bash
.venv/bin/python src/test_scoring_metrics.py
.venv/bin/python src/test_answer_extraction_v2.py
.venv/bin/python src/test_answer_extraction_v3_multilingual.py
.venv/bin/python src/test_language_compliance_v2.py
.venv/bin/python src/test_language_compliance_v3_10lang.py
```

Check read-only inference campaign progress:

```bash
.venv/bin/python src/check_final_test_progress.py
```

Do not run [src/test_alignment_audit.py](./src/test_alignment_audit.py) as a unit test; it is a dataset alignment audit script that writes [metadata/test_alignment_audit.csv](./metadata/test_alignment_audit.csv). Inspect CLI flags before invoking any inference script (`--help`):

```bash
.venv/bin/python src/run_sarvam_inference.py --help
.venv/bin/python src/run_final_test_6300.py --help
```

## Research Status

This is independent research maintained by one researcher:

- Development experiments (`Pilot-900`, `ablation_v3`, and the 258-run reserved 8-group validation) are complete and frozen ([docs/preliminary-findings.md](./docs/preliminary-findings.md)).
- The final ten-language, 6,300-run held-out `C-7` evaluation is complete (`6,300 / 6,300` unique error-free runs, `0` quarantined lines, `348.75 h` total inference wall time).
- Scoring, passage-group clustered bootstrap analysis, and an independent `27 / 27` check reproducibility audit are complete ([results/analysis/final_test_6300/independent_audit_report.md](./results/analysis/final_test_6300/independent_audit_report.md)).

## Research Paper

**Working Title:** *Does Inference-Time YaRN Extend Usable Long-Context QA? A Ten-Language Indic Evaluation of Sarvam-1*

> **Status:** Working research manuscript ([docs/manuscript.md](./docs/manuscript.md)). It has **not** been externally peer-reviewed, accepted, or published in an academic venue.

- **Central finding:** Inference-time `YaRN scale = 2.0` substantially improves output morphology (reducing raw `U+FFFD` incidence) and raises target-language compliance at `12K–16K` tokens, but does **not** restore reliable multi-passage QA retrieval. Within the native `8K` window, accuracy decays from `4K` to `8K` and follows a monotonic recency gradient (`90% > 50% > 10%`).
- **Study boundaries:** Evaluates one `2.53B`-parameter base model (`sarvamai/sarvam-1`), `Q4_K_M` quantization, CPU-only inference, zero-shot `64`-token completion, one inference-time YaRN schedule (`scale = 2.0` without weight updates), and ten Indic languages across nine writing systems.

**Manuscript & Research Artifacts:**

- Complete manuscript: [docs/manuscript.md](./docs/manuscript.md) ([validation checks](./docs/manuscript_checks.md))
- Literature review & comparison: [docs/related_work.md](./docs/related_work.md) and [docs/paper_comparison.csv](./docs/paper_comparison.csv)
- Research-gap analysis & paper plan: [docs/research_gap.md](./docs/research_gap.md) and [docs/paper_plan.md](./docs/paper_plan.md)
- Bibliography (`31` verified sources): [docs/references.bib](./docs/references.bib)
- Vector figures ([generator script](./docs/paper_assets/create_paper_figures.py)): [experiment_pipeline.svg](./docs/paper_assets/experiment_pipeline.svg), [qa_results_by_context.svg](./docs/paper_assets/qa_results_by_context.svg), [evidence_position_results.svg](./docs/paper_assets/evidence_position_results.svg)
- Verified `C-7` summary metrics & audit: [results/analysis/final_test_6300/independent_audit_report.md](./results/analysis/final_test_6300/independent_audit_report.md)

## Final Held-Out C-7 Results

### Experimental Design

The final held-out evaluation is distinct from the three-language development experiments (`Pilot-900`, `ablation_v3`, and reserved dev validation). It evaluates frozen `Variant B` instructions across `10` Indic languages (`bn`, `gu`, `hi`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`, `te`), `30` stratified XQuAD-IN test evidence passage groups (`G = 30`), `3` evidence positions (`10%`, `50%`, `90%`), and `7` inference conditions (`4K Native`, `8K Native`, `8K YaRN scale 2`, `12K Native`, `12K YaRN scale 2`, `16K Native`, `16K YaRN scale 2`) for `6,300` total runs (`900` per condition). Confidence intervals and paired contrasts use a `10,000`-replicate passage-group clustered bootstrap (`G = 30`, `seed = 20261125`) via [src/analyze_final_test_6300.py](./src/analyze_final_test_6300.py).

### Primary Results

| Condition (`n = 900` each) | EM `[95% CI]` | F1 `[95% CI]` | Language Compliance `[95% CI]` |
| :--- | :---: | :---: | :---: |
| `4K Native` | `0.2367` `[0.1578, 0.3244]` | `0.3480` `[0.2779, 0.4282]` | `97.89%` `[96.67%, 98.89%]` |
| `8K Native` | `0.1556` `[0.1022, 0.2178]` | `0.2409` `[0.1886, 0.2992]` | `93.56%` `[89.89%, 96.78%]` |
| `8K YaRN scale 2` | `0.1178` `[0.0689, 0.1778]` | `0.1923` `[0.1389, 0.2537]` | `94.56%` `[92.11%, 96.67%]` |
| `12K Native` | `0.0000` `[0.0000, 0.0000]` | `0.0009` `[0.0002, 0.0018]` | `41.00%` `[37.44%, 44.56%]` |
| `12K YaRN scale 2` | `0.0056` `[0.0000, 0.0144]` | `0.0226` `[0.0097, 0.0390]` | `76.67%` `[71.67%, 81.44%]` |
| `16K Native` | `0.0000` `[0.0000, 0.0000]` | `0.0017` `[0.0005, 0.0035]` | `8.56%` `[6.44%, 10.67%]` |
| `16K YaRN scale 2` | `0.0000` `[0.0000, 0.0000]` | `0.0055` `[0.0021, 0.0096]` | `81.67%` `[76.22%, 86.56%]` |

Key findings from the paired comparisons:

1. **Native-range performance declines from `4K` to `8K`:** Paired `8K Native - 4K Native` drops by `ΔEM = -0.0811` and `ΔF1 = -0.1071` (`95% CI [-0.1569, -0.0617]`).
2. **`YaRN scale 2` slightly degrades `8K` native-range accuracy:** Paired `8K YaRN - 8K Native` yields `ΔEM = -0.0378` and `ΔF1 = -0.0486` (`95% CI [-0.0735, -0.0237]`).
3. **Unscaled Native RoPE beyond `8K` severely degrades:** At `12K` and `16K` Native, EM is `0.0000` (`F1 = 0.0009` and `0.0017`), raw `U+FFFD` corruption reaches `48.78%` and `42.22%`, and `16K Native` exhibits `52.67%` malformed outputs (`52.44%` repetitive loops).
4. **`YaRN scale 2` substantially stabilizes output morphology at `12K` and `16K`:** Language compliance rises by `+35.67` percentage points at `12K` (`41.00% -> 76.67%`) and `+73.11` percentage points at `16K` (`8.56% -> 81.67%`), while raw `U+FFFD` drops to `2.67%-2.78%`.
5. **Improved output stability does not restore reliable multi-document QA retrieval:** At `12K` and `16K`, `YaRN` retrieval remains near floor (`12K` `EM = 0.0056`, `F1 = 0.0226`; `16K` `EM = 0.0000`, `F1 = 0.0055`). These results do not support claims of reliable `16K` retrieval extension.

### Evidence Position x Condition

Pooled across all `7` conditions (`n = 2,100` per position):

| Evidence Position | F1 `[95% CI]` | EM `[95% CI]` |
| :--- | :---: | :---: |
| `10%` | `0.0745` `[0.0498, 0.1036]` | `0.0414` `[0.0205, 0.0667]` |
| `50%` | `0.1037` `[0.0786, 0.1321]` | `0.0662` `[0.0410, 0.0957]` |
| `90%` | `0.1697` `[0.1368, 0.2052]` | `0.1133` `[0.0790, 0.1514]` |

Condition-specific position results (`n = 300` per cell in [evidence_position_comparison.csv](./results/analysis/final_test_6300/evidence_position_comparison.csv)):

| Condition | `10%` F1 | `50%` F1 | `90%` F1 |
| :--- | :---: | :---: | :---: |
| `4K Native` | `0.2392` | `0.3669` | `0.4381` |
| `8K Native` | `0.1048` | `0.1968` | `0.4211` |
| `8K YaRN scale 2` | `0.1256` | `0.1487` | `0.3025` |
| `12K Native` | `0.0008` | `0.0011` | `0.0006` |
| `12K YaRN scale 2` | `0.0442` | `0.0042` | `0.0194` |
| `16K Native` | `0.0018` | `0.0017` | `0.0017` |
| `16K YaRN scale 2` | `0.0053` | `0.0065` | `0.0046` |

Recency strongly governs retrieval in conditions where QA remains functional (`4K Native`, `8K Native`, and `8K YaRN scale 2`). At `12K-16K` (`F1` `0.0006` to `0.0442`), extended-context retrieval collapse dominates and the position gradient is no longer the primary explanatory factor.

### Cross-Language and Scoring Observations

- Pooled language F1 (`n = 630` per language) ranges from `0.0832` in Marathi (`mr`) to `0.1387` in Hindi (`hi`) ([per_language_metrics.csv](./results/analysis/final_test_6300/per_language_metrics.csv)).
- Shared-Devanagari uncertainty (`uncertain_shared_script`) is isolated strictly to Devanagari (`hi`: `202`, `mr`: `227`, `0` across the other `8` scripts), with `0` opposite-language Devanagari mismatches.
- Exact-substring references (`n = 5,355`) score `F1 = 0.1186` and `EM = 0.0758`, whereas non-substring translated references (`n = 945`) score `F1 = 0.0765` and `EM = 0.0336` ([subgroup_sensitivity_summary.csv](./results/analysis/final_test_6300/subgroup_sensitivity_summary.csv)). Automated text-overlap metrics penalize valid paraphrased or inflected translations that do not match the translated reference surface form, though restricting to exact-substring items preserves all primary conclusions.

### Statistical Reporting and Artifacts

All confidence intervals and paired contrasts use passage-group clustered bootstrap resampling (`G = 30` clusters, `10,000` replicates, `seed = 20261125`). Paired contrasts preserve the exact `(evidence_group_id, question_id, language_code, requested_position_pct)` pairing and compute intervals directly from the bootstrap distribution of paired differences rather than comparing independent intervals.

Detailed final artifacts under [results/analysis/final_test_6300/](./results/analysis/final_test_6300/):
- [per_condition_metrics.csv](./results/analysis/final_test_6300/per_condition_metrics.csv)
- [paired_comparisons_summary.csv](./results/analysis/final_test_6300/paired_comparisons_summary.csv)
- [per_language_metrics.csv](./results/analysis/final_test_6300/per_language_metrics.csv)
- [evidence_position_comparison.csv](./results/analysis/final_test_6300/evidence_position_comparison.csv)
- [subgroup_sensitivity_summary.csv](./results/analysis/final_test_6300/subgroup_sensitivity_summary.csv)
- [reproducibility_manifest.json](./results/analysis/final_test_6300/reproducibility_manifest.json)
- [independent_audit_report.md](./results/analysis/final_test_6300/independent_audit_report.md)
- [independent_audit_checks.csv](./results/analysis/final_test_6300/independent_audit_checks.csv)
- [independent_recomputed_metrics.csv](./results/analysis/final_test_6300/independent_recomputed_metrics.csv)

## Preliminary Findings

Development results on XQuAD-IN `dev` ([docs/preliminary-findings.md](./docs/preliminary-findings.md)) separate surface output stability, language compliance, and retrieval accuracy:

| Experiment | Scope | Key Development Observation |
| :--- | :--- | :--- |
| `Pilot-900` | `900` runs (`4K-16K`, English framing `A`) | Unscaled `>8K` Native RoPE collapsed (`100%` non-target script errors at `16K`). `YaRN scale=2.0` stabilized output morphology (`0%` non-target script errors) while retrieval F1 remained near floor (`0.017` at `16K`) and English framing caused `259` valid English answers scoring `0.0` F1 |
| `ablation_v3` | `270` runs (`Variants A/B/C`) | Localizing instructions (`Variant B`) eliminated unprompted English drift (`34/90 -> 0/90`) and increased pooled compliance (`58.9% -> 93.3%`) and F1 (`0.058 -> 0.206`), while `16K` YaRN retrieval remained `0/90` EM (`F1 = 0.0054` for `B`) |
| Reserved Validation | `258` runs (`Variant B`, `8` unseen dev groups) | Native-window compliance (`95.35%-96.85%`) and `4K` accuracy (`0.2910` EM, `0.4161` F1) transferred cleanly, revealing monotonic decay (`4K > 8K >> 16K`) and confirming `16K` YaRN retrieval collapse (`0/86` EM) |

Development findings do not establish that inference-time YaRN restores usable multi-document QA retrieval beyond `8,192` tokens. Indic prompt translation reviews were model-assisted rather than human native-speaker signed off.

## Documentation

| Document | Contents |
| :--- | :--- |
| [docs/research-overview.md](./docs/research-overview.md) | Research question, scope, and phased gates |
| [docs/experimental-methodology.md](./docs/experimental-methodology.md) | Frozen decoding, Native vs YaRN RoPE specs, `C-7` matrix |
| [docs/dataset-methodology.md](./docs/dataset-methodology.md) | XQuAD-IN split isolation, Dakshina filtering, GGUF packing |
| [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) | Pipeline implementation and manifest hash bindings |
| [docs/file-index.md](./docs/file-index.md) | Script inventory, statuses, and post-campaign rename plan |
| [docs/preliminary-findings.md](./docs/preliminary-findings.md) | Detailed `Pilot-900`, `ablation_v3`, and validation breakdown |
| [docs/limitations.md](./docs/limitations.md) | Model, dataset, statistical power, and release constraints |
| [docs/manuscript.md](./docs/manuscript.md) | Complete working research manuscript (not externally peer-reviewed) |
| [docs/related_work.md](./docs/related_work.md) | Literature synthesis across `31` sources (`6` thematic areas) |
| [docs/paper_comparison.csv](./docs/paper_comparison.csv) | Structured comparison matrix of reviewed literature |
| [docs/research_gap.md](./docs/research_gap.md) | Closest prior studies, contribution bounds, and threats to validity |
| [docs/references.bib](./docs/references.bib) | Verified BibTeX entries (`31` sources) |
| [docs/paper_plan.md](./docs/paper_plan.md) | Section-by-section manuscript outline and artifact map |
| [docs/manuscript_checks.md](./docs/manuscript_checks.md) | Word count, citation, terminology, and CSV verification log |

## Licensing and Attribution

| Resource | Licensing Treatment |
| :--- | :--- |
| Original project code (`src/`) | MIT License ([LICENSE](./LICENSE)) |
| Original project documentation (`docs/`, root Markdown) | MIT License ([LICENSE](./LICENSE)) |
| `sarvamai/sarvam-1` & `bartowski/sarvam-1-GGUF` weights | Sarvam AI Research License (non-commercial research only; weights not redistributed) |
| `google/IndicGenBench_xquad_in` (XQuAD-IN) | `CC BY-SA 4.0` with attribution; raw splits excluded from repository |
| `google-research-datasets/dakshina` | `CC BY-SA 4.0` with attribution; raw archives excluded from repository |
| Third-party tools (`llama.cpp`, inspected reference code) | Their respective upstream terms (MIT License) |

MIT licensing applies only to original scripts and documentation authored in this repository and does not supersede upstream dataset or model restrictions. Citation details are in [CITATION.cff](./CITATION.cff).
