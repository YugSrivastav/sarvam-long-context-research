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
- [src/check_final_test_progress.py](./src/check_final_test_progress.py): Read-only runtime telemetry and remaining-time reporter for `runs_manifest.csv` (`4,099 / 6,300` runs done as of `2026-12-11`).
- [src/validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py): Post-inference non-scoring verifier checking unique IDs, hash parity, RoPE scales, and quarantine records.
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

This is ongoing independent research maintained by one researcher:

- The 900-run RoPE pilot (`Pilot-900`, `bn/hi/ta`) is complete ([per_condition_metrics.csv](./results/analysis/pilot_900/per_condition_metrics.csv)).
- The 270-run prompt ablation (`ablation_v3`, Variants `A/B/C`) is complete, selecting localized `Variant B` ([per_variant_summary.csv](./results/analysis/ablation_v3/per_variant_summary.csv)).
- The 258-run reserved 8-group development validation (`Variant B`) is complete ([validation_summary.csv](./results/inference/ablation_v3_validation/analysis/validation_summary.csv)).
- The final ten-language, 6,300-run held-out `C-7` evaluation is running sequentially (`concurrency = 1`) via [src/run_final_test_6300.py](./src/run_final_test_6300.py): `4,099 / 6,300` runs (`65.06%`, `0` errors) checkpointed as of `2026-12-11`, with ~`121.3` hours (`5.05` days) estimated remaining.

## What Needs to Be Done Next

1. Finish the remaining `2,201` sequential runs on `C-7` under the frozen CPU configuration.
2. Run [src/validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py) to confirm `6,300` unique completions, `2,700` paired prompt/context hashes, and runtime RoPE settings (`Native` `freq_scale=1.0` vs `YaRN` `freq_scale=0.5`).
3. Implement `src/analyze_final_test_6300.py` using frozen v3 extraction ([answer_extraction_v3_multilingual.py](./src/answer_extraction_v3_multilingual.py)), [scoring_metrics.py](./src/scoring_metrics.py), and 10-language compliance ([language_compliance_v3_10lang.py](./src/language_compliance_v3_10lang.py)) clustered by the `30` passage groups.
4. Compute paired `Native` vs `YaRN` contrasts (`8K`, `12K`, `16K`), context-decay curves (`4K -> 16K`), evidence-position curves (`10%`, `50%`, `90%`), per-language breakdowns across all 10 scripts, and subgroup sensitivity tables (valid-only outputs and exact-substring answers).
5. Clean up historical workspace layout (`tests/` separation and `validate_final_test_6300.py` path cleanup per [docs/file-index.md](./docs/file-index.md)) once `final_test_6300` closes out.

No held-out test scores or conclusions from the `6,300`-run experiment exist or are published before completion and post-run validation.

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
