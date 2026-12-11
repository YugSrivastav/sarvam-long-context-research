# Agent Instructions

This repository contains an ongoing, single-researcher empirical study evaluating and attempting to extend the effective long-context QA capacity of `sarvamai/sarvam-1` across ten Indic languages. The historical baseline instructions in [AGENT.md](./AGENT.md) remain preserved; this file documents the current active codebase, invariants, and execution protections.

## Current Research Status

| Stage | Scope | Status | Artifact Location |
| :--- | :--- | :--- | :--- |
| Corpus and leakage audits | XQuAD-IN (`dev`/`train`/`test`), Dakshina, IndicNews | Completed | [metadata/](./metadata/) (`5` answer-text CSVs & `.md` summaries gitignored) |
| RoPE Pilot (`Pilot-900`) | 900 runs (`bn`, `hi`, `ta`; Track A/B; Native vs YaRN) | Completed | [results/analysis/pilot_900/](./results/analysis/pilot_900/) (CSV tables committed; `.md` reports local-only) |
| Prompt ablation (`ablation_v3`) | 270 runs (`A/B/C` x `4K/8K/16K`); Variant B selected | Completed | [results/analysis/ablation_v3/](./results/analysis/ablation_v3/) |
| Reserved dev validation | 258 runs across 8 held-out dev passage groups (`Variant B`) | Completed | `results/inference/ablation_v3_validation/analysis/` (CSV summaries committed) |
| `C-7` prompt build (`6,300`) | `G=30` evidence vs `210` common distractors across 10 languages | Completed (Frozen) | `data/generated/final_test_6300/` (gitignored) |
| Final `C-7` CPU inference | Sequential single-runner execution (`concurrency = 1`) | Active (`4,099 / 6,300` done as of `2026-12-11`) | `results/inference/final_test_6300/` (gitignored) |
| Final completion & statistical scoring | Post-run validation, planned `analyze_final_test_6300.py`, Extraction v3, EM/F1/compliance (`G=30`) | Planned (Locked until `6,300` complete) | [src/validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py) |

## Required Protections During Active Inference

Do not modify, move, rename, or delete any of the following while [run_final_test_6300.py](./src/run_final_test_6300.py) is executing:

- Running scripts and frozen shared helpers: [src/run_final_test_6300.py](./src/run_final_test_6300.py), [src/run_sarvam_inference.py](./src/run_sarvam_inference.py), [src/validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py).
- Frozen prompt inputs: `data/generated/final_test_6300/final_test_prompts_6300.jsonl`, `final_test_manifest_6300.csv`, `final_test_paired_parity_2700.csv`, `final_test_hashes.json`.
- Frozen inference configs and outputs: `results/inference/frozen_inference_config_v2.json`, `results/inference/final_test_6300/`.
- Raw held-out splits and completed results: `data/raw/xquad_in_test/`, `results/inference/pilot_900/`, `results/inference/ablation_v3/`, `results/inference/ablation_v3_validation/`.

Operational and scientific integrity rules:

- Never launch a second inference runner or parallel `llama-completion.exe` process (`concurrency = 1`, peak host RAM reaches `3,407 MiB` steady plus `1,019 MiB` CPU repack during load on 16 GiB RAM).
- Never run `git clean`, `git reset --hard`, or automated file reorganizers while artifacts and logs are active.
- Never score EM, Token F1, or language compliance on `results/inference/final_test_6300/` or tune prompts/RoPE parameters until all 6,300 runs pass post-run validation.
- Never silently modify raw datasets or commit raw datasets, GGUF binaries, large prompt JSONLs, raw model generations, machine-local paths, or credentials.

## Software Architecture and Codebase Map

Full architectural flow and per-file inventory are documented in [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) and [docs/file-index.md](./docs/file-index.md).

- Dataset auditing and design: [src/audit_xquad.py](./src/audit_xquad.py), [src/check_split_leakage.py](./src/check_split_leakage.py), [src/audit_dakshina_policy.py](./src/audit_dakshina_policy.py), [src/audit_xquad_test_common_pool.py](./src/audit_xquad_test_common_pool.py), [src/design_final_test_sample.py](./src/design_final_test_sample.py).
- Prompt assembly and GGUF tokenization: [src/generate_long_context_datasets.py](./src/generate_long_context_datasets.py), [src/variant_b_10lang.py](./src/variant_b_10lang.py), [src/build_final_test_6300.py](./src/build_final_test_6300.py), `src/validate_final_test_6300.py` (local-only; excluded in `.gitignore`).
- CPU inference and completion validation: [src/run_sarvam_inference.py](./src/run_sarvam_inference.py), [src/run_ablation_v3_inference.py](./src/run_ablation_v3_inference.py), [src/run_final_test_6300.py](./src/run_final_test_6300.py), [src/validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py).
- Extraction, metrics, compliance, and stats: [src/answer_extraction.py](./src/answer_extraction.py), [src/answer_extraction_v2.py](./src/answer_extraction_v2.py), [src/answer_extraction_v3_multilingual.py](./src/answer_extraction_v3_multilingual.py), [src/scoring_metrics.py](./src/scoring_metrics.py), [src/language_compliance_v2.py](./src/language_compliance_v2.py), [src/language_compliance_v3_10lang.py](./src/language_compliance_v3_10lang.py), [src/analyze_pilot_900.py](./src/analyze_pilot_900.py), [src/analyze_ablation_v3.py](./src/analyze_ablation_v3.py), [src/analyze_ablation_v3_validation.py](./src/analyze_ablation_v3_validation.py).

## Frozen Experimental Invariants

- Target model: `bartowski/sarvam-1-GGUF` (`sarvam-1-Q4_K_M.gguf`, `1,547,736,928` bytes, SHA-256 `608cf36dc3f79d608a6d4f7c41c81e663bd919c44ac2d61af4029a0c2322c937`), derived from `sarvamai/sarvam-1` (`LlamaForCausalLM`, `28` layers, `hidden_size=2048`, `16` attention / `8` KV heads, `vocab_size=68096`, `max_position_embeddings=8192`, `rope_theta=10000.0`).
- Frozen config v2 SHA-256 (`81731acfdd41953003d8254aa5b1530351c245cd226aad4ed0fb5064109a2652`): template parameters archived in [configs/frozen_inference_config_v2.example.json](./configs/frozen_inference_config_v2.example.json) (`temperature=0.0`, `n_predict=64`, `generation_reserve_tokens=64`, `seed=20261125`, `threads=8`, `batch_size=2048`, `ubatch_size=512`).
- RoPE configurations: `native` (`--rope-scaling none`, `freq_scale=1.0`) and `yarn_scale2` (`--rope-scaling yarn --rope-scale 2.0 --yarn-orig-ctx 8192 --yarn-ext-factor 1.0 --yarn-attn-factor 1.0 --yarn-beta-slow 1.0 --yarn-beta-fast 32.0`, `freq_scale=0.5`).
- Extraction and compliance versioning: never mutate frozen v1 ([src/answer_extraction.py](./src/answer_extraction.py)) or v2 ([src/answer_extraction_v2.py](./src/answer_extraction_v2.py), [src/language_compliance_v2.py](./src/language_compliance_v2.py)) used for historical reports; use v3 ([src/answer_extraction_v3_multilingual.py](./src/answer_extraction_v3_multilingual.py), [src/language_compliance_v3_10lang.py](./src/language_compliance_v3_10lang.py)) for 10-language scoring.

## Setup, Documentation, and Naming Standards

- Documentation style: keep paragraphs concise (`2-3` sentences max), prefer relative Markdown links over bold lead-in bullet labels, never fabricate results or CLI flags, and keep all historical machine paths excluded from Git.
- Naming rule: leave active scripts and historical experiment identifiers intact; apply post-campaign renames only as proposed in [docs/file-index.md](./docs/file-index.md).

Run read-only unit tests using the existing Python 3.12 virtual environment `.venv`:

```bash
.venv/bin/python src/test_scoring_metrics.py
.venv/bin/python src/test_answer_extraction_v2.py
.venv/bin/python src/test_answer_extraction_v3_multilingual.py
.venv/bin/python src/test_language_compliance_v2.py
.venv/bin/python src/test_language_compliance_v3_10lang.py
```

Note that [src/test_alignment_audit.py](./src/test_alignment_audit.py) is a dataset audit script that writes `metadata/test_alignment_audit.csv`, not a unit test suite. Check active inference status read-only before touching anything in the workspace:

```bash
ps aux | grep -E 'run_final_test|llama'
tasklist.exe /FI "IMAGENAME eq llama-completion.exe"
```

## Licensing Constraints

External datasets and weights carry separate terms from repository code ([LICENSE](./LICENSE)):

- Original code and documentation: MIT License ([LICENSE](./LICENSE)).
- `sarvamai/sarvam-1` weights: Sarvam AI Research License (non-commercial research only).
- `google/IndicGenBench_xquad_in` and `google-research-datasets/dakshina`: `CC-BY-SA-4.0`.
