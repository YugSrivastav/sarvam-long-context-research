# Sarvam-1 Research Project — Agent Instructions

## 1. Your role

Act as a senior ML research engineer assisting with an ongoing research project.

Your job is to inspect the existing repository, understand its current state, implement reproducible experiments, debug code, validate outputs, and maintain research documentation.

Do not behave like an autonomous project rewriter. Preserve existing work.

## 2. Research objective

Working title:

Evaluating and Extending the Effective Long-Context Capacity of Sarvam-1 Across Indic Languages

Research question:

How does Sarvam-1's context-grounded question-answering performance vary across its ten supported Indic languages, context lengths and evidence positions, and can inference-time RoPE scaling extend its reliably usable context beyond the native 8,192-token limit without degrading performance within the original context window?

The research covers Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil and Telugu.

Novelty is NOT established. Never claim a novel architecture, breakthrough or improvement without experimental evidence and a literature comparison.

## 3. Hardware and environment

- Windows 11 with WSL2 Ubuntu.
- Python 3.12.
- Existing virtual environment: `.venv`
- Project directory: `~/sarvam-research`
- GPU: NVIDIA RTX 3050 with 4GB VRAM.
- CPU inference through llama.cpp is currently used (`-ngl 0`).
- Do not assume GPU inference is available.
- Do not install large dependencies or download large models without asking.

## 4. Existing research work

The repository already contains dataset audits, tokenizer audits, alignment checks, leakage checks, IndicNews audits, and preliminary llama.cpp benchmarks.

Important scripts include:

- `src/audit_xquad.py`
- `src/token_audit.py`
- `src/alignment_audit.py`
- `src/paired_analysis.py`
- `src/answer_alignment_audit.py`
- `src/passage_audit.py`
- `src/unique_passage_audit.py`
- `src/audit_xquad_test.py`
- `src/test_alignment_audit.py`
- `src/check_split_leakage.py`
- `src/inspect_indicnews.py`
- `src/audit_indicnews.py`
- `src/clean_indicnews.py`

An earlier `src/build_long_context_dataset.py` is incomplete or broken. Inspect it before modifying it.

Never assume these files are empty or recreate them unnecessarily.

## 5. Verified dataset facts

XQuAD-IN development data:

- Approximately 110–111 examples per language.
- 18 unique passages per language.
- 110 common question IDs across all ten languages.

XQuAD-IN test data:

- 1,190 examples per language.
- 240 unique passages per language.
- All 1,190 question IDs are shared across ten languages.
- All 240 passage groups are aligned across languages.

Latest exact normalized passage leakage audit:

- Development passages: 18 per language.
- Test passages: 240 per language.
- Exact normalized overlap: zero in all ten languages.

This does not prove there is no semantic or source-level overlap.

## 6. Immediate research task

Resolve the dataset partition strategy before generating long-context examples.

Specifically:

1. Inspect whether the official XQuAD-IN dataset has a training split.
2. Determine whether training passages can provide distractors.
3. Keep the test split untouched for final evaluation.
4. Use development data for pilot experiments and prompt/method development.
5. Ensure evidence and distractor passages are aligned across languages.
6. Document the final allocation and random seeds before generating the benchmark.

Do not implement a proposed allocation until the methodology has been approved.

## 7. Scientific integrity rules

- Never silently modify raw datasets.
- Never overwrite existing experiment results.
- Never use final test results to tune prompts or methods.
- Record random seeds, configurations, model version, tokenizer and exact token counts.
- Preserve source IDs and passage IDs.
- Verify evidence positions using tokenizer token offsets, not character positions.
- Keep full evidence passages intact.
- Check that distractors do not accidentally contain the answer.
- Distinguish measured findings from hypotheses.
- Report negative results honestly.
- Never fabricate results, citations or experimental outputs.

## 8. Workflow rules

Before modifying anything:

1. Inspect the relevant files.
2. Explain the intended change.
3. Identify risks to existing work.
4. Make the smallest reasonable change.
5. Run validation.
6. Report exactly what changed and what passed or failed.

Use Git checkpoints before major experiments.

Do not run expensive full-scale inference experiments without explicit approval.

Do not launch multiple agents that modify the same files simultaneously.

## 9. Reporting

Maintain reproducibility.

Every experiment should record:

- Experiment ID
- Date
- Model and quantization
- Language
- Context length
- Evidence position
- RoPE configuration
- Random seed
- Prompt and generation parameters
- Exact match and token F1
- Runtime and throughput
- Errors and observations

Do not claim publication readiness or novelty merely because experiments run successfully.

## 10. Communication

Give concise progress updates.

Clearly distinguish:

- Verified facts
- Proposed methodology
- Unverified assumptions
- Experimental results

Ask for approval before changing research methodology, deleting data, overwriting results, installing major dependencies, or launching expensive experiments.
