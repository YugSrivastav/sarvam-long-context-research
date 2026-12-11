# Roadmap

## Completed

- Audited XQuAD-IN (`dev`, `train`, `test`), Dakshina (`bn`, `hi`, `ta`), and IndicNews splits for passage alignment, tokenizer efficiency, and zero exact normalized dev/test overlap.
- Built and GGUF-validated Track A and Track B development prompt benchmarks (`4,096` to `16,384` tokens, `64`-token generation reserve).
- Executed and analyzed the 900-run development RoPE pilot across `bn`, `hi`, and `ta` (`Native RoPE` vs `YaRN scale=2.0`), diagnosing English drift and unscaled >8K collapse.
- Executed and analyzed the 270-run `ablation_v3` prompt experiment under Extraction Protocol v2, selecting minimal localization (`Variant B`).
- Validated frozen `Variant B` across 8 reserved development passage groups (`258` runs), confirming `4K > 8K >> 16K` context decay.
- Audited the 210-group common aligned XQuAD-IN distractor pool across all ten Indic languages and built `6,300` frozen `C-7` prompts verified via `llama-tokenize.exe`.

## In Progress

- Sequential CPU inference for the 6,300-run ten-language held-out `C-7` matrix via [run_final_test_6300.py](./src/run_final_test_6300.py) (`4,099 / 6,300` runs checkpointed with `0` errors as of `2026-12-11`; ~`121.3` hours remaining per [check_final_test_progress.py](./src/check_final_test_progress.py); raw outputs in `results/inference/final_test_6300/`, gitignored).

## Planned

- Finish the remaining `2,201` inference runs cleanly without altering any prompt, RoPE setting, or concurrency limit (`concurrency = 1`).
- Run post-inference verification (`6,300` unique completions, hash parity, RoPE `freq_scale` logs, quarantine checks) via [validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py).
- Write `src/analyze_final_test_6300.py` to run frozen Extraction Protocol v3 ([answer_extraction_v3_multilingual.py](./src/answer_extraction_v3_multilingual.py)), [scoring_metrics.py](./src/scoring_metrics.py), and 10-language compliance ([language_compliance_v3_10lang.py](./src/language_compliance_v3_10lang.py)) across all `6,300` completions.
- Run passage-group clustered bootstrap statistics (`G = 30`, `2,700` paired `Native` vs `YaRN` contrasts, context-decay curves from `4K` to `16K`, position curves across `10%`, `50%`, `90%`, and subgroup checks for exact-substring and valid-only spans).
- Run a cross-script parity breakdown across all 10 scripts (`bn`, `gu`, `hi`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`, `te`), verify Devanagari ambiguity handling (`hi` vs `mr`), and draft the paper from verified `C-7` outputs.
- Clean up the post-campaign workspace layout (`tests/`, `src/` grouping, and relative report paths in `validate_final_test_6300.py`) as outlined in [docs/file-index.md](./docs/file-index.md).
