# Roadmap

## Completed

- Audited XQuAD-IN (`dev`, `train`, `test`), Dakshina (`bn`, `hi`, `ta`), and IndicNews splits for passage alignment, tokenizer efficiency, and zero exact normalized dev/test overlap.
- Built and GGUF-validated Track A and Track B development prompt benchmarks (`4,096` to `16,384` tokens, `64`-token generation reserve).
- Executed and analyzed the 900-run development RoPE pilot across `bn`, `hi`, and `ta` (`Native RoPE` vs `YaRN scale=2.0`), diagnosing English drift and unscaled >8K collapse.
- Executed and analyzed the 270-run `ablation_v3` prompt experiment under Extraction Protocol v2, selecting minimal localization (`Variant B`).
- Validated frozen `Variant B` across 8 reserved development passage groups (`258` runs), confirming `4K > 8K >> 16K` context decay.
- Audited the 210-group common aligned XQuAD-IN distractor pool across all ten Indic languages and built `6,300` frozen `C-7` prompts verified via `llama-tokenize.exe`.

## In Progress

- Sequential CPU-only inference for the 6,300-run ten-language held-out `C-7` matrix via [run_final_test_6300.py](./src/run_final_test_6300.py) (`results/inference/final_test_6300/`, gitignored).

## Planned

- Post-inference runtime verification (`6,300` unique completions, hash parity, RoPE telemetry, quarantine audit) via [validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py).
- Multilingual Extraction Protocol v3 and 10-language compliance scoring across all `6,300` held-out runs.
- Passage-group clustered paired statistical analysis (`G = 30`, `2,700` paired `Native` vs `YaRN` contrasts, position curves across `10%`, `50%`, `90%`).
- Cross-script parity audit, literature novelty assessment, and research-paper preparation based strictly on verified `C-7` results.
- Post-campaign source directory reorganization into `src/`, `tests/`, and sanitized `configs/` as outlined in [docs/file-index.md](./docs/file-index.md).
