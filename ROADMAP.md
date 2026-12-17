# Roadmap

## Completed

- Audited XQuAD-IN (`dev`, `train`, `test`), Dakshina (`bn`, `hi`, `ta`), and IndicNews splits for passage alignment, tokenizer efficiency, and zero exact normalized dev/test overlap.
- Executed and analyzed the 900-run development RoPE pilot (`Pilot-900`, `bn/hi/ta`, Native vs `YaRN scale=2.0`, `4K-16K`).
- Executed and analyzed the 270-run `ablation_v3` prompt experiment under Extraction Protocol v2, selecting minimal localization (`Variant B`), and validated it across 8 reserved dev passage groups (`258` runs).
- Audited the 210-group common aligned XQuAD-IN distractor pool across all ten Indic languages and built `6,300` frozen `C-7` prompts verified via `llama-tokenize.exe`.
- Completed sequential CPU inference for all `6,300` held-out `C-7` runs (`0` errors, `0` quarantined lines, `348.75 h` total inference time) and passed post-run completion validation via [validate_final_test_6300_completion.py](./src/validate_final_test_6300_completion.py).
- Executed final scoring and passage-group clustered bootstrap analysis (`G = 30`, `10,000` replicates, `seed = 20261125`) in [analyze_final_test_6300.py](./src/analyze_final_test_6300.py).
- Completed an independent reproducibility and statistical audit passing `27 / 27` checks ([independent_audit_report.md](./results/analysis/final_test_6300/independent_audit_report.md)).

## Next Major Stages

1. Literature review and comparison with existing Indic and long-context RoPE/YaRN research.
2. Research paper preparation using verified `C-7` metrics and limitations.
3. Final documentation and reproducibility review (including post-campaign `tests/` and `src/` cleanup listed in [docs/file-index.md](./docs/file-index.md)).
4. Public research release.
