# Research Overview

This project investigates the effective long-context question-answering behavior of `sarvamai/sarvam-1` (`2.53B` parameters, native context limit `8,192` tokens) across ten Indic languages: Bengali (`bn`), Gujarati (`gu`), Hindi (`hi`), Kannada (`kn`), Malayalam (`ml`), Marathi (`mr`), Odia (`or`), Punjabi (`pa`), Tamil (`ta`), and Telugu (`te`).

## Research Question

How does Sarvam-1's context-grounded question-answering performance vary across its ten supported Indic languages, context lengths (`4,096` to `16,384` tokens), and evidence positions (`10%`, `50%`, `90%`), and can inference-time RoPE scaling (`YaRN scale=2.0`) extend its reliably usable context beyond the native `8,192`-token limit without degrading performance within the original context window?

## Experimental Progression

Development work and final held-out testing follow four sequential gates enforced across [src/](../src/):

| Phase | Sample Size | Scope | Status |
| :--- | :--- | :--- | :--- |
| Corpus & leakage audits | `dev`, `train`, `test` | Split isolation, tokenizer profiles, Dakshina contamination filtering | Completed |
| `Pilot-900` | `900` runs | `bn`, `hi`, `ta`; Track A/B; Native vs `YaRN scale=2.0`; `4K-16K` | Completed |
| `ablation_v3` | `270` runs | Prompt variants `A/B/C` across `4K`, `8K` Native, `16K` YaRN | Completed (`Variant B` selected) |
| Reserved dev validation | `258` runs | Frozen `Variant B` across `8` unseen dev passage groups | Completed |
| Held-out `C-7` matrix | `6,300` runs | `30` groups x `10` langs x `3` positions x `7` conditions | Running (`4,099 / 6,300` done as of `2026-12-11`, `concurrency = 1`) |

## Methodological Controls

- Split isolation keeps test passages (`data/raw/xquad_in_test/`) and held-out results out of prompt selection, extraction rules, and scaling parameters.
- Identical context bytes (`shared_context_body_sha256` and `prompt_sha256`) are paired between Native RoPE and `YaRN scale=2.0` arms so accuracy or stability differences isolate positional encoding alone.
- Generation stability, script-aware language compliance, and retrieval accuracy (`EM`, whitespace-token `F1`) are scored in separate metrics instead of conflating surface fluency with factual accuracy.
