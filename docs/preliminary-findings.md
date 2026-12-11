# Preliminary Development Findings

All findings summarized below come from completed development experiments on XQuAD-IN `dev` and clean Dakshina distractors (`bn`, `hi`, `ta`). The held-out ten-language `C-7` test evaluation (`6,300` runs) is still running (`4,099 / 6,300` completed as of `2026-12-11`), so no test accuracy results or cross-10-language conclusions exist yet.

## Experiment Summary

| Study | Scope | Design | Pooled EM | Pooled F1 (Whitespace) | Language Compliance | Summary CSV |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Pilot-900` | `900` runs (`10` dev QIDs, `3` langs, `10/50/90%`) | English framing (`A`), Track A/B, Native vs YaRN `4K-16K` | `0.0011` (`1/900`) | `0.0573` | Not separately gated (`381/900` Latin spans) | [per_condition_metrics.csv](../results/analysis/pilot_900/per_condition_metrics.csv) |
| `ablation_v3` | `270` runs (`10` dev QIDs, `3` langs, `50%` pos) | Variants `A / B / C` across `4K`, `8K` Native, `16K` YaRN | `0.0556` (`A=0.0`, `B=0.100`, `C=0.067`) | `0.1545` (`A=0.058`, `B=0.206`, `C=0.200`) | `80.74%` (`A=58.9%`, `B=93.3%`, `C=90.0%`) | [per_variant_summary.csv](../results/analysis/ablation_v3/per_variant_summary.csv) |
| Reserved Validation | `258` runs (`86` dev items, `8` unseen groups, `50%` pos) | Frozen `Variant B` across `4K`, `8K` Native, `16K` YaRN | `0.1419` (cluster mean) | `0.2272` (cluster mean) | `91.19%` (cluster mean) | [validation_summary.csv](../results/inference/ablation_v3_validation/analysis/validation_summary.csv) |

## 1. Pilot-900: Output Stability vs. Retrieval Accuracy

The 900-run pilot separated surface generation stability from context-grounded QA accuracy across context lengths under English zero-shot instructions:

- Beyond the native `8,192`-token limit, unscaled Native RoPE suffered severe generation breakdown: raw `U+FFFD` replacement characters reached `37.78%` at `12K` and `42.22%` at `16K`, unexpected non-target script outputs hit `100.0%` (`90/90`) at `16K`, and `94.44%` of `16K` outputs were malformed ([generation_diagnostics.csv](../results/analysis/pilot_900/generation_diagnostics.csv)).
- Inference-time YaRN (`scale=2.0`, `yarn_orig_ctx=8192`) stabilized generation morphology at `12K-16K` (`0/180` non-target script errors, `2/90` raw `U+FFFD` at `16K`, positive paired `ΔF1 = +0.0144` over unscaled `12K-16K`), though repetitive loops remained at `8.89%` (`12K`) to `26.67%` (`16K`).
- Absolute F1 remained near floor (`0.016-0.017` at `12K-16K` vs `0.096-0.111` at `4K`), driven largely by `259` non-malformed completions answered in English instead of Indic scripts under English prompt framing (`Variant A`).
- Within native range (`4K-8K` Track B), middle-context evidence at `50%` trailed beginning (`10%`) and end (`90%`) placements ([evidence_position_comparison.csv](../results/analysis/pilot_900/evidence_position_comparison.csv): `pos50 = 0.0467` vs `pos90 = 0.1228`).

## 2. Prompt-Language Ablation (`ablation_v3`, 270 Runs)

Prompt localization compared minimal localized templates (`Variant B`) and extended source-form instructions (`Variant C`) against the English baseline (`Variant A`) under byte-identical `shared_context_body_sha256` contexts scored via Extraction Protocol v2 ([paired_comparisons_summary.csv](../results/analysis/ablation_v3/paired_comparisons_summary.csv)):

- Localizing prompts (`Variant B`) eliminated unprompted English drift (`34/90` in `A` -> `0/90` in `B`), raising pooled target-language compliance from `58.89%` to `93.33%`, pooled EM from `0.0000` to `0.1000`, and pooled F1 from `0.0582` to `0.2055` (`ΔF1 = +0.1473`, `95% CI [+0.0404, +0.2706]`).
- Peak `ablation_v3` retrieval occurred at `8192_native` (`B`: `EM = 0.1667`, `F1 = 0.3359`, `LC = 96.67%`; `C`: `EM = 0.1667`, `F1 = 0.3475`, `LC = 93.33%`).
- At `16384_yarn_scale2`, all three variants scored `0.0000` (`0/90`) EM (`F1`: `A=0.0262`, `B=0.0054`, `C=0.0222`) with `35.56%` malformed outputs (`24.44%` repetitive loops), even while language compliance remained `82.22%`. Prompt localization improved script fidelity without recovering extended-context retrieval.
- Variant B was selected over Variant C based on higher pooled EM (`0.1000` vs `0.0667`), higher F1 (`0.2055` vs `0.1999`), higher compliance (`93.33%` vs `90.00%`), fewer structural start failures (`4.44%` vs `7.78%`), and lower prompt token overhead (`0-10` vs `52-62` extra tokens relative to `A`).

## 3. Reserved 8-Group Validation (258 Runs)

Evaluating frozen `Variant B` across all `86` exact-substring-aligned questions (`26 bn`, `36 hi`, `24 ta`) in 8 unseen development passage groups tested generalization with passage group as the clustering unit (`N_clusters = 8`):

| Condition (`n = 86` each) | Cluster EM `[95% CI]` | Cluster F1 `[95% CI]` | Language Compliance | Malformed Rate |
| :--- | :--- | :--- | :--- | :--- |
| `4096_native` | `0.2910` `[0.1961, 0.3940]` | `0.4161` `[0.3054, 0.5319]` | `96.85%` | `0.00%` (`0/86`) |
| `8192_native` | `0.1347` `[0.0791, 0.1903]` | `0.2543` `[0.1785, 0.3403]` | `95.35%` | `4.65%` (`4/86`) |
| `16384_yarn_scale2` | `0.0000` `[0.0000, 0.0000]` | `0.0111` `[0.0000, 0.0333]` | `81.36%` | `30.23%` (`26/86`) |

Two findings shaped the final held-out design ([generalization_comparison.csv](../results/inference/ablation_v3_validation/analysis/generalization_comparison.csv)):

- Target-language compliance (`91.19%` pooled) and strong `4K` native retrieval (`0.4161` cluster F1) transferred cleanly to unseen passage groups, showing Variant B did not overfit the 10 pilot questions.
- Unlike the 10-question pilot (`8K > 4K`), unseen groups exhibited monotonic decay (`4K > 8K >> 16K`: `ΔF1 = -0.1618` from `4K` to `8K`, `ΔF1 = -0.2432` from `8K` to `16K`), motivating paired `native` and `yarn_scale2` arms across `8K`, `12K`, and `16K` in the `C-7` matrix.

Detailed methodological limitations are documented in [limitations.md](./limitations.md).
