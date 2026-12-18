# Paper Draft Validation Report

**Target Manuscript:** `docs/manuscript.md`  
**Validation Date:** `2026-12-17`

## 1. Word Count and Structure
- Total words (`docs/manuscript.md`): `7,426` (`6,546` words excluding References and Appendix A).
- Sections verified: Abstract, Introduction, Related Work, Model and Experimental Setup, Dataset Construction and Contamination Controls, Evaluation Protocol and Statistical Methodology, Results, Discussion, Limitations and Threats to Validity, Reproducibility and Data Availability, Conclusion, References, and Appendix A (Runtime Diagnostics).

## 2. Citation and Bibliography Verification
- Unique BibTeX entries in `docs/references.bib`: `31` (`27` peer-reviewed, `2` preprints, `2` technical/model documents).
- Cited keys in `docs/manuscript.md`: `31 / 31` (`0` missing in `references.bib`, `0` uncited entries).
- LOFT metadata verified: *LOFT: Scalable and More Realistic Long-Context Evaluation*, Findings of NAACL 2025, pp. `6713–6738`, DOI `10.18653/v1/2025.findings-naacl.374` (`lee-etal-2025-loft`).

## 3. Terminology and Scope Checks
- `6,300 paired` phrase count: `0`. Verified phrasing: `"6,300 total inference runs—including 2,700 matched Native–YaRN prompt pairs"` / `"2,700 matched Native–YaRN prompt pairs across the 8K, 12K, and 16K conditions"`.
- `eliminates U+FFFD` phrase count: `0`. Verified phrasing: `"substantially reduces U+FFFD incidence"` (`12K`: Native `48.78%`, YaRN `2.67%`; `16K`: Native `42.22%`, YaRN `2.78%`), kept separate from language compliance.
- `ten scripts` / `10 Indic scripts` count: `0`. Verified phrasing: `"ten Indic languages spanning nine writing systems"`, preserving shared-Devanagari uncertainty (`hi`: `202`, `mr`: `227`, `0` elsewhere).
- Constructed multi-passage QA framing verified (`30` selected evidence groups vs. `210` aligned XQuAD-IN distractor groups, `171–210` clean groups per target).

## 4. Numerical and Figure Verification
- All `7` condition EM and F1 values in Table 1 cross-checked programmatically against `results/analysis/final_test_6300/per_condition_metrics.csv` (`0` mismatches).
- Paired contrasts (Table 2), Position × Condition cells (Table 3), per-language metrics (Table 4), subgroup sensitivity (Table 5), and Appendix A runtime diagnostics match `paired_comparisons_summary.csv`, `evidence_position_comparison.csv`, `per_language_metrics.csv`, `subgroup_sensitivity_summary.csv`, and `runtime_diagnostics_summary.csv`.
- Vector figures generated via `docs/paper_assets/create_paper_figures.py` and verified as valid XML SVGs embedded in `docs/manuscript.md`:
  - `docs/paper_assets/experiment_pipeline.svg` (`4.4 KB`)
  - `docs/paper_assets/qa_results_by_context.svg` (`8.5 KB`)
  - `docs/paper_assets/evidence_position_results.svg` (`6.9 KB`)

## 6. Three-Perspective Review Revisions Verification
- **Reviewer 1 (Long-Context):** Verified upfront scope qualifiers (`2.53B` base, `Q4_K_M`, CPU-only, 0-shot, single `YaRN scale = 2.0` without weight updates) in Abstract, Section 1, and Section 10; unpaired `4K` anchor vs. `8K–16K` matched pairs clarified; `Lost in the Middle` base-model completion and footer-proximity framing added to Section 7; HELMET scope note added to Section 2.1; `qa_results_by_context.svg` bar/CI label placement updated and regenerated.
- **Reviewer 2 (Multilingual & Indic NLP):** Added `Mean Docs/Prompt` distractor density (`mr` `50.77` vs. `or` `37.52`) to Table 4 from `token_and_position_summary_by_lang.csv`; separated uniquely attributable Devanagari script rates (`hi` `64.29%`, `mr` `57.94%`) from `uncertain_shared_script` (`hi` `202` / `32.06%`, `mr` `227` / `36.03%`); retained explicit non-adjudication disclosure and future bilingual validation criteria for `945` `exact_substring_false` items and `7` `Variant B` templates; added whitespace F1 vs. `chrF` inflection note in Section 5.1.
- **Reviewer 3 (Statistical & Methodology):** Added all `21` 95% F1 clustered-bootstrap CIs from `evidence_position_comparison.csv` to Table 3; separated primary comparisons (Tables 1–2) from unadjusted exploratory/sensitivity analyses (Tables 3–5) in Section 5.2; labeled `ambiguous_short_true` (`G = 5`) as descriptive and highly uncertain; explained `12K/16K` `W / T / L` floor-effect ties (`10` and `17` ties) as practically negligible in Section 6.1; noted `1:1` `(evidence_group_id, question_id)` bijection in Section 5.2.
- **Response mapping:** Created `docs/reviewer_response.md` mapping all `9` Major and `6` Minor concerns.

## 5. Human Review V2 Scientific Revisions Verification
- **Pre-registration wording:** `0` occurrences of `"pre-registered"` / `"preregistered"`; replaced with `"pre-specified and frozen before final inference"` and explicit disclosure of pre-inference test inspection for sampling, alignment, contamination, and context-capacity audits.
- **Mechanistic Discussion:** Removed unsupported claims linking RoPE phase angles to invalid UTF-8 sequences, attention logits/manifolds, or byte-level BPE fragmentation; framed mechanistic explanations explicitly as untested hypotheses and labeled Sarvam-1's tokenizer accurately as SentencePiece (`68,096` vocabulary).
- **Tokenizer & Benchmark Citations:** Removed `"4–14+"` comparison; separated Sarvam AI fertility (`1.4–2.1`) from Petrov et al. (2023) and attributed the `41.58` one-shot XQuAD score to `(Sarvam AI, 2024)`.
- **Related-Work Units & YaRN Scope:** Separated `LongBench v2` (`2 million words`) from `LOFT` (`millions of tokens`), and clarified that Peng et al. (2024) demonstrated YaRN on fine-tuned models whereas C-7 evaluates inference-time `scale = 2.0` without weight updates.
- **Sampling & Capacity Manifest:** Verified stratification (`len_short`/`len_med`/`len_long` × `q_1_3`/`q_4`/`q_5`/`q_6_plus` in `src/design_final_test_sample.py`) and minimum clean distractor-pool capacity (`35,908` GGUF tokens for `mr` in `results/analysis/final_test_design_v2/per_language_capacity_summary.csv`).
- **Evidence-Position Deviations:** Verified document-region placement and maximum absolute deviations (`4K`: `12.39%`, `8K`: `5.16%`, `12K`: `3.71%`, `16K`: `2.37%`) against `results/analysis/final_test_readiness_v2/token_and_position_summary_by_cond.csv`.
- **Per-Language `U+FFFD` Denominators:** Clarified Table 4 pooled rates (`n = 630` per language) and added condition-specific `12K Native` and `16K Native` (`n = 90`) rates from `results/analysis/final_test_6300/per_language_metrics.csv`.
- **Table 2 Wins/Ties/Losses:** Added explicit `F1 Cluster W / T / L` counts (`5 / 0 / 25`, `0 / 0 / 30`, `0 / 1 / 29`, `18 / 10 / 2`, `11 / 17 / 2`, `11 / 0 / 19`) with `T = 30 - W - L` defined.
- **Data-Availability & Repository Status:** Corrected to state that commit `2e29ad7` is committed locally on `main` (not yet pushed to remote), `docs/manuscript.md` and `docs/paper_assets/` are local working files, licenses are separated (MIT, `CC BY-SA 4.0`, Sarvam AI Research License), and SHA-256 hashes verify integrity rather than regenerating outputs.
- **Prose Citations:** `0` stray backticked BibTeX keys in prose before Section 11 (`References`); author-year citations used throughout Sections 1–8.
