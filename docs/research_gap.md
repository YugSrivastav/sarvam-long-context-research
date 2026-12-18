# Research Gap, Novelty Classification, and Threats to Validity

## 1. Closest Related Work

| Study | Model & Scale | Context & Scaling | Languages | Task & Design | Key Difference from `C-7` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **IndicGenBench** (Singh et al., ACL 2024) | Frontier + Indic LLMs | Short single-passage | 29 Indic languages | XQuAD-IN, Flores, CrossSum, XorQA | No distractor packing, no `4K-16K` sweep, no RoPE/YaRN, no position control. |
| **Sarvam-1 Release** (Sarvam AI, 2024) | `sarvam-1` (2.53B) | `8,192` native only | 10 Indic + En | 1-shot XQuAD (`41.58` F1), MMLU, Flores | Evaluates only short prompts within `8K`; no long-context or YaRN test. |
| **ONERULER** (Kim et al., COLM 2025) | `8B-70B+` & frontier | `8K-128K` native | 26 languages (`hi`, `ta`) | Synthetic multi-needle & None-NIAH | Synthetic NIAH rather than constructed multi-passage QA across 10 Indic languages (9 writing systems) or YaRN scaling. |
| **Lost in the Middle** (Liu et al., TACL 2024) | Instruct LLMs (`13B-30B+`) | `2K-16K` | English only | Multi-doc QA & KV retrieval | English instruct models showing U-curve; no Indic base LLM or YaRN comparison. |
| **YaRN** (Peng et al., ICLR 2024) | LLaMA-2 / Mistral `7B-13B` | `4K -> 64K-128K` | English | Perplexity, passkey, GovReport | Focuses on fine-tuned English extension; does not test Indic multi-doc QA or script compliance. |
| **Quantization & Long Context** (Mekala et al., EMNLP 2025) | `7B-72B` AWQ/GPTQ/BNB | `64K-128K` | En + non-English | Long-context QA & retrieval | Studies GPU weight quantization at `7B-72B`, not `2.53B` Indic RoPE/YaRN under `Q4_K_M`. |
| **IndicContextEval** (Joshi et al., Interspeech 2026) | Audio LLMs | Audio context | 8 Indic languages | Spoken/audio context utilization | Audio modality rather than text-based `sarvam-1` RoPE/YaRN QA. |

## 2. Skeptical Evaluation of Candidate Contributions

1. **Empirical characterization of native vs. extended-context degradation in `sarvam-1`:** **New empirical result in this model/task/language setting.** Confirms monotonic `4K -> 8K` decay (`ΔF1 = -0.1071`) and `12K/16K` Native collapse (`F1 = 0.0009-0.0017`) on held-out 10-language data.
2. **Separation of output morphology stability from evidence retrieval accuracy:** **Extension of an existing finding** (RULER, HELMET, Attention Sinks) **with a novel multilingual operationalization.** Shows clearly that `YaRN` raises language compliance (`+35.67 pp` at `12K`, `+73.11 pp` at `16K`) and substantially reduces `U+FFFD` incidence (`12K`: Native `48.78%`, YaRN `2.67%`; `16K`: Native `42.22%`, YaRN `2.78%`) while retrieval stays near zero (`F1 = 0.0055` at `16K`), keeping compliance and `U+FFFD` incidence as separate metrics.
3. **Evaluation of a single inference-time YaRN schedule (`scale=2.0`) at native and extended lengths:** **New empirical result in this model/language setting**, though **not** a general comparison of RoPE methods (only one schedule is tested, zero-shot).
4. **Ten-language Indic long-context evaluation (`G = 30`, `6,300` total runs including `2,700` matched Native–YaRN pairs):** **New empirical result.** Controlled `4K–16K` constructed multi-passage QA evaluation covering ten Indic languages across nine writing systems (`hi` and `mr` sharing Devanagari).
5. **Controlled evidence-position analysis (`10%`, `50%`, `90%`):** **Extension of an existing finding.** Documents monotonic recency (`90% > 50% > 10%`) in `4K-8K` base-model completion rather than Liu et al.'s U-shaped curve, collapsing across all positions at `12K-16K`.
6. **Cross-language contamination-aware constructed multi-passage QA (`30` selected evidence groups vs. `210` aligned XQuAD-IN distractor groups, yielding `171` to `210` clean distractor groups per target under strict cross-language union exclusion):** **Potentially novel methodological contribution** for parallel multilingual long-context benchmarking without cross-corpus domain confounds.
7. **Translation-aware answer scoring sensitivity (`exact_substring_true` vs `false`) & Devanagari shared-script separation (`hi` vs `mr`):** **Extension of an existing finding / solid engineering discipline**, not a standalone theoretical breakthrough.

## 3. Defensible Research-Gap Statement & Claims Boundaries

- **Defensible gap:** To our knowledge, among the studies identified through this literature review, no prior work evaluates `sarvam-1` across ten Indic languages (nine writing systems) in aligned constructed multi-passage QA (`30` evidence groups against `210` aligned distractor groups with `171`–`210` clean groups per target) with controlled evidence positions and `2,700` matched Native-versus-YaRN prompt pairs across `8K`, `12K`, and `16K` (within `6,300` total inference runs).
- **Claims that MUST NOT be made:** Do not claim that YaRN extends *usable* retrieval to `16K`; do not claim `C-7` compares all RoPE scaling methods; do not claim `Q4_K_M` quantization *caused* the `16K` collapse; do not claim `C-7` replicates the U-shaped Lost-in-the-Middle curve; and do not claim that every low-scoring `exact_substring_false` output is semantically valid.

## 4. Threats to Validity

| Threat | Impact on Claims | Required Boundary in Paper |
| :--- | :--- | :--- |
| Single model (`sarvam-1` 2.53B) & base 0-shot mode | Cannot generalize to `7B+` models or instruct checkpoints | Scope conclusions strictly to base `sarvam-1` under 0-shot completion. |
| Single `Q4_K_M` quantization & CPU execution | `4`-bit rounding may amplify long-context loss (Mekala et al., 2025) | Disclose as scope boundary; do not attribute collapse solely to quantization. |
| Single fixed `YaRN scale=2.0` schedule | Fine-tuned YaRN, ABF, or LongRoPE could behave differently | Frame as inference-time `YaRN scale=2.0` evaluation, not an impossibility proof. |
| `G = 30` passage groups | Wide CIs on single-language slices | Rely on pooled `G = 30` paired contrasts for primary inference. |
| Model-assisted `Variant B` translations (7 langs) | Subtle register differences cannot be ruled out | Disclose explicitly; note pilot `bn/hi/ta` transfer held on unseen dev groups. |
| Tokenizer fertility differences (`mr` vs `or`) | More distractors packed per token budget in `mr` | Report distractor-count variance alongside per-language F1. |
| `n_predict = 64` & automated EM/F1 without human adjudication | Penalizes verbose or paraphrased Indic answers | Report `exact_substring_true` sensitivity (`n=5,355`) confirming identical conclusions. |

## 5. Target Audience and Venue Fit

Suitable for **NLP evaluation, multilingual/low-resource NLP, and efficient LLM** tracks (e.g., *ACL / EMNLP / NAACL Findings* or *COLM* / *TACL* / *South Asian NLP workshops*), where negative-result diagnostics separating morphology from retrieval and 10-language Indic evaluations are directly in scope. Venue fit depends on transparent framing of the `Q4_K_M` and single-model boundaries rather than claiming general RoPE optimality.
