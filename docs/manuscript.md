# Does Inference-Time YaRN Extend Usable Long-Context QA? A Ten-Language Indic Evaluation of Sarvam-1

## Abstract

Extending the nominal context window of pretrained language models at inference time via Rotary Position Embedding (RoPE) scaling is widely used to process inputs longer than a model's pretraining length, yet whether surface-level generation stability translates into usable evidence retrieval remains unclear for compact multilingual models. We evaluate a single 2.53B-parameter base model (`sarvamai/sarvam-1`, native context limit 8,192 tokens) under `Q4_K_M` quantization, CPU-only inference, zero-shot 64-token completion, and a single inference-time YaRN schedule (`scale = 2.0`, without weight updates) on a controlled, constructed multi-passage question-answering benchmark derived from the XQuAD-IN test split across ten Indic languages spanning nine writing systems (`bn`, `gu`, `hi`, `kn`, `ml`, `mr`, `or`, `pa`, `ta`, `te`). Across 6,300 total inference runs—comprising an unpaired `4K Native` reference anchor (`900` runs) plus 2,700 matched Native–YaRN prompt pairs (`5,400` runs) at 8K, 12K, and 16K tokens, 30 stratified evidence passage groups (`G = 30`), 210 aligned distractor passage groups filtered under strict cross-language union contamination exclusion (leaving 171–210 clean groups per target), and three evidence placements (10%, 50%, 90%)—we measure runtime context acceptance, output morphology and script compliance, and retrieval accuracy using 10,000-replicate passage-group clustered bootstrap confidence intervals.

Our results establish a sharp dissociation between three distinct outcomes: accepting an extended context at runtime, stabilizing generated text morphology, and retrieving grounded evidence. Within the native range, QA accuracy declines from 4K Native (`EM = 0.2367`, `F1 = 0.3480`, language compliance `97.89%`) to 8K Native (`EM = 0.1556`, `F1 = 0.2409`, compliance `93.56%`; paired `8K - 4K` difference `ΔF1 = -0.1071`, 95% CI `[-0.1569, -0.0617]`), and applying YaRN (`scale = 2.0`) at 8K slightly degrades native-range QA (`EM = 0.1178`, `F1 = 0.1923`; paired `ΔF1 = -0.0486`, 95% CI `[-0.0735, -0.0237]`). Beyond 8,192 tokens, unscaled Native RoPE collapses into Unicode corruption and repetition (`12K` `F1 = 0.0009`, `48.78%` raw `U+FFFD`, `41.00%` compliance; `16K` `F1 = 0.0017`, `42.22%` raw `U+FFFD`, `52.67%` malformed outputs, `8.56%` compliance). Inference-time YaRN substantially reduces `U+FFFD` incidence (`2.67%` at 12K, `2.78%` at 16K) and raises language compliance by `+35.67` percentage points at 12K (`76.67%`) and `+73.11` percentage points at 16K (`81.67%`), yet fails to restore usable multi-passage QA retrieval (`12K` `F1 = 0.0226`, `EM = 0.0056`; `16K` `F1 = 0.0055`, `EM = 0.0000`). Within functional windows (4K Native, 8K Native, and 8K YaRN), retrieval follows a monotonic recency gradient (`90% > 50% > 10%`) rather than a U-shaped curve, whereas 12K–16K conditions collapse across all positions (`F1 = 0.0006–0.0442`). We conclude that inference-time YaRN `scale = 2.0` stabilizes output morphology without extending reliable multi-passage QA retrieval to 12K–16K in base `sarvam-1`.

---

## 1. Introduction

Long-context evaluations of large language models (LLMs) frequently conflate three distinct properties: (1) whether a runtime accepts an input sequence length without memory or kernel failure, (2) whether the model generates structurally well-formed text in the requested language without token corruption, and (3) whether the model accurately retrieves and synthesizes evidence across the full context window. Prior evaluations on English and Chinese models demonstrate that passing perplexity checks or single-needle synthetic retrieval does not guarantee multi-document question answering (QA) or multi-step reasoning (Hsieh et al., 2024a; Yen et al., 2025; Bai et al., 2025).

This gap is especially consequential for compact, regionally specialized foundation models. `sarvamai/sarvam-1` (Sarvam AI, 2024) is a 2.53B-parameter decoder-only transformer trained on 4 trillion tokens (approximately 2 trillion Indic tokens) with a custom 68,096-token SentencePiece vocabulary achieving 1.4–2.1 tokens per word across supported Indic languages (Sarvam AI, 2024), contrasting with prior findings of substantial cross-language sequence-length disparities in standard multilingual tokenizers (Petrov et al., 2023). While Sarvam AI (2024) reports 41.58 one-shot F1 on the IndicGenBench XQuAD-IN benchmark (Singh et al., 2024) within its native 8,192-token pretraining window, multi-passage Indic QA often approaches or exceeds 8,192 tokens. Practitioners frequently apply inference-time Rotary Position Embedding (RoPE; Su et al., 2024) scaling—particularly YaRN (Peng et al., 2024)—to stretch 8K models to 16K without weight updates. However, it remains unknown whether zero-shot inference-time YaRN preserves 8K native-range QA, whether it recovers retrieval at 12K–16K, and how behavior varies across Indic languages and evidence positions.

To investigate this question, we conduct a 6,300-run held-out evaluation (`C-7`) scoped specifically to one 2.53B-parameter base model (`sarvam-1`), `Q4_K_M` quantization, CPU-only inference, zero-shot 64-token completion, and a single inference-time YaRN schedule (`scale = 2.0`, without weight updates). Its design, prompts, and primary analysis protocol were pre-specified and frozen before final inference. Although the XQuAD-IN test split was inspected prior to inference for passage-group sampling, alignment, cross-language contamination filtering, and GGUF token-capacity audits, final test performance was never used for model or prompt tuning, and development experiments remained strictly separate from final test inference. Across ten Indic languages spanning nine writing systems—Bengali (`bn`), Gujarati (`gu`), Hindi (`hi`), Kannada (`kn`), Malayalam (`ml`), Marathi (`mr`), Odia (`or`), Punjabi (`pa`), Tamil (`ta`), and Telugu (`te`)—we evaluate 30 stratified evidence passage groups (`G = 30`) and 210 aligned XQuAD-IN test distractor groups across four context allocations (`4K`, `8K`, `12K`, `16K`), three evidence positions (`10%`, `50%`, `90%`), and two RoPE regimes (unscaled `Native` vs. inference-time `YaRN scale = 2.0`). This yields 6,300 total inference runs: an unpaired `4K Native` reference anchor (`900` runs) plus 2,700 byte-identical matched Native–YaRN prompt pairs (`5,400` runs) across 8K, 12K, and 16K.

Our findings establish a clean empirical dissociation:

1. **Native-range context decay:** Even inside Sarvam-1's 8,192-token training window, QA accuracy drops substantially from 4K Native (`EM = 0.2367`, `F1 = 0.3480`) to 8K Native (`EM = 0.1556`, `F1 = 0.2409`; paired `ΔF1 = -0.1071`, 95% CI `[-0.1569, -0.0617]`).
2. **Native-window YaRN penalty:** Enabling YaRN `scale = 2.0` at 8K slightly degrades native-range QA (`EM = 0.1178`, `F1 = 0.1923`; paired `YaRN - Native` `ΔF1 = -0.0486`, 95% CI `[-0.0735, -0.0237]`).
3. **Extended-context dissociation between stability and retrieval:** Beyond 8,192 tokens, unscaled Native RoPE collapses into `U+FFFD` replacement-character corruption (`48.78%` at 12K, `42.22%` at 16K), repetitive loops (`52.44%` at 16K), and near-zero compliance (`8.56%` at 16K). Inference-time YaRN substantially reduces `U+FFFD` incidence (`2.67%` at 12K, `2.78%` at 16K) and restores language compliance (`76.67%` at 12K, `81.67%` at 16K), yet multi-passage retrieval remains near floor (`12K` `F1 = 0.0226`, `16K` `F1 = 0.0055`).
4. **Monotonic recency within functional windows:** Where retrieval functions (4K Native, 8K Native, 8K YaRN), accuracy follows a monotonic recency gradient (`90% > 50% > 10%`) rather than a U-shaped curve, whereas 12K–16K collapse across all positions.

---

## 2. Related Work

Across our literature review of 31 unique sources (27 peer-reviewed publications, 2 preprints, and 2 technical/model releases through December 17, 2026), relevant prior work spans six areas.

### 2.1 Long-Context Evaluation Benchmarks
Early long-context suites highlighted the gap between nominal context limits and task execution. ZeroSCROLLS (Shaham et al., 2023) and LongBench (Bai et al., 2024) evaluated zero-shot and multi-task understanding across 4K–16K tokens in English and Chinese, showing sharp QA degradation as distractor length grows. `∞Bench` (Zhang et al., 2024) pushed evaluation past 100K tokens, while RULER (Hsieh et al., 2024a) demonstrated across 17 models that single-needle passkey checks overestimate usable context: models claiming 32K+ windows routinely fail below 85% on multi-needle tracing and aggregation. Extending this critique, HELMET (Yen et al., 2025) showed across 59 models that synthetic Needle-in-a-Haystack (NIAH) correlates poorly with realistic retrieval-augmented generation (RAG) and QA. LongBench v2 (Bai et al., 2025) evaluates multi-step reasoning over realistic texts spanning 8K to 2 million words, finding that models trail human baselines without test-time scaling, while LOFT (Lee et al., 2025) evaluates retrieval, RAG, and SQL tasks requiring context windows up to millions of tokens. `C-7` adopts the constructed multi-passage QA slice of realistic long-context evaluation (analogous to LongBench and the multi-passage QA component of HELMET, without HELMET's citation, reranking, or summarization tasks) rather than synthetic passkeys, while separating runtime acceptance, output morphology, and retrieval accuracy.

### 2.2 Positional Encoding and Context-Window Extension
Rotary Position Embeddings (RoPE; Su et al., 2024) encode relative token distances via geometric subspace rotations (`θ_i = 10000^{-2i/d}`), which fail out-of-distribution when sequence positions exceed pretraining length (Xiao et al., 2024; Barbero et al., 2025). To extend RoPE contexts, Position Interpolation (PI; Chen et al., 2023) uniformly downscales position indices (`m -> m * L / L'`), requiring brief fine-tuning to avoid local resolution loss. NTK-aware scaling (`bloc97`, 2023) and training-time Adjusted Base Frequency (ABF; Rozière et al., 2023) modify the RoPE base frequency to protect high-frequency dimensions. YaRN (Peng et al., 2024) combines wavelength-aware NTK-by-parts partitioning with attention temperature scaling (`sqrt(1/t)`), demonstrating context extension on fine-tuned models with ~10x fewer training tokens than PI. However, LongRoPE (Ding et al., 2024) showed that uniform or un-tuned scaling schedules degrade original 4K–8K performance unless per-dimension rescale factors are searched and short-context performance is explicitly recovered. Training-free Dual Chunk Attention (An et al., 2024) improves over raw YaRN on LongBench via custom intra/inter-chunk attention kernels. Because `C-7` evaluates a single frozen `YaRN scale = 2.0` schedule solely through inference-time runtime configuration without updating `sarvam-1` weights, Peng et al.'s fine-tuning results do not establish zero-shot retrieval efficacy here.

### 2.3 Positional Retrieval, Recency, and Primacy Effects
Liu et al. (2024) demonstrated a U-shaped accuracy curve ("Lost in the Middle") across 10–30 English documents in instruction-tuned models (`GPT-3.5-Turbo`, `Claude-1.3`, `LongChat-13B`, `MPT-30B-Instruct`), where primacy (beginning) and recency (end) both outperformed middle placements. Hsieh et al. (2024b) traced this pattern to an intrinsic U-shaped positional attention bias. As detailed in Section 7, `C-7` observes a monotonic recency gradient (`90% > 50% > 10%`) rather than a U-shape, reflecting differences in model class (2.53B base completion vs. instruction-tuned chat), prompt framing, and trailing question proximity.

### 2.4 Multilingual and Indic QA Evaluation
Multilingual QA benchmarks—including XQuAD (Artetxe et al., 2020), MLQA (Lewis et al., 2020), TyDi QA (Clark et al., 2020), IndicXTREME (Doddapaneni et al., 2023), Belebele (Bandarkar et al., 2024), IndicGenBench / XQuAD-IN (Singh et al., 2024), and Indic-QA Benchmark (Singh et al., 2025)—focus on short single-passage or encoder-length inputs. On long contexts, ONERULER (Kim et al., 2025) evaluated 26 languages (`8K–128K`) on synthetic NIAH/aggregation and reported widening resource gaps plus up to 20% swings from instruction/context language mismatches, while IndicContextEval (Joshi et al., 2026) evaluated audio LLMs across 8 Indic languages. Petrov et al. (2023) established that non-Latin subword fertility shrinks effective context windows; even with Sarvam-1's Indic-optimized SentencePiece tokenizer (Sarvam AI, 2024), cross-script density variance persists (`mr` vs. `or`). To our knowledge, among the studies identified through this literature review, no prior work evaluates `sarvam-1` across ten Indic languages (nine writing systems) in aligned constructed multi-passage QA with controlled evidence positions and paired Native-versus-YaRN comparisons.

### 2.5 Evaluation Metrics, Translated References, and Quantization
Extractive QA relies on SQuAD-style normalized Exact Match (EM) and token-level F1 (Rajpurkar et al., 2016), which penalize valid morphological variants and paraphrased translations (Artetxe et al., 2020; Clark et al., 2020). Finally, Mekala et al. (2025) showed across 7B–72B models that 8-bit quantization preserves long-context accuracy (`~0.8%` drop), whereas 4-bit quantization (AWQ, GPTQ, BNB) can degrade long-context performance by up to `59%`, amplified in non-English inputs. While `C-7` uses `Q4_K_M` CPU execution without a `bfloat16` arm and therefore cannot isolate quantization as a causal factor, Mekala et al.'s findings provide an essential boundary on interpreting `sarvam-1`'s extended-context retrieval collapse.

---

## 3. Model and Experimental Setup

### 3.1 Target Model and Runtime Environment
We evaluate `bartowski/sarvam-1-GGUF` (`sarvam-1-Q4_K_M.gguf`, `1,547,736,928` bytes, `4.90` bits per weight, SHA-256 `608cf36dc3f79d608a6d4f7c41c81e663bd919c44ac2d61af4029a0c2322c937`), quantized from base `sarvamai/sarvam-1` (`LlamaForCausalLM`, `2.53B` parameters, `28` layers, `hidden_size = 2048`, `intermediate_size = 11008`, `16` query heads, `8` KV heads with 2:1 GQA, `max_position_embeddings = 8192`, `rope_theta = 10000.0`, `vocab_size = 68096`). All inference runs executed sequentially (`concurrency = 1`) on CPU (`-ngl 0 -fit off`) via `llama-completion.exe` (`build 10034 (505b1ed15)`, `threads = 8`, `batch_size = 2048`, `ubatch_size = 512`, `-fa auto`, `fp16` KV cache). Greedy decoding was frozen in `frozen_inference_config_v2.json` (SHA-256 `81731acfdd41953003d8254aa5b1530351c245cd226aad4ed0fb5064109a2652`) with `temperature = 0.0`, `top_k = 0`, `top_p = 1.0`, `seed = 20261125`, `n_predict = 64`, `--no-context-shift`, `--no-escape`, and `-no-cnv`.

### 3.2 Prompt Framing Selection (Development Phase Only)
Development phases (`Pilot-900`, `ablation_v3`, and 8-group reserved validation) were strictly isolated from the `xquad_in_test` split (`0` exact NFC normalized passage overlap verified across all ten languages). In `Pilot-900` (`900` runs on `bn/hi/ta`), English prompt framing (`Variant A`) caused 259 non-malformed completions to answer in English, scoring `0.0` F1 under Indic evaluation. A 270-run development ablation (`ablation_v3`) compared English framing (`Variant A`), minimal localized three-clause instructions (`Variant B`), and extended source-form instructions (`Variant C`) across identical contexts (`per_variant_summary.csv`). `Variant B` achieved the highest pooled EM (`0.1000` vs. `0.0000` for `A` and `0.0667` for `C`), highest F1 (`0.2055` vs. `0.0582` and `0.1999`), highest compliance (`93.33%`), and minimal token overhead (`0–10` tokens). `Variant B` was frozen and extended to the remaining seven languages (`gu`, `kn`, `ml`, `mr`, `or`, `pa`, `te`) via formal-register localization with model-assisted back-translation checks (`src/variant_b_10lang.py`) and validated on 8 unseen dev passage groups (`258` runs; `4K` `F1 = 0.4161`, `8K` `F1 = 0.2543`, `16K YaRN` `F1 = 0.0111`).

### 3.3 The C-7 Experimental Matrix
The held-out `C-7` matrix crosses `7` inference conditions × `30` evidence passage groups × `10` languages × `3` evidence positions = **6,300 total inference runs** (`900` per condition):

| Condition | Context (`n_ctx`) | Prompt Budget | RoPE Regime | Runtime Flags & Verified `freq_scale` | Runs | Matched Pairs |
| :--- | ---: | ---: | :--- | :--- | ---: | :--- |
| `4096_native` | 4,096 | <= 4,032 | Native RoPE | `--rope-scaling none`, `freq_scale = 1.0` | 900 | Unpaired 4K anchor |
| `8192_native` | 8,192 | <= 8,128 | Native RoPE | `--rope-scaling none`, `freq_scale = 1.0` | 900 | Paired at 8K (`900` pairs) |
| `8192_yarn_scale2` | 8,192 | <= 8,128 | YaRN (`scale=2.0`) | `--rope-scaling yarn --rope-scale 2.0 --yarn-orig-ctx 8192 ...`, `freq_scale = 0.5` | 900 | Paired at 8K (`900` pairs) |
| `12288_native` | 12,288 | <= 12,224 | Native RoPE | `--rope-scaling none`, `freq_scale = 1.0` | 900 | Paired at 12K (`900` pairs) |
| `12288_yarn_scale2` | 12,288 | <= 12,224 | YaRN (`scale=2.0`) | `--rope-scaling yarn --rope-scale 2.0 --yarn-orig-ctx 8192 ...`, `freq_scale = 0.5` | 900 | Paired at 12K (`900` pairs) |
| `16384_native` | 16,384 | <= 16,320 | Native RoPE | `--rope-scaling none`, `freq_scale = 1.0` | 900 | Paired at 16K (`900` pairs) |
| `16384_yarn_scale2` | 16,384 | <= 16,320 | YaRN (`scale=2.0`) | `--rope-scaling yarn --rope-scale 2.0 --yarn-orig-ctx 8192 ...`, `freq_scale = 0.5` | 900 | Paired at 16K (`900` pairs) |

YaRN uses frozen parameters `rope_scale = 2.0`, `yarn_orig_ctx = 8192`, `yarn_ext_factor = 1.0`, `yarn_attn_factor = 1.0`, `yarn_beta_slow = 1.0`, and `yarn_beta_fast = 32.0`. Thus, `C-7` comprises **6,300 total inference runs**, including **2,700 matched Native–YaRN prompt pairs** across the 8K, 12K, and 16K conditions (`final_test_paired_parity_2700.csv`). Every run's `stderr` log was parsed programmatically to assert `n_ctx == kv_cache_cells`, `freq_base == 10000.0`, exact `freq_scale`, and exact prompt token count (`llama_cpp_prompt_tokens`).

---

## 4. Dataset Construction and Contamination Controls

![C-7 Experimental Pipeline](./paper_assets/experiment_pipeline.svg)

### 4.1 Source Corpus Partition and Cross-Language Filtering
All `C-7` prompts derive from the `google/IndicGenBench_xquad_in` test split (`240` parallel passage groups aligned across all ten Indic languages, `1,190` questions per language). Using `src/design_final_test_sample.py`, we partition the `240` groups into **30 selected evidence passage groups** (`G = 30`), stratified proportionally across passage-length tertiles (`len_short`, `len_med`, `len_long` by mean 10-language token length) and question-density strata (`q_1_3`, `q_4`, `q_5`, `q_6_plus` questions per group), selecting one shared `question_id` per group across all ten languages to maximize cross-language exact-substring alignment. The remaining **210 aligned passage groups** form a common distractor pool (`final_test_design_v2`). Using a shared aligned XQuAD-IN distractor pool eliminates cross-source domain confounds that arise when mixing external Wikipedia corpora across scripts.

To prevent distractor passages from accidentally containing the gold answer, we apply a **strict cross-language union contamination filter**: for each target `(evidence_group_id, question_id)`, any distractor group whose passage in *any* of the ten languages contains a boundary-aware normalized match or numeric collision with the target's gold answer in that language is excluded across all ten languages (`strict_cross_lang_contamination.csv`). Across the 30 evidence targets, clean aligned distractor intersections range from **171 to 210 groups** (mean `205.9`), yielding a minimum common distractor-pool capacity of **35,908 GGUF tokens** in Marathi (`mr`, the shortest-tokenizing language; `per_language_capacity_summary.csv`).

### 4.2 Token-Exact Packing and Evidence Placement
Each prompt formats documents as `[Document <id>]\n<passage>` separated by `\n\n` after `Variant B` instructions and before the trailing localized `Question:` / `Answer:` footer. Using a deterministic SHA-256-seeded order (`DIST_ORDER_SEED = 20261129`), distractors are packed around the intact evidence passage to target `10%`, `50%`, or `90%` token offsets within the document region (measured after the instruction header and before the trailing question footer, so `90%` places the evidence closest to the trailing question), trimming only the final tail distractor cleanly at a sentence boundary to fit `[seq_len - 72, seq_len - 64]` tokens—strictly preserving the **64-token generation reserve**. All `3,600` unique contexts (`4K` plus `8K/12K/16K` paired templates) were verified bit-identical against live `llama-tokenize.exe` (`BOS = 1` once). Actual mean positions across all 6,300 prompts closely match targets (`10.02%`, `49.97%`, `89.70%`; `token_and_position_summary_by_lang.csv`), with maximum absolute deviations between requested and actual positions decreasing with context length: **12.39%** at `4K` (mean `2.11%`), **5.16%** at `8K` (mean `0.95%`), **3.71%** at `12K` (mean `0.64%`), and **2.37%** at `16K` (mean `0.47%`; `token_and_position_summary_by_cond.csv`). Fixed token budgets pack more distractor paragraphs for `mr` (mean `50.77`) than for `or` (mean `37.52`).

---

## 5. Evaluation Protocol and Statistical Methodology

### 5.1 Multilingual Extraction, Scoring, and Compliance
All 6,300 raw completions (`raw_generations.jsonl`, `25,890,246` bytes, SHA-256 `f7255245...`) are preserved untouched and evaluated identically:

- **Answer extraction (`src/answer_extraction_v3_multilingual.py`):** Applies Unicode `NFC` normalization, strips leading `[INST]`/`[/INST]` control markers and localized `Answer:` labels across all 10 languages and English, rejects responses opening directly with synthetic document/question markers, truncates at the earliest downstream structural boundary, preserves ordinary technical terms, and flags `empty_extraction`, `repetitive_loop` (>=3 repeated 2–4-gram or comma cycles), `long_unstopped_span` (>12 words or >120 chars), and `has_ufffd_raw` (`U+FFFD` replacement characters). Empty, structural-start, and repetitive-loop outputs are marked `is_malformed_or_ambiguous = True` and score `0.0` EM and `0.0` F1 while remaining **in the primary 6,300-run denominator**.
- **Accuracy metrics (`src/scoring_metrics.py`):** Normalizes strings via `NFC`, `.casefold()`, removal of Unicode `P*` punctuation (preserving Indic `L*` letters, `M*` combining marks/matras/halant, and `N*` digits), and whitespace collapse, computing Normalized Exact Match (EM) and multiset whitespace Token F1. Because whitespace Token F1 splits solely on spaces, it penalizes valid inflectional and agglutinative morphology in Indic languages (e.g., `ml`, `ta`, `kn`, `te`) more strictly than character-level metrics such as `chrF`.
- **Language compliance (`src/language_compliance_v3_10lang.py`):** Classifies extracted spans using target Unicode script blocks, per-example passage/question/gold ASCII allowlists (preserving source numbers, Roman numerals, units, and grounded technical terms), and Devanagari lexical markers distinguishing `hi` and `mr`. Crucially, short neutral Devanagari spans lacking lexical markers are labeled `uncertain_shared_script` (`is_acceptable_preserving_code_mix = True`, `is_language_uncertain = True`) rather than falsely attributed to either language or penalized as errors. Compliance and raw `U+FFFD` incidence are tracked as separate metrics.

### 5.2 Passage-Group Clustered Bootstrap and Comparison Scope
Because each of the 30 evidence passage groups is evaluated across 10 languages, 3 positions, and 7 conditions (`210` runs per group), **6,300 model evaluations do not constitute 6,300 independent sampling units**. Treating individual runs as independent would severely underestimate variance. We therefore treat the `G = 30` evidence passage groups—which stand in a 1:1 bijection with the 30 unique `(evidence_group_id, question_id)` pairs—as the primary clustering unit (`src/analyze_final_test_6300.py`). For every condition or slice, we first compute within-group means across the 30 groups and then draw `10,000` bootstrap replicates (`seed = 20261125`) over the 30 clusters (`2.5` and `97.5` percentiles). For all paired contrasts (`YaRN - Native` at 8K/12K/16K and context-length comparisons `8K - 4K`, `12K - 8K`, `16K - 8K`), runs are joined on `(evidence_group_id, question_id, language_code, requested_position_pct)` and bootstrap intervals are computed directly from the distribution of cluster-level paired differences—never by comparing independent confidence intervals or fabricating p-values.

Following the pre-specified analysis structure in `src/analyze_final_test_6300.py`, **primary comparisons** are the seven condition-level summaries (Table 1) and the nine paired `context_length` and `rope_scaling` contrasts (Table 2). Per-language breakdowns (Table 4), `Position × Condition` cells (Table 3), and reference/output subgroups (Table 5) are reported as **unadjusted exploratory and sensitivity analyses** with effect sizes and 95% bootstrap intervals; no formal multiplicity adjustment (e.g., Bonferroni or FDR) was applied, and small-cluster subgroups (`G = 5` for `ambiguous_short_true`) must be interpreted as purely descriptive. An independent audit (`independent_audit_report.md`) passed `27 / 27` checks with `0.0` EM/F1/bootstrap recomputation discrepancy.

---

## 6. Results

### 6.1 Primary Condition Results: Native Decay and Morphology–Retrieval Dissociation

![Output Stability vs. Multi-Passage QA Retrieval](./paper_assets/qa_results_by_context.svg)

Table 1 summarizes primary outcomes across all seven `C-7` conditions (`n = 900` runs, `G = 30` clusters each), and Table 2 reports the paired cluster-bootstrap contrasts.

**Table 1: Per-Condition Primary Outcomes (`n = 900` runs, `G = 30` clusters per condition; `per_condition_metrics.csv`).**

| Condition | EM `[95% CI]` | Token F1 `[95% CI]` | Language Compliance `[95% CI]` | Raw `U+FFFD` % | Malformed % | Repetitive % | Valid-Only F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `4096_native` | `0.2367` `[0.1578, 0.3244]` | `0.3480` `[0.2779, 0.4282]` | `97.89%` `[96.67%, 98.89%]` | `2.67%` | `1.56%` | `0.56%` | `0.3533` |
| `8192_native` | `0.1556` `[0.1022, 0.2178]` | `0.2409` `[0.1886, 0.2992]` | `93.56%` `[89.89%, 96.78%]` | `2.89%` | `5.22%` | `0.89%` | `0.2541` |
| `8192_yarn_scale2` | `0.1178` `[0.0689, 0.1778]` | `0.1923` `[0.1389, 0.2537]` | `94.56%` `[92.11%, 96.67%]` | `2.33%` | `4.11%` | `2.00%` | `0.1997` |
| `12288_native` | `0.0000` `[0.0000, 0.0000]` | `0.0009` `[0.0002, 0.0018]` | `41.00%` `[37.44%, 44.56%]` | `48.78%` | `23.33%` | `18.78%` | `0.0000` |
| `12288_yarn_scale2` | `0.0056` `[0.0000, 0.0144]` | `0.0226` `[0.0097, 0.0390]` | `76.67%` `[71.67%, 81.44%]` | `2.67%` | `26.33%` | `9.33%` | `0.0297` |
| `16384_native` | `0.0000` `[0.0000, 0.0000]` | `0.0017` `[0.0005, 0.0035]` | `8.56%` `[6.44%, 10.67%]` | `42.22%` | `52.67%` | `52.44%` | `0.0016` |
| `16384_yarn_scale2` | `0.0000` `[0.0000, 0.0000]` | `0.0055` `[0.0021, 0.0096]` | `81.67%` `[76.22%, 86.56%]` | `2.78%` | `31.11%` | `16.11%` | `0.0068` |

**Table 2: Paired Cluster-Bootstrap Contrasts (`G = 30`, `10,000` replicates; `paired_comparisons_summary.csv`). Cluster Wins/Ties/Losses (`W / T / L`) count the 30 passage groups with positive, zero (`|diff| <= 1e-12`), or negative mean F1 difference (`T = 30 - W - L`).**

| Family | Contrast | Pairs | `ΔEM` `[95% CI]` | `ΔF1` `[95% CI]` | `ΔLC` `[95% CI]` | `F1` Cluster `W / T / L` |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: |
| `context_length` | `8K Native - 4K Native` | 900 | `-0.0811` `[-0.1356, -0.0311]` | `-0.1071` `[-0.1569, -0.0617]` | `-0.0433` `[-0.0767, -0.0133]` | `5 / 0 / 25` |
| `context_length` | `12K Native - 8K Native` | 900 | `-0.1556` `[-0.2178, -0.1011]` | `-0.2401` `[-0.2979, -0.1878]` | `-0.5256` `[-0.5767, -0.4744]` | `0 / 0 / 30` |
| `context_length` | `16K Native - 8K Native` | 900 | `-0.1556` `[-0.2178, -0.1011]` | `-0.2392` `[-0.2972, -0.1868]` | `-0.8500` `[-0.8856, -0.8111]` | `0 / 0 / 30` |
| `context_length` | `12K YaRN - 8K YaRN` | 900 | `-0.1122` `[-0.1667, -0.0667]` | `-0.1697` `[-0.2212, -0.1235]` | `-0.1789` `[-0.2322, -0.1222]` | `0 / 1 / 29` |
| `context_length` | `16K YaRN - 8K YaRN` | 900 | `-0.1178` `[-0.1778, -0.0678]` | `-0.1868` `[-0.2473, -0.1330]` | `-0.1289` `[-0.1856, -0.0756]` | `0 / 1 / 29` |
| `rope_scaling` | `8K YaRN - 8K Native` | 900 | `-0.0378` `[-0.0622, -0.0122]` | `-0.0486` `[-0.0735, -0.0237]` | `+0.0100` `[-0.0256, +0.0467]` | `5 / 0 / 25` |
| `rope_scaling` | `12K YaRN - 12K Native` | 900 | `+0.0056` `[0.0000, +0.0144]` | `+0.0217` `[+0.0088, +0.0381]` | `+0.3567` `[+0.3033, +0.4078]` | `18 / 10 / 2` |
| `rope_scaling` | `16K YaRN - 16K Native` | 900 | `+0.0000` `[0.0000, 0.0000]` | `+0.0038` `[+0.0008, +0.0076]` | `+0.7311` `[+0.6778, +0.7789]` | `11 / 17 / 2` |
| `rope_scaling` | Pooled `YaRN - Native` (`8K–16K`) | 2,700 | `-0.0107` `[-0.0200, -0.0007]` | `-0.0077` `[-0.0181, +0.0034]` | `+0.3659` `[+0.3426, +0.3889]` | `11 / 0 / 19` |

Three core findings emerge:
1. **Native context degradation (4K to 8K):** Within Sarvam-1's pretraining window, doubling context from the unpaired `4096_native` anchor to `8192_native` significantly reduces accuracy (`ΔF1 = -0.1071`, `95% CI [-0.1569, -0.0617]`; `25/30` passage groups decline).
2. **YaRN penalty at 8K:** Enabling inference-time `YaRN scale = 2.0` within the native 8,192-token window does not help and slightly hurts QA accuracy (`EM` `0.1556 -> 0.1178`, `F1` `0.2409 -> 0.1923`; `ΔF1 = -0.0486`, `95% CI [-0.0735, -0.0237]`), consistent with LongRoPE's observation (Ding et al., 2024) that un-tuned scaling disturbs native-range resolution. Consequently, the `12K YaRN - 8K YaRN` (`ΔF1 = -0.1697`) and `16K YaRN - 8K YaRN` (`ΔF1 = -0.1868`) trajectories begin from an already-degraded `8K YaRN` baseline (`F1 = 0.1923`) rather than from `4K Native` (`F1 = 0.3480`).
3. **Extended-context dissociation (12K & 16K) and floor-effect ties:** Unscaled Native extrapolation past 8,192 tokens fails catastrophically: `12K Native` drops to `F1 = 0.0009` (`EM = 0.0000`) with `48.78%` raw `U+FFFD` corruption and `41.00%` language compliance; `16K Native` drops to `F1 = 0.0017` (`EM = 0.0000`) with `42.22%` raw `U+FFFD`, `52.67%` malformed outputs (`52.44%` repetitive loops), and `8.56%` compliance. Inference-time `YaRN scale = 2.0` **substantially reduces `U+FFFD` incidence** (`2.67%` at 12K, `2.78%` at 16K) and improves language compliance by **`+35.67` percentage points** at 12K (`76.67%`) and **`+73.11` percentage points** at 16K (`81.67%`), while cutting 16K repetitive loops from `52.44%` to `16.11%`. However, this morphological recovery does not restore multi-passage retrieval: `12K YaRN` achieves only `F1 = 0.0226` (`EM = 0.0056`), and `16K YaRN` achieves `F1 = 0.0055` (`EM = 0.0000`). Even restricting to non-malformed completions (`Valid-Only F1`, Table 1), 12K and 16K YaRN remain at `0.0297` and `0.0068`. In Table 2, `12K YaRN - 12K Native` (`ΔF1 = +0.0217`, `18 / 10 / 2`) and `16K YaRN - 16K Native` (`ΔF1 = +0.0038`, `11 / 17 / 2`) exhibit positive bootstrap intervals alongside high tie counts (`10` and `17` of `30` clusters tied at zero difference) because Native baselines sit at floor; these tiny numerical differences are **practically negligible** and must not be interpreted as meaningful retrieval recovery.

### 6.2 Evidence-Position Effects Across Conditions

![Evidence Position x Condition Token F1](./paper_assets/evidence_position_results.svg)

Pooled across all 7 conditions (`n = 2,100` runs per position), accuracy increases monotonically from beginning to end: `10%` (`F1 = 0.0745` `[0.0498, 0.1036]`, `EM = 0.0414` `[0.0205, 0.0667]`), `50%` (`F1 = 0.1037` `[0.0786, 0.1321]`, `EM = 0.0662` `[0.0410, 0.0957]`), and `90%` (`F1 = 0.1697` `[0.1368, 0.2052]`, `EM = 0.1133` `[0.0790, 0.1514]`). Crucially, Table 3 shows how this effect interacts with condition.

**Table 3: Evidence Position × Condition Breakdown (`n = 300` runs, `G = 30` clusters per cell; `10,000`-replicate clustered bootstrap 95% F1 CIs from `evidence_position_comparison.csv`).**

| Condition | `10%` F1 `[95% CI]` (EM) | `50%` F1 `[95% CI]` (EM) | `90%` F1 `[95% CI]` (EM) |
| :--- | :---: | :---: | :---: |
| `4096_native` | `0.2392` `[0.1660, 0.3261]` (`0.1533`) | `0.3669` `[0.2772, 0.4628]` (`0.2467`) | `0.4381` `[0.3500, 0.5298]` (`0.3100`) |
| `8192_native` | `0.1048` `[0.0515, 0.1676]` (`0.0533`) | `0.1968` `[0.1383, 0.2621]` (`0.1200`) | `0.4211` `[0.3373, 0.5094]` (`0.2933`) |
| `8192_yarn_scale2` | `0.1256` `[0.0694, 0.1922]` (`0.0733`) | `0.1487` `[0.0850, 0.2229]` (`0.0967`) | `0.3025` `[0.2297, 0.3863]` (`0.1833`) |
| `12288_native` | `0.0008` `[0.0001, 0.0017]` (`0.0000`) | `0.0011` `[0.0002, 0.0022]` (`0.0000`) | `0.0006` `[0.0000, 0.0015]` (`0.0000`) |
| `12288_yarn_scale2` | `0.0442` `[0.0178, 0.0806]` (`0.0100`) | `0.0042` `[0.0008, 0.0094]` (`0.0000`) | `0.0194` `[0.0069, 0.0357]` (`0.0067`) |
| `16384_native` | `0.0018` `[0.0005, 0.0036]` (`0.0000`) | `0.0017` `[0.0006, 0.0032]` (`0.0000`) | `0.0017` `[0.0003, 0.0036]` (`0.0000`) |
| `16384_yarn_scale2` | `0.0053` `[0.0016, 0.0102]` (`0.0000`) | `0.0065` `[0.0027, 0.0110]` (`0.0000`) | `0.0046` `[0.0011, 0.0088]` (`0.0000`) |

In all three conditions where retrieval remains functional (`4096_native`, `8192_native`, `8192_yarn_scale2`), accuracy exhibits a **monotonic `90% > 50% > 10%` recency gradient**, not a U-shaped curve. Notably, at `90%` placement, `8192_native` (`F1 = 0.4211`, `[0.3373, 0.5094]`) nearly matches `4096_native` (`F1 = 0.4381`, `[0.3500, 0.5298]`) and clearly separates from `10%` (`0.1048`, `[0.0515, 0.1676]`), whereas `4096_native` `50%` and `90%` intervals overlap substantially (`[0.2772, 0.4628]` vs. `[0.3500, 0.5298]`). At `12K–16K`, retrieval collapses across all three positions (`F1 = 0.0006–0.0442`), so positional bias is no longer the primary explanatory factor.

### 6.3 Exploratory Cross-Language Performance and Translated-Reference Sensitivity

**Table 4: Per-Language Exploratory Pooled Results (`n = 630` runs, `G = 30` clusters per language; `per_language_metrics.csv` and `token_and_position_summary_by_lang.csv`).**

| Lang | Script | Mean Docs/Prompt | EM `[95% CI]` | F1 `[95% CI]` | Acceptable LC | Uniquely Attributable Target Script | Uncertain Shared Script (`hi`/`mr`) | Malformed % | Raw `U+FFFD` % |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `bn` | Bengali | `44.97` | `0.0524` `[0.0238, 0.0857]` | `0.0942` `[0.0614, 0.1297]` | `64.29%` | `56.83%` | 0 | `21.90%` | `23.97%` |
| `gu` | Gujarati | `40.88` | `0.0810` `[0.0476, 0.1206]` | `0.1247` `[0.0914, 0.1612]` | `67.62%` | `54.60%` | 0 | `10.16%` | `30.32%` |
| `hi` | Devanagari | `40.65` | `0.0873` `[0.0444, 0.1365]` | `0.1387` `[0.0993, 0.1827]` | `73.49%` | `64.29%` (`405/630`) | `202` (`32.06%`) | `31.27%` | `0.63%` |
| `kn` | Kannada | `41.20` | `0.0921` `[0.0571, 0.1302]` | `0.1361` `[0.1007, 0.1724]` | `64.44%` | `53.65%` | 0 | `21.90%` | `28.89%` |
| `ml` | Malayalam | `38.11` | `0.0794` `[0.0381, 0.1270]` | `0.1248` `[0.0823, 0.1714]` | `83.02%` | `71.11%` | 0 | `10.63%` | `19.37%` |
| `mr` | Devanagari | `50.77` | `0.0603` `[0.0349, 0.0889]` | `0.0832` `[0.0576, 0.1103]` | `63.81%` | `57.94%` (`365/630`) | `227` (`36.03%`) | `36.83%` | `0.63%` |
| `or` | Odia | `37.52` | `0.0540` `[0.0302, 0.0810]` | `0.0964` `[0.0682, 0.1274]` | `69.84%` | `61.27%` | 0 | `29.05%` | `17.78%` |
| `pa` | Gurmukhi | `41.60` | `0.0810` `[0.0444, 0.1238]` | `0.1331` `[0.0907, 0.1799]` | `77.14%` | `69.84%` | 0 | `14.13%` | `1.11%` |
| `ta` | Tamil | `43.26` | `0.0905` `[0.0540, 0.1302]` | `0.1371` `[0.0962, 0.1789]` | `71.75%` | `61.27%` | 0 | `18.57%` | `6.98%` |
| `te` | Telugu | `42.45` | `0.0587` `[0.0286, 0.0937]` | `0.0915` `[0.0616, 0.1253]` | `70.16%` | `58.73%` | 0 | `11.75%` | `19.37%` |

Pooled F1 spans `0.0832` in Marathi (`mr`) to `0.1387` in Hindi (`hi`). Crucially, these unadjusted exploratory differences **cannot be interpreted solely as differences in underlying language difficulty**: fixed GGUF token budgets pack `50.77` distractor passages on average in `mr` versus `37.52` in `or` (a 35% higher distractor density), and single-language `G = 30` CIs overlap broadly. Shared-Devanagari uncertainty (`uncertain_shared_script`) is isolated strictly to `hi` (`202` runs, `32.06%`) and `mr` (`227` runs, `36.03%`), with `0` counts in the other eight languages and `0` opposite-language Devanagari errors. Because `Acceptable LC` counts valid Devanagari spans without opposite-language markers, `hi` (`73.49%`) and `mr` (`63.81%`) acceptable-compliance totals include these `202` and `227` lexically unverified spans alongside uniquely attributable target-script outputs (`64.29%` in `hi`, `57.94%` in `mr`); not every Devanagari output can be uniquely attributed to Hindi or Marathi. Table 4 reports raw `U+FFFD` percentages aggregated across all `630` runs per language (`7` conditions combined); in condition-specific `12K Native` and `16K Native` slices (`n = 90` per language per condition in `per_language_metrics.csv`), `U+FFFD` incidence is concentrated in `gu` (`98.89%` at 12K Native, `96.67%` at 16K Native), `kn` (`81.11%`, `90.00%`), `bn` (`80.00%`, `73.33%`), `te` (`82.22%`, `13.33%`), `ml` (`51.11%`, `65.56%`), `or` (`37.78%`, `76.67%`), and `ta` (`43.33%`, `4.44%`), whereas `hi` (`4.44%`, `0.00%`), `mr` (`3.33%`, `0.00%`), and `pa` (`5.56%`, `2.22%`) show low `U+FFFD` incidence even while failing retrieval via repetition and emptiness.

**Table 5: Exploratory Subgroup Sensitivity (`subgroup_sensitivity_summary.csv`; unadjusted).**

| Subgroup | Clusters | Runs | EM `[95% CI]` | F1 `[95% CI]` | Acceptable LC | Valid-Only F1 |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| `exact_substring_true` | 30 | 5,355 | `0.0758` `[0.0509, 0.1045]` | `0.1186` `[0.0936, 0.1464]` | `70.23%` | `0.1528` |
| `exact_substring_false` | 19 | 945 | `0.0336` `[0.0101, 0.0642]` | `0.0765` `[0.0467, 0.1105]` | `73.59%` | `0.1029` |
| `ambiguous_short_true` *(descriptive; G = 5)* | 5 | 819 | `0.0750` `[0.0153, 0.1727]` | `0.0901` `[0.0228, 0.1981]` | `78.61%` | `0.1362` |
| `ambiguous_short_false` | 28 | 5,481 | `0.0721` `[0.0471, 0.1003]` | `0.1167` `[0.0928, 0.1427]` | `70.49%` | `0.1467` |

Non-substring translated references (`n = 945`) score lower (`F1 = 0.0765`, `EM = 0.0336`) than exact-substring references (`n = 5,355`, `F1 = 0.1186`, `EM = 0.0758`), while `ambiguous_short_true` (`G = 5` clusters only) is **purely descriptive and highly uncertain** (`F1 = 0.0901`, `95% CI [0.0228, 0.1981]`) and supports no strong inference. Crucially, human bilingual adjudication was **not performed** for either the `945` non-substring translated references or the `7` model-assisted `Variant B` prompt templates (`gu`, `kn`, `ml`, `mr`, `or`, `pa`, `te`); a future bilingual audit would need to assess (a) what fraction of `exact_substring_false` predictions at `4K/8K` are semantically equivalent paraphrases versus errors or noisy translations, and (b) naturalness and formal-register equivalence of the seven templates. Importantly, restricting paired analyses to `exact_substring_true` preserves every primary conclusion (`8K - 4K` `ΔF1 = -0.1015`, `95% CI [-0.1516, -0.0557]`; `8K YaRN - Native` `ΔF1 = -0.0543`, `[-0.0825, -0.0257]`).

### 6.4 Runtime Highlights
All `6,300` runs completed in `1,255,494.69 s` (`348.75 h`) CPU wall time with `127` total retries (`0` failed final records) and `3,407 MiB` peak host RAM (`1,792 MiB` KV cache at 16K). Detailed per-condition latency, early-EOS (`82` runs), and three host-sleep/throttle outliers (`sched = 5581, 4815, 2041`) are documented in Appendix A.

---

## 7. Discussion

Our central empirical finding—that inference-time YaRN `scale = 2.0` substantially reduces `U+FFFD` incidence and raises language compliance at 12K–16K without restoring multi-passage QA retrieval—reinforces the distinction emphasized in RULER (Hsieh et al., 2024a) and HELMET (Yen et al., 2025) between surface fluency and grounded evidence retrieval. Because `C-7` did not measure attention logits, internal activations, token probability distributions, or tokenizer decoding internals, any mechanistic explanation remains an untested hypothesis. One plausible hypothesis is that unscaled Native RoPE past 8,192 tokens introduces out-of-distribution rotary positions that destabilize next-token decoding (consistent with perplexity spikes observed by Xiao et al., 2024), manifesting as elevated `U+FFFD` replacement-character incidence and repetitive loops, whereas YaRN's interpolation and temperature scaling keep generated tokens mostly within target script manifolds without preserving fine-grained evidence discrimination across 40–63 distractor passages in a 2.53B base model. Testing this hypothesis would require logit/attention instrumentation not collected in `C-7`.

Second, our position results (`90% > 50% > 10%` in `4096_native`, `8192_native`, and `8192_yarn_scale2`) contrast with the U-shaped curve of Liu et al. (2024). Whereas Liu et al. evaluated instruction-tuned chat models (`13B–30B+`) with system instructions at the top of the prompt and multi-document QA/KV-retrieval tasks (producing both primacy and recency), `C-7` evaluates a 2.53B pretrained base model in **localized zero-shot completion framing** (`Variant B`) where evidence position is measured over the document region and `90%` placement sits immediately adjacent to the trailing `Question:` and `Answer:` footer. This prompt geometry and base-model completion setup likely favor recency over distant `10%` prefix placement in our benchmark, rather than establishing a universal recency mechanism across architectures, instruction-tuned checkpoints, or prompt templates.

Third, cross-language variation (`mr` `0.0832` vs. `hi` `0.1387`) cannot be interpreted purely as linguistic difficulty: Marathi's shorter tokenization causes fixed GGUF budgets to pack `50.77` distractors on average versus `37.52` in Odia, altering distractor interference density (Petrov et al., 2023). Likewise, the divergence in `12K/16K` Native `U+FFFD` incidence across languages (`gu`, `kn`, `bn`, `ml`, `or`, `te` vs. `hi`, `mr`, `pa`) is an observed empirical pattern in Sarvam-1's SentencePiece vocabulary whose exact subword-decoding cause was not tested here.

---

## 8. Limitations and Threats to Validity

1. **Single model and base zero-shot framing:** `C-7` evaluates one 2.53B base model (`sarvam-1`) under zero-shot 64-token completion; results do not generalize directly to larger Indic models, instruction-tuned checkpoints, or few-shot prompting.
2. **Q4_K_M quantization and CPU execution:** All runs use 4-bit `Q4_K_M` weights under CPU inference without a `bfloat16` baseline. While Mekala et al. (2025) show 4-bit quantization can harm non-English long-context retrieval, our design cannot separate quantization error from base-model capacity or zero-shot RoPE scaling.
3. **Single YaRN schedule:** Only `YaRN scale = 2.0` (`yarn_orig_ctx = 8192`) is tested; fine-tuned YaRN, ABF, LongRoPE, or chunk-attention methods (An et al., 2024) were not evaluated.
4. **Sample size (`G = 30`):** Thirty passage groups yield tight intervals on pooled 900-run conditions and 2,700-pair contrasts, but wide single-language CIs.
5. **Model-assisted prompt localization (7 languages):** Only `bn`, `hi`, and `ta` were validated across `ablation_v3` and reserved dev groups; `gu`, `kn`, `ml`, `mr`, `or`, `pa`, and `te` `Variant B` templates underwent model-assisted back-translation checks rather than formal human native-speaker sign-off.
6. **Tokenizer fertility and distractor density:** Fixed token budgets pack unequal numbers of distractor passages across scripts (`mr` `50.77` vs. `or` `37.52`).
7. **Automated EM/F1, 64-token cap, and no human bilingual adjudication:** Automated overlap metrics underestimate paraphrased or non-substring translated references (`n = 945`), and no human bilingual judge verified semantic equivalence.
8. **Shared Devanagari ambiguity:** Short entity answers in `hi` (`202`) and `mr` (`227`) lack lexical markers and remain classified as `uncertain_shared_script` rather than language-verified.

---

## 9. Reproducibility and Data Availability

- **Current repository state:** All development phases (`Pilot-900`, `ablation_v3`, `ablation_v3_validation`), the final `C-7` analysis commit (`2e29ad7`, containing `src/analyze_final_test_6300.py`, aggregate CSVs, `reproducibility_manifest.json`, and independent audit artifacts), and this working manuscript (`docs/manuscript.md`), literature review (`docs/related_work.md`, `docs/paper_comparison.csv`, `docs/research_gap.md`, `docs/references.bib`), and vector figures (`docs/paper_assets/`) are published on `main` (`YugSrivastav/sarvam-long-context-research`). Internal housekeeping notes remain local-only.
- **Licensing separation:** Original project scripts and documentation are licensed under the MIT License (`LICENSE`). Upstream `google/IndicGenBench_xquad_in` data are governed by `CC BY-SA 4.0`, and `sarvamai/sarvam-1` weights (`bartowski/sarvam-1-GGUF`) are governed by the Sarvam AI Research License (non-commercial research only). Derived aggregate summary CSVs and audit tables are released with the repository under MIT terms without redistributing raw benchmark splits or weights.
- **Excluded artifacts and reproduction prerequisites:** Raw `XQuAD-IN` test splits, `sarvam-1` GGUF weights, `final_test_prompts_6300.jsonl`, `raw_generations.jsonl`, and `per_run_scoring.csv` (containing benchmark gold/extracted text) are excluded from the public release. Published SHA-256 hashes verify file integrity after regeneration, but do not independently regenerate data or model outputs. Full reproduction requires access to the upstream `XQuAD-IN` dataset, appropriately licensed `sarvam-1` GGUF weights, a compatible `llama.cpp` runtime (`build 10034` or equivalent), and the frozen configuration in `configs/frozen_inference_config_v2.example.json`.

---

## 10. Conclusion

In a 6,300-run held-out evaluation of one 2.53B-parameter base model (`sarvamai/sarvam-1`, `Q4_K_M` quantization, CPU-only inference, zero-shot 64-token completion, and a single inference-time `YaRN scale = 2.0` schedule without weight updates) across ten Indic languages and nine writing systems, we show that nominal context acceptance, generated text stability, and evidence-grounded QA retrieval diverge sharply. Within the native 8K window, accuracy falls from the unpaired `4K Native` anchor to `8K Native` (`ΔF1 = -0.1071`) and exhibits monotonic recency (`90% > 50% > 10%`), while inference-time `YaRN scale = 2.0` slightly hurts 8K accuracy (`ΔF1 = -0.0486`). At 12K and 16K tokens, YaRN substantially reduces `U+FFFD` corruption (`48.78% -> 2.67%` at 12K; `42.22% -> 2.78%` at 16K) and raises language compliance (`+35.67` and `+73.11` percentage points), yet does not restore usable multi-passage QA retrieval (`F1 = 0.0226` at 12K, `0.0055` at 16K). Future Indic long-context deployments should evaluate task-level retrieval directly rather than treating extended context flags or surface script fluency as proxies for comprehension.

---

## 11. References

Citations correspond to verified entries in [references.bib](./references.bib) (`27` peer-reviewed papers, `2` preprints, `2` technical/model documents; `31` unique sources):

- An et al. (2024), *Training-Free Long-Context Scaling of Large Language Models*, ICML 2024 (`an-etal-2024-dca`).
- Artetxe et al. (2020), *On the Cross-lingual Transferability of Monolingual Representations*, ACL 2020 (`artetxe-etal-2020-xquad`).
- Bai et al. (2024), *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding*, ACL 2024 (`bai-etal-2024-longbench`).
- Bai et al. (2025), *LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks*, ACL 2025 (`bai-etal-2025-longbenchv2`).
- Bandarkar et al. (2024), *The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants*, ACL 2024 (`bandarkar-etal-2024-belebele`).
- Barbero et al. (2025), *Round and Round We Go! What makes Rotary Position Embeddings useful?*, ICLR 2025 (`barbero-etal-2025-rope`).
- `bloc97` (2023), *NTK-Aware Scaled RoPE allows LLaMA models to have extended (8k+) context size without any fine-tuning and minimal perplexity degradation*, r/LocalLLaMA technical note (`bloc97-2023-ntk`).
- Chen et al. (2023), *Extending Context Window of Large Language Models via Positional Interpolation*, arXiv:2306.15595 (`chen-etal-2023-pi`).
- Clark et al. (2020), *TyDi QA: A Benchmark for Information-Seeking Question Answering in Typologically Diverse Languages*, TACL 2020 (`clark-etal-2020-tydiqa`).
- Ding et al. (2024), *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens*, ICML 2024 (`ding-etal-2024-longrope`).
- Doddapaneni et al. (2023), *Towards Leaving No Indic Language Behind*, ACL 2023 (`doddapaneni-etal-2023-indicxtreme`).
- Hsieh et al. (2024a), *RULER: What's the Real Context Size of Your Long-Context Language Models?*, COLM 2024 (`hsieh-etal-2024-ruler`).
- Hsieh et al. (2024b), *Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization*, Findings of ACL 2024 (`hsieh-etal-2024-found`).
- Joshi et al. (2026), *IndicContextEval: A Benchmark for Evaluating Context Utilisation in Audio Large Language Models Across 8 Indic Languages*, Interspeech 2026 (`joshi-etal-2026-indiccontexteval`).
- Kim et al. (2025), *One Ruler to Measure Them All: Benchmarking Multilingual Long-Context Language Models*, COLM 2025 (`kim-etal-2025-oneruler`).
- Lee et al. (2025), *LOFT: Scalable and More Realistic Long-Context Evaluation*, Findings of NAACL 2025, pp. 6713–6738 (`lee-etal-2025-loft`).
- Lewis et al. (2020), *MLQA: Evaluating Cross-lingual Extractive Question Answering*, ACL 2020 (`lewis-etal-2020-mlqa`).
- Liu et al. (2024), *Lost in the Middle: How Language Models Use Long Contexts*, TACL 2024 (`liu-etal-2024-lost`).
- Mekala et al. (2025), *Does quantization affect models' performance on long-context tasks?*, EMNLP 2025 (`mekala-etal-2025-quantization`).
- Peng et al. (2024), *YaRN: Efficient Context Window Extension of Large Language Models*, ICLR 2024 (`peng-etal-2024-yarn`).
- Petrov et al. (2023), *Language Model Tokenizers Introduce Unfairness Between Languages*, NeurIPS 2023 (`petrov-etal-2023-tokenizer`).
- Rajpurkar et al. (2016), *SQuAD: 100,000+ Questions for Machine Comprehension of Text*, EMNLP 2016 (`rajpurkar-etal-2016-squad`).
- Rozière et al. (2023), *Code Llama: Open Foundation Models for Code*, arXiv:2308.12950 (`roziere-etal-2023-codellama`).
- Sarvam AI (2024), *Sarvam-1: Open-Weights Foundation Model for Indian Languages*, Hugging Face model release (`sarvamai-2024-sarvam1`).
- Shaham et al. (2023), *ZeroSCROLLS: A Zero-Shot Benchmark for Long Text Understanding*, Findings of EMNLP 2023 (`shaham-etal-2023-zeroscrolls`).
- Singh et al. (2024), *IndicGenBench: A Multilingual Benchmark to Evaluate Generation Capabilities of LLMs on Indic Languages*, ACL 2024 (`singh-etal-2024-indicgenbench`).
- Singh et al. (2025), *INDIC QA BENCHMARK: A Multilingual Benchmark to Evaluate Question Answering capability of LLMs for Indic Languages*, Findings of NAACL 2025 (`singh-etal-2025-indicqa`).
- Su et al. (2024), *RoFormer: Enhanced Transformer with Rotary Position Embedding*, *Neurocomputing* 568 (`su-etal-2024-roformer`).
- Xiao et al. (2024), *Efficient Streaming Language Models with Attention Sinks*, ICLR 2024 (`xiao-etal-2024-streamingllm`).
- Yen et al. (2025), *HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly*, ICLR 2025 (`yen-etal-2025-helmet`).
- Zhang et al. (2024), *$\infty$Bench: Extending Long Context Evaluation Beyond 100K Tokens*, ACL 2024 (`zhang-etal-2024-infinitebench`).

---

## Appendix A: Runtime Diagnostics

Table A1 summarizes CPU runtime diagnostics across all 6,300 runs (from local-only `results/inference/final_test_6300/runtime_diagnostics_summary.csv`; totals verified in `independent_audit_checks.csv`). Three runs exceeded 1,000 s (`sched = 5581`, `16384_yarn_scale2` `ta`: `12,170.26 s`; `sched = 4815`, `16384_yarn_scale2` `pa`: `2,359.81 s`; `sched = 2041`, `12288_yarn_scale2` `mr`: `2,151.95 s`), all with `retry_count = 0` and inflated `load_ms`, reflecting host sleep/hibernation or CPU throttling rather than retry loops.

| Condition | Runs | Retries | Wall Mean / Max (`s`) | `pp` / `tg` (`tok/s`) | Max RAM (`MiB`) | Gen Tok Mean | Early EOS | Raw `U+FFFD` |
| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `4096_native` | 900 | 20 | 59.07 / 78.60 | 92.57 / 12.96 | 2,063 | 64.00 | 0 | 24 |
| `8192_native` | 900 | 22 | 126.38 / 159.42 | 76.78 / 6.67 | 2,511 | 64.00 | 0 | 26 |
| `8192_yarn_scale2` | 900 | 18 | 125.93 / 161.08 | 76.97 / 6.69 | 2,511 | 63.94 | 2 | 21 |
| `12288_native` | 900 | 16 | 212.84 / 270.23 | 65.04 / 4.40 | 2,959 | 60.31 | 65 | 439 |
| `12288_yarn_scale2` | 900 | 22 | 216.03 / 2,151.95 | 65.08 / 4.40 | 2,959 | 64.00 | 0 | 24 |
| `16384_native` | 900 | 18 | 319.60 / 558.58 | 56.49 / 3.37 | 3,407 | 63.45 | 15 | 380 |
| `16384_yarn_scale2` | 900 | 11 | 335.14 / 12,170.26 | 56.40 / 3.37 | 3,407 | 64.00 | 0 | 25 |
| `ALL_6300` | 6,300 | 127 | 199.28 / 12,170.26 | 69.91 / 5.98 | 3,407 | 63.39 | 82 | 939 |
