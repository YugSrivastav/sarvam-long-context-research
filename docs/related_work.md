# Literature Review: Long-Context Indic QA and RoPE Context Scaling

This review synthesizes 31 unique sources (27 peer-reviewed conference/journal papers, 2 preprints, and 2 technical/model releases) published through December 17, 2026 across six areas relevant to the 6,300-run `C-7` evaluation of `sarvamai/sarvam-1` (`2.53B` parameters, `Q4_K_M`, native context `L_max = 8,192`). Full bibliographic metadata and identifiers are cataloged in [paper_comparison.csv](./paper_comparison.csv) and [references.bib](./references.bib).

---

## Area A: Long-Context Evaluation Benchmarks

Long-context benchmarks divide into synthetic retrieval probes and realistic multi-document/reasoning tasks:

- **Synthetic stress tests vs. effective context:** RULER (Hsieh et al., COLM 2024; `arXiv:2404.06654`) showed across 17 models that standard single-needle Needle-in-a-Haystack (NIAH) tests overestimate usable context: models claiming `32K+` windows frequently drop below `85%` on multi-needle retrieval, variable tracking, and aggregation. ∞Bench (Zhang et al., ACL 2024) extended evaluation beyond `100K` tokens and observed sharp task-level drops even when surface fluency remained intact.
- **Realistic application benchmarks:** LongBench (Bai et al., ACL 2024), ZeroSCROLLS (Shaham et al., Findings of EMNLP 2023), LongBench v2 (Bai et al., ACL 2025; `arXiv:2412.15204`), HELMET (Yen et al., ICLR 2025), and LOFT (Lee et al., Findings of NAACL 2025; `10.18653/v1/2025.findings-naacl.374`) evaluate multi-document QA, summarization, citation, and retrieval over `4K–1M` tokens. HELMET demonstrated across 59 models that synthetic NIAH correlates poorly with real RAG/QA accuracy, and LongBench v2 showed that deep multi-step reasoning trails human baselines without test-time scaling.

**Comparison with `C-7`:** `C-7` overlaps with LongBench, ZeroSCROLLS, and HELMET by testing zero-shot constructed multi-passage QA with realistic distractors rather than synthetic passkeys, using `30` selected evidence passage groups paired against `210` aligned XQuAD-IN test passage groups under a strict cross-language contamination filter (`171` to `210` clean distractor groups per evidence target). It differs from prior benchmarks by (i) evaluating `10` Indic languages across `9` writing systems, (ii) separating runtime context acceptance, script/morphology stability (`language_compliance_v3_10lang.py` and raw `U+FFFD` incidence as distinct metrics), and EM/F1 retrieval, and (iii) executing `6,300` total inference runs, including `2,700` matched Native–YaRN prompt pairs across the `8K`, `12K`, and `16K` conditions.

---

## Area B: Positional Encoding and Context Extension

| Method | Mathematical Change | Fine-Tuning Required? | Target | Preserves Native Window? | Evidence & Assumptions |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RoPE** (Su et al., *Neurocomputing* 2024) | Rotates Q/K pairs with geometric frequencies $\theta_i = 10000^{-2i/d}$ | Base pretraining | Native window | Baseline | Degrades sharply when $m > L_{\text{train}}$ due to out-of-distribution phase rotation. |
| **Position Interpolation (PI)** (Chen et al., `arXiv:2306.15595`, preprint) | Uniformly downscales position index $m \mapsto m \cdot (L/L')$ | Yes (brief fine-tuning) | Interpolation | Requires tuning | Zero-shot PI compresses local resolution and hurts short-range attention. |
| **NTK-Aware Scaling** (`bloc97`, 2023, technical note) | Scales base $\theta$ nonlinearly to protect high-frequency dimensions | Optional (tested zero-shot) | Extrapolation / interpolation | Minor perplexity impact | Reduces zero-shot perplexity spikes, but perplexity alone does not verify QA retrieval. |
| **ABF / Code Llama** (Rozière et al., `arXiv:2308.12950`, preprint) | Increases RoPE base $\theta$ (e.g., `10K -> 1M`) during continued pretraining | Yes | Training-time extension | Preserved with tuning | Achieves `100K` extrapolation via `16K` continued training. |
| **YaRN** (Peng et al., ICLR 2024) | Wavelength-aware NTK-by-parts partition + attention temperature scaling | Usually fine-tuned (~10x fewer tokens than PI) | Interpolation + scaling | Slight zero-shot drop | Evaluated in `C-7` (`scale=2.0`); fine-tuned YaRN succeeds on `128K`, whereas zero-shot YaRN is fragile. |
| **LongRoPE** (Ding et al., ICML 2024) | Evolutionary search over per-dimension rescale factors + progressive extension | Yes | Up to `2M` tokens | Explicitly recovers `4K/8K` | Showed naive/uniform schedules degrade original `4K/8K` performance without search/recovery. |
| **Dual Chunk Attention (DCA)** (An et al., ICML 2024) | Intra/inter-chunk relative position remapping + YaRN | No (training-free) | Chunked inference | Preserves local attention | Outperforms raw YaRN zero-shot on LongBench, but requires custom attention kernels. |

Barbero et al. (ICLR 2025) analyzed RoPE frequency bands in Gemma-7B and Llama-3-8B, showing that high frequencies govern positional attention while low frequencies carry semantic/long-range signals. Xiao et al. (ICLR 2024, Attention Sinks) showed that unscaled extrapolation past $L_{\text{train}}$ explodes perplexity and corrupts token distributions.

**Connection to `C-7`:** `C-7` evaluates **one single inference-time YaRN schedule** (`scale=2.0`, `yarn_orig_ctx=8192`) rather than comparing all RoPE variants. Consistent with Xiao et al. (2024), unscaled `12K/16K` Native RoPE collapsed (`48.78%` raw `U+FFFD` at `12K` and `42.22%` at `16K`, with `52.44%` repetitive loops at `16K`). Consistent with LongRoPE's finding on un-tuned scaling (Ding et al., 2024), applying `YaRN scale=2.0` at `8K` slightly degraded native accuracy (`ΔF1 = -0.0486`, `95% CI [-0.0735, -0.0237]`). Crucially, at `12K–16K`, YaRN substantially reduced `U+FFFD` incidence (`12K`: Native `48.78%`, YaRN `2.67%`; `16K`: Native `42.22%`, YaRN `2.78%`) and raised language compliance (`76.67%` at `12K`, `81.67%` at `16K`) without restoring multi-passage QA retrieval (`F1 = 0.0226` at `12K`, `0.0055` at `16K`), illustrating the gap between nominal context extension and usable task performance.

---

## Area C: Positional Retrieval and Recency Effects

Liu et al. (TACL 2024, *Lost in the Middle*) evaluated English instruct models (`GPT-3.5-Turbo`, `Claude-1.3`, `LongChat-13B`, `MPT-30B-Instruct`) over `10–30` documents (`~2K–16K` tokens) and found a **U-shaped curve** where both beginning (primacy) and end (recency) outperformed middle placements. Hsieh et al. (Findings of ACL 2024, *Found in the Middle*) attributed this to an intrinsic U-shaped positional attention bias independent of relevance.

**Why `C-7` shows monotonic recency (`90% > 50% > 10%`) instead of a U-shape:** Across all `6,300` runs, pooled `90%` (`F1 = 0.1697`) > `50%` (`0.1037`) > `10%` (`0.0745`). Condition-level decomposition (`evidence_position_comparison.csv`) shows this is driven by the three conditions where retrieval functions (`4K Native`: `0.2392 -> 0.3669 -> 0.4381`; `8K Native`: `0.1048 -> 0.1968 -> 0.4211`; `8K YaRN`: `0.1256 -> 0.1487 -> 0.3025`), while `12K–16K` collapses across all positions (`0.0006–0.0442`). Unlike Liu et al. (2024), `C-7` tests a **2.53B pretrained base model** in **zero-shot completion** (`Question ... Answer:` directly following the documents) rather than instruction-tuned chat models with system instructions at the top. In decoder-only completion without instruction tuning, immediate proximity to the trailing question footer (`90%`) dominates over distant prefix primacy (`10%`), so `C-7` does not claim to replicate Liu et al.'s U-shaped curve.

---

## Area D: Multilingual and Indic-Language Evaluation

Indic and multilingual QA benchmarks include XQuAD (Artetxe et al., ACL 2020), MLQA (Lewis et al., ACL 2020), TyDi QA (Clark et al., TACL 2020), IndicXTREME (Doddapaneni et al., ACL 2023), Belebele (Bandarkar et al., ACL 2024), IndicGenBench / XQuAD-IN (Singh et al., ACL 2024), and Indic-QA Benchmark (Singh et al., Findings of NAACL 2025) — all evaluating short single-passage or encoder-length contexts. On the long-context side, ONERULER (Kim et al., COLM 2025; `arXiv:2503.01996`) benchmarked `26` languages (`8K–128K`) on synthetic NIAH/aggregation and found widening resource gaps plus up to `20%` swings from prompt/context language mismatch. IndicContextEval (Joshi et al., Interspeech 2026; `arXiv:2606.19157`) evaluated **audio** LLMs across `8` Indic languages.

Meanwhile, Petrov et al. (NeurIPS 2023) proved that subword tokenizers inflate sequence lengths across non-Latin scripts, shrinking effective context windows. Sarvam-1 (Sarvam AI, 2024) specifically engineered a 68K SentencePiece tokenizer achieving `1.4–2.1` fertility across `10` Indic languages (`41.58` 1-shot XQuAD F1 within `8K`). Even with Sarvam-1's custom tokenizer, `C-7` still shows cross-script density variance (`mr` packs `~50.8` distractors vs `or` `~37.5` per token budget), and `hi`/`mr` share Devanagari (`U+0900..097F`), requiring lexical disambiguation (`uncertain_shared_script`: `hi = 202`, `mr = 227`, `0` elsewhere). To our knowledge, among the studies identified through this literature review, no prior work evaluates Sarvam-1 across all ten Indic languages (nine writing systems) in aligned constructed multi-passage QA with controlled evidence positions and Native-versus-YaRN comparisons.

---

## Area E: Evaluation Metrics and Translated Answers

Normalized Exact Match and token-level F1 (Rajpurkar et al., EMNLP 2016) remain standard for extractive QA (XQuAD, MLQA, IndicGenBench), but penalize morphological inflection, word-order variation, and valid paraphrasing — effects magnified in morphologically rich Indic scripts. In `C-7`, `945 / 6,300` (`15%`) items have non-substring translated gold references (`exact_substring_false`) scoring `F1 = 0.0765` (`EM = 0.0336`) versus `F1 = 0.1186` (`EM = 0.0758`) on exact-substring items (`n = 5,355`). Because human bilingual adjudication was not performed, one cannot assume every lower-scoring `exact_substring_false` output is semantically correct; rather, restricting the entire analysis to `exact_substring_true` preserves every primary `4K -> 8K`, `8K YaRN`, and `12K–16K` finding.

---

## Area F: Model Size, Quantization, and Inference-Time Constraints

Mekala et al. (EMNLP 2025; `2025.emnlp-main.479`) showed that while 8-bit quantization preserves long-context accuracy (`~0.8%` average drop), **4-bit quantization** (GPTQ, AWQ, BNB) can degrade long-context performance by up to `59%`, with larger drops in non-English inputs. `C-7` executes `sarvam-1` (`2.53B`) under **CPU-only `Q4_K_M` (`4.90` BPW)** with `fp16` KV cache (`<= 3,407 MiB` host RAM) and a `64`-token zero-shot completion budget. Because `C-7` does not compare `Q4_K_M` against `bfloat16` or instruction-tuned checkpoints, the `12K–16K` retrieval collapse cannot be attributed specifically to quantization versus base-model scale (`2.53B`) or zero-shot inference-time YaRN alone.
