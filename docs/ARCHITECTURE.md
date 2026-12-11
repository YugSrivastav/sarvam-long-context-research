# Software Architecture

This document describes the verified implementation under [src/](../src/), metadata outputs under [metadata/](../metadata/), and summary outputs under [results/](../results/). Proposed future directory refactoring is documented separately in [file-index.md](./file-index.md).

![Software architecture](./assets/architecture.svg)

## Target Model and Quantization

The pipeline evaluates `sarvamai/sarvam-1` quantized as `bartowski/sarvam-1-GGUF` (`sarvam-1-Q4_K_M.gguf`, `1,547,736,928` bytes, `4.90` BPW, `2.53B` parameters). Model hyperparameters verified from `sarvamai/sarvam-1` configuration metadata are summarized below.

| Parameter | Value | Source |
| :--- | :--- | :--- |
| Architecture | `LlamaForCausalLM` (`28` layers, `hidden_size=2048`, `intermediate_size=11008`) | `sarvamai/sarvam-1` `config.json` |
| Attention | `16` query heads, `8` KV heads (`head_dim=128`, GQA 2:1) | `sarvamai/sarvam-1` `config.json` |
| Native Context & RoPE | `max_position_embeddings=8192`, `rope_theta=10000.0`, `rope_scaling=null` | `sarvamai/sarvam-1` `config.json` |
| Tokenizer | SentencePiece (`SPM`), `vocab_size=68096`, `BOS=1`, `EOS=2`, `add_bos_token=true` | `tokenizer_config.json`, GGUF header |
| Inference Quantization | `Q4_K_M` (`general.file_type=15`), SHA-256 `608cf36dc3f79d608a6d4f7c41c81e663bd919c44ac2d61af4029a0c2322c937` | [frozen_inference_config_v2.example.json](../configs/frozen_inference_config_v2.example.json) |

## End-to-End Data Flow

### 1. Corpus Auditing and Leakage Checks

Dataset ingestion scripts download official `google/IndicGenBench_xquad_in` splits and Google Dakshina archives into local `data/raw/` storage (gitignored). Leakage, alignment, and capacity scripts verify split boundaries before any prompt construction.

- [audit_xquad.py](../src/audit_xquad.py) and [audit_xquad_test.py](../src/audit_xquad_test.py): download and inventory 10-language XQuAD-IN `dev` and `test` splits into [metadata/](../metadata/).
- [check_split_leakage.py](../src/check_split_leakage.py): verifies zero exact NFC whitespace-normalized passage overlap between `dev` (`18` passages/lang) and `test` (`240` passages/lang).
- [audit_dakshina_policy.py](../src/audit_dakshina_policy.py): filters Dakshina native-script Wikipedia dumps (`bn`, `hi`, `ta`) with distinctive 5-gram and exact/substring exclusions against all XQuAD-IN splits.
- [audit_xquad_test_common_pool.py](../src/audit_xquad_test_common_pool.py) and [design_final_test_sample.py](../src/design_final_test_sample.py): construct the `G=30` evidence versus `210` common aligned distractor-only partition and verify `300/300` complete-pool GGUF feasibility.

### 2. Unicode Normalization and Tokenizer Parity

Prompts undergo Unicode `NFC` normalization and whitespace cleanup prior to tokenization. Because Hugging Face fast tokenizers differ slightly from `llama.cpp` GGUF tokenization on BOS handling and leading-space prefixes, [generate_long_context_datasets.py](../src/generate_long_context_datasets.py) implements `proxy_encode` to mirror `llama-tokenize.exe` during binary-search budget fitting. Every generated unique context is subsequently verified directly against live `llama-tokenize.exe` (`BOS = 1` once, `prompt_tokens + 64 <= seq_len`).

### 3. Prompt Assembly and Validation

Prompt builders assemble multi-document contexts formatted as `[Document <id>]\n<passage>` with deterministic seeded distractor ordering (`SEED = 20261125` for dev/ablation; `DIST_ORDER_SEED = 20261129` for `C-7`). Evidence passages are inserted intact at token-offset targets of `10%`, `50%`, or `90%` of the document context region, while tail distractors trim cleanly at sentence boundaries to match budget windows `[seq_len - 72, seq_len - 64]`.

- [variant_b_10lang.py](../src/variant_b_10lang.py): stores frozen `bn`, `hi`, `ta` Variant B wrappers alongside formal-register `gu`, `kn`, `ml`, `mr`, `or`, `pa`, `te` templates.
- [build_ablation_prompts_v3.py](../src/build_ablation_prompts_v3.py) and [verify_ablation_preflight_v3.py](../src/verify_ablation_preflight_v3.py): build and verify the 270-run `A/B/C` ablation dataset with byte-identical `shared_context_body_sha256` across triples.
- [build_validation_prompts_v3.py](../src/build_validation_prompts_v3.py): builds the 258-run reserved 8-group validation set.
- [build_final_test_6300.py](../src/build_final_test_6300.py) and `src/validate_final_test_6300.py` (local-only): build and verify all 6,300 `C-7` prompts (`3,600` unique contexts bit-identical to `llama-tokenize.exe`, `2,700` paired `Native` vs `YaRN` prompt hashes).

### 4. Reproducible CPU Inference

All inference runs invoke external Windows CPU binary `llama-completion.exe` (`build 10034 (505b1ed15)`, Clang `20.1.8`, `-ngl 0 -fit off`) from WSL2 Python runners under fixed greedy decoding (`temperature=0.0`, `top_k=0`, `top_p=1.0`, `n_predict=64`, `seed=20261125`, `threads=8`, `batch_size=2048`, `ubatch_size=512`).

| Runner | Scope | Concurrency Checks | Status |
| :--- | :--- | :--- | :--- |
| [run_sarvam_inference.py](../src/run_sarvam_inference.py) | Shared config builder + `Pilot-900` | Sequential loop + runtime RoPE parser | Completed |
| [run_ablation_v3_inference.py](../src/run_ablation_v3_inference.py) | 270-run Variant A/B/C ablation | Schedule order + prompt hash assertions | Completed |
| [run_ablation_v3_validation.py](../src/run_ablation_v3_validation.py) | 258-run reserved 8-group validation | Append-only JSONL + RoPE verification | Completed |
| [run_final_test_6300.py](../src/run_final_test_6300.py) | 6,300-run ten-language `C-7` matrix | Byte-offset index, `fcntl` + `tasklist` locks, `fsync` | Running (`4,099 / 6,300`, `1` process) |

Every inference runner parses runtime `stderr` to verify allocated context cells (`n_ctx == kv_cache_cells == seq_len`), `freq_base == 10000.0`, `freq_scale` (`1.0` for `native`, `0.5` for `yarn_scale2`), and exact prompt token counts (`prompt_eval_tokens == expected_llama_cpp_prompt_tokens`). Read-only campaign status is tracked in [check_final_test_progress.py](../src/check_final_test_progress.py). Post-run verifiers ([validate_ablation_v3_completion.py](../src/validate_ablation_v3_completion.py), [validate_final_test_6300_completion.py](../src/validate_final_test_6300_completion.py)) check completeness and quarantine any duplicate or errored lines without mutating `raw_generations.jsonl`.

### 5. Answer Extraction, Compliance, and Statistical Analysis

Deterministic extraction, normalization, script-aware language compliance, and question/passage-group clustered bootstrap evaluation live in separate versioned modules so earlier frozen reports remain reproducible:

- Extraction: [answer_extraction.py](../src/answer_extraction.py) (`v1`, `Pilot-900`), [answer_extraction_v2.py](../src/answer_extraction_v2.py) (`v2`, `ablation_v3` & validation), and [answer_extraction_v3_multilingual.py](../src/answer_extraction_v3_multilingual.py) (`v3`, all 10 scripts + English, handling leading `[/INST]` markers, localized answer labels, downstream synthetic document truncation, and repetitive-loop detection).
- Normalization and accuracy: [scoring_metrics.py](../src/scoring_metrics.py) implements `normalize_answer` (`NFC` -> `.casefold()` -> strip Unicode `P*` punctuation while keeping Indic `L*`, `M*`, `N*` characters -> collapse whitespace) for Exact Match and whitespace-token F1 (tested in [test_scoring_metrics.py](../src/test_scoring_metrics.py)).
- Language compliance: [language_compliance_v2.py](../src/language_compliance_v2.py) (`bn`, `hi`, `ta`) and [language_compliance_v3_10lang.py](../src/language_compliance_v3_10lang.py) (`10` scripts) build per-example allowlists of digits, Roman numerals, scientific units, and source ASCII tokens, explicitly separating Devanagari shared-script uncertainty (`hi` vs `mr`) from script identity.
- Statistical analysis: [analyze_pilot_900.py](../src/analyze_pilot_900.py), [analyze_ablation_v3.py](../src/analyze_ablation_v3.py), and [analyze_ablation_v3_validation.py](../src/analyze_ablation_v3_validation.py) compute cluster-level means and paired bootstrap confidence intervals (`10,000` replicates, `seed=20261125`). The corresponding `C-7` analysis script (`src/analyze_final_test_6300.py`) will be written after all `6,300` runs pass post-run validation.

## Frozen Configuration and Manifest Relationships

The inference pipeline binds source prompts to execution records via SHA-256 hashes across three artifact families:

| Frozen Artifact | Governs | Verified Binding |
| :--- | :--- | :--- |
| [ablation_config_hashes_v3.json](../results/ablation_v3/ablation_config_hashes_v3.json) | 270-run `ablation_v3` prompts & manifest | Links `prompt_variants_v3.jsonl` to `raw_generations.jsonl` |
| [frozen_inference_config_v2.example.json](../configs/frozen_inference_config_v2.example.json) | Model GGUF, decoding, Native & YaRN CLI flags | Sanitized reference matching `config_sha256` `81731acf...` |
| `data/generated/final_test_6300/final_test_hashes.json` | 6,300 prompts, manifest, 2,700 paired parity hashes | Checked locally on startup (gitignored) |
