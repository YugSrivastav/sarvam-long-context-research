# Experimental Methodology

All experiments evaluate quantized `bartowski/sarvam-1-GGUF` (`sarvam-1-Q4_K_M.gguf`, `Q4_K_M`, `1,547,736,928` bytes) executed on CPU (`-ngl 0 -fit off`) via `llama-completion.exe` (`build 10034 (505b1ed15)`). Decoding and RoPE configurations are frozen in [frozen_inference_config_v2.example.json](../configs/frozen_inference_config_v2.example.json).

## Frozen Generation and Hardware Parameters

Every inference run uses deterministic greedy decoding with a strict `64`-token generation reserve subtracted from the sequence context limit (`prompt_tokens <= seq_len - 64`):

| Setting | Value | Rationale |
| :--- | :--- | :--- |
| Decoding | `temperature=0.0`, `top_k=0`, `top_p=1.0`, `seed=20261125` | Deterministic reproducibility |
| Generation Cap | `n_predict=64`, `generation_reserve_tokens=64` | Concise QA phrases without truncation of valid context |
| Context Shift / Escape | `--no-context-shift`, `--no-escape`, `-no-cnv` | Prevents silent sliding eviction of early prompt tokens |
| CPU Runtime | `threads=8`, `threads_batch=8`, `batch_size=2048`, `ubatch_size=512` | Fixed throughput/memory footprint (`<= 3,407 MiB` host RAM) |

## Positional Encoding Regimes

| Configuration | Runtime Flags | Verified `freq_base` | Verified `freq_scale` |
| :--- | :--- | :--- | :--- |
| `native` | `--rope-scaling none` | `10000.0` | `1.0` |
| `yarn_scale2` | `--rope-scaling yarn --rope-scale 2.0 --yarn-orig-ctx 8192 --yarn-ext-factor 1.0 --yarn-attn-factor 1.0 --yarn-beta-slow 1.0 --yarn-beta-fast 32.0` | `10000.0` | `0.5` |

Both configurations are programmatically checked on every inference run by parsing `llama.cpp` `stderr` (`n_ctx == kv_cache_cells == seq_len`, `freq_base`, `freq_scale`, `prompt_eval_tokens`) in [run_sarvam_inference.py](../src/run_sarvam_inference.py).

## Development Prompt Ablation and Selection

In `Pilot-900`, zero-shot English prompt framing (`Variant A`) induced `259` valid English answers that scored `0.0` under Indic script evaluation. [build_ablation_prompts_v3.py](../src/build_ablation_prompts_v3.py) tested three framing variants under identical distractor contexts:

- `Variant A`: English instruction header (`Documents:`) and English answer footer.
- `Variant B`: Minimal localized 3-clause instruction header, target-language `"Not found"` token, and localized concise-phrase footer.
- `Variant C`: Extended localized instruction explicitly requesting same-language output and preservation of source-form numbers, proper names, acronyms, Roman numerals, and technical terms.

`Variant B` was selected prior to held-out testing and extended uniformly to Gujarati, Kannada, Malayalam, Marathi, Odia, Punjabi, and Telugu in [variant_b_10lang.py](../src/variant_b_10lang.py).

## Held-Out C-7 Matrix

The final test matrix pairs Native RoPE and `YaRN scale=2.0` across `4,096` (`native` only), `8,192`, `12,288`, and `16,384` tokens (`7` conditions x `30` stratified evidence groups x `10` languages x `3` positions = `6,300` runs). Paired `8K/12K/16K` prompts (`2,700` pairs) share bit-identical `prompt_sha256` and `shared_context_body_sha256`, executed in a balanced deterministic schedule via [run_final_test_6300.py](../src/run_final_test_6300.py).

## Evaluation and Statistical Analysis

- Normalization ([scoring_metrics.py](../src/scoring_metrics.py)): Unicode `NFC`, `.casefold()`, removal of Unicode `P*` punctuation while keeping Indic letters (`L*`), combining marks (`M*`), and digits (`N*`), and whitespace collapse.
- Extraction ([answer_extraction_v3_multilingual.py](../src/answer_extraction_v3_multilingual.py)): deterministic boundary truncation and repetitive-loop flagging without mutating `raw_model_answer`.
- Compliance ([language_compliance_v3_10lang.py](../src/language_compliance_v3_10lang.py)): source-allowlist script partition flagging unprompted ASCII drift and shared Devanagari script uncertainty (`hi` vs `mr`).
- Inference precision: clustered bootstrap confidence intervals (`10,000` replicates, `seed=20261125`) grouped by question ID (`Pilot-900`, `ablation_v3`) or passage group (`ablation_v3_validation`, `C-7`).
