# Limitations and Methodological Constraints

## Experimental and Model Scope

- Single quantized checkpoint: all measurements evaluate `Q4_K_M` (`4.90` BPW) CPU execution of base `sarvamai/sarvam-1` rather than full-precision `bfloat16` weights, alternative quantization schemes, or instruction-tuned chat checkpoints.
- Zero-shot completion framing: `sarvamai/sarvam-1` is a pretrained base model evaluated without few-shot in-context demonstrations (`0`-shot completions capped at `64` tokens).
- Fixed YaRN hyperparameters: only `scale=2.0` (`yarn_orig_ctx=8192`, `ext_factor=1.0`, `attn_factor=1.0`, `beta_slow=1.0`, `beta_fast=32.0`) is compared against unscaled Native RoPE; alternative RoPE bases (e.g., ABF / Dynamic NTK) or fine-tuning are not evaluated.

## Dataset and Evaluation Constraints

- Small development cluster counts: completed development studies contain only `10` pilot question clusters (`Pilot-900`, `ablation_v3`) and `8` validation passage-group clusters (`ablation_v3_validation`), yielding wide confidence intervals on single-language slices.
- Translated non-substring answers: in XQuAD-IN, translated reference answers are not always exact substrings of the translated passage (`45/300` `(group, language)` cells in the `C-7` design), lowering EM and whitespace F1 even when valid paraphrases are produced.
- Model-assisted translation validation: localized `Variant B` instructions across Indic languages underwent isolated model-assisted back-translation checks rather than formal human native-speaker linguistic sign-off.
- Shared Devanagari script ambiguity: Hindi (`hi`) and Marathi (`mr`) share Unicode Devanagari (`U+0900..097F`); short entity or numeric answers without lexical markers cannot be uniquely language-classified by script alone ([language_compliance_v3_10lang.py](../src/language_compliance_v3_10lang.py)).
- Cross-language passage density variance: fixed `llama.cpp` token budgets pack more distractor paragraphs for shorter-tokenizing scripts (`mr` mean `~50.8` distractors across `C-7`) than denser-tokenizing scripts (`or` mean `~37.5` distractors), audited in [token_and_position_summary_by_lang.csv](../results/analysis/final_test_readiness_v2/token_and_position_summary_by_lang.csv).

## Repository and Release Scope

- Held-out results pending: final `6,300`-run inference is at `4,099 / 6,300` runs as of `2026-12-11`, so post-run validation, accuracy scores, and 10-language statistical contrasts remain absent until completion.
- Novelty scope: searches across arXiv, GitHub, Hugging Face, and Sarvam AI model cards as of `2026-12-08` found no prior controlled study testing `sarvamai/sarvam-1` on `Native RoPE` vs `YaRN scale=2.0` across 10 Indic languages and `10%/50%/90%` evidence positions on XQuAD-IN.
- Historical report exclusion: `23` local Markdown reports containing machine-specific workspace links and `src/validate_final_test_6300.py` are excluded via [.gitignore](../.gitignore) until `final_test_6300` completes.
- External path assumptions: [run_sarvam_inference.py](../src/run_sarvam_inference.py) and prompt validation helpers reference local Windows/WSL paths for `llama-completion.exe` and `llama-tokenize.exe` (`C:\llama-cpp\...` / `/mnt/c/llama-cpp/...`), requiring adjustment on other hosts.
