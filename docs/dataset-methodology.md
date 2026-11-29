# Dataset Methodology

No raw datasets, downloaded archives, or generated prompt JSONLs are redistributed in this repository. All source benchmarks reside locally under gitignored `data/` paths and are verified by audit scripts in [src/](../src/).

## Source Corpora and Split Isolation

- `google/IndicGenBench_xquad_in`: `dev` split (`110-111` examples/lang, `18` unique aligned passage groups), `train` split, and `test` split (`1,190` examples/lang, `240` aligned passage groups). Audited in [audit_xquad.py](../src/audit_xquad.py), [audit_xquad_train.py](../src/audit_xquad_train.py), [audit_xquad_test.py](../src/audit_xquad_test.py), and [test_alignment_audit.py](../src/test_alignment_audit.py).
- `google-research-datasets/dakshina`: native-script Wikipedia paragraphs (`bn`, `hi`, `ta`) inspected in [audit_dakshina.py](../src/audit_dakshina.py) and filtered in [audit_dakshina_policy.py](../src/audit_dakshina_policy.py) with `include_bool=1`, `text_freq=1`, `[100, 1000]` Sarvam-1 token band, and distinctive 5-gram deduplication against all XQuAD-IN splits.
- `ayushbagaria17/indic-nlp`: early IndicNews exploration ([inspect_indicnews.py](../src/inspect_indicnews.py), [audit_indicnews.py](../src/audit_indicnews.py)); not used in final experiments.

[check_split_leakage.py](../src/check_split_leakage.py) confirmed zero exact NFC whitespace-normalized passage overlap between XQuAD-IN `dev` (`18` groups) and `test` (`240` groups) across all ten languages. Exact leakage checks do not rule out broader topic or Wikipedia source overlap.

## Track A, Track B, and Held-Out Partitioning

| Experiment | Evidence Source | Distractor Pool | Contamination Policy |
| :--- | :--- | :--- | :--- |
| `Pilot-900` (`Track A`) | `10` XQuAD-IN `dev` groups (`bn`, `hi`, `ta`) | Remaining XQuAD `train` + `dev` groups | Boundary-aware exact/numeric filter |
| `Pilot-900` (`Track B`), `ablation_v3` | `10` XQuAD-IN `dev` groups (`bn`, `hi`, `ta`) | Clean Dakshina Wikipedia (`100-700` tok) | `clean_strict` (zero answer collisions) |
| Reserved Validation | `8` held-out XQuAD-IN `dev` groups (`86` Qs) | Clean Dakshina Wikipedia (`100-700` tok) | `clean_strict` (zero answer collisions) |
| Final `C-7` (`6,300` runs) | `30` stratified XQuAD-IN `test` groups (`10` langs) | `210` remaining aligned XQuAD-IN `test` groups | Strict 10-language union exclusion (`min=171`, `mean=205.9` clean docs) |

For the `C-7` held-out benchmark, [audit_xquad_test_common_pool.py](../src/audit_xquad_test_common_pool.py) verified that using the `210` remaining aligned XQuAD-IN `test` groups provides `>= 35,908` complete-prompt GGUF tokens even in Marathi (`mr`, the shortest average passage tokenization) while eliminating cross-source domain confounds across all ten scripts.

## Token-Offset Placement and Budget Packing

Prompt generation scripts format every context block as `[Document <id>]\n<passage>` separated by `\n\n`. Evidence passages remain 100% intact and are positioned by targeting `10%`, `50%`, or `90%` token offsets within the document region (measured after prompt headers and before the trailing question footer). Distractor sequences use deterministic SHA-256-seeded shuffling and pack until reaching `[seq_len - 72, seq_len - 64]` GGUF tokens, trimming only the final tail distractor cleanly at a sentence boundary.
