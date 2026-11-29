# Dakshina `text_freq` Policy & Detailed Cross-Dataset Contamination Report

- **Generated (UTC):** `2026-11-25T14:18:38Z`
- **Script:** `src/audit_dakshina_policy.py`
- **Distinctive 5-gram DF threshold:** `<= 20` Dakshina passages
- **Usable distractor token band:** `[100, 1000]` Sarvam-1 tokens

## 1. `text_freq` Audit (`include_bool=1` vs `include_bool=0`)

| language | code | inc1_tf1_rows | inc1_tfgt1_rows | inc0_tf1_rows | inc0_tfgt1_rows | inc1_all_passages | inc1_all_100_1000_passages | inc1_all_100_1000_tokens | inc1_tf1_passages | inc1_tf1_100_1000_passages | inc1_tf1_100_1000_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | 895145 | 0 | 245595 | 15070 | 194900 | 69057 | 15685212 | 194900 | 69057 | 15685212 |
| Hindi | hi | 1065004 | 0 | 285878 | 37532 | 239127 | 75530 | 19297377 | 239127 | 75530 | 19297377 |
| Tamil | ta | 1144397 | 0 | 442666 | 20223 | 292894 | 85727 | 18013041 | 292894 | 85727 | 18013041 |

## 2. Detailed Cross-Dataset Overlap (Exact, 8-Gram, Distinctive Rare 5-Gram vs Generic 5-Gram)

| language | code | xquad_split | dakshina_passages_checked | exact_nfc_passages | substring_ge40_passages | ngram_8_passages | raw_2x5gram_passages | distinctive_2x5gram_df_le20_passages | generic_5gram_only_passages | distinctive_excluded_page_ids | generic_only_retained_page_ids | raw_old_rule_page_ids |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | train | 194900 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Bengali | bn | dev | 194900 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Bengali | bn | test | 194900 | 0 | 0 | 0 | 9 | 9 | 0 | 9 | 0 | 9 |
| Hindi | hi | train | 239127 | 0 | 0 | 0 | 8 | 5 | 3 | 5 | 1 | 6 |
| Hindi | hi | dev | 239127 | 0 | 0 | 0 | 42 | 12 | 30 | 12 | 29 | 41 |
| Hindi | hi | test | 239127 | 0 | 0 | 10 | 1934 | 261 | 1673 | 246 | 1397 | 1643 |
| Tamil | ta | train | 292894 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tamil | ta | dev | 292894 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tamil | ta | test | 292894 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
