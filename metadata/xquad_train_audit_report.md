# XQuAD-IN Train Split & Combined Train+Dev Distractor Capacity Audit

- **Generated (UTC):** `2026-11-25T12:52:00Z`
- **Script:** `src/audit_xquad_train.py`
- **Tokenizer:** `sarvamai/sarvam-1` (`tokenizer.json`, SHA-256: `bb5115a36ddb956a4ee0fd534e9870dd69157835622aec9c53062896f883c072`)

## 1. Cross-Language Alignment & Integrity Summary

- **Train examples per language:** [103]
- **Train common question IDs across all 10 languages:** 103
- **Train common passage groups across all 10 languages:** 20
- **Dev common question IDs across all 10 languages:** 110
- **Dev common passage groups restricted to the 110 common dev IDs:** 18
- **Combined train+dev common full-set passage groups across all 10 languages:** 37 (20 train + 17 full-set dev; the 18th dev passage aligns on the 110 common dev IDs)
- **Schema consistency passed (all 10 languages):** True
- **Max question-ID overlap (train vs dev / train vs test):** 0 / 0
- **Max NFC passage overlap (train vs dev / train vs test):** 0 / 0
- **Max raw passage overlap (train vs dev / train vs test):** 0 / 0
- **Repeated passage groups across train+dev:** 0

## 2. Train Split Inventory (Sarvam-1 Tokens)

| language | code | examples | unique_passages_nfc | total_passage_tokens_nfc | avg_passage_tokens_nfc | max_passage_tokens_nfc | total_passage_tokens_raw | schema_ok |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | 103 | 20 | 4514 | 225.7 | 389 | 4850 | True |
| Gujarati | gu | 103 | 20 | 5698 | 284.9 | 501 | 5698 | True |
| Hindi | hi | 103 | 20 | 5223 | 261.15 | 404 | 5241 | True |
| Kannada | kn | 103 | 20 | 5397 | 269.85 | 454 | 5397 | True |
| Malayalam | ml | 103 | 20 | 6320 | 316.0 | 558 | 6681 | True |
| Marathi | mr | 103 | 20 | 4197 | 209.85 | 359 | 4197 | True |
| Odia | or | 103 | 20 | 5596 | 279.8 | 469 | 5699 | True |
| Punjabi | pa | 103 | 20 | 5193 | 259.65 | 407 | 5625 | True |
| Tamil | ta | 103 | 20 | 5264 | 263.2 | 433 | 5264 | True |
| Telugu | te | 103 | 20 | 5073 | 253.65 | 439 | 5073 | True |

## 3. Combined Train + Dev Unique Distractor-Token Capacity (Excluding Evidence Passage)

| language | code | combined_unique_passages | distractor_passages_per_dev_ex | train_tokens_nfc | dev_tokens_nfc | dev_ex_distractor_tokens_min_nfc | dev_ex_distractor_tokens_mean_nfc | dev_ex_distractor_tokens_max_nfc | dev_ex_ge_8000_distractor_tokens_nfc | train_tokens_raw | dev_tokens_raw | dev_ex_distractor_tokens_min_raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | 38 | 37 | 4514 | 3703 | 7801 | 8014.5 | 8159 | 66 | 4850 | 4760 | 9034 |
| Gujarati | gu | 38 | 37 | 5698 | 4157 | 9384 | 9620.26 | 9797 | 111 | 5698 | 4157 | 9384 |
| Hindi | hi | 38 | 37 | 5223 | 4203 | 8919 | 9197.77 | 9346 | 111 | 5241 | 4203 | 8937 |
| Kannada | kn | 38 | 37 | 5397 | 4244 | 9130 | 9399.5 | 9591 | 111 | 5397 | 4244 | 9130 |
| Malayalam | ml | 38 | 37 | 6320 | 4535 | 10231 | 10604.57 | 10777 | 111 | 6681 | 4535 | 10592 |
| Marathi | mr | 38 | 37 | 4197 | 3306 | 7126 | 7321.2 | 7452 | 0 | 4197 | 3306 | 7126 |
| Odia | or | 38 | 37 | 5596 | 4598 | 9670 | 9942.44 | 10122 | 111 | 5699 | 4631 | 9806 |
| Punjabi | pa | 38 | 37 | 5193 | 4120 | 8851 | 9088.73 | 9236 | 111 | 5625 | 4370 | 9466 |
| Tamil | ta | 38 | 37 | 5264 | 3858 | 8706 | 8908.85 | 9066 | 111 | 5264 | 3858 | 8706 |
| Telugu | te | 38 | 37 | 5073 | 3903 | 8550 | 8751.45 | 8919 | 110 | 5073 | 3903 | 8550 |

> **Note on NFC vs Raw Tokenization:** Raw `xquad_{bn,or,pa}_*.json` files contain non-NFC Unicode sequences. NFC-normalized counts reflect canonical Unicode composition; raw counts match unnormalized whitespace-collapsed text as stored on disk (consistent with `metadata/unique_passage_audit.csv`).
