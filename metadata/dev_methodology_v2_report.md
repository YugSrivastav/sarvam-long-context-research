# Corrected Development Methodology & Capacity Audit (v2)

- **Generated (UTC):** `2026-11-25T13:25:37Z`
- **Script:** `src/audit_dev_methodology_v2.py`
- **Deterministic aligned distractor seed:** `20261125`
- **Common paired dev IDs:** 110

## 1. Paired Multilingual Summary (110 Common Dev IDs Across All 10 Languages)

| language | code | examples | exact_full_tokens_min | exact_full_tokens_mean | exact_full_tokens_max | exact_support_4096 | exact_support_8192 | pack_4096_max_gap | pack_8192_max_gap | examples_subst_collision | examples_ambig_only_collision | examples_any_collision | exact_tokens_lost_subst_mean | exact_tokens_lost_subst_max | exact_tokens_lost_strict_mean | exact_tokens_lost_strict_max | usable_8192_subst_filter | usable_8192_strict_filter | usable_min_tokens_subst | usable_min_tokens_strict | pack_8192_subst_max_gap | pack_8192_strict_max_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | 110 | 8725 | 8736.62 | 8750 | 110 | 110 | 79 | 200 | 8 | 3 | 11 | 30.74 | 1220 | 39.52 | 1220 | 109 | 109 | 7520 | 7520 | 672 | 672 |
| Gujarati | gu | 110 | 10342 | 10355.25 | 10371 | 110 | 110 | 104 | 167 | 5 | 3 | 8 | 23.2 | 1258 | 42.02 | 1522 | 110 | 110 | 9102 | 8835 | 167 | 167 |
| Hindi | hi | 110 | 9920 | 9933.71 | 9952 | 110 | 110 | 136 | 169 | 8 | 3 | 11 | 24.76 | 636 | 44.42 | 1322 | 110 | 110 | 9298 | 8612 | 169 | 215 |
| Kannada | kn | 110 | 10142 | 10153.79 | 10175 | 110 | 110 | 106 | 159 | 10 | 2 | 12 | 39.85 | 1218 | 55.26 | 1485 | 110 | 110 | 8940 | 8669 | 246 | 246 |
| Malayalam | ml | 110 | 11347 | 11361.99 | 11381 | 110 | 110 | 127 | 168 | 4 | 4 | 8 | 12.45 | 375 | 37.91 | 1576 | 110 | 110 | 10991 | 9788 | 168 | 168 |
| Marathi | mr | 110 | 8011 | 8020.44 | 8035 | 110 | 0 | 117 | 181 | 7 | 4 | 11 | 24.15 | 1085 | 40.02 | 1129 | 0 | 0 | 6937 | 6893 | 1255 | 1299 |
| Odia | or | 110 | 10692 | 10704.86 | 10725 | 110 | 110 | 118 | 199 | 7 | 1 | 8 | 39.65 | 1248 | 41.85 | 1248 | 110 | 110 | 9458 | 9458 | 199 | 199 |
| Punjabi | pa | 110 | 9815 | 9828.27 | 9845 | 110 | 110 | 115 | 192 | 7 | 3 | 10 | 25.01 | 807 | 43.4 | 1343 | 110 | 110 | 9024 | 8484 | 192 | 192 |
| Tamil | ta | 110 | 9623 | 9633.9 | 9648 | 110 | 110 | 152 | 204 | 3 | 3 | 6 | 7.42 | 299 | 28.12 | 1380 | 110 | 110 | 9325 | 8260 | 204 | 204 |
| Telugu | te | 110 | 9474 | 9487.26 | 9510 | 110 | 110 | 139 | 154 | 7 | 3 | 10 | 20.58 | 386 | 38.16 | 1436 | 110 | 109 | 9107 | 8056 | 154 | 165 |

## 2. Unpaired Full Dev Split Summary (111 Examples in 9 Languages, 110 in Telugu)

| language | code | examples | exact_full_tokens_min | exact_full_tokens_mean | exact_full_tokens_max | exact_support_4096 | exact_support_8192 | pack_4096_max_gap | pack_8192_max_gap | examples_subst_collision | examples_ambig_only_collision | examples_any_collision | exact_tokens_lost_subst_mean | exact_tokens_lost_subst_max | exact_tokens_lost_strict_mean | exact_tokens_lost_strict_max | usable_8192_subst_filter | usable_8192_strict_filter | usable_min_tokens_subst | usable_min_tokens_strict | pack_8192_subst_max_gap | pack_8192_strict_max_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | 111 | 8725 | 8736.55 | 8750 | 111 | 111 | 79 | 200 | 8 | 3 | 11 | 30.46 | 1220 | 39.16 | 1220 | 110 | 110 | 7520 | 7520 | 672 | 672 |
| Gujarati | gu | 111 | 10342 | 10355.15 | 10371 | 111 | 111 | 104 | 167 | 5 | 3 | 8 | 22.99 | 1258 | 41.64 | 1522 | 111 | 111 | 9102 | 8835 | 167 | 167 |
| Hindi | hi | 111 | 9920 | 9933.65 | 9952 | 111 | 111 | 136 | 169 | 9 | 3 | 12 | 26.5 | 636 | 45.97 | 1322 | 111 | 111 | 9298 | 8612 | 169 | 215 |
| Kannada | kn | 111 | 10142 | 10153.71 | 10175 | 111 | 111 | 106 | 159 | 10 | 2 | 12 | 39.5 | 1218 | 54.77 | 1485 | 111 | 111 | 8940 | 8669 | 246 | 246 |
| Malayalam | ml | 111 | 11347 | 11361.92 | 11381 | 111 | 111 | 128 | 168 | 4 | 4 | 8 | 12.34 | 375 | 37.57 | 1576 | 111 | 111 | 10991 | 9788 | 168 | 168 |
| Marathi | mr | 111 | 8011 | 8020.41 | 8035 | 111 | 0 | 117 | 181 | 8 | 4 | 12 | 25.56 | 1085 | 41.29 | 1129 | 0 | 0 | 6937 | 6893 | 1255 | 1299 |
| Odia | or | 111 | 10692 | 10704.79 | 10725 | 111 | 111 | 118 | 199 | 7 | 1 | 8 | 39.3 | 1248 | 41.47 | 1248 | 111 | 111 | 9458 | 9458 | 199 | 199 |
| Punjabi | pa | 111 | 9815 | 9828.23 | 9845 | 111 | 111 | 115 | 192 | 7 | 3 | 10 | 24.78 | 807 | 43.01 | 1343 | 111 | 111 | 9024 | 8484 | 192 | 192 |
| Tamil | ta | 111 | 9623 | 9633.88 | 9648 | 111 | 111 | 152 | 204 | 3 | 3 | 6 | 7.35 | 299 | 27.86 | 1380 | 111 | 111 | 9325 | 8260 | 204 | 204 |
| Telugu | te | 110 | 9474 | 9487.26 | 9510 | 110 | 110 | 139 | 154 | 7 | 3 | 10 | 20.58 | 386 | 38.16 | 1436 | 110 | 109 | 9107 | 8056 | 154 | 165 |

## 3. Cross-Lingual Short/Ambiguous Classification Check (QID `5726a9ed5951b619008f7969`, Answer='three')

| code | answer_text | codepoints | graphemes | akshars | sarvam_tokens | classification |
| --- | --- | --- | --- | --- | --- | --- |
| bn | তিন | 3 | 2 | 2 | 1 | ambiguous |
| gu | ત્રણ | 4 | 3 | 2 | 1 | ambiguous |
| hi | तीन | 3 | 2 | 2 | 1 | ambiguous |
| kn | ಮೂರು | 4 | 2 | 2 | 1 | ambiguous |
| ml | മൂന്ന് | 6 | 3 | 2 | 1 | ambiguous |
| mr | तीन | 3 | 2 | 2 | 1 | ambiguous |
| or | ତିନୋଟି | 6 | 3 | 3 | 1 | substantive |
| pa | ਤਿੰਨ | 4 | 2 | 2 | 1 | ambiguous |
| ta | மூன்று | 6 | 3 | 2 | 1 | ambiguous |
| te | మూడు | 4 | 2 | 2 | 1 | ambiguous |

## 4. Complete-Prompt Evidence Position Offset Verification (18 Aligned Passage Groups × 10 Languages × 3 Positions @ 4,096)

| requested_position_pct | checks | all_intact | actual_min | actual_mean | actual_max |
| --- | --- | --- | --- | --- | --- |
| 10 | 180 | True | 4.9 | 10.17 | 14.94 |
| 50 | 180 | True | 43.66 | 49.92 | 56.76 |
| 90 | 180 | True | 84.1 | 90.02 | 94.56 |
