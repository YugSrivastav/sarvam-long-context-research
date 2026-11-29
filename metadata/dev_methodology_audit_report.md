# Second-Stage Development Methodology & Capacity Audit

- **Generated (UTC):** `2026-11-25T13:01:55Z`
- **Script:** `src/audit_dev_methodology.py`
- **Tokenizer:** `sarvamai/sarvam-1` (`normalizer=None`, `add_bos_token=True`, `add_eos_token=False`, `vocab_size=68096`)
- **Preprocessing tested:** `unicodedata.normalize('NFC', ' '.join(text.split()))`

## Task A — Complete-Prompt Capacity (Train + Dev, Evidence Included Once)

| language | code | dev_examples | max_complete_tokens_min | max_complete_tokens_median | max_complete_tokens_mean | max_complete_tokens_max | support_4096_count | support_8192_count | shortfall_8192_count | worst_shortfall_8192_tokens | whole_doc_pack_8192_max_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | 111 | 8725 | 8736.0 | 8736.55 | 8750 | 111 | 111 | 0 | 0 | 320 |
| Gujarati | gu | 111 | 10342 | 10355.0 | 10355.15 | 10371 | 111 | 111 | 0 | 0 | 83 |
| Hindi | hi | 111 | 9920 | 9933.0 | 9933.65 | 9952 | 111 | 111 | 0 | 0 | 114 |
| Kannada | kn | 111 | 10142 | 10152.0 | 10153.71 | 10175 | 111 | 111 | 0 | 0 | 273 |
| Malayalam | ml | 111 | 11347 | 11361.0 | 11361.92 | 11381 | 111 | 111 | 0 | 0 | 39 |
| Marathi | mr | 111 | 8011 | 8020.0 | 8020.41 | 8035 | 111 | 0 | 111 | 181 | 181 |
| Odia | or | 111 | 10692 | 10704.0 | 10704.79 | 10725 | 111 | 111 | 0 | 0 | 76 |
| Punjabi | pa | 111 | 9815 | 9827.0 | 9828.23 | 9845 | 111 | 111 | 0 | 0 | 243 |
| Tamil | ta | 111 | 9623 | 9634.0 | 9633.88 | 9648 | 111 | 111 | 0 | 0 | 58 |
| Telugu | te | 110 | 9474 | 9487.0 | 9487.26 | 9510 | 110 | 110 | 0 | 0 | 146 |

## Task B — Answer Contamination & Usable Capacity After Filtering

| language | code | dev_examples | short_answers_lt4_chars | evidence_substring_match | evidence_substring_mismatch_preserved | examples_with_substantive_collision | total_substantive_collisions | examples_with_any_boundary_collision | total_any_boundary_collisions | mean_tokens_lost_substantive | max_tokens_lost_substantive | mean_tokens_lost_any | max_tokens_lost_any | usable_4096_after_subst_filter | usable_8192_after_subst_filter | usable_8192_after_any_filter | usable_min_tokens_after_subst_filter |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | 111 | 6 | 84 | 27 | 8 | 11 | 11 | 15 | 30.3 | 1212 | 38.9 | 1212 | 111 | 110 | 110 | 7520 |
| Gujarati | gu | 111 | 6 | 83 | 28 | 6 | 13 | 8 | 15 | 36.5 | 1512 | 41.4 | 1512 | 111 | 111 | 111 | 8835 |
| Hindi | hi | 111 | 7 | 82 | 29 | 8 | 9 | 12 | 19 | 24.3 | 632 | 45.6 | 1312 | 111 | 111 | 111 | 9298 |
| Kannada | kn | 111 | 6 | 99 | 12 | 11 | 18 | 12 | 19 | 52.5 | 1475 | 54.4 | 1475 | 111 | 111 | 111 | 8669 |
| Malayalam | ml | 111 | 6 | 53 | 58 | 5 | 9 | 8 | 13 | 26.4 | 1566 | 37.3 | 1566 | 111 | 111 | 111 | 9788 |
| Marathi | mr | 111 | 7 | 92 | 19 | 8 | 11 | 12 | 19 | 25.4 | 1077 | 40.9 | 1119 | 111 | 0 | 0 | 6937 |
| Odia | or | 111 | 5 | 86 | 25 | 7 | 12 | 8 | 13 | 39.1 | 1242 | 41.2 | 1242 | 111 | 111 | 111 | 9458 |
| Punjabi | pa | 111 | 5 | 89 | 22 | 8 | 14 | 10 | 17 | 36.6 | 1333 | 42.7 | 1333 | 111 | 111 | 111 | 8484 |
| Tamil | ta | 111 | 6 | 71 | 40 | 4 | 8 | 6 | 12 | 19.6 | 1370 | 27.6 | 1370 | 111 | 111 | 111 | 8260 |
| Telugu | te | 110 | 6 | 66 | 44 | 8 | 12 | 10 | 14 | 33.4 | 1426 | 37.9 | 1426 | 110 | 109 | 109 | 8056 |

### Substantive Collisions by Distractor Passage Group

| distractor_passage_id | distractor_source | substantive_collision_events |
| --- | --- | --- |
| dev-03 | dev | 18 |
| dev-16 | dev | 17 |
| dev-02 | dev | 11 |
| dev-17 | dev | 9 |
| train-09 | train | 8 |
| train-12 | train | 8 |
| dev-07 | dev | 7 |
| dev-12 | dev | 7 |
| dev-18 | dev | 7 |
| train-05 | train | 7 |
| train-10 | train | 7 |
| train-15 | train | 6 |
| train-14 | train | 5 |

## Task C — Unicode Normalization Audit (Raw vs NFC)

| language | code | split | sample_question_id | raw_chars | nfc_chars | string_changed_by_nfc | raw_tokens | nfc_tokens | token_delta_raw_minus_nfc | ids_identical | first_diff_token_idx | raw_snippet_around_diff | nfc_snippet_around_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | train | 56cebf6aaab44d1400b889a1 | 727 | 735 | True | 220 | 189 | 31 | False | 21 | দ্রুত পদক্ষেপ নেও�� | দ্রুত পদক্ষেপ নেওয়া হবে। ভূম |
| Bengali | bn | dev | 572843304b864d1900164848 | 1739 | 1783 | True | 576 | 416 | 160 | False | 8 | ো বিশ্ববিদ্যালয় | ো বিশ্ববিদ্যালয়ের আশঙ্কা |
| Odia | or | train | 572823083acd2414000df569 | 686 | 691 | True | 248 | 227 | 21 | False | 90 | ଟୁଲଗୁଡ଼ | ଟୁଲଗୁଡ଼ିକର ଏକ ରେଞ୍ଜ |
| Odia | or | dev | 56bec2013aeaaa14008c9371 | 397 | 399 | True | 149 | 140 | 9 | False | 41 | ପ୍ଲେୟାରଗୁଡ଼ | ପ୍ଲେୟାରଗୁଡ଼ିକ (ଯେ |
| Punjabi | pa | train | 5726f288708984140094d6bd | 965 | 980 | True | 384 | 340 | 44 | False | 24 | ਜੰਗ ਵਿੱਚ ਸ਼ | ਜੰਗ ਵਿੱਚ ਸ਼ਾਮਲ ਦੇਸ਼ ਆਪਣੇ ਸ਼ |
| Punjabi | pa | dev | 572843304b864d1900164848 | 1947 | 1962 | True | 529 | 462 | 67 | False | 9 | ਵਿੱਚ, ਸ਼ | ਵਿੱਚ, ਸ਼ਿਕਾਗੋ ਯੂਨੀਵਰਸਿਟੀ ਨੂੰ ਡਰ |
| Hindi | hi | train | 572823083acd2414000df569 | 787 | 791 | True | 245 | 237 | 8 | False | 37 | सिस्टम सॉफ़्ट | सिस्टम सॉफ़्टवेयर से |
| Hindi | hi | dev | 56bec2013aeaaa14008c9371 | 482 | 482 | False | 151 | 151 | 0 | True | -1 |  |  |
| Malayalam | ml | train | 5725b56a38643c19005acba5 | 1649 | 1626 | True | 558 | 519 | 39 | False | 14 | പടയോട്ട | പടയോട്ടത്തിന് ശേഷം |
| Malayalam | ml | dev | 56bec2013aeaaa14008c9371 | 428 | 428 | False | 152 | 152 | 0 | True | -1 |  |  |
