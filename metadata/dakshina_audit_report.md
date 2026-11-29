# Dakshina Selective Extraction, Passage Audit & Cross-Dataset Contamination Report

- **Generated (UTC):** `2026-11-25T14:00:00Z`
- **Script:** `src/audit_dakshina.py`
- **Download URL:** `https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar`
- **Version / License:** `1.0` / `CC BY-SA 4.0`
- **Citation:** Roark et al. (LREC 2020), *Processing South Asian Languages Written in the Latin Script: the Dakshina Dataset* (`2020.lrec-1.294`)

## 1. Provenance & Checksums

| artifact | language | path | bytes | sha256 |
| --- | --- | --- | --- | --- |
| dakshina_dataset_v1.0.tar | all_12 | data/raw/dakshina/dakshina_dataset_v1.0.tar | 2008340480 | 83530bec211893d9df429298f42e63c350c25ad56f9f5172f85edb0575ee5b03 |
| bn.wiki-filt.train.text.sorted.tsv.gz | Bengali | data/raw/dakshina/bn/native_script_wikipedia/bn.wiki-filt.train.text.sorted.tsv.gz | 52729583 | 55d9a0ea62c571e0cbc49aa8bc36b4956b5dcf5a27bf15ff216d9fdd26dae234 |
| bn.wiki-filt.train.info.sorted.tsv.gz | Bengali | data/raw/dakshina/bn/native_script_wikipedia/bn.wiki-filt.train.info.sorted.tsv.gz | 12889553 | c21f4ca3fdd3dd89ab702056c97b76df553bd06215f831ab066293c92d50530a |
| bn.wiki-filt.valid.info.sorted.tsv.gz | Bengali | data/raw/dakshina/bn/native_script_wikipedia/bn.wiki-filt.valid.info.sorted.tsv.gz | 391604 | af8a450fba2f9491a66b7672168bdfa556c325cc90ef056efff14164de79db8a |
| bn.wiki-full.urls.tsv.gz | Bengali | data/raw/dakshina/bn/native_script_wikipedia/bn.wiki-full.urls.tsv.gz | 12928018 | 7eb408725ff031753fb5f110ed6fd9a8fc5fb9eadb784c1b3a0fa0f6236137fa |
| hi.wiki-filt.train.text.sorted.tsv.gz | Hindi | data/raw/dakshina/hi/native_script_wikipedia/hi.wiki-filt.train.text.sorted.tsv.gz | 66886834 | 8267f20c674b7d34ee3e0378b26e33c6da947b2294322aa3f0c2590461a91e64 |
| hi.wiki-filt.train.info.sorted.tsv.gz | Hindi | data/raw/dakshina/hi/native_script_wikipedia/hi.wiki-filt.train.info.sorted.tsv.gz | 15218020 | 6755fa99fb408e094c40082f94a5dcd4037b81c356c7131f7103573e25cbf487 |
| hi.wiki-filt.valid.info.sorted.tsv.gz | Hindi | data/raw/dakshina/hi/native_script_wikipedia/hi.wiki-filt.valid.info.sorted.tsv.gz | 352494 | e8c44c5ef76e6159c5e1aa97fbd24c929f758d265d9e502990aacec4845ddd94 |
| hi.wiki-full.urls.tsv.gz | Hindi | data/raw/dakshina/hi/native_script_wikipedia/hi.wiki-full.urls.tsv.gz | 9704260 | 3d6031607253f3f1553aceb51d4a2312dd5570fc6a3cb1716a133a877ef8516d |
| ta.wiki-filt.train.text.sorted.tsv.gz | Tamil | data/raw/dakshina/ta/native_script_wikipedia/ta.wiki-filt.train.text.sorted.tsv.gz | 68847884 | 1d9685752522666d1b14677dd8b214cc1af0a7b9f1e4a1d866fbc38753c86128 |
| ta.wiki-filt.train.info.sorted.tsv.gz | Tamil | data/raw/dakshina/ta/native_script_wikipedia/ta.wiki-filt.train.info.sorted.tsv.gz | 18366031 | 7d96560fb8cbd2f2714f01278c719898bc3d56e7dc9009d5e3749bde7a01cbcd |
| ta.wiki-filt.valid.info.sorted.tsv.gz | Tamil | data/raw/dakshina/ta/native_script_wikipedia/ta.wiki-filt.valid.info.sorted.tsv.gz | 429091 | 754d603170bd5c15a87e4e681826a800ebd1c9462ec0ee5b5a1137fc9870cf50 |
| ta.wiki-full.urls.tsv.gz | Tamil | data/raw/dakshina/ta/native_script_wikipedia/ta.wiki-full.urls.tsv.gz | 8745465 | 3abcb079c30ad99d9159a7b43ffac063ed015ce5dc6fc5914c495bc1df52aad8 |

## 2. Dakshina Native-Script Wikipedia Audit Summary

| language | code | train_rows | valid_rows | key_set_mismatches | positional_line_swaps | include_false_rows | include_true_rows | nfc_changed_rows | train_unique_pages | train_inc1_unique_pages | valid_unique_pages | train_valid_page_overlap | train_urls_matched | valid_urls_matched | raw_order_pid | raw_order_sec | raw_order_str | raw_order_sent | min_sec_str_sent_idx | raw_sections | string_index_gaps | sentence_index_gaps | reconstructed_passages_all | total_tokens_all | tokens_all_min | tokens_all_median | tokens_all_mean | tokens_all_p90 | tokens_all_max | passages_ge100_toks | tokens_ge100 | passages_100_1000_toks | tokens_100_1000 | tokens_100_1000_median | clean_passages_ge100_after_xquad_filter | clean_tokens_ge100_after_xquad_filter | clean_passages_100_1000_after_xquad_filter | clean_tokens_100_1000_after_xquad_filter | supports_12288 | supports_16384 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | 1155810 | 34654 | 0 | 2242 | 260665 | 895145 | 0 | 50381 | 47640 | 1502 | 0 | 50381 | 1502 | asc | asc | asc | mixed | 0/0/0 | 145142 | 12507 | 37251 | 194900 | 21768718 | 1 | 66.0 | 111.69 | 256 | 11674 | 69546 | 16365779 | 69057 | 15685212 | 178.0 | 69440 | 16327143 | 68952 | 15647662 | True | True |
| Hindi | hi | 1388414 | 31551 | 0 | 4446 | 323410 | 1065004 | 0 | 86835 | 79823 | 2102 | 0 | 86835 | 2102 | asc | asc | asc | mixed | 0/0/0 | 176766 | 23285 | 39076 | 239127 | 27750716 | 1 | 53.0 | 116.05 | 284 | 17376 | 77295 | 21950467 | 75530 | 19297377 | 195.0 | 65767 | 17902745 | 64462 | 15929785 | True | True |
| Tamil | ta | 1607286 | 36687 | 0 | 3168 | 462889 | 1144397 | 0 | 85157 | 83423 | 2022 | 0 | 85157 | 2022 | asc | asc | asc | mixed | 0/0/0 | 205223 | 27992 | 59679 | 292894 | 27358211 | 1 | 56.0 | 93.41 | 209 | 5299 | 86298 | 18797433 | 85727 | 18013041 | 165.0 | 86298 | 18797433 | 85727 | 18013041 | True | True |

## 3. Cross-Dataset Contamination vs XQuAD-IN (train, dev, test)

| language | code | xquad_split | xquad_unique_passages | dakshina_passages_checked | exact_nfc_matches | substring_matches_ge40ch | ngram_8_matches | ngram_2x5_matches | ngram_matches_8g_or_2x5g | total_flagged_passages | total_flagged_page_ids |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bengali | bn | train | 20 | 194900 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Bengali | bn | dev | 18 | 194900 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Bengali | bn | test | 240 | 194900 | 0 | 0 | 0 | 9 | 9 | 9 | 9 |
| Hindi | hi | train | 20 | 239127 | 0 | 0 | 0 | 8 | 8 | 8 | 6 |
| Hindi | hi | dev | 18 | 239127 | 0 | 0 | 0 | 42 | 42 | 42 | 41 |
| Hindi | hi | test | 240 | 239127 | 0 | 0 | 10 | 1934 | 1934 | 1934 | 1643 |
| Tamil | ta | train | 20 | 292894 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tamil | ta | dev | 18 | 292894 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tamil | ta | test | 240 | 292894 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## 4. Deterministic 10-Question Pilot Sample (Distinct Aligned Passage Groups, Seed 20261125)

| pilot_slot | question_id | passage_group_hash16 | bn_answer | hi_answer | ta_answer | bn_ev_substr | hi_ev_substr | ta_ev_substr | seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5730b6592461fd1900a9cfcf | 0c54d3f5ff8ffc94 | ব্রিটিশ | ब्रिटेन | பிரிட்டிஷ் | True | True | True | 20261125 |
| 2 | 56bec2013aeaaa14008c9375 | 28bd6922ec7d2f31 | 10 | 10 | 10 | True | True | True | 20261125 |
| 3 | 57291beb1d04691400779056 | 3d19e49de16a8b2e | ক্ষুদ্র-শিল্পোৎপাদন | छोटे स्तर के मैन्युफ़ैक्चरिंग उद्योग से | சிறிய அளவிலான உற்பத்தி | False | False | False | 20261125 |
| 4 | 5733d249d058e614000b6331 | 66181a5061ee5dd9 | উইলিয়াম পিট | विलियम पिट | வில்லியம் பிட் | True | True | True | 20261125 |
| 5 | 56f89a959b226e1400dd0ca1 | 7ffe2fa06211e90f | অনুপুঙ্খ বিচারবিবেচনা করার জন্য প্রকাশ করা। | जांच-परख का अवसर मिले. | கவனமாக ஆய்வுசெய்யப்பட வேண்டும் என்பதற்காக. | False | False | False | 20261125 |
| 6 | 5729f1fcaf94a219006aa6d5 | 9c32b3a3530a97c9 | প্রথম শ্রেণীর MHC অণু | क्लास I वाले एमएचसी अणुओं की | கிளாஸ் I MHC மூலக்கூறுகள் | True | False | False | 20261125 |
| 7 | 56d9c5e7dc89441400fdb7dc | a2d17540396aa3f7 | পিছিয়ে থাকার | निचले पायदान पर आने का | பின்தங்கிய நிலை | False | False | True | 20261125 |
| 8 | 5729fb003f37b31900478627 | da648179cd0350a3 | হরমোনের মাত্রা কমে যাওয়া | हॉर्मोन के स्तर में कमी | ஹார்மோன் நிலைகள் குறைவது | False | False | True | 20261125 |
| 9 | 57108c95b654c5140001f979 | e6c5c345b125fa29 | নিউ রশেল | न्यू रोशैल | நியூ ரோசெல் | True | True | True | 20261125 |
| 10 | 56e7578a37bdd419002c3eab | f13b92f3ece271c2 | মা-বাবার মতো সাধারণ শৃঙ্খলা পরায়ণতা | माता-पिता के अनुशासन में दिए जाने वाले सामान्य दंड | பெற்றோரின் இயல்பான ஒழுங்கு நடவடிக்கைகள் | False | False | False | 20261125 |
