"""Audit Dakshina text_freq semantics, Hindi 5-gram false positives, and build
the clean, provenance-preserving Dakshina distractor pools for bn, hi, ta.

Outputs:
  - metadata/dakshina_text_freq_audit.csv
  - metadata/dakshina_contamination_detailed.csv
  - metadata/dakshina_policy_report.md
  - data/clean/dakshina/{bn,hi,ta}.jsonl

Read-only with respect to raw datasets and existing experiment outputs.
Never prints XQuAD test text.
"""

import gzip
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

LANGS = {"bn": "Bengali", "hi": "Hindi", "ta": "Tamil"}
DAKSHINA_DIR = Path("data/raw/dakshina")
XQUAD_DIRS = {
    "train": Path("data/raw/xquad_in_train"),
    "dev": Path("data/raw/xquad_in"),
    "test": Path("data/raw/xquad_in_test"),
}
CLEAN_DIR = Path("data/clean/dakshina")
META_DIR = Path("metadata")

RARE_5GRAM_MAX_DF = 20
MIN_PASSAGE_TOKENS = 100
MAX_PASSAGE_TOKENS = 1000

OUT_TF_CSV = META_DIR / "dakshina_text_freq_audit.csv"
OUT_CONTAM_CSV = META_DIR / "dakshina_contamination_detailed.csv"
OUT_REPORT_MD = META_DIR / "dakshina_policy_report.md"


def norm_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(str(text).split()))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def load_xquad_passages(code: str) -> dict[str, list[str]]:
    out = {}
    for split, root in XQUAD_DIRS.items():
        exs = json.loads((root / f"xquad_{code}_{split}.json").read_text(encoding="utf-8"))["examples"]
        seen = {}
        for ex in exs:
            txt = norm_nfc(ex["context"])
            seen[sha256_text(txt)] = txt
        out[split] = list(seen.values())
    return out


def reconstruct_passages(pages_data: dict, urls_map: dict) -> list[dict]:
    passages = []
    for pid in sorted(pages_data.keys()):
        items = sorted(pages_data[pid], key=lambda x: (x[0], x[1], x[2]))
        rev_id, base_url, rev_url = urls_map.get(pid, ("", "", ""))
        cur_sec = cur_str = cur_sent = None
        cur_title = ""
        cur_texts = []
        run_idx = 0

        def flush():
            nonlocal run_idx
            if cur_texts:
                text = " ".join(cur_texts)
                passages.append(
                    {
                        "doc_id": f"dak-{pid}-s{cur_sec}-r{run_idx}",
                        "page_id": pid,
                        "revision_id": rev_id,
                        "base_url": base_url,
                        "url_with_revision_id": rev_url,
                        "section_index": cur_sec,
                        "run_index": run_idx,
                        "section_title": cur_title,
                        "text": text,
                        "sha256": sha256_text(text),
                    }
                )
                run_idx += 1

        for sec_idx, str_idx, sent_idx, sec_title, txt in items:
            if cur_sec is None:
                cur_sec, cur_str, cur_sent, cur_title, cur_texts = sec_idx, str_idx, sent_idx, sec_title, [txt]
            elif sec_idx == cur_sec and ((str_idx == cur_str and sent_idx == cur_sent + 1) or (str_idx == cur_str + 1 and sent_idx == 0)):
                cur_str, cur_sent = str_idx, sent_idx
                cur_texts.append(txt)
            else:
                flush()
                if sec_idx != cur_sec:
                    run_idx = 0
                cur_sec, cur_str, cur_sent, cur_title, cur_texts = sec_idx, str_idx, sent_idx, sec_title, [txt]
        flush()
    return passages


def main() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(
        hf_hub_download("sarvamai/sarvam-1", filename="tokenizer.json", local_files_only=True)
    )

    tf_rows = []
    contam_rows = []

    for code, lang in LANGS.items():
        print(f"Processing {lang} ({code})...", flush=True)
        base = DAKSHINA_DIR / code / "native_script_wikipedia"

        urls_map = {}
        with gzip.open(base / f"{code}.wiki-full.urls.tsv.gz", "rt", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 4:
                    urls_map[int(parts[0])] = (parts[1], parts[2], parts[3])

        # Load info titles keyed by 4-tuple index
        info_titles = {}
        with gzip.open(base / f"{code}.wiki-filt.train.info.sorted.tsv.gz", "rt", encoding="utf-8") as fi:
            for line in fi:
                pi = line.rstrip("\n").split("\t", 13)
                info_titles[(int(pi[0]), int(pi[1]), int(pi[2]), int(pi[3]))] = norm_nfc(pi[13])

        inc1_tf1 = 0
        inc1_tfgt1 = 0
        inc0_tf1 = 0
        inc0_tfgt1 = 0

        pages_all_inc1 = defaultdict(list)
        pages_tf1_inc1 = defaultdict(list)

        with gzip.open(base / f"{code}.wiki-filt.train.text.sorted.tsv.gz", "rt", encoding="utf-8") as ft:
            for line in ft:
                pt = line.rstrip("\n").split("\t", 6)
                pid, sec, sidx, sent = int(pt[0]), int(pt[1]), int(pt[2]), int(pt[3])
                inc, tf = pt[4], int(pt[5])
                if inc != "1":
                    if tf == 1:
                        inc0_tf1 += 1
                    else:
                        inc0_tfgt1 += 1
                    continue

                if tf == 1:
                    inc1_tf1 += 1
                else:
                    inc1_tfgt1 += 1

                txt = norm_nfc(pt[6])
                title = info_titles[(pid, sec, sidx, sent)]
                pages_all_inc1[pid].append((sec, sidx, sent, title, txt))
                if tf == 1:
                    pages_tf1_inc1[pid].append((sec, sidx, sent, title, txt))

        passages_all = reconstruct_passages(pages_all_inc1, urls_map)
        passages_tf1 = reconstruct_passages(pages_tf1_inc1, urls_map)

        def tokenize_and_stats(ps: list[dict]):
            texts = [p["text"] for p in ps]
            lens = []
            for i in range(0, len(texts), 4096):
                lens.extend(len(e.ids) for e in tok.encode_batch(texts[i : i + 4096], add_special_tokens=False))
            for p, l in zip(ps, lens):
                p["tokens"] = l
            ge100 = [p for p in ps if p["tokens"] >= MIN_PASSAGE_TOKENS]
            band = [p for p in ps if MIN_PASSAGE_TOKENS <= p["tokens"] <= MAX_PASSAGE_TOKENS]
            return len(ps), sum(p["tokens"] for p in ps), len(ge100), sum(p["tokens"] for p in ge100), len(band), sum(p["tokens"] for p in band)

        all_stats = tokenize_and_stats(passages_all)
        tf1_stats = tokenize_and_stats(passages_tf1)

        tf_rows.append(
            {
                "language": lang,
                "code": code,
                "inc1_tf1_rows": inc1_tf1,
                "inc1_tfgt1_rows": inc1_tfgt1,
                "inc0_tf1_rows": inc0_tf1,
                "inc0_tfgt1_rows": inc0_tfgt1,
                "inc1_all_passages": all_stats[0],
                "inc1_all_100_1000_passages": all_stats[4],
                "inc1_all_100_1000_tokens": all_stats[5],
                "inc1_tf1_passages": tf1_stats[0],
                "inc1_tf1_100_1000_passages": tf1_stats[4],
                "inc1_tf1_100_1000_tokens": tf1_stats[5],
            }
        )

        # Compute Dakshina 5-gram document frequency across reconstructed passages (for IDF-aware overlap distinction)
        df_5gram = Counter()
        passage_5grams = []
        passage_8grams = []
        for p in passages_tf1:
            ws = p["text"].casefold().split()
            g5 = word_ngrams(ws, 5)
            g8 = word_ngrams(ws, 8)
            passage_5grams.append(g5)
            passage_8grams.append(g8)
            for g in g5:
                df_5gram[g] += 1

        # Cross-dataset contamination audit against XQuAD train, dev, test
        xquad = load_xquad_passages(code)
        distinctive_flagged_pages = set()
        for split_name, x_passages in xquad.items():
            x_hashes = {sha256_text(xp) for xp in x_passages}
            x_cf_list = [xp.casefold() for xp in x_passages if len(xp) >= 40]
            max_x_len = max((len(x) for x in x_cf_list), default=0)
            x_5grams = set()
            x_8grams = set()
            for xp in x_passages:
                ws = xp.casefold().split()
                x_5grams |= word_ngrams(ws, 5)
                x_8grams |= word_ngrams(ws, 8)

            exact_p = substr_p = eight_p = raw2x5_p = rare2x5_p = generic_only_p = 0
            distinctive_pages = set()
            generic_only_pages = set()
            raw_flagged_pages = set()

            for p, g5, g8 in zip(passages_tf1, passage_5grams, passage_8grams):
                ptxt = p["text"]
                hit_exact = p["sha256"] in x_hashes
                hit_sub = False
                if not hit_exact and len(ptxt) >= 40:
                    p_cf = ptxt.casefold()
                    lp = len(p_cf)
                    for x_cf in x_cf_list:
                        lx = len(x_cf)
                        if (lp >= lx and x_cf in p_cf) or (lp <= max_x_len and lx >= lp and p_cf in x_cf):
                            hit_sub = True
                            break
                m8 = g8 & x_8grams
                m5 = g5 & x_5grams
                rare5 = {g for g in m5 if df_5gram[g] <= RARE_5GRAM_MAX_DF}

                if hit_exact:
                    exact_p += 1
                if hit_sub:
                    substr_p += 1
                if m8:
                    eight_p += 1
                if len(m5) >= 2:
                    raw2x5_p += 1
                if len(rare5) >= 2:
                    rare2x5_p += 1

                is_distinctive = hit_exact or hit_sub or bool(m8) or (len(rare5) >= 2)
                is_raw_any = hit_exact or hit_sub or bool(m8) or (len(m5) >= 2)

                if is_raw_any:
                    raw_flagged_pages.add(p["page_id"])
                if is_distinctive:
                    distinctive_pages.add(p["page_id"])
                elif is_raw_any:
                    generic_only_p += 1
                    generic_only_pages.add(p["page_id"])

            distinctive_flagged_pages |= distinctive_pages
            contam_rows.append(
                {
                    "language": lang,
                    "code": code,
                    "xquad_split": split_name,
                    "dakshina_passages_checked": len(passages_tf1),
                    "exact_nfc_passages": exact_p,
                    "substring_ge40_passages": substr_p,
                    "ngram_8_passages": eight_p,
                    "raw_2x5gram_passages": raw2x5_p,
                    "distinctive_2x5gram_df_le20_passages": rare2x5_p,
                    "generic_5gram_only_passages": generic_only_p,
                    "distinctive_excluded_page_ids": len(distinctive_pages),
                    "generic_only_retained_page_ids": len(generic_only_pages - distinctive_pages),
                    "raw_old_rule_page_ids": len(raw_flagged_pages),
                }
            )

        # Write clean provenance-preserving Dakshina pool JSONL (100-1000 tokens, excluding distinctive overlaps)
        out_jsonl = CLEAN_DIR / f"{code}.jsonl"
        kept = 0
        kept_tokens = 0
        with out_jsonl.open("w", encoding="utf-8") as out_f:
            for p in passages_tf1:
                if not (MIN_PASSAGE_TOKENS <= p["tokens"] <= MAX_PASSAGE_TOKENS):
                    continue
                if p["page_id"] in distinctive_flagged_pages:
                    continue
                out_f.write(json.dumps(p, ensure_ascii=False) + "\n")
                kept += 1
                kept_tokens += p["tokens"]
        print(f"  Saved {out_jsonl}: {kept} passages, {kept_tokens} tokens (excluded {len(distinctive_flagged_pages)} distinctive pages)")

    df_tf = pd.DataFrame(tf_rows)
    df_cont = pd.DataFrame(contam_rows)
    df_tf.to_csv(OUT_TF_CSV, index=False)
    df_cont.to_csv(OUT_CONTAM_CSV, index=False)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = [
        "# Dakshina `text_freq` Policy & Detailed Cross-Dataset Contamination Report",
        "",
        f"- **Generated (UTC):** `{now_utc}`",
        "- **Script:** `src/audit_dakshina_policy.py`",
        f"- **Distinctive 5-gram DF threshold:** `<= {RARE_5GRAM_MAX_DF}` Dakshina passages",
        f"- **Usable distractor token band:** `[{MIN_PASSAGE_TOKENS}, {MAX_PASSAGE_TOKENS}]` Sarvam-1 tokens",
        "",
        "## 1. `text_freq` Audit (`include_bool=1` vs `include_bool=0`)",
        "",
        df_to_markdown(df_tf),
        "",
        "## 2. Detailed Cross-Dataset Overlap (Exact, 8-Gram, Distinctive Rare 5-Gram vs Generic 5-Gram)",
        "",
        df_to_markdown(df_cont),
        "",
    ]
    OUT_REPORT_MD.write_text("\n".join(report), encoding="utf-8")
    print("\n=== TEXT_FREQ AUDIT ===")
    print(df_tf.to_string(index=False))
    print("\n=== DETAILED CONTAMINATION ===")
    print(df_cont.to_string(index=False))


if __name__ == "__main__":
    main()
