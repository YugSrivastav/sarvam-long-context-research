"""Independent audit of selective Dakshina native-script Wikipedia files (bn, hi, ta)
and cross-dataset contamination check against XQuAD-IN (train, dev, test).

Covers Tasks 2 (provenance), 3 (Dakshina audit), 4 (contamination), and 5 (pilot 10-Q selection).
Read-only with respect to raw datasets and existing outputs. Never prints XQuAD test text.
"""

import gzip
import hashlib
import json
import random
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

LANGS = {"bn": "Bengali", "hi": "Hindi", "ta": "Tamil"}
DAKSHINA_DIR = Path("data/raw/dakshina")
TAR_PATH = DAKSHINA_DIR / "dakshina_dataset_v1.0.tar"
XQUAD_DIRS = {
    "train": Path("data/raw/xquad_in_train"),
    "dev": Path("data/raw/xquad_in"),
    "test": Path("data/raw/xquad_in_test"),
}
META_DIR = Path("metadata")

PILOT_SEED = 20261125

OUT_PROV_CSV = META_DIR / "dakshina_provenance.csv"
OUT_AUDIT_CSV = META_DIR / "dakshina_audit_summary.csv"
OUT_CONTAM_CSV = META_DIR / "dakshina_xquad_contamination.csv"
OUT_PILOT10_CSV = META_DIR / "pilot_10_questions_design.csv"
OUT_REPORT_MD = META_DIR / "dakshina_audit_report.md"


def norm_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(str(text).split()))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def word_ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_xquad_passages(code: str) -> dict[str, list[str]]:
    out = {}
    for split, root in XQUAD_DIRS.items():
        path = root / f"xquad_{code}_{split}.json"
        exs = json.loads(path.read_text(encoding="utf-8"))["examples"]
        seen = {}
        for ex in exs:
            txt = norm_nfc(ex["context"])
            seen[sha256_text(txt)] = txt
        out[split] = list(seen.values())
    return out


def main() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = Path(
        hf_hub_download("sarvamai/sarvam-1", filename="tokenizer.json", local_files_only=True)
    )
    tok = Tokenizer.from_file(str(tok_path))

    # 1. Provenance & checksums
    prov_rows = [
        {
            "artifact": "dakshina_dataset_v1.0.tar",
            "language": "all_12",
            "path": str(TAR_PATH),
            "bytes": TAR_PATH.stat().st_size,
            "sha256": sha256_file(TAR_PATH),
        }
    ]
    for code, lang in LANGS.items():
        base = DAKSHINA_DIR / code / "native_script_wikipedia"
        for fname in [
            f"{code}.wiki-filt.train.text.sorted.tsv.gz",
            f"{code}.wiki-filt.train.info.sorted.tsv.gz",
            f"{code}.wiki-filt.valid.info.sorted.tsv.gz",
            f"{code}.wiki-full.urls.tsv.gz",
        ]:
            p = base / fname
            if not p.exists():
                raise FileNotFoundError(f"Missing extracted Dakshina file: {p}")
            prov_rows.append(
                {
                    "artifact": fname,
                    "language": lang,
                    "path": str(p),
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
    df_prov = pd.DataFrame(prov_rows)
    df_prov.to_csv(OUT_PROV_CSV, index=False)

    audit_rows = []
    contam_rows = []

    for code, lang in LANGS.items():
        print(f"\nAuditing Dakshina {lang} ({code})...", flush=True)
        base = DAKSHINA_DIR / code / "native_script_wikipedia"
        tr_text_p = base / f"{code}.wiki-filt.train.text.sorted.tsv.gz"
        tr_info_p = base / f"{code}.wiki-filt.train.info.sorted.tsv.gz"
        va_info_p = base / f"{code}.wiki-filt.valid.info.sorted.tsv.gz"
        urls_p = base / f"{code}.wiki-full.urls.tsv.gz"

        # Load URLs mapping: page_id -> (revision_id, base_url, url_with_rev)
        urls_map = {}
        with gzip.open(urls_p, "rt", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 4:
                    pid_int = int(parts[0])
                    urls_map[pid_int] = (parts[1], parts[2], parts[3])

        # Load valid page IDs and row count
        valid_rows = 0
        valid_pages = set()
        with gzip.open(va_info_p, "rt", encoding="utf-8") as f:
            for line in f:
                valid_rows += 1
                pid_int = int(line.split("\t", 1)[0])
                valid_pages.add(pid_int)

        # Stream train text + info to verify exact key-set alignment, ordering, and collect include_bool=1 rows
        train_rows = 0
        positional_swaps = 0
        include_false_rows = 0
        nfc_changed_rows = 0
        min_sec_idx = None
        min_str_idx = None
        min_sent_idx = None

        raw_pid_desc_ok = True
        raw_pid_asc_ok = True
        raw_sec_desc_ok = True
        raw_sec_asc_ok = True
        raw_str_desc_ok = True
        raw_str_asc_ok = True
        raw_sent_asc_within_str = True
        raw_sent_desc_within_str = True
        prev_key = None

        t_keys = Counter()
        i_keys = Counter()
        all_train_pages = set()
        pages_data = defaultdict(list)  # page_id -> list of (sec_idx, str_idx, sent_idx, sec_title, text) for include_bool=1

        with gzip.open(tr_text_p, "rt", encoding="utf-8") as ft, gzip.open(tr_info_p, "rt", encoding="utf-8") as fi:
            for lt, li in zip(ft, fi):
                train_rows += 1
                pt = lt.rstrip("\n").split("\t", 6)
                pi = li.rstrip("\n").split("\t", 13)
                if len(pt) != 7 or len(pi) != 14:
                    raise ValueError(f"Unexpected column count in {code}: text={len(pt)}, info={len(pi)}")
                t_keys[tuple(pt[:6])] += 1
                i_keys[tuple(pi[:6])] += 1
                if pt[:6] != pi[:6]:
                    positional_swaps += 1

                pid = int(pt[0])
                sec_idx = int(pt[1])
                str_idx = int(pt[2])
                sent_idx = int(pt[3])
                inc_bool = pt[4]
                all_train_pages.add(pid)
                if inc_bool.lower() not in ("true", "1"):
                    include_false_rows += 1
                    continue

                if min_sec_idx is None or sec_idx < min_sec_idx:
                    min_sec_idx = sec_idx
                if min_str_idx is None or str_idx < min_str_idx:
                    min_str_idx = str_idx
                if min_sent_idx is None or sent_idx < min_sent_idx:
                    min_sent_idx = sent_idx

                if prev_key is not None:
                    p_pid, p_sec, p_str, p_sent = prev_key
                    if pid > p_pid:
                        raw_pid_desc_ok = False
                    elif pid < p_pid:
                        raw_pid_asc_ok = False
                    else:
                        if sec_idx > p_sec:
                            raw_sec_desc_ok = False
                        elif sec_idx < p_sec:
                            raw_sec_asc_ok = False
                        else:
                            if str_idx > p_str:
                                raw_str_desc_ok = False
                            elif str_idx < p_str:
                                raw_str_asc_ok = False
                            else:
                                if sent_idx < p_sent:
                                    raw_sent_asc_within_str = False
                                elif sent_idx > p_sent:
                                    raw_sent_desc_within_str = False
                prev_key = (pid, sec_idx, str_idx, sent_idx)

                raw_txt = " ".join(pt[6].split())
                nfc_txt = norm_nfc(pt[6])
                if raw_txt != nfc_txt:
                    nfc_changed_rows += 1
                sec_title = norm_nfc(pi[13])
                pages_data[pid].append((sec_idx, str_idx, sent_idx, sec_title, nfc_txt))

            leftover_t = sum(1 for _ in ft)
            leftover_i = sum(1 for _ in fi)
            assert leftover_t == 0 and leftover_i == 0

        key_set_mismatches = 0 if (t_keys == i_keys and sum(v > 1 for v in t_keys.values()) == 0) else 1
        train_pages = all_train_pages
        train_inc1_pages = set(pages_data.keys())
        train_valid_overlap = len(train_pages & valid_pages)
        train_urls_matched = sum(1 for p in train_pages if p in urls_map)
        valid_urls_matched = sum(1 for p in valid_pages if p in urls_map)

        # Reconstruct strictly contiguous section-level passages (ascending sort)
        passages = []  # list of dicts: page_id, sec_idx, run_idx, sec_title, text, rev_id, url
        raw_sections = set()
        str_gaps = 0
        sent_gaps = 0

        for pid in sorted(pages_data.keys()):
            items = sorted(pages_data[pid], key=lambda x: (x[0], x[1], x[2]))
            rev_id, base_url, rev_url = urls_map.get(pid, ("", "", ""))
            cur_sec = None
            cur_str = None
            cur_sent = None
            cur_title = ""
            cur_texts = []
            run_idx = 0

            def flush_run():
                nonlocal run_idx
                if cur_texts:
                    passages.append(
                        {
                            "page_id": pid,
                            "section_index": cur_sec,
                            "run_index": run_idx,
                            "section_title": cur_title,
                            "revision_id": rev_id,
                            "base_url": base_url,
                            "text": " ".join(cur_texts),
                        }
                    )
                    run_idx += 1

            for sec_idx, str_idx, sent_idx, sec_title, txt in items:
                raw_sections.add((pid, sec_idx))
                if cur_sec is None:
                    cur_sec, cur_str, cur_sent, cur_title = sec_idx, str_idx, sent_idx, sec_title
                    cur_texts = [txt]
                    continue

                if sec_idx != cur_sec:
                    flush_run()
                    cur_sec, cur_str, cur_sent, cur_title = sec_idx, str_idx, sent_idx, sec_title
                    run_idx = 0
                    cur_texts = [txt]
                elif str_idx == cur_str:
                    if sent_idx != cur_sent + 1:
                        sent_gaps += 1
                        flush_run()
                        cur_texts = [txt]
                    else:
                        cur_texts.append(txt)
                    cur_sent = sent_idx
                elif str_idx == cur_str + 1 and sent_idx == min_sent_idx:
                    # Contiguous next block starting at sentence 0
                    cur_str = str_idx
                    cur_sent = sent_idx
                    cur_texts.append(txt)
                else:
                    if str_idx > cur_str + 1:
                        str_gaps += 1
                    else:
                        sent_gaps += 1
                    flush_run()
                    cur_str, cur_sent = str_idx, sent_idx
                    cur_texts = [txt]

            flush_run()

        # Batch tokenize all reconstructed contiguous passages
        texts_list = [p["text"] for p in passages]
        tok_lens = []
        for i in range(0, len(texts_list), 4096):
            encs = tok.encode_batch(texts_list[i : i + 4096], add_special_tokens=False)
            tok_lens.extend(len(e.ids) for e in encs)
        for p, tl in zip(passages, tok_lens):
            p["tokens"] = tl

        s_all = pd.Series(tok_lens)
        usable_passages = [p for p in passages if 100 <= p["tokens"] <= 1000]
        s_usable = pd.Series([p["tokens"] for p in usable_passages]) if usable_passages else pd.Series(dtype=int)
        ge100_passages = [p for p in passages if p["tokens"] >= 100]
        s_ge100 = pd.Series([p["tokens"] for p in ge100_passages]) if ge100_passages else pd.Series(dtype=int)

        # Task 4: Cross-dataset contamination vs XQuAD (train, dev, test)
        xquad = load_xquad_passages(code)
        flagged_pages_by_split = {}
        for split_name, x_passages in xquad.items():
            x_hashes = {sha256_text(xp): xp for xp in x_passages}
            x_cf_list = [xp.casefold() for xp in x_passages if len(xp) >= 40]
            max_x_cf_len = max((len(x) for x in x_cf_list), default=0)
            x_5grams = set()
            x_8grams = set()
            for xp in x_passages:
                ws = xp.casefold().split()
                x_5grams |= word_ngrams(ws, 5)
                x_8grams |= word_ngrams(ws, 8)

            exact_hits = 0
            substr_hits = 0
            ngram_8_hits = 0
            ngram_2x5_hits = 0
            ngram_hits = 0
            flagged_passages = set()
            flagged_pages = set()

            for idx, p in enumerate(passages):
                ptxt = p["text"]
                ph = sha256_text(ptxt)
                hit_exact = ph in x_hashes
                hit_sub = False
                if not hit_exact and len(ptxt) >= 40:
                    p_cf = ptxt.casefold()
                    lp = len(p_cf)
                    for x_cf in x_cf_list:
                        lx = len(x_cf)
                        if (lp >= lx and x_cf in p_cf) or (lp <= max_x_cf_len and lx >= lp and p_cf in x_cf):
                            hit_sub = True
                            break
                p_ws = ptxt.casefold().split()
                hit_8 = bool(word_ngrams(p_ws, 8) & x_8grams)
                hit_5 = len(word_ngrams(p_ws, 5) & x_5grams) >= 2
                hit_ng = hit_8 or hit_5

                if hit_exact:
                    exact_hits += 1
                if hit_sub:
                    substr_hits += 1
                if hit_8:
                    ngram_8_hits += 1
                if hit_5:
                    ngram_2x5_hits += 1
                if hit_ng:
                    ngram_hits += 1
                if hit_exact or hit_sub or hit_ng:
                    flagged_passages.add(idx)
                    flagged_pages.add(p["page_id"])

            flagged_pages_by_split[split_name] = flagged_pages
            contam_rows.append(
                {
                    "language": lang,
                    "code": code,
                    "xquad_split": split_name,
                    "xquad_unique_passages": len(x_passages),
                    "dakshina_passages_checked": len(passages),
                    "exact_nfc_matches": exact_hits,
                    "substring_matches_ge40ch": substr_hits,
                    "ngram_8_matches": ngram_8_hits,
                    "ngram_2x5_matches": ngram_2x5_hits,
                    "ngram_matches_8g_or_2x5g": ngram_hits,
                    "total_flagged_passages": len(flagged_passages),
                    "total_flagged_page_ids": len(flagged_pages),
                }
            )

        all_flagged_pages = set.union(*flagged_pages_by_split.values())
        clean_ge100 = [p for p in ge100_passages if p["page_id"] not in all_flagged_pages]
        clean_usable_100_1000 = [p for p in usable_passages if p["page_id"] not in all_flagged_pages]
        clean_ge100_toks = sum(p["tokens"] for p in clean_ge100)
        clean_100_1000_toks = sum(p["tokens"] for p in clean_usable_100_1000)

        audit_rows.append(
            {
                "language": lang,
                "code": code,
                "train_rows": train_rows,
                "valid_rows": valid_rows,
                "key_set_mismatches": key_set_mismatches,
                "positional_line_swaps": positional_swaps,
                "include_false_rows": include_false_rows,
                "include_true_rows": train_rows - include_false_rows,
                "nfc_changed_rows": nfc_changed_rows,
                "train_unique_pages": len(train_pages),
                "train_inc1_unique_pages": len(train_inc1_pages),
                "valid_unique_pages": len(valid_pages),
                "train_valid_page_overlap": train_valid_overlap,
                "train_urls_matched": train_urls_matched,
                "valid_urls_matched": valid_urls_matched,
                "raw_order_pid": "asc" if raw_pid_asc_ok else ("desc" if raw_pid_desc_ok else "mixed"),
                "raw_order_sec": "asc" if raw_sec_asc_ok else ("desc" if raw_sec_desc_ok else "mixed"),
                "raw_order_str": "asc" if raw_str_asc_ok else ("desc" if raw_str_desc_ok else "mixed"),
                "raw_order_sent": "asc" if raw_sent_asc_within_str else ("desc" if raw_sent_desc_within_str else "mixed"),
                "min_sec_str_sent_idx": f"{min_sec_idx}/{min_str_idx}/{min_sent_idx}",
                "raw_sections": len(raw_sections),
                "string_index_gaps": str_gaps,
                "sentence_index_gaps": sent_gaps,
                "reconstructed_passages_all": len(passages),
                "total_tokens_all": int(s_all.sum()),
                "tokens_all_min": int(s_all.min()),
                "tokens_all_median": round(float(s_all.median()), 1),
                "tokens_all_mean": round(float(s_all.mean()), 2),
                "tokens_all_p90": int(s_all.quantile(0.90)),
                "tokens_all_max": int(s_all.max()),
                "passages_ge100_toks": len(ge100_passages),
                "tokens_ge100": int(s_ge100.sum()),
                "passages_100_1000_toks": len(usable_passages),
                "tokens_100_1000": int(s_usable.sum()),
                "tokens_100_1000_median": round(float(s_usable.median()), 1) if len(s_usable) else 0,
                "clean_passages_ge100_after_xquad_filter": len(clean_ge100),
                "clean_tokens_ge100_after_xquad_filter": clean_ge100_toks,
                "clean_passages_100_1000_after_xquad_filter": len(clean_usable_100_1000),
                "clean_tokens_100_1000_after_xquad_filter": clean_100_1000_toks,
                "supports_12288": clean_100_1000_toks >= 12288,
                "supports_16384": clean_100_1000_toks >= 16384,
            }
        )

    # Task 5: Select 10 aligned dev questions from distinct passage groups across bn, hi, ta (compatible with Track A 8192)
    v2_col = pd.read_csv("metadata/dev_methodology_v2_collisions.csv") if Path("metadata/dev_methodology_v2_collisions.csv").exists() else None
    dev_bn = json.loads((XQUAD_DIRS["dev"] / "xquad_bn_dev.json").read_text(encoding="utf-8"))["examples"]
    dev_hi = json.loads((XQUAD_DIRS["dev"] / "xquad_hi_dev.json").read_text(encoding="utf-8"))["examples"]
    dev_ta = json.loads((XQUAD_DIRS["dev"] / "xquad_ta_dev.json").read_text(encoding="utf-8"))["examples"]
    dev_te = json.loads((XQUAD_DIRS["dev"] / "xquad_te_dev.json").read_text(encoding="utf-8"))["examples"]

    # Common IDs across all 10 languages (excluding te's missing ID)
    all_10_ids = set.intersection(
        *[
            {str(x["id"]) for x in json.loads((XQUAD_DIRS["dev"] / f"xquad_{c}_dev.json").read_text(encoding="utf-8"))["examples"]}
            for c in ["bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]
        ]
    )

    # Group common IDs by Hindi dev passage hash (18 distinct passage groups)
    p_groups = defaultdict(list)
    for ex in dev_hi:
        qid = str(ex["id"])
        if qid in all_10_ids:
            p_groups[sha256_text(norm_nfc(ex["context"]))].append(qid)

    # Exclude the single bn dev example whose Track A capacity drops below 8,192 after filtering (57266dd4f1498d1400e8df7b)
    # so every selected pilot question supports Track A 4K+8K and Track B 4K..16K in bn, hi, ta.
    bn_map = {str(x["id"]): x for x in dev_bn}
    hi_map = {str(x["id"]): x for x in dev_hi}
    ta_map = {str(x["id"]): x for x in dev_ta}
    ineligible_qids = {"57266dd4f1498d1400e8df7b"}

    rng = random.Random(PILOT_SEED)
    sorted_group_keys = sorted(p_groups.keys())
    selected_groups = rng.sample(sorted_group_keys, 10)
    pilot_rows = []
    for idx, gk in enumerate(sorted(selected_groups), start=1):
        qids = sorted(q for q in p_groups[gk] if q not in ineligible_qids)
        chosen_qid = rng.choice(qids)
        bn_ans = norm_nfc(bn_map[chosen_qid]["answers"][0]["text"])
        hi_ans = norm_nfc(hi_map[chosen_qid]["answers"][0]["text"])
        ta_ans = norm_nfc(ta_map[chosen_qid]["answers"][0]["text"])
        pilot_rows.append(
            {
                "pilot_slot": idx,
                "question_id": chosen_qid,
                "passage_group_hash16": gk[:16],
                "bn_answer": bn_ans,
                "hi_answer": hi_ans,
                "ta_answer": ta_ans,
                "bn_ev_substr": bn_ans.casefold() in norm_nfc(bn_map[chosen_qid]["context"]).casefold(),
                "hi_ev_substr": hi_ans.casefold() in norm_nfc(hi_map[chosen_qid]["context"]).casefold(),
                "ta_ev_substr": ta_ans.casefold() in norm_nfc(ta_map[chosen_qid]["context"]).casefold(),
                "seed": PILOT_SEED,
            }
        )

    df_audit = pd.DataFrame(audit_rows)
    df_contam = pd.DataFrame(contam_rows)
    df_pilot = pd.DataFrame(pilot_rows)

    df_audit.to_csv(OUT_AUDIT_CSV, index=False)
    df_contam.to_csv(OUT_CONTAM_CSV, index=False)
    df_pilot.to_csv(OUT_PILOT10_CSV, index=False)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = [
        "# Dakshina Selective Extraction, Passage Audit & Cross-Dataset Contamination Report",
        "",
        f"- **Generated (UTC):** `{now_utc}`",
        "- **Script:** `src/audit_dakshina.py`",
        "- **Download URL:** `https://storage.googleapis.com/gresearch/dakshina/dakshina_dataset_v1.0.tar`",
        "- **Version / License:** `1.0` / `CC BY-SA 4.0`",
        "- **Citation:** Roark et al. (LREC 2020), *Processing South Asian Languages Written in the Latin Script: the Dakshina Dataset* (`2020.lrec-1.294`)",
        "",
        "## 1. Provenance & Checksums",
        "",
        df_to_markdown(df_prov),
        "",
        "## 2. Dakshina Native-Script Wikipedia Audit Summary",
        "",
        df_to_markdown(df_audit),
        "",
        "## 3. Cross-Dataset Contamination vs XQuAD-IN (train, dev, test)",
        "",
        df_to_markdown(df_contam),
        "",
        "## 4. Deterministic 10-Question Pilot Sample (Distinct Aligned Passage Groups, Seed 20261125)",
        "",
        df_to_markdown(df_pilot),
        "",
    ]
    OUT_REPORT_MD.write_text("\n".join(report), encoding="utf-8")

    print("\n=== PROVENANCE ===")
    print(df_prov.to_string(index=False))
    print("\n=== DAKSHINA AUDIT SUMMARY ===")
    print(df_audit.to_string(index=False))
    print("\n=== CROSS-DATASET CONTAMINATION ===")
    print(df_contam.to_string(index=False))
    print("\n=== PILOT 10 QUESTIONS ===")
    print(df_pilot.to_string(index=False))


if __name__ == "__main__":
    main()
