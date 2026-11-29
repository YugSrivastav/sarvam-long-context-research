"""Audit the downloaded XQuAD-IN train split and combined train+dev distractor capacity.

Read-only with respect to raw datasets and existing experiment outputs.
Writes new audit metadata CSVs and a markdown report under metadata/.
"""

import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

LANGUAGES = {
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "or": "Odia",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
}

TRAIN_DIR = Path("data/raw/xquad_in_train")
DEV_DIR = Path("data/raw/xquad_in")
TEST_DIR = Path("data/raw/xquad_in_test")
META_DIR = Path("metadata")

OUT_TRAIN_CSV = META_DIR / "xquad_train_inventory.csv"
OUT_CAP_CSV = META_DIR / "dev_distractor_capacity.csv"
OUT_REPORT_MD = META_DIR / "xquad_train_audit_report.md"


def norm_raw(text: str) -> str:
    return " ".join(str(text).split())


def norm_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", norm_raw(text))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def load_split(root: Path, code: str, split: str) -> tuple[dict, list[dict]]:
    path = root / f"xquad_{code}_{split}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, data["examples"]


def validate_schema(data: dict, examples: list[dict], expected_lang: str) -> dict:
    top_keys = sorted(data.keys())
    expected_top = ["canary", "examples"]
    expected_ex_keys = ["answers", "context", "id", "lang", "question", "title"]
    expected_ans_keys = ["answer_start", "text"]

    bad_examples = 0
    bad_answers = 0
    empty_text_fields = 0
    non_empty_titles = 0
    answer_start_values = set()

    for ex in examples:
        if sorted(ex.keys()) != expected_ex_keys or ex.get("lang") != expected_lang:
            bad_examples += 1
        if not str(ex.get("id", "")).strip() or not str(ex.get("context", "")).strip() or not str(ex.get("question", "")).strip():
            empty_text_fields += 1
        if str(ex.get("title", "")).strip():
            non_empty_titles += 1

        ans = ex.get("answers")
        if not isinstance(ans, list) or len(ans) != 1 or not isinstance(ans[0], dict):
            bad_answers += 1
        else:
            if sorted(ans[0].keys()) != expected_ans_keys or not str(ans[0].get("text", "")).strip():
                bad_answers += 1
            answer_start_values.add(ans[0].get("answer_start"))

    schema_ok = (
        top_keys == expected_top
        and bad_examples == 0
        and bad_answers == 0
        and empty_text_fields == 0
    )

    return {
        "schema_ok": schema_ok,
        "top_keys": ",".join(top_keys),
        "bad_examples": bad_examples,
        "bad_answers": bad_answers,
        "empty_text_fields": empty_text_fields,
        "non_empty_titles": non_empty_titles,
        "answer_start_values": ",".join(str(x) for x in sorted(answer_start_values)),
    }


def extract_passages(examples: list[dict]) -> dict:
    """Group examples by raw and NFC-normalized unique passages."""
    raw_groups = defaultdict(list)
    nfc_groups = defaultdict(list)
    raw_texts = {}
    nfc_texts = {}
    example_to_nfc_hash = {}

    for ex in examples:
        qid = str(ex["id"])
        r_text = norm_raw(ex["context"])
        n_text = norm_nfc(ex["context"])
        r_hash = sha256_text(r_text)
        n_hash = sha256_text(n_text)
        raw_texts[r_hash] = r_text
        nfc_texts[n_hash] = n_text
        raw_groups[r_hash].append(qid)
        nfc_groups[n_hash].append(qid)
        example_to_nfc_hash[qid] = n_hash

    return {
        "raw_groups": raw_groups,
        "nfc_groups": nfc_groups,
        "raw_texts": raw_texts,
        "nfc_texts": nfc_texts,
        "example_to_nfc_hash": example_to_nfc_hash,
    }


def main() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer_path = Path(
        hf_hub_download(
            repo_id="sarvamai/sarvam-1",
            filename="tokenizer.json",
            local_files_only=True,
        )
    )
    tok = Tokenizer.from_file(str(tokenizer_path))
    tok_sha256 = sha256_file(tokenizer_path)

    def tok_len(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False).ids)

    train_rows = []
    capacity_rows = []

    train_id_sets = {}
    train_passage_groups = {}
    dev_passage_groups_raw = {}
    combined_passage_groups = {}
    dev_id_sets = {}

    for code, language in LANGUAGES.items():
        train_data, train_ex = load_split(TRAIN_DIR, code, "train")
        _, dev_ex = load_split(DEV_DIR, code, "dev")
        _, test_ex = load_split(TEST_DIR, code, "test")

        schema_info = validate_schema(train_data, train_ex, code)

        tr_p = extract_passages(train_ex)
        dv_p = extract_passages(dev_ex)
        ts_p = extract_passages(test_ex)

        tr_ids = [str(x["id"]) for x in train_ex]
        dv_ids = [str(x["id"]) for x in dev_ex]
        ts_ids = [str(x["id"]) for x in test_ex]

        tr_id_counts = Counter(tr_ids)
        duplicate_tr_ids = sum(n > 1 for n in tr_id_counts.values())

        train_id_sets[code] = set(tr_ids)
        dev_id_sets[code] = set(dv_ids)

        tr_groups_set = {frozenset(qids) for qids in tr_p["nfc_groups"].values()}
        dv_groups_set = {frozenset(qids) for qids in dv_p["nfc_groups"].values()}
        train_passage_groups[code] = tr_groups_set
        dev_passage_groups_raw[code] = dv_groups_set
        combined_passage_groups[code] = tr_groups_set | dv_groups_set

        # Overlap checks with dev and test
        qid_ovlp_dev = len(set(tr_ids) & set(dv_ids))
        qid_ovlp_test = len(set(tr_ids) & set(ts_ids))

        nfc_ovlp_dev = len(set(tr_p["nfc_texts"]) & set(dv_p["nfc_texts"]))
        nfc_ovlp_test = len(set(tr_p["nfc_texts"]) & set(ts_p["nfc_texts"]))

        raw_ovlp_dev = len(set(tr_p["raw_texts"]) & set(dv_p["raw_texts"]))
        raw_ovlp_test = len(set(tr_p["raw_texts"]) & set(ts_p["raw_texts"]))

        repeated_group_across_train_dev = len(tr_groups_set & dv_groups_set)

        # Token counts per unique train passage (raw whitespace-collapsed and NFC)
        tr_raw_toks = {h: tok_len(txt) for h, txt in tr_p["raw_texts"].items()}
        tr_nfc_toks = {h: tok_len(txt) for h, txt in tr_p["nfc_texts"].items()}

        # Token counts per unique dev passage (raw and NFC)
        dv_raw_toks = {h: tok_len(txt) for h, txt in dv_p["raw_texts"].items()}
        dv_nfc_toks = {h: tok_len(txt) for h, txt in dv_p["nfc_texts"].items()}

        tr_nfc_vals = list(tr_nfc_toks.values())
        tr_raw_vals = list(tr_raw_toks.values())
        dv_nfc_vals = list(dv_nfc_toks.values())
        dv_raw_vals = list(dv_raw_toks.values())

        tr_q_per_p = [len(v) for v in tr_p["nfc_groups"].values()]

        train_rows.append(
            {
                "language": language,
                "code": code,
                "examples": len(train_ex),
                "unique_question_ids": len(set(tr_ids)),
                "duplicate_question_ids": duplicate_tr_ids,
                "unique_passages_raw": len(tr_p["raw_texts"]),
                "unique_passages_nfc": len(tr_p["nfc_texts"]),
                "q_per_passage_min": min(tr_q_per_p),
                "q_per_passage_max": max(tr_q_per_p),
                "total_passage_tokens_nfc": sum(tr_nfc_vals),
                "avg_passage_tokens_nfc": round(sum(tr_nfc_vals) / len(tr_nfc_vals), 2),
                "min_passage_tokens_nfc": min(tr_nfc_vals),
                "max_passage_tokens_nfc": max(tr_nfc_vals),
                "total_passage_tokens_raw": sum(tr_raw_vals),
                "avg_passage_tokens_raw": round(sum(tr_raw_vals) / len(tr_raw_vals), 2),
                "min_passage_tokens_raw": min(tr_raw_vals),
                "max_passage_tokens_raw": max(tr_raw_vals),
                "qid_overlap_dev": qid_ovlp_dev,
                "qid_overlap_test": qid_ovlp_test,
                "nfc_passage_overlap_dev": nfc_ovlp_dev,
                "nfc_passage_overlap_test": nfc_ovlp_test,
                "raw_passage_overlap_dev": raw_ovlp_dev,
                "raw_passage_overlap_test": raw_ovlp_test,
                "repeated_groups_train_dev": repeated_group_across_train_dev,
                **schema_info,
            }
        )

        # Combined train + dev distractor capacity excluding each dev example's evidence passage
        total_tr_nfc = sum(tr_nfc_vals)
        total_dv_nfc = sum(dv_nfc_vals)
        total_tr_raw = sum(tr_raw_vals)
        total_dv_raw = sum(dv_raw_vals)

        # Map each dev example to its raw and nfc evidence passage hash
        per_ex_cap_nfc = []
        per_ex_cap_raw = []
        for ex in dev_ex:
            r_h = sha256_text(norm_raw(ex["context"]))
            n_h = sha256_text(norm_nfc(ex["context"]))
            cap_nfc = total_tr_nfc + total_dv_nfc - dv_nfc_toks[n_h]
            cap_raw = total_tr_raw + total_dv_raw - dv_raw_toks[r_h]
            per_ex_cap_nfc.append(cap_nfc)
            per_ex_cap_raw.append(cap_raw)

        s_nfc = pd.Series(per_ex_cap_nfc)
        s_raw = pd.Series(per_ex_cap_raw)

        combined_unique_passages = len(set(tr_p["nfc_texts"]) | set(dv_p["nfc_texts"]))

        capacity_rows.append(
            {
                "language": language,
                "code": code,
                "train_unique_passages": len(tr_p["nfc_texts"]),
                "dev_unique_passages": len(dv_p["nfc_texts"]),
                "combined_unique_passages": combined_unique_passages,
                "distractor_passages_per_dev_ex": combined_unique_passages - 1,
                "train_tokens_nfc": total_tr_nfc,
                "dev_tokens_nfc": total_dv_nfc,
                "combined_tokens_nfc": total_tr_nfc + total_dv_nfc,
                "dev_ex_distractor_tokens_min_nfc": int(s_nfc.min()),
                "dev_ex_distractor_tokens_median_nfc": round(float(s_nfc.median()), 1),
                "dev_ex_distractor_tokens_mean_nfc": round(float(s_nfc.mean()), 2),
                "dev_ex_distractor_tokens_max_nfc": int(s_nfc.max()),
                "dev_ex_ge_8000_distractor_tokens_nfc": int((s_nfc >= 8000).sum()),
                "train_tokens_raw": total_tr_raw,
                "dev_tokens_raw": total_dv_raw,
                "combined_tokens_raw": total_tr_raw + total_dv_raw,
                "dev_ex_distractor_tokens_min_raw": int(s_raw.min()),
                "dev_ex_distractor_tokens_median_raw": round(float(s_raw.median()), 1),
                "dev_ex_distractor_tokens_mean_raw": round(float(s_raw.mean()), 2),
                "dev_ex_distractor_tokens_max_raw": int(s_raw.max()),
                "dev_ex_ge_8000_distractor_tokens_raw": int((s_raw >= 8000).sum()),
            }
        )

    common_train_ids = set.intersection(*train_id_sets.values())
    common_train_groups = set.intersection(*train_passage_groups.values())
    common_dev_ids = set.intersection(*dev_id_sets.values())
    common_combined_groups = set.intersection(*combined_passage_groups.values())
    common_dev_groups_restricted = set.intersection(
        *[
            {frozenset(g & common_dev_ids) for g in groups if (g & common_dev_ids)}
            for groups in dev_passage_groups_raw.values()
        ]
    )

    df_train = pd.DataFrame(train_rows)
    df_cap = pd.DataFrame(capacity_rows)

    df_train.to_csv(OUT_TRAIN_CSV, index=False)
    df_cap.to_csv(OUT_CAP_CSV, index=False)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report_lines = [
        "# XQuAD-IN Train Split & Combined Train+Dev Distractor Capacity Audit",
        "",
        f"- **Generated (UTC):** `{now_utc}`",
        "- **Script:** `src/audit_xquad_train.py`",
        f"- **Tokenizer:** `sarvamai/sarvam-1` (`tokenizer.json`, SHA-256: `{tok_sha256}`)",
        "",
        "## 1. Cross-Language Alignment & Integrity Summary",
        "",
        f"- **Train examples per language:** {sorted(df_train['examples'].unique().tolist())}",
        f"- **Train common question IDs across all 10 languages:** {len(common_train_ids)}",
        f"- **Train common passage groups across all 10 languages:** {len(common_train_groups)}",
        f"- **Dev common question IDs across all 10 languages:** {len(common_dev_ids)}",
        f"- **Dev common passage groups restricted to the {len(common_dev_ids)} common dev IDs:** {len(common_dev_groups_restricted)}",
        f"- **Combined train+dev common full-set passage groups across all 10 languages:** {len(common_combined_groups)} (20 train + 17 full-set dev; the 18th dev passage aligns on the {len(common_dev_ids)} common dev IDs)",
        f"- **Schema consistency passed (all 10 languages):** {bool(df_train['schema_ok'].all())}",
        f"- **Max question-ID overlap (train vs dev / train vs test):** {int(df_train['qid_overlap_dev'].max())} / {int(df_train['qid_overlap_test'].max())}",
        f"- **Max NFC passage overlap (train vs dev / train vs test):** {int(df_train['nfc_passage_overlap_dev'].max())} / {int(df_train['nfc_passage_overlap_test'].max())}",
        f"- **Max raw passage overlap (train vs dev / train vs test):** {int(df_train['raw_passage_overlap_dev'].max())} / {int(df_train['raw_passage_overlap_test'].max())}",
        f"- **Repeated passage groups across train+dev:** {int(df_train['repeated_groups_train_dev'].max())}",
        "",
        "## 2. Train Split Inventory (Sarvam-1 Tokens)",
        "",
        df_to_markdown(
            df_train[
                [
                    "language",
                    "code",
                    "examples",
                    "unique_passages_nfc",
                    "total_passage_tokens_nfc",
                    "avg_passage_tokens_nfc",
                    "max_passage_tokens_nfc",
                    "total_passage_tokens_raw",
                    "schema_ok",
                ]
            ]
        ),
        "",
        "## 3. Combined Train + Dev Unique Distractor-Token Capacity (Excluding Evidence Passage)",
        "",
        df_to_markdown(
            df_cap[
                [
                    "language",
                    "code",
                    "combined_unique_passages",
                    "distractor_passages_per_dev_ex",
                    "train_tokens_nfc",
                    "dev_tokens_nfc",
                    "dev_ex_distractor_tokens_min_nfc",
                    "dev_ex_distractor_tokens_mean_nfc",
                    "dev_ex_distractor_tokens_max_nfc",
                    "dev_ex_ge_8000_distractor_tokens_nfc",
                    "train_tokens_raw",
                    "dev_tokens_raw",
                    "dev_ex_distractor_tokens_min_raw",
                ]
            ]
        ),
        "",
        "> **Note on NFC vs Raw Tokenization:** Raw `xquad_{bn,or,pa}_*.json` files contain non-NFC Unicode sequences. NFC-normalized counts reflect canonical Unicode composition; raw counts match unnormalized whitespace-collapsed text as stored on disk (consistent with `metadata/unique_passage_audit.csv`).",
        "",
    ]
    OUT_REPORT_MD.write_text("\n".join(report_lines), encoding="utf-8")

    print("=== TRAIN INVENTORY ===")
    print(df_train.to_string(index=False))
    print("\n=== COMBINED TRAIN+DEV DISTRACTOR CAPACITY ===")
    print(df_cap.to_string(index=False))
    print(f"\nCommon train IDs: {len(common_train_ids)}")
    print(f"Common train passage groups: {len(common_train_groups)}")
    print(f"Common dev passage groups (on {len(common_dev_ids)} common dev IDs): {len(common_dev_groups_restricted)}")
    print(f"Saved: {OUT_TRAIN_CSV}, {OUT_CAP_CSV}, {OUT_REPORT_MD}")


if __name__ == "__main__":
    main()
