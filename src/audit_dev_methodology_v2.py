"""Corrected second-stage methodology and capacity audit (v2).

Addresses all five Task 1 corrections without modifying v1 scripts or outputs:
  1. Script-neutral short/ambiguous answer classification (akshar clusters,
     Sarvam-1 tokens, numeric/lexical checks) with sensitivity reporting.
  2. Exact complete-prompt token-loss re-tokenization (including BOS, wrappers,
     separators, question, and instructions).
  3. Deterministic-seed aligned passage-group ordering and separate reporting of
     whole-passage packing capacity vs exact-token capacity.
  4. Separate paired (110 common IDs) and unpaired (all 111/110) reporting.
  5. Complete-prompt evidence start/end token offset verification relative to the
     document-context region (excluding header/BOS and question/footer).
"""

import hashlib
import json
import random
import re
import unicodedata
from collections import defaultdict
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

PACK_SEED = 20261125
PILOT_SELECT_SEED = 20261125

TRAIN_DIR = Path("data/raw/xquad_in_train")
DEV_DIR = Path("data/raw/xquad_in")
META_DIR = Path("metadata")

OUT_PAIRED_CSV = META_DIR / "dev_methodology_v2_paired.csv"
OUT_UNPAIRED_CSV = META_DIR / "dev_methodology_v2_unpaired.csv"
OUT_COLLISIONS_CSV = META_DIR / "dev_methodology_v2_collisions.csv"
OUT_POSITIONS_CSV = META_DIR / "dev_methodology_v2_evidence_positions.csv"
OUT_REPORT_MD = META_DIR / "dev_methodology_v2_report.md"

HEADER = (
    "Answer the question using only the provided documents. "
    "Give a concise answer directly from the documents. "
    'If the answer is not present in the documents, respond "Not found".\n\n'
    "Documents:\n"
)


def norm_raw(text: str) -> str:
    return " ".join(str(text).split())


def norm_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", norm_raw(text))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "M", "N")


def boundary_contains(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    h_cf = haystack.casefold()
    n_cf = needle.casefold()
    pattern = re.compile(re.escape(n_cf))
    n_len = len(h_cf)
    for m in pattern.finditer(h_cf):
        start, end = m.span()
        left_ok = start == 0 or not is_word_char(h_cf[start - 1])
        right_ok = end == n_len or not is_word_char(h_cf[end])
        if left_ok and right_ok:
            return True
    return False


def count_grapheme_clusters(text: str) -> int:
    """Count UAX#29-like base+mark clusters (excluding whitespace)."""
    s = "".join(text.split())
    if not s:
        return 0
    count = 0
    for ch in s:
        cat = unicodedata.category(ch)
        if cat[0] == "M" or ch in ("\u200c", "\u200d"):
            continue
        count += 1
    return max(1, count)


def count_akshar_clusters(text: str) -> int:
    """Count Indic orthographic clusters (virama/halant binds next consonant)."""
    s = "".join(text.split())
    if not s:
        return 0
    count = 0
    after_virama = False
    for ch in s:
        cat = unicodedata.category(ch)
        if unicodedata.combining(ch) == 9:  # Virama / Halant across Indic scripts
            after_virama = True
            continue
        if cat[0] == "M" or ch in ("\u200c", "\u200d"):
            continue
        if after_virama:
            after_virama = False
            continue
        count += 1
    return max(1, count)


def classify_answer(answer: str, tok: Tokenizer) -> dict:
    no_space = "".join(answer.split())
    codepoints = len(no_space)
    graphemes = count_grapheme_clusters(answer)
    akshars = count_akshar_clusters(answer)
    sarvam_tokens = len(tok.encode(answer, add_special_tokens=False).ids)
    words = len(answer.split())
    is_digits_only = bool(no_space) and all(
        unicodedata.category(c) == "Nd" for c in no_space
    )
    # Script-neutral ambiguity rule:
    # Ambiguous if <=2 akshar clusters, single word, and <=2 Sarvam tokens,
    # OR 1-2 digit pure numeric string.
    is_ambiguous = (
        (akshars <= 2 and words == 1 and sarvam_tokens <= 2)
        or (is_digits_only and codepoints <= 2)
    )
    return {
        "codepoints": codepoints,
        "graphemes": graphemes,
        "akshars": akshars,
        "sarvam_tokens": sarvam_tokens,
        "words": words,
        "is_digits_only": is_digits_only,
        "is_ambiguous": is_ambiguous,
    }


def df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = [
        "| " + " | ".join(str(val) for val in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def load_examples(root: Path, code: str, split: str) -> list[dict]:
    path = root / f"xquad_{code}_{split}.json"
    return json.loads(path.read_text(encoding="utf-8"))["examples"]


def build_aligned_passage_ids(all_train: dict, all_dev: dict) -> tuple[dict, dict, set]:
    common_dev_ids = set.intersection(
        *[{str(x["id"]) for x in exs} for exs in all_dev.values()]
    )

    def group_passages(examples_by_lang: dict, prefix: str, restrict_ids: set | None = None):
        ref_groups = defaultdict(list)
        for ex in examples_by_lang["hi"]:
            qid = str(ex["id"])
            if restrict_ids is not None and qid not in restrict_ids:
                continue
            p_hash = sha256_text(norm_nfc(ex["context"]))
            ref_groups[p_hash].append(qid)

        canonical_sigs = sorted(tuple(sorted(qids)) for qids in ref_groups.values())
        sig_to_pid = {
            sig: f"{prefix}-{idx:02d}"
            for idx, sig in enumerate(canonical_sigs, start=1)
        }

        lang_passages = {}
        lang_ex_to_pid = {}
        for code, exs in examples_by_lang.items():
            p_to_qids = defaultdict(list)
            p_hash_to_text = {}
            for ex in exs:
                qid = str(ex["id"])
                p_text = norm_nfc(ex["context"])
                p_hash = sha256_text(p_text)
                p_hash_to_text[p_hash] = p_text
                if restrict_ids is None or qid in restrict_ids:
                    p_to_qids[p_hash].append(qid)

            pid_to_text = {}
            ex_to_pid = {}
            for p_hash, p_text in p_hash_to_text.items():
                sig = tuple(sorted(p_to_qids[p_hash]))
                pid = sig_to_pid[sig]
                pid_to_text[pid] = p_text
                for ex in exs:
                    if sha256_text(norm_nfc(ex["context"])) == p_hash:
                        ex_to_pid[str(ex["id"])] = pid

            lang_passages[code] = pid_to_text
            lang_ex_to_pid[code] = ex_to_pid

        return lang_passages, lang_ex_to_pid

    train_passages, _ = group_passages(all_train, "train", None)
    dev_passages, dev_ex_to_pid = group_passages(all_dev, "dev", common_dev_ids)
    return train_passages, dev_passages, dev_ex_to_pid, common_dev_ids


def shuffled_distractor_order(all_pids: list[str], ev_pid: str, seed: int) -> list[str]:
    """Deterministic aligned distractor ordering shared across all 10 languages."""
    candidates = sorted(p for p in all_pids if p != ev_pid)
    digest = hashlib.sha256(f"{seed}:{ev_pid}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    rng.shuffle(candidates)
    return candidates


def format_doc(doc_id: str, passage_text: str) -> str:
    return f"[Document {doc_id}]\n{passage_text}"


def format_footer(question: str) -> str:
    return (
        f"\n\nQuestion: {question}\n"
        "Answer (concise phrase from the documents):"
    )


def format_complete_prompt(docs: list[tuple[str, str]], question: str) -> str:
    body = "\n\n".join(format_doc(doc_id, text) for doc_id, text in docs)
    return HEADER + body + format_footer(question)


def pack_whole_docs_to_budget(
    tok: Tokenizer,
    ev_doc: tuple[str, str],
    distractor_docs: list[tuple[str, str]],
    question: str,
    target_tokens: int,
    doc_tok_cache: dict[str, int] | None = None,
    sep_toks: int = 2,
) -> tuple[list[tuple[str, str]], int]:
    """Best-fit scan along deterministic aligned order without exceeding target_tokens."""
    chosen = [ev_doc]
    current_toks = len(tok.encode(format_complete_prompt(chosen, question), add_special_tokens=True).ids)
    if current_toks > target_tokens:
        return chosen, current_toks

    est_toks = current_toks
    for doc in distractor_docs:
        d_len = (
            doc_tok_cache[doc[0]]
            if doc_tok_cache is not None
            else len(tok.encode(format_doc(*doc), add_special_tokens=False).ids)
        )
        proj = est_toks + sep_toks + d_len
        if proj > target_tokens + 16:
            continue
        if proj <= target_tokens - 64:
            chosen.append(doc)
            est_toks = proj
            continue
        trial = chosen + [doc]
        trial_toks = len(tok.encode(format_complete_prompt(trial, question), add_special_tokens=True).ids)
        if trial_toks <= target_tokens:
            chosen = trial
            est_toks = trial_toks
            if target_tokens - est_toks <= 20:
                break

    exact_toks = len(tok.encode(format_complete_prompt(chosen, question), add_special_tokens=True).ids)
    while exact_toks > target_tokens and len(chosen) > 1:
        chosen.pop()
        exact_toks = len(tok.encode(format_complete_prompt(chosen, question), add_special_tokens=True).ids)
    return chosen, exact_toks


def verify_evidence_position(
    tok: Tokenizer,
    ev_doc: tuple[str, str],
    distractor_docs: list[tuple[str, str]],
    question: str,
    target_tokens: int,
    requested_pos_pct: int,
) -> dict:
    """Place whole evidence passage at requested_pos_pct inside document-context region and verify exact token offsets."""
    # Pack whole distractors up to target_tokens first
    chosen, _ = pack_whole_docs_to_budget(tok, ev_doc, distractor_docs, question, target_tokens)
    packed_distractors = [d for d in chosen if d[0] != ev_doc[0]]

    # Measure prefix-vs-suffix split by token count of distractors
    ev_str = format_doc(*ev_doc)
    ev_toks = len(tok.encode(ev_str, add_special_tokens=False).ids)
    d_strs = [format_doc(*d) for d in packed_distractors]
    d_tok_lens = [len(tok.encode(s, add_special_tokens=False).ids) for s in d_strs]
    total_d_toks = sum(d_tok_lens)
    desired_before_toks = round((total_d_toks + ev_toks) * requested_pos_pct / 100.0)

    # Find split index k (0..len(packed_distractors)) minimizing |prefix_toks - desired_before_toks|
    best_k = 0
    best_err = abs(0 - desired_before_toks)
    running = 0
    for k, dt in enumerate(d_tok_lens, start=1):
        running += dt
        err = abs(running - desired_before_toks)
        if err < best_err:
            best_err = err
            best_k = k

    ordered_docs = packed_distractors[:best_k] + [ev_doc] + packed_distractors[best_k:]
    body = "\n\n".join(format_doc(*d) for d in ordered_docs)
    footer = format_footer(question)
    complete_prompt = HEADER + body + footer

    # Exact token offsets via tokenizers Encoding.offsets (character -> token span)
    enc = tok.encode(complete_prompt, add_special_tokens=True)
    header_end_char = len(HEADER)
    body_end_char = header_end_char + len(body)

    ev_start_char = complete_prompt.find(ev_str, header_end_char, body_end_char)
    if ev_start_char < 0:
        raise ValueError(f"Evidence {ev_doc[0]} not located in body")
    ev_end_char = ev_start_char + len(ev_str)

    # Identify exact token indices covering document-context region and evidence span
    ctx_tok_indices = [
        i for i, (s, e) in enumerate(enc.offsets)
        if e > header_end_char and s < body_end_char and not (s == 0 and e == 0)
    ]
    ev_tok_indices = [
        i for i, (s, e) in enumerate(enc.offsets)
        if e > ev_start_char and s < ev_end_char and not (s == 0 and e == 0)
    ]
    ctx_start_tok = ctx_tok_indices[0]
    ctx_end_tok = ctx_tok_indices[-1] + 1
    ev_start_tok = ev_tok_indices[0]
    ev_end_tok = ev_tok_indices[-1] + 1

    ctx_tok_count = ctx_end_tok - ctx_start_tok
    actual_pos_pct = 100.0 * (ev_start_tok - ctx_start_tok) / ctx_tok_count
    decoded_ev_slice = tok.decode(enc.ids[ev_start_tok:ev_end_tok]).strip()
    ev_preserved = ev_doc[1] in decoded_ev_slice

    return {
        "complete_tokens": len(enc.ids),
        "context_tokens": ctx_tok_count,
        "context_start_token": ctx_start_tok,
        "context_end_token": ctx_end_tok,
        "evidence_start_token": ev_start_tok,
        "evidence_end_token": ev_end_tok,
        "requested_position_pct": requested_pos_pct,
        "actual_position_pct": round(actual_pos_pct, 2),
        "evidence_slice_intact": ev_preserved,
    }


def summarize_subset(records: list[dict], code: str, language: str) -> dict:
    df = pd.DataFrame(records)
    return {
        "language": language,
        "code": code,
        "examples": len(df),
        "exact_full_tokens_min": int(df["full_tokens"].min()),
        "exact_full_tokens_mean": round(float(df["full_tokens"].mean()), 2),
        "exact_full_tokens_max": int(df["full_tokens"].max()),
        "exact_support_4096": int((df["full_tokens"] >= 4096).sum()),
        "exact_support_8192": int((df["full_tokens"] >= 8192).sum()),
        "pack_4096_max_gap": int((4096 - df["pack_4096_tokens"]).max()),
        "pack_8192_max_gap": int((8192 - df["pack_8192_tokens"]).max()),
        "examples_subst_collision": int((df["subst_collisions"] > 0).sum()),
        "examples_ambig_only_collision": int(
            ((df["subst_collisions"] == 0) & (df["ambig_collisions"] > 0)).sum()
        ),
        "examples_any_collision": int(((df["subst_collisions"] + df["ambig_collisions"]) > 0).sum()),
        "exact_tokens_lost_subst_mean": round(float(df["tokens_lost_subst"].mean()), 2),
        "exact_tokens_lost_subst_max": int(df["tokens_lost_subst"].max()),
        "exact_tokens_lost_strict_mean": round(float(df["tokens_lost_strict"].mean()), 2),
        "exact_tokens_lost_strict_max": int(df["tokens_lost_strict"].max()),
        "usable_8192_subst_filter": int((df["clean_subst_tokens"] >= 8192).sum()),
        "usable_8192_strict_filter": int((df["clean_strict_tokens"] >= 8192).sum()),
        "usable_min_tokens_subst": int(df["clean_subst_tokens"].min()),
        "usable_min_tokens_strict": int(df["clean_strict_tokens"].min()),
        "pack_8192_subst_max_gap": int((8192 - df["pack_8192_subst_tokens"]).max()),
        "pack_8192_strict_max_gap": int((8192 - df["pack_8192_strict_tokens"]).max()),
    }


def main() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    tok_path = Path(
        hf_hub_download("sarvamai/sarvam-1", filename="tokenizer.json", local_files_only=True)
    )
    tok = Tokenizer.from_file(str(tok_path))

    all_train = {c: load_examples(TRAIN_DIR, c, "train") for c in LANGUAGES}
    all_dev = {c: load_examples(DEV_DIR, c, "dev") for c in LANGUAGES}
    train_p, dev_p, dev_ex_pid, common_dev_ids = build_aligned_passage_ids(all_train, all_dev)

    paired_summary = []
    unpaired_summary = []
    collision_rows = []
    position_rows = []

    # Select 1 representative aligned question per dev passage group (18 total) for position verification
    hi_rep_qids = {}
    for ex in all_dev["hi"]:
        qid = str(ex["id"])
        if qid in common_dev_ids:
            pid = dev_ex_pid["hi"][qid]
            if pid not in hi_rep_qids:
                hi_rep_qids[pid] = qid
    rep_qids = set(hi_rep_qids.values())

    sep_toks = len(tok.encode("\n\n", add_special_tokens=False).ids)
    for code, language in LANGUAGES.items():
        all_pool = {**train_p[code], **dev_p[code]}
        all_pids = list(all_pool.keys())
        doc_tok_cache = {
            pid: len(tok.encode(format_doc(pid, txt), add_special_tokens=False).ids)
            for pid, txt in all_pool.items()
        }
        per_ex_records = []

        for ex in all_dev[code]:
            qid = str(ex["id"])
            ev_pid = dev_ex_pid[code][qid]
            ev_text = dev_p[code][ev_pid]
            question = norm_nfc(ex["question"])
            answer = norm_nfc(ex["answers"][0]["text"])
            ans_meta = classify_answer(answer, tok)

            d_order = shuffled_distractor_order(all_pids, ev_pid, PACK_SEED)
            d_docs = [(pid, all_pool[pid]) for pid in d_order]
            ev_doc = (ev_pid, ev_text)

            full_prompt = format_complete_prompt([ev_doc] + d_docs, question)
            full_ids = tok.encode(full_prompt, add_special_tokens=True).ids
            assert full_ids[0] == 1 and full_ids.count(1) == 1
            full_toks = len(full_ids)

            _, pack_4096_toks = pack_whole_docs_to_budget(tok, ev_doc, d_docs, question, 4096, doc_tok_cache, sep_toks)
            _, pack_8192_toks = pack_whole_docs_to_budget(tok, ev_doc, d_docs, question, 8192, doc_tok_cache, sep_toks)

            subst_cols = []
            ambig_cols = []
            for pid in d_order:
                if boundary_contains(all_pool[pid], answer):
                    if ans_meta["is_ambiguous"]:
                        ambig_cols.append(pid)
                    else:
                        subst_cols.append(pid)
                    collision_rows.append(
                        {
                            "language": language,
                            "code": code,
                            "question_id": qid,
                            "in_common_110": qid in common_dev_ids,
                            "evidence_passage_id": ev_pid,
                            "distractor_passage_id": pid,
                            "answer_text": answer,
                            "classification": "ambiguous" if ans_meta["is_ambiguous"] else "substantive",
                            **ans_meta,
                        }
                    )

            clean_subst_docs = [d for d in d_docs if d[0] not in subst_cols]
            clean_strict_docs = [d for d in d_docs if d[0] not in subst_cols and d[0] not in ambig_cols]

            if subst_cols:
                clean_subst_toks = len(
                    tok.encode(format_complete_prompt([ev_doc] + clean_subst_docs, question), add_special_tokens=True).ids
                )
                _, pack_8192_subst_toks = pack_whole_docs_to_budget(tok, ev_doc, clean_subst_docs, question, 8192, doc_tok_cache, sep_toks)
            else:
                clean_subst_toks = full_toks
                pack_8192_subst_toks = pack_8192_toks

            if ambig_cols:
                clean_strict_toks = len(
                    tok.encode(format_complete_prompt([ev_doc] + clean_strict_docs, question), add_special_tokens=True).ids
                )
                _, pack_8192_strict_toks = pack_whole_docs_to_budget(tok, ev_doc, clean_strict_docs, question, 8192, doc_tok_cache, sep_toks)
            else:
                clean_strict_toks = clean_subst_toks
                pack_8192_strict_toks = pack_8192_subst_toks

            per_ex_records.append(
                {
                    "qid": qid,
                    "in_common_110": qid in common_dev_ids,
                    "full_tokens": full_toks,
                    "pack_4096_tokens": pack_4096_toks,
                    "pack_8192_tokens": pack_8192_toks,
                    "subst_collisions": len(subst_cols),
                    "ambig_collisions": len(ambig_cols),
                    "tokens_lost_subst": full_toks - clean_subst_toks,
                    "tokens_lost_strict": full_toks - clean_strict_toks,
                    "clean_subst_tokens": clean_subst_toks,
                    "clean_strict_tokens": clean_strict_toks,
                    "pack_8192_subst_tokens": pack_8192_subst_toks,
                    "pack_8192_strict_tokens": pack_8192_strict_toks,
                }
            )

            if qid in rep_qids:
                for pos in (10, 50, 90):
                    pos_res = verify_evidence_position(
                        tok, ev_doc, clean_subst_docs, question, 4096, pos
                    )
                    position_rows.append(
                        {
                            "language": language,
                            "code": code,
                            "question_id": qid,
                            "evidence_passage_id": ev_pid,
                            "target_tokens": 4096,
                            **pos_res,
                        }
                    )

        paired_recs = [r for r in per_ex_records if r["in_common_110"]]
        paired_summary.append(summarize_subset(paired_recs, code, language))
        unpaired_summary.append(summarize_subset(per_ex_records, code, language))

    df_paired = pd.DataFrame(paired_summary)
    df_unpaired = pd.DataFrame(unpaired_summary)
    df_col = pd.DataFrame(collision_rows)
    df_pos = pd.DataFrame(position_rows)

    df_paired.to_csv(OUT_PAIRED_CSV, index=False)
    df_unpaired.to_csv(OUT_UNPAIRED_CSV, index=False)
    df_col.to_csv(OUT_COLLISIONS_CSV, index=False)
    df_pos.to_csv(OUT_POSITIONS_CSV, index=False)

    # Verify "three" classification consistency across all 10 languages
    three_check = (
        df_col[df_col["question_id"] == "5726a9ed5951b619008f7969"][
            ["code", "answer_text", "codepoints", "graphemes", "akshars", "sarvam_tokens", "classification"]
        ]
        .drop_duplicates()
        .sort_values("code")
    )

    pos_summary = (
        df_pos.groupby("requested_position_pct")
        .agg(
            checks=("actual_position_pct", "count"),
            all_intact=("evidence_slice_intact", "all"),
            actual_min=("actual_position_pct", "min"),
            actual_mean=("actual_position_pct", "mean"),
            actual_max=("actual_position_pct", "max"),
        )
        .round(2)
        .reset_index()
    )

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        "# Corrected Development Methodology & Capacity Audit (v2)",
        "",
        f"- **Generated (UTC):** `{now_utc}`",
        "- **Script:** `src/audit_dev_methodology_v2.py`",
        f"- **Deterministic aligned distractor seed:** `{PACK_SEED}`",
        f"- **Common paired dev IDs:** {len(common_dev_ids)}",
        "",
        "## 1. Paired Multilingual Summary (110 Common Dev IDs Across All 10 Languages)",
        "",
        df_to_markdown(df_paired),
        "",
        "## 2. Unpaired Full Dev Split Summary (111 Examples in 9 Languages, 110 in Telugu)",
        "",
        df_to_markdown(df_unpaired),
        "",
        "## 3. Cross-Lingual Short/Ambiguous Classification Check (QID `5726a9ed5951b619008f7969`, Answer='three')",
        "",
        df_to_markdown(three_check),
        "",
        "## 4. Complete-Prompt Evidence Position Offset Verification (18 Aligned Passage Groups × 10 Languages × 3 Positions @ 4,096)",
        "",
        df_to_markdown(pos_summary),
        "",
    ]
    OUT_REPORT_MD.write_text("\n".join(lines), encoding="utf-8")

    print("=== PAIRED 110 SUMMARY ===")
    print(df_paired.to_string(index=False))
    print("\n=== THREE-ANSWER CONSISTENCY CHECK ===")
    print(three_check.to_string(index=False))
    print("\n=== EVIDENCE POSITION SUMMARY ===")
    print(pos_summary.to_string(index=False))
    print(f"\nSaved: {OUT_PAIRED_CSV}, {OUT_UNPAIRED_CSV}, {OUT_COLLISIONS_CSV}, {OUT_POSITIONS_CSV}, {OUT_REPORT_MD}")


if __name__ == "__main__":
    main()
