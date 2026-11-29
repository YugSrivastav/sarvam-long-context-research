"""Second-stage methodology and capacity audit for XQuAD-IN development experiments.

Covers:
  - Task A: Exact complete-prompt capacity (train + dev, excluding evidence passage)
  - Task B: Unicode-normalized, boundary-aware answer contamination audit
  - Task C: Sarvam-1 tokenizer normalization inspection and raw vs NFC token comparison
  - Task D: Local IndicNews availability summary (read-only)

Read-only with respect to raw datasets, existing scripts, and existing outputs.
"""

import hashlib
import json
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

TRAIN_DIR = Path("data/raw/xquad_in_train")
DEV_DIR = Path("data/raw/xquad_in")
META_DIR = Path("metadata")

OUT_CAP_CSV = META_DIR / "dev_complete_prompt_capacity.csv"
OUT_CONTAM_CSV = META_DIR / "dev_answer_contamination.csv"
OUT_COLLISIONS_CSV = META_DIR / "dev_contamination_collisions.csv"
OUT_NORM_CSV = META_DIR / "unicode_normalization_examples.csv"
OUT_REPORT_MD = META_DIR / "dev_methodology_audit_report.md"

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
    """Case-insensitive NFC search requiring Indic-safe Unicode word boundaries."""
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


def build_aligned_passage_ids(all_train: dict, all_dev: dict) -> tuple[dict, dict]:
    """Assign deterministic aligned passage-group IDs across languages."""
    common_dev_ids = set.intersection(
        *[{str(x["id"]) for x in exs} for exs in all_dev.values()]
    )

    def group_passages(examples_by_lang: dict, prefix: str, restrict_ids: set | None = None):
        # Use Hindi ('hi') ordering of sorted common question IDs for canonical group IDs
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

    train_passages, train_ex_to_pid = group_passages(all_train, "train", None)
    dev_passages, dev_ex_to_pid = group_passages(all_dev, "dev", common_dev_ids)
    return (train_passages, train_ex_to_pid), (dev_passages, dev_ex_to_pid)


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


def run_unicode_audit(tok: Tokenizer, all_train: dict, all_dev: dict) -> pd.DataFrame:
    """Task C: compare raw vs NFC Sarvam-1 tokenization on bn, or, pa, hi, ml."""
    rows = []
    target_langs = ["bn", "or", "pa", "hi", "ml"]

    for code in target_langs:
        for split_name, exs in [("train", all_train[code]), ("dev", all_dev[code])]:
            seen = set()
            diffs = []
            for ex in exs:
                raw_p = norm_raw(ex["context"])
                nfc_p = norm_nfc(ex["context"])
                if raw_p in seen:
                    continue
                seen.add(raw_p)
                raw_enc = tok.encode(raw_p, add_special_tokens=False)
                nfc_enc = tok.encode(nfc_p, add_special_tokens=False)
                delta = len(raw_enc.ids) - len(nfc_enc.ids)
                diffs.append((delta, raw_p != nfc_p, ex["id"], raw_p, nfc_p, raw_enc.ids, nfc_enc.ids))

            # Pick the example with the largest absolute token delta (or first if all 0)
            diffs.sort(key=lambda x: (-abs(x[0]), -int(x[1]), x[2]))
            delta, str_changed, qid, raw_p, nfc_p, raw_ids, nfc_ids = diffs[0]

            # Find first differing token index and character difference
            first_diff_idx = next(
                (i for i, (a, b) in enumerate(zip(raw_ids, nfc_ids)) if a != b),
                min(len(raw_ids), len(nfc_ids)),
            )
            nfd_codepoints = sum(1 for a, b in zip(raw_p, nfc_p) if a != b) if str_changed else 0
            rows.append(
                {
                    "language": LANGUAGES[code],
                    "code": code,
                    "split": split_name,
                    "sample_question_id": qid,
                    "raw_chars": len(raw_p),
                    "nfc_chars": len(nfc_p),
                    "string_changed_by_nfc": str_changed,
                    "raw_tokens": len(raw_ids),
                    "nfc_tokens": len(nfc_ids),
                    "token_delta_raw_minus_nfc": delta,
                    "ids_identical": raw_ids == nfc_ids,
                    "first_diff_token_idx": first_diff_idx if raw_ids != nfc_ids else -1,
                    "raw_snippet_around_diff": (
                        tok.decode(raw_ids[max(0, first_diff_idx - 2) : first_diff_idx + 4])
                        if raw_ids != nfc_ids
                        else ""
                    ),
                    "nfc_snippet_around_diff": (
                        tok.decode(nfc_ids[max(0, first_diff_idx - 2) : first_diff_idx + 4])
                        if raw_ids != nfc_ids
                        else ""
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)

    tok_path = Path(
        hf_hub_download("sarvamai/sarvam-1", filename="tokenizer.json", local_files_only=True)
    )
    tok = Tokenizer.from_file(str(tok_path))
    tok_cfg = json.loads((tok_path.parent / "tokenizer_config.json").read_text(encoding="utf-8"))
    tok_json = json.loads(tok_path.read_text(encoding="utf-8"))

    def prompt_tok_len(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=True).ids)

    all_train = {code: load_examples(TRAIN_DIR, code, "train") for code in LANGUAGES}
    all_dev = {code: load_examples(DEV_DIR, code, "dev") for code in LANGUAGES}

    (train_passages, _), (dev_passages, dev_ex_to_pid) = build_aligned_passage_ids(
        all_train, all_dev
    )

    cap_rows = []
    contam_rows = []
    collision_rows = []

    for code, language in LANGUAGES.items():
        dev_exs = all_dev[code]
        tr_p_map = train_passages[code]  # 20 items: train-01 .. train-20
        dv_p_map = dev_passages[code]    # 18 items: dev-01 .. dev-18
        ex_to_pid = dev_ex_to_pid[code]

        # Pre-compute individual formatted document token costs (approx; exact complete prompt always re-tokenized)
        all_pool = {**tr_p_map, **dv_p_map}
        doc_tok_cache = {
            pid: len(tok.encode(format_doc(pid, txt), add_special_tokens=False).ids)
            for pid, txt in all_pool.items()
        }

        max_prompt_tokens_list = []
        whole_pack_8192_gaps = []
        max_prompt_no_subst_contam = []
        max_prompt_no_any_contam = []

        subst_contam_examples = 0
        any_contam_examples = 0
        short_answer_examples = 0
        evidence_match_examples = 0
        evidence_mismatch_examples = 0

        subst_dropped_docs = []
        subst_dropped_tokens = []
        any_dropped_docs = []
        any_dropped_tokens = []

        for ex in dev_exs:
            qid = str(ex["id"])
            ev_pid = ex_to_pid[qid]
            ev_text = dv_p_map[ev_pid]
            question = norm_nfc(ex["question"])
            answer = norm_nfc(ex["answers"][0]["text"])
            ans_no_space = "".join(answer.split())
            is_short = len(ans_no_space) < 4
            if is_short:
                short_answer_examples += 1

            # Check whether answer is present in its OWN evidence passage (for reporting only; never discard!)
            if boundary_contains(ev_text, answer) or (answer.casefold() in ev_text.casefold()):
                evidence_match_examples += 1
            else:
                evidence_mismatch_examples += 1

            # Build complete prompt with ALL 38 unique passages (evidence first, then 37 distractors)
            distractor_pids = [pid for pid in sorted(all_pool) if pid != ev_pid]
            full_docs = [(ev_pid, ev_text)] + [(pid, all_pool[pid]) for pid in distractor_pids]
            full_prompt = format_complete_prompt(full_docs, question)
            full_toks = prompt_tok_len(full_prompt)
            max_prompt_tokens_list.append(full_toks)

            # Check best whole-passage packing below/at 8,192 (greedy in deterministic order)
            # Keep evidence + prefix distractors until adding next whole doc would exceed 8,192
            cur_docs = [(ev_pid, ev_text)]
            for pid in distractor_pids:
                cand_docs = cur_docs + [(pid, all_pool[pid])]
                cand_toks = prompt_tok_len(format_complete_prompt(cand_docs, question))
                if cand_toks <= 8192:
                    cur_docs = cand_docs
                else:
                    break
            packed_toks = prompt_tok_len(format_complete_prompt(cur_docs, question))
            whole_pack_8192_gaps.append(8192 - packed_toks)

            # Task B: Check answer contamination in every candidate distractor passage
            colliding_pids_any = []
            colliding_pids_subst = []
            for pid in distractor_pids:
                d_text = all_pool[pid]
                hit_boundary = boundary_contains(d_text, answer)
                hit_substr = answer.casefold() in d_text.casefold()
                if hit_boundary:
                    colliding_pids_any.append(pid)
                    if not is_short:
                        colliding_pids_subst.append(pid)
                    collision_rows.append(
                        {
                            "language": language,
                            "code": code,
                            "question_id": qid,
                            "evidence_passage_id": ev_pid,
                            "distractor_passage_id": pid,
                            "distractor_source": "train" if pid.startswith("train-") else "dev",
                            "answer_text": answer,
                            "answer_nonspace_chars": len(ans_no_space),
                            "is_short_answer_lt4": is_short,
                            "boundary_match": hit_boundary,
                            "raw_substring_match": hit_substr,
                        }
                    )

            if colliding_pids_any:
                any_contam_examples += 1
            if colliding_pids_subst:
                subst_contam_examples += 1

            subst_dropped_docs.append(len(colliding_pids_subst))
            subst_dropped_tokens.append(sum(doc_tok_cache[p] for p in colliding_pids_subst))
            any_dropped_docs.append(len(colliding_pids_any))
            any_dropped_tokens.append(sum(doc_tok_cache[p] for p in colliding_pids_any))

            clean_subst_docs = [(ev_pid, ev_text)] + [
                (pid, all_pool[pid]) for pid in distractor_pids if pid not in colliding_pids_subst
            ]
            clean_any_docs = [(ev_pid, ev_text)] + [
                (pid, all_pool[pid]) for pid in distractor_pids if pid not in colliding_pids_any
            ]
            max_prompt_no_subst_contam.append(
                prompt_tok_len(format_complete_prompt(clean_subst_docs, question))
            )
            max_prompt_no_any_contam.append(
                prompt_tok_len(format_complete_prompt(clean_any_docs, question))
            )

        s_full = pd.Series(max_prompt_tokens_list)
        s_subst = pd.Series(max_prompt_no_subst_contam)
        s_any = pd.Series(max_prompt_no_any_contam)

        cap_rows.append(
            {
                "language": language,
                "code": code,
                "dev_examples": len(dev_exs),
                "max_complete_tokens_min": int(s_full.min()),
                "max_complete_tokens_median": round(float(s_full.median()), 1),
                "max_complete_tokens_mean": round(float(s_full.mean()), 2),
                "max_complete_tokens_max": int(s_full.max()),
                "support_4096_count": int((s_full >= 4096).sum()),
                "support_8192_count": int((s_full >= 8192).sum()),
                "shortfall_8192_count": int((s_full < 8192).sum()),
                "worst_shortfall_8192_tokens": int(max(0, 8192 - int(s_full.min()))),
                "whole_doc_pack_8192_max_gap": int(max(whole_pack_8192_gaps)),
            }
        )

        contam_rows.append(
            {
                "language": language,
                "code": code,
                "dev_examples": len(dev_exs),
                "short_answers_lt4_chars": short_answer_examples,
                "evidence_substring_match": evidence_match_examples,
                "evidence_substring_mismatch_preserved": evidence_mismatch_examples,
                "examples_with_substantive_collision": subst_contam_examples,
                "total_substantive_collisions": int(sum(subst_dropped_docs)),
                "examples_with_any_boundary_collision": any_contam_examples,
                "total_any_boundary_collisions": int(sum(any_dropped_docs)),
                "mean_tokens_lost_substantive": round(float(pd.Series(subst_dropped_tokens).mean()), 1),
                "max_tokens_lost_substantive": int(max(subst_dropped_tokens)),
                "mean_tokens_lost_any": round(float(pd.Series(any_dropped_tokens).mean()), 1),
                "max_tokens_lost_any": int(max(any_dropped_tokens)),
                "usable_4096_after_subst_filter": int((s_subst >= 4096).sum()),
                "usable_8192_after_subst_filter": int((s_subst >= 8192).sum()),
                "usable_8192_after_any_filter": int((s_any >= 8192).sum()),
                "usable_min_tokens_after_subst_filter": int(s_subst.min()),
            }
        )

    df_cap = pd.DataFrame(cap_rows)
    df_contam = pd.DataFrame(contam_rows)
    df_collisions = pd.DataFrame(collision_rows)
    df_norm = run_unicode_audit(tok, all_train, all_dev)

    df_cap.to_csv(OUT_CAP_CSV, index=False)
    df_contam.to_csv(OUT_CONTAM_CSV, index=False)
    df_collisions.to_csv(OUT_COLLISIONS_CSV, index=False)
    df_norm.to_csv(OUT_NORM_CSV, index=False)

    # Collision breakdown by passage group
    if not df_collisions.empty:
        subst_cols = df_collisions[~df_collisions["is_short_answer_lt4"]]
        group_summary = (
            subst_cols.groupby(["distractor_passage_id", "distractor_source"])
            .size()
            .reset_index(name="substantive_collision_events")
            .sort_values("substantive_collision_events", ascending=False)
        )
    else:
        group_summary = pd.DataFrame(columns=["distractor_passage_id", "distractor_source", "substantive_collision_events"])

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    report = [
        "# Second-Stage Development Methodology & Capacity Audit",
        "",
        f"- **Generated (UTC):** `{now_utc}`",
        "- **Script:** `src/audit_dev_methodology.py`",
        f"- **Tokenizer:** `sarvamai/sarvam-1` (`normalizer={tok_json.get('normalizer')}`, `add_bos_token={tok_cfg.get('add_bos_token')}`, `add_eos_token={tok_cfg.get('add_eos_token')}`, `vocab_size={len(tok_json['model']['vocab'])}`)",
        "- **Preprocessing tested:** `unicodedata.normalize('NFC', ' '.join(text.split()))`",
        "",
        "## Task A — Complete-Prompt Capacity (Train + Dev, Evidence Included Once)",
        "",
        df_to_markdown(df_cap),
        "",
        "## Task B — Answer Contamination & Usable Capacity After Filtering",
        "",
        df_to_markdown(df_contam),
        "",
        "### Substantive Collisions by Distractor Passage Group",
        "",
        df_to_markdown(group_summary) if not group_summary.empty else "No substantive collisions detected.",
        "",
        "## Task C — Unicode Normalization Audit (Raw vs NFC)",
        "",
        df_to_markdown(df_norm),
        "",
    ]
    OUT_REPORT_MD.write_text("\n".join(report), encoding="utf-8")

    print("=== TASK A: COMPLETE PROMPT CAPACITY ===")
    print(df_cap.to_string(index=False))
    print("\n=== TASK B: ANSWER CONTAMINATION & USABLE CAPACITY ===")
    print(df_contam.to_string(index=False))
    print("\n=== TASK B: TOP COLLIDING PASSAGE GROUPS (SUBSTANTIVE >=4 CHARS) ===")
    print(group_summary.to_string(index=False))
    print("\n=== TASK C: UNICODE NORMALIZATION COMPARISON ===")
    print(df_norm.to_string(index=False))
    print(f"\nSaved: {OUT_CAP_CSV}, {OUT_CONTAM_CSV}, {OUT_COLLISIONS_CSV}, {OUT_NORM_CSV}, {OUT_REPORT_MD}")


if __name__ == "__main__":
    main()
