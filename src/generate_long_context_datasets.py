"""Track A and Track B long-context dataset generator with llama.cpp/GGUF runtime
tokenization verification, 64-token generation reserve, sentence-boundary final
distractor trimming, and strict boundary-aware contamination filtering.

Usage examples:
  .venv/bin/python src/generate_long_context_datasets.py --mode sample
  .venv/bin/python src/generate_long_context_datasets.py --mode pilot
"""

import argparse
import hashlib
import json
import random
import re
import subprocess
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

GENERATION_RESERVE = 64
TRACK_A_SEED = 20261125
TRACK_B_SEED = 20261126
PILOT_QID_SEED = 20261125
TOLERANCE_TOKENS = 8
MAX_FINAL_CANDIDATES = 10

LLAMA_TOKENIZE_BIN = "/mnt/c/llama-cpp/llama-tokenize.exe"

XQUAD_TRAIN_DIR = Path("data/raw/xquad_in_train")
XQUAD_DEV_DIR = Path("data/raw/xquad_in")
DAKSHINA_CLEAN_DIR = Path("data/clean/dakshina")
PILOT_10_CSV = Path("metadata/pilot_10_questions_design.csv")

HEADER = (
    "Answer the question using only the provided documents. "
    "Give a concise answer directly from the documents. "
    'If the answer is not present in the documents, respond "Not found".\n\n'
    "Documents:\n"
)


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


def count_akshar_clusters(text: str) -> int:
    s = "".join(text.split())
    if not s:
        return 0
    count = 0
    after_virama = False
    for ch in s:
        cat = unicodedata.category(ch)
        if unicodedata.combining(ch) == 9:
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
    akshars = count_akshar_clusters(answer)
    sarvam_tokens = len(tok.encode(answer, add_special_tokens=False).ids)
    words = len(answer.split())
    is_digits_only = bool(no_space) and all(unicodedata.category(c) == "Nd" for c in no_space)
    is_ambiguous = (akshars <= 2 and words == 1 and sarvam_tokens <= 2) or (
        is_digits_only and len(no_space) <= 2
    )
    return {
        "akshars": akshars,
        "sarvam_tokens": sarvam_tokens,
        "words": words,
        "is_digits_only": is_digits_only,
        "is_ambiguous": is_ambiguous,
    }


def split_sentences(text: str) -> list[str]:
    """Split Indic/English passage cleanly at sentence-ending punctuation without cutting words."""
    sents = re.split(
        r'(?:(?<=[।॥?!])|(?<!\d)(?<=\.)|(?<=[।॥?!\.]["”’\)]))\s+(?=\S)',
        text.strip(),
    )
    return [s.strip() for s in sents if s.strip()]


def format_doc(doc_id: str, text: str) -> str:
    return f"[Document {doc_id}]\n{text}"


def format_footer(question: str) -> str:
    return f"\n\nQuestion: {question}\nAnswer (concise phrase from the documents):"


def format_prompt(docs: list[tuple[str, str]], question: str) -> str:
    body = "\n\n".join(format_doc(doc_id, text) for doc_id, text in docs)
    return HEADER + body + format_footer(question)


def proxy_encode(hf_tok: Tokenizer, text: str) -> list[int]:
    """Fast exact mirror of Sarvam-1 GGUF llama.cpp tokenization (BOS=1, NL=4103)."""
    parts = text.split("\n")
    ids = [1]
    for idx, part in enumerate(parts):
        if idx > 0:
            ids.append(4103)
        if part:
            ids.extend(hf_tok.encode(part, add_special_tokens=False).ids)
    return ids


class LlamaTokenizerClient:
    """Wrapper around llama.cpp llama-tokenize.exe for exact runtime GGUF tokenization."""

    def __init__(self, gguf_win_path: str):
        self.gguf_win_path = gguf_win_path
        self._cache: dict[str, list[int]] = {}

    def encode(self, text: str) -> list[int]:
        key = sha256_text(text)
        if key in self._cache:
            return self._cache[key]
        proc = subprocess.run(
            [
                LLAMA_TOKENIZE_BIN,
                "-m",
                self.gguf_win_path,
                "--stdin",
                "--ids",
                "--log-disable",
            ],
            input=text.encode("utf-8"),
            capture_output=True,
            check=True,
        )
        out_lines = [ln.strip() for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
        ids = json.loads(out_lines[-1])
        self._cache[key] = ids
        return ids


def load_xquad_aligned_pools(codes: list[str]) -> tuple[dict, dict, dict]:
    all_train = {
        c: json.loads((XQUAD_TRAIN_DIR / f"xquad_{c}_train.json").read_text(encoding="utf-8"))["examples"]
        for c in LANGUAGES
    }
    all_dev = {
        c: json.loads((XQUAD_DEV_DIR / f"xquad_{c}_dev.json").read_text(encoding="utf-8"))["examples"]
        for c in LANGUAGES
    }
    common_dev_ids = set.intersection(*[{str(x["id"]) for x in exs} for exs in all_dev.values()])

    def group_passages(examples_by_lang: dict, prefix: str, restrict_ids: set | None):
        ref_groups = defaultdict(list)
        for ex in examples_by_lang["hi"]:
            qid = str(ex["id"])
            if restrict_ids is not None and qid not in restrict_ids:
                continue
            ref_groups[sha256_text(norm_nfc(ex["context"]))].append(qid)
        sigs = sorted(tuple(sorted(v)) for v in ref_groups.values())
        sig_to_pid = {sig: f"{prefix}-{i:02d}" for i, sig in enumerate(sigs, start=1)}

        by_lang = {}
        ex_to_pid = {}
        for code in codes:
            exs = examples_by_lang[code]
            p_to_q = defaultdict(list)
            p_to_txt = {}
            for ex in exs:
                qid = str(ex["id"])
                txt = norm_nfc(ex["context"])
                ph = sha256_text(txt)
                p_to_txt[ph] = txt
                if restrict_ids is None or qid in restrict_ids:
                    p_to_q[ph].append(qid)
            pool = {}
            qmap = {}
            for ph, txt in p_to_txt.items():
                pid = sig_to_pid[tuple(sorted(p_to_q[ph]))]
                pool[pid] = {
                    "doc_id": pid,
                    "text": txt,
                    "sha256": ph,
                    "source": f"xquad_{prefix}",
                    "page_id": "",
                    "revision_id": "",
                    "base_url": "",
                }
                for ex in exs:
                    if sha256_text(norm_nfc(ex["context"])) == ph:
                        qmap[str(ex["id"])] = pid
            by_lang[code] = pool
            ex_to_pid[code] = qmap
        return by_lang, ex_to_pid

    tr_pools, _ = group_passages(all_train, "train", None)
    dv_pools, dv_qmap = group_passages(all_dev, "dev", common_dev_ids)
    dev_examples = {c: {str(x["id"]): x for x in all_dev[c]} for c in codes}

    combined = {c: {**tr_pools[c], **dv_pools[c]} for c in codes}
    return combined, dv_qmap, dev_examples


def load_dakshina_pool(code: str, max_tokens: int = 700) -> list[dict]:
    path = DAKSHINA_CLEAN_DIR / f"{code}.jsonl"
    docs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if 100 <= obj["tokens"] <= max_tokens:
                docs.append(obj)
    return docs


def order_track_a_distractors(pool: dict, ev_pid: str) -> list[dict]:
    pids = sorted(p for p in pool if p != ev_pid)
    digest = hashlib.sha256(f"{TRACK_A_SEED}:{ev_pid}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    rng.shuffle(pids)
    return [pool[p] for p in pids]


def order_track_b_distractors(docs: list[dict], code: str, qid: str, limit: int = 250) -> list[dict]:
    """Deterministically sample/order a candidate list sufficient for up to 16K prompts."""
    digest = hashlib.sha256(f"{TRACK_B_SEED}:{code}:{qid}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    indices = list(range(len(docs)))
    rng.shuffle(indices)
    # Deduplicate by page_id or keep unique passages; limit to enough candidates (>16K tokens)
    selected = []
    seen_pages = set()
    total_tok = 0
    for i in indices:
        d = docs[i]
        # Avoid multiple sections from the exact same Wikipedia page inside one context
        if d["page_id"] in seen_pages:
            continue
        seen_pages.add(d["page_id"])
        selected.append(d)
        total_tok += d["tokens"]
        if len(selected) >= limit and total_tok >= 26000:
            break
    return selected


def filter_contaminated(candidates: list[dict], answer: str, is_ambiguous: bool) -> dict:
    subst_excluded = []
    ambig_excluded = []
    clean_strict = []
    clean_subst_only = []
    for d in candidates:
        hit = boundary_contains(d["text"], answer)
        if hit:
            if is_ambiguous:
                ambig_excluded.append(d["doc_id"])
                clean_subst_only.append(d)
            else:
                subst_excluded.append(d["doc_id"])
        else:
            clean_strict.append(d)
            clean_subst_only.append(d)
    return {
        "clean_strict": clean_strict,
        "clean_subst_only": clean_subst_only,
        "subst_excluded_ids": subst_excluded,
        "ambig_excluded_ids": ambig_excluded,
    }


def assemble_prompt_example(
    hf_tok: Tokenizer,
    llama_tok: LlamaTokenizerClient,
    ev_doc: dict,
    clean_distractors: list[dict],
    question: str,
    target_seq_len: int,
    requested_pos_pct: int,
) -> dict:
    target_prompt_budget = target_seq_len - GENERATION_RESERVE
    ev_pair = (ev_doc["doc_id"], ev_doc["text"])
    footer = format_footer(question)

    # Fast HF token count estimates per distractor doc
    doc_hf_lens = {
        d["doc_id"]: len(hf_tok.encode(format_doc(d["doc_id"], d["text"]), add_special_tokens=False).ids)
        for d in clean_distractors
    }
    sep_hf = len(hf_tok.encode("\n\n", add_special_tokens=False).ids)
    base_hf = len(hf_tok.encode(format_prompt([ev_pair], question), add_special_tokens=True).ids)

    # Check total available capacity first using llama.cpp if close/small
    total_hf_est = base_hf + sum(doc_hf_lens[d["doc_id"]] + sep_hf for d in clean_distractors)
    if total_hf_est <= target_prompt_budget + 128:
        all_docs_pairs = [ev_pair] + [(d["doc_id"], d["text"]) for d in clean_distractors]
        full_ids = llama_tok.encode(format_prompt(all_docs_pairs, question))
        if len(full_ids) < target_prompt_budget - TOLERANCE_TOKENS:
            # Target unattainable without padding/repetition: place whole evidence at requested position using all distractors
            avail_d = list(clean_distractors)
            d_toks = [doc_hf_lens[d["doc_id"]] for d in avail_d]
            ev_hf = len(hf_tok.encode(format_doc(*ev_pair), add_special_tokens=False).ids)
            desired_before = round((sum(d_toks) + ev_hf) * requested_pos_pct / 100.0)
            best_k, best_err, running = 0, desired_before, 0
            for k, dt in enumerate(d_toks, start=1):
                running += dt + sep_hf
                if abs(running - desired_before) < best_err:
                    best_err = abs(running - desired_before)
                    best_k = k
            prefix_docs = avail_d[:best_k]
            suffix_docs = avail_d[best_k:]
            ordered_pairs = (
                [(d["doc_id"], d["text"]) for d in prefix_docs]
                + [ev_pair]
                + [(d["doc_id"], d["text"]) for d in suffix_docs]
            )
            prompt = format_prompt(ordered_pairs, question)
            llama_ids = llama_tok.encode(prompt)
            return finalize_offsets(
                hf_tok, llama_tok, prompt, llama_ids, prefix_docs, ev_pair, suffix_docs,
                question, target_seq_len, target_prompt_budget, requested_pos_pct,
                trimmed=False, sents_kept=0, sents_total=0,
                status="unattainable_insufficient_distractors",
                candidate_attempts_log=[],
                rejected_candidate_doc_ids=[],
                selected_final_candidate_doc_id="",
                selection_reason="unattainable_insufficient_distractors",
            )

    # Normal path: partition clean_distractors into whole prefix_docs + whole suffix_docs + optional candidate search
    ev_hf = len(hf_tok.encode(format_doc(*ev_pair), add_special_tokens=False).ids)
    hf_header_len = len(hf_tok.encode(HEADER, add_special_tokens=True).ids)
    hf_footer_len = len(hf_tok.encode(footer, add_special_tokens=False).ids)
    approx_ctx_budget = target_prompt_budget - hf_header_len - hf_footer_len
    prefix_target = max(0, round(approx_ctx_budget * requested_pos_pct / 100.0))

    used_doc_ids = {ev_doc["doc_id"]}
    used_page_ids = {ev_doc.get("page_id", "")} - {""}

    # Pick whole prefix_docs closest to prefix_target, leaving room for evidence + suffix if pos < 90
    prefix_docs = []
    used_idx = 0
    pref_toks = 0
    max_allowed_pref = max(0, approx_ctx_budget - ev_hf - (100 if requested_pos_pct < 90 else 0))
    while used_idx < len(clean_distractors):
        cand = clean_distractors[used_idx]
        cand_id = cand["doc_id"]
        cand_pid = cand.get("page_id", "")
        if cand_id in used_doc_ids or (cand_pid and cand_pid in used_page_ids):
            used_idx += 1
            continue
        cand_len = doc_hf_lens[cand_id] + (sep_hf if prefix_docs else 0)
        if pref_toks + cand_len > max_allowed_pref:
            break
        if abs((pref_toks + cand_len) - prefix_target) <= abs(pref_toks - prefix_target):
            prefix_docs.append(cand)
            used_doc_ids.add(cand_id)
            if cand_pid:
                used_page_ids.add(cand_pid)
            pref_toks += cand_len
            used_idx += 1
        else:
            break

    # Pack whole suffix docs after evidence using HF fast bound first
    suffix_docs = []
    suffix_src_indices = []
    cur_hf_est = hf_header_len + pref_toks + (sep_hf if prefix_docs else 0) + ev_hf + hf_footer_len
    while used_idx < len(clean_distractors):
        cand = clean_distractors[used_idx]
        cand_id = cand["doc_id"]
        cand_pid = cand.get("page_id", "")
        if cand_id in used_doc_ids or (cand_pid and cand_pid in used_page_ids):
            used_idx += 1
            continue
        cand_len = sep_hf + doc_hf_lens[cand_id]
        if cur_hf_est + cand_len <= target_prompt_budget:
            suffix_docs.append(cand)
            suffix_src_indices.append(used_idx)
            used_doc_ids.add(cand_id)
            if cand_pid:
                used_page_ids.add(cand_pid)
            cur_hf_est += cand_len
            used_idx += 1
        else:
            break

    def build_pairs(s_docs, extra_pair=None):
        arr = [(d["doc_id"], d["text"]) for d in prefix_docs] + [ev_pair] + [(d["doc_id"], d["text"]) for d in s_docs]
        if extra_pair is not None:
            arr.append(extra_pair)
        return arr

    # Refine whole suffix docs using fast GGUF-identical proxy, then verify with llama.cpp runtime
    proxy_ids = proxy_encode(hf_tok, format_prompt(build_pairs(suffix_docs), question))
    while len(proxy_ids) > target_prompt_budget and suffix_docs:
        popped = suffix_docs.pop()
        popped_idx = suffix_src_indices.pop()
        used_doc_ids.discard(popped["doc_id"])
        if popped.get("page_id", ""):
            used_page_ids.discard(popped["page_id"])
        used_idx = popped_idx
        proxy_ids = proxy_encode(hf_tok, format_prompt(build_pairs(suffix_docs), question))

    while used_idx < len(clean_distractors):
        cand = clean_distractors[used_idx]
        cand_id = cand["doc_id"]
        cand_pid = cand.get("page_id", "")
        if cand_id in used_doc_ids or (cand_pid and cand_pid in used_page_ids):
            used_idx += 1
            continue
        trial_proxy = proxy_encode(hf_tok, format_prompt(build_pairs(suffix_docs + [cand]), question))
        if len(trial_proxy) <= target_prompt_budget:
            suffix_docs.append(cand)
            suffix_src_indices.append(used_idx)
            used_doc_ids.add(cand_id)
            if cand_pid:
                used_page_ids.add(cand_pid)
            used_idx += 1
        else:
            break

    llama_ids = llama_tok.encode(format_prompt(build_pairs(suffix_docs), question))
    while len(llama_ids) > target_prompt_budget and suffix_docs:
        popped = suffix_docs.pop()
        popped_idx = suffix_src_indices.pop()
        used_doc_ids.discard(popped["doc_id"])
        if popped.get("page_id", ""):
            used_page_ids.discard(popped["page_id"])
        used_idx = popped_idx
        llama_ids = llama_tok.encode(format_prompt(build_pairs(suffix_docs), question))

    # If exact whole docs already land in [target_prompt_budget - 8, target_prompt_budget], done!
    if target_prompt_budget - TOLERANCE_TOKENS <= len(llama_ids) <= target_prompt_budget:
        prompt = format_prompt(build_pairs(suffix_docs), question)
        return finalize_offsets(
            hf_tok, llama_tok, prompt, llama_ids, prefix_docs, ev_pair, suffix_docs,
            question, target_seq_len, target_prompt_budget, requested_pos_pct,
            trimmed=False, sents_kept=0, sents_total=0,
            status="exact_within_8_tokens",
            candidate_attempts_log=[],
            rejected_candidate_doc_ids=[],
            selected_final_candidate_doc_id="",
            selection_reason="exact_whole_docs_within_8",
        )

    # Deterministic multi-candidate search over up to next 10 eligible unused distractor candidates
    base_llama_ids = llama_ids
    candidate_attempts_log = []
    rejected_candidate_doc_ids = []
    best_fallback = None  # (cand, best_k, sents_total, tok_len, best_pair)
    accepted_result = None  # (cand, best_k, sents_total, llama_cand_ids, best_pair, attempt_num)

    scan_idx = used_idx
    attempt_num = 0
    while scan_idx < len(clean_distractors) and attempt_num < MAX_FINAL_CANDIDATES:
        cand = clean_distractors[scan_idx]
        scan_idx += 1
        cand_doc_id = cand["doc_id"]
        cand_page_id = cand.get("page_id", "")
        if cand_doc_id in used_doc_ids or (cand_page_id and cand_page_id in used_page_ids):
            continue

        attempt_num += 1
        sents = split_sentences(cand["text"])
        sents_total = len(sents)
        if sents_total == 0:
            candidate_attempts_log.append(
                {
                    "attempt": attempt_num,
                    "doc_id": cand_doc_id,
                    "page_id": cand_page_id,
                    "sents_kept": 0,
                    "sents_total": 0,
                    "prompt_tokens": len(base_llama_ids),
                    "delta_to_budget": target_prompt_budget - len(base_llama_ids),
                    "outcome": "rejected_empty_sentences",
                }
            )
            rejected_candidate_doc_ids.append(cand_doc_id)
            continue

        lo, hi = 1, sents_total
        best_k = 0
        best_tok_len = len(base_llama_ids)
        best_pair = None
        k1_tok_len = None
        while lo <= hi:
            mid = (lo + hi) // 2
            cand_txt = cand["text"] if mid == sents_total else " ".join(sents[:mid])
            p_ids = proxy_encode(hf_tok, format_prompt(build_pairs(suffix_docs, (cand_doc_id, cand_txt)), question))
            if mid == 1:
                k1_tok_len = len(p_ids)
            if len(p_ids) <= target_prompt_budget:
                best_k = mid
                best_tok_len = len(p_ids)
                best_pair = (cand_doc_id, cand_txt)
                lo = mid + 1
            else:
                hi = mid - 1

        if best_k == 0:
            if k1_tok_len is None:
                k1_tok_len = len(
                    proxy_encode(hf_tok, format_prompt(build_pairs(suffix_docs, (cand_doc_id, sents[0])), question))
                )
            candidate_attempts_log.append(
                {
                    "attempt": attempt_num,
                    "doc_id": cand_doc_id,
                    "page_id": cand_page_id,
                    "sents_kept": 0,
                    "sents_total": sents_total,
                    "prompt_tokens": k1_tok_len,
                    "delta_to_budget": target_prompt_budget - k1_tok_len,
                    "outcome": "rejected_exceeds_budget_at_1_sentence",
                }
            )
            rejected_candidate_doc_ids.append(cand_doc_id)
            continue

        # Confirm with authoritative llama.cpp tokenization when proxy hits [budget - 8, budget]
        if (target_prompt_budget - TOLERANCE_TOKENS) <= best_tok_len <= target_prompt_budget:
            llama_cand_ids = llama_tok.encode(format_prompt(build_pairs(suffix_docs, best_pair), question))
            while best_k > 0 and len(llama_cand_ids) > target_prompt_budget:
                best_k -= 1
                if best_k == 0:
                    best_pair = None
                    break
                cand_txt = cand["text"] if best_k == sents_total else " ".join(sents[:best_k])
                best_pair = (cand_doc_id, cand_txt)
                llama_cand_ids = llama_tok.encode(format_prompt(build_pairs(suffix_docs, best_pair), question))
            if best_k > 0 and (target_prompt_budget - TOLERANCE_TOKENS) <= len(llama_cand_ids) <= target_prompt_budget:
                candidate_attempts_log.append(
                    {
                        "attempt": attempt_num,
                        "doc_id": cand_doc_id,
                        "page_id": cand_page_id,
                        "sents_kept": best_k,
                        "sents_total": sents_total,
                        "prompt_tokens": len(llama_cand_ids),
                        "delta_to_budget": target_prompt_budget - len(llama_cand_ids),
                        "outcome": "accepted_within_8",
                    }
                )
                accepted_result = (cand, best_k, sents_total, llama_cand_ids, best_pair, attempt_num)
                break
            best_tok_len = len(llama_cand_ids) if best_k > 0 else k1_tok_len

        if best_k == 0:
            candidate_attempts_log.append(
                {
                    "attempt": attempt_num,
                    "doc_id": cand_doc_id,
                    "page_id": cand_page_id,
                    "sents_kept": 0,
                    "sents_total": sents_total,
                    "prompt_tokens": best_tok_len,
                    "delta_to_budget": target_prompt_budget - best_tok_len,
                    "outcome": "rejected_exceeds_budget_at_1_sentence",
                }
            )
            rejected_candidate_doc_ids.append(cand_doc_id)
            continue

        candidate_attempts_log.append(
            {
                "attempt": attempt_num,
                "doc_id": cand_doc_id,
                "page_id": cand_page_id,
                "sents_kept": best_k,
                "sents_total": sents_total,
                "prompt_tokens": best_tok_len,
                "delta_to_budget": target_prompt_budget - best_tok_len,
                "outcome": "rejected_underfilled_beyond_8",
            }
        )
        rejected_candidate_doc_ids.append(cand_doc_id)
        if best_fallback is None or best_tok_len > best_fallback[3]:
            best_fallback = (cand, best_k, sents_total, best_tok_len, best_pair)

    trimmed = False
    sents_kept = 0
    sents_total = 0
    selected_final_candidate_doc_id = ""

    if accepted_result is not None:
        cand, best_k, sents_total, llama_ids, best_pair, attempt_num = accepted_result
        trimmed = best_k < sents_total
        sents_kept = best_k
        final_doc_obj = dict(cand)
        final_doc_obj["text"] = best_pair[1]
        suffix_docs = suffix_docs + [final_doc_obj]
        selected_final_candidate_doc_id = cand["doc_id"]
        selection_reason = f"accepted_candidate_within_8_at_attempt_{attempt_num}"
    elif best_fallback is not None and best_fallback[3] > len(base_llama_ids):
        cand, best_k, sents_total, _, best_pair = best_fallback
        sents_fb = split_sentences(cand["text"])
        llama_cand_ids = llama_tok.encode(format_prompt(build_pairs(suffix_docs, best_pair), question))
        while best_k > 0 and len(llama_cand_ids) > target_prompt_budget:
            best_k -= 1
            if best_k == 0:
                best_pair = None
                break
            cand_txt = cand["text"] if best_k == sents_total else " ".join(sents_fb[:best_k])
            best_pair = (cand["doc_id"], cand_txt)
            llama_cand_ids = llama_tok.encode(format_prompt(build_pairs(suffix_docs, best_pair), question))
        if best_pair is not None and best_k > 0 and len(llama_cand_ids) > len(base_llama_ids):
            trimmed = best_k < sents_total
            sents_kept = best_k
            final_doc_obj = dict(cand)
            final_doc_obj["text"] = best_pair[1]
            suffix_docs = suffix_docs + [final_doc_obj]
            llama_ids = llama_cand_ids
            selected_final_candidate_doc_id = cand["doc_id"]
            rejected_candidate_doc_ids = [d for d in rejected_candidate_doc_ids if d != cand["doc_id"]]
            selection_reason = f"fallback_largest_safe_underfilled_after_{len(candidate_attempts_log)}_candidates"
        else:
            sents_total = 0
            selection_reason = (
                f"fallback_base_prompt_all_{len(candidate_attempts_log)}_candidates_exceeded_at_1_sentence"
            )
    else:
        selection_reason = (
            f"fallback_base_prompt_all_{len(candidate_attempts_log)}_candidates_exceeded_at_1_sentence"
        )

    prompt = format_prompt(build_pairs(suffix_docs), question)
    within_tol = (target_prompt_budget - TOLERANCE_TOKENS) <= len(llama_ids) <= target_prompt_budget
    if within_tol and selected_final_candidate_doc_id and not selection_reason.startswith("accepted_"):
        selection_reason = f"fallback_confirmed_within_8_after_{len(candidate_attempts_log)}_candidates"
    status = "exact_within_8_tokens" if within_tol else "under_budget_sentence_boundary"
    return finalize_offsets(
        hf_tok, llama_tok, prompt, llama_ids, prefix_docs, ev_pair, suffix_docs,
        question, target_seq_len, target_prompt_budget, requested_pos_pct,
        trimmed=trimmed, sents_kept=sents_kept, sents_total=sents_total,
        status=status,
        candidate_attempts_log=candidate_attempts_log,
        rejected_candidate_doc_ids=rejected_candidate_doc_ids,
        selected_final_candidate_doc_id=selected_final_candidate_doc_id,
        selection_reason=selection_reason,
    )


def finalize_offsets(
    hf_tok: Tokenizer,
    llama_tok: LlamaTokenizerClient,
    prompt: str,
    llama_ids: list[int],
    prefix_docs: list[dict],
    ev_pair: tuple[str, str],
    suffix_docs: list[dict],
    question: str,
    target_seq_len: int,
    target_prompt_budget: int,
    requested_pos_pct: int,
    trimmed: bool,
    sents_kept: int,
    sents_total: int,
    status: str,
    candidate_attempts_log: list[dict],
    rejected_candidate_doc_ids: list[str],
    selected_final_candidate_doc_id: str,
    selection_reason: str,
) -> dict:
    # Verify BOS in llama.cpp
    assert llama_ids[0] == 1 and llama_ids.count(1) == 1, "llama.cpp BOS check failed"

    # Compute exact llama.cpp context & evidence token offsets
    prefix_body = "\n\n".join(format_doc(d["doc_id"], d["text"]) for d in prefix_docs)
    ev_str = format_doc(*ev_pair)
    suffix_body = "\n\n".join(format_doc(d["doc_id"], d["text"]) for d in suffix_docs)

    full_body = prefix_body + ("\n\n" if prefix_body else "") + ev_str + ("\n\n" if suffix_body else "") + suffix_body
    header_plus_prefix = HEADER + (prefix_body + "\n\n" if prefix_body else "")
    header_plus_prefix_ev = header_plus_prefix + ev_str
    header_plus_full_body = HEADER + full_body

    h_ids = llama_tok.encode(HEADER)
    hp_ids = h_ids if not prefix_body else llama_tok.encode(header_plus_prefix)
    hpe_ids = llama_tok.encode(header_plus_prefix_ev)
    hfb_ids = llama_tok.encode(header_plus_full_body) if suffix_body else hpe_ids

    # Verify prefix consistency
    assert llama_ids[: len(hp_ids)] == hp_ids, "llama.cpp prefix token mismatch"
    assert llama_ids[: len(hpe_ids)] == hpe_ids, "llama.cpp prefix+evidence token mismatch"
    assert llama_ids[: len(hfb_ids)] == hfb_ids, "llama.cpp full body token mismatch"

    l_ctx_start = len(h_ids)
    l_ev_start = len(hp_ids)
    l_ev_end = len(hpe_ids)
    l_ctx_end = len(hfb_ids)
    l_ctx_len = l_ctx_end - l_ctx_start
    l_actual_pos = round(100.0 * (l_ev_start - l_ctx_start) / l_ctx_len, 2)

    # Also compute HF offsets
    hf_enc = hf_tok.encode(prompt, add_special_tokens=True)
    header_end_char = len(HEADER)
    body_end_char = header_end_char + len(full_body)
    ev_start_char = prompt.find(ev_str, header_end_char, body_end_char)
    ev_end_char = ev_start_char + len(ev_str)
    ctx_tok_idx = [i for i, (s, e) in enumerate(hf_enc.offsets) if e > header_end_char and s < body_end_char and not (s == 0 and e == 0)]
    ev_tok_idx = [i for i, (s, e) in enumerate(hf_enc.offsets) if e > ev_start_char and s < ev_end_char and not (s == 0 and e == 0)]
    hf_ctx_len = (ctx_tok_idx[-1] + 1) - ctx_tok_idx[0]
    hf_actual_pos = round(100.0 * (ev_tok_idx[0] - ctx_tok_idx[0]) / hf_ctx_len, 2)

    all_used_d = prefix_docs + suffix_docs
    return {
        "prompt": prompt,
        "prompt_sha256": sha256_text(prompt),
        "configured_context_allocation": target_seq_len,
        "generation_reserve_tokens": GENERATION_RESERVE,
        "target_prompt_budget": target_prompt_budget,
        "llama_cpp_prompt_tokens": len(llama_ids),
        "total_sequence_tokens_llama_cpp": len(llama_ids) + GENERATION_RESERVE,
        "fits_configured_context": (len(llama_ids) + GENERATION_RESERVE) <= target_seq_len,
        "within_8_tolerance": (target_prompt_budget - TOLERANCE_TOKENS) <= len(llama_ids) <= target_prompt_budget,
        "target_status": status,
        "candidate_search_max": MAX_FINAL_CANDIDATES,
        "candidate_attempts_count": len(candidate_attempts_log),
        "candidate_attempts_log": candidate_attempts_log,
        "rejected_candidate_doc_ids": rejected_candidate_doc_ids,
        "selected_final_candidate_doc_id": selected_final_candidate_doc_id,
        "selection_reason": selection_reason,
        "llama_cpp_bos_token_id": llama_ids[0],
        "llama_cpp_bos_count": llama_ids.count(1),
        "llama_context_start_token": l_ctx_start,
        "llama_context_end_token": l_ctx_end,
        "llama_context_tokens": l_ctx_len,
        "llama_evidence_start_token": l_ev_start,
        "llama_evidence_end_token": l_ev_end,
        "requested_position_pct": requested_pos_pct,
        "llama_actual_position_pct": l_actual_pos,
        "hf_prompt_tokens": len(hf_enc.ids),
        "hf_context_tokens": hf_ctx_len,
        "hf_evidence_start_token": ev_tok_idx[0],
        "hf_evidence_end_token": ev_tok_idx[-1] + 1,
        "hf_actual_position_pct": hf_actual_pos,
        "distractor_count": len(all_used_d),
        "prefix_distractor_count": len(prefix_docs),
        "suffix_distractor_count": len(suffix_docs),
        "final_distractor_trimmed": trimmed,
        "final_distractor_sentences_kept": sents_kept,
        "final_distractor_sentences_total": sents_total,
        "distractor_doc_ids": [d["doc_id"] for d in all_used_d],
        "distractor_page_ids": [d.get("page_id", "") for d in all_used_d if d.get("page_id", "")],
        "distractor_revision_ids": [d.get("revision_id", "") for d in all_used_d if d.get("revision_id", "")],
        "distractor_urls": [d.get("base_url", "") for d in all_used_d if d.get("base_url", "")],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sample", "pilot"], default="sample")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    hf_tok = Tokenizer.from_file(
        hf_hub_download("sarvamai/sarvam-1", filename="tokenizer.json", local_files_only=True)
    )
    gguf_wsl = Path(
        hf_hub_download("bartowski/sarvam-1-GGUF", filename="sarvam-1-Q4_K_M.gguf", local_files_only=True)
    ).resolve()
    gguf_win = (
        "C:" + str(gguf_wsl)
        if str(gguf_wsl).startswith("/mnt/c")
        else r"\\wsl.localhost\Ubuntu" + str(gguf_wsl).replace("/", "\\")
    )
    llama_tok = LlamaTokenizerClient(gguf_win)

    pilot_df = pd.read_csv(PILOT_10_CSV)
    all_10_qids = list(pilot_df["question_id"].astype(str))

    if args.mode == "sample":
        # Small validation sample covering all tracks, lengths, positions, plus 1 mr 8K shortfall check
        sample_qids = all_10_qids[:2]
        track_a_langs = ["bn", "hi", "ta", "mr"]
        track_b_langs = ["bn", "hi", "ta"]
        out_root = Path("data/generated/validation_sample")
    else:
        sample_qids = all_10_qids
        track_a_langs = ["bn", "hi", "ta"]
        track_b_langs = ["bn", "hi", "ta"]
        out_root = Path("data/generated/pilot_tracks")

    out_root.mkdir(parents=True, exist_ok=True)
    track_a_jsonl = out_root / "track_a.jsonl"
    track_a_csv = out_root / "track_a_manifest.csv"
    track_b_jsonl = out_root / "track_b.jsonl"
    track_b_csv = out_root / "track_b_manifest.csv"

    for p in (track_a_jsonl, track_a_csv, track_b_jsonl, track_b_csv):
        if p.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite existing output: {p}")

    xquad_pools, dev_qmap, dev_examples = load_xquad_aligned_pools(sorted(set(track_a_langs + track_b_langs)))
    dakshina_pools = {c: load_dakshina_pool(c, max_tokens=700) for c in track_b_langs}

    def generate_track(track_name: str, langs: list[str], lengths: list[int], qids: list[str], seed: int):
        records = []
        manifests = []
        for code in langs:
            for qid in qids:
                # For mr in sample mode, only generate 1 qid to verify 4K attainable + 8K unattainable concisely
                if track_name == "track_a" and code == "mr" and args.mode == "sample" and qid != qids[0]:
                    continue
                ex = dev_examples[code][qid]
                ev_pid = dev_qmap[code][qid]
                ev_doc = xquad_pools[code][ev_pid]
                question = norm_nfc(ex["question"])
                answers = [norm_nfc(a["text"]) for a in ex["answers"] if str(a.get("text", "")).strip()]
                gold_ans = answers[0]
                ans_meta = classify_answer(gold_ans, hf_tok)

                if track_name == "track_a":
                    candidates = order_track_a_distractors(xquad_pools[code], ev_pid)
                    d_source = "xquad_train_dev"
                else:
                    candidates = order_track_b_distractors(dakshina_pools[code], code, qid)
                    d_source = "dakshina_train"

                contam = filter_contaminated(candidates, gold_ans, ans_meta["is_ambiguous"])
                clean_docs = contam["clean_strict"]
                extra_subst_only = len(contam["clean_subst_only"]) - len(clean_docs)

                for seq_len in lengths:
                    for pos in (10, 50, 90):
                        res = assemble_prompt_example(
                            hf_tok, llama_tok, ev_doc, clean_docs, question, seq_len, pos
                        )
                        prompt_id = f"{track_name}__{code}__{qid}__seq{seq_len}__pos{pos}"
                        rec = {
                            "prompt_id": prompt_id,
                            "track": track_name,
                            "language": LANGUAGES[code],
                            "language_code": code,
                            "question_id": qid,
                            "evidence_source_id": str(ex["id"]),
                            "evidence_passage_id": ev_pid,
                            "distractor_source": d_source,
                            "seed": seed,
                            "question": question,
                            "answers": answers,
                            "answer_classification": "ambiguous" if ans_meta["is_ambiguous"] else "substantive",
                            "answer_akshars": ans_meta["akshars"],
                            "answer_sarvam_tokens": ans_meta["sarvam_tokens"],
                            "substantive_excluded_count": len(contam["subst_excluded_ids"]),
                            "ambiguous_excluded_count": len(contam["ambig_excluded_ids"]),
                            "total_excluded_distractors": len(contam["subst_excluded_ids"]) + len(contam["ambig_excluded_ids"]),
                            "substantive_excluded_ids": contam["subst_excluded_ids"],
                            "ambiguous_excluded_ids": contam["ambig_excluded_ids"],
                            "sensitivity_substantive_only_extra_docs": extra_subst_only,
                            **res,
                        }
                        records.append(rec)
                        manifests.append(
                            {
                                k: (json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v)
                                for k, v in rec.items()
                                if k not in ("prompt", "answers")
                            }
                        )
                        print(
                            f"{prompt_id}: llama={res['llama_cpp_prompt_tokens']} "
                            f"(+64={res['total_sequence_tokens_llama_cpp']}/{seq_len}), "
                            f"hf={res['hf_prompt_tokens']}, pos={res['llama_actual_position_pct']}%, "
                            f"status={res['target_status']}",
                            flush=True,
                        )
        return records, manifests

    print("=== GENERATING TRACK A ===")
    a_recs, a_man = generate_track("track_a", track_a_langs, [4096, 8192], sample_qids, TRACK_A_SEED)
    print("\n=== GENERATING TRACK B ===")
    b_recs, b_man = generate_track("track_b", track_b_langs, [4096, 8192, 12288, 16384], sample_qids, TRACK_B_SEED)

    with track_a_jsonl.open("w", encoding="utf-8") as f:
        for r in a_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pd.DataFrame(a_man).to_csv(track_a_csv, index=False)

    with track_b_jsonl.open("w", encoding="utf-8") as f:
        for r in b_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pd.DataFrame(b_man).to_csv(track_b_csv, index=False)

    print(f"\nSaved Track A ({len(a_recs)} prompts): {track_a_jsonl}, {track_a_csv}")
    print(f"Saved Track B ({len(b_recs)} prompts): {track_b_jsonl}, {track_b_csv}")


if __name__ == "__main__":
    main()
