"""Independent validator for Track A and Track B generated long-context samples.

Verifies all Requirement 7 + multi-candidate search checks before inference:
  1. Exact full-prompt token counts (llama.cpp GGUF + HF) & single BOS.
  2. 64-token generation reserve & configured context fit.
  3. Evidence appears exactly once and remains 100% intact.
  4. Actual evidence position matches manifest offsets.
  5. Zero repeated distractor passages or page IDs.
  6. Primary strict answer-contamination policy holds on every distractor in prompt.
  7. Cross-language alignment across bn, hi, ta.
  8. Sentence-boundary trimming integrity (no mid-sentence cuts).
  9. Full prompt SHA-256 & manifest reconstruction (both tracks, untrimmed & trimmed).
  10. Multi-candidate search logging invariants.
"""

import argparse
import hashlib
import json
import re
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from generate_long_context_datasets import (
    HEADER,
    MAX_FINAL_CANDIDATES,
    format_prompt,
    load_xquad_aligned_pools,
    split_sentences,
)

LLAMA_TOKENIZE_BIN = "/mnt/c/llama-cpp/llama-tokenize.exe"
GENERATION_RESERVE = 64

_LLAMA_CACHE: dict[str, list[int]] = {}


def norm_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(str(text).split()))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_word_char(ch: str) -> bool:
    return unicodedata.category(ch)[0] in ("L", "M", "N")


def boundary_contains(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    h_cf = haystack.casefold()
    n_cf = needle.casefold()
    n_len = len(h_cf)
    for m in re.compile(re.escape(n_cf)).finditer(h_cf):
        s, e = m.span()
        if (s == 0 or not is_word_char(h_cf[s - 1])) and (e == n_len or not is_word_char(h_cf[e])):
            return True
    return False


def llama_encode(gguf_win: str, text: str) -> list[int]:
    key = sha256_text(text)
    if key in _LLAMA_CACHE:
        return _LLAMA_CACHE[key]
    proc = subprocess.run(
        [LLAMA_TOKENIZE_BIN, "-m", gguf_win, "--stdin", "--ids", "--log-disable"],
        input=text.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    out_lines = [ln.strip() for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    ids = json.loads(out_lines[-1])
    _LLAMA_CACHE[key] = ids
    return ids


def extract_docs_from_prompt(prompt: str) -> list[tuple[str, str]]:
    """Parse [Document id]\\ntext blocks from complete prompt."""
    body_start = prompt.index("Documents:\n") + len("Documents:\n")
    body_end = prompt.rindex("\n\nQuestion: ")
    body = prompt[body_start:body_end]
    blocks = body.split("\n\n")
    parsed = []
    for b in blocks:
        first_nl = b.index("\n")
        header_line = b[:first_nl]
        assert header_line.startswith("[Document ") and header_line.endswith("]"), f"Bad doc header: {header_line}"
        doc_id = header_line[len("[Document ") : -1]
        parsed.append((doc_id, b[first_nl + 1 :]))
    return parsed


def validate_track(
    jsonl_path: Path,
    manifest_csv: Path,
    hf_tok: Tokenizer,
    gguf_win: str,
    dev_raw_by_lang: dict,
    xquad_pools_by_lang: dict,
    dakshina_raw_by_lang: dict,
) -> list[dict]:
    records = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    manifest = pd.read_csv(manifest_csv, keep_default_na=False)
    assert len(records) == len(manifest), f"Count mismatch: jsonl={len(records)} vs csv={len(manifest)}"

    by_q_len_pos = defaultdict(list)
    results = []

    for rec, (_, mrow) in zip(records, manifest.iterrows()):
        assert rec["prompt_id"] == mrow["prompt_id"]
        code = rec["language_code"]
        qid = rec["question_id"]
        ev_pid = rec["evidence_passage_id"]
        prompt = rec["prompt"]

        # 1. Exact token counts (llama.cpp + HF) & single BOS
        l_ids = llama_encode(gguf_win, prompt)
        h_ids = hf_tok.encode(prompt, add_special_tokens=True).ids
        assert len(l_ids) == rec["llama_cpp_prompt_tokens"] == int(mrow["llama_cpp_prompt_tokens"])
        assert len(h_ids) == rec["hf_prompt_tokens"] == int(mrow["hf_prompt_tokens"])
        assert l_ids[0] == 1 and l_ids.count(1) == 1

        # 2. Generation reserve & tolerance consistency
        assert rec["generation_reserve_tokens"] == GENERATION_RESERVE
        assert rec["total_sequence_tokens_llama_cpp"] == len(l_ids) + GENERATION_RESERVE
        target_budget = int(rec["target_prompt_budget"])
        assert target_budget == int(rec["configured_context_allocation"]) - GENERATION_RESERVE
        expected_within_8 = (target_budget - 8) <= len(l_ids) <= target_budget
        assert rec["within_8_tolerance"] is expected_within_8, f"within_8 mismatch in {rec['prompt_id']}"
        if rec["target_status"] != "unattainable_insufficient_distractors":
            assert len(l_ids) <= target_budget, f"Prompt exceeded target_budget in {rec['prompt_id']}"
            assert rec["total_sequence_tokens_llama_cpp"] <= rec["configured_context_allocation"]
            assert rec["fits_configured_context"] is True

        # 3 & 4. Evidence appears exactly once and remains 100% intact
        raw_ev_text = norm_nfc(dev_raw_by_lang[code][qid]["context"])
        assert prompt.count(raw_ev_text) == 1, f"Evidence occurrence != 1 in {rec['prompt_id']}"
        docs = extract_docs_from_prompt(prompt)
        doc_ids = [d[0] for d in docs]
        assert doc_ids.count(ev_pid) == 1, f"Evidence doc_id count != 1 in {rec['prompt_id']}"
        ev_idx = doc_ids.index(ev_pid)
        assert docs[ev_idx][1] == raw_ev_text, f"Evidence text modified in {rec['prompt_id']}"

        # 5. Re-verify llama.cpp evidence position & offsets
        header = prompt[: prompt.index("Documents:\n") + len("Documents:\n")]
        assert header == HEADER
        prefix_docs = docs[:ev_idx]
        prefix_str = header + ("\n\n".join(f"[Document {i}]\n{t}" for i, t in prefix_docs) + "\n\n" if prefix_docs else "")
        prefix_ev_str = prefix_str + f"[Document {ev_pid}]\n{raw_ev_text}"
        l_h = llama_encode(gguf_win, header)
        l_p = l_h if not prefix_docs else llama_encode(gguf_win, prefix_str)
        l_pe = llama_encode(gguf_win, prefix_ev_str)
        assert l_ids[: len(l_pe)] == l_pe
        assert len(l_p) == rec["llama_evidence_start_token"]
        assert len(l_pe) == rec["llama_evidence_end_token"]
        recomp_pos = round(100.0 * (len(l_p) - len(l_h)) / rec["llama_context_tokens"], 2)
        assert abs(recomp_pos - rec["llama_actual_position_pct"]) <= 0.01

        # 6. No repeated distractor passages or page IDs
        d_docs = [d for d in docs if d[0] != ev_pid]
        d_ids = [d[0] for d in d_docs]
        assert len(d_ids) == len(set(d_ids)) == rec["distractor_count"]
        assert d_ids == rec["distractor_doc_ids"]
        if rec["track"] == "track_b":
            pages = rec["distractor_page_ids"]
            assert len(pages) == len(set(pages)) == len(d_ids)
            assert len(rec["distractor_revision_ids"]) == len(d_ids)
            assert len(rec["distractor_urls"]) == len(d_ids)

        # 7. Answer contamination policy holds on every distractor rendered in prompt
        gold_ans = rec["answers"][0]
        for d_id, d_txt in d_docs:
            assert not boundary_contains(d_txt, gold_ans), f"Contamination leaked into {rec['prompt_id']}: {d_id}"

        # 8. Sentence-boundary trimming integrity
        pool = xquad_pools_by_lang[code] if rec["track"] == "track_a" else dakshina_raw_by_lang[code]
        if rec["final_distractor_trimmed"]:
            assert rec["suffix_distractor_count"] >= 1, f"Trimmed prompt without suffix in {rec['prompt_id']}"
            last_id, last_txt = d_docs[-1]
            stripped_tail = last_txt.rstrip('"\'”’)]')
            assert stripped_tail and stripped_tail[-1] in ("।", "॥", ".", "?", "!"), (
                f"Mid-sentence cut in {rec['prompt_id']}: {last_txt[-30:]}"
            )
            orig_txt = pool[last_id]["text"]
            orig_sents = split_sentences(orig_txt)
            k_kept = int(rec["final_distractor_sentences_kept"])
            assert 0 < k_kept < len(orig_sents) == int(rec["final_distractor_sentences_total"])
            assert " ".join(orig_sents[:k_kept]) == last_txt, (
                f"Trimmed text mismatch vs sentence prefix in {rec['prompt_id']}"
            )

        # 9. Full SHA-256 & manifest reconstruction (Track A & Track B, untrimmed & trimmed)
        prompt_sha = sha256_text(prompt)
        assert prompt_sha == rec["prompt_sha256"] == str(mrow["prompt_sha256"]), (
            f"SHA-256 mismatch in {rec['prompt_id']}"
        )
        m_doc_ids = json.loads(mrow["distractor_doc_ids"])
        pref_n = int(mrow["prefix_distractor_count"])
        assert m_doc_ids == d_ids
        assert pref_n == len(prefix_docs)

        def rebuild_doc_text(idx_in_d: int, did: str) -> str:
            txt = pool[did]["text"]
            if rec["final_distractor_trimmed"] and idx_in_d == len(m_doc_ids) - 1:
                sents = split_sentences(txt)
                return " ".join(sents[: int(mrow["final_distractor_sentences_kept"])])
            return txt

        rebuilt_docs = (
            [(did, rebuild_doc_text(i, did)) for i, did in enumerate(m_doc_ids[:pref_n])]
            + [(ev_pid, raw_ev_text)]
            + [(did, rebuild_doc_text(pref_n + j, did)) for j, did in enumerate(m_doc_ids[pref_n:])]
        )
        raw_question = norm_nfc(dev_raw_by_lang[code][qid]["question"])
        rebuilt_prompt = format_prompt(rebuilt_docs, raw_question)
        rebuilt_sha = sha256_text(rebuilt_prompt)
        assert rebuilt_sha == prompt_sha, f"Reconstructed prompt SHA-256 mismatch in {rec['prompt_id']}"

        # 10. Multi-candidate search logging invariants
        attempts_cnt = int(rec["candidate_attempts_count"])
        assert attempts_cnt == int(mrow["candidate_attempts_count"])
        assert 0 <= attempts_cnt <= MAX_FINAL_CANDIDATES
        attempts_log = rec["candidate_attempts_log"]
        assert isinstance(attempts_log, list) and len(attempts_log) == attempts_cnt
        assert attempts_log == json.loads(mrow["candidate_attempts_log"])
        rejected_ids = rec["rejected_candidate_doc_ids"]
        assert rejected_ids == json.loads(mrow["rejected_candidate_doc_ids"])
        assert set(rejected_ids).isdisjoint(set(d_ids)), f"Rejected doc appeared in prompt {rec['prompt_id']}"
        sel_id = rec["selected_final_candidate_doc_id"]
        assert sel_id == str(mrow["selected_final_candidate_doc_id"])
        assert sel_id not in rejected_ids, f"Selected doc also in rejected list in {rec['prompt_id']}"
        if sel_id:
            assert d_ids and sel_id == d_ids[-1], f"Selected candidate {sel_id} not final doc in {rec['prompt_id']}"
            assert rec["suffix_distractor_count"] >= 1
        assert bool(str(rec["selection_reason"]).strip()) and str(rec["selection_reason"]) == str(mrow["selection_reason"])

        by_q_len_pos[(qid, rec["configured_context_allocation"], rec["requested_position_pct"])].append(
            (code, ev_pid, rec["llama_cpp_prompt_tokens"], rec["llama_actual_position_pct"], rec["within_8_tolerance"], rec["target_status"])
        )

        results.append(
            {
                "prompt_id": rec["prompt_id"],
                "track": rec["track"],
                "code": code,
                "seq_len": rec["configured_context_allocation"],
                "req_pos": rec["requested_position_pct"],
                "llama_toks": rec["llama_cpp_prompt_tokens"],
                "hf_toks": rec["hf_prompt_tokens"],
                "total_seq": rec["total_sequence_tokens_llama_cpp"],
                "actual_pos": rec["llama_actual_position_pct"],
                "pos_dev": round(abs(rec["llama_actual_position_pct"] - rec["requested_position_pct"]), 4),
                "within_8": rec["within_8_tolerance"],
                "trimmed": rec["final_distractor_trimmed"],
                "candidate_attempts": attempts_cnt,
                "selected_candidate": sel_id,
                "selection_reason": rec["selection_reason"],
                "prompt_sha256": prompt_sha,
                "status": rec["target_status"],
                "validated": True,
            }
        )

    # 11. Cross-language alignment across languages
    for key, entries in by_q_len_pos.items():
        epids = {e[1] for e in entries}
        assert len(epids) == 1, f"Misaligned evidence_passage_id for {key}: {epids}"

    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/generated/validation_sample")
    parser.add_argument("--out-csv", default="metadata/validation_sample_v2_report.csv")
    args = parser.parse_args()

    root = Path(args.root)
    out_csv = Path(args.out_csv)
    if out_csv.resolve() == Path("metadata/validation_sample_report.csv").resolve():
        raise ValueError("Refusing to overwrite legacy metadata/validation_sample_report.csv")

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

    all_langs = ["bn", "hi", "ta", "mr"]
    dev_raw = {
        c: {str(x["id"]): x for x in json.loads(Path(f"data/raw/xquad_in/xquad_{c}_dev.json").read_text(encoding="utf-8"))["examples"]}
        for c in all_langs
    }
    xquad_pools, _, _ = load_xquad_aligned_pools(all_langs)
    dak_raw = {}
    for c in ["bn", "hi", "ta"]:
        dak_raw[c] = {}
        with Path(f"data/clean/dakshina/{c}.jsonl").open("r", encoding="utf-8") as f:
            for ln in f:
                o = json.loads(ln)
                dak_raw[c][o["doc_id"]] = o

    res_a = validate_track(root / "track_a.jsonl", root / "track_a_manifest.csv", hf_tok, gguf_win, dev_raw, xquad_pools, dak_raw)
    res_b = validate_track(root / "track_b.jsonl", root / "track_b_manifest.csv", hf_tok, gguf_win, dev_raw, xquad_pools, dak_raw)

    df_all = pd.DataFrame(res_a + res_b)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_csv, index=False)

    summary = (
        df_all.groupby(["track", "code", "seq_len", "status"])
        .agg(
            prompts=("prompt_id", "count"),
            all_valid=("validated", "all"),
            llama_tok_min=("llama_toks", "min"),
            llama_tok_max=("llama_toks", "max"),
            hf_tok_max=("hf_toks", "max"),
            total_seq_max=("total_seq", "max"),
            trimmed_count=("trimmed", "sum"),
            within_8_count=("within_8", "sum"),
            pos_dev_mean=("pos_dev", "mean"),
            pos_dev_max=("pos_dev", "max"),
        )
        .reset_index()
    )
    print("=== VALIDATION SUMMARY ===")
    print(summary.to_string(index=False))

    att = df_all[df_all["status"] != "unattainable_insufficient_distractors"]
    print(
        f"\nOVERALL: total={len(df_all)}, attainable={len(att)}, "
        f"within_8={int(att['within_8'].sum())}/{len(att)} ({100.0 * att['within_8'].mean():.1f}%), "
        f"trimmed={int(att['trimmed'].sum())}, "
        f"pos_dev_mean={att['pos_dev'].mean():.3f}%, pos_dev_max={att['pos_dev'].max():.2f}%"
    )
    print(f"ALL {len(df_all)} PROMPTS VALIDATED SUCCESSFULLY -> {out_csv}")


if __name__ == "__main__":
    main()
