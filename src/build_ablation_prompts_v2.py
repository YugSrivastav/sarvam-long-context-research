"""Build shared-context, budget-controlled three-variant ablation prompts (270 runs).

Constructs 90 shared Track B (Dakshina) base contexts across:
  - 10 existing development pilot question IDs
  - 3 languages (bn, hi, ta)
  - 3 context/RoPE conditions (4096 native, 8192 native, 16384 yarn_scale2)
  - Fixed middle evidence position (requested_position_pct = 50)

For each of the 90 shared contexts, embeds byte-identical evidence + distractors
inside Prompt Variants A (English), B (target-language equivalent), and C
(target-language + explicit same-language concise constraint), ensuring every
complete prompt across all three variants fits <= (seq_len - 64) under the
authoritative llama.cpp GGUF tokenizer.

Outputs (under results/ablation_v2/):
  - prompt_variants_v2.jsonl (270 rows)
  - ablation_270_manifest.csv (270 rows + balanced execution schedule)
  - token_budget_comparison.csv (90 shared-context paired A/B/C budget comparisons)
"""

import csv
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_long_context_datasets as gld  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "ablation_v2"
PROMPT_VARIANTS_JSONL = OUT_DIR / "prompt_variants_v2.jsonl"
MANIFEST_270_CSV = OUT_DIR / "ablation_270_manifest.csv"
BUDGET_CMP_CSV = OUT_DIR / "token_budget_comparison.csv"

ABLATION_LANGS = ["bn", "hi", "ta"]
ABLATION_CONDITIONS = [
    (4096, "native", "native_within_training_context"),
    (8192, "native", "native_within_training_context"),
    (16384, "yarn_scale2", "yarn_scale2_scaled"),
]
ABLATION_POS = 50
ABLATION_SCHEDULE_SEED = 20261127

VARIANT_A_SPEC = {
    "header": gld.HEADER,
    "footer_fn": lambda q: f"\n\nQuestion: {q}\nAnswer (concise phrase from the documents):",
}

VARIANT_SPECS = {
    "bn": {
        "A": VARIANT_A_SPEC,
        "B": {
            "header": (
                "শুধুমাত্র প্রদত্ত নথিগুলোর তথ্যের ভিত্তিতে প্রশ্নের উত্তর দিন। "
                "নথিগুলো থেকে সরাসরি একটি সংক্ষিপ্ত উত্তর দিন। "
                'উত্তরটি নথিগুলোতে না থাকলে "পাওয়া যায়নি" লিখুন।\n\n'
                "নথিসমূহ:\n"
            ),
            "footer_fn": lambda q: f"\n\nপ্রশ্ন: {q}\nউত্তর (নথিগুলো থেকে সংক্ষিপ্ত বাক্যাংশ):",
        },
        "C": {
            "header": (
                "শুধুমাত্র প্রদত্ত নথিগুলোর তথ্যের ভিত্তিতে প্রশ্নের উত্তর দিন। "
                "প্রশ্নটি যে ভাষায় করা হয়েছে, সেই ভাষাতেই (বাংলায়) নথিগুলো থেকে সরাসরি একটি সংক্ষিপ্ত উত্তর দিন। "
                'উত্তরটি নথিগুলোতে না থাকলে "পাওয়া যায়নি" লিখুন।\n\n'
                "নথিসমূহ:\n"
            ),
            "footer_fn": lambda q: f"\n\nপ্রশ্ন: {q}\nবাংলায় সংক্ষিপ্ত উত্তর:",
        },
    },
    "hi": {
        "A": VARIANT_A_SPEC,
        "B": {
            "header": (
                "केवल दिए गए दस्तावेज़ों के आधार पर प्रश्न का उत्तर दें। "
                "दस्तावेज़ों से सीधे एक संक्षिप्त उत्तर दें। "
                'यदि उत्तर दस्तावेज़ों में मौजूद नहीं है, तो "नहीं मिला" लिखें।\n\n'
                "दस्तावेज़:\n"
            ),
            "footer_fn": lambda q: f"\n\nप्रश्न: {q}\nउत्तर (दस्तावेज़ों से संक्षिप्त वाक्यांश):",
        },
        "C": {
            "header": (
                "केवल दिए गए दस्तावेज़ों के आधार पर प्रश्न का उत्तर दें। "
                "जिस भाषा में प्रश्न पूछा गया है, उसी भाषा (हिन्दी) में दस्तावेज़ों से सीधे एक संक्षिप्त उत्तर दें। "
                'यदि उत्तर दस्तावेज़ों में मौजूद नहीं है, तो "नहीं मिला" लिखें।\n\n'
                "दस्तावेज़:\n"
            ),
            "footer_fn": lambda q: f"\n\nप्रश्न: {q}\nहिन्दी में संक्षिप्त उत्तर:",
        },
    },
    "ta": {
        "A": VARIANT_A_SPEC,
        "B": {
            "header": (
                "வழங்கப்பட்டுள்ள ஆவணங்களின் அடிப்படையில் மட்டுமே கேள்விக்குப் பதிலளிக்கவும். "
                "ஆவணங்களிலிருந்து நேரடியாக ஒரு சுருக்கமான பதிலைத் தரவும். "
                'பதில் ஆவணங்களில் இல்லையெனில், "கிடைக்கவில்லை" எனப் பதிலளிக்கவும்.\n\n'
                "ஆவணங்கள்:\n"
            ),
            "footer_fn": lambda q: f"\n\nகேள்வி: {q}\nபதில் (ஆவணங்களிலிருந்து சுருக்கமான சொற்றொடர்):",
        },
        "C": {
            "header": (
                "வழங்கப்பட்டுள்ள ஆவணங்களின் அடிப்படையில் மட்டுமே கேள்விக்குப் பதிலளிக்கவும். "
                "கேள்வி கேட்கப்பட்டுள்ள அதே மொழியில் (தமிழில்) ஆவணங்களிலிருந்து நேரடியாகச் சுருக்கமான பதிலைத் தரவும். "
                'பதில் ஆவணங்களில் இல்லையெனில், "கிடைக்கவில்லை" எனப் பதிலளிக்கவும்.\n\n'
                "ஆவணங்கள்:\n"
            ),
            "footer_fn": lambda q: f"\n\nகேள்வி: {q}\nதமிழில் சுருக்கமான பதில்:",
        },
    },
}


def compute_variant_wrapper_overhead(
    llama_tok: gld.LlamaTokenizerClient, lang_code: str, question: str
) -> int:
    """Measure max exact extra GGUF tokens required by Variants B or C vs Variant A."""
    a_h = len(llama_tok.encode(VARIANT_SPECS[lang_code]["A"]["header"] + "[Document x]"))
    a_f = len(llama_tok.encode("x." + VARIANT_SPECS[lang_code]["A"]["footer_fn"](question)))
    max_delta = 0
    for var in ("B", "C"):
        v_h = len(llama_tok.encode(VARIANT_SPECS[lang_code][var]["header"] + "[Document x]"))
        v_f = len(llama_tok.encode("x." + VARIANT_SPECS[lang_code][var]["footer_fn"](question)))
        max_delta = max(max_delta, (v_h - a_h) + (v_f - a_f))
    return max_delta


def trim_shared_context_if_needed(
    hf_tok: Tokenizer,
    llama_tok: gld.LlamaTokenizerClient,
    lang_code: str,
    question: str,
    prefix_docs: list[dict],
    ev_doc: dict,
    suffix_docs: list[dict],
    target_budget: int,
    sents_kept: int,
    sents_total: int,
    trimmed: bool,
) -> tuple[list[dict], bool, int, int]:
    """Ensure all 3 variants fit <= target_budget using proxy pre-check + exact GGUF verification."""
    suf = [dict(d) for d in suffix_docs]
    ev_pair = (ev_doc["doc_id"], ev_doc["text"])

    def fits_all(cur_suf: list[dict]) -> bool:
        body = gld_join_body(prefix_docs, ev_pair, cur_suf)
        for var in ("A", "B", "C"):
            spec = VARIANT_SPECS[lang_code][var]
            full = spec["header"] + body + spec["footer_fn"](question)
            if len(gld.proxy_encode(hf_tok, full)) > target_budget:
                return False
        for var in ("A", "B", "C"):
            spec = VARIANT_SPECS[lang_code][var]
            full = spec["header"] + body + spec["footer_fn"](question)
            if len(llama_tok.encode(full)) > target_budget:
                return False
        return True

    while not fits_all(suf) and suf:
        last = suf[-1]
        sents = gld.split_sentences(last["text"])
        if len(sents) > 1:
            last["text"] = " ".join(sents[:-1])
            trimmed = True
            sents_kept = len(sents) - 1
            if sents_total == 0:
                sents_total = len(sents)
        else:
            suf.pop()
            trimmed = False
            sents_kept = 0
            sents_total = 0

    assert fits_all(suf), f"Unable to fit all variants for {lang_code} q={question[:30]}"
    return suf, trimmed, sents_kept, sents_total


def gld_join_body(prefix_docs: list[dict], ev_pair: tuple[str, str], suffix_docs: list[dict]) -> str:
    parts = (
        [gld.format_doc(d["doc_id"], d["text"]) for d in prefix_docs]
        + [gld.format_doc(*ev_pair)]
        + [gld.format_doc(d["doc_id"], d["text"]) for d in suffix_docs]
    )
    return "\n\n".join(parts)


def measure_variant_offsets(
    hf_tok: Tokenizer,
    llama_tok: gld.LlamaTokenizerClient,
    header: str,
    footer: str,
    prefix_docs: list[dict],
    ev_pair: tuple[str, str],
    suffix_docs: list[dict],
) -> dict:
    """Compute exact GGUF prompt token count, BOS checks, and evidence position for one variant."""
    prefix_body = "\n\n".join(gld.format_doc(d["doc_id"], d["text"]) for d in prefix_docs)
    ev_str = gld.format_doc(*ev_pair)
    suffix_body = "\n\n".join(gld.format_doc(d["doc_id"], d["text"]) for d in suffix_docs)
    full_body = prefix_body + ("\n\n" if prefix_body else "") + ev_str + ("\n\n" if suffix_body else "") + suffix_body
    prompt = header + full_body + footer

    full_ids = llama_tok.encode(prompt)
    h_ids = llama_tok.encode(header)
    assert full_ids[0] == 1 and full_ids.count(1) == 1, "BOS verification failed"

    proxy_full = gld.proxy_encode(hf_tok, prompt)
    if proxy_full == full_ids:
        hp_ids = h_ids if not prefix_body else gld.proxy_encode(hf_tok, header + prefix_body + "\n\n")
        hpe_ids = gld.proxy_encode(hf_tok, header + (prefix_body + "\n\n" if prefix_body else "") + ev_str)
        hfb_ids = gld.proxy_encode(hf_tok, header + full_body) if suffix_body else hpe_ids
    else:
        hp_ids = h_ids if not prefix_body else llama_tok.encode(header + prefix_body + "\n\n")
        hpe_ids = llama_tok.encode(header + (prefix_body + "\n\n" if prefix_body else "") + ev_str)
        hfb_ids = llama_tok.encode(header + full_body) if suffix_body else hpe_ids

    assert full_ids[: len(hp_ids)] == hp_ids, "prefix boundary mismatch"
    assert full_ids[: len(hpe_ids)] == hpe_ids, "prefix+ev boundary mismatch"
    assert full_ids[: len(hfb_ids)] == hfb_ids, "full body boundary mismatch"

    l_ctx_start = len(h_ids)
    l_ev_start = len(hp_ids)
    l_ev_end = len(hpe_ids)
    l_ctx_end = len(hfb_ids)
    l_ctx_len = l_ctx_end - l_ctx_start
    l_actual_pos = round(100.0 * (l_ev_start - l_ctx_start) / l_ctx_len, 2)
    return {
        "prompt": prompt,
        "prompt_sha256": gld.sha256_text(prompt),
        "context_body": full_body,
        "context_body_sha256": gld.sha256_text(full_body),
        "llama_cpp_prompt_tokens": len(full_ids),
        "llama_cpp_bos_token_id": full_ids[0],
        "llama_cpp_bos_count": full_ids.count(1),
        "llama_context_start_token": l_ctx_start,
        "llama_context_end_token": l_ctx_end,
        "llama_context_tokens": l_ctx_len,
        "llama_evidence_start_token": l_ev_start,
        "llama_evidence_end_token": l_ev_end,
        "llama_actual_position_pct": l_actual_pos,
    }


def reconstruct_docs_from_ids(
    clean_docs: list[dict], ev_doc: dict, body_text: str
) -> tuple[list[dict], list[dict], list[str]]:
    """Extract ordered prefix/suffix distractor dicts directly from assembled Track B prompt body."""
    by_id = {d["doc_id"]: d for d in clean_docs}
    chunks = body_text.split("\n\n[Document ")
    parsed = []
    for idx, chunk in enumerate(chunks):
        raw = chunk if idx == 0 else "[Document " + chunk
        first_nl = raw.index("\n")
        header_line = raw[:first_nl]
        doc_id = header_line.removeprefix("[Document ").removesuffix("]")
        txt = raw[first_nl + 1 :]
        parsed.append((doc_id, txt))

    ev_idx = [i for i, (did, _) in enumerate(parsed) if did == ev_doc["doc_id"]]
    assert len(ev_idx) == 1, f"Evidence occurrence count != 1: {ev_idx}"
    epos = ev_idx[0]
    prefix = []
    for did, txt in parsed[:epos]:
        d = dict(by_id[did])
        d["text"] = txt
        prefix.append(d)
    suffix = []
    for did, txt in parsed[epos + 1 :]:
        d = dict(by_id[did])
        d["text"] = txt
        suffix.append(d)
    all_ids = [did for did, _ in parsed]
    assert len(all_ids) == len(set(all_ids)), "Duplicate doc_ids found"
    return prefix, suffix, all_ids


def build_balanced_schedule(records: list[dict]) -> list[dict]:
    """Interleave runs across variant, language, and sequence_len deterministically."""
    rng = random.Random(ABLATION_SCHEDULE_SEED)
    buckets = defaultdict(list)
    for r in records:
        buckets[(r["seq_len"], r["language_code"], r["variant"])].append(r)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    scheduled = []
    idx = 0
    while True:
        progressed = False
        cycle = list(keys)
        rng.shuffle(cycle)
        for k in cycle:
            if buckets[k]:
                rec = buckets[k].pop()
                idx += 1
                rec["schedule_index"] = idx
                scheduled.append(rec)
                progressed = True
        if not progressed:
            break
    return scheduled


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    llama_tok = gld.LlamaTokenizerClient(gguf_win)

    pilot_df = pd.read_csv(gld.PILOT_10_CSV)
    pilot_qids = list(pilot_df["question_id"].astype(str))
    assert len(pilot_qids) == 10

    xquad_pools, dev_qmap, dev_examples = gld.load_xquad_aligned_pools(ABLATION_LANGS)
    dakshina_pools = {c: gld.load_dakshina_pool(c, max_tokens=700) for c in ABLATION_LANGS}

    all_records = []
    budget_rows = []
    cell_idx = 0

    for lc in ABLATION_LANGS:
        for qid in pilot_qids:
            ex = dev_examples[lc][qid]
            ev_pid = dev_qmap[lc][qid]
            ev_doc = xquad_pools[lc][ev_pid]
            question = gld.norm_nfc(ex["question"])
            answers = [gld.norm_nfc(a["text"]) for a in ex["answers"] if str(a.get("text", "")).strip()]
            gold_ans = answers[0]
            ans_meta = gld.classify_answer(gold_ans, hf_tok)

            candidates = gld.order_track_b_distractors(dakshina_pools[lc], lc, qid)
            contam = gld.filter_contaminated(candidates, gold_ans, ans_meta["is_ambiguous"])
            clean_docs = contam["clean_strict"]

            max_overhead = compute_variant_wrapper_overhead(llama_tok, lc, question)

            for seq_len, rope_cfg, rope_regime in ABLATION_CONDITIONS:
                cell_idx += 1
                target_budget = seq_len - gld.GENERATION_RESERVE
                # Reserve wrapper headroom so largest variant lands cleanly <= target_budget
                effective_seq_for_a = seq_len - max_overhead
                base_res = gld.assemble_prompt_example(
                    hf_tok, llama_tok, ev_doc, clean_docs, question, effective_seq_for_a, ABLATION_POS
                )
                raw_body = base_res["prompt"][
                    len(gld.HEADER) : len(base_res["prompt"]) - len(gld.format_footer(question))
                ]
                prefix_docs, suffix_docs, _ = reconstruct_docs_from_ids(clean_docs, ev_doc, raw_body)

                # Confirm/trim cleanly if token merge across boundaries nudges any variant over target_budget
                suffix_docs, trimmed, sents_kept, sents_total = trim_shared_context_if_needed(
                    hf_tok,
                    llama_tok,
                    lc,
                    question,
                    prefix_docs,
                    ev_doc,
                    suffix_docs,
                    target_budget,
                    base_res["final_distractor_sentences_kept"],
                    base_res["final_distractor_sentences_total"],
                    base_res["final_distractor_trimmed"],
                )

                ev_pair = (ev_doc["doc_id"], ev_doc["text"])
                all_used_d = prefix_docs + suffix_docs
                distractor_ids = [d["doc_id"] for d in all_used_d]
                assert ev_doc["doc_id"] not in distractor_ids
                assert len(distractor_ids) == len(set(distractor_ids))

                shared_context_id = f"ablation_ctx__{lc}__{qid}__seq{seq_len}__pos{ABLATION_POS}"
                var_metrics = {}
                for var in ("A", "B", "C"):
                    spec = VARIANT_SPECS[lc][var]
                    m = measure_variant_offsets(
                        hf_tok, llama_tok, spec["header"], spec["footer_fn"](question), prefix_docs, ev_pair, suffix_docs
                    )
                    assert m["llama_cpp_prompt_tokens"] <= target_budget
                    var_metrics[var] = m

                    prompt_id = f"ablation_v2__var{var}__{rope_cfg}__{lc}__{qid}__seq{seq_len}__pos{ABLATION_POS}"
                    all_records.append({
                        "ablation_run_id": prompt_id,
                        "shared_context_id": shared_context_id,
                        "schedule_index": 0,
                        "variant": var,
                        "track": "track_b_ablation_v2",
                        "language": gld.LANGUAGES[lc],
                        "language_code": lc,
                        "question_id": qid,
                        "evidence_passage_id": ev_pid,
                        "distractor_source": "dakshina_train",
                        "seq_len": seq_len,
                        "configured_context_allocation": seq_len,
                        "generation_reserve_tokens": gld.GENERATION_RESERVE,
                        "target_prompt_budget": target_budget,
                        "rope_config": rope_cfg,
                        "rope_regime": rope_regime,
                        "requested_position_pct": ABLATION_POS,
                        "question": question,
                        "answers": answers,
                        "gold_answer": gold_ans,
                        "prompt": m["prompt"],
                        "prompt_sha256": m["prompt_sha256"],
                        "shared_context_body_sha256": m["context_body_sha256"],
                        "llama_cpp_prompt_tokens": m["llama_cpp_prompt_tokens"],
                        "total_sequence_tokens_llama_cpp": m["llama_cpp_prompt_tokens"] + gld.GENERATION_RESERVE,
                        "headroom_to_target_budget": target_budget - m["llama_cpp_prompt_tokens"],
                        "fits_configured_context": (m["llama_cpp_prompt_tokens"] + gld.GENERATION_RESERVE) <= seq_len,
                        "llama_cpp_bos_token_id": m["llama_cpp_bos_token_id"],
                        "llama_cpp_bos_count": m["llama_cpp_bos_count"],
                        "llama_context_start_token": m["llama_context_start_token"],
                        "llama_context_end_token": m["llama_context_end_token"],
                        "llama_context_tokens": m["llama_context_tokens"],
                        "llama_evidence_start_token": m["llama_evidence_start_token"],
                        "llama_evidence_end_token": m["llama_evidence_end_token"],
                        "llama_actual_position_pct": m["llama_actual_position_pct"],
                        "distractor_count": len(all_used_d),
                        "prefix_distractor_count": len(prefix_docs),
                        "suffix_distractor_count": len(suffix_docs),
                        "final_distractor_trimmed": trimmed,
                        "final_distractor_sentences_kept": sents_kept,
                        "final_distractor_sentences_total": sents_total,
                        "distractor_doc_ids": distractor_ids,
                        "substantive_excluded_count": len(contam["subst_excluded_ids"]),
                        "ambiguous_excluded_count": len(contam["ambig_excluded_ids"]),
                    })

                assert (
                    var_metrics["A"]["context_body_sha256"]
                    == var_metrics["B"]["context_body_sha256"]
                    == var_metrics["C"]["context_body_sha256"]
                )
                tok_max = max(var_metrics[v]["llama_cpp_prompt_tokens"] for v in ("A", "B", "C"))
                budget_rows.append({
                    "shared_context_id": shared_context_id,
                    "language_code": lc,
                    "question_id": qid,
                    "seq_len": seq_len,
                    "rope_config": rope_cfg,
                    "target_prompt_budget": target_budget,
                    "shared_context_body_sha256": var_metrics["A"]["context_body_sha256"],
                    "distractor_count": len(all_used_d),
                    "final_distractor_trimmed": trimmed,
                    "tokens_A": var_metrics["A"]["llama_cpp_prompt_tokens"],
                    "tokens_B": var_metrics["B"]["llama_cpp_prompt_tokens"],
                    "tokens_C": var_metrics["C"]["llama_cpp_prompt_tokens"],
                    "delta_B_minus_A": var_metrics["B"]["llama_cpp_prompt_tokens"] - var_metrics["A"]["llama_cpp_prompt_tokens"],
                    "delta_C_minus_A": var_metrics["C"]["llama_cpp_prompt_tokens"] - var_metrics["A"]["llama_cpp_prompt_tokens"],
                    "max_tokens_ABC": tok_max,
                    "min_headroom_to_target": target_budget - tok_max,
                    "pos_pct_A": var_metrics["A"]["llama_actual_position_pct"],
                    "pos_pct_B": var_metrics["B"]["llama_actual_position_pct"],
                    "pos_pct_C": var_metrics["C"]["llama_actual_position_pct"],
                    "all_variants_fit_budget": tok_max <= target_budget,
                })
                if cell_idx % 10 == 0:
                    print(
                        f"[{cell_idx}/90] {shared_context_id}: "
                        f"A={var_metrics['A']['llama_cpp_prompt_tokens']}, "
                        f"B={var_metrics['B']['llama_cpp_prompt_tokens']}, "
                        f"C={var_metrics['C']['llama_cpp_prompt_tokens']} / {target_budget}",
                        flush=True,
                    )

    scheduled_records = build_balanced_schedule(all_records)
    assert len(scheduled_records) == 270

    with PROMPT_VARIANTS_JSONL.open("w", encoding="utf-8") as f:
        for r in scheduled_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest_cols = [k for k in scheduled_records[0].keys() if k not in ("prompt", "answers")]
    with MANIFEST_270_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=manifest_cols)
        w.writeheader()
        for r in scheduled_records:
            w.writerow({
                k: (json.dumps(r[k], ensure_ascii=False) if isinstance(r[k], list) else r[k])
                for k in manifest_cols
            })

    with BUDGET_CMP_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(budget_rows[0].keys()))
        w.writeheader()
        w.writerows(budget_rows)

    print(f"\nDONE: wrote {len(scheduled_records)} prompts -> {PROMPT_VARIANTS_JSONL}")
    print(f"Manifest: {MANIFEST_270_CSV} | Budget comparison: {BUDGET_CMP_CSV}")


if __name__ == "__main__":
    main()
