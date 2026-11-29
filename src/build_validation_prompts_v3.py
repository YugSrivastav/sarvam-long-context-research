"""Build frozen Variant B prompts for the 8 reserved XQuAD-IN dev passage groups.

Strictly uses:
  - Variant B verbatim from ablation_v3 (asserted against prompt_variants_v3.jsonl)
  - The 8 reserved dev passage groups (allocation == 'prompt_validation_8groups')
  - All 86 exact-substring-aligned eligible examples (26 bn, 36 hi, 24 ta),
    including all 8 short/ambiguous-flagged answers and all 8 passage groups,
    with 13 question IDs tagged as the paired multilingual all-3 subset
  - 3 experimental conditions: 4096 native, 8192 native, 16384 yarn_scale2 (258 runs)
  - Track B Dakshina distractors (max_tokens=700), strict contamination filtering
    (clean_strict), 50% evidence position target, 64-token generation reserve,
    and exact GGUF runtime tokenization via llama-tokenize.exe

Saves all outputs strictly under results/inference/ablation_v3_validation/.
Does NOT access data/raw/xquad_in_test/.
"""

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_ablation_prompts_v2 as b2  # noqa: E402
import build_ablation_prompts_v3 as b3  # noqa: E402
import generate_long_context_datasets as gld  # noqa: E402
import run_sarvam_inference as rsi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GROUPS_CSV = ROOT / "results" / "analysis" / "prompt_diagnostic_audit" / "dev_vs_validation_passage_groups.csv"
V3_PROMPTS_JSONL = ROOT / "results" / "ablation_v3" / "prompt_variants_v3.jsonl"
V3_HASHES_JSON = ROOT / "results" / "ablation_v3" / "ablation_config_hashes_v3.json"
FROZEN_CFG_JSON = ROOT / "results" / "inference" / "frozen_inference_config_v2.json"

OUT_DIR = ROOT / "results" / "inference" / "ablation_v3_validation"
PROMPTS_OUT_JSONL = OUT_DIR / "validation_prompts_258.jsonl"
MANIFEST_OUT_CSV = OUT_DIR / "validation_258_manifest.csv"
ELIGIBILITY_CSV = OUT_DIR / "validation_eligibility_audit.csv"
HASHES_OUT_JSON = OUT_DIR / "validation_config_hashes.json"

VAL_LANGS = ["bn", "hi", "ta"]
VAL_SCHEDULE_SEED = 20261128


def verify_frozen_variant_b_from_v3() -> None:
    """Assert Variant B headers/footers match frozen prompt_variants_v3.jsonl verbatim."""
    seen = set()
    with V3_PROMPTS_JSONL.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if obj["variant"] != "B":
                continue
            lc = obj["language_code"]
            if lc in seen:
                continue
            spec = b3.VARIANT_SPECS_V3[lc]["B"]
            q = obj["question"]
            assert obj["prompt"].startswith(spec["header"]), f"Header mismatch vs v3 for {lc}"
            assert obj["prompt"].endswith(spec["footer_fn"](q)), f"Footer mismatch vs v3 for {lc}"
            seen.add(lc)
            if len(seen) == 3:
                break
    assert seen == {"bn", "hi", "ta"}, f"Missing Variant B languages in v3: {seen}"


def build_balanced_val_schedule(records: list[dict]) -> list[dict]:
    """Deterministically interleave across (seq_len, language_code) buckets."""
    rng = random.Random(VAL_SCHEDULE_SEED)
    buckets = defaultdict(list)
    for r in records:
        buckets[(r["seq_len"], r["language_code"])].append(r)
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
    verify_frozen_variant_b_from_v3()

    resolved_model, win_model, model_sha = rsi.resolve_and_verify_model()
    _, cfg_sha = rsi.build_frozen_config(resolved_model, win_model, model_sha)
    frozen_disk = json.loads(FROZEN_CFG_JSON.read_text(encoding="utf-8"))
    assert frozen_disk.get("config_sha256") == cfg_sha

    hf_tok = Tokenizer.from_file(
        hf_hub_download("sarvamai/sarvam-1", filename="tokenizer.json", local_files_only=True)
    )
    gguf_wsl = Path(
        hf_hub_download("bartowski/sarvam-1-GGUF", filename="sarvam-1-Q4_K_M.gguf", local_files_only=True)
    ).resolve()
    assert gld.sha256_file(gguf_wsl) == model_sha
    gguf_win = (
        "C:" + str(gguf_wsl)
        if str(gguf_wsl).startswith("/mnt/c")
        else r"\\wsl.localhost\Ubuntu" + str(gguf_wsl).replace("/", "\\")
    )
    llama_tok = gld.LlamaTokenizerClient(gguf_win)

    grp_df = pd.read_csv(GROUPS_CSV)
    val_grps = grp_df[grp_df["allocation"] == "prompt_validation_8groups"].copy()
    assert len(val_grps) == 8

    qid_to_grp = {}
    for _, gr in val_grps.iterrows():
        for qid in str(gr["question_ids"]).split(";"):
            qid_to_grp[qid] = {
                "passage_group_id": str(gr["dev_group_index"]),
                "passage_group_hash16": str(gr["passage_group_hash16"]),
            }
    assert len(qid_to_grp) == 47

    xquad_pools, dev_qmap, dev_examples = gld.load_xquad_aligned_pools(VAL_LANGS)
    dakshina_pools = {c: gld.load_dakshina_pool(c, max_tokens=700) for c in VAL_LANGS}

    eligibility_rows = []
    eligible_items = []
    for lc in VAL_LANGS:
        for qid in sorted(qid_to_grp.keys()):
            ex = dev_examples[lc][qid]
            ev_pid = dev_qmap[lc][qid]
            ev_doc = xquad_pools[lc][ev_pid]
            question = gld.norm_nfc(ex["question"])
            answers = [gld.norm_nfc(a["text"]) for a in ex["answers"] if str(a.get("text", "")).strip()]
            gold_ans = answers[0]
            ev_sub = gld.boundary_contains(ev_doc["text"], gold_ans)
            ans_meta = gld.classify_answer(gold_ans, hf_tok)

            candidates = gld.order_track_b_distractors(dakshina_pools[lc], lc, qid)
            contam = gld.filter_contaminated(candidates, gold_ans, ans_meta["is_ambiguous"])
            clean_docs = contam["clean_strict"]
            clean_toks = sum(d["tokens"] for d in clean_docs)
            has_16k_cap = clean_toks >= 16500
            eligible = bool(ev_sub and has_16k_cap)

            ginfo = qid_to_grp[qid]
            eligibility_rows.append({
                "language_code": lc,
                "passage_group_id": ginfo["passage_group_id"],
                "passage_group_hash16": ginfo["passage_group_hash16"],
                "question_id": qid,
                "evidence_passage_id": ev_pid,
                "gold_answer": gold_ans,
                "is_evidence_exact_substring": ev_sub,
                "is_ambiguous_short_answer": ans_meta["is_ambiguous"],
                "clean_strict_docs": len(clean_docs),
                "clean_strict_tokens": clean_toks,
                "substantive_excluded_count": len(contam["subst_excluded_ids"]),
                "ambiguous_excluded_count": len(contam["ambig_excluded_ids"]),
                "eligible_for_validation": eligible,
                "exclusion_reason": "" if ev_sub else "gold_answer_not_exact_substring_in_evidence_passage",
            })
            if eligible:
                eligible_items.append({
                    "lc": lc,
                    "qid": qid,
                    "ginfo": ginfo,
                    "ev_pid": ev_pid,
                    "ev_doc": ev_doc,
                    "question": question,
                    "answers": answers,
                    "gold_ans": gold_ans,
                    "ans_meta": ans_meta,
                    "clean_docs": clean_docs,
                    "contam": contam,
                })

    el_df = pd.DataFrame(eligibility_rows)
    lang_counts = Counter(x["lc"] for x in eligible_items)
    assert dict(lang_counts) == {"bn": 26, "hi": 36, "ta": 24}, f"Unexpected counts: {lang_counts}"
    all3_qids = set(
        el_df[el_df["eligible_for_validation"]].groupby("question_id")["language_code"].nunique().loc[lambda s: s == 3].index
    )
    assert len(all3_qids) == 13, f"Expected 13 all-3 QIDs, got {len(all3_qids)}"

    el_df["is_all3_paired_qid"] = el_df["question_id"].isin(all3_qids) & el_df["eligible_for_validation"]
    el_df.to_csv(ELIGIBILITY_CSV, index=False)

    orig_header = gld.HEADER
    orig_footer_fn = gld.format_footer
    all_records = []
    try:
        for idx_item, item in enumerate(eligible_items, start=1):
            lc = item["lc"]
            qid = item["qid"]
            spec_b = b3.VARIANT_SPECS_V3[lc]["B"]
            gld.HEADER = spec_b["header"]
            gld.format_footer = spec_b["footer_fn"]

            for seq_len, rope_cfg, rope_regime in b2.ABLATION_CONDITIONS:
                res = gld.assemble_prompt_example(
                    hf_tok, llama_tok, item["ev_doc"], item["clean_docs"], item["question"], seq_len, b2.ABLATION_POS
                )
                assert res["fits_configured_context"], f"Budget overflow: {lc} {qid} {seq_len}"
                assert res["llama_cpp_bos_token_id"] == 1 and res["llama_cpp_bos_count"] == 1
                assert res["prompt"].startswith(spec_b["header"])
                assert res["prompt"].endswith(spec_b["footer_fn"](item["question"]))
                assert item["ev_doc"]["doc_id"] not in res["distractor_doc_ids"]

                raw_body = res["prompt"][len(spec_b["header"]) : len(res["prompt"]) - len(spec_b["footer_fn"](item["question"]))]
                body_sha = gld.sha256_text(raw_body)
                target_budget = seq_len - gld.GENERATION_RESERVE
                run_id = f"ablation_v3_val__varB__{rope_cfg}__{lc}__{qid}__seq{seq_len}__pos{b2.ABLATION_POS}"
                shared_ctx_id = f"ablation_v3_val_ctx__{lc}__{qid}__seq{seq_len}__pos{b2.ABLATION_POS}"

                all_records.append({
                    "ablation_run_id": run_id,
                    "shared_context_id": shared_ctx_id,
                    "schedule_index": 0,
                    "variant": "B",
                    "track": "track_b_ablation_v3_validation",
                    "passage_group_id": item["ginfo"]["passage_group_id"],
                    "passage_group_hash16": item["ginfo"]["passage_group_hash16"],
                    "is_all3_paired_qid": qid in all3_qids,
                    "is_ambiguous_short_answer": item["ans_meta"]["is_ambiguous"],
                    "language": gld.LANGUAGES[lc],
                    "language_code": lc,
                    "question_id": qid,
                    "evidence_passage_id": item["ev_pid"],
                    "distractor_source": "dakshina_train",
                    "seq_len": seq_len,
                    "configured_context_allocation": seq_len,
                    "generation_reserve_tokens": gld.GENERATION_RESERVE,
                    "target_prompt_budget": target_budget,
                    "rope_config": rope_cfg,
                    "rope_regime": rope_regime,
                    "requested_position_pct": b2.ABLATION_POS,
                    "question": item["question"],
                    "answers": item["answers"],
                    "gold_answer": item["gold_ans"],
                    "prompt": res["prompt"],
                    "prompt_sha256": res["prompt_sha256"],
                    "shared_context_body_sha256": body_sha,
                    "llama_cpp_prompt_tokens": res["llama_cpp_prompt_tokens"],
                    "total_sequence_tokens_llama_cpp": res["total_sequence_tokens_llama_cpp"],
                    "headroom_to_target_budget": target_budget - res["llama_cpp_prompt_tokens"],
                    "fits_configured_context": res["fits_configured_context"],
                    "llama_cpp_bos_token_id": res["llama_cpp_bos_token_id"],
                    "llama_cpp_bos_count": res["llama_cpp_bos_count"],
                    "llama_context_start_token": res["llama_context_start_token"],
                    "llama_context_end_token": res["llama_context_end_token"],
                    "llama_context_tokens": res["llama_context_tokens"],
                    "llama_evidence_start_token": res["llama_evidence_start_token"],
                    "llama_evidence_end_token": res["llama_evidence_end_token"],
                    "llama_actual_position_pct": res["llama_actual_position_pct"],
                    "distractor_count": res["distractor_count"],
                    "prefix_distractor_count": res["prefix_distractor_count"],
                    "suffix_distractor_count": res["suffix_distractor_count"],
                    "final_distractor_trimmed": res["final_distractor_trimmed"],
                    "final_distractor_sentences_kept": res["final_distractor_sentences_kept"],
                    "final_distractor_sentences_total": res["final_distractor_sentences_total"],
                    "distractor_doc_ids": res["distractor_doc_ids"],
                    "substantive_excluded_count": len(item["contam"]["subst_excluded_ids"]),
                    "ambiguous_excluded_count": len(item["contam"]["ambig_excluded_ids"]),
                })
            if idx_item % 10 == 0 or idx_item == len(eligible_items):
                print(f"Assembled [{idx_item}/{len(eligible_items)}] ({lc} {qid})", flush=True)
    finally:
        gld.HEADER = orig_header
        gld.format_footer = orig_footer_fn

    scheduled = build_balanced_val_schedule(all_records)
    assert len(scheduled) == 258

    with PROMPTS_OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in scheduled:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest_cols = [k for k in scheduled[0].keys() if k not in ("prompt", "answers")]
    with MANIFEST_OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=manifest_cols)
        w.writeheader()
        for r in scheduled:
            w.writerow({
                k: (json.dumps(r[k], ensure_ascii=False) if isinstance(r[k], list) else r[k])
                for k in manifest_cols
            })

    hashes = {
        "schema_version": "sarvam1_ablation_v3_validation_hashes",
        "selected_variant": "B",
        "source_variant_spec": "results/ablation_v3/prompt_variants_v3.jsonl (Variant B verbatim)",
        "execution_order_seed": VAL_SCHEDULE_SEED,
        "model": {
            "hf_repo": "bartowski/sarvam-1-GGUF",
            "filename": "sarvam-1-Q4_K_M.gguf",
            "gguf_sha256": model_sha,
            "size_bytes": gguf_wsl.stat().st_size,
        },
        "inference_config_v2_internal_sha256": cfg_sha,
        "validation_summary": {
            "reserved_passage_groups": 8,
            "total_common_qids_across_8_groups": 47,
            "total_dev_items_in_8_groups": 141,
            "eligible_examples_total": len(eligible_items),
            "eligible_by_language": dict(sorted(lang_counts.items())),
            "all3_paired_qids": len(all3_qids),
            "ambiguous_short_answers_retained": sum(1 for x in eligible_items if x["ans_meta"]["is_ambiguous"]),
            "total_planned_runs": len(scheduled),
        },
        "files": {
            f"results/inference/ablation_v3_validation/{p.name}": {
                "sha256": gld.sha256_file(p),
                "bytes": p.stat().st_size,
            }
            for p in (PROMPTS_OUT_JSONL, MANIFEST_OUT_CSV, ELIGIBILITY_CSV)
        },
    }
    HASHES_OUT_JSON.write_text(json.dumps(hashes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"DONE: built {len(scheduled)} validation prompts -> {PROMPTS_OUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
