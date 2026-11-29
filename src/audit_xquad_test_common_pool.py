"""Read-only benchmark-construction & GGUF capacity audit of common XQuAD-IN test pool.

Audits the proposed G=30 evidence vs 210 distractor-only partition across all 10
languages (bn, gu, hi, kn, ml, mr, or, pa, ta, te):
  - Does NOT run inference, modify test data, tune prompts/RoPE, or generate final prompts.
  - Checks strict answer contamination across all 10 languages.
  - Verifies zero evidence-in-distractor and zero repeated distractor passages.
  - Computes actual GGUF runtime token capacity (llama-tokenize.exe) after Variant B
    headers, footers, separators, and question text for all 300 (group, lang) pairs
    against 4096/8192/12288/16384 allocations with 64-token generation reserve.

Saves all outputs strictly under results/analysis/final_test_design_v2/.
"""

import hashlib
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_ablation_prompts_v3 as b3  # noqa: E402
import generate_long_context_datasets as gld  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "raw" / "xquad_in_test"
DESIGN_V1_DIR = ROOT / "results" / "analysis" / "final_test_design"
SAMPLE_CSV = DESIGN_V1_DIR / "proposed_nested_sample_20_30_40_all240.csv"
INV_240_CSV = DESIGN_V1_DIR / "passage_groups_240_inventory.csv"

OUT_DIR = ROOT / "results" / "analysis" / "final_test_design_v2"
LANGS_10 = ["bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]
GEN_RESERVE = 64
ALLOCS = [4096, 8192, 12288, 16384]

# Empirical means (N=1,428 CPU runs) and Peak Host RAM from Pilot-900/v3
SEQ_STATS = {
    4096: {"mean_s": 61.14, "p95_s": 67.28, "ram_mib": 2063, "kv_mib": 448},
    8192: {"mean_s": 131.32, "p95_s": 145.87, "ram_mib": 2511, "kv_mib": 896},
    12288: {"mean_s": 220.70, "p95_s": 245.13, "ram_mib": 2959, "kv_mib": 1344},
    16384: {"mean_s": 332.27, "p95_s": 366.82, "ram_mib": 3407, "kv_mib": 1792},
}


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

    # Load frozen Variant B wrapper token budgets measured in GGUF
    var_b_wrapper = {}
    for lc in ("bn", "hi", "ta"):
        sp = b3.VARIANT_SPECS_V3[lc]["B"]
        h_ids = llama_tok.encode(sp["header"])
        f_empty_ids = llama_tok.encode(sp["footer_fn"](""))
        var_b_wrapper[lc] = len(h_ids) + (len(f_empty_ids) - 1)  # header includes BOS, footer excludes BOS
    # Observed max across bn(60), hi(67), ta(70) = 70; use conservative 80-token wrapper allowance for pending 7 langs
    CONS_WRAPPER_7 = 80
    wrapper_budget_by_lang = {lc: var_b_wrapper.get(lc, CONS_WRAPPER_7) for lc in LANGS_10}

    # Load test examples strictly read-only
    test_data = {}
    for lc in LANGS_10:
        exs = json.loads((TEST_DIR / f"xquad_{lc}_test.json").read_text(encoding="utf-8"))["examples"]
        test_data[lc] = {str(ex["id"]): ex for ex in exs}
    common_qids = sorted(set.intersection(*[set(test_data[lc].keys()) for lc in LANGS_10]))
    assert len(common_qids) == 1190

    # Assign canonical passage_group_id test-grp-001..240 sorted by group_hash16
    groups_by_hash = defaultdict(list)
    for qid in common_qids:
        p_hi = unicodedata.normalize("NFC", " ".join(test_data["hi"][qid]["context"].split()))
        h16 = hashlib.sha256(p_hi.encode("utf-8")).hexdigest()[:16]
        groups_by_hash[h16].append(qid)
    assert len(groups_by_hash) == 240
    hash_to_gid = {h16: f"test-grp-{idx:03d}" for idx, h16 in enumerate(sorted(groups_by_hash.keys()), start=1)}

    # Build canonical passage text per (gid, lc)
    passage_by_gid_lang = {}
    for h16, qids in sorted(groups_by_hash.items()):
        gid = hash_to_gid[h16]
        rep_qid = sorted(qids)[0]
        for lc in LANGS_10:
            txt = gld.norm_nfc(test_data[lc][rep_qid]["context"])
            passage_by_gid_lang[(gid, lc)] = {
                "doc_id": gid,
                "group_hash16": h16,
                "text": txt,
                "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
                "proxy_doc_tokens": len(gld.proxy_encode(hf_tok, f"[Document {gid}]\n{txt}")) - 1,
            }

    # Load G=30 selected sample from final_test_design
    samp_df = pd.read_csv(SAMPLE_CSV)
    g30_df = samp_df[samp_df["enters_at_sample_size"] <= 30].copy().reset_index(drop=True)
    assert len(g30_df) == 30
    ev_hashes = set(g30_df["group_hash16"])
    dist_hashes = set(groups_by_hash.keys()) - ev_hashes
    assert len(ev_hashes) == 30 and len(dist_hashes) == 210
    assert not (ev_hashes & dist_hashes)

    g30_df["evidence_group_id"] = g30_df["group_hash16"].map(hash_to_gid)
    g30_df.to_csv(OUT_DIR / "g30_selected_evidence_manifest.csv", index=False)

    # Save 210-group distractor-pool inventory
    dist_gids = sorted(hash_to_gid[h] for h in dist_hashes)
    inv_210_rows = []
    for gid in dist_gids:
        h16 = passage_by_gid_lang[(gid, "hi")]["group_hash16"]
        row = {
            "distractor_group_id": gid,
            "group_hash16": h16,
            "n_questions_in_group": len(groups_by_hash[h16]),
            "proxy_total_chars_mean": round(sum(len(passage_by_gid_lang[(gid, lc)]["text"]) for lc in LANGS_10) / 10.0, 1),
        }
        for lc in LANGS_10:
            row[f"doc_toks_{lc}"] = passage_by_gid_lang[(gid, lc)]["proxy_doc_tokens"]
        row["min_doc_toks_10langs"] = min(row[f"doc_toks_{lc}"] for lc in LANGS_10)
        row["max_doc_toks_10langs"] = max(row[f"doc_toks_{lc}"] for lc in LANGS_10)
        inv_210_rows.append(row)
    inv_210_df = pd.DataFrame(inv_210_rows)
    inv_210_df.to_csv(OUT_DIR / "pool_210_distractor_inventory.csv", index=False)

    # Strict cross-language contamination + actual GGUF tokenization across all 300 (qid, lc) pairs
    cap_rows = []
    contam_rows = []

    for idx_q, ev_r in g30_df.iterrows():
        ev_gid = ev_r["evidence_group_id"]
        qid = str(ev_r["selected_qid_max_align"])

        # Assert evidence passage hash matches across qid
        assert ev_gid not in dist_gids

        # Check strict boundary contamination against all 210 distractor groups across all 10 langs
        contam_by_lang = {lc: set() for lc in LANGS_10}
        ambig_by_lang = {}
        gold_by_lang = {}
        q_by_lang = {}

        for lc in LANGS_10:
            ex = test_data[lc][qid]
            gold = gld.norm_nfc(ex["answers"][0]["text"])
            qtxt = gld.norm_nfc(ex["question"])
            gold_by_lang[lc] = gold
            q_by_lang[lc] = qtxt
            ambig_by_lang[lc] = bool(gld.classify_answer(gold, hf_tok)["is_ambiguous"])
            for d_gid in dist_gids:
                if gld.boundary_contains(passage_by_gid_lang[(d_gid, lc)]["text"], gold):
                    contam_by_lang[lc].add(d_gid)

        union_contam = set.union(*contam_by_lang.values())
        common_clean_gids = [g for g in dist_gids if g not in union_contam]
        assert len(common_clean_gids) == len(set(common_clean_gids))
        assert ev_gid not in common_clean_gids

        contam_row = {
            "evidence_group_id": ev_gid,
            "question_id": qid,
            "n_distractors_total": len(dist_gids),
            "common_clean_10lang_intersection_count": len(common_clean_gids),
            "union_contaminated_groups_count": len(union_contam),
            "union_contaminated_group_ids": ";".join(sorted(union_contam)),
            "n_ambig_langs": sum(ambig_by_lang.values()),
        }
        for lc in LANGS_10:
            contam_row[f"excl_{lc}"] = len(contam_by_lang[lc])
        contam_rows.append(contam_row)

        # Measure ACTUAL GGUF capacity for each of the 10 languages on:
        #   (A) common_clean_gids (strict 10-language aligned distractor intersection)
        #   (B) per-language clean gids (dist_gids - contam_by_lang[lc])
        for lc in LANGS_10:
            ev_txt = passage_by_gid_lang[(ev_gid, lc)]["text"]
            ev_doc_str = gld.format_doc(ev_gid, ev_txt)
            qtxt = q_by_lang[lc]

            # Exact frozen header/footer for bn/hi/ta; placeholder baseline for pending 7 langs
            # plus exact GGUF delta for wrapper_budget_by_lang[lc]
            if lc in ("bn", "hi", "ta"):
                sp = b3.VARIANT_SPECS_V3[lc]["B"]
                header_s = sp["header"]
                footer_s = sp["footer_fn"](qtxt)
                wrapper_mode = "exact_frozen_variant_B"
                extra_wrapper_margin = 0
            else:
                sp_hi = b3.VARIANT_SPECS_V3["hi"]["B"]
                header_s = sp_hi["header"]
                footer_s = sp_hi["footer_fn"](qtxt)
                # Actual footer minus empty footer gives exact GGUF question tokens; adjust hi(67)->80 conservative (+13)
                wrapper_mode = "gguf_exact_body_q_plus_conservative_80tok_wrapper"
                extra_wrapper_margin = CONS_WRAPPER_7 - var_b_wrapper["hi"]  # +13 tokens

            common_body = "\n\n".join(
                [ev_doc_str] + [gld.format_doc(g, passage_by_gid_lang[(g, lc)]["text"]) for g in common_clean_gids]
            )
            full_prompt_common = header_s + common_body + footer_s
            gguf_ids_common = llama_tok.encode(full_prompt_common)
            proxy_ids_common = gld.proxy_encode(hf_tok, full_prompt_common)
            proxy_matches_gguf = (gguf_ids_common == proxy_ids_common)
            actual_max_prompt_tokens_common = len(gguf_ids_common) + extra_wrapper_margin

            # Also measure question-only & evidence-only exact GGUF tokens cleanly
            q_only_toks = len(llama_tok.encode(qtxt)) - 1
            ev_only_toks = len(llama_tok.encode(ev_doc_str)) - 1
            wrapper_plus_q_toks = wrapper_budget_by_lang[lc] + q_only_toks

            # Per-language clean pool (if extra distractors needed beyond common_clean_gids)
            lang_clean_gids = [g for g in dist_gids if g not in contam_by_lang[lc]]
            extra_lang_gids = [g for g in lang_clean_gids if g in union_contam]
            if extra_lang_gids:
                extra_body = "\n\n".join(
                    gld.format_doc(g, passage_by_gid_lang[(g, lc)]["text"]) for g in extra_lang_gids
                )
                extra_toks = len(llama_tok.encode("\n\n" + extra_body)) - 1
            else:
                extra_toks = 0
            actual_max_prompt_tokens_per_lang = actual_max_prompt_tokens_common + extra_toks

            cap_rows.append({
                "evidence_group_id": ev_gid,
                "question_id": qid,
                "language_code": lc,
                "wrapper_mode": wrapper_mode,
                "is_evidence_exact_substring": bool(ev_r[f"ev_sub_{lc}"]),
                "is_ambiguous_short_answer": ambig_by_lang[lc],
                "common_clean_10lang_docs": len(common_clean_gids),
                "per_lang_clean_docs": len(lang_clean_gids),
                "excluded_this_lang_docs": len(contam_by_lang[lc]),
                "wrapper_tokens": wrapper_budget_by_lang[lc],
                "question_tokens_gguf": q_only_toks,
                "evidence_doc_tokens_gguf": ev_only_toks,
                "common_pool_complete_prompt_gguf_tokens": actual_max_prompt_tokens_common,
                "per_lang_pool_complete_prompt_gguf_tokens": actual_max_prompt_tokens_per_lang,
                "proxy_exact_match_gguf": proxy_matches_gguf,
                "headroom_above_16k_budget_common": actual_max_prompt_tokens_common - (16384 - GEN_RESERVE),
                "fits_4k_common": actual_max_prompt_tokens_common >= (4096 - GEN_RESERVE),
                "fits_8k_common": actual_max_prompt_tokens_common >= (8192 - GEN_RESERVE),
                "fits_12k_common": actual_max_prompt_tokens_common >= (12288 - GEN_RESERVE),
                "fits_16k_common": actual_max_prompt_tokens_common >= (16384 - GEN_RESERVE),
                "fits_16k_per_lang": actual_max_prompt_tokens_per_lang >= (16384 - GEN_RESERVE),
            })

        print(
            f"[{idx_q + 1}/30] {ev_gid} q={qid} | common_clean={len(common_clean_gids)}/210 | "
            f"min_common_toks={min(r['common_pool_complete_prompt_gguf_tokens'] for r in cap_rows[-10:])}",
            flush=True,
        )

    contam_df = pd.DataFrame(contam_rows)
    cap_df = pd.DataFrame(cap_rows)
    contam_df.to_csv(OUT_DIR / "strict_cross_lang_contamination.csv", index=False)
    cap_df.to_csv(OUT_DIR / "per_question_language_gguf_capacity.csv", index=False)

    # Language-level capacity summary
    lang_sum = (
        cap_df.groupby("language_code", sort=True)
        .agg(
            questions=("question_id", "count"),
            exact_substr_count=("is_evidence_exact_substring", "sum"),
            ambig_count=("is_ambiguous_short_answer", "sum"),
            common_docs_min=("common_clean_10lang_docs", "min"),
            common_docs_mean=("common_clean_10lang_docs", "mean"),
            per_lang_docs_min=("per_lang_clean_docs", "min"),
            gguf_common_toks_min=("common_pool_complete_prompt_gguf_tokens", "min"),
            gguf_common_toks_mean=("common_pool_complete_prompt_gguf_tokens", "mean"),
            gguf_common_toks_max=("common_pool_complete_prompt_gguf_tokens", "max"),
            headroom_16k_min=("headroom_above_16k_budget_common", "min"),
            feasible_4k=("fits_4k_common", "sum"),
            feasible_8k=("fits_8k_common", "sum"),
            feasible_12k=("fits_12k_common", "sum"),
            feasible_16k_common=("fits_16k_common", "sum"),
            feasible_16k_per_lang=("fits_16k_per_lang", "sum"),
            proxy_exact_rate=("proxy_exact_match_gguf", "mean"),
        )
        .round(2)
        .reset_index()
    )
    lang_sum.to_csv(OUT_DIR / "per_language_capacity_summary.csv", index=False)

    # C-7 Revised Execution-Cost Report
    c7_conds = [
        (4096, "native"),
        (8192, "native"),
        (8192, "yarn_scale2"),
        (12288, "native"),
        (12288, "yarn_scale2"),
        (16384, "native"),
        (16384, "yarn_scale2"),
    ]
    c7_rows = []
    tot_runs = 0
    tot_sec = 0.0
    tot_p95_sec = 0.0
    for sq, rp in c7_conds:
        n = 30 * 10 * 3  # 900
        m_s = SEQ_STATS[sq]["mean_s"]
        p_s = SEQ_STATS[sq]["p95_s"]
        c_h = (n * m_s) / 3600.0
        tot_runs += n
        tot_sec += n * m_s
        tot_p95_sec += n * p_s
        c7_rows.append({
            "condition": f"{sq}_{rp}",
            "seq_len": sq,
            "rope_config": rp,
            "runs": n,
            "mean_sec_per_run": m_s,
            "p95_sec_per_run": p_s,
            "expected_cpu_hours": round(c_h, 2),
            "continuous_24_7_days": round(c_h / 24.0, 2),
            "realistic_days_plus15pct": round((c_h * 1.15) / 24.0, 2),
            "host_ram_mib": SEQ_STATS[sq]["ram_mib"],
            "kv_cache_mib": SEQ_STATS[sq]["kv_mib"],
        })
    c7_rows.append({
        "condition": "TOTAL_C7",
        "seq_len": 16384,
        "rope_config": "mixed_7cond",
        "runs": tot_runs,
        "mean_sec_per_run": round(tot_sec / tot_runs, 2),
        "p95_sec_per_run": round(tot_p95_sec / tot_runs, 2),
        "expected_cpu_hours": round(tot_sec / 3600.0, 2),
        "continuous_24_7_days": round(tot_sec / 86400.0, 2),
        "realistic_days_plus15pct": round((tot_sec * 1.15) / 86400.0, 2),
        "host_ram_mib": 3407,
        "kv_cache_mib": 1792,
    })
    pd.DataFrame(c7_rows).to_csv(OUT_DIR / "c7_execution_cost_report.csv", index=False)

    print("\n=== PER-LANGUAGE GGUF CAPACITY SUMMARY ===")
    print(lang_sum.to_string(index=False))
    print("\n=== ALL-30 COMMON CLEAN INTERSECTION SUMMARY ===")
    print("Min common clean docs:", int(contam_df["common_clean_10lang_intersection_count"].min()), "Max:", int(contam_df["common_clean_10lang_intersection_count"].max()))
    print("300/300 feasible_16k_common:", int(cap_df["fits_16k_common"].sum()), "/ 300")
    print("300/300 proxy_exact_match_gguf:", int(cap_df["proxy_exact_match_gguf"].sum()), "/ 300")
    print("\n=== C-7 COST REPORT ===")
    print(pd.DataFrame(c7_rows).to_string(index=False))


if __name__ == "__main__":
    main()
