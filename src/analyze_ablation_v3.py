"""Extraction, Scoring, Language-Compliance & Paired Analysis for ablation_v3 (270 runs).

Uses strictly frozen artifacts:
  - results/inference/ablation_v3/raw_generations.jsonl (preserved byte-for-byte)
  - results/ablation_v3/ablation_270_manifest_v3.csv
  - results/ablation_v3/ablation_config_hashes_v3.json
  - src/answer_extraction_v2.py (Protocol v2)
  - src/scoring_metrics.py (normalization_spec_v1 EM & whitespace Token F1)
  - src/language_compliance_v2.py (evaluation_criteria_v2)

Creates all deliverables cleanly under results/analysis/ablation_v3/.
Does NOT access XQuAD test data, evaluate the 8 reserved validation groups,
or modify frozen ablation_v3 prompts or Pilot-900 outputs.
"""

import csv
import json
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pilot_900 as ap9  # noqa: E402
from answer_extraction_v2 import extract_answer_v2  # noqa: E402
from language_compliance_v2 import classify_language_compliance  # noqa: E402
from scoring_metrics import compute_em_f1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INF_DIR = ROOT / "results" / "inference" / "ablation_v3"
RAW_JSONL = INF_DIR / "raw_generations.jsonl"
RUNS_MANIFEST_CSV = INF_DIR / "runs_manifest.csv"

V3_DIR = ROOT / "results" / "ablation_v3"
MANIFEST_V3_CSV = V3_DIR / "ablation_270_manifest_v3.csv"
PROMPTS_V3_JSONL = V3_DIR / "prompt_variants_v3.jsonl"
HASHES_V3_JSON = V3_DIR / "ablation_config_hashes_v3.json"
PILOT_10_CSV = ROOT / "metadata" / "pilot_10_questions_design.csv"
XQUAD_DEV_DIR = ROOT / "data" / "raw" / "xquad_in"

OUT_DIR = ROOT / "results" / "analysis" / "ablation_v3"


def agg_summary_row(df_sub: pd.DataFrame, extra_cols: dict) -> dict:
    """Aggregate retrieval, language-compliance, and diagnostic counts over df_sub."""
    n = len(df_sub)
    q_em = df_sub.groupby("question_id", sort=True)["em"].mean().to_numpy()
    q_f1 = df_sub.groupby("question_id", sort=True)["token_f1"].mean().to_numpy()
    q_lc = df_sub.groupby("question_id", sort=True)["is_language_compliant_int"].mean().to_numpy()

    s_em = ap9.clustered_mean_ci(q_em)
    s_f1 = ap9.clustered_mean_ci(q_f1)
    s_lc = ap9.clustered_mean_ci(q_lc)

    valid_sub = df_sub[~df_sub["is_malformed_or_ambiguous"]]
    n_valid = len(valid_sub)

    empty_cnt = int(df_sub["empty_extraction"].sum())
    mal_cnt = int(df_sub["is_malformed_or_ambiguous"].sum())
    rep_cnt = int(df_sub["repetitive_loop"].sum())
    long_cnt = int(df_sub["long_unstopped_span"].sum())
    cat_counts = Counter(df_sub["compliance_category"])

    row = dict(extra_cols)
    row.update({
        "n_runs": n,
        "n_questions": s_em["n_clusters"],
        "em_mean": s_em["mean"],
        "em_cluster_sd": s_em["cluster_sd"],
        "em_ci95_low": s_em["ci95_low"],
        "em_ci95_high": s_em["ci95_high"],
        "f1_mean": s_f1["mean"],
        "f1_cluster_sd": s_f1["cluster_sd"],
        "f1_ci95_low": s_f1["ci95_low"],
        "f1_ci95_high": s_f1["ci95_high"],
        "lang_compliant_rate": s_lc["mean"],
        "lang_compliant_cluster_sd": s_lc["cluster_sd"],
        "lang_compliant_ci95_low": s_lc["ci95_low"],
        "lang_compliant_ci95_high": s_lc["ci95_high"],
        "lang_compliant_count": int(df_sub["is_language_compliant_int"].sum()),
        "ascii_english_drift_count": int(cat_counts["ascii_english_drift"]),
        "mixed_unprompted_ascii_count": int(cat_counts["mixed_target_with_unprompted_ascii"]),
        "non_target_or_ufffd_count": int(cat_counts["non_target_script_or_ufffd"]),
        "empty_count": empty_cnt,
        "empty_pct": round(100.0 * empty_cnt / n, 2),
        "malformed_count": mal_cnt,
        "malformed_pct": round(100.0 * mal_cnt / n, 2),
        "repetitive_loop_count": rep_cnt,
        "repetitive_loop_pct": round(100.0 * rep_cnt / n, 2),
        "long_unstopped_span_count": long_cnt,
        "long_unstopped_span_pct": round(100.0 * long_cnt / n, 2),
        "cond_valid_n": n_valid,
        "cond_valid_em_mean": round(float(valid_sub["em"].mean()), 6) if n_valid else None,
        "cond_valid_f1_mean": round(float(valid_sub["token_f1"].mean()), 6) if n_valid else None,
        "cond_valid_lang_compliant_rate": round(float(valid_sub["is_language_compliant_int"].mean()), 6) if n_valid else None,
    })
    return row


def paired_contrast_row(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    join_keys: list[str],
    family: str,
    label: str,
    subgroup: str,
    q_rows_out: list[dict] | None = None,
) -> dict:
    """Pair A vs B on join_keys and compute question-clustered EM, F1, and compliance contrasts."""
    cols_a = list(join_keys) + (["question_id"] if "question_id" not in join_keys else []) + ["em", "token_f1", "is_language_compliant_int"]
    merged = pd.merge(
        df_a[cols_a],
        df_b[join_keys + ["em", "token_f1", "is_language_compliant_int"]],
        on=join_keys,
        suffixes=("_a", "_b"),
    )
    assert len(merged) == len(df_a) == len(df_b), f"Unbalanced merge {label} ({len(merged)} vs {len(df_a)}/{len(df_b)})"

    s_em = ap9.clustered_paired_stats(merged, "em_a", "em_b")
    s_f1 = ap9.clustered_paired_stats(merged, "token_f1_a", "token_f1_b")
    s_lc = ap9.clustered_paired_stats(merged, "is_language_compliant_int_a", "is_language_compliant_int_b")

    if q_rows_out is not None:
        q_agg = (
            merged.groupby("question_id", sort=True)
            .agg(
                n_pairs=("em_a", "count"),
                em_a=("em_a", "mean"),
                em_b=("em_b", "mean"),
                f1_a=("token_f1_a", "mean"),
                f1_b=("token_f1_b", "mean"),
                lc_a=("is_language_compliant_int_a", "mean"),
                lc_b=("is_language_compliant_int_b", "mean"),
            )
            .reset_index()
        )
        for _, qr in q_agg.iterrows():
            q_rows_out.append({
                "comparison_family": family,
                "contrast_label": label,
                "subgroup": subgroup,
                "question_id": qr["question_id"],
                "n_pairs": int(qr["n_pairs"]),
                "em_a": round(float(qr["em_a"]), 6),
                "em_b": round(float(qr["em_b"]), 6),
                "em_diff": round(float(qr["em_b"] - qr["em_a"]), 6),
                "f1_a": round(float(qr["f1_a"]), 6),
                "f1_b": round(float(qr["f1_b"]), 6),
                "f1_diff": round(float(qr["f1_b"] - qr["f1_a"]), 6),
                "lc_a": round(float(qr["lc_a"]), 6),
                "lc_b": round(float(qr["lc_b"]), 6),
                "lc_diff": round(float(qr["lc_b"] - qr["lc_a"]), 6),
            })

    return {
        "comparison_family": family,
        "contrast_label": label,
        "subgroup": subgroup,
        "n_pairs": s_f1["n_pairs"],
        "n_clusters": s_f1["n_clusters"],
        "em_a": s_em["mean_a"],
        "em_b": s_em["mean_b"],
        "em_diff_b_minus_a": s_em["mean_diff"],
        "em_ci95_low": s_em["ci95_low"],
        "em_ci95_high": s_em["ci95_high"],
        "em_q_win_tie_loss": f"{s_em['q_wins_b_gt_a']}/{s_em['q_ties']}/{s_em['q_losses_b_lt_a']}",
        "f1_a": s_f1["mean_a"],
        "f1_b": s_f1["mean_b"],
        "f1_diff_b_minus_a": s_f1["mean_diff"],
        "f1_cluster_sd_diff": s_f1["cluster_sd_diff"],
        "f1_cohens_dz": s_f1["cohens_dz"],
        "f1_ci95_low": s_f1["ci95_low"],
        "f1_ci95_high": s_f1["ci95_high"],
        "f1_q_win_tie_loss": f"{s_f1['q_wins_b_gt_a']}/{s_f1['q_ties']}/{s_f1['q_losses_b_lt_a']}",
        "lc_a": s_lc["mean_a"],
        "lc_b": s_lc["mean_b"],
        "lc_diff_b_minus_a": s_lc["mean_diff"],
        "lc_cluster_sd_diff": s_lc["cluster_sd_diff"],
        "lc_cohens_dz": s_lc["cohens_dz"],
        "lc_ci95_low": s_lc["ci95_low"],
        "lc_ci95_high": s_lc["ci95_high"],
        "lc_q_win_tie_loss": f"{s_lc['q_wins_b_gt_a']}/{s_lc['q_ties']}/{s_lc['q_losses_b_lt_a']}",
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_sha_before = ap9.sha256_file(RAW_JSONL)

    # 1. Verify frozen hashes & 270 unique successful IDs
    hv3 = json.loads(HASHES_V3_JSON.read_text(encoding="utf-8"))
    for sec in ("scripts_and_frozen_specs", "ablation_v3_deliverables"):
        for rel, meta in hv3[sec].items():
            p = ROOT / rel
            assert ap9.sha256_file(p) == meta["sha256"] and p.stat().st_size == meta["bytes"], rel

    manifest_df = pd.read_csv(MANIFEST_V3_CSV)
    manifest_by_id = manifest_df.set_index("ablation_run_id").to_dict(orient="index")
    prompts_by_id = {
        obj["ablation_run_id"]: obj
        for obj in (json.loads(ln) for ln in PROMPTS_V3_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    pilot10_df = pd.read_csv(PILOT_10_CSV)
    substr_lookup = {}
    for _, r in pilot10_df.iterrows():
        qid = str(r["question_id"])
        for lc in ("bn", "hi", "ta"):
            substr_lookup[(qid, lc)] = bool(r[f"{lc}_ev_substr"])

    ev_context_lookup = {}
    for lc in ("bn", "hi", "ta"):
        exs = json.loads((XQUAD_DEV_DIR / f"xquad_{lc}_dev.json").read_text(encoding="utf-8"))["examples"]
        for ex in exs:
            qid = str(ex["id"])
            if (qid, lc) in substr_lookup:
                ev_context_lookup[(lc, qid)] = {
                    "question": unicodedata.normalize("NFC", ex["question"]),
                    "context": unicodedata.normalize("NFC", ex["context"]),
                    "answer": unicodedata.normalize("NFC", ex["answers"][0]["text"]),
                }

    raw_rows = [json.loads(ln) for ln in RAW_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_rows) == 270 and len({r["ablation_run_id"] for r in raw_rows}) == 270

    expected_cfg_sha = hv3["inference_config_v2_internal_sha256"]
    expected_model_sha = hv3["model"]["gguf_sha256"]

    ext_jsonl_rows = []
    scored_rows = []
    diag_detail_rows = []

    for r in raw_rows:
        eid = r["ablation_run_id"]
        exp = manifest_by_id[eid]
        p_meta = prompts_by_id[eid]
        assert r["errors"] == ""
        assert r["prompt_sha256"] == exp["prompt_sha256"] == p_meta["prompt_sha256"]
        assert r["shared_context_body_sha256"] == exp["shared_context_body_sha256"] == p_meta["shared_context_body_sha256"]
        assert r["config_sha256"] == expected_cfg_sha
        assert r["model_sha256"] == expected_model_sha
        assert int(r["configured_context_allocation"]) == int(exp["seq_len"])
        assert int(r["input_token_count"]) == int(exp["llama_cpp_prompt_tokens"])

        lc = r["language_code"]
        qid = r["question_id"]
        ev_info = ev_context_lookup[(lc, qid)]
        assert len(p_meta["answers"]) == 1
        gold_ans = p_meta["answers"][0]
        assert gold_ans == ev_info["answer"]

        raw_ans = r["raw_model_answer"] if r["raw_model_answer"] is not None else ""
        gen_tok = int(r["generated_token_count"])

        # Extraction Protocol v2 identical across A/B/C
        v2 = extract_answer_v2(raw_ans, gen_tok)
        flags = v2["extraction_flags"]
        ext_ans = v2["extracted_answer"]
        sc = compute_em_f1(ext_ans, gold_ans)
        lc_res = classify_language_compliance(ext_ans, lc, ev_info["question"], ev_info["context"], gold_ans)

        ext_jsonl_rows.append({
            "ablation_run_id": eid,
            "shared_context_id": r["shared_context_id"],
            "variant": r["variant"],
            "language_code": lc,
            "question_id": qid,
            "seq_len": int(exp["seq_len"]),
            "rope_config": r["rope_config"],
            "generated_token_count": gen_tok,
            "raw_model_answer": raw_ans,
            "extracted_answer": ext_ans,
            "extraction_flags": flags,
            "is_malformed_or_ambiguous": v2["is_malformed_or_ambiguous"],
        })

        scored_rows.append({
            "ablation_run_id": eid,
            "shared_context_id": r["shared_context_id"],
            "schedule_index": int(r["schedule_index"]),
            "variant": r["variant"],
            "rope_config": r["rope_config"],
            "rope_regime": r["rope_regime"],
            "seq_len": int(exp["seq_len"]),
            "condition_label": f"{int(exp['seq_len'])}_{r['rope_config']}",
            "language": r["language"],
            "language_code": lc,
            "question_id": qid,
            "evidence_passage_id": r["evidence_passage_id"],
            "is_evidence_exact_substring": substr_lookup[(qid, lc)],
            "gold_answer": gold_ans,
            "raw_model_answer": raw_ans,
            "extracted_answer": ext_ans,
            "norm_gold": sc["norm_gold"],
            "norm_pred": sc["norm_pred"],
            "em": sc["em"],
            "token_f1": sc["token_f1"],
            "compliance_category": lc_res["compliance_category"],
            "compliance_subtype": lc_res["compliance_subtype"],
            "is_language_compliant": lc_res["is_language_compliant"],
            "is_language_compliant_int": 1 if lc_res["is_language_compliant"] else 0,
            "unprompted_ascii_tokens": ";".join(lc_res["unprompted_ascii_tokens"]),
            "empty_extraction": not bool(ext_ans),
            "is_malformed_or_ambiguous": v2["is_malformed_or_ambiguous"],
            "repetitive_loop": "repetitive_loop" in flags,
            "long_unstopped_span": "long_unstopped_span" in flags,
            "starts_with_structural_marker": "starts_with_structural_marker" in flags,
            "truncated_at_structural_marker": "truncated_at_structural_marker" in flags,
            "stripped_leading_inst_marker": "stripped_leading_inst_marker" in flags,
            "stripped_leading_answer_label": "stripped_leading_answer_label" in flags,
            "had_leading_newline": "had_leading_newline" in flags,
            "had_internal_newline": "had_internal_newline" in flags,
            "early_eos": gen_tok < 64,
            "extraction_flags": json.dumps(flags, ensure_ascii=False),
            "pred_char_len": len(ext_ans),
            "pred_word_len": len(ext_ans.split()) if ext_ans else 0,
        })

    # Write extraction log & per-run scoring
    with (OUT_DIR / "extraction_270_v2.jsonl").open("w", encoding="utf-8") as f:
        for obj in ext_jsonl_rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    df = pd.DataFrame(scored_rows)
    df.to_csv(OUT_DIR / "per_run_scoring.csv", index=False)

    # 2. Per-variant, per-condition, and pooled tables
    var_summary_rows = [agg_summary_row(df, {"level": "pooled_270", "variant": "ALL", "condition": "ALL"})]
    for var in ("A", "B", "C"):
        var_summary_rows.append(agg_summary_row(df[df["variant"] == var], {"level": "by_variant", "variant": var, "condition": "ALL"}))
    for cond in ("4096_native", "8192_native", "16384_yarn_scale2"):
        var_summary_rows.append(agg_summary_row(df[df["condition_label"] == cond], {"level": "by_condition", "variant": "ALL", "condition": cond}))
    for cond in ("4096_native", "8192_native", "16384_yarn_scale2"):
        for var in ("A", "B", "C"):
            sub = df[(df["condition_label"] == cond) & (df["variant"] == var)]
            var_summary_rows.append(agg_summary_row(sub, {"level": "by_condition_x_variant", "variant": var, "condition": cond}))
    pd.DataFrame(var_summary_rows).to_csv(OUT_DIR / "per_variant_summary.csv", index=False)

    # 3. Per-language tables
    lang_rows = []
    for lc in ("bn", "hi", "ta"):
        lang_rows.append(agg_summary_row(df[df["language_code"] == lc], {"level": "by_language", "language_code": lc, "variant": "ALL", "condition": "ALL"}))
    for lc in ("bn", "hi", "ta"):
        for var in ("A", "B", "C"):
            lang_rows.append(agg_summary_row(df[(df["language_code"] == lc) & (df["variant"] == var)], {"level": "by_language_x_variant", "language_code": lc, "variant": var, "condition": "ALL"}))
    for lc in ("bn", "hi", "ta"):
        for cond in ("4096_native", "8192_native", "16384_yarn_scale2"):
            for var in ("A", "B", "C"):
                lang_rows.append(agg_summary_row(df[(df["language_code"] == lc) & (df["condition_label"] == cond) & (df["variant"] == var)], {"level": "by_lang_x_cond_x_var", "language_code": lc, "variant": var, "condition": cond}))
    pd.DataFrame(lang_rows).to_csv(OUT_DIR / "per_language_metrics.csv", index=False)

    # 4. Alignment subgroup table (is_evidence_exact_substring True vs False x variant)
    align_rows = []
    for sub_flag in (False, True):
        align_rows.append(agg_summary_row(df[df["is_evidence_exact_substring"] == sub_flag], {"level": "overall_alignment", "is_evidence_exact_substring": sub_flag, "variant": "ALL"}))
        for var in ("A", "B", "C"):
            sub = df[(df["is_evidence_exact_substring"] == sub_flag) & (df["variant"] == var)]
            align_rows.append(agg_summary_row(sub, {"level": "alignment_x_variant", "is_evidence_exact_substring": sub_flag, "variant": var}))
    pd.DataFrame(align_rows).to_csv(OUT_DIR / "alignment_subgroups.csv", index=False)

    # 5. Question-clustered paired comparisons (B-A, C-A, C-B across overall, condition, and language) + context-length contrasts
    paired_rows = []
    q_paired_rows = []
    for var_a, var_b in (("A", "B"), ("A", "C"), ("B", "C")):
        fam = f"prompt_variant_{var_b}_minus_{var_a}"
        da = df[df["variant"] == var_a]
        db = df[df["variant"] == var_b]
        paired_rows.append(paired_contrast_row(da, db, ["shared_context_id"], fam, f"{var_b} - {var_a} (All 270)", "ALL", q_paired_rows))
        for cond in ("4096_native", "8192_native", "16384_yarn_scale2"):
            paired_rows.append(paired_contrast_row(da[da["condition_label"] == cond], db[db["condition_label"] == cond], ["shared_context_id"], f"{fam}_by_cond", f"{var_b} - {var_a} @ {cond}", cond, q_paired_rows))
        for lc in ("bn", "hi", "ta"):
            paired_rows.append(paired_contrast_row(da[da["language_code"] == lc], db[db["language_code"] == lc], ["shared_context_id"], f"{fam}_by_lang", f"{var_b} - {var_a} ({lc})", lc, q_paired_rows))

    # Context-length contrasts per variant (4K->8K, 8K->16K YaRN)
    for var in ("A", "B", "C"):
        dv = df[df["variant"] == var]
        for c_a, c_b in (("4096_native", "8192_native"), ("8192_native", "16384_yarn_scale2")):
            paired_rows.append(
                paired_contrast_row(
                    dv[dv["condition_label"] == c_a],
                    dv[dv["condition_label"] == c_b],
                    ["language_code", "question_id"],
                    "context_length_within_variant",
                    f"Var {var}: {c_b} - {c_a}",
                    f"{var}_{c_a}_to_{c_b}",
                    q_paired_rows,
                )
            )

    pd.DataFrame(paired_rows).to_csv(OUT_DIR / "paired_comparisons_summary.csv", index=False)
    pd.DataFrame(q_paired_rows).to_csv(OUT_DIR / "per_question_paired_comparison.csv", index=False)

    # 6. Generation & compliance breakdown table (strictly separate from accuracy)
    diag_tbl = []
    for lvl, grp_col, vals in [
        ("overall", None, ["ALL"]),
        ("by_variant", "variant", ["A", "B", "C"]),
        ("by_condition", "condition_label", ["4096_native", "8192_native", "16384_yarn_scale2"]),
        ("by_language", "language_code", ["bn", "hi", "ta"]),
    ]:
        for val in vals:
            sub = df if grp_col is None else df[df[grp_col] == val]
            cc = Counter(sub["compliance_category"])
            sc = Counter(sub["compliance_subtype"])
            n = len(sub)
            diag_tbl.append({
                "level": lvl,
                "group": val,
                "n_runs": n,
                "target_language_compliant": cc["target_language_compliant"],
                "target_indic_pure": sc["target_indic_pure"],
                "target_indic_plus_allowed_ascii": sc["target_indic_plus_allowed_ascii"],
                "numeric_or_allowed_symbol_only": sc["numeric_or_allowed_symbol_only"],
                "mixed_target_with_unprompted_ascii": cc["mixed_target_with_unprompted_ascii"],
                "ascii_english_drift": cc["ascii_english_drift"],
                "non_target_script_or_ufffd": cc["non_target_script_or_ufffd"],
                "empty_or_rejected": cc["empty_or_rejected"],
                "malformed_v2": int(sub["is_malformed_or_ambiguous"].sum()),
                "repetitive_loop": int(sub["repetitive_loop"].sum()),
                "long_unstopped_span": int(sub["long_unstopped_span"].sum()),
                "starts_with_structural_marker": int(sub["starts_with_structural_marker"].sum()),
                "truncated_at_structural_marker": int(sub["truncated_at_structural_marker"].sum()),
                "stripped_leading_inst_marker": int(sub["stripped_leading_inst_marker"].sum()),
                "early_eos": int(sub["early_eos"].sum()),
                "pred_char_len_mean": round(float(sub["pred_char_len"].mean()), 2),
                "pred_word_len_mean": round(float(sub["pred_word_len"].mean()), 2),
            })
    pd.DataFrame(diag_tbl).to_csv(OUT_DIR / "generation_and_compliance_diagnostics.csv", index=False)

    # Confirm raw_generations preserved byte-for-byte
    raw_sha_after = ap9.sha256_file(RAW_JSONL)
    assert raw_sha_before == raw_sha_after == "f6571b18cf76d7184195d48191dcebc75ab7489235235275c19a3abf4f34c64b"

    # Reproducibility manifest
    outputs = {}
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file() and p.name != "reproducibility_manifest.json":
            outputs[f"results/analysis/ablation_v3/{p.name}"] = {
                "sha256": ap9.sha256_file(p),
                "bytes": p.stat().st_size,
            }
    repro = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap_seed": ap9.BOOTSTRAP_SEED,
        "bootstrap_iterations": ap9.N_BOOT,
        "cluster_unit": "question_id (N_clusters = 10)",
        "raw_generations_preserved_sha256": raw_sha_after,
        "outputs": outputs,
    }
    (OUT_DIR / "reproducibility_manifest.json").write_text(json.dumps(repro, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print key executive summary to stdout
    print("=== PER VARIANT SUMMARY ===")
    for r in var_summary_rows[:7]:
        print(
            f"  {r['level']:14s} | var={r['variant']:3s} | cond={r['condition']:18s} | "
            f"EM={r['em_mean']:.6f} | F1={r['f1_mean']:.6f} [{r['f1_ci95_low']:.4f},{r['f1_ci95_high']:.4f}] | "
            f"LC={r['lang_compliant_rate']:.4f} | mal={r['malformed_pct']}% | valid_F1={r['cond_valid_f1_mean']}"
        )
    print("=== PAIRED CONTRASTS (OVERALL & BY COND) ===")
    for r in paired_rows[:12]:
        print(
            f"  {r['contrast_label']:32s} | dF1={r['f1_diff_b_minus_a']:+.6f} (dz={r['f1_cohens_dz']}, CI=[{r['f1_ci95_low']:+.4f},{r['f1_ci95_high']:+.4f}], WTL={r['f1_q_win_tie_loss']}) | "
            f"dLC={r['lc_diff_b_minus_a']:+.4f} (CI=[{r['lc_ci95_low']:+.4f},{r['lc_ci95_high']:+.4f}], WTL={r['lc_q_win_tie_loss']})"
        )


if __name__ == "__main__":
    main()
