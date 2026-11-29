"""Evaluation and generalization analysis for ablation_v3 Variant B validation (258 runs).

Evaluates all 258 runs from the 8 reserved XQuAD-IN development passage groups under:
  - Frozen Extraction Protocol v2 (src/answer_extraction_v2.py)
  - Frozen Pilot-900 normalization & whitespace Token F1 (src/scoring_metrics.py)
  - Entity-preserving language compliance v2 (src/language_compliance_v2.py)
  - Passage-group-clustered bootstrap (N_clusters = 8 primary; N_clusters = 13 on
    the all-3-language matched subset), reusing clustered_mean_ci / clustered_paired_stats
    from src/analyze_pilot_900.py (B=10,000, seed=20261125)
  - Generalization comparison against ablation_v3 Variant B (10 dev pilot groups, N=90)

Preserves raw_generations.jsonl byte-for-byte.
Saves all outputs strictly under results/inference/ablation_v3_validation/analysis/.
"""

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
VAL_DIR = ROOT / "results" / "inference" / "ablation_v3_validation"
RAW_JSONL = VAL_DIR / "raw_generations.jsonl"
MANIFEST_CSV = VAL_DIR / "validation_258_manifest.csv"
PROMPTS_JSONL = VAL_DIR / "validation_prompts_258.jsonl"
HASHES_JSON = VAL_DIR / "validation_config_hashes.json"
FROZEN_CFG_JSON = ROOT / "results" / "inference" / "frozen_inference_config_v2.json"

AB_V3_PER_RUN = ROOT / "results" / "analysis" / "ablation_v3" / "per_run_scoring.csv"
XQUAD_DEV_DIR = ROOT / "data" / "raw" / "xquad_in"

OUT_DIR = VAL_DIR / "analysis"


def agg_cluster_row(df_sub: pd.DataFrame, cluster_col: str, extra_cols: dict) -> dict:
    """Aggregate retrieval, language compliance, and morphology diagnostics clustered by cluster_col."""
    n = len(df_sub)
    c_em = df_sub.groupby(cluster_col, sort=True)["em"].mean().to_numpy()
    c_f1 = df_sub.groupby(cluster_col, sort=True)["token_f1"].mean().to_numpy()
    c_lc = df_sub.groupby(cluster_col, sort=True)["is_language_compliant_int"].mean().to_numpy()

    s_em = ap9.clustered_mean_ci(c_em)
    s_f1 = ap9.clustered_mean_ci(c_f1)
    s_lc = ap9.clustered_mean_ci(c_lc)

    valid_sub = df_sub[~df_sub["is_malformed_or_ambiguous"]]
    n_valid = len(valid_sub)

    empty_cnt = int(df_sub["empty_extraction"].sum())
    mal_cnt = int(df_sub["is_malformed_or_ambiguous"].sum())
    rep_cnt = int(df_sub["repetitive_loop"].sum())
    long_cnt = int(df_sub["long_unstopped_span"].sum())
    cat_counts = Counter(df_sub["compliance_category"])

    row = dict(extra_cols)
    row.update({
        "cluster_unit": cluster_col,
        "n_clusters": s_em["n_clusters"],
        "n_runs": n,
        "em_mean": s_em["mean"],
        "em_run_mean": round(float(df_sub["em"].mean()), 6),
        "em_cluster_sd": s_em["cluster_sd"],
        "em_ci95_low": s_em["ci95_low"],
        "em_ci95_high": s_em["ci95_high"],
        "f1_mean": s_f1["mean"],
        "f1_run_mean": round(float(df_sub["token_f1"].mean()), 6),
        "f1_cluster_sd": s_f1["cluster_sd"],
        "f1_ci95_low": s_f1["ci95_low"],
        "f1_ci95_high": s_f1["ci95_high"],
        "lang_compliant_rate": s_lc["mean"],
        "lang_compliant_run_rate": round(float(df_sub["is_language_compliant_int"].mean()), 6),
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
        "cond_valid_em_run_mean": round(float(valid_sub["em"].mean()), 6) if n_valid else None,
        "cond_valid_f1_run_mean": round(float(valid_sub["token_f1"].mean()), 6) if n_valid else None,
        "cond_valid_lang_compliant_rate": round(float(valid_sub["is_language_compliant_int"].mean()), 6) if n_valid else None,
    })
    return row


def bootstrap_diff_independent_clusters(
    c_val: np.ndarray,
    c_dev: np.ndarray,
    n_boot: int = ap9.N_BOOT,
    seed: int = ap9.BOOTSTRAP_SEED,
) -> dict:
    """Two-sample cluster bootstrap for independent group means (validation minus ablation_v3 B)."""
    rng = np.random.default_rng(seed)
    n1, n2 = len(c_val), len(c_dev)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s1 = c_val[rng.integers(0, n1, size=n1)].mean()
        s2 = c_dev[rng.integers(0, n2, size=n2)].mean()
        diffs[b] = s1 - s2
    mean_v = float(c_val.mean())
    mean_d = float(c_dev.mean())
    return {
        "val_cluster_mean": round(mean_v, 6),
        "dev_cluster_mean": round(mean_d, 6),
        "diff_val_minus_dev": round(mean_v - mean_d, 6),
        "ci95_low": round(float(np.percentile(diffs, 2.5)), 6),
        "ci95_high": round(float(np.percentile(diffs, 97.5)), 6),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_sha_before = ap9.sha256_file(RAW_JSONL)

    hv = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    for rel, meta in hv["files"].items():
        p = ROOT / rel
        assert ap9.sha256_file(p) == meta["sha256"] and p.stat().st_size == meta["bytes"], rel

    manifest_df = pd.read_csv(MANIFEST_CSV)
    manifest_by_id = manifest_df.set_index("ablation_run_id").to_dict(orient="index")
    prompts_by_id = {
        obj["ablation_run_id"]: obj
        for obj in (json.loads(ln) for ln in PROMPTS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip())
    }

    ev_context_lookup = {}
    for lc in ("bn", "hi", "ta"):
        exs = json.loads((XQUAD_DEV_DIR / f"xquad_{lc}_dev.json").read_text(encoding="utf-8"))["examples"]
        for ex in exs:
            ev_context_lookup[(lc, str(ex["id"]))] = {
                "question": unicodedata.normalize("NFC", ex["question"]),
                "context": unicodedata.normalize("NFC", ex["context"]),
                "answer": unicodedata.normalize("NFC", ex["answers"][0]["text"]),
            }

    raw_rows = [json.loads(ln) for ln in RAW_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(raw_rows) == 258 and len({r["ablation_run_id"] for r in raw_rows}) == 258

    expected_cfg_sha = hv["inference_config_v2_internal_sha256"]
    expected_model_sha = hv["model"]["gguf_sha256"]

    ext_jsonl_rows = []
    scored_rows = []

    for r in raw_rows:
        eid = r["ablation_run_id"]
        exp = manifest_by_id[eid]
        p_meta = prompts_by_id[eid]
        assert r["errors"] == ""
        assert r["variant"] == "B"
        assert r["prompt_sha256"] == exp["prompt_sha256"] == p_meta["prompt_sha256"]
        assert r["shared_context_body_sha256"] == exp["shared_context_body_sha256"] == p_meta["shared_context_body_sha256"]
        assert r["config_sha256"] == expected_cfg_sha
        assert r["model_sha256"] == expected_model_sha
        assert int(r["configured_context_allocation"]) == int(exp["seq_len"])
        assert int(r["input_token_count"]) == int(exp["llama_cpp_prompt_tokens"])

        lc = r["language_code"]
        qid = r["question_id"]
        ev_info = ev_context_lookup[(lc, qid)]
        gold_ans = p_meta["answers"][0]
        assert gold_ans == ev_info["answer"]

        raw_ans = r["raw_model_answer"] if r["raw_model_answer"] is not None else ""
        gen_tok = int(r["generated_token_count"])

        v2 = extract_answer_v2(raw_ans, gen_tok)
        flags = v2["extraction_flags"]
        ext_ans = v2["extracted_answer"]
        sc = compute_em_f1(ext_ans, gold_ans)
        comp = classify_language_compliance(
            extracted_answer=ext_ans,
            lang_code=lc,
            question=ev_info["question"],
            evidence_passage=ev_info["context"],
            gold_answer=gold_ans,
        )

        cond_label = f"{int(r['configured_context_allocation'])}_{r['rope_config']}"
        ext_jsonl_rows.append({
            "ablation_run_id": eid,
            "passage_group_id": r["passage_group_id"],
            "is_all3_paired_qid": bool(r["is_all3_paired_qid"]),
            "is_ambiguous_short_answer": bool(r["is_ambiguous_short_answer"]),
            "language_code": lc,
            "question_id": qid,
            "condition_label": cond_label,
            "gold_answer": gold_ans,
            "raw_model_answer": raw_ans,
            "extraction_v2": v2,
            "scoring_v1": sc,
            "compliance_v2": comp,
        })

        scored_rows.append({
            "ablation_run_id": eid,
            "shared_context_id": r["shared_context_id"],
            "schedule_index": int(r["schedule_index"]),
            "variant": "B",
            "passage_group_id": r["passage_group_id"],
            "passage_group_hash16": r["passage_group_hash16"],
            "is_all3_paired_qid": bool(r["is_all3_paired_qid"]),
            "is_ambiguous_short_answer": bool(r["is_ambiguous_short_answer"]),
            "language": r["language"],
            "language_code": lc,
            "question_id": qid,
            "seq_len": int(r["configured_context_allocation"]),
            "rope_config": r["rope_config"],
            "condition_label": cond_label,
            "evidence_passage_id": r["evidence_passage_id"],
            "input_token_count": int(r["input_token_count"]),
            "generated_token_count": gen_tok,
            "gold_answer": gold_ans,
            "extracted_answer": ext_ans,
            "norm_pred": sc["norm_pred"],
            "norm_gold": sc["norm_gold"],
            "em": sc["em"],
            "token_f1": sc["token_f1"],
            "pred_char_len": sc["pred_char_len"],
            "pred_word_len": sc["pred_word_len"],
            "gold_word_len": sc["gold_word_len"],
            "is_malformed_or_ambiguous": bool(v2["is_malformed_or_ambiguous"]),
            "empty_extraction": not bool(ext_ans),
            "early_eos": gen_tok < 64,
            "repetitive_loop": "repetitive_loop" in flags,
            "long_unstopped_span": "long_unstopped_span" in flags,
            "starts_with_structural_marker": "starts_with_structural_marker" in flags,
            "truncated_at_structural_marker": "truncated_at_structural_marker" in flags,
            "stripped_leading_inst_marker": "stripped_leading_inst_marker" in flags,
            "extraction_flags": json.dumps(flags, ensure_ascii=False),
            "compliance_category": comp["compliance_category"],
            "compliance_subtype": comp["compliance_subtype"],
            "is_language_compliant": bool(comp["is_language_compliant"]),
            "is_language_compliant_int": int(comp["is_language_compliant"]),
            "ascii_alpha_token_count": comp["ascii_alpha_token_count"],
            "unprompted_ascii_token_count": comp["unprompted_ascii_token_count"],
            "unprompted_ascii_tokens": ";".join(comp["unprompted_ascii_tokens"]),
        })

    with (OUT_DIR / "extraction_258_v2.jsonl").open("w", encoding="utf-8") as f:
        for obj in ext_jsonl_rows:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    df = pd.DataFrame(scored_rows)
    df.to_csv(OUT_DIR / "per_run_scoring.csv", index=False)

    # 1. Primary summary (passage_group_id as primary clustering unit, N_clusters = 8)
    summary_rows = [agg_cluster_row(df, "passage_group_id", {"level": "pooled_258", "group": "ALL"})]
    for cond in ("4096_native", "8192_native", "16384_yarn_scale2"):
        summary_rows.append(agg_cluster_row(df[df["condition_label"] == cond], "passage_group_id", {"level": "by_condition", "group": cond}))
    for lc in ("bn", "hi", "ta"):
        summary_rows.append(agg_cluster_row(df[df["language_code"] == lc], "passage_group_id", {"level": "by_language", "group": lc}))
    for lc in ("bn", "hi", "ta"):
        for cond in ("4096_native", "8192_native", "16384_yarn_scale2"):
            sub = df[(df["language_code"] == lc) & (df["condition_label"] == cond)]
            summary_rows.append(agg_cluster_row(sub, "passage_group_id", {"level": "by_lang_x_cond", "group": f"{lc}__{cond}"}))
    summary_rows.append(agg_cluster_row(df[df["is_ambiguous_short_answer"]], "passage_group_id", {"level": "ambiguous_short_subset", "group": "ambiguous_short_only"}))
    summary_rows.append(agg_cluster_row(df[~df["is_ambiguous_short_answer"]], "passage_group_id", {"level": "ambiguous_short_subset", "group": "non_ambiguous_only"}))
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "validation_summary.csv", index=False)

    # 2. Per-passage-group breakdown (all 8 groups overall and by condition)
    pg_rows = []
    for pg in sorted(df["passage_group_id"].unique()):
        sub_pg = df[df["passage_group_id"] == pg]
        pg_rows.append(agg_cluster_row(sub_pg, "question_id", {"level": "by_passage_group", "passage_group_id": pg, "condition": "ALL"}))
        for cond in ("4096_native", "8192_native", "16384_yarn_scale2"):
            pg_rows.append(agg_cluster_row(sub_pg[sub_pg["condition_label"] == cond], "question_id", {"level": "by_passage_group_x_cond", "passage_group_id": pg, "condition": cond}))
    pd.DataFrame(pg_rows).to_csv(OUT_DIR / "per_passage_group_metrics.csv", index=False)

    # 3. 13 all-3-language matched QIDs paired subset (both passage-group clustered & question-clustered)
    df_all3 = df[df["is_all3_paired_qid"]].copy()
    assert len(df_all3) == 117  # 13 QIDs * 3 langs * 3 conditions
    all3_rows = [
        agg_cluster_row(df_all3, "passage_group_id", {"level": "all3_pooled", "subgroup": "ALL_117_by_pg"}),
        agg_cluster_row(df_all3, "question_id", {"level": "all3_pooled", "subgroup": "ALL_117_by_qid"}),
    ]
    for lc in ("bn", "hi", "ta"):
        all3_rows.append(agg_cluster_row(df_all3[df_all3["language_code"] == lc], "passage_group_id", {"level": "all3_by_lang", "subgroup": f"{lc}_by_pg"}))
        all3_rows.append(agg_cluster_row(df_all3[df_all3["language_code"] == lc], "question_id", {"level": "all3_by_lang", "subgroup": f"{lc}_by_qid"}))
    for cond in ("4096_native", "8192_native", "16384_yarn_scale2"):
        all3_rows.append(agg_cluster_row(df_all3[df_all3["condition_label"] == cond], "passage_group_id", {"level": "all3_by_cond", "subgroup": f"{cond}_by_pg"}))
    pd.DataFrame(all3_rows).to_csv(OUT_DIR / "paired_13_all3_subset_summary.csv", index=False)

    # Paired cross-language contrasts on the 13 all-3-language QIDs (39 pairs each)
    # Cluster by passage_group_id (primary, 7 groups covered) AND question_id (13 QIDs) for transparency
    pair_rows = []
    for l_a, l_b in (("bn", "hi"), ("bn", "ta"), ("hi", "ta")):
        da = df_all3[df_all3["language_code"] == l_a]
        db = df_all3[df_all3["language_code"] == l_b]
        merged = pd.merge(
            da[["question_id", "condition_label", "passage_group_id", "em", "token_f1", "is_language_compliant_int"]],
            db[["question_id", "condition_label", "em", "token_f1", "is_language_compliant_int"]],
            on=["question_id", "condition_label"],
            suffixes=("_a", "_b"),
        )
        assert len(merged) == 39
        # Re-use question_id or passage_group_id clustering via clustered_paired_stats helper
        for cl_col in ("passage_group_id", "question_id"):
            m_cl = merged.copy()
            m_cl["question_id"] = m_cl[cl_col]
            s_em = ap9.clustered_paired_stats(m_cl, "em_a", "em_b")
            s_f1 = ap9.clustered_paired_stats(m_cl, "token_f1_a", "token_f1_b")
            s_lc = ap9.clustered_paired_stats(m_cl, "is_language_compliant_int_a", "is_language_compliant_int_b")
            pair_rows.append({
                "contrast": f"{l_b} - {l_a}",
                "cluster_unit": cl_col,
                "n_clusters": s_f1["n_clusters"],
                "n_pairs": s_f1["n_pairs"],
                "em_diff": s_em["mean_diff"],
                "em_ci95_low": s_em["ci95_low"],
                "em_ci95_high": s_em["ci95_high"],
                "f1_a": s_f1["mean_a"],
                "f1_b": s_f1["mean_b"],
                "f1_diff": s_f1["mean_diff"],
                "f1_ci95_low": s_f1["ci95_low"],
                "f1_ci95_high": s_f1["ci95_high"],
                "lc_diff": s_lc["mean_diff"],
                "lc_ci95_low": s_lc["ci95_low"],
                "lc_ci95_high": s_lc["ci95_high"],
            })

    # Within-validation paired context-length contrasts (all 86 matched questions across conditions, clustered by passage_group_id)
    for c_a, c_b in (("4096_native", "8192_native"), ("8192_native", "16384_yarn_scale2")):
        da = df[df["condition_label"] == c_a]
        db = df[df["condition_label"] == c_b]
        merged = pd.merge(
            da[["language_code", "question_id", "passage_group_id", "em", "token_f1", "is_language_compliant_int"]],
            db[["language_code", "question_id", "em", "token_f1", "is_language_compliant_int"]],
            on=["language_code", "question_id"],
            suffixes=("_a", "_b"),
        )
        assert len(merged) == 86
        m_cl = merged.copy()
        m_cl["question_id"] = m_cl["passage_group_id"]
        s_em = ap9.clustered_paired_stats(m_cl, "em_a", "em_b")
        s_f1 = ap9.clustered_paired_stats(m_cl, "token_f1_a", "token_f1_b")
        s_lc = ap9.clustered_paired_stats(m_cl, "is_language_compliant_int_a", "is_language_compliant_int_b")
        pair_rows.append({
            "contrast": f"{c_b} - {c_a}",
            "cluster_unit": "passage_group_id",
            "n_clusters": s_f1["n_clusters"],
            "n_pairs": s_f1["n_pairs"],
            "em_diff": s_em["mean_diff"],
            "em_ci95_low": s_em["ci95_low"],
            "em_ci95_high": s_em["ci95_high"],
            "f1_a": s_f1["mean_a"],
            "f1_b": s_f1["mean_b"],
            "f1_diff": s_f1["mean_diff"],
            "f1_ci95_low": s_f1["ci95_low"],
            "f1_ci95_high": s_f1["ci95_high"],
            "lc_diff": s_lc["mean_diff"],
            "lc_ci95_low": s_lc["ci95_low"],
            "lc_ci95_high": s_lc["ci95_high"],
        })
    pd.DataFrame(pair_rows).to_csv(OUT_DIR / "validation_paired_contrasts.csv", index=False)

    # 4. Generalization comparison: 8 reserved groups (N=258, 8 clusters) vs ablation_v3 Variant B (10 pilot groups, N=90, 10 clusters)
    ab_df = pd.read_csv(AB_V3_PER_RUN)
    ab_b = ab_df[ab_df["variant"] == "B"].copy()
    ab_b_sub = ab_b[ab_b["is_evidence_exact_substring"] == True].copy()  # aligned apples-to-apples slice (45 runs, 7 clusters)

    gen_rows = []
    slices = [
        ("overall_all", df, ab_b, "All 258 val (8 grp) vs All 90 dev B (10 grp)"),
        ("overall_vs_dev_exact_substr", df, ab_b_sub, "All 258 val exact-substr (8 grp) vs 45 dev B exact-substr (7 grp)"),
    ]
    for cond in ("4096_native", "8192_native", "16384_yarn_scale2"):
        slices.append((f"cond_{cond}_all", df[df["condition_label"] == cond], ab_b[ab_b["condition_label"] == cond], f"Val {cond} vs Dev B {cond} (all 10 grp)"))
        slices.append((f"cond_{cond}_exact_substr", df[df["condition_label"] == cond], ab_b_sub[ab_b_sub["condition_label"] == cond], f"Val {cond} vs Dev B {cond} (exact-substr only)"))
    for lc in ("bn", "hi", "ta"):
        slices.append((f"lang_{lc}_all", df[df["language_code"] == lc], ab_b[ab_b["language_code"] == lc], f"Val {lc} vs Dev B {lc} (all 10 grp)"))

    for sname, v_sub, d_sub, desc in slices:
        v_em_cl = v_sub.groupby("passage_group_id", sort=True)["em"].mean().to_numpy()
        d_em_cl = d_sub.groupby("question_id", sort=True)["em"].mean().to_numpy()
        v_f1_cl = v_sub.groupby("passage_group_id", sort=True)["token_f1"].mean().to_numpy()
        d_f1_cl = d_sub.groupby("question_id", sort=True)["token_f1"].mean().to_numpy()
        v_lc_cl = v_sub.groupby("passage_group_id", sort=True)["is_language_compliant_int"].mean().to_numpy()
        d_lc_cl = d_sub.groupby("question_id", sort=True)["is_language_compliant_int"].mean().to_numpy()

        cem = bootstrap_diff_independent_clusters(v_em_cl, d_em_cl)
        cf1 = bootstrap_diff_independent_clusters(v_f1_cl, d_f1_cl)
        clc = bootstrap_diff_independent_clusters(v_lc_cl, d_lc_cl)

        gen_rows.append({
            "slice": sname,
            "description": desc,
            "val_n_runs": len(v_sub),
            "val_n_clusters": len(v_em_cl),
            "dev_n_runs": len(d_sub),
            "dev_n_clusters": len(d_em_cl),
            "val_em_cluster": cem["val_cluster_mean"],
            "dev_em_cluster": cem["dev_cluster_mean"],
            "em_diff_val_minus_dev": cem["diff_val_minus_dev"],
            "em_diff_ci95_low": cem["ci95_low"],
            "em_diff_ci95_high": cem["ci95_high"],
            "val_f1_cluster": cf1["val_cluster_mean"],
            "dev_f1_cluster": cf1["dev_cluster_mean"],
            "f1_diff_val_minus_dev": cf1["diff_val_minus_dev"],
            "f1_diff_ci95_low": cf1["ci95_low"],
            "f1_diff_ci95_high": cf1["ci95_high"],
            "val_lc_cluster": clc["val_cluster_mean"],
            "dev_lc_cluster": clc["dev_cluster_mean"],
            "lc_diff_val_minus_dev": clc["diff_val_minus_dev"],
            "lc_diff_ci95_low": clc["ci95_low"],
            "lc_diff_ci95_high": clc["ci95_high"],
            "val_malformed_pct": round(100.0 * v_sub["is_malformed_or_ambiguous"].mean(), 2),
            "dev_malformed_pct": round(100.0 * d_sub["is_malformed_or_ambiguous"].mean(), 2),
        })
    pd.DataFrame(gen_rows).to_csv(OUT_DIR / "generalization_comparison.csv", index=False)

    raw_sha_after = ap9.sha256_file(RAW_JSONL)
    assert raw_sha_before == raw_sha_after

    outputs = {}
    for p in sorted(OUT_DIR.iterdir()):
        if p.is_file() and p.name != "reproducibility_manifest.json":
            outputs[f"results/inference/ablation_v3_validation/analysis/{p.name}"] = {
                "sha256": ap9.sha256_file(p),
                "bytes": p.stat().st_size,
            }
    (OUT_DIR / "reproducibility_manifest.json").write_text(
        json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "bootstrap_seed": ap9.BOOTSTRAP_SEED,
            "bootstrap_iterations": ap9.N_BOOT,
            "primary_cluster_unit": "passage_group_id (N_clusters = 8)",
            "raw_generations_preserved_sha256": raw_sha_after,
            "outputs": outputs,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"VALIDATION_ANALYSIS_COMPLETE | runs={len(df)} | raw_sha={raw_sha_after[:16]}")


if __name__ == "__main__":
    main()
