"""Extraction, scoring, compliance, and clustered bootstrap analysis for C-7 (6,300 runs)."""

import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_pilot_900 as ap9  # noqa: E402
from answer_extraction_v3_multilingual import extract_answer_v3_multilingual  # noqa: E402
from language_compliance_v3_10lang import classify_language_compliance_10lang  # noqa: E402
from scoring_metrics import compute_em_f1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INF_DIR = ROOT / "results" / "inference" / "final_test_6300"
RAW_JSONL = INF_DIR / "raw_generations.jsonl"
GEN_DIR = ROOT / "data" / "generated" / "final_test_6300"
MANIFEST_CSV = GEN_DIR / "final_test_manifest_6300.csv"
PARITY_CSV = GEN_DIR / "final_test_paired_parity_2700.csv"
HASHES_JSON = GEN_DIR / "final_test_hashes.json"
XQUAD_TEST_DIR = ROOT / "data" / "raw" / "xquad_in_test"
OUT_DIR = ROOT / "results" / "analysis" / "final_test_6300"

COND_ORDER = [
    "4096_native",
    "8192_native",
    "8192_yarn_scale2",
    "12288_native",
    "12288_yarn_scale2",
    "16384_native",
    "16384_yarn_scale2",
]
LANG_ORDER = ["bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]


def load_evidence_passages() -> dict[tuple[str, str], str]:
    passages: dict[tuple[str, str], str] = {}
    for lc in LANG_ORDER:
        data = json.loads((XQUAD_TEST_DIR / f"xquad_{lc}_test.json").read_text(encoding="utf-8"))
        for ex in data["examples"]:
            passages[(lc, ex["id"])] = ex["context"]
    return passages


def load_and_verify_runs() -> tuple[list[dict], dict]:
    hashes = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    manifest_rows = {}
    with MANIFEST_CSV.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            manifest_rows[r["run_id"]] = r
    if len(manifest_rows) != 6300:
        raise RuntimeError(f"Expected 6300 manifest rows, found {len(manifest_rows)}")

    raw_by_id: dict[str, dict] = {}
    with RAW_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("errors"):
                continue
            rid = rec["run_id"]
            if rid not in raw_by_id:
                raw_by_id[rid] = rec
    if len(raw_by_id) != 6300:
        raise RuntimeError(f"Expected 6300 unique error-free raw runs, found {len(raw_by_id)}")

    exp_cfg = hashes["inference_config_v2_internal_sha256"]
    exp_mod = hashes["model_gguf_sha256"]
    merged_rows = []
    for rid, m in manifest_rows.items():
        r = raw_by_id[rid]
        if r["config_sha256"] != exp_cfg or r["model_sha256"] != exp_mod:
            raise RuntimeError(f"Hash mismatch for {rid}")
        if r["prompt_sha256"] != m["prompt_sha256"] or r["shared_context_body_sha256"] != m["shared_context_body_sha256"]:
            raise RuntimeError(f"Prompt/context hash mismatch for {rid}")
        merged_rows.append((m, r))

    with PARITY_CSV.open("r", encoding="utf-8", newline="") as f:
        parity_rows = list(csv.DictReader(f))
    if len(parity_rows) != 2700:
        raise RuntimeError(f"Expected 2700 parity rows, found {len(parity_rows)}")
    for p in parity_rows:
        rn = raw_by_id[p["native_run_id"]]
        ry = raw_by_id[p["yarn_run_id"]]
        if rn["prompt_sha256"] != ry["prompt_sha256"] or rn["shared_context_body_sha256"] != ry["shared_context_body_sha256"]:
            raise RuntimeError(f"Paired prompt parity mismatch: {p}")

    return merged_rows, hashes


def score_all_runs(merged_rows: list[tuple[dict, dict]], passages: dict[tuple[str, str], str]) -> pd.DataFrame:
    scored = []
    for m, r in merged_rows:
        lc = r["language_code"]
        qid = r["question_id"]
        passage = passages[(lc, qid)]
        raw_ans = r["raw_model_answer"]
        ext = extract_answer_v3_multilingual(raw_ans, int(r["generated_token_count"]))
        ans = ext["extracted_answer"]
        em_f1 = compute_em_f1(ans, m["gold_answer"])
        comp = classify_language_compliance_10lang(ans, lc, m["question"], passage, m["gold_answer"])
        flags = set(ext["extraction_flags"])
        seq_len = int(r["configured_context_allocation"])
        rope = r["rope_config"]
        scored.append({
            "run_id": r["run_id"],
            "schedule_index": int(r["schedule_index"]),
            "evidence_group_id": r["evidence_group_id"],
            "question_id": qid,
            "language": r["language"],
            "language_code": lc,
            "condition": f"{seq_len}_{rope}",
            "seq_len": seq_len,
            "rope_config": rope,
            "requested_position_pct": int(r["evidence_position_requested_pct"]),
            "actual_position_pct": float(r["evidence_position_actual_pct"]),
            "is_evidence_exact_substring": str(r["is_evidence_exact_substring"]).lower() == "true",
            "is_ambiguous_short_answer": str(r["is_ambiguous_short_answer"]).lower() == "true",
            "gold_answer": m["gold_answer"],
            "extracted_answer": ans,
            "em": em_f1["em"],
            "token_f1": em_f1["token_f1"],
            "is_malformed_or_ambiguous": bool(ext["is_malformed_or_ambiguous"]),
            "empty_extraction": "empty_extraction" in flags,
            "repetitive_loop": "repetitive_loop" in flags,
            "long_unstopped_span": "long_unstopped_span" in flags,
            "has_ufffd_raw": "has_ufffd_raw" in flags,
            "compliance_category": comp["compliance_category"],
            "is_acceptable_preserving_code_mix": int(bool(comp["is_acceptable_preserving_code_mix"])),
            "is_pure_target_script_indic": int(bool(comp["is_pure_target_script_indic"])),
            "is_language_uncertain": int(bool(comp["is_language_uncertain"])),
            "is_legitimate_code_mixed": int(bool(comp["is_legitimate_code_mixed"])),
            "is_compliance_error": int(bool(comp["is_error"])),
        })
    return pd.DataFrame(scored)


def agg_cluster_row(df_sub: pd.DataFrame, extra_cols: dict) -> dict:
    n = len(df_sub)
    c_em = df_sub.groupby("evidence_group_id", sort=True)["em"].mean().to_numpy()
    c_f1 = df_sub.groupby("evidence_group_id", sort=True)["token_f1"].mean().to_numpy()
    c_acc = df_sub.groupby("evidence_group_id", sort=True)["is_acceptable_preserving_code_mix"].mean().to_numpy()
    c_pure = df_sub.groupby("evidence_group_id", sort=True)["is_pure_target_script_indic"].mean().to_numpy()

    s_em = ap9.clustered_mean_ci(c_em)
    s_f1 = ap9.clustered_mean_ci(c_f1)
    s_acc = ap9.clustered_mean_ci(c_acc)
    s_pure = ap9.clustered_mean_ci(c_pure)

    valid_sub = df_sub[~df_sub["is_malformed_or_ambiguous"]]
    substr_sub = df_sub[df_sub["is_evidence_exact_substring"]]
    cats = Counter(df_sub["compliance_category"])

    row = dict(extra_cols)
    row.update({
        "n_clusters": s_em["n_clusters"],
        "n_runs": n,
        "em_mean": s_em["mean"],
        "em_ci95_low": s_em["ci95_low"],
        "em_ci95_high": s_em["ci95_high"],
        "f1_mean": s_f1["mean"],
        "f1_ci95_low": s_f1["ci95_low"],
        "f1_ci95_high": s_f1["ci95_high"],
        "acceptable_lc_rate": s_acc["mean"],
        "acceptable_lc_ci95_low": s_acc["ci95_low"],
        "acceptable_lc_ci95_high": s_acc["ci95_high"],
        "pure_target_script_rate": s_pure["mean"],
        "legit_code_mix_count": int(df_sub["is_legitimate_code_mixed"].sum()),
        "uncertain_shared_script_count": int(cats["uncertain_shared_script"]),
        "unprompted_code_mix_count": int(cats["unprompted_code_mixed"]),
        "ascii_drift_count": int(cats["ascii_english_drift"]),
        "non_target_or_ufffd_count": int(cats["non_target_script_or_ufffd"]),
        "empty_pct": round(100.0 * float(df_sub["empty_extraction"].mean()), 2),
        "malformed_pct": round(100.0 * float(df_sub["is_malformed_or_ambiguous"].mean()), 2),
        "repetitive_loop_pct": round(100.0 * float(df_sub["repetitive_loop"].mean()), 2),
        "long_unstopped_span_pct": round(100.0 * float(df_sub["long_unstopped_span"].mean()), 2),
        "ufffd_raw_pct": round(100.0 * float(df_sub["has_ufffd_raw"].mean()), 2),
        "cond_valid_n": len(valid_sub),
        "cond_valid_em_mean": round(float(valid_sub["em"].mean()), 6) if len(valid_sub) else None,
        "cond_valid_f1_mean": round(float(valid_sub["token_f1"].mean()), 6) if len(valid_sub) else None,
        "exact_substr_n": len(substr_sub),
        "exact_substr_em_mean": round(float(substr_sub["em"].mean()), 6) if len(substr_sub) else None,
        "exact_substr_f1_mean": round(float(substr_sub["token_f1"].mean()), 6) if len(substr_sub) else None,
    })
    return row


def paired_contrast(df_a: pd.DataFrame, df_b: pd.DataFrame, family: str, label: str, subgroup: str) -> dict:
    join_keys = ["evidence_group_id", "question_id", "language_code", "requested_position_pct"]
    merged = pd.merge(
        df_a[join_keys + ["em", "token_f1", "is_acceptable_preserving_code_mix", "is_malformed_or_ambiguous"]],
        df_b[join_keys + ["em", "token_f1", "is_acceptable_preserving_code_mix", "is_malformed_or_ambiguous"]],
        on=join_keys,
        suffixes=("_a", "_b"),
    )
    # In C-7 each evidence_group_id maps 1:1 to a single question_id (G=30 clusters)
    em_s = ap9.clustered_paired_stats(merged, "em_a", "em_b")
    f1_s = ap9.clustered_paired_stats(merged, "token_f1_a", "token_f1_b")
    lc_s = ap9.clustered_paired_stats(merged, "is_acceptable_preserving_code_mix_a", "is_acceptable_preserving_code_mix_b")
    return {
        "family": family,
        "contrast": label,
        "subgroup": subgroup,
        "n_pairs": em_s["n_pairs"],
        "n_clusters": em_s["n_clusters"],
        "em_a": em_s["mean_a"],
        "em_b": em_s["mean_b"],
        "em_diff": em_s["mean_diff"],
        "em_ci95_low": em_s["ci95_low"],
        "em_ci95_high": em_s["ci95_high"],
        "f1_a": f1_s["mean_a"],
        "f1_b": f1_s["mean_b"],
        "f1_diff": f1_s["mean_diff"],
        "f1_ci95_low": f1_s["ci95_low"],
        "f1_ci95_high": f1_s["ci95_high"],
        "f1_cohens_dz": f1_s["cohens_dz"],
        "f1_wins_b_gt_a": f1_s["q_wins_b_gt_a"],
        "f1_losses_b_lt_a": f1_s["q_losses_b_lt_a"],
        "lc_a": lc_s["mean_a"],
        "lc_b": lc_s["mean_b"],
        "lc_diff": lc_s["mean_diff"],
        "lc_ci95_low": lc_s["ci95_low"],
        "lc_ci95_high": lc_s["ci95_high"],
        "malformed_pct_a": round(100.0 * float(merged["is_malformed_or_ambiguous_a"].mean()), 2),
        "malformed_pct_b": round(100.0 * float(merged["is_malformed_or_ambiguous_b"].mean()), 2),
    }


def build_paired_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # 1. Native vs YaRN at 8K, 12K, 16K and pooled
    rows.append(
        paired_contrast(
            df[df["condition"].isin(["8192_native", "12288_native", "16384_native"])].assign(
                requested_position_pct=lambda x: x["requested_position_pct"].astype(str) + "_" + x["seq_len"].astype(str)
            ),
            df[df["condition"].isin(["8192_yarn_scale2", "12288_yarn_scale2", "16384_yarn_scale2"])].assign(
                requested_position_pct=lambda x: x["requested_position_pct"].astype(str) + "_" + x["seq_len"].astype(str)
            ),
            "rope_scaling",
            "yarn_scale2_minus_native",
            "pooled_8k_12k_16k",
        )
    )
    for seq_len in (8192, 12288, 16384):
        df_n = df[df["condition"] == f"{seq_len}_native"]
        df_y = df[df["condition"] == f"{seq_len}_yarn_scale2"]
        rows.append(paired_contrast(df_n, df_y, "rope_scaling", "yarn_scale2_minus_native", f"seq_{seq_len}"))
        for lc in LANG_ORDER:
            rows.append(
                paired_contrast(
                    df_n[df_n["language_code"] == lc],
                    df_y[df_y["language_code"] == lc],
                    "rope_scaling_by_lang",
                    "yarn_scale2_minus_native",
                    f"seq_{seq_len}_{lc}",
                )
            )
    # 2. Context-length comparisons
    ctx_pairs = [
        ("8192_native", "4096_native", "8k_native_minus_4k_native"),
        ("12288_native", "8192_native", "12k_native_minus_8k_native"),
        ("16384_native", "8192_native", "16k_native_minus_8k_native"),
        ("12288_yarn_scale2", "8192_yarn_scale2", "12k_yarn_minus_8k_yarn"),
        ("16384_yarn_scale2", "8192_yarn_scale2", "16k_yarn_minus_8k_yarn"),
    ]
    for cond_b, cond_a, lbl in ctx_pairs:
        rows.append(paired_contrast(df[df["condition"] == cond_a], df[df["condition"] == cond_b], "context_length", lbl, "all_10_langs"))
    return pd.DataFrame(rows)


def write_report(cond_df: pd.DataFrame, lang_df: pd.DataFrame, pos_df: pd.DataFrame, paired_df: pd.DataFrame, sub_df: pd.DataFrame) -> None:
    lines = [
        "# Final Held-Out XQuAD-IN C-7 Statistical Analysis Report (6,300 Runs)",
        "",
        "Primary metrics cluster by `evidence_group_id` (`G = 30` passage groups, `10,000` bootstrap replicates, `seed = 20261125`) across all `6,300` runs with zero exclusions.",
        "",
        "## 1. Per-Condition Summary (`n = 900` per condition)",
        "",
        "| Condition | EM Mean `[95% CI]` | F1 Mean `[95% CI]` | Acceptable LC | Malformed % | Repetitive % | `U+FFFD` % | Valid-Only F1 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, r in cond_df.iterrows():
        lines.append(
            f"| `{r['condition']}` | `{r['em_mean']:.4f}` `[{r['em_ci95_low']:.4f}, {r['em_ci95_high']:.4f}]` | "
            f"`{r['f1_mean']:.4f}` `[{r['f1_ci95_low']:.4f}, {r['f1_ci95_high']:.4f}]` | "
            f"`{100.0 * r['acceptable_lc_rate']:.2f}%` | `{r['malformed_pct']:.2f}%` | `{r['repetitive_loop_pct']:.2f}%` | "
            f"`{r['ufffd_raw_pct']:.2f}%` | `{r['cond_valid_f1_mean']:.4f}` |"
        )

    lines.extend([
        "",
        "## 2. Paired Contrasts (`YaRN - Native` and Context Length)",
        "",
        "| Family | Contrast | Slice | Pairs | EM Diff | F1 Diff `[95% CI]` | LC Diff |",
        "| :--- | :--- | :--- | ---: | ---: | :--- | ---: |",
    ])
    for _, r in paired_df[paired_df["family"].isin(["rope_scaling", "context_length"])].iterrows():
        lines.append(
            f"| `{r['family']}` | `{r['contrast']}` | `{r['subgroup']}` | {r['n_pairs']} | "
            f"`{r['em_diff']:+.4f}` | `{r['f1_diff']:+.4f}` `[{r['f1_ci95_low']:+.4f}, {r['f1_ci95_high']:+.4f}]` | `{r['lc_diff']:+.4f}` |"
        )

    lines.extend([
        "",
        "## 3. Evidence Position Summary (All 7 Conditions Pooled per Position)",
        "",
        "| Position | Runs | EM Mean `[95% CI]` | F1 Mean `[95% CI]` | Acceptable LC | Malformed % |",
        "| :--- | ---: | :--- | :--- | :---: | :---: |",
    ])
    for _, r in pos_df[pos_df["condition"] == "ALL"].iterrows():
        lines.append(
            f"| `{r['requested_position_pct']}%` | {r['n_runs']} | `{r['em_mean']:.4f}` `[{r['em_ci95_low']:.4f}, {r['em_ci95_high']:.4f}]` | "
            f"`{r['f1_mean']:.4f}` `[{r['f1_ci95_low']:.4f}, {r['f1_ci95_high']:.4f}]` | `{100.0 * r['acceptable_lc_rate']:.2f}%` | `{r['malformed_pct']:.2f}%` |"
        )

    lines.extend([
        "",
        "## 4. Per-Language Summary (`n = 630` per language)",
        "",
        "| Lang | EM Mean `[95% CI]` | F1 Mean `[95% CI]` | Acceptable LC | Pure Target Script | Uncertain Shared Script | Malformed % | Exact-Substr F1 |",
        "| :--- | :--- | :--- | :---: | :---: | ---: | :---: | :---: |",
    ])
    for _, r in lang_df[lang_df["condition"] == "ALL"].iterrows():
        lines.append(
            f"| `{r['language_code']}` | `{r['em_mean']:.4f}` `[{r['em_ci95_low']:.4f}, {r['em_ci95_high']:.4f}]` | "
            f"`{r['f1_mean']:.4f}` `[{r['f1_ci95_low']:.4f}, {r['f1_ci95_high']:.4f}]` | "
            f"`{100.0 * r['acceptable_lc_rate']:.2f}%` | `{100.0 * r['pure_target_script_rate']:.2f}%` | "
            f"{r['uncertain_shared_script_count']} | `{r['malformed_pct']:.2f}%` | `{r['exact_substr_f1_mean']:.4f}` |"
        )

    lines.extend([
        "",
        "## 5. Exact-Substring vs Non-Substring Sensitivity (Pooled Across All Conditions)",
        "",
        "| Subgroup | Runs | EM Mean `[95% CI]` | F1 Mean `[95% CI]` | Acceptable LC |",
        "| :--- | ---: | :--- | :--- | :---: |",
    ])
    for _, r in sub_df[sub_df["condition"] == "ALL"].iterrows():
        lines.append(
            f"| `{r['subgroup']}` | {r['n_runs']} | `{r['em_mean']:.4f}` `[{r['em_ci95_low']:.4f}, {r['em_ci95_high']:.4f}]` | "
            f"`{r['f1_mean']:.4f}` `[{r['f1_ci95_low']:.4f}, {r['f1_ci95_high']:.4f}]` | `{100.0 * r['acceptable_lc_rate']:.2f}%` |"
        )

    (OUT_DIR / "final_test_6300_analysis_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    passages = load_evidence_passages()
    merged_rows, hashes = load_and_verify_runs()
    df = score_all_runs(merged_rows, passages)
    df.to_csv(OUT_DIR / "per_run_scoring.csv", index=False)

    cond_df = pd.DataFrame([agg_cluster_row(df[df["condition"] == c], {"condition": c}) for c in COND_ORDER])
    cond_df.to_csv(OUT_DIR / "per_condition_metrics.csv", index=False)

    lang_rows = [agg_cluster_row(df[df["language_code"] == lc], {"language_code": lc, "condition": "ALL"}) for lc in LANG_ORDER]
    for lc in LANG_ORDER:
        for c in COND_ORDER:
            lang_rows.append(agg_cluster_row(df[(df["language_code"] == lc) & (df["condition"] == c)], {"language_code": lc, "condition": c}))
    lang_df = pd.DataFrame(lang_rows)
    lang_df.to_csv(OUT_DIR / "per_language_metrics.csv", index=False)

    pos_rows = [agg_cluster_row(df[df["requested_position_pct"] == p], {"condition": "ALL", "requested_position_pct": p}) for p in (10, 50, 90)]
    for c in COND_ORDER:
        for p in (10, 50, 90):
            pos_rows.append(agg_cluster_row(df[(df["condition"] == c) & (df["requested_position_pct"] == p)], {"condition": c, "requested_position_pct": p}))
    pos_df = pd.DataFrame(pos_rows)
    pos_df.to_csv(OUT_DIR / "evidence_position_comparison.csv", index=False)

    paired_df = build_paired_table(df)
    paired_df.to_csv(OUT_DIR / "paired_comparisons_summary.csv", index=False)

    sub_rows = [
        agg_cluster_row(df[df["is_evidence_exact_substring"]], {"condition": "ALL", "subgroup": "exact_substring_true"}),
        agg_cluster_row(df[~df["is_evidence_exact_substring"]], {"condition": "ALL", "subgroup": "exact_substring_false"}),
        agg_cluster_row(df[df["is_ambiguous_short_answer"]], {"condition": "ALL", "subgroup": "ambiguous_short_true"}),
        agg_cluster_row(df[~df["is_ambiguous_short_answer"]], {"condition": "ALL", "subgroup": "ambiguous_short_false"}),
    ]
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(OUT_DIR / "subgroup_sensitivity_summary.csv", index=False)

    write_report(cond_df, lang_df, pos_df, paired_df, sub_df)
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_runs_scored": int(len(df)),
        "clusters": int(df["evidence_group_id"].nunique()),
        "bootstrap_replicates": ap9.N_BOOT,
        "bootstrap_seed": ap9.BOOTSTRAP_SEED,
        "hashes_source": str(HASHES_JSON.relative_to(ROOT)),
        "extraction_module": "src/answer_extraction_v3_multilingual.py",
        "compliance_module": "src/language_compliance_v3_10lang.py",
        "scoring_module": "src/scoring_metrics.py",
    }
    (OUT_DIR / "reproducibility_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"ANALYZED {len(df)} RUNS -> {OUT_DIR}")


if __name__ == "__main__":
    main()
