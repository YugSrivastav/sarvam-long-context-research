"""Deterministic 10-language XQuAD-IN test sample & computational feasibility analyzer.

Reads data/raw/xquad_in_test/ metadata strictly read-only (never prints raw test text,
never generates prompts, never runs inference, never tunes hyperparameters).
Saves all design tables strictly under results/analysis/final_test_design/.
"""

import hashlib
import json
import math
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_long_context_datasets as gld  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "raw" / "xquad_in_test"
OUT_DIR = ROOT / "results" / "analysis" / "final_test_design"

LANGS_10 = ["bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"]
SELECTION_SEED = 20261129

# Empirical measured wall times (seconds/run) across N=1,428 completed Sarvam-1 CPU runs
# (Pilot-900 + ablation_v3 + ablation_v3_validation), plus Pilot-900 host RAM peaks.
SEQ_STATS = {
    4096: {"mean_s": 61.14, "p95_s": 67.28, "ram_mib": 2063, "kv_mib": 448},
    8192: {"mean_s": 131.32, "p95_s": 145.87, "ram_mib": 2511, "kv_mib": 896},
    12288: {"mean_s": 220.70, "p95_s": 245.13, "ram_mib": 2959, "kv_mib": 1344},
    16384: {"mean_s": 332.27, "p95_s": 366.82, "ram_mib": 3407, "kv_mib": 1792},
}
POSITIONS = [10, 50, 90]


def det_hash(key: str) -> str:
    return hashlib.sha256(f"{SELECTION_SEED}:{key}".encode("utf-8")).hexdigest()


def proportional_quotas(stratum_counts: dict[str, int], target_n: int) -> dict[str, int]:
    """Deterministic largest-remainder proportional allocation summing to target_n."""
    total = sum(stratum_counts.values())
    exact = {k: (v * target_n) / total for k, v in stratum_counts.items()}
    floors = {k: int(math.floor(exact[k])) for k in stratum_counts}
    rem = target_n - sum(floors.values())
    order = sorted(
        stratum_counts.keys(),
        key=lambda k: (-(exact[k] - floors[k]), -stratum_counts[k], k),
    )
    for k in order[:rem]:
        floors[k] += 1
    assert sum(floors.values()) == target_n
    return floors


def build_nested_stratified_sample(
    df_pool: pd.DataFrame,
    stratum_col: str,
    sizes: tuple[int, ...] = (20, 30, 40),
) -> pd.DataFrame:
    """Select nested deterministic subsets G20 ⊂ G30 ⊂ G40 proportionally across strata."""
    # Sort within each stratum deterministically by salted group hash
    ranked_by_stratum = {}
    for st, sub in df_pool.groupby(stratum_col, sort=True):
        s_sorted = sub.sort_values("salted_hash").reset_index(drop=True)
        ranked_by_stratum[st] = s_sorted

    stratum_counts = {st: len(df_s) for st, df_s in ranked_by_stratum.items()}
    selected_tier = {}  # group_hash16 -> smallest G size it enters (20, 30, or 40)
    prev_chosen = set()

    for g in sorted(sizes):
        quotas = proportional_quotas(stratum_counts, g)
        # Ensure monotonicity across nested tiers if rounding ever shifted by 1
        cur_chosen = set(prev_chosen)
        already_per_st = defaultdict(int)
        for gh in prev_chosen:
            st = df_pool.loc[df_pool["group_hash16"] == gh, stratum_col].iloc[0]
            already_per_st[st] += 1
        # Adjust quotas if floor caused deficit vs prev_chosen (rare)
        for st, cnt in already_per_st.items():
            if quotas[st] < cnt:
                quotas[st] = cnt
        while sum(quotas.values()) > g:
            # trim largest positive excess above already_per_st
            cand_st = max((st for st in quotas if quotas[st] > already_per_st[st]), key=lambda s: quotas[s] - already_per_st[s])
            quotas[cand_st] -= 1

        for st in sorted(quotas.keys()):
            need = quotas[st]
            taken_df = ranked_by_stratum[st].iloc[:need]
            for gh in taken_df["group_hash16"]:
                if gh not in cur_chosen:
                    cur_chosen.add(gh)
                    selected_tier[gh] = g
        assert len(cur_chosen) == g
        prev_chosen = cur_chosen

    out = df_pool[df_pool["group_hash16"].isin(selected_tier.keys())].copy()
    out["enters_at_sample_size"] = out["group_hash16"].map(selected_tier)
    out = out.sort_values(["enters_at_sample_size", "stratum", "salted_hash"]).reset_index(drop=True)
    out["sample_order"] = range(1, len(out) + 1)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hf_tok = Tokenizer.from_file(
        hf_hub_download("sarvamai/sarvam-1", filename="tokenizer.json", local_files_only=True)
    )

    test_data = {}
    for lc in LANGS_10:
        exs = json.loads((TEST_DIR / f"xquad_{lc}_test.json").read_text(encoding="utf-8"))["examples"]
        test_data[lc] = {str(ex["id"]): ex for ex in exs}

    common_qids = sorted(set.intersection(*[set(test_data[lc].keys()) for lc in LANGS_10]))
    assert len(common_qids) == 1190

    groups_by_hi = defaultdict(list)
    for qid in common_qids:
        p_hi = unicodedata.normalize("NFC", " ".join(test_data["hi"][qid]["context"].split()))
        groups_by_hi[hashlib.sha256(p_hi.encode("utf-8")).hexdigest()[:16]].append(qid)
    assert len(groups_by_hi) == 240

    group_rows = []
    for h16, qids in sorted(groups_by_hi.items()):
        rep_qid = sorted(qids)[0]
        ctx_toks = {
            lc: len(hf_tok.encode(gld.norm_nfc(test_data[lc][rep_qid]["context"]), add_special_tokens=False).ids)
            for lc in LANGS_10
        }
        mean_toks = round(sum(ctx_toks.values()) / len(LANGS_10), 2)

        # Evaluate each QID inside this passage group for exact-substring coverage across all 10 langs
        qid_cands = []
        for qid in sorted(qids):
            ev_langs = []
            amb_langs = []
            for lc in LANGS_10:
                ex = test_data[lc][qid]
                ctx = gld.norm_nfc(ex["context"])
                ans = gld.norm_nfc(ex["answers"][0]["text"])
                if gld.boundary_contains(ctx, ans):
                    ev_langs.append(lc)
                if gld.classify_answer(ans, hf_tok)["is_ambiguous"]:
                    amb_langs.append(lc)
            qid_cands.append({
                "qid": qid,
                "ev_cnt": len(ev_langs),
                "amb_cnt": len(amb_langs),
                "ev_langs": set(ev_langs),
                "q_hash": det_hash(qid),
            })

        # Best QID inside this passage group: maximize exact-substring count across the 10 langs,
        # prefer non-ambiguous answers as secondary deterministic criterion, break ties by salted hash
        best_q = sorted(
            qid_cands,
            key=lambda x: (-x["ev_cnt"], x["amb_cnt"], x["q_hash"]),
        )[0]
        # Deterministic unbiased QID (ignoring ev_cnt) for comparison metadata only
        unbiased_q = sorted(qid_cands, key=lambda x: x["q_hash"])[0]

        nq = len(qids)
        nq_stratum = "q_1_3" if nq <= 3 else ("q_4" if nq == 4 else ("q_5" if nq == 5 else "q_6_plus"))

        row = {
            "group_hash16": h16,
            "salted_hash": det_hash(h16),
            "n_questions_in_group": nq,
            "nq_stratum": nq_stratum,
            "mean_ctx_tokens_10langs": mean_toks,
            "min_ctx_tokens_10langs": min(ctx_toks.values()),
            "max_ctx_tokens_10langs": max(ctx_toks.values()),
            "selected_qid_max_align": best_q["qid"],
            "selected_ev_sub_count_10langs": best_q["ev_cnt"],
            "selected_ev_sub_all10": best_q["ev_cnt"] == 10,
            "selected_ambig_langs_count": best_q["amb_cnt"],
            "unbiased_qid_hash": unbiased_q["qid"],
            "unbiased_ev_sub_count_10langs": unbiased_q["ev_cnt"],
            "has_any_all10_qid": any(x["ev_cnt"] == 10 for x in qid_cands),
        }
        for lc in LANGS_10:
            row[f"ev_sub_{lc}"] = lc in best_q["ev_langs"]
        group_rows.append(row)

    gdf = pd.DataFrame(group_rows)
    # Add passage length tertile across all 240 groups
    gdf["len_tertile"] = pd.qcut(gdf["mean_ctx_tokens_10langs"], q=3, labels=["len_short", "len_med", "len_long"]).astype(str)
    gdf["stratum"] = gdf["len_tertile"] + "__" + gdf["nq_stratum"]
    gdf.to_csv(OUT_DIR / "passage_groups_240_inventory.csv", index=False)

    # Primary recommended design: nested stratified over ALL 240 passage groups (no topic bias toward literal translations)
    samp_all240 = build_nested_stratified_sample(gdf, "stratum", (20, 30, 40))
    samp_all240.to_csv(OUT_DIR / "proposed_nested_sample_20_30_40_all240.csv", index=False)

    # Alternative paired design: nested stratified over the 107 groups that have >=1 all-10-language exact-substring QID
    gdf_107 = gdf[gdf["has_any_all10_qid"]].copy()
    gdf_107["len_tertile_107"] = pd.qcut(gdf_107["mean_ctx_tokens_10langs"], q=3, labels=["len_short", "len_med", "len_long"]).astype(str)
    gdf_107["stratum"] = gdf_107["len_tertile_107"] + "__" + gdf_107["nq_stratum"]
    samp_107 = build_nested_stratified_sample(gdf_107, "stratum", (20, 30, 40))
    samp_107.to_csv(OUT_DIR / "alternative_nested_sample_20_30_40_all10substr.csv", index=False)

    # Compare G=20, 30, 40 properties across both sampling frames
    ss_rows = []
    for frame_name, sdf in [("stratified_all_240_max_align_qid", samp_all240), ("stratified_107_all10_exact_substr", samp_107)]:
        for g in (20, 30, 40):
            sub = sdf[sdf["enters_at_sample_size"] <= g]
            n_items = g * 10
            exact_items = int(sum(sub[f"ev_sub_{lc}"].sum() for lc in LANGS_10))
            # Normal approx paired-cluster MDE (approx z=2.802 or t_crit(df=g-1,0.975)+t(0.80)) assuming cluster SD_diff = 0.15
            # Using exact-ish multiplier for small df: for df=19 -> ~2.96, df=29 -> ~2.90, df=39 -> ~2.87
            mult = {20: 2.95, 30: 2.89, 40: 2.87}[g]
            mde_sd15 = round(mult * 0.15 / math.sqrt(g), 4)
            mde_sd20 = round(mult * 0.20 / math.sqrt(g), 4)
            # One-sample 95% CI half-width around p=0.20 with cluster SD~0.15 (conservative)
            ci_hw = round(2.09 * 0.15 / math.sqrt(g), 4)
            ss_rows.append({
                "sampling_frame": frame_name,
                "passage_groups_G": g,
                "matched_10lang_questions": g,
                "total_lang_question_instances": n_items,
                "runs_per_context_condition_3pos": g * 10 * 3,
                "groups_with_10of10_exact_substr": int(sub["selected_ev_sub_all10"].sum()),
                "pct_groups_10of10": round(100.0 * sub["selected_ev_sub_all10"].mean(), 1),
                "total_exact_substr_lang_q_pairs": exact_items,
                "pct_exact_substr_pairs": round(100.0 * exact_items / n_items, 1),
                "mean_ctx_tokens": round(float(sub["mean_ctx_tokens_10langs"].mean()), 1),
                "paired_mde_80pwr_sd015": mde_sd15,
                "paired_mde_80pwr_sd020": mde_sd20,
                "mean_ci95_halfwidth_sd015": ci_hw,
            })
    pd.DataFrame(ss_rows).to_csv(OUT_DIR / "sample_size_comparison.csv", index=False)

    # Experimental matrices A, B, A+B, C4 (essential 4), C5 (essential 5), C6 (+12K YaRN)
    matrices = {
        "Matrix_A_Native_Only": [
            (4096, "native"), (8192, "native"), (12288, "native"), (16384, "native"),
        ],
        "Matrix_B_YaRN_Only": [
            (4096, "yarn_scale2"), (8192, "yarn_scale2"), (12288, "yarn_scale2"), (16384, "yarn_scale2"),
        ],
        "Matrix_AB_Full_Paired": [
            (4096, "native"), (8192, "native"), (12288, "native"), (16384, "native"),
            (4096, "yarn_scale2"), (8192, "yarn_scale2"), (12288, "yarn_scale2"), (16384, "yarn_scale2"),
        ],
        "Matrix_C4_Essential_Paired": [
            (4096, "native"), (8192, "native"), (16384, "native"), (16384, "yarn_scale2"),
        ],
        "Matrix_C5_Essential_Plus_8K_YaRN": [
            (4096, "native"), (8192, "native"), (8192, "yarn_scale2"), (16384, "native"), (16384, "yarn_scale2"),
        ],
        "Matrix_C6_Essential_Plus_8K_12K_YaRN": [
            (4096, "native"), (8192, "native"), (8192, "yarn_scale2"), (12288, "yarn_scale2"), (16384, "native"), (16384, "yarn_scale2"),
        ],
    }

    cost_rows = []
    for mname, conds in matrices.items():
        sec_per_cell = sum(SEQ_STATS[sq]["mean_s"] for sq, _ in conds)
        p95_sec_per_cell = sum(SEQ_STATS[sq]["p95_s"] for sq, _ in conds)
        peak_ram_mib = max(SEQ_STATS[sq]["ram_mib"] for sq, _ in conds)
        peak_kv_mib = max(SEQ_STATS[sq]["kv_mib"] for sq, _ in conds)
        for g in (20, 30, 40):
            runs_per_cond = g * len(LANGS_10) * len(POSITIONS)  # 30 * G
            total_runs = len(conds) * runs_per_cond
            cpu_sec = runs_per_cond * sec_per_cell
            cpu_hours = cpu_sec / 3600.0
            cont_days = cpu_hours / 24.0
            # Realistic calendar days: +15% buffer for thermal drift, Windows/WSL checkpointing/resume & p95 variance
            conservative_hours = cpu_hours * 1.15
            conservative_days = conservative_hours / 24.0
            p95_days = (runs_per_cond * p95_sec_per_cell) / 86400.0
            cost_rows.append({
                "matrix": mname,
                "n_conditions": len(conds),
                "conditions": "; ".join(f"{sq}_{rp}" for sq, rp in conds),
                "sample_groups_G": g,
                "runs_per_condition": runs_per_cond,
                "total_runs": total_runs,
                "mean_sec_per_run": round(sec_per_cell / len(conds), 2),
                "expected_cpu_hours": round(cpu_hours, 2),
                "continuous_24_7_days": round(cont_days, 2),
                "realistic_days_plus15pct": round(conservative_days, 2),
                "p95_upper_days": round(p95_days, 2),
                "peak_ram_mib": peak_ram_mib,
                "peak_kv_mib": peak_kv_mib,
                "paired_native_vs_yarn_at_16k": (16384, "native") in conds and (16384, "yarn_scale2") in conds,
                "paired_native_vs_yarn_at_8k": (8192, "native") in conds and (8192, "yarn_scale2") in conds,
                "measures_12k_curve": any(sq == 12288 for sq, _ in conds),
            })
    pd.DataFrame(cost_rows).to_csv(OUT_DIR / "matrix_cost_comparison.csv", index=False)

    print("SAMPLE SIZE COMPARISON:")
    print(pd.DataFrame(ss_rows)[["sampling_frame", "passage_groups_G", "total_lang_question_instances", "groups_with_10of10_exact_substr", "pct_exact_substr_pairs", "paired_mde_80pwr_sd015"]].to_string(index=False))
    print("\nMATRIX COST COMPARISON:")
    print(pd.DataFrame(cost_rows)[["matrix", "sample_groups_G", "total_runs", "expected_cpu_hours", "continuous_24_7_days", "realistic_days_plus15pct", "peak_ram_mib"]].to_string(index=False))


if __name__ == "__main__":
    main()
