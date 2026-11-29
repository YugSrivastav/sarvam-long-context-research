"""Canonical 900-run extraction, scoring, and question-clustered statistical pipeline.

Reads results/inference/pilot_900/raw_generations.jsonl read-only (verifying byte
preservation via SHA-256), constructs the canonical 900-run dataset, applies the
frozen extraction protocol (src/answer_extraction.py) and frozen normalization
(src/scoring_metrics.py), and writes all Task 9 deliverables under results/analysis/pilot_900/.
"""

import collections
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_extraction import STRUCTURAL_SPLIT_RE, STRUCTURAL_START_RE, extract_answer
from scoring_metrics import compute_em_f1

RAW_JSONL = Path("results/inference/pilot_900/raw_generations.jsonl")
RUNS_MANIFEST_CSV = Path("results/inference/pilot_900/runs_manifest.csv")
MATRIX_MANIFEST_CSV = Path("results/inference/pilot_900_matrix_manifest.csv")
FROZEN_CFG_V2 = Path("results/inference/frozen_inference_config_v2.json")
TRACK_A_JSONL = Path("data/generated/pilot_tracks/track_a.jsonl")
TRACK_B_JSONL = Path("data/generated/pilot_tracks/track_b.jsonl")
PILOT_10_CSV = Path("metadata/pilot_10_questions_design.csv")

OUT_DIR = Path("results/analysis/pilot_900")
BOOTSTRAP_SEED = 20261125
N_BOOT = 10000

EXPECTED_CONFIG_SHA256 = "81731acfdd41953003d8254aa5b1530351c245cd226aad4ed0fb5064109a2652"
EXPECTED_MODEL_SHA256 = "608cf36dc3f79d608a6d4f7c41c81e663bd919c44ac2d61af4029a0c2322c937"

TARGET_RANGES = {
    "bn": (0x0980, 0x09FF),
    "hi": (0x0900, 0x097F),
    "ta": (0x0B80, 0x0BFF),
}

SCIENTIFIC_PARITY_IGNORE = {
    "timestamp_utc",
    "runtime_wall_sec",
    "load_ms",
    "prompt_eval_ms",
    "eval_ms",
    "total_llama_ms",
    "prompt_tok_per_sec",
    "eval_tok_per_sec",
    "retry_count",
    "prior_attempt_errors",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def check_non_target_scripts(text: str, lang_code: str) -> tuple[bool, bool]:
    lo, hi = TARGET_RANGES[lang_code]
    other_non_latin = False
    has_latin = False
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if lo <= cp <= hi:
            continue
        if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A):
            has_latin = True
            continue
        other_non_latin = True
    return other_non_latin, has_latin


def clustered_mean_ci(q_values: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOTSTRAP_SEED) -> dict:
    """Cluster bootstrap over question-level means (n_q = 10 clusters)."""
    vals = np.asarray(q_values, dtype=float)
    n_q = len(vals)
    mean_v = float(np.mean(vals))
    sd_v = float(np.std(vals, ddof=1)) if n_q > 1 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_q, size=(n_boot, n_q))
    boot_means = vals[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_clusters": int(n_q),
        "mean": round(mean_v, 6),
        "cluster_sd": round(sd_v, 6),
        "ci95_low": round(float(ci_lo), 6),
        "ci95_high": round(float(ci_hi), 6),
    }


def clustered_paired_stats(df_pairs: pd.DataFrame, val_a: str, val_b: str, seed: int = BOOTSTRAP_SEED) -> dict:
    """Compute paired (B - A) contrast aggregated by question_id with cluster bootstrap CI."""
    # Average paired differences within each question_id cluster so repeated positions/langs are not treated as independent
    df_tmp = df_pairs.copy()
    df_tmp["_diff"] = df_tmp[val_b] - df_tmp[val_a]
    q_agg = (
        df_tmp.groupby("question_id", sort=True)
        .agg(mean_a=(val_a, "mean"), mean_b=(val_b, "mean"), mean_diff=("_diff", "mean"), n_cells=("_diff", "count"))
        .reset_index()
    )
    diffs = q_agg["mean_diff"].to_numpy(dtype=float)
    n_q = len(diffs)
    mean_a = float(q_agg["mean_a"].mean())
    mean_b = float(q_agg["mean_b"].mean())
    mean_d = float(np.mean(diffs))
    sd_d = float(np.std(diffs, ddof=1)) if n_q > 1 else 0.0
    dz = (mean_d / sd_d) if sd_d > 0 else float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_q, size=(N_BOOT, n_q))
    boot = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])
    wins = int((diffs > 1e-12).sum())
    losses = int((diffs < -1e-12).sum())
    ties = int(n_q - wins - losses)
    return {
        "n_pairs": int(len(df_tmp)),
        "n_clusters": int(n_q),
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff": round(mean_d, 6),
        "cluster_sd_diff": round(sd_d, 6),
        "cohens_dz": round(float(dz), 4) if not math.isnan(dz) else None,
        "median_q_diff": round(float(np.median(diffs)), 6),
        "ci95_low": round(float(ci_lo), 6),
        "ci95_high": round(float(ci_hi), 6),
        "q_wins_b_gt_a": wins,
        "q_ties": ties,
        "q_losses_b_lt_a": losses,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_sha_before = sha256_file(RAW_JSONL)

    # Load authoritative references
    matrix_df = pd.read_csv(MATRIX_MANIFEST_CSV)
    runs_df = pd.read_csv(RUNS_MANIFEST_CSV)
    pilot10_df = pd.read_csv(PILOT_10_CSV)

    assert len(matrix_df) == 900 and len(runs_df) == 900
    assert set(matrix_df["experiment_id"]) == set(runs_df["experiment_id"])

    # Reference answers from frozen pilot track JSONLs (verified exact XQuAD dev answers)
    ref_lookup = {}
    for p in (TRACK_A_JSONL, TRACK_B_JSONL):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                ref_lookup[obj["prompt_id"]] = obj["answers"][0]

    # Substring alignment map from metadata/pilot_10_questions_design.csv
    substr_lookup = {}
    for _, r in pilot10_df.iterrows():
        qid = str(r["question_id"])
        for lang in ("bn", "hi", "ta"):
            substr_lookup[(qid, lang)] = bool(r[f"{lang}_ev_substr"])

    runs_ts_by_eid = runs_df.set_index("experiment_id")["timestamp_utc"].to_dict()
    matrix_by_eid = matrix_df.set_index("experiment_id").to_dict(orient="index")

    # =========================================================================
    # TASK 1 — Canonical 900-run dataset + Quarantine Audit (read-only raw JSONL)
    # =========================================================================
    raw_lines = RAW_JSONL.read_text(encoding="utf-8").splitlines()
    parsed_raw = [(i + 1, json.loads(ln)) for i, ln in enumerate(raw_lines) if ln.strip()]
    assert len(parsed_raw) == 912, f"Expected 912 lines, found {len(parsed_raw)}"

    by_eid = collections.defaultdict(list)
    for ln_num, obj in parsed_raw:
        by_eid[obj["experiment_id"]].append((ln_num, obj))

    canonical_records = []
    quarantine_records = []
    audit_events = []

    for eid in matrix_df["experiment_id"]:
        entries = by_eid[eid]
        ok_entries = [(ln_num, o) for ln_num, o in entries if not o.get("errors")]
        err_entries = [(ln_num, o) for ln_num, o in entries if o.get("errors")]
        assert len(ok_entries) >= 1, f"Missing successful record for {eid}"

        for ln_num, err_obj in err_entries:
            quarantine_records.append(
                {
                    "line_number": ln_num,
                    "experiment_id": eid,
                    "quarantine_reason": "historical_errored_record",
                    "timestamp_utc": err_obj.get("timestamp_utc", ""),
                    "errors": err_obj.get("errors", ""),
                    "retry_count": err_obj.get("retry_count", 0),
                    "record": err_obj,
                }
            )
            audit_events.append(
                {
                    "line_number": ln_num,
                    "experiment_id": eid,
                    "disposition": "quarantined_error",
                    "timestamp_utc": err_obj.get("timestamp_utc", ""),
                    "scientific_fields_conflict": False,
                    "differing_fields": "all_runtime_failed",
                    "errors": err_obj.get("errors", ""),
                }
            )

        # Verify all OK entries for eid match 100% on every scientific/content/hash field
        chosen_idx = 0
        if len(ok_entries) > 1:
            base_ln, base_obj = ok_entries[0]
            ref_ts = runs_ts_by_eid[eid]
            for k_idx, (ln_num, o) in enumerate(ok_entries):
                if o["timestamp_utc"] == ref_ts:
                    chosen_idx = k_idx
                diff_keys = sorted(
                    k for k in (set(base_obj) | set(o)) if base_obj.get(k) != o.get(k)
                )
                non_telemetry_diffs = [k for k in diff_keys if k not in SCIENTIFIC_PARITY_IGNORE]
                assert not non_telemetry_diffs, (
                    f"Conflicting scientific fields for duplicate {eid}: {non_telemetry_diffs}"
                )
            for k_idx, (ln_num, o) in enumerate(ok_entries):
                if k_idx != chosen_idx:
                    diff_keys = sorted(
                        k for k in (set(ok_entries[chosen_idx][1]) | set(o))
                        if ok_entries[chosen_idx][1].get(k) != o.get(k)
                    )
                    quarantine_records.append(
                        {
                            "line_number": ln_num,
                            "experiment_id": eid,
                            "quarantine_reason": "identical_duplicate_overlap_entry",
                            "timestamp_utc": o.get("timestamp_utc", ""),
                            "matches_kept_line": ok_entries[chosen_idx][0],
                            "differing_telemetry_fields": diff_keys,
                            "record": o,
                        }
                    )
                    audit_events.append(
                        {
                            "line_number": ln_num,
                            "experiment_id": eid,
                            "disposition": "quarantined_identical_duplicate",
                            "timestamp_utc": o.get("timestamp_utc", ""),
                            "scientific_fields_conflict": False,
                            "differing_fields": ";".join(diff_keys),
                            "errors": "",
                        }
                    )

        kept_ln, kept_obj = ok_entries[chosen_idx]
        exp_meta = matrix_by_eid[eid]
        assert kept_obj["model_sha256"] == EXPECTED_MODEL_SHA256 == exp_meta["model_sha256"]
        assert kept_obj["config_sha256"] == EXPECTED_CONFIG_SHA256 == exp_meta["config_sha256"]
        assert kept_obj["prompt_sha256"] == exp_meta["prompt_sha256"]
        assert kept_obj["configured_context_allocation"] == int(exp_meta["configured_context_allocation"])
        assert kept_obj["input_token_count"] == int(exp_meta["expected_llama_cpp_prompt_tokens"])

        canon_obj = dict(kept_obj)
        canon_obj["source_raw_line_number"] = kept_ln
        canon_obj["canonical_run_index"] = int(exp_meta["run_index"])
        canonical_records.append(canon_obj)

    assert len(canonical_records) == 900
    assert len(quarantine_records) == 12  # 11 identical duplicates + 1 historical error

    canonical_records.sort(key=lambda r: r["canonical_run_index"])
    canon_jsonl = OUT_DIR / "canonical_900.jsonl"
    with canon_jsonl.open("w", encoding="utf-8") as f:
        for r in canonical_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    audit_json = OUT_DIR / "duplicate_error_audit.json"
    audit_payload = {
        "raw_source_file": str(RAW_JSONL),
        "raw_source_sha256": raw_sha_before,
        "raw_total_lines": len(parsed_raw),
        "canonical_unique_ok_count": len(canonical_records),
        "quarantined_total": len(quarantine_records),
        "quarantined_identical_duplicates": sum(1 for q in quarantine_records if q["quarantine_reason"] == "identical_duplicate_overlap_entry"),
        "quarantined_historical_errors": sum(1 for q in quarantine_records if q["quarantine_reason"] == "historical_errored_record"),
        "scientific_content_conflicts": 0,
        "events": audit_events,
    }
    audit_json.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(audit_events).to_csv(OUT_DIR / "duplicate_error_audit.csv", index=False)

    # =========================================================================
    # TASK 2 & 3 & 4 & 5 — Extraction, Normalization, Scoring & Alignment Join
    # =========================================================================
    extraction_records = []
    scored_rows = []
    diag_rows = []

    for r in canonical_records:
        eid = r["experiment_id"]
        pid = r["prompt_id"]
        lang = r["language_code"]
        qid = r["question_id"]
        raw_ans = r["raw_model_answer"] if r["raw_model_answer"] is not None else ""
        gen_toks = int(r["generated_token_count"])

        ext = extract_answer(raw_ans, gen_toks)
        flags = ext["extraction_flags"]
        ext_ans = ext["extracted_answer"]

        norm_raw_for_struct = raw_ans.replace("\r\n", "\n").lstrip(" \t\r\n")
        has_struct_cont = bool(
            STRUCTURAL_START_RE.match(norm_raw_for_struct) or STRUCTURAL_SPLIT_RE.search(norm_raw_for_struct)
        )
        has_ufffd_raw = "\ufffd" in raw_ans
        has_ufffd_ext = "\ufffd" in ext_ans
        other_script_raw, latin_raw = check_non_target_scripts(raw_ans, lang)
        other_script_ext, latin_ext = check_non_target_scripts(ext_ans, lang)

        gold_ans = ref_lookup[pid]
        ev_substr = substr_lookup[(qid, lang)]
        sc = compute_em_f1(ext_ans, gold_ans)

        ext_rec = {
            "experiment_id": eid,
            "canonical_run_index": r["canonical_run_index"],
            "condition": r["condition"],
            "track": r["track"],
            "prompt_id": pid,
            "question_id": qid,
            "language_code": lang,
            "configured_context_allocation": int(r["configured_context_allocation"]),
            "evidence_position_requested_pct": int(r["evidence_position_requested_pct"]),
            "rope_config": r["rope_config"],
            "rope_regime": r["rope_regime"],
            "raw_model_answer": raw_ans,
            "extracted_answer": ext_ans,
            "generated_token_count": gen_toks,
            "extraction_flags": flags,
            "had_leading_newline": "had_leading_newline" in flags,
            "structural_continuation": has_struct_cont,
            "starts_with_structural_marker": "starts_with_structural_marker" in flags,
            "truncated_at_structural_marker": "truncated_at_structural_marker" in flags,
            "repetitive_loop": "repetitive_loop" in flags,
            "long_unstopped_span": "long_unstopped_span" in flags,
            "empty_extraction": "empty_extraction" in flags,
            "hit_max_token_limit": "hit_max_token_limit" in flags,
            "is_malformed_or_ambiguous": bool(ext["is_malformed_or_ambiguous"]),
            "has_ufffd_raw": has_ufffd_raw,
            "has_ufffd_ext": has_ufffd_ext,
            "other_non_target_script_raw": other_script_raw,
            "other_non_target_script_ext": other_script_ext,
            "has_ascii_latin_raw": latin_raw,
            "has_ascii_latin_ext": latin_ext,
        }
        extraction_records.append(ext_rec)

        scored_rows.append(
            {
                "experiment_id": eid,
                "canonical_run_index": r["canonical_run_index"],
                "schedule_index": int(r["schedule_index"]),
                "condition": r["condition"],
                "track": r["track"],
                "prompt_id": pid,
                "question_id": qid,
                "language": r["language"],
                "language_code": lang,
                "evidence_passage_id": r["evidence_passage_id"],
                "req_pos": int(r["evidence_position_requested_pct"]),
                "actual_pos": float(r["evidence_position_actual_pct"]),
                "seq_len": int(r["configured_context_allocation"]),
                "input_tokens": int(r["input_token_count"]),
                "generated_tokens": gen_toks,
                "early_eos": gen_toks < 64,
                "rope_config": r["rope_config"],
                "rope_regime": r["rope_regime"],
                "is_evidence_exact_substring": ev_substr,
                "gold_answer": gold_ans,
                "raw_model_answer": raw_ans,
                "extracted_answer": ext_ans,
                "norm_gold": sc["norm_gold"],
                "norm_pred": sc["norm_pred"],
                "em": sc["em"],
                "token_f1": sc["token_f1"],
                "pred_char_len": sc["pred_char_len"],
                "pred_word_len": sc["pred_word_len"],
                "gold_word_len": sc["gold_word_len"],
                "empty_extraction": "empty_extraction" in flags,
                "is_malformed_or_ambiguous": bool(ext["is_malformed_or_ambiguous"]),
                "had_leading_newline": "had_leading_newline" in flags,
                "structural_continuation": has_struct_cont,
                "starts_with_structural_marker": "starts_with_structural_marker" in flags,
                "repetitive_loop": "repetitive_loop" in flags,
                "long_unstopped_span": "long_unstopped_span" in flags,
                "has_ufffd_raw": has_ufffd_raw,
                "has_ufffd_ext": has_ufffd_ext,
                "other_non_target_script_raw": other_script_raw,
                "other_non_target_script_ext": other_script_ext,
                "has_ascii_latin_raw": latin_raw,
                "has_ascii_latin_ext": latin_ext,
                "extraction_flags": json.dumps(flags),
                "prompt_sha256": r["prompt_sha256"],
                "config_sha256": r["config_sha256"],
                "model_sha256": r["model_sha256"],
            }
        )

        diag_rows.append(
            {
                "experiment_id": eid,
                "condition": r["condition"],
                "track": r["track"],
                "rope_config": r["rope_config"],
                "rope_regime": r["rope_regime"],
                "language_code": lang,
                "question_id": qid,
                "seq_len": int(r["configured_context_allocation"]),
                "req_pos": int(r["evidence_position_requested_pct"]),
                "generated_tokens": gen_toks,
                "early_eos": gen_toks < 64,
                "has_ufffd_raw": has_ufffd_raw,
                "has_ufffd_ext": has_ufffd_ext,
                "other_non_target_script_raw": other_script_raw,
                "other_non_target_script_ext": other_script_ext,
                "has_ascii_latin_raw": latin_raw,
                "has_ascii_latin_ext": latin_ext,
                "repetitive_loop": "repetitive_loop" in flags,
                "empty_extraction": "empty_extraction" in flags,
                "structural_continuation": has_struct_cont,
                "starts_with_structural_marker": "starts_with_structural_marker" in flags,
                "long_unstopped_span": "long_unstopped_span" in flags,
                "is_malformed_or_ambiguous": bool(ext["is_malformed_or_ambiguous"]),
            }
        )

    ext_jsonl = OUT_DIR / "extraction_900.jsonl"
    with ext_jsonl.open("w", encoding="utf-8") as f:
        for er in extraction_records:
            f.write(json.dumps(er, ensure_ascii=False) + "\n")

    df = pd.DataFrame(scored_rows)
    df.to_csv(OUT_DIR / "per_run_scoring.csv", index=False)

    # =========================================================================
    # Aggregate Metric Tables (Primary all-900 denominator + Conditional diag)
    # =========================================================================
    def summarize_group(sub: pd.DataFrame, label_dict: dict) -> dict:
        q_em = sub.groupby("question_id", sort=True)["em"].mean().to_numpy()
        q_f1 = sub.groupby("question_id", sort=True)["token_f1"].mean().to_numpy()
        em_ci = clustered_mean_ci(q_em)
        f1_ci = clustered_mean_ci(q_f1)
        valid_sub = sub[~sub["is_malformed_or_ambiguous"]]
        row = dict(label_dict)
        row.update(
            {
                "n_runs": int(len(sub)),
                "n_questions": int(sub["question_id"].nunique()),
                "em_mean": em_ci["mean"],
                "em_cluster_sd": em_ci["cluster_sd"],
                "em_ci95_low": em_ci["ci95_low"],
                "em_ci95_high": em_ci["ci95_high"],
                "f1_mean": f1_ci["mean"],
                "f1_cluster_sd": f1_ci["cluster_sd"],
                "f1_ci95_low": f1_ci["ci95_low"],
                "f1_ci95_high": f1_ci["ci95_high"],
                "pred_char_len_mean": round(float(sub["pred_char_len"].mean()), 2),
                "pred_word_len_mean": round(float(sub["pred_word_len"].mean()), 2),
                "empty_count": int(sub["empty_extraction"].sum()),
                "empty_pct": round(100.0 * float(sub["empty_extraction"].mean()), 2),
                "malformed_count": int(sub["is_malformed_or_ambiguous"].sum()),
                "malformed_pct": round(100.0 * float(sub["is_malformed_or_ambiguous"].mean()), 2),
                "cond_valid_n": int(len(valid_sub)),
                "cond_valid_em_mean": round(float(valid_sub["em"].mean()), 6) if len(valid_sub) else None,
                "cond_valid_f1_mean": round(float(valid_sub["token_f1"].mean()), 6) if len(valid_sub) else None,
            }
        )
        return row

    # Per-condition metrics (overall condition + condition x seq_len)
    cond_rows = []
    for (cond, rope, regime), sub in df.groupby(["condition", "rope_config", "rope_regime"], sort=True):
        cond_rows.append(summarize_group(sub, {"level": "condition_overall", "condition": cond, "rope_config": rope, "rope_regime": regime, "seq_len": "ALL"}))
    for (cond, rope, regime, sl), sub in df.groupby(["condition", "rope_config", "rope_regime", "seq_len"], sort=True):
        cond_rows.append(summarize_group(sub, {"level": "condition_by_seq_len", "condition": cond, "rope_config": rope, "rope_regime": regime, "seq_len": int(sl)}))
    pd.DataFrame(cond_rows).to_csv(OUT_DIR / "per_condition_metrics.csv", index=False)

    # Per-language metrics (pooled + per condition + per condition x seq_len)
    lang_rows = []
    lang_rows.append(summarize_group(df, {"level": "pooled_all_900", "language_code": "ALL", "condition": "ALL", "seq_len": "ALL"}))
    for lang, sub in df.groupby("language_code", sort=True):
        lang_rows.append(summarize_group(sub, {"level": "language_overall", "language_code": lang, "condition": "ALL", "seq_len": "ALL"}))
    for (lang, cond), sub in df.groupby(["language_code", "condition"], sort=True):
        lang_rows.append(summarize_group(sub, {"level": "language_by_condition", "language_code": lang, "condition": cond, "seq_len": "ALL"}))
    for (lang, cond, sl), sub in df.groupby(["language_code", "condition", "seq_len"], sort=True):
        lang_rows.append(summarize_group(sub, {"level": "language_by_condition_seq_len", "language_code": lang, "condition": cond, "seq_len": int(sl)}))
    pd.DataFrame(lang_rows).to_csv(OUT_DIR / "per_language_metrics.csv", index=False)

    # Conditional valid-extraction-only table explicitly labeled as diagnostic sensitivity
    cond_valid_rows = [r for r in cond_rows] + [r for r in lang_rows if r["level"] in ("pooled_all_900", "language_overall")]
    pd.DataFrame(cond_valid_rows).to_csv(OUT_DIR / "conditional_valid_extraction_metrics.csv", index=False)

    # Answer-alignment subgroups (exact substring vs translated mismatch)
    align_rows = []
    for ev_sub, sub in df.groupby("is_evidence_exact_substring", sort=True):
        align_rows.append(summarize_group(sub, {"level": "overall", "is_evidence_exact_substring": bool(ev_sub), "condition": "ALL", "seq_len": "ALL", "language_code": "ALL"}))
    for (ev_sub, cond), sub in df.groupby(["is_evidence_exact_substring", "condition"], sort=True):
        align_rows.append(summarize_group(sub, {"level": "by_condition", "is_evidence_exact_substring": bool(ev_sub), "condition": cond, "seq_len": "ALL", "language_code": "ALL"}))
    for (ev_sub, cond, sl), sub in df.groupby(["is_evidence_exact_substring", "condition", "seq_len"], sort=True):
        align_rows.append(summarize_group(sub, {"level": "by_condition_seq_len", "is_evidence_exact_substring": bool(ev_sub), "condition": cond, "seq_len": int(sl), "language_code": "ALL"}))
    for (ev_sub, lang), sub in df.groupby(["is_evidence_exact_substring", "language_code"], sort=True):
        align_rows.append(summarize_group(sub, {"level": "by_language", "is_evidence_exact_substring": bool(ev_sub), "condition": "ALL", "seq_len": "ALL", "language_code": lang}))
    pd.DataFrame(align_rows).to_csv(OUT_DIR / "answer_alignment_subgroups.csv", index=False)

    # Context-length & evidence-position descriptive + paired contrast tables
    ctx_desc = []
    for (cond, sl), sub in df.groupby(["condition", "seq_len"], sort=True):
        ctx_desc.append(summarize_group(sub, {"condition": cond, "seq_len": int(sl)}))
    pos_desc = []
    for (cond, pos), sub in df.groupby(["condition", "req_pos"], sort=True):
        pos_desc.append(summarize_group(sub, {"level": "condition_x_pos", "condition": cond, "seq_len": "ALL", "req_pos": int(pos)}))
    for (cond, sl, pos), sub in df.groupby(["condition", "seq_len", "req_pos"], sort=True):
        pos_desc.append(summarize_group(sub, {"level": "condition_x_seq_x_pos", "condition": cond, "seq_len": int(sl), "req_pos": int(pos)}))
    pd.DataFrame(pos_desc).to_csv(OUT_DIR / "evidence_position_comparison.csv", index=False)

    # =========================================================================
    # TASK 6 & 7 — Paired Statistical Comparisons + Per-Question Raw Outputs
    # =========================================================================
    paired_summary_rows = []
    per_q_rows = []

    def run_paired_contrast(df_p: pd.DataFrame, family: str, label: str, subgroup: str, col_a_em: str, col_b_em: str, col_a_f1: str, col_b_f1: str, extra_q_cols: dict | None = None):
        st_em = clustered_paired_stats(df_p, col_a_em, col_b_em)
        st_f1 = clustered_paired_stats(df_p, col_a_f1, col_b_f1)
        paired_summary_rows.append(
            {
                "comparison_family": family,
                "contrast_label": label,
                "subgroup": subgroup,
                "n_pairs": st_em["n_pairs"],
                "n_clusters": st_em["n_clusters"],
                "em_a": st_em["mean_a"],
                "em_b": st_em["mean_b"],
                "em_diff_b_minus_a": st_em["mean_diff"],
                "em_cluster_sd_diff": st_em["cluster_sd_diff"],
                "em_cohens_dz": st_em["cohens_dz"],
                "em_ci95_low": st_em["ci95_low"],
                "em_ci95_high": st_em["ci95_high"],
                "em_q_win_tie_loss": f"{st_em['q_wins_b_gt_a']}/{st_em['q_ties']}/{st_em['q_losses_b_lt_a']}",
                "f1_a": st_f1["mean_a"],
                "f1_b": st_f1["mean_b"],
                "f1_diff_b_minus_a": st_f1["mean_diff"],
                "f1_cluster_sd_diff": st_f1["cluster_sd_diff"],
                "f1_cohens_dz": st_f1["cohens_dz"],
                "f1_ci95_low": st_f1["ci95_low"],
                "f1_ci95_high": st_f1["ci95_high"],
                "f1_q_win_tie_loss": f"{st_f1['q_wins_b_gt_a']}/{st_f1['q_ties']}/{st_f1['q_losses_b_lt_a']}",
            }
        )
        # Store question-level slice rows for main subgroups
        if extra_q_cols is not None:
            q_df = (
                df_p.groupby("question_id", sort=True)
                .agg(
                    n_pairs=("prompt_id", "count"),
                    em_a=(col_a_em, "mean"),
                    em_b=(col_b_em, "mean"),
                    f1_a=(col_a_f1, "mean"),
                    f1_b=(col_b_f1, "mean"),
                )
                .reset_index()
            )
            q_df["em_diff_b_minus_a"] = (q_df["em_b"] - q_df["em_a"]).round(6)
            q_df["f1_diff_b_minus_a"] = (q_df["f1_b"] - q_df["f1_a"]).round(6)
            for k, v in extra_q_cols.items():
                q_df[k] = v
            q_df["comparison_family"] = family
            q_df["contrast_label"] = label
            q_df["subgroup"] = subgroup
            per_q_rows.append(q_df)

    # A. Track B Native vs YaRN on identical prompt_id & prompt_sha256
    tb_nat = df[df["track"] == "track_b"][df[df["track"] == "track_b"]["rope_config"] == "native"]
    tb_yrn = df[df["track"] == "track_b"][df[df["track"] == "track_b"]["rope_config"] == "yarn_scale2"]
    tb_pair = tb_nat.merge(
        tb_yrn,
        on=["prompt_id", "question_id", "language_code", "seq_len", "req_pos", "prompt_sha256"],
        suffixes=("_nat", "_yarn"),
    )
    assert len(tb_pair) == 360

    run_paired_contrast(tb_pair, "A_track_b_native_vs_yarn", "YaRN - Native (All 4K-16K)", "ALL", "em_nat", "em_yarn", "token_f1_nat", "token_f1_yarn", {})
    run_paired_contrast(tb_pair[tb_pair["seq_len"] <= 8192], "A_track_b_native_vs_yarn", "YaRN - Native (<=8K native ctx)", "4K_8K", "em_nat", "em_yarn", "token_f1_nat", "token_f1_yarn", {})
    run_paired_contrast(tb_pair[tb_pair["seq_len"] > 8192], "A_track_b_native_vs_yarn", "YaRN - Unscaled Extrapolation (>8K)", "12K_16K", "em_nat", "em_yarn", "token_f1_nat", "token_f1_yarn", {})
    for sl, sub in tb_pair.groupby("seq_len", sort=True):
        run_paired_contrast(sub, "A_track_b_native_vs_yarn", f"YaRN - Native @ seq{sl}", f"seq{sl}", "em_nat", "em_yarn", "token_f1_nat", "token_f1_yarn", {"seq_len": int(sl)})
    for (sl, lang), sub in tb_pair.groupby(["seq_len", "language_code"], sort=True):
        run_paired_contrast(sub, "A_track_b_native_vs_yarn_by_lang", f"YaRN - Native @ seq{sl} ({lang})", f"seq{sl}_{lang}", "em_nat", "em_yarn", "token_f1_nat", "token_f1_yarn")
    for (sl, pos), sub in tb_pair.groupby(["seq_len", "req_pos"], sort=True):
        run_paired_contrast(sub, "A_track_b_native_vs_yarn_by_pos", f"YaRN - Native @ seq{sl} pos{pos}", f"seq{sl}_pos{pos}", "em_nat", "em_yarn", "token_f1_nat", "token_f1_yarn")

    # B & C. Context-length paired contrasts within Track B Native, Track B YaRN, and Track A Native
    ctx_contrast_rows = []
    for cond_name, lengths, fam in [
        ("track_b_native_combined", [(4096, 8192), (8192, 12288), (12288, 16384)], "B_native_rope_context_length"),
        ("track_b_scaled", [(4096, 8192), (8192, 12288), (12288, 16384)], "C_yarn_context_length"),
        ("track_a_native", [(4096, 8192)], "B_track_a_native_context_length"),
    ]:
        sub_c = df[df["track"] == "track_b"][df[df["track"] == "track_b"]["rope_config"] == ("yarn_scale2" if cond_name == "track_b_scaled" else "native")] if cond_name != "track_a_native" else df[df["condition"] == "track_a_native"]
        for l_lo, l_hi in lengths:
            p_lo = sub_c[sub_c["seq_len"] == l_lo]
            p_hi = sub_c[sub_c["seq_len"] == l_hi]
            m_len = p_lo.merge(p_hi, on=["question_id", "language_code", "req_pos"], suffixes=("_lo", "_hi"))
            assert len(m_len) == 90
            m_len["prompt_id"] = m_len["prompt_id_lo"]
            run_paired_contrast(m_len, fam, f"{cond_name}: {l_hi} - {l_lo}", f"{l_lo}_vs_{l_hi}", "em_lo", "em_hi", "token_f1_lo", "token_f1_hi", {"seq_len": f"{l_lo}->{l_hi}"})
            ctx_contrast_rows.append(paired_summary_rows[-1])
            for lang, sub_l in m_len.groupby("language_code", sort=True):
                run_paired_contrast(sub_l, fam + "_by_lang", f"{cond_name}: {l_hi} - {l_lo} ({lang})", f"{l_lo}_vs_{l_hi}_{lang}", "em_lo", "em_hi", "token_f1_lo", "token_f1_hi")
                ctx_contrast_rows.append(paired_summary_rows[-1])

    # D. Distractor-source exploratory comparison: Track A XQuAD vs Track B Dakshina (Native, 4K & 8K)
    ta = df[df["condition"] == "track_a_native"]
    tb48 = df[df["condition"] == "track_b_native"]
    m_src = ta.merge(tb48, on=["question_id", "language_code", "req_pos", "seq_len"], suffixes=("_xquad", "_dak"))
    assert len(m_src) == 180
    m_src["prompt_id"] = m_src["prompt_id_xquad"]
    run_paired_contrast(m_src, "D_exploratory_distractor_source", "Track B (Dakshina) - Track A (XQuAD) All 4K/8K", "4K_8K", "em_xquad", "em_dak", "token_f1_xquad", "token_f1_dak", {})
    for sl, sub in m_src.groupby("seq_len", sort=True):
        run_paired_contrast(sub, "D_exploratory_distractor_source", f"Track B - Track A @ seq{sl}", f"seq{sl}", "em_xquad", "em_dak", "token_f1_xquad", "token_f1_dak", {"seq_len": int(sl)})
    for lang, sub in m_src.groupby("language_code", sort=True):
        run_paired_contrast(sub, "D_exploratory_distractor_source_by_lang", f"Track B - Track A ({lang})", f"4K_8K_{lang}", "em_xquad", "em_dak", "token_f1_xquad", "token_f1_dak")

    # E. Evidence position contrasts within each condition (10% vs 50%, 50% vs 90%, 10% vs 90%)
    for cond, sub_c in df.groupby("condition", sort=True):
        for p_a, p_b in [(10, 50), (50, 90), (10, 90)]:
            da = sub_c[sub_c["req_pos"] == p_a]
            db = sub_c[sub_c["req_pos"] == p_b]
            m_pos = da.merge(db, on=["question_id", "language_code", "seq_len"], suffixes=("_pa", "_pb"))
            m_pos["prompt_id"] = m_pos["prompt_id_pa"]
            run_paired_contrast(m_pos, "E_evidence_position", f"{cond}: pos{p_b} - pos{p_a}", f"pos{p_a}_vs_{p_b}", "em_pa", "em_pb", "token_f1_pa", "token_f1_pb")

    pd.DataFrame(paired_summary_rows).to_csv(OUT_DIR / "paired_comparisons_summary.csv", index=False)
    pd.DataFrame(ctx_desc).to_csv(OUT_DIR / "context_length_comparison.csv", index=False)
    pd.concat(per_q_rows, ignore_index=True).to_csv(OUT_DIR / "per_question_paired_comparison.csv", index=False)

    # =========================================================================
    # TASK 8 — Separate Generation Diagnostics Table (by condition x length, condition, lang)
    # =========================================================================
    diag_df = pd.DataFrame(diag_rows)
    diag_tables = []
    for grp_name, keys in [
        ("overall", []),
        ("by_condition", ["condition", "rope_config", "rope_regime"]),
        ("by_condition_seq_len", ["condition", "rope_config", "rope_regime", "seq_len"]),
        ("by_language", ["language_code"]),
    ]:
        if not keys:
            grouped = [("ALL", diag_df)]
        else:
            grouped = diag_df.groupby(keys, sort=True)
        for gkey, sub in grouped:
            row = {"level": grp_name, "condition": "ALL", "rope_config": "ALL", "rope_regime": "ALL", "seq_len": "ALL", "language_code": "ALL"}
            if keys:
                vals = gkey if isinstance(gkey, tuple) else (gkey,)
                for k, v in zip(keys, vals):
                    row[k] = v
            row.update(
                {
                    "n_runs": int(len(sub)),
                    "gen_tok_mean": round(float(sub["generated_tokens"].mean()), 2),
                    "early_eos_count": int(sub["early_eos"].sum()),
                    "early_eos_pct": round(100.0 * float(sub["early_eos"].mean()), 2),
                    "ufffd_raw_count": int(sub["has_ufffd_raw"].sum()),
                    "ufffd_raw_pct": round(100.0 * float(sub["has_ufffd_raw"].mean()), 2),
                    "ufffd_ext_count": int(sub["has_ufffd_ext"].sum()),
                    "other_script_raw_count": int(sub["other_non_target_script_raw"].sum()),
                    "other_script_raw_pct": round(100.0 * float(sub["other_non_target_script_raw"].mean()), 2),
                    "other_script_ext_count": int(sub["other_non_target_script_ext"].sum()),
                    "ascii_latin_raw_count": int(sub["has_ascii_latin_raw"].sum()),
                    "ascii_latin_ext_count": int(sub["has_ascii_latin_ext"].sum()),
                    "repetitive_loop_count": int(sub["repetitive_loop"].sum()),
                    "repetitive_loop_pct": round(100.0 * float(sub["repetitive_loop"].mean()), 2),
                    "empty_extraction_count": int(sub["empty_extraction"].sum()),
                    "empty_extraction_pct": round(100.0 * float(sub["empty_extraction"].mean()), 2),
                    "structural_continuation_count": int(sub["structural_continuation"].sum()),
                    "structural_continuation_pct": round(100.0 * float(sub["structural_continuation"].mean()), 2),
                    "starts_with_marker_count": int(sub["starts_with_structural_marker"].sum()),
                    "long_unstopped_span_count": int(sub["long_unstopped_span"].sum()),
                    "malformed_or_ambiguous_count": int(sub["is_malformed_or_ambiguous"].sum()),
                    "malformed_or_ambiguous_pct": round(100.0 * float(sub["is_malformed_or_ambiguous"].mean()), 2),
                }
            )
            diag_tables.append(row)
    pd.DataFrame(diag_tables).to_csv(OUT_DIR / "generation_diagnostics.csv", index=False)

    # Verify raw_generations.jsonl remained 100% byte-for-byte untouched!
    raw_sha_after = sha256_file(RAW_JSONL)
    assert raw_sha_before == raw_sha_after, "CRITICAL: raw_generations.jsonl changed!"

    # =========================================================================
    # Reproducibility Manifest
    # =========================================================================
    output_files = sorted(p for p in OUT_DIR.iterdir() if p.is_file() and p.name != "reproducibility_manifest.json")
    repro = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_iterations": N_BOOT,
        "cluster_unit": "question_id (N_clusters = 10)",
        "inputs": {
            str(RAW_JSONL): {"sha256": raw_sha_after, "preserved_byte_for_byte": True},
            str(RUNS_MANIFEST_CSV): {"sha256": sha256_file(RUNS_MANIFEST_CSV)},
            str(MATRIX_MANIFEST_CSV): {"sha256": sha256_file(MATRIX_MANIFEST_CSV)},
            str(FROZEN_CFG_V2): {"sha256": sha256_file(FROZEN_CFG_V2), "internal_config_sha256": EXPECTED_CONFIG_SHA256},
            str(PILOT_10_CSV): {"sha256": sha256_file(PILOT_10_CSV)},
            str(TRACK_A_JSONL): {"sha256": sha256_file(TRACK_A_JSONL)},
            str(TRACK_B_JSONL): {"sha256": sha256_file(TRACK_B_JSONL)},
        },
        "scripts": {
            "src/answer_extraction.py": sha256_file(Path("src/answer_extraction.py")),
            "src/scoring_metrics.py": sha256_file(Path("src/scoring_metrics.py")),
            "src/analyze_pilot_900.py": sha256_file(Path("src/analyze_pilot_900.py")),
        },
        "outputs": {str(p): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in output_files},
    }
    (OUT_DIR / "reproducibility_manifest.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")

    print("=== PIPELINE COMPLETE ===")
    print("Canonical JSONL:", len(canonical_records), "| Quarantined:", len(quarantine_records), "| Raw SHA preserved:", raw_sha_after)
    print("Outputs written in:", OUT_DIR, "count=", len(output_files) + 1)


if __name__ == "__main__":
    main()
