"""Sensitivity re-scoring of the canonical 900 Pilot runs under Extraction Protocol v2.

Does NOT modify frozen v1 scores, raw generations, or previous reports.
Writes results/ablation_v2/extraction_v2_sensitivity_900.csv and prints
summary comparison tables (pooled, by condition, by language).
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_extraction_v2 import extract_answer_v2  # noqa: E402
from scoring_metrics import compute_em_f1  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
V1_SCORING_CSV = ROOT / "results" / "analysis" / "pilot_900" / "per_run_scoring.csv"
OUT_DIR = ROOT / "results" / "ablation_v2"
OUT_CSV = OUT_DIR / "extraction_v2_sensitivity_900.csv"
OUT_SUMMARY_JSON = OUT_DIR / "extraction_v2_sensitivity_summary.json"


def summarize(items: list[dict]) -> dict:
    n = len(items)
    v1_em = sum(float(x["v1_em"]) for x in items) / n
    v2_em = sum(float(x["v2_em"]) for x in items) / n
    v1_f1 = sum(float(x["v1_token_f1"]) for x in items) / n
    v2_f1 = sum(float(x["v2_token_f1"]) for x in items) / n
    v1_mal = sum(1 for x in items if x["v1_malformed"] == "True")
    v2_mal = sum(1 for x in items if x["v2_malformed"] == "True")
    v1_emp = sum(1 for x in items if x["v1_empty"] == "True")
    v2_emp = sum(1 for x in items if x["v2_empty"] == "True")
    v2_valid = [x for x in items if x["v2_malformed"] == "False"]
    return {
        "n_runs": n,
        "v1_em_mean": round(v1_em, 6),
        "v2_em_mean": round(v2_em, 6),
        "delta_em": round(v2_em - v1_em, 6),
        "v1_f1_mean": round(v1_f1, 6),
        "v2_f1_mean": round(v2_f1, 6),
        "delta_f1": round(v2_f1 - v1_f1, 6),
        "v1_malformed_count": v1_mal,
        "v2_malformed_count": v2_mal,
        "v1_empty_count": v1_emp,
        "v2_empty_count": v2_emp,
        "v2_cond_valid_n": len(v2_valid),
        "v2_cond_valid_f1_mean": round(sum(float(x["v2_token_f1"]) for x in v2_valid) / max(1, len(v2_valid)), 6),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(V1_SCORING_CSV.open(encoding="utf-8")))
    assert len(rows) == 900

    out_rows = []
    changed_extractions = 0
    changed_f1 = 0
    changed_em = 0
    flag_counts = Counter()

    for r in rows:
        v2 = extract_answer_v2(r["raw_model_answer"], int(r["generated_tokens"]))
        sc2 = compute_em_f1(v2["extracted_answer"], r["gold_answer"])
        v2_empty = not bool(v2["extracted_answer"])
        for fl in v2["extraction_flags"]:
            flag_counts[fl] += 1

        v1_f1 = float(r["token_f1"])
        v1_em = float(r["em"])
        if v2["extracted_answer"] != r["extracted_answer"]:
            changed_extractions += 1
        if abs(sc2["token_f1"] - v1_f1) > 1e-9:
            changed_f1 += 1
        if abs(sc2["em"] - v1_em) > 1e-9:
            changed_em += 1

        out_rows.append({
            "experiment_id": r["experiment_id"],
            "condition": r["condition"],
            "language_code": r["language_code"],
            "seq_len": r["seq_len"],
            "question_id": r["question_id"],
            "gold_answer": r["gold_answer"],
            "v1_extracted": r["extracted_answer"],
            "v2_extracted": v2["extracted_answer"],
            "extraction_changed": str(v2["extracted_answer"] != r["extracted_answer"]),
            "v1_empty": r["empty_extraction"],
            "v2_empty": str(v2_empty),
            "v1_malformed": r["is_malformed_or_ambiguous"],
            "v2_malformed": str(v2["is_malformed_or_ambiguous"]),
            "v1_flags": r["extraction_flags"],
            "v2_flags": json.dumps(v2["extraction_flags"], ensure_ascii=False),
            "v1_em": r["em"],
            "v2_em": str(sc2["em"]),
            "v1_token_f1": r["token_f1"],
            "v2_token_f1": str(sc2["token_f1"]),
            "delta_em": str(round(sc2["em"] - v1_em, 6)),
            "delta_f1": str(round(sc2["token_f1"] - v1_f1, 6)),
        })

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    summary = {
        "n_runs": len(out_rows),
        "changed_extractions": changed_extractions,
        "changed_f1_runs": changed_f1,
        "changed_em_runs": changed_em,
        "pooled": summarize(out_rows),
        "by_condition": {
            cond: summarize([x for x in out_rows if x["condition"] == cond])
            for cond in ["track_a_native", "track_b_native", "track_b_native_extrapolation", "track_b_scaled"]
        },
        "by_language": {
            lc: summarize([x for x in out_rows if x["language_code"] == lc])
            for lc in ["bn", "hi", "ta"]
        },
        "v2_flag_counts": dict(flag_counts),
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
