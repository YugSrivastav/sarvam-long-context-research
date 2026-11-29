"""Post-execution validation & generation diagnostics for ablation_v3 (270 runs).

Verifies exact prompt/config/model hashes, runtime RoPE settings, context/KV
allocations, telemetry (runtime, throughput, memory), and non-accuracy
generation diagnostics (without computing EM/F1 or scoring gold answers).
Writes verification_summary.json and generation_diagnostics_summary.csv under
results/inference/ablation_v3/.
"""

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_extraction_v2 import extract_answer_v2  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INF_DIR = ROOT / "results" / "inference" / "ablation_v3"
RAW_JSONL = INF_DIR / "raw_generations.jsonl"
RUNS_CSV = INF_DIR / "runs_manifest.csv"
SCHED_CSV = INF_DIR / "execution_schedule.csv"
FAILED_JSONL = INF_DIR / "failed_attempts.jsonl"
LOGS_DIR = INF_DIR / "logs"

EXPECTED_MANIFEST_CSV = ROOT / "results" / "ablation_v3" / "ablation_270_manifest_v3.csv"
EXPECTED_PROMPTS_JSONL = ROOT / "results" / "ablation_v3" / "prompt_variants_v3.jsonl"
HASHES_V3_JSON = ROOT / "results" / "ablation_v3" / "ablation_config_hashes_v3.json"

TARGET_RANGES = {
    "bn": (0x0980, 0x09FF),
    "hi": (0x0900, 0x097F),
    "ta": (0x0B80, 0x0BFF),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def script_flags(text: str, lc: str) -> dict:
    import unicodedata

    lo, hi = TARGET_RANGES[lc]
    has_ufffd = "\ufffd" in text
    has_ascii = any("A" <= c <= "Z" or "a" <= c <= "z" for c in text)
    has_target = any(lo <= ord(c) <= hi and unicodedata.category(c).startswith("L") for c in text)
    other_non_target = False
    for c in text:
        if not unicodedata.category(c).startswith("L"):
            continue
        cp = ord(c)
        if ("A" <= c <= "Z") or ("a" <= c <= "z") or (lo <= cp <= hi):
            continue
        other_non_target = True
        break
    return {
        "has_ufffd": has_ufffd,
        "has_ascii_latin": has_ascii,
        "has_target_indic": has_target,
        "other_non_target_script": other_non_target,
    }


def summarize_telemetry_and_diag(rows: list[dict], ext_rows: list[dict], group_type: str, group_val: str) -> dict:
    n = len(rows)
    walls = [float(r["runtime_wall_sec"]) for r in rows]
    pps = [float(r["prompt_tok_per_sec"]) for r in rows]
    tgs = [float(r["eval_tok_per_sec"]) for r in rows]
    hosts = [int(r["memory_host_mib"]) for r in rows]
    kvs = [float(r["runtime_rope_verified"]["kv_cache_mib"]) for r in rows]
    gens = [int(r["generated_token_count"]) for r in rows]

    return {
        "group_type": group_type,
        "group_value": group_val,
        "n_runs": n,
        "wall_total_sec": round(sum(walls), 2),
        "wall_mean_sec": round(sum(walls) / n, 2),
        "wall_min_sec": round(min(walls), 2),
        "wall_max_sec": round(max(walls), 2),
        "pp_mean_tok_s": round(sum(pps) / n, 2),
        "tg_mean_tok_s": round(sum(tgs) / n, 2),
        "ram_host_min_mib": min(hosts),
        "ram_host_max_mib": max(hosts),
        "kv_mib_max": max(kvs),
        "gen_tok_mean": round(sum(gens) / n, 2),
        "early_eos_count": sum(1 for g in gens if g < 64),
        "early_eos_pct": round(100.0 * sum(1 for g in gens if g < 64) / n, 2),
        "ufffd_raw_count": sum(1 for e in ext_rows if e["raw_ufffd"]),
        "other_script_raw_count": sum(1 for e in ext_rows if e["raw_other_script"]),
        "other_script_ext_count": sum(1 for e in ext_rows if e["ext_other_script"]),
        "target_indic_ext_count": sum(1 for e in ext_rows if e["ext_target_indic"]),
        "target_indic_ext_pct": round(100.0 * sum(1 for e in ext_rows if e["ext_target_indic"]) / n, 2),
        "ascii_latin_ext_count": sum(1 for e in ext_rows if e["ext_ascii"]),
        "ascii_latin_ext_pct": round(100.0 * sum(1 for e in ext_rows if e["ext_ascii"]) / n, 2),
        "pure_ascii_ext_count": sum(1 for e in ext_rows if e["ext_ascii"] and not e["ext_target_indic"] and not e["ext_other_script"]),
        "mixed_target_ascii_ext_count": sum(1 for e in ext_rows if e["ext_ascii"] and e["ext_target_indic"] and not e["ext_other_script"]),
        "empty_ext_count": sum(1 for e in ext_rows if e["empty_ext"]),
        "empty_ext_pct": round(100.0 * sum(1 for e in ext_rows if e["empty_ext"]) / n, 2),
        "malformed_v2_count": sum(1 for e in ext_rows if e["malformed_v2"]),
        "malformed_v2_pct": round(100.0 * sum(1 for e in ext_rows if e["malformed_v2"]) / n, 2),
        "repetitive_loop_count": sum(1 for e in ext_rows if "repetitive_loop" in e["flags"]),
        "long_unstopped_span_count": sum(1 for e in ext_rows if "long_unstopped_span" in e["flags"]),
        "stripped_inst_count": sum(1 for e in ext_rows if "stripped_leading_inst_marker" in e["flags"]),
        "stripped_ans_label_count": sum(1 for e in ext_rows if "stripped_leading_answer_label" in e["flags"]),
        "starts_structural_count": sum(1 for e in ext_rows if "starts_with_structural_marker" in e["flags"]),
        "truncated_structural_count": sum(1 for e in ext_rows if "truncated_at_structural_marker" in e["flags"]),
    }


def main() -> None:
    assert not FAILED_JSONL.exists(), f"Unexpected failed_attempts.jsonl at {FAILED_JSONL}"

    # Verify frozen v3 inputs & hashes intact
    hv3 = json.loads(HASHES_V3_JSON.read_text(encoding="utf-8"))
    for sec in ("scripts_and_frozen_specs", "ablation_v3_deliverables"):
        for rel, meta in hv3[sec].items():
            p = ROOT / rel
            assert sha256_file(p) == meta["sha256"] and p.stat().st_size == meta["bytes"], f"Tampered: {rel}"

    expected_manifest = list(csv.DictReader(EXPECTED_MANIFEST_CSV.open(encoding="utf-8")))
    expected_by_id = {r["ablation_run_id"]: r for r in expected_manifest}
    sched_rows = list(csv.DictReader(SCHED_CSV.open(encoding="utf-8")))
    runs_csv_rows = list(csv.DictReader(RUNS_CSV.open(encoding="utf-8")))
    raw_lines = [ln for ln in RAW_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_rows = [json.loads(ln) for ln in raw_lines]

    assert len(expected_manifest) == 270
    assert len(sched_rows) == 270
    assert len(runs_csv_rows) == 270
    assert len(raw_rows) == 270
    assert len({r["ablation_run_id"] for r in raw_rows}) == 270

    expected_cfg_sha = hv3["inference_config_v2_internal_sha256"]
    expected_model_sha = hv3["model"]["gguf_sha256"]

    retries_total = 0
    errors_total = 0
    ext_records = []

    for i, r in enumerate(raw_rows, start=1):
        eid = r["ablation_run_id"]
        exp = expected_by_id[eid]
        assert int(r["schedule_index"]) == i
        assert r["errors"] == ""
        retries_total += int(r["retry_count"])
        if r["errors"]:
            errors_total += 1

        # Verify immutable hash & allocation invariants
        assert r["prompt_sha256"] == exp["prompt_sha256"]
        assert r["shared_context_body_sha256"] == exp["shared_context_body_sha256"]
        assert r["config_sha256"] == expected_cfg_sha
        assert r["model_sha256"] == expected_model_sha

        ctx_len = int(exp["configured_context_allocation"])
        rope_name = exp["rope_config"]
        rv = r["runtime_rope_verified"]
        assert int(r["configured_context_allocation"]) == ctx_len
        assert int(r["input_token_count"]) == int(exp["llama_cpp_prompt_tokens"])
        assert int(r["input_token_count"]) + 64 <= ctx_len
        assert 0 <= int(r["generated_token_count"]) <= 64
        assert rv["n_ctx"] == ctx_len and rv["n_ctx_seq"] == ctx_len and rv["kv_cache_cells"] == ctx_len
        assert rv["freq_base"] == 10000.0
        if rope_name == "native":
            assert rv["freq_scale"] == 1.0 and rv["rope_warning_05"] is False
        else:
            assert rv["freq_scale"] == 0.5 and rv["rope_warning_05"] is True

        # Check stderr log exists cleanly without mismatch
        log_path = LOGS_DIR / f"{eid}.stderr.log"
        assert log_path.exists() and log_path.stat().st_size > 0, log_path

        # Extraction v2 generation diagnostics ONLY (zero gold comparison / zero scoring!)
        v2 = extract_answer_v2(r["raw_model_answer"], int(r["generated_token_count"]))
        raw_sf = script_flags(r["raw_model_answer"], r["language_code"])
        ext_sf = script_flags(v2["extracted_answer"], r["language_code"])
        ext_records.append({
            "ablation_run_id": eid,
            "variant": r["variant"],
            "language_code": r["language_code"],
            "seq_len": ctx_len,
            "rope_config": rope_name,
            "flags": v2["extraction_flags"],
            "empty_ext": not bool(v2["extracted_answer"]),
            "malformed_v2": bool(v2["is_malformed_or_ambiguous"]),
            "raw_ufffd": raw_sf["has_ufffd"],
            "raw_other_script": raw_sf["other_non_target_script"],
            "ext_other_script": ext_sf["other_non_target_script"],
            "ext_target_indic": ext_sf["has_target_indic"],
            "ext_ascii": ext_sf["has_ascii_latin"],
        })

    diag_rows = []
    diag_rows.append(summarize_telemetry_and_diag(raw_rows, ext_records, "overall", "ALL_270"))
    for var in ("A", "B", "C"):
        idx_pairs = [(r, e) for r, e in zip(raw_rows, ext_records) if r["variant"] == var]
        diag_rows.append(summarize_telemetry_and_diag([x[0] for x in idx_pairs], [x[1] for x in idx_pairs], "by_variant", var))
    for sl in (4096, 8192, 16384):
        idx_pairs = [(r, e) for r, e in zip(raw_rows, ext_records) if int(r["configured_context_allocation"]) == sl]
        diag_rows.append(summarize_telemetry_and_diag([x[0] for x in idx_pairs], [x[1] for x in idx_pairs], "by_seq_len", f"{sl}_{idx_pairs[0][0]['rope_config']}"))
    for lc in ("bn", "hi", "ta"):
        idx_pairs = [(r, e) for r, e in zip(raw_rows, ext_records) if r["language_code"] == lc]
        diag_rows.append(summarize_telemetry_and_diag([x[0] for x in idx_pairs], [x[1] for x in idx_pairs], "by_language", lc))
    for var in ("A", "B", "C"):
        for sl in (4096, 8192, 16384):
            idx_pairs = [(r, e) for r, e in zip(raw_rows, ext_records) if r["variant"] == var and int(r["configured_context_allocation"]) == sl]
            diag_rows.append(summarize_telemetry_and_diag([x[0] for x in idx_pairs], [x[1] for x in idx_pairs], "by_variant_seq_len", f"{var}__seq{sl}"))
    for var in ("A", "B", "C"):
        for lc in ("bn", "hi", "ta"):
            idx_pairs = [(r, e) for r, e in zip(raw_rows, ext_records) if r["variant"] == var and r["language_code"] == lc]
            diag_rows.append(summarize_telemetry_and_diag([x[0] for x in idx_pairs], [x[1] for x in idx_pairs], "by_variant_lang", f"{var}__{lc}"))

    diag_csv = INF_DIR / "generation_diagnostics_summary.csv"
    with diag_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(diag_rows[0].keys()))
        w.writeheader()
        w.writerows(diag_rows)

    ver_summary = {
        "total_runs_verified": len(raw_rows),
        "unique_run_ids": len({r["ablation_run_id"] for r in raw_rows}),
        "errors_total": errors_total,
        "retries_total": retries_total,
        "raw_generations_sha256": sha256_file(RAW_JSONL),
        "raw_generations_bytes": RAW_JSONL.stat().st_size,
        "runs_manifest_sha256": sha256_file(RUNS_CSV),
        "execution_schedule_sha256": sha256_file(SCHED_CSV),
        "overall": diag_rows[0],
        "by_variant": [x for x in diag_rows if x["group_type"] == "by_variant"],
        "by_seq_len": [x for x in diag_rows if x["group_type"] == "by_seq_len"],
        "by_language": [x for x in diag_rows if x["group_type"] == "by_language"],
    }
    (INF_DIR / "verification_summary.json").write_text(json.dumps(ver_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(ver_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
