"""Post-run integrity & diagnostic validator for the 900-run Sarvam-1 experiment.

Verifies:
  - Expected vs completed run counts (900 total across Track A/B, Native/Extrapolation/YaRN)
  - Zero errors / failed invariants; retries logged cleanly
  - Prompt token counts + 64-token generation reserve
  - Runtime RoPE configuration (freq_base, freq_scale, n_ctx, kv_cache_cells)
  - Paired Track B prompt_sha256 equality across all 360 native/YaRN pairs
  - Raw generation non-mutation, config SHA-256, and model SHA-256
  - Deterministic extraction & malformed-output diagnostics WITHOUT gold EM/F1 scoring
"""

import argparse
import hashlib
import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from answer_extraction import STRUCTURAL_SPLIT_RE, STRUCTURAL_START_RE, extract_answer

EXPECTED_CONFIG_V2_SHA256 = "81731acfdd41953003d8254aa5b1530351c245cd226aad4ed0fb5064109a2652"
EXPECTED_MODEL_SHA256 = "608cf36dc3f79d608a6d4f7c41c81e663bd919c44ac2d61af4029a0c2322c937"

TARGET_RANGES = {
    "bn": (0x0980, 0x09FF),
    "hi": (0x0900, 0x097F),
    "ta": (0x0B80, 0x0BFF),
}


def has_unexpected_non_target_script(text: str, lang_code: str) -> tuple[bool, bool]:
    """Return (has_other_non_latin_script, has_ascii_latin) without mutating text."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/inference/pilot_900")
    parser.add_argument("--matrix", default="results/inference/pilot_900_matrix_manifest.csv")
    parser.add_argument("--out-csv", default="results/inference/pilot_900/validation_diagnostics.csv")
    args = parser.parse_args()

    root = Path(args.root)
    raw_jsonl = root / "raw_generations.jsonl"
    assert raw_jsonl.exists(), f"Missing {raw_jsonl}"

    raw_lines = [json.loads(ln) for ln in raw_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    err_rows = [r for r in raw_lines if r.get("errors")]
    ok_rows = [r for r in raw_lines if not r.get("errors")]
    by_eid = {}
    dup_count = 0
    for r in ok_rows:
        eid = r["experiment_id"]
        if eid in by_eid:
            dup_count += 1
            prev = by_eid[eid]
            assert prev["raw_model_answer"] == r["raw_model_answer"], f"Mismatch in duplicate raw_model_answer for {eid}"
            assert prev["prompt_sha256"] == r["prompt_sha256"], f"Mismatch in duplicate prompt_sha256 for {eid}"
            assert prev["input_token_count"] == r["input_token_count"], f"Mismatch in duplicate input_token_count for {eid}"
        else:
            by_eid[eid] = r
    recs = list(by_eid.values())
    m_df = pd.read_csv(args.matrix)
    expected_ids = set(m_df["experiment_id"])
    actual_ids = [r["experiment_id"] for r in recs]
    assert set(actual_ids) == expected_ids, (
        f"ID mismatch: missing={len(expected_ids - set(actual_ids))}, extra={len(set(actual_ids) - expected_ids)}"
    )
    print(f"Raw JSONL audit: total_lines={len(raw_lines)}, unique_ok={len(recs)}, identical_dups={dup_count}, recorded_err_lines={len(err_rows)}")

    m_lookup = m_df.set_index("experiment_id").to_dict(orient="index")

    diag_rows = []
    tb_hashes = {}
    for r in recs:
        eid = r["experiment_id"]
        exp = m_lookup[eid]
        assert r["errors"] == "", f"Non-empty error in {eid}: {r['errors']}"
        assert r["config_sha256"] == EXPECTED_CONFIG_V2_SHA256
        assert r["model_sha256"] == EXPECTED_MODEL_SHA256
        assert r["prompt_sha256"] == exp["prompt_sha256"]
        assert r["configured_context_allocation"] == int(exp["configured_context_allocation"])
        assert r["input_token_count"] == int(exp["expected_llama_cpp_prompt_tokens"])
        assert r["input_token_count"] + 64 <= r["configured_context_allocation"]

        rv = r["runtime_rope_verified"]
        assert rv["n_ctx"] == rv["n_ctx_seq"] == rv["kv_cache_cells"] == r["configured_context_allocation"]
        assert rv["freq_base"] == 10000.0
        if r["rope_config"] == "native":
            assert rv["freq_scale"] == 1.0 and not rv["rope_warning_05"]
        else:
            assert rv["freq_scale"] == 0.5 and rv["rope_warning_05"]

        if r["track"] == "track_b":
            tb_hashes[(r["prompt_id"], r["rope_config"])] = r["prompt_sha256"]

        raw_ans = r["raw_model_answer"] or ""
        ext = extract_answer(raw_ans, r["generated_token_count"])
        flags = ext["extraction_flags"]

        norm_raw = raw_ans.replace("\r\n", "\n").lstrip(" \t\r\n")
        has_struct_cont = bool(STRUCTURAL_START_RE.match(norm_raw) or STRUCTURAL_SPLIT_RE.search(norm_raw))
        has_ufffd_raw = "\ufffd" in raw_ans
        has_ufffd_ext = "\ufffd" in ext["extracted_answer"]
        other_script_raw, has_latin_raw = has_unexpected_non_target_script(raw_ans, r["language_code"])
        other_script_ext, has_latin_ext = has_unexpected_non_target_script(ext["extracted_answer"], r["language_code"])

        diag_rows.append(
            {
                "experiment_id": eid,
                "condition": r["condition"],
                "track": r["track"],
                "rope_config": r["rope_config"],
                "rope_regime": r["rope_regime"],
                "language_code": r["language_code"],
                "question_id": r["question_id"],
                "seq_len": r["configured_context_allocation"],
                "req_pos": r["evidence_position_requested_pct"],
                "actual_pos": r["evidence_position_actual_pct"],
                "input_tokens": r["input_token_count"],
                "generated_tokens": r["generated_token_count"],
                "early_eos": r["generated_token_count"] < 64,
                "retry_count": int(r.get("retry_count", 0)),
                "wall_sec": r["runtime_wall_sec"],
                "pp_tok_s": r["prompt_tok_per_sec"],
                "tg_tok_s": r["eval_tok_per_sec"],
                "ram_host_mib": r["memory_host_mib"],
                "ram_kv_mib": r["memory_kv_context_mib"],
                "has_ufffd_raw": has_ufffd_raw,
                "has_ufffd_ext": has_ufffd_ext,
                "repetitive_loop": "repetitive_loop" in flags,
                "empty_extraction": "empty_extraction" in flags,
                "structural_continuation": has_struct_cont,
                "starts_with_structural_marker": "starts_with_structural_marker" in flags,
                "long_unstopped_span": "long_unstopped_span" in flags,
                "malformed_or_ambiguous": ext["is_malformed_or_ambiguous"],
                "other_non_target_script_raw": other_script_raw,
                "other_non_target_script_ext": other_script_ext,
                "has_ascii_latin_raw": has_latin_raw,
                "has_ascii_latin_ext": has_latin_ext,
                "extraction_flags": json.dumps(flags),
            }
        )

    # Verify all 360 Track B native vs yarn prompt_sha256 pairs
    b_pids = set(m_df[m_df["track"] == "track_b"]["prompt_id"])
    assert len(b_pids) == 360
    for pid in b_pids:
        assert tb_hashes[(pid, "native")] == tb_hashes[(pid, "yarn_scale2")]

    df = pd.DataFrame(diag_rows)
    out_csv = Path(args.out_csv)
    df.to_csv(out_csv, index=False)

    print(f"VALIDATED {len(df)}/{len(m_df)} RUNS WITH 0 ERRORS -> {out_csv}")
    print(f"Retries total: {int(df['retry_count'].sum())} | Early EOS (<64 tok): {int(df['early_eos'].sum())}")
    print(
        f"Wall sum: {df['wall_sec'].sum():.1f}s ({df['wall_sec'].sum() / 3600:.2f}h) | "
        f"Peak Host RAM: {int(df['ram_host_mib'].max())} MiB"
    )
    print("\n=== BY CONDITION + SEQ_LEN ===")
    g = (
        df.groupby(["condition", "rope_config", "seq_len"])
        .agg(
            n=("experiment_id", "count"),
            early_eos=("early_eos", "sum"),
            gen_mean=("generated_tokens", "mean"),
            wall_mean=("wall_sec", "mean"),
            pp_mean=("pp_tok_s", "mean"),
            tg_mean=("tg_tok_s", "mean"),
            ram_max=("ram_host_mib", "max"),
            ufffd_raw=("has_ufffd_raw", "sum"),
            loops=("repetitive_loop", "sum"),
            empty_ext=("empty_extraction", "sum"),
            struct_cont=("structural_continuation", "sum"),
            other_script_raw=("other_non_target_script_raw", "sum"),
            malformed=("malformed_or_ambiguous", "sum"),
        )
        .reset_index()
    )
    print(g.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
