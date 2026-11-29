"""Post-inference non-scoring completion & runtime validation for 6,300-run final test.

Verifies ONLY execution integrity, hashes, duplicates/error preservation, and runtime diagnostics:
  - 6,300 unique error-free run_ids matching final_test_manifest_6300.csv
  - Identical prompt_sha256 across all 2,700 paired native-vs-yarn comparisons
  - Exact model_sha256, config_sha256, runtime n_ctx, freq_base, freq_scale, input_token_count
  - Quarantines/reports any historical duplicate or errored lines separately without modifying raw_generations.jsonl
  - Reports per-language and per-condition runtime, memory, throughput, errors, retries, and generation morphology
  - Strictly NO EM, NO Token F1, NO accuracy scoring or performance interpretation

Saves reports strictly under results/inference/final_test_6300/.
"""

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_sarvam_inference as rsi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = ROOT / "data" / "generated" / "final_test_6300"
OUT_DIR = ROOT / "results" / "inference" / "final_test_6300"


def main() -> None:
    raw_jsonl = OUT_DIR / "raw_generations.jsonl"
    raw_sha = rsi.sha256_file(raw_jsonl)
    raw_bytes = raw_jsonl.stat().st_size

    hashes = json.loads((GEN_DIR / "final_test_hashes.json").read_text(encoding="utf-8"))
    exp_cfg_sha = hashes["inference_config_v2_internal_sha256"]
    exp_model_sha = hashes["model_gguf_sha256"]

    manifest_df = pd.read_csv(GEN_DIR / "final_test_manifest_6300.csv")
    manifest_by_id = manifest_df.set_index("run_id").to_dict(orient="index")
    parity_df = pd.read_csv(GEN_DIR / "final_test_paired_parity_2700.csv")

    unique_ok = {}
    quarantine_rows = []
    total_lines = 0

    with raw_jsonl.open("r", encoding="utf-8") as f:
        for ln_no, ln in enumerate(f, start=1):
            if not ln.strip():
                continue
            total_lines += 1
            obj = json.loads(ln)
            rid = obj.get("run_id") or obj.get("experiment_id")
            if obj.get("errors"):
                quarantine_rows.append({"line": ln_no, "run_id": rid, "reason": "error_record", "errors": obj["errors"]})
                continue
            if rid in unique_ok:
                prev_raw = unique_ok[rid].get("raw_model_answer", "")
                cur_raw = obj.get("raw_model_answer", "")
                quarantine_rows.append({
                    "line": ln_no,
                    "run_id": rid,
                    "reason": "duplicate_identical" if prev_raw == cur_raw else "duplicate_conflict",
                    "prompt_match": unique_ok[rid].get("prompt_sha256") == obj.get("prompt_sha256"),
                })
                continue
            unique_ok[rid] = obj

    assert len(unique_ok) == 6300, f"Expected 6300 unique OK runs, got {len(unique_ok)}"
    assert set(unique_ok.keys()) == set(manifest_by_id.keys())

    # Verify every record's hashes & runtime RoPE invariants
    verified_rows = []
    for rid, r in unique_ok.items():
        exp = manifest_by_id[rid]
        assert r["errors"] == ""
        assert r["prompt_sha256"] == exp["prompt_sha256"]
        assert r["shared_context_body_sha256"] == exp["shared_context_body_sha256"]
        assert r["config_sha256"] == exp_cfg_sha
        assert r["model_sha256"] == exp_model_sha
        assert int(r["configured_context_allocation"]) == int(exp["seq_len"])
        assert int(r["input_token_count"]) == int(exp["llama_cpp_prompt_tokens"])
        rv = r["runtime_rope_verified"]
        assert int(rv["n_ctx"]) == int(exp["seq_len"]) == int(rv["kv_cache_cells"])
        exp_scale = 1.0 if r["rope_config"] == "native" else 0.5
        assert float(rv["freq_scale"]) == exp_scale and float(rv["freq_base"]) == 10000.0
        verified_rows.append(r)

    # Verify paired prompt hash parity across all 2,700 native-vs-yarn pairs
    for _, pr in parity_df.iterrows():
        rn = unique_ok[pr["native_run_id"]]
        ry = unique_ok[pr["yarn_run_id"]]
        assert rn["prompt_sha256"] == ry["prompt_sha256"] == pr["prompt_sha256"]
        assert rn["shared_context_body_sha256"] == ry["shared_context_body_sha256"] == pr["shared_context_body_sha256"]

    df = pd.DataFrame(verified_rows)
    df["condition"] = df["configured_context_allocation"].astype(str) + "_" + df["rope_config"]
    df["early_eos"] = df["generated_token_count"].astype(int) < 64
    df["has_ufffd_raw"] = df["raw_model_answer"].fillna("").str.contains("\ufffd", regex=False)

    def summarize(group_cols: list[str], level: str) -> pd.DataFrame:
        if not group_cols:
            sub_groups = [("ALL_6300", df)]
        else:
            sub_groups = [(k if isinstance(k, str) else "__".join(map(str, k)), g) for k, g in df.groupby(group_cols, sort=True)]
        rows = []
        for gname, g in sub_groups:
            rows.append({
                "level": level,
                "group": gname,
                "runs": len(g),
                "retries_sum": int(g["retry_count"].sum()),
                "wall_total_sec": round(float(g["runtime_wall_sec"].sum()), 2),
                "wall_mean_sec": round(float(g["runtime_wall_sec"].mean()), 2),
                "wall_max_sec": round(float(g["runtime_wall_sec"].max()), 2),
                "pp_mean_tok_s": round(float(g["prompt_tok_per_sec"].mean()), 2),
                "tg_mean_tok_s": round(float(g["eval_tok_per_sec"].mean()), 2),
                "ram_host_max_mib": int(g["memory_host_mib"].max()),
                "kv_max_mib": float(g["memory_kv_context_mib"].max()),
                "gen_tok_mean": round(float(g["generated_token_count"].mean()), 2),
                "early_eos_count": int(g["early_eos"].sum()),
                "ufffd_raw_count": int(g["has_ufffd_raw"].sum()),
            })
        return pd.DataFrame(rows)

    diag_df = pd.concat([
        summarize([], "overall"),
        summarize(["condition"], "by_condition"),
        summarize(["language_code"], "by_language"),
    ], ignore_index=True)
    diag_df.to_csv(OUT_DIR / "runtime_diagnostics_summary.csv", index=False)

    if quarantine_rows:
        pd.DataFrame(quarantine_rows).to_csv(OUT_DIR / "quarantine_audit.csv", index=False)

    total_wall = float(df["runtime_wall_sec"].sum())
    report_lines = [
        "# Final Held-Out XQuAD-IN 6,300-Run Inference Completion Report",
        "",
        "**Status:** **6,300 / 6,300 UNIQUE SUCCESSFUL RUNS COMPLETED & VERIFIED** (**Zero EM/F1 accuracy scoring performed**).",
        "",
        "## 1. Integrity & Hash Verification",
        f"- `raw_generations.jsonl`: `{total_lines}` lines (`6,300` unique error-free runs, `{len(quarantine_rows)}` quarantined duplicate/error lines), `{raw_bytes}` bytes, `SHA-256: {raw_sha}`.",
        f"- Verified `config_sha256 = {exp_cfg_sha}` and `model_sha256 = {exp_model_sha}` across `6,300 / 6,300` runs.",
        "- Verified `2,700 / 2,700` paired `Native` vs. `YaRN` prompt hashes (`8K`, `12K`, `16K`), runtime `n_ctx == kv_cache_cells`, `freq_base == 10000.0`, `freq_scale` (`1.0` / `0.5`), and exact input token counts.",
        f"- Total inference wall time: **`{total_wall:.2f} s` (`{total_wall/3600:.2f} h` / `{total_wall/86400:.2f} days`)**, total retries: **`{int(df['retry_count'].sum())}`**, peak host RAM: **`{int(df['memory_host_mib'].max())} MiB`** (`{float(df['memory_kv_context_mib'].max()):.0f} MiB` KV cache).",
        "",
        "## 2. Per-Condition & Per-Language Runtime Diagnostics",
        "",
        "| Level | Group | Runs | Retries | Wall Mean / Max (`s`) | `pp` / `tg` (`tok/s`) | Max RAM (`MiB`) | Gen Tok Mean | Early EOS | `U+FFFD` Raw |",
        "| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in diag_df.iterrows():
        report_lines.append(
            f"| `{r['level']}` | `{r['group']}` | {int(r['runs'])} | {int(r['retries_sum'])} | "
            f"{r['wall_mean_sec']:.2f} / {r['wall_max_sec']:.2f} | {r['pp_mean_tok_s']:.2f} / {r['tg_mean_tok_s']:.2f} | "
            f"{int(r['ram_host_max_mib'])} | {r['gen_tok_mean']:.2f} | {int(r['early_eos_count'])} | {int(r['ufffd_raw_count'])} |"
        )
    (OUT_DIR / "completion_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    ver = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "total_raw_lines": total_lines,
        "unique_ok_runs": len(unique_ok),
        "quarantined_lines": len(quarantine_rows),
        "paired_parity_verified": len(parity_df),
        "raw_generations_sha256": raw_sha,
        "raw_generations_bytes": raw_bytes,
    }
    (OUT_DIR / "verification_summary.json").write_text(json.dumps(ver, indent=2) + "\n", encoding="utf-8")
    print(f"FINAL_TEST_6300_VERIFIED | unique=6300 | wall_h={total_wall/3600:.2f} | raw_sha={raw_sha[:16]}")


if __name__ == "__main__":
    main()
