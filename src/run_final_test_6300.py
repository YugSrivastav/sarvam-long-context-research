"""Single-runner resumable executor for the 6,300-run ten-language XQuAD-IN C-7 evaluation.

Uses strictly validated inputs under data/generated/final_test_6300/:
  - final_test_prompts_6300.jsonl (streamed via pre-indexed byte offsets to keep runner RAM <100 MiB)
  - final_test_manifest_6300.csv
  - final_test_hashes.json
and frozen config results/inference/frozen_inference_config_v2.json.

Strict safeguards:
  - Enforces single-runner concurrency = 1 via .runner.lock (fcntl), WSL ps check, and Windows tasklist check.
  - Preserves resumable append-only per-run checkpointing (raw_generations.jsonl + runs_manifest.csv).
  - Never overwrites completed generations; resumes strictly by unique error-free run_id.
  - Quarantines any historical duplicate or errored lines non-destructively in resume audits.
  - Verifies runtime n_ctx, kv_cache_cells, freq_base, freq_scale, RoPE scaling warning,
    exact input prompt_eval_tokens, 64-token reserve headroom, and generated_token_count on every run.
  - Records actual evidence position, RAM breakdown, throughput, wall time, errors, and retries.
  - Zero scoring, zero accuracy evaluation, zero prompt/parameter tuning, zero external network calls.

Writes all outputs strictly under results/inference/final_test_6300/.
"""

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_sarvam_inference as rsi  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GEN_DIR = ROOT / "data" / "generated" / "final_test_6300"
PROMPTS_JSONL = GEN_DIR / "final_test_prompts_6300.jsonl"
MANIFEST_6300_CSV = GEN_DIR / "final_test_manifest_6300.csv"
HASHES_JSON = GEN_DIR / "final_test_hashes.json"
FROZEN_CFG_JSON = ROOT / "results" / "inference" / "frozen_inference_config_v2.json"

DEFAULT_OUT_DIR = ROOT / "results" / "inference" / "final_test_6300"

CSV_FIELDNAMES = [
    "run_id",
    "experiment_id",
    "shared_context_id",
    "schedule_index",
    "execution_order_seed",
    "variant",
    "evidence_group_id",
    "group_hash16",
    "question_id",
    "language",
    "language_code",
    "is_evidence_exact_substring",
    "is_ambiguous_short_answer",
    "evidence_position_requested_pct",
    "evidence_position_actual_pct",
    "configured_context_allocation",
    "generation_reserve_tokens",
    "input_token_count",
    "expected_llama_cpp_prompt_tokens",
    "generated_token_count",
    "rope_config",
    "rope_regime",
    "retry_count",
    "timestamp_utc",
    "runtime_wall_sec",
    "load_ms",
    "prompt_eval_ms",
    "prompt_tok_per_sec",
    "eval_ms",
    "eval_tok_per_sec",
    "total_llama_ms",
    "memory_host_mib",
    "memory_model_mib",
    "memory_kv_context_mib",
    "memory_compute_mib",
    "memory_cpu_repack_mib",
    "prompt_sha256",
    "shared_context_body_sha256",
    "config_sha256",
    "model_sha256",
    "runtime_rope_verified",
    "errors",
]


def verify_inputs_and_build_offset_index(cfg_sha: str, model_sha: str) -> tuple[list[tuple[int, str, str, int]], int]:
    """Verify frozen config/model/dataset hashes and return byte-offset index for all 6,300 prompts."""
    frozen_disk = json.loads(FROZEN_CFG_JSON.read_text(encoding="utf-8"))
    if frozen_disk.get("config_sha256") != cfg_sha:
        raise RuntimeError(f"Frozen config SHA mismatch: {frozen_disk.get('config_sha256')} != {cfg_sha}")

    hashes = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    if hashes["model_gguf_sha256"] != model_sha:
        raise RuntimeError("Model SHA-256 mismatch vs final_test_hashes.json")
    if hashes.get("inference_config_v2_internal_sha256") != cfg_sha:
        raise RuntimeError("Config SHA-256 mismatch vs final_test_hashes.json")

    for rel in (
        "data/generated/final_test_6300/final_test_prompts_6300.jsonl",
        "data/generated/final_test_6300/final_test_manifest_6300.csv",
        "data/generated/final_test_6300/final_test_paired_parity_2700.csv",
    ):
        meta = hashes["generated_outputs"][rel]
        p = ROOT / rel
        if rsi.sha256_file(p) != meta["sha256"] or p.stat().st_size != meta["bytes"]:
            raise RuntimeError(f"Generated prompt integrity verification failed: {rel}")

    manifest_df = pd.read_csv(MANIFEST_6300_CSV).sort_values("schedule_index").reset_index(drop=True)
    assert len(manifest_df) == 6300

    # Index byte offsets of final_test_prompts_6300.jsonl without retaining prompt strings in memory
    offset_index = []
    with PROMPTS_JSONL.open("rb") as f:
        while True:
            off = f.tell()
            raw_ln = f.readline()
            if not raw_ln:
                break
            if not raw_ln.strip():
                continue
            obj = json.loads(raw_ln.decode("utf-8"))
            offset_index.append((int(obj["schedule_index"]), obj["run_id"], obj["prompt_sha256"], off))

    assert len(offset_index) == 6300
    offset_index.sort(key=lambda t: t[0])

    for i, ((s_idx, rid, psha, _), (_, mr)) in enumerate(zip(offset_index, manifest_df.iterrows()), start=1):
        assert s_idx == i == int(mr["schedule_index"])
        assert rid == str(mr["run_id"])
        assert psha == str(mr["prompt_sha256"])

    return offset_index, int(hashes["distractor_order_seed"])


def check_no_active_runners() -> None:
    """Abort if another llama-completion.exe (Windows) or final_test runner (WSL) is active."""
    try:
        proc = subprocess.run(
            ["/mnt/c/Windows/System32/tasklist.exe", "/FI", "IMAGENAME eq llama-completion.exe"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if "llama-completion.exe" in proc.stdout:
            raise RuntimeError(f"Active llama-completion.exe process detected:\n{proc.stdout}")
    except FileNotFoundError:
        pass

    my_pid = str(os.getpid())
    ps_proc = subprocess.run(["pgrep", "-af", "run_final_test_6300.py"], capture_output=True, text=True)
    others = [
        ln for ln in ps_proc.stdout.splitlines()
        if ln.strip() and not ln.startswith(my_pid + " ")
    ]
    if others:
        raise RuntimeError(f"Other run_final_test_6300.py process detected:\n" + "\n".join(others))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true", help="Required flag to launch 6,300-run final inference.")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.confirm:
        raise SystemExit("Refusing to execute final inference without --confirm.")

    resolved_model, win_model, model_sha = rsi.resolve_and_verify_model()
    _, cfg_sha = rsi.build_frozen_config(resolved_model, win_model, model_sha)
    offset_index, sched_seed = verify_inputs_and_build_offset_index(cfg_sha, model_sha)

    if args.limit is not None:
        offset_index = offset_index[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    lock_fp = (out_dir / ".runner.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e:
        raise SystemExit(f"Another final_test_6300 runner holds {out_dir / '.runner.lock'}") from e
    lock_fp.write(f"pid={os.getpid()} started_utc={datetime.now(timezone.utc).isoformat()}\n")
    lock_fp.flush()

    check_no_active_runners()

    raw_jsonl = out_dir / "raw_generations.jsonl"
    manifest_csv = out_dir / "runs_manifest.csv"
    sched_csv = out_dir / "execution_schedule.csv"
    sched_meta = out_dir / "execution_schedule_meta.json"
    dup_err_jsonl = out_dir / "resume_duplicate_or_error_audit.jsonl"

    # Non-destructive resume scan: preserve raw_generations.jsonl strictly append-only
    done_ids = set()
    existing_ok_rows = []
    if raw_jsonl.exists():
        with raw_jsonl.open("r", encoding="utf-8") as rf:
            for ln_no, ln in enumerate(rf, start=1):
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                rid = obj.get("run_id") or obj.get("experiment_id")
                if obj.get("errors"):
                    with dup_err_jsonl.open("a", encoding="utf-8") as df:
                        df.write(json.dumps({"line": ln_no, "reason": "historical_error", "record": obj}, ensure_ascii=False) + "\n")
                    continue
                if rid in done_ids:
                    with dup_err_jsonl.open("a", encoding="utf-8") as df:
                        df.write(json.dumps({"line": ln_no, "reason": "duplicate_run_id", "record": obj}, ensure_ascii=False) + "\n")
                    continue
                done_ids.add(rid)
                existing_ok_rows.append(obj)

    # Write/verify immutable execution schedule
    m_spec = pd.read_csv(MANIFEST_6300_CSV).sort_values("schedule_index").reset_index(drop=True)
    if args.limit is not None:
        m_spec = m_spec.iloc[: args.limit].copy()
    sched_cols = [
        "schedule_index", "run_id", "shared_context_id", "variant", "evidence_group_id",
        "group_hash16", "question_id", "language_code", "seq_len", "rope_config",
        "rope_regime", "requested_position_pct", "llama_actual_position_pct",
        "llama_cpp_prompt_tokens", "prompt_sha256", "shared_context_body_sha256",
    ]
    sched_df = m_spec[sched_cols]
    sched_sha = rsi.sha256_text(sched_df.to_csv(index=False))
    if not sched_csv.exists():
        sched_df.to_csv(sched_csv, index=False)
        sched_meta.write_text(
            json.dumps({
                "experiment": "final_test_6300_c7_g30_10lang",
                "execution_order_seed": sched_seed,
                "total_planned": len(sched_df),
                "schedule_sha256": sched_sha,
                "config_sha256": cfg_sha,
                "model_sha256": model_sha,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
    else:
        existing_meta = json.loads(sched_meta.read_text(encoding="utf-8"))
        if existing_meta.get("schedule_sha256") != sched_sha:
            raise RuntimeError(f"Execution schedule mismatch on resume vs {sched_meta}")

    # Synchronize append-only runs_manifest.csv from existing valid raw rows on startup/resume
    with manifest_csv.open("w", newline="", encoding="utf-8") as mf_init:
        w_init = csv.DictWriter(mf_init, fieldnames=CSV_FIELDNAMES)
        w_init.writeheader()
        for r in existing_ok_rows:
            w_init.writerow({
                k: (json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else r.get(k, ""))
                for k in CSV_FIELDNAMES
            })

    print(
        f"FINAL_TEST_6300_START | planned={len(offset_index)} | already_done={len(done_ids)} | "
        f"cfg_sha={cfg_sha[:12]} | model_sha={model_sha[:12]} | out={out_dir}",
        flush=True,
    )

    win_tmp_wsl = out_dir / "_tmp_prompts"
    win_tmp_wsl.mkdir(parents=True, exist_ok=True)
    completed_count = len(done_ids)

    with PROMPTS_JSONL.open("rb") as pf, raw_jsonl.open("a", encoding="utf-8") as jf, manifest_csv.open("a", newline="", encoding="utf-8") as cf:
        cw = csv.DictWriter(cf, fieldnames=CSV_FIELDNAMES)

        for s_idx, rid, expected_psha, byte_off in offset_index:
            if rid in done_ids:
                continue

            pf.seek(byte_off)
            rec = json.loads(pf.readline().decode("utf-8"))
            assert rec["run_id"] == rid and int(rec["schedule_index"]) == s_idx
            assert rsi.sha256_text(rec["prompt"]) == expected_psha == rec["prompt_sha256"]

            rope_name = rec["rope_config"]
            rope_cfg = rsi.ROPE_CONFIGS[rope_name]
            ctx_len = int(rec["configured_context_allocation"])

            prompt_tmp = win_tmp_wsl / f"{rid}.txt"
            prompt_tmp.write_text(rec["prompt"], encoding="utf-8")
            win_prompt = rsi.wsl_to_win_path(prompt_tmp)

            cmd = rsi.build_cli_command(win_model, win_prompt, ctx_len, rope_cfg)
            retry_count = 0
            prior_attempt_errors = []
            stdout_raw = ""
            stderr_raw = ""
            rt = {}
            errors = []
            wall_sec = 0.0
            gen_tokens = None

            for attempt in (1, 2, 3):
                t0 = time.time()
                proc = subprocess.run(cmd, capture_output=True)
                wall_sec = round(time.time() - t0, 3)

                stdout_raw = proc.stdout.decode("utf-8", errors="replace")
                stderr_raw = proc.stderr.decode("utf-8", errors="replace")
                rt = rsi.parse_runtime_stderr(stderr_raw)
                errors = []

                if proc.returncode != 0:
                    errors.append(f"returncode={proc.returncode}")
                if rt["n_ctx"] != ctx_len or rt["n_ctx_seq"] != ctx_len:
                    errors.append(f"ctx_mismatch(n_ctx={rt['n_ctx']}, n_ctx_seq={rt['n_ctx_seq']}, expected={ctx_len})")
                if rt["kv_cache_cells"] != ctx_len:
                    errors.append(f"kv_cells_mismatch({rt['kv_cache_cells']} != {ctx_len})")
                if rt["freq_base"] != rope_cfg["expected_runtime_freq_base"]:
                    errors.append(f"freq_base_mismatch({rt['freq_base']} != {rope_cfg['expected_runtime_freq_base']})")
                if rt["freq_scale"] != rope_cfg["expected_runtime_freq_scale"]:
                    errors.append(f"freq_scale_mismatch({rt['freq_scale']} != {rope_cfg['expected_runtime_freq_scale']})")
                if rope_name == "yarn_scale2" and not rt["rope_warning_05"]:
                    errors.append("missing_yarn_0.5_runtime_warning")
                if rope_name == "native" and rt["rope_warning_05"]:
                    errors.append("unexpected_rope_scaling_warning_in_native_mode")
                if rt["prompt_eval_tokens"] != int(rec["llama_cpp_prompt_tokens"]):
                    errors.append(
                        f"input_tokens_mismatch(runtime={rt['prompt_eval_tokens']} != manifest={rec['llama_cpp_prompt_tokens']})"
                    )
                if rt["prompt_eval_tokens"] is not None and (
                    rt["prompt_eval_tokens"] + rsi.GENERATION_CONFIG["generation_reserve_tokens"]
                ) > ctx_len:
                    errors.append("context_reserve_overflow")

                gen_tokens = None
                if rt["samplers_tokens"] is not None and rt["prompt_eval_tokens"] is not None:
                    gen_tokens = rt["samplers_tokens"] - rt["prompt_eval_tokens"]
                elif rt["eval_runs"] is not None:
                    gen_tokens = rt["eval_runs"] + 1
                if gen_tokens is None or gen_tokens < 0 or gen_tokens > rsi.GENERATION_CONFIG["n_predict"]:
                    errors.append(f"invalid_generated_token_count({gen_tokens})")

                if not errors or attempt == 3:
                    (logs_dir / f"{rid}.stderr.log").write_text(stderr_raw, encoding="utf-8")
                    break
                retry_count += 1
                prior_attempt_errors.append(f"attempt{attempt}: {'; '.join(errors)}")
                (logs_dir / f"{rid}.attempt{attempt}.stderr.log").write_text(stderr_raw, encoding="utf-8")
                time.sleep(10.0)

            try:
                prompt_tmp.unlink()
            except OSError:
                pass

            raw_clean = stdout_raw.replace("\r\n", "\n")
            if raw_clean.endswith("\n\n"):
                raw_clean = raw_clean[:-2]

            out_rec = {
                "run_id": rid,
                "experiment_id": rid,
                "shared_context_id": rec["shared_context_id"],
                "schedule_index": s_idx,
                "execution_order_seed": sched_seed,
                "variant": rec["variant"],
                "evidence_group_id": rec["evidence_group_id"],
                "group_hash16": rec["group_hash16"],
                "question_id": rec["question_id"],
                "language": rec["language"],
                "language_code": rec["language_code"],
                "is_evidence_exact_substring": bool(rec["is_evidence_exact_substring"]),
                "is_ambiguous_short_answer": bool(rec["is_ambiguous_short_answer"]),
                "evidence_position_requested_pct": int(rec["requested_position_pct"]),
                "evidence_position_actual_pct": float(rec["llama_actual_position_pct"]),
                "configured_context_allocation": ctx_len,
                "generation_reserve_tokens": rsi.GENERATION_CONFIG["generation_reserve_tokens"],
                "input_token_count": rt["prompt_eval_tokens"],
                "expected_llama_cpp_prompt_tokens": int(rec["llama_cpp_prompt_tokens"]),
                "generated_token_count": gen_tokens,
                "rope_config": rope_name,
                "rope_regime": rec["rope_regime"],
                "rope_parameters": rope_cfg,
                "runtime_rope_verified": {
                    "n_ctx": rt["n_ctx"],
                    "n_ctx_seq": rt["n_ctx_seq"],
                    "kv_cache_cells": rt["kv_cache_cells"],
                    "kv_cache_mib": rt["kv_cache_mib"],
                    "freq_base": rt["freq_base"],
                    "freq_scale": rt["freq_scale"],
                    "rope_warning_05": rt["rope_warning_05"],
                    "training_ctx_overflow_warning": "possible training context overflow" in stderr_raw,
                },
                "raw_model_answer": raw_clean,
                "raw_stdout_verbatim": stdout_raw,
                "retry_count": retry_count,
                "prior_attempt_errors": prior_attempt_errors,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "runtime_wall_sec": wall_sec,
                "load_ms": rt["load_ms"],
                "prompt_eval_ms": rt["prompt_eval_ms"],
                "prompt_tok_per_sec": rt["prompt_tok_per_sec"],
                "eval_ms": rt["eval_ms"],
                "eval_tok_per_sec": rt["eval_tok_per_sec"],
                "total_llama_ms": rt["total_llama_ms"],
                "memory_host_mib": rt["memory_host_mib"],
                "memory_model_mib": rt["memory_model_mib"],
                "memory_kv_context_mib": rt["memory_kv_context_mib"],
                "memory_compute_mib": rt["memory_compute_mib"],
                "memory_cpu_repack_mib": rt["memory_cpu_repack_mib"],
                "prompt_sha256": rec["prompt_sha256"],
                "shared_context_body_sha256": rec["shared_context_body_sha256"],
                "config_sha256": cfg_sha,
                "model_sha256": model_sha,
                "cli_command": " ".join(cmd),
                "errors": "; ".join(errors) if errors else "",
            }

            if errors:
                with (out_dir / "failed_attempts.jsonl").open("a", encoding="utf-8") as fj:
                    fj.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                print(f"[{s_idx}/{len(offset_index)}] {rid}: ERROR {out_rec['errors']}", flush=True)
                raise RuntimeError(f"Runtime verification failed for {rid}: {out_rec['errors']}")

            jf.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            jf.flush()
            os.fsync(jf.fileno())

            cw.writerow({
                k: (json.dumps(out_rec[k], ensure_ascii=False) if isinstance(out_rec.get(k), (dict, list)) else out_rec.get(k, ""))
                for k in CSV_FIELDNAMES
            })
            cf.flush()
            os.fsync(cf.fileno())

            done_ids.add(rid)
            completed_count += 1

            print(
                f"[{completed_count}/{len(offset_index)} | sched={s_idx}] {rid}: "
                f"in={rt['prompt_eval_tokens']}/{ctx_len} gen={gen_tokens} wall={wall_sec}s "
                f"pp={rt['prompt_tok_per_sec']}t/s tg={rt['eval_tok_per_sec']}t/s "
                f"ram={rt['memory_host_mib']}MiB retries={retry_count} err=OK",
                flush=True,
            )

    try:
        win_tmp_wsl.rmdir()
    except OSError:
        pass
    print(f"COMPLETED {completed_count} FINAL_TEST_6300 RUNS CLEANLY -> {raw_jsonl}", flush=True)


if __name__ == "__main__":
    main()
