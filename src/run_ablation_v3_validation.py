"""Frozen one-time inference runner for the 258-run ablation_v3 validation experiment.

Evaluates Variant B verbatim across the 86 eligible examples from the 8 reserved
XQuAD-IN development passage groups under 4096_native, 8192_native, and
16384_yarn_scale2 (258 runs total).

Reuses frozen GGUF model, generation settings, RoPE configs, CLI command builder,
stderr telemetry parser, and runtime assertions from src/run_sarvam_inference.py
without modifying ablation_v3, ablation_v2, Pilot-900, or accessing xquad_in_test.

Writes all outputs strictly to results/inference/ablation_v3_validation/.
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
VAL_DIR = ROOT / "results" / "inference" / "ablation_v3_validation"
PROMPTS_JSONL = VAL_DIR / "validation_prompts_258.jsonl"
MANIFEST_CSV = VAL_DIR / "validation_258_manifest.csv"
HASHES_JSON = VAL_DIR / "validation_config_hashes.json"
FROZEN_CFG_JSON = ROOT / "results" / "inference" / "frozen_inference_config_v2.json"


def verify_validation_inputs_and_hashes(cfg_sha: str, model_sha: str) -> tuple[list[dict], int]:
    """Verify frozen config, model, validation prompts, and manifest hashes before inference."""
    frozen_disk = json.loads(FROZEN_CFG_JSON.read_text(encoding="utf-8"))
    if frozen_disk.get("config_sha256") != cfg_sha:
        raise RuntimeError(f"Frozen config SHA mismatch: {frozen_disk.get('config_sha256')} != {cfg_sha}")

    hashes = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    if hashes["model"]["gguf_sha256"] != model_sha:
        raise RuntimeError("Model SHA-256 mismatch vs validation_config_hashes.json")
    if hashes.get("inference_config_v2_internal_sha256") != cfg_sha:
        raise RuntimeError("Config SHA-256 mismatch vs validation_config_hashes.json")
    if hashes.get("selected_variant") != "B":
        raise RuntimeError(f"Expected selected_variant=B, got {hashes.get('selected_variant')}")

    for rel, meta in hashes["files"].items():
        p = ROOT / rel
        if rsi.sha256_file(p) != meta["sha256"] or p.stat().st_size != meta["bytes"]:
            raise RuntimeError(f"Input integrity check failed for {rel}")

    prompts = [json.loads(ln) for ln in PROMPTS_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    manifest = list(csv.DictReader(MANIFEST_CSV.open(encoding="utf-8")))
    assert len(prompts) == 258 and len(manifest) == 258
    assert all(p["variant"] == "B" for p in prompts)

    prompts.sort(key=lambda r: int(r["schedule_index"]))
    for idx, (p, m) in enumerate(zip(prompts, manifest), start=1):
        assert int(p["schedule_index"]) == idx
        assert p["ablation_run_id"] == m["ablation_run_id"]
        assert p["prompt_sha256"] == m["prompt_sha256"]
        assert rsi.sha256_text(p["prompt"]) == p["prompt_sha256"]

    return prompts, int(hashes["execution_order_seed"])


def check_no_active_llama_windows() -> None:
    """Abort if an external llama-completion.exe process is active on the Windows host."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirm", action="store_true", help="Required flag to launch validation runs.")
    parser.add_argument("--out-dir", default=str(VAL_DIR))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.confirm:
        raise SystemExit("Refusing to execute inference without --confirm.")

    resolved_model, win_model, model_sha = rsi.resolve_and_verify_model()
    _, cfg_sha = rsi.build_frozen_config(resolved_model, win_model, model_sha)
    prompts, sched_seed = verify_validation_inputs_and_hashes(cfg_sha, model_sha)

    if args.limit is not None:
        prompts = prompts[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    lock_fp = (out_dir / ".runner.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as e:
        raise SystemExit(f"Another validation runner holds {out_dir / '.runner.lock'}") from e
    lock_fp.write(f"pid={os.getpid()} started_utc={datetime.now(timezone.utc).isoformat()}\n")
    lock_fp.flush()

    check_no_active_llama_windows()

    raw_jsonl = out_dir / "raw_generations.jsonl"
    manifest_csv = out_dir / "runs_manifest.csv"
    sched_csv = out_dir / "execution_schedule.csv"
    sched_meta = out_dir / "execution_schedule_meta.json"

    done_ids = set()
    existing_rows = []
    if raw_jsonl.exists():
        for ln in raw_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                eid = obj["ablation_run_id"]
                if not obj.get("errors") and eid not in done_ids:
                    done_ids.add(eid)
                    existing_rows.append(obj)

    sched_rows = [
        {
            "schedule_index": int(p["schedule_index"]),
            "ablation_run_id": p["ablation_run_id"],
            "shared_context_id": p["shared_context_id"],
            "variant": p["variant"],
            "passage_group_id": p["passage_group_id"],
            "passage_group_hash16": p["passage_group_hash16"],
            "is_all3_paired_qid": bool(p["is_all3_paired_qid"]),
            "is_ambiguous_short_answer": bool(p["is_ambiguous_short_answer"]),
            "rope_config": p["rope_config"],
            "rope_regime": p["rope_regime"],
            "language_code": p["language_code"],
            "question_id": p["question_id"],
            "seq_len": int(p["configured_context_allocation"]),
            "requested_position_pct": int(p["requested_position_pct"]),
            "prompt_sha256": p["prompt_sha256"],
            "shared_context_body_sha256": p["shared_context_body_sha256"],
        }
        for p in prompts
    ]
    sched_df = pd.DataFrame(sched_rows)
    sched_sha = rsi.sha256_text(sched_df.to_csv(index=False))
    if not sched_csv.exists():
        sched_df.to_csv(sched_csv, index=False)
        sched_meta.write_text(
            json.dumps(
                {
                    "experiment": "ablation_v3_validation_variant_B",
                    "execution_order_seed": sched_seed,
                    "total_planned": len(prompts),
                    "schedule_sha256": sched_sha,
                    "config_sha256": cfg_sha,
                    "model_sha256": model_sha,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    else:
        existing_meta = json.loads(sched_meta.read_text(encoding="utf-8"))
        if existing_meta.get("schedule_sha256") != sched_sha:
            raise RuntimeError(f"Execution schedule mismatch on resume vs {sched_meta}")

    print(
        f"ABLATION_V3_VAL_START | planned={len(prompts)} | already_done={len(done_ids)} | "
        f"cfg_sha={cfg_sha[:12]} | model_sha={model_sha[:12]} | out={out_dir}",
        flush=True,
    )

    win_tmp_wsl = out_dir / "_tmp_prompts"
    win_tmp_wsl.mkdir(parents=True, exist_ok=True)
    all_rows = list(existing_rows)

    for rec in prompts:
        exp_id = rec["ablation_run_id"]
        if exp_id in done_ids:
            continue

        s_idx = int(rec["schedule_index"])
        rope_name = rec["rope_config"]
        rope_cfg = rsi.ROPE_CONFIGS[rope_name]
        ctx_len = int(rec["configured_context_allocation"])

        assert rsi.sha256_text(rec["prompt"]) == rec["prompt_sha256"]
        prompt_tmp = win_tmp_wsl / f"{exp_id}.txt"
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
                (logs_dir / f"{exp_id}.stderr.log").write_text(stderr_raw, encoding="utf-8")
                break
            retry_count += 1
            prior_attempt_errors.append(f"attempt{attempt}: {'; '.join(errors)}")
            (logs_dir / f"{exp_id}.attempt{attempt}.stderr.log").write_text(stderr_raw, encoding="utf-8")
            time.sleep(10.0)

        try:
            prompt_tmp.unlink()
        except OSError:
            pass

        raw_clean = stdout_raw.replace("\r\n", "\n")
        if raw_clean.endswith("\n\n"):
            raw_clean = raw_clean[:-2]

        out_rec = {
            "ablation_run_id": exp_id,
            "experiment_id": exp_id,
            "shared_context_id": rec["shared_context_id"],
            "schedule_index": s_idx,
            "execution_order_seed": sched_seed,
            "variant": rec["variant"],
            "passage_group_id": rec["passage_group_id"],
            "passage_group_hash16": rec["passage_group_hash16"],
            "is_all3_paired_qid": bool(rec["is_all3_paired_qid"]),
            "is_ambiguous_short_answer": bool(rec["is_ambiguous_short_answer"]),
            "retry_count": retry_count,
            "prior_attempt_errors": prior_attempt_errors,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "track": rec["track"],
            "question_id": rec["question_id"],
            "language": rec["language"],
            "language_code": rec["language_code"],
            "evidence_passage_id": rec["evidence_passage_id"],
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
            print(
                f"[{s_idx}/{len(prompts)}] {exp_id}: ERROR {out_rec['errors']}",
                flush=True,
            )
            raise RuntimeError(f"Runtime verification failed for {exp_id}: {out_rec['errors']}")

        with raw_jsonl.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
        done_ids.add(exp_id)
        all_rows.append(out_rec)

        csv_rows = [
            {
                k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                for k, v in r.items()
                if k != "raw_stdout_verbatim"
            }
            for r in all_rows
        ]
        tmp_csv = manifest_csv.with_suffix(".csv.tmp")
        pd.DataFrame(csv_rows).to_csv(tmp_csv, index=False)
        os.replace(tmp_csv, manifest_csv)

        print(
            f"[{len(all_rows)}/{len(prompts)} | sched={s_idx}] {exp_id}: "
            f"in={rt['prompt_eval_tokens']}/{ctx_len} gen={gen_tokens} wall={wall_sec}s "
            f"pp={rt['prompt_tok_per_sec']}t/s tg={rt['eval_tok_per_sec']}t/s "
            f"ram={rt['memory_host_mib']}MiB retries={retry_count} err=OK",
            flush=True,
        )

    try:
        win_tmp_wsl.rmdir()
    except OSError:
        pass
    print(f"COMPLETED {len(all_rows)} VALIDATION RUNS CLEANLY -> {raw_jsonl}", flush=True)


if __name__ == "__main__":
    main()
