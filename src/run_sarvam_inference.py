"""Frozen reproducible Sarvam-1 CPU inference runner (llama.cpp).

Supports:
  --mode smoke : 24 verified smoke-test runs (bn, hi, ta x 8 conditions)
  --mode full  : 720-run Track A + Track B matrix (requires --confirm-full)

Preserves all existing outputs (never overwrites completed runs), writes raw
generations separately from any scoring, and verifies runtime logs per run:
  - exact n_ctx / n_ctx_seq allocation (including 64-token generation reserve)
  - exact freq_base and freq_scale (native vs YaRN scale=2.0)
  - exact prompt_eval_tokens == llama_cpp_prompt_tokens
  - exact memory breakdown and throughput metrics
"""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

LLAMA_COMPLETION_BIN = "/mnt/c/llama-cpp/llama-completion.exe"
LLAMA_COMPLETION_WIN = r"C:\llama-cpp\llama-completion.exe"
LLAMA_CPP_VERSION = "10034 (505b1ed15)"
LLAMA_CPP_BUILD = "Clang 20.1.8 for Windows x86_64 (CPU-only)"

MODEL_REPO = "bartowski/sarvam-1-GGUF"
MODEL_FILENAME = "sarvam-1-Q4_K_M.gguf"
EXPECTED_MODEL_SHA256 = "608cf36dc3f79d608a6d4f7c41c81e663bd919c44ac2d61af4029a0c2322c937"
EXPECTED_MODEL_BYTES = 1547736928

TRACK_A_JSONL = Path("data/generated/pilot_tracks/track_a.jsonl")
TRACK_B_JSONL = Path("data/generated/pilot_tracks/track_b.jsonl")

SMOKE_QID = "5730b6592461fd1900a9cfcf"
SMOKE_POS = 50
SMOKE_LANGS = ("bn", "hi", "ta")

GENERATION_CONFIG = {
    "n_predict": 64,
    "generation_reserve_tokens": 64,
    "temperature": 0.0,
    "top_k": 0,
    "top_p": 1.0,
    "min_p": 0.0,
    "typical_p": 1.0,
    "repeat_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "dry_multiplier": 0.0,
    "xtc_probability": 0.0,
    "seed": 20261125,
    "stop_rules": ["EOG (</s> token id 2)", "n_predict=64"],
    "conversation_mode": False,
    "escape_sequences": False,
    "context_shift": False,
    "warmup": False,
    "offload_gpu_layers": 0,
    "fit": "off",
    "threads": 8,
    "threads_batch": 8,
    "batch_size": 2048,
    "ubatch_size": 512,
    "flash_attn": "auto",
}

ROPE_CONFIGS = {
    "native": {
        "name": "native",
        "method": "none",
        "rope_scaling": "none",
        "rope_scale": 1.0,
        "rope_freq_base": 10000.0,
        "rope_freq_scale": 1.0,
        "expected_runtime_freq_base": 10000.0,
        "expected_runtime_freq_scale": 1.0,
        "cli_args": ["--rope-scaling", "none"],
        "rationale": "Sarvam-1 native RoPE baseline (n_ctx_train=8192, theta=10000.0).",
    },
    "yarn_scale2": {
        "name": "yarn_scale2",
        "method": "yarn",
        "rope_scaling": "yarn",
        "rope_scale": 2.0,
        "yarn_orig_ctx": 8192,
        "yarn_ext_factor": 1.0,
        "yarn_attn_factor": 1.0,
        "yarn_beta_slow": 1.0,
        "yarn_beta_fast": 32.0,
        "expected_runtime_freq_base": 10000.0,
        "expected_runtime_freq_scale": 0.5,
        "cli_args": [
            "--rope-scaling", "yarn",
            "--rope-scale", "2.0",
            "--yarn-orig-ctx", "8192",
            "--yarn-ext-factor", "1.0",
            "--yarn-attn-factor", "1.0",
            "--yarn-beta-slow", "1.0",
            "--yarn-beta-fast", "32.0",
        ],
        "rationale": (
            "Fixed pre-registered YaRN context extension with s = 16384 / 8192 = 2.0 "
            "and standard Peng et al. (2023) parameters across 4K/8K/12K/16K Track B."
        ),
    },
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wsl_to_win_path(wsl_path: Path) -> str:
    s = str(wsl_path.resolve())
    if s.startswith("/mnt/") and len(s) > 6 and s[6] == "/":
        drive = s[5].upper()
        return f"{drive}:" + s[6:].replace("/", "\\")
    return r"\\wsl.localhost\Ubuntu" + s.replace("/", "\\")


def resolve_and_verify_model() -> tuple[Path, str, str]:
    symlink_p = Path(hf_hub_download(MODEL_REPO, filename=MODEL_FILENAME, local_files_only=True))
    resolved_p = symlink_p.resolve()
    actual_size = resolved_p.stat().st_size
    if actual_size != EXPECTED_MODEL_BYTES:
        raise RuntimeError(f"Model byte size mismatch: {actual_size} != {EXPECTED_MODEL_BYTES}")
    actual_sha = sha256_file(resolved_p)
    if actual_sha != EXPECTED_MODEL_SHA256:
        raise RuntimeError(f"Model SHA-256 mismatch: {actual_sha} != {EXPECTED_MODEL_SHA256}")
    return resolved_p, wsl_to_win_path(resolved_p), actual_sha


def build_frozen_config(resolved_model: Path, win_model: str, model_sha: str) -> tuple[dict, str]:
    cfg = {
        "schema_version": "sarvam1_inference_config_v2",
        "supersedes": "results/inference/frozen_inference_config.json (v1, 720-run matrix; preserved untouched)",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": {
            "hf_repo": MODEL_REPO,
            "filename": MODEL_FILENAME,
            "quantization": "Q4_K_M (general.file_type=15, Q4_K + Q6_K, 4.90 BPW, imatrix, 2.53B params)",
            "wsl_resolved_path": str(resolved_model),
            "windows_path": win_model,
            "size_bytes": EXPECTED_MODEL_BYTES,
            "sha256": model_sha,
            "native_context_length": 8192,
            "native_rope_freq_base": 10000.0,
            "tokenizer": {
                "type": "SPM",
                "vocab_size": 68096,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "add_bos_token": True,
                "add_eos_token": False,
                "add_space_prefix": True,
            },
        },
        "runtime": {
            "executable_wsl": LLAMA_COMPLETION_BIN,
            "executable_win": LLAMA_COMPLETION_WIN,
            "version": LLAMA_CPP_VERSION,
            "build": LLAMA_CPP_BUILD,
            "cpu_offload": "-ngl 0 -fit off (CPU-only build; 0 GPU devices available)",
            "hardware": {
                "cpu": "AMD Ryzen 7 6800HS with Radeon Graphics (8 cores / 16 logical threads)",
                "os": "Windows 11 Home Single Language + WSL2 Ubuntu (Python 3.12)",
                "total_ram_kib": 16003904,
            },
        },
        "context_allocations": [4096, 8192, 12288, 16384],
        "generation_settings": GENERATION_CONFIG,
        "rope_configurations": ROPE_CONFIGS,
        "rope_regimes": {
            "native_within_training_context": "Native RoPE (freq_scale=1.0) at <= 8,192 tokens.",
            "unscaled_rope_extrapolation_beyond_training_context": (
                "Native RoPE (freq_scale=1.0, unscaled) at 12,288 / 16,384 tokens beyond n_ctx_train=8,192."
            ),
            "yarn_scale2_scaled": "YaRN scale=2.0 (freq_scale=0.5, yarn_orig_ctx=8192) across 4K/8K/12K/16K.",
        },
        "matrix_counts": {
            "track_a_native_4k_8k": 180,
            "track_b_native_4k_8k_within_train_ctx": 180,
            "track_b_native_12k_16k_unscaled_extrapolation": 180,
            "track_b_native_total": 360,
            "track_b_scaled_4k_8k_12k_16k": 360,
            "by_context_allocation": {"4096": 270, "8192": 270, "12288": 180, "16384": 180},
            "total_full_runs": 900,
            "smoke_test_baseline_runs": 24,
            "smoke_test_extrapolation_runs": 6,
        },
    }
    cfg_for_hash = {k: v for k, v in cfg.items() if k != "created_utc"}
    cfg_sha = sha256_text(json.dumps(cfg_for_hash, sort_keys=True, ensure_ascii=False))
    cfg["config_sha256"] = cfg_sha
    return cfg, cfg_sha


def get_rope_regime(rope_name: str, ctx_len: int) -> str:
    if rope_name == "yarn_scale2":
        return "yarn_scale2_scaled"
    if ctx_len <= 8192:
        return "native_within_training_context"
    return "unscaled_rope_extrapolation_beyond_training_context"


def build_experiment_plan(mode: str, limit: int | None = None) -> list[dict]:
    a_recs = [json.loads(ln) for ln in TRACK_A_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    b_recs = [json.loads(ln) for ln in TRACK_B_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(a_recs) == 180 and len(b_recs) == 360

    plan = []
    if mode == "smoke":
        # Original 24 baseline smoke runs (preserved for reference)
        for rec in a_recs:
            if rec["language_code"] in SMOKE_LANGS and rec["question_id"] == SMOKE_QID and rec["requested_position_pct"] == SMOKE_POS:
                plan.append({"condition": "track_a_native", "rope_config": "native", "rope_regime": "native_within_training_context", "record": rec})
        for rec in b_recs:
            if (
                rec["language_code"] in SMOKE_LANGS
                and rec["question_id"] == SMOKE_QID
                and rec["requested_position_pct"] == SMOKE_POS
                and rec["configured_context_allocation"] in (4096, 8192)
            ):
                plan.append({"condition": "track_b_native", "rope_config": "native", "rope_regime": "native_within_training_context", "record": rec})
        for rec in b_recs:
            if rec["language_code"] in SMOKE_LANGS and rec["question_id"] == SMOKE_QID and rec["requested_position_pct"] == SMOKE_POS:
                plan.append({"condition": "track_b_scaled", "rope_config": "yarn_scale2", "rope_regime": "yarn_scale2_scaled", "record": rec})
        assert len(plan) == 24, f"Expected 24 smoke runs, got {len(plan)}"
    elif mode == "smoke_extrapolation":
        # 6 additional unscaled native RoPE extrapolation smoke runs (bn, hi, ta x 12K, 16K)
        for rec in b_recs:
            if (
                rec["language_code"] in SMOKE_LANGS
                and rec["question_id"] == SMOKE_QID
                and rec["requested_position_pct"] == SMOKE_POS
                and rec["configured_context_allocation"] in (12288, 16384)
            ):
                plan.append(
                    {
                        "condition": "track_b_native_extrapolation",
                        "rope_config": "native",
                        "rope_regime": "unscaled_rope_extrapolation_beyond_training_context",
                        "record": rec,
                    }
                )
        assert len(plan) == 6, f"Expected 6 extrapolation smoke runs, got {len(plan)}"
    else:
        # Full 900-run revised matrix (Track A native 180 + Track B native 360 + Track B YaRN 360)
        blocks: dict[tuple[str, int], list[dict]] = {}
        raw_items = []
        for rec in a_recs:
            raw_items.append(
                {
                    "condition": "track_a_native",
                    "rope_config": "native",
                    "rope_regime": "native_within_training_context",
                    "record": rec,
                }
            )
        for rec in b_recs:
            ctx = int(rec["configured_context_allocation"])
            cond = "track_b_native" if ctx <= 8192 else "track_b_native_extrapolation"
            raw_items.append(
                {
                    "condition": cond,
                    "rope_config": "native",
                    "rope_regime": get_rope_regime("native", ctx),
                    "record": rec,
                }
            )
        for rec in b_recs:
            raw_items.append(
                {
                    "condition": "track_b_scaled",
                    "rope_config": "yarn_scale2",
                    "rope_regime": "yarn_scale2_scaled",
                    "record": rec,
                }
            )
        assert len(raw_items) == 900, f"Expected 900 full runs, got {len(raw_items)}"

        # Deterministic stratified balanced schedule across (question_id, req_pos) blocks
        # Each 30-run block spans all 3 languages, all 4 context lengths, and all RoPE conditions.
        exec_seed = 20261125
        for it in raw_items:
            r = it["record"]
            blk_key = (str(r["question_id"]), int(r["requested_position_pct"]))
            blocks.setdefault(blk_key, []).append(it)
        sorted_keys = sorted(blocks.keys())
        rng_outer = random.Random(exec_seed)
        rng_outer.shuffle(sorted_keys)
        for b_idx, blk_key in enumerate(sorted_keys):
            blk = sorted(
                blocks[blk_key],
                key=lambda x: (
                    x["condition"],
                    x["record"]["language_code"],
                    int(x["record"]["configured_context_allocation"]),
                ),
            )
            random.Random(exec_seed + 1 + b_idx).shuffle(blk)
            for it in blk:
                it["schedule_block"] = b_idx + 1
                it["execution_order_seed"] = exec_seed
                plan.append(it)
        assert len(plan) == 900, f"Expected 900 full runs after scheduling, got {len(plan)}"

    # Verify paired Track B native/scaled identical prompt SHA-256 across all 360 overlapping prompts (4K..16K)
    if mode in ("full", "export_matrix"):
        by_pair = {}
        for item in plan:
            r = item["record"]
            if r["track"] == "track_b":
                by_pair[(r["prompt_id"], item["rope_config"])] = r["prompt_sha256"]
        for r in b_recs:
            pid = r["prompt_id"]
            assert by_pair[(pid, "native")] == by_pair[(pid, "yarn_scale2")], f"Unpaired prompt_sha256 for {pid}"

    if limit is not None:
        plan = plan[:limit]
    return plan


def parse_runtime_stderr(stderr_txt: str) -> dict:
    parsed = {}
    m_nctx = re.search(r"llama_context:\s+n_ctx\s+=\s+(\d+)", stderr_txt)
    m_nctx_seq = re.search(r"llama_context:\s+n_ctx_seq\s+=\s+(\d+)", stderr_txt)
    m_fbase = re.search(r"llama_context:\s+freq_base\s+=\s+([\d.]+)", stderr_txt)
    m_fscale = re.search(r"llama_context:\s+freq_scale\s+=\s+([\d.]+)", stderr_txt)
    m_kv = re.search(r"llama_kv_cache:\s+size\s+=\s+([\d.]+)\s+MiB\s+\(\s*(\d+)\s+cells", stderr_txt)
    m_samp = re.search(r"common_perf_print:\s+samplers time\s+=\s+[\d.]+\s+ms\s+/\s+(\d+)\s+tokens", stderr_txt)
    m_load = re.search(r"common_perf_print:\s+load time\s+=\s+([\d.]+)\s+ms", stderr_txt)
    m_pp = re.search(
        r"common_perf_print:\s+prompt eval time\s+=\s+([\d.]+)\s+ms\s+/\s+(\d+)\s+tokens\s+\(\s*[\d.]+\s+ms per token,\s+([\d.]+)\s+tokens per second\)",
        stderr_txt,
    )
    m_tg = re.search(
        r"common_perf_print:\s+eval time\s+=\s+([\d.]+)\s+ms\s+/\s+(\d+)\s+runs\s+\(\s*[\d.]+\s+ms per token,\s+([\d.]+)\s+tokens per second\)",
        stderr_txt,
    )
    m_tot = re.search(r"common_perf_print:\s+total time\s+=\s+([\d.]+)\s+ms\s+/\s+(\d+)\s+tokens", stderr_txt)
    m_mem = re.search(
        r"common_memory_breakdown_print:\s+\|\s+-\s+Host\s+\|\s+(\d+)\s+=\s+(\d+)\s+\+\s+(\d+)\s+\+\s+(\d+)",
        stderr_txt,
    )
    m_repack = re.search(r"common_memory_breakdown_print:\s+\|\s+-\s+CPU_REPACK\s+\|\s+(\d+)", stderr_txt)
    parsed["n_ctx"] = int(m_nctx.group(1)) if m_nctx else None
    parsed["n_ctx_seq"] = int(m_nctx_seq.group(1)) if m_nctx_seq else None
    parsed["freq_base"] = float(m_fbase.group(1)) if m_fbase else None
    parsed["freq_scale"] = float(m_fscale.group(1)) if m_fscale else None
    parsed["kv_cache_mib"] = float(m_kv.group(1)) if m_kv else None
    parsed["kv_cache_cells"] = int(m_kv.group(2)) if m_kv else None
    parsed["samplers_tokens"] = int(m_samp.group(1)) if m_samp else None
    parsed["load_ms"] = float(m_load.group(1)) if m_load else None
    parsed["prompt_eval_ms"] = float(m_pp.group(1)) if m_pp else None
    parsed["prompt_eval_tokens"] = int(m_pp.group(2)) if m_pp else None
    parsed["prompt_tok_per_sec"] = float(m_pp.group(3)) if m_pp else None
    parsed["eval_ms"] = float(m_tg.group(1)) if m_tg else None
    parsed["eval_runs"] = int(m_tg.group(2)) if m_tg else None
    parsed["eval_tok_per_sec"] = float(m_tg.group(3)) if m_tg else None
    parsed["total_llama_ms"] = float(m_tot.group(1)) if m_tot else None
    if m_mem:
        parsed["memory_host_mib"] = int(m_mem.group(1))
        parsed["memory_model_mib"] = int(m_mem.group(2))
        parsed["memory_kv_context_mib"] = int(m_mem.group(3))
        parsed["memory_compute_mib"] = int(m_mem.group(4))
    else:
        parsed["memory_host_mib"] = None
        parsed["memory_model_mib"] = None
        parsed["memory_kv_context_mib"] = None
        parsed["memory_compute_mib"] = None
    parsed["memory_cpu_repack_mib"] = int(m_repack.group(1)) if m_repack else None
    parsed["rope_warning_05"] = "warning: scaling RoPE frequency by 0.5." in stderr_txt
    return parsed


def build_cli_command(win_model: str, win_prompt_file: str, ctx_len: int, rope_cfg: dict) -> list[str]:
    g = GENERATION_CONFIG
    cmd = [
        LLAMA_COMPLETION_BIN,
        "-m", win_model,
        "-ngl", str(g["offload_gpu_layers"]),
        "-fit", g["fit"],
        "-t", str(g["threads"]),
        "-tb", str(g["threads_batch"]),
        "-c", str(ctx_len),
        "-n", str(g["n_predict"]),
        "-b", str(g["batch_size"]),
        "-ub", str(g["ubatch_size"]),
        "-fa", g["flash_attn"],
        "-no-cnv",
        "--no-display-prompt",
        "--simple-io",
        "--no-warmup",
        "--no-context-shift",
        "--no-escape",
        "-lv", "5",
        "--perf",
        "--temp", str(g["temperature"]),
        "--top-k", str(g["top_k"]),
        "--top-p", str(g["top_p"]),
        "--min-p", str(g["min_p"]),
        "--typical", str(g["typical_p"]),
        "--repeat-penalty", str(g["repeat_penalty"]),
        "--presence-penalty", str(g["presence_penalty"]),
        "--frequency-penalty", str(g["frequency_penalty"]),
        "--dry-multiplier", str(g["dry_multiplier"]),
        "--xtc-probability", str(g["xtc_probability"]),
        "--seed", str(g["seed"]),
        "-f", win_prompt_file,
    ] + rope_cfg["cli_args"]
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["smoke", "smoke_extrapolation", "full", "export_matrix"],
        default="smoke_extrapolation",
    )
    parser.add_argument("--confirm-full", action="store_true", help="Required flag to run full 900-run matrix")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap for quick diagnostic checks")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    if args.mode == "full" and not args.confirm_full:
        raise SystemExit("Refusing to launch 900 full runs without --confirm-full.")

    resolved_model, win_model, model_sha = resolve_and_verify_model()
    frozen_cfg, cfg_sha = build_frozen_config(resolved_model, win_model, model_sha)
    cfg_out = Path("results/inference/frozen_inference_config_v2.json")
    cfg_out.parent.mkdir(parents=True, exist_ok=True)
    if not cfg_out.exists():
        cfg_out.write_text(json.dumps(frozen_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        existing_cfg = json.loads(cfg_out.read_text(encoding="utf-8"))
        if existing_cfg.get("config_sha256") != cfg_sha:
            raise RuntimeError(f"Frozen config SHA mismatch vs existing {cfg_out}")

    plan = build_experiment_plan(args.mode, args.limit)
    if args.mode == "export_matrix":
        matrix_csv = Path("results/inference/pilot_900_matrix_manifest.csv")
        m_rows = []
        for idx, item in enumerate(plan, start=1):
            rec = item["record"]
            ctx_len = int(rec["configured_context_allocation"])
            rope_name = item["rope_config"]
            exp_id = f"{rec['track']}__{rope_name}__{rec['language_code']}__{rec['question_id']}__seq{ctx_len}__pos{rec['requested_position_pct']}"
            m_rows.append(
                {
                    "run_index": idx,
                    "experiment_id": exp_id,
                    "condition": item["condition"],
                    "track": rec["track"],
                    "prompt_id": rec["prompt_id"],
                    "question_id": rec["question_id"],
                    "language": rec["language"],
                    "language_code": rec["language_code"],
                    "evidence_passage_id": rec["evidence_passage_id"],
                    "evidence_position_requested_pct": rec["requested_position_pct"],
                    "evidence_position_actual_pct": rec["llama_actual_position_pct"],
                    "configured_context_allocation": ctx_len,
                    "generation_reserve_tokens": GENERATION_CONFIG["generation_reserve_tokens"],
                    "expected_llama_cpp_prompt_tokens": rec["llama_cpp_prompt_tokens"],
                    "rope_config": rope_name,
                    "rope_regime": item["rope_regime"],
                    "prompt_sha256": rec["prompt_sha256"],
                    "config_sha256": cfg_sha,
                    "model_sha256": model_sha,
                }
            )
        df_m = pd.DataFrame(m_rows)
        df_m.to_csv(matrix_csv, index=False)
        print(f"Exported {len(df_m)} runs -> {matrix_csv}")
        print(f"Frozen config v2 -> {cfg_out} (sha256={cfg_sha})")
        print(df_m.groupby(["condition", "rope_config", "rope_regime", "configured_context_allocation"]).size().to_string())
        return

    default_dirs = {
        "smoke": Path("results/inference/smoke_test"),
        "smoke_extrapolation": Path("results/inference/smoke_test_extrapolation_6"),
        "full": Path("results/inference/pilot_900"),
    }
    out_dir = Path(args.out_dir) if args.out_dir else default_dirs[args.mode]
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    raw_jsonl = out_dir / "raw_generations.jsonl"
    manifest_csv = out_dir / "runs_manifest.csv"

    # Exclusive lock so two runner instances never write concurrently to the same out_dir
    import fcntl
    lock_fp = (out_dir / ".runner.lock").open("w", encoding="utf-8")
    fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    done_ids = set()
    existing_rows = []
    if raw_jsonl.exists():
        for ln in raw_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if not obj.get("errors") and obj["experiment_id"] not in done_ids:
                    done_ids.add(obj["experiment_id"])
                    existing_rows.append(obj)

    print(f"Mode={args.mode} | Total planned={len(plan)} | Already completed={len(done_ids)} | Out={out_dir}", flush=True)

    # Save deterministic execution schedule (never overwrite existing schedule on resume; verify parity)
    sched_csv = out_dir / "execution_schedule.csv"
    sched_meta = out_dir / "execution_schedule_meta.json"
    sched_rows = []
    for s_idx, item in enumerate(plan, start=1):
        rec = item["record"]
        ctx_len = int(rec["configured_context_allocation"])
        rope_name = item["rope_config"]
        eid = f"{rec['track']}__{rope_name}__{rec['language_code']}__{rec['question_id']}__seq{ctx_len}__pos{rec['requested_position_pct']}"
        sched_rows.append(
            {
                "schedule_index": s_idx,
                "execution_order_seed": item.get("execution_order_seed", ""),
                "schedule_block": item.get("schedule_block", ""),
                "experiment_id": eid,
                "track": rec["track"],
                "condition": item["condition"],
                "rope_config": rope_name,
                "rope_regime": item["rope_regime"],
                "language_code": rec["language_code"],
                "question_id": rec["question_id"],
                "seq_len": ctx_len,
                "req_pos": rec["requested_position_pct"],
                "prompt_sha256": rec["prompt_sha256"],
            }
        )
    sched_df = pd.DataFrame(sched_rows)
    sched_sha = sha256_text(sched_df.to_csv(index=False))
    if not sched_csv.exists():
        sched_df.to_csv(sched_csv, index=False)
        sched_meta.write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "execution_order_seed": 20261125 if args.mode == "full" else None,
                    "total_planned": len(plan),
                    "schedule_sha256": sched_sha,
                    "config_sha256": cfg_sha,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    else:
        existing_meta = json.loads(sched_meta.read_text(encoding="utf-8"))
        if existing_meta.get("schedule_sha256") != sched_sha:
            raise RuntimeError(f"Execution schedule mismatch on resume vs {sched_meta}")

    # Create a Windows-accessible temporary directory for clean UTF-8 prompt files
    win_tmp_wsl = out_dir / "_tmp_prompts"
    win_tmp_wsl.mkdir(parents=True, exist_ok=True)

    all_rows = list(existing_rows)
    for idx, item in enumerate(plan, start=1):
        rec = item["record"]
        rope_name = item["rope_config"]
        rope_cfg = ROPE_CONFIGS[rope_name]
        ctx_len = int(rec["configured_context_allocation"])
        exp_id = f"{rec['track']}__{rope_name}__{rec['language_code']}__{rec['question_id']}__seq{ctx_len}__pos{rec['requested_position_pct']}"
        if exp_id in done_ids:
            continue

        assert sha256_text(rec["prompt"]) == rec["prompt_sha256"], f"Prompt SHA-256 mismatch for {rec['prompt_id']}"
        prompt_tmp = win_tmp_wsl / f"{exp_id}.txt"
        prompt_tmp.write_text(rec["prompt"], encoding="utf-8")
        win_prompt = wsl_to_win_path(prompt_tmp)

        cmd = build_cli_command(win_model, win_prompt, ctx_len, rope_cfg)
        retry_count = 0
        prior_attempt_errors = []
        for attempt in (1, 2, 3):
            t0 = time.time()
            proc = subprocess.run(cmd, capture_output=True)
            wall_sec = round(time.time() - t0, 3)

            stdout_raw = proc.stdout.decode("utf-8", errors="replace")
            stderr_raw = proc.stderr.decode("utf-8", errors="replace")
            rt = parse_runtime_stderr(stderr_raw)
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
            if rt["prompt_eval_tokens"] is not None and (rt["prompt_eval_tokens"] + GENERATION_CONFIG["generation_reserve_tokens"]) > ctx_len:
                errors.append("context_reserve_overflow")

            gen_tokens = None
            if rt["samplers_tokens"] is not None and rt["prompt_eval_tokens"] is not None:
                gen_tokens = rt["samplers_tokens"] - rt["prompt_eval_tokens"]
            elif rt["eval_runs"] is not None:
                gen_tokens = rt["eval_runs"] + 1
            if gen_tokens is None or gen_tokens < 0 or gen_tokens > GENERATION_CONFIG["n_predict"]:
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
            "experiment_id": exp_id,
            "schedule_index": idx,
            "execution_order_seed": item.get("execution_order_seed", ""),
            "retry_count": retry_count,
            "prior_attempt_errors": prior_attempt_errors,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "condition": item["condition"],
            "track": rec["track"],
            "prompt_id": rec["prompt_id"],
            "question_id": rec["question_id"],
            "language": rec["language"],
            "language_code": rec["language_code"],
            "evidence_passage_id": rec["evidence_passage_id"],
            "evidence_position_requested_pct": rec["requested_position_pct"],
            "evidence_position_actual_pct": rec["llama_actual_position_pct"],
            "configured_context_allocation": ctx_len,
            "generation_reserve_tokens": GENERATION_CONFIG["generation_reserve_tokens"],
            "input_token_count": rt["prompt_eval_tokens"],
            "expected_llama_cpp_prompt_tokens": rec["llama_cpp_prompt_tokens"],
            "generated_token_count": gen_tokens,
            "rope_config": rope_name,
            "rope_regime": item["rope_regime"],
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
            "config_sha256": cfg_sha,
            "model_sha256": model_sha,
            "cli_command": " ".join(cmd),
            "errors": "; ".join(errors) if errors else "",
        }
        if errors:
            failed_jsonl = out_dir / "failed_attempts.jsonl"
            with failed_jsonl.open("a", encoding="utf-8") as fj:
                fj.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
            print(
                f"[{idx}/{len(plan)}] {exp_id}: in={rt['prompt_eval_tokens']}/{ctx_len} "
                f"gen={gen_tokens} wall={wall_sec}s pp={rt['prompt_tok_per_sec']}t/s "
                f"tg={rt['eval_tok_per_sec']}t/s ram={rt['memory_host_mib']}MiB "
                f"retries={retry_count} err={out_rec['errors']}",
                flush=True,
            )
            raise RuntimeError(f"Runtime verification failed for {exp_id}: {out_rec['errors']}")

        with raw_jsonl.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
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
            f"[{idx}/{len(plan)}] {exp_id}: in={rt['prompt_eval_tokens']}/{ctx_len} "
            f"gen={gen_tokens} wall={wall_sec}s pp={rt['prompt_tok_per_sec']}t/s "
            f"tg={rt['eval_tok_per_sec']}t/s ram={rt['memory_host_mib']}MiB "
            f"retries={retry_count} err=OK",
            flush=True,
        )

    try:
        win_tmp_wsl.rmdir()
    except OSError:
        pass
    print(f"COMPLETED {len(all_rows)} RUNS CLEANLY -> {raw_jsonl}, {manifest_csv}", flush=True)


if __name__ == "__main__":
    main()
