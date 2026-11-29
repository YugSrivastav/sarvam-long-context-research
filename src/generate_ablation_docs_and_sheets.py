"""Generate Task 6 blinded manual-review sheet and Task 7 configuration hashes.

Reads:
  - results/analysis/prompt_diagnostic_audit/english_output_all_259_classified.csv
  - results/analysis/pilot_900/per_run_scoring.csv
  - data/raw/xquad_in/xquad_{bn,hi,ta}_dev.json
  - results/inference/frozen_inference_config_v2.json
  - results/ablation_v2/*

Writes (under results/ablation_v2/):
  - english_blinded_manual_review_187.csv (blinded to diagnostic label & RoPE/seq_len)
  - english_blinded_manual_review_key.csv (unblinding lookup table kept separately)
  - ablation_config_hashes.json (exact SHA-256 + byte inventory of all v2 deliverables & frozen baselines)
"""

import csv
import hashlib
import json
import random
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "results" / "ablation_v2"
CLASS_259_CSV = ROOT / "results" / "analysis" / "prompt_diagnostic_audit" / "english_output_all_259_classified.csv"
XQUAD_DEV_DIR = ROOT / "data" / "raw" / "xquad_in"

BLINDED_CSV = OUT_DIR / "english_blinded_manual_review_187.csv"
KEY_CSV = OUT_DIR / "english_blinded_manual_review_key.csv"
HASHES_JSON = OUT_DIR / "ablation_config_hashes.json"

BLIND_SEED = 20261127


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_nfc(t: str) -> str:
    return unicodedata.normalize("NFC", " ".join(str(t).split()))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load full evidence passage & question texts for bn, hi, ta dev
    ev_full = {}
    for lc in ("bn", "hi", "ta"):
        exs = json.loads((XQUAD_DEV_DIR / f"xquad_{lc}_dev.json").read_text(encoding="utf-8"))["examples"]
        for ex in exs:
            ev_full[(lc, str(ex["id"]))] = {
                "question_text": norm_nfc(ex["question"]),
                "evidence_passage_full": norm_nfc(ex["context"]),
            }

    # Filter the exact 76 plausible English translations + 111 relevant-but-incomplete = 187 rows
    rows_259 = list(csv.DictReader(CLASS_259_CSV.open(encoding="utf-8")))
    target_cats = {
        "Plausible English translation of the expected answer",
        "Relevant but incomplete English answer",
    }
    subset_187 = [r for r in rows_259 if r["diagnostic_category"] in target_cats]
    assert len(subset_187) == 187, len(subset_187)

    # Deterministic shuffle for genuine blinding across conditions/lengths/categories
    rng = random.Random(BLIND_SEED)
    indices = list(range(len(subset_187)))
    rng.shuffle(indices)

    blind_rows = []
    key_rows = []
    for idx_num, src_idx in enumerate(indices, start=1):
        r = subset_187[src_idx]
        blind_id = f"BLIND-{idx_num:03d}"
        meta = ev_full[(r["language_code"], r["question_id"])]
        blind_rows.append({
            "blind_review_id": blind_id,
            "language_code": r["language_code"],
            "question_id": r["question_id"],
            "evidence_passage_id": r["evidence_passage_id"],
            "question_text": meta["question_text"],
            "evidence_passage_full": meta["evidence_passage_full"],
            "gold_answer": r["gold_answer"],
            "model_extracted_answer": r["extracted_answer"],
            "raw_model_answer": r["raw_model_answer"],
            "human_bilingual_verdict": "",
            "human_answer_language_observed": "",
            "human_reviewer_id": "",
            "human_notes": "",
        })
        key_rows.append({
            "blind_review_id": blind_id,
            "experiment_id": r["experiment_id"],
            "prior_ai_diagnostic_category": r["diagnostic_category"],
            "script_profile": r["script_profile"],
            "condition": r["condition"],
            "rope_config": r["rope_config"],
            "seq_len": r["seq_len"],
            "req_pos": r["req_pos"],
            "is_evidence_exact_substring": r["is_evidence_exact_substring"],
        })

    with BLINDED_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(blind_rows[0].keys()))
        w.writeheader()
        w.writerows(blind_rows)

    with KEY_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(key_rows[0].keys()))
        w.writeheader()
        w.writerows(key_rows)

    # Record experimental configuration hashes across frozen inputs, scripts, and v2 deliverables
    frozen_cfg = json.loads((ROOT / "results" / "inference" / "frozen_inference_config_v2.json").read_text(encoding="utf-8"))
    tracked_paths = [
        "results/inference/frozen_inference_config_v2.json",
        "results/inference/answer_extraction_protocol_v1.md",
        "results/inference/pilot_900/raw_generations.jsonl",
        "src/answer_extraction.py",
        "src/answer_extraction_v2.py",
        "src/test_answer_extraction_v2.py",
        "src/score_extraction_v2_sensitivity.py",
        "src/build_ablation_prompts_v2.py",
        "metadata/pilot_10_questions_design.csv",
        "results/analysis/prompt_diagnostic_audit/dev_vs_validation_passage_groups.csv",
    ]
    ablation_files = sorted(
        f"results/ablation_v2/{p.name}"
        for p in OUT_DIR.iterdir()
        if p.is_file() and p.name != HASHES_JSON.name
    )

    payload = {
        "schema_version": "sarvam1_ablation_v2_hashes",
        "model": {
            "hf_repo": frozen_cfg["model"]["hf_repo"],
            "filename": frozen_cfg["model"]["filename"],
            "gguf_sha256": frozen_cfg["model"]["sha256"],
            "size_bytes": frozen_cfg["model"]["size_bytes"],
        },
        "inference_config_v2_internal_sha256": frozen_cfg.get("config_sha256", ""),
        "ablation_design": {
            "languages": ["bn", "hi", "ta"],
            "pilot_question_ids_count": 10,
            "conditions": ["4096_native", "8192_native", "16384_yarn_scale2"],
            "variants": ["A", "B", "C"],
            "requested_evidence_position_pct": 50,
            "distractor_source": "track_b_dakshina_train",
            "total_planned_runs": 270,
            "generation_reserve_tokens": 64,
            "temperature": 0.0,
            "blind_review_seed": BLIND_SEED,
        },
        "frozen_baselines_and_scripts": {
            rel: {"sha256": sha256_file(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
            for rel in tracked_paths
            if (ROOT / rel).exists()
        },
        "ablation_v2_deliverables": {
            rel: {"sha256": sha256_file(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
            for rel in ablation_files
        },
    }
    HASHES_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {BLINDED_CSV} ({len(blind_rows)} rows), {KEY_CSV}, and {HASHES_JSON} ({len(ablation_files)} hashed files)")


if __name__ == "__main__":
    main()
