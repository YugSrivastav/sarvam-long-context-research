"""Verify all ablation_v3 invariants and write ablation_config_hashes_v3.json.

Confirms:
  1. Frozen ablation_v2, pilot_900, and answer_extraction files remain untouched.
  2. Exactly 270 prompts across 90 shared Track B contexts (bn, hi, ta x 10 QIDs x 4K/8K/16K).
  3. Variants A & B match ablation_v2 headers/footers byte-for-byte; Variant C matches v3 spec.
  4. Byte-identical shared_context_body_sha256, evidence passage, distractor IDs/order, question,
     and evidence position across A, B, and C for every single triple.
  5. Zero repeated distractors, zero contaminated distractors, zero budget violations (<= seq_len - 64),
     zero BOS violations (BOS=1 once per prompt), and zero inference outputs executed.
"""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_ablation_prompts_v2 as b2  # noqa: E402
import build_ablation_prompts_v3 as b3  # noqa: E402
import generate_long_context_datasets as gld  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
V3_DIR = ROOT / "results" / "ablation_v3"
PROMPTS_JSONL = V3_DIR / "prompt_variants_v3.jsonl"
MANIFEST_CSV = V3_DIR / "ablation_270_manifest_v3.csv"
BUDGET_CSV = V3_DIR / "token_budget_comparison_v3.csv"
HASHES_V3_JSON = V3_DIR / "ablation_config_hashes_v3.json"
XQUAD_DEV_DIR = ROOT / "data" / "raw" / "xquad_in"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    assert not (ROOT / "results" / "inference" / "ablation_v2").exists()
    assert not (ROOT / "results" / "inference" / "ablation_v3").exists()

    # 1. Verify frozen ablation_v2 hashes remain byte-for-byte intact
    v2_hashes = json.loads((ROOT / "results" / "ablation_v2" / "ablation_config_hashes.json").read_text(encoding="utf-8"))
    for sec in ("frozen_baselines_and_scripts", "ablation_v2_deliverables"):
        for rel, meta in v2_hashes[sec].items():
            p = ROOT / rel
            assert sha256_file(p) == meta["sha256"] and p.stat().st_size == meta["bytes"], f"v2 mutated: {rel}"

    # 2. Audit all 270 prompts & 90 budget rows in v3
    prompts = [json.loads(line) for line in PROMPTS_JSONL.open(encoding="utf-8")]
    manifest = list(csv.DictReader(MANIFEST_CSV.open(encoding="utf-8")))
    budget = list(csv.DictReader(BUDGET_CSV.open(encoding="utf-8")))
    assert len(prompts) == 270 and len(manifest) == 270 and len(budget) == 90

    dev_by_lq = {}
    for lc in ("bn", "hi", "ta"):
        exs = json.loads((XQUAD_DEV_DIR / f"xquad_{lc}_dev.json").read_text(encoding="utf-8"))["examples"]
        for ex in exs:
            dev_by_lq[(lc, str(ex["id"]))] = {
                "question": gld.norm_nfc(ex["question"]),
                "answer": gld.norm_nfc(ex["answers"][0]["text"]),
                "context": gld.norm_nfc(ex["context"]),
            }

    by_shared = defaultdict(dict)
    contaminated_hits = 0
    repeated_doc_hits = 0
    ev_not_once_hits = 0
    budget_violations = 0
    bos_violations = 0

    for p, m in zip(prompts, manifest):
        assert p["ablation_run_id"] == m["ablation_run_id"]
        assert p["prompt_sha256"] == m["prompt_sha256"]
        assert p["shared_context_body_sha256"] == m["shared_context_body_sha256"]

        lc, qid, var, q = p["language_code"], p["question_id"], p["variant"], p["question"]
        assert q == dev_by_lq[(lc, qid)]["question"]
        assert p["gold_answer"] == dev_by_lq[(lc, qid)]["answer"]

        # Verify A & B exactly match v2, C matches v3
        if var in ("A", "B"):
            expected_header = b2.VARIANT_SPECS[lc][var]["header"]
            expected_footer = b2.VARIANT_SPECS[lc][var]["footer_fn"](q)
        else:
            expected_header = b3.VARIANT_SPECS_V3[lc]["C"]["header"]
            expected_footer = b3.VARIANT_SPECS_V3[lc]["C"]["footer_fn"](q)

        assert p["prompt"].startswith(expected_header)
        assert p["prompt"].endswith(expected_footer)
        body = p["prompt"][len(expected_header) : len(p["prompt"]) - len(expected_footer)]
        assert gld.sha256_text(body) == p["shared_context_body_sha256"]

        chunks = body.split("\n\n[Document ")
        doc_ids = []
        ev_matches = 0
        for idx, ch in enumerate(chunks):
            raw = ch if idx == 0 else "[Document " + ch
            nl = raw.index("\n")
            did = raw[:nl].removeprefix("[Document ").removesuffix("]")
            txt = raw[nl + 1 :]
            doc_ids.append(did)
            if did == p["evidence_passage_id"]:
                ev_matches += 1
                assert txt == dev_by_lq[(lc, qid)]["context"]
            elif gld.boundary_contains(txt, p["gold_answer"]):
                contaminated_hits += 1

        if ev_matches != 1 or p["evidence_passage_id"] in p["distractor_doc_ids"]:
            ev_not_once_hits += 1
        if len(doc_ids) != len(set(doc_ids)):
            repeated_doc_hits += 1
        if int(p["llama_cpp_prompt_tokens"]) > int(p["configured_context_allocation"]) - 64:
            budget_violations += 1
        if int(p["llama_cpp_bos_token_id"]) != 1 or int(p["llama_cpp_bos_count"]) != 1:
            bos_violations += 1

        by_shared[p["shared_context_id"]][var] = {
            "body_sha": p["shared_context_body_sha256"],
            "ev_pid": p["evidence_passage_id"],
            "distractors": tuple(p["distractor_doc_ids"]),
            "pos_pct": float(p["llama_actual_position_pct"]),
            "tokens": int(p["llama_cpp_prompt_tokens"]),
            "q": q,
        }

    assert len(by_shared) == 90
    for scid, vmap in by_shared.items():
        assert set(vmap.keys()) == {"A", "B", "C"}
        assert vmap["A"]["body_sha"] == vmap["B"]["body_sha"] == vmap["C"]["body_sha"]
        assert vmap["A"]["ev_pid"] == vmap["B"]["ev_pid"] == vmap["C"]["ev_pid"]
        assert vmap["A"]["distractors"] == vmap["B"]["distractors"] == vmap["C"]["distractors"]
        assert vmap["A"]["pos_pct"] == vmap["B"]["pos_pct"] == vmap["C"]["pos_pct"]
        assert vmap["A"]["q"] == vmap["B"]["q"] == vmap["C"]["q"]

    assert contaminated_hits == 0 and repeated_doc_hits == 0 and ev_not_once_hits == 0
    assert budget_violations == 0 and bos_violations == 0

    # Aggregate budget stats
    lang_stats = {}
    for lc in ("bn", "hi", "ta"):
        sub = [r for r in budget if r["language_code"] == lc]
        dB = [int(r["delta_B_minus_A"]) for r in sub]
        dC = [int(r["delta_C_minus_A"]) for r in sub]
        dCB = [int(r["delta_C_minus_B"]) for r in sub]
        hr = [int(r["min_headroom_to_target"]) for r in sub]
        lang_stats[lc] = {
            "n_contexts": len(sub),
            "B_minus_A_min_max": [min(dB), max(dB)],
            "C_minus_A_min_max": [min(dC), max(dC)],
            "C_minus_B_min_max": [min(dCB), max(dCB)],
            "headroom_min_max": [min(hr), max(hr)],
        }
    seq_stats = {}
    for sl in ("4096", "8192", "16384"):
        sub = [r for r in budget if r["seq_len"] == sl]
        pos_a = [float(r["pos_pct_A"]) for r in sub]
        seq_stats[sl] = {
            "tokens_A_mean": round(sum(int(r["tokens_A"]) for r in sub) / len(sub), 2),
            "tokens_B_mean": round(sum(int(r["tokens_B"]) for r in sub) / len(sub), 2),
            "tokens_C_mean": round(sum(int(r["tokens_C"]) for r in sub) / len(sub), 2),
            "pos_pct_min_mean_max": [min(pos_a), round(sum(pos_a) / len(pos_a), 2), max(pos_a)],
        }

    # 3. Write ablation_config_hashes_v3.json covering all v3 deliverables + frozen config
    frozen_cfg = json.loads((ROOT / "results" / "inference" / "frozen_inference_config_v2.json").read_text(encoding="utf-8"))
    v3_files = sorted(
        f"results/ablation_v3/{p.name}"
        for p in V3_DIR.iterdir()
        if p.is_file() and p.name != HASHES_V3_JSON.name
    )
    scripts = [
        "src/answer_extraction_v2.py",
        "src/build_ablation_prompts_v2.py",
        "src/build_ablation_prompts_v3.py",
        "src/verify_ablation_preflight_v3.py",
        "results/ablation_v2/extraction_protocol_v2.md",
        "results/ablation_v2/evaluation_criteria_v2.md",
        "results/inference/frozen_inference_config_v2.json",
    ]
    hashes_payload = {
        "schema_version": "sarvam1_ablation_v3_hashes",
        "supersedes": "results/ablation_v2/prompt_variants_v2.jsonl (preserved untouched)",
        "model": {
            "hf_repo": frozen_cfg["model"]["hf_repo"],
            "filename": frozen_cfg["model"]["filename"],
            "gguf_sha256": frozen_cfg["model"]["sha256"],
            "size_bytes": frozen_cfg["model"]["size_bytes"],
        },
        "inference_config_v2_internal_sha256": frozen_cfg.get("config_sha256", ""),
        "ablation_v3_summary": {
            "total_prompts": 270,
            "shared_context_triples": 90,
            "contaminated_distractor_occurrences": contaminated_hits,
            "repeated_doc_occurrences": repeated_doc_hits,
            "budget_violations": budget_violations,
            "bos_violations": bos_violations,
            "lang_budget_stats": lang_stats,
            "seq_budget_stats": seq_stats,
            "ablation_v2_untouched_verified": True,
        },
        "scripts_and_frozen_specs": {
            rel: {"sha256": sha256_file(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
            for rel in scripts
        },
        "ablation_v3_deliverables": {
            rel: {"sha256": sha256_file(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
            for rel in v3_files
        },
    }
    HASHES_V3_JSON.write_text(json.dumps(hashes_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(hashes_payload["ablation_v3_summary"], indent=2, ensure_ascii=False))
    print(f"HASHES_V3_WRITTEN={HASHES_V3_JSON} ({len(v3_files)} v3 deliverables)")


if __name__ == "__main__":
    main()
