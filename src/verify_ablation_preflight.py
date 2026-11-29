"""Final preflight programmatic verification of all 270 ablation prompts and frozen invariants.

Does NOT execute model inference or modify any dataset/manifest/prompt hashes.
Verifies:
  1. Exactly 270 prompts across 90 shared Track B contexts (3 langs x 10 pilot QIDs x 3 conditions x 3 variants).
  2. Byte-identical shared context body + evidence + distractors across A, B, C per triple.
  3. Zero repeated distractors and zero evidence passage inside distractors.
  4. Strict contamination filtering re-verified over all distractor texts in all 270 prompts.
  5. Unchanged question texts vs NFC-normalized XQuAD-IN dev source.
  6. Actual headers and footers extracted verbatim from prompt_variants_v2.jsonl (only 9 headers total).
  7. Every prompt <= (configured_context_allocation - 64) and BOS=1 count == 1.
  8. All SHA-256 hashes in ablation_config_hashes.json and pilot_900 match disk byte-for-byte.
  9. Zero inference outputs exist under results/inference/ablation_v2.
"""

import csv
import hashlib
import json
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_long_context_datasets as gld  # noqa: E402
from build_ablation_prompts_v2 import VARIANT_SPECS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ABL_DIR = ROOT / "results" / "ablation_v2"
PROMPTS_JSONL = ABL_DIR / "prompt_variants_v2.jsonl"
MANIFEST_CSV = ABL_DIR / "ablation_270_manifest.csv"
BUDGET_CSV = ABL_DIR / "token_budget_comparison.csv"
HASHES_JSON = ABL_DIR / "ablation_config_hashes.json"
XQUAD_DEV_DIR = ROOT / "data" / "raw" / "xquad_in"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    assert not (ROOT / "results" / "inference" / "ablation_v2").exists(), "Inference outputs already exist!"

    # Load prompts & manifests
    prompts = [json.loads(line) for line in PROMPTS_JSONL.open(encoding="utf-8")]
    manifest = list(csv.DictReader(MANIFEST_CSV.open(encoding="utf-8")))
    budget = list(csv.DictReader(BUDGET_CSV.open(encoding="utf-8")))
    assert len(prompts) == 270
    assert len(manifest) == 270
    assert len(budget) == 90

    # Verify XQuAD dev source match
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
    unique_headers = set()
    unique_footer_templates = set()
    contaminated_hits = 0
    repeated_doc_hits = 0
    ev_not_once_hits = 0
    budget_violations = 0
    bos_violations = 0

    for p, m in zip(prompts, manifest):
        assert p["ablation_run_id"] == m["ablation_run_id"]
        assert p["prompt_sha256"] == m["prompt_sha256"]
        assert p["shared_context_body_sha256"] == m["shared_context_body_sha256"]

        lc = p["language_code"]
        qid = p["question_id"]
        var = p["variant"]
        q = p["question"]
        assert q == dev_by_lq[(lc, qid)]["question"], f"Question modified in {p['ablation_run_id']}"
        assert p["gold_answer"] == dev_by_lq[(lc, qid)]["answer"], f"Gold modified in {p['ablation_run_id']}"

        spec = VARIANT_SPECS[lc][var]
        expected_header = spec["header"]
        expected_footer = spec["footer_fn"](q)
        assert p["prompt"].startswith(expected_header), f"Header mismatch in {p['ablation_run_id']}"
        assert p["prompt"].endswith(expected_footer), f"Footer mismatch in {p['ablation_run_id']}"
        unique_headers.add((lc, var, expected_header))
        unique_footer_templates.add((lc, var, spec["footer_fn"]("{question}")))

        body = p["prompt"][len(expected_header) : len(p["prompt"]) - len(expected_footer)]
        assert gld.sha256_text(body) == p["shared_context_body_sha256"]

        # Parse all [Document <id>] blocks inside body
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
                assert txt == dev_by_lq[(lc, qid)]["context"], f"Evidence modified in {p['ablation_run_id']}"
            else:
                if gld.boundary_contains(txt, p["gold_answer"]):
                    contaminated_hits += 1

        if ev_matches != 1:
            ev_not_once_hits += 1
        if len(doc_ids) != len(set(doc_ids)):
            repeated_doc_hits += 1
        if p["evidence_passage_id"] in p["distractor_doc_ids"]:
            ev_not_once_hits += 1

        if int(p["llama_cpp_prompt_tokens"]) > int(p["configured_context_allocation"]) - 64:
            budget_violations += 1
        if int(p["llama_cpp_bos_token_id"]) != 1 or int(p["llama_cpp_bos_count"]) != 1:
            bos_violations += 1

        by_shared[p["shared_context_id"]][var] = {
            "body_sha": p["shared_context_body_sha256"],
            "ev_pid": p["evidence_passage_id"],
            "distractors": tuple(p["distractor_doc_ids"]),
            "pos_pct": float(p["llama_actual_position_pct"]),
            "q": q,
        }

    assert len(by_shared) == 90
    for scid, vmap in by_shared.items():
        assert set(vmap.keys()) == {"A", "B", "C"}, scid
        assert vmap["A"]["body_sha"] == vmap["B"]["body_sha"] == vmap["C"]["body_sha"]
        assert vmap["A"]["ev_pid"] == vmap["B"]["ev_pid"] == vmap["C"]["ev_pid"]
        assert vmap["A"]["distractors"] == vmap["B"]["distractors"] == vmap["C"]["distractors"]
        assert vmap["A"]["pos_pct"] == vmap["B"]["pos_pct"] == vmap["C"]["pos_pct"]
        assert vmap["A"]["q"] == vmap["B"]["q"] == vmap["C"]["q"]

    # Check all hashes
    h = json.loads(HASHES_JSON.read_text(encoding="utf-8"))
    for sec in ("frozen_baselines_and_scripts", "ablation_v2_deliverables"):
        for rel, meta in h[sec].items():
            p = ROOT / rel
            assert sha256_file(p) == meta["sha256"] and p.stat().st_size == meta["bytes"], rel

    # Check frozen pilot_900 untouched
    m900 = json.loads((ROOT / "results" / "analysis" / "pilot_900" / "reproducibility_manifest.json").read_text(encoding="utf-8"))
    for rel, meta in m900["outputs"].items():
        assert sha256_file(ROOT / rel) == meta["sha256"], rel

    summary = {
        "total_prompts": len(prompts),
        "shared_context_triples": len(by_shared),
        "unique_header_wrappers": len(unique_headers),
        "unique_footer_templates": len(unique_footer_templates),
        "contaminated_distractor_occurrences": contaminated_hits,
        "repeated_doc_occurrences": repeated_doc_hits,
        "evidence_not_once_occurrences": ev_not_once_hits,
        "budget_violations": budget_violations,
        "bos_violations": bos_violations,
        "manifest_hashes_verified": len(h["frozen_baselines_and_scripts"]) + len(h["ablation_v2_deliverables"]),
        "pilot_900_hashes_verified": len(m900["outputs"]),
        "condition_counts": {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in sorted(Counter((p["seq_len"], p["rope_config"], p["variant"]) for p in prompts).items())},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
