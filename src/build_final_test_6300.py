"""Build the frozen 6,300-prompt C-7 evaluation dataset under data/generated/final_test_6300/.

Strictly implements frozen Variant B (10 languages), G=30 stratified evidence groups,
210-group common aligned XQuAD-IN distractor pool, strict cross-language contamination
exclusion, 10%/50%/90% evidence placements, 64-token generation reserve, exact sentence-
boundary packing with 4-worker parallel live GGUF (llama-tokenize.exe) verification, and
byte-identical Native vs YaRN paired prompt sharing at 8K/12K/16K.

Does NOT run inference, tune any parameters, or overwrite prior experiment outputs.
"""

import concurrent.futures
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_ablation_prompts_v2 as b2  # noqa: E402
import generate_long_context_datasets as gld  # noqa: E402
import run_sarvam_inference as rsi  # noqa: E402
from variant_b_10lang import LANG_NAMES_10, LANGS_10, VARIANT_B_10LANG  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "raw" / "xquad_in_test"
READINESS_DIR = ROOT / "results" / "analysis" / "final_test_readiness"
V2_DESIGN_DIR = ROOT / "results" / "analysis" / "final_test_design_v2"
FROZEN_CFG_JSON = ROOT / "results" / "inference" / "frozen_inference_config_v2.json"

G30_CSV = READINESS_DIR / "g30_selected_evidence_manifest.csv"
POOL210_CSV = READINESS_DIR / "pool_210_distractor_inventory.csv"
CONTAM_CSV = V2_DESIGN_DIR / "strict_cross_lang_contamination.csv"
MANIFEST_SPEC_CSV = READINESS_DIR / "c7_execution_manifest_spec_6300.csv"
READINESS_MAN_JSON = READINESS_DIR / "reproducibility_manifest.json"

OUT_DIR = ROOT / "data" / "generated" / "final_test_6300"
PROMPTS_JSONL = OUT_DIR / "final_test_prompts_6300.jsonl"
MANIFEST_CSV = OUT_DIR / "final_test_manifest_6300.csv"
PAIRED_PARITY_CSV = OUT_DIR / "final_test_paired_parity_2700.csv"
HASHES_JSON = OUT_DIR / "final_test_hashes.json"

GEN_RESERVE = 64
TOLERANCE_TOKENS = 8
MAX_FINAL_CANDIDATES = 10
POSITIONS = [10, 50, 90]
ALLOCS = [4096, 8192, 12288, 16384]
C7_CONDITIONS = [
    (4096, "native", "native_within_training_context"),
    (8192, "native", "native_within_training_context"),
    (8192, "yarn_scale2", "yarn_scale2_scaled"),
    (12288, "native", "unscaled_rope_extrapolation_beyond_training_context"),
    (12288, "yarn_scale2", "yarn_scale2_scaled"),
    (16384, "native", "unscaled_rope_extrapolation_beyond_training_context"),
    (16384, "yarn_scale2", "yarn_scale2_scaled"),
]
DIST_ORDER_SEED = 20261129


def verify_frozen_inputs() -> tuple[str, str, str]:
    """Assert checksums of readiness manifests, Variant B bn/hi/ta, model GGUF, and config v2."""
    resolved_model, win_model, model_sha = rsi.resolve_and_verify_model()
    _, cfg_sha = rsi.build_frozen_config(resolved_model, win_model, model_sha)
    frozen_disk = json.loads(FROZEN_CFG_JSON.read_text(encoding="utf-8"))
    assert frozen_disk.get("config_sha256") == cfg_sha

    for lc in ("bn", "hi", "ta"):
        assert VARIANT_B_10LANG[lc]["header"] == b2.VARIANT_SPECS[lc]["B"]["header"]
        assert VARIANT_B_10LANG[lc]["footer_fn"]("Q?") == b2.VARIANT_SPECS[lc]["B"]["footer_fn"]("Q?")

    rman = json.loads(READINESS_MAN_JSON.read_text(encoding="utf-8"))
    for rel, meta in rman["outputs"].items():
        p = ROOT / rel
        assert gld.sha256_file(p) == meta["sha256"] and p.stat().st_size == meta["bytes"], f"Tampered readiness input: {rel}"

    return win_model, model_sha, cfg_sha


def order_common_distractors(clean_gids: list[str], qid: str) -> list[str]:
    digest = hashlib.sha256(f"{DIST_ORDER_SEED}:{qid}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    arr = list(clean_gids)
    rng.shuffle(arr)
    return arr


def assemble_candidate_in_memory(
    hf_tok: Tokenizer,
    header_s: str,
    footer_s: str,
    ev_gid: str,
    ev_txt: str,
    ordered_dids: list[str],
    d_txts: dict[str, str],
    seq_len: int,
    pos_pct: int,
) -> dict:
    """Pack prefix + evidence + suffix (+ binary-searched sentence-trimmed tail) using exact GGUF-mirror proxy."""
    target_budget = seq_len - GEN_RESERVE
    sep_len = len(hf_tok.encode("\n\n", add_special_tokens=False).ids)
    hdr_ids = gld.proxy_encode(hf_tok, header_s)
    ftr_len = len(hf_tok.encode(footer_s, add_special_tokens=False).ids)
    ev_str = gld.format_doc(ev_gid, ev_txt)
    ev_len = len(hf_tok.encode(ev_str, add_special_tokens=False).ids)

    d_lens = {d: len(hf_tok.encode(gld.format_doc(d, d_txts[d]), add_special_tokens=False).ids) for d in ordered_dids}
    ctx_budget = target_budget - len(hdr_ids) - ftr_len
    pref_target = max(0, round(ctx_budget * pos_pct / 100.0))
    max_pref = max(0, ctx_budget - ev_len - (100 if pos_pct < 90 else 0))

    pref = []
    pref_toks = 0
    used_idx = 0
    while used_idx < len(ordered_dids):
        d = ordered_dids[used_idx]
        add = d_lens[d] + (sep_len if pref else 0)
        if pref_toks + add > max_pref:
            break
        if abs((pref_toks + add) - pref_target) <= abs(pref_toks - pref_target):
            pref.append(d)
            pref_toks += add
            used_idx += 1
        else:
            break

    suf = []
    suf_texts = {}
    cur_est = len(hdr_ids) + pref_toks + (sep_len if pref else 0) + ev_len + ftr_len
    while used_idx < len(ordered_dids):
        d = ordered_dids[used_idx]
        add = sep_len + d_lens[d]
        if cur_est + add <= target_budget:
            suf.append(d)
            suf_texts[d] = d_txts[d]
            cur_est += add
            used_idx += 1
        else:
            break

    def make_body_and_prompt(cur_suf: list[str], cur_suf_txts: dict[str, str], extra_pair: tuple[str, str] | None = None) -> tuple[str, str]:
        docs = [(d, d_txts[d]) for d in pref] + [(ev_gid, ev_txt)] + [(d, cur_suf_txts[d]) for d in cur_suf]
        if extra_pair is not None:
            docs.append(extra_pair)
        body_s = "\n\n".join(gld.format_doc(did, txt) for did, txt in docs)
        return body_s, header_s + body_s + footer_s

    _, trial_prompt = make_body_and_prompt(suf, suf_texts)
    proxy_ids = gld.proxy_encode(hf_tok, trial_prompt)
    while len(proxy_ids) > target_budget and suf:
        suf.pop()
        used_idx -= 1
        _, trial_prompt = make_body_and_prompt(suf, suf_texts)
        proxy_ids = gld.proxy_encode(hf_tok, trial_prompt)

    trimmed = False
    sents_kept = 0
    sents_total = 0

    if len(proxy_ids) < target_budget - TOLERANCE_TOKENS:
        # Try next up to 10 candidates at sentence boundaries for tight packing within [budget-8, budget]
        best_fb = None
        accepted = None
        for attempt in range(MAX_FINAL_CANDIDATES):
            if used_idx + attempt >= len(ordered_dids):
                break
            cand_id = ordered_dids[used_idx + attempt]
            sents = gld.split_sentences(d_txts[cand_id])
            st_tot = len(sents)
            if st_tot == 0:
                continue
            lo, hi = 1, st_tot
            best_k = 0
            best_len = len(proxy_ids)
            best_txt = ""
            while lo <= hi:
                mid = (lo + hi) // 2
                ctxt = d_txts[cand_id] if mid == st_tot else " ".join(sents[:mid])
                _, tp = make_body_and_prompt(suf, suf_texts, (cand_id, ctxt))
                pids = gld.proxy_encode(hf_tok, tp)
                if len(pids) <= target_budget:
                    best_k = mid
                    best_len = len(pids)
                    best_txt = ctxt
                    lo = mid + 1
                else:
                    hi = mid - 1
            if best_k > 0:
                if (target_budget - TOLERANCE_TOKENS) <= best_len <= target_budget:
                    accepted = (cand_id, best_k, st_tot, best_txt, best_len)
                    break
                if best_fb is None or best_len > best_fb[4]:
                    best_fb = (cand_id, best_k, st_tot, best_txt, best_len)

        pick = accepted if accepted is not None else best_fb
        if pick is not None and pick[4] > len(proxy_ids):
            cand_id, best_k, st_tot, best_txt, _ = pick
            suf.append(cand_id)
            suf_texts[cand_id] = best_txt
            trimmed = best_k < st_tot
            sents_kept = best_k
            sents_total = st_tot

    body_str, full_prompt = make_body_and_prompt(suf, suf_texts)
    full_ids = gld.proxy_encode(hf_tok, full_prompt)
    assert full_ids[0] == 1 and full_ids.count(1) == 1
    assert len(full_ids) <= target_budget

    pref_str = "\n\n".join(gld.format_doc(d, d_txts[d]) for d in pref)
    hp_ids = hdr_ids if not pref else gld.proxy_encode(hf_tok, header_s + pref_str + "\n\n")
    hpe_ids = gld.proxy_encode(hf_tok, header_s + (pref_str + "\n\n" if pref else "") + ev_str)
    hfb_ids = gld.proxy_encode(hf_tok, header_s + body_str)

    assert full_ids[: len(hp_ids)] == hp_ids
    assert full_ids[: len(hpe_ids)] == hpe_ids
    assert full_ids[: len(hfb_ids)] == hfb_ids

    ctx_start = len(hdr_ids)
    ev_start = len(hp_ids)
    ev_end = len(hpe_ids)
    ctx_end = len(hfb_ids)
    ctx_len = ctx_end - ctx_start
    actual_pos = round(100.0 * (ev_start - ctx_start) / ctx_len, 2)

    all_dist_ids = pref + suf
    assert ev_gid not in all_dist_ids
    assert len(all_dist_ids) == len(set(all_dist_ids))

    return {
        "prompt": full_prompt,
        "prompt_sha256": gld.sha256_text(full_prompt),
        "context_body_sha256": gld.sha256_text(body_str),
        "proxy_ids": full_ids,
        "llama_cpp_prompt_tokens": len(full_ids),
        "llama_context_start_token": ctx_start,
        "llama_context_end_token": ctx_end,
        "llama_context_tokens": ctx_len,
        "llama_evidence_start_token": ev_start,
        "llama_evidence_end_token": ev_end,
        "llama_actual_position_pct": actual_pos,
        "prefix_distractor_count": len(pref),
        "suffix_distractor_count": len(suf),
        "distractor_count": len(all_dist_ids),
        "distractor_doc_ids": all_dist_ids,
        "final_distractor_trimmed": trimmed,
        "final_distractor_sentences_kept": sents_kept,
        "final_distractor_sentences_total": sents_total,
    }


def llama_tokenize_win(gguf_win: str, prompt_text: str) -> list[int]:
    proc = subprocess.run(
        [gld.LLAMA_TOKENIZE_BIN, "-m", gguf_win, "--stdin", "--ids", "--log-disable"],
        input=prompt_text.encode("utf-8"),
        capture_output=True,
        check=True,
    )
    out_lines = [ln.strip() for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
    return json.loads(out_lines[-1])


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    win_model, model_sha, cfg_sha = verify_frozen_inputs()

    hf_tok = Tokenizer.from_file(
        hf_hub_download("sarvamai/sarvam-1", filename="tokenizer.json", local_files_only=True)
    )
    g30_df = pd.read_csv(G30_CSV)
    pool210_df = pd.read_csv(POOL210_CSV)
    contam_df = pd.read_csv(CONTAM_CSV)
    spec_df = pd.read_csv(MANIFEST_SPEC_CSV)

    ev_gids = set(g30_df["evidence_group_id"])
    dist_gids = set(pool210_df["distractor_group_id"])
    assert len(ev_gids) == 30 and len(dist_gids) == 210 and not (ev_gids & dist_gids)
    assert len(spec_df) == 6300

    # Load test source strictly read-only for frozen prompt construction
    test_data = {
        lc: {
            str(ex["id"]): ex
            for ex in json.loads((TEST_DIR / f"xquad_{lc}_test.json").read_text(encoding="utf-8"))["examples"]
        }
        for lc in LANGS_10
    }
    common_qids = sorted(set.intersection(*[set(test_data[lc].keys()) for lc in LANGS_10]))
    groups_by_hash = defaultdict(list)
    for qid in common_qids:
        p_hi = unicodedata.normalize("NFC", " ".join(test_data["hi"][qid]["context"].split()))
        groups_by_hash[hashlib.sha256(p_hi.encode("utf-8")).hexdigest()[:16]].append(qid)
    hash_to_gid = {h16: f"test-grp-{idx:03d}" for idx, h16 in enumerate(sorted(groups_by_hash.keys()), start=1)}

    passage_txt = {}
    for h16, qids in groups_by_hash.items():
        gid = hash_to_gid[h16]
        rep = sorted(qids)[0]
        for lc in LANGS_10:
            passage_txt[(gid, lc)] = gld.norm_nfc(test_data[lc][rep]["context"])

    contam_by_gid = contam_df.set_index("evidence_group_id").to_dict(orient="index")

    # Stage 1: Assemble all 3,600 unique (ev_gid, lc, seq_len, pos_pct) contexts deterministically
    unique_contexts = {}
    unique_keys = []
    meta_by_pair = {}

    for idx_g, ev_r in g30_df.iterrows():
        ev_gid = str(ev_r["evidence_group_id"])
        qid = str(ev_r["selected_qid_max_align"])
        cinfo = contam_by_gid[ev_gid]
        excl_union = set(str(cinfo["union_contaminated_group_ids"]).split(";")) - {"", "nan"}
        clean_common = sorted(dist_gids - excl_union)
        ordered_d = order_common_distractors(clean_common, qid)

        for lc in LANGS_10:
            ex = test_data[lc][qid]
            qtxt = gld.norm_nfc(ex["question"])
            answers = [gld.norm_nfc(a["text"]) for a in ex["answers"] if str(a.get("text", "")).strip()]
            gold_ans = answers[0]
            ans_meta = gld.classify_answer(gold_ans, hf_tok)
            sp = VARIANT_B_10LANG[lc]
            header_s = sp["header"]
            footer_s = sp["footer_fn"](qtxt)
            d_txts = {d: passage_txt[(d, lc)] for d in ordered_d}

            meta_by_pair[(ev_gid, lc)] = {
                "group_hash16": str(ev_r["group_hash16"]),
                "qid": qid,
                "question": qtxt,
                "answers": answers,
                "gold_answer": gold_ans,
                "is_evidence_exact_substring": bool(ev_r[f"ev_sub_{lc}"]),
                "is_ambiguous_short_answer": bool(ans_meta["is_ambiguous"]),
                "common_clean_pool_count": len(ordered_d),
                "union_contaminated_excluded_count": len(excl_union),
            }

            for sq in ALLOCS:
                for pos in POSITIONS:
                    key = (ev_gid, lc, sq, pos)
                    asm = assemble_candidate_in_memory(
                        hf_tok, header_s, footer_s, ev_gid, passage_txt[(ev_gid, lc)], ordered_d, d_txts, sq, pos
                    )
                    unique_contexts[key] = asm
                    unique_keys.append(key)

        print(f"Assembled [{idx_g + 1}/30] {ev_gid}: 120 unique prompts OK", flush=True)

    assert len(unique_keys) == 3600
    print(f"Stage 1 assembly complete ({round(time.time() - t_start, 1)}s). Running 4-worker live GGUF verification on all 3,600 unique prompts...", flush=True)

    # Stage 2: Authoritative live GGUF tokenization verification on all 3,600 unique prompts
    t_gguf = time.time()
    prompts_list = [unique_contexts[k]["prompt"] for k in unique_keys]
    verified_count = 0
    mismatches = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex_pool:
        for i, (k, gguf_ids) in enumerate(
            zip(unique_keys, ex_pool.map(lambda p: llama_tokenize_win(win_model, p), prompts_list)), start=1
        ):
            asm = unique_contexts[k]
            if gguf_ids != asm["proxy_ids"]:
                mismatches.append((k, len(gguf_ids), len(asm["proxy_ids"])))
                # Keep authoritative live GGUF values if tiny mismatch ever occurred, ensure budget
                assert len(gguf_ids) <= k[2] - GEN_RESERVE and gguf_ids[0] == 1 and gguf_ids.count(1) == 1
                asm["llama_cpp_prompt_tokens"] = len(gguf_ids)
                asm["gguf_exact_proxy_match"] = False
            else:
                asm["gguf_exact_proxy_match"] = True
            asm.pop("proxy_ids", None)
            verified_count += 1
            if i % 300 == 0 or i == 3600:
                print(f"  GGUF verified [{i}/3600] elapsed={round(time.time() - t_gguf, 1)}s mismatches={len(mismatches)}", flush=True)

    assert verified_count == 3600 and len(mismatches) == 0, f"Proxy/GGUF mismatches detected: {mismatches[:5]}"
    print("Stage 2 complete: 3,600 / 3,600 live GGUF tokenizations identical and within budget!", flush=True)

    # Stage 3: Expand deterministically into exact 6,300 rows matching c7_execution_manifest_spec_6300.csv order
    spec_sorted = spec_df.sort_values("schedule_index").reset_index(drop=True)
    final_records = []
    manifest_rows = []
    paired_tracker = defaultdict(dict)

    for _, sr in spec_sorted.iterrows():
        s_idx = int(sr["schedule_index"])
        run_id = str(sr["run_id"])
        ev_gid = str(sr["evidence_group_id"])
        lc = str(sr["language_code"])
        sq = int(sr["seq_len"])
        rp = str(sr["rope_config"])
        regime = str(sr["rope_regime"])
        pos = int(sr["requested_position_pct"])
        qid = str(sr["question_id"])

        asm = unique_contexts[(ev_gid, lc, sq, pos)]
        pm = meta_by_pair[(ev_gid, lc)]
        assert pm["qid"] == qid
        target_budget = sq - GEN_RESERVE
        tot_toks = asm["llama_cpp_prompt_tokens"]
        assert tot_toks <= target_budget

        shared_ctx_id = f"xquad_test_ctx__{lc}__{qid}__seq{sq}__pos{pos}"
        rec = {
            "schedule_index": s_idx,
            "run_id": run_id,
            "shared_context_id": shared_ctx_id,
            "variant": "B",
            "track": "xquad_in_test_common_pool_c7",
            "evidence_group_id": ev_gid,
            "group_hash16": pm["group_hash16"],
            "question_id": qid,
            "language": LANG_NAMES_10[lc],
            "language_code": lc,
            "distractor_source": "xquad_in_test_210_common_aligned",
            "seq_len": sq,
            "configured_context_allocation": sq,
            "generation_reserve_tokens": GEN_RESERVE,
            "target_prompt_budget": target_budget,
            "rope_config": rp,
            "rope_regime": regime,
            "requested_position_pct": pos,
            "is_evidence_exact_substring": pm["is_evidence_exact_substring"],
            "is_ambiguous_short_answer": pm["is_ambiguous_short_answer"],
            "question": pm["question"],
            "answers": pm["answers"],
            "gold_answer": pm["gold_answer"],
            "prompt": asm["prompt"],
            "prompt_sha256": asm["prompt_sha256"],
            "shared_context_body_sha256": asm["context_body_sha256"],
            "llama_cpp_prompt_tokens": tot_toks,
            "total_sequence_tokens_llama_cpp": tot_toks + GEN_RESERVE,
            "headroom_to_target_budget": target_budget - tot_toks,
            "fits_configured_context": (tot_toks + GEN_RESERVE) <= sq,
            "llama_cpp_bos_token_id": 1,
            "llama_cpp_bos_count": 1,
            "llama_context_start_token": asm["llama_context_start_token"],
            "llama_context_end_token": asm["llama_context_end_token"],
            "llama_context_tokens": asm["llama_context_tokens"],
            "llama_evidence_start_token": asm["llama_evidence_start_token"],
            "llama_evidence_end_token": asm["llama_evidence_end_token"],
            "llama_actual_position_pct": asm["llama_actual_position_pct"],
            "distractor_count": asm["distractor_count"],
            "prefix_distractor_count": asm["prefix_distractor_count"],
            "suffix_distractor_count": asm["suffix_distractor_count"],
            "final_distractor_trimmed": asm["final_distractor_trimmed"],
            "final_distractor_sentences_kept": asm["final_distractor_sentences_kept"],
            "final_distractor_sentences_total": asm["final_distractor_sentences_total"],
            "distractor_doc_ids": asm["distractor_doc_ids"],
            "common_clean_pool_count": pm["common_clean_pool_count"],
            "union_contaminated_excluded_count": pm["union_contaminated_excluded_count"],
        }
        final_records.append(rec)
        manifest_rows.append({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v) for k, v in rec.items() if k not in ("prompt", "answers")})
        if sq in (8192, 12288, 16384):
            paired_tracker[(ev_gid, lc, sq, pos)][rp] = rec

    assert len(final_records) == 6300
    assert len(paired_tracker) == 2700

    parity_rows = []
    for (ev_gid, lc, sq, pos), pair in sorted(paired_tracker.items()):
        rn, ry = pair["native"], pair["yarn_scale2"]
        assert rn["prompt_sha256"] == ry["prompt_sha256"]
        assert rn["shared_context_body_sha256"] == ry["shared_context_body_sha256"]
        parity_rows.append({
            "evidence_group_id": ev_gid,
            "language_code": lc,
            "seq_len": sq,
            "requested_position_pct": pos,
            "native_run_id": rn["run_id"],
            "yarn_run_id": ry["run_id"],
            "prompt_sha256": rn["prompt_sha256"],
            "shared_context_body_sha256": rn["shared_context_body_sha256"],
            "llama_cpp_prompt_tokens": rn["llama_cpp_prompt_tokens"],
            "llama_actual_position_pct": rn["llama_actual_position_pct"],
            "byte_identical": True,
        })

    with PROMPTS_JSONL.open("w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    pd.DataFrame(manifest_rows).to_csv(MANIFEST_CSV, index=False)
    pd.DataFrame(parity_rows).to_csv(PAIRED_PARITY_CSV, index=False)

    # Record comprehensive SHA-256 hashes
    src_hashes = {
        rel: {"sha256": gld.sha256_file(ROOT / rel), "bytes": (ROOT / rel).stat().st_size}
        for rel in (
            "src/variant_b_10lang.py",
            "src/answer_extraction_v3_multilingual.py",
            "src/language_compliance_v3_10lang.py",
            "src/build_final_test_6300.py",
            "results/inference/frozen_inference_config_v2.json",
            "results/analysis/final_test_readiness/g30_selected_evidence_manifest.csv",
            "results/analysis/final_test_readiness/pool_210_distractor_inventory.csv",
            "results/analysis/final_test_readiness/c7_execution_manifest_spec_6300.csv",
        )
    }
    test_src_hashes = {
        f"data/raw/xquad_in_test/{p.name}": {"sha256": gld.sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(TEST_DIR.glob("*.json"))
    }
    gen_hashes = {
        f"data/generated/final_test_6300/{p.name}": {"sha256": gld.sha256_file(p), "bytes": p.stat().st_size}
        for p in (PROMPTS_JSONL, MANIFEST_CSV, PAIRED_PARITY_CSV)
    }

    HASHES_JSON.write_text(
        json.dumps({
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": "xquad_in_test_common_pool_G30_C7_6300",
            "total_prompts": len(final_records),
            "unique_contexts": 3600,
            "paired_native_yarn_comparisons": len(parity_rows),
            "inference_config_v2_internal_sha256": cfg_sha,
            "model_gguf_sha256": model_sha,
            "distractor_order_seed": DIST_ORDER_SEED,
            "frozen_specs_and_scripts": src_hashes,
            "untouched_test_source_files": test_src_hashes,
            "generated_outputs": gen_hashes,
        }, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"DONE: built 6,300 prompts in {round(time.time() - t_start, 1)}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
