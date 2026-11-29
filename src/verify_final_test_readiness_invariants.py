"""Verify 10-language Variant B wrappers, 300-pair pool invariants, and C-7 readiness specs.

Strictly obeys "Do not generate final prompts or run inference yet":
  - Does NOT write prompts_6300.jsonl or any prompt strings to disk.
  - Verifies exact GGUF wrapper token counts across all 10 Variant B specs.
  - Verifies 30 evidence / 210 distractor disjointness, zero duplicates, evidence=1,
    cross-language clean_strict intersection, exact GGUF complete-pool capacity, and
    position-placed (10%, 50%, 90%) context-budget compliance across 4K/8K/12K/16K.
  - Produces the C-7 6,300-run execution manifest specification (metadata/schedule only)
    and updated runtime estimates under results/analysis/final_test_readiness/.
"""

import hashlib
import json
import random
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_ablation_prompts_v3 as b3  # noqa: E402
import generate_long_context_datasets as gld  # noqa: E402
from variant_b_10lang import LANG_NAMES_10, LANGS_10, VARIANT_B_10LANG  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = ROOT / "data" / "raw" / "xquad_in_test"
V2_DESIGN_DIR = ROOT / "results" / "analysis" / "final_test_design_v2"
G30_CSV = V2_DESIGN_DIR / "g30_selected_evidence_manifest.csv"
POOL210_CSV = V2_DESIGN_DIR / "pool_210_distractor_inventory.csv"
CONTAM_CSV = V2_DESIGN_DIR / "strict_cross_lang_contamination.csv"

OUT_DIR = ROOT / "results" / "analysis" / "final_test_readiness"
GEN_RESERVE = 64
C7_CONDITIONS = [
    (4096, "native", "native_within_training_context"),
    (8192, "native", "native_within_training_context"),
    (8192, "yarn_scale2", "yarn_scale2_scaled"),
    (12288, "native", "unscaled_rope_extrapolation_beyond_training_context"),
    (12288, "yarn_scale2", "yarn_scale2_scaled"),
    (16384, "native", "unscaled_rope_extrapolation_beyond_training_context"),
    (16384, "yarn_scale2", "yarn_scale2_scaled"),
]
POSITIONS = [10, 50, 90]
MANIFEST_SEED = 20261129

SEQ_STATS = {
    4096: {"mean_s": 61.14, "p95_s": 67.28, "ram_mib": 2063, "kv_mib": 448},
    8192: {"mean_s": 131.32, "p95_s": 145.87, "ram_mib": 2511, "kv_mib": 896},
    12288: {"mean_s": 220.70, "p95_s": 245.13, "ram_mib": 2959, "kv_mib": 1344},
    16384: {"mean_s": 332.27, "p95_s": 366.82, "ram_mib": 3407, "kv_mib": 1792},
}


def order_common_distractors(clean_gids: list[str], qid: str) -> list[str]:
    digest = hashlib.sha256(f"20261129:{qid}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    arr = list(clean_gids)
    rng.shuffle(arr)
    return arr


def simulate_position_fit(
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
    """In-memory prompt-packing check verifying invariants & exact actual position % without persisting prompts."""
    target_budget = seq_len - GEN_RESERVE
    sep_ids = hf_tok.encode("\n\n", add_special_tokens=False).ids
    sep_len = len(sep_ids)
    hdr_ids = gld.proxy_encode(hf_tok, header_s)
    ftr_len = len(hf_tok.encode(footer_s, add_special_tokens=False).ids)
    ev_str = gld.format_doc(ev_gid, ev_txt)
    ev_len = len(hf_tok.encode(ev_str, add_special_tokens=False).ids)

    d_lens = {d: len(hf_tok.encode(gld.format_doc(d, d_txts[d]), add_special_tokens=False).ids) for d in ordered_dids}
    ctx_budget = target_budget - len(hdr_ids) - ftr_len
    pref_target = round(ctx_budget * pos_pct / 100.0)
    max_pref = max(0, ctx_budget - ev_len - (60 if pos_pct < 90 else 0))

    pref = []
    pref_toks = 0
    idx = 0
    while idx < len(ordered_dids):
        d = ordered_dids[idx]
        add = d_lens[d] + (sep_len if pref else 0)
        if pref_toks + add > max_pref:
            break
        if abs((pref_toks + add) - pref_target) <= abs(pref_toks - pref_target):
            pref.append(d)
            pref_toks += add
            idx += 1
        else:
            break

    suf = []
    cur = len(hdr_ids) + pref_toks + (sep_len if pref else 0) + ev_len + ftr_len
    while idx < len(ordered_dids):
        d = ordered_dids[idx]
        add = sep_len + d_lens[d]
        if cur + add <= target_budget:
            suf.append(d)
            cur += add
            idx += 1
        else:
            break

    all_ids = pref + [ev_gid] + suf
    assert all_ids.count(ev_gid) == 1
    assert len(all_ids) == len(set(all_ids))
    assert not (set(pref) & set(suf))

    body_docs = [(d, d_txts[d]) for d in pref] + [(ev_gid, ev_txt)] + [(d, d_txts[d]) for d in suf]
    body_str = "\n\n".join(gld.format_doc(did, txt) for did, txt in body_docs)
    full_prompt = header_s + body_str + footer_s
    full_ids = gld.proxy_encode(hf_tok, full_prompt)
    assert full_ids[0] == 1 and full_ids.count(1) == 1
    assert len(full_ids) <= target_budget

    ev_start_char = full_prompt.find(ev_str)
    pref_str = "\n\n".join(gld.format_doc(d, d_txts[d]) for d in pref)
    hp_ids = hdr_ids if not pref else gld.proxy_encode(hf_tok, header_s + pref_str + "\n\n")
    hpe_ids = gld.proxy_encode(hf_tok, header_s + (pref_str + "\n\n" if pref else "") + ev_str)
    hfb_ids = gld.proxy_encode(hf_tok, header_s + body_str)
    ctx_tokens = len(hfb_ids) - len(hdr_ids)
    actual_pos = round(100.0 * (len(hp_ids) - len(hdr_ids)) / ctx_tokens, 2)
    assert ev_start_char > 0
    return {
        "prompt_tokens": len(full_ids),
        "actual_pos_pct": actual_pos,
        "distractor_count": len(pref) + len(suf),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hf_tok = Tokenizer.from_file(
        hf_hub_download("sarvamai/sarvam-1", filename="tokenizer.json", local_files_only=True)
    )
    gguf_wsl = Path(
        hf_hub_download("bartowski/sarvam-1-GGUF", filename="sarvam-1-Q4_K_M.gguf", local_files_only=True)
    ).resolve()
    gguf_win = (
        "C:" + str(gguf_wsl)
        if str(gguf_wsl).startswith("/mnt/c")
        else r"\\wsl.localhost\Ubuntu" + str(gguf_wsl).replace("/", "\\")
    )
    llama_tok = gld.LlamaTokenizerClient(gguf_win)

    # 1. Measure & verify ALL 10 Variant B wrappers using live GGUF tokenizer
    # Also assert bn/hi/ta match frozen ablation_v3 verbatim
    assert VARIANT_B_10LANG["bn"] == b3.VARIANT_SPECS_V3["bn"]["B"]
    assert VARIANT_B_10LANG["hi"] == b3.VARIANT_SPECS_V3["hi"]["B"]
    assert VARIANT_B_10LANG["ta"] == b3.VARIANT_SPECS_V3["ta"]["B"]

    wrapper_rows = []
    for lc in LANGS_10:
        sp = VARIANT_B_10LANG[lc]
        h_gguf = llama_tok.encode(sp["header"])
        f_gguf = llama_tok.encode(sp["footer_fn"](""))
        h_proxy = gld.proxy_encode(hf_tok, sp["header"])
        f_proxy = gld.proxy_encode(hf_tok, sp["footer_fn"](""))
        assert h_gguf == h_proxy and f_gguf == f_proxy, f"Proxy vs GGUF mismatch in wrapper {lc}"
        wrapper_rows.append({
            "language_code": lc,
            "language": LANG_NAMES_10[lc],
            "frozen_from_ablation_v3": lc in ("bn", "hi", "ta"),
            "header_gguf_tokens": len(h_gguf),
            "footer_empty_q_gguf_tokens": len(f_gguf) - 1,
            "total_wrapper_gguf_tokens": len(h_gguf) + len(f_gguf) - 1,
            "header_sha256": hashlib.sha256(sp["header"].encode("utf-8")).hexdigest()[:16],
        })
    wrap_df = pd.DataFrame(wrapper_rows)
    wrap_df.to_csv(OUT_DIR / "ten_language_variant_b_wrappers.csv", index=False)

    # 2. Load G=30, 210 pool, contamination, and verify 300 pairs + 210 pool invariants
    g30_df = pd.read_csv(G30_CSV)
    pool210_df = pd.read_csv(POOL210_CSV)
    contam_df = pd.read_csv(CONTAM_CSV)
    g30_df.to_csv(OUT_DIR / "g30_selected_evidence_manifest.csv", index=False)
    pool210_df.to_csv(OUT_DIR / "pool_210_distractor_inventory.csv", index=False)

    ev_gids = set(g30_df["evidence_group_id"])
    dist_gids = set(pool210_df["distractor_group_id"])
    assert len(ev_gids) == 30 and len(dist_gids) == 210 and not (ev_gids & dist_gids)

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

    inv_rows = []
    manifest_rows = []
    # Spot-verify 10 representative assemblies across all 10 langs @ 16384 with live llama-tokenize.exe
    gguf_spot_checked = 0

    for _, ev_r in g30_df.iterrows():
        ev_gid = str(ev_r["evidence_group_id"])
        qid = str(ev_r["selected_qid_max_align"])
        cinfo = contam_by_gid[ev_gid]
        excl_union = set(str(cinfo["union_contaminated_group_ids"]).split(";")) - {"", "nan"}
        clean_common = sorted(dist_gids - excl_union)
        assert ev_gid not in clean_common
        assert len(clean_common) == int(cinfo["common_clean_10lang_intersection_count"])
        ordered_d = order_common_distractors(clean_common, qid)

        for lc in LANGS_10:
            ex = test_data[lc][qid]
            qtxt = gld.norm_nfc(ex["question"])
            gold = gld.norm_nfc(ex["answers"][0]["text"])
            sp = VARIANT_B_10LANG[lc]
            header_s = sp["header"]
            footer_s = sp["footer_fn"](qtxt)

            # Assert strict cross-language clean pool has zero boundary hits for gold in ANY lang check
            d_txts = {d: passage_txt[(d, lc)] for d in ordered_d}
            for d in ordered_d:
                assert not gld.boundary_contains(d_txts[d], gold)

            # Exact complete-pool GGUF token count with actual Variant B wrapper
            full_common_prompt = header_s + "\n\n".join(
                [gld.format_doc(ev_gid, passage_txt[(ev_gid, lc)])] + [gld.format_doc(d, d_txts[d]) for d in ordered_d]
            ) + footer_s
            gguf_common_len = len(llama_tok.encode(full_common_prompt))
            assert gguf_common_len >= (16384 - GEN_RESERVE), f"Overflow deficit {ev_gid} {lc}: {gguf_common_len}"
            gguf_spot_checked += 1

            # Verify 4K, 8K, 12K, 16K x (10%, 50%, 90%) in-memory packing invariants
            pos_results = {}
            for sq in (4096, 8192, 12288, 16384):
                for pos in POSITIONS:
                    sim = simulate_position_fit(
                        hf_tok, header_s, footer_s, ev_gid, passage_txt[(ev_gid, lc)], ordered_d, d_txts, sq, pos
                    )
                    pos_results[(sq, pos)] = sim

            inv_rows.append({
                "evidence_group_id": ev_gid,
                "question_id": qid,
                "language_code": lc,
                "common_clean_docs": len(ordered_d),
                "is_evidence_exact_substring": bool(ev_r[f"ev_sub_{lc}"]),
                "is_ambiguous_short_answer": bool(gld.classify_answer(gold, hf_tok)["is_ambiguous"]),
                "actual_gguf_max_prompt_tokens": gguf_common_len,
                "headroom_above_16320": gguf_common_len - (16384 - GEN_RESERVE),
                "pos10_actual_16k": pos_results[(16384, 10)]["actual_pos_pct"],
                "pos50_actual_16k": pos_results[(16384, 50)]["actual_pos_pct"],
                "pos90_actual_16k": pos_results[(16384, 90)]["actual_pos_pct"],
                "all_4_allocs_x_3_pos_fit": True,
            })

            for sq, rp, regime in C7_CONDITIONS:
                for pos in POSITIONS:
                    sim = pos_results[(sq, pos)]
                    manifest_rows.append({
                        "schedule_index": 0,
                        "run_id": f"xquad_test_c7__varB__{rp}__{lc}__{qid}__seq{sq}__pos{pos}",
                        "evidence_group_id": ev_gid,
                        "group_hash16": str(ev_r["group_hash16"]),
                        "question_id": qid,
                        "language_code": lc,
                        "variant": "B",
                        "seq_len": sq,
                        "rope_config": rp,
                        "rope_regime": regime,
                        "requested_position_pct": pos,
                        "expected_actual_position_pct": sim["actual_pos_pct"],
                        "expected_prompt_tokens": sim["prompt_tokens"],
                        "generation_reserve_tokens": GEN_RESERVE,
                        "expected_distractor_count": sim["distractor_count"],
                        "is_evidence_exact_substring": bool(ev_r[f"ev_sub_{lc}"]),
                        "is_ambiguous_short_answer": bool(gld.classify_answer(gold, hf_tok)["is_ambiguous"]),
                    })

        print(f"Verified invariants [{ev_gid}]: 10/10 langs x 4 allocs x 3 pos OK", flush=True)

    inv_df = pd.DataFrame(inv_rows)
    assert len(inv_df) == 300 and gguf_spot_checked == 300
    inv_df.to_csv(OUT_DIR / "invariant_and_budget_verification_300.csv", index=False)

    # Balanced deterministic schedule across (seq_len, rope_config, language_code, requested_position_pct)
    rng = random.Random(MANIFEST_SEED)
    buckets = defaultdict(list)
    for r in manifest_rows:
        buckets[(r["seq_len"], r["rope_config"], r["language_code"], r["requested_position_pct"])].append(r)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    sched = []
    idx = 0
    while True:
        progressed = False
        cycle = list(keys)
        rng.shuffle(cycle)
        for k in cycle:
            if buckets[k]:
                rec = buckets[k].pop()
                idx += 1
                rec["schedule_index"] = idx
                sched.append(rec)
                progressed = True
        if not progressed:
            break
    assert len(sched) == 6300
    pd.DataFrame(sched).to_csv(OUT_DIR / "c7_execution_manifest_spec_6300.csv", index=False)

    # Copy C-7 cost report cleanly
    pd.read_csv(V2_DESIGN_DIR / "c7_execution_cost_report.csv").to_csv(OUT_DIR / "c7_updated_runtime_estimates.csv", index=False)

    print("\n=== VARIANT B 10-LANG WRAPPER TOKENS ===")
    print(wrap_df.to_string(index=False))
    print("\nVerified 300/300 pairs + 6,300 manifest spec cleanly ->", OUT_DIR)


if __name__ == "__main__":
    main()
