"""Read-only progress and runtime throughput summary for the 6,300-run C-7 campaign."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "results" / "inference" / "final_test_6300" / "runs_manifest.csv"

C7_CONDITIONS = [
    (4096, "native"),
    (8192, "native"),
    (8192, "yarn_scale2"),
    (12288, "native"),
    (12288, "yarn_scale2"),
    (16384, "native"),
    (16384, "yarn_scale2"),
]
PLANNED_PER_CONDITION = 900


def mean_col(rows: list[dict], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if r.get(key)]
    return (sum(vals) / len(vals)) if vals else None


def summarize_manifest(manifest_path: Path) -> None:
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}")

    seen_ok: dict[str, dict] = {}
    error_rows = 0
    total_retries = 0
    last_ts = ""

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            total_retries += int(row.get("retry_count") or 0)
            ts = row.get("timestamp_utc") or ""
            if ts > last_ts:
                last_ts = ts
            if row.get("errors"):
                error_rows += 1
                continue
            rid = row["run_id"]
            if rid not in seen_ok:
                seen_ok[rid] = row

    by_cond: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in seen_ok.values():
        key = (int(row["configured_context_allocation"]), row["rope_config"])
        by_cond[key].append(row)

    total_planned = PLANNED_PER_CONDITION * len(C7_CONDITIONS)
    done = len(seen_ok)
    print(f"Completed: {done} / {total_planned} ({100.0 * done / total_planned:.2f}%)")
    print(f"Errors: {error_rows} | Retries: {total_retries} | Last UTC: {last_ts or 'none'}")
    print()
    print(f"{'Condition':<20} {'Done':>10} {'Wall(s)':>9} {'PP t/s':>9} {'TG t/s':>9} {'Rem(h)':>9}")
    print("-" * 71)

    est_rem_hours = 0.0
    for seq_len, rope in C7_CONDITIONS:
        rows = by_cond.get((seq_len, rope), [])
        n = len(rows)
        rem = max(0, PLANNED_PER_CONDITION - n)
        if n:
            wall = mean_col(rows, "runtime_wall_sec") or 0.0
            pp = mean_col(rows, "prompt_tok_per_sec")
            tg = mean_col(rows, "eval_tok_per_sec")
            rem_h = (rem * wall) / 3600.0
            est_rem_hours += rem_h
            pp_s = f"{pp:.2f}" if pp is not None else "n/a"
            tg_s = f"{tg:.2f}" if tg is not None else "n/a"
            print(f"{f'{seq_len}_{rope}':<20} {f'{n}/{PLANNED_PER_CONDITION}':>10} {wall:>9.1f} {pp_s:>9} {tg_s:>9} {rem_h:>9.2f}")
        else:
            print(f"{f'{seq_len}_{rope}':<20} {f'0/{PLANNED_PER_CONDITION}':>10} {'n/a':>9} {'n/a':>9} {'n/a':>9} {'n/a':>9}")

    print("-" * 71)
    print(f"Estimated remaining wall time (single runner): {est_rem_hours:.2f} h ({est_rem_hours / 24.0:.2f} days)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Report read-only runtime progress for final_test_6300.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    summarize_manifest(args.manifest)


if __name__ == "__main__":
    main()
