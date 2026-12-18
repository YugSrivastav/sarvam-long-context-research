"""Generate editable vector SVG figures for the Sarvam-1 C-7 manuscript from verified CSVs."""

import csv
import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
ANA = ROOT / "results" / "analysis" / "final_test_6300"
OUT = Path(__file__).resolve().parent

COND_LABELS = {
    "4096_native": "4K Native",
    "8192_native": "8K Native",
    "8192_yarn_scale2": "8K YaRN",
    "12288_native": "12K Native",
    "12288_yarn_scale2": "12K YaRN",
    "16384_native": "16K Native",
    "16384_yarn_scale2": "16K YaRN",
}
COND_ORDER = list(COND_LABELS.keys())


def svg_header(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f"  <title>{html.escape(title)}</title>",
        "  <style>",
        "    text { font-family: 'Segoe UI', Arial, sans-serif; fill: #1f2937; }",
        "    .title { font-size: 15px; font-weight: 700; }",
        "    .subtitle { font-size: 11px; fill: #4b5563; }",
        "    .axis { font-size: 11px; fill: #374151; }",
        "    .small { font-size: 10px; fill: #4b5563; }",
        "    .box-title { font-size: 12px; font-weight: 700; fill: #111827; }",
        "    .box-text { font-size: 10.5px; fill: #374151; }",
        "  </style>",
        f'  <rect width="{w}" height="{h}" fill="#ffffff"/>',
    ]


def build_fig1_pipeline() -> None:
    lines = svg_header(1060, 290, "C-7 Experimental Pipeline")
    lines.append('  <text x="530" y="28" text-anchor="middle" class="title">C-7 Constructed Multi-Passage QA Pipeline (6,300 Runs; 2,700 Matched Native-YaRN Pairs)</text>')
    lines.append('  <defs><marker id="arr" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto"><polygon points="0 0, 8 3, 0 6" fill="#4b5563"/></marker></defs>')

    boxes = [
        (20, 60, 185, 175, "#eff6ff", "#3b82f6", "1. XQuAD-IN Test Split",
         ["240 aligned passage groups", "10 Indic languages", "9 writing systems", "(hi & mr share Devanagari)"]),
        (225, 60, 195, 175, "#f0fdf4", "#22c55e", "2. Partition & Filter",
         ["30 evidence groups (G=30)", "210 aligned distractor pool", "Cross-lang union filter:", "171-210 clean groups/target"]),
        (440, 60, 195, 175, "#fefce8", "#eab308", "3. GGUF Prompt Build",
         ["4K, 8K, 12K, 16K seq_len", "64-token gen reserve", "Positions: 10%, 50%, 90%", "Frozen Variant B wrappers"]),
        (655, 60, 195, 175, "#fdf2f8", "#ec4899", "4. CPU Inference (C-7)",
         ["Sarvam-1 2.53B Q4_K_M", "7 conditions x 900 = 6,300", "2,700 Native-YaRN pairs", "Verify n_ctx & freq_scale"]),
        (870, 60, 170, 175, "#f5f3ff", "#8b5cf6", "5. Scoring & Stats",
         ["Extraction v3 & Compliance v3", "EM, Token F1, U+FFFD", "All 6,300 in denominator", "G=30 bootstrap (10k reps)"]),
    ]

    for idx, (x, y, w, h, bg, stroke, ttl, body) in enumerate(boxes):
        lines.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{bg}" stroke="{stroke}" stroke-width="1.5"/>')
        lines.append(f'  <text x="{x + w/2:.1f}" y="{y + 26}" text-anchor="middle" class="box-title">{html.escape(ttl)}</text>')
        for j, b in enumerate(body):
            lines.append(f'  <text x="{x + w/2:.1f}" y="{y + 56 + j*24}" text-anchor="middle" class="box-text">{html.escape(b)}</text>')
        if idx < len(boxes) - 1:
            nx = boxes[idx + 1][0]
            lines.append(f'  <line x1="{x+w+2}" y1="{y+h/2:.1f}" x2="{nx-4}" y2="{y+h/2:.1f}" stroke="#4b5563" stroke-width="1.5" marker-end="url(#arr)"/>')

    lines.append('  <text x="530" y="266" text-anchor="middle" class="subtitle">Paired prompt hashes (2,700 pairs) isolate positional scaling at 8K, 12K, and 16K; 4K Native provides the baseline anchor.</text>')
    lines.append("</svg>")
    (OUT / "experiment_pipeline.svg").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_fig2_stability_vs_retrieval(cond_rows: dict[str, dict]) -> None:
    w, h = 1040, 440
    lines = svg_header(w, h, "Generation Stability vs Retrieval Accuracy")
    lines.append('  <text x="520" y="28" text-anchor="middle" class="title">Output Stability vs. Multi-Passage QA Retrieval Across C-7 Conditions (G = 30, 95% Bootstrap CIs)</text>')

    # Two side-by-side panels
    panels = [
        ("A. Output Stability (Language Compliance &amp; U+FFFD %)", 65, 480, 100.0, ["0%", "25%", "50%", "75%", "100%"]),
        ("B. QA Retrieval Accuracy (Token F1 &amp; Exact Match)", 575, 990, 0.45, ["0.00", "0.15", "0.30", "0.45"]),
    ]
    y_top, y_bot = 80, 340
    plot_h = y_bot - y_top

    for p_idx, (ptitle, x0, x1, ymax, yticks) in enumerate(panels):
        pw = x1 - x0
        lines.append(f'  <text x="{(x0+x1)/2:.1f}" y="60" text-anchor="middle" class="box-title">{ptitle}</text>')
        lines.append(f'  <rect x="{x0}" y="{y_top}" width="{pw}" height="{plot_h}" fill="#fafafa" stroke="#d1d5db"/>')

        # Y grid & labels
        n_ticks = len(yticks) - 1
        for i, lbl in enumerate(yticks):
            yy = y_bot - (i / n_ticks) * plot_h
            lines.append(f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
            lines.append(f'  <text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="axis">{lbl}</text>')

        slot = pw / len(COND_ORDER)
        for j, cond in enumerate(COND_ORDER):
            r = cond_rows[cond]
            cx = x0 + (j + 0.5) * slot
            lines.append(f'  <text x="{cx:.1f}" y="{y_bot+18}" text-anchor="middle" class="small">{COND_LABELS[cond]}</text>')

            if p_idx == 0:
                # Bar 1: Language compliance (%)
                lc = 100.0 * float(r["acceptable_lc_rate"])
                lc_lo = 100.0 * float(r["acceptable_lc_ci95_low"])
                lc_hi = 100.0 * float(r["acceptable_lc_ci95_high"])
                ufffd = float(r["ufffd_raw_pct"])
                bh = (lc / ymax) * plot_h
                bx = cx - 18
                lines.append(f'  <rect x="{bx:.1f}" y="{y_bot-bh:.1f}" width="16" height="{bh:.1f}" fill="#2563eb"/>')
                # CI whisker
                ylo = y_bot - (lc_lo / ymax) * plot_h
                yhi = y_bot - (lc_hi / ymax) * plot_h
                lines.append(f'  <line x1="{bx+8:.1f}" y1="{ylo:.1f}" x2="{bx+8:.1f}" y2="{yhi:.1f}" stroke="#1e3a8a" stroke-width="1.5"/>')
                # Bar 2: U+FFFD (%)
                uh = (ufffd / ymax) * plot_h
                ux = cx + 2
                lines.append(f'  <rect x="{ux:.1f}" y="{y_bot-uh:.1f}" width="16" height="{uh:.1f}" fill="#dc2626"/>')
                lines.append(f'  <text x="{bx+8:.1f}" y="{min(yhi, y_bot-bh)-5:.1f}" text-anchor="middle" class="small">{lc:.1f}</text>')
            else:
                # Bar 1: F1
                f1 = float(r["f1_mean"])
                f1_lo = float(r["f1_ci95_low"])
                f1_hi = float(r["f1_ci95_high"])
                em = float(r["em_mean"])
                fh = (f1 / ymax) * plot_h
                fx = cx - 18
                lines.append(f'  <rect x="{fx:.1f}" y="{y_bot-fh:.1f}" width="16" height="{fh:.1f}" fill="#059669"/>')
                ylo = y_bot - (f1_lo / ymax) * plot_h
                yhi = y_bot - (f1_hi / ymax) * plot_h
                lines.append(f'  <line x1="{fx+8:.1f}" y1="{ylo:.1f}" x2="{fx+8:.1f}" y2="{yhi:.1f}" stroke="#064e3b" stroke-width="1.5"/>')
                # Bar 2: EM
                eh = (em / ymax) * plot_h
                ex = cx + 2
                lines.append(f'  <rect x="{ex:.1f}" y="{y_bot-eh:.1f}" width="16" height="{eh:.1f}" fill="#d97706"/>')
                lines.append(f'  <text x="{fx+8:.1f}" y="{min(yhi, y_bot-fh)-5:.1f}" text-anchor="middle" class="small">{f1:.3f}</text>')

    # Legends
    lines.append('  <rect x="130" y="385" width="12" height="12" fill="#2563eb"/><text x="148" y="395" class="axis">Language Compliance % (95% CI)</text>')
    lines.append('  <rect x="350" y="385" width="12" height="12" fill="#dc2626"/><text x="368" y="395" class="axis">Raw U+FFFD Incidence %</text>')
    lines.append('  <rect x="635" y="385" width="12" height="12" fill="#059669"/><text x="653" y="395" class="axis">Token F1 (95% CI)</text>')
    lines.append('  <rect x="795" y="385" width="12" height="12" fill="#d97706"/><text x="813" y="395" class="axis">Exact Match (EM)</text>')
    lines.append('  <text x="520" y="424" text-anchor="middle" class="subtitle">YaRN at 12K-16K raises compliance and substantially reduces U+FFFD, yet F1/EM remain near floor.</text>')
    lines.append("</svg>")
    (OUT / "qa_results_by_context.svg").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_fig3_position_by_condition(pos_rows: dict[tuple[str, int], dict]) -> None:
    w, h = 1040, 440
    lines = svg_header(w, h, "Evidence Position x Condition F1")
    lines.append('  <text x="520" y="28" text-anchor="middle" class="title">Evidence Position x Condition Token F1 (10%, 50%, 90%; G = 30 Clustered 95% CIs)</text>')

    x0, x1, y_top, y_bot = 75, 995, 70, 340
    pw, plot_h = x1 - x0, y_bot - y_top
    ymax = 0.55
    lines.append(f'  <rect x="{x0}" y="{y_top}" width="{pw}" height="{plot_h}" fill="#fafafa" stroke="#d1d5db"/>')

    for i in range(6):
        val = i * 0.10
        yy = y_bot - (val / ymax) * plot_h
        lines.append(f'  <line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        lines.append(f'  <text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="axis">{val:.2f}</text>')

    colors = {10: "#6366f1", 50: "#0ea5e9", 90: "#10b981"}
    slot = pw / len(COND_ORDER)
    for j, cond in enumerate(COND_ORDER):
        cx = x0 + (j + 0.5) * slot
        lines.append(f'  <text x="{cx:.1f}" y="{y_bot+20}" text-anchor="middle" class="axis">{COND_LABELS[cond]}</text>')
        for k, pos in enumerate((10, 50, 90)):
            r = pos_rows[(cond, pos)]
            f1 = float(r["f1_mean"])
            lo = float(r["f1_ci95_low"])
            hi = float(r["f1_ci95_high"])
            bx = cx + (k - 1) * 24 - 9
            bh = (f1 / ymax) * plot_h
            lines.append(f'  <rect x="{bx:.1f}" y="{y_bot-bh:.1f}" width="18" height="{bh:.1f}" fill="{colors[pos]}"/>')
            ylo = y_bot - (lo / ymax) * plot_h
            yhi = y_bot - (hi / ymax) * plot_h
            lines.append(f'  <line x1="{bx+9:.1f}" y1="{ylo:.1f}" x2="{bx+9:.1f}" y2="{yhi:.1f}" stroke="#111827" stroke-width="1.3"/>')
            if f1 >= 0.04:
                lines.append(f'  <text x="{bx+9:.1f}" y="{yhi-5:.1f}" text-anchor="middle" class="small">{f1:.2f}</text>')

    lines.append('  <rect x="310" y="385" width="12" height="12" fill="#6366f1"/><text x="328" y="395" class="axis">10% (Beginning)</text>')
    lines.append('  <rect x="470" y="385" width="12" height="12" fill="#0ea5e9"/><text x="488" y="395" class="axis">50% (Middle)</text>')
    lines.append('  <rect x="615" y="385" width="12" height="12" fill="#10b981"/><text x="633" y="395" class="axis">90% (End / Recency)</text>')
    lines.append('  <text x="520" y="424" text-anchor="middle" class="subtitle">Monotonic 90% &gt; 50% &gt; 10% recency holds in 4K Native, 8K Native, and 8K YaRN; 12K-16K collapse across all positions.</text>')
    lines.append("</svg>")
    (OUT / "evidence_position_results.svg").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cond_rows = {
        r["condition"]: r
        for r in csv.DictReader((ANA / "per_condition_metrics.csv").open(encoding="utf-8"))
    }
    pos_rows = {
        (r["condition"], int(r["requested_position_pct"])): r
        for r in csv.DictReader((ANA / "evidence_position_comparison.csv").open(encoding="utf-8"))
        if r["condition"] != "ALL"
    }
    build_fig1_pipeline()
    build_fig2_stability_vs_retrieval(cond_rows)
    build_fig3_position_by_condition(pos_rows)
    print("GENERATED_FIGURES_OK")


if __name__ == "__main__":
    main()
