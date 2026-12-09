"""Generate ACS 2-column publication figure for the ATMOS Agentic Visual-Loop Benchmark.

Produces ``benchmarks/figures/agent_visual_loop_benchmark.png`` (600 DPI) and ``.pdf``
from ``benchmarks/agent_eval/results.json`` using calm academic styling (no Orange+Navy).
Panel (b) plots strictly zero-overhead API-measured tokens (Gemini API ``usageMetadata``)
for both Track A and Track B so harness-cached CLI totals are never mixed onto the same axis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[1]
PROTOCOL_PATH = EVAL_DIR / "protocol.json"

# Calm academic palette (cool gray / burgundy / teal — zero Orange+Navy)
COND_COLORS = {
    "blind": "#8E9AAF",
    "imperative_raw": "#9E475B",
    "atmos_visual_loop": "#2A8C82",
}
COND_LABELS = {
    "blind": "Blind (Text Only)",
    "imperative_raw": "Imperative + Raw PNG",
    "atmos_visual_loop": "ATMOS Visual-Loop",
}
MODEL_SHORT = {
    "gemini-3.1-flash-lite": "Gemini 3.1\nFlash-Lite",
    "claude-haiku": "Claude\nHaiku",
    "claude-sonnet": "Claude\nSonnet*",
}


def plot_agent_benchmark(
    results_path: Path,
    out_png: Path,
    out_pdf: Path | None = None,
    protocol_path: Path | None = None,
) -> None:
    data = json.loads(Path(results_path).read_text(encoding="utf-8"))
    proto_p = protocol_path if protocol_path is not None else PROTOCOL_PATH
    proto = json.loads(proto_p.read_text(encoding="utf-8")) if proto_p.is_file() else {}
    f1_thresh = float(proto.get("kill_criteria", {}).get("kc1_lightweight_atmos_min_f1", 0.90))

    summary = data["summary"]
    track_a = summary.get("track_a", [])
    track_b = summary.get("track_b", [])

    seen_models: list[str] = []
    for preferred in ("gemini-3.1-flash-lite", "claude-haiku", "claude-sonnet"):
        if any(r["model_id"] == preferred and r.get("n_valid", 0) > 0 for r in track_a):
            seen_models.append(preferred)
    for r in track_a:
        if r["model_id"] not in seen_models and r.get("n_valid", 0) > 0:
            seen_models.append(r["model_id"])

    if not seen_models:
        raise ValueError("No valid Track A results found in results JSON.")

    a_map = {(r["model_id"], r["condition"]): r for r in track_a}
    b_map = {(r["model_id"], r["condition"]): r for r in track_b}

    api_model = next(
        (
            m
            for m in seen_models
            if any(
                a_map.get((m, c), {}).get("token_source") == "gemini_api_measured"
                for c in ("blind", "imperative_raw", "atmos_visual_loop")
            )
        ),
        seen_models[0],
    )

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.0,
        "axes.titlesize": 8.2,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.75), dpi=600)
    conds = ["blind", "imperative_raw", "atmos_visual_loop"]
    x_all = np.arange(len(seen_models))
    width = 0.27

    # Panel (a): Track A Defect Detection F1
    ax0 = axes[0]
    for ci, cond in enumerate(conds):
        for mi, m in enumerate(seen_models):
            row = a_map.get((m, cond), {})
            val = row.get("f1")
            xpos = x_all[mi] + (ci - 1) * width
            if val is None:
                if row.get("n_total", 0) > 0:
                    ax0.text(xpos, 0.04, "cap", ha="center", va="bottom", fontsize=5.2, color="#6B7280", rotation=90)
                continue
            v = float(val)
            partial = row.get("n_valid", 0) < row.get("n_total", 0)
            bar = ax0.bar(
                xpos,
                v,
                width=width * 0.84,
                color=COND_COLORS[cond],
                edgecolor="#1F2937",
                linewidth=0.45,
                hatch="///" if partial else None,
            )[0]
            lbl = f"{v:.2f}*" if partial else f"{v:.2f}"
            ax0.text(
                bar.get_x() + bar.get_width() * 0.5,
                v + 0.025,
                lbl,
                ha="center",
                va="bottom",
                fontsize=5.2,
                color="#1F2937",
            )
    ax0.axhline(f1_thresh, color="#2A8C82", linestyle="--", linewidth=0.8, alpha=0.75)
    ax0.set_ylim(0.0, 1.18)
    ax0.set_xticks(x_all)
    ax0.set_xticklabels([MODEL_SHORT.get(m, m) for m in seen_models])
    ax0.set_ylabel("Defect Detection F1")
    ax0.set_title("(a) Track A: Structure QA F1", loc="left", fontweight="bold")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)

    # Panel (b): Exact Zero-Overhead API-Measured Median Total Tokens (Track A & Track B)
    ax1 = axes[1]
    track_groups = [("Track A\n(QA)", a_map), ("Track B\n(Figures)", b_map)]
    x_trk = np.arange(len(track_groups))
    plotted_toks: list[float] = []
    for gi, (_glbl, tmap) in enumerate(track_groups):
        imp_v = tmap.get((api_model, "imperative_raw"), {}).get("median_total_tokens")
        atm_v = tmap.get((api_model, "atmos_visual_loop"), {}).get("median_total_tokens")
        for ci, cond in enumerate(conds):
            val = tmap.get((api_model, cond), {}).get("median_total_tokens")
            if val is None or float(val) <= 0:
                continue
            v = float(val)
            plotted_toks.append(v)
            bar = ax1.bar(
                x_trk[gi] + (ci - 1) * width,
                v,
                width=width * 0.84,
                color=COND_COLORS[cond],
                edgecolor="#1F2937",
                linewidth=0.45,
            )[0]
            lbl = f"{v/1000:.1f}k" if v >= 1000 else f"{int(round(v))}"
            ax1.text(
                bar.get_x() + bar.get_width() * 0.5,
                v * 1.12,
                lbl,
                ha="center",
                va="bottom",
                fontsize=5.4,
                color="#1F2937",
            )
        if imp_v and atm_v and float(atm_v) > 0:
            ratio = float(imp_v) / float(atm_v)
            ax1.annotate(
                f"{ratio:.1f}x",
                xy=(x_trk[gi] + width, float(atm_v) * 1.65),
                xytext=(x_trk[gi] + width, float(imp_v) * 1.15),
                ha="center",
                va="bottom",
                fontsize=6.0,
                fontweight="bold",
                color="#2A8C82",
                arrowprops={"arrowstyle": "->", "color": "#2A8C82", "lw": 0.85},
            )
    ax1.set_yscale("log")
    lo_y = max(150.0, min(plotted_toks) * 0.55) if plotted_toks else 200.0
    hi_y = max(22000.0, max(plotted_toks) * 2.8) if plotted_toks else 25000.0
    ax1.set_ylim(lo_y, hi_y)
    ax1.set_xticks(x_trk)
    ax1.set_xticklabels([g[0] for g in track_groups])
    ax1.set_ylabel("Exact API Tokens / Task (Log)")
    ax1.set_title("(b) Token Footprint (Flash-Lite)", loc="left", fontweight="bold")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)

    # Panel (c): Track B Publication Figure Composition Score
    ax2 = axes[2]
    for ci, cond in enumerate(conds):
        for mi, m in enumerate(seen_models):
            row = b_map.get((m, cond), {})
            val = row.get("mean_score")
            xpos = x_all[mi] + (ci - 1) * width
            if val is None:
                if row.get("n_total", 0) > 0:
                    ax2.text(xpos, 0.04, "cap", ha="center", va="bottom", fontsize=5.2, color="#6B7280", rotation=90)
                continue
            v = float(val)
            bar = ax2.bar(
                xpos,
                v,
                width=width * 0.84,
                color=COND_COLORS[cond],
                edgecolor="#1F2937",
                linewidth=0.45,
            )[0]
            lbl = "1.0" if abs(v - 1.0) < 1e-3 else f"{v:.2f}"
            ax2.text(
                bar.get_x() + bar.get_width() * 0.5,
                v + 0.025,
                lbl,
                ha="center",
                va="bottom",
                fontsize=5.3,
                color="#1F2937",
            )
    ax2.set_ylim(0.0, 1.18)
    ax2.set_xticks(x_all)
    ax2.set_xticklabels([MODEL_SHORT.get(m, m) for m in seen_models])
    ax2.set_ylabel("Mean Composition Score")
    ax2.set_title("(c) Track B: Figure Composition", loc="left", fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)

    legend_handles = [
        Patch(facecolor=COND_COLORS[c], edgecolor="#1F2937", linewidth=0.5, label=COND_LABELS[c])
        for c in conds
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    if out_pdf is not None:
        out_pdf = Path(out_pdf)
        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plot ATMOS Agentic Visual-Loop Benchmark figure.")
    ap.add_argument("--results", type=Path, default=EVAL_DIR / "results.json")
    ap.add_argument("--out-png", type=Path, default=REPO_ROOT / "benchmarks" / "figures" / "agent_visual_loop_benchmark.png")
    ap.add_argument("--out-pdf", type=Path, default=REPO_ROOT / "benchmarks" / "figures" / "agent_visual_loop_benchmark.pdf")
    args = ap.parse_args(argv)
    plot_agent_benchmark(args.results, args.out_png, args.out_pdf)
    print(f"Wrote {args.out_png} and {args.out_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
