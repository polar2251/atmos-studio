"""Generate publication-grade ACS 2-column benchmark figure from results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Exact ACS publication figure rcParams (Word.md), fixed 7.0 in double-column width
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 5.8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.2,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

SINGLE = 3.25
DOUBLE = 7.0

# Calm academic palette (no Orange+Navy co-primary)
FOREST_GREEN = "#1E7A56"
SLATE_BLUE = "#356996"
BURGUNDY = "#A63A50"
PLUM = "#6E5A8E"
TEAL = "#2B8C9E"
COOL_GRAY = "#7A828A"


def _add_panel_label(ax: Any, label: str) -> None:
    ax.text(-0.14, 1.03, label, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def _iqr_yerr(rows: list[dict[str, Any]], stats_key: str, val_key: str, scale: float = 1.0) -> np.ndarray:
    vals = np.array([float(r[val_key]) * scale for r in rows], dtype=float)
    q25 = np.array([float((r.get(stats_key) or {}).get("q25_ms", r[val_key])) * scale for r in rows], dtype=float)
    q75 = np.array([float((r.get(stats_key) or {}).get("q75_ms", r[val_key])) * scale for r in rows], dtype=float)
    lo = np.maximum(0.0, vals - q25)
    hi = np.maximum(0.0, q75 - vals)
    return np.vstack([lo, hi])


def plot_benchmarks(results_path: Path, out_dir: Path) -> tuple[Path, Path]:
    data = json.loads(results_path.read_text(encoding="utf-8"))
    atomistic = data.get("atomistic_scaling", [])
    lips = data.get("lips_scaling", [])
    polyhedra = data.get("polyhedra_scaling", [])
    mc = data.get("volumetric_mc_scaling", {})
    cycles = data.get("blender_cycles")
    ext = data.get("external_comparison")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 5.4), layout="constrained")
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel (a): Atomistic & Polyhedra Scaling with IQR error bars
    n_cu = np.array([r["n_atoms"] for r in atomistic], dtype=float)
    vp_key = "from_neutral_ms" if (atomistic and "from_neutral_ms" in atomistic[0]) else "viewport_scene_ms"
    t_vp = np.array([r[vp_key] for r in atomistic], dtype=float)
    t_bond = np.array([r["bonds_ms"] for r in atomistic], dtype=float)
    ax_a.errorbar(
        n_cu, t_vp, yerr=_iqr_yerr(atomistic, "from_neutral_stats", vp_key),
        fmt="-o", color=SLATE_BLUE, elinewidth=0.6, capsize=1.8, label="Cu ViewportScene", zorder=3,
    )
    ax_a.errorbar(
        n_cu, t_bond, yerr=_iqr_yerr(atomistic, "bonds_stats", "bonds_ms"),
        fmt="-s", color=FOREST_GREEN, elinewidth=0.6, capsize=1.8, label="Cu bond detection", zorder=3,
    )
    if lips:
        n_li = np.array([r["n_atoms"] for r in lips], dtype=float)
        li_key = "from_neutral_ms" if "from_neutral_ms" in lips[0] else "viewport_scene_ms"
        t_li = np.array([r[li_key] for r in lips], dtype=float)
        ax_a.errorbar(
            n_li, t_li, yerr=_iqr_yerr(lips, "from_neutral_stats", li_key),
            fmt="-^", color=TEAL, elinewidth=0.6, capsize=1.8, label="LiPS MD ViewportScene", zorder=3,
        )
    if polyhedra:
        n_ba = np.array([r["n_atoms"] for r in polyhedra], dtype=float)
        t_poly = np.array([r["polyhedra_ms"] for r in polyhedra], dtype=float)
        ax_a.errorbar(
            n_ba, t_poly, yerr=_iqr_yerr(polyhedra, "stats", "polyhedra_ms"),
            fmt="-D", color=BURGUNDY, elinewidth=0.6, capsize=1.8, label=r"BaTiO$_3$ polyhedra", zorder=3,
        )
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")

    # Fit empirical power-law exponent on Cu ViewportScene for N >= 864
    mask_fit = n_cu >= 800
    if np.sum(mask_fit) >= 2:
        slope, intercept = np.polyfit(np.log10(n_cu[mask_fit]), np.log10(t_vp[mask_fit]), 1)
        x_fit = np.array([600.0, 115000.0])
        y_fit = 10.0 ** (intercept + slope * np.log10(x_fit))
        ax_a.loglog(x_fit, y_fit, "--", color=COOL_GRAY, linewidth=0.75, label=rf"Fit $\propto N^{{{slope:.2f}}}$")

    ax_a.axhline(60.0, linestyle=":", color=PLUM, linewidth=0.75, label="23k Cu gate (60 ms)")
    ax_a.set_xlabel("Number of atoms, $N$")
    ax_a.set_ylabel("Wall-clock time (ms)")
    ax_a.set_ylim(0.4, max(5000.0, float(np.max(t_vp)) * 30.0))
    ax_a.legend(loc="upper left", ncol=2, fontsize=5.3, columnspacing=0.8)
    _add_panel_label(ax_a, "(a)")

    # Panel (b): Volumetric Marching Cubes Scaling with IQR error bars
    analytic = mc.get("analytic_grids", [])
    if analytic:
        max_mc = max(float(r["extract_ms"]) for r in analytic)
        for fname, color, marker, lbl in (
            ("multi_lobe", TEAL, "o", "Multi-lobe field"),
            ("schwarz_p", BURGUNDY, "s", "Dense Schwarz-P"),
        ):
            sub = [r for r in analytic if r["field"] == fname]
            if sub:
                xs = np.array([r["grid_n"] for r in sub], dtype=float)
                ys = np.array([r["extract_ms"] for r in sub], dtype=float)
                ax_b.errorbar(
                    xs, ys, yerr=_iqr_yerr(sub, "stats", "extract_ms"),
                    fmt=f"-{marker}", color=color, elinewidth=0.6, capsize=1.8, label=lbl, zorder=3,
                )
        ax_b.axhline(500.0, linestyle="--", color=COOL_GRAY, linewidth=0.8, label="Kill limit (500 ms)")
        ax_b.vlines(150.0, 0.0, 500.0, linestyles=":", colors=PLUM, linewidth=0.9, label=r"150$^3$ target")
        ax_b.set_xlabel("Cubic grid dimension, $N_g$ ($N_g^3$ voxels)")
        ax_b.set_ylabel("Marching Cubes time (ms)")
        ax_b.set_ylim(0.0, max(760.0, max_mc * 1.32))
        ax_b.legend(loc="upper left", ncol=2, fontsize=5.4, columnspacing=0.9)
    else:
        ax_b.text(0.5, 0.5, "No Marching Cubes data", ha="center", va="center", transform=ax_b.transAxes)
        ax_b.set_axis_off()
    _add_panel_label(ax_b, "(b)")

    # Panel (c): Suite B — Cold CLI vs Warm Cycles Daemon (Composite Scene)
    if isinstance(cycles, dict) and "warm_daemon" in cycles:
        wd = cycles["warm_daemon"]
        cold = cycles["cold_cli"]
        orb = wd["views_1_to_9_orbit_stats"]

        cold_med = float(cold["median_ms"])
        cold_q25 = float(cold.get("q25_ms", cold_med))
        cold_q75 = float(cold.get("q75_ms", cold_med))
        boot_v0 = float(wd["startup_ms"]) + float(wd["view_0_build_bvh_render_ms"])
        orb_med = float(orb["median_ms"])
        orb_q25 = float(orb.get("q25_ms", orb_med))
        orb_q75 = float(orb.get("q75_ms", orb_med))

        v0_runs = []
        if wd.get("startup_stats") and wd.get("view_0_stats"):
            s_runs = wd["startup_stats"].get("runs_ms", [])
            v_runs = wd["view_0_stats"].get("runs_ms", [])
            v0_runs = [a + b for a, b in zip(s_runs, v_runs)]
        if len(v0_runs) >= 2:
            boot_q25, boot_q75 = np.percentile(np.asarray(v0_runs, dtype=float), [25.0, 75.0])
        else:
            boot_q25, boot_q75 = boot_v0, boot_v0

        n_cold = len(cold.get("runs_ms", [])) or 5
        n_warm_sess = int(cycles.get("warm_repeats", 1))
        n_orb = len(orb.get("runs_ms", [])) or 9
        labels = [
            f"Cold CLI\n(per view, n={n_cold})",
            f"Warm daemon\n(boot+v0, n={n_warm_sess})",
            f"Warm daemon\n(orbit 1–9, n={n_orb})",
        ]
        vals = [cold_med, boot_v0, orb_med]
        yerr_low = [max(0.0, cold_med - cold_q25), max(0.0, boot_v0 - float(boot_q25)), max(0.0, orb_med - orb_q25)]
        yerr_high = [max(0.0, cold_q75 - cold_med), max(0.0, float(boot_q75) - boot_v0), max(0.0, orb_q75 - orb_med)]
        cols = [COOL_GRAY, SLATE_BLUE, FOREST_GREEN]
        xs = np.arange(len(labels))

        bars = ax_c.bar(xs, vals, width=0.50, color=cols, edgecolor="#222222", linewidth=0.5, zorder=2)
        for xi, val, el, eh in zip(xs, vals, yerr_low, yerr_high):
            if el > 0.0 or eh > 0.0:
                ax_c.errorbar([xi], [val], yerr=[[el], [eh]], fmt="none", ecolor="#222222", elinewidth=0.8, capsize=2.5, zorder=3)

        # Overlay raw individual runs
        rng = np.random.default_rng(0)
        raw_pts_list = [cold.get("runs_ms", []), v0_runs, orb.get("runs_ms", [])]
        for xi, raw_pts in enumerate(raw_pts_list):
            if raw_pts:
                jitter = rng.uniform(-0.10, 0.10, size=len(raw_pts))
                ax_c.scatter(np.full(len(raw_pts), xi) + jitter, raw_pts, s=6, color="#111111", alpha=0.60, zorder=4)

        bar_tops = [
            max([v + eh] + [float(p) for p in rpts])
            for v, eh, rpts in zip(vals, yerr_high, raw_pts_list)
        ]
        top_ref = max(bar_tops)
        for idx_b, (bar, val, b_top) in enumerate(zip(bars, vals, bar_tops)):
            if idx_b == 0:
                txt = f"{val:.0f} ms\n(1.0x)"
            elif idx_b == 1:
                txt = f"{val:.0f} ms\n(1st view)"
            else:
                txt = f"{val:.0f} ms\n({wd['per_orbit_speedup_vs_cold']:.1f}x)"
            ax_c.text(bar.get_x() + bar.get_width() * 0.5, b_top + top_ref * 0.03, txt, ha="center", va="bottom", fontsize=5.8)

        ax_c.set_xticks(xs)
        ax_c.set_xticklabels(labels, fontsize=5.6)
        ax_c.set_ylabel("Cycles render latency (ms)")
        ax_c.set_ylim(0.0, top_ref * 1.28)
    else:
        ax_c.text(0.5, 0.5, "Blender Cycles data unavailable", ha="center", va="center", transform=ax_c.transAxes)
        ax_c.set_axis_off()
    _add_panel_label(ax_c, "(c)")

    # Panel (d): Suite C — 10-Orbit Total Runtime (Modality-Grouped with IQR Error Bars & Hollow Partial Markers)
    if isinstance(ext, dict) and ext.get("scenes"):
        scenes = ext["scenes"]
        x_pos = np.arange(len(scenes), dtype=float)
        # Visual separation across modalities: Raster (left), Ray-Traced (center), 2D CPU (right)
        tool_specs = [
            ("atmos_opengl", "ATMOS GL (GPU)", FOREST_GREEN, "o", -0.27),
            ("ovito_opengl", "OVITO GL (GPU)", TEAL, "o", -0.17),
            ("atmos_cycles", "ATMOS Cycles (OPTIX)", SLATE_BLUE, "D", -0.02),
            ("ovito_tachyon", "OVITO Tachyon (CPU)", BURGUNDY, "D", 0.08),
            ("ase_matplotlib", "ASE 2D (CPU)", COOL_GRAY, "^", 0.24),
        ]
        for idx_div in range(len(scenes) - 1):
            ax_d.axvline(idx_div + 0.5, linestyle="-", linewidth=0.45, color="#D8DCE0", zorder=0)

        all_vals: list[float] = []
        for t_key, t_lbl, t_col, marker, dx in tool_specs:
            xs_full: list[float] = []
            ys_full: list[float] = []
            lo_full: list[float] = []
            hi_full: list[float] = []
            xs_part: list[float] = []
            ys_part: list[float] = []
            lo_part: list[float] = []
            hi_part: list[float] = []

            for s_i, sc_row in enumerate(scenes):
                t_res = sc_row.get("tools", {}).get(t_key, {})
                if t_res.get("status") == "ok" and "warm_10_orbit" in t_res:
                    w10 = t_res["warm_10_orbit"]
                    st10 = w10.get("total_10_views_stats", {})
                    val_s = float(w10["total_10_views_ms"]) / 1000.0
                    q25_s = float(st10.get("q25_ms", w10["total_10_views_ms"])) / 1000.0
                    q75_s = float(st10.get("q75_ms", w10["total_10_views_ms"])) / 1000.0
                    el = max(0.0, val_s - q25_s)
                    eh = max(0.0, q75_s - val_s)
                    all_vals.append(val_s)
                    is_partial = (t_key == "ase_matplotlib") or bool(t_res.get("capability_note"))
                    if is_partial:
                        xs_part.append(float(s_i) + dx)
                        ys_part.append(val_s)
                        lo_part.append(el)
                        hi_part.append(eh)
                    else:
                        xs_full.append(float(s_i) + dx)
                        ys_full.append(val_s)
                        lo_full.append(el)
                        hi_full.append(eh)

            if xs_full:
                ax_d.errorbar(
                    xs_full, ys_full, yerr=[lo_full, hi_full],
                    fmt=marker, color=t_col, markeredgecolor="#222222", markeredgewidth=0.45,
                    markersize=4.4, elinewidth=0.6, capsize=1.6, label=t_lbl, zorder=3,
                )
            if xs_part:
                ax_d.errorbar(
                    xs_part, ys_part, yerr=[lo_part, hi_part],
                    fmt=marker, color=t_col, markerfacecolor="none", markeredgecolor=t_col,
                    markeredgewidth=0.95, markersize=4.6, elinewidth=0.6, capsize=1.6,
                    label="ASE 2D (CPU, partial)" if not xs_full else None, zorder=3,
                )

        # Annotate ASE missing / timed-out points cleanly in left-half upper area (clear of upper-right legend)
        for s_i, sc_row in enumerate(scenes):
            ase_res = sc_row.get("tools", {}).get("ase_matplotlib", {})
            st = ase_res.get("status", "")
            if st and st != "ok":
                note = "TO: >180s" if "warm_timed_out" in st else "TO: >45s/f"
                ax_d.text(float(s_i) + 0.24, 110.0, note, ha="center", va="bottom", fontsize=5.0, color=COOL_GRAY, rotation=90)

        if all_vals:
            ax_d.set_yscale("log")
            ax_d.grid(axis="y", linestyle=":", linewidth=0.45, color="#CCCCCC", zorder=1)
            label_map = {
                "cu_108": "Cu\n108",
                "cu_13500": "Cu\n13.5k",
                "cu_108000": "Cu\n108k",
                "batio3_2560": "BaTiO$_3$\n2.56k",
                "co_pt111_chgdiff": "CO/Pt(111)\n$\\Delta\\rho$",
            }
            ax_d.set_xticks(x_pos)
            ax_d.set_xticklabels([label_map.get(s["id"], s["id"]) for s in scenes], fontsize=5.6)
            ax_d.set_xlim(-0.5, len(scenes) - 0.5)
            ax_d.set_ylabel("10-orbit subprocess time (s)")
            ax_d.set_ylim(0.5, max(1600.0, max(all_vals) * 15.0))
            ax_d.legend(loc="upper right", ncol=2, fontsize=5.0, columnspacing=0.6, handletextpad=0.3)
        else:
            ax_d.text(0.5, 0.5, "External tool runs skipped", ha="center", va="center", transform=ax_d.transAxes)
            ax_d.set_axis_off()
    else:
        ax_d.text(0.5, 0.5, "External comparison unavailable", ha="center", va="center", transform=ax_d.transAxes)
        ax_d.set_axis_off()
    _add_panel_label(ax_d, "(d)")

    pdf_path = out_dir / "benchmark_performance.pdf"
    png_path = out_dir / "benchmark_performance.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    return pdf_path, png_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot ATMOS benchmark results in ACS style.")
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parent / "results.json")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "figures")
    args = parser.parse_args(argv)
    pdf_p, png_p = plot_benchmarks(args.input, args.out_dir)
    print(f"Saved -> {pdf_p} and {png_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
