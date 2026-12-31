"""Generate ACS JCIM publication Figures 1-4 for ATMOS Studio v1.0.0.

All quantitative values in Figures 2 and 4 are loaded/computed directly from
live OpenGL 3.3 + Blender 5.2.3 Cycles parity runs and benchmarks/results.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import matplotlib as mpl
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos_studio.cli import find_blender_executable
from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport
from atmos_studio.viewport3d import ViewportScene, preset_to_quat
from benchmarks.plot_benchmarks import plot_benchmarks
from tests.test_viewport_cycles_parity import (
    _apply_msaa_surface_format,
    _build_parity_cases,
    _compute_mask_metrics,
    _get_qapp,
)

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
    "legend.fontsize": 6,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.0,
    "lines.markersize": 3,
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
    "legend.handlelength": 1.5,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

DOUBLE = 7.0  # in

# Calm academic palette (zero Orange+Navy co-primary)
FOREST_GREEN = "#1E7A56"
SLATE_BLUE = "#356996"
BURGUNDY = "#A63A50"
PLUM = "#6E5A8E"
TEAL = "#2B8C9E"
COOL_GRAY = "#7A828A"
INK = "#1E242B"
MUTED_INK = "#4B5563"
BORDER_LIGHT = "#CBD5E1"
BG_TINT = "#F7F9FB"


def _draw_card(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    title: str,
    body_lines: list[str],
    accent: str = INK,
    fill: str = "#FFFFFF",
    header_h: float = 0.25,
    title_color: str = INK,
    emphasized: bool = False,
) -> None:
    edge_col = accent if emphasized else INK
    lw = 0.95 if emphasized else 0.70
    outer = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.04",
        linewidth=lw,
        edgecolor=edge_col,
        facecolor=fill,
        zorder=2,
    )
    ax.add_patch(outer)
    # Crisp hairline divider under header (no pastel box fills, restrained academic style)
    ax.plot(
        [x + 0.04, x + w - 0.04],
        [y + h - header_h, y + h - header_h],
        color=edge_col if emphasized else BORDER_LIGHT,
        linewidth=0.75 if emphasized else 0.60,
        zorder=3,
    )
    ax.text(
        x + 0.08,
        y + h - header_h * 0.50,
        title,
        color=accent if emphasized else title_color,
        fontsize=6.4,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=4,
    )
    body_top = y + h - header_h - 0.11
    step = (h - header_h - 0.16) / max(1, len(body_lines))
    for i, line in enumerate(body_lines):
        ax.text(
            x + 0.08,
            body_top - i * step,
            line,
            color=INK,
            fontsize=5.7,
            va="top",
            ha="left",
            zorder=4,
        )


def _draw_arrow(
    ax: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = INK,
    bidir: bool = False,
    lw: float = 0.85,
) -> None:
    style = "<|-|>" if bidir else "-|>"
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle=style,
        mutation_scale=7.5,
        linewidth=lw,
        color=color,
        zorder=5,
        shrinkA=0.0,
        shrinkB=0.0,
    )
    ax.add_patch(arr)


def build_figure1(out_dir: Path) -> tuple[Path, Path]:
    ACCENT_BLUE = "#1D5B9B"
    fig = plt.figure(figsize=(DOUBLE, 3.25))
    ax = fig.add_axes((0.008, 0.015, 0.984, 0.970))
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 4.55)
    ax.axis("off")

    # Stage headers (black default, single blue accent on proposed core compiler + MCP stage)
    stages = [
        (0.08, 2.12, "1. Periodic Inorganic Inputs", INK),
        (2.40, 2.12, "2. Closed Contract & IR", INK),
        (4.74, 2.66, "3. Headless Compiler & MCP Core", ACCENT_BLUE),
        (7.62, 2.30, "4. Outputs & Companion", INK),
    ]
    for sx, sw, stitle, scol in stages:
        ax.text(sx + sw * 0.5, 4.35, stitle, color=scol, fontsize=6.8, fontweight="bold", ha="center", va="center")

    # Column 1: Inputs
    _draw_card(
        ax,
        0.08,
        2.36,
        2.12,
        1.76,
        title="Atomistic Structures (ASE)",
        body_lines=[
            "CIF, POSCAR/CONTCAR, EXTXYZ",
            "LAMMPS data & NEB/MD frames",
            "Wyckoff site labels & 3D vectors",
            "(forces, magmoms, displacements)",
        ],
    )
    _draw_card(
        ax,
        0.08,
        0.48,
        2.12,
        1.68,
        title="Volumetric Grids (Pure NumPy)",
        body_lines=[
            "Gaussian .cube & VASP CHGCAR,",
            "AECCAR*, LOCPOT, ELFCAR",
            "Normalized rho(r) = data / V_cell",
            "Vectorized Marching Cubes LUT",
        ],
    )

    # Column 2: Contract & Scene IR
    _draw_card(
        ax,
        2.40,
        2.36,
        2.12,
        1.76,
        title="Closed Schema v1.0",
        body_lines=[
            "style.v1, view.v1 & project.v1",
            "Stdlib Draft 2020-12 validator",
            "atmos validate --strict gate",
            "Fail-fast + difflib typo hints",
        ],
    )
    _draw_card(
        ax,
        2.40,
        0.48,
        2.12,
        1.68,
        title="Neutral Scene IR (Zero Deps)",
        body_lines=[
            "Cordero radii & Wyckoff site LUTs",
            "Beveled polyhedra & O-O dimers",
            "Shaft+cone 3D arrow geometry",
            "Compact +/- isosurface meshes",
        ],
    )

    # Column 3: Proposed Core (Headless Blender Cycles Compiler + 9-tool MCP Engine)
    enc = FancyBboxPatch(
        (4.68, 0.42),
        2.78,
        3.76,
        boxstyle="round,pad=0.0,rounding_size=0.05",
        linewidth=0.80,
        linestyle="--",
        edgecolor=ACCENT_BLUE,
        facecolor="#F8FAFC",
        zorder=1,
    )
    ax.add_patch(enc)
    _draw_card(
        ax,
        4.78,
        2.42,
        2.58,
        1.66,
        title="Headless Blender Cycles Compiler",
        accent=ACCENT_BLUE,
        emphasized=True,
        body_lines=[
            "Runs inside Blender 5.2 LTS Python",
            "No ase / PySide6 / scikit-image needed",
            "Principled BSDF, AgX, Bokeh DoF",
            "Warm IPC daemon (15.5x orbit reuse)",
        ],
    )
    _draw_card(
        ax,
        4.78,
        0.50,
        2.58,
        1.66,
        title="Zero-Dependency atmos mcp Engine",
        accent=ACCENT_BLUE,
        emphasized=True,
        body_lines=[
            "9 declarative JSON-RPC stdio tools",
            "Heuristic preflight (atmos look)",
            "1-line atmos_patch & atmos_compose",
            "Headless default (SKILL.md 4.57 kB)",
        ],
    )
    _draw_arrow(ax, 6.07, 2.16, 6.07, 2.42, color=ACCENT_BLUE, bidir=True, lw=0.90)

    # Column 4: Outputs & Optional Desktop Companion
    _draw_card(
        ax,
        7.62,
        2.36,
        2.30,
        1.76,
        title="Publication Artifacts & CLI",
        body_lines=[
            "600 DPI PNG / vector PDF figures",
            "Locked-camera multi-panel compose",
            "Editable .blend & validated JSONs",
            "Linux/macOS/Windows headless CI",
        ],
    )
    _draw_card(
        ax,
        7.62,
        0.48,
        2.30,
        1.68,
        title="Optional Desktop Companion",
        body_lines=[
            "PySide6 + GL 3.3 (View|Edit|Render)",
            "GL-Cycles parity (IoU >= 0.97, <= 0.41 px)",
            "Opt-in atmos_gui & bridge.v2 sync",
            "Split Compare approval & Ctrl+Z undo",
        ],
    )

    # Connecting arrows between columns
    _draw_arrow(ax, 2.20, 3.24, 2.40, 3.24)
    _draw_arrow(ax, 2.20, 1.32, 2.40, 1.32)
    _draw_arrow(ax, 3.46, 2.36, 3.46, 2.16)
    _draw_arrow(ax, 4.52, 3.24, 4.78, 3.24, color=ACCENT_BLUE)
    _draw_arrow(ax, 4.52, 1.32, 4.78, 1.32, color=ACCENT_BLUE)
    _draw_arrow(ax, 7.36, 3.24, 7.62, 3.24)
    _draw_arrow(ax, 7.36, 1.32, 7.62, 1.32, bidir=True)

    # Bottom crisp provenance line (no tinted card)
    ax.plot([0.10, 9.90], [0.30, 0.30], color=BORDER_LIGHT, linewidth=0.65, zorder=2)
    ax.text(
        5.0,
        0.15,
        "ATMOS v1.0.0   |   MIT (scene_builder.py: MIT OR GPL-3.0-or-later)   |   Headless Python + Blender Cycles + Optional PySide6 Companion",
        color=INK,
        fontsize=5.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=3,
    )

    pdf_path = out_dir / "fig1_architecture.pdf"
    png_path = out_dir / "fig1_architecture.png"
    fig.savefig(pdf_path, bbox_inches=fig.bbox_inches)
    fig.savefig(png_path, dpi=600, bbox_inches=fig.bbox_inches)
    plt.close(fig)
    return pdf_path, png_path


def _capture_live_parity(tmp_dir: Path) -> tuple[list[dict[str, Any]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Run all 17 OpenGL 3.3 <-> Blender Cycles parity cases and return metrics + display pairs."""
    blender_exe = find_blender_executable()
    app = _get_qapp()
    cases = _build_parity_cases()

    # Use 640x640 high-resolution renders for the two visual showcase pairs while keeping exact 17-case metrics
    display_targets = {"polyhedra_atoms_on", "co_pt111_composite"}
    display_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    manifest: list[dict[str, Any]] = []
    for idx, c in enumerate(cases):
        rw, rh = c["res"]
        s_p = tmp_dir / f"case_{idx:02d}_struct.json"
        st_p = tmp_dir / f"case_{idx:02d}_style.json"
        out_p = tmp_dir / f"case_{idx:02d}_cycles.png"
        st = dict(c["structure"])
        st["show_atoms"] = bool(c["show_atoms"])
        s_p.write_text(json.dumps(st), encoding="utf-8")
        st_p.write_text(json.dumps(c["style"]), encoding="utf-8")
        manifest.append({
            "name": c["name"],
            "structure": str(s_p),
            "style": str(st_p),
            "view": c["view"],
            "res": [rw, rh],
            "show_cell": bool(c["show_cell"]),
            "out": str(out_p),
        })
        if c["name"] in display_targets:
            hi_out = tmp_dir / f"case_{idx:02d}_cycles_hi.png"
            manifest.append({
                "name": f"{c['name']}__hi",
                "structure": str(s_p),
                "style": str(st_p),
                "view": c["view"],
                "res": [720, 720],
                "show_cell": bool(c["show_cell"]),
                "out": str(hi_out),
            })

    man_p = tmp_dir / "parity_manifest.json"
    man_p.write_text(json.dumps(manifest), encoding="utf-8")
    script_p = tmp_dir / "parity_render_batch.py"
    script_p.write_text(
        f"""import json, sys
sys.path.insert(0, {str(REPO_ROOT)!r})
import bpy
from atmos_studio.scene_builder import build_scene

with open({str(man_p)!r}, "r", encoding="utf-8") as fh:
    items = json.load(fh)

for item in items:
    with open(item["structure"], "r", encoding="utf-8") as fh:
        struct = json.load(fh)
    with open(item["style"], "r", encoding="utf-8") as fh:
        style = json.load(fh)
    rw, rh = int(item["res"][0]), int(item["res"][1])
    build_scene(
        struct,
        style,
        view=item["view"],
        resolution=(rw, rh),
        show_cell_override=bool(item["show_cell"]),
        reset_factory=True,
    )
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 16 if rw <= 400 else 32
    sc.cycles.use_denoising = rw > 400
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.filter_width = 1.0
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.filepath = item["out"]
    bpy.ops.render.render(write_still=True)
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(script_p),
        ],
        capture_output=True,
        text=True,
        timeout=240,
        check=True,
    )
    _ = proc

    def _grab_gl(case_dict: dict[str, Any], rw: int, rh: int) -> np.ndarray:
        use_white_bg = case_dict.get("backdrop", "dark") == "white"
        st = dict(case_dict["structure"])
        st["show_atoms"] = bool(case_dict["show_atoms"])
        scene = ViewportScene.from_neutral_dict(
            st,
            style=case_dict["style"],
            show_cell=bool(case_dict["show_cell"]),
            show_atoms=bool(case_dict["show_atoms"]),
            show_axes=False,
            show_scale_bar=False,
            show_labels=False,
            show_legend=False,
            show_selection_highlight=False,
            dark_backdrop=not use_white_bg,
        )
        if isinstance(case_dict["view"], dict):
            v_dict = dict(case_dict["view"])
            v_dict["resolution"] = [rw, rh]
            scene.apply_view_dict(v_dict, aspect=rw / max(1, rh))
        else:
            scene.fit_camera(
                quat=preset_to_quat(str(case_dict["view"]), scene.cell_vecs if scene.has_cell else None),
                aspect=rw / max(1, rh),
            )
        from PySide6.QtCore import Qt

        vp = AtomicGLViewport()
        _apply_msaa_surface_format(vp)
        vp.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        ss = 2 if float(vp.devicePixelRatioF()) < 1.5 else 1
        vp.resize(rw * ss + 14, rh * ss + 14)
        try:
            vp.set_scene(
                scene,
                res_w=rw,
                res_h=rh,
                dark_backdrop=not use_white_bg,
                backdrop_mode="white" if use_white_bg else "dark",
            )
            vp.show()
            app.processEvents()
            if not vp.gl_active:
                raise RuntimeError(f"OpenGL context unavailable for {case_dict['name']}")
            vp.repaint()
            app.processEvents()
            qimg = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGBA8888)
            full_arr = (
                np.frombuffer(qimg.constBits(), dtype=np.uint8, count=qimg.height() * qimg.width() * 4)
                .reshape((qimg.height(), qimg.width(), 4))
                .copy()
            )
            rect = vp.frame_rect()
            assert rect is not None
            fx0, fy0, fw, fh = rect
            dpr_x = qimg.width() / max(1.0, float(vp.width()))
            dpr_y = qimg.height() / max(1.0, float(vp.height()))
            x0 = max(0, int(round(fx0 * dpr_x)))
            y0 = max(0, int(round(fy0 * dpr_y)))
            x1 = min(qimg.width(), int(round((fx0 + fw) * dpr_x)))
            y1 = min(qimg.height(), int(round((fy0 + fh) * dpr_y)))
            cropped = full_arr[y0:y1, x0:x1]
            if cropped.shape[1] != rw or cropped.shape[0] != rh:
                cropped = np.asarray(
                    Image.fromarray(cropped, mode="RGBA").resize((rw, rh), Image.Resampling.BOX),
                    dtype=np.uint8,
                )
            return cropped
        finally:
            vp.close()
            vp.deleteLater()
            app.processEvents()

    by_name = {item["name"]: item for item in manifest}
    metrics: list[dict[str, Any]] = []
    for c in cases:
        nm = c["name"]
        rw, rh = c["res"]
        use_white_bg = c.get("backdrop", "dark") == "white"
        gl_rgba = _grab_gl(c, rw, rh)
        cy_rgba = np.asarray(Image.open(by_name[nm]["out"]).convert("RGBA"), dtype=np.uint8)
        bg_rgb = (255, 255, 255) if use_white_bg else (14, 18, 22)
        iou, cerr, gl_px, cy_px = _compute_mask_metrics(gl_rgba, cy_rgba, bg_rgb=bg_rgb)
        metrics.append({
            "name": nm,
            "iou": round(float(iou), 6),
            "cerr_px": round(float(cerr), 4),
            "gl_px": int(gl_px),
            "cy_px": int(cy_px),
        })
        if nm in display_targets:
            gl_hi = _grab_gl(c, 720, 720)
            cy_hi_rgba = np.asarray(Image.open(by_name[f"{nm}__hi"]["out"]).convert("RGBA"), dtype=np.uint8)
            # Composite Cycles RGBA onto exact GL dark backdrop (14, 18, 22)
            bg_img = Image.new("RGBA", (720, 720), (14, 18, 22, 255))
            cy_comp = Image.alpha_composite(bg_img, Image.fromarray(cy_hi_rgba, mode="RGBA")).convert("RGB")
            gl_rgb = Image.fromarray(gl_hi, mode="RGBA").convert("RGB")
            display_pairs[nm] = (np.asarray(gl_rgb), np.asarray(cy_comp))

    return metrics, display_pairs


_PARITY_LABELS = {
    "atoms_ortho_cell": "Atoms + tilted cell (ORTHO)",
    "atoms_bonds_nocell": "Bicolor split bonds (ORTHO)",
    "atoms_persp_fit": "Auto-fit atoms + bonds (PERSP)",
    "persp_portrait_auto": "Portrait 240x400 (PERSP)",
    "ortho_vertical_landscape": "Landscape vertical-fit (ORTHO)",
    "portrait_tall_ortho": "Tall portrait 200x400 (ORTHO)",
    "polyhedra_atoms_on": "MnO6 polyhedra + atoms",
    "polyhedra_noatoms": "MnO6 polyhedra (atoms off)",
    "vectors_forces": "3D force vectors (viridis)",
    "isosurfaces_noatoms": "Dual isosurfaces (atoms off)",
    "co_pt111_composite": "CO/Pt(111) composite",
    "persp_horizontal_portrait": "Horizontal-fit portrait (PERSP)",
    "persp_24mm_square_offaxis": "24 mm off-axis spheres (PERSP)",
    "bicolor_foreshortened_only": "Foreshortened bond (PERSP)",
    "near_clip_03": "Near-plane clip (0 px cull)",
    "specimen_04_chgdiff_shipped_dof_720": "Specimen 04: Delta-rho DoF",
    "specimen_05_mlip_forces_720": "Specimen 05: MLIP forces",
}


def build_figure2(out_dir: Path, tmp_dir: Path) -> tuple[Path, Path, list[dict[str, Any]]]:
    metrics, display_pairs = _capture_live_parity(tmp_dir)
    (out_dir / "parity_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    by_name = {m["name"]: m for m in metrics}

    fig = plt.figure(figsize=(DOUBLE, 4.10), layout="constrained")
    gs_outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.15], wspace=0.06)

    # Left: 2x2 OpenGL vs Cycles image comparison
    gs_left = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_outer[0], hspace=0.14, wspace=0.04)
    pair_specs = [
        ("polyhedra_atoms_on", "(a)", "OpenGL 3.3", "(b)", "Blender Cycles", "MnO$_6$ Polyhedra"),
        ("co_pt111_composite", "(c)", "OpenGL 3.3", "(d)", "Blender Cycles", "CO/Pt(111) Composite"),
    ]
    for row_i, (key, lbl_l, eng_l, lbl_r, eng_r, scene_ttl) in enumerate(pair_specs):
        gl_img, cy_img = display_pairs[key]
        m = by_name[key]
        for col_i, (img, lbl, eng) in enumerate([(gl_img, lbl_l, eng_l), (cy_img, lbl_r, eng_r)]):
            ax_img = fig.add_subplot(gs_left[row_i, col_i])
            ax_img.imshow(img)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            for sp in ax_img.spines.values():
                sp.set_edgecolor("#334155")
                sp.set_linewidth(0.6)
            ax_img.set_title(f"{eng}: {scene_ttl}", fontsize=6.2, fontweight="bold", pad=3.0)
            ax_img.text(
                0.03,
                0.96,
                lbl,
                transform=ax_img.transAxes,
                fontsize=8,
                fontweight="bold",
                color="#FFFFFF",
                va="top",
                ha="left",
            )
            if col_i == 1:
                ax_img.text(
                    0.96,
                    0.04,
                    f"IoU = {m['iou']:.4f}\nerr = {m['cerr_px']:.2f} px",
                    transform=ax_img.transAxes,
                    fontsize=5.4,
                    color="#E2E8F0",
                    va="bottom",
                    ha="right",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#0E1216", edgecolor="#475569", alpha=0.85, linewidth=0.5),
                )

    # Right: Quantitative 17-case IoU & centroid error dot plot
    gs_right = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.15, 1.0], wspace=0.08)
    ax_iou = fig.add_subplot(gs_right[0, 0])
    ax_err = fig.add_subplot(gs_right[0, 1], sharey=ax_iou)

    n = len(metrics)
    ys = np.arange(n, dtype=float)
    ious = np.array([m["iou"] for m in metrics], dtype=float)
    cerrs = np.array([m["cerr_px"] for m in metrics], dtype=float)
    ylabels = [_PARITY_LABELS.get(m["name"], m["name"]) for m in metrics]

    # IoU lollipop/dot plot (distinguish empty-mask cull case near_clip_03)
    is_empty = np.array([(m["gl_px"] == 0 and m["cy_px"] == 0) for m in metrics], dtype=bool)
    ax_iou.axvline(0.97, linestyle="--", color=BURGUNDY, linewidth=0.8, zorder=1, label="Gate >= 0.97")
    ax_iou.hlines(ys, 0.962, ious, color=BORDER_LIGHT, linewidth=0.7, zorder=2)
    ax_iou.scatter(ious[~is_empty], ys[~is_empty], color=SLATE_BLUE, edgecolor=INK, linewidth=0.4, s=16, zorder=3, label="Non-empty (n=16)")
    if np.any(is_empty):
        ax_iou.scatter(ious[is_empty], ys[is_empty], facecolor="none", edgecolor=COOL_GRAY, marker="D", linewidth=0.9, s=16, zorder=3, label="0-px cull (n=1)")
    ax_iou.set_xlim(0.962, 1.003)
    ax_iou.set_xticks([0.97, 0.985, 1.00])
    ax_iou.set_xticklabels(["0.97", "0.985", "1.00"], fontsize=5.8)
    ax_iou.set_xlabel("Silhouette IoU", fontsize=6.6)
    ax_iou.set_yticks(ys)
    ax_iou.set_yticklabels(ylabels, fontsize=5.5)
    ax_iou.invert_yaxis()
    ax_iou.grid(axis="x", linestyle=":", linewidth=0.4, color="#E2E8F0")
    ax_iou.legend(
        loc="center left",
        bbox_to_anchor=(0.22, 0.76),
        fontsize=5.0,
        frameon=True,
        facecolor="#FFFFFF",
        framealpha=0.92,
        edgecolor="none",
        borderpad=0.25,
    )
    ax_iou.text(-0.04, 1.02, "(e)", transform=ax_iou.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="right")
    ax_iou.set_title("17-Case Geometric Parity", fontsize=6.6, fontweight="bold", pad=4.0)

    # Centroid error plot
    ax_err.axvline(1.5, linestyle="--", color=BURGUNDY, linewidth=0.8, zorder=1, label="Gate <= 1.5 px")
    ax_err.hlines(ys, 0.0, cerrs, color=BORDER_LIGHT, linewidth=0.7, zorder=2)
    ax_err.scatter(cerrs[~is_empty], ys[~is_empty], color=FOREST_GREEN, marker="s", edgecolor=INK, linewidth=0.4, s=14, zorder=3)
    if np.any(is_empty):
        ax_err.scatter(cerrs[is_empty], ys[is_empty], facecolor="none", edgecolor=COOL_GRAY, marker="D", linewidth=0.9, s=14, zorder=3)
    ax_err.set_xlim(-0.05, 1.62)
    ax_err.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax_err.set_xticklabels(["0.0", "0.5", "1.0", "1.5"], fontsize=5.8)
    ax_err.set_xlabel("Centroid error (px)", fontsize=6.6)
    plt.setp(ax_err.get_yticklabels(), visible=False)
    ax_err.grid(axis="x", linestyle=":", linewidth=0.4, color="#E2E8F0")
    ax_err.legend(loc="center right", bbox_to_anchor=(0.91, 0.50), fontsize=5.4)
    ax_err.set_title("Projection Offset", fontsize=6.6, fontweight="bold", pad=4.0)

    pdf_path = out_dir / "fig2_gl_cycles_parity.pdf"
    png_path = out_dir / "fig2_gl_cycles_parity.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    return pdf_path, png_path, metrics


def _render_specimen(input_rel: str, style_rel: str, view_rel: str, out_path: Path, samples: int = 64) -> None:
    cmd = [
        sys.executable,
        "-m",
        "atmos_studio.cli",
        "render",
        str(REPO_ROOT / input_rel),
        "--style",
        str(REPO_ROOT / style_rel),
        "--view",
        str(REPO_ROOT / view_rel),
        "--resolution",
        "1200",
        "1200",
        "--samples",
        str(samples),
        "--background",
        "white",
        "-o",
        str(out_path),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=240, check=True)


def build_figure3(out_dir: Path, tmp_dir: Path) -> tuple[Path, Path]:
    p_a = tmp_dir / "fig3_a_li2mno3.png"
    p_b = REPO_ROOT / "examples" / "renders" / "specimen_04_co_pt111_chgdiff.png"
    p_c = REPO_ROOT / "examples" / "renders" / "specimen_05_co_pt111_mlip_forces.png"
    p_d = tmp_dir / "fig3_d_con4.png"

    _render_specimen(
        "examples/dilab_specimens/01_li2mno3_c2m/01_li2mno3_c2m.extxyz",
        "examples/dilab_specimens/01_li2mno3_c2m/01_li2mno3_c2m.style.json",
        "examples/dilab_specimens/01_li2mno3_c2m/01_li2mno3_c2m.view.json",
        p_a,
        samples=96,
    )
    _render_specimen(
        "examples/dilab_specimens/03_con4_graphene_sac/03_con4_graphene_sac.extxyz",
        "examples/dilab_specimens/03_con4_graphene_sac/03_con4_graphene_sac.style.json",
        "examples/dilab_specimens/03_con4_graphene_sac/03_con4_graphene_sac.view.json",
        p_d,
        samples=96,
    )

    panels = [
        ("(a)", r"Li$_2$MnO$_3$ ($C2/m$): Wyckoff sites & MnO$_6$ polyhedra", p_a),
        ("(b)", r"CO/Pt(111): Dual $\pm\Delta\rho$ isosurfaces & Bokeh DoF", p_b),
        ("(c)", r"CO/Pt(111): MLIP 3D force vector field", p_c),
        ("(d)", r"Co–N$_4$ / Graphene SAC: Point-light emitter & halo", p_d),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 6.20), layout="constrained")
    for ax, (lbl, title, img_path) in zip(axes.flat, panels):
        img = np.asarray(Image.open(img_path).convert("RGB"))
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(BORDER_LIGHT)
            sp.set_linewidth(0.6)
        ax.set_title(title, fontsize=6.6, fontweight="bold", pad=4.0)
        ax.text(
            0.025,
            0.975,
            lbl,
            transform=ax.transAxes,
            fontsize=8,
            fontweight="bold",
            color=INK,
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
        )

    pdf_path = out_dir / "fig3_showcase.pdf"
    png_path = out_dir / "fig3_showcase.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    return pdf_path, png_path


def build_figure4(out_dir: Path) -> tuple[Path, Path]:
    pdf_raw, png_raw = plot_benchmarks(REPO_ROOT / "benchmarks" / "results.json", out_dir)
    pdf_dst = out_dir / "fig4_benchmarks.pdf"
    png_dst = out_dir / "fig4_benchmarks.png"
    if pdf_raw != pdf_dst:
        shutil.move(str(pdf_raw), str(pdf_dst))
    if png_raw != png_dst:
        shutil.move(str(png_raw), str(png_dst))
    return pdf_dst, png_dst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate ACS JCIM Figures 1-4.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "paper" / "figures")
    parser.add_argument("--only", choices=["all", "1", "2", "3", "4"], default="all")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="atmos_figs_") as td:
        tmp_dir = Path(td)
        if args.only in ("all", "1"):
            p1, g1 = build_figure1(args.out_dir)
            print(f"Generated Fig 1 -> {p1}, {g1}")
        if args.only in ("all", "2"):
            p2, g2, metrics = build_figure2(args.out_dir, tmp_dir)
            print(f"Generated Fig 2 -> {p2}, {g2} ({len(metrics)} live parity cases)")
        if args.only in ("all", "3"):
            p3, g3 = build_figure3(args.out_dir, tmp_dir)
            print(f"Generated Fig 3 -> {p3}, {g3}")
        if args.only in ("all", "4"):
            p4, g4 = build_figure4(args.out_dir)
            print(f"Generated Fig 4 -> {p4}, {g4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
