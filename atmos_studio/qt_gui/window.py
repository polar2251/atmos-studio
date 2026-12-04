"""Main PySide6 desktop window for ATMOS Studio."""

from __future__ import annotations

import copy
from dataclasses import replace as _dc_replace
import html
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import webbrowser

import numpy as np
from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QModelIndex,
    QObject,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from atmos_studio import __version__ as _ATMOS_VERSION
from atmos_studio.cli import (
    _collect_style_files,
    find_blender_executable,
    package_dir,
    resolve_style_path,
)
from atmos_studio.core import (
    AiProviderInfo,
    JOURNAL_PRESETS,
    MATERIAL_FINISH_PRESETS,
    REPORT_EMAIL,
    BlenderPreviewWorker,
    GuiRenderConfig,
    UndoHistory,
    auto_detect_adsorbate_indices,
    build_ai_prompt,
    build_bug_report_payload,
    build_render_cli_args,
    check_provider_auth,
    clear_gemini_tier_cache,
    composite_rgba_background,
    compute_adsorbate_spotlight_alphas,
    compute_atom_alphas,
    compute_depth_fade_alphas,
    compute_preview_resolution,
    compute_selection_measurement,
    compute_state_diff_summary,
    copy_pil_image_to_clipboard,
    discover_ai_providers,
    embed_png_dpi,
    extract_input_path,
    extract_recommended_alt_model,
    find_neighbor_atoms,
    format_input_display,
    inspect_structure_summary,
    launch_provider_login,
    load_gui_session,
    load_saved_ai_keys,
    load_studio_agent_skill,
    open_folder as _open_folder,
    parse_cycles_sample_progress,
    probe_providers_auth,
    resolve_batch_output_paths,
    run_ai_copilot_turn,
    save_ai_key,
    save_gui_session,
    summarize_structure_geometry,
    translate_cli_to_actions,
    validate_gui_config,
)
from atmos_studio.elements import (
    ATOM_MATERIAL_PRESETS,
    classify_dropped_file,
    normalize_atom_style_name,
    resolve_element_color,
    resolve_style_light_sources,
)
from atmos_studio.qt_gui.gl_viewport import (
    AtomicGLViewport,
    draw_checkerboard,
    draw_cover_pixmap,
    pil_to_qpixmap,
)
from atmos_studio.qt_gui.theme import PALETTE, apply_native_dark_titlebar
from atmos_studio.qt_gui.widgets import (
    DEFAULT_KEY_LIGHT_AZIMUTH,
    DEFAULT_KEY_LIGHT_ELEVATION,
    AngleReadoutCard,
    BackdropDotPicker,
    ClickToEditValueLabel,
    DocumentPillButton,
    FinishSpherePicker,
    HairlineDivider,
    KeyLightHemisphereWidget,
    PaletteSwatchPicker,
    ScopeHeaderLabel,
    SectionHeader,
    SegmentedControl,
    SleekSlider,
    StyledComboBox,
    ToggleSwitch,
    TonalToggleChip,
    TopModeBar,
    VectorIconButton,
)
from atmos_studio.viewport3d import (
    ViewportScene,
    atom_label,
    compose_dual_view_panel,
    compute_cell_parameters,
    compute_slice_mask,
    compute_z_colormap_colors,
    direction_to_quat,
    find_coordination_polyhedra,
    find_dashed_contacts,
    normalize_annotations_list,
    preset_to_quat,
    quat_to_axes,
    render_annotations_overlay,
    render_atom_labels_and_selection_overlay,
    render_emitter_glow_underlay,
    render_legend_overlay,
    render_reference_axes_overlay,
    render_scale_bar_overlay,
)

N_WELCOME_FRAMES = 48

# Default visibility for the Examples tab (toggled interactively in Settings)
ENABLE_DEV_TAB: bool = True

FACTORY_DEFAULTS: dict[str, Any] = {
    "show_examples_tab": bool(ENABLE_DEV_TAB),
    "backdrop": "Dark",
    "save_bg": "Transparent",
    "atom_style": "Van der Waals",
    "texture": "Studio",
    "palette": "jmol",
    "resolution_preset": "1400×1400",
    "samples": 64,
    "show_cell": True,
    "show_axes": True,
    "show_scale_bar": True,
    "show_legend": False,
    "auto_preview": True,
    "show_selection_outline": True,
}

_DEV_SAMPLE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("cu_bulk", "Cu Bulk", "fcc_cu_bulk.cif", "FCC Cu metal bulk (Slice & VdW)"),
    ("water_box", "Water Box", "water_box.xyz", "Liquid water box (H-Bonds & VdW)"),
    ("co_pt111", "CO / Pt(111)", "co_on_pt111.vasp", "CO adsorption on Pt(111) slab"),
    ("ch3oh_cu111", "CH3OH / Cu(111)", "01_adsorbate_spotlight_CH3OH_Cu111.vasp", "Methanol on Cu(111) spotlight"),
    ("hbond_ring", "H-Bond Ring", "02_hbond_ring_water_ammonia.xyz", "Water-ammonia H-bond network"),
    ("batio3_perovskite", "BaTiO3 Crystal", "04_perovskite_BaTiO3_2x2x2.cif", "BaTiO3 2x2x2 (TiO6 polyhedra)"),
    ("mos2_hex", "MoS2 Hexagonal", "06_tilted_hexagonal_MoS2_3x3.cif", "2D MoS2 tilted hexagonal slab"),
    ("neb_diffusion", "NEB Traj (5f)", "05_neb_diffusion_5frames.xyz", "5-frame NEB diffusion trajectory"),
    ("li2mno3_specimen", "Li2MnO3 Site", "dilab_specimens/01_li2mno3_c2m/01_li2mno3_c2m.extxyz", "Cathode specimen (.style + .view, MnO6)"),
    ("lips_md", "Li-P-S MD", "dilab_specimens/02_lips_synthesis_md/02_lips_synthesis_md.extxyz", "Amorphous Li-P-S solid electrolyte"),
    ("con4_sac", "Co-N4 SAC", "dilab_specimens/03_con4_graphene_sac/03_con4_graphene_sac.extxyz", "Co-N4 graphene emitter + DOF"),
    ("fe_forces_mag", "Fe-O Forces", "", "Octahedral FeO6 cluster with forces & magmoms"),
)

_DEV_DISPLAY_RESET: dict[str, Any] = {
    "action": "set_display",
    "show_atoms": True,
    "show_cell": True,
    "show_cell_vectors": False,
    "show_polyhedra": False,
    "show_hbonds": False,
    "show_labels": False,
    "show_legend": True,
    "z_depth_fade": False,
    "slice_mode": "none",
    "slice_depth": 1.0,
    "z_colormap": "none",
    "depth_fog": False,
    "vectors": "none",
    "vector_scale": 1.0,
    "palette": "jmol",
    "texture": "Studio",
}

_DEV_SAMPLE_PRESETS: dict[str, dict[str, Any]] = {
    "cu_bulk": {
        "summary": "VdW · Metallic · Z-Fade · Slice Z=65% · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Van der Waals", "bonds": "none", "texture": "Metallic", "z_depth_fade": True, "slice_mode": "z", "slice_depth": 0.65},
            {"action": "set_opacity", "show_selection_outline": False},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "water_box": {
        "summary": "VdW · Glossy · H-Bonds · Depth Fog · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Van der Waals", "bonds": "none", "texture": "Glossy", "show_hbonds": True, "depth_fog": True},
            {"action": "set_opacity", "show_selection_outline": False},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "co_pt111": {
        "summary": "Ball & Stick (Auto/Bicolor) · Side View · Zoom 1.25× · Bokeh O",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "bond_color": "bicolor"},
            {"action": "set_opacity", "show_selection_outline": False},
            {"action": "set_camera", "preset": "side-oblique", "zoom": 1.25},
            {"action": "set_dof", "enabled": True, "focus_elements": ["O"], "blur": 0.55},
        ],
    },
    "ch3oh_cu111": {
        "summary": "Adsorbate Spotlight · Ball & Stick · H-Bonds · Bokeh",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "bond_color": "bicolor", "show_hbonds": True},
            {"action": "select_atoms", "mode": "spotlight"},
            {"action": "set_opacity", "show_selection_outline": False},
            {"action": "set_dof", "enabled": True, "focus_elements": ["O"], "blur": 0.5},
        ],
    },
    "hbond_ring": {
        "summary": "Ball & Stick · Glossy · H-Bonds · No Cell · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "texture": "Glossy", "show_hbonds": True, "show_cell": False},
            {"action": "set_opacity", "show_selection_outline": False},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "batio3_perovskite": {
        "summary": "Ball & Stick · Polyhedra (TiO6, α=36%) · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "show_polyhedra": True, "poly_alpha": 0.36},
            {"action": "set_polyhedra", "enabled": True, "centers": ["Ti"], "ligands": ["O"], "alpha": 0.36},
            {"action": "set_opacity", "show_selection_outline": False},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "mos2_hex": {
        "summary": "Ball & Stick · Top c* · Lattice (a,b,c) · Tol Palette",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "palette": "tol_muted", "show_cell_vectors": True},
            {"action": "set_opacity", "show_selection_outline": False},
            {"action": "set_camera", "preset": "c*"},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "neb_diffusion": {
        "summary": "Ball & Stick · Side Oblique · 5-Frame Trajectory Bar · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto"},
            {"action": "set_opacity", "show_selection_outline": False},
            {"action": "set_camera", "preset": "side-oblique"},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "li2mno3_specimen": {
        "summary": "Companion (.style+.view) · Site Colors · MnO6 Polyhedra · Legend",
        "actions": [
            {"action": "set_display", "slice_mode": "none", "z_colormap": "none", "z_depth_fade": False, "vectors": "none", "show_legend": True},
            {"action": "set_opacity", "show_selection_outline": False},
        ],
    },
    "lips_md": {
        "summary": "Companion (.style+.view) · Depth Fog · Legend",
        "actions": [
            {"action": "set_display", "slice_mode": "none", "z_colormap": "none", "z_depth_fade": False, "vectors": "none", "depth_fog": True, "show_legend": True},
            {"action": "set_opacity", "show_selection_outline": False},
        ],
    },
    "con4_sac": {
        "summary": "Companion (.style+.view) · Co Emitter Halo · Bokeh DOF · Legend",
        "actions": [
            {"action": "set_display", "slice_mode": "none", "z_colormap": "none", "z_depth_fade": False, "vectors": "none", "show_legend": True},
            {"action": "set_opacity", "show_selection_outline": False},
        ],
    },
    "fe_forces_mag": {
        "summary": "Ball & Stick · 3D Force Vectors (1.2×) · FeO6 Octahedron · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "vectors": "forces", "vector_scale": 1.2, "show_polyhedra": True, "poly_alpha": 0.32},
            {"action": "set_polyhedra", "enabled": True, "centers": ["Fe"], "ligands": ["O"], "alpha": 0.32},
            {"action": "set_opacity", "show_selection_outline": False},
            {"action": "set_dof", "enabled": False},
        ],
    },
}

ATMOS_CITATION_TEXT = (
    "If you use ATMOS in a scientific publication, please cite:\n"
    "Huiyeol Lee and Joonhee Kang, ATMOS: Atomic Modeling Studio, "
    "Data Intelligence Lab, Pusan National University (2026)."
)

ATMOS_BIBTEX = """@software{lee2026atmos,
  author       = {Lee, Huiyeol and Kang, Joonhee},
  title        = {{ATMOS}: Atomic Modeling Studio for Publication-Grade Crystal and Atomistic Visualization},
  year         = {2026},
  organization = {Data Intelligence Lab, Pusan National University},
  url          = {https://github.com/polar2251/atmos-studio},
  note         = {Organization mirror: https://github.com/dilab-pnu/atmos}
}"""


def composite_export_background(
    pil_rgba: Any,
    save_bg_mode: str = "transparent",
    custom_bg_image: Any = None,
) -> Any:
    """Apply user-selected export background (``transparent``, ``dark``, ``white``, ``#RRGGBB``, or custom image)."""
    mode = str(save_bg_mode or "transparent").strip().lower()
    if mode in ("image", "custom image...") and custom_bg_image is not None:
        from PIL import Image, ImageOps

        fg = pil_rgba.convert("RGBA")
        bg_src = (
            Image.open(custom_bg_image).convert("RGBA")
            if isinstance(custom_bg_image, (str, Path))
            else custom_bg_image.convert("RGBA")
        )
        bg = ImageOps.fit(bg_src, fg.size, method=Image.Resampling.LANCZOS).convert("RGBA")
        bg.alpha_composite(fg)
        return bg
    return composite_rgba_background(pil_rgba, save_bg_mode)


def _deep_merge_dict(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``src`` overrides into ``dst`` in place."""
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge_dict(dst[k], v)
        else:
            dst[k] = copy.deepcopy(v)
    return dst


def _make_circular_arrow_icon(size: int = 16, clockwise: bool = True, color_hex: str = "#CBD5E1") -> QIcon:
    """Draw a crisp HiDPI circular refresh/reset arrow icon without font glyph clipping."""
    dpr = 2.0
    side = int(round(size * dpr))
    pix = QPixmap(side, side)
    pix.setDevicePixelRatio(dpr)
    pix.fill(Qt.GlobalColor.transparent)

    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    col = QColor(color_hex)
    pen = QPen(col, 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)

    pad = 3.2
    rect = QRectF(pad, pad, float(size) - 2.0 * pad, float(size) - 2.0 * pad)
    if clockwise:
        start_deg = 40.0
        span_deg = -275.0
    else:
        start_deg = 140.0
        span_deg = 275.0
    p.drawArc(rect, int(round(start_deg * 16.0)), int(round(span_deg * 16.0)))

    # Arrowhead at the starting tip of the arc
    cx, cy = size * 0.5, size * 0.5
    rad = (float(size) - 2.0 * pad) * 0.5
    tip_rad = math.radians(start_deg)
    tx = cx + rad * math.cos(tip_rad)
    ty = cy - rad * math.sin(tip_rad)
    # Forward tangent direction (Qt angles increase CCW)
    tan_angle = tip_rad - (math.pi * 0.5 if clockwise else -math.pi * 0.5)
    # Offset tip slightly forward along tangent
    tip_x = tx + 1.1 * math.cos(tan_angle)
    tip_y = ty - 1.1 * math.sin(tan_angle)
    back_a1 = tan_angle + math.pi * 0.78
    back_a2 = tan_angle - math.pi * 0.78
    arm = 3.6
    poly = QPolygonF([
        QPointF(tip_x, tip_y),
        QPointF(tip_x + arm * math.cos(back_a1), tip_y - arm * math.sin(back_a1)),
        QPointF(tip_x + arm * math.cos(back_a2), tip_y - arm * math.sin(back_a2)),
    ])
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(col)
    p.drawPolygon(poly)
    p.end()
    return QIcon(pix)


def _make_settings_gear_icon(size: int = 16, color_hex: str = "#CBD5E1") -> QIcon:
    """Draw a crisp HiDPI vector settings gear icon."""
    dpr = 2.0
    side = int(round(size * dpr))
    pix = QPixmap(side, side)
    pix.setDevicePixelRatio(dpr)
    pix.fill(Qt.GlobalColor.transparent)

    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    col = QColor(color_hex)
    cx, cy = size * 0.5, size * 0.5
    outer_r = size * 0.42
    inner_r = size * 0.30
    teeth = 8
    pts: list[QPointF] = []
    for i in range(teeth):
        a0 = (2.0 * math.pi * i) / teeth
        a_step = (2.0 * math.pi) / teeth
        pts.append(QPointF(cx + inner_r * math.cos(a0 - a_step * 0.28), cy + inner_r * math.sin(a0 - a_step * 0.28)))
        pts.append(QPointF(cx + outer_r * math.cos(a0 - a_step * 0.14), cy + outer_r * math.sin(a0 - a_step * 0.14)))
        pts.append(QPointF(cx + outer_r * math.cos(a0 + a_step * 0.14), cy + outer_r * math.sin(a0 + a_step * 0.14)))
        pts.append(QPointF(cx + inner_r * math.cos(a0 + a_step * 0.28), cy + inner_r * math.sin(a0 + a_step * 0.28)))

    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(col)
    p.drawPolygon(QPolygonF(pts))
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    hole_r = size * 0.14
    p.drawEllipse(QPointF(cx, cy), hole_r, hole_r)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    p.setPen(QPen(col, 1.15))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(QPointF(cx, cy), hole_r, hole_r)
    p.end()
    return QIcon(pix)


def _make_chevron_down_icon(size: int = 14, color_hex: str = "#9AA8B4") -> QIcon:
    """Draw a crisp single down-chevron icon (avoids duplicate QToolButton menu arrows)."""
    dpr = 2.0
    side = int(round(size * dpr))
    pix = QPixmap(side, side)
    pix.setDevicePixelRatio(dpr)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    cx, cy = size * 0.5, size * 0.52
    path = QPainterPath()
    path.moveTo(cx - size * 0.24, cy - size * 0.12)
    path.lineTo(cx, cy + size * 0.14)
    path.lineTo(cx + size * 0.24, cy - size * 0.12)
    p.setPen(QPen(QColor(color_hex), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.end()
    return QIcon(pix)


def _make_inspector_toggle_icon(size: int = 15, color_hex: str = "#9AA8B4") -> QIcon:
    """Draw a clean macOS-style right-inspector toggle icon."""
    dpr = 2.0
    side = int(round(size * dpr))
    pix = QPixmap(side, side)
    pix.setDevicePixelRatio(dpr)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    col = QColor(color_hex)
    r = QRectF(1.5, 2.2, size - 3.0, size - 4.4)
    p.setPen(QPen(col, 1.35))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRoundedRect(r, 2.5, 2.5)
    split_x = r.right() - r.width() * 0.34
    p.drawLine(QPointF(split_x, r.top() + 0.8), QPointF(split_x, r.bottom() - 0.8))
    p.end()
    return QIcon(pix)


def _welcome_logo_spec() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the 4-atom Si-O-C-N structure and 4 cycling styles for the live Welcome showcase."""
    structure = {
        "schema_version": 1,
        "source": "welcome_live",
        "symbols": ["Si", "O", "C", "N"],
        "positions": [
            [0.0, 0.0, 0.0],
            [-0.59, -0.42, 2.02],
            [1.35, -1.35, -0.92],
            [-1.36, 1.75, -1.16],
        ],
        "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        "pbc": [False, False, False],
        "has_cell": False,
        "origin": [0.0, 0.0, 0.0],
    }
    base_style: dict[str, Any] = {
        "elements": {
            "colors": {"Si": "#14B8A6", "O": "#FB923C", "C": "#38BDF8", "N": "#F1F5F9"},
            "radii": {"Si": 0.86, "O": 0.70, "C": 0.70, "N": 0.74},
            "radius_scale": 1.0,
        },
        "material": {
            "roughness": 0.28,
            "specular": 0.55,
            "metallic": 0.05,
            "coat_weight": 0.05,
            "subsurface_weight": 0.02,
            "ao_factor": 0.14,
            "metal": {"roughness": 0.26, "specular": 0.65, "metallic": 0.15, "coat_weight": 0.05},
            "nonmetal": {"roughness": 0.30, "specular": 0.50, "metallic": 0.0, "coat_weight": 0.05},
        },
        "atom_mesh": {"segments": 28, "ring_count": 14, "smooth": True},
        "bonds": {
            "enabled": True,
            "mode": "table",
            "color_mode": "bicolor",
            "radius": 0.19,
            "segments": 16,
            "smooth": True,
            "cutoffs": {"Si-O": 2.7, "Si-C": 2.7, "Si-N": 2.7},
        },
        "cell": {"enabled": False},
        "lighting": {
            "sun": {"energy": 2.4, "rotation_deg": [38.0, -22.0, 32.0]},
            "fill": {"energy": 160.0, "size": 16.0, "distance": 11.0, "elevation_deg": 24.0, "azimuth_deg": -52.0},
            "rim": {"energy": 85.0, "size": 12.0, "distance": 12.0, "elevation_deg": -12.0, "azimuth_deg": 195.0},
            "background_strength": 0.55,
            "background_color": [0.9, 0.92, 0.95],
        },
        "camera": {"margin": 1.06},
        "render": {"resolution": [260, 260], "samples": 8, "transparent": True},
    }

    style_studio = copy.deepcopy(base_style)
    style_studio["name"] = "welcome_studio"

    style_chalk = copy.deepcopy(base_style)
    style_chalk["name"] = "welcome_chalk"
    style_chalk["material"] = {
        "roughness": 0.92,
        "specular": 0.05,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "subsurface_weight": 0.04,
        "ao_factor": 0.16,
        "metal": {"roughness": 0.92, "specular": 0.05, "metallic": 0.0, "coat_weight": 0.0},
        "nonmetal": {"roughness": 0.92, "specular": 0.05, "metallic": 0.0, "coat_weight": 0.0},
    }

    style_licorice = copy.deepcopy(base_style)
    style_licorice["name"] = "welcome_licorice"
    style_licorice["elements"]["radius_scale"] = 0.44
    style_licorice["bonds"]["radius"] = 0.27
    style_licorice["material"]["roughness"] = 0.34

    style_vdw = copy.deepcopy(base_style)
    style_vdw["name"] = "welcome_vdw"
    style_vdw["elements"]["radius_scale"] = 1.78
    style_vdw["bonds"]["enabled"] = False
    style_vdw["bonds"]["mode"] = "none"
    style_vdw["material"] = {
        "roughness": 0.24,
        "specular": 0.72,
        "metallic": 0.28,
        "coat_weight": 0.12,
        "subsurface_weight": 0.0,
        "ao_factor": 0.16,
        "metal": {"roughness": 0.22, "specular": 0.75, "metallic": 0.35, "coat_weight": 0.15},
        "nonmetal": {"roughness": 0.28, "specular": 0.65, "metallic": 0.20, "coat_weight": 0.10},
    }
    return structure, [style_studio, style_chalk, style_licorice, style_vdw]


class _WorkerBridge(QObject):
    """Thread-safe Qt signal relay for background inspect, preview, and render workers."""

    inspect_done = Signal(int, str, str, object, str)
    preview_done = Signal(int, str)
    preview_err = Signal(int, str)
    preview_status = Signal(int, str)
    render_log = Signal(str)
    render_done = Signal(str, int, str)
    panel_done = Signal(int, str, str)
    batch_done = Signal(int, int, int, str)
    welcome_cycles_ready = Signal(object)
    ai_done = Signal(int, str, object, str)
    ai_auth_done = Signal(int, object)


class _WelcomeCyclesWorker:
    """Renders 48 transparent RGBA 4-atom showcase frames in Blender Cycles without blocking UI."""

    def __init__(self, on_ready: Any) -> None:
        self._on_ready = on_ready
        self._lock = threading.Lock()
        self._stopped = False
        self._proc: subprocess.Popen[str] | None = None
        self._tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._started = False

    def start(self, blender_exe: str) -> None:
        with self._lock:
            if self._started or self._stopped:
                return
            self._started = True
        threading.Thread(target=self._run, args=(blender_exe,), daemon=True).start()

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            proc = self._proc
            self._proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass

    def _run(self, blender_exe: str) -> None:
        tmp_obj: tempfile.TemporaryDirectory[str] | None = None
        try:
            from PIL import Image

            cache_dir = Path.home() / ".atmos" / "cache" / "welcome_v2"
            cached_frames = [cache_dir / f"final_{k:02d}.png" for k in range(N_WELCOME_FRAMES)]
            if all(p.is_file() and p.stat().st_size > 100 for p in cached_frames):
                with self._lock:
                    if not self._stopped:
                        self._on_ready([str(p) for p in cached_frames])
                return

            tmp_obj = tempfile.TemporaryDirectory(prefix="atmos_welcome_live_")
            with self._lock:
                if self._stopped:
                    return
                self._tmp_dir = tmp_obj
            tmp_path = Path(tmp_obj.name)
            frames_dir = tmp_path / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            structure, styles_list = _welcome_logo_spec()
            cfg_json = tmp_path / "welcome_cfg.json"
            driver_py = tmp_path / "welcome_driver.py"
            cfg_json.write_text(
                json.dumps(
                    {
                        "structure": structure,
                        "styles": styles_list,
                        "out_dir": str(frames_dir),
                        "n_frames": N_WELCOME_FRAMES,
                    }
                ),
                encoding="utf-8",
            )
            driver_py.write_text(
                "import json, math, sys\n"
                "from pathlib import Path\n"
                "import bpy\n"
                "from mathutils import Vector\n\n"
                "script_dir = str(Path(sys.argv[sys.argv.index('--') + 1]))\n"
                "if script_dir not in sys.path:\n"
                "    sys.path.insert(0, script_dir)\n"
                "import scene_builder\n\n"
                "cfg = json.loads(Path(sys.argv[sys.argv.index('--') + 2]).read_text(encoding='utf-8'))\n"
                "structure = cfg['structure']\n"
                "styles = cfg['styles']\n"
                "out_dir = Path(cfg['out_dir'])\n"
                "n_frames = int(cfg['n_frames'])\n"
                "seg_len = n_frames // 4\n"
                "target = Vector((-0.15, -0.005, -0.015))\n"
                "el = math.radians(20.0)\n\n"
                "def render_angle(scene, cam_obj, frame_idx, out_path):\n"
                "    az = math.radians(35.0 + frame_idx * (360.0 / n_frames))\n"
                "    view_dir = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))\n"
                "    rot_quat = (-view_dir).to_track_quat('-Z', 'Y')\n"
                "    cam_obj.location = target + view_dir * 200.0\n"
                "    cam_obj.rotation_mode = 'QUATERNION'\n"
                "    cam_obj.rotation_quaternion = rot_quat\n"
                "    cam_obj.data.ortho_scale = 7.8\n"
                "    scene.render.filepath = str(out_path.resolve())\n"
                "    bpy.ops.render.render(write_still=True)\n\n"
                "for s_idx, style in enumerate(styles):\n"
                "    scene_builder.build_scene(\n"
                "        structure=structure,\n"
                "        style=style,\n"
                "        view='iso',\n"
                "        resolution=(260, 260),\n"
                "        reset_factory=True,\n"
                "    )\n"
                "    scene = bpy.context.scene\n"
                "    scene_builder._apply_fast_preview_cycles_settings(scene)\n"
                "    scene.render.film_transparent = True\n"
                "    cam_obj = scene.camera\n"
                "    start_k = s_idx * seg_len\n"
                "    for k in range(start_k, start_k + seg_len):\n"
                "        render_angle(scene, cam_obj, k, out_dir / f'main_{k:02d}.png')\n"
                "    for offset, tag in ((2, 'blend2'), (1, 'blend1')):\n"
                "        pk = (start_k - offset) % n_frames\n"
                "        render_angle(scene, cam_obj, pk, out_dir / f'{tag}_{pk:02d}.png')\n",
                encoding="utf-8",
            )

            env = os.environ.copy()
            pkg_parent = str(package_dir().parent)
            existing_pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else pkg_parent
            kwargs: dict[str, Any] = {}
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if flags:
                kwargs["creationflags"] = flags

            proc = subprocess.Popen(
                [
                    blender_exe,
                    "--background",
                    "--factory-startup",
                    "--python",
                    str(driver_py),
                    "--",
                    str(package_dir()),
                    str(cfg_json),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                **kwargs,
            )
            with self._lock:
                if self._stopped:
                    proc.kill()
                    return
                self._proc = proc
            rc = proc.wait()
            with self._lock:
                self._proc = None
                if self._stopped or rc != 0:
                    return

            cache_dir.mkdir(parents=True, exist_ok=True)
            final_paths: list[str] = []
            for k in range(N_WELCOME_FRAMES):
                main_p = frames_dir / f"main_{k:02d}.png"
                if not main_p.is_file():
                    return
                fg = Image.open(main_p).convert("RGBA")
                for tag, weight in (("blend2", 0.35), ("blend1", 0.70)):
                    bp = frames_dir / f"{tag}_{k:02d}.png"
                    if bp.is_file():
                        fg = Image.blend(fg, Image.open(bp).convert("RGBA"), weight)
                        break
                out_p = cache_dir / f"final_{k:02d}.png"
                tmp_cache = cache_dir / f".tmp_final_{k:02d}.png"
                fg.save(tmp_cache, format="PNG")
                os.replace(tmp_cache, out_p)
                final_paths.append(str(out_p))

            with self._lock:
                if not self._stopped and len(final_paths) == N_WELCOME_FRAMES:
                    self._on_ready(final_paths)
        except Exception:
            return
        finally:
            if tmp_obj is not None:
                try:
                    tmp_obj.cleanup()
                except Exception:
                    pass
            with self._lock:
                self._tmp_dir = None


class _InstantEmblemCanvas(QWidget):
    """Lightweight 2D RGBA 3D-sprite turntable so the Welcome window appears instantaneously."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.scene: ViewportScene | None = None
        self.res_w: int = 240
        self.res_h: int = 220
        self.backdrop_mode: str = "dark"
        self.dark_backdrop: bool = True
        self.material_finish: str = "studio"
        self._pixmap: QPixmap = QPixmap()
        self._cache: dict[tuple[int, str, bool], QPixmap] = {}

    def set_backdrop_mode(self, mode: str) -> None:
        norm = str(mode or "dark").strip().lower()
        self.backdrop_mode = norm if norm in ("dark", "white", "transparent") else "dark"
        self.dark_backdrop = self.backdrop_mode != "white"
        self.update()

    def set_scene(
        self,
        scene: ViewportScene | None,
        res_w: int = 240,
        res_h: int = 220,
        dark_backdrop: bool = True,
        material_finish: str = "studio",
        backdrop_mode: str | None = None,
        cache_key: int | None = None,
    ) -> None:
        self.scene = scene
        self.res_w = max(16, int(res_w))
        self.res_h = max(16, int(res_h))
        self.dark_backdrop = bool(dark_backdrop)
        if backdrop_mode is not None:
            self.backdrop_mode = str(backdrop_mode).strip().lower()
        self.material_finish = str(material_finish or "studio").strip().lower()
        if scene is None:
            self._pixmap = QPixmap()
            self.update()
            return

        ck = (int(cache_key), self.material_finish, self.dark_backdrop) if cache_key is not None else None
        if ck is not None and ck in self._cache:
            self._pixmap = self._cache[ck]
            self.update()
            return

        try:
            from PIL import Image, ImageDraw

            rw, rh = max(16, self.res_w), max(16, self.res_h)
            img = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img, "RGBA")
            cx0, cy0 = rw * 0.5, rh * 0.5
            px_per_a = min(rw, rh) / max(1e-3, float(scene.ortho_scale))
            right, up, back = quat_to_axes(scene.quat)

            items: list[tuple[float, tuple[Any, ...]]] = []
            seg_p0, seg_p1, _, _, seg_cols = scene._get_trimmed_bond_segments()
            if len(seg_p0) > 0:
                r0 = seg_p0 - scene.target
                r1 = seg_p1 - scene.target
                x0s = cx0 + (r0 @ right) * px_per_a
                y0s = cy0 - (r0 @ up) * px_per_a
                z0s = r0 @ back
                x1s = cx0 + (r1 @ right) * px_per_a
                y1s = cy0 - (r1 @ up) * px_per_a
                z1s = r1 @ back
                bw = max(2, int(round(2.0 * float(scene.bond_radius) * px_per_a)))
                for k in range(len(seg_p0)):
                    hx = str(seg_cols[k]).strip().lstrip("#")
                    rgb = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)) if len(hx) == 6 else (180, 190, 205)
                    items.append((
                        0.5 * (float(z0s[k]) + float(z1s[k])),
                        ("bond", float(x0s[k]), float(y0s[k]), float(x1s[k]), float(y1s[k]), bw, rgb + (245,)),
                    ))

            if len(scene.positions) > 0:
                arel = scene.positions - scene.target
                axs = cx0 + (arel @ right) * px_per_a
                ays = cy0 - (arel @ up) * px_per_a
                azs = arel @ back
                for i in range(len(scene.positions)):
                    diam = max(6, int(round(2.0 * float(scene.radii[i]) * px_per_a)))
                    s_key = scene._sprite_keys[i] if i < len(scene._sprite_keys) else scene.symbols[i]
                    items.append((float(azs[i]), ("atom", s_key, diam, float(axs[i]), float(ays[i]))))

            items.sort(key=lambda t: t[0])
            for _, payload in items:
                if payload[0] == "bond":
                    _, x0, y0, x1, y1, bw, col = payload
                    draw.line((x0, y0, x1, y1), fill=col, width=bw)
                    hr = bw * 0.45
                    draw.ellipse((x0 - hr, y0 - hr, x0 + hr, y0 + hr), fill=col)
                    draw.ellipse((x1 - hr, y1 - hr, x1 + hr, y1 + hr), fill=col)
                else:
                    _, s_key, diam, ax, ay = payload
                    sp = scene._get_sprite(s_key, diam, interactive=False)
                    if sp is not None:
                        img.alpha_composite(sp, dest=(int(round(ax - diam * 0.5)), int(round(ay - diam * 0.5))))

            pm = pil_to_qpixmap(img)
            if ck is not None:
                if len(self._cache) >= N_WELCOME_FRAMES * 6:
                    self._cache.clear()
                self._cache[ck] = pm
            self._pixmap = pm
        except Exception:
            self._pixmap = QPixmap()
        self.update()

    def paintEvent(self, _event: Any) -> None:
        if self._pixmap.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(QRectF(0.0, 0.0, float(self.width()), float(self.height())), self._pixmap, QRectF(0, 0, self._pixmap.width(), self._pixmap.height()))


class _CyclesEmblemCanvas(QWidget):
    """Draws live-rendered 32-bit RGBA Blender Cycles Welcome frames transparently over active backdrop."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.frames: list[QPixmap] = []
        self.frame_idx: int = 0
        self.backdrop_mode: str = "dark"

    def set_frames(self, frame_paths: list[str]) -> None:
        loaded: list[QPixmap] = []
        for p in frame_paths:
            pm = QPixmap(p)
            if not pm.isNull():
                loaded.append(pm)
        self.frames = loaded
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        if not self.frames:
            return
        pm = self.frames[self.frame_idx % len(self.frames)]
        side = min(float(self.width()), float(self.height()))
        x = (self.width() - side) * 0.5
        y = (self.height() - side) * 0.5
        painter.drawPixmap(QRectF(x, y, side, side), pm, QRectF(0, 0, pm.width(), pm.height()))


AGENT_SLASH_COMMANDS: tuple[tuple[str, str, str], ...] = (
    ("/polyhedra", "배위 다면체 켜기/꾸미기", "배위 다면체를 켜고 반투명 유리 질감과 모서리를 강조해줘"),
    ("/glow", "특정 원자 발광·헤일로", "중심 금속(또는 선택한) 원자를 발광시키고 부드러운 빛 번짐을 추가해줘"),
    ("/bokeh", "초점·심도(Bokeh) 처리", "선택한(또는 특정) 원소에 초점을 맞추고 배경을 보케 블러 처리해줘"),
    ("/zoom", "확대·카메라 구도 조정", "주요 원소 중심으로 1.6배 확대하고 입체적인 구도로 맞춰줘"),
    ("/studio", "출판용 스튜디오 스타일", "깔끔한 Ball and Stick과 이색 결합, 은은한 광택의 스튜디오 스타일로 맞춰줘"),
    ("/bonds", "결합 모드·표면 분할", "표면 기준 이색 결합(surface split)과 적정 결합 굵기로 설정해줘"),
    ("/colors", "원소/사이트 색상·크기 변경", "원소 또는 사이트 라벨별로 구분되는 색상과 원자 반지름으로 변경해줘"),
    ("/spotlight", "흡착물·관심 원자 강조", "중심 반응 부위/흡착 분자만 강조하고 나머지 배경 원자를 반투명하게 줄여줘"),
    ("/slab", "표면 슬랩 Z-크롭 측면 뷰", "표면 슬랩을 측면 사선 뷰로 맞추고 위아래 진공 여백을 자동으로 크롭해줘"),
    ("/supercell", "슈퍼셀 확장", "결정을 2x2x1 슈퍼셀로 확장해서 보여줘"),
    ("/backdrop", "배경(Dark / White / 투명) 변경", "뷰포트와 저장 배경을 Dark / White / Transparent 중 원하는 것으로 바꿔줘"),
    ("/journal", "저널 규격(DPI·AgX) 설정", "Nature/ACS 1-Col 저널 해상도(600 DPI)와 AgX 톤매핑, 고샘플로 설정해줘"),
    ("/render", "Blender Cycles 고해상도 렌더", "현재 화면 구도 그대로 Blender Cycles 고해상도 PNG를 렌더링해줘"),
    ("/topside", "Top + Side 2면 패널 렌더", "Top 뷰와 Side 뷰를 나란히 합친 Dual-View 패널 PNG를 생성해줘"),
    ("/undo", "방금 AI 작업 되돌리기", "방금 적용한 변경 사항을 되돌려줘"),
    ("/help", "사용 가능한 기능 안내", "현재 불러온 구조 기준으로 지금 바로 쓸 수 있는 스튜디오 기능들을 설명해줘"),
)


class _PromptHistoryLineEdit(QLineEdit):
    """Single-line prompt input with Up/Down command history, Ctrl+Z pass-through, and '/' slash menu."""

    def __init__(self, parent: QWidget | None = None, max_history: int = 100) -> None:
        super().__init__(parent)
        self._max_history = max(1, int(max_history))
        self._history: list[str] = []
        self._hist_idx: int = 0
        self._draft: str = ""
        self._slash_popup: QListWidget | None = None
        self.textChanged.connect(self._on_text_changed_for_slash)

    def load_history(self, items: list[str]) -> None:
        cleaned = [str(x).strip() for x in items if str(x or "").strip()][-self._max_history :]
        self._history = cleaned
        self._hist_idx = len(self._history)
        self._draft = ""

    def record_prompt(self, text: str) -> None:
        val = str(text or "").strip()
        if not val:
            return
        if not self._history or self._history[-1] != val:
            self._history.append(val)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history :]
        self._hist_idx = len(self._history)
        self._draft = ""

    def _ensure_slash_popup(self) -> QListWidget:
        if self._slash_popup is None:
            root = self.window() or self.parentWidget() or self
            pop = QListWidget(root)
            pop.setObjectName("AgentSlashPopup")
            pop.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            pop.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            pop.setStyleSheet(
                "QListWidget#AgentSlashPopup {"
                "  background-color: #161B22; color: #E6EDF3;"
                "  border: 1px solid #30363D; border-radius: 6px; padding: 2px; font-size: 8.5pt;"
                "}"
                "QListWidget#AgentSlashPopup::item { padding: 4px 6px; border-radius: 4px; }"
                "QListWidget#AgentSlashPopup::item:selected { background-color: #14B8A6; color: #0F172A; font-weight: 600; }"
            )
            pop.hide()
            pop.itemClicked.connect(self._accept_slash_item)
            self._slash_popup = pop
        return self._slash_popup

    def _hide_slash_popup(self) -> None:
        if self._slash_popup is not None:
            self._slash_popup.hide()

    def _accept_slash_item(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        tpl = str(item.data(Qt.ItemDataRole.UserRole) or "")
        self._hide_slash_popup()
        if tpl:
            self.setText(tpl)
            self.end(False)
            self.setFocus()

    def _on_text_changed_for_slash(self, text: str) -> None:
        raw = str(text or "")
        if not raw.startswith("/") or " " in raw:
            self._hide_slash_popup()
            return
        query = raw[1:].strip().lower()
        matches = [
            (cmd, desc, tpl)
            for cmd, desc, tpl in AGENT_SLASH_COMMANDS
            if not query or query in cmd.lower() or query in desc.lower() or query in tpl.lower()
        ]
        if not matches:
            self._hide_slash_popup()
            return
        pop = self._ensure_slash_popup()
        pop.clear()
        for cmd, desc, tpl in matches:
            it = QListWidgetItem(f"{cmd}  —  {desc}")
            it.setData(Qt.ItemDataRole.UserRole, tpl)
            it.setToolTip(tpl)
            pop.addItem(it)
        pop.setCurrentRow(0)

        root = pop.parentWidget()
        if root is not None:
            pos = self.mapTo(root, QPoint(0, 0))
            w = max(270, min(self.width() + 48, max(270, root.width() - 16)))
            h = min(220, max(36, len(matches) * 26 + 8))
            x = max(8, min(pos.x(), max(8, root.width() - w - 8)))
            y = max(8, pos.y() - h - 4)
            pop.setGeometry(x, y, w, h)
        pop.show()
        pop.raise_()

    def event(self, ev: Any) -> bool:
        if ev.type() == QEvent.Type.ShortcutOverride:
            if ev.key() == Qt.Key.Key_Escape and self._slash_popup is not None and self._slash_popup.isVisible():
                ev.accept()
                return True
            if (
                ev.matches(QKeySequence.StandardKey.Undo)
                or ev.matches(QKeySequence.StandardKey.Redo)
                or (bool(ev.modifiers() & Qt.KeyboardModifier.ControlModifier) and ev.key() in (Qt.Key.Key_Z, Qt.Key.Key_Y))
            ):
                ev.ignore()
                return False
        return super().event(ev)

    def focusOutEvent(self, event: Any) -> None:
        self._hide_slash_popup()
        super().focusOutEvent(event)

    def keyPressEvent(self, event: Any) -> None:
        mods = event.modifiers()
        plain_mods = mods in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)
        key = event.key()
        if bool(mods & Qt.KeyboardModifier.ControlModifier) and key in (Qt.Key.Key_Z, Qt.Key.Key_Y):
            event.ignore()
            return

        if self._slash_popup is not None and self._slash_popup.isVisible():
            if plain_mods and key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                cnt = self._slash_popup.count()
                if cnt > 0:
                    cur = self._slash_popup.currentRow()
                    nxt = (cur - 1) % cnt if key == Qt.Key.Key_Up else (cur + 1) % cnt
                    self._slash_popup.setCurrentRow(nxt)
                event.accept()
                return
            if plain_mods and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Tab):
                self._accept_slash_item(self._slash_popup.currentItem())
                event.accept()
                return
            if plain_mods and key == Qt.Key.Key_Escape:
                self._hide_slash_popup()
                event.accept()
                return

        if plain_mods and key == Qt.Key.Key_Up and self._history:
            if self._hist_idx == len(self._history):
                self._draft = self.text()
            if self._hist_idx > 0:
                self._hist_idx -= 1
                self.setText(self._history[self._hist_idx])
                self.end(False)
            event.accept()
            return
        if plain_mods and key == Qt.Key.Key_Down and self._history:
            if self._hist_idx < len(self._history):
                self._hist_idx += 1
                if self._hist_idx == len(self._history):
                    self.setText(self._draft)
                else:
                    self.setText(self._history[self._hist_idx])
                self.end(False)
            event.accept()
            return
        super().keyPressEvent(event)


class _AtomListModel(QAbstractListModel):
    """Lightweight virtualized list model formatting visible atom rows lazily."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._symbols: list[str] = []
        self._positions: np.ndarray = np.empty((0, 3), dtype=np.float64)

    def set_atoms(self, symbols: list[str], positions: Any) -> None:
        self.beginResetModel()
        self._symbols = list(symbols)
        pos_arr = np.asarray(positions, dtype=np.float64)
        self._positions = pos_arr.reshape(-1, 3) if pos_arr.size else np.empty((0, 3), dtype=np.float64)
        self.endResetModel()

    def clear(self) -> None:
        self.beginResetModel()
        self._symbols = []
        self._positions = np.empty((0, 3), dtype=np.float64)
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # type: ignore[override]
        if parent.isValid():
            return 0
        return min(len(self._symbols), len(self._positions))

    def data(self, index: QModelIndex, role: int = int(Qt.ItemDataRole.DisplayRole)) -> Any:  # type: ignore[override]
        if not index.isValid():
            return None
        row = index.row()
        if row < 0 or row >= self.rowCount():
            return None
        if role == int(Qt.ItemDataRole.DisplayRole):
            sym = self._symbols[row]
            xyz = self._positions[row]
            return f"{atom_label(row, sym):<5} ({xyz[0]:6.2f}, {xyz[1]:6.2f}, {xyz[2]:6.2f})"
        return None


class _AtomListView(QListView):
    """Virtualized ``QListView`` supporting 10k+ atoms without QListWidget item allocation."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model = _AtomListModel(self)
        self.setModel(self._model)
        self.setUniformItemSizes(True)
        self.setSelectionMode(QListView.SelectionMode.ExtendedSelection)

    def set_atoms(self, symbols: list[str], positions: Any) -> None:
        self._model.set_atoms(symbols, positions)

    def clear(self) -> None:
        self._model.clear()

    def count(self) -> int:
        return self._model.rowCount()

    def selected_rows(self) -> set[int]:
        sm = self.selectionModel()
        if sm is None:
            return set()
        return {idx.row() for idx in sm.selectedRows()}

    def set_selected_rows(self, rows: set[int]) -> None:
        sm = self.selectionModel()
        if sm is None:
            return
        n = self._model.rowCount()
        sel = QItemSelection()
        sorted_valid = sorted(r for r in rows if 0 <= r < n)
        if sorted_valid:
            # Group contiguous rows into QItemSelection ranges for O(runs) selection cost
            start = prev = sorted_valid[0]
            for r in sorted_valid[1:]:
                if r == prev + 1:
                    prev = r
                else:
                    sel.select(self._model.index(start, 0), self._model.index(prev, 0))
                    start = prev = r
            sel.select(self._model.index(start, 0), self._model.index(prev, 0))
        sm.blockSignals(True)
        try:
            sm.select(sel, QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows)
        finally:
            sm.blockSignals(False)


class _WelcomeEmblemWidget(QStackedWidget):
    """Hybrid Welcome 3D emblem: immediate 60fps OpenGL 3D, upgraded seamlessly to live Cycles RGBA."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(240, 220)
        self.backdrop_mode: str = "dark"
        self.frame_idx: int = 0
        self._structure, self._styles = _welcome_logo_spec()
        self._finishes = ("studio", "chalk", "studio", "metallic")
        self._gl_scenes: list[ViewportScene] = []
        self._build_gl_scenes()

        self.gl_emblem = _InstantEmblemCanvas(self)
        self.gl_emblem.setFixedSize(240, 220)
        self.cycles_canvas = _CyclesEmblemCanvas(self)
        self.addWidget(self.gl_emblem)
        self.addWidget(self.cycles_canvas)
        self.setCurrentWidget(self.gl_emblem)
        self.set_frame_index(0)

    def _build_gl_scenes(self) -> None:
        self._gl_scenes.clear()
        for style in self._styles:
            vp = ViewportScene.from_neutral_dict(
                self._structure,
                style=style,
                show_cell=False,
                show_atoms=True,
                show_axes=False,
                show_scale_bar=False,
                show_measure_overlay=False,
                dark_backdrop=True,
            )
            vp.target = np.array([-0.15, -0.005, -0.015], dtype=np.float64)
            vp.ortho_scale = 7.8
            self._gl_scenes.append(vp)

    def set_frame_index(self, idx: int) -> None:
        self.frame_idx = int(idx) % N_WELCOME_FRAMES
        seg_len = max(1, N_WELCOME_FRAMES // 4)
        s_idx = min(3, self.frame_idx // seg_len)
        az = math.radians(35.0 + self.frame_idx * (360.0 / N_WELCOME_FRAMES))
        el = math.radians(20.0)
        view_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        quat = direction_to_quat(view_dir)
        scene = self._gl_scenes[s_idx]
        scene.quat = quat
        scene.dark_backdrop = self.backdrop_mode != "white"

        if self.currentWidget() is self.gl_emblem:
            self.gl_emblem.set_scene(
                scene,
                res_w=240,
                res_h=220,
                dark_backdrop=self.backdrop_mode != "white",
                material_finish=self._finishes[s_idx],
                backdrop_mode=self.backdrop_mode,
                cache_key=self.frame_idx,
            )
        else:
            self.cycles_canvas.frame_idx = self.frame_idx
            self.cycles_canvas.update()

    def set_backdrop_mode(self, mode: str) -> None:
        norm = str(mode or "dark").strip().lower()
        self.backdrop_mode = norm if norm in ("dark", "white", "transparent") else "dark"
        self.gl_emblem.set_backdrop_mode(self.backdrop_mode)
        self.cycles_canvas.backdrop_mode = self.backdrop_mode
        self.set_frame_index(self.frame_idx)

    def upgrade_to_cycles_frames(self, frame_paths: list[str]) -> None:
        self.cycles_canvas.set_frames(frame_paths)
        if self.cycles_canvas.frames:
            self.setCurrentWidget(self.cycles_canvas)
            self.cycles_canvas.frame_idx = self.frame_idx
            self.cycles_canvas.update()


class _WelcomeScreen(QWidget):
    """Branded landing screen with hybrid live 3D emblem, backdrop modes, and 3 quick sample pills."""

    sample_requested = Signal(str)
    open_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.backdrop_mode: str = "dark"
        self.dark_backdrop: bool = True
        self._custom_bg_pixmap: QPixmap | None = None
        self._custom_bg_is_dark: bool = True

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.addStretch(2)

        self.lbl_brand = QLabel("ATMOS  ·  Atomic Modeling Studio")
        self.lbl_brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_brand.setStyleSheet(f"font-size: 11pt; font-weight: 600; color: {PALETTE['accent']};")
        layout.addWidget(self.lbl_brand)

        self.lbl_title = QLabel("Welcome")
        self.lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_title.setStyleSheet(f"font-size: 32pt; font-weight: 600; color: {PALETTE['text']}; margin-bottom: 6px;")
        layout.addWidget(self.lbl_title)

        self.emblem_box = _WelcomeEmblemWidget(self)
        layout.addWidget(self.emblem_box, alignment=Qt.AlignmentFlag.AlignCenter)

        self.lbl_prompt = QLabel("Drag & drop a structure file anywhere  ·  or click Open")
        self.lbl_prompt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_prompt.setStyleSheet(f"font-size: 10pt; color: {PALETTE['text_muted']}; margin-top: 6px;")
        layout.addWidget(self.lbl_prompt)

        self.lbl_formats = QLabel("CIF  ·  POSCAR  ·  XYZ  ·  LAMMPS  ·  XSF  ·  view / style / recipe JSON")
        self.lbl_formats.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_formats.setStyleSheet(f"font-size: 8.5pt; color: {PALETTE['text_disabled']}; margin-bottom: 10px;")
        layout.addWidget(self.lbl_formats)

        self.sample_buttons: dict[str, QPushButton] = {}

        self.lbl_cite = QLabel("Using ATMOS in a publication? Please cite Lee & Kang, Data Intelligence Lab @ PNU")
        self.lbl_cite.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_cite.setStyleSheet(f"font-size: 8pt; color: {PALETTE['text_disabled']}; margin-top: 10px;")
        layout.addWidget(self.lbl_cite)

        layout.addStretch(3)

        self._timer = QTimer(self)
        self._timer.setInterval(65)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self.emblem_box.set_frame_index((self.emblem_box.frame_idx + 1) % N_WELCOME_FRAMES)

    def upgrade_to_cycles_frames(self, frame_paths: list[str]) -> None:
        self.emblem_box.upgrade_to_cycles_frames(frame_paths)

    def set_custom_bg_pixmap(self, pixmap: QPixmap | None, is_dark: bool = True) -> None:
        self._custom_bg_pixmap = pixmap
        self._custom_bg_is_dark = bool(is_dark)
        self.set_backdrop_mode(self.backdrop_mode)

    def set_backdrop_mode(self, mode: str) -> None:
        norm = str(mode or "dark").strip().lower()
        self.backdrop_mode = norm if norm in ("dark", "white", "transparent", "image") else "dark"
        self.dark_backdrop = (
            self._custom_bg_is_dark if self.backdrop_mode == "image" else (self.backdrop_mode == "dark")
        )
        if self.dark_backdrop:
            self.lbl_brand.setStyleSheet(f"font-size: 11pt; font-weight: 600; color: {PALETTE['accent']};")
            self.lbl_title.setStyleSheet(f"font-size: 32pt; font-weight: 600; color: {PALETTE['text']}; margin-bottom: 6px;")
            self.lbl_prompt.setStyleSheet(f"font-size: 10pt; color: {PALETTE['text_muted']}; margin-top: 6px;")
            self.lbl_formats.setStyleSheet(f"font-size: 8.5pt; color: {PALETTE['text_disabled']}; margin-bottom: 10px;")
            self.lbl_cite.setStyleSheet(f"font-size: 8pt; color: {PALETTE['text_disabled']}; margin-top: 10px;")
        else:
            self.lbl_brand.setStyleSheet("font-size: 11pt; font-weight: 600; color: #2D7A78;")
            self.lbl_title.setStyleSheet("font-size: 32pt; font-weight: 600; color: #0F172A; margin-bottom: 6px;")
            self.lbl_prompt.setStyleSheet("font-size: 10pt; color: #334155; margin-top: 6px;")
            self.lbl_formats.setStyleSheet("font-size: 8.5pt; color: #475569; margin-bottom: 10px;")
            self.lbl_cite.setStyleSheet("font-size: 8pt; color: #475569; margin-top: 10px;")
        self.emblem_box.set_backdrop_mode(self.backdrop_mode)
        self.update()

    def set_dark_backdrop(self, dark: bool) -> None:
        self.set_backdrop_mode("dark" if dark else "white")

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        if self.backdrop_mode == "white":
            painter.fillRect(self.rect(), QColor("#FFFFFF"))
        elif self.backdrop_mode == "transparent":
            draw_checkerboard(painter, QRectF(self.rect()), tile_px=12)
        elif self.backdrop_mode == "image" and self._custom_bg_pixmap is not None and not self._custom_bg_pixmap.isNull():
            draw_cover_pixmap(painter, QRectF(self.rect()), self._custom_bg_pixmap)
        else:
            grad = QRadialGradient(
                QPointF(self.width() * 0.5, self.height() * 0.46),
                max(220.0, max(self.width(), self.height()) * 0.58),
            )
            grad.setColorAt(0.0, QColor("#151E27"))
            grad.setColorAt(1.0, QColor(PALETTE["bg"]))
            painter.fillRect(self.rect(), grad)


class _CommandPaletteDialog(QDialog):
    """Filterable Ctrl+K command palette for rapid ATMOS Studio actions."""

    def __init__(self, entries: list[dict[str, Any]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Command Palette (Ctrl+K)")
        self.resize(460, 360)
        self._entries = entries
        self._filtered: list[dict[str, Any]] = []
        self.selected_entry: dict[str, Any] | None = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Type a command (e.g. legend, fog, vectors, cam, render)...")
        self.search_edit.textChanged.connect(self._refilter)
        self.search_edit.installEventFilter(self)
        lay.addWidget(self.search_edit)

        self.list_widget = QListWidget()
        self.list_widget.itemActivated.connect(self._accept_item)
        self.list_widget.itemDoubleClicked.connect(self._accept_item)
        lay.addWidget(self.list_widget, 1)

        hint = QLabel("Enter to run  ·  Up/Down to navigate  ·  Esc to close")
        hint.setStyleSheet("color: #94A3B8; font-size: 11px;")
        lay.addWidget(hint)

        self._refilter("")
        self.search_edit.setFocus()

    def _refilter(self, query: str) -> None:
        q = str(query or "").strip().lower()
        terms = [t for t in q.split() if t]
        self.list_widget.clear()
        self._filtered = []
        for entry in self._entries:
            hay = f"{entry.get('label', '')} {entry.get('category', '')} {entry.get('keywords', '')}".lower()
            if all(t in hay for t in terms):
                self._filtered.append(entry)
                sc = str(entry.get("shortcut") or "").strip()
                cat = str(entry.get("category") or "").strip()
                prefix = f"[{cat}] " if cat else ""
                suffix = f"   ({sc})" if sc else ""
                item = QListWidgetItem(f"{prefix}{entry.get('label', '')}{suffix}")
                self.list_widget.addItem(item)
        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def _accept_item(self, *_args: Any) -> None:
        row = self.list_widget.currentRow()
        if 0 <= row < len(self._filtered):
            self.selected_entry = self._filtered[row]
            self.accept()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self.search_edit and event.type() == QEvent.Type.KeyPress:
            k = event.key()  # type: ignore[attr-defined]
            if k in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                cur = self.list_widget.currentRow()
                n = self.list_widget.count()
                if n > 0:
                    nxt = (cur + 1) % n if k == Qt.Key.Key_Down else (cur - 1) % n
                    self.list_widget.setCurrentRow(nxt)
                return True
            if k in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._accept_item()
                return True
        return super().eventFilter(obj, event)


class AtomicStudioQtWindow(QMainWindow):
    """PySide6 + OpenGL 3.3 commercial desktop studio for ATMOS."""

    def __init__(
        self,
        initial_input: str | None = None,
        initial_style: str | None = None,
        initial_view: str | None = None,
        prompt_missing_blender: bool = False,
        enable_welcome_cycles: bool | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("ATMOS — Atomic Modeling Studio")
        self.setAcceptDrops(True)

        screen = QApplication.primaryScreen()
        if screen is not None:
            ag = screen.availableGeometry()
            w = min(1480, max(940, ag.width() - 32))
            h = min(920, max(640, ag.height() - 48))
        else:
            w, h = 1360, 860
        self.resize(w, h)
        self.setMinimumSize(880, 580)

        self._preview_tmp_dir = tempfile.TemporaryDirectory(prefix="atomic_qt_prev_")
        self._temp_view_files: list[Path] = []
        self._recent_files: list[str] = []

        self._structure_cache: dict[str, Any] | None = None
        self._base_structure_cache: dict[str, Any] | None = None
        self._trajectory_frames: list[dict[str, Any]] = []
        self._trajectory_index: int = 0
        self._structure_version: int = 0
        self._written_struct_version: int = -1
        self._structure_summary: str = ""

        self._vp_scene: ViewportScene | None = None
        self._vp_base_radii: np.ndarray | None = None
        self._last_highres_render: dict[str, Any] | None = None
        self._use_interactive_cam: bool = False
        self._selected_atoms: set[int] = set()
        self._selection_order: list[int] = []
        self._custom_element_colors: dict[str, str] = {}
        self._custom_atom_colors: dict[int, str] = {}
        self._custom_atom_materials: dict[int, str] = {}
        self._custom_atom_styles: dict[int, str] = {}
        self._custom_ai_models: dict[str, str] = {}
        self._added_ai_models: dict[str, list[str]] = {}
        self._light_atom_indices: set[int] = set()
        self._light_custom_color: str = ""
        self._pending_style_path: str | None = str(initial_style).strip() if initial_style else None
        self._pending_view_path: str | None = str(initial_view).strip() if initial_view else None
        self._style_light_entries: list[dict[str, Any]] = []
        self._explicit_style_active: bool = bool(initial_style)
        self._ai_style_overrides: dict[str, Any] = {}
        self._annotations: list[dict[str, Any]] = []
        self._camera_bookmarks: dict[str, dict[str, Any]] = {}
        self.dev_sample_buttons: dict[str, QPushButton] = {}
        self._pending_dev_preset_actions: list[dict[str, Any]] | None = None
        self._active_dev_sample_key: str = ""
        self._ai_providers: list[AiProviderInfo] = []
        self._ai_chat_history: list[tuple[str, str]] = []
        self._ai_req_seq: int = 0
        self._ai_busy: bool = False
        self._ai_cancel_event: threading.Event | None = None
        self._ai_req_struct_ver: int = 0
        self._ai_req_input: str = ""
        self._last_failed_ai_prompt: str = ""
        self._ai_alt_model_suggestion: str = ""
        self._ai_auth_seq: int = 0
        self._ai_auth_probed_once: bool = False
        self._ai_login_watch_id: int = 0
        self._ai_watching_provider_id: str = ""
        self._last_error_message: str = ""
        self._dof_focus_atoms: set[int] = set()
        self._key_light_azimuth: float | None = None
        self._key_light_elevation: float | None = None
        self._dwm_applied: bool = False
        self._inspector_open: bool = True
        self._last_inspector_width: int = 336
        self._show_atoms: bool = True
        self._style_file_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._raw_preview_pil: Any = None
        self._show_examples_tab: bool = bool(ENABLE_DEV_TAB)
        self._examples_tab_idx: int = -1
        self._user_backdrop_choice: str = "Dark"
        self._custom_bg_image_path: str = ""
        self._custom_save_bg_image_path: str = ""
        self._custom_bg_pil: Any = None
        self._custom_save_bg_pil: Any = None
        self._skip_next_bg_activated: bool = False
        self._skip_next_save_bg_activated: bool = False
        self._blender_probe_failed: bool = False
        self._atom_list_sig: Any = None
        self._render_snap: dict[str, Any] | None = None
        self._review_active: bool = False
        self._preview_stage_two_pending: bool = False
        self._key_preview_timer = QTimer(self)
        self._key_preview_timer.setSingleShot(True)
        self._key_preview_timer.setInterval(250)
        self._key_preview_timer.timeout.connect(self._request_blender_preview)
        self._toast_timer = QTimer(self)
        self._toast_timer.setSingleShot(True)
        self._toast_timer.timeout.connect(self._on_toast_timeout)
        self._closing: bool = False
        self._inspect_debounce = QTimer(self)
        self._inspect_debounce.setSingleShot(True)
        self._inspect_debounce.setInterval(140)
        self._inspect_debounce.timeout.connect(self._schedule_inspect)

        self._history = UndoHistory(max_depth=50)
        self._restoring_history: bool = False

        self._inspect_seq: int = 0
        self._preview_seq: int = 0
        self._busy: bool = False
        self._render_cancelled: bool = False
        self._active_render_proc: subprocess.Popen[str] | None = None
        self._task_start: float = 0.0
        self._target_dpi: int = 300
        self._res_w: int = 1400
        self._res_h: int = 1400
        self._style_preset_value: str = "default"
        self._view_preset_value: str = "iso"
        self._view_file_value: str = ""
        self._crop_z_mode: str = "none"
        self._crop_z_custom: str = "2.0,4.0"
        self._pending_blender_exe: str = ""
        self._prompt_missing_blender = prompt_missing_blender

        self._bridge = _WorkerBridge(self)
        self._bridge.inspect_done.connect(self._on_inspect_done)
        self._bridge.preview_done.connect(self._on_preview_done)
        self._bridge.preview_err.connect(self._on_preview_err)
        self._bridge.preview_status.connect(self._on_preview_status)
        self._bridge.render_log.connect(self._append_log)
        self._bridge.render_done.connect(self._on_render_done)
        self._bridge.panel_done.connect(self._on_panel_done)
        self._bridge.batch_done.connect(self._on_batch_done)
        self._bridge.welcome_cycles_ready.connect(self._on_welcome_cycles_ready)
        self._bridge.ai_done.connect(self._on_ai_response_done)
        self._bridge.ai_auth_done.connect(self._on_ai_auth_probed)

        self._welcome_cycles_worker = _WelcomeCyclesWorker(
            on_ready=lambda paths: self._bridge.welcome_cycles_ready.emit(paths),
        )
        self._enable_welcome_cycles: bool = (
            bool(prompt_missing_blender) if enable_welcome_cycles is None else bool(enable_welcome_cycles)
        )

        self._preview_worker = BlenderPreviewWorker(
            on_done=lambda seq, out_p: self._bridge.preview_done.emit(int(seq), str(out_p)),
            on_error=lambda seq, msg: self._bridge.preview_err.emit(int(seq), str(msg)),
            on_status=lambda seq, msg: self._bridge.preview_status.emit(int(seq), str(msg)),
        )

        self._build_ui()
        self._bind_shortcuts()
        self._detect_blender_initial()
        if self._prompt_missing_blender:
            self.load_session_from()

        if initial_input:
            self.open_path(initial_input, style_override=initial_style, view_override=initial_view)
        else:
            if initial_style:
                self._select_style_value(initial_style)
            if initial_view and Path(initial_view).expanduser().is_file():
                self._view_file_value = str(Path(initial_view).expanduser())
                self._apply_loaded_view_state(self._view_file_value)
            if self._enable_welcome_cycles:
                blender_exe = self.entry_blender.text().strip()
                welcome_cache_ok = True
                if sys.platform == "darwin":
                    cache_dir = Path.home() / ".atmos" / "cache" / "welcome_v2"
                    welcome_cache_ok = all((cache_dir / f"final_{k:02d}.png").is_file() for k in range(N_WELCOME_FRAMES))
                if welcome_cache_ok and blender_exe and Path(blender_exe).is_file():
                    QTimer.singleShot(250, lambda b=blender_exe: self._start_welcome_cycles_if_open(b))
        if self._prompt_missing_blender:
            QTimer.singleShot(150, self._probe_ai_auth_async)

    def _start_welcome_cycles_if_open(self, blender_exe: str) -> None:
        if self._welcome_cycles_worker._stopped:
            return
        if self.canvas_stack.currentWidget() is self.welcome_widget:
            self._welcome_cycles_worker.start(blender_exe)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Hidden path line-edit kept synced with the Top Bar Document Pill for CLI/tests/session persistence
        self.entry_input = QLineEdit(central)
        self.entry_input.setObjectName("DocPathInput")
        self.entry_input.returnPressed.connect(self._on_input_entered)
        self.entry_input.hide()

        # ---- Unified Borderless Top Bar (1:1 mockup layout) ----
        tb = QFrame(central)
        tb.setObjectName("TopUnifiedBar")
        tb.setFixedHeight(58)
        tb_layout = QHBoxLayout(tb)
        tb_layout.setContentsMargins(18, 7, 16, 7)
        tb_layout.setSpacing(5)

        lbl_brand = QLabel("ATMOS")
        lbl_brand.setObjectName("BrandLabel")
        lbl_brand.setStyleSheet("color: #F2F6FA; font-size: 20px; font-weight: 700; letter-spacing: 0.7px;")
        tb_layout.addWidget(lbl_brand)

        sep_brand = QFrame(tb)
        sep_brand.setFixedSize(1, 26)
        sep_brand.setStyleSheet("background: rgba(255, 255, 255, 0.10); border: none;")
        tb_layout.addSpacing(5)
        tb_layout.addWidget(sep_brand)
        tb_layout.addSpacing(3)

        # Borderless 2-line stacked Document Block (filename over atom count + chevron)
        self.btn_open = DocumentPillButton(tb)
        self.btn_open.setToolTip("Open structure file, switch recent files, or save view (Ctrl+O)")
        self._doc_menu = QMenu(self.btn_open)
        self._recent_menu = QMenu("Recent Files", self._doc_menu)
        self._act_open_file = self._doc_menu.addAction("Open Structure File...\tCtrl+O", self._browse_input)
        self._doc_menu.addMenu(self._recent_menu)
        self._doc_menu.addSeparator()
        self._doc_menu.addAction("Save View (.view.json)...", self._on_save_view_json)
        self._doc_menu.addAction("Save Companion Pack (.style + .view)...", self._on_save_companion_pack)
        self.btn_open.clicked.connect(self._show_doc_pill_menu)
        tb_layout.addWidget(self.btn_open)

        tb_layout.addStretch(1)

        # Centered Recessed Segmented Mode Switcher (1:1 mockup mode hierarchy)
        nav_specs = [
            (0, "Appearance", "Finish, palette, representation, structure & advanced slicing/supercell"),
            (2, "Lighting", "Key Light Hemisphere, camera presets & Bokeh depth of field"),
            (1, "Selection", "Atom selection, opacity, measurements & per-atom overrides"),
            (5, "Render", "Resolution, DPI, samples, backdrop & Blender output settings"),
            (3, "Agent", "Studio Agent AI assistant"),
            (4, "Ex", "Built-in example structures and presets"),
        ]
        self.top_mode_bar = TopModeBar(nav_specs, tb)
        self.top_mode_bar.mode_clicked.connect(self._on_nav_mode_clicked)
        tb_layout.addWidget(self.top_mode_bar)

        tb_layout.addStretch(1)

        # Right Canvas & Export Controls
        self.backdrop_dots = BackdropDotPicker(tb)
        self.backdrop_dots.mode_selected.connect(self._on_backdrop_dot_selected)
        tb_layout.addWidget(self.backdrop_dots)

        sep_top = QFrame(tb)
        sep_top.setFixedSize(1, 20)
        sep_top.setStyleSheet("background: rgba(255, 255, 255, 0.10); border: none;")
        tb_layout.addWidget(sep_top)

        self.btn_undo = VectorIconButton("undo", "Undo visual edit (Ctrl+Z)", size=34, parent=tb)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo = VectorIconButton("redo", "Redo visual edit (Ctrl+Y)", size=34, parent=tb)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_copy = QPushButton("Copy", tb)
        self.btn_copy.setProperty("ghost", "true")
        self.btn_copy.setFixedHeight(36)
        self.btn_copy.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_copy.setToolTip("Copy current viewport or composited render to clipboard (Ctrl+C)")
        self.btn_copy.clicked.connect(self._on_copy_image)

        self.btn_render = QPushButton("Render", tb)
        self.btn_render.setProperty("primary", "true")
        self.btn_render.setFixedHeight(38)
        self.btn_render.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_render.setToolTip("Render publication-grade PNG in Blender Cycles (Ctrl+R · Click ▾ or right-click for Top+Side & Batch)")
        self.btn_render.clicked.connect(self._on_render)
        self.btn_render.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_render.customContextMenuRequested.connect(self._show_render_dropdown_menu)

        self.btn_render_menu = VectorIconButton(
            "chevron_down",
            "Render & export options (Top+Side, Batch, Blender, Folder, Export BG)",
            size=24,
            parent=tb,
        )
        self.btn_render_menu.clicked.connect(self._show_render_dropdown_menu)

        self._render_menu = QMenu(self.btn_render)
        self._act_render_png = self._render_menu.addAction("Render High-Res PNG\tCtrl+R", self._on_render)
        self._act_render_panel = self._render_menu.addAction("Render Top + Side Panel", self._on_render_top_side_panel)
        self._act_render_batch = self._render_menu.addAction("Batch Render Folder...", self._on_batch_render)
        self._render_menu.addSeparator()
        self._act_open_blender = self._render_menu.addAction("Open in Blender", self._on_open_in_blender)
        self._act_open_folder = self._render_menu.addAction("Show Output Folder", self._on_open_folder)
        self._render_menu.addSeparator()
        bg_sub = self._render_menu.addMenu("Export Background")
        self._save_bg_action_group = QActionGroup(self)
        self._save_bg_action_group.setExclusive(True)
        self._save_bg_actions: dict[str, QAction] = {}
        for bg_lbl in ("Transparent", "Dark", "White", "Custom Image..."):
            act_bg = bg_sub.addAction(bg_lbl)
            act_bg.setCheckable(True)
            if bg_lbl == "Transparent":
                act_bg.setChecked(True)
            act_bg.triggered.connect(lambda _c=False, lbl=bg_lbl: self._select_save_bg_from_menu(lbl))
            self._save_bg_action_group.addAction(act_bg)
            self._save_bg_actions[bg_lbl] = act_bg

        self.btn_more = VectorIconButton("more", "Fit View, Command Palette, Cycles Log, Help & Settings", size=34, parent=tb)
        self._more_menu = QMenu(self.btn_more)
        self._more_menu.addAction("Fit View\tR", self._on_fit_view)
        self._more_menu.addAction("Command Palette...\tCtrl+K", self.open_command_palette)
        self._more_menu.addSeparator()
        self._act_toggle_log = self._more_menu.addAction("Show Cycles Log")
        self._act_toggle_log.setCheckable(True)
        self._act_toggle_log.toggled.connect(self._toggle_log_panel)
        self._more_menu.addAction("Keyboard Shortcuts...\tF1", self._show_shortcuts_dialog)
        self._more_menu.addAction("Cite ATMOS (BibTeX)...", self._show_citation_dialog)
        self._more_menu.addAction("Report Bug / Feedback...", self._show_report_dialog)
        self._more_menu.addSeparator()
        self._more_menu.addAction("Settings...\tCtrl+,", self._show_settings_dialog)
        self.btn_more.clicked.connect(self._show_more_menu)

        self.btn_toggle_inspector = VectorIconButton("inspector", "Show / Hide Right Inspector (Ctrl+\\)", size=34, parent=tb)
        self.btn_toggle_inspector.setCheckable(True)
        self.btn_toggle_inspector.setChecked(True)
        self.btn_toggle_inspector.clicked.connect(self.toggle_inspector)

        # Keep lightweight hidden compatibility hooks verified by test suite
        self.btn_cite = QPushButton("Cite", tb)
        self.btn_cite.clicked.connect(self._show_citation_dialog)
        self.btn_cite.hide()
        self.btn_report = QPushButton("Report", tb)
        self.btn_report.clicked.connect(self._show_report_dialog)
        self.btn_report.hide()
        self.btn_settings = QPushButton("", tb)
        self.btn_settings.clicked.connect(self._show_settings_dialog)
        self.btn_settings.hide()

        for w_item in (
            self.btn_undo,
            self.btn_redo,
            self.btn_copy,
            self.btn_render,
            self.btn_render_menu,
            self.btn_more,
            self.btn_toggle_inspector,
        ):
            tb_layout.addWidget(w_item)

        root_layout.addWidget(tb)

        # ---- Main Horizontal Splitter: [Full-Bleed 3D Canvas | Collapsible Right Inspector] ----
        self.splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.splitter.setHandleWidth(1)
        root_layout.addWidget(self.splitter, 1)

        # ---- Left/Center Workspace (Full-Bleed 3D Viewport + Floating Overlay Pills) ----
        workspace = QWidget(self.splitter)
        ws_layout = QVBoxLayout(workspace)
        ws_layout.setContentsMargins(0, 0, 0, 0)
        ws_layout.setSpacing(0)

        self.v_splitter = QSplitter(Qt.Orientation.Vertical)
        ws_layout.addWidget(self.v_splitter, 1)

        center_holder = QWidget()
        center_v = QVBoxLayout(center_holder)
        center_v.setContentsMargins(0, 0, 0, 0)
        center_v.setSpacing(0)

        self.canvas_stack = QStackedWidget()
        self.welcome_widget = _WelcomeScreen()
        self.welcome_widget.sample_requested.connect(self.load_builtin_sample)
        self.welcome_widget.open_requested.connect(self._browse_input)
        self.viewport = AtomicGLViewport()
        self.viewport.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.viewport.customContextMenuRequested.connect(self._on_viewport_context_menu)
        self.viewport.camera_changed.connect(self._on_gl_camera_changed)
        self.viewport.camera_settled.connect(self._on_gl_camera_settled)
        self.viewport.axes_moved.connect(self._on_axes_moved)
        self.viewport.legend_moved.connect(self._on_legend_moved)
        self.viewport.annotation_moved.connect(self._on_annotation_moved)
        self.viewport.atom_clicked.connect(self._on_gl_atom_clicked)
        self.viewport.interaction_started.connect(self._on_gl_interaction_started)
        self.viewport.installEventFilter(self)

        self.canvas_stack.addWidget(self.welcome_widget)
        center_v.addWidget(self.canvas_stack, 1)

        # Floating Centered Bottom Selection Pill (hovers over 3D canvas like mockup_2; 0px when hidden)
        self.selection_strip = QFrame(self.viewport)
        self.selection_strip.setObjectName("FloatingPill")
        self.selection_strip.setMinimumHeight(44)
        sel_s_lay = QHBoxLayout(self.selection_strip)
        sel_s_lay.setContentsMargins(18, 6, 14, 6)
        sel_s_lay.setSpacing(8)
        self.lbl_sel_strip = QLabel("")
        self.lbl_sel_strip.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_sel_strip.setStyleSheet("font-size: 13.5px;")
        sel_s_lay.addWidget(self.lbl_sel_strip)
        sel_div = QFrame(self.selection_strip)
        sel_div.setFixedSize(1, 16)
        sel_div.setStyleSheet("background: rgba(255, 255, 255, 0.14); border: none;")
        sel_s_lay.addWidget(sel_div)
        self.btn_strip_pin = QPushButton("Pin Angle")
        self.btn_strip_pin.setProperty("ghost", "true")
        self.btn_strip_pin.setStyleSheet(f"color: {PALETTE['accent_hover']};")
        self.btn_strip_pin.clicked.connect(self._on_pin_measure)
        self.btn_strip_spotlight = QPushButton("Spotlight")
        self.btn_strip_spotlight.setProperty("ghost", "true")
        self.btn_strip_spotlight.clicked.connect(self._apply_spotlight)
        self.btn_strip_clear = QPushButton("Clear")
        self.btn_strip_clear.setProperty("ghost", "true")
        self.btn_strip_clear.clicked.connect(self._clear_selection)
        self.btn_strip_more = VectorIconButton(
            "more",
            "More selection actions (Expand Shell, Set as Light, Pin Tilt, Add Caption)",
            size=28,
            parent=self.selection_strip,
        )
        self._strip_more_menu = QMenu(self.btn_strip_more)
        self._strip_more_menu.addAction("Expand Shell", self._on_expand_shell)
        self._strip_more_menu.addAction("Set as Light Source", self._on_set_selected_as_light)
        self._strip_more_menu.addSeparator()
        self._strip_more_menu.addAction("Pin Tilt (+z)", self._on_pin_tilt)
        self._strip_more_menu.addAction("Add Caption...", lambda: self._on_pin_caption())
        self.btn_strip_more.clicked.connect(
            lambda: self._strip_more_menu.exec(self.btn_strip_more.mapToGlobal(self.btn_strip_more.rect().topRight()))
        )
        for b in (
            self.btn_strip_pin,
            self.btn_strip_spotlight,
            self.btn_strip_clear,
            self.btn_strip_more,
        ):
            sel_s_lay.addWidget(b)
        self.selection_strip.hide()

        # Floating Centered Bottom Render Review Pill (hovers over canvas after High-Res / Top+Side like mockup_3)
        self.review_strip = QFrame(self.viewport)
        self.review_strip.setObjectName("FloatingPill")
        self.review_strip.setMinimumHeight(44)
        rev_lay = QHBoxLayout(self.review_strip)
        rev_lay.setContentsMargins(20, 6, 12, 6)
        rev_lay.setSpacing(10)
        self.lbl_review_info = QLabel("")
        self.lbl_review_info.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_review_info.setStyleSheet("font-size: 13.5px;")
        rev_lay.addWidget(self.lbl_review_info)
        btn_rev_blender = QPushButton("Open in Blender")
        btn_rev_blender.setProperty("tonal", "true")
        btn_rev_blender.clicked.connect(self._on_open_in_blender)
        btn_rev_folder = QPushButton("Show in Folder")
        btn_rev_folder.setProperty("tonal", "true")
        btn_rev_folder.clicked.connect(self._on_open_folder)
        btn_rev_live = QPushButton("Back to Live 3D")
        btn_rev_live.setProperty("primary", "true")
        btn_rev_live.clicked.connect(self._on_back_to_live_3d)
        for b in (btn_rev_blender, btn_rev_folder, btn_rev_live):
            rev_lay.addWidget(b)
        self.review_strip.hide()

        # Floating Status Toast (only visible while busy rendering; replaces legacy QStatusBar)
        self.status_toast = QFrame(self.viewport)
        self.status_toast.setObjectName("StatusToast")
        st_lay = QHBoxLayout(self.status_toast)
        st_lay.setContentsMargins(16, 7, 14, 7)
        st_lay.setSpacing(10)
        self.lbl_status = QLabel("Ready — OpenGL 3D + Auto Cycles Preview ready")
        self.lbl_status.setStyleSheet(f"color: {PALETTE['text_muted']}; font-size: 13px;")
        st_lay.addWidget(self.lbl_status)
        self.render_progress = QProgressBar()
        self.render_progress.setRange(0, 0)
        self.render_progress.setFixedSize(120, 6)
        self.render_progress.hide()
        st_lay.addWidget(self.render_progress)
        self.btn_cancel_render = QPushButton("Cancel")
        self.btn_cancel_render.setProperty("danger", "true")
        self.btn_cancel_render.setFixedHeight(26)
        self.btn_cancel_render.clicked.connect(self._on_cancel_render)
        self.btn_cancel_render.hide()
        st_lay.addWidget(self.btn_cancel_render)
        self.status_toast.hide()

        # Multi-frame trajectory strip (visible only when len(frames) > 1)
        self.traj_bar = QFrame()
        self.traj_bar.setObjectName("ToolbarFrame")
        traj_l = QHBoxLayout(self.traj_bar)
        traj_l.setContentsMargins(10, 4, 10, 4)
        traj_l.setSpacing(6)
        self.btn_prev_frame = QPushButton("◀")
        self.btn_prev_frame.setProperty("ghost", "true")
        self.btn_prev_frame.setProperty("iconbtn", "true")
        self.btn_prev_frame.setFixedSize(26, 24)
        self.btn_prev_frame.clicked.connect(lambda: self._step_frame(-1))
        self.slider_frame = SleekSlider(Qt.Orientation.Horizontal)
        self.slider_frame.setMinimum(0)
        self.slider_frame.setMaximum(0)
        self.slider_frame.valueChanged.connect(self._on_frame_slider_changed)
        self.slider_frame.sliderReleased.connect(self._request_blender_preview)
        self.btn_next_frame = QPushButton("▶")
        self.btn_next_frame.setProperty("ghost", "true")
        self.btn_next_frame.setProperty("iconbtn", "true")
        self.btn_next_frame.setFixedSize(26, 24)
        self.btn_next_frame.clicked.connect(lambda: self._step_frame(1))
        self.btn_play_traj = QPushButton("Play")
        self.btn_play_traj.setProperty("ghost", "true")
        self.btn_play_traj.setCheckable(True)
        self.btn_play_traj.setToolTip("Play / Pause multi-frame trajectory")
        self.btn_play_traj.toggled.connect(self._toggle_traj_play)
        self.lbl_frame = QLabel("Frame 1/1")
        self.lbl_frame.setObjectName("MutedLabel")
        traj_l.addWidget(self.btn_prev_frame)
        traj_l.addWidget(self.slider_frame, 1)
        traj_l.addWidget(self.btn_next_frame)
        traj_l.addWidget(self.btn_play_traj)
        traj_l.addWidget(self.lbl_frame)
        self.traj_bar.hide()
        center_v.addWidget(self.traj_bar)
        self._traj_play_timer = QTimer(self)
        self._traj_play_timer.setInterval(350)
        self._traj_play_timer.timeout.connect(self._advance_traj_play)

        self.v_splitter.addWidget(center_holder)

        # Collapsible Log panel
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(90)
        self.log_box.hide()
        self.v_splitter.addWidget(self.log_box)
        self.v_splitter.setStretchFactor(0, 5)
        self.v_splitter.setStretchFactor(1, 1)

        # ---- Collapsible Right Inspector (316-380px, clean calm layout matching mockup_1) ----
        self.sidebar = QFrame(self.splitter)
        self.sidebar.setObjectName("SidebarPanel")
        self.sidebar.setMinimumWidth(316)
        self.sidebar.setMaximumWidth(380)
        sb_layout = QVBoxLayout(self.sidebar)
        sb_layout.setContentsMargins(16, 14, 16, 14)
        sb_layout.setSpacing(10)

        # Top Scope Header (two-tone 'Scope: Scene' + subtle divider matching mockup_1)
        scope_row = QHBoxLayout()
        scope_row.setContentsMargins(2, 0, 2, 2)
        self.lbl_scope = ScopeHeaderLabel("Scope: Scene")
        scope_row.addWidget(self.lbl_scope, 1)
        sb_layout.addLayout(scope_row)
        sb_layout.addWidget(HairlineDivider())

        self.lammps_row_widget = QWidget()
        lm_lay = QHBoxLayout(self.lammps_row_widget)
        lm_lay.setContentsMargins(0, 0, 0, 0)
        lm_lay.setSpacing(6)
        lbl_tm = QLabel("Types")
        lbl_tm.setObjectName("MutedLabel")
        self.entry_type_map = QLineEdit()
        self.entry_type_map.setPlaceholderText("LAMMPS type map: 1=Pt,2=C,3=O")
        self.entry_type_map.setToolTip("Optional element mapping for LAMMPS data/dump numeric atom types")
        self.entry_type_map.editingFinished.connect(self._schedule_inspect)
        lm_lay.addWidget(lbl_tm)
        lm_lay.addWidget(self.entry_type_map, 1)
        self.lammps_row_widget.hide()
        sb_layout.addWidget(self.lammps_row_widget)

        # Stacked Inspector Pages (QTabWidget with hidden tabBar — driven cleanly by centered Top Bar mode switcher)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_view_tab(), "View")
        self.tabs.addTab(self._build_select_tab(), "Select")
        self.tabs.addTab(self._build_scene_tab(), "Scene")
        self.tabs.addTab(self._build_ai_tab(), "Agent")
        self._examples_tab_idx = self.tabs.addTab(self._build_dev_tab(), "Examples")
        self._render_tab_idx = self.tabs.addTab(self._build_render_tab(), "Render")
        self.tabs.setTabVisible(self._examples_tab_idx, self._show_examples_tab)
        self.tabs.tabBar().hide()
        self.tabs.currentChanged.connect(self._on_main_tab_changed)
        sb_layout.addWidget(self.tabs, 1)
        self._sync_top_nav_pills()
        self._sync_bottom_pills()

        self.splitter.addWidget(workspace)
        self.splitter.addWidget(self.sidebar)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setCollapsible(0, False)
        self.splitter.setCollapsible(1, False)
        self.splitter.setSizes([1044, 336])
        self.splitter.splitterMoved.connect(lambda _p, _i: self._clamp_inspector_splitter())

        # Hide legacy QStatusBar so the 3D canvas extends cleanly to the bottom edge
        self.statusBar().hide()

    def _show_doc_pill_menu(self) -> None:
        self._doc_menu.exec(self.btn_open.mapToGlobal(self.btn_open.rect().bottomLeft()))

    def _show_render_dropdown_menu(self, *_args: Any) -> None:
        self._sync_save_bg_menu_checks()
        anchor = getattr(self, "btn_render_menu", self.btn_render)
        self._render_menu.exec(anchor.mapToGlobal(anchor.rect().bottomRight()))

    def _show_more_menu(self) -> None:
        self._more_menu.exec(self.btn_more.mapToGlobal(self.btn_more.rect().bottomRight()))

    def _sync_save_bg_menu_checks(self) -> None:
        if not hasattr(self, "_save_bg_actions") or not hasattr(self, "combo_save_bg"):
            return
        cur = self.combo_save_bg.currentText().strip()
        for lbl, act in self._save_bg_actions.items():
            act.setChecked(lbl.lower() == cur.lower())

    def _select_save_bg_from_menu(self, label: str) -> None:
        if not hasattr(self, "combo_save_bg"):
            return
        if label.strip().lower() == "custom image...":
            if self._browse_custom_bg_image("export"):
                self._sync_save_bg_menu_checks()
            else:
                self._sync_save_bg_menu_checks()
            return
        self.combo_save_bg.setCurrentText(label)
        self._sync_save_bg_menu_checks()

    def _on_backdrop_dot_selected(self, label: str) -> None:
        if hasattr(self, "combo_backdrop"):
            self.combo_backdrop.setCurrentText(label)

    def _flash_status(self, text: str, duration_ms: int = 2400) -> None:
        self.lbl_status.setText(text)
        if not text.strip() or not hasattr(self, "status_toast"):
            return
        if self._busy:
            self.status_toast.show()
            self._reposition_canvas_overlays()
            return
        self.render_progress.hide()
        self.btn_cancel_render.hide()
        self.status_toast.show()
        self._reposition_canvas_overlays()
        self._toast_timer.start(max(400, int(duration_ms)))

    def _on_toast_timeout(self) -> None:
        if not self._busy and hasattr(self, "status_toast"):
            self.status_toast.hide()

    def _sync_bottom_pills(self) -> None:
        if not hasattr(self, "review_strip") or not hasattr(self, "selection_strip"):
            return
        on_vp = hasattr(self, "canvas_stack") and (self.canvas_stack.currentWidget() is self.viewport)
        if self._review_active and on_vp and self.viewport.has_blender_preview():
            self.review_strip.show()
            self.selection_strip.hide()
            self._reposition_canvas_overlays()
            return
        self._review_active = False
        self.review_strip.hide()
        sel_tab_open = bool(self._inspector_open and hasattr(self, "tabs") and self.tabs.currentIndex() == 1)
        if len(self._selected_atoms) > 0 and on_vp and not sel_tab_open:
            self.selection_strip.show()
        else:
            self.selection_strip.hide()
        self._reposition_canvas_overlays()

    def _update_document_pill(self) -> None:
        if not hasattr(self, "btn_open"):
            return
        raw_path = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
        fname = Path(raw_path).name if raw_path else "Open Structure"
        n_atoms = len(self._structure_cache.get("symbols", [])) if isinstance(self._structure_cache, dict) else 0
        subtitle = f"{n_atoms} atoms" if n_atoms > 0 else ""
        self.btn_open.set_document_info(fname, subtitle)
        if self._structure_summary:
            self.btn_open.setToolTip(f"{self._structure_summary}\nClick to open or switch structures (Ctrl+O)")

    def _reposition_canvas_overlays(self) -> None:
        if not hasattr(self, "viewport"):
            return
        vw = max(1, self.viewport.width())
        vh = max(1, self.viewport.height())
        margin_bottom = 18
        for pill in (getattr(self, "review_strip", None), getattr(self, "selection_strip", None)):
            if pill is not None and not pill.isHidden():
                pill.adjustSize()
                pw = min(max(120, pill.sizeHint().width()), max(120, vw - 32))
                ph = pill.sizeHint().height()
                px = max(16, (vw - pw) // 2)
                py = max(16, vh - ph - margin_bottom)
                pill.setGeometry(px, py, pw, ph)
                pill.raise_()
        toast = getattr(self, "status_toast", None)
        if toast is not None and not toast.isHidden():
            toast.adjustSize()
            tw = min(max(140, toast.sizeHint().width()), max(140, vw - 32))
            th = toast.sizeHint().height()
            tx = max(16, (vw - tw) // 2)
            ty = 14
            toast.setGeometry(tx, ty, tw, th)
            toast.raise_()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is getattr(self, "viewport", None) and event.type() == QEvent.Type.Resize:
            self._reposition_canvas_overlays()
        return super().eventFilter(obj, event)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if not self._dwm_applied:
            self._dwm_applied = True
            apply_native_dark_titlebar(self, PALETTE["panel"])
        self._clamp_inspector_splitter()
        self._reposition_canvas_overlays()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._clamp_inspector_splitter()
        self._reposition_canvas_overlays()

    def _clamp_inspector_splitter(self) -> None:
        if not hasattr(self, "splitter") or not hasattr(self, "sidebar"):
            return
        if not self.sidebar.isVisible():
            return
        sizes = self.splitter.sizes()
        if len(sizes) != 2:
            return
        total = sum(sizes)
        if total <= 0:
            return
        min_w = self.sidebar.minimumWidth()
        max_w = self.sidebar.maximumWidth()
        ins_w = max(min_w, min(max_w, sizes[1]))
        if sizes[1] != ins_w:
            self.splitter.setSizes([max(1, total - ins_w), ins_w])
        self._last_inspector_width = ins_w

    def toggle_inspector(self, visible: bool | None = None) -> None:
        """Show or hide the collapsible Right Inspector so the 3D viewport can take 100% width."""
        target = (not self._inspector_open) if visible is None else bool(visible)
        self._inspector_open = target
        self.sidebar.setVisible(target)
        if hasattr(self, "btn_toggle_inspector"):
            self.btn_toggle_inspector.blockSignals(True)
            self.btn_toggle_inspector.setChecked(target)
            self.btn_toggle_inspector.blockSignals(False)
        if target:
            total = max(self.width(), 1024)
            w_ins = max(self.sidebar.minimumWidth(), min(self.sidebar.maximumWidth(), self._last_inspector_width))
            self.splitter.setSizes([max(1, total - w_ins), w_ins])
        self._sync_top_nav_pills()
        self._sync_bottom_pills()

    def _on_nav_mode_clicked(self, tab_idx: int) -> None:
        if not self._inspector_open:
            self.toggle_inspector(True)
        self.tabs.setCurrentIndex(tab_idx)
        self._sync_top_nav_pills()
        self._sync_bottom_pills()

    def _sync_top_nav_pills(self) -> None:
        if not hasattr(self, "top_mode_bar"):
            return
        self.top_mode_bar.set_tab_visible(self._examples_tab_idx, bool(self._show_examples_tab))
        self.top_mode_bar.set_active_tab(self.tabs.currentIndex(), self._inspector_open)

    def _on_back_to_live_3d(self) -> None:
        self._review_active = False
        self._last_highres_render = None
        self.viewport.clear_blender_preview()
        self._sync_bottom_pills()
        self.viewport.update()

    def _wrap_scroll(self, inner: QWidget) -> QScrollArea:
        inner.setObjectName("TabScrollContent")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.viewport().setObjectName("TabScrollViewport")
        scroll.setWidget(inner)
        return scroll

    def _build_view_tab(self) -> QScrollArea:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(2, 4, 4, 12)
        lay.setSpacing(12)

        # ---- Material Finish (5 real shaded spheres lit by live Key Light) ----
        lay.addWidget(SectionHeader("Finish"))
        self.combo_texture = FinishSpherePicker()
        self.combo_texture.setToolTip("Surface material finish for Cycles render & GL preview")
        self.combo_texture.currentTextChanged.connect(self._on_display_control_changed)
        lay.addWidget(self.combo_texture)

        # ---- Element Palette (unified 3-row card with live loaded-structure element dots) ----
        lay.addWidget(SectionHeader("Palette"))
        self.combo_palette = PaletteSwatchPicker()
        self.combo_palette.setToolTip("Element color palette (Jmol standard or colorblind-safe Okabe-Ito / Tol Muted)")
        self.combo_palette.currentTextChanged.connect(self._on_display_control_changed)
        lay.addWidget(self.combo_palette)

        # ---- Representation ----
        lay.addWidget(SectionHeader("Representation"))

        self.combo_atom_style = SegmentedControl(
            [("Van der Waals", "Van der Waals"), ("Ball and Stick", "Ball & Stick"), ("Licorice", "Licorice")]
        )
        self.combo_atom_style.setCurrentText("Van der Waals")
        self.combo_atom_style.currentTextChanged.connect(self._on_atom_style_changed)
        lay.addWidget(self.combo_atom_style)

        scale_row = QHBoxLayout()
        scale_row.setSpacing(8)
        lbl_sc = QLabel("Scale")
        lbl_sc.setObjectName("MutedLabel")
        self.slider_scale = SleekSlider(Qt.Orientation.Horizontal, default_value=100)
        self.slider_scale.setRange(30, 200)
        self.slider_scale.setValue(100)
        self.slider_scale.valueChanged.connect(self._on_scale_slider_changed)
        self.slider_scale.sliderReleased.connect(self._on_scale_slider_released)
        self.lbl_scale = ClickToEditValueLabel("1.00×")
        self.lbl_scale.setMinimumWidth(44)
        self.lbl_scale.value_entered.connect(
            lambda v: (self.slider_scale.setValue(max(30, min(200, int(round(v * 100.0))))), self._on_scale_slider_released())
        )
        self.lbl_scale.reset_requested.connect(lambda: (self.slider_scale.setValue(100), self._on_scale_slider_released()))
        scale_row.addWidget(lbl_sc)
        scale_row.addWidget(self.slider_scale, 1)
        scale_row.addWidget(self.lbl_scale)
        lay.addLayout(scale_row)

        lay.addWidget(HairlineDivider())

        # ---- Structure & Bonds ----
        lay.addWidget(SectionHeader("Structure"))
        struct_grid = QGridLayout()
        struct_grid.setHorizontalSpacing(6)
        struct_grid.setVerticalSpacing(5)
        self.chk_show_atoms = TonalToggleChip("Atoms")
        self.chk_show_atoms.setChecked(True)
        self.chk_show_atoms.toggled.connect(self._on_display_control_changed)
        self.chk_show_cell = TonalToggleChip("Crystal Lattice")
        self.chk_show_cell.setChecked(True)
        self.chk_show_cell.toggled.connect(self._on_display_control_changed)
        self.chk_cell_vectors = TonalToggleChip("Lattice (a,b,c)")
        self.chk_polyhedra = TonalToggleChip("Polyhedra")
        self.chk_hbonds = TonalToggleChip("H-Bonds")
        for chk in (self.chk_cell_vectors, self.chk_polyhedra, self.chk_hbonds):
            chk.toggled.connect(self._on_display_control_changed)
        struct_grid.addWidget(self.chk_show_atoms, 0, 0)
        struct_grid.addWidget(self.chk_show_cell, 0, 1)
        struct_grid.addWidget(self.chk_cell_vectors, 1, 0)
        struct_grid.addWidget(self.chk_polyhedra, 1, 1)
        struct_grid.addWidget(self.chk_hbonds, 2, 0)
        lay.addLayout(struct_grid)

        bond_grid = QGridLayout()
        bond_grid.setHorizontalSpacing(6)
        bond_grid.setVerticalSpacing(5)
        lbl_b = QLabel("Bonds")
        lbl_b.setObjectName("MutedLabel")
        self.combo_bonds = StyledComboBox()
        self.combo_bonds.addItems(["none", "style", "table", "auto"])
        self.combo_bonds.setCurrentText("none")
        self.combo_bonds.currentTextChanged.connect(self._on_display_control_changed)
        lbl_bc = QLabel("Color")
        lbl_bc.setObjectName("MutedLabel")
        self.combo_bond_color = StyledComboBox()
        self.combo_bond_color.addItems(["style", "bicolor", "single"])
        self.combo_bond_color.currentTextChanged.connect(self._on_display_control_changed)
        bond_grid.addWidget(lbl_b, 0, 0)
        bond_grid.addWidget(self.combo_bonds, 0, 1)
        bond_grid.addWidget(lbl_bc, 0, 2)
        bond_grid.addWidget(self.combo_bond_color, 0, 3)
        bond_grid.setColumnStretch(1, 1)
        bond_grid.setColumnStretch(3, 1)
        lay.addLayout(bond_grid)

        lay.addWidget(HairlineDivider())

        # ---- Figure Overlays ----
        lay.addWidget(SectionHeader("Overlays"))
        ov_grid = QGridLayout()
        ov_grid.setHorizontalSpacing(6)
        ov_grid.setVerticalSpacing(5)
        self.chk_show_axes = TonalToggleChip("Ref Axes")
        self.chk_show_axes.setChecked(True)
        self.chk_scale_bar = TonalToggleChip("Scale Bar (Å)")
        self.chk_scale_bar.setChecked(True)
        self.chk_show_legend = TonalToggleChip("Legend")
        self.chk_labels = TonalToggleChip("Atom Labels")
        for chk in (
            self.chk_show_axes,
            self.chk_scale_bar,
            self.chk_labels,
            self.chk_show_legend,
        ):
            chk.toggled.connect(self._on_overlay_toggle_changed)
        ov_grid.addWidget(self.chk_show_axes, 0, 0)
        ov_grid.addWidget(self.chk_scale_bar, 0, 1)
        ov_grid.addWidget(self.chk_show_legend, 1, 0)
        ov_grid.addWidget(self.chk_labels, 1, 1)
        lay.addLayout(ov_grid)

        lay.addWidget(HairlineDivider())

        # ---- Subsystem Toggles ----
        self.chk_z_depth_fade = ToggleSwitch("Z-Depth Fade")
        self.chk_z_depth_fade.setChecked(False)
        self.chk_z_depth_fade.setToolTip("Apply smooth vertical depth-fade opacity attenuation across slab/cell height")
        self.chk_z_depth_fade.toggled.connect(lambda _c: self._sync_selection_and_alphas(trigger_blender=True))
        lay.addWidget(self.chk_z_depth_fade)

        self.chk_auto_preview = ToggleSwitch("Auto Blender Preview")
        self.chk_auto_preview.setChecked(True)
        self.chk_auto_preview.setToolTip("Automatically render fast low-res Cycles preview when camera drag stops")
        lay.addWidget(self.chk_auto_preview)

        self.btn_advanced_toggle = QPushButton("Advanced •••")
        self.btn_advanced_toggle.setProperty("ghost", "true")
        self.btn_advanced_toggle.setCheckable(True)
        self.btn_advanced_toggle.setChecked(False)
        self.btn_advanced_toggle.setToolTip("Show cross-section slicing, Z-colormap, and polyhedra opacity controls")
        lay.addWidget(self.btn_advanced_toggle)

        self.advanced_drawer = QFrame()
        self.advanced_drawer.setObjectName("SurfaceCard")
        adv_l = QGridLayout(self.advanced_drawer)
        adv_l.setContentsMargins(10, 10, 10, 10)
        adv_l.setSpacing(6)

        adv_l.addWidget(QLabel("Slice"), 0, 0)
        self.combo_slice_mode = StyledComboBox()
        self.combo_slice_mode.addItems(["none", "x", "y", "z", "camera"])
        self.combo_slice_mode.setToolTip("Cutaway cross-section plane")
        self.combo_slice_mode.currentTextChanged.connect(self._on_slice_control_changed)
        adv_l.addWidget(self.combo_slice_mode, 0, 1, 1, 2)

        adv_l.addWidget(QLabel("Depth"), 1, 0)
        self.slider_slice_depth = SleekSlider(Qt.Orientation.Horizontal, default_value=100)
        self.slider_slice_depth.setRange(5, 100)
        self.slider_slice_depth.setValue(100)
        self.slider_slice_depth.valueChanged.connect(self._on_slice_depth_changed)
        self.slider_slice_depth.sliderReleased.connect(lambda: self._sync_selection_and_alphas(trigger_blender=True))
        self.lbl_slice_depth = ClickToEditValueLabel("100%")
        self.lbl_slice_depth.setMinimumWidth(40)
        self.lbl_slice_depth.value_entered.connect(
            lambda v: (self.slider_slice_depth.setValue(max(5, min(100, int(round(v))))), self._sync_selection_and_alphas(trigger_blender=True))
        )
        self.lbl_slice_depth.reset_requested.connect(
            lambda: (self.slider_slice_depth.setValue(100), self._sync_selection_and_alphas(trigger_blender=True))
        )
        adv_l.addWidget(self.slider_slice_depth, 1, 1)
        adv_l.addWidget(self.lbl_slice_depth, 1, 2)

        adv_l.addWidget(QLabel("Z-Colormap"), 2, 0)
        self.combo_z_colormap = StyledComboBox()
        self.combo_z_colormap.addItems(["none", "viridis", "coolwarm", "plasma"])
        self.combo_z_colormap.setToolTip("Color atoms along Z height with a scientific colormap")
        self.combo_z_colormap.currentTextChanged.connect(self._on_display_control_changed)
        adv_l.addWidget(self.combo_z_colormap, 2, 1, 1, 2)

        adv_l.addWidget(QLabel("Poly Alpha"), 3, 0)
        self.slider_poly_alpha = SleekSlider(Qt.Orientation.Horizontal, default_value=36)
        self.slider_poly_alpha.setRange(10, 90)
        self.slider_poly_alpha.setValue(36)
        self.slider_poly_alpha.valueChanged.connect(self._on_poly_alpha_changed)
        self.slider_poly_alpha.sliderReleased.connect(lambda: self._rebuild_viewport(reset_camera=False, trigger_preview=True))
        self.lbl_poly_alpha = ClickToEditValueLabel("36%")
        self.lbl_poly_alpha.setMinimumWidth(40)
        self.lbl_poly_alpha.value_entered.connect(
            lambda v: (self.slider_poly_alpha.setValue(max(10, min(90, int(round(v))))), self._rebuild_viewport(reset_camera=False, trigger_preview=True))
        )
        self.lbl_poly_alpha.reset_requested.connect(
            lambda: (self.slider_poly_alpha.setValue(36), self._rebuild_viewport(reset_camera=False, trigger_preview=True))
        )
        adv_l.addWidget(self.slider_poly_alpha, 3, 1)
        adv_l.addWidget(self.lbl_poly_alpha, 3, 2)

        self.chk_depth_fog = ToggleSwitch("Depth Fog")
        self.chk_depth_fog.setToolTip("Atmospheric depth fog fade in OpenGL 3D viewport")
        self.chk_depth_fog.toggled.connect(self._on_overlay_toggle_changed)
        adv_l.addWidget(self.chk_depth_fog, 4, 0, 1, 3)

        adv_l.addWidget(QLabel("Vectors"), 5, 0)
        self.combo_vectors = StyledComboBox()
        self.combo_vectors.addItems(["none", "forces", "magmoms"])
        self.combo_vectors.setToolTip("Overlay 3D arrows for atomic forces or magnetic moments")
        self.combo_vectors.currentTextChanged.connect(self._on_display_control_changed)
        adv_l.addWidget(self.combo_vectors, 5, 1, 1, 2)

        adv_l.addWidget(QLabel("Vec Scale"), 6, 0)
        self.slider_vector_scale = SleekSlider(Qt.Orientation.Horizontal, default_value=100)
        self.slider_vector_scale.setRange(20, 300)
        self.slider_vector_scale.setValue(100)
        self.slider_vector_scale.valueChanged.connect(self._on_vector_scale_changed)
        self.slider_vector_scale.sliderReleased.connect(lambda: self._rebuild_viewport(reset_camera=False, trigger_preview=True))
        self.lbl_vector_scale = ClickToEditValueLabel("1.00×")
        self.lbl_vector_scale.setMinimumWidth(40)
        self.lbl_vector_scale.value_entered.connect(
            lambda v: (self.slider_vector_scale.setValue(max(20, min(300, int(round(v * 100.0))))), self._rebuild_viewport(reset_camera=False, trigger_preview=True))
        )
        self.lbl_vector_scale.reset_requested.connect(
            lambda: (self.slider_vector_scale.setValue(100), self._rebuild_viewport(reset_camera=False, trigger_preview=True))
        )
        adv_l.addWidget(self.slider_vector_scale, 6, 1)
        adv_l.addWidget(self.lbl_vector_scale, 6, 2)

        adv_l.addWidget(HairlineDivider(), 7, 0, 1, 3)
        adv_l.addWidget(QLabel("Replicate"), 8, 0)
        rep_row = QHBoxLayout()
        rep_row.setContentsMargins(0, 0, 0, 0)
        rep_row.setSpacing(4)
        self.spin_rep_x = QSpinBox()
        self.spin_rep_y = QSpinBox()
        self.spin_rep_z = QSpinBox()
        for sp in (self.spin_rep_x, self.spin_rep_y, self.spin_rep_z):
            sp.setRange(1, 20)
            sp.setValue(1)
            sp.valueChanged.connect(self._inspect_debounce.start)
            rep_row.addWidget(sp, 1)
        adv_l.addLayout(rep_row, 8, 1, 1, 2)

        self.chk_wrap = ToggleSwitch("Wrap PBC")
        self.chk_wrap.setChecked(True)
        self.chk_wrap.toggled.connect(self._schedule_inspect)
        adv_l.addWidget(self.chk_wrap, 9, 0, 1, 3)

        adv_l.addWidget(QLabel("Crop Z"), 10, 0)
        crop_row = QHBoxLayout()
        crop_row.setContentsMargins(0, 0, 0, 0)
        crop_row.setSpacing(4)
        self.combo_crop_z = StyledComboBox()
        self.combo_crop_z.addItems(["none", "auto", "custom"])
        self.combo_crop_z.currentTextChanged.connect(self._on_crop_z_changed)
        self.entry_crop_z = QLineEdit("2.0,4.0")
        self.entry_crop_z.setEnabled(False)
        self.entry_crop_z.editingFinished.connect(lambda: self._rebuild_viewport(reset_camera=False, trigger_preview=True))
        crop_row.addWidget(self.combo_crop_z, 1)
        crop_row.addWidget(self.entry_crop_z, 1)
        adv_l.addLayout(crop_row, 10, 1, 1, 2)

        self.advanced_drawer.setVisible(False)
        self.btn_advanced_toggle.toggled.connect(self.advanced_drawer.setVisible)
        lay.addWidget(self.advanced_drawer)

        lay.addStretch(1)
        return self._wrap_scroll(inner)

    def _build_select_tab(self) -> QWidget:
        panel = QWidget()
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(6)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.btn_sel_all = QPushButton("All")
        self.btn_sel_inv = QPushButton("Invert")
        self.btn_sel_clr = QPushButton("Clear")
        self.btn_sel_spot = QPushButton("Spotlight")
        self.btn_sel_all.clicked.connect(self._select_all_atoms)
        self.btn_sel_inv.clicked.connect(self._invert_selection)
        self.btn_sel_clr.clicked.connect(self._clear_selection)
        self.btn_sel_spot.clicked.connect(self._apply_spotlight)
        for b in (self.btn_sel_all, self.btn_sel_inv, self.btn_sel_clr, self.btn_sel_spot):
            btn_row.addWidget(b, 1)
        lay.addLayout(btn_row)

        self._elem_chips_host = QWidget()
        self._elem_chips_layout = QHBoxLayout(self._elem_chips_host)
        self._elem_chips_layout.setContentsMargins(0, 0, 0, 0)
        self._elem_chips_layout.setSpacing(4)
        self._elem_chip_buttons: list[QPushButton] = []
        self._elem_chips_host.hide()
        lay.addWidget(self._elem_chips_host)

        shell_row = QHBoxLayout()
        shell_row.setSpacing(4)
        self.btn_expand_shell = QPushButton("Expand Shell")
        self.btn_expand_shell.setToolTip("Expand selection to neighboring atoms within cutoff distance (Å)")
        self.btn_expand_shell.clicked.connect(self._on_expand_shell)
        self.spin_shell_cutoff = QDoubleSpinBox()
        self.spin_shell_cutoff.setRange(1.0, 8.0)
        self.spin_shell_cutoff.setSingleStep(0.2)
        self.spin_shell_cutoff.setValue(3.2)
        self.spin_shell_cutoff.setSuffix(" Å")
        self.spin_shell_cutoff.setMaximumWidth(96)
        shell_row.addWidget(self.btn_expand_shell, 1)
        shell_row.addWidget(self.spin_shell_cutoff)
        lay.addLayout(shell_row)

        self.atom_list = _AtomListView()
        self.atom_list.setMinimumHeight(130)
        sel_model = self.atom_list.selectionModel()
        if sel_model is not None:
            sel_model.selectionChanged.connect(self._on_atom_list_selection_changed)
        lay.addWidget(self.atom_list, 1)

        op_row = QHBoxLayout()
        op_row.addWidget(QLabel("Opacity"))
        self.slider_opacity = QSlider(Qt.Orientation.Horizontal)
        self.slider_opacity.setRange(0, 100)
        self.slider_opacity.setValue(30)
        self.slider_opacity.valueChanged.connect(self._on_opacity_changed)
        self.slider_opacity.sliderReleased.connect(self._request_blender_preview)
        self.lbl_opacity = QLabel("30%")
        self.lbl_opacity.setMinimumWidth(34)
        op_row.addWidget(self.slider_opacity, 1)
        op_row.addWidget(self.lbl_opacity)
        lay.addLayout(op_row)

        self.chk_fade_selected = QCheckBox("Fade Selected Atoms")
        self.chk_fade_selected.setChecked(False)
        self.chk_fade_selected.setToolTip("Fade selected atoms to the Opacity slider level")
        self.chk_fade_selected.toggled.connect(self._on_fade_selected_toggled)
        lay.addWidget(self.chk_fade_selected)

        self.chk_fade_unselected = QCheckBox("Fade Unselected Atoms")
        self.chk_fade_unselected.setChecked(False)
        self.chk_fade_unselected.setToolTip("Fade unselected background atoms to the Opacity slider level")
        self.chk_fade_unselected.toggled.connect(self._on_fade_unselected_toggled)
        lay.addWidget(self.chk_fade_unselected)

        self.chk_selection_outline = QCheckBox("Show Selection Outline")
        self.chk_selection_outline.setChecked(True)
        self.chk_selection_outline.setToolTip("Show or hide teal selection outline rings while keeping selection active")
        self.chk_selection_outline.toggled.connect(self._on_selection_outline_toggled)
        lay.addWidget(self.chk_selection_outline)

        self.lbl_measurement = QLabel("Click 1–4 atoms to measure distance / angle / dihedral")
        self.lbl_measurement.setObjectName("MeasureLabel")
        self.lbl_measurement.setWordWrap(True)
        lay.addWidget(self.lbl_measurement)

        pin_grid = QGridLayout()
        pin_grid.setSpacing(6)
        self.btn_pin_measure = QPushButton("Pin Measure")
        self.btn_pin_measure.setToolTip("Pin distance (2), angle (3), or dihedral (4) from selected atoms onto canvas and PNG exports")
        self.btn_pin_measure.clicked.connect(self._on_pin_measure)
        pin_grid.addWidget(self.btn_pin_measure, 0, 0)
        self.btn_pin_tilt = QPushButton("Pin Tilt")
        self.btn_pin_tilt.setToolTip("Pin bond tilt angle relative to +z surface normal for selected 2 atoms")
        self.btn_pin_tilt.clicked.connect(self._on_pin_tilt)
        pin_grid.addWidget(self.btn_pin_tilt, 0, 1)
        self.btn_pin_caption = QPushButton("Add Caption")
        self.btn_pin_caption.setToolTip("Pin a descriptive text caption callout onto selected atom(s)")
        self.btn_pin_caption.clicked.connect(lambda: self._on_pin_caption())
        pin_grid.addWidget(self.btn_pin_caption, 1, 0)
        self.btn_clear_annotations = QPushButton("Clear Pins")
        self.btn_clear_annotations.setToolTip("Clear all pinned geometry and caption annotations")
        self.btn_clear_annotations.clicked.connect(self._on_clear_annotations)
        pin_grid.addWidget(self.btn_clear_annotations, 1, 1)
        lay.addLayout(pin_grid)

        app_atom_card = QFrame()
        app_atom_card.setObjectName("CardGroup")
        aal = QVBoxLayout(app_atom_card)
        aal.setContentsMargins(8, 8, 8, 8)
        aal.setSpacing(6)

        aa_hdr_row = QHBoxLayout()
        aa_hdr_row.setSpacing(4)
        aa_hdr = QLabel("ATOM APPEARANCE")
        aa_hdr.setObjectName("SectionHeader")
        self.btn_clear_atom_app = QPushButton("Clear")
        self.btn_clear_atom_app.setMaximumWidth(70)
        self.btn_clear_atom_app.setToolTip("Clear per-atom Style/Material/Color overrides on selected atoms (or all)")
        self.btn_clear_atom_app.clicked.connect(self._on_clear_atom_appearance)
        aa_hdr_row.addWidget(aa_hdr)
        aa_hdr_row.addStretch(1)
        aa_hdr_row.addWidget(self.btn_clear_atom_app)
        aal.addLayout(aa_hdr_row)

        aa_grid = QGridLayout()
        aa_grid.setSpacing(4)
        aa_grid.addWidget(QLabel("Style"), 0, 0)
        self.combo_sel_atom_style = QComboBox()
        self.combo_sel_atom_style.addItems(["Default", "Van der Waals", "Ball and Stick", "Licorice"])
        self.combo_sel_atom_style.setToolTip("Override display style for selected atom(s) only")
        self.combo_sel_atom_style.currentTextChanged.connect(self._on_sel_atom_style_changed)
        aa_grid.addWidget(self.combo_sel_atom_style, 0, 1, 1, 2)

        aa_grid.addWidget(QLabel("Material"), 1, 0)
        self.combo_sel_atom_material = QComboBox()
        self.combo_sel_atom_material.addItems(["Default", "Studio", "Chalk", "Flat", "Metallic", "Glossy"])
        self.combo_sel_atom_material.setToolTip("Override surface finish for selected atom(s) only")
        self.combo_sel_atom_material.currentTextChanged.connect(self._on_sel_atom_material_changed)
        aa_grid.addWidget(self.combo_sel_atom_material, 1, 1, 1, 2)

        aa_grid.addWidget(QLabel("Color"), 2, 0)
        self.btn_sel_atom_color = QPushButton("Element Default")
        self.btn_sel_atom_color.setToolTip("Pick a custom RGB color for selected atom(s)")
        self.btn_sel_atom_color.clicked.connect(self._on_pick_sel_atom_color)
        self.btn_reset_atom_color = QPushButton("")
        self.btn_reset_atom_color.setIcon(_make_circular_arrow_icon(16, clockwise=False))
        self.btn_reset_atom_color.setIconSize(QSize(15, 15))
        self.btn_reset_atom_color.setProperty("iconbtn", "true")
        self.btn_reset_atom_color.setFixedSize(32, 32)
        self.btn_reset_atom_color.setToolTip("Reset custom color on selected atom(s)")
        self.btn_reset_atom_color.clicked.connect(self._on_reset_sel_atom_color)
        aa_grid.addWidget(self.btn_sel_atom_color, 2, 1)
        aa_grid.addWidget(self.btn_reset_atom_color, 2, 2)
        aal.addLayout(aa_grid)

        self.lbl_atom_appearance = QLabel("Overrides: None (select atoms to customize)")
        self.lbl_atom_appearance.setObjectName("MutedLabel")
        self.lbl_atom_appearance.setWordWrap(True)
        aal.addWidget(self.lbl_atom_appearance)
        lay.addWidget(app_atom_card)

        light_card = QFrame()
        light_card.setObjectName("CardGroup")
        ll = QVBoxLayout(light_card)
        ll.setContentsMargins(8, 8, 8, 8)
        ll.setSpacing(6)
        lhdr = QLabel("ATOM LIGHT SOURCE")
        lhdr.setObjectName("SectionHeader")
        ll.addWidget(lhdr)

        lbtn_row = QHBoxLayout()
        lbtn_row.setSpacing(4)
        self.btn_set_light = QPushButton("Set Selected as Light")
        self.btn_set_light.setToolTip("Turn selected atom(s) into colored point lights with an optical radial halo")
        self.btn_set_light.clicked.connect(self._on_set_selected_as_light)
        self.btn_clear_lights = QPushButton("Clear")
        self.btn_clear_lights.setMaximumWidth(70)
        self.btn_clear_lights.setToolTip("Remove all atom light sources")
        self.btn_clear_lights.clicked.connect(self._on_clear_light_sources)
        lbtn_row.addWidget(self.btn_set_light, 1)
        lbtn_row.addWidget(self.btn_clear_lights)
        ll.addLayout(lbtn_row)

        self.lbl_light_sources = QLabel("Lights: None")
        self.lbl_light_sources.setObjectName("MutedLabel")
        self.lbl_light_sources.setWordWrap(True)
        ll.addWidget(self.lbl_light_sources)

        lcol_row = QHBoxLayout()
        lcol_row.setSpacing(4)
        lcol_row.addWidget(QLabel("Color"))
        self.btn_light_color = QPushButton("Color: Auto")
        self.btn_light_color.setToolTip("Pick a custom emission/light color (defaults to the emitter atom color)")
        self.btn_light_color.clicked.connect(self._on_pick_light_color)
        self.btn_reset_light_color = QPushButton("")
        self.btn_reset_light_color.setIcon(_make_circular_arrow_icon(16, clockwise=False))
        self.btn_reset_light_color.setIconSize(QSize(15, 15))
        self.btn_reset_light_color.setProperty("iconbtn", "true")
        self.btn_reset_light_color.setFixedSize(32, 32)
        self.btn_reset_light_color.setToolTip("Reset light color to Auto (atom element color)")
        self.btn_reset_light_color.clicked.connect(self._on_reset_light_color)
        lcol_row.addWidget(self.btn_light_color, 1)
        lcol_row.addWidget(self.btn_reset_light_color)
        ll.addLayout(lcol_row)

        lpow_row = QHBoxLayout()
        lpow_row.addWidget(QLabel("Power"))
        self.slider_light_power = QSlider(Qt.Orientation.Horizontal)
        self.slider_light_power.setRange(20, 300)
        self.slider_light_power.setValue(100)
        self.slider_light_power.valueChanged.connect(self._on_light_power_changed)
        self.slider_light_power.sliderReleased.connect(self._on_light_slider_released)
        self.lbl_light_power = QLabel("1.0×")
        self.lbl_light_power.setMinimumWidth(38)
        lpow_row.addWidget(self.slider_light_power, 1)
        lpow_row.addWidget(self.lbl_light_power)
        ll.addLayout(lpow_row)

        lhalo_row = QHBoxLayout()
        lhalo_row.addWidget(QLabel("Halo"))
        self.slider_light_halo = QSlider(Qt.Orientation.Horizontal)
        self.slider_light_halo.setRange(0, 250)
        self.slider_light_halo.setValue(100)
        self.slider_light_halo.valueChanged.connect(self._on_light_halo_changed)
        self.slider_light_halo.sliderReleased.connect(self._record_history_snapshot)
        self.lbl_light_halo = QLabel("100%")
        self.lbl_light_halo.setMinimumWidth(38)
        lhalo_row.addWidget(self.slider_light_halo, 1)
        lhalo_row.addWidget(self.lbl_light_halo)
        ll.addLayout(lhalo_row)

        lay.addWidget(light_card)
        return self._wrap_scroll(panel)

    def _build_scene_tab(self) -> QScrollArea:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(2, 4, 4, 8)
        lay.setSpacing(10)

        # ---- Key Light Hemisphere (Camera-space GL + Cycles AtomicSun) ----
        kl_hdr_row = QHBoxLayout()
        kl_hdr_row.addWidget(SectionHeader("Key Light"))
        kl_hdr_row.addStretch(1)
        self.btn_key_light_reset = QPushButton("Reset")
        self.btn_key_light_reset.setProperty("ghost", "true")
        self.btn_key_light_reset.setToolTip("Reset key light to default style lighting")
        self.btn_key_light_reset.clicked.connect(self._on_key_light_reset)
        kl_hdr_row.addWidget(self.btn_key_light_reset)
        lay.addLayout(kl_hdr_row)

        self.key_light_hemisphere = KeyLightHemisphereWidget(
            azimuth_deg=DEFAULT_KEY_LIGHT_AZIMUTH,
            elevation_deg=DEFAULT_KEY_LIGHT_ELEVATION,
        )
        self.key_light_hemisphere.light_changed.connect(self._on_key_light_dragged)
        self.key_light_hemisphere.light_committed.connect(self._on_key_light_committed)
        self.key_light_hemisphere.reset_requested.connect(self._on_key_light_reset)
        lay.addWidget(self.key_light_hemisphere)

        self.key_light_readout = AngleReadoutCard(
            azimuth_deg=DEFAULT_KEY_LIGHT_AZIMUTH,
            elevation_deg=DEFAULT_KEY_LIGHT_ELEVATION,
        )
        self.spin_key_azimuth = self.key_light_readout.azimuth_cell
        self.spin_key_elevation = self.key_light_readout.elevation_cell
        self.spin_key_azimuth.valueChanged.connect(self._on_key_light_spin_changed)
        self.spin_key_elevation.valueChanged.connect(self._on_key_light_spin_changed)
        self.spin_key_azimuth.valueCommitted.connect(self._on_key_light_spin_committed)
        self.spin_key_elevation.valueCommitted.connect(self._on_key_light_spin_committed)
        lay.addWidget(self.key_light_readout)

        lay.addWidget(HairlineDivider())

        # ---- Camera Presets ----
        lay.addWidget(SectionHeader("Camera Presets"))
        p_grid = QGridLayout()
        p_grid.setSpacing(4)
        presets = [
            ("ISO", "iso", 0, 0),
            ("Side", "side-oblique", 0, 1),
            ("a", "a", 0, 2),
            ("b", "b", 0, 3),
            ("c", "c", 1, 0),
            ("a*", "a*", 1, 1),
            ("b*", "b*", 1, 2),
            ("c*", "c*", 1, 3),
        ]
        for lbl, key, r, c in presets:
            b = QPushButton(lbl)
            b.setProperty("preset", "true")
            b.clicked.connect(lambda _ch=False, k=key: self._pick_view_preset(k))
            p_grid.addWidget(b, r, c)
        lay.addLayout(p_grid)

        bm_row = QHBoxLayout()
        bm_row.setSpacing(4)
        self.btn_cam_bookmarks: dict[int, QPushButton] = {}
        for slot in (1, 2, 3):
            bb = QPushButton(f"Cam {slot}")
            bb.setProperty("preset", "true")
            bb.setToolTip(f"Click: recall Camera Bookmark {slot} (or save if empty) · Shift+Click / Shift+{slot}: save current camera")
            bb.clicked.connect(lambda _ch=False, s=slot: self._on_camera_bookmark_clicked(s))
            bm_row.addWidget(bb, 1)
            self.btn_cam_bookmarks[slot] = bb
        lay.addLayout(bm_row)

        lay.addWidget(HairlineDivider())

        # ---- Depth of Field (Bokeh) ----
        lay.addWidget(SectionHeader("Depth of Field (Bokeh)"))
        self.chk_dof = ToggleSwitch("Enable Bokeh (DOF)")
        self.chk_dof.setChecked(False)
        self.chk_dof.setToolTip("Enable depth-of-field Bokeh blur in 60fps GL preview and Blender Cycles")
        self.chk_dof.toggled.connect(self._on_dof_toggled)
        lay.addWidget(self.chk_dof)

        df_btn_row = QHBoxLayout()
        df_btn_row.setSpacing(6)
        self.btn_dof_focus_sel = QPushButton("Focus Selected")
        self.btn_dof_focus_sel.setToolTip("Lock focal plane onto selected atom(s) even while orbiting")
        self.btn_dof_focus_sel.clicked.connect(self._on_dof_focus_selected)
        self.btn_dof_focus_reset = QPushButton("Center")
        self.btn_dof_focus_reset.setMaximumWidth(78)
        self.btn_dof_focus_reset.setToolTip("Reset focal plane to structure center (0.0 Å)")
        self.btn_dof_focus_reset.clicked.connect(self._on_dof_focus_reset)
        df_btn_row.addWidget(self.btn_dof_focus_sel, 1)
        df_btn_row.addWidget(self.btn_dof_focus_reset)
        lay.addLayout(df_btn_row)

        self.lbl_dof_target = QLabel("Focus Plane: Center (0.0 Å)")
        self.lbl_dof_target.setObjectName("MutedLabel")
        self.lbl_dof_target.setWordWrap(True)
        lay.addWidget(self.lbl_dof_target)

        df_focus_row = QHBoxLayout()
        df_focus_row.setSpacing(6)
        df_focus_row.addWidget(QLabel("Focus"))
        self.slider_dof_focus = SleekSlider(Qt.Orientation.Horizontal, default_value=0)
        self.slider_dof_focus.setRange(-300, 300)
        self.slider_dof_focus.setValue(0)
        self.slider_dof_focus.valueChanged.connect(self._on_dof_focus_slider_changed)
        self.slider_dof_focus.sliderReleased.connect(self._on_dof_slider_released)
        self.lbl_dof_focus = ClickToEditValueLabel("0.0 Å")
        self.lbl_dof_focus.setMinimumWidth(46)
        self.lbl_dof_focus.value_entered.connect(
            lambda v: (self.slider_dof_focus.setValue(max(-300, min(300, int(round(v * 10.0))))), self._on_dof_slider_released())
        )
        self.lbl_dof_focus.reset_requested.connect(self._on_dof_focus_reset)
        df_focus_row.addWidget(self.slider_dof_focus, 1)
        df_focus_row.addWidget(self.lbl_dof_focus)
        lay.addLayout(df_focus_row)

        df_blur_row = QHBoxLayout()
        df_blur_row.setSpacing(6)
        df_blur_row.addWidget(QLabel("Blur"))
        self.slider_dof_blur = SleekSlider(Qt.Orientation.Horizontal, default_value=60)
        self.slider_dof_blur.setRange(5, 200)
        self.slider_dof_blur.setValue(60)
        self.slider_dof_blur.valueChanged.connect(self._on_dof_blur_slider_changed)
        self.slider_dof_blur.sliderReleased.connect(self._on_dof_slider_released)
        self.lbl_dof_blur = ClickToEditValueLabel("60%")
        self.lbl_dof_blur.setMinimumWidth(46)
        self.lbl_dof_blur.value_entered.connect(
            lambda v: (self.slider_dof_blur.setValue(max(5, min(200, int(round(v))))), self._on_dof_slider_released())
        )
        self.lbl_dof_blur.reset_requested.connect(
            lambda: (self.slider_dof_blur.setValue(60), self._on_dof_slider_released())
        )
        df_blur_row.addWidget(self.slider_dof_blur, 1)
        df_blur_row.addWidget(self.lbl_dof_blur)
        lay.addLayout(df_blur_row)

        lay.addStretch(1)
        return self._wrap_scroll(inner)

    def _build_render_tab(self) -> QScrollArea:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(2, 4, 4, 10)
        lay.setSpacing(10)

        lay.addWidget(SectionHeader("Backdrop & Style"))
        bg_grid = QGridLayout()
        bg_grid.setSpacing(6)

        bg_grid.addWidget(QLabel("Canvas BG"), 0, 0)
        self.combo_backdrop = StyledComboBox()
        self.combo_backdrop.addItems(["Dark", "White", "Transparent", "Custom Image..."])
        self.combo_backdrop.setMaxVisibleItems(8)
        self.combo_backdrop.view().setMinimumWidth(164)
        self.combo_backdrop.view().setMinimumHeight(148)
        self.combo_backdrop.setCurrentText("Dark")
        self.combo_backdrop.setToolTip("Viewport & welcome screen backdrop (Dark / White / Transparent / Custom Image)")
        self.combo_backdrop.currentTextChanged.connect(self._on_backdrop_changed)
        self.combo_backdrop.activated.connect(self._on_backdrop_activated)
        bg_grid.addWidget(self.combo_backdrop, 0, 1, 1, 2)

        bg_grid.addWidget(QLabel("Save BG"), 1, 0)
        self.combo_save_bg = StyledComboBox()
        self.combo_save_bg.addItems(["Transparent", "Dark", "White", "Custom Image..."])
        self.combo_save_bg.setMaxVisibleItems(8)
        self.combo_save_bg.view().setMinimumHeight(148)
        self.combo_save_bg.setCurrentText("Transparent")
        self.combo_save_bg.setToolTip("Background used when saving PNG files (Transparent RGBA by default, or Custom Image)")
        self.combo_save_bg.currentTextChanged.connect(self._on_save_bg_changed)
        self.combo_save_bg.activated.connect(self._on_save_bg_activated)
        bg_grid.addWidget(self.combo_save_bg, 1, 1, 1, 2)

        bg_grid.addWidget(QLabel("Style"), 2, 0)
        self.combo_style = StyledComboBox()
        style_names = sorted(set(_collect_style_files().keys()) | {"default", "studio", "matte", "ball_and_stick"})
        self.combo_style.addItems(style_names)
        self.combo_style.setCurrentText("default")
        self.combo_style.currentTextChanged.connect(self._on_style_combo_changed)
        bg_grid.addWidget(self.combo_style, 2, 1, 1, 2)
        bg_grid.setColumnStretch(1, 1)
        lay.addLayout(bg_grid)

        lay.addWidget(HairlineDivider())

        lay.addWidget(SectionHeader("Cycles Output"))
        rg = QGridLayout()
        rg.setSpacing(6)

        rg.addWidget(QLabel("Resolution"), 0, 0)
        self.combo_resolution = StyledComboBox()
        self.combo_resolution.addItems(list(JOURNAL_PRESETS.keys()))
        self.combo_resolution.setToolTip("Select output pixels and journal publication DPI metadata")
        self.combo_resolution.currentTextChanged.connect(self._on_res_preset_changed)
        rg.addWidget(self.combo_resolution, 0, 1, 1, 2)

        rg.addWidget(QLabel("Samples"), 1, 0)
        self.spin_samples = QSpinBox()
        self.spin_samples.setRange(1, 512)
        self.spin_samples.setValue(64)
        rg.addWidget(self.spin_samples, 1, 1, 1, 2)

        rg.addWidget(QLabel("Output"), 2, 0)
        self.entry_output = QLineEdit()
        self.entry_output.setPlaceholderText("Auto (<input>.png)")
        self.btn_browse_out = QPushButton("...")
        self.btn_browse_out.setProperty("iconbtn", "true")
        self.btn_browse_out.setFixedSize(32, 32)
        self.btn_browse_out.clicked.connect(self._browse_output)
        rg.addWidget(self.entry_output, 2, 1)
        rg.addWidget(self.btn_browse_out, 2, 2)

        rg.addWidget(QLabel("Blender"), 3, 0)
        self.entry_blender = QLineEdit()
        self.entry_blender.setPlaceholderText("Auto-detect")
        self.entry_blender.textChanged.connect(lambda _t: setattr(self, "_blender_probe_failed", False))
        self.btn_browse_blender = QPushButton("...")
        self.btn_browse_blender.setProperty("iconbtn", "true")
        self.btn_browse_blender.setFixedSize(32, 32)
        self.btn_browse_blender.clicked.connect(self._browse_blender)
        rg.addWidget(self.entry_blender, 3, 1)
        rg.addWidget(self.btn_browse_blender, 3, 2)
        rg.setColumnStretch(1, 1)

        lay.addLayout(rg)
        lay.addStretch(1)
        return self._wrap_scroll(inner)

    def _build_ai_tab(self) -> QScrollArea:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        # Provider Card (Google Gemini, ChatGPT Codex CLI, Claude Code CLI)
        prov_card = QFrame()
        prov_card.setObjectName("CardGroup")
        pl = QVBoxLayout(prov_card)
        pl.setContentsMargins(8, 8, 8, 8)
        pl.setSpacing(6)

        hdr_p = QLabel("ACCOUNT")
        hdr_p.setObjectName("SectionHeader")
        pl.addWidget(hdr_p)

        row_p = QHBoxLayout()
        row_p.setSpacing(4)
        self.combo_ai_provider = QComboBox()
        self.combo_ai_provider.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_ai_provider.setMinimumContentsLength(8)
        self.combo_ai_provider.setToolTip("Studio Agent backend — Google Gemini (Free / Pro / Ultra), ChatGPT Codex CLI, or Claude Code CLI")
        self.combo_ai_provider.currentIndexChanged.connect(self._on_ai_provider_changed)
        self.btn_ai_refresh = QPushButton("")
        self.btn_ai_refresh.setIcon(_make_circular_arrow_icon(16, clockwise=True))
        self.btn_ai_refresh.setIconSize(QSize(16, 16))
        self.btn_ai_refresh.setProperty("iconbtn", "true")
        self.btn_ai_refresh.setFixedSize(32, 32)
        self.btn_ai_refresh.setToolTip("Re-check Studio Agent authentication & available models")
        self.btn_ai_refresh.clicked.connect(self._on_ai_refresh_clicked)
        self.btn_ai_login = QPushButton("Sign In")
        self.btn_ai_login.setToolTip("Sign in or enter a $0 free API key")
        self.btn_ai_login.clicked.connect(self._on_ai_login_clicked)
        row_p.addWidget(self.combo_ai_provider, 1)
        row_p.addWidget(self.btn_ai_refresh)
        row_p.addWidget(self.btn_ai_login)
        pl.addLayout(row_p)

        row_m = QHBoxLayout()
        row_m.setSpacing(4)
        lbl_m = QLabel("Model")
        lbl_m.setObjectName("MutedLabel")
        self.combo_ai_model = QComboBox()
        self.combo_ai_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_ai_model.setMinimumContentsLength(8)
        self.combo_ai_model.setToolTip("Model to use for Studio Agent requests (pick Extra models... to add hidden or custom models)")
        self.combo_ai_model.currentTextChanged.connect(self._on_ai_model_changed)
        self.btn_ai_key = QPushButton("Key")
        self.btn_ai_key.setMaximumWidth(56)
        self.btn_ai_key.setToolTip("Set or update free API key")
        self.btn_ai_key.clicked.connect(self._on_ai_key_clicked)
        self.btn_ai_key.hide()
        row_m.addWidget(lbl_m)
        row_m.addWidget(self.combo_ai_model, 1)
        row_m.addWidget(self.btn_ai_key)
        pl.addLayout(row_m)

        self.lbl_ai_status = QLabel("Checking free & subscription backends...")
        self.lbl_ai_status.setObjectName("MutedLabel")
        self.lbl_ai_status.setWordWrap(True)
        pl.addWidget(self.lbl_ai_status)

        self.chk_ai_attach_view = QCheckBox("Attach Viewport Image")
        self.chk_ai_attach_view.setChecked(True)
        self.chk_ai_attach_view.setToolTip("Send current viewport snapshot to vision-capable backends")
        pl.addWidget(self.chk_ai_attach_view)
        lay.addWidget(prov_card)

        # Quick Commands Card
        q_card = QFrame()
        q_card.setObjectName("CardGroup")
        ql = QVBoxLayout(q_card)
        ql.setContentsMargins(8, 8, 8, 8)
        ql.setSpacing(6)
        hdr_q = QLabel("QUICK ACTIONS")
        hdr_q.setObjectName("SectionHeader")
        ql.addWidget(hdr_q)

        q_row = QHBoxLayout()
        q_row.setSpacing(4)
        for label, prompt_txt in (
            ("Studio", "Publication studio style with clean bicolor bonds and AgX contrast"),
            ("Polyhedra", "Enable coordination polyhedra with crisp edges and glossy clearcoat"),
            ("Glow+Bokeh", "Make focal or metal atoms glow with soft halo and enable subtle Bokeh focus"),
        ):
            btn = QPushButton(label)
            btn.setToolTip(prompt_txt)
            btn.clicked.connect(lambda _ch=False, p=prompt_txt: self.send_ai_message(p))
            q_row.addWidget(btn)
        ql.addLayout(q_row)
        lay.addWidget(q_card)

        # Chat & Control Card
        chat_card = QFrame()
        chat_card.setObjectName("CardGroup")
        chl = QVBoxLayout(chat_card)
        chl.setContentsMargins(8, 8, 8, 8)
        chl.setSpacing(6)
        hdr_c_row = QHBoxLayout()
        hdr_c_row.setSpacing(4)
        hdr_c = QLabel("STUDIO AGENT")
        hdr_c.setObjectName("SectionHeader")
        self.btn_ai_skill = QPushButton("Skill")
        self.btn_ai_skill.setMaximumWidth(64)
        self.btn_ai_skill.setToolTip("Inspect the built-in Studio Skill & command manual passed to the Agent")
        self.btn_ai_skill.clicked.connect(self._show_agent_skill_dialog)
        hdr_c_row.addWidget(hdr_c)
        hdr_c_row.addStretch(1)
        hdr_c_row.addWidget(self.btn_ai_skill)
        chl.addLayout(hdr_c_row)

        self.ai_chat_box = QPlainTextEdit()
        self.ai_chat_box.setReadOnly(True)
        self.ai_chat_box.setMinimumHeight(185)
        self.ai_chat_box.setPlainText(
            "Studio Agent — Free Google Gemini models are available, though availability may vary during high server demand.\n"
            "• Armed with the built-in Studio Skills.\n"
            "• Prompts (and optional viewport snapshots) are sent externally only when you invoke Send; use paid/private tiers for proprietary structures.\n"
            "• Press Ctrl+Z to undo."
        )
        chl.addWidget(self.ai_chat_box, 1)

        in_row = QHBoxLayout()
        in_row.setSpacing(4)
        self.entry_ai_prompt = _PromptHistoryLineEdit()
        self.entry_ai_prompt.setPlaceholderText("Type / for features, or ask... (↑/↓ history)")
        self.entry_ai_prompt.setToolTip("Type / to browse features, Enter to send, ↑/↓ for command history")
        self.entry_ai_prompt.returnPressed.connect(self._on_ai_send_clicked)
        if self._prompt_missing_blender:
            hist_p = Path.home() / ".atmos" / "agent_history.json"
            if hist_p.is_file():
                try:
                    raw_h = json.loads(hist_p.read_text(encoding="utf-8"))
                    if isinstance(raw_h, list):
                        self.entry_ai_prompt.load_history([str(x) for x in raw_h])
                except Exception:
                    pass
        self.btn_ai_send = QPushButton("Send")
        self.btn_ai_send.setProperty("primary", "true")
        self.btn_ai_send.clicked.connect(self._on_ai_send_clicked)
        self.btn_ai_stop = QPushButton("Stop")
        self.btn_ai_stop.setToolTip("Cancel active Studio Agent request")
        self.btn_ai_stop.clicked.connect(self._on_ai_stop_clicked)
        self.btn_ai_stop.hide()
        in_row.addWidget(self.entry_ai_prompt, 1)
        in_row.addWidget(self.btn_ai_send)
        in_row.addWidget(self.btn_ai_stop)
        chl.addLayout(in_row)

        ai_act_row = QHBoxLayout()
        ai_act_row.setSpacing(4)
        self.btn_ai_retry_alt = QPushButton("Retry with Alt")
        self.btn_ai_retry_alt.setToolTip("Switch to the recommended alternative model and re-send the failed prompt")
        self.btn_ai_retry_alt.clicked.connect(self._on_ai_retry_alt_clicked)
        self.btn_ai_retry_alt.hide()
        self.btn_ai_undo_turn = QPushButton("Undo Turn")
        self.btn_ai_undo_turn.setToolTip("Undo the changes applied by the last Studio Agent turn")
        self.btn_ai_undo_turn.clicked.connect(self._on_ai_undo_turn_clicked)
        self.btn_ai_undo_turn.hide()
        ai_act_row.addWidget(self.btn_ai_retry_alt)
        ai_act_row.addWidget(self.btn_ai_undo_turn)
        ai_act_row.addStretch(1)
        chl.addLayout(ai_act_row)
        lay.addWidget(chat_card, 1)

        self._refresh_ai_providers()
        return self._wrap_scroll(inner)

    @staticmethod
    def _format_ai_provider_item(prov: AiProviderInfo) -> str:
        if not prov.installed:
            return f"{prov.label} · Not installed"
        if prov.authenticated:
            return f"{prov.label} · Ready"
        if prov.auth_kind == "hybrid" and not prov.executable:
            return f"{prov.label} · Key needed"
        if prov.auth_kind == "hybrid":
            return f"{prov.label} · Key / Sign in"
        return f"{prov.label} · Sign in"

    def _current_ai_provider(self) -> AiProviderInfo | None:
        idx = self.combo_ai_provider.currentIndex() if hasattr(self, "combo_ai_provider") else -1
        if 0 <= idx < len(self._ai_providers):
            return self._ai_providers[idx]
        return None

    def _refresh_ai_providers(self) -> None:
        prev_id = self._current_ai_provider().id if self._current_ai_provider() is not None else ""
        prev_auth = {p.id: (p.authenticated, p.auth_detail, list(p.available_models), p.default_model) for p in self._ai_providers}
        self._ai_providers = discover_ai_providers(probe_auth=False)
        for p in self._ai_providers:
            if p.installed and p.id in prev_auth and not p.authenticated:
                p.authenticated, p.auth_detail, prev_models, prev_def = prev_auth[p.id]
                if prev_models:
                    p.available_models = prev_models
                if prev_def:
                    p.default_model = prev_def

        self.combo_ai_provider.blockSignals(True)
        self.combo_ai_provider.clear()
        chosen_idx = 0
        first_auth = -1
        first_installed = -1
        for idx, prov in enumerate(self._ai_providers):
            self.combo_ai_provider.addItem(self._format_ai_provider_item(prov), prov.id)
            if prov.authenticated and first_auth < 0:
                first_auth = idx
            if prov.installed and first_installed < 0:
                first_installed = idx
            if prev_id and prov.id == prev_id:
                chosen_idx = idx
        if not prev_id:
            chosen_idx = first_auth if first_auth >= 0 else (first_installed if first_installed >= 0 else 0)
        self.combo_ai_provider.setCurrentIndex(chosen_idx)
        self.combo_ai_provider.blockSignals(False)
        self._on_ai_provider_changed()

    def _on_ai_refresh_clicked(self) -> None:
        clear_gemini_tier_cache()
        self.lbl_ai_status.setStyleSheet("")
        self.lbl_ai_status.setText("Checking subscription status...")
        self._refresh_ai_providers()
        self._probe_ai_auth_async()

    def _on_main_tab_changed(self, idx: int) -> None:
        self._sync_top_nav_pills()
        self._sync_bottom_pills()
        if idx == 3 and not self._ai_auth_probed_once:
            self._probe_ai_auth_async()

    def _probe_ai_auth_async(self) -> None:
        self._ai_auth_probed_once = True
        self._ai_auth_seq += 1
        seq = self._ai_auth_seq
        provs_snap = [
            _dc_replace(
                p,
                available_models=list(p.available_models),
                extra_models=list(p.extra_models),
                login_cmd=list(p.login_cmd),
            )
            for p in self._ai_providers
        ]

        def worker() -> None:
            res = probe_providers_auth(provs_snap)
            payload = {
                p.id: (
                    res[p.id][0],
                    res[p.id][1],
                    list(p.available_models),
                    p.default_model,
                    p.free_tier,
                    list(p.extra_models),
                )
                for p in provs_snap
                if p.id in res
            }
            self._bridge.ai_auth_done.emit(seq, payload)

        threading.Thread(target=worker, daemon=True).start()

    def _on_ai_auth_probed(self, seq: int, results_obj: Any) -> None:
        if seq != self._ai_auth_seq or not isinstance(results_obj, dict):
            return
        cur_before = self._current_ai_provider()
        cur_id_before = cur_before.id if cur_before is not None else ""
        first_auth = -1
        self.combo_ai_provider.blockSignals(True)
        for idx, prov in enumerate(self._ai_providers):
            if prov.id in results_obj:
                val = results_obj[prov.id]
                if isinstance(val, (tuple, list)) and len(val) >= 4:
                    ok, detail, mods, def_m = val[0], val[1], val[2], val[3]
                    if isinstance(mods, list) and mods:
                        prov.available_models = [str(m) for m in mods]
                    if def_m:
                        prov.default_model = str(def_m)
                    if len(val) >= 5:
                        prov.free_tier = bool(val[4])
                    if len(val) >= 6 and isinstance(val[5], list):
                        prov.extra_models = [str(m) for m in val[5]]
                else:
                    ok, detail = val[0], val[1]
                prov.authenticated = bool(ok)
                prov.auth_detail = str(detail or "")
            self.combo_ai_provider.setItemText(idx, self._format_ai_provider_item(prov))
            if prov.authenticated and first_auth < 0:
                first_auth = idx
        if first_auth >= 0 and cur_before is not None and (not cur_before.installed or not cur_before.authenticated):
            self.combo_ai_provider.setCurrentIndex(first_auth)
        self.combo_ai_provider.blockSignals(False)

        if self._ai_watching_provider_id and self._ai_watching_provider_id in results_obj:
            watched_ok = bool(results_obj[self._ai_watching_provider_id][0])
            if watched_ok:
                watched_label = next(
                    (p.label for p in self._ai_providers if p.id == self._ai_watching_provider_id),
                    self._ai_watching_provider_id,
                )
                self._ai_login_watch_id += 1
                self._ai_watching_provider_id = ""
                if hasattr(self, "ai_chat_box"):
                    self.ai_chat_box.appendPlainText(f"[System] Ready with {watched_label}!")
                self.lbl_status.setText(f"Connected: {watched_label}")
        elif cur_id_before:
            # Keep previously active item if it is already installed & authenticated
            if cur_before is not None and cur_before.authenticated:
                for idx, prov in enumerate(self._ai_providers):
                    if prov.id == cur_id_before:
                        self.combo_ai_provider.setCurrentIndex(idx)
                        break

        self._on_ai_provider_changed()

    def _visible_models_for_provider(self, prov: AiProviderInfo) -> list[str]:
        """Combine curated primary models with any user-selected extra/custom models."""
        models = list(prov.available_models) or ([prov.default_model] if prov.default_model else ["auto"])
        paid_tokens = ("-pro", "pro-", "ultra", "-argon", "-carbon", "-neon", "deep-research")
        for extra_m in self._added_ai_models.get(prov.id, []):
            em = str(extra_m or "").strip()
            if not em or em in models:
                continue
            if prov.id == "gemini" and prov.free_tier and any(tok in em.lower() for tok in paid_tokens):
                continue
            models.append(em)
        custom_m = self._custom_ai_models.get(prov.id, "").strip()
        if custom_m and custom_m not in models:
            if not (prov.id == "gemini" and prov.free_tier and any(tok in custom_m.lower() for tok in paid_tokens)):
                models.append(custom_m)
        return models

    def _on_ai_provider_changed(self, *_args: Any) -> None:
        prov = self._current_ai_provider()
        if hasattr(self, "combo_ai_model"):
            prev_model = self.combo_ai_model.currentText().strip()
            self.combo_ai_model.blockSignals(True)
            self.combo_ai_model.clear()
            if prov is not None:
                models = self._visible_models_for_provider(prov)
                for m in models:
                    self.combo_ai_model.addItem(m)
                self.combo_ai_model.addItem("Extra models...")
                if prev_model and prev_model in models:
                    self.combo_ai_model.setCurrentText(prev_model)
                elif prov.default_model and prov.default_model in models:
                    self.combo_ai_model.setCurrentText(prov.default_model)
                else:
                    self.combo_ai_model.setCurrentIndex(0)
                self._custom_ai_models[f"_last:{prov.id}"] = self.combo_ai_model.currentText()
            self.combo_ai_model.blockSignals(False)

        if prov is None:
            self.combo_ai_provider.setToolTip("Select Studio Agent backend")
            self.lbl_ai_status.setStyleSheet("")
            self.lbl_ai_status.setText("No backend configured.")
            self.btn_ai_login.show()
            self.btn_ai_login.setEnabled(False)
            self.btn_ai_key.hide()
            return
        self.combo_ai_provider.setToolTip(prov.quota_hint or "Select Studio Agent backend")
        if not prov.installed:
            self.btn_ai_key.hide()
            self.btn_ai_login.show()
            self.btn_ai_login.setEnabled(False)
            self.btn_ai_login.setText("Sign In")
            self.lbl_ai_status.setStyleSheet("")
            self.lbl_ai_status.setText(f"{prov.install_hint}\n{prov.quota_hint}".strip())
        elif prov.authenticated:
            self.btn_ai_login.hide()
            self.btn_ai_key.setVisible(prov.auth_kind in ("api_key", "hybrid"))
            detail = prov.auth_detail or "Ready"
            vision = " · Vision ON" if prov.supports_image else ""
            self.lbl_ai_status.setStyleSheet("color: #34D399; font-size: 8.5pt;")
            self.lbl_ai_status.setText(f"● {detail}{vision}\n{prov.quota_hint}".strip())
        else:
            self.btn_ai_key.hide()
            self.btn_ai_login.show()
            self.btn_ai_login.setEnabled(True)
            if prov.auth_kind == "hybrid" and not prov.executable:
                self.btn_ai_login.setText("Free Key")
            elif prov.auth_kind == "hybrid" and prov.executable:
                self.btn_ai_login.setText("Key / Login")
            else:
                self.btn_ai_login.setText("Sign In")
            self.lbl_ai_status.setStyleSheet("")
            if prov.free_tier:
                msg_top = prov.auth_detail or "Recommended free model ($0) — click button above to connect."
                self.lbl_ai_status.setText(f"{msg_top}\n{prov.quota_hint}".strip())
            else:
                self.lbl_ai_status.setText((prov.quota_hint or prov.install_hint).strip())

    def _add_extra_models_for_provider(
        self,
        prov: AiProviderInfo,
        checked_extras: list[str],
        custom_id: str = "",
        prev_val: str = "",
    ) -> None:
        """Persist checked extra models + optional custom ID and update ``combo_ai_model``."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in list(checked_extras) + ([custom_id] if custom_id else []):
            s = str(item or "").strip()
            if s and s not in prov.available_models and s not in seen:
                seen.add(s)
                cleaned.append(s)
        self._added_ai_models[prov.id] = cleaned
        if custom_id:
            self._custom_ai_models[prov.id] = custom_id
        target = custom_id or (cleaned[0] if cleaned else "") or prev_val or prov.default_model
        self.combo_ai_model.blockSignals(True)
        self.combo_ai_model.clear()
        models = self._visible_models_for_provider(prov)
        for m in models:
            self.combo_ai_model.addItem(m)
        self.combo_ai_model.addItem("Extra models...")
        if target and target in models:
            self.combo_ai_model.setCurrentText(target)
        elif models:
            self.combo_ai_model.setCurrentIndex(0)
        self._custom_ai_models[f"_last:{prov.id}"] = self.combo_ai_model.currentText()
        self.combo_ai_model.blockSignals(False)

    def _open_extra_models_dialog(self, prov: AiProviderInfo, prev_val: str) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(f"Extra Models ({prov.id})")
        dlg.resize(400, 320)
        v = QVBoxLayout(dlg)
        v.setSpacing(8)

        desc = QLabel(
            f"Primary recommended models ({', '.join(prov.available_models)}) stay pinned above.\n"
            "Check any hidden models below to add them to the dropdown, or enter a custom model ID:"
        )
        desc.setWordWrap(True)
        v.addWidget(desc)

        if prov.id == "gemini" and prov.free_tier:
            tier_lbl = QLabel("Free tier active — showing additional free-tier Gemini models only.")
            tier_lbl.setObjectName("MutedLabel")
            tier_lbl.setWordWrap(True)
            v.addWidget(tier_lbl)

        list_w = QListWidget()
        current_added = set(self._added_ai_models.get(prov.id, []))
        extra_pool: list[str] = []
        for m in list(prov.extra_models) + self._added_ai_models.get(prov.id, []):
            ms = str(m or "").strip()
            if ms and ms not in prov.available_models and ms not in extra_pool:
                extra_pool.append(ms)
        if not extra_pool:
            empty_item = QListWidgetItem("(No hidden extra models discovered for this provider)")
            empty_item.setFlags(Qt.ItemFlag.NoItemFlags)
            list_w.addItem(empty_item)
        else:
            for m in extra_pool:
                it = QListWidgetItem(m)
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked if m in current_added else Qt.CheckState.Unchecked)
                list_w.addItem(it)
        v.addWidget(list_w, 1)

        custom_entry = QLineEdit()
        custom_entry.setPlaceholderText("Or enter a custom model ID (e.g. gemini-3.8-flash-exp)...")
        custom_entry.setText(self._custom_ai_models.get(prov.id, ""))
        v.addWidget(custom_entry)

        btn_row = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_apply = QPushButton("Apply")
        btn_apply.setObjectName("PrimaryButton")
        btn_cancel.clicked.connect(dlg.reject)
        btn_apply.clicked.connect(dlg.accept)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_apply)
        v.addLayout(btn_row)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            checked: list[str] = []
            for row_i in range(list_w.count()):
                it = list_w.item(row_i)
                if (it.flags() & Qt.ItemFlag.ItemIsUserCheckable) and it.checkState() == Qt.CheckState.Checked:
                    checked.append(it.text().strip())
            custom_id = custom_entry.text().strip()
            if not custom_id:
                self._custom_ai_models.pop(prov.id, None)
            self._add_extra_models_for_provider(prov, checked, custom_id=custom_id, prev_val=prev_val)
        else:
            self.combo_ai_model.blockSignals(True)
            self.combo_ai_model.setCurrentText(prev_val)
            self.combo_ai_model.blockSignals(False)

    def _on_ai_model_changed(self, text: str) -> None:
        prov = self._current_ai_provider()
        if prov is None:
            return
        sel = str(text or "").strip()
        if sel != "Extra models...":
            if sel:
                self._custom_ai_models[f"_last:{prov.id}"] = sel
            return
        prev_val = self._custom_ai_models.get(f"_last:{prov.id}") or prov.default_model or (
            prov.available_models[0] if prov.available_models else "auto"
        )
        self._open_extra_models_dialog(prov, prev_val)

    def _start_ai_login_watch(self, provider: AiProviderInfo) -> None:
        self._ai_login_watch_id += 1
        wid = self._ai_login_watch_id
        self._ai_watching_provider_id = provider.id
        seq_snap = self._ai_auth_seq

        def watcher() -> None:
            for _ in range(45):
                time.sleep(2.0)
                if wid != self._ai_login_watch_id:
                    return
                ok, detail = check_provider_auth(provider, timeout_s=3.5)
                if wid != self._ai_login_watch_id:
                    return
                if ok:
                    self._bridge.ai_auth_done.emit(
                        self._ai_auth_seq or seq_snap,
                        {
                            provider.id: (
                                True,
                                detail,
                                list(provider.available_models),
                                provider.default_model,
                                provider.free_tier,
                                list(provider.extra_models),
                            )
                        },
                    )
                    return

        threading.Thread(target=watcher, daemon=True).start()

    def _prompt_free_api_key_dialog(self, prov: AiProviderInfo) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(f"{prov.label} — Free Setup ($0)")
        dlg.resize(460, 220)
        v = QVBoxLayout(dlg)
        v.setSpacing(8)
        info = QLabel(
            f"Create a 100% free key (no credit card required) at:\n{prov.key_url}\n"
            "Keys are stored only locally in ~/.atmos/ai_keys.json (avoid free tiers for confidential structures)."
        )
        info.setWordWrap(True)
        v.addWidget(info)

        btn_row1 = QHBoxLayout()
        btn_open = QPushButton("1. Open Free Key Page in Browser")
        btn_open.clicked.connect(lambda: webbrowser.open(prov.key_url))
        btn_row1.addWidget(btn_open)
        if prov.auth_kind == "hybrid" and prov.executable:
            btn_cli = QPushButton("Or Sign In via CLI")
            btn_cli.clicked.connect(lambda: (launch_provider_login(prov), self._start_ai_login_watch(prov), dlg.accept()))
            btn_row1.addWidget(btn_cli)
        v.addLayout(btn_row1)

        entry = QLineEdit()
        entry.setEchoMode(QLineEdit.EchoMode.Password)
        entry.setPlaceholderText("Paste your free API key here...")
        existing = load_saved_ai_keys().get(prov.id, "")
        if existing:
            entry.setText(existing)
        v.addWidget(entry)

        btn_row2 = QHBoxLayout()
        btn_save = QPushButton("Save Free Key")
        btn_save.setObjectName("PrimaryButton")
        btn_clear = QPushButton("Clear")
        btn_cancel = QPushButton("Cancel")

        def _do_save() -> None:
            save_ai_key(prov.id, entry.text().strip())
            dlg.accept()
            self._probe_ai_auth_async()

        def _do_clear() -> None:
            save_ai_key(prov.id, "")
            dlg.accept()
            self._probe_ai_auth_async()

        btn_save.clicked.connect(_do_save)
        btn_clear.clicked.connect(_do_clear)
        btn_cancel.clicked.connect(dlg.reject)
        btn_row2.addWidget(btn_clear)
        btn_row2.addStretch(1)
        btn_row2.addWidget(btn_cancel)
        btn_row2.addWidget(btn_save)
        v.addLayout(btn_row2)
        dlg.exec()

    def _on_ai_key_clicked(self) -> None:
        prov = self._current_ai_provider()
        if prov is not None and prov.key_url:
            self._prompt_free_api_key_dialog(prov)

    def _show_agent_skill_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Studio Agent Skill (SKILL.md)")
        dlg.resize(680, 520)
        v = QVBoxLayout(dlg)
        txt = QPlainTextEdit()
        txt.setReadOnly(True)
        txt.setPlainText(load_studio_agent_skill())
        v.addWidget(txt, 1)
        btn_ok = QPushButton("Close")
        btn_ok.clicked.connect(dlg.accept)
        v.addWidget(btn_ok, alignment=Qt.AlignmentFlag.AlignRight)
        dlg.exec()

    def _on_ai_login_clicked(self) -> None:
        prov = self._current_ai_provider()
        if prov is None:
            return
        if prov.auth_kind in ("api_key", "hybrid") and prov.key_url:
            self._prompt_free_api_key_dialog(prov)
            return
        if not prov.installed:
            QMessageBox.information(self, "Agent Subscription Setup", prov.install_hint)
            return
        launched = launch_provider_login(prov)
        if launched:
            self.ai_chat_box.appendPlainText(
                f"[System] Opened sign-in window for {prov.label}. Checking status automatically..."
            )
            self.lbl_status.setText(f"Waiting for {prov.id} sign-in...")
            self._start_ai_login_watch(prov)
        else:
            self.lbl_status.setText(f"Could not launch login for {prov.label}")

    def build_ai_scene_summary(self) -> dict[str, Any]:
        """Return compact JSON-serializable state snapshot for the AI assistant."""
        syms = self._structure_cache.get("symbols", []) if self._structure_cache else []
        counts: dict[str, int] = {}
        for s in syms:
            counts[str(s)] = counts.get(str(s), 0) + 1
        sl_list = self._structure_cache.get("site_labels") if self._structure_cache else None
        unique_sites: list[str] = []
        if isinstance(sl_list, list):
            seen_s: set[str] = set()
            for lbl in sl_list:
                t = str(lbl or "").strip()
                if t and t not in seen_s:
                    seen_s.add(t)
                    unique_sites.append(t)
                    if len(unique_sites) >= 24:
                        break
        pos = self._structure_cache.get("positions", []) if self._structure_cache else []
        cell = (
            self._structure_cache.get("cell")
            if (self._structure_cache and self._structure_cache.get("has_cell"))
            else None
        )
        geom_summary = summarize_structure_geometry(syms, pos, cell) if syms else {}
        resolved_style = self._resolve_style_dict() if self._structure_cache else {}
        bond_cutoffs = dict(((resolved_style.get("bonds") or {}).get("cutoffs") or {}))
        cam_info: dict[str, Any] = {
            "preset": self._view_preset_value,
            "crop_z": self._crop_z_mode,
        }
        if self._vp_scene is not None:
            cam_info["camera_type"] = self._vp_scene.camera_type
            cam_info["ortho_scale"] = round(float(self._vp_scene.ortho_scale), 3)
        return {
            "loaded": self._structure_cache is not None,
            "summary": self._structure_summary,
            "atom_count": len(syms),
            "element_counts": counts,
            "unique_site_labels": unique_sites,
            "selected_atoms": {"count": len(self._selected_atoms), "indices": sorted(self._selected_atoms)[:16]},
            "geometry": geom_summary,
            "annotations": list(self._annotations),
            "has_forces": bool(self._structure_cache.get("forces")),
            "has_magmoms": bool(self._structure_cache.get("magmoms")),
            "bond_cutoffs": bond_cutoffs,
            "display": {
                "style": self.combo_style.currentText(),
                "atom_style": self.combo_atom_style.currentText(),
                "texture": self.combo_texture.currentText(),
                "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else "jmol",
                "scale": round(self.slider_scale.value() / 100.0, 2),
                "bonds": self.combo_bonds.currentText(),
                "bond_color": self.combo_bond_color.currentText(),
                "show_atoms": bool(self.chk_show_atoms.isChecked()),
                "show_cell": bool(self.chk_show_cell.isChecked()),
                "show_axes": bool(self.chk_show_axes.isChecked()),
                "show_cell_vectors": bool(self.chk_cell_vectors.isChecked()),
                "show_polyhedra": bool(self.chk_polyhedra.isChecked()),
                "poly_alpha_pct": int(self.slider_poly_alpha.value()) if hasattr(self, "slider_poly_alpha") else 36,
                "show_scale_bar": bool(self.chk_scale_bar.isChecked()),
                "show_hbonds": bool(self.chk_hbonds.isChecked()),
                "show_labels": bool(self.chk_labels.isChecked()),
                "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
                "z_depth_fade": bool(self.chk_z_depth_fade.isChecked()) if hasattr(self, "chk_z_depth_fade") else False,
                "slice_mode": self.combo_slice_mode.currentText() if hasattr(self, "combo_slice_mode") else "none",
                "slice_depth_pct": int(self.slider_slice_depth.value()) if hasattr(self, "slider_slice_depth") else 100,
                "z_colormap": self.combo_z_colormap.currentText() if hasattr(self, "combo_z_colormap") else "none",
                "depth_fog": bool(self.chk_depth_fog.isChecked()) if hasattr(self, "chk_depth_fog") else False,
                "vectors": self.combo_vectors.currentText() if hasattr(self, "combo_vectors") else "none",
                "vector_scale": round(self.slider_vector_scale.value() / 100.0, 2) if hasattr(self, "slider_vector_scale") else 1.0,
                "backdrop": self.combo_backdrop.currentText(),
                "save_bg": self.combo_save_bg.currentText(),
            },
            "light_sources": {
                "indices": sorted(self._light_atom_indices),
                "power": round(self.slider_light_power.value() / 100.0, 2),
                "halo": round(self.slider_light_halo.value() / 100.0, 2),
                "color": self._light_custom_color or "auto",
            },
            "dof": {
                "enabled": bool(self.chk_dof.isChecked()),
                "focus_offset": round(self.slider_dof_focus.value() / 10.0, 2),
                "blur_pct": int(self.slider_dof_blur.value()),
                "focus_atoms": sorted(self._dof_focus_atoms)[:16],
            },
            "camera": {
                **cam_info,
                "bookmarks": sorted(self._camera_bookmarks.keys()),
                "wrap": bool(self.chk_wrap.isChecked()),
            },
            "render": {
                "resolution": [self._res_w, self._res_h],
                "samples": int(self.spin_samples.value()),
            },
        }

    def _on_ai_send_clicked(self) -> None:
        self.send_ai_message(self.entry_ai_prompt.text())

    def send_ai_message(self, prompt_text: str) -> None:
        msg = str(prompt_text or "").strip()
        if not msg or self._ai_busy:
            return
        prov = self._current_ai_provider()
        if prov is None:
            return
        if self.entry_ai_prompt.text().strip() == msg:
            self.entry_ai_prompt.setText("")
        self.entry_ai_prompt.record_prompt(msg)
        if self._prompt_missing_blender:
            try:
                hist_p = Path.home() / ".atmos" / "agent_history.json"
                hist_p.parent.mkdir(parents=True, exist_ok=True)
                hist_p.write_text(json.dumps(self.entry_ai_prompt._history[-50:], ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
        self.ai_chat_box.appendPlainText(f"\nYou: {msg}")

        img_path: str | None = None
        if self.chk_ai_attach_view.isChecked() and prov.supports_image and self._vp_scene is not None:
            try:
                snap_pil = self.viewport.render_snapshot_pil()
                if snap_pil is not None:
                    snap_out = Path(self._preview_tmp_dir.name) / "ai_view.png"
                    snap_pil.save(snap_out)
                    img_path = str(snap_out)
            except Exception:
                img_path = None

        scene_ctx = self.build_ai_scene_summary()
        full_prompt = build_ai_prompt(msg, scene_ctx, self._ai_chat_history)
        self._pending_ai_user_msg = msg
        self._ai_req_seq += 1
        seq = self._ai_req_seq
        self._ai_req_struct_ver = int(self._structure_version)
        self._ai_req_input = self.entry_input.text().strip()
        cancel_ev = threading.Event()
        self._ai_cancel_event = cancel_ev
        self._ai_busy = True
        self.btn_ai_send.setEnabled(False)
        self.btn_ai_send.setText("...")
        self.btn_ai_stop.show()
        self.btn_ai_retry_alt.hide()
        chosen_model = self.combo_ai_model.currentText().strip() if hasattr(self, "combo_ai_model") else ""
        if chosen_model in ("Extra models...", "Custom model..."):
            chosen_model = self._custom_ai_models.get(f"_last:{prov.id}", "").strip() or (prov.default_model or "")
        self.lbl_status.setText(f"Asking {prov.id} ({chosen_model or 'auto'})...")

        def worker() -> None:
            reply, actions, err = run_ai_copilot_turn(
                prov,
                full_prompt,
                image_path=img_path,
                cwd=str(Path.cwd()),
                model=chosen_model or None,
                cancel_event=cancel_ev,
            )
            self._bridge.ai_done.emit(seq, reply, actions, err)

        threading.Thread(target=worker, daemon=True).start()

    def _on_ai_stop_clicked(self) -> None:
        if not self._ai_busy:
            return
        if self._ai_cancel_event is not None:
            self._ai_cancel_event.set()
        self._ai_cancel_event = None
        self._ai_req_seq += 1
        self._ai_busy = False
        self.btn_ai_send.setEnabled(True)
        self.btn_ai_send.setText("Send")
        self.btn_ai_stop.hide()
        self.ai_chat_box.appendPlainText("[Agent request cancelled]")
        self.lbl_status.setText("Agent request cancelled")

    def _on_ai_retry_alt_clicked(self) -> None:
        alt = self._ai_alt_model_suggestion.strip()
        prompt = self._last_failed_ai_prompt.strip()
        if not alt or not prompt or self._ai_busy:
            return
        self.btn_ai_retry_alt.hide()
        if self.combo_ai_model.findText(alt) < 0:
            self.combo_ai_model.insertItem(0, alt)
        self.combo_ai_model.setCurrentText(alt)
        self.send_ai_message(prompt)

    def _on_ai_undo_turn_clicked(self) -> None:
        self.undo()
        self.btn_ai_undo_turn.hide()

    def _on_ai_response_done(self, seq: int, reply: str, actions_obj: Any, err: str) -> None:
        if seq != self._ai_req_seq:
            return
        if self._ai_cancel_event is not None and self._ai_cancel_event.is_set():
            return
        self._ai_cancel_event = None
        self._ai_busy = False
        self.btn_ai_send.setEnabled(True)
        self.btn_ai_send.setText("Send")
        self.btn_ai_stop.hide()
        if err:
            self._last_error_message = str(err)
            err_low = str(err).lower()
            prov = self._current_ai_provider()
            if prov is not None and ("not signed in" in err_low or "sign in" in err_low or "login" in err_low):
                prov.authenticated = False
                prov.auth_detail = "Not signed in"
                idx = self.combo_ai_provider.currentIndex()
                if idx >= 0:
                    self.combo_ai_provider.setItemText(idx, self._format_ai_provider_item(prov))
                self._on_ai_provider_changed()
            alt_model = extract_recommended_alt_model(str(err))
            user_msg = getattr(self, "_pending_ai_user_msg", "")
            if alt_model and user_msg:
                self._ai_alt_model_suggestion = alt_model
                self._last_failed_ai_prompt = user_msg
                self.btn_ai_retry_alt.setText(f"Retry with {alt_model}")
                self.btn_ai_retry_alt.show()
            else:
                self._ai_alt_model_suggestion = ""
                self.btn_ai_retry_alt.hide()
            self.ai_chat_box.appendPlainText(f"[Error] {err}")
            self.lbl_status.setText(f"Agent error: {err[:80]}")
            return
        prov = self._current_ai_provider()
        if prov is not None and not prov.authenticated:
            prov.authenticated = True
            prov.auth_detail = "Connected"
            idx = self.combo_ai_provider.currentIndex()
            if idx >= 0:
                self.combo_ai_provider.setItemText(idx, self._format_ai_provider_item(prov))
            self._on_ai_provider_changed()
        self._ai_alt_model_suggestion = ""
        self.btn_ai_retry_alt.hide()
        actions = actions_obj if isinstance(actions_obj, list) else []
        user_msg = getattr(self, "_pending_ai_user_msg", "")
        stale_struct = (
            int(self._structure_version) != int(self._ai_req_struct_ver)
            or self.entry_input.text().strip() != self._ai_req_input
        )
        if stale_struct and actions:
            applied = 0
            diff_note = "\n[Skipped stale actions: structure changed while Agent was running]"
        else:
            before_snap = self._capture_undo_state()
            applied = self.apply_ai_actions(actions)
            if applied > 0:
                after_snap = self._capture_undo_state()
                diff_txt = compute_state_diff_summary(before_snap, after_snap)
                diff_note = f"\n[Diff: {diff_txt} — Ctrl+Z or Undo Turn]"
                self.btn_ai_undo_turn.show()
            else:
                diff_note = ""
        if user_msg:
            self._ai_chat_history.append(("user", user_msg))
        self._ai_chat_history.append(("assistant", reply))
        if len(self._ai_chat_history) > 12:
            self._ai_chat_history = self._ai_chat_history[-12:]
        self.ai_chat_box.appendPlainText(f"Agent: {reply}{diff_note}")
        self.lbl_status.setText(f"Agent applied {applied} studio change(s)" if applied > 0 else "Agent reply ready")

    @staticmethod
    def _set_combo_case_insensitive(combo: QComboBox, target_text: str) -> bool:
        low = str(target_text or "").strip().lower()
        for idx in range(combo.count()):
            if combo.itemText(idx).strip().lower() == low:
                combo.setCurrentIndex(idx)
                return True
        return False

    def _resolve_action_target_atoms(self, act: dict[str, Any]) -> tuple[bool, set[int]]:
        """Return ``(has_explicit_target, matching_indices)`` for per-atom Studio Agent actions."""
        has_target = any(k in act for k in ("indices", "elements", "sites", "use_selected"))
        if not has_target or self._structure_cache is None:
            return has_target, set()
        syms = self._structure_cache.get("symbols", [])
        sl_list = self._structure_cache.get("site_labels")
        n = len(syms)
        targets: set[int] = set()
        if act.get("use_selected") and self._selected_atoms:
            targets |= {int(i) for i in self._selected_atoms if 0 <= int(i) < n}
        if isinstance(act.get("indices"), list):
            for raw_i in act["indices"]:
                try:
                    idx_v = int(raw_i)
                    if 0 <= idx_v < n:
                        targets.add(idx_v)
                except Exception:
                    pass
        if isinstance(act.get("elements"), list):
            el_set = {str(e).strip() for e in act["elements"]}
            targets |= {i for i, s in enumerate(syms) if str(s) in el_set}
        if isinstance(act.get("sites"), list) and isinstance(sl_list, list):
            s_set = {str(x).strip() for x in act["sites"]}
            targets |= {i for i in range(min(n, len(sl_list))) if str(sl_list[i] or "").strip() in s_set}
        return True, targets

    def apply_ai_actions(self, actions: list[dict[str, Any]]) -> int:
        """Apply validated AI studio action objects atomically as a single undoable step."""
        if not actions:
            return 0
        if len(self._history) == 0 and self._structure_cache is not None:
            self._record_history_snapshot()

        raw_list: list[dict[str, Any]] = []
        for item in actions:
            if not isinstance(item, dict):
                continue
            item_kind = str(item.get("action") or item.get("type") or item.get("op") or "").strip().lower()
            if item_kind == "cli":
                raw_list.extend(translate_cli_to_actions(item.get("cmd") or item.get("args") or ""))
            else:
                raw_list.append(item)

        applied = 0
        need_rebuild = False
        need_cam_reset = False
        need_sync_alphas = False
        need_sync_lights = False
        need_sync_dof = False
        pending_render = False
        pending_top_side = False
        pending_copy = False
        pending_raw_cli: list[list[str]] = []
        spotlight_alphas: list[float] | None = None
        post_orbit: tuple[float, float] | None = None
        post_pan: tuple[float, float] | None = None
        post_zoom: float | None = None
        post_center_target: np.ndarray | None = None
        post_view_dict: dict[str, Any] | None = None
        post_save_bookmarks: list[int] = []

        widgets = (
            self.combo_style,
            self.combo_texture,
            self.combo_atom_style,
            self.combo_palette,
            self.combo_bonds,
            self.combo_bond_color,
            self.slider_scale,
            self.chk_show_atoms,
            self.chk_show_cell,
            self.chk_show_axes,
            self.chk_cell_vectors,
            self.chk_polyhedra,
            self.slider_poly_alpha,
            self.chk_scale_bar,
            self.chk_hbonds,
            self.chk_labels,
            self.chk_show_legend,
            self.chk_depth_fog,
            self.chk_z_depth_fade,
            self.combo_slice_mode,
            self.slider_slice_depth,
            self.combo_z_colormap,
            self.combo_vectors,
            self.slider_vector_scale,
            self.combo_backdrop,
            self.combo_save_bg,
            self.slider_opacity,
            self.chk_fade_selected,
            self.chk_fade_unselected,
            self.chk_selection_outline,
            self.slider_light_power,
            self.slider_light_halo,
            self.chk_dof,
            self.slider_dof_focus,
            self.slider_dof_blur,
            self.spin_samples,
            self.chk_wrap,
            self.combo_crop_z,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            for act in raw_list:
                if not isinstance(act, dict):
                    continue
                kind = str(act.get("action") or act.get("type") or act.get("op") or "").strip().lower()
                if not kind:
                    continue

                if kind == "open_path":
                    raw_p = str(act.get("path") or "").strip()
                    cand = Path(raw_p).expanduser() if raw_p else None
                    if cand is not None and not cand.is_file():
                        for base_ex in (package_dir().parent / "examples", Path.cwd() / "examples", package_dir().parent):
                            if (base_ex / raw_p).is_file():
                                cand = base_ex / raw_p
                                break
                    if cand is not None and cand.is_file():
                        cur_raw = extract_input_path(self.entry_input.text())
                        cur_resolved = None
                        if cur_raw:
                            try:
                                cur_resolved = Path(cur_raw).expanduser().resolve()
                            except Exception:
                                cur_resolved = None
                        if (
                            self._structure_cache is not None
                            and cur_resolved is not None
                            and cur_resolved == cand.resolve()
                            and not act.get("style")
                            and not act.get("view")
                        ):
                            continue
                        for w in widgets:
                            w.blockSignals(False)
                        self.open_path(str(cand), style_override=act.get("style"), view_override=act.get("view"))
                        return applied + 1
                    continue

                if kind == "run_cli_raw":
                    argv = [str(x) for x in (act.get("argv") or []) if str(x).strip()]
                    if argv:
                        pending_raw_cli.append(argv)
                        applied += 1
                    continue

                if kind == "apply_style_json":
                    st_dict = act.get("style")
                    if isinstance(st_dict, dict) and st_dict:
                        _deep_merge_dict(self._ai_style_overrides, st_dict)
                        syms_s = self._structure_cache.get("symbols", []) if self._structure_cache else []
                        sl_s = self._structure_cache.get("site_labels") if self._structure_cache else None
                        self._apply_loaded_style_state(st_dict, syms=syms_s, site_labels=sl_s, is_explicit_style=False)
                        for w in widgets:
                            w.blockSignals(True)
                        if "light_sources" in st_dict and isinstance(st_dict["light_sources"], list) and self._structure_cache is not None:
                            cols_s = self._structure_cache.get("colors")
                            resolved_lt = resolve_style_light_sources(
                                syms_s,
                                {"light_sources": st_dict["light_sources"], **st_dict},
                                site_labels=sl_s if isinstance(sl_s, list) else None,
                                atom_colors=cols_s if isinstance(cols_s, list) else None,
                            )
                            self._style_light_entries = resolved_lt
                            self._light_atom_indices.update(int(lc["index"]) for lc in resolved_lt)
                            need_sync_lights = True
                        need_rebuild = True
                        applied += 1
                    continue

                if kind == "apply_view_json":
                    if isinstance(act.get("view"), dict):
                        post_view_dict = dict(act["view"])
                        need_rebuild = True
                        applied += 1
                    continue

                if kind == "undo":
                    for w in widgets:
                        w.blockSignals(False)
                    self.undo()
                    return applied + 1
                if kind == "redo":
                    for w in widgets:
                        w.blockSignals(False)
                    self.redo()
                    return applied + 1
                if kind == "load_sample":
                    samp = str(act.get("sample", "cu_bulk")).strip()
                    for w in widgets:
                        w.blockSignals(False)
                    self.load_builtin_sample(samp)
                    return applied + 1
                if kind == "render_high_res":
                    pending_render = True
                    applied += 1
                    continue
                if kind == "render_top_side":
                    pending_top_side = True
                    applied += 1
                    continue
                if kind == "copy_image":
                    pending_copy = True
                    applied += 1
                    continue
                if kind == "step_trajectory":
                    if self._trajectory_frames:
                        raw_f = act.get("frame", "next")
                        n_f = len(self._trajectory_frames)
                        cur_f = self._trajectory_index
                        if str(raw_f).lower() == "first":
                            tgt = 0
                        elif str(raw_f).lower() == "last":
                            tgt = n_f - 1
                        elif str(raw_f).lower() == "next":
                            tgt = min(n_f - 1, cur_f + 1)
                        elif str(raw_f).lower() == "prev":
                            tgt = max(0, cur_f - 1)
                        else:
                            tgt = max(0, min(n_f - 1, int(raw_f)))
                        for w in widgets:
                            w.blockSignals(False)
                        self.slider_frame.setValue(tgt)
                        return applied + 1
                    applied += 1
                    continue

                if kind == "set_display":
                    if act.get("reset_atom_styles"):
                        self._custom_atom_styles.clear()
                    has_st_target, st_targets = self._resolve_action_target_atoms(act)
                    if "atom_style" in act:
                        if has_st_target:
                            norm_st = normalize_atom_style_name(act["atom_style"])
                            for idx_t in st_targets:
                                if norm_st:
                                    self._custom_atom_styles[idx_t] = norm_st
                                else:
                                    self._custom_atom_styles.pop(idx_t, None)
                        elif self._set_combo_case_insensitive(self.combo_atom_style, str(act["atom_style"])):
                            as_low = self.combo_atom_style.currentText().lower()
                            if "scale" not in act:
                                sv = 45 if "licorice" in as_low else 100
                                self.slider_scale.setValue(sv)
                                self.lbl_scale.setText(f"{sv / 100.0:.2f}×")
                            if "bonds" not in act:
                                self.combo_bonds.setCurrentText("none" if "van der waals" in as_low else ("table" if "licorice" in as_low else "style"))
                    if "texture" in act:
                        self._set_combo_case_insensitive(self.combo_texture, str(act["texture"]))
                    if "scale" in act:
                        sv = max(30, min(200, int(round(float(act["scale"]) * 100))))
                        self.slider_scale.setValue(sv)
                        self.lbl_scale.setText(f"{sv / 100.0:.2f}×")
                    if "bonds" in act:
                        self._set_combo_case_insensitive(self.combo_bonds, str(act["bonds"]))
                    if "bond_color" in act:
                        self._set_combo_case_insensitive(self.combo_bond_color, str(act["bond_color"]))
                    for k, chk in (
                        ("show_atoms", self.chk_show_atoms),
                        ("show_cell", self.chk_show_cell),
                        ("show_axes", self.chk_show_axes),
                        ("show_cell_vectors", self.chk_cell_vectors),
                        ("show_polyhedra", self.chk_polyhedra),
                        ("show_scale_bar", self.chk_scale_bar),
                        ("show_hbonds", self.chk_hbonds),
                        ("show_labels", self.chk_labels),
                        ("show_legend", self.chk_show_legend),
                        ("depth_fog", self.chk_depth_fog),
                    ):
                        if k in act:
                            chk.setChecked(bool(act[k]))
                    if "vectors" in act and hasattr(self, "combo_vectors"):
                        self._set_combo_case_insensitive(self.combo_vectors, str(act["vectors"]))
                    if "vector_scale" in act and hasattr(self, "slider_vector_scale"):
                        vs = max(20, min(300, int(round(float(act["vector_scale"]) * 100))))
                        self.slider_vector_scale.setValue(vs)
                        self.lbl_vector_scale.setText(f"{vs / 100.0:.2f}×")
                    if "palette" in act and hasattr(self, "combo_palette"):
                        pal_val = str(act["palette"]).strip().lower()
                        if self._set_combo_case_insensitive(self.combo_palette, pal_val):
                            if isinstance(self._ai_style_overrides.get("elements"), dict):
                                self._ai_style_overrides["elements"].pop("color_palette", None)
                    if "z_depth_fade" in act and hasattr(self, "chk_z_depth_fade"):
                        self.chk_z_depth_fade.setChecked(bool(act["z_depth_fade"]))
                        need_sync_alphas = True
                    slice_val = act.get("slice_mode", act.get("slice"))
                    if slice_val is not None and hasattr(self, "combo_slice_mode"):
                        sm = str(slice_val).strip().lower()
                        if self._set_combo_case_insensitive(self.combo_slice_mode, sm):
                            need_sync_alphas = True
                    if "slice_depth" in act and hasattr(self, "slider_slice_depth"):
                        raw_sd = float(act["slice_depth"])
                        sd_pct = max(5, min(100, int(round(raw_sd * 100.0 if raw_sd <= 1.0 else raw_sd))))
                        self.slider_slice_depth.setValue(sd_pct)
                        self.lbl_slice_depth.setText(f"{sd_pct}%")
                        need_sync_alphas = True
                    if "z_colormap" in act and hasattr(self, "combo_z_colormap"):
                        self._set_combo_case_insensitive(self.combo_z_colormap, str(act["z_colormap"]).strip().lower())
                    if "poly_alpha" in act and hasattr(self, "slider_poly_alpha"):
                        raw_pa = float(act["poly_alpha"])
                        pa_pct = max(10, min(90, int(round(raw_pa * 100.0 if raw_pa <= 1.0 else raw_pa))))
                        self.slider_poly_alpha.setValue(pa_pct)
                        self.lbl_poly_alpha.setText(f"{pa_pct}%")
                    if "backdrop" in act and self._set_combo_case_insensitive(self.combo_backdrop, str(act["backdrop"])):
                        self._user_backdrop_choice = self.combo_backdrop.currentText()
                        mode = self.backdrop_mode
                        self.welcome_widget.set_backdrop_mode(mode)
                        self.viewport.set_backdrop_mode(mode)
                    if "save_bg" in act:
                        sb = str(act["save_bg"]).strip()
                        if not self._set_combo_case_insensitive(self.combo_save_bg, sb) and sb.startswith("#") and len(sb) == 7:
                            self.combo_save_bg.addItem(sb.upper())
                            self.combo_save_bg.setCurrentText(sb.upper())
                    need_rebuild = True
                    applied += 1

                elif kind == "set_element_colors":
                    if act.get("reset"):
                        self._custom_element_colors.clear()
                        self._custom_atom_colors.clear()
                        if isinstance(self._ai_style_overrides.get("elements"), dict):
                            self._ai_style_overrides["elements"].clear()
                    cols = act.get("colors")
                    if isinstance(cols, dict):
                        for el, hx in cols.items():
                            self._custom_element_colors[str(el)] = str(hx)
                    raw_ac = act.get("atom_colors")
                    if isinstance(raw_ac, dict):
                        n_sc = len(self._structure_cache.get("symbols", [])) if self._structure_cache else None
                        for k_i, hx in raw_ac.items():
                            try:
                                idx_k = int(k_i)
                            except Exception:
                                continue
                            if n_sc is None or 0 <= idx_k < n_sc:
                                if hx:
                                    self._custom_atom_colors[idx_k] = str(hx)
                                else:
                                    self._custom_atom_colors.pop(idx_k, None)
                    has_c_target, c_targets = self._resolve_action_target_atoms(act)
                    if has_c_target and "color" in act:
                        hx_t = str(act["color"] or "").strip()
                        for idx_t in c_targets:
                            if hx_t and hx_t.lower() != "default":
                                self._custom_atom_colors[idx_t] = hx_t
                            else:
                                self._custom_atom_colors.pop(idx_t, None)
                    elem_ov = self._ai_style_overrides.setdefault("elements", {})
                    for sub_k in ("site_colors", "radii", "site_radii"):
                        if isinstance(act.get(sub_k), dict):
                            dst_sub = elem_ov.setdefault(sub_k, {})
                            for k2, v2 in act[sub_k].items():
                                dst_sub[str(k2)] = v2 if isinstance(k2, str) and isinstance(v2, (str, int, float)) else v2
                    need_rebuild = True
                    applied += 1

                elif kind == "set_polyhedra":
                    enabled = bool(act.get("enabled", True))
                    self.chk_polyhedra.setChecked(enabled)
                    poly_keys = (
                        "enabled", "centers", "ligands", "cutoff", "min_vertices", "max_vertices",
                        "color", "alpha", "roughness", "coat_weight", "coat_roughness", "ior", "specular",
                        "edge_radius", "edge_color", "edge_metallic", "edge_roughness",
                        "show_center_bonds", "center_bond_radius", "bevel_width", "inset_scale",
                    )
                    poly_ov = self._ai_style_overrides.setdefault("polyhedra", {})
                    poly_ov["enabled"] = enabled
                    for k in poly_keys:
                        if k in act:
                            poly_ov[k] = copy.deepcopy(act[k])
                    if "alpha" in act and hasattr(self, "slider_poly_alpha"):
                        raw_pa = float(act["alpha"])
                        pa_pct = max(10, min(90, int(round(raw_pa * 100.0 if raw_pa <= 1.0 else raw_pa))))
                        self.slider_poly_alpha.setValue(pa_pct)
                        self.lbl_poly_alpha.setText(f"{pa_pct}%")
                    need_rebuild = True
                    applied += 1

                elif kind == "set_bonds_style":
                    if "mode" in act:
                        self._set_combo_case_insensitive(self.combo_bonds, str(act["mode"]))
                    if "color_mode" in act:
                        self._set_combo_case_insensitive(self.combo_bond_color, str(act["color_mode"]))
                    bond_ov = self._ai_style_overrides.setdefault("bonds", {})
                    for k in ("mode", "color_mode", "color", "radius", "bicolor_split", "pair_radii", "single_color_pairs", "cutoffs"):
                        if k in act:
                            bond_ov[k] = copy.deepcopy(act[k])
                    need_rebuild = True
                    applied += 1

                elif kind == "set_annotations" and self._structure_cache is not None:
                    if bool(act.get("clear", False)):
                        self._annotations.clear()
                    raw_items = act.get("items") or act.get("annotations") or []
                    if isinstance(raw_items, list):
                        n_at = len(self._structure_cache.get("symbols", []))
                        for item in normalize_annotations_list(raw_items, n_at):
                            self._upsert_annotation(item)
                    need_rebuild = True
                    applied += 1

                elif kind == "select_atoms" and self._structure_cache is not None:
                    syms = self._structure_cache.get("symbols", [])
                    pos = self._structure_cache.get("positions", [])
                    sl_list = self._structure_cache.get("site_labels")
                    n = len(syms)
                    mode = str(act.get("mode", "elements")).strip().lower()
                    additive = bool(act.get("additive", False))
                    chosen: set[int] = set(self._selected_atoms) if additive else set()
                    if mode == "all":
                        chosen = set(range(n))
                    elif mode == "clear":
                        chosen.clear()
                    elif mode == "invert":
                        chosen = set(range(n)) - set(self._selected_atoms)
                    elif mode == "spotlight":
                        focal, sp_al = compute_adsorbate_spotlight_alphas(syms, pos, focal_indices=self._selected_atoms or None)
                        chosen = set(focal)
                        spotlight_alphas = sp_al
                    elif mode == "expand_shell":
                        cutoff_val = max(0.5, min(15.0, float(act.get("cutoff", self.spin_shell_cutoff.value()))))
                        self.spin_shell_cutoff.setValue(cutoff_val)
                        seeds = set(self._selected_atoms)
                        if not seeds and isinstance(act.get("indices"), list):
                            seeds = {int(i) for i in act["indices"] if 0 <= int(i) < n}
                        chosen = find_neighbor_atoms(pos, seeds, cutoff_a=cutoff_val)
                    elif mode == "elements":
                        el_set = {str(e).strip() for e in (act.get("elements") or [])}
                        chosen |= {i for i, s in enumerate(syms) if str(s) in el_set}
                    elif mode == "sites" and isinstance(sl_list, list):
                        s_set = {str(x).strip() for x in (act.get("sites") or [])}
                        chosen |= {i for i in range(min(n, len(sl_list))) if str(sl_list[i] or "").strip() in s_set}
                    elif mode == "indices":
                        chosen |= {int(i) for i in (act.get("indices") or []) if 0 <= int(i) < n}
                    elif mode == "z_range":
                        zmin = float(act.get("z_min", -1e9))
                        zmax = float(act.get("z_max", 1e9))
                        chosen |= {i for i, xyz in enumerate(pos) if zmin <= float(xyz[2]) <= zmax}
                    self._selected_atoms = chosen
                    self._selection_order = sorted(chosen)
                    need_sync_alphas = True
                    applied += 1

                elif kind == "set_opacity":
                    if "opacity" in act:
                        raw_op = float(act["opacity"])
                        op_pct = max(0, min(100, int(round(raw_op * 100.0 if raw_op <= 1.0 else raw_op))))
                        self.slider_opacity.setValue(op_pct)
                        self.lbl_opacity.setText(f"{op_pct}%")
                    if "fade_selected" in act:
                        self.chk_fade_selected.setChecked(bool(act["fade_selected"]))
                    if "fade_unselected" in act:
                        self.chk_fade_unselected.setChecked(bool(act["fade_unselected"]))
                    if "show_selection_outline" in act:
                        self.chk_selection_outline.setChecked(bool(act["show_selection_outline"]))
                    need_sync_alphas = True
                    applied += 1

                elif kind == "set_light_source":
                    if act.get("clear"):
                        self._light_atom_indices.clear()
                        self._light_custom_color = ""
                    elif self._structure_cache is not None:
                        syms = self._structure_cache.get("symbols", [])
                        sl_list = self._structure_cache.get("site_labels")
                        n = len(syms)
                        targets: set[int] = set()
                        if act.get("use_selected"):
                            targets |= set(self._selected_atoms)
                        if isinstance(act.get("elements"), list):
                            el_set = {str(e).strip() for e in act["elements"]}
                            targets |= {i for i, s in enumerate(syms) if str(s) in el_set}
                        if isinstance(act.get("sites"), list) and isinstance(sl_list, list):
                            s_set = {str(x).strip() for x in act["sites"]}
                            targets |= {i for i in range(min(n, len(sl_list))) if str(sl_list[i] or "").strip() in s_set}
                        if isinstance(act.get("indices"), list):
                            targets |= {int(i) for i in act["indices"] if 0 <= int(i) < n}
                        if targets:
                            self._light_atom_indices = set(sorted(targets)[:16])
                    if "color" in act:
                        col_val = str(act["color"] or "").strip()
                        self._light_custom_color = "" if col_val.lower() in ("", "auto") else col_val.upper()
                    if "power" in act:
                        pv = max(20, min(300, int(round(float(act["power"]) * 100.0))))
                        self.slider_light_power.setValue(pv)
                        self.lbl_light_power.setText(f"{pv / 100.0:.1f}×")
                    if "halo" in act:
                        raw_h = float(act["halo"])
                        hv = max(0, min(250, int(round(raw_h * 100.0 if raw_h <= 3.0 else raw_h))))
                        self.slider_light_halo.setValue(hv)
                        self.lbl_light_halo.setText(f"{hv}%")
                    need_sync_lights = True
                    need_rebuild = True
                    applied += 1

                elif kind == "set_dof":
                    if "enabled" in act:
                        self.chk_dof.setChecked(bool(act["enabled"]))
                    if act.get("focus_selected") and self._selected_atoms:
                        self._dof_focus_atoms = set(self._selected_atoms)
                        self.chk_dof.setChecked(True)
                    elif isinstance(act.get("focus_elements"), list) and self._structure_cache is not None:
                        el_set = {str(e).strip() for e in act["focus_elements"]}
                        syms = self._structure_cache.get("symbols", [])
                        hits = {i for i, s in enumerate(syms) if str(s) in el_set}
                        if hits:
                            self._dof_focus_atoms = hits
                            self.chk_dof.setChecked(True)
                    if "focus_offset" in act:
                        self._dof_focus_atoms.clear()
                        sv = max(-300, min(300, int(round(float(act["focus_offset"]) * 10.0))))
                        self.slider_dof_focus.setValue(sv)
                    if "blur" in act:
                        raw_b = float(act["blur"])
                        bv = max(5, min(200, int(round(raw_b * 100.0 if raw_b <= 2.5 else raw_b))))
                        self.slider_dof_blur.setValue(bv)
                        self.lbl_dof_blur.setText(f"{bv}%")
                    need_sync_dof = True
                    applied += 1

                elif kind == "set_camera":
                    if "preset" in act:
                        self._view_preset_value = str(act["preset"]).strip()
                        self._view_file_value = ""
                        self._use_interactive_cam = False
                        need_cam_reset = True
                        need_rebuild = True
                    if "view_file" in act and str(act["view_file"]).strip():
                        vf = Path(str(act["view_file"]).strip()).expanduser()
                        if vf.is_file():
                            self._view_file_value = str(vf)
                            self._use_interactive_cam = False
                            self._apply_loaded_view_state(self._view_file_value)
                            for w in widgets:
                                w.blockSignals(True)
                            need_cam_reset = True
                            need_rebuild = True
                    if act.get("fit"):
                        self._view_file_value = ""
                        self._use_interactive_cam = False
                        need_cam_reset = True
                        need_rebuild = True
                    if "crop_z" in act:
                        cz = str(act["crop_z"]).strip()
                        if cz in ("none", "auto"):
                            self._crop_z_mode = cz
                            self.combo_crop_z.setCurrentText(cz)
                            self.entry_crop_z.setEnabled(False)
                        else:
                            self._crop_z_mode = "custom"
                            self._crop_z_custom = cz
                            self.combo_crop_z.setCurrentText("custom")
                            self.entry_crop_z.setText(cz)
                            self.entry_crop_z.setEnabled(True)
                        need_cam_reset = True
                        need_rebuild = True
                    if isinstance(act.get("orbit_deg"), (list, tuple)) and len(act["orbit_deg"]) == 2:
                        post_orbit = (math.radians(float(act["orbit_deg"][0])), math.radians(float(act["orbit_deg"][1])))
                    if isinstance(act.get("pan"), (list, tuple)) and len(act["pan"]) == 2:
                        post_pan = (float(act["pan"][0]), float(act["pan"][1]))
                    if "zoom" in act:
                        post_zoom = float(act["zoom"])
                    if act.get("center_selected") and self._selected_atoms and self._structure_cache is not None:
                        pos = self._structure_cache.get("positions", [])
                        pts = [pos[i] for i in sorted(self._selected_atoms) if 0 <= i < len(pos)]
                        if pts:
                            post_center_target = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
                    elif isinstance(act.get("center_elements"), list) and self._structure_cache is not None:
                        el_set = {str(e).strip() for e in act["center_elements"]}
                        syms = self._structure_cache.get("symbols", [])
                        pos = self._structure_cache.get("positions", [])
                        pts = [pos[i] for i, s in enumerate(syms) if str(s) in el_set and i < len(pos)]
                        if pts:
                            post_center_target = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
                    if isinstance(act.get("replicate"), (list, tuple)) and len(act["replicate"]) == 3:
                        for sp, rv in zip((self.spin_rep_x, self.spin_rep_y, self.spin_rep_z), act["replicate"]):
                            sp.blockSignals(True)
                            sp.setValue(max(1, min(12, int(rv))))
                            sp.blockSignals(False)
                        self._schedule_inspect()
                    if "wrap" in act:
                        self.chk_wrap.setChecked(bool(act["wrap"]))
                        self._schedule_inspect()
                    if "recall_bookmark" in act:
                        try:
                            slot_r = int(act["recall_bookmark"])
                        except Exception:
                            slot_r = 0
                        bm_d = self._camera_bookmarks.get(str(slot_r))
                        if isinstance(bm_d, dict):
                            post_view_dict = copy.deepcopy(bm_d)
                    if "save_bookmark" in act:
                        try:
                            slot_s = int(act["save_bookmark"])
                        except Exception:
                            slot_s = 0
                        if slot_s in (1, 2, 3):
                            post_save_bookmarks.append(slot_s)
                    applied += 1

                elif kind == "set_material":
                    if act.get("reset_atom_materials"):
                        self._custom_atom_materials.clear()
                        need_rebuild = True
                    mat_ov = self._ai_style_overrides.setdefault("material", {})
                    for mk in ("roughness", "metallic", "specular", "coat_weight", "subsurface_weight", "ao_factor", "metal", "nonmetal", "by_element", "by_site"):
                        if mk in act:
                            mat_ov[mk] = copy.deepcopy(act[mk])
                            need_rebuild = True
                    raw_am = act.get("atom_materials")
                    if isinstance(raw_am, dict):
                        n_sc = len(self._structure_cache.get("symbols", [])) if self._structure_cache else None
                        for k_i, m_val in raw_am.items():
                            try:
                                idx_k = int(k_i)
                            except Exception:
                                continue
                            if n_sc is None or 0 <= idx_k < n_sc:
                                m_low = str(m_val or "").strip().lower()
                                if m_low and m_low != "default":
                                    self._custom_atom_materials[idx_k] = m_low
                                else:
                                    self._custom_atom_materials.pop(idx_k, None)
                                need_rebuild = True
                    has_m_target, m_targets = self._resolve_action_target_atoms(act)
                    fin_spec = str(act.get("finish") or act.get("preset") or act.get("material") or "").strip().lower()
                    if fin_spec:
                        if has_m_target:
                            for idx_t in m_targets:
                                if fin_spec in ATOM_MATERIAL_PRESETS:
                                    self._custom_atom_materials[idx_t] = fin_spec
                                elif fin_spec in ("default", "reset", "clear"):
                                    self._custom_atom_materials.pop(idx_t, None)
                            need_rebuild = True
                        elif self._set_combo_case_insensitive(self.combo_texture, fin_spec):
                            need_rebuild = True
                    applied += 1

                elif kind == "set_lighting":
                    lt_ov = self._ai_style_overrides.setdefault("lighting", {})
                    for lk in ("background_strength", "background_color", "extra_lights", "sun", "fill", "rim"):
                        if lk in act:
                            lt_ov[lk] = copy.deepcopy(act[lk])
                            need_rebuild = True
                    for shortcut_k, target_light in (("sun_energy", "sun"), ("fill_energy", "fill"), ("rim_energy", "rim")):
                        if shortcut_k in act:
                            sub = lt_ov.setdefault(target_light, {})
                            if isinstance(sub, dict):
                                sub["energy"] = float(act[shortcut_k])
                            need_rebuild = True
                    applied += 1

                elif kind == "set_render_settings":
                    if "style" in act:
                        self._select_style_value(str(act["style"]))
                        raw_st = self._resolve_raw_style_dict()
                        syms_s = self._structure_cache.get("symbols", []) if self._structure_cache else []
                        sl_s = self._structure_cache.get("site_labels") if self._structure_cache else None
                        self._apply_loaded_style_state(raw_st, syms=syms_s, site_labels=sl_s, is_explicit_style=True)
                        for w in widgets:
                            w.blockSignals(True)
                        need_rebuild = True
                    if "output_path" in act and str(act["output_path"] or "").strip():
                        self.entry_output.setText(str(act["output_path"]).strip())
                    if "resolution" in act:
                        r_raw = str(act["resolution"]).strip().lower()
                        r_map = {
                            "nature_1col": "Nature 1-Col (300 DPI)",
                            "nature_2col": "Nature 2-Col (300 DPI)",
                            "acs_1col": "ACS 1-Col (600 DPI)",
                            "acs_2col": "ACS 2-Col (600 DPI)",
                        }
                        if r_raw in r_map:
                            pname = r_map[r_raw]
                            self.combo_resolution.setCurrentText(pname)
                            rw, rh, rdpi = JOURNAL_PRESETS[pname]
                            self._res_w, self._res_h, self._target_dpi = rw, rh, rdpi
                        elif "x" in r_raw:
                            parts = [p.strip() for p in r_raw.split("x", 1)]
                            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                                self._res_w = max(16, int(parts[0]))
                                self._res_h = max(16, int(parts[1]))
                        need_rebuild = True
                    if "samples" in act:
                        self.spin_samples.setValue(max(1, min(512, int(act["samples"]))))
                    ren_ov = self._ai_style_overrides.setdefault("render", {})
                    for rk in ("view_transform", "look", "exposure"):
                        if rk in act:
                            ren_ov[rk] = act[rk]
                            need_rebuild = True
                    applied += 1
        finally:
            for w in widgets:
                w.blockSignals(False)

        if self._structure_cache is not None:
            if need_rebuild or need_cam_reset:
                self._rebuild_viewport(reset_camera=need_cam_reset, trigger_preview=False, record_undo=False)
            if self._vp_scene is not None and post_view_dict is not None:
                self._vp_scene.apply_view_dict(
                    post_view_dict,
                    aspect=self._res_w / max(1, self._res_h),
                    crop_z=self._parse_crop_z_tuple(),
                )
                self._use_interactive_cam = True
                self.viewport.mark_geometry_dirty()
                self.viewport.update()
            if self._vp_scene is not None and (
                post_orbit is not None or post_pan is not None or post_zoom is not None or post_center_target is not None
            ):
                self._use_interactive_cam = True
                if post_center_target is not None:
                    self._vp_scene.target = post_center_target.copy()
                if post_orbit is not None:
                    self._vp_scene.orbit(post_orbit[0], post_orbit[1])
                if post_pan is not None:
                    self._vp_scene.pan(post_pan[0], post_pan[1])
                if post_zoom is not None and post_zoom > 0:
                    self._vp_scene.zoom(1.0 / post_zoom)
                self.viewport.mark_geometry_dirty()
                self.viewport.update()
            for bm_slot in post_save_bookmarks:
                self.save_camera_bookmark(bm_slot)
            if need_sync_lights:
                self._sync_light_sources(trigger_blender=False, clear_preview=True)
            if need_sync_alphas:
                self._sync_selection_and_alphas(trigger_blender=False, alphas_override=spotlight_alphas)
            if need_sync_dof:
                self._sync_dof_state(trigger_blender=False, clear_preview=True)
            self._record_history_snapshot()
            self._request_blender_preview()

        for cli_argv in pending_raw_cli:
            def _run_raw(argv_tokens: list[str] = cli_argv) -> None:
                try:
                    proc = self._popen_cli(argv_tokens)
                    if proc.stdout is not None:
                        for ln in proc.stdout:
                            self._bridge.render_log.emit(ln.rstrip())
                    proc.wait()
                except Exception as exc:
                    self._bridge.render_log.emit(f"CLI error: {exc}")

            threading.Thread(target=_run_raw, daemon=True).start()

        if pending_copy and self._vp_scene is not None:
            self._on_copy_image()
        if pending_top_side and self._structure_cache is not None:
            self._on_render_top_side_panel()
        elif pending_render and self._structure_cache is not None:
            self._on_render()
        return applied

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence.StandardKey.Open, self, self._browse_input)
        QShortcut(QKeySequence.StandardKey.Undo, self, self.undo)
        QShortcut(QKeySequence.StandardKey.Redo, self, self.redo)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, self.redo)
        QShortcut(QKeySequence("Ctrl+R"), self, self._on_render)
        QShortcut(QKeySequence("Ctrl+C"), self, self._on_shortcut_copy)
        QShortcut(QKeySequence("Ctrl+K"), self, self.open_command_palette)
        QShortcut(QKeySequence("Ctrl+\\"), self, self.toggle_inspector)
        QShortcut(QKeySequence("Ctrl+,"), self, self._show_settings_dialog)
        QShortcut(QKeySequence(Qt.Key.Key_F1), self, self._show_shortcuts_dialog)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self._clear_selection)

    @staticmethod
    def _focus_is_text_input() -> bool:
        fw = QApplication.focusWidget()
        if fw is None:
            return False
        if isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
            return True
        if isinstance(fw, QComboBox) and fw.isEditable():
            return True
        return False

    def keyPressEvent(self, event: Any) -> None:
        mods = event.modifiers()
        has_cmd_mod = bool(
            mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier)
        )
        if not has_cmd_mod and not self._focus_is_text_input():
            key = event.key()
            if key == Qt.Key.Key_R:
                self._on_fit_view()
                event.accept()
                return
            if event.text() == "?":
                self._show_shortcuts_dialog()
                event.accept()
                return
            is_shift_key = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            bm_slot: int | None = None
            if key == Qt.Key.Key_1 or event.text() == "!":
                bm_slot = 1
            elif key == Qt.Key.Key_2 or event.text() == "@":
                bm_slot = 2
            elif key == Qt.Key.Key_3 or event.text() == "#":
                bm_slot = 3
            if bm_slot is not None and self._vp_scene is not None:
                if is_shift_key or str(bm_slot) not in self._camera_bookmarks:
                    self.save_camera_bookmark(bm_slot)
                else:
                    self.recall_camera_bookmark(bm_slot)
                event.accept()
                return
            if (
                key in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down)
                and self._vp_scene is not None
                and self.canvas_stack.currentWidget() is self.viewport
            ):
                self._preview_seq += 1
                self._use_interactive_cam = True
                self.viewport.clear_blender_preview()
                is_shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
                if is_shift:
                    step = max(0.25, float(self._vp_scene.ortho_scale) * 0.04)
                    dx = -step if key == Qt.Key.Key_Left else (step if key == Qt.Key.Key_Right else 0.0)
                    dy = step if key == Qt.Key.Key_Down else (-step if key == Qt.Key.Key_Up else 0.0)
                    old_tgt = self._vp_scene.target.copy()
                    self._vp_scene.pan(dx, dy)
                    if self._vp_scene.camera_location is not None:
                        self._vp_scene.camera_location = self._vp_scene.camera_location + (self._vp_scene.target - old_tgt)
                else:
                    ang = math.radians(5.0)
                    dyaw = -ang if key == Qt.Key.Key_Left else (ang if key == Qt.Key.Key_Right else 0.0)
                    dpitch = -ang if key == Qt.Key.Key_Up else (ang if key == Qt.Key.Key_Down else 0.0)
                    old_dist = None
                    if self._vp_scene.camera_location is not None:
                        _, _, old_b = quat_to_axes(self._vp_scene.quat)
                        old_dist = max(0.5, float(np.dot(self._vp_scene.camera_location - self._vp_scene.target, old_b)))
                    self._vp_scene.orbit(dyaw, dpitch)
                    if old_dist is not None:
                        _, _, new_b = quat_to_axes(self._vp_scene.quat)
                        self._vp_scene.camera_location = self._vp_scene.target + new_b * old_dist
                self.viewport.update()
                self.viewport._overlay.update()
                self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)
                self._key_preview_timer.start()
                event.accept()
                return
        super().keyPressEvent(event)

    def _detect_blender_initial(self) -> None:
        try:
            exe = str(find_blender_executable())
            self._blender_probe_failed = False
            self.entry_blender.setText(exe)
        except FileNotFoundError:
            self._blender_probe_failed = True
            if self._prompt_missing_blender:
                self.lbl_status.setText("Blender not auto-detected — OpenGL 3D works; set Blender path in Render tab for Cycles.")

    def _build_dev_tab(self) -> QWidget:
        """Built-in Examples tab (toggleable via Settings)."""
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)

        card = QFrame()
        card.setObjectName("CardGroup")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(8, 8, 8, 8)
        cl.setSpacing(6)
        hdr = QLabel("EXAMPLES")
        hdr.setObjectName("SectionHeader")
        cl.addWidget(hdr)

        note = QLabel("Built-in showcase structures & presets (toggle visibility in Settings).")
        note.setObjectName("MutedLabel")
        note.setWordWrap(True)
        cl.addWidget(note)

        grid = QGridLayout()
        grid.setHorizontalSpacing(5)
        grid.setVerticalSpacing(5)
        self.dev_sample_buttons = {}
        for idx_s, (key, label, _rel, tip) in enumerate(_DEV_SAMPLE_SPECS):
            btn = QPushButton(label)
            btn.setProperty("preset", "true")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            p_sum = (_DEV_SAMPLE_PRESETS.get(key) or {}).get("summary", "")
            btn.setToolTip(f"{tip}\nPreset: {p_sum}" if p_sum else tip)
            btn.clicked.connect(lambda _checked=False, k=key: self.load_builtin_sample(k, apply_preset=True))
            grid.addWidget(btn, idx_s // 2, idx_s % 2)
            self.dev_sample_buttons[key] = btn
        cl.addLayout(grid)

        lay.addWidget(card)

        preset_card = QFrame()
        preset_card.setObjectName("CardGroup")
        pl = QVBoxLayout(preset_card)
        pl.setContentsMargins(8, 8, 8, 8)
        pl.setSpacing(5)
        phdr = QLabel("PRESET SETTINGS")
        phdr.setObjectName("SectionHeader")
        pl.addWidget(phdr)

        self.lbl_dev_presets = QLabel()
        self.lbl_dev_presets.setWordWrap(True)
        self.lbl_dev_presets.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_dev_presets.setStyleSheet("font-size: 8pt; line-height: 1.35;")
        self._refresh_dev_presets_card("")
        pl.addWidget(self.lbl_dev_presets)
        lay.addWidget(preset_card)
        lay.addStretch(1)
        return self._wrap_scroll(inner)

    def _refresh_dev_presets_card(self, active_key: str = "") -> None:
        if not hasattr(self, "lbl_dev_presets"):
            return
        rows: list[str] = []
        for key, label, _rel, _tip in _DEV_SAMPLE_SPECS:
            summary = (_DEV_SAMPLE_PRESETS.get(key) or {}).get("summary", "Default")
            if key == active_key:
                rows.append(
                    f"<div><b style='color:#2DD4BF;'>&#9654; {label}:</b> "
                    f"<span style='color:#E2E8F0;'>{summary}</span></div>"
                )
            else:
                rows.append(
                    f"<div><b style='color:#CBD5E1;'>{label}:</b> "
                    f"<span style='color:#94A3B8;'>{summary}</span></div>"
                )
        self.lbl_dev_presets.setText("".join(rows))

    # ---- Tab & Navigation Helpers ----
    def set_examples_tab_visible(self, visible: bool) -> None:
        """Show or hide the Examples tab, switching away from it if currently active."""
        self._show_examples_tab = bool(visible)
        if self._examples_tab_idx < 0 or self._examples_tab_idx >= self.tabs.count():
            return
        if not self._show_examples_tab and self.tabs.currentIndex() == self._examples_tab_idx:
            self.tabs.setCurrentIndex(0)
        self.tabs.setTabVisible(self._examples_tab_idx, self._show_examples_tab)
        self._sync_top_nav_pills()
        self._sync_bottom_pills()

    def switch_tab(self, name: str) -> None:
        mapping = {
            "view": 0,
            "appearance": 0,
            "select": 1,
            "selection": 1,
            "scene": 2,
            "lighting": 2,
            "agent": 3,
            "assist": 3,
            "ai": 3,
            "dev": 4,
            "examples": 4,
            "render": getattr(self, "_render_tab_idx", 5),
        }
        idx = min(max(0, self.tabs.count() - 1), mapping.get(name.strip().lower(), 0))
        if idx == self._examples_tab_idx and not self._show_examples_tab:
            idx = 0
        if not self._inspector_open:
            self.toggle_inspector(True)
        self.tabs.setCurrentIndex(idx)
        self._sync_top_nav_pills()
        self._sync_bottom_pills()

    def changeEvent(self, event: Any) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            prov = self._current_ai_provider()
            need_recheck = bool(self._ai_watching_provider_id) or (
                self.tabs.currentIndex() == 3 and prov is not None and prov.installed and not prov.authenticated
            )
            if need_recheck:
                self._probe_ai_auth_async()

    # ---- File Opening & Inspection ----
    def _select_style_value(self, style_val: str) -> None:
        val = str(style_val or "").strip()
        if not val:
            return
        self.combo_style.blockSignals(True)
        try:
            if self.combo_style.findText(val) < 0:
                self.combo_style.addItem(val)
            self.combo_style.setCurrentText(val)
        finally:
            self.combo_style.blockSignals(False)

    def _on_style_combo_changed(self, *_args: Any) -> None:
        self._ai_style_overrides.clear()
        raw_st = self._resolve_raw_style_dict()
        syms = self._structure_cache.get("symbols", []) if self._structure_cache else []
        sl = self._structure_cache.get("site_labels") if self._structure_cache else None
        self._apply_loaded_style_state(raw_st, syms=syms, site_labels=sl, is_explicit_style=True)
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)

    def _resolve_raw_style_dict(self) -> dict[str, Any]:
        try:
            sp = resolve_style_path(self.combo_style.currentText().strip() or "default")
            mtime_ns = int(sp.stat().st_mtime_ns) if sp.is_file() else 0
            ck = (str(sp), mtime_ns)
            base_data = self._style_file_cache.get(ck)
            if base_data is None:
                base_data = json.loads(sp.read_text(encoding="utf-8"))
                self._style_file_cache[ck] = base_data
            return copy.deepcopy(base_data)
        except Exception:
            return {}

    def _apply_loaded_style_state(
        self,
        style_dict: dict[str, Any],
        syms: list[str] | None = None,
        site_labels: list[str] | None = None,
        is_explicit_style: bool = False,
    ) -> None:
        """Synchronize GUI controls (polyhedra, lights, cell, bonds, background, samples) from ``style_dict``."""
        if not isinstance(style_dict, dict):
            return
        poly_cfg = style_dict.get("polyhedra")
        if isinstance(poly_cfg, dict):
            self.chk_polyhedra.blockSignals(True)
            self.chk_polyhedra.setChecked(bool(poly_cfg.get("enabled", False)))
            self.chk_polyhedra.blockSignals(False)
        elif is_explicit_style:
            self.chk_polyhedra.blockSignals(True)
            self.chk_polyhedra.setChecked(False)
            self.chk_polyhedra.blockSignals(False)

        if isinstance(style_dict.get("cell"), dict):
            self.chk_show_cell.blockSignals(True)
            self.chk_show_cell.setChecked(bool(style_dict["cell"].get("enabled", True)))
            self.chk_show_cell.blockSignals(False)

        if isinstance(style_dict.get("annotations"), list):
            self._annotations = [dict(a) for a in style_dict["annotations"] if isinstance(a, dict)]

        if is_explicit_style or isinstance(style_dict.get("polyhedra"), dict) or isinstance(style_dict.get("light_sources"), list):
            explicit_rmode = str((style_dict.get("elements") or {}).get("radius_mode", "") or "").strip().lower()
            self.combo_atom_style.blockSignals(True)
            self.combo_atom_style.setCurrentText("Van der Waals" if explicit_rmode == "vdw" else "Ball and Stick")
            self.combo_atom_style.blockSignals(False)
            bonds_cfg = style_dict.get("bonds", {}) if isinstance(style_dict.get("bonds"), dict) else {}
            b_enabled = bool(bonds_cfg.get("enabled", True)) and str(bonds_cfg.get("mode", "table")).lower() != "none"
            self.combo_bonds.blockSignals(True)
            self.combo_bonds.setCurrentText("style" if b_enabled else "none")
            self.combo_bonds.blockSignals(False)
            self.combo_bond_color.blockSignals(True)
            self.combo_bond_color.setCurrentText("style")
            self.combo_bond_color.blockSignals(False)
            self.slider_scale.blockSignals(True)
            self.slider_scale.setValue(100)
            self.lbl_scale.setText("1.00×")
            self.slider_scale.blockSignals(False)

        ren_cfg = style_dict.get("render", {}) if isinstance(style_dict.get("render"), dict) else {}
        if "samples" in ren_cfg and ren_cfg["samples"] is not None:
            try:
                self.spin_samples.blockSignals(True)
                self.spin_samples.setValue(max(1, min(512, int(ren_cfg["samples"]))))
                self.spin_samples.blockSignals(False)
            except Exception:
                pass

        # Preserve the user's chosen viewport backdrop (Dark by default) instead of
        # letting a companion .style.json render.background hijack the live canvas.
        pref = self._user_backdrop_choice or "Dark"
        if self.combo_backdrop.findText(pref) < 0:
            pref = "Dark"
        self.combo_backdrop.blockSignals(True)
        self.combo_backdrop.setCurrentText(pref)
        self.combo_backdrop.blockSignals(False)
        mode = self.backdrop_mode
        self.welcome_widget.set_backdrop_mode(mode)
        self.viewport.set_backdrop_mode(mode)

        ov_cfg = style_dict.get("overlays")
        if isinstance(ov_cfg, dict):
            for key, chk in (("axes", self.chk_show_axes), ("show_axes", self.chk_show_axes), ("scale_bar", self.chk_scale_bar), ("show_scale_bar", self.chk_scale_bar), ("labels", self.chk_labels), ("show_labels", self.chk_labels)):
                if key in ov_cfg:
                    chk.blockSignals(True)
                    chk.setChecked(bool(ov_cfg[key]))
                    chk.blockSignals(False)

        if syms:
            resolved_lights = resolve_style_light_sources(
                symbols=syms,
                style=style_dict,
                existing_lights=None,
                site_labels=site_labels,
            )
            if resolved_lights:
                self._style_light_entries = list(resolved_lights)
                self._light_atom_indices = {int(e["index"]) for e in resolved_lights}
                first_col = str(resolved_lights[0].get("color", ""))
                self._light_custom_color = first_col if all(str(e.get("color", "")) == first_col for e in resolved_lights) else ""
                p_val = max(20, min(300, int(round(float(resolved_lights[0].get("intensity", 1.0)) * 100))))
                h_val = max(0, min(250, int(round(float(resolved_lights[0].get("halo", 1.0)) * 100))))
                self.slider_light_power.blockSignals(True)
                self.slider_light_power.setValue(p_val)
                self.lbl_light_power.setText(f"{p_val / 100.0:.1f}×")
                self.slider_light_power.blockSignals(False)
                self.slider_light_halo.blockSignals(True)
                self.slider_light_halo.setValue(h_val)
                self.lbl_light_halo.setText(f"{h_val}%")
                self.slider_light_halo.blockSignals(False)
                self._refresh_light_source_ui()
            elif is_explicit_style:
                self._style_light_entries = []
                self._light_atom_indices.clear()
                self._light_custom_color = ""
                self._refresh_light_source_ui()

    def _apply_loaded_view_state(self, view_path_str: str) -> None:
        """Sync GUI resolution, DOF controls, and PERSP overlay behavior from a ``view.json`` file."""
        vp_file = Path(view_path_str).expanduser()
        if not vp_file.is_file():
            return
        try:
            vd = json.loads(vp_file.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(vd, dict):
            return
        res = vd.get("resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            self._res_w = max(16, int(res[0]))
            self._res_h = max(16, int(res[1]))
        if "dof_enabled" in vd:
            self.chk_dof.blockSignals(True)
            self.chk_dof.setChecked(bool(vd.get("dof_enabled", False)))
            self.chk_dof.blockSignals(False)
        if "dof_focus_offset" in vd:
            try:
                sv = max(-300, min(300, int(round(float(vd["dof_focus_offset"]) * 10.0))))
                self.slider_dof_focus.blockSignals(True)
                self.slider_dof_focus.setValue(sv)
                self.lbl_dof_focus.setText(f"{sv / 10.0:+.1f} Å")
                self.slider_dof_focus.blockSignals(False)
            except Exception:
                pass
        if "dof_aperture" in vd:
            try:
                bv = max(5, min(200, int(round(float(vd["dof_aperture"]) / 0.0012))))
                self.slider_dof_blur.blockSignals(True)
                self.slider_dof_blur.setValue(bv)
                self.lbl_dof_blur.setText(f"{bv}%")
                self.slider_dof_blur.blockSignals(False)
            except Exception:
                pass
        if str(vd.get("camera_type", "ORTHO")).upper() == "PERSP":
            raw_st = self._resolve_raw_style_dict()
            ov = raw_st.get("overlays") if isinstance(raw_st.get("overlays"), dict) else {}
            if "scale_bar" not in ov and "show_scale_bar" not in ov:
                self.chk_scale_bar.blockSignals(True)
                self.chk_scale_bar.setChecked(False)
                self.chk_scale_bar.blockSignals(False)

    def open_path(
        self,
        path_str: str,
        style_override: str | None = None,
        view_override: str | None = None,
    ) -> None:
        p = Path(extract_input_path(path_str)).expanduser()
        self.entry_input.setText(format_input_display(str(p)))
        if not self.entry_output.text().strip():
            self.entry_output.setText(str(p.with_suffix(".png")))
        is_lammps = p.suffix.lower() in (".lmp", ".data", ".lammps") or "dump" in p.name.lower()
        self.lammps_row_widget.setVisible(bool(is_lammps or self.entry_type_map.text().strip()))

        eff_style = str(style_override).strip() if style_override else ""
        if not eff_style:
            comp_style = p.parent / f"{p.stem}.style.json"
            if comp_style.is_file():
                eff_style = str(comp_style)
        self._pending_style_path = eff_style or None

        eff_view = str(view_override).strip() if view_override else ""
        if not eff_view:
            comp_view = p.parent / f"{p.stem}.view.json"
            if comp_view.is_file():
                eff_view = str(comp_view)
        self._pending_view_path = eff_view if eff_view else ""
        self._pending_dev_preset_actions = None
        self._active_dev_sample_key = ""
        self._refresh_dev_presets_card("")
        self._schedule_inspect()

    def load_builtin_sample(self, sample_key: str, *, apply_preset: bool = False) -> None:
        """Load one of the built-in showcase structures cleanly from the Dev examples tab or Agent."""
        rel_map = {k: rel for k, _lbl, rel, _tip in _DEV_SAMPLE_SPECS if rel}
        rel = rel_map.get(sample_key, "")
        target: Path | None = None
        if rel:
            cand_paths: list[Path] = []
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                cand_paths.append(Path(meipass) / "examples" / rel)
            exe_dir = Path(sys.executable).resolve().parent
            cand_paths.extend([
                exe_dir / "_internal" / "examples" / rel,
                exe_dir / "examples" / rel,
                package_dir().parent / "examples" / rel,
                Path.cwd() / "examples" / rel,
            ])
            target = next((p for p in cand_paths if p.is_file()), None)
        if target is None:
            fallback = {
                "cu_bulk": {
                    "symbols": ["Cu"] * 4,
                    "positions": [[0.0, 0.0, 0.0], [0.0, 1.8075, 1.8075], [1.8075, 0.0, 1.8075], [1.8075, 1.8075, 0.0]],
                    "cell": [[3.615, 0.0, 0.0], [0.0, 3.615, 0.0], [0.0, 0.0, 3.615]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                },
                "water_box": {
                    "symbols": ["O", "H", "H"],
                    "positions": [[3.0, 3.0, 3.0], [3.757, 3.586, 3.0], [2.243, 3.586, 3.0]],
                    "cell": [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                },
                "co_pt111": {
                    "symbols": ["Pt"] * 9 + ["C", "O"],
                    "positions": [
                        [0.0, 0.0, 0.0], [2.77, 0.0, 0.0], [5.54, 0.0, 0.0],
                        [1.385, 2.399, 0.0], [4.155, 2.399, 0.0], [6.925, 2.399, 0.0],
                        [2.77, 4.798, 0.0], [5.54, 4.798, 0.0], [8.31, 4.798, 0.0],
                        [4.155, 2.399, 1.85], [4.155, 2.399, 3.00],
                    ],
                    "cell": [[8.31, 0.0, 0.0], [4.155, 7.197, 0.0], [0.0, 0.0, 16.0]],
                    "pbc": [True, True, False],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                },
                "fe_forces_mag": {
                    "symbols": ["Fe", "O", "O", "O", "O", "O", "O"],
                    "positions": [
                        [4.0, 4.0, 4.0],
                        [5.95, 4.0, 4.0], [2.05, 4.0, 4.0],
                        [4.0, 5.95, 4.0], [4.0, 2.05, 4.0],
                        [4.0, 4.0, 5.95], [4.0, 4.0, 2.05],
                    ],
                    "cell": [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                    "forces": [
                        [0.0, 0.0, 0.4],
                        [1.2, 0.0, 0.15], [-1.2, 0.0, 0.15],
                        [0.0, 1.2, 0.15], [0.0, -1.2, 0.15],
                        [0.0, 0.0, 1.35], [0.0, 0.0, -1.05],
                    ],
                    "magmoms": [
                        [0.0, 0.0, 3.2],
                        [0.0, 0.0, -0.35], [0.0, 0.0, -0.35],
                        [0.0, 0.0, -0.35], [0.0, 0.0, -0.35],
                        [0.0, 0.0, 0.45], [0.0, 0.0, -0.45],
                    ],
                },
            }
            if sample_key not in fallback:
                self.lbl_status.setText(f"Sample file not found: {rel or sample_key}")
                return
            out_json = Path(self._preview_tmp_dir.name) / f"sample_{sample_key}.json"
            out_json.write_text(json.dumps(fallback[sample_key]), encoding="utf-8")
            target = out_json

        self.entry_output.setText(str(target.with_suffix(".png")))
        self.open_path(str(target))
        if apply_preset:
            preset_entry = _DEV_SAMPLE_PRESETS.get(sample_key)
            if preset_entry and isinstance(preset_entry.get("actions"), list):
                self._pending_dev_preset_actions = copy.deepcopy(preset_entry["actions"])
            self._active_dev_sample_key = sample_key
            self._refresh_dev_presets_card(sample_key)
        self.lbl_status.setText(f"Loading built-in sample: {target.name}")

    def _on_input_entered(self) -> None:
        raw = extract_input_path(self.entry_input.text())
        if raw:
            self.open_path(raw)

    def _browse_input(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Atomic Structure",
            "",
            "Structure files (*.cif *.vasp *.xyz *.extxyz *.data *.lmp *.json POSCAR CONTCAR);;All files (*.*)",
        )
        if path:
            self.entry_output.setText(str(Path(path).with_suffix(".png")))
            self.open_path(path)

    def _browse_output(self) -> None:
        initial = self.entry_output.text().strip() or "render.png"
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Output PNG",
            initial,
            "PNG - Transparent (*.png);;PNG - Dark Background (*.png);;PNG - White Background (*.png)",
        )
        if path:
            self.entry_output.setText(path)
            flt = str(selected_filter or "").lower()
            if "dark" in flt:
                self.combo_save_bg.setCurrentText("Dark")
            elif "white" in flt:
                self.combo_save_bg.setCurrentText("White")
            elif "transparent" in flt:
                self.combo_save_bg.setCurrentText("Transparent")

    def _browse_blender(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Blender Executable", "", "Executable (*.exe *);;All files (*.*)")
        if path:
            self.entry_blender.setText(path)

    def _add_recent_file(self, path_str: str) -> None:
        norm = str(Path(path_str).expanduser())
        if norm in self._recent_files:
            self._recent_files.remove(norm)
        self._recent_files.insert(0, norm)
        self._recent_files = self._recent_files[:8]
        self._recent_menu.clear()
        for item_p in self._recent_files:
            act = QAction(Path(item_p).name, self)
            act.setToolTip(item_p)
            act.triggered.connect(lambda _ch=False, p=item_p: self.open_path(p))
            self._recent_menu.addAction(act)

    def _schedule_inspect(self) -> None:
        path = extract_input_path(self.entry_input.text())
        if not path:
            return
        self._welcome_cycles_worker.stop()
        self._inspect_seq += 1
        req_seq = self._inspect_seq
        rep = (int(self.spin_rep_x.value()), int(self.spin_rep_y.value()), int(self.spin_rep_z.value()))
        wrap = bool(self.chk_wrap.isChecked())
        type_map_txt = self.entry_type_map.text().strip() or None if hasattr(self, "entry_type_map") else None

        def worker() -> None:
            try:
                p = Path(path).expanduser()
                if not p.is_file():
                    self._bridge.inspect_done.emit(req_seq, path, f"File not found: {p.name}", None, "missing")
                    return
                from collections import Counter
                from atmos_studio.convert import read_structure_frames

                frames = read_structure_frames(p, type_map=type_map_txt, replicate=rep, wrap=wrap)
                if frames:
                    f0 = frames[0]
                    syms0 = f0.get("symbols", [])
                    counts = Counter(syms0)
                    formula = "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in counts.items()) or "empty"
                    has_cell0 = bool(f0.get("has_cell", False))
                    if has_cell0:
                        a_l, b_l, c_l, al, be, ga = compute_cell_parameters(f0["cell"])
                        cell_txt = f" | cell {a_l:.2f}×{b_l:.2f}×{c_l:.2f} Å ({al:.1f}°, {be:.1f}°, {ga:.1f}°)"
                    else:
                        cell_txt = " | non-periodic"
                    summary = f"{p.name} | {len(syms0)} atoms ({formula}){cell_txt}"
                else:
                    summary = f"{p.name} | 0 atoms"
                if len(frames) > 1:
                    summary = f"{summary} | {len(frames)} frames"
                self._bridge.inspect_done.emit(req_seq, path, summary, frames, "")
            except Exception as exc:
                self._bridge.inspect_done.emit(req_seq, path, f"Inspect error: {exc}", None, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _ensure_viewport_mounted(self) -> None:
        if self.canvas_stack.indexOf(self.viewport) < 0:
            try:
                from atmos_studio.qt_gui import _GL_WARMUP_LOCK

                with _GL_WARMUP_LOCK:
                    pass
            except Exception:
                pass
            self.canvas_stack.addWidget(self.viewport)

    def _on_inspect_done(self, req_seq: int, req_path: str, summary: str, frames_obj: Any, err: str) -> None:
        cur_path = extract_input_path(self.entry_input.text())
        if req_seq != self._inspect_seq or (cur_path and cur_path != req_path):
            return
        if err or not frames_obj:
            self._flash_status(summary, 3600)
            return

        frames = [dict(f) for f in frames_obj]
        self._structure_summary = summary
        self._raw_preview_pil = None
        self._atom_list_sig = None
        self._selected_atoms.clear()
        self._selection_order.clear()
        self._light_atom_indices.clear()
        self._style_light_entries = []
        self._light_custom_color = ""
        self._ai_style_overrides.clear()
        self._annotations.clear()
        self._custom_atom_colors.clear()
        self._custom_atom_materials.clear()
        self._custom_atom_styles.clear()
        self._refresh_atom_appearance_ui()
        self._refresh_light_source_ui()
        self._dof_focus_atoms.clear()
        self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)
        self._trajectory_frames = frames
        self._trajectory_index = 0
        self._base_structure_cache = dict(frames[0])
        self._structure_cache = dict(frames[0])
        self._structure_version += 1
        self._written_struct_version = -1
        self._use_interactive_cam = False
        self._history.clear()
        self._add_recent_file(req_path)

        pend_style = self._pending_style_path
        self._pending_style_path = None
        if pend_style:
            self._select_style_value(pend_style)
            self._explicit_style_active = True
        else:
            self._explicit_style_active = False

        raw_style = self._resolve_raw_style_dict()
        syms0 = self._structure_cache.get("symbols", [])
        sl0 = self._structure_cache.get("site_labels")
        self._apply_loaded_style_state(
            raw_style,
            syms=syms0,
            site_labels=sl0,
            is_explicit_style=self._explicit_style_active,
        )

        pend_view = self._pending_view_path
        self._pending_view_path = None
        if pend_view == "":
            self._view_file_value = ""
        elif pend_view and Path(pend_view).expanduser().is_file():
            self._view_file_value = str(Path(pend_view).expanduser())
            self._apply_loaded_view_state(self._view_file_value)

        self._stop_traj_play()
        if len(frames) > 1:
            self.slider_frame.blockSignals(True)
            self.slider_frame.setRange(0, len(frames) - 1)
            self.slider_frame.setValue(0)
            self.slider_frame.blockSignals(False)
            self.lbl_frame.setText(f"Frame 1/{len(frames)}")
            self.traj_bar.show()
        else:
            self.traj_bar.hide()

        self._rebuild_viewport(reset_camera=True, trigger_preview=True)
        self._update_document_pill()
        pending_preset = self._pending_dev_preset_actions
        self._pending_dev_preset_actions = None
        if pending_preset:
            self.apply_ai_actions(pending_preset)
        self.lbl_status.setText(f"Loaded {Path(req_path).name} (GL 3D ready)")

    # ---- Scene Construction & Camera ----
    @property
    def backdrop_mode(self) -> str:
        val = self.combo_backdrop.currentText().strip().lower()
        if val in ("custom image...", "image"):
            return "image"
        return val if val in ("dark", "white", "transparent") else "dark"

    @property
    def save_bg_mode(self) -> str:
        val = self.combo_save_bg.currentText().strip()
        low = val.lower()
        if low in ("custom image...", "image"):
            return "image"
        if low in ("transparent", "dark", "white"):
            return low
        if val.startswith("#") and len(val) == 7:
            return val
        return "transparent"

    def _is_vdw_atom_style(self) -> bool:
        return self.combo_atom_style.currentText().strip().lower() == "van der waals"

    def _is_dark_backdrop(self) -> bool:
        if self.backdrop_mode == "image":
            return bool(getattr(self.viewport, "_custom_bg_is_dark", True))
        return self.backdrop_mode != "white"

    def _resolve_style_dict(self, for_dark_bg: bool | None = None) -> dict[str, Any]:
        try:
            sp = resolve_style_path(self.combo_style.currentText().strip() or "default")
            mtime_ns = int(sp.stat().st_mtime_ns) if sp.is_file() else 0
            ck = (str(sp), mtime_ns)
            base_data = self._style_file_cache.get(ck)
            if base_data is None:
                base_data = json.loads(sp.read_text(encoding="utf-8"))
                self._style_file_cache[ck] = base_data
            data = copy.deepcopy(base_data)
        except Exception:
            data = {}
        pal_name = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        if pal_name and pal_name != "jmol":
            elems = data.setdefault("elements", {})
            elems["color_palette"] = pal_name
            elems.pop("colors", None)
        if self._custom_element_colors:
            elems = data.setdefault("elements", {})
            cols = elems.setdefault("colors", {})
            cols.update(self._custom_element_colors)
        if hasattr(self, "slider_poly_alpha"):
            poly_a = round(self.slider_poly_alpha.value() / 100.0, 2)
            if abs(poly_a - 0.36) > 0.01 or self.chk_polyhedra.isChecked():
                poly_cfg = data.setdefault("polyhedra", {})
                if isinstance(poly_cfg, dict):
                    poly_cfg["alpha"] = poly_a
        fin = self.combo_texture.currentText().strip().lower()
        fin_overrides = MATERIAL_FINISH_PRESETS.get(fin)
        if fin_overrides:
            mat = data.setdefault("material", {})
            mat.update(fin_overrides)
            for sub_key in ("metal", "nonmetal"):
                if isinstance(mat.get(sub_key), dict):
                    for k, v in fin_overrides.items():
                        if k != "ao_factor":
                            mat[sub_key][k] = v
        if self._ai_style_overrides:
            _deep_merge_dict(data, self._ai_style_overrides)
        ai_elems = self._ai_style_overrides.get("elements") if isinstance(self._ai_style_overrides.get("elements"), dict) else {}
        if self._is_vdw_atom_style() and "radius_mode" not in ai_elems:
            elems = data.setdefault("elements", {})
            elems["radius_mode"] = "vdw"
            if isinstance(ai_elems.get("radii"), dict):
                vdw_ov = elems.setdefault("vdw_radii", {})
                if isinstance(vdw_ov, dict):
                    vdw_ov.update(ai_elems["radii"])
            if isinstance(ai_elems.get("site_radii"), dict):
                svdw_ov = elems.setdefault("site_vdw_radii", {})
                if isinstance(svdw_ov, dict):
                    svdw_ov.update(ai_elems["site_radii"])
        if self._annotations:
            data["annotations"] = copy.deepcopy(self._annotations)
        else:
            data.pop("annotations", None)
        if hasattr(self, "chk_show_legend") and self.chk_show_legend.isChecked():
            data.setdefault("overlays", {})["legend"] = True
        if hasattr(self, "chk_depth_fog") and self.chk_depth_fog.isChecked():
            data.setdefault("overlays", {})["depth_fog"] = True
        if hasattr(self, "combo_vectors"):
            v_mode = self.combo_vectors.currentText().strip().lower()
            v_scale = round(self.slider_vector_scale.value() / 100.0, 2) if hasattr(self, "slider_vector_scale") else 1.0
            if v_mode != "none" or abs(v_scale - 1.0) > 0.01:
                vec_cfg = data.setdefault("vectors", {})
                if isinstance(vec_cfg, dict):
                    vec_cfg["mode"] = v_mode
                    vec_cfg["scale"] = v_scale
        if hasattr(self, "chk_show_cell"):
            data.setdefault("cell", {})["enabled"] = bool(self.chk_show_cell.isChecked())
        if self._key_light_azimuth is not None and self._key_light_elevation is not None:
            sun_cfg = data.setdefault("lighting", {}).setdefault("sun", {})
            if isinstance(sun_cfg, dict):
                sun_cfg["key_light_azimuth"] = round(float(self._key_light_azimuth), 2)
                sun_cfg["key_light_elevation"] = round(float(self._key_light_elevation), 2)
        use_dark_cell = self._is_dark_backdrop() if for_dark_bg is None else bool(for_dark_bg)
        if use_dark_cell:
            cell_cfg = data.setdefault("cell", {})
            cur_col = str(cell_cfg.get("color", "#111111")).strip().lstrip("#")
            if len(cur_col) == 6:
                try:
                    lum = (0.299 * int(cur_col[0:2], 16) + 0.587 * int(cur_col[2:4], 16) + 0.114 * int(cur_col[4:6], 16))
                    if lum < 75.0:
                        cell_cfg["color"] = "#CBD5E1"
                except Exception:
                    pass
        return data

    def _effective_bonds_and_scale(self) -> tuple[float, str, str]:
        return (
            self.slider_scale.value() / 100.0,
            self.combo_bonds.currentText().strip() or "style",
            self.combo_bond_color.currentText().strip() or "style",
        )

    def _parse_crop_z_tuple(self) -> tuple[float, float] | None:
        if self._crop_z_mode == "auto":
            return (2.0, 4.0)
        if self._crop_z_mode == "custom":
            parts = [float(x.strip()) for x in self._crop_z_custom.split(",") if x.strip()]
            if len(parts) == 1:
                return (parts[0], parts[0])
            if len(parts) == 2:
                return (parts[0], parts[1])
        return None

    def _apply_view_to_viewport(self, vp: ViewportScene) -> None:
        aspect = self._res_w / max(1, self._res_h)
        crop_z = self._parse_crop_z_tuple()
        if self._view_file_value and Path(self._view_file_value).is_file():
            try:
                vd = json.loads(Path(self._view_file_value).read_text(encoding="utf-8"))
                vp.apply_view_dict(vd, aspect=aspect, crop_z=crop_z)
                return
            except Exception:
                pass
        cell = vp.cell_vecs if vp.has_cell else None
        q = preset_to_quat(self._view_preset_value, cell)
        vp.fit_camera(quat=q, aspect=aspect, crop_z=crop_z)

    def _refresh_structure_annotations(
        self, style: dict[str, Any]
    ) -> tuple[tuple[np.ndarray, np.ndarray] | None, tuple[str, float, float] | None]:
        if self._structure_cache is None:
            return None, None
        syms = self._structure_cache.get("symbols", [])
        pos = self._structure_cache.get("positions", [])
        n = len(syms)
        precomputed_bonds: tuple[np.ndarray, np.ndarray] | None = None
        cmap_info: tuple[str, float, float] | None = None
        cmap_name = self.combo_z_colormap.currentText().strip().lower() if hasattr(self, "combo_z_colormap") else "none"
        if cmap_name in ("viridis", "coolwarm", "plasma") and n > 0 and len(pos) == n:
            gs_raw = self._structure_cache.get("ghost_start_index")
            main_cnt = int(gs_raw) if gs_raw is not None and 0 < int(gs_raw) <= n else n
            cols_main, z_lo, z_hi = compute_z_colormap_colors(pos[:main_cnt], cmap_name)
            new_cols = cols_main + (["#CBD5E1"] * (n - main_cnt) if main_cnt < n else [])
            if self._structure_cache.get("colors") != new_cols:
                self._structure_cache["colors"] = new_cols
                self._written_struct_version = -1
            cmap_info = (cmap_name, z_lo, z_hi)
        elif "colors" in self._structure_cache:
            self._structure_cache.pop("colors", None)
            self._written_struct_version = -1

        dashed: list[list[int]] = []
        if self.chk_hbonds.isChecked() and n > 1 and len(pos) == n:
            from atmos_studio.viewport3d import _find_bonds

            bond_cfg = dict(style.get("bonds", {}))
            b_mode = self.combo_bonds.currentText()
            if b_mode != "style":
                bond_cfg["mode"] = b_mode
                bond_cfg["enabled"] = b_mode != "none"
            pos_arr = np.asarray(pos, dtype=np.float64)
            ghost_start = self._structure_cache.get("ghost_start_index")
            bi, bj = _find_bonds(
                syms,
                pos_arr,
                bond_cfg,
                ghost_start_index=int(ghost_start) if ghost_start is not None else None,
            )
            precomputed_bonds = (bi, bj)
            for ia, ib in find_dashed_contacts(syms, pos_arr, bond_i=bi, bond_j=bj, mode="hbond", d_min=1.55, d_max=2.55):
                dashed.append([ia, ib])
        if self._structure_cache.get("dashed_bonds", []) != dashed:
            self._structure_cache["dashed_bonds"] = dashed
            self._written_struct_version = -1

        if self.chk_polyhedra.isChecked() and n >= 5 and len(pos) == n:
            polys = find_coordination_polyhedra(
                syms,
                pos,
                style=style,
                cell_vecs=self._structure_cache.get("cell") if self._structure_cache.get("has_cell") else None,
                pbc=self._structure_cache.get("pbc"),
            )
            if self._structure_cache.get("polyhedra") != polys:
                self._structure_cache["polyhedra"] = polys
                self._written_struct_version = -1
        elif "polyhedra" in self._structure_cache:
            self._structure_cache.pop("polyhedra", None)
            self._written_struct_version = -1

        show_cvec = bool(self.chk_cell_vectors.isChecked())
        if bool(self._structure_cache.get("show_cell_vectors", False)) != show_cvec:
            if show_cvec:
                self._structure_cache["show_cell_vectors"] = True
            else:
                self._structure_cache.pop("show_cell_vectors", None)
            self._written_struct_version = -1

        lights = self._build_light_sources_list(style)
        if self._structure_cache.get("light_sources", []) != lights:
            if lights:
                self._structure_cache["light_sources"] = lights
            else:
                self._structure_cache.pop("light_sources", None)
            self._written_struct_version = -1

        for cache_key, src_map in (
            ("atom_colors", self._custom_atom_colors),
            ("atom_materials", self._custom_atom_materials),
            ("atom_styles", self._custom_atom_styles),
        ):
            clean_map = {str(k): str(v) for k, v in sorted(src_map.items()) if 0 <= int(k) < n and v}
            if clean_map:
                if self._structure_cache.get(cache_key) != clean_map:
                    self._structure_cache[cache_key] = clean_map
                    self._written_struct_version = -1
            elif cache_key in self._structure_cache:
                self._structure_cache.pop(cache_key, None)
                self._written_struct_version = -1
        return precomputed_bonds, cmap_info

    def _rebuild_viewport(
        self,
        reset_camera: bool = False,
        trigger_preview: bool = False,
        record_undo: bool = True,
    ) -> None:
        if self._structure_cache is None:
            return
        prev_cam = None
        prev_axes_pos = None
        prev_legend_pos = None
        if not reset_camera and self._vp_scene is not None:
            prev_axes_pos = tuple(self._vp_scene.axes_pos)
            prev_legend_pos = tuple(self._vp_scene.legend_pos)
            if self._use_interactive_cam:
                prev_cam = (self._vp_scene.quat, self._vp_scene.target.copy(), self._vp_scene.ortho_scale)

        style = self._resolve_style_dict()
        precomputed_bonds, cmap_info = self._refresh_structure_annotations(style)
        r_scale, b_mode, b_col = self._effective_bonds_and_scale()

        vp = ViewportScene.from_neutral_dict(
            self._structure_cache,
            style=style,
            radius_scale=r_scale,
            bonds_mode=b_mode,
            bond_color=b_col,
            show_cell=bool(self.chk_show_cell.isChecked()),
            show_atoms=bool(self.chk_show_atoms.isChecked()),
            show_labels=bool(self.chk_labels.isChecked()),
            show_axes=bool(self.chk_show_axes.isChecked()),
            axes_labels=True,
            axes_pos=prev_axes_pos if prev_axes_pos is not None else (0.12, 0.86),
            legend_pos=prev_legend_pos if prev_legend_pos is not None else (0.03, 0.03),
            dark_backdrop=self._is_dark_backdrop(),
            selected_atoms=set(self._selected_atoms),
            show_selection_highlight=bool(self.chk_selection_outline.isChecked()),
            show_scale_bar=bool(self.chk_scale_bar.isChecked()),
            show_measure_overlay=bool(self.chk_selection_outline.isChecked()),
            selection_order=list(self._selection_order),
            colormap_info=cmap_info,
            show_cell_vectors=bool(self.chk_cell_vectors.isChecked()),
            show_legend=bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            depth_fog=bool(self.chk_depth_fog.isChecked()) if hasattr(self, "chk_depth_fog") else False,
            precomputed_bonds=precomputed_bonds,
        )
        if prev_cam is not None:
            vp.quat, vp.target, vp.ortho_scale = prev_cam
        else:
            self._apply_view_to_viewport(vp)
        self._vp_scene = vp
        self._vp_base_radii = vp.radii / max(1e-4, float(r_scale))
        if self._key_light_azimuth is not None and self._key_light_elevation is not None:
            vp.key_light_azimuth = float(self._key_light_azimuth)
            vp.key_light_elevation = float(self._key_light_elevation)
        if hasattr(self.combo_palette, "set_structure_symbols") and vp.symbols:
            self.combo_palette.set_structure_symbols(list(vp.symbols))
        if vp.camera_type == "PERSP" and vp.dof_fstop is not None:
            self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)
            vp.dof_fstop = vp.dof_fstop
        else:
            self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)

        self._refresh_element_chips()
        self._refresh_atom_list()
        self._sync_selection_and_alphas(trigger_blender=False, sync_list=False)
        self._update_measurement_label()
        self._ensure_viewport_mounted()
        self._preview_seq += 1
        self._raw_preview_pil = None
        self._review_active = False
        self._last_highres_render = None
        self.viewport.clear_blender_preview()
        self.viewport.set_scene(
            vp,
            res_w=self._res_w,
            res_h=self._res_h,
            dark_backdrop=self._is_dark_backdrop(),
            structure_summary=self._structure_summary,
            material_finish=self.combo_texture.currentText().strip().lower(),
            backdrop_mode=self.backdrop_mode,
        )
        if self.canvas_stack.currentWidget() is not self.viewport:
            self.canvas_stack.setCurrentWidget(self.viewport)
        self._sync_bottom_pills()
        if record_undo:
            self._record_history_snapshot()
        if trigger_preview:
            self._request_blender_preview()

    # ---- Control Callbacks ----
    def _sync_key_light_ui(self, az: float, el: float) -> None:
        if hasattr(self, "key_light_hemisphere"):
            self.key_light_hemisphere.set_angles(az, el, emit_signal=False)
        if hasattr(self, "spin_key_azimuth"):
            self.spin_key_azimuth.blockSignals(True)
            self.spin_key_azimuth.setValue(float(az))
            self.spin_key_azimuth.blockSignals(False)
        if hasattr(self, "spin_key_elevation"):
            self.spin_key_elevation.blockSignals(True)
            self.spin_key_elevation.setValue(float(el))
            self.spin_key_elevation.blockSignals(False)
        if hasattr(self.combo_texture, "set_light_direction"):
            self.combo_texture.set_light_direction(az, el)

    def _apply_key_light_live(self, az: float, el: float) -> None:
        self._key_light_azimuth = float(az) % 360.0
        self._key_light_elevation = max(5.0, min(89.0, float(el)))
        self._sync_key_light_ui(self._key_light_azimuth, self._key_light_elevation)
        if self._vp_scene is not None:
            self._vp_scene.key_light_azimuth = self._key_light_azimuth
            self._vp_scene.key_light_elevation = self._key_light_elevation
            self._preview_seq += 1
            self._raw_preview_pil = None
            self._review_active = False
            self.viewport.clear_blender_preview()
            self._sync_bottom_pills()
            self.viewport.update()

    def _on_key_light_dragged(self, az: float, el: float) -> None:
        self._apply_key_light_live(az, el)

    def _on_key_light_committed(self, az: float, el: float) -> None:
        self._apply_key_light_live(az, el)
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_key_light_spin_changed(self, _val: float) -> None:
        az = float(self.spin_key_azimuth.value())
        el = float(self.spin_key_elevation.value())
        self._apply_key_light_live(az, el)

    def _on_key_light_spin_committed(self, _val: float) -> None:
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_key_light_reset(self) -> None:
        self._key_light_azimuth = None
        self._key_light_elevation = None
        self._sync_key_light_ui(DEFAULT_KEY_LIGHT_AZIMUTH, DEFAULT_KEY_LIGHT_ELEVATION)
        if self._vp_scene is not None:
            self._vp_scene.key_light_azimuth = None
            self._vp_scene.key_light_elevation = None
            self._preview_seq += 1
            self._raw_preview_pil = None
            self._review_active = False
            self.viewport.clear_blender_preview()
            self._sync_bottom_pills()
            self.viewport.update()
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_atom_style_changed(self, style_text: str) -> None:
        self.chk_show_atoms.blockSignals(True)
        self.chk_show_atoms.setChecked(True)
        self.chk_show_atoms.blockSignals(False)

        self.slider_scale.blockSignals(True)
        self.combo_bonds.blockSignals(True)
        if style_text == "Van der Waals":
            self.slider_scale.setValue(100)
            self.lbl_scale.setText("1.00×")
            self.combo_bonds.setCurrentText("none")
        elif style_text == "Licorice":
            self.slider_scale.setValue(45)
            self.lbl_scale.setText("0.45×")
            self.combo_bonds.setCurrentText("table")
        else:
            self.slider_scale.setValue(100)
            self.lbl_scale.setText("1.00×")
            self.combo_bonds.setCurrentText("style")
        self.slider_scale.blockSignals(False)
        self.combo_bonds.blockSignals(False)
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)

    def _on_scale_slider_changed(self, val: int) -> None:
        self.lbl_scale.setText(f"{val / 100.0:.2f}×")
        if self._vp_scene is not None and self._vp_base_radii is not None and len(self._vp_base_radii) == len(self._vp_scene.radii):
            self._vp_scene.radii = self._vp_base_radii * (val / 100.0)
            self._vp_scene._bond_cache_key = None
            self._preview_seq += 1
            self._raw_preview_pil = None
            self.viewport.clear_blender_preview()
            self.viewport.mark_geometry_dirty()
            self.viewport.update()
        else:
            self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)

    def _on_scale_slider_released(self) -> None:
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_overlay_toggle_changed(self, *_args: Any) -> None:
        if self._vp_scene is not None:
            self._vp_scene.show_axes = bool(self.chk_show_axes.isChecked())
            self._vp_scene.show_scale_bar = bool(self.chk_scale_bar.isChecked())
            self._vp_scene.show_labels = bool(self.chk_labels.isChecked())
            if hasattr(self, "chk_show_legend"):
                self._vp_scene.show_legend = bool(self.chk_show_legend.isChecked())
            if hasattr(self, "chk_depth_fog"):
                self._vp_scene.depth_fog = bool(self.chk_depth_fog.isChecked())
            self.viewport._overlay.update()
            self.viewport.update()
            self._record_history_snapshot()

    def _on_annotation_moved(self) -> None:
        if self._vp_scene is not None:
            self._annotations = copy.deepcopy(getattr(self._vp_scene, "annotations", []))
            self._record_history_snapshot()

    def _on_vector_scale_changed(self, val: int) -> None:
        self.lbl_vector_scale.setText(f"{val / 100.0:.2f}×")
        self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)

    def _on_display_control_changed(self, *_args: Any) -> None:
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)

    def _on_slice_control_changed(self, *_args: Any) -> None:
        self._sync_selection_and_alphas(trigger_blender=True, sync_list=False)
        self._record_history_snapshot()

    def _on_slice_depth_changed(self, val: int) -> None:
        self.lbl_slice_depth.setText(f"{val}%")
        self._sync_selection_and_alphas(trigger_blender=False, sync_list=False)

    def _on_poly_alpha_changed(self, val: int) -> None:
        self.lbl_poly_alpha.setText(f"{val}%")
        self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)

    def set_custom_background_image(self, image_path: str | Path, *, target: str = "both") -> bool:
        """Load a custom background image from ``image_path`` for the viewport and/or PNG export."""
        p = Path(image_path).expanduser()
        if not p.is_file():
            self._flash_status(f"Background image not found: {p.name}", 3200)
            return False
        try:
            from PIL import Image

            rgba = Image.open(p).convert("RGBA")
        except Exception as exc:
            self._flash_status(f"Failed to load background image: {exc}", 3600)
            return False

        t_norm = str(target or "both").strip().lower()
        if t_norm in ("both", "viewport"):
            self._custom_bg_image_path = str(p)
            self._custom_bg_pil = rgba
            self.viewport.set_custom_bg_image(rgba)
            self.welcome_widget.set_custom_bg_pixmap(
                self.viewport._custom_bg_pixmap,
                is_dark=bool(self.viewport._custom_bg_is_dark),
            )
            if not self._custom_save_bg_image_path:
                self._custom_save_bg_image_path = str(p)
                self._custom_save_bg_pil = rgba
            self._user_backdrop_choice = "Custom Image..."
            self.combo_backdrop.blockSignals(True)
            self.combo_backdrop.setCurrentText("Custom Image...")
            self.combo_backdrop.blockSignals(False)
            self._apply_backdrop_mode("image", record_undo=True)
        if t_norm in ("both", "export"):
            self._custom_save_bg_image_path = str(p)
            self._custom_save_bg_pil = rgba
            self.combo_save_bg.blockSignals(True)
            self.combo_save_bg.setCurrentText("Custom Image...")
            self.combo_save_bg.blockSignals(False)
            self._sync_save_bg_menu_checks()
        self._flash_status(f"Custom background image loaded: {p.name}")
        return True

    def _browse_custom_bg_image(self, target: str) -> bool:
        start_dir = ""
        cur_p = self._custom_bg_image_path if target == "viewport" else (self._custom_save_bg_image_path or self._custom_bg_image_path)
        if cur_p:
            try:
                start_dir = str(Path(cur_p).parent)
            except Exception:
                start_dir = ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Custom Background Image",
            start_dir,
            "Image files (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;All files (*.*)",
        )
        if not path:
            return False
        return self.set_custom_background_image(path, target=target)

    def _sync_backdrop_dots(self) -> None:
        if not hasattr(self, "backdrop_dots"):
            return
        dot_map = {"dark": "Dark", "white": "White", "transparent": "Transparent"}
        mapped = dot_map.get(str(self.backdrop_mode or "dark").strip().lower(), "")
        if mapped:
            self.backdrop_dots.setCurrentText(mapped)
        else:
            self.backdrop_dots.clearSelection()

    def _apply_backdrop_mode(self, mode: str, *, record_undo: bool = True) -> None:
        self.welcome_widget.set_backdrop_mode(mode)
        self.viewport.set_backdrop_mode(mode)
        self._sync_backdrop_dots()
        if self._vp_scene is not None:
            self._vp_scene.dark_backdrop = self._is_dark_backdrop()
            self.viewport.dark_backdrop = self._is_dark_backdrop()
            need_preview = bool(self.chk_show_cell.isChecked() and self._vp_scene.has_cell)
            self.viewport.mark_geometry_dirty()
            self.viewport.update()
            self.viewport._overlay.update()
            if record_undo:
                self._record_history_snapshot()
            if need_preview:
                self._preview_seq += 1
                self._raw_preview_pil = None
                self.viewport.clear_blender_preview()
                self._request_blender_preview()

    def _on_backdrop_changed(self, text: str) -> None:
        raw = str(text or "Dark").strip()
        if raw.lower() == "custom image...":
            if self._custom_bg_pil is None:
                self._skip_next_bg_activated = True
                if not self._browse_custom_bg_image("viewport"):
                    fallback = self._user_backdrop_choice if self._user_backdrop_choice != "Custom Image..." else "Dark"
                    self.combo_backdrop.blockSignals(True)
                    self.combo_backdrop.setCurrentText(fallback)
                    self.combo_backdrop.blockSignals(False)
                    return
                return
            self._user_backdrop_choice = "Custom Image..."
            self._apply_backdrop_mode("image", record_undo=True)
            return
        self._user_backdrop_choice = raw
        if hasattr(self, "backdrop_dots"):
            self.backdrop_dots.setCurrentText(raw)
        mode = raw.lower()
        self._apply_backdrop_mode(mode, record_undo=True)

    def _on_backdrop_activated(self, _index: int) -> None:
        if self._skip_next_bg_activated:
            self._skip_next_bg_activated = False
            return
        if self.combo_backdrop.currentText().strip().lower() == "custom image...":
            self._browse_custom_bg_image("viewport")

    def _on_save_bg_changed(self, text: str) -> None:
        if str(text or "").strip().lower() == "custom image...":
            has_img = (self._custom_save_bg_pil is not None) or (self._custom_bg_pil is not None)
            if not has_img:
                self._skip_next_save_bg_activated = True
                if not self._browse_custom_bg_image("export"):
                    self.combo_save_bg.blockSignals(True)
                    self.combo_save_bg.setCurrentText("Transparent")
                    self.combo_save_bg.blockSignals(False)
        self._sync_save_bg_menu_checks()

    def _on_save_bg_activated(self, _index: int) -> None:
        if self._skip_next_save_bg_activated:
            self._skip_next_save_bg_activated = False
            return
        if self.combo_save_bg.currentText().strip().lower() == "custom image...":
            self._browse_custom_bg_image("export")

    def _on_welcome_cycles_ready(self, frame_paths: Any) -> None:
        if isinstance(frame_paths, list) and frame_paths:
            self.welcome_widget.upgrade_to_cycles_frames(frame_paths)

    def _on_crop_z_changed(self, mode: str) -> None:
        self._crop_z_mode = mode
        self.entry_crop_z.setEnabled(mode == "custom")
        self._crop_z_custom = self.entry_crop_z.text().strip() or "2.0,4.0"
        self._rebuild_viewport(reset_camera=not self._use_interactive_cam, trigger_preview=True)

    def _on_res_preset_changed(self, preset_name: str) -> None:
        w, h, dpi = JOURNAL_PRESETS.get(preset_name, (1400, 1400, 300))
        self._set_resolution(w, h, dpi=dpi, trigger_preview=True)

    def _set_resolution(self, w: int, h: int, dpi: int = 300, trigger_preview: bool = True) -> None:
        self._res_w = max(16, int(w))
        self._res_h = max(16, int(h))
        self._target_dpi = max(72, int(dpi))
        if self._vp_scene is not None and not self._use_interactive_cam:
            self._apply_view_to_viewport(self._vp_scene)
        if self._vp_scene is not None:
            self.viewport.set_scene(
                self._vp_scene,
                res_w=self._res_w,
                res_h=self._res_h,
                dark_backdrop=self._is_dark_backdrop(),
                structure_summary=self._structure_summary,
                material_finish=self.combo_texture.currentText().strip().lower(),
                backdrop_mode=self.backdrop_mode,
            )
            if trigger_preview:
                self._request_blender_preview()
        self.lbl_status.setText(f"Resolution {self._res_w}×{self._res_h} @ {self._target_dpi} DPI")

    def _pick_view_preset(self, preset: str) -> None:
        self._view_preset_value = preset
        self._view_file_value = ""
        self._use_interactive_cam = False
        if self._vp_scene is not None:
            self._apply_view_to_viewport(self._vp_scene)
            self._sync_dof_state(trigger_blender=False, clear_preview=True, redraw=False)
            self.viewport.clear_blender_preview()
            self.viewport.mark_geometry_dirty()
            self.viewport.update()
            self._record_history_snapshot()
            self._request_blender_preview()

    def _refresh_bookmark_buttons(self) -> None:
        if not hasattr(self, "btn_cam_bookmarks"):
            return
        for slot, btn in self.btn_cam_bookmarks.items():
            saved = str(slot) in self._camera_bookmarks
            btn.setText(f"Cam {slot} ●" if saved else f"Cam {slot}")

    def save_camera_bookmark(self, slot: int) -> bool:
        """Save current viewport camera framing into bookmark ``slot`` (1..3)."""
        if self._vp_scene is None or slot not in (1, 2, 3):
            return False
        self._camera_bookmarks[str(slot)] = copy.deepcopy(self._vp_scene.to_view_dict(self._res_w, self._res_h))
        self._refresh_bookmark_buttons()
        self._flash_status(f"Saved Camera Bookmark {slot} (press {slot} to recall)")
        return True

    def recall_camera_bookmark(self, slot: int) -> bool:
        """Restore camera framing from bookmark ``slot`` (1..3) if saved."""
        bm = self._camera_bookmarks.get(str(slot))
        if self._vp_scene is None or not isinstance(bm, dict):
            return False
        self._use_interactive_cam = True
        aspect = float(self._res_w) / max(1.0, float(self._res_h))
        crop_z = self._parse_crop_z_tuple()
        self._vp_scene.apply_view_dict(bm, aspect=aspect, crop_z=crop_z, fit_override=False)
        self._sync_dof_state(trigger_blender=False, clear_preview=True, redraw=False)
        self._review_active = False
        self.viewport.clear_blender_preview()
        self._sync_bottom_pills()
        self.viewport.mark_geometry_dirty()
        self.viewport.update()
        self.viewport._overlay.update()
        self._record_history_snapshot()
        self._request_blender_preview()
        self._flash_status(f"Recalled Camera Bookmark {slot}")
        return True

    def _on_camera_bookmark_clicked(self, slot: int) -> None:
        mods = QApplication.keyboardModifiers()
        if bool(mods & Qt.KeyboardModifier.ShiftModifier) or str(slot) not in self._camera_bookmarks:
            self.save_camera_bookmark(slot)
        else:
            self.recall_camera_bookmark(slot)

    def build_command_palette_entries(self) -> list[dict[str, Any]]:
        """Return executable entries displayed by the ``Ctrl+K`` command palette."""
        entries: list[dict[str, Any]] = [
            {"id": "fit_view", "label": "Fit View to Structure", "category": "Camera", "shortcut": "R", "keywords": "reset framing zoom", "callback": self._on_fit_view},
            {"id": "toggle_legend", "label": "Toggle Composition Legend", "category": "Overlay", "shortcut": "", "keywords": "legend key elements", "callback": lambda: self.chk_show_legend.toggle()},
            {"id": "toggle_depth_fog", "label": "Toggle OpenGL Depth Fog", "category": "Overlay", "shortcut": "", "keywords": "fog mist atmosphere", "callback": lambda: self.chk_depth_fog.toggle()},
            {"id": "toggle_axes", "label": "Toggle Reference Axes", "category": "Overlay", "shortcut": "", "keywords": "axes gizmo", "callback": lambda: self.chk_show_axes.toggle()},
            {"id": "toggle_scale_bar", "label": "Toggle Scale Bar (Å)", "category": "Overlay", "shortcut": "", "keywords": "scale bar angstrom", "callback": lambda: self.chk_scale_bar.toggle()},
            {"id": "toggle_polyhedra", "label": "Toggle Coordination Polyhedra", "category": "Display", "shortcut": "", "keywords": "polyhedra coordination", "callback": lambda: self.chk_polyhedra.toggle()},
            {"id": "toggle_labels", "label": "Toggle Atom Labels", "category": "Overlay", "shortcut": "", "keywords": "labels indices", "callback": lambda: self.chk_labels.toggle()},
            {"id": "toggle_z_fade", "label": "Toggle Z-Depth Fade", "category": "Display", "shortcut": "", "keywords": "depth fade slab", "callback": lambda: self.chk_z_depth_fade.toggle()},
            {"id": "vectors_none", "label": "Vectors: None", "category": "Vectors", "shortcut": "", "keywords": "hide arrows vectors", "callback": lambda: self.combo_vectors.setCurrentText("none")},
            {"id": "vectors_forces", "label": "Vectors: Atomic Forces", "category": "Vectors", "shortcut": "", "keywords": "forces arrows 3d", "callback": lambda: self.combo_vectors.setCurrentText("forces")},
            {"id": "vectors_magmoms", "label": "Vectors: Magnetic Moments", "category": "Vectors", "shortcut": "", "keywords": "magmoms spin arrows", "callback": lambda: self.combo_vectors.setCurrentText("magmoms")},
            {"id": "cam_iso", "label": "Camera Preset: ISO", "category": "Camera", "shortcut": "", "keywords": "isometric view", "callback": lambda: self._pick_view_preset("iso")},
            {"id": "cam_side", "label": "Camera Preset: Side Oblique", "category": "Camera", "shortcut": "", "keywords": "side oblique slab", "callback": lambda: self._pick_view_preset("side-oblique")},
            {"id": "cam_c", "label": "Camera Preset: Top (c)", "category": "Camera", "shortcut": "", "keywords": "top c axis", "callback": lambda: self._pick_view_preset("c")},
            {"id": "save_bm1", "label": "Save Camera Bookmark 1", "category": "Bookmark", "shortcut": "Shift+1", "keywords": "camera save slot 1", "callback": lambda: self.save_camera_bookmark(1)},
            {"id": "recall_bm1", "label": "Recall Camera Bookmark 1", "category": "Bookmark", "shortcut": "1", "keywords": "camera recall slot 1", "callback": lambda: self.recall_camera_bookmark(1)},
            {"id": "save_bm2", "label": "Save Camera Bookmark 2", "category": "Bookmark", "shortcut": "Shift+2", "keywords": "camera save slot 2", "callback": lambda: self.save_camera_bookmark(2)},
            {"id": "recall_bm2", "label": "Recall Camera Bookmark 2", "category": "Bookmark", "shortcut": "2", "keywords": "camera recall slot 2", "callback": lambda: self.recall_camera_bookmark(2)},
            {"id": "save_bm3", "label": "Save Camera Bookmark 3", "category": "Bookmark", "shortcut": "Shift+3", "keywords": "camera save slot 3", "callback": lambda: self.save_camera_bookmark(3)},
            {"id": "recall_bm3", "label": "Recall Camera Bookmark 3", "category": "Bookmark", "shortcut": "3", "keywords": "camera recall slot 3", "callback": lambda: self.recall_camera_bookmark(3)},
            {"id": "render_png", "label": "Render High-Res Cycles PNG", "category": "Render", "shortcut": "Ctrl+R", "keywords": "export png blender", "callback": self._on_render},
            {"id": "copy_image", "label": "Copy Viewport Image", "category": "Render", "shortcut": "Ctrl+C", "keywords": "clipboard copy png", "callback": self._on_copy_image},
            {"id": "undo", "label": "Undo", "category": "Edit", "shortcut": "Ctrl+Z", "keywords": "history revert", "callback": self.undo},
            {"id": "redo", "label": "Redo", "category": "Edit", "shortcut": "Ctrl+Y", "keywords": "history forward", "callback": self.redo},
        ]
        return entries

    def open_command_palette(self) -> dict[str, Any] | None:
        """Open the modal ``Ctrl+K`` Command Palette dialog and run the chosen action."""
        entries = self.build_command_palette_entries()
        dlg = _CommandPaletteDialog(entries, self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_entry is not None:
            cb = dlg.selected_entry.get("callback")
            if callable(cb):
                cb()
            return dlg.selected_entry
        return None

    def _on_fit_view(self) -> None:
        self._view_file_value = ""
        self._use_interactive_cam = False
        if self._vp_scene is not None:
            self._apply_view_to_viewport(self._vp_scene)
            self._sync_dof_state(trigger_blender=False, clear_preview=True, redraw=False)
            self._review_active = False
            self.viewport.clear_blender_preview()
            self._sync_bottom_pills()
            self.viewport.update()
            self._record_history_snapshot()
            self._request_blender_preview()

    def _on_save_view_json(self) -> None:
        if self._vp_scene is None:
            self._flash_status("Load or drop a structure first to save view.json")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save view.json", "view.json", "JSON files (*.json)")
        if not path:
            return
        payload = self._vp_scene.to_view_dict(self._res_w, self._res_h)
        try:
            Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            self._flash_status(f"Failed to save view: {exc}", 3600)
            QMessageBox.warning(self, "Save view.json", f"Could not write {path}:\n{exc}")
            return
        self._view_file_value = path
        self._flash_status(f"Saved view -> {Path(path).name}")

    def _on_save_companion_pack(self) -> None:
        if self._vp_scene is None or self._structure_cache is None:
            self._flash_status("Load a structure first before saving a companion pack")
            return
        try:
            self.save_companion_pack()
        except OSError as exc:
            self._flash_status(f"Failed to save companion pack: {exc}", 3600)
            QMessageBox.warning(self, "Save Companion Pack", f"Could not write companion files:\n{exc}")

    def save_companion_pack(self, out_dir: Path | None = None) -> tuple[Path, Path, str]:
        """Export paired ``<stem>.style.json`` and ``<stem>.view.json`` and copy CLI command."""
        if self._vp_scene is None or self._structure_cache is None:
            raise RuntimeError("Load a structure before saving a companion pack.")
        raw_inp = extract_input_path(self.entry_input.text()).strip()
        in_path = Path(raw_inp).expanduser() if raw_inp else Path("structure.cif")
        target_dir = Path(out_dir) if out_dir is not None else in_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        stem = in_path.stem or "structure"
        style_path = target_dir / f"{stem}.style.json"
        view_path = target_dir / f"{stem}.view.json"
        style_dict = self._resolve_style_dict(for_dark_bg=(self.save_bg_mode == "dark"))
        view_dict = self._vp_scene.to_view_dict(self._res_w, self._res_h)
        style_path.write_text(json.dumps(style_dict, indent=2, ensure_ascii=False), encoding="utf-8")
        view_path.write_text(json.dumps(view_dict, indent=2, ensure_ascii=False), encoding="utf-8")

        r_scale, b_mode, b_col = self._effective_bonds_and_scale()
        cmd_parts = [
            "atmos",
            "render",
            f'"{in_path}"',
            "--style",
            f'"{style_path}"',
            "--view",
            f'"{view_path}"',
            "--resolution",
            f"{self._res_w}x{self._res_h}",
            "--dpi",
            str(self._target_dpi),
            "--samples",
            str(int(self.spin_samples.value())),
        ]
        if b_mode and b_mode != "style":
            cmd_parts.extend(["--bonds", b_mode])
        if b_col and b_col != "style":
            cmd_parts.extend(["--bond-color", b_col])
        if abs(r_scale - 1.0) > 1e-3:
            cmd_parts.extend(["--radius-scale", f"{r_scale:.2f}"])
        if not self.chk_show_cell.isChecked():
            cmd_parts.append("--no-cell")
        pal = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        if pal and pal != "jmol":
            cmd_parts.extend(["--palette", pal])
        cli_cmd = " ".join(cmd_parts)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(cli_cmd)
        self._flash_status(f"Saved pack {style_path.name} + {view_path.name} (CLI copied)")
        return style_path, view_path, cli_cmd

    def capture_settings_dict(self) -> dict[str, Any]:
        """Return editable interface & Studio default preferences."""
        bd_cur = self._user_backdrop_choice or self.combo_backdrop.currentText()
        if bd_cur not in ("Dark", "White", "Transparent"):
            bd_cur = "Dark"
        sb_cur = self.combo_save_bg.currentText()
        if sb_cur not in ("Transparent", "Dark", "White"):
            sb_cur = "Transparent"
        return {
            "show_examples_tab": bool(self._show_examples_tab),
            "backdrop": bd_cur,
            "save_bg": sb_cur,
            "atom_style": self.combo_atom_style.currentText() if hasattr(self, "combo_atom_style") else FACTORY_DEFAULTS["atom_style"],
            "texture": self.combo_texture.currentText(),
            "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else FACTORY_DEFAULTS["palette"],
            "resolution_preset": self.combo_resolution.currentText(),
            "samples": int(self.spin_samples.value()),
            "show_cell": bool(self.chk_show_cell.isChecked()) if hasattr(self, "chk_show_cell") else True,
            "show_axes": bool(self.chk_show_axes.isChecked()) if hasattr(self, "chk_show_axes") else True,
            "show_scale_bar": bool(self.chk_scale_bar.isChecked()) if hasattr(self, "chk_scale_bar") else True,
            "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            "auto_preview": bool(self.chk_auto_preview.isChecked()),
            "show_selection_outline": bool(self.chk_selection_outline.isChecked()) if hasattr(self, "chk_selection_outline") else True,
        }

    def apply_settings_dict(self, cfg: dict[str, Any], *, persist: bool = False) -> None:
        """Apply interface & Studio defaults to active controls, canvas, and optionally session file."""
        if not isinstance(cfg, dict):
            return
        self.apply_session_dict(cfg)
        if self._structure_cache is not None:
            self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        if persist:
            self.save_session_to()
        self._flash_status("Settings applied")

    def capture_session_dict(self) -> dict[str, Any]:
        """Serialize persistent Studio UI preferences for cross-session continuity."""
        return {
            "version": 1,
            "show_examples_tab": bool(self._show_examples_tab),
            "style": self.combo_style.currentText(),
            "atom_style": self.combo_atom_style.currentText() if hasattr(self, "combo_atom_style") else "Van der Waals",
            "texture": self.combo_texture.currentText(),
            "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else "jmol",
            "backdrop": self._user_backdrop_choice or self.combo_backdrop.currentText(),
            "custom_bg_image": self._custom_bg_image_path,
            "save_bg": self.combo_save_bg.currentText(),
            "custom_save_bg_image": self._custom_save_bg_image_path,
            "resolution_preset": self.combo_resolution.currentText(),
            "samples": int(self.spin_samples.value()),
            "show_cell": bool(self.chk_show_cell.isChecked()) if hasattr(self, "chk_show_cell") else True,
            "show_axes": bool(self.chk_show_axes.isChecked()) if hasattr(self, "chk_show_axes") else True,
            "show_scale_bar": bool(self.chk_scale_bar.isChecked()) if hasattr(self, "chk_scale_bar") else True,
            "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            "auto_preview": bool(self.chk_auto_preview.isChecked()),
            "show_selection_outline": bool(self.chk_selection_outline.isChecked()) if hasattr(self, "chk_selection_outline") else True,
            "z_depth_fade": bool(self.chk_z_depth_fade.isChecked()) if hasattr(self, "chk_z_depth_fade") else False,
            "type_map": self.entry_type_map.text().strip() if hasattr(self, "entry_type_map") else "",
            "last_input": extract_input_path(self.entry_input.text()).strip(),
            "recent_files": list(self._recent_files[:8]),
            "camera_bookmarks": copy.deepcopy(self._camera_bookmarks),
        }

    def apply_session_dict(self, data: dict[str, Any]) -> None:
        """Restore Studio UI preferences from a session dict without failing on unknown keys."""
        if not isinstance(data, dict) or not data:
            return
        widgets = (
            self.combo_style,
            self.combo_atom_style,
            self.combo_texture,
            self.combo_palette,
            self.combo_backdrop,
            self.combo_save_bg,
            self.combo_resolution,
            self.spin_samples,
            self.chk_show_cell,
            self.chk_show_axes,
            self.chk_scale_bar,
            self.chk_show_legend,
            self.chk_auto_preview,
            self.chk_selection_outline,
            self.chk_z_depth_fade,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            if "show_examples_tab" in data:
                self.set_examples_tab_visible(bool(data["show_examples_tab"]))
            st = str(data.get("style", "")).strip()
            if st and self.combo_style.findText(st) >= 0:
                self.combo_style.setCurrentText(st)
            ast = str(data.get("atom_style", "")).strip()
            if ast and self.combo_atom_style.findText(ast) >= 0:
                self.combo_atom_style.setCurrentText(ast)
                self.chk_show_atoms.blockSignals(True)
                self.chk_show_atoms.setChecked(True)
                self.chk_show_atoms.blockSignals(False)
                self.slider_scale.blockSignals(True)
                self.combo_bonds.blockSignals(True)
                if ast == "Van der Waals":
                    self.slider_scale.setValue(100)
                    self.lbl_scale.setText("1.00×")
                    self.combo_bonds.setCurrentText("none")
                elif ast == "Licorice":
                    self.slider_scale.setValue(45)
                    self.lbl_scale.setText("0.45×")
                    self.combo_bonds.setCurrentText("table")
                else:
                    self.slider_scale.setValue(100)
                    self.lbl_scale.setText("1.00×")
                    self.combo_bonds.setCurrentText("style")
                self.slider_scale.blockSignals(False)
                self.combo_bonds.blockSignals(False)
            tx = str(data.get("texture", "")).strip()
            if tx and self.combo_texture.findText(tx) >= 0:
                self.combo_texture.setCurrentText(tx)
            pal = str(data.get("palette", "")).strip()
            if pal and self.combo_palette.findText(pal) >= 0:
                self.combo_palette.setCurrentText(pal)
            cbg = str(data.get("custom_bg_image", "") or "").strip()
            if cbg and Path(cbg).is_file():
                self.set_custom_background_image(cbg, target="viewport")
            csbg = str(data.get("custom_save_bg_image", "") or "").strip()
            if csbg and Path(csbg).is_file():
                try:
                    from PIL import Image

                    self._custom_save_bg_image_path = csbg
                    self._custom_save_bg_pil = Image.open(csbg).convert("RGBA")
                except Exception:
                    pass
            bd = str(data.get("backdrop", "")).strip()
            if bd and self.combo_backdrop.findText(bd) >= 0:
                if bd.lower() != "custom image..." or self._custom_bg_pil is not None:
                    self._user_backdrop_choice = bd
                    self.combo_backdrop.setCurrentText(bd)
                    self.welcome_widget.set_backdrop_mode(self.backdrop_mode)
                    self.viewport.set_backdrop_mode(self.backdrop_mode)
            self._sync_backdrop_dots()
            sb = str(data.get("save_bg", "")).strip()
            if sb and self.combo_save_bg.findText(sb) >= 0:
                if sb.lower() != "custom image..." or self._custom_save_bg_pil is not None or self._custom_bg_pil is not None:
                    self.combo_save_bg.setCurrentText(sb)
            self._sync_save_bg_menu_checks()
            rp = str(data.get("resolution_preset", "")).strip()
            if rp and rp in JOURNAL_PRESETS and self.combo_resolution.findText(rp) >= 0:
                self.combo_resolution.setCurrentText(rp)
                w, h, dpi = JOURNAL_PRESETS[rp]
                self._res_w, self._res_h, self._target_dpi = w, h, dpi
            if "samples" in data:
                self.spin_samples.setValue(max(1, min(512, int(data["samples"]))))
            if "show_cell" in data:
                self.chk_show_cell.setChecked(bool(data["show_cell"]))
            if "show_axes" in data:
                self.chk_show_axes.setChecked(bool(data["show_axes"]))
            if "show_scale_bar" in data:
                self.chk_scale_bar.setChecked(bool(data["show_scale_bar"]))
            if "show_legend" in data:
                self.chk_show_legend.setChecked(bool(data["show_legend"]))
            if "auto_preview" in data:
                self.chk_auto_preview.setChecked(bool(data["auto_preview"]))
            if "show_selection_outline" in data:
                self.chk_selection_outline.setChecked(bool(data["show_selection_outline"]))
            if "z_depth_fade" in data:
                self.chk_z_depth_fade.setChecked(bool(data["z_depth_fade"]))
            tm = str(data.get("type_map", "") or "").strip()
            if tm and hasattr(self, "entry_type_map"):
                self.entry_type_map.setText(tm)
            rec = data.get("recent_files")
            if isinstance(rec, list):
                for rp_item in reversed(rec[:8]):
                    if isinstance(rp_item, str) and rp_item.strip():
                        self._add_recent_file(rp_item.strip())
            bms = data.get("camera_bookmarks")
            if isinstance(bms, dict):
                cleaned_bms: dict[str, dict[str, Any]] = {}
                for k_bm, v_bm in bms.items():
                    if str(k_bm) in ("1", "2", "3") and isinstance(v_bm, dict):
                        cleaned_bms[str(k_bm)] = copy.deepcopy(v_bm)
                self._camera_bookmarks = cleaned_bms
                self._refresh_bookmark_buttons()
        finally:
            for w in widgets:
                w.blockSignals(False)

    def save_session_to(self, path: Path | None = None) -> bool:
        return save_gui_session(self.capture_session_dict(), path=path)

    def load_session_from(self, path: Path | None = None) -> dict[str, Any]:
        data = load_gui_session(path=path)
        if data:
            self.apply_session_dict(data)
        return data

    def _on_shortcut_copy(self) -> None:
        fw = QApplication.focusWidget()
        if isinstance(fw, QPlainTextEdit):
            if fw.textCursor().hasSelection():
                fw.copy()
                self._flash_status("Copied selected text to clipboard")
            return
        if isinstance(fw, QLineEdit):
            if fw.hasSelectedText():
                fw.copy()
                self._flash_status("Copied selected text to clipboard")
            return
        for box in (getattr(self, "ai_chat_box", None), getattr(self, "log_box", None)):
            if box is not None and box.isVisible() and box.textCursor().hasSelection():
                box.copy()
                self._flash_status("Copied selected text to clipboard")
                return
        self._on_copy_image()

    def _on_copy_image(self) -> None:
        rec = self._last_highres_render
        img = rec.get("final_img").copy() if (isinstance(rec, dict) and rec.get("final_img") is not None) else None
        if img is None and self._vp_scene is not None:
            img = self.viewport.render_snapshot_pil()
        if img is None:
            self._flash_status("Load a structure first to copy image")
            return
        if copy_pil_image_to_clipboard(img):
            self._flash_status("Copied image to clipboard")
        else:
            QMessageBox.warning(self, "Copy Image", "Clipboard copy failed on this system.")

    # ---- OpenGL Viewport Signals & Auto Blender Preview ----
    def _on_gl_interaction_started(self) -> None:
        self._preview_seq += 1
        self._use_interactive_cam = True
        self._review_active = False
        self._last_highres_render = None
        self._sync_bottom_pills()
        if self._vp_scene is not None and self._vp_scene.camera_type == "PERSP":
            # Keep PERSP projection and dof_fstop; clear fixed location so orbit recomputes loc dynamically
            self._vp_scene.camera_location = None

    def _on_gl_camera_changed(self) -> None:
        self._use_interactive_cam = True
        self._review_active = False
        self._last_highres_render = None
        self._sync_bottom_pills()
        if self._dof_focus_atoms and self._vp_scene is not None:
            self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)

    def _recomposite_highres_overlay(self, label: str) -> None:
        self._record_history_snapshot()
        rec = self._last_highres_render
        if not isinstance(rec, dict) or self._vp_scene is None:
            return
        raw_img = rec.get("raw_img")
        target_path = rec.get("target_path")
        rs = rec.get("snap")
        if raw_img is None or not isinstance(target_path, Path) or not isinstance(rs, dict):
            return
        rvp = rs.get("vp")
        if rvp is not None:
            rvp.legend_pos = tuple(self._vp_scene.legend_pos)
            rvp.axes_pos = tuple(self._vp_scene.axes_pos)
        try:
            self._composite_and_save_highres(raw_img, target_path, rs)
            self._flash_status(f"Updated {label} position & saved {target_path.name}")
        except Exception as exc:
            self._append_log(f"Re-composite warning: {exc}")

    def _on_legend_moved(self) -> None:
        self._recomposite_highres_overlay("legend")

    def _on_axes_moved(self) -> None:
        self._recomposite_highres_overlay("axes")

    def _on_gl_camera_settled(self) -> None:
        self._use_interactive_cam = True
        self._record_history_snapshot()
        self._request_blender_preview()

    def _on_gl_atom_clicked(self, idx: int, additive: bool) -> None:
        if not additive:
            if idx in self._selected_atoms:
                self._selected_atoms.remove(idx)
                self._selection_order = [i for i in self._selection_order if i != idx]
            else:
                self._selected_atoms.add(idx)
                if idx not in self._selection_order:
                    self._selection_order.append(idx)
        else:
            self._selected_atoms.add(idx)
            if idx not in self._selection_order:
                self._selection_order.append(idx)
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    # ---- Selection & Spotlight ----
    def _refresh_element_chips(self) -> None:
        if not hasattr(self, "_elem_chips_layout"):
            return
        while self._elem_chips_layout.count():
            child = self._elem_chips_layout.takeAt(0)
            w = child.widget() if child is not None else None
            if w is not None:
                w.deleteLater()
        self._elem_chip_buttons.clear()
        if self._structure_cache is None:
            self._elem_chips_host.hide()
            return
        syms = self._structure_cache.get("symbols", [])
        seen: list[str] = []
        counts: dict[str, int] = {}
        for s in syms:
            st = str(s)
            if st not in counts:
                seen.append(st)
            counts[st] = counts.get(st, 0) + 1
        if not seen:
            self._elem_chips_host.hide()
            return
        for el in seen[:8]:
            btn = QPushButton(f"{el} ({counts[el]})")
            btn.setToolTip(f"Select all {el} atoms (Ctrl+Click to add/toggle)")
            btn.clicked.connect(lambda _ch=False, elem=el: self._on_element_chip_clicked(elem))
            self._elem_chips_layout.addWidget(btn)
            self._elem_chip_buttons.append(btn)
        self._elem_chips_layout.addStretch(1)
        self._elem_chips_host.show()

    def _on_element_chip_clicked(self, element: str, additive: bool | None = None) -> None:
        if self._structure_cache is None:
            return
        syms = self._structure_cache.get("symbols", [])
        matches = {i for i, s in enumerate(syms) if str(s) == element}
        if not matches:
            return
        if additive is None:
            additive = bool(QApplication.keyboardModifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        if additive:
            if matches.issubset(self._selected_atoms):
                self._selected_atoms -= matches
            else:
                self._selected_atoms |= matches
            self._selection_order = [i for i in self._selection_order if i in self._selected_atoms] + sorted(self._selected_atoms - set(self._selection_order))
        else:
            self._selected_atoms = matches
            self._selection_order = sorted(matches)
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status(f"Selected {len(self._selected_atoms)} atom(s) via chip '{element}'")

    def _on_expand_shell(self) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            self._flash_status("Select 1 or more seed atoms first to expand neighbor shell")
            return
        pos = self._structure_cache.get("positions", [])
        cutoff = float(self.spin_shell_cutoff.value()) if hasattr(self, "spin_shell_cutoff") else 3.2
        expanded = find_neighbor_atoms(pos, self._selected_atoms, cutoff_a=cutoff)
        self._selected_atoms = set(expanded)
        self._selection_order = [i for i in self._selection_order if i in expanded] + sorted(expanded - set(self._selection_order))
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status(f"Expanded shell ({cutoff:.1f} Å) -> {len(expanded)} atom(s)")

    def _refresh_atom_list(self, force: bool = False) -> None:
        if self._structure_cache is None:
            self.atom_list.clear()
            self._atom_list_sig = None
            return
        syms = self._structure_cache.get("symbols", [])
        pos = self._structure_cache.get("positions", [])
        head = tuple((round(float(xyz[0]), 3), round(float(xyz[1]), 3), round(float(xyz[2]), 3)) for xyz in pos[:32])
        tail = tuple((round(float(xyz[0]), 3), round(float(xyz[1]), 3), round(float(xyz[2]), 3)) for xyz in pos[-8:]) if len(pos) > 32 else ()
        sig = (len(syms), tuple(syms), head, tail)
        if not force and self._atom_list_sig == sig and self.atom_list.count() == len(syms):
            self.atom_list.set_selected_rows(self._selected_atoms)
            return
        self.atom_list.set_atoms(list(syms), pos)
        self.atom_list.set_selected_rows(self._selected_atoms)
        self._atom_list_sig = sig

    def _on_atom_list_selection_changed(self, *_args: Any) -> None:
        sel = self.atom_list.selected_rows()
        self._selected_atoms = sel
        self._selection_order = [i for i in self._selection_order if i in sel] + sorted(sel - set(self._selection_order))
        self._sync_selection_and_alphas(trigger_blender=True, sync_list=False)

    def _on_opacity_changed(self, val: int) -> None:
        self.lbl_opacity.setText(f"{val}%")
        self._sync_selection_and_alphas(trigger_blender=False, sync_list=False)

    def _on_selection_outline_toggled(self, checked: bool) -> None:
        if self._vp_scene is not None:
            self._vp_scene.show_selection_highlight = bool(checked)
            self._vp_scene.show_measure_overlay = bool(checked)
            self.viewport.mark_atoms_dirty()
            self.viewport.update()
            self.viewport._overlay.update()
            self._record_history_snapshot()

    def _on_fade_selected_toggled(self, checked: bool) -> None:
        if checked and self.chk_fade_unselected.isChecked():
            self.chk_fade_unselected.blockSignals(True)
            self.chk_fade_unselected.setChecked(False)
            self.chk_fade_unselected.blockSignals(False)
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    def _on_fade_unselected_toggled(self, checked: bool) -> None:
        if checked and self.chk_fade_selected.isChecked():
            self.chk_fade_selected.blockSignals(True)
            self.chk_fade_selected.setChecked(False)
            self.chk_fade_selected.blockSignals(False)
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()

    def _update_measurement_label(self) -> None:
        if self._structure_cache is None:
            self.lbl_measurement.setText("Click 1–4 atoms to measure distance / angle / dihedral")
            if hasattr(self, "lbl_scope"):
                self.lbl_scope.setText("Scope: Scene")
            self._sync_bottom_pills()
            return
        syms = self._structure_cache.get("symbols", [])
        pos = self._structure_cache.get("positions", [])
        has_cell = bool(self._structure_cache.get("has_cell", False))
        cell_v = self._structure_cache.get("cell") if has_cell else None
        pbc_v = self._structure_cache.get("pbc") if has_cell else None
        summary = compute_selection_measurement(syms, pos, self._selection_order, cell_vecs=cell_v, pbc=pbc_v)
        self.lbl_measurement.setText(summary)
        n_sel = len(self._selected_atoms)
        if hasattr(self, "lbl_scope"):
            self.lbl_scope.setText(f"Scope: Selected ({n_sel})" if n_sel > 0 else "Scope: Scene")
        if hasattr(self, "selection_strip") and n_sel > 0:
            n_ord = len(self._selection_order)
            if n_ord in (2, 3, 4):
                val_part = summary.split(": ", 1)[-1].split("  (", 1)[0]
                kind_word = {2: "Distance", 3: "Angle", 4: "Dihedral"}.get(n_ord, "Measure")
                pin_lbl = {2: "Pin Distance", 3: "Pin Angle", 4: "Pin Dihedral"}.get(n_ord, "Pin Measure")
                self.btn_strip_pin.setText(pin_lbl)
                short_html = (
                    f'<span style="color:#EEF3F7; font-weight:600;">Selected ({n_sel})</span>'
                    f'<span style="color:#8B98A5;"> &nbsp;·&nbsp; {html.escape(kind_word)} </span>'
                    f'<span style="color:#EEF3F7; font-weight:600;">{html.escape(val_part)}</span>'
                )
            else:
                short_html = f'<span style="color:#EEF3F7; font-weight:600;">Selected ({n_sel})</span>'
            self.lbl_sel_strip.setText(short_html)
            self.btn_strip_pin.setVisible(n_ord in (2, 3, 4))
        self._sync_bottom_pills()

    @staticmethod
    def _annotation_dedup_key(item: dict[str, Any]) -> tuple[str, tuple[int, ...], str]:
        kind = str(item.get("kind") or item.get("type") or "").strip().lower()
        idx_list = [int(i) for i in item.get("indices", [])]
        if kind == "caption":
            return ("caption", tuple(sorted(idx_list)), "")
        return (kind, tuple(idx_list), str(item.get("axis", "")))

    def _upsert_annotation(self, item: dict[str, Any]) -> None:
        key = self._annotation_dedup_key(item)
        for idx, existing in enumerate(self._annotations):
            if self._annotation_dedup_key(existing) == key:
                self._annotations[idx] = dict(item)
                return
        self._annotations.append(dict(item))

    def _on_pin_measure(self) -> None:
        if self._structure_cache is None:
            return
        n_sel = len(self._selection_order)
        kind_map = {2: "distance", 3: "angle", 4: "dihedral"}
        kind = kind_map.get(n_sel)
        if kind is None:
            self._flash_status("Select 2–4 atoms first to pin distance, angle, or dihedral")
            return
        n_at = len(self._structure_cache.get("symbols", []))
        norm = normalize_annotations_list([{"type": kind, "indices": list(self._selection_order)}], n_at)
        if not norm:
            return
        self._upsert_annotation(norm[0])
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._flash_status(f"Pinned {kind} annotation ({len(self._annotations)} total)")

    def _on_pin_tilt(self) -> None:
        if self._structure_cache is None or len(self._selection_order) != 2:
            self._flash_status("Select exactly 2 atoms first to pin tilt angle from +z")
            return
        n_at = len(self._structure_cache.get("symbols", []))
        norm = normalize_annotations_list(
            [{"type": "tilt", "indices": list(self._selection_order), "axis": "z"}],
            n_at,
        )
        if not norm:
            return
        self._upsert_annotation(norm[0])
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._flash_status(f"Pinned tilt annotation ({len(self._annotations)} total)")

    def _on_pin_caption(self, text_override: str | None = None, pos_override: str = "auto") -> None:
        if self._structure_cache is None:
            return
        indices = list(self._selection_order) if self._selection_order else sorted(self._selected_atoms)
        if not indices:
            self._flash_status("Select 1 or more atoms first to add a caption callout")
            return
        syms = self._structure_cache.get("symbols", [])
        n_at = len(syms)
        valid_idx = [int(i) for i in indices if 0 <= int(i) < n_at]
        if not valid_idx:
            return
        target_key = ("caption", tuple(sorted(valid_idx)), "")
        existing_txt = ""
        for ex in self._annotations:
            if self._annotation_dedup_key(ex) == target_key:
                existing_txt = str(ex.get("text") or ex.get("label") or "")
                break
        if text_override is None:
            atom_desc = ", ".join(atom_label(i, syms[i]) for i in valid_idx[:4])
            if len(valid_idx) > 4:
                atom_desc += f" (+{len(valid_idx) - 4})"
            txt, ok = QInputDialog.getMultiLineText(
                self,
                "Add Atom Caption",
                f"Description callout for {atom_desc}:",
                existing_txt,
            )
            if not ok or not txt.strip():
                return
        else:
            txt = str(text_override).strip()
            if not txt:
                return
        spec = {"type": "caption", "indices": valid_idx, "text": txt.strip(), "pos": pos_override}
        norm = normalize_annotations_list([spec], n_at)
        if not norm:
            return
        self._upsert_annotation(norm[0])
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._flash_status(f"Pinned caption annotation ({len(self._annotations)} total)")

    def _on_viewport_context_menu(self, pos: QPoint) -> None:
        if self._structure_cache is None or self._vp_scene is None:
            return
        picked = self.viewport.pick_atom(pos.x(), pos.y())
        syms = self._structure_cache.get("symbols", [])
        menu = QMenu(self)
        if picked is not None and 0 <= picked < len(syms):
            lbl = atom_label(picked, syms[picked])

            def _caption_picked() -> None:
                if picked not in self._selected_atoms:
                    self._selected_atoms = {picked}
                    self._selection_order = [picked]
                    self._sync_selection_and_alphas(trigger_blender=False)
                self._on_pin_caption()

            menu.addAction(f"Add Caption to {lbl}...", _caption_picked)
            if len(self._selected_atoms) > 1 and picked in self._selected_atoms:
                menu.addAction(f"Add Caption to Selected ({len(self._selected_atoms)})...", lambda: self._on_pin_caption())
        elif self._selected_atoms:
            menu.addAction(f"Add Caption to Selected ({len(self._selected_atoms)})...", lambda: self._on_pin_caption())
        if 2 <= len(self._selection_order) <= 4:
            menu.addAction("Pin Measure", self._on_pin_measure)
        if len(self._selection_order) == 2:
            menu.addAction("Pin Tilt (+z)", self._on_pin_tilt)
        if self._annotations:
            menu.addAction("Clear Pinned Annotations", self._on_clear_annotations)
        if not menu.isEmpty():
            menu.addSeparator()
        menu.addAction("Copy Image", self._on_copy_image)
        menu.addAction("Fit View", self._on_fit_view)
        menu.exec(self.viewport.mapToGlobal(pos))

    def _on_clear_annotations(self) -> None:
        if not self._annotations:
            self._flash_status("No pinned annotations to clear")
            return
        self._annotations.clear()
        self._rebuild_viewport(reset_camera=False, trigger_preview=True)
        self._flash_status("Cleared pinned annotations")

    def _sync_selection_and_alphas(
        self,
        trigger_blender: bool = False,
        sync_list: bool = True,
        alphas_override: list[float] | None = None,
    ) -> None:
        if self._structure_cache is None:
            return
        n = len(self._structure_cache.get("symbols", []))
        if alphas_override is not None:
            alphas = list(alphas_override)
        elif self.chk_fade_unselected.isChecked() and self._selected_atoms:
            alphas = compute_atom_alphas(
                n,
                self._selected_atoms,
                self.slider_opacity.value() / 100.0,
                invert=True,
            )
        elif self.chk_fade_selected.isChecked() and self._selected_atoms:
            alphas = compute_atom_alphas(
                n,
                self._selected_atoms,
                self.slider_opacity.value() / 100.0,
                invert=False,
            )
        else:
            alphas = [1.0] * n

        pos = self._structure_cache.get("positions", [])
        if alphas_override is None and hasattr(self, "chk_z_depth_fade") and self.chk_z_depth_fade.isChecked() and len(pos) == n and n > 0:
            z_alphas = compute_depth_fade_alphas(pos, min_alpha=0.25, max_alpha=1.0)
            alphas = [round(a * za, 3) for a, za in zip(alphas, z_alphas)]
        if hasattr(self, "combo_slice_mode"):
            s_mode = self.combo_slice_mode.currentText().strip().lower()
            if s_mode != "none" and len(pos) == n and n > 0:
                quat = self._vp_scene.quat if self._vp_scene is not None else (1.0, 0.0, 0.0, 0.0)
                has_cell = bool(self._structure_cache.get("has_cell", False))
                mask = compute_slice_mask(
                    pos,
                    mode=s_mode,
                    depth_fraction=float(self.slider_slice_depth.value()) / 100.0,
                    quat=quat,
                    cell_vecs=self._structure_cache.get("cell") if has_cell else None,
                    origin=self._structure_cache.get("origin") if has_cell else None,
                )
                alphas = [a if keep else 0.0 for a, keep in zip(alphas, mask)]

        alphas_changed = self._structure_cache.get("alphas") != alphas
        if alphas_changed:
            self._structure_cache["alphas"] = alphas
            self._written_struct_version = -1

        if self._vp_scene is not None:
            self._vp_scene.selected_atoms = set(self._selected_atoms)
            self._vp_scene.selection_order = list(self._selection_order)
            self._vp_scene.atom_alphas = np.clip(np.asarray(alphas, dtype=np.float64), 0.0, 1.0)
            if alphas_changed:
                self._preview_seq += 1
                self._raw_preview_pil = None
                self.viewport.clear_blender_preview()
            if alphas_changed and len(self._vp_scene.bond_i) > 0:
                self.viewport.mark_geometry_dirty()
            else:
                self.viewport.mark_atoms_dirty()
            self.viewport.update()
            self.viewport._overlay.update()

        if sync_list:
            self._refresh_atom_list()
        self._update_measurement_label()
        self._refresh_atom_appearance_ui()
        if trigger_blender:
            self._request_blender_preview()

    def _select_all_atoms(self) -> None:
        if self._structure_cache is None:
            return
        n = len(self._structure_cache.get("symbols", []))
        self._selected_atoms = set(range(n))
        self._selection_order = list(range(n))
        self._sync_selection_and_alphas(trigger_blender=True)

    def _invert_selection(self) -> None:
        if self._structure_cache is None:
            return
        n = len(self._structure_cache.get("symbols", []))
        self._selected_atoms = set(range(n)) - self._selected_atoms
        self._selection_order = sorted(self._selected_atoms)
        self._sync_selection_and_alphas(trigger_blender=True)

    def _clear_selection(self) -> None:
        self._selected_atoms.clear()
        self._selection_order.clear()
        self._sync_selection_and_alphas(trigger_blender=True)

    def _apply_spotlight(self) -> None:
        if self._structure_cache is None:
            return
        syms = self._structure_cache.get("symbols", [])
        pos = self._structure_cache.get("positions", [])
        focal, alphas = compute_adsorbate_spotlight_alphas(syms, pos, focal_indices=self._selected_atoms or None)
        self._selected_atoms = set(focal)
        self._selection_order = sorted(focal)
        self._sync_selection_and_alphas(trigger_blender=True, alphas_override=alphas)
        self._flash_status(f"Spotlight applied ({len(focal)} focal atoms)")

    # ---- Atom Light Sources & Halo ----
    def _build_light_sources_list(self, style: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if self._structure_cache is None or not self._light_atom_indices:
            return []
        syms = self._structure_cache.get("symbols", [])
        sl_list = self._structure_cache.get("site_labels")
        st = style if style is not None else self._resolve_style_dict()
        power = round(self.slider_light_power.value() / 100.0, 3)
        halo = round(self.slider_light_halo.value() / 100.0, 3)
        style_map = {int(e["index"]): e for e in self._style_light_entries if "index" in e}
        out: list[dict[str, Any]] = []
        for idx in sorted(self._light_atom_indices):
            if 0 <= idx < len(syms):
                sl = str(sl_list[idx]) if (isinstance(sl_list, list) and idx < len(sl_list) and sl_list[idx]) else None
                col = self._light_custom_color or str((style_map.get(idx) or {}).get("color") or resolve_element_color(str(syms[idx]), st, sl))
                out.append({"index": int(idx), "color": col, "intensity": power, "halo": halo})
        return out

    def _refresh_light_source_ui(self) -> None:
        if self._structure_cache is not None and self._light_atom_indices:
            syms = self._structure_cache.get("symbols", [])
            labels = [atom_label(i, str(syms[i])) for i in sorted(self._light_atom_indices) if 0 <= i < len(syms)]
            self.lbl_light_sources.setText(f"Lights: {', '.join(labels)}" if labels else "Lights: None")
        else:
            self.lbl_light_sources.setText("Lights: None")
        self.btn_light_color.setText(
            f"Color: {self._light_custom_color}" if self._light_custom_color else "Color: Auto"
        )

    def _sync_light_sources(self, trigger_blender: bool = False, clear_preview: bool = True) -> None:
        lights = self._build_light_sources_list()
        if self._structure_cache is not None and self._structure_cache.get("light_sources", []) != lights:
            if lights:
                self._structure_cache["light_sources"] = lights
            else:
                self._structure_cache.pop("light_sources", None)
            self._written_struct_version = -1
        if self._vp_scene is not None:
            self._vp_scene.light_sources = list(lights)
            if clear_preview:
                self._preview_seq += 1
                self._raw_preview_pil = None
                self.viewport.clear_blender_preview()
            self.viewport.mark_geometry_dirty()
            self.viewport.update()
        self._refresh_light_source_ui()
        if trigger_blender:
            self._request_blender_preview()

    def _on_set_selected_as_light(self) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            self._flash_status("Select 1 or more atoms first to set as light source")
            return
        chosen = sorted(self._selected_atoms)[:16]
        truncated = len(self._selected_atoms) > 16
        self._light_atom_indices = set(chosen)
        self._selected_atoms.clear()
        self._selection_order.clear()
        self._sync_selection_and_alphas(trigger_blender=False)
        self._sync_light_sources(trigger_blender=True)
        self._record_history_snapshot()
        msg = f"Atom light source set on {len(self._light_atom_indices)} atom(s)"
        if truncated:
            msg += " (capped at 16 max emitters)"
        self._flash_status(msg)

    def _on_clear_light_sources(self) -> None:
        if not self._light_atom_indices:
            return
        self._light_atom_indices.clear()
        self._sync_light_sources(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status("Cleared atom light sources")

    def _on_pick_light_color(self) -> None:
        init_col = QColor(self._light_custom_color or "#3B82F6")
        col = QColorDialog.getColor(init_col, self, "Choose Atom Light Color")
        if col.isValid():
            self._light_custom_color = col.name().upper()
            self._sync_light_sources(trigger_blender=True)
            self._record_history_snapshot()

    def _on_reset_light_color(self) -> None:
        if not self._light_custom_color:
            return
        self._light_custom_color = ""
        self._sync_light_sources(trigger_blender=True)
        self._record_history_snapshot()

    # ---- Per-Atom Appearance Overrides (Style / Material / Color) ----
    def _refresh_atom_appearance_ui(self) -> None:
        if not hasattr(self, "combo_sel_atom_style"):
            return
        sel = sorted(self._selected_atoms)
        st_labels = {"": "Default", "vdw": "Van der Waals", "ball_stick": "Ball and Stick", "licorice": "Licorice"}
        mat_labels = {
            "": "Default",
            "studio": "Studio",
            "chalk": "Chalk",
            "flat": "Flat",
            "metallic": "Metallic",
            "glossy": "Glossy",
        }

        cur_st_lbl = "Default"
        cur_mat_lbl = "Default"
        cur_col_lbl = "Element Default"
        cur_col_ss = ""
        if sel:
            st_vals = {self._custom_atom_styles.get(i, "") for i in sel}
            if len(st_vals) == 1:
                cur_st_lbl = st_labels.get(next(iter(st_vals)), "Default")
            mat_vals = {self._custom_atom_materials.get(i, "") for i in sel}
            if len(mat_vals) == 1:
                cur_mat_lbl = mat_labels.get(next(iter(mat_vals)), "Default")
            col_vals = {self._custom_atom_colors.get(i, "") for i in sel}
            if len(col_vals) == 1:
                only_col = next(iter(col_vals))
                if only_col:
                    cur_col_lbl = only_col.upper()
                    cur_col_ss = f"border-left: 6px solid {cur_col_lbl};"

        for cb, txt in ((self.combo_sel_atom_style, cur_st_lbl), (self.combo_sel_atom_material, cur_mat_lbl)):
            cb.blockSignals(True)
            cb.setCurrentText(txt)
            cb.blockSignals(False)
        self.btn_sel_atom_color.setText(cur_col_lbl)
        self.btn_sel_atom_color.setStyleSheet(cur_col_ss)

        parts: list[str] = []
        if self._custom_atom_styles:
            parts.append(f"{len(self._custom_atom_styles)} style")
        if self._custom_atom_materials:
            parts.append(f"{len(self._custom_atom_materials)} material")
        if self._custom_atom_colors:
            parts.append(f"{len(self._custom_atom_colors)} color")
        if parts:
            self.lbl_atom_appearance.setText(f"Overrides: {', '.join(parts)}")
        else:
            self.lbl_atom_appearance.setText("Overrides: None (select atoms to customize)")

    def _on_sel_atom_style_changed(self, text: str) -> None:
        if self._restoring_history or self._structure_cache is None:
            return
        if not self._selected_atoms:
            self._flash_status("Select atoms first to apply per-atom Style")
            self._refresh_atom_appearance_ui()
            return
        norm = normalize_atom_style_name(text)
        for idx in self._selected_atoms:
            if norm:
                self._custom_atom_styles[int(idx)] = norm
            else:
                self._custom_atom_styles.pop(int(idx), None)
        self._refresh_atom_appearance_ui()
        self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
        self._flash_status(f"Updated atom style ({text}) for {len(self._selected_atoms)} atom(s)")

    def _on_sel_atom_material_changed(self, text: str) -> None:
        if self._restoring_history or self._structure_cache is None:
            return
        if not self._selected_atoms:
            self._flash_status("Select atoms first to apply per-atom Material")
            self._refresh_atom_appearance_ui()
            return
        mat_low = str(text or "").strip().lower()
        for idx in self._selected_atoms:
            if mat_low in ATOM_MATERIAL_PRESETS:
                self._custom_atom_materials[int(idx)] = mat_low
            else:
                self._custom_atom_materials.pop(int(idx), None)
        self._refresh_atom_appearance_ui()
        self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
        self._flash_status(f"Updated atom material ({text}) for {len(self._selected_atoms)} atom(s)")

    def _on_pick_sel_atom_color(self) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            self._flash_status("Select atoms first to pick a custom atom color")
            return
        first_idx = sorted(self._selected_atoms)[0]
        syms = self._structure_cache.get("symbols", [])
        sl_list = self._structure_cache.get("site_labels")
        sl = sl_list[first_idx] if isinstance(sl_list, list) and first_idx < len(sl_list) else None
        init_hex = self._custom_atom_colors.get(first_idx) or (
            resolve_element_color(syms[first_idx], self._resolve_style_dict(), sl or None)
            if first_idx < len(syms)
            else "#38BDF8"
        )
        col = QColorDialog.getColor(QColor(init_hex), self, "Choose Selected Atom(s) Color")
        if not col.isValid():
            return
        hx = col.name().upper()
        for idx in self._selected_atoms:
            self._custom_atom_colors[int(idx)] = hx
        self._refresh_atom_appearance_ui()
        self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
        self._flash_status(f"Set color {hx} for {len(self._selected_atoms)} atom(s)")

    def _on_reset_sel_atom_color(self) -> None:
        if not self._custom_atom_colors:
            return
        changed = False
        if self._selected_atoms:
            for idx in self._selected_atoms:
                if int(idx) in self._custom_atom_colors:
                    self._custom_atom_colors.pop(int(idx), None)
                    changed = True
        else:
            self._custom_atom_colors.clear()
            changed = True
        if changed:
            self._refresh_atom_appearance_ui()
            self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
            self._flash_status("Reset custom atom color override(s)")

    def _on_clear_atom_appearance(self) -> None:
        changed = False
        if self._selected_atoms:
            for idx in self._selected_atoms:
                k = int(idx)
                for d in (self._custom_atom_styles, self._custom_atom_materials, self._custom_atom_colors):
                    if k in d:
                        d.pop(k, None)
                        changed = True
        else:
            if self._custom_atom_styles or self._custom_atom_materials or self._custom_atom_colors:
                self._custom_atom_styles.clear()
                self._custom_atom_materials.clear()
                self._custom_atom_colors.clear()
                changed = True
        if changed:
            self._refresh_atom_appearance_ui()
            self._rebuild_viewport(reset_camera=False, trigger_preview=True, record_undo=True)
            self._flash_status("Cleared per-atom appearance overrides")

    def _on_light_power_changed(self, val: int) -> None:
        self.lbl_light_power.setText(f"{val / 100.0:.1f}×")
        self._sync_light_sources(trigger_blender=False, clear_preview=True)

    def _on_light_halo_changed(self, val: int) -> None:
        self.lbl_light_halo.setText(f"{val}%")
        if self._raw_preview_pil is not None and self._vp_scene is not None and not self.viewport.is_interacting:
            self._sync_light_sources(trigger_blender=False, clear_preview=False)
            comp = render_emitter_glow_underlay(
                self._raw_preview_pil.copy(),
                self._vp_scene,
                self._raw_preview_pil.width,
                self._raw_preview_pil.height,
            )
            self.viewport.set_blender_preview(comp)
        else:
            self._sync_light_sources(trigger_blender=False, clear_preview=True)

    def _on_light_slider_released(self) -> None:
        self._request_blender_preview()
        self._record_history_snapshot()

    # ---- Depth of Field (Bokeh) ----
    def _compute_dof_focus_point(self) -> list[float] | None:
        if self._structure_cache is None or not self._dof_focus_atoms:
            return None
        pos = self._structure_cache.get("positions", [])
        pts = [pos[i] for i in sorted(self._dof_focus_atoms) if 0 <= i < len(pos)]
        if not pts:
            return None
        mean_pt = np.mean(np.asarray(pts, dtype=np.float64), axis=0)
        return [float(mean_pt[0]), float(mean_pt[1]), float(mean_pt[2])]

    def _current_dof_aperture(self) -> float:
        return round(0.0012 * float(self.slider_dof_blur.value()), 5)

    def _sync_dof_state(
        self,
        trigger_blender: bool = False,
        clear_preview: bool = True,
        redraw: bool = True,
    ) -> None:
        fp = self._compute_dof_focus_point()
        if self._vp_scene is not None and fp is not None:
            _, _, back = quat_to_axes(self._vp_scene.quat)
            offset = float(np.dot(np.asarray(fp, dtype=np.float64) - self._vp_scene.target, back))
            slider_val = max(-300, min(300, int(round(offset * 10.0))))
            self.slider_dof_focus.blockSignals(True)
            self.slider_dof_focus.setValue(slider_val)
            self.slider_dof_focus.blockSignals(False)
        else:
            offset = self.slider_dof_focus.value() / 10.0

        self.lbl_dof_focus.setText(f"{offset:+.1f} Å")
        if self._structure_cache is not None and self._dof_focus_atoms:
            syms = self._structure_cache.get("symbols", [])
            labels = [atom_label(i, str(syms[i])) for i in sorted(self._dof_focus_atoms) if 0 <= i < len(syms)]
            self.lbl_dof_target.setText(f"Focus: {', '.join(labels)} ({offset:+.1f} Å)")
        elif abs(offset) < 0.05:
            self.lbl_dof_target.setText("Focus Plane: Center (0.0 Å)")
        else:
            self.lbl_dof_target.setText(f"Focus Plane: {offset:+.1f} Å")

        enabled = bool(self.chk_dof.isChecked())
        aperture = self._current_dof_aperture()
        if self._structure_cache is not None:
            if enabled:
                dof_dict: dict[str, Any] = {
                    "enabled": True,
                    "focus_offset": round(offset, 3),
                    "aperture": aperture,
                }
                if fp is not None:
                    dof_dict["focus_point"] = [round(v, 5) for v in fp]
                if self._structure_cache.get("dof") != dof_dict:
                    self._structure_cache["dof"] = dof_dict
                    self._written_struct_version = -1
            elif "dof" in self._structure_cache:
                self._structure_cache.pop("dof", None)
                self._written_struct_version = -1

        if self._vp_scene is not None:
            self._vp_scene.dof_enabled = enabled
            self._vp_scene.dof_focus_offset = float(offset)
            self._vp_scene.dof_aperture = float(aperture)
            if clear_preview:
                self.viewport.clear_blender_preview()
            if redraw:
                self.viewport.update()

        if trigger_blender:
            self._request_blender_preview()

    def _on_dof_toggled(self, _checked: bool) -> None:
        self._sync_dof_state(trigger_blender=True)
        self._record_history_snapshot()

    def _on_dof_focus_selected(self) -> None:
        if self._structure_cache is None or not self._selected_atoms:
            self._flash_status("Select 1 or more atoms first to lock Bokeh focus")
            return
        self._dof_focus_atoms = set(self._selected_atoms)
        self._selected_atoms.clear()
        self._selection_order.clear()
        self._sync_selection_and_alphas(trigger_blender=False)
        if not self.chk_dof.isChecked():
            self.chk_dof.blockSignals(True)
            self.chk_dof.setChecked(True)
            self.chk_dof.blockSignals(False)
        self._sync_dof_state(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status(f"Bokeh focus locked on {len(self._dof_focus_atoms)} atom(s)")

    def _on_dof_focus_reset(self) -> None:
        self._dof_focus_atoms.clear()
        self.slider_dof_focus.blockSignals(True)
        self.slider_dof_focus.setValue(0)
        self.slider_dof_focus.blockSignals(False)
        self._sync_dof_state(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status("Bokeh focus reset to structure center")

    def _on_dof_focus_slider_changed(self, _val: int) -> None:
        self._dof_focus_atoms.clear()
        self._sync_dof_state(trigger_blender=False)

    def _on_dof_blur_slider_changed(self, val: int) -> None:
        self.lbl_dof_blur.setText(f"{val}%")
        self._sync_dof_state(trigger_blender=False)

    def _on_dof_slider_released(self) -> None:
        self._request_blender_preview()
        self._record_history_snapshot()

    # ---- Trajectory Stepping ----
    def _step_frame(self, delta: int) -> None:
        if not self._trajectory_frames:
            return
        idx = max(0, min(len(self._trajectory_frames) - 1, self._trajectory_index + delta))
        if idx != self._trajectory_index:
            self.slider_frame.setValue(idx)
            self._request_blender_preview()

    def _toggle_traj_play(self, playing: bool) -> None:
        if not hasattr(self, "_traj_play_timer"):
            return
        if playing and len(self._trajectory_frames) > 1:
            self.btn_play_traj.setText("Pause")
            self._traj_play_timer.start()
        else:
            self._traj_play_timer.stop()
            self.btn_play_traj.setText("Play")
            if self.btn_play_traj.isChecked():
                self.btn_play_traj.blockSignals(True)
                self.btn_play_traj.setChecked(False)
                self.btn_play_traj.blockSignals(False)
            if self._trajectory_frames:
                self._request_blender_preview()

    def _stop_traj_play(self) -> None:
        if hasattr(self, "_traj_play_timer"):
            self._traj_play_timer.stop()
        if hasattr(self, "btn_play_traj"):
            self.btn_play_traj.blockSignals(True)
            self.btn_play_traj.setChecked(False)
            self.btn_play_traj.setText("Play")
            self.btn_play_traj.blockSignals(False)

    def _advance_traj_play(self) -> None:
        if len(self._trajectory_frames) <= 1:
            self._stop_traj_play()
            return
        nxt = (self._trajectory_index + 1) % len(self._trajectory_frames)
        self.slider_frame.setValue(nxt)

    def _on_frame_slider_changed(self, idx: int) -> None:
        if not (0 <= idx < len(self._trajectory_frames)):
            return
        self._trajectory_index = idx
        self._structure_cache = dict(self._trajectory_frames[idx])
        n = len(self._structure_cache.get("symbols", []))
        self._selected_atoms = {i for i in self._selected_atoms if 0 <= i < n}
        self._selection_order = [i for i in self._selection_order if i in self._selected_atoms]
        self._light_atom_indices = {i for i in self._light_atom_indices if 0 <= i < n}
        self._dof_focus_atoms = {i for i in self._dof_focus_atoms if 0 <= i < n}
        self._structure_version += 1
        self._written_struct_version = -1
        self.lbl_frame.setText(f"Frame {idx + 1}/{len(self._trajectory_frames)}")
        self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
        self._sync_selection_and_alphas(trigger_blender=False, sync_list=False)

    def _build_preview_cache_keys(
        self,
        *,
        base_style_path: Path,
        style_mtime: float,
        r_scale: float,
        b_mode: str,
        b_col: str,
        show_cell: bool,
        dark_cell: bool,
        crop_z: str | None,
        fin_key: str,
    ) -> tuple[str, str]:
        """Build matching (geom_key, scene_key) cache identifiers for warm preview/final reuse."""
        sc = self._structure_cache or {}
        geom_lights = [
            {"index": lc.get("index"), "color": lc.get("color"), "intensity": lc.get("intensity")}
            for lc in sc.get("light_sources", [])
        ]
        pal_val = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        cmap_val = self.combo_z_colormap.currentText().strip().lower() if hasattr(self, "combo_z_colormap") else "none"
        poly_alpha_val = int(self.slider_poly_alpha.value()) if hasattr(self, "slider_poly_alpha") else 36
        vec_mode_val = self.combo_vectors.currentText().strip().lower() if hasattr(self, "combo_vectors") else "none"
        vec_scale_val = int(self.slider_vector_scale.value()) if hasattr(self, "slider_vector_scale") else 100
        geom_payload = [
            self._structure_version,
            str(base_style_path),
            style_mtime,
            sorted(self._custom_element_colors.items()),
            sorted(self._custom_atom_colors.items()),
            sorted(self._custom_atom_materials.items()),
            sorted(self._custom_atom_styles.items()),
            self.combo_atom_style.currentText(),
            pal_val,
            cmap_val,
            poly_alpha_val,
            vec_mode_val,
            vec_scale_val,
            b_mode,
            b_col,
            round(r_scale, 4),
            bool(show_cell),
            dark_cell,
            crop_z,
            [round(float(a), 3) for a in sc.get("alphas", [])],
            list(sc.get("dashed_bonds", [])),
            len(sc.get("polyhedra", [])),
            bool(sc.get("show_cell_vectors", False)),
            geom_lights,
            json.dumps(self._ai_style_overrides, sort_keys=True),
            (
                round(float(self._key_light_azimuth), 2) if self._key_light_azimuth is not None else None,
                round(float(self._key_light_elevation), 2) if self._key_light_elevation is not None else None,
            ),
        ]
        geom_key = json.dumps(geom_payload)
        scene_key = json.dumps(geom_payload + [fin_key])
        return geom_key, scene_key

    # ---- Fast Low-Spec Auto Blender Preview ----
    def _request_blender_preview(self, *, stage_two: bool = False) -> None:
        if getattr(self, "_closing", False) or not self.chk_auto_preview.isChecked():
            return
        if self._structure_cache is None or self._vp_scene is None:
            return
        tmp_root = Path(self._preview_tmp_dir.name)
        if not tmp_root.is_dir():
            return
        blender_raw = self.entry_blender.text().strip()
        if not blender_raw:
            if self._blender_probe_failed:
                return
            try:
                blender_raw = str(find_blender_executable())
                self._blender_probe_failed = False
                self.entry_blender.setText(blender_raw)
            except FileNotFoundError:
                self._blender_probe_failed = True
                return
        blender_path = Path(blender_raw).expanduser()
        if not blender_path.is_file():
            return

        self._preview_seq += 1
        seq = self._preview_seq
        slot = seq % 4
        struct_json = tmp_root / f"preview_structure_v{self._structure_version}.json"
        if self._written_struct_version != self._structure_version or not struct_json.is_file():
            struct_tmp = tmp_root / f".tmp_struct_v{self._structure_version}.json"
            struct_tmp.write_text(json.dumps(self._structure_cache, separators=(",", ":")), encoding="utf-8")
            os.replace(struct_tmp, struct_json)
            self._written_struct_version = self._structure_version
            # Keep at most 4 recent immutable structure snapshots so in-flight reads stay safe
            old_structs = sorted(
                (p for p in tmp_root.glob("preview_structure_v*.json") if p != struct_json),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for stale in old_structs[3:]:
                try:
                    stale.unlink()
                except Exception:
                    pass

        style_name = self.combo_style.currentText().strip() or "default"
        style_path = resolve_style_path(style_name)
        style_mtime = style_path.stat().st_mtime if style_path.is_file() else 0.0
        eff_style_path = style_path
        fin_key = self.combo_texture.currentText().strip().lower()
        dark_cell = self._is_dark_backdrop()
        is_vdw = self._is_vdw_atom_style()
        pal_val = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        poly_a_mod = hasattr(self, "slider_poly_alpha") and (self.slider_poly_alpha.value() != 36 or self.chk_polyhedra.isChecked())
        cell_override = bool(self._explicit_style_active and self.chk_show_cell.isChecked())
        key_light_mod = self._key_light_azimuth is not None and self._key_light_elevation is not None
        if self._custom_element_colors or self._ai_style_overrides or fin_key != "studio" or dark_cell or is_vdw or pal_val != "jmol" or poly_a_mod or cell_override or key_light_mod:
            eff_style_path = tmp_root / f"preview_style_{slot}.json"
            st_tmp = tmp_root / f".tmp_style_{slot}.json"
            st_tmp.write_text(
                json.dumps(self._resolve_style_dict(for_dark_bg=dark_cell), separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(st_tmp, eff_style_path)

        n_atoms = len(self._structure_cache.get("symbols", []))
        use_draft_stage = (n_atoms > 300) and (not stage_two)
        self._preview_stage_two_pending = use_draft_stage
        max_side = 320 if use_draft_stage else 640
        prev_w, prev_h = compute_preview_resolution(self._res_w, self._res_h, max_side=max_side)
        if use_draft_stage:
            prev_samples = min(2, max(1, int(self.spin_samples.value())))
        else:
            prev_samples = (
                min(16, max(4, int(self.spin_samples.value())))
                if self._vp_scene.dof_enabled
                else min(8, max(4, int(self.spin_samples.value())))
            )
        view_arg: str | dict[str, Any] = self._vp_scene.to_view_dict(prev_w, prev_h)
        r_scale, b_mode, b_col = self._effective_bonds_and_scale()
        crop_z = "auto" if self._crop_z_mode == "auto" else (self._crop_z_custom if self._crop_z_mode == "custom" else None)

        geom_key, scene_key = self._build_preview_cache_keys(
            base_style_path=style_path,
            style_mtime=style_mtime,
            r_scale=r_scale,
            b_mode=b_mode,
            b_col=b_col,
            show_cell=bool(self.chk_show_cell.isChecked()),
            dark_cell=dark_cell,
            crop_z=crop_z,
            fin_key=fin_key,
        )

        out_png = tmp_root / f"preview_{slot}.png"
        if not self._busy:
            self.lbl_status.setText(
                "Rendering fast draft Blender preview..." if use_draft_stage else "Rendering fast Blender preview..."
            )
        self._preview_worker.request(
            {
                "action": "render",
                "seq": seq,
                "draft_fast": bool(use_draft_stage),
                "blender_exe": str(blender_path),
                "geom_key": geom_key,
                "scene_key": scene_key,
                "structure": str(struct_json),
                "style": str(eff_style_path),
                "crop_z": crop_z,
                "resolution": [prev_w, prev_h],
                "samples": prev_samples,
                "bonds": None if b_mode == "style" else b_mode,
                "bond_color": None if b_col == "style" else b_col,
                "radius_scale": float(r_scale),
                "no_cell": not bool(self.chk_show_cell.isChecked()),
                "fit_view": False,
                "view": view_arg,
                "out": str(out_png),
            }
        )

    def _on_preview_status(self, seq: int, msg: str) -> None:
        if seq == self._preview_seq and not self._busy:
            self.lbl_status.setText(msg)

    def _on_preview_done(self, seq: int, out_png_str: str) -> None:
        if seq != self._preview_seq or self.viewport.is_interacting or not self.chk_auto_preview.isChecked():
            return
        png_path = Path(out_png_str)
        if not png_path.is_file():
            return
        try:
            from PIL import Image

            raw_img = Image.open(png_path).convert("RGBA")
            self._raw_preview_pil = raw_img
            pil_img = raw_img
            if self._vp_scene is not None and self._vp_scene.light_sources:
                pil_img = render_emitter_glow_underlay(raw_img.copy(), self._vp_scene, raw_img.width, raw_img.height)
            self.viewport.set_blender_preview(pil_img)
            if self._preview_stage_two_pending:
                self._preview_stage_two_pending = False
                if not self._busy:
                    self.lbl_status.setText("Draft preview ready — refining crisp settle pass...")
                self._request_blender_preview(stage_two=True)
            elif not self._busy:
                self.lbl_status.setText("Blender preview ready (drag for 60fps GL 3D)")
        except Exception as exc:
            self._append_log(f"Preview decode warning: {exc}")

    def _on_preview_err(self, seq: int, msg: str) -> None:
        if seq == self._preview_seq:
            self._append_log(f"Preview error: {msg}")
            if not self._busy:
                self.lbl_status.setText("GL 3D active (Blender preview failed)")

    # ---- High-Res Render, Panel, Batch, Blender ----
    def _collect_config(self) -> GuiRenderConfig:
        r_scale, b_mode, b_col = self._effective_bonds_and_scale()
        rep = (int(self.spin_rep_x.value()), int(self.spin_rep_y.value()), int(self.spin_rep_z.value()))
        if self._structure_cache is not None and not self._structure_cache.get("has_cell", False):
            rep = (1, 1, 1)
        return GuiRenderConfig(
            input_path=extract_input_path(self.entry_input.text()),
            output_path=self.entry_output.text().strip(),
            style=self.combo_style.currentText().strip() or "default",
            view_mode="file" if self._view_file_value else "preset",
            view_preset=self._view_preset_value,
            view_file=self._view_file_value,
            fit_view=False,
            type_map=self.entry_type_map.text().strip() if hasattr(self, "entry_type_map") else "",
            replicate=rep,
            wrap=bool(self.chk_wrap.isChecked()),
            crop_z_mode=self._crop_z_mode,
            crop_z_custom=self.entry_crop_z.text().strip() or "2.0,4.0",
            bonds=b_mode,
            bond_color=b_col,
            radius_scale=r_scale,
            show_cell=bool(self.chk_show_cell.isChecked()),
            resolution=(self._res_w, self._res_h),
            samples=int(self.spin_samples.value()),
            blender_exe=self.entry_blender.text().strip(),
        )

    def _effective_cfg_for_cli(self, cfg: GuiRenderConfig) -> GuiRenderConfig:
        eff_input = cfg.input_path
        eff_rep = cfg.replicate
        eff_style = cfg.style
        fin_key = self.combo_texture.currentText().strip().lower()
        save_dark_cell = self.save_bg_mode == "dark" or (self.save_bg_mode == "image" and self._is_dark_backdrop())
        pal_val = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        poly_a_mod = hasattr(self, "slider_poly_alpha") and (self.slider_poly_alpha.value() != 36 or self.chk_polyhedra.isChecked())
        cell_override = bool(self._explicit_style_active and self.chk_show_cell.isChecked())
        key_light_mod = self._key_light_azimuth is not None and self._key_light_elevation is not None
        if self._custom_element_colors or self._ai_style_overrides or self._annotations or fin_key != "studio" or save_dark_cell or self._is_vdw_atom_style() or pal_val != "jmol" or poly_a_mod or cell_override or key_light_mod:
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="atomic_qt_style_", suffix=".json")
            os.close(tmp_fd)
            sp = Path(tmp_name)
            sp.write_text(json.dumps(self._resolve_style_dict(for_dark_bg=save_dark_cell), indent=2), encoding="utf-8")
            self._temp_view_files.append(sp)
            eff_style = str(sp)

        if self._structure_cache is not None:
            tmp_sfd, tmp_sname = tempfile.mkstemp(prefix="atomic_qt_struct_", suffix=".json")
            os.close(tmp_sfd)
            spath = Path(tmp_sname)
            spath.write_text(json.dumps(self._structure_cache), encoding="utf-8")
            self._temp_view_files.append(spath)
            eff_input = str(spath)
            eff_rep = (1, 1, 1)

        if self._vp_scene is not None:
            vd = self._vp_scene.to_view_dict(cfg.resolution[0], cfg.resolution[1])
            tmp_vfd, tmp_vname = tempfile.mkstemp(prefix="atomic_qt_view_", suffix=".json")
            os.close(tmp_vfd)
            vp_path = Path(tmp_vname)
            vp_path.write_text(json.dumps(vd, indent=2), encoding="utf-8")
            self._temp_view_files.append(vp_path)
            v_mode, v_file = "file", str(vp_path)
        else:
            v_mode, v_file = cfg.view_mode, cfg.view_file

        return GuiRenderConfig(
            input_path=eff_input,
            output_path=cfg.output_path,
            style=eff_style,
            view_mode=v_mode,
            view_preset=cfg.view_preset,
            view_file=v_file,
            fit_view=False,
            type_map=cfg.type_map,
            replicate=eff_rep,
            wrap=cfg.wrap,
            crop_z_mode=cfg.crop_z_mode,
            crop_z_custom=cfg.crop_z_custom,
            bonds=cfg.bonds,
            bond_color=cfg.bond_color,
            radius_scale=cfg.radius_scale,
            show_cell=cfg.show_cell,
            resolution=cfg.resolution,
            samples=cfg.samples,
            blender_exe=cfg.blender_exe,
            save_blend=cfg.save_blend,
        )

    def _popen_cli(self, cli_args: list[str]) -> subprocess.Popen[str]:
        cmd = [sys.executable, "-m", "atmos_studio.cli", *cli_args]
        kwargs: dict[str, Any] = {
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "text": True,
            "bufsize": 1,
        }
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            kwargs["creationflags"] = flags
        return subprocess.Popen(cmd, **kwargs)

    def _set_busy(self, busy: bool, status_text: str) -> None:
        self._busy = busy
        self.btn_render.setEnabled(not busy)
        if hasattr(self, "btn_render_menu"):
            self.btn_render_menu.setEnabled(not busy)
        for act_attr in ("_act_render_png", "_act_render_panel", "_act_render_batch", "_act_open_blender"):
            act_obj = getattr(self, act_attr, None)
            if act_obj is not None:
                act_obj.setEnabled(not busy)
        if busy:
            self._toast_timer.stop()
            self.lbl_status.setText(status_text)
            self.render_progress.setRange(0, 0)
            self.render_progress.show()
            self.btn_cancel_render.show()
            if hasattr(self, "status_toast"):
                self.status_toast.show()
                self._reposition_canvas_overlays()
        else:
            self.render_progress.hide()
            self.btn_cancel_render.hide()
            if status_text.strip():
                self._flash_status(status_text, 2600)
            elif hasattr(self, "status_toast"):
                self.status_toast.hide()

    def _on_cancel_render(self) -> None:
        self._render_cancelled = True
        proc = self._active_render_proc
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass
        if hasattr(self._preview_worker, "cancel_active"):
            try:
                self._preview_worker.cancel_active()
            except Exception:
                pass
        self._append_log("Render cancelled by user.")
        self.lbl_status.setText("Cancelling render...")

    def _ensure_blender_ready(self) -> str | None:
        raw = self.entry_blender.text().strip()
        if raw and Path(raw).expanduser().is_file():
            return str(Path(raw).expanduser())
        try:
            exe = str(find_blender_executable())
            self.entry_blender.setText(exe)
            return exe
        except FileNotFoundError:
            QMessageBox.warning(
                self,
                "Blender Not Found",
                "Could not locate Blender executable. Set the Blender path in the Render tab first.",
            )
            return None

    def _on_render(self) -> None:
        blender_ready_exe = self._ensure_blender_ready()
        if self._busy or blender_ready_exe is None:
            return
        try:
            cfg = self._collect_config()
            in_path = validate_gui_config(cfg)
            cli_cfg = self._effective_cfg_for_cli(cfg)
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Configuration", str(exc))
            return

        out_png = Path(cfg.output_path).expanduser() if cfg.output_path.strip() else in_path.with_suffix(".png")
        self.entry_output.setText(str(out_png))
        args = build_render_cli_args(cli_cfg, out_png=out_png)
        if "--raw-rgba" not in args:
            args.append("--raw-rgba")
        snap_vp = None
        if self._vp_scene is not None:
            snap_vp = copy.copy(self._vp_scene)
            snap_vp.quat = tuple(self._vp_scene.quat)
            snap_vp.target = self._vp_scene.target.copy()
            snap_vp.axes_pos = tuple(self._vp_scene.axes_pos)
            snap_vp.legend_pos = tuple(self._vp_scene.legend_pos)
            snap_vp.light_sources = [dict(lc) for lc in self._vp_scene.light_sources]
            snap_vp.selected_atoms = set(self._vp_scene.selected_atoms)
            snap_vp.selection_order = list(self._vp_scene.selection_order)
            snap_vp.annotations = copy.deepcopy(self._vp_scene.annotations)
        self._last_highres_render = None
        self._render_snap = {
            "vp": snap_vp,
            "res_w": int(self._res_w),
            "res_h": int(self._res_h),
            "dpi": int(self._target_dpi),
            "save_bg": self.save_bg_mode,
            "custom_save_bg_image": self._custom_save_bg_pil if self._custom_save_bg_pil is not None else self._custom_bg_pil,
            "dark_backdrop": self._is_dark_backdrop(),
            "scale_bar": bool(self.chk_scale_bar.isChecked()),
            "show_axes": bool(self.chk_show_axes.isChecked()),
            "labels": bool(self.chk_labels.isChecked()),
            "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            "sel_outline": bool(self._selected_atoms and self.chk_selection_outline.isChecked()),
        }
        self._task_start = time.monotonic()
        self._render_cancelled = False
        self._set_busy(True, "Running High-Res Cycles render...")
        self._append_log(f"$ atmos {' '.join(args)}")

        use_warm = (
            isinstance(self._preview_worker, BlenderPreviewWorker)
            and hasattr(self._preview_worker, "render_final")
            and not cli_cfg.save_blend
            and Path(cli_cfg.input_path).suffix.lower() == ".json"
            and tuple(cli_cfg.replicate) == (1, 1, 1)
        )
        warm_payload: dict[str, Any] | None = None
        if use_warm:
            try:
                style_arg = str(resolve_style_path(cli_cfg.style))
                base_style_path = resolve_style_path(cfg.style)
                base_style_mtime = base_style_path.stat().st_mtime if base_style_path.is_file() else 0.0
                fin_key = self.combo_texture.currentText().strip().lower()
                view_arg = cli_cfg.view_file if cli_cfg.view_mode == "file" else cli_cfg.view_preset
                crop_z_val = (
                    "auto"
                    if cli_cfg.crop_z_mode == "auto"
                    else (cli_cfg.crop_z_custom if cli_cfg.crop_z_mode == "custom" else None)
                )
                geom_key, scene_key = self._build_preview_cache_keys(
                    base_style_path=base_style_path,
                    style_mtime=base_style_mtime,
                    r_scale=float(cli_cfg.radius_scale),
                    b_mode=cli_cfg.bonds,
                    b_col=cli_cfg.bond_color,
                    show_cell=bool(cli_cfg.show_cell),
                    dark_cell=(self.save_bg_mode == "dark"),
                    crop_z=crop_z_val,
                    fin_key=fin_key,
                )
                self._preview_seq += 1
                warm_payload = {
                    "action": "render",
                    "mode": "final",
                    "seq": self._preview_seq,
                    "blender_exe": blender_ready_exe,
                    "geom_key": geom_key,
                    "scene_key": scene_key,
                    "structure": str(Path(cli_cfg.input_path).resolve()),
                    "style": style_arg,
                    "crop_z": crop_z_val,
                    "resolution": [int(cli_cfg.resolution[0]), int(cli_cfg.resolution[1])],
                    "samples": int(cli_cfg.samples),
                    "bonds": None if cli_cfg.bonds == "style" else cli_cfg.bonds,
                    "bond_color": None if cli_cfg.bond_color == "style" else cli_cfg.bond_color,
                    "radius_scale": float(cli_cfg.radius_scale),
                    "no_cell": not bool(cli_cfg.show_cell),
                    "fit_view": bool(cli_cfg.fit_view),
                    "view": view_arg,
                    "out": str(out_png.resolve()),
                }
            except Exception:
                warm_payload = None

        def worker() -> None:
            if warm_payload is not None:
                rc = self._preview_worker.render_final(
                    warm_payload,
                    on_log=lambda line: self._bridge.render_log.emit(line),
                )
                self._bridge.render_done.emit("render", int(rc), str(out_png))
                return
            proc = self._popen_cli(args)
            self._active_render_proc = proc
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    self._bridge.render_log.emit(raw_line.rstrip())
                rc = proc.wait()
            finally:
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                if self._active_render_proc is proc:
                    self._active_render_proc = None
            self._bridge.render_done.emit("render", int(rc), str(out_png))

        threading.Thread(target=worker, daemon=True).start()

    def _composite_and_save_highres(self, raw_img: Any, target_path: Path, rs: dict[str, Any]) -> None:
        """Composite High-Res PNG overlays, save to disk, and display clean unbaked preview."""
        rvp = rs.get("vp", self._vp_scene)
        r_w = int(rs.get("res_w", self._res_w))
        r_h = int(rs.get("res_h", self._res_h))
        r_dpi = int(rs.get("dpi", self._target_dpi))
        save_bg = str(rs.get("save_bg", self.save_bg_mode))
        overlay_dark = (
            (save_bg == "dark")
            if save_bg in ("dark", "white")
            else bool(rs.get("dark_backdrop", self._is_dark_backdrop()))
        )

        preview_base = raw_img.copy()
        if rvp is not None and rvp.light_sources:
            preview_base = render_emitter_glow_underlay(preview_base, rvp, preview_base.width, preview_base.height)

        out_img = preview_base.copy()
        if rs.get("scale_bar", self.chk_scale_bar.isChecked()) and rvp is not None:
            render_scale_bar_overlay(out_img, rvp.ortho_scale, r_w, r_h, dark_backdrop=overlay_dark)
        if rs.get("show_axes", self.chk_show_axes.isChecked()):
            q = rvp.quat if rvp is not None else (1.0, 0.0, 0.0, 0.0)
            cv = rvp.cell_vecs if (rvp is not None and rvp.has_cell) else None
            ax_pos = tuple(rvp.axes_pos) if rvp is not None else (0.12, 0.86)
            render_reference_axes_overlay(
                out_img,
                q,
                axes_pos=ax_pos,
                show_labels=True,
                dark_backdrop=overlay_dark,
                cell_vecs=cv,
                show_disc=False,
            )
        draw_lbls = bool(rs.get("labels", self.chk_labels.isChecked()))
        draw_sel = bool(rs.get("sel_outline", self._selected_atoms and self.chk_selection_outline.isChecked()))
        if rvp is not None and (draw_lbls or draw_sel):
            render_atom_labels_and_selection_overlay(
                out_img,
                rvp,
                r_w,
                r_h,
                draw_labels=draw_lbls,
                draw_selection=draw_sel,
            )
        if rvp is not None and getattr(rvp, "annotations", None):
            render_annotations_overlay(
                out_img,
                rvp,
                r_w,
                r_h,
                dark_backdrop=overlay_dark,
            )
        if rvp is not None and bool(rs.get("show_legend", False)):
            render_legend_overlay(
                out_img,
                rvp,
                r_w,
                r_h,
                dark_backdrop=overlay_dark,
                legend_pos=getattr(rvp, "legend_pos", (0.03, 0.03)),
            )
        final_img = composite_export_background(
            out_img,
            save_bg,
            custom_bg_image=rs.get("custom_save_bg_image"),
        )
        final_img.save(target_path, format="PNG", dpi=(r_dpi, r_dpi))
        self.viewport.set_blender_preview(preview_base, baked_overlays=False)
        self._last_highres_render = {
            "raw_img": raw_img,
            "final_img": final_img,
            "target_path": target_path,
            "snap": dict(rs),
        }

    def _on_render_done(self, mode: str, rc: int, target_str: str) -> None:
        elapsed = time.monotonic() - self._task_start
        target_path = Path(target_str)
        if self._render_cancelled and rc != 0:
            self._set_busy(False, f"Cancelled after {elapsed:.1f}s")
            return
        if rc != 0:
            self._set_busy(False, f"Render failed (exit {rc}) after {elapsed:.1f}s")
            QMessageBox.critical(self, "Render Failed", f"Blender CLI exited with status {rc}. Open Log for details.")
            return
        if mode == "render":
            self._preview_seq += 1
            rs = dict(self._render_snap or {})
            r_w = int(rs.get("res_w", self._res_w))
            r_h = int(rs.get("res_h", self._res_h))
            r_dpi = int(rs.get("dpi", self._target_dpi))
            composed_ok = False
            if target_path.is_file():
                try:
                    from PIL import Image

                    raw_img = Image.open(target_path).convert("RGBA")
                    self._composite_and_save_highres(raw_img, target_path, rs)
                    composed_ok = True
                except Exception as exc:
                    self._append_log(f"Post-process warning: {exc}")
                    self._flash_status(f"Post-process warning: {exc}", 3600)
                finally:
                    self._render_snap = None
            self._set_busy(False, f"Rendered {target_path.name} in {elapsed:.1f}s ({r_dpi} DPI)")
            if composed_ok and hasattr(self, "review_strip") and target_path.is_file():
                self.lbl_review_info.setText(
                    f'<span style="color:#8B98A5;">Saved </span>'
                    f'<span style="color:#EEF3F7; font-weight:600;">{html.escape(target_path.name)}</span>'
                    f'<span style="color:#8B98A5;"> &nbsp;·&nbsp; {r_w}×{r_h} &nbsp;·&nbsp; {r_dpi} DPI</span>'
                )
                self._review_active = True
                self._sync_bottom_pills()
        elif mode == "open_blender":
            self._set_busy(False, f"Opening {target_path.name} in Blender...")
            subprocess.Popen([self._pending_blender_exe, str(target_path)])

    def _on_render_top_side_panel(self) -> None:
        if self._busy or self._ensure_blender_ready() is None:
            return
        try:
            cfg = self._collect_config()
            in_path = validate_gui_config(cfg)
            cli_cfg = self._effective_cfg_for_cli(cfg)
        except Exception as exc:
            QMessageBox.critical(self, "Invalid Configuration", str(exc))
            return

        base_out = Path(cfg.output_path).expanduser() if cfg.output_path.strip() else in_path.with_suffix(".png")
        panel_png = base_out.with_name(f"{base_out.stem}_panel.png")
        save_bg = self.save_bg_mode
        panel_custom_bg = self._custom_save_bg_pil if self._custom_save_bg_pil is not None else self._custom_bg_pil
        dark_bg = (
            bool(getattr(self.viewport, "_custom_bg_is_dark", True))
            if save_bg == "image"
            else (save_bg != "white")
        )
        transparent_panel = save_bg in ("transparent", "image")
        panel_struct = dict(self._structure_cache) if self._structure_cache is not None else None
        panel_style = self._resolve_style_dict(for_dark_bg=dark_bg) if panel_struct else None
        panel_crop_z = self._parse_crop_z_tuple()
        panel_scale_bar = bool(self.chk_scale_bar.isChecked())
        panel_show_axes = bool(self.chk_show_axes.isChecked())
        panel_labels = bool(self.chk_labels.isChecked())
        panel_show_legend = bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False
        panel_axes_pos = tuple(self._vp_scene.axes_pos) if self._vp_scene is not None else (0.12, 0.86)
        panel_dpi = int(self._target_dpi)
        panel_blender_exe = str(self._ensure_blender_ready() or "")
        panel_geom_key = panel_scene_key = panel_style_arg = ""
        use_warm_panel = (
            isinstance(self._preview_worker, BlenderPreviewWorker)
            and hasattr(self._preview_worker, "render_final")
            and panel_struct is not None
            and bool(panel_blender_exe)
        )
        if use_warm_panel:
            try:
                base_style_path = resolve_style_path(cfg.style)
                base_style_mtime = base_style_path.stat().st_mtime if base_style_path.is_file() else 0.0
                fin_key = self.combo_texture.currentText().strip().lower()
                crop_z_val = (
                    "auto"
                    if cli_cfg.crop_z_mode == "auto"
                    else (cli_cfg.crop_z_custom if cli_cfg.crop_z_mode == "custom" else None)
                )
                panel_geom_key, panel_scene_key = self._build_preview_cache_keys(
                    base_style_path=base_style_path,
                    style_mtime=base_style_mtime,
                    r_scale=float(cli_cfg.radius_scale),
                    b_mode=cli_cfg.bonds,
                    b_col=cli_cfg.bond_color,
                    show_cell=bool(cli_cfg.show_cell),
                    dark_cell=(save_bg == "dark"),
                    crop_z=crop_z_val,
                    fin_key=fin_key,
                )
                panel_style_arg = str(resolve_style_path(cli_cfg.style))
            except Exception:
                use_warm_panel = False

        self._task_start = time.monotonic()
        self._render_cancelled = False
        self._set_busy(True, "Rendering Top + Side panel...")

        def worker() -> None:
            from PIL import Image

            with tempfile.TemporaryDirectory(prefix="atomic_qt_panel_") as tmp_dir:
                tmp_p = Path(tmp_dir)
                top_png, side_png = tmp_p / "top.png", tmp_p / "side.png"
                warm_struct_path = tmp_p / "panel_struct.json"
                if use_warm_panel and panel_struct is not None:
                    warm_struct_path.write_text(json.dumps(panel_struct, separators=(",", ":")), encoding="utf-8")
                crop_z_val = (
                    "auto"
                    if cli_cfg.crop_z_mode == "auto"
                    else (cli_cfg.crop_z_custom if cli_cfg.crop_z_mode == "custom" else None)
                )
                for preset, out_p in (("c", top_png), ("side-oblique", side_png)):
                    if self._render_cancelled:
                        self._bridge.panel_done.emit(1, str(panel_png), "Cancelled")
                        return
                    rc = 1
                    if use_warm_panel:
                        self._preview_seq += 1
                        rc = self._preview_worker.render_final(
                            {
                                "action": "render",
                                "mode": "final",
                                "seq": self._preview_seq,
                                "blender_exe": panel_blender_exe,
                                "geom_key": panel_geom_key,
                                "scene_key": panel_scene_key,
                                "structure": str(warm_struct_path),
                                "style": panel_style_arg,
                                "crop_z": crop_z_val,
                                "resolution": [int(cli_cfg.resolution[0]), int(cli_cfg.resolution[1])],
                                "samples": int(cli_cfg.samples),
                                "bonds": None if cli_cfg.bonds == "style" else cli_cfg.bonds,
                                "bond_color": None if cli_cfg.bond_color == "style" else cli_cfg.bond_color,
                                "radius_scale": float(cli_cfg.radius_scale),
                                "no_cell": not bool(cli_cfg.show_cell),
                                "fit_view": True,
                                "view": preset,
                                "out": str(out_p.resolve()),
                            },
                            on_log=lambda line: self._bridge.render_log.emit(line),
                        )
                    if rc != 0 and not self._render_cancelled:
                        c = GuiRenderConfig(
                            input_path=cli_cfg.input_path,
                            output_path=str(out_p),
                            style=cli_cfg.style,
                            view_mode="preset",
                            view_preset=preset,
                            fit_view=True,
                            replicate=cli_cfg.replicate,
                            wrap=cli_cfg.wrap,
                            crop_z_mode=cli_cfg.crop_z_mode,
                            crop_z_custom=cli_cfg.crop_z_custom,
                            bonds=cli_cfg.bonds,
                            bond_color=cli_cfg.bond_color,
                            radius_scale=cli_cfg.radius_scale,
                            show_cell=cli_cfg.show_cell,
                            resolution=cli_cfg.resolution,
                            samples=cli_cfg.samples,
                            blender_exe=cli_cfg.blender_exe,
                        )
                        panel_args = build_render_cli_args(c, out_png=out_p)
                        if "--raw-rgba" not in panel_args:
                            panel_args.append("--raw-rgba")
                        proc = self._popen_cli(panel_args)
                        self._active_render_proc = proc
                        try:
                            assert proc.stdout is not None
                            for line in proc.stdout:
                                self._bridge.render_log.emit(line.rstrip())
                            rc = proc.wait()
                        finally:
                            if proc.stdout is not None:
                                try:
                                    proc.stdout.close()
                                except Exception:
                                    pass
                            if self._active_render_proc is proc:
                                self._active_render_proc = None
                    if rc != 0 or self._render_cancelled:
                        msg = "Cancelled" if self._render_cancelled else f"Panel render exited with status {rc}"
                        self._bridge.panel_done.emit(int(rc if rc != 0 else 1), str(panel_png), msg)
                        return
                top_img = Image.open(top_png).convert("RGBA")
                side_img = Image.open(side_png).convert("RGBA")
                need_panel_vp = (
                    panel_struct is not None
                    and panel_style is not None
                    and (
                        bool(panel_struct.get("light_sources"))
                        or bool(panel_struct.get("annotations"))
                        or bool(panel_style.get("annotations"))
                        or panel_scale_bar
                        or panel_show_axes
                        or panel_labels
                        or panel_show_legend
                    )
                )
                if need_panel_vp and panel_struct is not None and panel_style is not None:
                    for preset, img in (("c", top_img), ("side-oblique", side_img)):
                        vp_p = ViewportScene.from_neutral_dict(
                            panel_struct,
                            style=panel_style,
                            radius_scale=cli_cfg.radius_scale,
                            bonds_mode="none",
                            bond_color=cli_cfg.bond_color,
                            show_cell=bool(cli_cfg.show_cell),
                            dark_backdrop=dark_bg,
                        )
                        cell = vp_p.cell_vecs if vp_p.has_cell else None
                        vp_p.fit_camera(
                            quat=preset_to_quat(preset, cell),
                            aspect=img.width / max(1, img.height),
                            crop_z=panel_crop_z,
                        )
                        if vp_p.light_sources:
                            img = render_emitter_glow_underlay(img, vp_p, img.width, img.height)
                        if panel_scale_bar:
                            render_scale_bar_overlay(img, vp_p.ortho_scale, img.width, img.height, dark_backdrop=dark_bg)
                        if panel_show_axes:
                            render_reference_axes_overlay(
                                img,
                                vp_p.quat,
                                axes_pos=panel_axes_pos,
                                show_labels=True,
                                dark_backdrop=dark_bg,
                                cell_vecs=vp_p.cell_vecs if vp_p.has_cell else None,
                                show_disc=False,
                            )
                        if panel_labels:
                            render_atom_labels_and_selection_overlay(
                                img,
                                vp_p,
                                img.width,
                                img.height,
                                draw_labels=True,
                                draw_selection=False,
                            )
                        if getattr(vp_p, "annotations", None):
                            render_annotations_overlay(
                                img,
                                vp_p,
                                img.width,
                                img.height,
                                dark_backdrop=dark_bg,
                            )
                        if panel_show_legend:
                            render_legend_overlay(
                                img,
                                vp_p,
                                img.width,
                                img.height,
                                dark_backdrop=dark_bg,
                            )
                        if preset == "c":
                            top_img = img
                        else:
                            side_img = img
                panel_img = compose_dual_view_panel(
                    top_img,
                    side_img,
                    dark_backdrop=dark_bg,
                    transparent_bg=transparent_panel,
                )
                composite_export_background(panel_img, save_bg, custom_bg_image=panel_custom_bg).save(
                    panel_png,
                    format="PNG",
                    dpi=(panel_dpi, panel_dpi),
                )
                self._bridge.panel_done.emit(0, str(panel_png), "")

        threading.Thread(target=worker, daemon=True).start()

    def _on_panel_done(self, rc: int, panel_str: str, err: str) -> None:
        elapsed = time.monotonic() - self._task_start
        p = Path(panel_str)
        if rc != 0:
            self._set_busy(False, f"Panel failed after {elapsed:.1f}s")
            QMessageBox.critical(self, "Panel Render Failed", err)
            return
        self._set_busy(False, f"Saved panel {p.name} in {elapsed:.1f}s")
        self._last_highres_render = None
        panel_loaded = False
        try:
            from PIL import Image

            panel_pil = Image.open(p).convert("RGBA")
            self.viewport.set_blender_preview(panel_pil, baked_overlays=True)
            self._last_highres_render = {"final_img": panel_pil, "target_path": p}
            panel_loaded = True
        except Exception as exc:
            self._append_log(f"Panel preview warning: {exc}")
        if panel_loaded and hasattr(self, "review_strip") and p.is_file():
            self.lbl_review_info.setText(
                f'<span style="color:#8B98A5;">Saved </span>'
                f'<span style="color:#EEF3F7; font-weight:600;">{html.escape(p.name)}</span>'
                f'<span style="color:#8B98A5;"> &nbsp;·&nbsp; Top+Side &nbsp;·&nbsp; {self._target_dpi} DPI</span>'
            )
            self._review_active = True
            self._sync_bottom_pills()

    def _on_batch_render(self) -> None:
        if self._busy or self._ensure_blender_ready() is None:
            return
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Structure Files for Batch Render",
            "",
            "Structure files (*.cif *.vasp *.xyz *.extxyz *.data *.lmp *.json);;All files (*.*)",
        )
        if not files:
            return
        out_dir = QFileDialog.getExistingDirectory(self, "Select Batch Output Folder")
        if not out_dir:
            return
        cfg = self._collect_config()
        in_paths = [Path(f) for f in files]
        out_paths = resolve_batch_output_paths(in_paths, Path(out_dir))
        self._task_start = time.monotonic()
        self._render_cancelled = False
        self._set_busy(True, f"Batch rendering 0/{len(in_paths)}...")

        save_bg = self.save_bg_mode
        batch_custom_bg = self._custom_save_bg_pil if self._custom_save_bg_pil is not None else self._custom_bg_pil
        eff_style = cfg.style
        fin_key = self.combo_texture.currentText().strip().lower()
        save_dark_cell = save_bg == "dark" or (save_bg == "image" and self._is_dark_backdrop())
        pal_val = self.combo_palette.currentText().strip().lower() if hasattr(self, "combo_palette") else "jmol"
        poly_a_mod = hasattr(self, "slider_poly_alpha") and (self.slider_poly_alpha.value() != 36 or self.chk_polyhedra.isChecked())
        cell_override = bool(self._explicit_style_active and self.chk_show_cell.isChecked())
        key_light_mod = self._key_light_azimuth is not None and self._key_light_elevation is not None
        if self._custom_element_colors or self._ai_style_overrides or self._annotations or fin_key != "studio" or save_dark_cell or self._is_vdw_atom_style() or pal_val != "jmol" or poly_a_mod or cell_override or key_light_mod:
            st_p = Path(self._preview_tmp_dir.name) / "batch_style.json"
            st_p.write_text(json.dumps(self._resolve_style_dict(for_dark_bg=save_dark_cell), indent=2), encoding="utf-8")
            eff_style = str(st_p)

        use_warm_batch = (
            isinstance(self._preview_worker, BlenderPreviewWorker)
            and hasattr(self._preview_worker, "render_final")
            and bool(cfg.blender_exe)
        )
        batch_style_resolved = str(resolve_style_path(eff_style)) if use_warm_batch else eff_style
        batch_view_arg: str | dict[str, Any] = cfg.view_file if cfg.view_mode == "file" else cfg.view_preset
        batch_crop_z = (
            "auto"
            if cfg.crop_z_mode == "auto"
            else (cfg.crop_z_custom if cfg.crop_z_mode == "custom" else None)
        )

        def worker() -> None:
            from PIL import Image

            done_cnt = 0
            last_png = ""
            for b_idx, (inp, outp) in enumerate(zip(in_paths, out_paths)):
                if self._render_cancelled:
                    self._bridge.batch_done.emit(1, done_cnt, len(in_paths), last_png)
                    return
                rc = 1
                if use_warm_batch:
                    try:
                        from atmos_studio.convert import convert_file

                        b_json = Path(self._preview_tmp_dir.name) / f"batch_item_{b_idx}.json"
                        convert_file(
                            inp,
                            b_json,
                            type_map=cfg.type_map or None,
                            replicate=cfg.replicate,
                            wrap=cfg.wrap,
                        )
                        b_geom_key = f"batch:{inp.resolve()}:{b_idx}:{cfg.replicate}:{cfg.wrap}:{eff_style}"
                        self._preview_seq += 1
                        rc = self._preview_worker.render_final(
                            {
                                "action": "render",
                                "mode": "final",
                                "seq": self._preview_seq,
                                "blender_exe": cfg.blender_exe,
                                "geom_key": b_geom_key,
                                "scene_key": b_geom_key,
                                "structure": str(b_json),
                                "style": batch_style_resolved,
                                "crop_z": batch_crop_z,
                                "resolution": [int(cfg.resolution[0]), int(cfg.resolution[1])],
                                "samples": int(cfg.samples),
                                "bonds": None if cfg.bonds == "style" else cfg.bonds,
                                "bond_color": None if cfg.bond_color == "style" else cfg.bond_color,
                                "radius_scale": float(cfg.radius_scale),
                                "no_cell": not bool(cfg.show_cell),
                                "fit_view": False,
                                "view": batch_view_arg,
                                "out": str(outp.resolve()),
                            },
                            on_log=lambda line: self._bridge.render_log.emit(line),
                        )
                    except Exception:
                        rc = 1
                if rc != 0 and not self._render_cancelled:
                    c = GuiRenderConfig(
                        input_path=str(inp),
                        output_path=str(outp),
                        style=eff_style,
                        view_mode=cfg.view_mode,
                        view_preset=cfg.view_preset,
                        view_file=cfg.view_file,
                        type_map=cfg.type_map,
                        replicate=cfg.replicate,
                        wrap=cfg.wrap,
                        crop_z_mode=cfg.crop_z_mode,
                        crop_z_custom=cfg.crop_z_custom,
                        bonds=cfg.bonds,
                        bond_color=cfg.bond_color,
                        radius_scale=cfg.radius_scale,
                        show_cell=cfg.show_cell,
                        resolution=cfg.resolution,
                        samples=cfg.samples,
                        blender_exe=cfg.blender_exe,
                    )
                    batch_args = build_render_cli_args(c, out_png=outp)
                    if "--raw-rgba" not in batch_args:
                        batch_args.append("--raw-rgba")
                    proc = self._popen_cli(batch_args)
                    self._active_render_proc = proc
                    try:
                        assert proc.stdout is not None
                        for line in proc.stdout:
                            self._bridge.render_log.emit(line.rstrip())
                        rc = proc.wait()
                    finally:
                        if proc.stdout is not None:
                            try:
                                proc.stdout.close()
                            except Exception:
                                pass
                        if self._active_render_proc is proc:
                            self._active_render_proc = None
                if rc != 0 or self._render_cancelled:
                    self._bridge.batch_done.emit(int(rc if rc != 0 else 1), done_cnt, len(in_paths), last_png)
                    return
                if outp.is_file():
                    if save_bg != "transparent":
                        composite_export_background(Image.open(outp), save_bg, custom_bg_image=batch_custom_bg).save(
                            outp,
                            format="PNG",
                            dpi=(self._target_dpi, self._target_dpi),
                        )
                    else:
                        embed_png_dpi(outp, self._target_dpi)
                done_cnt += 1
                last_png = str(outp)
            self._bridge.batch_done.emit(0, done_cnt, len(in_paths), last_png)

        threading.Thread(target=worker, daemon=True).start()

    def _on_batch_done(self, rc: int, done_cnt: int, total_cnt: int, last_png: str) -> None:
        elapsed = time.monotonic() - self._task_start
        if rc != 0:
            self._set_busy(False, f"Batch failed at {done_cnt + 1}/{total_cnt} after {elapsed:.1f}s")
            QMessageBox.critical(self, "Batch Render Failed", f"Stopped after {done_cnt}/{total_cnt} files.")
            return
        self._set_busy(False, f"Batch rendered {done_cnt}/{total_cnt} PNGs in {elapsed:.1f}s")
        if last_png and Path(last_png).is_file():
            try:
                from PIL import Image

                self.viewport.set_blender_preview(Image.open(last_png).convert("RGBA"))
            except Exception:
                pass

    def _on_open_in_blender(self) -> None:
        if self._busy:
            return
        exe = self._ensure_blender_ready()
        if exe is None:
            return
        try:
            cfg = self._collect_config()
            in_path = validate_gui_config(cfg)
            cli_cfg = self._effective_cfg_for_cli(cfg)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot Open in Blender", str(exc))
            return

        base = Path(cfg.output_path).expanduser() if cfg.output_path.strip() else in_path
        blend_path = base.with_suffix(".blend")
        args = build_render_cli_args(cli_cfg, out_png=None, save_blend=blend_path)
        self._pending_blender_exe = exe
        self._task_start = time.monotonic()
        self._set_busy(True, "Generating .blend scene...")

        def worker() -> None:
            proc = self._popen_cli(args)
            self._active_render_proc = proc
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    self._bridge.render_log.emit(line.rstrip())
                rc = proc.wait()
            finally:
                if self._active_render_proc is proc:
                    self._active_render_proc = None
            self._bridge.render_done.emit("open_blender", int(rc), str(blend_path))

        threading.Thread(target=worker, daemon=True).start()

    def _on_open_folder(self) -> None:
        target = self.entry_output.text().strip() or extract_input_path(self.entry_input.text())
        if not target:
            QMessageBox.information(self, "Open Folder", "No input or output path selected yet.")
            return
        folder = Path(target).expanduser().resolve().parent
        if folder.is_dir():
            _open_folder(folder)

    # ---- Undo / Redo ----
    def _capture_undo_state(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "style": self.combo_style.currentText(),
            "texture": self.combo_texture.currentText(),
            "atom_style": self.combo_atom_style.currentText(),
            "palette": self.combo_palette.currentText() if hasattr(self, "combo_palette") else "jmol",
            "bonds": self.combo_bonds.currentText(),
            "bond_color": self.combo_bond_color.currentText(),
            "scale": int(self.slider_scale.value()),
            "show_atoms": bool(self.chk_show_atoms.isChecked()),
            "show_cell": bool(self.chk_show_cell.isChecked()),
            "show_axes": bool(self.chk_show_axes.isChecked()),
            "show_cell_vectors": bool(self.chk_cell_vectors.isChecked()),
            "show_polyhedra": bool(self.chk_polyhedra.isChecked()),
            "poly_alpha": int(self.slider_poly_alpha.value()) if hasattr(self, "slider_poly_alpha") else 36,
            "show_scale_bar": bool(self.chk_scale_bar.isChecked()),
            "show_hbonds": bool(self.chk_hbonds.isChecked()),
            "show_labels": bool(self.chk_labels.isChecked()),
            "show_legend": bool(self.chk_show_legend.isChecked()) if hasattr(self, "chk_show_legend") else False,
            "depth_fog": bool(self.chk_depth_fog.isChecked()) if hasattr(self, "chk_depth_fog") else False,
            "vectors": self.combo_vectors.currentText() if hasattr(self, "combo_vectors") else "none",
            "vector_scale": int(self.slider_vector_scale.value()) if hasattr(self, "slider_vector_scale") else 100,
            "z_depth_fade": bool(self.chk_z_depth_fade.isChecked()) if hasattr(self, "chk_z_depth_fade") else False,
            "slice_mode": self.combo_slice_mode.currentText() if hasattr(self, "combo_slice_mode") else "none",
            "slice_depth": int(self.slider_slice_depth.value()) if hasattr(self, "slider_slice_depth") else 100,
            "z_colormap": self.combo_z_colormap.currentText() if hasattr(self, "combo_z_colormap") else "none",
            "backdrop": self.combo_backdrop.currentText(),
            "save_bg": self.combo_save_bg.currentText(),
            "resolution": [int(self._res_w), int(self._res_h), int(self._target_dpi)],
            "resolution_preset": self.combo_resolution.currentText(),
            "samples": int(self.spin_samples.value()),
            "selected_atoms": sorted(self._selected_atoms),
            "selection_order": list(self._selection_order),
            "opacity": int(self.slider_opacity.value()),
            "fade_selected": bool(self.chk_fade_selected.isChecked()),
            "fade_unselected": bool(self.chk_fade_unselected.isChecked()),
            "show_selection_outline": bool(self.chk_selection_outline.isChecked()),
            "light_atoms": sorted(self._light_atom_indices),
            "light_color": self._light_custom_color,
            "light_power": int(self.slider_light_power.value()),
            "light_halo": int(self.slider_light_halo.value()),
            "dof_enabled": bool(self.chk_dof.isChecked()),
            "dof_focus_slider": int(self.slider_dof_focus.value()),
            "dof_blur_slider": int(self.slider_dof_blur.value()),
            "dof_focus_atoms": sorted(self._dof_focus_atoms),
            "custom_element_colors": dict(self._custom_element_colors),
            "custom_atom_colors": {int(k): str(v) for k, v in self._custom_atom_colors.items()},
            "custom_atom_materials": {int(k): str(v) for k, v in self._custom_atom_materials.items()},
            "custom_atom_styles": {int(k): str(v) for k, v in self._custom_atom_styles.items()},
            "ai_style_overrides": copy.deepcopy(self._ai_style_overrides),
            "annotations": copy.deepcopy(self._annotations),
            "key_light_azimuth": self._key_light_azimuth,
            "key_light_elevation": self._key_light_elevation,
        }
        if self._vp_scene is not None:
            cam_d: dict[str, Any] = {
                "quat": [round(float(v), 6) for v in self._vp_scene.quat],
                "ortho_scale": round(float(self._vp_scene.ortho_scale), 6),
                "target": [round(float(v), 6) for v in self._vp_scene.target],
                "camera_type": str(self._vp_scene.camera_type or "ORTHO"),
                "camera_lens": round(float(self._vp_scene.camera_lens), 4),
                "dof_fstop": self._vp_scene.dof_fstop,
                "axes_pos": [round(float(v), 4) for v in self._vp_scene.axes_pos],
                "legend_pos": [round(float(v), 4) for v in self._vp_scene.legend_pos],
            }
            if self._vp_scene.camera_location is not None:
                cam_d["camera_location"] = [round(float(v), 6) for v in self._vp_scene.camera_location]
            snap["camera"] = cam_d
        return snap

    def _record_history_snapshot(self) -> None:
        if self._restoring_history or self._structure_cache is None:
            return
        self._history.push(self._capture_undo_state())

    def _apply_undo_state(self, snap: dict[str, Any]) -> None:
        self._restoring_history = True
        try:
            widgets = (
                self.combo_style,
                self.combo_texture,
                self.combo_atom_style,
                self.combo_palette,
                self.combo_bonds,
                self.combo_bond_color,
                self.slider_scale,
                self.chk_show_atoms,
                self.chk_show_cell,
                self.chk_show_axes,
                self.chk_cell_vectors,
                self.chk_polyhedra,
                self.slider_poly_alpha,
                self.chk_scale_bar,
                self.chk_hbonds,
                self.chk_labels,
                self.chk_show_legend,
                self.chk_depth_fog,
                self.combo_vectors,
                self.slider_vector_scale,
                self.chk_z_depth_fade,
                self.combo_slice_mode,
                self.slider_slice_depth,
                self.combo_z_colormap,
                self.combo_resolution,
                self.spin_samples,
                self.combo_backdrop,
                self.combo_save_bg,
                self.slider_opacity,
                self.chk_fade_selected,
                self.chk_fade_unselected,
                self.chk_selection_outline,
                self.slider_light_power,
                self.slider_light_halo,
                self.chk_dof,
                self.slider_dof_focus,
                self.slider_dof_blur,
            )
            for w in widgets:
                w.blockSignals(True)
            self.combo_style.setCurrentText(str(snap.get("style", "default")))
            self.combo_texture.setCurrentText(str(snap.get("texture", "Studio")))
            self.combo_atom_style.setCurrentText(str(snap.get("atom_style", "Van der Waals")))
            self.combo_palette.setCurrentText(str(snap.get("palette", "jmol")))
            self.combo_bonds.setCurrentText(str(snap.get("bonds", "none")))
            self.combo_bond_color.setCurrentText(str(snap.get("bond_color", "style")))
            self.slider_scale.setValue(int(snap.get("scale", 100)))
            self.lbl_scale.setText(f"{self.slider_scale.value() / 100.0:.2f}×")
            self.chk_show_atoms.setChecked(bool(snap.get("show_atoms", True)))
            self.chk_show_cell.setChecked(bool(snap.get("show_cell", True)))
            self.chk_show_axes.setChecked(bool(snap.get("show_axes", True)))
            self.chk_cell_vectors.setChecked(bool(snap.get("show_cell_vectors", False)))
            self.chk_polyhedra.setChecked(bool(snap.get("show_polyhedra", False)))
            self.slider_poly_alpha.setValue(int(snap.get("poly_alpha", 36)))
            self.lbl_poly_alpha.setText(f"{self.slider_poly_alpha.value()}%")
            self.chk_scale_bar.setChecked(bool(snap.get("show_scale_bar", True)))
            self.chk_hbonds.setChecked(bool(snap.get("show_hbonds", False)))
            self.chk_labels.setChecked(bool(snap.get("show_labels", False)))
            self.chk_show_legend.setChecked(bool(snap.get("show_legend", False)))
            self.chk_depth_fog.setChecked(bool(snap.get("depth_fog", False)))
            self.combo_vectors.setCurrentText(str(snap.get("vectors", "none")))
            self.slider_vector_scale.setValue(int(snap.get("vector_scale", 100)))
            self.lbl_vector_scale.setText(f"{self.slider_vector_scale.value() / 100.0:.2f}×")
            self.chk_z_depth_fade.setChecked(bool(snap.get("z_depth_fade", False)))
            self.combo_slice_mode.setCurrentText(str(snap.get("slice_mode", "none")))
            self.slider_slice_depth.setValue(int(snap.get("slice_depth", 100)))
            self.lbl_slice_depth.setText(f"{self.slider_slice_depth.value()}%")
            self.combo_z_colormap.setCurrentText(str(snap.get("z_colormap", "none")))
            rp_val = str(snap.get("resolution_preset", "")).strip()
            if rp_val and self.combo_resolution.findText(rp_val) >= 0:
                self.combo_resolution.setCurrentText(rp_val)
            res_vals = snap.get("resolution")
            if isinstance(res_vals, list) and len(res_vals) == 3:
                self._res_w = max(16, int(res_vals[0]))
                self._res_h = max(16, int(res_vals[1]))
                self._target_dpi = max(72, int(res_vals[2]))
            if "samples" in snap:
                self.spin_samples.setValue(max(1, min(512, int(snap["samples"]))))
            bd_val = snap.get("backdrop")
            if isinstance(bd_val, str) and self.combo_backdrop.findText(bd_val) >= 0:
                if bd_val != "Custom Image..." or self._custom_bg_pil is not None:
                    self.combo_backdrop.setCurrentText(bd_val)
                else:
                    self.combo_backdrop.setCurrentText("Dark")
            else:
                self.combo_backdrop.setCurrentText("Dark" if snap.get("dark", True) else "White")
            self._user_backdrop_choice = self.combo_backdrop.currentText()
            sb_val = snap.get("save_bg")
            if isinstance(sb_val, str) and sb_val:
                if self.combo_save_bg.findText(sb_val) < 0 and sb_val.startswith("#") and len(sb_val) == 7:
                    self.combo_save_bg.addItem(sb_val.upper())
                if self.combo_save_bg.findText(sb_val) >= 0:
                    self.combo_save_bg.setCurrentText(sb_val)
            self.welcome_widget.set_backdrop_mode(self.backdrop_mode)
            self.viewport.set_backdrop_mode(self.backdrop_mode)
            self._sync_backdrop_dots()
            self._sync_save_bg_menu_checks()
            self.slider_opacity.setValue(int(snap.get("opacity", 30)))
            self.lbl_opacity.setText(f"{self.slider_opacity.value()}%")
            self.chk_fade_selected.setChecked(bool(snap.get("fade_selected", False)))
            self.chk_fade_unselected.setChecked(bool(snap.get("fade_unselected", False)))
            self.chk_selection_outline.setChecked(bool(snap.get("show_selection_outline", True)))
            self.slider_light_power.setValue(int(snap.get("light_power", 100)))
            self.lbl_light_power.setText(f"{self.slider_light_power.value() / 100.0:.1f}×")
            self.slider_light_halo.setValue(int(snap.get("light_halo", 100)))
            self.lbl_light_halo.setText(f"{self.slider_light_halo.value()}%")
            self.chk_dof.setChecked(bool(snap.get("dof_enabled", False)))
            self.slider_dof_focus.setValue(int(snap.get("dof_focus_slider", 0)))
            self.slider_dof_blur.setValue(int(snap.get("dof_blur_slider", 60)))
            self.lbl_dof_blur.setText(f"{self.slider_dof_blur.value()}%")
            for w in widgets:
                w.blockSignals(False)

            self._selected_atoms = {int(i) for i in snap.get("selected_atoms", [])}
            self._selection_order = [int(i) for i in snap.get("selection_order", [])]
            self._light_atom_indices = {int(i) for i in snap.get("light_atoms", [])}
            self._light_custom_color = str(snap.get("light_color", ""))
            self._dof_focus_atoms = {int(i) for i in snap.get("dof_focus_atoms", [])}
            self._custom_element_colors = dict(snap.get("custom_element_colors", {}))
            self._custom_atom_colors = {int(k): str(v) for k, v in (snap.get("custom_atom_colors") or {}).items()}
            self._custom_atom_materials = {int(k): str(v) for k, v in (snap.get("custom_atom_materials") or {}).items()}
            self._custom_atom_styles = {int(k): str(v) for k, v in (snap.get("custom_atom_styles") or {}).items()}
            raw_ai_ov = snap.get("ai_style_overrides")
            self._ai_style_overrides = copy.deepcopy(raw_ai_ov) if isinstance(raw_ai_ov, dict) else {}
            raw_ann = snap.get("annotations")
            self._annotations = copy.deepcopy(raw_ann) if isinstance(raw_ann, list) else []
            kl_az = snap.get("key_light_azimuth")
            kl_el = snap.get("key_light_elevation")
            self._key_light_azimuth = float(kl_az) if kl_az is not None else None
            self._key_light_elevation = float(kl_el) if kl_el is not None else None
            self._sync_key_light_ui(
                self._key_light_azimuth if self._key_light_azimuth is not None else DEFAULT_KEY_LIGHT_AZIMUTH,
                self._key_light_elevation if self._key_light_elevation is not None else DEFAULT_KEY_LIGHT_ELEVATION,
            )
            self._refresh_atom_appearance_ui()
            self._refresh_light_source_ui()
            self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
            cam = snap.get("camera")
            if isinstance(cam, dict) and self._vp_scene is not None:
                self._vp_scene.quat = tuple(float(v) for v in cam["quat"])  # type: ignore[assignment]
                self._vp_scene.ortho_scale = float(cam["ortho_scale"])
                self._vp_scene.target = np.asarray(cam["target"], dtype=np.float64)
                if "camera_type" in cam:
                    self._vp_scene.camera_type = str(cam["camera_type"])
                if "camera_lens" in cam:
                    self._vp_scene.camera_lens = float(cam["camera_lens"])
                if "dof_fstop" in cam:
                    self._vp_scene.dof_fstop = cam["dof_fstop"]
                if isinstance(cam.get("axes_pos"), (list, tuple)) and len(cam["axes_pos"]) == 2:
                    self._vp_scene.axes_pos = (float(cam["axes_pos"][0]), float(cam["axes_pos"][1]))
                if isinstance(cam.get("legend_pos"), (list, tuple)) and len(cam["legend_pos"]) == 2:
                    self._vp_scene.legend_pos = (float(cam["legend_pos"][0]), float(cam["legend_pos"][1]))
                if isinstance(cam.get("camera_location"), list) and len(cam["camera_location"]) == 3:
                    self._vp_scene.camera_location = np.asarray(cam["camera_location"], dtype=np.float64)
                elif cam.get("camera_type") != "PERSP":
                    self._vp_scene.camera_location = None
                self._use_interactive_cam = True
                if self._dof_focus_atoms:
                    self._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)
            self._sync_selection_and_alphas(trigger_blender=True, sync_list=False)
        finally:
            self._restoring_history = False

    def undo(self) -> None:
        if not self._history.can_undo:
            self._flash_status("Nothing to undo")
            return
        snap = self._history.undo()
        if snap is not None:
            self._apply_undo_state(snap)
            self._flash_status("Undo applied")

    def redo(self) -> None:
        if not self._history.can_redo:
            self._flash_status("Nothing to redo")
            return
        snap = self._history.redo()
        if snap is not None:
            self._apply_undo_state(snap)
            self._flash_status("Redo applied")

    # ---- Log, Shortcuts Dialog, Drag-and-Drop & Cleanup ----
    def _toggle_log_panel(self, visible: bool) -> None:
        vis = bool(visible)
        self.log_box.setVisible(vis)
        if hasattr(self, "_act_toggle_log") and self._act_toggle_log.isChecked() != vis:
            self._act_toggle_log.blockSignals(True)
            self._act_toggle_log.setChecked(vis)
            self._act_toggle_log.blockSignals(False)

    def _append_log(self, line: str) -> None:
        self.log_box.appendPlainText(line.rstrip())
        if self._busy:
            prog = parse_cycles_sample_progress(line)
            if prog is not None:
                cur, total = prog
                self.render_progress.setRange(0, total)
                self.render_progress.setValue(cur)
                pct = int(round(100.0 * cur / total))
                self.lbl_status.setText(f"Rendering Cycles: Sample {cur}/{total} ({pct}%)")

    def _show_shortcuts_dialog(self) -> None:
        msg = (
            "Mouse Controls:\n"
            "  • Left-Drag: 60fps OpenGL orbit (triggers Cycles preview on release)\n"
            "  • Right-Drag / Middle-Drag / Shift+Left-Drag: Pan view\n"
            "  • Scroll Wheel: Zoom in / out\n"
            "  • Click Atom: Toggle select & measure geometry\n\n"
            "Keyboard Shortcuts:\n"
            "  • Arrow Keys / Shift+Arrow: Orbit 5° / Pan camera\n"
            "  • Ctrl+O: Open structure file\n"
            "  • Ctrl+R: Render High-Res PNG\n"
            "  • Ctrl+Z / Ctrl+Y: Undo / Redo\n"
            "  • Ctrl+C: Copy current image to clipboard\n"
            "  • R: Fit & reset camera\n"
            "  • Esc: Clear selection\n"
            "  • F1 or ?: Show this shortcuts dialog"
        )
        QMessageBox.information(self, "Keyboard & Mouse Shortcuts", msg)

    def _build_settings_dialog(self) -> tuple[QDialog, Any, Any]:
        """Build the Settings dialog and return ``(dialog, collect_fn, reset_fn)``."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Studio Settings")
        dlg.resize(470, 500)
        root = QVBoxLayout(dlg)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Card 1: Interface
        ui_card = QFrame()
        ui_card.setObjectName("CardGroup")
        ul = QVBoxLayout(ui_card)
        ul.setContentsMargins(10, 10, 10, 10)
        ul.setSpacing(6)
        hdr_ui = QLabel("INTERFACE")
        hdr_ui.setObjectName("SectionHeader")
        ul.addWidget(hdr_ui)
        chk_examples = QCheckBox("Show Examples tab in sidebar")
        chk_examples.setToolTip("Show or hide the built-in showcase Examples tab")
        ul.addWidget(chk_examples)
        root.addWidget(ui_card)

        # Card 2: Studio Defaults
        def_card = QFrame()
        def_card.setObjectName("CardGroup")
        dl = QVBoxLayout(def_card)
        dl.setContentsMargins(10, 10, 10, 10)
        dl.setSpacing(8)
        hdr_def = QLabel("STUDIO DEFAULTS (PERSISTENT ACROSS SESSIONS)")
        hdr_def.setObjectName("SectionHeader")
        dl.addWidget(hdr_def)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        def _make_combo(items: list[str]) -> QComboBox:
            cb = QComboBox()
            cb.addItems(items)
            cb.setMaxVisibleItems(8)
            return cb

        cb_backdrop = _make_combo(["Dark", "White", "Transparent"])
        cb_save_bg = _make_combo(["Transparent", "Dark", "White"])
        cb_atom_style = _make_combo(["Van der Waals", "Ball and Stick"])
        cb_texture = _make_combo(["Studio", "Chalk", "Flat", "Metallic", "Glossy"])
        cb_palette = _make_combo(["jmol", "cpk", "okabe_ito", "tol_muted", "pastel"])
        cb_res = _make_combo(list(JOURNAL_PRESETS.keys()))
        sp_samples = QSpinBox()
        sp_samples.setRange(1, 512)
        sp_samples.setSingleStep(16)

        rows_spec = (
            ("Viewport Background", cb_backdrop),
            ("Save PNG Background", cb_save_bg),
            ("Atom Style", cb_atom_style),
            ("Material Texture", cb_texture),
            ("Color Palette", cb_palette),
            ("Default Resolution", cb_res),
            ("Cycles Samples", sp_samples),
        )
        for r_idx, (lbl_txt, w_ctrl) in enumerate(rows_spec):
            lbl = QLabel(lbl_txt)
            lbl.setObjectName("MutedLabel")
            grid.addWidget(lbl, r_idx, 0)
            grid.addWidget(w_ctrl, r_idx, 1)
        grid.setColumnStretch(1, 1)
        dl.addLayout(grid)

        chk_cell = QCheckBox("Crystal Lattice")
        chk_axes = QCheckBox("Ref Axes")
        chk_scale = QCheckBox("Scale Bar (Å)")
        chk_legend = QCheckBox("Legend")
        chk_auto_prev = QCheckBox("Auto Blender Preview on Drop")
        chk_sel_out = QCheckBox("Selection Outline")
        chk_grid = QGridLayout()
        chk_grid.setHorizontalSpacing(12)
        chk_grid.setVerticalSpacing(4)
        for c_idx, w_chk in enumerate((chk_cell, chk_axes, chk_scale, chk_legend, chk_auto_prev, chk_sel_out)):
            chk_grid.addWidget(w_chk, c_idx // 2, c_idx % 2)
        dl.addLayout(chk_grid)
        root.addWidget(def_card)

        def _load_into_form(src: dict[str, Any]) -> None:
            chk_examples.setChecked(bool(src.get("show_examples_tab", True)))
            for cb, k in (
                (cb_backdrop, "backdrop"),
                (cb_save_bg, "save_bg"),
                (cb_atom_style, "atom_style"),
                (cb_texture, "texture"),
                (cb_palette, "palette"),
                (cb_res, "resolution_preset"),
            ):
                val = str(src.get(k, "")).strip()
                if val and cb.findText(val) >= 0:
                    cb.setCurrentText(val)
            sp_samples.setValue(max(1, min(512, int(src.get("samples", 64)))))
            chk_cell.setChecked(bool(src.get("show_cell", True)))
            chk_axes.setChecked(bool(src.get("show_axes", True)))
            chk_scale.setChecked(bool(src.get("show_scale_bar", True)))
            chk_legend.setChecked(bool(src.get("show_legend", False)))
            chk_auto_prev.setChecked(bool(src.get("auto_preview", True)))
            chk_sel_out.setChecked(bool(src.get("show_selection_outline", True)))

        def _collect_from_form() -> dict[str, Any]:
            return {
                "show_examples_tab": bool(chk_examples.isChecked()),
                "backdrop": cb_backdrop.currentText(),
                "save_bg": cb_save_bg.currentText(),
                "atom_style": cb_atom_style.currentText(),
                "texture": cb_texture.currentText(),
                "palette": cb_palette.currentText(),
                "resolution_preset": cb_res.currentText(),
                "samples": int(sp_samples.value()),
                "show_cell": bool(chk_cell.isChecked()),
                "show_axes": bool(chk_axes.isChecked()),
                "show_scale_bar": bool(chk_scale.isChecked()),
                "show_legend": bool(chk_legend.isChecked()),
                "auto_preview": bool(chk_auto_prev.isChecked()),
                "show_selection_outline": bool(chk_sel_out.isChecked()),
            }

        def _reset_factory() -> None:
            _load_into_form(FACTORY_DEFAULTS)

        _load_into_form(self.capture_settings_dict())

        btn_row = QHBoxLayout()
        btn_reset = QPushButton("Reset to Factory Defaults")
        btn_reset.clicked.connect(_reset_factory)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(dlg.reject)
        btn_save = QPushButton("Save && Apply")
        btn_save.setProperty("primary", "true")
        btn_save.clicked.connect(lambda: (self.apply_settings_dict(_collect_from_form(), persist=True), dlg.accept()))
        btn_row.addWidget(btn_reset)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        root.addLayout(btn_row)
        return dlg, _collect_from_form, _reset_factory

    def _show_settings_dialog(self) -> None:
        dlg, _collect_fn, _reset_fn = self._build_settings_dialog()
        dlg.exec()

    def _show_citation_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Cite ATMOS")
        dlg.resize(540, 290)
        v = QVBoxLayout(dlg)
        v.setSpacing(8)
        lbl = QLabel(ATMOS_CITATION_TEXT)
        lbl.setWordWrap(True)
        v.addWidget(lbl)

        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setPlainText(ATMOS_BIBTEX)
        v.addWidget(box, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_copy = QPushButton("Copy BibTeX")
        btn_copy.setProperty("primary", "true")
        btn_copy.clicked.connect(
            lambda: (
                QApplication.clipboard().setText(ATMOS_BIBTEX),
                self.lbl_status.setText("Copied ATMOS BibTeX citation to clipboard"),
            )
        )
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_copy)
        btn_row.addWidget(btn_close)
        v.addLayout(btn_row)
        dlg.exec()

    def _collect_report_diagnostics(self) -> dict[str, Any]:
        """Collect redacted runtime environment context for bug/feedback reports."""
        diag: dict[str, Any] = {
            "atmos_version": _ATMOS_VERSION,
            "os": platform.platform(),
            "python": sys.version.split()[0],
        }
        blender_raw = self.entry_blender.text().strip() if hasattr(self, "entry_blender") else ""
        if blender_raw:
            diag["blender"] = blender_raw
        input_raw = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
        if input_raw:
            input_name = Path(input_raw).name
            n_atoms = len(self._structure_cache.get("symbols", [])) if isinstance(self._structure_cache, dict) else 0
            diag["structure"] = f"{input_name} ({n_atoms} atoms)"
        prov = self._current_ai_provider()
        if prov is not None:
            chosen_m = self.combo_ai_model.currentText().strip() if hasattr(self, "combo_ai_model") else prov.default_model
            tier = "free" if prov.free_tier else "paid/subscription"
            diag["ai_agent"] = f"{prov.id} ({tier}) / model={chosen_m or prov.default_model}"
        if self._last_error_message:
            diag["last_error"] = self._last_error_message
        if hasattr(self, "log_box"):
            log_lines = [ln for ln in self.log_box.toPlainText().splitlines() if ln.strip()]
            if log_lines:
                diag["recent_log"] = "\n".join(log_lines[-25:])
        return diag

    def _show_report_dialog(self, _checked: bool = False) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Report Bug / Feedback — ATMOS")
        dlg.resize(540, 440)
        v = QVBoxLayout(dlg)
        v.setSpacing(8)

        lbl_intro = QLabel(f"Send reports directly to {REPORT_EMAIL} or open a GitHub Issue.")
        lbl_intro.setWordWrap(True)
        v.addWidget(lbl_intro)

        row_cat = QHBoxLayout()
        row_cat.setSpacing(6)
        lbl_cat = QLabel("Category")
        combo_cat = QComboBox()
        combo_cat.addItems(
            [
                "Bug Report",
                "AI Agent / Model Issue",
                "Rendering / Cycles Issue",
                "Feature Request",
            ]
        )
        if self._last_error_message and hasattr(self, "tabs") and self.tabs.currentIndex() == 3:
            combo_cat.setCurrentText("AI Agent / Model Issue")
        row_cat.addWidget(lbl_cat)
        row_cat.addWidget(combo_cat, 1)
        v.addLayout(row_cat)

        edit_summary = QLineEdit()
        edit_summary.setPlaceholderText("Short summary (e.g. Gemini 503 error or render issue)...")
        v.addWidget(edit_summary)

        edit_details = QPlainTextEdit()
        edit_details.setPlaceholderText(
            "Steps to reproduce, expected behavior, or feature suggestion..."
        )
        v.addWidget(edit_details, 1)

        chk_diag = QCheckBox("Include system diagnostics & recent log (API keys are automatically redacted)")
        chk_diag.setChecked(True)
        v.addWidget(chk_diag)

        def _make_payload() -> dict[str, str]:
            return build_bug_report_payload(
                category=combo_cat.currentText(),
                summary=edit_summary.text(),
                details=edit_details.toPlainText(),
                diagnostics=self._collect_report_diagnostics(),
                include_diagnostics=chk_diag.isChecked(),
            )

        btn_row = QHBoxLayout()
        btn_mail = QPushButton("Send Email (Mail App)")
        btn_mail.setProperty("primary", "true")
        btn_mail.clicked.connect(
            lambda: (
                webbrowser.open(_make_payload()["mailto_url"]),
                self.lbl_status.setText(f"Opened mail draft to {REPORT_EMAIL}"),
            )
        )
        btn_gmail = QPushButton("Gmail Web")
        btn_gmail.clicked.connect(
            lambda: (
                webbrowser.open(_make_payload()["gmail_url"]),
                self.lbl_status.setText(f"Opened Gmail compose to {REPORT_EMAIL}"),
            )
        )
        btn_gh = QPushButton("GitHub Issue")
        btn_gh.clicked.connect(
            lambda: (
                webbrowser.open(_make_payload()["github_issue_url"]),
                self.lbl_status.setText("Opened GitHub Issues form"),
            )
        )
        btn_copy = QPushButton("Copy Report")
        btn_copy.clicked.connect(
            lambda: (
                (lambda p: QApplication.clipboard().setText(f"{p['subject']}\n\n{p['body']}"))(_make_payload()),
                self.lbl_status.setText("Copied report to clipboard."),
            )
        )
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_mail)
        btn_row.addWidget(btn_gmail)
        btn_row.addWidget(btn_gh)
        btn_row.addWidget(btn_copy)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        v.addLayout(btn_row)
        dlg.exec()

    def dragEnterEvent(self, event: Any) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def apply_figure_recipe(self, recipe: dict[str, Any], trigger_preview: bool = True) -> None:
        """Apply a saved figure recipe dictionary (``recipe_version == 1``) onto the Qt UI."""
        if not isinstance(recipe, dict):
            return
        widgets = (
            self.combo_style,
            self.combo_texture,
            self.combo_bonds,
            self.combo_bond_color,
            self.slider_scale,
            self.chk_show_cell,
            self.chk_cell_vectors,
            self.chk_polyhedra,
            self.chk_labels,
            self.chk_show_axes,
            self.chk_scale_bar,
            self.chk_hbonds,
            self.combo_backdrop,
            self.combo_resolution,
            self.spin_samples,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            if "style" in recipe:
                self._select_style_value(str(recipe["style"]))
                self._explicit_style_active = True
            if "material_finish" in recipe:
                fin = str(recipe["material_finish"]).strip().title()
                idx_f = self.combo_texture.findText(fin)
                if idx_f >= 0:
                    self.combo_texture.setCurrentIndex(idx_f)
            if "bonds" in recipe:
                b_val = str(recipe["bonds"]).strip().lower()
                idx_b = self.combo_bonds.findText(b_val)
                if idx_b >= 0:
                    self.combo_bonds.setCurrentIndex(idx_b)
            if "bond_color" in recipe:
                bc_val = str(recipe["bond_color"]).strip().lower()
                idx_bc = self.combo_bond_color.findText(bc_val)
                if idx_bc >= 0:
                    self.combo_bond_color.setCurrentIndex(idx_bc)
            if "radius_scale" in recipe:
                rs = float(recipe["radius_scale"])
                self.slider_scale.setValue(max(25, min(200, int(round(rs * 100)))))
            if "show_cell" in recipe:
                self.chk_show_cell.setChecked(bool(recipe["show_cell"]))
            if "show_cell_vectors" in recipe:
                self.chk_cell_vectors.setChecked(bool(recipe["show_cell_vectors"]))
            if "show_polyhedra" in recipe:
                self.chk_polyhedra.setChecked(bool(recipe["show_polyhedra"]))
            if "show_labels" in recipe:
                self.chk_labels.setChecked(bool(recipe["show_labels"]))
            if "show_axes" in recipe:
                self.chk_show_axes.setChecked(bool(recipe["show_axes"]))
            if "show_scale_bar" in recipe:
                self.chk_scale_bar.setChecked(bool(recipe["show_scale_bar"]))
            if "show_hbonds" in recipe:
                self.chk_hbonds.setChecked(bool(recipe["show_hbonds"]))
            if "dark_backdrop" in recipe:
                bd_lbl = "Dark" if recipe["dark_backdrop"] else "White"
                self._user_backdrop_choice = bd_lbl
                self.combo_backdrop.setCurrentText(bd_lbl)
            if isinstance(recipe.get("custom_element_colors"), dict):
                self._custom_element_colors = {str(k): str(v) for k, v in recipe["custom_element_colors"].items()}
            if isinstance(recipe.get("resolution"), list) and len(recipe["resolution"]) == 2:
                self._res_w = max(16, int(recipe["resolution"][0]))
                self._res_h = max(16, int(recipe["resolution"][1]))
            if "samples" in recipe:
                self.spin_samples.setValue(max(1, min(512, int(recipe["samples"]))))
        finally:
            for w in widgets:
                w.blockSignals(False)

        if "dark_backdrop" in recipe:
            self.welcome_widget.set_backdrop_mode(self.backdrop_mode)
            self.viewport.set_backdrop_mode(self.backdrop_mode)
            self._sync_backdrop_dots()

        if self._structure_cache is not None:
            self._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
            cam = recipe.get("camera")
            if isinstance(cam, dict) and self._vp_scene is not None:
                q = cam.get("quat")
                if isinstance(q, list) and len(q) == 4:
                    self._vp_scene.quat = tuple(float(v) for v in q)  # type: ignore[assignment]
                if "ortho_scale" in cam:
                    self._vp_scene.ortho_scale = max(0.5, float(cam["ortho_scale"]))
                t = cam.get("target")
                if isinstance(t, list) and len(t) == 3:
                    self._vp_scene.target = np.asarray([float(v) for v in t], dtype=np.float64)
                self._use_interactive_cam = True
                self.viewport.mark_geometry_dirty()
                self.viewport.update()
                self.viewport._overlay.update()
            self._record_history_snapshot()
            if trigger_preview:
                self._request_blender_preview()
        self._flash_status("Applied figure recipe")

    def dropEvent(self, event: Any) -> None:
        urls = event.mimeData().urls()
        paths = [u.toLocalFile() for u in urls if u.isLocalFile()]
        struct_paths: list[Path] = []
        style_paths: list[Path] = []
        view_paths: list[Path] = []
        recipe_paths: list[Path] = []
        for raw in paths:
            p = Path(raw).expanduser()
            if not p.is_file():
                continue
            kind = classify_dropped_file(p)
            if kind == "view":
                view_paths.append(p)
            elif kind == "style":
                style_paths.append(p)
            elif kind == "recipe":
                recipe_paths.append(p)
            else:
                struct_paths.append(p)

        if struct_paths:
            sp_str = str(style_paths[-1]) if style_paths else None
            vp_str = str(view_paths[-1]) if view_paths else None
            self.entry_output.setText(str(struct_paths[-1].with_suffix(".png")))
            self.open_path(str(struct_paths[-1]), style_override=sp_str, view_override=vp_str)
            if recipe_paths:
                try:
                    rdata = json.loads(recipe_paths[-1].read_text(encoding="utf-8"))
                    self.apply_figure_recipe(rdata, trigger_preview=True)
                except Exception as exc:
                    self._append_log(f"Recipe warning: {exc}")
            return

        if recipe_paths:
            try:
                rdata = json.loads(recipe_paths[-1].read_text(encoding="utf-8"))
                self.apply_figure_recipe(rdata, trigger_preview=True)
            except Exception as exc:
                self._append_log(f"Recipe load failed: {exc}")
            return

        changed = False
        if style_paths:
            self._select_style_value(str(style_paths[-1]))
            self._explicit_style_active = True
            raw_st = self._resolve_raw_style_dict()
            syms = self._structure_cache.get("symbols", []) if self._structure_cache else []
            sl = self._structure_cache.get("site_labels") if self._structure_cache else None
            self._apply_loaded_style_state(raw_st, syms=syms, site_labels=sl, is_explicit_style=True)
            changed = True
        if view_paths:
            self._view_file_value = str(view_paths[-1])
            self._use_interactive_cam = False
            self._apply_loaded_view_state(self._view_file_value)
            changed = True
        if changed and self._structure_cache is not None:
            self._rebuild_viewport(reset_camera=not self._use_interactive_cam, trigger_preview=True)

    def closeEvent(self, event: Any) -> None:
        self._closing = True
        for tmr_attr in ("_key_preview_timer", "_inspect_debounce", "_traj_play_timer"):
            tmr = getattr(self, tmr_attr, None)
            if tmr is not None:
                try:
                    tmr.stop()
                except Exception:
                    pass
        if self._prompt_missing_blender:
            self.save_session_to()
        self._ai_login_watch_id += 1
        if hasattr(self, "welcome_widget") and hasattr(self.welcome_widget, "_timer"):
            self.welcome_widget._timer.stop()
        if hasattr(self, "_welcome_cycles_worker"):
            try:
                self._welcome_cycles_worker.stop()
            except Exception:
                pass
        if self._active_render_proc is not None and self._active_render_proc.poll() is None:
            try:
                self._active_render_proc.kill()
            except Exception:
                pass
        try:
            self._preview_worker.stop()
        except Exception:
            pass
        try:
            self._preview_tmp_dir.cleanup()
        except Exception:
            pass
        for tmp_p in self._temp_view_files:
            try:
                tmp_p.unlink(missing_ok=True)
            except Exception:
                pass
        if hasattr(self, "viewport") and self.viewport is not None:
            try:
                self.viewport.cleanup_gl()
                if self.viewport.parent() is None:
                    self.viewport.close()
            except Exception:
                pass
        super().closeEvent(event)
