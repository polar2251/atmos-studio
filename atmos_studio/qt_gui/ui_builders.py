"""UI layout builders, welcome screen, dialogs, and icon helpers."""

from __future__ import annotations

import copy
import html
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
from typing import Any
import webbrowser

import numpy as np
from PySide6.QtCore import (
    QAbstractListModel,
    QAbstractTableModel,
    QEasingCurve,
    QEvent,
    QItemSelection,
    QItemSelectionModel,
    QModelIndex,
    QObject,
    QPoint,
    QPointF,
    QPropertyAnimation,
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
    QDoubleValidator,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
    QTextCursor,
    QValidator,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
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
    QTableView,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from atmos_studio import __version__ as _ATMOS_VERSION
from atmos_studio.cli import _collect_style_files
from atmos_studio.convert import infer_export_format, STRUCTURE_EXPORT_FORMATS
from atmos_studio.core.color_by import COLOR_BY_COLORMAPS
from atmos_studio.core.pipeline import PipelineStep
from atmos_studio.core.semantic_query import query_atoms
from atmos_studio.core.topology import BondRules
from atmos_studio.finishes import FINISHES
from atmos_studio.core import (
    build_bug_report_payload,
    DEFAULT_ISO_ALPHA,
    DEFAULT_ISO_NEG_COLOR,
    DEFAULT_ISO_POS_COLOR,
    extract_input_path,
    format_profile_prompt_block,
    ISO_STYLES,
    JOURNAL_PRESETS,
    load_research_profile,
    MAX_PROFILE_PROMPT_CHARS,
    normalize_research_profile,
    parse_cycles_sample_progress,
    PROFILE_FIELD_MAX_CHARS,
    REPORT_EMAIL,
    reset_learned_preferences,
    save_research_profile,
    summarize_learned_preferences,
)
from atmos_studio.qt_gui.pipeline_panel import PipelineStackPanel
from atmos_studio.qt_gui.agent_split_controller import VISION_MODE_ITEMS
from atmos_studio.qt_gui.document_tabs import MAX_OPEN_DOCS
from atmos_studio.qt_gui.layer_workspace import (
    LayerConfig,
    LayerHeaderBar,
    LayerToolCard,
    LayerWorkspaceState,
    MAX_LAYER_TABS,
    ToolCatalogWidget,
    TOOL_BY_KEY,
    TOOL_CATALOG,
    TOP_BAR_ADD_LAYER_ID,
    TOP_BAR_LAYER_IDS,
    TOP_BAR_VIEW_ID as LAYER_VIEW_ID,
    load_layer_workspace,
    resolve_feature_tool,
    save_layer_workspace,
)
from atmos_studio.qt_gui.inspector_modules import (
    BUILTIN_PRESETS,
    BUILTIN_PRESET_BY_KEY,
    DEFAULT_PRESET_KEY,
    DeckConfig,
    InspectorLayoutState,
    MAX_CUSTOM_DECKS,
    MODULE_BY_KEY,
    MODULE_CATALOG,
    MODULE_TO_ROLE_INDEX,
    ModuleManagerPopover,
    PresetSpec,
    ROLE_TABS,
    ROLE_TAB_INDEX,
    ROLE_TAB_KEYS,
    TOP_BAR_ADD_DECK_ID,
    TOP_BAR_DECK_IDS,
    TOP_BAR_VIEW_ID,
    TOP_BAR_VISITOR_ID,
    VisitorHeaderBar,
    load_custom_presets,
    load_inspector_layout,
    module_choices_for_deck,
    resolve_feature_module,
    save_custom_presets,
    save_inspector_layout,
)
from atmos_studio.qt_gui.gl_viewport import (
    AtomicGLViewport,
    draw_checkerboard,
    draw_cover_pixmap,
    normalize_viewport_quality,
    pil_to_qpixmap,
)
from atmos_studio.qt_gui.theme import (
    apply_studio_theme,
    normalize_ui_scale,
    PALETTE,
    UI_SCALE_PRESETS,
    UI_SCALE_STEPS,
)
from atmos_studio.qt_gui.widgets import (
    AngleReadoutCard,
    AtomContextPopover,
    BackdropDotPicker,
    ClickToEditValueLabel,
    CollapsibleSection,
    DEFAULT_KEY_LIGHT_AZIMUTH,
    DEFAULT_KEY_LIGHT_ELEVATION,
    DocumentPillButton,
    FinishSpherePicker,
    HairlineDivider,
    KeyLightHemisphereWidget,
    PaletteSwatchPicker,
    ScopeHeaderLabel,
    SectionHeader,
    SegmentedControl,
    HairlineSlider,
    StyledComboBox,
    StyledDoubleSpinBox,
    StyledSpinBox,
    ToggleSwitch,
    TonalToggleChip,
    ToolRail,
    TopModeBar,
    VectorIconButton,
)
from atmos_studio.viewport3d import atom_label, direction_to_quat, quat_to_axes, ViewportScene
from atmos_studio.qt_gui.state_history import FACTORY_DEFAULTS


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


N_WELCOME_FRAMES = 48

# Inspector QTabWidget pages: 0 = View (core), 1..MAX_LAYER_TABS = Layer 1..Layer N.
PAGE_KEYS: tuple[str, ...] = ("view", *(f"layer_{i}" for i in range(1, 1 + MAX_LAYER_TABS)))
LENS_KEYS: tuple[str, ...] = PAGE_KEYS
TAB_KEYS: tuple[str, ...] = PAGE_KEYS
TOP_BAR_TAB_KEYS: tuple[str, ...] = ("view", "layer_1")
# The Studio Agent is an independent floating window, not an inspector page; tab-style requests open that window.
AGENT_PANEL_KEY = "agent"
TAB_KEY_ALIASES: dict[str, str] = {
    "scene": "view",
    "display": "view",
    "appearance": "view",
    "dev": "view",
    "examples": "view",
    "pipeline": "layer_1",
    "build": "layer_1",
    "structure": "layer_1",
    "analyze": "layer_1",
    "studio": "layer_1",
    "deck_1": "layer_1",
    "deck_2": "layer_2",
    "visitor": "layer_1",
    "ai": AGENT_PANEL_KEY,
    "assist": AGENT_PANEL_KEY,
}
# Kept for compatibility; Studio Agent now opens as an independent floating OS window.
AGENT_DOCK_WIDE_MIN_WIDTH = 1440


class StudioAgentWindow(QFrame):
    """Independent movable, resizable, minimizable floating Studio Agent window (never captured in renders)."""

    closed_by_user = Signal()

    def __init__(self, parent: QWidget | None = None, *, host_window: Any = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setObjectName("AgentDock")
        self.setWindowTitle("ATMOS — Studio Agent")
        self.setMinimumSize(320, 108)
        self._host_window = host_window
        self._compact = True
        self._expanded_size = QSize(410, 560)
        self._compact_w = 410
        self._body_widget: QWidget | None = None
        self._toggle_btn: QPushButton | None = None
        self._positioned_once = False

    def attach_sections(self, body: QWidget, toggle_btn: QPushButton) -> None:
        self._body_widget = body
        self._toggle_btn = toggle_btn
        self.set_compact(True, resize_window=True)

    @property
    def is_compact(self) -> bool:
        return self._compact

    def _available_screen_rect(self, ref_widget: QWidget | None = None) -> Any:
        scr = None
        for cand in (ref_widget, self._host_window, self):
            if cand is not None and hasattr(cand, "screen"):
                scr = cand.screen()
                if scr is not None:
                    break
        if scr is None:
            scr = QApplication.primaryScreen()
        return scr.availableGeometry() if scr is not None else None

    def _clamp_geometry_to_screen(self, ref_widget: QWidget | None = None) -> None:
        avail = self._available_screen_rect(ref_widget)
        if avail is None:
            return
        w = min(self.width(), max(320, avail.width() - 24))
        h = min(self.height(), max(108, avail.height() - 48))
        if w != self.width() or h != self.height():
            self.resize(w, h)
        x = max(avail.left() + 8, min(self.x(), avail.right() - w - 8))
        y = max(avail.top() + 8, min(self.y(), avail.bottom() - h - 8))
        if x != self.x() or y != self.y():
            self.move(x, y)

    def set_compact(self, compact: bool, *, resize_window: bool = True) -> None:
        want = bool(compact)
        is_normal = self.isVisible() and not (
            self.windowState() & (Qt.WindowState.WindowMaximized | Qt.WindowState.WindowMinimized)
        )
        if not self._compact and want and is_normal:
            ng = self.normalGeometry()
            if ng.height() > 180:
                self._expanded_size = QSize(max(340, ng.width()), max(360, ng.height()))
        self._compact = want
        if self._body_widget is not None:
            self._body_widget.setVisible(not want)
        if self._toggle_btn is not None:
            self._toggle_btn.setText("Expand ▾" if want else "Compact ▴")
            self._toggle_btn.setToolTip(
                "Expand full Studio Agent chat, Guide, Ref, and Account settings"
                if want
                else "Collapse back to a small floating prompt bar"
            )
        if resize_window:
            if want:
                if is_normal:
                    self._compact_w = max(340, self.normalGeometry().width())
                self.setMaximumHeight(168)
                self.resize(self._compact_w, 118)
            else:
                self.setMaximumHeight(16777215)
                self.resize(self._expanded_size)
            if self.isVisible():
                self._clamp_geometry_to_screen()

    def position_near(self, host: QWidget) -> None:
        if self._positioned_once or not host.isVisible():
            return
        self._positioned_once = True
        geo = host.frameGeometry()
        x = geo.right() - self.width() - 28
        y = geo.top() + 84
        avail = self._available_screen_rect(host)
        if avail is not None:
            x = max(avail.left() + 8, min(x, avail.right() - self.width() - 8))
            y = max(avail.top() + 8, min(y, avail.bottom() - self.height() - 8))
        self.move(x, y)

    def keyPressEvent(self, event: Any) -> None:  # type: ignore[override]
        host = self._host_window
        mods = event.modifiers()
        key = event.key()
        if host is not None:
            if bool(mods & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_L:
                host.toggle_agent_panel(False)
                event.accept()
                return
            if bool(mods & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_Z:
                if bool(mods & Qt.KeyboardModifier.ShiftModifier):
                    host.redo()
                else:
                    host.undo()
                event.accept()
                return
            if bool(mods & Qt.KeyboardModifier.ControlModifier) and key == Qt.Key.Key_Y:
                host.redo()
                event.accept()
                return
            if key == Qt.Key.Key_Escape and getattr(host, "has_agent_edit_proposal", False):
                host.reject_agent_edit_proposal()
                event.accept()
                return
            if (
                key in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and not (mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier))
                and getattr(host, "has_agent_edit_proposal", False)
                and not host._focus_is_text_input()
            ):
                host.accept_agent_edit_proposal()
                event.accept()
                return
        super().keyPressEvent(event)

    def closeEvent(self, event: Any) -> None:  # type: ignore[override]
        event.accept()
        self.closed_by_user.emit()


def normalize_tab_key(name: Any) -> str:
    """Map a page key, legacy alias, or page index to a ``PAGE_KEYS`` entry (fallback ``"view"``).

    Agent requests (``"agent"``, ``"ai"``, ``"assist"``) return ``AGENT_PANEL_KEY`` because the
    Studio Agent lives in its own floating window rather than on an inspector page.
    """
    if isinstance(name, int) and not isinstance(name, bool):
        return PAGE_KEYS[name] if 0 <= name < len(PAGE_KEYS) else "view"
    key = str(name or "").strip().lower()
    key = TAB_KEY_ALIASES.get(key, key)
    if key == AGENT_PANEL_KEY or key in PAGE_KEYS:
        return key
    return "view"


_PAIR_CUTOFF_RE = re.compile(r"^\s*([A-Za-z]{1,3})\s*-\s*([A-Za-z]{1,3})\s*:\s*(.+?)\s*$")


def parse_pair_cutoffs(text: str) -> dict[str, list[float]]:
    """Parse ``"Mn-O: 1.5..2.3, Li-O: ..2.4, C-H: 1.2"`` into ``BondRules.pair_cutoffs`` input.

    Each comma/semicolon separated entry is ``A-B: min..max``, ``A-B: ..max`` (min 0) or ``A-B: max``.
    Raises ``ValueError`` naming the malformed entry; range sanity is checked by ``BondRules``.
    """
    out: dict[str, list[float]] = {}
    for raw in re.split(r"[,;]", str(text or "")):
        entry = raw.strip()
        if not entry:
            continue
        m = _PAIR_CUTOFF_RE.match(entry)
        if m is None:
            raise ValueError(f"Pair cutoff {entry!r} must look like 'Mn-O: 1.5..2.3'")
        a, b, rng = m.group(1).capitalize(), m.group(2).capitalize(), m.group(3)
        lo_txt, sep, hi_txt = rng.partition("..")
        try:
            if sep:
                lo = float(lo_txt) if lo_txt.strip() else 0.0
                hi = float(hi_txt)
            else:
                lo, hi = 0.0, float(rng)
        except ValueError:
            raise ValueError(f"Pair cutoff {entry!r} needs numeric distances in Å, e.g. 'Mn-O: 1.5..2.3'") from None
        out[f"{a}-{b}"] = [lo, hi]
    return out


def format_pair_cutoffs(pairs: dict[tuple[str, str], tuple[float, float]]) -> str:
    """Inverse of :func:`parse_pair_cutoffs` for ``BondRules.pair_cutoffs``."""
    parts: list[str] = []
    for (a, b), (lo, hi) in sorted(pairs.items()):
        rng = f"..{hi:g}" if lo == 0.0 else f"{lo:g}..{hi:g}"
        parts.append(f"{a}-{b}: {rng}")
    return ", ".join(parts)


_DEV_SAMPLE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("li2mno3_specimen", "Li2MnO3 · Polyhedra", "dilab_specimens/01_li2mno3_c2m/01_li2mno3_c2m.extxyz", "Cathode specimen (.style + .view, MnO6 polyhedra & site colors)"),
    ("co_pt111_chgdiff", "CO/Pt(111) · Δρ", "dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube", "CO/Pt(111) volumetric Δρ (+/-) isosurface + Bokeh DOF"),
    ("co_pt111_mlip_forces", "CO/Pt(111) · Forces", "dilab_specimens/05_co_pt111_mlip_forces/05_co_pt111_mlip_forces.extxyz", "CO/Pt(111) MLIP 3D force vector arrows"),
    ("con4_sac", "Co-N4 SAC · Emitter", "dilab_specimens/03_con4_graphene_sac/03_con4_graphene_sac.extxyz", "Co-N4 graphene optical atom light emitter & halo"),
    ("neb_diffusion", "NEB Trajectory (5f)", "05_neb_diffusion_5frames.xyz", "5-frame O/Ag(111) NEB diffusion trajectory + depth fog"),
    ("lips_md", "Li-P-S MD · Synthesis", "dilab_specimens/02_lips_synthesis_md/02_lips_synthesis_md.extxyz", "Amorphous Li-P-S solid electrolyte MD (.style + .view, depth fog)"),
)

_LEGACY_SAMPLE_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("cu_bulk", "Cu Bulk · Cutaway", "fcc_cu_bulk.cif", "FCC Cu bulk cutaway Z-slice, Z-depth fade & metallic VdW"),
    ("water_box", "Water Box", "water_box.xyz", "Liquid water box (H-Bonds & VdW)"),
    ("co_pt111", "CO / Pt(111)", "co_on_pt111.vasp", "CO adsorption on Pt(111) slab"),
    ("ch3oh_cu111", "CH3OH / Cu(111)", "01_adsorbate_spotlight_CH3OH_Cu111.vasp", "Methanol on Cu(111) spotlight"),
    ("hbond_ring", "H-Bond Ring", "02_hbond_ring_water_ammonia.xyz", "Water-ammonia H-bond network"),
    ("batio3_perovskite", "BaTiO3 Crystal", "04_perovskite_BaTiO3_2x2x2.cif", "BaTiO3 2x2x2 (TiO6 polyhedra)"),
    ("mos2_hex", "MoS2 Hexagonal", "06_tilted_hexagonal_MoS2_3x3.cif", "2D MoS2 tilted hexagonal slab"),
    ("fe_forces_mag", "Fe-O Forces", "", "Octahedral FeO6 cluster with forces & magmoms"),
)


def add_finish_combo_items(combo: QComboBox) -> None:
    """Append finish titles: the eight gallery finishes, a separator, then the non-gallery finishes."""
    specs = list(FINISHES.values())
    combo.addItems([s.title for s in specs if s.in_gallery])
    extra = [s.title for s in specs if not s.in_gallery]
    if extra:
        combo.insertSeparator(combo.count())
        combo.addItems(extra)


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
    "vector_norm": "median",
    "vector_anchor": "tail",
    "vector_colormap": "none",
    "vector_color": "",
    "vector_min_norm": 0.001,
    "vector_max_len": 3.5,
    "vector_shaft_radius": None,
    "vector_head_radius": None,
    "vector_head_fraction": 0.28,
    "vector_vmin": None,
    "vector_vmax": None,
    "palette": "jmol",
    "texture": "Studio",
}


_DEV_SAMPLE_PRESETS: dict[str, dict[str, Any]] = {
    "cu_bulk": {
        "summary": "VdW · Metallic · Z-Fade · Slice Z=65% · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Van der Waals", "bonds": "none", "texture": "Metallic", "z_depth_fade": True, "slice_mode": "z", "slice_depth": 0.65},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "water_box": {
        "summary": "VdW · Glossy · H-Bonds · Depth Fog · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Van der Waals", "bonds": "none", "texture": "Glossy", "show_hbonds": True, "depth_fog": True},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "co_pt111": {
        "summary": "Ball & Stick (Auto/Bicolor) · Side View · Zoom 1.25× · Bokeh O",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "bond_color": "bicolor"},
            {"action": "set_camera", "preset": "side-oblique", "zoom": 1.25},
            {"action": "set_dof", "enabled": True, "focus_elements": ["O"], "blur": 0.55},
        ],
    },
    "ch3oh_cu111": {
        "summary": "Adsorbate Spotlight · Ball & Stick · H-Bonds · Bokeh",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "bond_color": "bicolor", "show_hbonds": True},
            {"action": "select_atoms", "mode": "spotlight"},
            {"action": "set_dof", "enabled": True, "focus_elements": ["O"], "blur": 0.5},
        ],
    },
    "hbond_ring": {
        "summary": "Ball & Stick · Glossy · H-Bonds · No Cell · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "texture": "Glossy", "show_hbonds": True, "show_cell": False},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "batio3_perovskite": {
        "summary": "Ball & Stick · Polyhedra (TiO6, α=36%) · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "show_polyhedra": True, "poly_alpha": 0.36},
            {"action": "set_polyhedra", "enabled": True, "centers": ["Ti"], "ligands": ["O"], "alpha": 0.36},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "mos2_hex": {
        "summary": "Ball & Stick · Top c* · Lattice (a,b,c) · Tol Palette",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "palette": "tol_muted", "show_cell_vectors": True},
            {"action": "set_camera", "preset": "c*"},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "neb_diffusion": {
        "summary": "Hybrid VdW Ag(111) + B&S O · Dynamic Bonds · Studio · Depth Fog · 5-Frame Trajectory",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Van der Waals", "bonds": "auto", "texture": "Studio", "show_cell": True, "depth_fog": True},
            {"action": "set_display", "elements": ["O"], "atom_style": "Ball and Stick"},
            {"action": "set_camera", "preset": "side-oblique"},
            {"action": "set_dof", "enabled": False},
        ],
    },
    "li2mno3_specimen": {
        "summary": "Companion (.style+.view) · Site Colors · MnO6 Polyhedra · Legend",
        "actions": [
            {"action": "set_display", "slice_mode": "none", "z_colormap": "none", "z_depth_fade": False, "vectors": "none", "show_legend": True},
        ],
    },
    "co_pt111_chgdiff": {
        "summary": "Hybrid VdW Pt(111) + B&S CO · Dual Δρ Isosurface (+/-) · Bokeh DOF · Legend",
        "actions": [
            {"action": "set_display", "slice_mode": "none", "z_colormap": "none", "z_depth_fade": False, "vectors": "none", "show_legend": True},
            {"action": "set_display", "elements": ["C", "O"], "atom_style": "Ball and Stick"},
        ],
    },
    "co_pt111_mlip_forces": {
        "summary": "Hybrid VdW Pt(111) + B&S CO · 3D MLIP Force Vectors · Legend",
        "actions": [
            {"action": "set_display", "slice_mode": "none", "z_colormap": "none", "z_depth_fade": False, "show_legend": True},
            {"action": "set_display", "elements": ["C", "O"], "atom_style": "Ball and Stick"},
        ],
    },
    "lips_md": {
        "summary": "Companion (.style+.view) · Depth Fog · Legend",
        "actions": [
            {"action": "set_display", "slice_mode": "none", "z_colormap": "none", "z_depth_fade": False, "vectors": "none", "depth_fog": True, "show_legend": True},
        ],
    },
    "con4_sac": {
        "summary": "Companion (.style+.view) · Co Emitter Halo · Legend",
        "actions": [
            {"action": "set_display", "slice_mode": "none", "z_colormap": "none", "z_depth_fade": False, "vectors": "none", "show_legend": True},
        ],
    },
    "fe_forces_mag": {
        "summary": "Ball & Stick · 3D Force Vectors (1.2×) · FeO6 Octahedron · Legend",
        "actions": [
            {**_DEV_DISPLAY_RESET, "atom_style": "Ball and Stick", "bonds": "auto", "vectors": "forces", "vector_scale": 1.2, "show_polyhedra": True, "poly_alpha": 0.32},
            {"action": "set_polyhedra", "enabled": True, "centers": ["Fe"], "ligands": ["O"], "alpha": 0.32},
            {"action": "set_dof", "enabled": False},
        ],
    },
}


DEFAULT_FAVORITE_TOOLBAR_IDS: tuple[str, ...] = (
    "cam_a",
    "cam_b",
    "cam_c",
    "cam_iso",
    "cam_fit",
)

# (tool_id, label, category, tooltip, checkable_widget_attr_or_None)
FAVORITE_TOOLBAR_CATALOG: tuple[tuple[str, str, str, str, str | None], ...] = (
    ("cam_a", "a", "Camera", "Align camera along a axis", None),
    ("cam_b", "b", "Camera", "Align camera along b axis", None),
    ("cam_c", "c", "Camera", "Align camera along c axis", None),
    ("cam_a_star", "a*", "Camera", "Look down reciprocal a* (normal to the bc lattice plane)", None),
    ("cam_b_star", "b*", "Camera", "Look down reciprocal b* (normal to the ac lattice plane)", None),
    ("cam_c_star", "c*", "Camera", "Look down reciprocal c* (normal to the ab plane, e.g. slab surface)", None),
    ("cam_iso", "ISO", "Camera", "Isometric camera view", None),
    ("cam_side", "Side", "Camera", "Side oblique camera view", None),
    ("cam_fit", "Fit", "Camera", "Fit view to structure (R)", None),
    ("cam_align", "[uvw]", "Camera", "Align camera along a lattice direction [uvw] or normal to a plane (hkl)", None),
    ("toggle_atom_style", "Space/B&S", "Display", "Toggle Space-Filling / Ball & Stick", None),
    ("toggle_cell", "Cell", "Display", "Toggle Crystal Lattice", "chk_show_cell"),
    ("toggle_poly", "Poly", "Display", "Toggle Coordination Polyhedra", "chk_polyhedra"),
    ("toggle_vectors", "Vectors", "Display", "Toggle 3D Atomic Vector Arrows", None),
    ("toggle_isosurface", "Isosurface", "Display", "Toggle Volumetric Isosurface", "chk_iso_enabled"),
    ("toggle_hbonds", "H-Bonds", "Display", "Toggle Hydrogen Bonds", "chk_hbonds"),
    ("toggle_bokeh", "Bokeh", "Display", "Toggle Depth of Field (Bokeh)", "chk_dof"),
    ("toggle_fog", "Fog", "Display", "Toggle Depth Fog", "chk_depth_fog"),
    ("toggle_axes", "Axes", "Overlays", "Toggle Reference Axes", "chk_show_axes"),
    ("toggle_scale", "Scale", "Overlays", "Toggle Scale Bar (Å)", "chk_scale_bar"),
    ("toggle_legend", "Legend", "Overlays", "Toggle Composition Legend", "chk_show_legend"),
    ("toggle_labels", "Labels", "Overlays", "Toggle Atom Labels", "chk_labels"),
    ("act_copy", "Copy", "Actions", "Copy Image (Ctrl+C)", None),
    ("act_render", "Render", "Actions", "Render High-Res PNG (Ctrl+R)", None),
    ("act_undo", "Undo", "Actions", "Undo (Ctrl+Z)", None),
    ("act_inspector", "Panel", "Actions", "Show / Hide Right Inspector (Tab)", None),
)
class _OptionalFiniteFloatValidator(QValidator):
    """Validator accepting empty/whitespace strings ('Auto') or finite floats while rejecting NaN/Inf."""

    def validate(self, text: str, pos: int) -> tuple[QValidator.State, str, int]:
        s = str(text or "").strip()
        if not s:
            return (QValidator.State.Acceptable, text, pos)
        low = s.lower()
        if low in ("+", "-", ".", "+.", "-."):
            return (QValidator.State.Intermediate, text, pos)
        if low.endswith(("e", "e+", "e-")):
            prefix = low[:-1] if low.endswith("e") else low[:-2]
            if prefix in ("+", "-", ".", "+.", "-."):
                return (QValidator.State.Intermediate, text, pos)
            try:
                pv = float(prefix)
                if math.isfinite(pv):
                    return (QValidator.State.Intermediate, text, pos)
            except (TypeError, ValueError, OverflowError):
                pass
            return (QValidator.State.Invalid, text, pos)
        try:
            val = float(s)
        except (TypeError, ValueError, OverflowError):
            return (QValidator.State.Invalid, text, pos)
        if not math.isfinite(val):
            return (QValidator.State.Invalid, text, pos)
        return (QValidator.State.Acceptable, text, pos)

    def fixup(self, text: str) -> str:
        return str(text or "").strip()


_FAVORITE_TOOL_MAP: dict[str, tuple[str, str, str, str, str | None]] = {
    entry[0]: entry for entry in FAVORITE_TOOLBAR_CATALOG
}


class _FavoritesPopover(QFrame):
    """Multi-select, drag-and-drop & ↑/↓ reorderable Favorites popover that auto-closes on outside click."""

    def __init__(
        self,
        owner: Any,
        parent: QWidget | None = None,
        *,
        focus_tool_id: str | None = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self._owner = owner
        self._syncing = False
        self._row_buttons: dict[str, tuple[QPushButton, QPushButton, QPushButton]] = {}
        self.tool_checks: dict[str, QCheckBox] = {}

        self.setObjectName("FavoritesPopover")
        self.setFixedWidth(346)
        self.setStyleSheet(
            "QFrame#FavoritesPopover {"
            "  background-color: #151A21;"
            "  border: 1px solid #2D3744;"
            "  border-radius: 10px;"
            "}"
            "QLabel#FavTitle { color: #E6EDF3; font-size: 13px; font-weight: 600; background: transparent; }"
            "QLabel#FavCount { color: #8B949E; font-size: 11px; background: transparent; }"
            "QLabel#FavSection { color: #8B949E; font-size: 11px; font-weight: 600; letter-spacing: 0.5px; background: transparent; }"
            "QLabel#FavCat { color: #8B949E; font-size: 11px; font-weight: 600; padding-top: 4px; background: transparent; }"
            "QLabel#FavEmpty { color: #6E7781; font-size: 11px; padding: 8px 4px; background: transparent; }"
            "QListWidget#FavActiveList {"
            "  background-color: #10151B;"
            "  border: 1px solid #232B36;"
            "  border-radius: 7px;"
            "  padding: 3px;"
            "  outline: none;"
            "}"
            "QListWidget#FavActiveList::item {"
            "  background: transparent;"
            "  border-radius: 5px;"
            "  margin: 1px 0px;"
            "}"
            "QListWidget#FavActiveList::item:hover {"
            "  background-color: rgba(82, 155, 151, 0.24);"
            "}"
            "QListWidget#FavActiveList::item:selected {"
            "  background-color: rgba(82, 155, 151, 0.34);"
            "}"
            "QScrollArea#FavCatalogScroll { background: transparent; border: 1px solid #232B36; border-radius: 7px; }"
            "QWidget#FavCatalogBody { background-color: #10151B; }"
            "QCheckBox#FavToolCheck { color: #D8E0E8; font-size: 12px; spacing: 7px; padding: 2px 4px; background: transparent; }"
            "QCheckBox#FavToolCheck:hover { color: #FFFFFF; background-color: rgba(82, 155, 151, 0.24); border-radius: 4px; }"
            "QPushButton#FavRowBtn {"
            "  background-color: transparent;"
            "  color: #9AA5B1;"
            "  border: 1px solid transparent;"
            "  border-radius: 4px;"
            "  font-size: 11px;"
            "  padding: 0px;"
            "}"
            "QPushButton#FavRowBtn:hover {"
            "  background-color: rgba(82, 155, 151, 0.28);"
            "  border: 1px solid #4E9794;"
            "  color: #FFFFFF;"
            "}"
            "QPushButton#FavRowBtn:disabled { color: #3D4652; }"
            "QPushButton#FavFooterBtn {"
            "  background-color: #1F2733;"
            "  color: #D0D7DE;"
            "  border: 1px solid #2E3846;"
            "  border-radius: 6px;"
            "  font-size: 11px;"
            "  padding: 4px 9px;"
            "}"
            "QPushButton#FavFooterBtn:hover { background-color: #314250; border: 1px solid #4E9794; color: #FFFFFF; }"
            "QPushButton#FavDoneBtn {"
            "  background-color: #2B8C9E;"
            "  color: #FFFFFF;"
            "  border: none;"
            "  border-radius: 6px;"
            "  font-size: 11px;"
            "  font-weight: 600;"
            "  padding: 4px 12px;"
            "}"
            "QPushButton#FavDoneBtn:hover { background-color: #34A1B5; }"
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        hdr_row.setSpacing(6)
        lbl_title = QLabel("Favorites Toolbar", self)
        lbl_title.setObjectName("FavTitle")
        self.lbl_count = QLabel("", self)
        self.lbl_count.setObjectName("FavCount")
        btn_close = QPushButton("×", self)
        btn_close.setObjectName("FavRowBtn")
        btn_close.setFixedSize(22, 22)
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.setToolTip("Close (or click outside)")
        btn_close.clicked.connect(self.close)
        hdr_row.addWidget(lbl_title)
        hdr_row.addWidget(self.lbl_count)
        hdr_row.addStretch(1)
        hdr_row.addWidget(btn_close)
        root.addLayout(hdr_row)

        sec_active = QLabel("ACTIVE ORDER  ·  DRAG OR ↑ ↓", self)
        sec_active.setObjectName("FavSection")
        root.addWidget(sec_active)

        self.active_list = QListWidget(self)
        self.active_list.setObjectName("FavActiveList")
        self.active_list.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self.active_list.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.active_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.active_list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.active_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.active_list.setSpacing(1)
        self.active_list.setMinimumHeight(88)
        self.active_list.setMaximumHeight(168)
        self.active_list.model().rowsMoved.connect(self._on_rows_moved)
        root.addWidget(self.active_list)

        self.lbl_empty = QLabel("No active tools — check items below to add", self)
        self.lbl_empty.setObjectName("FavEmpty")
        self.lbl_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_empty.hide()
        root.addWidget(self.lbl_empty)

        sec_catalog = QLabel("TOOLS  ·  MULTI-SELECT", self)
        sec_catalog.setObjectName("FavSection")
        root.addWidget(sec_catalog)

        scroll = QScrollArea(self)
        scroll.setObjectName("FavCatalogScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMaximumHeight(204)
        body = QWidget(scroll)
        body.setObjectName("FavCatalogBody")
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(8, 6, 8, 8)
        body_lay.setSpacing(3)

        by_cat: dict[str, list[tuple[str, str, str, str, str | None]]] = {}
        for entry in FAVORITE_TOOLBAR_CATALOG:
            by_cat.setdefault(entry[2], []).append(entry)
        for cat, items in by_cat.items():
            lbl_cat = QLabel(cat, body)
            lbl_cat.setObjectName("FavCat")
            body_lay.addWidget(lbl_cat)
            for tid, lbl, _cat, tip, _chk in items:
                cb = QCheckBox(f"{lbl}  —  {tip}", body)
                cb.setObjectName("FavToolCheck")
                cb.setCursor(Qt.CursorShape.PointingHandCursor)
                cb.toggled.connect(lambda checked, t_id=tid: self._on_check_toggled(t_id, checked))
                body_lay.addWidget(cb)
                self.tool_checks[tid] = cb
        body_lay.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll)

        foot = QHBoxLayout()
        foot.setContentsMargins(0, 2, 0, 0)
        foot.setSpacing(6)
        self.btn_reset_default = QPushButton("Reset Default", self)
        self.btn_reset_default.setObjectName("FavFooterBtn")
        self.btn_reset_default.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_default.clicked.connect(self._on_reset_default)

        self.btn_reset_pos = QPushButton("Reset Pos", self)
        self.btn_reset_pos.setObjectName("FavFooterBtn")
        self.btn_reset_pos.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset_pos.clicked.connect(self._on_reset_pos)

        self.btn_done = QPushButton("Done", self)
        self.btn_done.setObjectName("FavDoneBtn")
        self.btn_done.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_done.clicked.connect(self.close)

        foot.addWidget(self.btn_reset_default)
        foot.addWidget(self.btn_reset_pos)
        foot.addStretch(1)
        foot.addWidget(self.btn_done)
        root.addLayout(foot)

        self.refresh(select_tool_id=focus_tool_id)

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            event.accept()
            return
        super().keyPressEvent(event)

    def _on_check_toggled(self, tool_id: str, checked: bool) -> None:
        if self._syncing:
            return
        self._owner.toggle_favorite_tool(tool_id, bool(checked), persist=True)
        self.refresh(select_tool_id=tool_id if checked else None)

    def _move_tool(self, tool_id: str, delta: int) -> None:
        if self._owner.move_favorite_tool(tool_id, delta, persist=True):
            self.refresh(select_tool_id=tool_id)

    def _remove_tool(self, tool_id: str) -> None:
        self._owner.toggle_favorite_tool(tool_id, False, persist=True)
        self.refresh()

    def _on_reset_default(self) -> None:
        self._owner.set_favorite_toolbar_ids(list(DEFAULT_FAVORITE_TOOLBAR_IDS), persist=True)
        self.refresh()

    def _on_reset_pos(self) -> None:
        self._owner._reset_favorites_bar_position()

    def _on_rows_moved(self, *_args: Any) -> None:
        if self._syncing:
            return
        new_ids: list[str] = []
        for i in range(self.active_list.count()):
            it = self.active_list.item(i)
            tid = str(it.data(Qt.ItemDataRole.UserRole) or "").strip() if it is not None else ""
            if tid in _FAVORITE_TOOL_MAP and tid not in new_ids:
                new_ids.append(tid)
        cur_it = self.active_list.currentItem()
        sel_tid = str(cur_it.data(Qt.ItemDataRole.UserRole) or "").strip() if cur_it is not None else None
        self._owner.set_favorite_toolbar_ids(new_ids, persist=True)
        QTimer.singleShot(0, lambda t=sel_tid: self.refresh(select_tool_id=t))

    def refresh(self, *, select_tool_id: str | None = None) -> None:
        self._syncing = True
        try:
            active_ids = list(getattr(self._owner, "_favorite_toolbar_ids", list(DEFAULT_FAVORITE_TOOLBAR_IDS)))
            active_set = set(active_ids)
            self.lbl_count.setText(f"({len(active_ids)} active)")

            for tid, cb in self.tool_checks.items():
                cb.blockSignals(True)
                cb.setChecked(tid in active_set)
                cb.blockSignals(False)

            self.active_list.clear()
            self._row_buttons.clear()
            if not active_ids:
                self.active_list.hide()
                self.lbl_empty.show()
                return
            self.lbl_empty.hide()
            self.active_list.show()

            sel_row = -1
            n_active = len(active_ids)
            for idx, tid in enumerate(active_ids):
                entry = _FAVORITE_TOOL_MAP.get(tid)
                if entry is None:
                    continue
                _id, lbl, _cat, tip, _chk = entry
                item = QListWidgetItem(self.active_list)
                item.setData(Qt.ItemDataRole.UserRole, tid)
                item.setSizeHint(QSize(0, 28))

                row_w = QWidget(self.active_list)
                row_w.setStyleSheet("background: transparent;")
                rl = QHBoxLayout(row_w)
                rl.setContentsMargins(6, 2, 4, 2)
                rl.setSpacing(6)

                grip = QLabel("⋮⋮", row_w)
                grip.setStyleSheet("color: #626E7C; font-size: 11px; background: transparent;")
                grip.setFixedWidth(12)

                badge = QLabel(lbl, row_w)
                badge.setStyleSheet(
                    "background-color: #1F2833; color: #E6EDF3; border: 1px solid #303B4A;"
                    "border-radius: 4px; padding: 1px 6px; font-size: 11px; font-weight: 600;"
                )

                desc = QLabel(tip, row_w)
                desc.setStyleSheet("color: #9AA5B1; font-size: 11px; background: transparent;")
                desc.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

                btn_up = QPushButton("↑", row_w)
                btn_up.setObjectName("FavRowBtn")
                btn_up.setFixedSize(21, 21)
                btn_up.setEnabled(idx > 0)
                btn_up.setToolTip("Move earlier on toolbar")
                btn_up.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_up.clicked.connect(lambda _c=False, t_id=tid: self._move_tool(t_id, -1))

                btn_dn = QPushButton("↓", row_w)
                btn_dn.setObjectName("FavRowBtn")
                btn_dn.setFixedSize(21, 21)
                btn_dn.setEnabled(idx < n_active - 1)
                btn_dn.setToolTip("Move later on toolbar")
                btn_dn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_dn.clicked.connect(lambda _c=False, t_id=tid: self._move_tool(t_id, 1))

                btn_rm = QPushButton("×", row_w)
                btn_rm.setObjectName("FavRowBtn")
                btn_rm.setFixedSize(21, 21)
                btn_rm.setToolTip(f"Remove '{lbl}'")
                btn_rm.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_rm.clicked.connect(lambda _c=False, t_id=tid: self._remove_tool(t_id))

                rl.addWidget(grip)
                rl.addWidget(badge)
                rl.addWidget(desc, 1)
                rl.addWidget(btn_up)
                rl.addWidget(btn_dn)
                rl.addWidget(btn_rm)

                self.active_list.addItem(item)
                self.active_list.setItemWidget(item, row_w)
                self._row_buttons[tid] = (btn_up, btn_dn, btn_rm)
                if select_tool_id and tid == select_tool_id:
                    sel_row = idx

            if sel_row >= 0:
                self.active_list.setCurrentRow(sel_row)
        finally:
            self._syncing = False


class _DraggableFloatingPill(QFrame):
    """Draggable TradingView-style floating toolbar pill clamped inside its parent viewport."""

    position_changed = Signal(float, float)
    reset_position_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._dragging = False
        self._drag_origin_global = QPoint()
        self._drag_origin_pos = QPoint()
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        self.setStyleSheet("QFrame#FloatingPill { background: transparent; border: none; }")
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        rad = min(12.0, r.height() * 0.34)
        p.setBrush(QColor(20, 26, 34, 178))
        p.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        p.drawRoundedRect(r, rad, rad)
        p.end()

    def _begin_drag(self, global_pos: QPoint) -> None:
        self._dragging = True
        self._drag_origin_global = QPoint(global_pos)
        self._drag_origin_pos = self.pos()
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.raise_()

    def _move_drag(self, global_pos: QPoint) -> None:
        if not self._dragging:
            return
        parent = self.parentWidget()
        if parent is None:
            return
        delta = global_pos - self._drag_origin_global
        max_x = max(12, parent.width() - self.width() - 12)
        max_y = max(12, parent.height() - self.height() - 12)
        nx = max(12, min(max_x, self._drag_origin_pos.x() + delta.x()))
        ny = max(12, min(max_y, self._drag_origin_pos.y() + delta.y()))
        self.move(nx, ny)

    def _end_drag(self) -> None:
        if not self._dragging:
            return
        self._dragging = False
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        parent = self.parentWidget()
        if parent is None:
            return
        span_x = max(1, parent.width() - self.width())
        span_y = max(1, parent.height() - self.height())
        u = max(0.0, min(1.0, float(self.x()) / float(span_x)))
        v = max(0.0, min(1.0, float(self.y()) / float(span_y)))
        self.position_changed.emit(u, v)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._begin_drag(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        if self._dragging:
            self._move_drag(event.globalPosition().toPoint())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._move_drag(event.globalPosition().toPoint())
            self._end_drag()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self.reset_position_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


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
                if len(self._cache) >= _win_attr("N_WELCOME_FRAMES", N_WELCOME_FRAMES) * 6:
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
    ("/guide", "AI 제안 카드 (Grill-Me) 시작", "__ATMOS_CMD_GUIDE__"),
    ("/profile", "연구 프로필·지침 및 선호도 설정 열기", "__ATMOS_CMD_PROFILE__"),
    ("/query", "배위수·결함·표면층 시맨틱 원자 선택", "배위수가 6 미만인 금속 결함이나 흡착물 주변 2.8 Å 원자를 시맨틱 쿼리로 선택하고 강조해줘"),
    ("/compose", "다중 패널 저널 피겨 자동 합성", "현재 구조 또는 폴더/궤적에서 카메라를 통일해 (a)(b) 출판용 멀티패널 피겨를 만들어줘"),
    ("/polyhedra", "배위 다면체 켜기/꾸미기", "배위 다면체를 켜고 반투명 유리 질감과 모서리를 강조해줘"),
    ("/vectors", "3D 벡터 화살표 (힘/자기모멘트)", "원자별 3D 힘/자기모멘트 벡터 화살표를 켜고 크기와 컬러맵을 조절해줘"),
    ("/isosurface", "등치면(Isosurface) 시각화", "체적 데이터(.cube/CHGCAR) 양/음 등치면을 켜고 투명도와 색상을 설정해줘"),
    ("/validate", "스타일/뷰 스키마 v1.0 검증", "현재 .style.json / .view.json 스키마 v1.0 호환성을 검증해줘"),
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


class _PromptHistoryLineEdit(QPlainTextEdit):
    """Auto-growing multi-line prompt composer with word-wrap, Up/Down history, image paste, Ctrl+Z pass-through, and '/' slash menu."""

    returnPressed = Signal()
    image_pasted = Signal(object)

    def __init__(self, parent: QWidget | None = None, max_history: int = 100) -> None:
        super().__init__(parent)
        self.setObjectName("AgentPromptInput")
        self._max_history = max(1, int(max_history))
        self._history: list[str] = []
        self._hist_idx: int = 0
        self._draft: str = ""
        self._slash_popup: QListWidget | None = None
        self._min_h: int = 38
        self._max_h: int = 128
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setTabChangesFocus(False)
        self.document().setDocumentMargin(2.0)
        self.setFixedHeight(self._min_h)
        self.textChanged.connect(self._on_plain_text_changed)

    def text(self) -> str:
        return self.toPlainText()

    def setText(self, text: str) -> None:
        self.setPlainText(str(text or ""))
        self.end(False)
        self._sync_auto_height()

    def end(self, _mark: bool = False) -> None:
        cur = self.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        self.setTextCursor(cur)

    def _sync_auto_height(self) -> None:
        doc = self.document()
        vw = self.viewport().width()
        if vw > 20:
            doc.setTextWidth(float(vw))
        fm = self.fontMetrics()
        line_h = max(16, fm.lineSpacing())
        total_lines = 0
        blk = doc.begin()
        while blk.isValid():
            lay = blk.layout()
            n_l = lay.lineCount() if lay is not None and lay.lineCount() > 0 else 1
            total_lines += n_l
            blk = blk.next()
        total_lines = max(1, total_lines)
        chrome = 18
        target_h = max(self._min_h, min(self._max_h, total_lines * line_h + chrome))
        if self.height() != target_h:
            self.setFixedHeight(target_h)
            self.updateGeometry()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._sync_auto_height()

    def insertFromMimeData(self, source: Any) -> None:
        if source is not None and source.hasImage():
            img = source.imageData()
            if img is not None:
                self.image_pasted.emit(img)
                return
        super().insertFromMimeData(source)

    def _on_plain_text_changed(self) -> None:
        self._sync_auto_height()
        self._on_text_changed_for_slash(self.toPlainText())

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
            pop = QListWidget(None)
            pop.setWindowFlags(Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint)
            pop.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            pop.setObjectName("AgentSlashPopup")
            pop.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            pop.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            pop.hide()
            pop.itemClicked.connect(self._accept_slash_item)
            self.destroyed.connect(pop.deleteLater)
            self._slash_popup = pop
        return self._slash_popup

    def _resolve_main_window(self) -> Any:
        win = self.window()
        host = getattr(win, "_host_window", None) if win is not None else None
        return host if host is not None else win

    def _hide_slash_popup(self) -> None:
        if self._slash_popup is not None:
            self._slash_popup.hide()

    def _accept_slash_item(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        tpl = str(item.data(Qt.ItemDataRole.UserRole) or "")
        self._hide_slash_popup()
        if tpl == "__ATMOS_CMD_GUIDE__":
            self.setText("")
            win = self._resolve_main_window()
            if win is not None and hasattr(win, "_start_guided_grill_me"):
                win._start_guided_grill_me()
            return
        if tpl == "__ATMOS_CMD_PROFILE__":
            self.setText("")
            win = self._resolve_main_window()
            if win is not None and hasattr(win, "_show_research_profile_dialog"):
                win._show_research_profile_dialog()
            return
        if tpl:
            self.setText(tpl)
            self.end(False)
            self.setFocus()

    def _on_text_changed_for_slash(self, text: str) -> None:
        raw = str(text or "")
        if not raw.startswith("/") or " " in raw or "\n" in raw:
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

        w = max(290, min(self.width() + 56, 460))
        h = min(220, max(36, len(matches) * 26 + 8))
        gpos = self.mapToGlobal(QPoint(0, 0))
        gx = gpos.x()
        gy = gpos.y() - h - 4
        scr = self.screen() or QApplication.primaryScreen()
        if scr is not None:
            avail = scr.availableGeometry()
            if gy < avail.top() + 8:
                gy = self.mapToGlobal(QPoint(0, self.height())).y() + 4
            gx = max(avail.left() + 8, min(gx, avail.right() - w - 8))
            gy = max(avail.top() + 8, min(gy, avail.bottom() - h - 8))
        pop.setGeometry(gx, gy, w, h)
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

    def _cursor_on_first_line(self) -> bool:
        cur = self.textCursor()
        if cur.blockNumber() > 0:
            return False
        if self.document().blockCount() == 1 and cur.positionInBlock() >= len(cur.block().text()):
            return True
        lay = cur.block().layout()
        if lay is not None and lay.lineCount() > 1:
            line = lay.lineForTextPosition(cur.positionInBlock())
            return line.lineNumber() == 0
        return True

    def _cursor_on_last_line(self) -> bool:
        cur = self.textCursor()
        if cur.blockNumber() < self.document().blockCount() - 1:
            return False
        if self.document().blockCount() == 1 and cur.positionInBlock() >= len(cur.block().text()):
            return True
        lay = cur.block().layout()
        if lay is not None and lay.lineCount() > 1:
            line = lay.lineForTextPosition(cur.positionInBlock())
            return line.lineNumber() >= lay.lineCount() - 1
        return True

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

        if plain_mods and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            self.returnPressed.emit()
            return

        if plain_mods and key == Qt.Key.Key_Up and self._history and self._cursor_on_first_line():
            if self._hist_idx == len(self._history):
                self._draft = self.text()
            if self._hist_idx > 0:
                self._hist_idx -= 1
                self.setText(self._history[self._hist_idx])
                self.end(False)
            event.accept()
            return
        if plain_mods and key == Qt.Key.Key_Down and self._history and self._cursor_on_last_line():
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


class _AtomListModel(QAbstractTableModel):
    """Lightweight virtualized 4-column table model (Atom, Cartesian X/Y/Z or Fractional a/b/c) with element filter."""

    _CART_HEADERS = ("Atom ▾", "X (Å)", "Y (Å)", "Z (Å)")
    _FRAC_HEADERS = ("Atom ▾", "a", "b", "c")

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._symbols: list[str] = []
        self._positions: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._frac_positions: np.ndarray | None = None
        self._coord_mode: str = "cartesian"
        self._element_filter: str | None = None
        self._visible_indices: list[int] = []

    def _rebuild_visible_indices(self) -> None:
        n = min(len(self._symbols), len(self._positions))
        if self._element_filter:
            self._visible_indices = [i for i in range(n) if self._symbols[i] == self._element_filter]
        else:
            self._visible_indices = list(range(n))

    def set_atoms(self, symbols: list[str], positions: Any, cell: Any = None) -> None:
        self.beginResetModel()
        self._symbols = list(symbols)
        pos_arr = np.asarray(positions, dtype=np.float64)
        self._positions = pos_arr.reshape(-1, 3) if pos_arr.size else np.empty((0, 3), dtype=np.float64)
        self._frac_positions = None
        if cell is not None and self._positions.size:
            try:
                cell_arr = np.asarray(cell, dtype=np.float64).reshape(3, 3)
                det = float(np.linalg.det(cell_arr))
                if math.isfinite(det) and abs(det) > 1e-8:
                    self._frac_positions = self._positions @ np.linalg.inv(cell_arr)
            except Exception:
                self._frac_positions = None
        if self._element_filter and self._element_filter not in self._symbols:
            self._element_filter = None
        self._rebuild_visible_indices()
        self.endResetModel()

    def set_element_filter(self, symbol: str | None) -> str | None:
        clean = str(symbol).strip() if symbol else None
        if clean == self._element_filter:
            return clean
        self.beginResetModel()
        self._element_filter = clean
        self._rebuild_visible_indices()
        self.endResetModel()
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, 0)
        return clean

    def element_filter(self) -> str | None:
        return self._element_filter

    def element_counts(self) -> list[tuple[str, int]]:
        counts: dict[str, int] = {}
        order: list[str] = []
        n = min(len(self._symbols), len(self._positions))
        for sym in self._symbols[:n]:
            if sym not in counts:
                counts[sym] = 0
                order.append(sym)
            counts[sym] += 1
        return [(el, counts[el]) for el in order]

    def atom_index_for_row(self, row: int) -> int:
        if 0 <= row < len(self._visible_indices):
            return self._visible_indices[row]
        return -1

    def set_coord_mode(self, mode: str) -> str:
        norm = "fractional" if str(mode or "").strip().lower().startswith("frac") else "cartesian"
        if norm == self._coord_mode:
            return norm
        self._coord_mode = norm
        self.headerDataChanged.emit(Qt.Orientation.Horizontal, 0, 3)
        n = self.rowCount()
        if n > 0:
            self.dataChanged.emit(self.index(0, 1), self.index(n - 1, 3))
        return norm

    def coord_mode(self) -> str:
        return self._coord_mode

    def has_fractional(self) -> bool:
        return self._frac_positions is not None

    def clear(self) -> None:
        self.beginResetModel()
        self._symbols = []
        self._positions = np.empty((0, 3), dtype=np.float64)
        self._frac_positions = None
        self._element_filter = None
        self._visible_indices = []
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # type: ignore[override]
        if parent.isValid():
            return 0
        return len(self._visible_indices)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # type: ignore[override]
        if parent.isValid():
            return 0
        return 4

    def headerData(  # type: ignore[override]
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = int(Qt.ItemDataRole.DisplayRole),
    ) -> Any:
        if orientation == Qt.Orientation.Horizontal:
            hdrs = self._FRAC_HEADERS if self._coord_mode == "fractional" else self._CART_HEADERS
            if role == int(Qt.ItemDataRole.DisplayRole) and 0 <= section < 4:
                if section == 0 and self._element_filter:
                    return f"{self._element_filter} ({len(self._visible_indices)}) ▾"
                return hdrs[section]
            if role == int(Qt.ItemDataRole.TextAlignmentRole):
                if section == 0:
                    return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def data(self, index: QModelIndex, role: int = int(Qt.ItemDataRole.DisplayRole)) -> Any:  # type: ignore[override]
        if not index.isValid():
            return None
        row = index.row()
        col = index.column()
        if row < 0 or row >= len(self._visible_indices) or col < 0 or col >= 4:
            return None
        atom_idx = self._visible_indices[row]
        if role == int(Qt.ItemDataRole.DisplayRole):
            if col == 0:
                return atom_label(atom_idx, self._symbols[atom_idx])
            if self._coord_mode == "fractional":
                if self._frac_positions is None:
                    return "—"
                return f"{float(self._frac_positions[atom_idx, col - 1]):.4f}"
            return f"{float(self._positions[atom_idx, col - 1]):.2f}"
        if role == int(Qt.ItemDataRole.TextAlignmentRole):
            if col == 0:
                return int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None


class _AtomListView(QTableView):
    """Virtualized Excel-like ``QTableView`` (Atom ▾ | X/Y/Z or a/b/c) with element filter header menu."""

    element_select_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AtomCoordTable")
        self._model = _AtomListModel(self)
        self.setModel(self._model)
        self.setSelectionBehavior(QTableView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QTableView.SelectionMode.ExtendedSelection)
        self.setEditTriggers(QTableView.EditTrigger.NoEditTriggers)
        self.setShowGrid(True)
        self.setAlternatingRowColors(True)
        self.setWordWrap(False)
        self.setMouseTracking(True)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(26)
        self.verticalHeader().setMinimumSectionSize(22)
        hdr = self.horizontalHeader()
        hdr.setHighlightSections(False)
        hdr.setSectionsClickable(True)
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(44)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        for col in (1, 2, 3):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        hdr.sectionClicked.connect(self._on_header_section_clicked)

    def _on_header_section_clicked(self, section: int) -> None:
        if section != 0:
            return
        elem_counts = self._model.element_counts()
        if not elem_counts:
            return
        total_n = sum(c for _, c in elem_counts)
        cur_f = self._model.element_filter()
        menu = QMenu(self)
        act_all = menu.addAction(f"All ({total_n})")
        act_all.setCheckable(True)
        act_all.setChecked(cur_f is None)
        act_all.triggered.connect(lambda _c=False: self.set_element_filter(None))
        menu.addSeparator()
        for el, cnt in elem_counts:
            act_el = menu.addAction(f"{el} ({cnt})")
            act_el.setCheckable(True)
            act_el.setChecked(cur_f == el)
            act_el.triggered.connect(lambda _c=False, sym=el: self.set_element_filter(sym))
        menu.addSeparator()
        for el, cnt in elem_counts:
            act_sel = menu.addAction(f"Select {el} ({cnt})")
            act_sel.triggered.connect(lambda _c=False, sym=el: self.element_select_requested.emit(sym))
        hdr = self.horizontalHeader()
        pos = hdr.mapToGlobal(QPoint(hdr.sectionViewportPosition(0), hdr.height()))
        menu.exec(pos)

    def set_atoms(self, symbols: list[str], positions: Any, cell: Any = None) -> None:
        self._model.set_atoms(symbols, positions, cell=cell)

    def set_element_filter(self, symbol: str | None) -> str | None:
        selected = self.selected_rows()
        res = self._model.set_element_filter(symbol)
        self.set_selected_rows(selected)
        return res

    def element_filter(self) -> str | None:
        return self._model.element_filter()

    def set_coord_mode(self, mode: str) -> str:
        return self._model.set_coord_mode(mode)

    def coord_mode(self) -> str:
        return self._model.coord_mode()

    def has_fractional(self) -> bool:
        return self._model.has_fractional()

    def clear(self) -> None:
        self._model.clear()

    def count(self) -> int:
        return self._model.rowCount()

    def selected_rows(self) -> set[int]:
        sm = self.selectionModel()
        if sm is None:
            return set()
        out: set[int] = set()
        for idx in sm.selectedRows():
            ai = self._model.atom_index_for_row(idx.row())
            if ai >= 0:
                out.add(ai)
        return out

    def set_selected_rows(self, rows: set[int]) -> None:
        sm = self.selectionModel()
        if sm is None:
            return
        vis = self._model._visible_indices
        row_positions = [r_i for r_i, atom_i in enumerate(vis) if atom_i in rows]
        sel = QItemSelection()
        if row_positions:
            start = prev = row_positions[0]
            for r in row_positions[1:]:
                if r == prev + 1:
                    prev = r
                else:
                    sel.select(self._model.index(start, 0), self._model.index(prev, 3))
                    start = prev = r
            sel.select(self._model.index(start, 0), self._model.index(prev, 3))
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
        self.frame_idx = int(idx) % _win_attr("N_WELCOME_FRAMES", N_WELCOME_FRAMES)
        seg_len = max(1, _win_attr("N_WELCOME_FRAMES", N_WELCOME_FRAMES) // 4)
        s_idx = min(3, self.frame_idx // seg_len)
        az = math.radians(35.0 + self.frame_idx * (360.0 / _win_attr("N_WELCOME_FRAMES", N_WELCOME_FRAMES)))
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


_BOND_MODE_LABELS: dict[str, str] = {
    "none": "Off",
    "style": "From Style",
    "table": "Table",
    "auto": "Auto",
}
_BOND_COLOR_LABELS: dict[str, str] = {
    "style": "From Style",
    "bicolor": "By Element (Bicolor)",
    "single": "Single Color",
}
_STYLE_PRESET_LABELS: dict[str, str] = {
    "default": "Default",
    "studio": "Studio",
    "matte": "Matte",
    "ball_and_stick": "Ball & Stick",
}


def _format_bond_mode_label(raw: str) -> str:
    key = str(raw or "").strip().lower()
    return _BOND_MODE_LABELS.get(key, raw)


def _format_bond_color_label(raw: str) -> str:
    key = str(raw or "").strip().lower()
    return _BOND_COLOR_LABELS.get(key, raw)


def _format_style_choice_label(raw: str) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return "Default"
    low = txt.lower()
    if low in _STYLE_PRESET_LABELS:
        return _STYLE_PRESET_LABELS[low]
    if ("\\" in txt or "/" in txt or low.endswith(".json")):
        return Path(txt).name
    return txt


class _AgentChatLog(QTextEdit):
    """Read-only Studio Agent transcript with clean role-styled blocks and QPlainTextEdit API parity."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AgentChatLog")
        self.setReadOnly(True)
        self.setAcceptRichText(True)
        self.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        self.document().setDocumentMargin(6.0)

    def setLineWrapMode(self, mode: Any) -> None:  # type: ignore[override]
        if mode == QPlainTextEdit.LineWrapMode.WidgetWidth:
            super().setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        elif mode == QPlainTextEdit.LineWrapMode.NoWrap:
            super().setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        else:
            super().setLineWrapMode(mode)

    def _format_block_html(self, text: str) -> str:
        lines = str(text or "").splitlines()
        out_parts: list[str] = []
        for raw_ln in lines:
            ln = raw_ln.strip()
            if not ln:
                continue
            esc = html.escape(ln)
            if ln.startswith("You:"):
                body = html.escape(ln[4:].strip())
                out_parts.append(
                    '<div style="margin-top:7px; margin-bottom:2px; padding:5px 8px; '
                    'background-color:#19242E; border-radius:6px;">'
                    '<span style="color:#63B8B3; font-weight:600;">You:</span> '
                    f'<span style="color:#EDF2F7;">{body}</span></div>'
                )
            elif ln.startswith("Agent"):
                colon = ln.find(":")
                if colon > 0:
                    head = html.escape(ln[: colon + 1])
                    body = html.escape(ln[colon + 1 :].strip())
                    out_parts.append(
                        '<div style="margin-top:5px; margin-bottom:2px;">'
                        f'<span style="color:#93C5FD; font-weight:600;">{head}</span> '
                        f'<span style="color:#E2E8F0;">{body}</span></div>'
                    )
                else:
                    out_parts.append(f'<div style="color:#E2E8F0; margin-top:4px;">{esc}</div>')
            elif ln.startswith("[Diff:") or ln.startswith("[Auto-Director"):
                out_parts.append(
                    f'<div style="color:#8EA3B5; font-size:11px; margin-top:2px; margin-bottom:3px;">{esc}</div>'
                )
            elif ln.startswith("[Guide Me"):
                out_parts.append(
                    f'<div style="color:#63B8B3; font-size:11px; margin-top:5px;">{esc}</div>'
                )
            elif ln.startswith("[Error]") or ln.startswith("[Guide Me Error]"):
                out_parts.append(
                    f'<div style="color:#F4A39D; margin-top:5px;">{esc}</div>'
                )
            elif ln.startswith("[System]") or ln.startswith("[Agent request cancelled]"):
                out_parts.append(
                    f'<div style="color:#9AA8B4; font-size:11px; margin-top:4px;">{esc}</div>'
                )
            else:
                out_parts.append(f'<div style="color:#CBD5E1; margin-top:2px;">{esc}</div>')
        return "".join(out_parts)

    def appendPlainText(self, text: str) -> None:
        block_html = self._format_block_html(text)
        if not block_html:
            return
        cur = self.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        if self.toPlainText():
            cur.insertBlock()
        cur.insertHtml(block_html)
        self.setTextCursor(cur)
        self.ensureCursorVisible()


class _WelcomeScreen(QWidget):
    """Branded landing screen with hybrid live 3D emblem, direct Open/Recent entry, and backdrop modes."""

    sample_requested = Signal(str)
    open_requested = Signal()
    recent_requested = Signal(str)
    examples_requested = Signal(QWidget)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.backdrop_mode: str = "dark"
        self.dark_backdrop: bool = True
        self._ui_scale: float = 1.0
        self._custom_bg_pixmap: QPixmap | None = None
        self._custom_bg_is_dark: bool = True
        self._recent_buttons: list[QPushButton] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.addStretch(2)

        self.lbl_brand = QLabel("ATMOS  ·  Atomic Modeling Studio")
        self.lbl_brand.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_brand.setWordWrap(True)
        layout.addWidget(self.lbl_brand)

        self.lbl_title = QLabel("Welcome")
        self.lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.lbl_title)

        self.emblem_box = _WelcomeEmblemWidget(self)
        layout.addWidget(self.emblem_box, alignment=Qt.AlignmentFlag.AlignCenter)

        self.lbl_prompt = QLabel("Drag & drop a structure file anywhere, or open a file below")
        self.lbl_prompt.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_prompt.setWordWrap(True)
        layout.addWidget(self.lbl_prompt)

        self.lbl_formats = QLabel("CIF  ·  POSCAR  ·  XYZ  ·  CUBE  ·  CHGCAR  ·  LAMMPS  ·  JSON")
        self.lbl_formats.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_formats.setWordWrap(True)
        self.lbl_formats.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.lbl_formats)

        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        for lbl_w in (self.lbl_brand, self.lbl_prompt):
            lbl_w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        act_row = QHBoxLayout()
        act_row.setContentsMargins(0, 6, 0, 6)
        act_row.setSpacing(8)
        act_row.addStretch(1)
        self.btn_welcome_open = QPushButton("Open Structure...")
        self.btn_welcome_open.setProperty("primary", "true")
        self.btn_welcome_open.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_welcome_open.setToolTip("Open an atomic structure or volumetric file (Ctrl+O)")
        self.btn_welcome_open.clicked.connect(self.open_requested.emit)
        self.btn_welcome_examples = QPushButton("Examples ▾")
        self.btn_welcome_examples.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_welcome_examples.setToolTip("Load a built-in scientific specimen (Li2MnO3, CO/Pt(111), Co-N4 SAC, ...)")
        self.btn_welcome_examples.clicked.connect(lambda: self.examples_requested.emit(self.btn_welcome_examples))
        act_row.addWidget(self.btn_welcome_open)
        act_row.addWidget(self.btn_welcome_examples)
        act_row.addStretch(1)
        layout.addLayout(act_row)

        self.recent_host = QWidget(self)
        self.recent_host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        rec_outer = QHBoxLayout(self.recent_host)
        rec_outer.setContentsMargins(0, 2, 0, 4)
        rec_outer.setSpacing(6)
        rec_outer.addStretch(1)
        self.lbl_recent_hdr = QLabel("Recent:")
        rec_outer.addWidget(self.lbl_recent_hdr)
        self._recent_btn_row = QHBoxLayout()
        self._recent_btn_row.setContentsMargins(0, 0, 0, 0)
        self._recent_btn_row.setSpacing(4)
        rec_outer.addLayout(self._recent_btn_row)
        rec_outer.addStretch(1)
        self.recent_host.hide()
        layout.addWidget(self.recent_host)

        self.sample_buttons: dict[str, QPushButton] = {}

        self.lbl_cite = QLabel("Using ATMOS in a publication? Please cite Lee & Kang, Data Intelligence Lab @ Pusan National University")
        self.lbl_cite.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_cite.setWordWrap(True)
        self.lbl_cite.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout.addWidget(self.lbl_cite)

        layout.addStretch(3)
        self._apply_typography()

        self._timer = _win_attr("QTimer", QTimer)(self)
        self._timer.setInterval(65)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def set_recent_files(self, paths: list[str]) -> None:
        while self._recent_btn_row.count():
            item = self._recent_btn_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._recent_buttons = []
        valid = [str(p) for p in (paths or []) if str(p).strip()][:3]
        if not valid:
            self.recent_host.hide()
            return
        for raw_p in valid:
            name = Path(raw_p).name
            btn = QPushButton(name, self.recent_host)
            btn.setProperty("ghost", "true")
            btn.setProperty("compact", "true")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(raw_p)
            btn.clicked.connect(lambda _c=False, p=raw_p: self.recent_requested.emit(p))
            self._recent_btn_row.addWidget(btn)
            self._recent_buttons.append(btn)
        self.recent_host.show()

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._apply_typography()
        for btn in self.sample_buttons.values():
            f = QFont(btn.font())
            f.setPixelSize(max(10, round(13 * self._ui_scale)))
            btn.setFont(f)
            btn.updateGeometry()
        self.update()

    def _apply_typography(self) -> None:
        s = self._ui_scale
        brand_px = max(12, round(15 * s))
        title_px = max(30, round(42 * s))
        prompt_px = max(11, round(14 * s))
        formats_px = max(11, round(12 * s))
        cite_px = max(11, round(11.5 * s))
        display_fam = '"Gill Sans MT", "Gill Sans", "Segoe UI Variable Display", "SF Pro Display", sans-serif'
        if self.dark_backdrop:
            self.lbl_brand.setStyleSheet(
                f"font-family: {display_fam}; font-size: {brand_px}px; font-weight: 500; letter-spacing: 1.2px; color: {PALETTE['accent_text']};"
            )
            self.lbl_title.setStyleSheet(
                f"font-family: {display_fam}; font-size: {title_px}px; font-weight: 400; letter-spacing: 0.4px; color: {PALETTE['text']}; margin-bottom: 6px;"
            )
            self.lbl_prompt.setStyleSheet(f"font-size: {prompt_px}px; color: {PALETTE['text_muted']}; margin-top: 6px;")
            self.lbl_formats.setStyleSheet(f"font-size: {formats_px}px; color: #7D8B97; margin-bottom: 6px;")
            self.lbl_recent_hdr.setStyleSheet(f"font-size: {formats_px}px; color: {PALETTE['text_muted']};")
            self.lbl_cite.setStyleSheet(f"font-size: {cite_px}px; color: #7D8B97; margin-top: 10px;")
        else:
            self.lbl_brand.setStyleSheet(
                f"font-family: {display_fam}; font-size: {brand_px}px; font-weight: 500; letter-spacing: 1.2px; color: #245E5B;"
            )
            self.lbl_title.setStyleSheet(
                f"font-family: {display_fam}; font-size: {title_px}px; font-weight: 400; letter-spacing: 0.4px; color: #0F172A; margin-bottom: 6px;"
            )
            self.lbl_prompt.setStyleSheet(f"font-size: {prompt_px}px; color: #334155; margin-top: 6px;")
            self.lbl_formats.setStyleSheet(f"font-size: {formats_px}px; color: #475569; margin-bottom: 6px;")
            self.lbl_recent_hdr.setStyleSheet(f"font-size: {formats_px}px; color: #475569;")
            self.lbl_cite.setStyleSheet(f"font-size: {cite_px}px; color: #475569; margin-top: 10px;")

    def _tick(self) -> None:
        if not self.isVisible():
            return
        self.emblem_box.set_frame_index((self.emblem_box.frame_idx + 1) % _win_attr("N_WELCOME_FRAMES", N_WELCOME_FRAMES))

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if hasattr(self, "_timer") and not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, event: Any) -> None:
        if hasattr(self, "_timer") and self._timer.isActive():
            self._timer.stop()
        super().hideEvent(event)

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
        self._apply_typography()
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
        hint.setObjectName("HintLabel")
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


def format_export_summary_html(summary: dict[str, Any]) -> str:
    """Compact post-export notice: file, atom count, coordinate/type details, and PBC diagnostics."""
    esc = html.escape
    name = Path(str(summary.get("out_path", ""))).name
    lines = [
        f"<b style='color:{PALETTE['text']};'>Saved {esc(name)}</b> "
        f"<span style='color:{PALETTE['text_muted']};'>· {esc(str(summary.get('format_label', '')))} · "
        f"{int(summary.get('atom_count', 0))} atoms ({esc(str(summary.get('formula', '')))})</span>"
    ]
    details: list[str] = []
    if "direct" in summary:
        details.append("Direct (fractional)" if summary.get("direct") else "Cartesian")
    if int(summary.get("n_fixed", 0)) > 0 and summary.get("format") in ("poscar", "extxyz"):
        details.append(f"{int(summary['n_fixed'])} constrained atoms kept")
    if summary.get("has_forces") and summary.get("format") == "extxyz":
        details.append("forces kept")
    spec = summary.get("specorder")
    if spec:
        details.append("types " + " ".join(f"{i}={esc(str(s))}" for i, s in enumerate(spec, start=1)))
    if summary.get("origin") == "file" and summary.get("frame_index") is not None:
        details.append(f"source frame {int(summary['frame_index']) + 1 if int(summary['frame_index']) >= 0 else 'last'}")
    elif summary.get("scope") == "displayed":
        details.append("as displayed")
    if details:
        lines.append(f"<span style='color:{PALETTE['text_muted']};'>{esc(' · '.join(details))}</span>")
    warns = summary.get("warnings") or []
    if warns:
        codes = ", ".join(dict.fromkeys(str(w.get("code", "")) for w in warns))
        lines.append(f"<span style='color:{PALETTE['danger']};'>Check geometry: {esc(codes)}</span>")
    for note in summary.get("notes") or []:
        lines.append(f"<span style='color:{PALETTE['info']};'>{esc(str(note))}</span>")
    return "<br>".join(lines)


class ExportStructureDialog(QDialog):
    """Export the current frame (or the displayed structure) to POSCAR / CIF / EXTXYZ / XYZ / LAMMPS data."""

    SCOPES: tuple[tuple[str, str, str], ...] = (
        (
            "source_frame",
            "Current Frame (preserve constraints/arrays)",
            "Re-read the current frame from the source file so Selective dynamics, forces, magmoms and full precision are kept",
        ),
        (
            "displayed",
            "As Displayed (with boundary/wrap)",
            "Write the structure exactly as shown, including boundary/supercell replication and wrap/unwrap",
        ),
    )

    def __init__(self, owner: Any, context: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent if parent is not None else owner)
        self._owner = owner
        self._ctx = dict(context)
        self.last_summary: dict[str, Any] | None = None
        self.setWindowTitle("Export Structure")
        self.setMinimumWidth(480)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        card = QFrame(self)
        card.setObjectName("CardGroup")
        grid = QGridLayout(card)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)

        def _muted(text: str) -> QLabel:
            lbl = QLabel(text, card)
            lbl.setObjectName("MutedLabel")
            return lbl

        self.combo_format = StyledComboBox(card)
        for key, (_ase, suffix, label, _cell) in STRUCTURE_EXPORT_FORMATS.items():
            self.combo_format.addItem(f"{label} ({suffix})", key)
        self.combo_format.setToolTip("Output file format (written via ASE)")
        grid.addWidget(_muted("Format"), 0, 0)
        grid.addWidget(self.combo_format, 0, 1, 1, 2)

        self.combo_scope = StyledComboBox(card)
        n_edits = int(self._ctx.get("n_edits", 0)) if self._ctx.get("edited") else 0
        for key, label, tip in self.SCOPES:
            if key == "source_frame" and n_edits:
                label = f"Edited Structure (unit cell, {n_edits} edit{'s' if n_edits != 1 else ''})"
                tip = "Write the edited unit cell from memory (fixed atoms become POSCAR Selective dynamics)"
            self.combo_scope.addItem(label, key)
            self.combo_scope.setItemData(self.combo_scope.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        grid.addWidget(_muted("Scope"), 1, 0)
        grid.addWidget(self.combo_scope, 1, 1, 1, 2)

        self.chk_direct = QCheckBox("Direct (fractional) coordinates", card)
        self.chk_direct.setChecked(True)
        self.chk_direct.setToolTip("POSCAR only: unchecked writes Cartesian coordinates")
        grid.addWidget(self.chk_direct, 2, 1, 1, 2)

        self.lbl_specorder = _muted("Type order")
        self.entry_specorder = QLineEdit(card)
        self._initial_specorder_text = " ".join(str(s) for s in self._ctx.get("specorder", []))
        self.entry_specorder.setText(self._initial_specorder_text)
        self.entry_specorder.setPlaceholderText("Element per LAMMPS atom type, e.g. Li P S")
        self.entry_specorder.setToolTip("LAMMPS atom type 1, 2, 3... map to these elements in order (must match pair_coeff)")
        grid.addWidget(self.lbl_specorder, 3, 0)
        grid.addWidget(self.entry_specorder, 3, 1, 1, 2)

        self.entry_path = QLineEdit(card)
        self.entry_path.setText(str(self._ctx.get("default_path", "")))
        self.btn_browse = QPushButton("Browse...", card)
        self.btn_browse.setProperty("ghost", "true")
        self.btn_browse.clicked.connect(self._browse)
        grid.addWidget(_muted("File"), 4, 0)
        grid.addWidget(self.entry_path, 4, 1)
        grid.addWidget(self.btn_browse, 4, 2)
        grid.setColumnStretch(1, 1)
        root.addWidget(card)

        self.lbl_preview = QLabel(self)
        self.lbl_preview.setObjectName("MutedLabel")
        self.lbl_preview.setWordWrap(True)
        root.addWidget(self.lbl_preview)

        self.lbl_result = QLabel(self)
        self.lbl_result.setObjectName("ExportResultLabel")
        self.lbl_result.setWordWrap(True)
        self.lbl_result.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.lbl_result.hide()
        root.addWidget(self.lbl_result)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_close = QPushButton("Close", self)
        self.btn_close.setProperty("ghost", "true")
        self.btn_close.clicked.connect(self.reject)
        self.btn_export = QPushButton("Export", self)
        self.btn_export.setProperty("primary", "true")
        self.btn_export.setDefault(True)
        self.btn_export.clicked.connect(self.run_export)
        btn_row.addWidget(self.btn_close)
        btn_row.addWidget(self.btn_export)
        root.addLayout(btn_row)

        fmt0 = infer_export_format(self.entry_path.text()) or "poscar"
        self.combo_format.setCurrentIndex(max(0, self.combo_format.findData(fmt0)))
        self.combo_format.currentIndexChanged.connect(self._on_format_changed)
        self.combo_scope.currentIndexChanged.connect(lambda _i=0: self._refresh_preview())
        self.chk_direct.toggled.connect(lambda _c=False: self._refresh_preview())
        self.entry_specorder.textChanged.connect(lambda _t="": self._refresh_preview())
        self.entry_path.textChanged.connect(lambda _t="": self._refresh_preview())
        self._on_format_changed()

    def selected_format(self) -> str:
        return str(self.combo_format.currentData() or "poscar")

    def selected_scope(self) -> str:
        return str(self.combo_scope.currentData() or "source_frame")

    def specorder(self) -> list[str]:
        return [t for t in self.entry_specorder.text().replace(",", " ").split() if t]

    def _on_format_changed(self, *_args: Any) -> None:
        fmt = self.selected_format()
        self.chk_direct.setVisible(fmt == "poscar")
        is_lmp = fmt == "lammps-data"
        self.lbl_specorder.setVisible(is_lmp)
        self.entry_specorder.setVisible(is_lmp)
        cur = self.entry_path.text().strip()
        if cur and infer_export_format(cur) != fmt:
            p = Path(cur)
            stem = p.stem if p.suffix else p.name
            if stem.upper() in ("POSCAR", "CONTCAR"):
                stem = str(self._ctx.get("stem", "structure"))
            self.entry_path.setText(str(p.with_name(f"{stem}{STRUCTURE_EXPORT_FORMATS[fmt][1]}")))
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        fmt = self.selected_format()
        scope = self.selected_scope()
        parts = [Path(self.entry_path.text().strip() or "?").name]
        if scope == "source_frame":
            if self._ctx.get("edited"):
                parts.append(f"edited unit cell · {int(self._ctx.get('unit_atom_count', 0))} atoms")
            elif self._ctx.get("can_reread"):
                n_fr = int(self._ctx.get("n_frames", 1))
                fr = f" · frame {int(self._ctx.get('frame_index', 0)) + 1}/{n_fr}" if n_fr > 1 else ""
                parts.append(f"from {self._ctx.get('source_name', 'source')}{fr}")
            else:
                parts.append("loaded structure (no re-readable source file)")
        else:
            parts.append(f"{int(self._ctx.get('atom_count', 0))} displayed atoms")
        if fmt == "poscar":
            parts.append("Direct" if self.chk_direct.isChecked() else "Cartesian")
        if fmt == "lammps-data":
            spec = self.specorder()
            parts.append("types " + " ".join(f"{i}={s}" for i, s in enumerate(spec, start=1)) if spec else "types: auto")
        self.lbl_preview.setText(" · ".join(parts))

    def _browse(self) -> None:
        fmt = self.selected_format()
        _ase, suffix, label, _cell = STRUCTURE_EXPORT_FORMATS[fmt]
        pattern = f"*{suffix} POSCAR* CONTCAR*" if fmt == "poscar" else (f"*{suffix} *.lmp" if fmt == "lammps-data" else f"*{suffix}")
        path, _ = _win_attr("QFileDialog", QFileDialog).getSaveFileName(
            self, "Export Structure", self.entry_path.text().strip(), f"{label} ({pattern});;All files (*)"
        )
        if path:
            self.entry_path.setText(path)
            inferred = infer_export_format(path)
            if inferred and inferred != fmt:
                self.combo_format.setCurrentIndex(max(0, self.combo_format.findData(inferred)))

    def run_export(self) -> dict[str, Any] | None:
        """Export with the current dialog settings; show the result or error inline (no extra popups)."""
        path = self.entry_path.text().strip()
        self.lbl_result.show()
        if not path:
            self.lbl_result.setText(f"<span style='color:{PALETTE['danger']};'>Choose an output file name.</span>")
            return None
        fmt = self.selected_format()
        scope = self.selected_scope()
        spec_arg: list[str] | None = None
        if fmt == "lammps-data":
            cur_txt = " ".join(self.specorder())
            if (
                scope == "source_frame"
                and self._ctx.get("can_reread")
                and not self._ctx.get("edited")
                and cur_txt == self._initial_specorder_text
            ):
                spec_arg = None  # Let export_structure_file preserve source LAMMPS type IDs
            else:
                spec_arg = self.specorder()
        try:
            summary = self._owner.export_structure(
                path,
                fmt=fmt,
                scope=scope,
                direct=self.chk_direct.isChecked(),
                specorder=spec_arg,
            )
        except (ValueError, OSError, KeyError, RuntimeError, NotImplementedError) as exc:
            self.lbl_result.setText(f"<span style='color:{PALETTE['danger']};'>Export failed: {html.escape(str(exc))}</span>")
            return None
        self.last_summary = summary
        self.lbl_result.setText(format_export_summary_html(summary))
        return summary


class UiBuildersMixin:
    """UI layout builders, dialogs, overlays, and tab navigation mixin."""

    def _build_ui(self) -> None:
        self._scalable_widgets: list[Any] = []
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
        tb.setObjectName("TopBar")
        tb.setFixedHeight(58)
        tb_layout = QHBoxLayout(tb)
        tb_layout.setContentsMargins(10, 7, 10, 7)
        tb_layout.setSpacing(3)
        self._tb = tb
        self._tb_layout = tb_layout

        lbl_brand = QLabel("ATMOS")
        lbl_brand.setObjectName("BrandLabel")
        tb_layout.addWidget(lbl_brand)

        sep_brand = QFrame(tb)
        sep_brand.setFixedSize(1, 26)
        sep_brand.setStyleSheet("background: rgba(255, 255, 255, 0.10); border: none;")
        self._sep_brand = sep_brand
        tb_layout.addWidget(sep_brand)

        # Borderless 2-line stacked Document Block (filename over atom count + chevron)
        self.btn_open = DocumentPillButton(tb)
        self.btn_open.setToolTip("Open structure file, switch recent files, or load built-in examples (Ctrl+O)")
        self._doc_menu = QMenu(self.btn_open)
        self._recent_menu = QMenu("Recent Files", self._doc_menu)
        self._examples_menu = QMenu("Built-in Examples", self._doc_menu)
        self._example_actions: dict[str, QAction] = {}
        for key, label, _rel, tip in _DEV_SAMPLE_SPECS:
            p_sum = (_DEV_SAMPLE_PRESETS.get(key) or {}).get("summary", "")
            act_ex = self._examples_menu.addAction(label)
            act_ex.setToolTip(f"{tip}\nPreset: {p_sum}" if p_sum else tip)
            act_ex.setStatusTip(p_sum or tip)
            act_ex.triggered.connect(lambda _c=False, k=key: self.load_builtin_sample(k, apply_preset=True))
            self._example_actions[key] = act_ex
        from .qa_showcase import has_qa_showcase

        self._act_qa_showcase_examples: QAction | None = None
        if has_qa_showcase():
            self._examples_menu.addSeparator()
            act_qa = self._examples_menu.addAction("QA Showcase && Guide...", self.open_qa_showcase)
            act_qa.setToolTip("Open local QA debug fixtures with per-file verification guides")
            self._act_qa_showcase_examples = act_qa
        self._act_open_file = self._doc_menu.addAction("Open Structure File...\tCtrl+O", self._browse_input)
        self._act_open_new_tab = self._doc_menu.addAction("Open in New Tab...", self._browse_input_new_tab)
        self._act_open_new_tab.setToolTip(f"Open another structure next to this one (up to {MAX_OPEN_DOCS} documents)")
        self._doc_menu.addMenu(self._recent_menu)
        self._doc_menu.addMenu(self._examples_menu)
        self._doc_menu.addSeparator()
        self._act_save_project = self._doc_menu.addAction("Save Project (.atmos.json)\tCtrl+S", self.save_project)
        self._act_save_project.setToolTip("Save source, pipeline, probes, color-by and the look as a portable .atmos.json project")
        self._doc_menu.addAction("Save Project As...\tCtrl+Shift+S", self.save_project_as)
        self._doc_menu.addSeparator()
        self._act_export_structure = self._doc_menu.addAction(
            "Export Structure...\tCtrl+Shift+E", self._on_export_structure
        )
        self._act_export_structure.setToolTip("Save the current frame as POSCAR, CIF, EXTXYZ, XYZ or LAMMPS data")
        self._act_export_edit_script = self._doc_menu.addAction(
            "Export Edit Journal as ASE Script (.py)...", self._on_export_edit_script
        )
        self._doc_menu.addAction("Save View (.view.json)...", self._on_save_view_json)
        self._doc_menu.addAction("Save Companion Pack (.style + .view)...", self._on_save_companion_pack)
        self._doc_menu.addSeparator()
        self._act_close_document = self._doc_menu.addAction("Close Document", self.close_document)
        self.btn_open.clicked.connect(self._show_doc_pill_menu)
        tb_layout.addWidget(self.btn_open)
        tb_layout.addWidget(self._build_document_tab_strip(tb))

        tb_layout.addStretch(1)

        # Centered Layer Workspace switcher: View | Layer 1 | Layer 2 | ... | +
        self._inspector_layout = InspectorLayoutState()
        self._layer_workspace = LayerWorkspaceState()
        self._custom_inspector_presets: list[PresetSpec] = []
        self._visitor_module: str | None = None
        self._module_manager_popover: ModuleManagerPopover | None = None
        self.top_mode_bar = TopModeBar(
            [
                (LAYER_VIEW_ID, "View", "Core representation, overlays, boundary & quick selection"),
                (TOP_BAR_LAYER_IDS[0], "Layer 1", "Layer 1 — pick tools & stack edits/modifiers in order"),
                (TOP_BAR_ADD_LAYER_ID, "+", f"Add a new Layer tab (up to {MAX_LAYER_TABS})"),
            ],
            tb,
        )
        self.top_mode_bar.mode_clicked.connect(self._on_nav_mode_clicked)
        self.top_mode_bar.context_menu_requested.connect(self._on_top_mode_context_menu)
        tb_layout.addWidget(self.top_mode_bar)

        # Retained hidden for backward compatibility; tools are picked directly inside each Layer tab's tool catalog.
        self.btn_inspector_presets = VectorIconButton(
            "modules",
            "Inspector layers",
            size=30,
            parent=tb,
        )
        self.btn_inspector_presets.hide()

        tb_layout.addStretch(1)

        # Right Canvas & Export Controls
        self.backdrop_dots = BackdropDotPicker(tb)
        self.backdrop_dots.mode_selected.connect(self._on_backdrop_dot_selected)
        tb_layout.addWidget(self.backdrop_dots)

        sep_top = QFrame(tb)
        sep_top.setFixedSize(1, 20)
        sep_top.setStyleSheet("background: rgba(255, 255, 255, 0.10); border: none;")
        self._sep_top = sep_top
        tb_layout.addWidget(sep_top)

        self.btn_undo = VectorIconButton("undo", "Undo visual edit (Ctrl+Z)", size=30, parent=tb)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo = VectorIconButton("redo", "Redo visual edit (Ctrl+Y)", size=30, parent=tb)
        self.btn_redo.clicked.connect(self.redo)
        self.btn_reset_scene = VectorIconButton("reset", "Reset Scene & Display to Defaults (Ctrl+Shift+R)", size=30, parent=tb)
        self.btn_reset_scene.clicked.connect(lambda _c=False: self.reset_scene())
        self.btn_reset_scene.setEnabled(False)
        self.btn_copy = QPushButton("Copy", tb)
        self.btn_copy.setProperty("ghost", "true")
        self.btn_copy.setFixedHeight(36)
        self.btn_copy.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_copy.setToolTip("Copy current viewport or composited render to clipboard (Ctrl+C)")
        self.btn_copy.clicked.connect(self._on_copy_image)

        self._render_split_group = QFrame(tb)
        self._render_split_group.setObjectName("RenderSplitGroup")
        self._render_split_group.setFixedHeight(40)
        self._render_split_group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        rs_lay = QHBoxLayout(self._render_split_group)
        rs_lay.setContentsMargins(0, 0, 0, 0)
        rs_lay.setSpacing(0)

        self.btn_render = QPushButton("Render", self._render_split_group)
        self.btn_render.setObjectName("RenderPrimaryPart")
        self.btn_render.setProperty("primary", "true")
        self.btn_render.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_render.setFixedHeight(38)
        self.btn_render.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_render.setToolTip("Render publication-grade PNG in Blender Cycles (Ctrl+R · Right-click for Top+Side & Batch)")
        self.btn_render.clicked.connect(self._on_render)
        self.btn_render.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_render.customContextMenuRequested.connect(self._show_render_dropdown_menu)

        class _RenderSplitChevron(QPushButton):
            def __init__(self, parent: QWidget | None = None) -> None:
                super().__init__("", parent)
                self._ui_scale: float = 1.0
                self.setObjectName("RenderChevronPart")
                self.setCheckable(True)
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                self.setFixedSize(30, 38)

            def set_ui_scale(self, scale: float) -> None:
                self._ui_scale = normalize_ui_scale(scale)
                self.setFixedSize(max(24, round(30 * min(1.06, self._ui_scale))), max(30, round(38 * min(1.06, self._ui_scale))))
                self.updateGeometry()
                self.update()

            def sizeHint(self) -> QSize:
                return QSize(max(24, round(30 * min(1.06, self._ui_scale))), max(30, round(38 * min(1.06, self._ui_scale))))

            def minimumSizeHint(self) -> QSize:
                return self.sizeHint()

            def paintEvent(self, event: Any) -> None:
                super().paintEvent(event)
                p = QPainter(self)
                p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                sc = min(1.06, self._ui_scale)
                cx = self.width() * 0.5
                cy = self.height() * 0.5
                path = QPainterPath()
                if self.isChecked():
                    path.moveTo(cx - 4.0 * sc, cy + 1.6 * sc)
                    path.lineTo(cx, cy - 2.4 * sc)
                    path.lineTo(cx + 4.0 * sc, cy + 1.6 * sc)
                else:
                    path.moveTo(cx - 4.0 * sc, cy - 1.6 * sc)
                    path.lineTo(cx, cy + 2.4 * sc)
                    path.lineTo(cx + 4.0 * sc, cy - 1.6 * sc)
                parent_grp = self.parentWidget()
                is_dim = bool(parent_grp is not None and parent_grp.property("disabled_state") == "true")
                chev_col = QColor(PALETTE["text_muted"] if is_dim else "#F4F9F9")
                p.setPen(QPen(chev_col, 1.65, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)

        self.btn_render_menu = _RenderSplitChevron(self._render_split_group)
        self.btn_render_menu.setToolTip("Open the Studio lens with Render & Export settings (Right-click for quick export menu)")
        self.btn_render_menu.clicked.connect(lambda _c=False: self._on_nav_mode_clicked("studio"))
        self.btn_render_menu.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_render_menu.customContextMenuRequested.connect(self._show_render_dropdown_menu)
        rs_lay.addWidget(self.btn_render)
        rs_lay.addWidget(self.btn_render_menu)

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

        self.btn_more = VectorIconButton("more", "Fit View, Command Palette, Cycles Log, Help & Settings", size=30, parent=tb)
        self._more_menu = QMenu(self.btn_more)
        self._more_menu.addAction("Fit View\tR", self._on_fit_view)
        self._act_reset_scene = self._more_menu.addAction("Reset Scene to Defaults\tCtrl+Shift+R", self.reset_scene)
        self._more_menu.addAction("Command Palette...\tCtrl+K", self.open_command_palette)
        self._more_menu.addAction("Save Project (.atmos.json)\tCtrl+S", self.save_project)
        self._more_menu.addAction("Save Project As...\tCtrl+Shift+S", self.save_project_as)
        self._more_menu.addAction("Research Profile && Memory...", self._show_research_profile_dialog)
        self._more_menu.addAction("Studio Agent Log...", self._show_agent_log_dialog)
        self._more_menu.addSeparator()
        self._act_toggle_live_sync = self._more_menu.addAction("Live Sync (atmos watch)")
        self._act_toggle_live_sync.setCheckable(True)
        self._act_toggle_live_sync.setChecked(bool(getattr(self, "_live_sync_enabled", True)))
        self._act_toggle_live_sync.toggled.connect(lambda checked: self.toggle_live_sync_watch(checked))
        self._act_toggle_log = self._more_menu.addAction("Show Cycles Log")
        self._act_toggle_log.setCheckable(True)
        self._act_toggle_log.toggled.connect(self._toggle_log_panel)
        self._more_menu.addAction("Keyboard Shortcuts...\tF1", self._show_shortcuts_dialog)
        self._act_qa_showcase_more: QAction | None = None
        if self._act_qa_showcase_examples is not None:
            self._act_qa_showcase_more = self._more_menu.addAction("QA Showcase && Guide...", self.open_qa_showcase)
            self._act_qa_showcase_more.setToolTip("Open local QA debug fixtures with per-file verification guides")
        self._more_menu.addAction("Cite ATMOS (BibTeX)...", self._show_citation_dialog)
        self._more_menu.addAction("Report Bug / Feedback...", self._show_report_dialog)
        self._more_menu.addSeparator()
        self._more_menu.addAction("Settings...\tCtrl+,", self._show_settings_dialog)
        self.btn_more.clicked.connect(self._show_more_menu)

        self.btn_toggle_inspector = VectorIconButton("inspector", "Show / Hide Right Inspector (Ctrl+\\)", size=30, parent=tb)
        self.btn_toggle_inspector.setCheckable(True)
        self.btn_toggle_inspector.setChecked(True)
        self.btn_toggle_inspector.clicked.connect(lambda _c=False: self.toggle_inspector(animate=True))

        self.btn_toggle_agent = VectorIconButton("agent", "Show / Hide Studio Agent panel (Ctrl+L)", size=30, parent=tb)
        self.btn_toggle_agent.setCheckable(True)
        self.btn_toggle_agent.setChecked(False)
        self.btn_toggle_agent.clicked.connect(lambda _c=False: self.toggle_agent_panel())

        self.btn_compare_split = VectorIconButton(
            "split", "Split Compare: view another tab, a file or a snapshot side by side", size=30, parent=tb
        )
        self.btn_compare_split.setCheckable(True)
        self.btn_compare_split.setChecked(False)
        self.btn_compare_split.clicked.connect(lambda _c=False: self._show_compare_menu())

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
            self.btn_reset_scene,
            self.btn_copy,
            self._render_split_group,
            self.btn_more,
            self.btn_compare_split,
            self.btn_toggle_agent,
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

        # [canvas + data drawer | Studio Agent dock]; the dock is appended once the inspector is built.
        self._workspace_row = QHBoxLayout()
        self._workspace_row.setContentsMargins(0, 0, 0, 0)
        self._workspace_row.setSpacing(0)
        ws_layout.addLayout(self._workspace_row, 1)
        self.v_splitter = QSplitter(Qt.Orientation.Vertical)
        self._workspace_row.addWidget(self.v_splitter, 1)

        center_holder = QWidget()
        center_v = QVBoxLayout(center_holder)
        center_v.setContentsMargins(0, 0, 0, 0)
        center_v.setSpacing(0)

        self.canvas_stack = QStackedWidget()
        self.welcome_widget = _WelcomeScreen()
        self.welcome_widget.sample_requested.connect(lambda k: self.load_builtin_sample(k, apply_preset=True))
        self.welcome_widget.open_requested.connect(self._browse_input)
        self.welcome_widget.recent_requested.connect(self.open_path)
        self.welcome_widget.examples_requested.connect(
            lambda btn: self._examples_menu.exec(btn.mapToGlobal(btn.rect().bottomLeft()))
        )
        self.viewport = AtomicGLViewport()
        self.viewport.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.viewport.customContextMenuRequested.connect(self._on_viewport_context_menu)
        self.viewport.camera_changed.connect(self._on_gl_camera_changed)
        self.viewport.camera_settled.connect(self._on_gl_camera_settled)
        self.viewport.axes_moved.connect(self._on_axes_moved)
        self.viewport.legend_moved.connect(self._on_legend_moved)
        self.viewport.colorbar_moved.connect(self._on_colorbar_moved)
        self.viewport.annotation_moved.connect(self._on_annotation_moved)
        self.viewport.atom_clicked.connect(self._on_gl_atom_clicked)
        self.viewport.atom_double_clicked.connect(self._on_gl_atom_double_clicked)
        self.viewport.empty_clicked.connect(self._on_gl_empty_clicked)
        self.viewport.box_selected.connect(self._on_gl_box_selected)
        self.viewport.interaction_started.connect(self._on_gl_interaction_started)
        self.viewport.measurement_hud_clicked.connect(
            lambda txt: self._flash_status(f"Copied: {txt}", duration_ms=1800)
        )
        if hasattr(self, "_connect_agent_split_signals"):
            self._connect_agent_split_signals()
        # G Move / B Build: EDITING chip, Tool Options pill and the gizmo/build-click signals
        self._build_editing_chrome()

        self.canvas_stack.addWidget(self.welcome_widget)
        self.canvas_stack.currentChanged.connect(lambda _i: self._sync_tool_rail_visibility())
        self.canvas_stack.currentChanged.connect(lambda _i: self._sync_editing_state())

        # Slim left ToolRail (Select [V] / Measure [M]); hidden on Welcome and in Tab full-canvas focus
        self.tool_rail = ToolRail()
        self.tool_rail.tool_selected.connect(self.set_active_tool)
        self.tool_rail.hide()
        canvas_row = QHBoxLayout()
        canvas_row.setContentsMargins(0, 0, 0, 0)
        canvas_row.setSpacing(0)
        canvas_row.addWidget(self.tool_rail)
        # Split Compare: [canvas_stack | compare_pane]; the pane stays hidden (0 px) until a compare opens
        canvas_row.addWidget(self._build_compare_splitter(self.canvas_stack), 1)
        center_v.addLayout(canvas_row, 1)

        # Floating Centered Bottom Selection Pill (hovers over 3D canvas like mockup_2; 0px when hidden)
        self.selection_strip = QFrame(self.viewport)
        self.selection_strip.setObjectName("FloatingPill")
        self.selection_strip.setMinimumHeight(44)
        sel_s_lay = QHBoxLayout(self.selection_strip)
        sel_s_lay.setContentsMargins(18, 6, 14, 6)
        sel_s_lay.setSpacing(8)
        self.lbl_sel_strip = QLabel("")
        self.lbl_sel_strip.setObjectName("PillText")
        self.lbl_sel_strip.setTextFormat(Qt.TextFormat.RichText)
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
        self.lbl_review_info.setObjectName("PillText")
        self.lbl_review_info.setTextFormat(Qt.TextFormat.RichText)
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

        # Floating Draggable Favorites Quick Bar (TradingView-style pinnable quick tools; auto-hides during selection/review)
        self.camera_quick_bar = _DraggableFloatingPill(self.viewport)
        self.camera_quick_bar.setObjectName("FloatingPill")
        self.camera_quick_bar.setMinimumSize(40, 40)
        self.camera_quick_bar.setToolTip("Drag to move · Double-click to reset · Right-click to customize Favorites")
        self.camera_quick_bar.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.camera_quick_bar.customContextMenuRequested.connect(self._on_favorites_bar_context_menu)
        self.camera_quick_bar.position_changed.connect(self._on_favorites_bar_moved)
        self.camera_quick_bar.reset_position_requested.connect(self._reset_favorites_bar_position)
        self._cam_qb_layout = QHBoxLayout(self.camera_quick_bar)
        self._cam_qb_layout.setContentsMargins(10, 4, 10, 4)
        self._cam_qb_layout.setSpacing(4)
        self.cam_quick_buttons: dict[str, QPushButton] = {}
        self._favorite_buttons_by_id: dict[str, QPushButton] = {}
        self._favorites_bar_pos: tuple[float, float] | None = None
        if not hasattr(self, "_favorite_toolbar_ids") or not self._favorite_toolbar_ids:
            self._favorite_toolbar_ids = list(DEFAULT_FAVORITE_TOOLBAR_IDS)
        self._favorites_drag_grip = QLabel("⋮⋮", self.camera_quick_bar)
        self._favorites_drag_grip.setObjectName("MutedLabel")
        self._favorites_drag_grip.setMinimumWidth(16)
        self._favorites_drag_grip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._favorites_drag_grip.setToolTip("Drag to move · Double-click to reset · Right-click to customize Favorites")
        self._favorites_drag_grip.setCursor(Qt.CursorShape.OpenHandCursor)
        self._favorites_drag_grip.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._favorites_drag_grip.setContentsMargins(2, 0, 4, 0)
        self._rebuild_favorites_toolbar()
        self.camera_quick_bar.hide()

        # Floating Atom Selection Context Popover
        self.atom_popover = AtomContextPopover(self.viewport)
        self.atom_popover.color_selected.connect(self._apply_sel_atom_color)
        self.atom_popover.expand_shell_requested.connect(self._on_expand_shell)
        self.atom_popover.toggle_glow_requested.connect(self._toggle_selected_glow)
        self.atom_popover.toggle_poly_requested.connect(lambda: self.chk_polyhedra.toggle())
        self.atom_popover.pin_requested.connect(self._on_popover_pin_requested)
        self.atom_popover.send_to_agent_requested.connect(self._focus_agent_tab_with_selection)
        self.atom_popover.copy_sel_requested.connect(
            lambda: self.emit_reverse_spatial_feedback(copy_to_clipboard=True)
        )
        self.atom_popover.dismissed.connect(self._dismiss_atom_popover)
        self.atom_popover.hide()

        # Floating Status Toast (parented to canvas_stack so loading progress appears over Welcome screen too)
        self.status_toast = QFrame(self.canvas_stack)
        self.status_toast.setObjectName("StatusToast")
        st_lay = QHBoxLayout(self.status_toast)
        st_lay.setContentsMargins(16, 7, 14, 7)
        st_lay.setSpacing(10)
        self.lbl_status = QLabel("Ready — OpenGL 3D + Auto Cycles Preview ready")
        self.lbl_status.setObjectName("StatusToastLabel")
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
        self._traj_layout = traj_l
        self.btn_prev_frame = QPushButton("◀")
        self.btn_prev_frame.setProperty("ghost", "true")
        self.btn_prev_frame.setProperty("iconbtn", "true")
        self.btn_prev_frame.setFixedSize(26, 24)
        self.btn_prev_frame.clicked.connect(lambda: self._step_frame(-1))
        self.slider_frame = HairlineSlider(Qt.Orientation.Horizontal)
        self.slider_frame.setMinimum(0)
        self.slider_frame.setMaximum(0)
        self.slider_frame.valueChanged.connect(self._on_frame_slider_changed)
        self.slider_frame.sliderReleased.connect(self._on_frame_slider_released)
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
        self.lbl_traj_bonds = QLabel("Bonds")
        self.lbl_traj_bonds.setObjectName("MutedLabel")
        self.combo_traj_bond_mode = StyledComboBox()
        self.combo_traj_bond_mode.addItems(["Auto", "Dynamic", "Fixed"])
        self.combo_traj_bond_mode.setCurrentText(self._traj_bond_mode)
        self.combo_traj_bond_mode.setMinimumWidth(82)
        self.combo_traj_bond_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo_traj_bond_mode.setToolTip(
            "Trajectory bond mode: Auto (dynamic for <=3,000 atoms or <=8 ms, deferred scrub for large systems), Dynamic (every frame), Fixed (reuse initial bonds)"
        )
        self.combo_traj_bond_mode.currentTextChanged.connect(self._on_traj_bond_mode_changed)
        self.lbl_frame = QLabel("Frame 1/1")
        self.lbl_frame.setObjectName("MutedLabel")
        traj_l.addWidget(self.btn_prev_frame)
        traj_l.addWidget(self.slider_frame, 1)
        traj_l.addWidget(self.btn_next_frame)
        traj_l.addWidget(self.btn_play_traj)
        traj_l.addWidget(self.lbl_traj_bonds)
        traj_l.addWidget(self.combo_traj_bond_mode)
        traj_l.addWidget(self.lbl_frame)
        self.traj_bar.hide()
        center_v.addWidget(self.traj_bar)
        self._traj_play_timer = _win_attr("QTimer", QTimer)(self)
        self._traj_play_timer.setInterval(350)
        self._traj_play_timer.timeout.connect(self._advance_traj_play)

        self.v_splitter.addWidget(center_holder)

        # Bottom data drawer (Atoms / Probes, Ctrl+J): hidden on Welcome, collapsed to a 30px bar by default
        self.data_drawer = self._build_data_drawer()
        self.v_splitter.addWidget(self.data_drawer)
        self.canvas_stack.currentChanged.connect(lambda _i: self._sync_data_drawer_visibility())
        self.v_splitter.splitterMoved.connect(self._on_v_splitter_moved)

        # Collapsible Log panel
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMinimumHeight(90)
        self.log_box.hide()
        self.v_splitter.addWidget(self.log_box)
        self.v_splitter.setStretchFactor(0, 5)
        self.v_splitter.setStretchFactor(1, 0)
        self.v_splitter.setStretchFactor(2, 1)
        self.v_splitter.setCollapsible(1, False)

        # ---- Collapsible Right Inspector (316-380px, clean calm layout matching mockup_1) ----
        self.sidebar = QFrame(self.splitter)
        self.sidebar.setObjectName("SidebarPanel")
        self.sidebar.setMinimumWidth(316)
        self.sidebar.setMaximumWidth(380)
        sb_layout = QVBoxLayout(self.sidebar)
        sb_layout.setContentsMargins(12, 12, 12, 12)
        sb_layout.setSpacing(10)

        # Contextual Selection Banner (hidden when 0 atoms selected so every lens reclaims 40px of vertical height)
        self.scope_banner = QFrame(self.sidebar)
        self.scope_banner.setObjectName("SelectionScopeBanner")
        scope_row = QHBoxLayout(self.scope_banner)
        scope_row.setContentsMargins(10, 5, 6, 5)
        scope_row.setSpacing(6)
        self.lbl_scope = ScopeHeaderLabel("Scope: Scene")
        self.btn_scope_clear = QPushButton("Clear")
        self.btn_scope_clear.setProperty("ghost", "true")
        self.btn_scope_clear.setProperty("compact", "true")
        self.btn_scope_clear.setToolTip("Clear atom selection (Esc)")
        self.btn_scope_clear.clicked.connect(self._clear_selection)
        scope_row.addWidget(self.lbl_scope, 1)
        scope_row.addWidget(self.btn_scope_clear)
        self.scope_banner.hide()
        sb_layout.addWidget(self.scope_banner)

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

        # Hidden parking widget holding unmounted fine-grained tool cards (never orphan top-level windows).
        self._module_parking = QWidget(self.sidebar)
        self._module_parking.hide()
        self._module_parking_layout = QVBoxLayout(self._module_parking)
        self._module_parking_layout.setContentsMargins(0, 0, 0, 0)
        self._module_parking_layout.setSpacing(0)

        self.tabs = QTabWidget()
        self.view_scroll = self._build_view_page()
        self._module_widgets = self._build_all_inspector_modules()
        for mod_widget in self._module_widgets.values():
            mod_widget.hide()
            self._module_parking_layout.addWidget(mod_widget)
        self._tool_cards: dict[str, LayerToolCard] = self._build_layer_tool_cards()
        for card in self._tool_cards.values():
            card.hide()
            self._module_parking_layout.addWidget(card)

        self.layer_scrolls: list[QScrollArea] = []
        self._layer_headers: list[LayerHeaderBar] = []
        self._layer_add_btns: list[QPushButton] = []
        self._layer_catalogs: list[ToolCatalogWidget] = []
        self._layer_pipeline_slots: list[QVBoxLayout] = []
        self._layer_tool_layouts: list[QVBoxLayout] = []
        self._layer_inners: list[QWidget] = []
        for l_idx in range(MAX_LAYER_TABS):
            scroll, inner, hdr_bar, btn_add, catalog, pipe_slot, tool_lay = self._build_layer_page(l_idx)
            self.layer_scrolls.append(scroll)
            self._layer_inners.append(inner)
            self._layer_headers.append(hdr_bar)
            self._layer_add_btns.append(btn_add)
            self._layer_catalogs.append(catalog)
            self._layer_pipeline_slots.append(pipe_slot)
            self._layer_tool_layouts.append(tool_lay)

        self.tabs.addTab(self.view_scroll, "View")
        for l_idx, l_scroll in enumerate(self.layer_scrolls):
            self.tabs.addTab(l_scroll, f"Layer {l_idx + 1}")
        # Compatibility aliases
        self.role_scrolls: list[QScrollArea] = [self.view_scroll, *self.layer_scrolls]
        self.deck_scrolls: list[QScrollArea] = list(self.layer_scrolls)
        self.visitor_scroll = self.layer_scrolls[0]

        self._examples_tab_idx = -1
        self.tabs.tabBar().hide()
        self.tabs.currentChanged.connect(self._on_main_tab_changed)
        self.tabs.currentChanged.connect(self._on_active_layer_tab_changed)
        sb_layout.addWidget(self.tabs, 1)
        self._apply_inspector_layout(persist=False)

        # ---- Independent Floating Studio Agent Window (Ctrl+L): movable, resizable, minimizable, never rendered ----
        self.agent_dock = StudioAgentWindow(None, host_window=self)
        self.destroyed.connect(self.agent_dock.deleteLater)
        self.agent_dock.closed_by_user.connect(self._on_agent_window_closed)
        from PySide6.QtGui import QShortcut as _QShortcut
        _QShortcut(QKeySequence("Ctrl+L"), self.agent_dock, lambda: self.toggle_agent_panel(False))
        ad_layout = QVBoxLayout(self.agent_dock)
        ad_layout.setContentsMargins(10, 8, 10, 10)
        ad_layout.setSpacing(6)

        agent_top_row = QHBoxLayout()
        agent_top_row.setContentsMargins(0, 0, 0, 0)
        agent_top_row.setSpacing(6)
        lbl_agent_win = QLabel("Studio Agent")
        lbl_agent_win.setObjectName("SectionHeader")
        self.btn_agent_compact = QPushButton("Expand ▾")
        self.btn_agent_compact.setProperty("ghost", "true")
        self.btn_agent_compact.setProperty("compact", "true")
        self.btn_agent_compact.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_agent_compact.clicked.connect(
            lambda _c=False: self.agent_dock.set_compact(not self.agent_dock.is_compact)
        )
        agent_top_row.addWidget(lbl_agent_win, 1)
        agent_top_row.addWidget(self.btn_agent_compact, 0)
        ad_layout.addLayout(agent_top_row)

        ai_scroll = self._build_ai_tab()
        ad_layout.addWidget(ai_scroll, 1)
        ad_layout.addWidget(self._ai_prompt_footer, 0)
        self.agent_dock.attach_sections(ai_scroll, self.btn_agent_compact)
        self.agent_dock.hide()
        self._agent_swapped_inspector = False

        self._connect_favorite_state_signals()
        self._sync_favorite_toolbar_states()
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

    def _toggle_atom_style_quick(self) -> None:
        if not hasattr(self, "combo_atom_style"):
            return
        cur = self.combo_atom_style.currentText().strip().lower()
        nxt = "Ball and Stick" if "van der waals" in cur else "Van der Waals"
        self.combo_atom_style.setCurrentText(nxt)
        self._sync_favorite_toolbar_states()

    def _toggle_vectors_quick(self) -> None:
        if not hasattr(self, "combo_vectors"):
            return
        cur = self.combo_vectors.currentText().strip()
        if cur.lower() not in ("", "none"):
            self._last_non_none_vector_source = cur
            self.combo_vectors.setCurrentText("none")
        else:
            target = str(getattr(self, "_last_non_none_vector_source", "") or "").strip()
            if not target or target.lower() == "none":
                sc = getattr(self, "_structure_cache", None)
                if isinstance(sc, dict):
                    nested = sc.get("vectors")
                    if isinstance(nested, dict) and nested:
                        if "forces" in nested:
                            target = "forces"
                        elif "magmoms" in nested:
                            target = "magmoms"
                        else:
                            target = str(next(iter(nested.keys())))
                    elif sc.get("forces"):
                        target = "forces"
                    elif sc.get("magmoms"):
                        target = "magmoms"
            if not target or self.combo_vectors.findText(target, Qt.MatchFlag.MatchFixedString) < 0:
                target = "forces"
            self.combo_vectors.setCurrentText(target)
        self._sync_favorite_toolbar_states()

    def _favorite_tool_callback(self, tool_id: str) -> Any:
        if tool_id == "cam_a":
            return lambda _c=False: self._pick_view_preset("a")
        if tool_id == "cam_b":
            return lambda _c=False: self._pick_view_preset("b")
        if tool_id == "cam_c":
            return lambda _c=False: self._pick_view_preset("c")
        if tool_id in ("cam_a_star", "cam_b_star", "cam_c_star"):
            return lambda _c=False, k=f"{tool_id[4]}*": self._pick_view_preset(k)
        if tool_id == "cam_iso":
            return lambda _c=False: self._pick_view_preset("iso")
        if tool_id == "cam_side":
            return lambda _c=False: self._pick_view_preset("side-oblique")
        if tool_id == "cam_fit":
            return lambda _c=False: self._on_fit_view()
        if tool_id == "cam_align":
            return lambda _c=False: self._show_align_popover(self._favorite_buttons_by_id.get("cam_align"))
        if tool_id == "toggle_atom_style":
            return lambda _c=False: self._toggle_atom_style_quick()
        if tool_id == "toggle_vectors":
            return lambda _c=False: self._toggle_vectors_quick()
        if tool_id == "act_copy":
            return lambda _c=False: self._on_copy_image()
        if tool_id == "act_render":
            return lambda _c=False: self._on_render()
        if tool_id == "act_undo":
            return lambda _c=False: self.undo()
        if tool_id == "act_inspector":
            return lambda _c=False: self.toggle_inspector(animate=True)
        entry = _FAVORITE_TOOL_MAP.get(tool_id)
        chk_attr = entry[4] if entry is not None else None
        if chk_attr:
            def _toggle_chk(_checked: bool = False, attr: str = chk_attr) -> None:
                w = getattr(self, attr, None)
                if w is None:
                    return
                if not w.isEnabled():
                    if attr == "chk_iso_enabled" and hasattr(self, "_flash_status"):
                        self._flash_status("Load a volumetric grid (.cube / CHGCAR) to toggle isosurface", 2600)
                    self._sync_favorite_toolbar_states()
                    return
                w.toggle()
            return _toggle_chk
        return lambda _c=False: None

    def _connect_favorite_state_signals(self) -> None:
        for _tid, _lbl, _cat, _tip, chk_attr in FAVORITE_TOOLBAR_CATALOG:
            if chk_attr:
                w = getattr(self, chk_attr, None)
                if w is not None and hasattr(w, "toggled"):
                    w.toggled.connect(lambda _c=False: self._sync_favorite_toolbar_states())
        if hasattr(self, "combo_atom_style"):
            self.combo_atom_style.currentTextChanged.connect(lambda _t="": self._sync_favorite_toolbar_states())
        if hasattr(self, "combo_vectors"):
            self.combo_vectors.currentTextChanged.connect(lambda _t="": self._sync_favorite_toolbar_states())

    def _sync_favorite_toolbar_states(self) -> None:
        btns = getattr(self, "_favorite_buttons_by_id", None)
        if not btns:
            return
        for tid, btn in btns.items():
            entry = _FAVORITE_TOOL_MAP.get(tid)
            if entry is None:
                continue
            chk_attr = entry[4]
            if chk_attr:
                w = getattr(self, chk_attr, None)
                is_on = bool(w.isChecked()) if w is not None else False
                btn.blockSignals(True)
                btn.setChecked(is_on)
                btn.blockSignals(False)
            elif tid == "toggle_vectors" and hasattr(self, "combo_vectors"):
                is_on = self.combo_vectors.currentText().strip().lower() not in ("", "none")
                btn.blockSignals(True)
                btn.setChecked(is_on)
                btn.blockSignals(False)
            elif tid == "act_inspector":
                btn.blockSignals(True)
                btn.setChecked(bool(getattr(self, "_inspector_open", True)))
                btn.blockSignals(False)
            elif tid == "toggle_atom_style" and hasattr(self, "combo_atom_style"):
                is_vdw = "van der waals" in self.combo_atom_style.currentText().strip().lower()
                btn.setText("Space" if is_vdw else "B&S")

    def _on_favorites_bar_moved(self, u: float, v: float) -> None:
        self._favorites_bar_pos = (max(0.0, min(1.0, float(u))), max(0.0, min(1.0, float(v))))
        if hasattr(self, "_save_qsettings"):
            self._save_qsettings()

    def _reset_favorites_bar_position(self) -> None:
        self._favorites_bar_pos = None
        self._reposition_canvas_overlays()
        if hasattr(self, "_save_qsettings"):
            self._save_qsettings()

    def _rebuild_favorites_toolbar(self) -> None:
        if not hasattr(self, "camera_quick_bar") or not hasattr(self, "_cam_qb_layout"):
            return
        lay = self._cam_qb_layout
        keep_widgets = {
            w for w in (getattr(self, "_favorites_drag_grip", None),)
            if w is not None
        }
        for kw in keep_widgets:
            lay.removeWidget(kw)
        while lay.count():
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None and w not in keep_widgets:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.cam_quick_buttons.clear()
        self._favorite_buttons_by_id.clear()

        seen: set[str] = set()
        clean_ids: list[str] = []
        for raw_id in getattr(self, "_favorite_toolbar_ids", list(DEFAULT_FAVORITE_TOOLBAR_IDS)):
            tid = str(raw_id).strip()
            if tid in _FAVORITE_TOOL_MAP and tid not in seen:
                seen.add(tid)
                clean_ids.append(tid)
        self._favorite_toolbar_ids = clean_ids

        if hasattr(self, "_favorites_drag_grip") and self._favorites_drag_grip is not None:
            lay.addWidget(self._favorites_drag_grip)
            self._favorites_drag_grip.show()

        for tid in clean_ids:
            _id, lbl, _cat, tip, chk_attr = _FAVORITE_TOOL_MAP[tid]
            qb_btn = QPushButton(lbl, self.camera_quick_bar)
            qb_btn.setProperty("ghost", "true")
            qb_btn.setToolTip(f"{tip} (Right-click for Favorites menu)")
            qb_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            qb_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            if chk_attr or tid in ("act_inspector", "toggle_vectors"):
                qb_btn.setCheckable(True)
            qb_btn.clicked.connect(self._favorite_tool_callback(tid))
            qb_btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            qb_btn.customContextMenuRequested.connect(
                lambda pos, b=qb_btn, t_id=tid: self._on_favorite_button_context_menu(b, t_id, pos)
            )
            lay.addWidget(qb_btn)
            qb_btn.show()
            self.cam_quick_buttons[lbl] = qb_btn
            self._favorite_buttons_by_id[tid] = qb_btn

        lay.activate()
        self.camera_quick_bar.updateGeometry()
        self._sync_favorite_toolbar_states()
        self._reposition_canvas_overlays()

    def set_favorite_toolbar_ids(self, tool_ids: list[str] | tuple[str, ...], *, persist: bool = True) -> list[str]:
        seen: set[str] = set()
        norm: list[str] = []
        for raw_id in tool_ids:
            tid = str(raw_id).strip()
            if tid in _FAVORITE_TOOL_MAP and tid not in seen:
                seen.add(tid)
                norm.append(tid)
        self._favorite_toolbar_ids = norm
        self._rebuild_favorites_toolbar()
        if persist and hasattr(self, "_save_qsettings"):
            self._save_qsettings()
        return list(self._favorite_toolbar_ids)

    def toggle_favorite_tool(self, tool_id: str, enabled: bool | None = None, *, persist: bool = True) -> bool:
        tid = str(tool_id).strip()
        if tid not in _FAVORITE_TOOL_MAP:
            return False
        cur = list(getattr(self, "_favorite_toolbar_ids", list(DEFAULT_FAVORITE_TOOLBAR_IDS)))
        want = (tid not in cur) if enabled is None else bool(enabled)
        if want and tid not in cur:
            cur.append(tid)
        elif not want and tid in cur:
            cur.remove(tid)
        self.set_favorite_toolbar_ids(cur, persist=persist)
        return want

    def move_favorite_tool(self, tool_id: str, delta: int, *, persist: bool = True) -> bool:
        tid = str(tool_id).strip()
        cur = list(getattr(self, "_favorite_toolbar_ids", list(DEFAULT_FAVORITE_TOOLBAR_IDS)))
        if tid not in cur:
            return False
        idx = cur.index(tid)
        new_idx = max(0, min(len(cur) - 1, idx + int(delta)))
        if new_idx == idx:
            return False
        cur.insert(new_idx, cur.pop(idx))
        self.set_favorite_toolbar_ids(cur, persist=persist)
        return True

    def reorder_favorite_tools(self, ordered_ids: list[str] | tuple[str, ...], *, persist: bool = True) -> list[str]:
        return self.set_favorite_toolbar_ids(ordered_ids, persist=persist)

    def _build_favorites_popover(self, *, focus_tool_id: str | None = None) -> _FavoritesPopover:
        pop = _FavoritesPopover(self, self, focus_tool_id=focus_tool_id)
        self._favorites_popover = pop
        return pop

    def _show_favorites_popover(self, global_pos: QPoint | None = None, *, focus_tool_id: str | None = None) -> _FavoritesPopover:
        prev = getattr(self, "_favorites_popover", None)
        if prev is not None:
            try:
                prev.close()
                prev.deleteLater()
            except Exception:
                pass
        pop = self._build_favorites_popover(focus_tool_id=focus_tool_id)
        pop.adjustSize()
        sz = pop.sizeHint()
        w_pop = max(pop.width(), sz.width())
        h_pop = max(pop.height(), sz.height())
        if global_pos is not None:
            pt = QPoint(global_pos.x() - w_pop // 2, global_pos.y() - h_pop - 8)
        else:
            anchor = self.camera_quick_bar
            pt = anchor.mapToGlobal(QPoint(max(0, (anchor.width() - w_pop) // 2), -h_pop - 8))
        screen = self.screen() or _win_attr("QApplication", QApplication).primaryScreen()
        if screen is not None:
            ag = screen.availableGeometry()
            if pt.y() < ag.top() + 8:
                if global_pos is not None:
                    pt = QPoint(global_pos.x() - w_pop // 2, global_pos.y() + 8)
                else:
                    anchor = self.camera_quick_bar
                    pt = anchor.mapToGlobal(QPoint(max(0, (anchor.width() - w_pop) // 2), anchor.height() + 8))
            px = max(ag.left() + 8, min(ag.right() - w_pop - 8, pt.x()))
            py = max(ag.top() + 8, min(ag.bottom() - h_pop - 8, pt.y()))
            pt = QPoint(px, py)
        pop.move(pt)
        pop.show()
        pop.raise_()
        return pop

    def _build_favorites_menu(self, remove_tool_id: str | None = None) -> QMenu:
        menu = QMenu(self)
        if remove_tool_id and remove_tool_id in _FAVORITE_TOOL_MAP:
            lbl_rm = _FAVORITE_TOOL_MAP[remove_tool_id][1]
            menu.addAction(
                f"Remove '{lbl_rm}' from Favorites",
                lambda _c=False, t_id=remove_tool_id: self.toggle_favorite_tool(t_id, False, persist=True),
            )
            menu.addSeparator()
        active = set(getattr(self, "_favorite_toolbar_ids", list(DEFAULT_FAVORITE_TOOLBAR_IDS)))
        by_cat: dict[str, list[tuple[str, str, str, str, str | None]]] = {}
        for entry in FAVORITE_TOOLBAR_CATALOG:
            by_cat.setdefault(entry[2], []).append(entry)
        first = True
        for cat, items in by_cat.items():
            if not first:
                menu.addSeparator()
            first = False
            hdr = menu.addAction(cat)
            hdr.setEnabled(False)
            for tid, lbl, _cat, tip, _chk in items:
                starred = tid in active
                act = menu.addAction(f"{'★' if starred else '☆'}  {lbl} — {tip}")
                act.setCheckable(True)
                act.setChecked(starred)
                act.toggled.connect(lambda checked, t_id=tid: self.toggle_favorite_tool(t_id, checked, persist=True))
        menu.addSeparator()
        menu.addAction(
            "Reset Default Favorites",
            lambda: self.set_favorite_toolbar_ids(list(DEFAULT_FAVORITE_TOOLBAR_IDS), persist=True),
        )
        menu.addAction("Reset Toolbar Position", self._reset_favorites_bar_position)
        return menu

    def _show_favorites_menu(self, global_pos: QPoint | None = None, *, remove_tool_id: str | None = None) -> None:
        self._show_favorites_popover(global_pos, focus_tool_id=remove_tool_id)

    def _on_favorites_bar_context_menu(self, pos: QPoint) -> None:
        self._show_favorites_popover(self.camera_quick_bar.mapToGlobal(pos))

    def _on_favorite_button_context_menu(self, btn: QPushButton, tool_id: str, pos: QPoint) -> None:
        self._show_favorites_popover(btn.mapToGlobal(pos), focus_tool_id=tool_id)

    def _show_doc_pill_menu(self) -> None:
        self._sync_edit_script_action()
        loaded = self._structure_cache is not None
        self._act_open_new_tab.setEnabled(not loaded or len(self._doc_sessions) < MAX_OPEN_DOCS)
        self._act_close_document.setEnabled(loaded or len(self._doc_sessions) > 1)
        self._doc_menu.exec(self.btn_open.mapToGlobal(self.btn_open.rect().bottomLeft()))

    def _show_render_dropdown_menu(self, *_args: Any) -> None:
        self._sync_save_bg_menu_checks()
        anchor = getattr(self, "btn_render_menu", self.btn_render)
        self._render_menu.exec(anchor.mapToGlobal(anchor.rect().bottomRight()))

    def _show_more_menu(self) -> None:
        self._more_menu.exec(self.btn_more.mapToGlobal(self.btn_more.rect().bottomRight()))

    def open_qa_showcase(self) -> Any:
        """Open (or focus) the non-modal QA Showcase & File Guide companion window."""
        from .qa_showcase import QaShowcaseWindow, discover_qa_showcase_entries, find_debug_qa_dir

        existing = getattr(self, "_qa_showcase_window", None)
        if existing is not None:
            try:
                existing.setWindowState(
                    (existing.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive
                )
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return existing
            except RuntimeError:
                self._qa_showcase_window = None

        entries = discover_qa_showcase_entries()
        if not entries:
            self._flash_status("QA Showcase folder (examples/_debug_qa) was not found", 3200)
            return None
        win = QaShowcaseWindow(entries, find_debug_qa_dir(), parent=self)
        win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        win.open_entry_requested.connect(self._on_qa_showcase_open)
        win.open_folder_requested.connect(self._on_qa_showcase_open_folder)

        def _clear_ref() -> None:
            if getattr(self, "_qa_showcase_window", None) is win:
                self._qa_showcase_window = None

        win.closed.connect(_clear_ref)
        win.destroyed.connect(lambda _o=None: _clear_ref())
        self._qa_showcase_window = win
        win.show()
        win.raise_()
        win.activateWindow()
        return win

    def _on_qa_showcase_open_folder(self, folder: Path) -> None:
        from atmos_studio.core import open_folder as _open_qa_folder

        _open_qa_folder(folder)

    def _on_qa_showcase_open(self, entry: Any, path: Path | None, new_tab: bool, reveal_module: bool) -> None:
        from atmos_studio.core.project import is_project_path

        qa_win = getattr(self, "_qa_showcase_window", None)
        opened = True
        if path is not None:
            if not path.is_file():
                opened = False
                msg = f"파일을 찾을 수 없습니다: {path.name}"
                self._flash_status(msg, 3600)
                if qa_win is not None:
                    qa_win.set_status(msg)
                return
            if new_tab:
                opened = bool(self.open_in_new_tab(path))
            elif is_project_path(path) and hasattr(self, "open_project_path"):
                opened = bool(self.open_project_path(path))
            else:
                self.open_path(str(path))
        if not opened:
            msg = f"'{entry.title}'을(를) 열지 못했습니다 (최대 탭 수 초과 또는 프로젝트 로드 실패)."
            if qa_win is not None:
                qa_win.set_status(msg)
            return
        if reveal_module:
            slab_mode = getattr(entry, "slab_mode", None)
            mod_key = getattr(entry, "module_key", None)
            if slab_mode and hasattr(self, "reveal_slab_builder"):
                self.reveal_slab_builder(mode=slab_mode)
            elif mod_key and hasattr(self, "reveal_module"):
                self.reveal_module(mod_key)
            drawer_tab = getattr(entry, "drawer_tab", None)
            if drawer_tab and hasattr(self, "data_drawer"):
                self.data_drawer.set_expanded(True)
                self.data_drawer.set_tab(drawer_tab)
        if qa_win is not None:
            verb = "새 탭으로 열었습니다" if new_tab else ("도구를 열었습니다" if path is None else "열었습니다")
            qa_win.set_status(f"{entry.title} — {verb}.")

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
        cam_qb = getattr(self, "camera_quick_bar", None)
        if self._review_active and on_vp and self.viewport.has_blender_preview():
            self.review_strip.show()
            self.selection_strip.hide()
            if cam_qb is not None:
                cam_qb.hide()
            self._reposition_canvas_overlays()
            return
        self._review_active = False
        self.review_strip.hide()
        sel_tab_open = bool(self._inspector_open and self.tabs.currentIndex() == TOP_BAR_VIEW_ID)
        if len(self._selected_atoms) > 0 and on_vp and not sel_tab_open:
            self.selection_strip.show()
            if cam_qb is not None:
                cam_qb.hide()
        else:
            self.selection_strip.hide()
            if cam_qb is not None:
                if on_vp and self._vp_scene is not None:
                    cam_qb.show()
                else:
                    cam_qb.hide()
        self._reposition_canvas_overlays()

    def _update_document_pill(self) -> None:
        if not hasattr(self, "btn_open"):
            return
        fname = self._document_display_name()
        n_atoms = len(self._structure_cache.get("symbols", [])) if isinstance(self._structure_cache, dict) else 0
        subtitle = f"{n_atoms} atoms" if n_atoms > 0 else ""
        self.btn_open.set_document_info(fname, subtitle)
        if self._structure_summary:
            self.btn_open.setToolTip(f"{self._structure_summary}\nClick to open or switch structures (Ctrl+O)")

    def _reposition_canvas_overlays(self) -> None:
        if not hasattr(self, "viewport"):
            return
        s = float(getattr(self, "_ui_scale", 1.0))
        vw = max(1, self.viewport.width())
        vh = max(1, self.viewport.height())
        margin_bottom = max(12, round(18 * s))
        for pill in (
            getattr(self, "review_strip", None),
            getattr(self, "selection_strip", None),
            getattr(self, "camera_quick_bar", None),
        ):
            if pill is not None and not pill.isHidden():
                sh = pill.sizeHint()
                min_pw = 72 if pill is getattr(self, "camera_quick_bar", None) else 120
                pw = min(max(min_pw, sh.width()), max(min_pw, vw - 24))
                ph = sh.height()
                custom_pos = (
                    getattr(self, "_favorites_bar_pos", None)
                    if pill is getattr(self, "camera_quick_bar", None)
                    else None
                )
                if custom_pos is not None:
                    u, v = custom_pos
                    px = max(12, min(max(12, vw - pw - 12), int(round(u * max(1, vw - pw)))))
                    py = max(12, min(max(12, vh - ph - 12), int(round(v * max(1, vh - ph)))))
                else:
                    px = max(16, (vw - pw) // 2)
                    py = max(16, vh - ph - margin_bottom)
                if pill.x() != px or pill.y() != py or pill.width() != pw or pill.height() != ph:
                    pill.setGeometry(px, py, pw, ph)
                    pill.raise_()
        self._reposition_atom_popover()
        if hasattr(self, "_reposition_edit_overlays"):
            prev_guard = bool(getattr(self, "_repositioning_overlays_guard", False))
            self._repositioning_overlays_guard = True
            try:
                self._reposition_edit_overlays()
            finally:
                self._repositioning_overlays_guard = prev_guard
        toast = getattr(self, "status_toast", None)
        if toast is not None and not toast.isHidden():
            host = toast.parentWidget()
            hw = max(1, host.width()) if host is not None else vw
            toast.adjustSize()
            tw = min(max(140, toast.sizeHint().width()), max(140, hw - 32))
            th = toast.sizeHint().height()
            tx = max(16, (hw - tw) // 2)
            ty = max(10, round(14 * s))
            hud_rect = getattr(self.viewport, "_measurement_hud_rect", None)
            has_measure_hud = bool(getattr(self.viewport, "_measurement_hud_text", ""))
            if has_measure_hud:
                hud_left = hw - round(270 * s)
                if hud_rect is not None and host is not None and host.isAncestorOf(self.viewport):
                    hud_origin = self.viewport.mapTo(host, QPoint(int(hud_rect.left()), int(hud_rect.top())))
                    hud_left = hud_origin.x() - round(12 * s)
                if tx + tw > hud_left:
                    if 16 + tw <= hud_left:
                        tx = max(16, round(18 * s))
                    else:
                        ty = max(48, round(52 * s))
            edit_rect = self.edit_overlay_rect() if hasattr(self, "edit_overlay_rect") else None
            if edit_rect is not None and host is not None and host.isAncestorOf(self.viewport):
                # Keep the toast clear of the top-left EDITING chip / Tool Options pill
                ex, ey, ew, eh = edit_rect
                origin = self.viewport.mapTo(host, QPoint(ex, ey))
                ex0, ey0 = origin.x(), origin.y()
                overlaps = tx < ex0 + ew + 8 and ty < ey0 + eh + 6
                if overlaps:
                    right_x = ex0 + ew + 12
                    if right_x + tw <= hw - 16:
                        tx = max(tx, right_x)
                    else:
                        ty = ey0 + eh + max(6, round(8 * s))
            toast.setGeometry(tx, ty, tw, th)
            toast.raise_()

    def _reposition_atom_popover(self) -> None:
        pop = getattr(self, "atom_popover", None)
        if pop is None:
            return
        on_vp = hasattr(self, "canvas_stack") and (self.canvas_stack.currentWidget() is self.viewport)
        if (
            not on_vp
            or self._vp_scene is None
            or not getattr(self._vp_scene, "show_atoms", True)
            or not self._selected_atoms
            or getattr(self, "_atom_popover_dismissed", False)
            or self.viewport.is_interacting
            or self._review_active
        ):
            pop.hide()
            return
        rect = self.viewport.frame_rect()
        if rect is None:
            pop.hide()
            return
        anchor = (
            self._selection_order[-1]
            if self._selection_order and self._selection_order[-1] in self._selected_atoms
            else sorted(self._selected_atoms)[-1]
        )
        sc = self._vp_scene
        if not (0 <= anchor < len(sc.positions)):
            pop.hide()
            return
        alphas_ov = getattr(sc, "atom_alphas", None)
        if alphas_ov is not None and anchor < len(alphas_ov) and float(alphas_ov[anchor]) <= 0.005:
            pop.hide()
            return
        fx0, fy0, fw, fh = rect
        proj = sc.project_point_px(sc.positions[anchor], fw, fh, self.viewport.res_w, self.viewport.res_h)
        if proj is None:
            pop.hide()
            return
        lx, ly, px_per_a, _dz = proj
        sx = fx0 + lx
        sy = fy0 + ly
        r_px = max(8.0, float(sc.radii[anchor]) * px_per_a)
        sym = str(sc.symbols[anchor]) if anchor < len(sc.symbols) else ""
        xyz = (float(sc.positions[anchor][0]), float(sc.positions[anchor][1]), float(sc.positions[anchor][2]))
        active_col = self._custom_atom_colors.get(anchor, "")
        glow_on = anchor in self._light_atom_indices
        poly_on = bool(self.chk_polyhedra.isChecked()) if hasattr(self, "chk_polyhedra") else False
        pop.set_atom_context(
            atom_label(anchor, sym),
            anchor,
            xyz,
            n_selected=len(self._selected_atoms),
            active_color=active_col,
            glow_active=glow_on,
            poly_active=poly_on,
        )
        hint = pop.sizeHint()
        pw, ph = max(140, hint.width()), max(60, hint.height())
        vw = max(1, self.viewport.width())
        vh = max(1, self.viewport.height())
        s = float(getattr(self, "_ui_scale", 1.0))
        bottom_reserved = round(18 * s)
        for pill in (getattr(self, "selection_strip", None), getattr(self, "review_strip", None), getattr(self, "camera_quick_bar", None)):
            if pill is not None and not pill.isHidden():
                bottom_reserved = max(bottom_reserved, pill.height() + round(28 * s))
        pref_x = sx + r_px + 14.0 * s
        if pref_x + pw > vw - 12:
            pref_x = sx - r_px - 14.0 * s - pw
        px = max(12, min(max(12, vw - pw - 12), int(round(pref_x))))
        py = max(12, min(max(12, vh - ph - bottom_reserved), int(round(sy - ph * 0.5))))
        pop.setGeometry(px, py, pw, ph)
        pop.show()
        pop.raise_()

    def _inspector_width_bounds(self) -> tuple[int, int]:
        s = float(getattr(self, "_ui_scale", 1.0))
        min_w = max(284, round(316 * max(1.0, min(1.12, s))))
        max_w = max(350, round(380 * max(1.0, s)))
        return min_w, max_w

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

    def _stop_inspector_anim(self) -> None:
        anim = getattr(self, "_inspector_anim", None)
        if anim is not None and anim.state() == QPropertyAnimation.State.Running:
            anim.stop()
        if hasattr(self, "tabs") and self.tabs is not None:
            rest = getattr(self, "_inspector_tabs_rest_pos", None)
            if rest is not None:
                self.tabs.move(rest)

    def _finish_inspector_anim(self, target: bool) -> None:
        if not hasattr(self, "sidebar") or not hasattr(self, "splitter"):
            return
        min_w, max_w = self._inspector_width_bounds()
        self.sidebar.setMinimumWidth(min_w)
        self.sidebar.setMaximumWidth(max_w)
        if target:
            self.sidebar.setVisible(True)
            total = max(self.width(), 1024)
            w_ins = max(min_w, min(max_w, int(self._last_inspector_width)))
            self.splitter.setSizes([max(1, total - w_ins), w_ins])
        else:
            self.sidebar.setVisible(False)
        self._reposition_canvas_overlays()

    def _sync_tool_rail_visibility(self) -> None:
        """Show the left ToolRail with a loaded structure on the 3D canvas while any side panel is open."""
        rail = getattr(self, "tool_rail", None)
        if rail is None:
            return
        on_vp = hasattr(self, "canvas_stack") and self.canvas_stack.currentWidget() is self.viewport
        panel_open = bool(self._inspector_open or self.is_agent_panel_open())
        want = bool(on_vp and self._structure_cache is not None and panel_open)
        if rail.isHidden() == want:
            rail.setVisible(want)

    def toggle_full_canvas(self, *, animate: bool = False) -> None:
        """Toggle full-canvas view (Tab): collapse/restore the right Inspector (floating Agent stays independent)."""
        ins_open = bool(self._inspector_open)
        if ins_open:
            self._full_canvas_restore = (True,)
            self.toggle_inspector(False, animate=animate)
            return
        self.toggle_inspector(True, animate=animate)

    def toggle_inspector(self, visible: bool | None = None, *, animate: bool = False) -> None:
        """Show or hide the collapsible Right Inspector so the 3D viewport can take 100% width."""
        if getattr(self, "_toggling_inspector", False):
            return
        self._toggling_inspector = True
        try:
            target = (not self._inspector_open) if visible is None else bool(visible)
            self._inspector_open = target
            self._stop_inspector_anim()
            if not target and hasattr(self, "sidebar"):
                fw = QApplication.focusWidget()
                if fw is not None and (fw is self.sidebar or self.sidebar.isAncestorOf(fw)):
                    if (
                        hasattr(self, "viewport")
                        and hasattr(self, "canvas_stack")
                        and self.canvas_stack.currentWidget() is self.viewport
                        and self.viewport.isVisible()
                    ):
                        self.viewport.setFocus(Qt.FocusReason.OtherFocusReason)
                    else:
                        fw.clearFocus()
            if hasattr(self, "btn_toggle_inspector"):
                self.btn_toggle_inspector.blockSignals(True)
                self.btn_toggle_inspector.setChecked(target)
                self.btn_toggle_inspector.blockSignals(False)

            # Rail visibility first so the splitter + rail width change land in the same GL resize.
            self._sync_tool_rail_visibility()
            # Resize splitter/GL viewport at most ONCE to avoid repeated WGL FBO reallocations.
            self._finish_inspector_anim(target)

            # Lightweight horizontal content slide on open (zero QGraphicsOpacityEffect / zero GL resize).
            if (
                target
                and bool(animate)
                and self.isVisible()
                and os.environ.get("QT_QPA_PLATFORM", "").strip().lower() != "offscreen"
                and hasattr(self, "tabs")
            ):
                rest = self.tabs.pos()
                self._inspector_tabs_rest_pos = rest
                start = QPoint(rest.x() + 20, rest.y())
                self.tabs.move(start)
                anim = QPropertyAnimation(self.tabs, b"pos", self)
                anim.setDuration(105)
                anim.setEasingCurve(QEasingCurve.Type.OutCubic)
                anim.setStartValue(start)
                anim.setEndValue(rest)
                self._inspector_anim = anim
                anim.start()

            self._sync_favorite_toolbar_states()
            self._sync_top_nav_pills()
            self._sync_bottom_pills()
        finally:
            self._toggling_inspector = False

    def active_layer_index(self) -> int:
        """Index into ``_layer_workspace.layers`` for the active (or last-used) Layer tab."""
        ws = getattr(self, "_layer_workspace", None)
        if ws is None or not ws.layers:
            return 0
        if hasattr(self, "tabs"):
            cur = self.tabs.currentIndex()
            if cur in TOP_BAR_LAYER_IDS:
                idx = TOP_BAR_LAYER_IDS.index(cur)
                if 0 <= idx < len(ws.layers):
                    self._last_active_layer_id = ws.layers[idx].id
                    return idx
        last_id = str(getattr(self, "_last_active_layer_id", "") or "")
        if last_id:
            li = ws.index_of_layer_id(last_id)
            if li is not None:
                return li
        return 0

    def active_layer_id(self) -> str:
        ws = getattr(self, "_layer_workspace", None)
        if ws is None or not ws.layers:
            return "layer_1"
        return ws.layers[self.active_layer_index()].id

    def tab_index(self, key: Any) -> int:
        """Return the ``QTabWidget`` page index for View (0), Layer N (1..6), or a fine-grained tool key."""
        if isinstance(key, int) and not isinstance(key, bool):
            return key if 0 <= key < (self.tabs.count() if hasattr(self, "tabs") else len(PAGE_KEYS)) else 0
        raw = str(key or "").strip().lower()
        if TAB_KEY_ALIASES.get(raw, raw) == AGENT_PANEL_KEY:
            return -1
        ws = getattr(self, "_layer_workspace", None)
        if raw == "view" or TAB_KEY_ALIASES.get(raw) == "view":
            return LAYER_VIEW_ID
        if ws is not None:
            l_by_id = ws.index_of_layer_id(raw)
            if l_by_id is not None:
                return TOP_BAR_LAYER_IDS[l_by_id]
        if raw in PAGE_KEYS:
            idx = PAGE_KEYS.index(raw)
            if idx == 0:
                return LAYER_VIEW_ID
            if ws is not None and (idx - 1) < len(ws.layers):
                return idx
        tool_key = resolve_feature_tool(raw)
        if tool_key == "view":
            return LAYER_VIEW_ID
        if ws is not None:
            owner = ws.layer_index_of_tool(tool_key)
            if owner is not None:
                return TOP_BAR_LAYER_IDS[owner]
        return TOP_BAR_LAYER_IDS[self.active_layer_index()]

    def active_tab_key(self) -> str:
        """Return ``'view'`` or the active layer id (``'layer_1'``, ``'layer_2'``, ...)."""
        if not hasattr(self, "tabs"):
            return "view"
        cur = self.tabs.currentIndex()
        if cur == LAYER_VIEW_ID:
            return "view"
        ws = getattr(self, "_layer_workspace", None)
        if ws is not None and cur in TOP_BAR_LAYER_IDS:
            idx = TOP_BAR_LAYER_IDS.index(cur)
            if 0 <= idx < len(ws.layers):
                return ws.layers[idx].id
        return normalize_tab_key(cur)

    def is_module_visible(self, module_key: str) -> bool:
        """True when *module_key* / tool key lives on the currently selected inspector page."""
        if not hasattr(self, "tabs"):
            return False
        cur = self.tabs.currentIndex()
        raw = str(module_key or "").strip().lower()
        if raw in ("view", "scene", "display"):
            return cur == LAYER_VIEW_ID
        tool_key = resolve_feature_tool(raw)
        if tool_key == "view":
            return cur == LAYER_VIEW_ID
        ws = getattr(self, "_layer_workspace", None)
        if ws is not None and cur in TOP_BAR_LAYER_IDS:
            l_idx = TOP_BAR_LAYER_IDS.index(cur)
            if 0 <= l_idx < len(ws.layers):
                if tool_key in ws.layers[l_idx].tools:
                    return True
                spec = TOOL_BY_KEY.get(tool_key)
                if spec is not None and spec.pipeline_kind is not None:
                    return True
                # Pipeline stack itself is always hosted on the active Layer tab
                if raw in ("pipeline", "pipeline_properties", "layers", "modifiers"):
                    return True
        return False

    def is_tab_active(self, key: str) -> bool:
        """True when *key* names the active page/module, or (for agent aliases) when Agent is open."""
        raw = str(key or "").strip().lower()
        if TAB_KEY_ALIASES.get(raw, raw) == AGENT_PANEL_KEY:
            return self.is_agent_panel_open()
        if not hasattr(self, "tabs"):
            return False
        if raw in PAGE_KEYS:
            return self.active_tab_key() == raw
        return self.is_module_visible(raw)

    def set_active_tab(self, key: Any) -> None:
        """Open the inspector on a page or module; agent aliases open the independent Studio Agent."""
        self.switch_tab(key)

    def open_inspector_tab(self, key: Any) -> None:
        """Alias of :meth:`set_active_tab` kept for scripts and the agent bridge."""
        self.switch_tab(key)

    def _on_nav_mode_clicked(self, tab: Any) -> None:
        """Handle clicks on ``TopModeBar`` segments (View, Layer 1..N, or '+' add layer)."""
        if isinstance(tab, int) and not isinstance(tab, bool):
            if tab == TOP_BAR_ADD_LAYER_ID:
                self.add_layer_tab()
                return
            if not self._inspector_open:
                self.toggle_inspector(True, animate=True)
            prev_idx = self.tabs.currentIndex()
            if 0 <= tab < self.tabs.count():
                self.tabs.setCurrentIndex(tab)
            if prev_idx == tab:
                self._sync_favorite_toolbar_states()
                self._sync_top_nav_pills()
                self._sync_bottom_pills()
            return
        self.switch_tab(tab)

    def _on_top_mode_context_menu(self, seg_id: int, global_pos: Any) -> None:
        """Right-click menu on Layer tabs: toggle ON/OFF, rename, merge, or remove."""
        if seg_id in TOP_BAR_LAYER_IDS:
            l_idx = TOP_BAR_LAYER_IDS.index(seg_id)
            if 0 <= l_idx < len(self._layer_workspace.layers):
                self._show_layer_context_menu(l_idx, global_pos)

    def _show_layer_context_menu(self, layer_idx: int, global_pos: Any) -> None:
        ws = self._layer_workspace
        if not (0 <= layer_idx < len(ws.layers)):
            return
        lyr = ws.layers[layer_idx]
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        act_en = menu.addAction(f"{'Disable' if lyr.enabled else 'Enable'} {lyr.name}".replace("&", "&&"))
        act_en.triggered.connect(lambda _c=False, i=layer_idx, en=not lyr.enabled: self.set_layer_tab_enabled(i, en))
        menu.addAction("Rename Layer…", lambda i=layer_idx: self._prompt_rename_layer(i))
        if len(ws.layers) > 1:
            merge_sub = menu.addMenu("Merge Layer Into")
            for j, dst in enumerate(ws.layers):
                if j == layer_idx:
                    continue
                merge_sub.addAction(
                    dst.name.replace("&", "&&"),
                    lambda s=layer_idx, d=j: self.merge_layer_tabs(s, d),
                )
        if hasattr(self, "doc") and self.doc.edit_journal:
            menu.addAction("Merge Active Layers → New Tab", lambda: self.apply_pipeline_action("flatten_edit_layers"))
        if len(ws.layers) > 1:
            menu.addSeparator()
            menu.addAction(
                f"Remove '{lyr.name}'".replace("&", "&&"),
                lambda i=layer_idx: self.remove_layer_tab(i),
            )
        menu.exec(global_pos)

    def _build_layer_page(
        self, layer_slot_idx: int
    ) -> tuple[QScrollArea, QWidget, LayerHeaderBar, QPushButton, ToolCatalogWidget, QVBoxLayout, QVBoxLayout]:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 2, 4, 10)
        lay.setSpacing(8)

        hdr = LayerHeaderBar(inner)
        hdr.enabled_toggled.connect(lambda on, idx=layer_slot_idx: self.set_layer_tab_enabled(idx, on))
        hdr.merge_to_tab_requested.connect(lambda: self.apply_pipeline_action("flatten_edit_layers"))
        hdr.menu_requested.connect(
            lambda anchor, idx=layer_slot_idx: self._show_layer_context_menu(
                idx, anchor.mapToGlobal(QPoint(0, anchor.height() + 4))
            )
        )
        lay.addWidget(hdr)

        btn_add = QPushButton("+ Add Modification / Tool ▾", inner)
        btn_add.setProperty("compact", "true")
        btn_add.setCheckable(True)
        btn_add.setChecked(False)
        btn_add.setMinimumWidth(0)
        btn_add.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        btn_add.setToolTip("Browse all tools & modifiers and insert them in order into this Layer")
        lay.addWidget(btn_add)

        catalog = ToolCatalogWidget(inner)
        catalog.hide()
        btn_add.toggled.connect(
            lambda shown, c=catalog, b=btn_add: (
                c.setVisible(shown),
                b.setText("+ Add Modification / Tool ▴" if shown else "+ Add Modification / Tool ▾"),
            )
        )
        catalog.tool_selected.connect(lambda tk, idx=layer_slot_idx: self._on_catalog_tool_picked(idx, tk))
        lay.addWidget(catalog)

        pipe_host = QWidget(inner)
        pipe_host.setMinimumWidth(0)
        pipe_slot = QVBoxLayout(pipe_host)
        pipe_slot.setContentsMargins(0, 0, 0, 0)
        pipe_slot.setSpacing(0)
        lay.addWidget(pipe_host)

        tools_host = QWidget(inner)
        tools_host.setMinimumWidth(0)
        tool_lay = QVBoxLayout(tools_host)
        tool_lay.setContentsMargins(0, 0, 0, 0)
        tool_lay.setSpacing(8)
        lay.addWidget(tools_host)
        lay.addStretch(1)
        return self._wrap_scroll(inner), inner, hdr, btn_add, catalog, pipe_slot, tool_lay

    def _build_layer_tool_cards(self) -> dict[str, LayerToolCard]:
        """Wrap every fine-grained tool in ``TOOL_CATALOG`` into a reorderable ``LayerToolCard``."""
        cards: dict[str, LayerToolCard] = {}

        def _prep_sec(sec: CollapsibleSection) -> CollapsibleSection:
            sec.header_btn.hide()
            sec.set_expanded(True, animate=False)
            sec.body.setObjectName("CardGroup")
            sec.body_layout.setContentsMargins(0, 0, 0, 0)
            return sec

        # Composite focused boxes for multi-part fine-grained tools
        coords_box = QWidget()
        cl = QVBoxLayout(coords_box)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(6)
        cl.addWidget(_prep_sec(self.sec_coordinates))
        cl.addWidget(self.btn_export_structure)
        cl.addWidget(self.build_operations_panel.btn_export_script)

        cutaway_box = QWidget()
        cut_l = QVBoxLayout(cutaway_box)
        cut_l.setContentsMargins(0, 0, 0, 0)
        cut_l.setSpacing(6)
        cut_l.addWidget(self.chk_z_depth_fade)
        cut_l.addWidget(_prep_sec(self.sec_slicing))

        lighting_box = QWidget()
        ll = QVBoxLayout(lighting_box)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(6)
        ll.addWidget(self.sec_key_light)
        ll.addWidget(self.sec_camera_shots)
        ll.addWidget(self.sec_bokeh)

        raw_map: dict[str, QWidget] = {
            "slab_builder": _prep_sec(self.build_operations_panel.sec_slab_builder),
            "fragments": _prep_sec(self.mol_builder_panel.sec_mol_fragments),
            "pack_box": _prep_sec(self.mol_builder_panel.sec_mol_pack),
            "cap_smiles": _prep_sec(self.mol_builder_panel.sec_mol_cap_smiles),
            "relax": _prep_sec(self.mol_builder_panel.sec_mol_relax),
            "pes_scan": _prep_sec(self.mol_builder_panel.sec_mol_scan),
            "supercell": _prep_sec(self.build_operations_panel.sec_supercell_ops),
            "cell_transform": _prep_sec(self.build_operations_panel.sec_cell_transform),
            "constraints": _prep_sec(self.build_operations_panel.sec_constraints),
            "coordinates": coords_box,
            "color_by": self._color_by_widget,
            "vectors": _prep_sec(self.sec_vectors),
            "symmetry": _prep_sec(self.sec_symmetry),
            "lattice_planes": _prep_sec(self.sec_lattice_planes),
            "topology_bonds": self._module_widgets["topology_polyhedra"],
            "volumetric": self._module_widgets["volumetric"],
            "analysis_plots": self._module_widgets["analysis_plots"],
            "cutaway": cutaway_box,
            "visibility_fade": _prep_sec(self.sec_visibility_fade),
            "per_atom": _prep_sec(self.sec_per_atom),
            "atom_lights": _prep_sec(self.sec_atom_lights),
            "annotations_findings": self._module_widgets["annotations_findings"],
            "lighting_camera": lighting_box,
            "render_export": _prep_sec(self.sec_render_export),
        }

        for spec in TOOL_CATALOG:
            if spec.pipeline_kind is not None:
                continue
            w = raw_map.get(spec.key)
            if w is None:
                continue
            card = LayerToolCard(spec, w)
            card.move_up_requested.connect(lambda tk: self.move_layer_tool(tk, -1))
            card.move_down_requested.connect(lambda tk: self.move_layer_tool(tk, +1))
            card.remove_requested.connect(lambda tk: self.remove_layer_tool(tk))
            cards[spec.key] = card
        return cards

    def _mount_pipeline_panel_on_active_layer(self) -> None:
        panel = getattr(self, "pipeline_panel", None)
        if panel is None or not hasattr(self, "_layer_pipeline_slots"):
            return
        l_idx = self.active_layer_index()
        slot = self._layer_pipeline_slots[l_idx]
        if slot.indexOf(panel) < 0:
            slot.addWidget(panel)
        panel.show()

    def _on_active_layer_tab_changed(self, idx: int) -> None:
        ws = getattr(self, "_layer_workspace", None)
        if ws is None:
            return
        if idx in TOP_BAR_LAYER_IDS:
            l_idx = TOP_BAR_LAYER_IDS.index(idx)
            if 0 <= l_idx < len(ws.layers):
                lyr = ws.layers[l_idx]
                self._last_active_layer_id = lyr.id
                if hasattr(self, "doc"):
                    self.doc.active_layer = lyr.id
                self._mount_pipeline_panel_on_active_layer()
                self._layer_catalogs[l_idx].refresh_badges(ws, l_idx)
                if hasattr(self, "_refresh_pipeline_panel"):
                    self._refresh_pipeline_panel()
                if "fragments" in lyr.tools or "pack_box" in lyr.tools:
                    if hasattr(self, "mol_builder_panel") and self.mol_builder_panel is not None:
                        self.mol_builder_panel.ensure_library()
                        self._sync_mol_builder_panel()
                if "coordinates" in lyr.tools and getattr(self, "_structure_cache", None) is not None and hasattr(self, "_refresh_atom_list"):
                    self._refresh_atom_list()

    def _sync_layer_enabled_from_doc(self) -> None:
        """Sync ``_layer_workspace`` tabs & enabled flags from ``self.doc`` (creating missing layer tabs if referenced)."""
        ws = getattr(self, "_layer_workspace", None)
        if ws is None or not hasattr(self, "doc"):
            return
        off = set(self.doc.disabled_layers)
        ref_ids: list[str] = []
        for lid in sorted(off):
            if lid not in ref_ids:
                ref_ids.append(lid)
        for op in self.doc.edit_journal:
            if op.layer not in ref_ids:
                ref_ids.append(op.layer)
        for st in self.doc.pipeline:
            if st.layer not in ref_ids:
                ref_ids.append(st.layer)
        changed = False
        overflow_ids: list[str] = []
        for lid in ref_ids:
            if ws.index_of_layer_id(lid) is None:
                if ws.can_add_layer():
                    from atmos_studio.qt_gui.layer_workspace import LayerConfig

                    suffix = lid.split("_")[-1]
                    label = f"Layer {suffix}" if suffix.isdigit() else lid[:18]
                    ws.layers = ws.layers + (LayerConfig(lid, label, (), lid not in off),)
                    ws.sync_next_seq()
                    changed = True
                else:
                    overflow_ids.append(lid)
        if overflow_ids:
            msg = f"Document references more than {MAX_LAYER_TABS} layers; hidden: {', '.join(overflow_ids)}"
            if hasattr(self, "_append_log"):
                self._append_log(f"Warning: {msg}")
            if hasattr(self, "_flash_status"):
                self._flash_status(msg, 4200)
        for i, lyr in enumerate(ws.layers):
            if ws.set_layer_enabled(i, lyr.id not in off):
                changed = True
        if changed:
            self._apply_inspector_layout(persist=False)
        else:
            self._sync_layer_headers()

    def _sync_layer_headers(self) -> None:
        ws = getattr(self, "_layer_workspace", None)
        if ws is None or not hasattr(self, "_layer_headers"):
            return
        has_edits = bool(
            hasattr(self, "_active_exportable_edit_ops")
            and self._active_exportable_edit_ops()
        )
        for idx, lyr in enumerate(ws.layers):
            if idx < len(self._layer_headers):
                self._layer_headers[idx].configure(lyr.name, enabled=lyr.enabled, has_any_edits=has_edits)

    def _on_catalog_tool_picked(self, layer_idx: int, tool_key: str) -> None:
        spec = TOOL_BY_KEY.get(tool_key)
        if spec is None:
            return
        if spec.pipeline_kind is not None:
            self._mount_pipeline_panel_on_active_layer()
            self.pipeline_panel.open_editor(spec.pipeline_kind)
            self._layer_add_btns[layer_idx].setChecked(False)
            return
        self.add_layer_tool(layer_idx, tool_key, expand=True)

    # ---- Layer Workspace Actions & Persistence ----

    def _restore_inspector_layout_settings(self, qs: Any) -> None:
        self._custom_inspector_presets = load_custom_presets(qs)
        self._inspector_layout = load_inspector_layout(qs)
        self._layer_workspace = load_layer_workspace(qs)
        if hasattr(self, "doc"):
            self.doc.disabled_layers = {l.id for l in self._layer_workspace.layers if not l.enabled}
            self.doc.active_layer = self._layer_workspace.layers[0].id
        self._apply_inspector_layout(persist=False)
        # Auto-open the scrollable tool catalog on startup for empty layers
        for l_idx, lyr in enumerate(self._layer_workspace.layers):
            if not lyr.tools and l_idx < len(self._layer_add_btns):
                self._layer_add_btns[l_idx].setChecked(True)

    def _save_inspector_layout_settings(self, qs: Any) -> None:
        if hasattr(self, "_inspector_layout"):
            save_inspector_layout(qs, self._inspector_layout)
        if hasattr(self, "_custom_inspector_presets"):
            save_custom_presets(qs, self._custom_inspector_presets)
        if hasattr(self, "_layer_workspace"):
            save_layer_workspace(qs, self._layer_workspace)

    def _apply_inspector_layout(self, *, persist: bool = True) -> None:
        if not hasattr(self, "_tool_cards") or not hasattr(self, "tabs"):
            return
        ws = self._layer_workspace
        # 1. Park all tool cards cleanly (never setParent(None))
        for tl in self._layer_tool_layouts:
            for i in range(tl.count() - 1, -1, -1):
                it = tl.itemAt(i)
                w = it.widget() if it is not None else None
                if w is not None:
                    tl.takeAt(i)
                    w.hide()
                    self._module_parking_layout.addWidget(w)

        # 2. Mount ordered fine-grained tool cards into each active Layer tab
        for l_idx in range(MAX_LAYER_TABS):
            tl = self._layer_tool_layouts[l_idx]
            if l_idx < len(ws.layers):
                lyr = ws.layers[l_idx]
                self.tabs.setTabText(TOP_BAR_LAYER_IDS[l_idx], lyr.name)
                for pos, tk in enumerate(lyr.tools):
                    card = self._tool_cards.get(tk)
                    if card is not None:
                        self._module_parking_layout.removeWidget(card)
                        tl.addWidget(card)
                        card.set_order_bounds(is_first=pos == 0, is_last=pos == len(lyr.tools) - 1)
                        card.show()
                if "fragments" in lyr.tools or "pack_box" in lyr.tools:
                    if hasattr(self, "mol_builder_panel") and self.mol_builder_panel is not None:
                        self.mol_builder_panel.ensure_library()
                self._layer_catalogs[l_idx].refresh_badges(ws, l_idx)
            else:
                self.tabs.setTabText(TOP_BAR_LAYER_IDS[l_idx], f"Layer {l_idx + 1}")
            self._layer_inners[l_idx].adjustSize()

        # 3. Sync TopModeBar: [ View | Layer 1 | Layer 2 | ... | + ]
        nav_items: list[tuple[int, str, str]] = [
            (LAYER_VIEW_ID, "View", "Core representation, overlays, boundary & quick selection"),
        ]
        ghost_ids: set[int] = set()
        for l_idx, lyr in enumerate(ws.layers):
            seg_id = TOP_BAR_LAYER_IDS[l_idx]
            label = lyr.name if lyr.enabled else f"○ {lyr.name}"
            tool_names = ", ".join(TOOL_BY_KEY[t].title for t in lyr.tools if t in TOOL_BY_KEY) or "Pick tools from + Add"
            state_note = "" if lyr.enabled else " [OFF]"
            nav_items.append((seg_id, label, f"{lyr.name}{state_note}: {tool_names} (right-click for Layer options)"))
            if not lyr.enabled:
                ghost_ids.add(seg_id)
        action_ids: set[int] = set()
        if ws.can_add_layer():
            nav_items.append((TOP_BAR_ADD_LAYER_ID, "+", f"Add a new Layer tab (up to {MAX_LAYER_TABS})"))
            action_ids.add(TOP_BAR_ADD_LAYER_ID)
        if hasattr(self, "top_mode_bar"):
            self.top_mode_bar.set_items(nav_items, ghost_ids=ghost_ids, action_ids=action_ids)

        # 4. Keep current page valid & sync active_layer, pipeline panel, and layer headers
        valid_pages = {LAYER_VIEW_ID} | {TOP_BAR_LAYER_IDS[i] for i in range(len(ws.layers))}
        if self.tabs.currentIndex() not in valid_pages:
            self.tabs.setCurrentIndex(TOP_BAR_LAYER_IDS[0])
        if hasattr(self, "doc"):
            self.doc.active_layer = self.active_layer_id()
        self._mount_pipeline_panel_on_active_layer()
        self._sync_layer_headers()
        self._sync_top_nav_pills()
        self._sync_bottom_pills()
        if hasattr(self, "_refresh_pipeline_panel"):
            self._refresh_pipeline_panel()
        if persist and hasattr(self, "_save_qsettings"):
            self._save_qsettings()

    def add_layer_tab(self, name: str | None = None, tools: Sequence[str] = (), *, switch: bool = True) -> int | None:
        idx = self._layer_workspace.add_layer(name=name, tools=tools)
        if idx is None:
            if hasattr(self, "_flash_status"):
                self._flash_status(f"Maximum {MAX_LAYER_TABS} Layer tabs reached", 2400)
            return None
        self._apply_inspector_layout(persist=True)
        if switch:
            if not self._inspector_open:
                self.toggle_inspector(True, animate=True)
            self.tabs.setCurrentIndex(TOP_BAR_LAYER_IDS[idx])
            if not tools:
                self._layer_add_btns[idx].setChecked(True)
        return idx

    def remove_layer_tab(self, layer_idx: int) -> bool:
        removed = self._layer_workspace.remove_layer(layer_idx)
        if removed is None:
            return False
        if hasattr(self, "doc"):
            self.apply_pipeline_action("remove_layer_items", layer_id=removed.id)
        self._apply_inspector_layout(persist=True)
        return True

    def rename_layer_tab(self, layer_idx: int, name: str) -> bool:
        if not self._layer_workspace.rename_layer(layer_idx, name):
            return False
        self._apply_inspector_layout(persist=True)
        return True

    def _prompt_rename_layer(self, layer_idx: int) -> None:
        if not (0 <= layer_idx < len(self._layer_workspace.layers)):
            return
        cur = self._layer_workspace.layers[layer_idx].name
        from PySide6.QtWidgets import QInputDialog

        text, ok = QInputDialog.getText(self, "Rename Layer Tab", "Layer name:", text=cur)
        if ok and text.strip():
            self.rename_layer_tab(layer_idx, text.strip())

    def set_layer_tab_enabled(self, layer_idx: int, enabled: bool) -> bool:
        ws = self._layer_workspace
        if not (0 <= layer_idx < len(ws.layers)):
            return False
        lyr = ws.layers[layer_idx]
        changed = ws.set_layer_enabled(layer_idx, enabled)
        if hasattr(self, "doc"):
            self.apply_pipeline_action("set_layer_enabled", layer_id=lyr.id, enabled=bool(enabled))
        if changed:
            self._apply_inspector_layout(persist=True)
            if hasattr(self, "_flash_status"):
                self._flash_status(f"{lyr.name} {'enabled' if enabled else 'muted (OFF)'}", 2000)
        return True

    def merge_layer_tabs(self, src_idx: int, dst_idx: int) -> bool:
        ws = self._layer_workspace
        if src_idx == dst_idx or not (0 <= src_idx < len(ws.layers)) or not (0 <= dst_idx < len(ws.layers)):
            return False
        src_lyr = ws.layers[src_idx]
        dst_lyr = ws.layers[dst_idx]
        ws.merge_tools(src_idx, dst_idx)
        if hasattr(self, "doc"):
            self.apply_pipeline_action("merge_layer_into", src_layer=src_lyr.id, dst_layer=dst_lyr.id)
        new_dst_idx = ws.index_of_layer_id(dst_lyr.id)
        self._apply_inspector_layout(persist=True)
        if new_dst_idx is not None:
            self.tabs.setCurrentIndex(TOP_BAR_LAYER_IDS[new_dst_idx])
        if hasattr(self, "_flash_status"):
            self._flash_status(f"Merged '{src_lyr.name}' into '{dst_lyr.name}'", 2400)
        return True

    def add_layer_tool(self, layer_idx: int, tool_key: str, *, expand: bool = True) -> bool:
        ws = self._layer_workspace
        if not (0 <= layer_idx < len(ws.layers)):
            return False
        owner = ws.layer_index_of_tool(tool_key)
        changed, moved_from = ws.add_tool(layer_idx, tool_key)
        if changed:
            self._apply_inspector_layout(persist=True)
            spec = TOOL_BY_KEY.get(tool_key)
            if moved_from is not None and spec is not None and hasattr(self, "_flash_status"):
                self._flash_status(f"Moved '{spec.title}' to {ws.layers[layer_idx].name}", 2000)
        card = self._tool_cards.get(tool_key)
        if card is not None and expand:
            card.set_expanded(True)
            scroll = self.layer_scrolls[layer_idx]
            if scroll.widget() is not None and scroll.widget().layout() is not None:
                scroll.widget().layout().activate()
            scroll.ensureWidgetVisible(card)
            QTimer.singleShot(0, scroll, lambda s=scroll, c=card: s.ensureWidgetVisible(c))
        if tool_key == "coordinates" and getattr(self, "_structure_cache", None) is not None and hasattr(self, "_refresh_atom_list"):
            self._refresh_atom_list()
        elif tool_key in ("fragments", "pack_box", "cap_smiles", "relax", "pes_scan") and hasattr(self, "_sync_mol_builder_panel"):
            if hasattr(self, "mol_builder_panel") and self.mol_builder_panel is not None:
                self.mol_builder_panel.ensure_library()
            self._sync_mol_builder_panel()
        return changed or owner == layer_idx

    def remove_layer_tool(self, tool_key: str) -> bool:
        owner = self._layer_workspace.layer_index_of_tool(tool_key)
        if owner is None:
            return False
        if not self._layer_workspace.remove_tool(owner, tool_key):
            return False
        self._apply_inspector_layout(persist=True)
        return True

    def move_layer_tool(self, tool_key: str, delta: int) -> bool:
        owner = self._layer_workspace.layer_index_of_tool(tool_key)
        if owner is None:
            return False
        if not self._layer_workspace.move_tool(owner, tool_key, delta):
            return False
        self._apply_inspector_layout(persist=True)
        return True

    def apply_inspector_preset(self, preset_key: str, *, persist: bool = True) -> bool:
        ok = self._inspector_layout.apply_preset(preset_key, self._custom_inspector_presets)
        if not ok:
            return False
        self._visitor_module = None
        self._apply_inspector_layout(persist=persist)
        spec = BUILTIN_PRESET_BY_KEY.get(preset_key) or next(
            (p for p in self._custom_inspector_presets if p.key == preset_key), None
        )
        if spec is not None and hasattr(self, "_flash_status"):
            self._flash_status(f"Workspace preset: {spec.title}", 2000)
        return True

    def save_custom_inspector_preset(self, title: str) -> PresetSpec | None:
        cleaned = " ".join(str(title or "").split()).strip()[:28]
        if not cleaned:
            return None
        # Update in-place if the exact title already exists; otherwise build a unique Unicode-safe key.
        existing_same = next((p for p in self._custom_inspector_presets if p.title.casefold() == cleaned.casefold()), None)
        if existing_same is not None:
            key = existing_same.key
        else:
            slug = re.sub(r"\W+", "_", cleaned.lower()).strip("_") or "preset"
            taken = {p.key for p in self._custom_inspector_presets}
            key = f"user:{slug}"
            n = 2
            while key in taken:
                key = f"user:{slug}_{n}"
                n += 1
        existing = [p for p in self._custom_inspector_presets if p.key != key]
        spec = PresetSpec(
            key=key,
            title=cleaned,
            summary="Custom workspace preset",
            decks=self._inspector_layout.decks,
            builtin=False,
        )
        self._custom_inspector_presets = existing + [spec]
        self._inspector_layout.preset = spec.key
        self._apply_inspector_layout(persist=True)
        if hasattr(self, "_flash_status"):
            self._flash_status(f"Saved preset '{cleaned}'", 2200)
        return spec

    def delete_custom_inspector_preset(self, preset_key: str) -> bool:
        before = len(self._custom_inspector_presets)
        self._custom_inspector_presets = [p for p in self._custom_inspector_presets if p.key != preset_key]
        if len(self._custom_inspector_presets) == before:
            return False
        if self._inspector_layout.preset == preset_key:
            self._inspector_layout.preset = "custom" if self._inspector_layout.decks else DEFAULT_PRESET_KEY
        self._apply_inspector_layout(persist=True)
        return True

    def add_inspector_deck(self, name: str | None = None, modules: Sequence[str] = (), *, switch: bool = True) -> int | None:
        idx = self._inspector_layout.add_deck(name=name, modules=modules)
        if idx is None:
            if hasattr(self, "_flash_status"):
                self._flash_status(f"Maximum {MAX_CUSTOM_DECKS} custom module tabs reached", 2400)
            return None
        self._apply_inspector_layout(persist=True)
        if switch:
            if not self._inspector_open:
                self.toggle_inspector(True, animate=True)
            self.tabs.setCurrentIndex(TOP_BAR_DECK_IDS[idx])
        return idx

    def remove_inspector_deck(self, deck_idx: int) -> bool:
        if not self._inspector_layout.remove_deck(deck_idx):
            return False
        self._apply_inspector_layout(persist=True)
        return True

    def rename_inspector_deck(self, deck_idx: int, name: str) -> bool:
        if not self._inspector_layout.rename_deck(deck_idx, name):
            return False
        self._apply_inspector_layout(persist=True)
        return True

    def _prompt_rename_deck(self, deck_idx: int) -> None:
        if not (0 <= deck_idx < len(self._inspector_layout.decks)):
            return
        cur = self._inspector_layout.decks[deck_idx].name
        from PySide6.QtWidgets import QInputDialog

        text, ok = QInputDialog.getText(self, "Rename Module Tab", "Tab name:", text=cur)
        if ok and text.strip():
            self.rename_inspector_deck(deck_idx, text.strip())

    def add_inspector_module(self, deck_idx: int, module_key: str) -> bool:
        changed, moved_from = self._inspector_layout.add_module(deck_idx, module_key)
        if not changed:
            return False
        self._apply_inspector_layout(persist=True)
        spec = MODULE_BY_KEY.get(module_key)
        if moved_from is not None and spec is not None and hasattr(self, "_flash_status"):
            dst_name = self._inspector_layout.decks[deck_idx].name
            self._flash_status(f"Moved '{spec.title}' to {dst_name}", 2200)
        return True

    def remove_inspector_module(self, deck_idx: int, module_key: str) -> bool:
        if not self._inspector_layout.remove_module(deck_idx, module_key):
            return False
        self._apply_inspector_layout(persist=True)
        return True

    def move_inspector_module(self, deck_idx: int, module_key: str, delta: int) -> bool:
        if not self._inspector_layout.move_module(deck_idx, module_key, delta):
            return False
        self._apply_inspector_layout(persist=True)
        return True

    def close_visitor_module(self) -> None:
        if self._visitor_module is None:
            return
        self._visitor_module = None
        self._apply_inspector_layout(persist=False)

    def pin_visitor_module(self, target_deck_idx: int) -> bool:
        mod_key = self._visitor_module
        if not mod_key or mod_key not in MODULE_BY_KEY:
            return False
        spec = MODULE_BY_KEY[mod_key]
        if target_deck_idx < 0:
            new_idx = self.add_inspector_deck(name=spec.title, modules=(mod_key,), switch=True)
            return new_idx is not None
        ok = self.add_inspector_module(target_deck_idx, mod_key)
        if ok:
            self.tabs.setCurrentIndex(TOP_BAR_DECK_IDS[target_deck_idx])
        return ok

    def reveal_module(self, module_key: str, *, section: QWidget | None = None) -> QScrollArea | None:
        """Open the inspector on *module_key* / fine-grained tool, mounting it in the active Layer if needed."""
        raw = str(module_key or "").strip().lower()
        if not self._inspector_open and hasattr(self, "toggle_inspector"):
            self.toggle_inspector(True, animate=False)
        ws = self._layer_workspace
        if raw in ("view", "scene", "display"):
            self.tabs.setCurrentIndex(LAYER_VIEW_ID)
            target_scroll = self.view_scroll
            target_widget = section
        elif raw in ("pipeline", "pipeline_properties", "layers", "modifiers"):
            l_idx = self.active_layer_index()
            self.tabs.setCurrentIndex(TOP_BAR_LAYER_IDS[l_idx])
            self._mount_pipeline_panel_on_active_layer()
            target_scroll = self.layer_scrolls[l_idx]
            target_widget = section or self.pipeline_panel
        else:
            tool_key = resolve_feature_tool(raw)
            if section is not None:
                # Prefer the exact fine-grained tool card owning *section* if present
                for tk, card in self._tool_cards.items():
                    if section is card or section is card.body_widget or card.isAncestorOf(section):
                        tool_key = tk
                        break
            if tool_key == "view":
                self.tabs.setCurrentIndex(LAYER_VIEW_ID)
                target_scroll = self.view_scroll
                target_widget = section
            else:
                spec = TOOL_BY_KEY.get(tool_key)
                if spec is not None and spec.pipeline_kind is not None:
                    l_idx = self.active_layer_index()
                    self.tabs.setCurrentIndex(TOP_BAR_LAYER_IDS[l_idx])
                    self._mount_pipeline_panel_on_active_layer()
                    self.pipeline_panel.open_editor(spec.pipeline_kind)
                    target_scroll = self.layer_scrolls[l_idx]
                    target_widget = self.pipeline_panel
                else:
                    owner = ws.layer_index_of_tool(tool_key)
                    if owner is None:
                        owner = self.active_layer_index()
                        ws.add_tool(owner, tool_key)
                        self._apply_inspector_layout(persist=False)
                    self.tabs.setCurrentIndex(TOP_BAR_LAYER_IDS[owner])
                    target_scroll = self.layer_scrolls[owner]
                    card = self._tool_cards.get(tool_key)
                    if card is not None:
                        card.set_expanded(True)
                    target_widget = section or card
        if section is not None and hasattr(section, "set_expanded"):
            section.set_expanded(True, animate=False)
            parent = section.parentWidget()
            while parent is not None and parent is not target_scroll:
                if isinstance(parent, (CollapsibleSection, LayerToolCard)) and not parent.is_expanded():
                    parent.set_expanded(True) if isinstance(parent, LayerToolCard) else parent.set_expanded(True, animate=False)
                parent = parent.parentWidget()
        if target_widget is not None:
            if target_scroll.widget() is not None and target_scroll.widget().layout() is not None:
                target_scroll.widget().layout().activate()
            target_scroll.ensureWidgetVisible(target_widget)
            QTimer.singleShot(
                0,
                target_scroll,
                lambda s=target_scroll, w=target_widget: s.ensureWidgetVisible(w),
            )
        self._sync_top_nav_pills()
        self._sync_bottom_pills()
        return target_scroll

    def reveal(self, feature_id: str, *, section: QWidget | None = None) -> QScrollArea | None:
        """Unified feature opener (maps feature/legacy alias -> View or fine-grained tool in Layer tab)."""
        return self.reveal_module(resolve_feature_tool(feature_id), section=section)

    def _show_module_manager_popover(self) -> None:
        anchor = getattr(self, "btn_inspector_presets", None) or getattr(self, "top_mode_bar", None)
        cur_pop = self._module_manager_popover
        if cur_pop is not None:
            try:
                if cur_pop.isVisible():
                    cur_pop.close()
                    self._module_manager_popover = None
                    return
            except RuntimeError:
                pass
            self._module_manager_popover = None
        pop = ModuleManagerPopover(
            get_state=lambda: self._inspector_layout,
            get_custom_presets=lambda: self._custom_inspector_presets,
            on_apply_preset=lambda k: self.apply_inspector_preset(k),
            on_save_preset=lambda t: self.save_custom_inspector_preset(t),
            on_delete_preset=lambda k: self.delete_custom_inspector_preset(k),
            on_add_deck=lambda: self.add_inspector_deck(),
            on_remove_deck=lambda i: self.remove_inspector_deck(i),
            on_rename_deck=lambda i, n: self.rename_inspector_deck(i, n),
            on_add_module=lambda i, m: self.add_inspector_module(i, m),
            on_remove_module=lambda i, m: self.remove_inspector_module(i, m),
            on_move_module=lambda i, m, d: self.move_inspector_module(i, m, d),
            on_reopen=self._show_module_manager_popover,
            parent=self,
        )
        pop.destroyed.connect(lambda *_a: setattr(self, "_module_manager_popover", None) if self._module_manager_popover is pop else None)
        self._module_manager_popover = pop
        if anchor is not None:
            pt = anchor.mapToGlobal(QPoint(0, anchor.height() + 6))
            scr = self.screen() or QApplication.primaryScreen()
            if scr is not None:
                geo = scr.availableGeometry()
                x = max(geo.left() + 12, min(pt.x(), geo.right() - pop.width() - 12))
                y = max(geo.top() + 12, min(pt.y(), geo.bottom() - pop.sizeHint().height() - 12))
            else:
                x, y = pt.x(), pt.y()
            pop.move(x, y)
        pop.show()

    def _build_add_module_menu(self, deck_idx: int) -> QMenu | None:
        if not (0 <= deck_idx < len(self._inspector_layout.decks)):
            return None
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        unmounted, elsewhere = module_choices_for_deck(self._inspector_layout, deck_idx)
        for spec in unmounted:
            act = menu.addAction(f"{spec.title}  —  {spec.category}".replace("&", "&&"))
            act.setToolTip(spec.summary)
            act.triggered.connect(lambda _c=False, i=deck_idx, k=spec.key: self.add_inspector_module(i, k))
        if elsewhere:
            if unmounted:
                menu.addSeparator()
            for spec, owner_name in elsewhere:
                act = menu.addAction(f"{spec.title}  (move from {owner_name})".replace("&", "&&"))
                act.triggered.connect(lambda _c=False, i=deck_idx, k=spec.key: self.add_inspector_module(i, k))
        if not unmounted and not elsewhere:
            empty_act = menu.addAction("All modules are already in this tab")
            empty_act.setEnabled(False)
        return menu

    def _show_add_module_menu(self, deck_idx: int, anchor: QWidget | None = None) -> None:
        menu = self._build_add_module_menu(deck_idx)
        if menu is None:
            return
        if anchor is not None:
            menu.exec(anchor.mapToGlobal(QPoint(0, anchor.height() + 4)))
        else:
            menu.exec(self.cursor().pos())

    # ---- Independent Studio Agent panel ----

    def is_agent_panel_open(self) -> bool:
        return bool(getattr(self, "_agent_panel_open", False))

    def _agent_dock_wide(self) -> bool:
        """True when the window is wide enough to show the Agent panel alongside the inspector."""
        return self.width() >= AGENT_DOCK_WIDE_MIN_WIDTH

    def _apply_agent_dock_width(self) -> None:
        dock = getattr(self, "agent_dock", None)
        if dock is None:
            return
        if isinstance(dock, StudioAgentWindow):
            qss = self.styleSheet()
            if qss:
                dock.setStyleSheet(qss)
            return
        s = float(getattr(self, "_ui_scale", 1.0))
        dock.setFixedWidth(max(316, min(350, round(330 * max(1.0, min(1.06, s))))))

    def _on_agent_window_closed(self) -> None:
        self._agent_panel_open = False
        self._sync_agent_toggle_button()

    def toggle_agent_panel(self, visible: bool | None = None) -> None:
        """Show / hide (or raise / restore from minimized) the independent floating Studio Agent window."""
        dock = getattr(self, "agent_dock", None)
        if dock is None:
            return
        is_min = bool(dock.windowState() & Qt.WindowState.WindowMinimized)
        currently_open = self.is_agent_panel_open() and dock.isVisible() and not is_min
        if visible is None:
            target = not currently_open
        else:
            target = bool(visible)
        if not target:
            self._agent_panel_open = False
            fw = QApplication.focusWidget()
            if fw is not None and dock.isAncestorOf(fw):
                fw.clearFocus()
            dock.hide()
            self._sync_agent_toggle_button()
            return
        self._agent_panel_open = True
        self._apply_agent_dock_width()
        if isinstance(dock, StudioAgentWindow):
            dock.position_near(self)
        dock.setWindowState((dock.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive)
        dock.show()
        dock.raise_()
        dock.activateWindow()
        if not getattr(self, "_ai_auth_probed_once", True) and hasattr(self, "_probe_ai_auth_async"):
            self._probe_ai_auth_async()
        if hasattr(self, "entry_ai_prompt"):
            self.entry_ai_prompt.setFocus(Qt.FocusReason.OtherFocusReason)
        self._sync_agent_toggle_button()

    def _sync_agent_toggle_button(self) -> None:
        btn = getattr(self, "btn_toggle_agent", None)
        if btn is not None and btn.isChecked() != self.is_agent_panel_open():
            btn.blockSignals(True)
            btn.setChecked(self.is_agent_panel_open())
            btn.blockSignals(False)
            btn.update()

    def _sync_agent_panel_layout(self) -> None:
        """Sync floating Agent window stylesheet and button state (never hides or crowds the inspector)."""
        dock = getattr(self, "agent_dock", None)
        if dock is None:
            return
        self._apply_agent_dock_width()
        self._sync_agent_toggle_button()

    def _animate_tab_fade_in(self, idx: int) -> None:
        # Lightweight 10px horizontal content nudge without QGraphicsOpacityEffect software-pixmap overhead.
        if (
            not self.isVisible()
            or not self._inspector_open
            or os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen"
            or not hasattr(self, "tabs")
        ):
            return
        prev_anim = getattr(self, "_tab_fade_anim", None)
        if prev_anim is not None and prev_anim.state() == QPropertyAnimation.State.Running:
            prev_anim.stop()
            prev_w = getattr(self, "_tab_fade_widget", None)
            prev_rest = getattr(self, "_tab_fade_rest_pos", None)
            if prev_w is not None and prev_rest is not None:
                try:
                    prev_w.move(prev_rest)
                except RuntimeError:
                    pass
        page = self.tabs.widget(idx)
        if page is None:
            return
        inner = page.widget() if isinstance(page, QScrollArea) else page
        if inner is None:
            return
        rest = inner.pos()
        start = QPoint(rest.x() + 12, rest.y())
        inner.move(start)
        self._tab_fade_widget = inner
        self._tab_fade_rest_pos = rest
        anim = QPropertyAnimation(inner, b"pos", self)
        anim.setDuration(95)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.setStartValue(start)
        anim.setEndValue(rest)
        self._tab_fade_anim = anim
        anim.start()

    def _sync_top_nav_pills(self) -> None:
        if not hasattr(self, "top_mode_bar"):
            return
        cur_idx = self.tabs.currentIndex()
        self.top_mode_bar.set_active_tab(cur_idx, self._inspector_open)
        render_open = bool(self._inspector_open and self.is_module_visible("studio_render"))
        if hasattr(self, "btn_render_menu") and self.btn_render_menu.isCheckable():
            self.btn_render_menu.blockSignals(True)
            self.btn_render_menu.setChecked(render_open)
            self.btn_render_menu.blockSignals(False)
            self.btn_render_menu.update()
        if hasattr(self, "_render_split_group"):
            self._render_split_group.setProperty("render_open", "true" if render_open else "false")
            self._render_split_group.style().unpolish(self._render_split_group)
            self._render_split_group.style().polish(self._render_split_group)

    def _step_ui_scale(self, delta: int) -> None:
        cur = normalize_ui_scale(getattr(self, "_ui_scale", 1.0))
        idx = min(range(len(UI_SCALE_STEPS)), key=lambda i: abs(UI_SCALE_STEPS[i] - cur))
        nxt = max(0, min(len(UI_SCALE_STEPS) - 1, idx + (1 if delta > 0 else -1)))
        new_scale = self._apply_ui_scale(UI_SCALE_STEPS[nxt], persist=True)
        self._flash_status(f"UI Scale: {int(round(new_scale * 100))}%", 1400)

    def _apply_ui_scale(self, scale: Any, *, persist: bool = False) -> float:
        s = normalize_ui_scale(scale)
        self._ui_scale = s
        app = _win_attr("QApplication", QApplication).instance()
        if app is not None:
            apply_studio_theme(app, ui_scale=s)

        if hasattr(self, "_tb") and self._tb is not None:
            self._tb.setFixedHeight(max(46, round(58 * s)))
        if hasattr(self, "_tb_layout") and self._tb_layout is not None:
            m_v = max(4, round(7 * s))
            self._tb_layout.setContentsMargins(10, m_v, 10, m_v)
            self._tb_layout.setSpacing(2 if s > 1.05 else 3)
        if hasattr(self, "_sep_brand"):
            self._sep_brand.setFixedSize(1, max(18, round(26 * s)))
        if hasattr(self, "_sep_top"):
            self._sep_top.setFixedSize(1, max(16, round(20 * s)))
        if hasattr(self, "btn_copy"):
            self.btn_copy.setFixedHeight(max(28, round(36 * s)))
            self.btn_copy.adjustSize()
        if hasattr(self, "btn_render"):
            rh = max(30, round(38 * min(1.06, s)))
            self.btn_render.setFixedHeight(rh)
            self.btn_render.adjustSize()
            if hasattr(self, "_render_split_group"):
                self._render_split_group.setFixedHeight(rh + 2)

        if hasattr(self, "sidebar"):
            min_w = max(284, round(316 * max(1.0, min(1.12, s))))
            max_w = max(350, round(380 * max(1.0, s)))
            self.sidebar.setMinimumWidth(min_w)
            self.sidebar.setMaximumWidth(max_w)
        self._apply_agent_dock_width()

        if hasattr(self, "traj_bar"):
            btn_w = 26 if abs(s - 1.0) < 0.02 else max(22, round(26 * s))
            btn_h = 24 if abs(s - 1.0) < 0.02 else max(20, round(24 * s))
            if hasattr(self, "btn_prev_frame"):
                self.btn_prev_frame.setFixedSize(btn_w, btn_h)
            if hasattr(self, "btn_next_frame"):
                self.btn_next_frame.setFixedSize(btn_w, btn_h)
            if hasattr(self, "combo_traj_bond_mode"):
                self.combo_traj_bond_mode.setMinimumWidth(max(70, round(82 * s)))
            if hasattr(self, "_traj_layout"):
                self._traj_layout.setContentsMargins(max(6, round(10 * s)), max(3, round(4 * s)), max(6, round(10 * s)), max(3, round(4 * s)))
                self._traj_layout.setSpacing(max(4, round(6 * s)))

        for pill, base_h in (
            (getattr(self, "selection_strip", None), 44),
            (getattr(self, "review_strip", None), 44),
            (getattr(self, "camera_quick_bar", None), 40),
        ):
            if pill is not None:
                pill.setMinimumHeight(max(34, round(base_h * s)))
        if hasattr(self, "render_progress"):
            self.render_progress.setFixedSize(max(96, round(120 * s)), max(5, round(6 * s)))
        if hasattr(self, "btn_cancel_render"):
            self.btn_cancel_render.setFixedHeight(max(22, round(26 * s)))

        custom_list: list[Any] = [
            getattr(self, "top_mode_bar", None),
            getattr(self, "btn_inspector_presets", None),
            getattr(self, "btn_open", None),
            getattr(self, "doc_tab_strip", None),
            getattr(self, "backdrop_dots", None),
            getattr(self, "btn_undo", None),
            getattr(self, "btn_redo", None),
            getattr(self, "btn_reset_scene", None),
            getattr(self, "btn_render_menu", None),
            getattr(self, "btn_more", None),
            getattr(self, "btn_toggle_inspector", None),
            getattr(self, "btn_toggle_agent", None),
            getattr(self, "btn_compare_split", None),
            getattr(self, "compare_pane", None),
            getattr(self, "btn_strip_more", None),
            getattr(self, "tool_rail", None),
            getattr(self, "editing_chip", None),
            getattr(self, "tool_options_pill", None),
            getattr(self, "lbl_scope", None),
            getattr(self, "combo_texture", None),
            getattr(self, "combo_palette", None),
            getattr(self, "combo_atom_style", None),
            getattr(self, "key_light_hemisphere", None),
            getattr(self, "key_light_readout", None),
            getattr(self, "welcome_widget", None),
            getattr(self, "atom_popover", None),
            getattr(self, "viewport", None),
        ]
        custom_list.extend(getattr(self, "_scalable_widgets", []))
        for w in custom_list:
            if w is not None and hasattr(w, "set_ui_scale"):
                w.set_ui_scale(s)
        self._sync_document_tabs()  # re-apply the document pill's tab-mode width cap

        self._clamp_inspector_splitter()
        self._reposition_canvas_overlays()
        if persist and hasattr(self, "_save_qsettings"):
            self._save_qsettings()
        return s

    def _wrap_scroll(self, inner: QWidget) -> QScrollArea:
        inner.setObjectName("TabScrollContent")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.viewport().setObjectName("TabScrollViewport")
        scroll.setWidget(inner)
        return scroll

    def _reg_scale(self, widget: Any) -> Any:
        if hasattr(self, "_scalable_widgets"):
            self._scalable_widgets.append(widget)
        return widget

    def _make_module_container(self, module_key: str) -> tuple[QWidget, QVBoxLayout]:
        box = QWidget()
        box.setObjectName(f"InspectorModule_{module_key}")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 2)
        lay.setSpacing(10)
        return box, lay

    def _build_view_page(self) -> QScrollArea:
        """Core View tab: everyday representation, finish, components/overlays, boundary & quick select."""
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(2, 4, 4, 12)
        lay.setSpacing(10)

        # ---- Element Palette (managed in Settings; hidden backing picker keeps sessions/CLI/AI synced) ----
        self.combo_palette = PaletteSwatchPicker(self)
        self.combo_palette.setToolTip("Element color palette (configured in Settings)")
        self.combo_palette.currentTextChanged.connect(self._on_display_control_changed)
        self.combo_palette.hide()

        # ---- Representation ----
        lay.addWidget(self._reg_scale(SectionHeader("Representation")))

        self.combo_atom_style = SegmentedControl(
            [("Van der Waals", "Space-Filling"), ("Ball and Stick", "Ball & Stick"), ("Licorice", "Licorice")]
        )
        self.combo_atom_style.setCurrentText("Van der Waals")
        self.combo_atom_style.currentTextChanged.connect(self._on_atom_style_changed)
        lay.addWidget(self.combo_atom_style)

        scale_row = QHBoxLayout()
        scale_row.setSpacing(8)
        lbl_sc = QLabel("Scale")
        lbl_sc.setObjectName("MutedLabel")
        self.slider_scale = HairlineSlider(Qt.Orientation.Horizontal, default_value=100)
        self.slider_scale.setRange(30, 200)
        self.slider_scale.setValue(100)
        self.slider_scale.valueChanged.connect(self._on_scale_slider_changed)
        self.slider_scale.sliderReleased.connect(self._on_scale_slider_released)
        self.lbl_scale = self._reg_scale(ClickToEditValueLabel("1.00×"))
        self.lbl_scale.setMinimumWidth(44)
        self.lbl_scale.value_entered.connect(
            lambda v: (self.slider_scale.setValue(max(30, min(200, int(round(v * 100.0))))), self._on_scale_slider_released())
        )
        self.lbl_scale.reset_requested.connect(lambda: (self.slider_scale.setValue(100), self._on_scale_slider_released()))
        scale_row.addWidget(lbl_sc)
        scale_row.addWidget(self.slider_scale, 1)
        scale_row.addWidget(self.lbl_scale)
        lay.addLayout(scale_row)

        bond_grid = QGridLayout()
        bond_grid.setHorizontalSpacing(6)
        bond_grid.setVerticalSpacing(5)
        lbl_b = QLabel("Bonds")
        lbl_b.setObjectName("MutedLabel")
        self.combo_bonds = StyledComboBox()
        self.combo_bonds.addItems(["none", "style", "table", "auto"])
        self.combo_bonds.set_display_formatter(_format_bond_mode_label)
        self.combo_bonds.setCurrentText("none")
        self.combo_bonds.currentTextChanged.connect(self._on_display_control_changed)
        lbl_bc = QLabel("Color")
        lbl_bc.setObjectName("MutedLabel")
        self.combo_bond_color = StyledComboBox()
        self.combo_bond_color.addItems(["style", "bicolor", "single"])
        self.combo_bond_color.set_display_formatter(_format_bond_color_label)
        self.combo_bond_color.currentTextChanged.connect(self._on_display_control_changed)
        self.combo_bond_color.setEnabled(False)
        bond_grid.addWidget(lbl_b, 0, 0)
        bond_grid.addWidget(self.combo_bonds, 0, 1)
        bond_grid.addWidget(lbl_bc, 1, 0)
        bond_grid.addWidget(self.combo_bond_color, 1, 1)
        bond_grid.setColumnStretch(1, 1)
        lay.addLayout(bond_grid)

        lay.addWidget(HairlineDivider())

        # ---- Material Finish ----
        lay.addWidget(self._reg_scale(SectionHeader("Finish")))
        self.combo_texture = FinishSpherePicker()
        self.combo_texture.setToolTip("Surface material finish for Cycles render & GL preview")
        self.combo_texture.currentTextChanged.connect(self._on_display_control_changed)
        lay.addWidget(self.combo_texture)

        lay.addWidget(HairlineDivider())

        # ---- Components & Overlays (single unified grid, no duplicate toggles) ----
        lay.addWidget(self._reg_scale(SectionHeader("Components & Overlays")))
        comp_grid = QGridLayout()
        comp_grid.setHorizontalSpacing(6)
        comp_grid.setVerticalSpacing(5)
        self.chk_show_atoms = self._reg_scale(TonalToggleChip("Atoms"))
        self.chk_show_atoms.setChecked(True)
        self.chk_show_atoms.toggled.connect(self._on_display_control_changed)
        self.chk_show_cell = self._reg_scale(TonalToggleChip("Crystal Cell"))
        self.chk_show_cell.setChecked(True)
        self.chk_show_cell.toggled.connect(self._on_display_control_changed)
        self.chk_cell_vectors = self._reg_scale(TonalToggleChip("Lattice (a,b,c)"))
        self.chk_polyhedra = self._reg_scale(TonalToggleChip("Polyhedra"))
        self.chk_hbonds = self._reg_scale(TonalToggleChip("H-Bonds"))
        for chk in (self.chk_cell_vectors, self.chk_polyhedra, self.chk_hbonds):
            chk.toggled.connect(self._on_display_control_changed)

        self.chk_show_axes = self._reg_scale(TonalToggleChip("Ref Axes"))
        self.chk_show_axes.setChecked(True)
        self.chk_scale_bar = self._reg_scale(TonalToggleChip("Scale Bar (Å)"))
        self.chk_scale_bar.setChecked(True)
        self.chk_show_legend = self._reg_scale(TonalToggleChip("Element Legend"))
        self.chk_labels = self._reg_scale(TonalToggleChip("Atom Labels"))
        for chk in (
            self.chk_show_axes,
            self.chk_scale_bar,
            self.chk_labels,
            self.chk_show_legend,
        ):
            chk.toggled.connect(self._on_overlay_toggle_changed)

        for chk in (
            self.chk_show_atoms,
            self.chk_show_cell,
            self.chk_cell_vectors,
            self.chk_polyhedra,
            self.chk_hbonds,
            self.chk_show_axes,
            self.chk_scale_bar,
            self.chk_show_legend,
            self.chk_labels,
        ):
            chk.setMinimumWidth(0)
            chk.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        comp_grid.setColumnStretch(0, 1)
        comp_grid.setColumnStretch(1, 1)
        comp_grid.addWidget(self.chk_show_atoms, 0, 0)
        comp_grid.addWidget(self.chk_show_cell, 0, 1)
        comp_grid.addWidget(self.chk_cell_vectors, 1, 0)
        comp_grid.addWidget(self.chk_polyhedra, 1, 1)
        comp_grid.addWidget(self.chk_hbonds, 2, 0)
        comp_grid.addWidget(self.chk_show_axes, 2, 1)
        comp_grid.addWidget(self.chk_scale_bar, 3, 0)
        comp_grid.addWidget(self.chk_show_legend, 3, 1)
        comp_grid.addWidget(self.chk_labels, 4, 0, 1, 2)
        lay.addLayout(comp_grid)

        lay.addWidget(HairlineDivider())

        # ---- Display Boundary & PBC (collapsed by default to keep View one-screen) ----
        lay.addWidget(self._build_boundary_section())

        lay.addWidget(HairlineDivider())

        # ---- Quick Select ----
        self._build_quick_select_controls(inner, lay)

        lay.addStretch(1)
        return self._wrap_scroll(inner)

    def _build_all_inspector_modules(self) -> dict[str, QWidget]:
        """Build all mountable inspector modules once at startup (parked until mounted)."""
        modules: dict[str, QWidget] = {}

        # 1. Crystallography
        m_cryst, l_cryst = self._make_module_container("crystallography")
        l_cryst.addWidget(self._reg_scale(self._build_symmetry_section()))
        l_cryst.addWidget(self._reg_scale(self._build_lattice_planes_section()))
        modules["crystallography"] = m_cryst

        # 2. Topology & Polyhedra
        m_topo, l_topo = self._make_module_container("topology_polyhedra")
        l_topo.addWidget(self._build_topology_rules_section())
        poly_row = QHBoxLayout()
        poly_row.setContentsMargins(2, 0, 2, 0)
        poly_row.setSpacing(6)
        lbl_pa = QLabel("Poly Alpha")
        lbl_pa.setObjectName("MutedLabel")
        self.slider_poly_alpha = HairlineSlider(Qt.Orientation.Horizontal, default_value=36)
        self.slider_poly_alpha.setRange(10, 90)
        self.slider_poly_alpha.setValue(36)
        self.slider_poly_alpha.valueChanged.connect(self._on_poly_alpha_changed)
        self.slider_poly_alpha.sliderReleased.connect(self._on_poly_alpha_released)
        self.lbl_poly_alpha = self._reg_scale(ClickToEditValueLabel("36%"))
        self.lbl_poly_alpha.setMinimumWidth(40)
        self.lbl_poly_alpha.value_entered.connect(
            lambda v: (self.slider_poly_alpha.setValue(max(10, min(90, int(round(v))))), self._on_poly_alpha_released())
        )
        self.lbl_poly_alpha.reset_requested.connect(
            lambda: (self.slider_poly_alpha.setValue(36), self._on_poly_alpha_released())
        )
        poly_row.addWidget(lbl_pa)
        poly_row.addWidget(self.slider_poly_alpha, 1)
        poly_row.addWidget(self.lbl_poly_alpha)
        l_topo.addLayout(poly_row)
        l_topo.addWidget(self._reg_scale(self._build_polyhedra_inspector_section()))
        modules["topology_polyhedra"] = m_topo

        # 3. Structure Edit (expanded wrapper exposing collapsible sub-sections for tool cards)
        m_edit, l_edit = self._make_module_container("structure_edit")
        self.sec_build_ops = self._reg_scale(CollapsibleSection("Build Operations", expanded=True))
        self.sec_build_ops.header_btn.hide()
        self.sec_build_ops.body.setObjectName("CardGroup")
        self.sec_build_ops.body_layout.setContentsMargins(0, 0, 0, 0)
        self.sec_build_ops.setToolTip("Structure edits (journaled as non-destructive L1 layers, undoable, saved and exported)")
        self.sec_build_ops.body_layout.addWidget(self._build_operations_panel())
        l_edit.addWidget(self.sec_build_ops)
        l_edit.addWidget(self._build_coordinates_section())
        self.btn_export_structure = QPushButton("Export Structure...")
        self.btn_export_structure.setMinimumWidth(0)
        self.btn_export_structure.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_export_structure.setToolTip("Save the current frame as POSCAR, CIF, EXTXYZ, XYZ or LAMMPS data (Ctrl+Shift+E)")
        self.btn_export_structure.clicked.connect(self._on_export_structure)
        l_edit.addWidget(self.btn_export_structure)
        modules["structure_edit"] = m_edit

        # 4. Molecular Builder
        m_mol, l_mol = self._make_module_container("mol_builder")
        l_mol.addWidget(self._reg_scale(self._build_mol_builder_section()))
        modules["mol_builder"] = m_mol

        # 5. Volumetric
        m_vol, l_vol = self._make_module_container("volumetric")
        l_vol.addWidget(self._build_isosurface_section())
        l_vol.addWidget(self._reg_scale(self._build_volumetric_analysis_section()))
        modules["volumetric"] = m_vol

        # 6. Pipeline & Properties
        m_pipe, l_pipe = self._make_module_container("pipeline_properties")
        self.pipeline_panel = PipelineStackPanel(self.apply_pipeline_action, m_pipe)
        l_pipe.addWidget(self.pipeline_panel)
        self._color_by_widget = self._build_color_by_section()
        l_pipe.addWidget(self._color_by_widget)
        l_pipe.addWidget(self._build_vectors_section())
        modules["pipeline_properties"] = m_pipe

        # 7. Annotations & Findings
        m_ann, l_ann = self._make_module_container("annotations_findings")
        l_ann.addWidget(self._build_findings_card())
        l_ann.addWidget(self._build_annotations_section())
        modules["annotations_findings"] = m_ann

        # 8. Appearance & Overrides
        m_app, l_app = self._make_module_container("appearance_overrides")
        self.chk_z_depth_fade = self._reg_scale(ToggleSwitch("Z-Depth Fade"))
        self.chk_z_depth_fade.setChecked(False)
        self.chk_z_depth_fade.setToolTip("Apply smooth vertical depth-fade opacity attenuation across slab/cell height")
        self.chk_z_depth_fade.toggled.connect(lambda _c: self._sync_selection_and_alphas(trigger_blender=True))
        l_app.addWidget(self.chk_z_depth_fade)
        l_app.addWidget(self._build_cutaway_section())
        l_app.addWidget(self._build_visibility_fade_section(m_app))
        l_app.addWidget(self._build_per_atom_section())
        l_app.addWidget(self._build_atom_lights_section())
        modules["appearance_overrides"] = m_app

        # 9. Studio & Render
        modules["studio_render"] = self._build_studio_module()

        # 10. Analysis & Plots (RDF, CN, a-CNA, Displacement, MSD, NEB & 2-Doc Compare)
        m_ana, l_ana = self._make_module_container("analysis_plots")
        l_ana.addWidget(self._reg_scale(self._build_analysis_plots_section()))
        modules["analysis_plots"] = m_ana
        return modules

    def _build_cutaway_section(self) -> CollapsibleSection:
        self.sec_slicing = self._reg_scale(CollapsibleSection("Cutaway Slice", expanded=False))
        self.advanced_drawer = self.sec_slicing.body
        adv_l = QGridLayout()
        adv_l.setContentsMargins(0, 0, 0, 0)
        adv_l.setSpacing(6)

        adv_l.addWidget(QLabel("Slice"), 0, 0)
        self.combo_slice_mode = StyledComboBox()
        self.combo_slice_mode.addItems(["none", "x", "y", "z", "camera"])
        self.combo_slice_mode.setToolTip("Cutaway cross-section plane")
        self.combo_slice_mode.currentTextChanged.connect(self._on_slice_control_changed)
        adv_l.addWidget(self.combo_slice_mode, 0, 1, 1, 2)

        adv_l.addWidget(QLabel("Depth"), 1, 0)
        self.slider_slice_depth = HairlineSlider(Qt.Orientation.Horizontal, default_value=100)
        self.slider_slice_depth.setRange(5, 100)
        self.slider_slice_depth.setValue(100)
        self.slider_slice_depth.valueChanged.connect(self._on_slice_depth_changed)
        self.slider_slice_depth.sliderReleased.connect(self._on_slice_depth_released)
        self.lbl_slice_depth = self._reg_scale(ClickToEditValueLabel("100%"))
        self.lbl_slice_depth.setMinimumWidth(40)
        self.lbl_slice_depth.value_entered.connect(
            lambda v: (self.slider_slice_depth.setValue(max(5, min(100, int(round(v))))), self._on_slice_depth_released())
        )
        self.lbl_slice_depth.reset_requested.connect(
            lambda: (self.slider_slice_depth.setValue(100), self._on_slice_depth_released())
        )
        adv_l.addWidget(self.slider_slice_depth, 1, 1)
        adv_l.addWidget(self.lbl_slice_depth, 1, 2)
        self.sec_slicing.body_layout.addLayout(adv_l)
        return self.sec_slicing

    def _build_vectors_section(self) -> CollapsibleSection:
        self.sec_vectors = self._reg_scale(CollapsibleSection("3D Vectors", expanded=False))
        vec_l = QGridLayout()
        vec_l.setContentsMargins(0, 0, 0, 0)
        vec_l.setSpacing(5)
        vec_l.setColumnStretch(1, 1)

        vec_l.addWidget(QLabel("Source"), 0, 0)
        self.combo_vectors = StyledComboBox()
        self.combo_vectors.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_vectors.setMinimumContentsLength(6)
        self.combo_vectors.addItems(["none", "forces", "magmoms", "momenta", "displacement"])
        self.combo_vectors.setToolTip("Overlay 3D arrows for atomic forces, magnetic moments, momenta, displacement, or custom vectors")
        self.combo_vectors.currentTextChanged.connect(self._on_display_control_changed)
        vec_l.addWidget(self.combo_vectors, 0, 1, 1, 2)

        vec_l.addWidget(QLabel("Scale"), 1, 0)
        self.slider_vector_scale = HairlineSlider(Qt.Orientation.Horizontal, default_value=100)
        self.slider_vector_scale.setRange(20, 300)
        self.slider_vector_scale.setValue(100)
        self.slider_vector_scale.setMinimumWidth(60)
        self.slider_vector_scale.valueChanged.connect(self._on_vector_scale_changed)
        self.slider_vector_scale.sliderReleased.connect(self._on_vector_scale_released)
        self.lbl_vector_scale = self._reg_scale(ClickToEditValueLabel("1.00×"))
        self.lbl_vector_scale.setMinimumWidth(40)
        self.lbl_vector_scale.value_entered.connect(self._on_vector_scale_entered)
        self.lbl_vector_scale.reset_requested.connect(self._on_vector_scale_reset)
        vec_l.addWidget(self.slider_vector_scale, 1, 1)
        vec_l.addWidget(self.lbl_vector_scale, 1, 2)

        vec_l.addWidget(QLabel("Norm"), 2, 0)
        self.combo_vector_norm = StyledComboBox()
        self.combo_vector_norm.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_vector_norm.setMinimumContentsLength(6)
        self.combo_vector_norm.addItems(["median", "max", "percentile", "raw", "none", "unit", "log", "sqrt"])
        self.combo_vector_norm.setToolTip("Vector length normalization mode")
        self.combo_vector_norm.currentTextChanged.connect(self._on_display_control_changed)
        vec_l.addWidget(self.combo_vector_norm, 2, 1, 1, 2)

        vec_l.addWidget(QLabel("Anchor"), 3, 0)
        self.combo_vector_anchor = StyledComboBox()
        self.combo_vector_anchor.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_vector_anchor.setMinimumContentsLength(6)
        self.combo_vector_anchor.addItems(["tail", "center"])
        self.combo_vector_anchor.setToolTip("tail: starts outside atom surface; center: centered on atom")
        self.combo_vector_anchor.currentTextChanged.connect(self._on_display_control_changed)
        vec_l.addWidget(self.combo_vector_anchor, 3, 1, 1, 2)

        vec_l.addWidget(QLabel("Min / Max"), 4, 0)
        minmax_row = QHBoxLayout()
        minmax_row.setContentsMargins(0, 0, 0, 0)
        minmax_row.setSpacing(4)
        self.spin_vector_min_norm = StyledDoubleSpinBox()
        self.spin_vector_min_norm.setRange(0.0, 100.0)
        self.spin_vector_min_norm.setDecimals(3)
        self.spin_vector_min_norm.setSingleStep(0.01)
        self.spin_vector_min_norm.setValue(0.001)
        self.spin_vector_min_norm.setProperty("compact", "true")
        self.spin_vector_min_norm.setMinimumWidth(42)
        self.spin_vector_min_norm.setToolTip("Minimum vector magnitude threshold")
        self.spin_vector_min_norm.valueChanged.connect(self._on_vector_min_norm_changed)
        self.spin_vector_max_len = StyledDoubleSpinBox()
        self.spin_vector_max_len.setRange(0.10, 50.0)
        self.spin_vector_max_len.setDecimals(2)
        self.spin_vector_max_len.setSingleStep(0.25)
        self.spin_vector_max_len.setValue(3.50)
        self.spin_vector_max_len.setProperty("compact", "true")
        self.spin_vector_max_len.setMinimumWidth(42)
        self.spin_vector_max_len.setToolTip("Maximum rendered arrow length (Å)")
        self.spin_vector_max_len.valueChanged.connect(self._on_vector_max_len_changed)
        minmax_row.addWidget(self.spin_vector_min_norm, 1)
        minmax_row.addWidget(self.spin_vector_max_len, 1)
        vec_l.addLayout(minmax_row, 4, 1, 1, 2)

        vec_l.addWidget(QLabel("Shaft R"), 5, 0)
        self.slider_vector_shaft_radius = HairlineSlider(Qt.Orientation.Horizontal, default_value=10)
        self.slider_vector_shaft_radius.setRange(2, 30)
        self.slider_vector_shaft_radius.setValue(10)
        self.slider_vector_shaft_radius.setMinimumWidth(60)
        self.slider_vector_shaft_radius.valueChanged.connect(self._on_vector_shaft_radius_changed)
        self.slider_vector_shaft_radius.sliderReleased.connect(self._on_vector_scale_released)
        self.lbl_vector_shaft_radius = self._reg_scale(ClickToEditValueLabel("Auto"))
        self.lbl_vector_shaft_radius.setMinimumWidth(40)
        self.lbl_vector_shaft_radius.value_entered.connect(self._on_vector_shaft_radius_entered)
        self.lbl_vector_shaft_radius.reset_requested.connect(self._on_vector_shaft_radius_reset)
        vec_l.addWidget(self.slider_vector_shaft_radius, 5, 1)
        vec_l.addWidget(self.lbl_vector_shaft_radius, 5, 2)

        vec_l.addWidget(QLabel("Head R"), 6, 0)
        self.slider_vector_head_radius = HairlineSlider(Qt.Orientation.Horizontal, default_value=20)
        self.slider_vector_head_radius.setRange(4, 60)
        self.slider_vector_head_radius.setValue(20)
        self.slider_vector_head_radius.setMinimumWidth(60)
        self.slider_vector_head_radius.valueChanged.connect(self._on_vector_head_radius_changed)
        self.slider_vector_head_radius.sliderReleased.connect(self._on_vector_scale_released)
        self.lbl_vector_head_radius = self._reg_scale(ClickToEditValueLabel("Auto"))
        self.lbl_vector_head_radius.setMinimumWidth(40)
        self.lbl_vector_head_radius.value_entered.connect(self._on_vector_head_radius_entered)
        self.lbl_vector_head_radius.reset_requested.connect(self._on_vector_head_radius_reset)
        vec_l.addWidget(self.slider_vector_head_radius, 6, 1)
        vec_l.addWidget(self.lbl_vector_head_radius, 6, 2)

        vec_l.addWidget(QLabel("Head %"), 7, 0)
        self.slider_vector_head_fraction = HairlineSlider(Qt.Orientation.Horizontal, default_value=28)
        self.slider_vector_head_fraction.setRange(10, 60)
        self.slider_vector_head_fraction.setValue(28)
        self.slider_vector_head_fraction.setMinimumWidth(60)
        self.slider_vector_head_fraction.valueChanged.connect(self._on_vector_head_fraction_changed)
        self.slider_vector_head_fraction.sliderReleased.connect(self._on_vector_scale_released)
        self.lbl_vector_head_fraction = self._reg_scale(ClickToEditValueLabel("28%"))
        self.lbl_vector_head_fraction.setMinimumWidth(40)
        self.lbl_vector_head_fraction.value_entered.connect(self._on_vector_head_fraction_entered)
        self.lbl_vector_head_fraction.reset_requested.connect(self._on_vector_head_fraction_reset)
        vec_l.addWidget(self.slider_vector_head_fraction, 7, 1)
        vec_l.addWidget(self.lbl_vector_head_fraction, 7, 2)

        vec_l.addWidget(QLabel("Color"), 8, 0)
        vcol_row = QHBoxLayout()
        vcol_row.setContentsMargins(0, 0, 0, 0)
        vcol_row.setSpacing(4)
        self.btn_vector_color = QPushButton("Auto")
        self.btn_vector_color.setProperty("compact", "true")
        self.btn_vector_color.setToolTip("Pick fixed arrow color (used when Colormap is none)")
        self.btn_vector_color.clicked.connect(self._on_pick_vector_color)
        self.btn_reset_vector_color = QPushButton()
        self.btn_reset_vector_color.setProperty("compact", "true")
        self.btn_reset_vector_color.setFixedSize(26, 26)
        self.btn_reset_vector_color.setIcon(_make_circular_arrow_icon(14, clockwise=False))
        self.btn_reset_vector_color.setToolTip("Reset arrow color to calm academic default")
        self.btn_reset_vector_color.clicked.connect(self._on_reset_vector_color)
        vcol_row.addWidget(self.btn_vector_color, 1)
        vcol_row.addWidget(self.btn_reset_vector_color)
        vec_l.addLayout(vcol_row, 8, 1, 1, 2)

        vec_l.addWidget(QLabel("Cmap"), 9, 0)
        self.combo_vector_colormap = StyledComboBox()
        self.combo_vector_colormap.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_vector_colormap.setMinimumContentsLength(6)
        self.combo_vector_colormap.addItems(["none", "viridis", "coolwarm", "plasma", "cividis", "teal_burgundy"])
        self.combo_vector_colormap.setToolTip("Magnitude-mapped colormap for vector arrows")
        self.combo_vector_colormap.currentTextChanged.connect(self._on_display_control_changed)
        vec_l.addWidget(self.combo_vector_colormap, 9, 1, 1, 2)

        vec_l.addWidget(QLabel("vmin/max"), 10, 0)
        vlim_row = QHBoxLayout()
        vlim_row.setContentsMargins(0, 0, 0, 0)
        vlim_row.setSpacing(4)
        self.edit_vector_vmin = QLineEdit()
        self.edit_vector_vmin.setPlaceholderText("Auto")
        self.edit_vector_vmin.setProperty("compact", "true")
        self.edit_vector_vmin.setMinimumWidth(42)
        self.edit_vector_vmin.setValidator(_OptionalFiniteFloatValidator(self.edit_vector_vmin))
        self.edit_vector_vmin.editingFinished.connect(self._on_display_control_changed)
        self.edit_vector_vmax = QLineEdit()
        self.edit_vector_vmax.setPlaceholderText("Auto")
        self.edit_vector_vmax.setProperty("compact", "true")
        self.edit_vector_vmax.setMinimumWidth(42)
        self.edit_vector_vmax.setValidator(_OptionalFiniteFloatValidator(self.edit_vector_vmax))
        self.edit_vector_vmax.editingFinished.connect(self._on_display_control_changed)
        vlim_row.addWidget(self.edit_vector_vmin, 1)
        vlim_row.addWidget(self.edit_vector_vmax, 1)
        vec_l.addLayout(vlim_row, 10, 1, 1, 2)

        self.sec_vectors.body_layout.addLayout(vec_l)
        return self.sec_vectors

    def _build_topology_rules_section(self) -> CollapsibleSection:
        """Bonding topology rules (``BondRules``) shared by bonds, CN, polyhedra and pipeline queries."""
        self.sec_topology = self._reg_scale(CollapsibleSection("Topology Rules", expanded=True))
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        grid.setColumnStretch(1, 1)

        grid.addWidget(QLabel("Preset"), 0, 0)
        self.combo_bond_rules_preset = StyledComboBox()
        self.combo_bond_rules_preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_bond_rules_preset.setMinimumContentsLength(6)
        self.combo_bond_rules_preset.setMinimumWidth(0)
        self.combo_bond_rules_preset.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.combo_bond_rules_preset.addItem("Legacy (per-element cutoffs)", "legacy_v1")
        self.combo_bond_rules_preset.addItem("Unified (covalent radii × tolerance)", "unified")
        self.combo_bond_rules_preset.setToolTip(
            "Legacy keeps the historical per-element bond cutoffs; Unified uses (r_cov,i + r_cov,j) × tolerance "
            "with optional per-pair cutoffs, applied to bonds, coordination numbers, polyhedra and queries alike"
        )
        self.combo_bond_rules_preset.currentIndexChanged.connect(self._on_bond_rules_ui_changed)
        grid.addWidget(self.combo_bond_rules_preset, 0, 1, 1, 2)

        grid.addWidget(QLabel("Tolerance"), 1, 0)
        self.spin_bond_tolerance = StyledDoubleSpinBox()
        self.spin_bond_tolerance.setRange(0.80, 1.60)
        self.spin_bond_tolerance.setDecimals(2)
        self.spin_bond_tolerance.setSingleStep(0.05)
        self.spin_bond_tolerance.setValue(1.20)
        self.spin_bond_tolerance.setKeyboardTracking(False)
        self.spin_bond_tolerance.setProperty("compact", "true")
        self.spin_bond_tolerance.setToolTip("Scale on the summed covalent radii (Unified preset only)")
        self.spin_bond_tolerance.valueChanged.connect(self._on_bond_rules_ui_changed)
        grid.addWidget(self.spin_bond_tolerance, 1, 1, 1, 2)

        grid.addWidget(QLabel("Pairs"), 2, 0)
        self.entry_bond_pair_cutoffs = QLineEdit()
        self.entry_bond_pair_cutoffs.setMinimumWidth(0)
        self.entry_bond_pair_cutoffs.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.entry_bond_pair_cutoffs.setPlaceholderText("Mn-O: 1.5..2.3, Li-O: ..2.4")
        self.entry_bond_pair_cutoffs.setToolTip(
            "Optional per-pair distance windows in Å (Unified preset): 'A-B: min..max', comma separated; "
            "omit min for 0, e.g. 'Li-O: ..2.4'"
        )
        self.entry_bond_pair_cutoffs.editingFinished.connect(self._on_bond_rules_ui_changed)
        grid.addWidget(self.entry_bond_pair_cutoffs, 2, 1, 1, 2)

        self.lbl_bond_rules_status = QLabel("")
        self.lbl_bond_rules_status.setObjectName("MutedLabel")
        self.lbl_bond_rules_status.setWordWrap(True)
        grid.addWidget(self.lbl_bond_rules_status, 3, 0, 1, 3)

        self.sec_topology.body_layout.addLayout(grid)
        self._sync_bond_rules_ui()
        return self.sec_topology

    def _sync_bond_rules_ui(self) -> None:
        """Mirror ``doc.bond_rules`` into the Topology Rules controls without re-applying them."""
        if not hasattr(self, "combo_bond_rules_preset") or not hasattr(self, "doc"):
            return
        rules = self.doc.bond_rules
        widgets = (self.combo_bond_rules_preset, self.spin_bond_tolerance, self.entry_bond_pair_cutoffs)
        for w in widgets:
            w.blockSignals(True)
        try:
            idx = self.combo_bond_rules_preset.findData(rules.preset)
            self.combo_bond_rules_preset.setCurrentIndex(max(0, idx))
            self.spin_bond_tolerance.setValue(float(rules.tolerance))
            self.entry_bond_pair_cutoffs.setText(format_pair_cutoffs(rules.pair_cutoffs))
        finally:
            for w in widgets:
                w.blockSignals(False)
        self.spin_bond_tolerance.setEnabled(rules.is_unified)
        self._set_bond_rules_status("")

    def _set_bond_rules_status(self, text: str, *, error: bool = False) -> None:
        lbl = getattr(self, "lbl_bond_rules_status", None)
        if lbl is None:
            return
        lbl.setText(text)
        lbl.setVisible(bool(text))
        lbl.setProperty("status", "error" if error else "")
        lbl.style().unpolish(lbl)
        lbl.style().polish(lbl)

    def _on_bond_rules_ui_changed(self, *_args: Any) -> None:
        """Build ``BondRules`` from the Topology Rules controls and apply them (one undo step)."""
        sender = self.sender() if hasattr(self, "sender") else None
        preset = str(self.combo_bond_rules_preset.currentData() or "legacy_v1")
        pair_err = ""
        if sender is self.combo_bond_rules_preset and preset == "legacy_v1":
            pairs: dict[Any, Any] = {}
            self.entry_bond_pair_cutoffs.blockSignals(True)
            self.entry_bond_pair_cutoffs.clear()
            self.entry_bond_pair_cutoffs.blockSignals(False)
        else:
            try:
                pairs = parse_pair_cutoffs(self.entry_bond_pair_cutoffs.text())
            except ValueError as exc:
                if sender is self.spin_bond_tolerance:
                    pairs = dict(self.doc.bond_rules.pair_cutoffs)
                    pair_err = str(exc)
                else:
                    self._set_bond_rules_status(str(exc), error=True)
                    return
        if pairs and preset == "legacy_v1":
            preset = "unified"
        try:
            rules = BondRules(
                preset=preset,
                tolerance=float(self.spin_bond_tolerance.value()),
                max_cutoff=self.doc.bond_rules.max_cutoff,
                pair_cutoffs=pairs,
            )
        except ValueError as exc:
            self._set_bond_rules_status(str(exc), error=True)
            return
        self.spin_bond_tolerance.setEnabled(rules.is_unified)
        bad_pair_text = self.entry_bond_pair_cutoffs.text() if pair_err else ""
        self.apply_bond_rules(rules)
        if pair_err:
            # Keep the user's unparsed pair text visible with its inline error while tolerance updates.
            self.entry_bond_pair_cutoffs.blockSignals(True)
            self.entry_bond_pair_cutoffs.setText(bad_pair_text)
            self.entry_bond_pair_cutoffs.blockSignals(False)
            self._set_bond_rules_status(pair_err, error=True)
        else:
            self._set_bond_rules_status("")

    def _build_isosurface_section(self) -> CollapsibleSection:
        self.sec_isosurfaces = self._reg_scale(CollapsibleSection("Isosurfaces", expanded=False))
        iso_l = QGridLayout()
        iso_l.setContentsMargins(0, 0, 0, 0)
        iso_l.setSpacing(5)
        iso_l.setColumnStretch(1, 1)

        iso_l.addWidget(QLabel("Grid"), 0, 0)
        self.lbl_iso_file = QLabel("No grid loaded")
        self.lbl_iso_file.setObjectName("MutedLabel")
        self.lbl_iso_file.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_iso_file.setMinimumWidth(0)
        self.btn_iso_load = QPushButton("Load...")
        self.btn_iso_load.setProperty("compact", "true")
        self.btn_iso_load.setMinimumWidth(44)
        self.btn_iso_load.setToolTip("Load volumetric .cube or VASP CHGCAR/AECCAR*/LOCPOT/ELFCAR grid")
        self.btn_iso_load.clicked.connect(self._on_browse_iso_grid)
        iso_l.addWidget(self.lbl_iso_file, 0, 1)
        iso_l.addWidget(self.btn_iso_load, 0, 2)

        self.lbl_iso_status = QLabel("Open .cube / CHGCAR or click Load...")
        self.lbl_iso_status.setObjectName("MutedLabel")
        self.lbl_iso_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_iso_status.setMinimumWidth(0)
        iso_l.addWidget(self.lbl_iso_status, 1, 0, 1, 3)

        iso_l.addWidget(QLabel("Show"), 2, 0)
        self.chk_iso_enabled = QCheckBox("Enabled")
        self.chk_iso_enabled.setToolTip("Show volumetric isosurface mesh")
        self.chk_iso_enabled.toggled.connect(self._on_iso_params_changed)
        iso_l.addWidget(self.chk_iso_enabled, 2, 1, 1, 2)

        iso_l.addWidget(QLabel("Source"), 3, 0)
        self.combo_iso_source = StyledComboBox()
        self.combo_iso_source.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_iso_source.setMinimumContentsLength(6)
        self.combo_iso_source.addItems(["total"])
        self.combo_iso_source.setToolTip("Scalar field channel (total, spin/diff, up, down, mx/my/mz, MO)")
        self.combo_iso_source.currentTextChanged.connect(self._on_iso_params_changed)
        iso_l.addWidget(self.combo_iso_source, 3, 1, 1, 2)

        iso_l.addWidget(QLabel("Lobes"), 4, 0)
        self.combo_iso_lobes = StyledComboBox()
        self.combo_iso_lobes.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_iso_lobes.setMinimumContentsLength(6)
        self.combo_iso_lobes.addItems(["+ only", "- only", "+/- dual"])
        self.combo_iso_lobes.setToolTip("Render positive lobe, negative lobe, or dual +/- signed lobes")
        self.combo_iso_lobes.currentTextChanged.connect(self._on_iso_params_changed)
        iso_l.addWidget(self.combo_iso_lobes, 4, 1, 1, 2)

        iso_l.addWidget(QLabel("Iso"), 5, 0)
        self.spin_iso_value = StyledDoubleSpinBox()
        self.spin_iso_value.setRange(1e-6, 1e6)
        self.spin_iso_value.setDecimals(5)
        self.spin_iso_value.setSingleStep(0.005)
        self.spin_iso_value.setStepType(QAbstractSpinBox.StepType.AdaptiveDecimalStepType)
        self.spin_iso_value.setValue(0.02)
        self.spin_iso_value.setProperty("compact", "true")
        self.spin_iso_value.setMinimumWidth(64)
        self.spin_iso_value.setToolTip("Isovalue magnitude (e/A^3, eV, or a.u.)")
        self.spin_iso_value.valueChanged.connect(self._on_iso_value_spin_changed)
        iso_l.addWidget(self.spin_iso_value, 5, 1, 1, 2)

        iso_l.addWidget(QLabel("Opacity"), 6, 0)
        self.slider_iso_alpha = HairlineSlider(Qt.Orientation.Horizontal, default_value=int(round(DEFAULT_ISO_ALPHA * 100)))
        self.slider_iso_alpha.setRange(5, 100)
        self.slider_iso_alpha.setValue(int(round(DEFAULT_ISO_ALPHA * 100)))
        self.slider_iso_alpha.setMinimumWidth(60)
        self.slider_iso_alpha.valueChanged.connect(self._on_iso_alpha_changed)
        self.slider_iso_alpha.sliderReleased.connect(self._on_iso_alpha_released)
        self.lbl_iso_alpha = self._reg_scale(ClickToEditValueLabel(f"{int(round(DEFAULT_ISO_ALPHA * 100))}%"))
        self.lbl_iso_alpha.setMinimumWidth(40)
        self.lbl_iso_alpha.value_entered.connect(self._on_iso_alpha_entered)
        self.lbl_iso_alpha.reset_requested.connect(self._on_iso_alpha_reset)
        iso_l.addWidget(self.slider_iso_alpha, 6, 1)
        iso_l.addWidget(self.lbl_iso_alpha, 6, 2)

        iso_l.addWidget(QLabel("+ Color"), 7, 0)
        self.btn_iso_pos_color = QPushButton(DEFAULT_ISO_POS_COLOR)
        self.btn_iso_pos_color.setProperty("compact", "true")
        self.btn_iso_pos_color.setToolTip("Positive lobe color (#RRGGBB)")
        self.btn_iso_pos_color.clicked.connect(self._on_pick_iso_pos_color)
        self.btn_reset_iso_pos_color = QPushButton()
        self.btn_reset_iso_pos_color.setProperty("compact", "true")
        self.btn_reset_iso_pos_color.setFixedSize(26, 26)
        self.btn_reset_iso_pos_color.setIcon(_make_circular_arrow_icon(14, clockwise=False))
        self.btn_reset_iso_pos_color.setToolTip(f"Reset positive lobe color to {DEFAULT_ISO_POS_COLOR}")
        self.btn_reset_iso_pos_color.clicked.connect(self._on_reset_iso_pos_color)
        iso_l.addWidget(self.btn_iso_pos_color, 7, 1)
        iso_l.addWidget(self.btn_reset_iso_pos_color, 7, 2)

        iso_l.addWidget(QLabel("- Color"), 8, 0)
        self.btn_iso_neg_color = QPushButton(DEFAULT_ISO_NEG_COLOR)
        self.btn_iso_neg_color.setProperty("compact", "true")
        self.btn_iso_neg_color.setToolTip("Negative lobe color (#RRGGBB)")
        self.btn_iso_neg_color.clicked.connect(self._on_pick_iso_neg_color)
        self.btn_reset_iso_neg_color = QPushButton()
        self.btn_reset_iso_neg_color.setProperty("compact", "true")
        self.btn_reset_iso_neg_color.setFixedSize(26, 26)
        self.btn_reset_iso_neg_color.setIcon(_make_circular_arrow_icon(14, clockwise=False))
        self.btn_reset_iso_neg_color.setToolTip(f"Reset negative lobe color to {DEFAULT_ISO_NEG_COLOR}")
        self.btn_reset_iso_neg_color.clicked.connect(self._on_reset_iso_neg_color)
        iso_l.addWidget(self.btn_iso_neg_color, 8, 1)
        iso_l.addWidget(self.btn_reset_iso_neg_color, 8, 2)

        iso_l.addWidget(QLabel("Finish"), 9, 0)
        self.combo_iso_style = StyledComboBox()
        self.combo_iso_style.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_iso_style.setMinimumContentsLength(6)
        self.combo_iso_style.addItems(list(ISO_STYLES))
        self.combo_iso_style.setToolTip("Isosurface surface shading preset")
        self.combo_iso_style.currentTextChanged.connect(self._on_iso_appearance_changed)
        iso_l.addWidget(self.combo_iso_style, 9, 1, 1, 2)

        iso_l.addWidget(QLabel("Stride"), 10, 0)
        iso_step_row = QHBoxLayout()
        iso_step_row.setContentsMargins(0, 0, 0, 0)
        iso_step_row.setSpacing(6)
        self.spin_iso_stride = StyledSpinBox()
        self.spin_iso_stride.setRange(1, 8)
        self.spin_iso_stride.setValue(1)
        self.spin_iso_stride.setProperty("compact", "true")
        self.spin_iso_stride.setMinimumWidth(44)
        self.spin_iso_stride.setToolTip("Grid downsample stride (>= 1)")
        self.spin_iso_stride.valueChanged.connect(self._on_iso_params_changed)
        self.chk_iso_norm_vol = QCheckBox("÷ Vol")
        self.chk_iso_norm_vol.setChecked(True)
        self.chk_iso_norm_vol.setToolTip("Divide volumetric scalar field by cell volume V_cell")
        self.chk_iso_norm_vol.toggled.connect(self._on_iso_norm_vol_toggled)
        iso_step_row.addWidget(self.spin_iso_stride, 1)
        iso_step_row.addWidget(self.chk_iso_norm_vol, 0)
        iso_l.addLayout(iso_step_row, 10, 1, 1, 2)

        self.sec_isosurfaces.body_layout.addLayout(iso_l)
        return self.sec_isosurfaces

    def _build_boundary_section(self) -> CollapsibleSection:
        """Fractional display boundary (supercell replicas), periodic coordinate mode and Z crop."""
        self.sec_supercell = self._reg_scale(CollapsibleSection("Display Boundary & PBC", expanded=False))
        sup_l = QGridLayout()
        sup_l.setContentsMargins(0, 0, 0, 0)
        sup_l.setSpacing(6)
        sup_l.addWidget(QLabel(""), 0, 0)
        lbl_bnd_min = QLabel("Min")
        lbl_bnd_min.setObjectName("MutedLabel")
        lbl_bnd_min.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_bnd_max = QLabel("Max")
        lbl_bnd_max.setObjectName("MutedLabel")
        lbl_bnd_max.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sup_l.addWidget(lbl_bnd_min, 0, 1)
        sup_l.addWidget(lbl_bnd_max, 0, 2)

        self.spin_rep_min_x = StyledDoubleSpinBox()
        self.spin_rep_min_y = StyledDoubleSpinBox()
        self.spin_rep_min_z = StyledDoubleSpinBox()
        self.spin_rep_x = StyledDoubleSpinBox()
        self.spin_rep_y = StyledDoubleSpinBox()
        self.spin_rep_z = StyledDoubleSpinBox()
        for row_i, (ax_lbl, sp_min, sp_max) in enumerate(
            (
                ("a", self.spin_rep_min_x, self.spin_rep_x),
                ("b", self.spin_rep_min_y, self.spin_rep_y),
                ("c", self.spin_rep_min_z, self.spin_rep_z),
            ),
            start=1,
        ):
            for sp, lo_v, hi_v, def_v in (
                (sp_min, -20.0, 19.9, 0.0),
                (sp_max, -19.9, 20.0, 1.0),
            ):
                sp.setDecimals(2)
                sp.setSingleStep(0.1)
                sp.setRange(lo_v, hi_v)
                sp.setValue(def_v)
                sp.setKeyboardTracking(False)
                sp.setProperty("compact", "true")
                sp.valueChanged.connect(self._on_boundary_spin_changed)
            lbl_ax = QLabel(ax_lbl)
            lbl_ax.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
            sup_l.addWidget(lbl_ax, row_i, 0)
            sup_l.addWidget(sp_min, row_i, 1)
            sup_l.addWidget(sp_max, row_i, 2)
        sup_l.setColumnStretch(0, 0)
        sup_l.setColumnStretch(1, 1)
        sup_l.setColumnStretch(2, 1)

        self.chk_wrap = self._reg_scale(ToggleSwitch("Wrap PBC"))
        self.chk_wrap.setChecked(True)
        self.chk_wrap.hide()
        self.chk_wrap.toggled.connect(self._on_wrap_shadow_toggled)
        self.chk_unwrap = self._reg_scale(ToggleSwitch("Unwrap PBC"))
        self.chk_unwrap.setChecked(False)
        self.chk_unwrap.hide()
        self.chk_unwrap.toggled.connect(self._on_unwrap_shadow_toggled)

        self.seg_pbc_mode = self._reg_scale(
            SegmentedControl([("raw", "Raw"), ("wrap", "Wrap"), ("unwrap", "Unwrap")])
        )
        self.seg_pbc_mode.setCurrentText("wrap")
        self.seg_pbc_mode.setToolTip(
            "Periodic coordinate mode: Raw (file as-is), Wrap (fold into unit cell), Unwrap (reconnect PBC-split molecules, slabs & trajectories)"
        )
        self.seg_pbc_mode.currentTextChanged.connect(self._on_pbc_mode_segment_changed)

        self.btn_reset_boundary = QPushButton("Reset")
        self.btn_reset_boundary.setProperty("compact", "true")
        self.btn_reset_boundary.setToolTip("Reset fractional periodic boundary to 0.00 .. 1.00")
        self.btn_reset_boundary.clicked.connect(self._on_reset_boundary)
        sup_l.addWidget(QLabel("PBC"), 4, 0)
        sup_l.addWidget(self.seg_pbc_mode, 4, 1, 1, 2)
        sup_l.addWidget(self.btn_reset_boundary, 5, 2)

        sup_l.addWidget(QLabel("Crop Z"), 6, 0)
        crop_row = QHBoxLayout()
        crop_row.setContentsMargins(0, 0, 0, 0)
        crop_row.setSpacing(4)
        self.combo_crop_z = StyledComboBox()
        self.combo_crop_z.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_crop_z.setMinimumContentsLength(4)
        self.combo_crop_z.addItems(["none", "auto", "custom"])
        self.combo_crop_z.currentTextChanged.connect(self._on_crop_z_changed)
        self.entry_crop_z = QLineEdit("2.0,4.0")
        self.entry_crop_z.setMinimumWidth(40)
        self.entry_crop_z.setEnabled(False)
        self.entry_crop_z.editingFinished.connect(lambda: self._rebuild_viewport(reset_camera=False, trigger_preview=True))
        crop_row.addWidget(self.combo_crop_z, 1)
        crop_row.addWidget(self.entry_crop_z, 1)
        sup_l.addLayout(crop_row, 6, 1, 1, 2)
        self.sec_supercell.body_layout.addLayout(sup_l)
        return self.sec_supercell

    def _build_findings_card(self) -> QFrame:
        """Proactive Structure Findings (local semantic CN / defect / adsorbate scan, no model calls)."""
        self.ai_findings_card = QFrame()
        self.ai_findings_card.setObjectName("AgentFindingsCard")
        fl = QVBoxLayout(self.ai_findings_card)
        fl.setContentsMargins(8, 7, 8, 7)
        fl.setSpacing(5)
        f_hdr_row = QHBoxLayout()
        f_hdr_row.setContentsMargins(0, 0, 0, 0)
        f_hdr_row.setSpacing(4)
        self.lbl_ai_findings_hdr = QLabel("Structure Findings")
        self.lbl_ai_findings_hdr.setObjectName("SectionHeader")
        self.lbl_ai_findings_hdr.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_ai_findings_sys = QLabel("")
        self.lbl_ai_findings_sys.setObjectName("MutedLabel")
        self.lbl_ai_findings_sys.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_ai_findings_sys.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        f_hdr_row.addWidget(self.lbl_ai_findings_hdr, 1)
        f_hdr_row.addWidget(self.lbl_ai_findings_sys, 1)
        fl.addLayout(f_hdr_row)
        self.ai_findings_list_layout = QVBoxLayout()
        self.ai_findings_list_layout.setContentsMargins(0, 0, 0, 0)
        self.ai_findings_list_layout.setSpacing(4)
        fl.addLayout(self.ai_findings_list_layout)
        self._ai_finding_buttons: list[QPushButton] = []
        self._ai_finding_step_buttons: list[QPushButton] = []
        self.ai_findings_card.hide()
        return self.ai_findings_card

    def _add_finding_select_step(self, finding: dict[str, Any]) -> PipelineStep | None:
        """Turn a Structure Finding's query into a named ``@selection`` pipeline step."""
        query = str(finding.get("query") or "").strip()
        if not query:
            return None
        base = re.sub(r"\W+", "_", str(finding.get("id") or "finding")).strip("_").lower() or "finding"
        if not (base[0].isalpha() or base[0] == "_"):
            base = f"f_{base}"
        taken = {str(s.params.get("name")) for s in self.doc.pipeline if s.kind == "select"}
        name, n = base, 2
        while name in taken:
            name, n = f"{base}_{n}", n + 1
        try:
            step = self.apply_pipeline_action("add_pipeline_step", kind="select", params={"name": name, "expr": query})
        except ValueError as exc:
            self._flash_status(f"Could not add selection step: {exc}", 3200)
            return None
        self._flash_status(f"Added pipeline selection @{name}", 2200)
        return step

    def _build_color_by_section(self) -> QWidget:
        """Color by Property: continuous per-atom coloring (colormap combo keeps its legacy name)."""
        host = QWidget()
        outer = QVBoxLayout(host)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        outer.addWidget(self._reg_scale(SectionHeader("Color by Property")))
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        grid.setColumnStretch(1, 1)

        grid.addWidget(QLabel("Property"), 0, 0)
        self.combo_color_by = StyledComboBox()
        self.combo_color_by.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_color_by.setMinimumContentsLength(6)
        self.combo_color_by.addItem("None", "none")
        self.combo_color_by.setToolTip(
            "Color atoms by a per-atom property (Z height, CN, |F|, magmom, scalar and pipeline-computed columns)"
        )
        self.combo_color_by.currentIndexChanged.connect(self._on_color_by_column_changed)
        grid.addWidget(self.combo_color_by, 0, 1, 1, 2)

        grid.addWidget(QLabel("Colormap"), 1, 0)
        self.combo_z_colormap = StyledComboBox()
        self.combo_z_colormap.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_z_colormap.setMinimumContentsLength(6)
        self.combo_z_colormap.addItems(list(COLOR_BY_COLORMAPS))
        self.combo_z_colormap.setToolTip(
            "Scientific colormap for property coloring (coolwarm / teal_burgundy are diverging)"
        )
        self.combo_z_colormap.currentTextChanged.connect(self._on_color_by_colormap_changed)
        grid.addWidget(self.combo_z_colormap, 1, 1, 1, 2)

        grid.addWidget(QLabel("Scope"), 2, 0)
        self.combo_color_by_scope = StyledComboBox()
        self.combo_color_by_scope.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_color_by_scope.setMinimumContentsLength(6)
        self.combo_color_by_scope.addItems(["All", "Selected", "Unselected"])
        self.combo_color_by_scope.setToolTip(
            "Atoms outside the scope keep their element / site colors (@name scopes come from pipeline selections)"
        )
        self.combo_color_by_scope.currentTextChanged.connect(self._on_display_control_changed)
        grid.addWidget(self.combo_color_by_scope, 2, 1, 1, 2)

        grid.addWidget(QLabel("Range"), 3, 0)
        cb_rng_row = QHBoxLayout()
        cb_rng_row.setContentsMargins(0, 0, 0, 0)
        cb_rng_row.setSpacing(4)
        self.edit_color_by_min = QLineEdit()
        self.edit_color_by_max = QLineEdit()
        for ed, tip in ((self.edit_color_by_min, "Lower bound (blank = auto)"), (self.edit_color_by_max, "Upper bound (blank = auto)")):
            ed.setPlaceholderText("Auto")
            ed.setProperty("compact", "true")
            ed.setMinimumWidth(42)
            ed.setToolTip(tip)
            ed.setValidator(_OptionalFiniteFloatValidator(ed))
            ed.editingFinished.connect(self._on_display_control_changed)
            cb_rng_row.addWidget(ed, 1)
        grid.addLayout(cb_rng_row, 3, 1, 1, 2)

        self.chk_color_by_global = self._reg_scale(ToggleSwitch("Global Range"))
        self.chk_color_by_global.setChecked(True)
        self.chk_color_by_global.setMinimumWidth(0)
        self.chk_color_by_global.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.chk_color_by_global.setToolTip("Use one value range across all trajectory frames so colors do not flicker")
        self.chk_color_by_global.toggled.connect(self._on_display_control_changed)
        grid.addWidget(self.chk_color_by_global, 4, 0, 1, 3)
        outer.addLayout(grid)
        # Pre-populate Z Height / CN so legacy colormap-only selection can switch coloring on.
        self._refresh_color_by_columns()
        return host

    def _on_selection_query_submitted(self) -> list[int] | None:
        """Select the atoms matching the Analyze-lens query field (same grammar as pipeline selections)."""
        text = self.entry_sel_query.text().strip()
        if not text or self._structure_cache is None:
            self._set_selection_query_error("")
            return None
        try:
            matches = query_atoms(
                self._structure_cache,
                text,
                selected=sorted(self._selected_atoms),
                bond_rules=self.doc.bond_rules,
            )
        except ValueError as exc:
            self._set_selection_query_error(str(exc))
            return None
        self._set_selection_query_error("")
        self._selected_atoms = set(matches)
        self._selection_order = list(matches)
        self._sync_selection_and_alphas(trigger_blender=True)
        self._record_history_snapshot()
        self._flash_status(f"Query matched {len(matches)} atom{'s' if len(matches) != 1 else ''}", 1800)
        return matches

    def _on_selection_query_to_step(self) -> PipelineStep | None:
        """Keep the query field as a named, re-evaluated ``@selection`` pipeline step."""
        text = self.entry_sel_query.text().strip()
        if not text:
            self._set_selection_query_error("")
            return None
        if self._structure_cache is not None:
            try:
                query_atoms(
                    self._structure_cache,
                    text,
                    selected=sorted(self._selected_atoms),
                    bond_rules=self.doc.bond_rules,
                )
            except ValueError as exc:
                self._set_selection_query_error(str(exc))
                return None
        taken = {str(s.params.get("name")) for s in self.doc.pipeline if s.kind == "select"}
        name, n = "query", 2
        while name in taken:
            name, n = f"query_{n}", n + 1
        try:
            step = self.apply_pipeline_action("add_pipeline_step", kind="select", params={"name": name, "expr": text})
        except ValueError as exc:
            self._set_selection_query_error(str(exc))
            return None
        self._set_selection_query_error("")
        self._flash_status(f"Added pipeline selection @{name}", 2200)
        return step

    def _set_selection_query_error(self, message: str) -> None:
        lbl = getattr(self, "lbl_sel_query_error", None)
        if lbl is None:
            return
        lbl.setText(message)
        lbl.setVisible(bool(message))

    def _build_quick_select_controls(self, panel: QWidget, lay: QVBoxLayout) -> None:
        """Compact selection controls hosted in the core View tab."""
        lay.addWidget(self._reg_scale(SectionHeader("Quick Select")))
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
            b.setProperty("compact", "true")
            b.setMinimumWidth(0)
            b.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            btn_row.addWidget(b, 1)
        lay.addLayout(btn_row)

        query_row = QHBoxLayout()
        query_row.setSpacing(4)
        self.entry_sel_query = QLineEdit()
        self.entry_sel_query.setPlaceholderText("elem=O & cn<3")
        self.entry_sel_query.setToolTip(
            "Select atoms by query, e.g. 'elem=Mn & cn<6', 'within(elem=Pt, 2.5) & elem=O', 'top_layers=2', "
            "'z_rel>4', '@surface' (Enter to select)"
        )
        self.entry_sel_query.setMinimumWidth(60)
        self.entry_sel_query.returnPressed.connect(self._on_selection_query_submitted)
        self.btn_sel_query = QPushButton("Select")
        self.btn_sel_query.setProperty("compact", "true")
        self.btn_sel_query.setToolTip("Select the atoms matching the query")
        self.btn_sel_query.clicked.connect(self._on_selection_query_submitted)
        self.btn_sel_query_step = QPushButton("+ Step")
        self.btn_sel_query_step.setProperty("compact", "true")
        self.btn_sel_query_step.setToolTip("Keep this query as a named @selection step in the pipeline")
        self.btn_sel_query_step.clicked.connect(self._on_selection_query_to_step)
        query_row.addWidget(self.entry_sel_query, 1)
        query_row.addWidget(self.btn_sel_query)
        query_row.addWidget(self.btn_sel_query_step)
        lay.addLayout(query_row)
        self.lbl_sel_query_error = QLabel("")
        self.lbl_sel_query_error.setObjectName("PipelineDiag")
        self.lbl_sel_query_error.setProperty("severity", "error")
        self.lbl_sel_query_error.setWordWrap(True)
        self.lbl_sel_query_error.hide()
        lay.addWidget(self.lbl_sel_query_error)

        self._elem_chips_host = QWidget()
        self._elem_chips_layout = QGridLayout(self._elem_chips_host)
        self._elem_chips_layout.setContentsMargins(0, 0, 0, 0)
        self._elem_chips_layout.setSpacing(4)
        self._elem_chip_buttons: list[QPushButton] = []
        self._elem_chips_host.hide()
        lay.addWidget(self._elem_chips_host)

        shell_row = QHBoxLayout()
        shell_row.setSpacing(4)
        self.btn_expand_shell = QPushButton("Expand Shell")
        self.btn_expand_shell.setProperty("compact", "true")
        self.btn_expand_shell.setMinimumWidth(0)
        self.btn_expand_shell.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_expand_shell.setToolTip("Expand selection to neighboring atoms within cutoff distance (Å)")
        self.btn_expand_shell.clicked.connect(self._on_expand_shell)
        self.spin_shell_cutoff = StyledDoubleSpinBox()
        self.spin_shell_cutoff.setRange(1.0, 8.0)
        self.spin_shell_cutoff.setSingleStep(0.2)
        self.spin_shell_cutoff.setValue(3.2)
        self.spin_shell_cutoff.setSuffix(" Å")
        self.spin_shell_cutoff.setMaximumWidth(96)
        shell_row.addWidget(self.btn_expand_shell, 1)
        shell_row.addWidget(self.spin_shell_cutoff)
        lay.addLayout(shell_row)
        # Selection Context Card: Focus / Substitute / Fix-Unfix / Delete (shown with a selection)
        lay.addWidget(self._build_selection_context_card())

    def _build_coordinates_section(self) -> CollapsibleSection:
        """Coordinates table hosted in the Structure Edit module."""
        self.sec_coordinates = self._reg_scale(CollapsibleSection("Coordinates", expanded=True))
        self.seg_atom_coords = self._reg_scale(
            SegmentedControl(
                [("cartesian", "Cartesian (Å)"), ("fractional", "Fractional (a,b,c)")],
                parent=self.sec_coordinates,
            )
        )
        self.seg_atom_coords.setToolTip("Switch atom coordinate table between Cartesian (Å) and Fractional (a, b, c) coordinates")
        self.seg_atom_coords.currentTextChanged.connect(self._on_atom_coord_mode_changed)
        self.sec_coordinates.body_layout.addWidget(self.seg_atom_coords)

        self.atom_list = _AtomListView()
        self.atom_list.setMinimumHeight(148)
        self.atom_list.element_select_requested.connect(self._on_element_chip_clicked)
        sel_model = self.atom_list.selectionModel()
        if sel_model is not None:
            sel_model.selectionChanged.connect(self._on_atom_list_selection_changed)
        self.sec_coordinates.body_layout.addWidget(self.atom_list, 1)
        return self.sec_coordinates

    def _build_visibility_fade_section(self, panel: QWidget) -> CollapsibleSection:
        """Visibility & Fade controls hosted in the Appearance & Overrides module."""
        self.sec_visibility_fade = self._reg_scale(CollapsibleSection("Visibility & Fade", expanded=True))
        lay = self.sec_visibility_fade.body_layout
        self.seg_fade_mode = self._reg_scale(
            SegmentedControl(
                [("off", "Off"), ("selected", "Fade Selected"), ("unselected", "Fade Others")],
                parent=panel,
            )
        )
        self.seg_fade_mode.setCurrentText("off")
        self.seg_fade_mode.setToolTip("Choose whether to attenuate opacity of selected atoms, unselected background atoms, or neither")
        self.seg_fade_mode.currentTextChanged.connect(self._on_fade_mode_segment_changed)
        lay.addWidget(self.seg_fade_mode)

        op_row = QHBoxLayout()
        lbl_op = QLabel("Opacity")
        lbl_op.setObjectName("MutedLabel")
        op_row.addWidget(lbl_op)
        self.slider_opacity = HairlineSlider(Qt.Orientation.Horizontal, default_value=0)
        self.slider_opacity.setRange(0, 100)
        self.slider_opacity.setValue(0)
        self.slider_opacity.setEnabled(False)
        self.slider_opacity.valueChanged.connect(self._on_opacity_changed)
        self.slider_opacity.sliderReleased.connect(self._on_opacity_released)
        self.lbl_opacity = QLabel("0%")
        self.lbl_opacity.setObjectName("MutedLabel")
        self.lbl_opacity.setMinimumWidth(34)
        op_row.addWidget(self.slider_opacity, 1)
        op_row.addWidget(self.lbl_opacity)
        lay.addLayout(op_row)

        # Hidden backing checkboxes keep CLI/session/test compatibility synced bidirectionally with seg_fade_mode
        self.chk_fade_selected = QCheckBox("Fade Selected Atoms", panel)
        self.chk_fade_selected.setChecked(False)
        self.chk_fade_selected.setMinimumWidth(0)
        self.chk_fade_selected.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.chk_fade_selected.toggled.connect(self._on_fade_selected_toggled)
        self.chk_fade_selected.hide()

        self.chk_fade_unselected = QCheckBox("Fade Unselected Atoms", panel)
        self.chk_fade_unselected.setChecked(False)
        self.chk_fade_unselected.setMinimumWidth(0)
        self.chk_fade_unselected.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.chk_fade_unselected.toggled.connect(self._on_fade_unselected_toggled)
        self.chk_fade_unselected.hide()

        self.chk_selection_outline = QCheckBox("Show Selection Outline")
        self.chk_selection_outline.setChecked(True)
        self.chk_selection_outline.setMinimumWidth(0)
        self.chk_selection_outline.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.chk_selection_outline.setToolTip("Show or hide teal selection outline rings while keeping selection active")
        self.chk_selection_outline.toggled.connect(self._on_selection_outline_toggled)
        lay.addWidget(self.chk_selection_outline)

        # Hidden backing label (live measurement readout is displayed cleanly in the viewport top-right HUD)
        self.lbl_measurement = QLabel("")
        self.lbl_measurement.setObjectName("MeasureLabel")
        self.lbl_measurement.setWordWrap(True)
        self.lbl_measurement.hide()
        lay.addWidget(self.lbl_measurement)
        return self.sec_visibility_fade

    def _build_annotations_section(self) -> CollapsibleSection:
        """Pinned measurement and caption controls hosted in the Annotations & Findings module."""
        self.sec_annotations = self._reg_scale(CollapsibleSection("Annotations", expanded=True))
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
        for pb in (self.btn_pin_measure, self.btn_pin_tilt, self.btn_pin_caption, self.btn_clear_annotations):
            pb.setProperty("compact", "true")
            pb.setMinimumWidth(0)
            pb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.sec_annotations.body_layout.addLayout(pin_grid)
        return self.sec_annotations

    def _build_per_atom_section(self) -> CollapsibleSection:
        """Per-atom visual overrides hosted in the Appearance & Overrides module."""
        self.sec_per_atom = self._reg_scale(CollapsibleSection("Per-Atom Overrides", expanded=False))
        app_atom_card = QFrame()
        app_atom_card.setObjectName("CardGroup")
        aal = QVBoxLayout(app_atom_card)
        aal.setContentsMargins(2, 2, 2, 2)
        aal.setSpacing(6)

        aa_hdr_row = QHBoxLayout()
        aa_hdr_row.setSpacing(4)
        self.btn_clear_atom_app = QPushButton("Clear")
        self.btn_clear_atom_app.setMaximumWidth(70)
        self.btn_clear_atom_app.setToolTip("Clear per-atom Style/Material/Color overrides on selected atoms (or all)")
        self.btn_clear_atom_app.clicked.connect(self._on_clear_atom_appearance)
        aa_hdr_row.addStretch(1)
        aa_hdr_row.addWidget(self.btn_clear_atom_app)
        aal.addLayout(aa_hdr_row)

        aa_grid = QGridLayout()
        aa_grid.setSpacing(4)
        aa_grid.addWidget(QLabel("Style"), 0, 0)
        self.combo_sel_atom_style = StyledComboBox()
        self.combo_sel_atom_style.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_sel_atom_style.setMinimumContentsLength(4)
        self.combo_sel_atom_style.addItems(["Default", "Space-Filling", "Ball & Stick", "Licorice"])
        self.combo_sel_atom_style.setToolTip("Override display style for selected atom(s) only")
        self.combo_sel_atom_style.currentTextChanged.connect(self._on_sel_atom_style_changed)
        aa_grid.addWidget(self.combo_sel_atom_style, 0, 1, 1, 2)

        aa_grid.addWidget(QLabel("Material"), 1, 0)
        self.combo_sel_atom_material = StyledComboBox()
        self.combo_sel_atom_material.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_sel_atom_material.setMinimumContentsLength(4)
        self.combo_sel_atom_material.addItem("Default")
        add_finish_combo_items(self.combo_sel_atom_material)
        self.combo_sel_atom_material.setToolTip("Override surface finish for selected atom(s) only")
        self.combo_sel_atom_material.currentTextChanged.connect(self._on_sel_atom_material_changed)
        aa_grid.addWidget(self.combo_sel_atom_material, 1, 1, 1, 2)
        aa_grid.setColumnStretch(1, 1)

        aa_grid.addWidget(QLabel("Color"), 2, 0)
        self.btn_sel_atom_color = QPushButton("Element Default")
        self.btn_sel_atom_color.setProperty("compact", "true")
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
        self.sec_per_atom.body_layout.addWidget(app_atom_card)
        return self.sec_per_atom

    def _build_atom_lights_section(self) -> CollapsibleSection:
        """Atom Light Source section (placed in the Studio lens, below Bokeh)."""
        self.sec_atom_lights = self._reg_scale(CollapsibleSection("Atom Light Emitters", expanded=False))
        light_card = QFrame()
        light_card.setObjectName("CardGroup")
        ll = QVBoxLayout(light_card)
        ll.setContentsMargins(2, 2, 2, 2)
        ll.setSpacing(6)

        lbtn_row = QHBoxLayout()
        lbtn_row.setSpacing(4)
        self.btn_set_light = QPushButton("Set Selected as Light")
        self.btn_set_light.setProperty("compact", "true")
        self.btn_set_light.setToolTip("Turn selected atom(s) into colored point lights with an optical radial halo")
        self.btn_set_light.clicked.connect(self._on_set_selected_as_light)
        self.btn_clear_lights = QPushButton("Clear")
        self.btn_clear_lights.setProperty("compact", "true")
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
        self.btn_light_color.setProperty("compact", "true")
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
        self.slider_light_power = HairlineSlider(Qt.Orientation.Horizontal, default_value=100)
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
        self.slider_light_halo = HairlineSlider(Qt.Orientation.Horizontal, default_value=100)
        self.slider_light_halo.setRange(0, 250)
        self.slider_light_halo.setValue(100)
        self.slider_light_halo.valueChanged.connect(self._on_light_halo_changed)
        self.slider_light_halo.sliderReleased.connect(self._on_light_halo_released)
        self.lbl_light_halo = QLabel("100%")
        self.lbl_light_halo.setMinimumWidth(38)
        lhalo_row.addWidget(self.slider_light_halo, 1)
        lhalo_row.addWidget(self.lbl_light_halo)
        ll.addLayout(lhalo_row)

        self.sec_atom_lights.body_layout.addWidget(light_card)
        return self.sec_atom_lights

    def _build_studio_module(self) -> QWidget:
        """Studio & Render module: key light, depth fog, camera shots, bokeh, backdrop & Cycles export."""
        inner, lay = self._make_module_container("studio_render")

        # ---- 1. Key Light & Depth Fog ----
        self.sec_key_light = self._reg_scale(CollapsibleSection("Lighting & Key Light", expanded=False))
        kl_lay = self.sec_key_light.body_layout
        kl_hdr_row = QHBoxLayout()
        kl_hdr_row.addWidget(QLabel("Key Light"))
        kl_hdr_row.addStretch(1)
        self.btn_key_light_reset = QPushButton("Reset")
        self.btn_key_light_reset.setProperty("ghost", "true")
        self.btn_key_light_reset.setProperty("compact", "true")
        self.btn_key_light_reset.setToolTip("Reset key light to default style lighting")
        self.btn_key_light_reset.clicked.connect(self._on_key_light_reset)
        kl_hdr_row.addWidget(self.btn_key_light_reset)
        kl_lay.addLayout(kl_hdr_row)

        self.key_light_hemisphere = KeyLightHemisphereWidget(
            azimuth_deg=DEFAULT_KEY_LIGHT_AZIMUTH,
            elevation_deg=DEFAULT_KEY_LIGHT_ELEVATION,
        )
        self.key_light_hemisphere.light_changed.connect(self._on_key_light_dragged)
        self.key_light_hemisphere.light_committed.connect(self._on_key_light_committed)
        self.key_light_hemisphere.reset_requested.connect(self._on_key_light_reset)
        kl_lay.addWidget(self.key_light_hemisphere)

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
        kl_lay.addWidget(self.key_light_readout)

        self.chk_depth_fog = self._reg_scale(ToggleSwitch("Depth Fog"))
        self.chk_depth_fog.setToolTip("Atmospheric depth fog fade in OpenGL 3D viewport")
        self.chk_depth_fog.toggled.connect(self._on_overlay_toggle_changed)
        kl_lay.addWidget(self.chk_depth_fog)
        lay.addWidget(self.sec_key_light)

        # ---- 2. Camera & Saved Shots ----
        self.sec_camera_shots = self._reg_scale(CollapsibleSection("Camera & Saved Shots", expanded=False))
        cam_lay = self.sec_camera_shots.body_layout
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
        cam_lay.addLayout(p_grid)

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
        cam_lay.addLayout(bm_row)
        lay.addWidget(self.sec_camera_shots)

        # ---- 3. Depth of Field (Bokeh) ----
        self.sec_bokeh = self._reg_scale(CollapsibleSection("Bokeh (Depth of Field)", expanded=False))
        self.chk_dof = self._reg_scale(ToggleSwitch("Enable Bokeh (DOF)"))
        self.chk_dof.setChecked(False)
        self.chk_dof.setToolTip("Enable depth-of-field Bokeh blur in 60fps GL preview and Blender Cycles")
        self.chk_dof.toggled.connect(self._on_dof_toggled)
        self.sec_bokeh.body_layout.addWidget(self.chk_dof)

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
        self.sec_bokeh.body_layout.addLayout(df_btn_row)

        self.lbl_dof_target = QLabel("Focus Plane: Center (0.0 Å)")
        self.lbl_dof_target.setObjectName("MutedLabel")
        self.lbl_dof_target.setWordWrap(True)
        self.sec_bokeh.body_layout.addWidget(self.lbl_dof_target)

        df_focus_row = QHBoxLayout()
        df_focus_row.setSpacing(6)
        df_focus_row.addWidget(QLabel("Focus"))
        self.slider_dof_focus = HairlineSlider(Qt.Orientation.Horizontal, default_value=0)
        self.slider_dof_focus.setRange(-300, 300)
        self.slider_dof_focus.setValue(0)
        self.slider_dof_focus.valueChanged.connect(self._on_dof_focus_slider_changed)
        self.slider_dof_focus.sliderReleased.connect(self._on_dof_slider_released)
        self.lbl_dof_focus = self._reg_scale(ClickToEditValueLabel("0.0 Å"))
        self.lbl_dof_focus.setMinimumWidth(46)
        self.lbl_dof_focus.value_entered.connect(
            lambda v: (self.slider_dof_focus.setValue(max(-300, min(300, int(round(v * 10.0))))), self._on_dof_slider_released())
        )
        self.lbl_dof_focus.reset_requested.connect(self._on_dof_focus_reset)
        df_focus_row.addWidget(self.slider_dof_focus, 1)
        df_focus_row.addWidget(self.lbl_dof_focus)
        self.sec_bokeh.body_layout.addLayout(df_focus_row)

        df_blur_row = QHBoxLayout()
        df_blur_row.setSpacing(6)
        df_blur_row.addWidget(QLabel("Blur"))
        self.slider_dof_blur = HairlineSlider(Qt.Orientation.Horizontal, default_value=60)
        self.slider_dof_blur.setRange(5, 200)
        self.slider_dof_blur.setValue(60)
        self.slider_dof_blur.valueChanged.connect(self._on_dof_blur_slider_changed)
        self.slider_dof_blur.sliderReleased.connect(self._on_dof_slider_released)
        self.lbl_dof_blur = self._reg_scale(ClickToEditValueLabel("60%"))
        self.lbl_dof_blur.setMinimumWidth(46)
        self.lbl_dof_blur.value_entered.connect(
            lambda v: (self.slider_dof_blur.setValue(max(5, min(200, int(round(v))))), self._on_dof_slider_released())
        )
        self.lbl_dof_blur.reset_requested.connect(
            lambda: (self.slider_dof_blur.setValue(60), self._on_dof_slider_released())
        )
        df_blur_row.addWidget(self.slider_dof_blur, 1)
        df_blur_row.addWidget(self.lbl_dof_blur)
        self.sec_bokeh.body_layout.addLayout(df_blur_row)
        lay.addWidget(self.sec_bokeh)

        # ---- 4. Render & Export ----
        self.sec_render_export = self._reg_scale(CollapsibleSection("Render & Export", expanded=False))
        self._build_render_export_section(inner, self.sec_render_export.body_layout)

        self.chk_auto_preview = self._reg_scale(ToggleSwitch("Auto Blender Preview"))
        self.chk_auto_preview.setChecked(True)
        self.chk_auto_preview.setToolTip("Automatically render fast low-res Cycles preview when camera drag stops")
        self.sec_render_export.body_layout.addWidget(self.chk_auto_preview)
        lay.addWidget(self.sec_render_export)
        return inner

    def _build_render_export_section(self, inner: QWidget, lay: QVBoxLayout) -> None:
        """Backdrop / export background, Cycles output settings and export actions."""
        # Hidden backing Canvas Backdrop picker (driven by top-bar BackdropDotPicker & Settings)
        self.combo_backdrop = StyledComboBox(inner)
        self.combo_backdrop.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_backdrop.setMinimumContentsLength(8)
        self.combo_backdrop.addItems(["Dark", "White", "Transparent", "Custom Image..."])
        self.combo_backdrop.setMaxVisibleItems(8)
        self.combo_backdrop.view().setMinimumWidth(164)
        self.combo_backdrop.view().setMinimumHeight(148)
        self.combo_backdrop.setCurrentText("Dark")
        self.combo_backdrop.setToolTip("Viewport & welcome screen backdrop (Dark / White / Transparent / Custom Image)")
        self.combo_backdrop.currentTextChanged.connect(self._on_backdrop_changed)
        self.combo_backdrop.activated.connect(self._on_backdrop_activated)
        self.combo_backdrop.hide()

        lay.addWidget(self._reg_scale(SectionHeader("Backdrop & Style")))
        bg_grid = QGridLayout()
        bg_grid.setSpacing(6)

        lbl_sbg = QLabel("Export BG")
        lbl_sbg.setObjectName("MutedLabel")
        bg_grid.addWidget(lbl_sbg, 0, 0)
        self.combo_save_bg = StyledComboBox()
        self.combo_save_bg.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_save_bg.setMinimumContentsLength(8)
        self.combo_save_bg.addItems(["Transparent", "Dark", "White", "Custom Image..."])
        self.combo_save_bg.setMaxVisibleItems(8)
        self.combo_save_bg.view().setMinimumHeight(148)
        self.combo_save_bg.setCurrentText("Transparent")
        self.combo_save_bg.setToolTip("Background used when saving PNG files (Transparent RGBA by default; Canvas BG is in the top bar)")
        self.combo_save_bg.currentTextChanged.connect(self._on_save_bg_changed)
        self.combo_save_bg.activated.connect(self._on_save_bg_activated)
        bg_grid.addWidget(self.combo_save_bg, 0, 1, 1, 2)

        lbl_st = QLabel("Style")
        lbl_st.setObjectName("MutedLabel")
        bg_grid.addWidget(lbl_st, 1, 0)
        self.combo_style = StyledComboBox()
        self.combo_style.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_style.setMinimumContentsLength(8)
        self.combo_style.set_display_formatter(_format_style_choice_label)
        style_names = sorted(set(_win_attr("_collect_style_files", _collect_style_files)().keys()) | {"default", "studio", "matte", "ball_and_stick"})
        self.combo_style.addItems(style_names)
        self.combo_style.setCurrentText("default")
        self.combo_style.currentTextChanged.connect(self._on_style_combo_changed)
        bg_grid.addWidget(self.combo_style, 1, 1, 1, 2)
        bg_grid.setColumnStretch(1, 1)
        lay.addLayout(bg_grid)

        lay.addWidget(HairlineDivider())

        lay.addWidget(self._reg_scale(SectionHeader("Render & Export")))
        rg = QGridLayout()
        rg.setSpacing(6)

        lbl_res = QLabel("Resolution")
        lbl_res.setObjectName("MutedLabel")
        rg.addWidget(lbl_res, 0, 0)
        self.combo_resolution = StyledComboBox()
        self.combo_resolution.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_resolution.setMinimumContentsLength(8)
        self.combo_resolution.addItems(list(JOURNAL_PRESETS.keys()))
        self.combo_resolution.setToolTip("Select output pixels and journal publication DPI metadata")
        self.combo_resolution.currentTextChanged.connect(self._on_res_preset_changed)
        rg.addWidget(self.combo_resolution, 0, 1, 1, 2)

        lbl_smp = QLabel("Samples")
        lbl_smp.setObjectName("MutedLabel")
        rg.addWidget(lbl_smp, 1, 0)
        self.spin_samples = StyledSpinBox()
        self.spin_samples.setRange(1, 512)
        self.spin_samples.setValue(64)
        rg.addWidget(self.spin_samples, 1, 1, 1, 2)

        lbl_out = QLabel("Output")
        lbl_out.setObjectName("MutedLabel")
        rg.addWidget(lbl_out, 2, 0)
        self.entry_output = QLineEdit()
        self.entry_output.setPlaceholderText("Auto (<input>.png)")
        self.entry_output.textChanged.connect(lambda t: self.entry_output.setToolTip(t.strip() or "Auto (<input>.png)"))
        self.btn_browse_out = QPushButton("...")
        self.btn_browse_out.setProperty("iconbtn", "true")
        self.btn_browse_out.setFixedSize(32, 32)
        self.btn_browse_out.clicked.connect(self._browse_output)
        rg.addWidget(self.entry_output, 2, 1)
        rg.addWidget(self.btn_browse_out, 2, 2)

        # Hidden backing Blender path field (editable in Settings... and synced with compact 1-line status row)
        self.entry_blender = QLineEdit(inner)
        self.entry_blender.setPlaceholderText("Auto-detect")
        self.entry_blender.textChanged.connect(self._on_blender_path_changed)
        self.entry_blender.hide()

        lbl_bl = QLabel("Blender")
        lbl_bl.setObjectName("MutedLabel")
        rg.addWidget(lbl_bl, 3, 0)
        self.lbl_blender_status = QLabel("Auto-detect")
        self.lbl_blender_status.setObjectName("MutedLabel")
        self.lbl_blender_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_browse_blender = QPushButton("Locate...")
        self.btn_browse_blender.setProperty("ghost", "true")
        self.btn_browse_blender.setProperty("compact", "true")
        self.btn_browse_blender.setToolTip("Select Blender executable path (also configurable in Settings...)")
        self.btn_browse_blender.clicked.connect(self._browse_blender)
        rg.addWidget(self.lbl_blender_status, 3, 1)
        rg.addWidget(self.btn_browse_blender, 3, 2)
        rg.setColumnStretch(1, 1)

        lay.addLayout(rg)

        exp_grid = QGridLayout()
        exp_grid.setSpacing(6)
        self.btn_studio_render_highres = QPushButton("Render High-Res PNG")
        self.btn_studio_render_highres.setProperty("primary", "true")
        self.btn_studio_render_highres.setToolTip("Render publication-grade PNG in Blender Cycles (Ctrl+R)")
        self.btn_studio_render_highres.clicked.connect(self._on_render)
        btn_exp_panel = QPushButton("Top + Side")
        btn_exp_panel.setToolTip("Render Top + Side publication panel")
        btn_exp_panel.setProperty("compact", "true")
        btn_exp_panel.clicked.connect(self._on_render_top_side_panel)
        btn_exp_batch = QPushButton("Batch...")
        btn_exp_batch.setToolTip("Batch render a folder of structures")
        btn_exp_batch.setProperty("compact", "true")
        btn_exp_batch.clicked.connect(self._on_batch_render)
        btn_exp_blender = QPushButton("Blender")
        btn_exp_blender.setToolTip("Open current scene in Blender")
        btn_exp_blender.setProperty("compact", "true")
        btn_exp_blender.clicked.connect(self._on_open_in_blender)
        btn_exp_folder = QPushButton("Folder")
        btn_exp_folder.setToolTip("Show output folder")
        btn_exp_folder.setProperty("compact", "true")
        btn_exp_folder.clicked.connect(self._on_open_folder)
        exp_grid.addWidget(self.btn_studio_render_highres, 0, 0, 1, 2)
        exp_grid.addWidget(btn_exp_panel, 1, 0)
        exp_grid.addWidget(btn_exp_batch, 1, 1)
        exp_grid.addWidget(btn_exp_blender, 2, 0)
        exp_grid.addWidget(btn_exp_folder, 2, 1)
        lay.addLayout(exp_grid)

    def _build_ai_tab(self) -> QScrollArea:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(2, 4, 4, 8)
        lay.setSpacing(8)

        # Provider Card (Google Gemini, ChatGPT Codex CLI, Claude Code CLI) — collapsible
        prov_card = QFrame()
        prov_card.setObjectName("CardGroup")
        self.ai_account_card = prov_card
        pl = QVBoxLayout(prov_card)
        pl.setContentsMargins(6, 8, 6, 8)
        pl.setSpacing(6)
        self._ai_account_card_layout = pl
        self._ai_account_expanded = True

        hdr_p_row = QHBoxLayout()
        hdr_p_row.setContentsMargins(0, 0, 0, 0)
        hdr_p_row.setSpacing(6)
        hdr_p = QPushButton("▾  Account")
        hdr_p.setObjectName("SectionHeaderToggle")
        hdr_p.setCursor(Qt.CursorShape.PointingHandCursor)
        hdr_p.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        hdr_p.setToolTip("Collapse or expand Account & model settings")
        hdr_p.clicked.connect(lambda: self._set_ai_account_expanded(not self._ai_account_expanded))
        self.lbl_ai_account_hdr = hdr_p
        self.btn_ai_refresh = QPushButton("")
        self.btn_ai_refresh.setIcon(_make_circular_arrow_icon(15, clockwise=True))
        self.btn_ai_refresh.setIconSize(QSize(15, 15))
        self.btn_ai_refresh.setProperty("iconbtn", "true")
        self.btn_ai_refresh.setFixedSize(26, 26)
        self.btn_ai_refresh.setToolTip("Re-check Studio Agent authentication & available models")
        self.btn_ai_refresh.clicked.connect(self._on_ai_refresh_clicked)
        self.lbl_ai_account_summary = QPushButton("")
        self.lbl_ai_account_summary.setObjectName("AccountStatusLink")
        self.lbl_ai_account_summary.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_ai_account_summary.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.lbl_ai_account_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_ai_account_summary.clicked.connect(lambda: self._set_ai_account_expanded(True))
        self.lbl_ai_account_summary.hide()
        hdr_p_row.addWidget(hdr_p)
        hdr_p_row.addWidget(self.btn_ai_refresh)
        hdr_p_row.addWidget(self.lbl_ai_account_summary, 1)
        pl.addLayout(hdr_p_row)

        self.ai_account_body = QWidget()
        body_lay = QVBoxLayout(self.ai_account_body)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(6)

        acct_grid = QGridLayout()
        acct_grid.setContentsMargins(0, 0, 0, 0)
        acct_grid.setHorizontalSpacing(6)
        acct_grid.setVerticalSpacing(6)
        acct_grid.setColumnStretch(1, 1)

        lbl_a = QLabel("Agent")
        lbl_a.setObjectName("MutedLabel")
        self.lbl_ai_agent = lbl_a
        self.combo_ai_provider = StyledComboBox()
        self.combo_ai_provider.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_ai_provider.setMinimumContentsLength(3)
        self.combo_ai_provider.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.combo_ai_provider.setToolTip("Studio Agent backend — Google Gemini (Free / Pro / Ultra), ChatGPT Codex CLI, or Claude Code CLI")
        self.combo_ai_provider.currentIndexChanged.connect(self._on_ai_provider_changed)
        self.btn_ai_login = QPushButton("Sign In")
        self.btn_ai_login.setProperty("compact", "true")
        self.btn_ai_login.setMinimumWidth(0)
        self.btn_ai_login.setToolTip("Sign in or enter a $0 free API key")
        self.btn_ai_login.clicked.connect(self._on_ai_login_clicked)
        acct_grid.addWidget(lbl_a, 0, 0)
        acct_grid.addWidget(self.combo_ai_provider, 0, 1)
        acct_grid.addWidget(self.btn_ai_login, 0, 2)

        lbl_m = QLabel("Model")
        lbl_m.setObjectName("MutedLabel")
        self.combo_ai_model = StyledComboBox()
        self.combo_ai_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_ai_model.setMinimumContentsLength(3)
        self.combo_ai_model.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.combo_ai_model.setToolTip("Model to use for Studio Agent requests (pick Extra models... to add hidden or custom models)")
        self.combo_ai_model.currentTextChanged.connect(self._on_ai_model_changed)
        self.btn_ai_key = QPushButton("Key")
        self.btn_ai_key.setProperty("compact", "true")
        self.btn_ai_key.setMaximumWidth(56)
        self.btn_ai_key.setToolTip("Set or update free API key")
        self.btn_ai_key.clicked.connect(self._on_ai_key_clicked)
        self.btn_ai_key.hide()
        acct_grid.addWidget(lbl_m, 1, 0)
        acct_grid.addWidget(self.combo_ai_model, 1, 1)
        acct_grid.addWidget(self.btn_ai_key, 1, 2)
        body_lay.addLayout(acct_grid)

        # Studio Agent 2.0 vision gating: Auto attaches the 512 px viewport image only for visual requests
        vision_row = QHBoxLayout()
        vision_row.setContentsMargins(0, 0, 0, 0)
        vision_row.setSpacing(6)
        self.chk_ai_attach_view = QCheckBox("Viewport Image")
        self.chk_ai_attach_view.setChecked(True)
        self.chk_ai_attach_view.setMinimumWidth(0)
        self.chk_ai_attach_view.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.chk_ai_attach_view.setToolTip("Send a 512 px viewport snapshot to vision-capable backends (Off = text only)")
        self.combo_ai_vision_mode = StyledComboBox()
        for v_label, v_key in VISION_MODE_ITEMS:
            self.combo_ai_vision_mode.addItem(v_label, v_key)
        self.combo_ai_vision_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_ai_vision_mode.setMinimumContentsLength(4)
        self.combo_ai_vision_mode.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.combo_ai_vision_mode.setToolTip(
            "Viewport image per request — Auto: only for visual / aesthetic / framing requests and Auto-Director "
            "verification rounds; Always: every request; Off: text only (an attached Ref figure is still sent)"
        )
        self.combo_ai_vision_mode.currentIndexChanged.connect(self._on_ai_vision_mode_changed)
        self.chk_ai_attach_view.toggled.connect(self._on_ai_attach_view_toggled)
        vision_row.addWidget(self.chk_ai_attach_view, 1)
        vision_row.addWidget(self.combo_ai_vision_mode, 0)
        body_lay.addLayout(vision_row)

        self.chk_ai_auto_director = QCheckBox("Auto-Director (3×)")
        self.chk_ai_auto_director.setChecked(True)
        self.chk_ai_auto_director.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.chk_ai_auto_director.setToolTip(
            "Automatically inspect the updated viewport and refine up to 3 rounds (single-step Undo, stop anytime)"
        )
        body_lay.addWidget(self.chk_ai_auto_director)

        self.chk_ai_split_compare = QCheckBox("Compare in Split View")
        self.chk_ai_split_compare.setChecked(False)
        self.chk_ai_split_compare.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.chk_ai_split_compare.setToolTip(
            "Show each Agent proposal beside the current view (Split Compare) and apply it only on Apply; "
            "one proposal round instead of Auto-Director. Orbiting while the Agent works also stages the reply."
        )
        self.chk_ai_split_compare.toggled.connect(self._on_ai_split_compare_toggled)
        body_lay.addWidget(self.chk_ai_split_compare)

        self.lbl_ai_status = QLabel("Checking free & subscription backends...")
        self.lbl_ai_status.setObjectName("MutedLabel")
        self.lbl_ai_status.setWordWrap(True)
        body_lay.addWidget(self.lbl_ai_status)
        pl.addWidget(self.ai_account_body)
        lay.addWidget(prov_card)

        # Chat & Control Card
        chat_card = QFrame()
        chat_card.setObjectName("CardGroup")
        chl = QVBoxLayout(chat_card)
        chl.setContentsMargins(6, 8, 6, 8)
        chl.setSpacing(6)
        hdr_c_row = QHBoxLayout()
        hdr_c_row.setContentsMargins(0, 0, 0, 0)
        hdr_c_row.setSpacing(4)
        hdr_c = QLabel("Studio Agent")
        hdr_c.setObjectName("SectionHeader")
        hdr_c_row.addWidget(hdr_c)
        hdr_c_row.addStretch(1)
        chl.addLayout(hdr_c_row)

        hdr_tools_row = QHBoxLayout()
        hdr_tools_row.setContentsMargins(0, 0, 0, 0)
        hdr_tools_row.setSpacing(4)
        self.btn_ai_guide_me = QPushButton("Guide")
        self.btn_ai_guide_me.setProperty("compact", "true")
        self.btn_ai_guide_me.setMinimumWidth(0)
        self.btn_ai_guide_me.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_ai_guide_me.setToolTip("Guide Me: launch AI-led proposal cards tailored to this structure and your Research Profile")
        self.btn_ai_guide_me.clicked.connect(self._start_guided_grill_me)
        self.btn_ai_ref_img = QPushButton("Ref")
        self.btn_ai_ref_img.setProperty("compact", "true")
        self.btn_ai_ref_img.setMinimumWidth(0)
        self.btn_ai_ref_img.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_ai_ref_img.setToolTip("Attach a target reference figure (PNG/JPG, or Ctrl+V paste) so Studio Agent clones its style")
        self.btn_ai_ref_img.clicked.connect(self._on_browse_ref_image)
        self.btn_ai_profile = QPushButton("Profile")
        self.btn_ai_profile.setProperty("compact", "true")
        self.btn_ai_profile.setMinimumWidth(0)
        self.btn_ai_profile.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_ai_profile.setToolTip("Configure Research Topic, Journal defaults, Standing Instructions & Learned Preferences")
        self.btn_ai_profile.clicked.connect(self._show_research_profile_dialog)
        self.btn_ai_skill = QPushButton("Skill")
        self.btn_ai_skill.setProperty("compact", "true")
        self.btn_ai_skill.setMinimumWidth(0)
        self.btn_ai_skill.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_ai_skill.setToolTip("Inspect the built-in Studio Skill & command manual passed to the Agent")
        self.btn_ai_skill.clicked.connect(self._show_agent_skill_dialog)
        hdr_tools_row.addWidget(self.btn_ai_guide_me, 1)
        hdr_tools_row.addWidget(self.btn_ai_ref_img, 1)
        hdr_tools_row.addWidget(self.btn_ai_profile, 1)
        hdr_tools_row.addWidget(self.btn_ai_skill, 1)
        chl.addLayout(hdr_tools_row)

        self.ai_chat_box = _AgentChatLog()
        self.ai_chat_box.setMinimumWidth(0)
        self.ai_chat_box.setMinimumHeight(165)
        self.ai_chat_box.setHtml(
            '<div style="color:#CBD5E1; line-height:1.35;">'
            'Armed with the built-in Studio Skills. Use <b>Guide</b> for tailored figure proposals, '
            'paste a <b>Ref</b> image (Ctrl+V), or ask below (Ctrl+Z to undo).</div>'
            '<div style="color:#8E9CA8; font-size:11px; margin-top:4px;">'
            'Free Google Gemini models available (may vary during high server demand). '
            'Sent externally only on Send.</div>'
        )
        chl.addWidget(self.ai_chat_box, 1)

        # Interactive Grill-Me Proposal Card (inside Agent tab; zero viewport overlays)
        self.ai_proposal_card = QFrame()
        self.ai_proposal_card.setObjectName("AgentProposalCard")
        prop_lay = QVBoxLayout(self.ai_proposal_card)
        prop_lay.setContentsMargins(9, 8, 9, 8)
        prop_lay.setSpacing(6)
        prop_hdr = QHBoxLayout()
        prop_hdr.setContentsMargins(0, 0, 0, 0)
        prop_hdr.setSpacing(4)
        self.lbl_proposal_title = QLabel("PROPOSAL")
        self.lbl_proposal_title.setObjectName("SectionHeader")
        self.lbl_proposal_title.setMinimumWidth(0)
        self.lbl_proposal_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_proposal_close = QPushButton("×")
        self.btn_proposal_close.setProperty("spatial_close", "true")
        self.btn_proposal_close.setFixedSize(20, 20)
        self.btn_proposal_close.setToolTip("Dismiss proposal card")
        self.btn_proposal_close.clicked.connect(self._dismiss_proposal_card)
        prop_hdr.addWidget(self.lbl_proposal_title, 1)
        prop_hdr.addWidget(self.btn_proposal_close)
        prop_lay.addLayout(prop_hdr)
        self.lbl_proposal_question = QLabel("")
        self.lbl_proposal_question.setWordWrap(True)
        self.lbl_proposal_question.setMinimumWidth(0)
        self.lbl_proposal_question.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        prop_lay.addWidget(self.lbl_proposal_question)
        self.lbl_proposal_loading = QLabel("")
        self.lbl_proposal_loading.setObjectName("MutedLabel")
        self.lbl_proposal_loading.setWordWrap(True)
        self.lbl_proposal_loading.setMinimumWidth(0)
        self.lbl_proposal_loading.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_proposal_loading.hide()
        prop_lay.addWidget(self.lbl_proposal_loading)
        self.proposal_options_layout = QVBoxLayout()
        self.proposal_options_layout.setContentsMargins(0, 0, 0, 0)
        self.proposal_options_layout.setSpacing(4)
        prop_lay.addLayout(self.proposal_options_layout)
        self._proposal_option_buttons: list[QPushButton] = []

        # Custom refinement row: lets the user request tweaked/alternative cards (e.g. "1번으로 하되 다른 색")
        self.proposal_refine_widget = QWidget(self.ai_proposal_card)
        ref_in_lay = QHBoxLayout(self.proposal_refine_widget)
        ref_in_lay.setContentsMargins(0, 3, 0, 0)
        ref_in_lay.setSpacing(4)
        self.entry_proposal_custom = QLineEdit(self.proposal_refine_widget)
        self.entry_proposal_custom.setMinimumWidth(0)
        self.entry_proposal_custom.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.entry_proposal_custom.setPlaceholderText("Or tweak (e.g. #1 colors)...")
        self.entry_proposal_custom.setToolTip(
            "Request revised proposal cards (e.g. 'Use #1 with calmer academic colors' or '1번으로 하되 색만 바꿔줘')"
        )
        self.entry_proposal_custom.returnPressed.connect(self._on_proposal_custom_submit)
        self.btn_proposal_refine = QPushButton("Refine", self.proposal_refine_widget)
        self.btn_proposal_refine.setProperty("compact", "true")
        self.btn_proposal_refine.setToolTip("Ask AI to re-propose cards with your adjustment")
        self.btn_proposal_refine.clicked.connect(self._on_proposal_custom_submit)
        ref_in_lay.addWidget(self.entry_proposal_custom, 1)
        ref_in_lay.addWidget(self.btn_proposal_refine, 0)
        prop_lay.addWidget(self.proposal_refine_widget)

        prop_foot = QHBoxLayout()
        prop_foot.setContentsMargins(0, 2, 0, 0)
        prop_foot.setSpacing(4)
        self.btn_proposal_accept_rec = QPushButton("Accept ★")
        self.btn_proposal_accept_rec.setProperty("primary", "true")
        self.btn_proposal_accept_rec.setProperty("compact", "true")
        self.btn_proposal_accept_rec.setMinimumWidth(0)
        self.btn_proposal_accept_rec.setToolTip("Accept the ★ recommended option")
        self.btn_proposal_accept_rec.clicked.connect(self._on_proposal_accept_recommended)
        prop_foot.addStretch(1)
        prop_foot.addWidget(self.btn_proposal_accept_rec)
        prop_lay.addLayout(prop_foot)
        self.ai_proposal_card.hide()
        chl.addWidget(self.ai_proposal_card)

        # Pinned prompt footer (always visible even in compact floating-bar mode)
        self._ai_prompt_footer = QWidget()
        foot_lay = QVBoxLayout(self._ai_prompt_footer)
        foot_lay.setContentsMargins(0, 0, 0, 0)
        foot_lay.setSpacing(4)

        # Context Pills Row (@sel chip + Reference Figure pill)
        self.ai_sel_chip_frame = QFrame()
        self.ai_sel_chip_frame.setObjectName("AgentSelChipRow")
        sel_chip_lay = QHBoxLayout(self.ai_sel_chip_frame)
        sel_chip_lay.setContentsMargins(0, 0, 0, 0)
        sel_chip_lay.setSpacing(4)
        self.btn_ai_sel_chip = QPushButton("@sel")
        self.btn_ai_sel_chip.setObjectName("AgentSelChip")
        self.btn_ai_sel_chip.setMinimumWidth(0)
        self.btn_ai_sel_chip.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.btn_ai_sel_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_sel_chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_ai_sel_chip.clicked.connect(lambda: self.emit_reverse_spatial_feedback(copy_to_clipboard=True))
        self.btn_ai_sel_detach = QPushButton("×")
        self.btn_ai_sel_detach.setProperty("spatial_close", "true")
        self.btn_ai_sel_detach.setToolTip("Detach @sel context from Agent prompt")
        self.btn_ai_sel_detach.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_ai_sel_detach.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_ai_sel_detach.setFixedSize(20, 20)
        self.btn_ai_sel_detach.clicked.connect(self._detach_agent_sel_chip)
        sel_chip_lay.addWidget(self.btn_ai_sel_chip, 1)
        sel_chip_lay.addWidget(self.btn_ai_sel_detach)
        self.ai_sel_chip_frame.hide()
        foot_lay.addWidget(self.ai_sel_chip_frame)

        self.ai_ref_img_frame = QFrame()
        self.ai_ref_img_frame.setObjectName("AgentSelChipRow")
        ref_lay = QHBoxLayout(self.ai_ref_img_frame)
        ref_lay.setContentsMargins(0, 0, 0, 0)
        ref_lay.setSpacing(4)
        self.lbl_ai_ref_img = QLabel("")
        self.lbl_ai_ref_img.setObjectName("MutedLabel")
        self.lbl_ai_ref_img.setMinimumWidth(0)
        self.lbl_ai_ref_img.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.btn_ai_ref_clear = QPushButton("×")
        self.btn_ai_ref_clear.setProperty("spatial_close", "true")
        self.btn_ai_ref_clear.setToolTip("Remove attached Reference Figure")
        self.btn_ai_ref_clear.setFixedSize(20, 20)
        self.btn_ai_ref_clear.clicked.connect(self._clear_ai_ref_image)
        ref_lay.addWidget(self.lbl_ai_ref_img, 1)
        ref_lay.addWidget(self.btn_ai_ref_clear)
        self.ai_ref_img_frame.hide()
        foot_lay.addWidget(self.ai_ref_img_frame)

        in_row = QHBoxLayout()
        in_row.setSpacing(4)
        self.entry_ai_prompt = _PromptHistoryLineEdit()
        self.entry_ai_prompt.setMinimumWidth(0)
        self.entry_ai_prompt.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.entry_ai_prompt.setPlaceholderText("Ask or type / ...")
        self.entry_ai_prompt.setToolTip("Type / to browse features, Ctrl+V to paste a reference figure, Enter to send, Shift+Enter for newline")
        self.entry_ai_prompt.returnPressed.connect(self._on_ai_send_clicked)
        self.entry_ai_prompt.image_pasted.connect(self._on_ai_ref_image_pasted)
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
        self.btn_ai_send.setProperty("compact", "true")
        self.btn_ai_send.clicked.connect(self._on_ai_send_clicked)
        self.btn_ai_stop = QPushButton("Stop")
        self.btn_ai_stop.setProperty("compact", "true")
        self.btn_ai_stop.setToolTip("Cancel active Studio Agent request")
        self.btn_ai_stop.clicked.connect(self._on_ai_stop_clicked)
        self.btn_ai_stop.hide()
        in_row.addWidget(self.entry_ai_prompt, 1)
        in_row.addWidget(self.btn_ai_send, 0, Qt.AlignmentFlag.AlignBottom)
        in_row.addWidget(self.btn_ai_stop, 0, Qt.AlignmentFlag.AlignBottom)
        foot_lay.addLayout(in_row)

        ai_act_row = QHBoxLayout()
        ai_act_row.setSpacing(4)
        self.btn_ai_retry_alt = QPushButton("Retry with Alt")
        self.btn_ai_retry_alt.setProperty("compact", "true")
        self.btn_ai_retry_alt.setToolTip("Switch to the recommended alternative model and re-send the failed prompt")
        self.btn_ai_retry_alt.clicked.connect(self._on_ai_retry_alt_clicked)
        self.btn_ai_retry_alt.hide()
        self.btn_ai_keep_turn = QPushButton("Keep ✓")
        self.btn_ai_keep_turn.setProperty("compact", "true")
        self.btn_ai_keep_turn.setToolTip("Mark this AI result as preferred so ATMOS learns your visual taste")
        self.btn_ai_keep_turn.clicked.connect(self._on_ai_keep_turn_clicked)
        self.btn_ai_keep_turn.hide()
        self.btn_ai_undo_turn = QPushButton("Undo Turn")
        self.btn_ai_undo_turn.setProperty("compact", "true")
        self.btn_ai_undo_turn.setToolTip("Undo the changes applied by the last Studio Agent turn")
        self.btn_ai_undo_turn.clicked.connect(self._on_ai_undo_turn_clicked)
        self.btn_ai_undo_turn.hide()
        ai_act_row.addWidget(self.btn_ai_retry_alt)
        ai_act_row.addWidget(self.btn_ai_keep_turn)
        ai_act_row.addWidget(self.btn_ai_undo_turn)
        self.lbl_ai_token_budget = QLabel("")
        self.lbl_ai_token_budget.setObjectName("MutedLabel")
        self.lbl_ai_token_budget.setMinimumWidth(0)
        self.lbl_ai_token_budget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_ai_token_budget.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_ai_token_budget.setToolTip("Estimated prompt size of the last Agent request")
        self.lbl_ai_token_budget.hide()
        ai_act_row.addWidget(self.lbl_ai_token_budget, 1)
        foot_lay.addLayout(ai_act_row)
        lay.addWidget(chat_card, 1)

        self._refresh_ai_providers()
        self.ai_scroll = self._wrap_scroll(inner)
        return self.ai_scroll

    def _on_atom_coord_mode_changed(self, mode: str) -> None:
        if not hasattr(self, "atom_list"):
            return
        norm = self.atom_list.set_coord_mode(mode)
        if norm == "fractional" and not self.atom_list.has_fractional() and self._structure_cache is not None:
            self._flash_status("No periodic unit cell — fractional coordinates unavailable", 2600)

    def _on_main_tab_changed(self, idx: int) -> None:
        self._sync_top_nav_pills()
        self._sync_bottom_pills()
        self._animate_tab_fade_in(idx)
        if self.is_module_visible("coordinates") and self._structure_cache is not None:
            self._refresh_atom_list()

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
        self.lbl_dev_presets.setObjectName("MutedLabel")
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

    def set_examples_tab_visible(self, visible: bool) -> None:
        """Retained no-op compatibility hook (Examples now live in DocumentPillButton & Welcome)."""
        self._show_examples_tab = False
        if self._examples_tab_idx >= 0 and self._examples_tab_idx < self.tabs.count():
            self.tabs.setTabVisible(self._examples_tab_idx, False)
        self._sync_top_nav_pills()
        self._sync_bottom_pills()

    def switch_tab(self, name: Any) -> None:
        """Open View, a Layer tab (``layer_1``..``layer_6``), or mount & reveal a fine-grained tool.

        Agent aliases (``agent``, ``ai``) open the independent floating Studio Agent window without changing
        the active inspector tab.
        """
        if isinstance(name, int) and not isinstance(name, bool):
            if not self._inspector_open:
                self.toggle_inspector(True)
            if 0 <= name < self.tabs.count():
                self.tabs.setCurrentIndex(name)
            self._sync_top_nav_pills()
            self._sync_bottom_pills()
            return
        raw = str(name or "").strip().lower()
        if TAB_KEY_ALIASES.get(raw, raw) == AGENT_PANEL_KEY:
            self.toggle_agent_panel(True)
            return
        if raw in ("view", "scene", "display"):
            if not self._inspector_open:
                self.toggle_inspector(True)
            self.tabs.setCurrentIndex(LAYER_VIEW_ID)
            self._sync_top_nav_pills()
            self._sync_bottom_pills()
            return
        ws = self._layer_workspace
        l_by_id = ws.index_of_layer_id(raw)
        if l_by_id is not None:
            if not self._inspector_open:
                self.toggle_inspector(True)
            self.tabs.setCurrentIndex(TOP_BAR_LAYER_IDS[l_by_id])
            self._sync_top_nav_pills()
            self._sync_bottom_pills()
            return
        self.reveal_module(raw)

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
            {"id": "cam_a", "label": "Camera Preset: Along a", "category": "Camera", "shortcut": "", "keywords": "align a axis lattice", "callback": lambda: self._pick_view_preset("a")},
            {"id": "cam_b", "label": "Camera Preset: Along b", "category": "Camera", "shortcut": "", "keywords": "align b axis lattice", "callback": lambda: self._pick_view_preset("b")},
            {"id": "cam_c", "label": "Camera Preset: Top (c)", "category": "Camera", "shortcut": "", "keywords": "top c axis", "callback": lambda: self._pick_view_preset("c")},
            {"id": "cam_a_star", "label": "Camera Preset: Along a* (reciprocal)", "category": "Camera", "shortcut": "", "keywords": "astar a* reciprocal bc plane normal crystallographic", "callback": lambda: self._pick_view_preset("a*")},
            {"id": "cam_b_star", "label": "Camera Preset: Along b* (reciprocal)", "category": "Camera", "shortcut": "", "keywords": "bstar b* reciprocal ac plane normal crystallographic", "callback": lambda: self._pick_view_preset("b*")},
            {"id": "cam_c_star", "label": "Camera Preset: Along c* (reciprocal)", "category": "Camera", "shortcut": "", "keywords": "cstar c* reciprocal ab plane normal surface slab crystallographic", "callback": lambda: self._pick_view_preset("c*")},
            {"id": "cam_align_axis", "label": "Align Camera to [uvw] / ⊥(hkl)...", "category": "Camera", "shortcut": "", "keywords": "zone axis direction miller plane normal hkl uvw crystallographic orient", "callback": lambda: self._show_align_popover(None)},
            {"id": "symmetry_panel", "label": "Show Symmetry & Wyckoff Sites", "category": "Structure", "shortcut": "", "keywords": "space group spglib wyckoff point group crystal system", "callback": lambda: self._reveal_crystallography_section("symmetry")},
            {"id": "lattice_planes_panel", "label": "Add Lattice Planes (hkl)...", "category": "Structure", "shortcut": "", "keywords": "miller plane hkl d-spacing crystal", "callback": lambda: self._reveal_crystallography_section("planes")},
            {"id": "polyhedra_inspector", "label": "Polyhedra Distortion Inspector", "category": "Analyze", "shortcut": "", "keywords": "coordination octahedra distortion index quadratic elongation bond angle variance volume econ", "callback": lambda: self._reveal_analysis_section("polyhedra")},
            {"id": "volumetric_slice", "label": "Volumetric 2D Slice (axis / hkl)", "category": "Analyze", "shortcut": "", "keywords": "cube chgcar elfcar charge density slice heatmap contour plane", "callback": lambda: self._reveal_analysis_section("volumetric", "slice")},
            {"id": "work_function", "label": "Planar Average & Work Function (LOCPOT)", "category": "Analyze", "shortcut": "", "keywords": "locpot planar macroscopic average vacuum level fermi work function phi slab", "callback": lambda: self._reveal_analysis_section("volumetric", "planar")},
            {"id": "grid_arithmetic", "label": "Grid Arithmetic (A − B − C)...", "category": "Analyze", "shortcut": "", "keywords": "charge density difference delta rho subtract combine cube chgcar isosurface", "callback": self.open_grid_arithmetic_dialog},
            {"id": "save_project", "label": "Save Project (.atmos.json)", "category": "File", "shortcut": "Ctrl+S", "keywords": "save project manifest atmos json pipeline probes reproducible headless", "callback": self.save_project},
            {"id": "save_project_as", "label": "Save Project As...", "category": "File", "shortcut": "Ctrl+Shift+S", "keywords": "save as project manifest atmos json copy", "callback": self.save_project_as},
            {"id": "export_structure", "label": "Export Structure (POSCAR / CIF / EXTXYZ / XYZ / LAMMPS)...", "category": "File", "shortcut": "Ctrl+Shift+E", "keywords": "save write export poscar vasp cif extxyz xyz lammps data frame", "callback": self._on_export_structure},
            {"id": "toggle_data_drawer", "label": "Toggle Data Drawer (Atoms / Probes)", "category": "View", "shortcut": "Ctrl+J", "keywords": "table spreadsheet atoms probes measurements distance angle filter csv", "callback": self.toggle_data_drawer},
            {"id": "save_bm1", "label": "Save Camera Bookmark 1", "category": "Bookmark", "shortcut": "Shift+1", "keywords": "camera save slot 1", "callback": lambda: self.save_camera_bookmark(1)},
            {"id": "recall_bm1", "label": "Recall Camera Bookmark 1", "category": "Bookmark", "shortcut": "1", "keywords": "camera recall slot 1", "callback": lambda: self.recall_camera_bookmark(1)},
            {"id": "save_bm2", "label": "Save Camera Bookmark 2", "category": "Bookmark", "shortcut": "Shift+2", "keywords": "camera save slot 2", "callback": lambda: self.save_camera_bookmark(2)},
            {"id": "recall_bm2", "label": "Recall Camera Bookmark 2", "category": "Bookmark", "shortcut": "2", "keywords": "camera recall slot 2", "callback": lambda: self.recall_camera_bookmark(2)},
            {"id": "save_bm3", "label": "Save Camera Bookmark 3", "category": "Bookmark", "shortcut": "Shift+3", "keywords": "camera save slot 3", "callback": lambda: self.save_camera_bookmark(3)},
            {"id": "recall_bm3", "label": "Recall Camera Bookmark 3", "category": "Bookmark", "shortcut": "3", "keywords": "camera recall slot 3", "callback": lambda: self.recall_camera_bookmark(3)},
            {"id": "render_png", "label": "Render High-Res Cycles PNG", "category": "Render", "shortcut": "Ctrl+R", "keywords": "export png blender", "callback": self._on_render},
            {"id": "copy_image", "label": "Copy Viewport Image", "category": "Render", "shortcut": "Ctrl+C", "keywords": "clipboard copy png", "callback": self._on_copy_image},
            {"id": "lens_display", "label": "Inspector: View (Display & Boundary)", "category": "View", "shortcut": "", "keywords": "view scene display representation overlays finish boundary select", "callback": lambda: self.switch_tab("view")},
            {"id": "lens_pipeline", "label": "Inspector: Layer Stack & Modifiers", "category": "View", "shortcut": "", "keywords": "layer pipeline stack edits modifiers compute select slice", "callback": lambda: self.reveal_module("pipeline")},
            {"id": "lens_structure", "label": "Inspector: Build & Structure Tools", "category": "View", "shortcut": "", "keywords": "build structure fragments pack relax scan supercell slab coordinates export", "callback": lambda: self.reveal_module("structure")},
            {"id": "lens_analyze", "label": "Inspector: Crystallography & Analysis", "category": "View", "shortcut": "", "keywords": "analyze crystallography symmetry planes polyhedra volumetric rdf msd neb", "callback": lambda: self.reveal_module("analyze")},
            {"id": "lens_studio", "label": "Inspector: Render & Export (Cycles)", "category": "View", "shortcut": "", "keywords": "lighting key light fog bokeh camera render export studio", "callback": lambda: self.reveal_module("studio_render", section=getattr(self, "sec_render_export", None))},
            {"id": "toggle_agent_panel", "label": "Toggle Studio Agent Panel", "category": "Agent", "shortcut": "Ctrl+L", "keywords": "ai assistant chat agent panel", "callback": lambda: self.toggle_agent_panel()},
            {"id": "guide_me", "label": "Studio Agent: Guide Me (Proposal Cards)", "category": "Agent", "shortcut": "", "keywords": "ai grill me guide propose", "callback": lambda: (self.toggle_agent_panel(True), self._start_guided_grill_me())},
            {"id": "research_profile", "label": "Research Profile & Standing Instructions...", "category": "Agent", "shortcut": "", "keywords": "profile memory journal preferences", "callback": self._show_research_profile_dialog},
            {"id": "agent_log", "label": "Studio Agent Log (View / Open Folder)...", "category": "Agent", "shortcut": "", "keywords": "agent log history debug jsonl", "callback": self._show_agent_log_dialog},
            {"id": "undo", "label": "Undo", "category": "Edit", "shortcut": "Ctrl+Z", "keywords": "history revert", "callback": self.undo},
            {"id": "redo", "label": "Redo", "category": "Edit", "shortcut": "Ctrl+Y", "keywords": "history forward", "callback": self.redo},
            {"id": "reset_scene", "label": "Reset Scene to Defaults", "category": "Edit", "shortcut": "Ctrl+Shift+R", "keywords": "reset clear defaults factory finish boundary pipeline overrides selection display", "callback": self.reset_scene},
        ]
        for spec in TOOL_CATALOG:
            entries.append(
                {
                    "id": f"tool_{spec.key}",
                    "label": f"Tool: {spec.title} ({spec.category})",
                    "category": spec.category,
                    "shortcut": "",
                    "keywords": f"tool layer modifier {spec.key} {spec.summary.lower()}",
                    "callback": lambda k=spec.key: self.reveal_module(k),
                }
            )
        if hasattr(self, "_compare_palette_entries"):
            entries.extend(self._compare_palette_entries())
        if hasattr(self, "_mol_builder_palette_entries"):
            entries.extend(self._mol_builder_palette_entries())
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
            "  • Right-Drag / Middle-Drag: Pan view (Shift+Left-Drag pans in Measure tool)\n"
            "  • Scroll Wheel: Zoom in / out\n"
            "  • Select tool: Click atom = select · Shift+Click = add · Ctrl+Click = toggle\n"
            "    Double-Click atom = bonded fragment · Shift+Drag = box select · Click empty = clear\n"
            "  • Measure tool: Click up to 4 atoms (position → distance → angle → dihedral)\n\n"
            "Keyboard Shortcuts:\n"
            "  • V / M: Select / Measure tool\n"
            "  • F: Focus camera on selection (fit all if nothing selected)\n"
            "  • Ctrl+A / Ctrl+I: Select all / Invert selection\n"
            "  • Arrow Keys / Shift+Arrow: Orbit 5° / Pan camera\n"
            "  • Ctrl+O: Open structure file or .atmos.json project\n"
            "  • Ctrl+S / Ctrl+Shift+S: Save project / Save project as (.atmos.json)\n"
            "  • Ctrl+Shift+E: Export structure (POSCAR / CIF / EXTXYZ / XYZ / LAMMPS data)\n"
            "  • Ctrl+Shift+R: Reset scene & display to defaults (one undo step)\n"
            "  • Ctrl+K / Ctrl+Shift+P: Command Palette\n"
            "  • Ctrl+J: Toggle data drawer (Atoms table / live Probes)\n"
            "  • Ctrl+L: Show / hide the Studio Agent panel (keeps the current lens and tool)\n"
            "  • Ctrl+\\ or Tab: Show / hide the inspector\n"
            "  • Ctrl+R: Render High-Res PNG\n"
            "  • Ctrl+Z / Ctrl+Y: Undo / Redo\n"
            "  • Ctrl+C: Copy current image to clipboard (TSV rows when a data drawer table has focus)\n"
            "  • R: Fit & reset camera\n"
            "  • Esc: Clear selection / measurement\n"
            "  • F1 or ?: Show this shortcuts dialog"
        )
        _win_attr("QMessageBox", QMessageBox).information(self, "Keyboard & Mouse Shortcuts", msg)

    def _build_export_structure_dialog(self) -> ExportStructureDialog:
        """Build (without executing) the ``Ctrl+Shift+E`` Export Structure dialog for the loaded structure."""
        return ExportStructureDialog(self, self._export_structure_context(), self)

    def _on_export_structure(self) -> None:
        if self._structure_cache is None:
            self._flash_status("Load a structure first to export it", 2600)
            return
        dlg = self._build_export_structure_dialog()
        self._export_dialog = dlg
        dlg.exec()

    def _build_settings_dialog(self) -> tuple[QDialog, Any, Any]:
        """Build the Settings dialog and return ``(dialog, collect_fn, reset_fn)``."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Studio Settings")
        dlg.setMinimumSize(420, 300)
        dlg.setSizeGripEnabled(True)
        screen = self.screen() or _win_attr("QApplication", QApplication).primaryScreen()
        avail_h = int(screen.availableGeometry().height()) if screen is not None else 768
        init_h = min(620, max(360, int(avail_h * 0.82)))
        dlg.resize(480, init_h)
        root = QVBoxLayout(dlg)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        scroll = QScrollArea(dlg)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(0, 0, 4, 0)
        body_lay.setSpacing(10)

        # Card 1: Interface
        ui_card = QFrame()
        ui_card.setObjectName("CardGroup")
        ul = QVBoxLayout(ui_card)
        ul.setContentsMargins(10, 10, 10, 10)
        ul.setSpacing(6)
        hdr_ui = QLabel("Interface")
        hdr_ui.setObjectName("SectionHeader")
        ul.addWidget(hdr_ui)

        ui_grid = QGridLayout()
        ui_grid.setHorizontalSpacing(10)
        ui_grid.setVerticalSpacing(6)
        lbl_ui_sc = QLabel("UI Scale")
        lbl_ui_sc.setObjectName("MutedLabel")
        cb_ui_scale = StyledComboBox()
        cb_ui_scale.addItem("Compact (90%)", 0.90)
        cb_ui_scale.addItem("Standard (100%)", 1.00)
        cb_ui_scale.addItem("Large (115%)", 1.15)
        cb_ui_scale.setToolTip("Scale interface typography, buttons, and viewport HUD (Ctrl++ / Ctrl+- / Ctrl+0)")
        ui_grid.addWidget(lbl_ui_sc, 0, 0)
        ui_grid.addWidget(cb_ui_scale, 0, 1)

        lbl_vp_q = QLabel("Viewport Quality")
        lbl_vp_q.setObjectName("MutedLabel")
        cb_vp_quality = StyledComboBox()
        cb_vp_quality.addItem("Low (Laptop)", "Low")
        cb_vp_quality.addItem("Medium (Standard)", "Medium")
        cb_vp_quality.addItem("High (Studio)", "High")
        cb_vp_quality.setToolTip(
            "OpenGL viewport & Cycles Auto Preview quality (keeps crisp preview resolution while scaling light sampling, ray bounces, mesh detail & Bokeh DOF; does not affect final Render export)"
        )
        ui_grid.addWidget(lbl_vp_q, 1, 0)
        ui_grid.addWidget(cb_vp_quality, 1, 1)

        lbl_bl_set = QLabel("Blender Path")
        lbl_bl_set.setObjectName("MutedLabel")
        bl_row = QHBoxLayout()
        bl_row.setContentsMargins(0, 0, 0, 0)
        bl_row.setSpacing(4)
        ed_blender = QLineEdit(self.entry_blender.text().strip() if hasattr(self, "entry_blender") else "")
        ed_blender.setPlaceholderText("Auto-detect")
        ed_blender.setToolTip("Path to Blender executable used for Cycles preview and publication renders")
        btn_bl_pick = QPushButton("...")
        btn_bl_pick.setProperty("iconbtn", "true")
        btn_bl_pick.setFixedSize(32, 32)
        def _pick_settings_blender() -> None:
            path, _ = _win_attr("QFileDialog", QFileDialog).getOpenFileName(
                dlg, "Select Blender Executable", ed_blender.text().strip(), "Executable (*.exe *);;All files (*.*)"
            )
            if path:
                ed_blender.setText(path)
        btn_bl_pick.clicked.connect(_pick_settings_blender)
        bl_row.addWidget(ed_blender, 1)
        bl_row.addWidget(btn_bl_pick)
        ui_grid.addWidget(lbl_bl_set, 2, 0)
        ui_grid.addLayout(bl_row, 2, 1)
        ui_grid.setColumnStretch(1, 1)
        ul.addLayout(ui_grid)

        chk_show_fps_overlay = QCheckBox("Show Viewport FPS Overlay")
        chk_show_fps_overlay.setToolTip("Display live OpenGL FPS counter in the top-right corner")
        ul.addWidget(chk_show_fps_overlay)
        body_lay.addWidget(ui_card)

        # Card 2: Studio Defaults
        def_card = QFrame()
        def_card.setObjectName("CardGroup")
        dl = QVBoxLayout(def_card)
        dl.setContentsMargins(10, 10, 10, 10)
        dl.setSpacing(8)
        hdr_def = QLabel("Studio Defaults")
        hdr_def.setObjectName("SectionHeader")
        dl.addWidget(hdr_def)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        def _make_combo(items: list[str]) -> QComboBox:
            cb = StyledComboBox()
            cb.addItems(items)
            cb.setMaxVisibleItems(8)
            return cb

        cb_backdrop = _make_combo(["Dark", "White", "Transparent"])
        cb_save_bg = _make_combo(["Transparent", "Dark", "White"])
        cb_atom_style = StyledComboBox()
        cb_atom_style.setMaxVisibleItems(8)
        for a_key, a_lbl in (
            ("Van der Waals", "Space-Filling"),
            ("Ball and Stick", "Ball & Stick"),
        ):
            cb_atom_style.addItem(a_lbl, a_key)
        cb_texture = _make_combo([])
        add_finish_combo_items(cb_texture)
        cb_palette = StyledComboBox()
        cb_palette.setMaxVisibleItems(8)
        for p_key, p_lbl in (
            ("jmol", "Jmol (Standard CPK · ASE)"),
            ("okabe_ito", "Okabe-Ito (Colorblind-safe)"),
            ("tol_muted", "Tol Muted (Academic Muted)"),
        ):
            cb_palette.addItem(p_lbl, p_key)
        cb_palette.setToolTip("Default element color palette applied when no companion .style.json overrides colors")
        cb_res = _make_combo(list(JOURNAL_PRESETS.keys()))
        sp_samples = StyledSpinBox()
        sp_samples.setRange(1, 512)
        sp_samples.setSingleStep(16)
        cb_traj_bond_mode = _make_combo(["Auto", "Dynamic", "Fixed"])

        rows_spec = (
            ("Viewport Background", cb_backdrop),
            ("Save PNG Background", cb_save_bg),
            ("Atom Style", cb_atom_style),
            ("Material Texture", cb_texture),
            ("Color Palette", cb_palette),
            ("Default Resolution", cb_res),
            ("Cycles Samples", sp_samples),
            ("Trajectory Bonding", cb_traj_bond_mode),
        )
        for r_idx, (lbl_txt, w_ctrl) in enumerate(rows_spec):
            lbl = QLabel(lbl_txt)
            lbl.setObjectName("MutedLabel")
            grid.addWidget(lbl, r_idx, 0)
            grid.addWidget(w_ctrl, r_idx, 1)
        grid.setColumnStretch(1, 1)
        dl.addLayout(grid)

        # Live interactive palette swatch preview right inside Settings
        dlg_palette_picker = PaletteSwatchPicker(def_card)
        dlg_palette_picker.set_ui_scale(getattr(self, "_ui_scale", 1.0))
        if hasattr(self, "combo_palette") and getattr(self.combo_palette, "_symbols", None):
            dlg_palette_picker.set_structure_symbols(list(self.combo_palette._symbols))

        def _sync_cb_to_swatch(_idx: int = -1) -> None:
            pk = str(cb_palette.currentData() or "jmol")
            dlg_palette_picker.blockSignals(True)
            dlg_palette_picker.setCurrentText(pk)
            dlg_palette_picker.blockSignals(False)

        def _sync_swatch_to_cb(pk: str) -> None:
            idx_p = cb_palette.findData(str(pk or "jmol").strip().lower())
            if idx_p >= 0:
                cb_palette.blockSignals(True)
                cb_palette.setCurrentIndex(idx_p)
                cb_palette.blockSignals(False)

        cb_palette.currentIndexChanged.connect(_sync_cb_to_swatch)
        dlg_palette_picker.currentTextChanged.connect(_sync_swatch_to_cb)
        dl.addWidget(dlg_palette_picker)

        chk_cell = QCheckBox("Crystal Lattice")
        chk_axes = QCheckBox("Ref Axes")
        chk_scale = QCheckBox("Scale Bar (Å)")
        chk_legend = QCheckBox("Legend")
        chk_auto_prev = QCheckBox("Auto Blender Preview on Drop")
        chk_sel_out = QCheckBox("Selection Outline")
        chk_adaptive_lod = QCheckBox("Adaptive Drag LOD")
        chk_adaptive_lod.setToolTip(
            "Temporarily hide bond cylinders during mouse drag for >20,000 atoms & >50,000 bonds"
        )
        chk_grid = QGridLayout()
        chk_grid.setHorizontalSpacing(12)
        chk_grid.setVerticalSpacing(4)
        for c_idx, w_chk in enumerate((chk_cell, chk_axes, chk_scale, chk_legend, chk_auto_prev, chk_sel_out, chk_adaptive_lod)):
            chk_grid.addWidget(w_chk, c_idx // 2, c_idx % 2)
        dl.addLayout(chk_grid)
        body_lay.addWidget(def_card)
        body_lay.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        def _load_into_form(src: dict[str, Any]) -> None:
            target_scale = normalize_ui_scale(src.get("ui_scale", 1.0))
            best_i = min(
                range(cb_ui_scale.count()),
                key=lambda i: abs(float(cb_ui_scale.itemData(i)) - target_scale),
            )
            cb_ui_scale.setCurrentIndex(best_i)
            vq_val = normalize_viewport_quality(src.get("viewport_quality", "Medium"))
            vq_idx = cb_vp_quality.findData(vq_val)
            cb_vp_quality.setCurrentIndex(vq_idx if vq_idx >= 0 else 1)
            chk_show_fps_overlay.setChecked(bool(src.get("show_fps_overlay", False)))
            for cb, k in (
                (cb_backdrop, "backdrop"),
                (cb_save_bg, "save_bg"),
                (cb_texture, "texture"),
                (cb_res, "resolution_preset"),
                (cb_traj_bond_mode, "traj_bond_mode"),
            ):
                val = str(src.get(k, "")).strip()
                if val and cb.findText(val) >= 0:
                    cb.setCurrentText(val)
            as_val = str(src.get("atom_style", "Van der Waals") or "Van der Waals").strip()
            as_idx = cb_atom_style.findData(as_val)
            cb_atom_style.setCurrentIndex(as_idx if as_idx >= 0 else 0)
            pal_val = str(src.get("palette", "jmol") or "jmol").strip().lower()
            pal_idx = cb_palette.findData(pal_val)
            cb_palette.setCurrentIndex(pal_idx if pal_idx >= 0 else 0)
            _sync_cb_to_swatch()
            sp_samples.setValue(max(1, min(512, int(src.get("samples", 64)))))
            chk_cell.setChecked(bool(src.get("show_cell", True)))
            chk_axes.setChecked(bool(src.get("show_axes", True)))
            chk_scale.setChecked(bool(src.get("show_scale_bar", True)))
            chk_legend.setChecked(bool(src.get("show_legend", False)))
            chk_auto_prev.setChecked(bool(src.get("auto_preview", True)))
            chk_sel_out.setChecked(bool(src.get("show_selection_outline", True)))
            chk_adaptive_lod.setChecked(bool(src.get("adaptive_drag_lod", True)))

        def _collect_from_form() -> dict[str, Any]:
            return {
                "ui_scale": float(cb_ui_scale.currentData() or 1.0),
                "viewport_quality": str(cb_vp_quality.currentData() or "Medium"),
                "show_fps_overlay": bool(chk_show_fps_overlay.isChecked()),
                "backdrop": cb_backdrop.currentText(),
                "save_bg": cb_save_bg.currentText(),
                "atom_style": str(cb_atom_style.currentData() or "Van der Waals"),
                "texture": cb_texture.currentText(),
                "palette": str(cb_palette.currentData() or "jmol"),
                "resolution_preset": cb_res.currentText(),
                "samples": int(sp_samples.value()),
                "show_cell": bool(chk_cell.isChecked()),
                "show_axes": bool(chk_axes.isChecked()),
                "show_scale_bar": bool(chk_scale.isChecked()),
                "show_legend": bool(chk_legend.isChecked()),
                "auto_preview": bool(chk_auto_prev.isChecked()),
                "show_selection_outline": bool(chk_sel_out.isChecked()),
                "adaptive_drag_lod": bool(chk_adaptive_lod.isChecked()),
                "traj_bond_mode": cb_traj_bond_mode.currentText(),
            }

        def _reset_factory() -> None:
            _load_into_form(_win_attr("FACTORY_DEFAULTS", FACTORY_DEFAULTS))

        _load_into_form(self.capture_settings_dict())

        btn_row = QHBoxLayout()
        btn_reset = QPushButton("Reset to Factory Defaults")
        btn_reset.clicked.connect(_reset_factory)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(dlg.reject)
        btn_save = QPushButton("Save && Apply")
        btn_save.setProperty("primary", "true")
        def _save_settings_and_accept() -> None:
            if hasattr(self, "entry_blender"):
                self.entry_blender.setText(ed_blender.text().strip())
            self.apply_settings_dict(_collect_from_form(), persist=True)
            dlg.accept()

        btn_save.clicked.connect(_save_settings_and_accept)
        btn_row.addWidget(btn_reset)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        root.addLayout(btn_row)
        return dlg, _collect_from_form, _reset_factory

    def _show_settings_dialog(self) -> None:
        dlg, _collect_fn, _reset_fn = self._build_settings_dialog()
        dlg.exec()

    def _build_research_profile_dialog(self, *, profile_path: Path | None = None) -> tuple[QDialog, Any, Any]:
        """Build the structured Research Profile & Preference Memory dialog (capped instructions, no JSON editing)."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Research Profile & AI Memory")
        dlg.setMinimumSize(460, 460)
        dlg.setSizeGripEnabled(True)
        dlg.resize(520, 620)
        root = QVBoxLayout(dlg)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # Always load the target global (or explicit) profile without merging project-local overrides,
        # so saving global settings never leaks project-local overrides into ~/.atmos/research_profile.json.
        cur_prof = load_research_profile(
            global_path=profile_path,
            project_dir=None,
        )
        max_topic = int(PROFILE_FIELD_MAX_CHARS.get("research_topic", 120))
        max_journal = int(PROFILE_FIELD_MAX_CHARS.get("target_journal", 80))
        max_notes = int(PROFILE_FIELD_MAX_CHARS.get("preferred_style_notes", 240))
        max_inst = int(PROFILE_FIELD_MAX_CHARS.get("custom_instructions", 300))

        intro = QLabel(
            "Configure your research domain, journal style defaults, and short standing instructions. "
            f"Instructions are strictly capped (≤ {MAX_PROFILE_PROMPT_CHARS} chars total) so AI prompts stay fast and focused."
        )
        intro.setObjectName("MutedLabel")
        intro.setWordWrap(True)
        root.addWidget(intro)

        form_card = QFrame()
        form_card.setObjectName("CardGroup")
        fl = QVBoxLayout(form_card)
        fl.setContentsMargins(10, 10, 10, 10)
        fl.setSpacing(8)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)

        lbl_topic = QLabel("Research Topic")
        lbl_topic.setObjectName("MutedLabel")
        ed_topic = QLineEdit(str(cur_prof.get("research_topic", "")))
        ed_topic.setMaxLength(max_topic)
        ed_topic.setPlaceholderText("e.g. Li-rich layered oxide cathodes / Pt(111) CO catalysis")
        lbl_topic_cnt = QLabel(f"{len(ed_topic.text())}/{max_topic}")
        lbl_topic_cnt.setObjectName("MutedLabel")
        grid.addWidget(lbl_topic, 0, 0)
        grid.addWidget(ed_topic, 0, 1)
        grid.addWidget(lbl_topic_cnt, 0, 2)

        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(4)
        for p_lbl, p_val in (
            ("Battery/Oxide", "Battery layered oxide cathodes & oxygen-redox defects"),
            ("Catalysis/Slab", "Heterogeneous catalysis on metal slabs & adsorbates"),
            ("SAC", "Single-atom catalysts (M-N4) on carbon supports"),
            ("Molecule/MOF", "Molecular complexes, H-bonded networks & MOFs"),
        ):
            pb = QPushButton(p_lbl)
            pb.setProperty("compact", "true")
            pb.clicked.connect(lambda _c=False, v=p_val: ed_topic.setText(v))
            preset_row.addWidget(pb)
        preset_row.addStretch(1)
        grid.addLayout(preset_row, 1, 1, 1, 2)

        lbl_jour = QLabel("Target Journal")
        lbl_jour.setObjectName("MutedLabel")
        cb_journal = StyledComboBox()
        cb_journal.setEditable(True)
        cb_journal.addItems(
            [
                "",
                "Nature / Nature Materials",
                "JACS / ACS Catalysis",
                "Advanced Materials / Adv. Energy Mater.",
                "JCIM / JCTC",
                "PRL / PRB",
                "Lab Meeting / Talk Slides",
            ]
        )
        cb_journal.setCurrentText(str(cur_prof.get("target_journal", "")))
        if cb_journal.lineEdit() is not None:
            cb_journal.lineEdit().setMaxLength(max_journal)
        grid.addWidget(lbl_jour, 2, 0)
        grid.addWidget(cb_journal, 2, 1, 1, 2)

        lbl_bg = QLabel("Default Backdrop")
        lbl_bg.setObjectName("MutedLabel")
        cb_backdrop = StyledComboBox()
        for b_key, b_lbl in (("Auto", "Auto"), ("White", "White (Publication)"), ("Dark", "Dark (Slides/Studio)"), ("Transparent", "Transparent")):
            cb_backdrop.addItem(b_lbl, b_key)
        b_idx = cb_backdrop.findData(str(cur_prof.get("preferred_backdrop", "Auto")))
        cb_backdrop.setCurrentIndex(b_idx if b_idx >= 0 else 0)
        grid.addWidget(lbl_bg, 3, 0)
        grid.addWidget(cb_backdrop, 3, 1, 1, 2)

        lbl_pal = QLabel("Default Palette")
        lbl_pal.setObjectName("MutedLabel")
        cb_palette = StyledComboBox()
        for p_key, p_lbl in (
            ("Auto", "Auto"),
            ("jmol", "Jmol (Standard CPK)"),
            ("okabe_ito", "Okabe-Ito (Colorblind-safe)"),
            ("tol_muted", "Tol Muted (Academic Calm)"),
        ):
            cb_palette.addItem(p_lbl, p_key)
        p_idx = cb_palette.findData(str(cur_prof.get("preferred_palette", "Auto")))
        cb_palette.setCurrentIndex(p_idx if p_idx >= 0 else 0)
        grid.addWidget(lbl_pal, 4, 0)
        grid.addWidget(cb_palette, 4, 1, 1, 2)

        lbl_lang = QLabel("Agent Language")
        lbl_lang.setObjectName("MutedLabel")
        cb_lang = StyledComboBox()
        for l_key, l_lbl in (("auto", "Auto (Match prompt)"), ("ko", "Korean (한국어)"), ("en", "English")):
            cb_lang.addItem(l_lbl, l_key)
        l_idx = cb_lang.findData(str(cur_prof.get("language", "auto")))
        cb_lang.setCurrentIndex(l_idx if l_idx >= 0 else 0)
        grid.addWidget(lbl_lang, 5, 0)
        grid.addWidget(cb_lang, 5, 1, 1, 2)
        fl.addLayout(grid)

        notes_hdr = QHBoxLayout()
        lbl_notes = QLabel("Preferred Visual Style Notes")
        lbl_notes.setObjectName("MutedLabel")
        init_notes = str(cur_prof.get("preferred_style_notes", ""))
        lbl_notes_cnt = QLabel(f"{len(init_notes)}/{max_notes}")
        lbl_notes_cnt.setObjectName("MutedLabel")
        notes_hdr.addWidget(lbl_notes)
        notes_hdr.addStretch(1)
        notes_hdr.addWidget(lbl_notes_cnt)
        fl.addLayout(notes_hdr)

        ed_notes = QPlainTextEdit(init_notes)
        ed_notes.setPlaceholderText("e.g. Clean white background, muted academic palette, translucent MnO6 polyhedra (35%), no orange+navy.")
        ed_notes.setFixedHeight(58)
        fl.addWidget(ed_notes)

        inst_hdr = QHBoxLayout()
        lbl_inst = QLabel("Standing Instructions (Remembered Every Turn)")
        lbl_inst.setObjectName("MutedLabel")
        init_inst = str(cur_prof.get("custom_instructions", ""))
        lbl_inst_cnt = QLabel(f"{len(init_inst)}/{max_inst}")
        lbl_inst_cnt.setObjectName("MutedLabel")
        inst_hdr.addWidget(lbl_inst)
        inst_hdr.addStretch(1)
        inst_hdr.addWidget(lbl_inst_cnt)
        fl.addLayout(inst_hdr)

        ed_inst = QPlainTextEdit(init_inst)
        ed_inst.setPlaceholderText("e.g. Always keep unit cell thin, focus on top-layer active sites, and suggest concise captions.")
        ed_inst.setFixedHeight(68)
        fl.addWidget(ed_inst)

        lbl_budget = QLabel("")
        lbl_budget.setObjectName("MutedLabel")
        fl.addWidget(lbl_budget)
        root.addWidget(form_card)

        learn_card = QFrame()
        learn_card.setObjectName("CardGroup")
        ll = QVBoxLayout(learn_card)
        ll.setContentsMargins(10, 8, 10, 8)
        ll.setSpacing(6)
        l_hdr_row = QHBoxLayout()
        l_hdr = QLabel("Auto-Learned Preferences (Local Only)")
        l_hdr.setObjectName("SectionHeader")
        btn_reset_learned = QPushButton("Reset Learned")
        btn_reset_learned.setProperty("compact", "true")
        l_hdr_row.addWidget(l_hdr)
        l_hdr_row.addStretch(1)
        l_hdr_row.addWidget(btn_reset_learned)
        ll.addLayout(l_hdr_row)
        learned_sum0 = summarize_learned_preferences(cur_prof).get("summary_line", "")
        lbl_learned = QLabel(learned_sum0 or "No dominant habits learned yet (learns from Guide Me, Keep ✓, and Renders).")
        lbl_learned.setObjectName("MutedLabel")
        lbl_learned.setWordWrap(True)
        ll.addWidget(lbl_learned)
        root.addWidget(learn_card)

        learned_state: dict[str, Any] = {
            "stats": copy.deepcopy(cur_prof.get("learned_stats") or {}),
        }

        def _enforce_limit(box: QPlainTextEdit, limit: int) -> None:
            txt = box.toPlainText()
            if len(txt) > limit:
                box.blockSignals(True)
                box.setPlainText(txt[:limit])
                cur = box.textCursor()
                cur.movePosition(QTextCursor.MoveOperation.End)
                box.setTextCursor(cur)
                box.blockSignals(False)

        def _collect_profile() -> dict[str, Any]:
            return normalize_research_profile(
                {
                    "research_topic": ed_topic.text(),
                    "target_journal": cb_journal.currentText(),
                    "preferred_backdrop": str(cb_backdrop.currentData() or "Auto"),
                    "preferred_palette": str(cb_palette.currentData() or "Auto"),
                    "preferred_style_notes": ed_notes.toPlainText(),
                    "language": str(cb_lang.currentData() or "auto"),
                    "custom_instructions": ed_inst.toPlainText(),
                    "learned_stats": copy.deepcopy(learned_state["stats"]),
                }
            )

        def _sync_counters() -> None:
            _enforce_limit(ed_notes, max_notes)
            _enforce_limit(ed_inst, max_inst)
            lbl_topic_cnt.setText(f"{len(ed_topic.text())}/{max_topic}")
            lbl_notes_cnt.setText(f"{len(ed_notes.toPlainText())}/{max_notes}")
            lbl_inst_cnt.setText(f"{len(ed_inst.toPlainText())}/{max_inst}")
            blk = format_profile_prompt_block(_collect_profile())
            lbl_budget.setText(f"Injected AI memory budget: {len(blk)} / {MAX_PROFILE_PROMPT_CHARS} chars")

        ed_topic.textChanged.connect(lambda _t: _sync_counters())
        cb_journal.currentTextChanged.connect(lambda _t: _sync_counters())
        cb_backdrop.currentIndexChanged.connect(lambda _i: _sync_counters())
        cb_palette.currentIndexChanged.connect(lambda _i: _sync_counters())
        cb_lang.currentIndexChanged.connect(lambda _i: _sync_counters())
        ed_notes.textChanged.connect(_sync_counters)
        ed_inst.textChanged.connect(_sync_counters)

        def _on_reset_learned() -> None:
            learned_state["stats"] = {}
            sum_after = summarize_learned_preferences(_collect_profile()).get("summary_line", "")
            lbl_learned.setText(
                sum_after or "Learned habits cleared (click Save Profile to persist, or Cancel to keep existing)."
            )
            _sync_counters()

        btn_reset_learned.clicked.connect(_on_reset_learned)
        _sync_counters()

        def _on_save() -> None:
            prof = _collect_profile()
            if profile_path is not None or getattr(self, "_prompt_missing_blender", False):
                save_research_profile(prof, target_path=profile_path)
            self._cached_research_profile = prof
            if hasattr(self, "_refresh_agent_findings"):
                self._refresh_agent_findings()
            if hasattr(self, "lbl_status"):
                self._flash_status("Saved Research Profile & AI memory", 2200)
            dlg.accept()

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(dlg.reject)
        btn_save = QPushButton("Save Profile")
        btn_save.setProperty("primary", "true")
        btn_save.clicked.connect(_on_save)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        root.addLayout(btn_row)
        return dlg, _collect_profile, _on_reset_learned

    def _show_research_profile_dialog(self) -> None:
        dlg, _collect_fn, _reset_fn = self._build_research_profile_dialog()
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
                _win_attr("QApplication", QApplication).clipboard().setText(ATMOS_BIBTEX),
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
        combo_cat = StyledComboBox()
        combo_cat.addItems(
            [
                "Bug Report",
                "AI Agent / Model Issue",
                "Rendering / Cycles Issue",
                "Feature Request",
            ]
        )
        if self._last_error_message and self.is_tab_active("agent"):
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
            return _win_attr("build_bug_report_payload", build_bug_report_payload)(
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
                _win_attr("webbrowser", webbrowser).open(_make_payload()["mailto_url"]),
                self.lbl_status.setText(f"Opened mail draft to {REPORT_EMAIL}"),
            )
        )
        btn_gmail = QPushButton("Gmail Web")
        btn_gmail.clicked.connect(
            lambda: (
                _win_attr("webbrowser", webbrowser).open(_make_payload()["gmail_url"]),
                self.lbl_status.setText(f"Opened Gmail compose to {REPORT_EMAIL}"),
            )
        )
        btn_gh = QPushButton("GitHub Issue")
        btn_gh.clicked.connect(
            lambda: (
                _win_attr("webbrowser", webbrowser).open(_make_payload()["github_issue_url"]),
                self.lbl_status.setText("Opened GitHub Issues form"),
            )
        )
        btn_copy = QPushButton("Copy Report")
        btn_copy.clicked.connect(
            lambda: (
                (lambda p: _win_attr("QApplication", QApplication).clipboard().setText(f"{p['subject']}\n\n{p['body']}"))(_make_payload()),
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
