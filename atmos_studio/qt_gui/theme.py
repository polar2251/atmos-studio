"""Borderless obsidian-slate & muted seafoam-teal theme for ATMOS Studio (PySide6)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

UI_SCALE_PRESETS: dict[str, float] = {
    "Compact": 0.90,
    "Standard": 1.00,
    "Large": 1.15,
}
UI_SCALE_STEPS: tuple[float, ...] = (0.90, 1.00, 1.15)

_applied_ui_scale: float | None = None
_applied_theme_sig: tuple[Any, ...] | None = None
_CHECKBOX_SVG_DIR: Path | None = None
_CHECKBOX_SVG_CONTENT = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">'
    '<path fill="none" stroke="#FFFFFF" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round" d="M3.2 8.4 L6.5 11.6 L12.8 4.4"/>'
    "</svg>"
)


def _ensure_checkbox_svg_search_path() -> None:
    """Register ``atmos_ui:check.svg`` once so ``QCheckBox::indicator:checked`` renders a crisp checkmark."""
    global _CHECKBOX_SVG_DIR
    try:
        from PySide6.QtCore import QDir
    except ImportError:
        return
    candidates = (
        Path(tempfile.gettempdir()) / "atmos_studio_ui_assets",
        Path.home() / ".atmos" / "cache" / "ui_assets",
    )
    if _CHECKBOX_SVG_DIR is not None and (_CHECKBOX_SVG_DIR / "check.svg").is_file():
        return
    for d in candidates:
        try:
            d.mkdir(parents=True, exist_ok=True)
            svg_p = d / "check.svg"
            if not svg_p.is_file() or svg_p.read_text(encoding="utf-8") != _CHECKBOX_SVG_CONTENT:
                svg_p.write_text(_CHECKBOX_SVG_CONTENT, encoding="utf-8")
            QDir.addSearchPath("atmos_ui", str(d))
            _CHECKBOX_SVG_DIR = d
            return
        except OSError:
            continue


def apply_tabular_nums(font_or_widget: Any) -> Any:
    """Enable OpenType tabular numerals (``tnum``) on a ``QFont`` or ``QWidget`` without changing family."""
    try:
        from PySide6.QtGui import QFont
    except ImportError:
        return font_or_widget
    is_font = isinstance(font_or_widget, QFont)
    f = QFont(font_or_widget) if is_font else QFont(font_or_widget.font())
    if hasattr(f, "setFeature") and hasattr(QFont, "Tag"):
        try:
            f.setFeature(QFont.Tag("tnum"), 1)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            pass
    if is_font:
        return f
    font_or_widget.setFont(f)
    return font_or_widget


def normalize_ui_scale(scale: Any) -> float:
    """Clamp and normalize ``scale`` into the supported studio range ``[0.85, 1.25]``."""
    if isinstance(scale, bool):
        return 1.0
    try:
        val = float(scale)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    if not math.isfinite(val):
        return 1.0
    return round(max(0.85, min(1.25, val)), 2)


def get_scale_tokens(ui_scale: float = 1.0) -> dict[str, Any]:
    """Return pixel-sized typography, spacing, radius, and height tokens for ``ui_scale``."""
    s = normalize_ui_scale(ui_scale)

    def _px(base: float, min_val: int = 1) -> int:
        return max(min_val, int(round(base * s)))

    def _px_f(base: float, min_val: float = 1.0) -> str:
        val = max(min_val, round(base * s, 1))
        return f"{val:g}"

    return {
        "scale": s,
        "font_brand": _px(20.0, 15),
        "font_title_lg": _px(42.0, 30),
        "font_section": _px(14.0, 11),
        "font_body": _px(14.0, 11),
        "font_primary": _px_f(14.5, 11.5),
        "font_control": _px_f(13.5, 10.5),
        "font_muted": _px(13.0, 10),
        "font_badge": _px(12.0, 10),
        "font_micro": _px(11.0, 10),
        "font_mono": '"Cascadia Mono", "Consolas", "SF Mono", "DejaVu Sans Mono", monospace',
        "r_xs": _px(4.0, 3),
        "r_sm": _px(7.0, 5),
        "r_md": _px(9.0, 6),
        "r_lg": _px(10.0, 7),
        "r_pill": _px(22.0, 16),
        "input_min_h": _px(24.0, 18),
        "doc_min_h": _px(20.0, 16),
        "pad_v": _px(6.0, 4),
        "pad_h": _px(11.0, 8),
        "btn_pad_h": _px(13.0, 9),
        "top_btn_pad_v": _px(5.0, 4),
        "top_btn_pad_h": _px(9.0, 7),
        "primary_pad_h": _px(12.0, 10),
        "tab_pad_v": _px(5.0, 3),
        "tab_pad_h": _px(9.0, 6),
        "menu_item_h": _px(28.0, 22),
        "menu_pad_v": _px(7.0, 5),
        "menu_pad_h": _px(16.0, 11),
        "chk_ind": _px(15.0, 12),
        "slider_handle": _px(13.0, 10),
        "slider_margin": _px(5.0, 3),
        "combo_drop_w": _px(22.0, 16),
        "spin_btn_w": _px(20.0, 16),
    }


PALETTE = {
    # Dark slate elevation ladder with crisp non-neon figure-ground contrast
    "bg": "#0E1216",
    "panel": "#141A21",
    "card": "#1A222B",
    "well": "#11161C",
    "surface": "#273341",
    "surface_hover": "#334354",
    "surface_pressed": "#3E5064",
    "border": "#48586B",
    "border_subtle": "#364555",
    "border_strong": "#62778F",
    "border_accent": "#5A84A6",
    "hairline": "rgba(255, 255, 255, 0.08)",
    "hairline_strong": "rgba(255, 255, 255, 0.14)",
    "accent": "#2E676B",
    "accent_hover": "#37797E",
    "accent_pressed": "#255558",
    "accent_text": "#8FB9D8",
    "accent_soft": "rgba(77, 118, 150, 0.28)",
    "accent_ring": "#7CA6C8",
    "hover_ring": "#6489A8",
    "hover_band": "rgba(110, 148, 180, 0.22)",
    "hover_band_strong": "rgba(110, 148, 180, 0.34)",
    "text": "#F2F6FA",
    "text_muted": "#C2CDD8",
    "text_disabled": "#808E9C",
    "info": "#7FAFD4",
    "danger": "#D9645C",
    "danger_hover": "#C55048",
    "danger_soft": "rgba(217, 100, 92, 0.16)",
}

def build_dark_stylesheet(ui_scale: float = 1.0) -> str:
    """Build the obsidian-slate studio QSS stylesheet parameterized by ``ui_scale``."""
    _ensure_checkbox_svg_search_path()
    t = get_scale_tokens(ui_scale)
    s = t["scale"]
    pad_sm = max(2, int(round(4 * s)))
    pad_xs = max(2, int(round(3 * s)))
    btn_pad_v = t["pad_v"]
    btn_pad_h = t["btn_pad_h"]
    top_btn_v = max(4, int(round(6 * min(1.08, s))))
    top_btn_h = max(7, int(round(9 * min(1.00, s))))
    primary_h = max(10, int(round(12 * min(1.00, s))))
    scroll_w = max(5, int(round(7 * s)))
    scroll_min = max(20, int(round(28 * s)))
    spin_btn_w = t["spin_btn_w"]
    spin_compact_btn_w = max(13, int(round(14 * s)))
    spin_inner_r = max(4, t["r_md"] - 2)
    return f"""
QMainWindow, QDialog {{
    background-color: {PALETTE["bg"]};
    color: {PALETTE["text"]};
    font-family: "Segoe UI", "SF Pro Display", "SF Pro Text", "Inter", sans-serif;
    font-size: {t["font_body"]}px;
}}

QWidget {{
    color: {PALETTE["text"]};
    font-family: "Segoe UI", "SF Pro Display", "SF Pro Text", "Inter", sans-serif;
    font-size: {t["font_body"]}px;
}}

QWidget:disabled {{
    color: {PALETTE["text_disabled"]};
}}

QFrame#TopBar {{
    background-color: {PALETTE["panel"]};
    border: none;
    border-bottom: 1px solid {PALETTE["hairline"]};
}}

QFrame#SidebarPanel {{
    background-color: {PALETTE["panel"]};
    border: none;
    border-left: 1px solid {PALETTE["hairline"]};
}}

QFrame#ToolbarFrame {{
    background-color: {PALETTE["panel"]};
    border: none;
    border-top: 1px solid {PALETTE["hairline"]};
}}

QFrame#ContextStrip {{
    background-color: {PALETTE["card"]};
    border: none;
    border-top: 1px solid {PALETTE["hairline"]};
}}

QFrame#FloatingPill {{
    background-color: rgba(20, 26, 34, 232);
    border: 1px solid {PALETTE["border"]};
    border-radius: {t["r_lg"]}px;
}}

QFrame#FloatingPill QPushButton[ghost="true"] {{
    background-color: transparent;
    color: #D4DEE8;
    border: 1px solid transparent;
    border-radius: {t["r_md"]}px;
    padding: {btn_pad_v}px {t["pad_h"]}px;
    font-size: {t["font_control"]}px;
    font-weight: 500;
}}

QFrame#FloatingPill QPushButton[ghost="true"]:hover {{
    background-color: {PALETTE["hover_band"]};
    border: 1px solid {PALETTE["hover_ring"]};
    color: #FFFFFF;
}}

QFrame#FloatingPill QPushButton[ghost="true"]:checked {{
    background-color: {PALETTE["accent_soft"]};
    border: 1px solid {PALETTE["border_accent"]};
    color: #EAF2F9;
    font-weight: 600;
}}

QFrame#FloatingPill QPushButton[ghost="true"]:checked:hover {{
    background-color: {PALETTE["hover_band_strong"]};
    border: 1px solid {PALETTE["accent_ring"]};
    color: #FFFFFF;
}}

QFrame#FloatingPill QPushButton[tonal="true"] {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: {t["r_md"]}px;
    padding: {btn_pad_v}px {max(10, int(round(14 * s)))}px;
    font-size: {t["font_muted"]}px;
    font-weight: 500;
}}

QFrame#FloatingPill QPushButton[tonal="true"]:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["hover_ring"]};
    color: #F4F9F9;
}}

QFrame#FloatingPill QPushButton[primary="true"] {{
    background-color: {PALETTE["accent"]};
    color: #F4F9F9;
    border: none;
    border-radius: {t["r_md"]}px;
    padding: {btn_pad_v}px {max(11, int(round(15 * s)))}px;
    font-size: {t["font_control"]}px;
    font-weight: 600;
}}

QFrame#FloatingPill QPushButton[primary="true"]:hover {{
    background-color: {PALETTE["accent_hover"]};
}}

QFrame#StatusToast {{
    background-color: rgba(20, 26, 32, 232);
    border: 1px solid #26313C;
    border-radius: {t["r_lg"]}px;
}}

QFrame#AtomContextPopover {{
    background-color: rgba(16, 22, 29, 216);
    border: 1px solid #2F3C49;
    border-radius: {t["r_lg"]}px;
}}

QFrame#AtomContextPopover QPushButton[popover_act="true"] {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
    border: 1px solid #313E4A;
    border-radius: {t["r_sm"]}px;
    padding: {max(3, int(round(4 * s)))}px {max(6, int(round(8 * s)))}px;
    font-size: {t["font_badge"]}px;
    font-weight: 500;
}}

QFrame#AtomContextPopover QPushButton[popover_act="true"]:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["hover_ring"]};
    color: #F4F9F9;
}}

QFrame#AtomContextPopover QPushButton[popover_act="true"]:checked {{
    background-color: {PALETTE["accent_soft"]};
    border: 1px solid {PALETTE["accent_ring"]};
    color: #F4F9F9;
}}

QPushButton#AgentSelChip {{
    background-color: rgba(77, 118, 150, 0.26);
    color: #E2EEF8;
    border: 1px solid {PALETTE["border_accent"]};
    border-radius: {t["r_sm"]}px;
    padding: 2px 8px;
    text-align: left;
}}

QPushButton[spatial_close="true"] {{
    background-color: rgba(255, 255, 255, 12);
    color: #CBD5E1;
    border: 1px solid #303B46;
    border-radius: {t["r_sm"]}px;
    padding: 0px;
    font-weight: 600;
}}

QPushButton[spatial_close="true"]:hover {{
    background-color: rgba(255, 255, 255, 28);
    color: #FFFFFF;
    border: 1px solid #4A5866;
}}

QFrame#AgentProposalCard,
QFrame#AgentFindingsCard {{
    background-color: rgba(20, 29, 38, 224);
    border: 1px solid {PALETTE["border_accent"]};
    border-radius: {t["r_md"]}px;
}}

QPushButton[proposal_opt="true"] {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
    border: 1px solid #323E4A;
    border-radius: {t["r_sm"]}px;
    padding: 5px 9px;
    text-align: left;
}}

QPushButton[proposal_opt="true"]:hover {{
    background-color: {PALETTE["hover_band"]};
    border: 1px solid {PALETTE["border_accent"]};
}}

QPushButton[proposal_rec="true"] {{
    background-color: rgba(46, 114, 86, 62);
    color: #ECFDF5;
    border: 1px solid #3D8B6A;
    border-radius: {t["r_sm"]}px;
    padding: 5px 9px;
    text-align: left;
    font-weight: 600;
}}

QPushButton[proposal_rec="true"]:hover {{
    background-color: rgba(46, 114, 86, 102);
    border: 1px solid #56A884;
}}

QPushButton[finding_chip="true"] {{
    background-color: {PALETTE["surface"]};
    color: #DCE5EE;
    border: 1px solid {PALETTE["border"]};
    border-radius: {t["r_sm"]}px;
    padding: 4px 8px;
    text-align: left;
}}

QPushButton[finding_chip="true"]:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["border_accent"]};
    color: #F8FAFC;
}}

QFrame#SelectionScopeBanner {{
    background-color: rgba(77, 118, 150, 0.22);
    border: 1px solid {PALETTE["border_accent"]};
    border-radius: {t["r_sm"]}px;
}}

QFrame#AgentDock {{
    background-color: {PALETTE["panel"]};
    border: none;
}}

QFrame#PipelineStack {{
    background: transparent;
    border: none;
}}

QFrame#PipelineEditor,
QFrame#PipelineStepRow {{
    background-color: {PALETTE["card"]};
    border: 1px solid {PALETTE["border_subtle"]};
    border-radius: {t["r_sm"]}px;
}}

QFrame#PipelineStepRow[severity="warn"] {{
    border: 1px solid #6B5A1E;
}}

QFrame#PipelineStepRow[severity="error"] {{
    border: 1px solid #7A3B37;
}}

QFrame#LayerHeaderBar {{
    background-color: {PALETTE["card"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: {t["r_sm"]}px;
}}

QFrame#ToolCatalog {{
    background-color: {PALETTE["well"]};
    border: 1px solid {PALETTE["border_strong"]};
    border-radius: {t["r_sm"]}px;
}}

QLabel#CatalogCategoryLabel {{
    color: {PALETTE["accent_text"]};
    font-size: {t["font_micro"]}px;
    font-weight: 700;
    padding: 4px 4px 1px 4px;
    background: transparent;
}}

QPushButton#CatalogItemBtn {{
    background-color: transparent;
    color: {PALETTE["text"]};
    border: 1px solid transparent;
    border-radius: {t["r_xs"]}px;
    padding: 4px 7px;
    font-size: {t["font_muted"]}px;
    text-align: left;
}}

QPushButton#CatalogItemBtn:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["border_accent"]};
    color: #FFFFFF;
}}

QPushButton#CatalogItemBtn[mounted="here"] {{
    background-color: rgba(77, 118, 150, 0.20);
    color: {PALETTE["accent_text"]};
    border: 1px solid {PALETTE["border_accent"]};
    font-weight: 600;
}}

QPushButton#CatalogItemBtn[mounted="elsewhere"] {{
    color: {PALETTE["text_muted"]};
}}

QFrame#LayerToolCard {{
    background: transparent;
    border: none;
}}

QFrame#LayerToolHeader {{
    background-color: #1D2630;
    border: 1px solid {PALETTE["border"]};
    border-radius: {t["r_sm"]}px;
}}

QPushButton#LayerToolTitleBtn {{
    background: transparent;
    color: {PALETTE["text"]};
    border: none;
    padding: 2px 4px;
    font-size: {t["font_control"]}px;
    font-weight: 600;
    text-align: left;
}}

QPushButton#LayerToolTitleBtn:hover {{
    color: #FFFFFF;
}}

QLabel#MolCaption, QLabel#BuildOpsGroup {{
    color: {PALETTE["text"]};
    font-weight: 600;
}}

QLabel#MolHint, QLabel#MolStatus, QLabel#BuildOpsCaption {{
    color: {PALETTE["text_muted"]};
}}

QLabel#MolStatus[warn="true"] {{
    color: #D9A85E;
}}

QLabel#MolChargeWarning {{
    color: #D9A85E;
    background-color: #1E1A13;
    border: 1px solid #7A5F35;
    border-radius: 6px;
    padding: 3px 6px;
}}

QLabel#BuildOpsBadge {{
    color: {PALETTE["accent_text"]};
    background-color: #16252A;
    border: 1px solid {PALETTE["border_accent"]};
    border-radius: 8px;
    padding: 1px 7px;
}}

QLabel#BuildOpsBadge[empty="true"] {{
    color: {PALETTE["text_muted"]};
    border: 1px solid {PALETTE["border_subtle"]};
}}

QLabel#StagePill {{
    border-radius: 3px;
    padding: 0px 5px;
    font-size: {t["font_micro"]}px;
    font-weight: 600;
}}

QLabel#StagePill[stage="l0"] {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text_muted"]};
    border: 1px solid {PALETTE["border"]};
}}

QLabel#StagePill[stage="l1"] {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["accent_text"]};
    border: 1px solid {PALETTE["border_accent"]};
}}

QLabel#StagePill[stage="l2a"] {{
    background-color: #1C3A3D;
    color: {PALETTE["accent_ring"]};
    border: 1px solid {PALETTE["border_accent"]};
}}

QLabel#StagePill[stage="l2b"] {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text_muted"]};
    border: 1px solid {PALETTE["border_strong"]};
}}

QLabel#PipelineSummary {{
    color: {PALETTE["text"]};
    font-size: {t["font_muted"]}px;
}}

QFrame#PipelineStepRow[severity="off"] QLabel#PipelineSummary {{
    color: {PALETTE["text_disabled"]};
}}

QLabel#PipelineDiag {{
    color: {PALETTE["text_muted"]};
    font-size: {t["font_micro"]}px;
}}

QLabel#PipelineDiag[severity="ok"] {{
    color: {PALETTE["accent_text"]};
}}

QLabel#PipelineDiag[severity="warn"] {{
    color: #EAB308;
}}

QLabel#PipelineDiag[severity="error"] {{
    color: {PALETTE["danger"]};
}}

QLabel#PipelineDiag[severity="off"],
QLabel#PipelineDiag[severity="pending"] {{
    color: {PALETTE["text_disabled"]};
}}

QPushButton[pipeline_tool="true"] {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text_muted"]};
    border: 1px solid {PALETTE["border_subtle"]};
    border-radius: {t["r_sm"]}px;
    padding: 1px 5px;
    font-size: {t["font_micro"]}px;
}}

QPushButton[pipeline_tool="true"]:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["hover_ring"]};
    color: #F4F9F9;
}}

QPushButton[pipeline_tool="true"]:disabled {{
    color: {PALETTE["text_disabled"]};
    border: 1px solid {PALETTE["border"]};
}}

QLabel#MutedLabel[status="error"] {{
    color: {PALETTE["danger"]};
}}

QPushButton#AccountStatusLink {{
    background: transparent;
    border: none;
    border-radius: 4px;
    color: {PALETTE["text_muted"]};
    font-size: {t["font_micro"]}px;
    padding: 2px 5px;
    text-align: right;
}}

QPushButton#AccountStatusLink:hover {{
    background-color: {PALETTE["hover_band"]};
    color: #F4F9F9;
}}

QPushButton#AccountStatusLink[status="ok"] {{
    color: #56A884;
}}

QPushButton#AccountStatusLink[status="warn"] {{
    color: #EAB308;
}}

QLabel#SectionBadge {{
    background-color: rgba(77, 118, 150, 0.28);
    color: #DDEAF6;
    border: 1px solid {PALETTE["border_accent"]};
    border-radius: 4px;
    padding: 1px 6px;
    font-size: {t["font_micro"]}px;
    font-weight: 600;
}}

QLabel#ChoiceTitleLabel {{
    background: transparent;
    color: {PALETTE["text"]};
    font-size: {t["font_control"]}px;
    font-weight: 600;
}}

QLabel#ChoiceDetailLabel {{
    background: transparent;
    color: {PALETTE["text_muted"]};
    font-size: {t["font_badge"]}px;
    font-weight: 400;
}}

QFrame#CardGroup {{
    background-color: transparent;
    border: none;
    border-radius: {t["r_lg"]}px;
}}

QFrame#SurfaceCard {{
    background-color: {PALETTE["card"]};
    border: none;
    border-radius: {t["r_lg"]}px;
}}

QFrame#CollapsibleSection {{
    background-color: transparent;
    border: none;
}}

QPushButton#CollapsibleHeader {{
    background-color: #1D252F;
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border_subtle"]};
    border-radius: {t["r_sm"]}px;
    padding: {max(3, int(round(4 * s)))}px {max(8, int(round(10 * s)))}px;
    font-size: {t["font_control"]}px;
    font-weight: 600;
    text-align: left;
}}

QPushButton#CollapsibleHeader:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["border_strong"]};
    color: #FFFFFF;
}}

QPushButton#CollapsibleHeader:checked {{
    background-color: {PALETTE["surface"]};
    border: 1px solid {PALETTE["border"]};
}}

QPushButton#CollapsibleHeader:checked:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["hover_ring"]};
    color: #FFFFFF;
}}

QFrame#HairlineDivider {{
    background-color: {PALETTE["hairline"]};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}

QLabel#BrandLabel {{
    color: #F2F6FA;
    font-family: "Gill Sans MT", "Gill Sans", "Segoe UI Variable Display", "SF Pro Display", sans-serif;
    font-size: {t["font_brand"]}px;
    font-weight: 400;
    letter-spacing: 2.2px;
}}

QLabel#SectionHeader {{
    color: #E8EEF4;
    font-size: {t["font_section"]}px;
    font-weight: 600;
}}

QPushButton#SectionHeaderToggle {{
    background: transparent;
    border: none;
    border-radius: 5px;
    color: #E8EEF4;
    font-size: {t["font_section"]}px;
    font-weight: 600;
    text-align: left;
    padding: 2px 6px 2px 2px;
    min-height: 22px;
}}

QPushButton#SectionHeaderToggle:hover {{
    background-color: {PALETTE["hover_band"]};
}}

QLabel#ScopeLabel {{
    color: {PALETTE["text_muted"]};
    font-size: {t["font_section"]}px;
    font-weight: 500;
}}

QLabel#MutedLabel {{
    color: {PALETTE["text_muted"]};
    font-size: {t["font_muted"]}px;
}}

QLabel#MutedLabel[status="ok"] {{
    color: #56A884;
    font-size: {t["font_micro"]}px;
}}

QLabel#MutedLabel[status="err"] {{
    color: #F4A39D;
    font-size: {t["font_micro"]}px;
}}

QLabel#MutedLabel[status="warn"] {{
    color: #EAB308;
    font-size: {t["font_micro"]}px;
}}

QLabel#PillText {{
    color: {PALETTE["text"]};
    font-size: {t["font_control"]}px;
}}

QLabel#StatusToastLabel {{
    color: {PALETTE["text_muted"]};
    font-size: {t["font_muted"]}px;
}}

QLabel#HintLabel {{
    color: #B4C2D0;
    font-size: {t["font_micro"]}px;
}}

QLabel#MeasureLabel {{
    color: {PALETTE["info"]};
    font-weight: 600;
    font-size: {t["font_control"]}px;
}}

QTabWidget::pane {{
    border: none;
    background-color: transparent;
    margin: 0px;
    padding: 0px;
}}

QTabBar::tab {{
    background-color: transparent;
    color: {PALETTE["text_muted"]};
    border: none;
    border-radius: {t["r_sm"]}px;
    padding: {t["tab_pad_v"]}px {t["tab_pad_h"]}px;
    margin-right: 2px;
    font-weight: 600;
}}

QTabBar::tab:selected {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
}}

QTabBar::tab:hover:!selected {{
    background-color: {PALETTE["hover_band"]};
    color: #F4F9F9;
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: #19212A;
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: {t["r_md"]}px;
    padding: {btn_pad_v}px {t["pad_h"]}px;
    min-height: {t["input_min_h"]}px;
    font-size: {t["font_control"]}px;
    selection-background-color: {PALETTE["accent"]};
    selection-color: #FFFFFF;
}}

QSpinBox[compact="true"], QDoubleSpinBox[compact="true"] {{
    padding: {btn_pad_v}px {pad_sm}px;
}}

QLineEdit#ElementPicker {{
    padding: {btn_pad_v}px {max(3, round(4 * s))}px;
    min-height: {max(20, round(24 * s))}px;
    font-weight: 600;
}}

QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: {spin_btn_w}px;
    margin-top: 2px;
    margin-right: 2px;
    margin-bottom: 0px;
    border: none;
    border-left: 1px solid #34414D;
    border-top-right-radius: {spin_inner_r}px;
    border-bottom-right-radius: 0px;
    background-color: transparent;
}}

QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: {spin_btn_w}px;
    margin-top: 0px;
    margin-right: 2px;
    margin-bottom: 2px;
    border: none;
    border-left: 1px solid #34414D;
    border-top: 1px solid #2E3A46;
    border-top-right-radius: 0px;
    border-bottom-right-radius: {spin_inner_r}px;
    background-color: transparent;
}}

QSpinBox[compact="true"]::up-button, QDoubleSpinBox[compact="true"]::up-button,
QSpinBox[compact="true"]::down-button, QDoubleSpinBox[compact="true"]::down-button {{
    width: {spin_compact_btn_w}px;
}}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {PALETTE["hover_band"]};
}}

QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {{
    background-color: {PALETTE["hover_band_strong"]};
}}

QSpinBox[styled_spin="true"]::up-arrow, QDoubleSpinBox[styled_spin="true"]::up-arrow,
QSpinBox[styled_spin="true"]::down-arrow, QDoubleSpinBox[styled_spin="true"]::down-arrow {{
    image: none;
    width: 0px;
    height: 0px;
}}

QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    background-color: #202A36;
    border: 1px solid {PALETTE["border_strong"]};
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {PALETTE["accent_ring"]};
    background-color: #1D2732;
}}

QLineEdit#DocPathInput {{
    background-color: {PALETTE["card"]};
    border-radius: {max(6, int(round(8 * s)))}px;
    padding: {pad_xs}px {t["tab_pad_h"]}px;
    min-height: {t["doc_min_h"]}px;
}}

QLineEdit#DocPathInput:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 2px solid {PALETTE["hover_ring"]};
}}

QComboBox::drop-down {{
    border: none;
    width: {t["combo_drop_w"]}px;
    background: transparent;
}}

QComboBox::down-arrow {{
    image: none;
    width: 0px;
    height: 0px;
}}

QComboBox QAbstractItemView {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border_strong"]};
    border-radius: {max(6, int(round(8 * s)))}px;
    padding: {pad_sm}px;
    outline: 0px;
    selection-background-color: {PALETTE["accent_soft"]};
    selection-color: {PALETTE["text"]};
}}

QComboBox QAbstractItemView::item {{
    min-height: {t["menu_item_h"]}px;
    padding: {pad_sm}px {max(7, int(round(10 * s)))}px;
    border-radius: {max(4, int(round(6 * s)))}px;
}}

QComboBox QAbstractItemView::item:hover {{
    background-color: {PALETTE["hover_band"]};
    color: #F4F9F9;
}}

QComboBox QAbstractItemView::item:selected {{
    background-color: {PALETTE["hover_band_strong"]};
    color: #FFFFFF;
}}

QPushButton, QToolButton {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border"]};
    border-radius: {t["r_md"]}px;
    padding: {btn_pad_v}px {btn_pad_h}px;
    font-size: {t["font_control"]}px;
    font-weight: 500;
}}

QPushButton[compact="true"] {{
    min-width: 0px;
    padding: {btn_pad_v}px {max(4, int(round(6 * s)))}px;
}}

QPushButton:hover, QToolButton:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["border_strong"]};
    color: #FFFFFF;
}}

QPushButton:pressed, QToolButton:pressed {{
    background-color: {PALETTE["surface_pressed"]};
    border: 1px solid {PALETTE["accent_ring"]};
}}

QPushButton:focus, QToolButton:focus {{
    border: 1px solid {PALETTE["accent_ring"]};
}}

QPushButton:disabled, QToolButton:disabled {{
    color: {PALETTE["text_disabled"]};
    background-color: #181F27;
    border: 1px solid #26303B;
}}

QToolButton::menu-indicator {{
    image: none;
    width: 0px;
}}

QPushButton[ghost="true"], QToolButton[ghost="true"] {{
    background-color: transparent;
    color: #D5DFE8;
    border: 1px solid transparent;
    border-radius: {t["r_sm"]}px;
    padding: {pad_sm}px {max(6, int(round(8 * s)))}px;
    font-weight: 500;
}}

QPushButton[ghost="true"]:hover, QToolButton[ghost="true"]:hover {{
    background-color: {PALETTE["surface"]};
    border: 1px solid {PALETTE["border"]};
    color: #FFFFFF;
}}

QPushButton[ghost="true"]:pressed, QToolButton[ghost="true"]:pressed {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["accent_ring"]};
    color: #FFFFFF;
}}

QPushButton[ghost="true"]:checked, QToolButton[ghost="true"]:checked {{
    background-color: {PALETTE["surface"]};
    border: 1px solid {PALETTE["border_strong"]};
    color: #FFFFFF;
}}

QPushButton[navtab="true"] {{
    background-color: transparent;
    color: {PALETTE["text_muted"]};
    border: 2px solid transparent;
    border-radius: {t["r_sm"]}px;
    padding: {pad_xs}px {btn_pad_v}px;
    font-weight: 500;
    font-size: {t["font_micro"]}px;
}}

QPushButton[navtab="true"]:hover {{
    background-color: {PALETTE["hover_band"]};
    border: 2px solid {PALETTE["hover_ring"]};
    color: #F4F9F9;
}}

QPushButton[navtab="true"]:checked {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
    font-weight: 600;
}}

QFrame#TopBar QPushButton,
QFrame#TopBar QPushButton[ghost="true"],
QFrame#TopBar QToolButton,
QFrame#TopBar QToolButton[ghost="true"] {{
    font-size: {t["font_body"]}px;
    padding: {top_btn_v}px {top_btn_h}px;
    border-radius: {t["r_md"]}px;
}}

QFrame#TopBar QPushButton[iconbtn="true"],
QFrame#TopBar QToolButton[iconbtn="true"] {{
    min-width: 0px;
    padding: 0px;
}}

QFrame#TopNavTrack {{
    background-color: {PALETTE["well"]};
    border: 1px solid #1E2730;
    border-radius: {t["r_lg"]}px;
}}

QFrame#TopNavTrack QPushButton[navtab="true"] {{
    font-size: {t["font_body"]}px;
    padding: {btn_pad_v}px {max(7, int(round(10 * s)))}px;
    min-width: 0px;
    border: none;
    border-radius: {max(6, int(round(8 * s)))}px;
}}

QFrame#TopBar QPushButton[primary="true"] {{
    background-color: {PALETTE["accent"]};
    color: #F4F9F9;
    border: none;
    border-radius: {t["r_md"]}px;
    font-weight: 600;
    font-size: {t["font_primary"]}px;
    padding: {top_btn_v}px {primary_h}px;
}}

QFrame#TopBar QPushButton[primary="true"]:hover {{
    background-color: {PALETTE["accent_hover"]};
}}

QFrame#TopBar QPushButton[primary="true"]:pressed {{
    background-color: {PALETTE["accent_pressed"]};
}}

QFrame#RenderSplitGroup {{
    background-color: {PALETTE["accent"]};
    border: 1px solid #3C8A86;
    border-radius: {t["r_md"]}px;
}}

QFrame#RenderSplitGroup[disabled_state="true"] {{
    background-color: #1B2A2C;
    border: 1px solid #26383B;
}}

QFrame#TopBar QPushButton#RenderPrimaryPart {{
    background-color: transparent;
    color: #F4F9F9;
    border: none;
    border-top-left-radius: {max(4, t["r_md"] - 1)}px;
    border-bottom-left-radius: {max(4, t["r_md"] - 1)}px;
    border-top-right-radius: 0px;
    border-bottom-right-radius: 0px;
    font-weight: 600;
    font-size: {max(12, int(round(15.5 * min(1.06, s))))}px;
    padding: {max(5, int(round(7 * min(1.06, s))))}px {max(14, int(round(18 * min(1.04, s))))}px;
}}

QFrame#TopBar QPushButton#RenderPrimaryPart:hover {{
    background-color: {PALETTE["accent_hover"]};
    border: none;
}}

QFrame#TopBar QPushButton#RenderPrimaryPart:pressed {{
    background-color: {PALETTE["accent_pressed"]};
    border: none;
}}

QFrame#TopBar QFrame#RenderSplitGroup QPushButton#RenderPrimaryPart:disabled,
QFrame#TopBar QFrame#RenderSplitGroup QPushButton#RenderPrimaryPart[primary="true"]:disabled {{
    background-color: transparent;
    border: none;
    color: {PALETTE["text_disabled"]};
}}

QFrame#TopBar QPushButton#RenderChevronPart {{
    background-color: transparent;
    color: #F4F9F9;
    border: none;
    border-left: 1px solid #418A87;
    border-top-left-radius: 0px;
    border-bottom-left-radius: 0px;
    border-top-right-radius: {max(4, t["r_md"] - 1)}px;
    border-bottom-right-radius: {max(4, t["r_md"] - 1)}px;
    padding: 0px;
}}

QFrame#TopBar QFrame#RenderSplitGroup[disabled_state="true"] QPushButton#RenderChevronPart {{
    border-left: 1px solid #26383B;
}}

QFrame#TopBar QFrame#RenderSplitGroup[disabled_state="true"] QPushButton#RenderChevronPart:hover {{
    background-color: #223538;
    border-left: 1px solid #30474B;
}}

QFrame#TopBar QFrame#RenderSplitGroup[disabled_state="true"] QPushButton#RenderChevronPart:checked {{
    background-color: #24393D;
    border-left: 1px solid #30474B;
}}

QFrame#TopBar QPushButton#RenderChevronPart:hover {{
    background-color: {PALETTE["accent_hover"]};
    border: none;
    border-left: 1px solid #4E9B97;
}}

QFrame#TopBar QPushButton#RenderChevronPart:checked {{
    background-color: {PALETTE["accent_pressed"]};
    border: none;
    border-left: 1px solid #357471;
}}

QFrame#InspectorNavTrack {{
    background-color: {PALETTE["well"]};
    border: none;
    border-radius: {max(6, int(round(8 * s)))}px;
}}

QFrame#InspectorNavTrack QPushButton[navtab="true"] {{
    font-size: {t["font_micro"]}px;
    padding: {pad_sm}px 2px;
    min-width: 0px;
    border-radius: {max(4, int(round(6 * s)))}px;
}}

QFrame#TopBar QComboBox {{
    font-size: {t["font_micro"]}px;
    padding: 2px {btn_pad_v}px;
    min-height: {t["doc_min_h"]}px;
    background-color: {PALETTE["card"]};
}}

QFrame#TopBar QComboBox:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 2px solid {PALETTE["hover_ring"]};
}}

QPushButton[iconbtn="true"], QToolButton[iconbtn="true"] {{
    padding: 0px;
}}

QPushButton[primary="true"] {{
    background-color: {PALETTE["accent"]};
    color: #F4F9F9;
    border: 2px solid transparent;
    border-radius: {max(6, int(round(8 * s)))}px;
    font-weight: 600;
    padding: {btn_pad_v}px {max(10, int(round(14 * s)))}px;
}}

QPushButton[primary="true"]:hover {{
    background-color: {PALETTE["accent_hover"]};
}}

QPushButton[primary="true"]:pressed {{
    background-color: {PALETTE["accent_pressed"]};
}}

QPushButton[primary="true"]:disabled {{
    background-color: #1D3E3D;
    color: {PALETTE["text_disabled"]};
}}

QPushButton[danger="true"] {{
    background-color: {PALETTE["danger_soft"]};
    color: #F4A39D;
    border: 2px solid transparent;
    border-radius: {max(6, int(round(8 * s)))}px;
}}

QPushButton[danger="true"]:hover {{
    background-color: {PALETTE["danger"]};
    color: #FFFFFF;
}}

QPushButton[pill="true"] {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text_muted"]};
    border: 2px solid transparent;
    border-radius: {max(10, int(round(13 * s)))}px;
    padding: {t["tab_pad_v"]}px {max(10, int(round(14 * s)))}px;
    font-size: {t["font_muted"]}px;
    font-weight: 600;
}}

QPushButton[pill="true"]:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 2px solid {PALETTE["hover_ring"]};
    color: #F4F9F9;
}}

QPushButton[preset="true"] {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border: 2px solid transparent;
    border-radius: {max(6, int(round(8 * s)))}px;
    padding: {btn_pad_v}px {max(6, int(round(8 * s)))}px;
    min-width: {max(22, int(round(28 * s)))}px;
    font-size: {t["font_muted"]}px;
}}

QPushButton[preset="true"]:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 2px solid {PALETTE["hover_ring"]};
    color: #F4F9F9;
}}

QPushButton[preset="true"][preset_saved="true"] {{
    background-color: #1C3033;
    border: 1px solid #2F6E6B;
    color: #DDF5F3;
    font-weight: 600;
}}

QPushButton[preset="true"][preset_empty="true"] {{
    color: {PALETTE["text_muted"]};
}}

QCheckBox {{
    spacing: {max(5, int(round(7 * s)))}px;
    color: {PALETTE["text"]};
    font-size: {t["font_control"]}px;
}}

QCheckBox:hover {{
    color: #F4F9F9;
}}

QCheckBox::indicator {{
    width: {t["chk_ind"]}px;
    height: {t["chk_ind"]}px;
    border-radius: {t["r_xs"]}px;
    border: 1px solid #8FA3B8;
    background-color: {PALETTE["surface"]};
}}

QCheckBox::indicator:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["accent_ring"]};
}}

QCheckBox::indicator:checked {{
    background-color: {PALETTE["accent"]};
    border: 1px solid {PALETTE["accent_ring"]};
    image: url(atmos_ui:check.svg);
}}

QCheckBox::indicator:disabled {{
    background-color: #181F27;
    border: 1px solid #48586B;
}}

QSlider::groove:horizontal {{
    border: none;
    height: 3px;
    background: {PALETTE["surface"]};
    border-radius: 1px;
}}

QSlider::sub-page:horizontal {{
    background: {PALETTE["accent_text"]};
    border-radius: 1px;
}}

QSlider::handle:horizontal {{
    background: #F4F7FA;
    border: none;
    width: {t["slider_handle"]}px;
    height: {t["slider_handle"]}px;
    margin: -{t["slider_margin"]}px 0;
    border-radius: {max(4, t["slider_handle"] // 2)}px;
}}

QListWidget, QListView, QPlainTextEdit, QTextEdit#AgentChatLog {{
    background-color: {PALETTE["well"]};
    color: {PALETTE["text"]};
    border: none;
    border-radius: {max(6, int(round(8 * s)))}px;
    padding: {pad_xs}px;
    outline: 0px;
    font-size: {t["font_muted"]}px;
}}

QPlainTextEdit#AgentPromptInput {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
    border: 2px solid transparent;
    border-radius: {t["r_md"]}px;
    padding: {pad_sm}px {max(6, int(round(8 * s)))}px;
    font-size: {t["font_control"]}px;
    selection-background-color: {PALETTE["accent"]};
    selection-color: #F4F9F9;
}}

QPlainTextEdit#AgentPromptInput:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 2px solid {PALETTE["hover_ring"]};
}}

QPlainTextEdit#AgentPromptInput:focus {{
    background-color: {PALETTE["surface"]};
    border: 2px solid {PALETTE["accent_ring"]};
}}

QListWidget::item, QListView::item {{
    padding: {pad_xs}px {max(5, int(round(7 * s)))}px;
    border-radius: {max(4, int(round(5 * s)))}px;
}}

QListWidget::item:hover, QListView::item:hover {{
    background-color: {PALETTE["hover_band"]};
    color: #F4F9F9;
}}

QListWidget::item:selected, QListView::item:selected {{
    background-color: {PALETTE["hover_band_strong"]};
    color: #FFFFFF;
}}

QListWidget::item:selected:hover, QListView::item:selected:hover {{
    background-color: rgba(82, 155, 151, 0.46);
    color: #FFFFFF;
}}

QTableView#AtomCoordTable {{
    background-color: {PALETTE["well"]};
    alternate-background-color: rgba(255, 255, 255, 0.025);
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border_subtle"]};
    border-radius: {max(6, int(round(8 * s)))}px;
    gridline-color: rgba(255, 255, 255, 0.07);
    outline: 0px;
    font-size: {t["font_control"]}px;
    selection-background-color: {PALETTE["hover_band_strong"]};
    selection-color: #FFFFFF;
}}

QTableView#AtomCoordTable::item {{
    padding: 2px 5px;
}}

QTableView#AtomCoordTable::item:hover {{
    background-color: {PALETTE["hover_band"]};
    color: #F4F9F9;
}}

QTableView#AtomCoordTable::item:selected {{
    background-color: {PALETTE["hover_band_strong"]};
    color: #FFFFFF;
}}

QTableView#AtomCoordTable::item:selected:hover {{
    background-color: rgba(82, 155, 151, 0.46);
    color: #FFFFFF;
}}

QTableView#AtomCoordTable QHeaderView::section {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border: none;
    border-right: 1px solid rgba(255, 255, 255, 0.07);
    border-bottom: 1px solid rgba(255, 255, 255, 0.10);
    padding: 5px 6px;
    font-size: {t["font_control"]}px;
    font-weight: 600;
}}

QTableView#AtomCoordTable QHeaderView::section:hover {{
    background-color: {PALETTE["surface_hover"]};
    color: #FFFFFF;
}}

QTableView#AtomCoordTable QHeaderView::section:last {{
    border-right: none;
}}

QTableView#AtomCoordTable QTableCornerButton::section {{
    background-color: {PALETTE["card"]};
    border: none;
}}

QFrame#DataDrawer {{
    background-color: {PALETTE["panel"]};
    border: none;
    border-top: 1px solid {PALETTE["border_subtle"]};
}}

QFrame#DataDrawerBar, QStackedWidget#DataDrawerBody {{
    background-color: {PALETTE["panel"]};
    border: none;
}}

QFrame#InlineTrajBar {{
    background-color: transparent;
    border: none;
}}

QComboBox#TrajBondCombo {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border_subtle"]};
    border-radius: 5px;
    padding: 1px {max(16, int(round(18 * s)))}px 1px 7px;
    min-height: 20px;
    max-height: {max(22, int(round(24 * s)))}px;
    font-size: {t["font_micro"]}px;
}}

QComboBox#TrajBondCombo:hover {{
    border-color: {PALETTE["border_strong"]};
}}

QPushButton#DrawerTabPill {{
    background-color: {PALETTE["panel"]};
    color: {PALETTE["text_muted"]};
    border: 1px solid {PALETTE["panel"]};
    border-radius: 10px;
    padding: 1px 7px;
    min-height: 18px;
    font-size: {t["font_micro"]}px;
    font-weight: 600;
}}

QPushButton#DrawerTabPill:hover {{
    background-color: {PALETTE["surface"]};
    border: 1px solid {PALETTE["surface"]};
    color: {PALETTE["text"]};
}}

QPushButton#DrawerTabPill:checked {{
    background-color: {PALETTE["card"]};
    border: 1px solid {PALETTE["border_accent"]};
    color: {PALETTE["accent_text"]};
}}

QToolButton#DrawerChevron {{
    background-color: {PALETTE["panel"]};
    color: {PALETTE["text_muted"]};
    border: none;
    padding: 2px;
}}

QToolButton#DrawerChevron:hover {{
    background-color: {PALETTE["surface"]};
}}

QLabel#DrawerHint {{
    background-color: transparent;
    color: {PALETTE["text_disabled"]};
    font-size: {t["font_micro"]}px;
}}

QLineEdit#DrawerFilter {{
    background-color: {PALETTE["well"]};
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border_subtle"]};
    border-radius: 5px;
    padding: 2px 8px;
    min-height: 20px;
    font-size: {t["font_control"]}px;
}}

QLineEdit#DrawerFilter:focus {{
    border: 1px solid {PALETTE["border_accent"]};
}}

QLineEdit#DrawerFilter[invalid="true"] {{
    border: 1px solid {PALETTE["danger"]};
}}

QLabel#DrawerBadge {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["accent_text"]};
    border: 1px solid {PALETTE["border_accent"]};
    border-radius: 9px;
    padding: 1px 8px;
    font-size: {t["font_micro"]}px;
    font-weight: 600;
}}

QLabel#DrawerError {{
    background-color: transparent;
    color: {PALETTE["danger"]};
    font-size: {t["font_micro"]}px;
}}

QPushButton#DrawerAction, QPushButton#DrawerSegment {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border_subtle"]};
    border-radius: 5px;
    padding: 2px 10px;
    min-height: 20px;
    font-size: {t["font_micro"]}px;
}}

QPushButton#DrawerAction:hover, QPushButton#DrawerSegment:hover {{
    background-color: {PALETTE["surface_hover"]};
    border: 1px solid {PALETTE["border_strong"]};
}}

QPushButton#DrawerAction:disabled, QPushButton#DrawerSegment:disabled {{
    background-color: {PALETTE["panel"]};
    color: {PALETTE["text_disabled"]};
    border: 1px solid {PALETTE["border_subtle"]};
}}

QPushButton#DrawerSegment:checked {{
    background-color: {PALETTE["accent"]};
    color: #FFFFFF;
    border: 1px solid {PALETTE["accent"]};
}}

QTableView#DataDrawerTable {{
    background-color: {PALETTE["well"]};
    alternate-background-color: #131A20;
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border_subtle"]};
    border-radius: 6px;
    outline: 0px;
    font-size: {t["font_control"]}px;
    selection-background-color: {PALETTE["hover_band_strong"]};
    selection-color: #FFFFFF;
}}

QTableView#DataDrawerTable::item {{
    padding: 0px 6px;
}}

QTableView#DataDrawerTable::item:hover {{
    background-color: {PALETTE["hover_band"]};
}}

QTableView#DataDrawerTable::item:selected {{
    background-color: {PALETTE["hover_band_strong"]};
    color: #FFFFFF;
}}

QTableView#DataDrawerTable QHeaderView::section {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border: none;
    border-right: 1px solid {PALETTE["border_subtle"]};
    border-bottom: 1px solid {PALETTE["border_strong"]};
    padding: 3px 6px;
    font-size: {t["font_micro"]}px;
    font-weight: 600;
}}

QTableView#DataDrawerTable QHeaderView::section:hover {{
    background-color: {PALETTE["surface_hover"]};
}}

QTableView#DataDrawerTable QTableCornerButton::section {{
    background-color: {PALETTE["card"]};
    border: none;
}}

QListWidget#AgentSlashPopup {{
    background-color: #161B22;
    color: #E6EDF3;
    border: 1px solid #30363D;
    border-radius: {max(5, int(round(6 * s)))}px;
    padding: 2px;
    font-size: {t["font_micro"]}px;
}}

QListWidget#AgentSlashPopup::item {{
    padding: {pad_sm}px {max(5, int(round(6 * s)))}px;
    border-radius: 4px;
}}

QListWidget#AgentSlashPopup::item:selected {{
    background-color: {PALETTE["accent_hover"]};
    color: #F4F9FC;
    font-weight: 600;
}}

QProgressBar {{
    background-color: {PALETTE["surface"]};
    border: none;
    border-radius: 3px;
    text-align: center;
    min-height: 6px;
    max-height: 6px;
}}

QProgressBar::chunk {{
    background-color: {PALETTE["accent"]};
    border-radius: 3px;
}}

QSplitter::handle {{
    background-color: transparent;
}}

QSplitter::handle:horizontal {{
    width: 2px;
    background-color: {PALETTE["hairline"]};
}}

QSplitter::handle:vertical {{
    height: 2px;
    background-color: {PALETTE["hairline"]};
}}

QSplitter::handle:hover {{
    background-color: {PALETTE["accent_ring"]};
}}

QStatusBar {{
    background-color: {PALETTE["panel"]};
    color: {PALETTE["text_muted"]};
    border: none;
    border-top: 1px solid {PALETTE["hairline"]};
    font-size: {t["font_micro"]}px;
}}

QScrollArea, QWidget#TabScrollViewport, QWidget#TabScrollContent {{
    border: none;
    background-color: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: {scroll_w}px;
    margin: 2px 1px 2px 1px;
}}

QScrollBar::handle:vertical {{
    background: rgba(255, 255, 255, 0.14);
    min-height: {scroll_min}px;
    border-radius: 3px;
}}

QScrollBar::handle:vertical:hover {{
    background: rgba(255, 255, 255, 0.26);
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0px;
    background: transparent;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: {scroll_w}px;
    margin: 1px 2px 1px 2px;
}}

QScrollBar::handle:horizontal {{
    background: rgba(255, 255, 255, 0.14);
    min-width: {scroll_min}px;
    border-radius: 3px;
}}

QScrollBar::handle:horizontal:hover {{
    background: rgba(255, 255, 255, 0.26);
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    width: 0px;
    background: transparent;
}}

QToolTip {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border_strong"]};
    border-radius: {max(6, int(round(8 * s)))}px;
    padding: {btn_pad_v}px {max(8, int(round(10 * s)))}px;
    font-size: {t["font_muted"]}px;
}}

QMenu {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["border_strong"]};
    border-radius: {t["r_md"]}px;
    padding: {max(4, int(round(5 * s)))}px;
    font-size: {t["font_control"]}px;
}}

QMenu::item {{
    padding: {t["menu_pad_v"]}px {t["menu_pad_h"]}px;
    border-radius: {max(4, int(round(6 * s)))}px;
}}

QMenu::item:selected {{
    background-color: {PALETTE["hover_band_strong"]};
    color: #FFFFFF;
}}

QMenu::separator {{
    height: 1px;
    background: {PALETTE["hairline"]};
    margin: 4px 8px;
}}
"""


DARK_STYLESHEET = build_dark_stylesheet(1.0)


def apply_native_dark_titlebar(window: Any, caption_hex: str = PALETTE["panel"]) -> bool:
    """Request dark native Windows 10/11 titlebar matching the unified top bar without changing window flags."""
    if sys.platform != "win32":
        return False
    if os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal"):
        return False
    import ctypes

    try:
        hwnd = int(window.winId())
        if hwnd <= 0:
            return False
        dwmapi = ctypes.windll.dwmapi
        on = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE (20 on Win10 20H1+/Win11, fallback 19 on older Win10)
        hr = dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), ctypes.sizeof(on))
        if hr != 0:
            dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(on), ctypes.sizeof(on))
        h = caption_hex.lstrip("#")
        if len(h) == 6:
            # Win32 COLORREF uses 0x00BBGGRR byte order
            colorref = ctypes.c_int(int(h[4:6] + h[2:4] + h[0:2], 16))
            dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(colorref), ctypes.sizeof(colorref))  # DWMWA_CAPTION_COLOR
            dwmapi.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(colorref), ctypes.sizeof(colorref))  # DWMWA_BORDER_COLOR
        text_hex = PALETTE["text_muted"].lstrip("#")
        if len(text_hex) == 6:
            text_ref = ctypes.c_int(int(text_hex[4:6] + text_hex[2:4] + text_hex[0:2], 16))
            dwmapi.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text_ref), ctypes.sizeof(text_ref))  # DWMWA_TEXT_COLOR
        return True
    except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError):
        return False


def apply_studio_theme(app: Any, ui_scale: float = 1.0, *, force: bool = False) -> float:
    """Apply the borderless dark Fusion theme and scaled stylesheet to ``QApplication``."""
    global _applied_ui_scale, _applied_theme_sig
    from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

    s = normalize_ui_scale(ui_scale)
    theme_sig = (id(app), "dark", s)
    if (
        not force
        and _applied_ui_scale == s
        and _applied_theme_sig == theme_sig
        and app.property("atmos_ui_scale") == s
        and app.property("_atmos_theme_sig") == ("dark", s)
        and app.style() is not None
        and app.style().objectName().lower() == "fusion"
        and bool(app.styleSheet())
    ):
        return s

    tokens = get_scale_tokens(s)

    if app.style() is None or app.style().objectName().lower() != "fusion":
        app.setStyle("Fusion")

    installed_families = set(QFontDatabase.families())
    preferred_families = (
        ("SF Pro Text", "SF Pro Display", "Segoe UI", "Inter")
        if sys.platform == "darwin"
        else ("Segoe UI", "SF Pro Text", "Inter", "Segoe UI Variable Text")
    )
    chosen_family = next(
        (fam for fam in preferred_families if fam in installed_families),
        app.font().family(),
    )
    base_font = QFont(chosen_family)
    base_font.setPixelSize(int(tokens["font_body"]))
    base_font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    base_font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    app.setFont(base_font)

    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(PALETTE["bg"]))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Base, QColor(PALETTE["well"]))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(PALETTE["panel"]))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(PALETTE["card"]))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Text, QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Button, QColor(PALETTE["surface"]))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(PALETTE["text"]))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(PALETTE["accent"]))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#F4F9F9"))

    disabled_col = QColor(PALETTE["text_disabled"])
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, disabled_col)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, disabled_col)
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, disabled_col)

    app.setPalette(pal)
    app.setProperty("atmos_ui_scale", s)
    app.setProperty("_atmos_theme_sig", ("dark", s))
    app.setStyleSheet(build_dark_stylesheet(s))
    _applied_ui_scale = s
    _applied_theme_sig = theme_sig
    return s
