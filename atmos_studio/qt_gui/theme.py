"""Borderless obsidian-slate & muted seafoam-teal theme for ATMOS Studio (PySide6)."""

from __future__ import annotations

import os
import sys
from typing import Any

PALETTE = {
    # Stepped brightness elevation ladder (surfaces separated by luminance, not 1px borders)
    "bg": "#0E1216",
    "panel": "#141A20",
    "card": "#1B232B",
    "well": "#10151A",
    "surface": "#232D36",
    "surface_hover": "#2B3742",
    "surface_pressed": "#33414D",
    "border": "#232D36",
    "hairline": "rgba(255, 255, 255, 0.06)",
    "hairline_strong": "rgba(255, 255, 255, 0.10)",
    "accent": "#529B97",
    "accent_hover": "#5FA9A5",
    "accent_pressed": "#438380",
    "accent_soft": "rgba(82, 155, 151, 0.18)",
    "accent_ring": "rgba(82, 155, 151, 0.65)",
    "text": "#E8EEF2",
    "text_muted": "#9AA8B4",
    "text_disabled": "#66737F",
    "info": "#62B8D6",
    "danger": "#D9645C",
    "danger_hover": "#C55048",
    "danger_soft": "rgba(217, 100, 92, 0.16)",
}

DARK_STYLESHEET = f"""
QMainWindow, QDialog {{
    background-color: {PALETTE["bg"]};
    color: {PALETTE["text"]};
    font-family: "Inter", "SF Pro Display", "SF Pro Text", "Segoe UI Variable Text", "Segoe UI", sans-serif;
    font-size: 14px;
}}

QWidget {{
    color: {PALETTE["text"]};
}}

QWidget:disabled {{
    color: {PALETTE["text_disabled"]};
}}

QFrame#TopUnifiedBar {{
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
    background-color: rgba(22, 28, 36, 240);
    border: 1px solid rgba(255, 255, 255, 22);
    border-radius: 22px;
}}

QFrame#FloatingPill QPushButton[ghost="true"] {{
    background-color: transparent;
    color: {PALETTE["text_muted"]};
    border: none;
    border-radius: 9px;
    padding: 6px 11px;
    font-size: 13.5px;
    font-weight: 500;
}}

QFrame#FloatingPill QPushButton[ghost="true"]:hover {{
    background-color: rgba(255, 255, 255, 0.08);
    color: {PALETTE["text"]};
}}

QFrame#FloatingPill QPushButton[tonal="true"] {{
    background-color: #27313B;
    color: #E6EDF3;
    border: none;
    border-radius: 9px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 500;
}}

QFrame#FloatingPill QPushButton[tonal="true"]:hover {{
    background-color: {PALETTE["surface_hover"]};
}}

QFrame#FloatingPill QPushButton[primary="true"] {{
    background-color: {PALETTE["accent"]};
    color: #F4F9F9;
    border: none;
    border-radius: 9px;
    padding: 6px 15px;
    font-size: 13.5px;
    font-weight: 600;
}}

QFrame#FloatingPill QPushButton[primary="true"]:hover {{
    background-color: {PALETTE["accent_hover"]};
}}

QFrame#StatusToast {{
    background-color: rgba(20, 26, 32, 226);
    border: 1px solid rgba(255, 255, 255, 18);
    border-radius: 10px;
}}

QFrame#CardGroup {{
    background-color: transparent;
    border: none;
    border-radius: 10px;
}}

QFrame#SurfaceCard {{
    background-color: {PALETTE["card"]};
    border: none;
    border-radius: 10px;
}}

QFrame#HairlineDivider {{
    background-color: {PALETTE["hairline"]};
    max-height: 1px;
    min-height: 1px;
    border: none;
}}

QLabel#BrandLabel {{
    color: #F2F6FA;
    font-size: 20px;
    font-weight: 700;
}}

QLabel#SectionHeader {{
    color: #E8EEF4;
    font-size: 14px;
    font-weight: 600;
}}

QLabel#ScopeLabel {{
    color: {PALETTE["text_muted"]};
    font-size: 14px;
    font-weight: 500;
}}

QLabel#MutedLabel {{
    color: #8E9CA8;
    font-size: 13px;
}}

QLabel#MeasureLabel {{
    color: {PALETTE["info"]};
    font-weight: 600;
    font-size: 13.5px;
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
    border-radius: 7px;
    padding: 5px 9px;
    margin-right: 2px;
    font-weight: 600;
}}

QTabBar::tab:selected {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
}}

QTabBar::tab:hover:!selected {{
    background-color: rgba(255, 255, 255, 0.06);
    color: {PALETTE["text"]};
}}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
    border: 2px solid transparent;
    border-radius: 9px;
    padding: 6px 11px;
    min-height: 24px;
    font-size: 13.5px;
    selection-background-color: {PALETTE["accent"]};
    selection-color: #F4F9F9;
}}

QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    background-color: {PALETTE["surface_hover"]};
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 2px solid {PALETTE["accent_ring"]};
    background-color: {PALETTE["surface"]};
}}

QLineEdit#DocPathInput {{
    background-color: {PALETTE["card"]};
    border-radius: 8px;
    padding: 3px 9px;
    min-height: 20px;
}}

QLineEdit#DocPathInput:hover {{
    background-color: {PALETTE["surface"]};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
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
    border: 1px solid {PALETTE["hairline_strong"]};
    border-radius: 8px;
    padding: 4px;
    outline: 0px;
    selection-background-color: {PALETTE["accent_soft"]};
    selection-color: {PALETTE["text"]};
}}

QComboBox QAbstractItemView::item {{
    min-height: 28px;
    padding: 4px 10px;
    border-radius: 6px;
}}

QComboBox QAbstractItemView::item:hover {{
    background-color: rgba(255, 255, 255, 0.07);
}}

QPushButton, QToolButton {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
    border: 2px solid transparent;
    border-radius: 9px;
    padding: 6px 13px;
    font-size: 13.5px;
    font-weight: 500;
}}

QPushButton:hover, QToolButton:hover {{
    background-color: {PALETTE["surface_hover"]};
}}

QPushButton:pressed, QToolButton:pressed {{
    background-color: {PALETTE["surface_pressed"]};
}}

QPushButton:focus, QToolButton:focus {{
    border: 2px solid {PALETTE["accent_ring"]};
}}

QPushButton:disabled, QToolButton:disabled {{
    color: {PALETTE["text_disabled"]};
    background-color: rgba(255, 255, 255, 0.03);
}}

QToolButton::menu-indicator {{
    image: none;
    width: 0px;
}}

QPushButton[ghost="true"], QToolButton[ghost="true"] {{
    background-color: transparent;
    color: {PALETTE["text_muted"]};
    border: 2px solid transparent;
    border-radius: 7px;
    padding: 4px 8px;
    font-weight: 500;
}}

QPushButton[ghost="true"]:hover, QToolButton[ghost="true"]:hover {{
    background-color: rgba(255, 255, 255, 0.07);
    color: {PALETTE["text"]};
}}

QPushButton[ghost="true"]:pressed, QToolButton[ghost="true"]:pressed {{
    background-color: rgba(255, 255, 255, 0.12);
    color: {PALETTE["text"]};
}}

QPushButton[ghost="true"]:checked, QToolButton[ghost="true"]:checked {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
}}

QPushButton[navtab="true"] {{
    background-color: transparent;
    color: {PALETTE["text_muted"]};
    border: 2px solid transparent;
    border-radius: 7px;
    padding: 3px 6px;
    font-weight: 500;
    font-size: 8.5pt;
}}

QPushButton[navtab="true"]:hover {{
    background-color: rgba(255, 255, 255, 0.06);
    color: {PALETTE["text"]};
}}

QPushButton[navtab="true"]:checked {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
    font-weight: 600;
}}

QFrame#TopUnifiedBar QPushButton,
QFrame#TopUnifiedBar QPushButton[ghost="true"],
QFrame#TopUnifiedBar QToolButton,
QFrame#TopUnifiedBar QToolButton[ghost="true"] {{
    font-size: 14px;
    padding: 6px 13px;
    border-radius: 9px;
}}

QFrame#TopUnifiedBar QPushButton[iconbtn="true"],
QFrame#TopUnifiedBar QToolButton[iconbtn="true"] {{
    min-width: 0px;
    padding: 0px;
}}

QFrame#TopNavTrack {{
    background-color: {PALETTE["well"]};
    border: 1px solid rgba(255, 255, 255, 10);
    border-radius: 10px;
}}

QFrame#TopNavTrack QPushButton[navtab="true"] {{
    font-size: 14px;
    padding: 6px 10px;
    min-width: 0px;
    border: none;
    border-radius: 8px;
}}

QFrame#TopUnifiedBar QPushButton[primary="true"] {{
    background-color: {PALETTE["accent"]};
    color: #F4F9F9;
    border: none;
    border-radius: 9px;
    font-weight: 600;
    font-size: 14.5px;
    padding: 6px 18px;
}}

QFrame#TopUnifiedBar QPushButton[primary="true"]:hover {{
    background-color: {PALETTE["accent_hover"]};
}}

QFrame#TopUnifiedBar QPushButton[primary="true"]:pressed {{
    background-color: {PALETTE["accent_pressed"]};
}}

QFrame#InspectorNavTrack {{
    background-color: {PALETTE["well"]};
    border: none;
    border-radius: 8px;
}}

QFrame#InspectorNavTrack QPushButton[navtab="true"] {{
    font-size: 8pt;
    padding: 4px 2px;
    min-width: 0px;
    border-radius: 6px;
}}

QFrame#TopUnifiedBar QComboBox {{
    font-size: 8.3pt;
    padding: 2px 6px;
    min-height: 20px;
    background-color: {PALETTE["card"]};
}}

QFrame#TopUnifiedBar QComboBox:hover {{
    background-color: {PALETTE["surface"]};
}}

QPushButton[iconbtn="true"], QToolButton[iconbtn="true"] {{
    padding: 0px;
}}

QPushButton[primary="true"] {{
    background-color: {PALETTE["accent"]};
    color: #F4F9F9;
    border: 2px solid transparent;
    border-radius: 8px;
    font-weight: 600;
    padding: 6px 14px;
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
    border-radius: 8px;
}}

QPushButton[danger="true"]:hover {{
    background-color: {PALETTE["danger"]};
    color: #FFFFFF;
}}

QPushButton[pill="true"] {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text_muted"]};
    border: 2px solid transparent;
    border-radius: 13px;
    padding: 5px 14px;
    font-weight: 600;
}}

QPushButton[pill="true"]:hover {{
    background-color: {PALETTE["surface"]};
    color: {PALETTE["text"]};
}}

QPushButton[preset="true"] {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border-radius: 8px;
    padding: 6px 8px;
    min-width: 28px;
    font-size: 13px;
}}

QPushButton[preset="true"]:hover {{
    background-color: {PALETTE["surface_hover"]};
}}

QCheckBox {{
    spacing: 7px;
    color: {PALETTE["text"]};
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: none;
    background-color: {PALETTE["surface"]};
}}

QCheckBox::indicator:hover {{
    background-color: {PALETTE["surface_hover"]};
}}

QCheckBox::indicator:checked {{
    background-color: {PALETTE["accent"]};
}}

QSlider::groove:horizontal {{
    border: none;
    height: 3px;
    background: {PALETTE["surface"]};
    border-radius: 1px;
}}

QSlider::sub-page:horizontal {{
    background: {PALETTE["accent"]};
    border-radius: 1px;
}}

QSlider::handle:horizontal {{
    background: #F4F7FA;
    border: none;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 6px;
}}

QListWidget, QListView, QPlainTextEdit {{
    background-color: {PALETTE["well"]};
    color: {PALETTE["text"]};
    border: none;
    border-radius: 8px;
    padding: 3px;
    outline: 0px;
}}

QListWidget::item, QListView::item {{
    padding: 3px 7px;
    border-radius: 5px;
}}

QListWidget::item:hover, QListView::item:hover {{
    background-color: rgba(255, 255, 255, 0.05);
}}

QListWidget::item:selected, QListView::item:selected {{
    background-color: {PALETTE["accent_soft"]};
    color: {PALETTE["text"]};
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
    font-size: 8.5pt;
}}

QScrollArea, QWidget#TabScrollViewport, QWidget#TabScrollContent {{
    border: none;
    background-color: transparent;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 7px;
    margin: 2px 1px 2px 1px;
}}

QScrollBar::handle:vertical {{
    background: rgba(255, 255, 255, 0.14);
    min-height: 28px;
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
    height: 7px;
    margin: 1px 2px 1px 2px;
}}

QScrollBar::handle:horizontal {{
    background: rgba(255, 255, 255, 0.14);
    min-width: 28px;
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
    border: 1px solid {PALETTE["hairline_strong"]};
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 13px;
}}

QMenu {{
    background-color: {PALETTE["card"]};
    color: {PALETTE["text"]};
    border: 1px solid {PALETTE["hairline_strong"]};
    border-radius: 9px;
    padding: 5px;
    font-size: 13.5px;
}}

QMenu::item {{
    padding: 7px 16px;
    border-radius: 6px;
}}

QMenu::item:selected {{
    background-color: {PALETTE["accent_soft"]};
    color: {PALETTE["text"]};
}}

QMenu::separator {{
    height: 1px;
    background: {PALETTE["hairline"]};
    margin: 4px 8px;
}}
"""


def apply_native_dark_titlebar(window: Any, caption_hex: str = PALETTE["panel"]) -> bool:
    """Request dark native Windows 10/11 titlebar matching the unified top bar without changing window flags."""
    if sys.platform != "win32":
        return False
    if os.environ.get("QT_QPA_PLATFORM", "").lower() in ("offscreen", "minimal"):
        return False
    try:
        import ctypes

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
    except Exception:
        return False


def apply_studio_theme(app: Any) -> None:
    """Apply the borderless dark Fusion theme and stylesheet to ``QApplication``."""
    from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette

    app.setStyle("Fusion")

    installed_families = set(QFontDatabase.families())
    chosen_family = next(
        (fam for fam in ("Inter", "SF Pro Text", "Segoe UI Variable Text", "Segoe UI") if fam in installed_families),
        app.font().family(),
    )
    base_font = QFont(chosen_family)
    base_font.setPixelSize(14)
    base_font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    base_font.setHintingPreference(QFont.HintingPreference.PreferVerticalHinting)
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
    app.setStyleSheet(DARK_STYLESHEET)
