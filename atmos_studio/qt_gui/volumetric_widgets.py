"""Analyze-lens scientific views: the Polyhedra Distortion table, Volumetric Analysis (2D slice
heatmap, planar average / work function plot, grid arithmetic) and the Grid Arithmetic dialog.

Pure views: plots are drawn with ``QPainter`` (no matplotlib), widgets show precomputed core
results (``core.crystallography`` / ``core.volumetric_ops``) and emit plain values. The window
(``VolumetricAnalysisControllerMixin``) owns computation, state and file I/O. Borders are solid hex
colors, and only rounded widgets carry them.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QTransform,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.core.color_by import COLOR_BY_COLORMAPS, colormap_hex_array, format_colorbar_tick

from .cryst_widgets import _PANEL_QSS, _caption
from .edit_widgets import AMBER_BORDER, AMBER_TEXT, _action_button, _float_spin, _int_spin, _shrinkable
from .theme import PALETTE
from .widgets import HairlineSlider, SegmentedControl, StyledComboBox

NO_GRID_NOTE = "Load a volumetric grid (.cube, CHGCAR, LOCPOT, ELFCAR) in Structure › Isosurfaces to analyze it."
POLYHEDRA_TABLE_MAX_H = 200
POLYHEDRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Center", "Central atom: element + its index among the unit-cell atoms of that element"),
    ("CN", "Coordination number"),
    ("⟨l⟩ (Å)", "Mean central-atom–ligand bond length (Å)"),
    ("D", "Baur distortion index D = (1/n) Σ |lᵢ − ⟨l⟩| / ⟨l⟩"),
    ("⟨λ⟩", "Quadratic elongation (Robinson 1971); — when the shape has no regular reference"),
    ("σ²", "Bond-angle variance (deg²); — when the shape has no regular reference"),
    ("V (Å³)", "Polyhedron volume (convex hull, Å³)"),
    ("ECoN", "Effective coordination number (Hoppe 1979)"),
)
VOLUMETRIC_VIEWS: tuple[tuple[str, str], ...] = (
    ("slice", "2D Slice"),
    ("planar", "Planar / Φ"),
    ("arith", "Arithmetic"),
)
SLICE_PLANES: tuple[tuple[str, str], ...] = (
    ("a", "(100) ⊥ a"),
    ("b", "(010) ⊥ b"),
    ("c", "(001) ⊥ c"),
    ("hkl", "Miller (hkl)"),
)
PLANAR_AXES: tuple[tuple[str, str], ...] = (("a", "Along a"), ("b", "Along b"), ("c", "Along c"))
DEFAULT_SLICE_OFFSET = 0.5
OFFSET_SLIDER_STEPS = 1000
FERMI_UNSET = -100.0  # spin-box minimum shown as "unset" (no Fermi level, no Φ)
GRID_ARITHMETIC_PRESETS: tuple[tuple[str, str, tuple[float, float, float], int], ...] = (
    # key, label, weights (A, B, C), number of grids
    ("delta_rho", "Δρ = A − B − C", (1.0, -1.0, -1.0), 3),
    ("a_minus_b", "A − B", (1.0, -1.0, 0.0), 2),
    ("a_plus_b", "A + B", (1.0, 1.0, 0.0), 2),
    ("custom", "Custom weights", (1.0, -1.0, -1.0), 3),
)
GRID_FILE_FILTER = "Volumetric files (*.cube *.cub CHGCAR* CHG AECCAR* LOCPOT* ELFCAR* PARCHG*);;All files (*.*)"
PNG_EXPORT_SIZE = QSize(720, 480)
PNG_EXPORT_SCALE = 2.0

MACRO_CURVE_COLOR = "#C08497"  # dusty burgundy: macroscopic average
VACUUM_LINE_COLOR = "#8FB3D9"  # slate blue: vacuum level
FERMI_LINE_COLOR = "#B8C2CC"  # cool gray: Fermi level
AMBER_BG = "#231E15"

_ANALYSIS_QSS = _PANEL_QSS + (
    f"QTableWidget#PolyhedraTable {{ background-color: {PALETTE['well']}; color: {PALETTE['text']}; "
    f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 6px; gridline-color: {PALETTE['border_subtle']}; "
    f"font-size: 11px; }}"
    f"QTableWidget#PolyhedraTable::item:selected {{ background-color: {PALETTE['accent_pressed']}; color: {PALETTE['text']}; }}"
    f"QLabel#VolWarn {{ color: {AMBER_TEXT}; background-color: {AMBER_BG}; border: 1px solid {AMBER_BORDER}; "
    f"border-radius: 8px; padding: 1px 7px; }}"
)


def _note_label(text: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("CrystNote")
    lbl.setWordWrap(True)
    _shrinkable(lbl)
    return lbl


def _readout_label() -> QLabel:
    lbl = QLabel("")
    lbl.setObjectName("CrystReadout")
    lbl.setWordWrap(True)
    lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    _shrinkable(lbl)
    return lbl


def nice_ticks(lo: float, hi: float, max_ticks: int = 5) -> list[float]:
    """Round tick values (steps 1, 2, 2.5, 5 × 10^k) covering ``[lo, hi]``."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return []
    span = hi - lo
    if span <= 0.0:
        return [lo]
    raw = span / max(1, max_ticks - 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    step = 10.0 * mag
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if m * mag >= raw * (1.0 - 1e-9):
            step = m * mag
            break
    start = math.ceil(lo / step - 1e-9) * step
    n = int(math.floor((hi - start) / step + 1e-9))
    return [start + i * step for i in range(n + 1)]


def format_tick(value: float, ticks: Sequence[float]) -> str:
    """Tick label with just enough decimals to tell neighbouring ticks apart."""
    step = abs(ticks[1] - ticks[0]) if len(ticks) > 1 else abs(value) or 1.0
    decimals = max(0, -int(math.floor(math.log10(step) + 1e-9))) if step > 0 else 0
    # Steps like 2.5 or 0.25 need one more digit than their magnitude
    while decimals < 6 and abs(step * 10.0**decimals - round(step * 10.0**decimals)) > 1e-6:
        decimals += 1
    text = f"{value:.{decimals}f}"
    return "0" if text.strip("-0.") == "" else text


def _small_font(base: QFont, px: int = 10, *, bold: bool = False) -> QFont:
    f = QFont(base)
    f.setPixelSize(px)
    f.setBold(bold)
    return f


# ---------------------------------------------------------------------------
# QPainter plots
# ---------------------------------------------------------------------------


class _PainterPlot(QWidget):
    """A plot drawn by ``_paint(painter, rect)`` on screen and into PNG exports alike."""

    def __init__(self, height: int, placeholder: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(0)
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._placeholder = placeholder

    def has_data(self) -> bool:
        raise NotImplementedError

    def _paint(self, p: QPainter, rect: QRectF) -> None:
        raise NotImplementedError

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        try:
            self._paint(p, QRectF(self.rect()))
        finally:
            p.end()

    def render_image(self, size: QSize = PNG_EXPORT_SIZE, scale: float = PNG_EXPORT_SCALE) -> QImage:
        """Off-screen render at ``size`` logical pixels × ``scale`` (publication PNG)."""
        w, h = max(64, size.width()), max(64, size.height())
        img = QImage(int(round(w * scale)), int(round(h * scale)), QImage.Format.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(scale)
        img.fill(QColor(PALETTE["bg"]))
        p = QPainter(img)
        try:
            self._paint(p, QRectF(0.0, 0.0, float(w), float(h)))
        finally:
            p.end()
        return img

    def save_png(self, path: str | Path, size: QSize = PNG_EXPORT_SIZE) -> Path:
        if not self.has_data():
            raise ValueError("Nothing to export yet")
        out = Path(path).expanduser()
        if out.suffix.lower() != ".png":
            out = out.with_suffix(".png")
        if not self.render_image(size).save(str(out), "PNG"):
            raise OSError(f"Could not write {out}")
        return out

    def _frame(self, p: QPainter, rect: QRectF) -> QFontMetricsF:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(QPen(QColor(PALETTE["border_subtle"]), 1.0))
        p.setBrush(QColor(PALETTE["well"]))
        p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 6.0, 6.0)
        font = _small_font(self.font())
        p.setFont(font)
        return QFontMetricsF(font)

    def _paint_placeholder(self, p: QPainter, rect: QRectF) -> None:
        p.setPen(QColor(PALETTE["text_muted"]))
        p.drawText(
            rect.adjusted(12, 8, -12, -8),
            Qt.AlignmentFlag.AlignCenter.value | Qt.TextFlag.TextWordWrap.value,
            self._placeholder,
        )


class SliceHeatmapView(_PainterPlot):
    """2D slice heatmap: the sampled parallelogram drawn to scale, Å ticks on both edges and a colorbar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(236, "Pick a plane to preview the slice", parent)
        self._image: QImage | None = None
        self._slice: Any = None
        self._range = (0.0, 0.0)
        self._colormap = COLOR_BY_COLORMAPS[0]

    def has_data(self) -> bool:
        return self._image is not None

    def set_slice(self, slice_2d: Any, rgba: np.ndarray, *, vmin: float, vmax: float, colormap: str) -> None:
        """Show a ``VolumetricSlice2D`` rendered by ``render_slice_rgba`` (row 0 = top)."""
        arr = np.ascontiguousarray(rgba, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 4 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"expected a non-empty (H, W, 4) RGBA image, got shape {arr.shape}")
        h, w = int(arr.shape[0]), int(arr.shape[1])
        self._image = QImage(arr.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
        self._slice = slice_2d
        self._range = (float(vmin), float(vmax))
        self._colormap = str(colormap)
        self.update()

    def clear(self, placeholder: str | None = None) -> None:
        self._image = None
        self._slice = None
        if placeholder is not None:
            self._placeholder = placeholder
        self.update()

    def _paint(self, p: QPainter, rect: QRectF) -> None:
        fm = self._frame(p, rect)
        if self._image is None or self._slice is None:
            self._paint_placeholder(p, rect)
            return
        sl = self._slice
        lo, hi = self._range
        cb_ticks = nice_ticks(lo, hi, 5) if hi > lo else [lo]
        cb_labels = [format_colorbar_tick(v, lo, hi) for v in cb_ticks]
        cb_text_w = max([fm.horizontalAdvance(t) for t in cb_labels] + [fm.horizontalAdvance(str(sl.unit))])
        line_h = fm.height()
        left = max(fm.horizontalAdvance("00.0"), fm.horizontalAdvance(f"{float(sl.height_a):.1f}")) + 14.0
        right = 12.0 + 10.0 + 6.0 + cb_text_w + 8.0
        top = line_h + 12.0
        bottom = 2.0 * line_h + 12.0
        plot = QRectF(rect.left() + left, rect.top() + top, rect.width() - left - right, rect.height() - top - bottom)

        title = str(sl.plane_label)
        if sl.d_spacing is not None:
            title += f" · d = {float(sl.d_spacing):.3f} Å"
        p.setPen(QColor(PALETTE["text"]))
        p.drawText(
            QRectF(rect.left() + 10, rect.top() + 5, rect.width() - 20, line_h + 2),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            fm.elidedText(title, Qt.TextElideMode.ElideRight, rect.width() - 20),
        )
        if plot.width() < 24 or plot.height() < 24:
            return

        len_u, len_v = float(sl.width_a), float(sl.height_a)
        gamma = math.radians(float(sl.gamma_deg))
        vx, vy = len_v * math.cos(gamma), len_v * math.sin(gamma)
        x_lo, x_hi = min(0.0, vx), max(len_u, len_u + vx)
        if vy <= 1e-9 or x_hi - x_lo <= 1e-9:
            return
        scale = min(plot.width() / (x_hi - x_lo), plot.height() / vy)
        ox = plot.left() + (plot.width() - scale * (x_hi - x_lo)) / 2.0 - scale * x_lo
        oy = plot.bottom() - (plot.height() - scale * vy) / 2.0
        iw, ih = float(self._image.width()), float(self._image.height())
        xf = QTransform(
            scale * len_u / iw, 0.0,
            -scale * vx / ih, scale * vy / ih,
            ox + scale * vx, oy - scale * vy,
        )
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.setTransform(xf, True)
        p.drawImage(QRectF(0.0, 0.0, iw, ih), self._image)
        p.restore()

        o = QPointF(ox, oy)
        u_end = QPointF(ox + scale * len_u, oy)
        v_end = QPointF(ox + scale * vx, oy - scale * vy)
        p.setPen(QPen(QColor(PALETTE["border_strong"]), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPolygon(QPolygonF([o, u_end, QPointF(u_end.x() + scale * vx, v_end.y()), v_end]))

        tick_pen = QPen(QColor(PALETTE["text_muted"]), 1.0)
        p.setPen(tick_pen)
        u_ticks = nice_ticks(0.0, len_u, max(2, int(scale * len_u / 56.0)))
        for t in u_ticks:
            x = ox + scale * t
            p.drawLine(QPointF(x, oy), QPointF(x, oy + 4.0))
            lbl = format_tick(t, u_ticks)
            tw = fm.horizontalAdvance(lbl)
            p.drawText(QPointF(x - tw / 2.0, oy + 5.0 + fm.ascent()), lbl)
        v_ticks = nice_ticks(0.0, len_v, max(2, int(scale * len_v / 40.0)))
        cg, sg = math.cos(gamma), math.sin(gamma)
        for t in v_ticks:
            pt = QPointF(ox + scale * t * cg, oy - scale * t * sg)
            p.drawLine(pt, QPointF(pt.x() - 4.0, pt.y()))
            lbl = format_tick(t, v_ticks)
            tw = fm.horizontalAdvance(lbl)
            p.drawText(QPointF(pt.x() - 6.0 - tw, pt.y() + fm.ascent() / 2.0 - 1.0), lbl)
        u_name, v_name = (str(x) for x in sl.axis_labels)
        p.setPen(QColor(PALETTE["text"]))
        axis_caption = f"{u_name} → (Å)"
        p.drawText(
            QPointF(u_end.x() - fm.horizontalAdvance(axis_caption), oy + 7.0 + line_h + fm.ascent()),
            axis_caption,
        )
        p.drawText(QPointF(v_end.x() + 4.0, v_end.y() + fm.ascent()), f"↑ {v_name}")

        # Colorbar
        cb = QRectF(rect.right() - right + 12.0, plot.top() + line_h + 2.0, 10.0, plot.height() - line_h - 2.0)
        grad = QLinearGradient(cb.bottomLeft(), cb.topLeft())
        stops = colormap_hex_array(self._colormap, np.linspace(0.0, 1.0, 17))
        for k, hex_c in enumerate(stops):
            grad.setColorAt(k / (len(stops) - 1), QColor(hex_c))
        p.setPen(QPen(QColor(PALETTE["border_strong"]), 1.0))
        p.setBrush(grad)
        p.drawRect(cb)
        p.setPen(QColor(PALETTE["text_muted"]))
        p.drawText(QPointF(cb.left(), plot.top() + fm.ascent()), str(sl.unit))
        span = hi - lo
        for v, lbl in zip(cb_ticks, cb_labels):
            frac = (v - lo) / span if span > 0 else 0.5
            y = cb.bottom() - frac * cb.height()
            p.drawLine(QPointF(cb.right(), y), QPointF(cb.right() + 3.0, y))
            p.drawText(QPointF(cb.right() + 6.0, y + fm.ascent() / 2.0 - 1.0), lbl)


class PlanarProfileView(_PainterPlot):
    """Planar (and macroscopic) average along one axis with the vacuum window, V_vac, E_F and Φ."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(220, "Planar average appears here", parent)
        self._profile: Any = None
        self._work: Any = None
        self._axis_name = "c"

    def has_data(self) -> bool:
        return self._profile is not None

    def set_profile(self, profile: Any, work: Any, axis_name: str) -> None:
        """Show a ``PlanarAverageResult`` and its ``WorkFunctionResult`` (``work`` may be ``None``)."""
        self._profile = profile
        self._work = work
        self._axis_name = str(axis_name)
        self.update()

    def clear(self, placeholder: str | None = None) -> None:
        self._profile = None
        self._work = None
        if placeholder is not None:
            self._placeholder = placeholder
        self.update()

    def _paint(self, p: QPainter, rect: QRectF) -> None:
        fm = self._frame(p, rect)
        prof = self._profile
        if prof is None:
            self._paint_placeholder(p, rect)
            return
        z = np.asarray(prof.z_angstrom, dtype=np.float64)
        vals = np.asarray(prof.values, dtype=np.float64)
        macro = None if prof.macro_values is None else np.asarray(prof.macro_values, dtype=np.float64)
        work = self._work
        period = float(prof.height_a)
        series = [vals] + ([macro] if macro is not None else [])
        y_lo = float(min(np.nanmin(s) for s in series))
        y_hi = float(max(np.nanmax(s) for s in series))
        if work is not None and work.fermi_ev is not None:
            y_lo, y_hi = min(y_lo, float(work.fermi_ev)), max(y_hi, float(work.fermi_ev))
        if not (math.isfinite(y_lo) and math.isfinite(y_hi)):
            self._paint_placeholder(p, rect)
            return
        pad = 0.06 * (y_hi - y_lo) if y_hi > y_lo else max(1.0, abs(y_hi)) * 0.1
        y_lo, y_hi = y_lo - pad, y_hi + pad
        y_ticks = nice_ticks(y_lo, y_hi, 5)
        y_labels = [format_tick(v, y_ticks) for v in y_ticks]
        line_h = fm.height()
        left = max([fm.horizontalAdvance(t) for t in y_labels] + [fm.horizontalAdvance(str(prof.unit))]) + 14.0
        plot = QRectF(rect.left() + left, rect.top() + line_h + 12.0, rect.width() - left - 12.0, rect.height() - 3.0 * line_h - 28.0)
        if plot.width() < 24 or plot.height() < 24 or period <= 0.0:
            return

        def px(zv: float) -> float:
            return plot.left() + plot.width() * zv / period

        def py(v: float) -> float:
            return plot.bottom() - plot.height() * (v - y_lo) / (y_hi - y_lo)

        # Vacuum averaging window (may wrap around the period)
        if work is not None:
            band = QColor(PALETTE["accent"])
            band.setAlpha(52)
            lo_z, hi_z = (float(x) for x in work.vacuum_region_a)
            spans = [(lo_z, min(hi_z, period))]
            if hi_z > period:
                spans.append((0.0, hi_z - period))
            for a, b in spans:
                if b > a:
                    p.fillRect(QRectF(px(a), plot.top(), px(b) - px(a), plot.height()), band)

        grid_pen = QPen(QColor(PALETTE["border_subtle"]), 1.0)
        p.setPen(grid_pen)
        x_ticks = nice_ticks(0.0, period, max(2, int(plot.width() / 60.0)))
        for t in x_ticks:
            p.drawLine(QPointF(px(t), plot.top()), QPointF(px(t), plot.bottom()))
        for v in y_ticks:
            p.drawLine(QPointF(plot.left(), py(v)), QPointF(plot.right(), py(v)))
        p.setPen(QPen(QColor(PALETTE["border_strong"]), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(plot)

        p.setPen(QColor(PALETTE["text_muted"]))
        for t in x_ticks:
            lbl = format_tick(t, x_ticks)
            p.drawText(QPointF(px(t) - fm.horizontalAdvance(lbl) / 2.0, plot.bottom() + 4.0 + fm.ascent()), lbl)
        for v, lbl in zip(y_ticks, y_labels):
            p.drawText(QPointF(plot.left() - 5.0 - fm.horizontalAdvance(lbl), py(v) + fm.ascent() / 2.0 - 1.0), lbl)
        x_caption = f"z along {self._axis_name} (Å)"
        p.drawText(QPointF(plot.right() - fm.horizontalAdvance(x_caption), min(rect.bottom() - 4.0, plot.bottom() + 4.0 + line_h + fm.ascent())), x_caption)
        p.drawText(QPointF(rect.left() + 8.0, rect.top() + 6.0 + fm.ascent()), str(prof.unit))

        p.save()
        p.setClipRect(plot)
        self._curve(p, z, vals, px, py, QColor(PALETTE["accent_text"]), 1.3)
        if macro is not None:
            self._curve(p, z, macro, px, py, QColor(MACRO_CURVE_COLOR), 1.7)
        if work is not None:
            self._level(p, plot, py(float(work.vacuum_level_ev)), VACUUM_LINE_COLOR, Qt.PenStyle.DashLine, "V_vac", fm)
            if work.fermi_ev is not None:
                self._level(p, plot, py(float(work.fermi_ev)), FERMI_LINE_COLOR, Qt.PenStyle.DashDotLine, "E_F", fm)
        p.restore()

        # Legend (top-left) and Φ (top-right) above the plot frame (clipped so they never collide)
        x = plot.left() + 4.0
        y_text = rect.top() + 6.0 + fm.ascent()
        phi_text = ""
        phi_x = rect.right() - 10.0
        if work is not None and work.work_function_ev is not None:
            phi_text = f"Φ = {float(work.work_function_ev):.3f} eV"
            bold = _small_font(self.font(), 11, bold=True)
            phi_w = QFontMetricsF(bold).horizontalAdvance(phi_text)
            phi_x = rect.right() - 10.0 - phi_w
            p.setFont(bold)
            p.setPen(QColor(PALETTE["accent_text"]))
            p.drawText(QPointF(phi_x, y_text), phi_text)
            p.setFont(_small_font(self.font()))
        max_legend_x = (phi_x - 8.0) if phi_text else (rect.right() - 10.0)
        legend = [(PALETTE["accent_text"], "planar")]
        if macro is not None and prof.macro_window_a is not None:
            full_macro = f"macro {float(prof.macro_window_a):g} Å"
            # Switch to a shorter label if the full width would crowd the Φ readout
            est_w = (15.0 + fm.horizontalAdvance("planar") + 10.0) + (15.0 + fm.horizontalAdvance(full_macro))
            legend.append((MACRO_CURVE_COLOR, full_macro if (x + est_w) <= max_legend_x else "macro"))
        for col, text in legend:
            avail_text_w = max_legend_x - (x + 15.0)
            if avail_text_w < 16.0:
                break
            shown = fm.elidedText(text, Qt.TextElideMode.ElideRight, avail_text_w)
            p.setPen(QPen(QColor(col), 2.0))
            p.drawLine(QPointF(x, y_text - fm.ascent() / 3.0), QPointF(x + 12.0, y_text - fm.ascent() / 3.0))
            p.setPen(QColor(PALETTE["text_muted"]))
            p.drawText(QPointF(x + 15.0, y_text), shown)
            x += 15.0 + fm.horizontalAdvance(shown) + 10.0

    @staticmethod
    def _curve(p: QPainter, z: np.ndarray, vals: np.ndarray, px: Any, py: Any, color: QColor, width: float) -> None:
        path = QPainterPath()
        started = False
        for zv, v in zip(z.tolist(), vals.tolist()):
            if not math.isfinite(v):
                started = False
                continue
            pt = QPointF(px(zv), py(v))
            if started:
                path.lineTo(pt)
            else:
                path.moveTo(pt)
                started = True
        p.setPen(QPen(color, width))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

    @staticmethod
    def _level(p: QPainter, plot: QRectF, y: float, color: str, style: Qt.PenStyle, label: str, fm: QFontMetricsF) -> None:
        pen = QPen(QColor(color), 1.2)
        pen.setStyle(style)
        p.setPen(pen)
        p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        p.setPen(QColor(color))
        text_y = y - 3.0
        if text_y - fm.ascent() < plot.top() + 2.0:
            text_y = y + 2.0 + fm.ascent()
        if "_" in label:
            base, sub = label.split("_", 1)
            base_font = p.font()
            sub_font = QFont(base_font)
            sub_font.setPixelSize(max(7, round(max(9, base_font.pixelSize()) * 0.78)))
            sub_fm = QFontMetricsF(sub_font)
            total_w = fm.horizontalAdvance(base) + sub_fm.horizontalAdvance(sub)
            x0 = plot.right() - 4.0 - total_w
            p.drawText(QPointF(x0, text_y), base)
            p.setFont(sub_font)
            p.drawText(QPointF(x0 + fm.horizontalAdvance(base), text_y + 2.2), sub)
            p.setFont(base_font)
        else:
            p.drawText(QPointF(plot.right() - 4.0 - fm.horizontalAdvance(label), text_y), label)


# ---------------------------------------------------------------------------
# Polyhedra Distortion Inspector
# ---------------------------------------------------------------------------


def _fmt(value: float | None, digits: int) -> str:
    return "—" if value is None or not math.isfinite(float(value)) else f"{float(value):.{digits}f}"


def polyhedra_summary(results: Sequence[Any]) -> str:
    """``8 polyhedra · octahedron ×6, tetrahedron ×2``."""
    n = len(results)
    shapes = Counter(str(r.shape_label) for r in results)
    parts = [f"{shape} ×{cnt}" for shape, cnt in shapes.most_common(3)]
    head = f"{n} polyhedr{'a' if n != 1 else 'on'}"
    return head + (f" · {', '.join(parts)}" if parts else "")


class PolyhedraDistortionPanel(QWidget):
    """Summary, one row per coordination polyhedron, and CSV export."""

    polyhedron_selected = Signal(int)  # table row == results index
    export_csv_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PolyhedraDistortionPanel")
        self.setMinimumWidth(0)
        self.setStyleSheet(_ANALYSIS_QSS)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.lbl_summary = _readout_label()
        root.addWidget(self.lbl_summary)

        tbl = QTableWidget(0, len(POLYHEDRA_COLUMNS), self)
        tbl.setObjectName("PolyhedraTable")
        for c, (name, tip) in enumerate(POLYHEDRA_COLUMNS):
            item = QTableWidgetItem(name)
            item.setToolTip(tip)
            tbl.setHorizontalHeaderItem(c, item)
        tbl.verticalHeader().setVisible(False)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        tbl.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        tbl.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tbl.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        tbl.setWordWrap(False)
        tbl.setTextElideMode(Qt.TextElideMode.ElideRight)
        tbl.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        tbl.setToolTip("Click a row to select the polyhedron (center + ligands) in the viewport")
        hdr = tbl.horizontalHeader()
        hdr.setMinimumSectionSize(22)
        hdr.setStretchLastSection(False)
        hdr.setFont(_small_font(self.font(), 10))
        for c in range(len(POLYHEDRA_COLUMNS)):
            mode = QHeaderView.ResizeMode.ResizeToContents if c in (0, 1) else QHeaderView.ResizeMode.Stretch
            hdr.setSectionResizeMode(c, mode)
        tbl.verticalHeader().setDefaultSectionSize(21)
        tbl.setMaximumHeight(POLYHEDRA_TABLE_MAX_H)
        tbl.setMinimumWidth(0)
        tbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        tbl.cellClicked.connect(lambda row, _col: self.polyhedron_selected.emit(int(row)))
        self.table = tbl
        root.addWidget(tbl)

        self.btn_export_csv = _action_button(
            "Export CSV...", "Save every polyhedron's metrics (bond lengths, D, ⟨λ⟩, σ², V, ECoN) as CSV", tonal=False
        )
        self.btn_export_csv.clicked.connect(self.export_csv_requested.emit)
        root.addWidget(self.btn_export_csv)

        self.lbl_note = _note_label()
        root.addWidget(self.lbl_note)
        self.set_unavailable("Load a crystal structure to inspect its coordination polyhedra.")

    def set_results(self, labels: Sequence[str], results: Sequence[Any]) -> None:
        """Show ``PolyhedronMetrics`` rows; ``labels[i]`` names the center of ``results[i]`` (e.g. ``Mn1``)."""
        if not results:
            self.set_unavailable("No coordination polyhedra with the current centers, ligands and bond rules.")
            return
        tbl = self.table
        tbl.setUpdatesEnabled(False)
        tbl.clearSelection()
        tbl.setRowCount(len(results))
        for r, (label, m) in enumerate(zip(labels, results)):
            cells = (
                str(label),
                str(int(m.cn)),
                _fmt(m.mean_bond_length, 3),
                _fmt(m.distortion_index, 4),
                _fmt(m.quadratic_elongation, 3),
                _fmt(m.bond_angle_variance, 1),
                _fmt(m.volume, 2),
                _fmt(m.econ, 2),
            )
            lig = "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(Counter(m.ligand_symbols).items()))
            tip = (
                f"{label}: {m.shape_label} {m.center_symbol}{lig} · CN {int(m.cn)} · "
                f"l = {float(m.min_bond_length):.3f}–{float(m.max_bond_length):.3f} Å"
            )
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(
                    Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignLeft if c == 0 else Qt.AlignmentFlag.AlignRight)
                )
                item.setToolTip(tip)
                tbl.setItem(r, c, item)
        tbl.setUpdatesEnabled(True)
        self.lbl_summary.setText(polyhedra_summary(results))
        self.lbl_summary.setVisible(True)
        tbl.setVisible(True)
        self.btn_export_csv.setVisible(True)
        self.btn_export_csv.setEnabled(True)
        self.lbl_note.setVisible(False)

    def set_unavailable(self, note: str) -> None:
        """Calm muted note instead of the table (no crystal, no polyhedra, or analysis deferred)."""
        self.table.setRowCount(0)
        self.table.setVisible(False)
        self.lbl_summary.setVisible(False)
        self.btn_export_csv.setVisible(False)
        self.lbl_note.setText(note)
        self.lbl_note.setVisible(True)


# ---------------------------------------------------------------------------
# Volumetric Analysis
# ---------------------------------------------------------------------------


class VolumetricAnalysisPanel(QWidget):
    """Grid summary and three sub-views: 2D Slice, Planar Avg / Φ and Grid Arithmetic."""

    view_changed = Signal(str)
    slice_changed = Signal()
    planar_changed = Signal()
    save_slice_png_requested = Signal()
    save_profile_png_requested = Signal()
    export_profile_csv_requested = Signal()
    arithmetic_requested = Signal()
    save_arithmetic_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("VolumetricAnalysisPanel")
        self.setMinimumWidth(0)
        self.setStyleSheet(_ANALYSIS_QSS)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.lbl_grid = QLabel("")
        self.lbl_grid.setObjectName("CrystValue")
        _shrinkable(self.lbl_grid)
        root.addWidget(self.lbl_grid)

        self.seg_view = SegmentedControl(list(VOLUMETRIC_VIEWS))
        self.seg_view.setMinimumWidth(0)
        self.seg_view.currentTextChanged.connect(self._on_view_changed)
        root.addWidget(self.seg_view)

        self.page_slice = self._build_slice_page()
        self.page_planar = self._build_planar_page()
        self.page_arith = self._build_arith_page()
        self._pages = {"slice": self.page_slice, "planar": self.page_planar, "arith": self.page_arith}
        for page in self._pages.values():
            root.addWidget(page)

        self.lbl_note = _note_label(NO_GRID_NOTE)
        root.addWidget(self.lbl_note)
        self._has_grid = False
        self.set_grid(None)

    # -- pages --

    def _build_slice_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(5)

        plane_row = QHBoxLayout()
        plane_row.setSpacing(4)
        self.combo_slice_plane = StyledComboBox()
        self.combo_slice_plane.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_slice_plane.setMinimumContentsLength(6)
        for key, label in SLICE_PLANES:
            self.combo_slice_plane.addItem(label, key)
        self.combo_slice_plane.setCurrentIndex(2)
        self.combo_slice_plane.setToolTip("Lattice plane of the cross section (Miller indices refer to the grid cell)")
        _shrinkable(self.combo_slice_plane)
        self.combo_slice_plane.currentIndexChanged.connect(self._on_slice_plane_changed)
        self.combo_colormap = StyledComboBox()
        self.combo_colormap.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_colormap.setMinimumContentsLength(6)
        for name in COLOR_BY_COLORMAPS:
            self.combo_colormap.addItem(name, name)
        self.combo_colormap.setToolTip("Perceptually uniform scientific colormap (coolwarm / teal_burgundy for signed fields)")
        _shrinkable(self.combo_colormap)
        self.combo_colormap.currentIndexChanged.connect(lambda _i: self.slice_changed.emit())
        plane_row.addWidget(self.combo_slice_plane, 3)
        plane_row.addWidget(self.combo_colormap, 2)
        lay.addLayout(plane_row)

        self.hkl_row = QWidget(page)
        hkl_lay = QHBoxLayout(self.hkl_row)
        hkl_lay.setContentsMargins(0, 0, 0, 0)
        hkl_lay.setSpacing(4)
        self.spin_slice_h, self.spin_slice_k, self.spin_slice_l = (
            _int_spin(-9, 9, v, f"Miller index {n}") for n, v in zip("hkl", (1, 1, 1))
        )
        for n, sp in zip("hkl", (self.spin_slice_h, self.spin_slice_k, self.spin_slice_l)):
            hkl_lay.addWidget(_caption(n))
            hkl_lay.addWidget(sp, 1)
            sp.valueChanged.connect(lambda _v: self.slice_changed.emit())
        lay.addWidget(self.hkl_row)

        off_row = QHBoxLayout()
        off_row.setSpacing(4)
        self.slider_slice_offset = HairlineSlider(
            Qt.Orientation.Horizontal, int(round(DEFAULT_SLICE_OFFSET * OFFSET_SLIDER_STEPS))
        )
        self.slider_slice_offset.setRange(0, OFFSET_SLIDER_STEPS)
        self.slider_slice_offset.setValue(int(round(DEFAULT_SLICE_OFFSET * OFFSET_SLIDER_STEPS)))
        self.slider_slice_offset.setMinimumWidth(0)
        self.slider_slice_offset.valueChanged.connect(self._on_offset_slider)
        self.spin_slice_offset = _float_spin(0.0, 1.0, DEFAULT_SLICE_OFFSET, 0.01, 3)
        self.spin_slice_offset.valueChanged.connect(self._on_offset_spin)
        off_row.addWidget(_caption("Offset"))
        off_row.addWidget(self.slider_slice_offset, 3)
        off_row.addWidget(self.spin_slice_offset, 2)
        lay.addLayout(off_row)

        self.chk_symmetric = QCheckBox("Symmetric ±max (signed fields)")
        self.chk_symmetric.setToolTip("Center the color range on zero: [−m, m] with m = max(|min|, |max|)")
        self.chk_symmetric.toggled.connect(lambda _c: self.slice_changed.emit())
        lay.addWidget(self.chk_symmetric)

        self.slice_view = SliceHeatmapView(page)
        lay.addWidget(self.slice_view)
        self.lbl_slice_info = _readout_label()
        lay.addWidget(self.lbl_slice_info)
        self.btn_save_slice_png = _action_button("Save PNG...", "Save the slice with its axes and colorbar as a PNG", tonal=False)
        self.btn_save_slice_png.clicked.connect(self.save_slice_png_requested.emit)
        lay.addWidget(self.btn_save_slice_png)
        self._sync_slice_mode()
        return page

    def _build_planar_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(5)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        self.combo_planar_axis = StyledComboBox()
        self.combo_planar_axis.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_planar_axis.setMinimumContentsLength(6)
        for key, label in PLANAR_AXES:
            self.combo_planar_axis.addItem(label, key)
        self.combo_planar_axis.setCurrentIndex(2)
        self.combo_planar_axis.setToolTip("Average over the two other axes (c for a slab with vacuum along z)")
        _shrinkable(self.combo_planar_axis)
        self.combo_planar_axis.currentIndexChanged.connect(lambda _i: self.planar_changed.emit())
        self.spin_macro = _float_spin(0.0, 50.0, 0.0, 0.1, 2, " Å")
        self.spin_macro.setSpecialValueText("off")
        self.spin_macro.setToolTip("Macroscopic (Baldereschi) average window in Å; set it to the interlayer spacing (0 = off)")
        self.spin_macro.valueChanged.connect(lambda _v: self.planar_changed.emit())
        self.spin_fermi = _float_spin(FERMI_UNSET, 100.0, FERMI_UNSET, 0.01, 4, " eV")
        self.spin_fermi.setSpecialValueText("unset")
        self.spin_fermi.setToolTip("Fermi energy E_F (eV, e.g. -0.35 from OUTCAR); Φ = V_vac − E_F. 'unset' leaves Φ uncomputed")
        self.spin_fermi.valueChanged.connect(lambda _v: self.planar_changed.emit())
        lbl_ef = _caption("E<sub>F</sub>")
        lbl_ef.setTextFormat(Qt.TextFormat.RichText)
        lbl_ef.setToolTip("Fermi energy (eV)")
        grid.addWidget(_caption("Axis"), 0, 0)
        grid.addWidget(self.combo_planar_axis, 0, 1, 1, 3)
        grid.addWidget(_caption("Macro"), 1, 0)
        grid.addWidget(self.spin_macro, 1, 1)
        grid.addWidget(lbl_ef, 1, 2)
        grid.addWidget(self.spin_fermi, 1, 3)
        lay.addLayout(grid)

        self.profile_view = PlanarProfileView(page)
        lay.addWidget(self.profile_view)
        self.lbl_phi = _readout_label()
        lay.addWidget(self.lbl_phi)
        self.lbl_warn = QLabel("")
        self.lbl_warn.setObjectName("VolWarn")
        self.lbl_warn.setVisible(False)
        warn_row = QHBoxLayout()
        warn_row.setContentsMargins(0, 0, 0, 0)
        warn_row.addWidget(self.lbl_warn)
        warn_row.addStretch(1)
        lay.addLayout(warn_row)
        self.lbl_warn_detail = _note_label()
        self.lbl_warn_detail.setVisible(False)
        lay.addWidget(self.lbl_warn_detail)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.btn_export_profile_csv = _action_button("Export CSV...", "Save z, planar and macroscopic averages as CSV", tonal=False)
        self.btn_save_profile_png = _action_button("Save PNG...", "Save the profile plot as a PNG", tonal=False)
        self.btn_export_profile_csv.clicked.connect(self.export_profile_csv_requested.emit)
        self.btn_save_profile_png.clicked.connect(self.save_profile_png_requested.emit)
        btn_row.addWidget(self.btn_export_profile_csv, 1)
        btn_row.addWidget(self.btn_save_profile_png, 1)
        lay.addLayout(btn_row)
        return page

    def _build_arith_page(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 2, 0, 0)
        lay.setSpacing(5)
        lay.addWidget(
            _note_label("Combine grids on the same cell and mesh, e.g. Δρ = ρ(AB) − ρ(A) − ρ(B); the result shows as ± isosurfaces.")
        )
        self.btn_arithmetic = _action_button(
            "Grid Arithmetic (A − B − C)...", "Pick 2–3 volumetric files and weights (A defaults to the current grid)"
        )
        self.btn_arithmetic.clicked.connect(self.arithmetic_requested.emit)
        lay.addWidget(self.btn_arithmetic)
        self.lbl_arith_result = _readout_label()
        lay.addWidget(self.lbl_arith_result)
        self.btn_save_arith = _action_button(
            "Save .cube / CHGCAR...", "Write the combined grid as a Gaussian cube or VASP CHGCAR", tonal=False
        )
        self.btn_save_arith.clicked.connect(self.save_arithmetic_requested.emit)
        lay.addWidget(self.btn_save_arith)
        self.set_arithmetic_result("")
        return page

    # -- slice controls --

    def _on_slice_plane_changed(self, _index: int) -> None:
        self._sync_slice_mode()
        self.slice_changed.emit()

    def _sync_slice_mode(self) -> None:
        hkl_mode = self.combo_slice_plane.currentData() == "hkl"
        self.hkl_row.setVisible(hkl_mode)
        self.spin_slice_offset.setToolTip(
            "Plane position h·u + k·v + l·w = offset in units of d_hkl (0–1 covers every distinct plane of a reduced (hkl))"
            if hkl_mode
            else "Fractional coordinate of the plane along the chosen axis"
        )

    def _on_offset_slider(self, value: int) -> None:
        self.spin_slice_offset.blockSignals(True)
        self.spin_slice_offset.setValue(int(value) / OFFSET_SLIDER_STEPS)
        self.spin_slice_offset.blockSignals(False)
        self.slice_changed.emit()

    def _on_offset_spin(self, value: float) -> None:
        self.slider_slice_offset.blockSignals(True)
        self.slider_slice_offset.setValue(int(round(float(value) * OFFSET_SLIDER_STEPS)))
        self.slider_slice_offset.blockSignals(False)
        self.slice_changed.emit()

    def slice_params(self) -> dict[str, Any]:
        plane = str(self.combo_slice_plane.currentData())
        return {
            "axis": None if plane == "hkl" else plane,
            "hkl": [int(self.spin_slice_h.value()), int(self.spin_slice_k.value()), int(self.spin_slice_l.value())]
            if plane == "hkl"
            else None,
            "offset": float(self.spin_slice_offset.value()),
            "colormap": str(self.combo_colormap.currentData()),
            "symmetric": bool(self.chk_symmetric.isChecked()),
        }

    def set_slice_params(
        self,
        *,
        axis: str | None = None,
        hkl: Sequence[int] | None = None,
        offset: float | None = None,
        colormap: str | None = None,
        symmetric: bool | None = None,
    ) -> None:
        """Set slice controls programmatically (one ``slice_changed`` afterwards)."""
        widgets = (
            self.combo_slice_plane, self.spin_slice_h, self.spin_slice_k, self.spin_slice_l,
            self.slider_slice_offset, self.spin_slice_offset, self.combo_colormap, self.chk_symmetric,
        )
        prev = [w.blockSignals(True) for w in widgets]
        try:
            if hkl is not None:
                self.combo_slice_plane.setCurrentIndex(self.combo_slice_plane.findData("hkl"))
                for sp, v in zip((self.spin_slice_h, self.spin_slice_k, self.spin_slice_l), hkl):
                    sp.setValue(int(v))
            elif axis is not None:
                idx = self.combo_slice_plane.findData(str(axis).strip().lower())
                if idx < 0:
                    raise ValueError(f"axis must be 'a', 'b' or 'c', got {axis!r}")
                self.combo_slice_plane.setCurrentIndex(idx)
            if offset is not None:
                self.spin_slice_offset.setValue(float(offset))
                self.slider_slice_offset.setValue(int(round(float(offset) * OFFSET_SLIDER_STEPS)))
            if colormap is not None:
                idx = self.combo_colormap.findData(str(colormap).strip().lower())
                if idx < 0:
                    raise ValueError(f"Unknown colormap {colormap!r}; expected one of {list(COLOR_BY_COLORMAPS)}")
                self.combo_colormap.setCurrentIndex(idx)
            if symmetric is not None:
                self.chk_symmetric.setChecked(bool(symmetric))
        finally:
            for w, p in zip(widgets, prev):
                w.blockSignals(p)
        self._sync_slice_mode()
        self.slice_changed.emit()

    def set_slice_info(self, text: str) -> None:
        self.lbl_slice_info.setText(text)
        self.lbl_slice_info.setVisible(bool(text))
        self.btn_save_slice_png.setEnabled(self.slice_view.has_data())

    # -- planar controls --

    def planar_params(self) -> dict[str, Any]:
        macro = float(self.spin_macro.value())
        fermi = float(self.spin_fermi.value())
        return {
            "axis": str(self.combo_planar_axis.currentData()),
            "macro_window_a": macro if macro > 0.0 else None,
            "fermi_ev": None if fermi <= FERMI_UNSET else fermi,
        }

    def set_planar_params(
        self,
        *,
        axis: str | None = None,
        macro_window_a: float | None = None,
        fermi_ev: float | None = None,
    ) -> None:
        """Set planar-average controls (``0`` window = off); one ``planar_changed`` afterwards."""
        widgets = (self.combo_planar_axis, self.spin_macro, self.spin_fermi)
        prev = [w.blockSignals(True) for w in widgets]
        try:
            if axis is not None:
                idx = self.combo_planar_axis.findData(str(axis).strip().lower())
                if idx < 0:
                    raise ValueError(f"axis must be 'a', 'b' or 'c', got {axis!r}")
                self.combo_planar_axis.setCurrentIndex(idx)
            if macro_window_a is not None:
                self.spin_macro.setValue(float(macro_window_a))
            if fermi_ev is not None:
                self.spin_fermi.setValue(float(fermi_ev))
        finally:
            for w, p in zip(widgets, prev):
                w.blockSignals(p)
        self.planar_changed.emit()

    def set_planar_readout(self, text: str, warnings: Sequence[str]) -> None:
        self.lbl_phi.setText(text)
        self.lbl_phi.setVisible(bool(text))
        notes = [str(w) for w in warnings if str(w).strip()]
        self.lbl_warn.setText(f"⚠ {len(notes)} warning{'s' if len(notes) != 1 else ''}")
        self.lbl_warn.setToolTip("\n".join(notes))
        self.lbl_warn.setVisible(bool(notes))
        self.lbl_warn_detail.setText(" ".join(notes))
        self.lbl_warn_detail.setVisible(bool(notes))
        has = self.profile_view.has_data()
        self.btn_export_profile_csv.setEnabled(has)
        self.btn_save_profile_png.setEnabled(has)

    # -- arithmetic --

    def set_arithmetic_result(self, text: str) -> None:
        self.lbl_arith_result.setText(text)
        self.lbl_arith_result.setVisible(bool(text))
        self.btn_save_arith.setEnabled(bool(text))

    # -- grid & view --

    def current_view(self) -> str:
        return self.seg_view.currentText()

    def set_current_view(self, key: str) -> None:
        if self.seg_view.findText(str(key)) < 0:
            raise ValueError(f"view must be one of {[k for k, _ in VOLUMETRIC_VIEWS]}, got {key!r}")
        self.seg_view.setCurrentText(str(key))
        self._sync_pages()

    def _on_view_changed(self, key: str) -> None:
        self._sync_pages()
        self.view_changed.emit(str(key))

    def _sync_pages(self) -> None:
        cur = self.current_view()
        for key, page in self._pages.items():
            page.setVisible(self._has_grid and key == cur)

    def has_grid(self) -> bool:
        return self._has_grid

    def set_grid(self, summary: str | None, tooltip: str = "") -> None:
        """``summary`` like ``LOCPOT · 48×48×240 · eV``; ``None`` shows the muted no-grid note."""
        self._has_grid = summary is not None
        self.lbl_grid.setText(summary or "")
        self.lbl_grid.setToolTip(tooltip)
        self.lbl_grid.setVisible(self._has_grid)
        self.seg_view.setVisible(self._has_grid)
        self.lbl_note.setVisible(not self._has_grid)
        if not self._has_grid:
            self.slice_view.clear()
            self.profile_view.clear()
            self.set_slice_info("")
            self.set_planar_readout("", [])
        self._sync_pages()


# ---------------------------------------------------------------------------
# Grid Arithmetic dialog
# ---------------------------------------------------------------------------


class _GridRow(QWidget):
    """``A  [file name]  Browse...  × weight``."""

    def __init__(self, letter: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.letter = letter
        self.path = ""
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        name = QLabel(letter)
        name.setObjectName("GridLetter")
        name.setFixedWidth(14)
        self.lbl_path = QLabel("No file")
        self.lbl_path.setObjectName("GridPath")
        _shrinkable(self.lbl_path)
        self.btn_browse = QPushButton("Browse...")
        self.btn_browse.setProperty("compact", "true")
        self.btn_browse.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_browse.clicked.connect(self._browse)
        self.spin_weight = _float_spin(-10.0, 10.0, 1.0, 0.1, 3)
        self.spin_weight.setToolTip(f"Weight of grid {letter}")
        self.spin_weight.setFixedWidth(76)
        lay.addWidget(name)
        lay.addWidget(self.lbl_path, 1)
        lay.addWidget(self.btn_browse)
        lay.addWidget(_caption("×"))
        lay.addWidget(self.spin_weight)

    def set_path(self, path: str) -> None:
        self.path = str(path or "")
        self.lbl_path.setText(Path(self.path).name if self.path else "No file")
        self.lbl_path.setToolTip(self.path)

    def _browse(self) -> None:
        start = str(Path(self.path).parent) if self.path else ""
        path, _ = QFileDialog.getOpenFileName(self, f"Select Grid {self.letter}", start, GRID_FILE_FILTER)
        if path:
            self.set_path(path)


class GridArithmeticDialog(QDialog):
    """Pick 2–3 grids and a preset (``Δρ = A − B − C``, ``A − B``, ``A + B``) or custom weights.

    Emits ``compute_requested({"paths", "weights", "label"})``; the window computes and either
    closes the dialog (``accept``) or reports the problem with ``show_error``.
    """

    compute_requested = Signal(object)

    def __init__(self, default_a: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("GridArithmeticDialog")
        self.setWindowTitle("Grid Arithmetic")
        self.setMinimumWidth(460)
        self.setStyleSheet(
            f"QDialog#GridArithmeticDialog {{ background-color: {PALETTE['panel']}; }}"
            f"QLabel#GridLetter {{ color: {PALETTE['accent_text']}; font-weight: 600; }}"
            f"QLabel#GridPath {{ background-color: {PALETTE['well']}; color: {PALETTE['text']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 6px; padding: 3px 6px; }}"
            f"QLabel#CrystCaption {{ color: {PALETTE['text_muted']}; }}"
            f"QLabel#GridError {{ color: {PALETTE['danger']}; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(9)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_row.addWidget(_caption("Operation"))
        self.combo_preset = StyledComboBox()
        self.combo_preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_preset.setMinimumContentsLength(8)
        for key, label, _w, _n in GRID_ARITHMETIC_PRESETS:
            self.combo_preset.addItem(label, key)
        self.combo_preset.currentIndexChanged.connect(self._apply_preset)
        preset_row.addWidget(self.combo_preset, 1)
        lay.addLayout(preset_row)

        self.rows = [_GridRow(letter, self) for letter in "ABC"]
        for row in self.rows:
            lay.addWidget(row)
        self.rows[0].set_path(default_a)

        hint = QLabel("All grids must share the cell, origin and mesh. Values combine in grid A's normalization.")
        hint.setObjectName("CrystCaption")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.lbl_error = QLabel("")
        self.lbl_error.setObjectName("GridError")
        self.lbl_error.setWordWrap(True)
        self.lbl_error.hide()
        lay.addWidget(self.lbl_error)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setProperty("ghost", "true")
        self.btn_cancel.clicked.connect(self.reject)
        self.btn_compute = QPushButton("Compute")
        self.btn_compute.setProperty("tonal", "true")
        self.btn_compute.setDefault(True)
        self.btn_compute.clicked.connect(self._emit_compute)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_compute)
        lay.addLayout(btn_row)
        self._apply_preset()

    def preset_key(self) -> str:
        return str(self.combo_preset.currentData())

    def set_preset(self, key: str) -> None:
        idx = self.combo_preset.findData(str(key))
        if idx < 0:
            raise ValueError(f"preset must be one of {[k for k, *_ in GRID_ARITHMETIC_PRESETS]}, got {key!r}")
        self.combo_preset.setCurrentIndex(idx)
        self._apply_preset()

    def set_paths(self, paths: Sequence[str]) -> None:
        for row, path in zip(self.rows, paths):
            row.set_path(str(path))

    def set_weights(self, weights: Sequence[float]) -> None:
        """Switch to custom weights and set them (A, B[, C])."""
        self.set_preset("custom")
        for row, w in zip(self.rows, weights):
            row.spin_weight.setValue(float(w))
        if len(weights) < len(self.rows):
            for row in self.rows[len(weights) :]:
                row.spin_weight.setValue(0.0)

    def _apply_preset(self, *_args: Any) -> None:
        key = self.preset_key()
        _k, _label, weights, n_grids = next(p for p in GRID_ARITHMETIC_PRESETS if p[0] == key)
        custom = key == "custom"
        for i, row in enumerate(self.rows):
            row.setVisible(i < n_grids)
            row.spin_weight.setEnabled(custom)
            if not custom:
                row.spin_weight.setValue(weights[i])
        self.lbl_error.hide()

    def request(self) -> dict[str, Any]:
        """``{"paths": [...], "weights": [...], "label": str}`` for the active rows."""
        key = self.preset_key()
        n_grids = next(p[3] for p in GRID_ARITHMETIC_PRESETS if p[0] == key)
        rows = self.rows[:n_grids]
        if key == "custom" and len(rows) == 3 and not rows[2].path and abs(float(rows[2].spin_weight.value())) < 1e-12:
            rows = rows[:2]
        label = "combined" if key == "custom" else key
        return {
            "paths": [r.path for r in rows],
            "weights": [float(r.spin_weight.value()) for r in rows],
            "label": label,
        }

    def show_error(self, text: str) -> None:
        self.lbl_error.setText(text)
        self.lbl_error.setVisible(bool(text))

    def _emit_compute(self) -> None:
        req = self.request()
        missing = [r.letter for r in self.rows[: len(req["paths"])] if not r.path]
        if missing:
            self.show_error(f"Choose a file for grid {', '.join(missing)}")
            return
        self.lbl_error.hide()
        self.compute_requested.emit(req)
