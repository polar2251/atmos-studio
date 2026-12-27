"""Zero-dependency QPainter scientific chart widget for ATMOS Studio's Data Drawer.

Supports two interactive modes:
- ``line``: multi-series curves (RDF, MSD, NEB barrier with callouts, time series) with hover
  crosshair readout and click-to-jump frame selection (``frame_clicked``).
- ``bar``: interactive histogram / category bars (CN histogram, a-CNA distribution, |Δr|) where
  clicking or dragging across bars brushes those exact atoms into the 3D viewport selection
  (emitted once on mouse release via ``atoms_brushed`` so dragging never floods undo history).

Exports quoted CSV, high-DPI publication PNG, and pure-Python vector SVG (with markers, legend,
and annotation badge) without requiring ``QtSvg`` or ``matplotlib``.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import html
import io
import math
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.qt_gui.theme import PALETTE, apply_tabular_nums

# Calm academic series palette (no orange+navy clashing)
SERIES_COLORS: tuple[str, ...] = (
    "#5CD2C8",  # seafoam teal
    "#62B8D6",  # slate blue
    "#8FB996",  # forest sage
    "#C96F7A",  # muted burgundy
    "#B68FD4",  # cool lavender
    "#C4B47C",  # muted sand
)

_LIGHT_THEME: dict[str, str] = {
    "well": "#FFFFFF",
    "panel": "#FAFBFC",
    "border": "#E2E8F0",
    "border_strong": "#94A3B8",
    "border_accent": "#0F766E",
    "card": "#F0FDFA",
    "text": "#1E293B",
    "text_muted": "#475569",
    "accent_text": "#0F766E",
    "accent_ring": "#0D9488",
}


@dataclass(frozen=True)
class PlotSeries:
    """One curve (or marker-only point series when ``line=False``) in a ``line`` plot."""

    label: str
    x: np.ndarray
    y: np.ndarray
    color: str = SERIES_COLORS[0]
    dashed: bool = False
    markers: bool = False
    line: bool = True
    frame_indices: tuple[int, ...] | None = None


@dataclass(frozen=True)
class BarBin:
    """One interactive bar in a ``bar`` histogram."""

    label: str
    value: float
    atoms: tuple[int, ...] = ()
    color: str = SERIES_COLORS[0]


@dataclass
class PlotSpec:
    """Complete immutable-style description of a chart displayed by :class:`ScientificPlotWidget`."""

    kind: str  # "line" or "bar"
    title: str
    x_label: str
    y_label: str
    subtitle: str = ""
    series: tuple[PlotSeries, ...] = ()
    bars: tuple[BarBin, ...] = ()
    annotation: str = ""
    csv_header: tuple[str, ...] = ()
    csv_rows: tuple[tuple[Any, ...], ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0, 1.0]
    if abs(hi - lo) <= 1e-12:
        hi = lo + 1.0
    span = hi - lo
    raw_step = span / max(2, count - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = mag * (1.0 if norm <= 1.5 else (2.0 if norm <= 3.5 else (5.0 if norm <= 7.5 else 10.0)))
    start = math.ceil(lo / step - 1e-9) * step
    ticks: list[float] = []
    v = start
    while v <= hi + 1e-9 * step and len(ticks) < 16:
        ticks.append(0.0 if abs(v) < 1e-12 * step else v)
        v += step
    return ticks or [lo, hi]


def _fmt_tick(val: float) -> str:
    av = abs(val)
    if av == 0.0:
        return "0"
    if av >= 1e4 or (0.0 < av < 1e-2):
        return f"{val:.1e}"
    return f"{val:.3g}"


class ScientificPlotWidget(QWidget):
    """Interactive QPainter chart supporting bar brushing, frame jump, crosshair, and CSV/PNG/SVG export."""

    atoms_brushed = Signal(list)  # list[int] unit atom indices (emitted once on release)
    frame_clicked = Signal(int)  # frame index
    playhead_clicked = Signal(int)  # alias emitted alongside frame_clicked

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ScientificPlotWidget")
        self.setMinimumHeight(60)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._spec: PlotSpec | None = None
        self._brushed_bars: set[int] = set()
        self._drag_start_bar: int | None = None
        self._brush_pending: bool = False
        self._hover_pos: QPointF | None = None
        self._bar_rects: list[QRectF] = []
        self._plot_rect = QRectF()
        self._x_bounds = (0.0, 1.0)
        self._y_bounds = (0.0, 1.0)
        self._view_x: tuple[float, float] | None = None
        self._view_y: tuple[float, float] | None = None
        self._pan_anchor_px: QPointF | None = None
        self._pan_start_x: tuple[float, float] | None = None
        self._pan_start_y: tuple[float, float] | None = None
        self._pan_moved: bool = False
        self._press_frame_candidate: int | None = None
        self._spec_rev: int = 0
        self._backing_pixmap: QPixmap | None = None
        self._backing_cache_key: tuple[Any, ...] | None = None
        self._playhead_frame: int | None = None
        self._playhead_x_map: dict[int, float] = {}

    def _invalidate_cache(self) -> None:
        self._backing_pixmap = None
        self._backing_cache_key = None

    @property
    def spec(self) -> PlotSpec | None:
        return self._spec

    @property
    def is_zoomed(self) -> bool:
        return self._view_x is not None or self._view_y is not None

    def set_plot(self, spec: PlotSpec | None) -> None:
        self._spec = spec
        self._spec_rev += 1
        self._brushed_bars.clear()
        self._drag_start_bar = None
        self._brush_pending = False
        self._bar_rects.clear()
        self._view_x = None
        self._view_y = None
        self._pan_anchor_px = None
        self._pan_moved = False
        self._press_frame_candidate = None
        self._playhead_x_map = self._build_playhead_x_map(spec)
        self._invalidate_cache()
        self.update()

    @staticmethod
    def _build_playhead_x_map(spec: PlotSpec | None) -> dict[int, float]:
        out: dict[int, float] = {}
        if spec is None or spec.kind != "line":
            return out
        for ser in spec.series:
            if not ser.frame_indices:
                continue
            for k, f_idx in enumerate(ser.frame_indices):
                if k >= len(ser.x):
                    break
                xv = float(ser.x[k])
                if math.isfinite(xv):
                    out.setdefault(int(f_idx), xv)
        if not out and spec.meta.get("frame_indexed") and spec.series:
            ser0 = spec.series[0]
            for k in range(len(ser0.x)):
                xv = float(ser0.x[k])
                if math.isfinite(xv):
                    out[k] = xv
        return out

    def set_playhead_frame(self, frame_index: int | None) -> None:
        """Move the 1.5 px vertical playhead cursor without invalidating the backing pixmap."""
        target = None if frame_index is None else int(frame_index)
        if target == self._playhead_frame:
            return
        self._playhead_frame = target
        self.update()

    set_active_frame = set_playhead_frame

    @property
    def playhead_frame(self) -> int | None:
        return self._playhead_frame

    def reset_view(self) -> None:
        """Reset zoom/pan bounds (line plots) or clear brushed bars (bar plots)."""
        changed = False
        if self._view_x is not None or self._view_y is not None:
            self._view_x = None
            self._view_y = None
            changed = True
        if self._spec is not None and self._spec.kind == "bar" and self._brushed_bars:
            self._brushed_bars.clear()
            self._emit_brushed_atoms()
            changed = True
        if changed:
            self._invalidate_cache()
            self.update()

    def clear_plot(self) -> None:
        self.set_plot(None)

    def brushed_bar_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._brushed_bars))

    # -- geometry helpers --

    def _compute_bounds(self, spec: PlotSpec) -> tuple[tuple[float, float], tuple[float, float]]:
        if spec.kind == "bar":
            n = max(1, len(spec.bars))
            ymax = max((b.value for b in spec.bars), default=1.0)
            if not math.isfinite(ymax) or ymax <= 0.0:
                ymax = 1.0
            return (0.0, float(n)), (0.0, ymax * 1.18)
        xs = [s.x[np.isfinite(s.x)] for s in spec.series if len(s.x)]
        ys = [s.y[np.isfinite(s.y)] for s in spec.series if len(s.y)]
        if not xs or not ys or not any(len(a) for a in xs) or not any(len(a) for a in ys):
            return (0.0, 1.0), (0.0, 1.0)
        xlo = float(min(a.min() for a in xs if len(a)))
        xhi = float(max(a.max() for a in xs if len(a)))
        ylo = float(min(a.min() for a in ys if len(a)))
        yhi = float(max(a.max() for a in ys if len(a)))
        if abs(xhi - xlo) <= 1e-12:
            xhi = xlo + 1.0
        if abs(yhi - ylo) <= 1e-12:
            ylo -= 0.5
            yhi += 0.5
        else:
            pad = 0.08 * (yhi - ylo)
            ylo = 0.0 if (ylo >= 0.0 and ylo < 0.15 * yhi) else (ylo - pad)
            yhi = yhi + pad
        return (xlo, xhi), (ylo, yhi)

    @staticmethod
    def _map_val(val: float, bounds: tuple[float, float], lo_px: float, span_px: float, *, invert: bool = False) -> float:
        t = (val - bounds[0]) / max(1e-12, bounds[1] - bounds[0])
        return (lo_px - t * span_px) if invert else (lo_px + t * span_px)

    def _map_x(self, val: float) -> float:
        return self._map_val(val, self._x_bounds, self._plot_rect.left(), self._plot_rect.width())

    def _map_y(self, val: float) -> float:
        return self._map_val(val, self._y_bounds, self._plot_rect.bottom(), self._plot_rect.height(), invert=True)

    # -- mouse interaction --

    def _bar_at(self, pos: QPointF) -> int | None:
        for i, rect in enumerate(self._bar_rects):
            if rect.left() - 2.0 <= pos.x() <= rect.right() + 2.0 and self._plot_rect.top() <= pos.y() <= self._plot_rect.bottom():
                return i
        return None

    def _emit_brushed_atoms(self) -> None:
        if self._spec is None or self._spec.kind != "bar":
            return
        atoms: list[int] = []
        seen: set[int] = set()
        for bi in sorted(self._brushed_bars):
            if 0 <= bi < len(self._spec.bars):
                for a in self._spec.bars[bi].atoms:
                    if a not in seen:
                        seen.add(a)
                        atoms.append(int(a))
        self.atoms_brushed.emit(atoms)

    def _active_bounds(self, spec: PlotSpec) -> tuple[tuple[float, float], tuple[float, float]]:
        xb, yb = self._compute_bounds(spec)
        if spec.kind == "line":
            if self._view_x is not None:
                xb = self._view_x
            if self._view_y is not None:
                yb = self._view_y
        return xb, yb

    def _px_to_data(self, pos: QPointF) -> tuple[float, float]:
        pr = self._plot_rect
        xlo, xhi = self._x_bounds
        ylo, yhi = self._y_bounds
        xv = xlo + ((pos.x() - pr.left()) / max(1e-12, pr.width())) * (xhi - xlo)
        yv = ylo + ((pr.bottom() - pos.y()) / max(1e-12, pr.height())) * (yhi - ylo)
        return xv, yv

    def _nearest_frame_at(self, spec: PlotSpec, pos: QPointF) -> int | None:
        best_frame: int | None = None
        best_dist = 24.0
        for ser in spec.series:
            if not ser.frame_indices:
                continue
            for k, f_idx in enumerate(ser.frame_indices):
                if k >= len(ser.x) or k >= len(ser.y):
                    break
                px, py = self._map_x(float(ser.x[k])), self._map_y(float(ser.y[k]))
                d = math.hypot(pos.x() - px, pos.y() - py)
                if d < best_dist:
                    best_dist = d
                    best_frame = int(f_idx)
        if best_frame is not None or not self._plot_rect.contains(pos) or not self._playhead_x_map:
            return best_frame
        best_dx = 16.0
        for f_idx, xv in self._playhead_x_map.items():
            dx = abs(pos.x() - self._map_x(xv))
            if dx < best_dx:
                best_dx = dx
                best_frame = f_idx
        return best_frame

    def wheelEvent(self, event: QWheelEvent) -> None:
        spec = self._spec
        if spec is None or spec.kind != "line" or self._plot_rect.width() <= 0 or self._plot_rect.height() <= 0:
            super().wheelEvent(event)
            return
        pos = event.position()
        if not self._plot_rect.contains(pos):
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if delta == 0:
            super().wheelEvent(event)
            return
        factor = 0.82 if delta > 0 else (1.0 / 0.82)
        mods = event.modifiers()
        zoom_x = not bool(mods & Qt.KeyboardModifier.ControlModifier)
        zoom_y = not bool(mods & Qt.KeyboardModifier.ShiftModifier)

        base_x, base_y = self._compute_bounds(spec)
        cur_x = self._view_x if self._view_x is not None else base_x
        cur_y = self._view_y if self._view_y is not None else base_y
        xv, yv = self._px_to_data(pos)

        def _zoom_axis(lo: float, hi: float, anchor: float, base_span: float) -> tuple[float, float]:
            span = (hi - lo) * factor
            min_span = max(1e-9, base_span * 1e-4)
            max_span = max(1.0, base_span * 50.0)
            span = max(min_span, min(max_span, span))
            ratio = (anchor - lo) / max(1e-12, hi - lo)
            new_lo = anchor - ratio * span
            return (new_lo, new_lo + span)

        if zoom_x:
            self._view_x = _zoom_axis(cur_x[0], cur_x[1], xv, max(1e-9, base_x[1] - base_x[0]))
        if zoom_y:
            self._view_y = _zoom_axis(cur_y[0], cur_y[1], yv, max(1e-9, base_y[1] - base_y[0]))
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._spec is not None and event.button() == Qt.MouseButton.LeftButton:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        spec = self._spec
        if spec is None:
            super().mousePressEvent(event)
            return
        pos = event.position()
        if spec.kind == "bar" and spec.bars and event.button() == Qt.MouseButton.LeftButton:
            bi = self._bar_at(pos)
            if bi is not None:
                if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                    if bi in self._brushed_bars:
                        self._brushed_bars.remove(bi)
                    else:
                        self._brushed_bars.add(bi)
                else:
                    self._brushed_bars = {bi}
                self._drag_start_bar = bi
                self._brush_pending = True
                self.update()
                event.accept()
                return
        elif spec.kind == "line" and self._plot_rect.contains(pos) and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton,
        ):
            self._pan_anchor_px = pos
            self._pan_start_x, self._pan_start_y = self._active_bounds(spec)
            self._pan_moved = False
            self._press_frame_candidate = (
                self._nearest_frame_at(spec, pos) if event.button() == Qt.MouseButton.LeftButton else None
            )
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        prev_in = self._hover_pos is not None and self._plot_rect.contains(self._hover_pos)
        now_in = self._plot_rect.contains(pos)
        self._hover_pos = pos if now_in else None

        needs_repaint = False
        if self._spec is not None and self._spec.kind == "bar" and self._drag_start_bar is not None:
            bi = self._bar_at(pos)
            if bi is not None:
                lo, hi = min(self._drag_start_bar, bi), max(self._drag_start_bar, bi)
                new_set = set(range(lo, hi + 1))
                if new_set != self._brushed_bars:
                    self._brushed_bars = new_set
                    self._brush_pending = True
                    needs_repaint = True
        elif (
            self._spec is not None
            and self._spec.kind == "line"
            and self._pan_anchor_px is not None
            and self._pan_start_x is not None
            and self._pan_start_y is not None
        ):
            dx_px = pos.x() - self._pan_anchor_px.x()
            dy_px = pos.y() - self._pan_anchor_px.y()
            if math.hypot(dx_px, dy_px) >= 4.0:
                self._pan_moved = True
            if self._pan_moved and self._plot_rect.width() > 0 and self._plot_rect.height() > 0:
                xspan = self._pan_start_x[1] - self._pan_start_x[0]
                yspan = self._pan_start_y[1] - self._pan_start_y[0]
                dx_val = -(dx_px / self._plot_rect.width()) * xspan
                dy_val = (dy_px / self._plot_rect.height()) * yspan
                self._view_x = (self._pan_start_x[0] + dx_val, self._pan_start_x[1] + dx_val)
                self._view_y = (self._pan_start_y[0] + dy_val, self._pan_start_y[1] + dy_val)
                needs_repaint = True
        elif self._spec is not None and self._spec.kind == "line" and (prev_in or now_in):
            needs_repaint = True

        if needs_repaint:
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._brush_pending:
            self._drag_start_bar = None
            self._brush_pending = False
            self._emit_brushed_atoms()
            event.accept()
            return
        if self._pan_anchor_px is not None and event.button() in (
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.MiddleButton,
            Qt.MouseButton.RightButton,
        ):
            was_click = not self._pan_moved
            frame_hit = self._press_frame_candidate
            self._pan_anchor_px = None
            self._pan_start_x = None
            self._pan_start_y = None
            self._pan_moved = False
            self._press_frame_candidate = None
            if was_click and frame_hit is not None:
                self.frame_clicked.emit(frame_hit)
                self.playhead_clicked.emit(frame_hit)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def resizeEvent(self, event: Any) -> None:
        if event is None or event.size() != event.oldSize():
            self._invalidate_cache()
        super().resizeEvent(event)

    def leaveEvent(self, event: Any) -> None:
        if self._hover_pos is not None:
            self._hover_pos = None
            self._invalidate_cache()
            if self._spec is not None and self._spec.kind == "line":
                self.update()
        super().leaveEvent(event)

    # -- painting --

    def paintEvent(self, _event: Any) -> None:
        w = max(1, int(self.width()))
        h = max(1, int(self.height()))
        dpr = max(1.0, float(self.devicePixelRatioF()))
        hover_key = (
            (round(float(self._hover_pos.x()), 1), round(float(self._hover_pos.y()), 1))
            if self._hover_pos is not None
            else None
        )
        cache_key = (
            self._spec_rev,
            id(self._spec),
            w,
            h,
            round(dpr, 3),
            self._view_x,
            self._view_y,
            frozenset(self._brushed_bars),
            hover_key,
        )
        if self._backing_pixmap is None or self._backing_cache_key != cache_key:
            pm = QPixmap(max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
            pm.setDevicePixelRatio(dpr)
            pm_p = QPainter(pm)
            pm_p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            pm_p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            self._paint_into(pm_p, w, h, update_geometry=True, light_theme=False)
            pm_p.end()
            self._backing_pixmap = pm
            self._backing_cache_key = cache_key

        p = QPainter(self)
        p.drawPixmap(0, 0, self._backing_pixmap)
        if self._spec is not None and self._spec.kind == "line" and self._playhead_frame is not None:
            xv = self._playhead_x_map.get(self._playhead_frame)
            if xv is not None and self._plot_rect.width() > 0.0 and self._plot_rect.height() > 0.0:
                pr = self._plot_rect
                px = self._map_x(xv)
                if pr.left() - 1.0 <= px <= pr.right() + 1.0:
                    px_c = max(pr.left(), min(pr.right(), px))
                    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    p.setClipRect(pr.adjusted(-2.0, -6.0, 2.0, 2.0))
                    p.setPen(QPen(QColor(PALETTE["accent_ring"]), 1.5))
                    p.drawLine(QPointF(px_c, pr.top()), QPointF(px_c, pr.bottom()))
                    tri = QPainterPath()
                    tri.moveTo(px_c - 4.0, pr.top())
                    tri.lineTo(px_c + 4.0, pr.top())
                    tri.lineTo(px_c, pr.top() + 5.5)
                    tri.closeSubpath()
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor(PALETTE["accent_ring"]))
                    p.drawPath(tri)

    def _paint_into(
        self,
        p: QPainter,
        w: int,
        h: int,
        *,
        update_geometry: bool = True,
        light_theme: bool = False,
    ) -> None:
        pal = _LIGHT_THEME if light_theme else PALETTE
        p.fillRect(0, 0, w, h, QColor(pal["well"]))
        spec = self._spec
        if spec is None:
            p.setPen(QColor(pal["text_muted"]))
            p.drawText(
                QRectF(8, 0, max(10, w - 16), h),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "Run RDF, CN, a-CNA, MSD, Displacement or NEB from the Analysis module.",
            )
            return

        left_m, right_m, top_m, bot_m = 56.0, 18.0, 24.0, 34.0
        pr = QRectF(left_m, top_m, max(40.0, w - left_m - right_m), max(24.0, h - top_m - bot_m))
        x_bounds, y_bounds = self._active_bounds(spec)
        if update_geometry:
            self._plot_rect = pr
            self._x_bounds = x_bounds
            self._y_bounds = y_bounds

        def mx(val: float) -> float:
            return self._map_val(val, x_bounds, pr.left(), pr.width())

        def my(val: float) -> float:
            return self._map_val(val, y_bounds, pr.bottom(), pr.height(), invert=True)

        # Elided title line (subtitle already shown in Data Drawer header bar)
        title_font = QFont(self.font())
        title_font.setPointSizeF(9.5)
        title_font.setWeight(QFont.Weight.DemiBold)
        p.setFont(title_font)
        p.setPen(QColor(pal["text"]))
        tfm = QFontMetrics(title_font)
        title_txt = tfm.elidedText(spec.title, Qt.TextElideMode.ElideRight, max(40, int(pr.width())))
        p.drawText(QRectF(left_m, 3.0, pr.width(), 19.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title_txt)

        # Plot frame + horizontal gridlines
        p.fillRect(pr, QColor(pal["panel"]))
        grid_pen = QPen(QColor(pal["border"]), 1.0)
        axis_font = QFont(self.font())
        axis_font.setPointSizeF(8.0)
        axis_font = apply_tabular_nums(axis_font)
        p.setFont(axis_font)
        fm = QFontMetrics(axis_font)

        y_tick_target = max(2, min(5, int(pr.height() // 22) + 1))
        y_ticks = _nice_ticks(y_bounds[0], y_bounds[1], y_tick_target)
        for yv in y_ticks:
            py = my(yv)
            if pr.top() - 1.0 <= py <= pr.bottom() + 1.0:
                p.setPen(grid_pen)
                p.drawLine(QPointF(pr.left(), py), QPointF(pr.right(), py))
                p.setPen(QColor(pal["text_muted"]))
                p.drawText(QRectF(4.0, py - 8.0, left_m - 10.0, 16.0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, _fmt_tick(yv))

        if spec.kind == "bar":
            self._paint_bars(p, spec, pr, fm, my, pal, update_geometry=update_geometry)
        else:
            self._paint_lines(p, spec, pr, fm, x_bounds, y_bounds, mx, my, pal, show_hover=update_geometry)

        # Border
        p.setPen(QPen(QColor(pal["border_strong"]), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(pr)

        # Axis labels
        p.setPen(QColor(pal["text_muted"]))
        p.drawText(QRectF(pr.left(), h - 16.0, pr.width(), 14.0), Qt.AlignmentFlag.AlignCenter, spec.x_label)
        p.save()
        p.translate(13.0, pr.center().y())
        p.rotate(-90.0)
        p.drawText(QRectF(-pr.height() / 2.0, -8.0, pr.height(), 16.0), Qt.AlignmentFlag.AlignCenter, spec.y_label)
        p.restore()

    def _paint_bars(
        self,
        p: QPainter,
        spec: PlotSpec,
        pr: QRectF,
        fm: QFontMetrics,
        my: Any,
        pal: dict[str, str],
        *,
        update_geometry: bool,
    ) -> None:
        rects: list[QRectF] = []
        n = len(spec.bars)
        if n == 0:
            if update_geometry:
                self._bar_rects = rects
            return
        slot_w = pr.width() / n
        bar_w = max(4.0, slot_w * 0.72)
        pad_x = 0.5 * (slot_w - bar_w)
        for i, bar in enumerate(spec.bars):
            x0 = pr.left() + i * slot_w + pad_x
            y_top = my(bar.value)
            rect = QRectF(x0, y_top, bar_w, max(1.0, pr.bottom() - y_top))
            rects.append(rect)
            brushed = update_geometry and (i in self._brushed_bars)
            fill = QColor(pal["accent_ring"] if brushed else bar.color)
            if update_geometry and self._brushed_bars and not brushed:
                fill.setAlpha(110)
            p.setPen(QPen(QColor("#FFFFFF" if brushed else pal["border_strong"]), 1.3 if brushed else 0.8))
            p.setBrush(fill)
            p.drawRoundedRect(rect, 2.5, 2.5)
            p.setPen(QColor(pal["text"] if brushed else pal["text_muted"]))
            lbl = fm.elidedText(bar.label, Qt.TextElideMode.ElideRight, max(18, int(slot_w - 2)))
            p.drawText(QRectF(pr.left() + i * slot_w, pr.bottom() + 2.0, slot_w, 15.0), Qt.AlignmentFlag.AlignCenter, lbl)
            if bar.value > 0 and slot_w >= 26 and pr.height() >= 52:
                val_txt = str(int(round(bar.value))) if abs(bar.value - round(bar.value)) < 1e-6 else _fmt_tick(bar.value)
                if y_top - pr.top() >= 15.0:
                    p.drawText(QRectF(x0 - 4.0, y_top - 15.0, bar_w + 8.0, 13.0), Qt.AlignmentFlag.AlignCenter, val_txt)
                elif rect.height() >= 16.0:
                    p.setPen(QColor("#0F172A" if brushed else pal["well"]))
                    p.drawText(QRectF(x0, y_top + 2.0, bar_w, 13.0), Qt.AlignmentFlag.AlignCenter, val_txt)
        if update_geometry:
            self._bar_rects = rects

    def _paint_lines(
        self,
        p: QPainter,
        spec: PlotSpec,
        pr: QRectF,
        fm: QFontMetrics,
        x_bounds: tuple[float, float],
        y_bounds: tuple[float, float],
        mx: Any,
        my: Any,
        pal: dict[str, str],
        *,
        show_hover: bool,
    ) -> None:
        x_ticks = _nice_ticks(x_bounds[0], x_bounds[1], 6)
        grid_pen = QPen(QColor(pal["border"]), 1.0)
        for xv in x_ticks:
            px = mx(xv)
            if pr.left() - 1.0 <= px <= pr.right() + 1.0:
                p.setPen(grid_pen)
                p.drawLine(QPointF(px, pr.top()), QPointF(px, pr.bottom()))
                p.setPen(QColor(pal["text_muted"]))
                p.drawText(QRectF(px - 28.0, pr.bottom() + 2.0, 56.0, 15.0), Qt.AlignmentFlag.AlignCenter, _fmt_tick(xv))

        p.save()
        p.setClipRect(pr.adjusted(-1.0, -1.0, 1.0, 1.0))
        for ser in spec.series:
            if len(ser.x) == 0 or len(ser.y) == 0:
                continue
            if ser.line:
                pen = QPen(QColor(ser.color), 1.8)
                if ser.dashed:
                    pen.setStyle(Qt.PenStyle.DashLine)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                path = QPainterPath()
                started = False
                for xv, yv in zip(ser.x, ser.y):
                    if not (math.isfinite(float(xv)) and math.isfinite(float(yv))):
                        started = False
                        continue
                    pt = QPointF(mx(float(xv)), my(float(yv)))
                    if not started:
                        path.moveTo(pt)
                        started = True
                    else:
                        path.lineTo(pt)
                p.drawPath(path)
            if ser.markers:
                p.setBrush(QColor(ser.color))
                p.setPen(QPen(QColor(pal["well"]), 1.0))
                for xv, yv in zip(ser.x, ser.y):
                    if math.isfinite(float(xv)) and math.isfinite(float(yv)):
                        p.drawEllipse(QPointF(mx(float(xv)), my(float(yv))), 3.8, 3.8)

        # Interactive crosshair & nearest-data-point snap readout
        if show_hover and self._hover_pos is not None and pr.contains(self._hover_pos):
            hp = self._hover_pos
            cross_pen = QPen(QColor(pal["border_strong"]), 1.0, Qt.PenStyle.DotLine)
            p.setPen(cross_pen)
            p.drawLine(QPointF(hp.x(), pr.top()), QPointF(hp.x(), pr.bottom()))
            p.drawLine(QPointF(pr.left(), hp.y()), QPointF(pr.right(), hp.y()))

            xv_h = x_bounds[0] + ((hp.x() - pr.left()) / max(1e-12, pr.width())) * (x_bounds[1] - x_bounds[0])
            yv_h = y_bounds[0] + ((pr.bottom() - hp.y()) / max(1e-12, pr.height())) * (y_bounds[1] - y_bounds[0])

            # Snap to nearest finite point on any series within 28 px for exact curve readout
            snap_pt: tuple[float, float, float, float, str, str] | None = None
            best_d = 28.0
            for ser in spec.series:
                if len(ser.x) == 0 or len(ser.y) == 0:
                    continue
                xs_a = np.asarray(ser.x, dtype=np.float64)
                ys_a = np.asarray(ser.y, dtype=np.float64)
                m_len = min(len(xs_a), len(ys_a))
                xs_a, ys_a = xs_a[:m_len], ys_a[:m_len]
                finite = np.isfinite(xs_a) & np.isfinite(ys_a)
                if not finite.any():
                    continue
                pxs = pr.left() + ((xs_a[finite] - x_bounds[0]) / max(1e-12, x_bounds[1] - x_bounds[0])) * pr.width()
                pys = pr.bottom() - ((ys_a[finite] - y_bounds[0]) / max(1e-12, y_bounds[1] - y_bounds[0])) * pr.height()
                ds = np.hypot(pxs - hp.x(), pys - hp.y())
                ki = int(np.argmin(ds))
                if float(ds[ki]) < best_d:
                    best_d = float(ds[ki])
                    snap_pt = (
                        float(pxs[ki]),
                        float(pys[ki]),
                        float(xs_a[finite][ki]),
                        float(ys_a[finite][ki]),
                        ser.color,
                        ser.label,
                    )

            if snap_pt is not None:
                spx, spy, sxv, syv, scol, slbl = snap_pt
                p.setPen(QPen(QColor(scol), 2.0))
                p.setBrush(QColor(pal["well"]))
                p.drawEllipse(QPointF(spx, spy), 4.5, 4.5)
                prefix = f"{slbl}: " if slbl and len(spec.series) > 1 else ""
                coord_txt = f"{prefix}x={_fmt_tick(sxv)}, y={_fmt_tick(syv)}"
                anchor_x, anchor_y = spx, spy
            else:
                coord_txt = f"x={_fmt_tick(xv_h)}, y={_fmt_tick(yv_h)}"
                anchor_x, anchor_y = hp.x(), hp.y()

            cw = fm.horizontalAdvance(coord_txt) + 12.0
            cx = anchor_x + 10.0 if (anchor_x + cw + 12.0 <= pr.right()) else (anchor_x - cw - 10.0)
            cy = max(pr.top() + 4.0, anchor_y - 22.0)
            cbox = QRectF(cx, cy, cw, 17.0)
            p.setPen(QPen(QColor(pal["border_strong"]), 0.8))
            p.setBrush(QColor(pal["card"]))
            p.drawRoundedRect(cbox, 3.0, 3.0)
            p.setPen(QColor(pal["text"]))
            p.drawText(cbox, Qt.AlignmentFlag.AlignCenter, coord_txt)
        p.restore()

        # Annotation badge at top-left (never collides with top-right legend)
        if spec.annotation:
            aw = fm.horizontalAdvance(spec.annotation) + 12.0
            box = QRectF(pr.left() + 8.0, pr.top() + 6.0, aw, 18.0)
            p.setPen(QPen(QColor(pal["border_accent"]), 1.0))
            p.setBrush(QColor(pal["card"]))
            p.drawRoundedRect(box, 4.0, 4.0)
            p.setPen(QColor(pal["accent_text"]))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, spec.annotation)

        # Compact legend at top-right inside plot
        named = [s for s in spec.series if s.label]
        if len(named) > 1:
            lx = pr.right() - 8.0
            ly = pr.top() + 8.0
            for ser in named[:5]:
                lw = fm.horizontalAdvance(ser.label) + 18.0
                if ser.markers and not ser.line:
                    p.setPen(QPen(QColor(pal["well"]), 0.8))
                    p.setBrush(QColor(ser.color))
                    p.drawEllipse(QPointF(lx - lw + 5.0, ly + 6.0), 3.2, 3.2)
                else:
                    p.setPen(QPen(QColor(ser.color), 2.0))
                    p.drawLine(QPointF(lx - lw, ly + 6.0), QPointF(lx - lw + 10.0, ly + 6.0))
                p.setPen(QColor(pal["text"]))
                p.drawText(QRectF(lx - lw + 14.0, ly - 1.0, lw - 14.0, 14.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, ser.label)
                ly += 15.0

    # -- exports --

    def export_csv(self, path: str | Path) -> Path:
        if self._spec is None:
            raise ValueError("No active plot to export.")
        out = Path(path)
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        if self._spec.csv_header:
            writer.writerow([str(c) for c in self._spec.csv_header])
            for row in self._spec.csv_rows:
                writer.writerow(["" if v is None else v for v in row])
        elif self._spec.kind == "bar":
            writer.writerow(["label", "value"])
            for b in self._spec.bars:
                writer.writerow([b.label, b.value])
        elif self._spec.series:
            s0 = self._spec.series[0]
            writer.writerow(["x", "y"])
            for xv, yv in zip(s0.x, s0.y):
                writer.writerow([xv, yv])
        out.write_text(buf.getvalue(), encoding="utf-8")
        return out

    def export_png(
        self,
        path: str | Path,
        *,
        width: int = 960,
        height: int = 420,
        scale: int = 2,
        light_theme: bool = True,
    ) -> Path:
        """Render a high-DPI PNG without mutating interactive hit-testing geometry."""
        if self._spec is None:
            raise ValueError("No active plot to export.")
        out = Path(path)
        w, h = int(width), int(height)
        s = max(1, int(scale))
        pm = QPixmap(w * s, h * s)
        pm.setDevicePixelRatio(float(s))
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self._paint_into(p, w, h, update_geometry=False, light_theme=light_theme)
        p.end()
        if not pm.save(str(out), "PNG"):
            raise OSError(f"Failed to save PNG plot to {out}")
        return out

    def export_svg(self, path: str | Path, *, width: int = 760, height: int = 340) -> Path:
        if self._spec is None:
            raise ValueError("No active plot to export.")
        spec = self._spec
        out = Path(path)
        lm, rm, tm, bm = 60.0, 20.0, 30.0, 42.0
        pw, ph = width - lm - rm, height - tm - bm
        x_b, y_b = self._active_bounds(spec)

        def mx(v: float) -> float:
            return lm + ((v - x_b[0]) / max(1e-12, x_b[1] - x_b[0])) * pw

        def my(v: float) -> float:
            return tm + ph - ((v - y_b[0]) / max(1e-12, y_b[1] - y_b[0])) * ph

        elems: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect width="{width}" height="{height}" fill="#FFFFFF"/>',
            f'<rect x="{lm}" y="{tm}" width="{pw}" height="{ph}" fill="#FAFBFC" stroke="#CBD5E1" stroke-width="1"/>',
            f'<text x="{lm}" y="20" font-family="sans-serif" font-size="13" font-weight="600" fill="#1E293B">{html.escape(spec.title)}</text>',
        ]
        for yv in _nice_ticks(y_b[0], y_b[1], 5):
            py = my(yv)
            elems.append(f'<line x1="{lm}" y1="{py:.1f}" x2="{lm + pw}" y2="{py:.1f}" stroke="#E2E8F0" stroke-width="0.8"/>')
            elems.append(f'<text x="{lm - 6}" y="{py + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#475569">{html.escape(_fmt_tick(yv))}</text>')
        if spec.kind == "bar" and spec.bars:
            n = len(spec.bars)
            sw = pw / n
            bw = max(6.0, sw * 0.7)
            for i, b in enumerate(spec.bars):
                x0 = lm + i * sw + 0.5 * (sw - bw)
                y0 = my(b.value)
                bh = max(1.0, tm + ph - y0)
                elems.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="2" fill="{html.escape(b.color)}" stroke="#334155" stroke-width="0.6"/>')
                elems.append(f'<text x="{lm + (i + 0.5) * sw:.1f}" y="{tm + ph + 14:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#475569">{html.escape(b.label)}</text>')
        else:
            for xv in _nice_ticks(x_b[0], x_b[1], 6):
                px = mx(xv)
                elems.append(f'<line x1="{px:.1f}" y1="{tm}" x2="{px:.1f}" y2="{tm + ph}" stroke="#E2E8F0" stroke-width="0.8"/>')
                elems.append(f'<text x="{px:.1f}" y="{tm + ph + 14:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#475569">{html.escape(_fmt_tick(xv))}</text>')
            for ser in spec.series:
                if ser.line:
                    pts = " ".join(f"{mx(float(xv)):.1f},{my(float(yv)):.1f}" for xv, yv in zip(ser.x, ser.y) if math.isfinite(float(xv)) and math.isfinite(float(yv)))
                    dash = ' stroke-dasharray="5,4"' if ser.dashed else ""
                    if pts:
                        elems.append(f'<polyline fill="none" stroke="{html.escape(ser.color)}" stroke-width="2"{dash} points="{pts}"/>')
                if ser.markers:
                    for xv, yv in zip(ser.x, ser.y):
                        if math.isfinite(float(xv)) and math.isfinite(float(yv)):
                            elems.append(
                                f'<circle cx="{mx(float(xv)):.1f}" cy="{my(float(yv)):.1f}" r="3.5" '
                                f'fill="{html.escape(ser.color)}" stroke="#FFFFFF" stroke-width="1"/>'
                            )
            # Annotation badge (top-left)
            if spec.annotation:
                aw = max(60.0, len(spec.annotation) * 6.8 + 14.0)
                ax, ay = lm + 8.0, tm + 8.0
                elems.append(f'<rect x="{ax:.1f}" y="{ay:.1f}" width="{aw:.1f}" height="20" rx="4" fill="#F0FDFA" stroke="#0F766E" stroke-width="1"/>')
                elems.append(f'<text x="{ax + aw / 2:.1f}" y="{ay + 14:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10" font-weight="600" fill="#0F766E">{html.escape(spec.annotation)}</text>')
            # Legend (top-right)
            named = [s for s in spec.series if s.label]
            if len(named) > 1:
                ly = tm + 16.0
                for ser in named[:5]:
                    lw = max(44.0, len(ser.label) * 6.4 + 20.0)
                    lx = lm + pw - 8.0 - lw
                    if ser.markers and not ser.line:
                        elems.append(f'<circle cx="{lx + 6.0:.1f}" cy="{ly - 3:.1f}" r="3.2" fill="{html.escape(ser.color)}" stroke="#FFFFFF" stroke-width="0.8"/>')
                    else:
                        elems.append(f'<line x1="{lx:.1f}" y1="{ly - 3:.1f}" x2="{lx + 12:.1f}" y2="{ly - 3:.1f}" stroke="{html.escape(ser.color)}" stroke-width="2"/>')
                    elems.append(f'<text x="{lx + 16:.1f}" y="{ly:.1f}" font-family="sans-serif" font-size="10" fill="#1E293B">{html.escape(ser.label)}</text>')
                    ly += 15.0

        elems.append(f'<text x="{lm + pw / 2:.1f}" y="{height - 8}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155">{html.escape(spec.x_label)}</text>')
        elems.append(f'<text x="15" y="{tm + ph / 2:.1f}" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#334155" transform="rotate(-90 15 {tm + ph / 2:.1f})">{html.escape(spec.y_label)}</text>')
        elems.append("</svg>")
        out.write_text("\n".join(elems) + "\n", encoding="utf-8")
        return out


_PLOT_WINDOW_QSS = (
    f"QWidget#PlotWindow {{ background-color: {PALETTE['well']}; color: {PALETTE['text']}; }}"
    f"QLabel#PlotWindowSummary {{ color: {PALETTE['text_muted']}; font-size: 11px; }}"
    f"QPushButton#PlotWindowBtn {{ background-color: {PALETTE['surface']}; color: {PALETTE['text']}; "
    f"border: 1px solid {PALETTE['border_strong']}; border-radius: 5px; padding: 3px 10px; font-size: 11px; }}"
    f"QPushButton#PlotWindowBtn:hover {{ background-color: {PALETTE['surface_hover']}; border-color: {PALETTE['hover_ring']}; }}"
    f"QPushButton#PlotWindowBtn:disabled {{ color: {PALETTE['text_disabled']}; }}"
)


class PlotWindow(QWidget):
    """Detached, resizable window hosting a live :class:`ScientificPlotWidget` with CSV/PNG/SVG export."""

    atoms_brushed = Signal(list)
    frame_clicked = Signal(int)
    playhead_clicked = Signal(int)
    export_requested = Signal(str)
    closed = Signal()

    def __init__(self, spec: PlotSpec | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setObjectName("PlotWindow")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setStyleSheet(_PLOT_WINDOW_QSS)
        self.setMinimumSize(420, 260)
        self.resize(780, 440)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(6)

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(6)
        self.lbl_summary = QLabel("No active plot", self)
        self.lbl_summary.setObjectName("PlotWindowSummary")
        self.lbl_summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bar.addWidget(self.lbl_summary, 1)

        self.btn_reset = QPushButton("Reset View", self)
        self.btn_reset.setObjectName("PlotWindowBtn")
        self.btn_reset.setAutoDefault(False)
        self.btn_reset.setDefault(False)
        self.btn_reset.setToolTip("Reset zoom/pan (line plot) or clear brushed selection (bar plot)")
        self.btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        bar.addWidget(self.btn_reset)

        self._export_buttons: list[QPushButton] = []
        for lbl, fmt, tip in (
            ("CSV", "csv", "Export plot data as CSV"),
            ("PNG", "png", "Export high-DPI publication PNG"),
            ("SVG", "svg", "Export vector SVG"),
        ):
            btn = QPushButton(lbl, self)
            btn.setObjectName("PlotWindowBtn")
            btn.setAutoDefault(False)
            btn.setDefault(False)
            btn.setToolTip(tip)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, f=fmt: self.export_requested.emit(f))
            bar.addWidget(btn)
            self._export_buttons.append(btn)
        root.addLayout(bar)

        self.plot_widget = ScientificPlotWidget(self)
        self.plot_widget.setToolTip("Wheel: zoom (Shift=X, Ctrl=Y) · Drag: pan / brush bars · Double-click: reset view")
        self.plot_widget.atoms_brushed.connect(self.atoms_brushed.emit)
        self.plot_widget.frame_clicked.connect(self.frame_clicked.emit)
        self.plot_widget.playhead_clicked.connect(self.playhead_clicked.emit)
        self.btn_reset.clicked.connect(lambda _c=False: self.plot_widget.reset_view())
        root.addWidget(self.plot_widget, 1)

        self.set_plot(spec)

    def set_playhead_frame(self, frame_index: int | None) -> None:
        self.plot_widget.set_playhead_frame(frame_index)

    set_active_frame = set_playhead_frame

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: Any) -> None:
        self.closed.emit()
        super().closeEvent(event)

    def set_status_message(self, text: str) -> None:
        clean = str(text or "").strip()
        if clean:
            self.lbl_summary.setText(clean)

    def set_plot(self, spec: PlotSpec | None) -> None:
        self.plot_widget.set_plot(spec)
        has_plot = spec is not None
        if spec is not None:
            self.setWindowTitle(f"ATMOS Plot — {spec.title}")
            self.lbl_summary.setText(spec.subtitle or spec.title)
        else:
            self.setWindowTitle("ATMOS Plot")
            self.lbl_summary.setText("No active plot")
        self.btn_reset.setEnabled(has_plot)
        for btn in self._export_buttons:
            btn.setEnabled(has_plot)

