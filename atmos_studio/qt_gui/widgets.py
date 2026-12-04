"""Custom Apple-inspired borderless Qt6 widgets for ATMOS Studio."""

from __future__ import annotations

import math
from typing import Any, Callable

from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QSlider,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from .theme import PALETTE

DEFAULT_KEY_LIGHT_AZIMUTH = 126.0
DEFAULT_KEY_LIGHT_ELEVATION = 38.0


def key_light_direction_cam(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    """Convert camera-space (azimuth_deg, elevation_deg) into a unit 3D vector (right, up, front)."""
    el = math.radians(max(5.0, min(89.0, float(elevation_deg))))
    az = math.radians(float(azimuth_deg))
    c_el = math.cos(el)
    lx = c_el * math.cos(az)
    ly = c_el * math.sin(az)
    lz = math.sin(el)
    norm = math.sqrt(lx * lx + ly * ly + lz * lz) or 1.0
    return (lx / norm, ly / norm, lz / norm)


class SectionHeader(QLabel):
    """Subtle section heading with explicit Qt font letter-spacing (QSS ignores letter-spacing)."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("SectionHeader")
        font = self.font()
        font.setPointSizeF(8.0)
        font.setWeight(QFont.Weight.DemiBold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.5)
        self.setFont(font)


class HairlineDivider(QFrame):
    """Single 1px translucent hairline divider separating inspector sections."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("HairlineDivider")
        self.setFixedHeight(1)


class StyledComboBox(QComboBox):
    """Borderless QComboBox with a crisp QPainterPath chevron and rounded frameless popup."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event: Any) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = self.width() - 12.0
        cy = self.height() * 0.5
        path = QPainterPath()
        path.moveTo(cx - 3.6, cy - 1.6)
        path.lineTo(cx, cy + 2.2)
        path.lineTo(cx + 3.6, cy - 1.6)
        col = QColor(PALETTE["text_muted"] if self.isEnabled() else PALETTE["text_disabled"])
        p.setPen(QPen(col, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)

    def showPopup(self) -> None:
        super().showPopup()
        try:
            popup = self.view().window()
            if popup is not None and popup is not self.window():
                popup.setWindowFlags(
                    popup.windowFlags()
                    | Qt.WindowType.FramelessWindowHint
                    | Qt.WindowType.NoDropShadowWindowHint
                )
                popup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
                popup.show()
        except Exception:
            pass


class ToggleSwitch(QCheckBox):
    """Compact macOS-style pill toggle switch subclassing QCheckBox for full API compatibility."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._thumb_pos: float = 0.0
        self._anim = QPropertyAnimation(self, b"thumb_pos", self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate_thumb)

    def _get_thumb_pos(self) -> float:
        return self._thumb_pos

    def _set_thumb_pos(self, val: float) -> None:
        self._thumb_pos = float(val)
        self.update()

    thumb_pos = Property(float, _get_thumb_pos, _set_thumb_pos)

    def _animate_thumb(self, checked: bool) -> None:
        target = 1.0 if checked else 0.0
        if not self.isVisible():
            self._anim.stop()
            self._thumb_pos = target
            self.update()
            return
        self._anim.stop()
        self._anim.setStartValue(self._thumb_pos)
        self._anim.setEndValue(target)
        self._anim.start()

    def setChecked(self, checked: bool) -> None:
        super().setChecked(checked)
        target = 1.0 if checked else 0.0
        if not self.isVisible():
            self._thumb_pos = target
            self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        text_w = fm.horizontalAdvance(self.text()) if self.text() else 0
        return QSize(text_w + 46, max(24, fm.height() + 8))

    def hitButton(self, pos: Any) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self.rect()

        # Left label
        text_col = QColor(PALETTE["text"] if self.isEnabled() else PALETTE["text_disabled"])
        p.setPen(text_col)
        p.setFont(self.font())
        label_rect = QRectF(0, 0, max(0, r.width() - 38), r.height())
        p.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())

        # Right pill track (30x16)
        tw, th = 30.0, 16.0
        tx = float(r.width()) - tw - 2.0
        ty = (float(r.height()) - th) * 0.5
        t = self._thumb_pos

        off_c = QColor(PALETTE["surface"])
        on_c = QColor(PALETTE["accent"])
        track_c = QColor(
            int(off_c.red() + (on_c.red() - off_c.red()) * t),
            int(off_c.green() + (on_c.green() - off_c.green()) * t),
            int(off_c.blue() + (on_c.blue() - off_c.blue()) * t),
        )
        if not self.isEnabled():
            track_c.setAlpha(110)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(track_c)
        p.drawRoundedRect(QRectF(tx, ty, tw, th), th * 0.5, th * 0.5)

        if self.hasFocus():
            p.setPen(QPen(QColor(PALETTE["accent"]), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(tx - 1.5, ty - 1.5, tw + 3.0, th + 3.0), (th + 3.0) * 0.5, (th + 3.0) * 0.5)

        # Thumb
        diam = 12.0
        cx = tx + 2.0 + t * (tw - diam - 4.0)
        cy = ty + 2.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#F4F7FA" if self.isEnabled() else PALETTE["text_disabled"]))
        p.drawEllipse(QRectF(cx, cy, diam, diam))


class TonalToggleChip(QCheckBox):
    """Compact borderless toggle chip with a subtle seafoam-teal status dot when active."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hovered = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(27)

    def enterEvent(self, event: Any) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def hitButton(self, pos: Any) -> bool:
        return self.rect().contains(pos)

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        return QSize(fm.horizontalAdvance(self.text()) + 30, 27)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        checked = self.isChecked()

        if checked:
            bg = QColor(PALETTE["surface_hover"] if self._hovered else PALETTE["surface"])
            txt = QColor(PALETTE["text"])
            dot = QColor(PALETTE["accent"])
        else:
            bg = QColor(PALETTE["card"] if self._hovered else PALETTE["well"])
            if not self._hovered:
                bg = QColor(255, 255, 255, 8)
            txt = QColor(PALETTE["text"] if self._hovered else PALETTE["text_muted"])
            dot = QColor(PALETTE["text_disabled"])
            dot.setAlpha(130)

        if not self.isEnabled():
            txt = QColor(PALETTE["text_disabled"])
            dot = QColor(PALETTE["text_disabled"])

        p.setPen(QPen(QColor(PALETTE["accent"]), 1.6) if self.hasFocus() else Qt.PenStyle.NoPen)
        p.setBrush(bg)
        p.drawRoundedRect(r, 7.0, 7.0)

        # Status dot
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        p.drawEllipse(QPointF(r.left() + 11.0, r.center().y()), 2.8, 2.8)

        # Text
        f = self.font()
        f.setPointSizeF(8.5)
        f.setWeight(QFont.Weight.DemiBold if checked else QFont.Weight.Medium)
        p.setFont(f)
        p.setPen(txt)
        p.drawText(
            QRectF(r.left() + 19.0, r.top(), r.width() - 24.0, r.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )


class SleekSlider(QSlider):
    """Apple-style hairline slider supporting instant click-to-jump and double-click reset."""

    def __init__(
        self,
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
        default_value: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(orientation, parent)
        self._default_value = default_value
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.orientation() == Qt.Orientation.Horizontal:
            span = max(1, self.width() - 14)
            pos = max(0.0, min(float(span), float(event.position().x()) - 7.0))
            val = QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), int(round(pos)), span)
            self.setValue(val)
            self.setSliderDown(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._default_value is not None and event.button() == Qt.MouseButton.LeftButton:
            self.setValue(self._default_value)
            self.sliderReleased.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class ClickToEditValueLabel(QLabel):
    """Tabular numeric readout that turns into an inline numeric input on click."""

    value_entered = Signal(float)
    reset_requested = Signal()

    def __init__(
        self,
        text: str = "",
        parse_value: Callable[[str], float] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(text, parent)
        self._parse_value = parse_value
        self._hovered = False
        self._editor: QLineEdit | None = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setToolTip("Click to type an exact value; double-click to reset")
        f = self.font()
        f.setPointSizeF(8.5)
        f.setStyleHint(QFont.StyleHint.Monospace)
        self.setFont(f)

    def enterEvent(self, event: Any) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event: Any) -> None:
        if self._hovered:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 16))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 5.0, 5.0)
        super().paintEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._open_editor()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._close_editor(commit=False)
            self.reset_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _open_editor(self) -> None:
        if self._editor is not None:
            return
        ed = QLineEdit(self)
        raw = self.text().replace("×", "").replace("%", "").replace("Å", "").replace("°", "").replace("px", "").strip()
        ed.setText(raw)
        ed.setGeometry(self.rect())
        ed.setAlignment(Qt.AlignmentFlag.AlignRight)
        ed.setFont(self.font())
        ed.returnPressed.connect(lambda: self._close_editor(commit=True))
        ed.editingFinished.connect(lambda: self._close_editor(commit=False))
        ed.show()
        ed.setFocus()
        ed.selectAll()
        self._editor = ed

    def _close_editor(self, commit: bool) -> None:
        ed = self._editor
        if ed is None:
            return
        self._editor = None
        txt = ed.text().strip()
        ed.hide()
        ed.deleteLater()
        if commit and txt:
            try:
                val = self._parse_value(txt) if self._parse_value is not None else float(txt)
                self.value_entered.emit(float(val))
            except Exception:
                pass


class SegmentedControl(QWidget):
    """Apple-style borderless segmented control with QComboBox-compatible text API."""

    currentTextChanged = Signal(str)
    currentIndexChanged = Signal(int)

    def __init__(
        self,
        items: list[tuple[str, str]] | list[str],
        parent: QWidget | None = None,
    ) -> None:
        """``items`` accepts either ``[(canonical, display_label), ...]`` or ``[text, ...]``."""
        super().__init__(parent)
        self._items: list[tuple[str, str]] = [
            (it, it) if isinstance(it, str) else (str(it[0]), str(it[1])) for it in items
        ]
        self._index: int = 0
        self._hover_idx: int = -1
        self._thumb_pos: float = 0.0
        self._anim = QPropertyAnimation(self, b"thumb_pos", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(30)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _get_thumb_pos(self) -> float:
        return self._thumb_pos

    def _set_thumb_pos(self, val: float) -> None:
        self._thumb_pos = float(val)
        self.update()

    thumb_pos = Property(float, _get_thumb_pos, _set_thumb_pos)

    def count(self) -> int:
        return len(self._items)

    def itemText(self, index: int) -> str:
        if 0 <= index < len(self._items):
            return self._items[index][0]
        return ""

    def findText(self, text: str) -> int:
        for idx, (canon, disp) in enumerate(self._items):
            if canon == text or disp == text:
                return idx
        return -1

    def currentIndex(self) -> int:
        return self._index

    def currentText(self) -> str:
        if 0 <= self._index < len(self._items):
            return self._items[self._index][0]
        return ""

    def setCurrentIndex(self, index: int) -> None:
        if not (0 <= index < len(self._items)):
            return
        changed = index != self._index
        self._index = index
        if not self.isVisible():
            self._anim.stop()
            self._thumb_pos = float(index)
            self.update()
        else:
            self._anim.stop()
            self._anim.setStartValue(self._thumb_pos)
            self._anim.setEndValue(float(index))
            self._anim.start()
        if changed:
            self.currentIndexChanged.emit(index)
            self.currentTextChanged.emit(self._items[index][0])

    def setCurrentText(self, text: str) -> None:
        idx = self.findText(text)
        if idx >= 0:
            self.setCurrentIndex(idx)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        n = max(1, len(self._items))
        idx = max(0, min(n - 1, int(event.position().x() / max(1.0, self.width() / n))))
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hover_idx = -1
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._items:
            n = len(self._items)
            idx = max(0, min(n - 1, int(event.position().x() / max(1.0, self.width() / n))))
            self.setCurrentIndex(idx)
            event.accept()
            return
        super().mousePressEvent(event)

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key.Key_Left and self._index > 0:
            self.setCurrentIndex(self._index - 1)
            event.accept()
            return
        if event.key() == Qt.Key.Key_Right and self._index < len(self._items) - 1:
            self.setCurrentIndex(self._index + 1)
            event.accept()
            return
        super().keyPressEvent(event)

    def paintEvent(self, _event: Any) -> None:
        if not self._items:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)

        # Recessed track
        p.setPen(QPen(QColor(PALETTE["accent"]), 1.5) if self.hasFocus() else Qt.PenStyle.NoPen)
        p.setBrush(QColor(PALETTE["well"]))
        p.drawRoundedRect(r, 8.0, 8.0)

        n = len(self._items)
        pad = 2.5
        seg_w = (r.width() - pad * 2.0) / n
        seg_h = r.height() - pad * 2.0

        # Active sliding capsule
        tx = r.left() + pad + self._thumb_pos * seg_w
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(PALETTE["surface"]))
        p.drawRoundedRect(QRectF(tx, r.top() + pad, seg_w, seg_h), 6.0, 6.0)

        f = self.font()
        f.setPointSizeF(8.3)
        for i, (_canon, disp) in enumerate(self._items):
            cell = QRectF(r.left() + pad + i * seg_w, r.top() + pad, seg_w, seg_h)
            if i == self._hover_idx and i != self._index:
                p.setBrush(QColor(255, 255, 255, 10))
                p.drawRoundedRect(cell, 6.0, 6.0)
            f.setWeight(QFont.Weight.DemiBold if i == self._index else QFont.Weight.Medium)
            p.setFont(f)
            p.setPen(QColor(PALETTE["text"] if i == self._index else PALETTE["text_muted"]))
            p.drawText(cell, Qt.AlignmentFlag.AlignCenter, disp)


class KeyLightHemisphereWidget(QWidget):
    """Interactive 2D Key Light Hemisphere dome controlling camera-space (azimuth, elevation)."""

    light_changed = Signal(float, float)
    light_committed = Signal(float, float)

    def __init__(
        self,
        azimuth_deg: float = DEFAULT_KEY_LIGHT_AZIMUTH,
        elevation_deg: float = DEFAULT_KEY_LIGHT_ELEVATION,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._azimuth: float = float(azimuth_deg)
        self._elevation: float = float(elevation_deg)
        self._dragging: bool = False
        self.setFixedHeight(144)
        self.setMinimumWidth(144)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag orb to aim the key light (double-click to reset)")

    def azimuth(self) -> float:
        return self._azimuth

    def elevation(self) -> float:
        return self._elevation

    def set_angles(self, azimuth_deg: float, elevation_deg: float, emit_signal: bool = False) -> None:
        az = float(azimuth_deg) % 360.0
        el = max(5.0, min(89.0, float(elevation_deg)))
        self._azimuth = az
        self._elevation = el
        self.update()
        if emit_signal:
            self.light_changed.emit(self._azimuth, self._elevation)

    def _disc_geometry(self) -> tuple[float, float, float]:
        cx = self.width() * 0.5
        cy = self.height() * 0.5
        radius = max(44.0, min(self.width(), self.height()) * 0.44)
        return cx, cy, radius

    def _update_from_pos(self, px: float, py: float) -> None:
        cx, cy, radius = self._disc_geometry()
        nx = (px - cx) / max(1.0, radius)
        ny = -(py - cy) / max(1.0, radius)  # +y is screen-up
        r = math.hypot(nx, ny)
        max_r = math.cos(math.radians(5.0))
        if r > max_r:
            nx *= max_r / r
            ny *= max_r / r
            r = max_r
        el = math.degrees(math.acos(max(0.0, min(1.0, r))))
        az = (math.degrees(math.atan2(ny, nx)) + 360.0) % 360.0
        self._azimuth = round(az, 1)
        self._elevation = round(max(5.0, min(89.0, el)), 1)
        self.update()
        self.light_changed.emit(self._azimuth, self._elevation)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self._update_from_pos(float(event.position().x()), float(event.position().y()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            self._update_from_pos(float(event.position().x()), float(event.position().y()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self.light_committed.emit(self._azimuth, self._elevation)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._azimuth = DEFAULT_KEY_LIGHT_AZIMUTH
            self._elevation = DEFAULT_KEY_LIGHT_ELEVATION
            self.update()
            self.light_changed.emit(self._azimuth, self._elevation)
            self.light_committed.emit(self._azimuth, self._elevation)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx, cy, outer_r = self._disc_geometry()
        lx, ly, _lz = key_light_direction_cam(self._azimuth, self._elevation)

        # Outer recessed hemisphere well
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(PALETTE["well"]))
        p.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

        # Subtle mid elevation ring
        p.setPen(QPen(QColor(255, 255, 255, 16), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), outer_r * 0.68, outer_r * 0.68)

        # Shaded inner reference sphere lit by the live (lx, ly) direction
        sphere_r = outer_r * 0.62
        fx = cx + lx * sphere_r * 0.52
        fy = cy - ly * sphere_r * 0.52
        grad = QRadialGradient(QPointF(cx, cy), sphere_r, QPointF(fx, fy))
        grad.setColorAt(0.0, QColor("#C8D8E4"))
        grad.setColorAt(0.42, QColor("#5D7387"))
        grad.setColorAt(0.82, QColor("#25323E"))
        grad.setColorAt(1.0, QColor("#121920"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QPointF(cx, cy), sphere_r, sphere_r)

        # Draggable seafoam-teal orb at orthographic projection (lx, -ly)
        ox = cx + lx * outer_r * 0.90
        oy = cy - ly * outer_r * 0.90
        halo = QRadialGradient(QPointF(ox, oy), 16.0)
        halo.setColorAt(0.0, QColor(93, 181, 177, 130))
        halo.setColorAt(1.0, QColor(93, 181, 177, 0))
        p.setBrush(QBrush(halo))
        p.drawEllipse(QPointF(ox, oy), 16.0, 16.0)

        p.setBrush(QColor("#7BD3CF"))
        p.setPen(QPen(QColor("#E8EEF2"), 1.2))
        p.drawEllipse(QPointF(ox, oy), 5.6, 5.6)


class FinishSpherePicker(QWidget):
    """5 real material finish spheres (Studio, Chalk, Flat, Metallic, Glossy) lit by live Key Light."""

    currentTextChanged = Signal(str)

    _FINISH_SPECS = (
        ("Studio", 0.08, 0.35),
        ("Chalk", 0.00, 0.88),
        ("Flat", 0.00, 1.00),
        ("Metallic", 0.80, 0.18),
        ("Glossy", 0.08, 0.08),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items = [spec[0] for spec in self._FINISH_SPECS]
        self._index: int = 0
        self._hover_idx: int = -1
        self._lx, self._ly, self._lz = key_light_direction_cam(
            DEFAULT_KEY_LIGHT_AZIMUTH, DEFAULT_KEY_LIGHT_ELEVATION
        )
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_light_direction(self, azimuth_deg: float, elevation_deg: float) -> None:
        self._lx, self._ly, self._lz = key_light_direction_cam(azimuth_deg, elevation_deg)
        self.update()

    def count(self) -> int:
        return len(self._items)

    def itemText(self, index: int) -> str:
        if 0 <= index < len(self._items):
            return self._items[index]
        return ""

    def findText(self, text: str) -> int:
        low = str(text).strip().lower()
        for i, name in enumerate(self._items):
            if name.lower() == low:
                return i
        return -1

    def currentIndex(self) -> int:
        return self._index

    def setCurrentIndex(self, index: int) -> None:
        if 0 <= index < len(self._items) and index != self._index:
            self._index = index
            self.update()
            self.currentTextChanged.emit(self._items[index])

    def currentText(self) -> str:
        return self._items[self._index]

    def setCurrentText(self, text: str) -> None:
        idx = self.findText(text)
        if idx >= 0:
            self.setCurrentIndex(idx)

    def _hit_index(self, x: float) -> int:
        n = len(self._items)
        return max(0, min(n - 1, int(x / max(1.0, self.width() / n))))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        idx = self._hit_index(float(event.position().x()))
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hover_idx = -1
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_index(float(event.position().x()))
            if idx != self._index:
                self._index = idx
                self.update()
                self.currentTextChanged.emit(self._items[idx])
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        n = len(self._FINISH_SPECS)
        cell_w = float(self.width()) / n
        sph_r = min(19.0, cell_w * 0.34)
        cy = 23.0

        f = self.font()
        f.setPointSizeF(7.6)

        for i, (name, metallic, rough) in enumerate(self._FINISH_SPECS):
            cx = (i + 0.5) * cell_w
            selected = i == self._index
            hovered = i == self._hover_idx

            if hovered and not selected:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, 10))
                p.drawRoundedRect(QRectF(i * cell_w + 2.0, 1.0, cell_w - 4.0, self.height() - 2.0), 8.0, 8.0)

            # Match ATMOS roughness/metallic material character
            fx = cx + self._lx * sph_r * 0.55
            fy = cy - self._ly * sph_r * 0.55
            grad = QRadialGradient(QPointF(cx, cy), sph_r * 1.12, QPointF(fx, fy))
            if name == "Flat":
                grad.setColorAt(0.0, QColor("#7EA9A7"))
                grad.setColorAt(0.75, QColor("#5F8D8B"))
                grad.setColorAt(1.0, QColor("#4A7371"))
            elif name == "Chalk":
                grad.setColorAt(0.0, QColor("#DCE4EA"))
                grad.setColorAt(0.55, QColor("#9FAAB3"))
                grad.setColorAt(1.0, QColor("#4B5560"))
            elif name == "Metallic":
                grad.setColorAt(0.0, QColor("#FFFFFF"))
                grad.setColorAt(0.24, QColor("#B9C7D4"))
                grad.setColorAt(0.62, QColor("#485766"))
                grad.setColorAt(1.0, QColor("#171E26"))
            elif name == "Glossy":
                grad.setColorAt(0.0, QColor("#FFFFFF"))
                grad.setColorAt(0.16, QColor("#678394"))
                grad.setColorAt(0.58, QColor("#24313D"))
                grad.setColorAt(1.0, QColor("#0F151B"))
            else:  # Studio
                grad.setColorAt(0.0, QColor("#E4ECF2"))
                grad.setColorAt(0.35, QColor("#8D9DA9"))
                grad.setColorAt(0.78, QColor("#3D4B57"))
                grad.setColorAt(1.0, QColor("#1B222A"))

            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(grad))
            p.drawEllipse(QPointF(cx, cy), sph_r, sph_r)

            # Sharp specular dot for glossy/metallic
            if rough < 0.25:
                p.setBrush(QColor(255, 255, 255, 210 if name == "Glossy" else 170))
                p.drawEllipse(QPointF(fx, fy), sph_r * (0.16 if name == "Glossy" else 0.24), sph_r * (0.12 if name == "Glossy" else 0.18))

            # Active ring
            if selected:
                p.setPen(QPen(QColor(PALETTE["accent"]), 1.8))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), sph_r + 2.6, sph_r + 2.6)

            f.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Normal)
            p.setFont(f)
            p.setPen(QColor(PALETTE["text"] if selected else PALETTE["text_muted"]))
            p.drawText(
                QRectF(i * cell_w, cy + sph_r + 4.0, cell_w, 18.0),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                name,
            )


class PaletteSwatchPicker(QWidget):
    """3 borderless tonal palette rows displaying live element color dots for the loaded structure."""

    currentTextChanged = Signal(str)

    _PALETTES = (
        ("jmol", "Jmol"),
        ("okabe_ito", "Okabe-Ito"),
        ("tol_muted", "Tol Muted"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items = [p[0] for p in self._PALETTES]
        self._index: int = 0
        self._hover_idx: int = -1
        self._symbols: list[str] = ["Pt", "C", "O", "N", "H"]
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(92)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_structure_symbols(self, symbols: list[str]) -> None:
        seen: list[str] = []
        for s in symbols:
            if s not in seen:
                seen.append(s)
            if len(seen) >= 6:
                break
        if seen:
            self._symbols = seen
            self.update()

    def count(self) -> int:
        return len(self._items)

    def itemText(self, index: int) -> str:
        if 0 <= index < len(self._items):
            return self._items[index]
        return ""

    def findText(self, text: str) -> int:
        low = str(text).strip().lower()
        for i, (key, disp) in enumerate(self._PALETTES):
            if key == low or disp.lower() == low:
                return i
        return -1

    def currentIndex(self) -> int:
        return self._index

    def setCurrentIndex(self, index: int) -> None:
        if 0 <= index < len(self._items) and index != self._index:
            self._index = index
            self.update()
            self.currentTextChanged.emit(self._items[index])

    def currentText(self) -> str:
        return self._items[self._index]

    def setCurrentText(self, text: str) -> None:
        idx = self.findText(text)
        if idx >= 0:
            self.setCurrentIndex(idx)

    def _hit_row(self, y: float) -> int:
        n = len(self._PALETTES)
        return max(0, min(n - 1, int(y / max(1.0, self.height() / n))))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        idx = self._hit_row(float(event.position().y()))
        if idx != self._hover_idx:
            self._hover_idx = idx
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hover_idx = -1
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_row(float(event.position().y()))
            if idx != self._index:
                self._index = idx
                self.update()
                self.currentTextChanged.emit(self._items[idx])
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event: Any) -> None:
        from ..elements import resolve_element_color

        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        n = len(self._PALETTES)
        row_h = float(self.height()) / n
        f = self.font()
        f.setPointSizeF(8.5)

        for i, (key, label) in enumerate(self._PALETTES):
            selected = i == self._index
            hovered = i == self._hover_idx
            rect = QRectF(0.0, i * row_h + 1.5, float(self.width()), row_h - 3.0)

            if selected:
                bg = QColor(PALETTE["surface"])
            elif hovered:
                bg = QColor(PALETTE["card"])
            else:
                bg = QColor(255, 255, 255, 8)

            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(bg)
            p.drawRoundedRect(rect, 7.0, 7.0)

            # Active left indicator dot
            p.setBrush(QColor(PALETTE["accent"]) if selected else QColor(PALETTE["text_disabled"]))
            p.drawEllipse(QPointF(rect.left() + 11.0, rect.center().y()), 3.0 if selected else 2.2, 3.0 if selected else 2.2)

            f.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Medium)
            p.setFont(f)
            p.setPen(QColor(PALETTE["text"] if selected else PALETTE["text_muted"]))
            p.drawText(
                QRectF(rect.left() + 20.0, rect.top(), 92.0, rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                label,
            )

            # Dynamic loaded-structure element color dots on the right
            syms = self._symbols[:5]
            dot_r = 4.2
            gap = 12.5
            start_x = rect.right() - 12.0 - (len(syms) - 1) * gap
            cy = rect.center().y()
            for j, sym in enumerate(syms):
                hex_col = resolve_element_color(sym, {"elements": {"color_palette": key}})
                col = QColor(hex_col)
                p.setBrush(col)
                p.setPen(QPen(QColor(0, 0, 0, 70), 0.7))
                p.drawEllipse(QPointF(start_x + j * gap, cy), dot_r, dot_r)
