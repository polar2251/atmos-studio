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
    QPushButton,
    QSizePolicy,
    QSlider,
    QStyle,
    QVBoxLayout,
    QWidget,
)

from .theme import PALETTE

DEFAULT_KEY_LIGHT_AZIMUTH = 126.0
DEFAULT_KEY_LIGHT_ELEVATION = 38.0


def _px_font(base: QFont, px: int, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    """Return an antialiased pixel-sized font derived from ``base``."""
    f = QFont(base)
    f.setPixelSize(int(px))
    f.setWeight(weight)
    f.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return f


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
    """Crisp section heading matching studio inspector typography."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("SectionHeader")
        font = _px_font(self.font(), 14, QFont.Weight.DemiBold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.2)
        self.setFont(font)


class ScopeHeaderLabel(QLabel):
    """Two-tone 'Scope: Scene' / 'Scope: Selected (N)' label preserving plain text() API."""

    def __init__(self, text: str = "Scope: Scene", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("ScopeLabel")
        self.setFixedHeight(26)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        txt = self.text()
        if ":" in txt:
            prefix, val = txt.split(":", 1)
            prefix_s = prefix + ":"
            val_s = val
        else:
            prefix_s = txt
            val_s = ""

        f_pre = _px_font(self.font(), 14, QFont.Weight.Normal)
        p.setFont(f_pre)
        p.setPen(QColor("#8694A2"))
        r = QRectF(self.rect())
        p.drawText(r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, prefix_s)
        pre_w = p.fontMetrics().horizontalAdvance(prefix_s)

        if val_s:
            f_val = _px_font(self.font(), 14, QFont.Weight.DemiBold)
            p.setFont(f_val)
            p.setPen(QColor("#EEF3F7"))
            p.drawText(
                QRectF(r.left() + pre_w, r.top(), max(0.0, r.width() - pre_w), r.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                val_s,
            )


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
        return QSize(text_w + 52, max(28, fm.height() + 10))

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
        label_rect = QRectF(0, 0, max(0, r.width() - 44), r.height())
        p.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())

        # Right pill track (34x19)
        tw, th = 34.0, 19.0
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
        diam = 15.0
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
        self.setFixedHeight(34)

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
        return QSize(fm.horizontalAdvance(self.text()) + 34, 34)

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
        p.drawRoundedRect(r, 8.0, 8.0)

        # Status dot
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        p.drawEllipse(QPointF(r.left() + 12.0, r.center().y()), 3.2, 3.2)

        # Text
        f = _px_font(self.font(), 13, QFont.Weight.DemiBold if checked else QFont.Weight.Medium)
        p.setFont(f)
        p.setPen(txt)
        p.drawText(
            QRectF(r.left() + 21.0, r.top(), r.width() - 26.0, r.height()),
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
        f = _px_font(self.font(), 13, QFont.Weight.Medium)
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
        self.setFixedHeight(38)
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
        p.setBrush(QColor("#27323D"))
        p.drawRoundedRect(QRectF(tx, r.top() + pad, seg_w, seg_h), 6.5, 6.5)

        # Subtle vertical dividers between unselected adjacent items
        for i in range(1, n):
            if i != self._index and (i - 1) != self._index:
                dx = r.left() + pad + i * seg_w
                p.setPen(QPen(QColor(255, 255, 255, 16), 1.0))
                p.drawLine(QPointF(dx, r.top() + 7.0), QPointF(dx, r.bottom() - 7.0))

        f = _px_font(self.font(), 13, QFont.Weight.Medium)
        for i, (_canon, disp) in enumerate(self._items):
            cell = QRectF(r.left() + pad + i * seg_w, r.top() + pad, seg_w, seg_h)
            if i == self._hover_idx and i != self._index:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, 10))
                p.drawRoundedRect(cell, 7.0, 7.0)
            f.setWeight(QFont.Weight.DemiBold if i == self._index else QFont.Weight.Medium)
            p.setFont(f)
            p.setPen(QColor(PALETTE["text"] if i == self._index else PALETTE["text_muted"]))
            p.drawText(cell, Qt.AlignmentFlag.AlignCenter, disp)


class TopModeBar(QWidget):
    """Centered pill-track mode switcher with full mockup labels and generous geometry."""

    mode_clicked = Signal(int)

    def __init__(self, items: list[tuple[int, str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._all_items = [(int(idx), str(label), str(tip)) for idx, label, tip in items]
        self._visible_map: dict[int, bool] = {idx: True for idx, _, _ in self._all_items}
        self._active_idx: int = self._all_items[0][0] if self._all_items else 0
        self._inspector_open: bool = True
        self._hover_pos: int = -1
        self._anim_x: float = 0.0
        self._anim_w: float = 84.0
        self._anim = QPropertyAnimation(self, b"thumb_x", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def _get_thumb_x(self) -> float:
        return self._anim_x

    def _set_thumb_x(self, val: float) -> None:
        self._anim_x = float(val)
        self.update()

    thumb_x = Property(float, _get_thumb_x, _set_thumb_x)

    def _visible_items(self) -> list[tuple[int, str, str]]:
        return [it for it in self._all_items if self._visible_map.get(it[0], True)]

    def _natural_segment_widths(self) -> list[tuple[int, str, str, float]]:
        vis = self._visible_items()
        if not vis:
            return []
        fm = QFontMetrics(_px_font(self.font(), 14, QFont.Weight.DemiBold))
        return [(idx, label, tip, float(fm.horizontalAdvance(label) + 26)) for idx, label, tip in vis]

    def _segment_rects(self) -> list[tuple[int, str, str, QRectF]]:
        nat = self._natural_segment_widths()
        if not nat:
            return []
        pad = 3.5
        nat_sum = sum(w for _, _, _, w in nat)
        avail = float(self.width()) - pad * 2.0
        scale = min(1.0, avail / max(1.0, nat_sum)) if self.width() > 20 else 1.0
        x = pad
        out: list[tuple[int, str, str, QRectF]] = []
        h = max(24.0, float(self.height() or 40) - pad * 2.0)
        for idx, label, tip, raw_w in nat:
            w = raw_w * scale
            out.append((idx, label, tip, QRectF(x, pad, w, h)))
            x += w
        return out

    def sizeHint(self) -> QSize:
        nat = self._natural_segment_widths()
        total_w = int(math.ceil(sum(w for _, _, _, w in nat) + 7.0)) if nat else 140
        return QSize(min(560, total_w), 40)

    def minimumSizeHint(self) -> QSize:
        nat = self._natural_segment_widths()
        total_w = int(math.ceil(sum(w for _, _, _, w in nat) + 7.0)) if nat else 140
        return QSize(min(180, total_w), 40)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._anim.stop()
        segs = self._segment_rects()
        active_seg = next((rect for idx, _, _, rect in segs if idx == self._active_idx), None)
        if active_seg is not None:
            self._anim_x = active_seg.left()
            self._anim_w = active_seg.width()

    def set_tab_visible(self, tab_idx: int, visible: bool) -> None:
        val = bool(visible)
        if self._visible_map.get(int(tab_idx)) == val:
            return
        self._visible_map[int(tab_idx)] = val
        self.updateGeometry()
        self.update()

    def set_active_tab(self, tab_idx: int, inspector_open: bool = True) -> None:
        self._active_idx = int(tab_idx)
        self._inspector_open = bool(inspector_open)
        segs = self._segment_rects()
        target_rect = next((rect for idx, _, _, rect in segs if idx == self._active_idx), None)
        if target_rect is not None:
            self._anim_w = target_rect.width()
            if not self.isVisible() or not self._inspector_open:
                self._anim.stop()
                self._anim_x = target_rect.left()
            else:
                self._anim.stop()
                self._anim.setStartValue(self._anim_x)
                self._anim.setEndValue(target_rect.left())
                self._anim.start()
        self.update()

    def _hit_pos(self, x: float) -> int:
        for i, (_idx, _lbl, _tip, rect) in enumerate(self._segment_rects()):
            if rect.left() <= x <= rect.right():
                return i
        return -1

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = self._hit_pos(float(event.position().x()))
        if pos != self._hover_pos:
            self._hover_pos = pos
            segs = self._segment_rects()
            if 0 <= pos < len(segs):
                self.setToolTip(segs[pos][2])
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hover_pos = -1
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            pos = self._hit_pos(float(event.position().x()))
            segs = self._segment_rects()
            if 0 <= pos < len(segs):
                self.mode_clicked.emit(segs[pos][0])
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, _event: Any) -> None:
        segs = self._segment_rects()
        if not segs:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(255, 255, 255, 10), 1.0))
        p.setBrush(QColor("#0F141A"))
        p.drawRoundedRect(r, 10.5, 10.5)

        active_seg = next((rect for idx, _, _, rect in segs if idx == self._active_idx), None)
        if self._inspector_open and active_seg is not None:
            ax = self._anim_x if self._anim.state() == QPropertyAnimation.State.Running else active_seg.left()
            aw = self._anim_w if self._anim.state() == QPropertyAnimation.State.Running else active_seg.width()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#27323D"))
            p.drawRoundedRect(QRectF(ax, active_seg.top(), aw, active_seg.height()), 8.0, 8.0)

        nat_sum = sum(w for _, _, _, w in self._natural_segment_widths())
        ratio = (self.width() - 7.0) / max(1.0, nat_sum) if self.width() > 20 else 1.0
        px_sz = 14 if ratio >= 0.90 else (13 if ratio >= 0.78 else (12 if ratio >= 0.68 else 11))
        f = _px_font(self.font(), px_sz, QFont.Weight.Medium)
        for i, (idx, label, _tip, rect) in enumerate(segs):
            selected = self._inspector_open and idx == self._active_idx
            if i == self._hover_pos and not selected:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, 10))
                p.drawRoundedRect(rect, 8.0, 8.0)
            f.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Medium)
            p.setFont(f)
            p.setPen(QColor(PALETTE["text"] if selected else PALETTE["text_muted"]))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)


class KeyLightHemisphereWidget(QWidget):
    """Interactive 2D Key Light Hemisphere dome controlling camera-space (azimuth, elevation)."""

    light_changed = Signal(float, float)
    light_committed = Signal(float, float)
    reset_requested = Signal()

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
        self.setFixedHeight(180)
        self.setMinimumWidth(180)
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
        radius = max(52.0, min(self.width(), self.height()) * 0.45)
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
            self.reset_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx, cy, outer_r = self._disc_geometry()
        lx, ly, _lz = key_light_direction_cam(self._azimuth, self._elevation)

        # Outer dark recessed hemisphere well with subtle radial rim falloff
        well_grad = QRadialGradient(QPointF(cx, cy), outer_r)
        well_grad.setColorAt(0.0, QColor("#0B0F14"))
        well_grad.setColorAt(0.76, QColor("#0D1218"))
        well_grad.setColorAt(1.0, QColor("#121922"))
        p.setPen(QPen(QColor(255, 255, 255, 12), 1.0))
        p.setBrush(QBrush(well_grad))
        p.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

        # Ambient key-light spillover glow in the well behind the orb
        ox = cx + lx * outer_r * 0.86
        oy = cy - ly * outer_r * 0.86
        spill = QRadialGradient(QPointF(ox, oy), outer_r * 0.65)
        spill.setColorAt(0.0, QColor(93, 212, 198, 48))
        spill.setColorAt(0.55, QColor(79, 163, 160, 14))
        spill.setColorAt(1.0, QColor(79, 163, 160, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(spill))
        p.drawEllipse(QPointF(cx, cy), outer_r, outer_r)

        # Large softly shaded reference sphere lit by the live (lx, ly) direction
        sphere_r = outer_r * 0.69
        fx = cx + lx * sphere_r * 0.54
        fy = cy - ly * sphere_r * 0.54
        grad = QRadialGradient(QPointF(cx, cy), sphere_r * 1.18, QPointF(fx, fy))
        grad.setColorAt(0.0, QColor("#B9C9D6"))
        grad.setColorAt(0.28, QColor("#7B8FA1"))
        grad.setColorAt(0.68, QColor("#364554"))
        grad.setColorAt(0.92, QColor("#1B242E"))
        grad.setColorAt(1.0, QColor("#11171E"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(grad))
        p.drawEllipse(QPointF(cx, cy), sphere_r, sphere_r)

        # Subtle crisp rim highlight on sphere edge facing light
        p.setPen(QPen(QColor(210, 228, 240, 24), 0.9))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(cx, cy), sphere_r - 0.5, sphere_r - 0.5)

        # Luminous seafoam-teal orb at orthographic projection (lx, -ly)
        halo = QRadialGradient(QPointF(ox, oy), 18.0)
        halo.setColorAt(0.0, QColor(120, 232, 214, 155))
        halo.setColorAt(0.45, QColor(93, 196, 184, 52))
        halo.setColorAt(1.0, QColor(79, 163, 160, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(halo))
        p.drawEllipse(QPointF(ox, oy), 18.0, 18.0)

        p.setBrush(QColor("#8AE6D8"))
        p.setPen(QPen(QColor("#E8FBF8"), 1.2))
        p.drawEllipse(QPointF(ox, oy), 6.2, 6.2)


class _AngleValueCell(QWidget):
    """Click-to-edit / horizontal drag-scrub numeric angle cell (zero spinbox arrows)."""

    valueChanged = Signal(float)
    valueCommitted = Signal(float)

    def __init__(
        self,
        title: str,
        value: float,
        minimum: float,
        maximum: float,
        wrap: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._title = title
        self._value = float(value)
        self._min = float(minimum)
        self._max = float(maximum)
        self._wrap = bool(wrap)
        self._dragging = False
        self._drag_start_x = 0.0
        self._drag_start_val = self._value
        self._moved = False
        self._hovered = False
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setFixedHeight(64)
        self.setToolTip(f"Drag horizontally or click to edit {title}")

        self._editor = QLineEdit(self)
        self._editor.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._editor.hide()
        self._editor.setStyleSheet(
            f"QLineEdit {{ background: {PALETTE['well']}; color: {PALETTE['text']}; "
            f"border: 1px solid {PALETTE['accent']}; border-radius: 6px; "
            f"font-size: 15px; font-weight: 600; padding: 1px 4px; }}"
        )
        self._editor.returnPressed.connect(self._commit_editor)
        self._editor.editingFinished.connect(self._commit_editor)

    def value(self) -> float:
        return self._value

    def setValue(self, val: float) -> None:
        v = float(val)
        if self._wrap:
            v = v % 360.0
        else:
            v = max(self._min, min(self._max, v))
        if abs(v - self._value) > 1e-4:
            self._value = round(v, 1)
            self.update()
            if not self.signalsBlocked():
                self.valueChanged.emit(self._value)
        else:
            self.update()

    def _open_editor(self) -> None:
        self._editor.setText(f"{self._value:.0f}" if abs(self._value - round(self._value)) < 0.05 else f"{self._value:.1f}")
        self._editor.setGeometry(14, 22, max(44, self.width() - 28), 24)
        self._editor.show()
        self._editor.setFocus()
        self._editor.selectAll()

    def _commit_editor(self) -> None:
        if not self._editor.isVisible():
            return
        raw = self._editor.text().strip().rstrip("°").strip()
        self._editor.hide()
        prev = self._value
        try:
            self.setValue(float(raw))
        except ValueError:
            return
        if abs(self._value - prev) > 1e-4 and not self.signalsBlocked():
            self.valueCommitted.emit(self._value)

    def enterEvent(self, event: Any) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._moved = False
            self._drag_start_x = float(event.position().x())
            self._drag_start_val = self._value
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            dx = float(event.position().x()) - self._drag_start_x
            if abs(dx) >= 3.0:
                self._moved = True
            if self._moved:
                step = 1.0 if self._wrap else 0.5
                self.setValue(self._drag_start_val + dx * step)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            was_moved = self._moved
            self._dragging = False
            if not was_moved:
                self._open_editor()
            elif abs(self._value - self._drag_start_val) > 1e-4 and not self.signalsBlocked():
                self.valueCommitted.emit(self._value)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._hovered:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 8))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 7.0, 7.0)

        f_lbl = _px_font(self.font(), 12, QFont.Weight.Medium)
        p.setFont(f_lbl)
        p.setPen(QColor("#8E9CA8"))
        p.drawText(QRectF(0, 8, self.width(), 17), Qt.AlignmentFlag.AlignCenter, self._title)

        if not self._editor.isVisible():
            f_val = _px_font(self.font(), 18, QFont.Weight.DemiBold)
            p.setFont(f_val)
            p.setPen(QColor("#F1F5F9"))
            txt = f"{round(self._value):.0f}°" if abs(self._value - round(self._value)) < 0.05 else f"{self._value:.1f}°"
            p.drawText(QRectF(0, 26, self.width(), 29), Qt.AlignmentFlag.AlignCenter, txt)


class AngleReadoutCard(QWidget):
    """Unified elevated Azimuth | Elevation readout card matching the studio mockup."""

    def __init__(
        self,
        azimuth_deg: float = DEFAULT_KEY_LIGHT_AZIMUTH,
        elevation_deg: float = DEFAULT_KEY_LIGHT_ELEVATION,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setFixedHeight(64)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(0)
        self.azimuth_cell = _AngleValueCell("Azimuth", azimuth_deg, 0.0, 360.0, wrap=True, parent=self)
        self.elevation_cell = _AngleValueCell("Elevation", elevation_deg, 5.0, 89.0, wrap=False, parent=self)
        lay.addWidget(self.azimuth_cell, 1)
        div = QFrame(self)
        div.setFixedSize(1, 28)
        div.setStyleSheet("background: rgba(255, 255, 255, 0.08); border: none;")
        lay.addWidget(div, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.elevation_cell, 1)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(255, 255, 255, 12), 1.0))
        p.setBrush(QColor(PALETTE["card"]))
        p.drawRoundedRect(r, 10.0, 10.0)


class BackdropDotPicker(QWidget):
    """3 circular viewport backdrop swatches (Dark, White, Transparent) for the top workspace bar."""

    mode_selected = Signal(str)

    _MODES = (
        ("Dark", "#0E1216", "Dark canvas backdrop"),
        ("White", "#F1F5F9", "White canvas backdrop"),
        ("Transparent", "checker", "Transparent checkerboard backdrop"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active: str = "Dark"
        self._hover_idx: int = -1
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(84, 34)
        self.setToolTip("Canvas Backdrop (Dark / White / Transparent)")

    def sizeHint(self) -> QSize:
        return QSize(84, 34)

    def currentText(self) -> str:
        return self._active

    def setCurrentText(self, text: str) -> None:
        low = str(text).strip().lower()
        for label, _, _ in self._MODES:
            if label.lower() == low:
                self._active = label
                self.update()
                return
        self._active = ""
        self.update()

    def clearSelection(self) -> None:
        self._active = ""
        self.update()

    def _dot_centers(self) -> list[tuple[float, float, str]]:
        cy = self.height() * 0.5
        return [(16.0 + i * 26.0, cy, item[0]) for i, item in enumerate(self._MODES)]

    def _hit_index(self, x: float) -> int:
        best_i = -1
        best_d = 1e9
        for i, (cx, _cy, _lbl) in enumerate(self._dot_centers()):
            d = abs(x - cx)
            if d < 13.0 and d < best_d:
                best_d = d
                best_i = i
        return best_i

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        idx = self._hit_index(float(event.position().x()))
        if idx != self._hover_idx:
            self._hover_idx = idx
            if 0 <= idx < len(self._MODES):
                self.setToolTip(self._MODES[idx][2])
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hover_idx = -1
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            idx = self._hit_index(float(event.position().x()))
            if 0 <= idx < len(self._MODES):
                lbl = self._MODES[idx][0]
                self._active = lbl
                self.update()
                self.mode_selected.emit(lbl)
                event.accept()
                return
        super().mousePressEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = 7.4
        for i, (cx, cy, label) in enumerate(self._dot_centers()):
            selected = label.lower() == self._active.lower()
            hovered = i == self._hover_idx
            spec = self._MODES[i][1]
            if selected:
                p.setPen(QPen(QColor(PALETTE["accent"]), 1.8))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), r + 3.4, r + 3.4)
            elif hovered:
                p.setPen(QPen(QColor(255, 255, 255, 76), 1.1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), r + 2.8, r + 2.8)

            if spec == "checker":
                path = QPainterPath()
                path.addEllipse(QPointF(cx, cy), r, r)
                p.save()
                p.setClipPath(path)
                p.fillRect(QRectF(cx - r, cy - r, r * 2, r * 2), QColor("#CBD5E1"))
                step = 3.2
                for row in range(5):
                    for col in range(5):
                        if (row + col) & 1:
                            p.fillRect(QRectF(cx - r + col * step, cy - r + row * step, step, step), QColor("#64748B"))
                p.restore()
                p.setPen(QPen(QColor(255, 255, 255, 40), 0.8))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), r, r)
            else:
                p.setBrush(QColor(spec))
                edge = QColor(255, 255, 255, 58) if label == "Dark" else QColor(15, 23, 42, 48)
                p.setPen(QPen(edge, 0.9))
                p.drawEllipse(QPointF(cx, cy), r, r)


class VectorIconButton(QPushButton):
    """Borderless vector icon button painted with QPainter (undo, redo, inspector, more, chevron)."""

    def __init__(self, icon_kind: str, tooltip: str = "", size: int = 28, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._kind = icon_kind
        self._size = int(size)
        self._hovered = False
        self.setFixedSize(self._size, self._size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if tooltip:
            self.setToolTip(tooltip)
        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0px; }")

    def sizeHint(self) -> QSize:
        return QSize(self._size, self._size)

    def minimumSizeHint(self) -> QSize:
        return QSize(self._size, self._size)

    def enterEvent(self, event: Any) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        if self.isDown():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(PALETTE["surface_hover"]))
            p.drawRoundedRect(r, 7.0, 7.0)
        elif self._hovered and self.isEnabled():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(PALETTE["surface"]))
            p.drawRoundedRect(r, 7.0, 7.0)

        col = QColor(PALETTE["text"] if (self._hovered and self.isEnabled()) else (PALETTE["text_muted"] if self.isEnabled() else PALETTE["text_disabled"]))
        sc = max(0.82, self._size / 28.0)
        pen = QPen(col, max(1.45, 1.5 * sc), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        cx, cy = r.center().x(), r.center().y()

        if self._kind == "undo":
            path = QPainterPath()
            path.moveTo(cx - 5.2 * sc, cy - 1.5 * sc)
            path.lineTo(cx + 1.5 * sc, cy - 1.5 * sc)
            path.arcTo(QRectF(cx - 2.0 * sc, cy - 1.5 * sc, 7.2 * sc, 6.8 * sc), 90, -180)
            path.lineTo(cx - 2.0 * sc, cy + 5.3 * sc)
            p.drawPath(path)
            p.drawLine(QPointF(cx - 5.2 * sc, cy - 1.5 * sc), QPointF(cx - 2.3 * sc, cy - 4.4 * sc))
            p.drawLine(QPointF(cx - 5.2 * sc, cy - 1.5 * sc), QPointF(cx - 2.3 * sc, cy + 1.4 * sc))
        elif self._kind == "redo":
            path = QPainterPath()
            path.moveTo(cx + 5.2 * sc, cy - 1.5 * sc)
            path.lineTo(cx - 1.5 * sc, cy - 1.5 * sc)
            path.arcTo(QRectF(cx - 5.2 * sc, cy - 1.5 * sc, 7.2 * sc, 6.8 * sc), 90, 180)
            path.lineTo(cx + 2.0 * sc, cy + 5.3 * sc)
            p.drawPath(path)
            p.drawLine(QPointF(cx + 5.2 * sc, cy - 1.5 * sc), QPointF(cx + 2.3 * sc, cy - 4.4 * sc))
            p.drawLine(QPointF(cx + 5.2 * sc, cy - 1.5 * sc), QPointF(cx + 2.3 * sc, cy + 1.4 * sc))
        elif self._kind == "inspector":
            box = QRectF(cx - 6.8 * sc, cy - 5.4 * sc, 13.6 * sc, 10.8 * sc)
            p.drawRoundedRect(box, 2.2 * sc, 2.2 * sc)
            p.drawLine(QPointF(cx + 2.0 * sc, cy - 5.2 * sc), QPointF(cx + 2.0 * sc, cy + 5.2 * sc))
        elif self._kind == "more":
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            for dx in (-4.8 * sc, 0.0, 4.8 * sc):
                p.drawEllipse(QPointF(cx + dx, cy), 1.4 * sc, 1.4 * sc)
        elif self._kind == "chevron_down":
            path = QPainterPath()
            path.moveTo(cx - 3.6 * sc, cy - 1.5 * sc)
            path.lineTo(cx, cy + 2.3 * sc)
            path.lineTo(cx + 3.6 * sc, cy - 1.5 * sc)
            p.drawPath(path)


class DocumentPillButton(QPushButton):
    """Top-bar borderless 2-line stacked document selector: filename over atom count + inline chevron."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._filename: str = "Open Structure"
        self._subtitle: str = "CIF · POSCAR · XYZ"
        self._hovered: bool = False
        self.setFixedHeight(44)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0px; }")

    def set_document_info(self, filename: str, subtitle: str = "") -> None:
        self._filename = filename.strip() or "Open Structure"
        self._subtitle = subtitle.strip() or ("CIF · POSCAR · XYZ" if self._filename == "Open Structure" else "")
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        fm_top = QFontMetrics(_px_font(self.font(), 15, QFont.Weight.Medium))
        fm_sub = QFontMetrics(_px_font(self.font(), 12, QFont.Weight.Normal))
        w_top = fm_top.horizontalAdvance(self._filename) + 16
        w_sub = (fm_sub.horizontalAdvance(self._subtitle) + 28) if self._subtitle else 28
        return QSize(max(108, min(184, max(w_top, w_sub))), 44)

    def minimumSizeHint(self) -> QSize:
        return QSize(108, 44)

    def enterEvent(self, event: Any) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect())
        if self.isDown() or self._hovered:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 255, 255, 18 if self.isDown() else 12))
            p.drawRoundedRect(r.adjusted(0.5, 1.0, -0.5, -1.0), 8.0, 8.0)

        f_top = _px_font(self.font(), 15, QFont.Weight.Medium)
        fm_top = QFontMetrics(f_top)
        avail_w = max(52, int(r.width() - 14))
        elided_name = fm_top.elidedText(self._filename, Qt.TextElideMode.ElideMiddle, avail_w)

        p.setFont(f_top)
        p.setPen(QColor("#F1F5F9"))
        p.drawText(
            QRectF(r.left() + 7.0, r.top() + 3.0, r.width() - 14.0, 20.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided_name,
        )

        f_sub = _px_font(self.font(), 12, QFont.Weight.Normal)
        fm_sub = QFontMetrics(f_sub)
        p.setFont(f_sub)
        p.setPen(QColor("#8E9CA8"))
        sub_txt = self._subtitle
        sub_w = fm_sub.horizontalAdvance(sub_txt) if sub_txt else 0
        if sub_txt:
            p.drawText(
                QRectF(r.left() + 7.0, r.top() + 23.5, max(0.0, r.width() - 24.0), 17.0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                sub_txt,
            )

        # Inline chevron immediately to the right of subtitle text
        cx = min(r.right() - 8.0, r.left() + 7.0 + min(sub_w, int(r.width() - 24)) + 9.0)
        cy = r.top() + 32.5
        pen = QPen(QColor("#8E9CA8"), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        path.moveTo(cx - 3.2, cy - 1.5)
        path.lineTo(cx, cy + 1.9)
        path.lineTo(cx + 3.2, cy - 1.5)
        p.drawPath(path)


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
        self.setFixedHeight(76)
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
        sph_r = min(21.0, cell_w * 0.35)
        cy = 25.0

        f = _px_font(self.font(), 12, QFont.Weight.Normal)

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
        ("jmol", "Jmol", "#475569"),
        ("okabe_ito", "Okabe-Ito", "#529B97"),
        ("tol_muted", "Tol Muted", "#8B7393"),
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items = [p[0] for p in self._PALETTES]
        self._index: int = 0
        self._hover_idx: int = -1
        self._symbols: list[str] = ["Pt", "C", "O", "N", "H"]
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(112)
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
        for i, (key, disp, _sig) in enumerate(self._PALETTES):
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
        outer = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(outer, 10.0, 10.0)

        # Single unified card surface
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(PALETTE["card"]))
        p.drawPath(clip_path)

        row_h = outer.height() / n
        f = _px_font(self.font(), 13, QFont.Weight.Medium)

        p.save()
        p.setClipPath(clip_path)
        for i, (key, label, sig_hex) in enumerate(self._PALETTES):
            selected = i == self._index
            hovered = i == self._hover_idx
            rect = QRectF(outer.left(), outer.top() + i * row_h, outer.width(), row_h)

            if selected:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(PALETTE["surface"]))
                p.drawRect(rect)
            elif hovered:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, 10))
                p.drawRect(rect)

            if i > 0:
                p.setPen(QPen(QColor(255, 255, 255, 14), 1.0))
                p.drawLine(QPointF(rect.left() + 10.0, rect.top()), QPointF(rect.right() - 10.0, rect.top()))

            # Signature palette indicator dot (brightened when active)
            sig_col = QColor(sig_hex)
            if selected:
                sig_col = sig_col.lighter(128)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(sig_col)
            p.drawEllipse(QPointF(rect.left() + 14.0, rect.center().y()), 4.0 if selected else 3.5, 4.0 if selected else 3.5)

            f.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Medium)
            p.setFont(f)
            p.setPen(QColor("#EDF2F7" if selected else PALETTE["text_muted"]))
            p.drawText(
                QRectF(rect.left() + 25.0, rect.top(), 96.0, rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                label,
            )

            # Dynamic loaded-structure element color dots on the right
            syms = self._symbols[:5]
            dot_r = 5.2
            gap = 14.2
            start_x = rect.right() - 14.0 - (len(syms) - 1) * gap
            cy = rect.center().y()
            for j, sym in enumerate(syms):
                hex_col = resolve_element_color(sym, {"elements": {"color_palette": key}})
                col = QColor(hex_col)
                p.setBrush(col)
                p.setPen(QPen(QColor(255, 255, 255, 26), 0.7))
                p.drawEllipse(QPointF(start_x + j * gap, cy), dot_r, dot_r)
        p.restore()

        p.setPen(QPen(QColor(255, 255, 255, 12), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(clip_path)
