"""Custom Apple-inspired borderless Qt6 widgets for ATMOS Studio."""

from __future__ import annotations

import math
from typing import Any, Callable

from PySide6.QtCore import (
    Property,
    QEasingCurve,
    QEvent,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionButton,
    QStyleOptionComboBox,
    QStyleOptionSpinBox,
    QStylePainter,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.finishes import FINISHES, normalize_finish_key, render_finish_preview

from .theme import PALETTE, apply_tabular_nums, normalize_ui_scale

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
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._ui_scale: float = 1.0
        self.set_ui_scale(1.0)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        font = _px_font(self.font(), max(11, round(14 * self._ui_scale)), QFont.Weight.DemiBold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.2)
        self.setFont(font)
        self.updateGeometry()
        self.update()


class ScopeHeaderLabel(QLabel):
    """Two-tone 'Scope: Scene' / 'Scope: Selected (N)' label preserving plain text() API."""

    def __init__(self, text: str = "Scope: Scene", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("ScopeLabel")
        self._ui_scale: float = 1.0
        self.setFixedHeight(26)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self.setFixedHeight(max(22, round(26 * self._ui_scale)))
        self.updateGeometry()
        self.update()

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

        px = max(11, round(14 * self._ui_scale))
        f_pre = _px_font(self.font(), px, QFont.Weight.Normal)
        p.setFont(f_pre)
        p.setPen(QColor("#8694A2"))
        r = QRectF(self.rect())
        p.drawText(r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, prefix_s)
        pre_w = p.fontMetrics().horizontalAdvance(prefix_s)

        if val_s:
            f_val = _px_font(self.font(), px, QFont.Weight.DemiBold)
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


class _FormattedComboDelegate(QStyledItemDelegate):
    """Render formatted human-friendly popup item labels while preserving raw item text."""

    def __init__(self, formatter: Callable[[str], str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._formatter = formatter

    def displayText(self, value: Any, locale: Any) -> str:
        raw = str(value or "")
        try:
            return str(self._formatter(raw))
        except (ValueError, TypeError, KeyError, AttributeError):
            return raw


class StyledComboBox(QComboBox):
    """Borderless QComboBox with a crisp QPainterPath chevron, optional display formatter, and rounded popup."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._display_formatter: Callable[[str], str] | None = None
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event: QWheelEvent) -> None:
        # Never change selection on accidental mouse wheel while scrolling the inspector.
        event.ignore()

    def set_display_formatter(self, formatter: Callable[[str], str] | None) -> None:
        """Format displayed label text in the combobox and popup without changing ``currentText()``."""
        self._display_formatter = formatter
        if formatter is not None:
            self.setItemDelegate(_FormattedComboDelegate(formatter, self))
        else:
            self.setItemDelegate(QStyledItemDelegate(self))
        self.update()

    def paintEvent(self, event: Any) -> None:
        if self._display_formatter is not None:
            sp = QStylePainter(self)
            opt = QStyleOptionComboBox()
            self.initStyleOption(opt)
            raw_txt = opt.currentText
            try:
                disp = str(self._display_formatter(raw_txt))
            except (ValueError, TypeError, KeyError, AttributeError):
                disp = raw_txt
            edit_r = self.style().subControlRect(
                QStyle.ComplexControl.CC_ComboBox,
                opt,
                QStyle.SubControl.SC_ComboBoxEditField,
                self,
            )
            avail_w = max(24, edit_r.width() - 4) if edit_r.isValid() else max(24, self.width() - 32)
            opt.currentText = QFontMetrics(self.font()).elidedText(disp, Qt.TextElideMode.ElideRight, avail_w)
            sp.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
            sp.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, opt)
            sp.end()
        else:
            super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cx = self.width() - 12.0
        cy = self.height() * 0.5
        path = QPainterPath()
        path.moveTo(cx - 3.6, cy - 1.6)
        path.lineTo(cx, cy + 2.2)
        path.lineTo(cx + 3.6, cy - 1.6)
        col = QColor(
            "#E6FBF9"
            if (self.isEnabled() and self.underMouse())
            else (PALETTE["text_muted"] if self.isEnabled() else PALETTE["text_disabled"])
        )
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
        except (RuntimeError, AttributeError):
            pass


def _paint_spinbox_chevrons(widget: QAbstractSpinBox, hover_sub: str = "") -> None:
    """Draw crisp antialiased ∧/∨ chevrons inside inset spinbox up/down sub-controls."""
    opt = QStyleOptionSpinBox()
    widget.initStyleOption(opt)
    st = widget.style()
    if st is None:
        return
    up_rect = st.subControlRect(
        QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxUp, widget
    )
    dn_rect = st.subControlRect(
        QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxDown, widget
    )
    if not up_rect.isValid() or not dn_rect.isValid():
        return

    step_flags = widget.stepEnabled()
    can_up = bool(widget.isEnabled() and (step_flags & QAbstractSpinBox.StepEnabledFlag.StepUpEnabled))
    can_dn = bool(widget.isEnabled() and (step_flags & QAbstractSpinBox.StepEnabledFlag.StepDownEnabled))

    p = QPainter(widget)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(Qt.BrushStyle.NoBrush)

    for rect, direction, enabled, is_hov in (
        (up_rect, -1.0, can_up, hover_sub == "up"),
        (dn_rect, 1.0, can_dn, hover_sub == "down"),
    ):
        cx = rect.center().x() + 0.5
        cy = rect.center().y() + 0.5
        half_w = min(3.2, max(2.2, rect.width() * 0.17))
        half_h = min(1.8, max(1.2, rect.height() * 0.15))
        path = QPainterPath()
        path.moveTo(cx - half_w, cy - direction * half_h)
        path.lineTo(cx, cy + direction * half_h)
        path.lineTo(cx + half_w, cy - direction * half_h)
        if not enabled:
            col = QColor(PALETTE["text_disabled"])
        elif is_hov:
            col = QColor("#E6FBF9")
        else:
            col = QColor(PALETTE["text_muted"])
        p.setPen(
            QPen(
                col,
                1.45 if is_hov else 1.3,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        p.drawPath(path)


def _spinbox_hit_sub(widget: QAbstractSpinBox, pos: Any) -> str:
    opt = QStyleOptionSpinBox()
    widget.initStyleOption(opt)
    st = widget.style()
    if st is None:
        return ""
    pt = pos.toPoint() if hasattr(pos, "toPoint") else pos
    sub = st.hitTestComplexControl(QStyle.ComplexControl.CC_SpinBox, opt, pt, widget)
    if sub == QStyle.SubControl.SC_SpinBoxUp:
        return "up"
    if sub == QStyle.SubControl.SC_SpinBoxDown:
        return "down"
    return ""


class StyledSpinBox(QSpinBox):
    """Borderless QSpinBox with flat inset stepper sub-buttons and crisp ∧/∨ chevrons."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("styled_spin", "true")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self._hover_sub: str = ""

    def wheelEvent(self, event: QWheelEvent) -> None:
        # Pass wheel events to enclosing scroll areas so inspector scrolling never alters values.
        event.ignore()

    def minimumSizeHint(self) -> QSize:
        sz = super().minimumSizeHint()
        if str(self.property("compact") or "").lower() == "true":
            return QSize(min(sz.width(), 48), sz.height())
        return sz

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        sub = _spinbox_hit_sub(self, event.position())
        if sub != self._hover_sub:
            self._hover_sub = sub
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        if self._hover_sub:
            self._hover_sub = ""
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event: Any) -> None:
        super().paintEvent(event)
        _paint_spinbox_chevrons(self, self._hover_sub)


class StyledDoubleSpinBox(QDoubleSpinBox):
    """Borderless QDoubleSpinBox with flat inset stepper sub-buttons and crisp ∧/∨ chevrons."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("styled_spin", "true")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self._hover_sub: str = ""

    def wheelEvent(self, event: QWheelEvent) -> None:
        # Pass wheel events to enclosing scroll areas so inspector scrolling never alters values.
        event.ignore()

    def minimumSizeHint(self) -> QSize:
        sz = super().minimumSizeHint()
        if str(self.property("compact") or "").lower() == "true":
            return QSize(min(sz.width(), 56), sz.height())
        return sz

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        sub = _spinbox_hit_sub(self, event.position())
        if sub != self._hover_sub:
            self._hover_sub = sub
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        if self._hover_sub:
            self._hover_sub = ""
            self.update()
        super().leaveEvent(event)

    def focusInEvent(self, event: Any) -> None:
        super().focusInEvent(event)
        if self.specialValueText() and self.value() <= self.minimum() + 1e-12:
            QTimer.singleShot(0, self.selectAll)

    def paintEvent(self, event: Any) -> None:
        super().paintEvent(event)
        _paint_spinbox_chevrons(self, self._hover_sub)


class ToggleSwitch(QCheckBox):
    """Compact macOS-style pill toggle switch subclassing QCheckBox for full API compatibility."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ui_scale: float = 1.0
        self._hovered: bool = False
        self._thumb_pos: float = 0.0
        self._anim = QPropertyAnimation(self, b"thumb_pos", self)
        self._anim.setDuration(95)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate_thumb)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self.setFont(_px_font(self.font(), max(11, round(13.5 * self._ui_scale)), QFont.Weight.Normal))
        self.updateGeometry()
        self.update()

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
        target = 1.0 if bool(checked) else 0.0
        if not self.isVisible() or self.signalsBlocked():
            self._anim.stop()
            self._thumb_pos = target
            self.update()

    def sizeHint(self) -> QSize:
        s = self._ui_scale
        fm = QFontMetrics(self.font())
        text_w = fm.horizontalAdvance(self.text()) if self.text() else 0
        return QSize(text_w + round(52 * s), max(round(28 * s), fm.height() + round(10 * s)))

    def hitButton(self, pos: Any) -> bool:
        return self.rect().contains(pos)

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
        r = self.rect()
        s = self._ui_scale

        if self._hovered and self.isEnabled():
            p.setPen(QPen(QColor(104, 198, 193, 120), 1.0))
            p.setBrush(QColor(82, 155, 151, 40))
            p.drawRoundedRect(QRectF(r).adjusted(0.5, 0.5, -0.5, -0.5), 7.0 * s, 7.0 * s)

        # Left label
        text_col = QColor(
            "#F6FAFA"
            if (self._hovered and self.isEnabled())
            else (PALETTE["text"] if self.isEnabled() else PALETTE["text_disabled"])
        )
        p.setPen(text_col)
        p.setFont(self.font())
        pad_x = 4.0 * s if self._hovered else 0.0
        label_rect = QRectF(pad_x, 0, max(0.0, r.width() - 44.0 * s - pad_x), r.height())
        p.drawText(label_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())

        # Right pill track (scaled from 34x19)
        tw, th = 34.0 * s, 19.0 * s
        tx = float(r.width()) - tw - (4.0 * s if self._hovered else 2.0)
        ty = (float(r.height()) - th) * 0.5
        if self._anim.state() != QPropertyAnimation.State.Running:
            self._thumb_pos = 1.0 if self.isChecked() else 0.0
        t = self._thumb_pos

        off_c = QColor(PALETTE["surface_hover"] if (self._hovered and self.isEnabled()) else PALETTE["surface"])
        on_c = QColor(PALETTE["accent_hover"] if (self._hovered and self.isEnabled()) else PALETTE["accent"])
        track_c = QColor(
            int(off_c.red() + (on_c.red() - off_c.red()) * t),
            int(off_c.green() + (on_c.green() - off_c.green()) * t),
            int(off_c.blue() + (on_c.blue() - off_c.blue()) * t),
        )
        if not self.isEnabled():
            track_c.setAlpha(110)

        p.setPen(
            QPen(QColor(104, 198, 193, 165), 1.2)
            if (self._hovered and self.isEnabled() and not self.hasFocus())
            else Qt.PenStyle.NoPen
        )
        p.setBrush(track_c)
        p.drawRoundedRect(QRectF(tx, ty, tw, th), th * 0.5, th * 0.5)

        if self.hasFocus():
            p.setPen(QPen(QColor(PALETTE["accent"]), 1.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(tx - 1.5, ty - 1.5, tw + 3.0, th + 3.0), (th + 3.0) * 0.5, (th + 3.0) * 0.5)

        # Thumb
        diam = 15.0 * s
        cx = tx + 2.0 * s + t * (tw - diam - 4.0 * s)
        cy = ty + 2.0 * s
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#F4F7FA" if self.isEnabled() else PALETTE["text_disabled"]))
        p.drawEllipse(QRectF(cx, cy, diam, diam))


class TonalToggleChip(QCheckBox):
    """Compact borderless toggle chip with smoothly animated tonal fill and status dot."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hovered = False
        self._ui_scale: float = 1.0
        self._check_pos: float = 0.0
        self._anim = QPropertyAnimation(self, b"check_pos", self)
        self._anim.setDuration(95)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._animate_check)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(34)

    def _get_check_pos(self) -> float:
        return self._check_pos

    def _set_check_pos(self, val: float) -> None:
        self._check_pos = float(val)
        self.update()

    check_pos = Property(float, _get_check_pos, _set_check_pos)

    def _animate_check(self, checked: bool) -> None:
        target = 1.0 if checked else 0.0
        if not self.isVisible():
            self._anim.stop()
            self._check_pos = target
            self.update()
            return
        self._anim.stop()
        self._anim.setStartValue(self._check_pos)
        self._anim.setEndValue(target)
        self._anim.start()

    def setChecked(self, checked: bool) -> None:
        super().setChecked(checked)
        target = 1.0 if bool(checked) else 0.0
        if not self.isVisible() or self.signalsBlocked():
            self._anim.stop()
            self._check_pos = target
            self.update()

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self.setFixedHeight(max(28, round(34 * self._ui_scale)))
        self.updateGeometry()
        self.update()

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
        s = self._ui_scale
        f = _px_font(self.font(), max(10, round(13 * s)), QFont.Weight.Medium)
        fm = QFontMetrics(f)
        return QSize(fm.horizontalAdvance(self.text()) + round(28 * s), max(28, round(34 * s)))

    @staticmethod
    def _lerp_color(c0: QColor, c1: QColor, t: float) -> QColor:
        u = max(0.0, min(1.0, float(t)))
        return QColor(
            int(round(c0.red() + (c1.red() - c0.red()) * u)),
            int(round(c0.green() + (c1.green() - c0.green()) * u)),
            int(round(c0.blue() + (c1.blue() - c0.blue()) * u)),
            int(round(c0.alpha() + (c1.alpha() - c0.alpha()) * u)),
        )

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        s = self._ui_scale
        checked = self.isChecked()
        if self._anim.state() != QPropertyAnimation.State.Running:
            self._check_pos = 1.0 if checked else 0.0
        t = self._check_pos

        bg_off = QColor("#293946") if (self._hovered and self.isEnabled()) else QColor(255, 255, 255, 8)
        bg_on = QColor(PALETTE["surface_hover"] if (self._hovered and self.isEnabled()) else PALETTE["surface"])
        bg = self._lerp_color(bg_off, bg_on, t)

        txt_off = QColor("#F6FAFA" if (self._hovered and self.isEnabled()) else PALETTE["text_muted"])
        txt_on = QColor("#FFFFFF" if (self._hovered and self.isEnabled()) else PALETTE["text"])
        txt = self._lerp_color(txt_off, txt_on, t)

        dot_off = QColor("#8DA7B8" if (self._hovered and self.isEnabled()) else PALETTE["text_disabled"])
        dot_off.setAlpha(190 if (self._hovered and self.isEnabled()) else 130)
        dot_on = QColor(PALETTE["accent_hover"] if (self._hovered and self.isEnabled()) else PALETTE["accent"])
        dot = self._lerp_color(dot_off, dot_on, t)

        if not self.isEnabled():
            txt = QColor(PALETTE["text_disabled"])
            dot = QColor(PALETTE["text_disabled"])

        if self.hasFocus():
            pen = QPen(QColor(PALETTE["accent"]), 1.6)
        elif self._hovered and self.isEnabled():
            pen = QPen(QColor(104, 198, 193, 160), 1.35)
        else:
            pen = Qt.PenStyle.NoPen
        p.setPen(pen)
        p.setBrush(bg)
        p.drawRoundedRect(r, 8.0 * s, 8.0 * s)

        # Status dot (subtle pulse growth when active)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        dot_r = (2.8 + 0.5 * t) * s
        p.drawEllipse(QPointF(r.left() + 12.0 * s, r.center().y()), dot_r, dot_r)

        # Text
        f = _px_font(self.font(), max(10, round(13 * s)), QFont.Weight.DemiBold if checked else QFont.Weight.Medium)
        p.setFont(f)
        p.setPen(txt)
        p.drawText(
            QRectF(r.left() + 21.0 * s, r.top(), max(0.0, r.width() - 26.0 * s), r.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )


class HairlineSlider(QSlider):
    """Apple-style hairline slider supporting instant click-to-jump, smooth drag, and double-click reset."""

    _COMMIT_KEYS = (
        Qt.Key.Key_Left,
        Qt.Key.Key_Right,
        Qt.Key.Key_Up,
        Qt.Key.Key_Down,
        Qt.Key.Key_PageUp,
        Qt.Key.Key_PageDown,
        Qt.Key.Key_Home,
        Qt.Key.Key_End,
    )

    def __init__(
        self,
        orientation: Qt.Orientation = Qt.Orientation.Horizontal,
        default_value: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(orientation, parent)
        self._default_value = default_value
        self._dragging = False
        self._wheel_commit_timer = QTimer(self)
        self._wheel_commit_timer.setSingleShot(True)
        self._wheel_commit_timer.setInterval(180)
        self._wheel_commit_timer.timeout.connect(self._on_wheel_commit)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def _on_wheel_commit(self) -> None:
        if not self._dragging and not self.isSliderDown():
            self.sliderReleased.emit()

    def _value_from_x(self, x: float) -> int:
        span = max(1, self.width() - 14)
        pos = max(0.0, min(float(span), float(x) - 7.0))
        return int(
            QStyle.sliderValueFromPosition(
                self.minimum(),
                self.maximum(),
                int(round(pos)),
                span,
                self.invertedAppearance(),
            )
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.orientation() == Qt.Orientation.Horizontal:
            self._wheel_commit_timer.stop()
            self._dragging = True
            self.setSliderDown(True)
            val = self._value_from_x(event.position().x())
            self.setValue(val)
            self.sliderMoved.emit(val)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self.orientation() == Qt.Orientation.Horizontal:
            val = self._value_from_x(event.position().x())
            if val != self.value():
                self.setValue(val)
            self.sliderMoved.emit(val)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            val = self._value_from_x(event.position().x())
            if val != self.value():
                self.setValue(val)
            self._dragging = False
            if self.isSliderDown():
                self.setSliderDown(False)
            else:
                self.sliderReleased.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._default_value is not None and event.button() == Qt.MouseButton.LeftButton:
            self._wheel_commit_timer.stop()
            self._dragging = False
            was_down = self.isSliderDown()
            self.setValue(self._default_value)
            if was_down:
                self.setSliderDown(False)
            else:
                self.sliderReleased.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        # Ignore wheel events so scrolling an enclosing inspector never shifts slider values.
        event.ignore()

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        super().keyReleaseEvent(event)
        if (
            not event.isAutoRepeat()
            and event.key() in self._COMMIT_KEYS
            and not self._dragging
            and not self.isSliderDown()
        ):
            self.sliderReleased.emit()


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
        self._ui_scale: float = 1.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setToolTip("Click to type an exact value; double-click to reset")
        self.set_ui_scale(1.0)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        f = _px_font(self.font(), max(10, round(13 * self._ui_scale)), QFont.Weight.Medium)
        f.setStyleHint(QFont.StyleHint.Monospace)
        f = apply_tabular_nums(f)
        self.setFont(f)
        self.updateGeometry()
        self.update()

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
            p.setPen(QPen(QColor(104, 198, 193, 140), 1.1))
            p.setBrush(QColor(82, 155, 151, 56))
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
            except (ValueError, TypeError):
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
        self._ui_scale: float = 1.0
        self._anim = QPropertyAnimation(self, b"thumb_pos", self)
        self._anim.setDuration(150)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(38)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self.setFixedHeight(max(30, round(38 * self._ui_scale)))
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        s = self._ui_scale
        f = _px_font(self.font(), max(10, round(13 * s)), QFont.Weight.DemiBold)
        fm = QFontMetrics(f)
        w = sum(fm.horizontalAdvance(disp) + round(16 * s) for _, disp in self._items) + round(8 * s)
        return QSize(max(120, w), max(30, round(38 * s)))

    def minimumSizeHint(self) -> QSize:
        return QSize(min(180, self.sizeHint().width()), max(30, round(38 * self._ui_scale)))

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
        if not self.isVisible() or self.signalsBlocked():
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

    def _segment_rects(self) -> list[QRectF]:
        if not self._items:
            return []
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        s = self._ui_scale
        pad = 2.5 * s
        n = len(self._items)
        avail = max(1.0, r.width() - pad * 2.0)
        seg_h = max(1.0, r.height() - pad * 2.0)
        equal_w = avail / n
        f = _px_font(self.font(), max(10, round(13 * s)), QFont.Weight.DemiBold)
        fm = QFontMetrics(f)
        if any(fm.horizontalAdvance(disp) + 6.0 * s > equal_w for _, disp in self._items):
            raw = [max(1.0, fm.horizontalAdvance(disp) + 12.0 * s) for _, disp in self._items]
            total_raw = sum(raw)
            widths = [avail * (w / total_raw) for w in raw]
        else:
            widths = [equal_w] * n
        x = r.left() + pad
        y = r.top() + pad
        rects: list[QRectF] = []
        for w in widths:
            rects.append(QRectF(x, y, w, seg_h))
            x += w
        return rects

    def _index_at(self, x: float) -> int:
        rects = self._segment_rects()
        if not rects:
            return -1
        for i, rect in enumerate(rects):
            if x < rect.right():
                return i
        return len(rects) - 1

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        idx = self._index_at(event.position().x())
        if idx >= 0 and idx != self._hover_idx:
            self._hover_idx = idx
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hover_idx = -1
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._items:
            idx = self._index_at(event.position().x())
            if idx >= 0:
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
        s = self._ui_scale

        # Recessed track
        p.setPen(QPen(QColor(PALETTE["accent"]), 1.5) if self.hasFocus() else Qt.PenStyle.NoPen)
        p.setBrush(QColor(PALETTE["well"]))
        p.drawRoundedRect(r, 8.0 * s, 8.0 * s)

        rects = self._segment_rects()
        n = len(rects)
        pad = 2.5 * s
        seg_h = max(1.0, r.height() - pad * 2.0)

        # Active sliding capsule
        if self._anim.state() != QPropertyAnimation.State.Running:
            self._thumb_pos = float(self._index)
        pos = max(0.0, min(float(n - 1), self._thumb_pos))
        i0 = int(pos)
        i1 = min(n - 1, i0 + 1)
        frac = pos - i0
        r0 = rects[i0]
        r1 = rects[i1]
        tx = r0.left() + (r1.left() - r0.left()) * frac
        tw = r0.width() + (r1.width() - r0.width()) * frac
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#27323D"))
        p.drawRoundedRect(QRectF(tx, r.top() + pad, tw, seg_h), 6.5 * s, 6.5 * s)

        # Subtle vertical dividers between unselected adjacent items
        for i in range(1, n):
            if i != self._index and (i - 1) != self._index:
                dx = rects[i].left()
                p.setPen(QPen(QColor(255, 255, 255, 16), 1.0))
                p.drawLine(QPointF(dx, r.top() + 7.0 * s), QPointF(dx, r.bottom() - 7.0 * s))

        f = _px_font(self.font(), max(10, round(13 * s)), QFont.Weight.Medium)
        for i, (_canon, disp) in enumerate(self._items):
            cell = rects[i]
            hovered = i == self._hover_idx
            if hovered and i != self._index:
                p.setPen(QPen(QColor(104, 198, 193, 145), 1.1))
                p.setBrush(QColor(82, 155, 151, 56))
                p.drawRoundedRect(cell.adjusted(0.5, 0.5, -0.5, -0.5), 6.5 * s, 6.5 * s)
            elif hovered and i == self._index:
                p.setPen(QPen(QColor(104, 198, 193, 145), 1.1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(cell.adjusted(0.5, 0.5, -0.5, -0.5), 6.5 * s, 6.5 * s)
            f.setWeight(QFont.Weight.DemiBold if i == self._index else QFont.Weight.Medium)
            p.setFont(f)
            p.setPen(QColor("#FFFFFF" if (i == self._index or hovered) else PALETTE["text_muted"]))
            p.drawText(cell, Qt.AlignmentFlag.AlignCenter, disp)


class TopModeBar(QWidget):
    """Centered pill-track mode switcher with full mockup labels and generous geometry."""

    mode_clicked = Signal(int)
    context_menu_requested = Signal(int, object)

    def __init__(self, items: list[tuple[int, str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._all_items = [(int(idx), str(label), str(tip)) for idx, label, tip in items]
        self._visible_map: dict[int, bool] = {idx: True for idx, _, _ in self._all_items}
        self._ghost_ids: set[int] = set()
        self._action_ids: set[int] = set()
        self._overflow_items: list[tuple[int, str, str]] = []
        self._overflow_id: int = -3
        self._active_idx: int = self._all_items[0][0] if self._all_items else 0
        self._inspector_open: bool = True
        self._hover_pos: int = -1
        self._ui_scale: float = 1.0
        self._anim_x: float = 0.0
        self._anim_w: float = 84.0
        self._anim_start_x: float = 0.0
        self._anim_start_w: float = 84.0
        self._anim_end_x: float = 0.0
        self._anim_end_w: float = 84.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(105)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_step)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedHeight(40)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

    def _on_anim_step(self, val: Any) -> None:
        t = max(0.0, min(1.0, float(val)))
        self._anim_x = self._anim_start_x + (self._anim_end_x - self._anim_start_x) * t
        self._anim_w = self._anim_start_w + (self._anim_end_w - self._anim_start_w) * t
        self.update()

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self.setFixedHeight(max(32, round(40 * self._ui_scale)))
        self._anim.stop()
        segs = self._segment_rects()
        active_seg = next((rect for idx, _, _, rect in segs if idx == self._active_idx), None)
        if active_seg is not None:
            self._anim_x = active_seg.left()
            self._anim_w = active_seg.width()
            self._anim_end_x = self._anim_x
            self._anim_end_w = self._anim_w
        self.updateGeometry()
        self.update()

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
        s = self._ui_scale
        base_px = max(10, round(13 * min(1.06, s)))
        fm = QFontMetrics(_px_font(self.font(), base_px, QFont.Weight.DemiBold))
        pad_seg = round(16 * min(1.02, s))
        min_action_w = float(round(26 * min(1.02, s)))
        out: list[tuple[int, str, str, float]] = []
        for idx, label, tip in vis:
            w = float(fm.horizontalAdvance(label) + pad_seg)
            if idx in self._action_ids:
                w = max(w, min_action_w)
            out.append((idx, label, tip, w))
        return out

    def _segment_rects(self) -> list[tuple[int, str, str, QRectF]]:
        nat = self._natural_segment_widths()
        if not nat:
            self._overflow_items = []
            return []
        pad = 3.5 * self._ui_scale
        avail = float(self.width()) - pad * 2.0
        nat_sum = sum(w for _, _, _, w in nat)
        shown = list(nat)
        overflow: list[tuple[int, str, str]] = []

        # On narrow windows, fold non-essential tabs into a compact '▾' overflow menu while
        # always keeping the first tab (View), the active tab, and action buttons ('+') visible.
        if self.width() > 40 and avail < nat_sum and len(nat) > 3:
            ov_w = float(round(26 * self._ui_scale))
            mandatory_ids = {nat[0][0], self._active_idx, *self._action_ids}
            # Drop non-mandatory tabs from the right until remaining tabs + '▾' fit comfortably
            kept = list(nat)
            while len(kept) > 2:
                cur_sum = sum(w for _, _, _, w in kept) + (ov_w if overflow else 0.0)
                if cur_sum <= avail:
                    break
                drop_pos = -1
                for k in range(len(kept) - 1, 0, -1):
                    if kept[k][0] not in mandatory_ids:
                        drop_pos = k
                        break
                if drop_pos < 0:
                    break
                d_idx, d_lbl, d_tip, _d_w = kept.pop(drop_pos)
                overflow.insert(0, (d_idx, d_lbl, d_tip))
            if overflow:
                # Insert '▾' just before trailing action items (e.g. '+')
                ins = len(kept)
                while ins > 0 and kept[ins - 1][0] in self._action_ids:
                    ins -= 1
                kept.insert(ins, (self._overflow_id, "▾", f"{len(overflow)} more tab(s)", ov_w))
                shown = kept

        self._overflow_items = overflow
        shown_sum = sum(w for _, _, _, w in shown)
        scale = min(1.0, avail / max(1.0, shown_sum)) if self.width() > 20 else 1.0
        x = pad
        out: list[tuple[int, str, str, QRectF]] = []
        h = max(24.0, float(self.height() or round(40 * self._ui_scale)) - pad * 2.0)
        for idx, label, tip, raw_w in shown:
            w = raw_w * scale
            out.append((idx, label, tip, QRectF(x, pad, w, h)))
            x += w
        return out

    def sizeHint(self) -> QSize:
        nat = self._natural_segment_widths()
        s = self._ui_scale
        h = max(32, round(40 * s))
        total_w = int(math.ceil(sum(w for _, _, _, w in nat) + 7.0 * s)) if nat else round(140 * s)
        return QSize(min(round(680 * s), total_w), h)

    def minimumSizeHint(self) -> QSize:
        nat = self._natural_segment_widths()
        s = self._ui_scale
        h = max(32, round(40 * s))
        total_w = int(math.ceil(sum(w for _, _, _, w in nat) + 7.0 * s)) if nat else round(140 * s)
        return QSize(min(round(160 * s), total_w), h)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._anim.stop()
        segs = self._segment_rects()
        active_seg = next((rect for idx, _, _, rect in segs if idx == self._active_idx), None)
        if active_seg is not None:
            self._anim_x = active_seg.left()
            self._anim_w = active_seg.width()

    def set_items(
        self,
        items: list[tuple[int, str, str]],
        *,
        ghost_ids: set[int] | None = None,
        action_ids: set[int] | None = None,
    ) -> None:
        """Replace visible mode segments dynamically (e.g. View + 0..2 custom decks + Visitor + '+')."""
        self._all_items = [(int(idx), str(label), str(tip)) for idx, label, tip in items]
        self._visible_map = {idx: True for idx, _, _ in self._all_items}
        self._ghost_ids = {int(i) for i in (ghost_ids or ())}
        self._action_ids = {int(i) for i in (action_ids or ())}
        self._hover_pos = -1
        self._anim.stop()
        segs = self._segment_rects()
        active_seg = next((rect for idx, _, _, rect in segs if idx == self._active_idx), None)
        if active_seg is not None:
            self._anim_x = active_seg.left()
            self._anim_w = active_seg.width()
            self._anim_end_x = self._anim_x
            self._anim_end_w = self._anim_w
        self.updateGeometry()
        self.update()

    def set_tab_visible(self, tab_idx: int, visible: bool) -> None:
        val = bool(visible)
        if self._visible_map.get(int(tab_idx)) == val:
            return
        self._visible_map[int(tab_idx)] = val
        self.updateGeometry()
        self.update()

    def set_active_tab(self, tab_idx: int, inspector_open: bool = True) -> None:
        new_idx = int(tab_idx)
        new_open = bool(inspector_open)
        same_target = (new_idx == self._active_idx and new_open == self._inspector_open)
        self._active_idx = new_idx
        self._inspector_open = new_open
        segs = self._segment_rects()
        target_rect = next((rect for idx, _, _, rect in segs if idx == self._active_idx), None)
        if target_rect is not None:
            if (
                same_target
                and self._anim.state() == QVariantAnimation.State.Running
                and abs(self._anim_end_x - target_rect.left()) < 0.5
                and abs(self._anim_end_w - target_rect.width()) < 0.5
            ):
                return
            if not self.isVisible() or not self._inspector_open:
                self._anim.stop()
                self._anim_x = target_rect.left()
                self._anim_w = target_rect.width()
                self._anim_end_x = self._anim_x
                self._anim_end_w = self._anim_w
            else:
                self._anim.stop()
                self._anim_start_x = self._anim_x
                self._anim_start_w = self._anim_w
                self._anim_end_x = target_rect.left()
                self._anim_end_w = target_rect.width()
                self._anim.setStartValue(0.0)
                self._anim.setEndValue(1.0)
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

    def _show_overflow_menu(self, seg_rect: QRectF) -> None:
        if not self._overflow_items:
            return
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        for idx, label, tip in self._overflow_items:
            act = menu.addAction(label.replace("&", "&&"))
            act.setToolTip(tip)
            act.setCheckable(True)
            act.setChecked(idx == self._active_idx and self._inspector_open)
            act.triggered.connect(lambda _c=False, i=idx: self.mode_clicked.emit(i))
        pos = self.mapToGlobal(QPoint(int(seg_rect.left()), int(seg_rect.bottom()) + 2))
        menu.exec(pos)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pos = self._hit_pos(float(event.position().x()))
        segs = self._segment_rects()
        if event.button() == Qt.MouseButton.LeftButton:
            if 0 <= pos < len(segs):
                seg_id, _lbl, _tip, seg_rect = segs[pos]
                if seg_id == self._overflow_id:
                    self._show_overflow_menu(seg_rect)
                else:
                    self.mode_clicked.emit(seg_id)
                event.accept()
                return
        super().mousePressEvent(event)

    def contextMenuEvent(self, event: Any) -> None:
        segs = self._segment_rects()
        if not segs:
            super().contextMenuEvent(event)
            return
        pos = self._hit_pos(float(event.pos().x()))
        if 0 <= pos < len(segs):
            seg_id = segs[pos][0]
            if seg_id == self._overflow_id:
                event.accept()
                return
        else:
            seg_id = self._active_idx
        self.context_menu_requested.emit(seg_id, event.globalPos())
        event.accept()

    def paintEvent(self, _event: Any) -> None:
        segs = self._segment_rects()
        if not segs:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        s = self._ui_scale
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(255, 255, 255, 10), 1.0))
        p.setBrush(QColor("#0F141A"))
        p.drawRoundedRect(r, 10.5 * s, 10.5 * s)

        active_seg = next((rect for idx, _, _, rect in segs if idx == self._active_idx and idx not in self._action_ids), None)
        if self._inspector_open and active_seg is not None:
            ax = self._anim_x if self._anim.state() == QPropertyAnimation.State.Running else active_seg.left()
            aw = self._anim_w if self._anim.state() == QPropertyAnimation.State.Running else active_seg.width()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#27323D"))
            p.drawRoundedRect(QRectF(ax, active_seg.top(), aw, active_seg.height()), 8.0 * s, 8.0 * s)

        shown_ids = {s_idx for s_idx, _, _, _ in segs}
        shown_nat_sum = sum(w for idx, _lbl, _tip, w in self._natural_segment_widths() if idx in shown_ids)
        ratio = (self.width() - 7.0 * s) / max(1.0, shown_nat_sum) if self.width() > 20 else 1.0
        base_px = max(10, round(13 * min(1.06, s)))
        px_sz = base_px if ratio >= 0.94 else (max(10, base_px - 1) if ratio >= 0.82 else max(10, base_px - 2))
        f = _px_font(self.font(), px_sz, QFont.Weight.Medium)
        for i, (idx, label, _tip, rect) in enumerate(segs):
            is_action = idx in self._action_ids or idx == self._overflow_id
            is_ghost = idx in self._ghost_ids
            selected = self._inspector_open and not is_action and idx == self._active_idx
            hovered = i == self._hover_pos
            if hovered and not selected:
                p.setPen(QPen(QColor(104, 198, 193, 145), 1.1))
                p.setBrush(QColor(82, 155, 151, 56))
                p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 7.5 * s, 7.5 * s)
            elif hovered and selected:
                p.setPen(QPen(QColor(104, 198, 193, 145), 1.1))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 7.5 * s, 7.5 * s)
            elif is_ghost and not selected:
                pen = QPen(QColor(PALETTE["border_accent"]), 1.0)
                pen.setStyle(Qt.PenStyle.DashLine)
                p.setPen(pen)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 7.5 * s, 7.5 * s)
            f.setWeight(QFont.Weight.DemiBold if (selected or is_action) else QFont.Weight.Medium)
            f.setItalic(is_ghost)
            p.setFont(f)
            if selected or hovered:
                p.setPen(QColor("#FFFFFF"))
            elif is_ghost or is_action:
                p.setPen(QColor(PALETTE["accent_text"]))
            else:
                p.setPen(QColor(PALETTE["text_muted"]))
            draw_label = label
            if not is_action:
                fm = QFontMetrics(f)
                max_text_w = max(12, int(rect.width() - round(6 * s)))
                if fm.horizontalAdvance(draw_label) > max_text_w:
                    draw_label = fm.elidedText(draw_label, Qt.TextElideMode.ElideRight, max_text_w)
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, draw_label)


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
        self._ui_scale: float = 1.0
        self.setFixedHeight(180)
        self.setMinimumWidth(180)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag orb to aim the key light (double-click to reset)")

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self.setFixedHeight(max(150, round(180 * min(1.08, self._ui_scale))))
        self.setMinimumWidth(max(150, round(180 * self._ui_scale)))
        self.updateGeometry()
        self.update()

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
        self._ui_scale: float = 1.0
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self.setFixedHeight(64)
        self.setToolTip(f"Drag horizontally or click to edit {title}")

        self._editor = QLineEdit(self)
        self._editor.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._editor.hide()
        self.set_ui_scale(1.0)
        self._editor.returnPressed.connect(self._commit_editor)
        self._editor.editingFinished.connect(self._commit_editor)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        s = self._ui_scale
        self.setFixedHeight(max(52, round(64 * s)))
        ed_px = max(12, round(15 * s))
        self._editor.setStyleSheet(
            f"QLineEdit {{ background: {PALETTE['well']}; color: {PALETTE['text']}; "
            f"border: 1px solid {PALETTE['accent']}; border-radius: {max(4, round(6 * s))}px; "
            f"font-size: {ed_px}px; font-weight: 600; padding: 1px 4px; }}"
        )
        self.updateGeometry()
        self.update()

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
        s = self._ui_scale
        self._editor.setText(f"{self._value:.0f}" if abs(self._value - round(self._value)) < 0.05 else f"{self._value:.1f}")
        self._editor.setGeometry(round(14 * s), round(22 * s), max(44, self.width() - round(28 * s)), round(24 * s))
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
        s = self._ui_scale
        if self._hovered:
            p.setPen(QPen(QColor(104, 198, 193, 145), 1.1))
            p.setBrush(QColor(82, 155, 151, 52))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(2, 2, -2, -2), 7.0 * s, 7.0 * s)

        f_lbl = _px_font(self.font(), max(10, round(12 * s)), QFont.Weight.Medium)
        p.setFont(f_lbl)
        p.setPen(QColor("#8E9CA8"))
        p.drawText(QRectF(0, 8 * s, self.width(), 17 * s), Qt.AlignmentFlag.AlignCenter, self._title)

        if not self._editor.isVisible():
            f_val = apply_tabular_nums(_px_font(self.font(), max(14, round(18 * s)), QFont.Weight.DemiBold))
            p.setFont(f_val)
            p.setPen(QColor("#F1F5F9"))
            txt = f"{round(self._value):.0f}°" if abs(self._value - round(self._value)) < 0.05 else f"{self._value:.1f}°"
            p.drawText(QRectF(0, 26 * s, self.width(), 29 * s), Qt.AlignmentFlag.AlignCenter, txt)


class AngleReadoutCard(QWidget):
    """Unified elevated Azimuth | Elevation readout card matching the studio mockup."""

    def __init__(
        self,
        azimuth_deg: float = DEFAULT_KEY_LIGHT_AZIMUTH,
        elevation_deg: float = DEFAULT_KEY_LIGHT_ELEVATION,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._ui_scale: float = 1.0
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
        self._divider = div
        lay.addWidget(div, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.elevation_cell, 1)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        s = self._ui_scale
        self.setFixedHeight(max(52, round(64 * s)))
        self._divider.setFixedSize(1, max(22, round(28 * s)))
        self.azimuth_cell.set_ui_scale(s)
        self.elevation_cell.set_ui_scale(s)
        self.updateGeometry()
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(QPen(QColor(255, 255, 255, 12), 1.0))
        p.setBrush(QColor(PALETTE["card"]))
        p.drawRoundedRect(r, 10.0 * self._ui_scale, 10.0 * self._ui_scale)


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
        self._ui_scale: float = 1.0
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(78, 34)
        self.setToolTip("Canvas Backdrop (Dark / White / Transparent)")

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        s = min(1.02, self._ui_scale)
        self.setFixedSize(max(70, round(78 * s)), max(28, round(34 * min(1.06, self._ui_scale))))
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        s = min(1.02, self._ui_scale)
        return QSize(max(70, round(78 * s)), max(28, round(34 * min(1.06, self._ui_scale))))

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
        s = min(1.02, self._ui_scale)
        return [(15.0 * s + i * 24.0 * s, cy, item[0]) for i, item in enumerate(self._MODES)]

    def _hit_index(self, x: float) -> int:
        best_i = -1
        best_d = 1e9
        hit_r = 12.0 * min(1.02, self._ui_scale)
        for i, (cx, _cy, _lbl) in enumerate(self._dot_centers()):
            d = abs(x - cx)
            if d < hit_r and d < best_d:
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
        s = min(1.02, self._ui_scale)
        # Subtle recessed well capsule matching TopNavTrack so the 3 swatches read as one grouped control
        capsule = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        p.setBrush(QColor(PALETTE["well"]))
        p.setPen(QPen(QColor("#1E2730"), 1.0))
        p.drawRoundedRect(capsule, 9.0 * s, 9.0 * s)

        r = 6.8 * s
        for i, (cx, cy, label) in enumerate(self._dot_centers()):
            selected = label.lower() == self._active.lower()
            hovered = i == self._hover_idx
            spec = self._MODES[i][1]
            if selected:
                p.setPen(QPen(QColor(PALETTE["accent_ring"]), 1.8))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), r + 3.2 * s, r + 3.2 * s)
            elif hovered:
                p.setPen(QPen(QColor(104, 198, 193, 210), 1.6))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(cx, cy), r + 2.8 * s, r + 2.8 * s)

            if spec == "checker":
                path = QPainterPath()
                path.addEllipse(QPointF(cx, cy), r, r)
                p.save()
                p.setClipPath(path)
                p.fillRect(QRectF(cx - r, cy - r, r * 2, r * 2), QColor("#CBD5E1"))
                step = 3.2 * s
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
    """Borderless vector icon button painted with QPainter (undo, redo, reset, inspector, more, chevron)."""

    def __init__(self, icon_kind: str, tooltip: str = "", size: int = 28, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._kind = icon_kind
        self._base_size = int(size)
        self._size = int(size)
        self._ui_scale: float = 1.0
        self._hovered = False
        self.setFixedSize(self._size, self._size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        if tooltip:
            self.setToolTip(tooltip)
        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0px; }")

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._size = max(20, round(self._base_size * min(1.03, self._ui_scale)))
        self.setFixedSize(self._size, self._size)
        self.updateGeometry()
        self.update()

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
        # Persistent checked state for independent panel/split toggles (Agent dock, Split Compare).
        active = self._kind in ("agent", "split") and self.isCheckable() and self.isChecked()
        if self.isDown():
            p.setPen(QPen(QColor(104, 198, 193, 185), 1.2))
            p.setBrush(QColor(82, 155, 151, 88))
            p.drawRoundedRect(r, 7.0, 7.0)
        elif active:
            p.setPen(QPen(QColor(PALETTE["border_accent"]), 1.15))
            p.setBrush(QColor("#1C3A3D"))
            p.drawRoundedRect(r, 7.0, 7.0)
        elif self._hovered and self.isEnabled():
            p.setPen(QPen(QColor(104, 198, 193, 150), 1.15))
            p.setBrush(QColor(82, 155, 151, 58))
            p.drawRoundedRect(r, 7.0, 7.0)

        if active:
            col = QColor(PALETTE["accent_ring"])
        else:
            col = QColor("#F6FAFA" if (self._hovered and self.isEnabled()) else (PALETTE["text_muted"] if self.isEnabled() else PALETTE["text_disabled"]))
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
        elif self._kind == "reset":
            # Counter-clockwise circular arrow: restore the scene to its defaults.
            rad = 5.4 * sc
            start_deg, span_deg = 140.0, 275.0
            p.drawArc(QRectF(cx - rad, cy - rad, 2.0 * rad, 2.0 * rad), round(start_deg * 16), round(span_deg * 16))
            tip = math.radians(start_deg + span_deg)
            tx, ty = cx + rad * math.cos(tip), cy - rad * math.sin(tip)
            fwd = tip + math.pi * 0.5  # counter-clockwise travel direction at the arc's end
            for side in (0.78, -0.78):
                ang = fwd + math.pi * side
                p.drawLine(QPointF(tx, ty), QPointF(tx + 3.2 * sc * math.cos(ang), ty - 3.2 * sc * math.sin(ang)))
        elif self._kind == "inspector":
            box = QRectF(cx - 6.8 * sc, cy - 5.4 * sc, 13.6 * sc, 10.8 * sc)
            p.drawRoundedRect(box, 2.2 * sc, 2.2 * sc)
            p.drawLine(QPointF(cx + 2.0 * sc, cy - 5.2 * sc), QPointF(cx + 2.0 * sc, cy + 5.2 * sc))
        elif self._kind == "split":
            # Two equal panes side by side: Split Compare.
            box = QRectF(cx - 6.8 * sc, cy - 5.4 * sc, 13.6 * sc, 10.8 * sc)
            p.drawRoundedRect(box, 2.2 * sc, 2.2 * sc)
            p.drawLine(QPointF(cx, cy - 5.2 * sc), QPointF(cx, cy + 5.2 * sc))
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
        elif self._kind == "agent":
            # Speech bubble with a tail and three dots: the Studio Agent conversation panel.
            bubble = QRectF(cx - 6.6 * sc, cy - 5.6 * sc, 13.2 * sc, 9.4 * sc)
            path = QPainterPath()
            path.addRoundedRect(bubble, 3.0 * sc, 3.0 * sc)
            tail = QPainterPath()
            tail.moveTo(cx - 3.4 * sc, bubble.bottom() - 0.2 * sc)
            tail.lineTo(cx - 4.6 * sc, cy + 6.4 * sc)
            tail.lineTo(cx - 0.6 * sc, bubble.bottom() - 0.2 * sc)
            p.drawPath(path.united(tail))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            for dx in (-3.2 * sc, 0.0, 3.2 * sc):
                p.drawEllipse(QPointF(cx + dx, bubble.center().y()), 1.0 * sc, 1.0 * sc)
        elif self._kind == "modules":
            # 2x2 rounded grid: custom inspector modules & presets.
            cell = 4.6 * sc
            gap = 2.0 * sc
            ox = cx - cell - gap * 0.5
            oy = cy - cell - gap * 0.5
            for r_i in (0, 1):
                for c_i in (0, 1):
                    p.drawRoundedRect(
                        QRectF(ox + c_i * (cell + gap), oy + r_i * (cell + gap), cell, cell),
                        1.4 * sc,
                        1.4 * sc,
                    )


class _ToolRailButton(QPushButton):
    """Checkable square tool button with a QPainter glyph and a left-edge active indicator."""

    def __init__(self, tool: str, tooltip: str, size: int, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self.tool = tool
        self._hovered = False
        self.setCheckable(True)
        self.setFixedSize(size, size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setToolTip(tooltip)
        self.setAccessibleName(tooltip)
        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0px; }")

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
        r = QRectF(self.rect()).adjusted(3.0, 2.0, -3.0, -2.0)
        active = self.isChecked()
        if active:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(PALETTE["surface"]))
            p.drawRoundedRect(r, 6.0, 6.0)
            p.setBrush(QColor(PALETTE["accent_ring"]))
            p.drawRoundedRect(QRectF(0.0, r.top() + 5.0, 2.5, r.height() - 10.0), 1.2, 1.2)
        elif self._hovered:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(PALETTE["card"]))
            p.drawRoundedRect(r, 6.0, 6.0)

        if active:
            col = QColor(PALETTE["accent_ring"])
        elif self._hovered:
            col = QColor(PALETTE["text"])
        else:
            col = QColor(PALETTE["text_muted"])
        sc = max(0.82, self.width() / 36.0)
        cx, cy = r.center().x(), r.center().y()
        pen = QPen(col, max(1.4, 1.5 * sc), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        if self.tool == "select":
            # Pointer arrow
            path = QPainterPath()
            path.moveTo(cx - 4.2 * sc, cy - 6.6 * sc)
            path.lineTo(cx - 4.2 * sc, cy + 4.6 * sc)
            path.lineTo(cx - 1.4 * sc, cy + 1.9 * sc)
            path.lineTo(cx + 0.9 * sc, cy + 6.4 * sc)
            path.lineTo(cx + 2.8 * sc, cy + 5.5 * sc)
            path.lineTo(cx + 0.6 * sc, cy + 1.1 * sc)
            path.lineTo(cx + 4.6 * sc, cy + 1.1 * sc)
            path.closeSubpath()
            p.drawPath(path)
        elif self.tool == "measure":
            # Two atoms joined by a dimension line with end ticks
            a = QPointF(cx - 5.4 * sc, cy + 4.0 * sc)
            b = QPointF(cx + 5.4 * sc, cy - 4.0 * sc)
            p.drawEllipse(a, 2.3 * sc, 2.3 * sc)
            p.drawEllipse(b, 2.3 * sc, 2.3 * sc)
            dx, dy = b.x() - a.x(), b.y() - a.y()
            ln = math.hypot(dx, dy) or 1.0
            ux, uy = dx / ln, dy / ln
            p.drawLine(QPointF(a.x() + ux * 3.4 * sc, a.y() + uy * 3.4 * sc), QPointF(b.x() - ux * 3.4 * sc, b.y() - uy * 3.4 * sc))
            nx, ny = -uy * 2.6 * sc, ux * 2.6 * sc
            mx, my = (a.x() + b.x()) * 0.5, (a.y() + b.y()) * 0.5
            p.drawLine(QPointF(mx - nx, my - ny), QPointF(mx + nx, my + ny))
        elif self.tool == "move":
            # Three axis arrows from a common origin (up, right, and receding diagonal)
            o = QPointF(cx - 1.6 * sc, cy + 1.6 * sc)
            head = 2.4 * sc
            for ex, ey in ((0.0, -6.6), (6.6, 0.0), (-4.4, 4.4)):
                tip = QPointF(o.x() + ex * sc, o.y() + ey * sc)
                p.drawLine(o, tip)
                ln = math.hypot(ex, ey) or 1.0
                ux, uy = ex / ln, ey / ln
                for side in (1.0, -1.0):
                    bx = tip.x() - ux * head + side * -uy * head * 0.62
                    by = tip.y() - uy * head + side * ux * head * 0.62
                    p.drawLine(tip, QPointF(bx, by))
        elif self.tool == "build":
            # An atom with a bond to a smaller "+" node: place a new atom
            atom = QPointF(cx - 2.6 * sc, cy + 2.4 * sc)
            p.drawEllipse(atom, 3.6 * sc, 3.6 * sc)
            node = QPointF(cx + 3.9 * sc, cy - 3.9 * sc)
            p.drawLine(QPointF(atom.x() + 2.6 * sc, atom.y() - 2.6 * sc), QPointF(node.x() - 1.5 * sc, node.y() + 1.5 * sc))
            arm = 2.4 * sc
            p.drawLine(QPointF(node.x() - arm, node.y()), QPointF(node.x() + arm, node.y()))
            p.drawLine(QPointF(node.x(), node.y() - arm), QPointF(node.x(), node.y() + arm))


class _ToolRailSeparator(QWidget):
    """Short hairline between viewing tools (Select, Measure) and editing tools (Move, Build)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(20, 9)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setPen(QPen(QColor(PALETTE["border_strong"]), 1.0))
        y = self.height() // 2
        p.drawLine(3, y, self.width() - 3, y)


class ToolRail(QFrame):
    """Slim vertical viewport tool rail docked on the workspace's left edge.

    ``V`` Select · ``M`` Measure, a hairline, then the editing tools ``G`` Move · ``B`` Build.
    """

    tool_selected = Signal(str)

    TOOLS: tuple[tuple[str, str], ...] = (
        ("select", "Select  (V)\nClick: select · Shift: add · Ctrl: toggle\nDouble-click: bonded fragment · Shift+Drag: box select"),
        ("measure", "Measure  (M)\nClick up to 4 atoms: position → distance → angle → dihedral"),
        ("move", "Move  (G)\nDrag a gizmo axis to translate the selection · Shift/Ctrl+Click: select"),
        ("build", "Build  (B)\nClick: add atom · Double-click atom: substitute · Del: delete\nCtrl+E: element"),
    )
    EDIT_TOOLS: tuple[str, ...] = ("move", "build")
    BASE_WIDTH = 40

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ToolRail")
        self.setStyleSheet(
            f"QFrame#ToolRail {{ background: {PALETTE['panel']}; border: none; "
            f"border-right: 1px solid {PALETTE['border_subtle']}; }}"
        )
        self._ui_scale = 1.0
        self._active = "select"
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 8, 0, 8)
        self._layout.setSpacing(4)
        self.buttons: dict[str, _ToolRailButton] = {}
        self.separator: _ToolRailSeparator | None = None
        for tool, tip in self.TOOLS:
            if tool in self.EDIT_TOOLS and self.separator is None:
                self.separator = _ToolRailSeparator(self)
                self._layout.addWidget(self.separator, 0, Qt.AlignmentFlag.AlignHCenter)
            btn = _ToolRailButton(tool, tip, 36, self)
            btn.clicked.connect(lambda _checked=False, t=tool: self._on_button_clicked(t))
            self._layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignHCenter)
            self.buttons[tool] = btn
        self._layout.addStretch(1)
        self.setFixedWidth(self.BASE_WIDTH)
        self.set_active_tool("select")

    @property
    def active_tool(self) -> str:
        return self._active

    def set_active_tool(self, tool: str) -> None:
        """Update the checked button without emitting ``tool_selected``."""
        if tool not in self.buttons:
            return
        self._active = tool
        for name, btn in self.buttons.items():
            btn.setChecked(name == tool)

    def _on_button_clicked(self, tool: str) -> None:
        self.set_active_tool(tool)
        self.tool_selected.emit(tool)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        side = max(30, round(36 * min(1.1, self._ui_scale)))
        for btn in self.buttons.values():
            btn.setFixedSize(side, side)
        self.setFixedWidth(max(self.BASE_WIDTH, side + 4))


class DocumentPillButton(QPushButton):
    """Top-bar borderless 2-line stacked document selector: filename over atom count + inline chevron."""

    COMPACT_MAX_WIDTH = 68
    FULL_MAX_WIDTH = 270

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self._filename: str = "Open Structure"
        self._subtitle: str = "CIF · POSCAR · XYZ"
        self._hovered: bool = False
        self._dirty: bool = False
        self._compact_menu: bool = False
        self._ui_scale: float = 1.0
        self.setFixedHeight(44)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.setMaximumWidth(self.FULL_MAX_WIDTH)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet("QPushButton { background: transparent; border: none; padding: 0px; }")

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self.setFixedHeight(max(36, round(44 * self._ui_scale)))
        cap = self.COMPACT_MAX_WIDTH if self._compact_menu else self.FULL_MAX_WIDTH
        self.setMaximumWidth(round(cap * min(1.08, self._ui_scale)))
        self.updateGeometry()
        self.update()

    def set_compact_menu_mode(self, compact: bool) -> None:
        """Compact ``File ▾`` menu button when multiple document tabs already carry the filenames."""
        compact = bool(compact)
        if compact == self._compact_menu:
            return
        self._compact_menu = compact
        cap = self.COMPACT_MAX_WIDTH if compact else self.FULL_MAX_WIDTH
        self.setMaximumWidth(round(cap * min(1.08, self._ui_scale)))
        self.updateGeometry()
        self.update()

    @property
    def compact_menu_mode(self) -> bool:
        return self._compact_menu

    def set_document_info(self, filename: str, subtitle: str = "") -> None:
        self._filename = filename.strip() or "Open Structure"
        self._subtitle = subtitle.strip() or ("CIF · POSCAR · XYZ" if self._filename == "Open Structure" else "")
        self.updateGeometry()
        self.update()

    @property
    def dirty(self) -> bool:
        return self._dirty

    def set_dirty(self, dirty: bool) -> None:
        """Show a small seafoam dot after the filename while the structure has unsaved edits."""
        dirty = bool(dirty)
        if dirty == self._dirty:
            return
        self._dirty = dirty
        self.setAccessibleDescription("Unsaved structure edits" if dirty else "")
        self.updateGeometry()
        self.update()

    def _dirty_dot_space(self) -> float:
        return 11.0 * self._ui_scale if self._dirty else 0.0

    def sizeHint(self) -> QSize:
        s = self._ui_scale
        if self._compact_menu:
            fm = QFontMetrics(_px_font(self.font(), max(11, round(13.5 * min(1.08, s))), QFont.Weight.Medium))
            w = max(round(52 * min(1.02, s)), fm.horizontalAdvance("File") + round(26 * s))
            return QSize(min(round(self.COMPACT_MAX_WIDTH * min(1.08, s)), w), max(36, round(44 * s)))
        fm_top = QFontMetrics(_px_font(self.font(), max(12, round(15 * min(1.08, s))), QFont.Weight.Medium))
        fm_sub = QFontMetrics(_px_font(self.font(), max(10, round(12 * min(1.08, s))), QFont.Weight.Normal))
        w_top_clean = fm_top.horizontalAdvance(self._filename) + round(18 * s)
        w_sub = (fm_sub.horizontalAdvance(self._subtitle) + round(26 * s)) if self._subtitle else round(26 * s)
        max_w = round(264 * min(1.08, s))
        min_w = round(92 * min(1.02, s))
        parent = self.parentWidget()
        if parent is not None and parent.width() > 200 and parent.layout() is not None:
            lay = parent.layout()
            m = lay.contentsMargins()
            sp = max(0, lay.spacing())
            used = m.left() + m.right()
            n_vis = 0
            for idx in range(lay.count()):
                it = lay.itemAt(idx)
                w_it = it.widget() if it is not None else None
                if w_it is None or w_it is self or not w_it.isVisible():
                    continue
                used += w_it.sizeHint().width()
                n_vis += 1
            used += sp * (n_vis + 2)
            avail = max(min_w, parent.width() - used - 10)
            max_w = min(max_w, avail)
        clean_w = max(min_w, max(w_top_clean, w_sub))
        wanted_w = clean_w + round(self._dirty_dot_space())
        return QSize(min(max_w, wanted_w), max(36, round(44 * s)))

    def minimumSizeHint(self) -> QSize:
        s = self._ui_scale
        if self._compact_menu:
            return QSize(round(52 * min(1.02, s)), max(36, round(44 * s)))
        return QSize(round(92 * min(1.02, s)), max(36, round(44 * s)))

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
        s = self._ui_scale
        if self.isDown() or self._hovered:
            p.setPen(QPen(QColor(104, 198, 193, 175 if self.isDown() else 135), 1.1))
            p.setBrush(QColor(82, 155, 151, 76 if self.isDown() else 48))
            p.drawRoundedRect(r.adjusted(0.5, 1.0, -0.5, -1.0), 8.0 * s, 8.0 * s)

        if self._compact_menu:
            f_btn = _px_font(self.font(), max(11, round(13.5 * min(1.08, s))), QFont.Weight.Medium)
            fm_btn = QFontMetrics(f_btn)
            p.setFont(f_btn)
            p.setPen(QColor("#F1F5F9" if (self._hovered or self.isDown()) else "#CBD5E1"))
            lbl = "File"
            tw = fm_btn.horizontalAdvance(lbl)
            total_w = tw + 12.0 * s
            x0 = r.center().x() - total_w * 0.5
            p.drawText(QRectF(x0, r.top(), tw + 2.0, r.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, lbl)
            cx = x0 + tw + 7.5 * s
            cy = r.center().y() + 0.5 * s
            pen = QPen(QColor("#94A3B8"), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            path = QPainterPath()
            path.moveTo(cx - 3.2 * s, cy - 1.5 * s)
            path.lineTo(cx, cy + 1.9 * s)
            path.lineTo(cx + 3.2 * s, cy - 1.5 * s)
            p.drawPath(path)
            return

        f_top = _px_font(self.font(), max(12, round(15 * min(1.08, s))), QFont.Weight.Medium)
        fm_top = QFontMetrics(f_top)
        dot_space = self._dirty_dot_space()
        avail_w = max(52, int(r.width() - 14 * s - dot_space))
        elided_name = fm_top.elidedText(self._filename, Qt.TextElideMode.ElideMiddle, avail_w)

        p.setFont(f_top)
        p.setPen(QColor("#F1F5F9"))
        name_rect = QRectF(r.left() + 7.0 * s, r.top() + 3.0 * s, r.width() - 14.0 * s - dot_space, 20.0 * s)
        p.drawText(name_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, elided_name)
        if self._dirty:
            dot_x = name_rect.left() + min(float(fm_top.horizontalAdvance(elided_name)), name_rect.width()) + 6.0 * s
            p.save()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(PALETTE["accent_ring"]))
            p.drawEllipse(QPointF(dot_x, name_rect.center().y() + 0.5 * s), 3.0 * s, 3.0 * s)
            p.restore()

        f_sub = _px_font(self.font(), max(10, round(12 * min(1.08, s))), QFont.Weight.Normal)
        fm_sub = QFontMetrics(f_sub)
        p.setFont(f_sub)
        p.setPen(QColor("#8E9CA8"))
        sub_txt = self._subtitle
        sub_w = fm_sub.horizontalAdvance(sub_txt) if sub_txt else 0
        if sub_txt:
            p.drawText(
                QRectF(r.left() + 7.0 * s, r.top() + 23.5 * s, max(0.0, r.width() - 24.0 * s), 17.0 * s),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                sub_txt,
            )

        # Inline chevron immediately to the right of subtitle text
        cx = min(r.right() - 8.0 * s, r.left() + 7.0 * s + min(sub_w, int(r.width() - 24 * s)) + 9.0 * s)
        cy = r.top() + 32.5 * s
        pen = QPen(QColor("#8E9CA8"), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        path.moveTo(cx - 3.2 * s, cy - 1.5 * s)
        path.lineTo(cx, cy + 1.9 * s)
        path.lineTo(cx + 3.2 * s, cy - 1.5 * s)
        p.drawPath(path)


class FinishSpherePicker(QWidget):
    """Finish Gallery: four ATMOS finishes on top, four Core finishes below, shaded like the GL viewport.

    Items follow ``finishes.FINISHES`` order (Core gallery first, so "Studio" stays index 0). Finishes
    without a gallery sphere (``atmos_brushed``, ``chalk``, ``flat``) remain selectable items so styles
    and projects that use them round-trip unchanged; while one is current, its name is shown in its
    row header. Text APIs accept keys, labels, and titles ("atmos_haze", "Haze", "ATMOS Haze").
    """

    currentTextChanged = Signal(str)

    _ROWS: tuple[tuple[str, str], ...] = (("atmos", "ATMOS"), ("core", "Core"))
    _HEADER_H = 14.0
    _ROW_H = 52.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._specs = list(FINISHES.values())
        self._index: int = 0
        self._hover_idx: int = -1
        self._ui_scale: float = 1.0
        self._lx, self._ly, self._lz = key_light_direction_cam(
            DEFAULT_KEY_LIGHT_AZIMUTH, DEFAULT_KEY_LIGHT_ELEVATION
        )
        self._sphere_cache: dict[tuple[str, int], QImage] = {}
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(self._total_height())
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def _total_height(self) -> int:
        return round(len(self._ROWS) * (self._HEADER_H + self._ROW_H) * self._ui_scale) + 4

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._sphere_cache.clear()
        self.setFixedHeight(self._total_height())
        self.updateGeometry()
        self.update()

    def set_light_direction(self, azimuth_deg: float, elevation_deg: float) -> None:
        self._lx, self._ly, self._lz = key_light_direction_cam(azimuth_deg, elevation_deg)
        self._sphere_cache.clear()
        self.update()

    def minimumSizeHint(self) -> QSize:
        return QSize(round(4 * 46 * self._ui_scale), self._total_height())

    def sizeHint(self) -> QSize:
        return QSize(round(300 * self._ui_scale), self._total_height())

    def count(self) -> int:
        return len(self._specs)

    def itemText(self, index: int) -> str:
        return self._specs[index].title if 0 <= index < len(self._specs) else ""

    def findText(self, text: str) -> int:
        key = normalize_finish_key(text)
        return next((i for i, spec in enumerate(self._specs) if spec.key == key), -1)

    def currentIndex(self) -> int:
        return self._index

    def currentKey(self) -> str:
        return self._specs[self._index].key

    def setCurrentIndex(self, index: int) -> None:
        if 0 <= index < len(self._specs) and index != self._index:
            self._index = index
            self.update()
            self.currentTextChanged.emit(self._specs[index].title)

    def currentText(self) -> str:
        return self._specs[self._index].title

    def setCurrentText(self, text: str) -> None:
        idx = self.findText(text)
        if idx >= 0:
            self.setCurrentIndex(idx)

    def _cells(self) -> list[tuple[int, QRectF, QPointF, float]]:
        """``(item_index, cell_rect, sphere_center, sphere_radius)`` for every visible sphere."""
        s = self._ui_scale
        out: list[tuple[int, QRectF, QPointF, float]] = []
        top = 0.0
        for group, _title in self._ROWS:
            members = [i for i, spec in enumerate(self._specs) if spec.group == group and spec.in_gallery]
            cell_w = float(self.width()) / max(1, len(members))
            row_top = top + self._HEADER_H * s
            radius = min(15.0 * s, cell_w * 0.30)
            for col, idx in enumerate(members):
                rect = QRectF(col * cell_w, row_top, cell_w, self._ROW_H * s)
                out.append((idx, rect, QPointF(rect.center().x(), row_top + 3.0 * s + radius), radius))
            top = row_top + self._ROW_H * s
        return out

    def _hit_index(self, pos: QPointF) -> int:
        return next((idx for idx, rect, _c, _r in self._cells() if rect.contains(pos)), -1)

    def _sphere_image(self, key: str, diameter_px: int) -> QImage:
        ck = (key, diameter_px)
        img = self._sphere_cache.get(ck)
        if img is None:
            raw = render_finish_preview(key, diameter_px, light_dir=(self._lx, self._ly, self._lz)).tobytes()
            # copy() detaches the image from ``raw``, which QImage does not own.
            img = QImage(raw, diameter_px, diameter_px, 4 * diameter_px, QImage.Format.Format_RGBA8888).copy()
            self._sphere_cache[ck] = img
        return img

    def event(self, event: Any) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            pos = QPointF(event.pos())
            hit = next(((idx, rect) for idx, rect, _c, _r in self._cells() if rect.contains(pos)), None)
            if hit is not None:
                idx, rect = hit
                QToolTip.showText(event.globalPos(), self._specs[idx].tooltip, self, rect.toRect())
            else:
                QToolTip.hideText()
            return True
        return super().event(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        idx = self._hit_index(event.position())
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
            idx = self._hit_index(event.position())
            if idx >= 0:
                self.setCurrentIndex(idx)
            event.accept()
            return
        super().mousePressEvent(event)

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        s = self._ui_scale
        dpr = max(1.0, float(self.devicePixelRatioF()))

        header_font = _px_font(self.font(), max(8, round(9 * s)), QFont.Weight.DemiBold)
        header_font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8 * s)
        p.setFont(header_font)
        current = self._specs[self._index]
        top = 0.0
        for group, title in self._ROWS:
            header = QRectF(4.0 * s, top, self.width() - 8.0 * s, self._HEADER_H * s)
            p.setPen(QColor(PALETTE["text_muted"]))
            p.drawText(header, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title.upper())
            if not current.in_gallery and current.group == group:
                p.setPen(QColor(PALETTE["accent"]))
                p.drawText(header, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, current.title.upper())
            top += (self._HEADER_H + self._ROW_H) * s

        label_font = _px_font(self.font(), max(9, round(11 * s)), QFont.Weight.Normal)
        for idx, rect, center, radius in self._cells():
            spec = self._specs[idx]
            selected = idx == self._index
            hovered = idx == self._hover_idx

            if hovered and not selected:
                p.setPen(QPen(QColor(104, 198, 193, 145), 1.15))
                p.setBrush(QColor(82, 155, 151, 48))
                p.drawRoundedRect(rect.adjusted(2.0, 0.5, -2.0, -0.5), 8.0 * s, 8.0 * s)

            diameter_px = max(8, round(2.0 * radius * dpr))
            p.drawImage(
                QRectF(center.x() - radius, center.y() - radius, 2.0 * radius, 2.0 * radius),
                self._sphere_image(spec.key, diameter_px),
            )

            if selected:
                p.setPen(QPen(QColor(PALETTE["accent"]), 1.8))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(center, radius + 2.6 * s, radius + 2.6 * s)

            label_font.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Normal)
            p.setFont(label_font)
            p.setPen(QColor("#FFFFFF" if (selected or hovered) else PALETTE["text_muted"]))
            label_top = center.y() + radius + 4.0 * s
            p.drawText(
                QRectF(rect.left(), label_top, rect.width(), rect.bottom() - label_top),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                spec.label,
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
        self._ui_scale: float = 1.0
        self._symbols: list[str] = ["Pt", "C", "O", "N", "H"]
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(112)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self.setFixedHeight(max(94, round(112 * self._ui_scale)))
        self.updateGeometry()
        self.update()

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
        s = self._ui_scale
        outer = QRectF(0.5, 0.5, float(self.width()) - 1.0, float(self.height()) - 1.0)
        clip_path = QPainterPath()
        clip_path.addRoundedRect(outer, 10.0 * s, 10.0 * s)

        # Single unified card surface
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(PALETTE["card"]))
        p.drawPath(clip_path)

        row_h = outer.height() / n
        f = _px_font(self.font(), max(10, round(13 * s)), QFont.Weight.Medium)

        p.save()
        p.setClipPath(clip_path)
        for i, (key, label, sig_hex) in enumerate(self._PALETTES):
            selected = i == self._index
            hovered = i == self._hover_idx
            rect = QRectF(outer.left(), outer.top() + i * row_h, outer.width(), row_h)

            if selected:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(82, 155, 151, 88 if hovered else 68))
                p.drawRect(rect)
            elif hovered:
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(82, 155, 151, 56))
                p.drawRect(rect)

            if i > 0:
                p.setPen(QPen(QColor(255, 255, 255, 14), 1.0))
                p.drawLine(QPointF(rect.left() + 10.0 * s, rect.top()), QPointF(rect.right() - 10.0 * s, rect.top()))

            # Signature palette indicator dot (brightened when active)
            sig_col = QColor(sig_hex)
            if selected:
                sig_col = sig_col.lighter(128)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(sig_col)
            dr = (4.0 if selected else 3.5) * s
            p.drawEllipse(QPointF(rect.left() + 14.0 * s, rect.center().y()), dr, dr)

            f.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Medium)
            p.setFont(f)
            p.setPen(QColor("#FFFFFF" if (selected or hovered) else PALETTE["text_muted"]))
            p.drawText(
                QRectF(rect.left() + 25.0 * s, rect.top(), 96.0 * s, rect.height()),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                label,
            )

            # Dynamic loaded-structure element color dots on the right
            syms = self._symbols[:5]
            dot_r = 5.2 * s
            gap = 14.2 * s
            start_x = rect.right() - 14.0 * s - (len(syms) - 1) * gap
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


class _ElidedCollapsibleHeaderButton(QPushButton):
    """Collapsible header button that elides long titles cleanly without inflating minimumSizeHint."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._badge_reserve_fn: Callable[[], int] | None = None

    def minimumSizeHint(self) -> QSize:
        sz = super().minimumSizeHint()
        return QSize(0, sz.height())

    def paintEvent(self, _event: Any) -> None:
        sp = QStylePainter(self)
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        badge_reserve = self._badge_reserve_fn() if self._badge_reserve_fn is not None else 0
        avail_w = max(24, int(self.width()) - badge_reserve - 22)
        plain = self.text().replace("&&", "&")
        fm = QFontMetrics(self.font())
        if fm.horizontalAdvance(plain) > avail_w:
            elided = fm.elidedText(plain, Qt.TextElideMode.ElideRight, avail_w)
            opt.text = elided.replace("&", "&&")
        sp.drawControl(QStyle.ControlElement.CE_PushButton, opt)


class CollapsibleSection(QFrame):
    """Reusable accordion section with animated height toggle and ``ui_scale`` support."""

    toggled = Signal(bool)

    def __init__(self, title: str, expanded: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CollapsibleSection")
        self._title = str(title)
        self._expanded = bool(expanded)
        self._ui_scale: float = 1.0
        self._badge_text: str = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self.header_btn = _ElidedCollapsibleHeaderButton(self)
        self.header_btn.setObjectName("CollapsibleHeader")
        self.header_btn.setCheckable(True)
        self.header_btn.setChecked(self._expanded)
        self.header_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.header_btn.setMinimumWidth(0)
        self.header_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.header_btn.clicked.connect(self._on_header_clicked)
        hdr_inner = QHBoxLayout(self.header_btn)
        hdr_inner.setContentsMargins(0, 0, 8, 0)
        hdr_inner.setSpacing(4)
        hdr_inner.addStretch(1)
        self.badge_label = QLabel("", self.header_btn)
        self.badge_label.setObjectName("SectionBadge")
        self.badge_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.badge_label.hide()
        hdr_inner.addWidget(self.badge_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self.header_btn._badge_reserve_fn = (
            lambda: (self.badge_label.sizeHint().width() + 8) if self.badge_label.isVisible() else 0
        )
        root.addWidget(self.header_btn)

        self.body = QFrame(self)
        self.body.setObjectName("SurfaceCard")
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(10, 10, 10, 10)
        self.body_layout.setSpacing(6)
        root.addWidget(self.body)

        self._anim = QPropertyAnimation(self.body, b"maximumHeight", self)
        self._anim.setDuration(110)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.finished.connect(self._on_anim_finished)

        self._sync_header_text()
        if not self._expanded:
            self.body.setVisible(False)
            self.body.setMaximumHeight(0)
        else:
            self.body.setVisible(True)
            self.body.setMaximumHeight(16777215)
        self.set_ui_scale(1.0)

    def _sync_header_text(self) -> None:
        glyph = "▾" if self._expanded else "▸"
        safe_title = self._title.replace("&", "&&")
        self.header_btn.setText(f"{glyph}  {safe_title}")

    def set_active_badge(self, text: str | None) -> None:
        """Show or hide a compact right-aligned status pill on the collapsible header."""
        lbl = getattr(self, "badge_label", None)
        if lbl is None:
            return
        clean = str(text or "").strip()
        if clean == self._badge_text:
            return
        self._badge_text = clean
        if clean:
            lbl.setText(clean)
            lbl.show()
        else:
            lbl.setText("")
            lbl.hide()

    def is_expanded(self) -> bool:
        return self._expanded

    def _on_header_clicked(self) -> None:
        self.set_expanded(not self._expanded, animate=True)

    def _on_anim_finished(self) -> None:
        if self._expanded:
            self.body.setMaximumHeight(16777215)
        else:
            self.body.setVisible(False)
            self.body.setMaximumHeight(0)

    def _measure_body_height(self) -> int:
        w = max(180, self.body.width() or self.width())
        self.body.setMaximumHeight(16777215)
        self.body_layout.activate()
        h_hint = self.body.sizeHint().height()
        h_lay = self.body_layout.sizeHint().height()
        h_fw = self.body.heightForWidth(w) if self.body.hasHeightForWidth() else 0
        return max(24, h_hint, h_lay, h_fw)

    def set_expanded(self, expanded: bool, animate: bool = False) -> None:
        target = bool(expanded)
        if target == self._expanded and self.body.isVisible() == target and self._anim.state() != QPropertyAnimation.State.Running:
            return
        self._expanded = target
        self.header_btn.blockSignals(True)
        self.header_btn.setChecked(target)
        self.header_btn.blockSignals(False)
        self._sync_header_text()
        self._anim.stop()

        if not animate or not self.isVisible():
            if target:
                self.body.setMaximumHeight(16777215)
                self.body.setVisible(True)
            else:
                self.body.setVisible(False)
                self.body.setMaximumHeight(0)
        else:
            if target:
                cur_h = max(0, self.body.height()) if self.body.isVisible() else 0
                target_h = self._measure_body_height()
                self.body.setMaximumHeight(cur_h)
                self.body.setVisible(True)
                self._anim.setStartValue(cur_h)
                self._anim.setEndValue(target_h)
                self._anim.start()
            else:
                cur_h = max(0, self.body.height())
                if cur_h <= 0:
                    self.body.setVisible(False)
                    self.body.setMaximumHeight(0)
                else:
                    self._anim.setStartValue(cur_h)
                    self._anim.setEndValue(0)
                    self._anim.start()
        self.updateGeometry()
        self.toggled.emit(target)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        s = self._ui_scale
        self.header_btn.setFixedHeight(max(30, round(36 * s)))
        self.header_btn.setFont(_px_font(self.header_btn.font(), max(11, round(13.5 * s)), QFont.Weight.DemiBold))
        m = max(6, round(8 * s))
        self.body_layout.setContentsMargins(m, m, m, m)
        self.body_layout.setSpacing(max(4, round(6 * s)))
        self.updateGeometry()
        self.update()


ATOM_POPOVER_SWATCHES: tuple[str, ...] = (
    "#1E7A56",  # Forest green
    "#356996",  # Slate blue
    "#A63A50",  # Burgundy
    "#6E5A8E",  # Muted plum
    "#2B8C9E",  # Academic teal
)


class AtomContextPopover(QFrame):
    """Compact floating card near selected atom offering quick color swatches & actions."""

    color_selected = Signal(str)
    expand_shell_requested = Signal()
    toggle_glow_requested = Signal()
    toggle_poly_requested = Signal()
    pin_requested = Signal()
    copy_sel_requested = Signal()
    dismissed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AtomContextPopover")
        self._ui_scale: float = 1.0
        self._active_color: str = ""

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)
        self._root_layout = lay

        # Hidden backing title label kept for API compatibility (hover tooltip already shows atom info)
        self.lbl_title = QLabel("Atom", self)
        self.lbl_title.setObjectName("PillText")
        self.lbl_title.hide()
        self.btn_close = QPushButton("×", self)
        self.btn_close.setProperty("ghost", "true")
        self.btn_close.setToolTip("Close popover (Esc)")
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.clicked.connect(self.dismissed.emit)

        swatch_row = QHBoxLayout()
        swatch_row.setContentsMargins(0, 0, 0, 0)
        swatch_row.setSpacing(6)
        self._swatch_row = swatch_row
        self.swatch_buttons: list[QPushButton] = []
        for hx in ATOM_POPOVER_SWATCHES:
            sb = QPushButton("", self)
            sb.setCursor(Qt.CursorShape.PointingHandCursor)
            sb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            sb.setProperty("swatch_hex", hx)
            sb.setToolTip(f"Color atom {hx}")
            sb.clicked.connect(lambda _c=False, c=hx: self.color_selected.emit(c))
            swatch_row.addWidget(sb)
            self.swatch_buttons.append(sb)
        swatch_row.addStretch(1)
        swatch_row.addWidget(self.btn_close)
        lay.addLayout(swatch_row)

        act_row = QHBoxLayout()
        act_row.setContentsMargins(0, 0, 0, 0)
        act_row.setSpacing(4)
        self._act_row = act_row
        self.btn_shell = QPushButton("+Shell", self)
        self.btn_glow = QPushButton("Glow", self)
        self.btn_glow.setCheckable(True)
        self.btn_poly = QPushButton("Poly", self)
        self.btn_poly.setCheckable(True)
        self.btn_pin = QPushButton("Pin", self)
        self.btn_copy_sel = QPushButton("Copy @sel", self)
        self.btn_copy_sel.setToolTip("Copy concise @sel tag for external agents & sync ~/.atmos/bridge/")
        for btn in (self.btn_shell, self.btn_glow, self.btn_poly, self.btn_pin, self.btn_copy_sel):
            btn.setProperty("popover_act", "true")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            act_row.addWidget(btn)
        self.btn_shell.clicked.connect(self.expand_shell_requested.emit)
        self.btn_glow.clicked.connect(self.toggle_glow_requested.emit)
        self.btn_poly.clicked.connect(self.toggle_poly_requested.emit)
        self.btn_pin.clicked.connect(self.pin_requested.emit)
        self.btn_copy_sel.clicked.connect(self.copy_sel_requested.emit)
        lay.addLayout(act_row)

        self.set_ui_scale(1.0)

    def _apply_swatch_styles(self) -> None:
        s = self._ui_scale
        sz = max(16, round(20 * s))
        rad = sz // 2
        for sb in self.swatch_buttons:
            hx = str(sb.property("swatch_hex") or "#1E7A56")
            active = hx.upper() == self._active_color.upper()
            border = "2px solid #F4F7FA" if active else "1px solid rgba(255, 255, 255, 55)"
            sb.setFixedSize(sz, sz)
            sb.setStyleSheet(
                f"QPushButton {{ background-color: {hx}; border: {border}; border-radius: {rad}px; padding: 0px; }}"
                f"QPushButton:hover {{ border: 2px solid #FFFFFF; }}"
            )

    def set_atom_context(
        self,
        label: str,
        index: int,
        xyz: tuple[float, float, float],
        *,
        n_selected: int = 1,
        active_color: str = "",
        glow_active: bool = False,
        poly_active: bool = False,
    ) -> None:
        extra = f" (+{n_selected - 1})" if n_selected > 1 else ""
        self.lbl_title.setText(f"{label} · #{index} · z = {float(xyz[2]):.2f} Å{extra}")
        self._active_color = str(active_color or "").strip()
        self._apply_swatch_styles()
        for btn, state in ((self.btn_glow, glow_active), (self.btn_poly, poly_active)):
            btn.blockSignals(True)
            btn.setChecked(bool(state))
            btn.blockSignals(False)
        self.adjustSize()

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        s = self._ui_scale
        self._root_layout.setContentsMargins(max(8, round(10 * s)), max(6, round(8 * s)), max(8, round(10 * s)), max(6, round(8 * s)))
        self._root_layout.setSpacing(max(4, round(6 * s)))
        self._swatch_row.setSpacing(max(4, round(6 * s)))
        self._act_row.setSpacing(max(3, round(4 * s)))
        self.lbl_title.setFont(_px_font(self.lbl_title.font(), max(10, round(12.5 * s)), QFont.Weight.DemiBold))
        cb_sz = max(20, round(24 * s))
        self.btn_close.setFixedSize(cb_sz, cb_sz)
        self.btn_close.setFont(_px_font(self.btn_close.font(), max(11, round(14 * s)), QFont.Weight.Medium))
        act_font = _px_font(self.font(), max(10, round(12 * s)), QFont.Weight.Medium)
        for btn in (self.btn_shell, self.btn_glow, self.btn_poly, self.btn_pin, self.btn_copy_sel):
            btn.setFont(act_font)
        self._apply_swatch_styles()
        self.adjustSize()
        self.updateGeometry()
        self.update()


class WrappingChoiceButton(QPushButton):
    """Multi-line word-wrapping clickable choice/chip button with zero horizontal clipping."""

    def __init__(
        self,
        title: str,
        detail: str = "",
        *,
        tooltip: str = "",
        trailing_glyph: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("", parent)
        self._title_text = str(title or "").strip()
        self._detail_text = str(detail or "").strip()
        self._trailing_glyph = str(trailing_glyph or "").strip()
        self._full_text = (
            f"{self._title_text}\n{self._detail_text}"
            if self._detail_text
            else self._title_text
        )
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        outer_lay = QHBoxLayout(self)
        outer_lay.setContentsMargins(9, 6, 9, 6)
        outer_lay.setSpacing(6)

        text_lay = QVBoxLayout()
        text_lay.setContentsMargins(0, 0, 0, 0)
        text_lay.setSpacing(2)
        self._text_lay = text_lay

        self.lbl_title = QLabel(self._title_text, self)
        self.lbl_title.setObjectName("ChoiceTitleLabel")
        self.lbl_title.setWordWrap(True)
        self.lbl_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        text_lay.addWidget(self.lbl_title)

        self.lbl_detail: QLabel | None = None
        if self._detail_text:
            self.lbl_detail = QLabel(self._detail_text, self)
            self.lbl_detail.setObjectName("ChoiceDetailLabel")
            self.lbl_detail.setWordWrap(True)
            self.lbl_detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.lbl_detail.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            text_lay.addWidget(self.lbl_detail)

        outer_lay.addLayout(text_lay, 1)
        self.lbl_trailing: QLabel | None = None
        if self._trailing_glyph:
            self.lbl_trailing = QLabel(self._trailing_glyph, self)
            self.lbl_trailing.setObjectName("ChoiceDetailLabel")
            self.lbl_trailing.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            outer_lay.addWidget(self.lbl_trailing, 0, Qt.AlignmentFlag.AlignVCenter)

        self.setToolTip(tooltip or self._full_text)

    def text(self) -> str:
        return self._full_text

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        lay = self.layout()
        if lay is None:
            return super().heightForWidth(width)
        m = lay.contentsMargins()
        trail_w = 18 if self.lbl_trailing is not None else 0
        inner_w = max(80, int(width) - m.left() - m.right() - trail_w)
        h = m.top() + m.bottom()
        h += max(16, self.lbl_title.heightForWidth(inner_w))
        if self.lbl_detail is not None:
            h += self._text_lay.spacing() + max(14, self.lbl_detail.heightForWidth(inner_w))
        return max(28, h)

    def sizeHint(self) -> QSize:
        w = max(140, self.width() if self.width() > 40 else 220)
        return QSize(w, self.heightForWidth(w))

    def minimumSizeHint(self) -> QSize:
        w = max(140, self.width() if self.width() > 40 else 220)
        return QSize(0, self.heightForWidth(w))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.updateGeometry()
