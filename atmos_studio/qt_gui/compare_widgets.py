"""Split Compare right-hand pane: a header bar plus a lazily created second OpenGL viewport.

Pure view: the pane owns no scientific state and never talks to the window directly. The
window's :class:`~atmos_studio.qt_gui.compare_controller.CompareControllerMixin` installs scenes,
mirrors cameras and reacts to the header signals. The second :class:`AtomicGLViewport` (and its
OpenGL context) is only created by :meth:`CompareViewportPane.ensure_viewport`, so a default
launch pays nothing for the feature.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from .theme import PALETTE, normalize_ui_scale

if TYPE_CHECKING:
    from .gl_viewport import AtomicGLViewport

SYNC_TOOLTIP = "Sync camera rotation, pan and zoom between left and right viewports"
CLOSE_TOOLTIP = "Close split compare (Esc)"
_HEADER_BG = "#121920"
_SYNC_ON_BG = "#1C3A3D"
_BASE_HEADER_H = 30


class _ElidedLabel(QLabel):
    """One-line label that elides its text to the available width; the tooltip keeps the full text."""

    _MIN_W = 36

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text = ""
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.set_full_text(text)

    def full_text(self) -> str:
        return self._full_text

    def set_full_text(self, text: str) -> None:
        self._full_text = str(text or "")
        self.setToolTip(self._full_text)
        self.updateGeometry()
        self._refresh_elide()

    def sizeHint(self) -> QSize:
        base = super().sizeHint()
        return QSize(self.fontMetrics().horizontalAdvance(self._full_text) + 4, base.height())

    def minimumSizeHint(self) -> QSize:
        base = super().minimumSizeHint()
        return QSize(min(self._MIN_W, self.sizeHint().width()), base.height())

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._refresh_elide()

    def _refresh_elide(self) -> None:
        avail = max(0, self.width())
        shown = self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideRight, avail) if avail else self._full_text
        if shown != self.text():
            self.setText(shown)


class CompareLeftHeader(QFrame):
    """Matching left-side Split Compare header paired horizontally with :attr:`CompareViewportPane.header`."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CompareLeftHeader")
        self._ui_scale = 1.0
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 8, 0)
        lay.setSpacing(6)
        self.lbl_title = _ElidedLabel("Current", self)
        self.lbl_title.setObjectName("CompareTitle")
        self.lbl_detail = _ElidedLabel("", self)
        self.lbl_detail.setObjectName("CompareDetail")
        self.lbl_detail.setMinimumWidth(0)
        self.lbl_detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_detail, 1)
        self._apply_style()

    def set_header(self, title: str, detail: str = "") -> None:
        self.lbl_title.set_full_text(str(title or "Current"))
        self.lbl_detail.set_full_text(str(detail or ""))

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._apply_style()

    def _apply_style(self) -> None:
        s = min(1.12, self._ui_scale)
        head_h = round(_BASE_HEADER_H * s)
        self.setFixedHeight(head_h)
        title_px = round(12 * s)
        small_px = round(11 * s)
        p = PALETTE
        self.setStyleSheet(
            f"QFrame#CompareLeftHeader {{ background: {_HEADER_BG}; border: none;"
            f" border-bottom: 1px solid {p['border_subtle']}; }}"
            f"QLabel#CompareTitle {{ color: {p['text']}; font-size: {title_px}px; font-weight: 600; background: transparent; }}"
            f"QLabel#CompareDetail {{ color: {p['text_muted']}; font-size: {small_px}px; background: transparent; }}"
        )
        self.lbl_title._refresh_elide()
        self.lbl_detail._refresh_elide()


class CompareHeaderRow(QWidget):
    """Unified header strip above ``compare_splitter`` whose left/right halves track the split divider 1:1."""

    def __init__(
        self,
        left_header: CompareLeftHeader,
        right_header: QFrame,
        splitter: QWidget,
        right_pane: QWidget,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("CompareHeaderRow")
        self._left = left_header
        self._right = right_header
        self._splitter = splitter
        self._right_pane = right_pane
        self._ui_scale = 1.0
        self._left.setParent(self)
        self._right.setParent(self)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(0)
        self._sync_height()
        splitter.installEventFilter(self)
        right_pane.installEventFilter(self)

    def _sync_height(self) -> None:
        h = max(self._left.height(), self._right.height(), round(_BASE_HEADER_H * min(1.12, self._ui_scale)))
        self.setFixedHeight(h)

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._left.set_ui_scale(self._ui_scale)
        self._sync_height()
        self.sync_geometry()

    def sizeHint(self) -> QSize:
        return QSize(0, self.height() or _BASE_HEADER_H)

    def minimumSizeHint(self) -> QSize:
        return QSize(0, self.height() or _BASE_HEADER_H)

    def sync_geometry(self) -> None:
        if self.isHidden():
            return
        self._sync_height()
        w = max(0, self.width())
        h = max(1, self.height())
        if not self._right_pane.isHidden() and self._right_pane.width() > 0:
            pane_x = max(0, min(w, int(self._right_pane.x())))
        else:
            pane_x = w // 2
        self._left.setGeometry(0, 0, pane_x, h)
        self._right.setGeometry(pane_x, 0, max(0, w - pane_x), h)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.sync_geometry()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.sync_geometry()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj in (self._splitter, self._right_pane) and event.type() in (QEvent.Type.Resize, QEvent.Type.Move):
            self.sync_geometry()
        return super().eventFilter(obj, event)


class CompareViewportPane(QFrame):
    """Header (title, detail, Thinking pill, Sync / Apply / Open Tab / Close) over a second viewport."""

    sync_toggled = Signal(bool)
    apply_requested = Signal()
    open_tab_requested = Signal()
    close_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ComparePane")
        self._ui_scale = 1.0
        self._viewport: AtomicGLViewport | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header = QFrame(self)
        self.header.setObjectName("CompareHeader")
        head = QHBoxLayout(self.header)
        head.setContentsMargins(10, 0, 6, 0)
        head.setSpacing(6)
        self.lbl_title = _ElidedLabel("Compare", self.header)
        self.lbl_title.setObjectName("CompareTitle")
        self.lbl_detail = _ElidedLabel("", self.header)
        self.lbl_detail.setObjectName("CompareDetail")
        self.lbl_detail.setMinimumWidth(0)
        self.lbl_detail.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_thinking = QLabel("Thinking…", self.header)
        self.lbl_thinking.setObjectName("CompareThinking")
        self.lbl_thinking.hide()

        self.btn_sync = QPushButton("Sync", self.header)
        self.btn_sync.setObjectName("CompareSync")
        self.btn_sync.setCheckable(True)
        self.btn_sync.setChecked(True)
        self.btn_sync.setToolTip(SYNC_TOOLTIP)
        self.btn_sync.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_sync.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_sync.toggled.connect(self.sync_toggled.emit)

        self.btn_apply = QPushButton("Apply", self.header)
        self.btn_apply.setObjectName("CompareApply")
        self.btn_apply.setToolTip("Apply the proposed result to the document")
        self.btn_apply.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_apply.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_apply.clicked.connect(lambda _c=False: self.apply_requested.emit())
        self.btn_apply.hide()

        self.btn_open_tab = QPushButton("Open Tab", self.header)
        self.btn_open_tab.setObjectName("CompareOpenTab")
        self.btn_open_tab.setToolTip("Open the right-hand result as a new document tab")
        self.btn_open_tab.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_open_tab.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_open_tab.clicked.connect(lambda _c=False: self.open_tab_requested.emit())
        self.btn_open_tab.hide()

        self.btn_close = QPushButton("×", self.header)
        self.btn_close.setObjectName("CompareClose")
        self.btn_close.setToolTip(CLOSE_TOOLTIP)
        self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_close.clicked.connect(lambda _c=False: self.close_requested.emit())

        head.addWidget(self.lbl_title)
        head.addWidget(self.lbl_detail, 1)
        head.addWidget(self.lbl_thinking)
        for btn in (self.btn_sync, self.btn_apply, self.btn_open_tab, self.btn_close):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            head.addWidget(btn)
        root.addWidget(self.header)

        self.body = QWidget(self)
        self.body.setObjectName("CompareBody")
        self._body_layout = QVBoxLayout(self.body)
        self._body_layout.setContentsMargins(0, 0, 0, 0)
        self._body_layout.setSpacing(0)
        root.addWidget(self.body, 1)

        self._apply_style()
        self.hide()

    # -- viewport --

    @property
    def viewport(self) -> AtomicGLViewport | None:
        """The second viewport, or ``None`` until the first :meth:`ensure_viewport`."""
        return self._viewport

    def ensure_viewport(self) -> AtomicGLViewport:
        """Create the second viewport (and its GL context) on first use; later calls return it."""
        if self._viewport is None:
            from .gl_viewport import AtomicGLViewport

            vp = AtomicGLViewport(self.body)
            vp.setObjectName("CompareViewport")
            if hasattr(vp, "set_ui_scale"):
                vp.set_ui_scale(self._ui_scale)
            self._body_layout.addWidget(vp, 1)
            self._viewport = vp
        return self._viewport

    def release_viewport(self) -> None:
        """Stop timers and free the second viewport's GL resources (window teardown)."""
        vp = self._viewport
        if vp is None:
            return
        vp.close()
        vp.cleanup_gl()

    # -- header state --

    def set_header(
        self,
        title: str,
        detail: str = "",
        *,
        show_apply: bool = False,
        show_open_tab: bool = False,
        thinking: bool = False,
    ) -> None:
        self.lbl_title.set_full_text(str(title or "Compare"))
        self.lbl_detail.set_full_text(str(detail or ""))
        self.btn_apply.setVisible(bool(show_apply))
        self.btn_open_tab.setVisible(bool(show_open_tab))
        self.set_thinking(thinking)

    def set_thinking(self, on: bool) -> None:
        self.lbl_thinking.setVisible(bool(on))

    def title_text(self) -> str:
        return self.lbl_title.full_text()

    def detail_text(self) -> str:
        return self.lbl_detail.full_text()

    def set_sync_checked(self, on: bool) -> None:
        """Reflect the sync state without emitting :attr:`sync_toggled`."""
        self.btn_sync.blockSignals(True)
        try:
            self.btn_sync.setChecked(bool(on))
        finally:
            self.btn_sync.blockSignals(False)

    def detach_header(self) -> QFrame:
        """Detach :attr:`header` from this pane's vertical layout so it can align above a splitter."""
        lay = self.layout()
        if lay is not None:
            lay.removeWidget(self.header)
        self._header_detached = True
        self._apply_style()
        return self.header

    # -- scaling / style --

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._apply_style()
        if self._viewport is not None and hasattr(self._viewport, "set_ui_scale"):
            self._viewport.set_ui_scale(self._ui_scale)

    def _apply_style(self) -> None:
        s = min(1.12, self._ui_scale)
        head_h = round(_BASE_HEADER_H * s)
        self.header.setFixedHeight(head_h)
        btn_h = max(20, head_h - 8)
        self.btn_close.setFixedSize(btn_h, btn_h)
        title_px = round(12 * s)
        small_px = round(11 * s)
        p = PALETTE
        self.setStyleSheet(
            f"QFrame#ComparePane {{ background: {p['bg']}; border: none; border-left: 1px solid {p['border_strong']}; }}"
            f"QWidget#CompareBody {{ background: {p['bg']}; }}"
        )
        left_seam = f" border-left: 1px solid {p['border_strong']};" if getattr(self, "_header_detached", False) else ""
        self.header.setStyleSheet(
            f"QFrame#CompareHeader {{ background: {_HEADER_BG}; border: none;"
            f" border-bottom: 1px solid {p['border_subtle']};{left_seam} }}"
            f"QLabel#CompareTitle {{ color: {p['text']}; font-size: {title_px}px; font-weight: 600; background: transparent; }}"
            f"QLabel#CompareDetail {{ color: {p['text_muted']}; font-size: {small_px}px; background: transparent; }}"
            f"QLabel#CompareThinking {{ color: {p['accent_text']}; font-size: {small_px}px; background: {p['well']};"
            f" border: 1px solid {p['border_accent']}; border-radius: 8px; padding: 1px 8px; }}"
            f"QPushButton#CompareSync {{ color: {p['text_muted']}; font-size: {small_px}px; background: transparent;"
            f" border: 1px solid {p['border_strong']}; border-radius: 6px; padding: 2px 10px; min-height: {btn_h - 6}px; }}"
            f"QPushButton#CompareSync:hover {{ color: {p['text']}; border: 1px solid {p['hover_ring']}; }}"
            f"QPushButton#CompareSync:checked {{ color: {p['accent_ring']}; background: {_SYNC_ON_BG};"
            f" border: 1px solid {p['border_accent']}; }}"
            f"QPushButton#CompareApply {{ color: #F4F9F9; font-size: {small_px}px; font-weight: 600;"
            f" background: {p['accent']}; border: 1px solid {p['border_accent']}; border-radius: 6px;"
            f" padding: 2px 10px; min-height: {btn_h - 6}px; }}"
            f"QPushButton#CompareApply:hover {{ background: {p['accent_hover']}; border: 1px solid {p['accent_ring']}; }}"
            f"QPushButton#CompareOpenTab {{ color: {p['text']}; font-size: {small_px}px; background: {p['card']};"
            f" border: 1px solid {p['border_strong']}; border-radius: 6px;"
            f" padding: 2px 9px; min-height: {btn_h - 6}px; }}"
            f"QPushButton#CompareOpenTab:hover {{ background: {p['surface']}; border: 1px solid {p['hover_ring']}; }}"
            f"QPushButton#CompareClose {{ color: {p['text_muted']}; font-size: {small_px}px; background: transparent;"
            f" border: 1px solid {_HEADER_BG}; border-radius: 6px; padding: 0px; }}"
            f"QPushButton#CompareClose:hover {{ color: {p['text']}; background: {p['surface']}; border: 1px solid {p['border_strong']}; }}"
        )
        self.lbl_title._refresh_elide()
        self.lbl_detail._refresh_elide()


__all__ = ["CLOSE_TOOLTIP", "CompareHeaderRow", "CompareLeftHeader", "CompareViewportPane", "SYNC_TOOLTIP"]
