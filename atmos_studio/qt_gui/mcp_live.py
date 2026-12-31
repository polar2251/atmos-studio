"""Real-time MCP Live steering bar and Split Compare approval controller.

Provides a sleek single-row bar above the 3D viewport for steering external MCP
agents (Antigravity, Claude Code, Codex, Cursor) while watching edits live:

- Status indicator (``MCP Live`` / ``AI Paused`` / ``Review Pending``)
- ``Pause`` / ``Resume`` and ``Stop AI`` controls writing ``~/.atmos/bridge/control.json``
- One-line steering note input (automatically accompanied by current ``@sel`` atom indices)
- Inline ``Approve`` / ``Reject`` buttons + automatic Split Compare preview when
  ``atmos_edit(..., wait_approval=True)`` writes ``~/.atmos/bridge/approval.json``
- ``Copy MCP`` button copying the ready-to-paste ``atmos install-mcp`` JSON snippet
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import time
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QWidget,
)

from .theme import PALETTE, normalize_ui_scale

_LOG = logging.getLogger(__name__)
_HEARTBEAT_INTERVAL_MS = 5000
_APPROVAL_POLL_MS = 250
_GUI_CMD_MAX_AGE_S = 60.0

_STATE_DOT_COLORS = {
    "live": "#3FA384",
    "paused": "#C8A858",
    "review": "#7CA6C8",
}
_STATE_LABELS = {
    "live": "MCP Live",
    "paused": "AI Paused",
    "review": "Review Pending",
}


class McpLiveToggleButton(QPushButton):
    """Compact TopBar toggle badge (``● MCP``) that opens/closes :class:`McpLiveBar`."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self.setObjectName("McpLiveToggleBtn")
        self.setCheckable(True)
        self.setChecked(False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._ui_scale = 1.0
        self._state = "live"
        self._hovered = False
        self.setToolTip("Show / hide MCP Live steering bar (auto-opens on AI pause or approval)")
        self._update_metrics()

    @property
    def mcp_state(self) -> str:
        return self._state

    def set_state(self, state: str) -> None:
        norm = state if state in _STATE_DOT_COLORS else "live"
        if norm != self._state:
            self._state = norm
            self.update()

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._update_metrics()

    def _update_metrics(self) -> None:
        s = min(1.06, self._ui_scale)
        h = max(26, round(30 * s))
        f = QFont(self.font())
        f.setPixelSize(max(10, round(11.5 * s)))
        f.setWeight(QFont.Weight.DemiBold)
        self.setFont(f)
        tw = QFontMetrics(f).horizontalAdvance("MCP")
        w = max(50, round(tw + 26 * s))
        self.setFixedSize(w, h)
        self.updateGeometry()
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(self.width() or 56, self.height() or 30)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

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
        s = min(1.06, self._ui_scale)
        r = QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75)
        rad = max(5.0, 7.0 * s)

        if self._state == "review":
            bg = QColor(PALETTE["accent_hover"] if self._hovered else PALETTE["accent"])
            bd = QColor(PALETTE["accent_ring"])
            fg = QColor("#F4F9F9")
            dot = QColor("#F4F9F9")
        elif self._state == "paused":
            bg = QColor("#352C1B" if self._hovered else "#2A2418")
            bd = QColor("#C8A858")
            fg = QColor("#E8D59C")
            dot = QColor("#C8A858")
        elif self.isChecked():
            bg = QColor("#22323D" if self._hovered else PALETTE["card"])
            bd = QColor(PALETTE["accent_ring"] if self._hovered else PALETTE["border_accent"])
            fg = QColor(PALETTE["text"])
            dot = QColor(_STATE_DOT_COLORS["live"])
        else:
            bg = QColor(PALETTE["surface"] if self._hovered else PALETTE["card"])
            bd = QColor(PALETTE["border_strong"] if self._hovered else PALETTE["border_subtle"])
            fg = QColor(PALETTE["text"] if self._hovered else PALETTE["text_muted"])
            dot = QColor(_STATE_DOT_COLORS["live"])

        p.setPen(QPen(bd, 1.0))
        p.setBrush(bg)
        p.drawRoundedRect(r, rad, rad)

        dot_r = max(2.6, 3.0 * s)
        dot_x = r.left() + 9.0 * s
        dot_y = r.center().y()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        p.drawEllipse(QPointF(dot_x, dot_y), dot_r, dot_r)

        p.setFont(self.font())
        p.setPen(fg)
        txt_r = QRectF(dot_x + dot_r + 4.5 * s, r.top(), max(10.0, r.right() - (dot_x + dot_r + 7.5 * s)), r.height())
        p.drawText(txt_r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, "MCP")


class McpLiveBar(QFrame):
    """Single-row real-time steering bar mounted cleanly above the 3D viewport."""

    pause_toggled = Signal(bool)
    stop_clicked = Signal()
    note_submitted = Signal(str)
    approve_clicked = Signal()
    reject_clicked = Signal()
    copy_mcp_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("McpLiveBar")
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._ui_scale = 1.0
        self._state = "live"
        self._review_summary = ""

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(6)

        self.lbl_dot = QLabel("●", self)
        self.lbl_dot.setObjectName("McpLiveDot")
        self.lbl_state = QLabel(_STATE_LABELS["live"], self)
        self.lbl_state.setObjectName("McpLiveState")
        lay.addWidget(self.lbl_dot)
        lay.addWidget(self.lbl_state)

        self.btn_mcp_pause = QPushButton("Pause", self)
        self.btn_mcp_pause.setObjectName("McpLiveBtn")
        self.btn_mcp_pause.setCheckable(True)
        self.btn_mcp_pause.setToolTip("Pause upcoming MCP agent ops (writes ~/.atmos/bridge/control.json)")
        self.btn_mcp_pause.clicked.connect(self._on_pause_btn_clicked)

        self.btn_mcp_stop = QPushButton("Stop AI", self)
        self.btn_mcp_stop.setObjectName("McpLiveStopBtn")
        self.btn_mcp_stop.setToolTip("Immediately halt active MCP edit/relaxation ops")
        self.btn_mcp_stop.clicked.connect(self.stop_clicked.emit)

        lay.addWidget(self.btn_mcp_pause)
        lay.addWidget(self.btn_mcp_stop)

        # Conditional approval review controls (shown only when approval.json is pending)
        self.review_holder = QFrame(self)
        self.review_holder.setObjectName("McpLiveReviewBox")
        rlay = QHBoxLayout(self.review_holder)
        rlay.setContentsMargins(6, 1, 6, 1)
        rlay.setSpacing(6)
        self.lbl_mcp_review = QLabel("", self.review_holder)
        self.lbl_mcp_review.setObjectName("McpLiveReviewText")
        self.lbl_mcp_review.setTextFormat(Qt.TextFormat.PlainText)
        self.btn_mcp_reject = QPushButton("Reject", self.review_holder)
        self.btn_mcp_reject.setObjectName("McpLiveRejectBtn")
        self.btn_mcp_reject.setToolTip("Reject proposed MCP edit without modifying the target file")
        self.btn_mcp_approve = QPushButton("Approve", self.review_holder)
        self.btn_mcp_approve.setObjectName("McpLiveApproveBtn")
        self.btn_mcp_approve.setToolTip("Approve proposed MCP edit and let the agent save & sync")
        self.btn_mcp_reject.clicked.connect(self.reject_clicked.emit)
        self.btn_mcp_approve.clicked.connect(self.approve_clicked.emit)
        rlay.addWidget(self.lbl_mcp_review, 1)
        rlay.addWidget(self.btn_mcp_reject)
        rlay.addWidget(self.btn_mcp_approve)
        self.review_holder.hide()
        lay.addWidget(self.review_holder, 1)

        self._spacer_widget = QWidget(self)
        self._spacer_widget.setStyleSheet("background: transparent;")
        lay.addWidget(self._spacer_widget, 1)

        self.entry_mcp_note = QLineEdit(self)
        self.entry_mcp_note.setObjectName("McpLiveNote")
        self.entry_mcp_note.setPlaceholderText("Steer AI (+ @sel)...")
        self.entry_mcp_note.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.entry_mcp_note.setMinimumWidth(64)
        self.entry_mcp_note.setMaximumWidth(260)
        self.entry_mcp_note.returnPressed.connect(self._emit_note)

        self.btn_mcp_send = QPushButton("Send", self)
        self.btn_mcp_send.setObjectName("McpLiveBtn")
        self.btn_mcp_send.setToolTip("Send steering note + selected atoms to ~/.atmos/bridge/control.json")
        self.btn_mcp_send.clicked.connect(self._emit_note)

        self.btn_mcp_copy = QPushButton("Copy MCP", self)
        self.btn_mcp_copy.setObjectName("McpLiveBtn")
        self.btn_mcp_copy.setToolTip("Copy ATMOS MCP server config JSON (Claude Code / Codex / Cursor)")
        self.btn_mcp_copy.clicked.connect(self.copy_mcp_clicked.emit)

        for btn in (
            self.btn_mcp_pause,
            self.btn_mcp_stop,
            self.btn_mcp_reject,
            self.btn_mcp_approve,
            self.btn_mcp_send,
            self.btn_mcp_copy,
        ):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        lay.addWidget(self.entry_mcp_note)
        lay.addWidget(self.btn_mcp_send)
        lay.addWidget(self.btn_mcp_copy)

        self._apply_style()

    def _on_pause_btn_clicked(self, checked: bool) -> None:
        self.pause_toggled.emit(bool(checked))

    def _emit_note(self) -> None:
        self.note_submitted.emit(self.entry_mcp_note.text())

    def set_paused_state(self, paused: bool) -> None:
        self.btn_mcp_pause.blockSignals(True)
        self.btn_mcp_pause.setChecked(bool(paused))
        self.btn_mcp_pause.setText("Resume" if paused else "Pause")
        self.btn_mcp_pause.blockSignals(False)
        if not self._review_summary:
            self._set_visual_state("paused" if paused else "live")

    def set_pending_approval(self, summary: str | None) -> None:
        text = str(summary or "").strip()
        self._review_summary = text
        if text:
            fm = QFontMetrics(self.lbl_mcp_review.font())
            self.lbl_mcp_review.setText(fm.elidedText(text, Qt.TextElideMode.ElideRight, 260))
            self.lbl_mcp_review.setToolTip(text)
            self.review_holder.show()
            self._spacer_widget.hide()
            self._set_visual_state("review")
        else:
            self.lbl_mcp_review.setText("")
            self.lbl_mcp_review.setToolTip("")
            self.review_holder.hide()
            self._spacer_widget.show()
            self._set_visual_state("paused" if self.btn_mcp_pause.isChecked() else "live")

    def _set_visual_state(self, state: str) -> None:
        self._state = state if state in _STATE_LABELS else "live"
        self.lbl_state.setText(_STATE_LABELS[self._state])
        dot_color = _STATE_DOT_COLORS[self._state]
        self.lbl_dot.setStyleSheet(
            f"color: {dot_color}; font-size: {max(9, round(10 * self._ui_scale))}px; background: transparent; border: none;"
        )

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._apply_style()

    def _apply_style(self) -> None:
        s = self._ui_scale
        bar_h = max(30, round(34 * s))
        fs = max(10, round(11.5 * s))
        rad = max(5, round(6 * s))
        self.setFixedHeight(bar_h)
        self.setStyleSheet(
            f"QFrame#McpLiveBar {{ background-color: {PALETTE['panel']}; "
            f"border: none; border-bottom: 1px solid {PALETTE['hairline']}; }}"
            f"QLabel#McpLiveState {{ color: {PALETTE['text_muted']}; font-size: {fs}px; "
            f"font-weight: 600; background: transparent; border: none; }}"
            f"QFrame#McpLiveReviewBox {{ background-color: {PALETTE['card']}; "
            f"border: 1px solid {PALETTE['border_accent']}; border-radius: {rad}px; }}"
            f"QLabel#McpLiveReviewText {{ color: {PALETTE['text']}; font-size: {fs}px; "
            f"background: transparent; border: none; }}"
            f"QLineEdit#McpLiveNote {{ background-color: {PALETTE['well']}; color: {PALETTE['text']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: {rad}px; "
            f"padding: 2px 8px; font-size: {fs}px; min-height: {max(20, round(22 * s))}px; }}"
            f"QLineEdit#McpLiveNote:focus {{ border: 1px solid {PALETTE['border_accent']}; }}"
            f"QPushButton#McpLiveBtn {{ background-color: {PALETTE['card']}; color: {PALETTE['text_muted']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: {rad}px; "
            f"padding: 2px 8px; font-size: {fs}px; }}"
            f"QPushButton#McpLiveBtn:hover {{ color: {PALETTE['text']}; border-color: {PALETTE['border_strong']}; }}"
            f"QPushButton#McpLiveBtn:checked {{ background-color: rgba(200, 168, 88, 0.18); "
            f"color: #E8D59C; border-color: #C8A858; }}"
            f"QPushButton#McpLiveStopBtn {{ background-color: {PALETTE['card']}; color: {PALETTE['text_muted']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: {rad}px; "
            f"padding: 2px 8px; font-size: {fs}px; }}"
            f"QPushButton#McpLiveStopBtn:hover {{ background-color: {PALETTE['danger_soft']}; "
            f"color: {PALETTE['text']}; border-color: {PALETTE['danger']}; }}"
            f"QPushButton#McpLiveRejectBtn {{ background-color: {PALETTE['card']}; color: {PALETTE['text_muted']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: {rad}px; "
            f"padding: 1px 8px; font-size: {fs}px; }}"
            f"QPushButton#McpLiveRejectBtn:hover {{ color: {PALETTE['text']}; border-color: {PALETTE['danger']}; }}"
            f"QPushButton#McpLiveApproveBtn {{ background-color: {PALETTE['accent']}; color: #F4F9F9; "
            f"border: 1px solid {PALETTE['accent']}; border-radius: {rad}px; "
            f"padding: 1px 10px; font-size: {fs}px; font-weight: 600; }}"
            f"QPushButton#McpLiveApproveBtn:hover {{ background-color: {PALETTE['accent_hover']}; "
            f"border-color: {PALETTE['accent_ring']}; }}"
        )
        self._set_visual_state(self._state)


class McpLiveControllerMixin:
    """Window-side heartbeat, steering control, and Split Compare approval loop for MCP Live."""

    _mcp_paused: bool = False
    _mcp_pending_approval: dict[str, Any] | None = None
    _mcp_last_approval_req_id: str = ""
    _mcp_last_gui_cmd_id: str = ""
    _mcp_heartbeat_written: bool = False
    _mcp_bar_user_pinned: bool = False
    _mcp_force_close: bool = False

    def _init_mcp_live_state(self) -> None:
        self._mcp_paused = False
        self._mcp_pending_approval = None
        self._mcp_last_approval_req_id = ""
        self._mcp_last_gui_cmd_id = ""
        self._mcp_heartbeat_written = False
        self._mcp_bar_user_pinned = False
        self._mcp_force_close = False

        self._mcp_heartbeat_timer = QTimer(self)
        self._mcp_heartbeat_timer.setInterval(_HEARTBEAT_INTERVAL_MS)
        self._mcp_heartbeat_timer.timeout.connect(self._refresh_mcp_heartbeat)

        self._mcp_approval_timer = QTimer(self)
        self._mcp_approval_timer.setInterval(_APPROVAL_POLL_MS)
        self._mcp_approval_timer.timeout.connect(self._poll_mcp_bridge)

    def _sync_mcp_toggle_btn(self) -> None:
        btn = getattr(self, "btn_mcp_live", None)
        bar = getattr(self, "mcp_live_bar", None)
        if btn is None:
            return
        state = "review" if self._mcp_pending_approval is not None else ("paused" if self._mcp_paused else "live")
        if hasattr(btn, "set_state"):
            btn.set_state(state)
        vis = bool(bar is not None and not bar.isHidden())
        btn.blockSignals(True)
        btn.setChecked(vis)
        btn.blockSignals(False)

    def set_mcp_live_bar_visible(self, visible: bool | None = None, *, user_action: bool = False) -> bool:
        """Show or hide the collapsible :class:`McpLiveBar` above the viewport."""
        bar = getattr(self, "mcp_live_bar", None)
        if bar is None:
            return False
        want = bar.isHidden() if visible is None else bool(visible)
        if user_action:
            self._mcp_bar_user_pinned = want
        bar.setVisible(want)
        self._sync_mcp_toggle_btn()
        if hasattr(self, "_reposition_canvas_overlays"):
            self._reposition_canvas_overlays()
        return want

    def _start_mcp_live_timers(self) -> None:
        self._refresh_mcp_heartbeat()
        self._mcp_heartbeat_timer.start()
        self._mcp_approval_timer.start()

    def _stop_mcp_live_timers(self) -> None:
        for attr in ("_mcp_heartbeat_timer", "_mcp_approval_timer"):
            tmr = getattr(self, attr, None)
            if tmr is not None:
                try:
                    tmr.stop()
                except RuntimeError:
                    pass
        if getattr(self, "_mcp_heartbeat_written", False):
            try:
                from atmos_studio.core.spatial import clear_gui_heartbeat

                clear_gui_heartbeat(pid=os.getpid())
            except OSError:
                pass
            self._mcp_heartbeat_written = False

    def _mcp_selected_indices(self) -> list[int]:
        sel = getattr(self, "_selected_atoms", None) or set()
        order = [i for i in (getattr(self, "_selection_order", None) or []) if i in sel]
        for i in sorted(sel):
            if i not in order:
                order.append(i)
        return [int(i) for i in order]

    def _mcp_document_status(self) -> tuple[list[str], list[str]]:
        """Return ``(open_documents, dirty_documents)`` across all tabs without side effects."""
        open_docs: list[str] = []
        dirty_docs: list[str] = []
        sessions = getattr(self, "_doc_sessions", None) or []
        active_idx = int(getattr(self, "_active_doc", 0))
        if sessions:
            for k, sess in enumerate(sessions):
                if k == active_idx:
                    doc = getattr(self, "doc", None)
                    loaded = getattr(self, "_structure_cache", None) is not None
                    name = (
                        self._document_display_name()
                        if hasattr(self, "_document_display_name")
                        else (sess.display_name() if hasattr(sess, "display_name") else "Untitled")
                    )
                else:
                    doc = getattr(sess, "doc", None)
                    loaded = bool(getattr(sess, "frames", None))
                    name = sess.display_name() if hasattr(sess, "display_name") else "Untitled"
                if not loaded:
                    continue
                open_docs.append(str(name))
                if doc is not None and bool(getattr(doc, "dirty", False)):
                    dirty_docs.append(str(name))
        elif getattr(self, "_structure_cache", None) is not None:
            name = self._document_display_name() if hasattr(self, "_document_display_name") else "Untitled"
            open_docs.append(str(name))
            doc = getattr(self, "doc", None)
            if doc is not None and bool(getattr(doc, "dirty", False)):
                dirty_docs.append(str(name))
        return open_docs, dirty_docs

    def _refresh_mcp_heartbeat(self) -> None:
        if getattr(self, "_closing", False):
            return
        try:
            from atmos_studio.core.spatial import write_gui_heartbeat

            src = self._current_source_path() if hasattr(self, "_current_source_path") else None
            open_docs, dirty_docs = self._mcp_document_status()
            write_gui_heartbeat(
                pid=os.getpid(),
                active_path=src,
                open_documents=open_docs,
                dirty_documents=dirty_docs,
            )
            self._mcp_heartbeat_written = True
        except OSError as exc:
            _LOG.warning("MCP Live heartbeat failed: %s", exc)

    def toggle_mcp_pause(self, paused: bool | None = None) -> bool:
        self._mcp_paused = (not self._mcp_paused) if paused is None else bool(paused)
        bar = getattr(self, "mcp_live_bar", None)
        if bar is not None:
            bar.set_paused_state(self._mcp_paused)
        if self._mcp_paused:
            self.set_mcp_live_bar_visible(True, user_action=False)
        elif not self._mcp_bar_user_pinned and self._mcp_pending_approval is None:
            self.set_mcp_live_bar_visible(False, user_action=False)
        else:
            self._sync_mcp_toggle_btn()
        note = bar.entry_mcp_note.text().strip() if bar is not None else ""
        try:
            from atmos_studio.core.spatial import read_bridge_control, write_bridge_control

            src = self._current_source_path() if hasattr(self, "_current_source_path") else None
            preserve_stop = bool(read_bridge_control().get("stop_requested", False)) if self._mcp_paused else False
            write_bridge_control(
                paused=self._mcp_paused,
                stop_requested=preserve_stop,
                note=note,
                selected_atoms=self._mcp_selected_indices(),
                source_path=src,
            )
        except OSError as exc:
            _LOG.warning("MCP Live pause write failed: %s", exc)
        self._flash_status("MCP agent paused" if self._mcp_paused else "MCP agent resumed", 2400)
        return self._mcp_paused

    def request_mcp_stop(self) -> None:
        self.set_mcp_live_bar_visible(True, user_action=False)
        bar = getattr(self, "mcp_live_bar", None)
        note = bar.entry_mcp_note.text().strip() if bar is not None else ""
        try:
            from atmos_studio.core.spatial import write_bridge_control

            src = self._current_source_path() if hasattr(self, "_current_source_path") else None
            write_bridge_control(
                paused=self._mcp_paused,
                stop_requested=True,
                note=note,
                selected_atoms=self._mcp_selected_indices(),
                source_path=src,
            )
        except OSError as exc:
            _LOG.warning("MCP Live stop write failed: %s", exc)
        if self._mcp_pending_approval is not None:
            self._clear_pending_mcp_approval_ui(collapse=False)
        self._flash_status("Stop signal sent to MCP agent", 2800)

    def send_mcp_note(self, text: str | None = None) -> str:
        bar = getattr(self, "mcp_live_bar", None)
        raw = (bar.entry_mcp_note.text() if bar is not None else "") if text is None else str(text)
        msg = raw.strip()
        try:
            from atmos_studio.core.spatial import read_bridge_control, write_bridge_control

            src = self._current_source_path() if hasattr(self, "_current_source_path") else None
            cur_stop = bool(read_bridge_control().get("stop_requested", False))
            write_bridge_control(
                paused=self._mcp_paused,
                stop_requested=cur_stop,
                note=msg,
                selected_atoms=self._mcp_selected_indices(),
                source_path=src,
            )
        except OSError as exc:
            _LOG.warning("MCP Live note write failed: %s", exc)
            return ""
        if bar is not None and text is None:
            bar.entry_mcp_note.clear()
        n_sel = len(self._mcp_selected_indices())
        suffix = f" (+ {n_sel} @sel)" if n_sel else ""
        self._flash_status(f"Steering note sent to MCP agent{suffix}", 2400)
        return msg

    def _poll_mcp_bridge(self) -> None:
        if getattr(self, "_closing", False):
            return
        self._poll_mcp_gui_command()
        if getattr(self, "_closing", False) or getattr(self, "_mcp_force_close", False):
            return
        try:
            from atmos_studio.core.spatial import read_approval_state

            st = read_approval_state()
        except OSError as exc:
            _LOG.warning("MCP Live approval poll failed: %s", exc)
            return

        if isinstance(st, dict) and str(st.get("status") or "").lower() == "pending":
            req_id = str(st.get("req_id") or "").strip()
            if req_id and req_id != self._mcp_last_approval_req_id:
                self._mcp_pending_approval = st
                self._mcp_last_approval_req_id = req_id
                self._present_pending_mcp_approval(st)
        else:
            if self._mcp_pending_approval is not None:
                self._clear_pending_mcp_approval_ui()
            if st is None:
                self._mcp_last_approval_req_id = ""

    def _poll_mcp_gui_command(self) -> None:
        """Consume one-shot lifecycle commands (``open``, ``focus``, ``close``) written by ``atmos_gui``."""
        if getattr(self, "_closing", False):
            return
        try:
            from atmos_studio.core.spatial import clear_gui_command, read_gui_command

            cmd = read_gui_command()
        except OSError as exc:
            _LOG.warning("MCP GUI command poll failed: %s", exc)
            return
        if not isinstance(cmd, dict):
            return
        req_id = str(cmd.get("req_id") or "").strip()
        if not req_id or req_id == self._mcp_last_gui_cmd_id:
            return
        target_pid = cmd.get("target_pid")
        if target_pid is not None:
            try:
                if int(target_pid) != os.getpid():
                    return
            except (TypeError, ValueError):
                return
        try:
            ts = float(cmd.get("ts") or 0.0)
        except (TypeError, ValueError):
            ts = 0.0
        if not math.isfinite(ts) or ts <= 0.0 or (time.time() - ts) > _GUI_CMD_MAX_AGE_S:
            clear_gui_command(req_id=req_id)
            return
        self._mcp_last_gui_cmd_id = req_id
        clear_gui_command(req_id=req_id)
        self._handle_mcp_gui_command(cmd)

    def _safe_write_gui_ack(
        self,
        req_id: str,
        *,
        status: str,
        message: str = "",
        active_path: str | Path | None = None,
        dirty_documents: Any = (),
    ) -> None:
        try:
            from atmos_studio.core.spatial import write_gui_command_ack

            write_gui_command_ack(
                req_id,
                status=status,
                pid=os.getpid(),
                message=message,
                active_path=active_path,
                dirty_documents=dirty_documents,
            )
        except (OSError, ValueError) as exc:
            _LOG.warning("MCP GUI command ack write failed: %s", exc)

    def _raise_gui_window(self) -> None:
        try:
            if hasattr(self, "isMinimized") and self.isMinimized():
                self.showNormal()
            else:
                self.show()
            self.raise_()
            self.activateWindow()
        except (RuntimeError, AttributeError):
            pass

    def _handle_mcp_gui_command(self, cmd: dict[str, Any]) -> None:
        from atmos_studio.core.config import extract_input_path
        from atmos_studio.core.project import is_project_path

        req_id = str(cmd.get("req_id") or "")
        action = str(cmd.get("action") or "").strip().lower()
        force = bool(cmd.get("force", False))
        _open_docs, dirty_docs = self._mcp_document_status()
        cur_src = self._current_source_path() if hasattr(self, "_current_source_path") else None

        if action == "close":
            if getattr(self, "_exporting_animation", False) and not force:
                self._safe_write_gui_ack(
                    req_id,
                    status="refused_busy",
                    message="Animation export is in progress; pass force=true to cancel and close.",
                    active_path=cur_src,
                    dirty_documents=dirty_docs,
                )
                return
            if dirty_docs and not force:
                self._safe_write_gui_ack(
                    req_id,
                    status="refused_unsaved",
                    message=f"Unsaved edits in {', '.join(dirty_docs)}; save first or pass force=true.",
                    active_path=cur_src,
                    dirty_documents=dirty_docs,
                )
                self._flash_status("MCP close declined: unsaved edits present", 3200)
                return
            self._safe_write_gui_ack(
                req_id,
                status="closing",
                message="Closing ATMOS Studio.",
                active_path=cur_src,
                dirty_documents=dirty_docs,
            )
            self._mcp_force_close = True
            QTimer.singleShot(0, self, self.close)
            return

        if action not in ("open", "focus"):
            self._safe_write_gui_ack(
                req_id,
                status="error",
                message=f"Unknown GUI command action: {action!r}",
                active_path=cur_src,
                dirty_documents=dirty_docs,
            )
            return

        self._raise_gui_window()
        raw_path = str(cmd.get("path") or "").strip()
        style_ov = str(cmd.get("style") or "").strip() or None
        view_ov = str(cmd.get("view") or "").strip() or None

        if not raw_path:
            if (style_ov or view_ov) and getattr(self, "_exporting_animation", False):
                self._safe_write_gui_ack(
                    req_id,
                    status="refused_busy",
                    message="Animation export is in progress.",
                    active_path=cur_src,
                    dirty_documents=dirty_docs,
                )
                return
            if (style_ov or view_ov) and getattr(self, "_structure_cache", None) is None:
                self._safe_write_gui_ack(
                    req_id,
                    status="error",
                    message="Open a structure first before applying style or view overrides.",
                    active_path=cur_src,
                    dirty_documents=dirty_docs,
                )
                return
            if style_ov or view_ov:
                try:
                    if style_ov and hasattr(self, "_select_style_value"):
                        self._select_style_value(style_ov)
                        self._explicit_style_active = True
                        raw_st = self._resolve_raw_style_dict()
                        syms = self._structure_cache.get("symbols", []) if self._structure_cache else []
                        sl = self._structure_cache.get("site_labels") if self._structure_cache else None
                        self._apply_loaded_style_state(raw_st, syms=syms, site_labels=sl, is_explicit_style=True)
                    if view_ov and hasattr(self, "_apply_loaded_view_state"):
                        self._view_file_value = view_ov
                        self._use_interactive_cam = False
                        self._apply_loaded_view_state(view_ov)
                    if hasattr(self, "_rebuild_viewport"):
                        self._rebuild_viewport(reset_camera=not getattr(self, "_use_interactive_cam", False), trigger_preview=True)
                except (OSError, ValueError, RuntimeError) as exc:
                    self._safe_write_gui_ack(
                        req_id,
                        status="error",
                        message=f"Failed to apply style/view override: {exc}",
                        active_path=cur_src,
                        dirty_documents=dirty_docs,
                    )
                    return
            self._refresh_mcp_heartbeat()
            self._safe_write_gui_ack(
                req_id,
                status="ok",
                active_path=cur_src,
                dirty_documents=dirty_docs,
            )
            return

        try:
            target_p = Path(raw_path).expanduser().resolve()
            exists = target_p.is_file()
        except (OSError, ValueError) as exc:
            self._safe_write_gui_ack(
                req_id,
                status="error",
                message=f"Invalid path {raw_path!r}: {exc}",
                active_path=cur_src,
                dirty_documents=dirty_docs,
            )
            return
        if not exists:
            self._safe_write_gui_ack(
                req_id,
                status="error",
                message=f"File not found: {target_p}",
                active_path=cur_src,
                dirty_documents=dirty_docs,
            )
            return

        if getattr(self, "_exporting_animation", False):
            self._safe_write_gui_ack(
                req_id,
                status="refused_busy",
                message="Animation export is in progress.",
                active_path=cur_src,
                dirty_documents=dirty_docs,
            )
            return

        norm_target = os.path.normcase(str(target_p))
        is_proj = is_project_path(target_p)

        def _open_in_current() -> bool:
            if is_proj and hasattr(self, "open_project_path"):
                return bool(self.open_project_path(target_p))
            res = self.open_path(str(target_p), style_override=style_ov, view_override=view_ov)
            return res is not False

        opened_ok = True
        if getattr(self, "_structure_cache", None) is None:
            opened_ok = _open_in_current()
        else:
            matched_idx: int | None = None
            sessions = getattr(self, "_doc_sessions", None) or []
            active_idx = int(getattr(self, "_active_doc", 0))
            for k, sess in enumerate(sessions):
                raw_s = (
                    extract_input_path(self.entry_input.text())
                    if k == active_idx and hasattr(self, "entry_input")
                    else extract_input_path(getattr(sess, "source_text", ""))
                )
                cand_paths = [raw_s, getattr(sess, "project_path", None)]
                if k == active_idx:
                    cand_paths.append(getattr(self, "_project_path", None))
                for cp in cand_paths:
                    if not cp:
                        continue
                    try:
                        resolved_cp = os.path.normcase(str(Path(str(cp)).expanduser().resolve()))
                    except (OSError, ValueError):
                        continue
                    if resolved_cp == norm_target:
                        matched_idx = k
                        break
                if matched_idx is not None:
                    break
            if matched_idx is not None:
                if matched_idx != active_idx and hasattr(self, "switch_document"):
                    if not self.switch_document(matched_idx):
                        self._safe_write_gui_ack(
                            req_id,
                            status="refused_busy",
                            message="Could not switch to the requested document tab.",
                            active_path=cur_src,
                            dirty_documents=dirty_docs,
                        )
                        return
                wants_reload = (action == "open") or bool(style_ov) or bool(view_ov)
                if wants_reload:
                    active_doc = getattr(self, "doc", None)
                    if active_doc is not None and bool(getattr(active_doc, "dirty", False)) and not force:
                        self._safe_write_gui_ack(
                            req_id,
                            status="refused_unsaved",
                            message="Tab has unsaved edits; pass force=true to reload or apply overrides.",
                            active_path=cur_src,
                            dirty_documents=dirty_docs,
                        )
                        return
                    opened_ok = _open_in_current()
            elif hasattr(self, "open_in_new_tab") and self.open_in_new_tab(
                target_p, style_override=style_ov, view_override=view_ov
            ):
                opened_ok = True
            else:
                active_doc = getattr(self, "doc", None)
                if active_doc is not None and bool(getattr(active_doc, "dirty", False)) and not force:
                    self._safe_write_gui_ack(
                        req_id,
                        status="refused_unsaved",
                        message="All tabs are full and the active tab has unsaved edits; pass force=true to replace.",
                        active_path=cur_src,
                        dirty_documents=dirty_docs,
                    )
                    return
                opened_ok = _open_in_current()

        self._refresh_mcp_heartbeat()
        _, dirty_after = self._mcp_document_status()
        new_src = self._current_source_path() if hasattr(self, "_current_source_path") else str(target_p)
        self._safe_write_gui_ack(
            req_id,
            status="ok" if opened_ok else "error",
            message="" if opened_ok else f"Failed to open {target_p.name}",
            active_path=new_src or str(target_p),
            dirty_documents=dirty_after,
        )

    def _present_pending_mcp_approval(self, req: dict[str, Any]) -> None:
        summary = str(req.get("summary") or "Proposed MCP structure edit")
        bar = getattr(self, "mcp_live_bar", None)
        if bar is not None:
            bar.set_pending_approval(summary)
        self.set_mcp_live_bar_visible(True, user_action=False)
        after_raw = str(req.get("after_path") or "").strip()
        after_p = Path(after_raw) if after_raw else None
        if (
            after_p is not None
            and after_p.is_file()
            and getattr(self, "_vp_scene", None) is not None
            and hasattr(self, "canvas_stack")
            and self.canvas_stack.currentWidget() is self.viewport
            and hasattr(self, "_build_compare_scene")
            and hasattr(self, "open_compare_scene")
        ):
            try:
                from atmos_studio.convert import read_structure_frames

                frames = read_structure_frames(after_p)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                _LOG.warning("Could not read MCP proposal structure %s: %s", after_p, exc)
                frames = []
            if frames and frames[0].get("symbols"):
                scene = self._build_compare_scene(frames[0])
                self.open_compare_scene(
                    scene,
                    title="MCP Proposed Edit",
                    detail=summary,
                    mode="mcp",
                    show_apply=False,
                    show_open_tab=False,
                )
        self._flash_status(f"MCP edit awaiting approval: {summary}", 4000)

    def _clear_pending_mcp_approval_ui(self, *, collapse: bool = True) -> None:
        self._mcp_pending_approval = None
        bar = getattr(self, "mcp_live_bar", None)
        if bar is not None:
            bar.set_pending_approval(None)
        if getattr(self, "_compare_active", False) and getattr(self, "_compare_mode", "") == "mcp":
            self.close_compare()
        if collapse and not self._mcp_bar_user_pinned and not self._mcp_paused:
            self.set_mcp_live_bar_visible(False, user_action=False)
        else:
            self._sync_mcp_toggle_btn()

    def _resolve_pending_mcp_edit(self, *, approved: bool) -> bool:
        req = self._mcp_pending_approval
        if req is None:
            return False
        req_id = str(req.get("req_id") or "").strip()
        if not req_id:
            return False
        bar = getattr(self, "mcp_live_bar", None)
        note = bar.entry_mcp_note.text().strip() if bar is not None else ""
        try:
            from atmos_studio.core.spatial import resolve_approval_request

            written = resolve_approval_request(
                req_id,
                approved=approved,
                note=note,
                selected_atoms=self._mcp_selected_indices(),
            )
        except OSError as exc:
            _LOG.warning("Failed to write MCP approval response: %s", exc)
            self._flash_status(f"Failed to write MCP approval: {exc}", 3200)
            return False
        if written is None:
            self._clear_pending_mcp_approval_ui()
            self._flash_status("Approval request expired or superseded", 2800)
            return False
        if bar is not None and note:
            bar.entry_mcp_note.clear()
        self._clear_pending_mcp_approval_ui()
        self._flash_status("Approved MCP edit" if approved else "Rejected MCP edit", 2600)
        return True

    def approve_pending_mcp_edit(self) -> bool:
        return self._resolve_pending_mcp_edit(approved=True)

    def reject_pending_mcp_edit(self) -> bool:
        return self._resolve_pending_mcp_edit(approved=False)
