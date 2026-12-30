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
import os
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFontMetrics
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
_APPROVAL_POLL_MS = 500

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
    _mcp_heartbeat_written: bool = False

    def _init_mcp_live_state(self) -> None:
        self._mcp_paused = False
        self._mcp_pending_approval = None
        self._mcp_last_approval_req_id = ""
        self._mcp_heartbeat_written = False

        self._mcp_heartbeat_timer = QTimer(self)
        self._mcp_heartbeat_timer.setInterval(_HEARTBEAT_INTERVAL_MS)
        self._mcp_heartbeat_timer.timeout.connect(self._refresh_mcp_heartbeat)

        self._mcp_approval_timer = QTimer(self)
        self._mcp_approval_timer.setInterval(_APPROVAL_POLL_MS)
        self._mcp_approval_timer.timeout.connect(self._poll_mcp_bridge)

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

    def _refresh_mcp_heartbeat(self) -> None:
        if getattr(self, "_closing", False):
            return
        try:
            from atmos_studio.core.spatial import write_gui_heartbeat

            src = self._current_source_path() if hasattr(self, "_current_source_path") else None
            write_gui_heartbeat(pid=os.getpid(), active_path=src)
            self._mcp_heartbeat_written = True
        except OSError as exc:
            _LOG.warning("MCP Live heartbeat failed: %s", exc)

    def toggle_mcp_pause(self, paused: bool | None = None) -> bool:
        self._mcp_paused = (not self._mcp_paused) if paused is None else bool(paused)
        bar = getattr(self, "mcp_live_bar", None)
        if bar is not None:
            bar.set_paused_state(self._mcp_paused)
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
            self._clear_pending_mcp_approval_ui()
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

    def _present_pending_mcp_approval(self, req: dict[str, Any]) -> None:
        summary = str(req.get("summary") or "Proposed MCP structure edit")
        bar = getattr(self, "mcp_live_bar", None)
        if bar is not None:
            bar.set_pending_approval(summary)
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
                    show_apply=True,
                    show_open_tab=False,
                )
        self._flash_status(f"MCP edit awaiting approval: {summary}", 4000)

    def _clear_pending_mcp_approval_ui(self) -> None:
        self._mcp_pending_approval = None
        bar = getattr(self, "mcp_live_bar", None)
        if bar is not None:
            bar.set_pending_approval(None)
        if getattr(self, "_compare_active", False) and getattr(self, "_compare_mode", "") == "mcp":
            self.close_compare()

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
