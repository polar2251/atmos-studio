"""Studio Agent L1 safety gate: agent structure edits are staged, previewed and only applied on Accept.

The agent's ``edit_structure`` actions are evaluated on a copy (:func:`propose_edits`), summarised as
a one-line scientific diff and drawn as a ghost over the viewport with an Accept / Reject bar.
Accept (button or Enter) replays the recorded ops through ``Document.apply_edit`` and refreshes once,
so the whole proposal is a single Ctrl+Z step. Reject (button or Esc) drops the proposal; the
document is never touched. A proposal is bound to the document state it was computed on and is
discarded when that state changes (another edit, undo, reload, tab switch).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QWidget

from atmos_studio.core.edit_proposal import EditProposal, ghost_geometry, propose_edits

from .theme import PALETTE, normalize_ui_scale

_BAR_BG = "#121D21"
_FALLBACK_RADIUS_A = 0.5
# Who staged the proposal: the Studio Agent, or a Molecular Builder preview (Cap H). Same gate, own wording.
_ORIGIN_TAGS = {"agent": "AGENT EDIT", "builder": "BUILDER PREVIEW"}
_ORIGIN_NOUNS = {"agent": "agent edit", "builder": "builder edit"}


class AgentEditReviewBar(QFrame):
    """Floating ``AGENT EDIT`` / ``BUILDER PREVIEW · <diff> · [Reject] [Accept]`` bar over the viewport."""

    accept_clicked = Signal()
    reject_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AgentEditBar")
        self._ui_scale = 1.0
        self._summary = ""
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 5, 6, 5)
        lay.setSpacing(8)
        self.lbl_tag = QLabel("AGENT EDIT", self)
        self.lbl_tag.setObjectName("AgentEditTag")
        self.lbl_summary = QLabel(self)
        self.lbl_summary.setObjectName("AgentEditSummary")
        self.lbl_summary.setTextFormat(Qt.TextFormat.PlainText)
        self.btn_reject = QPushButton("Reject", self)
        self.btn_reject.setObjectName("AgentEditReject")
        self.btn_reject.setToolTip("Discard the proposal; the structure stays as it is (Esc)")
        self.btn_accept = QPushButton("Accept", self)
        self.btn_accept.setObjectName("AgentEditAccept")
        self.btn_accept.setToolTip("Apply the proposal as one undoable edit (Enter)")
        for btn in (self.btn_reject, self.btn_accept):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_reject.clicked.connect(self.reject_clicked.emit)
        self.btn_accept.clicked.connect(self.accept_clicked.emit)
        lay.addWidget(self.lbl_tag)
        lay.addWidget(self.lbl_summary, 1)
        lay.addWidget(self.btn_reject)
        lay.addWidget(self.btn_accept)
        self._apply_style()
        self.hide()

    @property
    def summary(self) -> str:
        return self._summary

    def _apply_style(self) -> None:
        s = self._ui_scale
        fs = max(10, round(12 * s))
        rad = max(8, round(10 * s))
        self.setStyleSheet(
            f"QFrame#AgentEditBar {{ background-color: {_BAR_BG}; border: 1px solid {PALETTE['accent_ring']}; border-radius: {rad}px; }}"
            f"QLabel#AgentEditTag {{ color: {PALETTE['accent_text']}; font-size: {max(9, round(10 * s))}px; font-weight: 700; "
            f"letter-spacing: 1px; background: transparent; border: none; }}"
            f"QLabel#AgentEditSummary {{ color: {PALETTE['text']}; font-size: {fs}px; background: transparent; border: none; }}"
            f"QLabel#AgentEditSummary[warn=\"true\"] {{ color: {PALETTE['danger']}; }}"
            f"QPushButton#AgentEditReject {{ background-color: {PALETTE['card']}; color: {PALETTE['text_muted']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: {max(6, round(7 * s))}px; "
            f"padding: 3px 10px; font-size: {fs}px; }}"
            f"QPushButton#AgentEditReject:hover {{ color: {PALETTE['text']}; border: 1px solid {PALETTE['border_strong']}; }}"
            f"QPushButton#AgentEditAccept {{ background-color: {PALETTE['accent']}; color: #F4F9F9; "
            f"border: 1px solid {PALETTE['accent']}; border-radius: {max(6, round(7 * s))}px; "
            f"padding: 3px 12px; font-size: {fs}px; font-weight: 600; }}"
            f"QPushButton#AgentEditAccept:hover {{ border: 1px solid {PALETTE['accent_ring']}; }}"
        )

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._apply_style()

    def set_proposal(self, summary: str, *, n_ops: int, clash: int, truncated: int = 0) -> None:
        self._summary = summary
        tip = summary
        if n_ops > 1:
            tip += f"\n{n_ops} edits, applied together as one undo step"
        if truncated:
            tip += f"\nPreview shows part of the change ({truncated} markers not drawn)"
        self.lbl_summary.setToolTip(tip)
        want = "true" if clash > 0 else "false"
        if self.lbl_summary.property("warn") != want:
            self.lbl_summary.setProperty("warn", want)
            self.lbl_summary.style().unpolish(self.lbl_summary)
            self.lbl_summary.style().polish(self.lbl_summary)
        self.lbl_summary.setText(summary)

    def fit_to(self, max_width: int) -> None:
        """Elide the diff so the bar never exceeds ``max_width``."""
        lay = self.layout()
        m = lay.contentsMargins()
        fixed = (
            self.lbl_tag.sizeHint().width()
            + self.btn_reject.sizeHint().width()
            + self.btn_accept.sizeHint().width()
            + 3 * lay.spacing()
            + m.left()
            + m.right()
        )
        room = max(40, max_width - fixed)
        fm = QFontMetrics(self.lbl_summary.font())
        text = fm.elidedText(self._summary, Qt.TextElideMode.ElideRight, room)
        self.lbl_summary.setText(text)
        self.lbl_summary.setFixedWidth(min(room, fm.horizontalAdvance(text) + 4))
        self.adjustSize()


class AgentEditGateMixin:
    """Stage, preview, accept or reject structure edits proposed by the Studio Agent or Molecular Builder."""

    _agent_edit_proposal: EditProposal | None = None
    _agent_edit_signature: tuple[Any, ...] | None = None
    _agent_edit_origin: str = "agent"
    agent_edit_bar: AgentEditReviewBar | None = None

    # -- state --

    @property
    def has_agent_edit_proposal(self) -> bool:
        return self._agent_edit_proposal is not None

    @property
    def agent_edit_proposal(self) -> EditProposal | None:
        return self._agent_edit_proposal

    def _agent_edit_doc_signature(self) -> tuple[Any, ...]:
        doc = self.doc
        journal = doc.edit_journal
        return (id(doc), len(journal), journal[-1].id if journal else "", id(doc.unit_structure))

    def _agent_chat_note(self, text: str) -> None:
        box = getattr(self, "ai_chat_box", None)
        if box is not None:
            box.appendPlainText(text)

    def _gate_chat_note(self, text: str) -> None:
        """Chat note about the staged proposal; only Agent proposals are reported in the Agent chat."""
        if self._agent_edit_origin == "agent":
            self._agent_chat_note(text)

    @property
    def _gate_noun(self) -> str:
        return _ORIGIN_NOUNS.get(self._agent_edit_origin, "agent edit")

    # -- staging --

    def stage_agent_edit_proposal(self, ops: Sequence[dict[str, Any]], *, origin: str = "agent") -> EditProposal:
        """Evaluate ``ops`` on a copy and show the ghost preview; raises ``ValueError`` when refused.

        ``origin`` is ``"agent"`` (Studio Agent) or ``"builder"`` (Molecular Builder preview); it only
        changes the bar tag and the wording of status / chat messages.
        """
        if origin not in _ORIGIN_TAGS:
            raise ValueError(f"Unknown edit proposal origin {origin!r}")
        self._discard_agent_edit_proposal(silent=True)
        reason = self._edit_block_reason()
        if reason:
            raise ValueError(reason)
        doc = self.doc
        proposal = propose_edits(doc.unit_structure, list(ops), n_frames=int(doc.n_frames or 1), bond_rules=doc.bond_rules)
        self._agent_edit_origin = origin
        self._agent_edit_proposal = proposal
        self._agent_edit_signature = self._agent_edit_doc_signature()
        if self.viewport.active_tool != "select":
            self.set_active_tool("select")
        self._show_agent_edit_preview()
        self.viewport.setFocus(Qt.FocusReason.OtherFocusReason)  # Enter / Esc reach the review keys
        # Keep the top-center status_toast out of the way so AgentEditReviewBar stays immediately readable/clickable
        toast = getattr(self, "status_toast", None)
        if toast is not None:
            toast.hide()
        if hasattr(self, "lbl_status"):
            head = "Agent edit staged" if origin == "agent" else "Builder preview"
            self.lbl_status.setText(f"{head} · {proposal.summary} — Enter to accept, Esc to reject")
        return proposal

    def _report_agent_edit_request(self, ops: Sequence[dict[str, Any]], error: str = "", *, stale: bool = False) -> None:
        """Stage an agent reply's structure edits and say in the chat what happened."""
        if error:
            self._agent_chat_note(f"[Structure edit not staged: {error}]")
            return
        if not ops:
            return
        if stale:
            self._agent_chat_note("[Structure edit skipped: the structure changed while the Agent was running]")
            return
        try:
            proposal = self.stage_agent_edit_proposal(ops)
        except ValueError as exc:
            self._agent_chat_note(f"[Structure edit not staged: {exc}]")
            self._flash_status(f"Agent edit not staged: {exc}", 4200)
            return
        self._agent_chat_note(f"[Proposed structure edit: {proposal.summary} — Accept (Enter) or Reject (Esc)]")

    def _show_agent_edit_preview(self) -> None:
        proposal = self._agent_edit_proposal
        if proposal is None:
            return
        ghost = ghost_geometry(proposal, self._structure_cache)
        self.viewport.set_ghost_preview(ghost, self._ghost_added_radii(ghost))
        bar = self._ensure_agent_edit_bar()
        bar.lbl_tag.setText(_ORIGIN_TAGS.get(self._agent_edit_origin, "AGENT EDIT"))
        bar.set_proposal(proposal.summary, n_ops=len(proposal.ops), clash=proposal.clash_count, truncated=ghost.truncated)
        bar.show()
        self._reposition_agent_edit_bar()

    def _ghost_added_radii(self, ghost: Any) -> list[float]:
        """Radius of an added atom = displayed radius of an atom of the same element (else the median)."""
        scene = getattr(self, "_vp_scene", None)
        if scene is None or not ghost.added:
            return [_FALLBACK_RADIUS_A] * len(ghost.added)
        radii = np.asarray(scene.radii, dtype=np.float64)
        by_symbol: dict[str, float] = {}
        for sym, r in zip(scene.symbols, radii):
            by_symbol.setdefault(str(sym), float(r))
        default = float(np.median(radii)) if len(radii) else _FALLBACK_RADIUS_A
        return [by_symbol.get(sym, default) for _pos, sym in ghost.added]

    def _ensure_agent_edit_bar(self) -> AgentEditReviewBar:
        if self.agent_edit_bar is None:
            bar = AgentEditReviewBar(self.viewport)
            bar.set_ui_scale(float(getattr(self, "_ui_scale", 1.0)))
            bar.accept_clicked.connect(self.accept_agent_edit_proposal)
            bar.reject_clicked.connect(self.reject_agent_edit_proposal)
            self.agent_edit_bar = bar
            if hasattr(self, "_scalable_widgets"):
                self._scalable_widgets.append(bar)
        return self.agent_edit_bar

    def _reposition_agent_edit_bar(self) -> None:
        bar = self.agent_edit_bar
        if bar is None or bar.isHidden():
            return
        s = float(getattr(self, "_ui_scale", 1.0))
        margin = max(10, round(12 * s))
        vw = max(1, self.viewport.width())
        bar.fit_to(min(round(640 * s), vw - 2 * margin))
        x = max(margin, (vw - bar.width()) // 2)
        y = margin
        # Keep clear of the top-left EDITING chip / Tool Options pill (do not self-collide with agent_edit_bar)
        left_rects = [
            w.geometry()
            for w in (getattr(self, "editing_chip", None), getattr(self, "tool_options_pill", None))
            if w is not None and not w.isHidden()
        ]
        if left_rects:
            ex1 = max(r.right() for r in left_rects)
            ey1 = max(r.bottom() for r in left_rects)
            if x < ex1 + margin:
                y = ey1 + max(6, round(8 * s))
        bar.move(x, y)
        bar.raise_()

    # -- decisions --

    def accept_agent_edit_proposal(self, *, record_undo: bool = True) -> bool:
        """Apply the staged proposal as one undoable step; False when nothing was applied."""
        proposal = self._agent_edit_proposal
        if proposal is None:
            return False
        if self._agent_edit_doc_signature() != self._agent_edit_signature:
            self._discard_agent_edit_proposal(silent=True)
            self._flash_status("The structure changed after the proposal; it was discarded", 4200)
            self._gate_chat_note("[Structure edit discarded: the structure changed before Accept]")
            return False
        reason = self._edit_block_reason()
        if reason:
            self._flash_status(reason, 3200)
            return False
        doc = self.doc
        applied = 0
        try:
            for op in proposal.ops:
                doc.apply_edit(op.kind, dict(op.params))
                applied += 1
        except ValueError as exc:
            for _ in range(applied):
                doc.undo_edit()
            self._discard_agent_edit_proposal(silent=True)
            self._flash_status(f"{self._gate_noun.capitalize()} not applied: {exc}", 4600)
            self._gate_chat_note(f"[Structure edit not applied: {exc}]")
            return False
        self._discard_agent_edit_proposal(silent=True)
        self._last_edit_summary = proposal.summary
        self._last_edit_clash = proposal.clash_count
        self._pending_edit_selection_uids = list(proposal.added_uids) or None
        self._refresh_after_edit(record_undo=record_undo)  # one history snapshot: a single Ctrl+Z undoes every op of the proposal
        self._flash_status(f"Applied {self._gate_noun} · {proposal.summary}", 4600 if proposal.clash_count else 2800)
        self._gate_chat_note(f"[Accepted structure edit: {proposal.summary} — Ctrl+Z to undo]")
        return True

    def reject_agent_edit_proposal(self) -> bool:
        if self._agent_edit_proposal is None:
            return False
        self._discard_agent_edit_proposal(silent=True)
        self._flash_status(f"{self._gate_noun.capitalize()} rejected; the structure is unchanged", 2400)
        self._gate_chat_note("[Rejected structure edit]")
        return True

    def _discard_agent_edit_proposal(self, *, silent: bool = False) -> None:
        had = self._agent_edit_proposal is not None
        self._agent_edit_proposal = None
        self._agent_edit_signature = None
        if hasattr(self, "viewport"):
            self.viewport.clear_ghost_preview()
        if self.agent_edit_bar is not None:
            self.agent_edit_bar.hide()
        if had and not silent:
            self._flash_status(f"Staged {self._gate_noun} discarded", 2400)

    def _revalidate_agent_edit_proposal(self) -> None:
        """After the display was rebuilt: redraw the ghost, or drop it when the document moved on."""
        if self._agent_edit_proposal is None:
            return
        if self._agent_edit_doc_signature() != self._agent_edit_signature or self._edit_block_reason():
            self._discard_agent_edit_proposal(silent=True)
            self._flash_status(f"The structure changed; the staged {self._gate_noun} was discarded", 3600)
            self._gate_chat_note("[Structure edit discarded: the structure changed before Accept]")
            return
        self._show_agent_edit_preview()
