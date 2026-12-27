"""Up to three open documents in one window, shown as compact chips in the top bar.

Each tab keeps a :class:`DocumentSession`: its :class:`Document` (base/unit structure, edit journal
and edit undo stack, pipeline, probes, bond rules), its main undo history, the loaded frames and an
undo snapshot of the workspace (style, selection, camera, boundary...). Switching stashes the active
session and replays the target one through the regular display path, so the single OpenGL viewport,
data drawer, inspector and editing chrome all follow. With one document the top bar is unchanged.

Replacing or closing a document with unsaved structure edits asks Save / Discard / Cancel through
:meth:`DocumentTabsMixin._ask_unsaved_edits`, which tests replace to avoid a modal dialog.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
import sys
import threading
from typing import Any
import uuid

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton, QToolButton, QWidget

from atmos_studio.core import extract_input_path
from atmos_studio.core.document import Document
from atmos_studio.core.edit_journal import edit_ops_to_dicts
from atmos_studio.core.topology import BondRules

from .theme import PALETTE, normalize_ui_scale

MAX_OPEN_DOCS = 3
_HISTORY_DEPTH = 50
_CHIP_BG = "#16252A"
_BOUNDARY_SPINS = ("spin_rep_min_x", "spin_rep_x", "spin_rep_min_y", "spin_rep_y", "spin_rep_min_z", "spin_rep_z")
_DEFAULT_BOUNDARY = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)


def _win_attr(name: str, default: Any) -> Any:
    """Resolve *name* from ``atmos_studio.qt_gui.window`` at call time for mock.patch compatibility."""
    win_mod = sys.modules.get("atmos_studio.qt_gui.window")
    if win_mod is not None and hasattr(win_mod, name):
        return getattr(win_mod, name)
    return default


def _copy_or_keep_frames(frames: Any) -> Any:
    """Shallow-copy list frame containers; keep lazy FrameStore/sequence containers by reference."""
    if not frames:
        return []
    if isinstance(frames, list):
        return list(frames)
    return frames


@dataclass
class AgentSessionState:
    """Per-tab Studio Agent transcript, chat history, and proposal/director state."""

    session_token: str = field(default_factory=lambda: uuid.uuid4().hex)
    chat_history: list[tuple[str, str]] = field(default_factory=list)
    transcript_html: str = ""
    pending_chat_lines: list[str] = field(default_factory=list)
    ref_image_path: str = ""
    proposal_card: dict[str, Any] | None = None
    guided_queue: list[dict[str, Any]] = field(default_factory=list)
    guided_choices: list[str] = field(default_factory=list)
    guided_actions: list[dict[str, Any]] = field(default_factory=list)
    guided_needs_ai: bool = False
    director_active: bool = False
    director_round: int = 0
    director_goal: str = ""
    director_applied_total: int = 0
    director_notes: list[str] = field(default_factory=list)
    last_est_tokens: int = 0
    last_failed_prompt: str = ""
    alt_model_suggestion: str = ""
    ai_busy: bool = False
    active_seq: int = 0
    cancel_event: threading.Event | None = None


@dataclass
class DocumentSession:
    """Everything one tab needs to come back exactly as it was left."""

    doc: Document
    history: Any
    doc_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    agent_state: AgentSessionState = field(default_factory=AgentSessionState)
    title: str = ""  # custom tab title (e.g. a cleaved slab); empty = source file name
    source_text: str = ""
    type_map: str = ""
    output_text: str = ""
    project_path: Path | None = None
    project_style_ref: Any = None
    edit_base_path: str = ""
    edit_base_type_map: str = ""
    frames: Any = field(default_factory=list)
    unit_frames: Any = field(default_factory=list)
    frame_index: int = 0
    summary: str = ""
    snapshot: dict[str, Any] | None = None
    tool: str = "select"
    last_edit_summary: str = ""
    last_edit_clash: int = 0
    view_file_value: str = ""
    explicit_style: bool = False
    pending_project_path: Path | None = None
    struct_revision: int = 0
    scene_state_rev: int = 0

    def display_name(self) -> str:
        if self.title:
            return self.title
        path = extract_input_path(self.source_text)
        return Path(path).name if path else "Untitled"


class _DocTabChip(QFrame):
    clicked = Signal()
    close_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DocTabChip")
        self.setProperty("active", "false")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 2, 3, 2)
        lay.setSpacing(3)
        self.btn_title = QPushButton(self)
        self.btn_title.setObjectName("DocTabTitle")
        self.btn_title.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_title.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_title.clicked.connect(self.clicked.emit)
        self.lbl_dot = QLabel("●", self)
        self.lbl_dot.setObjectName("DocTabDot")
        self.lbl_dot.setToolTip("Unsaved structure edits")
        self.btn_close = QToolButton(self)
        self.btn_close.setObjectName("DocTabClose")
        self.btn_close.setText("×")
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.setToolTip("Close this document")
        self.btn_close.clicked.connect(self.close_clicked.emit)
        lay.addWidget(self.btn_title)
        lay.addWidget(self.lbl_dot)
        lay.addWidget(self.btn_close)
        self.full_title = ""

    @property
    def active(self) -> bool:
        return self.property("active") == "true"

    @property
    def dirty(self) -> bool:
        return not self.lbl_dot.isHidden()

    def set_state(self, title: str, *, active: bool, dirty: bool, tooltip: str, max_text_px: int) -> None:
        self.full_title = title
        fm = QFontMetrics(self.btn_title.font())
        self.btn_title.setText(fm.elidedText(title, Qt.TextElideMode.ElideMiddle, max_text_px))
        self.btn_title.setToolTip(tooltip or title)
        self.lbl_dot.setVisible(dirty)
        want = "true" if active else "false"
        if self.property("active") != want:
            self.setProperty("active", want)
            for w in (self, self.btn_title):
                w.style().unpolish(w)
                w.style().polish(w)


class DocumentTabStrip(QWidget):
    """Compact document chips (title, dirty dot, close); hidden while only one document is open."""

    tab_selected = Signal(int)
    close_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DocumentTabStrip")
        self._ui_scale = 1.0
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(4, 0, 4, 0)
        self._layout.setSpacing(4)
        self.chips: list[_DocTabChip] = []
        self._apply_style()

    def _apply_style(self) -> None:
        s = self._ui_scale
        font_px = max(10, round(11.5 * s))
        rad = max(7, round(9 * s))
        self.setStyleSheet(
            f"QFrame#DocTabChip {{ background-color: {PALETTE['card']}; border: 1px solid {PALETTE['border_subtle']}; "
            f"border-radius: {rad}px; }}"
            f"QFrame#DocTabChip:hover {{ border: 1px solid {PALETTE['border_strong']}; }}"
            f"QFrame#DocTabChip[active=\"true\"] {{ background-color: {_CHIP_BG}; border: 1px solid {PALETTE['accent_ring']}; }}"
            f"QPushButton#DocTabTitle {{ background: transparent; border: none; padding: 1px 2px; "
            f"color: {PALETTE['text_muted']}; font-size: {font_px}px; }}"
            f"QFrame#DocTabChip[active=\"true\"] QPushButton#DocTabTitle "
            f"{{ color: {PALETTE['text']}; font-weight: 600; }}"
            f"QLabel#DocTabDot {{ color: {PALETTE['accent_ring']}; font-size: {max(8, round(9 * s))}px; }}"
            f"QToolButton#DocTabClose {{ background: transparent; border: none; color: {PALETTE['text_muted']}; "
            f"font-size: {font_px}px; padding: 0 3px; }}"
            f"QToolButton#DocTabClose:hover {{ color: {PALETTE['text']}; }}"
        )

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._apply_style()

    def set_tabs(self, entries: list[tuple[str, bool, str]], active: int, *, avail_px: int | None = None) -> None:
        """``entries`` are ``(title, dirty, tooltip)`` per document; one or none hides the strip."""
        while len(self.chips) < len(entries):
            chip = _DocTabChip(self)
            k = len(self.chips)
            chip.clicked.connect(lambda k=k: self.tab_selected.emit(k))
            chip.close_clicked.connect(lambda k=k: self.close_requested.emit(k))
            self._layout.addWidget(chip)
            self.chips.append(chip)
        while len(self.chips) > len(entries):
            chip = self.chips.pop()
            self._layout.removeWidget(chip)
            chip.deleteLater()
        n = max(1, len(entries))
        base_cap = round((72 if n >= 3 else 104) * self._ui_scale)
        if avail_px is not None and n > 1:
            per_chip = max(44, (avail_px // n) - round(34 * self._ui_scale))
            max_px = max(44, min(base_cap, per_chip))
        else:
            max_px = max(44, base_cap)
        for k, (chip, (title, dirty, tip)) in enumerate(zip(self.chips, entries)):
            chip.set_state(title, active=k == active, dirty=dirty, tooltip=tip, max_text_px=max_px)
        self.setVisible(len(entries) > 1)


class DocumentTabsMixin:
    """Per-tab document sessions, the top-bar tab strip and the unsaved-edits guard."""

    confirm_unsaved_edits: bool = False  # interactive launches ask before discarding structure edits

    # -- construction --

    def _build_document_tab_strip(self, parent: QWidget) -> DocumentTabStrip:
        self._doc_sessions: list[DocumentSession] = [DocumentSession(doc=self.doc, history=self._history)]
        self._active_doc = 0
        strip = DocumentTabStrip(parent)
        strip.tab_selected.connect(self.switch_document)
        strip.close_requested.connect(self.close_document)
        strip.hide()
        self.doc_tab_strip = strip
        return strip

    # -- queries --

    @property
    def open_documents(self) -> list[DocumentSession]:
        return list(getattr(self, "_doc_sessions", []))

    @property
    def active_document_index(self) -> int:
        return int(getattr(self, "_active_doc", 0))

    def _active_session(self) -> DocumentSession | None:
        sessions = getattr(self, "_doc_sessions", None)
        if not sessions:
            return None
        return sessions[self._active_doc]

    def _document_display_name(self) -> str:
        """Title for the document pill: a custom tab title (cleaved slab) or the source file name."""
        session = self._active_session()
        if session is not None and session.title:
            return session.title
        raw = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
        return Path(raw).name if raw else "Open Structure"

    def _sync_document_tabs(self) -> None:
        strip = getattr(self, "doc_tab_strip", None)
        sessions = getattr(self, "_doc_sessions", None)
        if strip is None or not sessions:
            return
        entries: list[tuple[str, bool, str]] = []
        for k, s in enumerate(sessions):
            active = k == self._active_doc
            doc = self.doc if active else s.doc
            name = self._document_display_name() if active else s.display_name()
            if active:
                cur_in = extract_input_path(self.entry_input.text()) if hasattr(self, "entry_input") else ""
                loaded = (
                    self._structure_cache is not None
                    and bool(getattr(self, "_last_loaded_structure_path", ""))
                    and self._last_loaded_structure_path == cur_in
                )
            else:
                loaded = bool(s.frames)
            dirty = bool(doc.dirty) and loaded
            n_ops = len(doc.edit_journal)
            tip = name + (f" · {n_ops} edit{'s' if n_ops != 1 else ''}" if n_ops else "") + (" · unsaved" if dirty else "")
            entries.append((name, dirty, tip))
        win_w = max(800, int(self.width())) if hasattr(self, "width") else 1280
        avail = max(140, win_w - round(760 * float(getattr(self, "_ui_scale", 1.0))))
        strip.set_tabs(entries, self._active_doc, avail_px=avail)
        if hasattr(self, "btn_open"):
            # Tabs carry the titles; the pill stays as the document menu and gives up width
            s = min(1.08, float(getattr(self, "_ui_scale", 1.0)))
            pill_cap = 112 if len(sessions) >= 3 else (144 if len(sessions) == 2 else 270)
            self.btn_open.setMaximumWidth(round(pill_cap * s))

    # -- unsaved-edits guard --

    def _ask_unsaved_edits(self, title: str, n_ops: int, action: str) -> str:
        """Save / Discard / Cancel for unsaved structure edits; returns ``"save"``, ``"discard"`` or ``"cancel"``."""
        box = _win_attr("QMessageBox", QMessageBox)
        btn = box.question(
            self,
            "Unsaved Structure Edits",
            f"{title} has {n_ops} unsaved structure edit{'s' if n_ops != 1 else ''}.\n\n"
            f"Save the project before you {action}?",
            box.StandardButton.Save | box.StandardButton.Discard | box.StandardButton.Cancel,
            box.StandardButton.Save,
        )
        if btn == box.StandardButton.Save:
            return "save"
        if btn == box.StandardButton.Discard:
            return "discard"
        return "cancel"

    def _resolve_unsaved_edits(self, action: str) -> bool:
        """True when the active document may be replaced or closed (saved, discarded, or clean)."""
        doc = self.doc
        if not self.confirm_unsaved_edits or self._structure_cache is None or not doc.dirty:
            return True
        choice = self._ask_unsaved_edits(self._document_display_name(), len(doc.edit_journal), action)
        if choice == "save":
            return self.save_project() is not None
        return choice == "discard"

    def open_path_checked(self, path: str | Path) -> bool:
        """``open_path`` from a user action: replaces the active document only after the unsaved-edits check."""
        if getattr(self, "_exporting_animation", False):
            self._flash_status("Finish or cancel the active animation export first", 2600)
            return False
        if not self._resolve_unsaved_edits("open another file"):
            return False
        self.open_path(str(path))
        return True

    def _confirm_close_all_documents(self) -> bool:
        """Window close: resolve every tab with unsaved edits, switching to each one first."""
        if not self.confirm_unsaved_edits:
            return True
        sessions = getattr(self, "_doc_sessions", [])
        for k in range(len(sessions)):
            doc = self.doc if k == self._active_doc else sessions[k].doc
            if not doc.dirty:
                continue
            if k != self._active_doc and not self.switch_document(k):
                return False
            if not self._resolve_unsaved_edits("close ATMOS"):
                return False
        return True

    # -- stash / install --

    def _stash_active_session(self) -> None:
        session = self._active_session()
        if session is None:
            return
        session.doc = self.doc
        session.history = self._history
        session.source_text = self.entry_input.text()
        session.type_map = self.entry_type_map.text() if hasattr(self, "entry_type_map") else ""
        session.output_text = self.entry_output.text()
        session.project_path = getattr(self, "_project_path", None)
        session.project_style_ref = getattr(self, "_project_style_ref", None)
        session.edit_base_path = str(getattr(self, "_edit_base_path", "") or "")
        session.edit_base_type_map = str(getattr(self, "_edit_base_type_map", "") or "")
        # While a new tab is still loading, the viewport still shows the previous document: keep nothing
        loaded = (
            self._structure_cache is not None
            and bool(self._last_loaded_structure_path)
            and self._last_loaded_structure_path == extract_input_path(session.source_text)
        )
        session.frames = _copy_or_keep_frames(self._trajectory_frames) if loaded else []
        session.unit_frames = _copy_or_keep_frames(getattr(self, "_unit_trajectory_frames", None)) if loaded else []
        session.frame_index = int(self._trajectory_index) if loaded else 0
        session.summary = str(self._structure_summary or "") if loaded else ""
        session.snapshot = self._capture_undo_state() if loaded else None
        session.tool = self.viewport.active_tool
        session.last_edit_summary = str(getattr(self, "_last_edit_summary", ""))
        session.last_edit_clash = int(getattr(self, "_last_edit_clash", 0))
        session.view_file_value = str(getattr(self, "_view_file_value", "") or "")
        session.explicit_style = bool(getattr(self, "_explicit_style_active", False))
        session.scene_state_rev = int(getattr(self, "_scene_state_rev", 0))
        pend_proj = getattr(self, "_pending_project_restore", None)
        session.pending_project_path = None if loaded else (pend_proj.path if pend_proj is not None else None)
        self._stash_agent_state(session)

    def _stash_agent_state(self, session: DocumentSession) -> None:
        st = session.agent_state
        st.chat_history = list(getattr(self, "_ai_chat_history", []))
        box = getattr(self, "ai_chat_box", None)
        if box is not None:
            st.transcript_html = box.toHtml()
        st.ref_image_path = str(getattr(self, "_ai_ref_image_path", "") or "")
        st.proposal_card = copy.deepcopy(getattr(self, "_active_proposal_card", None))
        st.guided_queue = copy.deepcopy(getattr(self, "_guided_proposals_queue", []))
        st.guided_choices = list(getattr(self, "_guided_choices_so_far", []))
        st.guided_actions = copy.deepcopy(getattr(self, "_guided_actions_so_far", []))
        st.guided_needs_ai = bool(getattr(self, "_guided_needs_ai", False))
        st.director_active = bool(getattr(self, "_director_active", False))
        st.director_round = int(getattr(self, "_director_round", 0))
        st.director_goal = str(getattr(self, "_director_goal", "") or "")
        st.director_applied_total = int(getattr(self, "_director_applied_total", 0))
        st.director_notes = list(getattr(self, "_director_notes", []))
        st.last_est_tokens = int(getattr(self, "_ai_last_est_tokens", 0))
        st.last_failed_prompt = str(getattr(self, "_last_failed_ai_prompt", "") or "")
        st.alt_model_suggestion = str(getattr(self, "_ai_alt_model_suggestion", "") or "")
        st.ai_busy = bool(getattr(self, "_ai_busy", False))
        st.active_seq = int(getattr(self, "_ai_active_tab_seq", 0) or 0)
        st.cancel_event = getattr(self, "_ai_cancel_event", None)

    def _restore_agent_state(self, session: DocumentSession) -> None:
        st = session.agent_state
        self._ai_chat_history = list(st.chat_history)
        box = getattr(self, "ai_chat_box", None)
        if box is not None:
            if st.transcript_html:
                box.setHtml(st.transcript_html)
            elif getattr(self, "_default_ai_chat_html", ""):
                box.setHtml(self._default_ai_chat_html)
            else:
                box.clear()
            if st.pending_chat_lines:
                for ln in st.pending_chat_lines:
                    box.appendPlainText(ln)
                st.pending_chat_lines.clear()
                st.transcript_html = box.toHtml()
        self._ai_ref_image_path = st.ref_image_path
        ref_frame = getattr(self, "ai_ref_img_frame", None)
        lbl_ref = getattr(self, "lbl_ai_ref_img", None)
        if ref_frame is not None and lbl_ref is not None:
            if st.ref_image_path and Path(st.ref_image_path).is_file():
                lbl_ref.setText(f"Ref: {Path(st.ref_image_path).name}")
                lbl_ref.setToolTip(st.ref_image_path)
                ref_frame.show()
            else:
                ref_frame.hide()
        self._guided_proposals_queue = copy.deepcopy(st.guided_queue)
        self._guided_choices_so_far = list(st.guided_choices)
        self._guided_actions_so_far = copy.deepcopy(st.guided_actions)
        self._guided_needs_ai = bool(st.guided_needs_ai)
        self._director_active = bool(st.director_active)
        self._director_round = int(st.director_round)
        self._director_goal = st.director_goal
        self._director_applied_total = int(st.director_applied_total)
        self._director_notes = list(st.director_notes)
        self._ai_last_est_tokens = int(st.last_est_tokens)
        lbl_tok = getattr(self, "lbl_ai_token_budget", None)
        if lbl_tok is not None:
            lbl_tok.setVisible(st.last_est_tokens > 0)
        self._last_failed_ai_prompt = st.last_failed_prompt
        self._ai_alt_model_suggestion = st.alt_model_suggestion
        self._ai_busy = bool(st.ai_busy)
        self._ai_active_tab_seq = int(st.active_seq or 0)
        self._ai_cancel_event = st.cancel_event
        if hasattr(self, "btn_ai_send"):
            self.btn_ai_send.setEnabled(not self._ai_busy)
            self.btn_ai_send.setText(
                (f"R{self._director_round}..." if self._director_active else "...") if self._ai_busy else "Send"
            )
        if hasattr(self, "btn_ai_stop"):
            self.btn_ai_stop.setVisible(self._ai_busy)
        if st.proposal_card is not None and hasattr(self, "_show_proposal_card"):
            self._show_proposal_card(st.proposal_card, step_label="AI Proposal")
        else:
            self._active_proposal_card = None
            prop_card = getattr(self, "ai_proposal_card", None)
            if prop_card is not None:
                prop_card.hide()
            if box is not None:
                box.setMinimumHeight(165)
                box.setMaximumHeight(16777215)

    def _cancel_agent_jobs_for_session(self, session: DocumentSession) -> None:
        bindings = getattr(self, "_ai_job_bindings", None)
        if not isinstance(bindings, dict):
            return
        for info in bindings.values():
            if info.get("doc_id") == session.doc_id:
                ev = info.get("cancel_event")
                if ev is not None:
                    ev.set()

    def _leave_active_document(self) -> None:
        """Drop transient interaction state that belongs to the document being left."""
        self._discard_agent_edit_proposal(silent=True)
        self._cancel_mol_worker(silent=True, keep_probe=True)
        if hasattr(self, "_close_agent_compare"):
            self._close_agent_compare()
        self.viewport.cancel_gizmo_drag()
        self.viewport.cancel_pending_build_click()
        if self.viewport.active_tool != "select":
            self.set_active_tool("select")
        self._pending_project_restore = None
        self._pending_ai_actions_after_inspect = None
        self._pending_dev_preset_actions = None
        self._pending_scan_plot = None
        self._ai_cancel_event = None
        self._ai_busy = False
        self._ai_active_tab_seq = 0
        self._ai_user_explored_while_busy = False
        self._ai_guide_proposal_seq = 0
        self._director_before_snap = None
        self._pending_ai_user_msg = ""
        if hasattr(self, "btn_ai_send"):
            self.btn_ai_send.setEnabled(True)
            self.btn_ai_send.setText("Send")
        if hasattr(self, "btn_ai_stop"):
            self.btn_ai_stop.hide()
        self._bump_preview_seq()
        self._analysis_seq = int(getattr(self, "_analysis_seq", 0)) + 1
        self._analysis_load_gen = int(getattr(self, "_analysis_load_gen", 0)) + 1

    def _bind_session_fields(self, session: DocumentSession) -> None:
        self.doc = session.doc
        if hasattr(self, "active_layer_id"):
            self.doc.active_layer = self.active_layer_id()
        if hasattr(self, "_sync_layer_enabled_from_doc"):
            self._sync_layer_enabled_from_doc()
        drawer = getattr(self, "data_drawer", None)
        if drawer is not None and hasattr(drawer, "set_document"):
            drawer.set_document(self.doc)
        self._history = session.history
        self.entry_input.setText(session.source_text)
        if hasattr(self, "entry_type_map"):
            self.entry_type_map.setText(session.type_map)
        self.entry_output.setText(session.output_text)
        self._project_path = session.project_path
        self._project_style_ref = session.project_style_ref
        self._edit_base_path = session.edit_base_path
        self._edit_base_type_map = session.edit_base_type_map
        self._last_edit_summary = session.last_edit_summary
        self._last_edit_clash = session.last_edit_clash
        self._view_file_value = session.view_file_value
        self._explicit_style_active = session.explicit_style
        self._scene_state_rev = int(getattr(session, "scene_state_rev", 0))
        self._restore_agent_state(session)

    def _set_boundary_ui(self, bounds: Any, wrap: bool, unwrap: bool) -> None:
        for name, value in zip(_BOUNDARY_SPINS, bounds):
            spin = getattr(self, name, None)
            if spin is not None:
                spin.blockSignals(True)
                spin.setValue(float(value))
                spin.blockSignals(False)
        self._set_pbc_mode_ui("unwrap" if unwrap else ("wrap" if wrap else "raw"), trigger_inspect=False)

    def _install_session(self, index: int) -> None:
        """Make ``_doc_sessions[index]`` the active document and redisplay it (no stash)."""
        session = self._doc_sessions[index]
        self._active_doc = index
        self._bind_session_fields(session)
        self._inspect_seq += 1  # drop any inspect still running for the document that was left
        snap = session.snapshot
        if not session.frames or snap is None:
            # Never finished loading: read it again (re-opening the project when a .atmos.json was interrupted)
            self._last_loaded_structure_path = ""
            self._reset_display_on_next_inspect = True
            self._edit_source_fresh = session.doc.base_unit_structure is None
            if session.pending_project_path is not None and hasattr(self, "open_project_path"):
                pend = session.pending_project_path
                session.pending_project_path = None
                self.open_project_path(pend)
            else:
                self._schedule_inspect()
            self._sync_editing_state()
            return
        bounds = snap.get("boundary_bounds") or _DEFAULT_BOUNDARY
        self._set_boundary_ui(bounds, bool(snap.get("wrap_pbc", True)), bool(snap.get("unwrap_pbc", False)))
        self._colorbar_pos = None
        # A fresh (non in-place) display of another document; the snapshot then restores its workspace
        saved_orphans = list(session.doc.orphaned_probes)
        self._pending_style_path = None
        self._pending_view_path = None
        self._last_loaded_structure_path = ""
        self._reset_display_on_next_inspect = False
        self._skip_history_clear_on_next_inspect = True
        path = extract_input_path(session.source_text)
        self._edit_refresh_suppress_preview = True
        self._restoring_tab_session = True
        self._unit_trajectory_frames = (
            _copy_or_keep_frames(session.unit_frames)
            if session.unit_frames
            else _copy_or_keep_frames(session.frames)
        )
        try:
            self._on_inspect_done(self._inspect_seq, path, session.summary, session.frames, "")
            if len(session.frames) > 1 and session.frame_index != self._trajectory_index:
                self.slider_frame.setValue(session.frame_index)
        finally:
            self._restoring_tab_session = False
            self._edit_refresh_suppress_preview = False
        self._apply_undo_state(snap)  # style, selection, probes, annotations, camera...
        if saved_orphans:
            session.doc.orphaned_probes = saved_orphans
            session.doc._reconcile_probes()
        self._sync_bond_rules_ui()
        if hasattr(self, "_sync_layer_enabled_from_doc"):
            self._sync_layer_enabled_from_doc()
        self._refresh_pipeline_panel()
        if session.tool != "select":
            self.set_active_tool(session.tool)
        self._update_document_pill()
        self._sync_editing_state()
        if hasattr(self, "_sync_document"):
            self._sync_document()

    # -- switching / opening / closing --

    def switch_document(self, index: int) -> bool:
        """Show the document of tab ``index``; the one left keeps its full workspace."""
        if getattr(self, "_exporting_animation", False):
            return False
        sessions = getattr(self, "_doc_sessions", [])
        if not 0 <= index < len(sessions) or index == self._active_doc:
            return False
        self.viewport.cancel_gizmo_drag()
        self.viewport.cancel_pending_build_click()
        self._stash_active_session()
        self._leave_active_document()
        self._install_session(index)
        if hasattr(self, "_on_compare_document_switched"):
            self._on_compare_document_switched()
        return True

    def _new_session_slot(self) -> DocumentSession | None:
        """Stash the active document and make a fresh, empty session active (``None`` at the cap)."""
        if getattr(self, "_exporting_animation", False):
            self._flash_status("Finish or cancel the active animation export first", 2600)
            return None
        if len(self._doc_sessions) >= MAX_OPEN_DOCS:
            self._flash_status(f"Up to {MAX_OPEN_DOCS} documents can be open; close one first", 3600)
            return None
        self.viewport.cancel_gizmo_drag()
        self.viewport.cancel_pending_build_click()
        self._stash_active_session()
        self._leave_active_document()
        session = DocumentSession(doc=Document(), history=type(self._history)(max_depth=_HISTORY_DEPTH))
        self._doc_sessions.append(session)
        self._active_doc = len(self._doc_sessions) - 1
        self.doc = session.doc
        if hasattr(self, "active_layer_id"):
            self.doc.active_layer = self.active_layer_id()
        if hasattr(self, "_sync_layer_enabled_from_doc"):
            self._sync_layer_enabled_from_doc()
        drawer = getattr(self, "data_drawer", None)
        if drawer is not None and hasattr(drawer, "set_document"):
            drawer.set_document(self.doc)
        self._history = session.history
        self.entry_input.setText("")
        if hasattr(self, "entry_type_map"):
            self.entry_type_map.setText("")
        self._edit_base_path = ""
        self._edit_base_type_map = ""
        self._view_file_value = ""
        self._explicit_style_active = False
        self._color_by_cn_cache = None
        self._color_by_range_cache = None
        self._project_path = None
        self._project_style_ref = None
        self._last_edit_summary = ""
        self._last_edit_clash = 0
        # Crystallography workspace (planes, Wyckoff label overlay) belongs to the stashed tab
        self._lattice_planes = []
        self._site_label_overrides = {}
        self._symmetry_cache = {}
        self._set_boundary_ui(_DEFAULT_BOUNDARY, True, False)
        self._colorbar_pos = None
        self._sync_bond_rules_ui()
        if hasattr(self, "_sync_layer_enabled_from_doc"):
            self._sync_layer_enabled_from_doc()
        self._refresh_pipeline_panel()
        self._restore_agent_state(session)
        return session

    def open_path_in_new_tab(self, path: str | Path) -> bool:
        """Alias for :meth:`open_in_new_tab`."""
        return self.open_in_new_tab(path)

    def open_in_new_tab(self, path: str | Path) -> bool:
        """Open ``path`` as another document (the current one stays open in its tab)."""
        from atmos_studio.core.project import is_project_path

        if getattr(self, "_exporting_animation", False):
            self._flash_status("Finish or cancel the active animation export first", 2600)
            return False
        if self._structure_cache is None:
            if is_project_path(path) and hasattr(self, "open_project_path"):
                return bool(self.open_project_path(path))
            self.open_path(str(path))
            return True
        if self._new_session_slot() is None:
            return False
        self.entry_output.setText("")
        self._last_loaded_structure_path = ""
        if is_project_path(path) and hasattr(self, "open_project_path"):
            ok = bool(self.open_project_path(path))
            if not ok:
                self._on_document_load_failed()
                return False
            self._sync_document_tabs()
            return True
        self.open_path(str(path))
        self._reset_display_on_next_inspect = True
        self._sync_document_tabs()
        return True

    def _browse_input_new_tab(self) -> None:
        if len(self._doc_sessions) >= MAX_OPEN_DOCS and self._structure_cache is not None:
            self._flash_status(f"Up to {MAX_OPEN_DOCS} documents can be open; close one first", 3600)
            return
        path, _ = _win_attr("QFileDialog", QFileDialog).getOpenFileName(
            self,
            "Open Structure in New Tab",
            "",
            "Structure files (*.cif *.vasp *.xyz *.extxyz *.data *.lmp *.json *.cube *.cub POSCAR CONTCAR CHGCAR* AECCAR* LOCPOT* ELFCAR*);;"
            "ATMOS projects (*.atmos.json);;All files (*.*)",
        )
        if path:
            self.open_in_new_tab(path)

    def _on_document_load_failed(self) -> None:
        """A tab opened with :meth:`open_in_new_tab` could not be read: drop it, back to the previous one."""
        sessions = getattr(self, "_doc_sessions", [])
        if len(sessions) < 2 or self._last_loaded_structure_path or self.doc.base_unit_structure is not None:
            return
        failed = self._active_doc
        del sessions[failed]
        self._install_session(max(0, failed - 1))

    def cleave_to_new_tab(self, params: dict[str, Any]) -> bool:
        """Cleave the current structure into a slab opened as a new tab; the bulk tab is untouched."""
        reason = self._edit_block_reason()
        if reason:
            self._flash_status(reason, 3200)
            return False
        if len(self._doc_sessions) >= MAX_OPEN_DOCS:
            self._flash_status(f"Up to {MAX_OPEN_DOCS} documents can be open; close one to cleave into a new tab", 4200)
            return False
        bulk = self.doc
        slab = Document()
        slab.n_frames = 1
        slab.disabled_layers = set(bulk.disabled_layers)
        slab.active_layer = self.active_layer_id() if hasattr(self, "active_layer_id") else bulk.active_layer
        slab.set_bond_rules(BondRules.from_dict(bulk.bond_rules.to_dict()))
        try:
            # The slab keeps the bulk's history: L0 + bulk edits + cleave reproduces it from the source file
            slab.set_base_unit_structure(
                bulk.base_unit_structure, edit_journal=edit_ops_to_dicts(bulk.edit_journal), strict=False
            )
            result = slab.apply_edit("cleave_surface", params)
        except ValueError as exc:
            self._flash_status(f"Cleave failed: {exc}", 4600)
            return False
        slab.mark_unsaved()
        source_text = self.entry_input.text()
        type_map = self.entry_type_map.text() if hasattr(self, "entry_type_map") else ""
        base_path, base_type_map = self._edit_base_path, self._edit_base_type_map
        stem_src = extract_input_path(source_text)
        stem = Path(stem_src).stem if stem_src else "structure"
        hkl = "".join(str(v) if v >= 0 else f"-{-v}" for v in result.op.params["hkl"])
        session = self._new_session_slot()
        if session is None:
            return False
        session.doc = slab
        session.title = f"{stem} ({hkl}) slab"
        self.doc = slab
        if hasattr(self, "_sync_layer_enabled_from_doc"):
            self._sync_layer_enabled_from_doc()
        drawer = getattr(self, "data_drawer", None)
        if drawer is not None and hasattr(drawer, "set_document"):
            drawer.set_document(self.doc)
        self._sync_bond_rules_ui()
        self.entry_input.setText(source_text)
        if hasattr(self, "entry_type_map"):
            self.entry_type_map.setText(type_map)
        self.entry_output.setText(str(Path(stem_src).with_name(f"{stem}_{hkl}_slab.png")) if stem_src else "")
        self._edit_base_path, self._edit_base_type_map = base_path, base_type_map
        self._note_edit(result.diagnostics, result.op)
        self._reset_display_on_next_inspect = True
        self._refresh_after_edit()
        self._update_document_pill()
        self._flash_status(f"Cleaved into a new tab · {self._last_edit_summary}", 4200)
        return True

    def close_document(self, index: int | None = None) -> bool:
        """Close tab ``index`` (default: active), asking first when it has unsaved edits."""
        if getattr(self, "_exporting_animation", False):
            return False
        sessions = getattr(self, "_doc_sessions", [])
        idx = self._active_doc if index is None else int(index)
        if not 0 <= idx < len(sessions):
            return False
        doc = self.doc if idx == self._active_doc else sessions[idx].doc
        if self.confirm_unsaved_edits and doc.dirty and idx != self._active_doc:
            self.switch_document(idx)  # saving needs the document on screen
        if idx == self._active_doc and not self._resolve_unsaved_edits("close it"):
            return False
        if idx != self._active_doc:
            self._cancel_agent_jobs_for_session(sessions[idx])
            del sessions[idx]
            if idx < self._active_doc:
                self._active_doc -= 1
            self._sync_document_tabs()
            if hasattr(self, "_on_compare_document_switched"):
                self._on_compare_document_switched(active_changed=False)
            return True
        self._cancel_agent_jobs_for_session(sessions[idx])
        self._leave_active_document()
        if len(sessions) == 1:
            self._show_welcome_after_close()
            return True
        del sessions[idx]
        self._install_session(min(idx, len(sessions) - 1))
        if hasattr(self, "_on_compare_document_switched"):
            self._on_compare_document_switched()
        return True

    def _show_welcome_after_close(self) -> None:
        """The last document was closed: empty workspace on the Welcome screen."""
        if hasattr(self, "close_compare"):
            self.close_compare()  # the Welcome screen never keeps a stale right pane
        self._inspect_seq += 1
        self.viewport.clear_blender_preview()
        self.doc = Document()
        if hasattr(self, "active_layer_id"):
            self.doc.active_layer = self.active_layer_id()
        if hasattr(self, "_sync_layer_enabled_from_doc"):
            self._sync_layer_enabled_from_doc()
        drawer = getattr(self, "data_drawer", None)
        if drawer is not None and hasattr(drawer, "set_document"):
            drawer.set_document(self.doc)
        self._history = type(self._history)(max_depth=_HISTORY_DEPTH)
        self._doc_sessions[:] = [DocumentSession(doc=self.doc, history=self._history)]
        self._active_doc = 0
        self._restore_agent_state(self._doc_sessions[0])
        self._structure_cache = None
        self._base_structure_cache = None
        self._trajectory_frames = []
        self._trajectory_index = 0
        self._structure_summary = ""
        self._vp_scene = None
        self._selected_atoms.clear()
        self._selection_order.clear()
        self._last_loaded_structure_path = ""
        self._edit_base_path = ""
        self._edit_base_type_map = ""
        self._project_path = None
        self._project_style_ref = None
        self._last_edit_summary = ""
        self._last_edit_clash = 0
        self._view_file_value = ""
        self._explicit_style_active = False
        self._color_by_cn_cache = None
        self._color_by_range_cache = None
        self._lattice_planes = []
        self._site_label_overrides = {}
        self._site_label_overlay_active = False
        self._symmetry_cache = {}
        self._volumetric_grid = None
        self._iso_file_path = ""
        self._preextracted_isosurfaces = []
        self._iso_style_extra = {}
        if hasattr(self, "_volumetric_grid_cache") and isinstance(self._volumetric_grid_cache, dict):
            self._volumetric_grid_cache.clear()
        self._polyhedra_cache = {}
        self._volumetric_view_state = None
        self._volumetric_slice = None
        self._planar_profile = None
        self._work_function = None
        self._grid_arithmetic_result = None
        if hasattr(self, "volumetric_panel") and self.volumetric_panel is not None:
            self.volumetric_panel.set_arithmetic_result("")
        if hasattr(self, "_apply_isosurfaces_style_dict"):
            self._apply_isosurfaces_style_dict(None, partial=False)
        self.entry_input.setText("")
        if hasattr(self, "entry_type_map"):
            self.entry_type_map.setText("")
        self.entry_output.setText("")
        self._set_boundary_ui(_DEFAULT_BOUNDARY, True, False)
        self._sync_bond_rules_ui()
        if hasattr(self, "_sync_layer_enabled_from_doc"):
            self._sync_layer_enabled_from_doc()
        self._refresh_pipeline_panel()
        if hasattr(self, "_sync_crystallography_panels"):
            self._sync_crystallography_panels()
        self.traj_bar.hide()
        self.canvas_stack.setCurrentWidget(self.welcome_widget)
        self.btn_open.set_document_info("Open Structure", "")
        self._sync_loaded_document_state()
        self._sync_bottom_pills()
        self._sync_editing_state()
