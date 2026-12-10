"""Spatial-native GUI widgets and controller mixin ('Cursor for Atoms') for ATMOS Studio.

Implements five integrated viewport UX capabilities:
1. LiveWatchPill      - Live sync indicator & pause/resume toggle for ``atmos watch`` / MCP
2. GhostDiffBar       - 3D Ghost Diff staging bar (``Accept ↵`` / ``Reject Esc`` / ``Space`` peek)
3. InlineCommandBar   - In-viewport ``Ctrl+K`` bar with automatic ~30-token ``@sel`` anchor,
                        0 ms local 1-line ``patch`` execution, AI staging, and ``>`` palette bridge
4. VariantThumbnailBar- ~150 ms CPU-rendered A/B/C visual preset picker bar
5. Reverse Feedback   - ~40-token structured spatial selection emission (``~/.atmos/spatial_selection.json``
                        + clipboard ``→ Agent`` directive)
"""

from __future__ import annotations

import copy
import io
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PySide6.QtCore import QByteArray, QEvent, QObject, QTimer, Qt, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QCompleter,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.core import (
    PatchError,
    apply_patch_expressions,
    build_selection_anchor,
    build_spatial_feedback,
    build_variant_presets,
    compute_changed_atom_indices,
    extract_input_path,
    looks_like_patch_command,
    write_spatial_selection,
)
from atmos_studio.elements import normalize_atom_style_name
from atmos_studio.qt_gui.state_history import _deep_merge_dict
from atmos_studio.qt_gui.theme import normalize_ui_scale
from atmos_studio.viewport3d import ViewportScene, preset_to_quat


def _set_px_font(widget: QWidget, px: int, weight: QFont.Weight = QFont.Weight.Normal) -> None:
    f = QFont(widget.font())
    f.setPixelSize(max(9, int(px)))
    f.setWeight(weight)
    widget.setFont(f)


def _snapshot_scene_arrays(scene: Any) -> dict[str, Any] | None:
    """Lightweight copy of scene visual arrays for Ghost Diff comparison."""
    if scene is None:
        return None
    return {
        "positions": np.array(scene.positions, dtype=np.float64, copy=True),
        "radii": np.array(scene.radii, dtype=np.float64, copy=True),
        "colors": list(getattr(scene, "colors", ())),
        "atom_alphas": (
            np.array(scene.atom_alphas, dtype=np.float64, copy=True)
            if getattr(scene, "atom_alphas", None) is not None
            else None
        ),
        "light_sources": copy.deepcopy(list(getattr(scene, "light_sources", ()) or ())),
    }


class _SceneProxy:
    """Minimal attribute carrier for ``compute_changed_atom_indices``."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.positions = data["positions"]
        self.radii = data["radii"]
        self.colors = data["colors"]
        self.atom_alphas = data["atom_alphas"]
        self.light_sources = data["light_sources"]


class _GhostDiffInspectorGuard(QObject):
    """Cancel an active Ghost Diff cleanly before direct Inspector widget mutations."""

    def __init__(self, win: Any) -> None:
        super().__init__(win)
        self._win = win

    @staticmethod
    def _is_interactive_control(obj: QObject) -> bool:
        if isinstance(obj, QScrollBar):
            return False
        if isinstance(obj, QAbstractButton):
            return obj.objectName() != "CollapsibleHeader"
        if isinstance(obj, (QAbstractSlider, QAbstractSpinBox, QComboBox, QLineEdit)):
            return True
        cls_name = type(obj).__name__
        return cls_name in (
            "SegmentedControl",
            "PaletteSwatchPicker",
            "BackdropDotPicker",
            "MaterialOrbPicker",
            "KeyLightHemisphere",
            "StyledComboBox",
        )

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        win = self._win
        if not (getattr(win, "_ghost_diff_active", False) and not getattr(win, "_ghost_diff_internal_apply", False)):
            return False
        etype = event.type()
        if etype not in (QEvent.Type.MouseButtonPress, QEvent.Type.Wheel, QEvent.Type.KeyPress):
            return False
        if not self._is_interactive_control(watched):
            return False
        if etype == QEvent.Type.KeyPress:
            key = getattr(event, "key", lambda: None)()
            if key in (
                Qt.Key.Key_Escape,
                Qt.Key.Key_Return,
                Qt.Key.Key_Enter,
                Qt.Key.Key_Space,
                Qt.Key.Key_Tab,
                Qt.Key.Key_Backtab,
            ):
                return False
        vis_checked = (
            bool(watched.isChecked())
            if (etype == QEvent.Type.MouseButtonPress and isinstance(watched, QAbstractButton) and watched.isCheckable())
            else None
        )
        win._cancel_active_ghost_diff_before_external_edit("Ghost Diff cancelled — applying your edit")
        if vis_checked is not None and isinstance(watched, QAbstractButton) and watched.isCheckable():
            # Restoring before_snap already placed the checkbox into the user's intended post-click state -> consume click
            if bool(watched.isChecked()) == (not vis_checked):
                return True
        return False


_INLINE_PATCH_COMPLETIONS: tuple[str, ...] = (
    "atom_style=ball-and-stick",
    "atom_style=vdw",
    "atom_style=licorice",
    "bonds.enabled=true",
    "bonds.enabled=false",
    "bonds.mode=auto",
    "bonds.mode=table",
    "bonds.radius=0.14",
    "cell.enabled=true",
    "cell.enabled=false",
    "elements.color_palette=jmol",
    "elements.color_palette=okabe_ito",
    "elements.color_palette=tol_muted",
    "elements.radius_scale=0.80",
    "polyhedra.enabled=true",
    "polyhedra.enabled=false",
    "polyhedra.alpha=0.36",
    "render.background=#FFFFFF",
    "render.background=dark",
    "render.background=transparent",
    "render.depth_fog=true",
    "render.depth_fog=false",
    "render.samples=64",
    "view.preset=top",
    "view.preset=iso",
    "view.preset=side-oblique",
    "view.dof_enabled=true",
    "view.dof_enabled=false",
    "@sel.color=#2B8C9E",
    "@sel.color=#FFFFFF",
    "@sel.alpha=0.35",
    "@sel.glow=true",
    "@sel.glow=false",
    "@sel.style=ball-and-stick",
    "@sel.hidden=true",
)


class LiveWatchPill(QFrame):
    """Compact top-right viewport indicator shown only when ``atmos watch`` / MCP live sync is active."""

    toggled = Signal(bool)
    size_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LiveWatchPill")
        self._active = True
        self._ui_scale = 1.0

        lay = QHBoxLayout(self)
        lay.setContentsMargins(9, 4, 9, 4)
        lay.setSpacing(6)
        self._root_layout = lay

        self.btn_toggle = QPushButton("● Live Sync", self)
        self.btn_toggle.setProperty("watch_active", "true")
        self.btn_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_toggle.setToolTip("Live sync with atmos watch / atmos look --sync-gui / MCP (click to pause)")
        self.btn_toggle.clicked.connect(self._on_clicked)
        lay.addWidget(self.btn_toggle)

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.setInterval(2600)
        self._flash_timer.timeout.connect(self._restore_label)

        self.set_ui_scale(1.0)

    def _on_clicked(self) -> None:
        self.set_active(not self._active)
        self.toggled.emit(self._active)

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        self._flash_timer.stop()
        self._restore_label()

    def _restore_label(self) -> None:
        self.btn_toggle.setProperty("watch_active", "true" if self._active else "false")
        self.btn_toggle.setText("● Live Sync" if self._active else "○ Sync Paused")
        st = self.btn_toggle.style()
        if st is not None:
            st.unpolish(self.btn_toggle)
            st.polish(self.btn_toggle)
        self.adjustSize()
        self.size_changed.emit()

    def flash_synced(self, name: str) -> None:
        short = str(name or "scene")
        if len(short) > 22:
            short = short[:19] + "..."
        self.btn_toggle.setProperty("watch_active", "true")
        self.btn_toggle.setText(f"● Synced · {short}")
        st = self.btn_toggle.style()
        if st is not None:
            st.unpolish(self.btn_toggle)
            st.polish(self.btn_toggle)
        self.adjustSize()
        self.size_changed.emit()
        self._flash_timer.start()

    def set_watch_file_hint(self, file_path: str | None) -> None:
        p = str(file_path or "").strip()
        if p:
            self.btn_toggle.setToolTip(
                f"Live sync active (click to pause/resume)\nTerminal: atmos watch \"{p}\""
            )
        else:
            self.btn_toggle.setToolTip("Live sync with atmos watch / atmos look --sync-gui / MCP (click to pause)")

    def stop_timers(self) -> None:
        self._flash_timer.stop()

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        _set_px_font(self.btn_toggle, round(11.5 * self._ui_scale), QFont.Weight.Medium)
        self.adjustSize()


class GhostDiffBar(QFrame):
    """Floating bottom bar for accepting, rejecting, or peeking baseline of a staged 3D Ghost Diff."""

    accept_requested = Signal()
    reject_requested = Signal()
    peek_original_toggled = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("GhostDiffBar")
        self._ui_scale = 1.0

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 7, 10, 7)
        lay.setSpacing(8)
        self._root_layout = lay

        self.lbl_badge = QLabel("Ghost Diff", self)
        self.lbl_badge.setObjectName("GhostDiffBadge")
        lay.addWidget(self.lbl_badge)

        self.lbl_summary = QLabel("Staged preview", self)
        self.lbl_summary.setObjectName("PillText")
        lay.addWidget(self.lbl_summary)

        self.btn_original = QPushButton("Original (Space)", self)
        self.btn_original.setCheckable(True)
        self.btn_original.setProperty("diff_act", "true")
        self.btn_original.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_original.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_original.setToolTip("Hold Space or toggle to compare with original scene")
        self.btn_original.toggled.connect(self.peek_original_toggled.emit)
        lay.addWidget(self.btn_original)

        self.btn_reject = QPushButton("Reject Esc", self)
        self.btn_reject.setProperty("diff_reject", "true")
        self.btn_reject.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reject.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_reject.clicked.connect(self.reject_requested.emit)
        lay.addWidget(self.btn_reject)

        self.btn_accept = QPushButton("Accept ↵", self)
        self.btn_accept.setProperty("diff_accept", "true")
        self.btn_accept.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_accept.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_accept.clicked.connect(self.accept_requested.emit)
        lay.addWidget(self.btn_accept)

        self.set_ui_scale(1.0)

    def set_diff_info(self, summary: str, n_changed_atoms: int = 0, *, total_atoms: int = 0) -> None:
        text = str(summary or "Staged changes").strip()
        if len(text) > 54:
            text = text[:51] + "..."
        if n_changed_atoms > 0 and (total_atoms <= 0 or n_changed_atoms < total_atoms) and n_changed_atoms <= 64:
            text = f"{text} · {n_changed_atoms} atom(s)"
        self.lbl_summary.setText(text)
        self.btn_original.blockSignals(True)
        self.btn_original.setChecked(False)
        self.btn_original.blockSignals(False)
        self.adjustSize()

    def set_peeking_original(self, peeking: bool) -> None:
        self.btn_original.blockSignals(True)
        self.btn_original.setChecked(bool(peeking))
        self.btn_original.blockSignals(False)
        self.lbl_badge.setText("Original" if peeking else "Ghost Diff")
        self.adjustSize()

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        s = self._ui_scale
        _set_px_font(self.lbl_badge, round(11 * s), QFont.Weight.DemiBold)
        _set_px_font(self.lbl_summary, round(12 * s), QFont.Weight.Medium)
        for btn in (self.btn_original, self.btn_reject, self.btn_accept):
            _set_px_font(btn, round(11.5 * s), QFont.Weight.DemiBold)
        self.adjustSize()


class InlineCommandBar(QFrame):
    """Cursor-style in-viewport floating Ctrl+K command bar with automatic @sel anchor."""

    command_submitted = Signal(str)
    variants_requested = Signal()
    copy_sel_requested = Signal()
    dismissed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("InlineCommandBar")
        self._ui_scale = 1.0
        self._sel_detached = False
        self._has_selection = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(6)
        self._root_layout = lay

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)

        self.btn_sel_pill = QPushButton("@sel", self)
        self.btn_sel_pill.setObjectName("InlineSelPill")
        self.btn_sel_pill.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sel_pill.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_sel_pill.setToolTip("Active 3D selection anchor (click to copy ~40-token directive for external agents)")
        self.btn_sel_pill.clicked.connect(self.copy_sel_requested.emit)
        self.btn_sel_pill.hide()
        top_row.addWidget(self.btn_sel_pill)

        self.btn_sel_detach = QPushButton("×", self)
        self.btn_sel_detach.setProperty("ghost", "true")
        self.btn_sel_detach.setToolTip("Detach @sel anchor from this prompt")
        self.btn_sel_detach.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sel_detach.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_sel_detach.setFixedSize(20, 20)
        self.btn_sel_detach.clicked.connect(self._detach_sel)
        self.btn_sel_detach.hide()
        top_row.addWidget(self.btn_sel_detach)

        self.lbl_mode = QLabel("Quick Edit · Ask AI in plain language, click a chip, or type key=value", self)
        self.lbl_mode.setObjectName("InlineModeHint")
        top_row.addWidget(self.lbl_mode, 1)

        self.btn_variants = QPushButton("A/B/C", self)
        self.btn_variants.setProperty("inline_act", "true")
        self.btn_variants.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_variants.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_variants.setToolTip("Compare 3 fast visual presets (Ctrl+Shift+V)")
        self.btn_variants.clicked.connect(self.variants_requested.emit)
        top_row.addWidget(self.btn_variants)

        self.btn_close = QPushButton("×", self)
        self.btn_close.setProperty("spatial_close", "true")
        self.btn_close.setToolTip("Close (Esc)")
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.setFixedSize(24, 24)
        self.btn_close.clicked.connect(self.dismissed.emit)
        top_row.addWidget(self.btn_close)
        lay.addLayout(top_row)

        input_row = QHBoxLayout()
        input_row.setContentsMargins(0, 0, 0, 0)
        input_row.setSpacing(6)

        self.entry = QLineEdit(self)
        self.entry.setObjectName("InlineCommandInput")
        self.entry.setPlaceholderText("Ask AI (e.g. 'make selected white', 'top view') or type key=value...")
        self.entry.returnPressed.connect(self._submit)
        self.entry.installEventFilter(self)
        self._completer = QCompleter(list(_INLINE_PATCH_COMPLETIONS), self.entry)
        self._completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self._completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        self._completer.setFilterMode(Qt.MatchFlag.MatchStartsWith)
        self.entry.setCompleter(self._completer)
        input_row.addWidget(self.entry, 1)

        self.btn_run = QPushButton("Run ↵", self)
        self.btn_run.setProperty("diff_accept", "true")
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_run.clicked.connect(self._submit)
        input_row.addWidget(self.btn_run)
        lay.addLayout(input_row)

        chips_row = QHBoxLayout()
        chips_row.setContentsMargins(0, 0, 0, 0)
        chips_row.setSpacing(5)
        self._quick_chips: list[QPushButton] = []
        chip_specs: tuple[tuple[str, str, str], ...] = (
            ("Top View", "view.preset=top", "Align camera along c / top view"),
            ("Ball & Stick", "atom_style=ball-and-stick; bonds.mode=auto", "Switch to Ball & Stick with auto bonds"),
            ("Highlight @sel", "@sel.color=#2B8C9E; @sel.glow=true", "Highlight selected atoms in teal glow"),
            ("White BG", "render.background=#FFFFFF", "Switch to clean white publication backdrop"),
            ("Compare A/B/C", "__VARIANTS__", "Compare 3 visual presets side by side"),
        )
        for c_lbl, c_cmd, c_tip in chip_specs:
            chip = QPushButton(c_lbl, self)
            chip.setProperty("inline_chip", "true")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            chip.setToolTip(c_tip)
            if c_cmd == "__VARIANTS__":
                chip.clicked.connect(self.variants_requested.emit)
            else:
                chip.clicked.connect(lambda _ch=False, cmd=c_cmd: self._run_quick_chip(cmd))
            chips_row.addWidget(chip)
            self._quick_chips.append(chip)
        chips_row.addStretch(1)
        lay.addLayout(chips_row)

        self.lbl_feedback = QLabel("", self)
        self.lbl_feedback.setObjectName("InlineFeedback")
        self.lbl_feedback.setWordWrap(True)
        self.lbl_feedback.hide()
        lay.addWidget(self.lbl_feedback)

        self.set_ui_scale(1.0)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.entry and event.type() == QEvent.Type.KeyPress:
            if getattr(event, "key", lambda: None)() == Qt.Key.Key_Escape:
                self.dismissed.emit()
                return True
        return super().eventFilter(watched, event)

    def _run_quick_chip(self, cmd: str) -> None:
        if "@sel" in cmd and not self.sel_attached:
            self.set_feedback("Click one or more atoms first to use Highlight @sel.", is_error=True)
            return
        self.command_submitted.emit(cmd)

    def _submit(self) -> None:
        txt = self.entry.text().strip()
        if not txt:
            return
        self.command_submitted.emit(txt)

    def _detach_sel(self) -> None:
        self._sel_detached = True
        self.btn_sel_pill.hide()
        self.btn_sel_detach.hide()
        self.adjustSize()

    @property
    def sel_attached(self) -> bool:
        return self._has_selection and not self._sel_detached

    def set_selection_anchor(self, anchor: dict[str, Any] | None, *, reset_detach: bool = False) -> None:
        if reset_detach:
            self._sel_detached = False
        has_sel = bool(anchor and int(anchor.get("count", 0)) > 0)
        self._has_selection = has_sel
        if has_sel and not self._sel_detached:
            self.btn_sel_pill.setText(str(anchor.get("pill_text") or "@sel"))
            self.btn_sel_pill.show()
            self.btn_sel_detach.show()
        else:
            self.btn_sel_pill.hide()
            self.btn_sel_detach.hide()
        self.adjustSize()

    def set_feedback(self, text: str, *, is_error: bool = False) -> None:
        msg = str(text or "").strip()
        if not msg:
            self.lbl_feedback.setText("")
            self.lbl_feedback.hide()
        else:
            self.lbl_feedback.setProperty("err", "true" if is_error else "false")
            st = self.lbl_feedback.style()
            if st is not None:
                st.unpolish(self.lbl_feedback)
                st.polish(self.lbl_feedback)
            self.lbl_feedback.setText(msg)
            self.lbl_feedback.show()
        self.adjustSize()

    def focus_input(self, prefill: str = "") -> None:
        if prefill:
            self.entry.setText(prefill)
        self.entry.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.entry.selectAll()

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        s = self._ui_scale
        _set_px_font(self.btn_sel_pill, round(11 * s), QFont.Weight.DemiBold)
        _set_px_font(self.lbl_mode, round(11 * s), QFont.Weight.Normal)
        _set_px_font(self.entry, round(12.5 * s), QFont.Weight.Normal)
        _set_px_font(self.btn_run, round(11.5 * s), QFont.Weight.DemiBold)
        _set_px_font(self.btn_variants, round(11 * s), QFont.Weight.DemiBold)
        _set_px_font(self.lbl_feedback, round(11 * s), QFont.Weight.Normal)
        for chip in getattr(self, "_quick_chips", ()):
            _set_px_font(chip, round(10.5 * s), QFont.Weight.Medium)
        self.entry.setMinimumHeight(max(28, round(32 * s)))
        self.adjustSize()


class VariantThumbnailBar(QFrame):
    """Floating bottom strip displaying 3 fast CPU-rendered visual preset thumbnails (A/B/C)."""

    variant_selected = Signal(int)
    dismissed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("VariantThumbnailBar")
        self._ui_scale = 1.0
        self._cards: list[dict[str, Any]] = []
        self._card_buttons: list[QPushButton] = []
        self._thumb_labels: list[QLabel] = []
        self._title_labels: list[QLabel] = []
        self._sub_labels: list[QLabel] = []

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 10)
        lay.setSpacing(6)
        self._root_layout = lay

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(8)
        self.lbl_title = QLabel("Quick Variants (A / B / C)", self)
        self.lbl_title.setObjectName("PillText")
        hdr.addWidget(self.lbl_title)
        self.lbl_latency = QLabel("", self)
        self.lbl_latency.setObjectName("InlineModeHint")
        hdr.addWidget(self.lbl_latency, 1)
        self.btn_close = QPushButton("×", self)
        self.btn_close.setProperty("spatial_close", "true")
        self.btn_close.setToolTip("Close Quick Variants (Esc)")
        self.btn_close.setFixedSize(24, 24)
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.clicked.connect(self.dismissed.emit)
        hdr.addWidget(self.btn_close)
        lay.addLayout(hdr)

        cards_row = QHBoxLayout()
        cards_row.setContentsMargins(0, 0, 0, 0)
        cards_row.setSpacing(8)
        for idx, letter in enumerate(("A", "B", "C")):
            card = QPushButton(self)
            card.setProperty("variant_card", "true")
            card.setCursor(Qt.CursorShape.PointingHandCursor)
            card.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            card.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            card.clicked.connect(lambda _ch=False, i=idx: self.variant_selected.emit(i))

            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(6, 6, 6, 6)
            c_lay.setSpacing(4)

            thumb = QLabel(card)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumb.setFixedSize(136, 92)
            thumb.setObjectName("VariantThumbImg")
            c_lay.addWidget(thumb)

            ttl = QLabel(f"{letter}: ...", card)
            ttl.setObjectName("PillText")
            ttl.setAlignment(Qt.AlignmentFlag.AlignLeft)
            c_lay.addWidget(ttl)

            sub = QLabel("", card)
            sub.setObjectName("InlineModeHint")
            sub.setAlignment(Qt.AlignmentFlag.AlignLeft)
            c_lay.addWidget(sub)

            cards_row.addWidget(card)
            self._card_buttons.append(card)
            self._thumb_labels.append(thumb)
            self._title_labels.append(ttl)
            self._sub_labels.append(sub)

        lay.addLayout(cards_row)
        self.set_ui_scale(1.0)

    def set_loading(self) -> None:
        self._cards = []
        self.set_active_index(None)
        self.lbl_latency.setText("Rendering previews...")
        for idx, letter in enumerate(("A", "B", "C")):
            self._thumb_labels[idx].clear()
            self._thumb_labels[idx].setText("...")
            self._title_labels[idx].setText(f"{letter}: Loading")
            self._sub_labels[idx].setText("")
            self._card_buttons[idx].setEnabled(False)
        self.adjustSize()

    def set_variants(self, cards: list[dict[str, Any]], elapsed_ms: float) -> None:
        self._cards = list(cards)
        self.lbl_latency.setText(f"{elapsed_ms:.0f} ms · click to stage Ghost Diff")
        for idx in range(3):
            if idx < len(cards):
                c = cards[idx]
                png_bytes = c.get("png_bytes")
                if isinstance(png_bytes, (bytes, bytearray)) and png_bytes:
                    qimg = QImage.fromData(QByteArray(bytes(png_bytes)), "PNG")
                    if not qimg.isNull():
                        pm = QPixmap.fromImage(qimg).scaled(
                            self._thumb_labels[idx].size(),
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                        self._thumb_labels[idx].setPixmap(pm)
                self._title_labels[idx].setText(f"{c.get('key', '')}: {c.get('label', '')}")
                self._sub_labels[idx].setText(str(c.get("subtitle") or ""))
                self._card_buttons[idx].setEnabled(True)
            else:
                self._card_buttons[idx].setEnabled(False)
        self.adjustSize()

    def set_error(self, message: str) -> None:
        self._cards = []
        self.lbl_latency.setText(f"Preview error: {str(message)[:60]}")
        for idx in range(3):
            self._card_buttons[idx].setEnabled(False)
        self.adjustSize()

    def set_active_index(self, active_idx: int | None) -> None:
        for i, btn in enumerate(self._card_buttons):
            is_act = active_idx is not None and i == active_idx
            btn.setProperty("variant_active", "true" if is_act else "false")
            st = btn.style()
            if st is not None:
                st.unpolish(btn)
                st.polish(btn)

    def variant_at(self, idx: int) -> dict[str, Any] | None:
        if 0 <= idx < len(self._cards):
            return self._cards[idx]
        return None

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        s = self._ui_scale
        tw, th = max(112, round(136 * s)), max(76, round(92 * s))
        _set_px_font(self.lbl_title, round(12 * s), QFont.Weight.DemiBold)
        _set_px_font(self.lbl_latency, round(10.5 * s), QFont.Weight.Normal)
        for idx in range(3):
            self._thumb_labels[idx].setFixedSize(tw, th)
            _set_px_font(self._title_labels[idx], round(11.5 * s), QFont.Weight.DemiBold)
            _set_px_font(self._sub_labels[idx], round(10 * s), QFont.Weight.Normal)
            self._card_buttons[idx].setFixedSize(tw + 14, th + max(42, round(48 * s)))
        self.adjustSize()


class SpatialUxMixin:
    """Controller mixin adding Cursor-for-Atoms spatial UX onto ``AtomicStudioQtWindow``."""

    def _init_spatial_ux_state(self) -> None:
        self._live_sync_enabled: bool = True
        self._live_sync_seen_external: bool = False
        self._ghost_diff_active: bool = False
        self._ghost_diff_internal_apply: bool = False
        self._ghost_diff_before_snap: dict[str, Any] | None = None
        self._ghost_diff_before_arrays: dict[str, Any] | None = None
        self._ghost_diff_after_snap: dict[str, Any] | None = None
        self._ghost_diff_peeking: bool = False
        self._ghost_diff_changed_atoms: set[int] = set()
        self._ghost_diff_summary: str = ""
        self._ai_inline_origin: bool = False
        self._variant_req_seq: int = 0
        self._last_spatial_feedback: dict[str, Any] | None = None
        self._inline_atom_alphas: dict[int, float] = {}
        self._inline_hidden_atoms: set[int] = set()
        self._emit_spatial_feedback_to_disk: bool = True
        self._scene_state_rev: int = 0
        self._ai_req_state_rev: int = 0
        self._ai_req_selected_atoms: set[int] = set()
        self._ai_active_selected_atoms: set[int] | None = None
        self._agent_sel_detached: bool = False
        self._agent_sel_detached_sig: tuple[int, ...] | None = None

    def _bump_scene_state_rev(self) -> None:
        if not getattr(self, "_ghost_diff_internal_apply", False):
            self._scene_state_rev = int(getattr(self, "_scene_state_rev", 0)) + 1

    def _install_ghost_diff_inspector_guard(self) -> None:
        """Install event filter on Inspector View/Selection/Scene/Render pages to cancel Ghost Diff cleanly before manual edits."""
        if not hasattr(self, "tabs"):
            return
        guard = getattr(self, "_ghost_diff_inspector_guard", None)
        if guard is None:
            guard = _GhostDiffInspectorGuard(self)
            self._ghost_diff_inspector_guard = guard
        tab_indices = [0, 1, 2]
        ren_idx = int(getattr(self, "_render_tab_idx", -1))
        if ren_idx >= 0 and ren_idx not in tab_indices:
            tab_indices.append(ren_idx)
        for tab_idx in tab_indices:
            if 0 <= tab_idx < self.tabs.count():
                page = self.tabs.widget(tab_idx)
                if page is not None:
                    for child in page.findChildren(QWidget):
                        if _GhostDiffInspectorGuard._is_interactive_control(child):
                            child.installEventFilter(guard)

    def _build_spatial_ux_overlays(self) -> None:
        self.live_watch_pill = LiveWatchPill(self.viewport)
        self.live_watch_pill.toggled.connect(self.toggle_live_sync_watch)
        self.live_watch_pill.size_changed.connect(self._reposition_canvas_overlays)
        self.live_watch_pill.hide()

        self.inline_cmd_bar = InlineCommandBar(self.viewport)
        self.inline_cmd_bar.command_submitted.connect(self.submit_inline_command)
        self.inline_cmd_bar.variants_requested.connect(self.open_variant_picker)
        self.inline_cmd_bar.copy_sel_requested.connect(
            lambda: self.emit_reverse_spatial_feedback(copy_to_clipboard=True)
        )
        self.inline_cmd_bar.dismissed.connect(self.close_inline_command_bar)
        self.inline_cmd_bar.hide()

        self.ghost_diff_bar = GhostDiffBar(self.viewport)
        self.ghost_diff_bar.accept_requested.connect(self.accept_ghost_diff)
        self.ghost_diff_bar.reject_requested.connect(self.reject_ghost_diff)
        self.ghost_diff_bar.peek_original_toggled.connect(self.set_ghost_diff_peek_original)
        self.ghost_diff_bar.hide()

        self.variant_bar = VariantThumbnailBar(self.viewport)
        self.variant_bar.variant_selected.connect(self._on_variant_card_clicked)
        self.variant_bar.dismissed.connect(self.close_variant_picker)
        self.variant_bar.hide()

    def _reposition_spatial_ux_overlays(self, vw: int, vh: int, s: float) -> None:
        margin_top = max(12, round(16 * s))
        margin_side = max(12, round(16 * s))
        margin_bottom = max(12, round(18 * s))

        # 1. LiveWatchPill — hidden by default; shown at top-right ONLY after external atmos watch/MCP sync or manual toggle
        pill = getattr(self, "live_watch_pill", None)
        if pill is not None:
            on_vp = hasattr(self, "canvas_stack") and (self.canvas_stack.currentWidget() is self.viewport)
            show_pill = bool(
                on_vp
                and self._structure_cache is not None
                and (getattr(self, "_live_sync_seen_external", False) or not getattr(self, "_live_sync_enabled", True))
            )
            if show_pill:
                pill.adjustSize()
                pw, ph = pill.sizeHint().width(), pill.sizeHint().height()
                fps_offset = round(28 * s) if bool(getattr(self.viewport, "show_fps_overlay", False)) else 0
                meas_offset = round(38 * s) if bool(getattr(self.viewport, "_measurement_hud_text", "")) else 0
                px = max(12, vw - pw - margin_side)
                py = margin_top + fps_offset + meas_offset
                pill.setGeometry(px, py, pw, ph)
                pill.show()
                pill.raise_()
            else:
                pill.hide()

        # 2. InlineCommandBar — top-center over viewport
        ibar = getattr(self, "inline_cmd_bar", None)
        if ibar is not None and not ibar.isHidden():
            ibar.adjustSize()
            iw = min(max(380, round(560 * s)), max(300, vw - 32))
            ih = max(ibar.sizeHint().height(), round(104 * s))
            ix = max(16, (vw - iw) // 2)
            iy = max(margin_top + round(10 * s), round(24 * s))
            ibar.setGeometry(ix, iy, iw, ih)
            ibar.raise_()

        # 3. Bottom clearance across camera_quick_bar, selection_strip, and review_strip
        bottom_clear = 0
        for b_pill in (
            getattr(self, "camera_quick_bar", None),
            getattr(self, "selection_strip", None),
            getattr(self, "review_strip", None),
        ):
            if b_pill is not None and not b_pill.isHidden():
                bottom_clear = max(bottom_clear, b_pill.height() + 10)

        # 4. VariantThumbnailBar — bottom-center (camera_quick_bar hides while open -> zero multi-tier stacking)
        vbar = getattr(self, "variant_bar", None)
        vbar_visible = bool(vbar is not None and not vbar.isHidden())
        if vbar_visible:
            vbar.adjustSize()
            vbw = min(vbar.sizeHint().width(), max(320, vw - 24))
            vbh = vbar.sizeHint().height()
            vbx = max(12, (vw - vbw) // 2)
            vby = max(16, vh - vbh - margin_bottom - bottom_clear)
            vbar.setGeometry(vbx, vby, vbw, vbh)
            vbar.raise_()

        # 5. GhostDiffBar — top-center when VariantThumbnailBar is open (prevents 3-tier bottom stack), else bottom-center
        gbar = getattr(self, "ghost_diff_bar", None)
        if gbar is not None and not gbar.isHidden():
            gbar.adjustSize()
            gbw = min(max(320, gbar.sizeHint().width()), max(300, vw - 24))
            gbh = gbar.sizeHint().height()
            gbx = max(12, (vw - gbw) // 2)
            if vbar_visible:
                gby = margin_top
            else:
                gby = max(16, vh - gbh - margin_bottom - bottom_clear)
            gbar.setGeometry(gbx, gby, gbw, gbh)
            gbar.raise_()

    # ---- C1: Live Watch Sync ----

    def toggle_live_sync_watch(self, enabled: bool | None = None) -> bool:
        self._live_sync_enabled = (not self._live_sync_enabled) if enabled is None else bool(enabled)
        if hasattr(self, "live_watch_pill"):
            raw_in = extract_input_path(self.entry_input.text()).strip() if hasattr(self, "entry_input") else ""
            self.live_watch_pill.set_watch_file_hint(raw_in or None)
            self.live_watch_pill.set_active(self._live_sync_enabled)
        if hasattr(self, "_act_toggle_live_sync"):
            self._act_toggle_live_sync.blockSignals(True)
            self._act_toggle_live_sync.setChecked(self._live_sync_enabled)
            self._act_toggle_live_sync.blockSignals(False)
        self._reposition_canvas_overlays()
        self._flash_status("Live Sync active" if self._live_sync_enabled else "Live Sync paused")
        return self._live_sync_enabled

    def _on_live_sync_external_applied(self, filename: str) -> None:
        self._live_sync_seen_external = True
        if hasattr(self, "live_watch_pill"):
            raw_in = extract_input_path(self.entry_input.text()).strip() if hasattr(self, "entry_input") else ""
            self.live_watch_pill.set_watch_file_hint(raw_in or None)
            self.live_watch_pill.flash_synced(filename)
        self._reposition_canvas_overlays()
        self._flash_status(f"Live-synced: {filename}")

    # ---- C3: In-Viewport Inline Ctrl+K + @sel Anchor ----

    def _refresh_inline_sel_anchor(self, *, reset_detach: bool = False) -> dict[str, Any]:
        raw_in = extract_input_path(self.entry_input.text()).strip() if hasattr(self, "entry_input") else ""
        ordered = [i for i in self._selection_order if i in self._selected_atoms]
        for i in sorted(self._selected_atoms):
            if i not in ordered:
                ordered.append(i)
        anchor = build_selection_anchor(self._structure_cache, ordered, source_path=raw_in or None)
        if hasattr(self, "inline_cmd_bar"):
            self.inline_cmd_bar.set_selection_anchor(anchor, reset_detach=reset_detach)
        if hasattr(self, "_sync_agent_sel_chip"):
            self._sync_agent_sel_chip(anchor, reset_detach=reset_detach)
        return anchor

    def open_inline_command_bar(self, prefill: str = "") -> None:
        if not hasattr(self, "inline_cmd_bar"):
            self.open_command_palette()
            return
        if self._structure_cache is None and not prefill.startswith(">"):
            self.open_command_palette()
            return
        if hasattr(self, "variant_bar") and not self.variant_bar.isHidden():
            self.close_variant_picker()
        self._refresh_inline_sel_anchor(reset_detach=True)
        self.inline_cmd_bar.set_feedback("")
        self.inline_cmd_bar.show()
        self._reposition_canvas_overlays()
        self.inline_cmd_bar.focus_input(prefill=prefill)

    def close_inline_command_bar(self) -> None:
        if hasattr(self, "inline_cmd_bar"):
            self.inline_cmd_bar.hide()
            self.inline_cmd_bar.set_feedback("")

    def toggle_inline_command_bar(self, prefill: str = "") -> None:
        if hasattr(self, "inline_cmd_bar") and not self.inline_cmd_bar.isHidden() and not prefill:
            self.close_inline_command_bar()
        else:
            self.open_inline_command_bar(prefill=prefill)

    def submit_inline_command(self, raw_text: str) -> None:
        cmd = str(raw_text or "").strip()
        if not cmd:
            return
        # 1. '>' prefix routes cleanly to existing Command Palette
        if cmd.startswith(">"):
            self.close_inline_command_bar()
            self.open_command_palette()
            return
        # 2. Deterministic 0 ms local 1-line patch command
        if looks_like_patch_command(cmd):
            try:
                self.apply_inline_patch(cmd, stage_ghost_diff=True)
                self.inline_cmd_bar.entry.clear()
                self.close_inline_command_bar()
            except PatchError as exc:
                self.inline_cmd_bar.set_feedback(str(exc), is_error=True)
            return
        # 3. Natural-language AI prompt with automatic ~30-token @sel anchor -> stages Ghost Diff
        anchor = self._refresh_inline_sel_anchor(reset_detach=False)
        prompt = cmd
        if self.inline_cmd_bar.sel_attached and anchor.get("prompt_snippet"):
            prompt = f"{anchor['prompt_snippet']} {cmd}"
        if getattr(self, "_ai_busy", False):
            self.inline_cmd_bar.set_feedback("Agent is already running a request — wait or cancel first.", is_error=True)
            return
        prov = self._current_ai_provider() if hasattr(self, "_current_ai_provider") else None
        if prov is None or not prov.installed:
            self.inline_cmd_bar.set_feedback(
                "No AI provider ready. Use 1-line patch syntax (e.g. bonds.radius=0.14) or sign in under Agent tab.",
                is_error=True,
            )
            return
        self._ai_inline_origin = True
        self.inline_cmd_bar.entry.clear()
        self.close_inline_command_bar()
        self.send_ai_message(prompt)

    def apply_inline_patch(self, expr_text: str, *, stage_ghost_diff: bool = True) -> dict[str, Any]:
        """Apply 1-line declarative patch expressions in < 5 ms and stage as a 3D Ghost Diff."""
        if self._structure_cache is None:
            raise PatchError("Load a structure before running inline patches.")

        # Preserve original pre-diff baseline when stacking edits during an active Ghost Diff
        if stage_ghost_diff and self._ghost_diff_active and self._ghost_diff_before_snap is not None:
            before_snap = copy.deepcopy(self._ghost_diff_before_snap)
            before_arrays = self._ghost_diff_before_arrays
            if self._ghost_diff_peeking and self._ghost_diff_after_snap is not None:
                self._ghost_diff_internal_apply = True
                try:
                    self._apply_undo_state(self._ghost_diff_after_snap)
                finally:
                    self._ghost_diff_internal_apply = False
        else:
            before_snap = self._capture_undo_state()
            before_arrays = _snapshot_scene_arrays(self._vp_scene)

        ordered_sel = [i for i in self._selection_order if i in self._selected_atoms]
        for i in sorted(self._selected_atoms):
            if i not in ordered_sel:
                ordered_sel.append(i)

        # Patch minimal delta dicts so only explicitly patched keys enter _ai_style_overrides
        # (prevents freezing Inspector-controlled material/palette/radius_mode keys).
        syms = [str(s) for s in self._structure_cache.get("symbols", [])]
        sl = self._structure_cache.get("site_labels")
        sl_list = [str(x) for x in sl] if isinstance(sl, list) and len(sl) == len(syms) else None

        res = apply_patch_expressions(
            expr_text,
            style={"schema_version": "1.0"},
            view={"schema_version": "1.0"},
            selection=ordered_sel,
            symbols=syms,
            site_labels=sl_list,
        )

        # Reject unsupported index-only radius/scale overrides early (before mutating UI state)
        for ov in res["atom_overrides"]:
            prop = str(ov.get("prop") or "")
            if prop in ("radius", "scale") and not ov.get("persisted_in_style", False):
                raise PatchError(
                    f"Per-atom '{prop}' requires an element selector (e.g. atom[Pt].radius=1.4) or structure site_labels."
                )

        # Apply style delta cleanly into GUI widgets + minimal _ai_style_overrides
        if res["style_changed"] and isinstance(res["style"], dict):
            delta_st = copy.deepcopy(res["style"])
            delta_st.pop("schema_version", None)
            els = delta_st.get("elements") if isinstance(delta_st.get("elements"), dict) else {}

            if isinstance(els.get("colors"), dict):
                for el, hx in els["colors"].items():
                    self._custom_element_colors[str(el)] = str(hx).upper()
            if "color_palette" in els and hasattr(self, "combo_palette"):
                pal = str(els["color_palette"]).strip().lower()
                if pal and self.combo_palette.findText(pal) >= 0:
                    self.combo_palette.blockSignals(True)
                    self.combo_palette.setCurrentText(pal)
                    self.combo_palette.blockSignals(False)
                    self._custom_element_colors.clear()
                    if isinstance(self._ai_style_overrides.get("elements"), dict):
                        self._ai_style_overrides["elements"].pop("colors", None)
                        self._ai_style_overrides["elements"].pop("color_palette", None)
                    els.pop("color_palette", None)
            if "radius_scale" in els and hasattr(self, "slider_scale"):
                sc_val = int(round(float(els["radius_scale"]) * 100))
                self.slider_scale.blockSignals(True)
                self.slider_scale.setValue(max(20, min(200, sc_val)))
                self.lbl_scale.setText(f"{self.slider_scale.value() / 100.0:.2f}×")
                self.slider_scale.blockSignals(False)
                # Mirror strictly via slider_scale to avoid double-scaling in ViewportScene.from_neutral_dict
                els.pop("radius_scale", None)
                if isinstance(self._ai_style_overrides.get("elements"), dict):
                    self._ai_style_overrides["elements"].pop("radius_scale", None)
            if "atom_style" in res["changed"] and hasattr(self, "combo_atom_style"):
                rm = str(els.get("radius_mode") or "").lower()
                rs = float((res["style"].get("elements") or {}).get("radius_scale") or 0.88)
                target_lbl = "Van der Waals" if rm == "vdw" else ("Licorice" if rs <= 0.35 else "Ball and Stick")
                if self.combo_atom_style.findText(target_lbl) >= 0:
                    self.combo_atom_style.blockSignals(True)
                    self.combo_atom_style.setCurrentText(target_lbl)
                    self.combo_atom_style.blockSignals(False)
                    els.pop("radius_mode", None)
                    if isinstance(self._ai_style_overrides.get("elements"), dict):
                        self._ai_style_overrides["elements"].pop("radius_mode", None)
            if not els:
                delta_st.pop("elements", None)

            bnds = delta_st.get("bonds") if isinstance(delta_st.get("bonds"), dict) else {}
            if "enabled" in bnds or "mode" in bnds:
                b_mode = "none" if bnds.get("enabled") is False else str(bnds.get("mode") or "auto")
                if hasattr(self, "combo_bonds") and self.combo_bonds.findText(b_mode) >= 0:
                    self.combo_bonds.blockSignals(True)
                    self.combo_bonds.setCurrentText(b_mode)
                    self.combo_bonds.blockSignals(False)
            if isinstance(delta_st.get("cell"), dict) and "enabled" in delta_st["cell"]:
                self.chk_show_cell.blockSignals(True)
                self.chk_show_cell.setChecked(bool(delta_st["cell"]["enabled"]))
                self.chk_show_cell.blockSignals(False)
            if isinstance(delta_st.get("polyhedra"), dict) and "enabled" in delta_st["polyhedra"]:
                self.chk_polyhedra.blockSignals(True)
                self.chk_polyhedra.setChecked(bool(delta_st["polyhedra"]["enabled"]))
                self.chk_polyhedra.blockSignals(False)
            ren = delta_st.get("render") if isinstance(delta_st.get("render"), dict) else {}
            if "samples" in ren and hasattr(self, "spin_samples"):
                self.spin_samples.blockSignals(True)
                self.spin_samples.setValue(max(1, min(512, int(ren["samples"]))))
                self.spin_samples.blockSignals(False)
            if "background" in ren and hasattr(self, "combo_backdrop"):
                bg = str(ren["background"]).strip().lower()
                bd_name = (
                    "White"
                    if bg in ("white", "#ffffff")
                    else ("Dark" if bg == "dark" else ("Transparent" if bg == "transparent" else None))
                )
                if bd_name and self.combo_backdrop.findText(bd_name) >= 0:
                    self.combo_backdrop.blockSignals(True)
                    self.combo_backdrop.setCurrentText(bd_name)
                    self.combo_backdrop.blockSignals(False)
                    self.viewport.set_backdrop_mode(self.backdrop_mode)
            if "depth_fog" in ren and hasattr(self, "chk_depth_fog"):
                self.chk_depth_fog.blockSignals(True)
                self.chk_depth_fog.setChecked(bool(ren["depth_fog"]))
                self.chk_depth_fog.blockSignals(False)

            if delta_st:
                _deep_merge_dict(self._ai_style_overrides, delta_st)

        # Apply runtime per-atom overrides
        n_atoms = len(syms)
        for ov in res["atom_overrides"]:
            idxs = [int(i) for i in ov.get("indices", []) if 0 <= int(i) < n_atoms]
            prop = str(ov.get("prop") or "")
            val = ov.get("value")
            if not idxs:
                continue
            if prop == "color":
                for i in idxs:
                    self._custom_atom_colors[i] = str(val).upper()
            elif prop == "style":
                norm_st = normalize_atom_style_name(str(val))
                for i in idxs:
                    self._custom_atom_styles[i] = norm_st
            elif prop == "finish":
                for i in idxs:
                    self._custom_atom_materials[i] = str(val)
            elif prop == "glow":
                if bool(val):
                    self._light_atom_indices |= set(idxs)
                else:
                    self._light_atom_indices -= set(idxs)
            elif prop == "alpha":
                for i in idxs:
                    self._inline_atom_alphas[i] = max(0.0, min(1.0, float(val)))
            elif prop == "hidden":
                if bool(val):
                    self._inline_hidden_atoms |= set(idxs)
                else:
                    self._inline_hidden_atoms -= set(idxs)

        # Apply pre-rebuild view overrides
        post_dof_fstop: float | None = None
        if res["view_changed"] and isinstance(res["view"], dict) and self._vp_scene is not None:
            vw = res["view"]
            if "preset" in vw and any(c.endswith("preset") for c in res["changed"]):
                cell_v = self._structure_cache.get("cell") if bool(self._structure_cache.get("has_cell", False)) else None
                self._vp_scene.quat = preset_to_quat(str(vw["preset"]), cell_vecs=cell_v)
                self._use_interactive_cam = True
            if "ortho_scale" in vw and any(c.endswith("ortho_scale") for c in res["changed"]):
                self._vp_scene.ortho_scale = float(vw["ortho_scale"])
                self._use_interactive_cam = True
            if "dof_enabled" in vw and hasattr(self, "chk_dof"):
                self.chk_dof.blockSignals(True)
                self.chk_dof.setChecked(bool(vw["dof_enabled"]))
                self.chk_dof.blockSignals(False)
            if "dof_fstop" in vw:
                post_dof_fstop = float(vw["dof_fstop"])

        self._ghost_diff_internal_apply = True
        try:
            self._rebuild_viewport(reset_camera=False, trigger_preview=not stage_ghost_diff, record_undo=False)
            if post_dof_fstop is not None and self._vp_scene is not None:
                self._vp_scene.dof_fstop = post_dof_fstop
                self.viewport.update()
        finally:
            self._ghost_diff_internal_apply = False

        summary = ", ".join(res["changed"][:4]) + (f" (+{len(res['changed']) - 4})" if len(res["changed"]) > 4 else "")
        if stage_ghost_diff:
            changed_atoms = (
                compute_changed_atom_indices(_SceneProxy(before_arrays), self._vp_scene)
                if before_arrays is not None
                else set()
            )
            self.stage_ghost_diff(
                before_snap,
                summary or "Patch staged",
                changed_atoms=changed_atoms,
                before_arrays=before_arrays,
            )
        else:
            self._record_history_snapshot()
        return res

    # ---- C2: 3D Ghost Diff (Accept ↵ / Reject Esc / Space Peek) ----

    def stage_ghost_diff(
        self,
        before_snap: dict[str, Any],
        summary: str,
        *,
        changed_atoms: set[int] | None = None,
        before_arrays: dict[str, Any] | None = None,
    ) -> None:
        """Enter 3D Ghost Diff review mode comparing ``before_snap`` vs current proposed state."""
        self._ghost_diff_active = True
        self._ghost_diff_before_snap = copy.deepcopy(before_snap)
        self._ghost_diff_before_arrays = before_arrays
        self._ghost_diff_after_snap = self._capture_undo_state()
        self._ghost_diff_peeking = False
        self._ghost_diff_changed_atoms = set(changed_atoms or set())
        self._ghost_diff_summary = str(summary or "Staged changes")

        if hasattr(self, "viewport") and hasattr(self.viewport, "set_ghost_diff_overlay"):
            self.viewport.set_ghost_diff_overlay(
                self._ghost_diff_changed_atoms,
                active=True,
                peeking_original=False,
            )
        if hasattr(self, "ghost_diff_bar"):
            total_n = len(self._structure_cache.get("symbols", [])) if isinstance(self._structure_cache, dict) else 0
            self.ghost_diff_bar.set_diff_info(
                self._ghost_diff_summary,
                len(self._ghost_diff_changed_atoms),
                total_atoms=total_n,
            )
            self.ghost_diff_bar.show()
        if hasattr(self, "_sync_bottom_pills"):
            self._sync_bottom_pills()
        else:
            self._reposition_canvas_overlays()
        # Avoid overlapping status_toast with top-center GhostDiffBar when VariantThumbnailBar is open
        vbar = getattr(self, "variant_bar", None)
        if vbar is not None and not vbar.isHidden():
            if hasattr(self, "status_toast"):
                self.status_toast.hide()
        else:
            self._flash_status(f"Ghost Diff ready: {self._ghost_diff_summary} (Enter=Accept, Esc=Reject)")

    def set_ghost_diff_peek_original(self, show_original: bool) -> None:
        if not self._ghost_diff_active:
            return
        want = bool(show_original)
        if want == self._ghost_diff_peeking:
            return
        target_snap = self._ghost_diff_before_snap if want else self._ghost_diff_after_snap
        if target_snap is None:
            return
        self._ghost_diff_peeking = want
        self._ghost_diff_internal_apply = True
        try:
            self._apply_undo_state(target_snap)
        finally:
            self._ghost_diff_internal_apply = False
        if hasattr(self, "ghost_diff_bar"):
            self.ghost_diff_bar.set_peeking_original(want)
        if hasattr(self, "viewport") and hasattr(self.viewport, "set_ghost_diff_overlay"):
            self.viewport.set_ghost_diff_overlay(
                self._ghost_diff_changed_atoms,
                active=True,
                peeking_original=want,
            )

    def _clear_ghost_diff_ui(self) -> None:
        self._ghost_diff_active = False
        self._ghost_diff_before_snap = None
        self._ghost_diff_before_arrays = None
        self._ghost_diff_after_snap = None
        self._ghost_diff_peeking = False
        self._ghost_diff_changed_atoms = set()
        self._ghost_diff_summary = ""
        if hasattr(self, "ghost_diff_bar"):
            self.ghost_diff_bar.hide()
        if hasattr(self, "variant_bar"):
            self.variant_bar.set_active_index(None)
        if hasattr(self, "viewport") and hasattr(self.viewport, "set_ghost_diff_overlay"):
            self.viewport.set_ghost_diff_overlay(None, active=False, peeking_original=False)

    def _cancel_active_ghost_diff_before_external_edit(self, reason: str = "") -> bool:
        """Cancel uncommitted Ghost Diff and restore true baseline before an Inspector/Agent edit."""
        if not self._ghost_diff_active or self._ghost_diff_internal_apply:
            return False
        self.reject_ghost_diff(silent=True)
        if reason:
            self._flash_status(reason)
        return True

    def accept_ghost_diff(self) -> None:
        if not self._ghost_diff_active:
            return
        after_snap = self._ghost_diff_after_snap
        before_snap = self._ghost_diff_before_snap
        if self._ghost_diff_peeking and after_snap is not None:
            self._ghost_diff_internal_apply = True
            try:
                self._apply_undo_state(after_snap)
            finally:
                self._ghost_diff_internal_apply = False
        summary = self._ghost_diff_summary
        self._clear_ghost_diff_ui()
        if hasattr(self, "variant_bar") and not self.variant_bar.isHidden():
            self.close_variant_picker()
        if hasattr(self, "_sync_bottom_pills"):
            self._sync_bottom_pills()
        if before_snap is not None and self._structure_cache is not None:
            # Ensure baseline exists on history stack, then push accepted state cleanly
            self._history.push(before_snap)
            self._record_history_snapshot()
        self._bump_scene_state_rev()
        self._request_blender_preview()
        self._flash_status(f"Accepted: {summary}")

    def reject_ghost_diff(self, *, silent: bool = False) -> None:
        if not self._ghost_diff_active:
            return
        before_snap = self._ghost_diff_before_snap
        self._clear_ghost_diff_ui()
        if hasattr(self, "variant_bar") and not self.variant_bar.isHidden():
            self.close_variant_picker()
        if before_snap is not None:
            self._ghost_diff_internal_apply = True
            try:
                self._apply_undo_state(before_snap)
            finally:
                self._ghost_diff_internal_apply = False
        if hasattr(self, "_sync_bottom_pills"):
            self._sync_bottom_pills()
        if not silent:
            self._flash_status("Rejected staged changes — restored original")

    # ---- C4: ~150 ms A/B/C Visual Thumbnail Picker Bar ----

    def toggle_variant_picker(self) -> None:
        if hasattr(self, "variant_bar") and not self.variant_bar.isHidden():
            self.close_variant_picker()
        else:
            self.open_variant_picker()

    def close_variant_picker(self) -> None:
        self._variant_req_seq += 1
        if hasattr(self, "variant_bar"):
            self.variant_bar.set_active_index(None)
            self.variant_bar.hide()
        if hasattr(self, "_sync_bottom_pills"):
            self._sync_bottom_pills()

    def open_variant_picker(self) -> None:
        if self._structure_cache is None or self._vp_scene is None or not hasattr(self, "variant_bar"):
            self._flash_status("Load a structure first to preview A/B/C visual variants")
            return
        if hasattr(self, "inline_cmd_bar") and not self.inline_cmd_bar.isHidden():
            self.close_inline_command_bar()
        self.variant_bar.set_loading()
        self.variant_bar.show()
        if hasattr(self, "_sync_bottom_pills"):
            self._sync_bottom_pills()
        else:
            self._reposition_canvas_overlays()

        self._variant_req_seq += 1
        seq = self._variant_req_seq
        neutral_snap = copy.deepcopy(self._structure_cache)
        # Strip runtime per-atom overrides so thumbnails match applied variants cleanly
        for k_strip in ("atom_colors", "atom_materials", "atom_styles", "alphas"):
            neutral_snap.pop(k_strip, None)
        saved_custom_el_cols = dict(getattr(self, "_custom_element_colors", {}))
        try:
            if hasattr(self, "_custom_element_colors"):
                self._custom_element_colors.clear()
            base_style = self._resolve_style_dict(for_dark_bg=(self.backdrop_mode == "dark"))
        finally:
            if hasattr(self, "_custom_element_colors"):
                self._custom_element_colors.update(saved_custom_el_cols)
        cam_quat = tuple(float(v) for v in self._vp_scene.quat)
        cam_ortho = float(self._vp_scene.ortho_scale)
        cam_target = self._vp_scene.target.copy()
        vp_res_w = max(1, int(getattr(self.viewport, "res_w", 1400)))
        vp_res_h = max(1, int(getattr(self.viewport, "res_h", 1400)))

        def _worker() -> None:
            try:
                t0 = time.perf_counter()
                presets = build_variant_presets(neutral_snap, base_style)
                cards: list[dict[str, Any]] = []
                for p in presets:
                    if getattr(self, "_closing", False) or seq != self._variant_req_seq:
                        return
                    st = p["style"]
                    dark_bg = bool(p.get("dark_backdrop", True))
                    bnds = st.get("bonds") or {}
                    b_mode = "none" if bnds.get("enabled") is False else str(bnds.get("mode") or "auto")
                    # Pass radius_scale=1.0 because st["elements"]["radius_scale"] already carries the scale
                    sc = ViewportScene.from_neutral_dict(
                        neutral_snap,
                        st,
                        radius_scale=1.0,
                        bonds_mode=b_mode,
                        dark_backdrop=dark_bg,
                        show_cell=bool((st.get("cell") or {}).get("enabled", True)),
                        show_axes=False,
                        show_scale_bar=False,
                        show_legend=False,
                        show_measure_overlay=False,
                    )
                    sc.show_output_mask = True
                    sc.quat = cam_quat
                    sc.ortho_scale = cam_ortho
                    sc.target = cam_target.copy()
                    img = sc.render_image(160, 112, vp_res_w, vp_res_h)
                    buf = io.BytesIO()
                    img.save(buf, format="PNG", compress_level=1)
                    cards.append(
                        {
                            "key": p["key"],
                            "label": p["label"],
                            "subtitle": p["subtitle"],
                            "style": st,
                            "dark_backdrop": dark_bg,
                            "focal_indices": p.get("focal_indices", []),
                            "png_bytes": buf.getvalue(),
                        }
                    )
                if getattr(self, "_closing", False) or seq != self._variant_req_seq:
                    return
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self._bridge.variants_ready.emit(seq, {"cards": cards, "elapsed_ms": elapsed_ms})
            except Exception as exc:
                if getattr(self, "_closing", False) or seq != self._variant_req_seq:
                    return
                try:
                    self._bridge.variants_ready.emit(seq, {"error": str(exc)})
                except RuntimeError:
                    return

        threading.Thread(target=_worker, daemon=True).start()

    def _on_variants_ready(self, seq: int, payload: Any) -> None:
        if getattr(self, "_closing", False) or seq != self._variant_req_seq or not isinstance(payload, dict):
            return
        if not hasattr(self, "variant_bar") or self.variant_bar.isHidden():
            return
        if payload.get("error"):
            self.variant_bar.set_error(str(payload["error"]))
        else:
            self.variant_bar.set_variants(payload.get("cards") or [], float(payload.get("elapsed_ms", 0.0)))
        self._reposition_canvas_overlays()

    def _on_variant_card_clicked(self, idx: int) -> None:
        if not hasattr(self, "variant_bar"):
            return
        card = self.variant_bar.variant_at(idx)
        if card is None:
            return
        self.variant_bar.set_active_index(idx)
        self.apply_variant_preset(card, stage_ghost_diff=True)

    def apply_variant_preset(self, variant: dict[str, Any], *, stage_ghost_diff: bool = True) -> None:
        """Apply one of the A/B/C presets and stage it as a 3D Ghost Diff."""
        if self._structure_cache is None or not isinstance(variant, dict):
            return

        # Keep true pre-diff baseline when clicking between A -> B -> C (never auto-commit previous ghost!)
        if stage_ghost_diff and self._ghost_diff_active and self._ghost_diff_before_snap is not None:
            before_snap = copy.deepcopy(self._ghost_diff_before_snap)
            before_arrays = self._ghost_diff_before_arrays
            self._ghost_diff_internal_apply = True
            try:
                self._apply_undo_state(before_snap)
            finally:
                self._ghost_diff_internal_apply = False
        else:
            before_snap = self._capture_undo_state()
            before_arrays = _snapshot_scene_arrays(self._vp_scene)

        st = copy.deepcopy(variant.get("style") or {})
        els = st.get("elements") if isinstance(st.get("elements"), dict) else {}
        bnds = st.get("bonds") if isinstance(st.get("bonds"), dict) else {}
        b_mode = "none" if bnds.get("enabled") is False else str(bnds.get("mode") or "auto")

        # Reset overrides cleanly and set exact variant bond/polyhedra/radius_scale parity with thumbnail
        self._ai_style_overrides.clear()
        self._custom_element_colors.clear()
        self._custom_atom_colors.clear()
        self._custom_atom_materials.clear()
        self._custom_atom_styles.clear()
        self._inline_atom_alphas.clear()
        self._inline_hidden_atoms.clear()

        # Neutralize base-style radius_scale so slider_scale matches st["elements"]["radius_scale"] 1:1
        self._ai_style_overrides["elements"] = {"radius_scale": 1.0}
        if bnds:
            b_ov: dict[str, Any] = {"enabled": b_mode != "none", "mode": b_mode}
            if "radius" in bnds:
                b_ov["radius"] = float(bnds["radius"])
            if "color_mode" in bnds:
                b_ov["color_mode"] = str(bnds["color_mode"])
            self._ai_style_overrides["bonds"] = b_ov
        if isinstance(st.get("polyhedra"), dict) and "alpha" in st["polyhedra"]:
            self._ai_style_overrides["polyhedra"] = {"alpha": float(st["polyhedra"]["alpha"])}

        syms = self._structure_cache.get("symbols", [])
        sl = self._structure_cache.get("site_labels")
        self._apply_loaded_style_state(st, syms=syms, site_labels=sl, is_explicit_style=True)

        # Explicitly set combo_bonds to the variant's real mode (auto/table/none) — NOT "style"
        if hasattr(self, "combo_bonds") and self.combo_bonds.findText(b_mode) >= 0:
            self.combo_bonds.blockSignals(True)
            self.combo_bonds.setCurrentText(b_mode)
            self.combo_bonds.blockSignals(False)

        if "radius_scale" in els and hasattr(self, "slider_scale"):
            sc_val = int(round(float(els["radius_scale"]) * 100))
            self.slider_scale.blockSignals(True)
            self.slider_scale.setValue(max(20, min(200, sc_val)))
            self.lbl_scale.setText(f"{self.slider_scale.value() / 100.0:.2f}×")
            self.slider_scale.blockSignals(False)

        pal = str(els.get("color_palette") or "jmol").strip().lower()
        if hasattr(self, "combo_palette") and self.combo_palette.findText(pal) >= 0:
            self.combo_palette.blockSignals(True)
            self.combo_palette.setCurrentText(pal)
            self.combo_palette.blockSignals(False)

        if isinstance(st.get("render"), dict) and "depth_fog" in st["render"] and hasattr(self, "chk_depth_fog"):
            self.chk_depth_fog.blockSignals(True)
            self.chk_depth_fog.setChecked(bool(st["render"]["depth_fog"]))
            self.chk_depth_fog.blockSignals(False)

        bd_name = "Dark" if bool(variant.get("dark_backdrop", True)) else "White"
        if hasattr(self, "combo_backdrop") and self.combo_backdrop.findText(bd_name) >= 0:
            self.combo_backdrop.blockSignals(True)
            self.combo_backdrop.setCurrentText(bd_name)
            self.combo_backdrop.blockSignals(False)
            self.viewport.set_backdrop_mode(self.backdrop_mode)
            if hasattr(self, "_sync_backdrop_dots"):
                self._sync_backdrop_dots()

        focal = [int(i) for i in (variant.get("focal_indices") or [])]
        if focal:
            self._light_atom_indices = set(focal)
        else:
            self._light_atom_indices.clear()

        self._ghost_diff_internal_apply = True
        try:
            self._rebuild_viewport(reset_camera=False, trigger_preview=not stage_ghost_diff, record_undo=False)
        finally:
            self._ghost_diff_internal_apply = False

        lbl = f"Variant {variant.get('key', '')}: {variant.get('label', '')}"
        if stage_ghost_diff:
            changed_atoms = (
                compute_changed_atom_indices(_SceneProxy(before_arrays), self._vp_scene)
                if before_arrays is not None
                else set()
            )
            self.stage_ghost_diff(before_snap, lbl, changed_atoms=changed_atoms, before_arrays=before_arrays)
        else:
            self._record_history_snapshot()

    # ---- C5: Reverse Spatial Feedback (GUI -> External Agent) ----

    def emit_reverse_spatial_feedback(
        self,
        *,
        copy_to_clipboard: bool = False,
        note: str = "",
        target_path: Path | None = None,
    ) -> dict[str, Any]:
        """Persist ~40-token selection directive for external agents and optionally copy to clipboard."""
        raw_in = extract_input_path(self.entry_input.text()).strip() if hasattr(self, "entry_input") else ""
        ordered = [i for i in self._selection_order if i in self._selected_atoms]
        for i in sorted(self._selected_atoms):
            if i not in ordered:
                ordered.append(i)
        payload = build_spatial_feedback(self._structure_cache, ordered, source_path=raw_in or None, note=note)
        prev = self._last_spatial_feedback
        sig = (
            payload.get("file"),
            tuple(payload.get("indices") or ()),
            tuple(payload.get("centroid") or ()),
            payload.get("measurement"),
            payload.get("directive"),
        )
        prev_sig = (
            (
                prev.get("file"),
                tuple(prev.get("indices") or ()),
                tuple(prev.get("centroid") or ()),
                prev.get("measurement"),
                prev.get("directive"),
            )
            if isinstance(prev, dict)
            else None
        )
        self._last_spatial_feedback = payload
        if (self._emit_spatial_feedback_to_disk and sig != prev_sig) or target_path is not None:
            try:
                write_spatial_selection(payload, target_path=target_path)
            except Exception:
                pass
        if copy_to_clipboard and payload.get("directive"):
            cb = QApplication.clipboard()
            if cb is not None:
                cb.setText(str(payload["directive"]))
            self._flash_status(f"Copied spatial directive -> {payload['directive'][:56]}")
        return payload
