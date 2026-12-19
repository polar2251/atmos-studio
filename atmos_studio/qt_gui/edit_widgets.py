"""Editing chrome for the G Move / B Build tools: the EDITING chip, the floating Tool Options pill,
and the Selection Context Card in the inspector.

All borders are solid hex colors (no translucent borders on rounded widgets).
"""

from __future__ import annotations

from ase.data import chemical_symbols
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCompleter,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.core.edit_tools import BUILD_ACTIONS, QUICK_ELEMENTS, ROTATE_AXES, normalize_element

from .theme import PALETTE, normalize_ui_scale
from .widgets import StyledComboBox, StyledDoubleSpinBox

AMBER_TEXT = "#D9A85E"
AMBER_BORDER = "#7A5F35"
CHIP_BG = "#16252A"

BUILD_ACTION_LABELS: dict[str, str] = {
    "add": "Add",
    "substitute": "Substitute",
    "fix": "Fix / Unfix",
    "delete": "Delete",
}
BUILD_ACTION_TIPS: dict[str, str] = {
    "add": "Click an atom: bond a new atom on its open side · Click empty space: place on the view plane",
    "substitute": "Click an atom to change its element (double-click substitutes in any Build action)",
    "fix": "Click an atom to toggle its fixed constraint (Selective dynamics F F F)",
    "delete": "Click an atom to delete it (Del deletes the selection)",
}


class EditingChip(QPushButton):
    """Compact ``EDITING · N ops`` chip; its menu shows the latest diagnostics and quick reverts."""

    undo_last_requested = Signal()
    revert_all_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("EDITING", parent)
        self.setObjectName("EditingChip")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setProperty("warn", "false")
        self._summary = ""
        self._can_undo = False
        self._can_revert = False
        self._ui_scale = 1.0
        self._apply_style()
        self.clicked.connect(self._show_menu)

    def _apply_style(self) -> None:
        s = self._ui_scale
        font_px = max(10, round(11 * s))
        pad_v = max(2, round(3 * s))
        pad_h = max(8, round(10 * s))
        rad = max(8, round(10 * s))
        self.setStyleSheet(
            f"QPushButton#EditingChip {{ background-color: {CHIP_BG}; color: {PALETTE['accent_text']}; "
            f"border: 1px solid {PALETTE['border_accent']}; border-radius: {rad}px; padding: {pad_v}px {pad_h}px; "
            f"font-size: {font_px}px; font-weight: 600; }}"
            f"QPushButton#EditingChip:hover {{ border: 1px solid {PALETTE['accent_ring']}; color: {PALETTE['text']}; }}"
            f"QPushButton#EditingChip[warn=\"true\"] {{ color: {AMBER_TEXT}; border: 1px solid {AMBER_BORDER}; }}"
        )

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        self._apply_style()
        self.adjustSize()

    @property
    def summary(self) -> str:
        return self._summary

    @property
    def warn(self) -> bool:
        return self.property("warn") == "true"

    def set_state(self, text: str, summary: str, *, warn: bool, can_undo: bool, can_revert: bool) -> None:
        self._summary = summary
        self._can_undo = can_undo
        self._can_revert = can_revert
        if self.text() != text:
            self.setText(text)
            self.adjustSize()
        self.setToolTip(summary or "Structure editing is active")
        want = "true" if warn else "false"
        if self.property("warn") != want:
            self.setProperty("warn", want)
            self.style().unpolish(self)
            self.style().polish(self)

    def build_menu(self) -> QMenu:
        menu = QMenu(self)
        info = menu.addAction(self._summary or "No edits yet")
        info.setEnabled(False)
        menu.addSeparator()
        act_undo = menu.addAction("Undo Last Edit", self.undo_last_requested.emit)
        act_undo.setEnabled(self._can_undo)
        act_revert = menu.addAction("Revert All Edits", self.revert_all_requested.emit)
        act_revert.setEnabled(self._can_revert)
        return menu

    def _show_menu(self) -> None:
        self.build_menu().exec(self.mapToGlobal(self.rect().bottomLeft()))


def _ghost(text: str, tip: str = "", *, checkable: bool = False) -> QPushButton:
    btn = QPushButton(text)
    btn.setProperty("ghost", "true")
    btn.setCheckable(checkable)
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if tip:
        btn.setToolTip(tip)
    return btn


def _spin(lo: float, hi: float, step: float, decimals: int, width: int) -> StyledDoubleSpinBox:
    sp = StyledDoubleSpinBox()
    sp.setRange(lo, hi)
    sp.setSingleStep(step)
    sp.setDecimals(decimals)
    sp.setProperty("compact", "true")
    sp.setFixedWidth(width)
    sp.setKeyboardTracking(False)
    return sp


class _ElementLineEdit(QLineEdit):
    """Element symbol input that releases keyboard focus back to the viewport on Enter or Esc."""

    focus_released = Signal()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.clearFocus()
            self.focus_released.emit()
            event.accept()
            return
        super().keyPressEvent(event)
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.clearFocus()
            self.focus_released.emit()


class ToolOptionsPill(QFrame):
    """Floating top-left options for the active edit tool (Move page or Build page)."""

    gizmo_mode_changed = Signal(str)
    move_requested = Signal(object)  # [d1, d2, d3] in the current mode's units
    rotate_requested = Signal(str, float)  # Cartesian axis label, degrees
    element_changed = Signal(str)
    element_rejected = Signal(str)
    action_changed = Signal(str)
    element_focus_released = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("FloatingPill")
        self._tool = "move"
        self._mode = "cartesian"
        self._element = "C"
        self._action = "add"
        self._ui_scale = 1.0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 6, 10, 6)
        outer.setSpacing(4)

        # ---- Move page ----
        self.move_page = QWidget(self)
        mv = QVBoxLayout(self.move_page)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(4)
        row1 = QHBoxLayout()
        row1.setSpacing(4)
        self.btn_cart = _ghost("Cart", "Gizmo and offsets along Cartesian x, y, z (Å)", checkable=True)
        self.btn_lat = _ghost("Lat", "Gizmo and offsets along lattice a, b, c (fractional offsets)", checkable=True)
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        for b in (self.btn_cart, self.btn_lat):
            self._mode_group.addButton(b)
            row1.addWidget(b)
        self.btn_cart.setChecked(True)
        self.btn_cart.clicked.connect(lambda: self._set_mode_from_ui("cartesian"))
        self.btn_lat.clicked.connect(lambda: self._set_mode_from_ui("lattice"))
        row1.addSpacing(4)
        self.delta_labels: list[QLabel] = []
        self.delta_spins: list[StyledDoubleSpinBox] = []
        for name in ("x", "y", "z"):
            lbl = QLabel(name)
            lbl.setObjectName("PillText")
            sp = _spin(-1000.0, 1000.0, 0.1, 3, 82)
            self.delta_labels.append(lbl)
            self.delta_spins.append(sp)
            row1.addWidget(lbl)
            row1.addWidget(sp)
        self.btn_move = QPushButton("Move")
        self.btn_move.setProperty("tonal", "true")
        self.btn_move.setToolTip("Translate the selection by this offset (one undo step)")
        self.btn_move.clicked.connect(lambda: self.move_requested.emit(self.delta_values()))
        row1.addWidget(self.btn_move)
        mv.addLayout(row1)
        row2 = QHBoxLayout()
        row2.setSpacing(4)
        lbl_rot = QLabel("Rotate")
        lbl_rot.setObjectName("PillText")
        row2.addWidget(lbl_rot)
        self.combo_rot_axis = StyledComboBox()
        self.combo_rot_axis.addItems(list(ROTATE_AXES))
        self.combo_rot_axis.setFixedWidth(68)
        self.combo_rot_axis.setToolTip("Cartesian rotation axis through the selection centroid")
        row2.addWidget(self.combo_rot_axis)
        self.spin_rot_angle = _spin(-360.0, 360.0, 5.0, 1, 88)
        self.spin_rot_angle.setSuffix("°")
        self.spin_rot_angle.setValue(15.0)
        row2.addWidget(self.spin_rot_angle)
        self.btn_rotate = QPushButton("Apply")
        self.btn_rotate.setProperty("tonal", "true")
        self.btn_rotate.setToolTip("Rotate the selection about its centroid (one undo step)")
        self.btn_rotate.clicked.connect(
            lambda: self.rotate_requested.emit(self.combo_rot_axis.currentText(), float(self.spin_rot_angle.value()))
        )
        row2.addWidget(self.btn_rotate)
        row2.addStretch(1)
        mv.addLayout(row2)
        outer.addWidget(self.move_page)

        # ---- Build page ----
        self.build_page = QWidget(self)
        bv = QVBoxLayout(self.build_page)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.setSpacing(4)
        brow1 = QHBoxLayout()
        brow1.setSpacing(3)
        # Element chips are checked by hand: a custom symbol in the picker leaves every chip unchecked
        self.element_buttons: dict[str, QPushButton] = {}
        for sym in QUICK_ELEMENTS:
            b = _ghost(sym, f"Build with {sym}", checkable=True)
            b.setMinimumWidth(30)
            b.clicked.connect(lambda _c=False, s=sym: self._set_element_from_ui(s))
            self.element_buttons[sym] = b
            brow1.addWidget(b)
        self.entry_element = _ElementLineEdit(self._element)
        self.entry_element.setObjectName("ElementPicker")
        self.entry_element.setMaxLength(2)
        self.entry_element.setFixedWidth(52)
        self.entry_element.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.entry_element.setToolTip("Element symbol (Ctrl+E) · Enter to apply · Esc to cancel")
        completer = QCompleter([s for s in chemical_symbols[1:]], self.entry_element)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.entry_element.setCompleter(completer)
        self.entry_element.editingFinished.connect(self._on_element_text_committed)
        self.entry_element.focus_released.connect(self.element_focus_released.emit)
        brow1.addWidget(self.entry_element)
        bv.addLayout(brow1)
        brow2 = QHBoxLayout()
        brow2.setSpacing(3)
        self.action_buttons: dict[str, QPushButton] = {}
        self._action_group = QButtonGroup(self)
        self._action_group.setExclusive(True)
        for act in BUILD_ACTIONS:
            b = _ghost(BUILD_ACTION_LABELS[act], BUILD_ACTION_TIPS[act], checkable=True)
            b.clicked.connect(lambda _c=False, a=act: self._set_action_from_ui(a))
            self._action_group.addButton(b)
            self.action_buttons[act] = b
            brow2.addWidget(b)
        brow2.addStretch(1)
        bv.addLayout(brow2)
        outer.addWidget(self.build_page)

        self._sync_element_ui()
        self.action_buttons[self._action].setChecked(True)
        self.set_tool("move")

    # -- state --

    @property
    def tool(self) -> str:
        return self._tool

    @property
    def gizmo_mode(self) -> str:
        return self._mode

    @property
    def element(self) -> str:
        return self._element

    @property
    def action(self) -> str:
        return self._action

    def set_tool(self, tool: str) -> None:
        self._tool = "build" if tool == "build" else "move"
        self.move_page.setVisible(self._tool == "move")
        self.build_page.setVisible(self._tool == "build")
        self.adjustSize()

    def set_lattice_available(self, available: bool) -> None:
        self.btn_lat.setEnabled(bool(available))
        self.btn_lat.setToolTip(
            "Gizmo and offsets along lattice a, b, c (fractional offsets)"
            if available
            else "Lattice axes need a periodic cell"
        )

    def set_gizmo_mode(self, mode: str) -> None:
        """Reflect ``mode`` (``"cartesian"`` / ``"lattice"``) without emitting."""
        self._mode = "lattice" if mode == "lattice" else "cartesian"
        (self.btn_lat if self._mode == "lattice" else self.btn_cart).setChecked(True)
        lattice = self._mode == "lattice"
        for lbl, name_c, name_l in zip(self.delta_labels, "xyz", "abc"):
            lbl.setText(name_l if lattice else name_c)
        for sp in self.delta_spins:
            sp.setSuffix("" if lattice else " Å")
            sp.setDecimals(4 if lattice else 3)
            sp.setSingleStep(0.05 if lattice else 0.1)
        self.adjustSize()

    def set_element(self, symbol: str) -> None:
        sym = normalize_element(symbol)
        if sym is None:
            return
        self._element = sym
        self._sync_element_ui()

    def set_action(self, action: str) -> None:
        if action not in self.action_buttons:
            return
        self._action = action
        self.action_buttons[action].setChecked(True)

    def focus_element_input(self) -> None:
        self.entry_element.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.entry_element.selectAll()

    def delta_values(self) -> list[float]:
        return [float(sp.value()) for sp in self.delta_spins]

    def set_ui_scale(self, scale: float) -> None:
        self._ui_scale = normalize_ui_scale(scale)
        s = self._ui_scale
        for sp in self.delta_spins:
            sp.setFixedWidth(max(72, round(82 * s)))
        self.combo_rot_axis.setFixedWidth(max(60, round(68 * s)))
        self.spin_rot_angle.setFixedWidth(max(78, round(88 * s)))
        self.entry_element.setFixedWidth(max(46, round(52 * s)))
        for b in self.element_buttons.values():
            b.setMinimumWidth(max(28, round(30 * s)))
        self.adjustSize()

    # -- UI handlers --

    def _set_mode_from_ui(self, mode: str) -> None:
        if mode == self._mode:
            return
        self.set_gizmo_mode(mode)
        self.gizmo_mode_changed.emit(self._mode)

    def _set_element_from_ui(self, symbol: str) -> None:
        self.set_element(symbol)
        self.element_changed.emit(self._element)

    def _on_element_text_committed(self) -> None:
        text = self.entry_element.text().strip()
        sym = normalize_element(text)
        if sym is None:
            if text:
                self.element_rejected.emit(text)
            self._sync_element_ui()
            return
        if sym != self._element:
            self._set_element_from_ui(sym)
        else:
            self._sync_element_ui()

    def _set_action_from_ui(self, action: str) -> None:
        self.set_action(action)
        self.action_changed.emit(self._action)

    def _sync_element_ui(self) -> None:
        for sym, b in self.element_buttons.items():
            b.setChecked(sym == self._element)
        if self.entry_element.text() != self._element:
            self.entry_element.setText(self._element)


class SelectionContextCard(QFrame):
    """Inspector card for the current selection: Focus · Substitute · Fix/Unfix · Delete."""

    focus_requested = Signal()
    substitute_requested = Signal()
    fix_requested = Signal()
    delete_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SelectionContextCard")
        self.setStyleSheet(
            f"QFrame#SelectionContextCard {{ background-color: {PALETTE['card']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 8px; }}"
            f"QLabel#SelectionContextTitle {{ color: {PALETTE['text']}; font-weight: 600; }}"
            f"QLabel#SelectionContextMeta {{ color: {PALETTE['text_muted']}; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 8)
        lay.setSpacing(5)
        head = QHBoxLayout()
        head.setSpacing(6)
        self.lbl_title = QLabel("")
        self.lbl_title.setObjectName("SelectionContextTitle")
        self.lbl_meta = QLabel("")
        self.lbl_meta.setObjectName("SelectionContextMeta")
        self.lbl_meta.setMinimumWidth(0)
        head.addWidget(self.lbl_title)
        head.addWidget(self.lbl_meta, 1)
        lay.addLayout(head)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.btn_focus = QPushButton("Focus")
        self.btn_focus.setToolTip("Frame the selection (F)")
        self.btn_substitute = QPushButton("Substitute")
        self.btn_fix = QPushButton("Fix")
        self.btn_delete = QPushButton("Delete")
        self.btn_delete.setToolTip("Delete the selected atoms (Del)")
        for b, sig in (
            (self.btn_focus, self.focus_requested),
            (self.btn_substitute, self.substitute_requested),
            (self.btn_fix, self.fix_requested),
            (self.btn_delete, self.delete_requested),
        ):
            b.setProperty("compact", "true")
            b.clicked.connect(sig.emit)
            row.addWidget(b, 1)
        lay.addLayout(row)
        self.hide()

    def set_context(
        self,
        n_selected: int,
        formula: str,
        *,
        element: str,
        all_fixed: bool,
        n_fixed: int,
        edit_block: str = "",
    ) -> None:
        """Refresh the labels; ``edit_block`` (a reason) disables the editing buttons."""
        self.setVisible(n_selected > 0)
        if n_selected <= 0:
            return
        self.lbl_title.setText(f"{n_selected} selected")
        meta = formula
        if n_fixed:
            meta += f" · {n_fixed} fixed"
        self.lbl_meta.setText(meta)
        self.btn_substitute.setText(f"→ {element}")
        self.btn_substitute.setToolTip(f"Substitute the selected atoms with {element} (Build element, Ctrl+E)")
        self.btn_fix.setText("Unfix" if all_fixed else "Fix")
        self.btn_fix.setToolTip(
            "Release the fixed constraint" if all_fixed else "Fix the selected atoms on all axes (Selective dynamics F F F)"
        )
        self.btn_delete.setToolTip("Delete the selected atoms (Del)")
        editable = not edit_block
        for b in (self.btn_substitute, self.btn_fix, self.btn_delete):
            b.setEnabled(editable)
            if not editable:
                b.setToolTip(edit_block)
