"""Editing chrome for the G Move / B Build tools: the EDITING chip, the floating Tool Options pill,
and the Selection Context Card in the inspector.

All borders are solid hex colors (no translucent borders on rounded widgets).
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QCompleter,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.core.edit_tools import BUILD_ACTIONS, QUICK_ELEMENTS, ROTATE_AXES, normalize_element

from .theme import PALETTE, normalize_ui_scale
from .widgets import CollapsibleSection, StyledComboBox, StyledDoubleSpinBox, StyledSpinBox

CAP_H_TIP = "Preview H on the open valences of the selected atoms; metal-bound atoms are skipped (Enter accepts)"
AMBER_TEXT = "#D9A85E"
AMBER_BORDER = "#7A5F35"
CHIP_BG = "#16252A"
EXPORT_SCRIPT_LABEL = "Export Edit Journal as ASE Script (.py)..."
NO_EDITS_TIP = "Make at least one structure edit first"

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
    export_script_requested = Signal()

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
        menu.setToolTipsVisible(True)
        info = menu.addAction(self._summary or "No edits yet")
        info.setEnabled(False)
        menu.addSeparator()
        act_undo = menu.addAction("Undo Last Edit", self.undo_last_requested.emit)
        act_undo.setEnabled(self._can_undo)
        act_revert = menu.addAction("Revert All Edits", self.revert_all_requested.emit)
        act_revert.setEnabled(self._can_revert)
        menu.addSeparator()
        act_script = menu.addAction(EXPORT_SCRIPT_LABEL, self.export_script_requested.emit)
        # The journal is non-empty exactly when there is something to revert
        act_script.setEnabled(self._can_revert)
        act_script.setToolTip("" if self._can_revert else NO_EDITS_TIP)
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
    cap_h_requested = Signal()
    fragment_requested = Signal()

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
        from ase.data import chemical_symbols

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
        brow3 = QHBoxLayout()
        brow3.setSpacing(3)
        self.btn_cap_h = _ghost("Cap H", "Preview H on the open valences of the selected atoms (Enter accepts)")
        self.btn_cap_h.clicked.connect(self.cap_h_requested.emit)
        brow3.addWidget(self.btn_cap_h)
        self.btn_fragment = _ghost("Fragment…", "Molecular Builder: graft, place or adsorb a library fragment")
        self.btn_fragment.clicked.connect(self.fragment_requested.emit)
        brow3.addWidget(self.btn_fragment)
        brow3.addStretch(1)
        bv.addLayout(brow3)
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
    """Inspector card for the current selection: Focus · Substitute · Fix/Unfix · Cap H · Delete."""

    focus_requested = Signal()
    substitute_requested = Signal()
    fix_requested = Signal()
    delete_requested = Signal()
    cap_h_requested = Signal()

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
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(4)
        self.btn_focus = QPushButton("Focus")
        self.btn_focus.setToolTip("Frame the selection (F)")
        self.btn_substitute = QPushButton("Substitute")
        self.btn_fix = QPushButton("Fix")
        self.btn_delete = QPushButton("Delete")
        self.btn_delete.setToolTip("Delete the selected atoms (Del)")
        self.btn_cap_h = QPushButton("Cap H")
        self.btn_cap_h.setToolTip(CAP_H_TIP)
        specs = (
            (self.btn_focus, self.focus_requested, 0, 0),
            (self.btn_substitute, self.substitute_requested, 0, 1),
            (self.btn_fix, self.fix_requested, 0, 2),
            (self.btn_cap_h, self.cap_h_requested, 1, 0),
            (self.btn_delete, self.delete_requested, 1, 1),
        )
        for b, sig, r, c in specs:
            b.setProperty("compact", "true")
            _shrinkable(b)
            b.clicked.connect(sig.emit)
            grid.addWidget(b, r, c)
        for col in range(3):
            grid.setColumnStretch(col, 1)
        lay.addLayout(grid)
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
        self.btn_cap_h.setToolTip(CAP_H_TIP)
        editable = not edit_block
        for b in (self.btn_substitute, self.btn_fix, self.btn_cap_h, self.btn_delete):
            b.setEnabled(editable)
            if not editable:
                b.setToolTip(edit_block)


def _shrinkable(w: QWidget) -> QWidget:
    """Let a control give up width in a narrow inspector instead of forcing horizontal overflow."""
    w.setMinimumWidth(0)
    w.setSizePolicy(QSizePolicy.Policy.Ignored, w.sizePolicy().verticalPolicy())
    return w


def _int_spin(lo: int, hi: int, value: int, tip: str = "") -> StyledSpinBox:
    sp = StyledSpinBox()
    sp.setRange(lo, hi)
    sp.setValue(value)
    sp.setProperty("compact", "true")
    sp.setKeyboardTracking(False)
    if tip:
        sp.setToolTip(tip)
    return _shrinkable(sp)


def _float_spin(lo: float, hi: float, value: float, step: float, decimals: int, suffix: str = "") -> StyledDoubleSpinBox:
    sp = StyledDoubleSpinBox()
    sp.setRange(lo, hi)
    sp.setSingleStep(step)
    sp.setDecimals(decimals)
    sp.setValue(value)
    if suffix:
        sp.setSuffix(suffix)
    sp.setProperty("compact", "true")
    sp.setKeyboardTracking(False)
    return _shrinkable(sp)


def _action_button(text: str, tip: str, *, tonal: bool = True) -> QPushButton:
    btn = QPushButton(text)
    btn.setProperty("tonal" if tonal else "ghost", "true")
    btn.setProperty("compact", "true")
    btn.setToolTip(tip)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return _shrinkable(btn)


class BuildOperationsPanel(QWidget):
    """Structure lens controls for destructive unit-cell edits (each one journaled and undoable).

    Emits plain parameter dicts; the window turns them into L1 edit ops. Unlike Display Boundary,
    these change the cell and atoms that are saved and exported.
    """

    supercell_requested = Signal(object)  # {"reps": [na, nb, nc]} or {"matrix": 3x3}
    cleave_requested = Signal(object)  # {"hkl", "layers", "vacuum"}
    element_slab_requested = Signal(object)  # params dict for build_element_slab
    bulk_cleave_requested = Signal(object)  # params dict for cleave_custom_bulk_slab
    bulk_analyze_active_requested = Signal()
    bulk_browse_requested = Signal()
    bulk_custom_hkl_requested = Signal(object)  # (h, k, l)
    slab_preview_requested = Signal(str, object)  # ("element" | "bulk", params)
    vacuum_requested = Signal(object)  # {"axis", "vacuum", "center"}
    transform_requested = Signal(object)  # {"mode", ...}
    fix_selected_requested = Signal()
    unfix_selected_requested = Signal()
    fix_bottom_requested = Signal(int)
    fix_z_band_requested = Signal(float)
    clear_fixed_requested = Signal()
    show_fixed_markers_toggled = Signal(bool)
    export_script_requested = Signal()

    SUPERCELL_TIP = "Modifies unit cell & atoms (undoable) – distinct from Display Boundary"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("BuildOperationsPanel")
        self.setMinimumWidth(0)
        self.setStyleSheet(
            f"QLabel#BuildOpsCaption {{ color: {PALETTE['text_muted']}; }}"
            f"QLabel#BuildOpsGroup {{ color: {PALETTE['text']}; font-weight: 600; }}"
            f"QLabel#BuildOpsBadge {{ color: {PALETTE['accent_text']}; background-color: {CHIP_BG}; "
            f"border: 1px solid {PALETTE['border_accent']}; border-radius: 8px; padding: 1px 7px; }}"
            f"QLabel#BuildOpsBadge[empty=\"true\"] {{ color: {PALETTE['text_muted']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; }}"
        )
        self._block_reason = ""
        self._n_selected = 0
        self._has_journal = False
        self._has_cell = True
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # ---- 1. Slab Builder (Element Slab + Bulk / Oxide Cleave) ----
        self.sec_slab_builder = CollapsibleSection("Slab Builder", expanded=False, parent=self)
        from .slab_widgets import SlabBuilderWidget

        sb = SlabBuilderWidget(self)
        self.slab_builder = sb
        self.spin_hkl = sb.spin_hkl
        self.spin_layers = sb.spin_layers
        self.spin_cleave_vacuum = sb.spin_cleave_vacuum
        self.btn_cleave = sb.btn_cleave
        sb.cleave_requested.connect(self.cleave_requested.emit)
        sb.element_slab_requested.connect(self.element_slab_requested.emit)
        sb.bulk_cleave_requested.connect(self.bulk_cleave_requested.emit)
        sb.bulk_analyze_active_requested.connect(self.bulk_analyze_active_requested.emit)
        sb.bulk_browse_requested.connect(self.bulk_browse_requested.emit)
        sb.bulk_custom_hkl_requested.connect(self.bulk_custom_hkl_requested.emit)
        sb.preview_requested.connect(self.slab_preview_requested.emit)
        self.sec_slab_builder.body_layout.addWidget(sb)
        root.addWidget(self.sec_slab_builder)

        # ---- 2. Make Supercell ----
        self.sec_supercell_ops = CollapsibleSection("Make Supercell", expanded=False, parent=self)
        sc_lay = self.sec_supercell_ops.body_layout
        sc_head = QHBoxLayout()
        sc_head.setSpacing(6)
        sc_head.addWidget(self._caption("Unit-cell expansion (L1 layer)"))
        sc_head.addStretch(1)
        self.btn_matrix = _ghost("Matrix", "Use a full 3×3 integer transformation matrix", checkable=True)
        sc_head.addWidget(self.btn_matrix)
        sc_lay.addLayout(sc_head)
        rep_row = QHBoxLayout()
        rep_row.setSpacing(4)
        self.spin_reps = [_int_spin(1, 20, v, f"Repeats along {ax}") for v, ax in zip((2, 1, 1), "abc")]
        for ax, sp in zip("abc", self.spin_reps):
            rep_row.addWidget(self._caption(ax))
            rep_row.addWidget(sp, 1)
        sc_lay.addLayout(rep_row)
        self.matrix_box = QWidget(self)
        mgrid = QGridLayout(self.matrix_box)
        mgrid.setContentsMargins(0, 0, 0, 0)
        mgrid.setHorizontalSpacing(4)
        mgrid.setVerticalSpacing(3)
        self.matrix_spins: list[list[StyledSpinBox]] = []
        for i in range(3):
            row_spins = []
            for j in range(3):
                sp = _int_spin(-20, 20, 1 if i == j else 0, f"Row {'abc'[i]}′, column {'abc'[j]}")
                mgrid.addWidget(sp, i, j)
                row_spins.append(sp)
            self.matrix_spins.append(row_spins)
        self.matrix_box.setVisible(False)
        self.btn_matrix.toggled.connect(self.matrix_box.setVisible)
        sc_lay.addWidget(self.matrix_box)
        self.btn_supercell = _action_button("Apply Supercell", self.SUPERCELL_TIP)
        self.btn_supercell.clicked.connect(lambda: self.supercell_requested.emit(self.supercell_params()))
        sc_lay.addWidget(self.btn_supercell)
        root.addWidget(self.sec_supercell_ops)

        # ---- 3. Vacuum & Cell Transform ----
        self.sec_cell_transform = CollapsibleSection("Vacuum & Cell Transform", expanded=False, parent=self)
        ct_lay = self.sec_cell_transform.body_layout
        ct_lay.addWidget(self._group_label("Add Vacuum"))
        vac_row = QHBoxLayout()
        vac_row.setSpacing(4)
        self.combo_vacuum_axis = StyledComboBox()
        self.combo_vacuum_axis.addItems(["a", "b", "c"])
        self.combo_vacuum_axis.setCurrentText("c")
        self.combo_vacuum_axis.setToolTip("Cell vector to lengthen")
        _shrinkable(self.combo_vacuum_axis)
        self.spin_vacuum = _float_spin(0.1, 100.0, 10.0, 1.0, 1, " Å")
        self.spin_vacuum.setToolTip("Vacuum thickness added along the axis")
        self.chk_vacuum_center = QCheckBox("Center")
        self.chk_vacuum_center.setChecked(True)
        self.chk_vacuum_center.setToolTip("Center the atoms in the enlarged cell")
        vac_row.addWidget(self.combo_vacuum_axis, 1)
        vac_row.addWidget(self.spin_vacuum, 1)
        vac_row.addWidget(self.chk_vacuum_center)
        ct_lay.addLayout(vac_row)
        self.btn_vacuum = _action_button("Add Vacuum", "Lengthen the cell along the axis (undoable)")
        self.btn_vacuum.clicked.connect(lambda: self.vacuum_requested.emit(self.vacuum_params()))
        ct_lay.addWidget(self.btn_vacuum)

        ct_lay.addWidget(self._group_label("Cell Transform"))
        tf_row = QHBoxLayout()
        tf_row.setSpacing(4)
        self.btn_center = _action_button("Center", "Move the atoms to the middle of the cell", tonal=False)
        self.btn_wrap = _action_button("Wrap", "Wrap atoms back into the cell along periodic axes", tonal=False)
        self.btn_niggli = _action_button("Niggli", "Niggli-reduce the cell (needs full periodicity)", tonal=False)
        for b, mode in ((self.btn_center, "center"), (self.btn_wrap, "wrap"), (self.btn_niggli, "niggli")):
            b.clicked.connect(lambda _c=False, m=mode: self.transform_requested.emit({"mode": m}))
            tf_row.addWidget(b, 1)
        ct_lay.addLayout(tf_row)
        sc_row = QHBoxLayout()
        sc_row.setSpacing(4)
        self.spin_scale = _float_spin(0.5, 2.0, 1.0, 0.01, 4)
        self.spin_scale.setToolTip("Uniform scale factor for the cell vectors")
        self.btn_scale = _action_button("Scale", "Scale the cell by this factor (undoable)", tonal=False)
        self.btn_scale.clicked.connect(lambda: self.transform_requested.emit(self.scale_params()))
        sc_row.addWidget(self.spin_scale, 2)
        sc_row.addWidget(self.btn_scale, 1)
        ct_lay.addLayout(sc_row)
        self.chk_scale_atoms = QCheckBox("Scale atoms with cell")
        self.chk_scale_atoms.setChecked(True)
        self.chk_scale_atoms.setToolTip("Keep fractional coordinates (atoms follow the cell)")
        ct_lay.addWidget(self.chk_scale_atoms)
        root.addWidget(self.sec_cell_transform)

        # ---- 4. Constraints (Fixed Atoms) ----
        self.sec_constraints = CollapsibleSection("Constraints (Fixed Atoms)", expanded=False, parent=self)
        con_lay = self.sec_constraints.body_layout
        head = QHBoxLayout()
        head.setSpacing(6)
        self.lbl_sd_caption = self._caption("Selective dynamics (F=fixed, T=free)")
        _shrinkable(self.lbl_sd_caption)
        head.addWidget(self.lbl_sd_caption, 1)
        self.lbl_fixed = QLabel("None fixed")
        self.lbl_fixed.setObjectName("BuildOpsBadge")
        self.lbl_fixed.setProperty("empty", "true")
        self.lbl_fixed.setToolTip("Atoms with a fixed constraint (POSCAR Selective dynamics F/T)")
        head.addWidget(self.lbl_fixed)
        con_lay.addLayout(head)

        axes_row = QHBoxLayout()
        axes_row.setSpacing(4)
        self.chk_fix_a = QCheckBox("a: F")
        self.chk_fix_b = QCheckBox("b: F")
        self.chk_fix_c = QCheckBox("c: F")
        self._axis_tf_checks = (self.chk_fix_a, self.chk_fix_b, self.chk_fix_c)
        for ax_idx, chk in enumerate(self._axis_tf_checks):
            chk.setChecked(True)
            _shrinkable(chk)
            chk.setToolTip(
                f"Axis {'abc'[ax_idx]} Selective dynamics polarity: checked = F (fixed), unchecked = T (free)"
            )
            chk.toggled.connect(lambda _c=False, i=ax_idx: self._refresh_axis_tf_labels())
            axes_row.addWidget(chk, 1)
        con_lay.addLayout(axes_row)

        sel_row = QHBoxLayout()
        sel_row.setSpacing(4)
        self.btn_fix_sel = _action_button("Fix Selected", "Apply the a/b/c F/T mask to the selected atoms", tonal=False)
        self.btn_unfix_sel = _action_button("Unfix Selected", "Release the selected atoms (T T T)", tonal=False)
        self.btn_fix_sel.clicked.connect(self.fix_selected_requested.emit)
        self.btn_unfix_sel.clicked.connect(self.unfix_selected_requested.emit)
        sel_row.addWidget(self.btn_fix_sel, 1)
        sel_row.addWidget(self.btn_unfix_sel, 1)
        con_lay.addLayout(sel_row)
        bot_row = QHBoxLayout()
        bot_row.setSpacing(4)
        self.spin_bottom_layers = _int_spin(1, 30, 2, "Layers counted from the bottom along c")
        self.btn_fix_bottom = _action_button("Fix Bottom N Layers", "Fix every atom in the lowest N layers along c (F F F)")
        self.btn_fix_bottom.clicked.connect(lambda: self.fix_bottom_requested.emit(int(self.spin_bottom_layers.value())))
        bot_row.addWidget(self._caption("N"))
        bot_row.addWidget(self.spin_bottom_layers, 1)
        bot_row.addWidget(self.btn_fix_bottom, 3)
        con_lay.addLayout(bot_row)

        zband_row = QHBoxLayout()
        zband_row.setSpacing(4)
        self._z_band_range = (0.0, 20.0)
        self.slider_z_band = QSlider(Qt.Orientation.Horizontal)
        self.slider_z_band.setRange(0, 1000)
        self.slider_z_band.setValue(250)
        self.slider_z_band.setToolTip("Slide z_cut threshold to freeze slab atoms with z <= z_cut")
        _shrinkable(self.slider_z_band)
        self.spin_z_band_max = _float_spin(-500.0, 500.0, 5.0, 0.2, 2, " Å")
        self.spin_z_band_max.setToolTip("Maximum z coordinate (Å) frozen by Fix z <= z_cut")
        self.btn_fix_z_band = _action_button("Fix z ≤ cut", "Fix all atoms with z <= z_cut (F F F)")
        self.slider_z_band.valueChanged.connect(self._on_z_band_slider_changed)
        self.spin_z_band_max.valueChanged.connect(self._on_z_band_spin_changed)
        self.btn_fix_z_band.clicked.connect(lambda: self.fix_z_band_requested.emit(float(self.spin_z_band_max.value())))
        zband_row.addWidget(self._caption("z≤"))
        zband_row.addWidget(self.slider_z_band, 2)
        zband_row.addWidget(self.spin_z_band_max, 2)
        zband_row.addWidget(self.btn_fix_z_band, 2)
        con_lay.addLayout(zband_row)

        self.btn_clear_fixed = _action_button("Clear All Fixed", "Release every fixed atom", tonal=False)
        self.btn_clear_fixed.clicked.connect(self.clear_fixed_requested.emit)
        con_lay.addWidget(self.btn_clear_fixed)
        self.chk_show_fixed_markers = QCheckBox("Show lock markers")
        self.chk_show_fixed_markers.setChecked(True)
        self.chk_show_fixed_markers.setToolTip("Show or hide constraint badges on fixed atoms in the 3D viewport")
        _shrinkable(self.chk_show_fixed_markers)
        self.chk_show_fixed_markers.toggled.connect(self.show_fixed_markers_toggled.emit)
        con_lay.addWidget(self.chk_show_fixed_markers)
        root.addWidget(self.sec_constraints)

        # ---- Footer ----
        self.btn_export_script = _action_button(
            "Export Edit Script (.py)...", "Write the edit journal as a runnable ASE script", tonal=False
        )
        self.btn_export_script.clicked.connect(self.export_script_requested.emit)
        root.addWidget(self.btn_export_script)

        self._cell_buttons = (
            self.btn_supercell,
            self.btn_vacuum,
            self.btn_center,
            self.btn_wrap,
            self.btn_niggli,
            self.btn_scale,
        )
        self._edit_buttons = (*self._cell_buttons, self.btn_fix_bottom, self.btn_fix_z_band)
        self._tips = {b: b.toolTip() for b in (*self._edit_buttons, self.btn_fix_sel, self.btn_unfix_sel, self.btn_clear_fixed)}
        self._n_fixed = 0
        self._refresh_axis_tf_labels()
        self._sync_enabled()

    @staticmethod
    def _group_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("BuildOpsGroup")
        return lbl

    @staticmethod
    def _caption(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("BuildOpsCaption")
        return lbl

    # -- params --

    def supercell_params(self) -> dict:
        if self.btn_matrix.isChecked():
            return {"matrix": [[int(sp.value()) for sp in row] for row in self.matrix_spins]}
        return {"reps": [int(sp.value()) for sp in self.spin_reps]}

    def cleave_params(self) -> dict:
        return self.slab_builder.cleave_params()

    def vacuum_params(self) -> dict:
        return {
            "axis": "abc".index(self.combo_vacuum_axis.currentText()),
            "vacuum": float(self.spin_vacuum.value()),
            "center": bool(self.chk_vacuum_center.isChecked()),
        }

    def scale_params(self) -> dict:
        return {"mode": "scale", "scale": float(self.spin_scale.value()), "scale_atoms": bool(self.chk_scale_atoms.isChecked())}

    def fixed_axes_mask(self) -> list[bool]:
        """Per-axis ``[fa_fixed, fb_fixed, fc_fixed]`` mask (``True`` = ``F`` fixed, ``False`` = ``T`` free)."""
        return [bool(chk.isChecked()) for chk in self._axis_tf_checks]

    def _refresh_axis_tf_labels(self) -> None:
        names = "abc" if getattr(self, "_has_cell", True) else "xyz"
        for ax, chk in zip(names, self._axis_tf_checks):
            chk.setText(f"{ax}: {'F' if chk.isChecked() else 'T'}")

    def set_z_bounds(self, z_min: float, z_max: float) -> None:
        lo = float(z_min)
        hi = float(z_max)
        if hi <= lo + 1e-6:
            hi = lo + 1.0
        self._z_band_range = (lo, hi)
        self._sync_z_band_slider_from_spin(float(self.spin_z_band_max.value()))

    def _on_z_band_slider_changed(self, slider_val: int) -> None:
        lo, hi = self._z_band_range
        t = max(0.0, min(1.0, float(slider_val) / 1000.0))
        z_cut = lo + t * (hi - lo)
        self.spin_z_band_max.blockSignals(True)
        self.spin_z_band_max.setValue(z_cut)
        self.spin_z_band_max.blockSignals(False)

    def _on_z_band_spin_changed(self, z_cut: float) -> None:
        self._sync_z_band_slider_from_spin(float(z_cut))

    def _sync_z_band_slider_from_spin(self, z_cut: float) -> None:
        lo, hi = self._z_band_range
        span = max(1e-6, hi - lo)
        pos = max(0, min(1000, int(round(((z_cut - lo) / span) * 1000.0))))
        self.slider_z_band.blockSignals(True)
        self.slider_z_band.setValue(pos)
        self.slider_z_band.blockSignals(False)

    # -- state --

    @property
    def fixed_text(self) -> str:
        return self.lbl_fixed.text()

    def set_state(
        self,
        *,
        block_reason: str,
        n_fixed: int,
        n_selected: int,
        has_journal: bool,
        has_cell: bool = True,
    ) -> None:
        """Refresh the fixed badge and enabled states; ``block_reason`` disables every edit with that tooltip."""
        self._block_reason = block_reason
        self._n_selected = max(0, int(n_selected))
        self._has_journal = bool(has_journal)
        self._has_cell = bool(has_cell)
        self._n_fixed = max(0, int(n_fixed))
        self.lbl_fixed.setText(f"{self._n_fixed} fixed" if self._n_fixed else "None fixed")
        want = "false" if self._n_fixed else "true"
        if self.lbl_fixed.property("empty") != want:
            self.lbl_fixed.setProperty("empty", want)
            self.lbl_fixed.style().unpolish(self.lbl_fixed)
            self.lbl_fixed.style().polish(self.lbl_fixed)
        self._refresh_axis_tf_labels()
        self._sync_enabled()

    def _sync_enabled(self) -> None:
        blocked = bool(self._block_reason)
        cell_tip = "Requires a periodic cell"
        for b in self._edit_buttons:
            needs_cell = b in self._cell_buttons
            if blocked:
                b.setEnabled(False)
                b.setToolTip(self._block_reason)
            elif needs_cell and not self._has_cell:
                b.setEnabled(False)
                b.setToolTip(cell_tip)
            else:
                b.setEnabled(True)
                b.setToolTip(self._tips[b])
        for b, ok, why in (
            (self.btn_fix_sel, self._n_selected > 0, "Select atoms to fix"),
            (self.btn_unfix_sel, self._n_selected > 0, "Select atoms to unfix"),
            (self.btn_clear_fixed, self._n_fixed > 0, "No fixed atoms"),
        ):
            b.setEnabled(not blocked and ok)
            b.setToolTip(self._block_reason or (self._tips[b] if ok else why))
        self.slab_builder.set_bulk_enabled(
            enabled=(not blocked and self._has_cell),
            tooltip=self._block_reason or cell_tip,
        )
        self.btn_export_script.setEnabled(self._has_journal)
        self.btn_export_script.setToolTip(
            "Write the edit journal as a runnable ASE script" if self._has_journal else NO_EDITS_TIP
        )
