"""Structure-lens crystallography widgets: Symmetry & Wyckoff, Lattice Planes (hkl), and the
``Align [uvw] / ⊥(hkl)`` camera popover.

Pure views: they emit plain dicts/ints and the window (``CrystallographyControllerMixin``) owns all
state, undo and rendering. Nothing here imports spglib, ase or scipy. Borders are solid hex colors,
and only rounded widgets carry them.
"""

from __future__ import annotations

from typing import Any, Sequence

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.core.crystallography import (
    DEFAULT_LATTICE_PLANE_ALPHA,
    DEFAULT_LATTICE_PLANE_OFFSET,
    LATTICE_PLANE_PALETTE,
    d_spacing,
    format_miller,
)

from .edit_widgets import CHIP_BG, _action_button, _float_spin, _int_spin, _shrinkable
from .theme import PALETTE
from .widgets import StyledComboBox

SYMPREC_CHOICES: tuple[tuple[str, float], ...] = (
    ("1e-4 Å", 1e-4),
    ("1e-3 Å", 1e-3),
    ("1e-2 Å", 1e-2),
    ("5e-2 Å", 5e-2),
    ("1e-1 Å", 1e-1),
)
DEFAULT_SYMPREC = 1e-2
UNAVAILABLE_NOTE = "Requires a periodic 3D crystal cell"
WYCKOFF_TABLE_MAX_H = 180

_PANEL_QSS = (
    f"QLabel#CrystCaption {{ color: {PALETTE['text_muted']}; }}"
    f"QLabel#CrystValue {{ color: {PALETTE['text']}; font-weight: 600; }}"
    f"QLabel#CrystNote {{ color: {PALETTE['text_muted']}; font-style: italic; }}"
    f"QLabel#CrystReadout {{ color: {PALETTE['accent_text']}; }}"
    f"QTableWidget#WyckoffTable {{ background-color: {PALETTE['well']}; color: {PALETTE['text']}; "
    f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 6px; gridline-color: {PALETTE['border_subtle']}; }}"
    f"QTableWidget#WyckoffTable::item:selected {{ background-color: {PALETTE['accent_pressed']}; color: {PALETTE['text']}; }}"
    f"QHeaderView::section {{ background-color: {PALETTE['card']}; color: {PALETTE['text_muted']}; "
    f"border: none; padding: 2px 4px; }}"
    f"QFrame#PlaneRow {{ background-color: {PALETTE['card']}; border: 1px solid {PALETTE['border_subtle']}; "
    f"border-radius: 7px; }}"
    f"QFrame#PlaneRow[hidden_plane=\"true\"] {{ border: 1px solid {PALETTE['border']}; }}"
    f"QLabel#PlaneTitle {{ color: {PALETTE['text']}; font-weight: 600; }}"
    f"QFrame#PlaneRow[hidden_plane=\"true\"] QLabel#PlaneTitle {{ color: {PALETTE['text_disabled']}; }}"
)


def _caption(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("CrystCaption")
    return lbl


def _compact_ghost(text: str, tip: str) -> QPushButton:
    btn = QPushButton(text)
    btn.setProperty("ghost", "true")
    btn.setProperty("compact", "true")
    btn.setFixedWidth(24)
    btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    btn.setToolTip(tip)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return btn


def format_frac(frac: Sequence[float]) -> str:
    return " ".join(f"{float(v):.3f}" for v in frac)


def plane_title(hkl: Sequence[int], d_value: float | None) -> str:
    """``(111) · 2.09 Å`` (``(111)`` alone when the spacing is unknown)."""
    sym = format_miller(hkl)
    return f"{sym} · {d_value:.2f} Å" if d_value is not None else sym


# ---------------------------------------------------------------------------
# Symmetry & Wyckoff
# ---------------------------------------------------------------------------


class SymmetryWyckoffPanel(QWidget):
    """Space group summary, symprec choice and the Wyckoff orbit table."""

    symprec_changed = Signal(float)
    orbit_selected = Signal(int)  # table row == SymmetryInfo.orbits index
    apply_labels_requested = Signal()
    standardize_requested = Signal(bool)  # to_primitive

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SymmetryWyckoffPanel")
        self.setMinimumWidth(0)
        self.setStyleSheet(_PANEL_QSS)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.summary = QWidget(self)
        grid = QGridLayout(self.summary)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(3)
        grid.setColumnStretch(1, 1)
        self.lbl_space_group = self._value_label()
        self.lbl_crystal_system = self._value_label()
        self.lbl_point_group = self._value_label()
        for r, (name, lbl) in enumerate(
            (
                ("Space Group", self.lbl_space_group),
                ("Crystal System", self.lbl_crystal_system),
                ("Point Group", self.lbl_point_group),
            )
        ):
            grid.addWidget(_caption(name), r, 0)
            grid.addWidget(lbl, r, 1)
        grid.addWidget(_caption("symprec"), 3, 0)
        self.combo_symprec = StyledComboBox()
        self.combo_symprec.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_symprec.setMinimumContentsLength(6)
        for text, val in SYMPREC_CHOICES:
            self.combo_symprec.addItem(text, val)
        self.combo_symprec.setCurrentIndex(self._symprec_index(DEFAULT_SYMPREC))
        self.combo_symprec.setToolTip("Distance tolerance for spglib (re-analyzes immediately)")
        _shrinkable(self.combo_symprec)
        self.combo_symprec.currentIndexChanged.connect(lambda _i: self.symprec_changed.emit(self.symprec()))
        grid.addWidget(self.combo_symprec, 3, 1)
        root.addWidget(self.summary)

        self.table_wyckoff = QTableWidget(0, 4, self)
        self.table_wyckoff.setObjectName("WyckoffTable")
        self.table_wyckoff.setHorizontalHeaderLabels(["Site", "Wyckoff", "Count", "Frac"])
        self.table_wyckoff.verticalHeader().setVisible(False)
        self.table_wyckoff.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table_wyckoff.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table_wyckoff.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table_wyckoff.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table_wyckoff.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.table_wyckoff.setWordWrap(False)
        self.table_wyckoff.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.table_wyckoff.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table_wyckoff.setToolTip("Click a row to select every atom of that orbit")
        hdr = self.table_wyckoff.horizontalHeader()
        hdr.setMinimumSectionSize(26)
        hdr.setStretchLastSection(True)
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table_wyckoff.setColumnWidth(0, 68)
        self.table_wyckoff.setColumnWidth(1, 52)
        self.table_wyckoff.setColumnWidth(2, 42)
        self.table_wyckoff.verticalHeader().setDefaultSectionSize(22)
        self.table_wyckoff.setMaximumHeight(WYCKOFF_TABLE_MAX_H)
        self.table_wyckoff.setMinimumWidth(0)
        self.table_wyckoff.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.table_wyckoff.cellClicked.connect(lambda row, _col: self.orbit_selected.emit(int(row)))
        root.addWidget(self.table_wyckoff)

        self.btn_apply_labels = _action_button(
            "Apply Wyckoff as Site Labels",
            "Label every atom by its Wyckoff orbit (e.g. Mn_4g): site colors, tooltips and the Atoms table follow (Ctrl+Z undoes)",
        )
        self.btn_apply_labels.clicked.connect(self.apply_labels_requested.emit)
        root.addWidget(self.btn_apply_labels)
        std_row = QHBoxLayout()
        std_row.setSpacing(4)
        self.btn_primitive = _action_button(
            "To Primitive", "Open the spglib primitive cell in a new tab (this document stays open)", tonal=False
        )
        self.btn_conventional = _action_button(
            "To Conventional",
            "Open the spglib standardized conventional cell in a new tab (this document stays open)",
            tonal=False,
        )
        self.btn_primitive.clicked.connect(lambda: self.standardize_requested.emit(True))
        self.btn_conventional.clicked.connect(lambda: self.standardize_requested.emit(False))
        std_row.addWidget(self.btn_primitive, 1)
        std_row.addWidget(self.btn_conventional, 1)
        root.addLayout(std_row)

        self.lbl_note = QLabel("")
        self.lbl_note.setObjectName("CrystNote")
        self.lbl_note.setWordWrap(True)
        _shrinkable(self.lbl_note)
        root.addWidget(self.lbl_note)
        self._action_buttons = (self.btn_apply_labels, self.btn_primitive, self.btn_conventional)
        self.set_unavailable(UNAVAILABLE_NOTE)

    @staticmethod
    def _value_label() -> QLabel:
        lbl = QLabel("—")
        lbl.setObjectName("CrystValue")
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        return _shrinkable(lbl)

    @staticmethod
    def _symprec_index(value: float) -> int:
        best = min(range(len(SYMPREC_CHOICES)), key=lambda i: abs(SYMPREC_CHOICES[i][1] - float(value)))
        return best

    def symprec(self) -> float:
        val = self.combo_symprec.currentData()
        return float(val) if val is not None else DEFAULT_SYMPREC

    def set_info(self, info: Any) -> None:
        """Show a ``SymmetryInfo`` result."""
        self.lbl_space_group.setText(f"{info.international} (#{int(info.number)})")
        self.lbl_space_group.setToolTip(f"Hall: {info.hall} · {int(info.n_operations)} symmetry operations")
        system = str(info.crystal_system or "")
        self.lbl_crystal_system.setText(system[:1].upper() + system[1:] if system else "—")
        self.lbl_point_group.setText(str(info.pointgroup or "—"))
        tbl = self.table_wyckoff
        tbl.setUpdatesEnabled(False)
        tbl.clearSelection()
        tbl.setRowCount(len(info.orbits))
        for r, orb in enumerate(info.orbits):
            frac = format_frac(orb.representative_frac)
            cells = (orb.label, orb.wyckoff, str(int(orb.count)), frac)
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c in (1, 2):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(
                    f"{orb.label}: {orb.element} on Wyckoff {orb.wyckoff}"
                    + (f" (site symmetry {orb.site_symmetry})" if orb.site_symmetry else "")
                    + f" · {int(orb.count)} atom{'s' if int(orb.count) != 1 else ''} · frac {frac}"
                )
                tbl.setItem(r, c, item)
        tbl.setUpdatesEnabled(True)
        self.summary.setVisible(True)
        tbl.setVisible(True)
        for b in self._action_buttons:
            b.setVisible(True)
            b.setEnabled(True)
        notes = list(getattr(info, "warnings", []) or [])
        self.lbl_note.setText(" ".join(notes))
        self.lbl_note.setVisible(bool(notes))

    def set_unavailable(self, note: str = UNAVAILABLE_NOTE) -> None:
        """Calm muted note instead of the summary (non-periodic, cell-less or multi-frame input)."""
        self.lbl_space_group.setText("—")
        self.lbl_crystal_system.setText("—")
        self.lbl_point_group.setText("—")
        self.table_wyckoff.setRowCount(0)
        self.summary.setVisible(False)
        self.table_wyckoff.setVisible(False)
        for b in self._action_buttons:
            b.setVisible(False)
        self.lbl_note.setText(note or UNAVAILABLE_NOTE)
        self.lbl_note.setVisible(True)


# ---------------------------------------------------------------------------
# Lattice planes
# ---------------------------------------------------------------------------


class _PlaneRow(QFrame):
    """One plane: visibility · ``(111) · 2.09 Å`` · ⊥ · × / offset · opacity · color swatch."""

    changed = Signal(object)  # partial spec dict
    align_clicked = Signal()
    remove_clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PlaneRow")
        self.setProperty("hidden_plane", "false")
        self.setMinimumWidth(0)
        self._color = LATTICE_PLANE_PALETTE[0]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(7, 4, 5, 5)
        lay.setSpacing(3)

        top = QHBoxLayout()
        top.setSpacing(4)
        self.chk_visible = QCheckBox(self)
        self.chk_visible.setChecked(True)
        self.chk_visible.setToolTip("Show this plane")
        self.chk_visible.toggled.connect(self._on_visible_toggled)
        self.lbl_title = QLabel("")
        self.lbl_title.setObjectName("PlaneTitle")
        _shrinkable(self.lbl_title)
        self.btn_align = _compact_ghost("⊥", "Look straight down onto this plane (camera along its normal)")
        self.btn_align.clicked.connect(self.align_clicked.emit)
        self.btn_remove = _compact_ghost("×", "Remove this plane")
        self.btn_remove.clicked.connect(self.remove_clicked.emit)
        top.addWidget(self.chk_visible)
        top.addWidget(self.lbl_title, 1)
        top.addWidget(self.btn_align)
        top.addWidget(self.btn_remove)
        lay.addLayout(top)

        bottom = QHBoxLayout()
        bottom.setSpacing(4)
        self.spin_offset = _float_spin(-5.0, 5.0, DEFAULT_LATTICE_PLANE_OFFSET, 0.05, 2)
        self.spin_offset.setToolTip("Distance from the cell origin in units of d (h·u + k·v + l·w = offset)")
        self.spin_offset.valueChanged.connect(lambda v: self.changed.emit({"offset": round(float(v), 4)}))
        self.spin_alpha = _int_spin(0, 100, round(DEFAULT_LATTICE_PLANE_ALPHA * 100), "Plane opacity")
        self.spin_alpha.setSuffix(" %")
        self.spin_alpha.valueChanged.connect(lambda v: self.changed.emit({"alpha": round(int(v) / 100.0, 3)}))
        self.btn_color = QPushButton(self)
        self.btn_color.setObjectName("PlaneSwatch")
        self.btn_color.setFixedSize(18, 18)
        self.btn_color.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_color.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_color.setToolTip("Click: next palette color · Right-click: custom color")
        self.btn_color.clicked.connect(self._cycle_color)
        self.btn_color.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.btn_color.customContextMenuRequested.connect(self._color_menu)
        bottom.addWidget(_caption("Offset"))
        bottom.addWidget(self.spin_offset, 3)
        bottom.addWidget(_caption("α"))
        bottom.addWidget(self.spin_alpha, 3)
        bottom.addWidget(self.btn_color)
        lay.addLayout(bottom)

    # -- state --

    def set_spec(self, spec: dict[str, Any], d_value: float | None) -> None:
        """Show ``spec`` without emitting ``changed``."""
        widgets = (self.chk_visible, self.spin_offset, self.spin_alpha)
        prev = [w.blockSignals(True) for w in widgets]
        try:
            self.chk_visible.setChecked(bool(spec.get("visible", True)))
            self.spin_offset.setValue(float(spec.get("offset", DEFAULT_LATTICE_PLANE_OFFSET)))
            self.spin_alpha.setValue(round(float(spec.get("alpha", DEFAULT_LATTICE_PLANE_ALPHA)) * 100))
        finally:
            for w, p in zip(widgets, prev):
                w.blockSignals(p)
        self.lbl_title.setText(plane_title(spec.get("hkl", (0, 0, 0)), d_value))
        label = str(spec.get("label") or "")
        self.lbl_title.setToolTip(label + (f" · d = {d_value:.4f} Å" if d_value is not None else ""))
        self._set_color(str(spec.get("color") or LATTICE_PLANE_PALETTE[0]))
        self._sync_hidden_look(bool(spec.get("visible", True)))

    def _set_color(self, hex_color: str) -> None:
        want = hex_color.upper()
        if want == self._color and self.btn_color.styleSheet():
            return
        self._color = want
        self.btn_color.setStyleSheet(
            f"QPushButton#PlaneSwatch {{ background-color: {self._color}; border: 1px solid {PALETTE['border_strong']}; "
            f"border-radius: 4px; padding: 0px; }}"
            f"QPushButton#PlaneSwatch:hover {{ border: 1px solid {PALETTE['accent_ring']}; }}"
        )

    def _sync_hidden_look(self, visible: bool) -> None:
        want = "false" if visible else "true"
        if self.property("hidden_plane") != want:
            self.setProperty("hidden_plane", want)
            for w in (self, self.lbl_title):
                w.style().unpolish(w)
                w.style().polish(w)

    # -- interaction --

    def _on_visible_toggled(self, checked: bool) -> None:
        self._sync_hidden_look(bool(checked))
        self.changed.emit({"visible": bool(checked)})

    def _cycle_color(self) -> None:
        pal = [c.upper() for c in LATTICE_PLANE_PALETTE]
        nxt = pal[(pal.index(self._color) + 1) % len(pal)] if self._color in pal else pal[0]
        self._set_color(nxt)
        self.changed.emit({"color": nxt})

    def _color_menu(self, pos: QPoint) -> None:
        menu = QMenu(self)
        menu.addAction("Custom Color...", self._pick_custom_color)
        menu.exec(self.btn_color.mapToGlobal(pos))

    def _pick_custom_color(self) -> None:
        col = QColorDialog.getColor(QColor(self._color), self, "Lattice Plane Color")
        if col.isValid():
            hex_c = col.name(QColor.NameFormat.HexRgb).upper()
            self._set_color(hex_c)
            self.changed.emit({"color": hex_c})


class LatticePlanesPanel(QWidget):
    """Quick-add ``(hkl)`` row with a live d-spacing readout, then one row per plane."""

    add_requested = Signal(object)  # {"hkl": [h, k, l], "offset": float}
    plane_changed = Signal(int, object)  # index, partial spec
    remove_requested = Signal(int)
    align_requested = Signal(int)
    align_popover_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LatticePlanesPanel")
        self.setMinimumWidth(0)
        self.setStyleSheet(_PANEL_QSS)
        self._cell: Any = None
        self._rows_sig: tuple[Any, ...] = ()
        self.rows: list[_PlaneRow] = []
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        hkl_row = QHBoxLayout()
        hkl_row.setSpacing(4)
        self.spin_h, self.spin_k, self.spin_l = (_int_spin(-9, 9, 1, f"Miller index {n}") for n in "hkl")
        for n, sp in zip("hkl", (self.spin_h, self.spin_k, self.spin_l)):
            hkl_row.addWidget(_caption(n))
            hkl_row.addWidget(sp, 1)
            sp.valueChanged.connect(self._update_d_readout)
        root.addLayout(hkl_row)

        add_row = QHBoxLayout()
        add_row.setSpacing(4)
        self.lbl_d = QLabel("d = —")
        self.lbl_d.setObjectName("CrystReadout")
        self.lbl_d.setToolTip("Interplanar spacing d_hkl of the unit cell")
        _shrinkable(self.lbl_d)
        self.spin_offset = _float_spin(-5.0, 5.0, DEFAULT_LATTICE_PLANE_OFFSET, 0.05, 2)
        self.spin_offset.setToolTip(
            "Distance from the cell origin in units of d: 1.00 puts (111) through the a, b and c corners "
            "(0.00 only touches the origin corner)"
        )
        self.btn_add = _action_button("+ Add", "Add this (hkl) plane (next palette color)")
        self.btn_add.clicked.connect(self._emit_add)
        add_row.addWidget(self.lbl_d, 3)
        add_row.addWidget(_caption("Offset"))
        add_row.addWidget(self.spin_offset, 2)
        add_row.addWidget(self.btn_add, 2)
        root.addLayout(add_row)

        self.rows_box = QWidget(self)
        self.rows_layout = QVBoxLayout(self.rows_box)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(4)
        root.addWidget(self.rows_box)

        self.lbl_empty = QLabel("No planes yet: pick (hkl) and press + Add.")
        self.lbl_empty.setObjectName("CrystNote")
        self.lbl_empty.setWordWrap(True)
        _shrinkable(self.lbl_empty)
        root.addWidget(self.lbl_empty)

        self.btn_align_view = _action_button(
            "Align View [uvw] / ⊥(hkl)...", "Point the camera along a lattice direction or a plane normal", tonal=False
        )
        self.btn_align_view.clicked.connect(self.align_popover_requested.emit)
        root.addWidget(self.btn_align_view)
        self._update_d_readout()
        self.set_cell(None)

    # -- quick add --

    def hkl(self) -> list[int]:
        return [int(self.spin_h.value()), int(self.spin_k.value()), int(self.spin_l.value())]

    def d_value(self, hkl: Sequence[int]) -> float | None:
        if self._cell is None or not any(int(v) for v in hkl):
            return None
        try:
            return d_spacing(self._cell, hkl)
        except ValueError:
            return None

    def _update_d_readout(self, *_args: Any) -> None:
        hkl = self.hkl()
        d_val = self.d_value(hkl)
        if not any(hkl):
            self.lbl_d.setText("Invalid (000)")
        elif d_val is None:
            self.lbl_d.setText("d = —")
        else:
            self.lbl_d.setText(f"d = {d_val:.2f} Å")
        self.btn_add.setEnabled(self._cell is not None and any(hkl))

    def _emit_add(self) -> None:
        hkl = self.hkl()
        if not any(hkl) or self._cell is None:
            return
        self.add_requested.emit({"hkl": hkl, "offset": round(float(self.spin_offset.value()), 4)})

    # -- state --

    def set_cell(self, cell: Any) -> None:
        """Unit cell (3x3) for the d readout; ``None`` disables adding (no periodic cell)."""
        self._cell = cell
        self._update_d_readout()
        self.btn_align_view.setEnabled(cell is not None)
        tip = "" if cell is not None else UNAVAILABLE_NOTE
        if cell is None:
            self.btn_add.setToolTip(UNAVAILABLE_NOTE)
            self.lbl_empty.setText(UNAVAILABLE_NOTE)
        else:
            self.btn_add.setToolTip("Add this (hkl) plane (next palette color)")
            self.lbl_empty.setText("No planes yet: pick (hkl) and press + Add.")
        self.btn_align_view.setToolTip(tip or "Point the camera along a lattice direction or a plane normal")

    def set_planes(self, planes: Sequence[dict[str, Any]]) -> None:
        """Show ``planes``; rows are rebuilt only when the plane count or Miller indices change."""
        sig = tuple(tuple(int(v) for v in p.get("hkl", ())) for p in planes)
        if sig != self._rows_sig or len(self.rows) != len(planes):
            for row in self.rows:
                self.rows_layout.removeWidget(row)
                row.hide()
                row.deleteLater()
            self.rows = []
            for k in range(len(planes)):
                row = _PlaneRow(self.rows_box)
                row.changed.connect(lambda ch, k=k: self.plane_changed.emit(k, dict(ch)))
                row.align_clicked.connect(lambda k=k: self.align_requested.emit(k))
                row.remove_clicked.connect(lambda k=k: self.remove_requested.emit(k))
                self.rows_layout.addWidget(row)
                self.rows.append(row)
            self._rows_sig = sig
        for row, spec in zip(self.rows, planes):
            row.set_spec(spec, self.d_value(spec.get("hkl", (0, 0, 0))))
        self.lbl_empty.setVisible(not planes)


# ---------------------------------------------------------------------------
# Align [uvw] / ⊥(hkl) popover
# ---------------------------------------------------------------------------


class AlignAxisPopover(QFrame):
    """Compact popup: Direction [uvw] | Plane ⊥(hkl), three integers and Align."""

    align_requested = Signal(object)  # {"kind": "uvw" | "hkl", "indices": [i, j, k]}

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("AlignPopover")
        self.setFixedWidth(248)
        self.setStyleSheet(
            f"QFrame#AlignPopover {{ background-color: {PALETTE['panel']}; border: 1px solid {PALETTE['border_strong']}; "
            f"border-radius: 10px; }}"
            f"QLabel#AlignTitle {{ color: {PALETTE['text']}; font-weight: 600; background: transparent; }}"
            f"QLabel#CrystCaption {{ color: {PALETTE['text_muted']}; background: transparent; }}"
            f"QLabel#AlignError {{ color: {PALETTE['danger']}; background: transparent; }}"
            f"QPushButton#AlignKind {{ background-color: {PALETTE['card']}; color: {PALETTE['text_muted']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 6px; padding: 3px 6px; }}"
            f"QPushButton#AlignKind:checked {{ background-color: {CHIP_BG}; color: {PALETTE['accent_text']}; "
            f"border: 1px solid {PALETTE['border_accent']}; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(7)
        title = QLabel("Align Camera")
        title.setObjectName("AlignTitle")
        lay.addWidget(title)

        kind_row = QHBoxLayout()
        kind_row.setSpacing(4)
        self.btn_uvw = QPushButton("Direction [uvw]")
        self.btn_hkl = QPushButton("Plane ⊥(hkl)")
        self._kind_group = QButtonGroup(self)
        self._kind_group.setExclusive(True)
        for b, tip in (
            (self.btn_uvw, "Look along the real-space direction u·a + v·b + w·c (zone axis)"),
            (self.btn_hkl, "Look along the plane normal h·a* + k·b* + l·c*, so (hkl) faces the camera"),
        ):
            b.setObjectName("AlignKind")
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self._kind_group.addButton(b)
            kind_row.addWidget(b, 1)
        self.btn_uvw.setChecked(True)
        self.btn_uvw.toggled.connect(self._sync_captions)
        lay.addLayout(kind_row)

        idx_row = QHBoxLayout()
        idx_row.setSpacing(4)
        self.spins = [_int_spin(-9, 9, v, "") for v in (0, 0, 1)]
        self._captions = [_caption(n) for n in "uvw"]
        for cap, sp in zip(self._captions, self.spins):
            idx_row.addWidget(cap)
            idx_row.addWidget(sp, 1)
            sp.valueChanged.connect(lambda _v: self.lbl_error.hide())
        lay.addLayout(idx_row)

        self.lbl_error = QLabel("")
        self.lbl_error.setObjectName("AlignError")
        self.lbl_error.setWordWrap(True)
        self.lbl_error.hide()
        lay.addWidget(self.lbl_error)

        self.btn_align = _action_button("Align", "Align the camera and fit the view (Ctrl+Z undoes)")
        self.btn_align.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.btn_align.clicked.connect(self._emit_align)
        lay.addWidget(self.btn_align)
        self._sync_captions()

    def kind(self) -> str:
        return "uvw" if self.btn_uvw.isChecked() else "hkl"

    def indices(self) -> list[int]:
        return [int(sp.value()) for sp in self.spins]

    def set_request(self, kind: str, indices: Sequence[int]) -> None:
        (self.btn_uvw if str(kind) == "uvw" else self.btn_hkl).setChecked(True)
        for sp, v in zip(self.spins, indices):
            sp.setValue(int(v))
        self._sync_captions()

    def _sync_captions(self, *_args: Any) -> None:
        names = "uvw" if self.kind() == "uvw" else "hkl"
        for cap, n, sp in zip(self._captions, names, self.spins):
            cap.setText(n)
            sp.setToolTip(f"{'Direction' if names == 'uvw' else 'Miller'} index {n}")
        self.lbl_error.hide()

    def _emit_align(self) -> None:
        idx = self.indices()
        if not any(idx):
            self.lbl_error.setText("[000] / (000) does not define an axis")
            self.lbl_error.show()
            return
        self.lbl_error.hide()
        self.align_requested.emit({"kind": self.kind(), "indices": idx})
        self.close()

    def popup_at(self, global_pos: QPoint) -> None:
        self.lbl_error.hide()
        self.adjustSize()
        pos = QPoint(global_pos)
        screen = QGuiApplication.screenAt(pos) or QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 4, min(pos.x(), avail.right() - self.width() - 4))
            y = max(avail.top() + 4, min(pos.y(), avail.bottom() - self.height() - 4))
            pos = QPoint(x, y)
        self.move(pos)
        self.show()
        self.raise_()
