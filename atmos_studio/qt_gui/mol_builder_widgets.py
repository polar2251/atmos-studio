"""Structure-lens Molecular Builder panel: fragment library (graft / place / adsorb / new tab), Smart
Cap H, SMILES → 3D and Quick Clean & Relax.

A pure view: it emits plain values and the window (``MolBuilderControllerMixin``) owns planning, the
L1 edit journal, undo and the background worker. The fragment list comes from the NumPy-only
``core.fragments`` library and is filled on first show. Nothing here imports ase, RDKit or torch.
Borders are solid hex colors; every combo box shrinks with ``AdjustToMinimumContentsLengthWithIcon``.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .edit_widgets import AMBER_BORDER, AMBER_TEXT, _action_button, _float_spin, _int_spin, _shrinkable
from .theme import PALETTE
from .widgets import StyledComboBox

FRAGMENT_CATEGORIES: tuple[tuple[str, str | None], ...] = (
    ("All", None),
    ("Molecules", "molecules"),
    ("Electrolytes", "electrolytes"),
    ("Catalysis", "catalysis"),
    ("Functional Groups", "functional_groups"),
)
ADSORPTION_SITES: tuple[str, ...] = ("top", "bridge", "fcc_hollow", "hcp_hollow", "hollow")
RELAX_BACKEND_CHOICES: tuple[tuple[str, str], ...] = (
    ("Declash (Built-in)", "declash"),
    ("RDKit MMFF94", "rdkit_mmff"),
    ("RDKit UFF", "rdkit_uff"),
    ("ASE EMT", "ase_emt"),
    ("MACE", "mace"),
    ("CHGNet", "chgnet"),
    ("SevenNet", "sevennet"),
    ("ORB", "orb"),
    ("UMA", "uma"),
)
RELAX_SCOPES: tuple[tuple[str, str], ...] = (("All free", "all"), ("Selected only", "selected"))
SMILES_PLACEHOLDER = "SMILES, e.g. CCO or C1=CC=CC=C1"
WARN_BG = "#1E1A13"

_PANEL_QSS = (
    f"QLabel#MolCaption {{ color: {PALETTE['text_muted']}; font-weight: 600; }}"
    f"QLabel#MolHint {{ color: {PALETTE['text_muted']}; }}"
    f"QLabel#MolStatus {{ color: {PALETTE['text_muted']}; }}"
    f"QLabel#MolStatus[warn=\"true\"] {{ color: {AMBER_TEXT}; }}"
    f"QLabel#MolChargeWarning {{ color: {AMBER_TEXT}; background-color: {WARN_BG}; "
    f"border: 1px solid {AMBER_BORDER}; border-radius: 6px; padding: 3px 6px; }}"
)


def _caption(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("MolCaption")
    lbl.setWordWrap(True)
    _shrinkable(lbl)
    return lbl


def _combo(min_chars: int, tip: str) -> StyledComboBox:
    combo = StyledComboBox()
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(min_chars)
    combo.setToolTip(tip)
    _shrinkable(combo)
    return combo


def _line_edit(placeholder: str, tip: str) -> QLineEdit:
    edit = QLineEdit()
    edit.setPlaceholderText(placeholder)
    edit.setClearButtonEnabled(True)
    edit.setToolTip(tip)
    edit.setProperty("compact", "true")
    _shrinkable(edit)
    return edit


def _row(*widgets: QWidget, stretch: tuple[int, ...] | None = None) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(4)
    for k, w in enumerate(widgets):
        row.addWidget(w, stretch[k] if stretch else 1)
    return row


def fragment_item_text(key: str, formula: str, name: str) -> str:
    """Combo text ``"<key> · <formula> · <name>"``."""
    return f"{key} · {formula} · {name}"


class MolecularBuilderPanel(QWidget):
    """Fragment library, Smart Cap H, SMILES → 3D and Quick Clean & Relax for the Structure lens."""

    graft_requested = Signal(str)  # fragment key
    place_requested = Signal(str)
    new_tab_requested = Signal(str)
    adsorb_requested = Signal(str, str, float)  # key, site kind, height (Å)
    cap_h_requested = Signal()
    smiles_insert_requested = Signal(str)
    smiles_tab_requested = Signal(str)
    relax_requested = Signal(object)  # {"backend", "scope", "fmax", "max_steps"}
    cancel_requested = Signal()
    worker_browse_requested = Signal()
    worker_probe_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MolecularBuilderPanel")
        self.setMinimumWidth(0)
        self.setStyleSheet(_PANEL_QSS)
        self._library_loaded = False
        self._block_reason = ""
        self._n_selected = 0
        self._has_cell = False
        self._busy = False
        self._tips: dict[QWidget, str] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # ---- Fragments & Adsorbates ----
        root.addWidget(_caption("Fragments & Adsorbates"))
        self.combo_category = _combo(6, "Fragment category")
        for text, cat in FRAGMENT_CATEGORIES:
            self.combo_category.addItem(text, cat)
        self.edit_search = _line_edit("Search", "Filter fragments by key, name, formula or alias (e.g. carbonate, PF6)")
        root.addLayout(_row(self.combo_category, self.edit_search))
        self.combo_fragment = _combo(10, "Library fragment: key · formula · name")
        root.addWidget(self.combo_fragment)
        self.lbl_charge_warning = QLabel("")
        self.lbl_charge_warning.setObjectName("MolChargeWarning")
        self.lbl_charge_warning.setWordWrap(True)
        _shrinkable(self.lbl_charge_warning)
        self.lbl_charge_warning.hide()
        root.addWidget(self.lbl_charge_warning)

        self.btn_graft = self._button("Graft", "Bond the fragment to the selected atom; a terminal H is replaced (one undo step)")
        self.btn_place = self._button("Place", "Put the fragment in open space next to the structure (one undo step)")
        self.btn_new_tab = self._button(
            "New Tab", "Open the fragment as a standalone molecule in a new document tab", tonal=False
        )
        root.addLayout(_row(self.btn_graft, self.btn_place, self.btn_new_tab))

        self.combo_site = _combo(6, "Adsorption site on the outermost substrate layer")
        for kind in ADSORPTION_SITES:
            self.combo_site.addItem(kind, kind)
        self.lbl_height = QLabel("h (Å)")
        self.lbl_height.setObjectName("MolHint")
        self.spin_height = _float_spin(0.5, 6.0, 2.0, 0.1, 2)
        self.spin_height.setToolTip("Height of the binding atom above the site plane (Å)")
        self.btn_adsorb = self._button("Adsorb", "Place the fragment on the least crowded site of this kind (one undo step)")
        site_row = QHBoxLayout()
        site_row.setContentsMargins(0, 0, 0, 0)
        site_row.setSpacing(4)
        site_row.addWidget(self.combo_site, 3)
        site_row.addWidget(self.lbl_height)
        site_row.addWidget(self.spin_height, 2)
        site_row.addWidget(self.btn_adsorb, 2)
        root.addLayout(site_row)

        # ---- Smart Cap H ----
        root.addWidget(_caption("Smart Cap H"))
        self.btn_cap_h = self._button(
            "Cap H (Preview)",
            "Preview H on the open valences of the selected atoms (metal and metal-bound atoms are skipped); Enter accepts",
        )
        root.addWidget(self.btn_cap_h)

        # ---- SMILES → 3D ----
        root.addWidget(_caption("SMILES → 3D"))
        self.edit_smiles = _line_edit(SMILES_PLACEHOLDER, "Embedded with RDKit (ETKDG + MMFF94) in the worker Python")
        root.addWidget(self.edit_smiles)
        self.btn_smiles_insert = self._button("Insert", "Insert the 3D molecule into this structure (one undo step)")
        self.btn_smiles_tab = self._button("Tab", "Open the 3D molecule in a new document tab", tonal=False)
        root.addLayout(_row(self.btn_smiles_insert, self.btn_smiles_tab))

        # ---- Quick Clean & Relax ----
        root.addWidget(_caption("Quick Clean & Relax"))
        self.combo_backend = _combo(8, "Relaxation backend (all but Declash run in the worker Python)")
        for text, key in RELAX_BACKEND_CHOICES:
            self.combo_backend.addItem(text, key)
        self.combo_scope = _combo(6, "Which atoms may move; fixed atoms (Selective dynamics) never move")
        for text, key in RELAX_SCOPES:
            self.combo_scope.addItem(text, key)
        root.addLayout(_row(self.combo_backend, self.combo_scope, stretch=(3, 2)))

        params = QGridLayout()
        params.setContentsMargins(0, 0, 0, 0)
        params.setHorizontalSpacing(4)
        params.setVerticalSpacing(4)
        lbl_fmax = QLabel("fmax")
        lbl_fmax.setObjectName("MolHint")
        lbl_fmax.setToolTip("Force convergence threshold (eV/Å)")
        self.spin_fmax = _float_spin(0.001, 5.0, 0.05, 0.01, 3)
        self.spin_fmax.setToolTip("Force convergence threshold (eV/Å)")
        lbl_steps = QLabel("Steps")
        lbl_steps.setObjectName("MolHint")
        self.spin_steps = _int_spin(1, 100000, 80, "Maximum optimizer steps")
        params.addWidget(lbl_fmax, 0, 0)
        params.addWidget(self.spin_fmax, 0, 1)
        params.addWidget(lbl_steps, 0, 2)
        params.addWidget(self.spin_steps, 0, 3)
        params.setColumnStretch(1, 1)
        params.setColumnStretch(3, 1)
        root.addLayout(params)

        self.btn_worker_toggle = QPushButton("Worker Python ▸")
        self.btn_worker_toggle.setProperty("ghost", "true")
        self.btn_worker_toggle.setProperty("compact", "true")
        self.btn_worker_toggle.setCheckable(True)
        self.btn_worker_toggle.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_worker_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_worker_toggle.setToolTip("Interpreter with RDKit / ASE / MLIP packages (empty: the Python running ATMOS)")
        _shrinkable(self.btn_worker_toggle)
        self.btn_worker_toggle.toggled.connect(self._on_worker_toggled)
        root.addWidget(self.btn_worker_toggle)
        self.worker_box = QWidget(self)
        wl = QHBoxLayout(self.worker_box)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.setSpacing(4)
        self.edit_worker_python = _line_edit("Python running ATMOS", "Path to python.exe of a conda / venv environment")
        self.btn_worker_browse = self._button("Browse", "Choose the worker python executable", tonal=False)
        self.btn_worker_probe = self._button("Probe", "List the backends this Python can run", tonal=False)
        wl.addWidget(self.edit_worker_python, 3)
        wl.addWidget(self.btn_worker_browse, 1)
        wl.addWidget(self.btn_worker_probe, 1)
        self.worker_box.hide()
        root.addWidget(self.worker_box)

        self.lbl_relax_status = QLabel("")
        self.lbl_relax_status.setObjectName("MolStatus")
        self.lbl_relax_status.setWordWrap(True)
        _shrinkable(self.lbl_relax_status)  # a long path or package name must not widen the lens
        self.lbl_relax_status.setProperty("warn", "false")
        self.lbl_relax_status.hide()
        root.addWidget(self.lbl_relax_status)

        self.btn_run = self._button("Run", "Relax with the chosen backend; the result is one undo step")
        self.btn_cancel = self._button("Cancel", "Stop the running worker; the structure stays unchanged", tonal=False)
        self.btn_cancel.hide()
        root.addLayout(_row(self.btn_run, self.btn_cancel))

        # ---- wiring ----
        self.combo_category.currentIndexChanged.connect(lambda _i: self._refill_fragments())
        self.edit_search.textChanged.connect(lambda _t: self._refill_fragments())
        self.combo_fragment.currentIndexChanged.connect(lambda _i: self._sync_charge_warning())
        self.btn_graft.clicked.connect(lambda: self._emit_fragment(self.graft_requested))
        self.btn_place.clicked.connect(lambda: self._emit_fragment(self.place_requested))
        self.btn_new_tab.clicked.connect(lambda: self._emit_fragment(self.new_tab_requested))
        self.btn_adsorb.clicked.connect(self._emit_adsorb)
        self.btn_cap_h.clicked.connect(self.cap_h_requested.emit)
        self.btn_smiles_insert.clicked.connect(lambda: self._emit_smiles(self.smiles_insert_requested))
        self.btn_smiles_tab.clicked.connect(lambda: self._emit_smiles(self.smiles_tab_requested))
        self.edit_smiles.returnPressed.connect(lambda: self._emit_smiles(self.smiles_insert_requested))
        self.btn_run.clicked.connect(lambda: self.relax_requested.emit(self.relax_options()))
        self.btn_cancel.clicked.connect(self.cancel_requested.emit)
        self.btn_worker_browse.clicked.connect(self.worker_browse_requested.emit)
        self.btn_worker_probe.clicked.connect(self.worker_probe_requested.emit)
        self._sync_enabled()

    def _button(self, text: str, tip: str, *, tonal: bool = True) -> QPushButton:
        btn = _action_button(text, tip, tonal=tonal)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._tips[btn] = tip
        return btn

    # -- fragment library --

    def showEvent(self, event: Any) -> None:  # type: ignore[override]
        self.ensure_library()
        super().showEvent(event)

    def ensure_library(self) -> None:
        """Fill the fragment combo from ``core.fragments`` (once)."""
        if self._library_loaded:
            return
        self._library_loaded = True
        self._refill_fragments()

    def _refill_fragments(self) -> None:
        if not self._library_loaded:
            return
        from atmos_studio.core.fragments import list_fragments

        keep = self.current_fragment_key()
        frags = list_fragments(self.combo_category.currentData(), self.edit_search.text())
        combo = self.combo_fragment
        combo.blockSignals(True)
        combo.clear()
        for frag in frags:
            combo.addItem(fragment_item_text(frag.key, frag.formula, frag.name), frag.key)
            tip = frag.name + (f" ({frag.note})" if frag.note else "")
            combo.setItemData(combo.count() - 1, tip, Qt.ItemDataRole.ToolTipRole)
        k = combo.findData(keep) if keep else -1
        combo.setCurrentIndex(k if k >= 0 else (0 if combo.count() else -1))
        combo.blockSignals(False)
        self._sync_charge_warning()
        self._sync_enabled()

    def fragment_keys(self) -> list[str]:
        """Keys currently listed (after category / search filtering)."""
        return [str(self.combo_fragment.itemData(i)) for i in range(self.combo_fragment.count())]

    def current_fragment_key(self) -> str:
        data = self.combo_fragment.currentData()
        return str(data) if data else ""

    def set_fragment(self, key: str) -> bool:
        """Select ``key``, clearing the category / search filters when they hide it."""
        self.ensure_library()
        k = self.combo_fragment.findData(key)
        if k < 0:
            self.combo_category.blockSignals(True)
            self.combo_category.setCurrentIndex(0)
            self.combo_category.blockSignals(False)
            self.edit_search.blockSignals(True)
            self.edit_search.clear()
            self.edit_search.blockSignals(False)
            self._refill_fragments()
            k = self.combo_fragment.findData(key)
        if k < 0:
            return False
        self.combo_fragment.setCurrentIndex(k)
        return True

    def _sync_charge_warning(self) -> None:
        key = self.current_fragment_key()
        text = None
        if key:
            from atmos_studio.core.fragments import fragment_charge_warning

            text = fragment_charge_warning(key)
        self.lbl_charge_warning.setText(text or "")
        self.lbl_charge_warning.setVisible(bool(text))

    @property
    def charge_warning(self) -> str:
        return self.lbl_charge_warning.text() if not self.lbl_charge_warning.isHidden() else ""

    def _emit_fragment(self, signal: Any) -> None:
        key = self.current_fragment_key()
        if key:
            signal.emit(key)

    def _emit_adsorb(self) -> None:
        key = self.current_fragment_key()
        if key:
            self.adsorb_requested.emit(key, self.site_kind(), self.height())

    # -- values --

    def site_kind(self) -> str:
        return str(self.combo_site.currentData() or "top")

    def height(self) -> float:
        return float(self.spin_height.value())

    def smiles_text(self) -> str:
        return self.edit_smiles.text().strip()

    def _emit_smiles(self, signal: Any) -> None:
        if self._busy:
            return
        if signal is self.smiles_insert_requested and self._block_reason:
            return
        text = self.smiles_text()
        if text:
            signal.emit(text)

    def backend(self) -> str:
        return str(self.combo_backend.currentData() or "declash")

    def set_backend(self, key: str) -> bool:
        k = self.combo_backend.findData(key)
        if k >= 0:
            self.combo_backend.setCurrentIndex(k)
        return k >= 0

    def relax_options(self) -> dict[str, Any]:
        return {
            "backend": self.backend(),
            "scope": str(self.combo_scope.currentData() or "all"),
            "fmax": float(self.spin_fmax.value()),
            "max_steps": int(self.spin_steps.value()),
        }

    def worker_python(self) -> str:
        return self.edit_worker_python.text().strip()

    def set_worker_python(self, path: str) -> None:
        self.edit_worker_python.setText(str(path or "").strip())
        if path:
            self.btn_worker_toggle.setChecked(True)

    def _on_worker_toggled(self, shown: bool) -> None:
        self.worker_box.setVisible(shown)
        self.btn_worker_toggle.setText("Worker Python ▾" if shown else "Worker Python ▸")

    def focus_search(self) -> None:
        self.edit_search.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.edit_search.selectAll()

    def focus_smiles(self) -> None:
        self.edit_smiles.setFocus(Qt.FocusReason.ShortcutFocusReason)
        self.edit_smiles.selectAll()

    # -- status & state --

    def set_status(self, text: str, *, warn: bool = False) -> None:
        lbl = self.lbl_relax_status
        lbl.setText(text)
        lbl.setVisible(bool(text))
        want = "true" if warn else "false"
        if lbl.property("warn") != want:
            lbl.setProperty("warn", want)
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)

    @property
    def status_text(self) -> str:
        return self.lbl_relax_status.text() if not self.lbl_relax_status.isHidden() else ""

    @property
    def busy(self) -> bool:
        return self._busy

    def set_busy(self, busy: bool, text: str = "") -> None:
        """Show Cancel (and lock the worker actions) while a background task runs."""
        self._busy = bool(busy)
        self.btn_cancel.setVisible(self._busy)
        if text or self._busy:
            self.set_status(text)
        self._sync_enabled()

    def set_state(self, *, block_reason: str, n_selected: int, has_cell: bool) -> None:
        """``block_reason`` disables every edit of the open structure with that tooltip."""
        self._block_reason = str(block_reason or "")
        self._n_selected = max(0, int(n_selected))
        self._has_cell = bool(has_cell)
        self._sync_enabled()

    def _sync_enabled(self) -> None:
        blocked = self._block_reason
        has_frag = bool(self.current_fragment_key())
        rules: list[tuple[QPushButton, bool, str]] = [
            (self.btn_graft, has_frag and self._n_selected == 1, "Select exactly one atom to graft onto"),
            (self.btn_place, has_frag, "Choose a fragment"),
            (self.btn_adsorb, has_frag and self._has_cell, "Adsorption needs a periodic slab"),
            (self.btn_cap_h, self._n_selected > 0, "Select the atoms to cap with H"),
            (self.btn_smiles_insert, not self._busy, "Wait for the running worker"),
            (self.btn_run, not self._busy, "Wait for the running worker"),
        ]
        for btn, ok, why in rules:
            btn.setEnabled(not blocked and ok)
            btn.setToolTip(blocked or (self._tips[btn] if ok else why))
        self.btn_new_tab.setEnabled(has_frag)
        self.btn_smiles_tab.setEnabled(not self._busy)
        self.btn_smiles_tab.setToolTip(self._tips[self.btn_smiles_tab] if not self._busy else "Wait for the running worker")
        self.btn_worker_probe.setEnabled(not self._busy)
        self.combo_site.setEnabled(not blocked and self._has_cell)
        self.spin_height.setEnabled(not blocked and self._has_cell)
