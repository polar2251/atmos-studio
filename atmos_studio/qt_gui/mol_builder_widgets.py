"""Structure-lens Molecular Builder panel: fragment library (graft / place / adsorb / new tab), Smart
Cap H, SMILES → 3D and Quick Clean & Relax.

A pure view: it emits plain values and the window (``MolBuilderControllerMixin``) owns planning, the
L1 edit journal, undo, the background worker and the saved local MACE models. The MACE model, head and
advanced options are shown only while MACE is the backend. The fragment list comes from the NumPy-only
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

from atmos_studio.core.relax_worker import CUEQ_MODES, DEFAULT_MACE_MODEL, DEVICES, MACE_DTYPES, MACE_FOUNDATION_MODELS

from .edit_widgets import AMBER_BORDER, AMBER_TEXT, _action_button, _float_spin, _int_spin, _shrinkable
from .theme import PALETTE
from .widgets import CollapsibleSection, StyledComboBox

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
)
# MLIP backends of earlier versions; requests and saved choices naming them fall back to MACE
LEGACY_MLIP_BACKENDS = frozenset({"chgnet", "sevennet", "orb", "uma"})
RELAX_SCOPES: tuple[tuple[str, str], ...] = (("All free", "all"), ("Selected only", "selected"))
MACE_FILE_FILTER = "MACE Model (*.model *.pt *.pth);;All Files (*)"
MACE_BROWSE_HINT = "Load local fine-tuned MACE checkpoints you trust (.model, .pt)"
MACE_OPTION_KEYS = ("model", "head", "device", "dtype", "cueq")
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


def legacy_backend_note(key: str) -> str:
    return f"{key} is no longer available in ATMOS; using MACE instead"


def _toggle(text: str, tip: str) -> QPushButton:
    btn = QPushButton(f"{text} ▸")
    btn.setProperty("ghost", "true")
    btn.setProperty("compact", "true")
    btn.setCheckable(True)
    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setToolTip(tip)
    _shrinkable(btn)
    return btn


def _hint(text: str, tip: str = "") -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("MolHint")
    if tip:
        lbl.setToolTip(tip)
    _shrinkable(lbl)
    return lbl


def fragment_item_text(key: str, formula: str, name: str) -> str:
    """Combo text ``"<key> · <formula> · <name>"``."""
    return f"{key} · {formula} · {name}"


class MolecularBuilderPanel(QWidget):
    """Fragment library, Smart Cap H, SMILES → 3D and Quick Clean & Relax for the Structure lens."""

    graft_requested = Signal(str)  # fragment key
    place_requested = Signal(str)
    new_tab_requested = Signal(str)
    adsorb_requested = Signal(str, str, float)  # key, site kind, height (Å)
    slab_builder_requested = Signal()
    pack_requested = Signal(object)  # {"mode", "components", "tolerance", "box_l", "density", "z_min", "z_max"}
    cap_h_requested = Signal()
    smiles_insert_requested = Signal(str)
    smiles_tab_requested = Signal(str)
    relax_requested = Signal(object)  # {"backend", "scope", "fmax", "max_steps"} (+ MACE_OPTION_KEYS for MACE)
    scan_requested = Signal(object)  # {"mode", "start_value", "end_value", "n_steps", ...relax_options}
    cancel_requested = Signal()
    worker_browse_requested = Signal()
    worker_probe_requested = Signal()
    mace_browse_requested = Signal()
    mace_model_changed = Signal(str)  # "mp:<name>", "off:<name>" or "file:<path>"
    mace_remove_requested = Signal(str)  # "file:<path>"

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
        self._pack_queue: list[tuple[str, int]] = []
        self._scan_kind: str | None = None
        self._scan_atom_key: tuple[int, ...] = ()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # ---- 1. Fragments & Adsorbates ----
        self.sec_mol_fragments = CollapsibleSection("Fragments & Adsorbates", expanded=True, parent=self)
        self.sec_mol_frag = self.sec_mol_fragments
        frag_lay = self.sec_mol_fragments.body_layout
        self.combo_category = _combo(6, "Fragment category")
        for text, cat in FRAGMENT_CATEGORIES:
            self.combo_category.addItem(text, cat)
        self.edit_search = _line_edit("Search", "Filter fragments by key, name, formula or alias (e.g. carbonate, PF6)")
        frag_lay.addLayout(_row(self.combo_category, self.edit_search))
        self.combo_fragment = _combo(10, "Library fragment: key · formula · name")
        frag_lay.addWidget(self.combo_fragment)
        self.lbl_charge_warning = QLabel("")
        self.lbl_charge_warning.setObjectName("MolChargeWarning")
        self.lbl_charge_warning.setWordWrap(True)
        _shrinkable(self.lbl_charge_warning)
        self.lbl_charge_warning.hide()
        frag_lay.addWidget(self.lbl_charge_warning)

        self.btn_graft = self._button("Graft", "Bond the fragment to the selected atom; a terminal H is replaced (one undo step)")
        self.btn_place = self._button("Place", "Put the fragment in open space next to the structure (one undo step)")
        self.btn_new_tab = self._button(
            "New Tab", "Open the fragment as a standalone molecule in a new document tab", tonal=False
        )
        frag_lay.addLayout(_row(self.btn_graft, self.btn_place, self.btn_new_tab))

        self.combo_site = _combo(6, "Adsorption site on the outermost substrate layer")
        for kind in ADSORPTION_SITES:
            self.combo_site.addItem(kind, kind)
        self.lbl_height = QLabel("h (Å)")
        self.lbl_height.setObjectName("MolHint")
        self.spin_height = _float_spin(0.5, 6.0, 2.0, 0.1, 2)
        self.spin_height.setToolTip("Height of the binding atom above the site plane (Å)")
        self.btn_adsorb = self._button(
            "Adsorb",
            "Place the fragment on the selected surface atom(s) if any, else the least crowded site of this kind (one undo step)",
        )
        site_row = QHBoxLayout()
        site_row.setContentsMargins(0, 0, 0, 0)
        site_row.setSpacing(4)
        site_row.addWidget(self.combo_site, 3)
        site_row.addWidget(self.lbl_height)
        site_row.addWidget(self.spin_height, 2)
        site_row.addWidget(self.btn_adsorb, 2)
        frag_lay.addLayout(site_row)

        self.btn_slab_builder = self._button(
            "Slab Builder →",
            "Jump to the Slab Builder section below to create a metal or oxide slab for adsorption",
            tonal=False,
        )
        frag_lay.addWidget(self.btn_slab_builder)
        root.addWidget(self.sec_mol_fragments)

        # ---- 2. Pack Solvent / Box ----
        self.sec_mol_pack = CollapsibleSection("Pack Solvent / Box", expanded=False, parent=self)
        self.sec_mol_pack.setToolTip(
            "Fill slab vacuum or create a periodic solvent / electrolyte box (uses packmol if installed, else built-in PBC packer)"
        )
        self.btn_pack_toggle = self.sec_mol_pack.header_btn
        self.btn_pack_toggle.toggled.connect(self._on_pack_toggled)
        pack_w = self._build_pack_box()
        pack_w.show()
        self.sec_mol_pack.body_layout.addWidget(pack_w)
        root.addWidget(self.sec_mol_pack)

        # ---- 3. Smart Cap H & SMILES → 3D ----
        self.sec_mol_cap_smiles = CollapsibleSection("Smart Cap H & SMILES → 3D", expanded=False, parent=self)
        cs_lay = self.sec_mol_cap_smiles.body_layout
        self.btn_cap_h = self._button(
            "Cap H (Preview)",
            "Preview H on the open valences of the selected atoms (metal and metal-bound atoms are skipped); Enter accepts",
        )
        cs_lay.addWidget(self.btn_cap_h)
        cs_lay.addWidget(_caption("SMILES → 3D"))
        self.edit_smiles = _line_edit(SMILES_PLACEHOLDER, "Embedded with RDKit (ETKDG + MMFF94) in the worker Python")
        cs_lay.addWidget(self.edit_smiles)
        self.btn_smiles_insert = self._button("Insert", "Insert the 3D molecule into this structure (one undo step)")
        self.btn_smiles_tab = self._button("Tab", "Open the 3D molecule in a new document tab", tonal=False)
        cs_lay.addLayout(_row(self.btn_smiles_insert, self.btn_smiles_tab))
        root.addWidget(self.sec_mol_cap_smiles)

        # ---- 4. Quick Clean & Relax ----
        self.sec_mol_relax = CollapsibleSection("Quick Clean & Relax", expanded=True, parent=self)
        rel_lay = self.sec_mol_relax.body_layout
        self.combo_backend = _combo(8, "Relaxation backend (all but Declash run in a one-shot worker Python process)")
        for text, key in RELAX_BACKEND_CHOICES:
            self.combo_backend.addItem(text, key)
        self.combo_scope = _combo(6, "Which atoms may move; fixed atoms (Selective dynamics) never move")
        for text, key in RELAX_SCOPES:
            self.combo_scope.addItem(text, key)
        rel_lay.addLayout(_row(self.combo_backend, self.combo_scope, stretch=(3, 2)))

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
        rel_lay.addLayout(params)
        rel_lay.addWidget(self._build_mace_box())

        self.btn_worker_toggle = _toggle("Worker Python", "Interpreter with RDKit / ASE / MACE packages (empty: the Python running ATMOS)")
        self.btn_worker_toggle.toggled.connect(self._on_worker_toggled)
        rel_lay.addWidget(self.btn_worker_toggle)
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
        rel_lay.addWidget(self.worker_box)

        self.lbl_relax_status = QLabel("")
        self.lbl_relax_status.setObjectName("MolStatus")
        self.lbl_relax_status.setWordWrap(True)
        _shrinkable(self.lbl_relax_status)  # a long path or package name must not widen the lens
        self.lbl_relax_status.setProperty("warn", "false")
        self.lbl_relax_status.hide()
        rel_lay.addWidget(self.lbl_relax_status)

        self.btn_run = self._button("Run", "Relax with the chosen backend; the result is one undo step")
        self.btn_cancel = self._button("Cancel", "Stop the running worker; the structure stays unchanged", tonal=False)
        self.btn_cancel.hide()
        rel_lay.addLayout(_row(self.btn_run, self.btn_cancel))
        root.addWidget(self.sec_mol_relax)

        # ---- 5. Constrained Relax & 1D PES Scan ----
        self.sec_mol_scan = CollapsibleSection("Lock & 1D PES Scan", expanded=False, parent=self)
        self.sec_mol_scan.setToolTip(
            "Lock a selected distance (2 atoms), angle (3), or dihedral (4) for constrained relax or a 1D PES scan"
        )
        self.btn_scan_toggle = self.sec_mol_scan.header_btn
        self.btn_scan_toggle.toggled.connect(self._on_scan_toggled)
        scan_w = self._build_scan_box()
        scan_w.show()
        self.sec_mol_scan.body_layout.addWidget(scan_w)
        root.addWidget(self.sec_mol_scan)
        for _sec in (
            self.sec_mol_fragments,
            self.sec_mol_pack,
            self.sec_mol_cap_smiles,
            self.sec_mol_relax,
            self.sec_mol_scan,
        ):
            _sec.body.setStyleSheet(_PANEL_QSS)

        # ---- wiring ----
        self.combo_category.currentIndexChanged.connect(lambda _i: self._refill_fragments())
        self.edit_search.textChanged.connect(lambda _t: self._refill_fragments())
        self.combo_fragment.currentIndexChanged.connect(lambda _i: self._sync_charge_warning())
        self.btn_graft.clicked.connect(lambda: self._emit_fragment(self.graft_requested))
        self.btn_place.clicked.connect(lambda: self._emit_fragment(self.place_requested))
        self.btn_new_tab.clicked.connect(lambda: self._emit_fragment(self.new_tab_requested))
        self.btn_adsorb.clicked.connect(self._emit_adsorb)
        self.btn_slab_builder.clicked.connect(self.slab_builder_requested.emit)
        self.btn_cap_h.clicked.connect(self.cap_h_requested.emit)
        self.btn_smiles_insert.clicked.connect(lambda: self._emit_smiles(self.smiles_insert_requested))
        self.btn_smiles_tab.clicked.connect(lambda: self._emit_smiles(self.smiles_tab_requested))
        self.edit_smiles.returnPressed.connect(lambda: self._emit_smiles(self.smiles_insert_requested))
        self.btn_run.clicked.connect(lambda: self.relax_requested.emit(self.relax_options()))
        self.btn_cancel.clicked.connect(self.cancel_requested.emit)
        self.btn_worker_browse.clicked.connect(self.worker_browse_requested.emit)
        self.btn_worker_probe.clicked.connect(self.worker_probe_requested.emit)
        self.combo_backend.currentIndexChanged.connect(lambda _i: self._sync_mace_box())
        self._sync_mace_box()
        self._sync_pack_mode()
        self._sync_scan_mode()
        self._sync_enabled()

    def _build_pack_box(self) -> QWidget:
        """Compact collapsible solvent / electrolyte box packer controls."""
        self.pack_box = QWidget(self)
        box = QVBoxLayout(self.pack_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)

        self.combo_pack_mode = _combo(8, "Pack into vacuum above the open slab, or create a standalone periodic box")
        self.combo_pack_mode.addItem("On Slab Vacuum", "slab")
        self.combo_pack_mode.addItem("New Periodic Box", "box")
        box.addWidget(self.combo_pack_mode)

        self.spin_pack_count = _int_spin(1, 500, 12, "Molecule count for the currently selected fragment above")
        self.btn_pack_add = self._button("+ Add", "Add selected fragment × count to the multi-species pack queue", tonal=False)
        self.btn_pack_clear = self._button("Clear", "Clear the pack species queue", tonal=False)
        qrow = QHBoxLayout()
        qrow.setContentsMargins(0, 0, 0, 0)
        qrow.setSpacing(4)
        qrow.addWidget(_hint("N"))
        qrow.addWidget(self.spin_pack_count, 2)
        qrow.addWidget(self.btn_pack_add, 2)
        qrow.addWidget(self.btn_pack_clear, 2)
        box.addLayout(qrow)

        self.lbl_pack_queue = _hint("Direct: uses selected fragment × N (or click + Add for mixtures)")
        self.lbl_pack_queue.setWordWrap(True)
        box.addWidget(self.lbl_pack_queue)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(4)
        self.spin_pack_tol = _float_spin(0.8, 5.0, 2.0, 0.1, 2)
        self.spin_pack_tol.setToolTip("Minimum atom-atom clearance tolerance (Å)")
        self.lbl_pack_box_l = _hint("Box L", "Cubic periodic box side length (Å), used when density is manual")
        self.spin_pack_box_l = _float_spin(4.0, 80.0, 15.0, 1.0, 2)
        self.spin_pack_box_l.setToolTip("Cubic periodic box side length (Å)")
        self.lbl_pack_density = _hint("ρ g/cm³", "Set > 0 to auto-size the cubic box from target mass density")
        self.spin_pack_density = _float_spin(0.0, 3.0, 0.0, 0.05, 2)
        self.spin_pack_density.setSpecialValueText("manual")
        self.spin_pack_density.setToolTip("Target density in g/cm³ (0 = use Box L manually)")
        self.lbl_pack_zmin = _hint("z min", "Lower z bound along c (Å); 0 = auto above slab top")
        self.spin_pack_zmin = _float_spin(0.0, 200.0, 0.0, 0.5, 2)
        self.spin_pack_zmin.setSpecialValueText("auto")
        self.spin_pack_zmin.setToolTip("Lower z bound above slab (Å); 0 = auto")
        self.lbl_pack_zmax = _hint("z max", "Upper z bound along c (Å); 0 = auto below periodic top")
        self.spin_pack_zmax = _float_spin(0.0, 200.0, 0.0, 0.5, 2)
        self.spin_pack_zmax.setSpecialValueText("auto")
        self.spin_pack_zmax.setToolTip("Upper z bound below cell top (Å); 0 = auto")

        grid.addWidget(_hint("Min d (Å)"), 0, 0)
        grid.addWidget(self.spin_pack_tol, 0, 1)
        grid.addWidget(self.lbl_pack_box_l, 0, 2)
        grid.addWidget(self.spin_pack_box_l, 0, 3)
        grid.addWidget(self.lbl_pack_density, 1, 0)
        grid.addWidget(self.spin_pack_density, 1, 1)
        grid.addWidget(self.lbl_pack_zmin, 2, 0)
        grid.addWidget(self.spin_pack_zmin, 2, 1)
        grid.addWidget(self.lbl_pack_zmax, 2, 2)
        grid.addWidget(self.spin_pack_zmax, 2, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        box.addLayout(grid)

        self.btn_pack_run = self._button(
            "Pack Box",
            "Pack solvent / electrolyte molecules and open the resulting periodic structure in a new tab",
        )
        box.addWidget(self.btn_pack_run)

        self.combo_pack_mode.currentIndexChanged.connect(lambda _i: self._sync_pack_mode())
        self.btn_pack_add.clicked.connect(self._on_pack_add)
        self.btn_pack_clear.clicked.connect(self._on_pack_clear)
        self.btn_pack_run.clicked.connect(self._emit_pack)
        self.pack_box.hide()
        return self.pack_box

    def _build_scan_box(self) -> QWidget:
        """Compact collapsible Constrained Relax & 1D PES Scan controls."""
        self.scan_box = QWidget(self)
        box = QVBoxLayout(self.scan_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)

        self.lbl_scan_coord = _hint("Select 2 (dist), 3 (angle), or 4 (dihedral) atoms")
        self.lbl_scan_coord.setWordWrap(True)
        box.addWidget(self.lbl_scan_coord)

        self.combo_scan_mode = _combo(8, "Single constrained relax (one undo step) or multi-step 1D relaxed PES scan")
        self.combo_scan_mode.addItem("Single Target", "single")
        self.combo_scan_mode.addItem("1D PES Scan", "scan")
        box.addWidget(self.combo_scan_mode)

        sgrid = QGridLayout()
        sgrid.setContentsMargins(0, 0, 0, 0)
        sgrid.setHorizontalSpacing(4)
        sgrid.setVerticalSpacing(4)
        self.lbl_scan_start = _hint("Target")
        self.spin_scan_start = _float_spin(0.3, 100.0, 2.0, 0.1, 3)
        self.spin_scan_start.setSuffix(" Å")
        self.spin_scan_start.setToolTip("Target internal coordinate value (or scan start)")
        self.lbl_scan_end = _hint("End")
        self.spin_scan_end = _float_spin(0.3, 100.0, 3.0, 0.1, 3)
        self.spin_scan_end.setSuffix(" Å")
        self.spin_scan_end.setToolTip("End coordinate value for 1D scan")
        self.lbl_scan_steps = _hint("Steps")
        self.spin_scan_steps = _int_spin(2, 50, 7, "Number of 1D scan points (warm-started sequentially)")

        sgrid.addWidget(self.lbl_scan_start, 0, 0)
        sgrid.addWidget(self.spin_scan_start, 0, 1)
        sgrid.addWidget(self.lbl_scan_end, 0, 2)
        sgrid.addWidget(self.spin_scan_end, 0, 3)
        sgrid.addWidget(self.lbl_scan_steps, 1, 0)
        sgrid.addWidget(self.spin_scan_steps, 1, 1)
        sgrid.setColumnStretch(1, 1)
        sgrid.setColumnStretch(3, 1)
        box.addLayout(sgrid)

        self.btn_scan_run = self._button(
            "Run Lock",
            "Relax using the backend above while locking the selected internal coordinate",
        )
        box.addWidget(self.btn_scan_run)

        self.combo_scan_mode.currentIndexChanged.connect(lambda _i: self._sync_scan_mode())
        self.btn_scan_run.clicked.connect(self._emit_scan)
        self.scan_box.hide()
        return self.scan_box

    def _build_mace_box(self) -> QWidget:
        """MACE model / head / advanced options, shown only while MACE is the backend."""
        self.mace_box = QWidget(self)
        box = QVBoxLayout(self.mace_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(4)

        self.combo_mace_model = _combo(10, "MACE foundation model or a saved local fine-tuned checkpoint")
        for value, label in MACE_FOUNDATION_MODELS:
            self.combo_mace_model.addItem(label, value)
        self._n_foundation = self.combo_mace_model.count()
        self.btn_mace_browse = self._button("Browse…", MACE_BROWSE_HINT, tonal=False)
        self.btn_mace_remove = self._button("×", "Remove this local model from the list (the file stays on disk)", tonal=False)
        self.btn_mace_remove.setMaximumWidth(28)
        model_row = QHBoxLayout()
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(4)
        model_row.addWidget(self.combo_mace_model, 4)
        model_row.addWidget(self.btn_mace_browse, 1)
        model_row.addWidget(self.btn_mace_remove)
        box.addLayout(model_row)

        self.head_box = QWidget(self.mace_box)
        head_row = QHBoxLayout(self.head_box)
        head_row.setContentsMargins(0, 0, 0, 0)
        head_row.setSpacing(4)
        self.combo_mace_head = _combo(6, "Head of the multi-head model used for energies and forces")
        head_row.addWidget(_hint("Head"))
        head_row.addWidget(self.combo_mace_head, 1)
        self.head_box.hide()
        box.addWidget(self.head_box)

        self.lbl_mace_info = _hint("")
        self.lbl_mace_info.setWordWrap(True)
        self.lbl_mace_info.hide()
        box.addWidget(self.lbl_mace_info)

        self.btn_mace_advanced = _toggle("Advanced", "Device, floating-point precision and cuEquivariance acceleration")
        self.btn_mace_advanced.toggled.connect(self._on_mace_advanced_toggled)
        box.addWidget(self.btn_mace_advanced)
        self.mace_advanced_box = QWidget(self.mace_box)
        grid = QGridLayout(self.mace_advanced_box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(2)
        self.combo_mace_device = _combo(4, "auto: CUDA when PyTorch sees a GPU, else CPU")
        self.combo_mace_dtype = _combo(4, "auto: float64 for foundation models, the trained precision for local checkpoints")
        self.combo_mace_cueq = _combo(4, "cuEquivariance kernels; auto: on with CUDA when cuequivariance-torch is installed")
        for col, (label, combo, values) in enumerate(
            (("Device", self.combo_mace_device, DEVICES), ("dtype", self.combo_mace_dtype, MACE_DTYPES), ("cuEq", self.combo_mace_cueq, CUEQ_MODES))
        ):
            for value in values:
                combo.addItem(value, value)
            grid.addWidget(_hint(label, combo.toolTip()), 0, col)
            grid.addWidget(combo, 1, col)
            grid.setColumnStretch(col, 1)
        self.mace_advanced_box.hide()
        box.addWidget(self.mace_advanced_box)

        self.combo_mace_model.currentIndexChanged.connect(self._on_mace_model_index)
        self.btn_mace_browse.clicked.connect(self.mace_browse_requested.emit)
        self.btn_mace_remove.clicked.connect(lambda: self.mace_remove_requested.emit(self.mace_model()))
        self._sync_mace_remove()
        return self.mace_box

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
        """Select ``key``; a removed MLIP backend (CHGNet, SevenNet, ORB, UMA) selects MACE with a warning."""
        key = str(key or "").strip().lower()
        legacy = key in LEGACY_MLIP_BACKENDS
        k = self.combo_backend.findData("mace" if legacy else key)
        if k >= 0:
            self.combo_backend.setCurrentIndex(k)
        if legacy:
            self.set_status(legacy_backend_note(key), warn=True)
        return k >= 0

    def relax_options(self) -> dict[str, Any]:
        opts: dict[str, Any] = {
            "backend": self.backend(),
            "scope": str(self.combo_scope.currentData() or "all"),
            "fmax": float(self.spin_fmax.value()),
            "max_steps": int(self.spin_steps.value()),
        }
        if opts["backend"] == "mace":
            opts.update(self.mace_options())
        return opts

    # -- MACE --

    def _sync_mace_box(self) -> None:
        self.mace_box.setVisible(self.backend() == "mace")

    def _sync_mace_remove(self) -> None:
        self.btn_mace_remove.setVisible(self.mace_model().startswith("file:"))

    def _on_mace_model_index(self, _index: int) -> None:
        self._sync_mace_remove()
        self.mace_model_changed.emit(self.mace_model())

    def _on_mace_advanced_toggled(self, shown: bool) -> None:
        self.mace_advanced_box.setVisible(shown)
        self.btn_mace_advanced.setText("Advanced ▾" if shown else "Advanced ▸")

    def mace_model(self) -> str:
        return str(self.combo_mace_model.currentData() or DEFAULT_MACE_MODEL)

    def set_mace_model(self, value: str) -> bool:
        k = self.combo_mace_model.findData(str(value or DEFAULT_MACE_MODEL))
        if k >= 0:
            self.combo_mace_model.setCurrentIndex(k)
        return k >= 0

    def set_local_mace_models(self, items: list[tuple[str, str]], *, select: str | None = None) -> None:
        """Replace the saved local models (``(value, text)`` pairs) below the foundation models.

        The current choice is kept unless ``select`` names another one; ``mace_model_changed`` fires
        once when the choice ends up different.
        """
        combo = self.combo_mace_model
        before = self.mace_model()
        want = select or before
        combo.blockSignals(True)
        while combo.count() > self._n_foundation:
            combo.removeItem(combo.count() - 1)
        if items:
            combo.insertSeparator(combo.count())
            for value, text in items:
                combo.addItem(text, value)
                combo.setItemData(combo.count() - 1, value.removeprefix("file:"), Qt.ItemDataRole.ToolTipRole)
        k = combo.findData(want)
        combo.setCurrentIndex(k if k >= 0 else combo.findData(DEFAULT_MACE_MODEL))
        combo.blockSignals(False)
        self._sync_mace_remove()
        if self.mace_model() != before or select:
            self.mace_model_changed.emit(self.mace_model())

    def set_mace_heads(self, heads: tuple[str, ...] | list[str], default: str | None = None) -> None:
        """Offer the heads of a multi-head model; the row stays hidden for single-head models."""
        combo = self.combo_mace_head
        combo.blockSignals(True)
        combo.clear()
        for head in heads:
            combo.addItem(str(head), str(head))
        k = combo.findData(default) if default else -1
        combo.setCurrentIndex(k if k >= 0 else (0 if combo.count() else -1))
        combo.blockSignals(False)
        self.head_box.setVisible(len(heads) > 1)

    def mace_head(self) -> str | None:
        if self.head_box.isHidden():
            return None
        return str(self.combo_mace_head.currentData() or "") or None

    def set_mace_info(self, text: str) -> None:
        self.lbl_mace_info.setText(text)
        self.lbl_mace_info.setToolTip(text)
        self.lbl_mace_info.setVisible(bool(text))

    def mace_options(self) -> dict[str, Any]:
        return {
            "model": self.mace_model(),
            "head": self.mace_head(),
            "device": str(self.combo_mace_device.currentData() or "auto"),
            "dtype": str(self.combo_mace_dtype.currentData() or "auto"),
            "cueq": str(self.combo_mace_cueq.currentData() or "auto"),
        }

    def set_mace_advanced(self, *, device: str = "auto", dtype: str = "auto", cueq: str = "auto") -> None:
        for combo, value in ((self.combo_mace_device, device), (self.combo_mace_dtype, dtype), (self.combo_mace_cueq, cueq)):
            k = combo.findData(str(value or "auto"))
            combo.setCurrentIndex(k if k >= 0 else 0)

    def worker_python(self) -> str:
        return self.edit_worker_python.text().strip()

    def set_worker_python(self, path: str) -> None:
        self.edit_worker_python.setText(str(path or "").strip())
        if path:
            self.btn_worker_toggle.setChecked(True)

    def _on_worker_toggled(self, shown: bool) -> None:
        self.worker_box.setVisible(shown)
        self.btn_worker_toggle.setText("Worker Python ▾" if shown else "Worker Python ▸")

    def _on_pack_toggled(self, shown: bool) -> None:
        if self.sec_mol_pack.is_expanded() != bool(shown):
            self.sec_mol_pack.set_expanded(bool(shown), animate=False)
        self.pack_box.setVisible(True)

    def _sync_pack_mode(self) -> None:
        is_box = str(self.combo_pack_mode.currentData() or "slab") == "box"
        self.lbl_pack_box_l.setVisible(is_box)
        self.spin_pack_box_l.setVisible(is_box)
        self.lbl_pack_density.setVisible(is_box)
        self.spin_pack_density.setVisible(is_box)
        self.lbl_pack_zmin.setVisible(not is_box)
        self.spin_pack_zmin.setVisible(not is_box)
        self.lbl_pack_zmax.setVisible(not is_box)
        self.spin_pack_zmax.setVisible(not is_box)
        self._sync_enabled()

    def _on_pack_add(self) -> None:
        key = self.current_fragment_key()
        if not key:
            return
        cnt = int(self.spin_pack_count.value())
        for idx, (k, prev) in enumerate(self._pack_queue):
            if k == key:
                self._pack_queue[idx] = (k, prev + cnt)
                break
        else:
            self._pack_queue.append((key, cnt))
        self._refresh_pack_queue_label()

    def _on_pack_clear(self) -> None:
        self._pack_queue.clear()
        self._refresh_pack_queue_label()

    def _refresh_pack_queue_label(self) -> None:
        if not self._pack_queue:
            self.lbl_pack_queue.setText("Direct: uses selected fragment × N (or click + Add for mixtures)")
        else:
            parts = ", ".join(f"{cnt}×{key}" for key, cnt in self._pack_queue)
            self.lbl_pack_queue.setText(f"Queue: {parts}")

    def pack_options(self) -> dict[str, Any]:
        comps = list(self._pack_queue)
        if not comps:
            key = self.current_fragment_key()
            if key:
                comps = [(key, int(self.spin_pack_count.value()))]
        rho = float(self.spin_pack_density.value())
        zmin = float(self.spin_pack_zmin.value())
        zmax = float(self.spin_pack_zmax.value())
        return {
            "mode": str(self.combo_pack_mode.currentData() or "slab"),
            "components": comps,
            "tolerance": float(self.spin_pack_tol.value()),
            "box_l": float(self.spin_pack_box_l.value()),
            "density": rho if rho > 0.0 else None,
            "z_min": zmin if zmin > 0.0 else None,
            "z_max": zmax if zmax > 0.0 else None,
        }

    def _emit_pack(self) -> None:
        if self._busy:
            return
        opts = self.pack_options()
        if opts["components"]:
            self.pack_requested.emit(opts)

    def _on_scan_toggled(self, shown: bool) -> None:
        if self.sec_mol_scan.is_expanded() != bool(shown):
            self.sec_mol_scan.set_expanded(bool(shown), animate=False)
        self.scan_box.setVisible(True)

    def _sync_scan_mode(self) -> None:
        is_scan = str(self.combo_scan_mode.currentData() or "single") == "scan"
        self.lbl_scan_start.setText("Start" if is_scan else "Target")
        self.lbl_scan_end.setVisible(is_scan)
        self.spin_scan_end.setVisible(is_scan)
        self.lbl_scan_steps.setVisible(is_scan)
        self.spin_scan_steps.setVisible(is_scan)
        self.btn_scan_run.setText("Run Scan" if is_scan else "Run Lock")

    def set_scan_selection(
        self,
        kind: str | None,
        label: str = "",
        measured: float | None = None,
        *,
        atom_indices: tuple[int, ...] = (),
    ) -> None:
        """Update the constrained relax / scan coordinate readout from current 2/3/4-atom selection."""
        changed = atom_indices != self._scan_atom_key or kind != self._scan_kind
        self._scan_kind = kind
        self._scan_atom_key = tuple(atom_indices)
        if kind is None or measured is None:
            self.lbl_scan_coord.setText("Select 2 (dist), 3 (angle), or 4 (dihedral) atoms")
            self._sync_enabled()
            return
        unit = " Å" if kind == "distance" else "°"
        self.lbl_scan_coord.setText(f"{kind.title()}: {label} ({measured:.2f}{unit.strip()})")
        if changed:
            for sp in (self.spin_scan_start, self.spin_scan_end):
                sp.blockSignals(True)
                sp.setSuffix(unit)
                if kind == "distance":
                    sp.setRange(0.3, 100.0)
                    sp.setSingleStep(0.1)
                elif kind == "angle":
                    sp.setRange(5.0, 175.0)
                    sp.setSingleStep(5.0)
                else:
                    sp.setRange(-360.0, 360.0)
                    sp.setSingleStep(15.0)
                sp.blockSignals(False)
            self.spin_scan_start.setValue(float(measured))
            delta = 0.8 if kind == "distance" else (20.0 if kind == "angle" else 90.0)
            hi = self.spin_scan_end.maximum()
            lo = self.spin_scan_end.minimum()
            self.spin_scan_end.setValue(min(hi, max(lo, float(measured) + delta)))
        self._sync_enabled()

    def scan_options(self) -> dict[str, Any]:
        mode = str(self.combo_scan_mode.currentData() or "single")
        opts = self.relax_options()
        opts.update({
            "mode": mode,
            "start_value": float(self.spin_scan_start.value()),
            "end_value": float(self.spin_scan_end.value()),
            "n_steps": int(self.spin_scan_steps.value()) if mode == "scan" else 1,
        })
        return opts

    def _emit_scan(self) -> None:
        if self._busy or self._scan_kind is None:
            return
        self.scan_requested.emit(self.scan_options())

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
        pack_mode = str(self.combo_pack_mode.currentData() or "slab")
        can_pack = (not self._busy) and (bool(self._pack_queue) or has_frag) and (pack_mode == "box" or (not blocked and self._has_cell))
        self.btn_pack_run.setEnabled(can_pack)
        self.btn_pack_run.setToolTip(
            "Wait for the running worker"
            if self._busy
            else ("Slab vacuum packing requires a periodic slab; switch to New Periodic Box for standalone solvent" if pack_mode == "slab" and (blocked or not self._has_cell) else self._tips[self.btn_pack_run])
        )
        can_scan = (not blocked) and (not self._busy) and (self._scan_kind is not None)
        self.btn_scan_run.setEnabled(can_scan)
        self.btn_scan_run.setToolTip(
            blocked
            or (
                "Wait for the running worker"
                if self._busy
                else ("Select 2 (distance), 3 (angle), or 4 (dihedral) atoms first" if self._scan_kind is None else self._tips[self.btn_scan_run])
            )
        )
