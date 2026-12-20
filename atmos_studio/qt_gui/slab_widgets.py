"""Slab Builder widget: Element slabs (custom lattice/facet/size) & Custom Bulk/Oxide facet/termination cleaver.

Pure view emitting plain parameter dicts; :class:`EditControllerMixin` owns slab building,
spglib bulk analysis, live preview calculation, and opening generated slabs in a new tab.
Solid hex borders only; every control fits cleanly inside a 1024×768 inspector.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from atmos_studio.core.slab_builder import (
    ELEMENT_BULK_SPECS,
    ORTHOGONAL_FACETS,
    BulkAnalysisResult,
    FacetCandidate,
    SlabPreview,
    TerminationInfo,
    format_hkl_label,
)

from .edit_widgets import AMBER_TEXT, CHIP_BG, _action_button, _float_spin, _ghost, _int_spin, _shrinkable
from .theme import PALETTE
from .widgets import StyledComboBox

_SLAB_QSS = (
    f"QLabel#SlabCaption {{ color: {PALETTE['text_muted']}; }}"
    f"QLabel#SlabBadge {{ color: {PALETTE['accent_text']}; background-color: {CHIP_BG}; "
    f"border: 1px solid {PALETTE['border_accent']}; border-radius: 6px; padding: 3px 6px; font-size: 11px; }}"
    f"QLabel#SlabPreview {{ color: {PALETTE['text_muted']}; background-color: {PALETTE['well']}; "
    f"border: 1px solid {PALETTE['border']}; border-radius: 6px; padding: 4px 6px; font-size: 11px; }}"
    f"QLabel#SlabPreview[warn=\"true\"] {{ color: {AMBER_TEXT}; }}"
)

# Priority order for Element dropdown (most common catalysis & battery metals first)
_ELEMENT_ORDER: tuple[str, ...] = (
    "Pt", "Pd", "Au", "Ag", "Cu", "Ni", "Rh", "Ir", "Fe", "Co", "Ru",
    "Ti", "Mo", "W", "Cr", "V", "Nb", "Ta", "Al", "Zn", "Mg", "Zr",
    "Os", "Re", "Pb", "Li", "Na", "Si", "Ge", "C",
)


def _cap(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("SlabCaption")
    return lbl


def _combo(min_chars: int, tip: str) -> StyledComboBox:
    c = StyledComboBox()
    c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(min_chars)
    c.setToolTip(tip)
    _shrinkable(c)
    return c


def _row(*widgets: QWidget, stretch: tuple[int, ...] | None = None) -> QHBoxLayout:
    r = QHBoxLayout()
    r.setContentsMargins(0, 0, 0, 0)
    r.setSpacing(4)
    for i, w in enumerate(widgets):
        r.addWidget(w, stretch[i] if stretch else 1)
    return r


class SlabBuilderWidget(QWidget):
    """Two-mode Slab Builder (Element Slab + Custom Bulk/Oxide Analysis & Cleave)."""

    element_slab_requested = Signal(object)  # params dict for build_element_slab
    cleave_requested = Signal(object)  # journaled active-doc cleave params
    bulk_cleave_requested = Signal(object)  # analyzed/custom bulk cleave params
    bulk_analyze_active_requested = Signal()
    bulk_browse_requested = Signal()
    bulk_custom_hkl_requested = Signal(object)  # (h, k, l) to compute terminations on custom hkl
    preview_requested = Signal(str, object)  # ("element" | "bulk", params)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SlabBuilderWidget")
        self.setMinimumWidth(0)
        self.setStyleSheet(_SLAB_QSS)

        self._bulk_analysis: BulkAnalysisResult | None = None
        self._bulk_external_active: bool = False
        self._bulk_terminations: list[TerminationInfo] = []
        self._last_bulk_enabled: bool = False
        self._last_bulk_tooltip: str = ""
        self._syncing_ui: bool = False

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(90)
        self._preview_timer.timeout.connect(self._emit_preview_request)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(5)

        # ---- Mode Switch: Bulk / Oxide | Element ----
        mode_row = QHBoxLayout()
        mode_row.setContentsMargins(0, 0, 0, 0)
        mode_row.setSpacing(4)
        self.btn_mode_bulk = _shrinkable(
            _ghost("From Bulk", "Analyze & cleave active crystal or custom oxide bulk", checkable=True)
        )
        self.btn_mode_elem = _shrinkable(
            _ghost("Element", "Build standard FCC/BCC/HCP/Diamond slab from scratch", checkable=True)
        )
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self.btn_mode_bulk, 0)
        self._mode_group.addButton(self.btn_mode_elem, 1)
        self.btn_mode_bulk.setChecked(True)
        mode_row.addWidget(self.btn_mode_bulk, 1)
        mode_row.addWidget(self.btn_mode_elem, 1)
        root.addLayout(mode_row)

        self.stack = QStackedWidget(self)
        self.stack.addWidget(self._build_bulk_page())
        self.stack.addWidget(self._build_element_page())
        root.addWidget(self.stack)

        # Live preview summary card (shared across both modes)
        self.lbl_preview = QLabel("Adjust parameters to preview cell size & atom count.")
        self.lbl_preview.setObjectName("SlabPreview")
        self.lbl_preview.setWordWrap(True)
        self.lbl_preview.setProperty("warn", "false")
        _shrinkable(self.lbl_preview)
        root.addWidget(self.lbl_preview)

        self._mode_group.idClicked.connect(self._on_mode_changed)
        self._on_element_changed()

    # ---- Page 0: Bulk / Oxide Cleaver ----

    def _build_bulk_page(self) -> QWidget:
        page = QWidget(self)
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 2, 0, 0)
        v.setSpacing(4)

        self.btn_analyze_active = _action_button(
            "Analyze", "Detect space group, BFDH cleavage planes & surface terminations on current crystal", tonal=False
        )
        self.btn_browse_bulk = _action_button(
            "Browse…", "Load an oxide or custom bulk crystal (.cif, POSCAR) to analyze & cleave", tonal=False
        )
        self.btn_analyze_active.clicked.connect(lambda _c=False: self.bulk_analyze_active_requested.emit())
        self.btn_browse_bulk.clicked.connect(lambda _c=False: self.bulk_browse_requested.emit())
        v.addLayout(_row(self.btn_analyze_active, self.btn_browse_bulk))

        self.lbl_bulk_info = QLabel("")
        self.lbl_bulk_info.setObjectName("SlabBadge")
        self.lbl_bulk_info.setWordWrap(True)
        _shrinkable(self.lbl_bulk_info)
        self.lbl_bulk_info.hide()
        v.addWidget(self.lbl_bulk_info)

        self.combo_bulk_facet = _combo(8, "Symmetry-distinct cleavage planes ranked by BFDH d_hkl")
        self.combo_bulk_facet.addItem("Custom (hkl)", None)
        self.combo_bulk_facet.currentIndexChanged.connect(self._on_bulk_facet_selected)
        v.addWidget(self.combo_bulk_facet)

        hkl_row = QHBoxLayout()
        hkl_row.setContentsMargins(0, 0, 0, 0)
        hkl_row.setSpacing(4)
        self.spin_hkl = [_int_spin(-9, 9, 1, f"Miller index {n}") for n in "hkl"]
        for n, sp in zip("hkl", self.spin_hkl):
            hkl_row.addWidget(_cap(n))
            hkl_row.addWidget(sp, 1)
            sp.valueChanged.connect(self._on_bulk_hkl_edited)
        v.addLayout(hkl_row)

        self.combo_termination = _combo(8, "Distinct surface terminations (z-cuts) with Symmetric / Asymmetric indicator")
        self.combo_termination.addItem("Default cut", -1)
        self.combo_termination.currentIndexChanged.connect(lambda _i: self._schedule_preview())
        v.addWidget(self.combo_termination)

        # Lateral repeats nx × ny + optional Auto >= min_size Å
        rep_row = QHBoxLayout()
        rep_row.setContentsMargins(0, 0, 0, 0)
        rep_row.setSpacing(4)
        self.spin_bulk_nx = _int_spin(1, 12, 1, "Lateral repeats along surface a")
        self.spin_bulk_ny = _int_spin(1, 12, 1, "Lateral repeats along surface b")
        rep_row.addWidget(_cap("nx"))
        rep_row.addWidget(self.spin_bulk_nx, 1)
        rep_row.addWidget(_cap("ny"))
        rep_row.addWidget(self.spin_bulk_ny, 1)
        v.addLayout(rep_row)

        auto_row = QHBoxLayout()
        auto_row.setContentsMargins(0, 0, 0, 0)
        auto_row.setSpacing(4)
        self.chk_bulk_auto = QCheckBox("Auto ≥ min size")
        self.chk_bulk_auto.setChecked(False)
        self.chk_bulk_auto.setToolTip("Automatically pick nx × ny so lateral image distance >= target Å")
        _shrinkable(self.chk_bulk_auto)
        self.spin_bulk_min_size = _float_spin(4.0, 30.0, 10.0, 1.0, 1, " Å")
        self.spin_bulk_min_size.setEnabled(False)
        auto_row.addWidget(self.chk_bulk_auto, 3)
        auto_row.addWidget(self.spin_bulk_min_size, 2)
        v.addLayout(auto_row)

        slab_row = QHBoxLayout()
        slab_row.setContentsMargins(0, 0, 0, 0)
        slab_row.setSpacing(4)
        self.spin_layers = _int_spin(1, 30, 4, "Number of repeat layers in the slab")
        self.spin_cleave_vacuum = _float_spin(0.0, 100.0, 10.0, 1.0, 1, " Å")
        self.spin_cleave_vacuum.setToolTip("Total vacuum thickness along c (Å)")
        slab_row.addWidget(_cap("Layers"))
        slab_row.addWidget(self.spin_layers, 1)
        slab_row.addWidget(_cap("Vacuum"))
        slab_row.addWidget(self.spin_cleave_vacuum, 2)
        v.addLayout(slab_row)

        fix_row = QHBoxLayout()
        fix_row.setContentsMargins(0, 0, 0, 0)
        fix_row.setSpacing(4)
        self.spin_bulk_fix_bottom = _int_spin(0, 20, 0, "Auto-fix bottom K atomic layers (Selective dynamics)")
        fix_row.addWidget(_cap("Fix bottom"))
        fix_row.addWidget(self.spin_bulk_fix_bottom, 1)
        v.addLayout(fix_row)

        self.btn_cleave = _action_button(
            "Cleave to New Tab", "Open the slab as a new document; this bulk structure stays unchanged"
        )
        self.btn_cleave.clicked.connect(lambda _c=False: self._emit_bulk_cleave())
        v.addWidget(self.btn_cleave)

        self.chk_bulk_auto.toggled.connect(self._on_bulk_auto_toggled)
        for sp in (self.spin_bulk_nx, self.spin_bulk_ny, self.spin_bulk_min_size, self.spin_layers, self.spin_cleave_vacuum, self.spin_bulk_fix_bottom):
            sp.valueChanged.connect(lambda _v: self._schedule_preview())
        return page

    # ---- Page 1: Element Slab Builder ----

    def _build_element_page(self) -> QWidget:
        page = QWidget(self)
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 2, 0, 0)
        v.setSpacing(4)

        self.combo_elem = _combo(6, "Standard catalysis / battery element (FCC, BCC, HCP, Diamond)")
        for sym in _ELEMENT_ORDER:
            if sym in ELEMENT_BULK_SPECS:
                sp = ELEMENT_BULK_SPECS[sym]
                self.combo_elem.addItem(f"{sym} ({sp.crystal.upper()})", sym)
        self.combo_elem_facet = _combo(6, "Standard low-index facet preset (or Custom hkl)")
        v.addLayout(_row(self.combo_elem, self.combo_elem_facet, stretch=(3, 2)))

        # Lattice constants a (and c for HCP)
        self.spin_a = _float_spin(1.5, 15.0, 3.924, 0.01, 3, " Å")
        self.spin_a.setToolTip("Lattice constant a (Å) — editable for DFT PBE / RPBE / r2SCAN values")
        self.lbl_c = _cap("c")
        self.spin_c = _float_spin(1.5, 25.0, 4.282, 0.01, 3, " Å")
        self.spin_c.setToolTip("HCP lattice constant c (Å)")
        lat_row = QHBoxLayout()
        lat_row.setContentsMargins(0, 0, 0, 0)
        lat_row.setSpacing(4)
        lat_row.addWidget(_cap("a"))
        lat_row.addWidget(self.spin_a, 1)
        lat_row.addWidget(self.lbl_c)
        lat_row.addWidget(self.spin_c, 1)
        v.addLayout(lat_row)

        # Custom Miller indices (h, k, l)
        self.spin_elem_hkl = [_int_spin(-9, 9, 1, f"Element slab Miller index {n}") for n in "hkl"]
        f_row = QHBoxLayout()
        f_row.setContentsMargins(0, 0, 0, 0)
        f_row.setSpacing(4)
        for n, sp in zip("hkl", self.spin_elem_hkl):
            f_row.addWidget(_cap(n))
            f_row.addWidget(sp, 1)
        v.addLayout(f_row)

        # Lateral size: nx × ny + optional Auto >= min_size Å
        sz_row = QHBoxLayout()
        sz_row.setContentsMargins(0, 0, 0, 0)
        sz_row.setSpacing(4)
        self.spin_elem_nx = _int_spin(1, 12, 3, "Lateral repeats along a")
        self.spin_elem_ny = _int_spin(1, 12, 3, "Lateral repeats along b")
        sz_row.addWidget(_cap("nx"))
        sz_row.addWidget(self.spin_elem_nx, 1)
        sz_row.addWidget(_cap("ny"))
        sz_row.addWidget(self.spin_elem_ny, 1)
        v.addLayout(sz_row)

        eauto_row = QHBoxLayout()
        eauto_row.setContentsMargins(0, 0, 0, 0)
        eauto_row.setSpacing(4)
        self.chk_elem_auto = QCheckBox("Auto ≥ min size")
        self.chk_elem_auto.setChecked(False)
        self.chk_elem_auto.setToolTip("Automatically pick nx × ny so lateral image distance >= target Å")
        _shrinkable(self.chk_elem_auto)
        self.spin_elem_min_size = _float_spin(4.0, 30.0, 10.0, 1.0, 1, " Å")
        self.spin_elem_min_size.setEnabled(False)
        eauto_row.addWidget(self.chk_elem_auto, 3)
        eauto_row.addWidget(self.spin_elem_min_size, 2)
        v.addLayout(eauto_row)

        # Layers & vacuum
        lv_row = QHBoxLayout()
        lv_row.setContentsMargins(0, 0, 0, 0)
        lv_row.setSpacing(4)
        self.spin_elem_layers = _int_spin(1, 30, 4, "Number of atomic layers")
        self.spin_elem_vac = _float_spin(0.0, 100.0, 12.0, 1.0, 1, " Å")
        self.spin_elem_vac.setToolTip("Total vacuum thickness along c (Å)")
        lv_row.addWidget(_cap("Layers"))
        lv_row.addWidget(self.spin_elem_layers, 1)
        lv_row.addWidget(_cap("Vacuum"))
        lv_row.addWidget(self.spin_elem_vac, 2)
        v.addLayout(lv_row)

        # Fix bottom + Orthogonal cell
        fo_row = QHBoxLayout()
        fo_row.setContentsMargins(0, 0, 0, 0)
        fo_row.setSpacing(4)
        self.spin_elem_fix = _int_spin(0, 20, 2, "Auto-fix bottom K atomic layers (Selective dynamics)")
        self.chk_elem_ortho = QCheckBox("Orthogonal")
        self.chk_elem_ortho.setChecked(False)
        self.chk_elem_ortho.setToolTip("Use orthogonal 90° surface cell (FCC 111 / HCP 0001 / BCC 110)")
        _shrinkable(self.chk_elem_ortho)
        fo_row.addWidget(_cap("Fix bottom"))
        fo_row.addWidget(self.spin_elem_fix, 1)
        fo_row.addWidget(self.chk_elem_ortho, 2)
        v.addLayout(fo_row)

        self.btn_build_elem_slab = _action_button(
            "Build Slab → New Tab", "Generate element slab with these settings and open in a new tab"
        )
        self.btn_build_elem_slab.clicked.connect(lambda _c=False: self.element_slab_requested.emit(self.element_slab_params()))
        v.addWidget(self.btn_build_elem_slab)

        self.combo_elem.currentIndexChanged.connect(lambda _i: self._on_element_changed())
        self.combo_elem_facet.currentIndexChanged.connect(lambda _i: self._on_elem_facet_changed())
        self.chk_elem_auto.toggled.connect(self._on_elem_auto_toggled)
        self.chk_elem_ortho.toggled.connect(lambda _c: self._schedule_preview())
        for sp in self.spin_elem_hkl:
            sp.valueChanged.connect(self._on_elem_hkl_edited)
        for sp in (self.spin_a, self.spin_c, self.spin_elem_nx, self.spin_elem_ny, self.spin_elem_min_size, self.spin_elem_layers, self.spin_elem_vac, self.spin_elem_fix):
            sp.valueChanged.connect(lambda _v: self._schedule_preview())
        return page

    # ---- Mode & parameter sync ----

    def set_mode(self, mode: str) -> None:
        idx = 1 if str(mode).lower().startswith("elem") else 0
        self.btn_mode_elem.setChecked(idx == 1)
        self.btn_mode_bulk.setChecked(idx == 0)
        self.stack.setCurrentIndex(idx)
        self._schedule_preview()

    def _on_mode_changed(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        self._schedule_preview()

    def _on_element_changed(self) -> None:
        sym = str(self.combo_elem.currentData() or "Pt")
        spec = ELEMENT_BULK_SPECS[sym]
        self._syncing_ui = True
        try:
            self.spin_a.setValue(spec.a)
            is_hcp = spec.crystal == "hcp"
            self.lbl_c.setVisible(is_hcp)
            self.spin_c.setVisible(is_hcp)
            if is_hcp and spec.c is not None:
                self.spin_c.setValue(spec.c)
            self.combo_elem_facet.blockSignals(True)
            self.combo_elem_facet.clear()
            for hkl in spec.default_facets:
                self.combo_elem_facet.addItem(format_hkl_label(hkl, crystal=spec.crystal), hkl)
            self.combo_elem_facet.addItem("Custom", None)
            self.combo_elem_facet.setCurrentIndex(0)
            self.combo_elem_facet.blockSignals(False)
            h0 = spec.default_facets[0]
            for sp, val in zip(self.spin_elem_hkl, h0):
                sp.setValue(val)
        finally:
            self._syncing_ui = False
        self._sync_ortho_enabled()
        self._schedule_preview()

    def _on_elem_facet_changed(self) -> None:
        if self._syncing_ui:
            return
        hkl = self.combo_elem_facet.currentData()
        if hkl is not None:
            self._syncing_ui = True
            try:
                for sp, val in zip(self.spin_elem_hkl, hkl):
                    sp.setValue(int(val))
            finally:
                self._syncing_ui = False
        self._sync_ortho_enabled()
        self._schedule_preview()

    def _on_elem_hkl_edited(self, _val: int) -> None:
        if self._syncing_ui:
            return
        hkl = tuple(int(sp.value()) for sp in self.spin_elem_hkl)
        matched = -1
        for i in range(self.combo_elem_facet.count()):
            if self.combo_elem_facet.itemData(i) == hkl:
                matched = i
                break
        self.combo_elem_facet.blockSignals(True)
        self.combo_elem_facet.setCurrentIndex(matched if matched >= 0 else self.combo_elem_facet.count() - 1)
        self.combo_elem_facet.blockSignals(False)
        self._sync_ortho_enabled()
        self._schedule_preview()

    def _sync_ortho_enabled(self) -> None:
        sym = str(self.combo_elem.currentData() or "Pt")
        spec = ELEMENT_BULK_SPECS[sym]
        hkl = tuple(int(sp.value()) for sp in self.spin_elem_hkl)
        supported = (spec.crystal, hkl) in ORTHOGONAL_FACETS
        self.chk_elem_ortho.setEnabled(supported)
        if not supported and self.chk_elem_ortho.isChecked():
            self.chk_elem_ortho.blockSignals(True)
            self.chk_elem_ortho.setChecked(False)
            self.chk_elem_ortho.blockSignals(False)
        self.chk_elem_ortho.setToolTip(
            "Use orthogonal 90° surface cell (FCC 111 / HCP 0001 / BCC 110)"
            if supported
            else "Orthogonal cell option applies to FCC(111), HCP(0001) and BCC(110)"
        )

    def _on_elem_auto_toggled(self, checked: bool) -> None:
        self.spin_elem_min_size.setEnabled(checked)
        self.spin_elem_nx.setEnabled(not checked)
        self.spin_elem_ny.setEnabled(not checked)
        self._schedule_preview()

    def _on_bulk_auto_toggled(self, checked: bool) -> None:
        self.spin_bulk_min_size.setEnabled(checked)
        self.spin_bulk_nx.setEnabled(not checked)
        self.spin_bulk_ny.setEnabled(not checked)
        self._schedule_preview()

    def _on_bulk_facet_selected(self, _idx: int) -> None:
        if self._syncing_ui:
            return
        cand: FacetCandidate | None = self.combo_bulk_facet.currentData()
        if cand is None:
            return
        self._syncing_ui = True
        try:
            for sp, val in zip(self.spin_hkl, cand.hkl):
                sp.setValue(int(val))
            if not self.chk_bulk_auto.isChecked():
                self.spin_bulk_nx.setValue(cand.suggested_nx)
                self.spin_bulk_ny.setValue(cand.suggested_ny)
            self.set_bulk_terminations(cand.terminations)
        finally:
            self._syncing_ui = False
        self._schedule_preview()

    def _on_bulk_hkl_edited(self, _val: int) -> None:
        if self._syncing_ui:
            return
        hkl = tuple(int(sp.value()) for sp in self.spin_hkl)
        matched = -1
        for i in range(self.combo_bulk_facet.count()):
            cand = self.combo_bulk_facet.itemData(i)
            if cand is not None and tuple(cand.hkl) == hkl:
                matched = i
                break
        self.combo_bulk_facet.blockSignals(True)
        self.combo_bulk_facet.setCurrentIndex(matched if matched >= 0 else self.combo_bulk_facet.count() - 1)
        self.combo_bulk_facet.blockSignals(False)
        if hkl != (0, 0, 0) and self._bulk_analysis is not None:
            self.bulk_custom_hkl_requested.emit(hkl)
        self._schedule_preview()

    def set_bulk_analysis(self, res: BulkAnalysisResult | None, *, source_label: str = "", external: bool = False) -> None:
        """Populate candidate BFDH facets and terminations from a bulk analysis result."""
        self._bulk_analysis = res
        self._bulk_external_active = bool(external) if res is not None else False
        self._syncing_ui = True
        try:
            self.combo_bulk_facet.clear()
            if res is None:
                self.lbl_bulk_info.hide()
                self.combo_bulk_facet.addItem("Custom (hkl)", None)
                self.set_bulk_terminations(())
            else:
                src_txt = f"{source_label} · " if source_label else ""
                self.lbl_bulk_info.setText(
                    f"{src_txt}{res.formula} · {res.spacegroup_symbol} (#{res.spacegroup_number}, {res.crystal_system})"
                )
                self.lbl_bulk_info.show()
                for cand in res.facets:
                    self.combo_bulk_facet.addItem(
                        f"{cand.label} · d={cand.d_hkl:.2f} Å · {cand.a_len:.1f}×{cand.b_len:.1f} Å",
                        cand,
                    )
                self.combo_bulk_facet.addItem("Custom (hkl)", None)
                if res.facets:
                    first = res.facets[0]
                    self.combo_bulk_facet.setCurrentIndex(0)
                    for sp, val in zip(self.spin_hkl, first.hkl):
                        sp.setValue(int(val))
                    self.spin_bulk_nx.setValue(first.suggested_nx)
                    self.spin_bulk_ny.setValue(first.suggested_ny)
                    self.set_bulk_terminations(first.terminations)
        finally:
            self._syncing_ui = False
        self.set_bulk_enabled(enabled=self._last_bulk_enabled, tooltip=self._last_bulk_tooltip)
        self._schedule_preview()

    def set_bulk_terminations(self, terms: tuple[TerminationInfo, ...] | list[TerminationInfo]) -> None:
        self._bulk_terminations = list(terms)
        self.combo_termination.blockSignals(True)
        self.combo_termination.clear()
        if not self._bulk_terminations:
            self.combo_termination.addItem("Default cut", -1)
        else:
            for t in self._bulk_terminations:
                self.combo_termination.addItem(t.label, t.index)
        self.combo_termination.setCurrentIndex(0)
        self.combo_termination.blockSignals(False)

    def set_preview(self, preview: SlabPreview | None, *, error: str = "") -> None:
        if error:
            self.lbl_preview.setProperty("warn", "true")
            self.lbl_preview.style().unpolish(self.lbl_preview)
            self.lbl_preview.style().polish(self.lbl_preview)
            self.lbl_preview.setText(error)
            return
        self.lbl_preview.setProperty("warn", "false")
        self.lbl_preview.style().unpolish(self.lbl_preview)
        self.lbl_preview.style().polish(self.lbl_preview)
        if preview is not None:
            self.lbl_preview.setText(preview.summary)
        else:
            self.lbl_preview.setText("Adjust parameters to preview cell size & atom count.")

    # ---- Params ----

    def element_slab_params(self) -> dict[str, Any]:
        sym = str(self.combo_elem.currentData() or "Pt")
        spec = ELEMENT_BULK_SPECS[sym]
        auto = bool(self.chk_elem_auto.isChecked())
        return {
            "element": sym,
            "hkl": [int(sp.value()) for sp in self.spin_elem_hkl],
            "a": float(self.spin_a.value()),
            "c": float(self.spin_c.value()) if spec.crystal == "hcp" else None,
            "nx": None if auto else int(self.spin_elem_nx.value()),
            "ny": None if auto else int(self.spin_elem_ny.value()),
            "min_size": float(self.spin_elem_min_size.value()) if auto else None,
            "layers": int(self.spin_elem_layers.value()),
            "vacuum": float(self.spin_elem_vac.value()),
            "orthogonal": bool(self.chk_elem_ortho.isChecked()),
            "fix_bottom_layers": int(self.spin_elem_fix.value()),
        }

    def cleave_params(self) -> dict[str, Any]:
        """Plain cleave parameters ``{"hkl", "layers", "vacuum"}``."""
        return {
            "hkl": [int(sp.value()) for sp in self.spin_hkl],
            "layers": int(self.spin_layers.value()),
            "vacuum": float(self.spin_cleave_vacuum.value()),
        }

    def bulk_cleave_params(self) -> dict[str, Any]:
        auto = bool(self.chk_bulk_auto.isChecked())
        t_data = self.combo_termination.currentData()
        return {
            "hkl": [int(sp.value()) for sp in self.spin_hkl],
            "layers": int(self.spin_layers.value()),
            "nx": None if auto else int(self.spin_bulk_nx.value()),
            "ny": None if auto else int(self.spin_bulk_ny.value()),
            "min_size": float(self.spin_bulk_min_size.value()) if auto else None,
            "vacuum": float(self.spin_cleave_vacuum.value()),
            "termination_index": int(t_data) if isinstance(t_data, int) and t_data >= 0 else 0,
            "fix_bottom_layers": int(self.spin_bulk_fix_bottom.value()),
            "use_external_bulk": self._bulk_external_active,
        }

    def _needs_bulk_cleave(self) -> bool:
        t_data = self.combo_termination.currentData()
        return (
            self._bulk_external_active
            or self._bulk_analysis is not None
            or self.chk_bulk_auto.isChecked()
            or int(self.spin_bulk_nx.value()) > 1
            or int(self.spin_bulk_ny.value()) > 1
            or int(self.spin_bulk_fix_bottom.value()) > 0
            or (isinstance(t_data, int) and t_data >= 0)
        )

    def _emit_bulk_cleave(self) -> None:
        if self._needs_bulk_cleave():
            self.bulk_cleave_requested.emit(self.bulk_cleave_params())
        else:
            # Journaled cleave_surface passes vacuum to ASE surface() (added on both sides)
            params = self.cleave_params()
            params["vacuum"] = float(params["vacuum"]) / 2.0
            self.cleave_requested.emit(params)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._schedule_preview()

    def _schedule_preview(self) -> None:
        if not self._syncing_ui and self.isVisible():
            self._preview_timer.start()

    def _emit_preview_request(self) -> None:
        if self.stack.currentIndex() == 1:
            self.preview_requested.emit("element", self.element_slab_params())
        elif self._bulk_analysis is not None:
            self.preview_requested.emit("bulk", self.bulk_cleave_params())
        else:
            self.set_preview(None, error="")
            self.lbl_preview.setText("Click Analyze or Browse… to inspect facets & preview.")

    def set_bulk_enabled(self, *, enabled: bool, tooltip: str) -> None:
        """Enable/disable active-bulk controls (external browsed bulk stays cleavable if loaded)."""
        self._last_bulk_enabled = bool(enabled)
        self._last_bulk_tooltip = str(tooltip)
        self.btn_analyze_active.setEnabled(enabled)
        self.btn_analyze_active.setToolTip(
            "Detect space group, BFDH cleavage planes & surface terminations on current crystal" if enabled else tooltip
        )
        can_cleave = enabled or self._bulk_external_active
        self.btn_cleave.setEnabled(can_cleave)
        self.btn_cleave.setToolTip(
            "Open the slab as a new document; this bulk structure stays unchanged" if can_cleave else tooltip
        )
