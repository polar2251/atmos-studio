"""Inspector Analysis module view: RDF, CN histogram, a-CNA, Displacement, MSD, NEB & 2-Doc Compare.

A pure view emitting plain parameters; :class:`AnalysisControllerMixin` owns computation,
per-atom scalar/vector updates, Data Drawer plot publishing, and brushing back into the viewport.
Solid hex borders only; every control fits cleanly at 1024×768 with zero clipping or overflow.
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .edit_widgets import AMBER_TEXT, _action_button, _float_spin, _int_spin, _shrinkable
from .theme import PALETTE
from .widgets import StyledComboBox

_PANEL_QSS = (
    f"QLabel#AnaCaption {{ color: {PALETTE['text_muted']}; font-weight: 600; }}"
    f"QLabel#AnaHint {{ color: {PALETTE['text_muted']}; }}"
    f"QLabel#AnaStatus {{ color: {PALETTE['text_muted']}; }}"
    f"QLabel#AnaStatus[warn=\"true\"] {{ color: {AMBER_TEXT}; }}"
)


def _caption(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setObjectName("AnaCaption")
    lbl.setWordWrap(True)
    _shrinkable(lbl)
    return lbl


def _combo(min_chars: int, tip: str) -> StyledComboBox:
    c = StyledComboBox()
    c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    c.setMinimumContentsLength(min_chars)
    c.setToolTip(tip)
    _shrinkable(c)
    return c


def _compact_button(text: str, tip: str, *, tonal: bool = True) -> QPushButton:
    btn = _action_button(text, tip, tonal=tonal)
    btn.setMinimumWidth(0)
    return btn


def _row(*widgets: QWidget, stretch: tuple[int, ...] | None = None) -> QHBoxLayout:
    r = QHBoxLayout()
    r.setContentsMargins(0, 0, 0, 0)
    r.setSpacing(4)
    for i, w in enumerate(widgets):
        r.addWidget(w, stretch[i] if stretch else 1)
    return r


class AnalysisPanel(QWidget):
    """Controls for OVITO-style structural, trajectory, and 2-document quantitative analysis."""

    rdf_requested = Signal(object)  # {"pair", "r_max", "n_bins"}
    cn_requested = Signal(str)  # element or ""
    acna_requested = Signal(bool)  # color_by_acna
    displacement_requested = Signal(object)  # {"ref_mode", "mic", "remove_com"}
    msd_requested = Signal(object)  # {"element", "dt_fs", "remove_com"}
    neb_requested = Signal()
    compare_requested = Signal(object)  # {"target", "kabsch"}
    compare_split_requested = Signal(object)  # target

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("AnalysisPanel")
        self.setMinimumWidth(0)
        self.setStyleSheet(_PANEL_QSS)

        self._last_elements: tuple[str, ...] | None = None
        self._last_compare_targets: tuple[tuple[int, str], ...] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # ---- Local Structure ----
        root.addWidget(_caption("Radial Distribution (RDF)"))
        self.combo_rdf_pair = _combo(6, "Total or partial element pair g_AB(r)")
        self.combo_rdf_pair.addItem("All–All", "")
        self.spin_rdf_rmax = _float_spin(1.5, 15.0, 6.0, 0.5, 1)
        self.spin_rdf_rmax.setSuffix(" Å")
        self.spin_rdf_rmax.setMinimumWidth(0)
        self.spin_rdf_rmax.setToolTip("Maximum RDF cutoff radius (Å)")
        self.spin_rdf_bins = _int_spin(20, 1000, 120, "Number of radial histogram bins")
        self.spin_rdf_bins.setMinimumWidth(0)
        root.addLayout(_row(self.combo_rdf_pair, self.spin_rdf_rmax, self.spin_rdf_bins, stretch=(3, 2, 2)))
        self.btn_rdf = _compact_button("Compute RDF", "Compute g(r) and running coordination N(r) in the Plot drawer")
        root.addWidget(self.btn_rdf)

        root.addWidget(_caption("Coordination & Adaptive CNA"))
        self.combo_cn_elem = _combo(5, "Filter CN histogram to one element (or All)")
        self.combo_cn_elem.addItem("All", "")
        self.btn_cn = _compact_button("CN Hist", "Plot CN histogram (click/drag bars to brush selection)")
        root.addLayout(_row(self.combo_cn_elem, self.btn_cn, stretch=(2, 3)))

        self.btn_acna = _compact_button("Run a-CNA", "Classify FCC / HCP / BCC / ICO per atom and plot distribution")
        self.btn_acna_color = _compact_button("Color a-CNA", "Run a-CNA and color atoms by structure_type", tonal=False)
        root.addLayout(_row(self.btn_acna, self.btn_acna_color))

        # ---- Trajectory & Dynamics ----
        root.addWidget(_caption("Trajectory & Dynamics"))
        self.combo_disp_ref = _combo(6, "Reference frame for displacement vectors Δr")
        self.combo_disp_ref.addItem("Frame 0", "frame0")
        self.combo_disp_ref.addItem("Previous", "prev")
        self.chk_disp_mic = QCheckBox("MIC")
        self.chk_disp_mic.setChecked(True)
        self.chk_disp_mic.setToolTip("Apply periodic minimum-image convention")
        self.chk_disp_com = QCheckBox("No COM")
        self.chk_disp_com.setChecked(False)
        self.chk_disp_com.setToolTip("Subtract mass-weighted center-of-mass drift for displacement")
        self.btn_disp = _compact_button("Displacement", "Compute Δr vectors, display 3D arrows & plot |Δr|")
        root.addLayout(_row(self.combo_disp_ref, self.chk_disp_mic, self.chk_disp_com, stretch=(3, 1, 2)))
        root.addWidget(self.btn_disp)

        self.combo_msd_elem = _combo(5, "Element for MSD & Einstein diffusion coefficient D")
        self.combo_msd_elem.addItem("All", "")
        self.spin_msd_dt = _float_spin(0.1, 10000.0, 1.0, 1.0, 1)
        self.spin_msd_dt.setSuffix(" fs")
        self.spin_msd_dt.setMinimumWidth(0)
        self.spin_msd_dt.setToolTip("Time interval between consecutive trajectory frames (fs)")
        self.chk_msd_com = QCheckBox("No COM")
        self.chk_msd_com.setChecked(True)
        self.chk_msd_com.setToolTip("Remove mass-weighted center-of-mass drift during MSD (recommended)")
        self.btn_msd = _compact_button("MSD / D", "Compute unwrapped NPT-safe MSD(t) and diffusion coefficient D")
        self.btn_neb = _compact_button("NEB Barrier", "Plot NEB reaction coordinate, Hermite spline & energy barrier", tonal=False)
        root.addLayout(_row(self.combo_msd_elem, self.spin_msd_dt, self.chk_msd_com, stretch=(2, 2, 2)))
        root.addLayout(_row(self.btn_msd, self.btn_neb))

        # ---- 2-Document Quantitative Comparison ----
        root.addWidget(_caption("2-Document Comparison (Δr / RMSD)"))
        self.combo_compare_target = _combo(7, "Select another open tab or browse a structure file")
        self.combo_compare_target.addItem("Browse file…", "__browse__")
        self.chk_compare_kabsch = QCheckBox("Kabsch")
        self.chk_compare_kabsch.setToolTip("Rigid-body alignment for non-periodic molecules")
        root.addLayout(_row(self.combo_compare_target, self.chk_compare_kabsch, stretch=(3, 1)))
        self.btn_compare = _compact_button("Compare Δr", "Compute RMSD, max |Δr|, ΔV% & show displacement arrows")
        self.btn_compare_split = _compact_button("Split View", "Open target side-by-side in Split Compare", tonal=False)
        root.addLayout(_row(self.btn_compare, self.btn_compare_split))

        self.chk_open_in_window = QCheckBox("Open in new window")
        self.chk_open_in_window.setChecked(False)
        self.chk_open_in_window.setToolTip("Automatically show computed graphs in a separate resizable window")
        _shrinkable(self.chk_open_in_window)
        root.addWidget(self.chk_open_in_window)

        self.lbl_analysis_status = QLabel("")
        self.lbl_analysis_status.setObjectName("AnaStatus")
        self.lbl_analysis_status.setWordWrap(True)
        _shrinkable(self.lbl_analysis_status)
        self.lbl_analysis_status.setProperty("warn", "false")
        self.lbl_analysis_status.hide()
        root.addWidget(self.lbl_analysis_status)

        # Wiring (always absorb QPushButton.clicked(checked) cleanly)
        self.btn_rdf.clicked.connect(
            lambda _c=False: self.rdf_requested.emit(
                {
                    "pair": str(self.combo_rdf_pair.currentData() or ""),
                    "r_max": float(self.spin_rdf_rmax.value()),
                    "n_bins": int(self.spin_rdf_bins.value()),
                }
            )
        )
        self.btn_cn.clicked.connect(lambda _c=False: self.cn_requested.emit(str(self.combo_cn_elem.currentData() or "")))
        self.btn_acna.clicked.connect(lambda _c=False: self.acna_requested.emit(False))
        self.btn_acna_color.clicked.connect(lambda _c=False: self.acna_requested.emit(True))
        self.btn_disp.clicked.connect(
            lambda _c=False: self.displacement_requested.emit(
                {
                    "ref_mode": str(self.combo_disp_ref.currentData() or "frame0"),
                    "mic": bool(self.chk_disp_mic.isChecked()),
                    "remove_com": bool(self.chk_disp_com.isChecked()),
                }
            )
        )
        self.btn_msd.clicked.connect(
            lambda _c=False: self.msd_requested.emit(
                {
                    "element": str(self.combo_msd_elem.currentData() or ""),
                    "dt_fs": float(self.spin_msd_dt.value()),
                    "remove_com": bool(self.chk_msd_com.isChecked()),
                }
            )
        )
        self.btn_neb.clicked.connect(lambda _c=False: self.neb_requested.emit())
        self.btn_compare.clicked.connect(
            lambda _c=False: self.compare_requested.emit(
                {
                    "target": self.combo_compare_target.currentData(),
                    "kabsch": bool(self.chk_compare_kabsch.isChecked()),
                }
            )
        )
        self.btn_compare_split.clicked.connect(lambda _c=False: self.compare_split_requested.emit(self.combo_compare_target.currentData()))

    def set_elements(self, elements: Sequence[str]) -> None:
        uniq = tuple(sorted({str(e) for e in elements if str(e).strip()}))
        if uniq == self._last_elements:
            return
        self._last_elements = uniq
        cur_pair = str(self.combo_rdf_pair.currentData() or "")
        cur_cn = str(self.combo_cn_elem.currentData() or "")
        cur_msd = str(self.combo_msd_elem.currentData() or "")

        self.combo_rdf_pair.blockSignals(True)
        self.combo_rdf_pair.clear()
        self.combo_rdf_pair.addItem("All–All", "")
        for i, a in enumerate(uniq):
            for b in uniq[i:]:
                self.combo_rdf_pair.addItem(f"{a}–{b}", f"{a}-{b}")
        k = self.combo_rdf_pair.findData(cur_pair)
        self.combo_rdf_pair.setCurrentIndex(k if k >= 0 else 0)
        self.combo_rdf_pair.blockSignals(False)

        for combo, keep in ((self.combo_cn_elem, cur_cn), (self.combo_msd_elem, cur_msd)):
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("All", "")
            for el in uniq:
                combo.addItem(el, el)
            idx = combo.findData(keep)
            combo.setCurrentIndex(idx if idx >= 0 else 0)
            combo.blockSignals(False)

    def set_compare_targets(self, tabs: Sequence[tuple[int, str]]) -> None:
        key = tuple((int(i), str(t)) for i, t in tabs)
        if key == self._last_compare_targets:
            return
        self._last_compare_targets = key
        cur = self.combo_compare_target.currentData()
        self.combo_compare_target.blockSignals(True)
        self.combo_compare_target.clear()
        for idx, title in key:
            self.combo_compare_target.addItem(f"Tab: {title}", int(idx))
        self.combo_compare_target.addItem("Browse file…", "__browse__")
        pos = self.combo_compare_target.findData(cur)
        self.combo_compare_target.setCurrentIndex(pos if pos >= 0 else 0)
        self.combo_compare_target.blockSignals(False)

    def set_context_state(self, *, has_structure: bool, n_frames: int, has_neb_energies: bool) -> None:
        is_traj = n_frames > 1
        for w in (self.btn_rdf, self.btn_cn, self.btn_acna, self.btn_acna_color, self.btn_compare):
            w.setEnabled(has_structure)
        for w in (self.btn_disp, self.btn_msd):
            w.setEnabled(has_structure and is_traj)
        self.btn_neb.setEnabled(has_structure and has_neb_energies)
        self.btn_compare_split.setEnabled(has_structure)

    def set_status(self, text: str, *, warn: bool = False) -> None:
        clean = str(text or "").strip()
        if not clean:
            self.lbl_analysis_status.hide()
            return
        self.lbl_analysis_status.setProperty("warn", "true" if warn else "false")
        self.lbl_analysis_status.style().unpolish(self.lbl_analysis_status)
        self.lbl_analysis_status.style().polish(self.lbl_analysis_status)
        self.lbl_analysis_status.setText(clean)
        self.lbl_analysis_status.show()
