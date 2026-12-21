"""Unit and GUI tests for QA feedback polish (#1-#6): Fermi UI, wheel guard, lock markers, selected adsorb, and molecular/LAMMPS-mol MSD."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QLabel, QMenu, QScrollArea, QSlider, QSpinBox, QVBoxLayout, QWidget

from atmos_studio.core.analysis import compute_msd, identify_molecules
from atmos_studio.core.frame_store import FrameStore
from atmos_studio.core.slab_builder import build_element_slab
from atmos_studio.qt_gui import state_history
from atmos_studio.qt_gui.analysis_controller import AnalysisControllerMixin
from atmos_studio.qt_gui.volumetric_widgets import VolumetricAnalysisPanel
from atmos_studio.qt_gui.window import AtomicStudioQtWindow


def _write_lammps_mol_trj(path: Path) -> None:
    """Write a 6-frame LAMMPS dump with 2 H2O molecules (mol=1 stationary, mol=2 drifting +0.5 Å/frame along x) straddling PBC."""
    L = 10.0
    lines: list[str] = []
    for f in range(6):
        dx = 0.5 * f
        # Mol 1 (stationary, straddling x=0/10 boundary: O at 9.9, H at 0.5, 9.4)
        # Mol 2 (drifting uniformly +dx along x, wrapped into [0, L))
        atoms = [
            (1, 1, 1, "O", 9.90, 2.00, 2.00),
            (2, 1, 2, "H", 0.50, 2.50, 2.00),
            (3, 1, 2, "H", 9.40, 2.50, 2.00),
            (4, 2, 1, "O", (5.00 + dx) % L, 7.00, 5.00),
            (5, 2, 2, "H", (5.80 + dx) % L, 7.50, 5.00),
            (6, 2, 2, "H", (4.20 + dx) % L, 7.50, 5.00),
        ]
        lines.extend(
            [
                "ITEM: TIMESTEP",
                str(f * 10),
                "ITEM: NUMBER OF ATOMS",
                str(len(atoms)),
                "ITEM: BOX BOUNDS pp pp pp",
                f"0.0 {L}",
                f"0.0 {L}",
                f"0.0 {L}",
                "ITEM: ATOMS id mol type element x y z",
            ]
        )
        for aid, mid, typ, el, x, y, z in atoms:
            lines.append(f"{aid} {mid} {typ} {el} {x:.4f} {y:.4f} {z:.4f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestLammpsMolAndMsdTargets(unittest.TestCase):
    def test_lammps_trj_mol_column_and_molecule_com_msd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trj = Path(tmp) / "electrolyte.lammpstrj"
            _write_lammps_mol_trj(trj)
            store = FrameStore(path=trj)
            self.assertEqual(len(store), 6)
            f0 = store[0]
            self.assertEqual(f0["scalars"]["mol_id"], [1, 1, 1, 2, 2, 2])

            mols, src = identify_molecules(f0)
            self.assertEqual(src, "lammps_mol")
            self.assertEqual(len(mols), 2)
            self.assertEqual([m.mol_id for m in mols], [1, 2])
            self.assertEqual([m.formula for m in mols], ["H2O", "H2O"])

            # Mol 2 moves at 0.5 Å/frame (dt=1 fs -> lag k has MSD = (0.5*k)^2 = 0.25 * k^2) with remove_com=False
            res_m2 = compute_msd(store, group_by="molecule", mol_ids=[2], dt_fs=1.0, remove_com=False)
            self.assertIn("H2O", res_m2.by_element)
            self.assertAlmostEqual(float(res_m2.total_msd[1]), 0.25, delta=1e-4)
            self.assertAlmostEqual(float(res_m2.total_msd[2]), 1.00, delta=1e-4)

            # Mol 1 is stationary (MSD == 0.0 even though its H atoms straddle x=0/10 PBC!)
            res_m1 = compute_msd(store, group_by="molecule", mol_ids=[1], dt_fs=1.0, remove_com=False)
            self.assertAlmostEqual(float(res_m1.total_msd[1]), 0.0, delta=1e-6)

            # Selected atoms MSD (atom index 3 = O of mol 2 only)
            res_sel = compute_msd(store, atom_indices=[3], dt_fs=1.0, remove_com=False)
            self.assertEqual(list(res_sel.by_element.keys()), ["O"])
            self.assertAlmostEqual(float(res_sel.total_msd[1]), 0.25, delta=1e-4)

            # With remove_com=True: equal-mass mol1 & mol2 move at -0.25 and +0.25 Å/frame -> MSD[k] = 0.0625 * k^2
            res_com = compute_msd(store, group_by="molecule", dt_fs=1.0, remove_com=True)
            self.assertAlmostEqual(float(res_com.total_msd[1]), 0.0625, delta=1e-4)
            self.assertAlmostEqual(float(res_com.total_msd[2]), 0.2500, delta=1e-4)

            # Bond-graph fallback (no mol column): still identifies 2 H2O molecules across PBC
            no_mol_frames = []
            for k in range(len(store)):
                fr = store[k]
                fr["scalars"] = {kk: vv for kk, vv in (fr.get("scalars") or {}).items() if kk != "mol_id"}
                no_mol_frames.append(fr)
            mols_bond, src_bond = identify_molecules(no_mol_frames[0])
            self.assertEqual(src_bond, "bonds")
            self.assertEqual(len(mols_bond), 2)
            res_bond = compute_msd(no_mol_frames, group_by="molecule", dt_fs=1.0, remove_com=True)
            self.assertAlmostEqual(float(res_bond.total_msd[1]), 0.0625, delta=1e-4)

            # LAMMPS full-style unbonded ions (mol=0): each Li gets its own 1-atom group (NOT merged Li2!)
            ion_frames = []
            for f in range(5):
                ion_frames.append(
                    {
                        "symbols": ["Li", "Li", "P", "F", "F", "F", "F", "F", "F"],
                        "positions": [
                            [(1.0 + 0.4 * f) % 12.0, 1.0, 1.0],
                            [(6.0 - 0.4 * f) % 12.0, 6.0, 6.0],
                            [3.0, 3.0, 3.0],
                            [4.6, 3.0, 3.0], [1.4, 3.0, 3.0], [3.0, 4.6, 3.0],
                            [3.0, 1.4, 3.0], [3.0, 3.0, 4.6], [3.0, 3.0, 1.4],
                        ],
                        "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
                        "pbc": [True, True, True],
                        "has_cell": True,
                        "scalars": {"mol_id": [0, 0, 1, 1, 1, 1, 1, 1, 1]},
                    }
                )
            ion_mols, ion_src = identify_molecules(ion_frames[0])
            self.assertEqual(ion_src, "lammps_mol")
            self.assertEqual(sorted(m.formula for m in ion_mols), ["F6P", "Li", "Li"])
            # Order-insensitive formula match ("PF6" matches "F6P") + combined "Li, PF6" keeps both!
            res_pf6 = compute_msd(ion_frames, group_by="molecule", molecule_formulas=["Li", "PF6"], remove_com=False)
            self.assertEqual(set(res_pf6.by_element.keys()), {"Li", "F6P"})
            # Each Li moves ±0.4 Å/frame -> single-ion MSD[1] == 0.16 (NOT 0.08 or 0.0 from merging!)
            self.assertAlmostEqual(float(res_pf6.by_element["Li"][1]), 0.16, delta=1e-4)

            # Filter parser handles multi-element, combined Li + PF6, and mol ID ranges
            self.assertEqual(
                AnalysisControllerMixin._parse_msd_filter("", "O, H", {"O", "H"}),
                ("element", ["O", "H"], None, None, False),
            )
            self.assertEqual(
                AnalysisControllerMixin._parse_msd_filter("", "Li, PF6", {"Li", "P", "F"}),
                ("molecule", None, ["Li", "PF6"], None, False),
            )
            self.assertEqual(
                AnalysisControllerMixin._parse_msd_filter("", "mol:1-3, 5", {"O", "H"}),
                ("molecule", None, None, [1, 2, 3, 5], False),
            )
            self.assertEqual(
                AnalysisControllerMixin._parse_msd_filter("__mol_all__", "H2O, F6P", {"O", "H", "F", "P"}),
                ("molecule", None, ["H2O", "F6P"], None, False),
            )


class TestQaPolishGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._qs_path = str(Path(self._tmp.name) / "studio.ini")
        self._qs_patch = mock.patch.object(
            state_history,
            "_studio_qsettings",
            lambda: QSettings(self._qs_path, QSettings.Format.IniFormat),
        )
        self._qs_patch.start()
        self.win = AtomicStudioQtWindow()
        self.win.confirm_unsaved_edits = False
        self.win.resize(1280, 800)
        self.win.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.win.close()
        self.app.processEvents()
        self._qs_patch.stop()
        self._tmp.cleanup()

    def test_fermi_subscript_and_unset_special_text(self) -> None:
        panel = VolumetricAnalysisPanel()
        self.assertEqual(panel.spin_fermi.specialValueText(), "unset")
        self.assertNotIn("—", panel.spin_fermi.specialValueText())
        labels = [lbl.text() for lbl in panel.findChildren(QLabel)]
        self.assertIn("E<sub>F</sub>", labels)

    def test_wheel_events_never_change_spinbox_combo_or_slider(self) -> None:
        win = self.win
        sb = win.build_operations_panel.slab_builder
        before_layers = sb.spin_layers.value()
        before_elem = sb.combo_elem.currentIndex()

        def _wheel(target) -> None:
            ev = QWheelEvent(
                QPointF(5.0, 5.0),
                QPointF(5.0, 5.0),
                QPoint(0, 0),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            QApplication.sendEvent(target, ev)

        _wheel(sb.spin_layers)
        _wheel(sb.combo_elem)
        self.assertEqual(sb.spin_layers.value(), before_layers)
        self.assertEqual(sb.combo_elem.currentIndex(), before_elem)

        sliders = win.findChildren(QSlider)
        if sliders:
            sl = sliders[0]
            before_sl = sl.value()
            _wheel(sl)
            self.assertEqual(sl.value(), before_sl)

        # Plain QSpinBox inside a QScrollArea: value stays fixed AND scroll area scrolls!
        area = QScrollArea(win)
        area.resize(200, 100)
        holder = QWidget()
        v = QVBoxLayout(holder)
        plain_spin = QSpinBox(holder)
        plain_spin.setRange(0, 100)
        plain_spin.setValue(42)
        v.addWidget(plain_spin)
        spacer = QWidget(holder)
        spacer.setFixedHeight(400)
        v.addWidget(spacer)
        area.setWidget(holder)
        area.setWidgetResizable(True)
        area.show()
        self.app.processEvents()
        bar = area.verticalScrollBar()
        bar.setValue(0)
        ev_down = QWheelEvent(
            QPointF(5.0, 5.0),
            QPointF(5.0, 5.0),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(plain_spin, ev_down)
        self.app.processEvents()
        self.assertEqual(plain_spin.value(), 42)
        self.assertGreater(bar.value(), 0)
        area.deleteLater()

        # TopModeBar overflow '▾' click builds & invokes QMenu cleanly without NameError
        for _ in range(4):
            win._on_nav_mode_clicked(-2)
        win.top_mode_bar.setMaximumWidth(190)
        win.top_mode_bar.resize(190, 40)
        self.app.processEvents()
        segs = win.top_mode_bar._segment_rects()
        ov_rect = next(r for idx, _, _, r in segs if idx == win.top_mode_bar._overflow_id)
        opened_menus: list[list[str]] = []

        class _FakeMenu(QMenu):
            def exec(self, *_a, **_kw):  # type: ignore[override]
                opened_menus.append([a.text() for a in self.actions()])
                return None

        with mock.patch("atmos_studio.qt_gui.widgets.QMenu", _FakeMenu):
            click_pt = QPointF(ov_rect.center())
            ev_click = QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                click_pt,
                click_pt,
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            win.top_mode_bar.mousePressEvent(ev_click)
        self.assertEqual(len(opened_menus), 1)
        self.assertGreater(len(opened_menus[0]), 0)

    def test_lock_marker_toggle_and_selected_atom_adsorb(self) -> None:
        win = self.win
        self.assertTrue(win.viewport.show_fixed_markers)
        win.build_operations_panel.chk_show_fixed_markers.setChecked(False)
        self.assertFalse(win.viewport.show_fixed_markers)
        win.build_operations_panel.chk_show_fixed_markers.setChecked(True)
        self.assertTrue(win.viewport.show_fixed_markers)

        # Build Pt(111) 3x3x3 slab and select a specific top-layer Pt atom -> Adsorb CO directly above it!
        slab, _ = build_element_slab("Pt", hkl=(1, 1, 1), nx=3, ny=3, layers=3, vacuum=12.0)
        from atmos_studio.convert import export_structure_file
        import time

        p = Path(self._tmp.name) / "pt111.vasp"
        export_structure_file(p, slab, scope="unit", fmt="vasp")
        win.open_path(str(p))
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8.0:
            self.app.processEvents()
            if win._structure_cache is not None and not win._edit_block_reason():
                break
            time.sleep(0.02)

        unit = win.doc.unit_structure
        pos = np.asarray(unit["positions"], dtype=np.float64)
        top_z = float(pos[:, 2].max())
        top_indices = [i for i in range(len(pos)) if pos[i, 2] >= top_z - 0.5]
        # Pick a non-zero top-layer atom explicitly
        chosen = top_indices[-1]
        win._selected_atoms = {chosen}
        win._selection_order = [chosen]

        ok = win.adsorb_library_fragment("CO", site_kind="top", height=2.0)
        self.assertTrue(ok)
        new_pos = np.asarray(win.doc.unit_structure["positions"], dtype=np.float64)
        new_syms = win.doc.unit_structure["symbols"]
        c_idx = new_syms.index("C")
        # Carbon must sit directly above the chosen Pt atom in xy!
        xy_dist = float(np.linalg.norm(new_pos[c_idx, :2] - pos[chosen, :2]))
        self.assertLess(xy_dist, 0.25)


if __name__ == "__main__":
    unittest.main()
