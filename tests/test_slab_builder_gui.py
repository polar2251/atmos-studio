"""GUI integration tests for the Element & Custom-Bulk/Oxide Slab Builder."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from atmos_studio.convert import export_structure_file
from atmos_studio.core.edit_journal import fixed_uids
from atmos_studio.qt_gui import state_history
from atmos_studio.qt_gui.window import AtomicStudioQtWindow


def _rutile_tio2_bulk_dict() -> dict:
    a, c, u = 4.594, 2.959, 0.305
    cell = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, c]]
    frac = [
        ("Ti", [0.0, 0.0, 0.0]),
        ("Ti", [0.5, 0.5, 0.5]),
        ("O", [u, u, 0.0]),
        ("O", [1.0 - u, 1.0 - u, 0.0]),
        ("O", [0.5 + u, 0.5 - u, 0.5]),
        ("O", [0.5 - u, 0.5 + u, 0.5]),
    ]
    cell_arr = np.asarray(cell, dtype=np.float64)
    return {
        "symbols": [s for s, _ in frac],
        "positions": [(np.asarray(f) @ cell_arr).tolist() for _, f in frac],
        "cell": cell,
        "pbc": [True, True, True],
        "has_cell": True,
    }


def _wait_loaded(app: QApplication, win: AtomicStudioQtWindow, *, min_atoms: int = 1, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        sc = getattr(win, "_structure_cache", None)
        if sc is not None and len(sc.get("symbols", [])) >= min_atoms and not win._edit_block_reason():
            return
        time.sleep(0.02)
    raise AssertionError(f"Structure did not finish loading within {timeout}s (reason={win._edit_block_reason()!r})")


class TestSlabBuilderGUI(unittest.TestCase):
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
        self.win._derived_structure_dir = Path(self._tmp.name) / "derived"
        self.win.confirm_unsaved_edits = False
        self.win.resize(1280, 800)
        self.win.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.win.close()
        self.app.processEvents()
        self._qs_patch.stop()
        self._tmp.cleanup()

    def test_element_slab_from_welcome_and_second_tab_with_fixed_layers(self) -> None:
        win = self.win
        win.reveal_slab_builder(mode="element")
        self.app.processEvents()
        sb = win.build_operations_panel.slab_builder

        # Build Pt(111) from Welcome screen with custom PBE a, Auto >= 10 Å, Ortho, Fix bottom 2
        sb.combo_elem.setCurrentIndex(sb.combo_elem.findData("Pt"))
        sb.spin_a.setValue(3.970)
        sb.chk_elem_auto.setChecked(True)
        sb.spin_elem_min_size.setValue(10.0)
        sb.chk_elem_ortho.setChecked(True)
        sb.spin_elem_layers.setValue(4)
        sb.spin_elem_vac.setValue(12.0)
        sb.spin_elem_fix.setValue(2)
        sb._emit_preview_request()
        self.app.processEvents()

        self.assertIn("atoms", sb.lbl_preview.text())
        self.assertEqual(sb.lbl_preview.property("warn"), "false")

        path1 = win.build_element_slab_to_new_tab(sb.element_slab_params())
        self.assertIsNotNone(path1)
        _wait_loaded(self.app, win, min_atoms=32)
        unit1 = win.doc.unit_structure
        self.assertIsNotNone(unit1)
        n1 = len(unit1["symbols"])
        self.assertTrue(all(s == "Pt" for s in unit1["symbols"]))
        # Bottom 2 of 4 layers fixed -> exactly half the atoms fixed after VASP POSCAR round-trip
        self.assertEqual(len(fixed_uids(unit1)), n1 // 2)
        cell1 = np.asarray(unit1["cell"], dtype=np.float64)
        self.assertGreaterEqual(np.linalg.norm(cell1[0]), 10.0)
        self.assertGreaterEqual(np.linalg.norm(cell1[1]), 10.0)

        # Build Ru(0001) HCP into a second tab while Pt(111) stays untouched
        sb.combo_elem.setCurrentIndex(sb.combo_elem.findData("Ru"))
        self.assertTrue(sb.spin_c.isVisible())
        sb.chk_elem_auto.setChecked(False)
        sb.chk_elem_ortho.setChecked(False)
        sb.spin_elem_nx.setValue(3)
        sb.spin_elem_ny.setValue(3)
        sb.spin_elem_layers.setValue(4)
        sb.spin_elem_fix.setValue(1)
        path2 = win.build_element_slab_to_new_tab(sb.element_slab_params())
        self.assertIsNotNone(path2)
        _wait_loaded(self.app, win, min_atoms=36)
        self.assertEqual(len(win._doc_sessions), 2)
        self.assertTrue(all(s == "Ru" for s in win.doc.unit_structure["symbols"]))
        self.assertEqual(len(fixed_uids(win.doc.unit_structure)), 9)

    def test_custom_oxide_bulk_analyze_termination_and_cleave(self) -> None:
        win = self.win
        win.reveal_slab_builder(mode="bulk")
        self.app.processEvents()
        sb = win.build_operations_panel.slab_builder

        tio2_path = Path(self._tmp.name) / "rutile_tio2.vasp"
        export_structure_file(tio2_path, _rutile_tio2_bulk_dict(), scope="unit", fmt="vasp")

        # Analyze external Rutile TiO2 file straight from Welcome screen
        res = win.analyze_bulk_for_slab(tio2_path)
        self.assertIsNotNone(res)
        self.app.processEvents()
        self.assertFalse(sb.lbl_bulk_info.isHidden())
        self.assertIn("O2Ti", sb.lbl_bulk_info.text())
        self.assertIn("#136", sb.lbl_bulk_info.text())
        # BFDH #1 facet must be (110) and termination 0 symmetric O-top
        self.assertEqual([sp.value() for sp in sb.spin_hkl], [1, 1, 0])
        self.assertIn("Symmetric", sb.combo_termination.currentText())
        self.assertTrue(sb.btn_cleave.isEnabled())

        # Cleave with Auto >= 10 Å and Fix bottom 2 layers
        sb.chk_bulk_auto.setChecked(True)
        sb.spin_bulk_min_size.setValue(10.0)
        sb.spin_layers.setValue(4)
        sb.spin_bulk_fix_bottom.setValue(2)
        sb._emit_preview_request()
        self.app.processEvents()
        self.assertEqual(sb.lbl_preview.property("warn"), "false")
        self.assertIn("O2Ti", sb.lbl_preview.text())

        out = win.cleave_custom_bulk_to_new_tab(sb.bulk_cleave_params())
        self.assertIsNotNone(out)
        _wait_loaded(self.app, win, min_atoms=24)
        unit = win.doc.unit_structure
        syms = unit["symbols"]
        self.assertEqual(syms.count("O"), 2 * syms.count("Ti"))
        self.assertGreater(len(fixed_uids(unit)), 0)

        # Invalid (0,0,0) shows amber preview warning without crashing
        for sp in sb.spin_hkl:
            sp.setValue(0)
        sb._emit_preview_request()
        self.app.processEvents()
        self.assertEqual(sb.lbl_preview.property("warn"), "true")

    def test_default_cleave_vacuum_and_supercell_invalidates_analysis_and_ortho_enable(self) -> None:
        win = self.win
        tio2_path = Path(self._tmp.name) / "rutile_active.vasp"
        export_structure_file(tio2_path, _rutile_tio2_bulk_dict(), scope="unit", fmt="vasp")
        win.open_path(str(tio2_path))
        _wait_loaded(self.app, win, min_atoms=6)
        win.reveal_slab_builder(mode="bulk")
        self.app.processEvents()
        sb = win.build_operations_panel.slab_builder

        # 1. Default Cleave click (spin_cleave_vacuum=10.0 Å) produces exact 10.0 Å total vacuum (not 20 Å)
        sb.spin_cleave_vacuum.setValue(10.0)
        sb.btn_cleave.click()
        self.app.processEvents()
        slab_unit = win.doc.unit_structure
        pos = np.asarray(slab_unit["positions"], dtype=np.float64)
        c_len = float(np.linalg.norm(np.asarray(slab_unit["cell"], dtype=np.float64)[2]))
        thickness = float(pos[:, 2].max() - pos[:, 2].min())
        self.assertAlmostEqual(c_len - thickness, 10.0, delta=0.05)

        # 2. Undo back to bulk, Analyze Active, then Apply Supercell -> analysis MUST clear!
        win.undo()
        self.app.processEvents()
        res = win.analyze_bulk_for_slab()
        self.assertIsNotNone(res)
        self.assertIsNotNone(sb._bulk_analysis)
        win._commit_edit("make_supercell", {"reps": [2, 1, 1]})
        self.app.processEvents()
        self.assertIsNone(sb._bulk_analysis)
        self.assertTrue(sb.lbl_bulk_info.isHidden())

        # 3. Orthogonal checkbox enabled only for FCC(111), HCP(0001), BCC(110)
        sb.set_mode("element")
        sb.combo_elem.setCurrentIndex(sb.combo_elem.findData("Pt"))
        self.assertTrue(sb.chk_elem_ortho.isEnabled())  # Pt(111)
        sb.combo_elem_facet.setCurrentIndex(1)  # Pt(100)
        self.assertFalse(sb.chk_elem_ortho.isEnabled())
        sb.combo_elem.setCurrentIndex(sb.combo_elem.findData("Fe"))
        self.assertTrue(sb.chk_elem_ortho.isEnabled())  # Fe(110)

    def test_mol_builder_quick_link_and_narrow_1024_no_overflow(self) -> None:
        win = self.win
        win.resize(1024, 768)
        self.app.processEvents()

        # Open Molecular Builder and click "Slab Builder ->"
        win.reveal_molecular_builder()
        self.app.processEvents()
        self.assertTrue(win.mol_builder_panel.btn_slab_builder.isEnabled())
        mol_scroll = win.reveal_module("mol_solvent_builder")
        self.app.processEvents()
        mol_card = win._tool_cards["mol_solvent_builder"]
        self.assertLessEqual(mol_card.minimumSizeHint().width(), mol_scroll.viewport().width())
        self.assertEqual(mol_scroll.horizontalScrollBar().maximum(), 0)

        win.mol_builder_panel.btn_slab_builder.click()
        self.app.processEvents()
        sb = win.build_operations_panel.slab_builder
        edit_scroll = win.reveal_module("slab_builder", section=sb)
        self.app.processEvents()
        self.assertTrue(win.sec_build_ops.is_expanded())
        slab_card = win._tool_cards["slab_builder"]

        # Check Element Slab (HCP with c spin visible) fits at 1024x768 with readable non-clipped controls
        sb.set_mode("element")
        sb.combo_elem.setCurrentIndex(sb.combo_elem.findData("Ru"))
        self.app.processEvents()
        self.assertLessEqual(slab_card.minimumSizeHint().width(), edit_scroll.viewport().width())
        self.assertEqual(edit_scroll.horizontalScrollBar().maximum(), 0)
        for btn in (sb.btn_mode_bulk, sb.btn_mode_elem, sb.btn_build_elem_slab):
            self.assertGreaterEqual(btn.width(), btn.fontMetrics().horizontalAdvance(btn.text()))

        # Check Bulk / Oxide (with Rutile TiO2 analyzed) fits at 1024x768 with readable non-clipped controls
        tio2_path = Path(self._tmp.name) / "rutile_tio2_narrow.vasp"
        export_structure_file(tio2_path, _rutile_tio2_bulk_dict(), scope="unit", fmt="vasp")
        win.analyze_bulk_for_slab(tio2_path)
        self.app.processEvents()
        self.assertLessEqual(slab_card.minimumSizeHint().width(), edit_scroll.viewport().width())
        self.assertEqual(edit_scroll.horizontalScrollBar().maximum(), 0)
        for btn in (sb.btn_analyze_active, sb.btn_browse_bulk, sb.btn_cleave):
            self.assertGreaterEqual(btn.width(), btn.fontMetrics().horizontalAdvance(btn.text()))


if __name__ == "__main__":
    unittest.main()
