"""Unit and GUI tests for the non-modal QA Showcase & File Guide browser."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from atmos_studio.cli import _collect_bundled_example_entries
from atmos_studio.qt_gui import state_history
from atmos_studio.qt_gui.qa_showcase import (
    QA_SHOWCASE_ENTRIES,
    QaShowcaseWindow,
    discover_qa_showcase_entries,
    find_debug_qa_dir,
    has_qa_showcase,
)
from atmos_studio.qt_gui.window import AtomicStudioQtWindow


class TestQaShowcaseDiscovery(unittest.TestCase):
    def test_absent_or_empty_debug_qa_dir_returns_empty_and_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ex = Path(tmp) / "examples"
            ex.mkdir()
            (ex / "05_neb_diffusion_5frames.xyz").write_text("1\n\nH 0 0 0\n", encoding="utf-8")
            self.assertFalse(has_qa_showcase([ex]))
            self.assertEqual(discover_qa_showcase_entries([ex]), [])

            # Empty _debug_qa folder still stays hidden even when root-level examples exist
            (ex / "_debug_qa").mkdir()
            self.assertFalse(has_qa_showcase([ex]))
            self.assertEqual(discover_qa_showcase_entries([ex]), [])

    def test_frozen_bundle_roots_and_cli_include_exclude_debug_qa(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            ex = bundle / "_internal" / "examples"
            qa = ex / "_debug_qa"
            qa.mkdir(parents=True)
            (qa / "04_tio2_rutile_polyhedra_boundary.cif").write_text("data_tio2\n", encoding="utf-8")
            (qa / "LOCPOT_13_slice2a_pt_slab").write_text("locpot\n", encoding="utf-8")
            (ex / "01_adsorbate_spotlight_CH3OH_Cu111.vasp").write_text("vasp\n", encoding="utf-8")
            (ex / "05_neb_diffusion_5frames.xyz").write_text("1\n\nH 0 0 0\n", encoding="utf-8")

            fake_exe = bundle / "AtmosStudio.exe"
            with (
                mock.patch.object(sys, "executable", str(fake_exe)),
                mock.patch.object(sys, "_MEIPASS", str(bundle / "_internal"), create=True),
                mock.patch.object(sys, "frozen", True, create=True),
            ):
                self.assertEqual(find_debug_qa_dir(), qa)
                self.assertTrue(has_qa_showcase())
                found = dict((e.key, p) for e, p in discover_qa_showcase_entries())
                self.assertEqual(found["04_tio2_oxide_slab"], qa / "04_tio2_rutile_polyhedra_boundary.cif")
                self.assertEqual(found["13_locpot_workfunction"], qa / "LOCPOT_13_slice2a_pt_slab")
                self.assertEqual(found["14_mol_builder_mace"], ex / "01_adsorbate_spotlight_CH3OH_Cu111.vasp")
                self.assertEqual(found["15_neb_plot_window"], ex / "05_neb_diffusion_5frames.xyz")
                self.assertIsNone(found["16_element_slab_scratch"])

            bundled_all = _collect_bundled_example_entries(ex, sep=";", include_debug_qa=True)
            self.assertTrue(any(b.endswith(";examples/_debug_qa") and "LOCPOT_13_slice2a_pt_slab" in b for b in bundled_all))
            bundled_clean = _collect_bundled_example_entries(ex, sep=";", include_debug_qa=False)
            self.assertFalse(any("_debug_qa" in b for b in bundled_clean))
            self.assertTrue(any("05_neb_diffusion_5frames.xyz" in b for b in bundled_clean))


class TestQaShowcaseGUI(unittest.TestCase):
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
        self._has_qa_patch = mock.patch("atmos_studio.qt_gui.qa_showcase.has_qa_showcase", return_value=True)
        self._has_qa_patch.start()
        self.win = AtomicStudioQtWindow()
        self.win.confirm_unsaved_edits = False
        self.win.resize(1280, 800)
        self.win.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.win.close()
        self.app.processEvents()
        self._has_qa_patch.stop()
        self._qs_patch.stop()
        self._tmp.cleanup()

    def test_menus_open_branches_folder_button_escape_and_main_close(self) -> None:
        win = self.win
        # Menu actions present with properly escaped Qt '&&'
        self.assertIsNotNone(win._act_qa_showcase_examples)
        self.assertIsNotNone(win._act_qa_showcase_more)
        self.assertEqual(win._act_qa_showcase_examples.text(), "QA Showcase && Guide...")
        self.assertEqual(win._act_qa_showcase_more.text(), "QA Showcase && Guide...")

        fake_dir = Path(self._tmp.name) / "_debug_qa"
        fake_dir.mkdir()
        entries = [(e, None if not e.rel_path else (fake_dir / Path(e.rel_path).name)) for e in QA_SHOWCASE_ENTRIES]
        for _e, p in entries:
            if p is not None:
                p.write_text("dummy\n", encoding="utf-8")

        with (
            mock.patch("atmos_studio.qt_gui.qa_showcase.discover_qa_showcase_entries", return_value=entries),
            mock.patch("atmos_studio.qt_gui.qa_showcase.find_debug_qa_dir", return_value=fake_dir),
        ):
            qa_win = win.open_qa_showcase()
            self.assertIsInstance(qa_win, QaShowcaseWindow)
            self.app.processEvents()
            self.assertIs(win.open_qa_showcase(), qa_win)

            # Open Folder button calls atmos_studio.core.open_folder without NameError
            with mock.patch("atmos_studio.core.open_folder") as m_folder:
                qa_win.btn_open_folder.click()
                m_folder.assert_called_once_with(fake_dir)

            # Structure file: Open + Show Module routes to open_path, reveal_module, and data_drawer
            qa_win.list_entries.setCurrentRow(0)  # 01_pt111_co_oh_scalars_forces.extxyz (drawer_tab="atoms")
            with (
                mock.patch.object(win, "open_path") as m_open,
                mock.patch.object(win, "reveal_module") as m_rev,
            ):
                qa_win.btn_open_and_guide.click()
                m_open.assert_called_once()
                m_rev.assert_called_once_with("pipeline_properties")
                self.assertIn("열었습니다", qa_win.lbl_status.text())

            # Project file (.atmos.json) routes to open_project_path
            proj_idx = next(i for i, (e, _p) in enumerate(entries) if e.key == "05_project_pipeline")
            qa_win.list_entries.setCurrentRow(proj_idx)
            with mock.patch.object(win, "open_project_path", return_value=True) as m_proj:
                qa_win.btn_open_cur.click()
                m_proj.assert_called_once()

            # Failed new tab open reports failure status instead of false success
            with mock.patch.object(win, "open_in_new_tab", return_value=False) as m_tab:
                qa_win.btn_open_tab.click()
                m_tab.assert_called_once()
                self.assertIn("열지 못했습니다", qa_win.lbl_status.text())

            # Tool-only Element Slab entry launches Slab Builder in Element mode
            qa_win.edit_search.setText("처음부터")
            self.app.processEvents()
            self.assertEqual(qa_win.list_entries.count(), 1)
            self.assertEqual(qa_win.btn_open_and_guide.text(), "Launch Tool")
            qa_win.btn_open_and_guide.click()
            self.app.processEvents()
            self.assertEqual(win.build_operations_panel.slab_builder.stack.currentIndex(), 1)

            # Esc while search box has focus + text clears search instead of closing
            qa_win.edit_search.setFocus()
            self.app.processEvents()
            qa_win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
            self.assertEqual(qa_win.edit_search.text(), "")
            self.assertIsNotNone(getattr(win, "_qa_showcase_window", None))

            # Second Esc closes window cleanly
            qa_win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
            self.app.processEvents()
            self.assertIsNone(getattr(win, "_qa_showcase_window", None))

            # Closing main window also closes an open showcase window cleanly
            qa_win2 = win.open_qa_showcase()
            self.assertIsNotNone(qa_win2)
            win.close()
            self.app.processEvents()
            self.assertIsNone(getattr(win, "_qa_showcase_window", None))


if __name__ == "__main__":
    unittest.main()
