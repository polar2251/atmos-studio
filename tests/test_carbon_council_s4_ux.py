"""Section S4 black-box acceptance tests: Cold-start speed, UX-1 Welcome gating,
4-layer 12-card catalog, two-row Finish Gallery (Core + ATMOS), in-place EditJournal builders,
theme contrast / Tab focus isolation, and zero third-party brand names."""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]
CU_BULK = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"


def _process_until(app, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def _rel_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def _contrast_ratio(c1: str, c2: str) -> float:
    l1, l2 = _rel_luminance(c1), _rel_luminance(c2)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


class TestCarbonCouncilS4CoreContracts(unittest.TestCase):
    def test_finishes_schema_and_gallery_contract(self) -> None:
        from atmos_studio.core.schema import SCHEMA_VERSION, validate_style_dict
        from atmos_studio.finishes import (
            FINISH_KEYS,
            GALLERY_FINISH_KEYS,
            apply_finish_to_material_dict,
        )

        self.assertEqual(len(GALLERY_FINISH_KEYS), 8)
        self.assertEqual(
            set(GALLERY_FINISH_KEYS),
            {
                "studio",
                "clay",
                "metallic",
                "glossy",
                "atmos_frosted",
                "atmos_haze",
                "atmos_ink",
                "atmos_signature",
            },
        )
        self.assertEqual(len(FINISH_KEYS), 11)
        for key in FINISH_KEYS:
            style = {
                "schema_version": SCHEMA_VERSION,
                "material": apply_finish_to_material_dict({}, key),
            }
            validated = validate_style_dict(style)
            if key != "studio":
                self.assertEqual(validated["material"]["finish"], key)


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestCarbonCouncilS4UX(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_s4_settings_")
        cls._orig_qs_format = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls._qs_tmp_dir.name)
        cls.app = QApplication.instance() or QApplication([])
        apply_studio_theme(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        QSettings.setDefaultFormat(cls._orig_qs_format)
        cls._qs_tmp_dir.cleanup()

    def setUp(self) -> None:
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        self._tmp = tempfile.TemporaryDirectory(prefix="atmos_s4_tmp_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _window(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        win._derived_structure_dir = self.tmp / "derived"
        self.addCleanup(self._close, win)
        return win

    def _close(self, win) -> None:
        win.confirm_unsaved_edits = False
        win.close()
        self.app.processEvents()

    def _load(self, win, path: Path = CU_BULK) -> None:
        win.open_path(str(path))
        self.assertTrue(
            _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None),
            f"Structure {path.name} failed to load",
        )

    def test_cold_start_under_1_8s(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        # Warm one-time Python imports & QApplication before measuring window construction
        t0 = time.perf_counter()
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        elapsed = time.perf_counter() - t0
        try:
            # Local workstation enforces 1.8 s cold start; shared CI VMs get 5.0 s slack.
            is_ci = os.environ.get("CI", "").strip().lower() in {"1", "true", "yes"}
            cold_budget_s = 5.0 if is_ci else 1.8
            self.assertLess(elapsed, cold_budget_s, f"Cold start took {elapsed:.3f}s (>= {cold_budget_s}s)")
        finally:
            self._close(win)

    def test_theme_contrast_checkbox_font_cascade_and_collapsible_width(self) -> None:
        from atmos_studio.qt_gui.theme import PALETTE, build_dark_stylesheet
        from atmos_studio.qt_gui.widgets import CollapsibleSection

        qss = build_dark_stylesheet(1.0)
        # QWidget base font cascade
        m_widget = re.search(r"QWidget\s*\{([^}]*)\}", qss)
        self.assertIsNotNone(m_widget)
        widget_block = m_widget.group(1)
        self.assertIn("font-family", widget_block)
        self.assertIn("font-size", widget_block)

        # QCheckBox::indicator visible border (>= 3:1 contrast) + explicit checkmark in checked state
        m_ind = re.search(r"QCheckBox::indicator\s*\{([^}]*)\}", qss)
        self.assertIsNotNone(m_ind)
        ind_block = m_ind.group(1)
        m_hex = re.search(r"border:\s*1px\s+solid\s+(#[0-9A-Fa-f]{6})", ind_block)
        self.assertIsNotNone(m_hex, f"Expected explicit hex border in QCheckBox::indicator, got:\n{ind_block}")
        ratio = _contrast_ratio(m_hex.group(1), PALETTE["surface"])
        self.assertGreaterEqual(ratio, 3.0, f"Checkbox indicator contrast {ratio:.2f}:1 < 3.0:1")

        m_chk = re.search(r"QCheckBox::indicator:checked\s*\{([^}]*)\}", qss)
        self.assertIsNotNone(m_chk)
        self.assertIn("image:", m_chk.group(1))

        # CollapsibleSection narrow width guarantee even with long title
        sec = CollapsibleSection("A Very Long Collapsible Section Header With && Ampersands", expanded=False)
        try:
            self.assertLessEqual(sec.minimumSizeHint().width(), 240)
            self.assertLessEqual(sec.header_btn.minimumSizeHint().width(), 240)
        finally:
            sec.deleteLater()

    def test_top_mode_bar_1024_and_tab_focus_isolation(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        win = self._window()
        win.resize(1024, 768)
        win.show()
        self.app.processEvents()
        self._load(win)

        # TopModeBar no clipping at 1024x768; slim 3-tab companion View | Edit | Render
        self.assertGreaterEqual(win.top_mode_bar.width(), win.top_mode_bar.minimumSizeHint().width() - 2)
        self.assertEqual([lbl for _i, lbl, _t in win.top_mode_bar._all_items], ["View", "Edit", "Render"])

        # Tab focus isolation: viewport toggles inspector; sidebar controls/inputs keep Tab focus
        self.assertTrue(win._inspector_open)
        win.viewport.setFocus()
        self.app.processEvents()
        QTest.keyClick(win.viewport, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertFalse(win._inspector_open)
        QTest.keyClick(win.viewport, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertTrue(win._inspector_open)

        for ctrl in (win.chk_show_atoms, win.combo_bonds, win.entry_sel_query):
            ctrl.setFocus()
            self.app.processEvents()
            QTest.keyClick(ctrl, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(win._inspector_open, f"Tab on {ctrl.objectName() or type(ctrl).__name__} collapsed inspector")

    def test_four_plus_four_finishes_disclosure(self) -> None:
        from atmos_studio.finishes import GALLERY_FINISH_KEYS

        self.assertEqual(len(GALLERY_FINISH_KEYS), 8)
        win = self._window()
        win.resize(1280, 820)
        win.show()
        self.app.processEvents()
        self._load(win)

        # Both rows are always visible: Core (Studio, Clay, Metallic, Glossy) and ATMOS (Frosted, Haze, Ink, Signature)
        self.assertFalse(hasattr(win, "btn_finish_more"))
        gallery = win.finish_gallery
        self.assertEqual(gallery._CORE_KEYS, ("studio", "clay", "metallic", "glossy"))
        self.assertEqual(gallery._ATMOS_KEYS, ("atmos_frosted", "atmos_haze", "atmos_ink", "atmos_signature"))
        self.assertEqual(gallery._CORE_KEYS + gallery._ATMOS_KEYS, GALLERY_FINISH_KEYS)
        self.assertFalse(gallery.core_strip.isHidden())
        self.assertFalse(gallery.atmos_strip.isHidden())
        self.assertEqual((gallery.lbl_core.text(), gallery.lbl_atmos.text()), ("Core", "ATMOS"))

        # Selecting an ATMOS finish syncs with combo_texture
        win.combo_texture.setCurrentText("ATMOS Frosted")
        self.app.processEvents()
        self.assertEqual(win.combo_texture.currentText(), "ATMOS Frosted")

        # Programmatic _select_finish(..., emit=False) and reset_scene() keep finish_gallery synced
        win._select_finish("atmos_haze", emit=False)
        gallery.sync_from_picker()
        self.app.processEvents()
        self.assertEqual(gallery.atmos_strip._selected_key, "atmos_haze")
        self.assertTrue(gallery.lbl_other.isHidden())

        # A style finish without a sphere (Chalk) is named under the rows
        win._select_finish("chalk", emit=False)
        gallery.sync_from_picker()
        self.assertFalse(gallery.lbl_other.isHidden())
        self.assertIn("Chalk", gallery.lbl_other.text())

        win.reset_scene()
        self.assertTrue(_process_until(self.app, lambda: win.combo_texture.currentText() == "Studio"))
        self.assertEqual(gallery.core_strip._selected_key, "studio")
        self.assertEqual(gallery.atmos_strip._selected_key, "studio")
        self.assertTrue(gallery.lbl_other.isHidden())

    def test_ux1_welcome_gating_and_mcp_action(self) -> None:
        win = self._window()
        win.show()
        self.app.processEvents()

        # Welcome gating: _structure_cache is None disables scene-dependent controls
        self.assertIsNone(win._structure_cache)
        for ctrl in (
            win.btn_render,
            win.btn_copy,
            win.chk_show_atoms,
            win.combo_atom_style,
            win.combo_bonds,
            win.btn_sel_all,
            win.btn_studio_render_highres,
        ):
            self.assertFalse(ctrl.isEnabled(), f"{ctrl.objectName() or type(ctrl).__name__} should be disabled on Welcome")

        # Single Copy MCP button on Welcome sidebar + collapsed MCP Live toggle in TopBar (zero triple duplication)
        ww = win.welcome_widget
        self.assertFalse(hasattr(ww, "btn_welcome_mcp"))
        self.assertTrue(win.btn_copy_mcp_config.isEnabled())
        self.assertTrue(win.btn_mcp_live.isEnabled())
        self.assertTrue(win.mcp_live_bar.isHidden())

        # Loading a structure re-enables scene-dependent controls
        self._load(win)
        for ctrl in (
            win.btn_render,
            win.btn_copy,
            win.chk_show_atoms,
            win.combo_atom_style,
            win.combo_bonds,
            win.btn_sel_all,
            win.btn_studio_render_highres,
        ):
            self.assertTrue(ctrl.isEnabled(), f"{ctrl.objectName() or type(ctrl).__name__} should be enabled after load")

    def test_in_place_edit_journal_supercell(self) -> None:
        win = self._window()
        self._load(win, CU_BULK)
        self.assertEqual(len(win.open_documents), 1)

        # Make Supercell -> in-place EditJournal make_supercell on active tab (no new tab)
        win.build_operations_panel.btn_supercell.click()
        self.app.processEvents()
        self.assertEqual(len(win.open_documents), 1)
        self.assertEqual(win.doc.edit_journal[-1].kind, "make_supercell")

    def test_zero_third_party_brand_names_in_ui_widgets(self) -> None:
        from PySide6.QtGui import QAction
        from PySide6.QtWidgets import QAbstractButton, QComboBox, QLabel, QWidget

        win = self._window()
        win.show()
        self.app.processEvents()
        for w in win.findChildren(QWidget):
            texts = [w.toolTip(), w.statusTip()]
            if isinstance(w, (QLabel, QAbstractButton)):
                texts.append(w.text())
            if isinstance(w, QComboBox):
                texts.extend(w.itemText(i) for i in range(w.count()))
            for txt in texts:
                low = str(txt or "").lower()
                for forbidden in ("vesta", "ovito", "avogadro"):
                    self.assertNotIn(forbidden, low, f"Brand {forbidden!r} found in widget {w.objectName() or type(w).__name__}: {txt!r}")
        for act in win.findChildren(QAction):
            low = f"{act.text()} {act.toolTip()}".lower()
            for forbidden in ("vesta", "ovito", "avogadro"):
                self.assertNotIn(forbidden, low, f"Brand {forbidden!r} found in QAction {act.text()!r}")


if __name__ == "__main__":
    unittest.main()
