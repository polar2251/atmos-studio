"""Section S4 black-box acceptance tests: Cold-start speed, UX-1 Welcome gating,
4-layer 12-card catalog, 4+4 finishes disclosure, in-place EditJournal builders,
theme contrast / Tab focus isolation, and zero third-party brand names."""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
import time
import unittest
from unittest import mock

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
        from atmos_studio.core.schema import upgrade_legacy_dict, validate_style_dict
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
            style = upgrade_legacy_dict(
                {"material": apply_finish_to_material_dict({}, key)},
                kind="style",
            )
            validated = validate_style_dict(style)
            if key != "studio":
                self.assertEqual(validated["material"]["finish"], key)

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_tool_catalog_12_cards_aliases_and_overflow_preservation(self) -> None:
        from atmos_studio.qt_gui.layer_workspace import (
            LEGACY_TOOL_KEY_ALIASES,
            MAX_LAYER_TABS,
            TOOL_BY_KEY,
            TOOL_CATALOG,
            LayerWorkspaceState,
            resolve_feature_tool,
            resolve_tool_key,
        )

        self.assertEqual(MAX_LAYER_TABS, 4)
        self.assertEqual(len(TOOL_CATALOG), 12)
        expected_12 = {
            "slab_builder",
            "mol_solvent_builder",
            "relax_pes",
            "cell_constraints",
            "crystallography",
            "topology_bonds",
            "volumetric",
            "analysis_plots",
            "color_vectors",
            "focus_cutaway",
            "annotations_findings",
            "studio_render",
        }
        self.assertEqual(set(TOOL_BY_KEY), expected_12)

        # Zero third-party brand names in TOOL_CATALOG
        for spec in TOOL_CATALOG:
            blob = f"{spec.key} {spec.title} {spec.summary} {spec.category}".lower()
            for forbidden in ("vesta", "ovito", "avogadro"):
                self.assertNotIn(forbidden, blob, f"Forbidden brand {forbidden!r} in {spec.key}")

        # All 27 legacy keys resolve cleanly to one of the 12 cards
        legacy_27 = (
            "slab_builder",
            "fragments",
            "pack_box",
            "cap_smiles",
            "relax",
            "pes_scan",
            "supercell",
            "cell_transform",
            "constraints",
            "coordinates",
            "mod_compute",
            "mod_select",
            "mod_slice",
            "color_by",
            "vectors",
            "symmetry",
            "lattice_planes",
            "topology_bonds",
            "volumetric",
            "analysis_plots",
            "cutaway",
            "visibility_fade",
            "per_atom",
            "atom_lights",
            "annotations_findings",
            "lighting_camera",
            "render_export",
        )
        for old_key in legacy_27:
            self.assertIn(old_key, LEGACY_TOOL_KEY_ALIASES)
            mapped = resolve_tool_key(old_key)
            self.assertIn(mapped, TOOL_BY_KEY, f"Legacy key {old_key!r} resolved to {mapped!r}")
            feat_mapped = resolve_feature_tool(old_key)
            self.assertIn(feat_mapped, TOOL_BY_KEY, f"Feature {old_key!r} resolved to {feat_mapped!r}")

        # Legacy 6-layer save clamps UI tabs to 4 while recording overflow_ids
        raw_6 = {
            "next_seq": 7,
            "layers": [{"id": f"layer_{i}", "name": f"Layer {i}", "tools": []} for i in range(1, 7)],
        }
        ws = LayerWorkspaceState.from_dict(raw_6)
        self.assertEqual(len(ws.layers), 4)
        self.assertEqual([l.id for l in ws.layers], ["layer_1", "layer_2", "layer_3", "layer_4"])
        self.assertEqual(tuple(ws.overflow_ids), ("layer_5", "layer_6"))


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
            self.assertLess(elapsed, 1.8, f"Cold start took {elapsed:.3f}s (>= 1.8s)")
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

    def test_top_mode_bar_1024_tab_focus_isolation_and_owned_agent(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        win = self._window()
        win.resize(1024, 768)
        win.show()
        self.app.processEvents()
        self._load(win)

        # StudioAgentWindow owned by win
        self.assertIs(win.agent_dock.parent(), win)
        self.assertTrue(bool(win.agent_dock.windowFlags() & Qt.WindowType.Window))

        # TopModeBar no clipping at 1024x768
        self.assertGreaterEqual(win.top_mode_bar.width(), win.top_mode_bar.minimumSizeHint().width() - 2)
        self.assertEqual([lbl for _i, lbl, _t in win.top_mode_bar._all_items], ["View", "Layer 1", "+"])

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

    def test_self_contained_cards_and_legacy_6layer_execution(self) -> None:
        win = self._window()
        self._load(win)

        # mol_solvent_builder card contains fragments + pack + cap_smiles (combo_fragment never disappears)
        win.add_layer_tool(0, "mol_solvent_builder", expand=True)
        win.add_layer_tool(0, "relax_pes", expand=True)
        self.app.processEvents()
        mol_card = win._tool_cards["mol_solvent_builder"]
        relax_card = win._tool_cards["relax_pes"]
        self.assertTrue(mol_card.isAncestorOf(win.mol_builder_panel.combo_fragment))
        self.assertTrue(mol_card.isAncestorOf(win.mol_builder_panel.btn_pack_run))
        self.assertTrue(mol_card.isAncestorOf(win.mol_builder_panel.btn_cap_h))
        self.assertTrue(relax_card.isAncestorOf(win.mol_builder_panel.combo_backend))
        self.assertTrue(relax_card.isAncestorOf(win.mol_builder_panel.mace_box))
        self.assertTrue(relax_card.isAncestorOf(win.mol_builder_panel.btn_cancel))
        self.assertTrue(relax_card.isAncestorOf(win.mol_builder_panel.btn_scan_run))

        # PipelineStackPanel defaults to Stage 1 + Stage 2 all-layers display
        self.assertTrue(win.pipeline_panel._show_all_layers)

        # Legacy 6-layer project execution: layer_5 / layer_6 edits still apply even though UI caps at 4 tabs
        while win._layer_workspace.can_add_layer():
            win.add_layer_tab(switch=False)
        self.assertEqual(len(win._layer_workspace.layers), 4)
        n0 = len(win.doc.base_unit_structure["symbols"])
        win.doc.set_edit_journal(
            [
                {"id": "op_l5", "kind": "add_atom", "params": {"element": "O", "position": [0.5, 0.5, 2.5]}, "layer": "layer_5"},
                {"id": "op_l6", "kind": "add_atom", "params": {"element": "N", "position": [1.5, 1.5, 2.5]}, "layer": "layer_6"},
            ]
        )
        win._sync_layer_enabled_from_doc()
        self.app.processEvents()
        self.assertEqual(len(win._layer_workspace.layers), 4)
        self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 + 2)
        self.assertEqual(len(win.doc.edit_journal), 2)
        self.assertIn("layer_5", win.lbl_status.text())

        # Clean 1-layer file reload must NOT emit a stale overflow warning from QSettings
        from atmos_studio.qt_gui.layer_workspace import LayerWorkspaceState
        win._layer_workspace = LayerWorkspaceState()
        win._apply_inspector_layout(persist=True)
        win._overflow_warned = False
        win.lbl_status.setText("")
        self._load(win, CU_BULK)
        self.assertEqual(tuple(getattr(win._layer_workspace, "overflow_ids", ())), ())
        self.assertNotIn("layer_5", win.lbl_status.text())

    def test_four_plus_four_finishes_disclosure(self) -> None:
        from atmos_studio.finishes import GALLERY_FINISH_KEYS

        self.assertEqual(len(GALLERY_FINISH_KEYS), 8)
        win = self._window()
        win.resize(1280, 820)
        win.show()
        self.app.processEvents()
        self._load(win)

        # Starts collapsed: 4 primary spheres shown + expandable "ATMOS & Specialty (4)" toggle
        self.assertTrue(hasattr(win, "btn_finish_more"))
        self.assertFalse(win.btn_finish_more.isChecked())
        self.assertIn("4", win.btn_finish_more.text())
        self.assertTrue(win.finish_gallery.specialty_strip.isHidden())
        win.btn_finish_more.setChecked(True)
        self.app.processEvents()
        self.assertFalse(win.finish_gallery.specialty_strip.isHidden())

        # Selecting a specialty finish syncs with combo_texture
        win.combo_texture.setCurrentText("ATMOS Frosted")
        self.app.processEvents()
        self.assertEqual(win.combo_texture.currentText(), "ATMOS Frosted")

        # Programmatic _select_finish(..., emit=False) and reset_scene() keep finish_gallery synced
        win._select_finish("atmos_haze", emit=False)
        win.finish_gallery.sync_from_picker()
        self.app.processEvents()
        self.assertEqual(win.finish_gallery.specialty_strip._selected_key, "atmos_haze")
        self.assertIn("Haze", win.btn_finish_more.text())

        win.reset_scene()
        self.assertTrue(_process_until(self.app, lambda: win.combo_texture.currentText() == "Studio"))
        self.assertEqual(win.finish_gallery.primary_strip._selected_key, "studio")
        self.assertEqual(win.finish_gallery.specialty_strip._selected_key, "studio")

    def test_ux1_welcome_gating_and_scratch_pills(self) -> None:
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

        # 1-click scratch pills exist on Welcome screen
        ww = win.welcome_widget
        self.assertEqual(set(ww.scratch_buttons), {"build_slab", "build_molecule", "solvent_box"})
        for btn in ww.scratch_buttons.values():
            self.assertTrue(btn.isEnabled())

        # Clicking Build Slab opens Layer 1 with slab_builder ready
        ww.btn_welcome_build_slab.click()
        self.app.processEvents()
        self.assertIn("slab_builder", win._layer_workspace.layers[0].tools)

        # Clicking Build Molecule opens Layer 1 with mol_solvent_builder ready
        ww.btn_welcome_build_mol.click()
        self.app.processEvents()
        self.assertIn("mol_solvent_builder", win._layer_workspace.layers[0].tools)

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

    def test_in_place_edit_journal_builders_and_pes_scan_derived_tab(self) -> None:
        win = self._window()
        self._load(win, CU_BULK)
        tabs0 = len(win.open_documents)
        self.assertEqual(tabs0, 1)

        # 1. Standardize -> in-place EditJournal op on active tab (no new tab)
        win.symmetry_panel.btn_conventional.click()
        self.app.processEvents()
        self.assertEqual(len(win.open_documents), 1)
        self.assertGreaterEqual(len(win.doc.edit_journal), 1)

        # 2. Slab Cleave -> in-place EditJournal cleave_surface on active tab (no new tab)
        win.build_operations_panel.btn_cleave.click()
        self.app.processEvents()
        self.assertEqual(len(win.open_documents), 1)
        self.assertEqual(win.doc.edit_journal[-1].kind, "cleave_surface")

        # 3. On Slab Vacuum Pack -> in-place EditJournal add_fragment on active tab (no new tab)
        panel = win.mol_builder_panel
        panel.ensure_library()
        panel.set_fragment("H2O")
        panel.combo_pack_mode.setCurrentIndex(panel.combo_pack_mode.findData("slab"))
        panel.spin_pack_count.setValue(2)
        with mock.patch("atmos_studio.core.packer.find_packmol_executable", return_value=None):
            self.assertTrue(win.run_pack_solvent())
            self.assertTrue(_process_until(self.app, lambda: not panel.busy, timeout_s=8.0))
        self.assertEqual(len(win.open_documents), 1)
        self.assertEqual(win.doc.edit_journal[-1].kind, "add_fragment")

        # 4. 1D PES Scan -> derived multi-frame trajectory tab
        win._selected_atoms = {0, 1}
        win._selection_order = [0, 1]
        win._sync_mol_builder_panel()
        panel.set_backend("declash")
        panel.combo_scan_mode.setCurrentIndex(panel.combo_scan_mode.findData("scan"))
        panel.spin_scan_start.setValue(2.0)
        panel.spin_scan_end.setValue(2.4)
        panel.spin_scan_steps.setValue(3)
        self.assertTrue(win.run_constrained_scan_task())
        self.assertTrue(
            _process_until(
                self.app,
                lambda: not panel.busy
                and len(win.open_documents) == 2
                and len(win._trajectory_frames) >= 3,
                timeout_s=10.0,
            )
        )
        self.assertGreaterEqual(len(win._trajectory_frames), 3)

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
