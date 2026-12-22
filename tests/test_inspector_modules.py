"""Unit and GUI tests for the modular inspector tabs, presets, and temporary Visitor slot."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from atmos_studio.qt_gui import state_history
from atmos_studio.qt_gui.inspector_modules import (
    BUILTIN_PRESETS,
    DEFAULT_PRESET_KEY,
    DeckConfig,
    InspectorLayoutState,
    MAX_CUSTOM_DECKS,
    MODULE_BY_KEY,
    MODULE_CATALOG,
    TOP_BAR_ADD_DECK_ID,
    TOP_BAR_DECK_IDS,
    TOP_BAR_VIEW_ID,
    TOP_BAR_VISITOR_ID,
    deserialize_custom_presets,
    load_custom_presets,
    load_inspector_layout,
    resolve_feature_module,
    save_custom_presets,
    save_inspector_layout,
    serialize_custom_presets,
)
from atmos_studio.qt_gui.window import AtomicStudioQtWindow


class TestInspectorLayoutState(unittest.TestCase):
    def test_minimal_default_and_max_four_decks(self) -> None:
        st = InspectorLayoutState()
        self.assertEqual(st.preset, DEFAULT_PRESET_KEY)
        self.assertEqual(st.decks, ())
        self.assertTrue(st.can_add_deck())

        self.assertEqual(st.add_deck("Build", ("structure_edit", "mol_builder")), 0)
        self.assertEqual(st.add_deck("Inspect", ("volumetric",)), 1)
        self.assertEqual(st.add_deck("Crystal", ("crystallography",)), 2)
        self.assertEqual(st.add_deck("Analyze", ("analysis_plots",)), 3)
        self.assertFalse(st.can_add_deck())
        self.assertIsNone(st.add_deck("Fifth"))
        self.assertEqual(len(st.decks), MAX_CUSTOM_DECKS)

    def test_module_dedup_moves_across_decks_and_reorders(self) -> None:
        st = InspectorLayoutState(
            preset="custom",
            decks=(
                DeckConfig("A", ("volumetric", "mol_builder")),
                DeckConfig("B", ("crystallography",)),
            ),
        )
        changed, moved_from = st.add_module(1, "volumetric")
        self.assertTrue(changed)
        self.assertEqual(moved_from, 0)
        self.assertEqual(st.decks[0].modules, ("mol_builder",))
        self.assertEqual(st.decks[1].modules, ("crystallography", "volumetric"))

        self.assertTrue(st.move_module(1, "volumetric", -1))
        self.assertEqual(st.decks[1].modules, ("volumetric", "crystallography"))
        self.assertFalse(st.move_module(1, "volumetric", -1))

    def test_normalization_and_corrupt_dict_tolerance(self) -> None:
        raw = {
            "preset": "custom",
            "decks": [
                {"name": "  ", "modules": ["mol_builder", "nonexistent_mod", "mol_builder"]},
                {"name": "Second Very Long Tab Title Name", "modules": ["mol_builder", "volumetric"]},
                {"name": "Third", "modules": ["studio_render"]},
                {"name": "Fourth", "modules": ["crystallography"]},
                {"name": "Fifth Ignored", "modules": ["analysis_plots"]},
            ],
        }
        st = InspectorLayoutState.from_dict(raw)
        self.assertEqual(len(st.decks), MAX_CUSTOM_DECKS)
        self.assertEqual(st.decks[0].name, "Module 1")
        self.assertEqual(st.decks[0].modules, ("mol_builder",))
        self.assertLessEqual(len(st.decks[1].name), 18)
        self.assertEqual(st.decks[1].modules, ("volumetric",))

        self.assertEqual(InspectorLayoutState.from_dict("corrupt").preset, DEFAULT_PRESET_KEY)

    def test_builtin_presets_and_custom_preset_roundtrip(self) -> None:
        st = InspectorLayoutState()
        for preset in BUILTIN_PRESETS:
            self.assertTrue(st.apply_preset(preset.key))
            self.assertEqual(st.preset, preset.key)
            self.assertLessEqual(len(st.decks), MAX_CUSTOM_DECKS)
            for d in st.decks:
                for m in d.modules:
                    self.assertIn(m, MODULE_BY_KEY)

        st.apply_preset("catalysis")
        from atmos_studio.qt_gui.inspector_modules import PresetSpec

        custom = [PresetSpec("user:my_flow", "My Flow", "Custom", st.decks, builtin=False)]
        restored = deserialize_custom_presets(serialize_custom_presets(custom))
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0].title, "My Flow")
        self.assertEqual(restored[0].decks, st.decks)
        # Sentinel "custom" key and non-user keys are ignored
        bad_raw = '[{"key": "custom", "title": "Bad", "decks": []}, {"key": "minimal", "title": "Dup", "decks": []}]'
        self.assertEqual(deserialize_custom_presets(bad_raw), [])

    def test_feature_resolution(self) -> None:
        self.assertEqual(resolve_feature_module("display"), "view")
        self.assertEqual(resolve_feature_module("pbc"), "view")
        self.assertEqual(resolve_feature_module("symmetry"), "crystallography")
        self.assertEqual(resolve_feature_module("polyhedra"), "topology_polyhedra")
        self.assertEqual(resolve_feature_module("mol_builder"), "mol_builder")
        self.assertEqual(resolve_feature_module("studio"), "studio_render")
        self.assertEqual(resolve_feature_module("unknown_xyz"), "view")


class TestModularInspectorGUI(unittest.TestCase):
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
        self.win.resize(1280, 800)
        self.win.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.win.close()
        self.app.processEvents()
        self._qs_patch.stop()
        self._tmp.cleanup()

    def test_layer_tabs_and_narrow_overflow(self) -> None:
        win = self.win
        self.assertEqual(
            [lbl for _, lbl, _ in win.top_mode_bar._all_items],
            ["View", "Layer 1", "+"],
        )
        self.assertEqual(win.tabs.currentIndex(), 0)

        # Add Layer 2 & Layer 3 and verify narrow TopModeBar folds non-active tabs into '▾'
        win.add_layer_tab("Layer 2")
        win.add_layer_tab("Layer 3")
        self.assertEqual(win.tabs.currentIndex(), 3)
        win.top_mode_bar.resize(190, 40)
        segs = win.top_mode_bar._segment_rects()
        seg_ids = [idx for idx, _, _, _ in segs]
        self.assertIn(0, seg_ids)
        self.assertIn(3, seg_ids)
        self.assertIn(win.top_mode_bar._overflow_id, seg_ids)
        self.assertGreater(len(win.top_mode_bar._overflow_items), 0)

    def test_reveal_module_mounts_fine_grained_tool_in_active_layer_and_expands(self) -> None:
        win = self.win
        win.reveal_module("volumetric", section=win.sec_isosurfaces)
        self.assertEqual(win.tabs.currentIndex(), 1)
        self.assertTrue(win.is_module_visible("volumetric"))
        self.assertTrue(win.sec_isosurfaces.is_expanded())

        win.reveal("symmetry", section=win.sec_symmetry)
        self.assertEqual(win.tabs.currentIndex(), 1)
        self.assertTrue(win.sec_symmetry.is_expanded())

        win.reveal_module("mol_builder", section=win.mol_builder_panel.sec_mol_pack)
        self.assertEqual(win.tabs.currentIndex(), 1)
        self.assertIn("pack_box", win._layer_workspace.layers[0].tools)
        self.assertTrue(win.mol_builder_panel.sec_mol_pack.is_expanded())

        win.reveal_module("pipeline_properties")
        self.assertEqual(win.tabs.currentIndex(), 1)
        self.assertTrue(win.is_module_visible("pipeline_properties"))

    def test_all_modules_stay_mounted_without_orphan_windows(self) -> None:
        win = self.win
        for idx in (0, 1):
            win.switch_tab(idx)
            self.app.processEvents()
            top_levels = [w for w in self.app.topLevelWidgets() if w.isVisible() and w is not win]
            self.assertEqual(top_levels, [], f"Leaked top-level widget on tab {idx}")

        for spec in MODULE_CATALOG:
            self.assertIn(spec.key, win._module_widgets)
        for attr in ("chk_show_atoms", "chk_polyhedra", "sec_supercell", "sec_mol_builder", "sec_isosurfaces", "pipeline_panel"):
            self.assertTrue(hasattr(win, attr), attr)

    def test_legacy_switch_tab_and_agent_independence(self) -> None:
        win = self.win
        win.switch_tab("studio")
        self.assertTrue(win.is_module_visible("studio_render"))
        self.assertEqual(win.tabs.currentIndex(), 1)
        cur_before = win.tabs.currentIndex()
        win.switch_tab("agent")
        self.assertTrue(win.is_agent_panel_open())
        self.assertEqual(win.tabs.currentIndex(), cur_before)

    def test_module_titles_and_ampersand_escaping(self) -> None:
        for spec in MODULE_CATALOG:
            for forbidden in ("ovito", "vesta", "avogadro"):
                self.assertNotIn(forbidden, spec.title.lower())
        self.assertEqual(MODULE_BY_KEY["analysis_plots"].title, "Analysis & Plots")


if __name__ == "__main__":
    unittest.main()
