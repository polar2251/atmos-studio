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

    def test_starts_minimal_and_adds_up_to_four_decks_with_narrow_overflow(self) -> None:
        win = self.win
        self.assertEqual(win._inspector_layout.preset, "minimal")
        self.assertEqual([lbl for _, lbl, _ in win.top_mode_bar._all_items], ["View", "+"])
        self.assertEqual(win.tabs.currentIndex(), TOP_BAR_VIEW_ID)

        # Clicking '+' adds Decks 1..4 and hides '+' once full
        for k in range(MAX_CUSTOM_DECKS):
            win._on_nav_mode_clicked(TOP_BAR_ADD_DECK_ID)
            self.assertEqual(len(win._inspector_layout.decks), k + 1)
            self.assertEqual(win.tabs.currentIndex(), TOP_BAR_DECK_IDS[k])
        self.assertEqual(
            [lbl for _, lbl, _ in win.top_mode_bar._all_items],
            ["View", "Module 1", "Module 2", "Module 3", "Module 4"],
        )

        # On a narrow top bar, non-active tabs fold into '▾' while keeping View and active tab visible
        win.top_mode_bar.resize(210, 40)
        segs = win.top_mode_bar._segment_rects()
        seg_ids = [idx for idx, _, _, _ in segs]
        self.assertIn(TOP_BAR_VIEW_ID, seg_ids)
        self.assertIn(TOP_BAR_DECK_IDS[3], seg_ids)
        self.assertIn(win.top_mode_bar._overflow_id, seg_ids)
        self.assertGreater(len(win.top_mode_bar._overflow_items), 0)

        # Removing active Deck 4 falls back cleanly to View and restores '+'
        self.assertTrue(win.remove_inspector_deck(3))
        self.assertEqual(win.tabs.currentIndex(), TOP_BAR_VIEW_ID)
        self.assertEqual(
            [lbl for _, lbl, _ in win.top_mode_bar._all_items],
            ["View", "Module 1", "Module 2", "Module 3", "+"],
        )

    def test_visitor_slot_reveal_pin_and_close(self) -> None:
        win = self.win
        # Unmounted module opens in Visitor slot
        win.reveal_module("volumetric", section=win.sec_isosurfaces)
        self.assertEqual(win._visitor_module, "volumetric")
        self.assertEqual(win.tabs.currentIndex(), TOP_BAR_VISITOR_ID)
        self.assertTrue(win.is_module_visible("volumetric"))
        self.assertTrue(win.sec_isosurfaces.is_expanded())
        self.assertIn(TOP_BAR_VISITOR_ID, win.top_mode_bar._ghost_ids)

        # Pin as a new tab clears Visitor and mounts into Deck 1
        self.assertTrue(win.pin_visitor_module(-1))
        self.assertIsNone(win._visitor_module)
        self.assertEqual(win.tabs.currentIndex(), TOP_BAR_DECK_IDS[0])
        self.assertTrue(win.is_module_visible("volumetric"))

        # Reveal another unmounted module -> Visitor again, then close returns to View
        win.reveal("symmetry", section=win.sec_symmetry)
        self.assertEqual(win._visitor_module, "crystallography")
        self.assertEqual(win.tabs.currentIndex(), TOP_BAR_VISITOR_ID)
        win.close_visitor_module()
        self.assertIsNone(win._visitor_module)
        self.assertEqual(win.tabs.currentIndex(), TOP_BAR_VIEW_ID)

    def test_reparenting_never_creates_orphan_windows_and_preserves_widgets(self) -> None:
        win = self.win
        for preset in BUILTIN_PRESETS:
            self.assertTrue(win.apply_inspector_preset(preset.key, persist=False))
            self.app.processEvents()
            top_levels = [w for w in self.app.topLevelWidgets() if w.isVisible() and w is not win]
            self.assertEqual(top_levels, [], f"Leaked top-level widget under preset {preset.key}")

        # Every catalog module is still alive and owns its sections
        for spec in MODULE_CATALOG:
            self.assertIn(spec.key, win._module_widgets)
        for attr in ("chk_show_atoms", "chk_polyhedra", "sec_supercell", "sec_mol_builder", "sec_isosurfaces", "pipeline_panel"):
            self.assertTrue(hasattr(win, attr), attr)

    def test_custom_preset_and_layout_persist_across_restart(self) -> None:
        win = self.win
        win.add_inspector_deck("Surface", ("structure_edit", "mol_builder"))
        win.add_inspector_deck("Fields", ("volumetric",))
        saved = win.save_custom_inspector_preset("Lab Catalysis")
        self.assertIsNotNone(saved)

        qs = QSettings(self._qs_path, QSettings.Format.IniFormat)
        restored_layout = load_inspector_layout(qs)
        restored_presets = load_custom_presets(qs)
        self.assertEqual([d.name for d in restored_layout.decks], ["Surface", "Fields"])
        self.assertEqual([p.title for p in restored_presets], ["Lab Catalysis"])

        # Re-open a fresh window against the same QSettings
        win2 = AtomicStudioQtWindow()
        try:
            self.assertEqual([d.name for d in win2._inspector_layout.decks], ["Surface", "Fields"])
            self.assertEqual([p.title for p in win2._custom_inspector_presets], ["Lab Catalysis"])
        finally:
            win2.close()

    def test_legacy_switch_tab_and_agent_independence(self) -> None:
        win = self.win
        win.switch_tab("studio")
        self.assertTrue(win.is_module_visible("studio_render"))
        cur_before = win.tabs.currentIndex()
        win.switch_tab("agent")
        self.assertTrue(win.is_agent_panel_open())
        self.assertEqual(win.tabs.currentIndex(), cur_before)

    def test_unicode_presets_do_not_collide_and_popover_closes(self) -> None:
        win = self.win
        win.apply_inspector_preset("catalysis", persist=False)
        p1 = win.save_custom_inspector_preset("촉매 표면")
        win.apply_inspector_preset("crystal", persist=False)
        p2 = win.save_custom_inspector_preset("배터리 결정")
        self.assertIsNotNone(p1)
        self.assertIsNotNone(p2)
        self.assertNotEqual(p1.key, p2.key)
        self.assertEqual(len(win._custom_inspector_presets), 2)

        win.resize(1024, 768)
        win._show_module_manager_popover()
        self.app.processEvents()
        pop = win._module_manager_popover
        self.assertIsNotNone(pop)
        self.assertTrue(pop.isVisible())
        pop.close()
        self.app.processEvents()

    def test_module_titles_and_menu_ampersand_escaping(self) -> None:
        import re

        for spec in MODULE_CATALOG:
            for forbidden in ("ovito", "vesta", "avogadro"):
                self.assertNotIn(forbidden, spec.title.lower())
        self.assertEqual(MODULE_BY_KEY["analysis_plots"].title, "Analysis & Plots")

        win = self.win
        win.add_inspector_deck("Analysis", ())
        menu = win._build_add_module_menu(0)
        self.assertIsNotNone(menu)
        captured_texts = [act.text() for act in menu.actions() if not act.isSeparator()]
        menu.close()

        self.assertGreaterEqual(len(captured_texts), 10)
        # Every ampersand in QMenu action text must be doubled ('&&') so Qt never draws '_' mnemonics
        single_amp = re.compile(r"(?<!&)&(?!&)")
        for txt in captured_texts:
            self.assertIsNone(single_amp.search(txt), f"Unescaped '&' in QMenu action: {txt!r}")
        self.assertTrue(any("Analysis && Plots" in t for t in captured_texts))
        self.assertTrue(any("Bonds && Polyhedra" in t for t in captured_texts))


if __name__ == "__main__":
    unittest.main()
