"""Scientific Inspector lenses, the independent Studio Agent panel, the Pipeline Stack UI,
Topology Rules UI and the draggable color_by colorbar."""

from __future__ import annotations

import shutil
import tempfile
import time
import unittest
from pathlib import Path

from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]
CU_BULK = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"


def _process_until(app, predicate, timeout_s: float = 6.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


class TestLensKeys(unittest.TestCase):
    """Pure-Python lens routing helpers (no window needed)."""

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_lens_keys_and_legacy_alias_normalization(self) -> None:
        from atmos_studio.qt_gui.ui_builders import (
            AGENT_PANEL_KEY,
            LENS_KEYS,
            TAB_KEYS,
            normalize_tab_key,
        )

        self.assertEqual(LENS_KEYS, ("display", "structure", "analyze", "studio"))
        self.assertEqual(TAB_KEYS, LENS_KEYS)
        self.assertEqual(AGENT_PANEL_KEY, "agent")
        expected = {
            "display": "display",
            "structure": "structure",
            "analyze": "analyze",
            "studio": "studio",
            "view": "display",
            "View": "display",
            "examples": "display",
            "selection": "analyze",
            "select": "analyze",
            " SELECT ": "analyze",
            "lighting": "studio",
            "scene": "studio",
            "render": "studio",
            "topology": "structure",
            "pbc": "structure",
            "agent": "agent",
            "ai": "agent",
            "": "display",
            None: "display",
            "no-such-tab": "display",
        }
        for raw, want in expected.items():
            self.assertEqual(normalize_tab_key(raw), want, f"normalize_tab_key({raw!r})")
        for idx, key in enumerate(LENS_KEYS):
            self.assertEqual(normalize_tab_key(idx), key)
        self.assertEqual(normalize_tab_key(-1), "display")
        self.assertEqual(normalize_tab_key(len(LENS_KEYS)), "display")
        self.assertEqual(normalize_tab_key(True), "display")

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
    def test_parse_and_format_pair_cutoffs(self) -> None:
        from atmos_studio.core.topology import BondRules
        from atmos_studio.qt_gui.ui_builders import format_pair_cutoffs, parse_pair_cutoffs

        self.assertEqual(parse_pair_cutoffs(""), {})
        self.assertEqual(parse_pair_cutoffs("  ,  ; "), {})
        parsed = parse_pair_cutoffs("Mn-O: 1.5..2.3, Li-O: ..2.4; C-H: 1.2")
        self.assertEqual(parsed, {"Mn-O": [1.5, 2.3], "Li-O": [0.0, 2.4], "C-H": [0.0, 1.2]})
        for bad in ("Mn-O 2.3", "Mn-O: abc", "MnO: 1..2", "Mn-O: 1.5..", "Mn-O-Li: 2"):
            with self.assertRaises(ValueError, msg=bad):
                parse_pair_cutoffs(bad)

        rules = BondRules(preset="unified", pair_cutoffs=parsed)
        text = format_pair_cutoffs(rules.pair_cutoffs)
        self.assertEqual(text, "C-H: ..1.2, Li-O: ..2.4, Mn-O: 1.5..2.3")
        self.assertEqual(BondRules(preset="unified", pair_cutoffs=parse_pair_cutoffs(text)).to_dict(), rules.to_dict())


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestWorkbenchLenses(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_lens_settings_")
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

    def tearDown(self) -> None:
        import gc
        from PySide6.QtCore import QCoreApplication, QEvent

        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        gc.collect()

    # -- helpers --

    def _window(self, width: int = 1280, height: int = 820):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        win.resize(width, height)
        win.show()
        self.app.processEvents()
        return win

    def _close(self, win) -> None:
        win.close()
        self.app.processEvents()

    def _load(self, win, path: Path = CU_BULK) -> None:
        win.open_path(str(path))
        self.assertTrue(
            _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None),
            f"Structure {path.name} did not load",
        )

    @staticmethod
    def _shortcut(win, text: str):
        from PySide6.QtGui import QKeySequence, QShortcut

        hits = [
            sc
            for sc in win.findChildren(QShortcut)
            if sc.key().toString(QKeySequence.SequenceFormat.PortableText) == text
        ]
        assert len(hits) == 1, f"expected exactly one {text} shortcut, found {len(hits)}"
        return hits[0]

    def _wait_diag(self, win, step_id: str) -> str:
        self.assertTrue(
            _process_until(self.app, lambda: bool(win.doc.pipeline_diagnostics.get(step_id))),
            f"No diagnostic for pipeline step {step_id}",
        )
        return win.doc.pipeline_diagnostics[step_id]

    # -- 1. lenses & invariants --

    def test_four_lenses_titles_pages_and_tool_invariants(self) -> None:
        from atmos_studio.qt_gui.ui_builders import LENS_KEYS

        win = self._window()
        try:
            self._load(win)
            self.assertEqual(win.tabs.count(), 4)
            self.assertEqual([win.tabs.tabText(i) for i in range(4)], ["Display", "Structure", "Analyze", "Studio"])
            self.assertEqual(
                [lbl for _i, lbl, _t in win.top_mode_bar._all_items], ["Display", "Structure", "Analyze", "Studio"]
            )
            pages = {key: win.tabs.widget(win.tab_index(key)) for key in LENS_KEYS}
            self.assertIs(pages["display"], win.view_scroll)
            self.assertIs(pages["structure"], win.structure_scroll)
            self.assertIs(pages["analyze"], win.analyze_scroll)
            self.assertIs(pages["studio"], win.studio_scroll)

            # Each lens owns its domain controls (legacy widget names unchanged)
            owners = {
                "display": (win.chk_show_atoms, win.combo_bonds, win.chk_show_legend, win.sec_slicing, win.sec_vectors),
                "structure": (
                    win.sec_supercell,
                    win.spin_rep_x,
                    win.sec_topology,
                    win.combo_bond_rules_preset,
                    win.sec_isosurfaces,
                    win.btn_export_structure,
                ),
                "analyze": (
                    win.ai_findings_card,
                    win.pipeline_panel,
                    win.combo_color_by,
                    win.combo_z_colormap,
                    win.combo_color_by_scope,
                    win.entry_sel_query,
                    win.btn_pin_measure,
                    win.btn_clear_annotations,
                ),
                "studio": (
                    win.spin_key_azimuth,
                    win.chk_depth_fog,
                    win.sec_bokeh,
                    win.sec_atom_lights,
                    win.combo_resolution,
                    win.btn_studio_render_highres,
                    win.chk_auto_preview,
                ),
            }
            for key, widgets in owners.items():
                for w in widgets:
                    self.assertTrue(pages[key].isAncestorOf(w), f"{w.objectName() or type(w).__name__} not in {key} lens")
            self.assertFalse(any(page.isAncestorOf(win.entry_ai_prompt) for page in pages.values()))
            self.assertTrue(win.agent_dock.isAncestorOf(win.entry_ai_prompt))
            self.assertTrue(win.btn_studio_render_highres.isEnabled())

            # I1: switching lenses (tabs, aliases, top bar) never changes the Select/Measure tool
            for tool in ("measure", "select"):
                win.set_active_tool(tool)
                for key in ("analyze", "studio", "structure", "view", "render", "selection", 3, 0):
                    win._on_nav_mode_clicked(key)
                    self.app.processEvents()
                    self.assertEqual(win.viewport.active_tool, tool)
                    self.assertEqual(win.tool_rail.active_tool, tool)

            # I2: switching tools never changes the active lens
            for key in LENS_KEYS:
                win.switch_tab(key)
                for tool in ("measure", "select"):
                    win.set_active_tool(tool)
                    self.assertEqual(win.active_tab_key(), key)
        finally:
            self._close(win)

    def _assert_agent_toggle_keeps_lens_and_tool(self, win, *, wide: bool) -> None:
        sc = self._shortcut(win, "Ctrl+L")
        for lens, tool in (("structure", "measure"), ("analyze", "select"), ("studio", "measure")):
            win.switch_tab(lens)
            win.set_active_tool(tool)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            sc.activated.emit()  # Ctrl+L
            self.app.processEvents()
            self.assertTrue(win.is_agent_panel_open())
            self.assertTrue(win.agent_dock.isVisible())
            self.assertTrue(win.btn_toggle_agent.isChecked())
            self.assertTrue(win.is_tab_active("agent"))
            self.assertEqual(win.active_tab_key(), lens)  # I5
            self.assertEqual(win.viewport.active_tool, tool)  # I5
            self.assertTrue(316 <= win.agent_dock.width() <= 350, win.agent_dock.width())
            # Wide windows keep the inspector beside the Agent; narrow ones hand the right edge to the Agent.
            self.assertEqual(win._inspector_open, wide)
            self.assertEqual(win.sidebar.isVisible(), wide)

            sc.activated.emit()  # Ctrl+L again
            self.app.processEvents()
            self.assertFalse(win.is_agent_panel_open())
            self.assertTrue(win.agent_dock.isHidden())
            self.assertFalse(win.btn_toggle_agent.isChecked())
            self.assertTrue(win._inspector_open)
            self.assertEqual(win.active_tab_key(), lens)
            self.assertEqual(win.viewport.active_tool, tool)

        # The top-bar Agent button toggles the same panel
        win.btn_toggle_agent.click()
        self.app.processEvents()
        self.assertTrue(win.is_agent_panel_open())
        win.btn_toggle_agent.click()
        self.app.processEvents()
        self.assertFalse(win.is_agent_panel_open())

    def test_agent_panel_ctrl_l_narrow_swaps_with_inspector(self) -> None:
        from atmos_studio.qt_gui.ui_builders import AGENT_DOCK_WIDE_MIN_WIDTH

        win = self._window(1280, 820)
        try:
            self._load(win)
            self.assertLess(win.width(), AGENT_DOCK_WIDE_MIN_WIDTH)
            self._assert_agent_toggle_keeps_lens_and_tool(win, wide=False)

            # Re-opening the inspector on a narrow window closes the Agent, keeping lens & tool
            win.switch_tab("analyze")
            win.set_active_tool("measure")
            win.toggle_agent_panel(True)
            self.assertFalse(win._inspector_open)
            win.toggle_inspector(True)
            self.app.processEvents()
            self.assertFalse(win.is_agent_panel_open())
            self.assertTrue(win._inspector_open)
            self.assertEqual(win.active_tab_key(), "analyze")
            self.assertEqual(win.viewport.active_tool, "measure")

            # Legacy routes to the Agent open the panel instead of an inspector page
            for route in (lambda: win.switch_tab("agent"), lambda: win.set_active_tab("ai"), lambda: win.open_inspector_tab("agent")):
                route()
                self.app.processEvents()
                self.assertTrue(win.is_agent_panel_open())
                self.assertEqual(win.active_tab_key(), "analyze")
                win.toggle_agent_panel(False)
                self.app.processEvents()
                self.assertTrue(win._inspector_open)
        finally:
            self._close(win)

    def test_agent_panel_ctrl_l_wide_docks_beside_inspector_and_follows_resize(self) -> None:
        from atmos_studio.qt_gui.ui_builders import AGENT_DOCK_WIDE_MIN_WIDTH

        win = self._window(1600, 900)
        try:
            self._load(win)
            self.assertGreaterEqual(win.width(), AGENT_DOCK_WIDE_MIN_WIDTH)
            self._assert_agent_toggle_keeps_lens_and_tool(win, wide=True)

            # Both panels visible side by side, the Agent between the viewport and the inspector
            win.switch_tab("structure")
            win.set_active_tool("measure")
            win.toggle_agent_panel(True)
            self.app.processEvents()
            self.assertTrue(win._inspector_open and win.agent_dock.isVisible())
            dock_x = win.agent_dock.mapTo(win, win.agent_dock.rect().topLeft()).x()
            side_x = win.sidebar.mapTo(win, win.sidebar.rect().topLeft()).x()
            vp_x = win.viewport.mapTo(win, win.viewport.rect().topLeft()).x()
            self.assertLess(vp_x, dock_x)
            self.assertLess(dock_x, side_x)

            # Shrinking below the threshold swaps the inspector out; growing back restores it
            win.resize(1200, 820)
            self.assertTrue(_process_until(self.app, lambda: not win._inspector_open))
            self.assertTrue(win.is_agent_panel_open())
            self.assertEqual(win.active_tab_key(), "structure")
            win.resize(1600, 900)
            self.assertTrue(_process_until(self.app, lambda: win._inspector_open))
            self.assertTrue(win.is_agent_panel_open())
            self.assertEqual(win.active_tab_key(), "structure")
            self.assertEqual(win.viewport.active_tool, "measure")
            win.toggle_agent_panel(False)
        finally:
            self._close(win)

    def test_command_palette_routes_lenses_and_agent_panel(self) -> None:
        win = self._window()
        try:
            entries = {e["id"]: e for e in win.build_command_palette_entries()}
            for key in ("display", "structure", "analyze", "studio"):
                entries[f"lens_{key}"]["callback"]()
                self.app.processEvents()
                self.assertEqual(win.active_tab_key(), key)
            agent = entries["toggle_agent_panel"]
            self.assertEqual(agent["shortcut"], "Ctrl+L")
            agent["callback"]()
            self.app.processEvents()
            self.assertTrue(win.is_agent_panel_open())
            self.assertEqual(win.active_tab_key(), "studio")
            agent["callback"]()
            self.app.processEvents()
            self.assertFalse(win.is_agent_panel_open())
        finally:
            self._close(win)

    # -- 2. Pipeline Stack UI --

    def test_pipeline_stack_add_toggle_move_delete_diagnostics_and_combos(self) -> None:
        win = self._window()
        try:
            self._load(win)
            n0 = len(win._structure_cache["symbols"])
            win.switch_tab("analyze")
            panel = win.pipeline_panel
            self.assertFalse(panel.lbl_empty.isHidden())
            self.assertTrue(panel.editor.isHidden())

            # + Compute → column offered to Color by, live "finite" diagnostic
            panel.btn_add_compute.click()
            self.assertEqual(panel.editor_kind, "compute")
            self.assertFalse(panel.editor.isHidden())
            panel.edit_compute_name.setText("height")
            panel.edit_compute_expr.setText("z - min(z)")
            panel.btn_editor_apply.click()
            self.assertTrue(panel.editor.isHidden())
            self.assertEqual([s.kind for s in win.doc.pipeline], ["compute"])
            compute_id = win.doc.pipeline[0].id
            self.assertIn(compute_id, panel.rows)
            self.assertTrue(panel.lbl_empty.isHidden())
            diag = self._wait_diag(win, compute_id)
            self.assertTrue(diag.startswith(f"height: {n0}/{n0} finite"), diag)
            self.assertGreaterEqual(win.combo_color_by.findData("height"), 0)
            self.assertTrue(_process_until(self.app, lambda: panel.rows[compute_id].severity == "ok"))
            self.assertEqual(panel.rows[compute_id].lbl_stage.text(), "Physics")

            # Invalid expression → inline error, nothing added, no undo step
            hist = len(win._history)
            panel.btn_add_compute.click()
            panel.edit_compute_name.setText("broken")
            panel.edit_compute_expr.setText("z +")
            self.assertIsNone(panel.submit_editor())
            self.assertFalse(panel.editor.isHidden())
            self.assertFalse(panel.lbl_editor_error.isHidden())
            self.assertTrue(panel.lbl_editor_error.text())
            self.assertEqual(len(win.doc.pipeline), 1)
            self.assertEqual(len(win._history), hist)
            panel.btn_editor_cancel.click()
            self.assertTrue(panel.editor.isHidden())
            self.assertTrue(panel.lbl_editor_error.isHidden())

            # + Select → @scope offered to Color by scope
            panel.btn_add_select.click()
            panel.edit_select_name.setText("copper")
            panel.edit_select_expr.setText("elem=Cu")
            panel.btn_editor_apply.click()
            select_id = win.doc.pipeline[-1].id
            self.assertEqual(self._wait_diag(win, select_id), f"@copper: {n0} atoms")
            self.assertGreaterEqual(win.combo_color_by_scope.findText("@copper"), 0)

            # A select step that fails at evaluation shows an error badge and counts in the header
            panel.btn_add_select.click()
            panel.edit_select_name.setText("ghost")
            panel.edit_select_expr.setText("@nosuch")
            panel.btn_editor_apply.click()
            ghost_id = win.doc.pipeline[-1].id
            self.assertTrue(self._wait_diag(win, ghost_id).startswith("error:"))
            self.assertTrue(_process_until(self.app, lambda: panel.rows[ghost_id].severity == "error"))
            self.assertEqual(panel.rows[ghost_id].lbl_diag.property("severity"), "error")
            self.assertIn("1 error", panel.lbl_count.text())

            # Disable → "Disabled" (off), re-enable via the row checkbox
            panel.rows[ghost_id].chk_enabled.click()
            self.assertFalse(win.doc.find_pipeline_step(ghost_id).enabled)
            self.assertTrue(_process_until(self.app, lambda: panel.rows[ghost_id].severity == "off"))
            self.assertEqual(panel.rows[ghost_id].lbl_diag.text(), "Disabled")
            self.assertNotIn("error", panel.lbl_count.text())

            # Delete the failing step
            panel.rows[ghost_id].btn_delete.click()
            self.app.processEvents()
            self.assertIsNone(win.doc.find_pipeline_step(ghost_id))
            self.assertNotIn(ghost_id, panel.rows)

            # + Slice (View stage) keeps a slab of atoms
            panel.btn_add_slice.click()
            self.assertEqual(panel.editor_kind, "slice")
            panel.combo_slice_axis.setCurrentText("z")
            panel.spin_slice_thickness.setValue(3.0)
            panel.btn_editor_apply.click()
            slice_step = win.doc.pipeline[-1]
            self.assertEqual((slice_step.kind, slice_step.stage), ("slice", "l2b"))
            self.assertEqual(panel.rows[slice_step.id].lbl_stage.text(), "View")
            self.assertTrue(self._wait_diag(win, slice_step.id).startswith("kept "))
            self.assertTrue(_process_until(self.app, lambda: 0 < len(win._structure_cache["symbols"]) < n0))

            # Move the slice step up one place
            ids_before = [s.id for s in win.doc.pipeline]
            hist = len(win._history)
            self.assertFalse(panel.rows[slice_step.id].btn_down.isEnabled())
            panel.rows[slice_step.id].btn_up.click()
            ids_after = [s.id for s in win.doc.pipeline]
            self.assertEqual(ids_after.index(slice_step.id), ids_before.index(slice_step.id) - 1)
            row_order = [panel.rows_layout.itemAt(i).widget().step_id for i in range(panel.rows_layout.count())]
            self.assertEqual(row_order, ids_after)

            # Each edit is one undo step: Undo the move restores the previous order
            self.assertTrue(_process_until(self.app, lambda: len(win._history) == hist + 1))
            win.undo()
            self.assertTrue(_process_until(self.app, lambda: [s.id for s in win.doc.pipeline] == ids_before))
            self.assertTrue(
                _process_until(
                    self.app,
                    lambda: [panel.rows_layout.itemAt(i).widget().step_id for i in range(panel.rows_layout.count())] == ids_before,
                )
            )
        finally:
            self._close(win)

    def test_findings_and_query_field_create_select_steps(self) -> None:
        win = self._window()
        try:
            self._load(win)
            n0 = len(win._structure_cache["symbols"])
            win.switch_tab("analyze")

            step = win._add_finding_select_step({"id": "Undercoordinated Cu", "query": "elem=Cu"})
            self.assertIsNotNone(step)
            self.assertEqual(step.params["name"], "undercoordinated_cu")
            self.assertEqual(self._wait_diag(win, step.id), f"@undercoordinated_cu: {n0} atoms")
            step2 = win._add_finding_select_step({"id": "Undercoordinated Cu", "query": "elem=Cu"})
            self.assertEqual(step2.params["name"], "undercoordinated_cu_2")
            self.assertIsNone(win._add_finding_select_step({"id": "no-query"}))
            self.assertGreaterEqual(win.combo_color_by_scope.findText("@undercoordinated_cu"), 0)

            # Query field selects atoms directly; malformed queries show an inline error
            win.entry_sel_query.setText("elem=Cu")
            matches = win._on_selection_query_submitted()
            self.assertEqual(len(matches), n0)
            self.assertEqual(win._selected_atoms, set(range(n0)))
            self.assertTrue(win.lbl_sel_query_error.isHidden())
            win.entry_sel_query.setText("elem=Cu &")
            self.assertIsNone(win._on_selection_query_submitted())
            self.assertFalse(win.lbl_sel_query_error.isHidden())
            self.assertIn("&", win.lbl_sel_query_error.text())
            self.assertEqual(win._selected_atoms, set(range(n0)))

            # "+ Step" keeps the query as a named pipeline selection
            win.entry_sel_query.setText("elem=Cu")
            q_step = win._on_selection_query_to_step()
            self.assertEqual((q_step.kind, q_step.params["name"], q_step.params["expr"]), ("select", "query", "elem=Cu"))
            self.assertIn(q_step.id, win.pipeline_panel.rows)
        finally:
            self._close(win)

    # -- 3. Topology Rules UI --

    def test_topology_rules_ui_updates_document_and_rebuilds(self) -> None:
        from unittest.mock import patch

        win = self._window()
        try:
            self._load(win)
            n0 = len(win._structure_cache["symbols"])
            win.switch_tab("structure")
            self.assertEqual(win.combo_bond_rules_preset.currentData(), "legacy_v1")
            self.assertAlmostEqual(win.spin_bond_tolerance.value(), 1.20)
            self.assertAlmostEqual(win.spin_bond_tolerance.minimum(), 0.80)
            self.assertAlmostEqual(win.spin_bond_tolerance.maximum(), 1.60)
            self.assertFalse(win.spin_bond_tolerance.isEnabled())
            self.assertEqual(win.entry_bond_pair_cutoffs.text(), "")

            # A CN-based selection makes the rules' effect observable in the evaluated pipeline
            coord = win.apply_pipeline_action(
                "add_pipeline_step", kind="select", params={"name": "bonded", "expr": "cn>=1"}
            )
            self._wait_diag(win, coord.id)

            # Each rules edit re-inspects the structure and records exactly one undo step
            hist = len(win._history)
            with patch.object(win, "_schedule_inspect", wraps=win._schedule_inspect) as spy:
                win.combo_bond_rules_preset.setCurrentIndex(win.combo_bond_rules_preset.findData("unified"))
                self.assertEqual(win.doc.bond_rules.preset, "unified")
                self.assertTrue(win.spin_bond_tolerance.isEnabled())
                self.assertEqual(spy.call_count, 1)
            self.assertTrue(_process_until(self.app, lambda: len(win._history) == hist + 1))
            self.assertEqual(win.doc.pipeline_diagnostics.get(coord.id), f"@bonded: {n0} atoms")

            win.spin_bond_tolerance.setValue(1.35)
            self.assertAlmostEqual(win.doc.bond_rules.tolerance, 1.35)
            self.assertTrue(_process_until(self.app, lambda: len(win._history) == hist + 2))

            win.entry_bond_pair_cutoffs.setText("Cu-Cu: ..2.0")
            win.entry_bond_pair_cutoffs.editingFinished.emit()
            self.assertEqual(win.doc.bond_rules.pair_cutoffs, {("Cu", "Cu"): (0.0, 2.0)})
            # Nearest Cu-Cu (~2.55 Å) is now outside the window: no atom keeps a neighbour
            self.assertTrue(
                _process_until(self.app, lambda: win.doc.pipeline_diagnostics.get(coord.id) == "@bonded: 0 atoms")
            )
            self.assertTrue(_process_until(self.app, lambda: len(win._history) == hist + 3))

            # Malformed / inverted pairs are rejected inline and leave the rules unchanged
            before = win.doc.bond_rules.to_dict()
            for bad in ("Cu-Cu 2.0", "Mn-O: 2.3..1.5"):
                win.entry_bond_pair_cutoffs.setText(bad)
                win.entry_bond_pair_cutoffs.editingFinished.emit()
                self.assertEqual(win.doc.bond_rules.to_dict(), before)
                self.assertFalse(win.lbl_bond_rules_status.isHidden())
                self.assertEqual(win.lbl_bond_rules_status.property("status"), "error")

            win.entry_bond_pair_cutoffs.setText("Mn-O: 1.5..2.3")
            win.entry_bond_pair_cutoffs.editingFinished.emit()
            self.assertEqual(win.doc.bond_rules.pair_cutoffs, {("Mn", "O"): (1.5, 2.3)})
            self.assertTrue(win.lbl_bond_rules_status.isHidden())

            # Undo restores the previous rules and mirrors them back into the controls
            self.assertTrue(_process_until(self.app, lambda: len(win._history) == hist + 4))
            win.undo()
            self.assertEqual(win.doc.bond_rules.pair_cutoffs, {("Cu", "Cu"): (0.0, 2.0)})
            self.assertEqual(win.entry_bond_pair_cutoffs.text(), "Cu-Cu: ..2")
            self.assertEqual(win.combo_bond_rules_preset.currentData(), "unified")
        finally:
            self._close(win)

    # -- 4. Draggable colorbar --

    def _enable_color_by(self, win) -> None:
        win.combo_color_by.setCurrentIndex(win.combo_color_by.findData("z"))
        self.assertTrue(
            _process_until(self.app, lambda: win._vp_scene is not None and win._vp_scene.colormap_info is not None)
        )

    def _paint_overlay(self, win):
        from PySide6.QtGui import QImage, QPainter

        vp = win.viewport
        img = QImage(max(1, vp.width()), max(1, vp.height()), QImage.Format.Format_ARGB32)
        img.fill(0)
        p = QPainter(img)
        vp._overlay.paint_onto(p, img.width(), img.height())
        p.end()
        return vp._colorbar_hit_rect

    def test_colorbar_hit_test_drag_undo_redo_and_project_round_trip(self) -> None:
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from atmos_studio.core.project import load_project

        Left = Qt.MouseButton.LeftButton

        def mouse(kind: QEvent.Type, pt: QPointF) -> QMouseEvent:
            held = Left if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove) else Qt.MouseButton.NoButton
            btn = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else Left
            return QMouseEvent(kind, pt, pt, btn, held, Qt.KeyboardModifier.NoModifier)

        with tempfile.TemporaryDirectory(prefix="atmos_colorbar_") as tmp:
            td = Path(tmp)
            src = td / "cu.cif"
            shutil.copy(CU_BULK, src)
            win = self._window()
            try:
                self._load(win, src)
                vp = win.viewport
                self.assertIsNone(win._vp_scene.colorbar_pos)
                self._enable_color_by(win)
                rect = self._paint_overlay(win)
                self.assertIsNotNone(rect)
                fx0, fy0, fw, fh = vp.frame_rect()
                # Default anchor: right-middle of the render frame
                self.assertGreater(rect.center().x(), fx0 + fw * 0.5)
                self.assertTrue(vp._colorbar_hit(rect.center()))
                self.assertFalse(vp._colorbar_hit(QPointF(fx0 + 3.0, fy0 + 3.0)))

                # A click on the colorbar (no movement) neither moves it, selects atoms nor records history
                hist = len(win._history)
                sel_before = set(win._selected_atoms)
                c = rect.center()
                vp.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, c))
                vp.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease, c))
                self.app.processEvents()
                self.assertIsNone(win._vp_scene.colorbar_pos)
                self.assertEqual(set(win._selected_atoms), sel_before)
                self.assertEqual(len(win._history), hist)

                # Drag to the left edge: anchor moves, camera does not orbit, one undo step
                quat_before = tuple(float(v) for v in win._vp_scene.quat)
                grab_dx = c.x() - rect.left()
                target = QPointF(fx0 + 24.0 + grab_dx, c.y())
                vp.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, c))
                self.assertEqual(vp._drag_mode, "colorbar")
                vp.mouseMoveEvent(mouse(QEvent.Type.MouseMove, QPointF((c.x() + target.x()) * 0.5, c.y())))
                vp.mouseMoveEvent(mouse(QEvent.Type.MouseMove, target))
                vp.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease, target))
                self.app.processEvents()
                pos = win._vp_scene.colorbar_pos
                self.assertIsNotNone(pos)
                u, v = pos
                self.assertAlmostEqual(u, 24.0 / fw, delta=0.01)
                self.assertAlmostEqual(v, (rect.top() - fy0) / fh, delta=0.01)
                self.assertEqual(tuple(float(q) for q in win._vp_scene.quat), quat_before)
                self.assertEqual(win._colorbar_pos, (u, v))
                self.assertEqual(win._colorbar_pos_list(), [u, v])
                self.assertEqual(len(win._history), hist + 1)
                moved_rect = self._paint_overlay(win)
                self.assertLess(moved_rect.center().x(), fx0 + fw * 0.5)
                self.assertTrue(vp._colorbar_hit(moved_rect.center()))

                # The colorbar anchor survives viewport rebuilds (e.g. a colormap change)
                win.combo_z_colormap.setCurrentText("viridis")
                self.app.processEvents()
                self.assertEqual(win._vp_scene.colorbar_pos, (u, v))

                # Undo / Redo
                while win._vp_scene.colorbar_pos is not None and win._history.can_undo:
                    win.undo()
                    self.app.processEvents()
                self.assertIsNone(win._vp_scene.colorbar_pos)
                self.assertIsNone(win._colorbar_pos)
                while win._vp_scene.colorbar_pos is None and win._history.can_redo:
                    win.redo()
                    self.app.processEvents()
                self.assertEqual(win._vp_scene.colorbar_pos, (u, v))
                self.assertEqual(win._colorbar_pos, (u, v))

                # .atmos.json save keeps the anchor under presentation.overlays.colorbar_pos
                proj = win.save_project_file(td / "cu_cb")
                data = load_project(proj)
                self.assertEqual(data["presentation"]["overlays"]["colorbar_pos"], [u, v])
            finally:
                self._close(win)

            win2 = self._window()
            try:
                win2.open_path(str(proj))
                self.assertTrue(
                    _process_until(
                        self.app,
                        lambda: win2._project_path == Path(proj).resolve() and win2._vp_scene is not None,
                    )
                )
                self.assertEqual(win2._colorbar_pos, (u, v))
                self.assertTrue(_process_until(self.app, lambda: win2._vp_scene.colorbar_pos == (u, v)))

                # Loading another structure resets the anchor to the default
                win2.open_path(str(REPO_ROOT / "examples" / "water_box.xyz"))
                self.assertTrue(
                    _process_until(
                        self.app,
                        lambda: (
                            win2._project_path is None
                            and Path(str(win2._last_loaded_structure_path or "")).name == "water_box.xyz"
                            and win2._vp_scene is not None
                        ),
                    )
                )
                self.assertIsNone(win2._colorbar_pos)
                self.assertIsNone(win2._vp_scene.colorbar_pos)
                self.assertIsNone(win2._colorbar_pos_list())
            finally:
                self._close(win2)

    def test_render_colorbar_overlay_places_card_at_colorbar_pos(self) -> None:
        from PIL import Image
        from atmos_studio.viewport3d import render_colorbar_overlay

        def alpha_bbox(colorbar_pos):
            img = Image.new("RGBA", (600, 400), (0, 0, 0, 0))
            render_colorbar_overlay(img, "viridis", 0.0, 10.0, title="z_rel", dark_backdrop=True, colorbar_pos=colorbar_pos)
            bbox = img.getchannel("A").getbbox()
            self.assertIsNotNone(bbox)
            return bbox

        default = alpha_bbox(None)
        self.assertGreater(default[0], 300)  # right-middle anchor

        left = alpha_bbox((0.08, 0.12))
        self.assertLess(left[2], 300)  # whole card in the left half
        self.assertAlmostEqual(left[0], 0.08 * 600, delta=3)
        self.assertAlmostEqual(left[1], 0.12 * 400, delta=3)

        # Out-of-range anchors are clamped so the card stays inside the image
        clamped = alpha_bbox((1.5, 1.5))
        self.assertLessEqual(clamped[2], 600)
        self.assertLessEqual(clamped[3], 400)
        self.assertGreater(clamped[0], 300)

    def test_full_canvas_tab_hides_and_restores_agent_and_tool_rail(self) -> None:
        win = self._window()
        try:
            win.resize(1280, 800)
            self._load(win)
            win.toggle_agent_panel(True)
            self.app.processEvents()
            self.assertTrue(win.is_agent_panel_open())
            # Narrow swap keeps the ToolRail visible while the Agent panel is open
            self.assertFalse(win.tool_rail.isHidden())

            # Tab (toggle_full_canvas) hides both Agent and Inspector, then restores cleanly
            win.toggle_full_canvas(animate=False)
            self.app.processEvents()
            self.assertFalse(win.is_agent_panel_open())
            self.assertFalse(win._inspector_open)
            self.assertTrue(win.tool_rail.isHidden())

            win.toggle_full_canvas(animate=False)
            self.app.processEvents()
            self.assertTrue(win.is_agent_panel_open())
            self.assertFalse(win.tool_rail.isHidden())
        finally:
            self._close(win)

    def test_bond_rules_legacy_switch_case_normalization_reset_and_cycles_snapshot(self) -> None:
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        win = self._window()
        try:
            self._load(win)
            # Lowercase pair cutoff normalizes to Cu-Cu and upgrades preset to unified
            win.entry_bond_pair_cutoffs.setText("cu-cu: ..2.0")
            win.entry_bond_pair_cutoffs.editingFinished.emit()
            self.assertTrue(
                _process_until(self.app, lambda: win.doc.bond_rules.is_unified and ("Cu", "Cu") in win.doc.bond_rules.pair_cutoffs)
            )
            self.assertEqual(win.combo_bond_rules_preset.currentData(), "unified")
            snap = win._snapshot_structure_cache()
            self.assertIsNotNone(snap)
            self.assertIn("bond_rules", snap)
            self.assertEqual(snap["bond_rules"]["preset"], "unified")

            # Switching preset back to Legacy clears Pairs and restores legacy rules
            idx_legacy = win.combo_bond_rules_preset.findData("legacy_v1")
            win.combo_bond_rules_preset.setCurrentIndex(idx_legacy)
            self.assertTrue(_process_until(self.app, lambda: not win.doc.bond_rules.is_unified))
            self.assertEqual(win.entry_bond_pair_cutoffs.text(), "")
            self.assertNotIn("bond_rules", win._snapshot_structure_cache())

            # Re-enable unified then open a different file: bond rules reset to default
            win.entry_bond_pair_cutoffs.setText("Cu-Cu: ..2.0")
            win.entry_bond_pair_cutoffs.editingFinished.emit()
            self.assertTrue(_process_until(self.app, lambda: win.doc.bond_rules.is_unified))
            win.open_path(str(REPO_ROOT / "examples" / "water_box.xyz"))
            self.assertTrue(
                _process_until(
                    self.app,
                    lambda: (
                        Path(str(win._last_loaded_structure_path or "")).name == "water_box.xyz"
                        and not win.doc.bond_rules.is_unified
                    ),
                )
            )
            self.assertEqual(win.entry_bond_pair_cutoffs.text(), "")

            # Colorbar click (<4px drag) does not mutate colorbar_pos, and leaveEvent clears hover
            win.combo_color_by.setCurrentIndex(win.combo_color_by.findData("z"))
            self.app.processEvents()
            vp = win.viewport
            vp.resize(640, 480)
            vp._draw_colorbar_overlay_qt_stub = None
            from PySide6.QtCore import QRectF
            vp._colorbar_hit_rect = QRectF(500.0, 180.0, 80.0, 120.0)
            vp._colorbar_hover = True
            p0 = QPointF(540.0, 220.0)
            p1 = QPointF(541.5, 221.0)  # < 4px threshold
            vp.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, p0, p0, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
            vp.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, p1, p1, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
            vp.mouseReleaseEvent(QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p1, p1, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
            self.assertIsNone(win._vp_scene.colorbar_pos)
            vp._set_colorbar_hover(True)
            self.assertTrue(vp._colorbar_hover)
            from PySide6.QtCore import QEvent
            vp.leaveEvent(QEvent(QEvent.Type.Leave))
            self.assertFalse(vp._colorbar_hover)
        finally:
            self._close(win)

    def test_pipeline_inline_edit_and_move_down(self) -> None:
        win = self._window()
        try:
            self._load(win)
            panel = win.pipeline_panel
            s1 = win.apply_pipeline_action("add_pipeline_step", kind="compute", params={"name": "z1", "expr": "z"})
            s2 = win.apply_pipeline_action("add_pipeline_step", kind="compute", params={"name": "z2", "expr": "z * 2"})
            self.assertTrue(_process_until(self.app, lambda: len(panel.rows) == 2))

            # Move first step down
            panel.rows[s1.id].btn_down.click()
            self.assertTrue(_process_until(self.app, lambda: [s.id for s in win.doc.pipeline] == [s2.id, s1.id]))

            # Inline edit updates the step in place
            panel.rows[s1.id].btn_edit.click()
            self.assertEqual(panel._editing_step_id, s1.id)
            panel.edit_compute_expr.setText("z + 1")
            panel.submit_editor()
            self.assertTrue(
                _process_until(self.app, lambda: win.doc.find_pipeline_step(s1.id).params["expr"] == "z + 1")
            )
            self.assertEqual(len(win.doc.pipeline), 2)
        finally:
            self._close(win)


if __name__ == "__main__":
    unittest.main()
