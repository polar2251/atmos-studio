"""Tests for Layer Tabs (`View | Layer 1..4 | +`), Scrollable Tool Catalog, and Unified Non-Destructive Layer Stack."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from atmos_studio.core.document import Document
from atmos_studio.core.edit_journal import EditOp, export_journal_as_ase_script

REPO_ROOT = Path(__file__).resolve().parents[1]
CU_BULK = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"


def _sample_structure() -> dict:
    return {
        "symbols": ["Cu", "Cu"],
        "positions": [[0.0, 0.0, 0.0], [1.8, 1.8, 1.8]],
        "cell": [[3.6, 0.0, 0.0], [0.0, 3.6, 0.0], [0.0, 0.0, 3.6]],
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
    }


def _process_until(app: QApplication, predicate, timeout_s: float = 6.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


class TestNonDestructiveEditLayersCore(unittest.TestCase):
    def test_toggle_conflict_recovery_remove_flatten_and_serialization(self) -> None:
        doc = Document()
        doc.set_base_unit_structure(_sample_structure())

        # Layer 1: add O atom (allocates uid 2)
        res1 = doc.apply_edit("add_atom", {"element": "O", "position": [0.5, 0.5, 2.5]})
        uid_o = int(res1.op.params["uid"])
        # Layer 2: translate the newly added O atom by +0.5 Å in z
        res2 = doc.apply_edit("translate_atoms", {"uids": [uid_o], "delta": [0.0, 0.0, 0.5]})
        # Layer 3: fix original Cu atom uid 0
        res3 = doc.apply_edit("set_fixed_atoms", {"uids": [0], "mode": "set", "fixed": [True, True, True]})

        self.assertEqual(len(doc.unit_structure["symbols"]), 3)
        self.assertAlmostEqual(doc.unit_structure["positions"][2][2], 3.0, places=6)
        self.assertNotIn("enabled", res1.op.to_dict())

        # Strict boolean validation on EditOp.from_dict (SF7)
        with self.assertRaises(ValueError):
            EditOp.from_dict({"id": "op_x", "kind": "add_atom", "params": {"element": "H", "position": [0, 0, 0]}, "enabled": "false"})

        # Toggle Layer 1 OFF: Layer 2 references uid_o -> caught gracefully with diagnostic error, Layer 3 still applies!
        doc.toggle_edit_layer(res1.op.id, False)
        self.assertEqual(len(doc.unit_structure["symbols"]), 2)
        self.assertEqual(doc.edit_diagnostics[res1.op.id], "disabled")
        self.assertTrue(doc.edit_diagnostics[res2.op.id].startswith("error:"))
        self.assertEqual(doc.edit_diagnostics[res3.op.id], "ok")
        self.assertEqual(doc.edit_journal[0].to_dict().get("enabled"), False)
        self.assertEqual(doc.unit_structure["fixed_axes"][0], [True, True, True])

        # M1: Reopening a saved journal that has a disabled layer + downstream error layer succeeds with diagnostics
        saved_dicts = [op.to_dict() for op in doc.edit_journal]
        doc2 = Document()
        doc2.set_base_unit_structure(_sample_structure(), edit_journal=saved_dicts)
        self.assertEqual(len(doc2.unit_structure["symbols"]), 2)
        self.assertTrue(doc2.edit_diagnostics[res2.op.id].startswith("error:"))

        # M4 (UID reservation): adding a new atom while Layer 1 is disabled does NOT reuse uid_o
        res4 = doc.apply_edit("add_atom", {"element": "N", "position": [1.0, 1.0, 2.5]})
        self.assertGreater(int(res4.op.params["uid"]), uid_o)

        # SF6: ASE script export skips both disabled AND error layers
        script = export_journal_as_ase_script(doc.edit_journal, diagnostics=doc.edit_diagnostics)
        self.assertNotIn(res1.op.id, script)
        self.assertNotIn(res2.op.id, script)
        self.assertIn("set_fixed_atoms", script)

        # Re-enabling Layer 1 clears Layer 2's conflict error and keeps res4 intact without collision
        doc.toggle_edit_layer(res1.op.id, True)
        self.assertEqual(doc.edit_diagnostics[res1.op.id], "ok")
        self.assertEqual(doc.edit_diagnostics[res2.op.id], "ok")
        self.assertEqual(doc.edit_diagnostics[res4.op.id], "ok")
        self.assertEqual(len(doc.unit_structure["symbols"]), 4)

        # Remove Layer 2 and Layer 4 cleanly while keeping Layer 1 and Layer 3
        doc.remove_edit_layer(res4.op.id)
        doc.remove_edit_layer(res2.op.id)
        self.assertEqual([op.id for op in doc.edit_journal], [res1.op.id, res3.op.id])
        self.assertAlmostEqual(doc.unit_structure["positions"][2][2], 2.5, places=6)

        # Core flatten bakes active composite structure into base_unit_structure and clears stack & orphans
        n_merged = doc.flatten_edit_layers()
        self.assertEqual(n_merged, 2)
        self.assertEqual(doc.edit_journal, [])
        self.assertEqual(len(doc.base_unit_structure["symbols"]), 3)
        self.assertEqual(len(doc.unit_structure["symbols"]), 3)
        self.assertTrue(doc.dirty)

    def test_upstream_toggle_before_supercell_flags_stale_lineage(self) -> None:
        # M4: delete uid 1 -> supercell 2x1x1 (creates copy uid 2) -> delete uid 2
        doc = Document()
        doc.set_base_unit_structure(_sample_structure())
        r_del1 = doc.apply_edit("delete_atoms", {"uids": [1]})
        r_sc = doc.apply_edit("make_supercell", {"reps": [2, 1, 1]})
        copy_uid = int(r_sc.op.params["first_uid"])
        r_del_copy = doc.apply_edit("delete_atoms", {"uids": [copy_uid]})
        self.assertEqual(len(doc.unit_structure["symbols"]), 1)

        # Toggle r_del1 OFF: atom count entering supercell changed -> copy_uid shifted -> r_del_copy flagged stale lineage!
        doc.toggle_edit_layer(r_del1.op.id, False)
        self.assertTrue(doc.edit_diagnostics[r_del_copy.op.id].startswith("error: stale lineage"))
        # Supercell itself still applied (4 atoms), and r_del_copy did NOT silently delete the wrong atom
        self.assertEqual(len(doc.unit_structure["symbols"]), 4)

        # M1 (Claude review): removing an upstream delete before supercell ALSO triggers stale lineage via parent_uids_hash
        doc_rm = Document()
        doc_rm.set_base_unit_structure(_sample_structure())
        d0 = doc_rm.apply_edit("delete_atoms", {"uids": [0]})
        sc = doc_rm.apply_edit("make_supercell", {"reps": [2, 1, 1]})
        copy_u = int(sc.op.params["first_uid"])
        tr = doc_rm.apply_edit("translate_atoms", {"uids": [copy_u], "delta": [0.0, 0.0, 0.4]})
        self.assertEqual(doc_rm.edit_diagnostics[tr.op.id], "ok")
        doc_rm.remove_edit_layer(d0.op.id)
        self.assertTrue(doc_rm.edit_diagnostics[tr.op.id].startswith("error: stale lineage"))

        # M1 false-alarm check: muting an upstream delete BEFORE creating supercell must NOT flag valid copy edit
        doc_fa = Document()
        doc_fa.set_base_unit_structure(_sample_structure())
        doc_fa.apply_edit("delete_atoms", {"uids": [0]}, layer="layer_1")
        doc_fa.set_layer_enabled("layer_1", False)
        sc2 = doc_fa.apply_edit("make_supercell", {"reps": [2, 1, 1]}, layer="layer_2")
        copy_u2 = int(sc2.op.params["first_uid"])
        tr2 = doc_fa.apply_edit("translate_atoms", {"uids": [copy_u2], "delta": [0.0, 0.0, 0.2]}, layer="layer_2")
        doc_fa.set_edit_journal(doc_fa.edit_journal, strict=False)
        self.assertEqual(doc_fa.edit_diagnostics[tr2.op.id], "ok")

    def test_supercell_uid_reservation_muted_merge_and_dirty_flag(self) -> None:
        # M2 (Claude review): muted layer with BOTH add_atom (uid 2) + 2x1x1 supercell (uids 3..5) must reserve up to 6
        doc = Document()
        doc.set_base_unit_structure(_sample_structure())  # 2 atoms (uids 0, 1)
        r_add1 = doc.apply_edit("add_atom", {"element": "C", "position": [0.2, 0.2, 1.5]}, layer="layer_1")  # uid 2
        self.assertEqual(int(r_add1.op.params["uid"]), 2)
        r_sc = doc.apply_edit("make_supercell", {"reps": [2, 1, 1]}, layer="layer_1")  # 3 copies -> uids 3, 4, 5
        self.assertEqual(len(doc.unit_structure["symbols"]), 6)
        self.assertEqual(r_sc.op.params["allocated_uids"], 3)
        doc.mark_saved()
        self.assertFalse(doc.dirty)

        # SF8: Muting layer_1 marks document dirty
        doc.set_layer_enabled("layer_1", False)
        self.assertTrue(doc.dirty)
        self.assertEqual(len(doc.unit_structure["symbols"]), 2)
        with self.assertRaises(ValueError):
            doc.apply_edit("add_atom", {"element": "O", "position": [0.5, 0.5, 2.0]}, layer="layer_1")
        r_add2 = doc.apply_edit("add_atom", {"element": "O", "position": [0.5, 0.5, 2.0]}, layer="layer_2")
        self.assertGreaterEqual(int(r_add2.op.params["uid"]), 6)

        # SF1: Merging muted layer_1 into active layer_2 carries mute as enabled=False (never flips on silently)
        doc.merge_layer_into("layer_1", "layer_2")
        self.assertFalse(doc.edit_journal[0].enabled)
        self.assertFalse(doc.edit_journal[1].enabled)
        self.assertTrue(doc.edit_journal[2].enabled)
        self.assertEqual(len(doc.unit_structure["symbols"]), 3)
        # Re-enabling both carried ops replays cleanly with zero UID collision!
        doc.toggle_edit_layer(r_add1.op.id, True)
        doc.toggle_edit_layer(r_sc.op.id, True)
        self.assertEqual(doc.edit_diagnostics[r_sc.op.id], "ok")
        self.assertEqual(doc.edit_diagnostics[r_add2.op.id], "ok")
        self.assertEqual(len(doc.unit_structure["symbols"]), 7)


class TestLayerWorkspaceAndToolCatalogGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_layer_tabs_tool_catalog_isolation_undo_project_and_overflow(self) -> None:
        from PySide6.QtCore import QSettings
        from unittest import mock

        from atmos_studio.core.project import evaluate_project, load_project
        from atmos_studio.qt_gui import state_history
        from atmos_studio.qt_gui.layer_workspace import (
            LAYER_WORKSPACE_SETTINGS_KEY,
            MAX_LAYER_TABS,
            TOOL_BY_KEY,
            TOOL_CATALOG,
            TOP_BAR_ADD_LAYER_ID,
            LayerWorkspaceState,
            load_layer_workspace,
            save_layer_workspace,
        )
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        # 0. Pure-state LayerWorkspaceState checks
        ws = LayerWorkspaceState()
        self.assertEqual(len(ws.layers), 1)
        self.assertEqual(ws.layers[0].id, "layer_1")
        self.assertEqual(ws.layers[0].name, "Layer 1")
        self.assertTrue(ws.can_add_layer())
        self.assertEqual(ws.add_layer("Adsorbate", ("mol_solvent_builder", "relax_pes")), 1)
        self.assertTrue(ws.move_tool(1, "relax_pes", -1))
        self.assertEqual(ws.layers[1].tools, ("relax_pes", "mol_solvent_builder"))
        changed, moved_from = ws.add_tool(0, "relax_pes")
        self.assertTrue(changed)
        self.assertEqual(moved_from, 1)
        self.assertEqual(ws.layers[0].tools, ("relax_pes",))
        self.assertEqual(ws.layers[1].tools, ("mol_solvent_builder",))
        # Merge Layer 2 into Layer 1
        self.assertTrue(ws.merge_tools(1, 0))
        self.assertEqual(len(ws.layers), 1)
        self.assertEqual(ws.layers[0].tools, ("relax_pes", "mol_solvent_builder"))
        # SF3: Monotonic layer ids never reuse removed/merged layer ids
        removed_id = ws.layers[0].id
        self.assertEqual(ws.add_layer("Temp"), 1)
        temp_id = ws.layers[1].id
        self.assertIsNotNone(ws.remove_layer(1))
        self.assertEqual(ws.add_layer("Fresh"), 1)
        self.assertNotEqual(ws.layers[1].id, temp_id)
        self.assertNotEqual(ws.layers[1].id, removed_id)
        # Max 4 layers cap
        self.assertEqual(MAX_LAYER_TABS, 4)
        while ws.can_add_layer():
            ws.add_layer()
        self.assertEqual(len(ws.layers), MAX_LAYER_TABS)
        self.assertIsNone(ws.add_layer("Overflow"))

        with tempfile.TemporaryDirectory() as tmp_dir:
            qs_path = str(Path(tmp_dir) / "studio.ini")
            with mock.patch.object(
                state_history,
                "_studio_qsettings",
                lambda: QSettings(qs_path, QSettings.Format.IniFormat),
            ):
                # QSettings persistence round-trip
                qs = state_history._studio_qsettings()
                save_layer_workspace(qs, LayerWorkspaceState())
                self.assertEqual(len(load_layer_workspace(qs).layers), 1)

                win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
                win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
                win._derived_structure_dir = tmp_dir
                try:
                    win.resize(1024, 768)
                    win.show()
                    self.app.processEvents()

                    # 1. Default TopModeBar = [ View | Layer 1 | + ]
                    self.assertEqual([lbl for _i, lbl, _t in win.top_mode_bar._all_items], ["View", "Layer 1", "+"])
                    self.assertIn(TOP_BAR_ADD_LAYER_ID, win.top_mode_bar._action_ids)

                    # 2. Switch to Layer 1 -> shared scrollable catalog lists ALL 12 self-contained tool cards
                    win.switch_tab("layer_1")
                    self.app.processEvents()
                    self.assertEqual(win.active_tab_key(), "layer_1")
                    cat1 = win._layer_catalogs[0]
                    self.assertEqual(len(cat1._item_buttons), len(TOOL_CATALOG))
                    self.assertEqual(len(TOOL_CATALOG), 12)
                    # Live search filters catalog titles cleanly
                    cat1.edit_search.setText("Slab Builder")
                    self.app.processEvents()
                    self.assertFalse(cat1._item_buttons["slab_builder"][1].isHidden())
                    self.assertTrue(cat1._item_buttons["color_vectors"][1].isHidden())
                    cat1.edit_search.clear()
                    self.app.processEvents()

                    # Pick self-contained tools in chosen order -> cards appear in exact order & reorder with ▲/▼
                    cat1._item_buttons["cell_constraints"][1].click()
                    cat1._item_buttons["slab_builder"][1].click()
                    self.app.processEvents()
                    self.assertEqual(win._layer_workspace.layers[0].tools, ("cell_constraints", "slab_builder"))
                    self.assertEqual(win._tool_cards["slab_builder"].btn_up.isEnabled(), True)
                    win._tool_cards["slab_builder"].btn_up.click()
                    self.app.processEvents()
                    self.assertEqual(win._layer_workspace.layers[0].tools, ("slab_builder", "cell_constraints"))

                    # Verify single '&' in CollapsibleSection / clean escaping in LayerToolCard buttons
                    for tk, card in win._tool_cards.items():
                        self.assertNotIn("&&&&", card.btn_toggle.text(), f"Double-escaped && in {tk}")

                    # 3. Load structure -> apply Supercell in Layer 1 -> click '+' to add Layer 2 -> add O atom + Compute in Layer 2
                    win.open_path(str(CU_BULK))
                    self.assertTrue(
                        _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
                    )
                    n0 = len(win.doc.base_unit_structure["symbols"])
                    self.assertGreater(n0, 0)

                    win.switch_tab("layer_1")
                    self.app.processEvents()
                    win._commit_edit("make_supercell", {"reps": [2, 1, 1]})
                    self.assertTrue(_process_until(self.app, lambda: len(win.doc.unit_structure["symbols"]) == 2 * n0))
                    op1 = win.doc.edit_journal[0]
                    self.assertEqual(op1.layer, "layer_1")
                    self.assertNotIn("layer", op1.to_dict())  # backward-compatible omission for layer_1

                    # Click '+' on TopModeBar to add Layer 2
                    win._on_nav_mode_clicked(TOP_BAR_ADD_LAYER_ID)
                    self.app.processEvents()
                    self.assertEqual([lbl for _i, lbl, _t in win.top_mode_bar._all_items], ["View", "Layer 1", "Layer 2", "+"])
                    self.assertEqual(win.active_tab_key(), "layer_2")

                    # In Layer 2, click "+ Compute" in PipelineStackPanel -> opens inline compute editor
                    win.pipeline_panel.btn_add_compute.click()
                    self.app.processEvents()
                    self.assertFalse(win.pipeline_panel.editor.isHidden())
                    self.assertEqual(win.pipeline_panel.editor_kind, "compute")
                    win.pipeline_panel.edit_compute_name.setText("z_rel")
                    win.pipeline_panel.edit_compute_expr.setText("z - min(z)")
                    win.pipeline_panel.btn_editor_apply.click()
                    self.app.processEvents()
                    self.assertEqual(win.doc.pipeline[0].layer, "layer_2")

                    # Also commit an L1 edit in Layer 2 (add O atom)
                    win._commit_edit("add_atom", {"element": "O", "position": [0.5, 0.5, 2.5]})
                    self.assertTrue(_process_until(self.app, lambda: len(win.doc.unit_structure["symbols"]) == 2 * n0 + 1))
                    op2 = win.doc.edit_journal[1]
                    self.assertEqual(op2.layer, "layer_2")
                    self.assertEqual(op2.to_dict().get("layer"), "layer_2")

                    # Scope toggle: default shows "All Layers" (Stage 1 + Stage 2); clicking toggles to "This Layer" only
                    panel = win.pipeline_panel
                    self.assertFalse(panel.btn_scope_all.isHidden())
                    self.assertTrue(panel._show_all_layers)
                    vis_edit_ids = lambda: [
                        panel.edit_rows_layout.itemAt(i).widget().op_id
                        for i in range(panel.edit_rows_layout.count())
                        if panel.edit_rows_layout.itemAt(i).widget() is not None
                    ]
                    self.assertEqual(vis_edit_ids(), [op1.id, op2.id])
                    panel.btn_scope_all.click()
                    self.app.processEvents()
                    self.assertEqual(vis_edit_ids(), [op2.id])
                    panel.btn_scope_all.click()
                    self.app.processEvents()
                    self.assertEqual(vis_edit_ids(), [op1.id, op2.id])

                    # Filtered multi-layer ▲/▼ reorder moves relative to adjacent visible step (not unfiltered index!)
                    panel.btn_scope_all.click()
                    self.app.processEvents()
                    self.assertFalse(panel._show_all_layers)
                    win.apply_pipeline_action("add_pipeline_step", kind="compute", params={"name": "z_l1", "expr": "z"}, layer="layer_1")
                    win.apply_pipeline_action("add_pipeline_step", kind="compute", params={"name": "z_l2b", "expr": "z * 2"}, layer="layer_2")
                    self.app.processEvents()
                    s_l2_first = [s.id for s in win.doc.pipeline if s.layer == "layer_2"][0]
                    s_l2_second = [s.id for s in win.doc.pipeline if s.layer == "layer_2"][1]
                    panel.rows[s_l2_first].btn_down.click()
                    self.app.processEvents()
                    self.assertEqual([s.id for s in win.doc.pipeline if s.layer == "layer_2"], [s_l2_second, s_l2_first])
                    panel.btn_scope_all.click()
                    self.app.processEvents()

                    # Rename Layer 2 with '&' -> checkbox text escapes as '&&' cleanly
                    win.rename_layer_tab(1, "Ads & Gas")
                    self.app.processEvents()
                    self.assertIn("&&", win._layer_headers[1].chk_layer_enabled.text())
                    win.rename_layer_tab(1, "Layer 2")
                    self.app.processEvents()

                    # 4. Mute whole Layer 2 OFF -> O atom & z_rel turn off while Layer 1's 2*n0 supercell remains active!
                    win._layer_headers[1].chk_layer_enabled.setChecked(False)
                    self.assertTrue(_process_until(self.app, lambda: len(win.doc.unit_structure["symbols"]) == 2 * n0))
                    self.assertIn("layer_2", win.doc.disabled_layers)
                    self.assertEqual(win.doc.edit_diagnostics[op2.id], "layer off")
                    self.assertIn("○ Layer 2", [lbl for _i, lbl, _t in win.top_mode_bar._all_items])

                    # Project save + headless evaluate_project + GUI open_project_path preserve muted Layer 2 identically!
                    proj_path = win.save_project_file(Path(tmp_dir) / "layered_test")
                    proj_data = load_project(proj_path)
                    self.assertEqual(proj_data.get("disabled_layers"), ["layer_2"])
                    ev = evaluate_project(proj_path)
                    self.assertEqual(len(ev.structure["symbols"]), 2 * n0)

                    # Ctrl+Z (Undo) after muting Layer 2 restores Layer 2 ON and brings back 2*n0 + 1 atoms!
                    win.undo()
                    self.assertTrue(_process_until(self.app, lambda: len(win.doc.unit_structure["symbols"]) == 2 * n0 + 1))
                    self.assertNotIn("layer_2", win.doc.disabled_layers)
                    self.assertTrue(win._layer_headers[1].chk_layer_enabled.isChecked())

                    # Re-opening saved project in GUI restores muted Layer 2 & 2*n0 atoms cleanly
                    self.assertTrue(win.open_project_path(proj_path))
                    self.assertTrue(
                        _process_until(
                            self.app,
                            lambda: win._project_path == Path(proj_path).resolve()
                            and "layer_2" in win.doc.disabled_layers
                            and len(win.doc.unit_structure["symbols"]) == 2 * n0,
                        )
                    )
                    # Re-enable Layer 2 before merging tests
                    win._layer_headers[1].chk_layer_enabled.setChecked(True)
                    self.assertTrue(_process_until(self.app, lambda: len(win.doc.unit_structure["symbols"]) == 2 * n0 + 1))

                    # M4 (Claude review): cleave_to_new_tab from Layer 2 while Layer 1 is muted succeeds & tags layer_2
                    win._layer_headers[0].chk_layer_enabled.setChecked(False)
                    self.assertTrue(_process_until(self.app, lambda: "layer_1" in win.doc.disabled_layers))
                    win.switch_tab("layer_2")
                    self.app.processEvents()
                    self.assertTrue(win.cleave_to_new_tab({"hkl": [1, 0, 0], "layers": 2, "vacuum": 6.0}))
                    self.assertEqual(win.doc.edit_journal[-1].layer, "layer_2")
                    self.assertIn("layer_1", win.doc.disabled_layers)
                    self.assertFalse(win._layer_headers[0].chk_layer_enabled.isChecked())
                    win.close_document()
                    self.app.processEvents()
                    win._layer_headers[0].chk_layer_enabled.setChecked(True)
                    self.assertTrue(_process_until(self.app, lambda: "layer_1" not in win.doc.disabled_layers))

                    # M3 (Claude review): project saved with an enabled op in error: state still reopens cleanly in GUI
                    win.apply_pipeline_action("remove_edit_layer", op_id=op1.id)
                    self.app.processEvents()
                    r_a = win._commit_edit("add_atom", {"element": "N", "position": [0.5, 0.5, 3.0]})
                    r_t = win._commit_edit("translate_atoms", {"uids": [int(r_a.op.params["uid"])], "delta": [0.0, 0.0, 0.2]})
                    win.apply_pipeline_action("remove_edit_layer", op_id=r_a.op.id)
                    self.app.processEvents()
                    self.assertTrue(win.doc.edit_diagnostics[r_t.op.id].startswith("error:"))
                    err_proj = win.save_project_file(Path(tmp_dir) / "conflict_reopen")
                    win._project_path = None
                    self.assertTrue(win.open_project_path(err_proj))
                    self.assertTrue(
                        _process_until(
                            self.app,
                            lambda: win._pending_project_restore is None
                            and win._project_path == Path(err_proj).resolve()
                            and any(str(v).startswith("error:") for v in win.doc.edit_diagnostics.values()),
                        )
                    )
                    # Clean up conflict op & restore clean op1 + op2 for merge tests
                    win.open_path(str(CU_BULK))
                    self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and not win.doc.edit_journal))
                    win.switch_tab("layer_1")
                    win._commit_edit("make_supercell", {"reps": [2, 1, 1]})
                    win.switch_tab("layer_2")
                    win._commit_edit("add_atom", {"element": "O", "position": [0.5, 0.5, 2.5]})
                    self.assertTrue(_process_until(self.app, lambda: len(win.doc.unit_structure["symbols"]) == 2 * n0 + 1))

                    # 5. Merge Layer 2 into Layer 1 -> combines edits, pipeline steps & tools cleanly
                    win._layer_catalogs[1]._item_buttons["mol_solvent_builder"][1].click()
                    self.app.processEvents()
                    self.assertTrue(win.merge_layer_tabs(1, 0))
                    self.app.processEvents()
                    self.assertEqual(len(win._layer_workspace.layers), 1)
                    self.assertIn("mol_solvent_builder", win._layer_workspace.layers[0].tools)
                    self.assertTrue(all(op.layer == "layer_1" for op in win.doc.edit_journal))
                    self.assertTrue(all(st.layer == "layer_1" for st in win.doc.pipeline))

                    # 6. Merge -> Tab bakes 2*n0 + 1 atoms into a clean derived tab losslessly
                    tabs_before = len(getattr(win, "_doc_sessions", []))
                    win._layer_headers[0].btn_merge_tab.click()
                    self.assertTrue(
                        _process_until(
                            self.app,
                            lambda: len(getattr(win, "_doc_sessions", [])) == tabs_before + 1
                            and win.doc.base_unit_structure is not None
                            and len(win.doc.base_unit_structure["symbols"]) == 2 * n0 + 1,
                        )
                    )
                    self.assertEqual(len(win.doc.edit_journal), 0)
                    win.switch_document(0)
                    self.app.processEvents()
                    self.assertEqual(len(win.doc.edit_journal), 2)
                    self.assertEqual(len(win.doc.base_unit_structure["symbols"]), n0)

                    # 7. Zero horizontal overflow at 1024x768 across View and 4 long-named Layers with all tool cards
                    while win._layer_workspace.can_add_layer():
                        n_i = len(win._layer_workspace.layers) + 1
                        win.add_layer_tab(f"Long Layer Name {n_i}", switch=False)
                    non_pipe_tools = [s.key for s in TOOL_CATALOG if getattr(s, "pipeline_kind", None) is None]
                    for idx_t, tk in enumerate(non_pipe_tools):
                        win.add_layer_tool(idx_t % MAX_LAYER_TABS, tk, expand=False)
                    win._layer_add_btns[0].setChecked(True)
                    for tab_idx, scroll in ((0, win.view_scroll), *((i + 1, win.layer_scrolls[i]) for i in range(MAX_LAYER_TABS))):
                        win.tabs.setCurrentIndex(tab_idx)
                        self.app.processEvents()
                        self.app.processEvents()
                        vp_w = scroll.viewport().width()
                        min_w = scroll.widget().minimumSizeHint().width() if scroll.widget() is not None else 0
                        self.assertLessEqual(min_w, vp_w, f"Horizontal overflow on tab {tab_idx}: min_w={min_w} > vp_w={vp_w}")
                        self.assertEqual(scroll.horizontalScrollBar().maximum(), 0, f"Horizontal scrollbar appeared on tab {tab_idx}")
                finally:
                    win.close()
                    self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
