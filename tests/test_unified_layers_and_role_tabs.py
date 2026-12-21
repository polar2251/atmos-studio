"""Tests for PR D: Unified L1+L2 Non-Destructive Layer Stack, 4 Fixed Role Tabs, OVITO Sections, and Quick Filter."""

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


class TestRoleTabsOvitoAndUnifiedLayerStackGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_role_tabs_ovito_sections_filter_and_unified_layer_stack(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory() as tmp_dir:
            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
            win._derived_structure_dir = tmp_dir
            try:
                win.resize(1024, 768)
                win.show()
                self.app.processEvents()

                # 1. Fixed 4 role tabs: Scene | Pipeline | Build | Analyze
                self.assertEqual(win.tabs.count(), 4)
                self.assertEqual([win.tabs.tabText(i) for i in range(4)], ["Scene", "Pipeline", "Build", "Analyze"])
                self.assertEqual([lbl for _i, lbl, _t in win.top_mode_bar._all_items], ["Scene", "Pipeline", "Build", "Analyze"])

                # SF8: reveal("analyze") and switch_tab("analyze") both open Analyze tab (3)
                win.reveal("analyze")
                self.assertEqual(win.tabs.currentIndex(), 3)
                win.switch_tab("pipeline")
                self.assertEqual(win.tabs.currentIndex(), 1)

                # 2. OVITO fine-grained sections in Build tab + SF1 single '&' (never doubled '&&&&')
                win.switch_tab("build")
                self.app.processEvents()
                for sec in (
                    win.mol_builder_panel.sec_mol_fragments,
                    win.mol_builder_panel.sec_mol_pack,
                    win.mol_builder_panel.sec_mol_cap_smiles,
                    win.mol_builder_panel.sec_mol_relax,
                    win.mol_builder_panel.sec_mol_scan,
                    win.build_operations_panel.sec_slab_builder,
                    win.build_operations_panel.sec_supercell_ops,
                    win.build_operations_panel.sec_cell_transform,
                    win.build_operations_panel.sec_constraints,
                ):
                    self.assertTrue(win.build_scroll.isAncestorOf(sec))
                    self.assertNotIn("&&", sec._title, f"Double ampersand in CollapsibleSection title: {sec._title!r}")
                    self.assertNotIn("&&&&", sec.header_btn.text())

                # 3. Inspector Quick Filter jumps across role tabs cleanly & restores visibilities on clear
                win.switch_tab("scene")
                win.entry_inspector_filter.setText("Slab Builder")
                self.app.processEvents()
                self.assertFalse(win.btn_inspector_filter_jump.isHidden())
                self.assertIn("Build", win.btn_inspector_filter_jump.text())
                win.btn_inspector_filter_jump.click()
                self.app.processEvents()
                self.assertEqual(win.tabs.currentIndex(), 2)
                self.assertTrue(win.build_operations_panel.sec_slab_builder.is_expanded())
                win.entry_inspector_filter.clear()
                self.app.processEvents()
                self.assertTrue(win.mol_builder_panel.sec_mol_fragments.isVisible())

                # 4. Load structure -> apply L1 edit + L2 compute -> verify Unified Layer Stack in Pipeline tab
                win.open_path(str(CU_BULK))
                self.assertTrue(
                    _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
                )
                win.switch_tab("pipeline")
                self.app.processEvents()

                n0 = len(win.doc.base_unit_structure["symbols"])
                self.assertGreater(n0, 0)

                win._commit_edit("make_supercell", {"reps": [2, 1, 1]})
                self.assertTrue(_process_until(self.app, lambda: len(win.doc.unit_structure["symbols"]) == 2 * n0))
                win.apply_pipeline_action("add_pipeline_step", kind="compute", params={"name": "z_rel", "expr": "z - min(z)"})
                self.app.processEvents()

                panel = win.pipeline_panel
                self.assertEqual(len(panel.edit_rows), 1)
                self.assertEqual(len(panel.rows), 1)
                self.assertFalse(panel.btn_flatten_layers.isHidden())
                op_id = win.doc.edit_journal[0].id

                # Toggle L1 Supercell layer OFF via checkbox -> atom count returns to n0 while layer stays in stack!
                panel.edit_rows[op_id].chk_enabled.setChecked(False)
                self.assertTrue(_process_until(self.app, lambda: len(win.doc.unit_structure["symbols"]) == n0))
                self.assertEqual(len(panel.edit_rows), 1)
                self.assertEqual(panel.edit_rows[op_id].severity, "off")
                # SF6: ASE export action disabled when all layers are disabled
                self.assertFalse(win._act_export_edit_script.isEnabled())

                # Toggle L1 Supercell layer back ON -> 2*n0 atoms restored & script export re-enabled
                panel.edit_rows[op_id].chk_enabled.setChecked(True)
                self.assertTrue(_process_until(self.app, lambda: len(win.doc.unit_structure["symbols"]) == 2 * n0))
                self.assertTrue(win._act_export_edit_script.isEnabled())

                # M2 & M3: Merge -> Tab bakes 2*n0 structure into a clean new derived tab without losing original tab history!
                tabs_before = len(getattr(win, "_doc_sessions", []))
                panel.btn_flatten_layers.click()
                self.assertTrue(
                    _process_until(
                        self.app,
                        lambda: len(getattr(win, "_doc_sessions", [])) == tabs_before + 1
                        and win.doc.base_unit_structure is not None
                        and len(win.doc.base_unit_structure["symbols"]) == 2 * n0,
                    )
                )
                self.assertEqual(len(win.doc.edit_journal), 0)
                self.assertTrue(Path(win._last_loaded_structure_path).is_file())
                # Original tab still preserves its base structure and edit layer stack losslessly
                win.switch_document(0)
                self.app.processEvents()
                self.assertEqual(len(win.doc.edit_journal), 1)
                self.assertEqual(len(win.doc.base_unit_structure["symbols"]), n0)

                # 5. Zero horizontal overflow at 1024x768 across all 4 role tabs
                for idx, scroll in enumerate(win.role_scrolls):
                    win.tabs.setCurrentIndex(idx)
                    self.app.processEvents()
                    self.app.processEvents()
                    vp_w = scroll.viewport().width()
                    min_w = scroll.widget().minimumSizeHint().width() if scroll.widget() is not None else 0
                    self.assertLessEqual(min_w, vp_w, f"Horizontal overflow on role tab {idx}: min_w={min_w} > vp_w={vp_w}")
                    self.assertEqual(scroll.horizontalScrollBar().maximum(), 0, f"Horizontal scrollbar appeared on role tab {idx}")
            finally:
                win.close()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
