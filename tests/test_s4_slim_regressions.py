"""Regression tests for S4 slim-GUI fixes (#1-#6 from Tier 2 review)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parent.parent


def _wait_until(app, predicate, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestS4SlimRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _make_window(self):
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow()
        win.resize(1100, 720)
        win.confirm_unsaved_edits = False
        return win

    def test_lattice_planes_render_from_style_and_replicated_trajectory(self) -> None:
        """#1: lattice planes import from viewport3d and use unit cell on replicated trajectories."""
        win = self._make_window()
        try:
            with tempfile.TemporaryDirectory(prefix="atmos_s4_planes_") as td:
                td_p = Path(td)
                struct_p = td_p / "cu_traj.json"
                cu_frame = {
                    "symbols": ["Cu", "Cu", "Cu", "Cu"],
                    "positions": [
                        [0.0, 0.0, 0.0],
                        [0.0, 1.8075, 1.8075],
                        [1.8075, 0.0, 1.8075],
                        [1.8075, 1.8075, 0.0],
                    ],
                    "cell": [[3.615, 0.0, 0.0], [0.0, 3.615, 0.0], [0.0, 0.0, 3.615]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                }
                style_p = td_p / "cu_traj.style.json"
                style_p.write_text(
                    json.dumps(
                        {
                            "schema_version": "1.0",
                            "lattice_planes": [{"hkl": [1, 1, 1], "offset": 1.0, "color": "#2B8C9E", "alpha": 0.4}],
                        }
                    ),
                    encoding="utf-8",
                )
                struct_p.write_text(json.dumps(cu_frame), encoding="utf-8")
                win.open_path(str(struct_p))
                self.assertTrue(_wait_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
                self.assertEqual(len(win._lattice_planes), 1)
                meshes = win._lattice_plane_meshes_for_display()
                self.assertIsNotNone(meshes)
                self.assertEqual(len(meshes), 1)
                self.assertGreaterEqual(len(meshes[0]["vertices"]), 3)

                # Simulate replicated multi-frame trajectory where doc.unit_structure is None
                # while _unit_trajectory_frames holds the unit cell.
                win.doc.set_base_unit_structure(None)
                win._unit_trajectory_frames = [cu_frame, cu_frame]
                win._trajectory_index = 1
                win._structure_cache = {
                    **cu_frame,
                    "cell": [[7.23, 0.0, 0.0], [0.0, 7.23, 0.0], [0.0, 0.0, 7.23]],
                }
                win.spin_rep_x.setValue(2.0)
                win.spin_rep_y.setValue(2.0)
                win.spin_rep_z.setValue(2.0)
                traj_meshes = win._lattice_plane_meshes_for_display()
                self.assertIsNotNone(traj_meshes)
                self.assertEqual(len(traj_meshes), 1)
                self.assertGreaterEqual(len(traj_meshes[0]["vertices"]), 3)
                # Must use the 3.615 Å unit cell (d_111 = 3.615/sqrt(3) ≈ 2.087 Å), NOT the 7.23 Å replicated cell (4.174 Å)
                self.assertAlmostEqual(float(traj_meshes[0]["d_spacing"]), 3.615 / (3.0 ** 0.5), places=3)
        finally:
            win.close()
            self.app.processEvents()

    def test_frames_drawer_populated_synced_exported_and_cleared_on_welcome(self) -> None:
        """#2: Frames table populates on NEB load, syncs with slider, exports 5 rows, clears on close."""
        win = self._make_window()
        try:
            neb_path = REPO_ROOT / "examples" / "05_neb_diffusion_5frames.xyz"
            self.assertTrue(neb_path.is_file())
            win.open_path(str(neb_path))
            self.assertTrue(
                _wait_until(
                    self.app,
                    lambda: win._structure_cache is not None and len(win._trajectory_frames) == 5,
                )
            )
            self.assertEqual(win.data_drawer.frames_model.rowCount(), 5)
            self.assertEqual(win.data_drawer.frames_view.selected_rows(), [0])

            win.slider_frame.setValue(3)
            self.app.processEvents()
            self.assertEqual(win.data_drawer.frames_view.selected_rows(), [3])

            with tempfile.TemporaryDirectory(prefix="atmos_s4_frames_") as td:
                csv_out = Path(td) / "frames.csv"
                with mock.patch("atmos_studio.qt_gui.window.QFileDialog.getSaveFileName", return_value=(str(csv_out), "")):
                    win._export_drawer_csv("frames")
                lines = [ln for ln in csv_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(lines), 6)  # 1 header + 5 frame rows

            # Ctrl+C on Frames table copies selected frame TSV (never empties clipboard)
            copied = win.data_drawer.frames_view.copy_tsv_to_clipboard()
            self.assertEqual(copied, 1)
            self.assertIn("Frame\tAtoms", win.data_drawer.frames_view.tsv_text())

            win.close_document()
            self.app.processEvents()
            self.assertEqual(win.data_drawer.frames_model.rowCount(), 0)
        finally:
            win.close()
            self.app.processEvents()

    def test_probes_table_value_column_is_read_only(self) -> None:
        """#3: ProbesTableModel must not advertise or accept edits on Value column."""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QAbstractItemView

        from atmos_studio.core.document import Document
        from atmos_studio.qt_gui.data_drawer import DataDrawer

        doc = Document()
        doc.set_structure(
            {
                "symbols": ["Pt", "C"],
                "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.85]],
                "has_cell": False,
            }
        )
        doc.add_probe(indices=[0, 1])
        drawer = DataDrawer(doc)
        try:
            self.assertFalse(drawer.probes_model.value_editable(0))
            val_idx = drawer.probes_model.index(0, 3)
            self.assertFalse(bool(drawer.probes_model.flags(val_idx) & Qt.ItemFlag.ItemIsEditable))
            self.assertEqual(drawer.probes_view.editTriggers(), QAbstractItemView.EditTrigger.NoEditTriggers)
        finally:
            drawer.close()

    def test_legacy_project_muted_layer1_auto_switches_and_preserves_site_labels(self) -> None:
        """#4 & #6: muted layer_1 project selects enabled active_layer; uid-keyed site_label_overrides survive gaps, supercell & reset."""
        from atmos_studio.convert import structure_uids
        from atmos_studio.core.project import build_project_dict, read_unit_frames, save_project

        win = self._make_window()
        try:
            with tempfile.TemporaryDirectory(prefix="atmos_s4_proj_") as td:
                td_p = Path(td)
                struct_p = td_p / "cu4.json"
                struct_p.write_text(
                    json.dumps(
                        {
                            "symbols": ["Cu", "Cu", "Cu", "Cu"],
                            "positions": [
                                [0.0, 0.0, 0.0],
                                [0.0, 1.8, 1.8],
                                [1.8, 0.0, 1.8],
                                [1.8, 1.8, 0.0],
                            ],
                            "cell": [[3.6, 0.0, 0.0], [0.0, 3.6, 0.0], [0.0, 0.0, 3.6]],
                            "pbc": [True, True, True],
                            "has_cell": True,
                        }
                    ),
                    encoding="utf-8",
                )
                proj_p = td_p / "legacy_muted.atmos.json"
                unit = read_unit_frames(struct_p)[0]
                proj_dict = build_project_dict(
                    project_path=proj_p,
                    source_path=struct_p,
                    unit_structure=unit,
                    replicate=(2.0, 1.0, 1.0),
                    edit_journal=[{"id": "op1", "layer": "layer_2", "kind": "delete_atoms", "params": {"uids": [1]}}],
                    disabled_layers=["layer_1"],
                    presentation={
                        "editor": {
                            "site_label_overrides": {"0": "Cu_4a", "2": "Cu_4b", "3": "Cu_4c"},
                        }
                    },
                )
                save_project(proj_p, proj_dict)
                with mock.patch("atmos_studio.qt_gui.window.QMessageBox.critical") as mock_crit:
                    self.assertTrue(win.open_project_path(proj_p))
                    mock_crit.assert_not_called()
                self.assertTrue(
                    _wait_until(
                        self.app,
                        lambda: win._structure_cache is not None and win._pending_project_restore is None,
                    )
                )
                # #4: active_layer must NOT remain in disabled_layers, so edits are not deadlocked
                self.assertNotIn(win.doc.active_layer, win.doc.disabled_layers)
                self.assertEqual(win._edit_block_reason(), "")
                # #6: uid-keyed site_label_overrides map onto EVERY periodic copy of uids 0, 2, 3 (gap at deleted uid 1)
                self.assertEqual(win._site_label_overrides, {0: "Cu_4a", 2: "Cu_4b", 3: "Cu_4c"})
                uids = [int(u) for u in structure_uids(win._structure_cache)]
                labels = list(win._structure_cache.get("site_labels") or [])
                self.assertEqual(len(uids), 6)  # 3 surviving unit atoms × 2x1x1 supercell
                self.assertEqual(len(labels), 6)
                expected_by_uid = {0: "Cu_4a", 2: "Cu_4b", 3: "Cu_4c"}
                for u, lbl in zip(uids, labels):
                    self.assertEqual(lbl, expected_by_uid[u])
                saved_p = td_p / "resaved.atmos.json"
                win.save_project_file(saved_p)
                saved_data = json.loads(saved_p.read_text(encoding="utf-8"))
                self.assertEqual(
                    saved_data["presentation"]["editor"]["site_label_overrides"],
                    {"0": "Cu_4a", "2": "Cu_4b", "3": "Cu_4c"},
                )
                # Reset Scene clears site_label_overrides and strips overlaid site_labels from cache
                win._site_label_overrides = {}
                win._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
                self.assertNotIn("site_labels", win._structure_cache)
        finally:
            win.close()
            self.app.processEvents()

    def test_sample_preset_survives_undo_and_schedules_preview(self) -> None:
        """#5: sample preset normalizes atom_style, records post-preset undo baseline, and triggers preview."""
        win = self._make_window()
        try:
            win.chk_auto_preview.blockSignals(True)
            win.chk_auto_preview.setChecked(True)
            win.chk_auto_preview.blockSignals(False)
            preview_calls: list[int] = []
            with mock.patch.object(win, "_request_blender_preview", side_effect=lambda *a, **k: preview_calls.append(1)):
                self.assertTrue(win.load_builtin_sample("co_pt111_chgdiff", apply_preset=True))
                self.assertTrue(
                    _wait_until(
                        self.app,
                        lambda: (
                            win._structure_cache is not None
                            and win._pending_dev_preset_actions is None
                            and bool(win._custom_atom_styles)
                        ),
                    )
                )
            # C and O should be normalized to canonical "ball_stick"
            syms = win._structure_cache["symbols"]
            co_idxs = [i for i, s in enumerate(syms) if s in ("C", "O")]
            self.assertTrue(co_idxs)
            for idx in co_idxs:
                self.assertEqual(win._custom_atom_styles.get(idx), "ball_stick")
            self.assertTrue(win.chk_show_legend.isChecked())
            self.assertEqual(len(preview_calls), 1)
            # 1 user edit followed by Undo must return to the post-preset state (NOT pre-preset)
            self.assertEqual(len(win._history), 1)
            win.chk_show_legend.setChecked(False)
            self.app.processEvents()
            win.undo()
            self.app.processEvents()
            self.assertTrue(win.chk_show_legend.isChecked())
            for idx in co_idxs:
                self.assertEqual(win._custom_atom_styles.get(idx), "ball_stick")
        finally:
            win.close()
            self.app.processEvents()

    def test_ch3oh_sample_preset_preserves_spotlight_alphas_after_rebuild(self) -> None:
        """R2 #5 / R3 #1: ch3oh_cu111 spotlight fades non-focal atoms after viewport rebuild."""
        win = self._make_window()
        try:
            self.assertTrue(win.load_builtin_sample("ch3oh_cu111", apply_preset=True))
            self.assertTrue(
                _wait_until(
                    self.app,
                    lambda: (
                        win._structure_cache is not None
                        and win._pending_dev_preset_actions is None
                        and bool(win._selected_atoms)
                    ),
                )
            )
            alphas = win._structure_cache.get("alphas") or []
            self.assertTrue(alphas, "Expected spotlight alphas to be populated on _structure_cache")
            self.assertLess(min(float(a) for a in alphas), 0.5)
        finally:
            win.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
