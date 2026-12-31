"""Phase 4 (S6) architecture regression tests: SceneState, 5 composed controllers, viewport3d split & hygiene."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

from atmos_studio.cli import _standalone_add_data_entries, package_dir, package_root
from atmos_studio.core import camera as cam_mod
from atmos_studio.render import fast_pillow as fp_mod
from atmos_studio.viewport3d import ViewportScene, preset_to_quat, quat_to_axes

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    import PySide6  # noqa: F401

    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False


class TestPhase4ViewportSplitAndLazyImports(unittest.TestCase):
    def test_camera_and_fast_pillow_exports_and_lru_cache(self) -> None:
        self.assertIs(preset_to_quat, cam_mod.preset_to_quat)
        self.assertIs(quat_to_axes, cam_mod.quat_to_axes)
        self.assertTrue(hasattr(fp_mod._load_overlay_font, "cache_info"))
        self.assertTrue(hasattr(fp_mod, "render_viewport_scene_image"))

        # core/camera.py and render/fast_pillow.py must be bundled for frozen Blender workers
        entries = _standalone_add_data_entries(package_dir(), package_root(), sep=os.pathsep)
        self.assertTrue(any("camera.py" in e and e.endswith(f"{os.pathsep}atmos_studio/core") for e in entries))
        self.assertTrue(any("fast_pillow.py" in e and e.endswith(f"{os.pathsep}atmos_studio/render") for e in entries))
        self.assertTrue(any("__init__.py" in e and e.endswith(f"{os.pathsep}atmos_studio/render") for e in entries))

    def test_render_fast_pillow_import_is_ase_and_qt_free(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from atmos_studio.render import fast_pillow; "
                "from atmos_studio.core import camera; "
                "assert 'ase' not in sys.modules and 'PySide6' not in sys.modules",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_viewport_scene_version_counters_remain_monotonic(self) -> None:
        sc = ViewportScene.from_neutral_dict(
            {"symbols": ["Cu", "O"], "positions": [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]], "has_cell": False},
            style={"schema_version": "1.0"},
        )
        r_ver0 = sc._radii_ver
        c_ver0 = sc._colors_ver
        sc.radii = np.asarray([1.1, 0.7], dtype=np.float64)
        self.assertGreater(sc._radii_ver, r_ver0)
        sc.colors = ["#336699", "#CC3344"]
        self.assertGreater(sc._colors_ver, c_ver0)

    def test_composer_skips_corrupt_files_and_kdtree_handles_nan_at_large_n(self) -> None:
        import tempfile
        from atmos_studio.core.composer import collect_panel_candidates
        from atmos_studio.core.semantic_query import query_atoms

        with tempfile.TemporaryDirectory(prefix="atmos_s6_corrupt_") as td:
            td_p = Path(td)
            (td_p / "bad_vasp.vasp").write_text("broken\nnot_a_float\n", encoding="utf-8")
            (td_p / "bad_traj.traj").write_text("not a valid ase trajectory binary", encoding="utf-8")
            (td_p / "good.xyz").write_text(
                "2\ncomment\nO 0.0 0.0 0.0\nH 0.0 0.0 0.96\n",
                encoding="utf-8",
            )
            res = collect_panel_candidates(td_p)
            self.assertEqual(len(res["accepted"]), 1)
            skipped_labels = {s.get("label") for s in res["skipped"]}
            self.assertIn("bad_vasp", skipped_labels)
            self.assertIn("bad_traj", skipped_labels)

        # N >= 200 with a NaN coordinate must fall back cleanly instead of raising in cKDTree
        n = 205
        pos = [[float(i % 10) * 3.0, float((i // 10) % 10) * 3.0, float(i // 100) * 3.0] for i in range(n)]
        pos[0] = [float("nan"), 0.0, 0.0]
        syms = ["Cu"] * (n - 1) + ["O"]
        neutral = {"symbols": syms, "positions": pos, "has_cell": False}
        hits = query_atoms(neutral, "within(elem=O, 3.5)")
        self.assertIn(n - 1, hits)
        self.assertNotIn(0, hits)


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestPhase4SceneStateAndControllers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_declarative_widget_bindings_roundtrip_and_controllers(self) -> None:
        from PySide6.QtWidgets import QMainWindow
        from atmos_studio.qt_gui.controllers import CONTROLLER_CLASSES, ViewportController
        from atmos_studio.qt_gui.scene_state import (
            SceneState,
            WIDGET_BINDINGS,
            apply_widget_bindings,
            capture_widget_bindings,
        )
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        self.assertEqual(AtomicStudioQtWindow.__bases__, (QMainWindow,))
        self.assertEqual(len(CONTROLLER_CLASSES), 5)

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win2 = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            self.assertIsInstance(win.scene_state, SceneState)
            self.assertEqual(len(win.controllers), 5)

            # Two windows keep strictly isolated SceneState mutable collections & controller defaults
            win._selected_atoms.add(0)
            win._annotations.append({"kind": "distance", "indices": [0, 1]})
            win._compare_active = True
            self.assertEqual(win2._selected_atoms, set())
            self.assertEqual(win2._annotations, [])
            self.assertFalse(win2._compare_active)
            self.assertFalse(bool(getattr(ViewportController, "_compare_active", None) is True))

            # Property aliases stay synced both ways with SceneState
            win._selected_atoms = {0, 2}
            self.assertEqual(win.scene_state.selected_atoms, {0, 2})
            win.scene_state.ui_scale = 1.15
            self.assertAlmostEqual(win._ui_scale, 1.15)

            # Declarative WIDGET_BINDINGS round-trip preserves widgets, clamps, add_if_missing & all 5 labels
            snap0 = capture_widget_bindings(win)
            self.assertEqual(len(snap0), len(WIDGET_BINDINGS))
            edge_snap = dict(snap0)
            edge_snap.update(
                {
                    "scale": 135,
                    "poly_alpha": 62,
                    "slice_depth": 48,
                    "opacity": 55,
                    "dof_blur_slider": 85,
                    "depth_fog": True,
                    "vectors": "custom_vec_field",
                    "samples": 9999,
                }
            )
            apply_widget_bindings(win, edge_snap)
            self.assertEqual(win.slider_scale.value(), 135)
            self.assertEqual(win.lbl_scale.text(), "1.35×")
            self.assertEqual(win.lbl_poly_alpha.text(), "62%")
            self.assertEqual(win.lbl_slice_depth.text(), "48%")
            self.assertEqual(win.lbl_opacity.text(), "55%")
            self.assertEqual(win.lbl_dof_blur.text(), "85%")
            self.assertTrue(win.chk_depth_fog.isChecked())
            self.assertEqual(win.combo_vectors.currentText(), "custom_vec_field")
            self.assertEqual(win.spin_samples.value(), 512)

            # optional_in_snap leaves spin_samples untouched when omitted
            no_samples = {k: v for k, v in snap0.items() if k != "samples"}
            apply_widget_bindings(win, no_samples)
            self.assertEqual(win.spin_samples.value(), 512)
            self.assertEqual(win.lbl_scale.text(), f"{snap0['scale'] / 100.0:.2f}×")

            # Non-finite samples must not raise OverflowError or leave spin_samples signal-blocked
            win._apply_loaded_style_state({"render": {"samples": float("inf")}}, is_explicit_style=True)
            self.assertFalse(win.spin_samples.signalsBlocked())

            # Composed controller dispatch honors mock.patch on the window
            with mock.patch.object(win, "_capture_undo_state", return_value={"ok": 1}) as spy:
                self.assertEqual(win.document_ctrl._capture_undo_state(), {"ok": 1})
                self.assertEqual(spy.call_count, 1)
        finally:
            win2.close()
            win2.deleteLater()
            win.close()
            win.deleteLater()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
