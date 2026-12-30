"""Headless core and offscreen Qt tests for the zero-overlay GUI <-> Agent spatial bridge & core parity fixes."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from atmos_studio.core.spatial import (
    build_selection_anchor,
    build_spatial_feedback,
    load_bridge_v2_state,
    write_bridge_v2_state,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _sample_slab_neutral() -> dict[str, object]:
    return {
        "symbols": ["Pt", "Pt", "Pt", "Pt", "C", "O"],
        "positions": [
            [0.0, 0.0, 0.0],
            [2.77, 0.0, 0.0],
            [0.0, 2.77, 0.0],
            [2.77, 2.77, 0.0],
            [1.38, 1.38, 2.05],
            [1.38, 1.38, 3.20],
        ],
        "cell": [[5.54, 0.0, 0.0], [0.0, 5.54, 0.0], [0.0, 0.0, 18.0]],
        "pbc": [True, True, True],
        "has_cell": True,
    }


class TestSpatialBridgeCore(unittest.TestCase):
    def test_selection_anchor_and_concise_reverse_feedback(self) -> None:
        neutral = _sample_slab_neutral()
        anchor = build_selection_anchor(neutral, [4, 5], source_path="co_on_pt111.vasp")
        self.assertEqual(anchor["count"], 2)
        self.assertEqual(anchor["indices"], [4, 5])
        self.assertEqual(anchor["labels"], ["C5", "O6"])
        self.assertIn("1.15", anchor["measurement"])
        self.assertIn("@sel", anchor["pill_text"])
        self.assertLessEqual(len(anchor["prompt_snippet"]) / 4.0, 45.0)

        fb = build_spatial_feedback(neutral, [4, 5], source_path="co_on_pt111.vasp")
        self.assertEqual(fb["count"], 2)
        self.assertIn("@sel(C5,O6", fb["directive"])
        self.assertIn("1.15", fb["directive"])
        self.assertNotIn("file=", fb["directive"])
        self.assertEqual(fb["file"], "co_on_pt111.vasp")
        self.assertLessEqual(len(fb["directive"]) / 4.0, 25.0)

        with tempfile.TemporaryDirectory(prefix="atmos_spatial_fb_") as td:
            src = Path(td) / "co_on_pt111.vasp"
            src.write_text("dummy", encoding="utf-8")
            write_bridge_v2_state(
                source_path=src,
                selected_indices=fb["indices"],
                measurement=fb["measurement"],
                directive=fb["directive"],
                root=Path(td) / "bridge",
            )
            loaded, err = load_bridge_v2_state(src, root=Path(td) / "bridge")
            self.assertIsNone(err)
            assert loaded is not None
            self.assertEqual(loaded["selected_indices"], [4, 5])
            self.assertEqual(loaded["measurement"], fb["measurement"])
            self.assertEqual(loaded["directive"], fb["directive"])

    def test_cli_atmos_watch_once_with_check(self) -> None:
        co_path = str((EXAMPLES_DIR / "co_on_pt111.vasp").resolve())
        with tempfile.TemporaryDirectory(prefix="atmos_watch_test_") as td:
            sync_file = Path(td) / "live_sync.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atmos_studio.cli",
                    "watch",
                    co_path,
                    "--once",
                    "--check",
                    "--sync-file",
                    str(sync_file),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
            ev = json.loads(proc.stdout.strip())
            self.assertEqual(ev["diagnostics"]["status"], "ok")
            self.assertTrue(sync_file.is_file())
            sync_data = json.loads(sync_file.read_text(encoding="utf-8"))
            self.assertEqual(Path(sync_data["input"]).name, "co_on_pt111.vasp")


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 not installed (headless)")
class TestSpatialBridgeQtOffscreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _make_window_with_slab(self) -> object:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.resize(1100, 740)
        win.show()
        win._structure_cache = _sample_slab_neutral()
        win._base_structure_cache = _sample_slab_neutral()
        win.entry_input.setText(str((EXAMPLES_DIR / "co_on_pt111.vasp").resolve()))
        win.canvas_stack.setCurrentWidget(win.viewport)
        win._rebuild_viewport(reset_camera=True, trigger_preview=False, record_undo=True)
        self.app.processEvents()
        return win

    def test_zero_viewport_overlays_watch_bridge_copy_sel_and_core_fixes(self) -> None:
        from PySide6.QtWidgets import QApplication

        win = self._make_window_with_slab()
        try:
            # 1. Zero floating viewport overlays remain (clean 3D canvas)
            self.assertFalse(hasattr(win, "variant_bar"))
            self.assertFalse(hasattr(win, "ghost_diff_bar"))
            self.assertFalse(hasattr(win, "inline_cmd_bar"))
            self.assertFalse(hasattr(win, "live_watch_pill"))

            # 2. Live sync toggle still works silently via menu / controller
            self.assertFalse(win.toggle_live_sync_watch(False))
            self.assertTrue(win.toggle_live_sync_watch(True))
            win._on_live_sync_external_applied("co_on_pt111.vasp")

            # 3. Clicking atoms updates Agent tab @sel chip, Ask AI focuses Agent tab, Copy @sel writes JSON + clipboard
            win._on_gl_atom_clicked(4, False)
            win._on_gl_atom_clicked(5, True)
            self.app.processEvents()
            self.assertFalse(win.ai_sel_chip_frame.isHidden())
            self.assertIn("C5,O6", win.btn_ai_sel_chip.text())

            win._detach_agent_sel_chip()
            self.assertTrue(win.ai_sel_chip_frame.isHidden())
            win._on_gl_atom_clicked(5, "toggle")  # Ctrl+click toggles O6 off -> selection changed, chip re-attaches
            self.app.processEvents()
            self.assertFalse(win.ai_sel_chip_frame.isHidden())

            lens_before = win.active_tab_key()
            win._focus_agent_tab_with_selection()
            self.assertTrue(win.is_agent_panel_open())
            self.assertEqual(win.active_tab_key(), lens_before)

            with tempfile.TemporaryDirectory(prefix="atmos_qt_fb_") as td:
                dest = Path(td) / "spatial_selection.json"
                fb = win.emit_reverse_spatial_feedback(copy_to_clipboard=True, target_path=dest)
                self.assertIn("@sel(C5", fb["directive"])
                self.assertTrue(dest.is_file())
                cb = QApplication.clipboard()
                if cb is not None:
                    self.assertEqual(cb.text(), fb["directive"])

            # 4. Core fix: PERSP camera preserved across _rebuild_viewport
            win._vp_scene.camera_type = "PERSP"
            win._vp_scene.camera_lens = 56.0
            win._vp_scene.camera_location = np.array([15.0, -5.0, 12.0], dtype=np.float64)
            win._use_interactive_cam = True
            win._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
            self.assertEqual(win._vp_scene.camera_type, "PERSP")
            self.assertAlmostEqual(float(win._vp_scene.camera_lens), 56.0, places=2)
            self.assertIsNotNone(win._vp_scene.camera_location)

            # 5. Core fix: Non-jmol palette switch (tol_muted) overrides site_colors
            win._structure_cache["site_labels"] = ["Pt_s", "Pt_s", "Pt_s", "Pt_s", "C_ads", "O_ads"]
            win._ai_style_overrides["elements"] = {"site_colors": {"O_ads": "#00FF00"}}
            win.combo_palette.setCurrentText("tol_muted")
            win._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
            self.assertEqual(str(win._vp_scene.colors[5]).upper(), "#CC6677")

            # 6. Core fix: Selected-atom color routing ("선택 원자들 전부 화이트로") vs global element protection
            win.chk_ai_split_compare.setChecked(False)
            win._clear_selection()
            win._on_gl_atom_clicked(5, False)
            win._pending_ai_user_msg = "선택 원자들 전부 화이트로"
            win._ai_req_seq = 77
            win._ai_req_struct_ver = win._structure_version
            win._ai_req_input = win.entry_input.text().strip()
            win._ai_req_state_rev = win._scene_state_rev
            win._ai_req_selected_atoms = {5}
            win._on_ai_response_done(
                77,
                "선택한 원자를 화이트로 변경했습니다.",
                [{"action": "set_element_colors", "colors": {"O": "#FFFFFF"}}],
                "",
            )
            self.app.processEvents()
            self.assertEqual(win._custom_atom_colors.get(5), "#FFFFFF")
            self.assertNotIn("O", win._custom_element_colors)

            # Global element recolor with another atom selected must NOT hijack selected atom
            win._pending_ai_user_msg = "make all Pt gold"
            win._ai_req_seq = 78
            win._ai_req_state_rev = win._scene_state_rev
            win._ai_req_selected_atoms = {5}
            win._on_ai_response_done(
                78,
                "Colored Pt gold",
                [{"action": "set_element_colors", "colors": {"Pt": "#FFD700"}}],
                "",
            )
            self.assertEqual(win._custom_element_colors.get("Pt"), "#FFD700")
            self.assertEqual(win._custom_atom_colors.get(5), "#FFFFFF")
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
