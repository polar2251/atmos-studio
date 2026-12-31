"""Split Compare (S2): reusable right-hand compare pane with bidirectional, relative-target camera sync."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
CU = EXAMPLES / "fcc_cu_bulk.cif"
PT = EXAMPLES / "co_on_pt111.vasp"


def _process_until(app, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def _quat(scene) -> np.ndarray:
    return np.asarray(scene.quat, dtype=np.float64)


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestSplitCompare(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_compare_test_settings_")
        cls._orig_qs_format = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls._qs_tmp_dir.name)
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        QSettings.setDefaultFormat(cls._orig_qs_format)
        cls._qs_tmp_dir.cleanup()

    def _window(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.chk_auto_preview.setChecked(False)
        win.resize(1280, 820)
        win.show()
        self.app.processEvents()
        self.addCleanup(self._close, win)
        return win

    def _close(self, win) -> None:
        win.close()
        self.app.processEvents()

    def _open(self, win, path: Path) -> None:
        win.open_path(str(path))
        self.assertTrue(
            _process_until(
                self.app,
                lambda: win._vp_scene is not None and win._last_loaded_structure_path == str(path),
            )
        )

    def _assert_cameras_match(self, win, *, same_target: bool = True) -> None:
        left, right = win._vp_scene, win.compare_viewport.scene
        self.assertTrue(np.allclose(_quat(left), _quat(right)))
        self.assertAlmostEqual(float(left.ortho_scale), float(right.ortho_scale))
        self.assertEqual(left.camera_type, right.camera_type)
        if same_target:
            self.assertTrue(np.allclose(left.target, right.target))
        expected = win._compare_right_base_target + (np.asarray(left.target) - win._compare_left_base_target)
        self.assertTrue(np.allclose(right.target, expected))

    # -- lazy pane and canvas invariants --

    def test_pane_hidden_lazy_viewport_and_canvas_stack_invariant(self) -> None:
        win = self._window()
        self.assertTrue(win.compare_pane.isHidden())
        self.assertIsNone(win.compare_viewport)
        self.assertIs(win.compare_splitter.widget(0), win.canvas_stack)
        self.assertIs(win.compare_splitter.widget(1), win.compare_pane)
        self.assertFalse(win.compare_current_snapshot())  # Welcome screen: refused, nothing created
        self.assertFalse(win.is_compare_active())
        self.assertIsNone(win.compare_viewport)

        self._open(win, CU)
        self.assertIs(win.canvas_stack.currentWidget(), win.viewport)
        self.assertIsNone(win.compare_viewport)
        self.assertTrue(win.compare_current_snapshot())
        self.assertIsNotNone(win.compare_viewport)
        self.assertIsNot(win.compare_viewport, win.viewport)
        self.assertIs(win.canvas_stack.currentWidget(), win.viewport)
        self.assertIs(win.viewport.parentWidget(), win.canvas_stack)
        self.assertFalse(win.compare_pane.isHidden())
        self.assertTrue(win.btn_compare_split.isChecked())
        self.assertEqual(win.compare_mode, "scene")
        self.assertTrue(win.compare_pane.title_text().startswith("Snapshot"))
        left_w, right_w = win.compare_splitter.sizes()
        self.assertGreater(right_w, 0)
        # 50/50 is requested; allow for the splitter honoring child minimum widths
        self.assertLessEqual(abs(left_w - right_w), max(4, 0.1 * (left_w + right_w)))
        self.assertTrue(win.compare_pane.btn_apply.isHidden())
        self.assertTrue(win.compare_pane.btn_open_tab.isHidden())
        self.assertTrue(win.compare_pane.lbl_thinking.isHidden())

    def test_open_compare_scene_header_buttons_and_thinking(self) -> None:
        win = self._window()
        self._open(win, CU)
        scene = win._build_compare_scene(dict(win._structure_cache))
        applied: list[int] = []
        win.compare_pane.apply_requested.connect(lambda: applied.append(1))
        self.assertTrue(
            win.open_compare_scene(
                scene, title="Proposed", detail="+1 O vacancy", mode="agent", show_apply=True, show_open_tab=True, thinking=True
            )
        )
        pane = win.compare_pane
        self.assertEqual(win.compare_mode, "agent")
        self.assertFalse(pane.btn_apply.isHidden())
        self.assertFalse(pane.btn_open_tab.isHidden())
        self.assertFalse(pane.lbl_thinking.isHidden())
        self.assertEqual(pane.detail_text(), "+1 O vacancy")
        self.assertEqual(pane.lbl_detail.toolTip(), "+1 O vacancy")
        self.assertEqual(pane.btn_sync.toolTip(), "Sync camera rotation, pan and zoom between left and right viewports")
        self.assertEqual(pane.btn_close.toolTip(), "Close split compare (Esc)")
        pane.btn_apply.click()
        self.assertEqual(applied, [1])
        self.assertFalse(win.open_compare_scene("not a scene", title="x"))  # type: ignore[arg-type]
        pane.btn_close.click()
        self.assertFalse(win.is_compare_active())

    # -- camera sync --

    def test_bidirectional_sync_orbit_pan_zoom_without_recursion(self) -> None:
        win = self._window()
        self._open(win, CU)
        self.assertTrue(win.compare_current_snapshot())
        self._assert_cameras_match(win)
        right_vp = win.compare_viewport
        echoes = {"right": 0, "left": 0}
        right_vp.camera_changed.connect(lambda: echoes.__setitem__("right", echoes["right"] + 1))

        # Left -> right: orbit, pan, zoom on the main scene, announced like a mouse drag
        win._vp_scene.orbit(0.4, -0.2)
        win.viewport.camera_changed.emit()
        self._assert_cameras_match(win)
        win._vp_scene.pan(1.3, -0.7)
        win.viewport.camera_changed.emit()
        self._assert_cameras_match(win)
        win._vp_scene.zoom(0.8)
        win.viewport.camera_changed.emit()
        self._assert_cameras_match(win)
        self.assertEqual(echoes["right"], 0)  # mirroring never re-emits on the other viewport
        self.assertFalse(win._camera_syncing)

        # Right -> left
        echoes["right"] = 0
        win.viewport.camera_changed.connect(lambda: echoes.__setitem__("left", echoes["left"] + 1))
        right_vp.scene.orbit(-0.6, 0.3)
        right_vp.scene.pan(-0.5, 0.9)
        right_vp.scene.zoom(1.2)
        right_vp.camera_changed.emit()
        self._assert_cameras_match(win)
        self.assertEqual((echoes["left"], echoes["right"]), (0, 1))
        self.assertTrue(win._use_interactive_cam)
        self.assertFalse(win._camera_syncing)

    def test_programmatic_moves_quick_bar_fit_align_and_arrow_keys(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtCore import QEvent

        win = self._window()
        self._open(win, CU)
        self.assertTrue(win.compare_current_snapshot())
        for label in ("a", "c", "ISO"):
            btn = win.cam_quick_buttons.get(label)
            self.assertIsNotNone(btn, label)
            btn.click()
            self._assert_cameras_match(win)
        win._vp_scene.pan(2.0, 0.0)
        win.viewport.camera_changed.emit()
        win.cam_quick_buttons["Fit"].click()
        self._assert_cameras_match(win)
        win._pick_view_preset("a*")
        self._assert_cameras_match(win)
        before = _quat(win.compare_viewport.scene).copy()
        win._focus_is_text_input = lambda: False  # offscreen focus may sit in a line edit
        win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier))
        self.assertFalse(np.allclose(before, _quat(win.compare_viewport.scene)))
        self._assert_cameras_match(win)
        self.assertTrue(win.save_camera_bookmark(1))
        win._vp_scene.orbit(0.7, 0.1)
        win.viewport.camera_changed.emit()
        self.assertTrue(win.recall_camera_bookmark(1))
        self._assert_cameras_match(win)

    def test_relative_target_keeps_differently_centered_structures_centered(self) -> None:
        win = self._window()
        self._open(win, CU)
        self.assertTrue(win.compare_with_file(PT))
        self.assertEqual(win.compare_mode, "file")
        self.assertIn("co_on_pt111.vasp", win.compare_pane.title_text())
        left_base = win._compare_left_base_target.copy()
        right_base = win._compare_right_base_target.copy()
        self.assertGreater(float(np.linalg.norm(left_base - right_base)), 0.5)  # different origins
        right = win.compare_viewport.scene
        self.assertTrue(np.allclose(right.target, right_base))  # each side centered on its own content

        win._vp_scene.pan(1.5, 0.5)
        win.viewport.camera_changed.emit()
        delta = np.asarray(win._vp_scene.target) - left_base
        self.assertTrue(np.allclose(right.target, right_base + delta))
        self._assert_cameras_match(win, same_target=False)

        right.pan(-3.0, 1.0)
        win.compare_viewport.camera_changed.emit()
        self._assert_cameras_match(win, same_target=False)
        self.assertTrue(
            np.allclose(np.asarray(right.target) - right_base, np.asarray(win._vp_scene.target) - left_base)
        )

    def test_sync_off_decouples_and_on_snaps_right_to_left(self) -> None:
        win = self._window()
        self._open(win, CU)
        self.assertTrue(win.compare_current_snapshot())
        right = win.compare_viewport.scene
        win.compare_pane.btn_sync.click()  # header toggle -> off
        self.assertFalse(win.compare_sync_enabled)
        right_q = _quat(right).copy()
        win._vp_scene.orbit(0.9, 0.2)
        win.viewport.camera_changed.emit()
        self.assertTrue(np.allclose(_quat(right), right_q))
        left_q = _quat(win._vp_scene).copy()
        right.orbit(-0.4, 0.0)
        win.compare_viewport.camera_changed.emit()
        self.assertTrue(np.allclose(_quat(win._vp_scene), left_q))
        self.assertFalse(np.allclose(_quat(right), _quat(win._vp_scene)))

        win.set_compare_sync(True)
        self.assertTrue(win.compare_pane.btn_sync.isChecked())
        self._assert_cameras_match(win)

        menu = win.build_compare_menu()
        labels = [a.text() for a in menu.actions()]
        self.assertIn("Sync Camera", labels)
        self.assertTrue(any(t.startswith("Close Split Compare") for t in labels))

    # -- sources --

    def test_compare_with_tab_and_invalid_indices(self) -> None:
        win = self._window()
        self._open(win, CU)
        self.assertTrue(win.open_in_new_tab(str(PT)))
        self.assertTrue(
            _process_until(self.app, lambda: win._last_loaded_structure_path == str(PT) and win._vp_scene is not None)
        )
        self.assertEqual(win.active_document_index, 1)
        self.assertFalse(win.compare_with_tab(1))  # the active tab itself
        self.assertFalse(win.compare_with_tab(7))
        self.assertFalse(win.is_compare_active())

        from PySide6.QtWidgets import QMenu

        menu = win.build_compare_menu()
        subs = menu.findChildren(QMenu)
        self.assertEqual(len(subs), 1)
        self.assertEqual([a.text() for a in subs[0].actions()], ["fcc_cu_bulk.cif"])

        self.assertTrue(win.compare_with_tab(0))
        self.assertEqual(win.compare_mode, "tab")
        self.assertIn("fcc_cu_bulk.cif", win.compare_pane.title_text())
        n_cu = len(win._doc_sessions[0].frames[0]["symbols"])
        self.assertEqual(len(win.compare_viewport.scene.symbols), n_cu)
        self.assertIs(win.canvas_stack.currentWidget(), win.viewport)
        win._vp_scene.orbit(0.3, 0.3)
        win.viewport.camera_changed.emit()
        self._assert_cameras_match(win, same_target=False)

        # Switching to the compared tab drops the compare (it would compare a tab with itself)
        self.assertTrue(win.switch_document(0))
        self.assertFalse(win.is_compare_active())
        self.assertTrue(win.compare_pane.isHidden())

    def test_compare_with_file_errors_are_graceful(self) -> None:
        win = self._window()
        self.assertFalse(win.compare_with_file(CU))  # Welcome screen
        self._open(win, CU)
        self.assertFalse(win.compare_with_file(EXAMPLES / "does_not_exist.vasp"))
        self.assertIn("not found", win.lbl_status.text())
        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "broken.xyz"
            bad.write_text("this is not\na structure file\n", encoding="utf-8")
            self.assertFalse(win.compare_with_file(bad))
        self.assertFalse(win.is_compare_active())
        self.assertIsNone(win.compare_viewport)

    # -- closing --

    def test_close_compare_escape_and_close_document_reset_state(self) -> None:
        win = self._window()
        self._open(win, CU)
        self.assertTrue(win.compare_current_snapshot())
        win.close_compare()
        self.assertFalse(win.is_compare_active())
        self.assertTrue(win.compare_pane.isHidden())
        self.assertEqual(win.compare_mode, "")
        self.assertIsNone(win._compare_left_base_target)
        self.assertIsNone(win.compare_viewport.scene)
        self.assertFalse(win.btn_compare_split.isChecked())
        self.assertIs(win.canvas_stack.currentWidget(), win.viewport)

        self.assertTrue(win.compare_current_snapshot())
        win._focus_is_text_input = lambda: False  # offscreen focus may sit in a line edit
        win._on_escape_shortcut()
        self.assertFalse(win.is_compare_active())

        self.assertTrue(win.compare_current_snapshot())
        win._apply_backdrop_mode("white", record_undo=False, trigger_preview=False)
        self.assertEqual(win.compare_viewport.backdrop_mode, "white")
        self.assertTrue(win.close_document())
        self.assertIs(win.canvas_stack.currentWidget(), win.welcome_widget)
        self.assertFalse(win.is_compare_active())
        self.assertTrue(win.compare_pane.isHidden())

    def test_command_palette_entries(self) -> None:
        win = self._window()
        ids = {e["id"] for e in win.build_command_palette_entries()}
        for cid in ("compare_file", "compare_tab", "compare_sync", "compare_close"):
            self.assertIn(cid, ids)
        labels = {e["label"] for e in win.build_command_palette_entries()}
        self.assertIn("Split Compare: Compare with File...", labels)
        self.assertIn("Split Compare: Toggle Camera Sync", labels)

    def test_persp_sync_header_buttons_and_preview_clearing(self) -> None:
        import copy

        win = self._window()
        self._open(win, CU)
        right = copy.deepcopy(win._vp_scene)
        right.target = np.asarray(right.target, dtype=np.float64) + np.array([4.0, -2.0, 1.0])
        self.assertTrue(
            win.open_compare_scene(right, title="Proposed", detail="very long detail text " * 6, show_apply=True, show_open_tab=True)
        )
        self.app.processEvents()

        # Header buttons must not collapse or clip vertically inside the header
        header_h = win.compare_pane.header.height()
        for btn in (win.compare_pane.btn_sync, win.compare_pane.btn_apply, win.compare_pane.btn_open_tab):
            self.assertGreaterEqual(btn.width(), btn.sizeHint().width() - 2)
            self.assertLessEqual(btn.height(), header_h)

        # PERSP projection sync copies camera_type, camera_lens, and offsets camera_location by target delta
        win._vp_scene.camera_type = "PERSP"
        win._vp_scene.camera_lens = 85.0
        win._vp_scene.camera_location = np.asarray(win._vp_scene.target, dtype=np.float64) + np.array([0.0, 0.0, 20.0])
        win.viewport.camera_changed.emit()
        self.assertEqual(win.compare_viewport.scene.camera_type, "PERSP")
        self.assertAlmostEqual(win.compare_viewport.scene.camera_lens, 85.0)
        np.testing.assert_allclose(
            win.compare_viewport.scene.camera_location - win.compare_viewport.scene.target,
            np.array([0.0, 0.0, 20.0]),
            atol=1e-6,
        )

        # Right-pane drag clears left Blender preview and switches left to interactive cam
        cleared = []
        orig_clear = win.viewport.clear_blender_preview
        win.viewport.clear_blender_preview = lambda: (cleared.append(True), orig_clear())  # type: ignore[method-assign]
        win._use_interactive_cam = False
        win.compare_viewport.interaction_started.emit()
        win.compare_viewport.scene.orbit(15.0, 5.0)
        win.compare_viewport.camera_changed.emit()
        self.assertTrue(win._use_interactive_cam)
        self.assertTrue(bool(cleared))

    def test_three_tab_pan_switch_and_inactive_close(self) -> None:
        win = self._window()
        self._open(win, CU)
        third = EXAMPLES / "04_perovskite_BaTiO3_2x2x2.cif"
        self.assertTrue(win.open_in_new_tab(PT))
        self.assertTrue(_process_until(self.app, lambda: win._vp_scene is not None and win._last_loaded_structure_path == str(PT)))
        self.assertTrue(win.open_in_new_tab(third))
        self.assertTrue(_process_until(self.app, lambda: win._vp_scene is not None and win._last_loaded_structure_path == str(third)))

        # Switch to tab 0 (CU), compare with tab 1 (PT)
        self.assertTrue(win.switch_document(0))
        self.assertTrue(win.compare_with_tab(1))
        b_center = win._compare_right_base_target.copy()

        # Pan left +10 Å on X -> right moves +10 Å; closing inactive tab 2 preserves the pan offset
        win._vp_scene.target = np.asarray(win._vp_scene.target, dtype=np.float64) + np.array([10.0, 0.0, 0.0])
        win.viewport.camera_changed.emit()
        np.testing.assert_allclose(win.compare_viewport.scene.target, b_center + np.array([10.0, 0.0, 0.0]), atol=1e-6)

        self.assertTrue(win.close_document(2))
        self.assertTrue(win.is_compare_active())
        np.testing.assert_allclose(win._compare_right_base_target, b_center, atol=1e-6)
        np.testing.assert_allclose(win.compare_viewport.scene.target, b_center + np.array([10.0, 0.0, 0.0]), atol=1e-6)

        # Undo backdrop sync: switching Dark -> White -> Undo reverts right backdrop too
        win._apply_backdrop_mode("white", record_undo=True, trigger_preview=False)
        self.assertEqual(win.compare_viewport.backdrop_mode, "white")
        win.undo()
        self.assertEqual(win.compare_viewport.backdrop_mode, win.backdrop_mode)

        # Switching to compared tab 1 closes compare cleanly
        self.assertTrue(win.switch_document(1))
        self.assertFalse(win.is_compare_active())

    def test_snapshot_preserves_dof_fstop_target_and_effective_aperture(self) -> None:
        li2mno3 = EXAMPLES / "dilab_specimens" / "01_li2mno3_c2m" / "01_li2mno3_c2m.extxyz"
        self.assertTrue(li2mno3.is_file())
        win = self._window()
        self._open(win, li2mno3)

        # view.json specifies dof_enabled=true, dof_fstop=3.2, fit_to_scene=false
        self.assertTrue(win._vp_scene.dof_enabled)
        self.assertAlmostEqual(float(win._vp_scene.dof_fstop), 3.2, places=5)
        self.assertIsInstance(win._structure_cache.get("dof"), dict)
        self.assertAlmostEqual(float(win._structure_cache["dof"].get("fstop", 0.0)), 3.2, places=5)

        self.assertTrue(win.compare_current_snapshot())
        right_scene = win.compare_viewport.scene
        self.assertTrue(right_scene.dof_enabled)
        self.assertAlmostEqual(float(right_scene.dof_fstop), 3.2, places=5)

        # Effective optical aperture must match on both panes (no 269x fallback to 0.072)
        eff_left = win.viewport._effective_dof_aperture()
        eff_right = win.compare_viewport._effective_dof_aperture()
        self.assertLess(eff_left, 0.002)
        self.assertAlmostEqual(eff_left, eff_right, places=6)

        # Snapshot preserves exact target and camera_location (no fit_camera drift)
        self._assert_cameras_match(win, same_target=True)
        self.assertIsNotNone(win._vp_scene.camera_location)
        self.assertIsNotNone(right_scene.camera_location)
        np.testing.assert_allclose(win._vp_scene.camera_location, right_scene.camera_location, atol=1e-6)

        # Rebuilding the left viewport after interactive orbiting preserves dof_fstop
        win._vp_scene.orbit(0.25, -0.1)
        win._use_interactive_cam = True
        win._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=False)
        self.assertAlmostEqual(float(win._vp_scene.dof_fstop), 3.2, places=5)
        self.assertAlmostEqual(float(win._structure_cache["dof"].get("fstop", 0.0)), 3.2, places=5)

        # Dragging the blur slider on the left switches left to aperture while frozen right keeps f/3.2;
        # Undo restores dof_fstop in both _vp_scene and _structure_cache["dof"], Redo clears both again.
        win.slider_dof_blur.setValue(80)
        win._on_dof_slider_released()
        self.assertIsNone(win._vp_scene.dof_fstop)
        self.assertNotIn("fstop", win._structure_cache["dof"])
        self.assertAlmostEqual(float(win.compare_viewport.scene.dof_fstop), 3.2, places=5)
        win.undo()
        self.assertAlmostEqual(float(win._vp_scene.dof_fstop), 3.2, places=5)
        self.assertAlmostEqual(float(win._structure_cache["dof"].get("fstop", 0.0)), 3.2, places=5)
        win.redo()
        self.assertIsNone(win._vp_scene.dof_fstop)
        self.assertNotIn("fstop", win._structure_cache["dof"])
        self.assertAlmostEqual(float(win.compare_viewport.scene.dof_fstop), 3.2, places=5)

        # World-space dof_focus_point (without _dof_focus_atoms) updates on orbit and survives focus-reset + Undo
        from atmos_studio.viewport3d import quat_to_axes

        fp = (1.5, 8.2, 4.1)
        win._dof_focus_atoms.clear()
        win._vp_scene.dof_focus_point = fp
        win._sync_dof_state(trigger_blender=False, clear_preview=False, redraw=False)
        win._record_history_snapshot()
        win._vp_scene.orbit(0.4, 0.2)
        win._on_gl_camera_changed()
        _, _, back = quat_to_axes(win._vp_scene.quat)
        expected_off = float(np.dot(np.asarray(fp, dtype=np.float64) - win._vp_scene.target, back))
        self.assertAlmostEqual(float(win._vp_scene.dof_focus_offset), expected_off, places=4)
        win._on_dof_focus_reset()
        self.assertIsNone(win._vp_scene.dof_focus_point)
        win.undo()
        self.assertIsNotNone(win._vp_scene.dof_focus_point)
        np.testing.assert_allclose(win._vp_scene.dof_focus_point, fp, atol=1e-4)

    def test_compare_viewport_syncs_quality_and_display_prefs(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.viewport.set_viewport_quality("Low")
        win.viewport.set_adaptive_drag_lod(False)
        win.viewport.set_show_render_frame(False)

        self.assertTrue(win.compare_current_snapshot())
        self.assertEqual(win.compare_viewport.viewport_quality, "Low")
        self.assertFalse(win.compare_viewport.adaptive_drag_lod)
        self.assertFalse(win.compare_viewport.show_render_frame)

        # Updating session prefs / recipe backdrop / render frame guide while Split Compare is open propagates live
        win.apply_session_dict({"viewport_quality": "High", "adaptive_drag_lod": True, "backdrop": "White"})
        self.assertEqual(win.compare_viewport.viewport_quality, "High")
        self.assertTrue(win.compare_viewport.adaptive_drag_lod)
        self.assertEqual(win.compare_viewport.backdrop_mode, "white")
        win.apply_figure_recipe({"dark_backdrop": True}, trigger_preview=False)
        self.assertEqual(win.compare_viewport.backdrop_mode, "dark")
        win._set_render_frame_visible(True)
        self.assertTrue(win.compare_viewport.show_render_frame)


class TestSplitCompareImports(unittest.TestCase):
    def test_qt_gui_import_stays_lazy(self) -> None:
        code = (
            "import sys\n"
            "import atmos_studio.qt_gui, atmos_studio.qt_gui.compare_controller, atmos_studio.qt_gui.compare_widgets\n"
            "bad = ('ase', 'spglib', 'scipy', 'matplotlib', 'tkinter')\n"
            "hits = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in bad)]\n"
            "assert not hits, hits\n"
            "print('COMPARE_LAZY_OK')"
        )
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("COMPARE_LAZY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
