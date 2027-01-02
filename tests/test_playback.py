"""Smooth trajectory playback: uniform timing, periodic blending, and exact frames after pausing."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from atmos_studio.core.playback import MAX_TICK_S, PlaybackClock, frame_step, playback_fps
from atmos_studio.qt_gui import HAS_PYSIDE6


def _frame(positions, **extra):
    base = {"symbols": ["Na"] * len(positions), "positions": positions, "has_cell": True, "pbc": [True, True, True]}
    return {**base, "cell": [[8, 0, 0], [2, 8, 0], [0, 0, 8]], **extra}


class PlaybackCoreTest(unittest.TestCase):
    def test_clock_is_uniform_and_loops(self) -> None:
        clock = PlaybackClock(4, 0, fps=10.0)
        seen = [clock.advance(t) for t in np.arange(0.0, 0.45, 0.05)]
        np.testing.assert_allclose([i + f for i, f in seen], [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 0], atol=1e-9)
        clock.seek(2)
        self.assertEqual(clock.advance(5.0), (2, 0.0))  # time before the seek does not count
        # A long stall moves at most MAX_TICK_S forward.
        clock = PlaybackClock(100, 0, fps=10.0)
        clock.advance(0.0)
        self.assertAlmostEqual(sum(clock.advance(60.0)), MAX_TICK_S * 10.0)
        self.assertEqual([playback_fps(n) for n in (2, 50, 5000)], [4.0, 10.0, 24.0])

    def test_blend_takes_the_short_periodic_path(self) -> None:
        # Triclinic cell: the atom leaves through the b face and re-enters on the other side.
        p0, disp, dcell = frame_step(_frame([[1.9, 7.9, 1.0]]), _frame([[0.0, 0.1, 1.0]]))
        np.testing.assert_allclose(disp, [[0.1, 0.2, 0.0]], atol=1e-9)
        self.assertIsNone(dcell)
        _p, disp, _c = frame_step(_frame([[1.0, 1, 7.9]], pbc=[1, 1, 0]), _frame([[1.0, 1, 0.1]], pbc=[1, 1, 0]))
        np.testing.assert_allclose(disp, [[0.0, 0.0, -7.8]])
        self.assertIsNone(frame_step(_frame([[1, 1, 1]]), _frame([[1, 1, 1], [2, 2, 2]])))
        self.assertIsNone(frame_step(_frame([[1, 1, 1], [2, 2, 2]], uids=[0, 1]), _frame([[1, 1, 1], [2, 2, 2]], uids=[1, 0])))


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class PlaybackWindowTest(unittest.TestCase):
    def setUp(self) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        tmp = tempfile.TemporaryDirectory(prefix="atmos_playback_")
        self.addCleanup(tmp.cleanup)
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, tmp.name)
        self.app = QApplication.instance() or QApplication([])
        src = Path(tmp.name) / "md.xyz"
        lat = 'Lattice="8 0 0 0 8 0 0 0 8" Properties=species:S:1:pos:R:3 pbc="T T T"'
        src.write_text("".join(f"2\n{lat}\nNa {1 + k} 4 4\nCl 4 1 1\n" for k in range(5)), encoding="utf-8")
        self.win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        self.addCleanup(self._close)
        self.win.chk_auto_preview.setChecked(False)
        # Offscreen Qt draws on the CPU, where in-between drawing is off; enable it for these tests.
        patch = mock.patch.object(self.win.viewport, "_use_software_fallback", return_value=False)
        patch.start()
        self.addCleanup(patch.stop)
        self.win.open_path(str(src))
        end = time.time() + 15
        while time.time() < end and not (len(self.win._trajectory_frames) == 5 and self.win._vp_scene is not None):
            self.app.processEvents()
            time.sleep(0.01)
        self.assertEqual(len(self.win._trajectory_frames), 5)

    def _close(self) -> None:
        self.win.confirm_unsaved_edits = False
        self.win.close()
        self.app.processEvents()

    def _tick(self, now: float) -> None:
        with mock.patch("atmos_studio.qt_gui.scene_controller.time.perf_counter", return_value=now):
            self.win._tick_traj_play()

    def _x(self) -> float:
        return float(self.win._vp_scene.positions[0][0])

    def _play(self) -> None:
        self.win.btn_play_traj.setChecked(True)
        self.win._traj_play_timer.setInterval(10**6)  # ticks are driven by the test clock
        self._tick(100.0)

    def test_in_between_positions_are_display_only(self) -> None:
        win = self.win
        self._play()
        self._tick(100.125)  # 4 fps: halfway to frame 2
        self.assertEqual(win._trajectory_index, 0)
        self.assertAlmostEqual(self._x(), 1.5)
        self.assertEqual(float(win._structure_cache["positions"][0][0]), 1.0)
        self.assertEqual(float(win._vp_scene.source_positions[0][0]), 1.0)
        self._tick(100.25)
        self.assertEqual(win._trajectory_index, 1)
        self.assertAlmostEqual(self._x(), 2.0)
        self._tick(100.375)
        self.assertAlmostEqual(self._x(), 2.5)
        win.btn_play_traj.setChecked(False)
        self.assertAlmostEqual(self._x(), 2.0)
        self.assertIsNone(win._vp_scene.source_positions)

    def test_selection_shows_exact_frames_and_seeking_while_playing_works(self) -> None:
        win = self.win
        self._play()
        self._tick(100.125)
        win._selected_atoms = {0}
        self._tick(100.15)
        self.assertAlmostEqual(self._x(), 1.0)
        win._selected_atoms = set()
        win.slider_frame.setValue(3)
        self._tick(100.16)
        self.assertEqual(win._trajectory_index, 3)
        win._stop_traj_play()
        self.assertAlmostEqual(self._x(), 4.0)

    def test_outputs_and_camera_use_exact_positions(self) -> None:
        win = self.win
        seen: list[float] = []
        self._play()
        self._tick(100.125)
        self.assertAlmostEqual(self._x(), 1.5)
        with mock.patch.object(win.viewport, "render_snapshot_pil", side_effect=lambda *a, **k: seen.append(self._x())):
            win._on_copy_image()
        self.assertEqual(seen, [1.0])
        self._tick(100.15)
        self.assertGreater(self._x(), 1.0)
        win._apply_view_to_viewport(win._vp_scene)
        self.assertEqual(self._x(), 1.0)
        self._tick(100.16)
        self.assertGreater(self._x(), 1.0)
        with mock.patch.object(win, "_ensure_blender_ready", return_value=None):  # no Blender, no dialog
            win._on_render()
        self.assertEqual(self._x(), 1.0)
        self.assertFalse(win._traj_play_timer.isActive())

    def test_holding_the_slider_shows_the_exact_frame_and_pauses_the_clock(self) -> None:
        win = self.win
        self._play()
        self._tick(100.125)
        win._on_frame_slider_pressed()
        self._tick(100.15)
        self.assertEqual(self._x(), 1.0)
        win._on_frame_slider_released()
        self._tick(105.0)
        self.assertEqual((win._trajectory_index, self._x()), (0, 1.0))

    def test_cpu_drawing_plays_source_frames_only(self) -> None:
        self.win.viewport._use_software_fallback.return_value = True
        self._play()
        self._tick(100.125)
        self.assertEqual(self._x(), 1.0)
        self._tick(100.25)
        self.assertEqual(self.win._trajectory_index, 1)


if __name__ == "__main__":
    unittest.main()
