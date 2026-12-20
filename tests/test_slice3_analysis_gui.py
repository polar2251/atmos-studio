"""GUI integration tests for Slice 3: Analysis module, interactive Plot brushing, Frames & Compare."""

from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from atmos_studio.qt_gui import state_history
from atmos_studio.qt_gui.data_drawer import FRAMES_TAB, PLOT_TAB
from atmos_studio.qt_gui.theme import apply_studio_theme
from atmos_studio.qt_gui.window import AtomicStudioQtWindow

REPO_ROOT = Path(__file__).resolve().parents[1]
CU_BULK = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"
NEB_XYZ = REPO_ROOT / "examples" / "05_neb_diffusion_5frames.xyz"


def _wait(app: QApplication, pred, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(pred())


def _mouse(ev_type: QEvent.Type, pt: QPointF) -> QMouseEvent:
    btn = Qt.MouseButton.NoButton if ev_type == QEvent.Type.MouseMove else Qt.MouseButton.LeftButton
    btns = Qt.MouseButton.NoButton if ev_type == QEvent.Type.MouseButtonRelease else Qt.MouseButton.LeftButton
    return QMouseEvent(ev_type, pt, pt, btn, btns, Qt.KeyboardModifier.NoModifier)


class TestSlice3AnalysisGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        apply_studio_theme(cls.app)

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self._qs_path = str(self.tmp / "s3.ini")
        self._qs_patch = mock.patch.object(
            state_history,
            "_studio_qsettings",
            lambda: QSettings(self._qs_path, QSettings.Format.IniFormat),
        )
        self._qs_patch.start()
        self.win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        self.win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        self.win.resize(1280, 800)
        self.win.show()
        self.app.processEvents()

    def tearDown(self) -> None:
        self.win.close()
        self.app.processEvents()
        self._qs_patch.stop()
        self._tmp.cleanup()

    def _load(self, path: Path) -> None:
        self.win.open_path(str(path))
        self.assertTrue(_wait(self.app, lambda: self.win._structure_cache is not None and self.win._vp_scene is not None))

    def test_rdf_cn_acna_replicated_boundary_brushing_and_exports(self) -> None:
        win = self.win
        self._load(CU_BULK)
        win.apply_inspector_preset("md_trajectory", persist=False)
        win.reveal_module("analysis_plots")
        self.app.processEvents()
        self.assertTrue(win.is_module_visible("analysis_plots"))
        self.assertTrue(win.analysis_panel.chk_msd_com.isChecked())

        # Expand to 2x2x2 display supercell so displayed atom count > unit atom count (#3)
        for sp in (win.spin_rep_x, win.spin_rep_y, win.spin_rep_z):
            sp.blockSignals(True)
            sp.setValue(2.0)
            sp.blockSignals(False)
        win._schedule_inspect()
        self.assertTrue(_wait(self.app, lambda: len(win._structure_cache.get("symbols", [])) > len(win.doc.unit_structure["symbols"])))
        n_disp = len(win._structure_cache["symbols"])

        # 1. RDF + exports (high-DPI PNG preserves bar hit-testing; SVG includes title/axes)
        rdf = win.run_rdf_analysis(r_max=5.0, n_bins=80)
        self.assertIsNotNone(rdf)
        self.assertTrue(win.data_drawer.expanded)
        self.assertEqual(win.data_drawer.current_tab, PLOT_TAB)
        csv_p = win.data_drawer.plot_widget.export_csv(self.tmp / "rdf.csv")
        png_p = win.data_drawer.plot_widget.export_png(self.tmp / "rdf.png")
        svg_p = win.data_drawer.plot_widget.export_svg(self.tmp / "rdf.svg")
        self.assertGreater(csv_p.stat().st_size, 100)
        self.assertGreater(png_p.stat().st_size, 1000)
        self.assertIn("<svg", svg_p.read_text(encoding="utf-8"))

        # 2. Adaptive CNA on replicated crystal maps structure_type onto ALL displayed atoms (#3)
        acna = win.run_acna_analysis(apply_color=True)
        self.assertIsNotNone(acna)
        self.assertIn("structure_type", win._structure_cache.get("scalars", {}))
        self.assertEqual(len(win._structure_cache["scalars"]["structure_type"]), n_disp)
        self.assertEqual(win.combo_color_by.currentData(), "structure_type")

        # Export PNG must NOT corrupt interactive _bar_rects (#11)
        win.data_drawer.plot_widget.grab()
        self.app.processEvents()
        rects_before = [tuple(r.getRect()) for r in win.data_drawer.plot_widget._bar_rects]
        win.data_drawer.plot_widget.export_png(self.tmp / "acna.png")
        rects_after = [tuple(r.getRect()) for r in win.data_drawer.plot_widget._bar_rects]
        self.assertEqual(rects_before, rects_after)

        # Clicking + dragging across bars emits ONCE on release and adds exactly 1 undo snapshot (#7)
        pw = win.data_drawer.plot_widget
        hist_before = len(win._history)
        r0 = pw._bar_rects[0]
        r2 = pw._bar_rects[2]
        pw.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, r0.center()))
        pw.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, pw._bar_rects[1].center()))
        pw.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, r2.center()))
        self.assertEqual(len(win._history), hist_before)  # Not emitted during drag!
        pw.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, r2.center()))
        self.app.processEvents()
        self.assertEqual(len(win._history), hist_before + 1)
        # All FCC Cu atoms in the replicated display must be selected
        self.assertEqual(len(win._selected_atoms), n_disp)

        # 3. CN Histogram operates on unit cell
        cn = win.run_cn_histogram()
        self.assertIsNotNone(cn)
        self.assertEqual(sum(cn.counts), len(win.doc.unit_structure["symbols"]))

    def test_trajectory_active_frame_displacement_twice_msd_and_neb_svg(self) -> None:
        win = self.win
        self._load(NEB_XYZ)
        self.assertEqual(len(win._trajectory_frames), 5)

        # Displacement at Frame 0 rejects cleanly (#8)
        self.assertIsNone(win.run_displacement_analysis(ref_mode="frame0"))

        # Attach synthetic NEB energies to pre-expansion unit frames and refresh Frames table
        for k, fr in enumerate(win._unit_trajectory_frames):
            fr["energy"] = -100.0 + math.sin(math.pi * k / 4.0) * 0.85
        win._sync_analysis_module_state(force_summaries=True)
        self.assertEqual(win.data_drawer.frames_model.rowCount(), 5)
        self.assertTrue(win.data_drawer.btn_frames_neb.isEnabled())

        # Double-clicking frame 2 jumps slider & updates active analysis frame (#1)
        idx2 = win.data_drawer.frames_model.index(2, 0)
        win.data_drawer._on_frame_row_double_clicked(idx2)
        self.app.processEvents()
        self.assertEqual(win._trajectory_index, 2)
        np.testing.assert_allclose(
            win._analysis_unit_structure()["positions"],
            win._unit_trajectory_frames[2]["positions"],
        )

        # Running Displacement twice (frame0 then prev) updates vectors AND never mutates _trajectory_frames[2] (#4)
        disp0 = win.run_displacement_analysis(ref_mode="frame0", mic=True)
        self.assertIsNotNone(disp0)
        self.assertEqual(win.combo_vectors.currentText(), "displacement")
        v0 = np.asarray(win._structure_cache["displacement"], dtype=float)
        self.assertNotIn("displacement", win._trajectory_frames[2])

        disp_prev = win.run_displacement_analysis(ref_mode="prev", mic=True)
        self.assertIsNotNone(disp_prev)
        v_prev = np.asarray(win._structure_cache["displacement"], dtype=float)
        self.assertFalse(np.allclose(v0, v_prev))

        # MSD computes cleanly (also test async background worker path #10)
        msd = win.run_msd_analysis(dt_fs=10.0)
        self.assertIsNotNone(msd)
        self.assertGreater(len(msd.time_ps), 1)
        bg_done: list[bool] = []
        win._run_analysis_task(
            "BG Test",
            lambda: 42,
            lambda val: bg_done.append(val == 42),
            async_run=True,
            force_async=True,
        )
        self.assertTrue(_wait(self.app, lambda: bool(bg_done)))

        # NEB Barrier computes ~0.85 eV, SVG includes circles + annotation + legend (#12), frame click jumps
        neb = win.run_neb_analysis()
        self.assertIsNotNone(neb)
        self.assertAlmostEqual(neb.forward_barrier, 0.85, delta=0.05)
        neb_svg = win.data_drawer.plot_widget.export_svg(self.tmp / "neb.svg").read_text(encoding="utf-8")
        self.assertIn("<circle", neb_svg)
        self.assertIn("Ea =", neb_svg)
        self.assertIn("Images", neb_svg)
        win.data_drawer.plot_widget.frame_clicked.emit(3)
        self.app.processEvents()
        self.assertEqual(win._trajectory_index, 3)

        # Frames CSV export
        csv_text = win._drawer_csv_text(FRAMES_TAB)
        self.assertIn("energy_eV", csv_text)
        self.assertEqual(len(csv_text.strip().splitlines()), 6)

    def test_tab_compare_stale_plot_clear_and_narrow_1024_width(self) -> None:
        win = self.win
        f1 = self.tmp / "a.xyz"
        f2 = self.tmp / "b.xyz"
        f1.write_text("2\n\nO 0 0 0\nH 0.96 0 0\n", encoding="utf-8")
        f2.write_text("2\n\nO 0 0 0\nH 1.16 0 0\n", encoding="utf-8")
        self._load(f1)
        win.apply_inspector_preset("md_trajectory", persist=False)
        win.reveal_module("analysis_plots")

        # Create a plot on Tab 0, then open f2 in Tab 1 -> old plot MUST be cleared (#5)
        win.run_cn_histogram()
        self.assertIsNotNone(win.data_drawer.plot_widget.spec)
        self.assertTrue(win.open_in_new_tab(str(f2)))
        self.assertTrue(_wait(self.app, lambda: len(win._doc_sessions) == 2 and win._last_loaded_structure_path == str(f2)))
        self.assertIsNone(win.data_drawer.plot_widget.spec)

        # Tab 0 must now appear in combo_compare_target (#2) and compare against Tab 0 works!
        win._sync_analysis_module_state()
        tab_items = [win.analysis_panel.combo_compare_target.itemData(i) for i in range(win.analysis_panel.combo_compare_target.count())]
        self.assertIn(0, tab_items)
        cmp_tab = win.run_document_compare(target=0, kabsch=False)
        self.assertIsNotNone(cmp_tab)
        self.assertAlmostEqual(cmp_tab.max_disp, 0.2, delta=1e-6)

        # File compare also works
        cmp_file = win.run_document_compare(target=str(f1), kabsch=False)
        self.assertIsNotNone(cmp_file)
        self.assertAlmostEqual(cmp_file.max_disp, 0.2, delta=1e-6)

        # Real 1024x768 width check: panel minimum width fits inside inspector viewport without horizontal overflow (#14)
        win.resize(1024, 768)
        scroll = win.reveal_module("analysis_plots")
        self.app.processEvents()
        self.assertIsNotNone(scroll)
        self.assertLessEqual(win.analysis_panel.minimumSizeHint().width(), scroll.viewport().width())

    def test_detached_plot_window_popout_brushing_and_cleanup(self) -> None:
        win = self.win
        self._load(CU_BULK)
        win.apply_inspector_preset("md_trajectory", persist=False)
        win.reveal_module("analysis_plots")
        self.app.processEvents()

        # 1. Pop out a-CNA plot via drawer button; brushing inside detached window selects atoms in main viewport
        win.run_acna_analysis(apply_color=False)
        self.assertTrue(win.data_drawer.btn_popout_plot.isEnabled())
        pw_dlg = win.open_plot_in_window()
        self.assertIsNotNone(pw_dlg)
        self.assertTrue(pw_dlg.isVisible())
        self.assertIn("Adaptive CNA", pw_dlg.windowTitle())

        pw_dlg.plot_widget.grab()
        self.app.processEvents()
        win._selected_atoms.clear()
        r0 = pw_dlg.plot_widget._bar_rects[0]
        pw_dlg.plot_widget.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, r0.center()))
        pw_dlg.plot_widget.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, r0.center()))
        self.app.processEvents()
        self.assertEqual(len(win._selected_atoms), len(win._structure_cache["symbols"]))

        # 2. Auto pop-out mode reuses live window without forcing drawer open + wheel zoom / drag pan / reset work!
        win.data_drawer.set_expanded(False)
        win.analysis_panel.chk_open_in_window.setChecked(True)
        win.run_rdf_analysis(r_max=5.0, n_bins=60)
        self.app.processEvents()
        self.assertFalse(win.data_drawer.expanded)
        self.assertIsNotNone(win._live_plot_window)
        self.assertIn("RDF", win._live_plot_window.windowTitle())
        self.assertEqual(len(win._plot_windows), 2)  # original popped-out a-CNA + live RDF window

        # Test interactive wheel zoom, drag pan, hover snap, and reset inside detached PlotWindow
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QWheelEvent

        rdf_pw = win._live_plot_window.plot_widget
        rdf_pw.grab()
        self.app.processEvents()
        center = rdf_pw._plot_rect.center()
        xspan0 = rdf_pw._x_bounds[1] - rdf_pw._x_bounds[0]
        we = QWheelEvent(
            center,
            center,
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        rdf_pw.wheelEvent(we)
        rdf_pw.grab()
        self.assertTrue(rdf_pw.is_zoomed)
        self.assertLess(rdf_pw._x_bounds[1] - rdf_pw._x_bounds[0], xspan0 * 0.9)
        x0_after_zoom = rdf_pw._x_bounds[0]

        # Drag pan shifts x_bounds
        rdf_pw.mousePressEvent(_mouse(QEvent.Type.MouseButtonPress, center))
        rdf_pw.mouseMoveEvent(_mouse(QEvent.Type.MouseMove, QPointF(center.x() + 40.0, center.y())))
        rdf_pw.mouseReleaseEvent(_mouse(QEvent.Type.MouseButtonRelease, QPointF(center.x() + 40.0, center.y())))
        rdf_pw.grab()
        self.assertNotAlmostEqual(rdf_pw._x_bounds[0], x0_after_zoom, places=4)

        # Double-click resets zoom/pan cleanly
        rdf_pw.mouseDoubleClickEvent(_mouse(QEvent.Type.MouseButtonDblClick, center))
        self.assertFalse(rdf_pw.is_zoomed)

        # Re-running updates the SAME live window (and restores if minimized) instead of spawning a 3rd window
        live_win = win._live_plot_window
        live_win.setWindowState(live_win.windowState() | Qt.WindowState.WindowMinimized)
        win.run_cn_histogram()
        self.app.processEvents()
        self.assertEqual(len(win._plot_windows), 2)
        self.assertIn("CN Histogram", win._live_plot_window.windowTitle())
        self.assertFalse(bool(win._live_plot_window.windowState() & Qt.WindowState.WindowMinimized))

        # 3. Closing live window via Esc triggers closeEvent -> closed -> _cleanup, and auto mode creates a new one
        from PySide6.QtCore import QCoreApplication
        from PySide6.QtGui import QKeyEvent

        live_win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        self.assertIsNone(win._live_plot_window)
        self.assertEqual(len(win._plot_windows), 1)
        win.run_rdf_analysis(r_max=5.0, n_bins=60)
        self.app.processEvents()
        self.assertIsNotNone(win._live_plot_window)
        self.assertEqual(len(win._plot_windows), 2)

        # 4. Stale guard on same-tab reload: detached NEB window from trajectory A must NOT scrub trajectory B (#1/#2)
        win.analysis_panel.chk_open_in_window.setChecked(False)
        self._load(NEB_XYZ)
        for k, fr in enumerate(win._unit_trajectory_frames):
            fr["energy"] = -100.0 + math.sin(math.pi * k / 4.0) * 0.85
        win._sync_analysis_module_state(force_summaries=True)
        win.run_neb_analysis()
        neb_win = win.open_plot_in_window()
        self.assertIsNotNone(neb_win)

        # Load a second multi-frame trajectory into the SAME tab (same Document object, new load_gen)
        traj2 = self.tmp / "traj2.xyz"
        traj2.write_text(
            "".join(f"2\n\nO 0 0 0\nH {0.96 + 0.05 * t:.3f} 0 0\n" for t in range(4)),
            encoding="utf-8",
        )
        self._load(traj2)
        self.assertEqual(win._trajectory_index, 0)
        neb_win.frame_clicked.emit(3)
        self.app.processEvents()
        self.assertEqual(win._trajectory_index, 0)  # Blocked by monotonic load_gen!

        # 5. Closing the main window via closeEvent closes all remaining detached PlotWindows
        win.close()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        self.assertEqual(len(win._plot_windows), 0)


if __name__ == "__main__":
    unittest.main()
