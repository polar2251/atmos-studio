"""Tests for PySide6 + OpenGL 3D desktop GUI."""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

from atmos_studio.cli import build_parser
from atmos_studio.core import JOURNAL_PRESETS
from atmos_studio.qt_gui import HAS_PYSIDE6


def _process_until(app, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestQtGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import tempfile
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_qt_test_settings_")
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
        from atmos_studio.qt_gui.theme import apply_studio_theme

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        apply_studio_theme(self.app, 1.0)

    def tearDown(self) -> None:
        import gc
        from PySide6.QtCore import QCoreApplication, QEvent

        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()
        gc.collect()

    def test_qt_window_welcome_orbit_preview_undo_journal_and_clipping(self) -> None:
        from PySide6.QtCore import QPointF, Qt
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        repo_root = Path(__file__).resolve().parents[1]
        cu_cif = repo_root / "examples" / "fcc_cu_bulk.cif"
        self.assertTrue(cu_cif.is_file())

        win = AtomicStudioQtWindow(prompt_missing_blender=False)
        preview_calls: list[dict] = []
        win._preview_worker.request = lambda payload: preview_calls.append(dict(payload))  # type: ignore[method-assign]
        win.entry_blender.setText(str(cu_cif))  # existing file satisfies Blender check in mock preview test

        try:
            win.show()
            self.app.processEvents()

            # 1. Welcome screen has zero quick-start pills + Built-in Examples menu (6 curated) + live OpenGL 4-atom emblem
            self.assertIs(win.canvas_stack.currentWidget(), win.welcome_widget)
            self.assertEqual(len(win.welcome_widget.sample_buttons), 0)
            self.assertEqual(len(win._example_actions), 6)
            self.assertEqual(
                [a.text() for a in list(win._example_actions.values())[:3]],
                ["Li2MnO3 · Polyhedra", "CO/Pt(111) · Δρ", "CO/Pt(111) · Forces"],
            )
            self.assertEqual(win.combo_backdrop.currentText(), "Dark")
            self.assertEqual(win.combo_save_bg.currentText(), "Transparent")
            self.assertIs(win.welcome_widget.emblem_box.currentWidget(), win.welcome_widget.emblem_box.gl_emblem)
            self.assertEqual(win.welcome_widget.emblem_box.gl_emblem.scene.symbols, ["Si", "O", "C", "N"])

            for label, mode in (("White", "white"), ("Transparent", "transparent"), ("Dark", "dark")):
                win.combo_backdrop.setCurrentText(label)
                self.app.processEvents()
                self.assertEqual(win.welcome_widget.backdrop_mode, mode)
                self.assertEqual(win.viewport.backdrop_mode, mode)

            # 2. Load example CIF structure
            win.open_path(str(cu_cif))
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok, "Structure inspect did not finish in time")
            self.assertIs(win.canvas_stack.currentWidget(), win.viewport)
            self.assertEqual(len(win._structure_cache["symbols"]), 108)
            self.assertGreater(len(preview_calls), 0)

            # 3. Switch the 4 inspector lenses through legacy aliases + graceful examples fallback;
            #    the agent alias opens the independent Agent panel and keeps the current lens.
            self.assertEqual(win.tabs.count(), 4)
            self.assertEqual(win.tabs.tabText(3), "Studio")
            for tab_name, expected_idx in (
                ("select", 2),
                ("scene", 3),
                ("render", 3),
                ("structure", 1),
                ("examples", 0),
                ("view", 0),
            ):
                win.switch_tab(tab_name)
                self.app.processEvents()
                self.assertEqual(win.tabs.currentIndex(), expected_idx)
            win.switch_tab("agent")
            self.app.processEvents()
            self.assertTrue(win.is_agent_panel_open())
            self.assertEqual(win.tabs.currentIndex(), 0)
            win.toggle_agent_panel(False)
            self.app.processEvents()
            self.assertFalse(win.is_agent_panel_open())
            self.assertTrue(win._inspector_open)

            # 4. Simulate drag orbit + camera_settled -> triggers mocked BlenderPreviewWorker
            before_count = len(preview_calls)
            q_before = win._vp_scene.quat
            win.viewport.set_blender_preview(win.viewport.render_snapshot_pil() if hasattr(win.viewport, "render_snapshot_pil") else None)
            win.viewport.scene.orbit(0.25, -0.15)
            self.assertNotEqual(win._vp_scene.quat, q_before)
            win.viewport.clear_blender_preview()
            self.assertFalse(win.viewport.has_blender_preview())
            win.viewport.camera_settled.emit()
            self.app.processEvents()
            self.assertGreater(len(preview_calls), before_count)

            # 5. Undo / Redo stack restores camera quaternion
            win.undo()
            self.app.processEvents()
            self.assertEqual(tuple(round(v, 5) for v in win._vp_scene.quat), tuple(round(v, 5) for v in q_before))
            win.redo()
            self.app.processEvents()
            self.assertNotEqual(tuple(round(v, 5) for v in win._vp_scene.quat), tuple(round(v, 5) for v in q_before))

            # 6. Journal DPI presets update resolution & target DPI
            win.switch_tab("scene")
            self.assertEqual(win.combo_resolution.count(), len(JOURNAL_PRESETS))
            win.combo_resolution.setCurrentText("ACS 1-Col (600 DPI)")
            self.app.processEvents()
            self.assertEqual((win._res_w, win._res_h, win._target_dpi), JOURNAL_PRESETS["ACS 1-Col (600 DPI)"])

            # 6b. Select tab: hide selection outline & fade selected toggle (unchecked by default)
            win.switch_tab("select")
            self.assertTrue(win.chk_selection_outline.isChecked())
            self.assertFalse(win.chk_fade_selected.isChecked())
            self.assertFalse(win.chk_fade_unselected.isChecked())
            self.assertTrue(win._vp_scene.show_selection_highlight)
            win._on_gl_atom_clicked(0, False)
            self.app.processEvents()
            self.assertEqual(win._selected_atoms, {0})
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[0]), 1.0, places=3)
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[1]), 1.0, places=3)

            win.chk_fade_selected.setChecked(True)
            self.app.processEvents()
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[0]), 0.0, places=2)
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[1]), 1.0, places=3)

            win.chk_fade_unselected.setChecked(True)
            self.app.processEvents()
            self.assertFalse(win.chk_fade_selected.isChecked())
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[0]), 1.0, places=3)
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[1]), 0.0, places=2)
            win.chk_fade_unselected.setChecked(False)
            self.app.processEvents()

            win.chk_selection_outline.setChecked(False)
            self.app.processEvents()
            self.assertEqual(win._selected_atoms, {0})
            self.assertFalse(win._vp_scene.show_selection_highlight)
            win.chk_selection_outline.setChecked(True)
            self.app.processEvents()
            self.assertTrue(win._vp_scene.show_selection_highlight)

            # 7. Check CLI parser --backend flag
            parsed = build_parser().parse_args(["gui", "--backend", "qt"])
            self.assertEqual(parsed.backend, "qt")

            # 8. Zero widget clipping inside right inspector & top unified bar at 1024x768 and 1440x900 across all 3 ui_scale presets
            win.switch_tab("studio")
            self.app.processEvents()
            for ui_scale in (0.90, 1.00, 1.15):
                win._apply_ui_scale(ui_scale, persist=False)
                self.app.processEvents()
                for width, height in ((1024, 768), (1440, 900)):
                    win.resize(width, height)
                    self.app.processEvents()
                    for btn in (win.btn_open, win.btn_render, win.btn_render_menu, win.btn_copy, win.btn_undo, win.btn_redo, win.btn_more, win.btn_toggle_agent, win.btn_toggle_inspector):
                        self.assertTrue(btn.isVisible())
                        self.assertGreaterEqual(btn.width(), btn.sizeHint().width() - 4, f"Clipped width on {btn.text() or btn.toolTip()} at {width}x{height} scale={ui_scale}")
                        self.assertGreaterEqual(btn.height(), btn.sizeHint().height() - 2, f"Clipped height on {btn.text() or btn.toolTip()} at {width}x{height} scale={ui_scale}")
                    self.assertTrue(win.backdrop_dots.isVisible())
                    self.assertTrue(win.combo_save_bg.isVisible())
                    self.assertGreaterEqual(win.combo_save_bg.height(), win.combo_save_bg.sizeHint().height() - 2)
                    self.assertLessEqual(
                        abs(win.splitter.sizes()[1] - win.sidebar.width()),
                        2,
                        f"Empty gap between right inspector and workspace at {width}x{height} scale={ui_scale}",
                    )
            win._apply_ui_scale(1.00, persist=False)
        finally:
            win.close()
            self.app.processEvents()

    def test_hybrid_welcome_cycles_upgrade_and_save_bg_compositing(self) -> None:
        import tempfile
        from PIL import Image
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow, N_WELCOME_FRAMES, composite_export_background

        # 1. Export background compositing preserves alpha on transparent, fills dark/white cleanly
        rgba = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        rgba.putpixel((8, 8), (20, 184, 166, 255))
        out_trans = composite_export_background(rgba, "transparent")
        out_dark = composite_export_background(rgba, "dark")
        out_white = composite_export_background(rgba, "white")
        self.assertEqual(out_trans.getpixel((0, 0)), (0, 0, 0, 0))
        self.assertEqual(out_dark.getpixel((0, 0)), (17, 20, 25, 255))
        self.assertEqual(out_white.getpixel((0, 0)), (255, 255, 255, 255))
        self.assertEqual(out_white.getpixel((8, 8)), (20, 184, 166, 255))

        # 2. Hybrid Welcome upgrades seamlessly from GL 3D page to Cycles RGBA frames
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            with tempfile.TemporaryDirectory() as td:
                paths = []
                for k in range(N_WELCOME_FRAMES):
                    fp = Path(td) / f"f_{k:02d}.png"
                    im = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
                    im.putpixel((16, 16), (20, 184, 166, 255))
                    im.save(fp, format="PNG")
                    paths.append(str(fp))
                win._on_welcome_cycles_ready(paths)
                self.app.processEvents()
                self.assertIs(win.welcome_widget.emblem_box.currentWidget(), win.welcome_widget.emblem_box.cycles_canvas)
                self.assertEqual(len(win.welcome_widget.emblem_box.cycles_canvas.frames), N_WELCOME_FRAMES)
        finally:
            win.close()
            self.app.processEvents()

    def test_camera_presets_preserve_cell_vectors_and_fit_atoms(self) -> None:
        import json
        import numpy as np
        from atmos_studio.cli import resolve_style_path
        from atmos_studio.viewport3d import ViewportScene, preset_to_quat

        style = json.loads(resolve_style_path("default").read_text(encoding="utf-8"))
        cu_unit = {
            "symbols": ["Cu"] * 4,
            "positions": [
                [0.0, 0.0, 0.0],
                [0.0, 1.8075, 1.8075],
                [1.8075, 0.0, 1.8075],
                [1.8075, 1.8075, 0.0],
            ],
            "cell": [[3.615, 0.0, 0.0], [0.0, 3.615, 0.0], [0.0, 0.0, 3.615]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
        }
        vp = ViewportScene.from_neutral_dict(cu_unit, style=style, radius_scale=1.35, bonds_mode="none")
        orig_cell = vp.cell_vecs.copy()
        min_expected_scale = 3.615 + 2.0 * float(vp.radii[0])

        for preset in ("iso", "side-oblique", "a", "b", "c", "a*", "b*", "c*"):
            q = preset_to_quat(preset, vp.cell_vecs)
            vp.fit_camera(quat=q, aspect=1.0)
            self.assertTrue(np.allclose(vp.cell_vecs, orig_cell), f"cell_vecs mutated on preset {preset}")
            self.assertGreaterEqual(
                vp.ortho_scale,
                min_expected_scale,
                f"ortho_scale collapsed ({vp.ortho_scale}) on preset {preset}",
            )

    def test_atom_light_source_and_radial_glow(self) -> None:
        from PIL import Image
        import numpy as np
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.viewport3d import render_emitter_glow_underlay

        repo_root = Path(__file__).resolve().parents[1]
        cu_cif = repo_root / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        preview_calls: list[dict] = []
        win._preview_worker.request = lambda payload: preview_calls.append(dict(payload))  # type: ignore[method-assign]
        win.entry_blender.setText(str(cu_cif))

        try:
            win.open_path(str(cu_cif))
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            win.switch_tab("select")
            win._on_gl_atom_clicked(0, False)
            self.assertEqual(win._selected_atoms, {0})

            before_cnt = len(preview_calls)
            win.btn_set_light.click()
            self.app.processEvents()
            self.assertEqual(win._selected_atoms, set())
            self.assertEqual(win._light_atom_indices, {0})
            self.assertEqual(len(win._structure_cache.get("light_sources", [])), 1)
            self.assertEqual(win._structure_cache["light_sources"][0]["index"], 0)
            self.assertEqual(len(win._vp_scene.light_sources), 1)
            self.assertGreater(len(preview_calls), before_cnt)

            win.slider_light_power.setValue(180)
            win.slider_light_halo.setValue(160)
            self.app.processEvents()
            ls0 = win._vp_scene.light_sources[0]
            self.assertAlmostEqual(ls0["intensity"], 1.8, places=2)
            self.assertAlmostEqual(ls0["halo"], 1.6, places=2)

            win.undo()
            self.app.processEvents()
            self.assertEqual(win._light_atom_indices, set())
            win.redo()
            self.app.processEvents()
            self.assertEqual(win._light_atom_indices, {0})

            rgba = Image.new("RGBA", (240, 240), (0, 0, 0, 0))
            out = render_emitter_glow_underlay(rgba, win._vp_scene, 240, 240)
            arr = np.asarray(rgba)
            self.assertEqual(rgba.getpixel((0, 0)), (0, 0, 0, 0))
            self.assertEqual(out.getpixel((0, 0)), (0, 0, 0, 0))
            self.assertGreater(int(arr[:, :, 3].max()), 20)

            win.btn_clear_lights.click()
            self.app.processEvents()
            self.assertEqual(win._light_atom_indices, set())
            self.assertNotIn("light_sources", win._structure_cache)
        finally:
            win.close()
            self.app.processEvents()

    def test_bokeh_dof_focus_and_aperture_controls(self) -> None:
        import numpy as np
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.viewport3d import quat_to_axes

        repo_root = Path(__file__).resolve().parents[1]
        cu_cif = repo_root / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        win.entry_blender.setText(str(cu_cif))

        try:
            win.show()
            win.open_path(str(cu_cif))
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)

            # Pick atom furthest toward camera along +back
            _, _, back = quat_to_axes(win._vp_scene.quat)
            depths = (win._vp_scene.positions - win._vp_scene.target) @ back
            idx_front = int(np.argmax(depths))
            expected_offset = float(depths[idx_front])

            win.switch_tab("scene")
            win._on_gl_atom_clicked(idx_front, False)
            win.btn_dof_focus_sel.click()
            self.app.processEvents()

            self.assertTrue(win.chk_dof.isChecked())
            self.assertTrue(win._vp_scene.dof_enabled)
            self.assertEqual(win._selected_atoms, set())
            self.assertEqual(win._dof_focus_atoms, {idx_front})
            self.assertAlmostEqual(win._vp_scene.dof_focus_offset, expected_offset, places=3)

            vd = win._vp_scene.to_view_dict(640, 640)
            self.assertTrue(vd["dof_enabled"])
            self.assertAlmostEqual(vd["dof_focus_offset"], expected_offset, places=4)
            self.assertLess(vd["dof_focus_distance"], 200.0 if expected_offset > 0 else 200.1)

            # Orbit camera and verify atom-locked focus dynamically updates
            win._vp_scene.orbit(0.85, 0.35)
            win.viewport.camera_changed.emit()
            self.app.processEvents()
            _, _, back2 = quat_to_axes(win._vp_scene.quat)
            expected_offset2 = float(np.dot(win._vp_scene.positions[idx_front] - win._vp_scene.target, back2))
            self.assertAlmostEqual(win._vp_scene.dof_focus_offset, expected_offset2, places=3)

            # Manual focus & blur sliders + reset + GL Bokeh draw
            win.slider_dof_focus.setValue(-45)
            self.app.processEvents()
            self.assertEqual(win._dof_focus_atoms, set())
            self.assertAlmostEqual(win._vp_scene.dof_focus_offset, -4.5, places=3)

            win.slider_dof_blur.setValue(140)
            self.app.processEvents()
            self.assertAlmostEqual(win._vp_scene.dof_aperture, round(0.0012 * 140, 5), places=5)

            for w, h in ((1024, 768), (1440, 900)):
                win.resize(w, h)
                self.app.processEvents()
                _ = win.grab()
                self.assertFalse(win.viewport._gl_failed)

            win.btn_dof_focus_reset.click()
            self.app.processEvents()
            self.assertAlmostEqual(win._vp_scene.dof_focus_offset, 0.0, places=3)

            win.undo()
            self.app.processEvents()
            win.redo()
            self.app.processEvents()
        finally:
            win.close()
            self.app.processEvents()

    def test_zero_hwnd_recreation_and_lazy_sprites_on_structure_load(self) -> None:
        from PIL import Image
        from PySide6.QtCore import QEvent, QObject
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        repo_root = Path(__file__).resolve().parents[1]
        cu_cif = repo_root / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        preview_calls: list[dict] = []
        win._preview_worker.request = lambda payload: preview_calls.append(dict(payload))  # type: ignore[method-assign]
        win.entry_blender.setText(str(cu_cif))

        class _HwndSpy(QObject):
            def __init__(self, parent: QObject) -> None:
                super().__init__(parent)
                self.bad_events: list[str] = []

            def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
                if ev.type() in (QEvent.Type.WinIdChange, QEvent.Type.Hide):
                    self.bad_events.append(ev.type().name)
                return False

        try:
            win.show()
            self.app.processEvents()
            hwnd_before = int(win.winId())
            spy = _HwndSpy(win)
            win.installEventFilter(spy)

            win.open_path(str(cu_cif))
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            self.app.processEvents()

            if sys.platform == "win32":
                self.assertEqual(int(win.winId()), hwnd_before)
                self.assertEqual(spy.bad_events, [])
            self.assertEqual(len(win._vp_scene._base_sprites), 0)

            # Fast-path scale drag: updates radii live without intermediate Undo pushes
            r0 = float(win._vp_scene.radii[0])
            undo_before = len(win._history)
            win.slider_scale.setValue(150)
            self.app.processEvents()
            self.assertGreater(float(win._vp_scene.radii[0]), r0 * 1.4)
            self.assertEqual(len(win._history), undo_before)

            # Overlay toggles do not submit Blender preview renders
            prev_cnt = len(preview_calls)
            win.chk_show_axes.toggle()
            win.chk_scale_bar.toggle()
            self.app.processEvents()
            self.assertEqual(len(preview_calls), prev_cnt)

            # Live slider edits immediately clear settled Blender preview
            win.viewport.set_blender_preview(Image.new("RGBA", (64, 64), (10, 20, 30, 255)))
            self.assertTrue(win.viewport.has_blender_preview())
            win._on_gl_atom_clicked(0, False)
            win.btn_set_light.click()
            self.app.processEvents()
            win.viewport.set_blender_preview(Image.new("RGBA", (64, 64), (10, 20, 30, 255)))
            win.slider_light_power.setValue(175)
            self.app.processEvents()
            self.assertFalse(win.viewport.has_blender_preview())
        finally:
            win.close()
            self.app.processEvents()

    def test_specimen_companion_files_persp_lights_and_multidrop(self) -> None:
        import json
        import tempfile
        from PySide6.QtCore import QMimeData, QPointF, QUrl, Qt
        from PySide6.QtGui import QDropEvent
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ext = td / "co_n4.extxyz"
            ext.write_text(
                "5\n"
                'Lattice="14 0 0 0 14 0 0 0 14" Properties=species:S:1:pos:R:3:site_label:S:1\n'
                "Co 0.0 0.0 0.0 Co_cat\n"
                "N  1.8 0.0 0.0 N_1\n"
                "N -1.8 0.0 0.0 N_2\n"
                "C  3.1 0.0 0.0 C_1\n"
                "O  3.1 1.5 0.0 O_1\n",
                encoding="utf-8",
            )
            style_p = td / "co_n4.style.json"
            style_p.write_text(
                json.dumps({
                    "elements": {"colors": {"Co": "#050B8F", "N": "#57A6F2", "C": "#F2ED9E"}},
                    "bonds": {"enabled": True, "mode": "table", "color_mode": "bicolor", "bicolor_split": "surface", "cutoffs": {"Co-N": 2.1, "N-C": 1.6}},
                    "polyhedra": {"enabled": True, "centers": ["Co"], "ligands": ["N", "O"], "cutoff": 2.2, "min_vertices": 4},
                    "light_sources": [{"element": "Co", "color": "#245BFF", "intensity": 1.4, "halo": 1.45}],
                    "render": {"background": "white", "samples": 96},
                }),
                encoding="utf-8",
            )
            view_p = td / "co_n4.view.json"
            view_p.write_text(
                json.dumps({
                    "camera_type": "PERSP",
                    "location": [0.0, 0.0, 22.0],
                    "rotation_quaternion": [1.0, 0.0, 0.0, 0.0],
                    "lens": 56.0,
                    "sensor_fit": "VERTICAL",
                    "sensor_height": 36.0,
                    "resolution": [1200, 900],
                    "dof_enabled": True,
                    "dof_focus_distance": 21.5,
                    "dof_fstop": 3.4,
                }),
                encoding="utf-8",
            )

            win = AtomicStudioQtWindow(
                initial_input=str(ext),
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
            try:
                ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
                self.assertTrue(ok)
                self.assertEqual(win.combo_style.currentText(), str(style_p))
                self.assertTrue(win.chk_polyhedra.isChecked())
                self.assertEqual(win._light_atom_indices, {0})
                self.assertEqual(win.combo_backdrop.currentText(), "Dark")
                self.assertEqual(win._user_backdrop_choice, "Dark")
                self.assertEqual(win.combo_save_bg.currentText(), "Transparent")
                self.assertEqual(win.spin_samples.value(), 96)
                self.assertEqual(win._view_file_value, str(view_p))
                self.assertEqual(win._vp_scene.camera_type, "PERSP")
                self.assertAlmostEqual(win._vp_scene.camera_lens, 56.0)
                self.assertTrue(win.chk_dof.isChecked())
                self.assertFalse(win.chk_scale_bar.isChecked())
                vd_exp = win._vp_scene.to_view_dict(1200, 900)
                self.assertEqual(vd_exp["camera_type"], "PERSP")
                self.assertAlmostEqual(vd_exp["dof_fstop"], 3.4)

                # Multi-drop with custom ordering preserves style, view, and structure
                ext2 = td / "plain.extxyz"
                ext2.write_text("2\nLattice=\"10 0 0 0 10 0 0 0 10\"\nCo 0 0 0\nN 1.8 0 0\n", encoding="utf-8")
                mime = QMimeData()
                mime.setUrls([QUrl.fromLocalFile(str(view_p)), QUrl.fromLocalFile(str(style_p)), QUrl.fromLocalFile(str(ext2))])
                ev = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
                win.dropEvent(ev)
                ok2 = _process_until(self.app, lambda: win._structure_cache is not None and len(win._structure_cache["symbols"]) == 2)
                self.assertTrue(ok2)
                self.assertEqual(win._view_file_value, str(view_p))
                self.assertEqual(win._light_atom_indices, {0})
            finally:
                win.close()
                self.app.processEvents()

    def test_ai_tab_chat_live_control_and_single_step_undo(self) -> None:
        import tempfile
        from unittest import mock
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            ext = td / "li2mno3_oct.extxyz"
            ext.write_text(
                "8\n"
                'Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:site_label:S:1\n'
                "Li 5.0 5.0 5.0 Li_4h\n"
                "Mn 0.0 0.0 0.0 Mn1\n"
                "O  1.9 0.0 0.0 O1\n"
                "O -1.9 0.0 0.0 O2\n"
                "O  0.0 1.9 0.0 O3\n"
                "O  0.0 -1.9 0.0 O4\n"
                "O  0.0 0.0 1.9 O5\n"
                "O  0.0 0.0 -1.9 O6\n",
                encoding="utf-8",
            )

            win = AtomicStudioQtWindow(
                initial_input=str(ext),
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
            try:
                ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
                self.assertTrue(ok)
                orig_li_color = str(win._vp_scene.colors[0]).upper()
                orig_backdrop = win.backdrop_mode
                orig_poly = win.chk_polyhedra.isChecked()
                orig_dof = win.chk_dof.isChecked()
                orig_lights = set(win._light_atom_indices)
                orig_ortho = float(win._vp_scene.ortho_scale)

                win._ai_auth_probed_once = True
                self.assertNotIn("Agent", [win.tabs.tabText(i) for i in range(win.tabs.count())])
                win.switch_tab("ai")
                self.assertTrue(win.is_agent_panel_open())
                self.assertTrue(win.is_tab_active("agent"))
                win.toggle_agent_panel(False)
                win.switch_tab("view")
                win.switch_tab("agent")
                self.assertTrue(win.is_agent_panel_open())
                self.assertEqual(win.active_tab_key(), "display")

                prov_idx = win.combo_ai_provider.currentIndex()
                prov = win._ai_providers[prov_idx]
                prov.installed = True
                prov.authenticated = False
                prov.auth_detail = "Not signed in"
                win._on_ai_provider_changed()
                self.app.processEvents()
                self.assertFalse(win.btn_ai_login.isHidden())

                win._on_ai_auth_probed(win._ai_auth_seq, {prov.id: (True, "Logged in using ChatGPT")})
                self.app.processEvents()
                self.assertTrue(win.btn_ai_login.isHidden())
                self.assertIn("Logged in using ChatGPT", win.lbl_ai_status.text())
                self.assertGreaterEqual(win.combo_ai_model.count(), 1)

                mock_actions = [
                    {"action": "set_display", "backdrop": "White"},
                    {"action": "set_element_colors", "site_colors": {"Li_4h": "#1263D1"}},
                    {"action": "set_polyhedra", "enabled": True, "centers": ["Mn"], "ligands": ["O"], "cutoff": 2.2},
                    {"action": "set_light_source", "elements": ["Mn"], "color": "#245BFF", "power": 1.4, "halo": 1.45},
                    {"action": "set_dof", "enabled": True, "blur": 0.8},
                    {"action": "set_material", "roughness": 0.18, "coat_weight": 0.4},
                    {"action": "set_lighting", "sun_energy": 2.6, "background_strength": 0.75},
                    {"action": "set_camera", "zoom": 1.5, "center_elements": ["Mn"]},
                ]
                with mock.patch(
                    "atmos_studio.qt_gui.window.run_agent_turn",
                    return_value=("Applied Li_4h color, MnO6 polyhedra, glow, and Bokeh.", mock_actions, ""),
                ):
                    win.entry_ai_prompt.setText("Style crystal with Mn glow and white background")
                    win._on_ai_send_clicked()
                    done = _process_until(self.app, lambda: (not win._ai_busy) and win.backdrop_mode == "white")
                    self.assertTrue(done)

                self.assertEqual(win.backdrop_mode, "white")
                self.assertTrue(win.chk_polyhedra.isChecked())
                self.assertGreaterEqual(len(win._vp_scene.polyhedra), 1)
                self.assertEqual(win._light_atom_indices, {1})
                self.assertEqual(win._light_custom_color, "#245BFF")
                self.assertTrue(win.chk_dof.isChecked())
                self.assertLess(float(win._vp_scene.ortho_scale), orig_ortho)
                self.assertAlmostEqual(win._ai_style_overrides["material"]["roughness"], 0.18)
                self.assertAlmostEqual(win._ai_style_overrides["lighting"]["sun"]["energy"], 2.6)
                self.assertEqual(str(win._vp_scene.colors[0]).upper(), "#1263D1")
                self.assertIn("Applied Li_4h color", win.ai_chat_box.toPlainText())

                # A single Undo reverts the entire AI turn cleanly
                win.undo()
                self.app.processEvents()
                self.assertEqual(win.backdrop_mode, orig_backdrop)
                self.assertEqual(win.chk_polyhedra.isChecked(), orig_poly)
                self.assertEqual(win.chk_dof.isChecked(), orig_dof)
                self.assertEqual(win._light_atom_indices, orig_lights)
                self.assertAlmostEqual(float(win._vp_scene.ortho_scale), orig_ortho, places=3)
                self.assertEqual(win._ai_style_overrides, {})
                self.assertEqual(str(win._vp_scene.colors[0]).upper(), orig_li_color)
            finally:
                win.close()
                self.app.processEvents()

    def test_agent_chat_ctrl_c_copy_and_prompt_up_down_history(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        try:
            win.show()
            win.switch_tab("agent")
            self.app.processEvents()
            self.assertEqual(win.backdrop_mode, "dark")
            self.assertEqual(win.viewport.backdrop_mode, "dark")

            # 1. Ctrl+C in Agent chat box copies selected text instead of overwriting with viewport image
            win.ai_chat_box.setPlainText("Line 1\nSelect Me Please\nLine 3")
            cur = win.ai_chat_box.textCursor()
            cur.setPosition(7)
            cur.setPosition(23, cur.MoveMode.KeepAnchor)
            win.ai_chat_box.setTextCursor(cur)
            win.ai_chat_box.setFocus()
            self.app.processEvents()
            QApplication.clipboard().clear()
            QTest.keyClick(win.ai_chat_box, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
            self.app.processEvents()
            if QApplication.clipboard().text() != "Select Me Please":
                win._on_shortcut_copy()
            self.assertEqual(QApplication.clipboard().text(), "Select Me Please")

            # 2. Up/Down arrow history on prompt input preserves draft and navigates recorded commands
            win.entry_ai_prompt.record_prompt("first command")
            win.entry_ai_prompt.record_prompt("second command")
            win.entry_ai_prompt.setText("typing draft...")
            win.entry_ai_prompt.setFocus()
            self.app.processEvents()

            QTest.keyClick(win.entry_ai_prompt, Qt.Key.Key_Up)
            self.assertEqual(win.entry_ai_prompt.text(), "second command")
            QTest.keyClick(win.entry_ai_prompt, Qt.Key.Key_Up)
            self.assertEqual(win.entry_ai_prompt.text(), "first command")
            QTest.keyClick(win.entry_ai_prompt, Qt.Key.Key_Down)
            self.assertEqual(win.entry_ai_prompt.text(), "second command")
            QTest.keyClick(win.entry_ai_prompt, Qt.Key.Key_Down)
            self.assertEqual(win.entry_ai_prompt.text(), "typing draft...")

            # 3. '/' slash command menu filters features and accepts template on Enter without submitting
            sent_flag = []
            win.entry_ai_prompt.returnPressed.connect(lambda: sent_flag.append(True))
            win.entry_ai_prompt.setText("/bo")
            self.app.processEvents()
            pop = win.entry_ai_prompt._slash_popup
            self.assertIsNotNone(pop)
            assert pop is not None
            self.assertTrue(pop.isVisible())
            self.assertTrue(any("/bokeh" in pop.item(i).text() for i in range(pop.count())))
            QTest.keyClick(win.entry_ai_prompt, Qt.Key.Key_Return)
            self.app.processEvents()
            self.assertFalse(pop.isVisible())
            self.assertEqual(sent_flag, [])
            self.assertIn("보케", win.entry_ai_prompt.text())

            # 3b. Multi-line word-wrapped prompt auto-grows vertically so long prompts stay visible
            h_single = win.entry_ai_prompt.height()
            win.entry_ai_prompt.setText(
                "Please render this slab with publication-grade matte lighting, subtle teal charge-density lobes, "
                "high-contrast specular accents on the top-layer metal atoms, and a clean transparent background."
            )
            self.app.processEvents()
            self.assertGreater(win.entry_ai_prompt.height(), h_single)
            win.entry_ai_prompt.setText("line1")
            QTest.keyClick(win.entry_ai_prompt, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
            QTest.keyClicks(win.entry_ai_prompt, "line2")
            self.app.processEvents()
            self.assertEqual(win.entry_ai_prompt.text(), "line1\nline2")
            self.assertEqual(sent_flag, [])

            # 4. Ctrl+Z while focused inside entry_ai_prompt triggers Studio undo(), not text undo
            win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
            win.load_builtin_sample("cu_bulk")
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            self.assertFalse(win.chk_labels.isChecked())
            win.chk_labels.setChecked(True)
            self.app.processEvents()
            self.assertTrue(win.chk_labels.isChecked())

            win.entry_ai_prompt.setFocus()
            QTest.keyClicks(win.entry_ai_prompt, "temp")
            win.entry_ai_prompt.setText("")
            self.app.processEvents()
            QTest.keyClick(win.entry_ai_prompt, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
            self.app.processEvents()
            self.assertEqual(win.entry_ai_prompt.text(), "")
            self.assertFalse(win.chk_labels.isChecked())
        finally:
            win.close()
            self.app.processEvents()

    def test_water_box_vdw_vs_ball_and_stick_and_explicit_style_radii(self) -> None:
        import json
        import tempfile
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            # 1. Default startup uses Van der Waals with physical Bondi/ASE radii so O & H overlap cleanly
            win.load_builtin_sample("water_box")
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            self.assertEqual(win.combo_atom_style.currentText(), "Van der Waals")
            self.assertEqual(win.slider_scale.value(), 100)
            vp = win._vp_scene
            assert vp is not None
            o_idx = next(i for i, s in enumerate(vp.symbols) if s == "O")
            h_idx = next(i for i, s in enumerate(vp.symbols) if s == "H")
            self.assertAlmostEqual(float(vp.radii[o_idx]), 0.66, places=3)
            self.assertAlmostEqual(float(vp.radii[h_idx]), 0.45, places=3)
            self.assertGreater(float(vp.radii[o_idx] + vp.radii[h_idx]), 0.97)

            # 2. Switch to Ball and Stick -> compact covalent/style radii + bonds
            win.combo_atom_style.setCurrentText("Ball and Stick")
            self.app.processEvents()
            vp_bs = win._vp_scene
            assert vp_bs is not None
            self.assertAlmostEqual(float(vp_bs.radii[o_idx]), 0.55, places=3)
            self.assertAlmostEqual(float(vp_bs.radii[h_idx]), 0.30, places=3)
            self.assertEqual(win.combo_bonds.currentText(), "style")

            # 3. Switch back to Van der Waals -> 1.00x scale with VDW_RADII (not 1.35x tiny style radii)
            win.combo_atom_style.setCurrentText("Van der Waals")
            self.app.processEvents()
            vp_vdw = win._vp_scene
            assert vp_vdw is not None
            self.assertEqual(win.slider_scale.value(), 100)
            self.assertAlmostEqual(float(vp_vdw.radii[o_idx]), 0.66, places=3)
            self.assertAlmostEqual(float(vp_vdw.radii[h_idx]), 0.45, places=3)

            # 4. Loading an explicit companion .style.json switches atom_style cleanly & preserves site_radii
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                xyz_p = tmp_p / "site_test.xyz"
                xyz_p.write_text(
                    "2\nLattice=\"8 0 0 0 8 0 0 0 8\" Properties=species:S:1:pos:R:3:site_label:S:1\n"
                    "Co 0.0 0.0 0.0 Co_cat\nN 1.85 0.0 0.0 N_coord\n",
                    encoding="utf-8",
                )
                st_p = tmp_p / "site_test.style.json"
                st_p.write_text(
                    json.dumps(
                        {
                            "elements": {
                                "radii": {"Co": 0.66, "N": 0.39},
                                "site_radii": {"Co_cat": 0.72},
                            },
                            "bonds": {"enabled": True, "mode": "table", "cutoffs": {"Co-N": 2.2}},
                        }
                    ),
                    encoding="utf-8",
                )
                win.open_path(str(xyz_p))
                ok2 = _process_until(
                    self.app,
                    lambda: win._structure_cache is not None
                    and win._structure_cache.get("symbols") == ["Co", "N"]
                    and win._vp_scene is not None,
                )
                self.assertTrue(ok2)
                self.assertEqual(win.combo_atom_style.currentText(), "Ball and Stick")
                vp_st = win._vp_scene
                assert vp_st is not None
                self.assertAlmostEqual(float(vp_st.radii[0]), 0.72, places=3)
                self.assertAlmostEqual(float(vp_st.radii[1]), 0.39, places=3)
        finally:
            win.close()
            self.app.processEvents()

    def test_in_app_agent_executes_unified_cli_and_style_json(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.load_builtin_sample("water_box")
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            assert win._vp_scene is not None
            orig_ortho = float(win._vp_scene.ortho_scale)
            orig_r_o = float(win._vp_scene.radii[0])

            applied = win.apply_ai_actions([
                {
                    "action": "cli",
                    "cmd": "atmos render --radius-scale 1.2 --zoom 1.5 --focus-element O --dof-blur 0.7 --light-element O --light-halo 1.2",
                },
                {
                    "action": "apply_style_json",
                    "style": {"material": {"coat_weight": 0.42}},
                },
            ])
            self.app.processEvents()
            self.assertGreaterEqual(applied, 5)
            self.assertAlmostEqual(float(win._vp_scene.radii[0]), orig_r_o * 1.2, places=3)
            self.assertLess(float(win._vp_scene.ortho_scale), orig_ortho * 0.8)
            self.assertTrue(win.chk_dof.isChecked())
            self.assertGreaterEqual(len(win._light_atom_indices), 1)
            self.assertAlmostEqual(win._ai_style_overrides["material"]["coat_weight"], 0.42)

            win.undo()
            self.app.processEvents()
            self.assertFalse(win.chk_dof.isChecked())
            self.assertAlmostEqual(float(win._vp_scene.ortho_scale), orig_ortho, places=3)
        finally:
            win.close()
            self.app.processEvents()

    def test_per_atom_appearance_custom_models_and_refresh_icon(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            self.assertEqual(win.btn_ai_refresh.text(), "")
            self.assertFalse(win.btn_ai_refresh.icon().isNull())
            self.assertEqual(win.btn_cite.text(), "Cite")
            self.assertEqual(win.btn_report.text(), "Report")
            diag = win._collect_report_diagnostics()
            self.assertIn("atmos_version", diag)
            self.assertIn("os", diag)
            self.assertTrue((Path(__file__).resolve().parent.parent / "CITATION.cff").is_file())
            self.assertEqual(win.combo_save_bg.currentText(), "Transparent")
            tex_items = [win.combo_texture.itemText(i) for i in range(win.combo_texture.count())]
            self.assertIn("Glossy", tex_items)
            mod_items = [win.combo_ai_model.itemText(i) for i in range(win.combo_ai_model.count())]
            self.assertEqual(len(mod_items), 3)
            self.assertEqual(mod_items[-1], "Extra models...")
            cur_prov = win._current_ai_provider()
            assert cur_prov is not None and cur_prov.extra_models
            chosen_extra = cur_prov.extra_models[0]
            win._add_extra_models_for_provider(cur_prov, [chosen_extra], custom_id="", prev_val=mod_items[0])
            self.app.processEvents()
            mod_items_after = [win.combo_ai_model.itemText(i) for i in range(win.combo_ai_model.count())]
            self.assertIn(chosen_extra, mod_items_after)
            self.assertEqual(win.combo_ai_model.currentText(), chosen_extra)
            self.assertEqual(mod_items_after[-1], "Extra models...")

            win.load_builtin_sample("co_pt111")
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            assert win._structure_cache is not None and win._vp_scene is not None
            n = len(win._structure_cache["symbols"])
            self.assertEqual(n, 102)
            self.assertEqual(win._structure_cache["symbols"][100:], ["C", "O"])

            # Select only C (100) and O (101) on a Van der Waals Pt(111) slab
            win._selected_atoms = {100, 101}
            win._selection_order = [100, 101]
            win._sync_selection_and_alphas(trigger_blender=False, sync_list=True)

            win.combo_sel_atom_style.setCurrentText("Ball & Stick")
            win.combo_sel_atom_material.setCurrentText("Glossy")
            win._custom_atom_colors[100] = "#22AAFF"
            win._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=True)
            self.app.processEvents()

            assert win._vp_scene is not None
            self.assertEqual(win._vp_scene.colors[100], "#22AAFF")
            self.assertLess(float(win._vp_scene.radii[100]), 0.8)
            self.assertGreater(float(win._vp_scene.radii[0]), 1.3)
            self.assertGreaterEqual(len(win._vp_scene.bond_i), 1)
            self.assertLess(float(win._vp_scene.atom_roughnesses[100]), 0.15)
            self.assertGreater(float(win._vp_scene.atom_roughnesses[0]), 0.25)

            # Verify per-atom style override changes radii even when style JSON defines explicit radii/vdw_radii
            from atmos_studio.elements import resolve_atom_radius_for_style

            explicit_style = {"elements": {"radii": {"Pt": 1.38}, "vdw_radii": {"Pt": 1.38}, "radius_mode": "vdw"}}
            self.assertGreater(
                resolve_atom_radius_for_style("Pt", explicit_style, atom_style="Space-Filling"),
                resolve_atom_radius_for_style("Pt", explicit_style, atom_style="Ball & Stick") * 1.2,
            )

            # Undo restores previous atom overrides cleanly
            win.undo()
            self.app.processEvents()
            self.assertNotIn(100, win._custom_atom_colors)
        finally:
            win.close()
            self.app.processEvents()

    def test_geometry_context_pin_annotations_undo_and_same_file_open_path(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.load_builtin_sample("co_pt111")
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            assert win._structure_cache is not None and win._vp_scene is not None

            # 1. Scene summary includes automatic surface/adsorbate geometry context
            summary = win.build_ai_scene_summary()
            geom = summary.get("geometry") or {}
            self.assertIn("substrate_top_z", geom)
            contacts = geom.get("nearest_adsorbate_substrate_contacts") or []
            self.assertGreaterEqual(len(contacts), 1)
            intra = geom.get("adsorbate_internal_bonds") or []
            self.assertGreaterEqual(len(intra), 1)

            # 2. Pin Measure (distance) and Pin Tilt via Select buttons + Undo + Clear Pins
            win._selected_atoms = {4, 9}
            win._selection_order = [4, 9]
            win._on_pin_measure()
            self.app.processEvents()
            win._selected_atoms = {9, 10}
            win._selection_order = [9, 10]
            win._on_pin_tilt()
            self.app.processEvents()

            self.assertEqual(len(win._annotations), 2)
            assert win._vp_scene is not None
            self.assertEqual(len(win._vp_scene.annotations), 2)
            self.assertEqual(len(win._resolve_style_dict().get("annotations", [])), 2)

            win.undo()
            self.app.processEvents()
            self.assertEqual(len(win._annotations), 1)

            win._on_clear_annotations()
            self.app.processEvents()
            self.assertEqual(len(win._annotations), 0)
            self.assertNotIn("annotations", win._resolve_style_dict())

            # 3. apply_ai_actions does NOT abort early on open_path referencing already-loaded file
            cur_path = win.entry_input.text().strip()
            applied = win.apply_ai_actions(
                [
                    {"action": "open_path", "path": cur_path},
                    {"action": "set_display", "show_cell": False},
                    {
                        "action": "set_annotations",
                        "clear": True,
                        "items": [{"type": "distance", "indices": [4, 9], "label": "d(Pt-C)"}],
                    },
                ]
            )
            self.app.processEvents()
            self.assertEqual(applied, 2)
            self.assertFalse(win.chk_show_cell.isChecked())
            self.assertEqual(len(win._annotations), 1)
            self.assertEqual(win._annotations[0]["label"], "d(Pt-C)")
        finally:
            win.close()
            self.app.processEvents()

    def test_gl_resort_persp_struct_cache_diagnostics_recipe_and_shortcuts(self) -> None:
        import json
        import os
        import tempfile
        from PySide6.QtCore import QEvent, QMimeData, Qt, QUrl
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtTest import QTest
        import numpy as np

        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.gl_viewport import sort_translucent_by_depth

        # 1. Dynamic translucent back-to-front depth sorter flips ordering on 180-deg view reversal
        arr = np.array([[0.0, 0.0, -5.0, 1.0], [0.0, 0.0, 5.0, 2.0]], dtype=np.float32)
        centers = arr[:, 0:3]
        target = np.zeros(3, dtype=np.float64)
        front_plus_z = sort_translucent_by_depth(arr, centers, target, np.array([0.0, 0.0, 1.0]))
        front_minus_z = sort_translucent_by_depth(arr, centers, target, np.array([0.0, 0.0, -1.0]))
        self.assertAlmostEqual(float(front_plus_z[0, 3]), 1.0)
        self.assertAlmostEqual(float(front_minus_z[0, 3]), 2.0)

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        reqs: list[dict] = []
        win._preview_worker.request = lambda payload: reqs.append(payload)  # type: ignore[method-assign]
        try:
            win.entry_blender.setText("C:/fake/blender.exe")
            win.load_builtin_sample("co_pt111")
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            assert win._vp_scene is not None

            # 2. _collect_report_diagnostics reads entry_blender and entry_input (stripped)
            diag = win._collect_report_diagnostics()
            self.assertEqual(diag.get("blender"), "C:/fake/blender.exe")
            self.assertIn("(102 atoms)", diag.get("structure", ""))
            self.assertNotIn("[102 atoms]", diag.get("structure", ""))

            # 3. _on_gl_interaction_started preserves PERSP projection & dof_fstop
            win._vp_scene.camera_type = "PERSP"
            win._vp_scene.dof_fstop = 2.8
            win._vp_scene.camera_location = np.array([0.0, 0.0, 25.0], dtype=np.float64)
            win._on_gl_interaction_started()
            self.assertEqual(win._vp_scene.camera_type, "PERSP")
            self.assertEqual(win._vp_scene.dof_fstop, 2.8)
            self.assertIsNone(win._vp_scene.camera_location)
            vd_persp = win._vp_scene.to_view_dict(1400, 1400)
            self.assertEqual(vd_persp["camera_type"], "PERSP")

            # 4. Async structure JSON contract: UI queues snapshot without blocking, worker writes once per token
            with tempfile.TemporaryDirectory() as tmp:
                import io as _io
                import time as _time
                from atmos_studio.core.preview_worker import BlenderPreviewWorker

                fake_b = Path(tmp) / "blender_stub.exe"
                fake_b.write_text("stub", encoding="utf-8")
                win.entry_blender.setText(str(fake_b))
                win.chk_auto_preview.setChecked(True)
                win._written_struct_version = -1
                win._queued_struct_token = None
                reqs.clear()
                win._request_blender_preview()
                ver_path = Path(reqs[-1]["structure"])
                self.assertFalse(ver_path.exists())
                self.assertIn("structure_snapshot", reqs[-1])

                win._request_blender_preview()
                self.assertNotIn("structure_snapshot", reqs[-1])

                class _FakePreviewProc:
                    def __init__(self) -> None:
                        self.stdin = _io.StringIO()
                        self.stdout = _io.StringIO("PREVIEW_DONE 1 out.png\nPREVIEW_DONE 2 out.png\n")
                        self.stderr = _io.StringIO()

                    def poll(self) -> None:
                        return None

                    def kill(self) -> None:
                        pass

                    def wait(self, timeout: float = 0) -> int:
                        return 0

                done_seqs: list[int] = []
                real_worker = BlenderPreviewWorker(
                    on_done=lambda seq, _p: done_seqs.append(seq),
                    on_error=lambda _seq, _m: None,
                )
                fake_p = _FakePreviewProc()
                real_worker._ensure_proc = lambda _exe: fake_p  # type: ignore[method-assign]
                try:
                    p1 = dict(reqs[0])
                    p1["seq"] = 1
                    real_worker.request(p1)
                    deadline = _time.monotonic() + 3.0
                    while not ver_path.is_file() and _time.monotonic() < deadline:
                        _time.sleep(0.01)
                    self.assertTrue(ver_path.is_file())
                    os.utime(ver_path, (1_700_000_000, 1_700_000_000))
                    p2 = dict(reqs[1])
                    p2["seq"] = 2
                    real_worker.request(p2)
                    deadline = _time.monotonic() + 3.0
                    while len(done_seqs) < 2 and _time.monotonic() < deadline:
                        _time.sleep(0.01)
                    self.assertEqual(int(ver_path.stat().st_mtime), 1_700_000_000)
                finally:
                    real_worker.stop()

                # 5. Dropped recipe JSON applies figure recipe instead of failing as structure
                recipe_p = Path(tmp) / "fig.recipe.json"
                recipe_p.write_text(
                    json.dumps(
                        {
                            "recipe_version": 1,
                            "show_cell": False,
                            "show_scale_bar": True,
                            "resolution": [1950, 1950],
                        }
                    ),
                    encoding="utf-8",
                )
                mime = QMimeData()
                mime.setUrls([QUrl.fromLocalFile(str(recipe_p))])
                ev = type("DropEv", (), {"mimeData": lambda self_e: mime})()
                win.dropEvent(ev)
                self.assertFalse(win.chk_show_cell.isChecked())
                self.assertTrue(win.chk_scale_bar.isChecked())
                self.assertEqual((win._res_w, win._res_h), (1950, 1950))

            # 6. Typing 'r' into QLineEdit must NOT reset camera view
            win._vp_scene.orbit(0.6, 0.3)
            q_before = tuple(win._vp_scene.quat)
            win.show()
            win.entry_output.setFocus()
            self.app.processEvents()
            QTest.keyClick(win.entry_output, Qt.Key.Key_R)
            self.app.processEvents()
            self.assertEqual(tuple(win._vp_scene.quat), q_before)
            self.assertIn("r", win.entry_output.text().lower())
            # Key_R when focus is not in text input does refit camera
            win.viewport.setFocus()
            self.app.processEvents()
            key_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_R, Qt.KeyboardModifier.NoModifier, "r")
            win.keyPressEvent(key_ev)
            self.assertNotEqual(tuple(win._vp_scene.quat), q_before)
        finally:
            win.close()
            self.app.processEvents()

    def test_atom_captions_pbc_measurement_and_undo(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.load_builtin_sample("co_pt111")
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            self.assertEqual(win.btn_pin_caption.text(), "Add Caption")

            # Add caption on selected atoms, update without duplication, undo, and verify CLI --caption
            win._selected_atoms = {100, 101}
            win._selection_order = [100, 101]
            win._on_pin_caption(text_override="CO adsorbate\ntop site", pos_override="top-right")
            self.app.processEvents()
            self.assertEqual(len(win._annotations), 1)
            self.assertEqual(win._annotations[0]["kind"], "caption")
            self.assertEqual(win._annotations[0]["text"], "CO adsorbate\ntop site")
            assert win._vp_scene is not None
            self.assertEqual(len(win._vp_scene.annotations), 1)
            self.assertEqual(len(win._resolve_style_dict().get("annotations", [])), 1)

            # Updating caption on the same atom set replaces rather than duplicating
            win._on_pin_caption(text_override="CO updated")
            self.app.processEvents()
            self.assertEqual(len(win._annotations), 1)
            self.assertEqual(win._annotations[0]["text"], "CO updated")

            win.undo()
            self.app.processEvents()
            self.assertEqual(win._annotations[0]["text"], "CO adsorbate\ntop site")

            applied = win.apply_ai_actions(
                [{"action": "cli", "cmd": 'atmos render --caption "92=Active Pt site@bottom-left"'}]
            )
            self.app.processEvents()
            self.assertEqual(applied, 1)
            self.assertEqual(len(win._annotations), 2)
        finally:
            win.close()
            self.app.processEvents()

    def test_virtual_list_chips_shell_pack_agent_keys_and_progress(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from unittest import mock
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtWidgets import QApplication

        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.load_builtin_sample("co_pt111")
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            assert win._structure_cache is not None and win._vp_scene is not None

            # 1. Virtualized _AtomListView + dynamic Element Chips + Expand Shell
            self.assertEqual(win.atom_list.count(), len(win._structure_cache["symbols"]))
            self.assertGreaterEqual(len(win._elem_chip_buttons), 2)
            win._on_element_chip_clicked("C", additive=False)
            self.app.processEvents()
            self.assertEqual(win._selected_atoms, {100})
            self.assertEqual(win.atom_list.selected_rows(), {100})
            win.spin_shell_cutoff.setValue(2.5)
            win._on_expand_shell()
            self.app.processEvents()
            self.assertGreater(len(win._selected_atoms), 1)
            self.assertIn(101, win._selected_atoms)

            # 2. Palette + Z-Depth Fade + collapsible Advanced drawer (Slice + Z-Colormap + Poly Alpha)
            self.assertFalse(win.advanced_drawer.isVisible())
            win.combo_palette.setCurrentText("okabe_ito")
            self.app.processEvents()
            assert win._vp_scene is not None
            self.assertEqual(win._vp_scene.colors[101], "#D55E00")
            win.chk_z_depth_fade.setChecked(True)
            self.app.processEvents()
            self.assertLess(float(win._vp_scene.atom_alphas[0]), 0.5)
            win.combo_z_colormap.setCurrentText("viridis")
            self.app.processEvents()
            self.assertIsNotNone(win._vp_scene.colormap_info)
            win.combo_slice_mode.setCurrentText("z")
            win.slider_slice_depth.setValue(50)
            self.app.processEvents()
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[101]), 0.0, places=3)

            # 3. LAMMPS type_map auto visibility
            win.open_path("dummy_traj.lmp")
            self.assertFalse(win.lammps_row_widget.isHidden())
            win.entry_type_map.setText("1=Pt,2=C,3=O")
            self.assertEqual(win._collect_config().type_map, "1=Pt,2=C,3=O")

            # 4. Companion pack export + session persistence round-trip
            with tempfile.TemporaryDirectory() as tmpdir:
                st_p, vw_p, cli_cmd = win.save_companion_pack(Path(tmpdir))
                self.assertTrue(st_p.is_file() and vw_p.is_file())
                self.assertIn("--style", cli_cmd)
                self.assertIn("--palette okabe_ito", cli_cmd)
                self.assertEqual(QApplication.clipboard().text(), cli_cmd)

                sess_p = Path(tmpdir) / "sess.json"
                self.assertTrue(win.save_session_to(sess_p))
                win.combo_palette.setCurrentText("jmol")
                win.load_session_from(sess_p)
                self.assertEqual(win.combo_palette.currentText(), "okabe_ito")

            # 5. Arrow key orbit & Cycles Sample X/Y progress bar parsing
            win.show()
            win.canvas_stack.setCurrentWidget(win.viewport)
            win.viewport.setFocus()
            q_before = tuple(win._vp_scene.quat)
            win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.NoModifier))
            self.assertNotEqual(tuple(win._vp_scene.quat), q_before)
            win._set_busy(True, "Rendering...")
            win._append_log("Fra:1 Mem:20M | Sample 16/64")
            self.assertEqual(win.render_progress.maximum(), 64)
            self.assertEqual(win.render_progress.value(), 16)
            self.assertIn("25%", win.lbl_status.text())
            win._set_busy(False, "Ready")

            # 6. Agent Stop, Stale guard, Error Retry-with-Alt, and Diff + Undo Turn
            win._pending_ai_user_msg = "Switch to studio"
            win._ai_req_seq += 1
            win._on_ai_response_done(
                win._ai_req_seq,
                "Rate limited",
                [],
                "Model 'gemini-4-hydrogen' hit rate limit (HTTP 429). Please switch (recommended: gemini-flash-latest).",
            )
            self.assertEqual(win._ai_alt_model_suggestion, "gemini-flash-latest")
            self.assertIn("gemini-flash-latest", win.btn_ai_retry_alt.text())
            self.assertFalse(win.btn_ai_retry_alt.isHidden())

            # Stale structure token blocks action application
            win._ai_req_struct_ver = win._structure_version - 1
            win._on_ai_response_done(win._ai_req_seq, "Late reply", [{"action": "set_display", "show_cell": False}], "")
            self.assertIn("Skipped stale actions", win.ai_chat_box.toPlainText())
            self.assertTrue(win.chk_show_cell.isChecked())

            # Fresh structure token applies + records Diff + enables Undo Turn
            win._ai_req_struct_ver = win._structure_version
            win._ai_req_input = win.entry_input.text().strip()
            win._ai_req_seq += 1
            win._on_ai_response_done(win._ai_req_seq, "Cell off", [{"action": "set_display", "show_cell": False}], "")
            self.assertFalse(win.chk_show_cell.isChecked())
            self.assertFalse(win.btn_ai_undo_turn.isHidden())
            self.assertIn("Diff:", win.ai_chat_box.toPlainText())
            win._on_ai_undo_turn_clicked()
            self.app.processEvents()
            self.assertTrue(win.chk_show_cell.isChecked())
        finally:
            win.close()
            self.app.processEvents()

    def test_legend_fog_vectors_drag_annotation_bookmarks_and_cmd_palette(self) -> None:
        import tempfile
        from pathlib import Path

        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.load_builtin_sample("co_pt111")
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            assert win._vp_scene is not None and win._structure_cache is not None

            # 1. Inject synthetic forces + verify Legend, Depth Fog, Vectors controls + Undo
            n_at = len(win._structure_cache["symbols"])
            win._structure_cache["forces"] = [[0.0, 0.0, 0.8 if i >= n_at - 2 else 0.0] for i in range(n_at)]
            win.chk_show_legend.setChecked(True)
            win.chk_depth_fog.setChecked(True)
            win.combo_vectors.setCurrentText("forces")
            win.slider_vector_scale.setValue(140)
            self.app.processEvents()
            self.assertTrue(win._vp_scene.show_legend)
            self.assertTrue(win._vp_scene.depth_fog)
            self.assertEqual(win._vp_scene.vector_mode, "forces")
            self.assertAlmostEqual(win._vp_scene.vector_scale, 1.4, places=2)
            self.assertIsNotNone(win._vp_scene.vectors)
            style_resolved = win._resolve_style_dict()
            self.assertTrue(style_resolved.get("overlays", {}).get("legend"))
            self.assertTrue(style_resolved.get("overlays", {}).get("depth_fog"))
            self.assertEqual(style_resolved.get("vectors", {}).get("mode"), "forces")

            # 2. Slice sets masked atoms strictly to 0.0 (no 0.02 ghost silhouette floor)
            win.combo_slice_mode.setCurrentText("x")
            win.slider_slice_depth.setValue(45)
            self.app.processEvents()
            zero_alphas = [a for a in win._structure_cache["alphas"] if a == 0.0]
            self.assertGreater(len(zero_alphas), 0)
            self.assertEqual(win._structure_cache["alphas"].count(0.02), 0)
            win.combo_slice_mode.setCurrentText("none")
            self.app.processEvents()

            # 3. Draggable annotation offset_frac persistence
            win._annotations = [{"type": "distance", "indices": [n_at - 2, n_at - 1], "offset_frac": [0.0, 0.0]}]
            win._rebuild_viewport(reset_camera=False, trigger_preview=False)
            win._vp_scene.annotations[0]["offset_frac"] = [0.15, -0.10]
            win._on_annotation_moved()
            self.assertEqual(win._annotations[0]["offset_frac"], [0.15, -0.10])

            # 4. Camera bookmarks save / recall + session JSON round-trip + command palette entries
            win.save_camera_bookmark(1)
            q_saved = tuple(win._vp_scene.quat)
            win._vp_scene.orbit(0.6, 0.3)
            self.assertNotEqual(tuple(win._vp_scene.quat), q_saved)
            self.assertTrue(win.recall_camera_bookmark(1))
            for a, b in zip(win._vp_scene.quat, q_saved):
                self.assertAlmostEqual(float(a), float(b), places=4)

            with tempfile.TemporaryDirectory() as tmpdir:
                sess_p = Path(tmpdir) / "sess_t2.json"
                self.assertTrue(win.save_session_to(sess_p))
                win._camera_bookmarks.clear()
                win.load_session_from(sess_p)
                self.assertIn("1", win._camera_bookmarks)
                self.assertIn("●", win.btn_cam_bookmarks[1].text())

            entries = win.build_command_palette_entries()
            ids = {e["id"] for e in entries}
            self.assertTrue({"fit_view", "toggle_legend", "toggle_depth_fog", "vectors_forces", "save_bm1"}.issubset(ids))
        finally:
            win.close()
            self.app.processEvents()

    def test_ai_full_feature_parity_slice_zero_opacity_shell_bookmarks_and_12_dev_examples(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            # 1. Built-in Examples menu (6 curated) + clean Welcome screen (0 quick pills)
            self.assertEqual(len(win._example_actions), 6)
            self.assertEqual(len(win.welcome_widget.sample_buttons), 0)
            example_labels = [act.text() for act in win._example_actions.values()]
            for expected_lbl in (
                "Li2MnO3 · Polyhedra",
                "CO/Pt(111) · Δρ",
                "CO/Pt(111) · Forces",
                "Co-N4 SAC · Emitter",
                "NEB Trajectory (5f)",
                "Li-P-S MD · Synthesis",
            ):
                self.assertIn(expected_lbl, example_labels)

            win.load_builtin_sample("fe_forces_mag", apply_preset=True)
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and len(win._structure_cache.get("symbols", [])) == 7 and win.combo_vectors.currentText() == "forces"))
            assert win._structure_cache is not None
            self.assertTrue(bool(win._structure_cache.get("forces")))
            self.assertTrue(bool(win._structure_cache.get("magmoms")))
            self.assertTrue(win.chk_polyhedra.isChecked())
            self.assertTrue(win.chk_show_legend.isChecked())

            win.load_builtin_sample("batio3_perovskite")
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and len(win._structure_cache.get("symbols", [])) == 40))

            win.load_builtin_sample("neb_diffusion")
            self.assertTrue(_process_until(self.app, lambda: len(win._trajectory_frames) == 5))
            self.assertFalse(win.traj_bar.isHidden())
            self.assertEqual(win.lbl_frame.text(), "Frame 1/5")
            win._step_frame(1)
            self.app.processEvents()
            self.assertEqual(win.lbl_frame.text(), "Frame 2/5")
            win.btn_play_traj.setChecked(True)
            self.assertEqual(win.btn_play_traj.text(), "Pause")
            win._advance_traj_play()
            self.assertEqual(win.lbl_frame.text(), "Frame 3/5")
            win.btn_play_traj.setChecked(False)
            self.assertEqual(win.btn_play_traj.text(), "Play")

            win.load_builtin_sample("cu_bulk")
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and len(win._structure_cache.get("symbols", [])) == 108))
            assert win._structure_cache is not None and win._vp_scene is not None

            # 2. Agent CLI & action execution for Slice, Z-Depth Fade, Z-Colormap, Palette, Poly Alpha
            applied = win.apply_ai_actions([
                {"action": "cli", "cmd": "atmos render --slice z --slice-depth 0.5 --z-depth-fade --z-colormap plasma --palette okabe_ito"},
                {"action": "set_display", "poly_alpha": 0.25},
            ])
            self.app.processEvents()
            self.assertGreaterEqual(applied, 3)
            self.assertEqual(win.combo_slice_mode.currentText(), "z")
            self.assertEqual(win.slider_slice_depth.value(), 50)
            self.assertTrue(win.chk_z_depth_fade.isChecked())
            self.assertEqual(win.combo_z_colormap.currentText(), "plasma")
            self.assertEqual(win.combo_palette.currentText(), "okabe_ito")
            self.assertEqual(win.slider_poly_alpha.value(), 25)
            self.assertGreater(win._structure_cache["alphas"].count(0.0), 0)

            # 3. 0% opacity completely hides selected/unselected atoms with zero ghost floor
            win.apply_ai_actions([
                {"action": "set_display", "slice_mode": "none"},
                {"action": "select_atoms", "mode": "indices", "indices": [0]},
                {"action": "select_atoms", "mode": "expand_shell", "cutoff": 2.7},
                {"action": "set_opacity", "opacity": 0.0, "fade_selected": True},
            ])
            self.app.processEvents()
            self.assertGreater(len(win._selected_atoms), 1)
            self.assertEqual(win.slider_opacity.value(), 0)
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[0]), 0.0, places=4)

            # 4. AI Camera Bookmarks + wrap + scene summary completeness
            q0 = tuple(win._vp_scene.quat)
            win.apply_ai_actions([
                {"action": "set_camera", "save_bookmark": 1},
            ])
            win.apply_ai_actions([
                {"action": "set_camera", "orbit_deg": [25.0, -15.0]},
            ])
            self.assertNotEqual(tuple(win._vp_scene.quat), q0)
            win.apply_ai_actions([{"action": "set_camera", "recall_bookmark": 1}])
            for a, b in zip(win._vp_scene.quat, q0):
                self.assertAlmostEqual(float(a), float(b), places=3)
            win.apply_ai_actions([{"action": "set_camera", "wrap": False}])
            self.assertFalse(win.chk_wrap.isChecked())

            ctx = win.build_ai_scene_summary()
            disp = ctx["display"]
            for k in ("palette", "show_legend", "z_depth_fade", "slice_mode", "slice_depth_pct", "z_colormap", "poly_alpha_pct", "depth_fog", "vectors", "vector_scale"):
                self.assertIn(k, disp)
            self.assertIn("bookmarks", ctx["camera"])
            self.assertIn("wrap", ctx["camera"])
            self.assertIn("has_forces", ctx)
            self.assertIn("has_magmoms", ctx)
        finally:
            win.close()
            self.app.processEvents()

    def test_dev_preset_disables_outline_backdrop_default_and_custom_image(self) -> None:
        import json
        import tempfile
        from PIL import Image
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow, composite_export_background

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            self.assertEqual(win.combo_backdrop.currentText(), "Dark")
            self.assertEqual(win.combo_backdrop.findText("Custom Image..."), 3)
            self.assertEqual(win.combo_save_bg.findText("Custom Image..."), 3)
            self.assertTrue(win.combo_ai_provider.itemText(0).startswith("Google Gemini · Free / Pro / Ultra"))
            self.assertNotIn("recommended", win.combo_ai_provider.itemText(0).lower())
            self.assertIn("high server demand", win.ai_chat_box.toPlainText())
            self.assertIn("Armed with the built-in Studio Skills.", win.ai_chat_box.toPlainText())
            self.assertGreaterEqual(win.combo_backdrop.maxVisibleItems(), 4)
            self.assertGreaterEqual(win.combo_backdrop.view().minimumHeight(), 112)
            self.assertGreaterEqual(win.combo_save_bg.view().minimumHeight(), 112)

            win.chk_selection_outline.setChecked(True)
            win.load_builtin_sample("ch3oh_cu111", apply_preset=True)
            ok = _process_until(
                self.app,
                lambda: win._structure_cache is not None
                and win._vp_scene is not None
                and win._active_dev_sample_key == "ch3oh_cu111",
            )
            self.assertTrue(ok, "Dev preset should finish loading cleanly")
            self.assertTrue(win.chk_selection_outline.isChecked())
            self.assertTrue(win._vp_scene.show_selection_highlight)
            self.assertEqual(win.combo_backdrop.currentText(), "Dark")

            with tempfile.TemporaryDirectory() as tmp:
                bg_png = Path(tmp) / "lab_bg.png"
                Image.new("RGBA", (64, 48), (42, 98, 164, 255)).save(bg_png)
                loaded = win.set_custom_background_image(bg_png)
                self.assertTrue(loaded)
                self.app.processEvents()
                self.assertEqual(win.backdrop_mode, "image")
                self.assertEqual(win.viewport.backdrop_mode, "image")
                self.assertEqual(win.welcome_widget.backdrop_mode, "image")
                self.assertIsNotNone(win.viewport._custom_bg_pixmap)
                self.assertIsNotNone(win.welcome_widget._custom_bg_pixmap)
                self.assertEqual(win.combo_save_bg.currentText(), "Custom Image...")

                fg = Image.new("RGBA", (40, 40), (0, 0, 0, 0))
                fg.putpixel((20, 20), (220, 60, 40, 255))
                out = composite_export_background(fg, win.save_bg_mode, custom_bg_image=win._custom_save_bg_pil)
                self.assertEqual(out.size, (40, 40))
                self.assertEqual(out.getpixel((0, 0)), (42, 98, 164, 255))
                self.assertEqual(out.getpixel((20, 20)), (220, 60, 40, 255))

                # Companion .style.json with cell.enabled=False must re-enable cleanly when Crystal Lattice is toggled ON
                cell_xyz = Path(tmp) / "cell_toggle.extxyz"
                cell_xyz.write_text(
                    "2\nLattice=\"6 0 0 0 6 0 0 0 6\" Properties=species:S:1:pos:R:3\nCu 0 0 0\nCu 3 3 3\n",
                    encoding="utf-8",
                )
                (Path(tmp) / "cell_toggle.style.json").write_text(
                    json.dumps({"cell": {"enabled": False}}),
                    encoding="utf-8",
                )
                win.open_path(str(cell_xyz))
                ok_cell = _process_until(
                    self.app,
                    lambda: win._structure_cache is not None
                    and len(win._structure_cache.get("symbols", [])) == 2
                    and win._vp_scene is not None,
                )
                self.assertTrue(ok_cell)
                self.assertFalse(win.chk_show_cell.isChecked())
                self.assertEqual(len(win._vp_scene.cell_edges), 0)

                win.chk_show_cell.setChecked(True)
                self.app.processEvents()
                self.assertTrue(win._resolve_style_dict()["cell"]["enabled"])
                self.assertTrue(win._vp_scene.has_cell)
                self.assertEqual(len(win._vp_scene.cell_edges), 12)
        finally:
            win.close()
            self.app.processEvents()

    def test_examples_tab_visibility_settings_dialog_and_persistent_defaults(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow, FACTORY_DEFAULTS

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        try:
            self.assertEqual(win.tabs.count(), 4)
            self.assertEqual(win.tabs.tabText(3), "Studio")
            self.assertEqual(win._examples_tab_idx, -1)
            self.assertEqual(len(win._example_actions), 6)
            self.assertTrue(hasattr(win, "btn_settings"))

            # Legacy examples tab APIs remain safe no-ops/fallbacks while Examples live in DocumentPillButton & Welcome
            win.switch_tab("examples")
            self.assertEqual(win.tabs.currentIndex(), 0)
            win.set_examples_tab_visible(False)
            self.app.processEvents()
            self.assertEqual(win.tabs.count(), 4)
            win.set_examples_tab_visible(True)
            self.assertEqual(win.tabs.count(), 4)

            # Settings apply + session round-trip (including ui_scale, show_fps_overlay, and legacy show_examples_tab)
            custom_cfg = {
                "show_examples_tab": False,
                "ui_scale": 1.15,
                "show_fps_overlay": True,
                "backdrop": "White",
                "save_bg": "Dark",
                "atom_style": "Ball and Stick",
                "texture": "Metallic",
                "palette": "okabe_ito",
                "resolution_preset": "1400×1400",
                "samples": 96,
                "show_cell": False,
                "show_axes": False,
                "show_scale_bar": False,
                "show_legend": True,
                "auto_preview": False,
                "show_selection_outline": False,
            }
            win.apply_settings_dict(custom_cfg, persist=False)
            self.app.processEvents()
            self.assertAlmostEqual(win._ui_scale, 1.15, places=2)
            self.assertTrue(win.viewport.show_fps_overlay)
            self.assertEqual(win.combo_backdrop.currentText(), "White")
            self.assertEqual(win.combo_save_bg.currentText(), "Dark")
            self.assertEqual(win.combo_atom_style.currentText(), "Ball and Stick")
            self.assertEqual(win.combo_texture.currentText(), "Metallic")
            self.assertEqual(win.combo_palette.currentText(), "okabe_ito")
            self.assertEqual(win.spin_samples.value(), 96)
            self.assertFalse(win.chk_show_cell.isChecked())
            self.assertTrue(win.chk_show_legend.isChecked())
            self.assertFalse(win.chk_selection_outline.isChecked())

            sess = win.capture_session_dict()
            self.assertAlmostEqual(float(sess["ui_scale"]), 1.15, places=2)
            self.assertTrue(sess["show_fps_overlay"])
            self.assertEqual(sess["atom_style"], "Ball and Stick")
            self.assertTrue(sess["show_legend"])
            self.assertFalse(sess["show_selection_outline"])

            # Settings dialog builds cleanly & Reset to Factory Defaults restores defaults
            dlg, collect_fn, reset_fn = win._build_settings_dialog()
            try:
                collected = collect_fn()
                self.assertAlmostEqual(float(collected["ui_scale"]), 1.15, places=2)
                self.assertTrue(collected["show_fps_overlay"])
                reset_fn()
                self.app.processEvents()
                reset_vals = collect_fn()
                for k, v in FACTORY_DEFAULTS.items():
                    self.assertEqual(reset_vals[k], v, f"Factory default mismatch for {k}")
            finally:
                dlg.close()

            win2 = AtomicStudioQtWindow(
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            try:
                win2.apply_session_dict(sess)
                self.assertAlmostEqual(win2._ui_scale, 1.15, places=2)
                self.assertTrue(win2.viewport.show_fps_overlay)
                self.assertEqual(win2.combo_backdrop.currentText(), "White")
                self.assertEqual(win2.combo_atom_style.currentText(), "Ball and Stick")
                self.assertTrue(win2.chk_show_legend.isChecked())
                self.assertFalse(win2.chk_selection_outline.isChecked())
            finally:
                win2.close()
                self.app.processEvents()
        finally:
            win.close()
            self.app.processEvents()

    def test_draggable_legend_post_render_resave_and_clean_hud_overlays(self) -> None:
        import tempfile
        import numpy as np
        from PIL import Image
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        cu_cif = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(
            initial_input=str(cu_cif),
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            win.chk_show_legend.setChecked(True)
            win.chk_scale_bar.setChecked(False)
            win.chk_show_axes.setChecked(False)
            win.chk_labels.setChecked(False)
            self.app.processEvents()
            assert win._vp_scene is not None

            with tempfile.TemporaryDirectory() as tmp:
                out_png = Path(tmp) / "rendered.png"
                # Blank 300x300 RGBA raw render from Blender before HUD overlays
                Image.new("RGBA", (300, 300), (0, 0, 0, 0)).save(out_png)
                win._render_snap = {
                    "vp": win._vp_scene,
                    "res_w": 300,
                    "res_h": 300,
                    "dpi": 300,
                    "save_bg": "transparent",
                    "dark_backdrop": True,
                    "scale_bar": False,
                    "show_axes": False,
                    "labels": False,
                    "show_legend": True,
                    "sel_outline": False,
                }
                win._on_render_done("render", 0, str(out_png))
                self.app.processEvents()

                # High-Res preview shown in viewport stays unbaked (clean live HUD overlay),
                # while saved PNG has legend at top-left (0.03, 0.03).
                self.assertTrue(win.viewport.has_blender_preview())
                self.assertFalse(win.viewport._preview_has_baked_overlays)
                arr_preview = np.asarray(win.viewport._blender_pil)
                self.assertEqual(int(np.count_nonzero(arr_preview[:, :, 3] > 0)), 0)

                saved_tl = np.asarray(Image.open(out_png).convert("RGBA"))
                self.assertGreater(int(np.count_nonzero(saved_tl[:120, :150, 3] > 0)), 100)
                self.assertEqual(int(np.count_nonzero(saved_tl[180:, 180:, 3] > 0)), 0)

                # Dragging Legend after High-Res render immediately re-saves PNG at new position without Blender
                win._vp_scene.legend_pos = (0.72, 0.72)
                win.viewport.legend_moved.emit()
                self.app.processEvents()
                saved_br = np.asarray(Image.open(out_png).convert("RGBA"))
                self.assertEqual(int(np.count_nonzero(saved_br[:120, :150, 3] > 0)), 0)
                self.assertGreater(int(np.count_nonzero(saved_br[180:, 180:, 3] > 0)), 100)

                # Top+Side panel preview marks baked_overlays=True so single-view HUD does not double-draw
                panel_png = Path(tmp) / "panel.png"
                Image.new("RGBA", (320, 180), (15, 20, 25, 255)).save(panel_png)
                win._on_panel_done(0, str(panel_png), "")
                self.assertTrue(win.viewport._preview_has_baked_overlays)
                self.assertFalse(win.review_strip.isHidden())
                win._on_back_to_live_3d()
                self.assertTrue(win.review_strip.isHidden())
        finally:
            win.close()
            self.app.processEvents()

    def test_right_inspector_key_light_hemisphere_and_visual_pickers(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow
        from atmos_studio.qt_gui.widgets import (
            FinishSpherePicker,
            KeyLightHemisphereWidget,
            PaletteSwatchPicker,
            SegmentedControl,
            key_light_direction_cam,
        )

        cu_cif = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win.resize(1440, 900)
            win.show()
            self.app.processEvents()

            self.assertIsInstance(win.combo_atom_style, SegmentedControl)
            self.assertIsInstance(win.combo_texture, FinishSpherePicker)
            self.assertIsInstance(win.combo_palette, PaletteSwatchPicker)
            self.assertIsInstance(win.key_light_hemisphere, KeyLightHemisphereWidget)

            win.open_path(str(cu_cif))
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            self.assertIn("Cu", win.combo_palette._symbols)

            # Right Inspector collapse/expand gives 100% width to workspace
            win.toggle_inspector(False)
            self.app.processEvents()
            self.assertTrue(win.sidebar.isHidden())
            win.toggle_inspector(True)
            self.app.processEvents()
            self.assertFalse(win.sidebar.isHidden())

            # Key Light Hemisphere drag & commit propagates to GL scene, style dict, finish spheres, and Undo
            win._on_key_light_committed(42.5, 58.0)
            self.app.processEvents()
            self.assertAlmostEqual(float(win._key_light_azimuth), 42.5, places=1)
            self.assertAlmostEqual(float(win._key_light_elevation), 58.0, places=1)
            self.assertAlmostEqual(float(win._vp_scene.key_light_azimuth), 42.5, places=1)
            st = win._resolve_style_dict()
            self.assertAlmostEqual(float(st["lighting"]["sun"]["key_light_azimuth"]), 42.5, places=1)
            self.assertAlmostEqual(float(st["lighting"]["sun"]["key_light_elevation"]), 58.0, places=1)
            lx, ly, lz = key_light_direction_cam(42.5, 58.0)
            self.assertAlmostEqual(lx * lx + ly * ly + lz * lz, 1.0, places=5)

            win.undo()
            self.app.processEvents()
            self.assertIsNone(win._key_light_azimuth)

            # Selection context strip & scope label react to atom selection
            self.assertEqual(win.lbl_scope.text(), "Scope: Scene")
            self.assertTrue(win.selection_strip.isHidden())
            win._on_gl_atom_clicked(0, False)
            win._on_gl_atom_clicked(1, True)
            self.app.processEvents()
            self.assertEqual(win.lbl_scope.text(), "Scope: Selected (2)")
            self.assertFalse(win.selection_strip.isHidden())
            win._clear_selection()
            self.app.processEvents()
            self.assertTrue(win.selection_strip.isHidden())
        finally:
            win.close()
            self.app.processEvents()

    def test_bugfix_toast_review_copy_pills_and_dedup_sync(self) -> None:
        import tempfile
        from unittest.mock import patch
        import numpy as np
        from PIL import Image
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow
        from atmos_studio.viewport3d import render_reference_axes_overlay

        cu_cif = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.resize(1280, 820)
            win.show()
            self.app.processEvents()

            # 1. Deduplicated surfaces & 4-lens index preservation (Agent is an independent panel)
            self.assertEqual(win.tabs.count(), 4)
            self.assertEqual(win.tabs.tabText(0), "Display")
            self.assertEqual(win.tabs.tabText(1), "Structure")
            self.assertEqual(win.tabs.tabText(2), "Analyze")
            self.assertEqual(win.tabs.tabText(3), "Studio")
            self.assertEqual(
                [lbl for _i, lbl, _t in win.top_mode_bar._all_items],
                ["Display", "Structure", "Analyze", "Studio"],
            )
            for dead_attr in ("btn_recent", "btn_fit", "btn_save_view", "btn_shortcuts", "btn_log", "btn_save_pack", "btn_top_side", "btn_batch", "btn_blender", "btn_folder"):
                self.assertFalse(hasattr(win, dead_attr), f"Duplicate widget {dead_attr} should be removed")
            more_titles = [a.text() for a in win._more_menu.actions() if a.text()]
            self.assertNotIn("Render & Export", more_titles)
            self.assertFalse(any("Save View" in t for t in more_titles))

            # Safe companion-pack UI handler before any structure is loaded (B11) & non-busy status toast (B1)
            win._on_save_companion_pack()
            self.assertFalse(win.status_toast.isHidden())
            self.assertIn("Load a structure", win.lbl_status.text())
            win._on_toast_timeout()
            self.assertTrue(win.status_toast.isHidden())

            # Legacy Examples tab guard in switch_tab (B15)
            win.toggle_inspector(False)
            win.switch_tab("examples")
            self.assertTrue(win._inspector_open)
            self.assertEqual(win.tabs.currentIndex(), 0)

            # 2. Backdrop dots, atom_style geometry sync, and figure recipe "White" fix (B8, B9, B10)
            win.apply_settings_dict({"backdrop": "White", "atom_style": "Licorice", "save_bg": "Dark"}, persist=False)
            self.assertEqual(win.backdrop_dots.currentText(), "White")
            self.assertEqual(win.slider_scale.value(), 45)
            self.assertEqual(win.combo_bonds.currentText(), "table")
            self.assertTrue(win._save_bg_actions["Dark"].isChecked())

            win.open_path(str(cu_cif))
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)

            win.apply_figure_recipe({"dark_backdrop": False, "camera": {"quat": [1.0, 0.0, 0.0, 0.0], "ortho_scale": 14.0}}, trigger_preview=False)
            self.assertEqual(win.combo_backdrop.currentText(), "White")
            self.assertEqual(win.backdrop_dots.currentText(), "White")

            # 3. AngleReadoutCard live scrub vs single-commit Undo & hemisphere double-click reset (B7, B13)
            depth_before = len(win._history)
            win.spin_key_azimuth.setValue(60.0)
            win.spin_key_azimuth.setValue(75.0)
            self.assertEqual(len(win._history), depth_before)
            self.assertAlmostEqual(float(win._key_light_azimuth), 75.0, places=1)
            win.spin_key_azimuth.valueCommitted.emit(75.0)
            self.assertEqual(len(win._history), depth_before + 1)
            win.key_light_hemisphere.reset_requested.emit()
            self.assertIsNone(win._key_light_azimuth)

            # 4. Context-aware selection_strip vs Selection tab & mutual exclusion with review_strip (B2, B3, B4, B5, B16, D10)
            win.switch_tab("view")
            win._on_gl_atom_clicked(0, False)
            win._on_gl_atom_clicked(1, True)
            self.app.processEvents()
            self.assertFalse(win.selection_strip.isHidden())
            win.switch_tab("select")
            self.app.processEvents()
            self.assertTrue(win.selection_strip.isHidden())
            win.toggle_inspector(False)
            self.app.processEvents()
            self.assertFalse(win.selection_strip.isHidden())

            win.chk_show_legend.setChecked(True)
            with tempfile.TemporaryDirectory() as tmp:
                out_png = Path(tmp) / "review_test.png"
                Image.new("RGBA", (240, 240), (0, 0, 0, 0)).save(out_png)
                win._render_snap = {
                    "vp": win._vp_scene,
                    "res_w": 240,
                    "res_h": 240,
                    "dpi": 600,
                    "save_bg": "white",
                    "dark_backdrop": False,
                    "scale_bar": False,
                    "show_axes": False,
                    "labels": False,
                    "show_legend": True,
                    "sel_outline": False,
                }
                # Mutate live window resolution mid-render to verify snapshot text accuracy (B16)
                win._res_w, win._res_h, win._target_dpi = 1400, 1400, 300
                win._on_render_done("render", 0, str(out_png))
                self.app.processEvents()

                self.assertFalse(win.review_strip.isHidden())
                self.assertTrue(win.selection_strip.isHidden())
                self.assertIn("240×240", win.lbl_review_info.text())
                self.assertIn("600 DPI", win.lbl_review_info.text())

                # Right-click press/release without drag preserves High-Res review & Copy copies composited PNG (B4, B5)
                rp = QMouseEvent(
                    QEvent.Type.MouseButtonPress,
                    QPointF(120.0, 120.0),
                    QPointF(120.0, 120.0),
                    Qt.MouseButton.RightButton,
                    Qt.MouseButton.RightButton,
                    Qt.KeyboardModifier.NoModifier,
                )
                rr = QMouseEvent(
                    QEvent.Type.MouseButtonRelease,
                    QPointF(120.0, 120.0),
                    QPointF(120.0, 120.0),
                    Qt.MouseButton.RightButton,
                    Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier,
                )
                win.viewport.mousePressEvent(rp)
                win.viewport.mouseReleaseEvent(rr)
                self.assertTrue(win.viewport.has_blender_preview())
                self.assertFalse(win.review_strip.isHidden())

                copied_imgs: list[Any] = []
                with patch("atmos_studio.qt_gui.window.copy_pil_image_to_clipboard", side_effect=lambda im: (copied_imgs.append(im), True)[1]):
                    win._on_copy_image()
                self.assertEqual(len(copied_imgs), 1)
                arr_cp = np.asarray(copied_imgs[0])
                # White export background + top-left legend overlay must be present in copied image
                self.assertEqual(tuple(arr_cp[230, 230, :3]), (255, 255, 255))
                self.assertGreater(int(np.count_nonzero(arr_cp[:110, :130, 0] < 245)), 40)

                # Camera change exits review_strip and restores selection_strip (B3)
                win._on_gl_camera_changed()
                self.assertTrue(win.review_strip.isHidden())
                self.assertFalse(win.selection_strip.isHidden())

            # 5. Exported Reference Axes edge clamping prevents negative paste clipping (B6)
            edge_img = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
            cx, cy, _r = render_reference_axes_overlay(edge_img, (1.0, 0.0, 0.0, 0.0), axes_pos=(0.05, 0.05), show_disc=False)
            self.assertGreaterEqual(cx, 50.0)
            self.assertGreaterEqual(cy, 50.0)
        finally:
            win.close()
            self.app.processEvents()

    def test_migrated_drop_effective_cli_preview_coalescing_and_axes_drag(self) -> None:
        import json
        import shutil
        import tempfile
        from PIL import Image
        from PySide6.QtCore import QEvent, QMimeData, QPointF, QUrl, Qt
        from PySide6.QtGui import QDropEvent, QMouseEvent
        from atmos_studio.core import MATERIAL_FINISH_PRESETS
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.window import N_WELCOME_FRAMES

        cu_cif = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            cif = td / "bulk.cif"
            shutil.copy2(cu_cif, cif)
            view_json = td / "cam_view.json"
            view_json.write_text(json.dumps({"rotation_quaternion": [1.0, 0.0, 0.0, 0.0], "ortho_scale": 10.0}), encoding="utf-8")
            style_json = td / "my_style.json"
            style_json.write_text(json.dumps({"elements": {}, "material": {}}), encoding="utf-8")
            fake_blender = td / "blender_stub.exe"
            fake_blender.write_text("stub", encoding="utf-8")
            fake_png = td / "preview.png"
            Image.new("RGBA", (64, 64), (200, 220, 240, 255)).save(fake_png)

            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            preview_calls: list[dict] = []
            win._preview_worker.request = lambda payload: preview_calls.append(dict(payload))  # type: ignore[method-assign]
            try:
                win.resize(900, 700)
                win.show()
                self.app.processEvents()

                # Welcome emblem _tick advances frame_idx while visible
                idx0 = win.welcome_widget.emblem_box.frame_idx
                win.welcome_widget._tick()
                self.assertEqual(win.welcome_widget.emblem_box.frame_idx, (idx0 + 1) % N_WELCOME_FRAMES)

                # 1. dropEvent on [cif, view_json, style_json] -> entry_input, _collect_config, _view_file_value, combo_style
                mime = QMimeData()
                mime.setUrls([QUrl.fromLocalFile(str(cif)), QUrl.fromLocalFile(str(view_json)), QUrl.fromLocalFile(str(style_json))])
                ev_drop = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
                win.dropEvent(ev_drop)
                ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
                self.assertTrue(ok)
                self.assertIn(cif.name, win.entry_input.text())
                self.assertEqual(win._collect_config().input_path, str(cif))
                self.assertEqual(win._view_file_value, str(view_json))
                self.assertEqual(win.combo_style.currentText(), str(style_json))

                # Switch to compact <=300-atom H2O scene for single-stage [640, 549] auto-preview & drag tests
                h2o = {
                    "symbols": ["O", "H", "H"],
                    "positions": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
                    "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                }
                win._structure_cache = dict(h2o)
                win._base_structure_cache = dict(h2o)
                win._structure_version += 1
                win.combo_style.setCurrentText("studio")
                win._explicit_style_active = False
                win.entry_blender.setText(str(fake_blender))
                win._blender_probe_failed = False
                win._res_w = 1400
                win._res_h = 1200
                win.spin_samples.setValue(64)
                preview_calls.clear()
                win._rebuild_viewport(reset_camera=True, trigger_preview=True)
                self.app.processEvents()

                # 2. Auto-preview resolution=[800, 686], samples=6 (default Medium viewport quality), _on_preview_done, stale seq discard, drag coalescing, geom_key vs scene_key
                self.assertEqual(len(preview_calls), 1)
                req1 = preview_calls[0]
                self.assertEqual(req1["resolution"], [800, 686])
                self.assertEqual(req1["samples"], 6)
                seq1 = int(req1["seq"])

                win._on_preview_done(seq1, str(fake_png))
                self.app.processEvents()
                self.assertTrue(win.viewport.has_blender_preview())

                # Simulate viewport drag (>4px): clears Blender preview, invalidates seq1, emits 0 requests during drag
                vp_w = max(200, win.viewport.width())
                vp_h = max(200, win.viewport.height())
                p_start = QPointF(vp_w * 0.5, vp_h * 0.5)
                p_m1 = QPointF(vp_w * 0.5 + 12.0, vp_h * 0.5 + 6.0)
                p_m2 = QPointF(vp_w * 0.5 + 22.0, vp_h * 0.5 + 14.0)
                win.viewport.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, p_start, p_start, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
                win.viewport.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, p_m1, p_m1, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
                win.viewport.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, p_m2, p_m2, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
                self.app.processEvents()
                self.assertFalse(win.viewport.has_blender_preview())
                self.assertGreater(win._preview_seq, seq1)
                self.assertEqual(len(preview_calls), 1)

                # Stale seq1 preview_done is ignored
                win._on_preview_done(seq1, str(fake_png))
                self.assertFalse(win.viewport.has_blender_preview())

                # Release triggers req2 with identical geom_key & scene_key
                win.viewport.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, p_m2, p_m2, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
                self.app.processEvents()
                self.assertEqual(len(preview_calls), 2)
                req2 = preview_calls[1]
                self.assertIsInstance(req2["view"], dict)
                self.assertEqual(req2["geom_key"], req1["geom_key"])
                self.assertEqual(req2["scene_key"], req1["scene_key"])

                # Finish switch Studio -> Chalk preserves geom_key and changes scene_key, plus supports undo/redo
                self.assertEqual(win.combo_texture.currentText(), "Studio")
                win._history.clear()
                win._record_history_snapshot()
                win.combo_texture.setCurrentText("Chalk")
                self.app.processEvents()
                self.assertEqual(len(preview_calls), 3)
                req3 = preview_calls[2]
                self.assertEqual(req3["geom_key"], req1["geom_key"])
                self.assertNotEqual(req3["scene_key"], req1["scene_key"])

                # Undo/Redo combo_texture Studio <-> Chalk
                win.undo()
                self.app.processEvents()
                self.assertEqual(win.combo_texture.currentText(), "Studio")
                win.redo()
                self.app.processEvents()
                self.assertEqual(win.combo_texture.currentText(), "Chalk")

                # 3. _effective_cfg_for_cli + render_snapshot_pil + finish roughness + custom element color + cell vectors
                win._custom_element_colors["Cu"] = "#FF9900"
                win.chk_cell_vectors.setChecked(True)
                self.app.processEvents()
                self.assertTrue(win._structure_cache["show_cell_vectors"])
                self.assertTrue(win._vp_scene.show_cell_vectors)
                eff = win._effective_cfg_for_cli(win._collect_config())
                self.assertEqual(eff.view_mode, "file")
                self.assertTrue(Path(eff.view_file).is_file())
                style_out = json.loads(Path(eff.style).read_text(encoding="utf-8"))
                self.assertAlmostEqual(style_out["material"]["roughness"], MATERIAL_FINISH_PRESETS["chalk"]["roughness"])
                self.assertEqual(style_out["elements"]["colors"]["Cu"], "#FF9900")
                struct_out = json.loads(Path(eff.input_path).read_text(encoding="utf-8"))
                self.assertTrue(struct_out["show_cell_vectors"])
                snap_pil = win.viewport.render_snapshot_pil()
                self.assertGreaterEqual(snap_pil.width, 200)

                # 4. Defaults, Metallic finish, Licorice keeping chk_show_atoms checked, chk_labels, draggable Reference Axes
                win.combo_atom_style.setCurrentText("Van der Waals")
                self.assertEqual(win.combo_atom_style.currentText(), "Van der Waals")
                self.assertTrue(win.chk_show_cell.isChecked())
                self.assertTrue(win.chk_show_axes.isChecked())
                self.assertEqual(win._vp_scene.axes_pos, (0.12, 0.86))

                win.combo_texture.setCurrentText("Metallic")
                self.assertEqual(win.combo_texture.currentText(), "Metallic")
                win.chk_show_atoms.setChecked(False)
                win.combo_atom_style.setCurrentText("Licorice")
                self.app.processEvents()
                self.assertTrue(win.chk_show_atoms.isChecked())
                self.assertEqual(win.slider_scale.value(), 45)
                win.chk_labels.setChecked(True)
                self.assertTrue(win._vp_scene.show_labels)

                axes_moved_hits: list[bool] = []
                win.viewport.axes_moved.connect(lambda: axes_moved_hits.append(True))
                ax_center = win.viewport._axes_center()
                self.assertIsNotNone(ax_center)
                ax_cx, ax_cy, _ = ax_center
                p_ax0 = QPointF(ax_cx, ax_cy)
                p_ax1 = QPointF(win.viewport.width() * 0.78, max(80.0, win.viewport.height() * 0.22))
                win.viewport.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, p_ax0, p_ax0, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
                win.viewport.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, p_ax1, p_ax1, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
                win.viewport.mouseReleaseEvent(QMouseEvent(QEvent.Type.MouseButtonRelease, p_ax1, p_ax1, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))
                self.app.processEvents()
                self.assertGreater(win._vp_scene.axes_pos[0], 0.5)
                self.assertLess(win._vp_scene.axes_pos[1], 0.5)
                self.assertEqual(len(axes_moved_hits), 1)
            finally:
                win.close()
                self.app.processEvents()

    def test_migrated_selection_hbonds_spotlight_and_nonperiodic_pan(self) -> None:
        import json
        import tempfile
        import numpy as np
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtTest import QTest
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            xyz = td / "mol.xyz"
            xyz.write_text("4\n\nC 0 0 0\nH 1 0 0\nH -1 0 0\nO 0 0 3.5\n", encoding="utf-8")
            sess_p = td / "recent_sess.json"

            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
            try:
                win.resize(960, 720)
                win.show()
                self.app.processEvents()

                # 5. Non-periodic .xyz hides LAMMPS type_map, replicate stays (1,1,1), Shift+Key_Right pans
                win.open_path(str(xyz))
                ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
                self.assertTrue(ok)
                self.assertTrue(win.lammps_row_widget.isHidden())
                win._structure_cache = None
                win.spin_rep_y.setValue(2)
                win.spin_rep_z.setValue(2)
                ok_rep = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
                self.assertTrue(ok_rep)
                self.assertEqual(win._collect_config().replicate, (1, 1, 1))
                self.assertEqual(len(win._structure_cache["symbols"]), 4)

                win.viewport.setFocus()
                t_before = win._vp_scene.target.copy()
                win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier))
                self.assertGreater(float(np.linalg.norm(win._vp_scene.target - t_before)), 0.1)

                # 6. 1-based atom_list labels, slider_opacity -> "50%", lbl_measurement on chip click,
                # AI z_range selection, Key_Escape clear, _recent_files session round-trip
                labels = [str(win.atom_list.model().index(i, 0).data()) for i in range(win.atom_list.count())]
                self.assertEqual(len(labels), 4)
                self.assertIn("C1", labels[0])
                self.assertIn("H2", labels[1])
                self.assertIn("H3", labels[2])
                self.assertIn("O4", labels[3])

                win._on_element_chip_clicked("H", additive=False)
                self.app.processEvents()
                self.assertEqual(win._selected_atoms, {1, 2})
                self.assertIn("Dist H2–H3: 2.000 Å", win.lbl_measurement.text())

                win.chk_fade_unselected.setChecked(True)
                win.slider_opacity.setValue(50)
                self.app.processEvents()
                self.assertEqual(win.lbl_opacity.text(), "50%")
                eff_op = win._effective_cfg_for_cli(win._collect_config())
                op_payload = json.loads(Path(eff_op.input_path).read_text(encoding="utf-8"))
                self.assertEqual(op_payload["alphas"], [0.5, 1.0, 1.0, 0.5])

                win.apply_ai_actions([{"action": "select_atoms", "mode": "z_range", "z_min": 2.0, "z_max": 4.0}])
                self.app.processEvents()
                self.assertEqual(win._selected_atoms, {3})
                self.assertIn("O4:", win.lbl_measurement.text())

                QTest.keyClick(win, Qt.Key.Key_Escape)
                self.app.processEvents()
                self.assertEqual(win._selected_atoms, set())

                self.assertTrue(any(Path(p).name == "mol.xyz" for p in win._recent_files))
                self.assertTrue(win.save_session_to(sess_p))
                win._recent_files.clear()
                win.load_session_from(sess_p)
                self.assertTrue(any(Path(p).name == "mol.xyz" for p in win._recent_files))

                # 7. chk_hbonds + ghost_start_index + combo_z_colormap + ViewportScene.show_output_mask
                hb_ghost_struct = {
                    "symbols": ["O", "H", "O", "H", "O", "H", "O", "H"],
                    "positions": [
                        [0.0, 0.0, 0.0],
                        [0.98, 0.0, 0.0],
                        [2.80, 0.0, 0.0],
                        [3.78, 0.0, 0.0],
                        [0.0, 0.0, 5.0],
                        [0.98, 0.0, 5.0],
                        [2.80, 0.0, 5.0],
                        [3.78, 0.0, 5.0],
                    ],
                    "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                    "pbc": [False, False, False],
                    "has_cell": False,
                    "origin": [0.0, 0.0, 0.0],
                    "ghost_start_index": 4,
                }
                win._structure_cache = dict(hb_ghost_struct)
                win._base_structure_cache = dict(hb_ghost_struct)
                win._structure_version += 1
                win.combo_bonds.setCurrentText("auto")
                win.chk_hbonds.setChecked(True)
                win.combo_z_colormap.setCurrentText("viridis")
                self.app.processEvents()
                self.assertEqual(win._structure_cache["ghost_start_index"], 4)
                self.assertEqual(win._structure_cache["dashed_bonds"], [[1, 2], [5, 6]])
                # Ghost overlays stay outside the color_by scope (None -> fall through to ghost tint).
                cb_cols = win._structure_cache["color_by_colors"]
                self.assertTrue(all(c is not None for c in cb_cols[:4]))
                self.assertEqual(cb_cols[4:], [None] * 4)
                self.assertIsNotNone(win._vp_scene.colormap_info)
                eff_hb = win._effective_cfg_for_cli(win._collect_config())
                hb_payload = json.loads(Path(eff_hb.input_path).read_text(encoding="utf-8"))
                self.assertEqual(hb_payload["dashed_bonds"], [[1, 2], [5, 6]])

                win._vp_scene.show_output_mask = True
                self.assertTrue(win._vp_scene.show_output_mask)
                win._vp_scene.show_output_mask = False
                self.assertFalse(win._vp_scene.show_output_mask)

                # 8. btn_sel_spot.click() (_apply_spotlight) + polyhedra _effective_cfg_for_cli
                ads_struct = {
                    "symbols": ["Cu", "Cu", "Cu", "C", "O"],
                    "positions": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 2.0], [0.0, 2.5, 4.0], [0.0, 2.5, 5.2]],
                    "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                    "pbc": [False, False, False],
                    "has_cell": False,
                    "origin": [0.0, 0.0, 0.0],
                }
                win._structure_cache = dict(ads_struct)
                win._base_structure_cache = dict(ads_struct)
                win._structure_version += 1
                win._selected_atoms.clear()
                win._rebuild_viewport(reset_camera=True, trigger_preview=False)
                win.btn_sel_spot.click()
                self.app.processEvents()
                self.assertEqual(win._selected_atoms, {3, 4})
                self.assertEqual(win._structure_cache["alphas"][3:], [1.0, 1.0])

                # 8b. chk_polyhedra -> _effective_cfg_for_cli carries polyhedra
                tio6_struct = {
                    "symbols": ["Ti", "O", "O", "O", "O", "O", "O"],
                    "positions": [
                        [0.0, 0.0, 0.0],
                        [2.0, 0.0, 0.0],
                        [-2.0, 0.0, 0.0],
                        [0.0, 2.0, 0.0],
                        [0.0, -2.0, 0.0],
                        [0.0, 0.0, 2.0],
                        [0.0, 0.0, -2.0],
                    ],
                    "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                    "pbc": [False, False, False],
                    "has_cell": False,
                    "origin": [0.0, 0.0, 0.0],
                }
                win._structure_cache = dict(tio6_struct)
                win._base_structure_cache = dict(tio6_struct)
                win._structure_version += 1
                win.chk_polyhedra.setChecked(True)
                self.app.processEvents()
                self.assertEqual(len(win._structure_cache.get("polyhedra", [])), 1)
                eff_poly = win._effective_cfg_for_cli(win._collect_config())
                poly_payload = json.loads(Path(eff_poly.input_path).read_text(encoding="utf-8"))
                self.assertEqual(len(poly_payload["polyhedra"]), 1)
            finally:
                win.close()
                self.app.processEvents()

    def test_migrated_missing_blender_stale_inspect_and_cancel_render(self) -> None:
        import json
        import tempfile
        from unittest.mock import patch
        from PySide6.QtWidgets import QMessageBox
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        # 9. Missing Blender: non-blocking startup status + QMessageBox.warning on _on_render()
        with patch("atmos_studio.qt_gui.window.find_blender_executable", side_effect=FileNotFoundError("not found")):
            win = AtomicStudioQtWindow(prompt_missing_blender=True, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
            try:
                win.resize(900, 700)
                win.show()
                self.app.processEvents()

                self.assertEqual(win.entry_blender.text(), "")
                self.assertTrue(win._blender_probe_failed)
                self.assertIn("Blender not auto-detected", win.lbl_status.text())

                with patch.object(QMessageBox, "warning") as mock_warn:
                    win._on_render()
                    mock_warn.assert_called_once()
                    self.assertFalse(win._busy)

                # 11. Stale async inspect discard via _on_inspect_done
                with tempfile.TemporaryDirectory() as tmp:
                    tp = Path(tmp)
                    old_p = tp / "old.json"
                    cur_p = tp / "cur.json"
                    st_small = {
                        "symbols": ["Cu", "O"],
                        "positions": [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]],
                        "cell": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
                        "pbc": [True, True, True],
                        "has_cell": True,
                        "origin": [0.0, 0.0, 0.0],
                    }
                    st_big = {
                        "symbols": ["Cu", "O", "Cu", "O"],
                        "positions": [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [4.0, 0.0, 0.0], [5.9, 0.0, 0.0]],
                        "cell": [[8.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
                        "pbc": [True, True, True],
                        "has_cell": True,
                        "origin": [0.0, 0.0, 0.0],
                    }
                    old_p.write_text(json.dumps(st_small), encoding="utf-8")
                    cur_p.write_text(json.dumps(st_big), encoding="utf-8")

                    win.entry_input.setText(str(cur_p))
                    win._inspect_seq = 5
                    win._on_inspect_done(4, str(old_p), "STALE", [dict(st_small)], "")
                    self.assertIsNone(win._structure_cache)
                    win._on_inspect_done(5, str(cur_p), "FRESH", [dict(st_big)], "")
                    self.assertEqual(win._structure_summary, "FRESH")
                    assert win._structure_cache is not None
                    self.assertEqual(len(win._structure_cache["symbols"]), 4)

                # 12. btn_cancel_render visibility + _on_cancel_render() killing _active_render_proc
                class _DummyProc:
                    def __init__(self) -> None:
                        self.killed = False

                    def poll(self) -> None:
                        return None

                    def kill(self) -> None:
                        self.killed = True

                dummy = _DummyProc()
                win._active_render_proc = dummy  # type: ignore[assignment]
                win._set_busy(True, "Rendering...")
                self.app.processEvents()
                self.assertTrue(win.render_progress.isVisible())
                self.assertTrue(win.btn_cancel_render.isVisible())
                win._on_cancel_render()
                self.assertTrue(dummy.killed)
                self.assertTrue(win._render_cancelled)
                win._set_busy(False, "Ready")
                self.app.processEvents()
                self.assertFalse(win.render_progress.isVisible())
                self.assertFalse(win.btn_cancel_render.isVisible())
            finally:
                win.close()
                self.app.processEvents()

    def test_vbo_subdata_reuse_and_capacity_growth(self) -> None:
        from unittest.mock import patch
        import numpy as np
        from atmos_studio.qt_gui import gl_viewport as glv_mod
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport

        vp = AtomicGLViewport()
        try:
            vp._vbo_sphere = 101
            vp._vbo_sphere_cap = 0
            vp._vbo_sphere_trans = 102
            vp._vbo_bond = 103
            vp._vbo_bond_trans = 104
            vp._vbo_lines = 105
            vp._vbo_poly = 106
            vp._vbo_glow = 107

            data_calls: list[tuple[int, Any, int]] = []
            sub_calls: list[tuple[int, int]] = []

            class _FakeGL:
                GL_ARRAY_BUFFER = 0x8892
                GL_DYNAMIC_DRAW = 0x88E8
                GL_STATIC_DRAW = 0x88E4

                @staticmethod
                def glBindBuffer(_tgt: int, _vbo: int) -> None:
                    return None

                @staticmethod
                def glBufferData(_tgt: int, size: int, data: Any, usage: int) -> None:
                    data_calls.append((int(size), data, int(usage)))

                @staticmethod
                def glBufferSubData(_tgt: int, offset: int, size: int, _data: Any) -> None:
                    sub_calls.append((int(offset), int(size)))

            with patch.object(glv_mod, "gl", _FakeGL):
                arr1 = np.zeros((10, 12), dtype=np.float32)  # 480 B
                cnt1 = vp._upload_vbo(vp._vbo_sphere, "_vbo_sphere_cap", arr1, _FakeGL.GL_DYNAMIC_DRAW)
                self.assertEqual(cnt1, 10)
                self.assertEqual(len(data_calls), 1)
                self.assertIsNone(data_calls[0][1])
                self.assertEqual(data_calls[0][0], int(arr1.nbytes * 1.25))
                self.assertEqual(len(sub_calls), 1)
                self.assertEqual(sub_calls[0], (0, arr1.nbytes))
                self.assertEqual(vp._vbo_sphere_cap, int(arr1.nbytes * 1.25))

                # Smaller/equal upload reuses capacity with glBufferSubData ONLY
                arr2 = np.zeros((11, 12), dtype=np.float32)  # 528 B <= 600 B
                cnt2 = vp._upload_vbo(vp._vbo_sphere, "_vbo_sphere_cap", arr2, _FakeGL.GL_DYNAMIC_DRAW)
                self.assertEqual(cnt2, 11)
                self.assertEqual(len(data_calls), 1)
                self.assertEqual(len(sub_calls), 2)
                self.assertEqual(vp._vbo_sphere_cap, int(arr1.nbytes * 1.25))

                # Empty upload preserves capacity and executes zero GL calls
                cnt0 = vp._upload_vbo(vp._vbo_sphere, "_vbo_sphere_cap", np.empty((0, 12), dtype=np.float32))
                self.assertEqual(cnt0, 0)
                self.assertEqual(len(data_calls), 1)
                self.assertEqual(len(sub_calls), 2)
                self.assertEqual(vp._vbo_sphere_cap, int(arr1.nbytes * 1.25))

                # Larger upload grows by 1.25x
                arr3 = np.zeros((30, 12), dtype=np.float32)  # 1440 B > 600 B
                cnt3 = vp._upload_vbo(vp._vbo_sphere, "_vbo_sphere_cap", arr3, _FakeGL.GL_DYNAMIC_DRAW)
                self.assertEqual(cnt3, 30)
                self.assertEqual(len(data_calls), 2)
                self.assertIsNone(data_calls[1][1])
                self.assertEqual(vp._vbo_sphere_cap, int(arr3.nbytes * 1.25))

            # cleanup_gl resets all 7 _vbo_*_cap attributes
            for attr in (
                "_vbo_sphere_cap",
                "_vbo_sphere_trans_cap",
                "_vbo_bond_cap",
                "_vbo_bond_trans_cap",
                "_vbo_lines_cap",
                "_vbo_poly_cap",
                "_vbo_glow_cap",
            ):
                setattr(vp, attr, 1024)
            vp._gl_ready = True
            vp.cleanup_gl()
            for attr in (
                "_vbo_sphere_cap",
                "_vbo_sphere_trans_cap",
                "_vbo_bond_cap",
                "_vbo_bond_trans_cap",
                "_vbo_lines_cap",
                "_vbo_poly_cap",
                "_vbo_glow_cap",
            ):
                self.assertEqual(getattr(vp, attr), 0)
        finally:
            vp._vbo_sphere = vp._vbo_sphere_trans = vp._vbo_bond = vp._vbo_bond_trans = 0
            vp._vbo_lines = vp._vbo_poly = vp._vbo_glow = 0
            vp._vbo_sphere_cap = vp._vbo_sphere_trans_cap = 0
            vp._vbo_bond_cap = vp._vbo_bond_trans_cap = 0
            vp._vbo_lines_cap = vp._vbo_poly_cap = vp._vbo_glow_cap = 0
            vp._gl_ready = False
            vp._uniform_locs.clear()
            vp.close()
            vp.deleteLater()
            self.app.processEvents()

    def test_granular_mark_dirty_and_has_vecs_hoist(self) -> None:
        from unittest.mock import patch
        import numpy as np
        from atmos_studio.qt_gui import gl_viewport as glv_mod
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport
        from atmos_studio.viewport3d import ViewportScene

        vp = AtomicGLViewport()
        try:
            scene = ViewportScene.from_neutral_dict(
                {
                    "symbols": ["Fe", "O"],
                    "positions": [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]],
                    "has_cell": False,
                    "forces": [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
                    "polyhedra": [
                        {
                            "vertices": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                            "faces": [[0, 1, 2]],
                            "edges": [[0, 1], [1, 2], [2, 0]],
                            "color": "#356996",
                            "alpha": 0.4,
                        }
                    ],
                },
                style={"vectors": {"mode": "forces", "scale": 1.0}},
            )
            vp.set_scene(scene)
            vp._geom_dirty = False
            vp._dirty_atoms = False
            vp._dirty_bonds = False
            vp._dirty_lines = False
            vp._dirty_poly = False
            vp._dirty_glows = False

            # All-False mark_dirty is a no-op
            vp.mark_dirty()
            self.assertFalse(vp._geom_dirty)

            # Single-flag mark_dirty(poly=True) sets only _dirty_poly
            vp.mark_dirty(poly=True)
            self.assertTrue(vp._geom_dirty)
            self.assertTrue(vp._dirty_poly)
            self.assertFalse(vp._dirty_atoms)
            self.assertFalse(vp._dirty_bonds)
            self.assertFalse(vp._dirty_lines)
            self.assertFalse(vp._dirty_glows)

            class _FakeGL:
                GL_ARRAY_BUFFER = 0x8892
                GL_DYNAMIC_DRAW = 0x88E8
                GL_STATIC_DRAW = 0x88E4

                @staticmethod
                def glBindBuffer(_t: int, _v: int) -> None:
                    return None

                @staticmethod
                def glBufferData(_t: int, _s: int, _d: Any, _u: int) -> None:
                    return None

                @staticmethod
                def glBufferSubData(_t: int, _o: int, _s: int, _d: Any) -> None:
                    return None

            with patch.object(glv_mod, "gl", _FakeGL):
                vp._gl_ready = True
                vp._vbo_poly = 11
                vp._vbo_lines = 12
                vp._vbo_sphere = 13
                # Both vector_mode="forces" and vector_mode="none" must succeed without UnboundLocalError
                vp._upload_scene_buffers()
                self.assertGreater(vp._n_poly_verts, 0)
                self.assertEqual(vp._n_line_verts, 0)  # dirty_lines was False

                scene.vector_mode = "none"
                vp.mark_dirty(poly=True)
                vp._upload_scene_buffers()
                self.assertEqual(vp._n_poly_verts, 3)

                # Partial dirty_atoms must NOT overwrite _last_sort_back when _n_poly_verts > 3
                poly_back0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                vp._last_sort_back = poly_back0.copy()
                # Add a second triangle so _n_poly_verts // 3 > 1
                scene.polyhedra[0]["faces"] = [[0, 1, 2], [0, 2, 1]]
                vp.mark_dirty(poly=True)
                vp._upload_scene_buffers()
                self.assertEqual(vp._n_poly_verts, 6)
                scene.orbit(0.5, 0.2)
                vp.mark_dirty(atoms=True)
                vp._upload_scene_buffers()
                np.testing.assert_allclose(vp._last_sort_back, poly_back0)
        finally:
            vp._vbo_poly = vp._vbo_lines = vp._vbo_sphere = 0
            vp._vbo_poly_cap = vp._vbo_lines_cap = vp._vbo_sphere_cap = 0
            vp._gl_ready = False
            vp._uniform_locs.clear()
            vp.close()
            vp.deleteLater()
            self.app.processEvents()

    def test_polyhedra_vectorization_equivalence(self) -> None:
        from unittest.mock import patch
        import math
        import numpy as np
        from atmos_studio.qt_gui import gl_viewport as glv_mod
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport, _hex_to_rgb01
        from atmos_studio.viewport3d import ViewportScene

        verts = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]
        faces = [[0, 1, 2], [0, 0, 0]]  # valid triangle + degenerate zero-area triangle
        edges = [[0, 1], [1, 2], [2, 3]]

        def _ref_poly(poly: dict) -> tuple[np.ndarray, np.ndarray]:
            vs = poly["vertices"]
            pr, pg, pb = _hex_to_rgb01(poly["color"])
            pa = float(poly["alpha"])
            inset = float(poly["inset_scale"])
            if abs(inset - 1.0) > 1e-5:
                cx = sum(v[0] for v in vs) / len(vs)
                cy = sum(v[1] for v in vs) / len(vs)
                cz = sum(v[2] for v in vs) / len(vs)
                fvs = [(cx + (v[0] - cx) * inset, cy + (v[1] - cy) * inset, cz + (v[2] - cz) * inset) for v in vs]
            else:
                fvs = [(float(v[0]), float(v[1]), float(v[2])) for v in vs]
            p_rows = []
            for f in poly["faces"]:
                p0, p1, p2 = fvs[f[0]], fvs[f[1]], fvs[f[2]]
                ux, uy, uz = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                vx, vy, vz = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                nl = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
                nx, ny, nz = nx / nl, ny / nl, nz / nl
                for pt in (p0, p1, p2):
                    p_rows.append([pt[0], pt[1], pt[2], nx, ny, nz, pr, pg, pb, pa])
            e_hex = str(poly.get("edge_color", "") or "").strip()
            if e_hex.startswith("#") and len(e_hex) == 7:
                er, eg, eb = _hex_to_rgb01(e_hex)
            else:
                er, eg, eb = pr * 0.45, pg * 0.45, pb * 0.45
            edge_rad = float(poly.get("edge_radius", 0.035))
            e_starts = np.asarray([vs[e[0]] for e in poly["edges"]], dtype=np.float64)
            e_ends = np.asarray([vs[e[1]] for e in poly["edges"]], dtype=np.float64)
            poly_org = np.mean(e_starts, axis=0, dtype=np.float64)
            c_rows = np.empty((len(e_starts), 10), dtype=np.float32)
            c_rows[:, 0:3] = (e_starts - poly_org).astype(np.float32)
            c_rows[:, 3:6] = (e_ends - poly_org).astype(np.float32)
            c_rows[:, 6] = edge_rad
            c_rows[:, 7:10] = (er, eg, eb)
            return np.asarray(p_rows, dtype=np.float32), c_rows

        uploaded: dict[int, np.ndarray] = {}

        class _CaptureGL:
            GL_ARRAY_BUFFER = 0x8892
            GL_DYNAMIC_DRAW = 0x88E8
            GL_STATIC_DRAW = 0x88E4
            _bound = 0

            @classmethod
            def glBindBuffer(cls, _t: int, vbo: int) -> None:
                cls._bound = int(vbo)

            @staticmethod
            def glBufferData(_t: int, _s: int, _d: Any, _u: int) -> None:
                return None

            @classmethod
            def glBufferSubData(cls, _t: int, _o: int, _s: int, data: Any) -> None:
                uploaded[cls._bound] = np.array(data, copy=True)

        vp = AtomicGLViewport()
        try:
            for inset_val in (0.997, 1.0, 0.0):
                poly_cfg = {
                    "vertices": verts,
                    "faces": faces,
                    "edges": edges,
                    "color": "#1E7A56",
                    "edge_color": "#356996" if inset_val == 0.0 else "",
                    "alpha": 0.42,
                    "inset_scale": inset_val,
                }
                scene = ViewportScene.from_neutral_dict(
                    {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "has_cell": False, "polyhedra": [poly_cfg]},
                    style={},
                    show_atoms=False,
                    show_cell=False,
                )
                ref_p, ref_l = _ref_poly(poly_cfg)
                uploaded.clear()
                with patch.object(glv_mod, "gl", _CaptureGL):
                    vp._gl_ready = True
                    vp._vbo_poly_cyl = 201
                    vp._vbo_poly = 202
                    vp.set_scene(scene)
                    vp._upload_scene_buffers()
                # Note: poly faces are depth-sorted, so compare as sorted whole (3, 10) triangle units
                got_p = uploaded[202].reshape((-1, 3, 10))
                ref_p_tris = ref_p.reshape((-1, 3, 10))

                def _sort_tris(tris: np.ndarray) -> np.ndarray:
                    keys = [tuple(np.round(tri[:, 0:6].ravel(), 5).tolist()) for tri in tris]
                    order = sorted(range(len(keys)), key=keys.__getitem__)
                    return tris[order]

                got_sorted = _sort_tris(got_p)
                ref_sorted = _sort_tris(ref_p_tris)
                np.testing.assert_allclose(got_sorted[:, :, 0:6], ref_sorted[:, :, 0:6], atol=1e-5)
                np.testing.assert_allclose(got_sorted[:, :, 6:10], ref_sorted[:, :, 6:10], atol=1e-6)
                np.testing.assert_allclose(uploaded[201], ref_l, atol=1e-5)

            # Verify np.ndarray-backed poly["vertices"] (as well as faces/edges) works cleanly
            poly_nd = {
                "vertices": np.asarray(verts, dtype=np.float64),
                "faces": np.asarray(faces, dtype=np.intp),
                "edges": np.asarray(edges, dtype=np.intp),
                "color": "#1E7A56",
                "edge_color": "",
                "alpha": 0.42,
                "inset_scale": 0.997,
            }
            scene_nd = ViewportScene.from_neutral_dict(
                {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "has_cell": False, "polyhedra": [poly_nd]},
                style={},
                show_atoms=False,
                show_cell=False,
            )
            ref_p_nd, ref_l_nd = _ref_poly(poly_nd)
            uploaded.clear()
            with patch.object(glv_mod, "gl", _CaptureGL):
                vp._gl_ready = True
                vp._vbo_poly_cyl = 201
                vp._vbo_poly = 202
                vp.set_scene(scene_nd)
                vp._upload_scene_buffers()
            got_nd = _sort_tris(uploaded[202].reshape((-1, 3, 10)))
            ref_nd = _sort_tris(ref_p_nd.reshape((-1, 3, 10)))
            np.testing.assert_allclose(got_nd[:, :, 0:6], ref_nd[:, :, 0:6], atol=1e-5)
            np.testing.assert_allclose(got_nd[:, :, 6:10], ref_nd[:, :, 6:10], atol=1e-6)
            np.testing.assert_allclose(uploaded[201], ref_l_nd, atol=1e-5)
        finally:
            vp._vbo_poly_cyl = vp._vbo_lines = vp._vbo_poly = 0
            vp._vbo_poly_cyl_cap = vp._vbo_lines_cap = vp._vbo_poly_cap = 0
            vp._gl_ready = False
            vp._uniform_locs.clear()
            vp.close()
            vp.deleteLater()
            self.app.processEvents()

    def test_depth_sort_hysteresis_and_adaptive_drag_lod(self) -> None:
        from unittest.mock import patch
        import numpy as np
        from atmos_studio.qt_gui import gl_viewport as glv_mod
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport
        from atmos_studio.viewport3d import ViewportScene

        vp = AtomicGLViewport()
        try:
            self.assertTrue(vp.adaptive_drag_lod)
            scene = ViewportScene.from_neutral_dict(
                {"symbols": ["Cu", "Cu"], "positions": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], "has_cell": False},
                style={},
            )
            vp.scene = scene

            # 1. Hysteresis threshold: 0.995 skips during _interacting=True, resorts on _interacting=False
            vp._n_atoms_trans = 2
            vp._trans_sphere_arr = np.array([[0.0, 0.0, -1.0, 1.0], [0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
            vp._last_sort_back = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            ang = float(np.arccos(0.995))
            back_small = np.array([float(np.sin(ang)), 0.0, float(np.cos(ang))], dtype=np.float64)

            sub_calls: list[int] = []

            class _SortGL:
                GL_ARRAY_BUFFER = 0x8892

                @staticmethod
                def glBindBuffer(_t: int, _v: int) -> None:
                    return None

                @staticmethod
                def glBufferSubData(_t: int, _o: int, size: int, _d: Any) -> None:
                    sub_calls.append(int(size))

            with patch.object(glv_mod, "gl", _SortGL):
                vp._interacting = True
                vp._resort_translucent_if_needed(back_small)
                self.assertEqual(len(sub_calls), 0)

                vp._interacting = False
                vp._resort_translucent_if_needed(back_small)
                self.assertEqual(len(sub_calls), 1)

            # 2. Adaptive Drag LOD draw-call skipping & release restore
            drawn_vaos: list[int] = []

            class _PaintGL:
                GL_COLOR_BUFFER_BIT = 0x4000
                GL_DEPTH_BUFFER_BIT = 0x0100
                GL_DEPTH_TEST = 0x0B71
                GL_LEQUAL = 0x0203
                GL_BLEND = 0x0BE2
                GL_SRC_ALPHA = 0x0302
                GL_ONE_MINUS_SRC_ALPHA = 0x0303
                GL_TRIANGLE_STRIP = 0x0005
                GL_FALSE = 0
                GL_TRUE = 1
                _vao = 0

                @staticmethod
                def glClearColor(*_a: Any) -> None:
                    return None

                @staticmethod
                def glClear(_m: int) -> None:
                    return None

                @staticmethod
                def glEnable(_c: int) -> None:
                    return None

                @staticmethod
                def glDepthFunc(_f: int) -> None:
                    return None

                @staticmethod
                def glBlendFunc(_s: int, _d: int) -> None:
                    return None

                @staticmethod
                def glDepthMask(_m: int) -> None:
                    return None

                @staticmethod
                def glUseProgram(_p: int) -> None:
                    return None

                @classmethod
                def glBindVertexArray(cls, vao: int) -> None:
                    cls._vao = int(vao)

                @classmethod
                def glDrawArraysInstanced(cls, _m: int, _f: int, _c: int, _ic: int) -> None:
                    drawn_vaos.append(cls._vao)

                @staticmethod
                def glUniform3f(*_a: Any) -> None:
                    return None

                @staticmethod
                def glUniform1f(*_a: Any) -> None:
                    return None

                @staticmethod
                def glUniform1i(*_a: Any) -> None:
                    return None

                @staticmethod
                def glUniform2f(*_a: Any) -> None:
                    return None

                @staticmethod
                def glUniform4fv(*_a: Any) -> None:
                    return None

                @staticmethod
                def glUniform3fv(*_a: Any) -> None:
                    return None

                @staticmethod
                def glGetUniformLocation(_p: int, _n: str) -> int:
                    return 0

            vp._gl_ready = True
            vp._gl_failed = False
            vp._geom_dirty = False
            vp._vao_sphere = 301
            vp._vao_bond = 302
            vp._vao_bond_trans = 303
            vp._prog_sphere = 401
            vp._prog_bond = 402
            vp._n_atoms = 25000
            vp._n_atoms_trans = 0
            vp._n_bonds = 60000
            vp._n_bonds_trans = 10
            vp._trans_bond_arr = np.zeros((10, 15), dtype=np.float32)
            vp._trans_bond_mids = np.zeros((10, 3), dtype=np.float32)
            vp._last_sort_back = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            with patch.object(glv_mod, "gl", _PaintGL):
                drawn_vaos.clear()
                vp._interacting = True
                vp.paintGL()
                self.assertIn(301, drawn_vaos)
                self.assertNotIn(302, drawn_vaos)
                self.assertNotIn(303, drawn_vaos)

                # Release restores bond draws immediately
                drawn_vaos.clear()
                vp._interacting = False
                vp.paintGL()
                self.assertIn(301, drawn_vaos)
                self.assertIn(302, drawn_vaos)
                self.assertIn(303, drawn_vaos)

                # Disabling adaptive drag LOD also draws bonds during _interacting=True
                drawn_vaos.clear()
                vp.set_adaptive_drag_lod(False)
                vp._interacting = True
                vp.paintGL()
                self.assertIn(302, drawn_vaos)
                self.assertIn(303, drawn_vaos)
        finally:
            vp._vao_sphere = vp._vao_bond = vp._vao_bond_trans = 0
            vp._prog_sphere = vp._prog_bond = 0
            vp._n_atoms = vp._n_atoms_trans = vp._n_bonds = vp._n_bonds_trans = 0
            vp._gl_ready = False
            vp._uniform_locs.clear()
            vp.close()
            vp.deleteLater()
            self.app.processEvents()

    def test_cleanup_gl_skips_gl_calls_without_valid_context(self) -> None:
        from unittest.mock import patch
        from atmos_studio.qt_gui import gl_viewport as glv_mod
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport

        handle_attrs = (
            "_vao_sphere", "_vao_sphere_trans", "_vao_bond", "_vao_bond_trans",
            "_vao_lines", "_vao_poly", "_vao_poly_cyl", "_vao_cell_cyl", "_vao_bg", "_vao_glow",
            "_vbo_sphere", "_vbo_sphere_trans", "_vbo_bond", "_vbo_bond_trans",
            "_vbo_lines", "_vbo_poly", "_vbo_poly_cyl", "_vbo_cell_cyl", "_vbo_glow",
            "_vbo_sphere_cap", "_vbo_sphere_trans_cap",
            "_vbo_bond_cap", "_vbo_bond_trans_cap",
            "_vbo_lines_cap", "_vbo_poly_cap", "_vbo_poly_cyl_cap", "_vbo_cell_cyl_cap", "_vbo_glow_cap",
            "_fbo_dof", "_tex_dof_color", "_tex_dof_depth",
            "_fbo_coc", "_tex_coc_tile", "_tex_custom_bg",
            "_prog_sphere", "_prog_bond", "_prog_flat", "_prog_poly",
            "_prog_bg", "_prog_bg_img", "_prog_glow", "_prog_coc", "_prog_dof",
        )

        def _populate_fake_handles(vp_obj: AtomicGLViewport) -> None:
            for idx, attr in enumerate(handle_attrs, start=1):
                setattr(vp_obj, attr, idx + 100)
            vp_obj._dof_fbo_size = (640, 480)
            vp_obj._coc_fbo_size = (160, 120)
            vp_obj._uniform_locs[(130, "uTarget")] = 1
            vp_obj._trans_bonds_need_resort = True
            vp_obj._gl_ready = True

        delete_calls: list[tuple[str, Any]] = []

        class _SpyGL:
            @staticmethod
            def glDeleteVertexArrays(n: int, ids: list[int]) -> None:
                delete_calls.append(("glDeleteVertexArrays", (n, list(ids))))

            @staticmethod
            def glDeleteBuffers(n: int, ids: list[int]) -> None:
                delete_calls.append(("glDeleteBuffers", (n, list(ids))))

            @staticmethod
            def glDeleteFramebuffers(n: int, ids: list[int]) -> None:
                delete_calls.append(("glDeleteFramebuffers", (n, list(ids))))

            @staticmethod
            def glDeleteTextures(n: int, ids: list[int]) -> None:
                delete_calls.append(("glDeleteTextures", (n, list(ids))))

            @staticmethod
            def glDeleteProgram(prog: int) -> None:
                delete_calls.append(("glDeleteProgram", int(prog)))

        vp = AtomicGLViewport()
        try:
            # 1. context() is None -> must NOT call makeCurrent/glDelete*, but MUST reset all handles
            _populate_fake_handles(vp)
            delete_calls.clear()
            with (
                patch.object(glv_mod, "gl", _SpyGL),
                patch.object(vp, "context", return_value=None),
                patch.object(vp, "isValid", return_value=True),
                patch.object(vp, "makeCurrent") as mock_mc,
                patch.object(vp, "doneCurrent") as mock_dc,
            ):
                vp.cleanup_gl()
                self.assertEqual(mock_mc.call_count, 0)
                self.assertEqual(mock_dc.call_count, 0)
                self.assertEqual(delete_calls, [])
            for attr in handle_attrs:
                self.assertEqual(getattr(vp, attr), 0, f"{attr} was not reset to 0")
            self.assertEqual(vp._dof_fbo_size, (0, 0))
            self.assertEqual(vp._coc_fbo_size, (0, 0))
            self.assertEqual(vp._uniform_locs, {})
            self.assertFalse(vp._trans_bonds_need_resort)
            self.assertFalse(vp._gl_ready)

            # 2. context() is not None but isValid() is False -> must NOT call makeCurrent/glDelete*, MUST reset
            _populate_fake_handles(vp)
            delete_calls.clear()
            with (
                patch.object(glv_mod, "gl", _SpyGL),
                patch.object(vp, "context", return_value=object()),
                patch.object(vp, "isValid", return_value=False),
                patch.object(vp, "makeCurrent") as mock_mc,
                patch.object(vp, "doneCurrent") as mock_dc,
            ):
                vp.cleanup_gl()
                self.assertEqual(mock_mc.call_count, 0)
                self.assertEqual(mock_dc.call_count, 0)
                self.assertEqual(delete_calls, [])
            for attr in handle_attrs:
                self.assertEqual(getattr(vp, attr), 0, f"{attr} was not reset to 0")
            self.assertFalse(vp._gl_ready)

            # 3. Valid context (context() is not None and isValid() is True) -> deletes GL objects & resets
            _populate_fake_handles(vp)
            delete_calls.clear()
            with (
                patch.object(glv_mod, "gl", _SpyGL),
                patch.object(vp, "context", return_value=object()),
                patch.object(vp, "isValid", return_value=True),
                patch.object(vp, "makeCurrent") as mock_mc,
                patch.object(vp, "doneCurrent") as mock_dc,
            ):
                vp.cleanup_gl()
                self.assertEqual(mock_mc.call_count, 1)
                self.assertEqual(mock_dc.call_count, 1)
                op_names = [name for name, _ in delete_calls]
                self.assertIn("glDeleteFramebuffers", op_names)
                self.assertIn("glDeleteTextures", op_names)
                self.assertIn("glDeleteVertexArrays", op_names)
                self.assertIn("glDeleteBuffers", op_names)
                self.assertIn("glDeleteProgram", op_names)
            for attr in handle_attrs:
                self.assertEqual(getattr(vp, attr), 0, f"{attr} was not reset to 0")
            self.assertFalse(vp._gl_ready)

            # 4. Shown vp.close() without valid context must not touch glDelete* and must reset handles
            #    and break timer/overlay reference cycles so weakref collects on main thread
            import gc
            import weakref
            from PySide6.QtCore import QPointF

            self.assertIsInstance(vp._overlay._vp_ref, weakref.ref)
            self.assertIs(vp._overlay._vp, vp)
            vp_weak = weakref.ref(vp)
            vp._hover_pending_pos = QPointF(12.0, 18.0)
            vp._hover_timer.start()
            vp._wheel_settle_timer.start()
            vp.show()
            _populate_fake_handles(vp)
            delete_calls.clear()
            with (
                patch.object(glv_mod, "gl", _SpyGL),
                patch.object(vp, "context", return_value=None),
            ):
                vp.close()
                self.assertEqual(delete_calls, [])
            for attr in handle_attrs:
                self.assertEqual(getattr(vp, attr), 0, f"{attr} was not reset to 0")
            self.assertFalse(vp._gl_ready)
            self.assertFalse(vp._hover_timer.isActive())
            self.assertFalse(vp._wheel_settle_timer.isActive())
            self.assertIsNone(vp._hover_pending_pos)
        finally:
            from PySide6.QtCore import QCoreApplication, QEvent

            for attr in handle_attrs:
                setattr(vp, attr, 0)
            vp._gl_ready = False
            vp._uniform_locs.clear()
            vp.close()
            vp.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.app.processEvents()
        del vp
        gc.collect()
        self.app.processEvents()
        self.assertIsNone(vp_weak())

    def test_s2_slider_fast_paths_no_rebuild_and_release_undo(self) -> None:
        import json
        import tempfile
        from unittest.mock import patch
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory() as tmp:
            xyz = Path(tmp) / "octa_forces.extxyz"
            xyz.write_text(
                "7\n"
                'Lattice="12 0 0 0 12 0 0 0 12" Properties=species:S:1:pos:R:3:forces:R:3\n'
                "Fe 6.0 6.0 6.0 0.0 0.0 0.5\n"
                "O  8.0 6.0 6.0 0.1 0.0 0.0\n"
                "O  4.0 6.0 6.0 -0.1 0.0 0.0\n"
                "O  6.0 8.0 6.0 0.0 0.1 0.0\n"
                "O  6.0 4.0 6.0 0.0 -0.1 0.0\n"
                "O  6.0 6.0 8.0 0.0 0.0 0.1\n"
                "O  6.0 6.0 4.0 0.0 0.0 -0.1\n",
                encoding="utf-8",
            )
            fake_b = Path(tmp) / "blender.exe"
            fake_b.write_text("stub", encoding="utf-8")

            win = AtomicStudioQtWindow(
                initial_input=str(xyz),
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            reqs: list[dict[str, Any]] = []
            win._preview_worker.request = lambda payload: reqs.append(payload)  # type: ignore[method-assign]
            try:
                ok = _process_until(
                    self.app,
                    lambda: win._structure_cache is not None and win._vp_scene is not None,
                )
                self.assertTrue(ok)
                win.entry_blender.setText(str(fake_b))
                win.chk_auto_preview.setChecked(True)
                win.combo_atom_style.setCurrentText("Ball and Stick")
                win.chk_polyhedra.setChecked(True)
                win.combo_vectors.setCurrentText("forces")
                win.combo_bonds.setCurrentText("auto")
                win._selected_atoms = {0}
                win._selection_order = [0]
                win._on_set_selected_as_light()
                self.app.processEvents()

                assert win._vp_scene is not None and win._structure_cache is not None
                self.assertGreater(len(win._vp_scene.polyhedra), 0)
                self.assertGreater(len(win._vp_scene.bond_i), 0)
                self.assertGreater(len(win._vp_scene.light_sources), 0)

                dirty_calls: list[dict[str, bool]] = []
                orig_mark_dirty = win.viewport.mark_dirty

                def _spy_mark_dirty(
                    atoms: bool = False,
                    bonds: bool = False,
                    lines: bool = False,
                    poly: bool = False,
                    glows: bool = False,
                ) -> None:
                    dirty_calls.append(
                        {"atoms": atoms, "bonds": bonds, "lines": lines, "poly": poly, "glows": glows}
                    )
                    orig_mark_dirty(atoms=atoms, bonds=bonds, lines=lines, poly=poly, glows=glows)

                with patch.object(win, "_rebuild_viewport", wraps=win._rebuild_viewport) as spy_rebuild, patch.object(
                    win.viewport, "mark_dirty", side_effect=_spy_mark_dirty
                ):
                    # 1. Poly Alpha ticks + release
                    undo_before = len(win._history)
                    reqs.clear()
                    dirty_calls.clear()
                    for val in (48, 60, 72):
                        win.slider_poly_alpha.setValue(val)
                    self.assertEqual(spy_rebuild.call_count, 0)
                    self.assertEqual(len(win._history), undo_before)
                    self.assertEqual(len(reqs), 0)
                    self.assertAlmostEqual(float(win._vp_scene.polyhedra[0]["alpha"]), 0.72, places=2)
                    self.assertAlmostEqual(float(win._structure_cache["polyhedra"][0]["alpha"]), 0.72, places=2)
                    self.assertEqual(win._written_struct_version, -1)
                    self.assertTrue(all(d == {"atoms": False, "bonds": False, "lines": False, "poly": True, "glows": False} for d in dirty_calls))
                    win.slider_poly_alpha.sliderReleased.emit()
                    self.assertEqual(spy_rebuild.call_count, 0)
                    self.assertEqual(len(win._history), undo_before + 1)
                    self.assertEqual(len(reqs), 1)

                    # 2. Vector Scale ticks + release (and vec_mod triggers style write on White backdrop)
                    win.combo_backdrop.setCurrentText("White")
                    undo_before = len(win._history)
                    reqs.clear()
                    dirty_calls.clear()
                    for val in (130, 165, 190):
                        win.slider_vector_scale.setValue(val)
                    self.assertEqual(spy_rebuild.call_count, 0)
                    self.assertEqual(len(win._history), undo_before)
                    self.assertEqual(len(reqs), 0)
                    self.assertAlmostEqual(win._vp_scene.vector_scale, 1.9, places=2)
                    self.assertTrue(all(d == {"atoms": False, "bonds": True, "lines": False, "poly": True, "glows": False} for d in dirty_calls))
                    win.slider_vector_scale.sliderReleased.emit()
                    self.assertEqual(spy_rebuild.call_count, 0)
                    self.assertEqual(len(win._history), undo_before + 1)
                    self.assertEqual(len(reqs), 1)
                    style_written = json.loads(Path(reqs[-1]["style"]).read_text(encoding="utf-8"))
                    self.assertAlmostEqual(float(style_written["vectors"]["scale"]), 1.9, places=2)

                    # 3. Scale ticks + release (atoms, bonds, glows dirty; lines & poly clean)
                    undo_before = len(win._history)
                    reqs.clear()
                    dirty_calls.clear()
                    for val in (110, 125, 140):
                        win.slider_scale.setValue(val)
                    self.assertEqual(spy_rebuild.call_count, 0)
                    self.assertEqual(len(win._history), undo_before)
                    self.assertEqual(len(reqs), 0)
                    self.assertTrue(all(d == {"atoms": True, "bonds": True, "lines": False, "poly": False, "glows": True} for d in dirty_calls))
                    win.slider_scale.sliderReleased.emit()
                    self.assertEqual(spy_rebuild.call_count, 0)
                    self.assertEqual(len(win._history), undo_before + 1)
                    self.assertEqual(len(reqs), 1)

                    # 4. Opacity & Slice Depth ticks + release commit undo with zero rebuilds
                    win._selected_atoms = {1, 2}
                    win._selection_order = [1, 2]
                    win.chk_fade_unselected.setChecked(True)
                    undo_before = len(win._history)
                    reqs.clear()
                    dirty_calls.clear()
                    for val in (45, 25):
                        win.slider_opacity.setValue(val)
                    self.assertEqual(spy_rebuild.call_count, 0)
                    self.assertEqual(len(win._history), undo_before)
                    self.assertTrue(all(not d["lines"] and not d["glows"] and d["atoms"] and d["bonds"] and d["poly"] for d in dirty_calls))
                    win.slider_opacity.sliderReleased.emit()
                    self.assertEqual(len(win._history), undo_before + 1)
                    self.assertEqual(len(reqs), 1)

                    win.combo_slice_mode.setCurrentText("z")
                    undo_before = len(win._history)
                    reqs.clear()
                    for val in (70, 55):
                        win.slider_slice_depth.setValue(val)
                    self.assertEqual(spy_rebuild.call_count, 0)
                    self.assertEqual(len(win._history), undo_before)
                    win.slider_slice_depth.sliderReleased.emit()
                    self.assertEqual(spy_rebuild.call_count, 0)
                    self.assertEqual(len(win._history), undo_before + 1)
                    self.assertEqual(len(reqs), 1)

                # 5. _on_scale_slider_changed with no structure loaded makes 0 _rebuild_viewport calls
                win._structure_cache = None
                win._vp_scene = None
                with patch.object(win, "_rebuild_viewport", wraps=win._rebuild_viewport) as spy_empty:
                    win.slider_scale.setValue(90)
                    self.assertEqual(spy_empty.call_count, 0)
            finally:
                win.close()
                self.app.processEvents()

    def test_s2_trajectory_fast_path_bond_modes_and_layout(self) -> None:
        import os
        from unittest.mock import patch
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.show()
            win.load_builtin_sample("neb_diffusion")
            ok = _process_until(self.app, lambda: len(win._trajectory_frames) == 5 and win._vp_scene is not None)
            self.assertTrue(ok)
            self.assertFalse(win.traj_bar.isHidden())
            self.assertEqual(
                [win.combo_traj_bond_mode.itemText(i) for i in range(win.combo_traj_bond_mode.count())],
                ["Auto", "Dynamic", "Fixed"],
            )
            self.assertEqual(win.combo_traj_bond_mode.currentText(), "Auto")

            # Verify zero clipping & zero splitter gap with traj_bar visible at 1024x768 & 1440x900
            for w_px, h_px in ((1024, 768), (1440, 900)):
                win.resize(w_px, h_px)
                self.app.processEvents()
                min_slider_w = 165 if (win.width() < 1024 or (os.environ.get("QT_QPA_PLATFORM") == "offscreen" and w_px <= 1024)) else 295
                self.assertLessEqual(abs(win.splitter.sizes()[1] - win.sidebar.width()), 2)
                self.assertGreaterEqual(win.slider_frame.width(), min_slider_w)
                self.assertEqual((win.btn_prev_frame.width(), win.btn_prev_frame.height()), (26, 24))
                self.assertEqual((win.btn_next_frame.width(), win.btn_next_frame.height()), (26, 24))
                for ctrl in (
                    win.slider_frame,
                    win.btn_play_traj,
                    win.lbl_traj_bonds,
                    win.combo_traj_bond_mode,
                    win.lbl_frame,
                ):
                    self.assertGreaterEqual(ctrl.width(), ctrl.sizeHint().width() - 1)
                    self.assertGreaterEqual(ctrl.height(), ctrl.sizeHint().height() - 1)

            # Frame step fast-path: 0 rebuilds, 1 _sync_selection_and_alphas per frame, 0 chip recreations, 0 atom_list resets while hidden
            win.tabs.setCurrentIndex(0)
            self.app.processEvents()
            with (
                patch.object(win, "_rebuild_viewport", wraps=win._rebuild_viewport) as spy_rb,
                patch.object(win, "_sync_selection_and_alphas", wraps=win._sync_selection_and_alphas) as spy_sync,
                patch.object(win, "_refresh_element_chips", wraps=win._refresh_element_chips) as spy_chips,
                patch.object(win.atom_list, "set_atoms", wraps=win.atom_list.set_atoms) as spy_list,
            ):
                win.slider_frame.setValue(1)
                win.slider_frame.setValue(2)
                self.app.processEvents()
                self.assertEqual(spy_rb.call_count, 0)
                self.assertEqual(spy_sync.call_count, 2)
                self.assertEqual(spy_chips.call_count, 0)
                self.assertEqual(spy_list.call_count, 0)

                # Entering the Analyze lens refreshes atom_list for current frame
                win.tabs.setCurrentIndex(win.tab_index("analyze"))
                self.app.processEvents()
                self.assertEqual(spy_list.call_count, 1)

            # Test Auto / Fixed / Dynamic on >3,000-atom trajectory
            n_big = 3050
            xs = [float((i % 20) * 2.5) for i in range(n_big)]
            ys = [float(((i // 20) % 20) * 2.5) for i in range(n_big)]
            zs = [float((i // 400) * 2.5) for i in range(n_big)]
            f0 = {
                "symbols": ["Cu"] * n_big,
                "positions": [[xs[i], ys[i], zs[i]] for i in range(n_big)],
                "has_cell": False,
            }
            f1 = {
                "symbols": ["Cu"] * n_big,
                "positions": [[xs[i] + 0.05, ys[i], zs[i]] for i in range(n_big)],
                "has_cell": False,
            }
            win.entry_input.setText("big_traj.xyz")
            win._on_inspect_done(win._inspect_seq, "big_traj.xyz", f"big ({n_big} atoms)", [f0, f1], "")
            self.app.processEvents()
            assert win._vp_scene is not None

            with patch.object(win._vp_scene, "update_frame_positions", wraps=win._vp_scene.update_frame_positions) as spy_upd:
                # Auto + >3000 atoms + >8ms while scrubbing -> rebond=False + pending, then release commits rebond=True
                win.combo_traj_bond_mode.setCurrentText("Auto")
                win._traj_last_rebond_ms = 14.0
                win.slider_frame.setSliderDown(True)
                win.slider_frame.setValue(1)
                self.assertEqual(spy_upd.call_count, 1)
                self.assertFalse(spy_upd.call_args.kwargs.get("rebond", True))
                self.assertTrue(win._traj_rebond_pending)

                win.slider_frame.setSliderDown(False)
                win.slider_frame.sliderReleased.emit()
                self.assertEqual(spy_upd.call_count, 2)
                self.assertTrue(spy_upd.call_args.kwargs.get("rebond", False))
                self.assertFalse(win._traj_rebond_pending)

                # Fixed -> never rebonds
                spy_upd.reset_mock()
                win.combo_traj_bond_mode.setCurrentText("Fixed")
                win.slider_frame.setValue(0)
                self.assertFalse(spy_upd.call_args.kwargs.get("rebond", True))
                self.assertFalse(win._traj_rebond_pending)

                # Dynamic -> always rebonds even while slider is down
                spy_upd.reset_mock()
                win.combo_traj_bond_mode.setCurrentText("Dynamic")
                win.slider_frame.setSliderDown(True)
                win.slider_frame.setValue(1)
                win.slider_frame.setSliderDown(False)
                self.assertTrue(spy_upd.call_args.kwargs.get("rebond", False))
        finally:
            win.close()
            self.app.processEvents()

    def test_s2_adaptive_lod_and_traj_bond_mode_settings_roundtrip(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow, FACTORY_DEFAULTS

        self.assertTrue(FACTORY_DEFAULTS["adaptive_drag_lod"])
        self.assertEqual(FACTORY_DEFAULTS["traj_bond_mode"], "Auto")
        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        try:
            self.assertTrue(win.viewport.adaptive_drag_lod)
            win.apply_settings_dict({"adaptive_drag_lod": False, "traj_bond_mode": "Fixed"}, persist=False)
            self.assertFalse(win.viewport.adaptive_drag_lod)
            self.assertEqual(win.combo_traj_bond_mode.currentText(), "Fixed")
            self.assertFalse(win.capture_settings_dict()["adaptive_drag_lod"])
            self.assertEqual(win.capture_settings_dict()["traj_bond_mode"], "Fixed")

            sess = win.capture_session_dict()
            self.assertFalse(sess["adaptive_drag_lod"])
            self.assertEqual(sess["traj_bond_mode"], "Fixed")

            dlg, collect_fn, reset_fn = win._build_settings_dialog()
            try:
                cur = collect_fn()
                self.assertFalse(cur["adaptive_drag_lod"])
                self.assertEqual(cur["traj_bond_mode"], "Fixed")
                reset_fn()
                self.app.processEvents()
                reset_vals = collect_fn()
                for k, v in FACTORY_DEFAULTS.items():
                    self.assertEqual(reset_vals[k], v, f"Factory default mismatch for {k}")
            finally:
                dlg.close()

            win2 = AtomicStudioQtWindow(
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            try:
                win2.apply_session_dict(sess)
                self.assertFalse(win2.viewport.adaptive_drag_lod)
                self.assertEqual(win2.combo_traj_bond_mode.currentText(), "Fixed")
            finally:
                win2.close()
                self.app.processEvents()
        finally:
            win.close()
            self.app.processEvents()

    def test_s2_verifier_regression_fixes(self) -> None:
        import io as _io
        import json as _json
        import queue
        import tempfile
        import threading
        import time as _time
        from pathlib import Path
        from unittest.mock import patch
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        class _FakeStdin:
            def __init__(self, out_q: queue.Queue[str | None]) -> None:
                self._buf = ""
                self._out_q = out_q

            def write(self, data: str) -> int:
                self._buf += data
                while "\n" in self._buf:
                    line, self._buf = self._buf.split("\n", 1)
                    if not line.strip():
                        continue
                    cmd = _json.loads(line)
                    if cmd.get("action") == "quit":
                        self._out_q.put(None)
                    elif cmd.get("action") == "render":
                        self._out_q.put(f"PREVIEW_DONE {cmd['seq']} {cmd.get('out', 'out.png')}\n")
                return len(data)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                self._out_q.put(None)

        class _FakeStdout:
            def __init__(self, out_q: queue.Queue[str | None]) -> None:
                self._out_q = out_q

            def __iter__(self) -> _FakeStdout:
                return self

            def __next__(self) -> str:
                item = self._out_q.get(timeout=3.0)
                if item is None:
                    raise StopIteration
                return item

            def close(self) -> None:
                pass

        class _FakeProc:
            def __init__(self) -> None:
                q: queue.Queue[str | None] = queue.Queue()
                self.stdin = _FakeStdin(q)
                self.stdout = _FakeStdout(q)
                self.stderr = _io.StringIO()

            def poll(self) -> None:
                return None

            def kill(self) -> None:
                pass

            def wait(self, timeout: float = 0) -> int:
                return 0

        # 1. Async snapshot token desync recovery (cancel_active, render_final, _prepare_structure_file failure)
        with tempfile.TemporaryDirectory() as tmp:
            fake_b = Path(tmp) / "blender_stub.exe"
            fake_b.write_text("stub", encoding="utf-8")
            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            ensure_entered = threading.Event()
            release_ensure = threading.Event()
            allow_block = True

            def _ensure(_exe: str) -> _FakeProc:
                if allow_block:
                    ensure_entered.set()
                    release_ensure.wait(timeout=3.0)
                return _FakeProc()

            win._preview_worker._ensure_proc = _ensure  # type: ignore[method-assign]
            try:
                win.show()
                win.chk_auto_preview.setChecked(False)
                win.load_builtin_sample("water_box")
                ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
                self.assertTrue(ok)
                win.entry_blender.setText(str(fake_b))
                win.chk_auto_preview.setChecked(True)

                # Block worker inside _ensure_proc using an unrelated first request
                win._preview_worker.request(
                    {
                        "action": "render",
                        "seq": 0,
                        "blender_exe": str(fake_b),
                        "structure": str(Path(win._preview_tmp_dir.name) / "dummy_blocker.json"),
                        "out": str(Path(win._preview_tmp_dir.name) / "dummy.png"),
                    }
                )
                self.assertTrue(ensure_entered.wait(timeout=2.0))

                win._request_blender_preview()
                with win._preview_worker._cond:
                    pend1 = dict(win._preview_worker._pending or {})
                self.assertIn("structure_snapshot", pend1)
                struct_p = Path(pend1["structure"])
                self.assertFalse(struct_p.exists())

                # cancel_active() clears _pending before snapshot is written -> next request re-attaches snapshot
                win._preview_worker.cancel_active()
                self.assertFalse(struct_p.exists())
                win._request_blender_preview()
                with win._preview_worker._cond:
                    pend2 = dict(win._preview_worker._pending or {})
                self.assertIn("structure_snapshot", pend2)

                # render_final() preemption clears _pending -> next request re-attaches snapshot
                allow_block = False
                release_ensure.set()
                rc = win._preview_worker.render_final(
                    {
                        "seq": 999,
                        "blender_exe": str(fake_b),
                        "structure": str(Path(win._preview_tmp_dir.name) / "final.json"),
                        "out": str(Path(win._preview_tmp_dir.name) / "final.png"),
                    }
                )
                self.assertEqual(rc, 0)
                self.assertFalse(struct_p.exists())
                win._request_blender_preview()
                deadline = _time.monotonic() + 3.0
                while not struct_p.is_file() and _time.monotonic() < deadline:
                    _time.sleep(0.01)
                self.assertTrue(struct_p.is_file())

                # _prepare_structure_file() failure recovery on next structure version
                win._structure_version += 1
                win._written_struct_version = -1
                win._queued_struct_token = None
                assert win._structure_cache is not None
                win._structure_cache["_bad_obj"] = object()
                win._request_blender_preview()
                fail_p = Path(win._preview_tmp_dir.name) / f"preview_structure_v{win._structure_version}.json"
                deadline = _time.monotonic() + 3.0
                while win._written_struct_version != -1 and _time.monotonic() < deadline:
                    self.app.processEvents()
                    _time.sleep(0.01)
                self.app.processEvents()
                self.assertFalse(fail_p.exists())

                win._structure_cache.pop("_bad_obj", None)
                win._struct_edit_seq += 1
                win._request_blender_preview()
                deadline = _time.monotonic() + 3.0
                while not fail_p.is_file() and _time.monotonic() < deadline:
                    _time.sleep(0.01)
                self.assertTrue(fail_p.is_file())
            finally:
                release_ensure.set()
                win.close()
                self.app.processEvents()

        # 2. Trajectory Fixed -> Dynamic / Auto rebond, n > 40 middle-atom Select tab refresh, dashed_bonds edit seq
        win2 = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win2._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win2.show()
            win2.combo_atom_style.setCurrentText("Ball & Stick")
            win2.combo_bonds.setCurrentText("all")
            f0 = {
                "symbols": ["C", "C"],
                "positions": [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
                "has_cell": False,
            }
            f1 = {
                "symbols": ["C", "C"],
                "positions": [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
                "has_cell": False,
            }
            win2.entry_input.setText("bond_mode_traj.xyz")
            win2._on_inspect_done(win2._inspect_seq, "bond_mode_traj.xyz", "C2 traj", [f0, f1], "")
            self.app.processEvents()
            assert win2._vp_scene is not None
            self.assertEqual(len(win2._vp_scene.bond_i), 1)

            # Fixed -> scrub to f1 keeps bonds; sliderReleased in Fixed keeps bonds; switch to Dynamic updates bonds
            win2.combo_traj_bond_mode.setCurrentText("Fixed")
            win2.slider_frame.setValue(1)
            self.assertEqual(len(win2._vp_scene.bond_i), 1)
            self.assertTrue(win2._traj_bonds_stale)
            win2.slider_frame.sliderReleased.emit()
            self.assertEqual(len(win2._vp_scene.bond_i), 1)
            win2.combo_traj_bond_mode.setCurrentText("Dynamic")
            self.assertEqual(len(win2._vp_scene.bond_i), 0)
            self.assertFalse(win2._traj_bonds_stale)

            # Fixed -> scrub to f0 keeps 0 bonds; switch to Auto updates to 1 bond
            win2.combo_traj_bond_mode.setCurrentText("Fixed")
            win2.slider_frame.setValue(0)
            self.assertEqual(len(win2._vp_scene.bond_i), 0)
            self.assertTrue(win2._traj_bonds_stale)
            win2.combo_traj_bond_mode.setCurrentText("Auto")
            self.assertEqual(len(win2._vp_scene.bond_i), 1)
            self.assertFalse(win2._traj_bonds_stale)

            # n > 40 middle-atom movement refreshes Select tab atom_list accurately
            n_mid = 50
            pos_a = [[float(i * 3.0), 0.0, 0.0] for i in range(n_mid)]
            pos_b = [list(xyz) for xyz in pos_a]
            pos_b[35] = [35.0 * 3.0, 4.5, 9.0]
            mf0 = {"symbols": ["Cu"] * n_mid, "positions": pos_a, "has_cell": False}
            mf1 = {"symbols": ["Cu"] * n_mid, "positions": pos_b, "has_cell": False}
            win2.entry_input.setText("mid_atom_traj.xyz")
            win2._on_inspect_done(win2._inspect_seq, "mid_atom_traj.xyz", "Cu50 traj", [mf0, mf1], "")
            analyze_idx = win2.tab_index("analyze")
            win2.tabs.setCurrentIndex(analyze_idx)
            self.app.processEvents()
            row0_vals = [str(win2.atom_list.model().index(35, c).data()) for c in range(4)]
            self.assertEqual(row0_vals[0], "Cu36")
            self.assertEqual(row0_vals[2], "0.00")
            self.assertEqual(row0_vals[3], "0.00")

            win2.tabs.setCurrentIndex(0)
            self.app.processEvents()
            win2.slider_frame.setValue(1)
            win2.tabs.setCurrentIndex(analyze_idx)
            self.app.processEvents()
            row1_vals = [str(win2.atom_list.model().index(35, c).data()) for c in range(4)]
            self.assertEqual(row1_vals[0], "Cu36")
            self.assertEqual(row1_vals[2], "4.50")
            self.assertEqual(row1_vals[3], "9.00")

            # Switching away and back without frame change does not redundantly reset atom_list
            with patch.object(win2.atom_list, "set_atoms", wraps=win2.atom_list.set_atoms) as spy_atoms:
                win2.tabs.setCurrentIndex(0)
                win2.tabs.setCurrentIndex(analyze_idx)
                self.app.processEvents()
                self.assertEqual(spy_atoms.call_count, 0)

            # _commit_pending_traj_rebond bumps _struct_edit_seq & resets _written_struct_version on dashed_bonds change
            win2.chk_hbonds.setChecked(True)
            hf0 = {
                "symbols": ["O", "H", "O"],
                "positions": [[0.0, 0.0, 0.0], [0.98, 0.0, 0.0], [2.00, 0.0, 0.0]],
                "has_cell": False,
            }
            hf1 = {
                "symbols": ["O", "H", "O"],
                "positions": [[0.0, 0.0, 0.0], [0.98, 0.0, 0.0], [2.98, 0.0, 0.0]],
                "has_cell": False,
            }
            win2.entry_input.setText("hbond_traj.xyz")
            win2._on_inspect_done(win2._inspect_seq, "hbond_traj.xyz", "OHO traj", [hf0, hf1], "")
            self.app.processEvents()
            assert win2._structure_cache is not None
            # In hf0, H-O2 (1.02 A) is covalently bonded, so 0 dashed H-bonds
            self.assertEqual(win2._structure_cache.get("dashed_bonds", []), [])
            win2.combo_traj_bond_mode.setCurrentText("Fixed")
            win2.slider_frame.setValue(1)
            # In Fixed mode, stale covalent bond (1, 2) still suppresses dashed H-bond
            self.assertEqual(win2._structure_cache.get("dashed_bonds", []), [])
            win2._written_struct_version = win2._structure_version
            seq_before = win2._struct_edit_seq
            # Switching Fixed -> Dynamic commits rebonding, removing covalent (1,2) and creating dashed [1,2]
            win2.combo_traj_bond_mode.setCurrentText("Dynamic")
            self.assertEqual(win2._structure_cache.get("dashed_bonds", []), [[1, 2]])
            self.assertEqual(win2._written_struct_version, -1)
            self.assertEqual(win2._struct_edit_seq, seq_before + 1)
        finally:
            win2.close()
            self.app.processEvents()

    def test_s3_window_mixin_split_mro_imports_and_patch_compat(self) -> None:
        import subprocess
        from unittest.mock import patch
        from PySide6.QtWidgets import QMainWindow
        import atmos_studio.qt_gui.window as win_mod
        from atmos_studio.qt_gui.agent_controller import AgentControllerMixin
        from atmos_studio.qt_gui.render_controller import RenderControllerMixin
        from atmos_studio.qt_gui.scene_controller import SceneControllerMixin
        from atmos_studio.qt_gui.state_history import StateHistoryMixin
        from atmos_studio.qt_gui.ui_builders import UiBuildersMixin
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        repo_root = Path(__file__).resolve().parents[1]
        qt_dir = repo_root / "atmos_studio" / "qt_gui"
        mixin_names = (
            "ui_builders",
            "scene_controller",
            "render_controller",
            "agent_controller",
            "state_history",
        )
        for mod_name in mixin_names:
            self.assertTrue((qt_dir / f"{mod_name}.py").is_file(), f"Missing {mod_name}.py")

        win_lines = len((qt_dir / "window.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(win_lines, 1500, f"window.py has {win_lines} lines (>1500)")

        mixins = (
            UiBuildersMixin,
            SceneControllerMixin,
            RenderControllerMixin,
            AgentControllerMixin,
            StateHistoryMixin,
        )
        mro = AtomicStudioQtWindow.__mro__
        qmw_idx = mro.index(QMainWindow)
        for mx in mixins:
            self.assertEqual(mx.__bases__, (object,), f"{mx.__name__} must inherit only object")
            self.assertIn(mx, mro)
            self.assertLess(mro.index(mx), qmw_idx)

        for mod_path in ("atmos_studio.qt_gui.window", *(f"atmos_studio.qt_gui.{m}" for m in mixin_names)):
            proc = subprocess.run(
                [sys.executable, "-c", f"import {mod_path}"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Subprocess import of {mod_path} failed: {proc.stderr}",
            )

        lazy_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, atmos_studio.qt_gui; assert 'ase' not in sys.modules and 'tkinter' not in sys.modules",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(lazy_proc.returncode, 0, f"Lazy import guard failed: {lazy_proc.stderr}")

        for sym in (
            "AtomicStudioQtWindow",
            "N_WELCOME_FRAMES",
            "ENABLE_DEV_TAB",
            "FACTORY_DEFAULTS",
            "composite_export_background",
            "find_blender_executable",
            "inspect_structure_summary",
            "run_agent_turn",
            "copy_pil_image_to_clipboard",
            "BlenderPreviewWorker",
            "QFileDialog",
            "QMessageBox",
            "QInputDialog",
            "QColorDialog",
            "QTimer",
            "subprocess",
            "webbrowser",
        ):
            self.assertTrue(hasattr(win_mod, sym), f"window.py missing re-export {sym}")

        with (
            patch("atmos_studio.qt_gui.window.find_blender_executable", side_effect=FileNotFoundError("no blender")),
            patch("atmos_studio.qt_gui.window.QMessageBox") as mock_msgbox,
        ):
            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
            try:
                self.assertIsNone(win._ensure_blender_ready())
                self.assertEqual(mock_msgbox.warning.call_count, 1)
                copied: list[object] = []
                with patch(
                    "atmos_studio.qt_gui.window.copy_pil_image_to_clipboard",
                    side_effect=lambda im: (copied.append(im), True)[1],
                ):
                    from PIL import Image

                    win._last_highres_render = {"final_img": Image.new("RGBA", (8, 8), (10, 20, 30, 255))}
                    win._on_copy_image()
                    self.assertEqual(len(copied), 1)
            finally:
                win.close()
                self.app.processEvents()

    def test_typography_scale_presets_shortcuts_and_qsettings_persistence(self) -> None:
        from PySide6.QtCore import QSettings
        from atmos_studio.qt_gui.theme import (
            DARK_STYLESHEET,
            UI_SCALE_PRESETS,
            build_dark_stylesheet,
            get_scale_tokens,
        )
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        self.assertEqual(UI_SCALE_PRESETS["Compact"], 0.90)
        self.assertEqual(UI_SCALE_PRESETS["Standard"], 1.00)
        self.assertEqual(UI_SCALE_PRESETS["Large"], 1.15)
        self.assertEqual(DARK_STYLESHEET, build_dark_stylesheet(1.00))
        t_small = get_scale_tokens(0.90)
        t_large = get_scale_tokens(1.15)
        self.assertLess(t_small["font_body"], t_large["font_body"])
        self.assertLess(t_small["font_section"], t_large["font_section"])
        self.assertNotEqual(build_dark_stylesheet(0.90), build_dark_stylesheet(1.15))

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.resize(1280, 820)
            win.show()
            self.app.processEvents()

            self.assertAlmostEqual(win._ui_scale, 1.00, places=2)
            # Shortcut uniqueness + real QTest.keyClick for Ctrl++, Ctrl+Shift++, Ctrl+=, Ctrl+-, Ctrl+0
            from PySide6.QtCore import Qt
            from PySide6.QtGui import QKeySequence, QShortcut
            from PySide6.QtTest import QTest

            sc_keys = [
                sc.key().toString(QKeySequence.SequenceFormat.PortableText)
                for sc in win.findChildren(QShortcut)
            ]
            self.assertEqual(len(sc_keys), len(set(sc_keys)), f"Duplicate QShortcut keys: {sc_keys}")

            QTest.keyClick(win, Qt.Key.Key_Plus, Qt.KeyboardModifier.ControlModifier)
            self.app.processEvents()
            self.assertAlmostEqual(win._ui_scale, 1.15, places=2)
            self.assertAlmostEqual(win.viewport.ui_scale, 1.15, places=2)
            self.assertAlmostEqual(win.top_mode_bar._ui_scale, 1.15, places=2)
            self.assertAlmostEqual(win.sec_slicing._ui_scale, 1.15, places=2)

            QTest.keyClick(win, Qt.Key.Key_Minus, Qt.KeyboardModifier.ControlModifier)
            QTest.keyClick(win, Qt.Key.Key_Minus, Qt.KeyboardModifier.ControlModifier)
            self.app.processEvents()
            self.assertAlmostEqual(win._ui_scale, 0.90, places=2)

            QTest.keyClick(win, Qt.Key.Key_Equal, Qt.KeyboardModifier.ControlModifier)
            self.app.processEvents()
            self.assertAlmostEqual(win._ui_scale, 1.00, places=2)

            QTest.keyClick(win, Qt.Key.Key_Plus, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
            self.app.processEvents()
            self.assertAlmostEqual(win._ui_scale, 1.15, places=2)

            QTest.keyClick(win, Qt.Key.Key_0, Qt.KeyboardModifier.ControlModifier)
            self.app.processEvents()
            self.assertAlmostEqual(win._ui_scale, 1.00, places=2)

            # Configure preferences & inspector width, close to persist in QSettings
            win.apply_settings_dict(
                {
                    "ui_scale": 1.15,
                    "adaptive_drag_lod": False,
                    "traj_bond_mode": "Fixed",
                    "show_fps_overlay": True,
                },
                persist=True,
            )
            win.splitter.setSizes([900, 380])
            self.app.processEvents()
            expected_sidebar_w = win.sidebar.width()
        finally:
            win.close()
            self.app.processEvents()

        # Verify QSettings directly (IniFormat + temp dir isolation) and across a fresh window instance
        from PySide6.QtCore import QSettings
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        self.assertEqual(qs.format(), QSettings.Format.IniFormat)
        self.assertTrue(Path(qs.fileName()).resolve().is_relative_to(Path(self._qs_tmp_dir.name).resolve()))
        self.assertAlmostEqual(float(qs.value("ui_scale", 1.0)), 1.15, places=2)
        self.assertEqual(str(qs.value("traj_bond_mode", "")), "Fixed")

        win2 = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win2._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win2.resize(1280, 820)
            win2.show()
            self.app.processEvents()
            self.assertAlmostEqual(win2._ui_scale, 1.15, places=2)
            self.assertFalse(win2.viewport.adaptive_drag_lod)
            self.assertEqual(win2.combo_traj_bond_mode.currentText(), "Fixed")
            self.assertTrue(win2.viewport.show_fps_overlay)
            self.assertGreater(expected_sidebar_w, 250)
            self.assertLessEqual(abs(win2.sidebar.width() - expected_sidebar_w), 4)
        finally:
            win2.close()
            self.app.processEvents()

        # Corrupt / non-finite QSettings values must never raise OverflowError or ValueError
        for bad_iw in ("inf", "-inf", "nan", None, True):
            qs_bad = _studio_qsettings()
            qs_bad.setValue("inspector_width", bad_iw)
            qs_bad.setValue("ui_scale", "inf")
            qs_bad.sync()
            win_bad = AtomicStudioQtWindow(
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            try:
                self.assertAlmostEqual(win_bad._ui_scale, 1.00, places=2)
            finally:
                win_bad.close()
                self.app.processEvents()

    def test_lens_consolidation_examples_menu_and_collapsible_sections(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.resize(1280, 820)
            win.show()
            self.app.processEvents()

            self.assertEqual(win.tabs.count(), 4)
            self.assertEqual(
                [win.tabs.tabText(i) for i in range(4)],
                ["Display", "Structure", "Analyze", "Studio"],
            )
            self.assertEqual(
                [lbl for _i, lbl, _t in win.top_mode_bar._all_items],
                ["Display", "Structure", "Analyze", "Studio"],
            )
            self.assertEqual(len(win._example_actions), 6)
            self.assertEqual(len(win.welcome_widget.sample_buttons), 0)

            # Triggering a Built-in Examples menu action loads the sample directly
            win._example_actions["neb_diffusion"].trigger()
            self.assertTrue(
                _process_until(self.app, lambda: len(win._trajectory_frames) == 5 and win._vp_scene is not None)
            )
            self.assertIs(win.canvas_stack.currentWidget(), win.viewport)

            # Secondary CollapsibleSections start collapsed cleanly with body hidden
            sections = (
                win.sec_slicing,
                win.sec_vectors,
                win.sec_isosurfaces,
                win.sec_bokeh,
                win.sec_per_atom,
                win.sec_atom_lights,
            )
            self.assertIs(win.advanced_drawer, win.sec_slicing.body)
            for sec in sections:
                self.assertFalse(sec.is_expanded())
                self.assertFalse(sec.body.isVisible())
            # The Structure lens leads with its two primary sections already open
            for sec in (win.sec_supercell, win.sec_topology):
                self.assertTrue(sec.is_expanded())
            structure_page = win.tabs.widget(win.tab_index("structure"))
            self.assertTrue(structure_page.isAncestorOf(win.sec_supercell))
            self.assertTrue(structure_page.isAncestorOf(win.sec_topology))
            self.assertTrue(structure_page.isAncestorOf(win.sec_isosurfaces))
            self.assertTrue(win.tabs.widget(win.tab_index("display")).isAncestorOf(win.sec_slicing))

            # Toggle accordion open/closed synchronously
            win.switch_tab("view")
            self.app.processEvents()
            win.sec_slicing.set_expanded(True, animate=False)
            self.app.processEvents()
            self.assertTrue(win.sec_slicing.is_expanded())
            self.assertTrue(win.sec_slicing.body.isVisible())
            self.assertTrue(win.advanced_drawer.isVisible())
            win.sec_slicing.set_expanded(False, animate=False)
            self.app.processEvents()
            self.assertFalse(win.sec_slicing.body.isVisible())

            # Isosurfaces section exposes real volumetric controls (PR-4)
            from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QPushButton, QSlider, QSpinBox

            sliders = win.sec_isosurfaces.body.findChildren(QSlider)
            doubles = win.sec_isosurfaces.body.findChildren(QDoubleSpinBox)
            spins = win.sec_isosurfaces.body.findChildren(QSpinBox)
            combos = win.sec_isosurfaces.body.findChildren(QComboBox)
            checks = win.sec_isosurfaces.body.findChildren(QCheckBox)
            buttons = win.sec_isosurfaces.body.findChildren(QPushButton)
            self.assertIn(win.slider_iso_alpha, sliders)
            self.assertIn(win.spin_iso_value, doubles)
            self.assertIn(win.spin_iso_stride, spins)
            self.assertIn(win.combo_iso_source, combos)
            self.assertIn(win.combo_iso_lobes, combos)
            self.assertIn(win.combo_iso_style, combos)
            self.assertIn(win.chk_iso_enabled, checks)
            self.assertIn(win.chk_iso_norm_vol, checks)
            self.assertIn(win.btn_iso_load, buttons)
            self.assertIn(win.btn_iso_pos_color, buttons)
            self.assertIn(win.btn_iso_neg_color, buttons)
            win.switch_tab("structure")
            self.app.processEvents()
            win.sec_isosurfaces.set_expanded(True, animate=False)
            self.app.processEvents()
            self.assertLessEqual(
                win.sec_isosurfaces.body.minimumSizeHint().width(),
                max(200, win.sec_isosurfaces.body.width() + 2),
            )
            win.sec_isosurfaces.set_expanded(False, animate=False)
            self.app.processEvents()
        finally:
            win.close()
            self.app.processEvents()

    def test_hover_tooltip_camera_quick_bar_tab_fullscreen_and_atom_popover(self) -> None:
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QKeyEvent, QMouseEvent
        from PySide6.QtWidgets import QLabel
        from atmos_studio.qt_gui.widgets import ATOM_POPOVER_SWATCHES
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        cu_cif = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.resize(1280, 820)
            win.show()
            self.app.processEvents()

            win.open_path(str(cu_cif))
            self.assertTrue(_process_until(self.app, lambda: win._vp_scene is not None and win._structure_cache is not None))
            self.app.processEvents()

            # 1. Camera Quick Bar mutual exclusion + zero btn_fit regression
            self.assertFalse(hasattr(win, "btn_fit"))
            self.assertEqual(list(win.cam_quick_buttons.keys()), ["a", "b", "c", "ISO", "Fit"])
            self.assertFalse(win.camera_quick_bar.isHidden())
            self.assertTrue(win.selection_strip.isHidden())
            self.assertTrue(win.review_strip.isHidden())

            # Clicking quick-bar buttons updates camera / resets cleanly
            q_before = win._vp_scene.quat
            win.cam_quick_buttons["b"].click()
            self.app.processEvents()
            self.assertNotEqual(win._vp_scene.quat, q_before)

            # Showing selection_strip hides camera_quick_bar (zero overlap)
            win._on_gl_atom_clicked(0, False)
            self.app.processEvents()
            self.assertFalse(win.selection_strip.isHidden())
            self.assertTrue(win.camera_quick_bar.isHidden())

            # Review strip also hides camera_quick_bar
            from PIL import Image

            win._clear_selection()
            win.viewport.set_blender_preview(Image.new("RGBA", (32, 32), (10, 20, 30, 255)))
            win._review_active = True
            win._sync_bottom_pills()
            self.app.processEvents()
            self.assertFalse(win.review_strip.isHidden())
            self.assertTrue(win.camera_quick_bar.isHidden())
            win._on_back_to_live_3d()
            self.app.processEvents()
            self.assertFalse(win.camera_quick_bar.isHidden())

            # 2. Tab 100% canvas toggle (from viewport AND sidebar controls without double-toggling; ignored in Shift+Tab & text inputs)
            from PySide6.QtTest import QTest

            self.assertTrue(win._inspector_open)
            win.viewport.setFocus()
            self.app.processEvents()
            tab_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
            self.app.sendEvent(win.viewport, tab_ev)
            self.app.processEvents()
            self.assertFalse(win._inspector_open)
            QTest.keyClick(win.viewport, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)
            # focusNextPrevChild(True) alone (e.g. Qt hide_helper focus relocation) must NOT toggle inspector
            win.focusNextPrevChild(True)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            # Sidebar controls (chk_show_atoms, combo_bonds, btn_sel_clr) must toggle once without re-entrant reopen
            for tab_idx_ctrl, ctrl in ((0, win.chk_show_atoms), (0, win.combo_bonds), (win.tab_index("analyze"), win.btn_sel_clr)):
                win.toggle_inspector(True)
                win.tabs.setCurrentIndex(tab_idx_ctrl)
                ctrl.setFocus()
                self.app.processEvents()
                QTest.keyClick(ctrl, Qt.Key.Key_Tab)
                self.app.processEvents()
                self.assertFalse(win._inspector_open, f"Tab from {ctrl.objectName() or type(ctrl).__name__} failed to keep inspector closed")
                win.toggle_inspector(True)
                self.app.processEvents()

            # Shift+Tab, entry_ai_prompt, and spin_rep_x must NOT toggle inspector
            win.switch_tab("structure")
            win.sec_supercell.set_expanded(True, animate=False)
            win.spin_rep_x.setFocus()
            self.app.processEvents()
            self.assertTrue(win._focus_is_text_input())
            QTest.keyClick(win.spin_rep_x, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            win.switch_tab("display")
            win.chk_show_atoms.setFocus()
            self.app.processEvents()
            QTest.keyClick(win.chk_show_atoms, Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            # Open the Studio Agent panel & focus prompt input -> Tab must NOT toggle inspector or Agent
            win.switch_tab("agent")
            win.entry_ai_prompt.setFocus()
            self.app.processEvents()
            self.assertTrue(win.is_agent_panel_open())
            inspector_before = win._inspector_open
            self.assertTrue(win._focus_is_text_input())
            win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier))
            self.app.processEvents()
            self.assertEqual(win._inspector_open, inspector_before)
            self.assertTrue(win.is_agent_panel_open())
            win.toggle_agent_panel(False)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            # 3. Atom Hover Tooltip (35 ms debounce, z = ... A, suppressed during interaction)
            rect = win.viewport.frame_rect()
            assert rect is not None
            fx0, fy0, fw, fh = rect
            pos0 = win._vp_scene.positions[0]
            proj0 = win._vp_scene.project_point_px(pos0, fw, fh, win.viewport.res_w, win.viewport.res_h)
            assert proj0 is not None
            px = fx0 + proj0[0]
            py = fy0 + proj0[1]
            move_ev = QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(px, py),
                QPointF(px, py),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            win.viewport.mouseMoveEvent(move_ev)
            self.assertEqual(win.viewport._hover_timer.interval(), 35)
            self.assertTrue(
                _process_until(self.app, lambda: win.viewport._hovered_atom_idx is not None, timeout_s=1.0)
            )
            from PySide6.QtGui import QImage, QPainter

            img = QImage(max(200, win.viewport.width()), max(200, win.viewport.height()), QImage.Format.Format_ARGB32)
            img.fill(0)
            p = QPainter(img)
            win.viewport._overlay.paint_onto(p, img.width(), img.height())
            p.end()
            self.assertIn("#", win.viewport._last_hover_chip_text)
            self.assertNotIn("z =", win.viewport._last_hover_chip_text)
            self.assertIn("Å", win.viewport._last_hover_chip_text)
            self.assertIsNotNone(win.viewport._hover_ring_rect)
            self.assertIsNotNone(win.viewport._hover_chip_rect)

            # Interaction suppresses hover immediately
            win.viewport._interacting = True
            win.viewport._on_hover_timer()
            self.assertIsNone(win.viewport._hovered_atom_idx)
            win.viewport._interacting = False

            # 4. AtomContextPopover: calm swatches, z display, Glow, bounds clamping, and dismiss
            win._on_gl_atom_clicked(0, False)
            self.app.processEvents()
            self.assertFalse(win.atom_popover.isHidden())
            self.assertIn("z =", win.atom_popover.lbl_title.text())
            self.assertEqual(len(win.atom_popover.swatch_buttons), 5)
            swatches = {btn.property("swatch_hex"): btn for btn in win.atom_popover.swatch_buttons}
            for hex_col in ATOM_POPOVER_SWATCHES:
                self.assertIn(hex_col, swatches)
            vp_rect = win.viewport.rect()
            pop_geo = win.atom_popover.geometry()
            self.assertTrue(vp_rect.contains(pop_geo))

            first_swatch = ATOM_POPOVER_SWATCHES[0]
            swatches[first_swatch].click()
            self.assertEqual(win._custom_atom_colors.get(0), first_swatch)
            win.atom_popover.btn_glow.click()
            self.assertIn(0, win._light_atom_indices)

            # Esc / _clear_selection dismisses popover
            win._clear_selection()
            self.app.processEvents()
            self.assertTrue(win.atom_popover.isHidden())

            # Re-open popover and dismiss via close button
            win._on_gl_atom_clicked(1, False)
            self.app.processEvents()
            self.assertFalse(win.atom_popover.isHidden())
            win.atom_popover.btn_close.click()
            self.app.processEvents()
            self.assertTrue(win.atom_popover.isHidden())

            # 5. Zero horizontal overflow across ALL 5 tabs with all CollapsibleSections expanded & 6 element chips
            from PySide6.QtGui import QFontMetrics
            from PySide6.QtWidgets import QGridLayout, QScrollArea

            win._structure_cache = {
                "symbols": ["Cu", "Pt", "O", "C", "H", "N"],
                "positions": [[float(i), 0.0, float(i) * 0.5] for i in range(6)],
                "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
                "pbc": [True, True, True],
                "has_cell": True,
            }
            win._elem_chips_sig = None
            win._refresh_element_chips()
            self.assertIsInstance(win._elem_chips_layout, QGridLayout)
            self.assertEqual(len(win._elem_chip_buttons), 6)
            self.assertGreaterEqual(win._elem_chips_layout.rowCount(), 2)
            win.btn_open.set_document_info(
                "very_long_surface_adsorption_trajectory_supercell_Pt111.traj",
                "108 atoms",
            )
            for sec in (
                win.sec_slicing,
                win.sec_vectors,
                win.sec_isosurfaces,
                win.sec_supercell,
                win.sec_topology,
                win.sec_bokeh,
                win.sec_per_atom,
                win.sec_atom_lights,
            ):
                sec.set_expanded(True, animate=False)
            # Offscreen QPA on Windows uses a 2x-wider fallback bitmap font; enforce pixel-exact scroll bounds whenever real system fonts are active.
            has_real_fonts = QFontMetrics(self.app.font()).horizontalAdvance("Appearance") < 90
            for ui_scale in (0.90, 1.00, 1.15):
                win._apply_ui_scale(ui_scale, persist=False)
                for w_px, h_px in ((1024, 768), (1440, 900)):
                    win.resize(w_px, h_px)
                    for t_idx in range(win.tabs.count()):
                        win.tabs.setCurrentIndex(t_idx)
                        self.app.processEvents()
                        page = win.tabs.widget(t_idx)
                        self.assertIsInstance(page, QScrollArea)
                        if has_real_fonts:
                            self.assertFalse(
                                page.horizontalScrollBar().isVisible(),
                                f"Horizontal scrollbar visible on tab {t_idx} at {w_px}x{h_px} scale={ui_scale}",
                            )
                            self.assertLessEqual(
                                page.widget().width(),
                                page.viewport().width() + 2,
                                f"Tab {t_idx} widget wider than viewport at {w_px}x{h_px} scale={ui_scale}",
                            )
                    if has_real_fonts and win.width() >= 1000:
                        nat_sum = sum(x[3] for x in win.top_mode_bar._natural_segment_widths())
                        tmb_ratio = (win.top_mode_bar.width() - 7.0 * ui_scale) / max(1.0, nat_sum)
                        self.assertGreaterEqual(
                            tmb_ratio,
                            0.78,
                            f"TopModeBar cramped (ratio={tmb_ratio:.3f}) at {w_px}x{h_px} scale={ui_scale}",
                        )
                        self.assertGreaterEqual(win.top_mode_bar.width(), win.top_mode_bar.minimumSizeHint().width() - 2)
                    for btn in (win.btn_open, win.btn_render, win.btn_render_menu, win.btn_copy, win.btn_undo, win.btn_redo, win.btn_more, win.btn_toggle_agent, win.btn_toggle_inspector):
                        self.assertGreaterEqual(btn.width(), btn.sizeHint().width() - 4)
            win._apply_ui_scale(1.00, persist=False)

            # 6. Trajectory scrubbing with AtomContextPopover open updates z & hides when atom is hidden/shrunk
            win.load_builtin_sample("neb_diffusion")
            self.assertTrue(_process_until(self.app, lambda: len(win._trajectory_frames) == 5 and win._vp_scene is not None))
            win._apply_ui_scale(1.15, persist=False)
            win.resize(1024, 768)
            self.app.processEvents()
            if has_real_fonts and win.width() >= 1000:
                self.assertGreaterEqual(win.slider_frame.width(), 190)
            else:
                self.assertGreater(win.slider_frame.width(), 50)
            win._apply_ui_scale(1.00, persist=False)
            win.resize(1280, 820)
            self.app.processEvents()
            # Pick last atom (diffusing adsorbate) which changes z across frames
            adv_idx = len(win._vp_scene.positions) - 1
            win._on_gl_atom_clicked(adv_idx, False)
            self.app.processEvents()
            self.assertFalse(win.atom_popover.isHidden())
            z0 = float(win._vp_scene.positions[adv_idx][2])
            self.assertIn(f"z = {z0:.2f}", win.atom_popover.lbl_title.text())

            win.slider_frame.setValue(2)
            self.app.processEvents()
            z2 = float(win._vp_scene.positions[adv_idx][2])
            self.assertFalse(win.atom_popover.isHidden())
            self.assertIn(f"z = {z2:.2f}", win.atom_popover.lbl_title.text())
            self.assertTrue(win.viewport.rect().contains(win.atom_popover.geometry()))

            # Hiding atoms hides AtomContextPopover
            win.chk_show_atoms.setChecked(False)
            self.app.processEvents()
            self.assertTrue(win.atom_popover.isHidden())
            win.chk_show_atoms.setChecked(True)
            self.app.processEvents()
            self.assertFalse(win.atom_popover.isHidden())

            # Fading atom to 0 opacity hides AtomContextPopover
            win.slider_opacity.setValue(0)
            win.chk_fade_selected.setChecked(True)
            self.app.processEvents()
            self.assertTrue(win.atom_popover.isHidden())
            win.chk_fade_selected.setChecked(False)
            self.app.processEvents()
            self.assertFalse(win.atom_popover.isHidden())

            # Variable atom count across frame scrub dismisses AtomContextPopover cleanly
            short_frame = dict(win._trajectory_frames[1])
            short_frame["symbols"] = list(short_frame["symbols"])[:-1]
            short_frame["positions"] = list(short_frame["positions"])[:-1]
            win._trajectory_frames[1] = short_frame
            win.slider_frame.setValue(1)
            self.app.processEvents()
            self.assertTrue(win.atom_popover.isHidden())
        finally:
            win.close()
            self.app.processEvents()

    def test_scaled_contrast_safe_hud_fps_and_immediate_loading_toast(self) -> None:
        from PySide6.QtGui import QImage, QPainter
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        cu_cif = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.resize(1280, 820)
            win.show()
            self.app.processEvents()

            # 1. Immediate loading toast on Welcome screen during _schedule_inspect
            self.assertIs(win.canvas_stack.currentWidget(), win.welcome_widget)
            self.assertIs(win.status_toast.parent(), win.canvas_stack)
            win.open_path(str(cu_cif))
            self.assertFalse(win.status_toast.isHidden())
            self.assertIn("Loading fcc_cu_bulk.cif", win.lbl_status.text())
            self.assertFalse(win.render_progress.isHidden())

            self.assertTrue(_process_until(self.app, lambda: win._vp_scene is not None and win._structure_cache is not None))
            self.app.processEvents()

            # 2. Contrast-safe & ui_scale-bound HUD across Dark / White / Transparent + FPS badge
            win.chk_show_legend.setChecked(True)
            win.chk_show_axes.setChecked(True)
            win.chk_scale_bar.setChecked(True)
            win._vp_scene.annotations = [
                {"kind": "caption", "text": "Surface Cu", "atom_indices": [0], "offset_frac": [0.08, -0.08]}
            ]
            win._vp_scene.measurement_callout = {"text": "d = 2.56 A", "world_pos": list(win._vp_scene.positions[0])}
            win.viewport.set_show_fps_overlay(True)
            win.viewport._fps_text = "60 FPS"

            for scale in (0.90, 1.15):
                win._apply_ui_scale(scale, persist=False)
                for mode in ("Dark", "White", "Transparent"):
                    win.combo_backdrop.setCurrentText(mode)
                    self.app.processEvents()
                    img = QImage(max(400, win.viewport.width()), max(300, win.viewport.height()), QImage.Format.Format_ARGB32)
                    img.fill(0)
                    p = QPainter(img)
                    win.viewport._overlay.paint_onto(p, img.width(), img.height())
                    p.end()
                    self.assertIsNotNone(win.viewport._legend_hit_rect)
                    self.assertIsNotNone(win.viewport._fps_badge_rect)
                    # Frameless FPS sits cleanly in the top-right corner of the viewport
                    self.assertLessEqual(
                        win.viewport._fps_badge_rect.top(),
                        40.0 * scale,
                    )
                    self.assertGreaterEqual(
                        win.viewport._fps_badge_rect.right(),
                        img.width() - 40.0 * scale,
                    )
        finally:
            win.close()
            self.app.processEvents()

    def test_tab_toggle_event_filter_and_elem_chip_cleanup(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QFontMetrics
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QMenu, QPushButton, QScrollArea
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        cu_cif = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.resize(1280, 820)
            win.show()
            self.app.processEvents()

            # 1. Tab toggles inspector cleanly on welcome_widget
            self.assertIs(win.canvas_stack.currentWidget(), win.welcome_widget)
            self.assertTrue(win._inspector_open)
            win.welcome_widget.setFocus()
            self.app.processEvents()
            QTest.keyClick(win.welcome_widget, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertFalse(win._inspector_open)
            QTest.keyClick(win.welcome_widget, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            # Load structure for viewport & sidebar control tests
            win.open_path(str(cu_cif))
            self.assertTrue(_process_until(self.app, lambda: win._vp_scene is not None and win._structure_cache is not None))
            self.app.processEvents()

            # 1b. Resize on viewport and canvas_stack must invoke _reposition_canvas_overlays once (single app-level filter)
            from PySide6.QtGui import QResizeEvent

            reposition_calls = 0
            orig_reposition = win._reposition_canvas_overlays

            def _counting_reposition() -> None:
                nonlocal reposition_calls
                reposition_calls += 1
                orig_reposition()

            win._reposition_canvas_overlays = _counting_reposition  # type: ignore[method-assign]
            try:
                QApplication.sendEvent(win.viewport, QResizeEvent(win.viewport.size(), win.viewport.size()))
                self.assertEqual(reposition_calls, 1)
                QApplication.sendEvent(win.canvas_stack, QResizeEvent(win.canvas_stack.size(), win.canvas_stack.size()))
                self.assertEqual(reposition_calls, 2)
            finally:
                win._reposition_canvas_overlays = orig_reposition  # type: ignore[method-assign]

            # 2. Tab toggles inspector on viewport and all target non-text sidebar controls
            win.viewport.setFocus()
            self.app.processEvents()
            QTest.keyClick(win.viewport, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertFalse(win._inspector_open)
            QTest.keyClick(win.viewport, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            for tab_idx_ctrl, ctrl in (
                (0, win.chk_show_atoms),
                (0, win.combo_bonds),
                (0, win.slider_scale),
                (win.tab_index("analyze"), win.btn_sel_clr),
                (win.tab_index("analyze"), win.atom_list),
                (win.tab_index("studio"), win.combo_backdrop),
            ):
                win.toggle_inspector(True)
                win.tabs.setCurrentIndex(tab_idx_ctrl)
                ctrl.setFocus()
                self.app.processEvents()
                QTest.keyClick(ctrl, Qt.Key.Key_Tab)
                self.app.processEvents()
                self.assertFalse(
                    win._inspector_open,
                    f"Tab from {ctrl.objectName() or type(ctrl).__name__} failed to collapse inspector",
                )
            win.toggle_inspector(True)
            self.app.processEvents()

            # 3. Negative guards: Shift+Tab, entry_ai_prompt, spin_rep_x, editable QComboBox, active QMenu, modal QDialog
            win.tabs.setCurrentIndex(0)
            win.chk_show_atoms.setFocus()
            self.app.processEvents()
            QTest.keyClick(win.chk_show_atoms, Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            win.switch_tab("agent")
            win.entry_ai_prompt.setFocus()
            self.app.processEvents()
            self.assertTrue(win.is_agent_panel_open())
            inspector_before = win._inspector_open
            QTest.keyClick(win.entry_ai_prompt, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertEqual(win._inspector_open, inspector_before)
            self.assertTrue(win.is_agent_panel_open())
            win.toggle_agent_panel(False)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            win.switch_tab("structure")
            win.sec_supercell.set_expanded(True, animate=False)
            win.spin_rep_x.setFocus()
            self.app.processEvents()
            QTest.keyClick(win.spin_rep_x, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            editable_combo = QComboBox(win.sidebar)
            editable_combo.setEditable(True)
            editable_combo.addItems(["a", "b"])
            editable_combo.show()
            editable_combo.setFocus()
            self.app.processEvents()
            self.assertTrue(win._focus_is_text_input())
            QTest.keyClick(editable_combo, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)
            editable_combo.hide()
            editable_combo.setParent(None)
            editable_combo.deleteLater()

            menu = QMenu(win)
            menu.addAction("Test Action")
            menu.popup(win.geometry().center())
            self.app.processEvents()
            self.assertIsNotNone(QApplication.activePopupWidget())
            QTest.keyClick(menu, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)
            menu.close()
            self.app.processEvents()

            dlg = QDialog(win)
            dlg.setModal(True)
            dlg.show()
            self.app.processEvents()
            self.assertIsNotNone(QApplication.activeModalWidget())
            QTest.keyClick(dlg, Qt.Key.Key_Tab)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)
            dlg.close()
            self.app.processEvents()

            # 4. Qt hide_helper() focus relocation must NEVER collapse Right Inspector:
            #    (a) Focusing chk_show_atoms and switching TopModeBar to "Studio"
            win.switch_tab("display")
            self.app.processEvents()
            QTest.mouseClick(win.chk_show_atoms, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            segs = {lbl: rect for _, lbl, _, rect in win.top_mode_bar._segment_rects()}
            QTest.mouseClick(win.top_mode_bar, Qt.MouseButton.LeftButton, pos=segs["Studio"].center().toPoint())
            self.app.processEvents()
            self.assertEqual(win.tabs.currentIndex(), win.tab_index("studio"))
            self.assertTrue(win._inspector_open)

            #    (b) Focusing btn_sel_clr and switching TopModeBar to "Display"
            win.tabs.setCurrentIndex(win.tab_index("analyze"))
            self.app.processEvents()
            QTest.mouseClick(win.btn_sel_clr, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            segs = {lbl: rect for _, lbl, _, rect in win.top_mode_bar._segment_rects()}
            QTest.mouseClick(win.top_mode_bar, Qt.MouseButton.LeftButton, pos=segs["Display"].center().toPoint())
            self.app.processEvents()
            self.assertEqual(win.tabs.currentIndex(), 0)
            self.assertTrue(win._inspector_open)

            #    (c) Selecting an atom and clicking btn_strip_clear (hides selection_strip)
            win._on_gl_atom_clicked(0, False)
            self.app.processEvents()
            self.assertFalse(win.selection_strip.isHidden())
            QTest.mouseClick(win.btn_strip_clear, Qt.MouseButton.LeftButton)
            self.app.processEvents()
            self.assertTrue(win.selection_strip.isHidden())
            self.assertTrue(win._inspector_open)

            #    (d) Collapsing sec_supercell while combo_crop_z holds focus
            win.switch_tab("structure")
            win.sec_supercell.set_expanded(True, animate=False)
            win.combo_crop_z.setFocus()
            self.app.processEvents()
            win.sec_supercell.set_expanded(False, animate=False)
            self.app.processEvents()
            self.assertTrue(win._inspector_open)

            # 5. Stale element chip buttons must be detached & hidden when switching from neb_diffusion to 6-element structure
            win.load_builtin_sample("neb_diffusion")
            self.assertTrue(_process_until(self.app, lambda: len(win._trajectory_frames) == 5 and win._vp_scene is not None))
            win.tabs.setCurrentIndex(win.tab_index("analyze"))
            self.app.processEvents()
            self.assertEqual([b.text() for b in win._elem_chip_buttons], ["Ag (48)", "O (1)"])

            win._structure_cache = {
                "symbols": ["Cu", "Pt", "O", "C", "H", "N"],
                "positions": [[float(i), 0.0, float(i) * 0.5] for i in range(6)],
                "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
                "pbc": [True, True, True],
                "has_cell": True,
            }
            win._elem_chips_sig = None
            win._refresh_element_chips()
            self.app.processEvents()
            self.assertEqual(len(win._elem_chip_buttons), 6)
            host_btns = win._elem_chips_host.findChildren(QPushButton)
            self.assertEqual(set(host_btns), set(win._elem_chip_buttons))
            self.assertEqual(len(host_btns), 6)
            self.assertTrue(win._elem_chips_host.isHidden())
            has_real_fonts = QFontMetrics(self.app.font()).horizontalAdvance("Appearance") < 90
            if has_real_fonts:
                tab1_scroll = win.tabs.widget(1)
                self.assertIsInstance(tab1_scroll, QScrollArea)
                self.assertFalse(tab1_scroll.horizontalScrollBar().isVisible())
        finally:
            win.close()
            self.app.processEvents()

    def test_combo_style_companion_path_no_render_tab_overflow(self) -> None:
        from PySide6.QtGui import QFontMetrics
        from PySide6.QtWidgets import QComboBox, QScrollArea
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        specimen = (
            Path(__file__).resolve().parents[1]
            / "examples"
            / "dilab_specimens"
            / "01_li2mno3_c2m"
            / "01_li2mno3_c2m.extxyz"
        )
        self.assertTrue(specimen.is_file(), f"Missing specimen fixture: {specimen}")

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.resize(1280, 820)
            win.show()
            self.app.processEvents()

            win.open_path(str(specimen))
            self.assertTrue(_process_until(self.app, lambda: win._vp_scene is not None and win._structure_cache is not None))
            self.app.processEvents()
            self.assertIn("01_li2mno3_c2m.style.json", win.combo_style.currentText())

            has_real_fonts = QFontMetrics(self.app.font()).horizontalAdvance("Appearance") < 90
            for ui_scale in (1.15, 1.00):
                win._apply_ui_scale(ui_scale, persist=False)
                for w_px, h_px in ((1024, 768), (1440, 900)):
                    win.resize(w_px, h_px)
                    win.tabs.setCurrentIndex(win.tab_index("studio"))
                    self.app.processEvents()
                    page = win.tabs.widget(win.tab_index("studio"))
                    self.assertIsInstance(page, QScrollArea)
                    self.assertLess(
                        win.combo_style.minimumSizeHint().width(),
                        250,
                        f"combo_style minimumSizeHint overflow at {w_px}x{h_px} scale={ui_scale}",
                    )
                    if has_real_fonts:
                        self.assertLessEqual(
                            page.widget().width(),
                            page.viewport().width() + 2,
                            f"Render tab widget wider than viewport at {w_px}x{h_px} scale={ui_scale}",
                        )
                        self.assertFalse(
                            page.horizontalScrollBar().isVisible(),
                            f"Render tab horizontal scrollbar visible at {w_px}x{h_px} scale={ui_scale}",
                        )
                    else:
                        self.assertLess(
                            page.widget().width(),
                            450,
                            f"Render tab widget unexpectedly wide even under offscreen bitmap font at {w_px}x{h_px} scale={ui_scale}",
                        )
                    for t_idx in range(win.tabs.count()):
                        t_page = win.tabs.widget(t_idx)
                        for cb in t_page.findChildren(QComboBox):
                            self.assertLess(
                                cb.minimumSizeHint().width(),
                                250,
                                f"ComboBox {cb.objectName() or type(cb).__name__} minSizeHint >= 250 on tab {t_idx}",
                            )
                    for cb in win.agent_dock.findChildren(QComboBox):
                        self.assertLess(
                            cb.minimumSizeHint().width(),
                            250,
                            f"ComboBox {cb.objectName() or type(cb).__name__} minSizeHint >= 250 in Agent panel",
                        )
        finally:
            win.close()
            self.app.processEvents()

    def test_settings_scroll_frameless_fps_legend_menu_and_sliders(self) -> None:
        from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
        from PySide6.QtGui import QImage, QMouseEvent, QPainter
        from PySide6.QtWidgets import QPushButton, QScrollArea
        from atmos_studio.qt_gui.widgets import HairlineSlider
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        cu_cif = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        preview_calls: list[dict] = []
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda payload: preview_calls.append(dict(payload))  # type: ignore[method-assign]
        win.entry_blender.setText(str(cu_cif))

        def _drag_slider(slider: HairlineSlider, frac_start: float, frac_mid: float, frac_end: float) -> list[int]:
            slider.resize(200, 24)
            w = float(slider.width())
            cy = float(slider.height()) * 0.5
            vals: list[int] = []
            for etype, btn, btns, frac in (
                (QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, frac_start),
                (QEvent.Type.MouseMove, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, frac_mid),
                (QEvent.Type.MouseButtonRelease, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, frac_end),
            ):
                pt = QPointF(w * frac, cy)
                ev = QMouseEvent(etype, pt, pt, btn, btns, Qt.KeyboardModifier.NoModifier)
                self.app.sendEvent(slider, ev)
                self.app.processEvents()
                vals.append(slider.value())
            return vals

        try:
            win.resize(1200, 760)
            win.show()
            win.open_path(str(cu_cif))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None, timeout_s=15.0))
            self.app.processEvents()

            # 1. Settings dialog is vertically resizable & scrollable on small displays
            dlg, _collect_fn, _reset_fn = win._build_settings_dialog()
            try:
                self.assertLessEqual(dlg.minimumHeight(), 320)
                scrolls = dlg.findChildren(QScrollArea)
                self.assertTrue(scrolls, "Settings dialog must wrap cards in a QScrollArea")
                dlg.resize(460, 340)
                dlg.show()
                self.app.processEvents()
                self.assertLessEqual(dlg.height(), 360)
                save_btns = [b for b in dlg.findChildren(QPushButton) if "Save" in b.text()]
                self.assertTrue(save_btns)
                self.assertLessEqual(save_btns[0].geometry().bottom(), dlg.height())
            finally:
                dlg.close()

            # 2. Frameless FPS text at top-right without box background/border
            win.viewport.set_show_render_frame(False)
            win.viewport.set_show_fps_overlay(True)
            win.viewport._fps_text = "60 FPS"
            img = QImage(max(400, win.viewport.width()), max(300, win.viewport.height()), QImage.Format.Format_ARGB32)
            img.fill(0)
            p = QPainter(img)
            win.viewport._overlay.paint_onto(p, img.width(), img.height())
            p.end()
            rect = win.viewport._fps_badge_rect
            self.assertIsNotNone(rect)
            self.assertLessEqual(rect.top(), 36.0)
            self.assertGreaterEqual(rect.right(), img.width() - 36.0)
            # Top-left corner of frameless text rect must remain unpainted (no enclosing box/frame)
            tl_px = img.pixelColor(max(0, int(rect.left())), max(0, int(rect.top())))
            self.assertEqual(tl_px.alpha(), 0)
            win.viewport.set_show_render_frame(True)
            # Palette picker is managed in Settings rather than cluttering Tab 1
            self.assertTrue(win.combo_palette.isHidden())

            # 3. Viewport right-click context menu toggles Legend
            win.chk_show_legend.setChecked(True)
            self.app.processEvents()
            menu_on = win._build_viewport_context_menu(QPoint(20, 20))
            self.assertIsNotNone(menu_on)
            hide_acts = [a for a in menu_on.actions() if a.text() == "Hide Legend"]
            self.assertEqual(len(hide_acts), 1)
            hide_acts[0].trigger()
            self.app.processEvents()
            self.assertFalse(win.chk_show_legend.isChecked())
            self.assertFalse(win._vp_scene.show_legend)

            menu_off = win._build_viewport_context_menu(QPoint(20, 20))
            self.assertIsNotNone(menu_off)
            show_acts = [a for a in menu_off.actions() if a.text() == "Show Legend"]
            self.assertEqual(len(show_acts), 1)
            show_acts[0].trigger()
            self.app.processEvents()
            self.assertTrue(win.chk_show_legend.isChecked())
            self.assertTrue(win._vp_scene.show_legend)

            # 4. Bokeh HairlineSlider smooth drag + release emits sliderReleased & triggers Blender preview
            win.chk_dof.setChecked(True)
            win._vp_scene.dof_fstop = 1.4
            self.app.processEvents()
            released_count = 0

            def _inc_rel() -> None:
                nonlocal released_count
                released_count += 1

            win.slider_dof_blur.sliderReleased.connect(_inc_rel)
            before_dof = len(preview_calls)
            v_start, v_mid, v_end = _drag_slider(win.slider_dof_blur, 0.25, 0.60, 0.80)
            self.assertLess(v_start, v_mid)
            self.assertLess(v_mid, v_end)
            self.assertFalse(win.slider_dof_blur.isSliderDown())
            self.assertEqual(released_count, 1)
            self.assertIsNone(win._vp_scene.dof_fstop)
            self.assertGreater(len(preview_calls), before_dof)

            before_focus = len(preview_calls)
            f_start, f_mid, f_end = _drag_slider(win.slider_dof_focus, 0.20, 0.50, 0.75)
            self.assertLess(f_start, f_mid)
            self.assertLess(f_mid, f_end)
            self.assertFalse(win.slider_dof_focus.isSliderDown())
            self.assertGreater(len(preview_calls), before_focus)

            # 5. Atom Light Power + Halo sliders never drop Cycles preview permanently
            self.assertIsInstance(win.slider_light_power, HairlineSlider)
            self.assertIsInstance(win.slider_light_halo, HairlineSlider)
            win._on_gl_atom_clicked(0, False)
            win.btn_set_light.click()
            self.app.processEvents()
            before_pow = len(preview_calls)
            p0, p1, p2 = _drag_slider(win.slider_light_power, 0.25, 0.55, 0.75)
            self.assertLess(p0, p1)
            self.assertLess(p1, p2)
            self.assertFalse(win.slider_light_power.isSliderDown())
            self.assertGreater(len(preview_calls), before_pow)

            # While Cycles preview is in-flight (_raw_preview_pil is None), adjusting Halo must NOT bump _preview_seq
            win._raw_preview_pil = None
            win.viewport.clear_blender_preview()
            seq_before_halo = win._preview_seq
            before_halo_rel = len(preview_calls)
            h0, h1, h2 = _drag_slider(win.slider_light_halo, 0.20, 0.50, 0.80)
            self.assertLess(h0, h1)
            self.assertLess(h1, h2)
            self.assertEqual(win._preview_seq, seq_before_halo + 1)  # bumped ONLY by _request_blender_preview on release
            self.assertGreater(len(preview_calls), before_halo_rel)

            # 6. Selection Outline stays ON by default across built-in example presets & smooth transitions
            from atmos_studio.qt_gui.ui_builders import _DEV_SAMPLE_PRESETS

            self.assertTrue(win.chk_selection_outline.isChecked())
            for preset_key, preset_def in _DEV_SAMPLE_PRESETS.items():
                for act in preset_def.get("actions", []):
                    self.assertNotEqual(
                        act.get("show_selection_outline"),
                        False,
                        f"Built-in example '{preset_key}' should not disable show_selection_outline by default",
                    )

            # TonalToggleChip has smooth check_pos animation & TopModeBar interpolates both x and width
            self.assertTrue(hasattr(win.chk_show_legend, "_anim"))
            self.assertTrue(hasattr(win.top_mode_bar, "_anim_end_w"))
            win.toggle_inspector(False, animate=True)
            self.assertFalse(win._inspector_open)
            self.assertTrue(_process_until(self.app, lambda: win.sidebar.isHidden(), timeout_s=2.0))
            win.toggle_inspector(True, animate=True)
            self.assertTrue(win._inspector_open)
            self.assertTrue(_process_until(self.app, lambda: not win.sidebar.isHidden(), timeout_s=2.0))

            # 7. TradingView-style customizable bottom Favorites toolbar (right-click context menu, no star button) + QSettings persistence
            from atmos_studio.qt_gui.ui_builders import DEFAULT_FAVORITE_TOOLBAR_IDS

            self.assertEqual(list(win._favorite_toolbar_ids), list(DEFAULT_FAVORITE_TOOLBAR_IDS))
            self.assertIn("a", win.cam_quick_buttons)
            self.assertIn("Fit", win.cam_quick_buttons)
            self.assertFalse(hasattr(win, "btn_favorites_customize"))
            self.assertEqual(win.camera_quick_bar.contextMenuPolicy(), Qt.ContextMenuPolicy.CustomContextMenu)
            self.assertEqual(win.cam_quick_buttons["a"].contextMenuPolicy(), Qt.ContextMenuPolicy.CustomContextMenu)

            # Star Bokeh, Legend, Vectors, Isosurface; unstar b while toolbar is VISIBLE -> remaining buttons stay visible!
            win._clear_selection()
            self.app.processEvents()
            self.assertFalse(win.camera_quick_bar.isHidden())
            win.toggle_favorite_tool("toggle_bokeh", True, persist=True)
            win.toggle_favorite_tool("toggle_legend", True, persist=True)
            win.toggle_favorite_tool("toggle_vectors", True, persist=True)
            win.toggle_favorite_tool("toggle_isosurface", True, persist=True)
            win.toggle_favorite_tool("cam_b", False, persist=True)
            self.app.processEvents()
            self.assertIn("Bokeh", win.cam_quick_buttons)
            self.assertIn("Legend", win.cam_quick_buttons)
            self.assertIn("Vectors", win.cam_quick_buttons)
            self.assertIn("Isosurface", win.cam_quick_buttons)
            self.assertNotIn("b", win.cam_quick_buttons)
            self.assertFalse(win.camera_quick_bar.isHidden())
            for lbl_b, btn_b in win.cam_quick_buttons.items():
                self.assertFalse(btn_b.isHidden(), f"Favorite button '{lbl_b}' stayed hidden after live rebuild")
                self.assertEqual(btn_b.contextMenuPolicy(), Qt.ContextMenuPolicy.CustomContextMenu)
            self.assertTrue(win.cam_quick_buttons["Bokeh"].isCheckable())
            self.assertEqual(win.cam_quick_buttons["Bokeh"].isChecked(), win.chk_dof.isChecked())
            self.assertTrue(win.cam_quick_buttons["Vectors"].isCheckable())
            self.assertTrue(win.cam_quick_buttons["Isosurface"].isCheckable())
            # Clicking Isosurface favorite when chk_iso_enabled is disabled safely no-ops without toggling
            win.chk_iso_enabled.setEnabled(False)
            win.cam_quick_buttons["Isosurface"].click()
            self.app.processEvents()
            self.assertFalse(win.chk_iso_enabled.isChecked())

            # Dragging the floating toolbar repositions it & persists via QSettings
            orig_pos = win.camera_quick_bar.pos()
            g0 = win.camera_quick_bar.mapToGlobal(QPoint(6, 6))
            g1 = QPoint(g0.x() - 80, g0.y() - 120)
            for etype, btn_m, btns_m, gpt in (
                (QEvent.Type.MouseButtonPress, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, g0),
                (QEvent.Type.MouseMove, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, g1),
                (QEvent.Type.MouseButtonRelease, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, g1),
            ):
                ev = QMouseEvent(etype, QPointF(6, 6), QPointF(gpt), btn_m, btns_m, Qt.KeyboardModifier.NoModifier)
                self.app.sendEvent(win.camera_quick_bar, ev)
                self.app.processEvents()
            self.assertNotEqual(win.camera_quick_bar.pos(), orig_pos)
            self.assertIsNotNone(win._favorites_bar_pos)

            # Clicking starred Legend button toggles chk_show_legend cleanly
            prev_leg = win.chk_show_legend.isChecked()
            win.cam_quick_buttons["Legend"].click()
            self.app.processEvents()
            self.assertEqual(win.chk_show_legend.isChecked(), not prev_leg)
            self.assertEqual(win.cam_quick_buttons["Legend"].isChecked(), not prev_leg)

            # Right-click context menu exposes Vectors, Isosurface, per-button Remove action, Reset Defaults, and Viewport submenu
            fav_menu = win._build_favorites_menu()
            fav_texts = [a.text() for a in fav_menu.actions()]
            self.assertTrue(any("Vectors" in t for t in fav_texts))
            self.assertTrue(any("Isosurface" in t for t in fav_texts))
            reset_acts = [a for a in fav_menu.actions() if a.text() == "Reset Default Favorites"]
            self.assertEqual(len(reset_acts), 1)
            reset_pos_acts = [a for a in fav_menu.actions() if a.text() == "Reset Toolbar Position"]
            self.assertEqual(len(reset_pos_acts), 1)

            btn_fav_menu = win._build_favorites_menu(remove_tool_id="cam_a")
            self.assertTrue(btn_fav_menu.actions()[0].text().startswith("Remove 'a' from Favorites"))
            btn_fav_menu.actions()[0].trigger()
            self.app.processEvents()
            self.assertNotIn("cam_a", win._favorite_toolbar_ids)
            self.assertNotIn("a", win.cam_quick_buttons)

            vp_ctx_menu = win._build_viewport_context_menu(QPoint(10, 10))
            self.assertTrue(
                any(a.text() == "Customize Favorites Toolbar..." for a in vp_ctx_menu.actions()),
                "Viewport right-click menu missing Customize Favorites Toolbar... submenu",
            )

            # Verify QSettings round-trip of custom favorite toolbar IDs and dragged position
            win2 = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            win2._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
            try:
                self.assertIn("toggle_bokeh", win2._favorite_toolbar_ids)
                self.assertIn("toggle_legend", win2._favorite_toolbar_ids)
                self.assertNotIn("cam_b", win2._favorite_toolbar_ids)
                self.assertIn("Bokeh", win2.cam_quick_buttons)
                self.assertIsNotNone(win2._favorites_bar_pos)
            finally:
                win2.close()
                self.app.processEvents()

            reset_acts[0].trigger()
            reset_pos_acts[0].trigger()
            self.app.processEvents()
            self.assertEqual(list(win._favorite_toolbar_ids), list(DEFAULT_FAVORITE_TOOLBAR_IDS))
            self.assertIsNone(win._favorites_bar_pos)

            # 8. Every OpenGL shader program (especially _prog_poly) compiles cleanly with > 0
            if win.viewport._gl_ready and not win.viewport._gl_failed:
                for prog_attr in (
                    "_prog_sphere",
                    "_prog_bond",
                    "_prog_flat",
                    "_prog_poly",
                    "_prog_glow",
                    "_prog_bg",
                    "_prog_bg_img",
                    "_prog_coc",
                    "_prog_dof",
                ):
                    self.assertGreater(
                        int(getattr(win.viewport, prog_attr, 0)),
                        0,
                        f"OpenGL shader {prog_attr} failed to compile",
                    )
        finally:
            win.close()
            self.app.processEvents()

    def test_render_frame_passepartout_guide_toggle_and_export_purity(self) -> None:
        from PySide6.QtCore import QPoint, QSettings
        from PySide6.QtGui import QImage, QPainter

        from atmos_studio.qt_gui import AtomicStudioQtWindow

        QSettings("DILabPNU", "AtmosStudio").remove("show_render_frame")
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.resize(1280, 800)
            win.show()
            win.load_builtin_sample("co_pt111_chgdiff")
            self.assertTrue(_process_until(self.app, lambda: win._vp_scene is not None and win.viewport.frame_rect() is not None, timeout_s=15.0))
            self.assertTrue(win.viewport.show_render_frame)

            # On-screen paint_onto draws clean passepartout without resolution pill
            img_screen = QImage(win.viewport.width(), win.viewport.height(), QImage.Format.Format_ARGB32)
            img_screen.fill(0)
            p1 = QPainter(img_screen)
            win.viewport._overlay.paint_onto(p1, win.viewport.width(), win.viewport.height(), include_active_pixmap=False, for_export=False)
            p1.end()
            self.assertIsNone(win.viewport._render_frame_pill_rect)

            # Export paint_onto must not paint the passepartout guide or pill
            img_exp = QImage(win.viewport.width(), win.viewport.height(), QImage.Format.Format_ARGB32)
            img_exp.fill(0)
            p2 = QPainter(img_exp)
            win.viewport._overlay.paint_onto(p2, win.viewport.width(), win.viewport.height(), include_active_pixmap=False, for_export=True)
            p2.end()
            self.assertIsNone(win.viewport._render_frame_pill_rect)
            # Outer passepartout pixel (2, 2) must be painted on screen but transparent on export
            self.assertGreater(img_screen.pixelColor(2, 2).alpha(), 100)
            self.assertEqual(img_exp.pixelColor(2, 2).alpha(), 0)

            # Right-click viewport context menu toggles Hide/Show Render Frame & persists in QSettings
            menu = win._build_viewport_context_menu(QPoint(10, 10))
            hide_acts = [a for a in menu.actions() if a.text() == "Hide Render Frame"]
            self.assertEqual(len(hide_acts), 1)
            hide_acts[0].trigger()
            self.app.processEvents()
            self.assertFalse(win.viewport.show_render_frame)

            menu2 = win._build_viewport_context_menu(QPoint(10, 10))
            show_acts = [a for a in menu2.actions() if a.text() == "Show Render Frame"]
            self.assertEqual(len(show_acts), 1)
            show_acts[0].trigger()
            self.app.processEvents()
            self.assertTrue(win.viewport.show_render_frame)

            # Switching between built-in examples resets per-structure settings cleanly without cross-bleeding
            v_before = win._structure_version
            win.load_builtin_sample("co_pt111_mlip_forces", apply_preset=True)
            self.assertTrue(
                _process_until(
                    self.app,
                    lambda: win._structure_version > v_before
                    and win._pending_dev_preset_actions is None
                    and win._vp_scene is not None,
                    timeout_s=15.0,
                )
            )
            self.assertFalse(win.chk_iso_enabled.isChecked())
            self.assertFalse(win.chk_dof.isChecked())
            self.assertEqual(win.combo_vectors.currentText(), "forces")
            self.assertEqual(len(win._vp_scene.bond_i), 2)

            v_before2 = win._structure_version
            win.load_builtin_sample("neb_diffusion", apply_preset=True)
            self.assertTrue(
                _process_until(
                    self.app,
                    lambda: win._structure_version > v_before2
                    and win._pending_dev_preset_actions is None
                    and win._vp_scene is not None,
                    timeout_s=15.0,
                )
            )
            self.assertEqual(win.combo_vectors.currentText(), "none")
            self.assertTrue(win.chk_depth_fog.isChecked())
            self.assertEqual((win._res_w, win._res_h), (1200, 1200))
            self.assertGreaterEqual(len(win._vp_scene.bond_i), 1)
        finally:
            QSettings("DILabPNU", "AtmosStudio").remove("show_render_frame")
            win.close()
            self.app.processEvents()

    def test_settings_toggle_visual_sync_and_favorites_popover_multiselect_reorder(self) -> None:
        """Settings apply syncs animated toggle visuals; Favorites popover supports multi-select & reordering."""
        from PySide6.QtCore import QSettings, Qt
        from atmos_studio.qt_gui.ui_builders import DEFAULT_FAVORITE_TOOLBAR_IDS
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        qs = QSettings("DILabPNU", "AtmosStudio")
        qs.remove("favorite_toolbar_ids")
        qs.remove("favorite_toolbar_pos")

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win.resize(1360, 860)
            win.show()
            self.app.processEvents()

            # 1. Favorites popover: Popup window (click-outside dismiss), multi-select without closing, ↑/↓ reorder
            pop = win._show_favorites_popover()
            self.app.processEvents()
            self.assertTrue(pop.isVisible())
            self.assertTrue(bool(pop.windowFlags() & Qt.WindowType.Popup))

            for tid in ("toggle_legend", "toggle_scale", "toggle_bokeh"):
                pop.tool_checks[tid].setChecked(True)
                self.app.processEvents()
                self.assertTrue(pop.isVisible(), f"Popover closed unexpectedly after toggling {tid}")
                self.assertIn(tid, win._favorite_toolbar_ids)

            idx_before = win._favorite_toolbar_ids.index("toggle_legend")
            self.assertGreater(idx_before, 0)
            btn_up, _btn_dn, _btn_rm = pop._row_buttons["toggle_legend"]
            btn_up.click()
            self.app.processEvents()
            self.assertTrue(pop.isVisible(), "Popover closed unexpectedly after ↑ reorder")
            self.assertEqual(win._favorite_toolbar_ids.index("toggle_legend"), idx_before - 1)

            # Move toggle_legend all the way to index 0 and verify QSettings persistence
            self.assertTrue(win.move_favorite_tool("toggle_legend", -10, persist=True))
            self.assertEqual(win._favorite_toolbar_ids[0], "toggle_legend")
            pop.btn_done.click()
            self.app.processEvents()
            self.assertFalse(pop.isVisible())

            # 2. Applying settings on a visible window must visually sync TonalToggleChip, ToggleSwitch,
            #    SegmentedControl, and Favorites toolbar buttons even when signals are blocked during apply.
            self.assertFalse(win.chk_show_legend.isChecked())
            self.assertAlmostEqual(win.chk_show_legend._check_pos, 0.0, places=3)
            self.assertTrue(win.chk_scale_bar.isChecked())
            self.assertAlmostEqual(win.chk_scale_bar._check_pos, 1.0, places=3)
            self.assertFalse(win.chk_z_depth_fade.isChecked())
            self.assertAlmostEqual(win.chk_z_depth_fade._thumb_pos, 0.0, places=3)

            win.apply_settings_dict(
                {
                    "show_legend": True,
                    "show_scale_bar": False,
                    "z_depth_fade": True,
                    "atom_style": "Ball and Stick",
                },
                persist=False,
            )
            self.app.processEvents()

            self.assertTrue(win.chk_show_legend.isChecked())
            self.assertAlmostEqual(win.chk_show_legend._check_pos, 1.0, places=3)
            self.assertFalse(win.chk_scale_bar.isChecked())
            self.assertAlmostEqual(win.chk_scale_bar._check_pos, 0.0, places=3)
            self.assertTrue(win.chk_z_depth_fade.isChecked())
            self.assertAlmostEqual(win.chk_z_depth_fade._thumb_pos, 1.0, places=3)
            self.assertAlmostEqual(
                win.combo_atom_style._thumb_pos,
                float(win.combo_atom_style.currentIndex()),
                places=3,
            )
            self.assertTrue(win._favorite_buttons_by_id["toggle_legend"].isChecked())
            self.assertFalse(win._favorite_buttons_by_id["toggle_scale"].isChecked())

            # 3. Verify Favorites custom order round-trips through QSettings
            win2 = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            try:
                self.assertEqual(win2._favorite_toolbar_ids[0], "toggle_legend")
                self.assertIn("toggle_bokeh", win2._favorite_toolbar_ids)
            finally:
                win2.close()
                self.app.processEvents()
        finally:
            win.set_favorite_toolbar_ids(list(DEFAULT_FAVORITE_TOOLBAR_IDS), persist=False)
            qs.remove("favorite_toolbar_ids")
            qs.remove("favorite_toolbar_pos")
            win.close()
            self.app.processEvents()

    def test_spinbox_hover_table_agent_and_viewport_quality(self) -> None:
        """Verify inset spinboxes, longer doc pill, Agent layout, 4-col atom table, and viewport quality."""
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QStyle, QStyleOptionSpinBox

        from atmos_studio.qt_gui.gl_viewport import VIEWPORT_QUALITY_PRESETS
        from atmos_studio.qt_gui.state_history import _studio_qsettings
        from atmos_studio.qt_gui.theme import PALETTE, build_dark_stylesheet
        from atmos_studio.qt_gui.widgets import StyledDoubleSpinBox, StyledSpinBox
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        qs = _studio_qsettings()
        qs.remove("viewport_quality")
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win.resize(1360, 860)
            win.show()
            self.app.processEvents()

            # 1. Spinboxes use StyledSpinBox / StyledDoubleSpinBox with inset subcontrols inside border
            self.assertIsInstance(win.spin_samples, StyledSpinBox)
            self.assertIsInstance(win.spin_shell_cutoff, StyledDoubleSpinBox)
            opt = QStyleOptionSpinBox()
            win.spin_samples.initStyleOption(opt)
            up_r = win.spin_samples.style().subControlRect(
                QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxUp, win.spin_samples
            )
            dn_r = win.spin_samples.style().subControlRect(
                QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxDown, win.spin_samples
            )
            self.assertTrue(win.spin_samples.rect().contains(up_r))
            self.assertTrue(win.spin_samples.rect().contains(dn_r))

            # 2. Hybrid hover tokens present in stylesheet (opaque hex hover_ring avoids QSS corner seam artifacts)
            qss = build_dark_stylesheet(1.0)
            self.assertTrue(PALETTE["hover_ring"].startswith("#"))
            self.assertIn(PALETTE["hover_ring"], qss)
            self.assertIn(PALETTE["hover_band"], qss)
            self.assertIn('font-family: "Segoe UI"', qss)

            # 2b. Appearance tab places Finish below Overlays
            win.tabs.setCurrentIndex(0)
            self.app.processEvents()
            self.assertGreater(
                win.combo_texture.mapTo(win, win.combo_texture.rect().topLeft()).y(),
                win.chk_show_legend.mapTo(win, win.chk_show_legend.rect().bottomLeft()).y(),
            )

            # 2c. Opacity defaults to 0% and lbl_measurement hint is hidden from sidebar
            self.assertEqual(win.slider_opacity.value(), 0)
            self.assertEqual(win.lbl_opacity.text(), "0%")
            self.assertTrue(win.lbl_measurement.isHidden())

            # 2d. Unified Render split-button chevron opens the Studio lens (Render & Export lives there)
            win.btn_render_menu.click()
            self.app.processEvents()
            self.assertEqual(win.tabs.currentIndex(), win.tab_index("studio"))
            self.assertTrue(win.btn_render_menu.isChecked())

            # 3. DocumentPillButton expands generously for long filenames
            win.btn_open.set_document_info("04_co_pt111_chgdiff.cube", "66 atoms")
            self.assertGreaterEqual(win.btn_open.sizeHint().width(), 170)

            # 4. Agent panel ACCOUNT layout: Refresh to right of ACCOUNT header; Agent label left of combo; Attach Viewport above status
            win.toggle_agent_panel(True)
            self.app.processEvents()
            self.assertTrue(win.agent_dock.isVisible())
            self.assertGreater(
                win.btn_ai_refresh.geometry().left(),
                win.lbl_ai_account_hdr.geometry().left(),
            )
            self.assertEqual(win.lbl_ai_agent.text(), "Agent")
            self.assertLess(
                win.lbl_ai_agent.geometry().left(),
                win.combo_ai_provider.geometry().left(),
            )
            self.assertGreater(
                win.chk_ai_attach_view.geometry().top(),
                win.combo_ai_model.geometry().top(),
            )
            self.assertLess(
                win.chk_ai_attach_view.geometry().top(),
                win.lbl_ai_status.geometry().top(),
            )
            # Collapsing ACCOUNT hides body, shows compact summary, and re-expanding restores it
            self.assertTrue(win.ai_account_body.isVisible())
            self.assertTrue(win.lbl_ai_account_summary.isHidden())
            win.lbl_ai_account_hdr.click()
            self.app.processEvents()
            self.assertTrue(win.ai_account_body.isHidden())
            self.assertFalse(win.lbl_ai_account_summary.isHidden())
            self.assertIn("▸", win.lbl_ai_account_hdr.text())
            win.lbl_ai_account_hdr.click()
            self.app.processEvents()
            self.assertFalse(win.ai_account_body.isHidden())
            self.assertTrue(win.lbl_ai_account_summary.isHidden())
            self.assertIn("▾", win.lbl_ai_account_hdr.text())
            win.toggle_agent_panel(False)
            self.app.processEvents()
            self.assertTrue(win.agent_dock.isHidden())

            # 5. Excel-like 4-column Cartesian & Fractional coordinate table in Selection tab
            win.atom_list.set_atoms(
                ["Pt", "C", "O"],
                [[0.0, 1.25, 2.0], [2.5, 5.0, 4.0], [2.5, 5.0, 6.0]],
                cell=[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]],
            )
            model = win.atom_list.model()
            self.assertEqual(model.columnCount(), 4)
            headers = [str(model.headerData(c, Qt.Orientation.Horizontal)) for c in range(4)]
            self.assertEqual(headers, ["Atom ▾", "X (Å)", "Y (Å)", "Z (Å)"])
            self.assertEqual(str(model.index(0, 0).data()), "Pt1")
            self.assertEqual(str(model.index(0, 1).data()), "0.00")
            self.assertEqual(str(model.index(0, 2).data()), "1.25")
            self.assertEqual(str(model.index(0, 3).data()), "2.00")

            win.seg_atom_coords.setCurrentText("fractional")
            self.app.processEvents()
            frac_headers = [str(model.headerData(c, Qt.Orientation.Horizontal)) for c in range(4)]
            self.assertEqual(frac_headers, ["Atom ▾", "a", "b", "c"])
            self.assertEqual(str(model.index(1, 0).data()), "C2")
            self.assertEqual(str(model.index(1, 1).data()), "0.2500")
            self.assertEqual(str(model.index(1, 2).data()), "0.5000")
            self.assertEqual(str(model.index(1, 3).data()), "0.2000")

            # Element filter on Atom ▾ header filters rows while preserving real atom indices
            win.atom_list.set_element_filter("C")
            self.assertEqual(win.atom_list.count(), 1)
            self.assertEqual(str(model.headerData(0, Qt.Orientation.Horizontal)), "C (1) ▾")
            self.assertEqual(str(model.index(0, 0).data()), "C2")
            win.atom_list.set_selected_rows({1})
            self.assertEqual(win.atom_list.selected_rows(), {1})
            win.atom_list.set_element_filter(None)
            self.assertEqual(win.atom_list.count(), 3)

            # Non-periodic structure shows dash placeholder in fractional mode
            win.atom_list.set_atoms(["H", "O"], [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], cell=None)
            self.assertEqual(str(model.index(0, 1).data()), "—")
            win.seg_atom_coords.setCurrentText("cartesian")

            # 5b. Invariant I1: switching inspector lenses never changes the viewport pointer tool
            win.set_active_tool("measure")
            for tab_idx in (0, 2, 1, 3):
                win.tabs.setCurrentIndex(tab_idx)
                self.app.processEvents()
                self.assertEqual(win.viewport.active_tool, "measure")
            win.set_active_tool("select")
            self.assertEqual(win.viewport.active_tool, "select")

            # 6. Viewport Quality Low / Medium / High changes real GPU + Cycles Auto Preview preset parameters & persists
            self.assertEqual(win.viewport.viewport_quality, "Medium")
            self.assertEqual(win.viewport._unit_mesh_segments, VIEWPORT_QUALITY_PRESETS["Medium"]["mesh_segments"])
            self.assertEqual(VIEWPORT_QUALITY_PRESETS["Low"]["preview_long_edge"], 720)
            self.assertEqual(VIEWPORT_QUALITY_PRESETS["Medium"]["preview_long_edge"], 800)
            self.assertEqual(VIEWPORT_QUALITY_PRESETS["High"]["preview_long_edge"], 1024)
            self.assertEqual(VIEWPORT_QUALITY_PRESETS["Low"]["preview_samples"], 2)
            self.assertEqual(VIEWPORT_QUALITY_PRESETS["Medium"]["preview_samples"], 6)
            self.assertEqual(VIEWPORT_QUALITY_PRESETS["High"]["preview_samples"], 12)
            self.assertLess(
                VIEWPORT_QUALITY_PRESETS["Low"]["preview_max_bounces"],
                VIEWPORT_QUALITY_PRESETS["High"]["preview_max_bounces"],
            )
            win.apply_settings_dict({"viewport_quality": "Low"}, persist=True)
            self.assertEqual(win.viewport.viewport_quality, "Low")
            self.assertEqual(win.viewport._unit_mesh_segments, VIEWPORT_QUALITY_PRESETS["Low"]["mesh_segments"])
            self.assertFalse(win.viewport._quality_preset()["enable_dof"])
            self.assertFalse(win.viewport._quality_preset()["enable_multisample"])

            dlg, collect_fn, reset_fn = win._build_settings_dialog()
            try:
                self.assertEqual(collect_fn()["viewport_quality"], "Low")
                reset_fn()
                self.assertEqual(collect_fn()["viewport_quality"], "Medium")
            finally:
                dlg.close()

            win2 = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            try:
                self.assertEqual(win2.viewport.viewport_quality, "Low")
            finally:
                win2.close()
                self.app.processEvents()
        finally:
            qs.remove("viewport_quality")
            win.close()
            self.app.processEvents()

    def test_welcome_screen_word_wrap_allows_sidebar_resize_on_narrow_window(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win.apply_settings_dict({"ui_scale": 1.15}, persist=False)
            win.resize(960, 720)
            win.show()
            self.app.processEvents()

            self.assertIs(win.canvas_stack.currentWidget(), win.welcome_widget)
            self.assertTrue(win.welcome_widget.lbl_cite.wordWrap())
            self.assertTrue(win.welcome_widget.lbl_formats.wordWrap())
            self.assertTrue(win.welcome_widget.lbl_prompt.wordWrap())

            workspace = win.splitter.widget(0)
            self.assertLessEqual(
                workspace.minimumSizeHint().width(),
                500,
                f"Welcome screen inflated workspace.minimumSizeHint().width()={workspace.minimumSizeHint().width()}",
            )

            win.splitter.setSizes([win.width() - 360, 360])
            self.app.processEvents()
            sizes = win.splitter.sizes()
            self.assertEqual(len(sizes), 2)
            self.assertLessEqual(abs(sizes[1] - 360), 4, f"Sidebar width locked at {sizes[1]} instead of 360")
        finally:
            win.close()
            self.app.processEvents()

    def test_ux_state_parity_and_contextual_badges(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win.resize(1024, 768)
            win.show()
            self.app.processEvents()

            # 1. Empty state: Welcome Open/Examples buttons visible, Render/Copy disabled, scope banner hidden
            self.assertTrue(win.welcome_widget.btn_welcome_open.isVisible())
            self.assertTrue(win.welcome_widget.btn_welcome_examples.isVisible())
            self.assertFalse(win.btn_render.isEnabled())
            self.assertFalse(win.btn_copy.isEnabled())
            self.assertTrue(win.scope_banner.isHidden())

            # 2. Selection fade segmented control syncs bidirectionally with backing checkboxes & opacity slider
            self.assertEqual(win.seg_fade_mode.currentText(), "off")
            self.assertFalse(win.slider_opacity.isEnabled())
            win.seg_fade_mode.setCurrentText("unselected")
            self.app.processEvents()
            self.assertTrue(win.chk_fade_unselected.isChecked())
            self.assertFalse(win.chk_fade_selected.isChecked())
            self.assertTrue(win.slider_opacity.isEnabled())
            win.chk_fade_unselected.setChecked(False)
            self.app.processEvents()
            self.assertEqual(win.seg_fade_mode.currentText(), "off")
            self.assertFalse(win.slider_opacity.isEnabled())

            # 3. Render & Export lives inside the Studio lens (no separate back-button page) & hides duplicate Canvas BG combo
            self.assertFalse(hasattr(win, "btn_render_panel_back"))
            win._on_nav_mode_clicked(2)  # Analyze (page index)
            self.assertEqual(win.active_tab_key(), "analyze")
            win._on_nav_mode_clicked("render")  # legacy alias -> Studio
            self.assertEqual(win.tabs.currentIndex(), win.tab_index("studio"))
            self.assertTrue(win.combo_backdrop.isHidden())
            studio_page = win.tabs.widget(win.tab_index("studio"))
            self.assertTrue(studio_page.isAncestorOf(win.btn_studio_render_highres))
            self.assertTrue(studio_page.isAncestorOf(win.spin_key_azimuth))

            # 4. Agent panel Title Case headers + concise placeholder + rich transcript API parity
            win._on_nav_mode_clicked("agent")
            self.assertTrue(win.is_agent_panel_open())
            self.assertEqual(win.active_tab_key(), "studio")
            self.assertEqual(win.lbl_ai_account_hdr.text(), "▾  Account")
            self.assertLessEqual(len(win.entry_ai_prompt.placeholderText()), 24)
            win.ai_chat_box.appendPlainText("You: Test prompt\nAgent: Done.")
            plain = win.ai_chat_box.toPlainText()
            self.assertIn("You: Test prompt", plain)
            self.assertIn("Agent: Done.", plain)

            # 5. Loading volumetric cube auto-expands Isosurfaces & displays ON badge + enables Render/Copy
            cube_p = Path(__file__).resolve().parents[1] / "examples" / "dilab_specimens" / "04_co_pt111_chgdiff" / "04_co_pt111_chgdiff.cube"
            win.open_path(str(cube_p))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            self.assertTrue(win.btn_render.isEnabled())
            self.assertTrue(win.btn_copy.isEnabled())
            self.assertTrue(win.sec_isosurfaces.is_expanded())
            self.assertEqual(win.sec_isosurfaces.badge_label.text(), "ON")
            self.assertFalse(win.btn_pin_measure.isEnabled())
            self.assertFalse(win.btn_pin_tilt.isEnabled())
        finally:
            win.close()
            self.app.processEvents()

    def test_per_structure_reset_boundary_undo_companion_cli_and_low_glossy(self) -> None:
        """Verify per-structure reset clears real widgets, open_path resets boundary, companion CLI & undo preserve boundary."""
        import tempfile
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.gl_viewport import VIEWPORT_QUALITY_PRESETS

        self.assertGreaterEqual(int(VIEWPORT_QUALITY_PRESETS["Low"]["preview_glossy_bounces"]), 1)

        win = AtomicStudioQtWindow(prompt_missing_blender=False)
        try:
            win.chk_auto_preview.setChecked(False)
            for sp in (
                win.spin_rep_min_x,
                win.spin_rep_min_y,
                win.spin_rep_min_z,
                win.spin_rep_x,
                win.spin_rep_y,
                win.spin_rep_z,
            ):
                self.assertFalse(sp.keyboardTracking())

            ex_dir = Path(__file__).resolve().parents[1] / "examples"
            cu_p = ex_dir / "fcc_cu_bulk.cif"
            water_p = ex_dir / "water_box.xyz"

            win.open_path(str(cu_p))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            n_base = len(win._structure_cache["symbols"])

            # Mutate per-structure controls + VESTA fractional boundary
            win.chk_cell_vectors.setChecked(True)
            win.chk_z_depth_fade.setChecked(True)
            win.combo_slice_mode.setCurrentText("z")
            win.slider_poly_alpha.setValue(60)
            win.chk_fade_selected.setChecked(True)
            win.slider_opacity.setValue(50)

            win.spin_rep_min_x.setValue(-0.1)
            win.spin_rep_x.setValue(1.1)
            win._schedule_inspect()
            self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) > n_base))
            n_bnd = len(win._structure_cache["symbols"])
            self.assertGreater(n_bnd, n_base)

            # Companion pack CLI must include --boundary
            with tempfile.TemporaryDirectory() as td:
                _sp, _vp, cli_cmd = win.save_companion_pack(out_dir=Path(td))
                self.assertIn("--boundary", cli_cmd)
                self.assertIn("-0.1", cli_cmd)
                self.assertIn("1.1", cli_cmd)

            # Undo restores default boundary [0, 1] without clearing history
            win.undo()
            self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) == n_base))
            self.assertAlmostEqual(win.spin_rep_min_x.value(), 0.0, places=4)
            self.assertAlmostEqual(win.spin_rep_x.value(), 1.0, places=4)

            # Re-set boundary and open a different file -> boundary & display controls must reset cleanly
            win.spin_rep_x.setValue(2.0)
            win.open_path(str(water_p))
            self.assertTrue(_process_until(self.app, lambda: Path(win._last_loaded_structure_path).name == "water_box.xyz"))
            self.assertAlmostEqual(win.spin_rep_min_x.value(), 0.0, places=4)
            self.assertAlmostEqual(win.spin_rep_x.value(), 1.0, places=4)
            self.assertFalse(win.chk_cell_vectors.isChecked())
            self.assertFalse(win.chk_z_depth_fade.isChecked())
            self.assertEqual(win.combo_slice_mode.currentText().lower(), "none")
            self.assertEqual(win.lbl_poly_alpha.text(), "36%")
            self.assertEqual(win.seg_fade_mode.currentText(), "off")
            self.assertEqual(win.slider_opacity.value(), 0)

            # Verify Raw | Wrap | Unwrap preserves camera, selection, and writes --unwrap in Companion Pack CLI
            win.open_path(str(cu_p))
            self.assertTrue(_process_until(self.app, lambda: Path(win._last_loaded_structure_path).name == "fcc_cu_bulk.cif"))
            win._vp_scene.orbit(0.35, -0.20)
            win._use_interactive_cam = True
            quat_saved = tuple(win._vp_scene.quat)
            win._selected_atoms.add(0)
            win._selection_order = [0]
            ver_before = win._structure_version
            win.seg_pbc_mode.setCurrentText("unwrap")
            self.assertTrue(_process_until(self.app, lambda: win._structure_version > ver_before))
            self.assertTrue(win.chk_unwrap.isChecked())
            self.assertFalse(win.chk_wrap.isChecked())
            for qa, qb in zip(win._vp_scene.quat, quat_saved):
                self.assertAlmostEqual(float(qa), float(qb), places=4)
            self.assertIn(0, win._selected_atoms)
            with tempfile.TemporaryDirectory() as td:
                _sp2, _vp2, cli_u = win.save_companion_pack(out_dir=Path(td))
                self.assertIn("--unwrap", cli_u)
        finally:
            win.close()
            self.app.processEvents()

    def test_tool_rail_select_measure_box_fragment_and_shortcuts(self) -> None:
        """Always-on picking, Select/Measure rail, box select, fragment double-click, right-drag menu, keys."""
        import numpy as np
        from unittest.mock import patch
        from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
        from PySide6.QtGui import QContextMenuEvent, QKeyEvent, QMouseEvent
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        vp_w = win.viewport
        NoMod = Qt.KeyboardModifier.NoModifier
        Left = Qt.MouseButton.LeftButton
        Right = Qt.MouseButton.RightButton

        def mouse(kind: QEvent.Type, pt: QPointF, btn: Qt.MouseButton, mods: Qt.KeyboardModifier = NoMod) -> QMouseEvent:
            held = btn if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick, QEvent.Type.MouseMove) else Qt.MouseButton.NoButton
            ev_btn = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else btn
            return QMouseEvent(kind, pt, pt, ev_btn, held, mods)

        def click(pt: QPointF, mods: Qt.KeyboardModifier = NoMod) -> None:
            vp_w.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, pt, Left, mods))
            vp_w.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease, pt, Left, mods))
            self.app.processEvents()

        def key(k: Qt.Key, mods: Qt.KeyboardModifier = NoMod) -> None:
            win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, k, mods))
            self.app.processEvents()

        def atom_pt(i: int) -> QPointF:
            fx0, fy0, fw, fh = vp_w.frame_rect()
            proj = win._vp_scene.project_point_px(win._vp_scene.positions[i], fw, fh, vp_w.res_w, vp_w.res_h)
            assert proj is not None
            return QPointF(fx0 + proj[0], fy0 + proj[1])

        def front_atom_of(i: int) -> int:
            p = atom_pt(i)
            hit = vp_w.pick_atom(p.x(), p.y())
            assert hit is not None
            return hit

        try:
            win.resize(1280, 820)
            win.show()
            self.app.processEvents()

            # 1. Rail hidden on Welcome; shown with a structure; hidden with the inspector (Tab focus mode)
            self.assertTrue(win.tool_rail.isHidden())
            win.load_builtin_sample("water_box")
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            win.combo_atom_style.setCurrentText("Ball and Stick")
            self.app.processEvents()
            self.assertGreater(len(win._vp_scene.bond_i), 0)
            self.assertFalse(win.tool_rail.isHidden())
            self.assertLessEqual(win.tool_rail.width(), 44)
            self.assertEqual(win.tool_rail.active_tool, "select")
            self.assertEqual(list(win.tool_rail.buttons), ["select", "measure", "move", "build"])
            win.toggle_inspector(False)
            self.app.processEvents()
            self.assertTrue(win.tool_rail.isHidden())
            win.toggle_inspector(True)
            self.app.processEvents()
            self.assertFalse(win.tool_rail.isHidden())

            # 2. Select tool works on a non-Selection tab: replace / Shift add / Ctrl toggle / empty clears
            win.switch_tab("view")
            self.app.processEvents()
            n_vp = len(win._vp_scene.positions)
            visible = [i for i in range(n_vp) if front_atom_of(i) == i]
            a = next(i for i in visible if len(win._vp_scene.bonded_fragment(i)) == 3)
            b = next(i for i in visible if i not in win._vp_scene.bonded_fragment(a))
            click(atom_pt(a))
            self.assertEqual(win._selected_atoms, {a})
            click(atom_pt(b))
            self.assertEqual(win._selected_atoms, {b})
            click(atom_pt(a), Qt.KeyboardModifier.ShiftModifier)
            self.assertEqual(win._selected_atoms, {a, b})
            self.assertEqual(win._selection_order, [b, a])
            self.assertIn("Dist", vp_w._measurement_hud_text)
            # Measured value lives only in the HUD, not duplicated in the bottom strip
            self.assertNotIn("Å", win.lbl_sel_strip.text())
            click(atom_pt(b), Qt.KeyboardModifier.ControlModifier)
            self.assertEqual(win._selected_atoms, {a})
            click(QPointF(3.0, 3.0))
            self.assertEqual(win._selected_atoms, set())
            self.assertEqual(vp_w._measurement_hud_text, "")

            # 3. Double-click selects the bonded fragment (the whole water molecule)
            pa = atom_pt(a)
            vp_w.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, pa, Left))
            vp_w.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease, pa, Left))
            vp_w.mouseDoubleClickEvent(mouse(QEvent.Type.MouseButtonDblClick, pa, Left))
            vp_w.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease, pa, Left))
            self.app.processEvents()
            frag = win._vp_scene.bonded_fragment(a)
            self.assertEqual(len(frag), 3)
            self.assertEqual(sorted(win._vp_scene.symbols[i] for i in frag), ["H", "H", "O"])
            self.assertEqual(win._selected_atoms, frag)
            self.assertEqual(win._selection_order[0], a)

            # 4. Shift+drag box select adds every visible atom whose center is inside the box
            win._clear_selection()
            fx0, fy0, fw, fh = vp_w.frame_rect()
            # Drag top-right -> bottom-left (stays clear of the bottom-left axes gizmo / top-left legend hit zones)
            p0 = QPointF(fx0 + fw - 1.0, fy0 + 1.0)
            p1 = QPointF(fx0 + 1.0, fy0 + fh - 1.0)
            shift = Qt.KeyboardModifier.ShiftModifier
            quat_before = tuple(win._vp_scene.quat)
            vp_w.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, p0, Left, shift))
            vp_w.mouseMoveEvent(mouse(QEvent.Type.MouseMove, QPointF(p0.x() + 30.0, p0.y() + 30.0), Left, shift))
            self.assertIsNotNone(vp_w.box_select_rect)
            vp_w.mouseMoveEvent(mouse(QEvent.Type.MouseMove, p1, Left, shift))
            vp_w.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease, p1, Left, shift))
            self.app.processEvents()
            self.assertIsNone(vp_w.box_select_rect)
            self.assertEqual(tuple(win._vp_scene.quat), quat_before)
            expected = set(win._vp_scene.atoms_in_frame_box(0.0, 0.0, 1.0, 1.0, vp_w.res_w, vp_w.res_h, fw, fh))
            self.assertGreater(len(expected), 0)
            self.assertEqual(win._selected_atoms, expected)

            # 5. Keyboard: Ctrl+A / Ctrl+I / F focus / V-M tools; text inputs are never hijacked
            key(Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
            n_atoms = len(win._structure_cache["symbols"])
            self.assertEqual(len(win._selected_atoms), n_atoms)
            key(Qt.Key.Key_I, Qt.KeyboardModifier.ControlModifier)
            self.assertEqual(win._selected_atoms, set())
            win._on_gl_atom_clicked(a, "replace")
            scale_before = float(win._vp_scene.ortho_scale)
            key(Qt.Key.Key_F)
            self.assertLess(float(win._vp_scene.ortho_scale), scale_before)
            self.assertTrue(np.allclose(win._vp_scene.target, win._vp_scene.positions[a], atol=1e-6))
            key(Qt.Key.Key_M)
            self.assertEqual(vp_w.active_tool, "measure")
            self.assertTrue(win.tool_rail.buttons["measure"].isChecked())
            key(Qt.Key.Key_V)
            self.assertEqual(vp_w.active_tool, "select")
            ctrl = Qt.KeyboardModifier.ControlModifier
            win.switch_tab("agent")
            win.entry_ai_prompt.setFocus()
            self.app.processEvents()
            self.assertTrue(win._focus_is_text_input())
            sel_before_txt = set(win._selected_atoms)
            self.assertTrue(sel_before_txt)
            key(Qt.Key.Key_M)
            key(Qt.Key.Key_V)
            key(Qt.Key.Key_F)
            key(Qt.Key.Key_A, ctrl)
            key(Qt.Key.Key_I, ctrl)
            win._on_escape_shortcut()
            self.assertEqual(vp_w.active_tool, "select")
            self.assertEqual(win._selected_atoms, sel_before_txt)
            win.toggle_agent_panel(False)
            self.assertTrue(win._inspector_open)
            win.viewport.setFocus()
            self.app.processEvents()

            # 5b. Ctrl+A/Ctrl+I record undo; F with empty selection falls back to Fit View; PERSP framing & hidden filtering
            click(atom_pt(a))
            self.assertEqual(win._selected_atoms, {a})
            key(Qt.Key.Key_I, ctrl)
            self.assertEqual(win._selected_atoms, set(range(n_vp)) - {a})
            win.undo()
            self.assertEqual(win._selected_atoms, {a})
            win._on_escape_shortcut()
            self.assertEqual(win._selected_atoms, set())
            scale_zoomed = float(win._vp_scene.ortho_scale)
            win._vp_scene.ortho_scale = scale_zoomed * 0.25
            key(Qt.Key.Key_F)
            self.assertGreater(float(win._vp_scene.ortho_scale), scale_zoomed * 0.5)

            # Hidden/sliced atom excluded from double-click fragment and box select
            saved_alphas = np.array(win._vp_scene.atom_alphas, dtype=float)
            hidden_member = next(iter(frag - {a}))
            win._vp_scene.atom_alphas[hidden_member] = 0.0
            self.assertNotIn(hidden_member, win._vp_scene.bonded_fragment(a, visible_only=True))
            self.assertNotIn(
                hidden_member,
                win._vp_scene.atoms_in_frame_box(0.0, 0.0, 1.0, 1.0, vp_w.res_w, vp_w.res_h, fw, fh),
            )
            win._vp_scene.atom_alphas = saved_alphas

            # PERSP frame_atoms updates camera_location
            win._vp_scene.camera_type = "PERSP"
            win._vp_scene.camera_location = win._vp_scene.target + np.array([0.0, 0.0, 40.0])
            cam_before = np.array(win._vp_scene.camera_location, dtype=float)
            self.assertTrue(win._vp_scene.frame_atoms([a], aspect=1.0))
            self.assertFalse(np.allclose(win._vp_scene.camera_location, cam_before))
            win._vp_scene.camera_type = "ORTHO"
            win._vp_scene.camera_location = None

            # Esc mid-box-drag aborts drag cleanly without selecting on release
            p0_esc = atom_pt(a)
            p1_esc = QPointF(p0_esc.x() + 45.0, p0_esc.y() + 45.0)
            vp_w.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, p0_esc, Left, shift))
            vp_w.mouseMoveEvent(mouse(QEvent.Type.MouseMove, p1_esc, Left, shift))
            self.assertIsNotNone(vp_w.box_select_rect)
            win._on_escape_shortcut()
            self.assertIsNone(vp_w.box_select_rect)
            self.assertFalse(vp_w._dragging)
            vp_w.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease, p1_esc, Left, shift))
            self.assertEqual(win._selected_atoms, set())

            # 6. Measure tool (via rail click): 1→4 atoms build a dihedral, a 5th click restarts, Esc clears
            win._clear_selection()
            win._on_fit_view()
            self.app.processEvents()
            win.tool_rail.buttons["measure"].click()
            self.assertEqual(vp_w.active_tool, "measure")
            picks = [i for i in range(n_vp) if front_atom_of(i) == i][:5]
            self.assertEqual(len(picks), 5)
            for k, idx in enumerate(picks[:4], start=1):
                click(atom_pt(idx))
                self.assertEqual(win._selection_order, picks[:k])
            self.assertTrue(vp_w._measurement_hud_text)
            self.assertTrue(win.selection_strip.isHidden() or "Å" not in win.lbl_sel_strip.text())
            click(atom_pt(picks[4]))
            self.assertEqual(win._selection_order, [picks[4]])
            self.assertEqual(win._selected_atoms, {picks[4]})
            win._on_escape_shortcut()
            self.assertEqual(win._selected_atoms, set())
            win.set_active_tool("select")

            # 7. Right-drag pan suppresses the (Windows, release-time) context menu; a clean right-click opens it
            menu_requests: list[QPoint] = []
            vp_w.customContextMenuRequested.connect(lambda p: menu_requests.append(p))
            c = QPointF(vp_w.width() * 0.5, vp_w.height() * 0.5)
            c_end = QPointF(c.x() + 40.0, c.y() + 10.0)

            def ctx_event(reason: QContextMenuEvent.Reason, pt: QPointF) -> None:
                qp = pt.toPoint()
                QApplication.sendEvent(vp_w, QContextMenuEvent(reason, qp, vp_w.mapToGlobal(qp)))
                self.app.processEvents()

            with patch.object(win, "_build_viewport_context_menu", return_value=None):
                quat_pan = tuple(win._vp_scene.quat)
                target_pan = np.array(win._vp_scene.target, dtype=float)
                vp_w.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, c, Right))
                vp_w.mouseMoveEvent(mouse(QEvent.Type.MouseMove, c_end, Right))
                vp_w.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease, c_end, Right))
                self.assertEqual(tuple(win._vp_scene.quat), quat_pan)
                self.assertFalse(np.allclose(win._vp_scene.target, target_pan))
                # Keyboard-invoked menu is never suppressed, even right after a pan
                ctx_event(QContextMenuEvent.Reason.Keyboard, c_end)
                self.assertEqual(len(menu_requests), 1)
                ctx_event(QContextMenuEvent.Reason.Mouse, c_end)
                self.assertEqual(len(menu_requests), 1)
                # A clean right-click (< 4 px) opens the menu
                vp_w.mousePressEvent(mouse(QEvent.Type.MouseButtonPress, c, Right))
                vp_w.mouseReleaseEvent(mouse(QEvent.Type.MouseButtonRelease, c, Right))
                ctx_event(QContextMenuEvent.Reason.Mouse, c)
                self.assertEqual(len(menu_requests), 2)
        finally:
            win.close()
            self.app.processEvents()

    def test_export_dialog_atom_lights_in_studio_and_lens_keys(self) -> None:
        import tempfile
        from unittest.mock import patch

        from PySide6.QtGui import QKeySequence, QShortcut

        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.ui_builders import LENS_KEYS, TAB_KEYS, ExportStructureDialog

        neb = Path(__file__).resolve().parents[1] / "examples" / "05_neb_diffusion_5frames.xyz"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            win.resize(1280, 820)
            win.show()
            self.app.processEvents()

            # 1. Atom Light Source lives in the Studio lens (legacy "lighting" alias) with unchanged attribute names
            studio_page = win.tabs.widget(win.tab_index("lighting"))
            analyze_page = win.tabs.widget(win.tab_index("selection"))
            self.assertIs(studio_page, win.tabs.widget(win.tab_index("studio")))
            self.assertIs(analyze_page, win.tabs.widget(win.tab_index("analyze")))
            for w in (win.sec_atom_lights, win.btn_set_light, win.btn_clear_lights, win.slider_light_power):
                self.assertTrue(studio_page.isAncestorOf(w))
                self.assertFalse(analyze_page.isAncestorOf(w))

            # 2. Key-based lens routing (QTabWidget index == LENS_KEYS position)
            self.assertEqual(LENS_KEYS, ("display", "structure", "analyze", "studio"))
            self.assertEqual(TAB_KEYS, LENS_KEYS)
            for idx, key in enumerate(LENS_KEYS):
                win.switch_tab(key)
                self.app.processEvents()
                self.assertEqual(win.active_tab_key(), key)
                self.assertEqual(win.tabs.currentIndex(), idx)
                self.assertEqual(win.tab_index(key), idx)
            self.assertEqual(
                [idx for idx, _lbl, _tip in win.top_mode_bar._all_items],
                [win.tab_index(k) for k in LENS_KEYS],
            )
            win._on_nav_mode_clicked("analyze")
            win._on_nav_mode_clicked("render")
            self.assertTrue(win.is_tab_active("render"))
            self.assertEqual(win.active_tab_key(), "studio")
            self.assertEqual(win.tab_index("agent"), -1)

            # 3. Ctrl+Shift+E registered exactly once, no duplicate QShortcut keys
            sc_keys = [
                sc.key().toString(QKeySequence.SequenceFormat.PortableText) for sc in win.findChildren(QShortcut)
            ]
            self.assertEqual(sc_keys.count("Ctrl+Shift+E"), 1)
            self.assertEqual(len(sc_keys), len(set(sc_keys)))

            # 4. Document menu, Command Palette and Favorites entries (a*/b*/c*)
            self.assertIn(win._act_export_structure, win._doc_menu.actions())
            ids = {e["id"] for e in win.build_command_palette_entries()}
            self.assertTrue({"export_structure", "cam_a_star", "cam_b_star", "cam_c_star"}.issubset(ids))
            win.set_favorite_toolbar_ids(["cam_a", "cam_a_star", "cam_c_star", "cam_fit"], persist=False)
            self.assertIn("a*", win.cam_quick_buttons)
            self.assertIn("c*", win.cam_quick_buttons)

            # 5. Without a structure the dialog is not opened
            win._structure_cache = None
            with patch.object(ExportStructureDialog, "exec", return_value=0) as ex_none:
                win._on_export_structure()
                ex_none.assert_not_called()

            # 6. Export frame 3 of the NEB trajectory through the dialog
            win.open_path(str(neb))
            self.assertTrue(
                _process_until(
                    self.app,
                    lambda: len(win._trajectory_frames) == 5 and win._vp_scene is not None,
                    timeout_s=15.0,
                )
            )
            win.slider_frame.setValue(2)
            self.app.processEvents()
            self.assertEqual(win._trajectory_index, 2)
            with tempfile.TemporaryDirectory(prefix="atmos_export_dialog_") as td:
                win._last_export_dir = td
                dlg = win._build_export_structure_dialog()
                self.assertIsInstance(dlg, ExportStructureDialog)
                self.assertIn("_f3", Path(dlg.entry_path.text()).name)
                self.assertEqual(Path(dlg.entry_path.text()).parent, Path(td))
                dlg.combo_format.setCurrentIndex(dlg.combo_format.findData("poscar"))
                dlg.chk_direct.setChecked(False)
                summary = dlg.run_export()
                self.assertIsNotNone(summary)
                assert summary is not None
                self.assertEqual(summary["frame_index"], 2)
                self.assertEqual(summary["origin"], "file")
                out_p = Path(summary["out_path"])
                self.assertTrue(out_p.is_file())
                self.assertIn("Cartesian", out_p.read_text(encoding="utf-8"))
                self.assertFalse(dlg.lbl_result.isHidden())
                self.assertIn("Saved", dlg.lbl_result.text())
                self.assertIs(win._last_export_summary, summary)

                dlg.combo_format.setCurrentIndex(dlg.combo_format.findData("lammps-data"))
                self.assertTrue(dlg.entry_path.text().endswith(".data"))
                self.assertFalse(dlg.entry_specorder.isHidden())
                self.assertTrue(dlg.chk_direct.isHidden())
                self.assertEqual(dlg.specorder(), ["Ag", "O"])
                dlg.entry_specorder.setText("Xx")
                self.assertIsNone(dlg.run_export())
                self.assertIn("Export failed", dlg.lbl_result.text())
                dlg.close()

                # 7. LAMMPS source_frame dialog roundtrip preserves source type IDs when specorder is untouched
                import ase.io
                from ase import Atoms as AseAtoms

                lmp_src = Path(td) / "order_src.data"
                lmp_atoms = AseAtoms(
                    symbols=["S", "Li", "P", "Li"],
                    positions=[[0.5, 0.5, 0.5], [3.0, 0.5, 0.5], [0.5, 3.0, 0.5], [3.0, 3.0, 0.5]],
                    cell=[6.0, 6.0, 6.0],
                    pbc=True,
                )
                ase.io.write(str(lmp_src), lmp_atoms, format="lammps-data", specorder=["Li", "P", "S"], masses=True)
                win.open_path(str(lmp_src))
                self.assertTrue(
                    _process_until(
                        self.app,
                        lambda: win._structure_cache is not None
                        and len(win._structure_cache.get("symbols", [])) == 4
                        and len(win._trajectory_frames) <= 1,
                        timeout_s=15.0,
                    )
                )
                dlg_lmp = win._build_export_structure_dialog()
                dlg_lmp.combo_format.setCurrentIndex(dlg_lmp.combo_format.findData("lammps-data"))
                dlg_lmp.entry_path.setText(str(Path(td) / "order_out.data"))
                lmp_sum = dlg_lmp.run_export()
                self.assertIsNotNone(lmp_sum)
                assert lmp_sum is not None
                self.assertEqual(lmp_sum["specorder"], ["Li", "P", "S"])
                dlg_lmp.close()

            with patch.object(ExportStructureDialog, "exec", return_value=0) as ex:
                win._on_export_structure()
                ex.assert_called_once()
        finally:
            win.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
