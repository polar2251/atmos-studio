"""Section S3 black-box acceptance & regression tests: rendering parity, WBOIT, Cycles GN, and IPC."""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos_studio.cli import find_blender_executable
from atmos_studio.core.color_by import compute_property_colors
from atmos_studio.core.preview_worker import BlenderPreviewWorker
from atmos_studio.finishes import (
    finish_params,
    finish_shader_mode,
    render_finish_preview,
    shade_finish_numpy,
    shader_mode_id,
)
from atmos_studio.viewport3d import (
    ViewportScene,
    preset_to_quat,
    quat_to_axes,
    render_colorbar_overlay,
    render_legend_overlay,
    render_scale_bar_overlay,
)

try:
    from PIL import Image

    HAS_PIL = True
except Exception:
    HAS_PIL = False

try:
    from atmos_studio.qt_gui import HAS_PYSIDE6
except ImportError:
    HAS_PYSIDE6 = False


def _find_blender_or_none() -> Path | None:
    try:
        return find_blender_executable()
    except FileNotFoundError:
        return None


def _srgb_channel_lum(c_u8: float) -> float:
    c = float(c_u8) / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    r, g, b = (_srgb_channel_lum(rgb[0]), _srgb_channel_lum(rgb[1]), _srgb_channel_lum(rgb[2]))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _wcag_contrast(rgb_a: tuple[float, float, float], rgb_b: tuple[float, float, float]) -> float:
    la = _relative_luminance(rgb_a)
    lb = _relative_luminance(rgb_b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _alpha_composite_over(fg_rgba: np.ndarray, bg_rgb: tuple[int, int, int]) -> np.ndarray:
    alpha = fg_rgba[..., 3:4].astype(np.float64) / 255.0
    fg = fg_rgba[..., :3].astype(np.float64)
    bg = np.asarray(bg_rgb, dtype=np.float64).reshape((1, 1, 3))
    return fg * alpha + bg * (1.0 - alpha)


def _matrix_project_px(
    sc: ViewportScene,
    pt3: np.ndarray,
    fw: float,
    fh: float,
    res_w: int,
    res_h: int,
) -> tuple[float, float]:
    """Reference 3D camera projection matrix math independent of ``ViewportScene.project_point_px``."""
    right, up, back = quat_to_axes(sc.quat)
    pt = np.asarray(pt3, dtype=np.float64)
    if sc.camera_type == "PERSP":
        cam_pos, focal_px = sc.get_persp_camera_params(fw, fh, res_w, res_h)
        # Camera view matrix: x=+right, y=+up, z=-back (forward)
        view_mat = np.eye(4, dtype=np.float64)
        view_mat[0, :3] = right
        view_mat[1, :3] = up
        view_mat[2, :3] = -back
        view_mat[:3, 3] = -view_mat[:3, :3] @ cam_pos
        p_cam = view_mat @ np.array([pt[0], pt[1], pt[2], 1.0], dtype=np.float64)
        z_eye = p_cam[2]
        return float(fw * 0.5 + (p_cam[0] / z_eye) * focal_px), float(fh * 0.5 - (p_cam[1] / z_eye) * focal_px)

    is_vert = sc._is_vertical_sensor_fit(float(max(1, res_w)), float(max(1, res_h)))
    ppa = (float(fh) if is_vert else float(fw)) / max(1e-3, sc.ortho_scale)
    rel = pt - sc.target
    return float(fw * 0.5 + np.dot(rel, right) * ppa), float(fh * 0.5 - np.dot(rel, up) * ppa)


def _process_until(app, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


class TestS3ProjectionAndOverlays(unittest.TestCase):
    def test_persp_and_vertical_sensor_fit_projection_accuracy_under_1px(self) -> None:
        structure = {
            "symbols": ["Pt", "C", "O", "H"],
            "positions": [
                [-2.4, -1.3, -1.1],
                [1.8, 0.7, 0.5],
                [2.6, 1.4, 1.9],
                [-0.5, 2.1, -2.0],
            ],
            "cell": [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        configs = [
            ("PERSP", "VERTICAL", (400, 240), None),
            ("PERSP", "VERTICAL", (240, 400), [0.0, 0.0, 14.0]),
            ("PERSP", "HORIZONTAL", (240, 400), [1.0, -0.5, 12.0]),
            ("PERSP", "AUTO", (320, 320), None),
            ("ORTHO", "VERTICAL", (400, 240), None),
            ("ORTHO", "HORIZONTAL", (240, 400), None),
        ]
        for cam_type, sfit, (rw, rh), cam_loc in configs:
            sc = ViewportScene.from_neutral_dict(
                structure,
                style={
                    "schema_version": "1.0",
                    "camera": {"type": cam_type, "sensor_fit": sfit, "lens": 35.0},
                },
            )
            sc.fit_camera(quat=preset_to_quat("iso"), aspect=rw / float(rh))
            if cam_loc is not None:
                sc.camera_location = np.asarray(cam_loc, dtype=np.float64)
            fw, fh = float(rw), float(rh)
            for idx, pos in enumerate(sc.positions):
                proj = sc.project_point_px(pos, fw, fh, rw, rh)
                self.assertIsNotNone(proj, f"Point {idx} failed to project for {(cam_type, sfit, rw, rh)}")
                assert proj is not None
                ref_x, ref_y = _matrix_project_px(sc, pos, fw, fh, rw, rh)
                err = math.hypot(proj[0] - ref_x, proj[1] - ref_y)
                self.assertLess(err, 1.0, f"Projection error {err:.4f}px >= 1.0px for {(cam_type, sfit, rw, rh)}")

    @unittest.skipUnless(HAS_PIL, "Pillow is required")
    def test_scalebar_length_vertical_sensor_fit_and_persp_parity(self) -> None:
        structure = {
            "symbols": ["Pt", "C", "O"],
            "positions": [[-3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        # Landscape 400x240 with sensor_fit="VERTICAL": physical scale follows fh (240), not fw (400)
        sc = ViewportScene.from_neutral_dict(
            structure,
            style={"schema_version": "1.0", "camera": {"type": "ORTHO", "sensor_fit": "VERTICAL"}},
        )
        sc.ortho_scale = 12.0
        expected_ppa = sc.ortho_px_per_a(400.0, 240.0, 400, 240)
        self.assertAlmostEqual(expected_ppa, 20.0, places=4)

        img = Image.new("RGBA", (400, 240), (255, 255, 255, 255))
        bar_a = render_scale_bar_overlay(
            img,
            sc.ortho_scale,
            400,
            240,
            dark_backdrop=False,
            sensor_fit="VERTICAL",
        )
        # Measure actual horizontal tick-to-tick bar segment in pixels
        arr = np.asarray(img)
        # Dark ink pixels near bottom-right scalebar row (exclude border)
        ink_mask = (arr[210:236, 200:390, 0] < 60) & (arr[210:236, 200:390, 1] < 60)
        row_counts = ink_mask.sum(axis=1)
        bar_row_local = int(np.argmax(row_counts))
        cols = np.where(ink_mask[bar_row_local])[0]
        measured_px = float(cols[-1] - cols[0]) if len(cols) >= 2 else 0.0
        expected_px = float(bar_a) * expected_ppa
        self.assertLess(abs(measured_px - expected_px), 1.5, f"Measured bar {measured_px}px vs expected {expected_px}px")

        # PERSP scalebar parity at target depth via project_point_px
        sc_p = ViewportScene.from_neutral_dict(
            structure,
            style={"schema_version": "1.0", "camera": {"type": "PERSP", "sensor_fit": "VERTICAL", "lens": 35.0}},
        )
        sc_p.fit_camera(quat=preset_to_quat("iso"), aspect=400.0 / 240.0)
        right, _, _ = quat_to_axes(sc_p.quat)
        p0 = sc_p.project_point_px(sc_p.target, 400.0, 240.0, 400, 240)
        p1 = sc_p.project_point_px(sc_p.target + right * 2.0, 400.0, 240.0, 400, 240)
        assert p0 is not None and p1 is not None
        proj_2a_px = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        self.assertLess(abs(proj_2a_px - 2.0 * sc_p.ortho_px_per_a(400.0, 240.0, 400, 240)), 1.0)

    @unittest.skipUnless(HAS_PIL, "Pillow is required")
    def test_transparent_and_white_bg_wcag_contrast_and_qt_export_parity(self) -> None:
        structure = {
            "symbols": ["Pt", "C", "O"],
            "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.2, 0.0, 0.0]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        sc = ViewportScene.from_neutral_dict(structure, style={"schema_version": "1.0"})
        sc.show_legend = True
        sc.show_scale_bar = True
        sc.show_axes = True
        sc.colormap_info = ("viridis", 0.0, 3.2, "Z (Å)")

        # 1. Pillow overlays on transparent & white backdrops achieve >= 4.5:1 WCAG contrast
        for bg_fill in ((0, 0, 0, 0), (255, 255, 255, 255)):
            img = Image.new("RGBA", (420, 360), bg_fill)
            render_scale_bar_overlay(img, sc.ortho_scale, 420, 360, dark_backdrop=False)
            render_legend_overlay(img, sc, 420, 360, dark_backdrop=False)
            render_colorbar_overlay(img, "viridis", 0.0, 3.2, title="Z (Å)", dark_backdrop=False)
            arr = np.asarray(img)
            for composite_bg in ((255, 255, 255), (226, 232, 240)):
                comp = _alpha_composite_over(arr, composite_bg)
                # Inspect darkest foreground ink pixels inside scalebar card region (bottom-right)
                sb_patch = comp[295:355, 250:415]
                dark_ink = sb_patch[(sb_patch[:, :, 0] < 80) & (sb_patch[:, :, 1] < 80) & (sb_patch[:, :, 2] < 80)]
                self.assertGreater(len(dark_ink), 10, "Expected dark ink pixels in transparent/white scalebar")
                ink_rgb = tuple(float(x) for x in np.median(dark_ink, axis=0))
                ratio = _wcag_contrast(ink_rgb, composite_bg)
                self.assertGreaterEqual(ratio, 4.5, f"Scalebar contrast {ratio:.2f}:1 < 4.5:1 on {composite_bg}")

        # 2. Qt _ViewportOverlay.paint_onto(..., for_export=True) HUD parity on transparent & white
        if HAS_PYSIDE6:
            from PySide6.QtGui import QImage, QPainter
            from PySide6.QtWidgets import QApplication
            from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport

            app = QApplication.instance() or QApplication([])
            vp = AtomicGLViewport()
            vp.resize(480, 360)
            try:
                vp.set_scene(sc, res_w=480, res_h=360, dark_backdrop=False, backdrop_mode="transparent")
                vp.show_render_frame = True
                vp.edit_frame_visible = True
                out_trans = QImage(480, 360, QImage.Format.Format_RGBA8888)
                out_trans.fill(0)
                p = QPainter(out_trans)
                vp._overlay.paint_onto(p, 480, 360, include_active_pixmap=False, for_export=True)
                p.end()

                bits = bytes(out_trans.constBits())
                arr_qt = np.frombuffer(bits, dtype=np.uint8).reshape((360, 480, 4)).copy()
                # Scalebar & legend regions must be drawn in transparent mode with dark ink >= 4.5:1 contrast
                sb_qt = arr_qt[290:355, 280:470]
                self.assertGreater(int((sb_qt[:, :, 3] > 180).sum()), 30, "Scalebar HUD missing in for_export=True")
                comp_qt = _alpha_composite_over(sb_qt, (255, 255, 255))
                dark_qt = comp_qt[(comp_qt[:, :, 0] < 80) & (comp_qt[:, :, 1] < 80) & (comp_qt[:, :, 2] < 80)]
                self.assertGreater(len(dark_qt), 10, "Expected dark ink in Qt transparent-BG HUD")
                self.assertGreaterEqual(_wcag_contrast(tuple(np.median(dark_qt, axis=0)), (255, 255, 255)), 4.5)

                # for_export=True must NOT draw 1px edit border around edge
                self.assertEqual(int(arr_qt[0, 240, 3]), 0)

                # Verify label projection accuracy (< 1.0 px error vs project_point_px)
                sc.show_labels = True
                sc.camera_type = "PERSP"
                sc.fit_camera(quat=preset_to_quat("iso"), aspect=480.0 / 360.0)
                rect = vp.frame_rect()
                self.assertIsNotNone(rect)
                assert rect is not None
                fx0, fy0, fw, fh = rect
                p_exp = sc.project_point_px(sc.positions[1], fw, fh, vp.res_w, vp.res_h)
                p_mat = _matrix_project_px(sc, sc.positions[1], fw, fh, vp.res_w, vp.res_h)
                assert p_exp is not None
                self.assertLess(math.hypot((fx0 + p_exp[0]) - (fx0 + p_mat[0]), (fy0 + p_exp[1]) - (fy0 + p_mat[1])), 1.0)
            finally:
                vp.close()
                vp.deleteLater()
                app.processEvents()


class TestS3PreviewWorkerAndCyclesDaemon(unittest.TestCase):
    def test_preview_worker_render_final_discards_stale_seq_packets(self) -> None:
        class _FakeProc:
            def __init__(self, lines: list[str]) -> None:
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("".join(lines))
                self.stderr = io.StringIO()

            def poll(self):
                return None

            def kill(self) -> None:
                return None

            def wait(self, timeout: float | None = None) -> int:
                return 0

        worker = BlenderPreviewWorker(on_done=lambda *_a: None, on_error=lambda *_a: None)
        proc1 = _FakeProc([
            "PREVIEW_DONE 1 /tmp/stale1.png\n",
            "PREVIEW_ERR 2 stale error\n",
            "PREVIEW_DONE 5 /tmp/final_5.png\n",
        ])
        worker._ensure_proc = lambda _exe: proc1  # type: ignore[method-assign]
        worker._close_proc = lambda: None  # type: ignore[method-assign]
        rc = worker.render_final({"seq": 5, "blender_exe": "blender", "out": "/tmp/final_5.png"})
        self.assertEqual(rc, 0)

        # Matching error seq returns 1 even after a stale PREVIEW_DONE packet
        logs: list[str] = []
        proc2 = _FakeProc([
            "PREVIEW_DONE 4 /tmp/stale4.png\n",
            "PREVIEW_ERR 7 target failed\n",
        ])
        worker._ensure_proc = lambda _exe: proc2  # type: ignore[method-assign]
        rc2 = worker.render_final({"seq": 7, "blender_exe": "blender", "out": "/tmp/final_7.png"}, on_log=logs.append)
        self.assertEqual(rc2, 1)
        self.assertTrue(any("target failed" in line for line in logs))

    def test_scene_builder_zero_s110_lint(self) -> None:
        proc = subprocess.run(
            ["ruff", "check", "atmos_studio/scene_builder.py", "--select", "S110"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"S110 errors remain in scene_builder.py:\n{proc.stdout}\n{proc.stderr}")

    def test_warm_cycles_ortho_reset_and_gn_instancing_object_count(self) -> None:
        blender_exe = _find_blender_or_none()
        if blender_exe is None:
            self.skipTest("Blender executable not found")

        n_side = 10
        coords = [[ix * 2.55, iy * 2.55, iz * 2.55] for ix in range(n_side) for iy in range(n_side) for iz in range(2)]
        forces = [[0.2, -0.3, 0.8] for _ in coords]
        st = {
            "symbols": ["Cu"] * len(coords),
            "positions": coords,
            "cell": [[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 12.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
            "vectors": {"forces": forces},
        }
        style = {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "color_mode": "bicolor", "radius": 0.12},
            "vectors": {"enabled": True, "mode": "forces", "source": "forces", "scale": 1.2},
            "cell": {"enabled": False},
            "camera": {"type": "ORTHO", "default_preset": "iso"},
        }
        with tempfile.TemporaryDirectory(prefix="atmos_s3_blender_") as tmp:
            st_p = Path(tmp) / "st.json"
            style_p = Path(tmp) / "style.json"
            out_p = Path(tmp) / "out.json"
            drv_p = Path(tmp) / "s3_gn_ortho_driver.py"
            st_p.write_text(json.dumps(st), encoding="utf-8")
            style_p.write_text(json.dumps(style), encoding="utf-8")
            drv_p.write_text(
                "import bpy, json, sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from atmos_studio import scene_builder\n"
                f"st = json.loads(open({str(st_p)!r}, encoding='utf-8').read())\n"
                f"style = json.loads(open({str(style_p)!r}, encoding='utf-8').read())\n"
                "framing = scene_builder.build_scene(st, style, view='iso', reset_factory=True)\n"
                "sc = bpy.context.scene\n"
                "n_objects = len(bpy.data.objects)\n"
                "obj_names = [o.name for o in bpy.data.objects]\n"
                "scene_builder.apply_camera_view(\n"
                "    sc, sc.camera,\n"
                "    {'schema_version': '1.0', 'camera_type': 'PERSP', 'lens': 35.0, 'preset': 'iso', 'fit_to_scene': True},\n"
                "    framing_data=framing, style=style,\n"
                ")\n"
                "cam_after_persp = sc.camera.data.type\n"
                "scene_builder.apply_camera_view(sc, sc.camera, 'iso', framing_data=framing, style={})\n"
                "cam_after_preset = sc.camera.data.type\n"
                f"open({str(out_p)!r}, 'w', encoding='utf-8').write(json.dumps({{\n"
                "    'n_objects': n_objects, 'obj_names': obj_names,\n"
                "    'cam_after_persp': cam_after_persp, 'cam_after_preset': cam_after_preset,\n"
                "}))\n"
                "print('S3_BLENDER_OK')\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(drv_p)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout[-3000:] + proc.stderr[-3000:])
            self.assertIn("S3_BLENDER_OK", proc.stdout)
            res = json.loads(out_p.read_text(encoding="utf-8"))

        self.assertEqual(res["cam_after_persp"], "PERSP")
        self.assertEqual(res["cam_after_preset"], "ORTHO")
        self.assertLessEqual(res["n_objects"], 12, f"Expected <= 12 GN objects, got {res['n_objects']}: {res['obj_names']}")


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is required")
class TestS3OpenGLWboitAndOffscreen(unittest.TestCase):
    def test_gl_ortho_bond_lighting_normal_and_offscreen_grab_non_black(self) -> None:
        from atmos_studio.qt_gui import gl_viewport as glv_mod

        # 1. ORTHO bond shader must transform surface normal with axis/perp rather than raw L_key.x * across
        frag_src = glv_mod._BOND_FRAG
        vert_src = glv_mod._BOND_VERT
        self.assertNotIn("L_key.x * across + L_key.z * nz", frag_src)
        self.assertTrue("vPerp" in vert_src or "vCamN" in frag_src or "perp" in frag_src or "nCam" in frag_src)

        # 2. is_headless_qpa detects offscreen platform & offscreen grab() returns non-black image
        self.assertTrue(hasattr(glv_mod, "is_headless_qpa"))
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            from PySide6.QtWidgets import QApplication

            self.assertTrue(glv_mod.is_headless_qpa())
            app = QApplication.instance() or QApplication([])
            sc = ViewportScene.from_neutral_dict(
                {"symbols": ["Cu", "O"], "positions": [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]], "has_cell": False},
                style={"schema_version": "1.0", "bonds": {"enabled": True, "mode": "auto"}},
            )
            vp = glv_mod.AtomicGLViewport()
            vp.resize(240, 200)
            try:
                vp.set_scene(sc, res_w=240, res_h=200, dark_backdrop=True, backdrop_mode="dark")
                vp.show()
                app.processEvents()
                qimg = vp.grab().toImage()
                arr = np.frombuffer(bytes(qimg.constBits()), dtype=np.uint8).reshape((qimg.height(), qimg.width(), 4))
                self.assertGreater(float(arr[:, :, :3].mean()), 0.0)
            finally:
                vp.close()
                vp.deleteLater()
                app.processEvents()
        else:
            code = (
                "import os, numpy as np\n"
                "from PySide6.QtWidgets import QApplication\n"
                "from atmos_studio.qt_gui import gl_viewport as gv\n"
                "from atmos_studio.viewport3d import ViewportScene\n"
                "assert gv.is_headless_qpa()\n"
                "app = QApplication([])\n"
                "sc = ViewportScene.from_neutral_dict({'symbols': ['Cu', 'O'], 'positions': [[0,0,0],[1.9,0,0]], 'has_cell': False}, style={'schema_version': '1.0'})\n"
                "vp = gv.AtomicGLViewport()\n"
                "vp.resize(240, 200)\n"
                "vp.set_scene(sc, res_w=240, res_h=200, dark_backdrop=True, backdrop_mode='dark')\n"
                "vp.show(); app.processEvents()\n"
                "qimg = vp.grab().toImage()\n"
                "arr = np.frombuffer(bytes(qimg.constBits()), dtype=np.uint8).reshape((qimg.height(), qimg.width(), 4))\n"
                "mean_v = float(arr[:, :, :3].mean())\n"
                "vp.close(); app.processEvents()\n"
                "assert mean_v > 0.0, f'black offscreen grab mean={mean_v}'\n"
            )
            env = dict(os.environ)
            env["QT_QPA_PLATFORM"] = "offscreen"
            proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_wboit_fbo_lifecycle_mrt_fallback_and_depth_isolation(self) -> None:
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui import gl_viewport as glv_mod

        app = QApplication.instance() or QApplication([])
        vp = glv_mod.AtomicGLViewport()
        vp.resize(320, 240)
        try:
            # Verify WBOIT shader / state contract in module
            gl_src = Path(glv_mod.__file__).read_text(encoding="utf-8")
            self.assertIn("glDepthMask", gl_src)
            self.assertIn("glBlendFunci", gl_src)

            sc = ViewportScene.from_neutral_dict(
                {
                    "symbols": ["Cu", "Cu", "O"],
                    "positions": [[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [0.0, 1.8, 0.0]],
                    "alphas": [0.45, 0.45, 1.0],
                    "has_cell": False,
                },
                style={"schema_version": "1.0", "bonds": {"enabled": True, "mode": "auto"}},
            )
            vp.set_scene(sc, res_w=320, res_h=240, dark_backdrop=True, backdrop_mode="dark")

            def _make_mock_gl(
                major: int,
                minor: int,
                *,
                has_mrt_funcs: bool,
                fbo_complete: bool,
                depth_mask_calls: list[int] | None = None,
            ):
                next_id = [0]

                def _gen(n: int = 1):
                    if n == 1:
                        next_id[0] += 1
                        return next_id[0]
                    ids = []
                    for _ in range(n):
                        next_id[0] += 1
                        ids.append(next_id[0])
                    return ids

                class _WboitGL:
                    GL_MAJOR_VERSION = 0x821B
                    GL_MINOR_VERSION = 0x821C
                    GL_VERSION = 0x1F02
                    GL_FRAMEBUFFER = 0x8D40
                    GL_FRAMEBUFFER_COMPLETE = 0x8CD5
                    GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT = 0x8CD6
                    GL_COLOR_BUFFER_BIT = 0x4000
                    GL_DEPTH_BUFFER_BIT = 0x0100
                    GL_DEPTH_TEST = 0x0B71
                    GL_LEQUAL = 0x0203
                    GL_BLEND = 0x0BE2
                    GL_SRC_ALPHA = 0x0302
                    GL_ONE_MINUS_SRC_ALPHA = 0x0303
                    GL_ONE = 1
                    GL_ZERO = 0
                    GL_ONE_MINUS_SRC_COLOR = 0x0301
                    GL_FALSE = 0
                    GL_TRUE = 1
                    GL_TEXTURE_2D = 0x0DE1
                    GL_RGBA16F = 0x881A
                    GL_RGBA8 = 0x8058
                    GL_RGBA = 0x1908
                    GL_DEPTH_COMPONENT24 = 0x81A6
                    GL_DEPTH_COMPONENT = 0x1902
                    GL_HALF_FLOAT = 0x140B
                    GL_FLOAT = 0x1406
                    GL_UNSIGNED_BYTE = 0x1401
                    GL_NEAREST = 0x2600
                    GL_LINEAR = 0x2601
                    GL_CLAMP_TO_EDGE = 0x812F
                    GL_COLOR_ATTACHMENT0 = 0x8CE0
                    GL_COLOR_ATTACHMENT1 = 0x8CE1
                    GL_DEPTH_ATTACHMENT = 0x8D00
                    GL_VIEWPORT = 0x0BA2
                    GL_MULTISAMPLE = 0x809D
                    GL_TRIANGLES = 0x0004
                    GL_TRIANGLE_STRIP = 0x0005
                    GL_LINES = 0x0001
                    GL_UNSIGNED_INT = 0x1405
                    GL_ARRAY_BUFFER = 0x8892

                    def glGetIntegerv(self, pname: int):
                        if pname == self.GL_MAJOR_VERSION:
                            return major
                        if pname == self.GL_MINOR_VERSION:
                            return minor
                        return [0, 0, 320, 240]

                    def glCheckFramebufferStatus(self, _target: int) -> int:
                        return self.GL_FRAMEBUFFER_COMPLETE if fbo_complete else self.GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT

                    def glGenFramebuffers(self, n: int = 1):
                        return _gen(n)

                    def glGenTextures(self, n: int = 1):
                        return _gen(n)

                    def glDepthMask(self, flag: int) -> None:
                        if depth_mask_calls is not None:
                            depth_mask_calls.append(int(flag))

                    def glGetUniformLocation(self, _prog: int, _name: str) -> int:
                        return 0

                    def __getattr__(self, name: str):
                        if not has_mrt_funcs and name in ("glBlendFunci", "glDrawBuffers", "glClearBufferfv"):
                            raise AttributeError(name)
                        return lambda *_a, **_k: None

                return _WboitGL()

            # 1. GL 4.1 MRT path + FBO alloc & resize lifecycle
            vp._prog_wboit_comp = 1
            with (
                mock.patch.object(glv_mod, "is_headless_qpa", return_value=False),
                mock.patch.object(glv_mod, "gl", _make_mock_gl(4, 1, has_mrt_funcs=True, fbo_complete=True)),
            ):
                vp._probe_wboit_support()
                self.assertTrue(vp._wboit_supported)
                self.assertTrue(vp._wboit_mrt)
                self.assertTrue(vp._ensure_wboit_opaque_fbo(320, 240, 0))
                self.assertEqual(vp._wboit_opaque_size, (320, 240))
                self.assertTrue(vp._ensure_wboit_fbos(320, 240, vp._tex_wboit_depth, 0))
                self.assertEqual(vp._wboit_size, (320, 240))
                self.assertGreater(vp._fbo_wboit_mrt, 0)
                # Resize reallocates FBO sizes cleanly
                self.assertTrue(vp._ensure_wboit_opaque_fbo(640, 480, 0))
                self.assertTrue(vp._ensure_wboit_fbos(640, 480, vp._tex_wboit_depth, 0))
                self.assertEqual(vp._wboit_opaque_size, (640, 480))
                self.assertEqual(vp._wboit_size, (640, 480))

            # 2. GL 3.3 Core 2-subpass path (no glBlendFunci)
            vp._wboit_size = (0, 0)
            vp._wboit_attached_depth = 0
            with (
                mock.patch.object(glv_mod, "is_headless_qpa", return_value=False),
                mock.patch.object(glv_mod, "gl", _make_mock_gl(3, 3, has_mrt_funcs=False, fbo_complete=True)),
            ):
                vp._probe_wboit_support()
                self.assertTrue(vp._wboit_supported)
                self.assertFalse(vp._wboit_mrt)
                self.assertTrue(vp._ensure_wboit_fbos(320, 240, vp._tex_wboit_depth or 99, 0))
                self.assertGreater(vp._fbo_wboit_accum, 0)
                self.assertGreater(vp._fbo_wboit_reveal, 0)

            # 3. Incomplete FBO falls back cleanly to standard alpha blending
            vp._wboit_opaque_size = (0, 0)
            vp._wboit_size = (0, 0)
            vp._wboit_attached_depth = 0
            with (
                mock.patch.object(glv_mod, "is_headless_qpa", return_value=False),
                mock.patch.object(glv_mod, "gl", _make_mock_gl(4, 1, has_mrt_funcs=True, fbo_complete=False)),
            ):
                vp._probe_wboit_support()
                self.assertFalse(vp._wboit_supported)
                self.assertFalse(vp._ensure_wboit_opaque_fbo(320, 240, 0))
                self.assertFalse(vp._ensure_wboit_fbos(320, 240, 1, 0))

            # 4. Depth isolation: _draw_translucent_passes sets glDepthMask(GL_FALSE) and restores GL_TRUE
            dm_calls: list[int] = []
            vp._n_atoms_trans = 1
            vp._prog_sphere = 1
            with mock.patch.object(glv_mod, "gl", _make_mock_gl(4, 1, has_mrt_funcs=True, fbo_complete=True, depth_mask_calls=dm_calls)):
                vp._draw_translucent_passes(10.0, True, False, wboit_pass=1)
            self.assertEqual(dm_calls, [0, 1])

            vp._prog_wboit_comp = 0
            vp._prog_sphere = 0
            vp.cleanup_gl()
        finally:
            vp.close()
            vp.deleteLater()
            app.processEvents()

    def test_atmos_frosted_shading_parity(self) -> None:
        p = finish_params("atmos_frosted")
        self.assertEqual(finish_shader_mode("atmos_frosted"), "frosted")
        # Construct unit sphere normals over a 64x64 grid
        lin = np.linspace(-0.98, 0.98, 64)
        gx, gy = np.meshgrid(lin, lin)
        r2 = gx * gx + gy * gy
        inside = r2 < 0.96
        nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, r2)))
        normals = np.stack([gx, -gy, nz], axis=-1)
        base_rgb = np.broadcast_to(np.asarray([0.2, 0.55, 0.75]), (64, 64, 3)).copy()
        rgb_dark = shade_finish_numpy(
            normals,
            base_rgb,
            metallic=p["metallic"],
            roughness=p["roughness"],
            coat_weight=p["coat_weight"],
            coat_roughness=p["coat_roughness"],
            subsurface_weight=p["subsurface_weight"],
            ao_factor=p["ao_factor"],
            light_dir=(-0.46, 0.64, 0.61),
            dark_backdrop=True,
            shader_mode=shader_mode_id("frosted"),
        )
        rgb_light = shade_finish_numpy(
            normals,
            base_rgb,
            metallic=p["metallic"],
            roughness=p["roughness"],
            coat_weight=p["coat_weight"],
            coat_roughness=p["coat_roughness"],
            subsurface_weight=p["subsurface_weight"],
            ao_factor=p["ao_factor"],
            light_dir=(-0.46, 0.64, 0.61),
            dark_backdrop=False,
            shader_mode=shader_mode_id("frosted"),
        )
        self.assertEqual(rgb_dark.shape, (64, 64, 3))
        self.assertEqual(rgb_light.shape, (64, 64, 3))
        self.assertTrue(np.all(np.isfinite(rgb_dark[inside])))
        # Frosted finish lifts center core brightness relative to grazing perimeter
        core_luma = float(rgb_dark[28:36, 28:36].mean())
        rim_luma = float(rgb_dark[4:8, 28:36].mean())
        self.assertGreater(core_luma, rim_luma)
        # Gallery thumbnail render parity
        thumb = render_finish_preview("atmos_frosted", 64, dark_backdrop=True)
        self.assertEqual(thumb.shape, (64, 64, 4))


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is required")
class TestS3CpuAutoPreviewAndColorFastPath(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_s3_qs_")
        cls._orig_qs_format = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls._qs_tmp_dir.name)
        cls.app = QApplication.instance() or QApplication([])
        apply_studio_theme(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        from PySide6.QtCore import QSettings

        QSettings.setDefaultFormat(cls._orig_qs_format)
        cls._qs_tmp_dir.cleanup()

    def setUp(self) -> None:
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()

    def test_cpu_only_auto_preview_default_off_and_8spp_floor(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow, scene_controller as sc_mod, state_history as sh_mod

        with tempfile.TemporaryDirectory() as tmp:
            # >= 65536-byte stub so detect_blender_devices does not short-circuit on small test stub size
            fake_blender = Path(tmp) / "blender_stub.exe"
            fake_blender.write_bytes(b"\x00" * 70000)

            with (
                mock.patch.dict(os.environ, {"ATMOS_FORCE_CPU": ""}, clear=False),
                mock.patch.object(sh_mod, "is_headless_qpa", return_value=False),
                mock.patch.object(sc_mod, "is_headless_qpa", return_value=False),
                mock.patch.object(sh_mod, "detect_blender_devices", return_value=["CPU"]),
            ):
                win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
                preview_calls: list[dict] = []
                win._preview_worker.request = lambda payload: preview_calls.append(dict(payload))  # type: ignore[method-assign]
                try:
                    win.entry_blender.setText(str(fake_blender))
                    win._auto_preview_device_resolved = False
                    win._sync_blender_status_label(str(fake_blender))
                    self.assertFalse(win.chk_auto_preview.isChecked(), "CPU-only host must default Auto-Preview OFF")
                    self.assertFalse(win.capture_settings_dict()["auto_preview"])

                    win.load_builtin_sample("cu_bulk")
                    ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
                    self.assertTrue(ok)
                    self.assertEqual(len(preview_calls), 0, "Auto-Preview OFF must not dispatch preview renders")

                    # GPU-present host (with >= 65536-byte Blender exe & non-headless) enables Auto-Preview via detect_blender_devices
                    with mock.patch.object(sh_mod, "detect_blender_devices", return_value=["OPTIX", "CPU"]):
                        win._auto_preview_device_resolved = False
                        win._auto_preview_explicit = False
                        win._sync_blender_status_label(str(fake_blender))
                        self.assertTrue(win.chk_auto_preview.isChecked(), "GPU host should enable Auto-Preview")

                    # When enabled, even Low viewport quality must respect >= 8 spp floor
                    win.apply_settings_dict({"viewport_quality": "Low"}, persist=False)
                    win.chk_auto_preview.setChecked(True)
                    self.app.processEvents()
                    preview_calls.clear()
                    win._request_blender_preview()
                    self.assertEqual(len(preview_calls), 1)
                    self.assertGreaterEqual(int(preview_calls[0]["samples"]), 8)
                finally:
                    win.close()
                    win.deleteLater()
                    self.app.processEvents()

    def test_compute_structure_digest_ndarrays_and_in_place_mutations(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            st = {
                "symbols": ["Pt", "O"],
                "positions": [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]],
                "alphas": np.asarray([1.0, 0.5], dtype=np.float32),
                "dashed_bonds": np.asarray([[0, 1]], dtype=np.int32),
                "site_labels": np.asarray(["Pt1", "O1"]),
                "polyhedra": [{"center": 0, "color": "#2B8C9E", "alpha": 0.45, "vertices": [[1, 0, 0]], "faces": [[0, 0, 0]]}],
                "color_by_colors": ["#112233", "#445566"],
                "color_by": {"column": "z", "cmap": "viridis", "lo": 0.0, "hi": 1.0, "title": "Z"},
            }
            win._structure_cache = st
            win._structure_version = 1
            win._struct_edit_seq = 1
            d0 = win._compute_structure_digest(st)
            self.assertIsInstance(d0, str)

            # In-place polyhedra mutation must invalidate digest
            st["polyhedra"][0]["alpha"] = 0.72
            d_poly = win._compute_structure_digest(st)
            self.assertNotEqual(d_poly, d0)

            # In-place color_by mutation must invalidate digest
            st["color_by_colors"][0] = "#AABBCC"
            st["color_by"]["hi"] = 2.0
            d_cb = win._compute_structure_digest(st)
            self.assertNotEqual(d_cb, d_poly)
        finally:
            win.close()
            win.deleteLater()
            self.app.processEvents()

    @unittest.skipUnless(HAS_PIL, "Pillow is required")
    def test_cli_render_scale_bar_persp_vertical_transparent_bg(self) -> None:
        import argparse
        from atmos_studio import cli as cli_mod
        from atmos_studio import viewport3d as vp_mod

        with tempfile.TemporaryDirectory(prefix="atmos_s3_cli_sb_") as tmp:
            td = Path(tmp)
            out_png = td / "render_out.png"
            view_json = td / "persp_vert.view.json"
            Image.new("RGBA", (400, 240), (0, 0, 0, 0)).save(out_png)
            view_json.write_text(
                json.dumps({
                    "schema_version": "1.0",
                    "camera_type": "PERSP",
                    "sensor_fit": "VERTICAL",
                    "lens": 35.0,
                    "preset": "iso",
                    "fit_to_scene": True,
                    "resolution": [400, 240],
                }),
                encoding="utf-8",
            )
            payload = {
                "symbols": ["Pt", "C", "O"],
                "positions": [[-3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                "cell": [[0.0] * 3] * 3,
                "pbc": [False, False, False],
                "has_cell": False,
                "origin": [0.0, 0.0, 0.0],
            }
            args = argparse.Namespace(
                background="transparent",
                view=str(view_json),
                project_overlays={"scale_bar": True, "axes": False, "labels": False},
                dpi=None,
                legend=False,
                radius_scale=1.0,
                bond_color=None,
                no_cell=False,
                crop_z=None,
                fit_view=False,
            )
            calls: list[dict] = []
            orig_sb = vp_mod.render_scale_bar_overlay

            def _spy_sb(target_img, ortho_scale, res_w, res_h, dark_backdrop=True, **kwargs):
                calls.append({"vp": kwargs.get("vp"), "transparent_bg": kwargs.get("transparent_bg"), "dark_backdrop": dark_backdrop})
                return orig_sb(target_img, ortho_scale, res_w, res_h, dark_backdrop=dark_backdrop, **kwargs)

            with mock.patch.object(vp_mod, "render_scale_bar_overlay", side_effect=_spy_sb):
                cli_mod._postprocess_rendered_png(out_png, payload, {"schema_version": "1.0"}, args)

            self.assertEqual(len(calls), 1)
            self.assertTrue(calls[0]["transparent_bg"])
            self.assertIsNotNone(calls[0]["vp"])
            self.assertEqual(calls[0]["vp"].camera_type, "PERSP")
            self.assertEqual(calls[0]["vp"].camera_sensor_fit, "VERTICAL")

    def test_scene_builder_update_materials_in_place_rejects_atomic_multi_element(self) -> None:
        blender_exe = _find_blender_or_none()
        if blender_exe is None:
            self.skipTest("Blender executable not found")

        # >100 atoms & >4 elements so scene_builder uses GN and creates atomic_multi_element material
        elems = ["H", "C", "N", "O", "Fe", "Cu"] * 18
        st = {
            "symbols": elems,
            "positions": [[float(i % 18) * 3.0, float(i // 18) * 3.0, 0.0] for i in range(len(elems))],
            "cell": [[60.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        style = {"schema_version": "1.0", "bonds": {"enabled": False, "mode": "none"}, "cell": {"enabled": False}}
        with tempfile.TemporaryDirectory(prefix="atmos_s3_multi_") as tmp:
            st_p = Path(tmp) / "st.json"
            style_p = Path(tmp) / "style.json"
            out_p = Path(tmp) / "out.json"
            drv_p = Path(tmp) / "multi_elem_driver.py"
            st_p.write_text(json.dumps(st), encoding="utf-8")
            style_p.write_text(json.dumps(style), encoding="utf-8")
            drv_p.write_text(
                "import bpy, json, sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from atmos_studio import scene_builder\n"
                f"st = json.loads(open({str(st_p)!r}, encoding='utf-8').read())\n"
                f"style = json.loads(open({str(style_p)!r}, encoding='utf-8').read())\n"
                "scene_builder.build_scene(st, style, view='iso', reset_factory=True)\n"
                "has_multi = any(m.get('atomic_multi_element') for m in bpy.data.materials)\n"
                "ok_inplace = scene_builder._update_scene_materials_in_place(bpy.context.scene, {'material': {'roughness': 0.6}})\n"
                f"open({str(out_p)!r}, 'w', encoding='utf-8').write(json.dumps({{'has_multi': bool(has_multi), 'ok_inplace': bool(ok_inplace)}}))\n"
                "print('S3_MULTI_OK')\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(drv_p)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout[-3000:] + proc.stderr[-3000:])
            self.assertIn("S3_MULTI_OK", proc.stdout)
            res = json.loads(out_p.read_text(encoding="utf-8"))

        self.assertTrue(res["has_multi"], "Expected atomic_multi_element material for >4 elements")
        self.assertFalse(res["ok_inplace"], "_update_scene_materials_in_place must return False on atomic_multi_element")

    def test_fast_rgb_uint8_digest_and_addon_color_by_replication(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        # 1. Fast (N, 3) uint8 RGB + immutable revision digest vs copy.deepcopy on 5,000 atoms
        n = 5000
        coords = [[float(i % 25) * 2.5, float((i // 25) % 20) * 2.5, float(i // 500) * 2.5] for i in range(n)]
        st = {
            "symbols": ["Cu"] * n,
            "positions": coords,
            "cell": [[80.0, 0.0, 0.0], [0.0, 80.0, 0.0], [0.0, 0.0, 40.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        res = compute_property_colors(st, "z", "viridis")
        st["color_by_colors"] = res.colors
        st["color_by"] = res.meta()

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win._structure_cache = st
            win._structure_version = 1
            win._struct_edit_seq = 1
            t_dc0 = time.perf_counter()
            _ = copy.deepcopy(st["color_by_colors"])
            t_dc = (time.perf_counter() - t_dc0) * 1000.0

            # Warm cache key / RGB digest path
            args = (Path("studio.json"), 0.0, 1.0, "auto", "bicolor", False, True, None, "studio")
            _ = win._build_preview_cache_keys(*args)
            t0 = time.perf_counter()
            k1 = win._build_preview_cache_keys(*args)
            t_key_ms = (time.perf_counter() - t0) * 1000.0
            self.assertEqual(len(k1), 2)
            self.assertLess(t_key_ms, 0.5, f"Cache key build took {t_key_ms:.3f} ms (deepcopy={t_dc:.3f} ms)")
        finally:
            win.close()
            win.deleteLater()
            self.app.processEvents()

        # 2. Blender add-on _transform_neutral_json_dict replicates color_by_colors matching replicated atom count
        addon_path = REPO_ROOT / "atmos_studio" / "addon" / "atmos_studio" / "__init__.py"
        fake_bpy = types.ModuleType("bpy")
        fake_bpy.__path__ = []
        fake_bpy_types = types.ModuleType("bpy.types")
        for cls_name in ("PropertyGroup", "Panel", "Operator", "Scene", "AddonPreferences"):
            setattr(fake_bpy_types, cls_name, object)
        fake_bpy_props = types.ModuleType("bpy.props")
        for p_name in ("StringProperty", "EnumProperty", "IntProperty", "IntVectorProperty", "FloatProperty", "BoolProperty", "PointerProperty"):
            setattr(fake_bpy_props, p_name, lambda **_k: None)
        fake_bpy_utils = types.ModuleType("bpy.utils")
        fake_bpy_utils.register_class = lambda _c: None
        fake_bpy_utils.unregister_class = lambda _c: None
        fake_bpy.types = fake_bpy_types
        fake_bpy.props = fake_bpy_props
        fake_bpy.utils = fake_bpy_utils
        fake_mathutils = types.ModuleType("mathutils")
        fake_mathutils.Vector = tuple
        fake_mathutils.Quaternion = tuple

        with mock.patch.dict(
            sys.modules,
            {
                "bpy": fake_bpy,
                "bpy.types": fake_bpy_types,
                "bpy.props": fake_bpy_props,
                "bpy.utils": fake_bpy_utils,
                "mathutils": fake_mathutils,
            },
        ):
            spec = importlib.util.spec_from_file_location("_test_s3_addon_mod", addon_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            rep_out = mod._transform_neutral_json_dict(
                {
                    "symbols": ["Cu", "O"],
                    "positions": [[0.5, 0.5, 0.5], [1.5, 1.5, 1.5]],
                    "cell": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                    "color_by_colors": ["#112233", None],
                },
                replicate=(2, 2, 1),
                wrap=False,
            )
            self.assertEqual(len(rep_out["symbols"]), 8)
            self.assertEqual(len(rep_out["color_by_colors"]), 8)
            self.assertEqual(rep_out["color_by_colors"], ["#112233", None] * 4)


if __name__ == "__main__":
    unittest.main()
