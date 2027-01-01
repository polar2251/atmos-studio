"""Welcome emblem: finish cycle spec, baked Cycles frames, and the GUI hand-off to those frames."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from atmos_studio.core.schema import validate_style_dict
from atmos_studio.elements import resolve_element_color, resolve_element_radius
from atmos_studio.finishes import GALLERY_FINISH_KEYS, identify_finish_from_material
from atmos_studio.qt_gui import HAS_PYSIDE6
from atmos_studio.viewport3d import ViewportScene
from atmos_studio.welcome_emblem import (
    FRAME_NAME,
    FRAMES_PER_SEGMENT,
    N_WELCOME_FRAMES,
    WELCOME_AZIMUTH0_DEG,
    WELCOME_ELEVATION_DEG,
    WELCOME_FRAME_PX,
    WELCOME_ORTHO_SCALE,
    WELCOME_SEGMENTS,
    WELCOME_TARGET,
    _default_style_elements,
    bundled_welcome_frames,
    segment_of_frame,
    welcome_asset_dir,
    welcome_logo_spec,
    welcome_segment_structures,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_bake_tool():
    spec = importlib.util.spec_from_file_location("render_welcome_emblem", REPO_ROOT / "tools" / "render_welcome_emblem.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_logo_tool():
    spec = importlib.util.spec_from_file_location("render_app_logo", REPO_ROOT / "tools" / "render_app_logo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_fake_frames(root: Path, count: int) -> None:
    from PIL import Image

    root.mkdir(parents=True, exist_ok=True)
    for k in range(count):
        Image.new("RGBA", (8, 8), (40, 157, 143, 255)).save(root / FRAME_NAME.format(k=k))


class TestWelcomeEmblemSpec(unittest.TestCase):
    def test_segments_follow_the_finish_gallery(self) -> None:
        self.assertEqual(tuple(f for f, _ in WELCOME_SEGMENTS), GALLERY_FINISH_KEYS)
        self.assertEqual(N_WELCOME_FRAMES, FRAMES_PER_SEGMENT * len(GALLERY_FINISH_KEYS))

    def test_styles_validate_and_carry_their_finish(self) -> None:
        structure, styles = welcome_logo_spec()
        self.assertEqual(structure["symbols"], ["Ru", "O", "N", "H"])
        self.assertEqual(len(styles), len(WELCOME_SEGMENTS))
        expected_colors = {"Ru": "#248F8F", "O": "#D2443B", "N": "#3B6EA8", "H": "#F5F7FA"}
        expected_bs_radii = {"Ru": 0.90, "O": 0.68, "N": 0.66, "H": 0.52}
        expected_vdw_radii = {"Ru": 1.305, "O": 0.986, "N": 0.957, "H": 0.754}
        for (finish, rep), style in zip(WELCOME_SEGMENTS, styles, strict=True):
            validate_style_dict(style)
            self.assertEqual(identify_finish_from_material(style["material"]), finish)
            self.assertEqual(style["bonds"].get("bicolor_split"), "surface")
            for sym, color in expected_colors.items():
                self.assertEqual(resolve_element_color(sym, style), color)
            if rep == "ball_and_stick":
                for sym, rad in expected_bs_radii.items():
                    self.assertAlmostEqual(resolve_element_radius(sym, style), rad, places=4)
                self.assertTrue(style["bonds"]["enabled"])
            elif rep == "vdw":
                for sym, rad in expected_vdw_radii.items():
                    self.assertAlmostEqual(resolve_element_radius(sym, style), rad, places=4)
                self.assertFalse(style["bonds"]["enabled"])
            else:
                for sym in structure["symbols"]:
                    self.assertAlmostEqual(resolve_element_radius(sym, style), 0.24, places=4)
                self.assertTrue(style["bonds"]["enabled"])

    def test_bonds_and_turntable_framing_cover_all_segments(self) -> None:
        structure, styles = welcome_logo_spec()
        pos = np.asarray(structure["positions"], dtype=float)
        target = np.asarray(WELCOME_TARGET, dtype=float)
        el = math.radians(WELCOME_ELEVATION_DEG)
        world_up = np.array([0.0, 0.0, 1.0])
        for (_finish, rep), style in zip(WELCOME_SEGMENTS, styles, strict=True):
            scene = ViewportScene.from_neutral_dict(structure, style)
            if rep == "vdw":
                self.assertEqual(len(scene.bond_i), 0)
            else:
                pairs = {(int(i), int(j)) for i, j in zip(scene.bond_i, scene.bond_j, strict=True)}
                self.assertEqual(pairs, {(0, 1), (0, 2), (0, 3)})
            radii = np.asarray(scene.radii, dtype=float)
            for k in range(N_WELCOME_FRAMES):
                az = math.radians(WELCOME_AZIMUTH0_DEG + k * (360.0 / N_WELCOME_FRAMES))
                view_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
                right = np.cross(world_up, view_dir)
                right /= np.linalg.norm(right)
                up = np.cross(view_dir, right)
                rel = pos - target
                self.assertLess(float(np.max(np.abs(rel @ right) + radii)), WELCOME_ORTHO_SCALE / 2.0)
                self.assertLess(float(np.max(np.abs(rel @ up) + radii)), WELCOME_ORTHO_SCALE / 2.0)

    def test_default_style_elements_supports_frozen_meipass_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            frozen_style = Path(td) / "atmos_studio" / "styles" / "default.json"
            frozen_style.parent.mkdir(parents=True, exist_ok=True)
            frozen_style.write_text(json.dumps({"elements": {"colors": {"Ru": "#123456"}}}), encoding="utf-8")
            with mock.patch("atmos_studio.welcome_emblem.sys.frozen", True, create=True), mock.patch(
                "atmos_studio.welcome_emblem.sys._MEIPASS", td, create=True
            ):
                self.assertEqual(_default_style_elements()["colors"]["Ru"], "#123456")

            missing_path = Path(td) / "nonexistent" / "welcome_emblem.py"
            with (
                mock.patch("atmos_studio.welcome_emblem.__file__", str(missing_path)),
                mock.patch("atmos_studio.welcome_emblem.sys.frozen", False, create=True),
                self.assertRaises(FileNotFoundError),
            ):
                _default_style_elements()

    def test_segment_boundaries(self) -> None:
        self.assertEqual(segment_of_frame(0), 0)
        self.assertEqual(segment_of_frame(FRAMES_PER_SEGMENT - 1), 0)
        self.assertEqual(segment_of_frame(FRAMES_PER_SEGMENT), 1)
        self.assertEqual(segment_of_frame(N_WELCOME_FRAMES - 1), len(WELCOME_SEGMENTS) - 1)
        self.assertEqual(segment_of_frame(N_WELCOME_FRAMES), 0)

    def test_bundled_frames_require_the_full_set(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "welcome"
            self.assertEqual(bundled_welcome_frames(root), [])
            _write_fake_frames(root, N_WELCOME_FRAMES - 1)
            self.assertEqual(bundled_welcome_frames(root), [])
            _write_fake_frames(root, N_WELCOME_FRAMES)
            frames = bundled_welcome_frames(root)
            self.assertEqual(len(frames), N_WELCOME_FRAMES)
            self.assertTrue(frames[0].endswith(FRAME_NAME.format(k=0)))

    def test_repository_ships_all_baked_frames(self) -> None:
        from PIL import Image

        frames = bundled_welcome_frames()
        self.assertEqual(len(frames), N_WELCOME_FRAMES, f"run tools/render_welcome_emblem.py ({welcome_asset_dir()})")
        # Freshness guard: alpha bbox of key baked frames must match the analytic projection of the current spec.
        structure, styles = welcome_logo_spec()
        pos = np.asarray(structure["positions"], dtype=float)
        target = np.asarray(WELCOME_TARGET, dtype=float)
        el = math.radians(WELCOME_ELEVATION_DEG)
        world_up = np.array([0.0, 0.0, 1.0])
        for k in (0, 4 * FRAMES_PER_SEGMENT):  # studio (ball_and_stick) and atmos_frosted (vdw)
            seg = segment_of_frame(k)
            radii = np.array([resolve_element_radius(s, styles[seg]) for s in structure["symbols"]], dtype=float)
            az = math.radians(WELCOME_AZIMUTH0_DEG + k * (360.0 / N_WELCOME_FRAMES))
            view_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            right = np.cross(world_up, view_dir)
            right /= np.linalg.norm(right)
            up = np.cross(view_dir, right)
            rel = pos - target
            u = rel @ right
            v = rel @ up
            scale = WELCOME_FRAME_PX / WELCOME_ORTHO_SCALE
            exp_x0 = WELCOME_FRAME_PX * 0.5 + float(np.min(u - radii)) * scale
            exp_x1 = WELCOME_FRAME_PX * 0.5 + float(np.max(u + radii)) * scale
            exp_y0 = WELCOME_FRAME_PX * 0.5 - float(np.max(v + radii)) * scale
            exp_y1 = WELCOME_FRAME_PX * 0.5 - float(np.min(v - radii)) * scale
            alpha = np.asarray(Image.open(frames[k]).convert("RGBA"))[..., 3]
            ys, xs = np.nonzero(alpha > 8)
            self.assertGreater(len(xs), 0)
            for actual, expected in (
                (int(xs.min()), exp_x0),
                (int(xs.max()), exp_x1),
                (int(ys.min()), exp_y0),
                (int(ys.max()), exp_y1),
            ):
                self.assertAlmostEqual(actual, expected, delta=6.0, msg=f"stale baked frame {frames[k]} vs spec")

    def test_signature_segment_needs_no_atom_material_override(self) -> None:
        structures = welcome_segment_structures()
        self.assertEqual(len(structures), len(WELCOME_SEGMENTS))
        for structure in structures:
            self.assertNotIn("atom_materials", structure)


class TestWelcomeBakeCompositing(unittest.TestCase):
    def test_premultiplied_blend_keeps_colour_where_only_one_frame_covers(self) -> None:
        from PIL import Image

        tool = _load_bake_tool()
        opaque = Image.new("RGBA", (2, 1), (42, 157, 143, 255))
        empty = Image.new("RGBA", (2, 1), (0, 0, 0, 0))
        for w in (0.35, 0.70):
            r, g, b, a = tool.premultiplied_blend(opaque, empty, w).getpixel((0, 0))
            self.assertEqual((r, g, b), (42, 157, 143))
            self.assertEqual(a, int(255 * (1.0 - w) + 0.5))
            r2, g2, b2, a2 = tool.premultiplied_blend(empty, opaque, w).getpixel((0, 0))
            self.assertEqual((r2, g2, b2), (42, 157, 143))
            self.assertEqual(a2, int(255 * w + 0.5))
        self.assertEqual(tool.premultiplied_blend(empty, empty, 0.5).getpixel((0, 0)), (0, 0, 0, 0))

    def test_blend_plan_fades_the_last_two_frames_of_every_segment_including_wraparound(self) -> None:
        tool = _load_bake_tool()
        plan = tool.blend_plan()
        self.assertEqual(len(plan), 2 * len(WELCOME_SEGMENTS))
        self.assertEqual(plan[N_WELCOME_FRAMES - 2], (2, 0.35))
        self.assertEqual(plan[N_WELCOME_FRAMES - 1], (1, 0.70))
        self.assertEqual(plan[FRAMES_PER_SEGMENT - 1], (1, 0.70))
        self.assertNotIn(0, plan)


class TestAppLogo(unittest.TestCase):
    def test_hero_logo_style_validates_and_defaults_to_cpu(self) -> None:
        tool = _load_logo_tool()
        style_cpu = tool.hero_logo_style(device="cpu")
        validate_style_dict(style_cpu)
        self.assertEqual(style_cpu["render"]["device_priority"], ["CPU"])
        self.assertGreater(style_cpu["world"]["strength"], 0.7)
        style_auto = tool.hero_logo_style(device="auto")
        validate_style_dict(style_auto)
        self.assertNotIn("device_priority", style_auto["render"])
        with self.assertRaises(ValueError):
            tool.hero_logo_style(device="gpu")

    def test_composite_studio_white_icon_and_empty_guard(self) -> None:
        from PIL import Image

        tool = _load_logo_tool()
        empty = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        with self.assertRaises(ValueError):
            tool.composite_studio_white_icon(empty, size=64)

        dot = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
        dot.paste((36, 143, 143, 255), (32, 32, 96, 96))
        out = tool.composite_studio_white_icon(dot, size=128)
        self.assertEqual(out.size, (128, 128))
        self.assertEqual(out.mode, "RGBA")
        arr = np.asarray(out)
        self.assertEqual(int(arr[0, 0, 3]), 0)
        self.assertEqual(int(arr[64, 64, 3]), 255)
        # Squircle interior top margin above the 78%-scaled molecule must be clean studio white
        self.assertTrue(all(int(c) >= 240 for c in arr[6, 64, :3]))
        # Straight-alpha squircle edge must stay symmetric and free of dark double-premultiplied fringes.
        self.assertTrue(np.array_equal(arr[..., 3], arr[::-1, :, 3]))
        self.assertTrue(np.array_equal(arr[..., 3], arr[:, ::-1, 3]))
        edge = (arr[..., 3] > 0) & (arr[..., 3] < 240)
        self.assertTrue(np.any(edge))
        dark_fringe = edge & (arr[..., 0] < 40) & (arr[..., 1] < 60)
        self.assertLess(int(np.sum(dark_fringe)), 30)

    def test_repository_ships_matching_logo_png_and_ico(self) -> None:
        from PIL import Image

        tool = _load_logo_tool()
        resampling = getattr(Image, "Resampling", Image)
        assets_dir = REPO_ROOT / "atmos_studio" / "assets"
        with Image.open(assets_dir / "logo.png") as png:
            self.assertEqual(png.size, (tool.LOGO_PNG_SIZE, tool.LOGO_PNG_SIZE))
            self.assertEqual(png.mode, "RGBA")
            png_arr = np.asarray(png)
            self.assertTrue(np.array_equal(png_arr[..., 3], png_arr[::-1, :, 3]))
            self.assertTrue(np.array_equal(png_arr[..., 3], png_arr[:, ::-1, 3]))
            edge = (png_arr[..., 3] > 0) & (png_arr[..., 3] < 240)
            dark_fringe = edge & (png_arr[..., 0] < 40) & (png_arr[..., 1] < 60)
            self.assertLess(int(np.sum(dark_fringe)), 100)
            png_256 = np.asarray(png.resize((256, 256), resampling.LANCZOS).convert("RGBA"), dtype=np.float32)
        with Image.open(assets_dir / "logo.ico") as ico:
            self.assertTrue(set(tool.ICO_SIZES).issubset(set(ico.info.get("sizes", set()))))
            ico_256 = np.asarray(ico.ico.getimage((256, 256)).convert("RGBA"), dtype=np.float32)
            self.assertLess(float(np.mean(np.abs(ico_256 - png_256))), 4.0)


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestWelcomeEmblemGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _window(self, **kwargs):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, **kwargs)
        self.addCleanup(win.close)
        return win

    def test_window_shows_baked_frames_and_tests_can_opt_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "welcome"
            _write_fake_frames(root, N_WELCOME_FRAMES)
            fake = bundled_welcome_frames(root)
            with mock.patch("atmos_studio.qt_gui.window.bundled_welcome_frames", return_value=fake):
                win = self._window()
                emblem = win.welcome_widget.emblem_box
                self.assertIs(emblem.currentWidget(), emblem.cycles_canvas)
                self.assertEqual(len(emblem.cycles_canvas.frames), N_WELCOME_FRAMES)
                emblem.set_frame_index(FRAMES_PER_SEGMENT + 3)
                self.assertEqual(emblem.cycles_canvas.frame_idx, FRAMES_PER_SEGMENT + 3)
                self.assertIsNotNone(emblem.cycles_canvas.frame_pixmap(emblem.cycles_canvas.frame_idx))
                opted_out = self._window(enable_welcome_cycles=False)
                self.assertIs(opted_out.welcome_widget.emblem_box.currentWidget(), opted_out.welcome_widget.emblem_box.gl_emblem)

    def test_software_fallback_walks_every_segment(self) -> None:
        from atmos_studio.qt_gui.ui_builders import _WelcomeEmblemWidget

        emblem = _WelcomeEmblemWidget()
        self.assertEqual(len(emblem._gl_scenes), len(WELCOME_SEGMENTS))
        self.assertEqual(emblem._finishes, GALLERY_FINISH_KEYS)
        for seg in range(len(WELCOME_SEGMENTS)):
            emblem.set_frame_index(seg * FRAMES_PER_SEGMENT)
            self.assertEqual(emblem.gl_emblem.material_finish, GALLERY_FINISH_KEYS[seg])
            self.assertFalse(emblem.gl_emblem._pixmap.isNull())

        from atmos_studio.finishes import shader_mode_id

        sig = GALLERY_FINISH_KEYS.index("atmos_signature")
        modes = [round(float(p[-1])) for p in emblem._gl_scenes[sig].atom_finish_params]
        self.assertEqual(modes, [shader_mode_id("brushed")] + [shader_mode_id("haze")] * 3)


if __name__ == "__main__":
    unittest.main()
