"""Welcome emblem: finish cycle spec, baked Cycles frames, and the GUI hand-off to those frames."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from atmos_studio.core.schema import validate_style_dict
from atmos_studio.finishes import GALLERY_FINISH_KEYS, identify_finish_from_material
from atmos_studio.qt_gui import HAS_PYSIDE6
from atmos_studio.welcome_emblem import (
    FRAME_NAME,
    FRAMES_PER_SEGMENT,
    N_WELCOME_FRAMES,
    WELCOME_SEGMENTS,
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
        self.assertEqual(structure["symbols"], ["Si", "O", "C", "N"])
        self.assertEqual(len(styles), len(WELCOME_SEGMENTS))
        for (finish, rep), style in zip(WELCOME_SEGMENTS, styles):
            validate_style_dict(style)
            self.assertEqual(identify_finish_from_material(style["material"]), finish)
            self.assertEqual(style["elements"]["colors"]["Si"], "#2A9D8F")
            if rep == "vdw":
                self.assertFalse(style["bonds"]["enabled"])
            else:
                self.assertTrue(style["bonds"]["enabled"])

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
        self.assertEqual(len(bundled_welcome_frames()), N_WELCOME_FRAMES, f"run tools/render_welcome_emblem.py ({welcome_asset_dir()})")

    def test_signature_segment_draws_the_central_si_as_brushed_metal(self) -> None:
        structures = welcome_segment_structures()
        self.assertEqual(len(structures), len(WELCOME_SEGMENTS))
        for (finish, _rep), structure in zip(WELCOME_SEGMENTS, structures):
            if finish == "atmos_signature":
                self.assertEqual(structure.get("atom_materials"), {"0": "atmos_brushed"})
            else:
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
        modes = [int(round(float(p[-1]))) for p in emblem._gl_scenes[sig].atom_finish_params]
        self.assertEqual(modes, [shader_mode_id("brushed")] + [shader_mode_id("haze")] * 3)


if __name__ == "__main__":
    unittest.main()
