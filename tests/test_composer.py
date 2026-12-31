"""Unit tests for headless locked-camera multi-panel journal figure composer."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from atmos_studio.core.composer import (
    collect_panel_candidates,
    compose_multipanel_figure,
    compose_top_side_figure,
    select_key_panels,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _make_frame(shift_x: float, clash: bool = False) -> dict:
    pos = [
        [0.0, 0.0, 0.0],
        [0.1 if clash else 1.8 + shift_x, 0.0, 0.0],
        [0.0, 1.8, 0.0],
    ]
    return {
        "symbols": ["Pt", "C", "O"],
        "positions": pos,
        "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        "pbc": [True, True, True],
        "has_cell": True,
    }


class TestComposer(unittest.TestCase):
    def test_filter_clashing_and_select_key_panels(self) -> None:
        frames = [
            _make_frame(0.0),
            _make_frame(0.3, clash=True),
            _make_frame(0.8),
            _make_frame(1.4),
            _make_frame(2.0),
            _make_frame(2.4),
        ]
        scanned = collect_panel_candidates(frames, filter_ok=True)
        self.assertEqual(len(scanned["skipped"]), 1)
        self.assertEqual(len(scanned["accepted"]), 5)

        chosen = select_key_panels(scanned["accepted"], n_panels=4)
        self.assertEqual(len(chosen), 4)
        self.assertEqual(chosen[0]["frame"], 0)
        self.assertEqual(chosen[-1]["frame"], 5)

    def test_compose_2x2_png_and_pdf_and_top_side(self) -> None:
        frames = [_make_frame(0.0), _make_frame(0.6), _make_frame(1.2), _make_frame(1.8)]
        with tempfile.TemporaryDirectory(prefix="atmos_cmp_") as td:
            out_png = Path(td) / "fig_2x2.png"
            out_pdf = Path(td) / "fig_2x2.pdf"
            out_ts = Path(td) / "fig_top_side.png"

            res_png = compose_multipanel_figure(
                frames,
                out_png,
                n_panels=4,
                grid="2x2",
                panel_size=(240, 240),
                title="Reaction Pathway",
            )
            self.assertEqual(res_png["grid"], "2x2")
            self.assertEqual(res_png["panel_count"], 4)
            self.assertTrue(out_png.is_file())
            with Image.open(out_png) as im:
                self.assertEqual(list(im.size), res_png["size"])
                self.assertGreater(im.width, 480)

            res_pdf = compose_multipanel_figure(
                frames,
                out_pdf,
                n_panels=4,
                grid="2x2",
                panel_size=(200, 200),
            )
            self.assertTrue(out_pdf.is_file() and out_pdf.stat().st_size > 1000)
            self.assertEqual(res_pdf["panel_count"], 4)

            res_ts = compose_top_side_figure(
                frames[0],
                out_ts,
                panel_size=(220, 220),
                title="Top + Side",
                radius_scale=0.8,
                show_legend=True,
                show_scale_bar=True,
                show_axes=True,
            )
            self.assertEqual(res_ts["grid"], "1x2")
            self.assertTrue(out_ts.is_file() and out_ts.stat().st_size > 1000)

            # Verify show_cell=False renders cleanly and volumetric slab .cube triggers auto z-crop
            res_ts_nocell = compose_top_side_figure(
                frames[0],
                Path(td) / "fig_ts_nocell.png",
                style={"schema_version": "1.0", "cell": {"enabled": False}},
                panel_size=(220, 220),
            )
            self.assertEqual(res_ts_nocell["panel_count"], 2)
            self.assertTrue((Path(td) / "fig_ts_nocell.png").is_file())

            from atmos_studio.core.composer import _auto_slab_crop_z

            cube_slab = {
                "symbols": ["Pt"] * 16,
                "positions": [[ix * 2.5, iy * 2.5, z] for z in (0.0, 2.3) for ix in range(4) for iy in range(2)],
                "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]],
                "pbc": [False, False, False],
                "has_cell": True,
                "volumetric": {"grid_shape": [2, 2, 2]},
            }
            self.assertEqual(_auto_slab_crop_z(cube_slab, {"system_class": "volumetric"}), (2.0, 4.0))

            # Undersized, oversized, and malformed grids must raise ValueError cleanly
            with self.assertRaises(ValueError):
                compose_multipanel_figure(frames, out_png, n_panels=4, grid="1x2")
            with self.assertRaises(ValueError):
                compose_multipanel_figure(frames, out_png, n_panels=4, grid="20x20")
            with self.assertRaises(ValueError):
                compose_multipanel_figure(frames, out_png, n_panels=4, grid="badgrid")

    def test_cli_atmos_compose_on_example_neb(self) -> None:
        neb_path = EXAMPLES_DIR / "neb_diffusion.extxyz"
        src = neb_path if neb_path.is_file() else (EXAMPLES_DIR / "co_on_pt111.vasp")
        with tempfile.TemporaryDirectory(prefix="atmos_cmp_cli_") as td:
            out_png = Path(td) / "cli_panels.png"
            args = [
                sys.executable,
                "-m",
                "atmos_studio.cli",
                "compose",
                str(src),
                "-o",
                str(out_png),
                "--json",
            ]
            if not neb_path.is_file():
                args.append("--top-side")
            proc = subprocess.run(
                args,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            meta = json.loads(proc.stdout)
            self.assertTrue(Path(meta["out_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
