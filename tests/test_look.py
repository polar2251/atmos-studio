"""Unit tests for headless semantic visual inspection (atmos_studio.core.look & `atmos look`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

from atmos_studio.convert import convert_file
from atmos_studio.core.look import build_auto_style, run_look, write_live_sync_trigger
from atmos_studio.core.schema import validate_file

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


class TestSemanticLook(unittest.TestCase):
    def test_look_2x2_clean_structure_and_schema_roundtrip(self) -> None:
        src = EXAMPLES_DIR / "co_on_pt111.vasp"
        with tempfile.TemporaryDirectory(prefix="atmos_look_clean_") as td:
            td_p = Path(td)
            out_png = td_p / "look.png"
            out_style = td_p / "out.style.json"
            out_view = td_p / "out.view.json"
            res = run_look(
                src,
                out_png=out_png,
                auto_style=True,
                check=True,
                layout="2x2",
                size=768,
                save_style=out_style,
                save_view=out_view,
            )
            self.assertTrue(out_png.is_file())
            self.assertTrue(out_style.is_file())
            self.assertTrue(out_view.is_file())
            self.assertEqual(res["size"], [768, 768])
            self.assertEqual(res["system_class"], "slab_adsorbate")
            self.assertEqual(res["diagnostics"]["status"], "ok")
            self.assertIn("atmos render", res["recommended_render_cmd"])

            # Verify PNG is non-empty and exact dimensions
            with Image.open(out_png) as im:
                self.assertEqual(im.size, (768, 768))
                arr = np.asarray(im, dtype=np.uint8)
                self.assertGreater(float(np.std(arr)), 10.0)

            # Verify saved style & view pass strict v1.0 schema validation
            validate_file(out_style, kind="style", upgrade=False)
            validate_file(out_view, kind="view", upgrade=False)

    def test_look_paints_crimson_clash_and_amber_vacuum_markers(self) -> None:
        """Defective slab with intra-cell clash + thin vacuum must paint crimson and amber pixels."""
        src = EXAMPLES_DIR / "co_on_pt111.vasp"
        with tempfile.TemporaryDirectory(prefix="atmos_look_defect_") as td:
            td_p = Path(td)
            neutral = convert_file(src, td_p / "base.json")
            pos = np.asarray(neutral["positions"], dtype=np.float64)
            # Introduce 0.80 A clash + thin vacuum (~6.2 A)
            pos[1] = pos[0] + np.array([0.80, 0.0, 0.0])
            z_span = float(np.max(pos[:, 2]) - np.min(pos[:, 2]))
            cell = np.asarray(neutral["cell"], dtype=np.float64)
            cell[2] = np.array([0.0, 0.0, z_span + 6.2])
            neutral["positions"] = pos.tolist()
            neutral["cell"] = cell.tolist()
            bad_json = td_p / "bad_slab.json"
            bad_json.write_text(json.dumps(neutral), encoding="utf-8")

            out_png = td_p / "defect_look.png"
            res = run_look(bad_json, out_png=out_png, auto_style=True, check=True, layout="2x2", size=768)
            self.assertEqual(res["diagnostics"]["status"], "error")
            codes = {it["code"] for it in res["diagnostics"]["issues"]}
            self.assertIn("CLASH", codes)
            self.assertIn("VACUUM_THIN", codes)

            with Image.open(out_png) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.int16)
            # Check crimson error marker pixels (#E04F5F -> R>200, G<100, B<120) appear in the tiles (above banner)
            tiles = arr[:-36, :, :]
            crimson_px = np.sum((tiles[:, :, 0] > 190) & (tiles[:, :, 1] < 105) & (tiles[:, :, 2] < 120))
            amber_px = np.sum((tiles[:, :, 0] > 195) & (tiles[:, :, 1] > 125) & (tiles[:, :, 1] < 190) & (tiles[:, :, 2] < 80))
            self.assertGreater(int(crimson_px), 80, "Expected crimson clash ring/label pixels on contact sheet")
            self.assertGreater(int(amber_px), 40, "Expected amber vacuum bracket pixels on Side panel")

    def test_look_single_layout_and_cli_json(self) -> None:
        src = EXAMPLES_DIR / "04_perovskite_BaTiO3_2x2x2.cif"
        with tempfile.TemporaryDirectory(prefix="atmos_look_cli_") as td:
            out_png = Path(td) / "bto_single.png"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atmos_studio.cli",
                    "look",
                    str(src),
                    "--layout",
                    "single",
                    "--view",
                    "iso",
                    "--size",
                    "512",
                    "--json",
                    "-o",
                    str(out_png),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
            data = json.loads(proc.stdout.strip())
            self.assertEqual(data["layout"], "single")
            self.assertEqual(data["size"], [512, 512])
            self.assertEqual(data["system_class"], "oxide_crystal")
            self.assertEqual(data["diagnostics"]["status"], "ok")
            self.assertTrue(out_png.is_file())

    def test_inspect_check_cli_flag(self) -> None:
        src = EXAMPLES_DIR / "co_on_pt111.vasp"
        proc = subprocess.run(
            [sys.executable, "-m", "atmos_studio.cli", "inspect", str(src), "--check", "--json"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
        data = json.loads(proc.stdout)
        self.assertIn("diagnostics", data)
        self.assertEqual(data["diagnostics"]["status"], "ok")

    def test_build_auto_style_all_classes_strict_valid(self) -> None:
        dummy = {"symbols": ["Pt", "C", "O"], "positions": [[0, 0, 0], [0, 0, 2], [0, 0, 3]], "has_cell": False}
        for cls in ("slab_adsorbate", "slab", "oxide_crystal", "bulk_crystal", "molecule", "volumetric"):
            st = build_auto_style(dummy, cls)
            self.assertEqual(st["schema_version"], "1.0")

    def test_write_live_sync_trigger_atomic(self) -> None:
        src = EXAMPLES_DIR / "co_on_pt111.vasp"
        with tempfile.TemporaryDirectory(prefix="atmos_sync_test_") as td:
            target = Path(td) / "live_sync.json"
            p = write_live_sync_trigger(src, target_path=target)
            self.assertEqual(p, target.resolve())
            self.assertTrue(p.is_file())
            data = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(Path(data["input"]), src.resolve())

    def test_look_volumetric_cube_and_json_frame_list(self) -> None:
        cube = EXAMPLES_DIR / "dilab_specimens" / "04_co_pt111_chgdiff" / "04_co_pt111_chgdiff.cube"
        with tempfile.TemporaryDirectory(prefix="atmos_look_vol_") as td:
            td_p = Path(td)
            out_png = td_p / "vol_look.png"
            out_style = td_p / "vol.style.json"
            res = run_look(cube, out_png=out_png, save_style=out_style, size=512)
            self.assertEqual(res["system_class"], "volumetric")
            self.assertTrue(out_png.is_file())
            validate_file(out_style, kind="style", upgrade=False)
            st = json.loads(out_style.read_text(encoding="utf-8"))
            self.assertTrue(st["isosurfaces"][0].get("file"))

            # JSON trajectory list root handling
            traj_list = [
                {"symbols": ["H", "H"], "positions": [[0, 0, 0], [0, 0, 0.74]], "has_cell": False},
                {"symbols": ["H", "H"], "positions": [[0, 0, 0], [0, 0, 0.78]], "has_cell": False},
            ]
            tjson = td_p / "traj.json"
            tjson.write_text(json.dumps(traj_list), encoding="utf-8")
            res2 = run_look(tjson, out_png=td_p / "traj.png", index=1, size=512)
            self.assertEqual(res2["diagnostics"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()
