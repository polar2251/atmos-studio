"""Unit and smoke tests for PR-6 falsification-driven benchmarks."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import time
import unittest

import ase.io

from atmos_studio.cli import find_blender_executable
from atmos_studio.core.isosurface import extract_isosurface_mesh
from atmos_studio.core.schema import validate_style_dict, validate_view_dict
from atmos_studio.qt_gui import HAS_PYSIDE6
from benchmarks.benchmark_atmos import (
    DEFAULT_PROTOCOL_PATH,
    _bootstrap_ratio_ci,
    _build_composite_co_pt111_assets,
    _make_mc_field,
    _tile_nonperiodic_atoms_bbox,
    build_orbit_cameras,
    compute_timing_stats,
    evaluate_kill_criteria,
    load_protocol,
    run_benchmarks,
)
from benchmarks.plot_benchmarks import plot_benchmarks


REPO_ROOT = Path(__file__).resolve().parent.parent


def _has_finite_json(obj: object) -> bool:
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(_has_finite_json(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_has_finite_json(v) for v in obj)
    return True


class TestBenchmarksProtocolAndHelpers(unittest.TestCase):
    def test_protocol_json_locked_and_complete(self) -> None:
        self.assertTrue(DEFAULT_PROTOCOL_PATH.is_file())
        proto, digest = load_protocol()
        self.assertEqual(len(digest), 64)
        self.assertEqual(proto["schema_version"], "1.0")
        kc = proto["kill_criteria"]
        self.assertEqual(kc["mc_150_cubed_max_ms"], 500.0)
        self.assertEqual(kc["cu_23328_from_neutral_max_ms"], 60.0)
        self.assertEqual(kc["cu_108k_viewport_drag_min_fps"], 30.0)
        self.assertTrue(kc["zero_nan_renders"])
        self.assertTrue(kc["non_empty_renders"])
        self.assertGreaterEqual(proto["sampling"]["warmup_runs"], 1)
        self.assertGreaterEqual(proto["sampling"]["timed_repeats"], 5)
        self.assertGreaterEqual(proto["sampling"]["suite_b_warm_repeats"], 3)
        self.assertTrue(proto["sampling"]["memory_pass_separate"])
        self.assertEqual(len(proto["orbit_sequence"]), 10)

    def test_compute_timing_stats_exact(self) -> None:
        st = compute_timing_stats([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(st["median_ms"], 30.0)
        self.assertEqual(st["q25_ms"], 20.0)
        self.assertEqual(st["q75_ms"], 40.0)
        self.assertEqual(st["iqr_ms"], 20.0)
        self.assertEqual(st["mean_ms"], 30.0)
        self.assertEqual(st["min_ms"], 10.0)
        self.assertEqual(st["max_ms"], 50.0)
        self.assertAlmostEqual(st["std_ms"], 15.811, places=3)

        ci = _bootstrap_ratio_ci([100.0, 110.0, 120.0], [20.0, 22.0, 24.0])
        self.assertIsNotNone(ci)
        assert ci is not None
        self.assertEqual(len(ci), 2)
        self.assertLessEqual(ci[0], 5.0)
        self.assertGreaterEqual(ci[1], 5.0)

        empty = compute_timing_stats([])
        self.assertEqual(empty["runs_ms"], [])
        self.assertEqual(empty["median_ms"], 0.0)

    def test_evaluate_kill_criteria_pass_and_fail(self) -> None:
        proto, _ = load_protocol()
        passing = {
            "volumetric_mc_scaling": {
                "analytic_grids": [
                    {"grid_n": 150, "field": "multi_lobe", "extract_ms": 48.0},
                    {"grid_n": 150, "field": "schwarz_p", "extract_ms": 165.0},
                ]
            },
            "atomistic_scaling": [
                {"n_atoms": 23328, "from_neutral_ms": 28.0, "bond_pack_ms": 11.0}
            ],
            "opengl_viewport_scaling": {
                "status": "ok",
                "rows": [
                    {
                        "specimen": "Cu",
                        "n_atoms": 108000,
                        "drag_lod_on": {"median_fps": 120.0},
                        "drag_lod_off": {"median_fps": 80.0},
                        "drag_render_verified": True,
                    }
                ],
            },
            "blender_cycles": {
                "status": "ok",
                "warm_daemon": {
                    "per_orbit_speedup_vs_cold": 4.2,
                    "all_renders_ok": True,
                }
            },
            "external_comparison": {
                "scenes": [
                    {
                        "id": "cu_13500",
                        "tools": {
                            "atmos_opengl": {"status": "ok", "warm_10_orbit": {"all_renders_ok": True}},
                            "ase_matplotlib": {"status": "cold_ok_warm_timed_out"},
                        },
                    }
                ]
            },
        }
        ev_pass = evaluate_kill_criteria(passing, proto)
        self.assertEqual(ev_pass["overall_status"], "PASS")

        failing = json.loads(json.dumps(passing))
        failing["volumetric_mc_scaling"]["analytic_grids"][1]["extract_ms"] = 512.0
        ev_fail = evaluate_kill_criteria(failing, proto)
        self.assertEqual(ev_fail["overall_status"], "FAIL")
        self.assertEqual(ev_fail["checks"]["mc_150_cubed_max_ms"]["status"], "FAIL")

        failing_ext = json.loads(json.dumps(passing))
        failing_ext["external_comparison"]["scenes"][0]["tools"]["atmos_opengl"] = {"status": "error"}
        ev_ext = evaluate_kill_criteria(failing_ext, proto)
        self.assertEqual(ev_ext["overall_status"], "FAIL")
        self.assertEqual(ev_ext["checks"]["zero_nan_and_non_empty_renders"]["status"], "FAIL")

        failing_gl = json.loads(json.dumps(passing))
        failing_gl["opengl_viewport_scaling"]["rows"][0]["drag_render_verified"] = False
        ev_gl = evaluate_kill_criteria(failing_gl, proto)
        self.assertEqual(ev_gl["overall_status"], "FAIL")

    def test_tile_nonperiodic_atoms_bbox_deterministic(self) -> None:
        lips_path = REPO_ROOT / "examples" / "dilab_specimens" / "02_lips_synthesis_md" / "02_lips_synthesis_md.extxyz"
        base = ase.io.read(str(lips_path))
        self.assertEqual(base.cell.rank, 0)
        tiled = _tile_nonperiodic_atoms_bbox(base, (2, 1, 1), padding=3.0)
        self.assertEqual(len(tiled), len(base) * 2)
        self.assertIn("site_label", tiled.arrays)
        self.assertEqual(len(tiled.arrays["site_label"]), len(base) * 2)

    def test_orbit_cameras_and_composite_scene_schema_valid(self) -> None:
        proto, _ = load_protocol()
        cams = build_orbit_cameras(proto, resolution=(960, 720))
        self.assertEqual(len(cams), 10)
        for cam in cams:
            self.assertEqual(len(cam["camera_dir"]), 3)
            self.assertEqual(len(cam["camera_up"]), 3)
            validate_view_dict(cam["view_dict"])

        with tempfile.TemporaryDirectory() as tmpdir:
            comp = _build_composite_co_pt111_assets(
                Path(tmpdir), proto, samples=16, resolution=(960, 720)
            )
            validate_style_dict(comp["style"])
            self.assertEqual(comp["n_atoms"], 66)
            self.assertGreater(comp["n_polyhedra"], 0)
            self.assertEqual(comp["n_isosurfaces"], 2)
            self.assertTrue(comp["has_vectors"])
            self.assertEqual(len(comp["view_paths"]), 10)

    def test_mc_150_cubed_kill_criterion_passes(self) -> None:
        for kind in ("multi_lobe", "schwarz_p"):
            grid = _make_mc_field(150, kind)
            t0 = time.perf_counter()
            mesh = extract_isosurface_mesh(grid, 0.2)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertGreater(len(mesh["faces"]), 1000)
            # Local workstation enforces protocol.json (500 ms); shared CI VMs get 2500 ms slack.
            is_ci = os.environ.get("CI", "").strip().lower() in {"1", "true", "yes"}
            mc_budget_ms = 2500.0 if is_ci else 500.0
            self.assertLessEqual(
                elapsed_ms, mc_budget_ms, f"150^3 {kind} took {elapsed_ms:.1f} ms (> {mc_budget_ms:.0f} ms)"
            )

    def test_quick_benchmark_and_plotting(self) -> None:
        res = run_benchmarks(quick=True, include_blender=False)
        self.assertEqual(res["mode"], "quick")
        self.assertIsNone(res["blender_cycles"])
        self.assertTrue(_has_finite_json(res))
        self.assertIn("volumetric_mc_scaling", res)
        self.assertIn("lips_scaling", res)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            res_p = tmp / "quick_results.json"
            res_p.write_text(json.dumps(res), encoding="utf-8")
            pdf_p, png_p = plot_benchmarks(res_p, tmp / "figs")
            self.assertTrue(pdf_p.is_file() and pdf_p.stat().st_size > 1000)
            self.assertTrue(png_p.is_file() and png_p.stat().st_size > 1000)

    def test_committed_results_files_if_present(self) -> None:
        res_p = REPO_ROOT / "benchmarks" / "results.json"
        sum_p = REPO_ROOT / "benchmarks" / "results" / "benchmark_summary.json"
        if not res_p.is_file():
            self.skipTest("benchmarks/results.json not present")
        res_data = json.loads(res_p.read_text(encoding="utf-8"))
        if "protocol_sha256" not in res_data:
            self.skipTest("Legacy pre-PR-6 results.json present prior to full run")
        self.assertEqual(res_data.get("mode"), "full")
        self.assertTrue(_has_finite_json(res_data))
        self.assertEqual(res_data.get("kill_criteria_evaluation", {}).get("overall_status"), "PASS")
        if sum_p.is_file():
            sum_data = json.loads(sum_p.read_text(encoding="utf-8"))
            self.assertEqual(sum_data.get("protocol_sha256"), res_data.get("protocol_sha256"))

    @unittest.skipUnless(
        HAS_PYSIDE6 and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen",
        "Requires native PySide6 OpenGL context",
    )
    def test_native_opengl_and_blender_availability_smoke(self) -> None:
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport

        app = QApplication.instance() or QApplication([])
        vp = AtomicGLViewport()
        vp.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        vp.resize(160, 120)
        try:
            vp.show()
            app.processEvents()
            if not vp.gl_active:
                self.skipTest("OpenGL context unavailable")
        finally:
            vp.close()
            vp.deleteLater()
            app.processEvents()

        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError as exc:
            self.skipTest(f"Blender unavailable: {exc}")
        self.assertTrue(blender_exe.is_file())


if __name__ == "__main__":
    unittest.main()
