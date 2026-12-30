"""Offline unit tests for the ATMOS Agentic Visual-Loop Benchmark (zero network calls)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.agent_eval.generate_fixtures import generate_all_fixtures
from benchmarks.agent_eval.plot_agent_eval import plot_agent_benchmark
from benchmarks.agent_eval.run_agent_eval import (
    PROTOCOL_PATH,
    _extract_json_object,
    aggregate_results,
    grade_track_a,
    grade_track_b,
)


class TestAgentEvalOffline(unittest.TestCase):
    def test_protocol_and_opaque_fixtures_match_ground_truth(self) -> None:
        proto = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        self.assertEqual(proto["schema_version"], "1.0")
        self.assertEqual(proto["conditions"], ["blind", "imperative_raw", "atmos_visual_loop"])

        with tempfile.TemporaryDirectory(prefix="atmos_eval_fix_") as td:
            manifest = generate_all_fixtures(Path(td))
            self.assertEqual(manifest["track_a_count"], 12)
            self.assertEqual(manifest["track_b_count"], 4)
            # Verify opaque filenames (no defect words leaked in filename!)
            for item in manifest["track_a"]:
                self.assertRegex(item["id"], r"^case_\d{2}$")
                self.assertNotIn("clash", Path(item["path"]).name.lower())
                self.assertNotIn("clean", Path(item["path"]).name.lower())
                self.assertNotIn("vacuum", Path(item["path"]).name.lower())
            defects = [x for x in manifest["track_a"] if x["is_defective"]]
            cleans = [x for x in manifest["track_a"] if not x["is_defective"]]
            self.assertEqual(len(defects), 8)
            self.assertEqual(len(cleans), 4)

    def test_track_a_and_b_strict_graders(self) -> None:
        # Track A exact match
        g_ok = grade_track_a({"status": "defect", "defects": ["CLASH", "VACUUM_THIN"]}, ["CLASH", "VACUUM_THIN"])
        self.assertTrue(g_ok["parse_ok"])
        self.assertTrue(g_ok["exact_match"])
        self.assertEqual((g_ok["tp"], g_ok["fp"], g_ok["fn"]), (2, 0, 0))

        # Hallucinated code on clean control counts as FP!
        g_hal = grade_track_a({"status": "defect", "defects": ["BOGUS_CODE"]}, [])
        self.assertFalse(g_hal["exact_match"])
        self.assertTrue(g_hal["false_positive_on_clean"])
        self.assertEqual(g_hal["fp"], 1)

        # Parse failure on clean control must NOT be rewarded as clean pass!
        g_fail = grade_track_a(None, [])
        self.assertFalse(g_fail["parse_ok"])
        self.assertFalse(g_fail["exact_match"])
        self.assertTrue(g_fail["false_positive_on_clean"])

        # Strict Track B checks
        cmd = (
            "atmos render examples/co_on_pt111.vasp --atom-style vdw --bonds auto "
            "--no-cell --view side-oblique --measure 92,100=d --tilt 100,101:z=tilt -o out.png"
        )
        gb = grade_track_b(
            {"cli": cmd},
            ["atom_style_vdw", "bonds_auto", "no_cell", "has_measure_pt_c", "has_tilt_c_o"],
            meta={"c_idx": 100, "o_idx": 101, "pt_indices": list(range(100))},
        )
        self.assertTrue(gb["passed"], f"Expected pass, got: {gb}")
        self.assertEqual(gb["score"], 1.0)

        # Omitting --atom-style ball-and-stick must FAIL strict explicit check
        gb_omit = grade_track_b({"cli": "atmos render x.cif --polyhedra auto -o o.png"}, ["atom_style_ball_stick_explicit", "polyhedra_auto"])
        self.assertFalse(gb_omit["passed"])
        self.assertFalse(gb_omit["checks"]["atom_style_ball_stick_explicit"])

        # Percentage --slice-depth 50 must pass slice_z_half (same CLI semantics as 0.5)
        gb_pct = grade_track_b(
            {"cli": "atmos render x.cif --slice z --slice-depth 50 -o o.png"},
            ["slice_z_half"],
        )
        self.assertTrue(gb_pct["passed"], f"Expected --slice-depth 50 to pass: {gb_pct}")

        # 3-atom angle --measure 12,100,101 must NOT satisfy 2-atom Pt-C distance check
        gb_angle = grade_track_b(
            {"cli": "atmos render x.vasp --measure 12,100,101 -o o.png"},
            ["has_measure_pt_c"],
            meta={"c_idx": 100, "o_idx": 101, "pt_indices": list(range(100))},
        )
        self.assertFalse(gb_angle["passed"], f"3-atom angle must not pass distance check: {gb_angle}")

        # --isosurface none must NOT satisfy has_isosurface
        gb_iso_none = grade_track_b(
            {"cli": "atmos render x.cube --isosurface none -o o.png"},
            ["has_isosurface"],
        )
        self.assertFalse(gb_iso_none["passed"], f"--isosurface none must fail: {gb_iso_none}")

        self.assertEqual(_extract_json_object('Sure!\n```json\n{"status":"ok","defects":[]}\n```')["status"], "ok")
        self.assertIsNone(_extract_json_object("not json at all"))

    def test_aggregation_kill_criteria_and_plot_generation(self) -> None:
        proto = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
        trials = [
            {
                "track": "A",
                "task_id": "case_01",
                "is_defective": True,
                "model_id": "gemini-3.1-flash-lite",
                "model_tier": "lightweight",
                "condition": "atmos_visual_loop",
                "call_ok": True,
                "token_source": "gemini_api_measured",
                "elapsed_ms": 500.0,
                "tokens": {"prompt": 1300, "text_prompt": 1050, "image_prompt": 258, "output": 40, "total": 1340},
                "grade": grade_track_a({"status": "defect", "defects": ["CLASH"]}, ["CLASH"]),
            },
            {
                "track": "A",
                "task_id": "case_02",
                "is_defective": False,
                "model_id": "gemini-3.1-flash-lite",
                "model_tier": "lightweight",
                "condition": "atmos_visual_loop",
                "call_ok": True,
                "token_source": "gemini_api_measured",
                "elapsed_ms": 480.0,
                "tokens": {"prompt": 1280, "text_prompt": 1022, "image_prompt": 258, "output": 30, "total": 1310},
                "grade": grade_track_a({"status": "ok", "defects": []}, []),
            },
            {
                "track": "A",
                "task_id": "case_01",
                "is_defective": True,
                "model_id": "gemini-3.1-flash-lite",
                "model_tier": "lightweight",
                "condition": "imperative_raw",
                "call_ok": True,
                "token_source": "gemini_api_measured",
                "elapsed_ms": 900.0,
                "tokens": {"prompt": 5400, "text_prompt": 5142, "image_prompt": 258, "output": 120, "total": 5520},
                "grade": grade_track_a({"status": "ok", "defects": []}, ["CLASH"]),
            },
            {
                "track": "A",
                "task_id": "case_01",
                "is_defective": True,
                "model_id": "claude-sonnet",
                "model_tier": "frontier",
                "condition": "blind",
                "call_ok": True,
                "token_source": "claude_cli_usage",
                "elapsed_ms": 800.0,
                "tokens": {"prompt": 14000, "text_prompt": 14000, "image_prompt": 0, "output": 50, "total": 14050},
                "grade": grade_track_a({"status": "ok", "defects": []}, ["CLASH"]),
            },
            {
                "track": "B",
                "task_id": "fig_03",
                "model_id": "gemini-3.1-flash-lite",
                "model_tier": "lightweight",
                "condition": "atmos_visual_loop",
                "call_ok": True,
                "token_source": "gemini_api_measured",
                "elapsed_ms": 450.0,
                "tokens": {"prompt": 1300, "text_prompt": 1050, "image_prompt": 258, "output": 45, "total": 1345},
                "grade": grade_track_b({"cli": "atmos render x.cif --slice z --slice-depth 0.5 -o o.png"}, ["slice_z_half"]),
            },
        ]
        summary = aggregate_results(trials, [140.0, 160.0, 180.0], proto)
        self.assertEqual(summary["kill_criteria"]["overall_status"], "PASS")
        self.assertEqual(summary["kill_criteria"]["kc2_token_reduction"]["token_source"], "gemini_api_measured_only")
        self.assertGreater(summary["kill_criteria"]["kc2_token_reduction"]["median_reduction_x"], 3.0)

        with tempfile.TemporaryDirectory(prefix="atmos_eval_plot_") as td:
            res_p = Path(td) / "results.json"
            res_p.write_text(json.dumps({"summary": summary}), encoding="utf-8")
            out_png = Path(td) / "fig.png"
            out_pdf = Path(td) / "fig.pdf"
            plot_agent_benchmark(res_p, out_png, out_pdf)
            self.assertTrue(out_png.is_file() and out_png.stat().st_size > 5000)
            self.assertTrue(out_pdf.is_file() and out_pdf.stat().st_size > 2000)


if __name__ == "__main__":
    unittest.main()
