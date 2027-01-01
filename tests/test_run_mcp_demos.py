"""Unit tests for paper/run_mcp_demos.py GPU preflight, atomic snapshot/restore, and median selection."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_demo_runner():
    spec = importlib.util.spec_from_file_location("run_mcp_demos", REPO_ROOT / "paper" / "run_mcp_demos.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_fake_outputs(out_dir: Path, tag: str) -> None:
    (out_dir / "artifacts").mkdir(parents=True, exist_ok=True)
    for fname in ("session_li2mno3.jsonl", "session_co_pt111.jsonl"):
        (out_dir / fname).write_text(f"{tag}:{fname}\n", encoding="utf-8")
    for fname in (
        "li2mno3_before.png",
        "li2mno3_after.png",
        "li2mno3_refined.style.json",
        "li2mno3_refined.view.json",
        "co_pt111_before.png",
        "co_pt111_after.png",
        "co_pt111_refined.style.json",
        "co_pt111_refined.view.json",
    ):
        (out_dir / "artifacts" / fname).write_text(f"{tag}:{fname}", encoding="utf-8")


class TestRunMcpDemos(unittest.TestCase):
    def test_probe_gpu_state_handles_decimal_multi_gpu_errors_and_timeouts(self) -> None:
        mod = _load_demo_runner()

        with (
            mock.patch.object(mod.shutil, "which", return_value="nvidia-smi"),
            mock.patch.object(
                mod.subprocess,
                "run",
                return_value=mock.Mock(returncode=0, stdout="GPU0, 4.0, 1200, 16303\nGPU1, 15.9, 8000, 16303\n", stderr=""),
            ),
        ):
            st = mod._probe_gpu_state()
        self.assertTrue(st["available"])
        self.assertEqual(st["gpu_util_pct"], 15.9)
        self.assertEqual(st["name"], "GPU1")

        with (
            mock.patch.object(mod.shutil, "which", return_value="nvidia-smi"),
            mock.patch.object(mod.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="GPU0, [N/A], 100, 1000\n", stderr="")),
        ):
            st_na = mod._probe_gpu_state()
        self.assertFalse(st_na["available"])
        self.assertTrue(st_na["smi_found"])
        self.assertIn("error", st_na)

        with (
            mock.patch.object(mod.shutil, "which", return_value="nvidia-smi"),
            mock.patch.object(mod.subprocess, "run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 5.0)),
        ):
            st_to = mod._probe_gpu_state()
        self.assertFalse(st_to["available"])
        self.assertIn("TimeoutExpired", st_to["error"])

    def test_main_fails_closed_on_gpu_busy_or_probe_failure(self) -> None:
        mod = _load_demo_runner()
        with tempfile.TemporaryDirectory() as td:
            with (
                mock.patch.object(
                    mod,
                    "_probe_gpu_state",
                    return_value={"available": True, "smi_found": True, "gpu_util_pct": 15.4, "vram_used_mib": 1000, "vram_total_mib": 16000},
                ),
                self.assertRaises(RuntimeError),
            ):
                mod.main(["--out-dir", td, "--fig-dir", td, "--repeats", "1", "--max-gpu-util", "15"])

            with (
                mock.patch.object(mod, "_probe_gpu_state", return_value={"available": False, "smi_found": True, "error": "rc=1"}),
                self.assertRaises(RuntimeError),
            ):
                mod.main(["--out-dir", td, "--fig-dir", td, "--repeats", "1", "--max-gpu-util", "15"])

            with self.assertRaises(ValueError):
                mod.main(["--out-dir", td, "--fig-dir", td, "--repeats", "1", "--max-gpu-util", "-5"])

    def test_snapshot_restore_and_median_selection_restores_median_artifacts(self) -> None:
        mod = _load_demo_runner()
        # Repeat timings: run1=2500 (median), run2=3500 (slowest), run3=1500 (fastest, left on disk last)
        li_ms = [1500.0, 2100.0, 900.0]
        co_ms = [1000.0, 1400.0, 600.0]
        counter = {"li": 0, "co": 0}

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            fig_dir = Path(td) / "fig"
            fig_dir.mkdir()
            (out_dir / "artifacts").mkdir(parents=True)
            (out_dir / "artifacts" / "stray.tmp").write_text("stale", encoding="utf-8")

            def _fake_li(od: Path, **_kw):
                idx = counter["li"]
                counter["li"] += 1
                _write_fake_outputs(od, f"run{idx + 1}")
                return {"case": "li2mno3_c2m", "timings_ms": {"render_after_ms": li_ms[idx]}}

            def _fake_co(od: Path, **_kw):
                idx = counter["co"]
                counter["co"] += 1
                return {"case": "co_pt111_chgdiff", "timings_ms": {"render_after_ms": co_ms[idx]}}

            def _fake_compose(li_s, co_s, fd: Path):
                # Compose must see restored run1 (median) artifacts, not run3.
                self.assertEqual((out_dir / "artifacts" / "li2mno3_after.png").read_text(encoding="utf-8"), "run1:li2mno3_after.png")
                self.assertFalse((out_dir / "artifacts" / "stray.tmp").exists())
                return fd / "fig5_mcp_demo.pdf", fd / "fig5_mcp_demo.png"

            with (
                mock.patch.object(mod, "_probe_gpu_state", return_value={"available": True, "smi_found": True, "gpu_util_pct": 1.0, "vram_used_mib": 1500, "vram_total_mib": 16303}),
                mock.patch.object(mod, "run_li2mno3_session", side_effect=_fake_li),
                mock.patch.object(mod, "run_co_pt111_session", side_effect=_fake_co),
                mock.patch.object(mod, "compose_mcp_demo_figure", side_effect=_fake_compose),
            ):
                rc = mod.main(["--out-dir", str(out_dir), "--fig-dir", str(fig_dir), "--repeats", "3"])

            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "demo_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["repeats_count"], 3)
            self.assertEqual(summary["selected_repeat"], 1)
            self.assertEqual(len(summary["repeat_runs"]), 3)
            self.assertEqual((out_dir / "session_li2mno3.jsonl").read_text(encoding="utf-8"), "run1:session_li2mno3.jsonl\n")
            self.assertEqual((out_dir / "artifacts" / "co_pt111_after.png").read_text(encoding="utf-8"), "run1:co_pt111_after.png")


if __name__ == "__main__":
    unittest.main()
