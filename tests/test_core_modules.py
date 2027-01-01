"""Unit tests for UI-agnostic atmos_studio.core modules."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import unittest

from atmos_studio import core


class TestCoreModules(unittest.TestCase):
    def test_core_import_is_ui_and_ase_free(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, atmos_studio.core\n"
                    "for prefix in ('tkinter', 'PySide6', 'OpenGL', 'atmos_studio.qt_gui', 'atmos_studio.gui', 'ase'):\n"
                    "    assert not any(m == prefix or m.startswith(prefix + '.') for m in sys.modules), prefix\n"
                    "print('CORE_CLEAN_OK')"
                ),
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CORE_CLEAN_OK", proc.stdout)

    def test_undo_history_lifecycle_and_dedup(self) -> None:
        h = core.UndoHistory(max_depth=3)
        self.assertFalse(h.can_undo)
        self.assertFalse(h.can_redo)
        self.assertIsNone(h.current())

        self.assertTrue(h.push({"step": 1, "nested": [10]}))
        # Consecutive duplicate ignored
        self.assertFalse(h.push({"step": 1, "nested": [10]}))
        # Mutating caller dict does not mutate stored snapshot
        d2 = {"step": 2, "nested": [20]}
        self.assertTrue(h.push(d2))
        d2["nested"].append(999)
        self.assertEqual(h.current(), {"step": 2, "nested": [20]})

        self.assertTrue(h.push({"step": 3}))
        self.assertTrue(h.push({"step": 4}))
        # Bounded at max_depth=3 (states 2, 3, 4 kept)
        self.assertEqual(len(h), 3)

        self.assertEqual(h.undo(), {"step": 3})
        self.assertEqual(h.undo(), {"step": 2, "nested": [20]})
        self.assertFalse(h.can_undo)
        self.assertTrue(h.can_redo)

        # Pushing after undo truncates forward redo branch
        self.assertTrue(h.push({"step": 99}))
        self.assertFalse(h.can_redo)
        self.assertEqual(h.current(), {"step": 99})
        self.assertEqual(h.undo(), {"step": 2, "nested": [20]})
        self.assertEqual(h.redo(), {"step": 99})

        h.clear()
        self.assertEqual(len(h), 0)
        self.assertIsNone(h.current())

    def test_journal_presets_and_embed_png_dpi(self) -> None:
        import tempfile
        from PIL import Image

        self.assertEqual(core.JOURNAL_PRESETS["Nature 1-Col (300 DPI)"], (1051, 1051, 300))
        self.assertEqual(core.JOURNAL_PRESETS["ACS 1-Col (600 DPI)"], (1950, 1950, 600))
        self.assertEqual(core.JOURNAL_PRESETS["ACS 2-Col (600 DPI)"], (4200, 2400, 600))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "out.png"
            Image.new("RGBA", (32, 32), (20, 40, 60, 255)).save(p)
            self.assertTrue(core.embed_png_dpi(p, 600))
            with Image.open(p) as im:
                dpi_x, dpi_y = im.info.get("dpi", (0, 0))
                self.assertAlmostEqual(dpi_x, 600, places=0)
                self.assertAlmostEqual(dpi_y, 600, places=0)

    def test_core_public_exports_and_all_integrity(self) -> None:
        self.assertGreater(len(core.__all__), 0)
        for sym in core.__all__:
            self.assertTrue(hasattr(core, sym), msg=f"Missing symbol in core for __all__ entry {sym}")
            self.assertIsNotNone(getattr(core, sym), msg=f"None export in core for {sym}")

        expected_shared = (
            "BlenderPreviewWorker",
            "GuiRenderConfig",
            "JOURNAL_PRESETS",
            "MATERIAL_FINISH_PRESETS",
            "UndoHistory",
            "auto_detect_adsorbate_indices",
            "build_render_cli_args",
            "compute_adsorbate_spotlight_alphas",
            "compute_atom_alphas",
            "compute_atom_radius_scales",
            "compute_depth_fade_alphas",
            "compute_preview_resolution",
            "compute_selection_measurement",
            "copy_pil_image_to_clipboard",
            "embed_png_dpi",
            "extract_input_path",
            "find_neighbor_atoms",
            "format_input_display",
            "inspect_structure_summary",
            "open_folder",
            "resolve_batch_output_paths",
            "select_path_strip_indices",
            "validate_gui_config",
        )
        for sym in expected_shared:
            self.assertIn(sym, core.__all__, msg=f"Missing {sym} from core.__all__")
            self.assertTrue(hasattr(core, sym), msg=f"Missing {sym} on atmos_studio.core")

    def test_benchmark_script_quick_mode(self) -> None:
        from benchmarks.benchmark_atmos import run_benchmarks

        res = run_benchmarks(quick=True, include_blender=False)
        self.assertEqual(res["mode"], "quick")
        self.assertIsNone(res["blender_cycles"])
        atomistic = res["atomistic_scaling"]
        self.assertEqual([r["n_atoms"] for r in atomistic], [32, 256])
        for row in atomistic:
            self.assertGreater(row["n_bonds"], 0)
            self.assertGreater(row["convert_ms"], 0.0)
            self.assertGreater(row["bonds_ms"], 0.0)
            self.assertGreater(row["viewport_scene_ms"], 0.0)
        polyhedra = res["polyhedra_scaling"]
        self.assertEqual(len(polyhedra), 1)
        self.assertEqual(polyhedra[0]["n_atoms"], 40)
        self.assertEqual(polyhedra[0]["n_polyhedra"], 8)
        self.assertGreater(polyhedra[0]["polyhedra_ms"], 0.0)

    def test_bug_report_payload_builder_and_key_redaction(self) -> None:
        self.assertEqual(core.REPORT_EMAIL, "yeol.research@gmail.com")
        payload = core.build_bug_report_payload(
            category="AI Agent / Model Issue",
            summary="Gemini 503 with key AIzaSySecretToken1234567890",
            details="Also tested sk-projSecretToken9876543210abcdef",
            diagnostics={"atmos_version": "0.1.0", "last_error": "HTTP 503"},
            include_diagnostics=True,
        )
        self.assertEqual(payload["recipient"], "yeol.research@gmail.com")
        self.assertTrue(payload["mailto_url"].startswith("mailto:yeol.research@gmail.com?"))
        self.assertIn("mail.google.com/mail/", payload["gmail_url"])
        self.assertIn("yeol.research%40gmail.com", payload["gmail_url"])
        self.assertTrue(payload["github_issue_url"].startswith("https://github.com/polar2251/atmos-studio/issues/new?"))
        self.assertNotIn("AIzaSySecretToken1234567890", payload["body"])
        self.assertNotIn("sk-projSecretToken9876543210abcdef", payload["body"])
        self.assertNotIn("AIzaSySecretToken1234567890", payload["subject"])
        self.assertIn("[REDACTED_KEY]", payload["body"])
        self.assertIn("Environment Diagnostics", payload["body"])
        self.assertIn("HTTP 503", payload["body"])

        payload_no_diag = core.build_bug_report_payload(
            category="Bug Report",
            summary="No diag test",
            details="Details",
            diagnostics={"atmos_version": "0.1.0"},
            include_diagnostics=False,
        )
        self.assertNotIn("Environment Diagnostics", payload_no_diag["body"])

    def test_structure_geometry_summary_and_annotation_cli_translation(self) -> None:
        from atmos_studio.convert import read_structure_frames

        co_vasp = Path(__file__).resolve().parent.parent / "examples" / "co_on_pt111.vasp"
        self.assertTrue(co_vasp.is_file())
        payload = read_structure_frames(co_vasp)[0]
        geom = core.summarize_structure_geometry(
            payload["symbols"],
            payload["positions"],
            payload.get("cell"),
        )
        self.assertEqual(geom["adsorbate_indices"], [100, 101])
        self.assertEqual(geom["adsorbate_elements"], ["C", "O"])
        contacts = geom["nearest_adsorbate_substrate_contacts"]
        self.assertGreaterEqual(len(contacts), 1)
        self.assertEqual(contacts[0]["substrate_idx"], 92)
        self.assertEqual(contacts[0]["adsorbate_idx"], 100)
        self.assertAlmostEqual(float(contacts[0]["distance_A"]), 1.85, delta=0.05)

        intra = geom["adsorbate_internal_bonds"]
        self.assertGreaterEqual(len(intra), 1)
        self.assertAlmostEqual(float(intra[0]["distance_A"]), 1.15, delta=0.05)
        self.assertAlmostEqual(float(intra[0]["tilt_from_z_deg"]), 0.0, delta=0.2)

        parsed = core.parse_cli_annotation_specs(
            measure_specs=["92,100=d(Pt-C)", "92,100,101", "91,92,100,101=dihed"],
            tilt_specs=["100,101:z=CO tilt"],
        )
        self.assertEqual(len(parsed), 4)
        self.assertEqual(parsed[0], {"type": "distance", "indices": [92, 100], "label": "d(Pt-C)"})
        self.assertEqual(parsed[1], {"type": "angle", "indices": [92, 100, 101]})
        self.assertEqual(parsed[2], {"type": "dihedral", "indices": [91, 92, 100, 101], "label": "dihed"})
        self.assertEqual(parsed[3], {"type": "tilt", "indices": [100, 101], "axis": "z", "label": "CO tilt"})

    def test_fast_png_phys_dpi_chunk_and_preview_worker_keys(self) -> None:
        import json
        import tempfile
        from PIL import Image
        import numpy as np

        from atmos_studio.core.config import embed_png_dpi
        from atmos_studio.core.preview_worker import BlenderPreviewWorker

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.png"
            arr = np.full((24, 24, 4), 180, dtype=np.uint8)
            Image.fromarray(arr, mode="RGBA").save(p)

            self.assertTrue(embed_png_dpi(p, 600))
            with Image.open(p) as im600:
                dpi_x, dpi_y = im600.info["dpi"]
                self.assertAlmostEqual(dpi_x, 600.0, delta=1.0)
                self.assertAlmostEqual(dpi_y, 600.0, delta=1.0)
                self.assertTrue(np.array_equal(np.asarray(im600), arr))

            # Overwriting existing pHYs chunk with 300 DPI works cleanly
            self.assertTrue(embed_png_dpi(p, 300))
            with Image.open(p) as im300:
                dpi_x, dpi_y = im300.info["dpi"]
                self.assertAlmostEqual(dpi_x, 300.0, delta=1.0)
                self.assertAlmostEqual(dpi_y, 300.0, delta=1.0)

        import io as _io

        class _FakeProc:
            def __init__(self) -> None:
                self.stdin = _io.StringIO()
                self.stdout = _io.StringIO("PREVIEW_DONE 7 out.png\n")
                self.stderr = _io.StringIO()

            def poll(self) -> None:
                return None

            def kill(self) -> None:
                pass

            def wait(self, timeout: float = 0) -> int:
                return 0

        fake_proc = _FakeProc()
        worker = BlenderPreviewWorker(on_done=lambda *_: None, on_error=lambda *_: None)
        worker._ensure_proc = lambda _exe: fake_proc  # type: ignore[method-assign]
        rc = worker.render_final(
            {
                "seq": 7,
                "blender_exe": "blender",
                "geom_key": "gk-123",
                "scene_key": "sk-123",
            }
        )
        self.assertEqual(rc, 0)
        sent_line = fake_proc.stdin.getvalue().strip()
        sent = json.loads(sent_line)
        self.assertEqual(sent["mode"], "final")
        self.assertEqual(sent["geom_key"], "gk-123")
        self.assertEqual(sent["scene_key"], "sk-123")

    def test_caption_specs_palette_cli_and_pbc_minimum_image(self) -> None:
        import numpy as np
        from atmos_studio.viewport3d import minimum_image_vector

        # 1. PBC minimum-image distance across cell boundary (x=0.2 and x=9.8 in 10 A box -> 0.400 A)
        cell = np.diag([10.0, 10.0, 10.0])
        dv = minimum_image_vector([0.2, 5.0, 5.0], [9.8, 5.0, 5.0], cell, (True, True, True))
        self.assertAlmostEqual(float(np.linalg.norm(dv)), 0.4, places=4)
        meas = core.compute_selection_measurement(
            ["O", "H"],
            [[0.2, 5.0, 5.0], [9.8, 5.0, 5.0]],
            [0, 1],
            cell_vecs=cell,
            pbc=(True, True, True),
        )
        self.assertIn("0.400 Å", meas)

        # 2. Caption specs parsing + multi-line + @pos + #color + AI CLI translation
        parsed = core.parse_cli_annotation_specs(
            caption_specs=[
                "0=Active site",
                "1,2=CO bridge\\nbond@top-right#E69F00",
            ]
        )
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0], {"type": "caption", "indices": [0], "text": "Active site"})
        self.assertEqual(
            parsed[1],
            {
                "type": "caption",
                "indices": [1, 2],
                "text": "CO bridge\nbond",
                "pos": "top-right",
                "color": "#E69F00",
            },
        )

    def test_session_progress_and_diff(self) -> None:
        import tempfile
        from pathlib import Path

        # 1. Atomic GUI session load/save + corrupt recovery
        with tempfile.TemporaryDirectory() as tmpdir:
            s_path = Path(tmpdir) / "gui_session.json"
            self.assertEqual(core.load_gui_session(s_path), {})
            payload = {"version": 1, "style": "studio", "palette": "okabe_ito", "samples": 128}
            self.assertTrue(core.save_gui_session(payload, s_path))
            self.assertEqual(core.load_gui_session(s_path), payload)
            s_path.write_text("{corrupt", encoding="utf-8")
            self.assertEqual(core.load_gui_session(s_path), {})

        # 2. Cycles Sample X/Y log progress parser
        self.assertEqual(core.parse_cycles_sample_progress("Fra:1 Mem:42M | Sample 12/64"), (12, 64))
        self.assertEqual(core.parse_cycles_sample_progress("Rendering Done | Sample 64/64"), (64, 64))
        self.assertIsNone(core.parse_cycles_sample_progress("Scene BVH build 00:00.42"))
        self.assertIsNone(core.parse_cycles_sample_progress("Sample 99/10"))

        # 3. State diff summary
        diff_txt = core.compute_state_diff_summary(
            {"style": "default", "bonds": "none", "annotations": [], "samples": 64},
            {"style": "studio", "bonds": "auto", "annotations": [{"kind": "caption"}], "samples": 128},
        )
        self.assertIn("style: default→studio", diff_txt)
        self.assertIn("bonds: none→auto", diff_txt)
        self.assertIn("annotations: 0→1", diff_txt)

    def test_zero_opacity_alpha(self) -> None:
        from atmos_studio import core

        self.assertEqual(core.compute_atom_alphas(3, {0}, 0.0, False), [0.0, 1.0, 1.0])

    def test_preview_worker_async_structure_snapshot_and_coalescing(self) -> None:
        import json
        import os
        import queue
        import tempfile
        import threading
        import time as _time
        from atmos_studio.core.preview_worker import BlenderPreviewWorker

        class _FakeStdin:
            def __init__(self, out_q: queue.Queue[str | None]) -> None:
                self._buf = ""
                self.lines: list[str] = []
                self._out_q = out_q

            def write(self, data: str) -> int:
                self._buf += data
                while "\n" in self._buf:
                    line, self._buf = self._buf.split("\n", 1)
                    if not line.strip():
                        continue
                    self.lines.append(line)
                    cmd = json.loads(line)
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
                self.stderr = _FakeStdout(queue.Queue())

            def poll(self) -> None:
                return None

            def kill(self) -> None:
                pass

            def wait(self, timeout: float = 0) -> int:
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Pre-populate 4 old structure files to test pruning keep_count=4
            for old_v in range(1, 5):
                old_p = tmp_dir / f"preview_structure_v{old_v}.json"
                old_p.write_text("{}", encoding="utf-8")
                os.utime(old_p, (1_700_000_000 + old_v, 1_700_000_000 + old_v))

            struct_path = tmp_dir / "preview_structure_v5.json"
            done_seqs: list[int] = []
            errs: list[str] = []
            ensure_entered = threading.Event()
            release_ensure = threading.Event()
            fake_proc = _FakeProc()

            worker = BlenderPreviewWorker(
                on_done=lambda seq, _p: done_seqs.append(seq),
                on_error=lambda _seq, msg: errs.append(msg),
            )

            def _blocking_ensure(_exe: str) -> _FakeProc:
                ensure_entered.set()
                release_ensure.wait(timeout=3.0)
                return fake_proc

            worker._ensure_proc = _blocking_ensure  # type: ignore[method-assign]
            try:
                # 1. Queue request 0 to block _loop inside _ensure_proc
                worker.request(
                    {
                        "action": "render",
                        "seq": 1,
                        "blender_exe": "blender",
                        "structure": str(tmp_dir / "preview_structure_v4.json"),
                        "out": str(tmp_dir / "out1.png"),
                    }
                )
                self.assertTrue(ensure_entered.wait(timeout=2.0))

                # 2. While _loop is busy, queue req 2 WITH structure_snapshot, then req 3 for SAME path WITHOUT snapshot
                snap = {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "alphas": [1.0]}
                worker.request(
                    {
                        "action": "render",
                        "seq": 2,
                        "blender_exe": "blender",
                        "structure": str(struct_path),
                        "structure_snapshot": snap,
                        "structure_token": (5, 1),
                        "structure_keep_count": 4,
                        "out": str(tmp_dir / "out2.png"),
                    }
                )
                worker.request(
                    {
                        "action": "render",
                        "seq": 3,
                        "blender_exe": "blender",
                        "structure": str(struct_path),
                        "out": str(tmp_dir / "out3.png"),
                    }
                )
                release_ensure.set()

                deadline = _time.monotonic() + 3.0
                while len(done_seqs) < 2 and _time.monotonic() < deadline:
                    _time.sleep(0.01)

                self.assertEqual(errs, [])
                self.assertIn(3, done_seqs)
                self.assertNotIn(2, done_seqs)
                self.assertTrue(struct_path.is_file())
                self.assertEqual(json.loads(struct_path.read_text(encoding="utf-8")), snap)
                self.assertEqual(list(tmp_dir.glob(".tmp_*")), [])
                self.assertEqual(len(list(tmp_dir.glob("preview_structure_v*.json"))), 4)
                self.assertFalse((tmp_dir / "preview_structure_v1.json").exists())

                sent_cmds = [json.loads(ln) for ln in fake_proc.stdin.lines]
                for sc in sent_cmds:
                    for forbidden in ("blender_exe", "structure_snapshot", "structure_token", "structure_keep_count"):
                        self.assertNotIn(forbidden, sc)
            finally:
                release_ensure.set()
                worker.stop()

    def test_preview_worker_has_structure_token_cancel_render_final_and_prepare_failure(self) -> None:
        import json
        import queue
        import tempfile
        import threading
        import time as _time
        from atmos_studio.core.preview_worker import BlenderPreviewWorker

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
                    cmd = json.loads(line)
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
                self.stderr = _FakeStdout(queue.Queue())

            def poll(self) -> None:
                return None

            def kill(self) -> None:
                pass

            def wait(self, timeout: float = 0) -> int:
                return 0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            done_seqs: list[int] = []
            errs: list[tuple[int, str]] = []
            ensure_entered = threading.Event()
            release_ensure = threading.Event()
            allow_block = True

            worker = BlenderPreviewWorker(
                on_done=lambda seq, _p: done_seqs.append(seq),
                on_error=lambda seq, msg: errs.append((seq, msg)),
            )

            def _ensure(_exe: str) -> _FakeProc:
                if allow_block:
                    ensure_entered.set()
                    release_ensure.wait(timeout=3.0)
                return _FakeProc()

            worker._ensure_proc = _ensure  # type: ignore[method-assign]
            try:
                # Block _loop inside _ensure_proc
                worker.request(
                    {
                        "action": "render",
                        "seq": 1,
                        "blender_exe": "blender",
                        "structure": str(tmp_dir / "preview_structure_v1.json"),
                        "out": str(tmp_dir / "out1.png"),
                    }
                )
                self.assertTrue(ensure_entered.wait(timeout=2.0))

                # 1. cancel_active() clears unwritten pending snapshot -> has_structure_token becomes False
                p2 = tmp_dir / "preview_structure_v2.json"
                tok2 = (2, 1)
                self.assertFalse(worker.has_structure_token(str(p2), tok2))
                worker.request(
                    {
                        "action": "render",
                        "seq": 2,
                        "blender_exe": "blender",
                        "structure": str(p2),
                        "structure_snapshot": {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]]},
                        "structure_token": tok2,
                        "out": str(tmp_dir / "out2.png"),
                    }
                )
                self.assertTrue(worker.has_structure_token(str(p2), tok2))
                worker.cancel_active()
                self.assertFalse(p2.exists())
                self.assertFalse(worker.has_structure_token(str(p2), tok2))

                # 2. Allow worker to write v2, verify has_structure_token True, and False if deleted
                allow_block = False
                release_ensure.set()
                worker.request(
                    {
                        "action": "render",
                        "seq": 3,
                        "blender_exe": "blender",
                        "structure": str(p2),
                        "structure_snapshot": {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]]},
                        "structure_token": tok2,
                        "out": str(tmp_dir / "out3.png"),
                    }
                )
                deadline = _time.monotonic() + 3.0
                while 3 not in done_seqs and _time.monotonic() < deadline:
                    _time.sleep(0.01)
                self.assertIn(3, done_seqs)
                self.assertTrue(p2.is_file())
                self.assertTrue(worker.has_structure_token(str(p2), tok2))
                p2.unlink()
                self.assertFalse(worker.has_structure_token(str(p2), tok2))

                # 3. render_final() preemption clears unwritten pending snapshot -> has_structure_token False
                ensure_entered.clear()
                release_ensure.clear()
                allow_block = True
                worker.request(
                    {
                        "action": "render",
                        "seq": 4,
                        "blender_exe": "blender",
                        "structure": str(tmp_dir / "preview_structure_v1.json"),
                        "out": str(tmp_dir / "out4.png"),
                    }
                )
                self.assertTrue(ensure_entered.wait(timeout=2.0))
                p3 = tmp_dir / "preview_structure_v3.json"
                tok3 = (3, 0)
                worker.request(
                    {
                        "action": "render",
                        "seq": 5,
                        "blender_exe": "blender",
                        "structure": str(p3),
                        "structure_snapshot": {"symbols": ["Pt"], "positions": [[0.0, 0.0, 0.0]]},
                        "structure_token": tok3,
                        "out": str(tmp_dir / "out5.png"),
                    }
                )
                self.assertTrue(worker.has_structure_token(str(p3), tok3))
                release_ensure.set()
                allow_block = False
                rc = worker.render_final(
                    {
                        "seq": 6,
                        "blender_exe": "blender",
                        "structure": str(tmp_dir / "final_struct.json"),
                        "out": str(tmp_dir / "final.png"),
                    }
                )
                self.assertEqual(rc, 0)
                self.assertFalse(p3.exists())
                self.assertFalse(worker.has_structure_token(str(p3), tok3))

                # 4. _prepare_structure_file() failure leaves has_structure_token False and cleans .tmp files
                p4 = tmp_dir / "preview_structure_v4.json"
                tok4 = (4, 0)
                errs.clear()
                worker.request(
                    {
                        "action": "render",
                        "seq": 7,
                        "blender_exe": "blender",
                        "structure": str(p4),
                        "structure_snapshot": {"bad": object()},
                        "structure_token": tok4,
                        "out": str(tmp_dir / "out7.png"),
                    }
                )
                deadline = _time.monotonic() + 3.0
                while not errs and _time.monotonic() < deadline:
                    _time.sleep(0.01)
                self.assertTrue(errs)
                self.assertFalse(p4.exists())
                self.assertFalse(worker.has_structure_token(str(p4), tok4))
                self.assertEqual(list(tmp_dir.glob(".tmp_*")), [])
            finally:
                release_ensure.set()
                worker.stop()

    def test_skill_parity_and_budget(self) -> None:
        import hashlib
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        root_skill = root / "skills" / "atmos" / "SKILL.md"
        pkg_skill = root / "atmos_studio" / "skills" / "atmos" / "SKILL.md"
        self.assertTrue(root_skill.is_file())
        self.assertTrue(pkg_skill.is_file())
        h1 = hashlib.sha256(root_skill.read_bytes()).hexdigest()
        h2 = hashlib.sha256(pkg_skill.read_bytes()).hexdigest()
        self.assertEqual(h1, h2, "Root and packaged SKILL.md must be byte-identical")
        self.assertLessEqual(root_skill.stat().st_size, 5120)

        skill_txt = root_skill.read_text(encoding="utf-8")
        for needle in (
            "atmos validate",
            '"schema_version":"1.0"',
            "atmos_look",
            "atmos_edit",
            "co_pt111_chgdiff",
        ):
            self.assertIn(needle, skill_txt)
        self.assertNotIn("In-App Studio Agent Mode", skill_txt)


if __name__ == "__main__":
    unittest.main()
