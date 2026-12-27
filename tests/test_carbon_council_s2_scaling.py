"""S2 acceptance & scaling tests: measurements, FrameStore + scrub throttling, warm relax_worker, CLI --help."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from atmos_studio.core.frame_store import FrameStore
from atmos_studio.core.measurements import summarize_structure_geometry
from atmos_studio.core.relax_worker import RelaxWorkerError, run_constrained_scan
from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER_SCRIPT = REPO_ROOT / "atmos_studio" / "core" / "relax_worker.py"
HAS_ASE = importlib.util.find_spec("ase") is not None


def _build_pt600_h2o200_structure() -> tuple[list[str], list[list[float]], list[list[float]]]:
    """Return 600 Pt slab atoms + 200 H2O molecules (600 atoms) in a periodic 28x28x40 A cell."""
    symbols: list[str] = []
    positions: list[list[float]] = []

    # 10 x 10 x 6 Pt slab: z in [0.0, 11.5] A
    for ix in range(10):
        for iy in range(10):
            for iz in range(6):
                symbols.append("Pt")
                positions.append([ix * 2.8, iy * 2.8, iz * 2.3])

    # 200 H2O molecules: first 40 near Pt surface (contact ~2.2 A), remaining 160 bulk water above
    for m in range(200):
        gx = (m % 10) * 2.75 + 1.0
        gy = ((m // 10) % 10) * 2.75 + 1.0
        if m < 40:
            oz = 13.7 + (m // 40) * 0.1
        else:
            layer = (m - 40) // 100
            oz = 19.5 + layer * 4.5 + ((m % 5) * 0.2)
        symbols.extend(["O", "H", "H"])
        positions.append([gx, gy, oz])
        positions.append([gx + 0.76, gy, oz + 0.58])
        positions.append([gx - 0.76, gy, oz + 0.58])

    cell = [[28.0, 0.0, 0.0], [0.0, 28.0, 0.0], [0.0, 0.0, 40.0]]
    return symbols, positions, cell


def _write_large_lammps_dump(path: Path, n_frames: int = 150, n_atoms: int = 2000) -> None:
    """Write a synthetic n_frames x n_atoms LAMMPS dump file efficiently."""
    ids = np.arange(1, n_atoms + 1, dtype=np.int32)
    types = np.where((ids % 2) == 1, 1, 2)
    xs = (ids % 20) * 2.5
    ys = ((ids // 20) % 20) * 2.5
    zs = (ids // 400) * 2.5
    rows_base = "\n".join(
        f"{int(i)} {int(t)} {x:.3f} {y:.3f} {z:.3f}"
        for i, t, x, y, z in zip(ids, types, xs, ys, zs)
    )
    chunks: list[str] = []
    for f_idx in range(n_frames):
        chunks.append(
            f"ITEM: TIMESTEP\n{f_idx * 10}\n"
            f"ITEM: NUMBER OF ATOMS\n{n_atoms}\n"
            "ITEM: BOX BOUNDS pp pp pp\n"
            "0.0 52.0\n0.0 52.0\n0.0 20.0\n"
            "ITEM: ATOMS id type x y z\n"
            f"{rows_base}\n"
        )
    path.write_text("".join(chunks), encoding="utf-8")


class TestMeasurementsScaling(unittest.TestCase):
    def test_summarize_structure_geometry_600pt_200h2o_under_50ms(self) -> None:
        import atmos_studio.viewport3d  # noqa: F401 - pre-import helper outside timing

        symbols, positions, cell = _build_pt600_h2o200_structure()
        self.assertEqual(len(symbols), 1200)

        t0 = time.perf_counter()
        summary = summarize_structure_geometry(symbols, positions, cell)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(elapsed_ms, 50.0, f"summarize_structure_geometry took {elapsed_ms:.2f} ms (limit 50 ms)")
        self.assertAlmostEqual(float(summary["substrate_top_z"]), 11.5, places=3)
        self.assertEqual(summary["adsorbate_elements"], ["H", "O"])
        contacts = summary.get("nearest_adsorbate_substrate_contacts", [])
        self.assertGreater(len(contacts), 0)
        self.assertLessEqual(float(contacts[0]["distance_A"]), 3.5)
        self.assertAlmostEqual(float(contacts[0]["distance_A"]), 2.2, delta=0.4)
        bonds = summary.get("adsorbate_internal_bonds", [])
        self.assertGreater(len(bonds), 0)
        self.assertAlmostEqual(float(bonds[0]["distance_A"]), 0.96, delta=0.1)


class TestFrameStoreAndScrubScaling(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_framestore_lammps_150x2000_under_150ms(self) -> None:
        traj_path = self.tmp / "large_150x2000.lammpstrj"
        _write_large_lammps_dump(traj_path, n_frames=150, n_atoms=2000)

        t0 = time.perf_counter()
        store = FrameStore(path=traj_path, type_map={1: "Pt", 2: "O"})
        sums = store.all_frame_summaries()
        f0 = store[0]
        f_last = store[149]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(store.format, "lammps_dump")
        self.assertEqual(len(store), 150)
        self.assertEqual(len(sums), 150)
        self.assertEqual(sums[0].n_atoms, 2000)
        self.assertEqual(len(f0["symbols"]), 2000)
        self.assertEqual(len(f_last["positions"]), 2000)
        self.assertLess(elapsed_ms, 150.0, f"FrameStore 150x2000 load took {elapsed_ms:.2f} ms (limit 150 ms)")


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestGuiFrameStoreAndScrubThrottling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_s2_qt_settings_")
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

    def test_gui_framestore_load_under_150ms_and_scrub_throttling(self) -> None:
        from atmos_studio.qt_gui import scene_controller as sc_mod
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory() as td:
            traj_path = Path(td) / "gui_150x2000.lammpstrj"
            _write_large_lammps_dump(traj_path, n_frames=150, n_atoms=2000)

            win = AtomicStudioQtWindow(
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
            try:
                if hasattr(win, "entry_type_map"):
                    win.entry_type_map.setText("1:Pt,2:O")
                win.entry_input.setText(str(traj_path))
                if hasattr(win, "_inspect_debounce"):
                    win._inspect_debounce.stop()
                worker_done_t = [0.0]
                orig_emit = win._bridge.inspect_done.emit

                def _timed_emit(*args: object) -> None:
                    worker_done_t[0] = time.perf_counter()
                    orig_emit(*args)

                with mock.patch.object(win._bridge, "inspect_done", wraps=win._bridge.inspect_done) as spy_sig:
                    spy_sig.emit = _timed_emit
                    t0 = time.perf_counter()
                    win._schedule_inspect()
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        self.app.processEvents()
                        if getattr(win, "doc", None) is not None and win.doc.n_frames == 150 and win._vp_scene is not None:
                            break
                        time.sleep(0.002)
                gui_total_ms = (time.perf_counter() - t0) * 1000.0
                worker_load_ms = (worker_done_t[0] - t0) * 1000.0 if worker_done_t[0] > 0 else gui_total_ms

                self.assertEqual(win.doc.n_frames, 150)
                self.assertIsInstance(win._unit_trajectory_frames, FrameStore)
                store = win._unit_trajectory_frames
                self.assertLessEqual(store.cache_len, 2)
                self.assertFalse(win.traj_bar.isHidden())
                self.assertLess(worker_load_ms, 150.0, f"GUI FrameStore worker load took {worker_load_ms:.2f} ms (limit 150 ms)")
                self.assertLess(gui_total_ms, 1500.0, f"GUI full trajectory open took {gui_total_ms:.2f} ms")

                # Analysis summary sync + tab stash/restore must keep FrameStore lazy (no full-trajectory parse)
                win._sync_analysis_module_state(force_summaries=True)
                self.assertLessEqual(store.cache_len, 2)
                self.assertEqual(len(win._analysis_summaries_cache[1]), 150)

                other_xyz = Path(td) / "tab2.xyz"
                other_xyz.write_text("1\n\nCu 0.0 0.0 0.0\n", encoding="utf-8")
                self.assertTrue(win.open_in_new_tab(other_xyz))
                deadline_t2 = time.monotonic() + 5.0
                while time.monotonic() < deadline_t2:
                    self.app.processEvents()
                    if win._structure_cache is not None and len(win._structure_cache.get("symbols", [])) == 1:
                        break
                    time.sleep(0.01)
                self.assertEqual(len(win._structure_cache.get("symbols", [])), 1)

                self.assertTrue(win.switch_document(0))
                self.app.processEvents()
                self.assertEqual(win.doc.n_frames, 150)
                self.assertIs(win._unit_trajectory_frames, store)
                self.assertNotIsInstance(win._trajectory_frames, list)
                self.assertLessEqual(store.cache_len, 2)

                # Verify scrub throttling skips expensive polyhedra & H-bond recomputation mid-drag
                octa_traj = Path(td) / "octa_scrub.extxyz"
                frame_blocks: list[str] = []
                for k in range(3):
                    dz = 0.05 * k
                    frame_blocks.append(
                        "9\n"
                        'Lattice="14 0 0 0 14 0 0 0 14" Properties=species:S:1:pos:R:3\n'
                        f"Fe 6.0 6.0 {6.0 + dz:.3f}\n"
                        "O  8.0 6.0 6.0\n"
                        "O  4.0 6.0 6.0\n"
                        "O  6.0 8.0 6.0\n"
                        "O  6.0 4.0 6.0\n"
                        "O  6.0 6.0 8.0\n"
                        "O  6.0 6.0 4.0\n"
                        "O  10.0 6.0 6.0\n"
                        "H  9.0 6.0 6.0\n"
                    )
                octa_traj.write_text("".join(frame_blocks), encoding="utf-8")

                win.entry_input.setText(str(octa_traj))
                if hasattr(win, "entry_type_map"):
                    win.entry_type_map.setText("")
                win._schedule_inspect()
                deadline2 = time.monotonic() + 5.0
                while time.monotonic() < deadline2:
                    self.app.processEvents()
                    if len(getattr(win, "_trajectory_frames", [])) == 3 and win._vp_scene is not None and len(win._vp_scene.symbols) == 9:
                        break
                    time.sleep(0.01)
                self.assertEqual(len(win._trajectory_frames), 3)

                win.chk_polyhedra.setChecked(True)
                win.chk_hbonds.setChecked(True)
                self.app.processEvents()

                with (
                    mock.patch.object(sc_mod, "find_coordination_polyhedra", wraps=sc_mod.find_coordination_polyhedra) as spy_poly,
                    mock.patch.object(sc_mod, "find_dashed_contacts", wraps=sc_mod.find_dashed_contacts) as spy_hbond,
                ):
                    win.slider_frame.setSliderDown(True)
                    win.slider_frame.setValue(1)
                    win.slider_frame.setValue(2)
                    self.app.processEvents()
                    self.assertEqual(spy_poly.call_count, 0, "Polyhedra recomputed mid-drag during trajectory scrub")
                    self.assertEqual(spy_hbond.call_count, 0, "H-bonds recomputed mid-drag during trajectory scrub")

                    win.slider_frame.setSliderDown(False)
                    win.slider_frame.sliderReleased.emit()
                    self.app.processEvents()
                    self.assertGreaterEqual(spy_poly.call_count, 1)
                    self.assertGreaterEqual(spy_hbond.call_count, 1)
            finally:
                win.close()
                self.app.processEvents()

    def test_release_relax_worker_busy_refusal_and_idle_success(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(
            prompt_missing_blender=False,
            enable_welcome_cycles=False,
        )
        win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
        try:
            self.assertFalse(win.release_relax_worker())
            if win.btn_release_worker is not None:
                self.assertTrue(win.btn_release_worker.isHidden())

            release_calls = 0

            class _FakeDaemon:
                def is_alive(self) -> bool:
                    return True

                def release(self) -> bool:
                    nonlocal release_calls
                    release_calls += 1
                    return True

                def shutdown(self) -> None:
                    return None

            win._relax_daemon = _FakeDaemon()  # type: ignore[assignment]
            win._mol_task = {"seq": 1, "task": "relax"}
            win._sync_release_worker_btn()
            if win.btn_release_worker is not None:
                self.assertTrue(win.btn_release_worker.isHidden())
            self.assertFalse(win.release_relax_worker())
            self.assertEqual(release_calls, 0)

            win._mol_task = None
            win._sync_release_worker_btn()
            if win.btn_release_worker is not None:
                self.assertFalse(win.btn_release_worker.isHidden())
            self.assertTrue(win.release_relax_worker())
            self.assertEqual(release_calls, 1)
        finally:
            win._relax_daemon = None
            win.close()
            self.app.processEvents()


class TestWarmRelaxDaemonAndScanStreaming(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    @staticmethod
    def _send_daemon_req(proc: subprocess.Popen[bytes], payload: dict[str, object]) -> dict[str, object]:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
        proc.stdin.flush()
        while True:
            raw = proc.stdout.readline()
            if not raw:
                stderr_txt = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
                raise AssertionError(f"Daemon exited unexpectedly (rc={proc.poll()}): {stderr_txt}")
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("{"):
                continue
            msg = json.loads(line)
            if "ok" in msg:
                return msg

    @unittest.skipUnless(HAS_ASE, "ASE is not installed")
    def test_daemon_warm_reuse_under_50ms_and_shutdown(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, str(WORKER_SCRIPT), "--daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            req = {
                "command": "relax",
                "backend": "ase_emt",
                "fmax": 0.05,
                "max_steps": 10,
                "structure": {
                    "symbols": ["Cu", "Cu"],
                    "positions": [[0.0, 0.0, 0.0], [2.45, 0.0, 0.0]],
                    "uids": [1, 2],
                    "has_cell": False,
                },
            }
            rep1 = self._send_daemon_req(proc, req)
            self.assertTrue(rep1.get("ok"), rep1)

            t0 = time.perf_counter()
            rep2 = self._send_daemon_req(proc, req)
            warm_ms = (time.perf_counter() - t0) * 1000.0
            self.assertTrue(rep2.get("ok"), rep2)
            self.assertLess(warm_ms, 50.0, f"2nd warm daemon call took {warm_ms:.2f} ms (limit 50 ms)")

            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=5.0)
            self.assertEqual(proc.returncode, 0)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()

    def test_daemon_cache_invalidation_on_model_mtime_and_size(self) -> None:
        ckpt = self.tmp / "fake_mace.model"
        ckpt.write_bytes(b"v1-model-bytes")

        launcher = self.tmp / "daemon_cache_launcher.py"
        launcher.write_text(
            "import sys\n"
            "import numpy as np\n"
            "import atmos_studio.core.relax_worker as rw\n"
            "load_count = 0\n"
            "def _fake_mace_calc(opts, _atoms):\n"
            "    global load_count\n"
            "    load_count += 1\n"
            "    class _StubCalc:\n"
            "        def get_potential_energy(self, atoms=None, **_kw): return -1.0\n"
            "        def get_forces(self, atoms=None, **_kw):\n"
            "            n = len(atoms) if atoms is not None else 1\n"
            "            return np.zeros((n, 3), dtype=float)\n"
            "    return _StubCalc(), {'load_count': load_count, 'model': opts.model}\n"
            "rw._CALCULATORS['mace'] = _fake_mace_calc\n"
            f"sys.argv = [{str(WORKER_SCRIPT)!r}, '--daemon']\n"
            "sys.exit(rw._serve_daemon())\n",
            encoding="utf-8",
        )
        # If ASE is missing, skip only the calculator-backed check
        if not HAS_ASE:
            self.skipTest("ASE required for _CALCULATORS cache key test")

        proc = subprocess.Popen(
            [sys.executable, str(launcher)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            req = {
                "command": "relax",
                "backend": "mace",
                "model": f"file:{ckpt}",
                "fmax": 0.05,
                "max_steps": 5,
                "structure": {
                    "symbols": ["Cu"],
                    "positions": [[0.0, 0.0, 0.0]],
                    "uids": [1],
                    "has_cell": False,
                },
            }
            r1 = self._send_daemon_req(proc, req)
            r2 = self._send_daemon_req(proc, req)
            self.assertTrue(r1.get("ok"), r1)
            self.assertTrue(r2.get("ok"), r2)
            self.assertEqual(r1["metadata"]["load_count"], 1)
            self.assertEqual(r2["metadata"]["load_count"], 1)

            # Mutate checkpoint size & mtime -> cache must invalidate and reload
            time.sleep(0.02)
            ckpt.write_bytes(b"v2-updated-model-bytes-longer")
            r3 = self._send_daemon_req(proc, req)
            self.assertTrue(r3.get("ok"), r3)
            self.assertEqual(r3["metadata"]["load_count"], 2)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    pipe.close()

    def test_daemon_cancel_kill_and_respawn_recovery(self) -> None:
        from atmos_studio.core import relax_worker as rw

        # Verify cancel mid-flight kills the daemon subprocess and respawns cleanly on next call
        slow_stub = self.tmp / "slow_daemon_stub.py"
        slow_stub.write_text(
            "import json, os, sys, time\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    if req.get('command') == 'shutdown':\n"
            "        sys.stdout.write(json.dumps({'ok': True, 'id': req.get('id'), 'shutdown': True}) + '\\n')\n"
            "        sys.stdout.flush()\n"
            "        break\n"
            "    if req.get('sleep_s'):\n"
            "        time.sleep(float(req['sleep_s']))\n"
            "    sys.stdout.write(json.dumps({'ok': True, 'id': req.get('id'), 'pid': os.getpid(), 'seq': req.get('seq', 0)}) + '\\n')\n"
            "    sys.stdout.flush()\n",
            encoding="utf-8",
        )
        daemon = rw.RelaxWorkerDaemon()

        with mock.patch.object(rw, "_worker_script", return_value=slow_stub):
            try:
                r_fast1 = daemon.request({"command": "probe", "seq": 1}, python_exe=sys.executable, timeout_s=10.0)
                self.assertTrue(r_fast1.get("ok"))
                pid1 = r_fast1.get("pid")
                self.assertTrue(daemon.is_alive())

                cancel_ev = threading.Event()
                timer = threading.Timer(0.15, cancel_ev.set)
                timer.start()
                try:
                    with self.assertRaises(RelaxWorkerError) as cm:
                        daemon.request(
                            {"command": "probe", "sleep_s": 5.0, "seq": 2},
                            python_exe=sys.executable,
                            timeout_s=10.0,
                            cancel_event=cancel_ev,
                        )
                    self.assertEqual(cm.exception.error_kind, "cancelled")
                finally:
                    timer.cancel()

                self.assertFalse(daemon.is_alive())

                # Next call must respawn a fresh worker (different PID) and NOT read stale seq=2 output
                r_fast2 = daemon.request({"command": "probe", "seq": 3}, python_exe=sys.executable, timeout_s=10.0)
                self.assertTrue(r_fast2.get("ok"))
                self.assertEqual(r_fast2.get("seq"), 3)
                self.assertNotEqual(r_fast2.get("pid"), pid1)
            finally:
                daemon.shutdown()

    def test_incremental_1d_pes_scan_streaming(self) -> None:
        struct = {
            "symbols": ["C", "O"],
            "positions": [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
            "uids": [1, 2],
            "has_cell": False,
        }
        events: list[tuple[float, dict[str, object]]] = []
        res = run_constrained_scan(
            struct,
            constraint_kind="distance",
            atom_indices=[0, 1],
            start_value=1.1,
            end_value=1.7,
            n_steps=4,
            backend="declash",
            in_process_declash=False,
            python_exe=sys.executable,
            on_progress=lambda ev: events.append((time.perf_counter(), dict(ev))),
        )
        scan_steps = [(ts, ev) for ts, ev in events if ev.get("atmos_event") == "scan_step"]
        self.assertEqual([ev["scan_index"] for _, ev in scan_steps], [0, 1, 2, 3])
        self.assertEqual(len(res.frames_positions), 4)
        self.assertEqual(len(res.actual_values), 4)


class TestCliHelpColdStart(unittest.TestCase):
    def test_cli_help_cold_start_under_180ms_and_lazy_imports(self) -> None:
        env = dict(os.environ, PYTHONNOUSERSITE="1")
        # Warm OS page cache once so we measure Python + atmos_studio import overhead cleanly
        subprocess.run(
            [sys.executable, "-m", "atmos_studio.cli", "--help"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )

        timings: list[float] = []
        for _ in range(3):
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, "-m", "atmos_studio.cli", "--help"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            timings.append((time.perf_counter() - t0) * 1000.0)
            self.assertIn("usage: atmos", proc.stdout.lower())

        best_ms = min(timings)
        self.assertLess(best_ms, 180.0, f"CLI --help cold start best={best_ms:.1f} ms (limit 180 ms)")

        # Heavy crystallography / ASE / Qt modules must remain unimported on `atmos --help`
        lazy_proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "from atmos_studio import cli\n"
                    "try:\n"
                    "    cli.main(['--help'])\n"
                    "except SystemExit:\n"
                    "    pass\n"
                    "banned = ('atmos_studio.core.crystallography', 'ase', 'spglib', 'scipy', 'PySide6')\n"
                    "leaked = [m for m in sys.modules if any(m == b or m.startswith(b + '.') for b in banned)]\n"
                    "assert not leaked, f'Heavy modules imported on --help: {leaked}'\n"
                    "print('CLI_HELP_LAZY_OK')\n"
                ),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CLI_HELP_LAZY_OK", lazy_proc.stdout)


if __name__ == "__main__":
    unittest.main()
