"""Phase 0 safety net, warm-vs-cold render parity, and dead-code hygiene tests."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _write_minimal_mol_json(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "symbols": ["C", "O"],
                "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.15]],
                "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                "pbc": [False, False, False],
                "has_cell": False,
                "origin": [0.0, 0.0, 0.0],
            }
        ),
        encoding="utf-8",
    )
    return path


class TestOutputFreshnessVerification(unittest.TestCase):
    """Must-Fix #2: stale/missing/empty render outputs fail and failure paths restore mtime."""

    def test_missing_and_empty_outputs_raise(self) -> None:
        from atmos_studio.cli import _prepare_output_freshness, _verify_rendered_output

        with tempfile.TemporaryDirectory(prefix="atmos_fresh_") as td:
            out_p = Path(td) / "out.png"
            pre = _prepare_output_freshness(out_p)
            self.assertIsNone(pre)
            with self.assertRaisesRegex(RuntimeError, "without creating"):
                _verify_rendered_output(out_p, pre, "Test render")

            out_p.write_bytes(b"")
            with self.assertRaisesRegex(RuntimeError, "empty output"):
                _verify_rendered_output(out_p, pre, "Test render")

    def test_stale_preexisting_output_rejected_and_mtime_restored(self) -> None:
        from atmos_studio.cli import _prepare_output_freshness, _verify_rendered_output

        with tempfile.TemporaryDirectory(prefix="atmos_fresh_stale_") as td:
            out_p = Path(td) / "stale.png"
            out_p.write_bytes(b"OLD_PNG_BYTES")
            orig_ns = out_p.stat().st_mtime_ns
            pre = _prepare_output_freshness(out_p)
            self.assertIsNotNone(pre)
            with self.assertRaisesRegex(RuntimeError, "without updating pre-existing"):
                _verify_rendered_output(out_p, pre, "Test render")
            self.assertEqual(out_p.stat().st_mtime_ns, orig_ns)

    def test_freshly_overwritten_output_passes_even_on_fast_ntfs(self) -> None:
        from atmos_studio.cli import _prepare_output_freshness, _verify_rendered_output

        with tempfile.TemporaryDirectory(prefix="atmos_fresh_ok_") as td:
            out_p = Path(td) / "ok.png"
            out_p.write_bytes(b"OLD_PNG")
            pre = _prepare_output_freshness(out_p)
            out_p.write_bytes(b"NEW_PNG_BYTES")
            _verify_rendered_output(out_p, pre, "Test render")

    def test_cmd_render_rejects_stale_zero_exit_and_restores_mtime_on_failure(self) -> None:
        from atmos_studio.cli import build_parser, cmd_render

        with tempfile.TemporaryDirectory(prefix="atmos_cmd_stale_") as td:
            td_p = Path(td)
            s_json = _write_minimal_mol_json(td_p / "mol.json")
            out_p = td_p / "out.png"
            out_p.write_bytes(b"STALE")
            orig_ns = out_p.stat().st_mtime_ns
            fake_blender = td_p / "blender.exe"
            orig_run = subprocess.run

            def _make_stub(rc: int | None = 0, exc: Exception | None = None):
                def _run(cmd, *a, **kw):
                    cmd0 = str(cmd[0]) if isinstance(cmd, (list, tuple)) and cmd else str(cmd)
                    if Path(cmd0) == fake_blender:
                        if exc is not None:
                            raise exc
                        return SimpleNamespace(returncode=rc, stdout="", stderr="")
                    return orig_run(cmd, *a, **kw)

                return _run

            args = build_parser().parse_args(["render", str(s_json), "-o", str(out_p), "--raw-rgba"])
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=fake_blender),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_make_stub(rc=0)),
                self.assertRaisesRegex(RuntimeError, "without updating pre-existing"),
            ):
                cmd_render(args)
            self.assertEqual(out_p.stat().st_mtime_ns, orig_ns)

            # Non-zero exit must also restore original mtime
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=fake_blender),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_make_stub(rc=2)),
            ):
                self.assertEqual(cmd_render(args), 2)
            self.assertEqual(out_p.stat().st_mtime_ns, orig_ns)

            # Exception mid-run must restore original mtime before re-raising
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=fake_blender),
                mock.patch(
                    "atmos_studio.cli.subprocess.run",
                    side_effect=_make_stub(exc=OSError("blender crashed")),
                ),
                self.assertRaisesRegex(OSError, "blender crashed"),
            ):
                cmd_render(args)
            self.assertEqual(out_p.stat().st_mtime_ns, orig_ns)

            # Cold MCP caller_checked path must reject stale output BEFORE _postprocess_rendered_png
            from atmos_studio.cli import (
                _prepare_output_freshness,
                _restore_output_mtime,
            )

            pre_caller = _prepare_output_freshness(out_p)
            assert pre_caller is not None
            bg_args = build_parser().parse_args(
                ["render", str(s_json), "-o", str(out_p), "--background", "white"]
            )
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "ATMOS_CALLER_CHECKED_FRESHNESS": "1",
                        "ATMOS_CALLER_SHIFTED_MTIME_NS": str(pre_caller[1]),
                    },
                ),
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=fake_blender),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_make_stub(rc=0)),
                mock.patch("atmos_studio.render.service.postprocess_rendered_png") as spy_post,
                self.assertRaisesRegex(RuntimeError, "without updating pre-existing"),
            ):
                cmd_render(bg_args)
            spy_post.assert_not_called()
            _restore_output_mtime(out_p, pre_caller)
            self.assertEqual(out_p.stat().st_mtime_ns, orig_ns)

    def test_mcp_render_warm_and_cold_restore_mtime_on_failure(self) -> None:
        from atmos_studio.mcp_server import _tool_atmos_render, _WarmMcpCyclesWorker
        from atmos_studio.render.service import WarmCyclesService

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_fail_") as td:
            td_p = Path(td)
            s_json = _write_minimal_mol_json(td_p / "mol.json")
            out_p = td_p / "out.png"
            out_p.write_bytes(b"PREV")
            orig_ns = out_p.stat().st_mtime_ns

            # Unified MCP render path (even with zoom) runs through WarmCyclesService and restores mtime on failure
            seen_reqs: list[dict] = []

            class _FailWorker:
                def render_final(self, req, on_log=None):
                    seen_reqs.append(dict(req))
                    return 1

                def stop(self):
                    pass

            class _RaiseWorker:
                def render_final(self, req, on_log=None):
                    raise RuntimeError("worker crashed")

                def stop(self):
                    pass

            svc_fail = WarmCyclesService(worker=_FailWorker())
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=td_p / "blender.exe"),
                mock.patch("atmos_studio.mcp_server._get_warm_render_worker", return_value=svc_fail),
                self.assertRaisesRegex(RuntimeError, "Warm Cycles worker failed"),
            ):
                _tool_atmos_render({"path": str(s_json), "out": str(out_p), "zoom": 1.5})
            self.assertEqual(out_p.stat().st_mtime_ns, orig_ns)
            self.assertTrue(seen_reqs and seen_reqs[0].get("caller_checked_freshness"))

            svc_raise = WarmCyclesService(worker=_RaiseWorker())
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=td_p / "blender.exe"),
                mock.patch("atmos_studio.mcp_server._get_warm_render_worker", return_value=svc_raise),
                self.assertRaisesRegex(RuntimeError, "worker crashed"),
            ):
                _tool_atmos_render({"path": str(s_json), "out": str(out_p), "zoom": 1.5})
            self.assertEqual(out_p.stat().st_mtime_ns, orig_ns)

            # Backward-compat _WarmMcpCyclesWorker wrapper also restores mtime on failure
            w = _WarmMcpCyclesWorker()
            w._worker = _FailWorker()
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=td_p / "blender.exe"),
                self.assertRaisesRegex(RuntimeError, "Warm Cycles worker failed"),
            ):
                w.render_blocking(s_json, out_p)
            self.assertEqual(out_p.stat().st_mtime_ns, orig_ns)


class TestWarmColdParity(unittest.TestCase):
    """Must-Fix #3: cold CLI cmd_render and warm MCP Cycles worker stay aligned."""

    def test_cold_cmd_render_finish_fallback_crop_z_auto_and_list_json(self) -> None:
        from atmos_studio.cli import build_parser, cmd_render
        from atmos_studio.core.composer import _auto_slab_crop_z

        with tempfile.TemporaryDirectory(prefix="atmos_parity_") as td:
            td_p = Path(td)
            frame0 = {
                "schema_version": 1,
                "symbols": ["Pt", "Pt", "Pt"],
                "positions": [[0.0, 0.0, 1.0], [1.5, 1.5, 3.0], [0.0, 1.5, 5.0]],
                "cell": [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 24.0]],
                "pbc": [True, True, True],
                "has_cell": True,
                "origin": [0.0, 0.0, 0.0],
            }
            frame1 = dict(frame0, positions=[[0.0, 0.0, 2.0], [1.5, 1.5, 4.0], [0.0, 1.5, 6.5]])
            traj_json = td_p / "traj.json"
            traj_json.write_text(json.dumps([frame0, frame1]), encoding="utf-8")

            captured_cmd: list[str] = []
            captured_style: dict = {}
            captured_struct: dict = {}

            def _fake_run(cmd, **_kw):
                captured_cmd.extend(cmd)
                captured_style.update(json.loads(Path(cmd[cmd.index("--style") + 1]).read_text(encoding="utf-8")))
                captured_struct.update(
                    json.loads(Path(cmd[cmd.index("--structure") + 1]).read_text(encoding="utf-8"))
                )
                Path(cmd[cmd.index("--out") + 1]).write_bytes(b"PNG")
                return SimpleNamespace(returncode=0)

            out_p = td_p / "out.png"
            args = build_parser().parse_args(
                ["render", str(traj_json), "--style", "clay", "--crop-z", "auto", "--raw-rgba", "-o", str(out_p)]
            )
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=td_p / "blender.exe"),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_run),
            ):
                rc = cmd_render(args)
            self.assertEqual(rc, 0)
            self.assertEqual((captured_style.get("material") or {}).get("finish"), "clay")
            self.assertAlmostEqual(captured_struct["positions"][2][2], 6.5)
            expected_cz = _auto_slab_crop_z(frame1) or (2.0, 4.0)
            got_cz = captured_cmd[captured_cmd.index("--crop-z") + 1]
            self.assertEqual(got_cz, f"{expected_cz[0]},{expected_cz[1]}")

            # Invalid --index on list-root JSON fails fast instead of silently rendering -1
            bad_args = build_parser().parse_args(
                ["render", str(traj_json), "--index", "foo", "--raw-rgba", "-o", str(out_p)]
            )
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=td_p / "blender.exe"),
                self.assertRaisesRegex(ValueError, "Invalid --index"),
            ):
                cmd_render(bad_args)

    def test_warm_worker_polyhedra_none_preserve_style_and_bond_rules_parity(self) -> None:
        from atmos_studio.mcp_server import _WarmMcpCyclesWorker

        with tempfile.TemporaryDirectory(prefix="atmos_warm_poly_") as td:
            td_p = Path(td)
            prebaked_poly = [{"center": 0, "vertices": [[1, 0, 0]], "faces": [[0, 0, 0]]}]
            struct = {
                "schema_version": 1,
                "symbols": ["Ti", "O", "O"],
                "positions": [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [0.0, 1.9, 0.0]],
                "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                "pbc": [True, True, True],
                "has_cell": True,
                "origin": [0.0, 0.0, 0.0],
                "polyhedra": prebaked_poly,
                "bond_rules": {"preset": "unified", "tolerance": 1.15},
            }
            s_path = td_p / "struct.json"
            s_path.write_text(json.dumps(struct), encoding="utf-8")
            style_poly_p = td_p / "poly.style.json"
            style_poly_p.write_text(
                json.dumps({"schema_version": "1.0", "polyhedra": {"enabled": True}}),
                encoding="utf-8",
            )
            out_p = td_p / "out.png"

            captured_payloads: list[dict] = []
            seen_bond_rules: list[object] = []

            class _FakeWorker:
                def render_final(self, req, on_log=None):
                    captured_payloads.append(json.loads(Path(req["structure"]).read_text(encoding="utf-8")))
                    Path(req["out"]).write_bytes(b"PNG")
                    return 0

                def stop(self):
                    pass

            w = _WarmMcpCyclesWorker()
            w._worker = _FakeWorker()
            with mock.patch("atmos_studio.cli.find_blender_executable", return_value=td_p / "blender.exe"):
                # ④ polyhedra='none' strips pre-baked polyhedra
                w.render_blocking(s_path, out_p, polyhedra="none")
                self.assertNotIn("polyhedra", captured_payloads[-1])

                # style mode preserves pre-baked polyhedra (matching cold cmd_render)
                w.render_blocking(s_path, out_p, style=str(style_poly_p), polyhedra="style")
                self.assertEqual(captured_payloads[-1].get("polyhedra"), prebaked_poly)

                # ⑤ polyhedra='auto' forwards BondRules.from_dict(payload['bond_rules'])
                def _spy_poly(*args, **kwargs):
                    seen_bond_rules.append(kwargs.get("bond_rules"))
                    return []

                with mock.patch("atmos_studio.viewport3d.find_coordination_polyhedra", side_effect=_spy_poly):
                    w.render_blocking(s_path, out_p, polyhedra="auto")
            self.assertEqual(len(seen_bond_rules), 1)
            self.assertIsNotNone(seen_bond_rules[0])
            self.assertEqual(getattr(seen_bond_rules[0], "preset", None), "unified")

    def test_scene_builder_cold_and_warm_cycles_settings_execute_identically(self) -> None:
        """Execute configure_render_and_world and _apply_final_cycles_settings with stubbed bpy."""
        fake_bpy = types.ModuleType("bpy")
        fake_bpy.types = SimpleNamespace(Scene=object, Object=object, Material=object)
        fake_bpy.data = SimpleNamespace(objects=[], worlds=SimpleNamespace(new=lambda _n: None))
        fake_cycles_prefs = SimpleNamespace(
            compute_device_type="NONE",
            devices=[],
            get_devices=lambda: None,
        )
        fake_bpy.context = SimpleNamespace(
            preferences=SimpleNamespace(addons={"cycles": SimpleNamespace(preferences=fake_cycles_prefs)}),
        )
        fake_mathutils = types.ModuleType("mathutils")
        fake_mathutils.Matrix = object
        fake_mathutils.Quaternion = object
        fake_mathutils.Vector = object

        spec = importlib.util.spec_from_file_location(
            "_test_sb_parity",
            str(REPO_ROOT / "atmos_studio" / "scene_builder.py"),
        )
        assert spec is not None and spec.loader is not None
        sb_mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}):
            spec.loader.exec_module(sb_mod)

            def _make_scene() -> SimpleNamespace:
                bg_in = {
                    0: SimpleNamespace(default_value=None),
                    1: SimpleNamespace(default_value=None),
                    "Color": SimpleNamespace(default_value=None),
                    "Strength": SimpleNamespace(default_value=None),
                }
                bg_node = SimpleNamespace(inputs=bg_in)
                world = SimpleNamespace(
                    use_nodes=True,
                    node_tree=SimpleNamespace(nodes={"Background": bg_node}),
                )
                return SimpleNamespace(
                    render=SimpleNamespace(
                        engine="CYCLES",
                        use_persistent_data=False,
                        film_transparent=False,
                        image_settings=SimpleNamespace(file_format="", color_mode="", color_depth=""),
                    ),
                    cycles=SimpleNamespace(
                        device="CPU",
                        samples=0,
                        use_denoising=False,
                        denoising_prefilter="",
                        use_adaptive_sampling=False,
                        adaptive_threshold=0.0,
                        filter_width=0.0,
                        max_bounces=0,
                        diffuse_bounces=0,
                        glossy_bounces=0,
                        transmission_bounces=0,
                        transparent_max_bounces=0,
                        light_sampling_threshold=0.0,
                        caustics_reflective=True,
                        caustics_refractive=True,
                        denoising_use_gpu=True,
                    ),
                    view_settings=SimpleNamespace(view_transform="", look="", exposure=0.0),
                    world=world,
                )

            cases = [
                {},
                {"dimers": {"enabled": True, "envelope": True}},
                {"polyhedra": {"enabled": True}},
                {"render": {"filter_width": 1.25, "denoising_use_gpu": True, "samples": 96}},
            ]
            keys = (
                "samples",
                "use_denoising",
                "denoising_prefilter",
                "use_adaptive_sampling",
                "adaptive_threshold",
                "filter_width",
                "max_bounces",
                "diffuse_bounces",
                "glossy_bounces",
                "transmission_bounces",
                "transparent_max_bounces",
                "light_sampling_threshold",
                "caustics_reflective",
                "caustics_refractive",
            )
            with mock.patch.object(sb_mod, "_configure_world_dome", return_value=None):
                for st in cases:
                    sc_cold = _make_scene()
                    sc_warm = _make_scene()
                    sb_mod.configure_render_and_world(sc_cold, st)
                    sb_mod._apply_final_cycles_settings(sc_warm, st)
                    for k in keys:
                        self.assertEqual(getattr(sc_cold.cycles, k), getattr(sc_warm.cycles, k), (st, k))
                    if "denoising_use_gpu" in st.get("render", {}):
                        self.assertTrue(sc_cold.cycles.denoising_use_gpu)
                        self.assertTrue(sc_warm.cycles.denoising_use_gpu)

            # Dimer envelope & polyhedra must raise transparent_max_bounces to 16
            sc_dim = _make_scene()
            sb_mod._apply_final_cycles_settings(sc_dim, {"dimers": {"enabled": True, "envelope": True}})
            self.assertEqual(sc_dim.cycles.transparent_max_bounces, 16)
            self.assertEqual(sc_dim.cycles.max_bounces, 10)

            # _find_bonds_spatial must NOT swallow RuntimeError from viewport3d._find_bonds
            with (
                mock.patch("atmos_studio.viewport3d._find_bonds", side_effect=RuntimeError("boom")),
                self.assertRaisesRegex(RuntimeError, "boom"),
            ):
                sb_mod._find_bonds_spatial(
                    ["O", "O"],
                    [SimpleNamespace(x=0.0, y=0.0, z=0.0), SimpleNamespace(x=1.4, y=0.0, z=0.0)],
                    {"enabled": True, "mode": "auto"},
                )


class TestSecurityAndErrorSurfacing(unittest.TestCase):
    """Should-Fix #5 (atomic MCP config write) and #10 (explicit error on broken structure)."""

    def test_install_mcp_uses_atomic_write_json(self) -> None:
        from atmos_studio.cli import build_parser, cmd_install_mcp
        from atmos_studio.core.patch import atomic_write_json

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_cfg_") as td:
            fake_home = Path(td)
            claude_json = fake_home / ".claude.json"
            claude_json.write_text('{"other": 1}\n', encoding="utf-8")
            args = build_parser().parse_args(["install-mcp", "--target", "claude"])
            with (
                mock.patch("pathlib.Path.home", return_value=fake_home),
                mock.patch("atmos_studio.core.patch.atomic_write_json", wraps=atomic_write_json) as spy_atomic,
            ):
                rc = cmd_install_mcp(args)
            self.assertEqual(rc, 0)
            spy_atomic.assert_called_once()
            saved = json.loads(claude_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["other"], 1)
            self.assertIn("atmos", saved["mcpServers"])

    def test_load_structure_payload_raises_on_broken_file(self) -> None:
        from atmos_studio.mcp_server import _load_structure_payload

        with tempfile.TemporaryDirectory(prefix="atmos_broken_cif_") as td:
            bad_json = Path(td) / "corrupt.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises((ValueError, OSError)):
                _load_structure_payload(bad_json)

            bad_cif = Path(td) / "corrupt.cif"
            bad_cif.write_text("data_broken\n_cell_length_a NOT_A_NUMBER\n", encoding="utf-8")
            with self.assertRaises((ValueError, RuntimeError, OSError)):
                _load_structure_payload(bad_cif)


class TestLiveSyncDirtyGuard(unittest.TestCase):
    """Must-Fix #1: Live Sync must skip dirty docs, respect failed open_path, and log poll errors."""

    def test_poll_live_sync_dirty_guard_failed_open_and_error_logging(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory(prefix="atmos_lsync_") as td:
            td_p = Path(td)
            struct_p = td_p / "new.xyz"
            struct_p.write_text("1\nH\nH 0 0 0\n", encoding="utf-8")
            trigger_p = td_p / "live_sync.json"
            trigger_p.write_text(json.dumps({"pid": os.getpid() + 99999, "input": str(struct_p)}), encoding="utf-8")

            opened: list[str] = []
            flashed: list[str] = []
            applied: list[str] = []
            open_rc = [True]

            def _fake_open(p, **_kw):
                opened.append(p)
                return open_rc[0]

            dummy = SimpleNamespace(
                _closing=False,
                _busy=False,
                _live_sync_enabled=True,
                _live_sync_mtime=0.0,
                _structure_cache={"symbols": ["Pt"]},
                doc=SimpleNamespace(dirty=True),
                open_path=_fake_open,
                _flash_status=lambda msg, _ms=0: flashed.append(msg),
                _on_live_sync_external_applied=lambda name: applied.append(name),
            )

            with mock.patch("atmos_studio.core.look.live_sync_path", return_value=trigger_p):
                AtomicStudioQtWindow._poll_live_sync(dummy)
                self.assertEqual(opened, [])
                self.assertEqual(applied, [])
                self.assertTrue(any("unsaved edits" in m for m in flashed))

                # Clean doc + failed open_path (returns False) must NOT flash Live-synced
                dummy.doc.dirty = False
                dummy._live_sync_mtime = 0.0
                open_rc[0] = False
                AtomicStudioQtWindow._poll_live_sync(dummy)
                self.assertEqual(opened, [str(struct_p)])
                self.assertEqual(applied, [])

                # Clean doc + successful open_path applies Live Sync
                dummy._live_sync_mtime = 0.0
                open_rc[0] = True
                AtomicStudioQtWindow._poll_live_sync(dummy)
                self.assertEqual(applied, ["new.xyz"])

                # Corrupt trigger JSON logs a warning instead of silent pass
                trigger_p.write_text("{bad json", encoding="utf-8")
                dummy._live_sync_mtime = 0.0
                with self.assertLogs("atmos_studio.qt_gui.window", level="WARNING") as cm:
                    AtomicStudioQtWindow._poll_live_sync(dummy)
                self.assertTrue(any("Live Sync poll failed" in line for line in cm.output))


if __name__ == "__main__":
    unittest.main()
