"""Phase 1 (S2) tests: unified RenderRequest/ResolvedScene IR, WarmCyclesService, and Should-Fix #4/#7/#11/#13."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CO_PT111 = REPO_ROOT / "examples" / "co_on_pt111.vasp"


def _write_cube(path: Path, peak: float) -> None:
    nx = ny = nz = 8
    origin = (0.0, 0.0, 0.0)
    step = 1.0
    lines = [
        "Synthetic cube",
        "ATMOS test",
        f"    1 {origin[0]:12.6f} {origin[1]:12.6f} {origin[2]:12.6f}",
        f"{nx:5d} {step:12.6f}     0.000000     0.000000",
        f"{ny:5d}     0.000000 {step:12.6f}     0.000000",
        f"{nz:5d}     0.000000     0.000000 {step:12.6f}",
        "    6     6.000000     4.000000     4.000000     4.000000",
    ]
    vals = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                d2 = (ix - 4) ** 2 + (iy - 4) ** 2 + (iz - 4) ** 2
                vals.append(f"{peak * np.exp(-0.4 * d2):.6e}")
    for i in range(0, len(vals), 6):
        lines.append(" ".join(vals[i : i + 6]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestUnifiedRenderService(unittest.TestCase):
    """CLI and MCP normalize into identical RenderRequest -> ResolvedScene IR."""

    def test_cli_and_mcp_resolve_scene_produce_identical_ir(self) -> None:
        from atmos_studio.cli import build_parser
        from atmos_studio.render import RenderRequest, resolve_scene

        with tempfile.TemporaryDirectory(prefix="atmos_ir_eq_") as td:
            out_p = Path(td) / "fig.png"
            cli_args = build_parser().parse_args(
                [
                    "render",
                    str(CO_PT111),
                    "-o",
                    str(out_p),
                    "--style",
                    "clay",
                    "--palette",
                    "tol_muted",
                    "--crop-z",
                    "auto",
                    "--zoom",
                    "1.25",
                    "--orbit",
                    "12",
                    "-8",
                    "--resolution",
                    "640",
                    "640",
                    "--samples",
                    "16",
                    "--legend",
                ]
            )
            req_cli = RenderRequest.from_cli_namespace(cli_args)
            req_mcp = RenderRequest.from_mcp_args(
                {
                    "path": str(CO_PT111),
                    "out": str(out_p),
                    "style": "clay",
                    "palette": "tol_muted",
                    "crop_z": "auto",
                    "zoom": 1.25,
                    "orbit": [12.0, -8.0],
                    "resolution": [640, 640],
                    "samples": 16,
                    "legend": True,
                }
            )
            ir_cli = resolve_scene(req_cli)
            ir_mcp = resolve_scene(req_mcp)

            self.assertEqual(ir_cli.payload_sha256, ir_mcp.payload_sha256)
            self.assertEqual(ir_cli.geom_key, ir_mcp.geom_key)
            self.assertEqual(ir_cli.scene_key, ir_mcp.scene_key)
            self.assertEqual(ir_cli.style, ir_mcp.style)
            self.assertEqual(ir_cli.view, ir_mcp.view)
            self.assertEqual(ir_cli.crop_z, ir_mcp.crop_z)
            self.assertEqual(ir_cli.resolution, (640, 640))
            self.assertEqual(ir_cli.samples, 16)

    def test_geom_key_invalidates_when_external_isosurface_changes(self) -> None:
        """Should-Fix #4: geom_key invalidates even when input_path is untouched and external cube changes."""
        from atmos_studio.render import RenderRequest, resolve_scene

        with tempfile.TemporaryDirectory(prefix="atmos_iso_hash_") as td:
            td_p = Path(td)
            struct_p = td_p / "host.json"
            struct_p.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "symbols": ["C"],
                        "positions": [[4.0, 4.0, 4.0]],
                        "cell": [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 8.0]],
                        "pbc": [True, True, True],
                        "has_cell": True,
                        "origin": [0.0, 0.0, 0.0],
                    }
                ),
                encoding="utf-8",
            )
            orig_struct_mtime = struct_p.stat().st_mtime_ns
            cube_p = td_p / "rho.cube"
            style_p = td_p / "iso.style.json"
            _write_cube(cube_p, peak=0.8)
            style_p.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "isosurfaces": {
                            "enabled": True,
                            "file": str(cube_p),
                            "isovalue": 0.2,
                            "stride": 1,
                        },
                    }
                ),
                encoding="utf-8",
            )
            req = RenderRequest(
                input_path=struct_p,
                out_path=td_p / "a.png",
                style=str(style_p),
                resolution=(128, 128),
                samples=4,
            )
            ir1 = resolve_scene(req)
            _write_cube(cube_p, peak=2.5)
            ir2 = resolve_scene(req)
            self.assertEqual(struct_p.stat().st_mtime_ns, orig_struct_mtime)
            self.assertNotEqual(ir1.payload_sha256, ir2.payload_sha256)
            self.assertNotEqual(ir1.geom_key, ir2.geom_key)

    def test_warm_service_stale_zero_exit_dict_view_and_nan_guards(self) -> None:
        """WarmCyclesService rejects stale 0-exit, serializes dict view.json, and rejects NaN depth/DOF."""
        from atmos_studio.render import RenderRequest, WarmCyclesService, resolve_scene

        with tempfile.TemporaryDirectory(prefix="atmos_warm_stale_dv_") as td:
            td_p = Path(td)
            out_p = td_p / "stale.png"
            out_p.write_bytes(b"OLD")
            orig_ns = out_p.stat().st_mtime_ns
            seen_view_exists: list[bool] = []

            class _SilentZeroWorker:
                def render_final(self, cmd, on_log=None):
                    seen_view_exists.append(Path(cmd["view"]).is_file())
                    return 0  # simulates silent crash without touching out_p

                def stop(self):
                    pass

            svc = WarmCyclesService(worker=_SilentZeroWorker())
            req = RenderRequest.from_mcp_args(
                {"path": str(CO_PT111), "out": str(out_p), "zoom": 1.4, "resolution": [128, 128], "samples": 4}
            )
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=td_p / "blender"),
                self.assertRaisesRegex(RuntimeError, "without updating pre-existing"),
            ):
                svc.render_request(req)
            self.assertEqual(out_p.stat().st_mtime_ns, orig_ns)
            self.assertEqual(seen_view_exists, [True])

            # Non-finite slice_depth, dof_blur, dof_fstop must raise ValueError instead of clamping
            with self.assertRaisesRegex(ValueError, "finite"):
                RenderRequest.from_mcp_args({"path": str(CO_PT111), "out": str(out_p), "slice_depth": float("nan")})
            with self.assertRaisesRegex(ValueError, "finite"):
                RenderRequest.from_mcp_args({"path": str(CO_PT111), "out": str(out_p), "dof_blur": float("nan")})
            with self.assertRaisesRegex(ValueError, "finite"):
                resolve_scene(RenderRequest(input_path=CO_PT111, out_path=out_p, slice_mode="z", slice_depth=float("nan")))
            with self.assertRaisesRegex(ValueError, "finite"):
                resolve_scene(RenderRequest(input_path=CO_PT111, out_path=out_p, dof_fstop=float("nan")))

    def test_shared_warm_service_survives_compose_cycles_without_stopping(self) -> None:
        """Composer cycles reuses the shared WarmCyclesService without stopping it between calls."""
        from PIL import Image

        from atmos_studio.core.composer import collect_panel_candidates, compose_top_side_figure
        from atmos_studio.render.service import WarmCyclesService

        with tempfile.TemporaryDirectory(prefix="atmos_shared_svc_") as td:
            td_p = Path(td)
            out_p = td_p / "ts.png"
            stop_count = [0]
            render_count = [0]

            class _FakeProcWorker:
                def render_final(self, cmd, on_log=None):
                    render_count[0] += 1
                    Image.new("RGBA", tuple(cmd["resolution"]), (40, 50, 60, 255)).save(cmd["out"])
                    return 0

                def stop(self):
                    stop_count[0] += 1

            shared = WarmCyclesService(worker=_FakeProcWorker())
            neutral = collect_panel_candidates(CO_PT111, filter_ok=False)["accepted"][0]["neutral"]
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=td_p / "blender"),
                mock.patch("atmos_studio.render.service.get_shared_cycles_service", return_value=shared),
            ):
                compose_top_side_figure(neutral, out_p, panel_size=(160, 160), engine="cycles", samples=8)
            self.assertEqual(render_count[0], 2)
            self.assertEqual(stop_count[0], 0)
            self.assertTrue(out_p.is_file())


class TestS2ShouldFixParity(unittest.TestCase):
    """Should-Fix #7 (isosurface warnings in look), #11 (CLI compose parity), #13 (layering + hill_formula)."""

    def test_look_surfaces_isosurface_load_warning(self) -> None:
        """Should-Fix #7: missing/corrupt style.isosurfaces.file emits warning in look output."""
        from atmos_studio.core.look import run_look

        with tempfile.TemporaryDirectory(prefix="atmos_iso_warn_") as td:
            td_p = Path(td)
            style_p = td_p / "bad_iso.style.json"
            style_p.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "isosurfaces": {
                            "enabled": True,
                            "file": str(td_p / "missing_chgcar.cube"),
                            "isovalue": 0.02,
                        },
                    }
                ),
                encoding="utf-8",
            )
            res = run_look(
                CO_PT111,
                out_png=td_p / "look.png",
                style_path=style_p,
                layout="single",
                size=256,
            )
            self.assertIn("warnings", res)
            self.assertTrue(any("missing_chgcar.cube" in w for w in res["warnings"]))
            self.assertTrue(any("missing_chgcar.cube" in w for w in res["diagnostics"].get("warnings", [])))

    def test_cli_compose_supports_style_preset_engine_and_samples(self) -> None:
        """Should-Fix #11: CLI compose aligns with MCP style preset/finish, --engine, and --samples."""
        from atmos_studio.cli import build_parser, cmd_compose

        with tempfile.TemporaryDirectory(prefix="atmos_cli_cmp_") as td:
            out_p = Path(td) / "ts.png"
            args = build_parser().parse_args(
                [
                    "compose",
                    str(CO_PT111),
                    "-o",
                    str(out_p),
                    "--top-side",
                    "--style",
                    "clay",
                    "--engine",
                    "cycles",
                    "--samples",
                    "24",
                ]
            )
            with mock.patch("atmos_studio.core.composer.compose_top_side_figure") as m_ts:
                m_ts.return_value = {"out_path": str(out_p), "grid": "1x2", "panel_count": 2, "engine": "cycles"}
                rc = cmd_compose(args)
            self.assertEqual(rc, 0)
            kw = m_ts.call_args.kwargs
            self.assertEqual(kw["engine"], "cycles")
            self.assertEqual(kw["samples"], 24)
            self.assertEqual((kw["style"].get("material") or {}).get("finish"), "clay")

    def test_inspect_uses_hill_formula_and_cli_never_imports_mcp_labels(self) -> None:
        """Should-Fix #13: CLI/MCP inspect use hill_formula and cli.py imports labels from core.project."""
        import io
        from contextlib import redirect_stdout

        from atmos_studio.cli import build_parser, cmd_inspect
        from atmos_studio.mcp_server import _tool_atmos_inspect

        cli_src = (REPO_ROOT / "atmos_studio" / "cli.py").read_text(encoding="utf-8")
        self.assertNotIn("from atmos_studio.mcp_server import _load_structure_labels", cli_src)

        with tempfile.TemporaryDirectory(prefix="atmos_hill_") as td:
            mol_p = Path(td) / "water_co.xyz"
            mol_p.write_text("5\nH2O+CO\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\nC 3 0 0\nO 4.13 0 0\n", encoding="utf-8")
            buf = io.StringIO()
            args = build_parser().parse_args(["inspect", str(mol_p), "--json"])
            with redirect_stdout(buf):
                rc = cmd_inspect(args)
            self.assertEqual(rc, 0)
            cli_info = json.loads(buf.getvalue())
            mcp_info = json.loads(_tool_atmos_inspect({"path": str(mol_p), "check": False})[0]["text"])
            # Hill order: C first, H second, then remaining alphabetically -> C1H2O2
            self.assertEqual(cli_info["formula"], "C1H2O2")
            self.assertEqual(mcp_info["formula"], "C1H2O2")


if __name__ == "__main__":
    unittest.main()
