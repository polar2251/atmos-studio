"""Regression tests for ATMOS Studio render quality, GUI polish, and MCP upgrades."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from atmos_studio.core.schema import validate_style_dict
from atmos_studio.mcp_server import MCP_TOOLS, _tool_atmos_compose, _tool_atmos_render

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"
CO_PT111 = EXAMPLES_DIR / "03_relax_final_CO_Pt111.vasp"

try:
    import PySide6  # noqa: F401

    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False


class TestRenderQualityAndStyles(unittest.TestCase):
    def test_builtin_styles_valid_and_default_upgraded(self) -> None:
        for name in ("default", "studio", "matte", "ball_and_stick"):
            data = json.loads((REPO_ROOT / "atmos_studio" / "styles" / f"{name}.json").read_text(encoding="utf-8"))
            validated = validate_style_dict(data)
            self.assertEqual(validated["name"], name)
            self.assertLessEqual(float(validated["cell"]["radius"]), 0.04)

        default_d = json.loads((REPO_ROOT / "atmos_studio" / "styles" / "default.json").read_text(encoding="utf-8"))
        self.assertEqual(default_d["render"]["view_transform"], "AgX")
        self.assertGreater(float(default_d["material"]["ao_factor"]), 0.0)
        self.assertIn("rim", default_d["lighting"])
        self.assertEqual(default_d["bonds"]["color_mode"], "bicolor")
        self.assertEqual(default_d["atom_mesh"]["segments"], 32)

    def test_make_material_ao_uses_ao_socket_not_color_squaring(self) -> None:
        src = (REPO_ROOT / "atmos_studio" / "scene_builder.py").read_text(encoding="utf-8")
        fn_start = src.index("def make_material(")
        fn_end = src.index("def _set_bsdf_input(")
        body = src[fn_start:fn_end]
        self.assertIn("ao_node.samples = 8", body)
        self.assertIn('ao_node.outputs["AO"]', body)
        self.assertNotIn('ao_node.outputs["Color"]', body)
        self.assertNotIn('ao_node.inputs["Color"]', body)

    def test_configure_world_dome_present(self) -> None:
        src = (REPO_ROOT / "atmos_studio" / "scene_builder.py").read_text(encoding="utf-8")
        self.assertIn("def _configure_world_dome(", src)
        self.assertGreaterEqual(src.count("_configure_world_dome("), 3)

    def test_skill_mirrors_byte_identical(self) -> None:
        a = (REPO_ROOT / "atmos_studio" / "skills" / "atmos" / "SKILL.md").read_bytes()
        b = (REPO_ROOT / "skills" / "atmos" / "SKILL.md").read_bytes()
        self.assertEqual(a, b)


class TestMcpRenderAndComposeUpgrades(unittest.TestCase):
    def test_mcp_9_tools_token_budget(self) -> None:
        self.assertEqual(len(MCP_TOOLS), 9)
        schema_str = json.dumps(MCP_TOOLS, separators=(",", ":"))
        approx_tokens = len(schema_str) / 4.0
        self.assertLess(approx_tokens, 4000.0, f"MCP_TOOLS too large: {approx_tokens:.1f} tok")
        ren_props = next(t for t in MCP_TOOLS if t["name"] == "atmos_render")["inputSchema"]["properties"]
        for key in (
            "finish",
            "palette",
            "crop_z",
            "no_cell",
            "legend",
            "zoom",
            "orbit",
            "vectors",
            "isosurface",
            "isovalue",
            "atom_color",
            "atom_material",
        ):
            self.assertIn(key, ren_props)
        cmp_props = next(t for t in MCP_TOOLS if t["name"] == "atmos_compose")["inputSchema"]["properties"]
        for key in ("style", "engine", "samples"):
            self.assertIn(key, cmp_props)

    def test_mcp_render_forwards_cli_flags_and_rejects_injection(self) -> None:
        from atmos_studio.render.resolve import resolve_scene

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_r_") as td_str:
            out_p = Path(td_str) / "out.png"
            captured_reqs: list[object] = []
            captured_resolved: list[object] = []

            class _SpyService:
                def render_request(self, req):
                    captured_reqs.append(req)
                    res = resolve_scene(req)
                    captured_resolved.append(res)
                    out_p.write_bytes(b"png")
                    return {"status": "ok", "image": str(out_p)}

            with mock.patch("atmos_studio.mcp_server._get_warm_render_worker", return_value=_SpyService()):
                _tool_atmos_render(
                    {
                        "path": str(CO_PT111),
                        "out": str(out_p),
                        "finish": "atmos_signature",
                        "palette": "tol_muted",
                        "crop_z": "auto",
                        "no_cell": True,
                        "legend": True,
                        "zoom": 1.35,
                        "orbit": [15.0, -10.0],
                        "vectors": "forces",
                        "isosurface": "none",
                        "isovalue": 0.015,
                        "atom_color": ["Pt=#CFD6E0"],
                        "atom_material": ["C=clay"],
                    }
                )
            self.assertEqual(len(captured_reqs), 1)
            req = captured_reqs[0]
            res = captured_resolved[0]
            self.assertEqual(req.finish, "atmos_signature")
            self.assertEqual(req.palette, "tol_muted")
            self.assertTrue(req.no_cell)
            self.assertTrue(req.legend)
            self.assertAlmostEqual(req.zoom, 1.35)
            self.assertEqual(req.orbit, (15.0, -10.0))
            self.assertEqual(res.style["material"].get("finish"), "atmos_signature")
            self.assertEqual(res.style["elements"]["color_palette"], "tol_muted")
            self.assertEqual(res.style["elements"]["colors"]["Pt"], "#CFD6E0")
            self.assertEqual(res.style["material"]["by_element"]["C"], "clay")
            self.assertEqual(res.style["vectors"]["mode"], "forces")
            self.assertFalse(res.style["isosurfaces"]["enabled"])
            self.assertEqual(res.crop_z, (2.0, 4.0))
            self.assertIsInstance(res.view, dict)

            with self.assertRaises(ValueError):
                _tool_atmos_render({"path": str(CO_PT111), "out": str(out_p), "palette": "--bogus"})
            with self.assertRaises(ValueError):
                _tool_atmos_render({"path": str(CO_PT111), "out": str(out_p), "finish": "nonexistent_finish_xyz"})
            with self.assertRaises(ValueError):
                _tool_atmos_render({"path": str(CO_PT111), "out": str(out_p), "atom_color": ["bad_spec"]})

    def test_warm_render_blocking_crop_z_legend_palette(self) -> None:
        from PIL import Image
        from atmos_studio.elements import resolve_element_color
        from atmos_studio.mcp_server import _WarmMcpCyclesWorker

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_warm_") as td_str:
            out_p = Path(td_str) / "warm.png"
            captured_style: dict[str, object] = {}
            captured_payload: dict[str, object] = {}

            class _FakeProcWorker:
                def render_final(self, payload, on_log=None):
                    captured_payload.update(payload)
                    st_data = json.loads(Path(payload["style"]).read_text(encoding="utf-8"))
                    captured_style.update(st_data)
                    Image.new("RGBA", (64, 64), (120, 140, 160, 255)).save(payload["out"])
                    return 0

                def stop(self):
                    pass

            w = _WarmMcpCyclesWorker()
            w._worker = _FakeProcWorker()  # type: ignore[assignment]
            with mock.patch("atmos_studio.cli.find_blender_executable", return_value=Path("blender")):
                w.render_blocking(
                    CO_PT111,
                    out_p,
                    style="default",
                    finish="atmos_signature",
                    palette="tol_muted",
                    crop_z="auto",
                    legend=True,
                    resolution=[64, 64],
                    samples=8,
                )
            self.assertTrue(out_p.is_file())
            self.assertEqual(resolve_element_color("O", captured_style), "#CC6677")
            self.assertNotIn("colors", captured_style.get("elements", {}))
            self.assertEqual(captured_payload.get("crop_z"), [2.0, 4.0])

            # Single-value crop_z accepted and NaN rejected
            with mock.patch("atmos_studio.cli.find_blender_executable", return_value=Path("blender")):
                w.render_blocking(CO_PT111, out_p, crop_z="2.0", resolution=[64, 64], samples=4)
                self.assertEqual(captured_payload.get("crop_z"), [2.0, 2.0])
                with self.assertRaises(ValueError):
                    w.render_blocking(CO_PT111, out_p, crop_z="nan,inf", resolution=[64, 64], samples=4)

    def test_compose_top_side_cycles_path_and_style_samples_default(self) -> None:
        from PIL import Image
        from atmos_studio.core.composer import collect_panel_candidates, compose_top_side_figure

        with tempfile.TemporaryDirectory(prefix="atmos_cmp_cyc_") as td_str:
            out_p = Path(td_str) / "ts.png"
            calls: list[dict[str, object]] = []

            class _FakeWorker:
                def render_final(self, payload, on_log=None):
                    calls.append(dict(payload))
                    Image.new("RGBA", (payload["resolution"][0], payload["resolution"][1]), (80, 90, 100, 255)).save(payload["out"])
                    return 0

                def stop(self):
                    pass

            neutral = collect_panel_candidates(CO_PT111, filter_ok=False)["accepted"][0]["neutral"]
            with mock.patch("atmos_studio.core.composer._open_compose_cycles_worker", return_value=(_FakeWorker(), "blender")):
                res = compose_top_side_figure(
                    neutral,
                    out_p,
                    panel_size=(160, 160),
                    engine="cycles",
                    samples=16,
                )
            self.assertEqual(res["engine"], "cycles")
            self.assertEqual(len(calls), 2)
            self.assertTrue(out_p.is_file())

            # _tool_atmos_compose inherits style.render.samples when samples omitted
            with mock.patch("atmos_studio.mcp_server.compose_top_side_figure") as m_ts:
                m_ts.return_value = {"out_path": str(out_p), "engine": "cycles", "panel_count": 2}
                _tool_atmos_compose({"source": str(CO_PT111), "out": str(out_p), "top_side": True, "style": "studio", "engine": "cycles"})
                self.assertEqual(m_ts.call_args.kwargs["samples"], 64)

            # Reusing shared WarmCyclesService across differing styles invalidates geom_key & scene_key
            from atmos_studio.render.resolve import resolve_style_spec
            from atmos_studio.render.service import WarmCyclesService

            shared_cmds: list[dict[str, object]] = []
            stop_calls = [0]

            class _SharedFakeWorker:
                def render_final(self, payload, on_log=None):
                    shared_cmds.append(dict(payload))
                    Image.new("RGBA", tuple(payload["resolution"]), (70, 80, 90, 255)).save(payload["out"])
                    return 0

                def stop(self):
                    stop_calls[0] += 1

            shared_svc = WarmCyclesService(worker=_SharedFakeWorker())
            st_default, _, _ = resolve_style_spec("default")
            st_clay, _, _ = resolve_style_spec("clay")
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=Path("blender")),
                mock.patch("atmos_studio.render.service.get_shared_cycles_service", return_value=shared_svc),
            ):
                compose_top_side_figure(neutral, Path(td_str) / "s1.png", style=st_default, panel_size=(160, 160), engine="cycles", samples=16)
                compose_top_side_figure(neutral, Path(td_str) / "s2.png", style=st_clay, panel_size=(160, 160), engine="cycles", samples=16)
            self.assertEqual(len(shared_cmds), 4)
            self.assertEqual(stop_calls[0], 0)
            self.assertNotEqual(shared_cmds[0]["geom_key"], shared_cmds[2]["geom_key"])
            self.assertNotEqual(shared_cmds[0]["scene_key"], shared_cmds[2]["scene_key"])

    def test_mcp_compose_fast_and_cycles_forwarding(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_c_") as td_str:
            out_fast = Path(td_str) / "fast.png"
            res = _tool_atmos_compose(
                {
                    "source": str(CO_PT111),
                    "out": str(out_fast),
                    "top_side": True,
                    "style": "studio",
                    "engine": "fast",
                }
            )
            payload = json.loads(res[0]["text"])
            self.assertEqual(payload["engine"], "fast")
            self.assertTrue(out_fast.is_file())

            out_cyc = Path(td_str) / "cyc.png"
            with mock.patch("atmos_studio.mcp_server.compose_top_side_figure") as m_cyc:
                m_cyc.return_value = {"out_path": str(out_cyc), "engine": "cycles", "panel_count": 2}
                _tool_atmos_compose(
                    {
                        "source": str(CO_PT111),
                        "out": str(out_cyc),
                        "top_side": True,
                        "style": "studio",
                        "engine": "cycles",
                        "samples": 24,
                    }
                )
                kwargs = m_cyc.call_args.kwargs
                self.assertEqual(kwargs["engine"], "cycles")
                self.assertEqual(kwargs["samples"], 24)
                self.assertIsInstance(kwargs["style"], dict)
                self.assertEqual(kwargs["style"]["name"], "studio")


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestGuiPolishAndBentAo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_bent_ao_interior_lower_than_isolated(self) -> None:
        from atmos_studio.qt_gui.gl_viewport import SPHERE_INSTANCE_FLOATS, _compute_sphere_bent_ao

        self.assertEqual(SPHERE_INSTANCE_FLOATS, 17)
        iso = _compute_sphere_bent_ao(np.array([[0.0, 0.0, 0.0]]), np.array([1.2]))
        self.assertEqual(iso.shape, (1, 4))
        self.assertAlmostEqual(float(iso[0, 3]), 1.0, places=5)

        pts = [[0.0, 0.0, 0.0]]
        for dx, dy, dz in ((2.5, 0, 0), (-2.5, 0, 0), (0, 2.5, 0), (0, -2.5, 0), (0, 0, 2.5), (0, 0, -2.5)):
            pts.append([dx, dy, dz])
        rads = np.full(len(pts), 1.3)
        ao = _compute_sphere_bent_ao(np.array(pts), rads)
        # Octahedral interior atom gets 6 neighbors -> noticeably lower sky_vis than outer atom (1 inner + 4 side)
        self.assertLess(float(ao[0, 3]), float(ao[1, 3]))
        self.assertLess(float(ao[0, 3]), 0.96)
        self.assertGreater(float(ao[0, 3]), 0.35)

        # Non-finite coordinates return neutral (0, 0, 0, 1) cleanly
        pts_nan = np.array([[0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0]])
        ao_nan = _compute_sphere_bent_ao(pts_nan, np.array([1.0, 1.0]))
        np.testing.assert_allclose(ao_nan[:, 3], 1.0)
        np.testing.assert_allclose(ao_nan[:, :3], 0.0)

    def test_fallback_pixmap_disables_overlays_and_labels_clean(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        # Zero "Smart Cap H" in user-facing labels/titles
        for p_ui in (REPO_ROOT / "atmos_studio" / "qt_gui").glob("*.py"):
            self.assertNotIn("Smart Cap H", p_ui.read_text(encoding="utf-8"), p_ui.name)

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win.show()
            self.app.processEvents()
            # Welcome shows calm Quick Start/MCP panel while keeping _inspector_open == True and controls gated
            self.assertTrue(win._inspector_open)
            self.assertEqual(win._view_tab_stack.currentIndex(), 1)
            self.assertFalse(win.chk_show_atoms.isEnabled())
            self.assertEqual(win.finish_gallery.lbl_atmos.text(), "ATMOS")

            win.btn_copy_mcp_config.click()
            self.app.processEvents()
            copied = self.app.clipboard().text()
            self.assertIn("mcpServers", json.loads(copied))

            # Loading a structure switches View stack to page 0 and enables Trim Vacuum
            import time

            win.open_path(str(CO_PT111))
            deadline = time.monotonic() + 8.0
            while win._structure_cache is None and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(0.02)
            self.app.processEvents()
            self.assertIsNotNone(win._structure_cache)
            self.assertEqual(win._view_tab_stack.currentIndex(), 0)
            self.assertTrue(win.chk_trim_vacuum.isEnabled())

            # Trim Vacuum toggle preserves dragged overlays & supports Undo restore
            win._vp_scene.axes_pos = (0.31, 0.72)
            win._vp_scene.legend_pos = (0.64, 0.12)
            win.chk_trim_vacuum.setChecked(True)
            self.app.processEvents()
            self.assertEqual(win._crop_z_mode, "auto")
            self.assertAlmostEqual(win._vp_scene.axes_pos[0], 0.31, places=3)
            self.assertAlmostEqual(win._vp_scene.legend_pos[0], 0.64, places=3)
            win.chk_trim_vacuum.setChecked(False)
            self.app.processEvents()
            self.assertEqual(win._crop_z_mode, "none")
            self.assertAlmostEqual(win._vp_scene.axes_pos[0], 0.31, places=3)
            win.undo()
            self.app.processEvents()
            self.assertTrue(win.chk_trim_vacuum.isChecked())

            # Custom Crop Z range persists across editingFinished, keeps dragged overlays, and survives unrelated Undo
            win._use_interactive_cam = False
            win.combo_crop_z.setCurrentText("custom")
            self.app.processEvents()
            win.entry_crop_z.setText("1.0,1.0")
            win.entry_crop_z.editingFinished.emit()
            self.app.processEvents()
            self.assertEqual(win._crop_z_custom, "1.0,1.0")
            self.assertAlmostEqual(win._vp_scene.axes_pos[0], 0.31, places=3)
            self.assertAlmostEqual(win._vp_scene.legend_pos[0], 0.64, places=3)
            prev_cell = win.chk_show_cell.isChecked()
            win.chk_show_cell.setChecked(not prev_cell)
            self.app.processEvents()
            win.undo()
            self.app.processEvents()
            self.assertEqual(win._crop_z_mode, "custom")
            self.assertEqual(win._crop_z_custom, "1.0,1.0")
            self.assertEqual(win.entry_crop_z.text(), "1.0,1.0")

            # _refresh_fallback_pixmap passes include_overlays=False and crops cleanly at interactive LOD
            with mock.patch.object(win.viewport.scene, "render_image", wraps=win.viewport.scene.render_image) as m_ri:
                win.viewport.resize(400, 300)
                win.viewport._interacting = True
                win.viewport._refresh_fallback_pixmap()
                self.assertTrue(m_ri.called)
                self.assertIs(m_ri.call_args.kwargs.get("include_overlays"), False)
                self.assertIsNotNone(win.viewport._fallback_pixmap)
                win.viewport._interacting = False
        finally:
            win.close()
            win.deleteLater()
            self.app.processEvents()
