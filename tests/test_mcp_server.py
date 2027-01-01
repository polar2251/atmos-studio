"""Unit and subprocess stdio integration tests for the zero-dependency ATMOS MCP server."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from atmos_studio.mcp_server import MCP_TOOLS, build_mcp_config_snippet, handle_rpc_request

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


class TestAtmosMcpServer(unittest.TestCase):
    def test_tool_schema_compact_token_budget(self) -> None:
        """All 9 self-documenting MCP tool schemas stay compact (< 4,000 approx tokens)."""
        expected_tools = [
            "atmos_look",
            "atmos_inspect",
            "atmos_patch",
            "atmos_compose",
            "atmos_render",
            "atmos_validate",
            "atmos_edit",
            "atmos_analyze",
            "atmos_gui",
        ]
        self.assertCountEqual([t["name"] for t in MCP_TOOLS], expected_tools)
        self.assertEqual(len(MCP_TOOLS), 9)
        for tool in MCP_TOOLS:
            self.assertTrue(str(tool.get("description", "")).strip(), f"Empty description for {tool.get('name')}")
            schema = tool.get("inputSchema", {})
            self.assertEqual(schema.get("type"), "object")
            self.assertTrue(schema.get("properties"), f"Empty properties for {tool.get('name')}")
        schema_str = json.dumps(MCP_TOOLS, separators=(",", ":"))
        approx_tokens = len(schema_str) / 4.0
        self.assertLess(approx_tokens, 4000.0, f"MCP tool schema too bloated: ~{approx_tokens:.0f} tokens")

    def test_stdio_subprocess_roundtrip_line_and_content_length(self) -> None:
        """Real subprocess `python -m atmos_studio.cli mcp` handles initialize, tools/list, look, inspect, validate."""
        co_path = str((EXAMPLES_DIR / "co_on_pt111.vasp").resolve())
        style_path = str((REPO_ROOT / "atmos_studio" / "styles" / "default.json").resolve())
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "atmos_inspect", "arguments": {"path": co_path, "check": True}},
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "atmos_look", "arguments": {"path": co_path, "size": 512}},
            },
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "atmos_validate", "arguments": {"paths": [style_path]}},
            },
        ]
        stdin_payload = "".join(json.dumps(r) + "\n" for r in reqs).encode("utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "atmos_studio.cli", "mcp"],
            input=stdin_payload,
            cwd=str(REPO_ROOT),
            capture_output=True,
            timeout=45,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr.decode('utf-8', errors='replace')}")
        lines = [ln for ln in proc.stdout.decode("utf-8").splitlines() if ln.strip()]
        # 6 requests with 'id' (notification produces no response)
        self.assertEqual(len(lines), 6, f"Expected 6 JSON-RPC responses, got {len(lines)}: {lines[:3]}")
        resps = {r["id"]: r for r in (json.loads(ln) for ln in lines)}

        self.assertEqual(resps[1]["result"]["serverInfo"]["name"], "atmos-mcp")
        from atmos_studio import __version__ as pkg_version

        self.assertEqual(resps[1]["result"]["serverInfo"]["version"], pkg_version)
        self.assertEqual(resps[2]["result"], {})
        self.assertEqual(len(resps[3]["result"]["tools"]), 9)

        # atmos_inspect
        insp_data = json.loads(resps[4]["result"]["content"][0]["text"])
        self.assertEqual(insp_data["diagnostics"]["status"], "ok")
        self.assertEqual(insp_data["diagnostics"]["system_class"], "slab_adsorbate")

        # atmos_look returns inline valid PNG + compact JSON
        look_content = resps[5]["result"]["content"]
        self.assertEqual(len(look_content), 2)
        self.assertEqual(look_content[0]["type"], "image")
        self.assertEqual(look_content[0]["mimeType"], "image/png")
        png_raw = base64.b64decode(look_content[0]["data"])
        with Image.open(io.BytesIO(png_raw)) as im:
            self.assertEqual(im.size, (512, 512))
        look_meta = json.loads(look_content[1]["text"])
        self.assertEqual(look_meta["diagnostics"]["status"], "ok")

        # atmos_validate
        val_data = json.loads(resps[6]["result"]["content"][0]["text"])
        self.assertTrue(val_data["ok"])

    def test_inspect_semantics_query_profile_and_compose(self) -> None:
        co_path = str((EXAMPLES_DIR / "co_on_pt111.vasp").resolve())
        resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {
                    "name": "atmos_inspect",
                    "arguments": {
                        "path": co_path,
                        "include_semantics": True,
                        "include_profile": True,
                        "query": "elem=C | elem=O",
                    },
                },
            }
        )
        assert resp is not None and not resp["result"]["isError"]
        data = json.loads(resp["result"]["content"][0]["text"])
        self.assertIn("semantics", data)
        self.assertEqual(data["semantics"]["system_class"], "slab_adsorbate")
        self.assertIn("query", data)
        self.assertEqual(data["query"]["count"], 2)
        self.assertIn("profile", data)
        self.assertIn(data["profile"]["gui_mode"], ("headless", "on_request", "on_edit"))

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_prof_gui_") as td_p, patch.object(
            Path, "home", return_value=Path(td_p)
        ):
            proj_dir = Path(td_p) / "proj"
            proj_dir.mkdir()
            (proj_dir / ".atmos-profile.json").write_text('{"gui_mode":"on_edit"}', encoding="utf-8")
            sample = proj_dir / "s.xyz"
            sample.write_text("1\ntest\nPt 0 0 0\n", encoding="utf-8")
            r_loc = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 22,
                    "method": "tools/call",
                    "params": {"name": "atmos_inspect", "arguments": {"path": str(sample), "check": False, "include_profile": True}},
                }
            )
            assert r_loc is not None and not r_loc["result"]["isError"]
            self.assertEqual(json.loads(r_loc["result"]["content"][0]["text"])["profile"]["gui_mode"], "on_edit")

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_cmp_") as td:
            out_png = Path(td) / "co_top_side.png"
            cmp_resp = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 21,
                    "method": "tools/call",
                    "params": {
                        "name": "atmos_compose",
                        "arguments": {
                            "source": co_path,
                            "out": str(out_png),
                            "top_side": True,
                            "title": "CO/Pt(111) Top+Side",
                        },
                    },
                }
            )
            assert cmp_resp is not None and not cmp_resp["result"]["isError"]
            cmp_data = json.loads(cmp_resp["result"]["content"][0]["text"])
            self.assertEqual(cmp_data["grid"], "1x2")
            self.assertTrue(out_png.is_file() and out_png.stat().st_size > 1000)

    def test_content_length_framing_and_error_handling(self) -> None:
        # Test Content-Type header BEFORE Content-Length (reordered headers)
        req = json.dumps({"jsonrpc": "2.0", "id": 9, "method": "ping"}).encode("utf-8")
        framed = (
            b"Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n"
            + f"Content-Length: {len(req)}\r\n\r\n".encode("ascii")
            + req
        )
        proc = subprocess.run(
            [sys.executable, "-m", "atmos_studio.mcp_server"],
            input=framed,
            cwd=str(REPO_ROOT),
            capture_output=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertTrue(proc.stdout.startswith(b"Content-Length:"))
        _, body = proc.stdout.split(b"\r\n\r\n", 1)
        self.assertEqual(json.loads(body.decode("utf-8"))["id"], 9)

        # Negative Content-Length returns -32600 in content-length framing
        bad_len = b"Content-Length: -5\r\n\r\n"
        proc_bad = subprocess.run(
            [sys.executable, "-m", "atmos_studio.mcp_server"],
            input=bad_len,
            cwd=str(REPO_ROOT),
            capture_output=True,
            timeout=20,
        )
        self.assertTrue(proc_bad.stdout.startswith(b"Content-Length:"))
        _, bad_body = proc_bad.stdout.split(b"\r\n\r\n", 1)
        self.assertEqual(json.loads(bad_body.decode("utf-8"))["error"]["code"], -32600)

        # Missing jsonrpc 2.0 envelope rejected with -32600
        bad_env = handle_rpc_request({"id": 12, "method": "ping"})
        assert bad_env is not None
        self.assertEqual(bad_env["error"]["code"], -32600)

        # CLI flag injection via measure / focus_element is rejected
        co_path = str((EXAMPLES_DIR / "co_on_pt111.vasp").resolve())
        inj = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {
                    "name": "atmos_render",
                    "arguments": {"path": co_path, "out": "x.png", "measure": ["--blender", "evil.exe"]},
                },
            }
        )
        assert inj is not None
        self.assertTrue(inj["result"]["isError"])

        # Missing file returns isError=True cleanly instead of crashing
        err_resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "atmos_look", "arguments": {"path": "/nonexistent/nope.vasp"}},
            }
        )
        assert err_resp is not None
        self.assertTrue(err_resp["result"]["isError"])

        # Unknown tool returns JSON-RPC error -32602 with fuzzy suggestion
        unk = handle_rpc_request(
            {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "atmos_patc", "arguments": {}}}
        )
        assert unk is not None
        self.assertEqual(unk["error"]["code"], -32602)
        self.assertIn("atmos_patch", unk["error"]["message"])

        # Unknown argument key returns isError=True with fuzzy suggestion
        bad_arg = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {"name": "atmos_look", "arguments": {"path": co_path, "szie": 512}},
            }
        )
        assert bad_arg is not None
        self.assertTrue(bad_arg["result"]["isError"])
        self.assertIn("size", bad_arg["result"]["content"][0]["text"])

    def test_spatial_selection_must_match_target_file(self) -> None:
        from atmos_studio.core.project import file_sha256
        from atmos_studio.core.spatial import bridge_dir, write_bridge_v2_state

        co_path = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()
        other_path = (EXAMPLES_DIR / "fcc_cu_bulk.cif").resolve()

        def _call(name: str, arguments: dict) -> dict:
            resp = handle_rpc_request(
                {"jsonrpc": "2.0", "id": 30, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
            )
            assert resp is not None
            return resp["result"]

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_sel_") as td, patch.object(Path, "home", return_value=Path(td)):
            style_p = str(Path(td) / "s.style.json")

            # Matching bridge v2 for co_path supplies selection + directive/measurement
            write_bridge_v2_state(
                source_path=co_path,
                sha256=file_sha256(co_path),
                selected_indices=[1, 2],
                measurement="d=2.77 A",
                directive="@sel(Pt2,Pt3)",
            )
            insp = _call("atmos_inspect", {"path": str(co_path), "check": False, "include_selection": True})
            self.assertFalse(insp["isError"])
            insp_data = json.loads(insp["content"][0]["text"])
            self.assertEqual(insp_data["selection"]["indices"], [1, 2])
            self.assertEqual(insp_data["selection"]["source"], "bridge")
            self.assertEqual(insp_data["selection"]["measurement"], "d=2.77 A")
            self.assertEqual(insp_data["selection"]["directive"], "@sel(Pt2,Pt3)")
            self.assertNotIn("selection_skipped", insp_data)

            patch_res = _call(
                "atmos_patch",
                {"patches": "@sel.color=#1E7A56", "style_path": style_p, "input_path": str(co_path)},
            )
            self.assertFalse(patch_res["isError"])
            patch_data = json.loads(patch_res["content"][0]["text"])
            self.assertEqual(patch_data["atom_overrides"][0]["indices"], [1, 2])

            # Bridge for co_path is NOT reused when targeting other_path
            insp_other = _call("atmos_inspect", {"path": str(other_path), "check": False, "include_selection": True})
            self.assertFalse(insp_other["isError"])
            self.assertNotIn("selection", json.loads(insp_other["content"][0]["text"]))
            patch_other = _call(
                "atmos_patch",
                {"patches": "@sel.color=#1E7A56", "style_path": style_p, "input_path": str(other_path)},
            )
            self.assertTrue(patch_other["isError"])

            # Stale SHA-256 mismatch is rejected explicitly with selection_skipped
            write_bridge_v2_state(source_path=co_path, sha256="0" * 64, selected_indices=[1, 2])
            insp_stale = _call("atmos_inspect", {"path": str(co_path), "check": False, "include_selection": True})
            self.assertFalse(insp_stale["isError"])
            stale_data = json.loads(insp_stale["content"][0]["text"])
            self.assertNotIn("selection", stale_data)
            self.assertIn("SHA-256", stale_data["selection_skipped"])

            # Explicit 'selection' always wins over a stale bridge file
            explicit = _call(
                "atmos_patch",
                {"patches": "@sel.color=#1E7A56", "style_path": style_p, "input_path": str(co_path), "selection": [0]},
            )
            self.assertFalse(explicit["isError"])
            self.assertEqual(json.loads(explicit["content"][0]["text"])["atom_overrides"][0]["indices"], [0])

            # query="@sel" with default include_selection=False surfaces selection_skipped
            q_skip = _call("atmos_inspect", {"path": str(co_path), "check": False, "query": "@sel"})
            self.assertFalse(q_skip["isError"])
            q_skip_data = json.loads(q_skip["content"][0]["text"])
            self.assertIn("selection_skipped", q_skip_data)
            self.assertEqual(q_skip_data["query"]["count"], 0)

            # Same-basename cross-directory files have distinct doc_ids so pos_a bridge never leaks to pos_b
            dir_a = Path(td) / "dirA"
            dir_b = Path(td) / "dirB"
            dir_a.mkdir()
            dir_b.mkdir()
            pos_a = dir_a / "POSCAR"
            pos_b = dir_b / "POSCAR"
            pos_a.write_text(co_path.read_text(encoding="utf-8"), encoding="utf-8")
            pos_b.write_text(co_path.read_text(encoding="utf-8"), encoding="utf-8")
            write_bridge_v2_state(source_path=pos_a, sha256=file_sha256(pos_a), selected_indices=[0, 1])
            same_name = _call("atmos_inspect", {"path": str(pos_b), "check": False, "include_selection": True})
            self.assertFalse(same_name["isError"])
            self.assertNotIn("selection", json.loads(same_name["content"][0]["text"]))

            # Corrupt JSON inside ~/.atmos/bridge/ must NOT crash unrelated inspect/patch calls
            (bridge_dir() / "corrupt_entry.json").write_text("{not valid json", encoding="utf-8")
            ok_insp = _call("atmos_inspect", {"path": str(co_path), "check": False, "query": "elem=C"})
            self.assertFalse(ok_insp["isError"])
            ok_patch = _call("atmos_patch", {"patches": "bonds.radius=0.14", "style_path": style_p, "input_path": str(co_path)})
            self.assertFalse(ok_patch["isError"])

    def test_install_mcp_print_and_skill_size_budget(self) -> None:
        snippet = build_mcp_config_snippet()
        self.assertIn("atmos", snippet["mcpServers"])

        proc = subprocess.run(
            [sys.executable, "-m", "atmos_studio.cli", "install-mcp", "--target", "print"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
        parsed = json.loads(proc.stdout)
        self.assertIn("atmos", parsed["mcpServers"])

        # Verify compressed SKILL.md stays <= 5 KB and synced across root & package
        root_skill = (REPO_ROOT / "skills" / "atmos" / "SKILL.md").read_text(encoding="utf-8")
        pkg_skill = (REPO_ROOT / "atmos_studio" / "skills" / "atmos" / "SKILL.md").read_text(encoding="utf-8")
        self.assertEqual(root_skill, pkg_skill)
        self.assertLessEqual(len(root_skill.encode("utf-8")), 5120, f"SKILL.md exceeded 5 KB budget: {len(root_skill)} B")
        self.assertTrue((REPO_ROOT / "atmos_studio" / "skills" / "atmos" / "REFERENCE.md").is_file())


class TestAtmosMcpEditAnalyzeAndWarmWorker(unittest.TestCase):
    @staticmethod
    def _call(name: str, arguments: dict) -> dict:
        resp = handle_rpc_request(
            {
                "jsonrpc": "2.0",
                "id": 200,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
        )
        if resp is None:
            raise AssertionError("Expected JSON-RPC response")
        return resp["result"]

    def _call_json(self, name: str, arguments: dict) -> dict:
        res = self._call(name, arguments)
        self.assertFalse(res.get("isError"), res["content"][0].get("text"))
        return json.loads(next(c["text"] for c in res["content"] if c.get("type") == "text"))

    @staticmethod
    def _write_slab_cube(path: Path) -> Path:
        # 2 Pt atoms near z=4..6 Å in a 6x6x16 Å cell with vacuum region for work_function
        bohr_per_a = 1.0 / 0.529177210903
        ax = (6.0 * bohr_per_a) / 4.0
        ay = (6.0 * bohr_per_a) / 4.0
        az = (16.0 * bohr_per_a) / 8.0
        z_pt1 = 4.0 * bohr_per_a
        z_pt2 = 6.5 * bohr_per_a
        lines = [
            "ATMOS test slab potential",
            "Electrostatic potential",
            f"2 0.0 0.0 0.0",
            f"4 {ax:.6f} 0.0 0.0",
            f"4 0.0 {ay:.6f} 0.0",
            f"8 0.0 0.0 {az:.6f}",
            f"78 78.0 1.500000 1.500000 {z_pt1:.6f}",
            f"78 78.0 4.500000 4.500000 {z_pt2:.6f}",
        ]
        vals = []
        for _ix in range(4):
            for _iy in range(4):
                for iz in range(8):
                    # Flat vacuum plateau near iz in {0, 6, 7} and dip in slab region iz in {2, 3, 4}
                    vals.append(f"{(-2.5 if 2 <= iz <= 4 else 4.2):.6f}")
        for k in range(0, len(vals), 6):
            lines.append(" ".join(vals[k : k + 6]))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_atmos_analyze_all_supported_kinds(self) -> None:
        co_path = str((EXAMPLES_DIR / "co_on_pt111.vasp").resolve())
        cu_path = str((EXAMPLES_DIR / "fcc_cu_bulk.cif").resolve())
        neb_path = str((EXAMPLES_DIR / "05_neb_diffusion_5frames.xyz").resolve())

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_analyze_") as td_str:
            td = Path(td_str)
            cube_path = self._write_slab_cube(td / "locpot.cube")

            # Simple 4-frame trajectory for MSD
            msd_traj = td / "md.xyz"
            traj_lines: list[str] = []
            for step in range(5):
                traj_lines.append("2")
                traj_lines.append(f"Lattice=\"10 0 0 0 10 0 0 0 10\" Properties=species:S:1:pos:R:3 step={step}")
                traj_lines.append(f"Cu {0.1 * step:.3f} 0.0 0.0")
                traj_lines.append(f"Cu 5.0 {0.05 * step:.3f} 0.0")
            msd_traj.write_text("\n".join(traj_lines) + "\n", encoding="utf-8")

            cases = [
                ("work_function", {"path": str(cube_path), "kind": "work_function"}, ("vacuum_level_ev", "vacuum_gap_a")),
                ("msd", {"path": str(msd_traj), "kind": "msd", "dt_fs": 10.0}, ("diffusion_cm2_per_s", "dt_fs", "summary")),
                ("rdf", {"path": co_path, "kind": "rdf"}, ("r", "g_r", "coord_r")),
                ("acna", {"path": cu_path, "kind": "acna"}, ("counts", "fractions")),
                ("displacement", {"path": neb_path, "kind": "displacement"}, ("rmsd", "max_disp", "mean_disp")),
                ("neb", {"path": neb_path, "kind": "neb"}, ("forward_barrier_ev", "reverse_barrier_ev", "reaction_energy_ev")),
                ("geometry", {"path": co_path, "kind": "geometry"}, ("geometry", "diagnostics")),
            ]
            for label, args, req_keys in cases:
                with self.subTest(kind=label):
                    out = self._call_json("atmos_analyze", args)
                    self.assertTrue(out.get("ok"))
                    self.assertEqual(out.get("kind"), label)
                    for key in req_keys:
                        self.assertIn(key, out)
            # Check MSD dt_fs contract (explicit dt_fs=10 vs dt_fs=20 scaling vs omitted dt_fs)
            msd_10 = self._call_json("atmos_analyze", {"path": str(msd_traj), "kind": "msd", "dt_fs": 10.0})
            self.assertEqual(msd_10["dt_fs"], 10.0)
            self.assertIsInstance(msd_10["diffusion_cm2_per_s"], dict)
            self.assertIn("Cu", msd_10["diffusion_cm2_per_s"])

            msd_20 = self._call_json("atmos_analyze", {"path": str(msd_traj), "kind": "msd", "dt_fs": 20.0})
            self.assertEqual(msd_20["dt_fs"], 20.0)
            d10 = float(msd_10["diffusion_cm2_per_s"]["Cu"])
            d20 = float(msd_20["diffusion_cm2_per_s"]["Cu"])
            self.assertGreater(d10, 0.0)
            self.assertAlmostEqual(d20 * 20.0, d10 * 10.0, places=10)

            msd_no_dt = self._call_json("atmos_analyze", {"path": str(msd_traj), "kind": "msd"})
            self.assertIsNone(msd_no_dt["dt_fs"])
            self.assertIsNone(msd_no_dt["diffusion_cm2_per_s"])
            self.assertTrue(str(msd_no_dt.get("note") or "").strip())

    def test_atmos_edit_sequential_project_ops_relax_and_pack(self) -> None:
        from atmos_studio.convert import read_structure_frames
        from atmos_studio.core import relax_worker
        from atmos_studio.core.project import build_project_dict, load_project, read_unit_frames, save_project, source_path_for
        from atmos_studio.core.relax_worker import RelaxResult

        co_src = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_edit_") as td_str:
            td = Path(td_str)
            src = td / "co.vasp"
            src.write_text(co_src.read_text(encoding="utf-8"), encoding="utf-8")
            unit = read_unit_frames(src)[0]
            proj_path = td / "study.atmos.json"
            proj = build_project_dict(
                project_path=proj_path,
                source_path=src,
                unit_structure=unit,
                disabled_layers=["layer_2"],
            )
            save_project(proj_path, proj)

            # Two sequential in-place edits on .atmos.json must keep unique op IDs & disabled_layers
            r1 = self._call_json(
                "atmos_edit",
                {"path": str(proj_path), "ops": [{"kind": "substitute_element", "params": {"indices": [0], "element": "Pd"}}]},
            )
            r2 = self._call_json(
                "atmos_edit",
                {"path": str(proj_path), "ops": [{"kind": "translate_atoms", "params": {"indices": [36], "delta": [0.0, 0.0, 0.2]}}]},
            )
            self.assertTrue(r1["ok"] and r2["ok"])
            saved = load_project(proj_path)
            self.assertEqual(saved.get("disabled_layers"), ["layer_2"])
            journal_ids = [op["id"] for op in saved.get("edit_journal") or []]
            self.assertEqual(len(journal_ids), 2)
            self.assertEqual(len(set(journal_ids)), 2)

            # Writing project edits to a new .atmos.json `out` writes a valid manifest preserving journal & source_path
            out_proj = td / "sub" / "edited_out.atmos.json"
            r_out = self._call_json(
                "atmos_edit",
                {
                    "path": str(proj_path),
                    "out": str(out_proj),
                    "ops": [{"kind": "add_vacuum", "params": {"axis": "c", "vacuum": 2.0}}],
                },
            )
            self.assertTrue(r_out["ok"])
            self.assertTrue(out_proj.is_file())
            saved_out = load_project(out_proj)
            self.assertEqual(saved_out["schema_version"], "atmos.project.v1")
            self.assertEqual(len(saved_out.get("edit_journal") or []), 3)
            self.assertEqual(source_path_for(saved_out, out_proj), src.resolve())

            # Non-project file with omitted `out` fails closed (never silent success)
            missing_out = self._call(
                "atmos_edit",
                {"path": str(src), "ops": [{"kind": "substitute_element", "params": {"indices": [0], "element": "Pd"}}]},
            )
            self.assertTrue(missing_out["isError"])

            # relax via mocked run_quick_relax
            pos0 = list(unit["positions"])
            pos_relaxed = [list(p) for p in pos0]
            pos_relaxed[-1][2] += 0.12
            fake_rel = RelaxResult(
                backend="ase_emt",
                uids=tuple(unit["uids"]),
                positions=tuple(tuple(float(v) for v in row) for row in pos_relaxed),
                uid_positions={int(unit["uids"][-1]): tuple(float(v) for v in pos_relaxed[-1])},
                moved_indices=(len(pos0) - 1,),
                steps=3,
                converged=True,
                energy_ev=-10.0,
                max_force_ev_a=0.01,
                summary="relaxed",
                op_params={"uid_positions": {int(unit["uids"][-1]): pos_relaxed[-1]}},
            )
            relaxed_out = td / "relaxed.vasp"
            with patch.object(relax_worker, "run_quick_relax", return_value=fake_rel):
                rel_res = self._call_json(
                    "atmos_edit",
                    {
                        "path": str(src),
                        "out": str(relaxed_out),
                        "ops": [{"kind": "relax", "params": {"backend": "ase_emt", "max_steps": 3}}],
                    },
                )
            self.assertEqual(rel_res["ops_applied"], ["relax:ase_emt"])
            self.assertTrue(relaxed_out.is_file())

            # pack missing components -> isError; valid pack -> increased atom count
            bad_pack = self._call("atmos_edit", {"path": str(src), "ops": [{"kind": "pack", "params": {}}]})
            self.assertTrue(bad_pack["isError"])

            packed_out = td / "packed.vasp"
            pack_res = self._call_json(
                "atmos_edit",
                {
                    "path": str(src),
                    "out": str(packed_out),
                    "ops": [{"kind": "pack", "params": {"components": [["H2O", 1]], "use_packmol": False}}],
                },
            )
            self.assertEqual(pack_res["ops_applied"], ["pack"])
            self.assertEqual(pack_res["atom_count"], len(unit["symbols"]) + 3)
            self.assertEqual(len(read_structure_frames(packed_out)[0]["symbols"]), len(unit["symbols"]) + 3)

    def test_warm_mcp_cycles_worker_keys_list_json_and_stop(self) -> None:
        from atmos_studio import mcp_server

        co_path = (EXAMPLES_DIR / "co_on_pt111.vasp").resolve()
        cu_path = (EXAMPLES_DIR / "fcc_cu_bulk.cif").resolve()

        recorded_cmds: list[dict] = []

        class _StubWorker:
            def __init__(self, **_kw) -> None:
                self.stop_calls = 0

            def render_final(self, cmd: dict) -> int:
                recorded_cmds.append(dict(cmd))
                out_p = Path(cmd["out"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGBA", (64, 64), (20, 40, 60, 255)).save(out_p)
                return 0

            def stop(self) -> None:
                self.stop_calls += 1

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_warm_unit_") as td_str:
            td = Path(td_str)
            with (
                patch("atmos_studio.core.preview_worker.BlenderPreviewWorker", _StubWorker),
                patch("atmos_studio.cli.find_blender_executable", return_value="fake_blender"),
            ):
                warm = mcp_server._WarmMcpCyclesWorker()
                # 1. CO structure with default style
                warm.render_blocking(co_path, td / "co_default.png", style="default", resolution=[64, 64], samples=4)
                # 2. Cu structure with default style -> different geom_key & scene_key
                warm.render_blocking(cu_path, td / "cu_default.png", style="default", resolution=[64, 64], samples=4)
                # 3. CO structure with clay style -> different scene_key from #1
                warm.render_blocking(co_path, td / "co_clay.png", style="clay", resolution=[64, 64], samples=4)

                # 4. List-shaped .json input handling
                list_json = td / "frames.json"
                list_json.write_text(
                    json.dumps(
                        [
                            {"symbols": ["H", "H"], "positions": [[0, 0, 0], [0.74, 0, 0]], "has_cell": False},
                            {"symbols": ["H", "H"], "positions": [[0, 0, 0], [0.80, 0, 0]], "has_cell": False},
                        ]
                    ),
                    encoding="utf-8",
                )
                warm.render_blocking(list_json, td / "list_out.png", resolution=[64, 64], samples=4)

                # 5. Style bonds.radius edit invalidates geom_key (A-M1)
                style_r1 = td / "bonds_r12.style.json"
                style_r2 = td / "bonds_r25.style.json"
                style_r1.write_text(json.dumps({"schema_version": "1.0", "bonds": {"radius": 0.12}}), encoding="utf-8")
                style_r2.write_text(json.dumps({"schema_version": "1.0", "bonds": {"radius": 0.25}}), encoding="utf-8")
                warm.render_blocking(co_path, td / "co_r12.png", style=str(style_r1), resolution=[64, 64], samples=4)
                warm.render_blocking(co_path, td / "co_r25.png", style=str(style_r2), resolution=[64, 64], samples=4)

                self.assertEqual(len(recorded_cmds), 6)
                self.assertNotEqual(recorded_cmds[0]["geom_key"], recorded_cmds[1]["geom_key"])
                self.assertNotEqual(recorded_cmds[0]["scene_key"], recorded_cmds[1]["scene_key"])
                self.assertNotEqual(recorded_cmds[0]["scene_key"], recorded_cmds[2]["scene_key"])
                self.assertNotEqual(recorded_cmds[4]["geom_key"], recorded_cmds[5]["geom_key"])

                warm.shutdown()
                self.assertEqual(warm._worker.stop_calls, 1)


if __name__ == "__main__":
    unittest.main()
