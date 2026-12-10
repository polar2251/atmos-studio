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

from PIL import Image

from atmos_studio.mcp_server import MCP_TOOLS, build_mcp_config_snippet, handle_rpc_request

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


class TestAtmosMcpServer(unittest.TestCase):
    def test_tool_schema_compact_token_budget(self) -> None:
        """All 6 MCP tool schemas combined must stay compact (< 950 approx tokens)."""
        self.assertEqual(
            [t["name"] for t in MCP_TOOLS],
            ["atmos_look", "atmos_inspect", "atmos_patch", "atmos_compose", "atmos_render", "atmos_validate"],
        )
        schema_str = json.dumps(MCP_TOOLS, separators=(",", ":"))
        approx_tokens = len(schema_str) / 4.0
        self.assertLess(approx_tokens, 950.0, f"MCP tool schema too bloated: ~{approx_tokens:.0f} tokens")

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
        self.assertEqual(resps[2]["result"], {})
        self.assertEqual(len(resps[3]["result"]["tools"]), 6)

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


if __name__ == "__main__":
    unittest.main()
