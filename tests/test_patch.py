"""Unit and CLI/MCP integration tests for declarative 1-line patch engine & fuzzy hints."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from atmos_studio.core.patch import (
    PatchError,
    apply_patch_expressions,
    format_fuzzy_hint,
    fuzzy_suggest,
    looks_like_patch_command,
    parse_patch_expressions,
)
from atmos_studio.core.schema import SCHEMA_VERSION, validate_style_dict, validate_view_dict
from atmos_studio.mcp_server import handle_rpc_request

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestAtmosPatchEngine(unittest.TestCase):
    def test_dotted_style_and_view_patches_validate_strictly(self) -> None:
        base_style = {"schema_version": SCHEMA_VERSION, "name": "test"}
        base_view = {"schema_version": SCHEMA_VERSION, "camera_type": "ORTHO", "preset": "iso"}

        res = apply_patch_expressions(
            "bonds.radius=0.14; elements.radius_scale=0.88; background=#FFFFFF; "
            "polyhedra.enabled=true; polyhedra.centers=[Ti,Zr]; "
            "view.preset=top; view.resolution=1400x1400; view.dof_enabled=true",
            style=base_style,
            view=base_view,
        )
        self.assertTrue(res["style_changed"])
        self.assertTrue(res["view_changed"])
        st = validate_style_dict(res["style"])
        vw = validate_view_dict(res["view"])
        self.assertAlmostEqual(st["bonds"]["radius"], 0.14)
        self.assertAlmostEqual(st["elements"]["radius_scale"], 0.88)
        self.assertEqual(st["render"]["background"], "#FFFFFF")
        self.assertTrue(st["polyhedra"]["enabled"])
        self.assertEqual(st["polyhedra"]["centers"], ["Ti", "Zr"])
        self.assertEqual(vw["preset"], "c")
        self.assertEqual(vw["resolution"], [1400, 1400])
        self.assertTrue(vw["dof_enabled"])

    def test_atom_element_and_sel_selectors(self) -> None:
        base_style = {"schema_version": SCHEMA_VERSION, "name": "slab"}
        symbols = ["Pt", "Pt", "C", "O"]
        site_labels = ["Pt1", "Pt2", "C3", "O4"]

        res = apply_patch_expressions(
            "atom[Pt].color=#475569; atom[Pt].finish=metallic; "
            "atom[@sel].color=#1E7A56; @sel.style=ball-and-stick; "
            "atom[2,3].glow=true; atom[0-1].alpha=0.35",
            style=base_style,
            selection=[2, 3],
            symbols=symbols,
            site_labels=site_labels,
        )
        st = validate_style_dict(res["style"])
        self.assertEqual(st["elements"]["colors"]["Pt"], "#475569")
        self.assertEqual(st["material"]["by_element"]["Pt"], "metallic")
        self.assertEqual(st["elements"]["site_colors"]["C3"], "#1E7A56")
        self.assertEqual(st["elements"]["site_colors"]["O4"], "#1E7A56")
        self.assertEqual(len(st["light_sources"]), 1)
        self.assertEqual(st["light_sources"][0]["index"], [2, 3])

        overrides = res["atom_overrides"]
        by_prop = {ov["prop"]: ov for ov in overrides}
        self.assertEqual(by_prop["style"]["indices"], [2, 3])
        self.assertEqual(by_prop["style"]["value"], "ball-and-stick")
        self.assertEqual(by_prop["alpha"]["indices"], [0, 1])
        self.assertAlmostEqual(by_prop["alpha"]["value"], 0.35)

        # Glow toggle off cleans up matching light_sources entry
        res_off = apply_patch_expressions("atom[2,3].glow=false", style=st)
        self.assertEqual(res_off["style"]["light_sources"], [])

    def test_fuzzy_error_correction_suggestions(self) -> None:
        self.assertEqual(fuzzy_suggest("raduis", ["radius", "roughness"]), "radius")
        self.assertIn("did you mean 'radius'", format_fuzzy_hint("raduis", ["radius", "roughness"]))

        with self.assertRaises(PatchError) as ctx1:
            apply_patch_expressions("bonds.raduis=0.14", style={"schema_version": SCHEMA_VERSION})
        self.assertIn("bonds.radius", str(ctx1.exception))
        self.assertEqual(ctx1.exception.suggestion, "bonds.radius")

        with self.assertRaises(PatchError) as ctx2:
            apply_patch_expressions("atom[0].colr=#1E7A56", style={"schema_version": SCHEMA_VERSION})
        self.assertIn("color", str(ctx2.exception))

        res_alias = apply_patch_expressions("atom_style=ballstick", style={"schema_version": SCHEMA_VERSION})
        self.assertEqual(res_alias["style"]["elements"]["radius_mode"], "covalent")
        self.assertAlmostEqual(res_alias["style"]["elements"]["radius_scale"], 0.55)

        with self.assertRaises(PatchError) as ctx4:
            apply_patch_expressions("atom_style=licorise", style={"schema_version": SCHEMA_VERSION})
        self.assertIn("licorice", str(ctx4.exception))

        with self.assertRaises(PatchError) as ctx5:
            apply_patch_expressions("view.preset=isoo", view={"schema_version": SCHEMA_VERSION})
        self.assertIn("iso", str(ctx5.exception))

        with self.assertRaises(PatchError):
            apply_patch_expressions("@sel.color=#1E7A56", style={"schema_version": SCHEMA_VERSION}, selection=[])

    def test_looks_like_patch_command_classification(self) -> None:
        self.assertTrue(looks_like_patch_command("bonds.radius=0.14"))
        self.assertTrue(looks_like_patch_command("@sel.color=#1E7A56; atom[Pt].alpha=0.3"))
        self.assertTrue(looks_like_patch_command("view.preset=iso"))
        self.assertFalse(looks_like_patch_command("> Save Companion Pack"))
        self.assertFalse(looks_like_patch_command("/poly"))
        self.assertFalse(looks_like_patch_command("Make Pt translucent and highlight CO"))
        self.assertEqual(parse_patch_expressions("bonds.radius=0.14; cell.enabled=false"), [("bonds.radius", "0.14"), ("cell.enabled", "false")])

    def test_cli_and_mcp_atmos_patch_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_patch_test_") as td:
            td_path = Path(td)
            style_file = td_path / "demo.style.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atmos_studio.cli",
                    "patch",
                    str(style_file),
                    "bonds.radius=0.15; atom[Pt].color=#475569",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
            cli_out = json.loads(proc.stdout)
            self.assertTrue(cli_out["ok"])
            self.assertTrue(style_file.is_file())
            saved = validate_style_dict(json.loads(style_file.read_text(encoding="utf-8")))
            self.assertAlmostEqual(saved["bonds"]["radius"], 0.15)
            self.assertEqual(saved["elements"]["colors"]["Pt"], "#475569")

            # MCP atmos_patch updates the same file atomically
            resp = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 77,
                    "method": "tools/call",
                    "params": {
                        "name": "atmos_patch",
                        "arguments": {
                            "style_path": str(style_file),
                            "patches": "elements.radius_scale=0.82; render.samples=128",
                        },
                    },
                }
            )
            assert resp is not None
            self.assertFalse(resp["result"]["isError"])
            mcp_out = json.loads(resp["result"]["content"][0]["text"])
            self.assertTrue(mcp_out["ok"])
            updated = validate_style_dict(json.loads(style_file.read_text(encoding="utf-8")))
            self.assertAlmostEqual(updated["elements"]["radius_scale"], 0.82)
            self.assertEqual(updated["render"]["samples"], 128)

            # MCP fuzzy hint on typoed patch key
            bad_resp = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 78,
                    "method": "tools/call",
                    "params": {
                        "name": "atmos_patch",
                        "arguments": {
                            "style_path": str(style_file),
                            "patches": "bonds.raduis=0.2",
                        },
                    },
                }
            )
            assert bad_resp is not None
            self.assertTrue(bad_resp["result"]["isError"])
            self.assertIn("bonds.radius", bad_resp["result"]["content"][0]["text"])

            # Cross-target CLI patch fails fast (exit code 2) instead of silently dropping view changes
            proc_cross = subprocess.run(
                [sys.executable, "-m", "atmos_studio.cli", "patch", str(style_file), "view.preset=iso"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc_cross.returncode, 2)
            self.assertIn("style file", proc_cross.stderr)

            # Corrupt target JSON fails cleanly with exit code 2
            bad_json = td_path / "corrupt.style.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            proc_bad_json = subprocess.run(
                [sys.executable, "-m", "atmos_studio.cli", "patch", str(bad_json), "bonds.radius=0.14"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc_bad_json.returncode, 2)
            self.assertIn("ERROR:", proc_bad_json.stderr)

            # .view.json CLI & MCP list[str] patches roundtrip
            view_file = td_path / "demo.view.json"
            proc_v = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atmos_studio.cli",
                    "patch",
                    str(view_file),
                    "preset=top",
                    "ortho_scale=16.5",
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc_v.returncode, 0, f"stderr: {proc_v.stderr}")
            vw_saved = validate_view_dict(json.loads(view_file.read_text(encoding="utf-8")))
            self.assertEqual(vw_saved["preset"], "c")
            self.assertAlmostEqual(vw_saved["ortho_scale"], 16.5)

            resp_v = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 79,
                    "method": "tools/call",
                    "params": {
                        "name": "atmos_patch",
                        "arguments": {
                            "view_path": str(view_file),
                            "patches": ["dof_enabled=true", "dof_fstop=4.0"],
                        },
                    },
                }
            )
            assert resp_v is not None
            self.assertFalse(resp_v["result"]["isError"])
            vw_upd = validate_view_dict(json.loads(view_file.read_text(encoding="utf-8")))
            self.assertTrue(vw_upd["dof_enabled"])
            self.assertAlmostEqual(vw_upd["dof_fstop"], 4.0)

    def test_oneof_paths_array_coercion_idempotent_glow_and_view_fuzzy_isolation(self) -> None:
        # 1. oneOf object traversal: isosurfaces.*, material.by_element.<El>.*, bonds.single_color_pairs.*
        res = apply_patch_expressions(
            [
                "isosurfaces.enabled=true",
                "isosurfaces.isovalue=0.05",
                "material.by_element.Pt.roughness=0.25",
                "bonds.single_color_pairs.Pt-O=#1E7A56",
                'render.device_priority=["optix","cpu"]',
                'view.preset=" iso "',
            ],
            style={"schema_version": SCHEMA_VERSION},
            view={"schema_version": SCHEMA_VERSION},
        )
        st = validate_style_dict(res["style"])
        vw = validate_view_dict(res["view"])
        self.assertTrue(st["isosurfaces"]["enabled"])
        self.assertAlmostEqual(st["isosurfaces"]["isovalue"], 0.05)
        self.assertAlmostEqual(st["material"]["by_element"]["Pt"]["roughness"], 0.25)
        self.assertEqual(st["bonds"]["single_color_pairs"]["Pt-O"], "#1E7A56")
        self.assertEqual(st["render"]["device_priority"], ["OPTIX", "CPU"])
        self.assertEqual(vw["preset"], "iso")

        # 2. View fuzzy suggestions do NOT leak style shorthands like 'samples'
        with self.assertRaises(PatchError) as ctx_v:
            apply_patch_expressions("sampls=128", view={"schema_version": SCHEMA_VERSION}, default_target="view")
        self.assertNotIn("'samples'", str(ctx_v.exception))

        # 3. material.metal.preset=top does NOT alias to view preset 'c'
        with self.assertRaises(PatchError) as ctx_m:
            apply_patch_expressions("material.metal.preset=top", style={"schema_version": SCHEMA_VERSION})
        self.assertIn("studio", str(ctx_m.exception))
        self.assertNotIn("'c'", str(ctx_m.exception))

        # 4. Repeated glow=true is idempotent (no duplicate light_sources entries)
        st1 = apply_patch_expressions("atom[Pt].glow=true", style={"schema_version": SCHEMA_VERSION})["style"]
        st2 = apply_patch_expressions("atom[Pt].glow=true", style=st1)["style"]
        self.assertEqual(len(st2["light_sources"]), 1)

        # 5. Unsupported schema version raises PatchError cleanly
        with self.assertRaises(PatchError):
            apply_patch_expressions("bonds.radius=0.14", style={"schema_version": "2.0"})

    def test_mcp_patch_site_labels_persistence_from_input_path(self) -> None:
        cu_cif = str((REPO_ROOT / "examples" / "fcc_cu_bulk.cif").resolve())
        with tempfile.TemporaryDirectory(prefix="atmos_patch_site_") as td:
            style_file = Path(td) / "cu.style.json"
            resp = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 81,
                    "method": "tools/call",
                    "params": {
                        "name": "atmos_patch",
                        "arguments": {
                            "style_path": str(style_file),
                            "input_path": cu_cif,
                            "patches": "atom[0].color=#1E7A56",
                        },
                    },
                }
            )
            assert resp is not None
            self.assertFalse(resp["result"]["isError"])
            out = json.loads(resp["result"]["content"][0]["text"])
            self.assertTrue(out["ok"])
            saved = validate_style_dict(json.loads(style_file.read_text(encoding="utf-8")))
            self.assertTrue(saved["elements"]["site_colors"])
            self.assertIn("#1E7A56", saved["elements"]["site_colors"].values())


if __name__ == "__main__":
    unittest.main()
