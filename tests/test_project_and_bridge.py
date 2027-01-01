"""Tests for ``.atmos.json`` projects: core manifest, CLI / MCP project paths, the per-document bridge and the GUI."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
CU_BULK = EXAMPLES / "fcc_cu_bulk.cif"
BATIO3 = EXAMPLES / "04_perovskite_BaTiO3_2x2x2.cif"

# 4 Pt on a square layer at z = 10 and one CO above it (uids 0-3 Pt, 4 C, 5 O).
SLAB_POSCAR = """slab
1.0
8.0 0.0 0.0
0.0 8.0 0.0
0.0 0.0 20.0
Pt C O
4 1 1
Cartesian
0.0 0.0 10.0
4.0 0.0 10.0
0.0 4.0 10.0
4.0 4.0 10.0
2.0 2.0 12.0
2.0 2.0 13.15
"""

SLAB_PIPELINE = [
    {"id": "s1", "kind": "compute", "params": {"name": "height", "expr": "z - min(z)"}},
    {"id": "s2", "kind": "select", "params": {"name": "ads", "expr": "height > 1"}},
    {"id": "s3", "kind": "slice", "params": {"mode": "cart", "axis": "z", "center": 12.5, "thickness": 4.0}},
]
CO_PROBE = {"id": "p1", "kind": "distance", "atoms": [[4, [0, 0, 0]], [5, [0, 0, 0]]], "pinned": True, "label": "d(C-O)"}


def _write_slab(directory: Path, name: str = "slab.vasp") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(SLAB_POSCAR, encoding="utf-8")
    return path


def _make_project(
    project_path: Path,
    source: Path,
    *,
    pipeline: list[dict] | None = None,
    color_by: dict | None = None,
    probes: list[dict] | None = None,
    presentation: dict | None = None,
    replicate: tuple[float, float, float] = (1.0, 1.0, 1.0),
    boundary: list[float] | None = None,
    pbc_mode: str = "wrap",
) -> dict:
    from atmos_studio.core.project import build_project_dict, read_unit_frames, save_project

    unit = read_unit_frames(source)[0]
    project = build_project_dict(
        project_path=project_path,
        source_path=source,
        unit_structure=unit,
        replicate=replicate,
        boundary=boundary,
        pbc_mode=pbc_mode,
        pipeline=pipeline or [],
        color_by=color_by,
        probes=probes or [],
        presentation=presentation,
    )
    save_project(project_path, project)
    return project


def _slab_project(td: Path, **overrides: object) -> tuple[Path, Path]:
    source = _write_slab(td / "data")
    proj = td / "slab.atmos.json"
    kwargs: dict = {
        "pipeline": SLAB_PIPELINE,
        "color_by": {"column": "height", "cmap": "viridis", "scope": "all", "global_range": True},
        "probes": [CO_PROBE],
        "replicate": (2.0, 1.0, 1.0),
        "presentation": {
            "atom_overrides": {
                "colors": {"5@1,0,0": "#1e7a56", "0": "#AA0000"},
                "lights": [{"atom": "4", "color": "#88CCAA", "intensity": 1.5, "halo": 0.5}],
            }
        },
    }
    kwargs.update(overrides)
    _make_project(proj, source, **kwargs)  # type: ignore[arg-type]
    return proj, source


def _rpc(name: str, arguments: dict) -> dict:
    from atmos_studio.mcp_server import handle_rpc_request

    resp = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}})
    assert resp is not None
    return resp["result"]


def _rpc_json(name: str, arguments: dict) -> dict:
    res = _rpc(name, arguments)
    if res.get("isError"):
        raise AssertionError(res["content"][0]["text"])
    text = next(c["text"] for c in res["content"] if c.get("type") == "text")
    return json.loads(text)


def _cli(argv: list[str]) -> tuple[int, str, str]:
    from atmos_studio.cli import main as cli_main

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli_main(argv)
    return int(code), out.getvalue(), err.getvalue()


class TestProjectCore(unittest.TestCase):
    def test_core_module_imports_neither_qt_nor_blender(self) -> None:
        code = (
            "import json, sys, tempfile\n"
            "from pathlib import Path\n"
            "import atmos_studio.core.project as P\n"
            "td = Path(tempfile.mkdtemp())\n"
            f"src = Path({str(CU_BULK)!r})\n"
            "proj = td / 'cu.atmos.json'\n"
            "unit = P.read_unit_frames(src)[0]\n"
            "P.save_project(proj, P.build_project_dict(project_path=proj, source_path=src, unit_structure=unit,\n"
            "    pipeline=[{'id': 's1', 'kind': 'compute', 'params': {'name': 'h', 'expr': 'z'}}],\n"
            "    color_by={'column': 'h', 'cmap': 'cividis'}))\n"
            "ev = P.evaluate_project(proj)\n"
            "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('PySide6', 'bpy', 'shiboken6'))\n"
            "print(json.dumps({'bad': bad, 'n': len(ev.structure['symbols'])}))\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(data["bad"], [])
        self.assertGreater(data["n"], 0)

    def test_hill_formula_and_fingerprint(self) -> None:
        from atmos_studio.core.project import hill_formula, structure_fingerprint

        self.assertEqual(hill_formula(["Pt"] * 36 + ["O", "C", "O", "H"]), "C1H1O2Pt36")
        self.assertEqual(hill_formula(["O", "Ti", "Ba", "O", "O"]), "Ba1O3Ti1")
        self.assertEqual(hill_formula([]), "")
        self.assertEqual(structure_fingerprint({"symbols": ["H", "O", "H"]}), {"n_atoms": 3, "formula": "H2O1"})

    def test_schema_round_trip_with_relative_source(self) -> None:
        from atmos_studio.core.project import (
            PROJECT_SCHEMA_VERSION,
            is_project_path,
            load_project,
            save_project,
            source_path_for,
            validate_project_dict,
        )

        with tempfile.TemporaryDirectory(prefix="atmos_proj_rt_") as tmp:
            td = Path(tmp)
            proj, source = _slab_project(td)
            raw = json.loads(proj.read_text(encoding="utf-8"))
            self.assertEqual(raw["schema_version"], PROJECT_SCHEMA_VERSION)
            self.assertEqual(raw["source"]["path"], "data/slab.vasp")
            self.assertEqual(raw["source"]["fingerprint"], {"n_atoms": 6, "formula": "C1O1Pt4"})
            self.assertEqual(len(raw["source"]["sha256"]), 64)
            self.assertEqual(raw["presentation"]["atom_overrides"]["colors"], {"5@1,0,0": "#1E7A56", "0": "#AA0000"})

            loaded = load_project(proj)
            self.assertEqual(validate_project_dict(loaded), loaded)
            self.assertEqual([s["kind"] for s in loaded["pipeline"]], ["compute", "select", "slice"])
            self.assertEqual(loaded["probes"][0]["atoms"], [[4, [0, 0, 0]], [5, [0, 0, 0]]])
            first = proj.read_bytes()
            save_project(proj, loaded)
            self.assertEqual(proj.read_bytes(), first)

            # The manifest and its data move together: the relative source path still resolves
            moved = td / "moved"
            moved.mkdir()
            shutil.move(str(proj), moved / proj.name)
            shutil.move(str(td / "data"), moved / "data")
            self.assertEqual(source_path_for(load_project(moved / proj.name), moved / proj.name), (moved / "data" / "slab.vasp").resolve())
            self.assertFalse(source.exists())

            self.assertTrue(is_project_path(moved / proj.name))
            plain = td / "renamed.json"
            shutil.copy(moved / proj.name, plain)
            self.assertTrue(is_project_path(plain))
            style_like = td / "s.json"
            style_like.write_text('{"schema_version": "1.0"}', encoding="utf-8")
            self.assertFalse(is_project_path(style_like))

    def test_validation_rejects_bad_fields(self) -> None:
        from atmos_studio.core.project import ProjectError, validate_project_dict

        base = {"schema_version": "atmos.project.v1", "source": {"path": "a.cif"}}
        self.assertEqual(validate_project_dict(base)["expansion"]["pbc_mode"], "wrap")
        for bad, field in (
            ({**base, "extra": 1}, "extra"),
            ({**base, "schema_version": "atmos.project.v0"}, "schema_version"),
            ({**base, "expansion": {"pbc_mode": "fold"}}, "pbc_mode"),
            ({**base, "expansion": {"boundary": [0, 1, 0.5, 0.2, 0, 1]}}, "boundary"),
            ({**base, "pipeline": [{"id": "s1", "kind": "compute", "params": {"name": "x", "expr": "__import__('os')"}}]}, "pipeline"),
            ({**base, "color_by": {"cmap": "jet"}}, "cmap"),
            ({**base, "presentation": {"atom_overrides": {"colors": {"1@x": "#FFFFFF"}}}}, "colors"),
            ({**base, "presentation": {"atom_overrides": {"colors": {"1": "red"}}}}, "colors"),
            ({**base, "presentation": {"style_overrides": {"cell": {"enabled": False}}}}, "style_overrides"),
            ({**base, "presentation": {"style": {}, "style_ref": "default"}}, "style"),
        ):
            with self.assertRaises(ProjectError, msg=field) as ctx:
                validate_project_dict(bad)
            self.assertIn(field, str(ctx.exception))

    def test_missing_source_names_expected_path(self) -> None:
        from atmos_studio.core.project import ProjectSourceError, load_project, verify_source

        with tempfile.TemporaryDirectory(prefix="atmos_proj_missing_") as tmp:
            td = Path(tmp)
            proj, source = _slab_project(td)
            source.unlink()
            with self.assertRaises(ProjectSourceError) as ctx:
                verify_source(load_project(proj), proj)
            err = ctx.exception
            self.assertIsInstance(err, FileNotFoundError)
            self.assertIsInstance(err, ValueError)
            self.assertEqual(err.expected_path, source.resolve())
            self.assertIn(str(source.resolve()), str(err))

    def test_fingerprint_mismatch_and_sha_warning(self) -> None:
        from atmos_studio.core.project import (
            ProjectFingerprintError,
            check_project,
            load_project,
            read_unit_frames,
            structure_fingerprint,
            verify_source,
        )

        with tempfile.TemporaryDirectory(prefix="atmos_proj_fp_") as tmp:
            td = Path(tmp)
            src = td / "structure.cif"
            shutil.copy(CU_BULK, src)
            proj = td / "cu.atmos.json"
            _make_project(proj, src)

            # Same atoms, different bytes: a warning, or an error with verify_hash=True
            with open(src, "a", encoding="utf-8") as fh:
                fh.write("\n# re-saved\n")
            _path, _frames, warnings = verify_source(load_project(proj), proj)
            self.assertEqual(len(warnings), 1)
            self.assertIn("SHA-256", warnings[0])
            with self.assertRaises(ProjectFingerprintError):
                verify_source(load_project(proj), proj, verify_hash=True)
            with self.assertRaises(ProjectFingerprintError):
                check_project(proj, strict=True)

            # A different structure under the same name is rejected with expected vs actual
            shutil.copy(BATIO3, src)
            with self.assertRaises(ProjectFingerprintError) as ctx:
                verify_source(load_project(proj), proj)
            err = ctx.exception
            self.assertEqual(err.expected, structure_fingerprint(read_unit_frames(CU_BULK)[0]))
            self.assertEqual(err.actual, structure_fingerprint(read_unit_frames(BATIO3)[0]))
            self.assertNotEqual(err.expected, err.actual)
            self.assertIn("expected", str(err))
            self.assertIn(str(err.expected["n_atoms"]), str(err))
            self.assertIn(str(err.actual["n_atoms"]), str(err))

    def test_rfc7396_merge_patch_and_diff(self) -> None:
        from atmos_studio.core.project import rfc7396_diff, rfc7396_merge_patch

        target = {"a": "b", "c": {"d": "e", "f": "g"}, "l": [1, 2]}
        patch = {"a": "z", "c": {"f": None, "h": {"i": 1}}, "l": [3]}
        snapshot = json.dumps(target, sort_keys=True)
        merged = rfc7396_merge_patch(target, patch)
        self.assertEqual(merged, {"a": "z", "c": {"d": "e", "h": {"i": 1}}, "l": [3]})
        self.assertEqual(json.dumps(target, sort_keys=True), snapshot)  # inputs untouched
        self.assertEqual(rfc7396_merge_patch({"a": 1}, ["x"]), ["x"])
        self.assertEqual(rfc7396_merge_patch("text", {"a": None, "b": 2}), {"b": 2})
        self.assertEqual(rfc7396_merge_patch({"a": {"b": 1}}, {"a": None}), {})

        src = {"bonds": {"radius": 0.12, "mode": "table", "cutoffs": {"C-H": 1.25}}, "cell": {"enabled": True}, "x": 1}
        dst = {"bonds": {"radius": 0.2, "mode": "table", "cutoffs": {}}, "cell": {"enabled": True}, "y": [1]}
        d = rfc7396_diff(src, dst)
        self.assertEqual(d, {"bonds": {"radius": 0.2, "cutoffs": {"C-H": None}}, "x": None, "y": [1]})
        self.assertEqual(rfc7396_merge_patch(src, d), dst)
        self.assertEqual(rfc7396_diff(src, src), {})

    def test_style_ref_overrides_and_sha_warning(self) -> None:
        from atmos_studio.cli import resolve_style_path
        from atmos_studio.core.project import (
            ProjectError,
            file_sha256,
            load_project,
            project_style,
            set_project_style,
        )

        with tempfile.TemporaryDirectory(prefix="atmos_proj_style_") as tmp:
            td = Path(tmp)
            look = td / "styles" / "look.style.json"
            look.parent.mkdir()
            shutil.copy(resolve_style_path("default"), look)
            proj, _source = _slab_project(
                td,
                presentation={
                    "style_ref": "styles/look.style.json",
                    "style_ref_sha256": file_sha256(look),
                    "style_overrides": {"cell": {"enabled": False}, "elements": {"colors": {"Ni": None}}},
                },
            )
            project = load_project(proj)
            warnings: list[str] = []
            style = project_style(project, proj, warnings=warnings)
            self.assertEqual(warnings, [])
            self.assertFalse(style["cell"]["enabled"])
            self.assertNotIn("Ni", style["elements"]["colors"])
            self.assertEqual(style["elements"]["colors"]["Co"], "#3C8DBC")

            # Storing an edited look keeps the reference and records only the difference
            edited = json.loads(json.dumps(style))
            edited["bonds"]["radius"] = 0.2
            set_project_style(project, proj, edited)
            self.assertEqual(project["presentation"]["style_ref"], "styles/look.style.json")
            self.assertEqual(project["presentation"]["style_overrides"]["bonds"], {"radius": 0.2})
            self.assertNotIn("style", project["presentation"])
            self.assertEqual(project_style(project, proj)["bonds"]["radius"], 0.2)

            # The referenced file changed: warning by default, error when strict
            look.write_text(json.dumps(json.loads(look.read_text(encoding="utf-8"))), encoding="utf-8")
            warnings = []
            project_style(project, proj, warnings=warnings)
            self.assertEqual(len(warnings), 1)
            self.assertIn("changed", warnings[0])
            with self.assertRaises(ProjectError):
                project_style(project, proj, strict=True)

            # A built-in style name is accepted as a reference
            project["presentation"].update({"style_ref": "default", "style_ref_sha256": None, "style_overrides": {}})
            self.assertEqual(project_style(project, proj)["name"], "default")

    def test_evaluate_project_end_to_end(self) -> None:
        from atmos_studio.core.project import AtomKeyMap, evaluate_project

        with tempfile.TemporaryDirectory(prefix="atmos_proj_eval_") as tmp:
            proj, _source = _slab_project(Path(tmp))
            ev = evaluate_project(proj)
            st = ev.structure

            # replicate 2x1x1 -> 12 atoms; the slab slice keeps C and O of both copies
            self.assertEqual(sorted(st["symbols"]), ["C", "C", "O", "O"])
            keymap = AtomKeyMap(st)
            self.assertEqual(sorted(keymap.key(i) for i in range(len(keymap))), ["4", "4@1,0,0", "5", "5@1,0,0"])
            self.assertEqual(ev.pipeline_diagnostics["s2"].split(":")[0], "@ads")
            self.assertEqual(sorted(st["named_selections"]["ads"]), [0, 1, 2, 3])

            # Computed column carried through expansion + slice and used for property colors
            heights = dict(zip((keymap.key(i) for i in range(4)), st["scalars"]["height"]))
            self.assertAlmostEqual(heights["4"], 2.0, places=6)
            self.assertAlmostEqual(heights["5@1,0,0"], 3.15, places=6)
            self.assertEqual(len(st["color_by_colors"]), 4)
            self.assertTrue(all(isinstance(c, str) and c.startswith("#") for c in st["color_by_colors"]))
            cmap, lo, hi, _title = ev.colormap_info  # type: ignore[misc]
            self.assertEqual(cmap, "viridis")
            self.assertAlmostEqual(lo, 2.0, places=6)
            self.assertAlmostEqual(hi, 3.15, places=6)
            self.assertEqual(st["color_by"]["cmap"], "viridis")

            # Anchor-keyed overrides land on the right display index; overrides on sliced-away atoms warn
            self.assertEqual(st["atom_colors"], {str(keymap.index("5@1,0,0")): "#1E7A56"})
            self.assertTrue(any("atom_overrides.colors" in w for w in ev.warnings))
            self.assertEqual(
                st["light_sources"], [{"index": keymap.index("4"), "color": "#88CCAA", "intensity": 1.5, "halo": 0.5}]
            )

            # Pinned probe -> annotation over the home C and O
            want = sorted([keymap.index("4"), keymap.index("5")])
            anns = [a for a in ev.style.get("annotations", []) if sorted(a.get("indices", [])) == want]
            self.assertEqual(len(anns), 1)
            self.assertNotIn("probe_id", anns[0])
            self.assertEqual(len(ev.probes), 1)

    def test_boundary_and_raw_mode(self) -> None:
        from atmos_studio.core.project import evaluate_project

        from atmos_studio.core.project import AtomKeyMap

        with tempfile.TemporaryDirectory(prefix="atmos_proj_bnd_") as tmp:
            td = Path(tmp)
            raw, _ = _slab_project(td / "raw", pipeline=[], color_by=None, probes=[], presentation={}, replicate=(1.0, 1.0, 1.0), pbc_mode="raw")
            self.assertEqual(len(evaluate_project(raw).structure["symbols"]), 6)

            # A fractional boundary along a; C and O sit inside the cell, so the slab slice keeps both copies
            bnd, _ = _slab_project(td / "bnd", boundary=[0.0, 2.0, 0.0, 1.0, 0.0, 1.0])
            ev = evaluate_project(bnd)
            keymap = AtomKeyMap(ev.structure)
            self.assertEqual(sorted(keymap.key(i) for i in range(len(keymap))), ["4", "4@1,0,0", "5", "5@1,0,0"])
            self.assertEqual(ev.project["expansion"]["boundary"], [0.0, 2.0, 0.0, 1.0, 0.0, 1.0])


class TestProjectCli(unittest.TestCase):
    def test_validate_and_inspect(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_proj_cli_") as tmp:
            td = Path(tmp)
            proj, source = _slab_project(td)
            code, out, _err = _cli(["validate", str(proj)])
            self.assertEqual(code, 0, out)
            self.assertIn("OK", out)
            self.assertIn("C1O1Pt4", out)
            self.assertIn("3 pipeline step", out)

            code, out, _err = _cli(["inspect", str(proj), "--json"])
            self.assertEqual(code, 0)
            info = json.loads(out)
            self.assertEqual(info["atom_count"], 4)
            self.assertEqual(info["project"]["pipeline_steps"], 3)
            self.assertEqual(info["project"]["probes"], 1)
            self.assertEqual(info["project"]["color_by"]["cmap"], "viridis")

            with open(source, "a", encoding="utf-8") as fh:
                fh.write("\n")
            code, _out, err = _cli(["validate", str(proj)])
            self.assertEqual(code, 0)
            self.assertIn("SHA-256", err)
            code, _out, _err = _cli(["validate", "--strict", str(proj)])
            self.assertNotEqual(code, 0)

            source.unlink()
            code, out, err = _cli(["validate", str(proj)])
            self.assertNotEqual(code, 0)
            self.assertIn(str(source.resolve()), out + err)

    def test_render_rejects_expansion_flags(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_proj_cli_flags_") as tmp:
            proj, _ = _slab_project(Path(tmp))
            code, _out, err = _cli(["render", str(proj), "-o", str(Path(tmp) / "x.png"), "--replicate", "2", "2", "1"])
            self.assertEqual(code, 2)
            self.assertIn("--replicate", err)
            code, _out, err = _cli(["inspect", str(proj), "--boundary", "0", "1", "0", "1", "0", "2"])
            self.assertEqual(code, 2)
            self.assertIn("--boundary", err)

    def test_colorbar_drawn_in_png_postprocess(self) -> None:
        from PIL import Image

        from atmos_studio.cli import _postprocess_rendered_png
        from atmos_studio.core.project import evaluate_project

        with tempfile.TemporaryDirectory(prefix="atmos_proj_cbar_") as tmp:
            td = Path(tmp)
            proj, _ = _slab_project(td)
            ev = evaluate_project(proj)
            payload = dict(ev.structure)
            payload.pop("annotations", None)
            args = argparse.Namespace(
                background="transparent",
                dpi=None,
                legend=False,
                radius_scale=1.0,
                bond_color=None,
                no_cell=False,
                crop_z=None,
                view="iso",
                fit_view=False,
                project_overlays={},
            )
            style = {k: v for k, v in ev.style.items() if k != "annotations"}

            def alpha_sum(with_colorbar: bool) -> int:
                png = td / f"blank_{int(with_colorbar)}.png"
                Image.new("RGBA", (400, 300), (0, 0, 0, 0)).save(png)
                pl = dict(payload)
                if not with_colorbar:
                    pl.pop("color_by_colors", None)
                    pl.pop("color_by", None)
                    pl.pop("light_sources", None)
                _postprocess_rendered_png(png, pl, style, args)
                with Image.open(png) as im:
                    return int(np.asarray(im.convert("RGBA"))[:, :, 3].astype(np.int64).sum())

            payload.pop("light_sources", None)
            self.assertEqual(alpha_sum(False), 0)
            self.assertGreater(alpha_sum(True), 0)

    def test_real_blender_render_of_project(self) -> None:
        from atmos_studio.cli import find_blender_executable

        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            blender_exe = None
        if blender_exe is None:
            self.skipTest("Blender executable not found")

        import atmos_studio.viewport3d as vp3d
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="atmos_proj_render_") as tmp:
            td = Path(tmp)
            proj, _ = _slab_project(td)
            out = td / "render.png"
            with mock.patch.object(vp3d, "render_colorbar_overlay", wraps=vp3d.render_colorbar_overlay) as cbar:
                code, out_txt, err_txt = _cli(["render", str(proj), "-o", str(out), "--resolution", "320", "240", "--samples", "4"])
            self.assertEqual(code, 0, out_txt[-3000:] + err_txt[-3000:])
            self.assertTrue(out.is_file())
            self.assertGreaterEqual(cbar.call_count, 1)
            self.assertEqual(cbar.call_args.args[1], "viridis")
            with Image.open(out) as im:
                self.assertEqual(im.size, (320, 240))
                arr = np.asarray(im.convert("RGBA"))
            self.assertGreater(int((arr[:, :, 3] > 0).sum()), 500)
            self.assertGreater(float(arr[:, :, :3].std()), 1.0)


class TestBridgeAndMcp(unittest.TestCase):
    def test_doc_id_and_bridge_round_trip_with_mismatch(self) -> None:
        from atmos_studio.core.spatial import (
            BRIDGE_SCHEMA_VERSION,
            bridge_file_path,
            doc_id_for_path,
            load_bridge_v2_state,
            write_bridge_v2_state,
        )

        with tempfile.TemporaryDirectory(prefix="atmos_bridge_") as tmp:
            td = Path(tmp)
            root = td / "bridge"
            src = td / "Pt 111.vasp"
            src.write_text(SLAB_POSCAR, encoding="utf-8")
            doc_id = doc_id_for_path(src)
            self.assertRegex(doc_id, r"^pt_111_[0-9a-f]{8}$")
            self.assertEqual(doc_id, doc_id_for_path(str(src)))
            self.assertNotEqual(doc_id, doc_id_for_path(td / "other" / src.name))
            self.assertTrue(doc_id_for_path(td / "01_Pt.atmos.json").startswith("01_pt_"))
            with self.assertRaises(ValueError):
                bridge_file_path("../escape", root=root)

            self.assertEqual(load_bridge_v2_state(src, root=root), (None, None))
            fp = {"n_atoms": 6, "formula": "C1O1Pt4"}
            path = write_bridge_v2_state(
                source_path=src,
                sha256="a" * 64,
                fingerprint=fp,
                selected_indices=[4, 5],
                selected_uids=[(4, (0, 0, 0)), (5, (0, 0, 0))],
                probes=[CO_PROBE],
                pipeline_len=3,
                root=root,
            )
            self.assertEqual(path, bridge_file_path(doc_id, root=root))
            state, err = load_bridge_v2_state(src, expected_fingerprint=fp, expected_sha256="A" * 64, root=root)
            self.assertIsNone(err)
            assert state is not None
            self.assertEqual(state["schema_version"], BRIDGE_SCHEMA_VERSION)
            self.assertEqual(state["selected_uids"], [[4, [0, 0, 0]], [5, [0, 0, 0]]])
            self.assertEqual(state["pipeline_len"], 3)

            state, err = load_bridge_v2_state(src, expected_fingerprint={"n_atoms": 108, "formula": "Cu108"}, root=root)
            self.assertIsNone(state)
            self.assertIn("different structure", str(err))
            state, err = load_bridge_v2_state(src, expected_sha256="b" * 64, root=root)
            self.assertIsNone(state)
            self.assertIn("SHA-256", str(err))

            # A project's bridge file is found from its source path too
            proj = td / "pt.atmos.json"
            write_bridge_v2_state(source_path=src, manifest_path=proj, fingerprint=fp, selected_indices=[1], root=root)
            state, err = load_bridge_v2_state(proj, root=root)
            self.assertIsNone(err)
            self.assertEqual(state["manifest_path"], str(proj.resolve()))  # type: ignore[index]

    def test_mcp_inspect_look_patch_validate_with_project(self) -> None:
        from atmos_studio.core.project import AtomKeyMap, evaluate_project, file_sha256, load_project
        from atmos_studio.core.spatial import write_bridge_v2_state

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_proj_") as tmp, mock.patch.object(Path, "home", return_value=Path(tmp)):
            td = Path(tmp)
            proj, source = _slab_project(td / "work")
            ev = evaluate_project(proj)
            keymap = AtomKeyMap(ev.structure)

            insp = _rpc_json("atmos_inspect", {"path": str(proj), "check": False})
            self.assertEqual(insp["atom_count"], 4)
            self.assertEqual(insp["project"]["pipeline_steps"], 3)

            # Without a bridge file, include_selection cleanly omits selection (no legacy fallback)
            insp = _rpc_json("atmos_inspect", {"path": str(proj), "check": False, "include_selection": True})
            self.assertNotIn("selection", insp)
            self.assertNotIn("selection_skipped", insp)

            # Bridge v2 for the project wins and is mapped by atom anchor
            fp = ev.project["source"]["fingerprint"]
            write_bridge_v2_state(
                source_path=source,
                manifest_path=proj,
                sha256=file_sha256(source),
                fingerprint=fp,
                selected_uids=[(5, (1, 0, 0)), (4, (0, 0, 0))],
                pipeline_len=3,
            )
            insp = _rpc_json("atmos_inspect", {"path": str(proj), "check": False, "include_selection": True})
            self.assertEqual(insp["selection"]["source"], "bridge")
            self.assertEqual(insp["selection"]["indices"], [keymap.index("5@1,0,0"), keymap.index("4")])

            # A bridge written for another structure is reported, never used
            write_bridge_v2_state(source_path=source, manifest_path=proj, fingerprint={"n_atoms": 1, "formula": "Cu1"}, selected_indices=[0])
            insp = _rpc_json("atmos_inspect", {"path": str(proj), "check": False, "include_selection": True})
            self.assertNotIn("selection", insp)
            self.assertIn("different structure", insp["selection_skipped"])

            look = _rpc("atmos_look", {"path": str(proj), "size": 256, "check": False})
            self.assertFalse(look.get("isError"), look["content"][0].get("text"))
            look_info = json.loads(next(c["text"] for c in look["content"] if c["type"] == "text"))
            self.assertEqual(look_info["project"]["pipeline_steps"], 3)
            self.assertTrue(any(c["type"] == "image" for c in look["content"]))
            bad_look = _rpc("atmos_look", {"path": str(proj), "sync_gui": True})
            self.assertTrue(bad_look["isError"])

            patched = _rpc_json(
                "atmos_patch",
                {"patches": ["@sel.color=#2C6E91", "cell.enabled=false"], "input_path": str(proj), "selection": [keymap.index("4")]},
            )
            self.assertTrue(patched["project_written"])
            saved = load_project(proj)
            self.assertEqual(saved["presentation"]["atom_overrides"]["colors"]["4"], "#2C6E91")
            self.assertFalse(evaluate_project(proj).style["cell"]["enabled"])

            val = _rpc_json("atmos_validate", {"paths": [str(proj)]})
            self.assertTrue(val["ok"])
            self.assertEqual(val["results"][0]["kind"], "project")
            source.unlink()
            val = _rpc_json("atmos_validate", {"paths": [str(proj)]})
            self.assertFalse(val["ok"])
            self.assertIn(str(source.resolve()), val["results"][0]["error"])


try:
    from atmos_studio.qt_gui import HAS_PYSIDE6
except ImportError:  # pragma: no cover - optional GUI dependency
    HAS_PYSIDE6 = False


def _process_until(app, predicate, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestProjectGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_project_settings_")
        cls._orig_qs_format = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls._qs_tmp_dir.name)
        cls.app = QApplication.instance() or QApplication([])
        apply_studio_theme(cls.app)

    @classmethod
    def tearDownClass(cls) -> None:
        from PySide6.QtCore import QSettings

        QSettings.setDefaultFormat(cls._orig_qs_format)
        cls._qs_tmp_dir.cleanup()

    def _window(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda payload: None  # type: ignore[method-assign]
        return win

    def _close(self, win) -> None:
        win.close()
        self.app.processEvents()

    @staticmethod
    def _n_atoms(win) -> int:
        return len(win._structure_cache["symbols"]) if win._structure_cache is not None else -1

    def test_save_and_reopen_project_restores_document(self) -> None:
        from atmos_studio.core.project import AtomKeyMap, evaluate_project, load_project
        from atmos_studio.core.pipeline import pipeline_to_dicts
        from atmos_studio.viewport3d import preset_to_quat

        with tempfile.TemporaryDirectory(prefix="atmos_gui_proj_") as tmp:
            td = Path(tmp)
            src = td / "cu.cif"
            shutil.copy(CU_BULK, src)
            proj_path = td / "cu_study.atmos.json"

            win = self._window()
            try:
                win.open_path(str(src))
                self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
                n0 = self._n_atoms(win)

                # Boundary: two cells along c
                win.spin_rep_z.setValue(2.0)
                self.assertTrue(_process_until(self.app, lambda: self._n_atoms(win) == 2 * n0))

                win.apply_pipeline_action("add_pipeline_step", kind="compute", params={"name": "height", "expr": "z - min(z)"})
                self.assertTrue(_process_until(self.app, lambda: win.combo_color_by.findData("height") >= 0))
                win.apply_pipeline_action("add_pipeline_step", kind="slice", params={"mode": "cart", "axis": "z", "thickness": 3.0})
                self.assertTrue(_process_until(self.app, lambda: 0 < self._n_atoms(win) < 2 * n0))
                n_sliced = self._n_atoms(win)

                win.combo_color_by.setCurrentIndex(win.combo_color_by.findData("height"))
                win.combo_z_colormap.setCurrentText("viridis")
                self.app.processEvents()
                self.assertEqual(win._color_by_state()["column"], "height")

                win.doc.set_structure(win._structure_cache)
                probe = win.doc.add_probe(indices=[0, 1], pinned=True, label="d01")
                win._custom_atom_colors[2] = "#1E7A56"
                win._vp_scene.quat = preset_to_quat("side-oblique")
                win._use_interactive_cam = True
                quat = tuple(float(v) for v in win._vp_scene.quat)
                anchor2 = AtomKeyMap(win._structure_cache).key(2)
                anchors01 = [AtomKeyMap(win._structure_cache).key(i) for i in (0, 1)]

                saved = win.save_project_file(td / "cu_study")
                self.assertEqual(saved, proj_path.resolve())
                self.assertEqual(win._project_path, proj_path.resolve())
                pipeline_before = pipeline_to_dicts(win.doc.pipeline)
            finally:
                self._close(win)

            data = load_project(proj_path)
            self.assertEqual(data["source"]["path"], "cu.cif")
            self.assertEqual(data["source"]["fingerprint"]["n_atoms"], n0)
            self.assertEqual(data["expansion"]["replicate"], [1.0, 1.0, 2.0])
            self.assertIsNone(data["expansion"]["boundary"])
            self.assertEqual(data["expansion"]["pbc_mode"], "wrap")
            self.assertEqual([s["kind"] for s in data["pipeline"]], ["compute", "slice"])
            self.assertEqual(data["color_by"]["column"], "height")
            self.assertEqual(data["color_by"]["cmap"], "viridis")
            self.assertEqual([p["id"] for p in data["probes"]], [probe.id])
            self.assertTrue(data["probes"][0]["pinned"])
            self.assertEqual(data["presentation"]["atom_overrides"]["colors"], {anchor2: "#1E7A56"})
            self.assertIn("view", data["presentation"])
            self.assertIn("style", data["presentation"])
            self.assertNotIn("camera", data["presentation"]["editor"])

            # Headless evaluation of the GUI's project shows the same atoms and colors
            ev = evaluate_project(proj_path)
            self.assertEqual(len(ev.structure["symbols"]), n_sliced)
            self.assertEqual(len(ev.structure["color_by_colors"]), n_sliced)
            self.assertEqual(ev.structure["atom_colors"], {str(AtomKeyMap(ev.structure).index(anchor2)): "#1E7A56"})
            keymap_ev = AtomKeyMap(ev.structure)
            want_idx = sorted(keymap_ev.index(k) for k in anchors01)
            self.assertTrue(any(sorted(a.get("indices", [])) == want_idx for a in ev.style.get("annotations", [])))

            # Reopen in a fresh window
            win2 = self._window()
            try:
                win2.open_path(str(proj_path))
                self.assertTrue(_process_until(self.app, lambda: win2._project_path == proj_path.resolve()))
                self.assertEqual(self._n_atoms(win2), n_sliced)
                self.assertEqual(pipeline_to_dicts(win2.doc.pipeline), pipeline_before)
                self.assertEqual(win2.spin_rep_z.value(), 2.0)
                self.assertEqual(win2.spin_rep_min_z.value(), 0.0)
                self.assertTrue(win2.chk_wrap.isChecked())
                state = win2._color_by_state()
                self.assertEqual((state["column"], state["cmap"]), ("height", "viridis"))
                self.assertEqual([p.id for p in win2.doc.probes], [probe.id])
                self.assertTrue(win2.doc.probes[0].pinned)
                self.assertEqual(win2._custom_atom_colors, {AtomKeyMap(win2._structure_cache).index(anchor2): "#1E7A56"})
                np.testing.assert_allclose(np.asarray(win2._vp_scene.quat, dtype=float), np.asarray(quat), atol=1e-5)
                self.assertFalse(win2._history.can_undo)  # opening a project starts a fresh undo history

                # Ctrl+S writes back to the open project without a dialog
                win2.combo_z_colormap.setCurrentText("plasma")
                self.app.processEvents()
                with mock.patch("atmos_studio.qt_gui.window.QFileDialog") as dlg:
                    self.assertEqual(win2.save_project(), proj_path.resolve())
                    dlg.getSaveFileName.assert_not_called()
                self.assertEqual(load_project(proj_path)["color_by"]["cmap"], "plasma")

                # Save As asks for a file and adopts it
                other = td / "copy"
                with mock.patch("atmos_studio.qt_gui.window.QFileDialog") as dlg:
                    dlg.getSaveFileName.return_value = (str(other), "ATMOS projects (*.atmos.json)")
                    self.assertEqual(win2.save_project_as(), (td / "copy.atmos.json").resolve())
                self.assertEqual(win2._project_path, (td / "copy.atmos.json").resolve())
                self.assertEqual(load_project(td / "copy.atmos.json")["pipeline"], load_project(proj_path)["pipeline"])

                # Opening a plain structure leaves project mode; wait for its async inspect to finish before temp cleanup
                seen_seqs: list[int] = []
                _on_done = lambda seq, *_rest: seen_seqs.append(int(seq))
                win2._bridge.inspect_done.connect(_on_done)
                try:
                    win2.open_path(str(src))
                    self.assertIsNone(win2._project_path)
                    target_seq = int(win2._inspect_seq)
                    self.assertTrue(_process_until(self.app, lambda: target_seq in seen_seqs))
                finally:
                    win2._bridge.inspect_done.disconnect(_on_done)
            finally:
                self._close(win2)

    def test_open_project_errors_keep_current_document(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_gui_proj_err_") as tmp:
            td = Path(tmp)
            proj, source = _slab_project(td)
            fp_src = td / "cu.cif"
            shutil.copy(CU_BULK, fp_src)
            fp_proj = td / "cu.atmos.json"
            _make_project(fp_proj, fp_src)
            shutil.copy(BATIO3, fp_src)  # same name, different structure
            source.unlink()

            win = self._window()
            try:
                win.open_path(str(CU_BULK))
                self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
                cache_before = win._structure_cache
                input_before = win.entry_input.text()
                for path, needle in ((proj, str(source.resolve())), (fp_proj, "does not match")):
                    with mock.patch("atmos_studio.qt_gui.window.QMessageBox") as box:
                        win.open_path(str(path))
                        self.app.processEvents()
                        self.assertEqual(box.critical.call_count, 1)
                        self.assertIn(needle, box.critical.call_args.args[2])
                    self.assertIs(win._structure_cache, cache_before)
                    self.assertEqual(win.entry_input.text(), input_before)
                    self.assertIsNone(win._project_path)
                    self.assertIsNone(win._pending_project_restore)
                with mock.patch("atmos_studio.qt_gui.window.QFileDialog") as dlg:
                    dlg.getSaveFileName.return_value = ("", "")
                    self.assertIsNone(win.save_project())
            finally:
                self._close(win)

    def test_gui_publishes_bridge_for_agents(self) -> None:
        from atmos_studio.core.project import AtomKeyMap, evaluate_project
        from atmos_studio.core.spatial import bridge_file_path, doc_id_for_path, load_bridge_v2_state

        with tempfile.TemporaryDirectory(prefix="atmos_gui_bridge_") as tmp, mock.patch.object(Path, "home", return_value=Path(tmp)):
            td = Path(tmp)
            proj, _source = _slab_project(td / "work")
            win = self._window()
            try:
                win._emit_spatial_feedback_to_disk = True
                win.open_path(str(proj))
                self.assertTrue(_process_until(self.app, lambda: win._project_path == proj.resolve()))
                keymap = AtomKeyMap(win._structure_cache)
                pick = keymap.index("5@1,0,0")
                win._selected_atoms = {pick}
                win._selection_order = [pick]
                win._sync_document()
                bridge = bridge_file_path(doc_id_for_path(proj))
                self.assertTrue(_process_until(self.app, lambda: bridge.is_file(), timeout_s=5.0))
                self.assertTrue(
                    _process_until(
                        self.app,
                        lambda: json.loads(bridge.read_text(encoding="utf-8")).get("selected_uids") == [[5, [1, 0, 0]]],
                        timeout_s=5.0,
                    )
                )
                state, err = load_bridge_v2_state(proj, expected_fingerprint={"n_atoms": 6, "formula": "C1O1Pt4"})
                self.assertIsNone(err)
                assert state is not None
                self.assertEqual(state["manifest_path"], str(proj.resolve()))
                self.assertEqual(state["pipeline_len"], 3)
                self.assertEqual([p["id"] for p in state["probes"]], ["p1"])

                insp = _rpc_json("atmos_inspect", {"path": str(proj), "check": False, "include_selection": True})
                self.assertEqual(insp["selection"]["source"], "bridge")
                self.assertEqual(insp["selection"]["indices"], [AtomKeyMap(evaluate_project(proj).structure).index("5@1,0,0")])
            finally:
                self._close(win)

    def test_mcp_patch_survives_gui_reopen_and_cli_missing_project_returns_2(self) -> None:
        from atmos_studio.cli import main as cli_main
        from atmos_studio.core.project import (
            ProjectError,
            evaluate_project,
            load_project,
            validate_project_dict,
        )

        with tempfile.TemporaryDirectory(prefix="atmos_s2_review_reg_") as tmp:
            td = Path(tmp)
            # 1. Missing *.atmos.json in CLI returns exit code 2 without traceback
            missing = td / "does_not_exist.atmos.json"
            self.assertEqual(cli_main(["render", str(missing)]), 2)
            self.assertEqual(cli_main(["inspect", str(missing)]), 2)
            self.assertEqual(cli_main(["look", str(missing)]), 2)

            # 2. Inline style + non-empty style_overrides must be rejected
            proj_path, _src = _slab_project(td / "val")
            bad = load_project(proj_path)
            bad["presentation"]["style_overrides"] = {"render": {"samples": 16}}
            with self.assertRaises(ProjectError):
                validate_project_dict(bad)

            # 2b. On a project without site_labels, @sel.finish persists in atom_overrides.materials
            res_slab = _rpc_json(
                "atmos_patch",
                {"input_path": str(proj_path), "patches": ["@sel.finish=metallic"], "selection": [0]},
            )
            self.assertTrue(res_slab["project_written"])
            self.assertEqual(evaluate_project(proj_path).structure.get("atom_materials", {}).get("0"), "metallic")

            # 3. GUI save -> MCP atmos_patch (view.ortho_scale, cell.enabled=false, @sel.finish=metallic) -> GUI reopen keeps edits
            proj2 = td / "roundtrip.atmos.json"
            win = self._window()
            try:
                win.open_path(str(CU_BULK))
                self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
                win.chk_show_cell.setChecked(True)
                self.app.processEvents()
                win.save_project_file(proj2)
            finally:
                self._close(win)

            res = _rpc_json(
                "atmos_patch",
                {
                    "input_path": str(proj2),
                    "patches": ["view.ortho_scale=25.0", "cell.enabled=false", "@sel.finish=metallic"],
                    "selection": [0],
                },
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["project_written"])
            ev = evaluate_project(proj2)
            self.assertEqual(ev.style.get("material", {}).get("by_site", {}).get("Cu1"), "metallic")

            win2 = self._window()
            try:
                win2.open_path(str(proj2))
                self.assertTrue(_process_until(self.app, lambda: win2._project_path == proj2.resolve()))
                self.assertFalse(win2.chk_show_cell.isChecked())
                self.assertAlmostEqual(float(win2._vp_scene.ortho_scale), 25.0, places=3)
            finally:
                self._close(win2)

            # 4. MCP atmos_render routes .atmos.json through the unified warm render service without raising
            fake_out = td / "out.png"
            seen_reqs: list[object] = []

            class _FakeWarmSvc:
                def render_request(self, req):
                    seen_reqs.append(req)
                    fake_out.write_bytes(b"\x89PNG\r\n\x1a\n")
                    return {"status": "ok", "image": str(fake_out)}

            with mock.patch("atmos_studio.mcp_server._get_warm_render_worker", return_value=_FakeWarmSvc()):
                r = _rpc_json("atmos_render", {"path": str(proj2), "out": str(fake_out)})
                self.assertEqual(r.get("status"), "ok")
                self.assertEqual(len(seen_reqs), 1)
                self.assertEqual(seen_reqs[0].input_path.resolve(), proj2.resolve())

    def test_style_overlays_depth_fog_and_legend_sync_on_load(self) -> None:
        win = self._window()
        try:
            win.open_path(str(CU_BULK))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            win.chk_depth_fog.setChecked(False)
            win.chk_show_legend.setChecked(False)
            win._apply_loaded_style_state(
                {"overlays": {"depth_fog": True, "legend": True}},
                is_explicit_style=True,
            )
            self.assertTrue(win.chk_depth_fog.isChecked())
            self.assertTrue(win.chk_show_legend.isChecked())

            # render.depth_fog fallback when overlays.depth_fog is absent
            win.chk_depth_fog.setChecked(False)
            win._apply_loaded_style_state({"render": {"depth_fog": True}}, is_explicit_style=True)
            self.assertTrue(win.chk_depth_fog.isChecked())
        finally:
            self._close(win)

    def test_effective_cfg_for_cli_preserves_unified_bond_rules(self) -> None:
        from atmos_studio.core.topology import BondRules

        win = self._window()
        try:
            win.open_path(str(BATIO3))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            rules = BondRules(preset="unified", tolerance=1.15, pair_cutoffs={("Ti", "O"): (0.5, 2.3)})
            win.apply_bond_rules(rules)
            self.assertTrue(_process_until(self.app, lambda: win.doc.bond_rules.is_unified))
            cli_cfg = win._effective_cfg_for_cli(win._collect_config())
            dumped = json.loads(Path(cli_cfg.input_path).read_text(encoding="utf-8"))
            self.assertEqual(dumped.get("bond_rules"), rules.to_dict())

            win.apply_bond_rules(BondRules(preset="legacy_v1"))
            self.assertTrue(_process_until(self.app, lambda: not win.doc.bond_rules.is_unified))
            cli_cfg_legacy = win._effective_cfg_for_cli(win._collect_config())
            dumped_legacy = json.loads(Path(cli_cfg_legacy.input_path).read_text(encoding="utf-8"))
            self.assertNotIn("bond_rules", dumped_legacy)
        finally:
            self._close(win)


if __name__ == "__main__":
    unittest.main()
