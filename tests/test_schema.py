"""Tests for ATMOS Studio declarative JSON Schema v1.0, validator, legacy upgrade, and CLI."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from atmos_studio.cli import (
    _stage_addon_bundle,
    _standalone_add_data_entries,
    build_parser,
    build_standalone_exe,
    cmd_render,
    main as cli_main,
)
from atmos_studio.core import (
    SCHEMA_VERSION,
    SchemaValidationError,
    load_schema,
    upgrade_legacy_dict,
    validate_dict,
    validate_file,
    validate_style_dict,
    validate_view_dict,
)


class TestSchemaV1Freeze(unittest.TestCase):
    REPO_ROOT = Path(__file__).resolve().parent.parent

    def test_schema_module_is_zero_external_dependency(self) -> None:
        schema_py = self.REPO_ROOT / "atmos_studio" / "core" / "schema.py"
        # 1. Direct load of schema.py (as in Blender embedded Python) loads ONLY Python stdlib
        proc_direct = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import importlib.util, sys\n"
                    f"spec = importlib.util.spec_from_file_location('schema_isolated', {str(schema_py)!r})\n"
                    "mod = importlib.util.module_from_spec(spec)\n"
                    "spec.loader.exec_module(mod)\n"
                    "banned = ('tkinter', 'PySide6', 'OpenGL', 'ase', 'numpy', 'PIL', 'jsonschema')\n"
                    "for prefix in banned:\n"
                    "    assert not any(m == prefix or m.startswith(prefix + '.') for m in sys.modules), prefix\n"
                    "assert mod.SCHEMA_VERSION == '1.0'\n"
                    "print('SCHEMA_DIRECT_ISOLATION_OK')\n"
                ),
            ],
            cwd=str(self.REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("SCHEMA_DIRECT_ISOLATION_OK", proc_direct.stdout)

        # 2. Package import atmos_studio.core.schema stays UI/ASE/jsonschema-free
        proc_pkg = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, atmos_studio.core.schema as s\n"
                    "banned = ('tkinter', 'PySide6', 'OpenGL', 'atmos_studio.qt_gui', 'atmos_studio.gui', 'ase', 'jsonschema')\n"
                    "for prefix in banned:\n"
                    "    assert not any(m == prefix or m.startswith(prefix + '.') for m in sys.modules), prefix\n"
                    "assert s.SCHEMA_VERSION == '1.0'\n"
                    "print('SCHEMA_PKG_ISOLATION_OK')\n"
                ),
            ],
            cwd=str(self.REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("SCHEMA_PKG_ISOLATION_OK", proc_pkg.stdout)

    def test_bundled_schemas_and_packaging_metadata(self) -> None:
        self.assertEqual(SCHEMA_VERSION, "1.0")
        self.assertTrue(issubclass(SchemaValidationError, ValueError))

        style_schema = load_schema("style")
        view_schema = load_schema("view")
        self.assertEqual(style_schema["properties"]["schema_version"]["const"], "1.0")
        self.assertEqual(view_schema["properties"]["schema_version"]["const"], "1.0")
        self.assertIs(style_schema["additionalProperties"], False)
        self.assertIs(view_schema["additionalProperties"], False)
        self.assertIn("vectors", style_schema["properties"])
        self.assertIn("isosurfaces", style_schema["properties"])

        # load_schema must return defensive copies
        style_schema["properties"]["schema_version"]["const"] = "9.9"
        self.assertEqual(load_schema("style")["properties"]["schema_version"]["const"], "1.0")

        pyproject_txt = (self.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"schemas/*.json"', pyproject_txt)

    def test_all_bundled_presets_and_specimens_pass_strict(self) -> None:
        pkg_styles = sorted((self.REPO_ROOT / "atmos_studio" / "styles").glob("*.json"))
        spec_styles = sorted((self.REPO_ROOT / "examples" / "dilab_specimens").glob("*/*.style.json"))
        spec_views = sorted((self.REPO_ROOT / "examples" / "dilab_specimens").glob("*/*.view.json"))

        self.assertEqual(len(pkg_styles), 4)
        self.assertEqual(len(spec_styles), 5)
        self.assertEqual(len(spec_views), 5)

        for path in pkg_styles + spec_styles + spec_views:
            validated = validate_file(path, kind="auto", upgrade=False)
            self.assertEqual(validated["schema_version"], "1.0", msg=f"Missing v1.0 in {path}")

    def test_addon_bundle_stages_schema_and_imports_without_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "atmos_studio"
            _stage_addon_bundle(bundle)
            self.assertTrue((bundle / "schema.py").is_file())
            self.assertTrue((bundle / "schemas" / "style.v1.schema.json").is_file())
            self.assertTrue((bundle / "schemas" / "view.v1.schema.json").is_file())

            # Verify staged schema.py works standalone without repo_root on sys.path (addon layout)
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import importlib.util, sys\n"
                        f"sys.path = [{str(Path(tmp))!r}] + [p for p in sys.path if 'Atmos' not in p]\n"
                        f"spec = importlib.util.spec_from_file_location('addon_schema', {str(bundle / 'schema.py')!r})\n"
                        "schema = importlib.util.module_from_spec(spec)\n"
                        "spec.loader.exec_module(schema)\n"
                        "st = schema.validate_style_dict(schema.upgrade_legacy_dict({'bonds': {'radius': 0.12}}))\n"
                        "assert st['schema_version'] == '1.0'\n"
                        "print('ADDON_SCHEMA_OK')\n"
                    ),
                ],
                cwd=tmp,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("ADDON_SCHEMA_OK", proc.stdout)

    def test_fail_fast_unknown_typo_types_bool_nan_and_bounds(self) -> None:
        # Missing schema_version fails strict validation
        with self.assertRaises(SchemaValidationError) as ctx_ver:
            validate_style_dict({"bonds": {"radius": 0.12}})
        self.assertEqual(ctx_ver.exception.path, "schema_version")

        # Typo key raises with close-match suggestion
        with self.assertRaises(SchemaValidationError) as ctx_typo:
            validate_style_dict({"schema_version": "1.0", "bonds": {"radus": 0.12}})
        self.assertEqual(ctx_typo.exception.path, "bonds.radus")
        self.assertIn("did you mean 'radius'", ctx_typo.exception.message)

        with self.assertRaises(SchemaValidationError) as ctx_vtypo:
            validate_view_dict({"schema_version": "1.0", "camera_typ": "ORTHO"})
        self.assertEqual(ctx_vtypo.exception.path, "camera_typ")
        self.assertIn("did you mean 'camera_type'", ctx_vtypo.exception.message)

        # CRITICAL: Python bool must be rejected for integer and number fields
        bool_style_cases = [
            {"schema_version": "1.0", "render": {"samples": True}},
            {"schema_version": "1.0", "bonds": {"radius": True}},
            {"schema_version": "1.0", "bonds": {"segments": False}},
            {"schema_version": "1.0", "material": {"roughness": True}},
            {"schema_version": "1.0", "atom_mesh": {"segments": True}},
        ]
        for bad in bool_style_cases:
            with self.assertRaises(SchemaValidationError, msg=f"Should reject bool in {bad}"):
                validate_style_dict(bad)

        bool_view_cases = [
            {"schema_version": "1.0", "ortho_scale": True},
            {"schema_version": "1.0", "resolution": [True, 800]},
            {"schema_version": "1.0", "dof_blades": False},
        ]
        for bad in bool_view_cases:
            with self.assertRaises(SchemaValidationError, msg=f"Should reject bool in {bad}"):
                validate_view_dict(bad)

        # NaN / Inf / float64-overflowing giant ints must be rejected with SchemaValidationError
        for nonfinite in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(SchemaValidationError):
                validate_style_dict({"schema_version": "1.0", "bonds": {"radius": nonfinite}})
            with self.assertRaises(SchemaValidationError):
                validate_view_dict({"schema_version": "1.0", "ortho_scale": nonfinite})
        with self.assertRaises(SchemaValidationError):
            validate_style_dict({"schema_version": "1.0", "vectors": {"scale": 10**401}})
        with self.assertRaises(SchemaValidationError):
            validate_view_dict({"schema_version": "1.0", "ortho_scale": 10**401})

        # Negative / zero / out-of-bounds physical parameters
        bad_styles = [
            {"schema_version": "1.0", "bonds": {"radius": 0.0}},
            {"schema_version": "1.0", "bonds": {"radius": -0.2}},
            {"schema_version": "1.0", "cell": {"radius": -0.05}},
            {"schema_version": "1.0", "elements": {"radius_scale": 0.0}},
            {"schema_version": "1.0", "elements": {"radii": {"C": -0.5}}},
            {"schema_version": "1.0", "elements": {"colors": {"C": "#FFF"}}},
            {"schema_version": "1.0", "elements": {"colors": {"C": "red"}}},
            {"schema_version": "1.0", "material": {"roughness": -0.01}},
            {"schema_version": "1.0", "material": {"metallic": 1.2}},
            {"schema_version": "1.0", "polyhedra": {"alpha": 1.5}},
            {"schema_version": "1.0", "polyhedra": {"ior": 0.9}},
            {"schema_version": "1.0", "polyhedra": {"min_vertices": 6, "max_vertices": 4}},
            {"schema_version": "1.0", "render": {"samples": 0}},
            {"schema_version": "1.0", "render": {"max_bounces": -1}},
            {"schema_version": "1.0", "camera": {"default_resolution": [8, 900]}},
            {"schema_version": "1.0", "camera": {"clip_start": 10.0, "clip_end": 5.0}},
        ]
        for bad in bad_styles:
            with self.assertRaises(SchemaValidationError, msg=f"Expected failure for {bad}"):
                validate_style_dict(bad)

        bad_views = [
            {"schema_version": "1.0", "camera_type": "FISHEYE"},
            {"schema_version": "1.0", "ortho_scale": 0.0},
            {"schema_version": "1.0", "lens": -50.0},
            {"schema_version": "1.0", "resolution": [0, 800]},
            {"schema_version": "1.0", "resolution": [12, 800]},
            {"schema_version": "1.0", "clip_start": 50.0, "clip_end": 50.0},
            {"schema_version": "1.0", "dof_fstop": 0.0},
            {"schema_version": "1.0", "dof_aperture": -0.1},
            {"schema_version": "1.0", "rotation_quaternion": [0.0, 0.0, 0.0, 0.0]},
            {"schema_version": "1.0", "location": [1.0, 2.0]},
        ]
        for bad in bad_views:
            with self.assertRaises(SchemaValidationError, msg=f"Expected view failure for {bad}"):
                validate_view_dict(bad)

    def test_forward_vectors_and_isosurfaces_schemas(self) -> None:
        vec_style = {
            "schema_version": "1.0",
            "vectors": {
                "enabled": True,
                "mode": "forces",
                "source": "forces",
                "scale": 1.25,
                "min_norm": 0.02,
                "max_len": 3.5,
                "normalization": "median",
                "anchor": "tail",
                "color": "#2B8C9E",
                "colormap": "viridis",
                "vmin": 0.0,
                "vmax": 2.5,
                "shaft_radius": 0.04,
                "head_radius": 0.09,
                "head_fraction": 0.25,
            },
        }
        self.assertEqual(validate_style_dict(vec_style), vec_style)

        # Invalid vectors bounds
        for bad_vec in (
            {"scale": 0.0},
            {"min_norm": -0.1},
            {"max_len": -1.0},
            {"anchor": "tip"},
            {"head_fraction": 0.0},
            {"head_fraction": 1.0},
            {"vmin": 2.0, "vmax": 1.0},
            {"shaft_radius": True},
            {"source": ""},
            {"source": "   "},
        ):
            with self.assertRaises(SchemaValidationError):
                validate_style_dict({"schema_version": "1.0", "vectors": bad_vec})

        # Single object & list of objects for isosurfaces
        iso_item = {
            "enabled": True,
            "file": "chgcar.cube",
            "source": "delta_rho",
            "format": "cube",
            "isovalue": 0.005,
            "dual": True,
            "signed_lobes": True,
            "pos_color": "#2B8C9E",
            "color_pos": "#2B8C9E",
            "neg_color": "#A63A50",
            "color_neg": "#A63A50",
            "alpha": 0.45,
            "style": "translucent",
            "finish": "glass",
            "roughness": 0.15,
            "metallic": 0.0,
            "specular": 0.5,
            "ior": 1.45,
            "transmission_weight": 0.7,
            "transparent_shadow": True,
            "normalize_volume": True,
            "two_sided": True,
            "step": 1,
            "stride": 2,
            "downsample": 1,
        }
        self.assertEqual(validate_style_dict({"schema_version": "1.0", "isosurfaces": iso_item})["isosurfaces"], iso_item)
        self.assertEqual(
            validate_style_dict({"schema_version": "1.0", "isosurfaces": [iso_item]})["isosurfaces"],
            [iso_item],
        )
        # Negative single-lobe isovalue is allowed; 0.0 is rejected
        neg_iso = dict(iso_item, isovalue=-0.01)
        self.assertEqual(validate_style_dict({"schema_version": "1.0", "isosurfaces": neg_iso})["isosurfaces"]["isovalue"], -0.01)

        for bad_iso in (
            {"isovalue": 0.0},
            {"alpha": 1.2},
            {"ior": 0.8},
            {"step": 0},
            {"stride": True},
            {"downsample": -2},
            {"unknown_iso_key": 1},
        ):
            with self.assertRaises(SchemaValidationError):
                validate_style_dict({"schema_version": "1.0", "isosurfaces": bad_iso})
            with self.assertRaises(SchemaValidationError):
                validate_style_dict({"schema_version": "1.0", "isosurfaces": [bad_iso]})

    def test_upgrade_legacy_dict_non_mutation_versions_and_aliases(self) -> None:
        legacy_style = {
            "schema_version": 0.1,
            "camera": {"type": "ortho", "sensor_fit": "vertical", "dof": {"enabled": True, "aperture_fstop": 2.8}},
            "lighting": {"background_strength": 0.55, "background_color": [0.9, 0.92, 0.95]},
            "render": {"resolution": [640, 640], "samples": 32, "transparent": True},
            "overlays": {"show_axes": True, "show_scale_bar": False, "show_labels": True},
            "annotations": [
                {"type": "note", "indices": [0], "text": "active", "side": "top_right"},
                {"type": "callout", "indices": [1], "label": "bridge", "side": "bottom-left"},
            ],
        }
        snap = copy.deepcopy(legacy_style)
        upgraded = upgrade_legacy_dict(legacy_style, kind="style")
        self.assertEqual(legacy_style, snap, msg="upgrade_legacy_dict mutated caller dict in-place")
        self.assertEqual(upgraded["schema_version"], "1.0")
        self.assertEqual(upgraded["render"], {"samples": 32, "film_transparent": True})
        self.assertEqual(upgraded["camera"]["default_resolution"], [640, 640])
        self.assertEqual(upgraded["camera"]["type"], "ORTHO")
        self.assertEqual(upgraded["camera"]["sensor_fit"], "VERTICAL")
        self.assertEqual(upgraded["camera"]["dof"], {"enabled": True, "fstop": 2.8})
        self.assertEqual(upgraded["world"], {"strength": 0.55, "color": [0.9, 0.92, 0.95, 1.0]})
        self.assertEqual(upgraded["overlays"], {"axes": True, "scale_bar": False, "labels": True})
        self.assertEqual(upgraded["annotations"][0]["kind"], "caption")
        self.assertEqual(upgraded["annotations"][0]["pos"], "top-right")
        self.assertEqual(upgraded["annotations"][1]["kind"], "caption")
        self.assertEqual(upgraded["annotations"][1]["pos"], "bottom-left")
        validate_style_dict(upgraded)

        legacy_view = {
            "version": 1,
            "camera_type": "persp",
            "sensor_fit": "horizontal",
            "location": [0.0, 0.0, 20.0],
            "rotation_quaternion": [1.0, 0.0, 0.0, 0.0],
            "fstop": 3.4,
        }
        v_snap = copy.deepcopy(legacy_view)
        v_up = upgrade_legacy_dict(legacy_view, kind="view")
        self.assertEqual(legacy_view, v_snap)
        self.assertEqual(v_up["schema_version"], "1.0")
        self.assertNotIn("version", v_up)
        self.assertNotIn("fstop", v_up)
        self.assertEqual(v_up["camera_type"], "PERSP")
        self.assertEqual(v_up["sensor_fit"], "HORIZONTAL")
        self.assertEqual(v_up["dof_fstop"], 3.4)
        validate_view_dict(v_up)

        for accepted in (None, 0.1, "0.1", 1, "1", 1.0, "1.0"):
            d = {} if accepted is None else {"schema_version": accepted}
            self.assertEqual(upgrade_legacy_dict(d, kind="style")["schema_version"], "1.0")

        for rejected in (True, False, 2, "2.0", 0.2, "0.2", "v1.0", ""):
            with self.assertRaises(SchemaValidationError, msg=f"Should reject version {rejected!r}"):
                upgrade_legacy_dict({"schema_version": rejected}, kind="style")

        # Dual-version payload: equivalent versions normalize cleanly; conflicting versions fail fast
        both_eq = upgrade_legacy_dict({"schema_version": "1.0", "version": 1, "bonds": {"radius": 0.12}}, kind="style")
        self.assertEqual(both_eq["schema_version"], "1.0")
        self.assertNotIn("version", both_eq)
        validate_style_dict(both_eq)

        for conflict_ver in ("0.1", 0.1, "2.0", True):
            with self.assertRaises(SchemaValidationError, msg=f"Should reject conflicting version {conflict_ver!r}"):
                upgrade_legacy_dict({"schema_version": "1.0", "version": conflict_ver}, kind="style")

    def test_writers_and_boundary_loaders_enforce_schema_v1(self) -> None:
        from atmos_studio.viewport3d import ViewportScene

        vp = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Cu", "Cu"],
                "positions": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
                "has_cell": False,
            },
            style={"annotations": [{"type": "distance", "indices": [0, 1]}]},
        )
        vp.fit_camera(aspect=1.0)
        v_ortho = vp.to_view_dict(800, 600)
        self.assertEqual(v_ortho["schema_version"], "1.0")
        validate_view_dict(v_ortho)

        vp.camera_type = "PERSP"
        v_persp = vp.to_view_dict(800, 600)
        self.assertEqual(v_persp["schema_version"], "1.0")
        validate_view_dict(v_persp)

        # ViewportScene boundary loaders reject invalid keys/bounds immediately
        with self.assertRaises(SchemaValidationError):
            ViewportScene.from_neutral_dict(
                {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "has_cell": False},
                style={"bonds": {"radus": 0.1}},
            )
        with self.assertRaises(SchemaValidationError):
            vp.apply_view_dict({"camera_type": "ORTHO", "ortho_scale": -5.0})

        # CLI cmd_render boundary rejects invalid style before invoking Blender
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            xyz = td / "a.xyz"
            xyz.write_text("1\n\nCu 0 0 0\n", encoding="utf-8")
            bad_style = td / "bad.style.json"
            bad_style.write_text(json.dumps({"schema_version": "1.0", "bonds": {"radius": -1.0}}), encoding="utf-8")
            parser = build_parser()
            args = parser.parse_args(["render", str(xyz), "--style", str(bad_style), "--out", str(td / "out.png")])
            with self.assertRaises(SchemaValidationError):
                cmd_render(args)

    def test_qt_boundary_loaders_fail_fast_on_invalid_style_and_view(self) -> None:
        import importlib.util

        if importlib.util.find_spec("PySide6") is None:
            self.skipTest("PySide6 not installed (headless environment)")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        app = QApplication.instance() or QApplication([])
        _ = app
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            bad_style = td / "bad.style.json"
            bad_style.write_text(json.dumps({"schema_version": "1.0", "bonds": {"radus": 0.1}}), encoding="utf-8")
            bad_view = td / "bad.view.json"
            bad_view.write_text(json.dumps({"schema_version": "1.0", "ortho_scale": -2.0}), encoding="utf-8")

            win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
            try:
                win._select_style_value(str(bad_style))
                with self.assertRaises(SchemaValidationError):
                    win._resolve_raw_style_dict()
                with self.assertRaises(SchemaValidationError):
                    win._resolve_style_dict()
                with self.assertRaises(SchemaValidationError):
                    win._apply_loaded_view_state(str(bad_view))
                with self.assertRaises(SchemaValidationError):
                    win.apply_ai_actions([{"action": "apply_style_json", "style": {"bonds": {"radius": -1.0}}}])
                with self.assertRaises(SchemaValidationError):
                    win.apply_ai_actions([{"action": "apply_view_json", "view": {"camera_type": "INVALID"}}])
            finally:
                win.close()

    def test_cli_validate_subcommand_strict_upgrade_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            v1_style = td / "good.style.json"
            v1_style.write_text(json.dumps({"schema_version": "1.0", "bonds": {"radius": 0.12}}), encoding="utf-8")
            legacy_style = td / "legacy.style.json"
            legacy_style.write_text(json.dumps({"render": {"transparent": True, "samples": 16}}), encoding="utf-8")
            bad_view = td / "bad.view.json"
            bad_view.write_text(json.dumps({"schema_version": "1.0", "resolution": [4, 4]}), encoding="utf-8")

            self.assertEqual(cli_main(["validate", "--strict", str(v1_style)]), 0)
            self.assertEqual(cli_main(["validate", "--strict", str(legacy_style)]), 1)
            self.assertEqual(cli_main(["validate", "--upgrade", str(legacy_style)]), 0)
            self.assertEqual(cli_main(["validate", "--kind", "view", str(bad_view)]), 1)
            self.assertEqual(cli_main(["validate", "--upgrade", "--strict", str(v1_style)]), 1)
            self.assertEqual(cli_main(["validate", str(td / "missing.style.json")]), 1)

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "atmos_studio.cli",
                "validate",
                "--strict",
                "atmos_studio/styles/*.json",
                "examples/dilab_specimens/*/*.style.json",
                "examples/dilab_specimens/*/*.view.json",
            ],
            cwd=str(self.REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertEqual(len([ln for ln in proc.stdout.splitlines() if ln.startswith("OK: ")]), 14)

    def test_scene_builder_direct_and_meipass_isolation_against_stale_addon(self) -> None:
        scene_script = self.REPO_ROOT / "atmos_studio" / "scene_builder.py"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            # Create stub bpy/mathutils AND a decoy stale atmos_studio addon on sys.path
            stub_root = td / "stubs"
            stub_root.mkdir()
            (stub_root / "bpy.py").write_text("class types:\n    Material = object\n    Scene = object\n", encoding="utf-8")
            (stub_root / "mathutils.py").write_text(
                "class Matrix: pass\nclass Quaternion: pass\nclass Vector:\n    def __init__(self, v=(0,0,0)): pass\n",
                encoding="utf-8",
            )
            decoy_pkg = stub_root / "atmos_studio"
            decoy_pkg.mkdir()
            (decoy_pkg / "__init__.py").write_text("# stale addon\n", encoding="utf-8")
            (decoy_pkg / "elements.py").write_text("raise RuntimeError('STALE_ELEMENTS_SHADOWED_LOCAL')\n", encoding="utf-8")

            # 1. Direct runpy.run_path of repo atmos_studio/scene_builder.py in isolated python -I
            proc_direct = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        "import runpy, sys\n"
                        f"sys.path = [{str(stub_root)!r}] + [p for p in sys.path if 'Atmos' not in p]\n"
                        f"sys.argv = [{str(scene_script)!r}, '--', '--preview-server']\n"
                        f"runpy.run_path({str(scene_script)!r}, run_name='__main__')\n"
                    ),
                ],
                input='{"action": "quit"}\n',
                cwd=tmp,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_direct.returncode, 0, msg=proc_direct.stdout + proc_direct.stderr)
            self.assertIn("PREVIEW_READY", proc_direct.stdout)

            # 2. Simulated PyInstaller _MEIPASS layout using _standalone_add_data_entries
            meipass = td / "meipass"
            pkg = self.REPO_ROOT / "atmos_studio"
            entries = _standalone_add_data_entries(pkg, self.REPO_ROOT, sep="::")
            entry_map = [e.split("::", 1) for e in entries]
            self.assertTrue(
                any(Path(src).name == "schema.py" and dst == "atmos_studio/core" for src, dst in entry_map),
                msg=f"core/schema.py missing from _standalone_add_data_entries: {entries}",
            )
            self.assertTrue(
                any(Path(src).name == "schemas" and dst == "atmos_studio/schemas" for src, dst in entry_map),
                msg=f"schemas missing from _standalone_add_data_entries: {entries}",
            )
            for src_s, dst_rel in entry_map:
                src_p = Path(src_s)
                if src_p.is_dir():
                    shutil.copytree(src_p, meipass / dst_rel, dirs_exist_ok=True)
                elif src_p.is_file():
                    dst_dir = meipass / dst_rel
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_p, dst_dir / src_p.name)

            sim_scene = meipass / "atmos_studio" / "scene_builder.py"
            proc_mei = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    (
                        "import runpy, sys\n"
                        f"sys._MEIPASS = {str(meipass)!r}\n"
                        f"sys.path = [{str(stub_root)!r}] + [p for p in sys.path if 'Atmos' not in p]\n"
                        f"sys.argv = [{str(sim_scene)!r}, '--', '--preview-server']\n"
                        f"runpy.run_path({str(sim_scene)!r}, run_name='__main__')\n"
                    ),
                ],
                input='{"action": "quit"}\n',
                cwd=tmp,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc_mei.returncode, 0, msg=proc_mei.stdout + proc_mei.stderr)
            self.assertIn("PREVIEW_READY", proc_mei.stdout)

    def test_build_standalone_exe_and_cmd_render_pre_view_and_exit_code(self) -> None:
        captured_pyi_cmd: list[str] = []

        def _fake_pyi(cmd: list[str], check: bool = False) -> None:
            _ = check
            captured_pyi_cmd.extend(cmd)
            dist_idx = cmd.index("--distpath") + 1
            exe_p = Path(cmd[dist_idx]) / "AtmosStudio" / "AtmosStudio.exe"
            exe_p.parent.mkdir(parents=True, exist_ok=True)
            exe_p.write_text("stub", encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            with (
                mock.patch("atmos_studio.cli.ensure_app_icon", return_value=td / "logo.ico"),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_pyi),
            ):
                build_standalone_exe(output_dir=td, install_shortcuts=False)

            add_data_vals = [
                captured_pyi_cmd[i + 1]
                for i in range(len(captured_pyi_cmd) - 1)
                if captured_pyi_cmd[i] == "--add-data"
            ]
            self.assertTrue(
                any(v.endswith(f"{os.pathsep}atmos_studio/core") and "schema.py" in v for v in add_data_vals),
                msg=f"Missing core/schema.py --add-data in build_standalone_exe: {add_data_vals}",
            )
            self.assertTrue(
                any(v.endswith(f"{os.pathsep}atmos_studio/schemas") for v in add_data_vals),
                msg=f"Missing schemas --add-data in build_standalone_exe: {add_data_vals}",
            )

            # cmd_render must fail fast on invalid/malformed/missing --view BEFORE invoking Blender
            xyz = td / "cu.xyz"
            xyz.write_text("1\n\nCu 0 0 0\n", encoding="utf-8")
            bad_view = td / "bad.view.json"
            bad_view.write_text(json.dumps({"schema_version": "1.0", "ortho_scale": -5.0}), encoding="utf-8")
            malformed_view = td / "malformed.view.json"
            malformed_view.write_text("{bad json", encoding="utf-8")
            parser = build_parser()

            with mock.patch("atmos_studio.cli.find_blender_executable", side_effect=AssertionError("Should not locate Blender")):
                with self.assertRaises(SchemaValidationError):
                    cmd_render(parser.parse_args(["render", str(xyz), "--view", str(bad_view), "--out", str(td / "a.png")]))
                with self.assertRaises(SchemaValidationError):
                    cmd_render(parser.parse_args(["render", str(xyz), "--view", str(malformed_view), "--out", str(td / "b.png")]))
                with self.assertRaises(FileNotFoundError):
                    cmd_render(parser.parse_args(["render", str(xyz), "--view", str(td / "missing.view.json"), "--out", str(td / "c.png")]))

            # cmd_render must pass --python-exit-code 1 to Blender
            fake_blender = td / "blender.exe"
            captured_blender_cmd: list[str] = []
            orig_subprocess_run = subprocess.run

            def _fake_blender_run(cmd, *args, **kwargs):
                cmd0 = str(cmd[0]) if isinstance(cmd, (list, tuple)) and cmd else str(cmd)
                if Path(cmd0) == fake_blender or "blender" in cmd0.lower():
                    captured_blender_cmd.extend(cmd if isinstance(cmd, (list, tuple)) else [cmd0])
                    if isinstance(cmd, (list, tuple)) and "--out" in cmd:
                        Path(cmd[cmd.index("--out") + 1]).write_bytes(b"PNG")
                    return mock.Mock(returncode=0)
                return orig_subprocess_run(cmd, *args, **kwargs)

            good_view = td / "good.view.json"
            good_view.write_text(json.dumps({"schema_version": "1.0", "camera_type": "ORTHO", "ortho_scale": 10.0}), encoding="utf-8")
            with (
                mock.patch("atmos_studio.cli.find_blender_executable", return_value=fake_blender),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_blender_run),
            ):
                rc = cmd_render(
                    parser.parse_args(["render", str(xyz), "--view", str(good_view), "--raw-rgba", "--out", str(td / "ok.png")])
                )
            self.assertEqual(rc, 0)
            idx_pec = captured_blender_cmd.index("--python-exit-code")
            self.assertEqual(captured_blender_cmd[idx_pec + 1], "1")

    def test_fresh_process_imports_and_cli_smoke_no_circular_import(self) -> None:
        # 1. Importing viewport3d first in a fresh process must not hit a core/viewport3d circular import
        proc_vp = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import atmos_studio.viewport3d as vp\n"
                    "assert hasattr(vp, 'compute_cell_parameters')\n"
                    "print('VP_FIRST_OK')\n"
                ),
            ],
            cwd=str(self.REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_vp.returncode, 0, msg=proc_vp.stdout + proc_vp.stderr)
        self.assertIn("VP_FIRST_OK", proc_vp.stdout)

        # 2. Importing core first must stay decoupled from higher-level modules and still allow viewport3d import
        proc_core = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, atmos_studio.core\n"
                    "banned = ('atmos_studio.viewport3d', 'atmos_studio.scene_builder', 'atmos_studio.convert', 'atmos_studio.cli')\n"
                    "for prefix in banned:\n"
                    "    assert not any(m == prefix or m.startswith(prefix + '.') for m in sys.modules), prefix\n"
                    "import atmos_studio.viewport3d as vp\n"
                    "assert hasattr(vp, 'ViewportScene')\n"
                    "print('CORE_THEN_VP_OK')\n"
                ),
            ],
            cwd=str(self.REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_core.returncode, 0, msg=proc_core.stdout + proc_core.stderr)
        self.assertIn("CORE_THEN_VP_OK", proc_core.stdout)

        # 3. `python -m atmos_studio.cli inspect examples/fcc_cu_bulk.cif --json` must exit 0 with valid JSON
        proc_inspect = subprocess.run(
            [sys.executable, "-m", "atmos_studio.cli", "inspect", "examples/fcc_cu_bulk.cif", "--json"],
            cwd=str(self.REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_inspect.returncode, 0, msg=proc_inspect.stdout + proc_inspect.stderr)
        inspect_data = json.loads(proc_inspect.stdout)
        self.assertIsInstance(inspect_data, dict)
        self.assertEqual(int(inspect_data.get("atom_count", 0)), 108)
        self.assertEqual(inspect_data.get("formula"), "Cu108")

        # 4. `python -m atmos_studio.cli styles` must exit 0
        proc_styles = subprocess.run(
            [sys.executable, "-m", "atmos_studio.cli", "styles"],
            cwd=str(self.REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc_styles.returncode, 0, msg=proc_styles.stdout + proc_styles.stderr)
        self.assertIn("default", proc_styles.stdout)

    def test_packaging_uses_atmos_studio_ssot_without_root_mirrors(self) -> None:
        pyproject_txt = (self.REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        for pattern in ('"styles/*.json"', '"schemas/*.json"', '"addon/atmos_studio/*.py"', '"skills/*/*.md"'):
            self.assertIn(pattern, pyproject_txt)

        manifest_lines = [
            ln.strip()
            for ln in (self.REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        manifest_text = "\n".join(manifest_lines)
        for required in ("atmos_studio/styles", "atmos_studio/addon", "atmos_studio/skills"):
            self.assertIn(required, manifest_text)
        for ln in manifest_lines:
            self.assertFalse(ln.startswith(("recursive-include styles", "recursive-include addon", "include styles/", "include addon/")), ln)

        pkg = self.REPO_ROOT / "atmos_studio"
        entries = _standalone_add_data_entries(pkg, self.REPO_ROOT, sep="::")
        pairs = [e.split("::", 1) for e in entries]
        dsts = {dst for _src, dst in pairs}
        for required_dst in ("atmos_studio/styles", "atmos_studio/addon/atmos_studio", "atmos_studio/skills"):
            self.assertIn(required_dst, dsts)
        root_styles_dir = (self.REPO_ROOT / "styles").resolve()
        root_addon_dir = (self.REPO_ROOT / "addon").resolve()
        for src_s, dst in pairs:
            if dst.startswith("atmos_studio/"):
                src_p = Path(src_s).resolve()
                self.assertTrue(
                    src_p.is_relative_to(pkg.resolve()),
                    msg=f"Standalone data entry {src_s} -> {dst} must come from atmos_studio/",
                )
                self.assertFalse(src_p.is_relative_to(root_styles_dir))
                self.assertFalse(src_p.is_relative_to(root_addon_dir))


if __name__ == "__main__":
    unittest.main()
