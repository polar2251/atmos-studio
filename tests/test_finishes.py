"""Finish registry, named-finish schema, procedural shader modes, GL packing, Finish Gallery, Reset Scene, and Cycles."""

from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from atmos_studio.cli import build_parser, resolve_style_path
from atmos_studio.core.config import MATERIAL_FINISH_PRESETS
from atmos_studio.core.patch import apply_patch_expressions
from atmos_studio.core.schema import SCHEMA_VERSION, SchemaValidationError, upgrade_legacy_dict, validate_style_dict
from atmos_studio.elements import (
    ATOM_MATERIAL_PRESETS,
    bake_material_finish_names,
    resolve_atom_material_kwargs,
)
from atmos_studio.finishes import (
    DEFAULT_FINISH,
    FINISH_KEYS,
    FINISHES,
    GALLERY_FINISH_KEYS,
    INK_RGB,
    LEGACY_FINISH_ALIASES,
    MATERIAL_KEYS,
    PREVIEW_METAL_RGB,
    PREVIEW_NONMETAL_RGB,
    SCHEMA_FINISH_PRESETS,
    SHADER_MODE_IDS,
    SHADER_MODES,
    apply_finish_to_material_dict,
    finish_params,
    finish_shader_mode,
    identify_finish_from_material,
    normalize_finish_key,
    render_finish_preview,
    shade_finish_numpy,
    shader_mode_id,
)
from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]
CU_BULK = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"
STYLE_SCHEMA = REPO_ROOT / "atmos_studio" / "schemas" / "style.v1.schema.json"
BUNDLED_STYLES = ("default", "studio", "matte", "ball_and_stick")

CORE_GALLERY = ("studio", "clay", "metallic", "glossy")
ATMOS_GALLERY = ("atmos_frosted", "atmos_haze", "atmos_ink", "atmos_signature")
HIDDEN_KEYS = ("atmos_brushed", "chalk", "flat")
ALL_TITLES = (
    "Studio", "Clay", "Metallic", "Glossy",
    "ATMOS Frosted", "ATMOS Haze", "ATMOS Ink", "ATMOS Signature",
    "ATMOS Brushed", "Chalk", "Flat",
)

# Values from the finish specification, in MATERIAL_KEYS order:
# roughness, specular, metallic, sss_weight, sss_scale, coat_weight, coat_roughness, ao_factor, ao_distance
EXPECTED_PARAMS: dict[str, tuple[float, ...]] = {
    "studio": (0.35, 0.40, 0.0, 0.0, 0.08, 0.0, 0.03, 0.0, 0.9),
    "clay": (0.86, 0.16, 0.0, 0.10, 0.06, 0.0, 0.03, 0.58, 1.35),
    "metallic": (0.18, 0.85, 0.80, 0.0, 0.08, 0.25, 0.03, 0.20, 0.9),
    "glossy": (0.08, 0.90, 0.08, 0.0, 0.08, 0.70, 0.05, 0.10, 0.9),
    "atmos_frosted": (0.22, 0.65, 0.0, 0.0, 0.08, 0.55, 0.04, 0.15, 0.9),
    "atmos_haze": (0.72, 0.14, 0.0, 0.0, 0.08, 0.0, 0.03, 0.35, 1.0),
    "atmos_ink": (0.80, 0.12, 0.0, 0.0, 0.08, 0.0, 0.03, 0.28, 1.0),
    "atmos_brushed": (0.24, 0.70, 0.92, 0.0, 0.08, 0.18, 0.08, 0.35, 1.0),
    "chalk": (0.88, 0.12, 0.0, 0.0, 0.08, 0.0, 0.03, 0.35, 0.9),
    "flat": (1.0, 0.0, 0.0, 0.0, 0.08, 0.0, 0.03, 0.0, 0.9),
}
EXPECTED_PARAMS["atmos_signature"] = EXPECTED_PARAMS["atmos_haze"]

EXPECTED_MODES: dict[str, str] = {
    "studio": "", "clay": "clay", "metallic": "", "glossy": "",
    "atmos_frosted": "frosted", "atmos_haze": "haze", "atmos_ink": "ink", "atmos_signature": "haze",
    "atmos_brushed": "brushed", "chalk": "", "flat": "",
}

METALS = ("Pt", "Cu", "Mn")
NONMETALS = ("O", "C", "N", "H")


def _bundled_style(name: str) -> dict:
    return upgrade_legacy_dict(json.loads(resolve_style_path(name).read_text(encoding="utf-8")), kind="style")


def _params_tuple(params: dict) -> tuple[float, ...]:
    return tuple(float(params[k]) for k in MATERIAL_KEYS)


def _strip_names(mat: dict) -> dict:
    """Copy of a material dict without ``finish`` / ``preset`` names (files written before named finishes)."""
    out = {k: v for k, v in mat.items() if k not in ("finish", "preset")}
    for sub in ("metal", "nonmetal"):
        if isinstance(out.get(sub), dict):
            out[sub] = {k: v for k, v in out[sub].items() if k not in ("finish", "preset")}
    return out


def _process_until(app, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def _pump(app, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)


class TestFinishRegistry(unittest.TestCase):
    def test_lineup_order_groups_titles_and_values(self) -> None:
        self.assertEqual(FINISH_KEYS, CORE_GALLERY + ATMOS_GALLERY + HIDDEN_KEYS)
        self.assertEqual(GALLERY_FINISH_KEYS, CORE_GALLERY + ATMOS_GALLERY)
        self.assertEqual(FINISH_KEYS[0], DEFAULT_FINISH)
        self.assertEqual(DEFAULT_FINISH, "studio")
        self.assertEqual(tuple(FINISHES[k].title for k in FINISH_KEYS), ALL_TITLES)
        for key, spec in FINISHES.items():
            self.assertEqual(tuple(spec.params), MATERIAL_KEYS, key)
            np.testing.assert_allclose(_params_tuple(spec.params), EXPECTED_PARAMS[key], atol=1e-12, err_msg=key)
            self.assertEqual(spec.shader_mode, EXPECTED_MODES[key], key)
            self.assertIn(spec.shader_mode, SHADER_MODES, key)
            self.assertEqual(spec.in_gallery, key not in HIDDEN_KEYS, key)
            self.assertEqual(spec.group, "atmos" if key.startswith("atmos_") else "core", key)
        self.assertEqual(SHADER_MODES, ("", "clay", "frosted", "haze", "ink", "brushed"))
        self.assertEqual([SHADER_MODE_IDS[m] for m in SHADER_MODES], list(range(6)))
        self.assertEqual(shader_mode_id("brushed"), 5)
        self.assertEqual(shader_mode_id("velvet"), 0)
        self.assertEqual(shader_mode_id(None), 0)

    def test_signature_pairs_brushed_metals_with_haze_nonmetals(self) -> None:
        sig = FINISHES["atmos_signature"]
        self.assertTrue(sig.is_pairing)
        self.assertEqual((sig.metal, sig.nonmetal), ("atmos_brushed", "atmos_haze"))
        self.assertEqual(finish_params("atmos_signature", is_metal=True), dict(FINISHES["atmos_brushed"].params))
        self.assertEqual(finish_params("atmos_signature", is_metal=False), dict(FINISHES["atmos_haze"].params))
        self.assertEqual(finish_params("atmos_signature"), dict(FINISHES["atmos_haze"].params))
        self.assertEqual(finish_shader_mode("atmos_signature", is_metal=True), "brushed")
        self.assertEqual(finish_shader_mode("atmos_signature", is_metal=False), "haze")
        self.assertEqual(finish_params("Glossy", is_metal=True), dict(FINISHES["glossy"].params))
        self.assertTrue(all(not FINISHES[k].is_pairing for k in FINISH_KEYS if k != "atmos_signature"))

    def test_schema_enum_matches_registry(self) -> None:
        schema = json.loads(STYLE_SCHEMA.read_text(encoding="utf-8"))
        enum = schema["$defs"]["finish_preset"]["enum"]
        self.assertEqual(
            enum,
            ["studio", "clay", "chalk", "flat", "metallic", "glossy",
             "atmos_frosted", "atmos_haze", "atmos_ink", "atmos_brushed", "atmos_signature"],
        )
        self.assertEqual(SCHEMA_FINISH_PRESETS, frozenset(enum))
        for legacy in LEGACY_FINISH_ALIASES:
            self.assertNotIn(legacy, enum)

    def test_registry_parity_across_elements_and_config(self) -> None:
        self.assertEqual(set(ATOM_MATERIAL_PRESETS), set(FINISH_KEYS))
        self.assertEqual(set(MATERIAL_FINISH_PRESETS), set(FINISH_KEYS))
        self.assertEqual(MATERIAL_FINISH_PRESETS["studio"], {})
        for key in FINISH_KEYS:
            self.assertEqual(ATOM_MATERIAL_PRESETS[key], dict(FINISHES[key].params))
            if key != "studio":
                self.assertEqual(MATERIAL_FINISH_PRESETS[key], dict(FINISHES[key].params))

    def test_normalize_finish_key_names_and_legacy_aliases(self) -> None:
        cases = {
            "atmos_haze": ("atmos_haze", "Haze", "ATMOS Haze", "atmos haze", "Atmospheric Haze",
                           "ATMOS Haze (Atmospheric Haze)", "  haze  ", "ATMOS-Haze", "ATMOS Mist", "atmos_mist", "Mist"),
            "clay": ("clay", "Clay", "CLAY", "atmos_porcelain", "Porcelain", "ATMOS Porcelain",
                     "ATMOS Porcelain (Atmospheric Porcelain)"),
            "atmos_brushed": ("atmos_brushed", "Brushed", "ATMOS Brushed", "Brushed Alloy", "atmos_satin", "ATMOS Satin"),
            "atmos_frosted": ("Frosted", "ATMOS Frosted", "Frosted Glass"),
            "atmos_ink": ("Ink", "ATMOS Ink", "Ink Contour"),
            "atmos_signature": ("Signature", "Atmos_Signature", "ATMOS Signature"),
            "chalk": ("chalk", "Chalk"),
            "glossy": ("Glossy",),
            "studio": ("STUDIO",),
        }
        for key, texts in cases.items():
            for text in texts:
                self.assertEqual(normalize_finish_key(text), key, text)
        for bad in ("", None, "velvet", "atmos"):
            self.assertEqual(normalize_finish_key(bad), "")
        with self.assertRaises(KeyError):
            finish_params("velvet")
        with self.assertRaises(KeyError):
            apply_finish_to_material_dict({}, "velvet")


class TestNamedFinishMaterial(unittest.TestCase):
    def test_apply_writes_name_and_scalars(self) -> None:
        for key in FINISH_KEYS:
            if key == "studio":
                continue
            with self.subTest(finish=key):
                out = apply_finish_to_material_dict({"roughness": 0.5, "preset": "glossy"}, key)
                self.assertEqual(out["finish"], key)
                self.assertNotIn("preset", out)
                np.testing.assert_allclose(_params_tuple(out), EXPECTED_PARAMS[key])
        sig = apply_finish_to_material_dict({}, "atmos_signature")
        self.assertEqual(sig["metal"]["finish"], "atmos_brushed")
        self.assertEqual(sig["nonmetal"]["finish"], "atmos_haze")
        np.testing.assert_allclose(_params_tuple(sig["metal"]), EXPECTED_PARAMS["atmos_brushed"])
        np.testing.assert_allclose(_params_tuple(sig["nonmetal"]), EXPECTED_PARAMS["atmos_haze"])
        # Legacy names are accepted as the finish argument and stored canonically
        self.assertEqual(apply_finish_to_material_dict({}, "ATMOS Mist")["finish"], "atmos_haze")

    def test_studio_keeps_style_material_unless_forced(self) -> None:
        mat = {"roughness": 0.2, "preset": "Chalk", "metal": {"roughness": 0.1, "finish": "ATMOS Satin"}}
        kept = apply_finish_to_material_dict(mat, "studio")
        self.assertEqual(kept["roughness"], 0.2)
        self.assertEqual(kept["preset"], "chalk")
        self.assertEqual(kept["metal"]["finish"], "atmos_brushed")
        self.assertEqual(mat["metal"]["finish"], "ATMOS Satin")  # input untouched
        forced = apply_finish_to_material_dict(mat, "studio", force=True)
        self.assertNotIn("finish", forced)
        self.assertNotIn("preset", forced)
        np.testing.assert_allclose(_params_tuple(forced), EXPECTED_PARAMS["studio"])
        self.assertEqual(identify_finish_from_material(forced), "studio")

    def test_uniform_finish_overwrites_existing_profiles(self) -> None:
        mat = {"metal": {"roughness": 0.1, "finish": "atmos_brushed"}, "nonmetal": {"roughness": 0.6, "preset": "chalk"}}
        out = apply_finish_to_material_dict(mat, "atmos_ink")
        for sub in ("metal", "nonmetal"):
            self.assertNotIn("finish", out[sub])
            self.assertNotIn("preset", out[sub])
            np.testing.assert_allclose(_params_tuple(out[sub]), EXPECTED_PARAMS["atmos_ink"])
        validate_style_dict(upgrade_legacy_dict({"material": out}, kind="style"))

    def test_identify_explicit_name_wins_else_scalars(self) -> None:
        for key in FINISH_KEYS:
            if key == "studio":
                continue
            with self.subTest(finish=key):
                named = apply_finish_to_material_dict({}, key)
                self.assertEqual(identify_finish_from_material(named), key)
                self.assertEqual(identify_finish_from_material(_strip_names(named)), key)
        # Name wins over mismatching scalars
        self.assertEqual(identify_finish_from_material({"finish": "atmos_ink", "roughness": 0.1}), "atmos_ink")
        self.assertEqual(identify_finish_from_material({"preset": "atmos_porcelain"}), "clay")
        self.assertEqual(identify_finish_from_material(dict(FINISHES["studio"].params)), "studio")
        self.assertIsNone(identify_finish_from_material({"roughness": 0.5}))
        self.assertIsNone(identify_finish_from_material(None))
        # A nameless haze base with a mismatched metal profile is not Signature
        near = _strip_names(apply_finish_to_material_dict({}, "atmos_signature"))
        near["metal"]["roughness"] += 0.01
        self.assertNotEqual(identify_finish_from_material(near), "atmos_signature")
        bad = dict(FINISHES["clay"].params)
        bad["roughness"] = float("nan")
        self.assertIsNone(identify_finish_from_material(bad))

    def test_every_finish_validates_and_round_trips_on_bundled_styles(self) -> None:
        for style_name, key in itertools.product(BUNDLED_STYLES, FINISH_KEYS):
            with self.subTest(style=style_name, finish=key):
                style = _bundled_style(style_name)
                original = copy.deepcopy(style.get("material")) if isinstance(style.get("material"), dict) else {}
                style["material"] = apply_finish_to_material_dict(style.get("material"), key)
                reloaded = json.loads(json.dumps(validate_style_dict(style)))
                mat = reloaded.get("material", {})
                if key == "studio":
                    for k in MATERIAL_KEYS:
                        if k in original:
                            self.assertEqual(mat[k], original[k], k)
                else:
                    self.assertEqual(mat["finish"], key)
                    np.testing.assert_allclose(_params_tuple(mat), EXPECTED_PARAMS[key])
                    self.assertEqual(identify_finish_from_material(mat), key)


class TestFinishSchema(unittest.TestCase):
    @staticmethod
    def _style(material: dict) -> dict:
        return {"schema_version": SCHEMA_VERSION, "material": material}

    def test_top_level_finish_and_preset_validate_for_every_key(self) -> None:
        for key in FINISH_KEYS:
            with self.subTest(finish=key):
                validate_style_dict(self._style({"finish": key}))
                validate_style_dict(self._style({"preset": key}))
                validate_style_dict(self._style({"finish": key, "roughness": 0.5}))

    def test_profiles_and_maps_accept_finish_names(self) -> None:
        validate_style_dict(
            self._style(
                {
                    "finish": "atmos_signature",
                    "metal": {"finish": "atmos_brushed", "roughness": 0.3},
                    "nonmetal": {"finish": "atmos_haze"},
                    "by_element": {"Pt": "atmos_brushed", "O": {"finish": "atmos_ink", "ao_factor": 0.4}, "C": "clay"},
                    "by_site": {"Pt1": "atmos_signature", "O2": {"preset": "atmos_frosted"}},
                }
            )
        )

    def test_unknown_names_fail_validation(self) -> None:
        for material in (
            {"finish": "velvet"},
            {"metal": {"finish": "velvet"}},
            {"by_element": {"Cu": "velvet"}},
            {"by_site": {"Cu1": "velvet"}},
        ):
            with self.subTest(material=material), self.assertRaises(SchemaValidationError):
                validate_style_dict(self._style(material))

    def test_bake_canonicalizes_names_for_schema(self) -> None:
        mat = {
            "finish": "ATMOS Haze",
            "metal": "atmos_signature",
            "nonmetal": {"preset": "Mist"},
            "by_element": {"Cu": "atmos_signature", "O": "ATMOS Mist", "C": "Chalk", "N": {"finish": "Porcelain"}},
            "by_site": {"O4": "atmos_satin"},
        }
        bake_material_finish_names(mat)
        self.assertEqual(mat["finish"], "atmos_haze")
        self.assertEqual(mat["metal"]["finish"], "atmos_brushed")  # bare pairing name resolves by profile class
        np.testing.assert_allclose(_params_tuple(mat["metal"]), EXPECTED_PARAMS["atmos_brushed"])
        self.assertEqual(mat["nonmetal"]["preset"], "atmos_haze")
        self.assertEqual(mat["by_element"], {"Cu": "atmos_signature", "O": "atmos_haze", "C": "chalk", "N": {"finish": "clay"}})
        self.assertEqual(mat["by_site"], {"O4": "atmos_brushed"})
        validate_style_dict(self._style(mat))


class TestFinishResolve(unittest.TestCase):
    def test_signature_resolves_per_element_class(self) -> None:
        brushed, haze = EXPECTED_PARAMS["atmos_brushed"], EXPECTED_PARAMS["atmos_haze"]
        named_top = {"material": {"finish": "atmos_signature"}}
        baked = {"material": apply_finish_to_material_dict({}, "atmos_signature")}
        by_element = {"material": {"by_element": {el: "atmos_signature" for el in METALS + NONMETALS}}}
        for style in (named_top, baked, by_element):
            for el in METALS:
                kw = resolve_atom_material_kwargs(el, style)
                np.testing.assert_allclose(_params_tuple(kw), brushed, err_msg=el)
                self.assertEqual(kw["shader_mode"], "brushed", el)
            for el in NONMETALS:
                kw = resolve_atom_material_kwargs(el, style)
                np.testing.assert_allclose(_params_tuple(kw), haze, err_msg=el)
                self.assertEqual(kw["shader_mode"], "haze", el)

    def test_layer_order_and_scalar_refinement(self) -> None:
        style = {"material": {"finish": "atmos_frosted", "by_element": {"O": "atmos_ink"}, "by_site": {"C7": "clay"}}}
        self.assertEqual(resolve_atom_material_kwargs("N", style)["shader_mode"], "frosted")
        self.assertEqual(resolve_atom_material_kwargs("O", style)["shader_mode"], "ink")
        self.assertEqual(resolve_atom_material_kwargs("C", style, site_label="C7")["shader_mode"], "clay")
        kw = resolve_atom_material_kwargs("O", style, atom_override="ATMOS Haze")
        self.assertEqual(kw["shader_mode"], "haze")
        np.testing.assert_allclose(_params_tuple(kw), EXPECTED_PARAMS["atmos_haze"])
        refined = resolve_atom_material_kwargs("C", {"material": {"finish": "clay", "roughness": 0.5}})
        self.assertEqual(refined["shader_mode"], "clay")
        self.assertEqual(refined["roughness"], 0.5)
        self.assertEqual(refined["ao_factor"], FINISHES["clay"].params["ao_factor"])
        plain = resolve_atom_material_kwargs("C", {"material": {"roughness": 0.4}})
        self.assertEqual(plain["shader_mode"], "")
        self.assertEqual(resolve_atom_material_kwargs("Cu", {}, atom_override="atmos_signature")["shader_mode"], "brushed")

    def test_patch_stores_finish_names(self) -> None:
        res = apply_patch_expressions(
            "atom[Pt].finish=atmos_satin; atom[O].finish=Glossy",
            style={"schema_version": SCHEMA_VERSION, "name": "slab"},
            symbols=["Pt", "Pt", "C", "O"],
        )
        st = validate_style_dict(res["style"])
        self.assertEqual(st["material"]["by_element"], {"Pt": "atmos_brushed", "O": "glossy"})

        res_site = apply_patch_expressions(
            "atom[0].finish=atmos_signature",
            style={"schema_version": SCHEMA_VERSION},
            symbols=["Pt", "O"],
            site_labels=["Pt_top", "O_ads"],
        )
        st_site = validate_style_dict(res_site["style"])
        self.assertEqual(st_site["material"]["by_site"]["Pt_top"], "atmos_signature")
        kw = resolve_atom_material_kwargs("Pt", st_site, site_label="Pt_top")
        self.assertEqual(kw["shader_mode"], "brushed")
        self.assertAlmostEqual(kw["metallic"], 0.92)

    def test_cli_texture_accepts_names_and_legacy_names(self) -> None:
        parser = build_parser()
        for text, key in (
            ("ATMOS Haze", "atmos_haze"), ("atmos_signature", "atmos_signature"), ("Clay", "clay"),
            ("glossy", "glossy"), ("Porcelain", "clay"), ("ATMOS Satin", "atmos_brushed"), ("atmos_mist", "atmos_haze"),
        ):
            self.assertEqual(parser.parse_args(["render", "x.xyz", "--texture", text]).texture, key)
        with self.assertRaises(SystemExit):
            parser.parse_args(["render", "x.xyz", "--texture", "velvet"])

    def test_cli_atom_material_stores_names_and_validates(self) -> None:
        from unittest import mock

        from atmos_studio.cli import cmd_render

        captured_style: dict = {}

        def _fake_blender_run(cmd, **_kwargs):
            if "--style" in cmd:
                captured_style.update(json.loads(Path(cmd[cmd.index("--style") + 1]).read_text(encoding="utf-8")))
            if "--out" in cmd:
                Path(cmd[cmd.index("--out") + 1]).write_bytes(b"PNG")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory(prefix="atmos_cli_am_") as td:
            out_png = Path(td) / "out.png"
            out_png.write_bytes(b"")
            args = build_parser().parse_args(
                ["render", str(CU_BULK), "-o", str(out_png), "--atom-material", "Cu=atmos_satin", "0=Porcelain",
                 "--blender", str(out_png)]
            )
            with mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_blender_run):
                self.assertEqual(cmd_render(args), 0)
        validate_style_dict(captured_style)
        self.assertEqual(captured_style["material"]["by_element"]["Cu"], "atmos_brushed")


class TestStandaloneLoading(unittest.TestCase):
    def test_elements_loads_finishes_by_path_without_heavy_imports(self) -> None:
        """Blender loads ``elements.py`` by file path; the finish module must follow without the package."""
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "probe.py"
            script.write_text(
                "import importlib.util, json, sys\n"
                "path = sys.argv[1]\n"
                "spec = importlib.util.spec_from_file_location('_atmos_scene_elements', path)\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "sys.modules['_atmos_scene_elements'] = mod\n"
                "spec.loader.exec_module(mod)\n"
                "kw_cu = mod.resolve_atom_material_kwargs('Cu', {'material': {'by_element': {'Cu': 'atmos_signature'}}})\n"
                "print(json.dumps({\n"
                "    'finishes': '_atmos_finishes' in sys.modules,\n"
                "    'package': 'atmos_studio' in sys.modules,\n"
                "    'heavy': sorted(m for m in ('numpy', 'PIL', 'ase', 'PySide6') if m in sys.modules),\n"
                "    'cu_metallic': kw_cu['metallic'],\n"
                "    'cu_mode': kw_cu['shader_mode'],\n"
                "    'n_presets': len(mod.ATOM_MATERIAL_PRESETS),\n"
                "}))\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, "-I", str(script), str(REPO_ROOT / "atmos_studio" / "elements.py")],
                capture_output=True,
                text=True,
                cwd=tmp,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(out["finishes"])
        self.assertFalse(out["package"])
        self.assertEqual(out["heavy"], [])
        self.assertAlmostEqual(out["cu_metallic"], 0.92)
        self.assertEqual(out["cu_mode"], "brushed")
        self.assertEqual(out["n_presets"], len(FINISH_KEYS))

    def test_addon_bundle_and_standalone_data_include_finishes(self) -> None:
        from atmos_studio import cli

        entries = cli._standalone_add_data_entries(cli.package_dir(), cli.package_root())
        self.assertTrue(any("finishes.py" in e for e in entries))
        with tempfile.TemporaryDirectory() as tmp:
            cli._stage_addon_bundle(Path(tmp) / "addon")
            self.assertTrue((Path(tmp) / "addon" / "finishes.py").is_file())


def _shade(key: str, normals: np.ndarray, base: np.ndarray, *, mode: int | None = None, **over: float) -> np.ndarray:
    p = {**FINISHES[key].params, **over}
    return shade_finish_numpy(
        normals, base, metallic=p["metallic"], roughness=p["roughness"], coat_weight=p["coat_weight"],
        coat_roughness=p["coat_roughness"], subsurface_weight=p["subsurface_weight"], ao_factor=p["ao_factor"],
        light_dir=(0.6, 0.3, 0.74), shader_mode=shader_mode_id(FINISHES[key].shader_mode) if mode is None else mode,
    )


class TestFinishPreview(unittest.TestCase):
    def test_previews_are_distinct_and_shaped(self) -> None:
        imgs = {k: render_finish_preview(k, 48) for k in FINISH_KEYS}
        for key, img in imgs.items():
            self.assertEqual(img.shape, (48, 48, 4), key)
            self.assertEqual(img.dtype, np.uint8)
            self.assertEqual(int(img[0, 0, 3]), 0)  # transparent corner
            self.assertEqual(int(img[24, 24, 3]), 255)
        for a, b in itertools.combinations(FINISH_KEYS, 2):
            mask = (imgs[a][..., 3] > 250) & (imgs[b][..., 3] > 250)
            diff = np.abs(imgs[a][..., :3].astype(float) - imgs[b][..., :3].astype(float))[mask].mean()
            self.assertGreater(diff, 1.0, f"{a} vs {b} thumbnails look the same")

    def test_signature_preview_splits_brushed_metal_and_haze_nonmetal(self) -> None:
        sig = render_finish_preview("atmos_signature", 64).astype(float)
        brushed = render_finish_preview("atmos_brushed", 64, base_rgb=PREVIEW_METAL_RGB).astype(float)
        haze = render_finish_preview("atmos_haze", 64, base_rgb=PREVIEW_NONMETAL_RGB).astype(float)
        np.testing.assert_allclose(sig[20:44, 8:28, :3], brushed[20:44, 8:28, :3], atol=1.0)
        np.testing.assert_allclose(sig[20:44, 36:56, :3], haze[20:44, 36:56, :3], atol=1.0)
        # Even-diameter split keeps a visible center seam
        mid_luma = sig[32, 31:33, :3].mean()
        adj_luma = 0.5 * (sig[32, 28, :3].mean() + sig[32, 35, :3].mean())
        self.assertLess(mid_luma, adj_luma * 0.85)

    def test_light_follows_key_direction(self) -> None:
        left = render_finish_preview("studio", 64, light_dir=(-0.8, 0.2, 0.55)).astype(float)
        lum = left[..., :3].mean(axis=-1)
        self.assertGreater(lum[24:40, 8:24].mean(), lum[24:40, 40:56].mean() + 10.0)

    def test_ink_draws_dark_silhouette(self) -> None:
        img = render_finish_preview("atmos_ink", 128).astype(float)
        # Pixel at radius ~0.96 (rim) is pure ink; the center stays a light matte
        np.testing.assert_allclose(img[63, 125, :3], np.asarray(INK_RGB) * 255.0, atol=1.5)
        self.assertGreater(img[64, 64, :3].mean(), 80.0)

    def test_shader_modes_change_shading(self) -> None:
        coords = np.linspace(-0.9, 0.9, 9)
        x, y = np.meshgrid(coords, coords)
        nz = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
        normals = np.stack([x, y, nz], axis=-1)
        base = np.broadcast_to(np.asarray([0.45, 0.55, 0.65]), normals.shape)
        for key in ("clay", "atmos_frosted", "atmos_haze", "atmos_ink", "atmos_brushed"):
            with self.subTest(finish=key):
                moded = _shade(key, normals, base)
                standard = _shade(key, normals, base, mode=0)
                self.assertTrue(np.all(np.isfinite(moded)))
                self.assertGreater(float(np.abs(moded - standard).mean()), 0.01)

    def test_coat_haze_only_on_coated_finishes(self) -> None:
        # Grazing normal facing away from the key: rim light comes only from the coat Fresnel haze.
        n = np.asarray([[-0.995, 0.0, 0.0999]])
        base = np.asarray([[0.4, 0.45, 0.5]])

        def rim(key: str, **over: float) -> float:
            return float(_shade(key, n, base, **over).mean())

        self.assertGreater(rim("glossy"), rim("glossy", coat_weight=0.0) + 0.03)
        self.assertGreater(rim("glossy"), rim("chalk") + 0.05)
        self.assertAlmostEqual(rim("flat"), rim("flat", coat_weight=0.0))  # Flat carries no coat

    def test_back_lit_shading_stays_finite(self) -> None:
        for mode in range(len(SHADER_MODES)):
            rgb = shade_finish_numpy(
                np.asarray([[[0.0, 0.0, 1.0]]]), np.asarray([[[0.5, 0.5, 0.5]]]),
                metallic=0.0, roughness=0.5, coat_weight=0.0, coat_roughness=0.04, subsurface_weight=0.0,
                ao_factor=0.0, light_dir=(0.0, 0.0, -1.0), shader_mode=mode,
            )
            self.assertTrue(np.all(np.isfinite(rgb)), mode)


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestGLFinishPacking(unittest.TestCase):
    def test_shader_declares_finish_and_mode_attributes(self) -> None:
        from atmos_studio.qt_gui import gl_viewport as glv

        self.assertEqual(glv.SPHERE_INSTANCE_FLOATS, 17)
        self.assertIn("layout(location = 4) in vec4 iFinish;", glv._SPHERE_VERT)
        self.assertIn("layout(location = 5) in float iShaderMode;", glv._SPHERE_VERT)
        self.assertIn("flat out int vShaderMode;", glv._SPHERE_VERT)
        self.assertEqual(glv._SPHERE_VERT.count("vFinish = iFinish;"), 3)
        for token in ("in vec4 vFinish;", "flat in int vShaderMode;", "float _vnoise(vec3 p)", "coatSpec", "fCoat",
                      "contactAo", "coatHaze", "(1.0 - coatW * fCoat)"):
            self.assertIn(token, glv._SPHERE_FRAG)
        for mode_id in range(1, len(SHADER_MODES)):
            self.assertIn(f"shaderMode == {mode_id}", glv._SPHERE_FRAG)

    def test_signature_packs_per_element_finish_and_mode(self) -> None:
        from atmos_studio.qt_gui.gl_viewport import pack_sphere_instances
        from atmos_studio.viewport3d import ViewportScene

        st = {
            "symbols": ["Cu", "Pt", "C", "O"],
            "positions": [[0.0, 0.0, 0.0], [2.6, 0.0, 0.0], [1.3, 0.0, 1.9], [1.3, 0.0, 3.05]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        style = _bundled_style("studio")
        style["material"] = apply_finish_to_material_dict(style.get("material"), "atmos_signature")
        vp = ViewportScene.from_neutral_dict(st, style, bonds_mode="none")
        arr = pack_sphere_instances(vp, "atmos_signature")
        self.assertEqual(arr.shape, (4, 17))
        self.assertEqual(arr.dtype, np.float32)
        cols = [8, 9, 12, 13, 14, 15]  # metallic, roughness, coat_w, coat_r, sss_w, ao
        keys = ("metallic", "roughness", "coat_weight", "coat_roughness", "subsurface_weight", "ao_factor")
        for row, fin, mode in ((0, "atmos_brushed", 5), (1, "atmos_brushed", 5), (2, "atmos_haze", 3), (3, "atmos_haze", 3)):
            np.testing.assert_allclose(arr[row, cols], [FINISHES[fin].params[k] for k in keys], atol=1e-6, err_msg=str(row))
            self.assertEqual(int(arr[row, 16]), mode, row)

        # Without per-atom arrays the viewport finish fills the columns (pairing -> non-metal half)
        vp.atom_metallics = None
        vp.atom_roughnesses = None
        vp.atom_finish_params = None
        arr_fb = pack_sphere_instances(vp, "ATMOS Mist")
        np.testing.assert_allclose(arr_fb[:, cols], np.tile([FINISHES["atmos_haze"].params[k] for k in keys], (4, 1)), atol=1e-6)
        np.testing.assert_allclose(arr_fb[:, 16], 3.0)
        arr_studio = pack_sphere_instances(vp, "studio")
        np.testing.assert_allclose(arr_studio[:, 8], 0.0)
        np.testing.assert_allclose(arr_studio[:, 16], 0.0)


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestFinishGalleryWidget(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_four_plus_four_layout_and_legacy_names(self) -> None:
        from PySide6.QtCore import QPointF

        from atmos_studio.qt_gui.widgets import FinishSpherePicker

        picker = FinishSpherePicker()
        try:
            self.assertEqual(picker.count(), 11)
            self.assertEqual(tuple(picker.itemText(i) for i in range(11)), ALL_TITLES)
            self.assertEqual(picker.itemText(99), "")
            self.assertEqual(picker.currentIndex(), 0)
            self.assertEqual(picker.currentText(), "Studio")
            for text, idx in (("Clay", 1), ("ATMOS Porcelain", 1), ("glossy", 3), ("ATMOS Mist", 5),
                              ("atmos_haze", 5), ("atmos_satin", 8), ("Chalk", 9), ("flat", 10), ("velvet", -1)):
                self.assertEqual(picker.findText(text), idx, text)

            seen: list[str] = []
            picker.currentTextChanged.connect(seen.append)
            picker.setCurrentText("Signature")
            self.assertEqual(picker.currentText(), "ATMOS Signature")
            self.assertEqual(picker.currentKey(), "atmos_signature")
            picker.setCurrentText("velvet")
            picker.setCurrentIndex(7)
            picker.setCurrentText("Chalk")  # hidden finishes stay selectable
            self.assertEqual(picker.currentKey(), "chalk")
            picker.setCurrentIndex(0)
            self.assertEqual(seen, ["ATMOS Signature", "Chalk", "Studio"])

            # Fits a 340 px inspector; only gallery finishes get spheres, ATMOS row above Core row
            picker.set_ui_scale(1.0)
            self.assertLessEqual(picker.minimumSizeHint().width(), 340)
            picker.resize(340, picker.height())
            cells = {idx: rect for idx, rect, _c, _r in picker._cells()}
            self.assertEqual(sorted(cells), list(range(8)))
            atmos_bottom = max(cells[i].bottom() for i in range(4, 8))
            core_top = min(cells[i].top() for i in range(4))
            self.assertLessEqual(atmos_bottom, core_top + 1e-6)
            self.assertTrue(all(cells[i].right() <= 340.0 + 1e-6 for i in cells))
            self.assertEqual(picker._hit_index(cells[6].center()), 6)
            self.assertEqual(picker._hit_index(cells[0].center()), 0)
            self.assertEqual(picker._hit_index(QPointF(-5.0, -5.0)), -1)

            h1 = picker.height()
            picker.set_ui_scale(1.3)
            self.assertGreater(picker.height(), h1)
            picker.set_light_direction(200.0, 20.0)
            self.assertFalse(picker.grab().toImage().isNull())
        finally:
            picker.deleteLater()
            self.app.processEvents()

    def test_finish_combo_items_list_every_finish(self) -> None:
        from PySide6.QtWidgets import QComboBox

        from atmos_studio.qt_gui.ui_builders import add_finish_combo_items

        combo = QComboBox()
        try:
            add_finish_combo_items(combo)
            texts = [combo.itemText(i) for i in range(combo.count()) if combo.itemText(i)]
            self.assertEqual(tuple(texts), ALL_TITLES)
        finally:
            combo.deleteLater()


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class _GuiWindowCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_finish_test_settings_")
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

    def _window(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda payload: None  # type: ignore[method-assign]
        return win

    def _open(self, win, path: Path) -> None:
        win.open_path(str(path))
        self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))


class TestFinishGuiRoundTrip(_GuiWindowCase):
    def test_signature_in_gui_cli_style_undo_and_project_round_trip(self) -> None:
        from atmos_studio.core.project import load_project

        with tempfile.TemporaryDirectory(prefix="atmos_finish_proj_") as tmp:
            td = Path(tmp)
            src = td / "cu.cif"
            shutil.copy(CU_BULK, src)
            win = self._window()
            try:
                self._open(win, src)
                self.assertEqual(win.combo_texture.currentText(), "Studio")
                combo_sel = [win.combo_sel_atom_material.itemText(i) for i in range(win.combo_sel_atom_material.count())]
                self.assertEqual(combo_sel[0], "Default")
                self.assertEqual(tuple(t for t in combo_sel[1:] if t), ALL_TITLES)
                win._history.clear()
                win._record_history_snapshot()

                win.combo_texture.setCurrentText("Signature")
                self.app.processEvents()
                self.assertEqual(win.combo_texture.currentText(), "ATMOS Signature")
                fp = np.asarray(win._vp_scene.atom_finish_params)
                self.assertEqual(fp.shape, (len(win._structure_cache["symbols"]), 5))
                np.testing.assert_allclose(win._vp_scene.atom_metallics, 0.92)  # Cu -> Brushed
                np.testing.assert_allclose(fp[:, 3], FINISHES["atmos_brushed"].params["ao_factor"], atol=1e-6)
                np.testing.assert_allclose(fp[:, 4], SHADER_MODE_IDS["brushed"])

                eff = win._effective_cfg_for_cli(win._collect_config())
                style_out = validate_style_dict(json.loads(Path(eff.style).read_text(encoding="utf-8")))
                self.assertEqual(style_out["material"]["finish"], "atmos_signature")
                self.assertEqual(identify_finish_from_material(style_out["material"]), "atmos_signature")

                win.undo()
                self.app.processEvents()
                self.assertEqual(win.combo_texture.currentText(), "Studio")
                win.redo()
                self.app.processEvents()
                self.assertEqual(win.combo_texture.currentText(), "ATMOS Signature")

                proj = win.save_project_file(td / "cu_sig")
            finally:
                win.close()
                self.app.processEvents()

            data = load_project(proj)
            pres_style = data["presentation"]["style"]
            if isinstance(pres_style, dict) and "material" in pres_style:
                validate_style_dict(upgrade_legacy_dict(pres_style, kind="style"))

            win2 = self._window()
            try:
                win2.open_path(str(proj))
                self.assertTrue(_process_until(self.app, lambda: win2._project_path == Path(proj).resolve()))
                self.assertTrue(_process_until(self.app, lambda: win2.combo_texture.currentText() == "ATMOS Signature"))

                # Reverting a reopened project back to Studio must update resolved style & GL
                win2.combo_texture.setCurrentText("Studio")
                self.app.processEvents()
                reverted = win2._resolve_style_dict()
                self.assertEqual(identify_finish_from_material(reverted["material"]), "studio")
                np.testing.assert_allclose(win2._vp_scene.atom_metallics, 0.0)
                np.testing.assert_allclose(np.asarray(win2._vp_scene.atom_finish_params)[:, 4], 0.0)

                # A hidden finish (Chalk) round-trips through the picker and the exported style
                win2.combo_texture.setCurrentText("Chalk")
                self.app.processEvents()
                self.assertEqual(win2.combo_texture.currentText(), "Chalk")
                eff2 = win2._effective_cfg_for_cli(win2._collect_config())
                st2 = validate_style_dict(json.loads(Path(eff2.style).read_text(encoding="utf-8")))
                self.assertEqual(identify_finish_from_material(st2["material"]), "chalk")

                # Switching combo_style to matte while an ATMOS finish is selected adopts matte's material
                win2.combo_texture.setCurrentText("ATMOS Signature")
                self.app.processEvents()
                matte_idx = win2.combo_style.findText("matte")
                if matte_idx >= 0:
                    win2.combo_style.setCurrentIndex(matte_idx)
                    self.app.processEvents()
                    self.assertEqual(win2.combo_texture.currentText(), "Studio")
            finally:
                win2.close()
                self.app.processEvents()


class TestResetScene(_GuiWindowCase):
    def test_reset_scene_restores_defaults_in_one_undo_step(self) -> None:
        win = self._window()
        try:
            self.assertFalse(win.btn_reset_scene.isEnabled())
            self.assertFalse(win.reset_scene())

            self._open(win, CU_BULK)
            self.assertTrue(win.btn_reset_scene.isEnabled())
            n0 = len(win._structure_cache["symbols"])
            win._history.clear()
            win._record_history_snapshot()

            # 1. Finish
            win.combo_texture.setCurrentText("ATMOS Haze")
            self.app.processEvents()
            self.assertEqual(win.combo_texture.currentText(), "ATMOS Haze")
            # 2. Boundary (structural)
            win.spin_rep_x.setValue(2.0)
            win._schedule_inspect()
            self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) > n0, timeout_s=15.0))
            n_rep = len(win._structure_cache["symbols"])
            # 3. Pipeline step
            win.apply_pipeline_action("add_pipeline_step", kind="compute", params={"name": "cn_unit", "expr": "cn"})
            self.assertTrue(_process_until(self.app, lambda: len(win.doc.pipeline) == 1, timeout_s=15.0))
            _pump(self.app, 0.5)
            # 4. Color by
            win.combo_color_by.setCurrentIndex(win.combo_color_by.findData("z"))
            self.app.processEvents()
            self.assertEqual(win._color_by_column(), "z")
            # 5. Selection + 6. per-atom override (records the last undo snapshot)
            win._selected_atoms = {0}
            win._on_sel_atom_material_changed("ATMOS Ink")
            self.app.processEvents()
            self.assertEqual(win._custom_atom_materials, {0: "atmos_ink"})
            self.assertEqual(int(np.asarray(win._vp_scene.atom_finish_params)[0, 4]), SHADER_MODE_IDS["ink"])

            win.btn_reset_scene.click()
            self.assertTrue(
                _process_until(self.app, lambda: len(win._structure_cache["symbols"]) == n0 and not win.doc.pipeline, timeout_s=15.0)
            )
            _pump(self.app, 0.3)
            self.assertEqual(win.combo_texture.currentText(), "Studio")
            self.assertEqual(win.spin_rep_x.value(), 1.0)
            self.assertEqual(win.doc.pipeline, [])
            self.assertEqual(win._color_by_column(), "none")
            self.assertEqual(win._selected_atoms, set())
            self.assertEqual(win._custom_atom_materials, {})
            np.testing.assert_allclose(np.asarray(win._vp_scene.atom_finish_params)[:, 4], 0.0)
            self.assertTrue(win.btn_reset_scene.isEnabled())

            win.undo()
            self.assertTrue(
                _process_until(self.app, lambda: len(win._structure_cache["symbols"]) == n_rep, timeout_s=15.0)
            )
            _pump(self.app, 0.3)
            self.assertEqual(win.combo_texture.currentText(), "ATMOS Haze")
            self.assertEqual(win.spin_rep_x.value(), 2.0)
            self.assertEqual(len(win.doc.pipeline), 1)
            self.assertEqual(win._color_by_column(), "z")
            self.assertEqual(win._selected_atoms, {0})
            self.assertEqual(win._custom_atom_materials, {0: "atmos_ink"})
        finally:
            win.close()
            self.app.processEvents()

    def test_reset_scene_entry_points(self) -> None:
        win = self._window()
        try:
            self.assertEqual(win.btn_reset_scene.toolTip(), "Reset Scene & Display to Defaults (Ctrl+Shift+R)")
            self.assertIn("Reset Scene to Defaults", win._act_reset_scene.text())
            self.assertFalse(win._act_reset_scene.isEnabled())
            self._open(win, CU_BULK)
            self.assertTrue(win._act_reset_scene.isEnabled())
            # Display-only reset (no boundary/pipeline change) restores overlays & is 1-step undoable
            win.combo_texture.setCurrentText("ATMOS Frosted")
            win.chk_show_axes.setChecked(False)
            win.chk_scale_bar.setChecked(False)
            self.app.processEvents()
            win._act_reset_scene.trigger()
            self.assertTrue(_process_until(self.app, lambda: win.combo_texture.currentText() == "Studio"))
            self.assertTrue(win.chk_show_axes.isChecked())
            self.assertTrue(win.chk_scale_bar.isChecked())
            win.undo()
            self.app.processEvents()
            self.assertEqual(win.combo_texture.currentText(), "ATMOS Frosted")
            self.assertFalse(win.chk_show_axes.isChecked())
            self.assertFalse(win.chk_scale_bar.isChecked())
        finally:
            win.close()
            self.app.processEvents()

    def test_legacy_finish_upgrade_and_dotted_material_finish_patch(self) -> None:
        from atmos_studio.core.patch import apply_patch_expressions
        from atmos_studio.core.schema import upgrade_legacy_dict, validate_style_dict
        from atmos_studio.elements import resolve_atom_material_kwargs

        # 1. upgrade_legacy_dict canonicalizes legacy ATMOS finish aliases across all material slots
        legacy = {
            "schema_version": "1.0",
            "material": {
                "finish": "atmos_porcelain",
                "metal": {"finish": "atmos_satin"},
                "nonmetal": {"finish": "atmos_mist"},
                "by_element": {"O": "atmos_mist", "Pt": {"finish": "atmos_satin"}},
            },
        }
        upgraded = validate_style_dict(upgrade_legacy_dict(legacy, kind="style"))
        self.assertEqual(upgraded["material"]["finish"], "clay")
        self.assertEqual(upgraded["material"]["metal"]["finish"], "atmos_brushed")
        self.assertEqual(upgraded["material"]["nonmetal"]["finish"], "atmos_haze")
        self.assertEqual(upgraded["material"]["by_element"]["O"], "atmos_haze")
        self.assertEqual(upgraded["material"]["by_element"]["Pt"]["finish"], "atmos_brushed")

        # 2. Dotted material.finish=... patch overrides stale Signature profiles & accepts legacy aliases
        sig_style = validate_style_dict({"schema_version": "1.0", "material": apply_finish_to_material_dict({}, "atmos_signature")})
        res_ink = apply_patch_expressions("material.finish=atmos_ink", style=sig_style)
        self.assertEqual(resolve_atom_material_kwargs("Cu", res_ink["style"])["shader_mode"], "ink")
        self.assertEqual(resolve_atom_material_kwargs("O", res_ink["style"])["shader_mode"], "ink")

        res_alias = apply_patch_expressions("material.finish=atmos_mist", style=sig_style)
        self.assertEqual(resolve_atom_material_kwargs("Cu", res_alias["style"])["shader_mode"], "haze")


_CYCLES_DRIVER = r"""
import bpy, importlib.util, json, sys
argv = sys.argv[sys.argv.index('--') + 1:]
sb_path, tmp = argv[0], argv[1]
spec = importlib.util.spec_from_file_location('_atmos_scene_builder_probe', sb_path)
sb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sb)
cfg = json.load(open(tmp + '/cfg.json', encoding='utf-8'))


def mat_info(m):
    nodes = m.node_tree.nodes
    bsdf = next((n for n in nodes if n.bl_idname == 'ShaderNodeBsdfPrincipled'), None)

    def val(name):
        return float(bsdf.inputs[name].default_value) if bsdf is not None and name in bsdf.inputs else None

    return {
        'name': m.name,
        'mode': str(m['atmos_shader_mode']),
        'nodes': sorted({n.bl_idname for n in nodes}),
        'metallic': val('Metallic'),
        'transmission': val('Transmission Weight'),
        'sheen': val('Sheen Weight'),
        'aniso': val('Anisotropic'),
        'attrs': [n.attribute_name for n in nodes if n.bl_idname == 'ShaderNodeAttribute' and n.outputs['Color'].is_linked],
    }


def build_and_render(structure, style, key, res, samples):
    sb.build_scene(structure, style, view='side-oblique', resolution=(res, res), reset_factory=True)
    sc = bpy.context.scene
    bounces = [int(sc.cycles.max_bounces), int(sc.cycles.transmission_bounces)]
    sc.cycles.device = 'CPU'
    sc.cycles.samples = samples
    sc.cycles.seed = 7
    sc.cycles.use_animated_seed = False
    sc.cycles.use_adaptive_sampling = False
    sc.cycles.use_denoising = False
    sc.render.filepath = tmp + '/' + key + '.png'
    bpy.ops.render.render(write_still=True)
    mats = [mat_info(m) for m in bpy.data.materials if m.users and m.use_nodes and 'atmos_shader_mode' in m]
    return {'mats': mats, 'bounces': bounces}


out = {'package_loaded': 'atmos_studio' in sys.modules, 'small': {}, 'gn': {}}
for key, style in cfg['styles'].items():
    out['small'][key] = build_and_render(cfg['small'], style, key, 160, 8)
for key, style in cfg['gn_styles'].items():
    out['gn'][key] = build_and_render(cfg['gn'], style, 'gn_' + key, 64, 2)
json.dump(out, open(tmp + '/out.json', 'w', encoding='utf-8'))
print('FINISH_RENDER_OK')
"""

CYCLES_MODES = ("clay", "atmos_frosted", "atmos_haze", "atmos_ink", "atmos_signature")


class TestCyclesFinishRender(unittest.TestCase):
    def test_procedural_finishes_build_and_render_distinctly(self) -> None:
        from PIL import Image

        from atmos_studio.cli import find_blender_executable

        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            self.skipTest("Blender executable not found")

        # Cu(100) 2x2 patch with an atop CO molecule
        a = 2.55
        small = {
            "symbols": ["Cu", "Cu", "Cu", "Cu", "C", "O"],
            "positions": [[0.0, 0.0, 0.0], [a, 0.0, 0.0], [0.0, a, 0.0], [a, a, 0.0], [0.0, 0.0, 1.85], [0.0, 0.0, 3.0]],
            "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        # 7x7x7 grid (343 atoms > 300) takes the Geometry Nodes path; color_by colors ride on ``atom_rgba``.
        grid = [(i, j, k) for i in range(7) for j in range(7) for k in range(7)]
        gn = {
            "symbols": ["Cu" if (i + j + k) % 4 else "O" for i, j, k in grid],
            "positions": [[2.6 * i, 2.6 * j, 2.6 * k] for i, j, k in grid],
            "cell": [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
            "color_by_colors": [f"#{40 + 30 * k:02x}{90 + 20 * j:02x}{200 - 20 * i:02x}" for i, j, k in grid],
        }

        def style_for(key: str, *, bonds: bool = False) -> dict:
            bcfg = {"enabled": True, "mode": "auto", "color_mode": "bicolor"} if bonds else {"enabled": False}
            return {"bonds": bcfg, "cell": {"enabled": False}, "material": apply_finish_to_material_dict({}, key)}

        styles = {key: style_for(key) for key in CYCLES_MODES}
        styles["repeat"] = copy.deepcopy(styles["clay"])  # same finish twice gives the sampling-noise floor
        gn_styles = {key: style_for(key, bonds=(key == "atmos_signature")) for key in CYCLES_MODES}
        cfg = {"small": small, "gn": gn, "styles": styles, "gn_styles": gn_styles}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            (tmp_p / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
            drv = tmp_p / "finish_driver.py"
            drv.write_text(_CYCLES_DRIVER, encoding="utf-8")
            # Load scene_builder by path (script mode) exactly like the Blender add-on bundle does.
            proc = subprocess.run(
                [
                    str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1",
                    "--python", str(drv), "--", str(REPO_ROOT / "atmos_studio" / "scene_builder.py"), tmp_p.as_posix(),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout[-4000:] + proc.stderr[-4000:])
            self.assertIn("FINISH_RENDER_OK", proc.stdout)
            out = json.loads((tmp_p / "out.json").read_text(encoding="utf-8"))
            imgs = {k: np.asarray(Image.open(tmp_p / f"{k}.png").convert("RGBA"), dtype=np.float64) for k in styles}
            gn_imgs = {
                k: np.asarray(Image.open(tmp_p / f"gn_{k}.png").convert("RGBA"), dtype=np.float64) for k in CYCLES_MODES
            }

        self.assertFalse(out["package_loaded"])

        def modes(entry: dict) -> set[str]:
            return {m["mode"] for m in entry["mats"]}

        def nodes_of(entry: dict, mode: str) -> set[str]:
            return set().union(*(set(m["nodes"]) for m in entry["mats"] if m["mode"] == mode))

        small_out = out["small"]
        self.assertEqual(modes(small_out["clay"]), {"clay"})
        self.assertTrue({"ShaderNodeTexNoise", "ShaderNodeBump", "ShaderNodeAmbientOcclusion"} <= nodes_of(small_out["clay"], "clay"))
        self.assertEqual(modes(small_out["atmos_frosted"]), {"frosted"})
        self.assertTrue(all(m["transmission"] >= 0.7 for m in small_out["atmos_frosted"]["mats"]))
        self.assertTrue(all(b >= 8 for b in small_out["atmos_frosted"]["bounces"]), small_out["atmos_frosted"]["bounces"])
        self.assertEqual(modes(small_out["atmos_haze"]), {"haze"})
        self.assertIn("ShaderNodeLayerWeight", nodes_of(small_out["atmos_haze"], "haze"))
        self.assertTrue(all(abs(m["sheen"] - 1.0) < 1e-6 for m in small_out["atmos_haze"]["mats"]))
        self.assertEqual(modes(small_out["atmos_ink"]), {"ink"})
        self.assertTrue({"ShaderNodeEmission", "ShaderNodeMixShader", "ShaderNodeValToRGB"} <= nodes_of(small_out["atmos_ink"], "ink"))
        # Signature: Cu gets Brushed (metallic 0.92, anisotropic), C/O get Haze
        sig = small_out["atmos_signature"]
        self.assertEqual(modes(sig), {"brushed", "haze"})
        brushed_mats = [m for m in sig["mats"] if m["mode"] == "brushed"]
        self.assertTrue(brushed_mats and all(abs(m["metallic"] - 0.92) < 1e-3 and m["aniso"] > 0.5 for m in brushed_mats), brushed_mats)
        self.assertTrue(all(abs(m["metallic"]) < 1e-3 for m in sig["mats"] if m["mode"] == "haze"))

        # Geometry Nodes path: every mode's graph reads the per-point ``atom_rgba`` color
        for key in CYCLES_MODES:
            with self.subTest(gn=key):
                gn_mats = out["gn"][key]["mats"]
                expected = {"brushed", "haze"} if key == "atmos_signature" else {EXPECTED_MODES[key]}
                self.assertEqual({m["mode"] for m in gn_mats}, expected)
                atom_mats = [m for m in gn_mats if not m["name"].startswith(("mat_bond_", "mat_gn_bond_", "mat_gn_single_bond_"))]
                bond_mats = [m for m in gn_mats if m["name"].startswith(("mat_bond_", "mat_gn_bond_", "mat_gn_single_bond_"))]
                self.assertTrue(atom_mats and all("atom_rgba" in m["attrs"] for m in atom_mats), gn_mats)
                if key == "atmos_signature":
                    self.assertTrue(
                        bond_mats
                        and all(
                            ("ShaderNodeObjectInfo" in m["nodes"] or "ShaderNodeAttribute" in m["nodes"])
                            for m in bond_mats
                        ),
                        gn_mats,
                    )
                img = gn_imgs[key]
                self.assertEqual(img.shape[:2], (64, 64))
                self.assertGreater(float(img[..., :3].std()), 2.0)  # color_by gradient + shading, not a blank frame

        def blurred(img: np.ndarray) -> np.ndarray:
            # 8x8 box means suppress per-pixel sampling noise while keeping highlight / shading structure.
            return img[..., :3].reshape(20, 8, 20, 8, 3).mean(axis=(1, 3))

        for key, img in imgs.items():
            self.assertEqual(img.shape[:2], (160, 160), key)
        noise_diff = np.abs(blurred(imgs["clay"]) - blurred(imgs["repeat"]))
        noise_floor = float(noise_diff.mean())
        max_noise_floor = float(noise_diff.max())
        self.assertLess(noise_floor, 0.5)  # fixed seed: identical finish -> (near) identical image
        for a_key, b_key in itertools.combinations(CYCLES_MODES, 2):
            block_diff = np.abs(blurred(imgs[a_key]) - blurred(imgs[b_key]))
            mean_diff = float(block_diff.mean())
            if {a_key, b_key} == {"atmos_signature", "atmos_haze"}:
                # Signature shares Haze on the CO molecule; the brushed Cu atoms must still separate clearly.
                self.assertGreater(float(block_diff.max()), max(5.0, 5.0 * max_noise_floor), f"{a_key} vs {b_key} (max)")
                self.assertGreater(mean_diff, max(0.4, 5.0 * noise_floor), f"{a_key} vs {b_key} (mean)")
            else:
                self.assertGreater(mean_diff, max(2.0, 5.0 * noise_floor), f"{a_key} vs {b_key}")


if __name__ == "__main__":
    unittest.main()
