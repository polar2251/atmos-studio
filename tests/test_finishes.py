"""Finish registry: schema-safe baking, element pairing, GL packing, Finish Gallery, and Cycles renders."""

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
from atmos_studio.core.schema import SCHEMA_VERSION, upgrade_legacy_dict, validate_style_dict
from atmos_studio.elements import (
    ATOM_MATERIAL_PRESETS,
    bake_material_finish_names,
    resolve_atom_material_kwargs,
)
from atmos_studio.finishes import (
    DEFAULT_FINISH,
    FINISH_KEYS,
    FINISHES,
    MATERIAL_KEYS,
    SCHEMA_FINISH_PRESETS,
    apply_finish_to_material_dict,
    finish_params,
    identify_finish_from_material,
    normalize_finish_key,
    render_finish_preview,
)
from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]
CU_BULK = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"
BUNDLED_STYLES = ("default", "studio", "matte", "ball_and_stick")
ATMOS_KEYS = ("atmos_porcelain", "atmos_mist", "atmos_satin", "atmos_signature")
CLASSIC_KEYS = ("studio", "chalk", "flat", "metallic", "glossy")

# Values from the finish specification, in MATERIAL_KEYS order.
EXPECTED_PARAMS: dict[str, tuple[float, ...]] = {
    "studio": (0.35, 0.40, 0.0, 0.0, 0.08, 0.0, 0.03, 0.0, 0.9),
    "chalk": (0.88, 0.12, 0.0, 0.0, 0.08, 0.0, 0.03, 0.35, 0.9),
    "flat": (1.0, 0.0, 0.0, 0.0, 0.08, 0.0, 0.03, 0.0, 0.9),
    "metallic": (0.18, 0.85, 0.80, 0.0, 0.08, 0.25, 0.03, 0.20, 0.9),
    "glossy": (0.08, 0.90, 0.08, 0.0, 0.08, 0.70, 0.05, 0.10, 0.9),
    "atmos_porcelain": (0.45, 0.35, 0.0, 0.15, 0.08, 0.55, 0.04, 0.25, 0.9),
    "atmos_mist": (0.75, 0.15, 0.0, 0.0, 0.08, 0.45, 0.55, 0.10, 1.2),
    "atmos_satin": (0.32, 0.50, 0.85, 0.0, 0.08, 0.0, 0.03, 0.25, 0.9),
}
EXPECTED_PARAMS["atmos_signature"] = EXPECTED_PARAMS["atmos_porcelain"]

METALS = ("Pt", "Cu", "Mn")
NONMETALS = ("O", "C", "N", "H")


def _bundled_style(name: str) -> dict:
    return upgrade_legacy_dict(json.loads(resolve_style_path(name).read_text(encoding="utf-8")), kind="style")


def _params_tuple(params: dict) -> tuple[float, ...]:
    return tuple(float(params[k]) for k in MATERIAL_KEYS)


def _process_until(app, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


class TestFinishRegistry(unittest.TestCase):
    def test_registry_order_groups_and_values(self) -> None:
        self.assertEqual(FINISH_KEYS, CLASSIC_KEYS + ATMOS_KEYS)
        self.assertEqual(DEFAULT_FINISH, "studio")
        self.assertEqual(SCHEMA_FINISH_PRESETS, frozenset(CLASSIC_KEYS))
        for key, spec in FINISHES.items():
            self.assertEqual(tuple(spec.params), MATERIAL_KEYS, key)
            np.testing.assert_allclose(_params_tuple(spec.params), EXPECTED_PARAMS[key], atol=1e-12, err_msg=key)
            self.assertEqual(spec.group, "atmos" if key in ATMOS_KEYS else "classic")
        self.assertEqual([FINISHES[k].label for k in CLASSIC_KEYS], ["Studio", "Chalk", "Flat", "Metallic", "Glossy"])
        self.assertEqual([FINISHES[k].title for k in ATMOS_KEYS], ["ATMOS Porcelain", "ATMOS Mist", "ATMOS Satin", "ATMOS Signature"])
        self.assertIn("ATMOS Porcelain (Atmospheric Porcelain)", FINISHES["atmos_porcelain"].tooltip)
        sig = FINISHES["atmos_signature"]
        self.assertTrue(sig.is_pairing)
        self.assertEqual((sig.metal, sig.nonmetal), ("atmos_satin", "atmos_porcelain"))
        self.assertEqual(FINISHES["studio"].params["metallic"], 0.0)

    def test_registry_parity_across_elements_config_and_gl(self) -> None:
        self.assertEqual(set(ATOM_MATERIAL_PRESETS), set(FINISH_KEYS))
        self.assertEqual(set(MATERIAL_FINISH_PRESETS), set(FINISH_KEYS))
        self.assertIn("chalk", MATERIAL_FINISH_PRESETS)
        self.assertEqual(MATERIAL_FINISH_PRESETS["studio"], {})
        for key in FINISH_KEYS:
            self.assertEqual(ATOM_MATERIAL_PRESETS[key], dict(FINISHES[key].params))
            if key != "studio":
                self.assertEqual(MATERIAL_FINISH_PRESETS[key], dict(FINISHES[key].params))

    def test_normalize_finish_key_aliases(self) -> None:
        for text in ("atmos_porcelain", "Porcelain", "ATMOS Porcelain", "atmos porcelain", "Atmospheric Porcelain",
                     "ATMOS Porcelain (Atmospheric Porcelain)", "  porcelain  ", "ATMOS-Porcelain"):
            self.assertEqual(normalize_finish_key(text), "atmos_porcelain", text)
        self.assertEqual(normalize_finish_key("Glossy"), "glossy")
        self.assertEqual(normalize_finish_key("STUDIO"), "studio")
        self.assertEqual(normalize_finish_key("Atmos_Signature"), "atmos_signature")
        for bad in ("", None, "velvet", "atmos"):
            self.assertEqual(normalize_finish_key(bad), "")
        with self.assertRaises(KeyError):
            finish_params("velvet")
        with self.assertRaises(KeyError):
            apply_finish_to_material_dict({}, "velvet")

    def test_finish_params_pairing_by_element_class(self) -> None:
        satin = dict(FINISHES["atmos_satin"].params)
        porcelain = dict(FINISHES["atmos_porcelain"].params)
        self.assertEqual(finish_params("atmos_signature", is_metal=True), satin)
        self.assertEqual(finish_params("atmos_signature", is_metal=False), porcelain)
        self.assertEqual(finish_params("atmos_signature"), porcelain)
        self.assertEqual(finish_params("Glossy", is_metal=True), dict(FINISHES["glossy"].params))


class TestSchemaSafeBaking(unittest.TestCase):
    def test_every_finish_validates_on_every_bundled_style(self) -> None:
        for style_name, key in itertools.product(BUNDLED_STYLES, FINISH_KEYS):
            with self.subTest(style=style_name, finish=key):
                style = _bundled_style(style_name)
                original = copy.deepcopy(style.get("material"))
                style["material"] = apply_finish_to_material_dict(style.get("material"), key)
                validated = validate_style_dict(style)
                if key == "studio":
                    expected = copy.deepcopy(original) if isinstance(original, dict) else {}
                    expected.pop("preset", None)
                    expected.pop("finish", None)
                    self.assertEqual(validated["material"], expected)
                else:
                    np.testing.assert_allclose(_params_tuple(validated["material"]), EXPECTED_PARAMS[key])

    def test_non_enum_names_are_dropped_and_profiles_baked(self) -> None:
        mat = {
            "roughness": 0.2,
            "preset": "glossy",
            "metal": {"roughness": 0.1, "finish": "atmos_satin"},
            "nonmetal": {"roughness": 0.6, "preset": "chalk"},
        }
        out = apply_finish_to_material_dict(mat, "atmos_mist")
        self.assertNotIn("preset", out)
        self.assertNotIn("finish", out["metal"])
        self.assertNotIn("preset", out["nonmetal"])  # baked scalars replace the old profile wholesale
        np.testing.assert_allclose(_params_tuple(out["metal"]), EXPECTED_PARAMS["atmos_mist"])
        np.testing.assert_allclose(_params_tuple(out["nonmetal"]), EXPECTED_PARAMS["atmos_mist"])
        # Studio keeps profiles but still drops non-enum names
        kept = apply_finish_to_material_dict(mat, "studio")
        self.assertNotIn("finish", kept["metal"])
        self.assertEqual(kept["nonmetal"]["preset"], "chalk")
        self.assertEqual(mat["metal"]["finish"], "atmos_satin")  # input untouched
        validate_style_dict(upgrade_legacy_dict({"material": out}, kind="style"))

        sig = apply_finish_to_material_dict({}, "atmos_signature")
        np.testing.assert_allclose(_params_tuple(sig["metal"]), EXPECTED_PARAMS["atmos_satin"])
        np.testing.assert_allclose(_params_tuple(sig["nonmetal"]), EXPECTED_PARAMS["atmos_porcelain"])

    def test_identify_round_trip_through_json(self) -> None:
        for style_name, key in itertools.product(BUNDLED_STYLES, FINISH_KEYS):
            if key == "studio":
                continue
            with self.subTest(style=style_name, finish=key):
                style = _bundled_style(style_name)
                style["material"] = apply_finish_to_material_dict(style.get("material"), key)
                reloaded = json.loads(json.dumps(validate_style_dict(style)))
                self.assertEqual(identify_finish_from_material(reloaded["material"]), key)
        self.assertEqual(identify_finish_from_material(dict(FINISHES["studio"].params)), "studio")
        self.assertIsNone(identify_finish_from_material({"roughness": 0.5}))
        self.assertIsNone(identify_finish_from_material(None))
        # Porcelain base with a mismatched metal profile is not Signature
        near = apply_finish_to_material_dict({}, "atmos_signature")
        near["metal"]["roughness"] += 0.01
        self.assertNotEqual(identify_finish_from_material(near), "atmos_signature")

    def test_signature_resolves_satin_on_metals_and_porcelain_elsewhere(self) -> None:
        satin = EXPECTED_PARAMS["atmos_satin"]
        porcelain = EXPECTED_PARAMS["atmos_porcelain"]
        baked = {"material": apply_finish_to_material_dict({}, "atmos_signature")}
        named_global = {"material": {"by_element": {el: "atmos_signature" for el in METALS + NONMETALS}}}
        for style in (baked, named_global):
            for el in METALS:
                np.testing.assert_allclose(_params_tuple(resolve_atom_material_kwargs(el, style)), satin, err_msg=el)
            for el in NONMETALS:
                np.testing.assert_allclose(_params_tuple(resolve_atom_material_kwargs(el, style)), porcelain, err_msg=el)
        # Per-atom override beats the style; titles work as override names
        np.testing.assert_allclose(
            _params_tuple(resolve_atom_material_kwargs("O", baked, atom_override="ATMOS Mist")), EXPECTED_PARAMS["atmos_mist"]
        )
        np.testing.assert_allclose(
            _params_tuple(resolve_atom_material_kwargs("Cu", {}, atom_override="atmos_signature")), satin
        )

    def test_bake_material_finish_names_keeps_enum_and_bakes_atmos(self) -> None:
        mat = {"by_element": {"Cu": "atmos_signature", "O": "ATMOS Mist", "C": "Chalk"}, "by_site": {"O4": "atmos_signature"}}
        bake_material_finish_names(mat)
        np.testing.assert_allclose(_params_tuple(mat["by_element"]["Cu"]), EXPECTED_PARAMS["atmos_satin"])
        np.testing.assert_allclose(_params_tuple(mat["by_element"]["O"]), EXPECTED_PARAMS["atmos_mist"])
        self.assertEqual(mat["by_element"]["C"], "chalk")
        np.testing.assert_allclose(_params_tuple(mat["by_site"]["O4"]), EXPECTED_PARAMS["atmos_porcelain"])
        validate_style_dict(upgrade_legacy_dict({"material": mat}, kind="style"))

    def test_patch_element_finish_stays_schema_valid(self) -> None:
        res = apply_patch_expressions(
            "atom[Pt].finish=atmos_satin; atom[O].finish=Glossy",
            style={"schema_version": SCHEMA_VERSION, "name": "slab"},
            symbols=["Pt", "Pt", "C", "O"],
        )
        st = validate_style_dict(res["style"])
        np.testing.assert_allclose(_params_tuple(st["material"]["by_element"]["Pt"]), EXPECTED_PARAMS["atmos_satin"])
        self.assertEqual(st["material"]["by_element"]["O"], "glossy")

    def test_cli_texture_accepts_every_finish_name(self) -> None:
        parser = build_parser()
        for text, key in (("ATMOS Satin", "atmos_satin"), ("atmos_signature", "atmos_signature"), ("Porcelain", "atmos_porcelain"), ("glossy", "glossy")):
            self.assertEqual(parser.parse_args(["render", "x.xyz", "--texture", text]).texture, key)
        with self.assertRaises(SystemExit):
            parser.parse_args(["render", "x.xyz", "--texture", "velvet"])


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
        self.assertAlmostEqual(out["cu_metallic"], 0.85)
        self.assertEqual(out["n_presets"], len(FINISH_KEYS))

    def test_addon_bundle_and_standalone_data_include_finishes(self) -> None:
        from atmos_studio import cli

        entries = cli._standalone_add_data_entries(cli.package_dir(), cli.package_root())
        self.assertTrue(any("finishes.py" in e for e in entries))
        with tempfile.TemporaryDirectory() as tmp:
            cli._stage_addon_bundle(Path(tmp) / "addon")
            self.assertTrue((Path(tmp) / "addon" / "finishes.py").is_file())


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

    def test_signature_preview_is_split_and_light_follows_key(self) -> None:
        sig = render_finish_preview("atmos_signature", 64).astype(float)
        satin = render_finish_preview("atmos_satin", 64, base_rgb=(0.74, 0.66, 0.55)).astype(float)
        porcelain = render_finish_preview("atmos_porcelain", 64, base_rgb=(0.82, 0.86, 0.90)).astype(float)
        np.testing.assert_allclose(sig[20:44, 8:28, :3], satin[20:44, 8:28, :3], atol=1.0)
        np.testing.assert_allclose(sig[20:44, 36:56, :3], porcelain[20:44, 36:56, :3], atol=1.0)

        left = render_finish_preview("atmos_porcelain", 64, light_dir=(-0.8, 0.2, 0.55)).astype(float)
        lum = left[..., :3].mean(axis=-1)
        self.assertGreater(lum[24:40, 8:24].mean(), lum[24:40, 40:56].mean() + 10.0)

    def test_coat_haze_only_on_coated_finishes(self) -> None:
        from atmos_studio.finishes import shade_finish_numpy

        # Grazing normal facing away from the key: rim light comes only from the coat Fresnel haze.
        n = np.asarray([[-0.995, 0.0, 0.0999]])
        base = np.asarray([[0.4, 0.45, 0.5]])

        def rim(key: str, **over: float) -> float:
            p = {**FINISHES[key].params, **over}
            rgb = shade_finish_numpy(
                n, base, metallic=p["metallic"], roughness=p["roughness"], coat_weight=p["coat_weight"],
                coat_roughness=p["coat_roughness"], subsurface_weight=p["subsurface_weight"],
                ao_factor=p["ao_factor"], light_dir=(0.6, 0.3, 0.74),
            )
            return float(rgb.mean())

        self.assertGreater(rim("atmos_mist"), rim("atmos_mist", coat_weight=0.0) + 0.03)
        self.assertGreater(rim("atmos_mist"), rim("chalk") + 0.05)
        self.assertAlmostEqual(rim("flat"), rim("flat", coat_weight=0.0))  # Flat carries no coat


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestGLFinishPacking(unittest.TestCase):
    def test_shader_declares_finish_attribute_and_lobes(self) -> None:
        from atmos_studio.qt_gui import gl_viewport as glv

        self.assertEqual(glv.SPHERE_INSTANCE_FLOATS, 16)
        self.assertIn("layout(location = 4) in vec4 iFinish;", glv._SPHERE_VERT)
        self.assertEqual(glv._SPHERE_VERT.count("vFinish = iFinish;"), 3)
        for token in ("in vec4 vFinish;", "coatSpec", "fCoat", "wrapK", "contactAo", "coatHaze", "(1.0 - coatW * fCoat)"):
            self.assertIn(token, glv._SPHERE_FRAG)

    def test_signature_packs_per_element_finish_columns(self) -> None:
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
        self.assertEqual(arr.shape, (4, 16))
        self.assertEqual(arr.dtype, np.float32)
        cols = [8, 9, 12, 13, 14, 15]  # metallic, roughness, coat_w, coat_r, sss_w, ao
        keys = ("metallic", "roughness", "coat_weight", "coat_roughness", "subsurface_weight", "ao_factor")
        for row, fin in ((0, "atmos_satin"), (1, "atmos_satin"), (2, "atmos_porcelain"), (3, "atmos_porcelain")):
            np.testing.assert_allclose(arr[row, cols], [FINISHES[fin].params[k] for k in keys], atol=1e-6, err_msg=str(row))

        # Without per-atom arrays the viewport finish fills the columns
        vp.atom_metallics = None
        vp.atom_roughnesses = None
        vp.atom_finish_params = None
        arr_fb = pack_sphere_instances(vp, "ATMOS Mist")
        np.testing.assert_allclose(arr_fb[:, cols], np.tile([FINISHES["atmos_mist"].params[k] for k in keys], (4, 1)), atol=1e-6)
        arr_studio = pack_sphere_instances(vp, "studio")
        np.testing.assert_allclose(arr_studio[:, 8], 0.0)


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestFinishGalleryWidget(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_backward_compatible_api_and_layout(self) -> None:
        from PySide6.QtCore import QPointF

        from atmos_studio.qt_gui.widgets import FinishSpherePicker

        picker = FinishSpherePicker()
        try:
            self.assertEqual(picker.count(), 9)
            self.assertEqual([picker.itemText(i) for i in range(5)], ["Studio", "Chalk", "Flat", "Metallic", "Glossy"])
            self.assertEqual([picker.itemText(i) for i in range(5, 9)], [FINISHES[k].title for k in ATMOS_KEYS])
            self.assertEqual(picker.itemText(99), "")
            self.assertEqual(picker.currentIndex(), 0)
            self.assertEqual(picker.currentText(), "Studio")
            for text in ("Porcelain", "atmos_porcelain", "ATMOS Porcelain"):
                self.assertEqual(picker.findText(text), 5, text)
            self.assertEqual(picker.findText("glossy"), 4)
            self.assertEqual(picker.findText("velvet"), -1)

            seen: list[str] = []
            picker.currentTextChanged.connect(seen.append)
            picker.setCurrentText("Signature")
            self.assertEqual(picker.currentText(), "ATMOS Signature")
            self.assertEqual(picker.currentKey(), "atmos_signature")
            picker.setCurrentText("velvet")
            picker.setCurrentIndex(8)
            picker.setCurrentIndex(0)
            self.assertEqual(seen, ["ATMOS Signature", "Studio"])

            # Fits a 340 px inspector; ATMOS row sits above the Classic row
            picker.set_ui_scale(1.0)
            self.assertLessEqual(picker.minimumSizeHint().width(), 340)
            picker.resize(340, picker.height())
            cells = {idx: rect for idx, rect, _c, _r in picker._cells()}
            self.assertEqual(sorted(cells), list(range(9)))
            atmos_top = max(cells[i].bottom() for i in range(5, 9))
            classic_top = min(cells[i].top() for i in range(5))
            self.assertLessEqual(atmos_top, classic_top + 1e-6)
            self.assertTrue(all(cells[i].right() <= 340.0 + 1e-6 for i in cells))
            self.assertEqual(picker._hit_index(cells[6].center()), 6)
            self.assertEqual(picker._hit_index(QPointF(-5.0, -5.0)), -1)

            h1 = picker.height()
            picker.set_ui_scale(1.3)
            self.assertGreater(picker.height(), h1)
            picker.set_light_direction(200.0, 20.0)
            img = picker.grab().toImage()
            self.assertFalse(img.isNull())
        finally:
            picker.deleteLater()
            self.app.processEvents()


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestFinishGuiRoundTrip(unittest.TestCase):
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

    def test_signature_in_gui_cli_style_undo_and_project_round_trip(self) -> None:
        from atmos_studio.core.project import load_project

        with tempfile.TemporaryDirectory(prefix="atmos_finish_proj_") as tmp:
            td = Path(tmp)
            src = td / "cu.cif"
            shutil.copy(CU_BULK, src)
            win = self._window()
            try:
                win.open_path(str(src))
                self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
                self.assertEqual(win.combo_texture.currentText(), "Studio")
                win._history.clear()
                win._record_history_snapshot()

                win.combo_texture.setCurrentText("Signature")
                self.app.processEvents()
                self.assertEqual(win.combo_texture.currentText(), "ATMOS Signature")
                fp = np.asarray(win._vp_scene.atom_finish_params)
                self.assertEqual(fp.shape, (len(win._structure_cache["symbols"]), 4))
                np.testing.assert_allclose(win._vp_scene.atom_metallics, 0.85)  # Cu -> Satin
                np.testing.assert_allclose(fp[:, 3], FINISHES["atmos_satin"].params["ao_factor"], atol=1e-6)

                eff = win._effective_cfg_for_cli(win._collect_config())
                style_out = validate_style_dict(json.loads(Path(eff.style).read_text(encoding="utf-8")))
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

                # Reverting a reopened baked project back to Studio must update resolved style & GL
                win2.combo_texture.setCurrentText("Studio")
                self.app.processEvents()
                reverted = win2._resolve_style_dict()
                self.assertEqual(identify_finish_from_material(reverted["material"]), "studio")
                np.testing.assert_allclose(win2._vp_scene.atom_metallics, 0.0)
                eff2 = win2._effective_cfg_for_cli(win2._collect_config())
                st2 = validate_style_dict(json.loads(Path(eff2.style).read_text(encoding="utf-8")))
                self.assertEqual(identify_finish_from_material(st2["material"]), "studio")

                # Switching combo_style to matte while an ATMOS finish is selected adopts matte's material
                win2.combo_texture.setCurrentText("ATMOS Signature")
                self.app.processEvents()
                self.assertEqual(win2.combo_texture.currentText(), "ATMOS Signature")
                matte_idx = win2.combo_style.findText("matte")
                if matte_idx >= 0:
                    win2.combo_style.setCurrentIndex(matte_idx)
                    self.app.processEvents()
                    self.assertEqual(win2.combo_texture.currentText(), "Studio")
            finally:
                win2.close()
                self.app.processEvents()

    def test_cli_atom_material_baking_profile_baking_site_metals_and_edge_guards(self) -> None:
        from atmos_studio.core.patch import apply_patch_expressions
        from atmos_studio.core.schema import validate_style_dict
        from atmos_studio.elements import bake_material_finish_names
        from atmos_studio.finishes import render_finish_preview, shade_finish_numpy

        # 1. bake_material_finish_names bakes metal/nonmetal profiles and metal by_site
        mat: dict[str, object] = {
            "metal": {"finish": "atmos_satin"},
            "nonmetal": {"finish": "atmos_porcelain"},
            "by_element": {"Pt": "atmos_satin", "O": "atmos_porcelain"},
            "by_site": {"Pt1": "atmos_signature", "O1": "atmos_signature"},
        }
        bake_material_finish_names(mat, site_elements={"Pt1": "Pt", "O1": "O"})
        validate_style_dict({"schema_version": "1.0", "material": mat})
        self.assertAlmostEqual(mat["metal"]["metallic"], 0.85)  # type: ignore[index]
        self.assertAlmostEqual(mat["nonmetal"]["coat_weight"], 0.55)  # type: ignore[index]
        self.assertAlmostEqual(mat["by_site"]["Pt1"]["metallic"], 0.85)  # type: ignore[index]
        self.assertAlmostEqual(mat["by_site"]["O1"]["coat_weight"], 0.55)  # type: ignore[index]

        # 2. Patch engine passes site_elements so metal sites bake as Satin for atmos_signature
        res_patch = apply_patch_expressions(
            "atom[0].finish=atmos_signature",
            style={"schema_version": "1.0"},
            symbols=["Pt", "O"],
            site_labels=["Pt_top", "O_ads"],
        )
        st_patch = validate_style_dict(res_patch["style"])
        self.assertAlmostEqual(st_patch["material"]["by_site"]["Pt_top"]["metallic"], 0.85)  # type: ignore[index]

        # 2b. CLI --atom-material with ATMOS finishes bakes & validates cleanly under style.v1
        from unittest import mock
        from atmos_studio.cli import build_parser, cmd_render

        captured_style: dict[str, object] = {}

        def _fake_blender_run(cmd, **_kwargs):
            if "--style" in cmd:
                st_path = Path(cmd[cmd.index("--style") + 1])
                captured_style.update(json.loads(st_path.read_text(encoding="utf-8")))
            return mock.Mock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory(prefix="atmos_cli_am_") as td:
            out_png = Path(td) / "out.png"
            out_png.write_bytes(b"")
            args = build_parser().parse_args(
                [
                    "render",
                    str(CU_BULK),
                    "-o",
                    str(out_png),
                    "--atom-material",
                    "Cu=atmos_satin",
                    "0=Porcelain",
                    "--blender",
                    str(out_png),
                ]
            )
            with mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_blender_run):
                rc = cmd_render(args)
            self.assertEqual(rc, 0)
        validate_style_dict(captured_style)
        self.assertAlmostEqual(captured_style["material"]["by_element"]["Cu"]["metallic"], 0.85)  # type: ignore[index]

        # 3. Even-diameter split-sphere preview keeps a visible center seam (n=64)
        sig64 = render_finish_preview("atmos_signature", 64).astype(np.float64)
        mid_luma = sig64[32, 31:33, :3].mean()
        adj_luma = 0.5 * (sig64[32, 28, :3].mean() + sig64[32, 35, :3].mean())
        self.assertLess(mid_luma, adj_luma * 0.85)

        # 4. NaN scalar never matches; back-lit (0, 0, -1) never raises ZeroDivisionError
        bad_mat = dict(FINISHES["atmos_porcelain"].params)
        bad_mat["roughness"] = float("nan")
        self.assertIsNone(identify_finish_from_material(bad_mat))
        rgb = shade_finish_numpy(
            np.asarray([[[0.0, 0.0, 1.0]]]),
            np.asarray([[[0.5, 0.5, 0.5]]]),
            metallic=0.0,
            roughness=0.5,
            coat_weight=0.0,
            coat_roughness=0.04,
            subsurface_weight=0.0,
            ao_factor=0.0,
            light_dir=(0.0, 0.0, -1.0),
        )
        self.assertTrue(np.all(np.isfinite(rgb)))


class TestCyclesFinishRender(unittest.TestCase):
    def test_atmos_finishes_render_distinctly_in_cycles(self) -> None:
        from PIL import Image

        from atmos_studio.cli import find_blender_executable

        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            self.skipTest("Blender executable not found")

        # Cu(100) 2x2 patch with an atop CO molecule
        a = 2.55
        st = {
            "symbols": ["Cu", "Cu", "Cu", "Cu", "C", "O"],
            "positions": [[0.0, 0.0, 0.0], [a, 0.0, 0.0], [0.0, a, 0.0], [a, a, 0.0], [0.0, 0.0, 1.85], [0.0, 0.0, 3.0]],
            "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        styles = {
            key: {"bonds": {"enabled": False}, "cell": {"enabled": False}, "material": apply_finish_to_material_dict({}, key)}
            for key in ATMOS_KEYS
        }
        # Same finish rendered twice gives the sampling-noise floor for the pairwise comparison.
        styles["repeat"] = copy.deepcopy(styles["atmos_porcelain"])
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            (tmp_p / "st.json").write_text(json.dumps(st), encoding="utf-8")
            (tmp_p / "styles.json").write_text(json.dumps(styles), encoding="utf-8")
            drv = tmp_p / "finish_driver.py"
            # Load scene_builder by path (script mode) exactly like the Blender add-on bundle does.
            drv.write_text(
                "import bpy, importlib.util, json, sys\n"
                "argv = sys.argv[sys.argv.index('--') + 1:]\n"
                "sb_path, tmp = argv[0], argv[1]\n"
                "spec = importlib.util.spec_from_file_location('_atmos_scene_builder_probe', sb_path)\n"
                "sb = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(sb)\n"
                "st = json.load(open(tmp + '/st.json', encoding='utf-8'))\n"
                "styles = json.load(open(tmp + '/styles.json', encoding='utf-8'))\n"
                "out = {'package_loaded': 'atmos_studio' in sys.modules}\n"
                "for key, style in styles.items():\n"
                "    sb.build_scene(st, style, view='side-oblique', resolution=(160, 160), reset_factory=True)\n"
                "    sc = bpy.context.scene\n"
                "    sc.cycles.device = 'CPU'\n"
                "    sc.cycles.samples = 8\n"
                "    sc.cycles.seed = 7\n"
                "    sc.cycles.use_animated_seed = False\n"
                "    sc.cycles.use_adaptive_sampling = False\n"
                "    sc.cycles.use_denoising = False\n"
                "    sc.render.filepath = tmp + '/' + key + '.png'\n"
                "    bpy.ops.render.render(write_still=True)\n"
                "    mats = []\n"
                "    for m in bpy.data.materials:\n"
                "        if not m.use_nodes:\n"
                "            continue\n"
                "        for nd in m.node_tree.nodes:\n"
                "            if nd.bl_idname == 'ShaderNodeBsdfPrincipled':\n"
                "                mats.append([m.name, nd.inputs['Metallic'].default_value, nd.inputs['Roughness'].default_value,\n"
                "                             nd.inputs['Coat Weight'].default_value])\n"
                "    out[key] = mats\n"
                "json.dump(out, open(tmp + '/out.json', 'w', encoding='utf-8'))\n"
                "print('FINISH_RENDER_OK')\n",
                encoding="utf-8",
            )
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

        self.assertFalse(out["package_loaded"])
        # Signature: Cu gets Satin (metallic 0.85), C/O get Porcelain (coat 0.55)
        sig_mats = out["atmos_signature"]
        self.assertTrue(any(abs(m[1] - 0.85) < 1e-3 and abs(m[2] - 0.32) < 1e-3 for m in sig_mats), sig_mats)
        self.assertTrue(any(abs(m[1]) < 1e-3 and abs(m[3] - 0.55) < 1e-3 for m in sig_mats), sig_mats)
        self.assertTrue(all(abs(m[1] - 0.85) > 1e-3 for m in out["atmos_porcelain"] if abs(m[3] - 0.55) < 1e-3))

        def blurred(img: np.ndarray) -> np.ndarray:
            # 8x8 box means suppress per-pixel sampling noise while keeping highlight / shading structure.
            rgb = img[..., :3]
            return rgb.reshape(20, 8, 20, 8, 3).mean(axis=(1, 3))

        for key, img in imgs.items():
            self.assertEqual(img.shape[:2], (160, 160), key)
        noise_diff = np.abs(blurred(imgs["atmos_porcelain"]) - blurred(imgs["repeat"]))
        noise_floor = float(noise_diff.mean())
        max_noise_floor = float(noise_diff.max())
        self.assertLess(noise_floor, 0.5)  # fixed seed: identical finish -> (near) identical image
        for a_key, b_key in itertools.combinations(ATMOS_KEYS, 2):
            block_diff = np.abs(blurred(imgs[a_key]) - blurred(imgs[b_key]))
            mean_diff = float(block_diff.mean())
            max_diff = float(block_diff.max())
            if "atmos_signature" in (a_key, b_key):
                # Signature deliberately shares its metal finish with Satin and nonmetal finish with Porcelain;
                # verify the differing sub-population blocks separate cleanly above the noise floor.
                self.assertGreater(max_diff, max(5.0, 5.0 * max_noise_floor), f"{a_key} vs {b_key} (max)")
                self.assertGreater(mean_diff, max(0.4, 5.0 * noise_floor), f"{a_key} vs {b_key} (mean)")
            else:
                self.assertGreater(mean_diff, max(2.0, 5.0 * noise_floor), f"{a_key} vs {b_key}")
        # Highlights differ between coated Porcelain and uncoated metallic Satin (no brightness order assumed).
        p99 = {k: float(np.percentile(imgs[k][..., :3].mean(axis=-1), 99.0)) for k in ATMOS_KEYS}
        self.assertNotAlmostEqual(p99["atmos_porcelain"], p99["atmos_satin"], delta=1.0)


if __name__ == "__main__":
    unittest.main()
