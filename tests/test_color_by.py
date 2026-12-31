"""Tests for continuous Color-by-Property: engine, color cascade, Cycles GN attributes, and GUI wiring."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

import numpy as np

from atmos_studio.core.color_by import (
    NA_COLOR,
    available_color_by_columns,
    color_by_values,
    colormap_hex_array,
    compute_property_colors,
    global_color_by_range,
    resolve_color_by_column,
)
from atmos_studio.core.vectors import _COLORMAP_STOPS
from atmos_studio.elements import resolve_atom_color_source

REPO_ROOT = Path(__file__).resolve().parents[1]


def _stop_hex(cmap: str, k: int) -> str:
    r, g, b = _COLORMAP_STOPS[cmap][k]
    return f"#{int(r):02X}{int(g):02X}{int(b):02X}"


def _chain(n: int = 3, z: list[float] | None = None) -> dict:
    zs = z if z is not None else [float(i) for i in range(n)]
    return {
        "symbols": ["Cu"] * len(zs),
        "positions": [[0.0, 0.0, zv] for zv in zs],
        "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        "pbc": [False, False, False],
        "has_cell": False,
    }


def _srgb_to_linear(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out[0], out[1], out[2]


class TestColorByEngine(unittest.TestCase):
    def test_z_column_maps_endpoints_to_colormap_stops(self) -> None:
        res = compute_property_colors(_chain(4), "z", "viridis")
        self.assertEqual((res.lo, res.hi), (0.0, 3.0))
        self.assertEqual(res.colors[0], _stop_hex("viridis", 0))
        self.assertEqual(res.colors[3], _stop_hex("viridis", 4))
        self.assertEqual(res.column.title, "Z (Å)")
        self.assertEqual(res.meta()["column"], "z")
        # Default sequential map is cividis
        self.assertEqual(compute_property_colors(_chain(4), "z").cmap, "cividis")

    def test_cn_is_pbc_aware(self) -> None:
        chain = {
            "symbols": ["C", "C", "C"],
            "positions": [[0.0, 5.0, 5.0], [1.5, 5.0, 5.0], [3.0, 5.0, 5.0]],
            "cell": [[4.5, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        self.assertEqual(color_by_values(chain, "cn").tolist(), [2.0, 2.0, 2.0])
        open_chain = {**chain, "has_cell": False, "pbc": [False, False, False]}
        self.assertEqual(color_by_values(open_chain, "cn").tolist(), [1.0, 2.0, 1.0])
        res = compute_property_colors(open_chain, "cn")
        self.assertEqual((res.lo, res.hi), (1.0, 2.0))
        self.assertEqual(res.column.title, "CN")

    def test_cn_excludes_ghost_overlay_atoms(self) -> None:
        st = {
            "symbols": ["C", "C", "C", "C"],
            "positions": [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
            "has_cell": False,
            "ghost_start_index": 3,
        }
        vals = color_by_values(st, "cn")
        self.assertEqual(vals[:3].tolist(), [1.0, 2.0, 1.0])
        self.assertTrue(math.isnan(vals[3]))
        res = compute_property_colors(st, "cn")
        self.assertIsNone(res.colors[3])

    def test_fnorm_magnitude_and_unit(self) -> None:
        st = {**_chain(2), "forces": [[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]]}
        self.assertIn("fnorm", [c.key for c in available_color_by_columns(st)])
        np.testing.assert_allclose(color_by_values(st, "fnorm"), [5.0, 0.0])
        res = compute_property_colors(st, "fnorm", "plasma")
        self.assertEqual((res.lo, res.hi), (0.0, 5.0))
        self.assertEqual(res.column.title, "|F| (eV/Å)")
        self.assertEqual(res.colors[0], _stop_hex("plasma", 4))

    def test_magmom_is_zero_centered_diverging(self) -> None:
        st = {**_chain(3), "scalars": {"magmom": [-2.0, 1.0, 0.0]}}
        res = compute_property_colors(st, "magmom")
        self.assertTrue(res.column.signed)
        self.assertEqual(res.cmap, "teal_burgundy")
        self.assertEqual((res.lo, res.hi), (-2.0, 2.0))
        self.assertEqual(res.colors[0], _stop_hex("teal_burgundy", 0))
        self.assertEqual(res.colors[2], _stop_hex("teal_burgundy", 2))  # 0 -> center of the diverging map
        # Custom bounds win over the symmetric default
        res_c = compute_property_colors(st, "magmom", vmin=-1.0, vmax=3.0)
        self.assertEqual((res_c.lo, res_c.hi), (-1.0, 3.0))
        # Collinear ``magmoms`` vectors use the signed z-component
        st_v = {**_chain(2), "magmoms": [1.5, -0.5]}
        np.testing.assert_allclose(color_by_values(st_v, "magmom"), [1.5, -0.5])
        self.assertEqual(compute_property_colors(st_v, "magmom").lo, -1.5)

    def test_custom_scalar_with_missing_values_uses_na_gray(self) -> None:
        st = {**_chain(4), "scalars": {"bader": [0.1, None, float("nan"), 0.3], "label": ["a", "b", "c", "d"]}}
        keys = [c.key for c in available_color_by_columns(st)]
        self.assertIn("bader", keys)
        self.assertNotIn("label", keys)  # non-numeric column is not offered
        res = compute_property_colors(st, "bader", "cividis")
        self.assertFalse(res.column.signed)
        self.assertAlmostEqual(res.lo, 0.1)
        self.assertAlmostEqual(res.hi, 0.3)
        self.assertEqual(res.colors[1], NA_COLOR)
        self.assertEqual(res.colors[2], NA_COLOR)
        self.assertEqual(res.colors[0], _stop_hex("cividis", 0))
        with self.assertRaises(ValueError):
            resolve_color_by_column(st, "does_not_exist")

    def test_scope_selected_and_unselected_fall_through(self) -> None:
        st = _chain(3)
        sel = compute_property_colors(st, "z", "viridis", scope="selected", selected={1, 2})
        self.assertIsNone(sel.colors[0])
        self.assertEqual((sel.lo, sel.hi), (1.0, 2.0))  # range follows in-scope atoms
        self.assertEqual(sel.colors[1], _stop_hex("viridis", 0))
        unsel = compute_property_colors(st, "z", "viridis", scope="unselected", selected={1, 2})
        self.assertEqual([c is None for c in unsel.colors], [False, True, True])
        with self.assertRaises(ValueError):
            compute_property_colors(st, "z", scope="bogus")

    def test_trajectory_global_range(self) -> None:
        f0 = _chain(2, z=[0.0, 1.0])
        f1 = _chain(2, z=[0.0, 5.0])
        rng = global_color_by_range([f0, f1], "z")
        self.assertEqual(rng, (0.0, 5.0))
        res = compute_property_colors(f0, "z", "viridis", value_range=rng)
        self.assertEqual((res.lo, res.hi), (0.0, 5.0))
        self.assertEqual(res.colors[1], colormap_hex_array("viridis", np.asarray([0.2]))[0])
        self.assertNotEqual(res.colors[1], _stop_hex("viridis", 4))
        # Signed columns get a symmetric global range
        m0 = {**_chain(2), "scalars": {"magmom": [0.5, -1.0]}}
        m1 = {**_chain(2), "scalars": {"magmom": [3.0, 0.0]}}
        self.assertEqual(global_color_by_range([m0, m1], "magmom"), (-3.0, 3.0))


class TestColorCascade(unittest.TestCase):
    def test_explicit_over_color_by_over_file_colors(self) -> None:
        file_cols = ["#111111", "#222222", "#333333"]
        cb = compute_property_colors(_chain(3), "z", "viridis", scope="selected", selected={0, 1}).colors

        def src(i: int) -> str | None:
            return resolve_atom_color_source(
                i,
                "",
                atom_colors={"0": "#ABCDEF"},
                colors=file_cols,
                site_colors={},
                analysis_colors=False,
                n_atoms=3,
                color_by_colors=cb,
            )

        self.assertEqual(src(0), "#ABCDEF")  # explicit per-atom color wins
        self.assertEqual(src(1), cb[1])  # in-scope property color
        self.assertEqual(src(2), "#333333")  # out of scope -> file color

    def test_site_colors_used_outside_scope(self) -> None:
        self.assertEqual(
            resolve_atom_color_source(
                0,
                "Fe_up",
                atom_colors=None,
                colors=None,
                site_colors={"Fe_up": "#2E7D5B"},
                analysis_colors=False,
                n_atoms=1,
                color_by_colors=[None],
            ),
            "#2E7D5B",
        )

    def test_viewport_scene_uses_color_by_and_colorbar_title(self) -> None:
        from atmos_studio.cli import resolve_style_path
        from atmos_studio.viewport3d import ViewportScene

        st = {**_chain(3), "forces": [[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]]}
        st["colors"] = ["#111111", "#222222", "#333333"]
        res = compute_property_colors(st, "fnorm", "plasma", scope="selected", selected={0, 1})
        st["color_by_colors"] = res.colors
        st["color_by"] = res.meta()
        style = json.loads(resolve_style_path("studio").read_text(encoding="utf-8"))
        vp = ViewportScene.from_neutral_dict(st, style, bonds_mode="none")
        self.assertEqual(vp.colors[0].upper(), res.colors[0])
        self.assertEqual(vp.colors[1].upper(), res.colors[1])
        self.assertEqual(vp.colors[2].upper(), "#333333")
        self.assertIsNotNone(vp.colormap_info)
        self.assertEqual(vp.colormap_info[0], "plasma")
        self.assertEqual(vp.colormap_info[3], "|F| (eV/Å)")


class TestCyclesGeometryNodesAttributes(unittest.TestCase):
    def test_500_distinct_colors_share_one_gn_host_and_material(self) -> None:
        from atmos_studio.cli import find_blender_executable

        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            blender_exe = None
        if blender_exe is None:
            self.skipTest("Blender executable not found")

        coords = [[x * 2.6, y * 2.6, z * 2.6] for x in range(10) for y in range(10) for z in range(5)]
        n = len(coords)
        # 500 distinct colors: (r, b) uniquely encodes the index
        hexes = [f"#{i // 2:02X}{(i * 7) % 256:02X}{(i % 2) * 200 + 20:02X}" for i in range(n)]
        self.assertEqual(len(set(hexes)), n)
        r_scales = [0.8 + 0.1 * (i % 5) for i in range(n)]
        st = {
            "symbols": ["Cu"] * n,
            "positions": coords,
            "cell": [[26.0, 0.0, 0.0], [0.0, 26.0, 0.0], [0.0, 0.0, 13.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
            "color_by_colors": hexes,
            "radius_scales": r_scales,
        }
        with tempfile.TemporaryDirectory() as tmp:
            st_path = Path(tmp) / "st.json"
            out_path = Path(tmp) / "out.json"
            drv = Path(tmp) / "gn_color_by_driver.py"
            st_path.write_text(json.dumps(st), encoding="utf-8")
            drv.write_text(
                "import bpy, json, sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from atmos_studio import scene_builder\n"
                f"st = json.loads(open({str(st_path)!r}, encoding='utf-8').read())\n"
                "style = {'schema_version': '1.0', 'bonds': {'enabled': False}, 'cell': {'enabled': False}}\n"
                "scene_builder.build_scene(st, style, view='iso', reset_factory=True)\n"
                "hosts = [o for o in bpy.data.objects if o.name.startswith('gn_atoms_')]\n"
                "atom_mats = [m for m in bpy.data.materials if m.name.startswith('mat_Cu')]\n"
                "out = {'hosts': len(hosts), 'materials': len(atom_mats),\n"
                "       'per_atom_objects': len([o for o in bpy.data.objects if o.name.startswith('atom_')])}\n"
                "me = hosts[0].data\n"
                "n = len(me.vertices)\n"
                "a_col = me.attributes['atom_rgba']\n"
                "a_rad = me.attributes['atom_radius']\n"
                "cols = [0.0] * (4 * n)\n"
                "a_col.data.foreach_get('color', cols)\n"
                "rads = [0.0] * n\n"
                "a_rad.data.foreach_get('value', rads)\n"
                "out.update({'n_points': n, 'rgba': cols, 'radii': rads,\n"
                "            'col_type': [a_col.data_type, a_col.domain], 'rad_type': [a_rad.data_type, a_rad.domain],\n"
                "            'co': [list(v.co) for v in me.vertices]})\n"
                "out['attr_nodes'] = [\n"
                "    [nd.attribute_type, nd.attribute_name, bool(nd.outputs['Color'].is_linked)]\n"
                "    for m in atom_mats for nd in m.node_tree.nodes if nd.bl_idname == 'ShaderNodeAttribute'\n"
                "]\n"
                f"open({str(out_path)!r}, 'w', encoding='utf-8').write(json.dumps(out))\n"
                "print('GN_COLOR_BY_OK')\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(drv)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout[-4000:] + proc.stderr[-4000:])
            self.assertIn("GN_COLOR_BY_OK", proc.stdout)
            out = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertLessEqual(out["hosts"], 5)
        self.assertLessEqual(out["materials"], 5)
        self.assertEqual(out["hosts"], 1)
        self.assertEqual(out["per_atom_objects"], 0)
        self.assertEqual(out["n_points"], n)
        self.assertEqual(out["col_type"], ["FLOAT_COLOR", "POINT"])
        self.assertEqual(out["rad_type"], ["FLOAT", "POINT"])
        self.assertIn(["INSTANCER", "atom_rgba", True], out["attr_nodes"])
        np.testing.assert_allclose(np.asarray(out["co"]), np.asarray(coords), atol=1e-4)

        rgba = np.asarray(out["rgba"], dtype=np.float64).reshape(n, 4)
        expected = np.asarray([_srgb_to_linear(h) for h in hexes], dtype=np.float64)
        np.testing.assert_allclose(rgba[:, :3], expected, atol=1e-6)
        np.testing.assert_allclose(rgba[:, 3], 1.0, atol=1e-6)
        rads = np.asarray(out["radii"], dtype=np.float64)
        self.assertTrue(np.all(rads > 0.0))
        np.testing.assert_allclose(rads / rads[0], np.asarray(r_scales) / r_scales[0], rtol=1e-5)

    def test_gn_bicolor_bonds_in_place_update_and_rendered_color_separation(self) -> None:
        from PIL import Image
        from atmos_studio.cli import find_blender_executable

        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            self.skipTest("Blender not found on this machine")

        # 306 bonded Cu atoms: left half crimson, right half cyan -> verify O(1) materials + distinct rendered RGB
        n = 306
        coords = [[float(i % 18) * 2.4, float(i // 18) * 2.4, 0.0] for i in range(n)]
        hexes = ["#CC2233" if (i % 18) < 9 else "#22AACC" for i in range(n)]
        # Make every color slightly distinct to prove neither atoms nor bicolor bonds explode materials
        hexes = [
            f"#{200 + (i % 40):02X}{30 + (i % 20):02X}{50 + (i % 20):02X}"
            if (i % 18) < 9
            else f"#{20 + (i % 20):02X}{150 + (i % 40):02X}{200 + (i % 40):02X}"
            for i in range(n)
        ]
        st = {
            "symbols": ["Cu"] * n,
            "positions": coords,
            "cell": [[48.0, 0.0, 0.0], [0.0, 48.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
            "color_by_colors": hexes,
        }
        with tempfile.TemporaryDirectory() as tmp:
            st_path = Path(tmp) / "st.json"
            out_path = Path(tmp) / "out.json"
            png_path = Path(tmp) / "render.png"
            drv = Path(tmp) / "gn_bicolor_driver.py"
            st_path.write_text(json.dumps(st), encoding="utf-8")
            drv.write_text(
                "import bpy, json, sys\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                "from atmos_studio import scene_builder\n"
                f"st = json.loads(open({str(st_path)!r}, encoding='utf-8').read())\n"
                "style = {'schema_version': '1.0', 'bonds': {'enabled': True, 'mode': 'auto', 'color_mode': 'bicolor'}, 'cell': {'enabled': False}, 'material': {'ao_factor': 0.2}}\n"
                "scene_builder.build_scene(st, style, view='c', resolution=(160, 160), reset_factory=True)\n"
                "sc = bpy.context.scene\n"
                "n_mats = len([m for m in bpy.data.materials if m.name.startswith('mat_')])\n"
                "n_pbonds = len([m for m in bpy.data.meshes if m.name.startswith('proto_bond_')])\n"
                "ok_inplace = scene_builder._update_scene_materials_in_place(sc, {'material': {'roughness': 0.65}})\n"
                "sc.cycles.device = 'CPU'\n"
                "sc.cycles.samples = 4\n"
                "sc.cycles.use_denoising = False\n"
                f"sc.render.filepath = {str(png_path)!r}\n"
                "bpy.ops.render.render(write_still=True)\n"
                f"open({str(out_path)!r}, 'w', encoding='utf-8').write(json.dumps({{'n_mats': n_mats, 'n_pbonds': n_pbonds, 'ok_inplace': bool(ok_inplace)}}))\n"
                "print('GN_BICOLOR_OK')\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(drv)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout[-4000:] + proc.stderr[-4000:])
            self.assertIn("GN_BICOLOR_OK", proc.stdout)
            res = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertLessEqual(res["n_mats"], 4)
            self.assertLessEqual(res["n_pbonds"], 4)
            self.assertTrue(res["ok_inplace"])
            img = np.asarray(Image.open(png_path).convert("RGB"), dtype=np.float64)
            left_rgb = img[40:120, 20:65].mean(axis=(0, 1))
            right_rgb = img[40:120, 95:140].mean(axis=(0, 1))
            self.assertGreater(left_rgb[0], left_rgb[2] + 25.0)   # left half red > blue
            self.assertGreater(right_rgb[2], right_rgb[0] + 25.0)  # right half blue > red

    def test_edge_cases_inverted_bounds_mixed_case_and_intermittent_traj(self) -> None:
        from atmos_studio.core.color_by import (
            available_color_by_columns,
            compute_property_colors,
            global_color_by_range,
        )

        st = {
            "symbols": ["Fe", "Fe"],
            "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "scalars": {"MAGMOM": [2.0, -2.0], "Z": [1.0, 2.0]},
        }
        keys = [c.key for c in available_color_by_columns(st)]
        self.assertIn("magmom", keys)
        self.assertNotIn("MAGMOM", keys)
        self.assertNotIn("Z", keys)
        res_m = compute_property_colors(st, "magmom")
        self.assertEqual((res_m.lo, res_m.hi), (-2.0, 2.0))

        # Inverted bounds (vmin > auto hi or vmin > vmax) clamp cleanly instead of inverting colormap
        res_inv = compute_property_colors(st, "z", cmap="viridis", vmin=5.0)
        self.assertEqual(res_inv.lo, 5.0)
        self.assertEqual(res_inv.hi, 5.0)

        # Intermittent column missing on frame 0 and sign-crossing on frame 1
        f0 = {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "has_cell": False}
        f1 = {"symbols": ["Cu", "Cu"], "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], "has_cell": False, "scalars": {"bader": [0.1, 0.2]}}
        f2 = {"symbols": ["Cu", "Cu"], "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], "has_cell": False, "scalars": {"bader": [-0.5, 0.2]}}
        self.assertEqual(global_color_by_range([f0, f1, f2], "bader"), (-0.5, 0.5))


def _process_until(app, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


try:
    from atmos_studio.qt_gui import HAS_PYSIDE6
except ImportError:  # pragma: no cover - optional GUI dependency
    HAS_PYSIDE6 = False


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestColorByGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_color_by_settings_")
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

    def test_color_by_combo_legacy_colormap_scope_and_undo(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        cu_cif = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda payload: None  # type: ignore[method-assign]
        try:
            win.open_path(str(cu_cif))
            ok = _process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None)
            self.assertTrue(ok)
            n = len(win._structure_cache["symbols"])
            keys = [win.combo_color_by.itemData(i) for i in range(win.combo_color_by.count())]
            self.assertEqual(keys[:3], ["none", "z", "cn"])
            self.assertEqual(win._color_by_column(), "none")
            self.assertEqual(win.combo_z_colormap.currentText(), "cividis")
            self.assertIsNone(win._vp_scene.colormap_info)

            # Legacy: picking a colormap on the old Z-Colormap combo colors by Z height
            win.combo_z_colormap.setCurrentText("viridis")
            self.app.processEvents()
            self.assertEqual(win._color_by_column(), "z")
            info = win._vp_scene.colormap_info
            self.assertIsNotNone(info)
            self.assertEqual(info[0], "viridis")
            self.assertEqual(info[3], "Z (Å)")
            cb_cols = win._structure_cache["color_by_colors"]
            self.assertEqual(len(cb_cols), n)
            self.assertTrue(all(c is not None for c in cb_cols))

            # CN on bulk fcc Cu (PBC) is uniformly 12
            win.combo_color_by.setCurrentIndex(win.combo_color_by.findData("cn"))
            self.app.processEvents()
            info = win._vp_scene.colormap_info
            self.assertEqual(info[3], "CN")
            self.assertEqual((info[1], info[2]), (12.0, 12.0))

            # Undo / Redo restore the Color-by state
            win.undo()
            self.app.processEvents()
            self.assertEqual(win._color_by_column(), "z")
            self.assertEqual(win.combo_z_colormap.currentText(), "viridis")
            win.redo()
            self.app.processEvents()
            self.assertEqual(win._color_by_column(), "cn")

            # Selected scope follows the selection; other atoms fall back to element colors
            win.combo_color_by.setCurrentIndex(win.combo_color_by.findData("z"))
            win.combo_color_by_scope.setCurrentText("Selected")
            self.app.processEvents()
            win._on_gl_atom_clicked(0, False)
            self.app.processEvents()
            cb_cols = win._structure_cache["color_by_colors"]
            self.assertIsNotNone(cb_cols[0])
            self.assertTrue(all(c is None for c in cb_cols[1:]))
            win._on_gl_atom_clicked(1, False)
            self.app.processEvents()
            cb_cols = win._structure_cache["color_by_colors"]
            self.assertIsNone(cb_cols[0])
            self.assertIsNotNone(cb_cols[1])

            # Legacy agent / preset values
            win._apply_legacy_z_colormap("plasma")
            self.assertEqual((win._color_by_column(), win.combo_z_colormap.currentText()), ("z", "plasma"))
            win._apply_legacy_z_colormap("none")
            self.assertEqual(win._color_by_column(), "none")

            # Per-structure reset clears property coloring
            win._apply_legacy_z_colormap("viridis")
            win._reset_per_structure_display_state()
            self.assertEqual(win._color_by_state(), dict(win._COLOR_BY_DEFAULT_STATE))
        finally:
            win.close()
            self.app.processEvents()

    def test_cycles_preview_snapshot_composites_colorbar(self) -> None:
        from PIL import Image
        import numpy as np
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        cu_cif = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda payload: None  # type: ignore[method-assign]
        try:
            win.open_path(str(cu_cif))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            win.combo_color_by.setCurrentIndex(win.combo_color_by.findData("z"))
            win.combo_z_colormap.setCurrentText("plasma")
            self.app.processEvents()
            self.assertIsNotNone(win._vp_scene.colormap_info)

            # Simulate an unbaked Cycles preview RGBA frame on the viewport
            blank = Image.new("RGBA", (640, 480), (14, 18, 22, 255))
            win.viewport._blender_pil = blank
            win.viewport._preview_has_baked_overlays = False
            snap_with = win.viewport.render_snapshot_pil()
            # Clear colormap_info and compare right-side colorbar region
            win.viewport.scene.colormap_info = None
            snap_without = win.viewport.render_snapshot_pil()
            diff = np.abs(np.asarray(snap_with, dtype=np.int16) - np.asarray(snap_without, dtype=np.int16))
            self.assertGreater(int((diff.sum(axis=2) > 20).sum()), 200)
        finally:
            win.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
