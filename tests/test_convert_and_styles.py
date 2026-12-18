"""Unit and integration tests for atmos_studio (non-Blender and style/CLI checks)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from ase import Atoms
from ase.build import bulk
import ase.io
import numpy as np

from atmos_studio.cli import (
    build_parser,
    cmd_install_addon,
    package_dir,
    package_root,
    resolve_style_path,
)
from atmos_studio.convert import atoms_to_neutral_dict, convert_file, parse_type_map
from atmos_studio.elements import (
    METAL_ELEMENTS,
    VDW_RADII,
    classify_dropped_file,
    resolve_element_color,
    resolve_element_radius,
)
from atmos_studio.core import (
    GuiRenderConfig,
    build_render_cli_args,
    inspect_structure_summary,
    validate_gui_config,
)


class TestAtmosStudio(unittest.TestCase):
    def test_default_style_values(self) -> None:
        style_path = resolve_style_path("default")
        style = json.loads(style_path.read_text(encoding="utf-8"))
        self.assertEqual(style["elements"]["colors"]["Al"], "#A9C8E6")
        self.assertEqual(style["elements"]["colors"]["O"], "#D7382E")
        self.assertEqual(style["elements"]["radii"]["H"], 0.30)
        self.assertEqual(style["elements"]["radii"]["C"], 0.55)
        self.assertEqual(style["elements"]["radii"]["Al"], 1.10)
        self.assertEqual(style["elements"]["radii"]["Fe"], 1.05)
        self.assertEqual(style["material"]["roughness"], 0.35)
        self.assertEqual(style["material"]["specular"], 0.4)
        self.assertEqual(style["render"]["samples"], 64)
        self.assertTrue(style["render"]["film_transparent"])

    def test_element_fallback(self) -> None:
        style = json.loads(resolve_style_path("default").read_text(encoding="utf-8"))
        self.assertEqual(resolve_element_color("Pt", style), "#D0D0E0")
        self.assertEqual(resolve_element_radius("Pt", style), 1.05)
        self.assertEqual(resolve_element_radius("Al", style), 1.10)
        self.assertGreater(resolve_element_radius("Si", style), 0.5)

    def test_parse_type_map(self) -> None:
        self.assertEqual(parse_type_map("1:Al,2:C,3:H"), {1: 13, 2: 6, 3: 1})
        self.assertEqual(parse_type_map("O,H"), {1: 8, 2: 1})
        self.assertIsNone(parse_type_map(None))

    def test_triclinic_conversion_and_replication(self) -> None:
        cell = np.array([[4.0, 0.0, 0.0], [1.5, 3.8, 0.0], [0.4, 0.2, 5.0]])
        atoms = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.0, 1.9, 2.5]], cell=cell, pbc=True)
        with tempfile.TemporaryDirectory() as tmp:
            cif_path = Path(tmp) / "tri.cif"
            json_path = Path(tmp) / "tri.json"
            ase.io.write(str(cif_path), atoms)
            payload = convert_file(cif_path, json_path, replicate=(2, 2, 1))
            self.assertEqual(len(payload["symbols"]), 8)
            self.assertTrue(payload["has_cell"])
            self.assertEqual(len(payload["cell"]), 3)
            # Check replicated lattice lengths doubled along a and b
            orig_a = np.linalg.norm(cell[0])
            rep_a = np.linalg.norm(payload["cell"][0])
            self.assertAlmostEqual(rep_a, 2.0 * orig_a, places=4)

    def test_lammps_type_map_override(self) -> None:
        atoms = bulk("Al", "fcc", a=4.05, cubic=True)
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / "box.data"
            json_path = Path(tmp) / "box.json"
            ase.io.write(str(data_path), atoms, format="lammps-data")
            payload = convert_file(data_path, json_path, type_map="1:Ni")
            self.assertTrue(all(s == "Ni" for s in payload["symbols"]))

    def test_cli_parser_accepts_render_flags(self) -> None:
        parser = build_parser()
        args = parser.parse_args([
            "render",
            "in.cif",
            "--style",
            "default",
            "--view",
            "iso",
            "--out",
            "out.png",
            "--save-blend",
            "out.blend",
            "--replicate",
            "2",
            "2",
            "1",
            "--crop-z",
            "auto",
        ])
        self.assertEqual(args.replicate, [2, 2, 1])
        self.assertEqual(args.crop_z, "auto")
        self.assertEqual(args.view, "iso")

    def test_packaged_styles_and_addon_match_root(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        for style_name in ("default.json", "studio.json", "matte.json", "ball_and_stick.json"):
            pkg_style = package_dir() / "styles" / style_name
            root_style = repo_root / "styles" / style_name
            self.assertTrue(pkg_style.is_file(), f"Missing packaged style {style_name}")
            self.assertTrue(root_style.is_file(), f"Missing root style {style_name}")
            self.assertEqual(pkg_style.read_text(encoding="utf-8"), root_style.read_text(encoding="utf-8"))

        pkg_addon = package_dir() / "addon" / "atmos_studio" / "__init__.py"
        root_addon = repo_root / "addon" / "atmos_studio" / "__init__.py"
        self.assertTrue(pkg_addon.is_file())
        self.assertTrue(root_addon.is_file())
        self.assertEqual(pkg_addon.read_text(encoding="utf-8"), root_addon.read_text(encoding="utf-8"))

        for rel_skill in (
            Path("atmos") / "SKILL.md",
            Path("atmos") / "agents" / "openai.yaml",
        ):
            pkg_sk = package_dir() / "skills" / rel_skill
            root_sk = repo_root / "skills" / rel_skill
            self.assertTrue(pkg_sk.is_file(), f"Missing packaged skill asset {rel_skill}")
            self.assertTrue(root_sk.is_file(), f"Missing root skill asset {rel_skill}")
            self.assertEqual(pkg_sk.read_text(encoding="utf-8"), root_sk.read_text(encoding="utf-8"))

    def test_metal_classification(self) -> None:
        for sym in ("Al", "Pt", "Cu", "Fe", "Li", "Mg"):
            self.assertIn(sym, METAL_ELEMENTS)
        for sym in ("H", "C", "N", "O", "S", "Cl"):
            self.assertNotIn(sym, METAL_ELEMENTS)

    def test_install_addon_zip_and_dir(self) -> None:
        import zipfile

        parser = build_parser()
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "atmos_studio.zip"
            args_zip = parser.parse_args(["install-addon", "--zip", str(zip_path)])
            self.assertEqual(cmd_install_addon(args_zip), 0)
            self.assertTrue(zip_path.is_file())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
            self.assertIn("atmos_studio/__init__.py", names)
            self.assertIn("atmos_studio/scene_builder.py", names)
            self.assertIn("atmos_studio/elements.py", names)
            self.assertIn("atmos_studio/styles/default.json", names)
            self.assertIn("atmos_studio/config.json", names)

            addons_dir = Path(tmp) / "addons"
            args_dir = parser.parse_args([
                "install-addon",
                "--addons-dir",
                str(addons_dir),
                "--no-enable",
                "--blender",
                __file__,
            ])
            self.assertEqual(cmd_install_addon(args_dir), 0)
            self.assertTrue((addons_dir / "atmos_studio" / "__init__.py").is_file())
            self.assertTrue((addons_dir / "atmos_studio" / "styles" / "default.json").is_file())

    def test_gui_cli_subcommand_and_config_builder(self) -> None:
        parser = build_parser()
        gui_args = parser.parse_args(["gui", "example.cif"])
        self.assertEqual(gui_args.command, "gui")
        self.assertEqual(gui_args.input, Path("example.cif"))

        with tempfile.TemporaryDirectory() as tmp:
            struct_file = Path(tmp) / "mol.xyz"
            view_file = Path(tmp) / "view.json"
            struct_file.write_text("1\n\nH 0 0 0\n", encoding="utf-8")
            view_file.write_text("{}", encoding="utf-8")

            cfg = GuiRenderConfig(
                input_path=str(struct_file),
                output_path=str(Path(tmp) / "out.png"),
                style="default",
                view_mode="file",
                view_file=str(view_file),
                fit_view=True,
                type_map="1:Al,2:C",
                replicate=(2, 2, 1),
                wrap=False,
                crop_z_mode="auto",
                bonds="auto",
                bond_color="bicolor",
                radius_scale=0.85,
                show_cell=False,
                resolution=(1200, 900),
                samples=32,
            )
            self.assertEqual(validate_gui_config(cfg), struct_file)
            summary = inspect_structure_summary(str(struct_file))
            self.assertIn("1 atoms", summary)
            cli_args = build_render_cli_args(cfg, save_blend=Path(tmp) / "scene.blend")
            self.assertEqual(cli_args[0], "render")
            self.assertIn("--fit-view", cli_args)
            self.assertIn("--no-wrap", cli_args)
            self.assertIn("--crop-z", cli_args)
            self.assertIn("auto", cli_args)
            self.assertIn("--type-map", cli_args)
            self.assertIn("1:Al,2:C", cli_args)
            self.assertIn("--bonds", cli_args)
            self.assertIn("--bond-color", cli_args)
            self.assertIn("bicolor", cli_args)
            self.assertIn("--radius-scale", cli_args)
            self.assertIn("--no-cell", cli_args)
            self.assertIn("--save-blend", cli_args)
            # Confirm build_parser parses generated CLI args cleanly
            parsed = parser.parse_args(cli_args)
            self.assertEqual(parsed.replicate, [2, 2, 1])
            self.assertEqual(parsed.resolution, [1200, 900])
            self.assertEqual(parsed.samples, 32)
            self.assertEqual(parsed.bond_color, "bicolor")
            self.assertAlmostEqual(parsed.radius_scale, 0.85)
            self.assertTrue(parsed.no_cell)

    def test_classify_dropped_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cif = tmp_path / "bulk.cif"
            cif.write_text("data_test\n", encoding="utf-8")
            struct_json = tmp_path / "struct.json"
            struct_json.write_text(json.dumps({"symbols": ["Cu"], "positions": [[0, 0, 0]]}), encoding="utf-8")
            view_json = tmp_path / "cam_view.json"
            view_json.write_text(json.dumps({"rotation_quaternion": [1, 0, 0, 0], "ortho_scale": 10.0}), encoding="utf-8")
            style_json = tmp_path / "my_style.json"
            style_json.write_text(json.dumps({"elements": {}, "material": {}}), encoding="utf-8")

            self.assertEqual(classify_dropped_file(cif), "structure")
            self.assertEqual(classify_dropped_file(struct_json), "structure")
            self.assertEqual(classify_dropped_file(view_json), "view")
            self.assertEqual(classify_dropped_file(style_json), "style")

    def test_viewport3d_and_interactive_camera_export(self) -> None:
        from atmos_studio.cli import resolve_style_path
        from atmos_studio.viewport3d import ViewportScene, orbit_quat, preset_to_quat

        style = json.loads(resolve_style_path("studio").read_text(encoding="utf-8"))
        structure = {
            "symbols": ["O", "H", "H"],
            "positions": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
        }
        vp = ViewportScene.from_neutral_dict(structure, style)
        self.assertEqual(len(vp.bond_i), 2)
        q_iso = preset_to_quat("iso", vp.cell_vecs)
        vp.fit_camera(q_iso, aspect=1.0)
        q_orb = orbit_quat(vp.quat, 0.25, -0.15)
        vp.quat = q_orb
        vp.zoom(0.8)
        view_dict = vp.to_view_dict(800, 600)
        self.assertEqual(view_dict["camera_type"], "ORTHO")
        self.assertEqual(view_dict["resolution"], [800, 600])
        self.assertFalse(view_dict["fit_to_scene"])
        self.assertAlmostEqual(view_dict["ortho_scale"], vp.ortho_scale)

        img_before = vp.render_image(300, 300, 800, 800, interactive=False)
        self.assertEqual(img_before.size, (300, 300))
        vp.orbit(0.4, 0.25)
        img_after = vp.render_image(300, 300, 800, 800, interactive=False)
        self.assertNotEqual(img_before.tobytes(), img_after.tobytes())

    def test_h_outline_bonds_and_preview_resolution(self) -> None:
        import numpy as np
        from atmos_studio.cli import resolve_style_path
        from atmos_studio.core import compute_preview_resolution
        from atmos_studio.viewport3d import ViewportScene

        self.assertEqual(compute_preview_resolution(1400, 1200, max_side=400), (400, 343))
        self.assertEqual(compute_preview_resolution(800, 1400, max_side=400), (229, 400))
        self.assertEqual(compute_preview_resolution(300, 250, max_side=400), (300, 250))

        style = json.loads(resolve_style_path("studio").read_text(encoding="utf-8"))
        structure = {
            "symbols": ["O", "H", "H"],
            "positions": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
        }
        vp = ViewportScene.from_neutral_dict(structure, style)
        self.assertIn("H", vp._outline_symbols)
        h_sprite = vp._get_sprite("H", 40, 2)
        self.assertIsNotNone(h_sprite)
        arr = np.asarray(h_sprite)
        # Edge pixel near silhouette should be slightly darker than pure center highlight
        center_lum = float(arr[20, 20, :3].mean())
        edge_lum = float(arr[20, 1, :3].mean())
        self.assertLess(edge_lum, center_lum)

    def test_reference_axes_overlay_labels_and_disc(self) -> None:
        from PIL import Image
        import numpy as np
        from atmos_studio.viewport3d import render_reference_axes_overlay

        img_with_lbl = Image.new("RGBA", (400, 400), (24, 26, 32, 255))
        cx, cy, hit_r = render_reference_axes_overlay(
            img_with_lbl,
            (1.0, 0.0, 0.0, 0.0),
            axes_pos=(0.25, 0.75),
            show_labels=True,
            dark_backdrop=True,
        )
        self.assertAlmostEqual(cx, 100.0, delta=1.0)
        self.assertAlmostEqual(cy, 300.0, delta=1.0)
        self.assertGreater(hit_r, 30.0)

        img_no_lbl = Image.new("RGBA", (400, 400), (24, 26, 32, 255))
        render_reference_axes_overlay(
            img_no_lbl,
            (1.0, 0.0, 0.0, 0.0),
            axes_pos=(0.25, 0.75),
            show_labels=False,
            dark_backdrop=True,
        )
        # x, y, z tip labels should produce distinct rendered pixels vs labels disabled
        self.assertNotEqual(img_with_lbl.tobytes(), img_no_lbl.tobytes())
        # Axes patch around (100, 300) must differ from pure background
        patch = np.asarray(img_with_lbl)[260:340, 60:140, :3]
        self.assertGreater(float(patch.std()), 5.0)

        img_with_disc = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
        d_cx, d_cy, _ = render_reference_axes_overlay(
            img_with_disc,
            (1.0, 0.0, 0.0, 0.0),
            axes_pos=(0.25, 0.75),
            show_labels=True,
            dark_backdrop=True,
            show_disc=True,
        )
        img_no_disc = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
        render_reference_axes_overlay(
            img_no_disc,
            (1.0, 0.0, 0.0, 0.0),
            axes_pos=(0.25, 0.75),
            show_labels=True,
            dark_backdrop=True,
            show_disc=False,
        )
        sample_px = (int(d_cx - 12), int(d_cy + 12))
        self.assertGreater(img_with_disc.getpixel(sample_px)[3], 0)
        self.assertEqual(img_no_disc.getpixel(sample_px)[3], 0)
        self.assertGreater(int(np.asarray(img_no_disc)[:, :, 3].max()), 0)

    def test_nonperiodic_xyz_replicate_stays_unreplicated(self) -> None:
        from atmos_studio.convert import read_structure_frames

        with tempfile.TemporaryDirectory() as tmp:
            xyz = Path(tmp) / "mol.xyz"
            xyz.write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
            frames = read_structure_frames(xyz, replicate=(1, 2, 2))
            self.assertEqual(len(frames), 1)
            self.assertFalse(frames[0]["has_cell"])
            self.assertEqual(len(frames[0]["symbols"]), 2)

    def test_compute_atom_alphas(self) -> None:
        from atmos_studio.core import compute_atom_alphas

        self.assertEqual(compute_atom_alphas(3, set(), 0.3, False), [1.0, 1.0, 1.0])
        self.assertEqual(compute_atom_alphas(3, {0}, 0.3, False), [0.3, 1.0, 1.0])
        self.assertEqual(compute_atom_alphas(3, {0}, 0.3, True), [1.0, 0.3, 0.3])

    def test_compute_selection_measurement_geometry(self) -> None:
        import math
        from atmos_studio.core import compute_selection_measurement

        # Pure measurement calculations (1-atom, 2-atom, 3-atom, 4-atom dihedral)
        syms4 = ["C", "O", "H", "H"]
        pos4 = [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 1.0, 0.0],
            [0.0, 0.0, 2.0],
        ]
        self.assertIn("C1:", compute_selection_measurement(syms4, pos4, [0]))
        m2 = compute_selection_measurement(syms4, pos4, [0, 1])
        self.assertIn("Dist C1–O2: 1.500 Å", m2)
        m3 = compute_selection_measurement(syms4, pos4, [0, 1, 2])
        self.assertIn("Angle C1–O2–H3: 90.00°", m3)

        # Dihedral test with known 90 deg torsion along Y axis
        dih_syms = ["A", "B", "C", "D"]
        dih_pos = [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
        ]
        m4 = compute_selection_measurement(dih_syms, dih_pos, [0, 1, 2, 3])
        self.assertIn("Dihedral A1–B2–C3–D4:", m4)
        self.assertIn("90.00°", m4)
        self.assertTrue(math.isfinite(float(m4.split(":")[-1].strip().rstrip("°"))))

    def test_stage2_colormaps_hbonds_material_presets_and_ghost_overlay(self) -> None:
        from PIL import Image
        import numpy as np
        from atmos_studio.core import MATERIAL_FINISH_PRESETS
        from atmos_studio.viewport3d import (
            ViewportScene,
            _find_bonds,
            compute_z_colormap_colors,
            find_dashed_contacts,
            merge_ghost_structure,
            render_colorbar_overlay,
            sample_colormap_hex,
        )

        self.assertIn("chalk", MATERIAL_FINISH_PRESETS)

        # 1. Colormaps + Colorbar overlay
        self.assertEqual(sample_colormap_hex("viridis", 0.0), "#440154")
        self.assertEqual(sample_colormap_hex("viridis", 1.0), "#FDE725")
        pos_z = [[0.0, 0.0, 0.0], [0.0, 0.0, 5.0], [0.0, 0.0, 10.0]]
        cols, zlo, zhi = compute_z_colormap_colors(pos_z, "coolwarm")
        self.assertEqual(len(cols), 3)
        self.assertEqual((zlo, zhi), (0.0, 10.0))
        img = Image.new("RGBA", (600, 600), (21, 23, 28, 255))
        render_colorbar_overlay(img, "coolwarm", zlo, zhi, dark_backdrop=True)

        # 2. H-bonds & interface contacts detection (excluding covalent bonds)
        hb_syms = ["O", "H", "O", "H"]
        hb_pos = [
            [0.0, 0.0, 0.0],   # O1
            [0.98, 0.0, 0.0],  # H2 bonded to O1
            [2.80, 0.0, 0.0],  # O3 (H-bond acceptor from H2: dist=1.82 A)
            [3.78, 0.0, 0.0],  # H4 bonded to O3
        ]

        bi, bj = _find_bonds(hb_syms, np.asarray(hb_pos), {"mode": "auto", "enabled": True})
        hb_pairs = find_dashed_contacts(hb_syms, hb_pos, bond_i=bi, bond_j=bj, mode="hbond", d_min=1.55, d_max=2.55)
        self.assertEqual(hb_pairs, [(1, 2)])
        iface_pairs = find_dashed_contacts(
            hb_syms, hb_pos, bond_i=bi, bond_j=bj, mode="interface", d_min=1.5, d_max=3.0, focal_indices={2, 3}
        )
        self.assertEqual(iface_pairs, [(0, 2), (1, 2), (1, 3)])

        # 3. Ghost reference overlay (no cross-bonds, preserves displacement vectors)
        main_struct = {
            "symbols": ["O", "H", "H"],
            "positions": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.96, 0.0, 1.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        ghost_struct = {
            "symbols": ["O", "H", "H"],
            "positions": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.96, 0.0, 0.0]],
        }
        merged = merge_ghost_structure(main_struct, ghost_struct, disp_threshold_a=0.2)
        self.assertEqual(len(merged["symbols"]), 6)
        self.assertEqual(merged["ghost_start_index"], 3)
        self.assertEqual(merged["dashed_bonds"], [[2, 5]])
        vp_g = ViewportScene.from_neutral_dict(merged, style={"bonds": {"mode": "auto", "enabled": True}})
        for i_b, j_b in zip(vp_g.bond_i, vp_g.bond_j):
            self.assertEqual(int(i_b) < 3, int(j_b) < 3)

    def test_hbond_donor_angle_exclusion_and_pbc(self) -> None:
        import math

        from atmos_studio.viewport3d import _find_bonds, find_dashed_contacts

        auto_bonds = {"mode": "auto", "enabled": True}

        def _hb(syms: list[str], pos: list[list[float]], **kw: object) -> list[tuple[int, int]]:
            return find_dashed_contacts(syms, pos, mode="hbond", d_min=1.55, d_max=2.55, **kw)  # type: ignore[arg-type]

        # 1. Methanol: methyl H...O is a 1,3 contact (~2.07 A, in range) and must NOT be an H-bond
        s_t = math.sqrt(8.0 / 9.0)
        me_syms = ["C", "O", "H", "H", "H", "H"]
        me_pos = [[0.0, 0.0, 0.0], [1.43, 0.0, 0.0]]
        for phi in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
            me_pos.append([-1.09 / 3.0, 1.09 * s_t * math.cos(phi), 1.09 * s_t * math.sin(phi)])
        me_pos.append([1.43 + 0.96 * math.cos(math.radians(71.5)), -0.96 * math.sin(math.radians(71.5)), 0.0])
        h_o = float(np.linalg.norm(np.subtract(me_pos[2], me_pos[1])))
        self.assertTrue(1.55 <= h_o <= 2.55)
        bi, bj = _find_bonds(me_syms, np.asarray(me_pos), auto_bonds)
        self.assertEqual(_hb(me_syms, me_pos, bond_i=bi, bond_j=bj), [])
        self.assertEqual(_hb(me_syms, me_pos), [])

        # 2. O-H...O: linear and 150 deg accepted, 100 deg rejected (default 120 deg), 100 deg accepted at 90 deg
        def _dimer(theta_deg: float) -> tuple[list[str], list[list[float]]]:
            t = math.radians(theta_deg)
            # D at origin, H on +x; A placed 1.9 A from H with angle(D-H...A) = theta
            return ["O", "H", "O"], [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.96 - 1.9 * math.cos(t), 1.9 * math.sin(t), 0.0]]

        for theta, expected in ((180.0, [(1, 2)]), (150.0, [(1, 2)]), (100.0, [])):
            syms, pos = _dimer(theta)
            bi, bj = _find_bonds(syms, np.asarray(pos), auto_bonds)
            self.assertEqual(_hb(syms, pos, bond_i=bi, bond_j=bj), expected, f"theta={theta}")
        syms, pos = _dimer(100.0)
        self.assertEqual(_hb(syms, pos, min_angle_deg=90.0), [(1, 2)])
        # H without any electronegative donor (bare H near O) is not an H-bond
        self.assertEqual(_hb(["H", "O"], [[0.0, 0.0, 0.0], [1.9, 0.0, 0.0]]), [])

        # 3. PBC: donor O wrapped across the x face is found via minimum image
        cell = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
        split_syms = ["O", "H", "O"]
        split_pos = [[9.34, 5.0, 5.0], [0.30, 5.0, 5.0], [2.20, 5.0, 5.0]]
        self.assertEqual(_hb(split_syms, split_pos), [])
        self.assertEqual(_hb(split_syms, split_pos, cell=cell, pbc=[True, True, True]), [(1, 2)])
        self.assertEqual(_hb(split_syms, split_pos, cell=cell, pbc=None), [(1, 2)])
        self.assertEqual(_hb(split_syms, split_pos, cell=cell, pbc=[False, False, False]), [])
        # S-H (1.34 A) and Cl-H (1.28 A) donors without bonds and across PBC
        self.assertEqual(_hb(["S", "H", "O"], [[0.0, 0.0, 0.0], [1.34, 0.0, 0.0], [3.34, 0.0, 0.0]]), [(1, 2)])
        self.assertEqual(_hb(["Cl", "H", "O"], [[0.0, 0.0, 0.0], [1.28, 0.0, 0.0], [3.28, 0.0, 0.0]]), [(1, 2)])
        self.assertEqual(
            _hb(["S", "H", "O"], [[9.34, 5.0, 5.0], [0.68, 5.0, 5.0], [2.68, 5.0, 5.0]], cell=cell, pbc=[True, True, True]),
            [(1, 2)],
        )
        # Coincident (H, D) clash must not raise RuntimeWarning or poison valid donor angle checks
        self.assertEqual(
            _hb(
                ["O", "O", "H", "O"],
                [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.96, 0.0, 0.0], [2.86, 0.0, 0.0]],
                bond_i=[0, 1],
                bond_j=[2, 2],
            ),
            [(2, 3)],
        )
        # Same in a triclinic cell (a, b at 60 deg) when the donor sits across the a face
        tri = [[10.0, 0.0, 0.0], [5.0, 10.0 * math.sqrt(3.0) / 2.0, 0.0], [0.0, 0.0, 10.0]]
        h_tri = np.array([0.03, 0.5, 0.5]) @ np.asarray(tri)
        tri_pos = [(h_tri + [9.04, 0.0, 0.0]).tolist(), h_tri.tolist(), (h_tri + [1.9, 0.0, 0.0]).tolist()]
        self.assertEqual(_hb(split_syms, tri_pos), [])
        self.assertEqual(_hb(split_syms, tri_pos, cell=tri, pbc=[True, True, True]), [(1, 2)])

        # H...A reachable only through a lattice image is not returned (its direct segment spans the cell)
        cross_syms = ["O", "H", "O"]
        cross_pos = [[8.0, 5.0, 5.0], [8.96, 5.0, 5.0], [0.86, 5.0, 5.0]]
        self.assertEqual(_hb(cross_syms, cross_pos, cell=cell, pbc=[True, True, True]), [])

        # 4. examples/water_box.xyz: every returned pair renders as a short direct segment
        wb = Path(__file__).resolve().parent.parent / "examples" / "water_box.xyz"
        if wb.is_file():
            wb_d = atoms_to_neutral_dict(ase.io.read(wb))
            wb_pos = np.asarray(wb_d["positions"], dtype=np.float64)
            bi, bj = _find_bonds(wb_d["symbols"], wb_pos, auto_bonds)
            wb_pairs = _hb(wb_d["symbols"], wb_pos, bond_i=bi, bond_j=bj, cell=wb_d["cell"], pbc=wb_d["pbc"])
            self.assertGreater(len(wb_pairs), 0)
            for i_h, j_a in wb_pairs:
                self.assertLessEqual(float(np.linalg.norm(wb_pos[j_a] - wb_pos[i_h])), 2.55 + 1e-6)

    def test_turnkey_recipes_overlays_hybrid_scales_and_dual_panel(self) -> None:
        from PIL import Image
        from atmos_studio.core import (
            auto_detect_adsorbate_indices,
            compute_adsorbate_spotlight_alphas,
            compute_atom_radius_scales,
            compute_depth_fade_alphas,
            find_neighbor_atoms,
        )
        from atmos_studio.viewport3d import (
            ViewportScene,
            choose_scale_bar_angstrom,
            compose_dual_view_panel,
            render_measurement_callout_overlay,
            render_scale_bar_overlay,
        )

        syms = ["Cu", "Cu", "Cu", "C", "O"]
        pos = [
            [0.0, 0.0, 0.0],
            [2.5, 0.0, 0.0],
            [0.0, 2.5, 2.0],
            [0.0, 2.5, 4.0],
            [0.0, 2.5, 5.2],
        ]
        focal_auto = auto_detect_adsorbate_indices(syms, pos)
        self.assertEqual(focal_auto, {3, 4})

        neigh = find_neighbor_atoms(pos, {3}, cutoff_a=2.1)
        self.assertEqual(neigh, {2, 3, 4})

        focal, spot_alphas = compute_adsorbate_spotlight_alphas(syms, pos, shell_cutoff_a=2.2)
        self.assertEqual(focal, {3, 4})
        self.assertEqual(spot_alphas[3], 1.0)
        self.assertEqual(spot_alphas[4], 1.0)
        self.assertEqual(spot_alphas[2], 0.85)
        self.assertLess(spot_alphas[0], 0.5)

        fade_alphas = compute_depth_fade_alphas(pos, min_alpha=0.2, max_alpha=1.0)
        self.assertAlmostEqual(fade_alphas[0], 0.2, places=2)
        self.assertAlmostEqual(fade_alphas[-1], 1.0, places=2)

        r_scales = compute_atom_radius_scales(5, {3, 4}, sel_scale=1.12, unsel_scale=0.55)
        self.assertEqual(r_scales, [0.55, 0.55, 0.55, 1.12, 1.12])

        # Scale bar & measurement callouts & dual-view panel
        self.assertEqual(choose_scale_bar_angstrom(25.0), 5.0)
        img = Image.new("RGBA", (600, 600), (21, 23, 28, 255))
        bar_a = render_scale_bar_overlay(img, 25.0, 600, 600, dark_backdrop=True)
        self.assertEqual(bar_a, 5.0)

        struct = {
            "symbols": syms,
            "positions": pos,
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
            "radius_scales": r_scales,
        }
        vp = ViewportScene.from_neutral_dict(
            struct,
            style={},
            show_scale_bar=True,
            show_measure_overlay=True,
            selection_order=[2, 3, 4],
        )
        self.assertAlmostEqual(vp.radii[3] / vp.radii[2], (0.76 * 1.12) / (1.32 * 0.55), places=3)
        render_measurement_callout_overlay(img, vp, [3, 4], 600, 600)
        render_measurement_callout_overlay(img, vp, [2, 3, 4], 600, 600)
        render_measurement_callout_overlay(img, vp, [0, 2, 3, 4], 600, 600)
        panel = compose_dual_view_panel(img, img, dark_backdrop=True)
        self.assertGreater(panel.width, 1200)
        self.assertGreater(panel.height, 600)

    def test_stage3_and_tilted_cells(self) -> None:
        import math
        import numpy as np
        from PIL import Image
        from atmos_studio.convert import read_structure_frames
        from atmos_studio.elements import VIEW_PRESETS, classify_dropped_file
        from atmos_studio.viewport3d import (
            compose_multi_panel_strip,
            compute_cell_parameters,
            compute_slice_mask,
            find_coordination_polyhedra,
            is_tilted_cell,
            preset_to_quat,
            quat_to_axes,
            render_reference_axes_overlay,
        )

        # 1. Coordination polyhedra (TiO6 octahedron -> 8 triangular faces, 12 edges)
        oct_syms = ["Ti", "O", "O", "O", "O", "O", "O"]
        oct_pos = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, -2.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -2.0],
        ]
        polys = find_coordination_polyhedra(oct_syms, oct_pos, cutoff_a=2.3, alpha=0.40)
        self.assertEqual(len(polys), 1)
        self.assertEqual(len(polys[0]["faces"]), 8)
        self.assertEqual(len(polys[0]["edges"]), 12)

        # 2. Tilted hexagonal cell parameters, camera presets ('c' & 'c*'), and axes gizmo
        a_hex = 3.2
        hex_cell = np.array([
            [a_hex, 0.0, 0.0],
            [-0.5 * a_hex, 0.5 * math.sqrt(3.0) * a_hex, 0.0],
            [0.0, 0.0, 10.0],
        ])
        la, lb, lc, alpha, beta, gamma = compute_cell_parameters(hex_cell)
        self.assertAlmostEqual(la, a_hex, places=4)
        self.assertAlmostEqual(lb, a_hex, places=4)
        self.assertAlmostEqual(gamma, 120.0, places=3)
        self.assertTrue(is_tilted_cell(hex_cell))
        self.assertFalse(is_tilted_cell(np.diag([10.0, 10.0, 10.0])))
        self.assertIn("c*", VIEW_PRESETS)

        q_c = preset_to_quat("c", hex_cell)
        right_c, up_c, back_c = quat_to_axes(q_c)
        self.assertAlmostEqual(float(np.dot(right_c, hex_cell[0] / a_hex)), 1.0, places=4)

        mono_cell = np.array([
            [4.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [1.5, 0.0, 8.0],
        ])
        q_cstar = preset_to_quat("c*", mono_cell)
        _, _, back_cs = quat_to_axes(q_cstar)
        self.assertAlmostEqual(float(np.dot(back_cs, np.array([0.0, 0.0, 1.0]))), 1.0, places=4)

        # Fractional cross-section slice along 'a' on a slanted monoclinic cell
        skew_pts = [[0.4, 0.0, 0.0], [1.6, 0.0, 7.8], [3.5, 0.0, 0.0]]
        mask_a = compute_slice_mask(skew_pts, mode="a", depth_fraction=0.5, cell_vecs=mono_cell)
        # Cartesian x of point 1 is 1.6 (<2), yet fractional u = (1.6 - 1.5*7.8/8)/4 = 0.034 -> kept
        self.assertEqual(mask_a, [True, True, False])
        mask_cam = compute_slice_mask(oct_pos, mode="camera", depth_fraction=0.5, quat=(1.0, 0.0, 0.0, 0.0))
        self.assertEqual(len(mask_cam), 7)
        self.assertTrue(any(not m for m in mask_cam))

        img_cart = Image.new("RGBA", (300, 300), (24, 26, 32, 255))
        img_hex = Image.new("RGBA", (300, 300), (24, 26, 32, 255))
        render_reference_axes_overlay(img_cart, (1.0, 0.0, 0.0, 0.0))
        render_reference_axes_overlay(img_hex, (1.0, 0.0, 0.0, 0.0), cell_vecs=hex_cell)
        self.assertNotEqual(img_cart.tobytes(), img_hex.tobytes())

        # 3. Multi-panel path strip stitching
        strip = compose_multi_panel_strip(
            [img_cart, img_hex, img_cart],
            titles=["Frame 1", "Frame 2", "Frame 3"],
            dark_backdrop=True,
        )
        self.assertGreater(strip.width, 900)
        self.assertGreater(strip.height, 300)

        # 4. Trajectory reading + recipe classification
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            traj_xyz = tmp_path / "neb_3frames.xyz"
            lines = []
            for k in range(3):
                lines.append("7")
                lines.append('Lattice="8.0 0.0 0.0 0.0 8.0 0.0 0.0 0.0 8.0" Properties=species:S:1:pos:R:3')
                lines.append(f"Ti {4.0 + k * 0.2:.2f} 4.0 4.0")
                for dx, dy, dz in oct_pos[1:]:
                    lines.append(f"O {4.0 + dx + k * 0.2:.2f} {4.0 + dy:.2f} {4.0 + dz:.2f}")
            traj_xyz.write_text("\n".join(lines) + "\n", encoding="utf-8")

            frames = read_structure_frames(traj_xyz)
            self.assertEqual(len(frames), 3)
            self.assertEqual(len(frames[0]["symbols"]), 7)

            recipe_path = tmp_path / "fig.recipe.json"
            recipe_path.write_text(json.dumps({"recipe_version": 1, "dark_backdrop": True}), encoding="utf-8")
            self.assertEqual(classify_dropped_file(recipe_path), "recipe")

    def test_desktop_icon_shortcut_and_frozen_cli_dispatch(self) -> None:
        import os
        from atmos_studio.cli import build_parser, ensure_app_icon, gui_main, install_desktop_shortcut

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ico = ensure_app_icon(tmp_path / "studio.ico")
            self.assertTrue(ico.is_file())
            self.assertGreater(ico.stat().st_size, 500)

            self.assertEqual(gui_main(["-m", "atmos_studio.cli", "styles"]), 0)
            parsed = build_parser().parse_args(["install-desktop", "--no-start-menu"])
            self.assertTrue(parsed.no_start_menu)
            self.assertFalse(parsed.no_desktop)

            if os.name == "nt":
                fake_exe = tmp_path / "AtmosStudio.exe"
                fake_exe.write_text("stub", encoding="utf-8")
                desk_dir = tmp_path / "Desktop"
                start_dir = tmp_path / "StartMenu"
                links = install_desktop_shortcut(
                    desktop=True,
                    start_menu=True,
                    target_exe=fake_exe,
                    desktop_dir=desk_dir,
                    start_menu_dir=start_dir,
                )
                self.assertEqual(len(links), 2)
                for lnk in links:
                    self.assertTrue(lnk.is_file())
                    self.assertEqual(lnk.name, "ATMOS.lnk")
                import subprocess

                desc_res = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        f"[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; (New-Object -ComObject WScript.Shell).CreateShortcut('{str(links[0])}').Description",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=True,
                )
                desc_val = desc_res.stdout.strip()
                self.assertNotIn("?", desc_val)
                self.assertEqual(desc_val, "ATMOS - Publication Atomic Structure Studio")

    def test_review_fixes_pbc_polyhedra_scalebar_batch_neb_and_spatial_contacts(self) -> None:
        import time
        import numpy as np
        from PIL import Image
        from ase import Atoms
        from atmos_studio.convert import atoms_to_neutral_dict, read_structure
        from atmos_studio.core import (
            compute_selection_measurement,
            resolve_batch_output_paths,
            select_path_strip_indices,
        )
        from atmos_studio.viewport3d import (
            find_coordination_polyhedra,
            find_dashed_contacts,
            render_scale_bar_overlay,
        )

        # 1. Perovskite BaTiO3 (examples/04_perovskite_BaTiO3_2x2x2.cif): all 8 TiO6 octahedra recovered via PBC
        bto_cif = Path(__file__).resolve().parent.parent / "examples" / "04_perovskite_BaTiO3_2x2x2.cif"
        if bto_cif.is_file():
            bto_dict = atoms_to_neutral_dict(read_structure(bto_cif))
            polys_pbc = find_coordination_polyhedra(
                bto_dict["symbols"],
                bto_dict["positions"],
                cell_vecs=bto_dict["cell"],
                pbc=bto_dict["pbc"],
            )
            self.assertEqual(len(polys_pbc), 8)
            self.assertTrue(all(len(p["vertices"]) == 6 for p in polys_pbc))

        # 2. Non-periodic molecule inside a 10 A box preserves bond distance & selective slab PBC
        mol = Atoms("HO", positions=[[-0.2, 0.0, 0.0], [0.8, 0.0, 0.0]], cell=[10.0, 10.0, 10.0], pbc=[False, False, False])
        mol_d = atoms_to_neutral_dict(mol, wrap=True)
        dist_ho = float(np.linalg.norm(np.array(mol_d["positions"][1]) - np.array(mol_d["positions"][0])))
        self.assertAlmostEqual(dist_ho, 1.0, places=5)
        self.assertAlmostEqual(mol_d["positions"][0][0], -0.2, places=5)

        slab = Atoms("CuH", positions=[[10.5, 0.0, -0.5], [0.5, 0.0, 2.0]], cell=[10.0, 10.0, 10.0], pbc=[True, True, False])
        slab.info["energy"] = -12.345
        slab_d = atoms_to_neutral_dict(slab, wrap=True)
        self.assertAlmostEqual(slab_d["positions"][0][0], 0.5, places=5)
        self.assertAlmostEqual(slab_d["positions"][0][2], -0.5, places=5)
        self.assertAlmostEqual(slab_d["energy_ev"], -12.345, places=5)

        # 3. Portrait scale bar chooses 1.0 A (= 120 px) instead of clamping 2.0 A to 180 px
        portrait = Image.new("RGBA", (400, 1200), (21, 23, 28, 255))
        bar_a = render_scale_bar_overlay(portrait, ortho_scale=10.0, res_w=400, res_h=1200, dark_backdrop=True)
        self.assertEqual(bar_a, 1.0)

        # 4. Batch output paths resolve stem collisions cleanly
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            out_paths = resolve_batch_output_paths(
                [Path("sample.cif"), Path("sample.xyz"), Path("other.cif"), Path("other.cif")],
                out_dir,
            )
            names = [p.name for p in out_paths]
            self.assertEqual(len(set(names)), 4)
            self.assertEqual(names[:2], ["sample_cif.png", "sample_xyz.png"])

        # 5. Path strip always includes first (0) and final (11) frames in a 12-frame NEB path
        indices_12 = select_path_strip_indices(12, max_panels=6, pinned_indices={3})
        self.assertEqual(indices_12[0], 0)
        self.assertEqual(indices_12[-1], 11)
        self.assertIn(3, indices_12)
        self.assertEqual(len(indices_12), 6)

        # 6. Measurement displacement Δr from reference & spatial-grid dashed contacts benchmark
        m_ref = compute_selection_measurement(["C"], [[1.0, 2.0, 3.0]], [0], reference_positions=[[1.0, 2.0, 2.0]])
        self.assertIn("Δr 1.000 Å", m_ref)

        # 2000-atom grid contact search finishes quickly
        pts_big = np.column_stack([
            np.linspace(0.0, 120.0, 2000),
            np.zeros(2000),
            np.zeros(2000),
        ])
        syms_big = ["H" if i % 2 == 0 else "O" for i in range(2000)]
        t0 = time.perf_counter()
        pairs_big = find_dashed_contacts(syms_big, pts_big, mode="hbond", d_min=1.5, d_max=2.5)
        self.assertLess(time.perf_counter() - t0, 1.0)
        self.assertGreater(len(pairs_big), 0)

    def test_input_display_helpers_and_welcome_gif_asset(self) -> None:
        from PIL import Image
        from atmos_studio.cli import package_dir
        from atmos_studio.core import extract_input_path, format_input_display

        sample_p = r"C:\tmp\demo\sample.cif"
        self.assertEqual(format_input_display(sample_p), r"sample.cif (C:\tmp\demo\sample.cif)")
        self.assertEqual(extract_input_path(format_input_display(sample_p)), sample_p)

        gif_path = package_dir() / "assets" / "welcome_loop.gif"
        self.assertTrue(gif_path.is_file(), f"Missing pre-rendered welcome GIF: {gif_path}")
        with Image.open(gif_path) as im:
            self.assertGreaterEqual(getattr(im, "n_frames", 1), 72)
            self.assertEqual(im.size, (360, 360))

    def test_neutral_json_replication_pipe_cleanup_and_scene_rebuild(self) -> None:
        import subprocess
        from types import SimpleNamespace
        from atmos_studio.cli import find_blender_executable
        from atmos_studio.convert import convert_file, read_structure_frames
        from atmos_studio.core import BlenderPreviewWorker

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            src_json = tmp_p / "cell.json"
            out_json = tmp_p / "rep.json"
            payload = {
                "schema_version": 1,
                "source": "unit_test",
                "symbols": ["Cu", "O"],
                "positions": [[-0.5, 0.25, 1.0], [2.0, 2.0, 2.0]],
                "cell": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
                "pbc": [True, True, True],
                "has_cell": True,
                "origin": [0.0, 0.0, 0.0],
                "alphas": [1.0, 0.5],
            }
            src_json.write_text(json.dumps(payload), encoding="utf-8")

            # 1. Neutral JSON replication & wrapping in convert_file and read_structure_frames
            rep = convert_file(src_json, out_json, replicate=(2, 2, 1), wrap=True)
            self.assertEqual(len(rep["symbols"]), 8)
            self.assertEqual(rep["alphas"], [1.0, 0.5] * 4)
            self.assertEqual(rep["cell"], [[8.0, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 4.0]])
            self.assertAlmostEqual(rep["positions"][0][0], 3.5, places=6)

            frames = read_structure_frames(src_json, replicate=(2, 1, 1), wrap=True)
            self.assertEqual(len(frames), 1)
            self.assertEqual(len(frames[0]["symbols"]), 4)

            # 2. Addon neutral JSON loader replicates without failing on ASE
            import ast
            import math
            from typing import Any
            repo_root = Path(__file__).resolve().parent.parent
            addon_path = repo_root / "atmos_studio" / "addon" / "atmos_studio" / "__init__.py"
            addon_src = addon_path.read_text(encoding="utf-8")
            tree = ast.parse(addon_src, filename=str(addon_path))
            selected_nodes = [
                n for n in tree.body
                if isinstance(n, ast.FunctionDef)
                and n.name in {"_transform_neutral_json_dict", "_load_structure_any"}
            ]
            addon_ns: dict[str, Any] = {
                "Any": Any,
                "Path": Path,
                "json": json,
                "math": math,
                "_ADDON_DIR": addon_path.parent,
                "_load_addon_config": lambda: {},
            }
            exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(addon_path), "exec"), addon_ns)
            addon_rep = addon_ns["_load_structure_any"](src_json, "python", "", (2, 2, 1), True)
            self.assertEqual(len(addon_rep["symbols"]), 8)
            self.assertAlmostEqual(addon_rep["positions"][0][0], 3.5, places=6)

            # 3. Preview worker closes stdio pipes when cleaning up subprocesses
            closed_flags = {"stdin": False, "stdout": False, "stderr": False, "killed": False, "waited": False}

            class _FakePipe:
                def __init__(self, key: str) -> None:
                    self._key = key
                def write(self, _s: str) -> int:
                    return 0
                def flush(self) -> None:
                    pass
                def close(self) -> None:
                    closed_flags[self._key] = True

            fake_proc = SimpleNamespace(
                stdin=_FakePipe("stdin"),
                stdout=_FakePipe("stdout"),
                stderr=_FakePipe("stderr"),
                poll=lambda: None,
                kill=lambda: closed_flags.__setitem__("killed", True),
                wait=lambda timeout=1.5: closed_flags.__setitem__("waited", True) or 0,
            )
            worker = BlenderPreviewWorker(on_done=lambda *_: None, on_error=lambda *_: None)
            worker._proc = fake_proc  # type: ignore[assignment]
            worker._close_proc()
            self.assertTrue(all(closed_flags.values()), f"Expected all pipe cleanup steps: {closed_flags}")

            # 4. Headless Blender integration: repeated build_scene(reset_factory=False) purges unused datablocks
            try:
                blender_exe = find_blender_executable()
            except FileNotFoundError:
                blender_exe = None
            if blender_exe is not None:
                drv = tmp_p / "test_rebuild_purge.py"
                drv.write_text(
                    "import bpy, importlib.util, pathlib, sys\n"
                    f"sys.path.insert(0, {str(repo_root)!r})\n"
                    "from atmos_studio import scene_builder\n"
                    f"addon_spec = importlib.util.spec_from_file_location('ab_addon_real', {str(addon_path)!r})\n"
                    "addon_mod = importlib.util.module_from_spec(addon_spec)\n"
                    "addon_spec.loader.exec_module(addon_mod)\n"
                    f"st_rep = addon_mod._load_structure_any(pathlib.Path({str(src_json)!r}), 'python', '', (2, 2, 1), True)\n"
                    "assert len(st_rep['symbols']) == 8\n"
                    "st = {'symbols': ['Cu', 'O'], 'positions': [[0,0,0],[1.9,0,0]], 'cell': [[4,0,0],[0,4,0],[0,0,4]], 'pbc': [True,True,True], 'has_cell': True, 'origin': [0,0,0]}\n"
                    "style = {'material': {'roughness': 0.35}, 'bonds': {'enabled': True, 'mode': 'auto', 'color_mode': 'bicolor'}, 'cell': {'enabled': True}, 'render': {'resolution': [64, 64], 'samples': 2}}\n"
                    "mesh_counts = []\n"
                    "mat_counts = []\n"
                    "for _ in range(3):\n"
                    "    scene_builder.build_scene(st, style, view='iso', reset_factory=False)\n"
                    "    mesh_counts.append(len(bpy.data.meshes))\n"
                    "    mat_counts.append(len(bpy.data.materials))\n"
                    "zero_meshes = [m.name for m in bpy.data.meshes if m.users == 0 and m.name.startswith(('proto_', 'bond_', 'cell_', 'poly_', 'cellvec_'))]\n"
                    "zero_mats = [m.name for m in bpy.data.materials if m.users == 0 and m.name.startswith('mat_')]\n"
                    "assert not zero_meshes and not zero_mats, f'Leaked datablocks: {zero_meshes} {zero_mats}'\n"
                    "assert len(set(mesh_counts)) == 1 and len(set(mat_counts)) == 1, f'Datablocks accumulated: meshes={mesh_counts} mats={mat_counts}'\n"
                    "print('REBUILD_PURGE_OK', mesh_counts, mat_counts)\n",
                    encoding="utf-8",
                )
                res = subprocess.run(
                    [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(drv)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("REBUILD_PURGE_OK", res.stdout)

    def test_lazy_ase_import_and_vectorized_viewport_and_instanced_bonds(self) -> None:
        import subprocess
        import sys
        from atmos_studio.cli import find_blender_executable, resolve_style_path
        from atmos_studio.viewport3d import ViewportScene, quat_to_axes

        # 1. Importing cli, core, viewport3d, qt_gui must NOT eagerly load ASE or legacy Tk
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, atmos_studio.cli, atmos_studio.core, atmos_studio.viewport3d, atmos_studio.qt_gui; "
                "loaded = [m for m in sys.modules if m == 'ase' or m.startswith('ase.')]; "
                "assert not loaded, f'Eager ASE imports found: {loaded}'; "
                "loaded_tk = [m for m in sys.modules if m == 'tkinter' or m.startswith('tkinter.')]; "
                "assert not loaded_tk, f'Legacy Tk imports found: {loaded_tk}'; "
                "print('LAZY_OK')",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("LAZY_OK", proc.stdout)

        # 2. Vectorized ViewportScene bond segment cache + pick_atom_at + render_image
        st = {
            "symbols": ["Cu", "Cu", "Cu", "Cu"],
            "positions": [[0.0, 0.0, 0.0], [2.2, 0.0, 0.0], [0.0, 2.2, 0.0], [2.2, 2.2, 0.0]],
            "cell": [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
        }
        style = json.loads(resolve_style_path("studio").read_text(encoding="utf-8"))
        vp = ViewportScene.from_neutral_dict(st, style, bonds_mode="auto", bond_color="bicolor")
        vp.fit_camera(aspect=1.0)
        seg_p0, seg_p1, seg_a, seg_b, seg_cols = vp._get_trimmed_bond_segments()
        self.assertEqual(len(seg_p0), 12)  # 6 Cu-Cu pairs (4 edges + 2 diagonals) * 2 bicolor halves
        self.assertEqual(len(seg_p1), 12)
        self.assertEqual(len(seg_a), 12)
        self.assertEqual(len(seg_cols), 12)
        # Cached tuple returned on repeated calls
        self.assertIs(vp._get_trimmed_bond_segments()[0], seg_p0)
        img_drag = vp.render_image(300, 300, 300, 300, interactive=True)
        img_hq = vp.render_image(300, 300, 300, 300, interactive=False)
        self.assertEqual(img_drag.size, (300, 300))
        self.assertEqual(img_hq.size, (300, 300))
        # Center of 4 symmetric Cu atoms doesn't hit any atom; projecting atom 0 directly hits atom 0
        right, up, _back = quat_to_axes(vp.quat)
        rel0 = vp.positions[0] - vp.target
        u0 = 0.5 + float((rel0 @ right) / vp.ortho_scale)
        v0 = 0.5 - float((rel0 @ up) / vp.ortho_scale)
        self.assertEqual(vp.pick_atom_at(u0, v0, 300, 300, 286.0, 286.0), 0)

        # 3. Blender scene_builder shares instanced unit-cylinder prototype mesh across all same-material bonds
        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            blender_exe = None
        if blender_exe is not None:
            with tempfile.TemporaryDirectory() as tmp:
                drv = Path(tmp) / "test_bond_instancing.py"
                drv.write_text(
                    "import bpy, sys\n"
                    f"sys.path.insert(0, {str(repo_root)!r})\n"
                    "from atmos_studio import scene_builder\n"
                    f"st = {st!r}\n"
                    "style = {'material': {'roughness': 0.35}, 'bonds': {'enabled': True, 'mode': 'auto', 'color_mode': 'bicolor'}, 'cell': {'enabled': False}}\n"
                    "scene_builder.build_scene(st, style, view='iso', reset_factory=True)\n"
                    "proto_bonds = [m for m in bpy.data.meshes if m.name.startswith('proto_bond_')]\n"
                    "assert len(proto_bonds) == 1, f'Expected 1 shared bond proto mesh, got {[m.name for m in proto_bonds]}'\n"
                    "assert proto_bonds[0].users == 12, f'Expected 12 bond instances, got {proto_bonds[0].users}'\n"
                    "print('BOND_INSTANCE_OK')\n",
                    encoding="utf-8",
                )
                b_proc = subprocess.run(
                    [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(drv)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("BOND_INSTANCE_OK", b_proc.stdout)

    def test_interactive_lod_and_cycles_optimizations(self) -> None:
        import subprocess
        from atmos_studio.cli import find_blender_executable
        from atmos_studio.viewport3d import ViewportScene, _interactive_lod_scale

        # 1. Interactive LOD scale tiers & exact output canvas dimensions on 500-atom structure
        self.assertEqual(_interactive_lod_scale(50), 0.75)
        self.assertEqual(_interactive_lod_scale(300), 0.62)
        self.assertEqual(_interactive_lod_scale(900), 0.50)

        nx, ny, nz = 10, 10, 5
        coords = [[x * 2.5, y * 2.5, z * 2.5] for x in range(nx) for y in range(ny) for z in range(nz)]
        big_struct = {
            "symbols": ["Cu"] * len(coords),
            "positions": coords,
            "cell": [[25.0, 0.0, 0.0], [0.0, 25.0, 0.0], [0.0, 0.0, 15.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
        }
        style = json.loads(resolve_style_path("studio").read_text(encoding="utf-8"))
        vp = ViewportScene.from_neutral_dict(big_struct, style, bonds_mode="none")
        vp.fit_camera(aspect=1.0)
        img_drag = vp.render_image(640, 480, 1400, 1400, interactive=True)
        img_hq = vp.render_image(640, 480, 1400, 1400, interactive=False)
        self.assertEqual(img_drag.size, (640, 480))
        self.assertEqual(img_hq.size, (640, 480))

        # 2. Blender Cycles optimization defaults + in-place material update
        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            blender_exe = None
        if blender_exe is not None:
            repo_root = Path(__file__).resolve().parent.parent
            with tempfile.TemporaryDirectory() as tmp:
                drv = Path(tmp) / "test_cycles_perf.py"
                drv.write_text(
                    "import bpy, sys\n"
                    f"sys.path.insert(0, {str(repo_root)!r})\n"
                    "from atmos_studio import scene_builder\n"
                    f"st = {big_struct!r}\n"
                    "st = {'symbols': ['Cu', 'O'], 'positions': [[0,0,0],[0,0,2]], 'cell': [[6,0,0],[0,6,0],[0,0,6]], 'pbc': [True,True,True], 'has_cell': True, 'origin': [0,0,0]}\n"
                    "style = {'material': {'roughness': 0.35, 'ao_factor': 0.15}, 'bonds': {'enabled': False}, 'cell': {'enabled': False}}\n"
                    "scene_builder.build_scene(st, style, view='iso', reset_factory=True)\n"
                    "sc = bpy.context.scene\n"
                    "assert sc.cycles.use_adaptive_sampling is True\n"
                    "assert sc.render.use_persistent_data is True\n"
                    "assert sc.cycles.caustics_reflective is False\n"
                    "assert sc.cycles.max_bounces <= 6\n"
                    "cu_objs_before = len(sc.objects)\n"
                    "style2 = {'material': {'roughness': 0.88, 'specular': 0.12, 'ao_factor': 0.35}, 'world': {'color': [0.9,0.9,0.9,1.0], 'strength': 0.5}}\n"
                    "ok = scene_builder._update_scene_materials_in_place(sc, style2)\n"
                    "assert ok is True\n"
                    "assert len(sc.objects) == cu_objs_before\n"
                    "print('CYCLES_PERF_OK')\n",
                    encoding="utf-8",
                )
                b_proc = subprocess.run(
                    [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(drv)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("CYCLES_PERF_OK", b_proc.stdout)

    def test_specimen_parity_site_labels_polyhedra_bonds_persp_agx_and_cli_flags(self) -> None:
        import argparse
        import subprocess
        from PIL import Image
        import numpy as np
        from atmos_studio.cli import _postprocess_rendered_png, build_parser, find_blender_executable
        from atmos_studio.convert import read_structure, atoms_to_neutral_dict, transform_neutral_dict
        from atmos_studio.elements import resolve_element_color, resolve_element_radius, resolve_style_light_sources
        from atmos_studio.viewport3d import ViewportScene, find_coordination_polyhedra

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # 1. CIF C 2/m _atom_site_label -> site_labels preserved & replicated
            cif_c2m = tmp_path / "li2mno3.cif"
            cif_c2m.write_text(
                "data_Li2MnO3\n"
                "_symmetry_space_group_name_H-M   'C 2/m'\n"
                "_symmetry_Int_Tables_number      12\n"
                "_cell_length_a   4.988\n"
                "_cell_length_b   8.623\n"
                "_cell_length_c   5.0705\n"
                "_cell_angle_alpha 90.0\n"
                "_cell_angle_beta  109.541\n"
                "_cell_angle_gamma 90.0\n"
                "loop_\n"
                "_atom_site_label\n"
                "_atom_site_type_symbol\n"
                "_atom_site_fract_x\n"
                "_atom_site_fract_y\n"
                "_atom_site_fract_z\n"
                "Li_4h Li 0.0000 0.6610 0.5000\n"
                "Li_2c Li 0.0000 0.0000 0.5000\n"
                "Li_2b Li 0.0000 0.5000 0.0000\n"
                "Mn_4g Mn 0.0000 0.1670 0.0000\n"
                "O_4i  O  0.2190 0.0000 0.2270\n"
                "O_8j  O  0.2540 0.3210 0.2230\n",
                encoding="utf-8",
            )
            li_atoms = read_structure(cif_c2m)
            d1 = atoms_to_neutral_dict(li_atoms, replicate=(1, 1, 1))
            self.assertEqual(len(d1["symbols"]), 24)
            self.assertIn("site_labels", d1)
            self.assertIn("Li_4h", d1["site_labels"])
            self.assertIn("Li_2c", d1["site_labels"])
            self.assertIn("Li_2b", d1["site_labels"])
            d2 = atoms_to_neutral_dict(li_atoms, replicate=(2, 1, 1))
            self.assertEqual(len(d2["site_labels"]), 48)
            d2t = transform_neutral_dict(d1, replicate=(2, 1, 1))
            self.assertEqual(len(d2t["site_labels"]), 48)

            # 2. Extxyz site_label + color arrays + site_colors/site_radii priority
            ext = tmp_path / "sac.extxyz"
            ext.write_text(
                "4\n"
                'Lattice="14 0 0 0 14 0 0 0 14" Properties=species:S:1:pos:R:3:site_label:S:1:color:S:1\n'
                "Co 0.0 0.0 0.0 Co_cat #245BFF\n"
                "N  1.8 0.0 0.0 N_coord #57A6F2\n"
                "C  3.1 0.0 0.0 C_ring #F2ED9E\n"
                "C  4.4 0.0 0.0 C_ring #F2ED9E\n",
                encoding="utf-8",
            )
            sac_d = atoms_to_neutral_dict(read_structure(ext))
            self.assertEqual(sac_d["site_labels"][:2], ["Co_cat", "N_coord"])
            self.assertEqual(sac_d["colors"][0], "#245BFF")

            st_sac = {
                "elements": {
                    "colors": {"Co": "#111111", "N": "#222222", "C": "#333333"},
                    "site_colors": {"Co_cat": "#050B8F"},
                    "radii": {"Co": 0.66, "N": 0.39, "C": 0.37},
                    "site_radii": {"Co_cat": 0.72},
                },
                "bonds": {
                    "enabled": True,
                    "mode": "table",
                    "color_mode": "bicolor",
                    "bicolor_split": "surface",
                    "radius": 0.09,
                    "pair_radii": {"Co-N": 0.098, "C-C": 0.090},
                    "single_color_pairs": ["C-C"],
                    "cutoffs": {"Co-N": 2.1, "N-C": 1.6, "C-C": 1.6},
                },
                "light_sources": [{"element": "Co", "color": "#245BFF", "intensity": 1.4, "halo": 1.45}],
            }
            self.assertEqual(resolve_element_color("Co", st_sac, "Co_cat"), "#050B8F")
            self.assertAlmostEqual(resolve_element_radius("Co", st_sac, "Co_cat"), 0.72)

            vp_sac = ViewportScene.from_neutral_dict(sac_d, st_sac)
            self.assertEqual(vp_sac.colors[0], "#050B8F")
            self.assertAlmostEqual(float(vp_sac.radii[0]), 0.72)
            self.assertEqual(len(vp_sac.light_sources), 1)
            self.assertEqual(vp_sac.light_sources[0]["index"], 0)
            self.assertAlmostEqual(vp_sac.light_sources[0]["halo"], 1.45)

            seg_p0, seg_p1, seg_a, seg_b, seg_cols = vp_sac._get_trimmed_bond_segments()
            # 3 bonds: Co-N (2 segments), N-C (2 segments), C-C (1 unsplit segment due to single_color_pairs)
            self.assertEqual(len(seg_p0), 5)
            # Check surface split on Co-N (larger Co shifts split closer to N, t > 0.5)
            co_mid_x = float(seg_p1[0][0])
            self.assertGreater(co_mid_x, 0.90)
            self.assertEqual(float(vp_sac._bond_seg_radii[0]), np.float32(0.098))
            self.assertEqual(float(vp_sac._bond_seg_radii[-1]), np.float32(0.090))

            # 3. Polyhedra excludes Li by default & supports custom style["polyhedra"]
            st_poly = {
                "polyhedra": {
                    "enabled": True,
                    "centers": ["Mn"],
                    "ligands": ["O"],
                    "cutoff": 2.35,
                    "min_vertices": 6,
                    "max_vertices": 6,
                    "color": "#6B0454",
                    "alpha": 0.46,
                    "edge_radius": 0.04,
                    "show_center_bonds": True,
                    "center_bond_radius": 0.035,
                    "bevel_width": 0.032,
                    "inset_scale": 0.997,
                }
            }
            polys = find_coordination_polyhedra(
                d1["symbols"],
                d1["positions"],
                style=st_poly,
                cell_vecs=d1["cell"],
                pbc=d1["pbc"],
            )
            self.assertGreaterEqual(len(polys), 4)
            self.assertTrue(all(p["symbol"] == "Mn" for p in polys))
            self.assertTrue(all(p["show_center_bonds"] is True for p in polys))
            self.assertAlmostEqual(polys[0]["inset_scale"], 0.997)

            # 4. CLI flags & background/halo postprocess
            parser = build_parser()
            r_args = parser.parse_args([
                "render", str(ext), "--polyhedra", "auto", "--background", "#FAF9F7", "-o", str(tmp_path / "out.png")
            ])
            self.assertEqual(r_args.polyhedra, "auto")
            self.assertEqual(r_args.background, "#FAF9F7")
            g_args = parser.parse_args(["gui", str(ext), "--style", "studio", "--view", "v.json"])
            self.assertEqual(g_args.style, "studio")
            self.assertEqual(g_args.view, "v.json")

            out_png = tmp_path / "post_test.png"
            Image.new("RGBA", (120, 120), (0, 0, 0, 0)).save(out_png)
            ns = argparse.Namespace(view="iso", background="#F8FAFC", radius_scale=1.0, bonds="table", bond_color="bicolor", no_cell=True, fit_view=False, crop_z=None)
            _postprocess_rendered_png(out_png, sac_d, st_sac, ns)
            with Image.open(out_png) as post_im:
                arr_post = np.asarray(post_im)
                # Background composited cleanly to #F8FAFC and Co blue halo present inside frame
                self.assertEqual(post_im.getpixel((119, 119)), (248, 250, 252, 255))
                self.assertGreater(int((arr_post[:, :, 2].astype(int) - arr_post[:, :, 0].astype(int)).max()), 40)

            # 5. Real Blender check for PERSP view.json, AgX, extra_lights, polyhedra bevel & edges
            try:
                blender_exe = find_blender_executable()
            except FileNotFoundError:
                blender_exe = None
            if blender_exe is not None:
                repo_root = Path(__file__).resolve().parent.parent
                drv = tmp_path / "test_specimen_blender.py"
                drv.write_text(
                    "import bpy, sys\n"
                    f"sys.path.insert(0, {str(repo_root)!r})\n"
                    "from atmos_studio import scene_builder\n"
                    "st = {\n"
                    "  'symbols': ['Mn', 'O', 'O', 'O', 'O', 'O', 'O', 'Li'],\n"
                    "  'site_labels': ['Mn_4g', 'O_4i', 'O_4i', 'O_8j', 'O_8j', 'O_8j', 'O_8j', 'Li_4h'],\n"
                    "  'positions': [[0,0,0],[1.9,0,0],[-1.9,0,0],[0,1.9,0],[0,-1.9,0],[0,0,1.9],[0,0,-1.9],[3.2,0,0]],\n"
                    "  'cell': [[10,0,0],[0,10,0],[0,0,10]],\n"
                    "  'pbc': [False,False,False], 'has_cell': True, 'origin': [0,0,0],\n"
                    "  'polyhedra': [{'center': 0, 'symbol': 'Mn', 'color': '#6B0454', 'alpha': 0.46,\n"
                    "                 'vertices': [[1.9,0,0],[-1.9,0,0],[0,1.9,0],[0,-1.9,0],[0,0,1.9],[0,0,-1.9]],\n"
                    "                 'faces': [[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]],\n"
                    "                 'edges': [[0,2],[2,1],[1,3],[3,0],[0,4],[2,4],[1,4],[3,4],[0,5],[2,5],[1,5],[3,5]]}],\n"
                    "}\n"
                    "style = {\n"
                    "  'elements': {'site_colors': {'Li_4h': '#1263D1'}, 'site_radii': {'Li_4h': 0.50}, 'radii': {'Mn': 0.41, 'O': 0.33}},\n"
                    "  'bonds': {'enabled': False},\n"
                    "  'polyhedra': {'enabled': True, 'ior': 1.64, 'coat_weight': 0.78, 'bevel_width': 0.032, 'edge_radius': 0.04, 'show_center_bonds': True, 'inset_scale': 0.997},\n"
                    "  'lighting': {'sun': {'energy': 3.0}, 'fill': {'energy': 1000.0}, 'extra_lights': [\n"
                    "      {'name': 'EdgeStrip', 'type': 'AREA', 'energy': 2400.0, 'size': 4.0, 'size_y': 16.0, 'offset': [6.0, 12.0, 14.0], 'color': '#F8FAFC'},\n"
                    "      {'name': 'PinSpot', 'type': 'SPOT', 'energy': 1800.0, 'spot_size_deg': 20.0, 'spot_blend': 0.5, 'offset': [-2.0, 2.0, 11.0]}\n"
                    "  ]},\n"
                    "  'render': {'view_transform': 'AgX', 'look': 'AgX - Medium High Contrast', 'exposure': -0.05},\n"
                    "}\n"
                    "view = {'camera_type': 'PERSP', 'location': [15.0, -8.0, 6.0], 'rotation_quaternion': [0.58, 0.45, -0.35, -0.58], 'lens': 56.0, 'sensor_fit': 'VERTICAL', 'sensor_height': 36.0, 'dof_enabled': True, 'dof_focus_distance': 16.0, 'dof_fstop': 3.2, 'resolution': [800, 600]}\n"
                    "scene_builder.build_scene(st, style, view=view, reset_factory=True)\n"
                    "sc = bpy.context.scene\n"
                    "cam = sc.camera\n"
                    "assert cam.data.type == 'PERSP'\n"
                    "assert abs(cam.data.lens - 56.0) < 0.01\n"
                    "assert cam.data.sensor_fit == 'VERTICAL'\n"
                    "assert abs(cam.data.dof.aperture_fstop - 3.2) < 0.01\n"
                    "assert 'AgX' in sc.view_settings.view_transform or 'Filmic' in sc.view_settings.view_transform\n"
                    "assert bpy.data.objects.get('EdgeStrip') is not None\n"
                    "assert bpy.data.objects.get('PinSpot') is not None\n"
                    "p_obj = bpy.data.objects.get('poly_0')\n"
                    "assert p_obj is not None and any(m.type == 'BEVEL' for m in p_obj.modifiers)\n"
                    "assert any(o.name.startswith('poly_0_edge_') for o in bpy.data.objects)\n"
                    "assert any(o.name.startswith('poly_0_cb_') for o in bpy.data.objects)\n"
                    "print('SPECIMEN_BLENDER_OK')\n",
                    encoding="utf-8",
                )
                b_proc = subprocess.run(
                    [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(drv)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                self.assertIn("SPECIMEN_BLENDER_OK", b_proc.stdout)

    def test_vdw_radii_and_water_overlap(self) -> None:
        self.assertAlmostEqual(VDW_RADII["H"], 1.20)
        self.assertAlmostEqual(VDW_RADII["O"], 1.52)
        self.assertAlmostEqual(VDW_RADII["C"], 1.70)
        self.assertAlmostEqual(VDW_RADII["Cu"], 1.40)

        default_style = json.loads(resolve_style_path("default").read_text(encoding="utf-8"))
        self.assertAlmostEqual(resolve_element_radius("O", default_style), 0.55)
        self.assertAlmostEqual(resolve_element_radius("H", default_style), 0.30)

        vdw_style = json.loads(json.dumps(default_style))
        vdw_style["elements"]["radius_mode"] = "vdw"
        r_o = resolve_element_radius("O", vdw_style)
        r_h = resolve_element_radius("H", vdw_style)
        # Space-Filling uses published Cordero (2008) 1.0x close-packed atomic/covalent radii (0.45 A min for H)
        self.assertAlmostEqual(r_o, 0.66)
        self.assertAlmostEqual(r_h, 0.45)
        self.assertAlmostEqual(resolve_element_radius("Pt", vdw_style), 1.36)
        self.assertAlmostEqual(resolve_element_radius("Cu", vdw_style), 1.32)
        # Water O-H bond ~0.97 A still overlaps cleanly in Space-Filling mode
        self.assertGreater(r_o + r_h, 0.97)
        # Custom site/element vdw override works too
        vdw_style["elements"]["vdw_radii"] = {"H": 1.10}
        self.assertAlmostEqual(resolve_element_radius("H", vdw_style), 1.10)

    def test_dilab_homepage_specimen_packs_parse_and_build_viewport(self) -> None:
        from atmos_studio.viewport3d import ViewportScene

        spec_root = Path(__file__).resolve().parent.parent / "examples" / "dilab_specimens"
        packs = (
            ("01_li2mno3_c2m", "01_li2mno3_c2m.extxyz", "01_li2mno3_c2m.style.json", "01_li2mno3_c2m.view.json"),
            ("02_lips_synthesis_md", "02_lips_synthesis_md.extxyz", "02_lips_synthesis_md.style.json", "02_lips_synthesis_md.view.json"),
            ("03_con4_graphene_sac", "03_con4_graphene_sac.extxyz", "03_con4_graphene_sac.style.json", "03_con4_graphene_sac.view.json"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            for folder, ext_name, style_name, view_name in packs:
                p_dir = spec_root / folder
                ext_p = p_dir / ext_name
                st_p = p_dir / style_name
                vw_p = p_dir / view_name
                self.assertTrue(ext_p.is_file(), f"Missing specimen file: {ext_p}")
                self.assertTrue(st_p.is_file(), f"Missing specimen style: {st_p}")
                self.assertTrue(vw_p.is_file(), f"Missing specimen view: {vw_p}")

                neutral = convert_file(ext_p, tmp_p / f"{folder}.json")
                style = json.loads(st_p.read_text(encoding="utf-8"))
                view = json.loads(vw_p.read_text(encoding="utf-8"))
                vp = ViewportScene.from_neutral_dict(neutral, style=style)
                vp.apply_view_dict(view, aspect=1.0)
                self.assertGreater(len(vp.positions), 10)

    def test_install_skill_antigravity_claude_codex(self) -> None:
        from atmos_studio.cli import install_agent_skills

        parser = build_parser()
        args = parser.parse_args(["install-skill", "--target", "codex"])
        self.assertEqual(args.command, "install-skill")
        self.assertEqual(args.target, "codex")

        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            installed = install_agent_skills(target="all", home_dir=fake_home)
            self.assertGreaterEqual(len(installed), 6)

            ag_dir = fake_home / ".gemini" / "config" / "plugins" / "atmos-studio"
            self.assertTrue((ag_dir / "plugin.json").is_file())
            self.assertTrue((ag_dir / "skills" / "atmos" / "SKILL.md").is_file())
            self.assertTrue((ag_dir / "assets" / "logo.png").is_file())
            plug_meta = json.loads((ag_dir / "plugin.json").read_text(encoding="utf-8"))
            self.assertEqual(plug_meta["name"], "atmos-studio")
            self.assertEqual(plug_meta["logo"], "assets/logo.png")
            self.assertEqual(len(plug_meta["suggestedPrompts"]), 3)

            cl_md = fake_home / ".claude" / "skills" / "atmos" / "SKILL.md"
            self.assertTrue(cl_md.is_file())
            self.assertIn("atmos render", cl_md.read_text(encoding="utf-8"))

            cx_dir = fake_home / ".codex" / "skills" / "atmos"
            self.assertTrue((cx_dir / "SKILL.md").is_file())
            self.assertTrue((cx_dir / "agents" / "openai.yaml").is_file())

            custom_dest = Path(tmp) / "custom_skills"
            dest_paths = install_agent_skills(dest_dir=custom_dest)
            self.assertTrue((custom_dest / "atmos" / "SKILL.md").is_file())
            self.assertTrue((custom_dest / "atmos" / "REFERENCE.md").is_file())
            self.assertEqual(len(dest_paths), 3)

    def test_inspect_command_and_extended_render_cli_flags(self) -> None:
        import io
        from contextlib import redirect_stdout
        from atmos_studio.cli import cmd_inspect

        parser = build_parser()
        args = parser.parse_args([
            "render", "water_box.xyz",
            "--atom-style", "vdw",
            "--texture", "metallic",
            "--zoom", "1.6",
            "--orbit", "20", "-10",
            "--center-element", "O",
            "--focus-element", "O",
            "--dof-blur", "0.7",
            "--light-element", "O",
            "--light-color", "#38BDF8",
            "--light-power", "1.5",
            "--light-halo", "1.3",
            "-o", "out.png",
        ])
        self.assertEqual(args.atom_style, "vdw")
        self.assertEqual(args.texture, "metallic")
        self.assertAlmostEqual(args.zoom, 1.6)
        self.assertEqual(args.orbit, [20.0, -10.0])
        self.assertEqual(args.center_element, ["O"])
        self.assertEqual(args.focus_element, ["O"])
        self.assertAlmostEqual(args.dof_blur, 0.7)
        self.assertEqual(args.light_element, ["O"])
        self.assertEqual(args.light_color, "#38BDF8")
        self.assertAlmostEqual(args.light_power, 1.5)
        self.assertAlmostEqual(args.light_halo, 1.3)

        spec_ext = Path(__file__).resolve().parent.parent / "examples" / "dilab_specimens" / "01_li2mno3_c2m" / "01_li2mno3_c2m.extxyz"
        insp_args = parser.parse_args(["inspect", str(spec_ext), "--json"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cmd_inspect(insp_args)
        self.assertEqual(rc, 0)
        info = json.loads(buf.getvalue())
        self.assertGreater(info["atom_count"], 50)
        self.assertIn("Li_4h", info["unique_site_labels"])
        self.assertTrue(str(info["companion_style"]).endswith("01_li2mno3_c2m.style.json"))
        self.assertTrue(str(info["companion_view"]).endswith("01_li2mno3_c2m.view.json"))

    def test_per_atom_element_helpers_and_cli_override_flags(self) -> None:
        from atmos_studio.elements import (
            parse_atom_spec_assignments,
            resolve_atom_material_kwargs,
            resolve_atom_radius_for_style,
        )

        by_el, by_idx = parse_atom_spec_assignments(["Pt=#D0D0E0", "0,2-3=#FF5500"], num_atoms=5)
        self.assertEqual(by_el, {"Pt": "#D0D0E0"})
        self.assertEqual(by_idx, {0: "#FF5500", 2: "#FF5500", 3: "#FF5500"})

        st = {"material": {"roughness": 0.35, "by_element": {"Pt": "metallic"}}}
        pt_kw = resolve_atom_material_kwargs("Pt", st)
        self.assertGreater(pt_kw["metallic"], 0.7)
        ov_kw = resolve_atom_material_kwargs("Pt", st, atom_override="chalk")
        self.assertAlmostEqual(ov_kw["roughness"], 0.88)
        self.assertAlmostEqual(ov_kw["metallic"], 0.0)
        gl_kw = resolve_atom_material_kwargs("C", st, atom_override="glossy")
        self.assertAlmostEqual(gl_kw["roughness"], 0.08)
        self.assertGreater(gl_kw["coat_weight"], 0.5)

        r_vdw = resolve_atom_radius_for_style("O", {}, atom_style="vdw")
        r_bs = resolve_atom_radius_for_style("O", {}, atom_style="ball_stick")
        r_lic = resolve_atom_radius_for_style("O", {"bonds": {"radius": 0.14}}, atom_style="licorice")
        self.assertGreater(r_vdw, r_bs * 1.25)
        self.assertAlmostEqual(r_lic, 0.14)

        parser = build_parser()
        args = parser.parse_args([
            "render", "water.xyz", "--texture", "glossy",
            "--atom-color", "0=#FF0000", "--atom-material", "0=glossy", "--atom-style-override", "0,1=ball-and-stick",
        ])
        self.assertEqual(args.texture, "glossy")
        self.assertEqual(args.atom_color, ["0=#FF0000"])
        self.assertEqual(args.atom_material, ["0=glossy"])
        self.assertEqual(args.atom_style_override, ["0,1=ball-and-stick"])

    def test_cycles_device_isolation_metal_and_optix(self) -> None:
        import sys
        import types
        from unittest import mock

        class _Dev:
            def __init__(self, name: str, dev_type: str, use: bool = True) -> None:
                self.name = name
                self.type = dev_type
                self.use = use

        class _FakePrefs:
            def __init__(self, devs: list[_Dev]) -> None:
                self.compute_device_type = "NONE"
                self.devices = devs
                self.metalrt = "OFF"
                self.kernel_optimization_level = "OFF"
                self.refreshed = 0

            def refresh_devices(self) -> None:
                self.refreshed += 1

        class _FakeCycles:
            device = "CPU"
            samples = 64
            use_denoising = True
            denoising_prefilter = "ACCURATE"
            use_adaptive_sampling = False
            adaptive_threshold = 0.01
            max_bounces = 8
            diffuse_bounces = 4
            glossy_bounces = 4
            transmission_bounces = 8
            transparent_max_bounces = 16
            light_sampling_threshold = 0.01
            caustics_reflective = True
            caustics_refractive = True
            denoising_use_gpu = True

        class _FakeNodeTree:
            class _Nodes(dict):
                def new(self, kind: str) -> Any:
                    node = types.SimpleNamespace(
                        inputs={
                            "Color": types.SimpleNamespace(default_value=None),
                            "Strength": types.SimpleNamespace(default_value=0.0),
                        },
                        outputs={"Background": object()},
                    )
                    self[kind] = node
                    return node

            def __init__(self) -> None:
                self.nodes = self._Nodes()
                self.nodes["Background"] = self.nodes.new("Background")

        class _FakeWorld:
            name = "World"
            use_nodes = False

            def __init__(self) -> None:
                self.node_tree = _FakeNodeTree()

        class _FakeScene:
            def __init__(self) -> None:
                self.render = types.SimpleNamespace(
                    engine="CYCLES",
                    use_persistent_data=False,
                    film_transparent=False,
                    image_settings=types.SimpleNamespace(file_format="PNG", color_mode="RGBA", color_depth="8"),
                )
                self.cycles = _FakeCycles()
                self.view_settings = None
                self.world = _FakeWorld()

        fake_bpy = types.ModuleType("bpy")
        fake_mathutils = types.ModuleType("mathutils")
        fake_mathutils.Matrix = object  # type: ignore[attr-defined]
        fake_mathutils.Quaternion = object  # type: ignore[attr-defined]
        fake_mathutils.Vector = object  # type: ignore[attr-defined]

        # Test 1: macOS Apple Silicon (Metal prioritized, CPU explicitly disabled, CPU OIDN avoids MPS hang)
        devs_mac = [_Dev("Apple M2 Max", "METAL", use=True), _Dev("Apple M2 Max CPU", "CPU", use=True)]
        prefs_mac = _FakePrefs(devs_mac)
        scene_mac = _FakeScene()
        fake_bpy.context = types.SimpleNamespace(  # type: ignore[attr-defined]
            scene=scene_mac,
            preferences=types.SimpleNamespace(addons={"cycles": types.SimpleNamespace(preferences=prefs_mac)}),
        )
        fake_bpy.data = types.SimpleNamespace(worlds=types.SimpleNamespace(new=lambda n: _FakeWorld()))  # type: ignore[attr-defined]
        fake_bpy.types = types.SimpleNamespace(  # type: ignore[attr-defined]
            Material=object, bpy_prop=object, Collection=object, Mesh=object, Object=object, Scene=object,
        )

        with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}):
            sys.modules.pop("atmos_studio.scene_builder", None)
            import atmos_studio.scene_builder as sb

            with mock.patch.object(sb.sys, "platform", "darwin"):
                sb.configure_render_and_world(scene_mac, {"render": {"device_priority": ["OPTIX", "CUDA", "CPU"]}})

        self.assertGreaterEqual(prefs_mac.refreshed, 1)
        self.assertEqual(prefs_mac.compute_device_type, "METAL")
        self.assertEqual(prefs_mac.metalrt, "AUTO")
        self.assertEqual(prefs_mac.kernel_optimization_level, "FULL")
        self.assertTrue(devs_mac[0].use)
        self.assertFalse(devs_mac[1].use)
        self.assertEqual(scene_mac.cycles.device, "GPU")
        self.assertEqual(scene_mac.cycles.denoising_prefilter, "FAST")
        self.assertFalse(scene_mac.cycles.denoising_use_gpu)

        # Test 2: Windows/Linux OPTIX (CPU disabled, denoising_use_gpu=True)
        devs_win = [_Dev("RTX 5070 Ti", "OPTIX", use=True), _Dev("Ryzen 7", "CPU", use=True)]
        prefs_win = _FakePrefs(devs_win)
        scene_win = _FakeScene()
        fake_bpy.context = types.SimpleNamespace(  # type: ignore[attr-defined]
            scene=scene_win,
            preferences=types.SimpleNamespace(addons={"cycles": types.SimpleNamespace(preferences=prefs_win)}),
        )
        with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}):
            sys.modules.pop("atmos_studio.scene_builder", None)
            import atmos_studio.scene_builder as sb2

            with mock.patch.object(sb2.sys, "platform", "win32"):
                sb2.configure_render_and_world(scene_win, {"render": {"device_priority": ["OPTIX", "CUDA", "METAL", "CPU"]}})

        self.assertEqual(prefs_win.compute_device_type, "OPTIX")
        self.assertTrue(devs_win[0].use)
        self.assertFalse(devs_win[1].use)
        self.assertTrue(scene_win.cycles.denoising_use_gpu)
        sys.modules.pop("atmos_studio.scene_builder", None)

    def test_gui_main_dispatches_qt_without_importing_tkinter(self) -> None:
        import sys
        import types
        from unittest import mock
        from atmos_studio import cli as ab_cli

        called: list[tuple[Any, Any, Any]] = []
        fake_qt = types.ModuleType("atmos_studio.qt_gui")
        fake_qt.HAS_PYSIDE6 = True  # type: ignore[attr-defined]
        fake_qt.launch_qt_gui = lambda initial_input=None, initial_style=None, initial_view=None: (  # type: ignore[attr-defined]
            called.append((initial_input, initial_style, initial_view)) or 0
        )

        with mock.patch.dict(sys.modules, {"atmos_studio.qt_gui": fake_qt}):
            rc = ab_cli.gui_main(["mol.xyz", "--style", "studio", "--view", "cam.view.json"])
        self.assertEqual(rc, 0)
        self.assertEqual(called, [("mol.xyz", "studio", "cam.view.json")])
        self.assertNotIn("tkinter", sys.modules)

    def test_gui_missing_pyside6_guidance_and_tk_flag_rejection(self) -> None:
        import contextlib
        import io
        import sys
        import types
        from unittest import mock
        from atmos_studio import cli as ab_cli

        parser = ab_cli.build_parser()
        with self.assertRaises(SystemExit) as cm_tk_flag:
            parser.parse_args(["gui", "--tk"])
        self.assertEqual(cm_tk_flag.exception.code, 2)

        with self.assertRaises(SystemExit) as cm_backend_tk:
            parser.parse_args(["gui", "--backend", "tk"])
        self.assertEqual(cm_backend_tk.exception.code, 2)

        # Missing PySide6 via HAS_PYSIDE6=False and via ImportError in cmd_gui & gui_main
        fake_qt_missing = types.ModuleType("atmos_studio.qt_gui")
        fake_qt_missing.HAS_PYSIDE6 = False  # type: ignore[attr-defined]
        fake_qt_missing.launch_qt_gui = lambda **_kwargs: 0  # type: ignore[attr-defined]

        for patch_mod in ({"atmos_studio.qt_gui": fake_qt_missing}, {"atmos_studio.qt_gui": None}):
            with mock.patch.dict(sys.modules, patch_mod):
                buf_main = io.StringIO()
                with contextlib.redirect_stderr(buf_main):
                    rc_main = ab_cli.gui_main(["mol.xyz"])
                self.assertEqual(rc_main, 1)
                self.assertIn("pip install PySide6", buf_main.getvalue())
                self.assertIn('pip install "atmos-studio[qt]"', buf_main.getvalue())
                self.assertNotIn("Tkinter", buf_main.getvalue())

                buf_cmd = io.StringIO()
                args_cmd = parser.parse_args(["gui", "mol.xyz", "--backend", "qt"])
                with contextlib.redirect_stderr(buf_cmd):
                    rc_cmd = ab_cli.cmd_gui(args_cmd)
                self.assertEqual(rc_cmd, 1)
                self.assertIn("pip install PySide6", buf_cmd.getvalue())
                self.assertIn('pip install "atmos-studio[qt]"', buf_cmd.getvalue())
                self.assertNotIn("Tkinter", buf_cmd.getvalue())

        # Unexpected non-ImportError from launch_qt_gui must NOT be swallowed
        fake_qt_boom = types.ModuleType("atmos_studio.qt_gui")
        fake_qt_boom.HAS_PYSIDE6 = True  # type: ignore[attr-defined]

        def _boom(**_kwargs: Any) -> int:
            raise ValueError("unexpected GL init failure")

        fake_qt_boom.launch_qt_gui = _boom  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"atmos_studio.qt_gui": fake_qt_boom}):
            with self.assertRaisesRegex(ValueError, "unexpected GL init failure"):
                ab_cli.gui_main([])
            with self.assertRaisesRegex(ValueError, "unexpected GL init failure"):
                ab_cli.cmd_gui(parser.parse_args(["gui"]))

        # Frozen launch_studio.py generated by build_standalone_exe omits Tk & raises RuntimeError with PySide6 guidance
        captured_cmd: list[str] = []
        captured_entry_src: list[str] = []

        def _fake_pyinstaller_run(cmd: list[str], check: bool = False) -> None:
            captured_cmd.extend(cmd)
            entry_p = Path(cmd[-1])
            captured_entry_src.append(entry_p.read_text(encoding="utf-8"))
            dist_idx = cmd.index("--distpath") + 1
            built_exe = Path(cmd[dist_idx]) / "AtmosStudio" / "AtmosStudio.exe"
            built_exe.parent.mkdir(parents=True, exist_ok=True)
            built_exe.write_text("stub", encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch("atmos_studio.cli.ensure_app_icon", return_value=Path(tmp) / "icon.ico"),
                mock.patch("atmos_studio.cli.subprocess.run", side_effect=_fake_pyinstaller_run),
            ):
                ab_cli.build_standalone_exe(output_dir=Path(tmp), install_shortcuts=False)

        self.assertNotIn("atmos_studio.gui", captured_cmd)
        collect_pairs = [
            (captured_cmd[i], captured_cmd[i + 1])
            for i in range(len(captured_cmd) - 1)
            if captured_cmd[i] == "--collect-submodules"
        ]
        self.assertIn(("--collect-submodules", "atmos_studio.qt_gui"), collect_pairs)
        hidden_imports = {
            captured_cmd[i + 1]
            for i in range(len(captured_cmd) - 1)
            if captured_cmd[i] == "--hidden-import"
        }
        for mixin_mod in (
            "atmos_studio.qt_gui.window",
            "atmos_studio.qt_gui.ui_builders",
            "atmos_studio.qt_gui.scene_controller",
            "atmos_studio.qt_gui.render_controller",
            "atmos_studio.qt_gui.agent_controller",
            "atmos_studio.qt_gui.state_history",
        ):
            self.assertIn(mixin_mod, hidden_imports)
        self.assertEqual(len(captured_entry_src), 1)
        entry_src = captured_entry_src[0]
        self.assertNotIn("atmos_studio.gui", entry_src)
        self.assertNotIn("--tk", entry_src)
        self.assertNotIn("ATMOS_GUI_BACKEND", entry_src)

        ns: dict[str, Any] = {}
        exec(compile(entry_src, "launch_studio.py", "exec"), ns)
        with (
            mock.patch.object(sys, "argv", ["AtmosStudio.exe"]),
            mock.patch.dict(sys.modules, {"atmos_studio.qt_gui": fake_qt_missing}),
        ):
            buf_frozen = io.StringIO()
            with contextlib.redirect_stderr(buf_frozen):
                with self.assertRaises(RuntimeError) as cm_frozen:
                    ns["_boot"]()
            self.assertIn("pip install PySide6", str(cm_frozen.exception))
            self.assertIn('pip install "atmos-studio[qt]"', str(cm_frozen.exception))
            self.assertIn("pip install PySide6", buf_frozen.getvalue())

    def test_preview_worker_render_final_protocol(self) -> None:
        import io
        from atmos_studio.core.preview_worker import BlenderPreviewWorker

        class _FakeProc:
            def __init__(self) -> None:
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("Using Cycles backend: METAL (Apple M2 Max)\nPREVIEW_DONE 7 out.png\n")
                self.stderr = io.StringIO()

            def poll(self) -> None:
                return None

            def kill(self) -> None:
                pass

            def wait(self, timeout: float = 0) -> int:
                return 0

        worker = BlenderPreviewWorker(on_done=lambda *_a: None, on_error=lambda *_a: None)
        fake_proc = _FakeProc()
        worker._ensure_proc = lambda _exe: fake_proc  # type: ignore[method-assign]
        logs: list[str] = []
        rc = worker.render_final(
            {
                "seq": 7,
                "blender_exe": "blender",
                "structure": "s.json",
                "style": "st.json",
                "view": "iso",
                "resolution": [1400, 1400],
                "samples": 64,
                "out": "out.png",
            },
            on_log=logs.append,
        )
        self.assertEqual(rc, 0)
        sent = json.loads(fake_proc.stdin.getvalue().strip())
        self.assertEqual(sent["mode"], "final")
        self.assertEqual(sent["action"], "render")
        self.assertTrue(any("METAL" in line for line in logs))

    def test_hybrid_vdw_adsorbate_bonds_and_native_annotations_overlay(self) -> None:
        from PIL import Image
        from atmos_studio.cli import build_parser
        from atmos_studio.convert import read_structure_frames
        from atmos_studio.viewport3d import (
            ViewportScene,
            compute_annotation_visual,
            normalize_annotations_list,
            quat_to_axes,
            render_annotations_overlay,
        )

        # CLI parser accepts --measure and --tilt
        parser = build_parser()
        parsed = parser.parse_args(
            [
                "render",
                "dummy.vasp",
                "--measure",
                "92,100=d(Pt-C)",
                "92,100,101",
                "--tilt",
                "100,101:z=CO tilt",
            ]
        )
        self.assertEqual(parsed.measure, ["92,100=d(Pt-C)", "92,100,101"])
        self.assertEqual(parsed.tilt, ["100,101:z=CO tilt"])

        # Hybrid VdW slab + ball-and-stick adsorbate retains Pt-C & C-O while suppressing Pt-Pt bonds
        co_vasp = Path(__file__).resolve().parent.parent / "examples" / "co_on_pt111.vasp"
        self.assertTrue(co_vasp.is_file())
        payload = read_structure_frames(co_vasp)[0]
        payload["atom_styles"] = {"100": "ball-and-stick", "101": "ball-and-stick"}
        style_hybrid = {
            "elements": {"radius_mode": "vdw"},
            "bonds": {"enabled": True, "mode": "auto"},
            "annotations": [
                {"type": "distance", "indices": [92, 100], "label": "d(Pt-C)"},
                {"type": "angle", "indices": [92, 100, 101]},
                {"type": "tilt", "indices": [100, 101], "axis": "z"},
            ],
        }
        vp = ViewportScene.from_neutral_dict(payload, style=style_hybrid, bonds_mode="auto")
        pairs = {(min(int(i), int(j)), max(int(i), int(j))) for i, j in zip(vp.bond_i, vp.bond_j)}
        self.assertIn((92, 100), pairs)
        self.assertIn((100, 101), pairs)
        self.assertFalse(any(i < 100 and j < 100 for i, j in pairs))

        # Normalized annotations compute and draw non-empty pixels on Cycles/PNG canvas
        anns = normalize_annotations_list(style_hybrid["annotations"], len(vp.symbols))
        self.assertEqual(len(anns), 3)
        vp.fit_camera(quat=(1.0, 0.0, 0.0, 0.0), aspect=1.0)
        right_v, up_v, _ = quat_to_axes(vp.quat)
        px_per_a = 320.0 / max(1e-6, float(vp.ortho_scale))
        for idx_a, ann in enumerate(anns):
            vis = compute_annotation_visual(ann, vp, 160.0, 160.0, px_per_a, right_v, up_v)
            self.assertIsNotNone(vis)
            if idx_a == 0 and vis is not None:
                self.assertIn("d(Pt-C)", vis[2])
                self.assertIn("1.85 Å", vis[2])
        canvas = Image.new("RGBA", (320, 320), (0, 0, 0, 0))
        render_annotations_overlay(canvas, vp, 320, 320, dark_backdrop=True)
        self.assertGreater(sum(1 for px in canvas.getdata() if px[3] > 0), 50)

        # Dihedral annotation on non-collinear 4-atom geometry computes angle visual
        dih_payload = {
            "symbols": ["C", "C", "C", "C"],
            "positions": [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 1.5, 0.0], [2.5, 1.5, 1.0]],
            "has_cell": False,
        }
        vp_dih = ViewportScene.from_neutral_dict(
            dih_payload,
            style={"annotations": [{"type": "dihedral", "indices": [0, 1, 2, 3]}]},
        )
        vp_dih.fit_camera(quat=(1.0, 0.0, 0.0, 0.0), aspect=1.0)
        r_d, u_d, _ = quat_to_axes(vp_dih.quat)
        vis_d = compute_annotation_visual(
            vp_dih.annotations[0],
            vp_dih,
            160.0,
            160.0,
            320.0 / max(1e-6, float(vp_dih.ortho_scale)),
            r_d,
            u_d,
        )
        self.assertIsNotNone(vis_d)

    def test_cli_presets_lazy_convert_agx_and_600dpi_overlays(self) -> None:
        import subprocess
        import sys
        from PIL import Image
        import numpy as np

        from atmos_studio.cli import _parse_cli_resolution, build_parser, resolve_style_path
        from atmos_studio.viewport3d import (
            ViewportScene,
            render_annotations_overlay,
            render_colorbar_overlay,
            render_reference_axes_overlay,
            render_scale_bar_overlay,
        )

        # 1. Named presets and explicit WxH in _parse_cli_resolution and build_parser
        self.assertEqual(_parse_cli_resolution(["nature_1col"]), ((1051, 1051), 300))
        self.assertEqual(_parse_cli_resolution(["acs_2col"]), ((4200, 2400), 600))
        self.assertEqual(_parse_cli_resolution(["1400x1200"]), ((1400, 1200), None))
        self.assertEqual(_parse_cli_resolution(["1600", "900"]), ((1600, 900), None))
        with self.assertRaises(ValueError):
            _parse_cli_resolution(["not_a_preset"])
        p_preset = build_parser().parse_args(["render", "dummy.vasp", "--resolution", "acs_1col"])
        self.assertEqual(p_preset.resolution, [1950, 1950])
        self.assertEqual(getattr(p_preset, "_inferred_dpi", None), 600)

        # 2. Lazy ASE import in atmos_studio.convert
        proc = subprocess.run(
            [sys.executable, "-c", "import sys, atmos_studio.convert; assert 'ase' not in sys.modules"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

        # 3. AgX enabled in studio and ball_and_stick styles
        for sname in ("studio", "ball_and_stick"):
            st = json.loads(resolve_style_path(sname).read_text(encoding="utf-8"))
            self.assertEqual(st.get("render", {}).get("view_transform"), "AgX")

        # 4. 600-DPI overlay scaling removes tight pixel caps
        big = Image.new("RGBA", (2400, 2400), (20, 24, 30, 255))
        _, _, hit_r = render_reference_axes_overlay(big, (1.0, 0.0, 0.0, 0.0), dark_backdrop=True)
        self.assertGreater(hit_r, 120.0)
        render_scale_bar_overlay(big, 12.0, 2400, 2400, dark_backdrop=True)
        render_colorbar_overlay(big, "viridis", 0.0, 10.0, dark_backdrop=True)

        vp = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Pt", "C", "O"],
                "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.9], [0.0, 0.0, 3.05]],
                "has_cell": False,
            },
            style={"annotations": [{"type": "distance", "indices": [0, 1], "label": "d"}]},
        )
        vp.fit_camera(quat=(1.0, 0.0, 0.0, 0.0), aspect=1.0)
        ann_720 = Image.new("RGBA", (720, 720), (0, 0, 0, 0))
        render_annotations_overlay(ann_720, vp, 720, 720, dark_backdrop=True)
        ys_720 = np.where(np.asarray(ann_720)[:, :, 3] > 0)[0]
        h_720 = int(ys_720.max() - ys_720.min())

        ann_only = Image.new("RGBA", (2400, 2400), (0, 0, 0, 0))
        render_annotations_overlay(ann_only, vp, 2400, 2400, dark_backdrop=True)
        alpha_ys = np.where(np.asarray(ann_only)[:, :, 3] > 0)[0]
        self.assertGreater(len(alpha_ys), 0)
        h_2400 = int(alpha_ys.max() - alpha_ys.min())
        # Proportional overlay at 2400px tall scales well above the 720px baseline (old code capped at 20px)
        self.assertGreaterEqual(h_2400, 70)
        self.assertGreaterEqual(h_2400, int(h_720 * 2.2))

    def test_bonds_numpy_vs_ckdtree_polyhedra_palettes_persp_and_captions(self) -> None:
        from PIL import Image
        import numpy as np

        from atmos_studio.cli import build_parser
        from atmos_studio.elements import resolve_element_color
        from atmos_studio.viewport3d import (
            ViewportScene,
            _convex_hull_3d_triangles,
            _find_bonds,
            _find_bonds_numpy,
            find_coordination_polyhedra,
            render_annotations_overlay,
        )

        # 1. Exact bond-pair parity between cKDTree path and pure-NumPy cell-list on 500-atom lattice
        rng = np.random.default_rng(42)
        grid = np.mgrid[0:5, 0:5, 0:5].reshape(3, -1).T * 2.55
        pts = np.vstack([grid, grid + np.array([1.275, 1.275, 0.0]), grid + np.array([0.0, 1.275, 1.275]), grid + np.array([1.275, 0.0, 1.275])])
        pts = pts + rng.normal(0.0, 0.05, size=pts.shape)
        syms = ["Cu" if i % 4 else "O" for i in range(len(pts))]
        bond_cfg = {"enabled": True, "mode": "auto", "covalent_tolerance": 1.2}
        bi_kdt, bj_kdt = _find_bonds(syms, pts, bond_cfg, ghost_start_index=450)

        e_sorted = sorted(set(syms))
        e_map = {e: idx for idx, e in enumerate(e_sorted)}
        from atmos_studio.elements import COVALENT_RADII

        cut_sq = np.zeros((len(e_sorted), len(e_sorted)), dtype=np.float64)
        for i_e, ei in enumerate(e_sorted):
            for j_e, ej in enumerate(e_sorted):
                cut_sq[i_e, j_e] = ((COVALENT_RADII[ei] + COVALENT_RADII[ej]) * 1.2) ** 2
        e_ids = np.asarray([e_map[s] for s in syms], dtype=np.int32)
        bi_np, bj_np = _find_bonds_numpy(e_ids, pts, cut_sq, float(np.sqrt(np.max(cut_sq))), ghost_start_index=450)
        self.assertGreater(len(bi_kdt), 500)
        self.assertTrue(np.array_equal(bi_kdt, bi_np))
        self.assertTrue(np.array_equal(bj_kdt, bj_np))

        # 2. Vectorized polyhedra convex hull preserves clean planar faces (no diagonal edge inside square plane)
        oct_pts = np.array(
            [[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0]],
            dtype=np.float64,
        )
        faces, edges = _convex_hull_3d_triangles(oct_pts)
        self.assertEqual(len(faces), 8)
        self.assertEqual(len(edges), 12)
        polys = find_coordination_polyhedra(
            ["Ti"] + ["O"] * 6,
            np.vstack([np.zeros((1, 3)), oct_pts]),
            style={"polyhedra": {"enabled": True, "cutoff": 2.3}},
        )
        self.assertEqual(len(polys), 1)

        # 3. Colorblind-safe palettes & CLI flags
        self.assertEqual(resolve_element_color("N", {"elements": {"color_palette": "okabe_ito"}}), "#0072B2")
        self.assertEqual(resolve_element_color("O", {"elements": {"color_palette": "tol_muted"}}), "#CC6677")
        parsed = build_parser().parse_args(
            ["render", "dummy.vasp", "--palette", "okabe_ito", "--caption", "0=Active site@top-right"]
        )
        self.assertEqual(parsed.palette, "okabe_ito")
        self.assertEqual(parsed.caption, ["0=Active site@top-right"])

        # 4. PERSP project_point_px works with camera_location=None + multi-line caption rendering
        vp = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Pt", "C", "O"],
                "positions": [[0.2, 5.0, 0.0], [9.8, 5.0, 0.0], [9.8, 5.0, 1.15]],
                "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 12.0]],
                "pbc": [True, True, True],
                "has_cell": True,
            },
            style={
                "annotations": [
                    {"type": "distance", "indices": [0, 1]},
                    {"type": "caption", "indices": [1, 2], "text": "CO bridge\nactive site", "pos": "top-right"},
                ]
            },
        )
        vp.camera_type = "PERSP"
        vp.camera_location = None
        vp.fit_camera(quat=(1.0, 0.0, 0.0, 0.0), aspect=1.0)
        self.assertIsNotNone(vp.project_point_px(vp.positions[1], 1000.0, 1000.0, 1000, 1000))
        canvas = Image.new("RGBA", (1000, 1000), (0, 0, 0, 0))
        render_annotations_overlay(canvas, vp, 1000, 1000, dark_backdrop=True)
        self.assertGreater(int(np.count_nonzero(np.asarray(canvas)[:, :, 3] > 0)), 300)

    def test_bicolor_bond_instances(self) -> None:
        from atmos_studio.viewport3d import ViewportScene

        vp = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Pt", "C", "O"],
                "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.85], [0.0, 0.0, 3.00]],
                "has_cell": False,
                "bonds": [[0, 1], [1, 2]],
            },
            style={"bonds": {"enabled": True, "mode": "auto", "color_mode": "bicolor", "bicolor_split": "surface"}},
            bonds_mode="auto",
            bond_color="bicolor",
        )
        legacy = vp._get_trimmed_bond_segments()
        unified = vp._get_bond_instances()
        # Unified shader emits 1 instance per bond (2 total) vs 2 trimmed halves per bicolor bond (4 total)
        self.assertEqual(len(legacy[0]), 4)
        self.assertEqual(len(unified[0]), 2)
        p0, p1, ia, ib, rads, cols_a, cols_b, split_t = unified
        self.assertEqual(len(rads), 2)
        self.assertNotEqual(cols_a[0], cols_b[0])
        self.assertTrue(all(0.05 <= float(s) <= 0.95 for s in split_t))

        vp.bond_color_mode = "single"
        vp.single_bond_color = "#64748B"
        unified_s = vp._get_bond_instances()
        self.assertEqual(unified_s[5], ["#64748B", "#64748B"])
        self.assertEqual(unified_s[6], ["#64748B", "#64748B"])

    def test_arcs_offset_legend_declutter_vectors_and_cli(self) -> None:
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        from PIL import Image

        from atmos_studio.cli import build_parser
        from atmos_studio.convert import atoms_to_neutral_dict, transform_neutral_dict
        from atmos_studio.core.agent_client import translate_cli_to_actions
        from atmos_studio.viewport3d import (
            ViewportScene,
            compute_annotation_arc_points,
            compute_annotation_visual,
            compute_vector_arrows,
            render_annotations_overlay,
            render_atom_labels_and_selection_overlay,
            render_legend_overlay,
        )

        # 1. ASE forces & scalar magmoms survive repeat & supercell transformation
        mol = Atoms(
            symbols=["Fe", "O", "C"],
            positions=[[2.0, 2.0, 2.0], [2.0, 2.0, 4.0], [3.5, 2.0, 4.0]],
            cell=[8.0, 8.0, 8.0],
            pbc=True,
        )
        mol.set_initial_magnetic_moments([2.4, -0.3, 0.0])
        mol.calc = SinglePointCalculator(mol, forces=[[0.0, 0.0, 1.2], [0.5, 0.0, -0.5], [0.0, 0.2, 0.0]])
        mol.get_forces()
        neutral = atoms_to_neutral_dict(mol, replicate=(2, 1, 1))
        self.assertEqual(len(neutral["forces"]), 6)
        self.assertEqual(len(neutral["magmoms"]), 6)
        self.assertEqual(neutral["magmoms"][0], [0.0, 0.0, 2.4])
        rep = transform_neutral_dict(neutral, replicate=(1, 2, 1))
        self.assertEqual(len(rep["forces"]), 12)
        self.assertEqual(len(rep["magmoms"]), 12)

        # 2. Vector arrows + curved angle/tilt arcs + offset_frac + legend + label decluttering + alpha==0 picking
        vp = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Fe", "O", "C"],
                "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [1.2, 0.0, 2.0]],
                "has_cell": False,
                "bonds": [[0, 1], [1, 2]],
                "forces": [[0.0, 0.0, 1.5], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                "alphas": [1.0, 1.0, 0.0],
            },
            style={
                "overlays": {"legend": True, "depth_fog": True},
                "vectors": {"mode": "forces", "scale": 1.2},
                "annotations": [
                    {"type": "angle", "indices": [0, 1, 2], "offset_frac": [0.1, -0.05]},
                    {"type": "tilt", "indices": [1, 2], "axis": "z"},
                ],
            },
        )
        vp.fit_camera(aspect=1.0)
        self.assertTrue(vp.show_legend)
        self.assertTrue(vp.depth_fog)
        self.assertEqual(vp.vector_mode, "forces")
        self.assertAlmostEqual(vp.vector_scale, 1.2)
        starts, ends, bases = compute_vector_arrows(vp.positions, vp.vectors, scale=vp.vector_scale)
        self.assertEqual(len(starts), 2)
        self.assertEqual(len(ends), 2)
        self.assertEqual(len(bases), 2)

        # Pick skips sliced/hidden atom (index 2 has alpha=0.0)
        px_c = vp.project_point_px(vp.positions[2], 600.0, 600.0, 600, 600)
        self.assertIsNotNone(px_c)
        assert px_c is not None
        picked = vp.pick_atom_at(px_c[0] / 600.0, px_c[1] / 600.0, 600, 600, frame_w_px=600.0, frame_h_px=600.0)
        self.assertNotEqual(picked, 2)

        # Curved arc points + offset_frac shifting
        from atmos_studio.viewport3d import quat_to_axes

        right, up, _ = quat_to_axes(vp.quat)
        px_per_a = 600.0 / max(1e-3, vp.ortho_scale)
        ann_base = dict(vp.annotations[0], offset_frac=[0.0, 0.0])
        vis0 = compute_annotation_visual(ann_base, vp, 300.0, 300.0, px_per_a, right, up, fw=600.0, fh=600.0, res_w=600, res_h=600)
        vis1 = compute_annotation_visual(vp.annotations[0], vp, 300.0, 300.0, px_per_a, right, up, fw=600.0, fh=600.0, res_w=600, res_h=600)
        self.assertIsNotNone(vis0)
        self.assertIsNotNone(vis1)
        assert vis0 is not None and vis1 is not None
        self.assertGreater(abs(vis1[1][0] - vis0[1][0]), 20.0)
        arc_pts = compute_annotation_arc_points(vp.annotations[0], vp, 300.0, 300.0, px_per_a, right, up, fw=600.0, fh=600.0, res_w=600, res_h=600)
        self.assertGreaterEqual(len(arc_pts), 5)

        img = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
        render_atom_labels_and_selection_overlay(img, vp, 600, 600, draw_labels=True, draw_selection=False)
        render_annotations_overlay(img, vp, 600, 600, dark_backdrop=True)
        render_legend_overlay(img, vp, 600, 600, dark_backdrop=True)
        alpha_arr = np.asarray(img)[:, :, 3]
        self.assertGreater(int(np.count_nonzero(alpha_arr > 0)), 400)
        # Translucent frosted-glass legend card should leave semi-transparent backdrop pixels alongside solid orbs/text
        self.assertTrue(bool(np.any((alpha_arr >= 120) & (alpha_arr <= 200))))
        self.assertTrue(bool(np.any(alpha_arr >= 230)))

        # Sequential per-atom CIF site labels (Cu1..Cu20) with shared color collapse to element symbol,
        # while multi-color site labels (Li_4g / Li_2c) stay distinct.
        from atmos_studio.viewport3d import collect_legend_entries

        vp_seq = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Cu"] * 20,
                "positions": [[float(i), 0.0, 0.0] for i in range(20)],
                "has_cell": False,
                "site_labels": [f"Cu{i + 1}" for i in range(20)],
            },
            style={},
        )
        self.assertEqual([(lbl, cnt) for lbl, _c, cnt in collect_legend_entries(vp_seq)], [("Cu", 20)])

        vp_sites = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Li", "Li", "Li", "Li", "Li", "Li"],
                "positions": [[float(i), 0.0, 0.0] for i in range(6)],
                "has_cell": False,
                "site_labels": ["Li_4g", "Li_4g", "Li_4g", "Li_4g", "Li_2c", "Li_2c"],
            },
            style={"elements": {"site_colors": {"Li_4g": "#4F46E5", "Li_2c": "#EC4899"}}},
        )
        self.assertEqual(
            [(lbl, cnt) for lbl, _c, cnt in collect_legend_entries(vp_sites)],
            [("Li_4g", 4), ("Li_2c", 2)],
        )

        # Custom legend_pos moves card to requested corner instead of fixed top-left
        img_br = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
        render_legend_overlay(img_br, vp, 600, 600, dark_backdrop=True, legend_pos=(0.72, 0.72))
        a_br = np.asarray(img_br)[:, :, 3]
        self.assertEqual(int(np.count_nonzero(a_br[:200, :200] > 0)), 0)
        self.assertGreater(int(np.count_nonzero(a_br[350:, 350:] > 0)), 400)

        # 3. CLI & AI Copilot flags
        parser = build_parser()
        parsed = parser.parse_args(["render", "in.cif", "--legend", "--depth-fog", "--vectors", "forces", "--vector-scale", "1.4"])
        self.assertTrue(parsed.legend)
        self.assertTrue(parsed.depth_fog)
        self.assertEqual(parsed.vectors, "forces")
        self.assertAlmostEqual(parsed.vector_scale, 1.4)
        acts = translate_cli_to_actions("atmos render --legend --depth-fog --vectors magmoms --vector-scale 1.5")
        self.assertTrue(any(a.get("action") == "set_display" and a.get("show_legend") is True for a in acts))
        self.assertTrue(any(a.get("action") == "set_display" and a.get("depth_fog") is True for a in acts))
        self.assertTrue(any(a.get("action") == "set_display" and a.get("vectors") == "magmoms" for a in acts))

        from atmos_studio.cli import _collect_bundled_example_entries

        ex_root = Path(__file__).resolve().parents[1] / "examples"
        bundled = _collect_bundled_example_entries(ex_root, sep=";")
        self.assertTrue(any("05_neb_diffusion_5frames.xyz;examples" in row for row in bundled))
        self.assertTrue(any("04_perovskite_BaTiO3_2x2x2.cif;examples" in row for row in bundled))
        self.assertTrue(any("01_li2mno3_c2m.extxyz;examples/dilab_specimens/01_li2mno3_c2m" in row for row in bundled))

    def test_vectorized_bond_equivalence_and_setattr(self) -> None:
        from atmos_studio.viewport3d import ViewportScene, _hex_to_rgb01

        struct = {
            "symbols": ["Pt", "C", "O", "C", "C", "Co", "N"],
            "positions": [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.85],
                [0.0, 0.0, 3.00],
                [3.0, 0.0, 0.0],
                [4.4, 0.0, 0.0],
                [8.0, 0.0, 0.0],
                [9.9, 0.0, 0.0],
            ],
            "has_cell": False,
            "bonds": [[0, 1], [1, 2], [3, 4], [5, 6]],
            "site_labels": ["Pt_s", "", "", "", "", "Co_cat", ""],
            "atom_colors": {1: "#22C55E", 4: "#EAB308"},
            "atom_materials": {0: {"metallic": 0.9, "roughness": 0.15}},
            "atom_styles": {2: "vdw"},
            "radius_scales": [1.1, 1.0, 0.9, 1.0, 1.0, 1.2, 1.0],
        }
        style = {
            "elements": {
                "site_colors": {"Co_cat": "#050B8F"},
                "site_radii": {"Co_cat": 0.72},
            },
            "bonds": {
                "enabled": True,
                "mode": "table",
                "color_mode": "bicolor",
                "bicolor_split": "surface",
                "radius": 0.11,
                "color": "#64748B",
                "cutoffs": {"Pt-C": 2.2, "C-O": 1.6, "C-C": 1.6, "Co-N": 2.2},
                "pair_radii": {"Pt-C": 0.14, "Co-N": 0.095},
                "single_color_pairs": {"C-C": "", "Co-N": "#AA2244"},
            },
        }
        for split_mode in ("surface", "center"):
            st_cur = dict(style)
            st_cur["bonds"] = dict(style["bonds"], bicolor_split=split_mode)
            vp = ViewportScene.from_neutral_dict(struct, st_cur, bonds_mode="table", bond_color="bicolor")
            p0, p1, ia, ib, rads, cols_a, cols_b, split_t = vp._get_bond_instances(as_rgb=False)
            p0_f, p1_f, ia_f, ib_f, rads_f, rgb_a, rgb_b, split_t_f = vp._get_bond_instances_f32()
            self.assertEqual(len(ia), 4)

            np.testing.assert_allclose(p0, p0_f)
            np.testing.assert_allclose(p1, p1_f)
            np.testing.assert_array_equal(ia, ia_f)
            np.testing.assert_array_equal(ib, ib_f)
            np.testing.assert_allclose(rads, rads_f)
            np.testing.assert_allclose(split_t, split_t_f)

            # Verify against exact scalar reference formula
            for m in range(len(ia)):
                a_i, b_i = int(ia[m]), int(ib[m])
                ea, eb = vp.symbols[a_i], vp.symbols[b_i]
                self.assertAlmostEqual(float(rads[m]), float(vp.pair_radii.get((ea, eb), vp.bond_radius)), places=6)
                dv = vp.positions[b_i] - vp.positions[a_i]
                dist = float(np.linalg.norm(dv))
                ti = min(0.55 * float(vp.radii[a_i]), dist * 0.45)
                tj = min(0.55 * float(vp.radii[b_i]), dist * 0.45)
                seg_len = max(1e-6, dist - ti - tj)
                if (ea, eb) in vp.single_color_pairs:
                    exp_col = vp.single_pair_colors.get((ea, eb))
                    if not exp_col:
                        exp_col = vp.colors[a_i] if (ea == eb and vp.colors[a_i] == vp.colors[b_i]) else vp.single_bond_color
                    self.assertEqual(cols_a[m], exp_col)
                    self.assertEqual(cols_b[m], exp_col)
                    self.assertAlmostEqual(float(split_t[m]), 0.5, places=6)
                else:
                    self.assertEqual(cols_a[m], vp.colors[a_i])
                    self.assertEqual(cols_b[m], vp.colors[b_i])
                    if split_mode == "surface":
                        dm = max(1e-6, dist)
                        t_atom = max(0.22, min(0.78, (dm + float(vp.radii[a_i]) - float(vp.radii[b_i])) / (2.0 * dm)))
                    else:
                        t_atom = 0.5
                    exp_split = max(0.05, min(0.95, (dist * t_atom - ti) / seg_len))
                    self.assertAlmostEqual(float(split_t[m]), exp_split, places=6)
                np.testing.assert_allclose(rgb_a[m], _hex_to_rgb01(cols_a[m]), atol=1e-6)
                np.testing.assert_allclose(rgb_b[m], _hex_to_rgb01(cols_b[m]), atol=1e-6)

        # __setattr__ version bumping & cache invalidation on radii and colors
        vp_mut = ViewportScene.from_neutral_dict(struct, style, bonds_mode="table", bond_color="bicolor")
        r_ver0 = vp_mut._radii_ver
        c_ver0 = vp_mut._colors_ver
        u0 = vp_mut._get_bond_instances_f32()
        t0 = vp_mut._get_trimmed_bond_segments()
        vp_mut.radii = vp_mut.radii * 0.5
        self.assertEqual(vp_mut._radii_ver, r_ver0 + 1)
        self.assertIsNone(vp_mut._unified_bond_cache_key)
        self.assertIsNone(vp_mut._bond_cache_key)
        u1 = vp_mut._get_bond_instances_f32()
        t1 = vp_mut._get_trimmed_bond_segments()
        self.assertFalse(np.allclose(u0[0], u1[0]))
        self.assertFalse(np.allclose(t0[0], t1[0]))

        vp_mut.colors = ["#112233"] * len(vp_mut.symbols)
        self.assertEqual(vp_mut._colors_ver, c_ver0 + 1)
        u2 = vp_mut._get_bond_instances_f32()
        np.testing.assert_allclose(u2[5][0], _hex_to_rgb01("#112233"), atol=1e-6)

        # Mixed-case equivalent hex colors in single_color_pairs must agree between as_rgb=False and as_rgb=True
        vp_hex = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Pt", "Pt", "Pt"],
                "positions": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [5.0, 0.0, 0.0]],
                "has_cell": False,
                "bonds": [[0, 1], [1, 2]],
                "atom_colors": {0: "#ff0000", 1: "#FF0000", 2: "#00FF00"},
            },
            style={
                "bonds": {
                    "enabled": True,
                    "mode": "table",
                    "color_mode": "bicolor",
                    "color": "#9CA3AF",
                    "cutoffs": {"Pt-Pt": 3.0},
                    "single_color_pairs": {"Pt-Pt": ""},
                }
            },
        )
        _, _, _, _, _, cols_a_hex, cols_b_hex, _ = vp_hex._get_bond_instances(as_rgb=False)
        _, _, _, _, _, rgb_a_hex, rgb_b_hex, _ = vp_hex._get_bond_instances(as_rgb=True)
        self.assertEqual(cols_a_hex[0].upper(), "#FF0000")
        self.assertEqual(cols_b_hex[0].upper(), "#FF0000")
        self.assertEqual(cols_a_hex[1].upper(), "#9CA3AF")
        self.assertEqual(cols_b_hex[1].upper(), "#9CA3AF")
        np.testing.assert_allclose(rgb_a_hex[0], _hex_to_rgb01(cols_a_hex[0]), atol=1e-6)
        np.testing.assert_allclose(rgb_b_hex[0], _hex_to_rgb01(cols_b_hex[0]), atol=1e-6)
        np.testing.assert_allclose(rgb_a_hex[1], _hex_to_rgb01(cols_a_hex[1]), atol=1e-6)
        np.testing.assert_allclose(rgb_b_hex[1], _hex_to_rgb01(cols_b_hex[1]), atol=1e-6)

    def test_update_frame_positions(self) -> None:
        from atmos_studio.viewport3d import ViewportScene

        vp = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Cu", "Cu"],
                "positions": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]],
                "cell": [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]],
                "has_cell": True,
            },
            style={"bonds": {"enabled": True, "mode": "auto"}},
        )
        self.assertEqual(len(vp.bond_i), 1)
        rgb_id = id(vp.atom_rgb_f32)
        c_ver = vp._colors_ver
        r_ver = vp._radii_ver
        p_ver = vp._pos_ver
        q_before = vp.quat

        vp.update_frame_positions([[0.0, 0.0, 0.0], [4.5, 0.0, 0.0]], new_cell=[[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]], rebond=False)
        self.assertEqual(vp._pos_ver, p_ver + 1)
        self.assertEqual(vp._colors_ver, c_ver)
        self.assertEqual(vp._radii_ver, r_ver)
        self.assertEqual(id(vp.atom_rgb_f32), rgb_id)
        self.assertEqual(vp.quat, q_before)
        self.assertEqual(len(vp.bond_i), 1)
        self.assertAlmostEqual(float(np.max(vp.cell_edges[:, :, 0])), 6.0)

        vp.update_frame_positions([[0.0, 0.0, 0.0], [4.5, 0.0, 0.0]], rebond=True)
        self.assertEqual(len(vp.bond_i), 0)

        with self.assertRaises(ValueError):
            vp.update_frame_positions([[0.0, 0.0, 0.0]], rebond=False)
        with self.assertRaises(ValueError):
            vp.update_frame_positions(np.zeros((3, 2)), rebond=False)
        with self.assertRaises(ValueError):
            vp.update_frame_positions([[0.0, 0.0, 0.0], [4.5, 0.0, 0.0]], new_cell=np.zeros((3, 2)), rebond=False)

    def test_vesta_fractional_periodic_boundary_replication(self) -> None:
        """VESTA-style fractional replicate & min..max periodic boundary across convert, CLI, isosurfaces, agent, and GUI."""
        from ase.build import bulk
        from atmos_studio.convert import atoms_to_neutral_dict, convert_file, transform_neutral_dict
        from atmos_studio.core import (
            GuiRenderConfig,
            build_render_cli_args,
            decode_isosurface_mesh_payload,
            encode_isosurface_mesh_payload,
            tile_isosurface_meshes,
            validate_gui_config,
        )
        from atmos_studio.core.agent_client import translate_cli_to_actions, validate_ai_actions_payload

        cu = bulk("Cu", "fcc", a=3.6, cubic=True)  # 4 atoms: (0,0,0), (0,0.5,0.5), (0.5,0,0.5), (0.5,0.5,0)
        base = atoms_to_neutral_dict(cu, replicate=(1, 1, 1))
        base["site_labels"] = ["corner", "face_yz", "face_xz", "face_xy"]
        base["forces"] = [[0.1, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 0.3], [0.4, 0.0, 0.0]]
        base["atom_colors"] = {"0": "#2B8C9E"}

        # 1. Exact integer supercell stays identical (16 atoms, scaled 2a x 2b x 1c cell, pbc preserved)
        rep_int = transform_neutral_dict(base, replicate=(2, 2, 1))
        self.assertEqual(len(rep_int["symbols"]), 16)
        self.assertAlmostEqual(rep_int["cell"][0][0], 7.2, places=6)
        self.assertEqual(rep_int["pbc"], [True, True, True])

        # 2. VESTA [-0.1..1.1]^3 on cubic FCC -> exact 14 atoms (8 corners + 6 face centers), unit cell preserved
        rep_vesta = transform_neutral_dict(base, boundary=(-0.1, 1.1, -0.1, 1.1, -0.1, 1.1))
        self.assertEqual(len(rep_vesta["symbols"]), 14)
        self.assertAlmostEqual(rep_vesta["cell"][0][0], 3.6, places=6)
        self.assertEqual(rep_vesta["pbc"], [False, False, False])
        self.assertEqual(rep_vesta["site_labels"].count("corner"), 8)
        self.assertEqual(len(rep_vesta["forces"]), 14)
        self.assertEqual(len(rep_vesta["atom_colors"]), 8)

        # 3. Fractional replicate (1.5, 1.0, 1.0) & sub-cell (0.5, 1.0, 1.0) via atoms_to_neutral_dict
        rep_frac = atoms_to_neutral_dict(cu, replicate=(1.5, 1.0, 1.0))
        # (0,0,0) -> x=0, 1; (0,0.5,0.5) -> x=0, 1; (0.5,0,0.5) -> x=0.5, 1.5; (0.5,0.5,0) -> x=0.5, 1.5 => 8 atoms
        self.assertEqual(len(rep_frac["symbols"]), 8)
        self.assertAlmostEqual(rep_frac["cell"][0][0], 3.6, places=6)
        self.assertEqual(rep_frac["pbc"], [False, True, True])

        rep_sub = atoms_to_neutral_dict(cu, replicate=(0.4, 1.0, 1.0))
        self.assertEqual(len(rep_sub["symbols"]), 2)  # only x=0.0 atoms

        # 4. Fractional isosurface mesh tiling + clipping
        tri_mesh = encode_isosurface_mesh_payload(
            {
                "vertices": np.array([[0.2, 0.5, 0.5], [0.4, 0.5, 0.5], [0.3, 0.7, 0.5]], dtype=np.float32) * 3.6,
                "normals": np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32),
                "faces": np.array([[0, 1, 2]], dtype=np.uint32),
                "isovalue": 0.01,
                "sign": 1,
                "color": "#2B8C9E",
                "alpha": 0.5,
            }
        )
        tiled = tile_isosurface_meshes([tri_mesh], np.diag([3.6, 3.6, 3.6]), boundary=((0.0, 1.5), (0.0, 1.0), (0.0, 1.0)))
        self.assertEqual(len(tiled), 1)
        dec = decode_isosurface_mesh_payload(tiled[0])
        self.assertEqual(dec["faces"].shape[0], 2)  # both x=0.3 and x=1.3 centroids lie in [0, 1.5]

        # 5. CLI args, config validation, and agent CLI translation
        with tempfile.TemporaryDirectory() as td:
            in_json = Path(td) / "cu.json"
            out_json = Path(td) / "cu_frac.json"
            in_json.write_text(json.dumps(base), encoding="utf-8")
            res = convert_file(in_json, out_json, replicate=(1.5, 1.0, 1.0))
            self.assertEqual(len(res["symbols"]), 8)

            cfg = GuiRenderConfig(input_path=str(in_json), replicate=(1.5, 1.5, 1.0), boundary=(-0.1, 1.1, 0.0, 1.5, 0.0, 1.0))
            validate_gui_config(cfg)
            cli_args = build_render_cli_args(cfg)
            self.assertIn("--boundary", cli_args)
            self.assertIn("1.5", cli_args)

        acts = translate_cli_to_actions("atmos render x.cif --replicate 1.5 1.5 1 --boundary -0.1 1.1 -0.1 1.1 0 1")
        validate_ai_actions_payload(acts)
        cam = [a for a in acts if a.get("action") == "set_camera"][0]
        self.assertEqual(cam["replicate"], [1.5, 1.5, 1.0])
        self.assertEqual(cam["boundary"], [-0.1, 1.1, -0.1, 1.1, 0.0, 1.0])

        # 6. Invalid bounds fail fast
        with self.assertRaises(ValueError):
            transform_neutral_dict(base, replicate=(0.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            transform_neutral_dict(base, boundary=(1.0, 0.5, 0.0, 1.0, 0.0, 1.0))

    def test_pbc_wrap_eps_and_unwrap_molecules_slabs_bulk_and_trajectories(self) -> None:
        """Verify IEEE-754 wrap eps fix, molecular/slab/bulk cycle-aware unwrap, and temporal trajectory unwrap."""
        from ase import Atoms
        from ase.build import bulk, fcc111
        from atmos_studio.convert import atoms_to_neutral_dict, transform_neutral_dict, unwrap_trajectory_frames

        # 1. IEEE-754 wrap eps fix: -1e-16 must snap to 0.0, NOT teleport to 10.0
        tiny_neg = {
            "schema_version": 1,
            "symbols": ["Cu"],
            "positions": [[-1e-16, 0.0, 5.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
        }
        wrapped = transform_neutral_dict(tiny_neg, wrap=True)
        self.assertLess(abs(wrapped["positions"][0][0]), 1e-6)

        # 2. Split H2O molecule across x=0 / x=10 boundary -> unwrap reunites O-H bonds to ~0.96 A
        h2o_split = Atoms(
            "OHH",
            positions=[[0.15, 5.0, 5.0], [9.40, 5.6, 5.0], [0.90, 5.6, 5.0]],
            cell=[10.0, 10.0, 10.0],
            pbc=[True, True, True],
        )
        u_mol = atoms_to_neutral_dict(h2o_split, wrap=False, unwrap=True)
        p_u = np.asarray(u_mol["positions"], dtype=float)
        d01 = float(np.linalg.norm(p_u[1] - p_u[0]))
        d02 = float(np.linalg.norm(p_u[2] - p_u[0]))
        self.assertLess(d01, 1.15)
        self.assertLess(d02, 1.15)

        # 3. 2D slab split across z=0 / z=L (pbc=[T,T,T] like VASP POSCAR) -> unwrap reunites along z only
        slab = fcc111("Pt", size=(2, 2, 4), vacuum=6.0)
        slab.set_pbc([True, True, True])
        # Shift slab so 2 layers wrap to top and 2 layers wrap to bottom of c-axis
        pos_s = slab.get_positions()
        pos_s[:, 2] -= float(np.mean(pos_s[:, 2]))
        slab.set_positions(pos_s)
        slab.wrap()
        z_wrapped = slab.get_positions()[:, 2]
        self.assertGreater(float(np.max(z_wrapped) - np.min(z_wrapped)), 12.0)  # split across vacuum!

        u_slab = atoms_to_neutral_dict(slab, wrap=False, unwrap=True)
        pos_us = np.asarray(u_slab["positions"], dtype=float)
        z_span = float(np.max(pos_us[:, 2]) - np.min(pos_us[:, 2]))
        self.assertLess(z_span, 8.5)  # reunited into a single contiguous 4-layer slab!

        # 4. 3D percolating bulk crystal stays cleanly inside [0, 1) (no staircase tearing)
        cu = bulk("Cu", "fcc", a=3.6, cubic=True)
        u_bulk = atoms_to_neutral_dict(cu, wrap=False, unwrap=True)
        p_b = np.asarray(u_bulk["positions"], dtype=float)
        self.assertGreaterEqual(float(np.min(p_b)), -1e-6)
        self.assertLess(float(np.max(p_b)), 3.6 + 1e-6)

        # 5. Multi-frame trajectory temporal unwrapping prevents periodic box teleports
        fr0 = {**tiny_neg, "positions": [[9.8, 5.0, 5.0]]}
        fr1 = {**tiny_neg, "positions": [[0.2, 5.0, 5.0]]}
        fr2 = {**tiny_neg, "positions": [[0.6, 5.0, 5.0]]}
        u_traj = unwrap_trajectory_frames([fr0, fr1, fr2])
        xs = [f["positions"][0][0] for f in u_traj]
        self.assertAlmostEqual(xs[0], 9.8, places=4)
        self.assertAlmostEqual(xs[1], 10.2, places=4)
        self.assertAlmostEqual(xs[2], 10.6, places=4)


if __name__ == "__main__":
    unittest.main()
