"""Z-Colormap vs site_colors precedence and Structure Export (``export_structure_file``)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

from ase import Atoms
from ase.build import bulk
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
import ase.io
import numpy as np

from atmos_studio.convert import (
    atoms_to_neutral_dict,
    default_lammps_specorder,
    export_structure_file,
    infer_export_format,
    neutral_dict_to_atoms,
    read_structure_frames,
)
from atmos_studio.elements import resolve_atom_color_source, structure_colors_override_site

REPO_ROOT = Path(__file__).resolve().parents[1]
NEB_XYZ = REPO_ROOT / "examples" / "05_neb_diffusion_5frames.xyz"
CU_CIF = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"


def _site_struct(**extra: object) -> dict:
    st = {
        "symbols": ["Li", "Li", "O"],
        "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 4.0]],
        "cell": [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 8.0]],
        "pbc": [True, True, True],
        "has_cell": True,
        "site_labels": ["Li_4h", "Li_2c", ""],
        "colors": ["#111111", "#222222", "#333333"],
    }
    st.update(extra)
    return st


_SITE_STYLE = {"schema_version": "1.0", "elements": {"site_colors": {"Li_4h": "#1263D1"}}}


class TestZColormapPrecedence(unittest.TestCase):
    def test_flag_detection(self) -> None:
        self.assertFalse(structure_colors_override_site(_site_struct()))
        self.assertFalse(structure_colors_override_site(_site_struct(z_colormap="none")))
        self.assertTrue(structure_colors_override_site(_site_struct(z_colormap="viridis")))
        self.assertTrue(structure_colors_override_site(_site_struct(colors_override_site=True)))

    def test_shared_resolver_precedence(self) -> None:
        cols = ["#111111", "#222222", "#333333"]
        site = {"Li_4h": "#1263D1"}
        kw = dict(colors=cols, site_colors=site, n_atoms=3)
        # Static file colors: site_colors win, then static colors
        self.assertEqual(resolve_atom_color_source(0, "Li_4h", atom_colors=None, analysis_colors=False, **kw), "#1263D1")
        self.assertEqual(resolve_atom_color_source(1, "Li_2c", atom_colors=None, analysis_colors=False, **kw), "#222222")
        # Active analysis coloring beats site_colors
        self.assertEqual(resolve_atom_color_source(0, "Li_4h", atom_colors=None, analysis_colors=True, **kw), "#111111")
        # Explicit per-atom override beats everything
        self.assertEqual(
            resolve_atom_color_source(0, "Li_4h", atom_colors={"0": "#ABCDEF"}, analysis_colors=True, **kw), "#ABCDEF"
        )
        # No colors at all -> element color (None)
        self.assertIsNone(
            resolve_atom_color_source(2, "", atom_colors=None, colors=None, site_colors=site, analysis_colors=True, n_atoms=3)
        )

    def test_viewport_scene_z_colormap_overrides_site_colors(self) -> None:
        from atmos_studio.viewport3d import ViewportScene, compute_z_colormap_colors

        base = ViewportScene.from_neutral_dict(_site_struct(), _SITE_STYLE)
        self.assertEqual(base.colors[0], "#1263D1")  # site color beats static file color (unchanged)
        self.assertEqual(base.colors[1], "#222222")

        st = _site_struct()
        z_cols = compute_z_colormap_colors(st["positions"], "viridis")[0]
        z_on = ViewportScene.from_neutral_dict(_site_struct(colors=z_cols, z_colormap="viridis"), _SITE_STYLE)
        self.assertEqual(list(z_on.colors), list(z_cols))

        z_ov = ViewportScene.from_neutral_dict(
            _site_struct(colors=z_cols, z_colormap="viridis", atom_colors={"0": "#ABCDEF"}), _SITE_STYLE
        )
        self.assertEqual(z_ov.colors[0], "#ABCDEF")
        self.assertEqual(z_ov.colors[1], z_cols[1])

        # Turning Z-Colormap off (key removed, colors dropped) restores site_colors
        z_off = ViewportScene.from_neutral_dict({k: v for k, v in _site_struct().items() if k != "colors"}, _SITE_STYLE)
        self.assertEqual(z_off.colors[0], "#1263D1")

    def test_scene_builder_uses_shared_resolver(self) -> None:
        import atmos_studio.elements as elements_mod

        fake_bpy = types.ModuleType("bpy")
        fake_bpy.context = types.SimpleNamespace()  # type: ignore[attr-defined]
        fake_bpy.data = types.SimpleNamespace()  # type: ignore[attr-defined]
        fake_bpy.types = types.SimpleNamespace(  # type: ignore[attr-defined]
            Material=object, bpy_prop=object, Collection=object, Mesh=object, Object=object, Scene=object,
        )
        fake_mathutils = types.ModuleType("mathutils")
        fake_mathutils.Matrix = object  # type: ignore[attr-defined]
        fake_mathutils.Quaternion = object  # type: ignore[attr-defined]
        fake_mathutils.Vector = object  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}):
            sys.modules.pop("atmos_studio.scene_builder", None)
            import atmos_studio.scene_builder as sb

            self.assertIs(sb.resolve_atom_color_source, elements_mod.resolve_atom_color_source)
            self.assertIs(sb.structure_colors_override_site, elements_mod.structure_colors_override_site)
        sys.modules.pop("atmos_studio.scene_builder", None)


class TestStructureExport(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="atmos_export_")
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _cu_slab_with_constraints(self) -> Atoms:
        atoms = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
        rng = np.random.default_rng(7)
        atoms.positions += rng.normal(scale=0.03, size=atoms.positions.shape)
        atoms.set_constraint(FixAtoms(indices=[0, 1, 2, 3]))
        return atoms

    def test_infer_format_and_default_specorder(self) -> None:
        self.assertEqual(infer_export_format("POSCAR"), "poscar")
        self.assertEqual(infer_export_format("x/CONTCAR_relaxed"), "poscar")
        self.assertEqual(infer_export_format("a.vasp"), "poscar")
        self.assertEqual(infer_export_format("a.cif"), "cif")
        self.assertEqual(infer_export_format("a.extxyz"), "extxyz")
        self.assertEqual(infer_export_format("a.xyz"), "xyz")
        self.assertEqual(infer_export_format("a.lmp"), "lammps-data")
        self.assertEqual(infer_export_format("data.lips"), "lammps-data")
        self.assertIsNone(infer_export_format("a.png"))
        self.assertEqual(default_lammps_specorder(["S", "Li", "P", "Li"]), ["S", "Li", "P"])

    def test_poscar_roundtrip_direct_cartesian_and_selective_dynamics(self) -> None:
        src_atoms = self._cu_slab_with_constraints()
        src = self.tmp / "POSCAR"
        ase.io.write(src, src_atoms, format="vasp", direct=True)
        ref = ase.io.read(src)
        loaded = read_structure_frames(src)[0]

        for direct in (True, False):
            out = self.tmp / f"out_{'direct' if direct else 'cart'}.vasp"
            summary = export_structure_file(out, loaded, source_path=src, frame_index=0, direct=direct)
            self.assertEqual(summary["origin"], "file")
            self.assertEqual(summary["format"], "poscar")
            self.assertEqual(summary["direct"], direct)
            self.assertEqual(summary["n_fixed"], 4)
            txt = out.read_text(encoding="utf-8")
            self.assertIn("Selective dynamics", txt)
            self.assertIn("Direct" if direct else "Cartesian", txt)
            back = ase.io.read(out)
            self.assertEqual(back.get_chemical_symbols(), ref.get_chemical_symbols())
            self.assertLessEqual(float(np.max(np.abs(back.positions - ref.positions))), 1e-6)
            self.assertLessEqual(float(np.max(np.abs(back.cell.array - ref.cell.array))), 1e-6)
            fixed = sorted(int(i) for c in back.constraints if isinstance(c, FixAtoms) for i in c.index)
            self.assertEqual(fixed, [0, 1, 2, 3])

    def test_cif_export(self) -> None:
        atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
        out = self.tmp / "cu.cif"
        summary = export_structure_file(out, atoms_to_neutral_dict(atoms), scope="displayed")
        self.assertEqual(summary["format"], "cif")
        self.assertEqual(summary["origin"], "structure")
        back = ase.io.read(out)
        self.assertEqual(len(back), 4)
        self.assertTrue(np.allclose(back.cell.cellpar(), atoms.cell.cellpar(), atol=1e-4))

    def test_extxyz_preserves_forces_from_source_and_dict(self) -> None:
        atoms = bulk("Si", "diamond", a=5.43)
        forces = np.array([[0.1, -0.2, 0.3], [-0.1, 0.2, -0.3]])
        atoms.calc = SinglePointCalculator(atoms, energy=-10.5, forces=forces)
        src = self.tmp / "si.extxyz"
        ase.io.write(src, atoms, format="extxyz")

        out_src = self.tmp / "si_src.extxyz"
        summary = export_structure_file(out_src, None, source_path=src, frame_index=0)
        self.assertTrue(summary["has_forces"])
        self.assertTrue(np.allclose(ase.io.read(out_src).get_forces(), forces, atol=1e-8))

        # No source file: forces carried by the neutral dict survive via neutral_dict_to_atoms
        out_dict = self.tmp / "si_dict.extxyz"
        export_structure_file(out_dict, atoms_to_neutral_dict(atoms), scope="displayed")
        back = ase.io.read(out_dict)
        self.assertTrue(np.allclose(back.get_forces(), forces, atol=1e-8))
        self.assertAlmostEqual(back.get_potential_energy(), -10.5)

    def test_xyz_export_molecule(self) -> None:
        mol = Atoms("H2O", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
        neutral = atoms_to_neutral_dict(mol)
        out = self.tmp / "h2o.xyz"
        summary = export_structure_file(out, neutral, scope="displayed")
        self.assertEqual(summary["atom_count"], 3)
        self.assertTrue(np.allclose(ase.io.read(out).positions, mol.positions, atol=1e-6))
        with self.assertRaises(ValueError):
            export_structure_file(self.tmp / "h2o.vasp", neutral, scope="displayed")

    def test_lammps_data_specorder(self) -> None:
        atoms = Atoms(
            "SLiPLi",
            positions=[[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]],
            cell=[8.0, 8.0, 8.0],
            pbc=True,
        )
        neutral = atoms_to_neutral_dict(atoms)
        out = self.tmp / "lips.data"
        summary = export_structure_file(out, neutral, scope="displayed", specorder=["Li", "P", "S"])
        self.assertEqual(summary["specorder"], ["Li", "P", "S"])
        self.assertIn("3 atom types", out.read_text(encoding="utf-8"))
        back = ase.io.read(out, format="lammps-data", Z_of_type={1: 3, 2: 15, 3: 16})
        self.assertEqual(back.get_chemical_symbols(), atoms.get_chemical_symbols())
        self.assertTrue(np.allclose(back.positions, atoms.positions, atol=1e-6))
        # Masses section lets ASE infer elements without an explicit type map
        self.assertEqual(ase.io.read(out, format="lammps-data").get_chemical_symbols(), atoms.get_chemical_symbols())

        auto = export_structure_file(self.tmp / "auto.lmp", neutral, scope="displayed")
        self.assertEqual(auto["specorder"], ["S", "Li", "P"])
        with self.assertRaises(ValueError):
            export_structure_file(self.tmp / "bad.data", neutral, scope="displayed", specorder=["Li", "S"])

    @unittest.skipUnless(NEB_XYZ.is_file(), "NEB example missing")
    def test_trajectory_frame_extraction_to_poscar(self) -> None:
        frames = read_structure_frames(NEB_XYZ)
        self.assertEqual(len(frames), 5)
        out = self.tmp / "neb_f3.vasp"
        summary = export_structure_file(out, frames[2], source_path=NEB_XYZ, frame_index=2)
        self.assertEqual(summary["frame_index"], 2)
        self.assertEqual(summary["atom_count"], 49)
        ref2 = ase.io.read(NEB_XYZ, index=2)
        ref0 = ase.io.read(NEB_XYZ, index=0)
        back = ase.io.read(out)
        self.assertLessEqual(float(np.max(np.abs(back.positions - ref2.positions))), 1e-6)
        self.assertFalse(np.allclose(back.positions, ref0.positions, atol=1e-6))

    @unittest.skipUnless(CU_CIF.is_file(), "Cu CIF example missing")
    def test_displayed_scope_keeps_boundary_replication(self) -> None:
        base = read_structure_frames(CU_CIF)[0]
        rep = read_structure_frames(CU_CIF, replicate=(2, 1, 1))[0]
        self.assertEqual(len(rep["symbols"]), 2 * len(base["symbols"]))
        out = self.tmp / "cu_2x1x1.extxyz"
        summary = export_structure_file(out, rep, source_path=CU_CIF, frame_index=0, scope="displayed")
        self.assertEqual(summary["origin"], "structure")
        self.assertEqual(summary["atom_count"], len(rep["symbols"]))
        self.assertEqual(len(ase.io.read(out)), len(rep["symbols"]))
        # source_frame re-reads the unreplicated file
        src_sum = export_structure_file(self.tmp / "cu_src.extxyz", rep, source_path=CU_CIF, frame_index=0)
        self.assertEqual(src_sum["atom_count"], len(base["symbols"]))

    def test_ghost_atoms_dropped_and_clash_reported(self) -> None:
        st = {
            "symbols": ["Cu", "Cu", "Cu"],
            "positions": [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [2.0, 2.0, 2.0]],
            "cell": [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "ghost_start_index": 2,
        }
        self.assertEqual(len(neutral_dict_to_atoms(st)), 2)
        summary = export_structure_file(self.tmp / "clash.extxyz", st, scope="displayed")
        self.assertEqual(summary["atom_count"], 2)
        self.assertIn("CLASH", [w["code"] for w in summary["warnings"]])

    def test_json_source_falls_back_to_structure(self) -> None:
        atoms = bulk("Cu", "fcc", a=3.61, cubic=True)
        neutral = atoms_to_neutral_dict(atoms)
        src = self.tmp / "cu.json"
        src.write_text("{}", encoding="utf-8")
        summary = export_structure_file(self.tmp / "cu.vasp", neutral, source_path=src, frame_index=0)
        self.assertEqual(summary["origin"], "structure")
        self.assertTrue(summary["notes"])

    def test_poscar_groups_interleaved_species_and_preserves_constraints(self) -> None:
        # Interleaved Na Cl Na Cl supercell must produce 2 species columns (Na, Cl), not 16
        atoms = bulk("NaCl", "rocksalt", a=5.64, cubic=True).repeat((2, 1, 1))
        atoms.set_constraint(FixAtoms(indices=[0, 3]))
        pos_before = atoms.get_positions()
        src = self.tmp / "nacl.extxyz"
        ase.io.write(str(src), atoms, format="extxyz")
        out = self.tmp / "nacl.vasp"
        summary = export_structure_file(out, source_path=src, frame_index=0, fmt="poscar", direct=True)
        lines = out.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[5].split(), ["Na", "Cl"])
        self.assertEqual([int(x) for x in lines[6].split()], [8, 8])
        self.assertTrue(any("Grouped atoms by species" in n for n in summary["notes"]))
        rb = ase.io.read(str(out), format="vasp")
        self.assertEqual(len(rb), 16)
        fixed_pos = rb.get_positions()[rb.constraints[0].index]
        for orig_i in (0, 3):
            dists = np.linalg.norm(fixed_pos - pos_before[orig_i], axis=1)
            self.assertLess(float(np.min(dists)), 1e-5)

    def test_fractional_boundary_periodic_export_flags_clash_and_overwrite_guard(self) -> None:
        from atmos_studio.convert import convert_file, transform_neutral_dict

        base = convert_file(CU_CIF, self.tmp / "cu_base.json")
        frac_bnd = transform_neutral_dict(base, boundary=(-0.1, 1.1, 0.0, 1.0, 0.0, 1.0))
        out = self.tmp / "cu_frac.vasp"
        summary = export_structure_file(out, frac_bnd, scope="displayed", fmt="poscar")
        self.assertIn("CLASH", [w["code"] for w in summary["warnings"]])
        self.assertTrue(any("3D periodicity" in n for n in summary["notes"]))
        with self.assertRaises(ValueError):
            export_structure_file(out, frac_bnd, source_path=out, scope="displayed", fmt="poscar")

    def test_neutral_dict_to_atoms_scalar_magmoms_and_cif_constraint_note(self) -> None:
        st = {
            "symbols": ["Fe", "Fe"],
            "positions": [[0.0, 0.0, 0.0], [1.43, 1.43, 1.43]],
            "cell": [[2.86, 0.0, 0.0], [0.0, 2.86, 0.0], [0.0, 0.0, 2.86]],
            "pbc": [True, True, True],
            "has_cell": True,
            "magmoms": [2.2, -2.2],
        }
        atoms = neutral_dict_to_atoms(st)
        self.assertTrue(np.allclose(atoms.get_initial_magnetic_moments(), [2.2, -2.2]))
        atoms.set_constraint(FixAtoms(indices=[0]))
        src = self.tmp / "fe.vasp"
        ase.io.write(str(src), atoms, format="vasp")
        cif_sum = export_structure_file(self.tmp / "fe.cif", source_path=src, frame_index=0, fmt="cif")
        self.assertTrue(any("not stored in CIF" in n for n in cif_sum["notes"]))
        from atmos_studio.qt_gui.ui_builders import format_export_summary_html

        self.assertNotIn("constrained atoms kept", format_export_summary_html(cif_sum))


if __name__ == "__main__":
    unittest.main()
