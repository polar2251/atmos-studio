"""Unit tests for Element & Custom-Bulk/Oxide Slab Builder and Facet/Termination Analyzer."""

from __future__ import annotations

import math
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

from atmos_studio.core.slab_builder import (
    ELEMENT_BULK_SPECS,
    analyze_bulk_facets,
    analyze_surface_terminations,
    build_element_slab,
    cleave_custom_bulk_slab,
)


def _rutile_tio2_bulk() -> dict:
    """Standard Rutile TiO2 tetragonal bulk (P42/mnm, #136, a=4.594 Å, c=2.959 Å, u=0.305)."""
    a, c, u = 4.594, 2.959, 0.305
    cell = np.diag([a, a, c])
    frac = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [u, u, 0.0],
            [1.0 - u, 1.0 - u, 0.0],
            [0.5 + u, 0.5 - u, 0.5],
            [0.5 - u, 0.5 + u, 0.5],
        ],
        dtype=np.float64,
    )
    pos = frac @ cell
    return {
        "symbols": ["Ti", "Ti", "O", "O", "O", "O"],
        "positions": pos.tolist(),
        "cell": cell.tolist(),
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
    }


def _srtio3_perovskite_bulk() -> dict:
    """Cubic SrTiO3 perovskite (Pm-3m, #221, a=3.905 Å)."""
    a = 3.905
    cell = np.diag([a, a, a])
    frac = np.array(
        [
            [0.0, 0.0, 0.0],  # Sr
            [0.5, 0.5, 0.5],  # Ti
            [0.5, 0.5, 0.0],  # O
            [0.5, 0.0, 0.5],  # O
            [0.0, 0.5, 0.5],  # O
        ],
        dtype=np.float64,
    )
    pos = frac @ cell
    return {
        "symbols": ["Sr", "Ti", "O", "O", "O"],
        "positions": pos.tolist(),
        "cell": cell.tolist(),
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
    }


class TestSlabBuilder(unittest.TestCase):
    def test_element_slab_fcc_custom_lattice_auto_size_orthogonal_and_fix(self) -> None:
        self.assertGreaterEqual(len(ELEMENT_BULK_SPECS), 28)

        # Pt(111) with DFT PBE lattice constant a=3.970 Å, min_size=10 Å, 4 layers, bottom 2 fixed
        slab, prev = build_element_slab(
            "Pt",
            hkl=(1, 1, 1),
            a=3.970,
            min_size=10.0,
            layers=4,
            vacuum=15.0,
            fix_bottom_layers=2,
        )
        self.assertEqual(prev.layers, 4)
        self.assertEqual(prev.n_atoms, len(slab["symbols"]))
        self.assertGreaterEqual(prev.a_len, 10.0)
        self.assertGreaterEqual(prev.b_len, 10.0)
        # Perpendicular width a*sin(60) >= 10.0 => a >= 11.55 Å (5x5 on Pt(111))
        self.assertGreaterEqual(prev.a_len * math.sin(math.radians(prev.gamma_deg)), 9.99)
        self.assertEqual(prev.n_fixed, prev.n_atoms // 2)
        self.assertIn("fixed_axes", slab)
        self.assertAlmostEqual(prev.c_len - prev.thickness, 15.0, delta=0.05)

        # Orthogonal Pt(111) has gamma == 90°
        _slab_o, prev_o = build_element_slab("Pt", hkl=(1, 1, 1), nx=3, ny=3, layers=3, orthogonal=True)
        self.assertAlmostEqual(prev_o.gamma_deg, 90.0, delta=1e-4)
        self.assertEqual(prev_o.ny, 4)  # ASE orthogonal hex rounds odd ny -> even

    def test_element_slab_stepped_bcc_hcp_and_diamond(self) -> None:
        # Stepped Cu(211) (general surface path uses primitive bulk so layers == atomic planes)
        cu211, p_cu = build_element_slab("Cu", hkl=(2, 1, 1), nx=2, ny=2, layers=3, vacuum=12.0)
        self.assertEqual(p_cu.n_atoms, 12)
        self.assertEqual(set(cu211["symbols"]), {"Cu"})

        z = np.unique(np.round(np.asarray(cu211["positions"])[:, 2], 4))
        np.testing.assert_allclose(np.diff(z), ELEMENT_BULK_SPECS["Cu"].a / math.sqrt(24.0), atol=1e-3)
        self.assertAlmostEqual(p_cu.gamma_deg, 90.0, delta=1e-4)

        # BCC Fe(110) standard and orthogonal (odd ny rounds to even, 90° cell)
        fe110, p_fe = build_element_slab("Fe", hkl=(1, 1, 0), nx=3, ny=3, layers=4)
        self.assertEqual(p_fe.n_atoms, 36)
        self.assertEqual(set(fe110["symbols"]), {"Fe"})
        _fe_o, p_fe_o = build_element_slab("Fe", hkl=(1, 1, 0), nx=3, ny=3, layers=4, orthogonal=True)
        self.assertAlmostEqual(p_fe_o.gamma_deg, 90.0, delta=1e-4)
        self.assertEqual(p_fe_o.ny, 4)

        # HCP Ru(0001) with custom a, c
        ru, p_ru = build_element_slab("Ru", hkl=(0, 0, 1), a=2.72, c=4.30, nx=3, ny=3, layers=4)
        self.assertEqual(p_ru.n_atoms, 36)
        self.assertAlmostEqual(p_ru.a_len, 3.0 * 2.72, delta=1e-3)
        self.assertEqual(set(ru["symbols"]), {"Ru"})

        # Diamond Si(100)
        si, p_si = build_element_slab("Si", hkl=(1, 0, 0), nx=2, ny=2, layers=4)
        self.assertGreater(p_si.n_atoms, 0)
        self.assertEqual(set(si["symbols"]), {"Si"})

    def test_general_facets_have_the_plane_spacing_and_coordination_of_the_bulk(self) -> None:
        from ase import Atoms
        from ase.neighborlist import neighbor_list

        # (element, lattice, hkl, d(hkl) multiple of one layer, nearest-neighbour cutoff / a, bulk CN)
        cases = [
            ("Cu", (2, 1, 1), 0.5, 0.8, 12),
            ("Cu", (3, 1, 1), 1.0, 0.8, 12),
            ("Cu", (1, 1, -1), 1.0, 0.8, 12),
            ("Cu", (3, 2, 1), 0.5, 0.8, 12),
            ("Fe", (2, 1, 0), 0.5, 0.95, 8),
            ("Fe", (2, 1, 1), 1.0, 0.95, 8),
            ("Si", (1, 1, 0), 0.5, 0.55, 4),
        ]
        for el, hkl, factor, cut, cn_bulk in cases:
            with self.subTest(el=el, hkl=hkl):
                a = ELEMENT_BULK_SPECS[el].a
                layers = 24
                slab, prev = build_element_slab(el, hkl=hkl, nx=1, ny=1, layers=layers, vacuum=12.0)
                d_hkl = a / math.sqrt(sum(v * v for v in hkl))
                self.assertAlmostEqual(prev.thickness / (layers - 1), factor * d_hkl, places=6)
                atoms = Atoms(slab["symbols"], slab["positions"], cell=slab["cell"], pbc=(True, True, False))
                cn = np.bincount(neighbor_list("i", atoms, cut * a), minlength=len(atoms))
                self.assertEqual(int(cn.max()), cn_bulk)
                self.assertTrue(59.9 <= prev.gamma_deg <= 120.1 or el == "Fe")

    def test_hcp_prism_facet_and_fixed_layers_follow_the_layer_count(self) -> None:
        slab, prev = build_element_slab("Ti", hkl=(1, 0, 0), layers=4, vacuum=12.0, fix_bottom_layers=1)
        self.assertEqual((prev.nx, prev.ny), (3, 4))
        self.assertEqual(prev.n_fixed, prev.n_atoms // 4)
        # Cu(321) planes are 0.48 Å apart: closer than the 0.5 Å layer tolerance
        slab, prev = build_element_slab("Cu", hkl=(3, 2, 1), nx=1, ny=1, layers=6, fix_bottom_layers=2)
        self.assertEqual(prev.n_fixed, 2)
        fixed = [row[0] for row in slab["fixed_axes"]]
        z = np.asarray(slab["positions"])[:, 2]
        self.assertLess(z[fixed].max(), z[np.logical_not(fixed)].min())

    def test_left_handed_cell_gives_the_same_crystal_not_its_mirror_image(self) -> None:
        from ase import Atoms
        from ase.neighborlist import neighbor_list
        from ase.spacegroup import crystal

        from atmos_studio.core.edit_journal import apply_edit_op, replay_edit_journal

        def helicity(s) -> float:
            """Signed Si-O-Si-O helicity per atom; changes sign for the mirror image."""
            atoms = Atoms(s["symbols"], s["positions"], cell=s["cell"], pbc=s["pbc"])
            bonds: dict[int, list] = {}
            for i, j, d in zip(*neighbor_list("ijD", atoms, 1.8)):
                bonds.setdefault(int(i), []).append((int(j), d))
            total = 0.0
            for i in (i for i, el in enumerate(s["symbols"]) if el == "Si"):
                for o, d1 in bonds[i]:
                    for si, d2 in bonds[o]:
                        for _, d3 in bonds[si]:
                            total += float(np.dot(np.cross(d1, d2), d3)) ** 3
            return total / len(atoms)

        quartz = crystal(
            ["Si", "O"],
            [(0.4697, 0, 0), (0.4135, 0.2669, 0.1191)],
            spacegroup=154,
            cellpar=[4.916, 4.916, 5.405, 90, 90, 120],
        )
        right = {
            "symbols": quartz.get_chemical_symbols(),
            "positions": quartz.positions.tolist(),
            "cell": quartz.cell.array.tolist(),
            "pbc": [True, True, True],
            "has_cell": True,
        }
        left = {**right, "cell": quartz.cell.array[[1, 0, 2]].tolist()}
        bulk_sign = np.sign(helicity(right))
        cleave = {"id": "e1", "kind": "cleave_surface", "params": {"hkl": [0, 0, 1], "layers": 4, "vacuum": 6.0}}
        for name, source in (("right", right), ("left", left)):
            with self.subTest(cell=name):
                slab, _ = cleave_custom_bulk_slab(source, hkl=(0, 0, 1), layers=4)
                self.assertEqual(np.sign(helicity(slab)), bulk_sign)
                result = apply_edit_op(source, cleave)
                self.assertEqual(np.sign(helicity(result.structure)), bulk_sign)
                self.assertEqual("basis" in result.op.params, name == "left")
                replayed = replay_edit_journal(source, [result.op])[0]
                np.testing.assert_allclose(replayed["positions"], result.structure["positions"], atol=1e-12)

    def test_rutile_tio2_bulk_facet_ranking_and_symmetric_termination(self) -> None:
        tio2 = _rutile_tio2_bulk()
        ana = analyze_bulk_facets(tio2, max_index=1, min_size=10.0)
        self.assertEqual(ana.formula, "O2Ti")
        self.assertEqual(ana.spacegroup_number, 136)
        self.assertEqual(ana.crystal_system, "Tetragonal")
        self.assertGreater(len(ana.facets), 0)

        # Rutile TiO2 largest d_hkl low-index plane MUST be (110) with d ~ 3.248 Å!
        top = ana.facets[0]
        self.assertEqual(top.hkl, (1, 1, 0))
        self.assertAlmostEqual(top.d_hkl, 4.594 / math.sqrt(2.0), delta=0.01)
        self.assertGreaterEqual(len(top.terminations), 2)
        # First termination MUST be symmetric non-polar O-top!
        self.assertTrue(top.terminations[0].is_symmetric)
        self.assertEqual(top.terminations[0].top_species, ("O",))

        # Cleave TiO2(110) with T0 + auto min_size=10 Å + fix the bottom 2 of 3 layers
        slab, prev = cleave_custom_bulk_slab(
            tio2,
            hkl=(1, 1, 0),
            layers=3,
            min_size=10.0,
            vacuum=14.0,
            termination_index=0,
            fix_bottom_layers=2,
        )
        self.assertTrue(prev.is_symmetric)
        self.assertGreaterEqual(prev.a_len, 10.0)
        self.assertGreaterEqual(prev.b_len, 10.0)
        # Exact TiO2 stoichiometry preserved (O == 2 * Ti)
        n_ti = slab["symbols"].count("Ti")
        n_o = slab["symbols"].count("O")
        self.assertEqual(n_o, 2 * n_ti)
        self.assertEqual(prev.n_fixed, 2 * prev.n_atoms // 3)

        # True a3 stacking: minimum interatomic distance >= 0.85 * bulk Ti-O (~1.948 Å), no 1.27 Å clash!
        from ase.geometry import get_distances

        _, d_bulk = get_distances(np.asarray(tio2["positions"]), cell=np.asarray(tio2["cell"]), pbc=True)
        np.fill_diagonal(d_bulk, 999.0)
        _, d_slab = get_distances(np.asarray(slab["positions"]), cell=np.asarray(slab["cell"]), pbc=[True, True, False])
        np.fill_diagonal(d_slab, 999.0)
        self.assertGreaterEqual(float(d_slab.min()), 0.85 * float(d_bulk.min()))

        # True ABC stacking on FCC Pt(111) cleaved from 4-atom conventional cubic cell
        from ase.build import bulk as ase_bulk

        pt_c = ase_bulk("Pt", "fcc", a=3.924, cubic=True)
        pt_dict = {
            "symbols": list(pt_c.get_chemical_symbols()),
            "positions": pt_c.positions.tolist(),
            "cell": pt_c.cell.array.tolist(),
            "pbc": [True, True, True],
            "has_cell": True,
        }
        pt_slab, _ = cleave_custom_bulk_slab(pt_dict, hkl=(1, 1, 1), layers=4, nx=1, ny=1, vacuum=10.0)
        _, d_pt = get_distances(np.asarray(pt_slab["positions"]), cell=np.asarray(pt_slab["cell"]), pbc=[True, True, False])
        np.fill_diagonal(d_pt, 999.0)
        self.assertGreaterEqual(float(d_pt.min()), 0.99 * (3.924 / math.sqrt(2.0)))

    def test_srtio3_asymmetric_terminations_hex_4index_and_spglib_dict_compat(self) -> None:
        sto = _srtio3_perovskite_bulk()
        terms = analyze_surface_terminations(sto, (1, 0, 0))
        # SrTiO3(100) has 2 distinct alternating terminations: Sr/O-top and Ti/O-top (labeled Asymmetric, not Polar)
        self.assertEqual(len(terms), 2)
        top_sets = {t.top_species for t in terms}
        self.assertIn(("O", "Sr"), top_sets)
        self.assertIn(("O", "Ti"), top_sets)
        for t in terms:
            self.assertEqual(t.polarity_label, "Asymmetric")
            self.assertIn("Asymmetric", t.label)
            self.assertNotIn("Polar", t.label)

        # Hexagonal 120° cell formats 4-index Bravais-Miller labels like (0001) / (10-10)
        from ase.build import bulk as ase_bulk

        ru_hex = ase_bulk("Ru", "hcp", a=2.706, c=4.282)
        ru_dict = {
            "symbols": list(ru_hex.get_chemical_symbols()),
            "positions": ru_hex.positions.tolist(),
            "cell": ru_hex.cell.array.tolist(),
            "pbc": [True, True, True],
            "has_cell": True,
        }
        ru_ana = analyze_bulk_facets(ru_dict, max_index=1, min_size=10.0)
        self.assertEqual(ru_ana.crystal_system, "Hexagonal")
        self.assertTrue(any(f.label in ("(0001)", "(10-10)") for f in ru_ana.facets))

        # Dict-shaped spglib dataset (spglib 2.0-2.4) works without AttributeError
        fake_ds = {
            "international": "Pm-3m",
            "number": 221,
            "rotations": np.eye(3, dtype=np.int64)[None, :, :],
        }
        with mock.patch("atmos_studio.core.crystallography._spglib_dataset", return_value=fake_ds):
            ana_dict = analyze_bulk_facets(sto, max_index=1, min_size=8.0)
        self.assertEqual(ana_dict.spacegroup_number, 221)
        self.assertEqual(ana_dict.spacegroup_symbol, "Pm-3m")

    def test_lazy_import_keeps_ase_and_spglib_unloaded(self) -> None:
        code = (
            "import sys, atmos_studio.core as core\n"
            "assert 'atmos_studio.core.slab_builder' not in sys.modules\n"
            "assert 'spglib' not in sys.modules\n"
            "assert 'PySide6' not in sys.modules\n"
            "assert core.build_element_slab.__module__ == 'atmos_studio.core.slab_builder'\n"
            "assert 'ase' not in sys.modules\n"
            "print('SLAB_LAZY_OK')\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("SLAB_LAZY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
