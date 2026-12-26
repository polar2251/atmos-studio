"""Slice 2C S1: fragment library, molecular builder plans and the add_fragment / cap_hydrogens /
set_positions journal ops."""

from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
HEAVY_PREFIXES = ("PySide6", "shiboken6", "ase", "spglib", "scipy", "matplotlib", "rdkit", "tkinter", "atmos_studio.qt_gui")


def _snap(structure) -> str:
    return json.dumps(structure, sort_keys=True)


def _molecule(symbols, positions, *, pbc=False, length=20.0):
    n = len(symbols)
    return {
        "symbols": list(symbols),
        "positions": [[float(v) for v in p] for p in positions],
        "cell": [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        "pbc": [pbc] * 3,
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(n)),
        "image_shifts": [[0, 0, 0] for _ in range(n)],
    }


def _library_molecule(key, center=(10.0, 10.0, 10.0)):
    from atmos_studio.core.fragments import get_fragment

    frag = get_fragment(key)
    return _molecule(frag.symbols, frag.coords + np.asarray(center))


def _pos(structure) -> np.ndarray:
    return np.asarray(structure["positions"], dtype=float)


def _angle(a, b, c) -> float:
    u, v = np.asarray(a) - b, np.asarray(c) - b
    return math.degrees(math.acos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0)))


def _dihedral(p0, p1, p2, p3) -> float:
    b1 = (p2 - p1) / np.linalg.norm(p2 - p1)
    v = (p0 - p1) - np.dot(p0 - p1, b1) * b1
    w = (p3 - p2) - np.dot(p3 - p2, b1) * b1
    return math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def _slab(metal="Pt", layers=4, *, co=False, fix_bottom=False):
    """fcc(111) 3x3 slab, optionally with an upright CO on the highest atom (C index 36, O 37 for Pt 3x3x4)."""
    from ase import Atoms
    from ase.build import fcc111
    from ase.constraints import FixAtoms

    slab = fcc111(metal, size=(3, 3, layers), vacuum=8.0)
    n = len(slab)
    if co:
        top = slab.positions[int(np.argmax(slab.positions[:, 2]))]
        slab += Atoms("CO", positions=[top + [0.0, 0.0, 1.85], top + [0.0, 0.0, 3.0]])
    if fix_bottom:
        bottom = np.argsort(slab.positions[:n, 2], kind="stable")[: n // 2]
        slab.set_constraint(FixAtoms(indices=[int(i) for i in bottom]))
    return slab


def _as_dict(atoms):
    from atmos_studio.convert import atoms_to_neutral_dict

    return atoms_to_neutral_dict(atoms, wrap=False)


def _top_metal(structure, n_metal=36) -> int:
    return int(np.argmax(_pos(structure)[:n_metal, 2]))


def _apply(structure, kind, params):
    from atmos_studio.core.edit_journal import EditOp, apply_edit_op

    return apply_edit_op(structure, EditOp(id="op_t", kind=kind, params=params))


class TestFragmentLibrary(unittest.TestCase):
    def test_categories_hold_the_curated_entries(self) -> None:
        from atmos_studio.core.fragments import CATEGORIES, list_fragments

        expected = {
            "molecules": {"H2O", "CO", "CO2", "CH4", "NH3", "H2", "O2", "N2", "CH3OH", "C2H5OH", "C6H6", "C2H4", "HCOOH", "HCHO"},
            "electrolytes": {"EC", "PC", "DMC", "EMC", "DEC", "FEC", "VC", "DME", "DOL", "TFSI-", "FSI-", "PF6-", "BF4-"},
            "catalysis": {"*OH", "*O", "*H", "*OOH", "*CO", "*CHO", "*COH", "*OCH3", "*COOH", "*CH3", "*NH2", "*NO"},
            "functional_groups": {"-CH3", "-OH", "-NH2", "-COOH", "-CF3", "-CN", "-F", "-Cl", "-NO2", "-Ph"},
        }
        self.assertEqual(CATEGORIES, tuple(expected))
        for category, keys in expected.items():
            self.assertEqual({f.key for f in list_fragments(category)}, keys, category)
        self.assertEqual(len(list_fragments()), 49)
        self.assertEqual([f.key for f in list_fragments(query="carbonate")], ["EC", "PC", "DMC", "EMC", "DEC", "FEC", "VC"])
        with self.assertRaises(ValueError):
            list_fragments("solvents")

    def test_every_fragment_sits_in_the_library_frame_without_overlaps(self) -> None:
        from atmos_studio.core.fragments import list_fragments

        for f in list_fragments():
            with self.subTest(f.key):
                pos = f.positions
                self.assertEqual(pos.shape, (len(f.symbols), 3))
                self.assertFalse(pos.flags.writeable)
                np.testing.assert_allclose(pos[f.anchor_index], 0.0, atol=1e-12)
                np.testing.assert_allclose(f.attach_dir, [0.0, 0.0, -1.0])
                self.assertGreaterEqual(float(pos.mean(axis=0)[2]), -1e-9)  # body on the far side of the parent
                if len(pos) > 1:
                    d = np.linalg.norm(pos[:, None] - pos[None], axis=2) + np.eye(len(pos)) * 99.0
                    self.assertGreater(float(d.min()), 0.7)
                    self.assertLess(float(d.min(axis=1).max()), 1.9)  # every atom has a bonded partner
                self.assertEqual(f.to_dict()["key"], f.key)

    def test_formulas_and_reference_geometries(self) -> None:
        from atmos_studio.core.fragments import get_fragment

        formulas = {"H2O": "H2O", "EC": "C3H4O3", "PC": "C4H6O3", "DEC": "C5H10O3", "TFSI-": "C2F6NO4S2", "PF6-": "F6P", "-Ph": "C6H5", "*OCH3": "CH3O"}
        for key, formula in formulas.items():
            self.assertEqual(get_fragment(key).formula, formula, key)

        water = get_fragment("H2O").positions
        self.assertAlmostEqual(float(np.linalg.norm(water[1] - water[0])), 0.9572, places=6)
        self.assertAlmostEqual(_angle(water[1], water[0], water[2]), 104.52, places=4)

        co = get_fragment("CO").positions
        np.testing.assert_allclose(co[1], [0.0, 0.0, 1.128], atol=1e-12)

        ch4 = get_fragment("CH4").positions  # anchor H0, C1
        for h in (0, 2, 3, 4):
            self.assertAlmostEqual(float(np.linalg.norm(ch4[h] - ch4[1])), 1.087, places=6)
        self.assertAlmostEqual(_angle(ch4[0], ch4[1], ch4[2]), 109.471, places=2)
        self.assertAlmostEqual(_angle(ch4[2], ch4[1], ch4[3]), 109.471, places=2)

        benzene = get_fragment("C6H6").positions
        np.testing.assert_allclose(benzene[:, 2], 0.0, atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(benzene[1] - benzene[0])), 1.397, places=6)

        ec = get_fragment("EC").positions
        ring = ec[[0, 1, 2, 3, 4, 5]]  # ring atoms + carbonyl O are coplanar
        centered = ring - ring.mean(axis=0)
        self.assertLess(float(np.linalg.svd(centered)[1][-1]), 1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(ec[5] - ec[0])), 1.193, places=6)

        pf6 = get_fragment("PF6-").positions
        np.testing.assert_allclose(np.linalg.norm(pf6[1:] - pf6[0], axis=1), 1.606, atol=1e-9)

        oh = get_fragment("-OH").positions
        self.assertAlmostEqual(_angle([0.0, 0.0, -1.0], oh[0], oh[1]), 108.5, places=6)

    def test_lookup_is_alias_tolerant_and_rejects_ambiguity(self) -> None:
        from atmos_studio.core.fragments import get_fragment

        self.assertEqual(get_fragment("pf6").key, "PF6-")
        self.assertEqual(get_fragment("tfsi").key, "TFSI-")
        self.assertEqual(get_fragment("water").key, "H2O")
        self.assertEqual(get_fragment("ethylene carbonate").key, "EC")
        self.assertEqual(get_fragment("C2H6O").key, "C2H5OH")
        self.assertEqual(get_fragment("CO").key, "CO")
        frag = get_fragment("EC")
        self.assertIs(get_fragment(frag), frag)
        for bad in ("OH", "unobtainium", ""):
            with self.assertRaises(ValueError):
                get_fragment(bad)

    def test_charge_and_spin_warnings(self) -> None:
        from atmos_studio.core.fragments import fragment_charge_warning, get_fragment

        for key in ("PF6-", "BF4-", "TFSI-", "FSI-"):
            self.assertEqual(get_fragment(key).formal_charge, -1)
            msg = fragment_charge_warning(key)
            self.assertIn("-1", msg)
            self.assertIn("NELECT", msg)
            self.assertIn("counter-ion", msg)
        self.assertIsNone(fragment_charge_warning("EC"))
        self.assertIsNone(fragment_charge_warning(0))
        self.assertIn("+1", fragment_charge_warning(1))
        self.assertEqual(get_fragment("O2").spin_multiplicity, 3)
        self.assertIn("ISPIN", fragment_charge_warning("*OH"))
        self.assertIn("ISPIN", fragment_charge_warning(0, spin_multiplicity=2))


class TestGraftAndPlace(unittest.TestCase):
    def test_graft_hydroxyl_replaces_a_terminal_h(self) -> None:
        from atmos_studio.core.molecular_builder import plan_graft_fragment

        s = _library_molecule("CH4")  # H0 (terminal), C1, H2-4
        plan = plan_graft_fragment(s, 0, "-OH")
        self.assertEqual(plan.replace_uid, 0)
        c = _pos(s)[1]
        o, h = plan.positions
        self.assertAlmostEqual(float(np.linalg.norm(o - c)), 0.76 + 0.66, places=6)
        np.testing.assert_allclose((o - c) / np.linalg.norm(o - c), [0.0, 0.0, -1.0], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(h - o)), 0.96, places=6)
        self.assertAlmostEqual(_angle(c, o, h), 108.5, places=4)
        self.assertEqual(plan.clash_count, 0)

        params = plan.op_params
        self.assertEqual((params["fragment_key"], params["replace_uid"]), ("-OH", 0))
        res = _apply(s, "add_fragment", params)
        out = res.structure
        self.assertEqual(out["symbols"], ["C", "H", "H", "H", "O", "H"])
        self.assertEqual(out["uids"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(res.op.lineage, "0:k")
        self.assertEqual(res.op.params["first_uid"], 5)

    def test_graft_methyl_and_trifluoromethyl_stay_clear(self) -> None:
        from atmos_studio.core.molecular_builder import plan_graft_fragment

        s = _library_molecule("CH4")
        methyl = plan_graft_fragment(s, 0, "-CH3")
        self.assertEqual(methyl.clash_count, 0)
        self.assertGreater(methyl.min_distance, 1.9)
        self.assertAlmostEqual(float(np.linalg.norm(methyl.positions[0] - _pos(s)[1])), 1.52, places=6)
        old_h, new_h = _pos(s)[[2, 3, 4]], methyl.positions[1:]
        self.assertGreater(float(np.linalg.norm(old_h[:, None] - new_h[None], axis=2).min()), 2.35)  # near staggered

        cf3 = plan_graft_fragment(s, 2, "-CF3")
        self.assertEqual(cf3.clash_count, 0)
        self.assertEqual(cf3.replace_uid, 2)

    def test_graft_carboxyl_on_benzene_and_onto_a_surface_atom(self) -> None:
        from atmos_studio.core.molecular_builder import plan_graft_fragment

        benzene = _library_molecule("C6H6")
        cooh = plan_graft_fragment(benzene, 6, "-COOH")  # H6 sits on C0
        self.assertEqual(cooh.clash_count, 0)
        radial = _pos(benzene)[0] - _pos(benzene)[:6].mean(axis=0)
        np.testing.assert_allclose(cooh.positions[0] - _pos(benzene)[0], 1.52 * radial / np.linalg.norm(radial), atol=1e-9)

        slab = _as_dict(_slab())
        top = _top_metal(slab)
        oh = plan_graft_fragment(slab, top, "-OH")
        self.assertIsNone(oh.replace_uid)
        np.testing.assert_allclose(oh.positions[0], _pos(slab)[top] + [0.0, 0.0, 1.36 + 0.66], atol=1e-6)
        with self.assertRaises(ValueError):
            plan_graft_fragment(slab, top, "-OH", replace_target=True)

    def test_graft_onto_a_saturated_atom_warns(self) -> None:
        from atmos_studio.core.molecular_builder import plan_graft_fragment

        plan = plan_graft_fragment(_library_molecule("CH4"), 1, "-CH3")
        self.assertIsNone(plan.replace_uid)
        self.assertIn("full valence", plan.warning)

    def test_place_fragment_aligns_and_reports_charge(self) -> None:
        from atmos_studio.core.molecular_builder import plan_place_fragment

        s = _molecule(["Ar"], [[0.0, 0.0, 0.0]])
        plan = plan_place_fragment(s, "CO", [5.0, 5.0, 5.0], align_axis=[1.0, 0.0, 0.0])
        np.testing.assert_allclose(plan.positions[0], [5.0, 5.0, 5.0], atol=1e-12)
        np.testing.assert_allclose(plan.positions[1], [6.128, 5.0, 5.0], atol=1e-9)
        pf6 = plan_place_fragment(s, "PF6-", [10.0, 10.0, 10.0], optimize_torsion=False)
        self.assertIn("NELECT", pf6.warning)
        self.assertEqual(pf6.op_params["formal_charge"], -1)
        with self.assertRaises(ValueError):
            plan_place_fragment(s, "CO", [1.0, 2.0])


class TestSurfaceSites(unittest.TestCase):
    def test_pt111_sites_are_complete_and_classified(self) -> None:
        from atmos_studio.core.molecular_builder import detect_surface_sites

        slab = _as_dict(_slab(co=True))
        sites = detect_surface_sites(slab)
        counts = Counter(s.kind for s in sites)
        self.assertEqual(counts, Counter({"top": 9, "bridge": 27, "fcc_hollow": 9, "hcp_hollow": 9}))
        self.assertEqual([s.label for s in sites if s.kind == "fcc_hollow"][:2], ["fcc_hollow 1", "fcc_hollow 2"])
        self.assertEqual(sites, detect_surface_sites(slab))

        pos = _pos(slab)[:36]
        z_layers = sorted(set(np.round(pos[:, 2], 3)), reverse=True)
        top_z = float(pos[:, 2].max())
        cell = np.asarray(slab["cell"], dtype=float)

        def beneath(site, layer_z) -> float:
            atoms = pos[np.isclose(pos[:, 2], layer_z, atol=1e-3)]
            d = atoms[:, :2] - np.asarray(site.position)[:2]
            best = math.inf
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    shift = (i * cell[0] + j * cell[1])[:2]
                    best = min(best, float(np.linalg.norm(d + shift, axis=1).min()))
            return best

        for site in sites:
            np.testing.assert_allclose(site.normal, [0.0, 0.0, 1.0], atol=1e-12)
            self.assertAlmostEqual(site.position[2], top_z, places=6)
            if site.kind == "hcp_hollow":
                self.assertLess(beneath(site, z_layers[1]), 0.05)
            elif site.kind == "fcc_hollow":
                self.assertLess(beneath(site, z_layers[2]), 0.05)
            elif site.kind == "top":
                self.assertEqual(len(site.host_indices), 1)

        bottom = detect_surface_sites(slab, side="bottom")
        self.assertEqual(Counter(s.kind for s in bottom), counts)
        np.testing.assert_allclose(bottom[0].normal, [0.0, 0.0, -1.0], atol=1e-12)
        with self.assertRaises(ValueError):
            detect_surface_sites(_molecule(["C"], [[0, 0, 0]]) | {"has_cell": False})

    def test_co_and_ec_adsorb_upright_without_clashes(self) -> None:
        from atmos_studio.core.molecular_builder import detect_surface_sites, plan_adsorbate_placement

        slab = _as_dict(_slab())
        sites = detect_surface_sites(slab)
        fcc = next(s for s in sites if s.kind == "fcc_hollow")
        co = plan_adsorbate_placement(slab, "CO", fcc, height=1.3)
        np.testing.assert_allclose(co.positions[0], np.asarray(fcc.position) + [0.0, 0.0, 1.3], atol=1e-9)
        np.testing.assert_allclose(co.positions[1] - co.positions[0], [0.0, 0.0, 1.128], atol=1e-9)
        self.assertEqual(co.clash_count, 0)
        hosts = _pos(slab)[list(fcc.host_indices)]
        self.assertEqual(len(hosts), 3)

        top = next(s for s in sites if s.kind == "top")
        ec = plan_adsorbate_placement(slab, "EC", top, height=2.2)
        self.assertEqual(ec.clash_count, 0)
        self.assertIsNone(ec.warning)
        self.assertGreaterEqual(float(ec.positions[:, 2].min()), top.position[2] + 2.2 - 1e-6)
        out = _apply(slab, "add_fragment", ec.op_params).structure
        self.assertEqual(len(out["symbols"]), 36 + 10)

        fixed = plan_adsorbate_placement(slab, "EC", top, height=2.2, azimuth_deg=90.0)
        self.assertEqual(fixed.spin_deg, 90.0)
        with self.assertRaises(ValueError):
            plan_adsorbate_placement(slab, "CO", fcc, height=0.0)


class TestCapHydrogens(unittest.TestCase):
    def _bonds(self, plan, parent_pos):
        return np.linalg.norm(plan.added_positions - parent_pos, axis=1)

    def test_bare_hydrides(self) -> None:
        from atmos_studio.core.molecular_builder import plan_cap_hydrogens

        for element, n_h, length, angle in (("C", 4, 1.09, 109.4712), ("N", 3, 1.01, 106.7), ("O", 2, 0.96, 104.5)):
            with self.subTest(element):
                center = np.array([10.0, 10.0, 10.0])
                plan = plan_cap_hydrogens(_molecule([element], [center]), [0])
                self.assertEqual(len(plan.added_positions), n_h)
                np.testing.assert_allclose(self._bonds(plan, center), length, atol=1e-9)
                h = plan.added_positions
                for a in range(n_h):
                    for b in range(a + 1, n_h):
                        self.assertAlmostEqual(_angle(h[a], center, h[b]), angle, places=3)
                self.assertEqual(plan.parent_uids, (0,) * n_h)
                self.assertEqual(plan.op_params["parent_uids"], [0] * n_h)

    def test_ethane_skeleton_gets_staggered_methyls(self) -> None:
        from atmos_studio.core.molecular_builder import plan_cap_hydrogens

        c0, c1 = np.array([10.0, 10.0, 10.0]), np.array([11.54, 10.0, 10.0])
        plan = plan_cap_hydrogens(_molecule(["C", "C"], [c0, c1]), [0, 1])
        self.assertEqual(plan.parent_indices, (0, 0, 0, 1, 1, 1))
        h = plan.added_positions
        for k in range(6):
            parent, other = (c0, c1) if k < 3 else (c1, c0)
            self.assertAlmostEqual(float(np.linalg.norm(h[k] - parent)), 1.09, places=9)
            self.assertAlmostEqual(_angle(h[k], parent, other), 109.4712, places=3)
        for a in range(3):
            for b in range(3, 6):
                self.assertAlmostEqual(_dihedral(h[a], c0, c1, h[b]) % 120.0, 60.0, places=6)
        self.assertEqual(plan.clash_count, 0)

    def test_benzene_ring_gets_one_in_plane_h_per_carbon(self) -> None:
        from atmos_studio.core.molecular_builder import plan_cap_hydrogens

        ring = [[10.0 + 1.397 * math.cos(math.radians(60 * k)), 10.0 + 1.397 * math.sin(math.radians(60 * k)), 10.0] for k in range(6)]
        plan = plan_cap_hydrogens(_molecule(["C"] * 6, ring), list(range(6)))
        self.assertEqual(plan.parent_indices, tuple(range(6)))
        for k, h in enumerate(plan.added_positions):
            radial = np.asarray(ring[k]) - [10.0, 10.0, 10.0]
            np.testing.assert_allclose(h, np.asarray(ring[k]) + 1.09 * radial / np.linalg.norm(radial), atol=1e-9)

    def test_methoxy_on_copper_caps_only_the_carbon(self) -> None:
        from atmos_studio.core.molecular_builder import detect_surface_sites, plan_cap_hydrogens

        slab = _slab("Cu", layers=3)
        n = len(slab)
        site = next(s for s in detect_surface_sites(_as_dict(slab)) if s.kind == "fcc_hollow")
        from ase import Atoms

        o = np.asarray(site.position) + [0.0, 0.0, 1.40]
        slab += Atoms("OC", positions=[o, o + [0.0, 0.0, 1.42]])
        s = _as_dict(slab)
        plan = plan_cap_hydrogens(s, [n, n + 1, 0])
        self.assertEqual(plan.skipped, {n: "bonded to metal Cu", 0: "metal atom"})
        self.assertEqual(plan.parent_indices, (n + 1,) * 3)
        c = _pos(s)[n + 1]
        np.testing.assert_allclose(self._bonds(plan, c), 1.09, atol=1e-9)
        self.assertTrue(np.all(plan.added_positions[:, 2] > c[2]))
        self.assertIn("skipped", plan.summary)

    def test_saturated_and_empty_requests(self) -> None:
        from atmos_studio.core.molecular_builder import plan_cap_hydrogens

        methane = _library_molecule("CH4")
        plan = plan_cap_hydrogens(methane, [1])
        self.assertEqual(plan.skipped, {1: "valence already satisfied"})
        self.assertEqual(len(plan.added_positions), 0)
        with self.assertRaises(ValueError):
            plan_cap_hydrogens(methane, [])
        with self.assertRaises(ValueError):
            plan_cap_hydrogens(methane, [99])


class TestInternalCoordinates(unittest.TestCase):
    # ethanol: O0, C1, C2, H3 (on O), H4-5 (on C1), H6-8 (on C2)

    def test_set_distance_angle_and_dihedral_hit_their_targets(self) -> None:
        from atmos_studio.core.molecular_builder import plan_set_angle, plan_set_dihedral, plan_set_distance

        s = _library_molecule("C2H5OH")
        pos = _pos(s)

        d = plan_set_distance(s, 1, 2, 1.60)
        self.assertEqual(d.moved_indices, (2, 6, 7, 8))
        self.assertAlmostEqual(d.after_value, 1.60, places=9)
        new = _apply(s, "set_positions", d.op_params).structure
        p = _pos(new)
        self.assertAlmostEqual(float(np.linalg.norm(p[2] - p[1])), 1.60, places=9)
        self.assertAlmostEqual(float(np.linalg.norm(p[6] - p[2])), float(np.linalg.norm(pos[6] - pos[2])), places=9)
        self.assertEqual(d.op_params["source"], "set_distance")
        self.assertEqual(d.op_params["metadata"]["target"], 1.6)

        a = plan_set_angle(s, 0, 1, 2, 115.0)
        self.assertEqual(set(a.moved_indices), {0, 3})  # the smaller side turns
        p = _pos(_apply(s, "set_positions", a.op_params).structure)
        self.assertAlmostEqual(_angle(p[0], p[1], p[2]), 115.0, places=6)
        self.assertAlmostEqual(a.after_value, 115.0, places=6)

        t = plan_set_dihedral(s, 3, 0, 1, 2, 60.0)
        self.assertEqual(t.moved_indices, (3,))
        p = _pos(_apply(s, "set_positions", t.op_params).structure)
        self.assertAlmostEqual(_dihedral(p[3], p[0], p[1], p[2]), 60.0, places=6)
        t2 = plan_set_dihedral(s, 3, 0, 1, 2, -170.0)
        p = _pos(_apply(s, "set_positions", t2.op_params).structure)
        self.assertAlmostEqual(_dihedral(p[3], p[0], p[1], p[2]), -170.0, places=6)

    def test_periodic_bond_across_the_cell_edge(self) -> None:
        from atmos_studio.core.molecular_builder import plan_set_distance

        s = _molecule(["C", "O"], [[0.2, 5.0, 5.0], [9.3, 5.0, 5.0]], pbc=True, length=10.0)
        plan = plan_set_distance(s, 0, 1, 1.15)
        self.assertEqual(plan.moved_indices, (1,))
        x = plan.uid_positions[1][0]
        self.assertAlmostEqual(x, 9.05, places=9)
        self.assertAlmostEqual((0.2 - x) % 10.0, 1.15, places=9)

    def test_ring_edits_are_refused_but_exocyclic_ones_work(self) -> None:
        from atmos_studio.core.molecular_builder import plan_set_angle, plan_set_dihedral, plan_set_distance

        benzene = _library_molecule("C6H6")
        for call in (
            lambda: plan_set_distance(benzene, 0, 1, 1.5),
            lambda: plan_set_angle(benzene, 0, 1, 2, 125.0),
            lambda: plan_set_dihedral(benzene, 0, 1, 2, 3, 20.0),
        ):
            with self.assertRaisesRegex(ValueError, "ring"):
                call()
        exo = plan_set_angle(benzene, 6, 0, 1, 115.0)
        self.assertEqual(exo.moved_indices, (6,))
        with self.assertRaises(ValueError):
            plan_set_distance(benzene, 0, 0, 1.5)

    def test_fixed_atoms_pick_the_side_that_moves(self) -> None:
        from atmos_studio.core.molecular_builder import plan_set_distance

        s = _as_dict(_slab(co=True, fix_bottom=True))
        pt = _top_metal(s)
        plan = plan_set_distance(s, pt, 36, 2.0)
        self.assertEqual(plan.moved_indices, (36, 37))
        slab_moves = plan_set_distance(s, pt, 36, 2.0, fixed_mask=[False] * 36 + [True, True])
        self.assertEqual(len(slab_moves.moved_indices), 36)
        self.assertAlmostEqual(slab_moves.after_value, 2.0, places=9)
        both = [bool(any(r)) for r in s["fixed_axes"][:36]] + [True, True]
        with self.assertRaisesRegex(ValueError, "fixed"):
            plan_set_distance(s, pt, 36, 2.0, fixed_mask=both)


class TestDeclash(unittest.TestCase):
    def test_overlap_is_shared_or_taken_by_the_mover(self) -> None:
        from atmos_studio.core.molecular_builder import plan_declash

        s = _molecule(["C", "C"], [[5.0, 5.0, 5.0], [5.6, 5.0, 5.0]])
        plan = plan_declash(s)
        self.assertEqual(plan.moved_indices, (0, 1))
        self.assertAlmostEqual(plan.before_value, 0.6, places=9)
        self.assertGreaterEqual(plan.after_value, 0.78 * 1.52 - 1e-6)
        np.testing.assert_allclose(plan.uid_positions[0], [5.3 - 0.78 * 1.52 / 2.0, 5.0, 5.0], atol=1e-9)

        one = plan_declash(s, fixed_mask=[True, False])
        self.assertEqual(list(one.uid_positions), [1])
        self.assertAlmostEqual(one.uid_positions[1][0], 5.0 + 0.78 * 1.52, places=6)
        self.assertEqual(list(plan_declash(s, indices=[0]).uid_positions), [0])
        with self.assertRaises(ValueError):
            plan_declash(s, fixed_mask=[True, True])

    def test_displacement_cap_and_clean_structures(self) -> None:
        from atmos_studio.core.molecular_builder import expand_builder_op, plan_declash

        s = _molecule(["C", "C"], [[5.0, 5.0, 5.0], [5.1, 5.0, 5.0]])
        plan = plan_declash(s, max_disp=0.2)
        start = _pos(s)
        for i, xyz in plan.uid_positions.items():
            self.assertLessEqual(float(np.linalg.norm(np.asarray(xyz) - start[i])), 0.2 + 1e-9)
        self.assertIn("overlap(s) left", plan.summary)

        clean = _molecule(["C", "C"], [[5.0, 5.0, 5.0], [7.0, 5.0, 5.0]])
        self.assertEqual(plan_declash(clean).uid_positions, {})
        with self.assertRaises(ValueError):
            expand_builder_op(clean, "declash", {})


class TestJournalIntegration(unittest.TestCase):
    def test_document_apply_undo_redo_is_bit_identical(self) -> None:
        from atmos_studio.core.document import Document
        from atmos_studio.core.molecular_builder import (
            detect_surface_sites,
            plan_adsorbate_placement,
            plan_cap_hydrogens,
            plan_graft_fragment,
            plan_set_distance,
        )

        base = _as_dict(_slab(co=True, fix_bottom=True))
        doc = Document()
        doc.set_base_unit_structure(base)
        doc.set_structure(base)
        snaps = [_snap(doc.unit_structure)]
        results = []

        site = next(s for s in detect_surface_sites(base) if s.kind == "fcc_hollow")
        results.append(doc.apply_edit("add_fragment", plan_adsorbate_placement(base, "EC", site, height=2.2).op_params))
        snaps.append(_snap(doc.unit_structure))
        graft = plan_graft_fragment(doc.unit_structure, 38 + 6, "-CH3")  # first H of EC
        self.assertIsNotNone(graft.replace_uid)
        results.append(doc.apply_edit("add_fragment", graft.op_params))
        snaps.append(_snap(doc.unit_structure))
        results.append(doc.apply_edit("set_positions", plan_set_distance(doc.unit_structure, _top_metal(base), 36, 2.0).op_params))
        snaps.append(_snap(doc.unit_structure))
        bottom_z = float(_pos(base)[:36, 2].min())
        results.append(doc.apply_edit("add_atom", {"element": "C", "position": [1.0, 1.0, bottom_z - 3.5]}))
        snaps.append(_snap(doc.unit_structure))
        cap = plan_cap_hydrogens(doc.unit_structure, [len(doc.unit_structure["symbols"]) - 1])
        self.assertEqual(len(cap.added_positions), 4)
        results.append(doc.apply_edit("cap_hydrogens", cap.op_params))
        snaps.append(_snap(doc.unit_structure))

        self.assertEqual([op.kind for op in doc.edit_journal], ["add_fragment", "add_fragment", "set_positions", "add_atom", "cap_hydrogens"])
        self.assertEqual([r.command.is_checkpoint for r in results], [False, True, False, False, False])
        out = doc.unit_structure
        self.assertEqual(Counter(out["symbols"]), Counter({"Pt": 36, "C": 1 + 3 + 1 + 1, "O": 1 + 3, "H": 3 + 3 + 4}))
        self.assertEqual(len(out["fixed_axes"]), len(out["symbols"]))

        n = len(results)
        for k in range(n, 0, -1):
            self.assertIsNotNone(doc.undo_edit())
            self.assertEqual(_snap(doc.unit_structure), snaps[k - 1])
        self.assertIsNone(doc.undo_edit())
        for k in range(1, n + 1):
            self.assertIsNotNone(doc.redo_edit())
            self.assertEqual(_snap(doc.unit_structure), snaps[k])

    def test_new_ops_validate_their_params(self) -> None:
        from atmos_studio.core.edit_journal import EditOp, normalize_edit_params

        p = normalize_edit_params("set_positions", {"positions": {"3": [0, 0, 1], 4: [1, 1, 1]}})
        self.assertEqual((p["uids"], p["source"], p["metadata"]), ([3, 4], "manual", {}))
        p = normalize_edit_params("add_fragment", {"symbols": ["c", "o"], "positions": [[0, 0, 0], [0, 0, 1.13]], "formal_charge": -1})
        self.assertEqual((p["symbols"], p["formal_charge"], p["spin_multiplicity"], p["replace_uid"]), (["C", "O"], -1, 1, None))
        for kind, params in (
            ("add_fragment", {"symbols": ["C"], "positions": [[0, 0, 0], [1, 1, 1]]}),
            ("add_fragment", {"symbols": ["C"], "positions": [[0, 0, 0]], "spin_multiplicity": 0}),
            ("add_fragment", {"symbols": ["C"], "positions": [[0, 0, 0]], "label": "a\nb"}),
            ("cap_hydrogens", {"positions": [[0, 0, 0]], "parent_uids": [1, 2]}),
            ("set_positions", {"uids": [1, 1], "positions": [[0, 0, 0], [1, 1, 1]]}),
            ("set_positions", {"uids": [1], "positions": [[0, 0, 0]], "metadata": {"x": float("nan")}}),
        ):
            with self.subTest(kind=kind, params=params), self.assertRaises(ValueError):
                normalize_edit_params(kind, params)
        self.assertEqual(EditOp(id="op_1", kind="cap_hydrogens", params={"positions": [[0, 0, 0]], "parent_uids": [0]}).lineage, "0:k")
        with self.assertRaisesRegex(ValueError, "unknown atom uid"):
            _apply(_molecule(["C"], [[0, 0, 0]]), "cap_hydrogens", {"positions": [[0, 0, 1]], "parent_uids": [7]})

    def test_proposals_expand_builder_shorthands_and_draw_ghosts(self) -> None:
        from atmos_studio.core.edit_proposal import ghost_geometry, propose_edits, split_structure_edit_actions

        base = _as_dict(_slab(co=True))
        pt = _top_metal(base)
        bottom_z = float(_pos(base)[:36, 2].min())
        others, ops = split_structure_edit_actions(
            [
                {"action": "set_display", "style": "ball"},
                {
                    "action": "edit_structure",
                    "ops": [
                        {"kind": "adsorb_fragment", "params": {"fragment": "*OH", "site": "fcc_hollow", "height": 1.4}},
                        {"kind": "set_distance", "params": {"indices": [pt, 36], "target": 2.0}},
                        {"kind": "add_atom", "params": {"element": "C", "position": [1.0, 1.0, bottom_z - 3.5]}},
                    ],
                },
                {"action": "cap_hydrogens", "params": {"indices": [40]}},
            ]
        )
        self.assertEqual(len(others), 1)
        prop = propose_edits(base, ops)
        self.assertEqual([op.kind for op in prop.ops], ["add_fragment", "set_positions", "add_atom", "cap_hydrogens"])
        self.assertEqual(len(prop.added_uids), 2 + 1 + 4)
        self.assertEqual(sorted(prop.moved_uids), [36, 37])
        self.assertEqual(prop.deleted_uids, [])
        self.assertEqual((prop.ops[0].params["fragment_key"], prop.ops[0].params["spin_multiplicity"]), ("*OH", 2))

        ghost = ghost_geometry(prop, base)
        self.assertEqual(len(ghost.added), 7)
        self.assertEqual(len(ghost.moved), 2)
        self.assertFalse(ghost.deleted)

        with self.assertRaisesRegex(ValueError, r"edit 1 \(set_angle\)"):
            propose_edits(base, [{"kind": "set_angle", "params": {"indices": [0, 1], "target": 90}}])
        with self.assertRaisesRegex(ValueError, "no hcp"):
            propose_edits(base, [{"kind": "adsorb_fragment", "params": {"fragment": "CO", "site": "hcp"}}])

    def test_expand_builder_op_shorthands(self) -> None:
        from atmos_studio.core.molecular_builder import BUILDER_ACTIONS, expand_builder_op

        s = _library_molecule("CH4")
        kind, params = expand_builder_op(s, "graft_fragment", {"fragment": "-OH", "uids": [0], "label": "hydroxyl"})
        self.assertEqual((kind, params["replace_uid"], params["label"]), ("add_fragment", 0, "hydroxyl"))
        kind, params = expand_builder_op(s, "set_angle", {"indices": [0, 1, 2], "target": 100.0})
        self.assertEqual((kind, params["source"]), ("set_positions", "set_angle"))
        kind, params = expand_builder_op(s, "place_fragment", {"fragment": "H2O", "position": [15, 15, 15]})
        self.assertEqual(kind, "add_fragment")
        self.assertIn("declash", BUILDER_ACTIONS)
        for action, bad in (
            ("graft_fragment", {"fragment": "-OH", "indices": [0], "uids": [0]}),
            ("graft_fragment", {"fragment": "-OH", "indices": [0, 1]}),
            ("set_distance", {"indices": [0, 1], "target": 1.0, "speed": 3}),
            ("set_distance", {"indices": [0, 1]}),
            ("melt", {}),
        ):
            with self.subTest(action=action), self.assertRaises(ValueError):
                expand_builder_op(s, action, bad)


class TestScriptAndProject(unittest.TestCase):
    def test_builder_journal_script_and_project_round_trip(self) -> None:
        from ase.io import write

        from atmos_studio.core.edit_journal import export_journal_as_ase_script, replay_edit_journal
        from atmos_studio.core.edit_proposal import propose_edits
        from atmos_studio.core.project import build_project_dict, evaluate_project, read_unit_frames, save_project

        with tempfile.TemporaryDirectory(prefix="atmos_builder_") as tmp:
            td = Path(tmp)
            src = td / "input.vasp"
            write(str(src), _slab(co=True, fix_bottom=True), format="vasp", direct=True)
            unit = read_unit_frames(src)[0]
            bottom_z = float(_pos(unit)[:36, 2].min())
            ops = [
                {"kind": "adsorb_fragment", "params": {"fragment": "EC", "site": "fcc_hollow", "height": 2.2}},
                {"kind": "graft_fragment", "params": {"fragment": "-CH3", "indices": [38 + 6]}},
                {"kind": "set_distance", "params": {"indices": [_top_metal(unit), 36], "target": 2.0}},
                {"kind": "add_atom", "params": {"element": "C", "position": [1.0, 1.0, bottom_z - 3.5]}},
                {"kind": "cap_hydrogens", "params": {"indices": [51]}},
            ]
            prop = propose_edits(unit, ops)
            kinds = ["add_fragment", "add_fragment", "set_positions", "add_atom", "cap_hydrogens"]
            self.assertEqual([op.kind for op in prop.ops], kinds)

            edited, recorded = replay_edit_journal(unit, prop.ops)
            self.assertEqual(edited["symbols"], prop.after["symbols"])
            script = export_journal_as_ase_script(recorded, source_path="input.vasp", output_path="prepared.vasp")
            compile(script, "prepare.py", "exec")
            self.assertNotIn("atmos_studio", script)
            (td / "prepare.py").write_text(script, encoding="utf-8")
            proc = subprocess.run([sys.executable, "prepare.py"], cwd=str(td), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            back = read_unit_frames(td / "prepared.vasp")[0]
            self.assertEqual(back["symbols"], edited["symbols"])
            np.testing.assert_allclose(back["positions"], edited["positions"], atol=1e-8)
            self.assertEqual(back.get("fixed_axes"), edited.get("fixed_axes"))

            ppath = td / "input.atmos.json"
            save_project(ppath, build_project_dict(project_path=ppath, source_path=src, unit_structure=unit, edit_journal=prop.ops))
            raw = json.loads(ppath.read_text(encoding="utf-8"))
            self.assertEqual([op["kind"] for op in raw["edit_journal"]], kinds)
            self.assertEqual(raw["edit_journal"][0]["params"]["fragment_key"], "EC")
            self.assertEqual(Counter(evaluate_project(ppath).structure["symbols"]), Counter(edited["symbols"]))


class TestIsolation(unittest.TestCase):
    def test_builder_imports_and_plans_without_heavy_packages(self) -> None:
        code = (
            "import sys\n"
            "import atmos_studio.core.fragments, atmos_studio.core.molecular_builder\n"
            "from atmos_studio.core.molecular_builder import plan_cap_hydrogens, plan_graft_fragment, plan_set_distance\n"
            "s = {'symbols': ['C', 'C'], 'positions': [[5, 5, 5], [6.54, 5, 5]], "
            "'cell': [[20, 0, 0], [0, 20, 0], [0, 0, 20]], 'pbc': [False] * 3, 'has_cell': True}\n"
            "assert len(plan_cap_hydrogens(s, [0, 1]).added_positions) == 6\n"
            "plan_set_distance(s, 0, 1, 1.5)\n"
            "plan_graft_fragment(s, 0, 'EC')\n"
            f"for prefix in {HEAVY_PREFIXES!r}:\n"
            "    assert not any(m == prefix or m.startswith(prefix + '.') for m in sys.modules), prefix\n"
            "print('BUILDER_CLEAN_OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("BUILDER_CLEAN_OK", proc.stdout)

    def test_core_package_exposes_builder_names_lazily(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, atmos_studio.convert, atmos_studio.core as core\n"
                    "assert 'atmos_studio.core.molecular_builder' not in sys.modules\n"
                    "assert core.plan_cap_hydrogens.__module__ == 'atmos_studio.core.molecular_builder'\n"
                    "assert core.get_fragment('EC').key == 'EC'\n"
                    "assert set(core.__all__) >= {'plan_declash', 'list_fragments', 'FRAGMENT_CATEGORIES'}\n"
                    "print('LAZY_OK')"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("LAZY_OK", proc.stdout)


class TestBuilderEdgeCases(unittest.TestCase):
    def test_oxygen_lone_pair_fragments_adsorb_without_surface_clashes(self) -> None:
        from atmos_studio.core.molecular_builder import detect_surface_sites, plan_adsorbate_placement

        slab = _as_dict(_slab())
        top = next(s for s in detect_surface_sites(slab) if s.kind == "top")
        for key in ("DME", "C2H5OH", "CH3OH"):
            plan = plan_adsorbate_placement(slab, key, top, height=2.0)
            self.assertEqual(plan.clash_count, 0, f"{key} clashed on Pt(111): {plan.summary}")

    def test_partial_pbc_tilted_c_and_sheared_cell_and_half_ml_adsorbates(self) -> None:
        from ase.build import add_adsorbate, fcc111
        from atmos_studio.core.molecular_builder import _mic, detect_surface_sites, plan_adsorbate_placement

        # Partial PBC with tilted c vector must not leak lateral shifts
        cell = np.array([[2.8, 0.0, 0.0], [1.4, 2.42487, 0.0], [8.0, 0.0, 15.0]])
        np.testing.assert_allclose(_mic([0.0, 0.0, 12.0], cell, (True, True, False)), [0.0, 0.0, 12.0], atol=1e-9)

        # Sheared 2x2 Pt(111) cell (b' = b + 3a) must still detect all 4/12/4/4 sites
        pt2 = fcc111("Pt", size=(2, 2, 3), vacuum=8.0)
        sheared = pt2.copy()
        c = sheared.cell.array.copy()
        c[1] = c[1] + 3.0 * c[0]
        sheared.set_cell(c, scale_atoms=False)
        counts = Counter(s.kind for s in detect_surface_sites(_as_dict(sheared)))
        self.assertEqual(counts, Counter(top=4, bridge=12, fcc_hollow=4, hcp_hollow=4))

        # 0.5 ML CO on 2x2 Pt(111) must not classify CO layer as substrate
        cov = pt2.copy()
        add_adsorbate(cov, "C", 1.85, position=(0.0, 0.0))
        add_adsorbate(cov, "O", 3.00, position=(0.0, 0.0))
        add_adsorbate(cov, "C", 1.85, position=tuple(pt2.positions[-1, :2]))
        add_adsorbate(cov, "O", 3.00, position=tuple(pt2.positions[-1, :2]))
        cov_d = _as_dict(cov)
        sites = detect_surface_sites(cov_d)
        self.assertTrue(all(cov_d["symbols"][h] == "Pt" for s in sites for h in s.host_indices))

        # Periodic self-image clash check on small 1x1 Pt(111) slab with large DEC
        pt1 = _as_dict(fcc111("Pt", size=(1, 1, 3), vacuum=8.0))
        top1 = next(s for s in detect_surface_sites(pt1) if s.kind == "top")
        dec_plan = plan_adsorbate_placement(pt1, "DEC", top1, height=2.0)
        self.assertGreater(dec_plan.clash_count, 0)

    def test_dihedral_excludes_stationary_axis_atom_and_validation_rejects_bad_uids(self) -> None:
        from atmos_studio.core.edit_journal import normalize_edit_params
        from atmos_studio.core.fragments import get_fragment
        from atmos_studio.core.molecular_builder import plan_set_dihedral

        eth = get_fragment("C2H5OH")
        mol = {"symbols": list(eth.symbols), "positions": eth.coords.tolist(), "has_cell": False, "pbc": [False] * 3}
        plan = plan_set_dihedral(mol, 3, 0, 1, 2, 180.0)
        self.assertNotIn(0, plan.op_params["uids"])
        self.assertNotIn(1, plan.op_params["uids"])
        self.assertEqual(plan.op_params["uids"], [3])

        with self.assertRaises(ValueError):
            normalize_edit_params("cap_hydrogens", {"positions": [[0.0, 0.0, 1.0]], "parent_uids": [-1]})
        with self.assertRaises(ValueError):
            normalize_edit_params("set_positions", {"uids": np.array([1, 1]), "positions": [[0.0, 0.0, 1.0]]})


if __name__ == "__main__":
    unittest.main()
