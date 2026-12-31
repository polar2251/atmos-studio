"""Stable atom identity (uids / image_shifts), per-atom scalars, scalar queries and shared bond rules."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from atmos_studio.convert import (
    atoms_to_neutral_dict,
    neutral_dict_to_atoms,
    read_structure_frames,
    remap_atom_values_by_uid,
    remap_indices_by_uid,
    slice_neutral_dict,
    transform_neutral_dict,
)
from atmos_studio.core.semantic_query import (
    analyze_structure_semantics,
    compute_coordination_numbers,
    query_atoms,
)
from atmos_studio.core.topology import BondRules, compute_coordination_numbers_from_rules, compute_neighbor_lists
from atmos_studio.qt_gui import HAS_PYSIDE6
from atmos_studio.viewport3d import _find_bonds, find_coordination_polyhedra


def _small_cell_atoms():
    from ase import Atoms

    return Atoms(
        "CuCuO",
        scaled_positions=[[0.05, 0.2, 0.3], [0.5, 0.5, 0.5], [0.95, 0.7, 0.9]],
        cell=[4.0, 5.0, 6.0],
        pbc=True,
    )


def _assert_copies_consistent(tc: unittest.TestCase, payload: dict, home_pos: dict[int, np.ndarray]) -> None:
    """Every atom must sit at ``home_position[uid] + image_shift @ cell_of_home`` and (uid, shift) must be unique."""
    uids = payload["uids"]
    shifts = payload["image_shifts"]
    n = len(payload["symbols"])
    tc.assertEqual(len(uids), n)
    tc.assertEqual(len(shifts), n)
    keys = [(int(u), tuple(int(x) for x in s)) for u, s in zip(uids, shifts)]
    tc.assertEqual(len(set(keys)), n)
    cell0 = home_pos["__cell__"]
    for k, (u, s) in enumerate(keys):
        want = home_pos[u] + np.asarray(s, dtype=float) @ cell0
        np.testing.assert_allclose(payload["positions"][k], want, atol=1e-6)


class TestAtomIdentity(unittest.TestCase):
    def test_integer_repeat_tracks_uid_and_shift(self) -> None:
        base = atoms_to_neutral_dict(_small_cell_atoms())
        self.assertEqual(base["uids"], [0, 1, 2])
        self.assertEqual(base["image_shifts"], [[0, 0, 0]] * 3)
        home = {i: np.asarray(p) for i, p in enumerate(base["positions"])}
        home["__cell__"] = np.asarray(base["cell"])

        rep = atoms_to_neutral_dict(_small_cell_atoms(), replicate=(2, 1, 2))
        self.assertEqual(len(rep["symbols"]), 12)
        _assert_copies_consistent(self, rep, home)
        self.assertEqual(sorted(set(rep["uids"])), [0, 1, 2])

        rep2 = transform_neutral_dict(base, replicate=(1, 3, 1))
        _assert_copies_consistent(self, rep2, home)
        self.assertEqual(rep2["uids"], [0, 1, 2] * 3)
        self.assertEqual(rep2["image_shifts"], [[0, k, 0] for k in range(3) for _ in range(3)])

    def test_fractional_boundary_tracks_uid_and_shift(self) -> None:
        base = atoms_to_neutral_dict(_small_cell_atoms())
        home = {i: np.asarray(p) for i, p in enumerate(base["positions"])}
        home["__cell__"] = np.asarray(base["cell"])

        bnd = atoms_to_neutral_dict(_small_cell_atoms(), boundary=[[-0.1, 1.1], [0, 1], [0, 1]])
        # Cu0 (fa=0.05) gains a copy at 1.05, O2 (fa=0.95) gains a copy at -0.05
        self.assertEqual(len(bnd["symbols"]), 5)
        _assert_copies_consistent(self, bnd, home)
        keys = {(u, tuple(s)) for u, s in zip(bnd["uids"], bnd["image_shifts"])}
        self.assertIn((0, (1, 0, 0)), keys)
        self.assertIn((2, (-1, 0, 0)), keys)
        for u in (0, 1, 2):
            self.assertIn((u, (0, 0, 0)), keys)

        via_transform = transform_neutral_dict(base, boundary=[[-0.1, 1.1], [0, 1], [0, 1]])
        self.assertEqual(via_transform["uids"], bnd["uids"])
        self.assertEqual(via_transform["image_shifts"], bnd["image_shifts"])

    def test_wrap_unwrap_and_crop_keep_identity(self) -> None:
        from ase import Atoms

        mol = Atoms(
            "OHH",
            positions=[[0.1, 2.0, 2.0], [-0.65, 2.6, 2.0], [-0.65, 1.4, 2.0]],
            cell=[6.0, 6.0, 6.0],
            pbc=True,
        )
        mol.arrays["id"] = np.array([7, 3, 11])
        wrapped = atoms_to_neutral_dict(mol, wrap=True)
        unwrapped = atoms_to_neutral_dict(mol, unwrap=True)
        for p in (wrapped, unwrapped):
            self.assertEqual(p["uids"], [7, 3, 11])
            self.assertEqual(p["image_shifts"], [[0, 0, 0]] * 3)
        again = transform_neutral_dict(wrapped, unwrap=True)
        self.assertEqual(again["uids"], [7, 3, 11])
        self.assertEqual(again["image_shifts"], [[0, 0, 0]] * 3)

        rep = transform_neutral_dict(wrapped, replicate=(1, 1, 2))
        top = slice_neutral_dict(rep, crop_z=(4.0, 12.0))
        self.assertEqual(top["uids"], [7, 3, 11])
        self.assertEqual(top["image_shifts"], [[0, 0, 1]] * 3)

    def test_lammps_ids_become_uids_only_when_valid(self) -> None:
        atoms = _small_cell_atoms()
        atoms.arrays["id"] = np.array([101, 5, 42])
        self.assertEqual(atoms_to_neutral_dict(atoms)["uids"], [101, 5, 42])
        rep = atoms_to_neutral_dict(atoms, replicate=(2, 1, 1))
        self.assertEqual(rep["uids"], [101, 5, 42, 101, 5, 42])
        self.assertEqual(rep["image_shifts"][3:], [[1, 0, 0]] * 3)

        dup = _small_cell_atoms()
        dup.arrays["id"] = np.array([4, 4, 9])
        self.assertEqual(atoms_to_neutral_dict(dup)["uids"], [0, 1, 2])

    def test_remap_helpers(self) -> None:
        base = atoms_to_neutral_dict(_small_cell_atoms())
        bnd = transform_neutral_dict(base, boundary=[[-0.1, 1.1], [0, 1], [0, 1]])
        keys = list(zip(bnd["uids"], (tuple(s) for s in bnd["image_shifts"])))
        home0 = keys.index((0, (0, 0, 0)))
        copy0 = keys.index((0, (1, 0, 0)))
        home2 = keys.index((2, (0, 0, 0)))

        self.assertEqual(remap_indices_by_uid(base, bnd, [2, 0, 0]), [home2, home0])
        colors = remap_atom_values_by_uid(base, bnd, {0: "#336699"})
        self.assertEqual(colors, {home0: "#336699", copy0: "#336699"})
        # Back to the unit cell: the extra copy collapses onto its home atom
        self.assertEqual(remap_indices_by_uid(bnd, base, [copy0]), [0])


class TestScalars(unittest.TestCase):
    def test_scalars_survive_load_boundary_and_back_to_atoms(self) -> None:
        from ase.io import write

        atoms = _small_cell_atoms()
        atoms.arrays["charges"] = np.array([0.4, 0.6, -1.0])
        atoms.arrays["bader"] = np.array([10.5, 10.4, 6.9])
        atoms.arrays["type"] = np.array([1, 1, 2])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cell.extxyz"
            write(p, atoms, format="extxyz")
            base = read_structure_frames(p)[0]
            bnd = read_structure_frames(p, boundary=[[-0.1, 1.1], [0, 1], [0, 1]])[0]

        sc = base["scalars"]
        np.testing.assert_allclose(sc["charge"], [0.4, 0.6, -1.0])
        np.testing.assert_allclose(sc["bader"], [10.5, 10.4, 6.9])
        self.assertEqual(sc["type"], [1, 1, 2])

        self.assertEqual(len(bnd["symbols"]), 5)
        for name, col in base["scalars"].items():
            self.assertEqual(len(bnd["scalars"][name]), 5)
            for k, u in enumerate(bnd["uids"]):
                self.assertEqual(bnd["scalars"][name][k], col[u])

        back = neutral_dict_to_atoms(bnd)
        want_q = [base["scalars"]["charge"][u] for u in bnd["uids"]]
        np.testing.assert_allclose(back.get_initial_charges(), want_q)
        np.testing.assert_allclose(back.arrays["bader"], [base["scalars"]["bader"][u] for u in bnd["uids"]])
        self.assertEqual(back.arrays["type"].tolist(), [base["scalars"]["type"][u] for u in bnd["uids"]])

    def test_signed_magmom_and_vectors_untouched(self) -> None:
        atoms = _small_cell_atoms()
        atoms.set_initial_magnetic_moments([2.0, -1.5, 0.0])
        p = atoms_to_neutral_dict(atoms, replicate=(1, 2, 1))
        self.assertEqual(p["scalars"]["magmom"], [2.0, -1.5, 0.0] * 2)
        self.assertNotIn("uids", p.get("vectors", {}))
        self.assertNotIn("scalars", p.get("vectors", {}))
        self.assertNotIn("image_shifts", p.get("vectors", {}))


def _mn_oxide_with_scalars() -> dict:
    d = 1.95
    symbols = ["Mn", "O", "O", "O", "O", "O", "O", "Mn", "O", "O", "O", "O", "O"]
    positions = [
        [2.0, 6.0, 6.0], [2.0 + d, 6.0, 6.0], [2.0 - d, 6.0, 6.0], [2.0, 6.0 + d, 6.0],
        [2.0, 6.0 - d, 6.0], [2.0, 6.0, 6.0 + d], [2.0, 6.0, 6.0 - d],
        [10.0, 6.0, 6.0], [10.0 + d, 6.0, 6.0], [10.0 - d, 6.0, 6.0], [10.0, 6.0 + d, 6.0],
        [10.0, 6.0 - d, 6.0], [10.0, 6.0, 6.0 + d],
    ]
    forces = [[0.0, 0.0, 0.0] for _ in symbols]
    forces[7] = [0.0, 0.0, 0.45]
    charges = [1.6] + [-0.7] * 6 + [1.2] + [-0.3] * 5
    return {
        "symbols": symbols,
        "positions": positions,
        "forces": forces,
        "cell": [[16.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        "pbc": [True, True, True],
        "has_cell": True,
        "uids": list(range(1, len(symbols) + 1)),
        "scalars": {"charge": charges, "bader": [float(i) for i in range(len(symbols))]},
    }


class TestScalarQueries(unittest.TestCase):
    def test_scalar_fnorm_uid_and_fractional_queries(self) -> None:
        s = _mn_oxide_with_scalars()
        self.assertEqual(query_atoms(s, "charge<-0.5"), [1, 2, 3, 4, 5, 6])
        self.assertEqual(query_atoms(s, "q<-0.5"), [1, 2, 3, 4, 5, 6])
        self.assertEqual(query_atoms(s, "fnorm>0.2"), [7])
        self.assertEqual(query_atoms(s, "force>0.2"), [7])
        self.assertEqual(query_atoms(s, "uid=3"), [2])
        self.assertEqual(query_atoms(s, "bader>=11"), [11, 12])
        self.assertEqual(query_atoms(s, "fc>0.6"), [5, 12])
        self.assertEqual(query_atoms(s, "frac_x>0.5 & elem=Mn"), [7])

    def test_missing_or_unknown_property_raises_clearly(self) -> None:
        s = _mn_oxide_with_scalars()
        with self.assertRaisesRegex(ValueError, "Unknown query key 'bogus'"):
            query_atoms(s, "bogus>1")
        with self.assertRaisesRegex(ValueError, "'energy' is not present"):
            query_atoms(s, "energy<0")
        no_forces = {k: v for k, v in s.items() if k != "forces"}
        with self.assertRaisesRegex(ValueError, "not present"):
            query_atoms(no_forces, "fnorm>0.1")
        no_cell = {k: v for k, v in s.items() if k not in ("cell", "has_cell", "pbc")}
        with self.assertRaisesRegex(ValueError, "not present"):
            query_atoms(no_cell, "fc>0.5")

        # Built-in findings never trip over absent properties
        for neutral in (s, no_forces, no_cell, {k: v for k, v in s.items() if k != "scalars"}):
            sem = analyze_structure_semantics(neutral)
            self.assertIsInstance(sem, dict)


def _mn_with_long_apical_o() -> dict:
    """One Mn with five O at 1.95 A and a sixth O at 2.40 A in a large periodic box."""
    c = 6.0
    d = 1.95
    return {
        "symbols": ["Mn", "O", "O", "O", "O", "O", "O"],
        "positions": [
            [c, c, c], [c + d, c, c], [c - d, c, c], [c, c + d, c], [c, c - d, c], [c, c, c + d], [c, c, c - 2.40],
        ],
        "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        "pbc": [True, True, True],
        "has_cell": True,
    }


def _mn_o_bond_count(bi: np.ndarray, bj: np.ndarray, symbols: list[str]) -> int:
    return sum(1 for a, b in zip(bi.tolist(), bj.tolist()) if {symbols[a], symbols[b]} == {"Mn", "O"})


class TestTopology(unittest.TestCase):
    def test_bond_rules_validation_and_roundtrip(self) -> None:
        r = BondRules(preset="unified", pair_cutoffs={"O-Mn": 2.2, ("Fe", "O"): [1.5, 2.3]})
        self.assertEqual(r.pair_range("Mn", "O"), (0.0, 2.2))
        self.assertEqual(r.pair_range("O", "Fe"), (1.5, 2.3))
        self.assertEqual(BondRules.from_dict(r.to_dict()), r)
        self.assertEqual(BondRules().preset, "unified")
        self.assertTrue(BondRules().is_unified)
        self.assertFalse(BondRules(preset="legacy_v1").is_unified)
        self.assertTrue(BondRules(preset="legacy_v1", pair_cutoffs={"Mn-O": 2.2}).is_unified)
        with self.assertRaises(ValueError):
            BondRules(preset="vesta")
        with self.assertRaises(ValueError):
            BondRules(pair_cutoffs={"Mn-O": (2.3, 2.2)})
        with self.assertRaises(ValueError):
            BondRules(pair_cutoffs={"MnO": 2.2})

    def test_legacy_v1_parity(self) -> None:
        legacy_rules = BondRules(preset="legacy_v1")
        for neutral in (_mn_with_long_apical_o(), _mn_oxide_with_scalars()):
            legacy = compute_coordination_numbers(neutral)
            explicit = compute_coordination_numbers(neutral, bond_rules=legacy_rules)
            self.assertEqual(legacy["cn"], explicit["cn"])
            self.assertEqual(
                query_atoms(neutral, "elem=Mn & cn<6"),
                query_atoms(neutral, "elem=Mn & cn<6", bond_rules=legacy_rules),
            )
            cfg = {"mode": "auto", "enabled": True, "covalent_tolerance": 1.2}
            bi0, bj0 = _find_bonds(neutral["symbols"], neutral["positions"], cfg)
            bi1, bj1 = _find_bonds(neutral["symbols"], neutral["positions"], cfg, bond_rules=legacy_rules)
            self.assertEqual(bi0.tolist(), bi1.tolist())
            self.assertEqual(bj0.tolist(), bj1.tolist())
            p0 = find_coordination_polyhedra(neutral["symbols"], neutral["positions"], cell_vecs=neutral["cell"])
            p1 = find_coordination_polyhedra(
                neutral["symbols"], neutral["positions"], cell_vecs=neutral["cell"], bond_rules=legacy_rules
            )
            self.assertEqual([len(p["vertices"]) for p in p0], [len(p["vertices"]) for p in p1])

        apical = _mn_with_long_apical_o()
        self.assertEqual(compute_coordination_numbers(apical)["cn"][0], 6)
        self.assertEqual(query_atoms(apical, "elem=Mn & cn<6"), [])

    def test_unified_mn_o_cutoff_drives_bonds_cn_and_polyhedra(self) -> None:
        neutral = _mn_with_long_apical_o()
        syms = neutral["symbols"]
        rules = BondRules(preset="unified", pair_cutoffs={"Mn-O": (0.0, 2.2)})

        self.assertEqual(compute_coordination_numbers(neutral, bond_rules=rules)["cn"][0], 5)
        self.assertEqual(query_atoms(neutral, "elem=Mn & cn<6", bond_rules=rules), [0])
        self.assertEqual(query_atoms(neutral, "elem=Mn & cn=5", bond_rules=rules), [0])
        cn_direct = compute_coordination_numbers_from_rules(
            syms, neutral["positions"], cell=neutral["cell"], pbc=neutral["pbc"], rules=rules
        )
        self.assertEqual(cn_direct[0], 5)
        self.assertNotIn(6, compute_neighbor_lists(syms, neutral["positions"], cell=neutral["cell"], pbc=neutral["pbc"], rules=rules)[0])

        cfg = {"mode": "auto", "enabled": True, "covalent_tolerance": 1.2}
        self.assertEqual(_mn_o_bond_count(*_find_bonds(syms, neutral["positions"], cfg), syms), 6)
        self.assertEqual(_mn_o_bond_count(*_find_bonds(syms, neutral["positions"], cfg, bond_rules=rules), syms), 5)

        legacy_poly = find_coordination_polyhedra(syms, neutral["positions"], cell_vecs=neutral["cell"])
        unified_poly = find_coordination_polyhedra(syms, neutral["positions"], cell_vecs=neutral["cell"], bond_rules=rules)
        self.assertEqual([len(p["vertices"]) for p in legacy_poly], [6])
        self.assertEqual([len(p["vertices"]) for p in unified_poly], [5])

        # A minimum distance also applies: excluding the short Mn-O contacts leaves only the 2.40 A O
        window = BondRules(pair_cutoffs={"Mn-O": (2.0, 2.5)})
        self.assertEqual(compute_coordination_numbers(neutral, bond_rules=window)["cn"][0], 1)
        self.assertEqual(_mn_o_bond_count(*_find_bonds(syms, neutral["positions"], cfg, bond_rules=window), syms), 1)

    def test_default_unified_parity_across_cn_auto_bonds_polyhedra_and_project(self) -> None:
        from atmos_studio.convert import atoms_to_neutral_dict, read_structure
        from atmos_studio.core.document import Document
        from atmos_studio.core.project import build_project_dict, evaluate_project, save_project

        default_rules = BondRules()
        self.assertTrue(default_rules.is_unified)
        self.assertFalse(default_rules.is_customized)
        self.assertTrue(BondRules(preset="chemical_v2").is_customized)
        self.assertTrue(BondRules(tolerance=1.35).is_customized)
        self.assertTrue(BondRules(max_cutoff=2.6).is_customized)
        self.assertTrue(BondRules(pair_cutoffs={"Mn-O": 2.2}).is_customized)
        # Legacy preset ignores leftover tolerance / max_cutoff (is_customized always implies is_unified)
        legacy_leftover = BondRules(preset="legacy_v1", tolerance=1.35, max_cutoff=3.5)
        self.assertFalse(legacy_leftover.is_unified)
        self.assertFalse(legacy_leftover.is_customized)
        self.assertTrue(BondRules(preset="legacy_v1", pair_cutoffs={"Mn-O": 2.2}).is_customized)
        # Mn-O at 2.60 A must NOT be counted under legacy_v1 with leftover tolerance=1.35
        mn_far = _mn_with_long_apical_o()
        mn_far["positions"][6] = [6.0, 6.0, 6.0 - 2.60]
        legacy_plain = BondRules(preset="legacy_v1")
        self.assertEqual(
            compute_coordination_numbers(mn_far, bond_rules=legacy_leftover)["cn"],
            compute_coordination_numbers(mn_far, bond_rules=legacy_plain)["cn"],
        )
        bi_lp, bj_lp = _find_bonds(mn_far["symbols"], mn_far["positions"], {"mode": "auto", "enabled": True}, bond_rules=legacy_plain)
        bi_ll, bj_ll = _find_bonds(mn_far["symbols"], mn_far["positions"], {"mode": "auto", "enabled": True}, bond_rules=legacy_leftover)
        self.assertEqual(bi_lp.tolist(), bi_ll.tolist())
        self.assertEqual(bj_lp.tolist(), bj_ll.tolist())

        # 1. Oxide CN parity (BaTiO3 Ti=6): raw CIF == default BondRules == GUI Document == saved .atmos.json
        batio3_path = Path(__file__).resolve().parents[1] / "examples" / "04_perovskite_BaTiO3_2x2x2.cif"
        neutral = atoms_to_neutral_dict(read_structure(batio3_path))
        ti_indices = [i for i, s in enumerate(neutral["symbols"]) if s == "Ti"]
        self.assertTrue(ti_indices)
        cn_raw = compute_coordination_numbers(neutral)["cn"]
        cn_default = compute_coordination_numbers(neutral, bond_rules=default_rules)["cn"]
        cn_doc = compute_coordination_numbers(neutral, bond_rules=Document().bond_rules)["cn"]
        self.assertEqual([cn_raw[i] for i in ti_indices], [6] * len(ti_indices))
        self.assertEqual(cn_default, cn_raw)
        self.assertEqual(cn_doc, cn_raw)

        with tempfile.TemporaryDirectory(prefix="atmos_s5_cn_parity_") as td:
            proj_path = Path(td) / "batio3_default.atmos.json"
            proj = build_project_dict(
                source_path=batio3_path,
                unit_structure=neutral,
                project_path=proj_path,
                bond_rules=Document().bond_rules,
            )
            save_project(proj_path, proj)
            ev = evaluate_project(proj_path)
            cn_proj = compute_coordination_numbers(ev.structure)["cn"]
            self.assertEqual([cn_proj[i] for i in ti_indices], [6] * len(ti_indices))

        # 2. Auto-mode bond style settings (covalent_tolerance / cutoffs) match under default BondRules vs None
        jt = _mn_with_long_apical_o()
        # Move apical O to 2.18 A from Mn at [6,6,6] (Jahn-Teller): excluded by tol=1.05 (~2.15 A) and polyhedra cutoff=2.1
        jt["positions"][6] = [6.0, 6.0, 6.0 - 2.18]
        auto_tight = {"mode": "auto", "enabled": True, "covalent_tolerance": 1.05}
        bi_cli, bj_cli = _find_bonds(jt["symbols"], jt["positions"], auto_tight)
        bi_def, bj_def = _find_bonds(jt["symbols"], jt["positions"], auto_tight, bond_rules=default_rules)
        self.assertEqual(bi_cli.tolist(), bi_def.tolist())
        self.assertEqual(bj_cli.tolist(), bj_def.tolist())
        self.assertEqual(_mn_o_bond_count(bi_def, bj_def, jt["symbols"]), 5)

        # 3. Polyhedra style cutoff honored identically under default BondRules vs None, overridden when customized
        poly_style = {"polyhedra": {"cutoff": 2.1}}
        p_cli = find_coordination_polyhedra(jt["symbols"], jt["positions"], style=poly_style, cell_vecs=jt["cell"])
        p_def = find_coordination_polyhedra(
            jt["symbols"], jt["positions"], style=poly_style, cell_vecs=jt["cell"], bond_rules=default_rules
        )
        p_cust = find_coordination_polyhedra(
            jt["symbols"],
            jt["positions"],
            style=poly_style,
            cell_vecs=jt["cell"],
            bond_rules=BondRules(pair_cutoffs={"Mn-O": (0.0, 2.3)}),
        )
        self.assertEqual([len(p["vertices"]) for p in p_cli], [5])
        self.assertEqual([len(p["vertices"]) for p in p_def], [5])
        self.assertEqual([len(p["vertices"]) for p in p_cust], [6])


def _process_until(app, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestGuiBoundaryKeepsAtomState(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_identity_test_settings_")
        cls._orig_qs_format = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls._qs_tmp_dir.name)
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        QSettings.setDefaultFormat(cls._orig_qs_format)
        cls._qs_tmp_dir.cleanup()

    def test_boundary_change_remaps_selection_overrides_and_lights(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win.chk_auto_preview.setChecked(False)
            cu_p = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
            win.open_path(str(cu_p))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            base = win._structure_cache
            n_base = len(base["symbols"])
            self.assertGreaterEqual(n_base, 2)
            uid_a, uid_b = base["uids"][0], base["uids"][1]

            win._selected_atoms = {0, 1}
            win._selection_order = [1, 0]
            win._custom_atom_colors[0] = "#2E7D5B"
            win._custom_atom_materials[1] = "metal"
            win._light_atom_indices = {1}
            win._style_light_entries = [{"index": 1, "energy": 2.0}]
            win._annotations.append({"kind": "distance", "indices": [0, 1]})
            win._record_history_snapshot()

            win.spin_rep_min_x.setValue(-0.1)
            win.spin_rep_x.setValue(1.1)
            win._schedule_inspect()
            self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) > n_base))
            new = win._structure_cache
            keys = list(zip(new["uids"], (tuple(s) for s in new["image_shifts"])))
            home_a = keys.index((uid_a, (0, 0, 0)))
            home_b = keys.index((uid_b, (0, 0, 0)))
            copies_a = {j for j, k in enumerate(keys) if k[0] == uid_a}
            copies_b = {j for j, k in enumerate(keys) if k[0] == uid_b}

            self.assertEqual(win._selected_atoms, {home_a, home_b})
            self.assertEqual(win._selection_order, [home_b, home_a])
            self.assertEqual(set(win._custom_atom_colors), copies_a)
            self.assertTrue(all(v == "#2E7D5B" for v in win._custom_atom_colors.values()))
            self.assertEqual(set(win._custom_atom_materials), copies_b)
            self.assertEqual(win._light_atom_indices, {home_b})
            self.assertEqual([e["index"] for e in win._style_light_entries], [home_b])
            self.assertEqual([e["index"] for e in win._build_light_sources_list()], [home_b])
            self.assertEqual([e["index"] for e in win._vp_scene.light_sources], [home_b])
            dist = [a for a in win._annotations if a.get("kind") == "distance"]
            self.assertEqual([a["indices"] for a in dist], [[home_a, home_b]])

            # Undo restores pre-expansion boundary, light indices, style light entries, and scene lights
            win._record_history_snapshot()
            win.undo()
            self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) == n_base))
            self.assertEqual(win._light_atom_indices, {1})
            self.assertEqual([e["index"] for e in win._style_light_entries], [1])
            self.assertEqual([e["index"] for e in win._build_light_sources_list()], [1])
            self.assertEqual([e["index"] for e in win._vp_scene.light_sources], [1])
        finally:
            win.close()
            self.app.processEvents()

    def test_double_transform_ghost_merge_nan_scalars_and_ckdtree_min_cutoff(self) -> None:
        from ase import Atoms
        from ase.build import bulk
        import numpy as np
        from atmos_studio.convert import atoms_to_neutral_dict, neutral_dict_to_atoms, transform_neutral_dict
        from atmos_studio.core.semantic_query import query_atoms
        from atmos_studio.core.topology import BondRules, compute_neighbor_lists
        from atmos_studio.viewport3d import _find_bonds, merge_ghost_structure

        # 1. Double replication keeps (uid, image_shift) unique
        cu = atoms_to_neutral_dict(bulk("Cu", "fcc", a=3.61, cubic=True))
        rep1 = transform_neutral_dict(cu, replicate=(2, 1, 1))
        rep2 = transform_neutral_dict(rep1, replicate=(2, 1, 1))
        keys2 = list(zip(rep2["uids"], (tuple(s) for s in rep2["image_shifts"])))
        self.assertEqual(len(keys2), len(set(keys2)))

        # 2. merge_ghost_structure pads uids, image_shifts, and scalars
        a = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[8, 8, 8], pbc=True)
        a.arrays["charge"] = np.array([0.5, float("nan")], dtype=float)
        a.arrays["flag_bool"] = np.array([True, False], dtype=bool)
        a.arrays["label_str"] = np.array(["s1", "s2"])
        a.arrays["mat2d"] = np.zeros((2, 2), dtype=float)
        d = atoms_to_neutral_dict(a)
        self.assertIn("charge", d["scalars"])
        self.assertIsNone(d["scalars"]["charge"][1])
        for bad_k in ("flag_bool", "label_str", "mat2d"):
            self.assertNotIn(bad_k, d["scalars"])
        self.assertEqual(query_atoms(d, "charge>0.1"), [0])
        merged = merge_ghost_structure(d, d)
        self.assertEqual(len(merged["uids"]), 4)
        self.assertEqual(len(merged["image_shifts"]), 4)
        self.assertEqual(len(merged["scalars"]["charge"]), 4)
        self.assertEqual(query_atoms(merged, "charge>0.1"), [0])
        rb = neutral_dict_to_atoms(merged)
        self.assertEqual(len(rb), 2)

        # 3. Large system (N >= 400) exercises cKDTree branch with non-zero min_cutoff
        big = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((5, 5, 5))  # 500 atoms, NN ~2.55 A
        pos = big.get_positions()
        syms = big.get_chemical_symbols()
        rules_excl = BondRules(preset="unified", pair_cutoffs={"Cu-Cu": (2.7, 3.0)})
        nbrs = compute_neighbor_lists(syms, pos, cell=big.cell.array, pbc=[True, True, True], rules=rules_excl)
        self.assertTrue(all(len(nl) == 0 for nl in nbrs))
        bi, bj = _find_bonds(syms, pos, {"mode": "auto", "enabled": True}, bond_rules=rules_excl)
        self.assertEqual(len(bi), 0)
        self.assertEqual(len(bj), 0)

    def test_trajectory_frame_switch_remaps_permuted_uids(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        f0 = {
            "symbols": ["O", "O"],
            "positions": [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            "uids": [10, 20],
            "image_shifts": [[0, 0, 0], [0, 0, 0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        f1 = {
            "symbols": ["O", "O"],
            "positions": [[3.1, 0.0, 0.0], [0.1, 0.0, 0.0]],
            "uids": [20, 10],
            "image_shifts": [[0, 0, 0], [0, 0, 0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda payload: None  # type: ignore[method-assign]
        try:
            win._trajectory_frames = [dict(f0), dict(f1)]
            win._trajectory_index = 0
            win._structure_cache = dict(f0)
            win._rebuild_viewport(reset_camera=True, trigger_preview=False, record_undo=False)
            win._selected_atoms = {0}
            win._selection_order = [0]
            win._custom_atom_colors[0] = "#2E7D5B"
            win._light_atom_indices = {0}

            # Scrub to frame 1 where uid=10 moved from index 0 -> index 1
            win._on_frame_slider_changed(1)
            self.app.processEvents()
            self.assertEqual(win._selected_atoms, {1})
            self.assertEqual(win._selection_order, [1])
            self.assertEqual(win._custom_atom_colors, {1: "#2E7D5B"})
            self.assertEqual(win._light_atom_indices, {1})
        finally:
            win.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
