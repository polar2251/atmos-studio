"""Energy and force labels must never describe a structure other than the one they are stored with."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import warnings

from ase import Atoms
from ase.build import bulk, fcc111
from ase.calculators.emt import EMT
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write
import numpy as np

from atmos_studio.convert import (
    atoms_to_neutral_dict,
    export_structure_file,
    read_structure_frames,
    slice_neutral_dict,
    transform_neutral_dict,
)
from atmos_studio.core.edit_journal import CommandUndoStack, apply_edit_op, bottom_layer_uids, replay_edit_journal
from atmos_studio.core.energy_labels import has_labels
from atmos_studio.core.frame_store import FrameStore


def _emt(atoms: Atoms) -> tuple[float, np.ndarray]:
    work = atoms.copy()
    work.calc = EMT()
    return work.get_potential_energy(), work.get_forces()


def _labelled(atoms: Atoms) -> Atoms:
    energy, forces = _emt(atoms)
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
    return atoms


def _rattled_cu() -> Atoms:
    atoms = bulk("Cu", cubic=True)
    atoms.rattle(0.08, seed=3)
    return _labelled(atoms)


def _edit(structure: dict, kind: str, params: dict):
    return apply_edit_op(structure, {"id": "e1", "kind": kind, "params": params}, undoable=True)


class TestEnergyLabels(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.source = self.dir / "cu.extxyz"
        write(self.source, _rattled_cu())
        self.unit = read_structure_frames(self.source, wrap=False)[0]

    def _exported(self, structure: dict) -> tuple[Atoms, dict]:
        out = self.dir / "out.extxyz"
        summary = export_structure_file(out, structure, scope="displayed")
        return read(out), summary

    def _assert_labels_match(self, atoms: Atoms) -> None:
        energy, forces = _emt(atoms)
        self.assertAlmostEqual(atoms.get_potential_energy(), energy, places=6)
        np.testing.assert_allclose(atoms.get_forces(), forces, atol=1e-6)

    def test_edits_that_change_the_structure_drop_labels_and_undo_restores_them(self) -> None:
        edits = [
            ("delete_atoms", {"uids": [0]}),
            ("substitute_element", {"uids": [0], "element": "Au"}),
            ("add_atom", {"element": "O", "position": [0.5, 0.5, 0.5]}),
            ("translate_atoms", {"uids": [0], "delta": [0.2, 0, 0]}),
            ("rotate_atoms", {"uids": [0, 1], "axis": [0, 0, 1], "angle_deg": 20}),
            ("set_positions", {"uids": [0], "positions": [[0.1, 0.1, 0.1]], "source": "quick_relax"}),
            ("add_vacuum", {"axis": 2, "vacuum": 5.0}),
            ("transform_cell", {"mode": "scale", "scale": [1.02, 1.02, 1.02]}),
            ("cleave_surface", {"hkl": [1, 0, 0], "layers": 2, "vacuum": 5.0}),
        ]
        for kind, params in edits:
            with self.subTest(kind=kind):
                stack = CommandUndoStack()
                result = _edit(self.unit, kind, params)
                stack.push(result.command)
                self.assertFalse(has_labels(result.structure))
                self.assertIn("energy/forces cleared", result.diagnostics.summary)
                self.assertIsNone(self._exported(result.structure)[0].calc)
                restored = stack.undo(result.structure)[0]
                for key in ("energy_ev", "forces", "vectors"):
                    self.assertEqual(restored[key], self.unit[key])
        self.assertTrue(has_labels(self.unit))

    def test_edits_that_keep_the_structure_keep_correct_labels(self) -> None:
        for kind, params in (
            ("set_fixed_atoms", {"uids": [0], "fixed": True}),
            ("transform_cell", {"mode": "center"}),
            ("transform_cell", {"mode": "wrap"}),
            ("make_supercell", {"matrix": [[2, 1, 0], [0, 1, 0], [0, 0, 1]]}),
        ):
            with self.subTest(kind=kind, params=params):
                atoms, _ = self._exported(_edit(self.unit, kind, params).structure)
                atoms.set_constraint()
                self._assert_labels_match(atoms)

    def test_replicated_structures_carry_the_energy_of_all_copies(self) -> None:
        for structure in (
            read_structure_frames(self.source, replicate=(2, 1, 3))[0],
            transform_neutral_dict(self.unit, replicate=(2, 1, 3)),
        ):
            atoms, _ = self._exported(structure)
            self.assertEqual(len(atoms), 24)
            self._assert_labels_match(atoms)

    def test_parts_of_a_structure_are_exported_without_labels(self) -> None:
        parts = {
            "fractional boundary": read_structure_frames(self.source, boundary=(0, 1.5, 0, 1, 0, 1))[0],
            "crop": transform_neutral_dict(self.unit, crop_z=(-1.0, 1.0)),
            "mask": slice_neutral_dict(self.unit, mask=[True, True, True, False]),
        }
        for name, structure in parts.items():
            with self.subTest(part=name):
                self.assertIn("forces", structure)  # still available for display
                atoms, summary = self._exported(structure)
                self.assertIsNone(atoms.calc)
                self.assertTrue(any("Energy and forces left out" in note for note in summary["notes"]))
        full = slice_neutral_dict(self.unit, mask=[True] * 4)
        self._assert_labels_match(self._exported(full)[0])

    def test_repeating_an_open_axis_drops_the_energy(self) -> None:
        open_c = {**self.unit, "pbc": [True, True, False]}
        self.assertAlmostEqual(
            transform_neutral_dict(open_c, replicate=(2, 1, 1))["energy_ev"], 2 * self.unit["energy_ev"]
        )
        self.assertNotIn("energy_ev", transform_neutral_dict(open_c, replicate=(1, 1, 2)))
        doubled = _edit(open_c, "make_supercell", {"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 2]]}).structure
        self.assertFalse(has_labels(doubled))

    def test_forces_without_energy_follow_the_same_rule(self) -> None:
        atoms = _rattled_cu()
        atoms.calc = SinglePointCalculator(atoms, forces=atoms.get_forces())
        atoms.pbc = (True, True, False)
        path = self.dir / "forces.extxyz"
        write(path, atoms)
        for rep, kept in (((2, 1, 1), True), ((1, 1, 2), False)):
            out, _ = self._exported(read_structure_frames(path, replicate=rep)[0])
            self.assertEqual(out.calc is not None, kept)

    def test_mcp_edit_reports_removed_labels(self) -> None:
        from atmos_studio.mcp_server import _tool_atmos_edit

        out = self.dir / "edited.extxyz"
        ops = [{"kind": "delete_atoms", "params": {"uids": [0]}}]
        reply = json.loads(_tool_atmos_edit({"path": str(self.source), "out": str(out), "ops": ops})[0]["text"])
        self.assertTrue(any("energy/forces removed" in note for note in reply["notes"]))
        self.assertIsNone(read(out).calc)


class TestSlabCells(unittest.TestCase):
    def test_slab_without_a_third_vector_keeps_its_periodicity(self) -> None:
        from atmos_studio.core.relax_worker import RelaxWorkerError, run_quick_relax
        from atmos_studio.core.semantic_query import compute_coordination_numbers

        slab = fcc111("Cu", (3, 3, 3))
        with self.assertWarnsRegex(UserWarning, "No c lattice vector"):
            neutral = atoms_to_neutral_dict(slab)
        self.assertTrue(neutral["has_cell"])
        self.assertEqual(neutral["pbc"], [True, True, False])
        self.assertEqual(sorted(set(compute_coordination_numbers(neutral)["cn"])), [9, 12])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slab.extxyz"
            write(path, slab)
            store = FrameStore(path=path)
            lazy = store[0]
            self.assertEqual(lazy["pbc"], [True, True, False])
            np.testing.assert_allclose(lazy["cell"], neutral["cell"], atol=1e-6)
            if hasattr(store, "close"):
                store.close()
        raw = {**neutral, "cell": slab.cell.array.tolist()}
        with self.assertRaisesRegex(RelaxWorkerError, "three independent lattice vectors"):
            run_quick_relax(raw, backend="ase_emt", max_steps=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertFalse(atoms_to_neutral_dict(Atoms("H2", [[0, 0, 0], [0, 0, 0.74]]))["has_cell"])

    def test_bottom_layers_of_a_slab_that_crosses_the_cell_face(self) -> None:
        slab = fcc111("Pt", (2, 2, 4), vacuum=8.0)
        slab.pbc = True
        slab.positions[:, 2] -= slab.positions[:, 2].min() + 0.02
        slab.wrap()
        self.assertEqual(bottom_layer_uids(atoms_to_neutral_dict(slab, wrap=False), 2), list(range(8)))

    def test_thermal_disorder_does_not_split_a_layer(self) -> None:
        slab = fcc111("Pb", (20, 20, 6), vacuum=8.0)
        for sigma in (0.1, 0.25, 0.3):
            work = slab.copy()
            work.rattle(sigma, seed=1)
            self.assertEqual(len(bottom_layer_uids(atoms_to_neutral_dict(work, wrap=False), 2)), 800)
        amorphous = Atoms("Si200", np.random.default_rng(0).random((200, 3)) * [12, 12, 12], cell=[12, 12, 30], pbc=True)
        self.assertEqual(len(bottom_layer_uids(atoms_to_neutral_dict(amorphous, wrap=False), 2)), 200)

    def test_closely_spaced_planes_are_separate_layers(self) -> None:
        planes = {
            "symbols": ["Cu"] * 8,
            "positions": [[0.0, 0.0, 3.0 + 0.48 * k] for k in range(8)],
            "cell": [[5.0, 0, 0], [0, 5.0, 0], [0, 0, 20.0]],
            "pbc": [True] * 3,
            "has_cell": True,
        }
        self.assertEqual(bottom_layer_uids(planes, 2), [0, 1])
        # A buckled layer thinner than one atomic layer stays whole
        planes["positions"] = [[0.0, 0.0, 3.0 + 2.2 * (k // 4) + 0.3 * (k % 4)] for k in range(8)]
        self.assertEqual(bottom_layer_uids(planes, 1), [0, 1, 2, 3])

    def test_cleave_reduces_indices_only_for_new_edits(self) -> None:
        cu = atoms_to_neutral_dict(bulk("Cu", cubic=True), wrap=False)
        params = {"layers": 3, "vacuum": 5.0}
        reduced = _edit(cu, "cleave_surface", {"hkl": [2, 2, 2], **params})
        reference = _edit(cu, "cleave_surface", {"hkl": [1, 1, 1], **params})
        self.assertEqual(reduced.op.params["hkl"], [1, 1, 1])
        self.assertEqual(reduced.structure["positions"], reference.structure["positions"])
        self.assertIn("vacuum on each side", reduced.diagnostics.summary)
        # An edit saved by an earlier version already holds its first uid and must give the same atoms as before
        from ase.build import surface

        saved = {"id": "e1", "kind": "cleave_surface", "params": {"hkl": [2, 2, 2], "first_uid": 4, **params}}
        old = surface(bulk("Cu", cubic=True), (2, 2, 2), 3, vacuum=5.0, periodic=True, tol=1e-10)
        np.testing.assert_allclose(replay_edit_journal(cu, [saved])[0]["positions"], old.positions, atol=1e-10)


class TestSurfaceOrientation(unittest.TestCase):
    """The requested side points up and the crystal is never mirrored, measured from the atoms alone."""

    CELL = np.array([[4.1, 0.0, 0.0], [0.7, 4.6, 0.0], [-0.5, 0.9, 5.2]])
    FRAC = np.array([[0.0, 0.0, 0.0], [0.31, 0.07, 0.12], [0.05, 0.36, 0.21], [0.16, 0.11, 0.43]])
    SYMBOLS = ("Cu", "O", "N", "C")

    def _bulk(self, left_handed: bool) -> dict:
        cell = self.CELL[[1, 0, 2]] if left_handed else self.CELL
        return {
            "symbols": list(self.SYMBOLS),
            "positions": (self.FRAC @ self.CELL).tolist(),
            "cell": cell.tolist(),
            "pbc": [True] * 3,
            "has_cell": True,
        }

    def _rotation(self, slab: dict) -> np.ndarray:
        """Map from bulk to slab directions, fitted to the three known bonds of a Cu atom."""
        bonds = (self.FRAC @ self.CELL)[1:]
        pos, cell = np.asarray(slab["positions"]), np.asarray(slab["cell"])
        symbols = np.array(slab["symbols"])
        shifts = [i * cell[0] + j * cell[1] for i in range(-3, 4) for j in range(-3, 4)]
        for start in pos[symbols == "Cu"]:
            found = []
            for el, bond in zip(self.SYMBOLS[1:], bonds):
                d = np.concatenate([pos[symbols == el] + s for s in shifts]) - start
                found.append(d[np.abs(np.linalg.norm(d, axis=1) - np.linalg.norm(bond)) < 1e-6])
            for a in found[0]:
                for b in found[1]:
                    for c in found[2]:
                        rot = np.linalg.solve(bonds, np.array([a, b, c]))
                        if np.allclose(rot @ rot.T, np.eye(3), atol=1e-5):
                            return rot
        raise AssertionError("no complete Cu environment in the slab")

    def test_every_facet_has_the_right_side_up_and_is_not_mirrored(self) -> None:
        from atmos_studio.core.slab_builder import cleave_custom_bulk_slab

        r = range(-2, 3)
        facets = [(h, k, l) for h in r for k in r for l in r if np.gcd.reduce([h, k, l]) == 1]
        self.assertEqual(len(facets), 98)
        for left in (False, True):
            bulk_dict = self._bulk(left)
            inv = np.linalg.inv(np.asarray(bulk_dict["cell"]))
            for hkl in facets:
                normal = inv @ np.array(hkl, dtype=float)
                normal /= np.linalg.norm(normal)
                edit = _edit(bulk_dict, "cleave_surface", {"hkl": list(hkl), "layers": 4, "vacuum": 5.0})
                built, _ = cleave_custom_bulk_slab(bulk_dict, hkl=hkl, layers=4, z_shift=0.0)
                for name, slab in (("edit", edit.structure), ("slab", built)):
                    with self.subTest(hkl=hkl, left_handed=left, path=name):
                        rot = self._rotation(slab)
                        self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=4)
                        np.testing.assert_allclose(normal @ rot, [0, 0, 1], atol=1e-4)

    def test_saved_edits_and_exported_scripts_reproduce_the_surface(self) -> None:
        from atmos_studio.core.edit_journal import export_journal_as_ase_script

        bulk_dict = self._bulk(True)
        result = _edit(bulk_dict, "cleave_surface", {"hkl": [1, -1, 0], "layers": 3, "vacuum": 5.0})
        replayed, _ = replay_edit_journal(bulk_dict, [json.loads(json.dumps(result.op.to_dict()))])
        np.testing.assert_allclose(replayed["positions"], result.structure["positions"], atol=1e-12)
        mirrored = _edit(self._bulk(False), "cleave_surface", {"hkl": [0, 0, -1], "layers": 3, "vacuum": 5.0})
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "in.extxyz", Path(tmp) / "out.extxyz"
            export_structure_file(src, self._bulk(False))
            script = export_journal_as_ase_script([mirrored.op], source_path=str(src), output_path=str(out))
            exec(compile(script, "script.py", "exec"), {"__name__": "__main__"})
            np.testing.assert_allclose(read(out).positions, mirrored.structure["positions"], atol=1e-5)


    def test_recorded_basis_must_belong_to_the_requested_surface(self) -> None:
        cu = atoms_to_neutral_dict(bulk("Cu", cubic=True), wrap=False)
        params = {"hkl": [1, 1, 1], "layers": 2, "vacuum": 5.0}
        flat = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        for basis in (5, [1, 2], [[1, 0], [0, 1, 0], [0, 0, 1]], [[10**30, 0, 0], [0, 1, 0], [0, 0, 1]], flat):
            with self.subTest(basis=basis), self.assertRaisesRegex(ValueError, "basis"):
                _edit(cu, "cleave_surface", {**params, "basis": basis})


class TestOpenCellScripts(unittest.TestCase):
    def test_scripts_match_the_journal_for_slabs_without_a_third_vector(self) -> None:
        from atmos_studio.core.edit_journal import export_journal_as_ase_script

        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "in.extxyz", Path(tmp) / "out.extxyz"
            slab = fcc111("Cu", (2, 2, 2))
            slab.info.update({"dft_energy": -5.0, "REF_energy": -5.0})
            slab.arrays["REF_forces"] = np.ones((len(slab), 3))
            write(src, slab)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                unit = read_structure_frames(src, wrap=False)[0]
            for kind, params in (
                ("add_vacuum", {"axis": 2, "vacuum": 5.0}),
                ("transform_cell", {"mode": "center"}),
                ("make_supercell", {"matrix": [[2, 0, 0], [0, 1, 0], [0, 0, 1]]}),
                ("translate_atoms", {"uids": [0], "delta": [0.1, 0, 0]}),
            ):
                with self.subTest(kind=kind):
                    result = _edit(unit, kind, params)
                    script = export_journal_as_ase_script([result.op], source_path=str(src), output_path=str(out))
                    exec(compile(script, "script.py", "exec"), {"__name__": "__main__"})
                    atoms = read(out)
                    np.testing.assert_allclose(atoms.cell.array, result.structure["cell"], atol=1e-5)
                    np.testing.assert_allclose(atoms.positions, result.structure["positions"], atol=1e-5)
                    self.assertFalse({"dft_energy", "REF_energy"} & set(atoms.info))
                    self.assertNotIn("REF_forces", atoms.arrays)


if __name__ == "__main__":
    unittest.main()
