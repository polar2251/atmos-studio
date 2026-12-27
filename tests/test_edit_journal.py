"""L1 structure edits: edit kinds, uid lineage, PBC diagnostics, compact undo, script export and persistence."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
GUI_PREFIXES = ("PySide6", "PyQt5", "PyQt6", "bpy", "tkinter", "OpenGL", "atmos_studio.qt_gui", "atmos_studio.gui")


def _snap(structure) -> str:
    return json.dumps(structure, sort_keys=True)


def _pt_co_atoms():
    """Pt(111) 3x3x4 slab (bottom two layers FixAtoms) with an upright CO on top: C uid 36, O uid 37."""
    from ase import Atoms
    from ase.build import fcc111
    from ase.constraints import FixAtoms

    slab = fcc111("Pt", size=(3, 3, 4), vacuum=8.0)
    top = slab.positions[int(np.argmax(slab.positions[:, 2]))]
    slab += Atoms("CO", positions=[top + [0.0, 0.0, 1.85], top + [0.0, 0.0, 1.85 + 1.15]])
    bottom = np.argsort(slab.positions[:36, 2], kind="stable")[:18]
    slab.set_constraint(FixAtoms(indices=[int(i) for i in bottom]))
    return slab


def _pt_co_dict():
    from atmos_studio.convert import atoms_to_neutral_dict

    return atoms_to_neutral_dict(_pt_co_atoms(), wrap=False)


def _box(positions, symbols=None, *, pbc=True, length=10.0):
    n = len(positions)
    return {
        "symbols": list(symbols or ["H"] * n),
        "positions": [[float(v) for v in p] for p in positions],
        "cell": [[length, 0.0, 0.0], [0.0, length, 0.0], [0.0, 0.0, length]],
        "pbc": [pbc] * 3,
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(n)),
        "image_shifts": [[0, 0, 0] for _ in range(n)],
    }


def _apply(structure, kind, params, **kw):
    from atmos_studio.core.edit_journal import EditOp, apply_edit_op

    return apply_edit_op(structure, EditOp(id="op_t", kind=kind, params=params), **kw)


def _pos(structure) -> np.ndarray:
    return np.asarray(structure["positions"], dtype=float)


class TestImportsAndOps(unittest.TestCase):
    def test_edit_layer_has_no_gui_or_blender_imports(self) -> None:
        for rel in ("atmos_studio/core/edit_journal.py", "atmos_studio/core/document.py"):
            tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
            names: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names.extend(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names.append(node.module)
            bad = [m for m in names if any(m == p or m.startswith(p + ".") for p in GUI_PREFIXES)]
            self.assertEqual(bad, [], rel)
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys\n"
                    "import atmos_studio.core.edit_journal, atmos_studio.core.document, atmos_studio.core.project\n"
                    f"for prefix in {GUI_PREFIXES!r}:\n"
                    "    assert not any(m == prefix or m.startswith(prefix + '.') for m in sys.modules), prefix\n"
                    "print('EDIT_LAYER_CLEAN_OK')"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("EDIT_LAYER_CLEAN_OK", proc.stdout)

    def test_edit_op_validation_and_json_round_trip(self) -> None:
        from atmos_studio.core.edit_journal import EDIT_KINDS, EditOp, edit_ops_from_dicts, edit_ops_to_dicts

        self.assertEqual(len(EDIT_KINDS), 13)
        op = EditOp(id="op_1", kind="make_supercell", params={"reps": [2, 2, 1]})
        self.assertEqual(op.params["matrix"], [[2, 0, 0], [0, 2, 0], [0, 0, 1]])
        self.assertIsNone(op.params["first_uid"])
        self.assertEqual(op.lineage, "1:k")
        again = edit_ops_from_dicts(json.loads(json.dumps(edit_ops_to_dicts([op]))))
        self.assertEqual(again[0].to_dict(), op.to_dict())

        fixed = EditOp(id="op_2", kind="set_fixed_atoms", params={"uids": [3], "fixed": True})
        self.assertEqual(fixed.params, {"uids": [3], "fixed": [True, True, True], "mode": "set"})
        for kind, params in (
            ("explode", {}),
            ("delete_atoms", {"uids": []}),
            ("delete_atoms", {"uids": [1], "extra": 2}),
            ("substitute_element", {"uids": [1], "element": "Xx"}),
            ("make_supercell", {"matrix": [[1, 0, 0], [0, 1, 0], [0, 0, 0]]}),
            ("make_supercell", {"reps": [2, 1, 1], "matrix": [[2, 0, 0], [0, 1, 0], [0, 0, 1]]}),
            ("rotate_atoms", {"uids": [1], "axis": [0, 0, 0], "angle_deg": 90}),
            ("add_vacuum", {"vacuum": -1.0}),
            ("transform_cell", {"mode": "twist"}),
        ):
            with self.assertRaises(ValueError, msg=kind):
                EditOp(id="op_x", kind=kind, params=params)
        with self.assertRaisesRegex(ValueError, "duplicate op id"):
            edit_ops_from_dicts([op.to_dict(), op.to_dict()])

    def test_single_frame_guard(self) -> None:
        from atmos_studio.core.document import Document
        from atmos_studio.core.edit_journal import require_single_frame

        require_single_frame(1)
        with self.assertRaisesRegex(ValueError, "3 frames"):
            require_single_frame(3)
        doc = Document(n_frames=5)
        doc.set_base_unit_structure(_box([[1, 1, 1]]))
        with self.assertRaisesRegex(ValueError, "single structure"):
            doc.apply_edit("delete_atoms", {"uids": [0]})
        self.assertEqual(doc.edit_journal, [])

    def test_expanded_structures_are_rejected(self) -> None:
        from atmos_studio.convert import transform_neutral_dict

        expanded = transform_neutral_dict(_box([[1, 1, 1], [5, 5, 5]]), replicate=(2, 1, 1), wrap=False)
        with self.assertRaisesRegex(ValueError, "unit structure"):
            _apply(expanded, "delete_atoms", {"uids": [0]})


class TestEditKinds(unittest.TestCase):
    def setUp(self) -> None:
        self.base = _pt_co_dict()
        self.base_snap = _snap(self.base)
        self.assertEqual(self.base["uids"][36:], [36, 37])
        self.assertEqual(self.base["symbols"][36:], ["C", "O"])

    def tearDown(self) -> None:
        # No edit may modify its input structure
        self.assertEqual(_snap(self.base), self.base_snap)

    def test_delete_then_add_never_reuses_uids(self) -> None:
        res = _apply(self.base, "delete_atoms", {"uids": [37]})
        s = res.structure
        self.assertEqual(len(s["symbols"]), 37)
        self.assertNotIn(37, s["uids"])
        self.assertEqual(s["next_uid"], 38)
        self.assertEqual(res.lineage["kind"], "1:0")
        self.assertEqual(res.lineage["deleted_uids"], [37])
        self.assertEqual(len(s["fixed_axes"]), 37)
        self.assertEqual(len(s["scalars"]["tags"]), 37)

        add = _apply(s, "add_atom", {"element": "O", "position": [1.0, 1.0, 20.0]})
        self.assertEqual(add.op.params["uid"], 38)
        self.assertEqual(add.structure["uids"][-1], 38)
        self.assertEqual(add.lineage["added_uids"], [38])
        again = _apply(_apply(add.structure, "delete_atoms", {"uids": [38]}).structure, "add_atom", {"element": "H", "position": [0, 0, 21]})
        self.assertEqual(again.op.params["uid"], 39)

    def test_substitute_element(self) -> None:
        res = _apply(self.base, "substitute_element", {"uids": [36], "element": "n"})
        self.assertEqual(res.structure["symbols"][36], "N")
        self.assertEqual(res.structure["uids"], self.base["uids"])
        self.assertEqual(res.lineage["mapping"], [(36, 36)])
        self.assertEqual(res.diagnostics.formula_after, "NOPt36")
        self.assertIs(res.structure["positions"], self.base["positions"])

    def test_add_atom_fractional_fixed_and_summary(self) -> None:
        cell = np.asarray(self.base["cell"])
        res = _apply(self.base, "add_atom", {"element": "O", "position": [0.5, 0.5, 0.95], "fractional": True, "fixed": True})
        s = res.structure
        self.assertEqual(len(s["symbols"]), 39)
        np.testing.assert_allclose(s["positions"][-1], np.array([0.5, 0.5, 0.95]) @ cell, atol=1e-12)
        self.assertEqual(s["fixed_axes"][-1], [True, True, True])
        self.assertIsNone(s["scalars"]["tags"][-1])
        self.assertEqual(s["image_shifts"][-1], [0, 0, 0])
        self.assertEqual(s["next_uid"], 39)
        summary = res.diagnostics.summary
        self.assertTrue(summary.startswith("+O (uid 38) · min dist "), summary)
        self.assertIn(" · CLASH 0 · fixed 18→19 · COPt36 → CO2Pt36", summary)
        self.assertEqual(res.diagnostics.fixed_before, 18)
        self.assertEqual(res.diagnostics.fixed_after, 19)

    def test_translate_cartesian_and_fractional(self) -> None:
        cell = np.asarray(self.base["cell"])
        res = _apply(self.base, "translate_atoms", {"uids": [36, 37], "delta": [0.0, 0.0, 0.5]})
        np.testing.assert_allclose(_pos(res.structure)[36:], _pos(self.base)[36:] + [0, 0, 0.5], atol=1e-12)
        self.assertEqual(res.structure["positions"][:36], self.base["positions"][:36])
        frac = _apply(self.base, "translate_atoms", {"uids": [37], "delta": [0.5, 0.0, 0.0], "fractional": True})
        np.testing.assert_allclose(_pos(frac.structure)[37], _pos(self.base)[37] + 0.5 * cell[0], atol=1e-12)

    def test_rotate_explicit_center_and_centroid(self) -> None:
        pos = _pos(self.base)
        c_pos, o_pos = pos[36], pos[37]
        res = _apply(self.base, "rotate_atoms", {"uids": [36, 37], "axis": [1, 0, 0], "angle_deg": 90, "center": c_pos.tolist()})
        out = _pos(res.structure)
        np.testing.assert_allclose(out[36], c_pos, atol=1e-12)
        np.testing.assert_allclose(out[37], c_pos + [0.0, -1.15, 0.0], atol=1e-9)
        flip = _apply(self.base, "rotate_atoms", {"uids": [36, 37], "axis": [1, 0, 0], "angle_deg": 180})
        np.testing.assert_allclose(_pos(flip.structure)[36], o_pos, atol=1e-9)
        np.testing.assert_allclose(_pos(flip.structure)[37], c_pos, atol=1e-9)

    def test_rotate_keeps_a_boundary_split_pair_whole(self) -> None:
        box = _box([[0.2, 5.0, 5.0], [9.8, 5.0, 5.0]])
        res = _apply(box, "rotate_atoms", {"uids": [0, 1], "axis": [0, 0, 1], "angle_deg": 90})
        out = _pos(res.structure)
        self.assertAlmostEqual(float(np.linalg.norm(out[0] - out[1])), 0.4, places=9)
        np.testing.assert_allclose(out[:, 0], [0.0, 0.0], atol=1e-9)

    def test_set_fixed_and_bottom_layer_uids(self) -> None:
        from atmos_studio.core.edit_journal import bottom_layer_uids, fixed_uids

        bottom = bottom_layer_uids(self.base, 2)
        self.assertEqual(len(bottom), 18)
        self.assertEqual(sorted(bottom), sorted(fixed_uids(self.base)))
        res = _apply(self.base, "set_fixed_atoms", {"uids": [36], "fixed": [False, False, True]})
        self.assertEqual(res.structure["fixed_axes"][36], [False, False, True])
        self.assertEqual(len(fixed_uids(res.structure)), 19)
        cleared = _apply(res.structure, "set_fixed_atoms", {"mode": "clear"})
        self.assertNotIn("fixed_axes", cleared.structure)
        self.assertIn("fixed 19→0", cleared.diagnostics.summary)

    def test_delete_all_fixed_removes_fixed_axes_key(self) -> None:
        box = _box([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0]])
        fixed = _apply(box, "set_fixed_atoms", {"uids": [0], "fixed": True}).structure
        self.assertIn("fixed_axes", fixed)
        deleted = _apply(fixed, "delete_atoms", {"uids": [0]}).structure
        self.assertNotIn("fixed_axes", deleted)

    def test_add_atom_rejects_deleted_uid_reuse(self) -> None:
        deleted = _apply(self.base, "delete_atoms", {"uids": [37]}).structure
        with self.assertRaisesRegex(ValueError, "reuse uids"):
            _apply(deleted, "add_atom", {"element": "O", "position": [0, 0, 20], "uid": 37})

    def test_set_cell_on_cellless_molecule_and_niggli_cleans_vectors_and_partial_fixed(self) -> None:
        mol = {
            "symbols": ["H", "H"],
            "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]],
            "cell": [[0.0, 0.0, 0.0]] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
            "uids": [0, 1],
            "image_shifts": [[0, 0, 0], [0, 0, 0]],
        }
        boxed = _apply(
            mol,
            "transform_cell",
            {"mode": "set_cell", "cell": [[10, 0, 0], [0, 10, 0], [0, 0, 10]], "scale_atoms": False},
        ).structure
        self.assertTrue(boxed["has_cell"])
        self.assertEqual(boxed["pbc"], [True, True, True])
        np.testing.assert_allclose(boxed["positions"], mol["positions"])

        from ase.build import bulk
        from atmos_studio.convert import atoms_to_neutral_dict

        nacl = bulk("NaCl", "rocksalt", a=5.64)
        nacl.set_cell(np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]]) @ nacl.cell.array, scale_atoms=False)
        base = atoms_to_neutral_dict(nacl, wrap=False)
        base["forces"] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        base["fixed_axes"] = [[True, True, True], [False, False, True]]
        reduced = _apply(base, "transform_cell", {"mode": "niggli"}).structure
        self.assertNotIn("forces", reduced)
        self.assertEqual(reduced["fixed_axes"], [[True, True, True], [False, False, False]])

    def test_add_vacuum_makes_a_split_slab_contiguous(self) -> None:
        box = _box([[1.0, 1.0, 0.5], [1.0, 1.0, 9.5]])
        res = _apply(box, "add_vacuum", {"axis": "c", "vacuum": 10.0})
        s = res.structure
        np.testing.assert_allclose(s["cell"][2], [0.0, 0.0, 20.0], atol=1e-12)
        z = _pos(s)[:, 2]
        self.assertAlmostEqual(abs(z[0] - z[1]), 1.0, places=9)
        self.assertAlmostEqual(0.5 * (z.min() + z.max()), 10.0, places=9)

        slab = _apply(self.base, "add_vacuum", {"axis": 2, "vacuum": 5.0}).structure
        self.assertAlmostEqual(slab["cell"][2][2], self.base["cell"][2][2] + 5.0, places=9)
        frac_z = np.linalg.solve(np.asarray(slab["cell"]).T, _pos(slab).T).T[:, 2]
        self.assertAlmostEqual(0.5 * (frac_z.min() + frac_z.max()), 0.5, places=9)

    def test_make_supercell_lineage(self) -> None:
        cell = np.asarray(self.base["cell"])
        res = _apply(self.base, "make_supercell", {"reps": [2, 2, 1]}, undoable=True)
        s = res.structure
        self.assertEqual(len(s["symbols"]), 152)
        self.assertEqual(s["positions"][:38], self.base["positions"])  # home copy bit-identical
        self.assertEqual(s["uids"][:38], self.base["uids"])
        self.assertEqual(s["uids"][38:], list(range(38, 152)))
        self.assertEqual(s["next_uid"], 152)
        self.assertEqual(res.op.params["first_uid"], 38)
        np.testing.assert_allclose(s["cell"], np.diag([2, 2, 1]) @ cell, atol=1e-12)
        self.assertEqual(len(res.lineage["origin_map"]), 114)
        pos = {u: p for u, p in zip(s["uids"], _pos(s))}
        shifts = set()
        for uid, (parent, shift) in res.lineage["origin_map"].items():
            shifts.add(shift)
            np.testing.assert_allclose(pos[uid], pos[parent] + np.asarray(shift) @ cell, atol=1e-12)
        self.assertEqual(shifts, {(0, 1, 0), (1, 0, 0), (1, 1, 0)})
        self.assertEqual(s["scalars"]["tags"], self.base["scalars"]["tags"] * 4)
        self.assertEqual(s["fixed_axes"], self.base["fixed_axes"] * 4)
        self.assertEqual(res.diagnostics.fixed_after, 72)
        self.assertTrue(res.command.is_checkpoint)
        with self.assertRaisesRegex(ValueError, "reuse uids"):
            _apply(self.base, "make_supercell", {"reps": [2, 1, 1], "first_uid": 5})

    def test_make_supercell_non_diagonal_matrix(self) -> None:
        matrix = [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]
        res = _apply(self.base, "make_supercell", {"matrix": matrix})
        s = res.structure
        self.assertEqual(len(s["symbols"]), 76)
        new_cell = np.asarray(s["cell"])
        np.testing.assert_allclose(new_cell, np.asarray(matrix, dtype=float) @ np.asarray(self.base["cell"]), atol=1e-12)
        frac = np.linalg.solve(new_cell.T, _pos(s).T).T
        sites = np.round(np.mod(frac, 1.0), 6) % 1.0
        self.assertEqual(len(np.unique(sites, axis=0)), 76)
        self.assertEqual(res.diagnostics.clash_pairs, [])

    def test_cleave_surface_matches_ase(self) -> None:
        from ase.build import bulk, surface

        from atmos_studio.convert import atoms_to_neutral_dict

        cu = bulk("Cu", "fcc", a=3.6, cubic=True)
        base = atoms_to_neutral_dict(cu, wrap=False)
        res = _apply(base, "cleave_surface", {"hkl": [1, 1, 1], "layers": 3, "vacuum": 7.5})
        ref = surface(cu, (1, 1, 1), 3, vacuum=7.5, periodic=True)
        s = res.structure
        self.assertEqual(s["symbols"], ref.get_chemical_symbols())
        np.testing.assert_allclose(s["positions"], ref.positions, atol=1e-10)
        np.testing.assert_allclose(s["cell"], ref.cell.array, atol=1e-10)
        n = len(ref)
        self.assertEqual(s["uids"], list(range(4, 4 + n)))
        self.assertEqual(res.lineage["kind"], "1:k")
        self.assertEqual(res.lineage["deleted_uids"], [0, 1, 2, 3])
        self.assertTrue(all(parent in (0, 1, 2, 3) for parent, _shift in res.lineage["origin_map"].values()))
        self.assertEqual(res.op.params["first_uid"], 4)

    def test_transform_cell_modes(self) -> None:
        from ase import Atoms
        from ase.build import bulk, niggli_reduce

        from atmos_studio.convert import atoms_to_neutral_dict

        centred = _apply(self.base, "transform_cell", {"mode": "center"}).structure
        frac = np.linalg.solve(np.asarray(centred["cell"]).T, _pos(centred).T).T
        np.testing.assert_allclose(0.5 * (frac.min(axis=0) + frac.max(axis=0)), [0.5, 0.5, 0.5], atol=1e-9)

        box = _box([[10.5, 2.0, 2.0], [3.0, 3.0, 3.0]])
        wrapped = _apply(box, "transform_cell", {"mode": "wrap"}).structure
        np.testing.assert_allclose(wrapped["positions"][0], [0.5, 2.0, 2.0], atol=1e-12)
        self.assertEqual(wrapped["positions"][1], box["positions"][1])

        nacl = bulk("NaCl", "rocksalt", a=5.64)
        nacl.set_cell(np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]]) @ nacl.cell.array, scale_atoms=False)
        base = atoms_to_neutral_dict(nacl, wrap=False)
        reduced = _apply(base, "transform_cell", {"mode": "niggli"}).structure
        ref = Atoms(symbols=nacl.get_chemical_symbols(), positions=nacl.positions, cell=nacl.cell, pbc=True)
        niggli_reduce(ref)
        np.testing.assert_allclose(reduced["cell"], ref.cell.array, atol=1e-10)
        np.testing.assert_allclose(reduced["positions"], ref.positions, atol=1e-10)

        scaled = _apply(base, "transform_cell", {"mode": "scale", "scale": 1.1}).structure
        np.testing.assert_allclose(scaled["cell"], np.asarray(base["cell"]) * 1.1, atol=1e-12)
        f0 = np.linalg.solve(np.asarray(base["cell"]).T, _pos(base).T).T
        f1 = np.linalg.solve(np.asarray(scaled["cell"]).T, _pos(scaled).T).T
        np.testing.assert_allclose(f0, f1, atol=1e-12)

        new_cell = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]
        kept = _apply(base, "transform_cell", {"mode": "set_cell", "cell": new_cell, "scale_atoms": False}).structure
        np.testing.assert_allclose(kept["cell"], new_cell)
        np.testing.assert_allclose(kept["positions"], base["positions"], atol=1e-12)


class TestDiagnostics(unittest.TestCase):
    def test_clash_found_across_the_periodic_boundary(self) -> None:
        box = _box([[0.1, 5.0, 5.0]])
        res = _apply(box, "add_atom", {"element": "H", "position": [9.9, 5.0, 5.0]})
        diag = res.diagnostics
        self.assertEqual(len(diag.clash_pairs), 1)
        a, b, d = diag.clash_pairs[0]
        self.assertEqual((a, b), (0, 1))
        self.assertAlmostEqual(d, 0.2, places=4)
        self.assertAlmostEqual(diag.min_distance, 0.2, places=4)
        self.assertIn("CLASH 1", diag.summary)
        self.assertTrue(diag.summary.endswith("H → H2"), diag.summary)

        open_box = _box([[0.1, 5.0, 5.0]], pbc=False)
        far = _apply(open_box, "add_atom", {"element": "H", "position": [9.9, 5.0, 5.0]}).diagnostics
        self.assertEqual(far.clash_pairs, [])
        self.assertAlmostEqual(far.min_distance, 9.8, places=6)
        self.assertIn("CLASH 0", far.summary)

    def test_whole_structure_scan_uses_minimum_image(self) -> None:
        box = _box([[0.1, 5.0, 5.0], [9.9, 5.0, 5.0], [5.0, 5.0, 5.0]])
        diag = _apply(box, "transform_cell", {"mode": "scale", "scale": 1.0}).diagnostics
        self.assertEqual([(a, b) for a, b, _d in diag.clash_pairs], [(0, 1)])
        self.assertAlmostEqual(diag.min_distance, 0.2, places=4)

    def test_skewed_triclinic_clash_and_self_image_clash(self) -> None:
        skew = {
            "symbols": ["H"],
            "positions": [[0.0, 0.0, 5.0]],
            "cell": [[2.0, 0.0, 0.0], [1.9, 0.5, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
            "uids": [0],
            "image_shifts": [[0, 0, 0]],
        }
        added = _apply(skew, "add_atom", {"element": "H", "position": [0.49, 0.49, 0.5], "fractional": True})
        whole = _apply(added.structure, "transform_cell", {"mode": "scale", "scale": 1.0})
        self.assertEqual(len(added.diagnostics.clash_pairs), 1)
        self.assertAlmostEqual(added.diagnostics.min_distance, whole.diagnostics.min_distance, places=4)

        tiny = _box([[0.0, 0.0, 0.0]], symbols=["Pt"], length=1.0)
        res_self = _apply(tiny, "transform_cell", {"mode": "scale", "scale": 1.0})
        self.assertEqual([(a, b) for a, b, _d in res_self.diagnostics.clash_pairs], [(0, 0)])
        self.assertAlmostEqual(res_self.diagnostics.min_distance, 1.0, places=4)


class TestUndo(unittest.TestCase):
    def test_command_stack_depth_and_redo_branch(self) -> None:
        from atmos_studio.core.edit_journal import CommandUndoStack

        box = _box([[1, 1, 1], [5, 5, 5]])
        stack = CommandUndoStack(max_depth=2)
        states = [box]
        for k in range(3):
            res = _apply(states[-1], "translate_atoms", {"uids": [0], "delta": [0.1 * (k + 1), 0, 0]}, undoable=True)
            stack.push(res.command)
            states.append(res.structure)
        self.assertEqual(len(stack), 2)
        current, _cmd = stack.undo(states[-1])
        self.assertEqual(_snap(current), _snap(states[2]))
        current, _cmd = stack.undo(current)
        self.assertEqual(_snap(current), _snap(states[1]))
        self.assertIsNone(stack.undo(current))
        current, _cmd = stack.redo(current)
        self.assertEqual(_snap(current), _snap(states[2]))
        stack.push(_apply(current, "delete_atoms", {"uids": [1]}, undoable=True).command)
        self.assertFalse(stack.can_redo)

    def test_document_undo_redo_is_bit_identical(self) -> None:
        from atmos_studio.core.document import Document

        base = _pt_co_dict()
        doc = Document()
        self.assertEqual((doc.edit_journal, doc.dirty, doc.can_undo_edit), ([], False, False))
        doc.set_base_unit_structure(base)
        doc.set_structure(base)
        snaps = [_snap(doc.unit_structure)]
        edits = [
            ("translate_atoms", {"uids": [36, 37], "delta": [0.0, 0.0, 0.5]}),
            ("add_atom", {"element": "O", "position": [1.0, 1.0, 21.0]}),
            ("delete_atoms", {"uids": [0]}),
            ("make_supercell", {"reps": [2, 1, 1]}),
            ("set_fixed_atoms", {"uids": [36], "fixed": [False, False, True]}),
        ]
        results = []
        for kind, params in edits:
            results.append(doc.dispatch("apply_edit", kind=kind, params=params))
            snaps.append(_snap(doc.unit_structure))
            self.assertIs(doc.structure, doc.unit_structure)
        self.assertTrue(doc.dirty)
        self.assertEqual([op.id for op in doc.edit_journal], ["op_1", "op_2", "op_3", "op_4", "op_5"])
        self.assertFalse(results[0].command.is_checkpoint)
        self.assertEqual(results[0].command.stored_rows, 4)
        self.assertFalse(results[1].command.is_checkpoint)
        self.assertLess(results[1].command.stored_rows, 10)
        self.assertFalse(results[2].command.is_checkpoint)
        self.assertTrue(results[3].command.is_checkpoint)
        self.assertLess(results[4].command.stored_rows, 10)

        for k in range(len(edits), 0, -1):
            self.assertIsNotNone(doc.dispatch("undo_edit"))
            self.assertEqual(_snap(doc.unit_structure), snaps[k - 1])
            self.assertEqual(len(doc.edit_journal), k - 1)
        self.assertIsNone(doc.undo_edit())
        for k in range(1, len(edits) + 1):
            self.assertIsNotNone(doc.dispatch("redo_edit"))
            self.assertEqual(_snap(doc.unit_structure), snaps[k])
        self.assertIsNone(doc.redo_edit())
        self.assertEqual(_snap(doc.structure), snaps[-1])

        doc.undo_edit()
        doc.undo_edit()
        doc.apply_edit("delete_atoms", {"uids": [37]})
        self.assertFalse(doc.can_redo_edit)
        self.assertEqual(len(doc.edit_journal), 4)
        self.assertEqual(len(set(op.id for op in doc.edit_journal)), 4)

        doc.mark_saved()
        self.assertFalse(doc.dirty)
        self.assertEqual(doc.clear_edit_journal(), 4)
        self.assertIs(doc.unit_structure, base)

    def test_set_edit_journal_replays_on_the_base(self) -> None:
        from atmos_studio.core.document import Document

        base = _pt_co_dict()
        doc = Document()
        doc.set_base_unit_structure(base, edit_journal=[{"id": "op_7", "kind": "delete_atoms", "params": {"uids": [37]}}])
        self.assertFalse(doc.dirty)
        self.assertEqual(len(doc.unit_structure["symbols"]), 37)
        res = doc.apply_edit("add_atom", {"element": "O", "position": [0, 0, 20]})
        self.assertEqual(res.op.id, "op_8")
        self.assertEqual(res.op.params["uid"], 38)
        doc.set_edit_journal([])
        self.assertIs(doc.unit_structure, base)


class TestProbesFollowLineage(unittest.TestCase):
    def test_probes_on_deleted_atoms_are_quarantined_and_restored(self) -> None:
        from atmos_studio.core.document import Document

        base = _pt_co_dict()
        doc = Document()
        doc.set_base_unit_structure(base)
        doc.set_structure(base)
        p1 = doc.add_probe("distance", indices=[36, 37])
        p2 = doc.add_probe("distance", indices=[0, 1])
        v2 = doc.evaluate(p2).value
        self.assertAlmostEqual(doc.evaluate(p1).value, 1.15, places=6)

        doc.apply_edit("delete_atoms", {"uids": [37]})
        self.assertEqual([p.id for p in doc.probes], [p2.id])
        self.assertEqual([p.id for p in doc.orphaned_probes], [p1.id])
        self.assertEqual(doc.evaluate(p2).value, v2)

        doc.undo_edit()
        self.assertEqual([p.id for p in doc.probes], [p1.id, p2.id])
        self.assertEqual(doc.orphaned_probes, [])
        self.assertAlmostEqual(doc.evaluate(p1).value, 1.15, places=6)

        # clear_probes also clears orphans so undo cannot resurrect cleared probes
        doc.apply_edit("delete_atoms", {"uids": [37]})
        self.assertEqual(len(doc.orphaned_probes), 1)
        doc.clear_probes()
        self.assertEqual(doc.orphaned_probes, [])
        doc.undo_edit()
        self.assertEqual(doc.probes, [])

        # Failed set_base_unit_structure must not corrupt existing Document state
        doc.apply_edit("delete_atoms", {"uids": [37]})
        before_journal = [op.to_dict() for op in doc.edit_journal]
        with self.assertRaises(ValueError):
            doc.set_base_unit_structure(base, edit_journal=[{"id": "op_bad", "kind": "delete_atoms", "params": {"uids": [999]}}])
        self.assertEqual([op.to_dict() for op in doc.edit_journal], before_journal)
        self.assertEqual(len(doc.unit_structure["symbols"]), 37)


class TestScriptExport(unittest.TestCase):
    def _run_and_compare(self, atoms, ops) -> str:
        from ase.io import write

        from atmos_studio.core.edit_journal import export_journal_as_ase_script, replay_edit_journal
        from atmos_studio.core.project import read_unit_frames

        with tempfile.TemporaryDirectory(prefix="atmos_edit_script_") as tmp:
            td = Path(tmp)
            src = td / "input.vasp"
            write(str(src), atoms, format="vasp", direct=True)
            unit = read_unit_frames(src)[0]
            edited, recorded = replay_edit_journal(unit, ops)
            script = export_journal_as_ase_script(recorded, source_path="input.vasp", output_path="prepared.vasp")
            self.assertNotIn("atmos_studio", script)
            (td / "prepare.py").write_text(script, encoding="utf-8")
            proc = subprocess.run([sys.executable, "prepare.py"], cwd=str(td), capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("wrote prepared.vasp", proc.stdout)
            back = read_unit_frames(td / "prepared.vasp")[0]
            self.assertEqual(back["symbols"], edited["symbols"])
            np.testing.assert_allclose(back["positions"], edited["positions"], atol=1e-8)
            np.testing.assert_allclose(back["cell"], edited["cell"], atol=1e-10)
            self.assertEqual(back.get("fixed_axes"), edited.get("fixed_axes"))
            return script

    def test_script_reproduces_a_mixed_journal(self) -> None:
        ops = [
            {"id": "op_1", "kind": "translate_atoms", "params": {"uids": [36, 37], "delta": [0.0, 0.0, 0.3]}},
            {"id": "op_2", "kind": "add_atom", "params": {"element": "O", "position": [0.1, 0.2, 0.9], "fractional": True}},
            {"id": "op_3", "kind": "rotate_atoms", "params": {"uids": [36, 37], "axis": [1, 0, 0], "angle_deg": 30}},
            {"id": "op_4", "kind": "set_fixed_atoms", "params": {"uids": [36], "fixed": [False, False, True]}},
            {"id": "op_5", "kind": "substitute_element", "params": {"uids": [37], "element": "N"}},
            {"id": "op_6", "kind": "delete_atoms", "params": {"uids": [0]}},
            {"id": "op_7", "kind": "make_supercell", "params": {"reps": [2, 1, 1]}},
            {"id": "op_8", "kind": "translate_atoms", "params": {"uids": [38], "delta": [0.01, 0.0, 0.0], "fractional": True}},
            {"id": "op_9", "kind": "add_vacuum", "params": {"axis": 2, "vacuum": 3.0}},
            {"id": "op_10", "kind": "transform_cell", "params": {"mode": "scale", "scale": [1.01, 1.0, 1.0]}},
            {"id": "op_11", "kind": "transform_cell", "params": {"mode": "scale", "scale": 1.02, "scale_atoms": False}},
            {"id": "op_12", "kind": "transform_cell", "params": {"mode": "wrap"}},
            {"id": "op_13", "kind": "transform_cell", "params": {"mode": "center"}},
        ]
        script = self._run_and_compare(_pt_co_atoms(), ops)
        self.assertNotIn("from ase.build", script)

    def test_script_reproduces_niggli_and_cleave(self) -> None:
        from ase.build import bulk

        nacl = bulk("NaCl", "rocksalt", a=5.64)
        nacl.set_cell(np.array([[1, 0, 0], [1, 1, 0], [0, 1, 1]]) @ nacl.cell.array, scale_atoms=False)
        ops = [
            {"id": "op_1", "kind": "transform_cell", "params": {"mode": "niggli"}},
            {"id": "op_2", "kind": "cleave_surface", "params": {"hkl": [1, 0, 0], "layers": 3, "vacuum": 6.0}},
            {"id": "op_3", "kind": "set_fixed_atoms", "params": {"uids": [2]}},
        ]
        script = self._run_and_compare(nacl, ops)
        self.assertIn("from ase.build import niggli_reduce, surface", script)

    def test_script_export_safe_with_windows_paths_and_injection_attempts(self) -> None:
        from atmos_studio.core.edit_journal import EditOp, export_journal_as_ase_script

        with self.assertRaises(ValueError):
            EditOp(id="op_1\nprint('pwned')\n#", kind="delete_atoms", params={"uids": [0]})
        script = export_journal_as_ase_script(
            [EditOp(id="op_1", kind="delete_atoms", params={"uids": [0]})],
            source_path=r'C:\Users\yeol\input.vasp"""' + "\nimport os\n",
            output_path=r"C:\Users\yeol\out\POSCAR",
        )
        tree = ast.parse(script)
        self.assertIsNotNone(ast.get_docstring(tree))
        imported = {a.name for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names}
        self.assertNotIn("os", imported)


class TestPersistence(unittest.TestCase):
    def _source(self, td: Path) -> Path:
        from ase.io import write

        src = td / "slab.vasp"
        write(str(src), _pt_co_atoms(), format="vasp", direct=True)
        return src

    def test_project_round_trip_replays_edits_before_analysis(self) -> None:
        from atmos_studio.core.project import build_project_dict, evaluate_project, read_unit_frames, save_project

        with tempfile.TemporaryDirectory(prefix="atmos_edit_proj_") as tmp:
            td = Path(tmp)
            src = self._source(td)
            unit = read_unit_frames(src)[0]
            pos = _pos(unit)
            bottom = pos[:36][int(np.argmin(pos[:36, 2]))]
            h_z = float(bottom[2] - 2.0)
            journal = [{"id": "op_1", "kind": "add_atom", "params": {"element": "H", "position": [float(bottom[0]), float(bottom[1]), h_z]}}]
            height = {"id": "s1", "kind": "compute", "params": {"name": "height", "expr": "z - min(z)"}}

            ppath = td / "slab.atmos.json"
            save_project(ppath, build_project_dict(project_path=ppath, source_path=src, unit_structure=unit, pipeline=[height], replicate=(2.0, 1.0, 1.0), edit_journal=journal))
            raw = json.loads(ppath.read_text(encoding="utf-8"))
            self.assertEqual(raw["edit_journal"][0]["kind"], "add_atom")
            self.assertEqual(raw["source"]["fingerprint"]["n_atoms"], 38)
            ev = evaluate_project(ppath)
            s = ev.structure
            self.assertEqual(len(s["symbols"]), 78)
            self.assertEqual(s["symbols"].count("H"), 2)
            heights = np.asarray(s["scalars"]["height"], dtype=float)
            pt = np.array([sym == "Pt" for sym in s["symbols"]])
            self.assertAlmostEqual(float(heights[pt].min()), 2.0, places=6)
            self.assertEqual((ev.frame_index, ev.n_frames), (0, 1))

            sliced = td / "sliced.atmos.json"
            slice_step = {"id": "s2", "kind": "slice", "params": {"mode": "cart", "axis": "z", "center": h_z, "thickness": 1.0}}
            save_project(sliced, build_project_dict(project_path=sliced, source_path=src, unit_structure=unit, pipeline=[height, slice_step], replicate=(2.0, 1.0, 1.0), edit_journal=journal))
            self.assertEqual(evaluate_project(sliced).structure["symbols"], ["H", "H"])

    def test_projects_without_edits_omit_the_key_and_bad_journals_fail(self) -> None:
        from atmos_studio.core.project import (
            ProjectError,
            build_project_dict,
            evaluate_project,
            read_unit_frames,
            save_project,
            validate_project_dict,
        )

        with tempfile.TemporaryDirectory(prefix="atmos_edit_proj_") as tmp:
            td = Path(tmp)
            src = self._source(td)
            unit = read_unit_frames(src)[0]
            ppath = td / "plain.atmos.json"
            project = build_project_dict(project_path=ppath, source_path=src, unit_structure=unit)
            self.assertNotIn("edit_journal", project)
            save_project(ppath, project)
            self.assertNotIn("edit_journal", json.loads(ppath.read_text(encoding="utf-8")))
            self.assertEqual(len(evaluate_project(ppath).structure["symbols"]), 38)

            with self.assertRaisesRegex(ProjectError, "edit_journal"):
                validate_project_dict({**project, "edit_journal": [{"id": "op_1", "kind": "explode", "params": {}}]})
            broken = {**project, "edit_journal": [{"id": "op_1", "kind": "delete_atoms", "params": {"uids": [999]}}]}
            with self.assertRaisesRegex(ProjectError, "edit_journal"):
                evaluate_project(ppath, project=broken)


class TestSelectiveDynamics(unittest.TestCase):
    def test_poscar_selective_dynamics_round_trip(self) -> None:
        from atmos_studio.convert import export_structure_file, read_structure_frames

        base = _pt_co_dict()
        edited = _apply(base, "set_fixed_atoms", {"uids": [36], "fixed": [False, False, True]}).structure
        with tempfile.TemporaryDirectory(prefix="atmos_sd_") as tmp:
            out = Path(tmp) / "POSCAR"
            export_structure_file(out, edited, scope="displayed", fmt="poscar")
            self.assertIn("selective dynamics", out.read_text(encoding="utf-8").lower())
            back = read_structure_frames(out)[0]
            self.assertEqual(back["fixed_axes"], edited["fixed_axes"])

            free = _apply(edited, "set_fixed_atoms", {"mode": "clear"}).structure
            plain = Path(tmp) / "POSCAR_free"
            export_structure_file(plain, free, scope="displayed", fmt="poscar")
            self.assertNotIn("selective dynamics", plain.read_text(encoding="utf-8").lower())
            self.assertNotIn("fixed_axes", read_structure_frames(plain)[0])

            # scope="unit" writes the edited unit structure even when source_path points to the unedited L0 file
            edited_deleted = _apply(edited, "delete_atoms", {"uids": [37]}).structure
            out_unit = Path(tmp) / "POSCAR_unit"
            info = export_structure_file(out_unit, edited_deleted, source_path=out, scope="unit", fmt="poscar")
            self.assertEqual(info["origin"], "structure")
            self.assertEqual(info["atom_count"], 37)
            self.assertEqual(len(read_structure_frames(out_unit)[0]["symbols"]), 37)

    def test_expand_and_slice_carry_fixed_axes(self) -> None:
        from atmos_studio.convert import atoms_to_neutral_dict, slice_neutral_dict, transform_neutral_dict

        base = _pt_co_dict()
        rep = transform_neutral_dict(base, replicate=(2, 1, 1), wrap=False)
        self.assertEqual(len(rep["fixed_axes"]), len(rep["symbols"]))
        lookup = dict(zip(base["uids"], base["fixed_axes"]))
        self.assertEqual(rep["fixed_axes"], [lookup[u] for u in rep["uids"]])

        # Slicing keeping a mix of fixed + free atoms preserves fixed_axes
        mixed_mask = [i in (0, 36, 37) for i in range(len(base["symbols"]))]
        sliced_mixed = slice_neutral_dict(base, mixed_mask)
        self.assertEqual(sliced_mixed["fixed_axes"], [base["fixed_axes"][i] for i in (0, 36, 37)])

        # Slicing away every fixed atom drops fixed_axes (maintaining module invariant)
        mask = [sym != "Pt" for sym in base["symbols"]]
        sliced = slice_neutral_dict(base, mask)
        self.assertNotIn("fixed_axes", sliced)

        repeated = atoms_to_neutral_dict(_pt_co_atoms(), replicate=(2, 1, 1), wrap=False)
        self.assertEqual(sum(1 for r in repeated["fixed_axes"] if all(r)), 36)


if __name__ == "__main__":
    unittest.main()
