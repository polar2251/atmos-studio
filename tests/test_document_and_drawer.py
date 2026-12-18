"""Workbench Document / Probe geometry, and the bottom data drawer (Atoms + Probes tabs)."""

from __future__ import annotations

import csv
import io
import math
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from atmos_studio.core.color_by import ColorByConfig
from atmos_studio.core.document import (
    AnchorIndex,
    Document,
    PROBE_EXPORT_HEADER,
    Probe,
    ProbeValue,
    delimited_text,
    evaluate_probe,
    measure_geometry,
    probe_annotation_spec,
    probes_from_dicts,
    probes_to_dicts,
)
from atmos_studio.core.topology import BondRules
from atmos_studio.qt_gui import HAS_PYSIDE6


def _struct(
    symbols: list[str],
    positions: list[list[float]],
    *,
    uids: list[int] | None = None,
    shifts: list[tuple[int, int, int]] | None = None,
    cell: list[list[float]] | None = None,
    pbc: list[bool] | None = None,
    **extra,
) -> dict:
    out = {"symbols": list(symbols), "positions": [list(map(float, p)) for p in positions], "has_cell": cell is not None}
    if cell is not None:
        out["cell"] = cell
        out["pbc"] = pbc if pbc is not None else [True, True, True]
    if uids is not None:
        out["uids"] = list(uids)
    if shifts is not None:
        out["image_shifts"] = [list(s) for s in shifts]
    out.update(extra)
    return out


def _value(probe: Probe, structure: dict) -> float | None:
    return evaluate_probe(probe, structure).value


class TestProbeGeometry(unittest.TestCase):
    def test_distance_angle_dihedral_tilt_values(self) -> None:
        self.assertAlmostEqual(measure_geometry("distance", [[0, 0, 0], [1.5, 0, 0]]), 1.5)
        self.assertAlmostEqual(measure_geometry("angle", [[1, 0, 0], [0, 0, 0], [0, 1, 0]]), 90.0)
        self.assertAlmostEqual(measure_geometry("angle", [[1, 0, 0], [0, 0, 0], [-2, 0, 0]]), 180.0)
        # Same convention as the viewport measurement HUD (signed, -180..180)
        self.assertAlmostEqual(measure_geometry("dihedral", [[1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1]]), 90.0)
        self.assertAlmostEqual(measure_geometry("dihedral", [[1, 0, 0], [0, 0, 0], [0, 0, 1], [0, -1, 1]]), -90.0)
        self.assertAlmostEqual(measure_geometry("tilt", [[0, 0, 0], [1, 0, 1]]), 45.0)
        self.assertAlmostEqual(measure_geometry("tilt", [[0, 0, 0], [0, 0, -2]]), 180.0)

    def test_tilt_uses_cell_c_axis_unless_axis_z(self) -> None:
        cell = [[5.0, 0, 0], [0, 5.0, 0], [0, 3.0, 4.0]]  # c is tilted: unit (0, 0.6, 0.8)
        pts = [[0, 0, 0], [0, 0, 1.0]]
        self.assertAlmostEqual(measure_geometry("tilt", pts, cell=cell, pbc=[False] * 3, axis="c"), math.degrees(math.acos(0.8)))
        self.assertAlmostEqual(measure_geometry("tilt", pts, cell=cell, pbc=[False] * 3, axis="z"), 0.0)
        s = _struct(["O", "H"], pts, cell=cell, pbc=[False, False, False])
        self.assertAlmostEqual(_value(Probe("p1", "tilt", [0, 1]), s), math.degrees(math.acos(0.8)))
        self.assertAlmostEqual(_value(Probe("p2", "tilt", [0, 1], axis="z"), s), 0.0)
        # No cell: tilt is measured from global +z
        self.assertAlmostEqual(_value(Probe("p3", "tilt", [0, 1]), _struct(["O", "H"], pts)), 0.0)

    def test_degenerate_geometry_returns_none_never_nan(self) -> None:
        cases = [
            ("distance", [[1, 1, 1], [1, 1, 1]]),
            ("angle", [[0, 0, 0], [0, 0, 0], [1, 0, 0]]),
            ("dihedral", [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]),
            ("dihedral", [[0, 0, 0], [1, 0, 0], [1, 0, 0], [3, 1, 0]]),
            ("tilt", [[2, 2, 2], [2, 2, 2]]),
            ("distance", [[0, 0, 0], [np.nan, 0, 0]]),
        ]
        for kind, pts in cases:
            with self.subTest(kind=kind, pts=pts):
                self.assertIsNone(measure_geometry(kind, pts))

    def test_minimum_image_matches_viewport_convention(self) -> None:
        from atmos_studio.viewport3d import minimum_image_vector

        cell = [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]]
        s = _struct(["Pt", "C"], [[0.5, 5, 5], [9.5, 5, 5]], cell=cell)
        expected = float(np.linalg.norm(minimum_image_vector([0.5, 5, 5], [9.5, 5, 5], cell, [True] * 3)))
        self.assertAlmostEqual(expected, 1.0)
        self.assertAlmostEqual(_value(Probe("p1", "distance", [0, 1]), s), expected)
        s_open = _struct(["Pt", "C"], [[0.5, 5, 5], [9.5, 5, 5]], cell=cell, pbc=[False, False, False])
        self.assertAlmostEqual(_value(Probe("p1", "distance", [0, 1]), s_open), 9.0)

    def test_evaluate_returns_value_unit_indices_summary(self) -> None:
        s = _struct(["Pt", "C", "O"], [[0, 0, 0], [0, 0, 1.8], [0, 0, 2.95]], uids=[59, 65, 66])
        probe = Probe("p1", "distance", [(59, (0, 0, 0)), (65, (0, 0, 0))])
        res = evaluate_probe(probe, s)
        self.assertIsInstance(res, ProbeValue)
        value, unit, indices, summary = res
        self.assertAlmostEqual(value, 1.8)
        self.assertEqual(unit, "Å")
        self.assertEqual(indices, [0, 1])
        self.assertIn("Pt59–C65", summary)
        self.assertIn("1.8000 Å", summary)
        self.assertEqual(evaluate_probe(Probe("p2", "angle", [59, 65, 66]), s).unit, "°")
        self.assertIsNone(evaluate_probe(probe, None).value)


class TestAnchorResolution(unittest.TestCase):
    """Probes are anchored by (uid, image shift) and survive Boundary/Wrap/Unwrap changes."""

    CELL = [[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]]

    def _expanded(self) -> dict:
        # uid 0 home + its +a periodic copy, uid 1 home
        return _struct(
            ["Pt", "Pt", "C"],
            [[0.5, 0.5, 0.5], [4.5, 0.5, 0.5], [3.5, 0.5, 0.5]],
            uids=[0, 0, 1],
            shifts=[(0, 0, 0), (1, 0, 0), (0, 0, 0)],
            cell=self.CELL,
        )

    def _home_only(self) -> dict:
        return _struct(["C", "Pt"], [[3.5, 0.5, 0.5], [0.5, 0.5, 0.5]], uids=[1, 0], cell=self.CELL)

    def test_exact_then_home_then_first_copy(self) -> None:
        idx = AnchorIndex(self._expanded())
        self.assertEqual(idx.resolve((0, (1, 0, 0))), 1)
        self.assertEqual(idx.resolve((0, (0, 0, 0))), 0)
        self.assertEqual(idx.resolve((0, (0, -1, 0))), 0)  # missing copy -> home copy
        self.assertTrue(idx.has_images)
        only_copy = AnchorIndex(_struct(["Pt"], [[4.5, 0.5, 0.5]], uids=[0], shifts=[(1, 0, 0)]))
        self.assertEqual(only_copy.resolve((0, (0, 0, 0))), 0)  # no home copy -> first copy
        self.assertIsNone(idx.resolve((7, (0, 0, 0))))
        self.assertEqual(idx.anchor_text((0, (1, 0, 0))), "Pt0[1,0,0]")

    def test_probe_follows_atoms_across_boundary_and_reordering(self) -> None:
        probe = Probe("p1", "distance", [(0, (1, 0, 0)), (1, (0, 0, 0))])
        res_expanded = evaluate_probe(probe, self._expanded())
        self.assertEqual(res_expanded.indices, [1, 2])
        self.assertAlmostEqual(res_expanded.value, 1.0)
        # Boundary reset / unwrap removed the copy and reordered atoms: falls back to the home copy
        res_home = evaluate_probe(probe, self._home_only())
        self.assertEqual(res_home.indices, [1, 0])
        self.assertAlmostEqual(res_home.value, 1.0)

    def test_missing_or_coinciding_atoms_give_none(self) -> None:
        missing = evaluate_probe(Probe("p1", "distance", [0, 9]), self._expanded())
        self.assertIsNone(missing.value)
        self.assertEqual(missing.indices, [])
        self.assertIn("missing uid 9", missing.summary)
        # An atom and its own periodic copy are a zero minimum-image distance apart: undefined, indices kept
        two_copies = Probe("p2", "distance", [(0, (0, 0, 0)), (0, (1, 0, 0))])
        both = evaluate_probe(two_copies, self._expanded())
        self.assertIsNone(both.value)
        self.assertEqual(both.indices, [0, 1])
        self.assertIn("degenerate", both.summary)
        # Both anchors collapse onto the same displayed atom once the periodic copy disappears
        collapsed = evaluate_probe(two_copies, self._home_only())
        self.assertIsNone(collapsed.value)
        self.assertEqual(collapsed.indices, [])
        self.assertIsNone(probe_annotation_spec(two_copies, self._home_only()))

    def test_annotation_spec_for_pinned_probe(self) -> None:
        spec = probe_annotation_spec(Probe("p4", "tilt", [(0, (1, 0, 0)), (1, (0, 0, 0))], pinned=True), self._expanded())
        self.assertEqual(spec, {"kind": "tilt", "indices": [1, 2], "probe_id": "p4", "axis": "c"})
        no_cell = _struct(["Pt", "C"], [[0, 0, 0], [0, 0, 1]])
        self.assertEqual(probe_annotation_spec(Probe("p5", "tilt", [0, 1]), no_cell)["axis"], "z")
        labeled = probe_annotation_spec(Probe("p6", "distance", [0, 1], label="d(Pt-C)"), no_cell)
        self.assertEqual(labeled["label"], "d(Pt-C)")


class TestDocument(unittest.TestCase):
    def _doc(self) -> Document:
        doc = Document()
        doc.set_structure(
            _struct(
                ["Pt", "Pt", "C", "O", "H"],
                [[0, 0, 0], [2.7, 0, 0], [0, 0, 1.85], [0, 0, 3.0], [0, 0.9, 3.4]],
                uids=[10, 11, 12, 13, 14],
            )
        )
        return doc

    def test_probe_validation(self) -> None:
        with self.assertRaises(ValueError):
            Probe("p1", "distance", [0, 1, 2])
        with self.assertRaises(ValueError):
            Probe("p1", "torsion", [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            Probe("", "distance", [0, 1])
        with self.assertRaises(ValueError):
            Probe("p1", "tilt", [0, 1], axis="q")
        p = Probe("p1", "Distance", [[3, [1, 0, 0]], 4])
        self.assertEqual(p.kind, "distance")
        self.assertEqual(p.atoms, [(3, (1, 0, 0)), (4, (0, 0, 0))])

    def test_add_probe_infers_kind_and_auto_ids(self) -> None:
        doc = self._doc()
        self.assertEqual(doc.add_probe(indices=[0, 2]).kind, "distance")
        self.assertEqual(doc.add_probe(indices=[0, 2, 3]).kind, "angle")
        self.assertEqual(doc.add_probe(indices=[0, 2, 3, 4]).kind, "dihedral")
        tilt = doc.add_probe("tilt", indices=[2, 3])
        self.assertEqual([p.id for p in doc.probes], ["p1", "p2", "p3", "p4"])
        self.assertEqual(tilt.atoms, [(12, (0, 0, 0)), (13, (0, 0, 0))])
        with self.assertRaises(ValueError):
            doc.add_probe(indices=[0])
        with self.assertRaises(ValueError):
            doc.add_probe(indices=[0, 0])
        # Reversed order is the same distance, but a reversed tilt is a different measurement
        self.assertIs(doc.find_matching_probe("distance", doc.anchors_for([2, 0])), doc.probes[0])
        self.assertIsNone(doc.find_matching_probe("tilt", doc.anchors_for([3, 2])))
        self.assertIsNone(doc.find_matching_probe("tilt", doc.anchors_for([2, 3]), axis="z"))
        self.assertAlmostEqual(doc.evaluate(doc.probes[0]).value, 1.85)
        self.assertEqual(len(doc.evaluate_all()), 4)

    def test_dispatch_actions(self) -> None:
        doc = self._doc()
        self.assertEqual(doc.dispatch("set_selection", indices=[3, 1, 3, 99, -1]), [3, 1])
        self.assertEqual(doc.selected_uids, [(13, (0, 0, 0)), (11, (0, 0, 0))])
        probe = doc.dispatch("add_probe", indices=[2, 3])
        self.assertFalse(probe.pinned)
        self.assertTrue(doc.dispatch("toggle_probe_pin", probe_id=probe.id))
        self.assertFalse(doc.dispatch("toggle_probe_pin", probe_id=probe.id))
        self.assertTrue(doc.dispatch("toggle_probe_pin", probe_id=probe.id, pinned=True))
        cfg = doc.dispatch("set_color_by", column="z", cmap="Viridis")
        self.assertIsInstance(cfg, ColorByConfig)
        self.assertTrue(cfg.active)
        self.assertEqual(doc.color_by.cmap, "viridis")
        rules = doc.dispatch("set_bond_rules", rules=BondRules(tolerance=1.3))
        self.assertAlmostEqual(rules.tolerance, 1.3)
        self.assertIs(doc.bond_rules, rules)
        self.assertIs(doc.dispatch("remove_probe", probe_id=probe.id), probe)
        self.assertIsNone(doc.dispatch("remove_probe", probe_id=probe.id))
        doc.dispatch("add_probe", indices=[0, 1])
        self.assertEqual(doc.dispatch("clear_probes"), 1)
        with self.assertRaises(ValueError):
            doc.dispatch("explode")
        with self.assertRaises(ValueError):
            doc.dispatch("toggle_probe_pin", probe_id="nope")

    def test_structure_revision_and_selection_clip(self) -> None:
        doc = self._doc()
        rev = doc.revision
        doc.set_selection([4, 0])
        self.assertFalse(doc.set_structure(doc.structure))
        self.assertEqual(doc.revision, rev)
        smaller = _struct(["Pt", "Pt"], [[0, 0, 0], [2.7, 0, 0]], uids=[10, 11])
        self.assertTrue(doc.set_structure(smaller, frame_idx=3, n_frames=8))
        self.assertEqual(doc.revision, rev + 1)
        self.assertEqual(doc.selection, [0])
        self.assertEqual((doc.frame_idx, doc.n_frames, doc.n_atoms), (3, 8, 2))
        np.testing.assert_array_equal(doc.uids, [10, 11])
        self.assertEqual(doc.image_shifts.shape, (2, 3))

    def test_serialization_round_trip_skips_invalid_and_keeps_counter(self) -> None:
        doc = self._doc()
        doc.add_probe(indices=[0, 2], pinned=True, label="d(Pt-C)")
        doc.add_probe("tilt", indices=[2, 3], axis="z")
        data = probes_to_dicts(doc.probes)
        self.assertEqual(data[1]["axis"], "z")
        self.assertNotIn("axis", data[0])
        restored = probes_from_dicts(data + [{"id": "bad", "kind": "angle", "atoms": [1]}, "junk", dict(data[0])])
        self.assertEqual([p.to_dict() for p in restored], data)
        fresh = Document()
        fresh.load_probes(data)
        self.assertEqual(fresh.add_probe("distance", anchors=[1, 2]).id, "p3")
        self.assertEqual(probes_from_dicts(None), [])

    def test_csv_export_rows(self) -> None:
        doc = self._doc()
        doc.add_probe(indices=[0, 2], label='Pt, "top"')
        doc.add_probe(anchors=[(10, (0, 0, 0)), (99, (0, 0, 0))])
        text = delimited_text(PROBE_EXPORT_HEADER, doc.probe_export_rows())
        rows = list(csv.reader(io.StringIO(text)))
        self.assertEqual(rows[0], list(PROBE_EXPORT_HEADER))
        self.assertEqual(rows[1][1], 'Pt, "top"')
        self.assertEqual(rows[1][3], "Pt10–C12")
        self.assertAlmostEqual(float(rows[1][4]), 1.85)
        self.assertEqual(rows[2][4], "")  # missing atom -> empty value, never NaN
        self.assertEqual(rows[2][3], "Pt10–?99")
        tsv = delimited_text(["a", "b"], [[1, None]], "\t")
        self.assertEqual(tsv, "a\tb\n1\t\n")


def _process_until(app, predicate, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def _settle(app, seconds: float = 0.25) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestAtomsTableModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _model(self, structure: dict):
        from atmos_studio.qt_gui.data_drawer import AtomsTableModel

        model = AtomsTableModel()
        model.set_structure(structure)
        return model

    @staticmethod
    def _keys(model) -> list[str]:
        return [c.key for c in model.columns]

    def test_virtualized_large_structure(self) -> None:
        rng = np.random.default_rng(7)
        n = 10_000
        pos = rng.uniform(0.0, 50.0, size=(n, 3))
        s = _struct(["Cu"] * n, pos.tolist(), cell=[[50.0, 0, 0], [0, 50.0, 0], [0, 0, 50.0]])
        model = self._model(s)
        self.assertEqual(model.rowCount(), n)
        self.assertEqual(self._keys(model), ["uid", "elem", "x", "y", "z", "cn"])
        x_col = model.column_index("x")
        self.assertEqual(model.data(model.index(n - 1, x_col)), f"{pos[n - 1, 0]:.4f}")
        self.assertEqual(model.data(model.index(0, model.column_index("cn"))), "")  # CN is lazy
        self.assertFalse(model.cn_ready)

    def test_cart_frac_toggle(self) -> None:
        s = _struct(["O", "H"], [[5.0, 2.5, 0.0], [1.0, 1.0, 1.0]], cell=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]])
        model = self._model(s)
        self.assertEqual(model.set_coord_mode("frac"), "frac")
        self.assertEqual([c.title for c in model.columns][2:5], ["a", "b", "c"])
        self.assertEqual(model.data(model.index(0, 2)), "0.5000")
        self.assertEqual(model.data(model.index(0, 3)), "0.2500")
        self.assertEqual(model.set_coord_mode("cart"), "cart")
        self.assertEqual(model.data(model.index(0, 2)), "5.0000")
        no_cell = self._model(_struct(["O"], [[1.0, 2.0, 3.0]]))
        self.assertFalse(no_cell.has_fractional)
        self.assertEqual(no_cell.set_coord_mode("frac"), "cart")

    def test_sort_keeps_row_mapping_with_filter_and_missing_last(self) -> None:
        s = _struct(
            ["Pt", "C", "O", "H"],
            [[0, 0, 3.0], [0, 0, 1.0], [0, 0, 4.0], [0, 0, 2.0]],
            uids=[40, 30, 20, 10],
            scalars={"charge": [None, -0.5, 0.2, None]},
        )
        from PySide6.QtCore import Qt

        model = self._model(s)
        model.sort(model.column_index("z"), Qt.SortOrder.DescendingOrder)
        self.assertEqual(model.visible_atom_indices(), [2, 0, 3, 1])
        for row in range(model.rowCount()):
            self.assertEqual(model.row_for_atom(model.atom_index_for_row(row)), row)
        model.sort(model.column_index("elem"), Qt.SortOrder.AscendingOrder)
        self.assertEqual([model.data(model.index(r, 1)) for r in range(4)], ["C", "H", "O", "Pt"])
        charge_col = model.column_index("prop:charge")
        model.sort(charge_col, Qt.SortOrder.AscendingOrder)
        self.assertEqual(model.visible_atom_indices(), [1, 2, 0, 3])
        model.sort(charge_col, Qt.SortOrder.DescendingOrder)
        self.assertEqual(model.visible_atom_indices(), [2, 1, 0, 3])
        model.set_filter([3, 0])
        model.sort(model.column_index("uid"), Qt.SortOrder.AscendingOrder)
        self.assertEqual(model.visible_atom_indices(), [3, 0])
        self.assertEqual(model.row_for_atom(1), -1)
        model.sort(-1)
        self.assertEqual(model.visible_atom_indices(), [0, 3])

    def test_dynamic_columns(self) -> None:
        s = _struct(
            ["Fe", "Fe", "O"],
            [[0, 0, 0], [2, 0, 0], [1, 1, 0]],
            uids=[0, 1, 2],
            shifts=[(0, 0, 0), (1, 0, 0), (0, 0, 0)],
            site_labels=["Fe_a", "Fe_b", ""],
            forces=[[0.3, 0.4, 0.0], [0, 0, 0], [0, 0, 1.0]],
            magmoms=[[0, 0, 2.5], [0, 0, -2.5], [0, 0, 0]],
            scalars={"charge": [0.4, 0.4, -0.8], "type": [1, 1, 2]},
        )
        model = self._model(s)
        keys = self._keys(model)
        self.assertEqual(keys[:3], ["uid", "elem", "site"])
        self.assertIn("shift", keys)
        titles = [c.title for c in model.columns]
        for title in ("|F| (eV/Å)", "magmom (μB)", "charge (e)", "type"):
            self.assertIn(title, titles)
        self.assertEqual(model.data(model.index(0, model.column_index("prop:fnorm"))), "0.5000")
        self.assertEqual(model.data(model.index(1, model.column_index("shift"))), "[1,0,0]")
        self.assertEqual(model.data(model.index(0, model.column_index("shift"))), "")
        self.assertEqual(model.data(model.index(2, model.column_index("prop:type"))), "2")
        plain = self._model(_struct(["Fe"], [[0, 0, 0]]))
        self.assertEqual(self._keys(plain), ["uid", "elem", "x", "y", "z", "cn"])

    def test_ghost_atoms_are_excluded(self) -> None:
        s = _struct(["Cu"] * 5, [[i, 0, 0] for i in range(5)], ghost_start_index=3)
        self.assertEqual(self._model(s).rowCount(), 3)

    def test_tsv_and_csv(self) -> None:
        model = self._model(_struct(["Pt", "C"], [[0, 0, 0], [0, 0, 1.85]], uids=[59, 65]))
        model.set_cn([1, 1])
        tsv = model.delimited_text([1], "\t").splitlines()
        self.assertEqual(tsv[0], "UID\tElem\tX (Å)\tY (Å)\tZ (Å)\tCN")
        self.assertEqual(tsv[1], "65\tC\t0.000000\t0.000000\t1.850000\t1")
        rows = list(csv.reader(io.StringIO(model.delimited_text())))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1][:2], ["59", "Pt"])


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestDataDrawerWidget(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _drawer(self):
        from atmos_studio.qt_gui.data_drawer import DataDrawer

        doc = Document()
        doc.set_structure(
            _struct(
                ["Pt", "Pt", "C", "O"],
                [[0, 0, 0], [2.77, 0, 0], [0, 0, 1.85], [0, 0, 3.0]],
                uids=[0, 1, 2, 3],
            )
        )
        return doc, DataDrawer(doc)

    def test_collapsed_drawer_only_updates_counts(self) -> None:
        from atmos_studio.qt_gui.data_drawer import BAR_HEIGHT

        doc, drawer = self._drawer()
        doc.add_probe(indices=[0, 2])
        drawer.schedule_refresh()
        self.assertEqual(drawer.pill_atoms.text(), "Atoms (4)")
        self.assertEqual(drawer.pill_probes.text(), "Probes (1)")
        self.assertFalse(drawer._refresh_timer.isActive())
        self.assertIsNone(drawer.atoms_model.structure)
        self.assertEqual(drawer.probes_model.rowCount(), 0)
        self.assertEqual(drawer.maximumHeight(), BAR_HEIGHT)
        drawer.set_expanded(True)
        self.assertEqual(drawer.atoms_model.rowCount(), 4)
        self.assertEqual(drawer.probes_model.rowCount(), 1)
        self.assertGreater(drawer.maximumHeight(), BAR_HEIGHT)

    def test_refresh_is_coalesced(self) -> None:
        from atmos_studio.qt_gui.data_drawer import REFRESH_INTERVAL_MS

        doc, drawer = self._drawer()
        drawer.set_expanded(True)
        self.assertLessEqual(REFRESH_INTERVAL_MS, 100)
        doc.set_structure(_struct(["Pt"], [[0, 0, 0]]))
        for _ in range(20):
            drawer.schedule_refresh(playing=True)
        self.assertTrue(drawer._refresh_timer.isActive())
        self.assertEqual(drawer.atoms_model.rowCount(), 4)  # nothing rebuilt until the timer fires
        self.assertTrue(_process_until(self.app, lambda: drawer.atoms_model.rowCount() == 1, 2.0))
        self.assertFalse(drawer.atoms_model.cn_ready)  # no CN while a trajectory is playing
        drawer.schedule_refresh(playing=False)
        self.assertTrue(_process_until(self.app, lambda: drawer.atoms_model.cn_ready, 2.0))

    def test_filter_badge_error_and_select_filtered(self) -> None:
        doc, drawer = self._drawer()
        drawer.set_expanded(True)
        emitted: list[list[int]] = []
        drawer.select_filtered_requested.connect(emitted.append)
        drawer.filter_edit.setText("elem=Pt")
        drawer.apply_filter()
        self.assertEqual(drawer.badge_text, "2 / 4")
        self.assertEqual(drawer.atoms_model.visible_atom_indices(), [0, 1])
        self.assertEqual(drawer.filter_error, "")
        drawer.btn_select_filtered.click()
        self.assertEqual(emitted, [[0, 1]])
        drawer.filter_edit.setText("force>0.2")
        drawer.apply_filter()  # structure has no forces: ValueError is shown inline
        self.assertIn("forces", drawer.filter_error)
        self.assertEqual(drawer.atoms_model.visible_atom_indices(), [0, 1])
        drawer.filter_edit.setText("z>abc")
        drawer.apply_filter()
        self.assertTrue(drawer.filter_error)
        drawer.filter_edit.setText("cn<1")
        drawer.apply_filter()
        self.assertEqual(drawer.filter_error, "")
        drawer.filter_edit.setText("")
        drawer.apply_filter()
        self.assertEqual(drawer.badge_text, "")
        self.assertEqual(drawer.atoms_model.rowCount(), 4)

    def test_probe_table_pin_and_delete_signals(self) -> None:
        from atmos_studio.qt_gui.data_drawer import PROBE_COL_DELETE, PROBE_COL_LABEL, PROBE_COL_PIN, PROBE_COL_VALUE
        from PySide6.QtCore import Qt

        doc, drawer = self._drawer()
        doc.add_probe(indices=[0, 2])
        drawer.set_expanded(True)
        drawer.set_tab("probes")
        model = drawer.probes_model
        self.assertEqual(model.data(model.index(0, PROBE_COL_LABEL)), "Pt0–C2")
        self.assertEqual(model.data(model.index(0, PROBE_COL_VALUE)), "1.8500")
        pins: list[str] = []
        deletes: list[str] = []
        activated: list[str] = []
        drawer.probe_pin_toggled.connect(pins.append)
        drawer.probe_delete_requested.connect(deletes.append)
        drawer.probe_activated.connect(activated.append)
        self.assertTrue(model.setData(model.index(0, PROBE_COL_PIN), Qt.CheckState.Checked, int(Qt.ItemDataRole.CheckStateRole)))
        self.assertEqual(pins, ["p1"])
        drawer._on_probe_clicked(model.index(0, PROBE_COL_DELETE))
        drawer._on_probe_clicked(model.index(0, PROBE_COL_LABEL))
        self.assertEqual((deletes, activated), (["p1"], ["p1"]))
        tsv = model.delimited_text().splitlines()
        self.assertEqual(tsv[0], "Label\tType\tAtoms\tValue\tUnit\tPinned")
        self.assertTrue(tsv[1].startswith("Pt0–C2\tdistance\tPt0–C2\t1.850000\tÅ"))


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestDataDrawerWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_drawer_test_settings_")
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

    def _open_cu(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.chk_auto_preview.setChecked(False)
        self.assertFalse(win.data_drawer.isVisibleTo(win))  # Welcome screen: no drawer
        cu_p = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        win.open_path(str(cu_p))
        self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
        return win

    @staticmethod
    def _select(win, order: list[int]) -> None:
        win._selected_atoms = set(order)
        win._selection_order = list(order)
        win._sync_selection_and_alphas()

    def test_ctrl_j_toggle_visibility_and_lazy_collapsed_state(self) -> None:
        from PySide6.QtGui import QShortcut

        win = self._open_cu()
        try:
            drawer = win.data_drawer
            n = len(win._structure_cache["symbols"])
            self.assertTrue(drawer.isVisibleTo(win))
            self.assertFalse(drawer.expanded)
            win._on_gl_atom_clicked(0)
            _settle(self.app)
            self.assertEqual(drawer.pill_atoms.text(), f"Atoms ({n})")
            self.assertEqual(drawer.pill_probes.text(), "Probes (0)")
            self.assertFalse(drawer._refresh_timer.isActive())
            self.assertIsNone(drawer.atoms_model.structure)  # collapsed: no model or CN work
            self.assertIsNone(drawer.cn_data())

            shortcuts = [s for s in win.findChildren(QShortcut) if s.key().toString() == "Ctrl+J"]
            self.assertEqual(len(shortcuts), 1)
            shortcuts[0].activated.emit()
            self.assertTrue(drawer.expanded)
            self.assertEqual(drawer.atoms_model.rowCount(), n)
            self.assertTrue(drawer.atoms_model.cn_ready)
            cn_col = drawer.atoms_model.column_index("cn")
            self.assertEqual(drawer.atoms_model.data(drawer.atoms_model.index(0, cn_col)), "12")  # bulk fcc
            self.assertEqual(drawer.table_selected_atoms(), [0])
            shortcuts[0].activated.emit()
            self.assertFalse(drawer.expanded)

            ids = {e["id"] for e in win.build_command_palette_entries()}
            self.assertIn("toggle_data_drawer", ids)
        finally:
            win.close()
            self.app.processEvents()

    def test_bidirectional_selection_without_echo(self) -> None:
        from PySide6.QtCore import QItemSelectionModel

        win = self._open_cu()
        try:
            drawer = win.data_drawer
            win.toggle_data_drawer()
            echoes: list[list[int]] = []
            drawer.atoms_selected.connect(echoes.append)

            win._on_gl_atom_clicked(2)
            self.assertTrue(_process_until(self.app, lambda: drawer.table_selected_atoms() == [2], 2.0))
            win._on_gl_atom_clicked(3, "add")
            self.assertTrue(_process_until(self.app, lambda: drawer.table_selected_atoms() == [2, 3], 2.0))
            _settle(self.app)
            self.assertEqual(echoes, [])  # viewport -> table never echoes back

            sm = drawer.atoms_view.selectionModel()
            flags = QItemSelectionModel.SelectionFlag.ClearAndSelect | QItemSelectionModel.SelectionFlag.Rows
            sm.select(drawer.atoms_model.index(0, 0), flags)
            sm.select(drawer.atoms_model.index(1, 0), QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
            self.assertTrue(_process_until(self.app, lambda: win._selected_atoms == {0, 1}, 2.0))
            _settle(self.app)
            self.assertEqual(echoes, [[0, 1]])
            self.assertEqual(win._selected_atoms, {0, 1})
            self.assertEqual(drawer.table_selected_atoms(), [0, 1])

            drawer.filter_edit.setText("uid>=2")
            drawer.apply_filter()
            drawer.btn_select_filtered.click()
            n = len(win._structure_cache["symbols"])
            self.assertEqual(win._selected_atoms, set(range(2, n)))
        finally:
            win.close()
            self.app.processEvents()

    def test_ctrl_c_copies_tsv_from_focused_table_else_image(self) -> None:
        from PySide6.QtWidgets import QApplication

        win = self._open_cu()
        try:
            drawer = win.data_drawer
            win.toggle_data_drawer()
            self._select(win, [0, 1])
            drawer.refresh_now()
            fake_app = mock.MagicMock()
            fake_app.focusWidget.return_value = drawer.atoms_view
            with mock.patch("atmos_studio.qt_gui.window.QApplication", fake_app), mock.patch.object(win, "_on_copy_image") as copy_img:
                win._on_shortcut_copy()
                copy_img.assert_not_called()
            lines = QApplication.clipboard().text().splitlines()
            self.assertTrue(lines[0].startswith("UID\tElem\t"))
            self.assertIn("\tX (Å)\tY (Å)\tZ (Å)", lines[0])
            self.assertEqual(len(lines), 3)

            fake_app.focusWidget.return_value = None
            with mock.patch("atmos_studio.qt_gui.window.QApplication", fake_app), mock.patch.object(win, "_on_copy_image") as copy_img:
                win._on_shortcut_copy()
                copy_img.assert_called_once()
        finally:
            win.close()
            self.app.processEvents()

    def test_probes_pin_unpin_delete_keep_captions(self) -> None:
        from atmos_studio.viewport3d import minimum_image_vector

        win = self._open_cu()
        try:
            drawer = win.data_drawer
            struct = win._structure_cache
            self._select(win, [0, 1])
            probe = win._on_drawer_add_probe("")
            self.assertEqual(probe.kind, "distance")
            self.assertFalse(probe.pinned)
            self.assertTrue(drawer.expanded)
            self.assertEqual(drawer.current_tab, "probes")
            self.assertEqual(win._annotations, [])
            pos = np.asarray(struct["positions"], dtype=float)
            expected = float(np.linalg.norm(minimum_image_vector(pos[0], pos[1], struct["cell"], struct.get("pbc"))))
            self.assertAlmostEqual(win.doc.evaluate(probe).value, expected, places=9)
            self.assertIs(win._on_drawer_add_probe(""), probe)  # same atoms: no duplicate
            self.assertEqual(len(win.doc.probes), 1)

            win._on_drawer_probe_pin_toggled(probe.id)
            self.assertTrue(probe.pinned)
            self.assertEqual([a.get("probe_id") for a in win._annotations], [probe.id])
            self.assertEqual(len(win._vp_scene.annotations), 1)
            style_anns = win._resolve_style_dict().get("annotations", [])
            self.assertEqual(len(style_anns), 1)
            self.assertNotIn("probe_id", style_anns[0])

            win._on_pin_caption(text_override="adsorption site")
            self.assertEqual(len(win._annotations), 2)
            win._on_drawer_probe_pin_toggled(probe.id)  # unpin removes only the linked annotation
            self.assertEqual([a["kind"] for a in win._annotations], ["caption"])
            win._on_pin_measure()  # viewport Pin Measure re-pins the same probe
            self.assertEqual(len(win.doc.probes), 1)
            self.assertTrue(probe.pinned)
            self.assertEqual(sorted(a["kind"] for a in win._annotations), ["caption", "distance"])

            self._select(win, [0, 1, 2])
            self.assertEqual(win._on_drawer_add_probe("").kind, "angle")
            self._select(win, [0, 1, 2, 3])
            self.assertEqual(win._on_drawer_add_probe("").kind, "dihedral")
            self.assertIsNone(win._on_drawer_add_probe("tilt"))  # tilt needs exactly 2 atoms
            self._select(win, [1, 2])
            tilt = win._on_drawer_add_probe("tilt")
            self.assertEqual((tilt.kind, tilt.axis), ("tilt", "c"))
            self.assertEqual(len(win.doc.probes), 4)

            win._on_drawer_probe_activated(tilt.id)
            self.assertEqual(win._selection_order, [1, 2])

            win._on_drawer_probe_delete(probe.id)
            self.assertEqual([a["kind"] for a in win._annotations], ["caption"])
            win.undo()
            self.assertIsNotNone(win.doc.find_probe(probe.id))
            self.assertEqual(sorted(a["kind"] for a in win._annotations), ["caption", "distance"])

            win._on_clear_annotations()
            self.assertEqual(win._annotations, [])
            self.assertTrue(all(not p.pinned for p in win.doc.probes))
            self.assertEqual(len(win.doc.probes), 4)

            with tempfile.TemporaryDirectory() as tmp:
                p_csv = win._export_drawer_csv("probes", path=str(Path(tmp) / "probes.csv"))
                rows = list(csv.reader(io.StringIO(Path(p_csv).read_text(encoding="utf-8"))))
                self.assertEqual(rows[0], list(PROBE_EXPORT_HEADER))
                self.assertEqual(len(rows), 5)
                a_csv = win._export_drawer_csv("atoms", path=str(Path(tmp) / "atoms.csv"))
                a_rows = list(csv.reader(io.StringIO(Path(a_csv).read_text(encoding="utf-8"))))
                self.assertEqual(a_rows[0][:2], ["UID", "Elem"])
                self.assertEqual(len(a_rows), len(win._structure_cache["symbols"]) + 1)
            with mock.patch("atmos_studio.qt_gui.window.QFileDialog") as dlg:
                dlg.getSaveFileName.return_value = ("", "")
                self.assertIsNone(win._export_drawer_csv("atoms"))

            win._on_drawer_probes_clear()
            self.assertEqual(win.doc.probes, [])
        finally:
            win.close()
            self.app.processEvents()

    def test_pinned_probe_survives_boundary_replication_and_undo(self) -> None:
        win = self._open_cu()
        try:
            base = win._structure_cache
            n_base = len(base["symbols"])
            uid_a, uid_b = base["uids"][0], base["uids"][1]
            self._select(win, [0, 1])
            win._on_pin_measure()
            self._select(win, [0, 1])
            win._on_pin_tilt()
            probe = win.doc.probes[0]
            tilt_id = win.doc.probes[1].id
            self.assertEqual((win.doc.probes[1].kind, win.doc.probes[1].axis), ("tilt", "z"))
            value0 = win.doc.evaluate(probe).value
            self.assertIsNotNone(value0)
            self.assertEqual(len(win._annotations), 2)

            win.spin_rep_min_x.setValue(-0.1)
            win.spin_rep_x.setValue(1.1)
            win._schedule_inspect()
            self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) > n_base))
            new = win._structure_cache
            keys = list(zip(new["uids"], (tuple(s) for s in new["image_shifts"])))
            home_a = keys.index((uid_a, (0, 0, 0)))
            home_b = keys.index((uid_b, (0, 0, 0)))
            self.assertEqual(len(win.doc.probes), 2)
            res = win.doc.evaluate(probe)
            self.assertEqual(res.indices, [home_a, home_b])
            self.assertAlmostEqual(res.value, value0, places=9)
            linked = {a["probe_id"]: a for a in win._annotations if "probe_id" in a}
            self.assertEqual(linked[probe.id]["indices"], [home_a, home_b])
            self.assertEqual(len(win._vp_scene.annotations), 2)

            # A probe anchored on a periodic copy (of an atom other than uid_b)
            copy_idx = next(j for j, k in enumerate(keys) if k[1] != (0, 0, 0) and k[0] != uid_b)
            self._select(win, [copy_idx, home_b])
            image_probe = win._on_drawer_add_probe("")
            self.assertNotEqual(image_probe.atoms[0][1], (0, 0, 0))
            self.assertEqual(len(win.doc.probes), 3)

            win.undo()  # drops the image-copy probe, boundary unchanged
            self.app.processEvents()
            self.assertEqual([p.id for p in win.doc.probes], [probe.id, tilt_id])
            win.undo()  # back to the pre-expansion boundary
            self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) == n_base))
            self.assertEqual([p.id for p in win.doc.probes], [probe.id, tilt_id])
            self.assertTrue(all(p.pinned for p in win.doc.probes))
            res_back = win.doc.evaluate(probe)
            self.assertEqual(res_back.indices, [0, 1])
            self.assertAlmostEqual(res_back.value, value0, places=9)
            self.assertEqual(sorted(a["indices"] for a in win._annotations if "probe_id" in a), [[0, 1], [0, 1]])

            # Without its periodic copy the image anchor falls back to the home copy of the same uid
            fallback = evaluate_probe(image_probe, win._structure_cache)
            self.assertEqual(len(fallback.indices), 2)
            self.assertIsNotNone(fallback.value)
        finally:
            win.close()
            self.app.processEvents()

    def test_style_load_annotations_unpins_probes_and_fastpath_skips_index(self) -> None:
        win = self._open_cu()
        try:
            # With 0 pinned probes and 0 linked annotations, _sync_probe_annotations is a fast no-op
            with mock.patch.object(win.doc, "set_structure", wraps=win.doc.set_structure) as spy_set:
                self.assertFalse(win._sync_probe_annotations())
                spy_set.assert_not_called()

            # Pin a probe, then load a style with explicit annotations: [] -> must unpin, not resurrect
            self._select(win, [0, 1])
            probe = win._on_drawer_add_probe("")
            win._on_drawer_probe_pin_toggled(probe.id)
            self.assertTrue(next(p for p in win.doc.probes if p.id == probe.id).pinned)
            self.assertEqual(len(win._annotations), 1)

            win._apply_loaded_style_state({"annotations": []}, is_explicit_style=True)
            win._rebuild_viewport()
            self.assertFalse(next(p for p in win.doc.probes if p.id == probe.id).pinned)
            self.assertEqual(win._annotations, [])
        finally:
            win.close()
            self.app.processEvents()

    def test_quiet_filter_error_clears_stale_badge_and_pure_core_isolation(self) -> None:
        import subprocess
        import sys
        from PySide6.QtCore import Qt
        from atmos_studio.core.document import Document, measure_geometry
        from atmos_studio.qt_gui.data_drawer import DataDrawer, PROBE_COL_PIN

        # Pure-core isolation: importing core.document must not pull PySide6 or bpy
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, atmos_studio.core.document; assert 'PySide6' not in sys.modules and 'bpy' not in sys.modules",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

        # Non-finite cell must return None safely instead of raising ValueError
        bad_cell = [[float("nan"), 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]]
        d = measure_geometry("distance", [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], cell=bad_cell, pbc=[True, True, True])
        self.assertAlmostEqual(d, 1.0, places=6)

        # Switching from a structure with forces to one without clears stale filter badge & shows error
        s_forces = _struct(["Pt", "O"], [[0, 0, 0], [0, 0, 2]], forces=[[0.5, 0, 0], [0, 0, 0]])
        s_plain = _struct(["Cu", "Cu"], [[0, 0, 0], [0, 0, 2.5]])
        doc = Document()
        doc.set_structure(s_forces)
        drawer = DataDrawer(doc)
        drawer.set_expanded(True)
        drawer.filter_edit.setText("force>0.2")
        drawer.apply_filter()
        self.assertEqual(drawer.badge_text, "1 / 2")
        self.assertTrue(drawer.btn_select_filtered.isEnabled())

        doc.set_structure(s_plain)
        drawer.refresh_now()
        self.assertEqual(drawer.badge_text, "")
        self.assertFalse(drawer.btn_select_filtered.isEnabled())
        self.assertIn("forces", drawer.filter_error)

        # ProbesTableModel.setData respects CheckState value (no-op if unchanged)
        p = doc.add_probe(indices=[0, 1], pinned=False)
        drawer.refresh_now()
        idx = drawer.probes_model.index(0, PROBE_COL_PIN)
        self.assertFalse(drawer.probes_model.setData(idx, Qt.CheckState.Unchecked, int(Qt.ItemDataRole.CheckStateRole)))
        self.assertTrue(drawer.probes_model.setData(idx, Qt.CheckState.Checked, int(Qt.ItemDataRole.CheckStateRole)))
        self.assertTrue(drawer.probes_model.row_at(0).pinned)


if __name__ == "__main__":
    unittest.main()
