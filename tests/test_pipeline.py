"""Analysis pipeline: safe expressions, named selections, slab slicing, Document actions and GUI wiring."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from atmos_studio.convert import read_structure_frames, slice_neutral_dict, transform_neutral_dict
from atmos_studio.core.color_by import ColorByConfig, available_color_by_columns, compute_property_colors, scope_mask
from atmos_studio.core.document import Document
from atmos_studio.core.pipeline import (
    PipelineStep,
    evaluate_expression,
    evaluate_l2a,
    evaluate_l2b,
    evaluate_pipeline_frames,
    parse_expression,
    pipeline_from_dicts,
    pipeline_to_dicts,
    reciprocal_plane,
    slab_mask,
)
from atmos_studio.core.semantic_query import compute_coordination_numbers, query_atoms

REPO_ROOT = Path(__file__).resolve().parents[1]
CU_BULK = REPO_ROOT / "examples" / "fcc_cu_bulk.cif"


def _grid(n: int = 4, a: float = 1.0) -> dict:
    """Simple cubic ``n x n x n`` lattice (spacing ``a``) filling a periodic cubic cell."""
    symbols, pos = [], []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                symbols.append("Cu")
                pos.append([i * a, j * a, k * a])
    L = n * a
    return {
        "symbols": symbols,
        "positions": pos,
        "cell": [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
        "pbc": [True, True, True],
        "has_cell": True,
    }


def _slab() -> dict:
    """Four 3x3 Cu layers (z = 5.0 ... 12.5 Å) with one O adsorbate above the top-layer center atom."""
    a = 2.5
    symbols, pos = [], []
    for k in range(4):
        for i in range(3):
            for j in range(3):
                symbols.append("Cu")
                pos.append([i * a, j * a, 5.0 + k * a])
    symbols.append("O")
    pos.append([2.5, 2.5, 5.0 + 3 * a + 1.8])
    n = len(symbols)
    rng = np.random.default_rng(7)
    forces = rng.normal(size=(n, 3)).round(4).tolist()
    return {
        "symbols": symbols,
        "positions": pos,
        "cell": [[7.5, 0.0, 0.0], [0.0, 7.5, 0.0], [0.0, 0.0, 25.0]],
        "pbc": [True, True, True],
        "has_cell": True,
        "forces": forces,
        "scalars": {"bader": [round(0.01 * i, 4) for i in range(n)]},
    }


SLAB_TOP_CENTER = 31  # layer k=3, i=1, j=1
SLAB_TOP_SIDE = 28  # layer k=3, i=0, j=1 (3.08 Å from the adsorbate)
SLAB_O = 36


def _compute(sid: str, name: str, expr: str, **kw) -> PipelineStep:
    return PipelineStep(id=sid, kind="compute", params={"name": name, "expr": expr}, **kw)


def _select(sid: str, name: str, expr: str, **kw) -> PipelineStep:
    return PipelineStep(id=sid, kind="select", params={"name": name, "expr": expr}, **kw)


def _slice(sid: str, **params) -> PipelineStep:
    return PipelineStep(id=sid, kind="slice", params=params)


class TestPipelinePurity(unittest.TestCase):
    def test_core_pipeline_imports_without_qt_or_blender(self) -> None:
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, atmos_studio.core.pipeline, atmos_studio.core.document; "
                    "assert 'PySide6' not in sys.modules and 'bpy' not in sys.modules"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(REPO_ROOT),
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)


class TestExpressionEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.slab = _slab()
        self.n = len(self.slab["symbols"])
        self.pos = np.asarray(self.slab["positions"], dtype=np.float64)

    def test_arithmetic_and_comparisons(self) -> None:
        z = self.pos[:, 2]
        np.testing.assert_allclose(evaluate_expression(self.slab, "2 * z - 1"), 2 * z - 1)
        np.testing.assert_allclose(evaluate_expression(self.slab, "(x + y) / 2"), (self.pos[:, 0] + self.pos[:, 1]) / 2)
        np.testing.assert_allclose(evaluate_expression(self.slab, "z // 2.5"), z // 2.5)
        np.testing.assert_allclose(evaluate_expression(self.slab, "z % 2.5"), z % 2.5)
        np.testing.assert_allclose(evaluate_expression(self.slab, "z ** 2"), z**2)
        np.testing.assert_allclose(evaluate_expression(self.slab, "(z > 10) & (x < 1)"), ((z > 10) & (self.pos[:, 0] < 1)).astype(float))
        np.testing.assert_allclose(evaluate_expression(self.slab, "(z > 12) | (z < 6)"), ((z > 12) | (z < 6)).astype(float))
        np.testing.assert_allclose(evaluate_expression(self.slab, "~(z > 10)"), (z <= 10).astype(float))
        np.testing.assert_allclose(evaluate_expression(self.slab, "6 < z < 11"), ((z > 6) & (z < 11)).astype(float))
        np.testing.assert_allclose(evaluate_expression(self.slab, "1 if z > 10 else 0"), (z > 10).astype(float))
        # Scalars broadcast to one value per atom
        np.testing.assert_allclose(evaluate_expression(self.slab, "3"), np.full(self.n, 3.0))

    def test_functions(self) -> None:
        z = self.pos[:, 2]
        f = np.asarray(self.slab["forces"], dtype=np.float64)
        np.testing.assert_allclose(evaluate_expression(self.slab, "sin(z) ** 2 + cos(z) ** 2"), np.ones(self.n))
        np.testing.assert_allclose(evaluate_expression(self.slab, "tan(0 * z)"), np.zeros(self.n))
        np.testing.assert_allclose(evaluate_expression(self.slab, "sqrt(abs(-z))"), np.sqrt(z))
        np.testing.assert_allclose(evaluate_expression(self.slab, "log(exp(z))"), z)
        np.testing.assert_allclose(evaluate_expression(self.slab, "log10(z)"), np.log10(z))
        np.testing.assert_allclose(evaluate_expression(self.slab, "norm(forces)"), np.linalg.norm(f, axis=1))
        np.testing.assert_allclose(evaluate_expression(self.slab, "fnorm"), np.linalg.norm(f, axis=1))
        np.testing.assert_allclose(evaluate_expression(self.slab, "fz"), f[:, 2])
        np.testing.assert_allclose(evaluate_expression(self.slab, "where(z > 10, 1, -1)"), np.where(z > 10, 1.0, -1.0))
        np.testing.assert_allclose(evaluate_expression(self.slab, "clip(z, 6, 11)"), np.clip(z, 6, 11))
        np.testing.assert_allclose(evaluate_expression(self.slab, "minimum(z, 8)"), np.minimum(z, 8))
        np.testing.assert_allclose(evaluate_expression(self.slab, "maximum(z, 8)"), np.maximum(z, 8))
        np.testing.assert_allclose(evaluate_expression(self.slab, "z - mean(z)"), z - z.mean())
        np.testing.assert_allclose(evaluate_expression(self.slab, "(z - min(z)) / (max(z) - min(z))"), (z - z.min()) / (z.max() - z.min()))
        np.testing.assert_allclose(evaluate_expression(self.slab, "std(z)"), np.full(self.n, z.std()))
        np.testing.assert_allclose(evaluate_expression(self.slab, "min(z, 8)"), np.minimum(z, 8))
        np.testing.assert_allclose(evaluate_expression(self.slab, "bader * 2"), 2 * np.asarray(self.slab["scalars"]["bader"]))

    def test_fractional_coordinates_need_a_cell(self) -> None:
        g = _grid(4, 1.0)
        pos = np.asarray(g["positions"])
        np.testing.assert_allclose(evaluate_expression(g, "fa"), pos[:, 0] / 4.0)
        np.testing.assert_allclose(evaluate_expression(g, "fb + fc"), (pos[:, 1] + pos[:, 2]) / 4.0)
        no_cell = {"symbols": ["Cu", "Cu"], "positions": [[0, 0, 0], [1, 0, 0]], "has_cell": False}
        with self.assertRaisesRegex(ValueError, "periodic cell"):
            evaluate_expression(no_cell, "fa")

    def test_magmom_and_uid(self) -> None:
        s = {
            "symbols": ["Fe", "Fe"],
            "positions": [[0, 0, 0], [2, 0, 0]],
            "has_cell": False,
            "magmoms": [[0.0, 0.0, 1.5], [0.0, 0.0, -2.0]],
            "uids": [10, 11],
        }
        np.testing.assert_allclose(evaluate_expression(s, "magmom"), [1.5, -2.0])
        np.testing.assert_allclose(evaluate_expression(s, "uid"), [10.0, 11.0])

    def test_vector_scalar_mixing_and_missing_properties(self) -> None:
        with self.assertRaisesRegex(ValueError, "norm"):
            evaluate_expression(self.slab, "forces + z")
        with self.assertRaisesRegex(ValueError, "one value per atom"):
            evaluate_expression(self.slab, "forces * 2")
        no_forces = {k: v for k, v in self.slab.items() if k != "forces"}
        with self.assertRaisesRegex(ValueError, "forces"):
            evaluate_expression(no_forces, "fnorm")
        with self.assertRaisesRegex(ValueError, "Unknown variable 'energy_x'"):
            evaluate_expression(self.slab, "energy_x + 1")

    def test_non_finite_results_do_not_raise(self) -> None:
        vals = evaluate_expression(self.slab, "log(z - 5)")
        self.assertTrue(np.isneginf(vals[0]))
        # Huge exponentiation overflows to inf instead of building a giant Python int
        t0 = time.monotonic()
        vals = evaluate_expression(self.slab, "9 ** 9 ** 9")
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertTrue(np.all(np.isinf(vals)))

    def test_lazy_coordination_numbers(self) -> None:
        fake_cn = {"cn": [5.0] * self.n, "defect_indices": []}
        with mock.patch("atmos_studio.core.pipeline.compute_coordination_numbers", return_value=fake_cn) as m_cn:
            res = evaluate_l2a(self.slab, [_compute("s1", "h", "z - 5")])
            self.assertTrue(res.ok)
            m_cn.assert_not_called()
            res = evaluate_l2a(self.slab, [_compute("s1", "cn2", "cn * 2"), _compute("s2", "cn_minus", "12 - cn")])
            self.assertTrue(res.ok, res.errors)
            self.assertEqual(m_cn.call_count, 1)  # one CN evaluation per stage
        self.assertEqual(res.structure["scalars"]["cn2"], [10.0] * self.n)
        self.assertEqual(res.structure["scalars"]["cn_minus"], [7.0] * self.n)

    def test_chained_compute_and_result_columns(self) -> None:
        src = copy.deepcopy(self.slab)
        res = evaluate_l2a(src, [_compute("s1", "height", "z - 5"), _compute("s2", "height2", "height * 2")])
        self.assertTrue(res.ok, res.errors)
        self.assertEqual(res.computed_columns, ["height", "height2"])
        z = self.pos[:, 2]
        np.testing.assert_allclose(res.structure["scalars"]["height2"], 2 * (z - 5))
        self.assertIsInstance(res.structure["scalars"]["height"], list)
        self.assertIn("finite", res.step_diagnostics["s1"])
        # Input untouched; existing scalar columns kept
        self.assertEqual(src, self.slab)
        self.assertIn("bader", res.structure["scalars"])
        # Computed columns become color-by / Atoms-table columns automatically
        keys = [c.key for c in available_color_by_columns(res.structure)]
        self.assertIn("height", keys)
        self.assertIn("height2", keys)

    def test_non_finite_values_stored_as_none(self) -> None:
        res = evaluate_l2a(self.slab, [_compute("s1", "lnz", "log(z - 5)")])
        col = res.structure["scalars"]["lnz"]
        self.assertIsNone(col[0])
        self.assertTrue(all(v is None or math.isfinite(v) for v in col))
        json.dumps(res.structure["scalars"])  # JSON-safe for the Cycles structure dump


class TestExpressionSecurity(unittest.TestCase):
    def test_forbidden_constructs_rejected(self) -> None:
        bad = [
            '__import__("os")',
            "(1).__class__",
            'open("x")',
            "lambda: 1",
            "x.real",
            "positions[0]",
            "[a for a in x]",
            "{1: 2}",
            "(x, y)",
            '"text"',
            "eval('1')",
            "getattr(x, 'real')",
            "abs(x=1)",
            "__builtins__",
            "x := 1",
            "sqrt(1, 2)",
            "1 +",
            "z" * 1001,
        ]
        for expr in bad:
            with self.subTest(expr=expr[:40]):
                with self.assertRaises(ValueError):
                    parse_expression(expr)

    def test_unknown_variable_rejected_at_evaluation(self) -> None:
        parsed = parse_expression("not_a_column * 2")
        self.assertEqual(parsed.variables, frozenset({"not_a_column"}))
        with self.assertRaisesRegex(ValueError, "Unknown variable"):
            evaluate_expression(_slab(), parsed)

    def test_huge_integer_literal_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "too large"):
            parse_expression("1" + "0" * 400)

    def test_invalid_output_names(self) -> None:
        for name in ("1abc", "a-b", "", "__hidden", "positions", "symbols", "x", "cn", "sqrt"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    _compute("s1", name, "z")
        for name in ("sel", "selected", "all", "9lives"):
            with self.subTest(selection=name):
                with self.assertRaises(ValueError):
                    _select("s1", name, "z > 1")

    def test_invalid_expression_rejected_when_step_is_built(self) -> None:
        with self.assertRaises(ValueError):
            _compute("s1", "evil", '__import__("os").system("echo")')
        with self.assertRaises(ValueError):
            _select("s1", "group", "   ")


class TestNamedSelections(unittest.TestCase):
    def setUp(self) -> None:
        self.slab = _slab()

    def _run(self, *steps: PipelineStep, strict: bool = False):
        return evaluate_l2a(self.slab, list(steps), strict=strict)

    def test_surface_and_combinations(self) -> None:
        res = self._run(
            _select("s1", "surface", "elem=Cu & z > 12"),
            _select("s2", "high_surface", "@surface & z > 10"),
            _select("s3", "bulk", "elem=Cu & not @surface"),
            _select("s4", "adsorbate", "elem=O"),
            _select("s5", "contact", "within(@adsorbate, 3.0)"),
        )
        self.assertTrue(res.ok, res.errors)
        sel = res.named_selections
        self.assertEqual(sel["surface"], list(range(27, 36)))
        self.assertEqual(sel["high_surface"], sel["surface"])
        self.assertEqual(sel["bulk"], list(range(0, 27)))
        self.assertEqual(sel["adsorbate"], [SLAB_O])
        self.assertIn(SLAB_TOP_CENTER, sel["contact"])
        self.assertNotIn(SLAB_TOP_SIDE, sel["contact"])
        self.assertEqual(res.structure["named_selections"], sel)
        self.assertEqual(res.step_diagnostics["s1"], "@surface: 9 atoms")
        # The resulting structure answers @group queries directly
        self.assertEqual(query_atoms(res.structure, "@surface & x < 1"), [27, 28, 29])

    def test_named_selection_parameter_and_unknown_group(self) -> None:
        self.assertEqual(query_atoms(self.slab, "@top", named_selections={"top": [35, 36]}), [35, 36])
        self.assertEqual(query_atoms(self.slab, "@sel", selected=[1, 2]), [1, 2])
        with self.assertRaisesRegex(ValueError, "Unknown named selection '@missing'"):
            query_atoms(self.slab, "@missing")
        res = self._run(_select("s1", "bad", "@missing & z > 1"), _select("s2", "ok", "elem=O"))
        self.assertFalse(res.ok)
        self.assertTrue(res.step_diagnostics["s1"].startswith("error:"))
        self.assertIn("@missing", res.errors["s1"])
        self.assertEqual(res.named_selections, {"ok": [SLAB_O]})  # later steps still run
        with self.assertRaisesRegex(ValueError, "Pipeline step s1"):
            self._run(_select("s1", "bad", "@missing"), strict=True)

    def test_disabled_steps_are_skipped(self) -> None:
        res = self._run(_select("s1", "surface", "z > 12", enabled=False), _compute("s2", "h", "z"))
        self.assertEqual(res.step_diagnostics["s1"], "disabled")
        self.assertNotIn("surface", res.named_selections)

    def test_selection_follows_periodic_copies_by_uid(self) -> None:
        res = self._run(_select("s1", "surface", "elem=Cu & z > 12"))
        unit = res.structure
        unit_uids = list(range(len(unit["symbols"])))
        sel_uids = {unit_uids[i] for i in res.named_selections["surface"]}
        for kw in ({"replicate": (2, 2, 1)}, {"boundary": (-0.01, 1.01, -0.01, 1.01, 0.0, 1.0)}):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                exp = transform_neutral_dict(unit, wrap=True, strict_nonperiodic_replicate=False, **kw)
                self.assertGreater(len(exp["symbols"]), len(unit["symbols"]))
                want = [i for i, u in enumerate(exp["uids"]) if int(u) in sel_uids]
                self.assertEqual(exp["named_selections"]["surface"], want)
                z = np.asarray(exp["positions"])[want, 2]
                np.testing.assert_allclose(z, 12.5)

    def test_slice_and_crop_remap_named_selections(self) -> None:
        s = dict(self.slab, named_selections={"surface": list(range(27, 36)), "adsorbate": [SLAB_O]})
        keep = np.zeros(len(s["symbols"]), dtype=bool)
        keep[30:] = True
        out = slice_neutral_dict(s, keep)
        self.assertEqual(out["named_selections"], {"surface": list(range(0, 6)), "adsorbate": [6]})
        # Emptied groups stay defined, so '@surface' still resolves (to no atoms)
        out = slice_neutral_dict(s, crop_z=(0.0, 6.0))
        self.assertEqual(out["named_selections"], {"surface": [], "adsorbate": []})
        self.assertEqual(query_atoms(out, "@surface | elem=Cu"), list(range(9)))

    def test_color_by_named_scope(self) -> None:
        res = self._run(_select("s1", "surface", "elem=Cu & z > 12"))
        cb = compute_property_colors(res.structure, "z", "cividis", scope="@surface")
        colored = [i for i, c in enumerate(cb.colors) if c is not None]
        self.assertEqual(colored, res.named_selections["surface"])
        self.assertEqual(ColorByConfig.from_dict({"scope": "@surface"}).scope, "@surface")
        self.assertEqual(ColorByConfig.from_dict({"scope": "Selected"}).scope, "selected")
        with self.assertRaisesRegex(ValueError, "@surface"):
            compute_property_colors(self.slab, "z", scope="@missing", named_selections={"surface": [1]})
        # Built-in scopes keep their meaning
        self.assertEqual(int(scope_mask(4, "all").sum()), 4)
        self.assertEqual(scope_mask(4, "selected", [1]).tolist(), [False, True, False, False])
        self.assertEqual(scope_mask(4, "unselected", [1]).tolist(), [True, False, True, True])


class TestSlabSlicing(unittest.TestCase):
    def setUp(self) -> None:
        self.grid = _grid(4, 1.0)
        self.pos = np.asarray(self.grid["positions"], dtype=np.float64)

    def _kept(self, step: PipelineStep) -> np.ndarray:
        res = evaluate_l2b(self.grid, [step])
        self.assertTrue(res.ok, res.errors)
        return np.asarray(res.structure["positions"], dtype=np.float64).reshape(-1, 3)

    def test_cartesian_axes_and_invert(self) -> None:
        for k, axis in enumerate("xyz"):
            with self.subTest(axis=axis):
                kept = self._kept(_slice("s1", mode="cart", axis=axis, center=1.5, thickness=1.2))
                self.assertEqual(len(kept), 32)
                self.assertEqual(sorted(set(kept[:, k].tolist())), [1.0, 2.0])
                inv = self._kept(_slice("s1", mode="cart", axis=axis, center=1.5, thickness=1.2, invert=True))
                self.assertEqual(sorted(set(inv[:, k].tolist())), [0.0, 3.0])
        # Default center is the middle of the coordinate range (1.5 here)
        self.assertEqual(len(self._kept(_slice("s1", mode="cart", axis="z", thickness=1.2))), 32)

    def test_miller_plane_geometry(self) -> None:
        n, d = reciprocal_plane(self.grid["cell"], (1, 1, 1))
        np.testing.assert_allclose(n, np.ones(3) / math.sqrt(3))
        self.assertAlmostEqual(d, 4.0 / math.sqrt(3))
        hexa = [[3.0, 0.0, 0.0], [-1.5, 1.5 * math.sqrt(3), 0.0], [0.0, 0.0, 5.0]]
        n, d = reciprocal_plane(hexa, (0, 0, 1))
        np.testing.assert_allclose(n, [0.0, 0.0, 1.0], atol=1e-12)
        self.assertAlmostEqual(d, 5.0)
        _n, d100 = reciprocal_plane(hexa, (1, 0, 0))
        self.assertAlmostEqual(d100, 3.0 * math.sqrt(3) / 2)

    def test_hkl_slices(self) -> None:
        kept = self._kept(_slice("s1", mode="hkl", hkl=[0, 0, 1], offset=2.0, thickness=0.5))
        self.assertEqual(len(kept), 16)
        np.testing.assert_allclose(kept[:, 2], 2.0)
        # Default thickness is one d-spacing (d001 = 4 Å here): |z - 0| <= 2
        self.assertEqual(len(self._kept(_slice("s1", mode="hkl", hkl=[0, 0, 1]))), 48)
        kept = self._kept(_slice("s1", mode="hkl", hkl=[1, 1, 1], offset_d=1.0, thickness=0.1))
        self.assertEqual(len(kept), 12)
        np.testing.assert_allclose(kept.sum(axis=1), 4.0)
        inv = self._kept(_slice("s1", mode="hkl", hkl=[1, 1, 1], offset_d=1.0, thickness=0.1, invert=True))
        self.assertEqual(len(inv), 64 - 12)

    def test_normal_slices(self) -> None:
        kept = self._kept(_slice("s1", mode="normal", normal=[2, 0, 0], origin=[1.5, 0, 0], thickness=1.2))
        self.assertEqual(sorted(set(kept[:, 0].tolist())), [1.0, 2.0])
        kept = self._kept(_slice("s1", mode="normal", normal=[1, 1, 0], origin=[0, 0, 0], thickness=0.2))
        np.testing.assert_allclose(kept[:, 0] + kept[:, 1], 0.0)
        self.assertEqual(len(kept), 4)

    def test_invalid_slice_parameters(self) -> None:
        bad = [
            {"mode": "radial", "thickness": 1.0},
            {"mode": "cart", "axis": "w", "thickness": 1.0},
            {"mode": "cart", "axis": "z"},
            {"mode": "cart", "axis": "z", "thickness": -1.0},
            {"mode": "hkl", "hkl": [0, 0, 0]},
            {"mode": "hkl", "hkl": [1, 0.5, 0]},
            {"mode": "hkl", "hkl": [1, 0, 0], "offset": 1.0, "offset_d": 1.0},
            {"mode": "normal", "normal": [0, 0, 0], "thickness": 1.0},
            {"mode": "normal", "normal": [0, 0, 1], "thickness": float("nan")},
        ]
        for params in bad:
            with self.subTest(params=params):
                with self.assertRaises(ValueError):
                    _slice("s1", **params)
        no_cell = {"symbols": ["Cu"], "positions": [[0, 0, 0]], "has_cell": False}
        res = evaluate_l2b(no_cell, [_slice("s1", mode="hkl", hkl=[0, 0, 1])])
        self.assertFalse(res.ok)
        self.assertIn("periodic cell", res.errors["s1"])

    def test_per_atom_data_survives(self) -> None:
        n = len(self.grid["symbols"])
        s = dict(
            self.grid,
            uids=[100 + i for i in range(n)],
            image_shifts=[[i % 2, 0, 0] for i in range(n)],
            scalars={"bader": [float(i) for i in range(n)]},
            forces=[[float(i), 0.0, 0.0] for i in range(n)],
            named_selections={"top": [i for i in range(n) if self.pos[i, 2] == 3.0], "corner": [0]},
            ghost_start_index=n - 4,
        )
        res = evaluate_l2b(s, [_slice("s1", mode="cart", axis="z", center=2.5, thickness=1.2)])
        out = res.structure
        kept = res.kept_indices
        self.assertEqual(kept, [i for i in range(n) if self.pos[i, 2] in (2.0, 3.0)])
        self.assertEqual(out["uids"], [100 + i for i in kept])
        self.assertEqual(out["image_shifts"], [[i % 2, 0, 0] for i in kept])
        self.assertEqual(out["scalars"]["bader"], [float(i) for i in kept])
        self.assertEqual([f[0] for f in out["forces"]], [float(i) for i in kept])
        self.assertEqual(
            out["named_selections"],
            {"top": [j for j, i in enumerate(kept) if self.pos[i, 2] == 3.0], "corner": []},
        )
        self.assertEqual(res.named_selections, out["named_selections"])
        # Ghosts are the tail of the atom list, so they stay the tail after slicing
        self.assertEqual(out["ghost_start_index"], sum(1 for i in kept if i < n - 4))
        self.assertTrue(res.step_diagnostics["s1"].startswith(f"kept {len(kept)} of {n} atoms"))
        # Input untouched
        self.assertEqual(len(s["symbols"]), n)

    def test_no_drop_keeps_indices_none(self) -> None:
        res = evaluate_l2b(self.grid, [_slice("s1", mode="cart", axis="z", center=1.5, thickness=100.0)])
        self.assertIsNone(res.kept_indices)
        self.assertEqual(len(res.structure["symbols"]), 64)

    def test_mask_helper_reports_description(self) -> None:
        mask, desc = slab_mask(self.grid, {"mode": "cart", "axis": "x", "center": 0.0, "thickness": 0.5, "invert": True})
        self.assertEqual(int(mask.sum()), 48)
        self.assertTrue(desc.startswith("outside x = 0.000"))


class TestPhysicsBeforeExpansion(unittest.TestCase):
    def test_unit_cell_cn_survives_slab_cut(self) -> None:
        unit_frames = read_structure_frames(CU_BULK, replicate=(1, 1, 1), wrap=False, boundary=None, unwrap=False)
        steps = [
            _compute("s1", "cn_unit", "cn"),
            _select("s2", "cn12", "cn = 12"),
            _slice("s3", mode="cart", axis="z", thickness=3.0),
        ]
        frames, diag = evaluate_pipeline_frames(unit_frames, steps, replicate=(1, 1, 1), wrap=True)
        self.assertEqual(len(frames), 1)
        out = frames[0]
        z_all = np.asarray(unit_frames[0]["positions"])[:, 2]
        mid = 0.5 * (z_all.min() + z_all.max())
        expected = int(np.count_nonzero(np.abs(z_all - mid) <= 1.5 + 1e-9))
        self.assertGreater(expected, 0)
        self.assertLess(expected, len(z_all))
        self.assertEqual(len(out["symbols"]), expected)
        self.assertEqual(out["scalars"]["cn_unit"], [12.0] * expected)
        self.assertEqual(len(out["named_selections"]["cn12"]), expected)
        self.assertTrue(diag["s3"].startswith(f"kept {expected} of {len(z_all)} atoms"))
        # Computing CN on the cut slab instead would see missing neighbors
        self.assertLess(min(compute_coordination_numbers(out)["cn"]), 12)

    def test_supercell_expansion_copies_computed_columns(self) -> None:
        unit_frames = read_structure_frames(CU_BULK, replicate=(1, 1, 1), wrap=False, boundary=None, unwrap=False)
        n0 = len(unit_frames[0]["symbols"])
        frames, diag = evaluate_pipeline_frames(unit_frames, [_compute("s1", "row", "uid")], replicate=(2, 1, 1))
        out = frames[0]
        self.assertEqual(len(out["symbols"]), 2 * n0)
        self.assertEqual(out["scalars"]["row"], [float(u) for u in out["uids"]])
        self.assertIn("s1", diag)


class TestDocumentPipeline(unittest.TestCase):
    def test_dispatch_actions(self) -> None:
        doc = Document()
        for action in (
            "add_pipeline_step",
            "remove_pipeline_step",
            "toggle_pipeline_step",
            "update_pipeline_step",
            "move_pipeline_step",
            "clear_pipeline",
            "set_pipeline",
        ):
            self.assertIn(action, doc.actions)
        self.assertFalse(doc.has_active_pipeline)
        s1 = doc.dispatch("add_pipeline_step", kind="compute", params={"name": "h", "expr": "z - 1"})
        s2 = doc.dispatch("add_pipeline_step", kind="slice", params={"mode": "cart", "axis": "z", "thickness": 2.0})
        s3 = doc.dispatch("add_pipeline_step", kind="select", params={"name": "top", "expr": "z > 1"}, index=0)
        self.assertEqual((s1.id, s2.id, s3.id), ("s1", "s2", "s3"))
        self.assertEqual([s.id for s in doc.pipeline], ["s3", "s1", "s2"])
        self.assertEqual([s.stage for s in doc.pipeline], ["l2a", "l2a", "l2b"])
        self.assertTrue(doc.has_active_pipeline)

        self.assertFalse(doc.dispatch("toggle_pipeline_step", step_id="s1"))
        self.assertTrue(doc.dispatch("toggle_pipeline_step", step_id="s1", enabled=True))
        upd = doc.dispatch("update_pipeline_step", step_id="s1", params={"expr": "z * 2"})
        self.assertEqual(upd.params, {"name": "h", "expr": "z * 2"})
        with self.assertRaises(ValueError):
            doc.dispatch("update_pipeline_step", step_id="s1", params={"expr": "__import__('os')"})
        self.assertEqual(doc.find_pipeline_step("s1").params["expr"], "z * 2")  # unchanged on failure
        with self.assertRaises(ValueError):
            doc.dispatch("add_pipeline_step", kind="compute", params={"name": "positions", "expr": "z"})
        self.assertEqual(len(doc.pipeline), 3)

        self.assertEqual(doc.dispatch("move_pipeline_step", step_id="s3", index=99), 2)
        self.assertEqual([s.id for s in doc.pipeline], ["s1", "s2", "s3"])
        self.assertEqual(doc.dispatch("remove_pipeline_step", step_id="s2").id, "s2")
        self.assertIsNone(doc.dispatch("remove_pipeline_step", step_id="s2"))
        with self.assertRaises(ValueError):
            doc.dispatch("toggle_pipeline_step", step_id="nope")
        # Ids are never reused after removal
        self.assertEqual(doc.dispatch("add_pipeline_step", kind="compute", params={"name": "g", "expr": "1"}).id, "s4")
        self.assertEqual(doc.dispatch("clear_pipeline"), 3)
        self.assertEqual(doc.pipeline, [])

    def test_serialization_round_trip(self) -> None:
        doc = Document()
        doc.add_pipeline_step("compute", {"name": "h", "expr": "z - 1"})
        doc.add_pipeline_step("select", {"name": "top", "expr": "@sel | z > 1"}, enabled=False)
        doc.add_pipeline_step("slice", {"mode": "hkl", "hkl": [1, 1, 1], "offset_d": 0.5, "invert": True})
        data = json.loads(json.dumps(pipeline_to_dicts(doc.pipeline)))
        restored = pipeline_from_dicts(data, strict=True)
        self.assertEqual(restored, doc.pipeline)
        self.assertIsNot(restored[0].params, doc.pipeline[0].params)

        other = Document()
        other.dispatch("set_pipeline", steps=data)
        self.assertEqual(other.pipeline, doc.pipeline)
        self.assertEqual(other.add_pipeline_step("compute", {"name": "k", "expr": "1"}).id, "s4")

        bad = [*data, {"id": "s9", "kind": "compute", "params": {"name": "x", "expr": "1"}}, {"id": "s1", "kind": "slice"}]
        with self.assertRaises(ValueError):
            other.set_pipeline(bad)
        self.assertEqual(len(other.pipeline), 4)  # strict failure leaves the pipeline as it was
        self.assertEqual(len(other.set_pipeline(bad, strict=False)), 3)

    def test_evaluate_updates_diagnostics(self) -> None:
        doc = Document()
        doc.add_pipeline_step("compute", {"name": "h", "expr": "z - 5"})
        doc.add_pipeline_step("compute", {"name": "bad", "expr": "nope + 1"})
        doc.add_pipeline_step("select", {"name": "top", "expr": "z > 12"})
        doc.add_pipeline_step("slice", {"mode": "cart", "axis": "z", "center": 12.5, "thickness": 1.0})
        res_a = doc.evaluate_pipeline_l2a(_slab())
        self.assertIn("h", res_a.structure["scalars"])
        self.assertTrue(doc.pipeline_diagnostics["s2"].startswith("error:"))
        self.assertEqual(doc.pipeline_diagnostics["s3"], "@top: 10 atoms")
        res_b = doc.evaluate_pipeline_l2b(res_a.structure)
        self.assertEqual(len(res_b.structure["symbols"]), 9)
        self.assertEqual(res_b.structure["named_selections"]["top"], list(range(9)))
        self.assertTrue(doc.pipeline_diagnostics["s4"].startswith("kept 9 of 37"))
        with self.assertRaises(ValueError):
            doc.evaluate_pipeline_l2a(_slab(), strict=True)
        # Disabling a previously failing step must clear its error diagnostic to "disabled"
        doc.toggle_pipeline_step("s2", False)
        doc.evaluate_pipeline_l2a(_slab())
        self.assertEqual(doc.pipeline_diagnostics["s2"], "disabled")

    def test_review_edge_cases_bool_math_keywords_empty_ghost_and_trajectory(self) -> None:
        from atmos_studio.convert import slice_neutral_dict
        from atmos_studio.core.pipeline import (
            evaluate_expression,
            evaluate_pipeline_frames,
            parse_expression,
            reciprocal_plane,
            validate_step_params,
        )

        # 1. Boolean arithmetic promotes to float64 instead of logical OR or TypeError
        s3 = {
            "symbols": ["H", "H", "H"],
            "positions": [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 4.0]],
            "has_cell": False,
        }
        np.testing.assert_allclose(evaluate_expression(s3, "(z > 1) + (z > 3)"), [0.0, 1.0, 2.0])
        np.testing.assert_allclose(evaluate_expression(s3, "(z > 1) - (z > 3)"), [0.0, 1.0, 0.0])
        np.testing.assert_allclose(evaluate_expression(s3, "-(z > 1)"), [0.0, -1.0, -1.0])
        np.testing.assert_allclose(evaluate_expression(s3, "+(z > 1)"), [0.0, 1.0, 1.0])

        # 2. Case-insensitive reserved names, Python keywords, non-string names, f-strings, starred args
        for bad_name in ("Z", "CN", "Magmom", "None", "True", "and", True):
            with self.assertRaises(ValueError):
                validate_step_params("compute", {"name": bad_name, "expr": "z"})
        for bad_expr in ('f"{z}"', "abs(*z)"):
            with self.assertRaises(ValueError):
                parse_expression(bad_expr)

        # 3. Empty structure min/max and singular reciprocal_plane
        empty = {"symbols": [], "positions": [], "has_cell": False}
        self.assertEqual(evaluate_expression(empty, "min(z)").shape, (0,))
        self.assertEqual(evaluate_expression(empty, "max(z)").shape, (0,))
        with self.assertRaises(ValueError):
            reciprocal_plane([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]], [1, 0, 0])

        # 4. Slicing away all real atoms drops trailing ghost overlays instead of setting ghost_start_index=0
        with_ghosts = {
            "symbols": ["Cu", "Cu", "Cu", "Cu"],
            "positions": [[0, 0, 0], [0, 0, 1], [0, 0, 10], [0, 0, 11]],
            "ghost_start_index": 2,
            "has_cell": False,
        }
        ghost_only = slice_neutral_dict(with_ghosts, crop_z=(9.0, 12.0))
        self.assertEqual(ghost_only["symbols"], [])
        self.assertNotIn("ghost_start_index", ghost_only)

        # 5. Multi-frame trajectory with select + slice + unwrap=True (within < L/2 step so unwrap stays continuous)
        cell = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
        tf0 = {"symbols": ["O", "O"], "positions": [[0, 0, 2.0], [0, 0, 8.0]], "cell": cell, "pbc": [True, True, True], "has_cell": True}
        tf1 = {"symbols": ["O", "O"], "positions": [[0, 0, 6.0], [0, 0, 4.0]], "cell": cell, "pbc": [True, True, True], "has_cell": True}
        doc = Document()
        doc.add_pipeline_step("select", {"name": "hi", "expr": "z > 5"})
        doc.add_pipeline_step("slice", {"mode": "cart", "axis": "z", "center": 5.0, "thickness": 10.0})
        out_frames, _diag = evaluate_pipeline_frames([tf0, tf1], doc.pipeline, unwrap=True)
        self.assertEqual(out_frames[0]["named_selections"]["hi"], [1])
        self.assertEqual(out_frames[1]["named_selections"]["hi"], [0])


def _process_until(app, predicate, timeout_s: float = 10.0) -> bool:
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
class TestPipelineGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        from atmos_studio.qt_gui.theme import apply_studio_theme

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_pipeline_settings_")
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

    def test_compute_slice_and_undo_in_main_window(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda payload: None  # type: ignore[method-assign]

        def combo_keys() -> list[str]:
            return [win.combo_color_by.itemData(i) for i in range(win.combo_color_by.count())]

        def n_atoms() -> int:
            return len(win._structure_cache["symbols"]) if win._structure_cache is not None else -1

        try:
            win.open_path(str(CU_BULK))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            n0 = n_atoms()
            self.assertEqual(win.doc.pipeline, [])

            # compute: new column in the Color-by picker and the Atoms table, evaluated on the unit cell
            win.apply_pipeline_action("add_pipeline_step", kind="compute", params={"name": "cn_unit", "expr": "cn"})
            self.assertTrue(_process_until(self.app, lambda: "cn_unit" in combo_keys()))
            self.assertEqual(win._structure_cache["scalars"]["cn_unit"], [12.0] * n0)
            self.assertIn("cn_unit", win.doc.pipeline_diagnostics.get("s1", ""))
            win.doc.set_structure(win._structure_cache)
            win.data_drawer.ensure_atoms_current()
            self.assertIn("prop:cn_unit", [c.key for c in win.data_drawer.atoms_model._columns])

            # A probe between two atoms that the slab keeps
            z = np.asarray(win._structure_cache["positions"])[:, 2]
            mid = 0.5 * (z.min() + z.max())
            inside = [i for i in range(n0) if abs(z[i] - mid) <= 1.5 + 1e-9]
            self.assertGreater(len(inside), 2)
            probe = win.doc.add_probe(indices=inside[:2])
            before = win.doc.evaluate(probe).value
            self.assertIsNotNone(before)

            # slice: the viewport draws only the slab; the probe still resolves
            win.apply_pipeline_action("add_pipeline_step", kind="slice", params={"mode": "cart", "axis": "z", "thickness": 3.0})
            self.assertTrue(_process_until(self.app, lambda: n_atoms() == len(inside)))
            self.assertEqual(len(win._vp_scene.positions), len(inside))
            self.assertEqual(win._structure_cache["scalars"]["cn_unit"], [12.0] * len(inside))
            win.doc.set_structure(win._structure_cache)
            self.assertEqual([p.id for p in win.doc.probes], [probe.id])
            after = win.doc.evaluate(win.doc.probes[0]).value
            self.assertIsNotNone(after)
            self.assertAlmostEqual(after, before, places=6)

            # Undo / Redo restore the pipeline one step at a time
            win.undo()
            self.assertTrue(_process_until(self.app, lambda: n_atoms() == n0))
            self.assertEqual([s.kind for s in win.doc.pipeline], ["compute"])
            self.assertIn("cn_unit", combo_keys())
            win.undo()
            self.assertTrue(_process_until(self.app, lambda: "cn_unit" not in combo_keys()))
            self.assertEqual(win.doc.pipeline, [])
            win.redo()
            self.assertTrue(_process_until(self.app, lambda: "cn_unit" in combo_keys()))
            self.assertEqual([s.kind for s in win.doc.pipeline], ["compute"])
            win.redo()
            self.assertTrue(_process_until(self.app, lambda: n_atoms() == len(inside)))
            self.assertEqual([s.kind for s in win.doc.pipeline], ["compute", "slice"])

            # A failing step reports its error without breaking the load
            win.apply_pipeline_action("add_pipeline_step", kind="compute", params={"name": "broken", "expr": "missing_col * 2"})
            self.assertTrue(_process_until(self.app, lambda: win.doc.pipeline_diagnostics.get("s3", "").startswith("error:")))
            self.assertEqual(n_atoms(), len(inside))

            # Opening a different structure starts with an empty pipeline (like Boundary and Probes)
            other = REPO_ROOT / "examples" / "04_perovskite_BaTiO3_2x2x2.cif"
            win.open_path(str(other))
            self.assertEqual(win.doc.pipeline, [])
            self.assertTrue(
                _process_until(
                    self.app,
                    lambda: Path(str(getattr(win, "_last_loaded_structure_path", ""))).name == other.name
                    and "cn_unit" not in combo_keys(),
                )
            )
        finally:
            win.close()
            self.app.processEvents()

    def test_named_selection_scope_in_color_by(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win._preview_worker.request = lambda payload: None  # type: ignore[method-assign]
        try:
            win.open_path(str(CU_BULK))
            self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            win.apply_pipeline_action("add_pipeline_step", kind="select", params={"name": "low", "expr": "z < 2"})
            scopes = lambda: [win.combo_color_by_scope.itemText(i) for i in range(win.combo_color_by_scope.count())]  # noqa: E731
            self.assertTrue(_process_until(self.app, lambda: "@low" in scopes()))
            low = win._structure_cache["named_selections"]["low"]
            self.assertGreater(len(low), 0)
            win.combo_color_by.setCurrentIndex(win.combo_color_by.findData("z"))
            win.combo_color_by_scope.setCurrentText("@low")
            self.app.processEvents()
            self.assertEqual(win._color_by_state()["scope"], "@low")
            colored = [i for i, c in enumerate(win._structure_cache["color_by_colors"]) if c is not None]
            self.assertEqual(colored, low)
        finally:
            win.close()
            self.app.processEvents()

    def test_trajectory_scrub_restores_base_color_when_leaving_named_scope(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        cell = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]
        f0 = {
            "symbols": ["Pt", "Pt"],
            "positions": [[0.0, 0.0, 1.0], [0.0, 0.0, 8.0]],
            "uids": [0, 1],
            "image_shifts": [[0, 0, 0], [0, 0, 0]],
            "named_selections": {"hi": [1]},
            "cell": cell,
            "pbc": [True, True, True],
            "has_cell": True,
        }
        f1 = {
            "symbols": ["Pt", "Pt"],
            "positions": [[0.0, 0.0, 8.0], [0.0, 0.0, 1.0]],
            "uids": [0, 1],
            "image_shifts": [[0, 0, 0], [0, 0, 0]],
            "named_selections": {"hi": [0]},
            "cell": cell,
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
            win._refresh_color_by_columns()
            win.combo_color_by.setCurrentIndex(win.combo_color_by.findData("z"))
            win.combo_color_by_scope.setCurrentText("@hi")
            self.app.processEvents()
            base_pt_color = win._vp_scene.colors[0]
            self.assertNotEqual(win._vp_scene.colors[1], base_pt_color)

            # Frame 1 swaps @hi from atom 1 -> atom 0; atom 1 must restore base Pt color (not keep stale cmap color)
            win._on_frame_slider_changed(1)
            self.app.processEvents()
            self.assertEqual(win._vp_scene.colors[1], base_pt_color)
            self.assertNotEqual(win._vp_scene.colors[0], base_pt_color)
        finally:
            win.close()
            self.app.processEvents()

    def test_hkl_slice_bare_d_offset_rejected(self) -> None:
        from atmos_studio.qt_gui.pipeline_panel import PipelineStackPanel

        doc = Document()
        panel = PipelineStackPanel(doc.dispatch)
        try:
            panel.open_editor("slice")
            panel.combo_slice_mode.setCurrentIndex(panel.combo_slice_mode.findData("hkl"))
            panel.edit_slice_hkl.setText("1 1 0")
            panel.edit_slice_offset.setText("d")
            self.assertIsNone(panel.submit_editor())
            self.assertEqual(len(doc.pipeline), 0)
            self.assertIn("must be a number", panel.lbl_editor_error.text())

            panel.edit_slice_offset.setText("0.5 d")
            step = panel.submit_editor()
            self.assertIsNotNone(step)
            self.assertEqual(step.params["offset_d"], 0.5)
        finally:
            panel.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
