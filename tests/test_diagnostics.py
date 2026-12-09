"""Unit tests for deterministic PBC-aware physics diagnostics (atmos_studio.core.diagnostics)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from atmos_studio.convert import convert_file
from atmos_studio.core.diagnostics import classify_system, diagnose_structure

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _load_neutral(path: Path, replicate: tuple[int, int, int] = (1, 1, 1)) -> dict:
    with tempfile.TemporaryDirectory(prefix="atmos_diag_test_") as td:
        return convert_file(path, Path(td) / "s.json", replicate=replicate)


class TestPhysicsDiagnostics(unittest.TestCase):
    def test_clean_curated_examples_zero_false_positives(self) -> None:
        """All clean bundled reference structures must report status=='ok' (0 false positives)."""
        clean_cases = [
            (EXAMPLES_DIR / "co_on_pt111.vasp", "slab_adsorbate"),
            (EXAMPLES_DIR / "01_adsorbate_spotlight_CH3OH_Cu111.vasp", "slab_adsorbate"),
            (EXAMPLES_DIR / "04_perovskite_BaTiO3_2x2x2.cif", "oxide_crystal"),
            (EXAMPLES_DIR / "fcc_cu_bulk.cif", "bulk_crystal"),
            (EXAMPLES_DIR / "water_box.xyz", "molecule"),
            (EXAMPLES_DIR / "06_tilted_hexagonal_MoS2_3x3.cif", None),
            (EXAMPLES_DIR / "dilab_specimens" / "01_li2mno3_c2m" / "01_li2mno3_c2m.extxyz", "oxide_crystal"),
        ]
        for path, expected_cls in clean_cases:
            with self.subTest(structure=path.name):
                neutral = _load_neutral(path)
                rep = diagnose_structure(neutral)
                self.assertEqual(rep["status"], "ok", f"Unexpected issues on {path.name}: {rep['issues']}")
                self.assertEqual(rep["issues"], [])
                if expected_cls is not None:
                    self.assertEqual(rep["system_class"], expected_cls)

    def test_intracell_clash_detection(self) -> None:
        neutral = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
        pos = np.asarray(neutral["positions"], dtype=np.float64).copy()
        # Move atom 1 directly to within 0.80 A of atom 0
        pos[1] = pos[0] + np.array([0.80, 0.0, 0.0])
        neutral["positions"] = pos.tolist()

        rep = diagnose_structure(neutral)
        self.assertEqual(rep["status"], "error")
        codes = [it["code"] for it in rep["issues"]]
        self.assertIn("CLASH", codes)
        clash = next(it for it in rep["issues"] if it["code"] == "CLASH")
        self.assertEqual(set(clash["atoms"]), {0, 1})
        self.assertAlmostEqual(clash["value"], 0.80, places=2)
        self.assertFalse(clash["across_pbc"])

    def test_pbc_boundary_clash_detection(self) -> None:
        """Detect atomic overlap across periodic boundary (raw_dist ~ L, MIC_dist = 0.78 A)."""
        neutral = {
            "symbols": ["Pt", "C"],
            "positions": [[0.20, 5.0, 5.0], [9.42, 5.0, 5.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        rep = diagnose_structure(neutral)
        self.assertEqual(rep["status"], "error")
        clash = next(it for it in rep["issues"] if it["code"] == "CLASH")
        self.assertEqual(set(clash["atoms"]), {0, 1})
        self.assertAlmostEqual(clash["value"], 0.78, places=2)
        self.assertTrue(clash["across_pbc"])

    def test_thin_vacuum_detection(self) -> None:
        neutral = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
        pos = np.asarray(neutral["positions"], dtype=np.float64)
        z_span = float(np.max(pos[:, 2]) - np.min(pos[:, 2]))
        cell = np.asarray(neutral["cell"], dtype=np.float64).copy()
        # Shrink c axis so vacuum gap is ~6.5 A (< 10 A)
        cell[2] = np.array([0.0, 0.0, z_span + 6.5])
        neutral["cell"] = cell.tolist()

        rep = diagnose_structure(neutral)
        self.assertEqual(rep["status"], "warn")
        vac = next(it for it in rep["issues"] if it["code"] == "VACUUM_THIN")
        self.assertAlmostEqual(vac["value"], 6.5, delta=0.2)
        self.assertEqual(vac["axis"], "c")

    def test_floating_atom_detection(self) -> None:
        neutral = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
        pos = np.asarray(neutral["positions"], dtype=np.float64)
        z_top = float(np.max(pos[:, 2]))
        # Place stray O atom 5.2 A above highest atom, ensuring vacuum is large enough
        cell = np.asarray(neutral["cell"], dtype=np.float64).copy()
        cell[2, 2] = max(cell[2, 2], z_top + 18.0)
        neutral["cell"] = cell.tolist()
        neutral["symbols"].append("O")
        neutral["positions"].append([2.0, 2.0, z_top + 5.2])

        rep = diagnose_structure(neutral)
        codes = [it["code"] for it in rep["issues"]]
        self.assertIn("FLOATING_ATOM", codes)
        flt = next(it for it in rep["issues"] if it["code"] == "FLOATING_ATOM")
        self.assertIn(len(neutral["symbols"]) - 1, flt["atoms"])

    def test_buried_adsorbate_detection(self) -> None:
        neutral = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
        pos = np.asarray(neutral["positions"], dtype=np.float64).copy()
        syms = neutral["symbols"]
        pt_z = [pos[i, 2] for i, s in enumerate(syms) if s == "Pt"]
        mid_z = 0.5 * (min(pt_z) + max(pt_z))
        # Move C/O into interior of slab (in an interstitial pocket to check buried warning)
        c_idx = syms.index("C")
        o_idx = syms.index("O")
        pos[c_idx] = [1.4, 1.4, mid_z]
        pos[o_idx] = [1.4, 1.4, mid_z + 1.15]
        neutral["positions"] = pos.tolist()

        rep = diagnose_structure(neutral)
        codes = [it["code"] for it in rep["issues"]]
        self.assertIn("ADSORBATE_BURIED", codes)

    def test_wrap_split_molecule_detection(self) -> None:
        # H2O molecule split across periodic z=0 / z=15 boundary (raw d ~ 14.04 A, MIC d = 0.96 A)
        neutral = {
            "symbols": ["O", "H", "H"],
            "positions": [
                [5.0, 5.0, 0.20],
                [5.0, 5.0, 14.24],
                [5.76, 5.0, 0.78],
            ],
            "cell": [[15.0, 0.0, 0.0], [0.0, 15.0, 0.0], [0.0, 0.0, 15.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        rep = diagnose_structure(neutral)
        codes = [it["code"] for it in rep["issues"]]
        self.assertIn("WRAP_SPLIT", codes)
        ws = next(it for it in rep["issues"] if it["code"] == "WRAP_SPLIT")
        self.assertAlmostEqual(ws["mic_distance_A"], 0.96, places=2)

    def test_force_spike_detection(self) -> None:
        neutral = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
        n = len(neutral["symbols"])
        forces = np.zeros((n, 3), dtype=np.float64)
        forces[-1] = [0.0, 0.0, 12.5]
        neutral["vectors"] = {"forces": forces.tolist()}

        rep = diagnose_structure(neutral)
        codes = [it["code"] for it in rep["issues"]]
        self.assertIn("FORCE_SPIKE", codes)
        fs = next(it for it in rep["issues"] if it["code"] == "FORCE_SPIKE")
        self.assertAlmostEqual(fs["value"], 12.5, places=2)
        self.assertIn(n - 1, fs["atoms"])

    def test_non_finite_and_degenerate_cell(self) -> None:
        bad = {
            "symbols": ["Cu", "Cu"],
            "positions": [[0.0, 0.0, 0.0], [float("nan"), 1.0, 2.0]],
            "cell": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        rep = diagnose_structure(bad)
        self.assertEqual(rep["status"], "error")
        codes = {it["code"] for it in rep["issues"]}
        self.assertIn("NON_FINITE_COORD", codes)
        self.assertIn("CELL_DEGENERATE", codes)

    def test_token_budget_and_large_supercell_speed(self) -> None:
        """Report stays compact (~<=250 approx tokens) and scales fast on 2,000+ atoms."""
        neutral = _load_neutral(EXAMPLES_DIR / "fcc_cu_bulk.cif", replicate=(3, 3, 3))  # 2,916 atoms
        self.assertEqual(len(neutral["symbols"]), 2916)
        t0 = time.perf_counter()
        rep = diagnose_structure(neutral)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertEqual(rep["status"], "ok")
        self.assertLess(elapsed_ms, 2500.0, f"Diagnostics too slow on 2,048 atoms: {elapsed_ms:.1f} ms")
        compact_json = json.dumps(rep, separators=(",", ":"))
        approx_tokens = len(compact_json) / 4.0
        self.assertLess(approx_tokens, 200.0, f"Compact JSON too large: ~{approx_tokens:.0f} tokens")
        self.assertEqual(classify_system(neutral), "bulk_crystal")

    def test_triclinic_pbc_clash_and_numpy_pbc_array(self) -> None:
        """Skewed triclinic cell clash with numpy bool pbc array must be detected accurately."""
        cell = np.array([[10.0, 2.5, 0.0], [1.5, 9.5, 0.0], [0.0, 0.0, 12.0]], dtype=np.float64)
        # Place atom 1 at atom 0 + cell[0] + cell[1] - [0.80, 0, 0] -> true MIC dist = 0.80 A
        p0 = np.array([0.2, 0.2, 5.0])
        p1 = p0 + np.array([-0.80, 0.0, 0.0]) + cell[0] + cell[1]
        # Wrap p1 into unit cell
        inv_c = np.linalg.inv(cell)
        p1_w = np.mod(p1 @ inv_c, 1.0) @ cell
        neutral = {
            "symbols": ["Pt", "C"],
            "positions": [p0.tolist(), p1_w.tolist()],
            "cell": cell.tolist(),
            "pbc": np.array([True, True, True]),
            "has_cell": True,
        }
        rep = diagnose_structure(neutral)
        self.assertEqual(rep["status"], "error")
        clash = next(it for it in rep["issues"] if it["code"] == "CLASH")
        self.assertAlmostEqual(clash["value"], 0.80, places=2)
        self.assertTrue(clash["across_pbc"])

    def test_nonperiodic_slab_vacuum_does_not_warn(self) -> None:
        """Open boundary (pbc[2]=False) along slab normal has no periodic images -> no VACUUM_THIN."""
        neutral = _load_neutral(EXAMPLES_DIR / "co_on_pt111.vasp")
        pos = np.asarray(neutral["positions"], dtype=np.float64)
        z_span = float(np.max(pos[:, 2]) - np.min(pos[:, 2]))
        cell = np.asarray(neutral["cell"], dtype=np.float64).copy()
        cell[2] = np.array([0.0, 0.0, z_span + 6.5])
        neutral["cell"] = cell.tolist()
        neutral["pbc"] = [True, True, False]

        rep = diagnose_structure(neutral)
        codes = [it["code"] for it in rep["issues"]]
        self.assertNotIn("VACUUM_THIN", codes)

    def test_malformed_positions_shape_returns_error_not_crash(self) -> None:
        bad = {
            "symbols": ["Cu", "Cu"],
            "positions": [[0.0, 0.0], [1.0, 2.0]],  # 2D instead of 3D
            "cell": [[10.0, 0.0], [0.0, 10.0]],     # malformed cell
            "pbc": [True, True, True],
            "has_cell": True,
        }
        rep = diagnose_structure(bad)
        self.assertEqual(rep["status"], "error")
        self.assertEqual(rep["issues"][0]["code"], "NON_FINITE_COORD")


if __name__ == "__main__":
    unittest.main()
