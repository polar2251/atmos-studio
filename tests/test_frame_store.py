"""Tests for lazy, random-access, ragged-capable FrameStore and NPT fractional unwrapping."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from atmos_studio.core.frame_store import FrameStore, summarize_frame, unwrap_trajectory_positions


def _write_lammps_dump(path: Path) -> None:
    # 3 frames: frame 0 orthogonal (2 atoms, unsorted ids), frame 1 triclinic (3 atoms = ragged), frame 2 scaled xs/ys/zs
    text = """ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id type x y z fx fy fz q
2 2 5.0 5.0 5.0 0.1 0.0 0.0 -0.5
1 1 1.0 2.0 3.0 -0.1 0.2 0.0 0.5
ITEM: TIMESTEP
100
ITEM: NUMBER OF ATOMS
3
ITEM: BOX BOUNDS xy xz yz pp pp pp
0.0 10.0 1.0
0.0 10.0 0.0
0.0 10.0 0.0
ITEM: ATOMS id type xu yu zu q
1 1 1.2 2.0 3.0 0.5
2 2 5.1 5.0 5.0 -0.5
3 1 8.0 8.0 8.0 0.25
ITEM: TIMESTEP
200
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0.0 10.0
0.0 10.0
0.0 10.0
ITEM: ATOMS id type xs ys zs ix iy iz
1 1 0.1 0.2 0.3 1 0 0
2 2 0.5 0.5 0.5 0 0 0
"""
    path.write_text(text, encoding="utf-8")


def _write_extxyz(path: Path) -> None:
    text = """2
Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3 energy=-10.5 pbc="T T T"
Cu 0.0 0.0 0.0 0.1 0.0 0.0
Cu 2.5 0.0 0.0 -0.1 0.0 0.0
3
Lattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3 energy=-11.25 pbc="T T T"
Cu 0.1 0.0 0.0
Cu 2.6 0.0 0.0
O 5.0 5.0 5.0
"""
    path.write_text(text, encoding="utf-8")


def _write_xdatcar_npt(path: Path) -> None:
    text = """Cu NPT
1.0
10.0 0.0 0.0
0.0 10.0 0.0
0.0 0.0 10.0
Cu
2
Direct configuration=     1
0.05 0.0 0.0
0.95 0.0 0.0
Cu NPT
1.0
11.0 0.0 0.0
0.0 11.0 0.0
0.0 0.0 11.0
Cu
2
Direct configuration=     2
0.98 0.0 0.0
0.02 0.0 0.0
"""
    path.write_text(text, encoding="utf-8")


class TestFrameStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_lammps_dump_orthogonal_triclinic_scaled_and_ragged(self) -> None:
        p = self.tmp / "traj.lammpstrj"
        _write_lammps_dump(p)
        store = FrameStore(path=p, type_map={1: "Li", 2: "S"}, cache_size=2)
        self.assertEqual(store.format, "lammps_dump")
        self.assertEqual(len(store), 3)
        self.assertEqual(store.cache_len, 0)

        f0 = store[0]
        # Sorted by LAMMPS atom id (1 then 2)
        self.assertEqual(f0["symbols"], ["Li", "S"])
        self.assertEqual(f0["uids"], [1, 2])
        np.testing.assert_allclose(f0["positions"][0], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(f0["forces"][0], [-0.1, 0.2, 0.0])
        self.assertEqual(f0["scalars"]["q"], [0.5, -0.5])
        self.assertEqual(f0["info"]["timestep"], 0)

        # Frame 1: ragged 3 atoms + triclinic xy=1.0
        f1 = store[1]
        self.assertEqual(len(f1["symbols"]), 3)
        self.assertEqual(f1["symbols"], ["Li", "S", "Li"])
        self.assertAlmostEqual(f1["cell"][1][0], 1.0)
        self.assertEqual(f1["info"]["timestep"], 100)

        # Frame 2: scaled + image shift ix=1 -> x = 0.1*10 + 1*10 = 11.0; LRU cache stays <= 2
        f2 = store[2]
        self.assertEqual(store.cache_len, 2)
        np.testing.assert_allclose(f2["positions"][0], [11.0, 2.0, 3.0])

        sums = store.all_frame_summaries()
        self.assertEqual([s.n_atoms for s in sums], [2, 3, 2])
        self.assertAlmostEqual(sums[0].fmax, float(np.hypot(-0.1, 0.2)), places=6)

    def test_extxyz_ragged_energy_and_forces(self) -> None:
        p = self.tmp / "neb.extxyz"
        _write_extxyz(p)
        store = FrameStore(path=p)
        self.assertEqual(store.format, "xyz")
        self.assertEqual(len(store), 2)
        self.assertAlmostEqual(store[0]["energy"], -10.5)
        self.assertEqual(len(store[1]["symbols"]), 3)
        self.assertAlmostEqual(store.frame_summary(1).energy, -11.25)

    def test_xdatcar_npt_variable_box_and_unwrapping(self) -> None:
        p = self.tmp / "XDATCAR"
        _write_xdatcar_npt(p)
        store = FrameStore(path=p)
        self.assertEqual(store.format, "xdatcar")
        self.assertEqual(len(store), 2)
        self.assertAlmostEqual(store.frame_summary(0).volume, 1000.0)
        self.assertAlmostEqual(store.frame_summary(1).volume, 1331.0)

        # Atom 0 moved from frac 0.05 -> 0.98 (df = -0.07 across PBC); Atom 1 from 0.95 -> 0.02 (df = +0.07)
        unwrapped, syms = unwrap_trajectory_positions(store)
        self.assertEqual(syms, ["Cu", "Cu"])
        # Midpoint cell length is 10.5 Å -> dx_0 = -0.07 * 10.5 = -0.735 Å, dx_1 = +0.735 Å
        np.testing.assert_allclose(unwrapped[1, 0, 0] - unwrapped[0, 0, 0], -0.735, atol=1e-6)
        np.testing.assert_allclose(unwrapped[1, 1, 0] - unwrapped[0, 1, 0], +0.735, atol=1e-6)

    def test_memory_store_and_ragged_unwrap_rejection(self) -> None:
        f0 = {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "has_cell": False}
        f1 = {"symbols": ["Cu", "Cu"], "positions": [[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], "has_cell": False}
        store = FrameStore(frames=[f0, f1])
        self.assertEqual(len(store), 2)
        self.assertEqual(summarize_frame(store[1], 1).n_atoms, 2)
        with self.assertRaises(ValueError):
            unwrap_trajectory_positions(store)

    def test_lammps_negative_tilt_abc_origin_units_labels_velocities_and_header_summaries(self) -> None:
        # ITEM: UNITS header, negative tilt xy=-1 (-1 10 -1 => lx==10), string type labels, vx/vy/vz, id-less frame
        p = self.tmp / "adv.lammpstrj"
        p.write_text(
            """ITEM: UNITS
metal
ITEM: TIMESTEP
10
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS xy xz yz pp pp pp
-1.0 10.0 -1.0
0.0 10.0 0.0
0.0 10.0 0.0
ITEM: ATOMS id type xu yu zu vx vy vz
1 Li 1.0 2.0 3.0 0.5 -0.2 0.1
2 S 4.0 5.0 6.0 -0.1 0.3 0.0
ITEM: TIMESTEP
20
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS abc origin pp pp ff
10.0 0.0 0.0 1.0
1.5 9.0 0.0 2.0
0.0 0.0 12.0 3.0
ITEM: ATOMS type x y z
Li 2.0 4.0 6.0
S 5.0 6.0 9.0
""",
            encoding="utf-8",
        )
        store = FrameStore(path=p, cache_size=10, max_cache_atoms=2)
        self.assertEqual(store.format, "lammps_dump")
        self.assertEqual(len(store), 2)
        # Header-only summaries must NOT parse any atom rows into cache!
        sums = store.all_frame_summaries()
        self.assertEqual(store.cache_len, 0)
        self.assertEqual([s.timestep for s in sums], [10, 20])
        self.assertAlmostEqual(sums[0].cell_lengths[0], 10.0, places=6)
        self.assertAlmostEqual(sums[0].volume, 1000.0, places=6)
        self.assertAlmostEqual(sums[1].volume, 1080.0, places=6)

        f0 = store[0]
        self.assertEqual(f0["symbols"], ["Li", "S"])
        self.assertEqual(f0["scalars"]["type"], ["Li", "S"])
        self.assertTrue(f0["info"].get("unwrapped"))
        self.assertIn("velocities", f0)
        self.assertNotIn("momenta", f0)
        np.testing.assert_allclose(f0["velocities"][0], [0.5, -0.2, 0.1])
        self.assertIs(f0["vectors"]["velocities"], f0["velocities"])
        # Negative tilt: xlo_t = -1 - (-1) = 0, xhi_t = 10 - 0 = 10 => lx == 10
        self.assertAlmostEqual(f0["cell"][0][0], 10.0, places=6)
        self.assertAlmostEqual(f0["cell"][1][0], -1.0, places=6)

        # Frame 1: general triclinic abc origin + id-less; atom-budget cache evicts frame 0 (max_cache_atoms=2)
        f1 = store[1]
        self.assertEqual(store.cache_len, 1)
        self.assertEqual(f1["pbc"], [True, True, False])
        self.assertEqual(f1["info"].get("has_explicit_ids"), False)
        np.testing.assert_allclose(f1["cell"][1], [1.5, 9.0, 0.0])
        # Origin [1, 2, 3] subtracted
        np.testing.assert_allclose(f1["positions"][0], [1.0, 2.0, 3.0])

    def test_xdatcar_fixed_cell_and_truncated_eof(self) -> None:
        # Fixed-cell XDATCAR with 2 complete configs + 1 truncated final config
        p = self.tmp / "XDATCAR"
        p.write_text(
            """Cu fixed
1.0
5.0 0.0 0.0
0.0 5.0 0.0
0.0 0.0 5.0
Cu
2
Direct configuration=     1
0.0 0.0 0.0
0.5 0.5 0.5
Direct configuration=     2
0.1 0.0 0.0
0.6 0.5 0.5
Direct configuration=     3
0.2 0.0 0.0
""",
            encoding="utf-8",
        )
        store = FrameStore(path=p)
        self.assertEqual(store.format, "xdatcar")
        self.assertEqual(len(store), 2)
        self.assertEqual(store.cache_len, 0)
        self.assertAlmostEqual(store.frame_summary(0).volume, 125.0)
        np.testing.assert_allclose(store[1]["positions"][0], [0.5, 0.0, 0.0])

    def test_unwrap_pbc_transition_and_uid_reordering(self) -> None:
        # Frame 0 non-periodic, Frame 1 periodic, UIDs swapped in Frame 1
        f0 = {
            "symbols": ["Li", "S"],
            "positions": [[1.0, 0.0, 0.0], [5.0, 0.0, 0.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [False, False, False],
            "has_cell": True,
            "uids": [101, 202],
        }
        f1 = {
            "symbols": ["S", "Li"],
            "positions": [[5.2, 0.0, 0.0], [1.3, 0.0, 0.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "uids": [202, 101],
        }
        unw, syms = unwrap_trajectory_positions([f0, f1])
        self.assertEqual(syms, ["Li", "S"])
        np.testing.assert_allclose(unw[1, 0], [1.3, 0.0, 0.0])
        np.testing.assert_allclose(unw[1, 1], [5.2, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
