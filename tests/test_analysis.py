"""Tests for pure-core OVITO-style analysis engine (RDF, CN, a-CNA, Displacement, MSD, NEB, Compare)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import time
import unittest

import numpy as np

from atmos_studio.core.analysis import (
    ACNA_LABELS,
    compare_structures,
    compute_acna,
    compute_cn_histogram,
    compute_displacement,
    compute_msd,
    compute_neb_profile,
    compute_rdf,
)


def _fcc_supercell(a: float = 3.6, rep: int = 3, sym: str = "Cu") -> dict:
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
    pts = []
    for ix in range(rep):
        for iy in range(rep):
            for iz in range(rep):
                pts.append((basis + np.array([ix, iy, iz])) * a)
    pos = np.vstack(pts)
    L = a * rep
    return {
        "symbols": [sym] * len(pos),
        "positions": pos.tolist(),
        "cell": [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(len(pos))),
    }


def _bcc_supercell(a: float = 2.87, rep: int = 3, sym: str = "Fe") -> dict:
    basis = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    pts = [(basis + np.array([ix, iy, iz])) * a for ix in range(rep) for iy in range(rep) for iz in range(rep)]
    pos = np.vstack(pts)
    L = a * rep
    return {
        "symbols": [sym] * len(pos),
        "positions": pos.tolist(),
        "cell": [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(len(pos))),
    }


def _hcp_supercell(a: float = 3.21, rep: int = 3, sym: str = "Mg") -> dict:
    c = a * math.sqrt(8.0 / 3.0)
    cell_u = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]])
    frac_b = np.array([[0.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0, 0.5]])
    pts = []
    for ix in range(rep):
        for iy in range(rep):
            for iz in range(rep):
                pts.append((frac_b + np.array([ix, iy, iz])) @ cell_u)
    pos = np.vstack(pts)
    return {
        "symbols": [sym] * len(pos),
        "positions": pos.tolist(),
        "cell": (cell_u * rep).tolist(),
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(len(pos))),
    }


def _icosahedron_13() -> dict:
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        [0.0, 0.0, 0.0],
        [0.0, 1.0, phi], [0.0, -1.0, phi], [0.0, 1.0, -phi], [0.0, -1.0, -phi],
        [1.0, phi, 0.0], [-1.0, phi, 0.0], [1.0, -phi, 0.0], [-1.0, -phi, 0.0],
        [phi, 0.0, 1.0], [-phi, 0.0, 1.0], [phi, 0.0, -1.0], [-phi, 0.0, -1.0],
    ]
    pts = np.asarray(verts, dtype=np.float64) * 1.4
    return {
        "symbols": ["Ar"] * 13,
        "positions": pts.tolist(),
        "cell": [[0.0] * 3] * 3,
        "pbc": [False, False, False],
        "has_cell": False,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(13)),
    }


class TestAnalysisEngine(unittest.TestCase):
    def test_rdf_fcc_cu_shells_and_speed(self) -> None:
        cu = _fcc_supercell(a=3.60, rep=3)
        res = compute_rdf(cu, r_max=5.0, n_bins=100)
        self.assertTrue(res.periodic)
        self.assertEqual(res.n_frames, 1)
        # First shell at a / sqrt(2) = 2.5456 Å, running N(r) just after 1st shell == 12.0
        r1 = 3.60 / math.sqrt(2.0)
        peak_r = float(res.r[int(np.argmax(res.g_r))])
        self.assertAlmostEqual(peak_r, r1, delta=0.06)
        idx_after_r1 = int(np.searchsorted(res.r, 3.0))
        self.assertAlmostEqual(float(res.coord_r[idx_after_r1]), 12.0, delta=0.05)

        # Partial RDF on binary ordered rock-salt-like cell
        cu_part = dict(cu)
        cu_part["symbols"] = ["Li" if i % 2 == 0 else "S" for i in range(len(cu["symbols"]))]
        part = compute_rdf(cu_part, r_max=4.0, n_bins=80, pair="Li-S")
        self.assertEqual(part.pair, ("Li", "S"))
        self.assertGreater(float(part.g_r.max()), 1.0)

        # Opt-in performance check (gated behind ATMOS_PERF=1 so CI never flakes)
        if os.environ.get("ATMOS_PERF") == "1":
            big = _fcc_supercell(a=3.60, rep=8)  # 4 * 512 = 2048 atoms
            t0 = time.perf_counter()
            compute_rdf(big, r_max=5.0, n_bins=100)
            self.assertLess(time.perf_counter() - t0, 1.0)

    def test_sheared_cell_rdf_and_acna_invariance(self) -> None:
        cu = _fcc_supercell(a=3.60, rep=3)
        L = 3.60 * 3.0
        # Unimodular shear of the lattice vectors: same physical Bravais lattice, sheared cell matrix
        sheared = dict(cu)
        sheared["cell"] = [[L, 0.0, 0.0], [L, L, 0.0], [L, 0.0, L]]
        r_orth = compute_rdf(cu, r_max=5.0, n_bins=80)
        r_shr = compute_rdf(sheared, r_max=5.0, n_bins=80)
        np.testing.assert_allclose(r_shr.g_r, r_orth.g_r, atol=1e-9)
        np.testing.assert_allclose(r_shr.coord_r, r_orth.coord_r, atol=1e-9)

        a_shr = compute_acna(sheared)
        self.assertEqual(a_shr.counts[1], len(a_shr.types))

    def test_cn_histogram_and_brushing_indices(self) -> None:
        cu = _fcc_supercell(a=3.60, rep=2)
        # Delete 1 atom to create lower-CN defect neighbors
        cu["symbols"] = cu["symbols"][1:]
        cu["positions"] = cu["positions"][1:]
        cu["uids"] = cu["uids"][1:]
        res = compute_cn_histogram(cu)
        self.assertEqual(sum(res.counts), len(cu["symbols"]))
        self.assertIn(11, res.bin_atoms)
        self.assertEqual(len(res.bin_atoms[11]), 12)  # 12 neighbors around an FCC vacancy
        self.assertIn(12, res.bin_atoms)

    def test_acna_classifies_fcc_hcp_bcc_and_ico(self) -> None:
        fcc = compute_acna(_fcc_supercell(a=3.6, rep=3))
        self.assertEqual(fcc.counts[1], len(fcc.types))
        self.assertAlmostEqual(fcc.fractions[1], 1.0)

        hcp = compute_acna(_hcp_supercell(a=3.21, rep=3))
        self.assertEqual(hcp.counts[2], len(hcp.types))

        bcc = compute_acna(_bcc_supercell(a=2.87, rep=3))
        self.assertEqual(bcc.counts[3], len(bcc.types))

        ico = compute_acna(_icosahedron_13())
        self.assertEqual(int(ico.types[0]), 4)  # central atom is icosahedral
        self.assertEqual(ACNA_LABELS[4], "ICO")

    def test_displacement_mic_and_uid_reordering(self) -> None:
        a = {
            "symbols": ["Cu", "Cu"],
            "positions": [[0.2, 0.0, 0.0], [5.0, 0.0, 0.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "uids": [10, 20],
        }
        # Atom uid=10 wrapped across x=0 boundary to x=9.9 (true dx = -0.3), and uids reversed!
        b = {
            "symbols": ["Cu", "Cu"],
            "positions": [[5.4, 0.0, 0.0], [9.9, 0.0, 0.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "uids": [20, 10],
        }
        res = compute_displacement(b, a, mic=True)
        # In b's order: idx 0 is uid=20 (+0.4), idx 1 is uid=10 (-0.3)
        np.testing.assert_allclose(res.vectors[0], [0.4, 0.0, 0.0], atol=1e-9)
        np.testing.assert_allclose(res.vectors[1], [-0.3, 0.0, 0.0], atol=1e-9)
        self.assertAlmostEqual(res.max_disp, 0.4, places=6)

    def test_msd_ballistic_and_npt_unwrap(self) -> None:
        # 2 atoms moving in opposite x directions (+0.5 Å/step, -0.5 Å/step -> COM=0) in a fluctuating NPT box!
        frames = []
        for t in range(12):
            L = 10.0 + 0.2 * math.sin(t)
            x0 = (0.5 * t) % L
            x1 = (5.0 - 0.5 * t) % L
            frames.append(
                {
                    "symbols": ["Li", "S"],
                    "positions": [[x0, 2.0, 2.0], [x1, 7.0, 7.0]],
                    "cell": [[L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "uids": [0, 1],
                }
            )
        res = compute_msd(frames, dt_fs=100.0, max_lag=6, remove_com=False)
        self.assertEqual(len(res.lags), 7)
        self.assertGreater(res.total_msd[6], res.total_msd[3])
        self.assertGreater(res.diffusion_a2_per_ps["Li"], 0.0)
        self.assertAlmostEqual(res.diffusion_cm2_per_s["Total"], res.diffusion_a2_per_ps["Total"] * 1e-4)

        # Exact FFT MSD equivalence against strided direct calculation on random walk + 2D dim=2 check
        rng = np.random.default_rng(42)
        n_f, n_a = 20, 6
        steps = rng.normal(0.0, 0.25, size=(n_f, n_a, 3))
        traj_pos = np.cumsum(steps, axis=0)
        rw_frames = [
            {"symbols": ["Li", "Li", "S", "S", "S", "S"], "positions": traj_pos[t].tolist(), "has_cell": False}
            for t in range(n_f)
        ]
        res_fft = compute_msd(rw_frames, dt_fs=50.0, max_lag=10, remove_com=False, dim=3)
        # Direct brute-force reference for every lag
        for lag in range(1, 11):
            d = traj_pos[lag:] - traj_pos[:-lag]
            ref_tot = float(np.mean(np.sum(d * d, axis=2)))
            ref_li = float(np.mean(np.sum(d[:, :2] ** 2, axis=2)))
            self.assertAlmostEqual(float(res_fft.total_msd[lag]), ref_tot, places=9)
            self.assertAlmostEqual(float(res_fft.by_element["Li"][lag]), ref_li, places=9)

        # 2D slab diffusion uses divisor 4 instead of 6 => D(2D) == 1.5 * D(3D)
        res_2d = compute_msd(rw_frames, dt_fs=50.0, max_lag=10, remove_com=False, dim=2)
        self.assertAlmostEqual(res_2d.diffusion_a2_per_ps["Total"], 1.5 * res_fft.diffusion_a2_per_ps["Total"], places=9)

        # Mass-weighted COM: heavy S fixed, light Li moves +1 Å/step => Li retains most displacement
        com_frames = [
            {
                "symbols": ["Li", "S"],
                "positions": [[float(t), 0.0, 0.0], [5.0, 0.0, 0.0]],
                "has_cell": False,
            }
            for t in range(6)
        ]
        res_com = compute_msd(com_frames, dt_fs=100.0, max_lag=3, remove_com=True)
        # Mass fraction of S is ~32.06 / (6.94 + 32.06) = 0.822 -> Li relative disp at lag 1 is 0.822 Å -> MSD ~ 0.676
        expected_li_frac = 32.06 / (6.94 + 32.06)
        self.assertAlmostEqual(float(res_com.by_element["Li"][1]), expected_li_frac ** 2, delta=0.01)

        with self.assertRaises(ValueError):
            compute_msd(rw_frames, max_lag=0)

    def test_neb_profile_with_and_without_forces(self) -> None:
        # 5 images along x in [0, 4] Å with E(s) = sin(pi * s / 4) -> exact barrier = 1.0 eV
        frames = []
        for k in range(5):
            x = float(k)
            e = math.sin(math.pi * x / 4.0)
            deds = (math.pi / 4.0) * math.cos(math.pi * x / 4.0)
            frames.append(
                {
                    "symbols": ["H"],
                    "positions": [[x, 0.0, 0.0]],
                    "cell": [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "energy": e,
                    "forces": [[-deds, 0.0, 0.0]],
                }
            )
        res = compute_neb_profile(frames)
        self.assertTrue(res.has_force_tangents)
        self.assertAlmostEqual(res.forward_barrier, 1.0, delta=0.01)
        self.assertAlmostEqual(res.reverse_barrier, 1.0, delta=0.01)
        self.assertAlmostEqual(res.reaction_energy, 0.0, delta=1e-6)
        self.assertAlmostEqual(res.saddle_s, 2.0, delta=0.05)

        # Without forces: still produces smooth curve & accurate barrier
        no_f = [{k: v for k, v in fr.items() if k != "forces"} for fr in frames]
        res2 = compute_neb_profile(no_f)
        self.assertFalse(res2.has_force_tangents)
        self.assertAlmostEqual(res2.forward_barrier, 1.0, delta=0.05)

        # Coincident duplicate image must NOT yield NaN or 0 barrier
        coinc = [no_f[0], no_f[1], dict(no_f[1]), no_f[2], no_f[3], no_f[4]]
        res_coinc = compute_neb_profile(coinc)
        self.assertTrue(np.all(np.isfinite(res_coinc.curve_e)))
        self.assertAlmostEqual(res_coinc.forward_barrier, 1.0, delta=0.05)

    def test_compare_structures_kabsch_and_periodic_volume(self) -> None:
        # Isolated molecule rotated 90 deg around z + translated -> Kabsch RMSD == 0
        mol_a = {
            "symbols": ["O", "H", "H"],
            "positions": [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]],
            "has_cell": False,
        }
        rot90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        pts_b = (np.asarray(mol_a["positions"]) @ rot90.T) + np.array([3.0, -2.0, 1.5])
        mol_b = {"symbols": ["O", "H", "H"], "positions": pts_b.tolist(), "has_cell": False}
        res_k = compare_structures(mol_a, mol_b, kabsch=True)
        self.assertTrue(res_k.kabsch_used)
        self.assertAlmostEqual(res_k.rmsd, 0.0, places=6)

        # Periodic expansion +10% linear -> +33.1% volume
        c1 = _fcc_supercell(a=3.6, rep=1)
        c2 = _fcc_supercell(a=3.96, rep=1)
        res_p = compare_structures(c1, c2, kabsch=True)  # kabsch ignored for periodic
        self.assertFalse(res_p.kabsch_used)
        self.assertAlmostEqual(res_p.volume_delta_pct, 33.1, delta=0.05)

        # Unwrapped LAMMPS frames (>L/2 displacement) must NOT be folded by MIC
        u0 = {
            "symbols": ["Li"],
            "positions": [[1.0, 0.0, 0.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "info": {"unwrapped": True},
        }
        u1 = {**u0, "positions": [[8.0, 0.0, 0.0]]}
        d_unw = compute_displacement(u1, u0, mic=True)
        np.testing.assert_allclose(d_unw.vectors[0], [7.0, 0.0, 0.0], atol=1e-9)

        # compare_structures aligns by UID and rejects species mismatches
        s_a = {"symbols": ["O", "H"], "positions": [[0, 0, 0], [1, 0, 0]], "has_cell": False, "uids": [1, 2]}
        s_b = {"symbols": ["H", "O"], "positions": [[1.2, 0, 0], [0, 0, 0]], "has_cell": False, "uids": [2, 1]}
        res_uid = compare_structures(s_a, s_b)
        self.assertAlmostEqual(res_uid.max_disp, 0.2, places=6)

        s_bad = {"symbols": ["N", "H"], "positions": [[0, 0, 0], [1, 0, 0]], "has_cell": False, "uids": [1, 2]}
        with self.assertRaises(ValueError):
            compare_structures(s_a, s_bad)

    def test_core_lazy_import_keeps_scipy_and_qt_unloaded(self) -> None:
        code = (
            "import sys, atmos_studio.core as core\n"
            "assert 'atmos_studio.core.analysis' not in sys.modules\n"
            "assert 'atmos_studio.core.frame_store' not in sys.modules\n"
            "assert 'PySide6' not in sys.modules\n"
            "assert core.compute_rdf.__module__ == 'atmos_studio.core.analysis'\n"
            "assert core.FrameStore.__module__ == 'atmos_studio.core.frame_store'\n"
            "print('S3_LAZY_OK')\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("S3_LAZY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
