"""Unit & integration tests for subregion packing, oxide hydroxylation, sandwich assembly, MCP ops, and `atmos build` CLI."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from atmos_studio.core.diagnostics import diagnose_structure
from atmos_studio.core.packer import pack_into_structure, pack_new_box
from atmos_studio.core.slab_builder import (
    assemble_sandwich,
    build_element_slab,
    cleave_custom_bulk_slab,
    hydroxylate_slab,
)


def _rutile_tio2_bulk() -> dict:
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
    return {
        "symbols": ["Ti", "Ti", "O", "O", "O", "O"],
        "positions": (frac @ cell).tolist(),
        "cell": cell.tolist(),
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
    }


def _dry_al2o3_0001_1x1() -> dict:
    """Charge-neutral Al-terminated 1x1 alpha-Al2O3(0001) slab (Al8O12, 20 atoms)."""
    from ase.spacegroup import crystal

    a, c = 4.759, 12.991
    bulk = crystal(
        ("Al", "O"),
        basis=[(0.0, 0.0, 0.352), (0.306, 0.0, 0.25)],
        spacegroup=167,
        cellpar=[a, a, c, 90, 90, 120],
        primitive_cell=False,
    )
    sc = bulk.repeat((1, 1, 2))
    pos = sc.get_positions()
    syms = np.array(sc.get_chemical_symbols())
    z = pos[:, 2]

    o_idx = np.where(syms == "O")[0]
    o_planes: list[float] = []
    for zv in np.sort(z[o_idx]):
        if not o_planes or abs(zv - o_planes[-1]) > 0.5:
            o_planes.append(float(zv))
        else:
            o_planes[-1] = 0.5 * (o_planes[-1] + float(zv))
    z_bot, z_top = o_planes[2], o_planes[5]
    keep_o = [int(i) for i in o_idx if (z_bot - 0.4) <= z[i] <= (z_top + 0.4)]
    al_idx = np.where(syms == "Al")[0]
    al_in = [int(i) for i in al_idx if (z_bot + 0.1) < z[i] < (z_top - 0.1)]
    al_hi = sorted([int(i) for i in al_idx if (z_top + 0.1) < z[i] < (z_top + 1.15)], key=lambda i: z[i])[:1]
    al_lo = sorted([int(i) for i in al_idx if (z_bot - 1.15) < z[i] < (z_bot - 0.1)], key=lambda i: -z[i])[:1]
    idx = sorted(al_in + al_hi + al_lo + keep_o)
    dry_pos = pos[idx].copy()
    dry_pos[:, 2] += 8.0 - float(dry_pos[:, 2].min())
    cell = sc.cell.array.copy()
    cell[2] = [0.0, 0.0, 30.0]
    return {
        "symbols": [str(syms[i]) for i in idx],
        "positions": dry_pos.tolist(),
        "cell": cell.tolist(),
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "energy": -123.45,
        "forces": [[0.01, 0.0, 0.0]] * len(idx),
    }


def _min_inter_mol_mic_dist(structure: dict) -> float:
    from ase.geometry import get_distances

    pos = np.asarray(structure["positions"], dtype=np.float64)
    cell = np.asarray(structure["cell"], dtype=np.float64)
    pbc = tuple(bool(p) for p in structure.get("pbc", (True, True, True)))
    mids = np.asarray(structure["scalars"]["mol_id"], dtype=np.int64)
    _, dist_mat = get_distances(pos, cell=cell, pbc=pbc)
    diff_mol = mids[:, None] != mids[None, :]
    return float(dist_mat[diff_mol].min()) if np.any(diff_mol) else float("inf")


class TestSubregionPacker(unittest.TestCase):
    def test_pack_new_box_subregion_bounds_and_clearance(self) -> None:
        res = pack_new_box(
            [("H2O", 8), ("CH4", 4)],
            box_size=(24.0, 20.0, 18.0),
            x_range=(6.0, 18.0),
            y_range=(4.0, 16.0),
            z_range=(3.0, 15.0),
            tolerance=2.0,
            seed=13,
            use_packmol=False,
        )
        pos = np.asarray(res.structure["positions"], dtype=np.float64)
        self.assertGreaterEqual(float(pos[:, 0].min()), 6.0 - 1e-9)
        self.assertLessEqual(float(pos[:, 0].max()), 18.0 + 1e-9)
        self.assertGreaterEqual(float(pos[:, 1].min()), 4.0 - 1e-9)
        self.assertLessEqual(float(pos[:, 1].max()), 16.0 + 1e-9)
        self.assertGreaterEqual(float(pos[:, 2].min()), 3.0 - 1e-9)
        self.assertLessEqual(float(pos[:, 2].max()), 15.0 + 1e-9)
        self.assertGreaterEqual(_min_inter_mol_mic_dist(res.structure), 1.99)
        self.assertIn("x=[6.0, 18.0]", res.summary)

    def test_pack_into_slab_ribbon_ortho_triclinic_and_packmol(self) -> None:
        # 1. Orthorhombic slab ribbon packing
        slab_o, _ = build_element_slab("Cu", hkl=(1, 0, 0), nx=6, ny=4, layers=3, vacuum=18.0)
        n_slab = len(slab_o["symbols"])
        res_o = pack_into_structure(
            slab_o,
            [("H2O", 6)],
            x_range=(5.0, 14.0),
            tolerance=2.0,
            seed=5,
            use_packmol=False,
        )
        added = np.asarray(res_o.structure["positions"], dtype=np.float64)[n_slab:]
        self.assertGreaterEqual(float(added[:, 0].min()), 5.0 - 1e-9)
        self.assertLessEqual(float(added[:, 0].max()), 14.0 + 1e-9)
        self.assertGreaterEqual(_min_inter_mol_mic_dist(res_o.structure), 1.99)
        self.assertIn("x=[5.0, 14.0]", res_o.summary)

        # 2. Triclinic Pt(111) slab subregion packing
        slab_t, _ = build_element_slab("Pt", hkl=(1, 1, 1), nx=5, ny=4, layers=3, vacuum=18.0)
        n_t = len(slab_t["symbols"])
        res_t = pack_into_structure(
            slab_t,
            [("H2O", 5)],
            x_range=(4.0, 12.0),
            y_range=(2.0, 8.0),
            tolerance=2.0,
            seed=9,
            use_packmol=False,
        )
        added_t = np.asarray(res_t.structure["positions"], dtype=np.float64)[n_t:]
        self.assertGreaterEqual(float(added_t[:, 0].min()), 4.0 - 1e-9)
        self.assertLessEqual(float(added_t[:, 0].max()), 12.0 + 1e-9)
        self.assertGreaterEqual(float(added_t[:, 1].min()), 2.0 - 1e-9)
        self.assertLessEqual(float(added_t[:, 1].max()), 8.0 + 1e-9)
        self.assertGreaterEqual(_min_inter_mol_mic_dist(res_t.structure), 1.99)

        # 3. External packmol receives exact subregion inside box bounds
        with tempfile.TemporaryDirectory() as td:
            fake_exe = Path(td) / "packmol.exe"
            fake_exe.write_text("stub", encoding="utf-8")

            def _fake_pm(cmd, input=None, cwd=None, **kwargs):
                txt = input.decode("utf-8")
                self.assertIn("inside box 6.000000 4.000000 3.000000 14.000000 12.000000 11.000000", txt)
                (Path(cwd) / "packed_out.xyz").write_text(
                    "3\npacked\nO 10.0 8.0 7.0\nH 10.9 8.0 7.0\nH 10.0 8.9 7.0\n",
                    encoding="utf-8",
                )
                return mock.Mock(returncode=0, stdout=b"Success!", stderr=b"")

            with mock.patch("atmos_studio.core.packer.subprocess.run", side_effect=_fake_pm):
                res_pm = pack_new_box(
                    [("H2O", 1)],
                    box_size=(20.0, 20.0, 20.0),
                    x_range=(6.0, 14.0),
                    y_range=(4.0, 12.0),
                    z_range=(3.0, 11.0),
                    tolerance=2.0,
                    packmol_exe=fake_exe,
                )
            self.assertEqual(res_pm.backend, "packmol")

    def test_pack_subregion_validation_rejects_bad_ranges(self) -> None:
        for bad in ((10.0, 10.0), (12.0, 8.0), (10.0, 10.5), (-1.0, 10.0), (2.0, 25.0), (float("nan"), 10.0), (True, 10.0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pack_new_box([("H2O", 1)], box_size=(15.0, 15.0, 15.0), x_range=bad, use_packmol=False)

        # Tilted (a, b) surface normal rejects x_range/y_range subregion packing cleanly
        tilted = {
            "symbols": ["Cu"],
            "positions": [[0.0, 0.0, 0.0]],
            "cell": [[10.0, 0.0, 1.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        with self.assertRaises(ValueError):
            pack_into_structure(tilted, [("H2O", 1)], x_range=(2.0, 8.0), use_packmol=False)

        # pack_into_structure accepts z_range and rejects z_range + z_min conflict
        slab, _ = build_element_slab("Cu", hkl=(1, 0, 0), nx=4, ny=4, layers=2, vacuum=18.0)
        res_zr = pack_into_structure(slab, [("H2O", 2)], x_range=(2.0, 8.0), z_range=(12.0, 17.5), use_packmol=False)
        self.assertEqual(res_zr.n_molecules_added, 2)
        with self.assertRaises(ValueError):
            pack_into_structure(slab, [("H2O", 1)], z_min=10.0, z_range=(10.0, 16.0), use_packmol=False)


class TestHydroxylationAndSandwich(unittest.TestCase):
    def test_al2o3_gibbsite_hydroxylation_charge_neutral_and_drops_labels(self) -> None:
        dry = _dry_al2o3_0001_1x1()
        self.assertEqual(dry["symbols"].count("Al"), 8)
        self.assertEqual(dry["symbols"].count("O"), 12)

        oh, res = hydroxylate_slab(
            dry,
            faces="both",
            coverage=1.0,
            oh_bond=0.975,
            tilt_deg=15.0,
            strip_outer_metal=True,
        )
        self.assertEqual(res.n_metals_stripped, 2)
        self.assertEqual(res.n_h_added, 6)
        self.assertEqual(res.top_h_added, 3)
        self.assertEqual(res.bottom_h_added, 3)
        n_al = oh["symbols"].count("Al")
        n_o = oh["symbols"].count("O")
        n_h = oh["symbols"].count("H")
        self.assertEqual((n_al, n_o, n_h), (6, 12, 6))
        self.assertEqual(3 * n_al + n_h - 2 * n_o, 0)  # strict formal charge neutrality
        self.assertNotIn("energy", oh)
        self.assertNotIn("forces", oh)
        self.assertIsNotNone(res.min_dist_a)
        self.assertGreaterEqual(res.min_dist_a, 1.35)
        self.assertIsNone(res.warning)

        # Verify exact O-H bond length 0.975 A on every added H
        from ase.geometry import get_distances

        pos = np.asarray(oh["positions"], dtype=np.float64)
        cell = np.asarray(oh["cell"], dtype=np.float64)
        o_idx = [i for i, s in enumerate(oh["symbols"]) if s == "O"]
        h_idx = [i for i, s in enumerate(oh["symbols"]) if s == "H"]
        _, dmat = get_distances(pos[h_idx], pos[o_idx], cell=cell, pbc=True)
        for row in dmat:
            self.assertAlmostEqual(float(row.min()), 0.975, places=3)

    def test_tio2_partial_coverage_idempotency_and_c_wrapped_slab(self) -> None:
        tio2_slab, _ = cleave_custom_bulk_slab(
            _rutile_tio2_bulk(),
            hkl=(1, 1, 0),
            layers=3,
            nx=2,
            ny=2,
            vacuum=16.0,
            termination_index=0,
            fix_bottom_layers=1,
        )
        # Half coverage on top face
        half, r1 = hydroxylate_slab(tio2_slab, faces="top", coverage=0.5, seed=7)
        self.assertEqual(r1.bottom_h_added, 0)
        self.assertGreaterEqual(r1.top_h_added, 2)
        self.assertEqual(len(half["fixed_axes"]), len(half["symbols"]))
        self.assertTrue(all(row == [False, False, False] for row in half["fixed_axes"][-r1.n_h_added :]))

        # Second call protonates ONLY the remaining top surface O sites
        full, r2 = hydroxylate_slab(half, faces="top", coverage=1.0, seed=7)
        self.assertEqual(r1.top_h_added + r2.top_h_added, 2 * r1.top_h_added)
        # Third call on already-saturated top face raises clearly
        with self.assertRaises(ValueError):
            hydroxylate_slab(full, faces="top", coverage=1.0)

        # c-wrapped slab produces the exact same H counts as unwrapped slab
        wrapped = dict(tio2_slab)
        w_pos = np.asarray(tio2_slab["positions"], dtype=np.float64)
        lz = float(tio2_slab["cell"][2][2])
        w_pos[:, 2] = np.mod(w_pos[:, 2] + 0.5 * lz, lz)
        wrapped["positions"] = w_pos.tolist()
        _unw_oh, r_unw = hydroxylate_slab(tio2_slab, faces="both", coverage=1.0)
        _wrp_oh, r_wrp = hydroxylate_slab(wrapped, faces="both", coverage=1.0)
        self.assertEqual((r_wrp.top_h_added, r_wrp.bottom_h_added), (r_unw.top_h_added, r_unw.bottom_h_added))

        # Metal-only slab rejects hydroxylation
        pt_slab, _ = build_element_slab("Pt", hkl=(1, 1, 1), nx=2, ny=2, layers=3, vacuum=12.0)
        with self.assertRaises(ValueError):
            hydroxylate_slab(pt_slab)

    def test_assemble_sandwich_confined_motif_zero_clash_and_validation(self) -> None:
        slab, _ = cleave_custom_bulk_slab(
            _rutile_tio2_bulk(),
            hkl=(1, 1, 0),
            layers=3,
            nx=2,
            ny=2,
            vacuum=12.0,
            termination_index=0,
        )
        oh_slab, _ = hydroxylate_slab(slab, faces="both", coverage=1.0)
        lx, ly = float(oh_slab["cell"][0][0]), float(oh_slab["cell"][1][1])
        film_res = pack_new_box(
            [("CH4", 4)],
            box_size=(lx, ly, 10.0),
            x_range=(1.5, lx - 1.5),
            z_range=(1.5, 8.5),
            tolerance=2.0,
            seed=21,
            use_packmol=False,
        )
        film = dict(film_res.structure)
        film["energy"] = -55.0

        sand, sres = assemble_sandwich(
            oh_slab,
            film,
            mirror_top=True,
            clearance=3.0,
            bottom_margin=2.0,
            vacuum=20.0,
            fix_outer_slab_layers=1,
        )
        self.assertEqual(sres.n_bottom, len(oh_slab["symbols"]))
        self.assertEqual(sres.n_film, len(film["symbols"]))
        self.assertEqual(sres.n_top, len(oh_slab["symbols"]))
        self.assertEqual(sres.n_atoms, 2 * len(oh_slab["symbols"]) + len(film["symbols"]))
        self.assertAlmostEqual(sres.z_gap_bottom_a, 3.0, places=3)
        self.assertAlmostEqual(sres.z_gap_top_a, 3.0, places=3)
        self.assertGreaterEqual(sres.min_cross_dist_a, 2.95)
        self.assertIsNone(sres.warning)
        self.assertNotIn("energy", sand)

        regions = sand["scalars"]["region"]
        mids = sand["scalars"]["mol_id"]
        self.assertEqual(regions.count(0), sres.n_bottom)
        self.assertEqual(regions.count(1), sres.n_film)
        self.assertEqual(regions.count(2), sres.n_top)
        self.assertTrue(all(m == 0 for m, r in zip(mids, regions) if r in (0, 2)))
        self.assertTrue(all(m >= 1 for m, r in zip(mids, regions) if r == 1))

        # Outer framework atoms (not just H) frozen on both bottom and top slabs; film free
        fixed = sand["fixed_axes"]
        b_frozen_syms = [s for s, f in zip(sand["symbols"][: sres.n_bottom], fixed[: sres.n_bottom]) if any(f)]
        t_frozen_syms = [s for s, f in zip(sand["symbols"][sres.n_bottom + sres.n_film :], fixed[sres.n_bottom + sres.n_film :]) if any(f)]
        self.assertTrue(any(s != "H" for s in b_frozen_syms), f"Expected non-H bottom framework frozen, got {b_frozen_syms}")
        self.assertTrue(any(s != "H" for s in t_frozen_syms), f"Expected non-H top framework frozen, got {t_frozen_syms}")
        self.assertTrue(all(row == [False, False, False] for row in fixed[sres.n_bottom : sres.n_bottom + sres.n_film]))

        # Diagnostics immediately recognizes confined_sandwich with zero clashes
        diag = diagnose_structure(sand)
        self.assertEqual(diag["geometry"].get("motif"), "confined_sandwich")
        self.assertFalse([i for i in diag.get("issues", []) if i["code"] in ("CLASH", "HH_CONTACT")])

        # Non-periodic film centers cleanly inside slab cell
        nonper_film = {
            "symbols": ["C", "H", "H", "H", "H"],
            "positions": [[0.0, 0.0, 0.0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63], [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]],
            "has_cell": False,
            "pbc": [False, False, False],
        }
        sand_np, sres_np = assemble_sandwich(oh_slab, nonper_film, clearance=3.0, vacuum=18.0)
        self.assertAlmostEqual(sres_np.z_gap_bottom_a, 3.0, places=3)
        self.assertAlmostEqual(sres_np.z_gap_top_a, 3.0, places=3)
        self.assertEqual(len(sand_np["symbols"]), 2 * len(oh_slab["symbols"]) + 5)

        # Mismatched lateral cell raises ValueError
        bad_film = dict(film)
        bad_film["cell"] = [[lx + 2.0, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, 10.0]]
        with self.assertRaises(ValueError):
            assemble_sandwich(oh_slab, bad_film)

        # Regression: NaN lateral_tol / min_hh_dist / film origin fail closed instead of bypassing checks
        with self.assertRaises(ValueError):
            assemble_sandwich(oh_slab, bad_film, lateral_tol=float("nan"))
        bad_origin_film = dict(film)
        bad_origin_film["origin"] = [0.0, float("nan"), 0.0]
        with self.assertRaises(ValueError):
            assemble_sandwich(oh_slab, bad_origin_film)
        with self.assertRaises(ValueError):
            hydroxylate_slab(slab, min_hh_dist=float("nan"))

        # Regression: mirror_top=False must NOT freeze the film-facing inner layer of top_slab
        fixed_bot, _ = cleave_custom_bulk_slab(
            _rutile_tio2_bulk(), hkl=(1, 1, 0), layers=3, nx=2, ny=2, vacuum=12.0, fix_bottom_layers=1
        )
        sand_nomir, sres_nomir = assemble_sandwich(fixed_bot, film, mirror_top=False, clearance=3.0, vacuum=18.0)
        top_fix_nomir = sand_nomir["fixed_axes"][sres_nomir.n_bottom + sres_nomir.n_film :]
        self.assertTrue(all(row == [False, False, False] for row in top_fix_nomir))

        # Regression: cKDTree path handles -1e-17 IEEE-754 wrap without crashing
        from atmos_studio.core.slab_builder import _min_cross_region_distance

        pa = np.tile(np.array([[-1e-17, 2.0, 2.0]], dtype=np.float64), (500, 1))
        pb = np.tile(np.array([[5.0, 2.0, 2.0]], dtype=np.float64), (500, 1))
        d_kd = _min_cross_region_distance(pa, pb, np.diag([10.0, 10.0, 10.0]), (True, True, True))
        self.assertAlmostEqual(d_kd, 5.0, places=4)

        # Regression: full-box periodic film with no vacuum keeps mol_id & mol_type intact (no split)
        full_box_film = {
            "symbols": ["C", "H", "C", "H"],
            "positions": [[2.0, 2.0, 0.2], [2.0, 2.0, 1.3], [2.0, 2.0, 2.5], [2.0, 2.0, 3.6]],
            "cell": [[lx, 0.0, 0.0], [0.0, ly, 0.0], [0.0, 0.0, 4.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "scalars": {"mol_id": [0, 0, 1, 1], "mol_type": [0, 0, 1, 1]},  # tests zero-based shift for both
        }
        sand_fb, sres_fb = assemble_sandwich(oh_slab, full_box_film, clearance=3.0, vacuum=18.0)
        fb_mids = sand_fb["scalars"]["mol_id"][sres_fb.n_bottom : sres_fb.n_bottom + 4]
        self.assertEqual(fb_mids, [1, 1, 2, 2])
        self.assertIn("mol_type", sand_fb["scalars"])
        fb_mtypes = sand_fb["scalars"]["mol_type"]
        self.assertEqual(fb_mtypes[: sres_fb.n_bottom], [0] * sres_fb.n_bottom)
        self.assertEqual(fb_mtypes[sres_fb.n_bottom : sres_fb.n_bottom + 4], [1, 1, 2, 2])
        self.assertEqual(fb_mtypes[sres_fb.n_bottom + 4 :], [0] * sres_fb.n_top)
        self.assertNotIn("mol_type", sand["scalars"])  # films without mol_type omit it
        # Malformed mol_type (bool / float / mismatched length) is omitted safely
        for bad_mt in ([True, False, True, False], [1.5, 1.5, 2.0, 2.0], [1, 2]):
            bad_mt_film = {**full_box_film, "scalars": {"mol_id": [1, 1, 2, 2], "mol_type": bad_mt}}
            sand_bmt, _ = assemble_sandwich(oh_slab, bad_mt_film, clearance=3.0, vacuum=18.0)
            self.assertNotIn("mol_type", sand_bmt["scalars"])
        fb_pos = np.asarray(sand_fb["positions"][sres_fb.n_bottom : sres_fb.n_bottom + 4])
        self.assertAlmostEqual(float(np.linalg.norm(fb_pos[1] - fb_pos[0])), 1.1, places=3)

        # Hydroxylation edge paths: faces='bottom', tilt=0, tiny-vacuum auto-expansion
        thin_slab, _ = cleave_custom_bulk_slab(
            _rutile_tio2_bulk(), hkl=(1, 1, 0), layers=2, nx=2, ny=2, vacuum=2.5, termination_index=0
        )
        oh_bot, r_bot = hydroxylate_slab(thin_slab, faces="bottom", tilt_deg=0.0)
        self.assertEqual(r_bot.top_h_added, 0)
        self.assertGreater(r_bot.bottom_h_added, 0)
        self.assertGreater(float(oh_bot["cell"][2][2]), float(thin_slab["cell"][2][2]))


class TestMcpAndCliBuilders(unittest.TestCase):
    def _cli(self, *argv: str) -> tuple[int, str, str]:
        from atmos_studio.cli import main

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_mcp_atmos_edit_hydroxylate_subregion_pack_and_sandwich(self) -> None:
        from atmos_studio import mcp_server

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_b1_") as td:
            tdp = Path(td)
            bulk_p = tdp / "tio2_bulk.json"
            bulk_p.write_text(json.dumps(_rutile_tio2_bulk()), encoding="utf-8")
            oh_p = tdp / "tio2_oh.extxyz"
            film_p = tdp / "film.extxyz"
            sand_p = tdp / "sandwich.extxyz"

            # 1. Chain build_slab + hydroxylate_slab via MCP atmos_edit
            res_oh = json.loads(
                mcp_server._tool_atmos_edit(
                    {
                        "out": str(oh_p),
                        "ops": [
                            {
                                "kind": "build_slab",
                                "params": {"bulk_path": str(bulk_p), "hkl": [1, 1, 0], "layers": 3, "nx": 2, "ny": 2, "vacuum": 12.0},
                            },
                            {"kind": "hydroxylate_slab", "params": {"faces": "both", "coverage": 1.0}},
                        ],
                    }
                )[0]["text"]
            )
            self.assertTrue(res_oh["ok"])
            self.assertEqual(res_oh["ops_applied"], ["build_slab", "hydroxylate_slab"])
            self.assertTrue(oh_p.is_file())

            # 2. Subregion pack via MCP atmos_edit
            from atmos_studio.convert import read_structure_frames

            oh_frame = read_structure_frames(oh_p)[0]
            lx, ly = float(oh_frame["cell"][0][0]), float(oh_frame["cell"][1][1])
            res_pk = json.loads(
                mcp_server._tool_atmos_edit(
                    {
                        "out": str(film_p),
                        "ops": [
                            {
                                "kind": "pack",
                                "params": {
                                    "components": [["CH4", 3]],
                                    "box_size": [lx, ly, 9.0],
                                    "x_range": [1.5, lx - 1.5],
                                    "z_range": [1.5, 7.5],
                                    "use_packmol": False,
                                },
                            }
                        ],
                    }
                )[0]["text"]
            )
            self.assertTrue(res_pk["ok"])
            self.assertEqual(res_pk["atom_count"], 15)

            # 3. Genesis assemble_sandwich via MCP atmos_edit
            res_sw = json.loads(
                mcp_server._tool_atmos_edit(
                    {
                        "out": str(sand_p),
                        "ops": [
                            {
                                "kind": "assemble_sandwich",
                                "params": {
                                    "bottom_slab_path": str(oh_p),
                                    "film_path": str(film_p),
                                    "clearance": 3.0,
                                    "vacuum": 18.0,
                                    "fix_outer_slab_layers": 1,
                                },
                            }
                        ],
                    }
                )[0]["text"]
            )
            self.assertTrue(res_sw["ok"])
            self.assertEqual(res_sw["ops_applied"], ["assemble_sandwich"])
            self.assertEqual(res_sw["atom_count"], 2 * res_oh["atom_count"] + 15)

            # 4. MCP atmos_edit pack with z_range directly onto an existing periodic slab
            slab_packed_p = tdp / "slab_packed.extxyz"
            res_sp = json.loads(
                mcp_server._tool_atmos_edit(
                    {
                        "path": str(oh_p),
                        "out": str(slab_packed_p),
                        "ops": [
                            {
                                "kind": "pack",
                                "params": {
                                    "components": [["H2O", 2]],
                                    "x_range": [1.5, lx - 1.5],
                                    "z_range": [14.0, 21.0],
                                    "use_packmol": False,
                                },
                            }
                        ],
                    }
                )[0]["text"]
            )
            self.assertTrue(res_sp["ok"])
            self.assertEqual(res_sp["atom_count"], res_oh["atom_count"] + 6)

    def test_cli_atmos_build_pipeline_and_lazy_help(self) -> None:
        # Help does not import numpy
        root = Path(__file__).resolve().parents[1]
        code_h = "import sys\nfrom atmos_studio.cli import build_parser\nbuild_parser().format_help()\nsys.exit('numpy' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code_h], check=False, cwd=root, timeout=60).returncode, 0)

        with tempfile.TemporaryDirectory(prefix="atmos_cli_b1_") as td:
            tdp = Path(td)
            bulk_p = tdp / "tio2.json"
            bulk_p.write_text(json.dumps(_rutile_tio2_bulk()), encoding="utf-8")
            slab_p = tdp / "slab.extxyz"
            oh_p = tdp / "slab_oh.extxyz"
            film_p = tdp / "film.extxyz"
            sand_p = tdp / "sand.extxyz"

            c1, t1, e1 = self._cli(
                "build", "slab", "--bulk", str(bulk_p), "--hkl", "1,1,0", "--layers", "3", "--nx", "2", "--ny", "2", "-o", str(slab_p), "--json"
            )
            self.assertEqual(c1, 0, e1)
            d1 = json.loads(t1)
            self.assertEqual(d1["action"], "slab")

            c2, t2, e2 = self._cli("build", "hydroxylate", str(slab_p), "--faces", "both", "-o", str(oh_p), "--json")
            self.assertEqual(c2, 0, e2)
            d2 = json.loads(t2)
            self.assertGreater(d2["n_h_added"], 0)

            from atmos_studio.convert import read_structure_frames

            oh_fr = read_structure_frames(oh_p)[0]
            lx, ly = float(oh_fr["cell"][0][0]), float(oh_fr["cell"][1][1])
            c3, t3, e3 = self._cli(
                "build",
                "pack",
                "--comp",
                "CH4:3",
                "--box",
                f"{lx:.4f},{ly:.4f},9.0",
                "--x-range",
                f"1.5:{lx - 1.5:.4f}",
                "--z-range",
                "1.5:7.5",
                "--no-packmol",
                "-o",
                str(film_p),
                "--json",
            )
            self.assertEqual(c3, 0, e3)
            self.assertEqual(json.loads(t3)["n_molecules_added"], 3)

            c4, t4, e4 = self._cli(
                "build",
                "sandwich",
                "--bottom",
                str(oh_p),
                "--film",
                str(film_p),
                "--clearance",
                "3.0",
                "--vacuum",
                "18.0",
                "--fix-outer-layers",
                "1",
                "-o",
                str(sand_p),
                "--json",
            )
            self.assertEqual(c4, 0, e4)
            d4 = json.loads(t4)
            self.assertEqual(d4["action"], "sandwich")
            self.assertAlmostEqual(d4["z_gap_bottom_a"], 3.0, places=3)
            self.assertTrue(math.isfinite(d4["min_cross_dist_a"]))
            self.assertTrue(sand_p.is_file())

            # JSON output works cleanly in atmos build, and pack rejects conflicting slab + --box
            json_out = tdp / "pt_slab.json"
            cj, tj, ej = self._cli("build", "slab", "--element", "Pt", "--layers", "2", "--nx", "2", "--ny", "2", "-o", str(json_out), "--json")
            self.assertEqual(cj, 0, ej)
            self.assertTrue(json_out.is_file())
            self.assertEqual(len(json.loads(json_out.read_text(encoding="utf-8"))["symbols"]), 8)

            c_bad, _t_bad, e_bad = self._cli("build", "pack", str(oh_p), "--comp", "H2O:1", "--box", "15", "-o", str(tdp / "bad.extxyz"))
            self.assertEqual(c_bad, 2)
            self.assertIn("--box", e_bad)


if __name__ == "__main__":
    unittest.main()
