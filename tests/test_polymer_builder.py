"""Unit & integration tests for the CG -> AA backmapping polymer builder, MCP op, and `atmos build polymer` CLI."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from atmos_studio.core.diagnostics import diagnose_structure
from atmos_studio.core.polymer_builder import (
    MAX_CHAINS,
    MONOMER_SPECS,
    PolymerComponent,
    _find_pairs_within,
    build_polymer_box,
    list_monomers,
    parse_chain_spec,
)
from atmos_studio.core.slab_builder import assemble_sandwich, cleave_custom_bulk_slab, hydroxylate_slab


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


class TestPolymerBuilderCore(unittest.TestCase):
    def test_monomer_catalog_and_chain_dsl_parser(self) -> None:
        mons = list_monomers()
        self.assertEqual(
            [m.key for m in mons],
            ["PE", "PP", "PIB", "PS", "PCHE", "PTFE", "PVDF", "PEO", "PAA"],
        )
        self.assertEqual(parse_chain_spec("PE20"), (("PE", 20),))
        self.assertEqual(parse_chain_spec("PS3-b-PIB20-b-PS3"), (("PS", 3), ("PIB", 20), ("PS", 3)))
        self.assertEqual(parse_chain_spec("pche2-pib4-pche2"), (("PCHE", 2), ("PIB", 4), ("PCHE", 2)))
        self.assertEqual(parse_chain_spec("PEG8-b-PVDF4"), (("PEO", 8), ("PVDF", 4)))
        self.assertEqual(parse_chain_spec([("PE", 5), {"monomer": "PIB", "count": 3}]), (("PE", 5), ("PIB", 3)))

        for bad in ("", "PE0", "UNKNOWN5", "PS-PIB", "PE\u0664", [], [("PE", True)], [("PE", -2)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_chain_spec(bad)

    def test_all_nine_monomers_exact_stoichiometry_and_zero_clash_diagnostics(self) -> None:
        expected = {
            "PE": ({"C": 12, "H": 26}, 0.70),       # 1 chain x 6 units: C12H26
            "PP": ({"C": 18, "H": 38}, 0.70),       # C18H38
            "PIB": ({"C": 24, "H": 50}, 0.70),      # C24H50
            "PS": ({"C": 32, "H": 34}, 0.75),       # 4 units: C32H34
            "PCHE": ({"C": 32, "H": 58}, 0.70),     # 4 units: C32H58
            "PTFE": ({"C": 12, "F": 26}, 1.35),     # 6 units, auto F-capped: C12F26
            "PVDF": ({"C": 12, "H": 14, "F": 12}, 1.15),  # 6 units, H-capped: C12H14F12
            "PEO": ({"C": 12, "H": 26, "O": 6}, 0.80),    # 6 units: C12H26O6
            "PAA": ({"C": 18, "H": 26, "O": 12}, 0.85),   # 6 units: C18H26O12
        }
        for mon, (exp_counts, rho) in expected.items():
            n_rep = 4 if mon in ("PS", "PCHE") else 6
            with self.subTest(monomer=mon):
                res = build_polymer_box([(f"{mon}{n_rep}", 2)], density_g_cm3=rho, seed=17)
                syms = res.structure["symbols"]
                for el, cnt_per_chain in exp_counts.items():
                    self.assertEqual(syms.count(el), 2 * cnt_per_chain, f"{mon}: {el} count mismatch")
                self.assertEqual(len(syms), 2 * sum(exp_counts.values()))
                self.assertGreaterEqual(res.d_min_a, 0.90)
                if res.min_hh_a is not None:
                    self.assertGreaterEqual(res.min_hh_a, 1.50)
                self.assertIsNone(res.warning)
                diag = diagnose_structure(res.structure)
                bad_codes = [i["code"] for i in diag.get("issues", []) if i["code"] in ("CLASH", "HH_CONTACT")]
                self.assertEqual(bad_codes, [], f"{mon} diagnostics issues: {diag.get('issues')}")

    def test_block_copolymers_blend_tacticity_and_end_caps(self) -> None:
        # Multi-species blend: SIBS triblock + PTFE with explicit H cap
        res = build_polymer_box(
            [
                PolymerComponent("PS2-b-PIB6-b-PS2", count=2, tacticity="syndiotactic"),
                PolymerComponent("PTFE4", count=2, end_cap="H"),
            ],
            density_g_cm3=0.72,
            seed=99,
        )
        self.assertEqual(res.n_chains, 4)
        mids = res.structure["scalars"]["mol_id"]
        mtypes = res.structure["scalars"]["mol_type"]
        self.assertEqual(set(mids), {1, 2, 3, 4})
        self.assertEqual(set(mtypes), {1, 2})
        # PTFE4 with end_cap='H' has 16 F per chain -> 32 F total, plus 4 cap H on PTFE
        self.assertEqual(res.structure["symbols"].count("F"), 32)
        self.assertGreaterEqual(res.d_min_a, 0.95)
        self.assertIsNone(res.warning)
        diag = diagnose_structure(res.structure)
        self.assertFalse([i for i in diag.get("issues", []) if i["code"] in ("CLASH", "HH_CONTACT")])

    def test_ribbon_confinement_and_sandwich_integration(self) -> None:
        # Build OH-TiO2(110) slab -> build confined PCHE-b-PIB nanoribbon matching slab xy -> assemble sandwich
        slab, _ = cleave_custom_bulk_slab(
            _rutile_tio2_bulk(), hkl=(1, 1, 0), layers=3, nx=4, ny=4, vacuum=12.0, termination_index=0
        )
        oh_slab, _ = hydroxylate_slab(slab, faces="both", coverage=1.0)
        lx, ly = float(oh_slab["cell"][0][0]), float(oh_slab["cell"][1][1])
        x_lo, x_hi = 3.0, lx - 3.0

        poly = build_polymer_box(
            [("PCHE2-b-PIB4-b-PCHE2", 2)],
            box_size=(lx, ly, 24.0),
            x_range=(x_lo, x_hi),
            z_range=(4.0, 20.0),
            seed=11,
        )
        pos = np.asarray(poly.structure["positions"], dtype=np.float64)
        self.assertGreaterEqual(float(pos[:, 0].min()), x_lo - 1e-6)
        self.assertLessEqual(float(pos[:, 0].max()), x_hi + 1e-6)
        self.assertGreaterEqual(float(pos[:, 2].min()), 4.0 - 1e-6)
        self.assertLessEqual(float(pos[:, 2].max()), 20.0 + 1e-6)
        self.assertGreaterEqual(poly.d_min_a, 0.95)

        sand, sres = assemble_sandwich(
            oh_slab,
            poly.structure,
            mirror_top=True,
            clearance=3.0,
            vacuum=20.0,
            fix_outer_slab_layers=1,
        )
        self.assertAlmostEqual(sres.z_gap_bottom_a, 3.0, places=3)
        self.assertAlmostEqual(sres.z_gap_top_a, 3.0, places=3)
        self.assertGreaterEqual(sres.min_cross_dist_a, 2.95)
        diag = diagnose_structure(sand)
        self.assertEqual(diag["geometry"].get("motif"), "confined_sandwich")
        self.assertFalse([i for i in diag.get("issues", []) if i["code"] in ("CLASH", "HH_CONTACT")])

    def test_compressed_confinement_hard_bounds_and_clash_clearance(self) -> None:
        # Tightly compressed ribbon window regression (both SciPy L-BFGS-B and pure-NumPy projected L-BFGS)
        for use_scipy in (True, False):
            with self.subTest(use_scipy=use_scipy):
                res = build_polymer_box(
                    [("PCHE2-b-PIB4-b-PCHE2", 2)],
                    box_size=(24.0, 24.0, 24.0),
                    x_range=(5.0, 11.0),
                    z_range=(6.0, 12.0),
                    seed=17,
                    use_scipy=use_scipy,
                )
                pos = np.asarray(res.structure["positions"], dtype=np.float64)
                self.assertGreaterEqual(float(pos[:, 0].min()), 5.0 - 1e-6)
                self.assertLessEqual(float(pos[:, 0].max()), 11.0 + 1e-6)
                self.assertGreaterEqual(float(pos[:, 2].min()), 6.0 - 1e-6)
                self.assertLessEqual(float(pos[:, 2].max()), 12.0 + 1e-6)
                self.assertGreaterEqual(res.d_min_a, 0.94)
                if res.min_hh_a is not None:
                    self.assertGreaterEqual(res.min_hh_a, 1.50)
                self.assertIsNone(res.warning)
                diag = diagnose_structure(res.structure)
                self.assertFalse([i for i in diag.get("issues", []) if i["code"] in ("CLASH", "HH_CONTACT")])

    def test_tacticity_chirality_determinism_density_and_pair_parity(self) -> None:
        # Stereochemistry signs on PP8: isotactic uniform vs syndiotactic alternating
        for tac in ("isotactic", "syndiotactic"):
            res = build_polymer_box([("PP8", 1)], density_g_cm3=0.70, tacticity=tac, seed=42)
            syms = res.structure["symbols"]
            pos = np.asarray(res.structure["positions"], dtype=np.float64)
            signs: list[int] = []
            for k in range(1, 15, 2):
                me_cs = [
                    j
                    for j in range(16, len(syms))
                    if syms[j] == "C" and 1.3 < float(np.linalg.norm(pos[j] - pos[k])) < 1.75
                ]
                self.assertEqual(len(me_cs), 1, f"{tac}: chiral site {k} methyl not found")
                vol = float(np.dot(np.cross(pos[k - 1] - pos[k], pos[k + 1] - pos[k]), pos[me_cs[0]] - pos[k]))
                signs.append(1 if vol > 0.0 else -1)
            if tac == "isotactic":
                self.assertEqual(len(set(signs)), 1, f"isotactic signs not uniform: {signs}")
            else:
                self.assertTrue(all(signs[i] == -signs[i - 1] for i in range(1, len(signs))), f"syndiotactic not alternating: {signs}")

        # Deterministic seed repeatability + distinct seeds
        r_a = build_polymer_box([("PE6", 2)], density_g_cm3=0.72, seed=123)
        r_b = build_polymer_box([("PE6", 2)], density_g_cm3=0.72, seed=123)
        r_c = build_polymer_box([("PE6", 2)], density_g_cm3=0.72, seed=124)
        self.assertEqual(r_a.structure["symbols"], r_b.structure["symbols"])
        self.assertTrue(np.array_equal(np.asarray(r_a.structure["positions"]), np.asarray(r_b.structure["positions"])))
        self.assertFalse(np.allclose(np.asarray(r_a.structure["positions"]), np.asarray(r_c.structure["positions"])))

        # Target density accuracy + cell-hash CG growth (> 64 beads)
        r_rho = build_polymer_box([("PE10", 8)], density_g_cm3=0.72, seed=42)
        self.assertAlmostEqual(r_rho.density_g_cm3, 0.72, delta=0.01)
        self.assertIsNone(r_rho.warning)

        # cKDTree vs pure-NumPy cell-list exact parity including periodic boundary edges
        rng = np.random.default_rng(7)
        L = np.array([15.0, 14.0, 13.0], dtype=np.float64)
        pts = rng.uniform(0.0, L, size=(120, 3))
        pts[0] = [0.0, 0.0, 0.0]
        pts[1] = [-1e-17, 14.0 - 1e-12, 13.0 - 1e-15]
        pts[2] = [15.0, 0.0, 0.0]
        p_kd = set(zip(*[a.tolist() for a in _find_pairs_within(pts, L, (True, True, True), 3.2, use_scipy=True)]))
        p_cl = set(zip(*[a.tolist() for a in _find_pairs_within(pts, L, (True, True, True), 3.2, use_scipy=False)]))
        self.assertEqual(p_kd, p_cl)
        self.assertGreater(len(p_kd), 0)

    def test_pure_numpy_fallback_without_scipy(self) -> None:
        res = build_polymer_box([("PIB4", 2), ("PEO4", 1)], density_g_cm3=0.65, seed=7, use_scipy=False)
        self.assertEqual(res.optimizer, "numpy_lbfgs")
        self.assertEqual(res.n_chains, 3)
        self.assertGreaterEqual(res.d_min_a, 0.90)
        if res.min_hh_a is not None:
            self.assertGreaterEqual(res.min_hh_a, 1.50)
        self.assertIsNone(res.warning)

    def test_validation_rejects_bad_arguments(self) -> None:
        with self.assertRaises(ValueError):
            build_polymer_box([])
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], box_size=15.0, density_g_cm3=0.7)
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], density_g_cm3=float("nan"))
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], density_g_cm3=5.0)
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], density_g_cm3=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], box_size=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], box_size="999")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], box_size=(12.0, True, 12.0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], tacticity="bogus")
        with self.assertRaises(ValueError):
            build_polymer_box([("PE4", 1)], end_cap="Cl")
        with self.assertRaises(ValueError):
            build_polymer_box([("PE1", MAX_CHAINS + 1)])
        with self.assertRaises(ValueError):
            build_polymer_box([("PE5000", 5)])  # exceeds MAX_POLYMER_ATOMS

    def test_lazy_import_keeps_polymer_builder_and_scipy_unloaded(self) -> None:
        code = (
            "import sys, atmos_studio.core as core\n"
            "assert 'atmos_studio.core.polymer_builder' not in sys.modules\n"
            "assert 'scipy' not in sys.modules\n"
            "assert core.build_polymer_box.__module__ == 'atmos_studio.core.polymer_builder'\n"
            "assert 'scipy' not in sys.modules\n"
            "print('POLY_LAZY_OK')\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("POLY_LAZY_OK", proc.stdout)


class TestPolymerMcpAndCli(unittest.TestCase):
    def _cli(self, *argv: str) -> tuple[int, str, str]:
        from atmos_studio.cli import main

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_mcp_atmos_edit_build_polymer_single_and_blend(self) -> None:
        from atmos_studio import mcp_server

        with tempfile.TemporaryDirectory(prefix="atmos_mcp_poly_") as td:
            tdp = Path(td)
            p1 = tdp / "peo.extxyz"
            res1 = json.loads(
                mcp_server._tool_atmos_edit(
                    {
                        "out": str(p1),
                        "ops": [{"kind": "build_polymer", "params": {"chain": "PEO5", "count": 2, "density_g_cm3": 0.75}}],
                    }
                )[0]["text"]
            )
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["ops_applied"], ["build_polymer"])
            self.assertEqual(res1["atom_count"], 2 * (5 * 7 + 2))
            self.assertTrue(p1.is_file())

            p2 = tdp / "blend.json"
            res2 = json.loads(
                mcp_server._tool_atmos_edit(
                    {
                        "out": str(p2),
                        "ops": [
                            {
                                "kind": "build_polymer",
                                "params": {
                                    "components": [["PS2-b-PIB4-b-PS2", 1], ["PE4", 2]],
                                    "box_size": [22.0, 22.0, 22.0],
                                    "x_range": [4.0, 18.0],
                                },
                            }
                        ],
                    }
                )[0]["text"]
            )
            self.assertTrue(res2["ok"])
            loaded = json.loads(p2.read_text(encoding="utf-8"))
            self.assertEqual(set(loaded["scalars"]["mol_id"]), {1, 2, 3})
            self.assertEqual(set(loaded["scalars"]["mol_type"]), {1, 2})

            # Reject targeting .atmos.json in genesis mode
            with self.assertRaises(ValueError):
                mcp_server._tool_atmos_edit(
                    {
                        "out": str(tdp / "bad.atmos.json"),
                        "ops": [{"kind": "build_polymer", "params": {"chain": "PE4", "count": 1}}],
                    }
                )

            # Reject targeting .atmos.json when editing an existing project
            from atmos_studio.core.project import build_project_dict, save_project

            proj_path = tdp / "existing.atmos.json"
            save_project(
                proj_path,
                build_project_dict(project_path=proj_path, source_path=p2, unit_structure=loaded),
            )
            with self.assertRaises(ValueError):
                mcp_server._tool_atmos_edit(
                    {
                        "path": str(proj_path),
                        "ops": [{"kind": "build_polymer", "params": {"chain": "PE4", "count": 1}}],
                    }
                )

            # Reject missing both components and chain, or passing both simultaneously
            with self.assertRaises(ValueError):
                mcp_server._tool_atmos_edit(
                    {"out": str(tdp / "missing.json"), "ops": [{"kind": "build_polymer", "params": {}}]}
                )
            with self.assertRaises(ValueError):
                mcp_server._tool_atmos_edit(
                    {
                        "out": str(tdp / "both.json"),
                        "ops": [
                            {
                                "kind": "build_polymer",
                                "params": {"components": [["PE4", 1]], "chain": "PE4", "count": 1},
                            }
                        ],
                    }
                )

    def test_cli_atmos_build_polymer_and_list_monomers(self) -> None:
        # --list-monomers works without -o or --chain
        c_ls, t_ls, e_ls = self._cli("build", "polymer", "--list-monomers", "--json")
        self.assertEqual(c_ls, 0, e_ls)
        mons = json.loads(t_ls)
        self.assertEqual(len(mons), len(MONOMER_SPECS))

        with tempfile.TemporaryDirectory(prefix="atmos_cli_poly_") as td:
            tdp = Path(td)
            out_xyz = tdp / "sibs.extxyz"
            c1, t1, e1 = self._cli(
                "build",
                "polymer",
                "--chain",
                "PS2-b-PIB4-b-PS2:2",
                "--density",
                "0.72",
                "--tacticity",
                "isotactic",
                "-o",
                str(out_xyz),
                "--json",
            )
            self.assertEqual(c1, 0, e1)
            d1 = json.loads(t1)
            self.assertEqual(d1["action"], "polymer")
            self.assertEqual(d1["n_chains"], 2)
            self.assertGreaterEqual(d1["d_min_a"], 0.90)
            self.assertTrue(out_xyz.is_file())

            out_json = tdp / "pvdf.json"
            c2, t2, e2 = self._cli(
                "build",
                "polymer",
                "--chain",
                "PVDF4:2",
                "--box",
                "16,16,16",
                "--x-range",
                "3:13",
                "-o",
                str(out_json),
                "--json",
            )
            self.assertEqual(c2, 0, e2)
            self.assertTrue(out_json.is_file())
            self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["symbols"].count("F"), 16)

            # Missing -o returns exit 2
            c_err, _t_err, e_err = self._cli("build", "polymer", "--chain", "PE4:1")
            self.assertEqual(c_err, 2)
            self.assertIn("--out", e_err)

            # Reject writing raw neutral structure to .atmos.json
            bad_proj = tdp / "bad.atmos.json"
            c_proj, _t_proj, e_proj = self._cli("build", "polymer", "--chain", "PE4:1", "-o", str(bad_proj))
            self.assertEqual(c_proj, 2)
            self.assertIn(".atmos.json", e_proj)
            self.assertFalse(bad_proj.exists())

            # Error paths: --box + --density together, missing --chain, bad --chain tokens, negative --x-range
            c_bd, _t, _e = self._cli(
                "build", "polymer", "--chain", "PE4:1", "--box", "15", "--density", "0.7", "-o", str(tdp / "bd.json")
            )
            self.assertEqual(c_bd, 2)
            c_nc, _t, _e = self._cli("build", "polymer", "-o", str(tdp / "nc.json"))
            self.assertEqual(c_nc, 2)
            for bad_chain in ("", "PE4:abc", "PE4:0"):
                with self.subTest(bad_chain=bad_chain):
                    c_bc, _t, _e = self._cli("build", "polymer", "--chain", bad_chain, "-o", str(tdp / "bc.json"))
                    self.assertEqual(c_bc, 2)
            c_neg, _t, e_neg = self._cli(
                "build",
                "polymer",
                "--chain",
                "PE4:1",
                "--box",
                "16",
                "--x-range",
                "-5:5",
                "-o",
                str(tdp / "neg.json"),
            )
            self.assertEqual(c_neg, 2)
            self.assertIn("x_range", e_neg)

    def test_cli_build_polymer_help_does_not_load_numpy(self) -> None:
        code = (
            "import contextlib, io, sys\n"
            "from atmos_studio.cli import main\n"
            "buf = io.StringIO()\n"
            "try:\n"
            "    with contextlib.redirect_stdout(buf):\n"
            "        main(['build', 'polymer', '--help'])\n"
            "except SystemExit as exc:\n"
            "    assert exc.code == 0, exc.code\n"
            "assert 'numpy' not in sys.modules, 'numpy imported by --help'\n"
            "assert 'scipy' not in sys.modules, 'scipy imported by --help'\n"
            "assert '--list-monomers' in buf.getvalue()\n"
            "print('HELP_NO_NUMPY_OK')\n"
        )
        proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("HELP_NO_NUMPY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
