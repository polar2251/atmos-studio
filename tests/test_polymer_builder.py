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
    _AAAssembly,
    _PHENYL_TEMPLATE,
    _count_ring_piercings,
    _find_pairs_within,
    _make_aa_energy_grad,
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
            self.assertIn("min_heavy_nb_a", d1)
            self.assertIn("max_bond_err_a", d1)
            self.assertEqual(d1["n_ring_piercings"], 0)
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

    def test_dense_pche_zero_ring_piercing_phenyl_planarity_and_qa_guards(self) -> None:
        # 1. Dense multi-chain PCHE-b-PIB nanoribbon (>180 atoms apart across chains): zero Hopf links, zero deg=5 C
        pche_res = build_polymer_box(
            [("PCHE3-b-PIB6-b-PCHE3", 6)],
            box_size=(34.0, 22.0, 34.0),
            x_range=(4.0, 30.0),
            z_range=(4.0, 30.0),
            seed=42,
        )
        self.assertEqual(pche_res.n_ring_piercings, 0)
        self.assertIsNotNone(pche_res.min_heavy_nb_a)
        assert pche_res.min_heavy_nb_a is not None
        self.assertGreaterEqual(pche_res.min_heavy_nb_a, 2.25)
        self.assertLessEqual(pche_res.max_bond_err_a, 0.08)
        self.assertIsNone(pche_res.warning)
        diag_pche = diagnose_structure(pche_res.structure)
        bad_pche = [
            i["code"]
            for i in diag_pche.get("issues", [])
            if i["code"] in ("CLASH", "HH_CONTACT", "OVERCOORDINATION")
        ]
        self.assertEqual(bad_pche, [], f"PCHE_PIB diagnostics issues: {diag_pche.get('issues')}")

        # 2. Phenyl ring planarity (first-order improper volume term keeps RMSD << 0.03 A)
        sibs_res = build_polymer_box([("PS4-b-PIB6-b-PS4", 3)], density_g_cm3=0.82, seed=42)
        self.assertEqual(sibs_res.n_ring_piercings, 0)
        self.assertIsNone(sibs_res.warning)
        pos = np.asarray(sibs_res.structure["positions"], dtype=np.float64)
        syms = sibs_res.structure["symbols"]
        L = np.array(sibs_res.cell_lengths, dtype=np.float64)
        pi, pj = _find_pairs_within(pos, L, (True, True, True), 1.48, use_scipy=True)
        adj_ar: dict[int, list[int]] = {i: [] for i in range(len(syms))}
        for a, b in zip(pi.tolist(), pj.tolist()):
            if syms[a] == "C" and syms[b] == "C":
                adj_ar[a].append(b)
                adj_ar[b].append(a)
        seen: set[int] = set()
        rmsds: list[float] = []
        for i in range(len(syms)):
            if i in seen or len(adj_ar[i]) != 2:
                continue
            comp: list[int] = []
            stack = [i]
            seen.add(i)
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj_ar[u]:
                    if v not in seen:
                        seen.add(v)
                        stack.append(v)
            if len(comp) == 6:
                rp = pos[comp] - pos[comp].mean(axis=0)
                _, svals, _ = np.linalg.svd(rp, full_matrices=False)
                rmsds.append(float(svals[-1] / np.sqrt(6.0)))
        self.assertEqual(len(rmsds), 24)  # 3 chains x 8 phenyl rings
        self.assertLess(max(rmsds), 0.02, f"Phenyl plane RMSD too high: {max(rmsds):.4f} A")

        # 3. Finite-difference gradient check for planar improper-volume + ring spring terms
        rng = np.random.default_rng(5)
        P0 = rng.normal(size=(6, 3))
        eg = _make_aa_energy_grad(
            6,
            np.zeros((0, 2), dtype=np.int64),
            np.zeros(0),
            np.zeros((0, 2), dtype=np.int64),
            np.zeros(0),
            np.array([[0, 3]], dtype=np.int64),
            np.array([2.79]),
            np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0),
            np.array([20.0, 20.0, 20.0]),
            (True, True, True),
            (None, None, None),
            np.zeros(6),
            kb=0.0,
            ka=0.0,
            k_ring=110.0,
            k_oop=120.0,
            k_rep=0.0,
        )
        x = P0.ravel()
        _, g0 = eg(x)
        g_fd = np.zeros_like(x)
        eps = 1e-6
        for idx in range(len(x)):
            xp = x.copy()
            xp[idx] += eps
            xm = x.copy()
            xm[idx] -= eps
            g_fd[idx] = (eg(xp)[0] - eg(xm)[0]) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(g0 - g_fd))), 1e-5)

        # 4. Direct unit check of _count_ring_piercings (pierced vs clean vs incident bond)
        ring_pts = np.array(
            [[1.4 * np.cos(k * np.pi / 3.0), 1.4 * np.sin(k * np.pi / 3.0), 0.0] for k in range(6)],
            dtype=np.float64,
        )
        ring_bonds = [(k, (k + 1) % 6, 1.4) for k in range(6)]
        # Bond threading through ring center -> pierced (1)
        pts_pierced = np.vstack([ring_pts, [[0.1, -0.1, -0.9], [0.1, -0.1, 0.9]]])
        self.assertEqual(
            _count_ring_piercings(
                pts_pierced, ring_bonds + [(6, 7, 1.8)], [(0, 1, 2, 3, 4, 5)], np.array([20.0, 20.0, 20.0]), (True, True, True)
            ),
            1,
        )
        # Bond outside ring -> clean (0)
        pts_clean = np.vstack([ring_pts, [[4.0, 0.0, -0.9], [4.0, 0.0, 0.9]]])
        self.assertEqual(
            _count_ring_piercings(
                pts_clean, ring_bonds + [(6, 7, 1.8)], [(0, 1, 2, 3, 4, 5)], np.array([20.0, 20.0, 20.0]), (True, True, True)
            ),
            0,
        )
        # Incident bond attached to vertex 0 -> exempt (0)
        pts_inc = np.vstack([ring_pts, [[2.5, 0.0, 0.0]]])
        self.assertEqual(
            _count_ring_piercings(
                pts_inc, ring_bonds + [(0, 6, 1.1)], [(0, 1, 2, 3, 4, 5)], np.array([20.0, 20.0, 20.0]), (True, True, True)
            ),
            0,
        )

        # 5. Stage-2 ring-grid cross-cell boundary stem piercing (d_cc = 3.83 A on L=19 A) & clearance clamp
        t_coords, t_syms, t_bonds, _ = _PHENYL_TEMPLATE
        asm_cell = _AAAssembly(np.array([19.0, 19.0, 19.0]), (True, True, True))
        # Existing phenyl in yz plane centered at x=3.79, y=10.0, z=10.0
        rot_yz = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        ex_pts = np.array([3.79, 10.0 - 1.395, 10.0]) + t_coords @ rot_yz.T
        ex_ids = [asm_cell.add_atom(s, pt, 1, 1) for s, pt in zip(t_syms, ex_pts)]
        for a_l, b_l, r0 in t_bonds:
            asm_cell.add_bond(ex_ids[a_l], ex_ids[b_l], r0)
        asm_cell._register_ring((ex_ids[0], ex_ids[1], ex_ids[2], ex_ids[3], ex_ids[4], ex_ids[5]), ex_pts[:6])
        # Parent at x=3.10 -> C_ipso at x=4.61 -> ring centered at x=6.00 (pierces existing x=3.79 ring)
        p_idx = asm_cell.add_atom("C", np.array([3.10, 10.0, 10.0]), 2, 1)
        cand_pts = np.array([4.61, 10.0, 10.0]) + t_coords
        # Also test wider cell-boundary stem at d_cc ~ 3.83 A (parent x=3.75 -> stem crosses x=3.79 plane)
        p_idx2 = asm_cell.add_atom("C", np.array([3.50, 10.0, 10.0]), 2, 1)
        cand_pts2 = np.array([6.22, 10.0, 10.0]) + t_coords  # center at x=7.615, d_cc=3.825 > 3.8
        is_p1, _ = asm_cell._check_ring_candidate(cand_pts, p_idx, t_bonds)
        is_p2, d_cc2 = asm_cell._check_ring_candidate(cand_pts2, p_idx2, t_bonds)
        self.assertTrue(is_p1)
        self.assertTrue(is_p2, f"Missed cross-cell stem piercing at d_cc={d_cc2:.3f} A")
        # Clearance must never exceed _cell_w (avoid scoring far-corner occupied cells above empty cells)
        self.assertLessEqual(asm_cell._local_clearance(np.array([[15.0, 15.0, 15.0]]), set()), asm_cell._cell_w + 1e-12)
        self.assertLessEqual(asm_cell._local_clearance(np.array([[8.2, 10.0, 10.0]]), set()), asm_cell._cell_w + 1e-12)

        # 6. PAA carboxyl planarity RMSD (< 0.03 A) & multi-chain PP tacticity chirality after reorder_by_mol_id
        paa_res = build_polymer_box([("PAA6", 2)], density_g_cm3=0.85, seed=19)
        self.assertIsNone(paa_res.warning)
        paa_pos = np.asarray(paa_res.structure["positions"], dtype=np.float64)
        paa_syms = paa_res.structure["symbols"]
        paa_L = np.array(paa_res.cell_lengths, dtype=np.float64)
        pi_p, pj_p = _find_pairs_within(paa_pos, paa_L, (True, True, True), 1.65, use_scipy=True)
        adj_p: dict[int, list[int]] = {i: [] for i in range(len(paa_syms))}
        for a, b in zip(pi_p.tolist(), pj_p.tolist()):
            adj_p[a].append(b)
            adj_p[b].append(a)
        cooh_rmsds: list[float] = []
        for idx, sym in enumerate(paa_syms):
            if sym == "C" and sum(1 for nb in adj_p[idx] if paa_syms[nb] == "O") == 2:
                o_nbs = [nb for nb in adj_p[idx] if paa_syms[nb] == "O"]
                c_nbs = [nb for nb in adj_p[idx] if paa_syms[nb] == "C"]
                if len(o_nbs) == 2 and len(c_nbs) == 1:
                    pts4 = paa_pos[[idx, o_nbs[0], o_nbs[1], c_nbs[0]]]
                    pts4 = pts4 - pts4.mean(axis=0)
                    _, sv4, _ = np.linalg.svd(pts4, full_matrices=False)
                    cooh_rmsds.append(float(sv4[-1] / 2.0))
        self.assertEqual(len(cooh_rmsds), 12)
        self.assertLess(max(cooh_rmsds), 0.03, f"PAA COOH RMSD too high: {max(cooh_rmsds):.4f} A")

        # Multi-chain isotactic PP preserves uniform chirality on every chain after reorder_by_mol_id
        pp_multi = build_polymer_box([("PP6", 3)], density_g_cm3=0.75, tacticity="isotactic", seed=23)
        pp_pos = np.asarray(pp_multi.structure["positions"], dtype=np.float64)
        pp_syms = pp_multi.structure["symbols"]
        pp_mids = pp_multi.structure["scalars"]["mol_id"]
        for mid in (1, 2, 3):
            m_idx = [i for i, m in enumerate(pp_mids) if m == mid]
            self.assertEqual(m_idx, list(range(m_idx[0], m_idx[-1] + 1)))  # contiguous per mol_id
            bb_start = m_idx[0]
            ch_signs: list[int] = []
            for k in range(1, 11, 2):
                gi = bb_start + k
                me_cs = [
                    j for j in m_idx[12:] if pp_syms[j] == "C" and 1.3 < float(np.linalg.norm(pp_pos[j] - pp_pos[gi])) < 1.75
                ]
                self.assertEqual(len(me_cs), 1)
                vol = float(
                    np.dot(np.cross(pp_pos[gi - 1] - pp_pos[gi], pp_pos[gi + 1] - pp_pos[gi]), pp_pos[me_cs[0]] - pp_pos[gi])
                )
                ch_signs.append(1 if vol > 0.0 else -1)
            self.assertEqual(len(set(ch_signs)), 1, f"Chain {mid} isotactic chirality broken: {ch_signs}")

        # 7. Over-compressed box triggers QA warning strings (min_heavy_nb / max_bond_err)
        tight_res = build_polymer_box(
            [("PCHE2-b-PIB4-b-PCHE2", 2)],
            box_size=(16.0, 16.0, 16.0),
            x_range=(5.0, 9.5),
            z_range=(5.0, 9.5),
            seed=17,
        )
        self.assertIsNotNone(tight_res.warning)
        assert tight_res.warning is not None
        self.assertTrue(
            any(tok in tight_res.warning for tok in ("heavy-atom", "bond deviation", "d_min", "H...H")),
            f"Unexpected warning text: {tight_res.warning}",
        )

    def test_diagnostics_overcoordination_and_extxyz_mol_id_consistency(self) -> None:
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        import ase.io
        from atmos_studio.convert import export_structure_file

        # Synthetic pentacoordinate carbon (deg=5, C...C = 1.60 A -> above CLASH cutoff but hypervalent)
        hyper_c = {
            "symbols": ["C", "C", "C", "C", "C", "C"],
            "positions": [
                [5.0, 5.0, 5.0],
                [6.55, 5.0, 5.0],
                [3.45, 5.0, 5.0],
                [5.0, 6.55, 5.0],
                [5.0, 3.45, 5.0],
                [5.0, 5.0, 6.60],
            ],
            "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        diag_hc = diagnose_structure(hyper_c)
        self.assertEqual(diag_hc["status"], "error")
        self.assertIn("OVERCOORDINATION", [i["code"] for i in diag_hc["issues"]])

        # Synthetic carbon-bonded bridging hydrogen (C-H-C at 1.10 A -> deg(H)=2 triggers OVERCOORDINATION)
        hyper_h = {
            "symbols": ["C", "H", "C"],
            "positions": [[4.0, 5.0, 5.0], [5.10, 5.0, 5.0], [6.20, 5.0, 5.0]],
            "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        diag_hh = diagnose_structure(hyper_h)
        self.assertEqual(diag_hh["status"], "error")
        self.assertIn("OVERCOORDINATION", [i["code"] for i in diag_hh["issues"]])

        # Non-carbon O-H-O Zundel proton (1.05 A) and metal-bonded C-H-Fe are EXEMPT from organic H OVERCOORDINATION
        zundel_o = {
            "symbols": ["O", "H", "O"],
            "positions": [[4.0, 5.0, 5.0], [5.05, 5.0, 5.0], [6.10, 5.0, 5.0]],
            "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        self.assertNotIn("OVERCOORDINATION", [i["code"] for i in diagnose_structure(zundel_o)["issues"]])

        metal_h = {
            "symbols": ["C", "H", "Fe"],
            "positions": [[4.0, 5.0, 5.0], [5.10, 5.0, 5.0], [6.70, 5.0, 5.0]],
            "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        self.assertNotIn("OVERCOORDINATION", [i["code"] for i in diagnose_structure(metal_h)["issues"]])

        # Metal carbide (6-coord C surrounded by Fe) must NOT trigger organic OVERCOORDINATION
        carbide = {
            "symbols": ["C", "Fe", "Fe", "Fe", "Fe", "Fe", "Fe"],
            "positions": [
                [5.0, 5.0, 5.0],
                [6.9, 5.0, 5.0],
                [3.1, 5.0, 5.0],
                [5.0, 6.9, 5.0],
                [5.0, 3.1, 5.0],
                [5.0, 5.0, 6.9],
                [5.0, 5.0, 3.1],
            ],
            "cell": [[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        diag_fe = diagnose_structure(carbide)
        self.assertNotIn("OVERCOORDINATION", [i["code"] for i in diag_fe["issues"]])

        # EXTXYZ export keeps consistent snake_case `mol_id` + `mol_type` (no `mol-id` hyphen mismatch)
        res = build_polymer_box([("PE4", 2), ("PIB2", 1)], density_g_cm3=0.70, seed=11)
        with tempfile.TemporaryDirectory(prefix="atmos_extxyz_molid_") as td:
            p_xyz = Path(td) / "blend.extxyz"
            export_structure_file(p_xyz, res.structure, scope="unit")
            atoms_xyz = ase.io.read(str(p_xyz), format="extxyz")
            assert not isinstance(atoms_xyz, list)
            self.assertIn("mol_id", atoms_xyz.arrays)
            self.assertNotIn("mol-id", atoms_xyz.arrays)
            self.assertIn("mol_type", atoms_xyz.arrays)
            self.assertEqual(atoms_xyz.arrays["mol_id"].tolist(), res.structure["scalars"]["mol_id"])
            self.assertEqual(atoms_xyz.arrays["mol_type"].tolist(), res.structure["scalars"]["mol_type"])

            # Legacy extxyz with `mol-id` + energy/forces must preserve energy & forces when re-exported to extxyz
            legacy_in = Path(td) / "legacy_molid.extxyz"
            a_leg = Atoms("H2", positions=[[2.0, 2.0, 2.0], [2.75, 2.0, 2.0]], cell=[10, 10, 10], pbc=True)
            a_leg.arrays["mol-id"] = np.array([1, 1], dtype=np.int64)
            a_leg.calc = SinglePointCalculator(a_leg, energy=-2.5, forces=[[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
            ase.io.write(str(legacy_in), a_leg, format="extxyz")
            legacy_out = Path(td) / "reexported.extxyz"
            exp_sum = export_structure_file(legacy_out, source_path=legacy_in, scope="source_frame", fmt="extxyz")
            self.assertTrue(exp_sum["has_forces"])
            atoms_re = ase.io.read(str(legacy_out), format="extxyz")
            assert not isinstance(atoms_re, list)
            self.assertIn("mol_id", atoms_re.arrays)
            self.assertNotIn("mol-id", atoms_re.arrays)
            self.assertAlmostEqual(float(atoms_re.get_potential_energy()), -2.5, places=6)
            np.testing.assert_allclose(atoms_re.get_forces(), [[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
