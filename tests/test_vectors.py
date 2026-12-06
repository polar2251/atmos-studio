"""Comprehensive unit & parity tests for PR-3 (3D atomic vector field arrows)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _process_until(app, predicate, timeout_s: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


class TestVectorPipelineAndMath(unittest.TestCase):
    def test_convert_generalized_vectors_repeat_crop_z_and_validation(self) -> None:
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator

        from atmos_studio.convert import (
            atoms_to_neutral_dict,
            read_structure_frames,
            slice_neutral_dict,
            transform_neutral_dict,
        )

        # Skew cell + 2 distinct atoms with forces, momenta, signed scalar magmoms, displacement, custom 3D & 1D arrays
        atoms = Atoms(
            symbols=["Fe", "O"],
            positions=[[0.5, 0.5, 1.0], [2.0, 1.0, 3.5]],
            cell=[[4.0, 0.5, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 6.0]],
            pbc=True,
        )
        atoms.calc = SinglePointCalculator(atoms, forces=[[0.1, -0.2, 0.3], [0.0, 0.0, -0.5]])
        atoms.get_forces()
        atoms.set_momenta([[0.2, 0.0, 0.0], [0.0, -0.4, 0.1]])
        atoms.set_initial_magnetic_moments([2.4, -1.8])
        atoms.arrays["displacement"] = np.array([[0.15, 0.0, -0.05], [0.0, 0.25, 0.0]])
        atoms.arrays["born_dipole"] = np.array([[0.0, 1.0, 0.0], [-0.5, 0.0, 0.5]])
        atoms.arrays["spin_z"] = np.array([1.2, -0.6])
        # Non-vector metadata that MUST NOT fail or pollute vectors
        atoms.arrays["tags"] = np.array([0, 1])
        atoms.info["stress"] = np.eye(3)

        neutral = atoms_to_neutral_dict(atoms, replicate=(2, 1, 2))
        self.assertIn("vectors", neutral)
        vecs = neutral["vectors"]
        for key in ("forces", "momenta", "magmoms", "displacement", "born_dipole", "spin_z"):
            self.assertIn(key, vecs)
            self.assertEqual(len(vecs[key]), 8)
        self.assertNotIn("tags", vecs)
        self.assertNotIn("stress", vecs)
        self.assertEqual(neutral["forces"], vecs["forces"])
        self.assertEqual(neutral["magmoms"], vecs["magmoms"])
        self.assertEqual(vecs["magmoms"][0], [0.0, 0.0, 2.4])
        self.assertEqual(vecs["magmoms"][1], [0.0, 0.0, -1.8])
        self.assertEqual(vecs["spin_z"][1], [0.0, 0.0, -0.6])
        # Repeated pattern check across (2, 1, 2)
        self.assertEqual(vecs["born_dipole"][0], vecs["born_dipole"][2])
        self.assertEqual(vecs["born_dipole"][1], vecs["born_dipole"][7])

        # Custom-only ASE input replicates properly even without forces/magmoms/colors/site_labels
        custom_only = Atoms("Cu2", positions=[[0, 0, 0], [1.5, 0, 0]], cell=[3, 3, 3], pbc=True)
        custom_only.arrays["bader_vec"] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        rep_custom = atoms_to_neutral_dict(custom_only, replicate=(1, 2, 1))
        self.assertEqual(len(rep_custom["vectors"]["bader_vec"]), 4)
        self.assertEqual(rep_custom["vectors"]["bader_vec"][2], [0.0, 0.0, 1.0])

        # Neutral dict replication does not mutate incoming payload and replicates all vectors
        snap_before = json.dumps(neutral, allow_nan=False)
        rep2 = transform_neutral_dict(neutral, replicate=(1, 2, 1))
        self.assertEqual(json.dumps(neutral, allow_nan=False), snap_before)
        self.assertEqual(len(rep2["vectors"]["born_dipole"]), 16)
        self.assertEqual(len(rep2["vectors"]["displacement"]), 16)

        # crop_z atom slicing slices symbols, positions, alphas, forces, magmoms, and all vectors consistently
        neutral_with_alphas = dict(neutral, alphas=[0.9] * 8)
        sliced = slice_neutral_dict(neutral_with_alphas, crop_z=(0.0, 2.5))
        self.assertEqual(len(sliced["symbols"]), len(sliced["positions"]))
        self.assertEqual(len(sliced["alphas"]), len(sliced["symbols"]))
        for k, rows in sliced["vectors"].items():
            self.assertEqual(len(rows), len(sliced["symbols"]), msg=f"Slice length mismatch for {k}")

        # N=3 global stress in atoms.info must survive without misclassifying as vectors
        tri = Atoms("Cu3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], cell=[5, 5, 5], pbc=True)
        tri.info["stress"] = np.eye(3)
        tri_neutral = atoms_to_neutral_dict(tri)
        self.assertNotIn("vectors", tri_neutral)

        # Non-finite rows become [None, None, None] cleanly & pass allow_nan=False JSON check
        nan_atoms = Atoms("Fe2", positions=[[0, 0, 0], [2, 0, 0]])
        nan_atoms.arrays["forces"] = np.array([[float("nan"), 0.0, 1.0], [0.0, 0.0, 2.0]])
        nan_neutral = atoms_to_neutral_dict(nan_atoms)
        self.assertEqual(nan_neutral["vectors"]["forces"][0], [None, None, None])
        self.assertEqual(nan_neutral["vectors"]["forces"][1], [0.0, 0.0, 2.0])
        json.dumps(nan_neutral, allow_nan=False)

        # Fail-fast ValueError on invalid vector array shapes / dtypes
        bad1 = Atoms("Fe1", positions=[[0, 0, 0]])
        bad1.arrays["forces"] = np.array([1.0, 2.0, 3.0])  # wrong 1D shape for forces when N==1 -> wait: ASE requires len==1, so set (1,2)
        bad_shape = Atoms("Fe2", positions=[[0, 0, 0], [1, 0, 0]])
        bad_shape.arrays["forces"] = np.zeros((2, 2))
        with self.assertRaises(ValueError):
            atoms_to_neutral_dict(bad_shape)

        bad_bool = Atoms("Fe2", positions=[[0, 0, 0], [1, 0, 0]])
        bad_bool.arrays["magmoms"] = np.array([True, False])
        with self.assertRaises(ValueError):
            atoms_to_neutral_dict(bad_bool)

        bad_info = Atoms("Fe1", positions=[[0, 0, 0]])
        bad_info.info["vectors"] = {"forces": [1.0, 2.0, 3.0]}  # explicit vectors (3,) when N==1
        with self.assertRaises(ValueError):
            atoms_to_neutral_dict(bad_info)

        with self.assertRaises(ValueError):
            transform_neutral_dict({"symbols": ["Fe", "O"], "positions": [[0, 0, 0], [1, 0, 0]], "vectors": {"forces": [[1, 0, 0]]}})

        # Multi-frame JSON trajectory read_structure_frames replicates all vectors
        with tempfile.TemporaryDirectory() as tmp:
            traj_p = Path(tmp) / "traj.json"
            f1 = atoms_to_neutral_dict(atoms)
            f2 = {"schema_version": 1, "symbols": ["Fe", "O"], "positions": [[0.5, 0.5, 1.2], [2.0, 1.0, 3.6]], "cell": f1["cell"], "pbc": f1["pbc"], "has_cell": True, "origin": [0, 0, 0]}
            traj_p.write_text(json.dumps([f1, f2]), encoding="utf-8")
            frames = read_structure_frames(traj_p, replicate=(2, 1, 1))
            self.assertEqual(len(frames), 2)
            self.assertEqual(len(frames[0]["vectors"]["momenta"]), 4)
            self.assertNotIn("vectors", frames[1])

    def test_arrow_math_golden_cases_anchors_colormaps_and_edge_cases(self) -> None:
        from atmos_studio.core.vectors import (
            DEFAULT_VECTOR_COLOR,
            compute_vector_arrows_spec,
            sample_colormap_hex,
        )

        # Golden length cases on [1, 4, 9], scale=2.0, max_len=5.0
        pos = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        vecs = np.array([[1.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0]])
        radii = np.array([0.5, 0.5, 0.5])

        expected = {
            "raw": [2.0, 5.0, 5.0],
            "none": [2.0, 5.0, 5.0],
            "unit": [2.0, 2.0, 2.0],
            "sqrt": [2.0, 4.0, 5.0],
            "log": [2.0 * math.log1p(1.0), 2.0 * math.log1p(4.0), min(5.0, 2.0 * math.log1p(9.0))],
            "median": [0.5, 2.0, 4.5],
            "max": [2.0 / 9.0, 8.0 / 9.0, 2.0],
            "percentile": [2.0 / 9.0, 8.0 / 9.0, 2.0],
        }
        for mode, exp_lens in expected.items():
            spec = compute_vector_arrows_spec(
                pos, vecs, radii,
                cfg={"mode": "forces", "normalization": mode, "scale": 2.0, "max_len": 5.0},
            )
            np.testing.assert_allclose(spec.total_lens, exp_lens, rtol=1e-6, atol=1e-6, err_msg=f"Mode={mode}")
            self.assertTrue(np.all(spec.head_lens > 0))
            self.assertTrue(np.all(spec.shaft_lens > 0))
            np.testing.assert_allclose(spec.shaft_lens + spec.head_lens, spec.total_lens, rtol=1e-12)

        # Percentile Q95 vs max + replication invariance
        n20_pos = np.zeros((20, 3))
        n20_vec = np.zeros((20, 3))
        n20_vec[:19, 2] = 1.0
        n20_vec[19, 2] = 100.0
        spec_q = compute_vector_arrows_spec(n20_pos, n20_vec, cfg={"normalization": "percentile", "scale": 1.0, "max_len": 200.0})
        spec_q_rep = compute_vector_arrows_spec(
            np.vstack([n20_pos, n20_pos]),
            np.vstack([n20_vec, n20_vec]),
            cfg={"normalization": "percentile", "scale": 1.0, "max_len": 200.0},
        )
        # Q95 on 20 items: ceil(0.95*20)-1 = 18 -> value 1.0; on 40 items: ceil(0.95*40)-1 = 37 -> value 1.0!
        self.assertAlmostEqual(float(spec_q.total_lens[0]), 1.0, places=6)
        self.assertAlmostEqual(float(spec_q_rep.total_lens[0]), float(spec_q.total_lens[0]), places=6)

        # Anchor placement: p=(1,2,3), d=-Z, r=0.5, L=2.0 -> tail start/tip Z = 2.48 / 0.48, center = 4.0 / 2.0
        p1 = np.array([[1.0, 2.0, 3.0]])
        v1 = np.array([[0.0, 0.0, -3.0]])
        r1 = np.array([0.5])
        spec_tail = compute_vector_arrows_spec(p1, v1, r1, cfg={"normalization": "unit", "scale": 2.0, "anchor": "tail"})
        np.testing.assert_allclose(spec_tail.starts[0], [1.0, 2.0, 2.48], atol=1e-12)
        np.testing.assert_allclose(spec_tail.tips[0], [1.0, 2.0, 0.48], atol=1e-12)

        spec_ctr = compute_vector_arrows_spec(p1, v1, r1, cfg={"normalization": "unit", "scale": 2.0, "anchor": "center"})
        np.testing.assert_allclose(spec_ctr.starts[0], [1.0, 2.0, 4.0], atol=1e-12)
        np.testing.assert_allclose(spec_ctr.tips[0], [1.0, 2.0, 2.0], atol=1e-12)

        # Tiny max_len < min_head still keeps shaft_len > 0 and head_len > 0
        spec_tiny = compute_vector_arrows_spec(p1, v1, r1, cfg={"normalization": "unit", "scale": 0.02, "max_len": 0.02, "head_fraction": 0.3})
        self.assertGreater(float(spec_tiny.shaft_lens[0]), 0.0)
        self.assertGreater(float(spec_tiny.head_lens[0]), 0.0)
        self.assertAlmostEqual(float(spec_tiny.shaft_lens[0] + spec_tiny.head_lens[0]), 0.02, places=8)

        # Filtering: NaN, Inf, zero, <= min_norm, alpha <= 0.005, and overflow-safe 1e200
        edge_pos = np.zeros((6, 3))
        edge_vec = np.array([
            [np.nan, 0.0, 1.0],
            [np.inf, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.05],
            [0.0, 0.0, 1.0],
            [1e200, 0.0, 0.0],
        ])
        edge_alpha = np.array([1.0, 1.0, 1.0, 1.0, 0.005, 1.0])
        spec_edge = compute_vector_arrows_spec(
            edge_pos, edge_vec, alphas=edge_alpha,
            cfg={"min_norm": 0.05, "normalization": "unit", "scale": 1.0},
        )
        self.assertEqual(list(spec_edge.atom_indices), [5])
        np.testing.assert_allclose(spec_edge.dirs[0], [1.0, 0.0, 0.0], atol=1e-12)

        # Academic colormaps & vmin==vmax edge case
        self.assertEqual(sample_colormap_hex("cividis", 0.0), "#00224E")
        self.assertEqual(sample_colormap_hex("cividis", 1.0), "#FEE838")
        self.assertEqual(sample_colormap_hex("teal_burgundy", 0.0), "#216869")
        self.assertEqual(sample_colormap_hex("teal_burgundy", 0.5), "#F0EFEB")
        self.assertEqual(sample_colormap_hex("teal_burgundy", 1.0), "#77364D")
        self.assertEqual(DEFAULT_VECTOR_COLOR, "#2B8C9E")

        # vmin == vmax == 4.0 on [1, 4, 9] -> below=0.0, equal=0.5, above=1.0
        spec_eq = compute_vector_arrows_spec(
            pos, vecs, radii,
            cfg={"colormap": "teal_burgundy", "vmin": 4.0, "vmax": 4.0},
        )
        self.assertEqual(spec_eq.hex_colors, ["#216869", "#F0EFEB", "#77364D"])

    def test_regression_iter4_bugs_3_5_6_7_and_reviewer_minor1(self) -> None:
        import warnings

        from ase import Atoms

        from atmos_studio.convert import atoms_to_neutral_dict, slice_neutral_dict, transform_neutral_dict
        from atmos_studio.core import (
            DEFAULT_MAGMOM_COLOR,
            compute_vector_arrows_spec,
            parse_ai_response,
            translate_cli_to_actions,
            validate_ai_actions_payload,
        )
        from atmos_studio.viewport3d import ViewportScene

        # Reviewer Minor 1: fenced bash fallback catches ValueError and returns (cleaned, [])
        cleaned_nan, acts_nan = parse_ai_response("```bash\natmos render x.cif --vectors forces --vector-scale nan\n```")
        self.assertEqual(acts_nan, [])
        self.assertIn("atmos render", cleaned_nan)
        _, acts_bad_col = parse_ai_response("atmos render x.cif --vectors forces --vector-color #GGGGGG")
        self.assertEqual(acts_bad_col, [])

        # Iter4 Bug 3: validate_ai_actions_payload rejects invalid hex vector_color & extreme scale up front
        with self.assertRaises(ValueError):
            validate_ai_actions_payload([{"action": "set_display", "vectors": "forces", "vector_color": "#GGGGGG"}])
        with self.assertRaises(ValueError):
            validate_ai_actions_payload([{"action": "set_display", "vectors": "forces", "vector_scale": 1e308}])

        # Iter4 Bug 5a: --crop-z non-finite values rejected in CLI translation and action validation
        for bad_crop in (
            "atmos gui --crop-z nan,0",
            "atmos render x.cif --crop-z inf",
            "atmos render x.cif --crop-z 1.0,-inf",
            "atmos render x.cif --crop-z 1.0,2.0,3.0",
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_crop}"):
                translate_cli_to_actions(bad_crop)
        with self.assertRaises(ValueError):
            validate_ai_actions_payload([{"action": "set_camera", "crop_z": "nan,0"}])

        # Iter4 Bug 6: explicit vector_sources bypasses substring exclusion; slice & repeat handle ndarray/lights/per-atom maps
        a_sd = Atoms("H2", positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], cell=[6.0, 6.0, 6.0], pbc=True)
        a_sd.info["site_dipoles"] = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
        a_sd.info["MACE_dipole"] = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        d_req = atoms_to_neutral_dict(a_sd, vector_sources=["site_dipoles"])
        self.assertIn("site_dipoles", d_req.get("vectors", {}))
        self.assertNotIn("MACE_dipole", d_req.get("vectors", {}))

        payload_slice = {
            "symbols": ["Fe", "O"],
            "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 5.0]],
            "cell": [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 8.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "vectors": {"forces": np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])},
            "light_sources": [{"index": 1, "intensity": 1.0}, {"index": 0, "intensity": 0.5}],
            "atom_colors": {"1": "#123456"},
            "atom_materials": {"0": "glossy", "1": "metallic"},
            "atom_styles": {"1": "vdw"},
        }
        sl_keep1 = slice_neutral_dict(payload_slice, mask=[False, True])
        self.assertEqual(sl_keep1["vectors"]["forces"], [[0.0, 2.0, 0.0]])
        self.assertEqual(sl_keep1["light_sources"], [{"index": 0, "intensity": 1.0}])
        self.assertEqual(sl_keep1["atom_colors"], {"0": "#123456"})
        sl_drop1 = slice_neutral_dict(payload_slice, mask=[True, False])
        self.assertEqual(sl_drop1["light_sources"], [{"index": 0, "intensity": 0.5}])

        rep_out = transform_neutral_dict(payload_slice, replicate=(2, 1, 1))
        self.assertEqual(rep_out["atom_colors"], {"1": "#123456", "3": "#123456"})
        self.assertEqual(rep_out["atom_materials"], {"0": "glossy", "1": "metallic", "2": "glossy", "3": "metallic"})
        self.assertEqual(rep_out["atom_styles"], {"1": "vdw", "3": "vdw"})

        # Iter4 Bug 7: legacy vector_mode="magmoms", head_fraction < 1e-3, and overflow-safe extreme math
        vp_leg = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Fe"],
                "positions": [[0.0, 0.0, 0.0]],
                "magmoms": [[0.0, 0.0, 2.0]],
                "vector_mode": "magmoms",
            },
            {},
        )
        self.assertEqual(vp_leg.vector_color, DEFAULT_MAGMOM_COLOR)
        vp_hf = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Fe"],
                "positions": [[0.0, 0.0, 0.0]],
                "forces": [[0.0, 0.0, 2.0]],
            },
            {"vectors": {"enabled": True, "mode": "forces", "head_fraction": 0.0005}},
        )
        self.assertAlmostEqual(vp_hf.vector_head_fraction, 0.0005, places=9)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            spec_ext = compute_vector_arrows_spec(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
                [[1e-8, 0.0, 0.0], [0.0, 1e-8, 0.0], [0.0, 0.0, 1e308]],
                radii=[0.5, 0.5, 0.5],
                cfg={"scale": 1e-308, "normalization": "median"},
            )
            spec_pos_ov = compute_vector_arrows_spec(
                [[1.7e308, 0.0, 0.0]],
                [[1.0, 0.0, 0.0]],
                radii=[1e308],
            )
        rt_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        self.assertEqual(rt_warns, [], f"Unexpected RuntimeWarnings: {[str(w.message) for w in rt_warns]}")
        self.assertTrue(np.all(np.isfinite(spec_ext.starts)))
        self.assertEqual(len(spec_pos_ov.starts), 0)


class TestVectorCliAndBlenderParity(unittest.TestCase):
    def test_cli_vector_flags_post_validation_and_inspect(self) -> None:
        from atmos_studio.cli import build_parser, cmd_inspect, cmd_render
        from atmos_studio.core.schema import SchemaValidationError

        parser = build_parser()
        args = parser.parse_args([
            "render", "in.extxyz", "--vectors", "custom", "--vector-source", "spin_z",
            "--vector-scale", "1.5", "--vector-color", "#2B8C9E", "--vector-colormap", "teal_burgundy",
            "--vector-anchor", "center", "--vector-normalization", "raw", "--vector-min-norm", "0.02",
            "--vector-max-len", "4.0", "--vector-shaft-radius", "0.06", "--vector-head-radius", "0.14",
            "--vector-head-fraction", "0.32", "--vector-vmin", "0.1", "--vector-vmax", "2.5",
        ])
        self.assertEqual(args.vectors, "custom")
        self.assertEqual(args.vector_source, "spin_z")
        self.assertEqual(args.vector_colormap, "teal_burgundy")
        self.assertEqual(args.vector_anchor, "center")
        self.assertEqual(args.vector_normalization, "raw")

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            xyz = td / "vec.extxyz"
            xyz.write_text(
                '2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3:spin_z:R:1\n'
                "Fe 2 2 2 0.0 0.0 1.0 2.0\n"
                "O  4 2 2 0.5 0.0 0.0 -1.0\n",
                encoding="utf-8",
            )
            # cmd_inspect reports vector_fields
            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_insp = cmd_inspect(parser.parse_args(["inspect", str(xyz), "--json"]))
            self.assertEqual(rc_insp, 0)
            insp_json = json.loads(buf.getvalue())
            self.assertIn("forces", insp_json.get("vector_fields", []))
            self.assertIn("spin_z", insp_json.get("vector_fields", []))

            # Fail fast on invalid CLI vector overrides BEFORE Blender launch
            with mock.patch("atmos_studio.cli.find_blender_executable", return_value=td / "blender.exe"):
                for bad_args in (
                    ["render", str(xyz), "--vector-scale", "0", "--out", str(td / "a.png")],
                    ["render", str(xyz), "--vector-min-norm", "-0.1", "--out", str(td / "b.png")],
                    ["render", str(xyz), "--vector-vmin", "5.0", "--vector-vmax", "1.0", "--out", str(td / "c.png")],
                    ["render", str(xyz), "--vector-color", "nothex", "--out", str(td / "d.png")],
                    ["render", str(xyz), "--vector-head-fraction", "1.2", "--out", str(td / "e.png")],
                ):
                    with self.assertRaises(SchemaValidationError, msg=f"Expected failure for {bad_args}"):
                        cmd_render(parser.parse_args(bad_args))

    def test_blender_cycles_geometry_material_and_preview_parity(self) -> None:
        from atmos_studio.cli import find_blender_executable
        from atmos_studio.core.vectors import compute_vector_arrows_spec
        from atmos_studio.viewport3d import ViewportScene

        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            self.skipTest("Blender executable not installed in environment")

        structure = {
            "schema_version": 1,
            "symbols": ["Fe", "O", "C"],
            "positions": [[2.0, 2.0, 2.0], [5.0, 2.0, 2.0], [2.0, 5.0, 2.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
            "vectors": {
                "forces": [[0.0, 0.0, 1.0], [0.0, 0.0, -2.0], [3.0, 0.0, 0.0]],
                "magmoms": [[0.0, 0.0, 2.4], [0.0, 0.0, -0.8], [0.0, 0.0, 0.0]],
            },
            "forces": [[0.0, 0.0, 1.0], [0.0, 0.0, -2.0], [3.0, 0.0, 0.0]],
            "magmoms": [[0.0, 0.0, 2.4], [0.0, 0.0, -0.8], [0.0, 0.0, 0.0]],
        }
        style = {
            "schema_version": "1.0",
            "render": {"samples": 4},
            "vectors": {
                "enabled": True,
                "mode": "forces",
                "scale": 1.3,
                "normalization": "raw",
                "anchor": "tail",
                "colormap": "teal_burgundy",
                "shaft_radius": 0.07,
                "head_radius": 0.16,
                "head_fraction": 0.30,
            },
        }
        vp = ViewportScene.from_neutral_dict(structure, style)
        expected_spec = compute_vector_arrows_spec(
            vp.positions, vp.vectors, vp.radii, cfg=vp.vector_cfg(), alphas=vp.atom_alphas, bond_radius=vp.bond_radius
        )

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            st_p = td / "struct.json"
            sy_p = td / "style.json"
            vw_p = td / "view.json"
            out_png = td / "cycles_vectors.png"
            parity_json = td / "parity.json"
            st_p.write_text(json.dumps(structure), encoding="utf-8")
            sy_p.write_text(json.dumps(style), encoding="utf-8")
            vw_p.write_text(json.dumps({"schema_version": "1.0", "preset": "iso", "fit_to_scene": True, "resolution": [320, 320]}), encoding="utf-8")

            probe_py = td / "blender_parity_probe.py"
            probe_py.write_text(
                f"""
import json, sys
from pathlib import Path
from mathutils import Vector
sys.path.insert(0, {str(REPO_ROOT)!r})
import bpy
from atmos_studio import scene_builder

struct = json.loads(Path({str(st_p)!r}).read_text(encoding="utf-8"))
style = json.loads(Path({str(sy_p)!r}).read_text(encoding="utf-8"))
view = json.loads(Path({str(vw_p)!r}).read_text(encoding="utf-8"))
scene_builder.build_scene(struct, style, view, resolution=(320, 320), reset_factory=True)

shaft_objs = sorted([o for o in bpy.data.objects if o.name.startswith("vec_arrow_shaft_")], key=lambda o: o.name)
head_objs = sorted([o for o in bpy.data.objects if o.name.startswith("vec_arrow_head_")], key=lambda o: o.name)
bpy.context.view_layer.update()

out = {{
    "n_shafts": len(shaft_objs),
    "n_heads": len(head_objs),
    "shaft_proto_names": sorted({{o.data.name for o in shaft_objs}}),
    "head_proto_names": sorted({{o.data.name for o in head_objs}}),
    "shaft_mats": [o.material_slots[0].material.name for o in shaft_objs],
    "head_mats": [o.material_slots[0].material.name for o in head_objs],
    "starts": [list(o.matrix_world @ Vector((0.0, 0.0, -0.5))) for o in shaft_objs],
    "bases": [list(o.matrix_world @ Vector((0.0, 0.0, 0.5))) for o in shaft_objs],
    "head_bases": [list(o.matrix_world @ Vector((0.0, 0.0, -0.5))) for o in head_objs],
    "tips": [list(o.matrix_world @ Vector((0.0, 0.0, 0.5))) for o in head_objs],
}}
bpy.context.scene.render.filepath = {str(out_png)!r}
bpy.ops.render.render(write_still=True)

# Iter4 Bug 7 Cycles parity: legacy vector_mode="magmoms" -> mat_vec_arrow_356996, head_fraction=0.0005 matches ViewportScene
leg_struct = {{
    "symbols": ["Fe"],
    "positions": [[2.0, 2.0, 2.0]],
    "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
    "pbc": [True, True, True],
    "has_cell": True,
    "magmoms": [[0.0, 0.0, 2.4]],
    "vector_mode": "magmoms",
}}
scene_builder.build_scene(leg_struct, {{"schema_version": "1.0", "render": {{"samples": 1}}}}, view, resolution=(64, 64), reset_factory=True)
leg_objs = [o for o in bpy.data.objects if o.name.startswith("vec_arrow_shaft_")]
out["leg_mag_mat"] = leg_objs[0].material_slots[0].material.name if leg_objs else ""

hf_struct = {{
    "symbols": ["Fe"],
    "positions": [[2.0, 2.0, 2.0]],
    "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
    "pbc": [True, True, True],
    "has_cell": True,
    "forces": [[0.0, 0.0, 2.0]],
}}
hf_style = {{"schema_version": "1.0", "render": {{"samples": 1}}, "vectors": {{"enabled": True, "mode": "forces", "head_fraction": 0.0005}}}}
scene_builder.build_scene(hf_struct, hf_style, view, resolution=(64, 64), reset_factory=True)
hf_heads = [o for o in bpy.data.objects if o.name.startswith("vec_arrow_head_")]
out["hf_head_len"] = float(hf_heads[0].scale.z) if hf_heads else -1.0

Path({str(parity_json)!r}).write_text(json.dumps(out), encoding="utf-8")
""",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(probe_py)],
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertTrue(out_png.is_file() and out_png.stat().st_size > 1000)
            parity = json.loads(parity_json.read_text(encoding="utf-8"))
            self.assertEqual(parity["n_shafts"], 3)
            self.assertEqual(parity["n_heads"], 3)
            self.assertEqual(len(parity["shaft_proto_names"]), 1)
            self.assertEqual(len(parity["head_proto_names"]), 1)
            self.assertEqual(parity["shaft_mats"], parity["head_mats"])
            self.assertEqual(len(set(parity["shaft_mats"])), 3)
            np.testing.assert_allclose(parity["starts"], expected_spec.starts, atol=1e-4)
            np.testing.assert_allclose(parity["bases"], expected_spec.bases, atol=1e-4)
            np.testing.assert_allclose(parity["head_bases"], expected_spec.bases, atol=1e-4)
            np.testing.assert_allclose(parity["tips"], expected_spec.tips, atol=1e-4)
            self.assertEqual(parity["leg_mag_mat"], "mat_vec_arrow_356996")
            vp_hf = ViewportScene.from_neutral_dict(
                {"symbols": ["Fe"], "positions": [[2.0, 2.0, 2.0]], "forces": [[0.0, 0.0, 2.0]]},
                {"vectors": {"enabled": True, "mode": "forces", "head_fraction": 0.0005}},
            )
            vp_hf_spec = compute_vector_arrows_spec(
                vp_hf.positions, vp_hf.vectors, vp_hf.radii, cfg=vp_hf.vector_cfg(), bond_radius=vp_hf.bond_radius
            )
            self.assertAlmostEqual(parity["hf_head_len"], float(vp_hf_spec.head_lens[0]), places=6)

    def test_blender_preview_server_vectors_modes(self) -> None:
        from atmos_studio.cli import find_blender_executable

        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            self.skipTest("Blender executable not installed in environment")

        scene_script = REPO_ROOT / "atmos_studio" / "scene_builder.py"
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            st_p = td / "struct.json"
            vw_p = td / "view.json"
            st_p.write_text(
                json.dumps({
                    "schema_version": 1,
                    "symbols": ["Fe", "O", "C"],
                    "positions": [[2.0, 2.0, 2.0], [5.0, 2.0, 2.0], [2.0, 5.0, 2.0]],
                    "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                    "pbc": [True, True, True],
                    "has_cell": True,
                    "origin": [0.0, 0.0, 0.0],
                    "vectors": {
                        "forces": [[0.0, 0.0, 1.2], [0.5, 0.0, -0.8], [0.0, 1.0, 0.0]],
                        "magmoms_1d": [[0.0, 0.0, 2.5], [0.0, 0.0, -1.8], [0.0, 0.0, 0.0]],
                        "magmoms_3d": [[1.0, 0.0, 2.0], [0.0, -1.5, 0.0], [0.0, 0.0, 0.0]],
                    },
                    "forces": [[0.0, 0.0, 1.2], [0.5, 0.0, -0.8], [0.0, 1.0, 0.0]],
                    "magmoms": [[0.0, 0.0, 2.5], [0.0, 0.0, -1.8], [0.0, 0.0, 0.0]],
                }),
                encoding="utf-8",
            )
            vw_p.write_text(
                json.dumps({"schema_version": "1.0", "preset": "iso", "fit_to_scene": True, "resolution": [240, 240]}),
                encoding="utf-8",
            )
            cases = [
                ("forces", {"enabled": True, "mode": "forces", "anchor": "tail", "colormap": "teal_burgundy", "scale": 1.2}),
                ("mag1d", {"enabled": True, "mode": "custom", "source": "magmoms_1d", "anchor": "center", "colormap": "viridis", "scale": 1.4}),
                ("mag3d", {"enabled": True, "mode": "custom", "source": "magmoms_3d", "anchor": "tail", "colormap": "none", "color": "#2B8C9E", "scale": 1.1}),
            ]
            cmds: list[str] = []
            outs: list[Path] = []
            for seq_i, (tag, v_cfg) in enumerate(cases, start=1):
                sy_p = td / f"style_{tag}.json"
                out_p = td / f"prev_{tag}.png"
                sy_p.write_text(json.dumps({"schema_version": "1.0", "render": {"samples": 2}, "vectors": v_cfg}), encoding="utf-8")
                outs.append(out_p)
                cmds.append(json.dumps({
                    "action": "render",
                    "seq": seq_i,
                    "mode": "preview",
                    "draft_fast": True,
                    "structure": str(st_p),
                    "style": str(sy_p),
                    "view": str(vw_p),
                    "resolution": [240, 240],
                    "samples": 2,
                    "scene_key": f"sk_{tag}",
                    "geom_key": f"gk_{tag}",
                    "out": str(out_p),
                }))
            cmds.append(json.dumps({"action": "quit"}))
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT)
            proc = subprocess.run(
                [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(scene_script), "--", "--preview-server"],
                input="\n".join(cmds) + "\n",
                env=env,
                capture_output=True,
                text=True,
                timeout=240,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("PREVIEW_READY", proc.stdout)
            self.assertEqual(proc.stdout.count("PREVIEW_DONE "), 3, msg=proc.stdout)
            for out_p in outs:
                self.assertTrue(out_p.is_file() and out_p.stat().st_size > 2000, msg=f"Missing/empty PNG {out_p}")
            from PIL import Image

            imgs = [np.asarray(Image.open(p).convert("RGBA")) for p in outs]
            self.assertFalse(np.array_equal(imgs[0], imgs[1]), "forces vs mag1d renders must differ")
            self.assertFalse(np.array_equal(imgs[1], imgs[2]), "mag1d vs mag3d renders must differ")
            self.assertFalse(np.array_equal(imgs[0], imgs[2]), "forces vs mag3d renders must differ")


class TestVectorQtGuiIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_sec_vectors_ui_roundtrip_custom_source_and_ai_copilot(self) -> None:
        from atmos_studio.core.ai_copilot import translate_cli_to_actions
        from atmos_studio.core.schema import validate_style_dict
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        acts = translate_cli_to_actions(
            "atmos render --vectors custom --vector-source spin_z --vector-scale 1.6 "
            "--vector-colormap cividis --vector-anchor center --vector-normalization raw "
            "--vector-min-norm 0.05 --vector-max-len 4.2 --vector-shaft-radius 0.08 "
            "--vector-head-radius 0.19 --vector-head-fraction 0.32 --vector-vmin 0.1 --vector-vmax 3.0"
        )
        self.assertTrue(any(
            a.get("action") == "set_display"
            and a.get("vector_source") == "spin_z"
            and a.get("vector_colormap") == "cividis"
            and a.get("vector_anchor") == "center"
            for a in acts
        ))

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            xyz = td / "custom_vec.extxyz"
            xyz.write_text(
                '3\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3:spin_z:R:1\n'
                "Fe 2 2 2 0.0 0.0 0.8 2.4\n"
                "O  4 2 2 0.2 0.0 0.0 -0.4\n"
                "C  2 4 2 0.0 0.5 0.0 0.0\n",
                encoding="utf-8",
            )
            win = AtomicStudioQtWindow(
                initial_input=str(xyz),
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                ok = _process_until(
                    self.app,
                    lambda: win._structure_cache is not None and win._vp_scene is not None,
                    timeout_s=15.0,
                )
                self.assertTrue(ok, "Structure inspect did not finish in time")
                self.assertIsNotNone(win._structure_cache)
                self.assertIsNotNone(win._vp_scene)
                # Custom vector source populated dynamically
                items = [win.combo_vectors.itemText(i) for i in range(win.combo_vectors.count())]
                self.assertIn("spin_z", items)
                self.assertIn("momenta", items)

                # Apply AI actions & verify full style round-trip + schema validity
                win.apply_ai_actions(acts)
                self.app.processEvents()
                resolved = win._resolve_style_dict()
                validated = validate_style_dict(resolved)
                vec_blk = validated["vectors"]
                self.assertTrue(vec_blk["enabled"])
                self.assertEqual(vec_blk["mode"], "custom")
                self.assertEqual(vec_blk["source"], "spin_z")
                self.assertAlmostEqual(vec_blk["scale"], 1.6, places=2)
                self.assertEqual(vec_blk["colormap"], "cividis")
                self.assertEqual(vec_blk["anchor"], "center")
                self.assertEqual(vec_blk["normalization"], "raw")
                self.assertAlmostEqual(vec_blk["min_norm"], 0.05, places=2)
                self.assertAlmostEqual(vec_blk["max_len"], 4.2, places=2)
                self.assertAlmostEqual(vec_blk["shaft_radius"], 0.08, places=2)
                self.assertAlmostEqual(vec_blk["head_radius"], 0.19, places=2)
                self.assertAlmostEqual(vec_blk["head_fraction"], 0.32, places=2)
                self.assertAlmostEqual(vec_blk["vmin"], 0.1, places=2)
                self.assertAlmostEqual(vec_blk["vmax"], 3.0, places=2)
                self.assertIsNotNone(win._vp_scene.vectors)

                # Hot-path check on shaft_radius / head_radius / head_fraction sliders (0 _rebuild_viewport calls)
                with mock.patch.object(win, "_rebuild_viewport", wraps=win._rebuild_viewport) as spy_rb:
                    win.slider_vector_shaft_radius.setValue(12)
                    win.slider_vector_head_radius.setValue(24)
                    win.slider_vector_head_fraction.setValue(35)
                    self.assertEqual(spy_rb.call_count, 0)
                    self.assertAlmostEqual(float(win._vp_scene.vector_shaft_radius), 0.12, places=2)
                    self.assertAlmostEqual(float(win._vp_scene.vector_head_radius), 0.24, places=2)
                    self.assertAlmostEqual(float(win._vp_scene.vector_head_fraction), 0.35, places=2)
            finally:
                win.close()
                self.app.processEvents()

    def test_gl_instanced_vector_shaft_cone_shader_and_trajectory_present_missing_present(self) -> None:
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport
        from atmos_studio.viewport3d import ViewportScene

        # 1. Native GL shader + opaque shaft/cone VBO & subdata reuse (runs on Windows OpenGL)
        vp = AtomicGLViewport()
        vp.resize(256, 256)
        try:
            scene = ViewportScene.from_neutral_dict(
                {
                    "symbols": ["Fe", "O", "C"],
                    "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
                    "has_cell": False,
                    "vectors": {"forces": [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]},
                },
                style={"vectors": {"enabled": True, "mode": "forces", "colormap": "teal_burgundy"}},
            )
            scene.fit_camera(aspect=1.0)
            vp.set_scene(scene, res_w=256, res_h=256)
            vp.show()
            self.app.processEvents()
            if vp.gl_active:
                self.assertGreater(vp._prog_vec_mesh, 0)
                self.assertGreater(vp._n_unit_cyl_verts, 0)
                self.assertGreater(vp._n_unit_cone_verts, 0)
                self.assertEqual(vp._n_vec_shafts, 3)
                self.assertEqual(vp._n_vec_cones, 3)
                cap_s0 = vp._vbo_vec_shaft_cap
                cap_c0 = vp._vbo_vec_cone_cap
                # Shrink active count -> capacity retained via glBufferSubData
                scene.vectors = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
                vp.mark_dirty(bonds=True, poly=True)
                vp.repaint()
                self.app.processEvents()
                self.assertEqual(vp._n_vec_shafts, 1)
                self.assertEqual(vp._n_vec_cones, 1)
                self.assertEqual(vp._vbo_vec_shaft_cap, cap_s0)
                self.assertEqual(vp._vbo_vec_cone_cap, cap_c0)
                # Render PERSP end-on check without crash
                scene.camera_type = "PERSP"
                vp.repaint()
                img = vp.grabFramebuffer()
                self.assertFalse(img.isNull())
        finally:
            vp.close()
            vp.deleteLater()
            self.app.processEvents()

        # 2. Trajectory present -> missing -> present clears & restores vectors cleanly
        with tempfile.TemporaryDirectory() as tmp:
            traj_p = Path(tmp) / "traj_vec.json"
            frames = [
                {
                    "schema_version": 1,
                    "symbols": ["Fe", "O"],
                    "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                    "has_cell": False,
                    "vectors": {"custom_f": [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]},
                },
                {
                    "schema_version": 1,
                    "symbols": ["Fe", "O"],
                    "positions": [[0.0, 0.0, 0.2], [2.0, 0.0, 0.2]],
                    "has_cell": False,
                },
                {
                    "schema_version": 1,
                    "symbols": ["Fe", "O"],
                    "positions": [[0.0, 0.0, 0.4], [2.0, 0.0, 0.4]],
                    "has_cell": False,
                    "vectors": {"custom_f": [[0.5, 0.0, 0.0], [-0.5, 0.0, 0.0]]},
                },
            ]
            traj_p.write_text(json.dumps(frames), encoding="utf-8")
            win = AtomicStudioQtWindow(initial_input=str(traj_p), prompt_missing_blender=False, enable_welcome_cycles=False)
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                ok = _process_until(
                    self.app,
                    lambda: len(win._trajectory_frames) == 3 and win._vp_scene is not None,
                    timeout_s=15.0,
                )
                self.assertTrue(ok, "Trajectory inspect did not finish in time")
                self.assertEqual(len(win._trajectory_frames), 3)
                win.combo_vectors.setCurrentText("custom_f")
                self.app.processEvents()
                self.assertIsNotNone(win._vp_scene.vectors)

                win.slider_frame.setValue(1)
                self.app.processEvents()
                self.assertIsNone(win._vp_scene.vectors)

                win.slider_frame.setValue(2)
                self.app.processEvents()
                self.assertIsNotNone(win._vp_scene.vectors)
                np.testing.assert_allclose(win._vp_scene.vectors[0], [0.5, 0.0, 0.0])
            finally:
                win.close()
                self.app.processEvents()

    def test_regression_reviewer_finding1_and_challenger_bugs_1_2_3_6_9_ui_and_traj(self) -> None:
        from atmos_studio.core.vectors import DEFAULT_VECTOR_COLOR
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.viewport3d import ViewportScene

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            xyz = td / "ui_reg.extxyz"
            xyz.write_text(
                '2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3:spin_z:R:1\n'
                "Fe 2 2 2 0.0 0.0 1.0 3.0\n"
                "O  4 2 2 0.0 0.5 0.0 -1.5\n",
                encoding="utf-8",
            )
            style_p = td / "ui_reg.style.json"
            style_p.write_text(
                json.dumps({
                    "schema_version": "1.0",
                    "vectors": {
                        "enabled": True,
                        "mode": "custom",
                        "source": "spin_z",
                        "color": "#1E7A56",
                    },
                }),
                encoding="utf-8",
            )
            win = AtomicStudioQtWindow(
                initial_input=str(xyz),
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            captured_preview_styles: list[dict[str, object]] = []

            def _capture_preview(payload: dict[str, object]) -> None:
                sp = Path(str(payload.get("style", "")))
                if sp.is_file():
                    captured_preview_styles.append(json.loads(sp.read_text(encoding="utf-8")))

            win._preview_worker.request = _capture_preview  # type: ignore[method-assign]
            win.entry_blender.setText(sys.executable)  # existing file so _request_blender_preview runs
            try:
                ok = _process_until(
                    self.app,
                    lambda: win._structure_cache is not None and win._vp_scene is not None,
                    timeout_s=15.0,
                )
                self.assertTrue(ok, "Structure inspect did not finish in time")
                self.assertTrue(win._loaded_style_had_vectors)
                self.assertEqual(win.combo_vectors.currentText(), "spin_z")
                self.assertEqual(win._vector_custom_color, "#1E7A56")
                self.assertIsNotNone(win._vp_scene.vectors)
                np.testing.assert_allclose(win._vp_scene.vectors[0], [0.0, 0.0, 3.0])

                # Challenger Bug 2: switching custom -> forces clears inherited source='spin_z'
                win.combo_vectors.setCurrentText("forces")
                self.app.processEvents()
                resolved_f = win._resolve_style_dict()
                self.assertEqual(resolved_f["vectors"]["mode"], "forces")
                self.assertNotIn("source", resolved_f["vectors"])
                self.assertEqual(win._vp_scene.vector_source, "")
                np.testing.assert_allclose(win._vp_scene.vectors[0], [0.0, 0.0, 1.0])

                # Reviewer Finding 1 (color reset): resetting vector color clears 'color' in resolved & preview style JSON
                captured_preview_styles.clear()
                win._on_reset_vector_color()
                self.app.processEvents()
                self.assertEqual(win._vector_custom_color, "")
                self.assertEqual(win._vp_scene.vector_color, DEFAULT_VECTOR_COLOR)
                resolved_rst = win._resolve_style_dict()
                self.assertNotIn("color", resolved_rst["vectors"])
                self.assertTrue(captured_preview_styles, "Preview must write override style JSON on color reset")
                self.assertNotIn("color", captured_preview_styles[-1]["vectors"])

                # Challenger Bug 3: VdW (bond_i empty) + tail vectors marks vector buffers dirty on scale slider change
                win.combo_atom_style.setCurrentText("Van der Waals")
                self.app.processEvents()
                self.assertEqual(len(win._vp_scene.bond_i), 0)
                win.viewport._dirty_atoms = False
                win.viewport._dirty_bonds = False
                win.viewport._dirty_poly = False
                win.viewport._geom_dirty = False
                win.slider_scale.setValue(150)
                self.app.processEvents()
                self.assertTrue(win.viewport._dirty_atoms)
                self.assertTrue(win.viewport._dirty_bonds or win.viewport._dirty_poly)

                # Minor vmax < vmin reflection onto edit_vector_vmax
                win.edit_vector_vmin.setText("5.0")
                win.edit_vector_vmax.setText("2.0")
                win.edit_vector_vmax.editingFinished.emit()
                self.app.processEvents()
                self.assertEqual(win.edit_vector_vmax.text(), "5.0")
                self.assertEqual(win._resolve_style_dict()["vectors"]["vmax"], 5.0)
                win.edit_vector_vmin.setText("")
                win.edit_vector_vmax.setText("")
                win.edit_vector_vmax.editingFinished.emit()
                self.app.processEvents()

                # Reviewer Finding 1 + Challenger Bug 1: setting combo_vectors='none' overrides base style
                captured_preview_styles.clear()
                win.combo_vectors.setCurrentText("none")
                self.app.processEvents()
                resolved_none = win._resolve_style_dict()
                self.assertIs(resolved_none["vectors"]["enabled"], False)
                self.assertEqual(resolved_none["vectors"]["mode"], "none")
                self.assertNotIn("source", resolved_none["vectors"])
                self.assertIsNone(win._vp_scene.vectors)
                self.assertFalse(win._vp_scene.vector_enabled)
                self.assertTrue(captured_preview_styles, "Preview must write override style JSON when vectors disabled")
                self.assertIs(captured_preview_styles[-1]["vectors"]["enabled"], False)
            finally:
                win.close()
                self.app.processEvents()

        # Challenger Bug 6 + Reviewer Finding 2 + Bug 9 (trajectory disabled stays disabled + custom key refresh)
        with tempfile.TemporaryDirectory() as tmp:
            traj_p = Path(tmp) / "traj_disabled.json"
            frames = [
                {
                    "schema_version": 1,
                    "symbols": ["Fe", "O"],
                    "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                    "has_cell": False,
                    "vectors": {"forces": [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]},
                },
                {
                    "schema_version": 1,
                    "symbols": ["Fe", "O"],
                    "positions": [[0.0, 0.0, 0.2], [2.0, 0.0, 0.2]],
                    "has_cell": False,
                    "vectors": {
                        "forces": [[0.0, 0.0, 2.0], [0.0, 0.0, -2.0]],
                        "late_spin": [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]],
                    },
                },
            ]
            traj_p.write_text(json.dumps(frames), encoding="utf-8")
            style_off = Path(tmp) / "traj_disabled.style.json"
            style_off.write_text(
                json.dumps({"schema_version": "1.0", "vectors": {"enabled": False, "mode": "forces"}}),
                encoding="utf-8",
            )
            vp_off = ViewportScene.from_neutral_dict(frames[0], style={"vectors": {"enabled": False, "mode": "forces"}})
            self.assertIs(vp_off.vector_cfg()["enabled"], False)
            self.assertIsNone(vp_off.vectors)

            win2 = AtomicStudioQtWindow(
                initial_input=str(traj_p),
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            win2._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                ok2 = _process_until(
                    self.app,
                    lambda: len(win2._trajectory_frames) == 2 and win2._vp_scene is not None,
                    timeout_s=15.0,
                )
                self.assertTrue(ok2, "Trajectory inspect did not finish in time")
                self.assertFalse(win2._vp_scene.vector_enabled)
                self.assertIsNone(win2._vp_scene.vectors)

                win2.slider_frame.setValue(1)
                self.app.processEvents()
                self.assertFalse(win2._vp_scene.vector_enabled)
                self.assertIsNone(win2._vp_scene.vectors)
                combo_items = [win2.combo_vectors.itemText(i) for i in range(win2.combo_vectors.count())]
                self.assertIn("late_spin", combo_items)
            finally:
                win2.close()
                self.app.processEvents()

    def test_regression_challenger_bugs_4_5_7_9_10_pipeline_cpu_and_math(self) -> None:
        import warnings
        from ase import Atoms
        from atmos_studio.convert import (
            atoms_to_neutral_dict,
            slice_neutral_dict,
            transform_neutral_dict,
        )
        from atmos_studio.core.ai_copilot import translate_cli_to_actions
        from atmos_studio.core.vectors import (
            coerce_vector_array_f64,
            compute_vector_arrows_spec,
            resolve_vector_field_from_structure,
        )
        from atmos_studio.viewport3d import merge_ghost_structure, ViewportScene

        # Bug 4: final atoms.info["magmoms"] overrides initial_magmoms
        a_mag = Atoms("Fe1", positions=[[0.0, 0.0, 0.0]])
        a_mag.set_initial_magnetic_moments([1.0])
        a_mag.info["magmoms"] = [-2.0]
        nd_mag = atoms_to_neutral_dict(a_mag)
        self.assertEqual(nd_mag["vectors"]["magmoms"], [[0.0, 0.0, -2.0]])
        self.assertEqual(nd_mag["vectors"]["initial_magmoms"], [[0.0, 0.0, 1.0]])

        # Bug 5: top-level momenta, displacement, custom 3-vector survive replicate & slice
        raw_top = {
            "schema_version": 1,
            "symbols": ["Fe"],
            "positions": [[0.5, 0.5, 0.5]],
            "cell": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
            "momenta": [[1.0, 0.0, 0.0]],
            "displacement": [[0.0, 2.0, 0.0]],
            "custom_3d": [[0.0, 0.0, 3.0]],
        }
        rep_top = transform_neutral_dict(raw_top, replicate=(2, 3, 2))
        for k in ("momenta", "displacement", "custom_3d"):
            self.assertEqual(len(rep_top[k]), 12)
            self.assertEqual(len(rep_top["vectors"][k]), 12)
        resolved_mom, _ = resolve_vector_field_from_structure(rep_top, {"mode": "momenta"}, 12)
        self.assertEqual(resolved_mom.shape, (12, 3))
        sliced_top = slice_neutral_dict(rep_top, crop_z=(0.0, 2.0))
        self.assertEqual(len(sliced_top["symbols"]), 6)
        self.assertEqual(len(sliced_top["momenta"]), 6)
        self.assertEqual(len(sliced_top["vectors"]["custom_3d"]), 6)

        # Reviewer Finding 3: addon _transform_neutral_json_dict replicates site_labels & vectors cleanly
        import importlib.util
        import types

        for addon_rel in ("addon/atmos_studio/__init__.py", "atmos_studio/addon/atmos_studio/__init__.py"):
            addon_path = REPO_ROOT / addon_rel
            self.assertTrue(addon_path.is_file(), msg=f"Missing {addon_rel}")
            fake_bpy = types.ModuleType("bpy")
            fake_bpy.__path__ = []  # mark as package for `from bpy.props import ...`
            fake_bpy_types = types.ModuleType("bpy.types")
            fake_bpy_types.PropertyGroup = object
            fake_bpy_types.Panel = object
            fake_bpy_types.Operator = object
            fake_bpy_types.Scene = object
            fake_bpy_types.AddonPreferences = object
            fake_bpy_props = types.ModuleType("bpy.props")
            for p_name in ("StringProperty", "EnumProperty", "IntProperty", "IntVectorProperty", "FloatProperty", "BoolProperty", "PointerProperty"):
                setattr(fake_bpy_props, p_name, lambda **_k: None)
            fake_bpy_utils = types.ModuleType("bpy.utils")
            fake_bpy_utils.register_class = lambda _c: None
            fake_bpy_utils.unregister_class = lambda _c: None
            fake_bpy.types = fake_bpy_types
            fake_bpy.props = fake_bpy_props
            fake_bpy.utils = fake_bpy_utils
            fake_mathutils = types.ModuleType("mathutils")
            fake_mathutils.Vector = tuple
            fake_mathutils.Quaternion = tuple
            with mock.patch.dict(
                sys.modules,
                {
                    "bpy": fake_bpy,
                    "bpy.types": fake_bpy_types,
                    "bpy.props": fake_bpy_props,
                    "bpy.utils": fake_bpy_utils,
                    "mathutils": fake_mathutils,
                },
            ):
                spec = importlib.util.spec_from_file_location("_test_addon_mod", addon_path)
                mod = importlib.util.module_from_spec(spec)
                assert spec is not None and spec.loader is not None
                spec.loader.exec_module(mod)
                rep_addon = mod._transform_neutral_json_dict(
                    {
                        "symbols": ["Fe"],
                        "positions": [[0.5, 0.5, 0.5]],
                        "cell": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
                        "pbc": [True, True, True],
                        "has_cell": True,
                        "origin": [0.0, 0.0, 0.0],
                        "site_labels": ["Fe1"],
                        "forces": [[0.0, 0.0, 1.0]],
                        "magmoms": [[0.0, 0.0, 2.5]],
                        "vectors": {"forces": [[0.0, 0.0, 1.0]], "magmoms": [[0.0, 0.0, 2.5]]},
                    },
                    replicate=(2, 1, 2),
                    wrap=True,
                )
                self.assertEqual(len(rep_addon["site_labels"]), 4)
                self.assertEqual(len(rep_addon["forces"]), 4)
                self.assertEqual(len(rep_addon["magmoms"]), 4)
                self.assertEqual(len(rep_addon["vectors"]["forces"]), 4)
                self.assertEqual(len(rep_addon["vectors"]["magmoms"]), 4)

        # Bug 9: vector_scale=1e-6 not clamped to 1e-4; scalar magmoms ghost merge; atomic update_frame_positions
        vp_small = ViewportScene.from_neutral_dict(
            {"symbols": ["Fe"], "positions": [[0.0, 0.0, 0.0]], "has_cell": False, "forces": [[0.0, 0.0, 1.0]]},
            style={"vectors": {"enabled": True, "mode": "forces", "scale": 1e-6, "normalization": "raw", "max_len": 10.0}},
        )
        self.assertAlmostEqual(vp_small.vector_scale, 1e-6, places=12)

        merged_g = merge_ghost_structure(
            {"symbols": ["Fe", "O"], "positions": [[0, 0, 0], [2, 0, 0]], "magmoms": [2.0, -1.0]},
            {"symbols": ["Fe", "O"], "positions": [[0.5, 0, 0], [2.5, 0, 0]]},
        )
        coerced_g = coerce_vector_array_f64(merged_g["magmoms"], 4, "magmoms")
        np.testing.assert_allclose(coerced_g, [[0, 0, 2.0], [0, 0, -1.0], [0, 0, 0], [0, 0, 0]])

        vp_atom = ViewportScene.from_neutral_dict(
            {"symbols": ["Fe"], "positions": [[0.0, 0.0, 0.0]], "has_cell": False, "forces": [[0.0, 0.0, 1.0]]},
            style={"vectors": {"enabled": True, "mode": "forces"}},
        )
        pos_before = vp_atom.positions.copy()
        vec_before = vp_atom.vectors.copy()
        with self.assertRaises(ValueError):
            vp_atom.update_frame_positions([[4.0, 0.0, 0.0]], new_vectors=[[0.0, 0.0]])
        np.testing.assert_allclose(vp_atom.positions, pos_before)
        np.testing.assert_allclose(vp_atom.vectors, vec_before)

        # Bug 7: CPU fallback PERSP vs ORTHO + enclosed arrow occlusion
        vp_proj = ViewportScene.from_neutral_dict(
            {"symbols": ["Fe", "O"], "positions": [[2.0, 0.0, 0.0], [2.0, 0.0, 4.0]], "has_cell": False},
            style={},
        )
        vp_proj.fit_camera(aspect=1.0)
        vp_proj.camera_type = "ORTHO"
        img_ortho = np.asarray(vp_proj.render_image(128, 128, 128, 128).convert("RGBA"))
        vp_proj.camera_type = "PERSP"
        img_persp = np.asarray(vp_proj.render_image(128, 128, 128, 128).convert("RGBA"))
        self.assertFalse(np.array_equal(img_ortho, img_persp), "CPU fallback ORTHO vs PERSP must differ")

        vp_enc = ViewportScene.from_neutral_dict(
            {
                "symbols": ["O"],
                "positions": [[0.0, 0.0, 0.0]],
                "has_cell": False,
                "vectors": {"forces": [[0.0, 0.0, 1.0]]},
            },
            style={
                "elements": {"colors": {"O": "#FF0000"}, "radii": {"O": 2.0}},
                "vectors": {
                    "enabled": True,
                    "mode": "forces",
                    "anchor": "center",
                    "normalization": "unit",
                    "scale": 1.0,
                    "color": "#00FF00",
                },
            },
        )
        vp_enc.fit_camera(aspect=1.0)
        img_enc = np.asarray(vp_enc.render_image(128, 128, 128, 128).convert("RGBA"))
        green_mask = (img_enc[:, :, 1] > 180) & (img_enc[:, :, 0] < 80) & (img_enc[:, :, 2] < 80)
        self.assertEqual(int(np.sum(green_mask)), 0, "Enclosed arrow inside opaque sphere must render 0 green pixels")

        # Bug 10: string ndarray rejection, 1e308 overflow safety, and AI copilot non-finite rejection
        with self.assertRaises(ValueError):
            coerce_vector_array_f64(np.array(["1.0", "2.0"]), 2, "bad_str")
        with self.assertRaises(ValueError):
            coerce_vector_array_f64(["1.0", "2.0"], 2, "bad_str_list")

        with warnings.catch_warnings(record=True) as w_rec:
            warnings.simplefilter("always", RuntimeWarning)
            spec_big = compute_vector_arrows_spec(
                [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                [[1e308, 0.0, 0.0], [1.1e308, 0.0, 0.0]],
                cfg={"normalization": "median", "scale": 1.0},
            )
            self.assertEqual(len(spec_big.starts), 2)
            self.assertFalse(any("overflow" in str(w.message).lower() for w in w_rec))

        spec_rng = compute_vector_arrows_spec(
            [[0.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.0]],
            cfg={"colormap": "viridis", "vmin": -1e308, "vmax": 1e308},
        )
        self.assertEqual(spec_rng.hex_colors, ["#21918C"])

        for bad_cli in (
            "atmos render f.xyz --vectors forces --vector-scale nan",
            "atmos render f.xyz --vectors forces --vector-vmin inf",
            "atmos render f.xyz --vectors forces --vector-vmax -inf",
        ):
            with self.assertRaises(ValueError):
                translate_cli_to_actions(bad_cli)

    def test_regression_gl_behind_camera_zero_pixels_and_large_coord_1e8(self) -> None:
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport
        from atmos_studio.viewport3d import ViewportScene

        vp = AtomicGLViewport()
        vp.resize(160, 160)
        try:
            # 1. Challenger Bug 8: cone wholly behind camera (0,0,1)->(0,0,2) looking down -Z renders 0 pixels
            scene_behind = ViewportScene.from_neutral_dict(
                {
                    "symbols": ["Fe"],
                    "positions": [[0.0, 0.0, 0.98]],
                    "has_cell": False,
                    "vectors": {"forces": [[0.0, 0.0, 1.0]]},
                },
                style={
                    "elements": {"colors": {"Fe": "#0E1216"}},
                    "vectors": {
                        "enabled": True,
                        "mode": "forces",
                        "anchor": "center",
                        "normalization": "unit",
                        "scale": 1.0,
                        "color": "#00FF00",
                    },
                },
                show_atoms=True,
                show_axes=False,
                show_scale_bar=False,
                show_labels=False,
            )
            scene_behind.quat = (1.0, 0.0, 0.0, 0.0)  # back = (0,0,+1), looking down -Z
            scene_behind.target = np.array([0.0, 0.0, -10.0], dtype=np.float64)
            scene_behind.camera_type = "PERSP"
            scene_behind.camera_location = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            # Replace positions with (0,0,1.5) and zero radius so arrow spans (0,0,1.0)->(0,0,2.0) strictly behind z=0
            scene_behind.positions = np.array([[0.0, 0.0, 1.5]], dtype=np.float64)
            scene_behind.radii = np.array([0.0], dtype=np.float64)
            vp.set_scene(scene_behind, res_w=160, res_h=160, dark_backdrop=True, backdrop_mode="dark")
            vp.show()
            self.app.processEvents()
            if vp.gl_active:
                vp.repaint()
                self.app.processEvents()
                qimg = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGBA8888)
                ptr = qimg.constBits()
                arr = np.frombuffer(ptr, dtype=np.uint8, count=qimg.height() * qimg.width() * 4).reshape(
                    (qimg.height(), qimg.width(), 4)
                )
                # Dark backdrop is ~(14, 18, 22); bright green arrow pixels must be 0
                lit_arrow_px = np.sum(arr[:, :, 1] > 60)
                self.assertEqual(int(lit_arrow_px), 0, "Behind-camera vector cone must render 0 pixels")

                # 2. Challenger Bug 10: arrow at (1e8, 0, 0) must not collapse in float32 VBOs
                scene_1e8 = ViewportScene.from_neutral_dict(
                    {
                        "symbols": ["Fe"],
                        "positions": [[1e8, 0.0, 0.0]],
                        "has_cell": False,
                        "vectors": {"forces": [[2.0, 0.0, 0.0]]},
                    },
                    style={
                        "vectors": {
                            "enabled": True,
                            "mode": "forces",
                            "anchor": "tail",
                            "normalization": "unit",
                            "scale": 2.0,
                            "color": "#00FF00",
                            "shaft_radius": 0.2,
                            "head_radius": 0.4,
                        }
                    },
                    show_atoms=True,
                    show_axes=False,
                    show_scale_bar=False,
                    show_labels=False,
                )
                scene_1e8.fit_camera(aspect=1.0)
                vp.set_scene(scene_1e8, res_w=160, res_h=160, dark_backdrop=True, backdrop_mode="dark")
                vp.repaint()
                self.app.processEvents()
                self.assertEqual(vp._n_vec_shafts, 1)
                self.assertEqual(vp._n_vec_cones, 1)
                self.assertGreater(float(vp._vec_origin_f64[0]), 9e7)
                qimg2 = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGBA8888)
                arr2 = np.frombuffer(qimg2.constBits(), dtype=np.uint8, count=qimg2.height() * qimg2.width() * 4).reshape(
                    (qimg2.height(), qimg2.width(), 4)
                )
                green_px = np.sum((arr2[:, :, 1] > 100) & (arr2[:, :, 0] < 90))
                self.assertGreater(int(green_px), 10, "Arrow at (1e8, 0, 0) collapsed instead of rendering")
        finally:
            vp.close()
            vp.deleteLater()
            self.app.processEvents()

    def test_regression_new_bugs_c_d_f_g_pipeline_cpu_addon_and_math(self) -> None:
        from ase import Atoms
        from ase.calculators.singlepoint import SinglePointCalculator
        import importlib.util
        import warnings
        from atmos_studio.convert import atoms_to_neutral_dict, slice_neutral_dict, transform_neutral_dict
        from atmos_studio.core import compute_vector_arrows_spec, parse_ai_response
        from atmos_studio.viewport3d import ViewportScene

        # New Bug C: calc_results checked before atoms.info; non-per-atom info metadata skipped cleanly
        cu4 = Atoms(
            "Cu4",
            positions=[[0, 0, 0], [1.8, 1.8, 0], [1.8, 0, 1.8], [0, 1.8, 1.8]],
            cell=[3.6, 3.6, 3.6],
            pbc=True,
        )
        cu4.info["displacement"] = [0.01, 0.0, 0.0]
        out_c1 = atoms_to_neutral_dict(cu4)
        self.assertNotIn("displacement", out_c1.get("vectors", {}))

        cu2 = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
        cu2.calc = SinglePointCalculator(cu2, forces=[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        cu2.info["forces"] = "meta"
        out_c2 = atoms_to_neutral_dict(cu2)
        self.assertEqual(out_c2["vectors"]["forces"], [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])

        # New Bug D1: PERSP CPU fallback caps diam_px safely (no multi-GB OOM on close atom)
        sc_close = ViewportScene.from_neutral_dict(
            {"symbols": ["Cu"], "positions": [[0.0, 0.0, 0.0]], "has_cell": False},
            style={"camera": {"type": "PERSP", "lens": 50.0}},
            show_axes=False,
            show_scale_bar=False,
            show_labels=False,
        )
        sc_close.camera_type = "PERSP"
        sc_close.camera_location = np.array([0.0, 0.0, 0.05], dtype=np.float64)
        sc_close.target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        sc_close.quat = (1.0, 0.0, 0.0, 0.0)
        seen_diams: list[int] = []
        orig_get_sprite = sc_close._get_sprite

        def _spy_sprite(sym: str, diam: int, bucket: int = 0, interactive: bool = False):
            seen_diams.append(int(diam))
            return orig_get_sprite(sym, diam, bucket=bucket, interactive=interactive)

        sc_close._get_sprite = _spy_sprite  # type: ignore[method-assign]
        img_close = sc_close.render_image(128, 128, 128, 128)
        self.assertEqual(img_close.size, (128, 128))
        self.assertTrue(all(d <= 256 for d in seen_diams), msg=f"Uncapped sprite diameter: {seen_diams}")

        # New Bug D2: Partially occluded arrowhead renders full base width frustum (not shrunk by head_vis_frac)
        sc_occ = ViewportScene.from_neutral_dict(
            {
                "symbols": ["Fe", "O"],
                "positions": [[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]],
                "has_cell": False,
                "vectors": {"forces": [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]},
            },
            style={
                "elements": {"radii": {"Fe": 0.2, "O": 1.0}},
                "vectors": {
                    "enabled": True,
                    "mode": "forces",
                    "anchor": "center",
                    "normalization": "unit",
                    "scale": 4.0,
                    "head_fraction": 0.5,
                    "shaft_radius": 0.05,
                    "head_radius": 0.80,
                    "color": "#00FF00",
                },
            },
            show_axes=False,
            show_scale_bar=False,
            show_labels=False,
        )
        sc_occ.quat = (1.0, 0.0, 0.0, 0.0)
        sc_occ.target = np.array([1.2, 0.0, 0.0], dtype=np.float64)
        sc_occ.ortho_scale = 5.0
        img_occ = np.asarray(sc_occ.render_image(240, 240, 240, 240))
        green_occ = (img_occ[:, :, 1] > 180) & (img_occ[:, :, 0] < 60) & (img_occ[:, :, 2] < 60)
        ys_occ = np.nonzero(green_occ)[0]
        self.assertGreater(len(ys_occ), 0)
        head_h_px = int(ys_occ.max() - ys_occ.min() + 1)
        px_per_a = (240 - 14) / 5.0
        expected_base_diam = 2.0 * 0.80 * px_per_a
        self.assertGreater(head_h_px, expected_base_diam * 0.85, msg=f"Occluded arrowhead shrunk: {head_h_px} vs {expected_base_diam}")

        # New Bug E (core): parse_ai_response rejects JSON NaN
        _, acts_nan = parse_ai_response('{"reply": "ok", "actions": [{"action": "set_display", "vector_shaft_radius": NaN}]}')
        self.assertEqual(acts_nan, [])

        # New Bug F: 1D top-level custom field across convert.py & add-on _transform_neutral_json_dict
        rep_1d = transform_neutral_dict(
            {
                "symbols": ["Fe"],
                "positions": [[0.0, 0.0, 0.0]],
                "cell": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
                "has_cell": True,
                "pbc": [True, True, True],
                "spin_1d": [1.5],
            },
            replicate=(2, 1, 1),
        )
        self.assertEqual(len(rep_1d["spin_1d"]), 2)
        self.assertEqual(rep_1d["vectors"]["spin_1d"], [[0.0, 0.0, 1.5], [0.0, 0.0, 1.5]])
        sl_1d = slice_neutral_dict(
            {"symbols": ["Fe", "O"], "positions": [[0, 0, 0], [0, 0, 5.0]], "spin_1d": [1.5, -0.5]},
            crop_z=(-1.0, 1.0),
        )
        self.assertEqual(sl_1d["spin_1d"], [1.5])

        import types
        addon_path = REPO_ROOT / "addon" / "atmos_studio" / "__init__.py"
        fake_bpy = types.ModuleType("bpy")
        fake_bpy.__path__ = []
        fake_bpy_types = types.ModuleType("bpy.types")
        fake_bpy_types.PropertyGroup = object
        fake_bpy_types.Panel = object
        fake_bpy_types.Operator = object
        fake_bpy_types.Scene = object
        fake_bpy_types.AddonPreferences = object
        fake_bpy_props = types.ModuleType("bpy.props")
        for p_name in ("StringProperty", "EnumProperty", "IntProperty", "IntVectorProperty", "FloatProperty", "BoolProperty", "PointerProperty"):
            setattr(fake_bpy_props, p_name, lambda **_k: None)
        fake_bpy_utils = types.ModuleType("bpy.utils")
        fake_bpy_utils.register_class = lambda _c: None
        fake_bpy_utils.unregister_class = lambda _c: None
        fake_bpy.types = fake_bpy_types
        fake_bpy.props = fake_bpy_props
        fake_bpy.utils = fake_bpy_utils
        fake_mathutils = types.ModuleType("mathutils")
        fake_mathutils.Vector = tuple
        fake_mathutils.Quaternion = tuple
        for ad_rel in ("addon/atmos_studio/__init__.py", "atmos_studio/addon/atmos_studio/__init__.py"):
            with mock.patch.dict(
                sys.modules,
                {
                    "bpy": fake_bpy,
                    "bpy.types": fake_bpy_types,
                    "bpy.props": fake_bpy_props,
                    "bpy.utils": fake_bpy_utils,
                    "mathutils": fake_mathutils,
                },
            ):
                spec_ad = importlib.util.spec_from_file_location("_atmos_addon_test", REPO_ROOT / ad_rel)
                assert spec_ad is not None and spec_ad.loader is not None
                mod_ad = importlib.util.module_from_spec(spec_ad)
                spec_ad.loader.exec_module(mod_ad)
                rep_addon = mod_ad._transform_neutral_json_dict(
                    {
                        "symbols": ["Fe"],
                        "positions": [[0.0, 0.0, 0.0]],
                        "cell": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
                        "has_cell": True,
                        "pbc": [True, True, True],
                        "custom_top": [[1.0, 0.0, 0.0]],
                        "spin_1d": [1.5],
                    },
                    replicate=(2, 1, 1),
                    wrap=True,
                )
                self.assertEqual(len(rep_addon["custom_top"]), 2)
                self.assertEqual(len(rep_addon["spin_1d"]), 2)

        # Real Blender 5.2.3 LTS check on add-on custom top-level field replication when Blender is installed
        from atmos_studio.cli import find_blender_executable
        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError:
            blender_exe = None
        if blender_exe:
            with tempfile.TemporaryDirectory() as btmp:
                bp = Path(btmp)
                in_j = bp / "custom_top.json"
                in_j.write_text(
                    json.dumps(
                        {
                            "schema_version": 1,
                            "symbols": ["Fe"],
                            "positions": [[1.0, 1.0, 1.0]],
                            "cell": [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]],
                            "pbc": [True, True, True],
                            "has_cell": True,
                            "origin": [0.0, 0.0, 0.0],
                            "custom_top": [[1.0, 0.0, 0.0]],
                        }
                    ),
                    encoding="utf-8",
                )
                b_script = bp / "run_addon_rep.py"
                b_script.write_text(
                    "import importlib.util, json, sys\n"
                    "from pathlib import Path\n"
                    f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                    f"sp = importlib.util.spec_from_file_location('atmos_ad', {str(addon_path)!r})\n"
                    "m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)\n"
                    f"d = m._load_structure_any(Path({str(in_j)!r}), sys.executable, '', (2, 1, 1), True)\n"
                    "assert len(d['custom_top']) == 2, f'bad len {len(d[\"custom_top\"])}'\n"
                    "from atmos_studio import scene_builder\n"
                    "scene_builder.build_scene(d, {'schema_version': '1.0', 'vectors': {'enabled': True, 'mode': 'custom', 'source': 'custom_top'}}, 'iso', fit_override=True)\n",
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [str(blender_exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(b_script)],
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
                self.assertEqual(proc.returncode, 0, msg=f"Blender addon test failed:\n{proc.stdout}\n{proc.stderr}")

        # New Bug G: [1.5e308, 1.5e308, 0] overflow safety, scale=10**401 ValueError, *stress*/*virial* exclusion
        with warnings.catch_warnings(record=True) as w_diag:
            warnings.simplefilter("always", RuntimeWarning)
            spec_diag = compute_vector_arrows_spec(
                [[0.0, 0.0, 0.0]],
                [[1.5e308, 1.5e308, 0.0]],
                cfg={"normalization": "raw", "scale": 1.0, "max_len": 2.0},
            )
            self.assertEqual(len(spec_diag.starts), 1)
            self.assertAlmostEqual(float(spec_diag.dirs[0, 0]), math.sqrt(0.5), places=6)
            self.assertAlmostEqual(float(spec_diag.dirs[0, 1]), math.sqrt(0.5), places=6)
            self.assertFalse(any("overflow" in str(w.message).lower() for w in w_diag))

        with self.assertRaises(ValueError):
            compute_vector_arrows_spec([[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], cfg={"scale": 10**401})

        cu3 = Atoms("Cu3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        cu3.info["MACE_stress"] = np.eye(3)
        cu3.info["total_virial"] = np.eye(3)
        out_cu3 = atoms_to_neutral_dict(cu3)
        self.assertNotIn("vectors", out_cu3)

    def test_regression_new_bugs_a_b_e_gui_parity_and_atomic_actions(self) -> None:
        from atmos_studio.core import compute_vector_arrows_spec, resolve_vector_field_from_structure
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            xyz = td / "parity.extxyz"
            xyz.write_text(
                '2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3:MACE_forces:R:3\n'
                "Fe 2 2 2 1.0 0.0 0.0 0.0 2.0 0.0\n"
                "O  4 2 2 -1.0 0.0 0.0 0.0 -2.0 0.0\n",
                encoding="utf-8",
            )
            st_a = td / "parity_a.style.json"
            st_a.write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "bonds": {"radius": 0.25},
                        "vectors": {
                            "enabled": True,
                            "mode": "forces",
                            "normalization": "raw",
                            "scale": 0.05,
                            "min_norm": 1e-5,
                            "max_len": 0.08,
                            "head_fraction": 0.75,
                        },
                    }
                ),
                encoding="utf-8",
            )
            win = AtomicStudioQtWindow(
                initial_input=str(xyz),
                initial_style=str(st_a),
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                ok = _process_until(
                    self.app,
                    lambda: win._structure_cache is not None and win._vp_scene is not None,
                    timeout_s=15.0,
                )
                self.assertTrue(ok, "Structure inspect did not finish in time")
                self.assertIsNotNone(win._vp_scene)
                assert win._vp_scene is not None and win._structure_cache is not None

                # New Bug A: exact loaded scale/min_norm/max_len/head_fraction preserved, Auto radii not overwritten
                self.assertAlmostEqual(win._vp_scene.vector_scale, 0.05, places=9)
                self.assertIsNone(win._vp_scene.vector_shaft_radius)
                self.assertIsNone(win._vp_scene.vector_head_radius)
                res_a = win._resolve_style_dict()
                self.assertAlmostEqual(res_a["vectors"]["scale"], 0.05, places=9)
                self.assertAlmostEqual(res_a["vectors"]["min_norm"], 1e-5, places=9)
                self.assertAlmostEqual(res_a["vectors"]["max_len"], 0.08, places=9)
                self.assertAlmostEqual(res_a["vectors"]["head_fraction"], 0.75, places=9)
                self.assertNotIn("shaft_radius", res_a["vectors"])
                self.assertNotIn("head_radius", res_a["vectors"])

                gui_spec = compute_vector_arrows_spec(
                    win._vp_scene.positions,
                    win._vp_scene.vectors,
                    win._vp_scene.radii,
                    cfg=win._vp_scene.vector_cfg(),
                    bond_radius=win._vp_scene.bond_radius,
                )
                cli_spec = compute_vector_arrows_spec(
                    win._vp_scene.positions,
                    win._vp_scene.vectors,
                    win._vp_scene.radii,
                    cfg=json.loads(st_a.read_text(encoding="utf-8"))["vectors"],
                    bond_radius=0.25,
                )
                np.testing.assert_allclose(gui_spec.total_lens, cli_spec.total_lens, rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(gui_spec.shaft_radii, cli_spec.shaft_radii, rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(gui_spec.head_radii, cli_spec.head_radii, rtol=1e-9, atol=1e-9)

                # User edit via label or slider updates exact value cleanly
                win.lbl_vector_scale.value_entered.emit(0.08)
                self.assertAlmostEqual(win._vp_scene.vector_scale, 0.08, places=9)
                win.slider_vector_scale.setValue(190)
                self.assertAlmostEqual(win._vp_scene.vector_scale, 1.9, places=9)

                # New Bug B: source overrides mode; mode="custom" without source picks first key; switching drops source
                st_b = {
                    "schema_version": "1.0",
                    "vectors": {"enabled": True, "mode": "forces", "source": "MACE_forces"},
                }
                win._apply_loaded_style_state(st_b, is_explicit_style=True)
                win._rebuild_viewport(reset_camera=False, trigger_preview=False)
                cli_vec_b, cli_key_b = resolve_vector_field_from_structure(win._structure_cache, st_b["vectors"])
                self.assertEqual(cli_key_b, "MACE_forces")
                self.assertEqual(win.combo_vectors.currentText(), "MACE_forces")
                np.testing.assert_allclose(win._vp_scene.vectors, cli_vec_b)
                self.assertEqual(win._resolve_style_dict()["vectors"].get("source"), "MACE_forces")

                st_c = {"schema_version": "1.0", "vectors": {"enabled": True, "mode": "custom"}}
                win._apply_loaded_style_state(st_c, is_explicit_style=True)
                _, cli_key_c = resolve_vector_field_from_structure(win._structure_cache, st_c["vectors"])
                self.assertEqual(win.combo_vectors.currentText(), cli_key_c)

                win.combo_vectors.setCurrentText("forces")
                self.app.processEvents()
                self.assertNotIn("source", win._resolve_style_dict()["vectors"])

                # New Bug E: apply_ai_actions rejects JSON NaN atomically without mutating UI widgets
                win.combo_vectors.setCurrentText("none")
                self.app.processEvents()
                with self.assertRaises(ValueError):
                    win.apply_ai_actions(json.loads('[{"action":"set_display","vectors":"forces","vector_shaft_radius":NaN}]'))
                self.assertEqual(win.combo_vectors.currentText(), "none")
            finally:
                win.close()
                self.app.processEvents()

    def test_regression_iter3_bugs_1_to_5(self) -> None:
        from ase import Atoms
        from PySide6.QtGui import QValidator
        from PySide6.QtTest import QTest
        from PySide6.QtCore import Qt
        from atmos_studio.convert import atoms_to_neutral_dict
        from atmos_studio.core import (
            DEFAULT_MAGMOM_COLOR,
            SchemaValidationError,
            compute_vector_arrows_spec,
            parse_ai_response,
            translate_cli_to_actions,
        )
        from atmos_studio.qt_gui import AtomicStudioQtWindow
        from atmos_studio.qt_gui.ui_builders import _DEV_SAMPLE_PRESETS

        # Iter3 Bug 5a: translate_cli_to_actions rejects non-finite numeric CLI flags consistently
        for bad_cmd in (
            "atmos render x.cif --vectors forces --vector-scale nan",
            "atmos render x.cif --vectors forces --vector-scale inf",
            "atmos render x.cif --slice z --slice-depth nan",
            "atmos render x.cif --slice z --slice-depth -inf",
            "atmos render x.cif --vectors forces --vector-min-norm nan",
            "atmos render x.cif --vectors forces --vector-max-len inf",
            "atmos render x.cif --vectors forces --vector-shaft-radius nan",
            "atmos render x.cif --vectors forces --vector-head-radius inf",
            "atmos render x.cif --vectors forces --vector-head-fraction nan",
            "atmos render x.cif --vectors forces --vector-vmin nan",
            "atmos render x.cif --vectors forces --vector-vmax inf",
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for: {bad_cmd}"):
                translate_cli_to_actions(bad_cmd)
            _, bad_acts = parse_ai_response(json.dumps({"reply": "bad", "cli": [bad_cmd]}))
            self.assertEqual(bad_acts, [])

        # Iter3 Bug 5b: dipole / quadrupole / polarizability info tensors excluded on N=3
        h2o = Atoms("H2O", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
        h2o.info["MACE_dipole"] = np.array([0.1, 0.2, 0.3])
        h2o.info["MACE_quadrupole"] = np.eye(3)
        h2o.info["MACE_polarizability"] = np.eye(3)
        out_h2o = atoms_to_neutral_dict(h2o)
        self.assertNotIn("vectors", out_h2o)

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            xyz = td / "iter3_test.extxyz"
            xyz.write_text(
                '2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3:magmoms:R:1:initial_magmoms:R:1\n'
                "Fe 2 2 2 1.0 0.0 0.0 2.0 2.5\n"
                "O  4 2 2 -1.0 0.0 0.0 -0.2 -0.5\n",
                encoding="utf-8",
            )
            win = AtomicStudioQtWindow(
                initial_input=str(xyz),
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                ok = _process_until(
                    self.app,
                    lambda: win._structure_cache is not None and win._vp_scene is not None,
                    timeout_s=15.0,
                )
                self.assertTrue(ok, "Structure inspect did not finish in time")
                self.assertIsNotNone(win._vp_scene)
                assert win._vp_scene is not None and win._structure_cache is not None

                # Iter3 Bug 1: custom validator allows "" (Auto) and rejects nan/inf;
                # _resolve_style_dict pops cleared vmin/vmax; sequential AI patches validate cumulatively
                val_vmin = win.edit_vector_vmin.validator()
                val_vmax = win.edit_vector_vmax.validator()
                assert val_vmin is not None and val_vmax is not None
                self.assertEqual(val_vmin.validate("", 0)[0], QValidator.State.Acceptable)
                self.assertEqual(val_vmax.validate("  ", 0)[0], QValidator.State.Acceptable)
                self.assertEqual(val_vmin.validate("nan", 0)[0], QValidator.State.Invalid)
                self.assertEqual(val_vmax.validate("inf", 0)[0], QValidator.State.Invalid)
                self.assertEqual(val_vmin.validate("1e-3", 0)[0], QValidator.State.Acceptable)

                win._apply_loaded_style_state(
                    {
                        "schema_version": "1.0",
                        "vectors": {
                            "enabled": True,
                            "mode": "forces",
                            "colormap": "viridis",
                            "vmin": 0.0,
                            "vmax": 1.0,
                        },
                    },
                    is_explicit_style=True,
                )
                win._rebuild_viewport(reset_camera=False, trigger_preview=False)
                edited_vmax_signals: list[str] = []
                win.edit_vector_vmax.editingFinished.connect(lambda: edited_vmax_signals.append("done"))
                win.edit_vector_vmax.clear()
                QTest.keyClick(win.edit_vector_vmax, Qt.Key.Key_Return)
                self.app.processEvents()
                self.assertGreaterEqual(len(edited_vmax_signals), 1)
                win.edit_vector_vmin.setText("2.0")
                QTest.keyClick(win.edit_vector_vmin, Qt.Key.Key_Return)
                self.app.processEvents()
                resolved_b1 = win._resolve_style_dict()
                self.assertEqual(resolved_b1["vectors"]["vmin"], 2.0)
                self.assertNotIn("vmax", resolved_b1["vectors"])
                win._rebuild_viewport(reset_camera=False, trigger_preview=False)

                # Clamp check when vmax < vmin in UI
                win.edit_vector_vmax.setText("1.0")
                win._rebuild_viewport(reset_camera=False, trigger_preview=False)
                self.assertEqual(win._resolve_style_dict()["vectors"]["vmax"], 2.0)

                # Sequential AI patches pre-validation atomicity
                win.combo_vectors.setCurrentText("none")
                win._ai_style_overrides.clear()
                win.edit_vector_vmin.setText("")
                win.edit_vector_vmax.setText("")
                self.app.processEvents()
                hist_len_before = len(win._history)
                with self.assertRaises(SchemaValidationError):
                    win.apply_ai_actions([
                        {"action": "apply_style_json", "style": {"vectors": {"enabled": True, "mode": "forces", "colormap": "viridis", "vmin": 0.0, "vmax": 1.0}}},
                        {"action": "apply_style_json", "style": {"vectors": {"vmin": 5.0}}},
                    ])
                self.assertEqual(win.combo_vectors.currentText(), "none")
                self.assertEqual(win._ai_style_overrides, {})
                self.assertEqual(len(win._history), hist_len_before)

                # Iter3 Bug 2: partial apply_style_json preserves active vectors & exact params
                win.apply_ai_actions([
                    {
                        "action": "set_display",
                        "vectors": "forces",
                        "vector_scale": 1.75,
                        "vector_min_norm": 0.05,
                        "vector_max_len": 2.0,
                    }
                ])
                win.apply_ai_actions([
                    {"action": "apply_style_json", "style": {"vectors": {"color": "#7A1F3D"}}}
                ])
                self.assertEqual(win.combo_vectors.currentText(), "forces")
                self.assertTrue(win._vp_scene.vector_enabled)
                self.assertAlmostEqual(win._vp_scene.vector_scale, 1.75, places=9)
                self.assertAlmostEqual(win._vp_scene.vector_min_norm, 0.05, places=9)
                self.assertAlmostEqual(win._vp_scene.vector_max_len, 2.0, places=9)
                self.assertEqual(win._vp_scene.vector_color, "#7A1F3D")

                # Iter3 Bug 3: _DEV_SAMPLE_PRESETS keep Auto radii & AI can reset to "auto"/None
                win._loaded_style_had_vectors = False
                win._ai_style_overrides.clear()
                win.apply_ai_actions(_DEV_SAMPLE_PRESETS["co_pt111"]["actions"])
                self.assertEqual(win.lbl_vector_shaft_radius.text(), "Auto")
                self.assertEqual(win.lbl_vector_head_radius.text(), "Auto")
                self.assertIsNone(win._vector_exact_shaft_radius)
                self.assertIsNone(win._vector_exact_head_radius)
                self.assertNotIn("vectors", win._resolve_style_dict())

                win.apply_ai_actions([
                    {
                        "action": "set_display",
                        "vectors": "forces",
                        "vector_shaft_radius": 0.14,
                        "vector_head_radius": 0.30,
                        "vector_vmin": 0.1,
                        "vector_vmax": 2.0,
                        "vector_color": "#7A1F3D",
                    }
                ])
                self.assertAlmostEqual(win._vector_exact_shaft_radius or 0.0, 0.14, places=9)
                win.apply_ai_actions([
                    {
                        "action": "set_display",
                        "vector_shaft_radius": "auto",
                        "vector_head_radius": None,
                        "vector_vmin": "Auto",
                        "vector_vmax": None,
                        "vector_color": "auto",
                    }
                ])
                self.assertEqual(win.lbl_vector_shaft_radius.text(), "Auto")
                self.assertEqual(win.lbl_vector_head_radius.text(), "Auto")
                self.assertIsNone(win._vector_exact_shaft_radius)
                self.assertIsNone(win._vector_exact_head_radius)
                self.assertEqual(win.edit_vector_vmin.text(), "")
                self.assertEqual(win.edit_vector_vmax.text(), "")
                self.assertEqual(win.btn_vector_color.text(), "Auto")

                # Iter3 Bug 4: vectors="custom" from CLI/AI resolves first available vector field
                win.combo_vectors.setCurrentText("none")
                self.app.processEvents()
                win.apply_ai_actions(translate_cli_to_actions(f"atmos render {xyz} --vectors custom"))
                self.assertNotEqual(win.combo_vectors.currentText().lower(), "custom")
                self.assertEqual(win.combo_vectors.currentText(), "forces")
                self.assertIsNotNone(win._vp_scene.vectors)

                orig_vecs = win._structure_cache.get("vectors")
                try:
                    win._structure_cache["vectors"] = {"spin_z": [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]}
                    win.combo_vectors.setCurrentText("none")
                    win.apply_ai_actions([{"action": "set_display", "vectors": "custom"}])
                    self.assertEqual(win.combo_vectors.currentText(), "spin_z")
                    self.assertIsNotNone(win._vp_scene.vectors)

                    win._structure_cache["vectors"] = {}
                    win.combo_vectors.setCurrentText("forces")
                    win.apply_ai_actions([{"action": "set_display", "vectors": "custom"}])
                    self.assertEqual(win.combo_vectors.currentText(), "none")
                finally:
                    win._structure_cache["vectors"] = orig_vecs

                # Iter3 Bug 5c: mode="magmoms", source="initial_magmoms" preserves DEFAULT_MAGMOM_COLOR (#356996)
                st_mag = {
                    "schema_version": "1.0",
                    "vectors": {"enabled": True, "mode": "magmoms", "source": "initial_magmoms"},
                }
                win._apply_loaded_style_state(st_mag, is_explicit_style=True)
                win._rebuild_viewport(reset_camera=False, trigger_preview=False)
                self.assertEqual(win.combo_vectors.currentText(), "initial_magmoms")
                self.assertEqual(win._vp_scene.vector_color, DEFAULT_MAGMOM_COLOR)
                cli_mag_spec = compute_vector_arrows_spec(
                    win._vp_scene.positions,
                    win._vp_scene.vectors,
                    win._vp_scene.radii,
                    cfg=st_mag["vectors"],
                    bond_radius=win._vp_scene.bond_radius,
                )
                gui_mag_spec = compute_vector_arrows_spec(
                    win._vp_scene.positions,
                    win._vp_scene.vectors,
                    win._vp_scene.radii,
                    cfg=win._vp_scene.vector_cfg(),
                    bond_radius=win._vp_scene.bond_radius,
                )
                self.assertEqual(cli_mag_spec.hex_colors[0], DEFAULT_MAGMOM_COLOR)
                self.assertEqual(gui_mag_spec.hex_colors[0], cli_mag_spec.hex_colors[0])
            finally:
                win.close()
                self.app.processEvents()

    def test_regression_iter4_bugs_1_to_7_qt_gui(self) -> None:
        from PySide6.QtCore import Qt

        from atmos_studio.core import DEFAULT_MAGMOM_COLOR, SchemaValidationError, translate_cli_to_actions
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            fa = td / "fileA.extxyz"
            fb = td / "fileB.extxyz"
            out_png = td / "rendered_b.png"
            fa.write_text(
                '2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3:magmoms:R:1\n'
                "Fe 2 2 2 1.0 0.0 0.0 2.0\n"
                "O  4 2 2 -1.0 0.0 0.0 -0.2\n",
                encoding="utf-8",
            )
            fb.write_text(
                '2\nLattice="10 0 0 0 10 0 0 0 10" Properties=species:S:1:pos:R:3:forces:R:3\n'
                "Cu 2 2 2 0.0 0.0 1.5\n"
                "Cu 5 2 2 0.0 0.0 -1.5\n",
                encoding="utf-8",
            )

            win = AtomicStudioQtWindow(
                initial_input=str(fa),
                prompt_missing_blender=False,
                enable_welcome_cycles=False,
            )
            win._preview_worker.request = lambda _p: None  # type: ignore[method-assign]
            try:
                def _pump_until_loaded(expected_name: str) -> None:
                    ok = _process_until(
                        self.app,
                        lambda: (
                            win._structure_cache is not None
                            and win._vp_scene is not None
                            and Path(win._structure_cache.get("source", "") or expected_name).name == expected_name
                            and expected_name in win.entry_input.text()
                        ),
                        timeout_s=15.0,
                    )
                    self.app.processEvents()
                    self.assertTrue(ok, f"Timed out loading {expected_name}")
                    self.assertIsNotNone(win._vp_scene)

                _pump_until_loaded("fileA.extxyz")

                # Iter4 Bug 1 (C1, C2, C3, BUG1_ADV_SET_THEN_STYLE_NOERR) & Reviewer Minor 2
                # Bug1-adv: starting from default, set_display(vmin=5) + apply_style_json(vmax=1) rejects up front
                with self.assertRaises(SchemaValidationError):
                    win.apply_ai_actions([
                        {"action": "set_display", "vectors": "forces", "vector_vmin": 5.0},
                        {"action": "apply_style_json", "style": {"vectors": {"vmax": 1.0}}},
                    ])
                self.assertEqual(win.combo_vectors.currentText(), "none")

                # C1: apply_style_json(0..1) -> set_display(vmax=10) -> apply_style_json(vmin=5) succeeds
                win.apply_ai_actions([
                    {"action": "apply_style_json", "style": {"vectors": {"enabled": True, "mode": "forces", "colormap": "viridis", "vmin": 0.0, "vmax": 1.0}}},
                ])
                win.apply_ai_actions([{"action": "set_display", "vector_vmax": 10.0}])
                win.apply_ai_actions([{"action": "apply_style_json", "style": {"vectors": {"vmin": 5.0}}}])
                self.assertEqual(win.edit_vector_vmin.text(), "5.0")
                self.assertEqual(win.edit_vector_vmax.text(), "10.0")

                # Reviewer Minor 2: UI edits raise vmin=2, vmax=5 -> apply_style_json(vmin=3) succeeds
                win.edit_vector_vmin.setText("2.0")
                win.edit_vector_vmax.setText("5.0")
                win.apply_ai_actions([{"action": "apply_style_json", "style": {"vectors": {"vmin": 3.0}}}])
                self.assertEqual(win.edit_vector_vmin.text(), "3.0")
                self.assertEqual(win.edit_vector_vmax.text(), "5.0")

                # C2: set_display(vmin=6) clamps vmax=6 consistently even when followed by apply_style_json(color)
                win.apply_ai_actions([
                    {"action": "set_display", "vector_vmin": "auto", "vector_vmax": "auto"},
                    {"action": "apply_style_json", "style": {"vectors": {"enabled": True, "mode": "forces", "vmax": 1.0}}},
                    {"action": "set_display", "vector_vmin": 6.0},
                    {"action": "apply_style_json", "style": {"vectors": {"color": "#123456"}}},
                ])
                self.assertEqual(win.edit_vector_vmin.text(), "6.0")
                self.assertEqual(win.edit_vector_vmax.text(), "6.0")
                self.assertEqual(win._vector_custom_color, "#123456")

                # C3: no-op same-file open_path does NOT wipe sim_overrides
                win.apply_ai_actions([
                    {"action": "apply_style_json", "style": {"vectors": {"enabled": True, "mode": "forces", "vmin": 0.0, "vmax": 1.0}}},
                ])
                with self.assertRaises(SchemaValidationError):
                    win.apply_ai_actions([
                        {"action": "open_path", "path": str(fa)},
                        {"action": "apply_style_json", "style": {"vectors": {"vmin": 5.0}}},
                    ])

                # Iter4 Bug 3: invalid hex vector_color & 1e308 vector_scale rejected atomically before mutating UI
                win.chk_show_axes.setChecked(True)
                prev_col = win._vector_custom_color
                with self.assertRaises(ValueError):
                    win.apply_ai_actions([
                        {"action": "set_display", "show_axes": False},
                        {"action": "set_display", "vectors": "forces", "vector_color": "#GGGGGG"},
                    ])
                self.assertTrue(win.chk_show_axes.isChecked())
                self.assertEqual(win._vector_custom_color, prev_col)
                with self.assertRaises(ValueError):
                    win.apply_ai_actions([
                        {"action": "set_display", "show_axes": False},
                        {"action": "set_display", "vectors": "forces", "vector_scale": 1e308},
                    ])
                self.assertTrue(win.chk_show_axes.isChecked())

                # Direct style load clamps extreme slider values safely and preserves head_fraction=0.0005 (Bug 7)
                win._apply_vectors_style_dict(
                    {"enabled": True, "mode": "forces", "scale": 1e308, "shaft_radius": 1e308, "head_radius": 1e308, "head_fraction": 0.0005},
                    partial=False,
                )
                self.assertEqual(win.slider_vector_scale.value(), 300)
                self.assertAlmostEqual(win._vector_exact_head_fraction or 0.0, 0.0005, places=9)

                # Iter4 Bug 4: opening fileB resets vector controls; undo restores _loaded_style_had_vectors
                win.apply_ai_actions([
                    {"action": "set_display", "vectors": "forces", "vector_shaft_radius": 0.15, "vector_vmax": 1.0},
                ])
                win.open_path(str(fb))
                _pump_until_loaded("fileB.extxyz")
                self.assertEqual(win.combo_vectors.currentText(), "none")
                self.assertEqual(win.lbl_vector_shaft_radius.text(), "Auto")
                self.assertEqual(win.edit_vector_vmax.text(), "")
                self.assertFalse(win._loaded_style_had_vectors)

                win.apply_ai_actions([{"action": "apply_style_json", "style": {"vectors": {"enabled": True, "mode": "forces"}}}])
                self.assertTrue(win._loaded_style_had_vectors)
                win.undo()
                self.assertFalse(win._loaded_style_had_vectors)
                self.assertNotIn("vectors", win._resolve_style_dict())

                # Iter4 Bug 5b: --vectors none --vector-source forces keeps vector_enabled=False
                win.apply_ai_actions(translate_cli_to_actions(f"atmos render {fb.as_posix()} --vectors none --vector-source forces"))
                self.assertEqual(win.combo_vectors.currentText(), "none")
                assert win._vp_scene is not None
                self.assertFalse(win._vp_scene.vector_enabled)

                # Iter4 Bug 2: open_path in apply_ai_actions queues and applies trailing CLI actions after inspect completes
                render_calls: list[str] = []
                orig_on_render = win._on_render
                win._on_render = lambda: render_calls.append(win.entry_output.text())  # type: ignore[method-assign]
                try:
                    win.open_path(str(fa))
                    _pump_until_loaded("fileA.extxyz")
                    acts_open = translate_cli_to_actions(f"atmos render {fb.as_posix()} --vectors forces -o {out_png.as_posix()}")
                    win.apply_ai_actions(acts_open)
                    _pump_until_loaded("fileB.extxyz")
                    ok_render = _process_until(self.app, lambda: bool(render_calls), timeout_s=15.0)
                    self.assertTrue(ok_render, "Queued render callback did not fire in time")
                    self.assertEqual(win.combo_vectors.currentText(), "forces")
                    assert win._vp_scene is not None
                    self.assertTrue(win._vp_scene.vector_enabled)
                    self.assertEqual(Path(win.entry_output.text()), out_png)
                    self.assertEqual(len(render_calls), 1)
                finally:
                    win._on_render = orig_on_render  # type: ignore[method-assign]
            finally:
                win.close()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
