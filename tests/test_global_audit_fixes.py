"""Regression tests for global code-review audit fixes (#1-#9, #11-#17, #20)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class TestGlobalAuditCoreFixes(unittest.TestCase):
    def test_01_cli_texture_no_unbound_local_error(self) -> None:
        import argparse
        from atmos_studio import cli

        with tempfile.TemporaryDirectory() as td:
            xyz = Path(td) / "h2.xyz"
            xyz.write_text("2\n\nH 0 0 0\nH 0.74 0 0\n", encoding="utf-8")
            out_png = Path(td) / "out.png"
            args = argparse.Namespace(
                input=xyz,
                style="default",
                view="iso",
                strict=False,
                out=out_png,
                save_blend=None,
                replicate=[1.0, 1.0, 1.0],
                boundary=None,
                crop_z=None,
                resolution=[320, 240],
                dpi=150,
                samples=8,
                bonds=None,
                bond_color=None,
                radius_scale=None,
                no_cell=False,
                fit_view=False,
                atom_style=None,
                texture="clay",
                palette=None,
                legend=False,
                depth_fog=False,
                z_depth_fade=False,
                slice=None,
                slice_depth=None,
                z_colormap=None,
                vectors=None,
                vector_source=None,
                vector_scale=None,
                vector_color=None,
                vector_colormap=None,
                vector_anchor=None,
                vector_normalization=None,
                vector_min_norm=None,
                vector_max_len=None,
                vector_shaft_radius=None,
                vector_head_radius=None,
                vector_head_fraction=None,
                vector_vmin=None,
                vector_vmax=None,
                polyhedra=None,
                background=None,
                raw_rgba=False,
                zoom=None,
                orbit=None,
                center_element=None,
                focus_element=None,
                dof_blur=None,
                dof_fstop=None,
                light_element=None,
                light_color=None,
                light_power=None,
                light_halo=None,
                atom_color=None,
                atom_material=None,
                atom_style_override=None,
                measure=None,
                tilt=None,
                caption=None,
                plane=None,
                isosurface=None,
                isovalue=None,
                iso_alpha=None,
                iso_pos_color=None,
                iso_neg_color=None,
                iso_style=None,
                iso_source=None,
                iso_format=None,
                iso_stride=None,
                iso_dual=None,
                iso_normalize_volume=None,
                no_wrap=False,
                unwrap=False,
                index="-1",
                format=None,
                type_map=None,
                lammps_style=None,
                blender="fake_blender",
                backend="cycles",
            )
            captured_style: dict[str, object] = {}

            def _fake_run(cmd, *a, **kw):
                if "--" in cmd:
                    tail = cmd[cmd.index("--") + 1 :]
                    for i, tok in enumerate(tail):
                        if tok == "--style" and i + 1 < len(tail):
                            captured_style.update(json.loads(Path(tail[i + 1]).read_text(encoding="utf-8")))
                        elif tok == "--out" and i + 1 < len(tail):
                            Path(tail[i + 1]).write_bytes(b"PNG")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with mock.patch.object(cli, "find_blender_executable", return_value="fake_blender"), mock.patch.object(
                cli.subprocess, "run", side_effect=_fake_run
            ):
                rc = cli.cmd_render(args)
            self.assertEqual(rc, 0)
            self.assertEqual((captured_style.get("material") or {}).get("finish"), "clay")

    def test_02_hexagonal_mic_matches_pbc_mic_and_singular_guard(self) -> None:
        from atmos_studio.core.pbc import mic
        from atmos_studio.viewport3d import minimum_image_vector

        a = 10.0
        cell = np.array(
            [
                [a, 0.0, 0.0],
                [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0],
                [0.0, 0.0, 15.0],
            ],
            dtype=np.float64,
        )
        df = np.array([0.45, -0.45, 0.0], dtype=np.float64)
        dv = df @ cell
        got = minimum_image_vector(np.zeros(3), dv, cell, (True, True, True))
        expected = mic(dv, cell, (True, True, True))
        np.testing.assert_allclose(got, expected, atol=1e-9)
        self.assertLess(float(np.linalg.norm(got)), 6.0)

        # Singular periodic basis must not raise LinAlgError
        sing = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 5.0]])
        out = mic(np.array([0.3, 0.4, 0.5]), sing, (True, True, True))
        np.testing.assert_allclose(out, np.array([0.3, 0.4, 0.5]))

    def test_03_neb_profile_aligns_forces_by_uid_permutation(self) -> None:
        from atmos_studio.core.analysis import compute_neb_profile

        f0 = {
            "symbols": ["H", "O"],
            "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            "uids": [10, 20],
            "energy": 0.0,
            "forces": [[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
        # Same atoms, swapped row order AND matching swapped forces
        f1 = {
            "symbols": ["O", "H"],
            "positions": [[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            "uids": [20, 10],
            "energy": 0.5,
            "forces": [[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]],
        }
        f1_ordered = {
            "symbols": ["H", "O"],
            "positions": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            "uids": [10, 20],
            "energy": 0.5,
            "forces": [[-0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
        res_perm = compute_neb_profile([f0, f1])
        res_ord = compute_neb_profile([f0, f1_ordered])
        self.assertAlmostEqual(res_perm.forward_barrier, res_ord.forward_barrier, places=8)
        self.assertAlmostEqual(res_perm.reaction_energy, res_ord.reaction_energy, places=8)
        np.testing.assert_allclose(res_perm.curve_e, res_ord.curve_e, atol=1e-8)

    def test_04_convert_data_prefix_uses_lammps_format_without_double_remap(self) -> None:
        from atmos_studio import convert

        fake_atoms = mock.MagicMock()
        with mock.patch("ase.io.read", return_value=fake_atoms) as m_read, tempfile.TemporaryDirectory() as td:
            p = Path(td) / "data.electrolyte"
            p.write_text("", encoding="utf-8")
            convert.read_structure(p, type_map="1:Li,2:O")
            kwargs = m_read.call_args.kwargs
            self.assertEqual(kwargs.get("format"), "lammps-data")
            self.assertIn("Z_of_type", kwargs)
            fake_atoms.set_atomic_numbers.assert_not_called()

            m_read.reset_mock()
            p_cif = Path(td) / "data.cif"
            p_cif.write_text("", encoding="utf-8")
            convert.read_structure(p_cif)
            cif_kwargs = m_read.call_args.kwargs
            self.assertNotEqual(cif_kwargs.get("format"), "lammps-data")
            self.assertTrue(cif_kwargs.get("store_tags"))

    def test_05_measurements_single_atom_delta_uses_mic(self) -> None:
        from atmos_studio.core.measurements import compute_selection_measurement

        cell = np.diag([10.0, 10.0, 10.0])
        txt = compute_selection_measurement(
            symbols=["Pt"],
            positions=[[0.2, 5.0, 5.0]],
            selected_order=[0],
            cell_vecs=cell,
            pbc=(True, True, True),
            reference_positions=[[9.8, 5.0, 5.0]],
        )
        self.assertIn("Δr 0.400 Å", txt)

    def test_06_agent_client_rejects_untrusted_run_cli_raw_and_dangerous_flags(self) -> None:
        from atmos_studio.core.agent_client import parse_ai_response, validate_ai_actions_payload

        bad_json = json.dumps(
            {"reply": "hi", "actions": [{"action": "run_cli_raw", "argv": ["install-desktop"]}]}
        )
        _reply, acts = parse_ai_response(bad_json)
        self.assertEqual(acts, [])

        for bad_argv in (
            ["convert", "a.xyz", "-o", "b.json"],
            ["gui", "a.xyz"],
            ["install-mcp"],
            ["render", "a.xyz", "--blender", "evil.exe"],
            ["render", "a.xyz", "--blender=evil.exe"],
            ["render", "a.xyz", "--blend=evil.exe"],
            ["render", "a.xyz", "--bl", "evil.exe"],
            ["render", "a.xyz", "--python=evil.py"],
            ["render", "a.xyz", "--py=evil.py"],
        ):
            with self.assertRaises(ValueError):
                validate_ai_actions_payload([{"action": "run_cli_raw", "argv": bad_argv}])

        # atmos convert must translate to [] instead of discarding sibling valid actions
        mixed = json.dumps(
            {
                "reply": "ok",
                "cli": ["atmos convert a.vasp -o b.json"],
                "actions": [{"action": "set_display", "show_cell": False}],
            }
        )
        _r, mixed_acts = parse_ai_response(mixed)
        self.assertEqual(mixed_acts, [{"action": "set_display", "show_cell": False}])

        ok = validate_ai_actions_payload([{"action": "run_cli_raw", "argv": ["validate", "--strict", "s.json"]}])
        self.assertEqual(ok[0]["argv"], ["validate", "--strict", "s.json"])

    def test_07_agent_log_and_client_redact_api_keys(self) -> None:
        from atmos_studio.core.agent_client import _redact_err
        from atmos_studio.core.agent_log import append_agent_log, read_recent_agent_logs

        fake_sk = "sk" + "-" + "1234567890" + "abcdefghijklmnop"
        fake_ai = "AIza" + "SyDummyToken" + "1234567890abcdef"
        self.assertNotIn(fake_sk, _redact_err(f"err {fake_sk}"))
        self.assertNotIn(fake_ai, _redact_err(f"err {fake_ai}"))

        with tempfile.TemporaryDirectory() as td:
            append_agent_log("turn", {"error": f"bad {fake_sk}", "nested": [f"k={fake_ai}"]}, log_dir=Path(td))
            recs = read_recent_agent_logs(5, log_dir=Path(td))
            self.assertEqual(len(recs), 1)
            dump = json.dumps(recs[0])
            self.assertNotIn(fake_sk, dump)
            self.assertNotIn(fake_ai, dump)
            self.assertIn("[REDACTED_KEY]", dump)

    def test_08_packer_strict_density_none_scalars_and_next_uid(self) -> None:
        from atmos_studio.core.packer import pack_into_structure, pack_new_box

        for bad_rho in (0.0, -1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                pack_new_box([("H2O", 2)], density_g_cm3=bad_rho, use_packmol=False)

        slab = {
            "symbols": ["Pt", "Pt"],
            "positions": [[1.0, 1.0, 1.0], [3.0, 1.0, 1.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "uids": [5, 6],
            "next_uid": 50,
            "scalars": {"charge": [0.1, None], "magmom": [None, 1.2]},
        }
        res = pack_into_structure(slab, [("H2O", 1)], z_min=6.0, z_max=16.0, use_packmol=False)
        self.assertEqual(res.structure["scalars"]["charge"][:2], [0.1, None])
        self.assertEqual(res.structure["scalars"]["magmom"][:2], [None, 1.2])
        self.assertGreaterEqual(min(res.structure["uids"][2:]), 50)

    def test_09_edit_journal_pipeline_and_semantic_query(self) -> None:
        from atmos_studio.core.edit_journal import _drop_frame_bound_vectors
        from atmos_studio.core.pipeline import step_from_dict
        from atmos_studio.core.semantic_query import query_atoms

        d = {"forces": [[0, 0, 1]], "velocities": [[1, 0, 0]], "magmoms": [[0, 0, 2]], "initial_magmoms": [1.0]}
        _drop_frame_bound_vectors(d)
        self.assertNotIn("forces", d)
        self.assertNotIn("velocities", d)
        self.assertNotIn("magmoms", d)
        # Scalar 1D magmoms remain preserved
        self.assertEqual(d["initial_magmoms"], [1.0])

        with self.assertRaises(ValueError):
            step_from_dict({"id": "s1", "kind": "select", "enabled": "false", "params": {}})

        neutral = {
            "symbols": ["Cu", "Cu"],
            "positions": [[0.0, 0.0, 0.0], [5.0, 5.0, 5.0]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": None,
        }
        self.assertEqual(sorted(query_atoms(neutral, "frac_x > 0.2")), [1])

    def test_10_mcp_schema_has_boundary_and_core_exports_slab_builder(self) -> None:
        from atmos_studio import core
        from atmos_studio.core.agent_client import translate_cli_to_actions
        from atmos_studio.mcp_server import MCP_TOOLS

        inspect_tool = next(t for t in MCP_TOOLS if t["name"] == "atmos_inspect")
        self.assertIn("boundary", inspect_tool["inputSchema"]["properties"])
        self.assertIn("build_element_slab", core.__all__)
        acts = translate_cli_to_actions("atmos render x.vasp --unwrap")
        self.assertTrue(any(a.get("unwrap") is True for a in acts))

    def test_11_document_remove_layer_items_refreshes_dirty_flag(self) -> None:
        from atmos_studio.core.document import Document

        doc = Document()
        doc.set_structure(
            {
                "symbols": ["H", "H"],
                "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
                "pbc": [True, True, True],
                "has_cell": True,
            }
        )
        doc.mark_edits_saved() if hasattr(doc, "mark_edits_saved") else setattr(doc, "_saved_journal_snapshot", [])
        doc.set_layer_enabled("layer_2", False) if hasattr(doc, "set_layer_enabled") else (doc.disabled_layers.add("layer_2"), doc._refresh_dirty_flag())
        doc.add_pipeline_step("select", {"name": "top", "expr": "z >= 0"}, layer="layer_2")
        self.assertTrue(doc.dirty)
        n_ed, n_st = doc.remove_layer_items("layer_2")
        self.assertEqual((n_ed, n_st), (0, 1))
        self.assertNotIn("layer_2", doc.disabled_layers)
        self.assertFalse(doc.dirty)


class TestGlobalAuditNeighborAndLaunchFixes(unittest.TestCase):
    def test_find_neighbor_atoms_large_chunk_and_kdtree_agree(self) -> None:
        from atmos_studio.core.measurements import find_neighbor_atoms

        rng = np.random.default_rng(7)
        pos = rng.uniform(0.0, 15.0, size=(600, 3))
        seeds = set(range(0, 500))  # 600 * 500 = 300,000 > 250,000 triggers cKDTree path
        got = find_neighbor_atoms(pos, seeds, cutoff_a=2.0)
        # Brute force reference
        ref = {
            i
            for i in range(len(pos))
            if any(float(np.linalg.norm(pos[i] - pos[s])) <= 2.0 + 1e-6 for s in seeds)
        }
        self.assertEqual(got, ref)

    def test_windows_launch_provider_login_avoids_cmd_exe(self) -> None:
        from atmos_studio.core import agent_client

        prov = SimpleNamespace(installed=True, login_cmd=["mycli", "auth", "login & echo pwned"])
        with mock.patch.object(agent_client.sys, "platform", "win32"), mock.patch.object(
            agent_client.subprocess, "Popen"
        ) as m_popen:
            self.assertTrue(agent_client.launch_provider_login(prov))  # type: ignore[arg-type]
            args = m_popen.call_args.args[0]
            env = m_popen.call_args.kwargs["env"]
            self.assertEqual(args[0], "powershell.exe")
            self.assertNotIn("cmd.exe", " ".join(args).lower())
            self.assertEqual(env["ATMOS_LOGIN_EXE"], "mycli")
            self.assertEqual(json.loads(env["ATMOS_LOGIN_ARGS"]), ["auth", "login & echo pwned"])

    def test_polyhedra_kdtree_matches_chunked_fallback_triclinic_unwrapped(self) -> None:
        import builtins
        from atmos_studio.core.crystallography import analyze_polyhedra

        cell = np.array(
            [
                [9.0, 0.0, 0.0],
                [2.5, 8.2, 0.0],
                [1.1, 1.4, 9.5],
            ],
            dtype=np.float64,
        )
        # 2 Mn centers + 28 O ligands (>512 ligand*shifts so KD-tree runs) with unwrapped coordinates outside [0, 1)
        rng = np.random.default_rng(19)
        c_frac = np.array([[0.02, 0.98, 1.05], [1.45, -0.35, 0.50]])
        oct_offsets = np.array(
            [[2.0, 0, 0], [-2.0, 0, 0], [0, 2.0, 0], [0, -2.0, 0], [0, 0, 2.0], [0, 0, -2.0]],
            dtype=np.float64,
        )
        lig_carts = []
        for cf in c_frac:
            cc = cf @ cell
            for off in oct_offsets:
                # Randomly shift ligands by whole lattice vectors to force wrap recovery
                sh = rng.integers(-1, 2, size=3)
                lig_carts.append(cc + off + sh @ cell)
        # Add filler O ligands so len(lig) * len(shifts) > 512
        for _ in range(16):
            lig_carts.append(rng.uniform(-0.5, 1.5, size=3) @ cell)
        symbols = ["Mn", "Mn"] + ["O"] * len(lig_carts)
        positions = np.vstack([c_frac @ cell, np.asarray(lig_carts)])
        struct = {
            "symbols": symbols,
            "positions": positions.tolist(),
            "cell": cell.tolist(),
            "pbc": [True, True, True],
            "has_cell": True,
            "uids": list(range(len(symbols))),
        }
        res_tree = analyze_polyhedra(struct, center_elements=["Mn"], ligand_elements=["O"], polyhedra_cfg={"cutoff": 2.4})
        real_import = builtins.__import__

        def _no_scipy(name, *a, **kw):
            if name.startswith("scipy"):
                raise ImportError("blocked for fallback parity test")
            return real_import(name, *a, **kw)

        with mock.patch("builtins.__import__", side_effect=_no_scipy):
            res_fb = analyze_polyhedra(struct, center_elements=["Mn"], ligand_elements=["O"], polyhedra_cfg={"cutoff": 2.4})
        self.assertEqual(len(res_tree), len(res_fb))
        self.assertGreaterEqual(len(res_tree), 2)
        for pt, pf in zip(res_tree, res_fb):
            self.assertEqual(pt.center_uid, pf.center_uid)
            self.assertEqual(pt.ligand_indices, pf.ligand_indices)
            self.assertEqual(pt.ligand_image_shifts, pf.ligand_image_shifts)
            np.testing.assert_allclose(pt.ligand_vectors, pf.ligand_vectors, atol=1e-9)

    def test_viewport3d_vector_occlusion_kdtree_matches_fallback(self) -> None:
        import builtins
        from atmos_studio.viewport3d import ViewportScene

        rng = np.random.default_rng(3)
        n = 72
        pos = rng.uniform(0.0, 12.0, size=(n, 3))
        vecs = rng.normal(0.0, 1.0, size=(n, 3))
        struct = {
            "symbols": ["Cu"] * n,
            "positions": pos.tolist(),
            "cell": [[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [0.0, 0.0, 14.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "vectors": {"forces": vecs.tolist()},
        }
        style = {
            "schema_version": "1.0",
            "vectors": {"enabled": True, "mode": "forces", "scale": 1.2, "anchor": "tail"},
        }
        vp = ViewportScene.from_neutral_dict(struct, style)
        img_tree = np.asarray(vp.render_image(200, 200, 200, 200))
        real_import = builtins.__import__

        def _no_scipy(name, *a, **kw):
            if name.startswith("scipy"):
                raise ImportError("blocked for fallback parity test")
            return real_import(name, *a, **kw)

        with mock.patch("builtins.__import__", side_effect=_no_scipy):
            img_fb = np.asarray(vp.render_image(200, 200, 200, 200))
        np.testing.assert_array_equal(img_tree, img_fb)


if __name__ == "__main__":
    unittest.main()
