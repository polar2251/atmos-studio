"""Tests for PBC-aware homonuclear dimer detection, multi-order bonds, capsules, CLI, MCP, and Qt GUI."""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from atmos_studio.core.dimers import (
    build_capsule_mesh,
    build_dimer_render_data,
    detect_dimers,
    expand_multi_order_bond_segments,
    merge_dimers_spec,
    normalize_dimers_config,
    parse_dimers_spec,
)
from atmos_studio.core.look import run_look
from atmos_studio.core.patch import apply_patch_expressions
from atmos_studio.core.schema import SchemaValidationError, validate_style_dict
from atmos_studio.core.semantic_query import analyze_structure_semantics, query_atoms
from atmos_studio.mcp_server import MCP_TOOLS, _tool_atmos_look, _tool_atmos_render
from atmos_studio.viewport3d import ViewportScene

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_cathode_with_dimers() -> dict:
    """Create a synthetic delithiated oxide cathode cell with peroxide (1.44 A), trapped O2 (1.22 A), and normal O."""
    return {
        "symbols": ["Mn", "O", "O", "O", "O", "O", "O", "O", "O", "O", "Li"],
        "positions": [
            [4.0, 4.0, 4.0],     # 0: Mn center
            [4.0, 4.0, 5.9],     # 1: apical O
            [4.0, 4.0, 2.1],     # 2: apical O
            [5.9, 4.0, 4.0],     # 3: equatorial O
            [2.1, 4.0, 4.0],     # 4: equatorial O
            [4.0, 5.9, 4.0],     # 5: equatorial O
            [4.0, 2.1, 4.0],     # 6: equatorial O
            [6.4, 5.8, 5.4],     # 7: peroxide O (1.44 A to 8)
            [7.84, 5.8, 5.4],    # 8: peroxide O
            [1.3, 6.2, 5.2],     # 9: trapped O2? pair with 10 -> wait 10 is Li
            [1.2, 1.5, 4.0],     # 10: Li
        ],
        "has_cell": True,
        "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        "pbc": [True, True, True],
    }


class TestDimerCore(unittest.TestCase):
    def test_detect_oxygen_species_and_pbc(self) -> None:
        syms = ["O", "O", "O", "O", "O", "O", "O", "O"]
        pos = [
            [1.0, 1.0, 1.0], [2.44, 1.0, 1.0],   # 0,1: peroxide 1.44 A
            [4.5, 1.0, 1.0], [5.82, 1.0, 1.0],   # 2,3: superoxide 1.32 A (gap 2.06 A)
            [7.5, 1.0, 1.0], [8.72, 1.0, 1.0],   # 4,5: trapped_O2 1.22 A (gap 1.68 A, PBC 2.28 A)
            [0.2, 5.0, 5.0], [8.8, 5.0, 5.0],    # 6,7: PBC-wrapped 1.40 A peroxide
        ]
        cell = [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]

        hits = detect_dimers(syms, pos, element="O", min_dist=0.85, cutoff=1.65, cell=cell, pbc=[True, True, True])
        self.assertEqual(len(hits), 4)
        by_pair = {(h["i"], h["j"]): h for h in hits}
        self.assertEqual(by_pair[(4, 5)]["species"], "trapped_O2")
        self.assertEqual(by_pair[(4, 5)]["order_auto"], 2)
        self.assertEqual(by_pair[(2, 3)]["species"], "superoxide")
        self.assertEqual(by_pair[(2, 3)]["order_auto"], 2)
        self.assertEqual(by_pair[(0, 1)]["species"], "peroxide")
        self.assertEqual(by_pair[(0, 1)]["order_auto"], 1)
        self.assertTrue(by_pair[(6, 7)]["is_pbc"])
        self.assertAlmostEqual(by_pair[(6, 7)]["distance_A"], 1.40, places=3)

        # Normal lattice O at 2.60 A must not be detected.
        far_hits = detect_dimers(["O", "O"], [[0.0, 0.0, 0.0], [2.6, 0.0, 0.0]], cell=cell, pbc=[True, True, True])
        self.assertEqual(far_hits, [])

    def test_detect_sulfur_and_ghost_dedup(self) -> None:
        syms = ["S", "S", "S", "S"]
        pos = [[0.0, 0.0, 0.0], [2.05, 0.0, 0.0], [5.0, 0.0, 0.0], [7.05, 0.0, 0.0]]
        hits = detect_dimers(syms, pos, element="S", min_dist=1.5, cutoff=2.3, ghost_start_index=2)
        self.assertEqual([(h["i"], h["j"]) for h in hits], [(0, 1)])
        self.assertEqual(hits[0]["species"], "S-S_dimer")

        # Real-ghost cross pairs must never form dimers in core detection or semantic queries.
        g_struct = {
            "symbols": ["O", "O", "O"],
            "positions": [[4.0, 4.0, 4.0], [5.2, 4.0, 4.0], [6.4, 4.0, 4.0]],
            "ghost_start_index": 1,
            "has_cell": False,
        }
        self.assertEqual(detect_dimers(g_struct["symbols"], g_struct["positions"], ghost_start_index=1), [])
        self.assertEqual(query_atoms(g_struct, "dimer(O, 1.65)"), [])
        sem_g = analyze_structure_semantics(g_struct)
        self.assertEqual(sem_g["summary_tokens"]["o_o_dimer_count"], 0)

    def test_hexagonal_skewed_cell_27_image_mic(self) -> None:
        # Layered oxide hexagonal cell (a=b=2.85 A, gamma=120 deg): true MIC=1.267 A, naive round=1.680 A.
        import math

        a = 2.85
        cell = np.array(
            [
                [a, 0.0, 0.0],
                [-0.5 * a, 0.5 * math.sqrt(3.0) * a, 0.0],
                [0.0, 0.0, 14.0],
            ],
            dtype=np.float64,
        )
        p0 = np.array([0.0, 0.0, 7.0])
        p1 = p0 + np.array([-0.5, 0.15, 0.0]) @ cell
        hits = detect_dimers(["O", "O"], [p0, p1], element="O", min_dist=0.85, cutoff=1.65, cell=cell, pbc=[True, True, True])
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0]["distance_A"], 1.267, places=2)
        self.assertTrue(hits[0]["is_pbc"])

    def test_merge_dimers_spec_resets_stale_window_and_rejects_bad_hex(self) -> None:
        base_s = {"enabled": True, "element": "S", "min_dist": 1.8, "cutoff": 2.3}
        m1 = merge_dimers_spec(base_s, "O:1.65")
        assert m1 is not None
        self.assertEqual(m1["element"], "O")
        self.assertEqual(m1["min_dist"], 0.85)
        self.assertEqual(m1["cutoff"], 1.65)
        m2 = merge_dimers_spec(base_s, "O")
        assert m2 is not None
        self.assertEqual((m2["min_dist"], m2["cutoff"]), (0.85, 1.65))
        with self.assertRaises(ValueError):
            normalize_dimers_config({"envelope_color": "not-hex"})

    def test_parse_dimers_spec_and_validation(self) -> None:
        self.assertEqual(parse_dimers_spec("none"), {"enabled": False})
        self.assertEqual(parse_dimers_spec("O"), {"enabled": True, "element": "O"})
        self.assertEqual(parse_dimers_spec("O:1.65:2"), {"enabled": True, "element": "O", "cutoff": 1.65, "bond_order": 2})
        self.assertEqual(
            parse_dimers_spec("O:0.9..1.65:auto"),
            {"enabled": True, "element": "O", "min_dist": 0.9, "cutoff": 1.65, "bond_order": "auto"},
        )
        with self.assertRaises(ValueError):
            parse_dimers_spec("O:1.65:4")
        with self.assertRaises(ValueError):
            parse_dimers_spec("123:1.5")
        with self.assertRaises(ValueError):
            normalize_dimers_config({"enabled": True, "min_dist": 2.0, "cutoff": 1.5})

    def test_expand_multi_order_bond_segments(self) -> None:
        s1 = expand_multi_order_bond_segments([0, 0, 0], [1.44, 0, 0], 0.12, 1)
        s2 = expand_multi_order_bond_segments([0, 0, 0], [1.44, 0, 0], 0.12, 2)
        s3 = expand_multi_order_bond_segments([0, 0, 0], [0, 0, 1.44], 0.12, 3)  # z-aligned degeneracy guard
        self.assertEqual(len(s1), 1)
        self.assertEqual(len(s2), 2)
        self.assertEqual(len(s3), 3)
        # Double-bond offset must be orthogonal to bond axis and symmetric.
        off_vec = s2[1][0] - s2[0][0]
        self.assertAlmostEqual(float(np.dot(off_vec, np.array([1.0, 0.0, 0.0]))), 0.0, places=6)
        self.assertGreater(float(np.linalg.norm(off_vec)), 0.15)
        # z-aligned triple bond must remain orthogonal and finite.
        off_z = s3[2][0] - s3[0][0]
        self.assertTrue(np.all(np.isfinite(off_z)))
        self.assertAlmostEqual(float(off_z[2]), 0.0, places=6)
        self.assertGreater(float(np.linalg.norm(off_z)), 0.2)

    def test_capsule_mesh_normals_and_outward_winding(self) -> None:
        cap = build_capsule_mesh([0.0, 0.0, 0.0], [1.44, 0.0, 0.0], 0.74, color="#D97706", alpha=0.28)
        verts = cap["vertices"]
        faces = cap["faces"]
        norms = cap["normals"]
        self.assertTrue(np.all(np.isfinite(verts)))
        self.assertTrue(np.all(np.isfinite(norms)))
        n_lens = np.linalg.norm(norms, axis=1)
        np.testing.assert_allclose(n_lens, 1.0, atol=1e-6)
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        tri_n = np.cross(v1 - v0, v2 - v0)
        avg_n = norms[faces[:, 0]] + norms[faces[:, 1]] + norms[faces[:, 2]]
        dots = np.einsum("ij,ij->i", tri_n, avg_n)
        self.assertTrue(np.all(dots > 0.0), "All capsule triangles must have outward CCW winding")
        self.assertTrue(cap["transparent_shadow"])
        self.assertFalse(cap["two_sided"])

    def test_pbc_pair_skipped_for_rendering(self) -> None:
        syms = ["O", "O"]
        pos = np.array([[0.2, 5.0, 5.0], [8.8, 5.0, 5.0]], dtype=np.float64)
        cell = np.diag([10.0, 10.0, 10.0])
        data = build_dimer_render_data(syms, pos, [0.66, 0.66], {"enabled": True}, cell=cell, pbc=(True, True, True))
        self.assertTrue(data["enabled"])
        self.assertEqual(len(data["pairs"]), 1)
        self.assertEqual(len(data["render_pairs"]), 0)
        self.assertEqual(len(data["bond_specs"]), 0)
        self.assertEqual(len(data["capsules"]), 0)


class TestSemanticsSchemaAndPatch(unittest.TestCase):
    def test_query_atoms_and_semantics_finding(self) -> None:
        struct = _make_cathode_with_dimers()
        self.assertEqual(query_atoms(struct, "dimer(O, 1.65)"), [7, 8])
        self.assertEqual(query_atoms(struct, "dimer"), [7, 8])
        self.assertEqual(query_atoms(struct, "elem=O & !dimer(O, 1.65)"), [1, 2, 3, 4, 5, 6, 9])
        near = query_atoms(struct, "within(dimer(O, 1.65), 2.5)")
        self.assertIn(7, near)
        self.assertIn(8, near)

        sem = analyze_structure_semantics(struct, language="ko")
        self.assertEqual(sem["summary_tokens"]["o_o_dimer_count"], 1)
        self.assertEqual(sem["findings"][0]["id"], "o_o_dimers")
        self.assertTrue(sem["findings"][0]["recommended"])
        self.assertEqual(sem["findings"][0]["actions"][0]["action"], "set_dimers")

    def test_schema_validation_and_patch(self) -> None:
        style = validate_style_dict(
            {
                "schema_version": "1.0",
                "bonds": {"enabled": False, "pair_orders": {"O-O": 2}},
                "dimers": {
                    "enabled": True,
                    "element": "O",
                    "cutoff": 1.65,
                    "bond_order": 2,
                    "envelope": True,
                    "envelope_alpha": 0.30,
                },
            }
        )
        self.assertEqual(style["dimers"]["bond_order"], 2)
        with self.assertRaises(SchemaValidationError):
            validate_style_dict({"schema_version": "1.0", "dimers": {"bond_order": 5}})
        with self.assertRaises(SchemaValidationError):
            validate_style_dict({"schema_version": "1.0", "dimers": {"enabled": True, "min_dist": 2.0, "cutoff": 1.5}})

        patch_res = apply_patch_expressions(
            ["dimers_enabled=true", "dimers.bond_order=auto", "dimers_cutoff=1.70"],
            style={"schema_version": "1.0"},
        )
        patched = patch_res["style"]
        self.assertTrue(patched["dimers"]["enabled"])
        self.assertEqual(patched["dimers"]["bond_order"], "auto")
        self.assertAlmostEqual(patched["dimers"]["cutoff"], 1.70, places=3)


class TestRenderersMcpAndBudgets(unittest.TestCase):
    def test_viewport_bonds_off_dimers_on_and_source_unmutated(self) -> None:
        struct = _make_cathode_with_dimers()
        struct_orig = copy.deepcopy(struct)
        style = validate_style_dict(
            {
                "schema_version": "1.0",
                "bonds": {"enabled": False, "mode": "none"},
                "isosurfaces": {"enabled": False},
                "dimers": {
                    "enabled": True,
                    "element": "O",
                    "cutoff": 1.65,
                    "bond_order": 2,
                    "bond_color": "#B45309",
                    "atom_color": "#D97706",
                    "envelope": True,
                    "show_distance": True,
                },
            }
        )
        vp = ViewportScene.from_neutral_dict(struct, style=style, show_cell=True)
        self.assertEqual(struct, struct_orig, "Source structure dict must not be mutated")
        self.assertEqual(len(vp.bond_i), 0)
        self.assertEqual(len(vp.dimer_bonds), 1)
        self.assertEqual(len(vp.isosurfaces), 1, "Capsule must render even when volumetric isosurfaces are disabled")
        self.assertEqual(vp.colors[7], "#D97706")
        self.assertEqual(vp.colors[8], "#D97706")
        self.assertEqual(len(vp.annotations), 1)

        p0, _p1, _bi, _bj, _rads, cols_a, cols_b, _st = vp._get_bond_instances()
        self.assertEqual(len(p0), 2, "Double bond dimer must expand to 2 parallel segments")
        self.assertEqual(cols_a, ["#B45309", "#B45309"])
        self.assertEqual(cols_b, ["#B45309", "#B45309"])
        self.assertTrue(len(vp._get_bond_instances_f32()[0]) == 2)
        img = vp.render_image(256, 256, 256, 256, interactive=False)
        self.assertEqual(img.size, (256, 256))

    def test_mcp_and_skill_budgets_and_dimers_wiring(self) -> None:
        raw_tools = json.dumps(MCP_TOOLS, separators=(",", ":"))
        self.assertEqual(len(MCP_TOOLS), 8)
        self.assertLess(len(raw_tools) / 4.0, 1350.0, f"MCP_TOOLS too large: {len(raw_tools) / 4.0:.1f} tok")

        s1 = (_REPO_ROOT / "atmos_studio" / "skills" / "atmos" / "SKILL.md").read_bytes()
        s2 = (_REPO_ROOT / "skills" / "atmos" / "SKILL.md").read_bytes()
        self.assertEqual(s1, s2, "SKILL.md copies must be byte-identical")
        self.assertLessEqual(len(s1), 5120, f"SKILL.md exceeded 5120 B: {len(s1)}")

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "cathode.json"
            out_png = td_p / "out.png"
            saved_style = td_p / "s.style.json"
            src.write_text(json.dumps(_make_cathode_with_dimers()), encoding="utf-8")

            res = run_look(src, out_png=td_p / "look.png", dimers="O:1.65:2", save_style=saved_style, size=320)
            self.assertTrue(Path(res["image"]).is_file())
            st = json.loads(saved_style.read_text(encoding="utf-8"))
            self.assertTrue(st["dimers"]["enabled"])
            self.assertEqual(st["dimers"]["bond_order"], 2)

            look_out = _tool_atmos_look({"path": str(src), "dimers": "O:1.65:2", "size": 256})
            self.assertEqual(look_out[0]["type"], "image")

            with mock.patch("atmos_studio.mcp_server._get_warm_render_worker") as m_worker:
                m_worker.return_value.render_blocking.return_value = {"status": "ok"}
                _tool_atmos_render({"path": str(src), "out": str(out_png), "dimers": "O:1.65:auto"})
                self.assertEqual(m_worker.return_value.render_blocking.call_args.kwargs["dimers"], "O:1.65:auto")

            with self.assertRaises(ValueError):
                _tool_atmos_render({"path": str(src), "out": str(out_png), "dimers": "O:1.65:9"})

    def test_scene_builder_addon_import_and_stale_guard(self) -> None:
        # Verify scene_builder imports dimers cleanly with mocked bpy and guards stale cache.
        import importlib.util

        fake_mat = types.SimpleNamespace(
            name="mat_dimer_bond_B45309_1000", get=lambda *_a, **_k: None
        )
        fake_bpy = types.SimpleNamespace(
            data=types.SimpleNamespace(materials=[fake_mat]),
            types=types.SimpleNamespace(
                Object=object,
                Material=object,
                Mesh=object,
                Scene=object,
                Camera=object,
                Collection=object,
            ),
        )
        fake_mathutils = types.SimpleNamespace(Matrix=object, Quaternion=object, Vector=object)
        sb_path = _REPO_ROOT / "atmos_studio" / "scene_builder.py"
        spec = importlib.util.spec_from_file_location("_test_sb_dimer_flat", sb_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(
            sys.modules, {"bpy": fake_bpy, "mathutils": fake_mathutils}
        ):
            spec.loader.exec_module(mod)
            self.assertTrue(callable(mod.build_dimer_render_data))
            self.assertTrue(callable(mod.expand_multi_order_bond_segments))
            self.assertFalse(
                mod._update_scene_materials_in_place(
                    types.SimpleNamespace(), {"dimers": {"enabled": False}}
                )
            )
            self.assertFalse(
                mod._update_scene_materials_in_place(
                    types.SimpleNamespace(), {"dimers": {"enabled": True}}
                )
            )


class TestQtGuiDimers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            raise unittest.SkipTest("PySide6 not installed")
        cls._app = QApplication.instance() or QApplication(sys.argv)

    def test_gui_dimers_toggle_undo_reset_and_style_export(self) -> None:
        import time

        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            with tempfile.TemporaryDirectory() as td:
                src = Path(td) / "cathode.json"
                src.write_text(json.dumps(_make_cathode_with_dimers()), encoding="utf-8")
                win.open_path(str(src))
                deadline = time.monotonic() + 8.0
                while win._structure_cache is None and time.monotonic() < deadline:
                    self._app.processEvents()
                    time.sleep(0.02)
                self.assertIsNotNone(win._structure_cache)
                self.assertFalse(win.chk_dimers.isChecked())
                win.chk_dimers.setChecked(True)
                win.entry_dimer_element.setText("O")
                win.spin_dimer_cutoff.setValue(1.70)
                idx_dbl = win.combo_dimer_order.findData(2)
                win.combo_dimer_order.setCurrentIndex(idx_dbl)
                win.chk_dimer_distance.setChecked(True)
                self._app.processEvents()

                st = win._resolve_style_dict()
                self.assertTrue(st["dimers"]["enabled"])
                self.assertEqual(st["dimers"]["bond_order"], 2)
                self.assertAlmostEqual(st["dimers"]["cutoff"], 1.70, places=2)
                self.assertTrue(st["dimers"]["show_distance"])

                # Low cutoff <= 0.85 must auto-clamp min_dist instead of crashing rebuild.
                win.spin_dimer_cutoff.setValue(0.50)
                self._app.processEvents()
                st_low = win._resolve_style_dict()
                self.assertLess(st_low["dimers"]["min_dist"], st_low["dimers"]["cutoff"])
                win.spin_dimer_cutoff.setValue(1.70)
                self._app.processEvents()

                # Agent set_dimers rejects invalid specs before mutating _ai_style_overrides.
                from atmos_studio.core.agent_client import validate_ai_actions_payload

                with self.assertRaises(ValueError):
                    validate_ai_actions_payload([{"action": "set_dimers", "enabled": True, "bond_order": 4}])
                with self.assertRaises(ValueError):
                    win.apply_ai_actions([{"action": "set_dimers", "enabled": False, "bond_order": 4}])
                self.assertNotIn("bond_order", win._ai_style_overrides.get("dimers", {}))

                # Valid set_dimers updates UI & overrides cleanly, and undo reverts it.
                win.apply_ai_actions([{"action": "set_dimers", "enabled": True, "bond_order": 3}])
                self._app.processEvents()
                self.assertEqual(win.combo_dimer_order.currentData(), 3)

                win.undo()
                self._app.processEvents()
                self.assertNotEqual(win.combo_dimer_order.currentData(), 3)
                win.redo()
                self._app.processEvents()
                self.assertEqual(win.combo_dimer_order.currentData(), 3)
                self.assertTrue(win.chk_dimers.isChecked())

                # Verify corrupt dimer_cutoff in undo snapshot falls back instead of crashing.
                snap = win._capture_undo_state()
                snap["dimer_cutoff"] = None
                win._apply_undo_state(snap)

                # Verify explicit style without dimers resets all dimer controls.
                win._apply_loaded_style_state({"schema_version": "1.0"}, is_explicit_style=True)
                self.assertFalse(win.chk_dimers.isChecked())
                self.assertEqual(win.combo_dimer_order.currentData(), "auto")
                self.assertFalse(win._loaded_style_had_dimers)

                # Verify non-empty bool bond_order is rejected and element is normalized.
                win._apply_dimers_ui_dict({"element": "fe", "bond_order": True, "enabled": True})
                self.assertEqual(win.entry_dimer_element.text(), "Fe")
                self.assertEqual(win.combo_dimer_order.currentData(), "auto")

                win.reset_scene()
                self.assertFalse(win.chk_dimers.isChecked())
                self.assertEqual(win.combo_dimer_order.currentData(), "auto")
                self.assertTrue(win.chk_dimer_envelope.isChecked())
                self.assertFalse(win.chk_dimer_distance.isChecked())
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
