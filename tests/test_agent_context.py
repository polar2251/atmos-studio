"""Studio Agent 2.0 token-diet: compact scene state, vision gating, cache-stable prompt."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

import atmos_studio.core as core
from atmos_studio.core import agent_context as ac

PROFILE_BLOCK = (
    "USER RESEARCH PROFILE & MEMORY (honor unless overridden by current prompt):\n"
    "- Research topic: Li-rich cathode oxygen redox\n"
    "- Preferred backdrop: White"
)


def default_scene_summary() -> dict:
    """Factory-default ``build_ai_scene_summary()`` payload for a loaded 24-atom Li2MnO3 cell."""
    return {
        "loaded": True,
        "summary": "Li2MnO3 · 24 atoms · C2/m",
        "atom_count": 24,
        "element_counts": {"Li": 8, "Mn": 4, "O": 12},
        "unique_site_labels": [],
        "selected_atoms": {"count": 0, "indices": []},
        "geometry": {"z_range": [0.0, 4.952]},
        "semantics": {
            "system_class": "bulk",
            "summary": {
                "sys_class": "bulk",
                "mode_cn": 6,
                "undercoordinated_count": 0,
                "adsorbate_count": 0,
                "z_layers": 6,
                "top_finding": "Octahedral Mn-O6 framework",
            },
            "findings": ["Octahedral Mn-O6 framework"],
        },
        "research_profile_block": PROFILE_BLOCK,
        "annotations": [],
        "has_forces": False,
        "has_magmoms": False,
        "vector_keys": [],
        "volumetric": None,
        "isosurfaces": {
            "enabled": False,
            "isovalue": 0.02,
            "dual": False,
            "pos_color": "#E0A030",
            "neg_color": "#3060C0",
            "alpha": 0.45,
            "style": "translucent",
            "stride": 1,
            "transparent_shadow": True,
            "two_sided": True,
            "source": "total",
            "normalize_volume": False,
        },
        "bond_cutoffs": {},
        "display": {
            "style": "default",
            "atom_style": "Van der Waals",
            "texture": "Studio",
            "palette": "jmol",
            "scale": 1.0,
            "bonds": "style",
            "bond_color": "style",
            "show_atoms": True,
            "show_cell": True,
            "show_axes": True,
            "show_cell_vectors": False,
            "show_polyhedra": False,
            "poly_alpha_pct": 36,
            "show_scale_bar": True,
            "show_hbonds": False,
            "show_labels": False,
            "show_legend": False,
            "z_depth_fade": False,
            "slice_mode": "none",
            "slice_depth_pct": 100,
            "z_colormap": "none",
            "color_by": {"column": "none", "cmap": "cividis", "scope": "all", "global_range": True, "vmin": "", "vmax": ""},
            "depth_fog": False,
            "vectors": "none",
            "vector_scale": 1.0,
            "vector_normalization": "median",
            "vector_anchor": "tail",
            "vector_colormap": "none",
            "vector_color": "auto",
            "vector_min_norm": 0.001,
            "vector_max_len": 3.5,
            "vector_shaft_radius": "auto",
            "vector_head_radius": "auto",
            "vector_head_fraction": 0.28,
            "backdrop": "Dark",
            "save_bg": "Transparent",
        },
        "light_sources": {"indices": [], "power": 1.0, "halo": 1.0, "color": "auto"},
        "dof": {"enabled": False, "focus_offset": 0.0, "blur_pct": 50, "focus_atoms": []},
        "camera": {"preset": "iso", "crop_z": "none", "camera_type": "ORTHO", "ortho_scale": 9.812, "bookmarks": [], "wrap": True},
        "render": {"resolution": [1400, 1400], "samples": 64},
    }


def _json_len(obj: dict) -> int:
    return len(json.dumps(obj, ensure_ascii=False))


class CompactSceneStateTests(unittest.TestCase):
    def test_default_state_drops_factory_defaults_and_shrinks(self) -> None:
        full = default_scene_summary()
        compact = ac.compact_scene_state(full)
        self.assertEqual(
            set(compact),
            {"summary", "atom_count", "element_counts", "geometry", "semantics"},
        )
        self.assertEqual(compact["atom_count"], 24)
        self.assertEqual(compact["element_counts"], {"Li": 8, "Mn": 4, "O": 12})
        self.assertEqual(compact["semantics"]["system_class"], "bulk")
        self.assertEqual(compact["semantics"]["findings"], ["Octahedral Mn-O6 framework"])
        # duplicate sys_class / top_finding tokens are folded away, real counts survive
        self.assertNotIn("sys_class", compact["semantics"]["summary"])
        self.assertNotIn("top_finding", compact["semantics"]["summary"])
        self.assertEqual(compact["semantics"]["summary"]["mode_cn"], 6)
        self.assertNotIn("research_profile_block", compact)

        reduction = 1.0 - _json_len(compact) / _json_len(full)
        self.assertGreaterEqual(reduction, 0.55, msg=f"reduction only {reduction:.1%}")
        # input is not mutated
        self.assertEqual(full, default_scene_summary())

    def test_non_default_overrides_and_facts_are_retained(self) -> None:
        scene = default_scene_summary()
        scene["display"].update(
            {
                "atom_style": "Ball and Stick",
                "show_cell": False,
                "show_polyhedra": True,
                "poly_alpha_pct": 50,
                "backdrop": "White",
                "vectors": "forces",
                "vector_colormap": "teal_burgundy",
                "slice_mode": "z",
                "slice_depth_pct": 40,
                "color_by": {**scene["display"]["color_by"], "column": "charge"},
            }
        )
        scene["selected_atoms"] = {"count": 2, "indices": [3, 7]}
        scene["unique_site_labels"] = ["Li_4h", "Mn_4g"]
        scene["annotations"] = [{"kind": "distance", "indices": [3, 7]}]
        scene["has_forces"] = True
        scene["vector_keys"] = ["forces"]
        scene["bond_cutoffs"] = {"Mn-O": 2.3}
        scene["volumetric"] = {"shape": [48, 48, 48], "kind": "chgcar"}
        scene["lattice_planes"] = [{"hkl": [1, 1, 0], "offset": 1.0}]
        scene["symmetry"] = {"space_group": "C2/m (12)", "orbits": 4}
        scene["polyhedra"] = {"centers": ["Mn"], "ligands": ["O"]}
        scene["dof"] = {"enabled": True, "focus_offset": 0.0, "blur_pct": 70, "focus_atoms": [3]}
        scene["light_sources"] = {"indices": [3], "power": 1.0, "halo": 1.5, "color": "auto"}
        scene["isosurfaces"] = {**scene["isosurfaces"], "enabled": True, "isovalue": 0.015, "dual": True}
        scene["camera"] = {**scene["camera"], "preset": "c", "bookmarks": [1]}
        scene["render"] = {"resolution": [1400, 1400], "samples": 256}

        c = ac.compact_scene_state(scene)
        self.assertEqual(
            c["display"],
            {
                "atom_style": "Ball and Stick",
                "show_cell": False,
                "show_polyhedra": True,
                "poly_alpha_pct": 50,
                "slice_mode": "z",
                "slice_depth_pct": 40,
                "color_by": {"column": "charge"},
                "vectors": "forces",
                "vector_colormap": "teal_burgundy",
                "backdrop": "White",
            },
        )
        self.assertEqual(c["selected_atoms"], {"count": 2, "indices": [3, 7]})
        self.assertEqual(c["unique_site_labels"], ["Li_4h", "Mn_4g"])
        self.assertEqual(c["annotations"], scene["annotations"])
        self.assertTrue(c["has_forces"])
        self.assertEqual(c["vector_keys"], ["forces"])
        self.assertEqual(c["bond_cutoffs"], {"Mn-O": 2.3})
        self.assertEqual(c["volumetric"], scene["volumetric"])
        self.assertEqual(c["lattice_planes"], scene["lattice_planes"])
        self.assertEqual(c["symmetry"], scene["symmetry"])
        self.assertEqual(c["polyhedra"], scene["polyhedra"])
        self.assertEqual(c["dof"], {"enabled": True, "blur_pct": 70, "focus_atoms": [3]})
        self.assertEqual(c["light_sources"], {"indices": [3], "halo": 1.5})
        self.assertEqual(c["isosurfaces"]["enabled"], True)
        self.assertEqual(c["isosurfaces"]["isovalue"], 0.015)
        self.assertTrue(c["isosurfaces"]["dual"])
        self.assertNotIn("stride", c["isosurfaces"])
        self.assertEqual(c["camera"], {"preset": "c", "bookmarks": [1]})
        self.assertEqual(c["render"], {"samples": 256})
        self.assertNotIn("has_magmoms", c)

    def test_inert_parameters_of_disabled_features_are_omitted(self) -> None:
        scene = default_scene_summary()
        scene["display"].update({"vector_scale": 2.0, "slice_depth_pct": 30, "poly_alpha_pct": 80, "bonds": "none", "bond_color": "single"})
        scene["dof"]["blur_pct"] = 90
        scene["isosurfaces"]["isovalue"] = 0.5
        scene["light_sources"]["power"] = 2.5
        c = ac.compact_scene_state(scene)
        self.assertEqual(c["display"], {"bonds": "none"})
        for key in ("dof", "isosurfaces", "light_sources", "camera", "render"):
            self.assertNotIn(key, c)

    def test_geometry_uses_explicit_zero_based_atom_refs(self) -> None:
        scene = default_scene_summary()
        scene["geometry"] = {
            "z_range": [0.0, 12.1],
            "adsorbate_indices": [36, 37],
            "adsorbate_elements": ["C", "O"],
            "substrate_top_z": 9.2,
            "nearest_adsorbate_substrate_contacts": [
                {"adsorbate": "C37", "adsorbate_idx": 36, "substrate": "Pt28", "substrate_idx": 27, "distance_A": 1.852}
            ],
            "adsorbate_internal_bonds": [
                {"pair": "C37-O38", "indices": [36, 37], "distance_A": 1.152, "tilt_from_z_deg": 2.4}
            ],
        }
        geom = ac.compact_scene_state(scene)["geometry"]
        self.assertEqual(geom["ads_sub_contacts"], [{"pair": "C[36]-Pt[27]", "d": 1.852}])
        self.assertEqual(geom["ads_bonds"], [{"pair": "C[36]-O[37]", "d": 1.152, "tilt_z": 2.4}])
        self.assertEqual(geom["adsorbate_indices"], [36, 37])
        self.assertEqual(geom["substrate_top_z"], 9.2)

    def test_unloaded_scene_keeps_loaded_flag(self) -> None:
        c = ac.compact_scene_state({"loaded": False, "atom_count": 0, "element_counts": {}})
        self.assertEqual(c, {"loaded": False, "atom_count": 0})
        self.assertEqual(ac.compact_scene_state({}), {})

    def test_malformed_and_nonfinite_inputs_stay_safe(self) -> None:
        self.assertEqual(ac.compact_scene_state(None), {})
        self.assertEqual(ac.compact_scene_state(["bad"]), {})  # type: ignore[arg-type]
        messy = {
            "atom_count": 2,
            "selected_atoms": {"count": "bad", "indices": [0, 1]},
            "display": {"vectors": None, "slice_mode": None, "color_by": None, "scale": float("nan")},
            "geometry": {
                "nearest_adsorbate_substrate_contacts": ({"adsorbate": "C1", "substrate": "Pt2", "distance_A": 1.9},),
                "adsorbate_internal_bonds": ({"pair": "C1-O2", "indices": 0, "distance_A": 1.15},),
            },
            "semantics": {"findings": "Single string finding"},
            "dof": "not-a-dict",
            "extra_nan": float("inf"),
        }
        c = ac.compact_scene_state(messy)
        self.assertEqual(c["selected_atoms"]["count"], 2)
        self.assertEqual(c["semantics"]["findings"], ["Single string finding"])
        self.assertNotIn("dof", c)
        self.assertNotIn("vectors", c.get("display", {}))
        self.assertNotIn("slice_mode", c.get("display", {}))
        self.assertNotIn("color_by", c.get("display", {}))
        self.assertNotIn("ads_sub_contacts", c.get("geometry", {}))
        # Must serialize cleanly with allow_nan=False
        prompt = ac.build_compact_studio_prompt("hi", messy, history=["bad", ("user", "ok")])  # type: ignore[list-item]
        self.assertIn("USER: ok", prompt)


class VisionGatingTests(unittest.TestCase):
    COMMAND_PROMPTS = (
        "Mn 원자 선택해줘",
        "(111) 면으로 4층 슬랩 자르고 진공 15 Å 추가",
        "(110) 격자면 추가하고 [001]로 정렬해줘",
        "선택한 원자 5개 투명도 30%",
        "Hide cell and turn on polyhedra",
        "Align along [110] and add (001) plane",
        "Substitute atom 3 with Fe",
        "Look down [001]",
        "Configure the slab supercell 2x2x1",
        "그림자 꺼줘",
        "Hide the reference axes",
        "배경 흰색으로",
        "Ball-and-stick 스타일로 바꿔줘",
    )
    VISUAL_PROMPTS = (
        "논문용으로 예쁘게 다듬어줘",
        "지금 구도 어때?",
        "CO가 Pt에 가려져서 잘 안 보여",
        "흡착물이 안보여요",
        "좀 더 예뻐지게 다듬어줘",
        "고급스러운 느낌으로",
        "Make it publication-ready",
        "Polish this figure for a journal",
        "Critique the current framing",
        "Match the style of my reference image",
        "The adsorbate is occluded by the slab",
        "Does it look good?",
    )

    def test_auto_mode_skips_deterministic_commands(self) -> None:
        for msg in self.COMMAND_PROMPTS:
            with self.subTest(msg=msg):
                self.assertFalse(ac.needs_visual_snapshot(msg))

    def test_auto_mode_captures_visual_requests(self) -> None:
        for msg in self.VISUAL_PROMPTS:
            with self.subTest(msg=msg):
                self.assertTrue(ac.needs_visual_snapshot(msg, mode="auto"))

    def test_ref_image_and_auto_director_force_capture_in_auto_mode(self) -> None:
        self.assertTrue(ac.needs_visual_snapshot("Mn 원자 선택해줘", has_ref_image=True))
        self.assertTrue(ac.needs_visual_snapshot("Hide cell", auto_director=True))

    def test_always_and_off_modes_are_unconditional(self) -> None:
        self.assertEqual(ac.VISION_MODES, ("auto", "always", "off"))
        self.assertTrue(ac.needs_visual_snapshot("Hide cell", mode="always"))
        self.assertTrue(ac.needs_visual_snapshot("Hide cell", mode=" ALWAYS "))
        self.assertFalse(ac.needs_visual_snapshot("Polish the figure", mode="off"))
        self.assertFalse(ac.needs_visual_snapshot("Polish the figure", mode="off", has_ref_image=True, auto_director=True))
        with self.assertRaises(ValueError):
            ac.needs_visual_snapshot("Hide cell", mode="sometimes")


class CompactPromptTests(unittest.TestCase):
    def test_static_prefix_is_byte_identical_across_turns(self) -> None:
        scene_a = default_scene_summary()
        scene_b = default_scene_summary()
        scene_b.update({"atom_count": 37, "element_counts": {"Pt": 36, "C": 1}, "selected_atoms": {"count": 1, "indices": [36]}})
        p1 = ac.build_compact_studio_prompt("Mn 원자 선택해줘", scene_a)
        p2 = ac.build_compact_studio_prompt(
            "Align along [110]", scene_b, history=[("user", "hi"), ("assistant", "hello")], profile_block="PROFILE X"
        )
        p3 = core.build_ai_prompt("Hide cell", scene_a)
        for prompt in (p1, p2, p3):
            self.assertTrue(prompt.startswith(ac.STUDIO_AGENT_STATIC_PREFIX + "\n"))
        self.assertIn("Minimal-diff: change ONLY what was asked", ac.STUDIO_AGENT_STATIC_PREFIX)
        for action in (
            "edit_structure",
            "set_lattice_planes",
            "align_view",
            "select_atoms",
            "set_display",
            "set_polyhedra",
            "set_bonds_style",
            "set_element_colors",
            "set_opacity",
            "set_material",
            "set_light_source",
            "set_dof",
            "set_camera",
            "set_annotations",
            "set_isosurface",
            "set_lighting",
            "set_render_settings",
            "propose_choices",
            "director_done",
            "update_profile",
            "compose_panels",
            "step_trajectory",
            "load_sample",
            "undo",
            "redo",
        ):
            self.assertIn(action, ac.STUDIO_AGENT_STATIC_PREFIX)

    def test_prompt_layout_profile_history_and_request(self) -> None:
        history = [("user", f"msg {i}") for i in range(8)] + [("assistant", "x" * 1000)]
        prompt = ac.build_compact_studio_prompt("Hide cell", default_scene_summary(), history=history)
        self.assertIn(PROFILE_BLOCK, prompt)
        self.assertEqual(prompt.count("USER RESEARCH PROFILE & MEMORY"), 1)
        self.assertNotIn("research_profile_block", prompt)
        self.assertNotIn("msg 2", prompt)
        self.assertIn("USER: msg 7", prompt)
        assistant_line = next(line for line in prompt.splitlines() if line.startswith("ASSISTANT: "))
        self.assertLessEqual(len(assistant_line), len("ASSISTANT: ") + 240)
        self.assertLess(prompt.index("STATE (non-defaults only):"), prompt.index("RECENT CONVERSATION:"))
        self.assertLess(prompt.index("RECENT CONVERSATION:"), prompt.index("USER REQUEST: Hide cell"))
        state_line = prompt.split("STATE (non-defaults only):\n", 1)[1].split("\n", 1)[0]
        self.assertEqual(json.loads(state_line), ac.compact_scene_state(default_scene_summary()))
        self.assertNotIn(", ", state_line)
        # explicit profile_block wins over the one embedded in the scene
        p2 = ac.build_compact_studio_prompt("Hide cell", default_scene_summary(), profile_block="CUSTOM PROFILE")
        self.assertIn("CUSTOM PROFILE", p2)
        self.assertNotIn(PROFILE_BLOCK, p2)

    def test_typical_command_turn_stays_under_budget(self) -> None:
        scene = default_scene_summary()
        scene["selected_atoms"] = {"count": 4, "indices": [8, 9, 10, 11]}
        prompt = core.build_ai_prompt("선택한 원자 5개 투명도 30%", scene, history=[("user", "Mn 원자 선택해줘"), ("assistant", "Mn 4개 선택했습니다.")])
        text_tokens = ac.estimate_prompt_tokens(prompt)
        self.assertLess(text_tokens, 950, msg=f"compact command turn estimated at {text_tokens} tokens")
        full_tokens = ac.estimate_prompt_tokens(
            core.build_ai_prompt("선택한 원자 5개 투명도 30%", scene, history=[("user", "Mn 원자 선택해줘")], compact=False)
        )
        self.assertLess(text_tokens, full_tokens)

    def test_full_skill_prompt_still_available(self) -> None:
        scene = default_scene_summary()
        prompt = core.build_ai_prompt("Highlight Li_4h blue", scene, profile_block="EXPLICIT PROFILE", compact=False)
        self.assertIn("Domain Publication Recipes", prompt)
        self.assertIn("CURRENT STUDIO STATE (JSON):", prompt)
        self.assertIn('"show_scale_bar": true', prompt)
        self.assertIn("EXPLICIT PROFILE", prompt)
        self.assertNotIn("research_profile_block", prompt)
        self.assertFalse(prompt.startswith(ac.STUDIO_AGENT_STATIC_PREFIX))

    def test_legacy_call_signature_is_compact_by_default(self) -> None:
        prompt = core.build_ai_prompt(
            "Highlight Li_4h blue",
            {"atom_count": 4, "unique_site_labels": ["Li_4h"]},
            history=[("user", "Hello"), ("assistant", "Hi")],
        )
        self.assertTrue(prompt.startswith(ac.STUDIO_AGENT_STATIC_PREFIX))
        for needle in ("Highlight Li_4h blue", "Li_4h", "USER: Hello", "Domain Publication Recipes"):
            self.assertIn(needle, prompt)


class TokenEstimateTests(unittest.TestCase):
    def test_ascii_cjk_and_image_estimates(self) -> None:
        self.assertEqual(ac.estimate_prompt_tokens(""), 0)
        self.assertEqual(ac.estimate_prompt_tokens("abcd" * 10), 10)
        self.assertEqual(ac.estimate_prompt_tokens("가나다라"), 4)
        self.assertEqual(ac.estimate_prompt_tokens("Å±"), 1)
        self.assertGreater(ac.estimate_prompt_tokens("선택한 원자"), ac.estimate_prompt_tokens("sel atoms"))
        base = ac.estimate_prompt_tokens("hello world")
        self.assertEqual(ac.estimate_prompt_tokens("hello world", has_image=True) - base, 280)
        self.assertEqual(ac.estimate_prompt_tokens("hello world", has_image=True, image_long_edge=1024) - base, 1120)
        self.assertEqual(ac.estimate_prompt_tokens("hello world", has_image=True, image_long_edge=64) - base, 70)
        self.assertEqual(ac.estimate_prompt_tokens("hello world", image_long_edge=1024), base)

    def test_static_prefix_budget(self) -> None:
        self.assertLessEqual(ac.estimate_prompt_tokens(ac.STUDIO_AGENT_STATIC_PREFIX), 760)
        self.assertIn("fade_selected", ac.STUDIO_AGENT_STATIC_PREFIX)
        self.assertIn("compose_panels{source,n_panels,grid}", ac.STUDIO_AGENT_STATIC_PREFIX)
        self.assertEqual(ac.estimate_prompt_tokens("hello", has_image=True, image_long_edge=float("nan")), ac.estimate_prompt_tokens("hello", has_image=True, image_long_edge=512))  # type: ignore[arg-type]


class ActionDiffSummaryTests(unittest.TestCase):
    def test_representative_batches(self) -> None:
        self.assertEqual(
            ac.summarize_action_diff(
                [
                    {"action": "set_lattice_planes", "planes": [{"hkl": [0, 0, 1]}, {"hkl": [1, 1, 0]}], "replace": False},
                    {"action": "align_view", "hkl": [1, 1, 0]},
                    {"action": "set_display", "atom_style": "Ball and Stick"},
                ]
            ),
            "+2 planes (001),(110) · align ⊥(110) · ball-and-stick",
        )
        self.assertEqual(
            ac.summarize_action_diff(
                [{"action": "edit_structure", "ops": [{"kind": "cleave_surface", "params": {}}, {"kind": "add_vacuum", "params": {}}]}]
            ),
            "L1 edit: cleave_surface + add_vacuum",
        )
        self.assertEqual(ac.summarize_action_diff([{"action": "align_view", "uvw": [1, 1, 0]}]), "align [110]")
        self.assertEqual(ac.summarize_action_diff([{"action": "set_display", "show_cell": False, "show_polyhedra": True}]), "cell off polyhedra on")
        self.assertEqual(ac.summarize_action_diff([{"action": "select_atoms", "mode": "query", "query": "elem=Mn & cn<6"}]), "select 'elem=Mn & cn<6'")
        self.assertEqual(ac.summarize_action_diff([{"action": "select_atoms", "mode": "elements", "elements": ["Mn"]}]), "select Mn")
        self.assertEqual(ac.summarize_action_diff([{"action": "select_atoms", "mode": "clear"}]), "selection clear")
        self.assertEqual(ac.summarize_action_diff([{"action": "set_opacity", "opacity": 0.3}]), "opacity 30%")
        self.assertEqual(ac.summarize_action_diff([{"action": "set_lattice_planes", "clear": True}]), "clear planes")

    def test_empty_unknown_and_overflow(self) -> None:
        self.assertEqual(ac.summarize_action_diff([]), "no changes")
        self.assertEqual(ac.summarize_action_diff([{"foo": 1}, "junk"]), "no changes")  # type: ignore[list-item]
        self.assertEqual(ac.summarize_action_diff([{"action": "render_high_res"}]), "render high res")
        long_batch = [{"action": "set_lattice_planes", "planes": [{"hkl": [i, 1, 0]}]} for i in range(1, 30)]
        line = ac.summarize_action_diff(long_batch)
        self.assertLessEqual(len(line), 96)
        self.assertTrue(line.endswith("…"))
        self.assertLessEqual(len(ac.summarize_action_diff(long_batch, max_chars=40)), 40)

    def test_malformed_and_variant_action_summaries(self) -> None:
        self.assertEqual(ac.summarize_action_diff(123), "no changes")  # type: ignore[arg-type]
        self.assertEqual(ac.summarize_action_diff([{"action": "set_opacity", "opacity": float("inf")}]), "opacity")
        self.assertEqual(ac.summarize_action_diff([{"action": "set_opacity", "opacity": 30}]), "opacity 30%")
        self.assertEqual(ac.summarize_action_diff([{"action": "select_atoms", "mode": "elements", "elements": "Mn"}]), "select Mn")
        self.assertEqual(ac.summarize_action_diff([{"action": "select_atoms", "indices": 3}]), "select")
        self.assertEqual(ac.summarize_action_diff([{"action": "set_element_colors", "colors": ["#FF0000"]}]), "color selection")
        self.assertEqual(ac.summarize_action_diff([{"action": "edit_structure", "kind": "add_atom", "params": {}}]), "L1 edit: add_atom")
        self.assertEqual(ac.summarize_action_diff([{"action": "cleave_surface", "hkl": [1, 1, 1]}]), "L1 edit: cleave_surface")
        self.assertEqual(ac.summarize_action_diff([{"action": "set_annotations", "annotations": [{"kind": "distance"}]}]), "+1 annotation (distance)")
        self.assertEqual(ac.summarize_action_diff([{"action": "set_annotations"}]), "annotations")
        self.assertEqual(ac.summarize_action_diff([{"action": "set_lattice_planes", "planes": []}]), "planes")
        self.assertEqual(ac.summarize_action_diff([{"action": "cli", "cmd": "atmos render --plane 1,1,0"}]), "cli render")
        self.assertEqual(ac.summarize_action_diff([{"action": "run_cli_raw", "argv": ["validate", "s.json"]}]), "cli validate")


class IsolationTests(unittest.TestCase):
    def test_agent_context_imports_no_heavy_dependencies(self) -> None:
        module_path = Path(ac.__file__).resolve()
        code = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('agent_context_isolated', {str(module_path)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "bad = ('PySide6', 'ase', 'spglib', 'scipy', 'PIL', 'bpy', 'tkinter', 'numpy', 'atmos_studio')\n"
            "hits = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in bad)]\n"
            "assert not hits, hits\n"
            "assert mod.compact_scene_state({'atom_count': 1}) == {'atom_count': 1}\n"
            "print('AGENT_CONTEXT_PURE_OK')"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("AGENT_CONTEXT_PURE_OK", proc.stdout)

    def test_public_exports(self) -> None:
        for name in ac.__all__:
            self.assertIn(name, core.__all__)
            self.assertIs(getattr(core, name), getattr(ac, name))


if __name__ == "__main__":
    unittest.main()
