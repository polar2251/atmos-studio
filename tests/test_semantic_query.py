"""Unit tests for chemical & geometric semantic structure queries and Grill-Me proposals."""

from __future__ import annotations

import unittest

from atmos_studio.core.semantic_query import (
    analyze_structure_semantics,
    build_guided_proposals,
    compute_coordination_numbers,
    query_atoms,
)


def _make_mn_oxide_with_defect() -> dict:
    """Two Mn sites: Mn0 has 6 O neighbors (octahedral), Mn1 has 5 O neighbors (oxygen vacancy)."""
    d = 1.95
    symbols = ["Mn", "O", "O", "O", "O", "O", "O", "Mn", "O", "O", "O", "O", "O"]
    positions = [
        [0.0, 0.0, 0.0],
        [d, 0.0, 0.0],
        [-d, 0.0, 0.0],
        [0.0, d, 0.0],
        [0.0, -d, 0.0],
        [0.0, 0.0, d],
        [0.0, 0.0, -d],
        [8.0, 0.0, 0.0],
        [8.0 + d, 0.0, 0.0],
        [8.0 - d, 0.0, 0.0],
        [8.0, d, 0.0],
        [8.0, -d, 0.0],
        [8.0, 0.0, d],
    ]
    forces = [[0.0, 0.0, 0.0]] * len(symbols)
    forces[7] = [0.0, 0.0, 0.45]
    return {
        "symbols": symbols,
        "positions": positions,
        "forces": forces,
        "cell": [[16.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 12.0]],
        "pbc": [True, True, True],
        "has_cell": True,
    }


def _make_pt_co_slab() -> dict:
    """Simple 3-layer Pt slab with adsorbed CO on top."""
    symbols: list[str] = []
    positions: list[list[float]] = []
    for layer_i, z in enumerate((0.0, 2.3, 4.6)):
        for ix in range(2):
            for iy in range(2):
                symbols.append("Pt")
                positions.append([ix * 2.8, iy * 2.8, z])
    symbols.extend(["C", "O"])
    positions.extend([[0.0, 0.0, 6.45], [0.0, 0.0, 7.60]])
    return {
        "symbols": symbols,
        "positions": positions,
        "cell": [[5.6, 0.0, 0.0], [0.0, 5.6, 0.0], [0.0, 0.0, 20.0]],
        "pbc": [True, True, True],
        "has_cell": True,
    }


class TestSemanticQuery(unittest.TestCase):
    def test_cn_and_boolean_defect_queries(self) -> None:
        oxide = _make_mn_oxide_with_defect()
        cn_res = compute_coordination_numbers(oxide)
        cns = cn_res["cn"]
        self.assertEqual(cns[0], 6)
        self.assertEqual(cns[7], 5)

        under = query_atoms(oxide, "elem=Mn & cn<6")
        self.assertEqual(under, [7])
        octa = query_atoms(oxide, "elem=Mn & cn=6")
        self.assertEqual(octa, [0])
        high_f = query_atoms(oxide, "force>0.2")
        self.assertEqual(high_f, [7])
        near_defect = query_atoms(oxide, "within(elem=Mn & cn<6, 2.2) & elem=O")
        self.assertEqual(near_defect, [8, 9, 10, 11, 12])
        # Multi-element within() comma disambiguation & unwrapped/primitive PBC CN
        multi_within = query_atoms(oxide, "within(elem=Mn,O, 2.2)")
        self.assertEqual(len(multi_within), len(oxide["symbols"]))
        with self.assertRaises(ValueError):
            query_atoms(oxide, "within(all, nan)")
        with self.assertRaises(ValueError):
            query_atoms(oxide, "elem=Mn |")
        with self.assertRaises(ValueError):
            query_atoms(oxide, "!" * 50 + "all")

        # 1-atom primitive FCC Cu cell must compute CN=12 across periodic self-images
        a = 3.60
        fcc_prim = {
            "symbols": ["Cu"],
            "positions": [[0.0, 0.0, 0.0]],
            "cell": [[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        self.assertEqual(compute_coordination_numbers(fcc_prim)["cn"], [12])

        # Tie-breaking for mode_cn must prefer highest CN regardless of atom order
        reordered = dict(oxide)
        reordered["symbols"] = oxide["symbols"][7:] + oxide["symbols"][:7]
        reordered["positions"] = oxide["positions"][7:] + oxide["positions"][:7]
        self.assertEqual(compute_coordination_numbers(reordered)["mode_cn"]["Mn"], 6)
        self.assertEqual(compute_coordination_numbers(reordered)["defect_indices"], [0])

        negated = query_atoms(oxide, "!(elem=O)")
        self.assertEqual(negated, [0, 7])

    def test_slab_top_layers_and_adsorbate_findings(self) -> None:
        slab = _make_pt_co_slab()
        top3 = query_atoms(slab, "top_layers=3")
        self.assertGreaterEqual(len(top3), 6)
        ads = query_atoms(slab, "adsorbate")
        self.assertEqual(ads, [12, 13])
        shell = query_atoms(slab, "within(adsorbate, 2.6) & elem=Pt")
        self.assertIn(8, shell)

        sem = analyze_structure_semantics(slab)
        self.assertEqual(sem["sys_class"], "slab_adsorbate")
        self.assertTrue(len(sem["findings"]) >= 1)

    def test_guided_proposals_honor_profile_and_learned_preferences(self) -> None:
        oxide = _make_mn_oxide_with_defect()
        sem = analyze_structure_semantics(oxide)
        self.assertTrue(any("under-coordinated" in f["title"].lower() or "defect" in f["id"] for f in sem["findings"]))

        # Default profile recommends publication white
        cards_pub = build_guided_proposals(oxide, semantics=sem, profile={"target_journal": "JACS"})
        self.assertEqual(len(cards_pub), 3)
        style_card_pub = cards_pub[1]
        rec_pub = next(o for o in style_card_pub["options"] if o.get("recommended"))
        self.assertEqual(rec_pub["id"], "journal_white")

        # Learned dark preference flips recommendation to studio_dark when backdrop=Auto
        prof_dark_learned = {
            "preferred_backdrop": "Auto",
            "learned_stats": {"backdrop": {"Dark": 4, "White": 1}},
        }
        cards_dark = build_guided_proposals(oxide, semantics=sem, profile=prof_dark_learned)
        rec_dark = next(o for o in cards_dark[1]["options"] if o.get("recommended"))
        self.assertEqual(rec_dark["id"], "studio_dark")

    def test_periodic_volumetric_slab_has_no_false_defects_and_prioritizes_adsorbate(self) -> None:
        from pathlib import Path
        from atmos_studio.convert import read_structure_frames

        cube_path = (
            Path(__file__).resolve().parent.parent
            / "examples"
            / "dilab_specimens"
            / "04_co_pt111_chgdiff"
            / "04_co_pt111_chgdiff.cube"
        )
        if not cube_path.is_file():
            self.skipTest("04_co_pt111_chgdiff.cube specimen not present")
        neutral = read_structure_frames(cube_path)[0]
        sem = analyze_structure_semantics(neutral)
        # Inferred lateral PBC gives exact bulk CN=12 and zero false-positive flat-surface defects
        self.assertEqual(sem["mode_cn"].get("Pt"), 12)
        self.assertEqual(sem["summary_tokens"].get("undercoordinated_count"), 0)
        findings = sem["findings"]
        self.assertTrue(findings)
        self.assertEqual(findings[0]["id"], "adsorbate_active_site")
        self.assertTrue(findings[0]["recommended"])
        # Default publication actions must not inject neon atom light halos
        for f in findings:
            for act in f.get("actions", []):
                self.assertNotEqual(act.get("action"), "set_light_source")
        # Top-layers finding includes slab layers + adsorbate, not just 2 adsorbate atoms
        top_f = next((f for f in findings if f["id"] == "surface_top_layers"), None)
        self.assertIsNotNone(top_f)
        self.assertGreaterEqual(len(top_f["indices"]), 20)

    def test_single_atom_catalyst_flake_recommends_active_metal_center_not_edge_carbons(self) -> None:
        from pathlib import Path
        from atmos_studio.convert import read_structure_frames

        sac_path = (
            Path(__file__).resolve().parent.parent
            / "examples"
            / "dilab_specimens"
            / "03_con4_graphene_sac"
            / "03_con4_graphene_sac.extxyz"
        )
        if not sac_path.is_file():
            self.skipTest("03_con4_graphene_sac.extxyz specimen not present")
        neutral = read_structure_frames(sac_path)[0]
        sem = analyze_structure_semantics(neutral)
        # Finite graphene edge carbons must NOT be flagged as crystal defects
        self.assertEqual(sem["summary_tokens"].get("undercoordinated_count"), 0)
        findings = sem["findings"]
        self.assertTrue(findings)
        self.assertEqual(findings[0]["id"], "active_metal_center")
        self.assertTrue(findings[0]["recommended"])
        self.assertIn("CoN4", findings[0]["title"])
        self.assertEqual(len(findings[0]["indices"]), 5)  # 1 Co + 4 N

        # Korean profile localizes Findings, Guide Me options, and prompt_hint end-to-end
        ko_cards = build_guided_proposals(neutral, profile={"language": "ko"})
        self.assertIn("활성 금속 중심 CoN4", ko_cards[0]["options"][0]["label"])
        self.assertIn("강조", ko_cards[0]["options"][0]["prompt_hint"])
        self.assertIn("논문용 흰 배경", ko_cards[1]["options"][0]["label"])
        self.assertIn("단일 고품질 뷰", ko_cards[2]["options"][0]["label"])

    def test_disordered_3d_md_box_does_not_flag_alkali_defects_or_fake_surface_layers(self) -> None:
        from pathlib import Path
        from atmos_studio.convert import read_structure_frames

        md_path = (
            Path(__file__).resolve().parent.parent
            / "examples"
            / "dilab_specimens"
            / "02_lips_synthesis_md"
            / "02_lips_synthesis_md.extxyz"
        )
        if not md_path.is_file():
            self.skipTest("02_lips_synthesis_md.extxyz specimen not present")
        neutral = read_structure_frames(md_path)[0]
        sem = analyze_structure_semantics(neutral)
        # Mobile alkali Li ions & disordered 3D MD box must NOT produce fake CN<18 defects or 4-atom surface slices
        self.assertEqual(sem["summary_tokens"].get("undercoordinated_count"), 0)
        finding_ids = [f["id"] for f in sem["findings"]]
        self.assertNotIn("undercoordinated_defects", finding_ids)
        self.assertNotIn("surface_top_layers", finding_ids)

    def test_magmom_query_scalar_and_vector_shapes(self) -> None:
        base = {
            "symbols": ["Fe", "Fe", "O", "O"],
            "positions": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
        }
        # Collinear (N,) scalars: |m| > 0.5 -> Fe0 (+2.2), Fe1 (-1.8)
        self.assertEqual(query_atoms({**base, "magmoms": [2.2, -1.8, 0.1, 0.0]}, "magmom>0.5"), [0, 1])
        # Promoted collinear (N, 3) [0, 0, m]: the old flatten read [0, 0, 2.2, 0] and returned [2]
        promoted = [[0.0, 0.0, 2.2], [0.0, 0.0, -1.8], [0.0, 0.0, 0.1], [0.0, 0.0, 0.0]]
        self.assertEqual(query_atoms({**base, "magmoms": promoted}, "magmom>0.5"), [0, 1])
        # Non-collinear (N, 3): ||(0.3, 0.4, 0)|| = 0.5 is not > 0.5; ||(0.6, 0, 0.8)|| = 1.0
        noncol = [[0.3, 0.4, 0.0], [0.6, 0.0, 0.8], [0.0, 0.0, 0.0], [0.0, 0.7, 0.0]]
        self.assertEqual(query_atoms({**base, "magmoms": noncol}, "magmom>0.5"), [1, 3])
        # Fallback to vectors.magmoms when top-level magmoms is absent
        self.assertEqual(query_atoms({**base, "vectors": {"magmoms": noncol}}, "magmom>0.5"), [1, 3])
        # Wrong-length arrays select nothing instead of misreading rows
        self.assertEqual(query_atoms({**base, "magmoms": [[0.0, 0.0, 2.0]]}, "magmom>0.5"), [])


if __name__ == "__main__":
    unittest.main()
