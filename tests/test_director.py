"""Offscreen Qt & core tests for AI-Led Auto-Director, Grill-Me Proposal Cards, Ref Img, Findings & Research Profile UI."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from atmos_studio.core.agent_client import AiProviderInfo
from atmos_studio.core.director import (
    MAX_DIRECTOR_ROUNDS,
    compose_side_by_side_comparison,
    parse_director_actions,
)
from atmos_studio.core.profile import load_research_profile
from atmos_studio.qt_gui.window import AtomicStudioQtWindow

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _wait_until(pred, timeout_s: float = 5.0) -> bool:
    app = _ensure_qapp()
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    return bool(pred())


class TestDirectorAndAgentUi(unittest.TestCase):
    def test_director_core_side_by_side_and_parser(self) -> None:
        with tempfile.TemporaryDirectory(prefix="atmos_dir_") as td:
            p1 = Path(td) / "ref.png"
            p2 = Path(td) / "cur.png"
            out = Path(td) / "cmp.png"
            Image.new("RGB", (200, 150), (240, 240, 240)).save(p1)
            Image.new("RGB", (200, 150), (20, 25, 35)).save(p2)
            saved = compose_side_by_side_comparison(p1, p2, out)
            self.assertTrue(saved.is_file())
            with Image.open(saved) as im:
                self.assertGreater(im.width, 400)

        parsed = parse_director_actions(
            [
                {"action": "set_display", "backdrop": "White"},
                {"action": "director_done", "summary": "Clean contrast"},
                {
                    "action": "propose_choices",
                    "question": "Pick style",
                    "options": [{"label": "White", "recommended": True}, {"label": "Dark"}],
                },
            ]
        )
        self.assertEqual(len(parsed["exec_actions"]), 1)
        self.assertTrue(parsed["done"])
        self.assertEqual(parsed["done_summary"], "Clean contrast")
        self.assertIsNotNone(parsed["proposal_card"])
        self.assertEqual(len(parsed["proposal_card"]["options"]), 2)

    def test_gui_findings_grill_me_profile_dialog_and_autodirector_loop(self) -> None:
        _ensure_qapp()
        co_path = EXAMPLES_DIR / "co_on_pt111.vasp"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win.show()
            win.open_path(str(co_path))
            self.assertTrue(_wait_until(lambda: win._structure_cache is not None, timeout_s=8.0))

            # 1. Proactive Structure Findings card populated locally (0 tokens)
            self.assertFalse(win.ai_findings_card.isHidden())
            self.assertGreaterEqual(len(win._ai_finding_buttons), 1)
            win._ai_finding_buttons[0].click()
            self.assertGreater(len(win._selected_atoms), 0)

            # 2. Semantic query action & dict atom_style_overrides inside apply_ai_actions
            win.apply_ai_actions([{"action": "select_atoms", "mode": "query", "query": "elem=C | elem=O"}])
            self.assertEqual(len(win._selected_atoms), 2)
            win.apply_ai_actions(
                [
                    {
                        "action": "set_display",
                        "atom_style_overrides": {"0": "ball-and-stick", "1": "licorice"},
                        "atom_color_overrides": {"0": "#1e7a56"},
                    }
                ]
            )
            self.assertEqual(win._custom_atom_styles.get(0), "ball_stick")
            self.assertEqual(win._custom_atom_styles.get(1), "licorice")
            self.assertEqual(win._custom_atom_colors.get(0), "#1E7A56")

            # 3. Guide Me local fallback interactive Grill-Me proposal card inside Agent tab
            win._start_guided_grill_me(prefer_ai=False)
            self.assertFalse(win.ai_proposal_card.isHidden())
            self.assertGreaterEqual(len(win._proposal_option_buttons), 1)
            # Step through all 3 recommended choices in 3 clicks
            for _ in range(3):
                if not win.ai_proposal_card.isHidden():
                    win._on_proposal_accept_recommended()
            self.assertTrue(win.ai_proposal_card.isHidden())

            # 4. Research Profile modal form saves with strict cap & resets learned stats ONLY on Save
            with tempfile.TemporaryDirectory(prefix="atmos_prof_ui_") as td:
                prof_file = Path(td) / "profile.json"
                from atmos_studio.core.profile import record_preference_event, MAX_PROFILE_PROMPT_CHARS, format_profile_prompt_block
                from PySide6.QtWidgets import QLineEdit, QPlainTextEdit, QPushButton

                record_preference_event({"backdrop": "Dark", "texture": "Chalk"}, target_path=prof_file)
                record_preference_event({"backdrop": "Dark", "texture": "Chalk"}, target_path=prof_file)
                dlg, collect_fn, reset_fn = win._build_research_profile_dialog(profile_path=prof_file)
                ed_topic = dlg.findChild(QLineEdit)
                self.assertIsNotNone(ed_topic)
                ed_topic.setText("Battery Cathodes " * 30)
                for pte in dlg.findChildren(QPlainTextEdit):
                    pte.setPlainText("Keep white publication backdrop and crisp polyhedra " * 30)
                collected = collect_fn()
                self.assertLessEqual(len(collected["research_topic"]), 120)
                self.assertLessEqual(len(collected["preferred_style_notes"]), 240)
                self.assertLessEqual(len(collected["custom_instructions"]), 300)
                self.assertLessEqual(len(format_profile_prompt_block(collected)), MAX_PROFILE_PROMPT_CHARS)
                # Reset Learned + Cancel must NOT wipe file on disk
                reset_fn()
                dlg.reject()
                still_on_disk = load_research_profile(global_path=prof_file)
                self.assertEqual(still_on_disk["learned_stats"]["backdrop"].get("Dark"), 2)
                # Re-open, Reset Learned + Save Profile DOES persist
                dlg2, _c2, reset_fn2 = win._build_research_profile_dialog(profile_path=prof_file)
                reset_fn2()
                save_btn = next(b for b in dlg2.findChildren(QPushButton) if b.text() == "Save Profile")
                save_btn.click()
                saved_disk = load_research_profile(global_path=prof_file)
                self.assertEqual(saved_disk["learned_stats"]["backdrop"], {})

            # 5. Mocked Auto-Director 2-round loop with early director_done + single-step Undo + Ref Img
            fake_prov = AiProviderInfo(
                id="gemini",
                label="Google Gemini",
                executable=None,
                installed=True,
                authenticated=True,
                auth_detail="Mock Ready",
                supports_image=True,
                available_models=["gemini-2.5-flash"],
                default_model="gemini-2.5-flash",
            )
            win._ai_providers = [fake_prov]
            win.combo_ai_provider.blockSignals(True)
            win.combo_ai_provider.clear()
            win.combo_ai_provider.addItem("Google Gemini · Ready", "gemini")
            win.combo_ai_provider.setCurrentIndex(0)
            win.combo_ai_provider.blockSignals(False)
            win._on_ai_provider_changed()

            calls: list[dict] = []

            def _fake_turn(prov, prompt, image_path=None, cwd=None, model=None, cancel_event=None):
                calls.append({"prompt": prompt, "image_path": image_path})
                if len(calls) == 1:
                    return (
                        "Switched to White publication backdrop.",
                        [{"action": "set_display", "backdrop": "White", "texture": "Chalk"}],
                        "",
                    )
                return (
                    "Verified crisp contrast.",
                    [{"action": "director_done", "summary": "Publication white verified"}],
                    "",
                )

            with tempfile.TemporaryDirectory(prefix="atmos_ref_") as td:
                ref_png = Path(td) / "target_ref.png"
                Image.new("RGB", (180, 140), (255, 255, 255)).save(ref_png)
                win._set_ai_ref_image(str(ref_png))
                self.assertFalse(win.ai_ref_img_frame.isHidden())

                hist_before = len(win._history)
                orig_backdrop = win.combo_backdrop.currentText()
                with mock.patch("atmos_studio.qt_gui.window.run_agent_turn", side_effect=_fake_turn, create=True):
                    with mock.patch("atmos_studio.qt_gui.agent_controller.run_agent_turn", side_effect=_fake_turn):
                        win.chk_ai_split_compare.setChecked(False)
                        win.chk_ai_auto_director.setChecked(True)
                        win.send_ai_message("Clone this reference figure style")
                        self.assertTrue(_wait_until(lambda: not win._ai_busy and len(calls) == 2, timeout_s=6.0))

                self.assertEqual(len(calls), 2)
                self.assertLessEqual(len(calls), MAX_DIRECTOR_ROUNDS)
                self.assertEqual(win.combo_backdrop.currentText(), "White")
                # Side-by-side image was stitched and passed
                self.assertTrue(calls[0]["image_path"] and "ai_ref_compare" in calls[0]["image_path"])
                # Single-step Undo restores original backdrop cleanly
                self.assertEqual(len(win._history), hist_before + 1)
                win.undo()
                self.assertEqual(win.combo_backdrop.currentText(), orig_backdrop)

            # 6. AI-emitted propose_choices renders interactive card and pauses Auto-Director
            def _fake_propose(prov, prompt, image_path=None, cwd=None, model=None, cancel_event=None):
                return (
                    "Which style do you prefer?",
                    [
                        {
                            "action": "propose_choices",
                            "question": "Pick figure framing:",
                            "options": [
                                {
                                    "label": "Top + Side",
                                    "recommended": True,
                                    "actions": [{"action": "set_display", "show_scale_bar": True}],
                                }
                            ],
                        }
                    ],
                    "",
                )

            with mock.patch("atmos_studio.qt_gui.window.run_agent_turn", side_effect=_fake_propose, create=True):
                with mock.patch("atmos_studio.qt_gui.agent_controller.run_agent_turn", side_effect=_fake_propose):
                    win._clear_ai_ref_image()
                    win.send_ai_message("Help me choose a layout")
                    self.assertTrue(_wait_until(lambda: not win._ai_busy, timeout_s=5.0))
            self.assertFalse(win.ai_proposal_card.isHidden())
            self.assertIn("Pick figure framing", win.lbl_proposal_question.text())
            # 7. Proposal option button wraps cleanly with full hover tooltip
            self.assertTrue(win._proposal_option_buttons)
            opt_btn = win._proposal_option_buttons[0]
            self.assertTrue(opt_btn.hasHeightForWidth())
            self.assertIn("Top + Side", opt_btn.toolTip())

            # 8. Long @sel angle pill + Proposal card must never clip or overflow the Agent panel horizontally,
            #    and the Structure Findings card must never overflow the Analyze lens
            win.resize(1024, 768)
            win.toggle_agent_panel(True)
            win._sync_agent_sel_chip(
                {
                    "count": 3,
                    "indices": [0, 1, 2],
                    "pill_text": "@sel · Pt59,C65,O66 (Angle Pt59–C65–O66: 180.00deg (1.850, 1.150 A))",
                }
            )
            _ensure_qapp().processEvents()
            scroll = win.ai_scroll
            self.assertTrue(win.agent_dock.isAncestorOf(scroll))
            inner = scroll.widget()
            vp_w = scroll.viewport().width()
            self.assertLessEqual(
                inner.minimumSizeHint().width(),
                vp_w,
                f"Agent panel overflowed with long @sel pill: min_w={inner.minimumSizeHint().width()} > vp_w={vp_w}",
            )
            self.assertFalse(scroll.horizontalScrollBar().isVisible())
            self.assertIn("180.00deg", win.btn_ai_sel_chip.toolTip())
            win.toggle_agent_panel(False)
            a_scroll = win.reveal_module("annotations_findings")
            _ensure_qapp().processEvents()
            self.assertIsNotNone(a_scroll)
            self.assertTrue(a_scroll.isAncestorOf(win.ai_findings_card))
            self.assertLessEqual(a_scroll.widget().minimumSizeHint().width(), a_scroll.viewport().width())
            self.assertFalse(a_scroll.horizontalScrollBar().isVisible())

            # 9. Guide Me / apply_ai_actions defers compose_panels until AFTER opacity & selection sync,
            #    runs asynchronously off UI thread, and displays preview + review_strip on completion!
            with tempfile.TemporaryDirectory(prefix="atmos_ts_gui_") as td:
                ts_out = Path(td) / "gui_top_side.png"
                captured_alphas: list[list[float]] = []

                orig_compose_ts = __import__("atmos_studio.core.composer", fromlist=["compose_top_side_figure"]).compose_top_side_figure

                def _spy_compose_ts(struct_d, *args, **kwargs):
                    captured_alphas.append(list(struct_d.get("alphas") or []))
                    return orig_compose_ts(struct_d, *args, **kwargs)

                with mock.patch("atmos_studio.qt_gui.agent_controller.compose_top_side_figure", side_effect=_spy_compose_ts):
                    win.apply_ai_actions(
                        [
                            {"action": "select_atoms", "mode": "indices", "indices": [0]},
                            {"action": "set_opacity", "opacity": 0.35, "fade_unselected": True, "show_selection_outline": False},
                            {"action": "set_display", "backdrop": "White"},
                            {"action": "compose_panels", "source": "current_top_side", "out": str(ts_out)},
                        ],
                        record_undo=True,
                        trigger_preview=False,
                    )
                    self.assertTrue(_wait_until(lambda: not win._busy and ts_out.is_file(), timeout_s=10.0))
                self.assertTrue(captured_alphas and any(abs(a - 0.35) < 0.02 for a in captured_alphas[0]))
                self.assertTrue(getattr(win, "_review_active", False))
                self.assertIn("[Compose] Saved panel figure", win.ai_chat_box.toPlainText())
        finally:
            win.close()

    def test_agent_jsonl_logger_roundtrip(self) -> None:
        from atmos_studio.core.agent_log import (
            append_agent_log,
            format_agent_log_text,
            read_recent_agent_logs,
        )

        with tempfile.TemporaryDirectory(prefix="atmos_alog_") as td:
            log_dir = Path(td)
            p = append_agent_log(
                "user_prompt",
                {"file": "04_co_pt111_chgdiff.cube", "prompt": "흡착물 CO 강조해줘", "provider": "gemini"},
                log_dir=log_dir,
            )
            self.assertIsNotNone(p)
            self.assertTrue(p.is_file())
            append_agent_log(
                "actions_applied",
                {"source": "guide_me", "applied": 2, "actions": [{"action": "set_display", "backdrop": "White"}]},
                log_dir=log_dir,
            )
            entries = read_recent_agent_logs(limit=10, log_dir=log_dir)
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0]["prompt"], "흡착물 CO 강조해줘")
            self.assertEqual(entries[1]["applied"], 2)
            txt = format_agent_log_text(entries)
            self.assertIn("흡착물 CO 강조해줘", txt)
            self.assertIn("guide_me", txt)

    def test_ai_driven_guide_me_and_iterative_card_refinement(self) -> None:
        from atmos_studio.core.director import build_guide_proposal_prompt

        # 1. Pure prompt builder covers initial & Korean iterative refinement with numbered prior cards
        p_init = build_guide_proposal_prompt(
            semantics_summary={"sys_class": "slab", "formula": "Pt64CO", "n_atoms": 66, "findings": []},
            profile={"language": "ko"},
            selected_count=2,
        )
        self.assertIn("GUIDE ME INITIAL PROPOSAL MODE", p_init)
        self.assertIn("natural Korean", p_init)

        p_ref = build_guide_proposal_prompt(
            semantics_summary={"sys_class": "slab", "formula": "Pt64CO", "n_atoms": 66, "findings": []},
            profile={"language": "auto"},
            prev_card={
                "question": "어떤 구도로 만들까요?",
                "options": [
                    {"label": "CO 흡착점 강조", "detail": "흰 배경 + Ball & Stick", "recommended": True},
                    {"label": "Top+Side 2패널", "detail": "상단/측면 비교"},
                ],
            },
            user_feedback="1번 카드로 하는데 색은 더 좋은거 없나?",
        )
        self.assertIn("GUIDE ME CARD REFINEMENT MODE", p_ref)
        self.assertIn("1. CO 흡착점 강조 [recommended]", p_ref)
        self.assertIn("1번 카드로 하는데 색은 더 좋은거 없나?", p_ref)
        self.assertIn("natural Korean", p_ref)

        # 2. Live GUI flow: authenticated Guide -> AI card -> user types custom tweak -> revised AI card
        _ensure_qapp()
        co_path = EXAMPLES_DIR / "co_on_pt111.vasp"
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        try:
            win.show()
            win.open_path(str(co_path))
            self.assertTrue(_wait_until(lambda: win._structure_cache is not None, timeout_s=8.0))

            fake_prov = AiProviderInfo(
                id="gemini",
                label="Google Gemini",
                executable=None,
                installed=True,
                authenticated=True,
                auth_detail="Mock Ready",
                supports_image=True,
                available_models=["gemini-2.5-flash"],
                default_model="gemini-2.5-flash",
            )
            win._ai_providers = [fake_prov]
            win.combo_ai_provider.blockSignals(True)
            win.combo_ai_provider.clear()
            win.combo_ai_provider.addItem("Google Gemini · Ready", "gemini")
            win.combo_ai_provider.setCurrentIndex(0)
            win.combo_ai_provider.blockSignals(False)
            win._on_ai_provider_changed()

            seen_prompts: list[str] = []

            def _fake_guide_turn(prov, prompt, image_path=None, cwd=None, model=None, cancel_event=None):
                seen_prompts.append(prompt)
                if len(seen_prompts) == 1:
                    return (
                        "3가지 방향을 제안합니다.",
                        [
                            {
                                "action": "propose_choices",
                                "question": "어떤 시각적 강조를 원하시나요?",
                                "options": [
                                    {
                                        "id": "co_focus",
                                        "label": "CO 흡착점 집중",
                                        "detail": "Pt 슬랩을 페이드하고 CO를 Ball & Stick으로 강조",
                                        "recommended": True,
                                        "send_to_ai": True,
                                        "prompt": "CO 흡착점 집중",
                                    },
                                    {
                                        "id": "top_side",
                                        "label": "Top + Side 2패널",
                                        "detail": "상단/측면 비교 레이아웃",
                                        "send_to_ai": True,
                                        "prompt": "Top + Side 2패널",
                                    },
                                ],
                            }
                        ],
                        "",
                    )
                return (
                    "1번 구도 기준 학술 팔레트 2종을 제안합니다.",
                    [
                        {
                            "action": "propose_choices",
                            "question": "1번 구도(CO 집중)에서 어떤 색 조합이 좋으신가요?",
                            "options": [
                                {
                                    "id": "tol_muted",
                                    "label": "슬레이트 블루 Pt + 버건디 O",
                                    "detail": "차분한 학술 톤(Tol Muted) + 흰 배경",
                                    "recommended": True,
                                    "send_to_ai": True,
                                    "prompt": "CO 집중 구도에 슬레이트 블루 Pt + 버건디 O 적용",
                                },
                                {
                                    "id": "forest_teal",
                                    "label": "쿨그레이 Pt + 포레스트/티얼 강조",
                                    "detail": "슬랩 채도를 낮춰 흡착물 대비 극대화",
                                    "send_to_ai": True,
                                    "prompt": "CO 집중 구도에 쿨그레이 Pt + 티얼 강조",
                                },
                            ],
                        }
                    ],
                    "",
                )

            with mock.patch("atmos_studio.qt_gui.window.run_agent_turn", side_effect=_fake_guide_turn, create=True):
                with mock.patch("atmos_studio.qt_gui.agent_controller.run_agent_turn", side_effect=_fake_guide_turn):
                    # Initial AI Guide Me
                    win._start_guided_grill_me()
                    self.assertTrue(_wait_until(lambda: not win._ai_busy and len(seen_prompts) == 1, timeout_s=5.0))
                    self.assertFalse(win.ai_proposal_card.isHidden())
                    self.assertIn("★ 1. CO 흡착점 집중", win._proposal_option_buttons[0].text())

                    # User types custom refinement at the bottom of the card -> AI re-proposes revised card
                    win.entry_proposal_custom.setText("1번 카드로 하는데 색은 더 좋은거 없나?")
                    win.btn_proposal_refine.click()
                    self.assertTrue(_wait_until(lambda: not win._ai_busy and len(seen_prompts) == 2, timeout_s=5.0))
                    self.assertIn("1. CO 흡착점 집중", seen_prompts[1])
                    self.assertIn("1번 카드로 하는데 색은 더 좋은거 없나?", seen_prompts[1])
                    self.assertFalse(win.ai_proposal_card.isHidden())
                    self.assertIn("슬레이트 블루 Pt", win._proposal_option_buttons[0].text())

            # 3. On AI error during initial Guide Me, gracefully falls back to local Guide cards
            def _fake_err(*_a, **_kw):
                return ("", [], "Network unavailable")

            with mock.patch("atmos_studio.qt_gui.window.run_agent_turn", side_effect=_fake_err, create=True):
                with mock.patch("atmos_studio.qt_gui.agent_controller.run_agent_turn", side_effect=_fake_err):
                    win._dismiss_proposal_card()
                    win._start_guided_grill_me()
                    self.assertTrue(_wait_until(lambda: not win._ai_busy, timeout_s=5.0))
                    self.assertFalse(win.ai_proposal_card.isHidden())
                    self.assertGreaterEqual(len(win._proposal_option_buttons), 1)
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
