"""Headless core and offscreen Qt tests for Module C Spatial-Native UX ('Cursor for Atoms')."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np

from atmos_studio.core.schema import validate_style_dict
from atmos_studio.core.spatial import (
    build_selection_anchor,
    build_spatial_feedback,
    build_variant_presets,
    compute_changed_atom_indices,
    read_spatial_selection,
    write_spatial_selection,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _sample_slab_neutral() -> dict[str, object]:
    return {
        "symbols": ["Pt", "Pt", "Pt", "Pt", "C", "O"],
        "positions": [
            [0.0, 0.0, 0.0],
            [2.77, 0.0, 0.0],
            [0.0, 2.77, 0.0],
            [2.77, 2.77, 0.0],
            [1.38, 1.38, 2.05],
            [1.38, 1.38, 3.20],
        ],
        "cell": [[5.54, 0.0, 0.0], [0.0, 5.54, 0.0], [0.0, 0.0, 18.0]],
        "pbc": [True, True, True],
        "has_cell": True,
    }


class TestSpatialUxCore(unittest.TestCase):
    def test_selection_anchor_and_reverse_feedback_token_budget(self) -> None:
        neutral = _sample_slab_neutral()
        anchor = build_selection_anchor(neutral, [4, 5], source_path="co_on_pt111.vasp")
        self.assertEqual(anchor["count"], 2)
        self.assertEqual(anchor["indices"], [4, 5])
        self.assertEqual(anchor["labels"], ["C5", "O6"])
        self.assertIn("1.15", anchor["measurement"])
        self.assertIn("@sel", anchor["pill_text"])
        # Compact ~30-token budget
        self.assertLessEqual(len(anchor["prompt_snippet"]) / 4.0, 45.0)

        fb = build_spatial_feedback(neutral, [4, 5], source_path="co_on_pt111.vasp")
        self.assertEqual(fb["count"], 2)
        self.assertIn("@sel(C5,O6", fb["directive"])
        self.assertIn("1.15", fb["directive"])
        self.assertNotIn("file=", fb["directive"])
        self.assertEqual(fb["file"], "co_on_pt111.vasp")
        self.assertLessEqual(len(fb["directive"]) / 4.0, 25.0)

        with tempfile.TemporaryDirectory(prefix="atmos_spatial_fb_") as td:
            dest = Path(td) / "spatial_selection.json"
            write_spatial_selection(fb, target_path=dest)
            loaded = read_spatial_selection(target_path=dest)
            assert loaded is not None
            self.assertEqual(loaded["indices"], [4, 5])
            self.assertEqual(loaded["directive"], fb["directive"])

    def test_variant_presets_strict_v1_valid_and_calm_palette(self) -> None:
        slab = _sample_slab_neutral()
        variants = build_variant_presets(slab, None)
        self.assertEqual([v["key"] for v in variants], ["A", "B", "C"])
        for v in variants:
            st = validate_style_dict(v["style"])
            self.assertEqual(st["schema_version"], "1.0")
        self.assertFalse(variants[1]["dark_backdrop"])
        self.assertTrue(variants[0]["dark_backdrop"])

        oxide = {
            "symbols": ["Ti", "O", "O"],
            "positions": [[0.0, 0.0, 0.0], [1.95, 0.0, 0.0], [0.0, 1.95, 0.0]],
            "cell": [[4.6, 0.0, 0.0], [0.0, 4.6, 0.0], [0.0, 0.0, 2.95]],
            "pbc": [True, True, True],
            "has_cell": True,
        }
        ox_vars = build_variant_presets(oxide, None, sys_class="oxide_crystal")
        self.assertTrue(ox_vars[1]["style"]["polyhedra"]["enabled"])

    def test_compute_changed_atom_indices(self) -> None:
        class _DummyScene:
            def __init__(self, cols: list[str], alphas: list[float], lights: list[dict[str, object]]) -> None:
                self.positions = np.zeros((3, 3), dtype=np.float64)
                self.radii = np.array([1.0, 1.0, 1.0], dtype=np.float64)
                self.colors = cols
                self.atom_alphas = np.array(alphas, dtype=np.float64)
                self.light_sources = lights

        s1 = _DummyScene(["#AAAAAA", "#AAAAAA", "#AAAAAA"], [1.0, 1.0, 1.0], [])
        s2 = _DummyScene(["#AAAAAA", "#1E7A56", "#AAAAAA"], [1.0, 1.0, 0.35], [{"index": [0]}])
        self.assertEqual(compute_changed_atom_indices(s1, s2), {0, 1, 2})

    def test_cli_atmos_watch_once_with_check(self) -> None:
        co_path = str((EXAMPLES_DIR / "co_on_pt111.vasp").resolve())
        with tempfile.TemporaryDirectory(prefix="atmos_watch_test_") as td:
            sync_file = Path(td) / "live_sync.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "atmos_studio.cli",
                    "watch",
                    co_path,
                    "--once",
                    "--check",
                    "--sync-file",
                    str(sync_file),
                    "--json",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
            ev = json.loads(proc.stdout.strip())
            self.assertEqual(ev["diagnostics"]["status"], "ok")
            self.assertTrue(sync_file.is_file())
            sync_data = json.loads(sync_file.read_text(encoding="utf-8"))
            self.assertEqual(Path(sync_data["input"]).name, "co_on_pt111.vasp")


@unittest.skipUnless(importlib.util.find_spec("PySide6"), "PySide6 not installed (headless)")
class TestSpatialUxQtOffscreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def _make_window_with_slab(self) -> object:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.resize(1100, 740)
        win.show()
        win._structure_cache = _sample_slab_neutral()
        win._base_structure_cache = _sample_slab_neutral()
        win.entry_input.setText(str((EXAMPLES_DIR / "co_on_pt111.vasp").resolve()))
        win.canvas_stack.setCurrentWidget(win.viewport)
        win._rebuild_viewport(reset_camera=True, trigger_preview=False, record_undo=True)
        self.app.processEvents()
        return win

    def test_inline_ctrl_k_patch_ghost_diff_peek_reject_accept_and_reverse_feedback(self) -> None:
        from PySide6.QtWidgets import QApplication

        win = self._make_window_with_slab()
        try:
            # 1. Select C5 and O6 -> @sel pill updates + popover has -> Agent button
            win._on_gl_atom_clicked(4, False)
            win._on_gl_atom_clicked(5, True)
            self.app.processEvents()

            win.open_inline_command_bar()
            self.app.processEvents()
            self.assertFalse(win.inline_cmd_bar.isHidden())
            self.assertFalse(win.inline_cmd_bar.btn_sel_pill.isHidden())
            self.assertIn("C5,O6", win.inline_cmd_bar.btn_sel_pill.text())

            # Invalid patch displays 1-line fuzzy error feedback inline without crashing
            win.submit_inline_command("bonds.raduis=0.14")
            self.app.processEvents()
            self.assertFalse(win.inline_cmd_bar.lbl_feedback.isHidden())
            self.assertIn("bonds.radius", win.inline_cmd_bar.lbl_feedback.text())
            self.assertFalse(win._ghost_diff_active)

            # Valid 1-line patch stages 3D Ghost Diff in < 100 ms
            orig_color_4 = win._custom_atom_colors.get(4)
            win.submit_inline_command("@sel.color=#1E7A56; @sel.alpha=0.35")
            self.app.processEvents()
            self.assertTrue(win.inline_cmd_bar.isHidden())
            self.assertTrue(win._ghost_diff_active)
            self.assertFalse(win.ghost_diff_bar.isHidden())
            self.assertTrue(win.viewport._ghost_diff_active)
            self.assertEqual(win._custom_atom_colors.get(4), "#1E7A56")
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[4]), 0.35, places=2)

            # Space peek toggles between original and proposed cleanly
            win.set_ghost_diff_peek_original(True)
            self.app.processEvents()
            self.assertTrue(win._ghost_diff_peeking)
            self.assertEqual(win._custom_atom_colors.get(4), orig_color_4)
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[4]), 1.0, places=2)

            win.set_ghost_diff_peek_original(False)
            self.app.processEvents()
            self.assertFalse(win._ghost_diff_peeking)
            self.assertEqual(win._custom_atom_colors.get(4), "#1E7A56")
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[4]), 0.35, places=2)

            # Reject restores baseline completely
            win.reject_ghost_diff()
            self.app.processEvents()
            self.assertFalse(win._ghost_diff_active)
            self.assertTrue(win.ghost_diff_bar.isHidden())
            self.assertEqual(win._custom_atom_colors.get(4), orig_color_4)
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[4]), 1.0, places=2)

            # Stage again and Accept commits cleanly + Undo reverts
            win.apply_inline_patch("@sel.color=#2B8C9E", stage_ghost_diff=True)
            win.accept_ghost_diff()
            self.app.processEvents()
            self.assertFalse(win._ghost_diff_active)
            self.assertEqual(win._custom_atom_colors.get(4), "#2B8C9E")
            win.undo()
            self.app.processEvents()
            self.assertEqual(win._custom_atom_colors.get(4), orig_color_4)

            # Reverse Spatial Feedback via AtomContextPopover Copy @sel + disk roundtrip
            with tempfile.TemporaryDirectory(prefix="atmos_qt_fb_") as td:
                dest = Path(td) / "spatial_selection.json"
                fb = win.emit_reverse_spatial_feedback(copy_to_clipboard=True, target_path=dest)
                self.assertIn("@sel(C5,O6", fb["directive"])
                self.assertTrue(dest.is_file())
                cb = QApplication.clipboard()
                if cb is not None:
                    self.assertEqual(cb.text(), fb["directive"])

            # LiveWatchPill hidden by default, appears on external sync / pause toggle
            self.assertTrue(win.live_watch_pill.isHidden())
            self.assertTrue(win.toggle_live_sync_watch(False) is False)
            self.assertIn("Paused", win.live_watch_pill.btn_toggle.text())
            self.assertFalse(win.live_watch_pill.isHidden())
            self.assertTrue(win.toggle_live_sync_watch(True) is True)
            win._on_live_sync_external_applied("co_on_pt111.vasp")
            self.assertIn("Synced", win.live_watch_pill.btn_toggle.text())
            self.assertFalse(win.live_watch_pill.isHidden())
        finally:
            win.close()

    def test_variant_thumbnail_bar_fast_generation_and_stage(self) -> None:
        win = self._make_window_with_slab()
        try:
            win.open_variant_picker()
            self.assertFalse(win.variant_bar.isHidden())
            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                self.app.processEvents()
                if win.variant_bar.variant_at(2) is not None:
                    break
                time.sleep(0.02)

            self.assertIsNotNone(win.variant_bar.variant_at(0))
            self.assertIsNotNone(win.variant_bar.variant_at(1))
            self.assertIsNotNone(win.variant_bar.variant_at(2))
            for idx in range(3):
                pm = win.variant_bar._thumb_labels[idx].pixmap()
                self.assertIsNotNone(pm)
                self.assertFalse(pm.isNull())

            # Click Variant B (Publication: white backdrop) -> stages Ghost Diff
            win._on_variant_card_clicked(1)
            self.app.processEvents()
            self.assertTrue(win._ghost_diff_active)
            self.assertEqual(win.backdrop_mode, "white")
            # Variant B tol_muted palette actually takes effect on O (#CC6677)
            self.assertEqual(str(win._vp_scene.colors[5]).upper(), "#CC6677")
            win.reject_ghost_diff()
            self.app.processEvents()
            self.assertEqual(win.backdrop_mode, "dark")
        finally:
            win.close()

    def test_review_regressions_radius_scale_palette_inline_ai_undo_inspect_cleanup_and_geometry(self) -> None:
        win = self._make_window_with_slab()
        try:
            # 1. elements.radius_scale=0.5 scales by 0.5x (not 0.25x), and Inspector texture stays live
            r0 = float(win._vp_scene.radii[0])
            win.apply_inline_patch("elements.radius_scale=0.5; bonds.radius=0.14", stage_ghost_diff=True)
            self.app.processEvents()
            r1 = float(win._vp_scene.radii[0])
            self.assertAlmostEqual(r1 / r0, 0.5, places=2)
            win.accept_ghost_diff()
            win.combo_texture.setCurrentText("Chalk")
            self.app.processEvents()
            st_chalk = win._resolve_style_dict(for_dark_bg=True)
            self.assertGreaterEqual(float(st_chalk.get("material", {}).get("roughness", 0.0)), 0.85)

            # 2. palette=tol_muted updates O color cleanly
            win.apply_inline_patch("palette=tol_muted", stage_ghost_diff=True)
            self.app.processEvents()
            self.assertEqual(str(win._vp_scene.colors[5]).upper(), "#CC6677")
            win.reject_ghost_diff()

            # 3. @sel.style normalization, view.dof_fstop persistence, background=transparent, radius PatchError
            win._on_gl_atom_clicked(4, False)
            win.apply_inline_patch("@sel.style=ball-and-stick; view.dof_fstop=4.0; background=transparent", stage_ghost_diff=True)
            self.app.processEvents()
            self.assertEqual(win._custom_atom_styles.get(4), "ball_stick")
            self.assertAlmostEqual(float(win._vp_scene.dof_fstop), 4.0, places=2)
            self.assertEqual(win.backdrop_mode, "transparent")
            # GhostDiffBar must NOT overlap selection_strip when atoms are selected
            if not win.selection_strip.isHidden():
                self.assertFalse(win.ghost_diff_bar.geometry().intersects(win.selection_strip.geometry()))
            win.reject_ghost_diff()
            with self.assertRaises(Exception):
                win.apply_inline_patch("@sel.radius=0.9", stage_ghost_diff=True)

            # 4. Inline AI -> Ghost Diff clean UndoHistory on Reject and Accept + double-Undo
            win.chk_show_cell.setChecked(True)
            win._record_history_snapshot()
            win._ai_inline_origin = True
            win._ai_req_seq = 50
            win._ai_req_struct_ver = win._structure_version
            win._ai_req_input = win.entry_input.text().strip()
            win._on_ai_response_done(50, "Hid cell", [{"action": "set_display", "show_cell": False}], "")
            self.app.processEvents()
            self.assertTrue(win._ghost_diff_active)
            self.assertFalse(win.chk_show_cell.isChecked())
            win.reject_ghost_diff()
            self.app.processEvents()
            self.assertTrue(win.chk_show_cell.isChecked())
            # History top must remain show_cell=True after Reject
            self.assertTrue(bool(win._history.current().get("show_cell", False)))

            win._ai_inline_origin = True
            win._ai_req_seq = 51
            win._on_ai_response_done(51, "Hid cell", [{"action": "set_display", "show_cell": False}], "")
            win.accept_ghost_diff()
            self.app.processEvents()
            self.assertFalse(win.chk_show_cell.isChecked())
            win.undo()
            self.app.processEvents()
            self.assertTrue(win.chk_show_cell.isChecked())
            # Second undo must NOT re-apply the accepted False state
            win.undo()
            self.app.processEvents()
            self.assertTrue(win.chk_show_cell.isChecked())

            # Error path resets _ai_inline_origin cleanly
            win._ai_inline_origin = True
            win._ai_req_seq = 52
            win._on_ai_response_done(52, "", [], "Simulated provider error")
            self.assertFalse(win._ai_inline_origin)

            # 5. Loading a new structure clears _inline_hidden_atoms, Ghost Diff, and variant_bar
            win.apply_inline_patch("atom[0].hidden=true", stage_ghost_diff=True)
            self.assertTrue(win._ghost_diff_active)
            self.assertIn(0, win._inline_hidden_atoms)
            win.entry_input.setText("new.vasp")
            win._inspect_seq = 99
            win._on_inspect_done(99, "new.vasp", "New slab", [_sample_slab_neutral()], "")
            self.app.processEvents()
            self.assertFalse(win._ghost_diff_active)
            self.assertEqual(len(win._inline_hidden_atoms), 0)
            self.assertAlmostEqual(float(win._vp_scene.atom_alphas[0]), 1.0, places=2)

            # 6. LiveWatchPill hidden until external sync, anchored top-right (never overlaps top-left legend)
            self.assertTrue(win.live_watch_pill.isHidden())
            win._on_live_sync_external_applied("very_long_filename_here.vasp")
            win.live_watch_pill._restore_label()
            self.app.processEvents()
            self.assertFalse(win.live_watch_pill.isHidden())
            self.assertGreater(win.live_watch_pill.geometry().x(), win.viewport.width() // 2)
            win.atom_popover.set_ui_scale(1.25)
            self.assertEqual(
                win.atom_popover.btn_agent.font().pixelSize(),
                win.atom_popover.btn_pin.font().pixelSize(),
            )
            self.assertEqual(
                win.atom_popover.btn_copy_sel.font().pixelSize(),
                win.atom_popover.btn_pin.font().pixelSize(),
            )
        finally:
            win.close()

    def test_phase4_usability_variant_parity_baseline_isolation_and_ai_concurrency(self) -> None:
        from atmos_studio.qt_gui.ui_builders import DEFAULT_FAVORITE_TOOLBAR_IDS

        win = self._make_window_with_slab()
        try:
            # Group 1: Visible entry buttons + inline quick chips + LiveWatchPill hidden by default
            self.assertIn("act_inline_cmd", DEFAULT_FAVORITE_TOOLBAR_IDS)
            self.assertIn("act_variants", DEFAULT_FAVORITE_TOOLBAR_IDS)
            self.assertTrue(win.live_watch_pill.isHidden())
            self.assertGreaterEqual(len(win.inline_cmd_bar._quick_chips), 4)
            self.assertIsNotNone(win.inline_cmd_bar.entry.completer())

            # Click "White BG" quick chip -> stages Ghost Diff directly
            win.open_inline_command_bar()
            self.app.processEvents()
            white_chip = next(c for c in win.inline_cmd_bar._quick_chips if "White" in c.text())
            white_chip.click()
            self.app.processEvents()
            self.assertTrue(win._ghost_diff_active)
            self.assertEqual(win.backdrop_mode, "white")
            win.reject_ghost_diff()
            self.app.processEvents()
            self.assertEqual(win.backdrop_mode, "dark")

            # Group 2 & 3 & 4: Variant A bonds parity, Variant B site_colors/tol_muted parity,
            # consecutive A -> B -> C preserves TRUE original baseline, and zero 3-tier bottom stacking
            win._structure_cache["site_labels"] = ["Pt_s", "Pt_s", "Pt_s", "Pt_s", "C_ads", "O_ads"]
            win._ai_style_overrides["elements"] = {"site_colors": {"O_ads": "#00FF00"}}
            win.combo_bonds.setCurrentText("none")
            win._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=True)
            self.app.processEvents()
            self.assertEqual(win.combo_bonds.currentText(), "none")
            self.assertEqual(len(win._vp_scene.bond_i), 0)
            orig_backdrop = win.backdrop_mode
            orig_bonds_mode = win.combo_bonds.currentText()
            orig_o_color = str(win._vp_scene.colors[5]).upper()

            win.open_variant_picker()
            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                self.app.processEvents()
                if win.variant_bar.variant_at(2) is not None:
                    break
                time.sleep(0.02)
            # camera_quick_bar hides while variant_bar is open (no bottom stacking)
            self.assertTrue(win.camera_quick_bar.isHidden())

            # Click Variant A (Studio) -> bonds MUST be enabled ("auto") and visible!
            win._on_variant_card_clicked(0)
            self.app.processEvents()
            self.assertEqual(win.combo_bonds.currentText(), "auto")
            self.assertGreater(len(win._vp_scene.bond_i), 0)
            # GhostDiffBar moves cleanly to top-center when VariantThumbnailBar is open
            self.assertLess(win.ghost_diff_bar.geometry().y(), win.variant_bar.geometry().y())

            # Click Variant B (Publication) right after A -> tol_muted overrides site_colors!
            win._on_variant_card_clicked(1)
            self.app.processEvents()
            self.assertEqual(win.backdrop_mode, "white")
            self.assertEqual(str(win._vp_scene.colors[5]).upper(), "#CC6677")

            # Click Variant C (Spotlight) right after B -> Space peek MUST show TRUE original (not A or B)!
            win._on_variant_card_clicked(2)
            self.app.processEvents()
            win.set_ghost_diff_peek_original(True)
            self.app.processEvents()
            self.assertEqual(win.backdrop_mode, orig_backdrop)
            self.assertEqual(win.combo_bonds.currentText(), orig_bonds_mode)
            self.assertEqual(str(win._vp_scene.colors[5]).upper(), orig_o_color)

            # Reject restores true original & re-shows camera_quick_bar cleanly
            win.reject_ghost_diff()
            self.app.processEvents()
            self.assertFalse(win._ghost_diff_active)
            self.assertTrue(win.variant_bar.isHidden())
            self.assertEqual(win.backdrop_mode, orig_backdrop)
            self.assertEqual(win.combo_bonds.currentText(), orig_bonds_mode)

            # Group 4: AI concurrency detection + selected-atom color targeting ("선택 원자들 전부 화이트로")
            win._on_gl_atom_clicked(5, False)
            self.app.processEvents()
            # Group 5: Agent tab shows compact @sel chip
            self.assertFalse(win.ai_sel_chip_frame.isHidden())
            self.assertIn("O_ads", win.btn_ai_sel_chip.text())

            # Simulate Agent request dispatched while atom 5 is selected, then user edits scene mid-flight
            win._pending_ai_user_msg = "선택 원자들 전부 화이트로"
            win._ai_inline_origin = False
            win._ai_req_seq = 77
            win._ai_req_struct_ver = win._structure_version
            win._ai_req_input = win.entry_input.text().strip()
            win._ai_req_state_rev = win._scene_state_rev
            win._ai_req_selected_atoms = set(win._selected_atoms)

            # User toggles show_cell mid-flight -> bumps _scene_state_rev
            win.chk_show_cell.setChecked(False)
            win._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=True)
            self.app.processEvents()

            # Even if LLM mistakenly returned colors={"O": "#FFFFFF"}, it routes to selected atom 5 AND stages Ghost Diff!
            win._on_ai_response_done(
                77,
                "선택한 원자를 화이트로 변경했습니다.",
                [{"action": "set_element_colors", "colors": {"O": "#FFFFFF"}}],
                "",
            )
            self.app.processEvents()
            self.assertTrue(win._ghost_diff_active)
            self.assertEqual(win._custom_atom_colors.get(5), "#FFFFFF")
            self.assertNotIn("O", win._custom_element_colors)
            self.assertEqual(str(win._vp_scene.colors[5]).upper(), "#FFFFFF")
            self.assertIn("Scene changed while Agent was thinking", win.ai_chat_box.toPlainText())
            win.reject_ghost_diff()
            self.app.processEvents()
            self.assertNotIn(5, win._custom_atom_colors)
            # User's mid-flight edit (show_cell=False) is preserved!
            self.assertFalse(win.chk_show_cell.isChecked())

            # Option 1: Active Ghost Diff is cleanly cancelled (restoring baseline) before external Inspector/Agent edit
            win.apply_inline_patch("render.background=#FFFFFF", stage_ghost_diff=True)
            self.app.processEvents()
            self.assertTrue(win._ghost_diff_active)
            self.assertEqual(win.backdrop_mode, "white")
            self.assertTrue(win._cancel_active_ghost_diff_before_external_edit("Cancelled"))
            self.app.processEvents()
            self.assertFalse(win._ghost_diff_active)
            self.assertEqual(win.backdrop_mode, orig_backdrop)

            # Code-review regressions (Findings 1-7):
            from PySide6.QtCore import QEvent, QPointF, Qt
            from PySide6.QtGui import QMouseEvent
            from PySide6.QtWidgets import QScrollBar

            # A. Ctrl+K global element recolor with atom C5 selected must NOT hijack C5; exclusion prompt must NOT hijack
            win._clear_selection()
            win._on_gl_atom_clicked(4, False)  # C5
            self.app.processEvents()
            win._pending_ai_user_msg = "@sel[idx=4 labels=C5 z=2.05A] make all Pt gold"
            win._ai_inline_origin = True
            win._ai_req_seq = 88
            win._ai_req_struct_ver = win._structure_version
            win._ai_req_input = win.entry_input.text().strip()
            win._ai_req_state_rev = win._scene_state_rev
            win._ai_req_selected_atoms = {4}
            win._on_ai_response_done(88, "Colored Pt gold", [{"action": "set_element_colors", "colors": {"Pt": "#FFD700"}}], "")
            self.app.processEvents()
            self.assertTrue(win._ghost_diff_active)
            self.assertEqual(win._custom_element_colors.get("Pt"), "#FFD700")
            self.assertNotIn(4, win._custom_atom_colors)
            self.assertTrue(win.btn_ai_undo_turn.isHidden())

            # B. Ctrl+Z (undo) during active Ghost Diff rejects Ghost Diff without popping prior committed state
            win.undo()
            self.app.processEvents()
            self.assertFalse(win._ghost_diff_active)
            self.assertNotIn("Pt", win._custom_element_colors)
            self.assertFalse(win.chk_show_cell.isChecked())  # prior committed state preserved!

            # C. Real Qt events on _GhostDiffInspectorGuard:
            #    - Clicking a Ghost-modified checkbox (baseline False, Ghost True) lands at False (no double-inversion!)
            #    - Scrolling QScrollBar or clicking CollapsibleHeader does NOT falsely cancel Ghost Diff
            win.chk_polyhedra.setChecked(False)
            win._rebuild_viewport(reset_camera=False, trigger_preview=False, record_undo=True)
            win.apply_inline_patch("polyhedra.enabled=true", stage_ghost_diff=True)
            self.app.processEvents()
            self.assertTrue(win._ghost_diff_active)
            self.assertTrue(win.chk_polyhedra.isChecked())
            sb_list = win.tabs.findChildren(QScrollBar)
            if sb_list:
                self.assertFalse(win._ghost_diff_inspector_guard._is_interactive_control(sb_list[0]))
            press_ev = QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(4.0, 4.0),
                QPointF(4.0, 4.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            consumed = win._ghost_diff_inspector_guard.eventFilter(win.chk_polyhedra, press_ev)
            self.app.processEvents()
            self.assertTrue(consumed)
            self.assertFalse(win._ghost_diff_active)
            self.assertFalse(win.chk_polyhedra.isChecked())

            # D. Agent tab @sel chip detaches on x and automatically re-attaches when selection changes
            win._clear_selection()
            win._on_gl_atom_clicked(4, False)
            self.app.processEvents()
            self.assertFalse(win.ai_sel_chip_frame.isHidden())
            win._detach_agent_sel_chip()
            self.assertTrue(win.ai_sel_chip_frame.isHidden())
            win._on_gl_atom_clicked(5, True)  # new selection {4, 5} -> re-attaches automatically!
            self.app.processEvents()
            self.assertFalse(win.ai_sel_chip_frame.isHidden())

            # E. status_toast offsets below top-center InlineCommandBar (zero click obstruction)
            win.open_inline_command_bar()
            win._flash_status("Copied @sel(C5,O6)")
            self.app.processEvents()
            if not win.status_toast.isHidden():
                self.assertGreaterEqual(win.status_toast.geometry().y(), win.inline_cmd_bar.geometry().bottom())
            win.close_inline_command_bar()
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main()
