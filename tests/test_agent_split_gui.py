"""S3: Studio Agent 2.0 UI (vision mode, token badge, crystallography context) and non-blocking
Split Compare staging of Agent proposals (Apply / Open Tab / Discard, stale guard, cancel)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from atmos_studio.qt_gui import HAS_PYSIDE6

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "examples"
CU = EXAMPLES / "fcc_cu_bulk.cif"
PT = EXAMPLES / "co_on_pt111.vasp"

_TOKEN_TEXT_RE = re.compile(r"^~[\d,]+ tok · text$")
_TOKEN_VISION_RE = re.compile(r"^~[\d,]+ tok · vision$")


def _process_until(app, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


class _FakeAgent:
    """Stands in for ``run_agent_turn``: records calls, returns scripted replies, can hold a turn open."""

    def __init__(self, reply: str = "Done.", actions: list | None = None) -> None:
        self.reply = reply
        self.actions = list(actions or [])
        self.calls: list[dict] = []
        self.gate: threading.Event | None = None

    def hold(self) -> threading.Event:
        self.gate = threading.Event()
        return self.gate

    def __call__(self, prov, prompt, image_path=None, cwd=None, model=None, cancel_event=None):
        self.calls.append({"prompt": prompt, "image_path": image_path})
        if self.gate is not None:
            self.gate.wait(timeout=10.0)
        return (self.reply, [dict(a) for a in self.actions], "")


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestAgentSplitGui(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_agent_split_test_settings_")
        cls._orig_qs_format = QSettings.defaultFormat()
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, cls._qs_tmp_dir.name)
        cls.app = QApplication.instance() or QApplication([])

    @classmethod
    def tearDownClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        QSettings.setDefaultFormat(cls._orig_qs_format)
        cls._qs_tmp_dir.cleanup()

    def setUp(self) -> None:
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        qs = _studio_qsettings()
        qs.clear()
        qs.sync()
        self._tmp = tempfile.TemporaryDirectory(prefix="atmos_agent_split_")
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    # -- helpers --

    def _window(self, *, provider: bool = True):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.chk_auto_preview.setChecked(False)
        win.chk_ai_auto_director.setChecked(False)
        win._derived_structure_dir = self.tmp / "derived"
        win.resize(1280, 820)
        win.show()
        self.app.processEvents()
        self.addCleanup(self._close, win)
        if provider:
            self._install_fake_provider(win)
        return win

    def _close(self, win) -> None:
        if getattr(win, "_test_closed", False):
            return  # closing twice would re-save this window's settings over a later window's
        win._test_closed = True
        if win._ai_busy:
            win._on_ai_stop_clicked()
        win.confirm_unsaved_edits = False
        win.close()
        self.app.processEvents()

    @staticmethod
    def _install_fake_provider(win) -> None:
        from atmos_studio.core.agent_client import AiProviderInfo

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

    def _open(self, win, path: Path = CU) -> None:
        win.open_path(str(path))
        self.assertTrue(
            _process_until(
                self.app,
                lambda: win._vp_scene is not None
                and win._structure_cache is not None
                and win._last_loaded_structure_path == str(path)
                and win._edit_base_path == str(path),
            ),
            f"{path.name} did not load",
        )

    def _patched(self, fake: _FakeAgent):
        """Patch both lookup paths of ``run_agent_turn`` (window shim + agent_controller)."""
        p1 = mock.patch("atmos_studio.qt_gui.window.run_agent_turn", side_effect=fake, create=True)
        p2 = mock.patch("atmos_studio.qt_gui.agent_controller.run_agent_turn", side_effect=fake)
        p1.start()
        p2.start()
        self.addCleanup(p2.stop)
        self.addCleanup(p1.stop)

    def _send_and_wait(self, win, prompt: str) -> None:
        win.send_ai_message(prompt)
        self.assertTrue(_process_until(self.app, lambda: not win._ai_busy), "Agent turn did not finish")
        self.app.processEvents()

    @staticmethod
    def _quat(scene) -> np.ndarray:
        return np.asarray(scene.quat, dtype=np.float64)

    # -- vision mode selector --

    def test_vision_mode_selector_syncs_checkbox_and_persists(self) -> None:
        from atmos_studio.qt_gui.state_history import _studio_qsettings

        win = self._window(provider=False)
        combo, chk = win.combo_ai_vision_mode, win.chk_ai_attach_view
        self.assertEqual([combo.itemData(i) for i in range(combo.count())], ["auto", "always", "off"])
        self.assertEqual(win.ai_vision_mode(), "auto")
        self.assertTrue(chk.isChecked())
        self.assertLess(combo.sizeHint().width(), 250)

        chk.setChecked(False)  # checkbox OFF -> mode Off
        self.assertEqual(win.ai_vision_mode(), "off")
        self.assertEqual(combo.currentData(), "off")
        chk.setChecked(True)  # ON from Off -> Auto
        self.assertEqual(win.ai_vision_mode(), "auto")

        combo.setCurrentIndex(combo.findData("always"))
        self.assertTrue(chk.isChecked())
        combo.setCurrentIndex(combo.findData("off"))
        self.assertFalse(chk.isChecked())
        self.assertEqual(str(_studio_qsettings().value("ai_vision_mode")), "off")
        self._close(win)

        win2 = self._window(provider=False)
        self.assertEqual(win2.ai_vision_mode(), "off")
        self.assertFalse(win2.chk_ai_attach_view.isChecked())
        win2.set_ai_vision_mode("auto")
        self.assertTrue(win2.chk_ai_attach_view.isChecked())
        self.assertEqual(str(_studio_qsettings().value("ai_vision_mode")), "auto")

    def test_split_toggle_defaults_off_and_persists(self) -> None:
        win = self._window(provider=False)
        self.assertFalse(win.chk_ai_split_compare.isChecked())
        win.chk_ai_split_compare.setChecked(True)
        self._close(win)
        win2 = self._window(provider=False)
        self.assertTrue(win2.chk_ai_split_compare.isChecked())
        win2.chk_ai_split_compare.setChecked(False)

    def test_vision_combo_fits_compact_dock(self) -> None:
        win = self._window(provider=False)
        win.resize(1024, 768)
        if hasattr(win, "set_ui_scale"):
            win.set_ui_scale(1.15)
        win.toggle_agent_panel(True)
        if hasattr(win.agent_dock, "set_compact"):
            win.agent_dock.set_compact(False)
        self.app.processEvents()
        combo = win.combo_ai_vision_mode
        self.assertLess(combo.width(), 250)
        parent = combo.parentWidget()
        right_edge = combo.mapTo(parent, combo.rect().topRight()).x()
        self.assertLessEqual(right_edge, parent.width())

    # -- vision gating + token badge --

    def test_auto_vision_skips_command_turns_and_attaches_512px_for_visual_turns(self) -> None:
        from PIL import Image
        from atmos_studio.core.agent_context import estimate_prompt_tokens

        win = self._window()
        self._open(win, CU)
        fake = _FakeAgent("Noted.", [])
        self._patched(fake)
        events: list[tuple[str, dict]] = []
        real_log = win._log_agent_event
        win._log_agent_event = lambda kind, payload: (events.append((kind, dict(payload))), real_log(kind, payload))

        self._send_and_wait(win, "Add (001) plane and hide cell")
        self.assertIsNone(fake.calls[-1]["image_path"])
        self.assertRegex(win.lbl_ai_token_budget.text(), _TOKEN_TEXT_RE)
        self.assertFalse(win.lbl_ai_token_budget.isHidden())
        self.assertEqual(win._ai_last_est_tokens, estimate_prompt_tokens(fake.calls[-1]["prompt"]))
        prompt_ev = [p for k, p in events if k == "user_prompt"][-1]
        self.assertEqual(prompt_ev["vision_mode"], "auto")
        self.assertEqual(prompt_ev["est_tokens"], win._ai_last_est_tokens)
        self.assertFalse(prompt_ev["has_image"])

        self._send_and_wait(win, "Make it publication-ready")
        img_path = fake.calls[-1]["image_path"]
        self.assertTrue(img_path and Path(img_path).is_file())
        with Image.open(img_path) as im:
            edge = max(im.size)
        self.assertLessEqual(edge, 512)
        self.assertRegex(win.lbl_ai_token_budget.text(), _TOKEN_VISION_RE)
        self.assertEqual(
            win._ai_last_est_tokens,
            estimate_prompt_tokens(fake.calls[-1]["prompt"], has_image=True, image_long_edge=edge),
        )
        self.assertTrue([p for k, p in events if k == "user_prompt"][-1]["has_image"])

        # Off: no viewport image even for a visual request; Always: image even for a command
        win.set_ai_vision_mode("off")
        self._send_and_wait(win, "Make it publication-ready")
        self.assertIsNone(fake.calls[-1]["image_path"])
        win.set_ai_vision_mode("always")
        self._send_and_wait(win, "Add (001) plane and hide cell")
        self.assertTrue(fake.calls[-1]["image_path"])

    def test_off_mode_still_sends_explicit_reference_figure(self) -> None:
        from PIL import Image

        win = self._window()
        self._open(win, CU)
        fake = _FakeAgent("Noted.", [])
        self._patched(fake)
        ref_png = self.tmp / "ref.png"
        Image.new("RGB", (64, 48), (255, 255, 255)).save(ref_png)
        win._set_ai_ref_image(str(ref_png))
        win.set_ai_vision_mode("off")
        self._send_and_wait(win, "Hide the cell")
        self.assertEqual(fake.calls[-1]["image_path"], str(ref_png))

    # -- scene summary --

    def test_scene_summary_lattice_planes_and_cached_symmetry_only(self) -> None:
        from atmos_studio.core.crystallography import normalize_lattice_planes

        win = self._window(provider=False)
        self._open(win, CU)
        win._symmetry_cache = {}
        with mock.patch("atmos_studio.qt_gui.cryst_controller.analyze_symmetry") as spg:
            summary = win.build_ai_scene_summary()
            spg.assert_not_called()
        self.assertNotIn("symmetry", summary)
        self.assertNotIn("lattice_planes", summary)

        win._lattice_planes = normalize_lattice_planes([{"hkl": [0, 0, 1]}])
        fake_info = SimpleNamespace(international="Fm-3m", number=225, orbits=["4a"])
        win._symmetry_cache = {"unit": win._crystal_unit(), "symprec": win._current_symprec(), "info": fake_info}
        summary = win.build_ai_scene_summary()
        self.assertEqual(summary["lattice_planes"], win._lattice_planes)
        self.assertIsNot(summary["lattice_planes"], win._lattice_planes)
        self.assertEqual(summary["symmetry"], {"space_group": "Fm-3m (#225)", "orbits": 1})

    # -- split staging: studio actions --

    def _visual_actions(self) -> list[dict]:
        return [
            {"action": "set_display", "backdrop": "White", "show_cell": False},
            {"action": "set_lattice_planes", "planes": [{"hkl": [0, 0, 1]}]},
            {"action": "set_element_colors", "colors": {"Cu": "#2E7D5B"}},
        ]

    def test_split_toggle_stages_visual_proposal_and_apply_is_one_undo_step(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        fake = _FakeAgent("White backdrop, (001) plane, green Cu.", self._visual_actions())
        self._patched(fake)

        left_scene = win._vp_scene
        left_quat = self._quat(left_scene).copy()
        left_cache = win._structure_cache
        backdrop0 = win.combo_backdrop.currentText()
        hist0 = len(win._history)

        gate = fake.hold()
        win.send_ai_message("Make the cell white with a (001) plane")
        self.assertTrue(win._ai_busy)
        self.assertTrue(win.is_compare_active())
        self.assertEqual(win.compare_mode, "agent")
        self.assertFalse(win.compare_pane.lbl_thinking.isHidden())
        gate.set()
        self.assertTrue(_process_until(self.app, lambda: not win._ai_busy))
        self.app.processEvents()

        # Right pane shows the proposal; the live scene, camera, undo stack and cache are untouched
        staged = win._staged_agent_compare
        self.assertIsNotNone(staged)
        self.assertTrue(win.compare_pane.lbl_thinking.isHidden())
        self.assertFalse(win.compare_pane.btn_apply.isHidden())
        self.assertTrue(win.compare_pane.btn_open_tab.isHidden())
        self.assertEqual(win.compare_pane.title_text(), "Proposed")
        self.assertIn("[Staged in Split Compare", win.ai_chat_box.toPlainText())
        right = win.compare_viewport.scene
        self.assertTrue(right.lattice_planes)
        self.assertTrue(all(str(c).upper() == "#2E7D5B" for s, c in zip(right.symbols, right.colors) if s == "Cu"))
        self.assertIs(win._vp_scene, left_scene)
        self.assertIs(win.viewport.scene, left_scene)
        self.assertIs(win._structure_cache, left_cache)
        self.assertTrue(np.allclose(self._quat(left_scene), left_quat))
        self.assertEqual(win._vp_scene.lattice_planes, [])
        self.assertEqual(win._lattice_planes, [])
        self.assertEqual(win.combo_backdrop.currentText(), backdrop0)
        self.assertTrue(win.chk_show_cell.isChecked())
        self.assertNotIn("CU", {k.upper() for k in win._custom_element_colors})
        self.assertEqual(len(win._history), hist0)
        self.assertEqual(win._compare_backdrop_override, "white")  # right pane previews the new backdrop

        # Apply -> live scene gets the proposal in ONE undo step; Ctrl+Z restores
        win.compare_pane.btn_apply.click()
        self.app.processEvents()
        self.assertFalse(win.is_compare_active())
        self.assertIsNone(win._staged_agent_compare)
        self.assertEqual(win.combo_backdrop.currentText(), "White")
        self.assertFalse(win.chk_show_cell.isChecked())
        self.assertEqual(len(win._lattice_planes), 1)
        self.assertEqual(len(win._history), hist0 + 1)
        self.assertIn("Applied Agent proposal", win.lbl_status.text() + win.ai_chat_box.toPlainText())
        win.undo()
        self.assertEqual(win.combo_backdrop.currentText(), backdrop0)
        self.assertTrue(win.chk_show_cell.isChecked())
        self.assertEqual(win._lattice_planes, [])

    def test_discard_and_escape_leave_scene_unchanged(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        fake = _FakeAgent("Proposal.", self._visual_actions())
        self._patched(fake)
        backdrop0 = win.combo_backdrop.currentText()
        hist0 = len(win._history)

        self._send_and_wait(win, "Try a white backdrop")
        self.assertIsNotNone(win._staged_agent_compare)
        win.compare_pane.btn_close.click()  # ✕
        self.app.processEvents()
        self.assertFalse(win.is_compare_active())
        self.assertIsNone(win._staged_agent_compare)
        self.assertIn("[Discarded Agent proposal", win.ai_chat_box.toPlainText())
        self.assertEqual(win.combo_backdrop.currentText(), backdrop0)
        self.assertEqual(win._lattice_planes, [])
        self.assertEqual(len(win._history), hist0)

        self._send_and_wait(win, "Try a white backdrop again")
        self.assertIsNotNone(win._staged_agent_compare)
        win._selected_atoms = set()
        win._selection_order = []
        win._focus_is_text_input = lambda: False  # offscreen focus may sit in the Agent prompt
        win._on_escape_shortcut()  # Esc
        self.app.processEvents()
        self.assertFalse(win.is_compare_active())
        self.assertIsNone(win._staged_agent_compare)
        self.assertEqual(win.combo_backdrop.currentText(), backdrop0)
        self.assertEqual(len(win._history), hist0)

    def test_orbiting_while_busy_opens_split_and_keeps_left_camera(self) -> None:
        from atmos_studio.viewport3d import direction_to_quat

        win = self._window()
        self._open(win, CU)
        self.assertFalse(win.chk_ai_split_compare.isChecked())
        fake = _FakeAgent("Proposal.", self._visual_actions())
        self._patched(fake)
        backdrop0 = win.combo_backdrop.currentText()
        hist0 = len(win._history)

        gate = fake.hold()
        win.send_ai_message("Make the cell white with a (001) plane")
        self.assertTrue(win._ai_busy)
        self.assertFalse(win.is_compare_active())

        win.viewport.interaction_started.emit()  # the user starts orbiting the left view
        self.assertTrue(win.is_compare_active())
        self.assertEqual(win.compare_mode, "agent")
        self.assertFalse(win.compare_pane.lbl_thinking.isHidden())
        user_quat = np.asarray(direction_to_quat(np.array([1.0, 1.0, 1.0])), dtype=np.float64)
        win._vp_scene.quat = tuple(float(v) for v in user_quat)
        win._sync_camera_left_to_right()  # what the left viewport's camera_changed does mid-drag

        gate.set()
        self.assertTrue(_process_until(self.app, lambda: not win._ai_busy))
        self.app.processEvents()
        self.assertIsNotNone(win._staged_agent_compare)
        self.assertTrue(np.allclose(self._quat(win._vp_scene), user_quat))
        self.assertTrue(np.allclose(self._quat(win.compare_viewport.scene), user_quat))  # synced view
        self.assertEqual(win.combo_backdrop.currentText(), backdrop0)
        self.assertTrue(win.chk_show_cell.isChecked())
        self.assertEqual(len(win._history), hist0)
        self.assertFalse(win._ai_user_explored_while_busy)

        win.discard_staged_agent_compare()
        self.assertFalse(win.is_compare_active())
        self.assertTrue(np.allclose(self._quat(win._vp_scene), user_quat))

    def test_unstageable_actions_fall_back_to_live_apply(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        fake = _FakeAgent(
            "White and bookmarked.",
            [{"action": "set_display", "backdrop": "White"}, {"action": "set_camera", "save_bookmark": "A"}],
        )
        self._patched(fake)
        self._send_and_wait(win, "White, then bookmark the view")
        self.assertIsNone(win._staged_agent_compare)
        self.assertFalse(win.is_compare_active())
        self.assertIn("Split Compare skipped", win.ai_chat_box.toPlainText())
        self.assertEqual(win.combo_backdrop.currentText(), "White")  # applied live as before

    # -- split staging: L1 structure edits --

    def _edit_actions(self) -> list[dict]:
        return [
            {
                "action": "edit_structure",
                "ops": [
                    {"kind": "delete_atoms", "params": {"indices": [0]}},
                    {"kind": "substitute_element", "params": {"indices": [0], "element": "Ag"}},
                    {"kind": "add_vacuum", "params": {"axis": 2, "vacuum": 10.0, "center": True}},
                ],
            }
        ]

    def test_l1_edit_staging_preview_and_apply_in_one_undo_step(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        fake = _FakeAgent("Removed one Cu, swapped one to Ag, added vacuum.", self._edit_actions())
        self._patched(fake)

        unit0 = win.doc.unit_structure
        n0 = len(unit0["symbols"])
        c0 = float(np.linalg.norm(np.asarray(unit0["cell"], dtype=float)[2]))
        hist0 = len(win._history)

        self._send_and_wait(win, "Make a Ag-doped slab with a vacancy")
        staged = win._staged_agent_compare
        self.assertIsNotNone(staged)
        edited = staged["l1_edited_unit"]
        self.assertEqual(len(edited["symbols"]), n0 - 1)
        self.assertIn("Ag", edited["symbols"])
        self.assertGreater(float(np.linalg.norm(np.asarray(edited["cell"], dtype=float)[2])), c0 + 5.0)
        self.assertFalse(win.compare_pane.btn_open_tab.isHidden())
        self.assertFalse(win.compare_pane.btn_apply.isHidden())
        self.assertIn("Ag", list(win.compare_viewport.scene.symbols))
        self.assertNotIn("Ag", list(win._vp_scene.symbols))
        # The document is untouched until Apply, and no ghost / Accept bar is shown
        self.assertIs(win.doc.unit_structure, unit0)
        self.assertEqual(win.doc.edit_journal, [])
        self.assertFalse(win.has_agent_edit_proposal)
        self.assertEqual(len(win._history), hist0)

        win.compare_pane.btn_apply.click()
        self.app.processEvents()
        self.assertFalse(win.is_compare_active())
        self.assertEqual([op.kind for op in win.doc.edit_journal], ["delete_atoms", "substitute_element", "add_vacuum"])
        self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 - 1)
        self.assertEqual(len(win._history), hist0 + 1)
        win.undo()
        self.assertEqual(win.doc.edit_journal, [])
        self.assertEqual(len(win.doc.unit_structure["symbols"]), n0)

    def test_l1_edit_open_tab_keeps_current_document(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        fake = _FakeAgent("Vacancy.", [{"action": "edit_structure", "ops": [{"kind": "delete_atoms", "params": {"indices": [0]}}]}])
        self._patched(fake)
        doc0 = win.doc
        n0 = len(doc0.unit_structure["symbols"])

        self._send_and_wait(win, "Make a vacancy")
        self.assertIsNotNone(win._staged_agent_compare)
        win.compare_pane.btn_open_tab.click()
        self.assertTrue(
            _process_until(
                self.app,
                lambda: len(win.open_documents) == 2
                and win.doc is not doc0
                and win.doc.unit_structure is not None
                and win._structure_cache is not None,
            )
        )
        self.assertFalse(win.is_compare_active())
        self.assertIsNone(win._staged_agent_compare)
        self.assertIsNot(win.doc, doc0)
        self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 - 1)
        self.assertEqual(doc0.edit_journal, [])
        self.assertEqual(len(doc0.unit_structure["symbols"]), n0)
        written = list((self.tmp / "derived").glob("*_proposed*.vasp"))
        self.assertEqual(len(written), 1)

    # -- stale guard + cancel --

    def test_opening_another_structure_drops_staged_proposal(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        fake = _FakeAgent("Proposal.", self._visual_actions())
        self._patched(fake)
        self._send_and_wait(win, "Try a white backdrop")
        self.assertIsNotNone(win._staged_agent_compare)

        self._open(win, PT)
        self.assertTrue(_process_until(self.app, lambda: win._staged_agent_compare is None and not win.is_compare_active()))
        self.assertIn("dropped", win.ai_chat_box.toPlainText())
        hist = len(win._history)
        self.assertFalse(win.apply_staged_agent_compare())
        self.assertEqual(len(win._history), hist)

    def test_apply_refuses_stale_proposal(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        fake = _FakeAgent("Proposal.", self._visual_actions())
        self._patched(fake)
        self._send_and_wait(win, "Try a white backdrop")
        self.assertIsNotNone(win._staged_agent_compare)
        backdrop0 = win.combo_backdrop.currentText()
        hist0 = len(win._history)
        win._staged_agent_compare["struct_ver"] = -99  # computed on another structure version
        self.assertFalse(win.apply_staged_agent_compare())
        self.assertIsNone(win._staged_agent_compare)
        self.assertFalse(win.is_compare_active())
        self.assertEqual(win.combo_backdrop.currentText(), backdrop0)
        self.assertEqual(len(win._history), hist0)

    def test_stop_cancels_thinking_pane_and_late_reply_is_ignored(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        fake = _FakeAgent("Late proposal.", self._visual_actions())
        self._patched(fake)
        backdrop0 = win.combo_backdrop.currentText()
        hist0 = len(win._history)

        gate = fake.hold()
        win.send_ai_message("Try a white backdrop")
        self.assertTrue(win.is_compare_active())
        win._on_ai_stop_clicked()
        self.assertFalse(win.is_compare_active())
        self.assertIsNone(win._staged_agent_compare)
        gate.set()
        _process_until(self.app, lambda: False, timeout_s=0.6)
        self.assertFalse(win.is_compare_active())
        self.assertIsNone(win._staged_agent_compare)
        self.assertEqual(win.combo_backdrop.currentText(), backdrop0)
        self.assertEqual(len(win._history), hist0)

    def test_auto_vision_stays_text_only_on_round_one_even_with_auto_director_enabled(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.set_ai_vision_mode("auto")
        win.chk_ai_auto_director.setChecked(True)
        win.chk_ai_split_compare.setChecked(False)

        calls: list[dict] = []

        def _two_round_turn(prov, prompt, image_path=None, cwd=None, model=None, cancel_event=None):
            calls.append({"image_path": image_path})
            if len(calls) == 1:
                return ("Switched to White.", [{"action": "set_display", "backdrop": "White"}], "")
            return ("Verified.", [{"action": "director_done", "summary": "ok"}], "")

        with (
            mock.patch("atmos_studio.qt_gui.window.run_agent_turn", side_effect=_two_round_turn, create=True),
            mock.patch("atmos_studio.qt_gui.agent_controller.run_agent_turn", side_effect=_two_round_turn),
        ):
            win.send_ai_message("Switch backdrop to White")
            self.assertTrue(_process_until(self.app, lambda: not win._ai_busy and len(calls) == 2, timeout_s=6.0))
        self.assertIsNone(calls[0]["image_path"])
        self.assertIsNotNone(calls[1]["image_path"])

    def test_combined_l1_edit_and_visual_action_preview_and_single_undo(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        orig_backdrop = win.combo_backdrop.currentText()
        n0 = len(win.doc.unit_structure["symbols"])
        hist0 = len(win._history)

        combined_actions = [
            {"action": "edit_structure", "ops": [{"kind": "substitute_element", "params": {"indices": [0], "element": "Ag"}}]},
            {"action": "set_display", "backdrop": "White", "atom_style_overrides": {"0": "ball-and-stick"}},
        ]
        fake = _FakeAgent("Substituted Ag and highlighted it on White.", combined_actions)
        self._patched(fake)
        self._send_and_wait(win, "Substitute atom 0 with Ag and show on white background")

        self.assertIsNotNone(win._staged_agent_compare)
        self.assertIn("Ag", list(win.compare_viewport.scene.symbols))
        self.assertEqual(win.compare_viewport.backdrop_mode, "white")
        self.assertEqual(win.combo_backdrop.currentText(), orig_backdrop)
        self.assertNotIn("Ag", list(win._vp_scene.symbols))

        win.compare_pane.btn_apply.click()
        self.app.processEvents()
        self.assertEqual(win.combo_backdrop.currentText(), "White")
        self.assertIn("Ag", win.doc.unit_structure["symbols"])
        self.assertEqual(len(win.doc.unit_structure["symbols"]), n0)
        self.assertEqual(win._custom_atom_styles.get(0), "ball_stick")
        self.assertEqual(len(win._history), hist0 + 1)

        win.undo()
        self.assertEqual(win.combo_backdrop.currentText(), orig_backdrop)
        self.assertNotIn("Ag", win.doc.unit_structure["symbols"])

    def test_sandbox_preserves_doc_identity_probes_and_shell_cutoff(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        orig_doc_struct = win.doc.structure
        win.doc.orphaned_probes = [{"kind": "distance", "uids": ["u1", "u2"]}]
        if hasattr(win, "spin_shell_cutoff"):
            win.spin_shell_cutoff.setValue(3.25)
        fake = _FakeAgent("Selected shell.", [{"action": "set_display", "backdrop": "White"}])
        self._patched(fake)
        self._send_and_wait(win, "Switch backdrop to White")

        self.assertIs(win.doc.structure, orig_doc_struct)
        self.assertEqual(win.doc.orphaned_probes, [{"kind": "distance", "uids": ["u1", "u2"]}])
        if hasattr(win, "spin_shell_cutoff"):
            self.assertAlmostEqual(float(win.spin_shell_cutoff.value()), 3.25, places=2)

    def test_agent_dock_compact_width_with_token_badge_and_action_buttons(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.resize(1024, 768)
        win.toggle_agent_panel(True)
        win.btn_ai_keep_turn.show()
        win.btn_ai_undo_turn.show()
        win._update_ai_token_badge(12850, vision=True)
        self.app.processEvents()
        inner = win.ai_scroll.widget()
        vp_w = win.ai_scroll.viewport().width()
        self.assertLessEqual(
            inner.minimumSizeHint().width(),
            vp_w,
            f"Agent dock overflowed with token badge visible: min_w={inner.minimumSizeHint().width()} > vp_w={vp_w}",
        )

    def test_sandbox_restores_doc_index_with_pinned_probe_and_keeps_user_sync_pref(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        win._selected_atoms = {0, 1}
        win.doc.set_structure(win._structure_cache)
        win.doc.selection = [0, 1]
        win.doc.add_probe("distance", indices=[0, 1], pinned=True)
        orig_rev = win.doc.revision
        orig_index = win.doc._index
        orig_sel = list(win.doc.selection)

        fake = _FakeAgent(
            "Delete atom 0 and top view.",
            [
                {"action": "edit_structure", "ops": [{"kind": "delete_atoms", "params": {"indices": [0]}}]},
                {"action": "set_camera", "preset": "side-oblique"},
            ],
        )
        self._patched(fake)
        self._send_and_wait(win, "Delete atom 0 and look from top")
        # P1 #1: doc._index, revision, and selection remain untouched after L1 edit sandbox with pinned probe
        self.assertIs(win.doc._index, orig_index)
        self.assertEqual(win.doc.revision, orig_rev)
        self.assertEqual(win.doc.selection, orig_sel)
        # P2 #1: camera-reorienting Agent proposal disables sync transiently without clobbering manual Compare sync
        self.assertFalse(win.compare_sync_enabled)
        win.discard_staged_agent_compare()
        self.assertTrue(win.compare_current_snapshot())
        self.assertTrue(win.compare_sync_enabled)

    def test_open_tab_on_nonperiodic_molecule_uses_extxyz(self) -> None:
        win = self._window()
        mol = EXAMPLES / "02_hbond_ring_water_ammonia.xyz"
        self._open(win, mol)
        win.chk_ai_split_compare.setChecked(True)
        doc0 = win.doc
        n0 = len(doc0.unit_structure["symbols"])
        fake = _FakeAgent("Removed one atom.", [{"action": "edit_structure", "ops": [{"kind": "delete_atoms", "params": {"indices": [0]}}]}])
        self._patched(fake)
        self._send_and_wait(win, "Delete atom 0")
        self.assertIsNotNone(win._staged_agent_compare)
        win.compare_pane.btn_open_tab.click()
        self.assertTrue(
            _process_until(
                self.app,
                lambda: len(win.open_documents) == 2
                and win.doc is not doc0
                and win.doc.unit_structure is not None,
            )
        )
        self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 - 1)
        written = list((self.tmp / "derived").glob("*_proposed*.extxyz"))
        self.assertEqual(len(written), 1)

    def test_combined_delete_and_use_selected_remaps_target_atom_uid(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        win._selected_atoms = {2}
        fake = _FakeAgent(
            "Deleted atom 0 and styled selected atom.",
            [
                {"action": "edit_structure", "ops": [{"kind": "delete_atoms", "params": {"indices": [0]}}]},
                {"action": "set_display", "use_selected": True, "atom_style": "ball-and-stick"},
            ],
        )
        self._patched(fake)
        self._send_and_wait(win, "Delete atom 0 and style the selected atom as ball-and-stick")
        self.assertIsNotNone(win._staged_agent_compare)
        win.compare_pane.btn_apply.click()
        self.app.processEvents()
        # Original atom 2 shifted to index 1 after deleting atom 0
        self.assertEqual(win._custom_atom_styles.get(1), "ball_stick")
        self.assertNotIn(2, win._custom_atom_styles)

    def test_sandbox_restores_dynamically_added_combo_items(self) -> None:
        win = self._window()
        self._open(win, CU)
        win.chk_ai_split_compare.setChecked(True)
        save_bg_before = [win.combo_save_bg.itemText(i) for i in range(win.combo_save_bg.count())]
        vectors_before = [win.combo_vectors.itemText(i) for i in range(win.combo_vectors.count())]
        fake = _FakeAgent(
            "Custom hex save_bg and vector source.",
            [{"action": "set_display", "save_bg": "#123456", "vectors": "custom_vec_key"}],
        )
        self._patched(fake)
        self._send_and_wait(win, "Use #123456 save background and custom_vec_key vectors")
        self.assertIsNotNone(win._staged_agent_compare)
        self.assertEqual([win.combo_save_bg.itemText(i) for i in range(win.combo_save_bg.count())], save_bg_before)
        self.assertEqual([win.combo_vectors.itemText(i) for i in range(win.combo_vectors.count())], vectors_before)
        win.discard_staged_agent_compare()
        self.assertEqual([win.combo_save_bg.itemText(i) for i in range(win.combo_save_bg.count())], save_bg_before)
        self.assertEqual([win.combo_vectors.itemText(i) for i in range(win.combo_vectors.count())], vectors_before)

    def test_trajectory_frame_step_drops_stale_staged_proposal(self) -> None:
        win = self._window()
        neb = EXAMPLES / "05_neb_diffusion_5frames.xyz"
        self._open(win, neb)
        win.chk_ai_split_compare.setChecked(True)
        fake = _FakeAgent("Highlight O.", [{"action": "set_element_colors", "colors": {"O": "#C0392B"}}])
        self._patched(fake)
        self._send_and_wait(win, "Color O red")
        self.assertTrue(win.is_compare_active())
        self.assertIsNotNone(win._staged_agent_compare)
        win.slider_frame.setValue(2)
        self.app.processEvents()
        self.assertFalse(win.is_compare_active())
        self.assertIsNone(win._staged_agent_compare)
        self.assertIn("dropped", win.ai_chat_box.toPlainText().lower())


class TestAgentSplitHelpers(unittest.TestCase):
    def test_downscale_and_badge_helpers(self) -> None:
        from PIL import Image
        from atmos_studio.qt_gui.agent_split_controller import (
            actions_reorient_camera,
            downscale_long_edge,
            format_token_badge,
            unstageable_action_kind,
        )

        small = Image.new("RGB", (300, 200))
        self.assertIs(downscale_long_edge(small), small)
        big = downscale_long_edge(Image.new("RGB", (1600, 900)))
        self.assertEqual(max(big.size), 512)
        self.assertAlmostEqual(big.size[0] / big.size[1], 1600 / 900, places=1)
        tall = downscale_long_edge(Image.new("RGB", (333, 1025)))
        self.assertLessEqual(max(tall.size), 512)

        self.assertEqual(format_token_badge(780, vision=False), "~780 tok · text")
        self.assertEqual(format_token_badge(1060, vision=True), "~1,060 tok · vision")

        self.assertEqual(unstageable_action_kind([{"action": "set_display"}]), "")
        self.assertEqual(unstageable_action_kind([{"action": "render_high_res"}]), "render_high_res")
        self.assertTrue(unstageable_action_kind([{"action": "set_camera", "boundary": [0, 1, 0, 1, 0, 1]}]))
        self.assertTrue(unstageable_action_kind([{"action": "cli", "cmd": "atmos convert a.vasp b.cif"}]))
        self.assertTrue(unstageable_action_kind([{"action": "cli", "cmd": "atmos render --replicate 2 2 1"}]))
        self.assertFalse(actions_reorient_camera([{"action": "set_display", "backdrop": "White"}]))
        self.assertTrue(actions_reorient_camera([{"action": "set_camera", "preset": "top"}]))
        self.assertTrue(actions_reorient_camera([{"action": "align_view", "hkl": [1, 1, 1]}]))
        self.assertTrue(actions_reorient_camera([{"action": "cli", "cmd": "atmos render --view side-oblique"}]))


class TestAgentSplitImports(unittest.TestCase):
    def test_qt_gui_import_stays_lazy(self) -> None:
        code = (
            "import sys\n"
            "import atmos_studio.qt_gui, atmos_studio.qt_gui.agent_split_controller, atmos_studio.qt_gui.agent_controller\n"
            "bad = ('ase', 'spglib', 'scipy', 'matplotlib', 'tkinter')\n"
            "hits = [m for m in sys.modules if any(m == p or m.startswith(p + '.') for p in bad)]\n"
            "assert not hits, hits\n"
            "print('AGENT_SPLIT_LAZY_OK')"
        )
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, env=env, check=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("AGENT_SPLIT_LAZY_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
