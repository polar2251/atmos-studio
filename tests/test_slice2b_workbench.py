"""Slice 2B · S3: Build Operations, project round-trip of the edit journal, edited export, ASE script,
multi-document tabs, and the Studio Agent L1 safety gate (stage -> ghost preview -> Accept/Reject)."""

from __future__ import annotations

import contextlib
import copy
import io
import os
from pathlib import Path
import runpy
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from atmos_studio.convert import structure_uids
from atmos_studio.core import extract_input_path
from atmos_studio.core.director import parse_director_actions
from atmos_studio.core.edit_journal import export_journal_as_ase_script, fixed_uids
from atmos_studio.core.edit_proposal import (
    composition_delta,
    ghost_geometry,
    propose_edits,
    split_structure_edit_actions,
)
from atmos_studio.qt_gui import HAS_PYSIDE6

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CU = EXAMPLES / "fcc_cu_bulk.cif"
CO_PT = EXAMPLES / "co_on_pt111.vasp"
NEB = EXAMPLES / "05_neb_diffusion_5frames.xyz"
CELL6 = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]


def _pt2() -> dict:
    return {
        "symbols": ["Pt", "Pt"],
        "positions": [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        "uids": [0, 1],
        "cell": CELL6,
        "has_cell": True,
        "pbc": [True, True, True],
    }


def _same_structure(a: dict, b: dict) -> bool:
    return (
        list(map(str, a["symbols"])) == list(map(str, b["symbols"]))
        and structure_uids(dict(a)) == structure_uids(dict(b))
        and np.array_equal(np.asarray(a["positions"], dtype=float), np.asarray(b["positions"], dtype=float))
    )


def _process_until(app, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


class TestEditProposalCore(unittest.TestCase):
    def test_split_forms_and_director_parse(self) -> None:
        others, ops = split_structure_edit_actions(
            [
                {"action": "set_display", "bonds": "none"},
                {"action": "edit_structure", "ops": [{"kind": "delete_atoms", "params": {"uids": [1]}}]},
                {"action": "add_atom", "element": "O", "position": [1.0, 1.0, 1.0]},
                {"action": "edit_structure", "kind": "supercell", "params": {"reps": [2, 1, 1]}},
            ]
        )
        self.assertEqual(others, [{"action": "set_display", "bonds": "none"}])
        self.assertEqual([o["kind"] for o in ops], ["delete_atoms", "add_atom", "make_supercell"])
        self.assertEqual(ops[1]["params"], {"element": "O", "position": [1.0, 1.0, 1.0]})
        with self.assertRaises(ValueError):
            split_structure_edit_actions([{"action": "edit_structure", "ops": [{"kind": "melt"}]}])

        parsed = parse_director_actions(
            [{"action": "set_display", "bonds": "none"}, {"action": "edit_structure", "kind": "delete_atoms", "params": {"uids": [0]}}]
        )
        self.assertEqual(len(parsed["exec_actions"]), 1)  # edits never reach the executable list
        self.assertEqual(parsed["edit_ops"], [{"kind": "delete_atoms", "params": {"uids": [0]}}])
        self.assertEqual(parsed["edit_error"], "")
        bad = parse_director_actions([{"action": "edit_structure", "ops": []}, {"action": "director_done"}])
        self.assertTrue(bad["edit_error"])
        self.assertEqual((bad["edit_ops"], bad["exec_actions"], bad["done"]), ([], [], True))

    def test_propose_diff_without_mutation(self) -> None:
        unit = _pt2()
        pristine = copy.deepcopy(unit)
        proposal = propose_edits(
            unit,
            [
                {"kind": "add_atom", "params": {"element": "O", "position": [0.0, 0.0, 2.0], "fractional": False}},
                {"kind": "add_atom", "params": {"element": "H", "position": [0.0, 0.0, 3.0], "fractional": False}},
            ],
        )
        self.assertTrue(_same_structure(unit, pristine))  # evaluated on a copy
        self.assertEqual(proposal.added_uids, [2, 3])
        self.assertTrue(proposal.summary.startswith("+H +O"), proposal.summary)
        self.assertIn("min dist", proposal.summary)
        self.assertIn("CLASH", proposal.summary)
        self.assertEqual([op.id for op in proposal.ops], ["proposal_1", "proposal_2"])
        self.assertEqual(composition_delta(["Pt", "C", "O"], ["Pt", "O", "O", "H"]), "+H +O −C")

        idx = propose_edits(unit, [{"kind": "delete_atoms", "params": {"indices": [1]}}])
        self.assertEqual(idx.deleted_uids, [1])
        with self.assertRaises(ValueError):
            propose_edits(unit, [{"kind": "delete_atoms", "params": {"indices": [5]}}])
        with self.assertRaises(ValueError):
            propose_edits(unit, [{"kind": "delete_atoms", "params": {"uids": [0]}}], n_frames=5)
        with self.assertRaises(ValueError):
            propose_edits(unit, [])

    def test_ghost_geometry_in_display_space(self) -> None:
        unit = _pt2()
        # Display = unit replicated along +a, shifted by +1 Å in x (e.g. an origin shift)
        display = {
            "symbols": ["Pt", "Pt", "Pt", "Pt"],
            "positions": [[1.0, 0, 0], [4.0, 0, 0], [7.0, 0, 0], [10.0, 0, 0]],
            "uids": [0, 1, 0, 1],
            "image_shifts": [(0, 0, 0), (0, 0, 0), (1, 0, 0), (1, 0, 0)],
            "cell": CELL6,
            "has_cell": True,
        }
        proposal = propose_edits(
            unit,
            [
                {"kind": "delete_atoms", "params": {"uids": [1]}},
                {"kind": "add_atom", "params": {"element": "O", "position": [0.0, 0.0, 2.0], "fractional": False}},
            ],
        )
        ghost = ghost_geometry(proposal, display)
        self.assertEqual(ghost.deleted, [1, 3])  # every periodic copy
        self.assertEqual(len(ghost.added), 1)
        np.testing.assert_allclose(ghost.added[0][0], [1.0, 0.0, 2.0])  # carries the display shift
        self.assertEqual(ghost.added[0][1], "O")
        moved = ghost_geometry(propose_edits(unit, [{"kind": "translate_atoms", "params": {"uids": [0], "delta": [0, 0, 1.0]}}]), display)
        self.assertEqual(len(moved.moved), 2)
        np.testing.assert_allclose(moved.moved[0][1], [1.0, 0.0, 1.0])
        capped = ghost_geometry(proposal, display, max_markers=1)
        self.assertEqual((len(capped.deleted) + len(capped.added), capped.truncated), (1, 2))

    def test_ase_script_compiles(self) -> None:
        unit = _pt2()
        proposal = propose_edits(
            unit,
            [
                {"kind": "set_fixed_atoms", "params": {"uids": [0], "fixed": [True, True, True], "mode": "set"}},
                {"kind": "make_supercell", "params": {"reps": [2, 1, 1]}},
                {"kind": "add_vacuum", "params": {"axis": 2, "vacuum": 10.0, "center": True}},
            ],
        )
        text = export_journal_as_ase_script(proposal.ops, source_path="in.vasp", output_path="out.vasp")
        compile(text, "edits.py", "exec")
        self.assertIn("SOURCE = 'in.vasp'", text)


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestSlice2BWorkbench(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_s3_test_settings_")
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
        self._tmp = tempfile.TemporaryDirectory(prefix="atmos_s3_")
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # -- helpers --

    def _window(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.chk_auto_preview.setChecked(False)
        return win

    def _wait_loaded(self, win, path: Path) -> None:
        self.assertTrue(
            _process_until(
                self.app,
                lambda: win._structure_cache is not None
                and win._vp_scene is not None
                and win._last_loaded_structure_path == str(path)
                and win._edit_base_path == str(path),
            ),
            f"{path.name} did not load",
        )

    def _open(self, path: Path = CU):
        win = self._window()
        win.open_path(str(path))
        self._wait_loaded(win, path)
        win.viewport.resize(900, 640)
        return win

    @staticmethod
    def _close(win) -> None:
        win.confirm_unsaved_edits = False
        win.close()

    @staticmethod
    def _select(win, order: list[int]) -> None:
        win._selected_atoms = set(order)
        win._selection_order = list(order)
        win._sync_selection_and_alphas()

    @staticmethod
    def _key(win, key) -> None:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        win.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))

    @staticmethod
    def _shortcut(win, text: str):
        from PySide6.QtGui import QShortcut

        found = [s for s in win.findChildren(QShortcut) if s.key().toString() == text]
        assert len(found) == 1, f"{text}: {len(found)} shortcuts"
        return found[0]

    # -- Build Operations --

    def test_build_operations_panel_defaults_and_supercell(self) -> None:
        win = self._open()
        panel = win.build_operations_panel
        self.assertTrue(win.sec_build_ops.isAncestorOf(panel))
        self.assertEqual(panel.supercell_params(), {"reps": [2, 1, 1]})
        self.assertEqual(panel.cleave_params(), {"hkl": [1, 1, 1], "layers": 4, "vacuum": 10.0})
        self.assertEqual(panel.vacuum_params(), {"axis": 2, "vacuum": 10.0, "center": True})
        self.assertIn("distinct from Display Boundary", panel.btn_supercell.toolTip())
        self.assertEqual(panel.fixed_text, "None fixed")
        self.assertFalse(panel.btn_export_script.isEnabled())
        self.assertEqual(panel.btn_export_script.toolTip(), "Make at least one structure edit first")
        self.assertNotIn("rgba", panel.styleSheet())

        n0 = len(win.doc.unit_structure["symbols"])
        panel.btn_supercell.click()
        self.assertEqual(win.doc.edit_journal[-1].kind, "make_supercell")
        self.assertEqual(len(win.doc.unit_structure["symbols"]), 2 * n0)
        self.assertTrue(win.doc.dirty)
        self.assertEqual(win.sec_build_ops._badge_text, "1 op")
        self.assertTrue(panel.btn_export_script.isEnabled())
        win.undo()
        self.assertEqual(len(win.doc.unit_structure["symbols"]), n0)
        self.assertEqual(win.doc.edit_journal, [])
        self._close(win)

    def test_constraints_badge_and_clear(self) -> None:
        win = self._open()
        panel = win.build_operations_panel
        self._select(win, [0])
        win._sync_editing_state()
        self.assertTrue(panel.btn_fix_sel.isEnabled())
        panel.btn_fix_sel.click()
        self.assertEqual(len(fixed_uids(win.doc.unit_structure)), 1)
        self.assertEqual(panel.fixed_text, "1 fixed")
        panel.btn_unfix_sel.click()
        self.assertEqual(panel.fixed_text, "None fixed")
        panel.spin_bottom_layers.setValue(1)
        panel.btn_fix_bottom.click()
        n_fixed = len(fixed_uids(win.doc.unit_structure))
        self.assertGreater(n_fixed, 0)
        self.assertEqual(panel.fixed_text, f"{n_fixed} fixed")
        panel.btn_clear_fixed.click()
        self.assertEqual(panel.fixed_text, "None fixed")
        self.assertEqual(win.doc.edit_journal[-1].params["mode"], "clear")
        self._close(win)

    def test_build_operations_disabled_for_trajectory(self) -> None:
        win = self._window()
        win.open_path(str(NEB))
        self.assertTrue(_process_until(self.app, lambda: win._structure_cache is not None and len(win._trajectory_frames) > 1))
        win._sync_editing_state()
        panel = win.build_operations_panel
        for btn in (panel.btn_supercell, panel.btn_cleave, panel.btn_vacuum, panel.btn_niggli, panel.btn_fix_bottom):
            self.assertFalse(btn.isEnabled())
            self.assertIn("single structure", btn.toolTip())
        # The agent gate refuses gracefully as well
        with self.assertRaises(ValueError):
            win.stage_agent_edit_proposal([{"kind": "delete_atoms", "params": {"uids": [0]}}])
        self.assertFalse(win.has_agent_edit_proposal)
        self._close(win)

    # -- project round-trip --

    def test_project_round_trip_replays_journal(self) -> None:
        win = self._open()
        win._commit_edit("delete_atoms", {"uids": [0]})
        win._fix_bottom_layers(1)
        self.assertTrue(win.doc.dirty)
        self.assertTrue(win.btn_open.dirty)
        saved_unit = copy.deepcopy(win.doc.unit_structure)
        out = win.save_project_file(self.tmp / "cu_edit")
        self.assertFalse(win.doc.dirty)
        self.assertFalse(win.btn_open.dirty)
        self._close(win)

        win2 = self._window()
        win2.open_path(str(out))
        self.assertTrue(
            _process_until(self.app, lambda: win2._project_path is not None and len(win2.doc.edit_journal) == 2)
        )
        self.assertFalse(win2.doc.dirty)
        self.assertFalse(win2.btn_open.dirty)
        self.assertEqual(win2.editing_chip.text(), "EDITING · 2 ops")
        self.assertTrue(_same_structure(win2.doc.unit_structure, saved_unit))
        self.assertEqual(win2._edit_block_reason(), "")
        # Editing and undo keep working on the restored journal
        win2._commit_edit("delete_atoms", {"uids": [structure_uids(dict(win2.doc.unit_structure))[0]]})
        self.assertEqual(len(win2.doc.edit_journal), 3)
        self.assertTrue(win2.doc.dirty)
        win2.undo()
        self.assertEqual(len(win2.doc.edit_journal), 2)
        self.assertFalse(win2.doc.dirty)
        script = win2.export_edit_script(self.tmp / "restored")
        self.assertEqual(script.suffix, ".py")
        self._close(win2)

    def test_unsaved_guard_helper(self) -> None:
        win = self._open()
        asked: list[str] = []
        win._ask_unsaved_edits = lambda title, n, action: asked.append(action) or "cancel"
        self.assertTrue(win._resolve_unsaved_edits("open another file"))  # clean document
        win._commit_edit("delete_atoms", {"uids": [0]})
        self.assertTrue(win._resolve_unsaved_edits("x"))  # guard off (tests / headless)
        win.confirm_unsaved_edits = True
        self.assertFalse(win._resolve_unsaved_edits("open another file"))
        self.assertFalse(win.open_path_checked(CO_PT))
        self.assertEqual(win._edit_base_path, str(CU))
        win._ask_unsaved_edits = lambda *a: "save"
        win.save_project = lambda: self.tmp / "p.atmos.json"
        self.assertTrue(win._resolve_unsaved_edits("x"))
        win.save_project = lambda: None  # Save dialog cancelled
        self.assertFalse(win._resolve_unsaved_edits("x"))
        win._ask_unsaved_edits = lambda *a: "discard"
        self.assertTrue(win._resolve_unsaved_edits("x"))
        self.assertEqual(asked, ["open another file", "open another file"])

        from PySide6.QtGui import QCloseEvent

        win._ask_unsaved_edits = lambda *a: "cancel"
        ev = QCloseEvent()
        win.closeEvent(ev)
        self.assertFalse(ev.isAccepted())
        self.assertFalse(win._closing)
        self._close(win)

    # -- export --

    def test_export_edited_unit_with_selective_dynamics(self) -> None:
        win = self._open()
        n_unit = len(win.doc.unit_structure["symbols"])
        win._commit_edit("delete_atoms", {"uids": [0]})
        win._fix_bottom_layers(1)
        ctx = win._export_structure_context()
        self.assertTrue(ctx["edited"])
        self.assertEqual(ctx["unit_atom_count"], n_unit - 1)
        self.assertEqual(ctx["stem"], f"{CU.stem}_edited")
        out = self.tmp / "cu_edited.vasp"
        summary = win.export_structure(out, fmt="poscar")
        self.assertEqual(summary["atom_count"], n_unit - 1)
        self.assertIn("Selective dynamics", out.read_text(encoding="utf-8"))
        from ase.io import read

        exported = read(str(out))
        self.assertEqual(len(exported), n_unit - 1)
        self.assertTrue(exported.constraints)  # bottom layer written back as constraints
        self._close(win)

    def test_ase_script_export_runs(self) -> None:
        win = self._open()
        win._sync_edit_script_action()
        self.assertFalse(win._act_export_edit_script.isEnabled())
        self.assertEqual(win._act_export_edit_script.toolTip(), "Make at least one structure edit first")
        with self.assertRaises(ValueError):
            win.export_edit_script(self.tmp / "none.py")
        win._commit_edit("make_supercell", {"reps": [2, 1, 1]})
        win._commit_edit("delete_atoms", {"uids": [0]})
        win._sync_edit_script_action()
        self.assertTrue(win._act_export_edit_script.isEnabled())
        script = win.export_edit_script(self.tmp / "cu_edits")
        self.assertEqual(script.name, "cu_edits.py")
        text = script.read_text(encoding="utf-8")
        compile(text, str(script), "exec")
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(str(script), run_name="__main__")
        prepared = self.tmp / "cu_edits_prepared.vasp"
        self.assertTrue(prepared.is_file())
        from ase.io import read

        self.assertEqual(len(read(str(prepared))), len(win.doc.unit_structure["symbols"]))
        self._close(win)

    # -- multi-document tabs --

    def test_tabs_switch_preserves_workspace(self) -> None:
        win = self._open()
        strip = win.doc_tab_strip
        self.assertTrue(strip.isHidden())  # one document: top bar unchanged
        win._commit_edit("delete_atoms", {"uids": [0]})
        self._select(win, [1])
        doc_a, hist_a = win.doc, win._history
        n_a = len(win._structure_cache["symbols"])
        self.assertTrue(win.open_in_new_tab(CO_PT))
        self._wait_loaded(win, CO_PT)
        self.assertEqual((len(win.open_documents), win.active_document_index), (2, 1))
        self.assertFalse(strip.isHidden())
        self.assertEqual(len(strip.chips), 2)
        self.assertTrue(strip.chips[1].active)
        self.assertTrue(strip.chips[0].dirty)  # tab A carries unsaved edits
        self.assertIsNot(win.doc, doc_a)
        self.assertEqual(win.doc.edit_journal, [])
        self.assertNotIn("rgba", strip.styleSheet())

        self.assertTrue(win.switch_document(0))
        self.assertIs(win.doc, doc_a)
        self.assertIs(win._history, hist_a)
        self.assertEqual(len(win._structure_cache["symbols"]), n_a)
        self.assertEqual(win._selected_atoms, {1})
        self.assertEqual(win.editing_chip.text(), "EDITING · 1 op")
        self.assertEqual(win._edit_block_reason(), "")
        win.undo()  # tab A's own history
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(win.switch_document(1))
        self.assertEqual(win._edit_base_path, str(CO_PT))
        self.assertEqual(extract_input_path(win.entry_input.text()), str(CO_PT))
        self.assertLess(win.btn_open.maximumWidth(), 270)  # tab mode: the document pill gives up width
        self._close(win)

    def test_cleave_to_new_tab_and_cap(self) -> None:
        win = self._open()
        bulk = win.doc
        bulk_unit = copy.deepcopy(bulk.unit_structure)
        win.build_operations_panel.btn_cleave.click()
        self.app.processEvents()
        self.assertEqual((len(win.open_documents), win.active_document_index), (1, 0))
        self.assertEqual(bulk.edit_journal[-1].kind, "cleave_surface")
        self.assertTrue(bulk.dirty)
        win.undo()
        self.app.processEvents()
        self.assertTrue(_same_structure(bulk.unit_structure, bulk_unit))
        self.assertEqual(bulk.edit_journal, [])

        self.assertTrue(win.cleave_to_new_tab({"hkl": [1, 1, 1], "layers": 4, "vacuum": 10.0}))
        self.assertEqual((len(win.open_documents), win.active_document_index), (2, 1))
        slab = win.doc
        self.assertIsNot(slab, bulk)
        self.assertEqual(slab.edit_journal[-1].kind, "cleave_surface")
        self.assertTrue(slab.dirty)
        self.assertTrue(_same_structure(bulk.unit_structure, bulk_unit))  # bulk tab untouched
        self.assertEqual(bulk.edit_journal, [])
        self.assertIn("(111) slab", win.doc_tab_strip.chips[1].full_title)
        self.assertEqual(win._edit_block_reason(), "")
        self.assertEqual(win.btn_open._filename, win.doc_tab_strip.chips[1].full_title)

        self.assertTrue(win.switch_document(0))
        self.assertIs(win.doc, bulk)
        self.assertTrue(win.cleave_to_new_tab({"hkl": [1, 0, 0], "layers": 2, "vacuum": 8.0}))
        self.assertEqual(len(win.open_documents), 3)
        self.assertFalse(win.cleave_to_new_tab({"hkl": [1, 1, 0], "layers": 2, "vacuum": 8.0}))
        self.assertEqual(len(win.open_documents), 3)
        self.assertIn("close one", win.lbl_status.text())
        self.assertFalse(win.open_in_new_tab(CO_PT))
        self.assertEqual(len(win.open_documents), 3)
        self._close(win)

    def test_close_tabs_prompt_and_welcome(self) -> None:
        win = self._open()
        win.cleave_to_new_tab({"hkl": [1, 1, 1], "layers": 4, "vacuum": 10.0})
        win.confirm_unsaved_edits = True
        win._ask_unsaved_edits = lambda *a: "cancel"
        self.assertFalse(win.close_document())  # dirty slab: cancelled
        self.assertEqual(len(win.open_documents), 2)
        win._ask_unsaved_edits = lambda *a: "discard"
        self.assertTrue(win.close_document())
        self.assertEqual((len(win.open_documents), win.active_document_index), (1, 0))
        self.assertEqual(win._edit_base_path, str(CU))
        self.assertIs(win.canvas_stack.currentWidget(), win.viewport)
        self.assertTrue(win.doc_tab_strip.isHidden())
        self.assertTrue(win.close_document())  # clean bulk: no prompt, back to Welcome
        self.assertIs(win.canvas_stack.currentWidget(), win.welcome_widget)
        self.assertIsNone(win._structure_cache)
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(win.editing_chip.isHidden())
        self._close(win)

    # -- agent safety gate --

    def test_agent_gate_stage_reject_accept_undo(self) -> None:
        from PySide6.QtCore import Qt

        win = self._open()
        ops = [{"kind": "add_atom", "params": {"element": "O", "position": [0.9, 0.9, 0.0], "fractional": False}}]
        unit_obj = win.doc.unit_structure
        pristine = copy.deepcopy(unit_obj)
        n0 = len(unit_obj["symbols"])

        proposal = win.stage_agent_edit_proposal(ops)
        self.assertTrue(win.has_agent_edit_proposal)
        self.assertTrue(proposal.summary.startswith("+O"))
        self.assertEqual(win.doc.edit_journal, [])
        self.assertIs(win.doc.unit_structure, unit_obj)
        self.assertEqual(len(win.viewport.ghost_preview.added), 1)
        self.assertFalse(win.agent_edit_bar.isHidden())
        self.assertEqual(win.agent_edit_bar.summary, proposal.summary)
        self.assertNotIn("rgba", win.agent_edit_bar.styleSheet())

        self._shortcut(win, "Esc").activated.emit()  # Reject
        self.assertFalse(win.has_agent_edit_proposal)
        self.assertIsNone(win.viewport.ghost_preview)
        self.assertTrue(win.agent_edit_bar.isHidden())
        self.assertIs(win.doc.unit_structure, unit_obj)
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))
        self.assertFalse(win.doc.dirty)

        win.stage_agent_edit_proposal(ops)
        from PySide6.QtWidgets import QApplication as _QApp
        if _QApp.focusWidget() is not None:
            _QApp.focusWidget().clearFocus()
        self._key(win, Qt.Key.Key_Return)  # Accept
        self.assertFalse(win.has_agent_edit_proposal)
        self.assertEqual(len(win.doc.edit_journal), 1)
        self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 + 1)
        self.assertTrue(win.doc.dirty)
        win.undo()  # one Ctrl+Z step
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))
        self._close(win)

    def test_agent_gate_batch_is_one_undo_step_and_goes_stale(self) -> None:
        win = self._open()
        pristine = copy.deepcopy(win.doc.unit_structure)
        applied = win.apply_ai_actions(
            [
                {
                    "action": "edit_structure",
                    "ops": [
                        {"kind": "delete_atoms", "params": {"indices": [0]}},
                        {"kind": "substitute_element", "params": {"indices": [0], "element": "Ag"}},
                    ],
                }
            ]
        )
        self.assertEqual(applied, 0)  # staged, nothing applied
        self.assertTrue(win.has_agent_edit_proposal)
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(win.agent_edit_bar.btn_accept.isEnabled())
        win.agent_edit_bar.btn_accept.click()
        self.assertEqual([op.kind for op in win.doc.edit_journal], ["delete_atoms", "substitute_element"])
        win.undo()
        self.assertEqual(win.doc.edit_journal, [])
        self.assertTrue(_same_structure(win.doc.unit_structure, pristine))

        # A proposal is bound to the document state it was computed on
        win.stage_agent_edit_proposal([{"kind": "delete_atoms", "params": {"uids": [1]}}])
        win._commit_edit("delete_atoms", {"uids": [2]})
        self.assertFalse(win.has_agent_edit_proposal)
        self.assertEqual(len(win.doc.edit_journal), 1)
        self._close(win)

    def test_s3_review_regressions(self) -> None:
        from unittest import mock

        win = self._open()
        # 1. Agent deleting every atom must be rejected cleanly
        all_uids = list(win.doc.unit_structure["uids"])
        with self.assertRaisesRegex(ValueError, "at least one atom"):
            win.stage_agent_edit_proposal([{"kind": "delete_atoms", "params": {"uids": all_uids}}])

        # 2. Staged Agent bar must not be covered by status_toast
        win.stage_agent_edit_proposal([{"kind": "add_atom", "params": {"element": "O", "position": [0.0, 0.0, 2.5]}}])
        self.assertFalse(win.agent_edit_bar.isHidden())
        self.assertTrue(win.status_toast.isHidden())
        win.reject_agent_edit_proposal()

        # 3. Active tool (move) is preserved across tab switch, and invalid .atmos.json rolls back new tab
        win.set_active_tool("move")
        self.assertEqual(win.viewport.active_tool, "move")
        bad_proj = self.tmp / "broken.atmos.json"
        bad_proj.write_text("{not valid json", encoding="utf-8")
        with mock.patch("atmos_studio.qt_gui.window.QMessageBox.critical"):
            ok = win.open_in_new_tab(bad_proj)
        self.assertFalse(ok)
        self.assertEqual(len(win.open_documents), 1)
        self.assertEqual(win.viewport.active_tool, "move")

        # 4. Cleave to new tab, then opening a new file into the slab tab clears custom slab title
        self.assertTrue(win.cleave_to_new_tab({"hkl": [1, 1, 1], "layers": 2, "vacuum": 6.0}))
        self.assertEqual(len(win.open_documents), 2)
        self.assertIn("slab", win._document_display_name())
        self.assertIs(win.data_drawer._doc, win.doc)
        # Switching back to tab 0 restores "move" tool and rebinds DataDrawer._doc
        win.switch_document(0)
        self.assertEqual(win.viewport.active_tool, "move")
        self.assertIs(win.data_drawer._doc, win.doc)
        win.switch_document(1)
        self.assertIs(win.data_drawer._doc, win.doc)
        # Open a cell-less XYZ into tab 1 -> clears slab title and disables cell-requiring Build Ops
        mol_xyz = self.tmp / "h2.xyz"
        mol_xyz.write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n", encoding="utf-8")
        win.open_path(str(mol_xyz))
        self._wait_loaded(win, mol_xyz)
        self.assertEqual(win._document_display_name(), "h2.xyz")
        self.assertFalse(win.build_operations_panel.btn_supercell.isEnabled())
        self.assertFalse(win.build_operations_panel.btn_cleave.isEnabled())
        self.assertTrue(win.build_operations_panel.btn_fix_bottom.isEnabled())

        # 5. Mixed visual + edit_structure in apply_ai_actions validates visual first, then stages edit
        win.switch_document(0)
        applied = win.apply_ai_actions(
            [
                {"action": "set_display", "backdrop": "White"},
                {"action": "edit_structure", "ops": [{"kind": "substitute_element", "params": {"indices": [0], "element": "Ag"}}]},
            ]
        )
        self.assertGreaterEqual(applied, 1)
        self.assertTrue(win.has_agent_edit_proposal)
        self.assertEqual(win.doc.edit_journal, [])
        win.reject_agent_edit_proposal()
        self._close(win)


if __name__ == "__main__":
    unittest.main()
