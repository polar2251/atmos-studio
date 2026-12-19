"""Viewport editing tools: G Move gizmo, B Build, Del, the editing chrome, and L1 refresh / unified undo."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from atmos_studio.convert import structure_uids
from atmos_studio.core.edit_journal import fixed_uids
from atmos_studio.core.edit_tools import (
    CARTESIAN_LABELS,
    LATTICE_LABELS,
    axis_drag_distance,
    covalent_radius,
    display_indices_for_uids,
    editing_chip_text,
    fixed_display_indices,
    format_delta_readout,
    gizmo_axes,
    hit_test_gizmo,
    normalize_element,
    outward_direction,
    placement_on_atom,
    rotate_edit_params,
    translate_edit_params,
    unit_point_from_display,
    unit_uids_for_display,
    unproject_ortho,
    unproject_persp,
)
from atmos_studio.qt_gui import HAS_PYSIDE6

CELL4 = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]


def _mic(vec, cell) -> np.ndarray:
    """Minimum-image Cartesian vector for a periodic cell (rows a, b, c)."""
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    frac = np.asarray(vec, dtype=np.float64) @ np.linalg.inv(c)
    frac -= np.round(frac)
    return frac @ c


def _unit_pos(unit: dict, uid: int) -> np.ndarray:
    uids = structure_uids(dict(unit))
    return np.asarray(unit["positions"], dtype=np.float64)[uids.index(int(uid))]


def _unit_symbol(unit: dict, uid: int) -> str:
    return str(unit["symbols"][structure_uids(dict(unit)).index(int(uid))])


class TestEditToolsLogic(unittest.TestCase):
    def test_normalize_element_and_radius(self) -> None:
        self.assertEqual(normalize_element("pt"), "Pt")
        self.assertEqual(normalize_element(" o "), "O")
        self.assertIsNone(normalize_element("Xx"))
        self.assertIsNone(normalize_element(""))
        self.assertIsNone(normalize_element("X"))  # Z = 0 dummy
        self.assertGreater(covalent_radius("C"), 0.5)
        with self.assertRaises(ValueError):
            covalent_radius("Qq")

    def test_display_unit_identity_under_replication(self) -> None:
        display = {
            "symbols": ["Pt", "Pt", "C", "C"],
            "positions": [[0.5, 0.5, 0.5], [4.5, 0.5, 0.5], [2.0, 0.5, 0.5], [6.0, 0.5, 0.5]],
            "uids": [0, 0, 1, 1],
            "image_shifts": [(0, 0, 0), (1, 0, 0), (0, 0, 0), (1, 0, 0)],
            "cell": CELL4,
            "has_cell": True,
        }
        unit = {
            "symbols": ["Pt", "C"],
            "positions": [[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]],
            "uids": [0, 1],
            "cell": CELL4,
            "has_cell": True,
            "fixed_axes": [[True, True, True], [False, False, False]],
        }
        self.assertEqual(unit_uids_for_display(display, [1, 3, 0, 9]), [0, 1])
        self.assertEqual(unit_uids_for_display(display, [3], unit), [1])
        self.assertEqual(display_indices_for_uids(display, [0]), [0, 1])
        self.assertEqual(display_indices_for_uids(display, [0, 1], home_only=True), [0, 2])
        self.assertEqual(fixed_display_indices(display, unit), [0, 1])
        # A point next to the +a copy maps back next to the unit atom
        pt = unit_point_from_display([5.5, 0.5, 0.5], display, unit, 1)
        np.testing.assert_allclose(pt, [1.5, 0.5, 0.5])
        with self.assertRaises(ValueError):
            unit_point_from_display([0, 0, 0], display, unit, 7)

    def test_gizmo_axes_and_screen_math(self) -> None:
        axes, labels, mode = gizmo_axes("lattice", None)
        self.assertEqual((labels, mode), (CARTESIAN_LABELS, "cartesian"))
        np.testing.assert_allclose(axes, np.eye(3))
        tilted = [[4.0, 0, 0], [2.0, 3.0, 0], [0, 0, 5.0]]
        axes, labels, mode = gizmo_axes("lattice", tilted)
        self.assertEqual((labels, mode), (LATTICE_LABELS, "lattice"))
        np.testing.assert_allclose(np.linalg.norm(axes, axis=1), [1, 1, 1])
        np.testing.assert_allclose(axes[1], np.array([2.0, 3.0, 0]) / np.hypot(2.0, 3.0))

        sv = np.array([0.0, -20.0])  # +y points up on screen
        self.assertAlmostEqual(axis_drag_distance((0.0, -30.0), sv), 1.5)
        self.assertAlmostEqual(axis_drag_distance((25.0, 0.0), sv), 0.0)  # perpendicular motion
        self.assertEqual(axis_drag_distance((10.0, 10.0), (0.0, 0.0)), 0.0)  # axis facing the camera

        origin = (100.0, 100.0)
        tips = [(160.0, 100.0), (100.0, 40.0), (101.0, 101.0)]  # z points at the camera
        self.assertEqual(hit_test_gizmo((130.0, 104.0), origin, tips), 0)
        self.assertEqual(hit_test_gizmo((97.0, 70.0), origin, tips), 1)
        self.assertIsNone(hit_test_gizmo((140.0, 140.0), origin, tips))
        self.assertIsNone(hit_test_gizmo((101.0, 101.0), origin, [tips[2]]))

    def test_param_builders_and_text(self) -> None:
        p = translate_edit_params([3, 4], [0.1, 0, 0])
        self.assertEqual(p, {"uids": [3, 4], "delta": [0.1, 0.0, 0.0], "fractional": False})
        self.assertTrue(translate_edit_params([3], [0.5, 0, 0], lattice=True, cell=CELL4)["fractional"])
        with self.assertRaises(ValueError):
            translate_edit_params([3], [0.5, 0, 0], lattice=True, cell=None)
        with self.assertRaises(ValueError):
            translate_edit_params([3], [0.5, 0])
        r = rotate_edit_params([1, 2], "z", 30)
        self.assertEqual((r["axis"], r["angle_deg"]), ([0.0, 0.0, 1.0], 30.0))
        with self.assertRaises(ValueError):
            rotate_edit_params([1], "W", 10)
        self.assertEqual(format_delta_readout(0.42, "X"), "ΔX +0.42 Å")
        self.assertEqual(format_delta_readout(0.42, "a", lattice_length=4.0), "Δa +0.42 Å (+0.105)")
        self.assertEqual(editing_chip_text("move", 0), "EDITING · Move")
        self.assertEqual(editing_chip_text("build", 0), "EDITING · Build")
        self.assertEqual(editing_chip_text("select", 1), "EDITING · 1 op")
        self.assertEqual(editing_chip_text("move", 3), "EDITING · 3 ops")

    def test_build_placement(self) -> None:
        # Lone atom: fallback (toward the viewer)
        d = outward_direction([[0, 0, 0]], ["Pt"], 0, [0, 0, 2.0])
        np.testing.assert_allclose(d, [0, 0, 1])
        # Neighbour on -x: place along +x at r_cov(C) + r_cov(H)
        pos = [[0, 0, 0], [-1.1, 0, 0]]
        spot = placement_on_atom(pos, ["C", "H"], 0, "H", [0, 0, 1])
        np.testing.assert_allclose(spot / np.linalg.norm(spot), [1, 0, 0], atol=1e-9)
        self.assertAlmostEqual(float(np.linalg.norm(spot)), covalent_radius("C") + covalent_radius("H"))
        # Outward normal facing away from the viewer: prefer the viewer's side
        d = outward_direction(pos, ["C", "H"], 0, [-1.0, 0, 0.05])
        self.assertLess(float(d[0]), 0.0)
        # Symmetric shell (both sides): buried site -> fallback
        d = outward_direction([[0, 0, 0], [-1.1, 0, 0], [1.1, 0, 0]], ["C", "H", "H"], 0, [0, 1, 0])
        np.testing.assert_allclose(d, [0, 1, 0])
        # Periodic cell: a neighbour across the boundary counts through its minimum image
        box = [[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]]
        pos = [[0.2, 5.0, 5.0], [9.1, 5.0, 5.0]]  # H sits 1.1 Å to the -x side via the boundary
        np.testing.assert_allclose(outward_direction(pos, ["C", "H"], 0, [0, 0, 1]), [0, 0, 1])
        np.testing.assert_allclose(outward_direction(pos, ["C", "H"], 0, [0, 0, 1], cell=box), [1, 0, 0], atol=1e-9)

    def test_unproject_round_trip(self) -> None:
        right, up, back = np.eye(3)
        target = np.array([1.0, 1.0, 1.0])
        world = np.array([2.0, 3.0, -0.5])
        ppa, fw, fh = 10.0, 200.0, 100.0
        sx = fw * 0.5 + float(np.dot(world - target, right)) * ppa
        sy = fh * 0.5 - float(np.dot(world - target, up)) * ppa
        got = unproject_ortho(sx, sy, fw, fh, target=target, right=right, up=up, back=back, px_per_a=ppa, plane_point=world)
        np.testing.assert_allclose(got, world)

        cam = np.array([0.0, 0.0, 20.0])
        focal = 500.0
        rel = world - cam
        z = -float(np.dot(rel, back))
        sx = fw * 0.5 + float(np.dot(rel, right)) * focal / z
        sy = fh * 0.5 - float(np.dot(rel, up)) * focal / z
        got = unproject_persp(sx, sy, fw, fh, cam_pos=cam, right=right, up=up, back=back, focal_px=focal, plane_point=world)
        np.testing.assert_allclose(got, world, atol=1e-9)
        behind = unproject_persp(
            fw / 2, fh / 2, fw, fh, cam_pos=cam, right=right, up=up, back=back, focal_px=focal, plane_point=[0, 0, 40.0]
        )
        self.assertIsNone(behind)


def _process_until(app, predicate, timeout_s: float = 6.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestEditWidgets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_tool_rail_order_separator_and_width(self) -> None:
        from atmos_studio.qt_gui.widgets import ToolRail

        rail = ToolRail()
        self.assertEqual(list(rail.buttons), ["select", "measure", "move", "build"])
        self.assertIsNotNone(rail.separator)
        lay = rail.layout()
        order = [lay.itemAt(i).widget() for i in range(lay.count()) if lay.itemAt(i).widget() is not None]
        self.assertEqual(order.index(rail.separator), order.index(rail.buttons["move"]) - 1)
        self.assertLessEqual(rail.width(), 48)
        emitted: list[str] = []
        rail.tool_selected.connect(emitted.append)
        rail.set_active_tool("build")  # programmatic: no echo
        self.assertEqual(emitted, [])
        self.assertTrue(rail.buttons["build"].isChecked())
        self.assertFalse(rail.buttons["select"].isChecked())
        for tool in ("move", "build"):
            rail.buttons[tool].grab()  # icon paint path runs without error

    def test_document_pill_dirty_dot(self) -> None:
        from atmos_studio.qt_gui.widgets import DocumentPillButton

        pill = DocumentPillButton()
        # Short filename stays well below the pill's 264 px cap so the dot's extra width shows in sizeHint
        pill.set_document_info("Cu.cif", "4 atoms")
        self.assertEqual(pill._dirty_dot_space(), 0.0)
        w0 = pill.sizeHint().width()
        pill.setToolTip("owned by the window")
        pill.set_dirty(True)
        self.assertTrue(pill.dirty)
        self.assertGreater(pill.sizeHint().width(), w0)
        self.assertEqual(pill.toolTip(), "owned by the window")
        pill.grab()
        pill.set_dirty(False)
        self.assertEqual(pill.sizeHint().width(), w0)

    def test_editing_chip_state_and_menu(self) -> None:
        from atmos_studio.qt_gui.edit_widgets import EditingChip

        chip = EditingChip()
        chip.set_state("EDITING · 2 ops", "moved 1 atom · CLASH 1", warn=True, can_undo=True, can_revert=True)
        self.assertEqual(chip.text(), "EDITING · 2 ops")
        self.assertTrue(chip.warn)
        self.assertIn("CLASH", chip.toolTip())
        self.assertNotIn("rgba", chip.styleSheet())
        menu = chip.build_menu()
        labels = [a.text() for a in menu.actions() if not a.isSeparator()]
        self.assertEqual(
            labels,
            ["moved 1 atom · CLASH 1", "Undo Last Edit", "Revert All Edits", "Export Edit Journal as ASE Script (.py)..."],
        )
        self.assertFalse(menu.actions()[0].isEnabled())
        fired: list[str] = []
        chip.revert_all_requested.connect(lambda: fired.append("revert"))
        chip.export_script_requested.connect(lambda: fired.append("script"))
        by_text = {a.text(): a for a in menu.actions() if not a.isSeparator()}
        by_text["Revert All Edits"].trigger()
        by_text["Export Edit Journal as ASE Script (.py)..."].trigger()
        self.assertEqual(fired, ["revert", "script"])
        chip.set_state("EDITING · Move", "", warn=False, can_undo=False, can_revert=False)
        self.assertFalse(chip.warn)

    def test_tool_options_pill_pages_and_signals(self) -> None:
        from atmos_studio.qt_gui.edit_widgets import ToolOptionsPill

        pill = ToolOptionsPill()
        pill.set_tool("move")
        self.assertFalse(pill.move_page.isHidden())
        self.assertTrue(pill.build_page.isHidden())
        modes: list[str] = []
        pill.gizmo_mode_changed.connect(modes.append)
        pill.btn_lat.click()
        self.assertEqual((pill.gizmo_mode, modes), ("lattice", ["lattice"]))
        self.assertEqual([lbl.text() for lbl in pill.delta_labels], ["a", "b", "c"])
        pill.set_gizmo_mode("cartesian")  # programmatic: no emit
        self.assertEqual(modes, ["lattice"])
        self.assertEqual(pill.delta_spins[0].suffix(), " Å")
        moves: list[object] = []
        pill.move_requested.connect(moves.append)
        pill.delta_spins[2].setValue(0.5)
        pill.btn_move.click()
        self.assertEqual(moves, [[0.0, 0.0, 0.5]])
        rots: list[tuple] = []
        pill.rotate_requested.connect(lambda a, d: rots.append((a, d)))
        pill.combo_rot_axis.setCurrentText("Y")
        pill.btn_rotate.click()
        self.assertEqual(rots, [("Y", 15.0)])

        pill.set_tool("build")
        self.assertFalse(pill.build_page.isHidden())
        elements: list[str] = []
        rejected: list[str] = []
        pill.element_changed.connect(elements.append)
        pill.element_rejected.connect(rejected.append)
        pill.element_buttons["O"].click()
        self.assertEqual((pill.element, elements), ("O", ["O"]))
        pill.entry_element.setText("pt")
        pill.entry_element.editingFinished.emit()
        self.assertEqual(pill.element, "Pt")
        pill.entry_element.setText("Qq")
        pill.entry_element.editingFinished.emit()
        self.assertEqual((pill.element, rejected), ("Pt", ["Qq"]))
        self.assertEqual(pill.entry_element.text(), "Pt")
        actions: list[str] = []
        pill.action_changed.connect(actions.append)
        pill.action_buttons["delete"].click()
        self.assertEqual((pill.action, actions), ("delete", ["delete"]))


@unittest.skipUnless(HAS_PYSIDE6, "PySide6 is not installed")
class TestEditingWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication

        cls._qs_tmp_dir = tempfile.TemporaryDirectory(prefix="atmos_edit_test_settings_")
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

    # -- helpers --

    def _open_cu(self):
        from atmos_studio.qt_gui import AtomicStudioQtWindow

        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.chk_auto_preview.setChecked(False)
        self.assertTrue(win.tool_rail.isHidden())  # Welcome: no rail
        self.assertTrue(win.editing_chip.isHidden())
        cu_p = Path(__file__).resolve().parents[1] / "examples" / "fcc_cu_bulk.cif"
        win.open_path(str(cu_p))
        self.assertTrue(
            _process_until(
                self.app,
                lambda: win._structure_cache is not None
                and win._vp_scene is not None
                and win.doc.base_unit_structure is not None,
            )
        )
        win.viewport.resize(900, 640)
        self.assertEqual(win._edit_block_reason(), "")
        return win

    @staticmethod
    def _select(win, order: list[int]) -> None:
        win._selected_atoms = set(order)
        win._selection_order = list(order)
        win._sync_selection_and_alphas()

    @staticmethod
    def _key(win, key, mods=None) -> None:
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent

        ev = QKeyEvent(QEvent.Type.KeyPress, key, mods or Qt.KeyboardModifier.NoModifier)
        win.keyPressEvent(ev)

    @staticmethod
    def _shortcut(win, text: str):
        from PySide6.QtGui import QShortcut

        found = [s for s in win.findChildren(QShortcut) if s.key().toString() == text]
        assert len(found) == 1, f"{text}: {len(found)} shortcuts"
        return found[0]

    @staticmethod
    def _mouse(vp, kind: str, x: float, y: float, mods=None) -> None:
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        types = {
            "press": QEvent.Type.MouseButtonPress,
            "move": QEvent.Type.MouseMove,
            "release": QEvent.Type.MouseButtonRelease,
            "double": QEvent.Type.MouseButtonDblClick,
        }
        btn = Qt.MouseButton.NoButton if kind == "move" else Qt.MouseButton.LeftButton
        buttons = Qt.MouseButton.NoButton if kind == "release" else Qt.MouseButton.LeftButton
        p = QPointF(x, y)
        ev = QMouseEvent(types[kind], p, vp.mapToGlobal(p), btn, buttons, mods or Qt.KeyboardModifier.NoModifier)
        getattr(vp, {"press": "mousePressEvent", "move": "mouseMoveEvent", "release": "mouseReleaseEvent", "double": "mouseDoubleClickEvent"}[kind])(ev)

    def _replicate_2x(self, win) -> None:
        n = len(win._structure_cache["symbols"])
        win.spin_rep_x.setValue(2.0)
        win._schedule_inspect()
        self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) == 2 * n))

    # -- tests --

    def test_rail_shortcuts_and_chrome(self) -> None:
        from PySide6.QtCore import Qt

        win = self._open_cu()
        try:
            vp = win.viewport
            self._key(win, Qt.Key.Key_G)
            self.assertEqual((vp.active_tool, win.tool_rail.active_tool), ("move", "move"))
            self.assertFalse(win.editing_chip.isHidden())
            self.assertEqual(win.editing_chip.text(), "EDITING · Move")
            self.assertFalse(win.tool_options_pill.isHidden())
            self.assertEqual(win.tool_options_pill.tool, "move")
            self.assertTrue(vp.edit_frame_visible)
            # Chip and pill stack in the top-left corner without overlapping
            chip_g, pill_g = win.editing_chip.geometry(), win.tool_options_pill.geometry()
            self.assertGreaterEqual(pill_g.top(), chip_g.bottom())
            self.assertLessEqual(pill_g.right(), vp.width())

            self._key(win, Qt.Key.Key_B)
            self.assertEqual(vp.active_tool, "build")
            self.assertEqual(win.editing_chip.text(), "EDITING · Build")
            self.assertEqual(win.tool_options_pill.tool, "build")

            self._shortcut(win, "Ctrl+E").activated.emit()
            self.assertEqual(vp.active_tool, "build")

            self._shortcut(win, "Esc").activated.emit()
            self.assertEqual(vp.active_tool, "select")
            self.assertTrue(win.editing_chip.isHidden())  # no edits: chip leaves with the tool
            self.assertTrue(win.tool_options_pill.isHidden())
            self.assertFalse(vp.edit_frame_visible)

            self._key(win, Qt.Key.Key_M)
            self.assertEqual(vp.active_tool, "measure")
            self._key(win, Qt.Key.Key_V)
            self.assertEqual(vp.active_tool, "select")
            self.assertFalse(win.btn_open.dirty)

            # An edit keeps the chip on V and lights the dirty dot
            self._select(win, [0])
            win.tool_options_pill.set_element("O")
            win._substitute_selected()
            self.assertEqual(len(win.doc.edit_journal), 1)
            self.assertFalse(win.editing_chip.isHidden())
            self.assertEqual(win.editing_chip.text(), "EDITING · 1 op")
            self.assertTrue(win.tool_options_pill.isHidden())
            self.assertTrue(win.btn_open.dirty)
        finally:
            win.close()
            self.app.processEvents()

    def test_multi_frame_guard(self) -> None:
        win = self._open_cu()
        try:
            frame = dict(win._structure_cache)
            win.set_active_tool("move")
            win._trajectory_frames = [frame, dict(frame), dict(frame)]
            win.doc.n_frames = 3
            win.doc.set_base_unit_structure(None)
            win._sync_editing_state()
            self.assertEqual(win.viewport.active_tool, "select")
            self.assertEqual(win.tool_rail.active_tool, "select")
            win.set_active_tool("move")
            self.assertEqual(win.viewport.active_tool, "select")
            self.assertIn("loaded 3 frames", win.lbl_status.text())
            self._select(win, [0])
            win.lbl_status.setText("")
            self.assertIsNone(win._delete_selected_atoms())
            self.assertIn("loaded 3 frames", win.lbl_status.text())
            self.assertEqual(win.doc.edit_journal, [])
            self.assertFalse(win.selection_context_card.btn_delete.isEnabled())
        finally:
            win.close()
            self.app.processEvents()

    def test_right_click_cancels_gizmo_drag_and_probes_table_blocks_atom_delete(self) -> None:
        from PySide6.QtCore import QPointF, Qt
        from PySide6.QtGui import QKeyEvent, QMouseEvent

        win = self._open_cu()
        try:
            vp = win.viewport
            self._select(win, [0])
            win.set_active_tool("move")
            origin, tips, vecs = vp.gizmo_screen_geometry()
            k_long = int(np.argmax([np.linalg.norm(np.asarray(t) - origin) for t in tips]))
            grab = origin + 0.6 * (np.asarray(tips[k_long]) - origin)
            axis = vp.gizmo_axis_at(*grab)
            self.assertIsNotNone(axis)
            self.assertTrue(vp._begin_gizmo_drag(axis, QPointF(grab[0], grab[1])))
            # Right-click mid-drag must cancel cleanly and suppress the trailing context menu
            rc = QMouseEvent(
                QMouseEvent.Type.MouseButtonPress,
                QPointF(grab[0], grab[1]),
                QPointF(grab[0], grab[1]),
                Qt.MouseButton.RightButton,
                Qt.MouseButton.RightButton,
                Qt.KeyboardModifier.NoModifier,
            )
            vp.mousePressEvent(rc)
            self.assertIsNone(vp._gizmo_drag_axis)
            self.assertTrue(vp._suppress_context_menu)
            self.assertEqual(win.doc.edit_journal, [])

            # Undo back to 0 ops must clear doc.dirty and pill dirty dot
            win._substitute_selected("Ag")
            self.assertTrue(win.doc.dirty)
            self.assertTrue(win.btn_open.dirty)
            win.undo()
            self.assertFalse(win.doc.dirty)
            self.assertFalse(win.btn_open.dirty)

            # Del when Probes table has focus must NOT delete atoms
            if hasattr(win, "data_drawer") and hasattr(win.data_drawer, "probes_table"):
                win.data_drawer.show()
                win.data_drawer.probes_table.setFocus()
                self.app.processEvents()
                n_before = len(win.doc.unit_structure["symbols"])
                ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
                win.keyPressEvent(ev)
                self.assertEqual(len(win.doc.unit_structure["symbols"]), n_before)
        finally:
            win.close()
            self.app.processEvents()

    def test_gizmo_drag_commits_one_op_and_one_undo_step(self) -> None:
        win = self._open_cu()
        try:
            vp = win.viewport
            unit0 = win.doc.unit_structure
            self._select(win, [0])
            win.set_active_tool("move")
            self.assertIsNotNone(vp.edit_gizmo)
            uid = unit_uids_for_display(win._structure_cache, [0])[0]
            start = _unit_pos(unit0, uid)
            np.testing.assert_allclose(vp.edit_gizmo["center"], win._vp_scene.positions[0])

            origin, tips, vecs = vp.gizmo_screen_geometry()
            k_long = int(np.argmax([np.linalg.norm(np.asarray(t) - origin) for t in tips]))
            grab = origin + 0.6 * (np.asarray(tips[k_long]) - origin)
            axis = vp.gizmo_axis_at(*grab)
            self.assertIsNotNone(axis)
            target = grab + np.asarray(vecs[axis])  # exactly +1 Å along the grabbed axis

            self._mouse(vp, "press", *grab)
            self.assertTrue(vp.gizmo_dragging)
            self._mouse(vp, "move", *(grab + 0.5 * np.asarray(vecs[axis])))
            self._mouse(vp, "move", *target)
            self.assertIn("+1.00 Å", vp.edit_readout)
            self.assertEqual(win.doc.edit_journal, [])  # live preview only
            self._mouse(vp, "release", *target)

            self.assertEqual(len(win.doc.edit_journal), 1)
            op = win.doc.edit_journal[0]
            self.assertEqual(op.kind, "translate_atoms")
            np.testing.assert_allclose(op.params["delta"], vp.edit_gizmo["axes"][axis] * 1.0, atol=1e-9)
            moved = _unit_pos(win.doc.unit_structure, uid)
            cell = win.doc.unit_structure["cell"]
            np.testing.assert_allclose(_mic(moved - start - op.params["delta"], cell), 0.0, atol=1e-6)
            self.assertEqual(unit_uids_for_display(win._structure_cache, sorted(win._selected_atoms)), [uid])

            win.undo()
            self.assertEqual(win.doc.edit_journal, [])
            np.testing.assert_allclose(_mic(_unit_pos(win.doc.unit_structure, uid) - start, cell), 0.0, atol=1e-9)
            win.redo()
            self.assertEqual(len(win.doc.edit_journal), 1)

            # A press-release without motion commits nothing
            origin, tips, _vecs = vp.gizmo_screen_geometry()
            grab = origin + 0.6 * (np.asarray(tips[k_long]) - origin)
            self._mouse(vp, "press", *grab)
            self._mouse(vp, "release", *grab)
            self.assertEqual(len(win.doc.edit_journal), 1)

            # Esc during a drag restores the preview and commits nothing
            self._mouse(vp, "press", *grab)
            self._mouse(vp, "move", *(grab + np.asarray(_vecs[axis])))
            self._shortcut(win, "Esc").activated.emit()
            self.assertFalse(vp.gizmo_dragging)
            self.assertEqual(vp.active_tool, "move")
            self._mouse(vp, "release", *grab)
            self.assertEqual(len(win.doc.edit_journal), 1)
        finally:
            win.close()
            self.app.processEvents()

    def test_pill_translate_cart_lattice_rotate_and_clash(self) -> None:
        win = self._open_cu()
        try:
            unit = win.doc.unit_structure
            cell = np.asarray(unit["cell"], dtype=np.float64)
            uids = structure_uids(dict(unit))
            self._select(win, display_indices_for_uids(win._structure_cache, [uids[0]], home_only=True))
            win.set_active_tool("move")

            start = _unit_pos(unit, uids[0])
            win._on_move_requested([0.25, 0.0, 0.0])
            np.testing.assert_allclose(_mic(_unit_pos(win.doc.unit_structure, uids[0]) - start - [0.25, 0, 0], cell), 0, atol=1e-9)

            win.tool_options_pill.btn_lat.click()
            self.assertEqual(win._edit_gizmo_mode, "lattice")
            self.assertEqual(win.viewport.edit_gizmo["labels"], LATTICE_LABELS)
            before = _unit_pos(win.doc.unit_structure, uids[0])
            win._on_move_requested([0.5, 0.0, 0.0])
            op = win.doc.edit_journal[-1]
            self.assertTrue(op.params["fractional"])
            np.testing.assert_allclose(_mic(_unit_pos(win.doc.unit_structure, uids[0]) - before - 0.5 * cell[0], cell), 0, atol=1e-9)

            win._on_move_requested([0.0, 0.0, 0.0])  # zero offset refused
            self.assertEqual(len(win.doc.edit_journal), 2)

            # Rotate a pair about Z through its centroid: their separation is kept
            pair = display_indices_for_uids(win._structure_cache, uids[:2], home_only=True)
            self._select(win, pair)
            u = win.doc.unit_structure
            # rotate_atoms makes the pair contiguous by minimum image, so compare minimum-image separations
            d0 = np.linalg.norm(_mic(_unit_pos(u, uids[0]) - _unit_pos(u, uids[1]), cell))
            win._on_rotate_requested("Z", 90.0)
            self.assertEqual(win.doc.edit_journal[-1].kind, "rotate_atoms")
            u = win.doc.unit_structure
            d1 = np.linalg.norm(_mic(_unit_pos(u, uids[0]) - _unit_pos(u, uids[1]), cell))
            self.assertAlmostEqual(float(d1), float(d0), places=6)
            win._on_rotate_requested("Z", 0.0)  # zero angle refused
            self.assertEqual(win.doc.edit_journal[-1].kind, "rotate_atoms")
            n_ops = len(win.doc.edit_journal)

            # Clash: drive uid0 to 0.5 Å from uid1 -> amber chip and CLASH in the summary
            win.tool_options_pill.btn_cart.click()
            self._select(win, display_indices_for_uids(win._structure_cache, [uids[0]], home_only=True))
            u = win.doc.unit_structure
            gap = _mic(_unit_pos(u, uids[1]) - _unit_pos(u, uids[0]), cell)
            delta = gap - 0.5 * gap / np.linalg.norm(gap)
            win._on_move_requested(delta.tolist())
            self.assertEqual(len(win.doc.edit_journal), n_ops + 1)
            self.assertGreater(win._last_edit_clash, 0)
            self.assertTrue(win.editing_chip.warn)
            self.assertIn("CLASH", win.editing_chip.summary)
            self.assertNotIn("CLASH 0", win.editing_chip.summary)
        finally:
            win.close()
            self.app.processEvents()

    def test_build_add_on_atom_and_on_empty_canvas(self) -> None:
        win = self._open_cu()
        try:
            vp = win.viewport
            n0 = len(win.doc.unit_structure["symbols"])
            cell = win.doc.unit_structure["cell"]
            win.set_active_tool("build")
            win.tool_options_pill.set_element("H")
            self.assertEqual(win.tool_options_pill.action, "add")

            target_uid = unit_uids_for_display(win._structure_cache, [0])[0]
            vp._queue_build_click(0, 10.0, 10.0)
            self.assertTrue(vp._flush_pending_build_click())
            unit = win.doc.unit_structure
            self.assertEqual(len(unit["symbols"]), n0 + 1)
            added = win.doc.edit_journal[-1]
            self.assertEqual((added.kind, added.params["element"]), ("add_atom", "H"))
            new_uid = [u for u in structure_uids(dict(unit)) if u not in structure_uids(dict(win.doc.base_unit_structure))][0]
            bond = np.linalg.norm(_mic(_unit_pos(unit, new_uid) - _unit_pos(unit, target_uid), cell))
            self.assertAlmostEqual(float(bond), covalent_radius("Cu") + covalent_radius("H"), places=6)
            # The new atom becomes the selection
            sel_uids = unit_uids_for_display(win._structure_cache, sorted(win._selected_atoms))
            self.assertEqual(sel_uids, [new_uid])

            # Empty canvas: a point on the view plane through the selection
            fx0, fy0, fw, fh = vp.frame_rect()
            vp._queue_build_click(-1, fx0 + fw * 0.5 + 5.0, fy0 + fh * 0.5 + 5.0)
            vp._flush_pending_build_click()
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 + 2)
            self.assertEqual(len(win.doc.edit_journal), 2)

            # Non-add action on empty space only clears the selection
            win.tool_options_pill.set_action("fix")
            win._on_build_clicked(-1, 5.0, 5.0)
            self.assertEqual(win._selected_atoms, set())
            self.assertEqual(len(win.doc.edit_journal), 2)

            win.undo()  # selection clear
            self.assertEqual(len(win.doc.edit_journal), 2)
            win.undo()
            win.undo()
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n0)
        finally:
            win.close()
            self.app.processEvents()

    def test_build_double_click_substitutes_and_click_is_deferred(self) -> None:
        win = self._open_cu()
        try:
            vp = win.viewport
            win.set_active_tool("build")
            win.tool_options_pill.set_element("Pt")
            vp._queue_build_click(1, 10.0, 10.0)
            self.assertTrue(vp.cancel_pending_build_click())  # a double-click replaces the pending click
            self.assertFalse(vp._flush_pending_build_click())
            uid = unit_uids_for_display(win._structure_cache, [1])[0]
            vp.build_double_clicked.emit(1)
            self.assertEqual(win.doc.edit_journal[-1].kind, "substitute_element")
            self.assertEqual(_unit_symbol(win.doc.unit_structure, uid), "Pt")
            self.assertEqual(len(win.doc.edit_journal), 1)
            vp.build_double_clicked.emit(1)  # already Pt: no op
            self.assertEqual(len(win.doc.edit_journal), 1)
            # Switching tools drops a held click
            vp._queue_build_click(1, 10.0, 10.0)
            win.set_active_tool("select")
            self.assertFalse(vp._flush_pending_build_click())
        finally:
            win.close()
            self.app.processEvents()

    def test_context_card_fix_unfix_focus_and_delete(self) -> None:
        from PySide6.QtCore import Qt

        win = self._open_cu()
        try:
            card = win.selection_context_card
            self.assertTrue(card.isHidden())
            self._select(win, [0])
            self.assertFalse(card.isHidden())
            self.assertTrue(card.btn_fix.isEnabled())
            self.assertEqual(card.btn_fix.text(), "Fix")
            uid = unit_uids_for_display(win._structure_cache, [0])[0]

            card.btn_fix.click()
            self.assertEqual(win.doc.edit_journal[-1].kind, "set_fixed_atoms")
            self.assertIn(uid, fixed_uids(win.doc.unit_structure))
            self.assertIn(0, win.viewport.fixed_atom_indices)
            self.assertEqual(card.btn_fix.text(), "Unfix")
            self.assertIn("1 fixed", card.lbl_meta.text())
            win.viewport.grab()  # fixed markers paint offscreen

            card.btn_fix.click()
            self.assertNotIn(uid, fixed_uids(win.doc.unit_structure))
            self.assertEqual(win.viewport.fixed_atom_indices, [])

            card.btn_focus.click()  # camera only: no edit
            self.assertEqual(len(win.doc.edit_journal), 2)

            n0 = len(win.doc.unit_structure["symbols"])
            win.tool_options_pill.set_element("N")
            self._select(win, [0])
            card.btn_substitute.click()
            self.assertEqual(_unit_symbol(win.doc.unit_structure, uid), "N")

            self._select(win, [0])
            self._key(win, Qt.Key.Key_Delete)
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 - 1)
            self.assertNotIn(uid, structure_uids(dict(win.doc.unit_structure)))
            self.assertEqual(win._selected_atoms, set())

            # Deleting every atom is refused
            self._select(win, list(range(len(win._structure_cache["symbols"]))))
            card.btn_delete.click()
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 - 1)
        finally:
            win.close()
            self.app.processEvents()

    def test_replicated_display_maps_edits_to_unit_uids(self) -> None:
        from PySide6.QtCore import Qt

        win = self._open_cu()
        try:
            n_unit = len(win.doc.unit_structure["symbols"])
            self._replicate_2x(win)
            disp = win._structure_cache
            shifts = [tuple(s) for s in disp["image_shifts"]]
            copy_idx = next(i for i, s in enumerate(shifts) if s != (0, 0, 0))
            uid = int(disp["uids"][copy_idx])

            # Translate a periodic copy: both copies follow, the unit gets one op
            self._select(win, [copy_idx])
            win.set_active_tool("move")
            self.assertEqual(sorted(win.viewport.edit_preview_indices), display_indices_for_uids(disp, [uid]))
            win._on_move_requested([0.0, 0.0, 0.2])
            self.assertEqual(win.doc.edit_journal[-1].params["uids"], [uid])
            self.assertEqual(len(win._structure_cache["symbols"]), 2 * n_unit)
            sel_uids = unit_uids_for_display(win._structure_cache, sorted(win._selected_atoms))
            self.assertEqual(sel_uids, [uid])  # the selection follows by uid

            # Del on a periodic copy deletes its unit atom (and so both copies)
            win.set_active_tool("select")
            self._select(win, display_indices_for_uids(win._structure_cache, [uid])[-1:])
            self._key(win, Qt.Key.Key_Delete)
            self.assertEqual(win.doc.edit_journal[-1].params["uids"], [uid])
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n_unit - 1)
            self.assertEqual(len(win._structure_cache["symbols"]), 2 * (n_unit - 1))
            self.assertNotIn(uid, [int(u) for u in win._structure_cache["uids"]])

            # Boundary change after an edit re-expands the edited unit (no disk re-read)
            win.spin_rep_x.setValue(1.0)
            win._schedule_inspect()
            self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) == n_unit - 1))
            self.assertEqual(len(win.doc.edit_journal), 2)
        finally:
            win.close()
            self.app.processEvents()

    def test_interleaved_undo_redo_and_revert_all(self) -> None:
        win = self._open_cu()
        try:
            n0 = len(win.doc.unit_structure["symbols"])
            uid0 = unit_uids_for_display(win._structure_cache, [0])[0]
            win.tool_options_pill.set_element("O")
            self._select(win, [0])
            win._substitute_selected()  # S1: edit cursor 1
            self.assertEqual(_unit_symbol(win.doc.unit_structure, uid0), "O")

            self._select(win, [1])
            win._record_history_snapshot()  # S2: view-only change, cursor still 1
            win._delete_selected_atoms()  # S3: edit cursor 2
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 - 1)

            win.undo()  # -> S2
            self.assertEqual((len(win.doc.edit_journal), len(win.doc.unit_structure["symbols"])), (1, n0))
            self.assertEqual(win._selected_atoms, {1})
            win.undo()  # -> S1 (no edit change)
            self.assertEqual(len(win.doc.edit_journal), 1)
            win.undo()  # -> load state
            self.assertEqual(win.doc.edit_journal, [])
            self.assertEqual(_unit_symbol(win.doc.unit_structure, uid0), "Cu")
            win.redo()
            win.redo()
            win.redo()
            self.assertEqual(len(win.doc.edit_journal), 2)
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 - 1)

            # Chip "Revert All Edits" is itself undoable
            win.editing_chip.revert_all_requested.emit()
            self.assertEqual(win.doc.edit_journal, [])
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n0)
            self.assertTrue(win.editing_chip.isHidden())  # Select tool with 0 ops
            win.undo()
            self.assertEqual(len(win.doc.edit_journal), 2)

            # Chip "Undo Last Edit" steps one op back
            win.editing_chip.undo_last_requested.emit()
            self.assertEqual(len(win.doc.edit_journal), 1)

            # Reset Scene keeps the edited structure
            win.reset_scene()
            self.assertTrue(_process_until(self.app, lambda: len(win._structure_cache["symbols"]) == n0))
            self.assertEqual(len(win.doc.edit_journal), 1)
            self.assertEqual(_unit_symbol(win.doc.unit_structure, uid0), "O")
        finally:
            win.close()
            self.app.processEvents()

    def test_undo_across_a_dropped_edit_branch_replays_the_journal(self) -> None:
        win = self._open_cu()
        try:
            n0 = len(win.doc.unit_structure["symbols"])
            uid0 = unit_uids_for_display(win._structure_cache, [0])[0]
            win.tool_options_pill.set_element("O")
            self._select(win, [0])
            win._substitute_selected()  # S1: [A]
            op_a = win.doc.edit_journal[0].id
            win.editing_chip.undo_last_requested.emit()  # S2: [] (A on the Document's redo branch)
            self.assertEqual(win.doc.edit_journal, [])
            self._select(win, [1])
            win._delete_selected_atoms()  # S3: [B]; the new edit drops A from the redo branch
            op_b = win.doc.edit_journal[0].id
            self.assertNotEqual(op_a, op_b)

            win.undo()  # -> S2
            self.assertEqual(win.doc.edit_journal, [])
            win.undo()  # -> S1: A is replayed from the snapshot, not B
            self.assertEqual([op.id for op in win.doc.edit_journal], [op_a])
            self.assertEqual(_unit_symbol(win.doc.unit_structure, uid0), "O")
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n0)
            win.redo()
            win.redo()  # -> S3
            self.assertEqual([op.id for op in win.doc.edit_journal], [op_b])
            self.assertEqual(len(win.doc.unit_structure["symbols"]), n0 - 1)
        finally:
            win.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
