"""Regression tests for GUI bar de-duplication across TopBar, MCP Live, Bottom Drawer, Selection & Inspector."""

from __future__ import annotations

import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QRectF
from PySide6.QtWidgets import QApplication, QLabel, QPushButton

from atmos_studio.core.document import Document
from atmos_studio.qt_gui.data_drawer import ATOMS_TAB, FRAMES_TAB
from atmos_studio.qt_gui.widgets import CollapsibleSection, SectionHeader
from atmos_studio.qt_gui.window import AtomicStudioQtWindow

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "examples"


def _wait_until(app: QApplication, predicate, timeout_s: float = 8.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


class TestGuiBarDedup(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _make_window(self) -> AtomicStudioQtWindow:
        win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
        win.resize(1360, 860)
        win.show()
        self.app.processEvents()
        return win

    def test_topbar_mcp_toggle_multitab_compact_and_render_menu(self) -> None:
        win = self._make_window()
        try:
            # 1. Welcome: McpLiveBar collapsed behind TopBar '● MCP' badge; minimal center (no Welcome/Open/Examples/MCP clutter)
            self.assertTrue(win.mcp_live_bar.isHidden())
            self.assertFalse(win.btn_mcp_live.isChecked())
            self.assertFalse(hasattr(win.welcome_widget, "btn_welcome_mcp"))
            self.assertFalse(hasattr(win.welcome_widget, "lbl_title"))
            self.assertFalse(hasattr(win.welcome_widget, "btn_welcome_open"))
            self.assertFalse(hasattr(win.welcome_widget, "btn_welcome_examples"))
            self.assertFalse(hasattr(win.welcome_widget, "open_requested"))
            self.assertFalse(hasattr(win.welcome_widget, "examples_requested"))
            self.assertNotIn("below", win.welcome_widget.lbl_prompt.text().lower())
            self.assertFalse(
                any(lbl.text().strip().lower() == "welcome" for lbl in win.welcome_widget.findChildren(QLabel))
            )
            self.assertFalse(
                any(
                    ("open structure" in b.text().lower()) or ("examples" in b.text().lower())
                    for b in win.welcome_widget.findChildren(QPushButton)
                )
            )
            self.assertTrue(win.btn_open.isVisible())
            doc_actions = win._doc_menu.actions()
            self.assertIn(win._act_open_file, doc_actions)
            self.assertIn(win._recent_menu.menuAction(), doc_actions)
            self.assertIn(win._examples_menu.menuAction(), doc_actions)
            self.assertEqual(len(win._example_actions), 6)
            self.assertTrue(win.btn_copy_mcp_config.isEnabled())

            # Welcome recent_host hides on empty list and shows clickable recent chip when populated
            co = EXAMPLES_DIR / "co_on_pt111.vasp"
            neb = EXAMPLES_DIR / "05_neb_diffusion_5frames.xyz"
            win.welcome_widget.set_recent_files([])
            self.app.processEvents()
            self.assertTrue(win.welcome_widget.recent_host.isHidden())
            win.welcome_widget.set_recent_files([str(co)])
            self.app.processEvents()
            self.assertFalse(win.welcome_widget.recent_host.isHidden())
            self.assertEqual(len(win.welcome_widget._recent_buttons), 1)

            # Clicking TopBar MCP badge toggles & pins McpLiveBar
            win.btn_mcp_live.click()
            self.app.processEvents()
            self.assertFalse(win.mcp_live_bar.isHidden())
            self.assertTrue(win.btn_mcp_live.isChecked())
            win.btn_mcp_live.click()
            self.app.processEvents()
            self.assertTrue(win.mcp_live_bar.isHidden())
            self.assertFalse(win.btn_mcp_live.isChecked())

            # 2. Render chevron opens Export dropdown directly without switching tabs
            opened: list[bool] = []
            with patch.object(win._render_menu, "exec", side_effect=lambda *a, **kw: opened.append(True)):
                win.tabs.setCurrentIndex(0)
                win.btn_render_menu.click()
                self.app.processEvents()
                self.assertEqual(len(opened), 1)
                self.assertEqual(win.tabs.currentIndex(), 0)

            # 3. Single doc via Welcome recent chip -> full filename pill; 2 docs -> compact 'File ▾' mode (zero duplicated active filename)
            recent_hits: list[str] = []
            win.welcome_widget.recent_requested.connect(recent_hits.append)
            win.welcome_widget._recent_buttons[0].click()
            self.assertEqual(recent_hits, [str(co)])
            self.assertTrue(_wait_until(self.app, lambda: win._structure_cache is not None))
            self.assertFalse(win.btn_open.compact_menu_mode)
            win.welcome_widget.set_recent_files([])
            self.assertTrue(win.welcome_widget.recent_host.isHidden())

            win.open_path_in_new_tab(str(neb))
            self.assertTrue(_wait_until(self.app, lambda: len(win.open_documents) == 2 and len(win._trajectory_frames) == 5))
            self.assertTrue(win.btn_open.compact_menu_mode)
            self.assertFalse(win.doc_tab_strip.isHidden())

            # CompareHeader detail must not repeat the filename already shown in title, and both viewports & headers align 1:1
            self.assertTrue(win.compare_with_tab(0))
            self.app.processEvents()
            self.assertIn("co_on_pt111.vasp", win.compare_pane.title_text())
            self.assertNotIn("co_on_pt111.vasp", win.compare_pane.lbl_detail.full_text())
            self.assertFalse(win.compare_header_row.isHidden())

            def _assert_aligned() -> None:
                self.app.processEvents()
                self.assertEqual(
                    win.viewport.mapTo(win, QPoint(0, 0)).y(),
                    win.compare_viewport.mapTo(win, QPoint(0, 0)).y(),
                )
                self.assertEqual(win.viewport.height(), win.compare_viewport.height())
                self.assertEqual(win.compare_pane.header.x(), win.compare_pane.x())
                self.assertEqual(win.compare_pane.header.width(), win.compare_pane.width())

            _assert_aligned()

            # Drag compare splitter narrow-left & narrow-right
            total_s = sum(win.compare_splitter.sizes())
            win.compare_splitter.setSizes([max(100, total_s - 220), 220])
            _assert_aligned()
            win.compare_splitter.setSizes([200, max(100, total_s - 200)])
            _assert_aligned()

            # Toggle inspector off/on & resize window with button-rich header
            win.toggle_inspector(False, animate=False)
            _assert_aligned()
            win.toggle_inspector(True, animate=False)
            _assert_aligned()
            win.compare_pane.set_header("Proposed", "diff detail", show_apply=True, show_open_tab=True, thinking=True)
            win.resize(1000, 760)
            _assert_aligned()
            win.resize(1360, 860)
            _assert_aligned()

            # 3-tab switch while Split Compare is open updates CompareLeftHeader text cleanly
            win.close_compare()
            cu = EXAMPLES_DIR / "fcc_cu_bulk.cif"
            win.open_path_in_new_tab(str(cu))
            self.assertTrue(
                _wait_until(
                    self.app,
                    lambda: len(win.open_documents) == 3
                    and win._structure_cache is not None
                    and len(win._structure_cache.get("symbols", [])) == 108,
                )
            )
            self.assertTrue(win.compare_with_tab(0))
            self.app.processEvents()
            self.assertEqual(win.compare_left_header.lbl_title.full_text(), "fcc_cu_bulk.cif")
            win.switch_document(1)
            self.app.processEvents()
            self.assertTrue(win.is_compare_active())
            self.assertEqual(win.compare_left_header.lbl_title.full_text(), "05_neb_diffusion_5frames.xyz")
            win.switch_document(2)
            self.app.processEvents()
            self.assertEqual(win.compare_left_header.lbl_title.full_text(), "fcc_cu_bulk.cif")
            win.close_compare()
            win.close_document(2)
            self.app.processEvents()

            # Standalone CompareViewportPane keeps its header attached inside its own layout
            from atmos_studio.qt_gui.compare_widgets import CompareViewportPane

            standalone = CompareViewportPane()
            try:
                self.assertEqual(standalone.layout().indexOf(standalone.header), 0)
            finally:
                standalone.close()

            self.assertTrue(win.compare_header_row.isHidden())

            # Closing second tab restores full filename pill
            win.close_document(1)
            self.app.processEvents()
            self.assertFalse(win.btn_open.compact_menu_mode)
        finally:
            win.close()
            self.app.processEvents()

    def test_single_bottom_bar_selection_dedup_scale_clearance_and_flat_inspector(self) -> None:
        win = self._make_window()
        try:
            co = EXAMPLES_DIR / "co_on_pt111.vasp"
            neb = EXAMPLES_DIR / "05_neb_diffusion_5frames.xyz"

            # 1. Single-frame structure hides Frames (1) pill and inline traj_bar
            win.open_path(str(co))
            self.assertTrue(_wait_until(self.app, lambda: win._structure_cache is not None and win._vp_scene is not None))
            self.assertTrue(win.data_drawer.pill_frames.isHidden())
            self.assertTrue(win.traj_bar.isHidden())
            self.assertTrue(win.data_drawer.isAncestorOf(win.traj_bar))

            # 2. Multi-frame structure shows Frames (5) & embeds traj_bar inline inside DataDrawerBar (1 unified bar)
            win.open_path(str(neb))
            self.assertTrue(_wait_until(self.app, lambda: len(win._trajectory_frames) == 5 and win._vp_scene is not None))
            self.assertFalse(win.data_drawer.pill_frames.isHidden())
            self.assertFalse(win.traj_bar.isHidden())
            self.assertTrue(win.data_drawer.lbl_hint.isHidden())

            # Direct DataDrawer.set_document rebind from multi-frame to single-frame resets stale _frame_count
            win.open_path(str(neb))
            self.assertTrue(_wait_until(self.app, lambda: len(win._trajectory_frames) == 5))
            self.assertFalse(win.data_drawer.pill_frames.isHidden())
            single_doc = Document()
            single_doc.set_structure({"symbols": ["Pt"], "positions": [[0.0, 0.0, 0.0]], "has_cell": False}, n_frames=1)
            prev_doc = win.data_drawer._doc
            win.data_drawer.set_tab(FRAMES_TAB)
            win.data_drawer.set_document(single_doc)
            self.assertTrue(win.data_drawer.pill_frames.isHidden())
            self.assertEqual(win.data_drawer.current_tab, ATOMS_TAB)
            win.data_drawer.set_document(prev_doc)

            # Switching back to single-frame resets FRAMES_TAB -> ATOMS_TAB cleanly
            win.data_drawer.set_tab(FRAMES_TAB)
            win.open_path(str(co))
            self.assertTrue(_wait_until(self.app, lambda: len(win._trajectory_frames) == 1))
            self.assertTrue(win.data_drawer.pill_frames.isHidden())
            self.assertEqual(win.data_drawer.current_tab, ATOMS_TAB)

            # 3. Selection UI unified: clicking atom shows selection_strip, keeps AtomContextPopover closed until requested
            win._on_gl_atom_clicked(0, False)
            self.app.processEvents()
            self.assertFalse(win.selection_strip.isHidden())
            self.assertTrue(win.atom_popover.isHidden())
            win.btn_strip_style.click()
            self.app.processEvents()
            self.assertFalse(win.atom_popover.isHidden())
            win.btn_strip_style.click()
            self.app.processEvents()
            self.assertTrue(win.atom_popover.isHidden())

            # Viewport right-click Quick Style action opens AtomContextPopover on demand
            ctx_menu = win._build_viewport_context_menu(QPoint(10, 10))
            self.assertIsNotNone(ctx_menu)
            style_acts = [a for a in ctx_menu.actions() if "Quick Style" in a.text()]
            self.assertEqual(len(style_acts), 1)
            style_acts[0].trigger()
            self.app.processEvents()
            self.assertFalse(win.atom_popover.isHidden())
            win._clear_selection()
            self.app.processEvents()

            # 4. Narrow viewport / Split Compare: camera_quick_bar clears BOTH scale bar & Ref Axes, and recenters when toggled off
            win.viewport.resize(420, 620)
            self.app.processEvents()
            win.viewport.grab()
            # Flush queued QTimer.singleShot(0, hud_bounds_changed.emit) across Windows/macOS dispatchers
            for _ in range(3):
                self.app.processEvents()
            sb_rect = win.viewport._scale_bar_hit_rect
            ax_rect = win.viewport._axes_hit_rect
            self.assertIsNotNone(sb_rect)
            self.assertIsNotNone(ax_rect)
            self.assertFalse(win.camera_quick_bar.isHidden())
            self.assertTrue(
                _wait_until(
                    self.app,
                    lambda: (
                        not QRectF(win.camera_quick_bar.geometry()).intersects(sb_rect)
                        and not QRectF(win.camera_quick_bar.geometry()).intersects(ax_rect)
                    ),
                    timeout_s=1.0,
                ),
                f"camera_quick_bar {win.camera_quick_bar.geometry()} still overlapped sb={sb_rect} or ax={ax_rect}",
            )
            # Explicit minimumSize overrides sizeHint without overlapping sb_rect or ax_rect
            orig_min_sz = win.camera_quick_bar.minimumSize()
            try:
                win.camera_quick_bar.setMinimumSize(404, 52)
                win._reposition_canvas_overlays()
                self.app.processEvents()
                over_geo = QRectF(win.camera_quick_bar.geometry())
                self.assertGreaterEqual(over_geo.width(), 404)
                self.assertGreaterEqual(over_geo.height(), 52)
                self.assertFalse(over_geo.intersects(sb_rect))
                self.assertFalse(over_geo.intersects(ax_rect))
            finally:
                win.camera_quick_bar.setMinimumSize(orig_min_sz)
                win._reposition_canvas_overlays()
                self.app.processEvents()

            # Lifted selection_strip must not be overlapped by AtomContextPopover
            win._on_gl_atom_clicked(0, False)
            win.open_atom_popover()
            self.app.processEvents()
            self.assertFalse(QRectF(win.atom_popover.geometry()).intersects(QRectF(win.selection_strip.geometry())))
            win._clear_selection()
            self.app.processEvents()

            # Turning off scale bar & axes returns camera_quick_bar to the bottom (clamped at 12px if wider than 420px, centered when viewport fits it)
            win.chk_scale_bar.setChecked(False)
            win.chk_show_axes.setChecked(False)
            self.app.processEvents()
            expected_x = max(12, (win.viewport.width() - win.camera_quick_bar.width()) // 2)
            self.assertLessEqual(abs(win.camera_quick_bar.x() - expected_x), 2)
            self.assertGreater(win.camera_quick_bar.y(), win.viewport.height() - win.camera_quick_bar.height() - 32)
            win.viewport.resize(max(640, win.camera_quick_bar.width() + 80), 620)
            self.app.processEvents()
            expected_cx = win.viewport.width() // 2
            actual_cx = win.camera_quick_bar.x() + win.camera_quick_bar.width() // 2
            self.assertLessEqual(abs(actual_cx - expected_cx), 2)
            win.chk_scale_bar.setChecked(True)
            win.chk_show_axes.setChecked(True)

            # 5. Right inspector: flattened Edit ops section (no nested CollapsibleSection) & zero duplicate Render & Export header
            self.assertNotIsInstance(win.sec_build_ops, CollapsibleSection)
            self.assertTrue(win.sec_build_ops.isAncestorOf(win.build_operations_panel))
            render_headers = [
                h.text()
                for h in win.sec_render_export.body.findChildren(SectionHeader)
            ]
            self.assertNotIn("Render & Export", render_headers)
            self.assertIn("Cycles Output", render_headers)
        finally:
            win.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
