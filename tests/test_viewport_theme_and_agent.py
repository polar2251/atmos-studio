"""Tests for PR C: DoF glViewport fix (#9), Floating Agent Window (#10), Selection/HUD overlays (#11, #13), and Dark Slate contrast (#12)."""

from __future__ import annotations

import inspect
import unittest
from unittest.mock import patch

from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QCloseEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QListWidgetItem

from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport
from atmos_studio.qt_gui.theme import PALETTE, build_dark_stylesheet
from atmos_studio.qt_gui.ui_builders import StudioAgentWindow


class TestViewportThemeAndAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_dof_blit_restores_original_framebuffer_viewport(self) -> None:
        # #9: paintGL must reset glViewport on entry (qRound-matched) and restore (orig_fb_w, orig_fb_h) on DoF blit
        src = inspect.getsource(AtomicGLViewport.paintGL)
        self.assertIn("int(self.width() * dpr_vp + 0.5)", src)
        self.assertIn("gl.glViewport(0, 0, full_fb_w, full_fb_h)", src)
        self.assertIn("gl.glViewport(int(vp_rect[0]), int(vp_rect[1]), orig_fb_w, orig_fb_h)", src)
        self.assertNotIn("gl.glViewport(int(vp_rect[0]), int(vp_rect[1]), fb_w, fb_h)", src)

    def test_dark_slate_theme_has_visible_borders_and_no_neon_mint(self) -> None:
        # #12: Dark slate kept, buttons/inputs have visible borders (not transparent), all stray neon removed
        self.assertNotEqual(PALETTE["surface"], PALETTE["border"])
        self.assertNotIn("#5CD2C8", PALETTE.values())
        qss = build_dark_stylesheet(1.0)
        for forbidden in ("#5EEAD4", "#99F6E4", "#8FE0DA", "#5CD2C8", "#14B8A6", "#34D399"):
            self.assertNotIn(forbidden, qss, f"Stray neon color {forbidden} found in QSS")
        self.assertIn(f"border: 1px solid {PALETTE['border']};", qss)

    def test_measurement_hud_click_to_copy(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow()
        try:
            vp = win.viewport
            vp.scene = object()  # non-None sentinel so mousePressEvent enters hit tests
            vp.emblem_mode = False
            vp.set_measurement_hud_text("Dist Pt1–Pt2: 2.775 Å")
            vp._measurement_hud_rect = QRectF(100.0, 10.0, 180.0, 28.0)
            copied: list[str] = []
            vp.measurement_hud_clicked.connect(copied.append)
            ev = QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(150.0, 22.0),
                QPointF(150.0, 22.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            vp.mousePressEvent(ev)
            self.assertEqual(copied, ["Dist Pt1–Pt2: 2.775 Å"])
            self.assertEqual(QApplication.clipboard().text(), "Dist Pt1–Pt2: 2.775 Å")
        finally:
            win.close()
            self.app.processEvents()

    def test_floating_studio_agent_window_compact_expand_slash_multimonitor_and_close(self) -> None:
        from atmos_studio.qt_gui.window import AtomicStudioQtWindow

        win = AtomicStudioQtWindow()
        try:
            win.resize(1024, 768)
            win.show()
            self.app.processEvents()

            self.assertIsInstance(win.agent_dock, StudioAgentWindow)
            self.assertTrue(bool(win.agent_dock.windowFlags() & Qt.WindowType.Window))
            self.assertIs(win.agent_dock.parent(), win)
            # Must start at intended 410px compact width (not Qt's default 640px)
            self.assertEqual(win.agent_dock._compact_w, 410)

            # Opening floating agent on a narrow 1024px window must NOT hide the inspector
            self.assertTrue(win._inspector_open)
            win.toggle_agent_panel(True)
            self.app.processEvents()
            self.assertTrue(win.agent_dock.isVisible())
            self.assertTrue(win._inspector_open)
            self.assertTrue(win.agent_dock.is_compact)
            self.assertLessEqual(win.agent_dock.height(), 170)

            # Slash command /guide inside floating Agent window resolves main host window
            called_guide = []
            win._start_guided_grill_me = lambda: called_guide.append(True)  # type: ignore[method-assign]
            item = QListWidgetItem("/guide — Guide Me")
            item.setData(Qt.ItemDataRole.UserRole, "__ATMOS_CMD_GUIDE__")
            win.entry_ai_prompt._accept_slash_item(item)
            self.assertEqual(called_guide, [True])

            # Showing a proposal card auto-expands the compact floating window
            win.agent_dock.set_compact(True)
            win._show_proposal_card({"title": "Test", "question": "Pick one", "options": [{"label": "A"}]})
            self.assertFalse(win.agent_dock.is_compact)
            self.assertGreaterEqual(win.agent_dock.height(), 360)

            # Multi-monitor placement preserves negative coordinates on a left secondary monitor
            win.agent_dock._positioned_once = False
            with patch.object(win.agent_dock, "_available_screen_rect", return_value=QRect(-1920, 0, 1920, 1040)):
                with patch.object(win, "frameGeometry", return_value=QRect(-1400, 100, 1200, 800)):
                    win.agent_dock.position_near(win)
                    self.assertLess(win.agent_dock.x(), 0)
                    self.assertGreaterEqual(win.agent_dock.x(), -1912)

            # Minimized floating window restores cleanly on toggle_agent_panel(True)
            win.agent_dock.setWindowState(win.agent_dock.windowState() | Qt.WindowState.WindowMinimized)
            win.toggle_agent_panel(True)
            self.app.processEvents()
            self.assertFalse(bool(win.agent_dock.windowState() & Qt.WindowState.WindowMinimized))
            self.assertTrue(win.agent_dock.isVisible())

            # Closing via closeEvent accepts (doesn't veto app shutdown) and updates state
            ce = QCloseEvent()
            win.agent_dock.closeEvent(ce)
            self.assertTrue(ce.isAccepted())
            self.assertFalse(win.is_agent_panel_open())
        finally:
            win.close()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
