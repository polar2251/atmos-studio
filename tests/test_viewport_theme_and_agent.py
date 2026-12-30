"""Tests for PR C: DoF glViewport fix (#9), Floating Agent Window (#10), Selection/HUD overlays (#11, #13), and Dark Slate contrast (#12)."""

from __future__ import annotations

import inspect
import unittest
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport
from atmos_studio.qt_gui.theme import PALETTE, build_dark_stylesheet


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


if __name__ == "__main__":
    unittest.main()
