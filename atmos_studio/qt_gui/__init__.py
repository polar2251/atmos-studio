"""PySide6 + OpenGL GPU viewport desktop UI for ATMOS Studio."""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
from pathlib import Path

def _raise_win32_stdio_limit(target: int = 2048) -> None:
    if sys.platform != "win32":
        return
    try:
        ucrt = ctypes.CDLL("ucrtbase")
        if int(ucrt._getmaxstdio()) < target:
            ucrt._setmaxstdio(target)
    except OSError as exc:
        logging.getLogger(__name__).debug("Could not raise ucrtbase _setmaxstdio to %d: %s", target, exc)


if sys.platform == "win32":
    os.environ.setdefault("QT_OPENGL", "desktop")
    _raise_win32_stdio_limit(2048)

_GL_WARMUP_LOCK = threading.Lock()
_GL_WARMED = False

try:
    import PySide6  # noqa: F401
    from PySide6.QtOpenGLWidgets import QOpenGLWidget  # noqa: F401

    HAS_PYSIDE6 = True
except ImportError:
    HAS_PYSIDE6 = False

if HAS_PYSIDE6:
    from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport
    from atmos_studio.qt_gui.window import AtomicStudioQtWindow
else:
    AtomicGLViewport = None  # type: ignore[assignment,misc]
    AtomicStudioQtWindow = None  # type: ignore[assignment,misc]


def _warmup_gl_static_context(fmt: object) -> None:
    """Initialize Qt/WGL static OpenGL context on a daemon thread so the UI never stalls."""
    global _GL_WARMED
    with _GL_WARMUP_LOCK:
        if _GL_WARMED:
            return
        try:
            from PySide6.QtGui import QOpenGLContext

            ctx = QOpenGLContext()
            ctx.setFormat(fmt)  # type: ignore[arg-type]
            ctx.create()
        except (RuntimeError, AttributeError, OSError):
            pass
        _GL_WARMED = True


def _resolve_window_icon_path() -> Path:
    """Return the preferred desktop window icon path (512px PNG on macOS, multi-size ICO elsewhere)."""
    from atmos_studio.cli import ensure_app_icon, package_dir

    logo_png = package_dir() / "assets" / "logo.png"
    if sys.platform == "darwin" and logo_png.is_file():
        return logo_png
    return ensure_app_icon()


def launch_qt_gui(
    initial_input: str | None = None,
    initial_style: str | None = None,
    initial_view: str | None = None,
) -> int:
    """Launch the PySide6 + OpenGL ATMOS desktop application."""
    if not HAS_PYSIDE6:
        raise RuntimeError("PySide6 is not installed. Install with: pip install 'atmos-studio[qt]'")
    if sys.platform == "win32":
        _raise_win32_stdio_limit(2048)

    from PySide6.QtCore import QCoreApplication, Qt
    from PySide6.QtGui import QIcon, QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    from atmos_studio.qt_gui.theme import apply_studio_theme

    fmt = QSurfaceFormat()
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    if sys.platform == "darwin":
        fmt.setVersion(4, 1)
        fmt.setStencilBufferSize(8)
    else:
        fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
        fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL, True)
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts, True)
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication(sys.argv[:1])

    app.setApplicationName("ATMOS")
    app.setOrganizationName("DILabPNU")
    apply_studio_theme(app)

    try:
        icon_file = _resolve_window_icon_path()
        if icon_file.is_file():
            app.setWindowIcon(QIcon(str(icon_file)))
    except (OSError, RuntimeError, ValueError):
        pass

    win = AtomicStudioQtWindow(
        initial_input=initial_input,
        initial_style=initial_style,
        initial_view=initial_view,
        prompt_missing_blender=True,
    )
    win.show()
    if sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM", "").lower() not in ("offscreen", "minimal"):
        import ctypes

        try:
            hwnd = int(win.winId())
            if hwnd > 0:
                user32 = ctypes.windll.user32
                # Override inherited ConPTY/IDE terminal STARTUPINFO(SW_HIDE) honored by Qt's first ShowWindow(SW_SHOWDEFAULT)
                if not user32.IsWindowVisible(hwnd):
                    user32.ShowWindow(hwnd, 5)  # SW_SHOW
                user32.SetForegroundWindow(hwnd)
        except (OSError, AttributeError, ValueError, TypeError, ctypes.ArgumentError):
            pass
    win.raise_()
    win.activateWindow()
    if initial_input is None and not _GL_WARMED:
        threading.Thread(target=_warmup_gl_static_context, args=(fmt,), daemon=True).start()
    if owns_app:
        return int(app.exec())
    return 0


__all__ = [
    "AtomicGLViewport",
    "AtomicStudioQtWindow",
    "HAS_PYSIDE6",
    "launch_qt_gui",
]
