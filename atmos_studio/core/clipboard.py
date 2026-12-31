"""OS clipboard and file explorer helpers (UI-framework independent)."""

from __future__ import annotations

import io
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


def copy_pil_image_to_clipboard(img: Any) -> bool:
    """Copy a PIL Image to the Windows clipboard as RGBA ``PNG`` and ``CF_DIB``. Returns True on success."""
    if img is None:
        return False
    if not (sys.platform.startswith("win") or os.name == "nt"):
        return False
    try:
        import ctypes
        from ctypes import wintypes

        buf = io.BytesIO()
        img.convert("RGB").save(buf, "BMP")
        dib = buf.getvalue()[14:]  # Strip 14-byte BITMAPFILEHEADER for CF_DIB
        if not dib:
            return False

        png_buf = io.BytesIO()
        img.convert("RGBA").save(png_buf, "PNG")
        png_bytes = png_buf.getvalue()

        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32

        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = wintypes.LPVOID
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.restype = wintypes.HGLOBAL

        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.EmptyClipboard.argtypes = []
        user32.EmptyClipboard.restype = wintypes.BOOL
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = wintypes.BOOL
        user32.RegisterClipboardFormatW.argtypes = [wintypes.LPCWSTR]
        user32.RegisterClipboardFormatW.restype = wintypes.UINT

        gmem_moveable = 0x0002
        cf_dib = 8

        def _alloc_global(payload: bytes) -> Any:
            handle = kernel32.GlobalAlloc(gmem_moveable, len(payload))
            if not handle:
                return None
            ptr = kernel32.GlobalLock(handle)
            if not ptr:
                kernel32.GlobalFree(handle)
                return None
            ctypes.memmove(ptr, payload, len(payload))
            kernel32.GlobalUnlock(handle)
            return handle

        h_dib = _alloc_global(dib)
        if not h_dib:
            return False
        cf_png = user32.RegisterClipboardFormatW("PNG") if png_bytes else 0
        h_png = _alloc_global(png_bytes) if cf_png and png_bytes else None

        if not user32.OpenClipboard(None):
            kernel32.GlobalFree(h_dib)
            if h_png:
                kernel32.GlobalFree(h_png)
            return False
        try:
            user32.EmptyClipboard()
            if not user32.SetClipboardData(cf_dib, h_dib):
                kernel32.GlobalFree(h_dib)
                if h_png:
                    kernel32.GlobalFree(h_png)
                return False
            if cf_png and h_png:
                if not user32.SetClipboardData(cf_png, h_png):
                    kernel32.GlobalFree(h_png)
            # Clipboard owns handles after SetClipboardData succeeds
            return True
        finally:
            user32.CloseClipboard()
    except (OSError, AttributeError, ValueError, TypeError, RuntimeError, ctypes.ArgumentError):
        return False


def open_folder(folder: Path) -> None:
    """Open ``folder`` in the OS file explorer."""
    if sys.platform.startswith("win") or os.name == "nt":
        os.startfile(str(folder))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
    else:
        subprocess.Popen(["xdg-open", str(folder)])
