"""Trajectory playback timing and in-between positions (Qt-free).

# INVARIANTS
# - Blended positions are display-only; the document, analysis and exports use source frames.
# - Playback time is uniform: every source frame lasts 1/fps, and late redraws skip ahead.
# - Blending takes the shortest periodic path and never changes the atom count or order.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from atmos_studio.convert import structure_uids

# A stall longer than this (dialog, window drag) pauses the clock instead of jumping ahead.
MAX_TICK_S = 0.25


def playback_fps(n_frames: int) -> float:
    """Source frames per second: about 5 s per loop, kept within 4-24."""
    return float(max(4, min(24, round(n_frames / 5))))


class PlaybackClock:
    """Fractional frame position driven by wall-clock time."""

    def __init__(self, n_frames: int, start: int, fps: float) -> None:
        self.n_frames = max(1, int(n_frames))
        self.fps = float(fps)
        self._pos = float(start)
        self._last: float | None = None

    def seek(self, index: int) -> None:
        """Show *index* now; the time spent before this call does not count."""
        self._pos = float(index)
        self._last = None

    def advance(self, now: float) -> tuple[int, float]:
        """Return ``(frame index, fraction toward the next frame)`` at time *now* in seconds."""
        if self._last is not None:
            self._pos += min(MAX_TICK_S, max(0.0, now - self._last)) * self.fps
        self._last = now
        self._pos %= self.n_frames
        index = min(self.n_frames - 1, int(self._pos))
        return index, self._pos - index


def frame_step(cur: dict[str, Any], nxt: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | None:
    """Return ``(positions, displacement, cell change)`` between two frames, or None if they cannot blend."""
    if cur.get("symbols") != nxt.get("symbols") or structure_uids(cur) != structure_uids(nxt):
        return None
    p0 = np.asarray(cur.get("positions", []), dtype=np.float64).reshape(-1, 3)
    p1 = np.asarray(nxt.get("positions", []), dtype=np.float64).reshape(-1, 3)
    if len(p0) != len(p1) or len(p0) == 0:
        return None
    disp = p1 - p0
    has_cell = bool(cur.get("has_cell", True)) and cur.get("cell") is not None
    if has_cell != (bool(nxt.get("has_cell", True)) and nxt.get("cell") is not None):
        return None
    if not has_cell:
        return p0, disp, None
    o0, o1 = cur.get("origin"), nxt.get("origin")
    if not np.allclose(0.0 if o0 is None else o0, 0.0 if o1 is None else o1):
        return None
    c0 = np.asarray(cur["cell"], dtype=np.float64).reshape(3, 3)
    c1 = np.asarray(nxt["cell"], dtype=np.float64).reshape(3, 3)
    if abs(float(np.linalg.det(c0))) < 1e-9:
        return p0, disp, None
    pbc_raw = cur.get("pbc")
    pbc = np.array([True] * 3 if pbc_raw is None else pbc_raw, dtype=bool)
    wraps = np.round(np.linalg.solve(c0.T, disp.T).T)
    wraps[:, ~pbc] = 0.0
    disp = disp - wraps @ c1
    dcell = c1 - c0
    return p0, disp, (dcell if np.any(dcell) else None)
