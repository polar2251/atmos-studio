"""Camera crop along z and side-view axis choice shared by ``look``, ``compose`` and ``render``.

A crop only moves and zooms the camera. It never removes atoms (that is ``convert.slice_neutral_dict``)
and never edits coordinates, so atoms outside the crop are still drawn and simply fall out of frame.
Downstream code (Pillow viewport and Blender) takes the crop as ``(bottom, top)`` margins in Angstrom
measured from the lowest and highest atom.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

CropMargins = tuple[float, float]

AUTO_CROP_MARGINS: CropMargins = (2.0, 4.0)
AUTO_CROP_MIN_VACUUM_FRAC = 0.40
SIDE_AXIS_MIN_SPAN_RATIO = 1.25
SIDE_AXIS_CHOICES: tuple[str, ...] = ("auto", "a", "b")


@dataclass(frozen=True)
class CropSpec:
    """Parsed ``--crop-z`` value: ``none``, ``auto``, ``margin`` (``BOT,TOP``) or ``window`` (``ZMIN:ZMAX``)."""

    mode: str
    values: tuple[float, float] | None = None


def parse_crop_z(val: str | Sequence[float] | None) -> CropSpec:
    """Parse ``none | auto | BOT,TOP | ZMIN:ZMAX`` (one number means equal margins; a pair means margins)."""
    if val is None:
        return CropSpec("none")
    if isinstance(val, (tuple, list)):
        if len(val) != 2:
            raise ValueError(f"Invalid --crop-z value: {val!r}")
        mode, parts = "margin", [float(val[0]), float(val[1])]
    else:
        text = str(val).strip().lower()
        if text in ("", "none"):
            return CropSpec("none")
        if text == "auto":
            return CropSpec("auto")
        mode = "window" if ":" in text else "margin"
        try:
            parts = [float(tok) for tok in text.split(":" if mode == "window" else ",")]
        except ValueError as exc:
            raise ValueError(
                f"Invalid --crop-z value: {val!r} (expected auto, none, BOT,TOP margins or a ZMIN:ZMAX window)"
            ) from exc
        if mode == "margin" and len(parts) == 1:
            parts = parts * 2
    if len(parts) != 2:
        raise ValueError(f"Invalid --crop-z value: {val!r}")
    if not all(math.isfinite(p) for p in parts):
        raise ValueError(f"Non-finite --crop-z value: {val!r}")
    if mode == "window" and parts[1] <= parts[0]:
        raise ValueError(f"Invalid --crop-z window {val!r}: ZMIN must be below ZMAX")
    return CropSpec(mode, (parts[0], parts[1]))


def explicit_crop_margins(spec: CropSpec, positions: Any) -> CropMargins | None:
    """Margins for a ``margin``/``window`` spec; ``None`` for ``none`` and ``auto`` (callers pick their own auto rule)."""
    if spec.values is None:
        return None
    zs = np.asarray(positions, dtype=np.float64).reshape(-1, 3)[:, 2]
    if spec.mode == "margin":
        bottom, top = spec.values
        if len(zs) and float(np.ptp(zs)) + bottom + top <= 0.0:
            raise ValueError(f"--crop-z margins {bottom:g},{top:g} leave no visible height")
        return (bottom, top)
    if len(zs) == 0:
        return None
    return (float(np.min(zs)) - spec.values[0], spec.values[1] - float(np.max(zs)))


def auto_vacuum_crop(neutral: dict[str, Any]) -> tuple[CropMargins | None, dict[str, Any]]:
    """Crop margins for a slab whose c-axis vacuum exceeds 40% of the cell, plus the numbers behind the choice."""
    from atmos_studio.core.diagnostics import _cell_info, _compute_axis_vacuum_gaps

    cell, pbc, has_valid_cell, _det, heights = _cell_info(neutral)
    pos = np.asarray(neutral.get("positions", []), dtype=np.float64).reshape(-1, 3)
    if not has_valid_cell or cell is None or len(pos) == 0 or not np.all(np.isfinite(pos)):
        return None, {}
    gaps = _compute_axis_vacuum_gaps(pos, cell, has_valid_cell, heights, pbc=pbc)
    gap_c = gaps[2]
    frac_c = (pos @ np.linalg.inv(cell))[:, 2]
    if not bool(pbc[2]):
        # An open c axis has no periodic gap, but the empty part of the box still shrinks the atoms on screen.
        empty = max(0.0, 1.0 - float(np.ptp(frac_c)))
        gap_c = {**gap_c, "gap_A": round(empty * float(heights[2]), 3), "gap_frac": empty, "is_vacuum": empty > 0.0}
        gaps = [*gaps[:2], gap_c]
    info: dict[str, Any] = {"cell_height_A": gap_c["height_A"], "gap_A": gap_c["gap_A"]}
    normal = np.cross(cell[0], cell[1])
    normal_is_z = abs(float(normal[2])) > 0.99 * float(np.linalg.norm(normal))
    if [g["axis"] for g in gaps if g["is_vacuum"]] != [2] or not normal_is_z:
        return None, info
    if float(gap_c["gap_frac"]) <= AUTO_CROP_MIN_VACUUM_FRAC:
        return None, info
    # A slab straddling z = 0 / Lz has atoms at both cell ends, so a min/max-based crop would frame the vacuum.
    if float(np.ptp(frac_c)) > 1.0 - float(gap_c["gap_frac"]) + 0.02:
        info["skipped"] = "slab wraps across the cell boundary along c"
        return None, info
    return AUTO_CROP_MARGINS, info


def choose_side_axis(positions: Any, cell: Any = None) -> str:
    """``"b"`` when looking along b shows a clearly wider cross-section than looking along a, else ``"a"``."""
    from atmos_studio.core.camera import preset_to_quat, quat_to_axes

    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if len(pos) == 0:
        return "a"
    width: dict[str, float] = {}
    for axis in ("a", "b"):
        right, _up, _back = quat_to_axes(preset_to_quat(axis, cell))
        width[axis] = float(np.ptp(pos @ np.asarray(right, dtype=np.float64)))
    return "b" if width["b"] >= SIDE_AXIS_MIN_SPAN_RATIO * max(width["a"], 1e-6) else "a"
