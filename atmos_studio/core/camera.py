"""Quaternion camera orientation, crystallographic view presets, and overlay anchor math.

Pure NumPy + Python stdlib (zero Qt, Pillow, or ASE imports) so Blender's embedded
Python and headless CLI tools share identical camera geometry with OpenGL.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

Quat = tuple[float, float, float, float]


def quat_normalize(q: Quat) -> Quat:
    arr = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    arr /= norm
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def quat_mul(q1: Quat, q2: Quat) -> Quat:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return quat_normalize((
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ))


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> Quat:
    ax = np.asarray(axis, dtype=np.float64)
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    ax = ax / n
    half = 0.5 * angle_rad
    s = math.sin(half)
    return (math.cos(half), float(ax[0] * s), float(ax[1] * s), float(ax[2] * s))


def quat_to_axes(q: Quat) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return camera world-space ``(right, up, back)`` unit vectors from ``(w, x, y, z)``."""
    w, x, y, z = quat_normalize(q)
    right = np.array([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)], dtype=np.float64)
    up = np.array([2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)], dtype=np.float64)
    back = np.array([2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)], dtype=np.float64)
    return right, up, back


def axes_to_quat(right: np.ndarray, up: np.ndarray, back: np.ndarray) -> Quat:
    """Convert orthonormal camera basis ``[right | up | back]`` into ``(w, x, y, z)``."""
    m = np.column_stack((right, up, back))
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return quat_normalize((w, x, y, z))


def direction_to_quat(view_dir: np.ndarray, up_hint: np.ndarray | None = None) -> Quat:
    """Compute camera quaternion looking from ``+view_dir`` toward the origin."""
    vd = np.array(view_dir, dtype=np.float64, copy=True)
    vd = vd / max(1e-12, float(np.linalg.norm(vd)))
    forward = -vd
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_hint is None else np.array(up_hint, dtype=np.float64, copy=True)
    up = up / max(1e-12, float(np.linalg.norm(up)))
    if abs(float(np.dot(forward, up))) > 0.999:
        up = np.array([0.0, 1.0, 0.0] if abs(forward[2]) > 0.9 else [0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, up)
    right /= max(1e-12, float(np.linalg.norm(right)))
    cam_up = np.cross(right, forward)
    cam_up /= max(1e-12, float(np.linalg.norm(cam_up)))
    return axes_to_quat(right, cam_up, -forward)


def compute_cell_parameters(cell_vecs: Any) -> tuple[float, float, float, float, float, float]:
    """Return ``(a, b, c, alpha, beta, gamma)`` lengths (Å) and angles (deg) for a 3x3 cell."""
    cv = np.asarray(cell_vecs, dtype=np.float64).reshape(3, 3)
    a, b, c = cv[0], cv[1], cv[2]
    la = float(np.linalg.norm(a))
    lb = float(np.linalg.norm(b))
    lc = float(np.linalg.norm(c))

    def _ang(u: np.ndarray, lu: float, v: np.ndarray, lv: float) -> float:
        if lu < 1e-8 or lv < 1e-8:
            return 90.0
        cos_v = max(-1.0, min(1.0, float(np.dot(u, v) / (lu * lv))))
        return math.degrees(math.acos(cos_v))

    return la, lb, lc, _ang(b, lb, c, lc), _ang(a, la, c, lc), _ang(a, la, b, lb)


def is_tilted_cell(cell_vecs: Any, tol_deg: float = 0.5) -> bool:
    """Return True when a 3D periodic cell is non-orthogonal (any angle differs from 90°)."""
    if cell_vecs is None:
        return False
    la, lb, lc, alpha, beta, gamma = compute_cell_parameters(cell_vecs)
    if la <= 1e-4 or lb <= 1e-4 or lc <= 1e-4:
        return False
    return (
        abs(alpha - 90.0) > tol_deg
        or abs(beta - 90.0) > tol_deg
        or abs(gamma - 90.0) > tol_deg
    )


def preset_to_quat(preset: str, cell_vecs: np.ndarray | None = None) -> Quat:
    """Match ``scene_builder.resolve_preset_orientation`` for ``iso``, ``side-oblique``, ``a/b/c``, and ``a*/b*/c*``."""
    name = preset.lower().strip()
    if name == "iso":
        az, el = math.radians(35.0), math.radians(20.0)
        v = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        return direction_to_quat(v)
    if name == "side-oblique":
        az, el = math.radians(25.0), math.radians(10.0)
        v = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
        return direction_to_quat(v)

    def _axis(idx: int, fallback: tuple[float, float, float]) -> np.ndarray:
        if cell_vecs is not None and len(cell_vecs) == 3:
            vec = np.array(cell_vecs[idx], dtype=np.float64, copy=True)
            if float(np.linalg.norm(vec)) > 1e-6:
                return vec
        return np.array(fallback, dtype=np.float64)

    a = _axis(0, (1.0, 0.0, 0.0))
    b = _axis(1, (0.0, 1.0, 0.0))
    c = _axis(2, (0.0, 0.0, 1.0))
    if name == "a":
        return direction_to_quat(a, c)
    if name == "b":
        return direction_to_quat(b, c)
    if name == "c":
        up_c = np.cross(c, a)
        return direction_to_quat(c, up_c if float(np.linalg.norm(up_c)) > 1e-6 else b)
    if name == "a*":
        na = np.cross(b, c)
        return direction_to_quat(na if float(np.linalg.norm(na)) > 1e-6 else a, c)
    if name == "b*":
        nb = np.cross(c, a)
        return direction_to_quat(nb if float(np.linalg.norm(nb)) > 1e-6 else b, c)
    if name == "c*":
        nc = np.cross(a, b)
        nc_v = nc if float(np.linalg.norm(nc)) > 1e-6 else c
        up_nc = np.cross(nc_v, a)
        return direction_to_quat(nc_v, up_nc if float(np.linalg.norm(up_nc)) > 1e-6 else b)
    raise ValueError(f"Unknown preset: {preset!r}")


def orbit_quat(q: Quat, d_yaw_rad: float, d_pitch_rad: float) -> Quat:
    """Orbit camera quaternion smoothly around its local up and right axes."""
    right, up, _ = quat_to_axes(q)
    q_yaw = quat_from_axis_angle(up, -d_yaw_rad)
    q_next = quat_mul(q_yaw, q)
    right2, _, _ = quat_to_axes(q_next)
    q_pitch = quat_from_axis_angle(right2, -d_pitch_rad)
    return quat_mul(q_pitch, q_next)


def normalize_overlay_pos(value: Any) -> tuple[float, float] | None:
    """Return a finite ``(u, v)`` pair clamped to ``[0, 1]``, or ``None`` for a missing/invalid position."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        u, v = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(u) and math.isfinite(v)):
        return None
    return (max(0.0, min(1.0, u)), max(0.0, min(1.0, v)))


def minimum_image_vector(
    p0: Any,
    p1: Any,
    cell_vecs: Any = None,
    pbc: Any = None,
) -> np.ndarray:
    """Return displacement vector ``p1 - p0`` wrapped by periodic minimum-image convention when valid."""
    dv = np.asarray(p1, dtype=np.float64).reshape(3) - np.asarray(p0, dtype=np.float64).reshape(3)
    if cell_vecs is None:
        return dv
    cv = np.asarray(cell_vecs, dtype=np.float64).reshape(3, 3)
    if abs(float(np.linalg.det(cv))) <= 1e-6:
        return dv
    pbc_flags = (True, True, True) if pbc is None else tuple(bool(x) for x in list(pbc)[:3])
    if len(pbc_flags) < 3:
        pbc_flags = pbc_flags + (True,) * (3 - len(pbc_flags))
    if not any(pbc_flags):
        return dv
    from atmos_studio.core.pbc import mic

    return mic(dv, cv, pbc_flags)


__all__ = [
    "Quat",
    "axes_to_quat",
    "compute_cell_parameters",
    "direction_to_quat",
    "is_tilted_cell",
    "minimum_image_vector",
    "normalize_overlay_pos",
    "orbit_quat",
    "preset_to_quat",
    "quat_from_axis_angle",
    "quat_mul",
    "quat_normalize",
    "quat_to_axes",
]
