"""Pure-core crystallography: space group and Wyckoff sites, lattice planes, crystallographic
view directions, and coordination-polyhedron distortion metrics.

No Qt, OpenGL or Blender imports. ``spglib`` and ``scipy`` are imported lazily inside the
functions that need them, so ``import atmos_studio.core`` and ``import atmos_studio.qt_gui``
do not pay for them.

Conventions
-----------
- ``cell`` rows are the real-space lattice vectors ``a, b, c`` in Angstrom (neutral structure dict).
- Fractional coordinates ``f`` map to Cartesian ``r = f @ A`` (plus an optional origin).
- Reciprocal vectors are the rows of ``B = (A^-1)^T`` *without* the 2*pi factor, so
  ``a . a* = 1`` and ``d_hkl = 1 / |h a* + k b* + l c*|``.
- Camera quaternions are ``(w, x, y, z)`` with the ``viewport3d.quat_to_axes`` convention:
  the camera basis is ``(right, up, back)`` and ``back`` points from the target to the camera.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass, field
from functools import reduce
import io
from itertools import combinations
import math
import re
from typing import Any, Mapping, Sequence
import warnings as _warnings

import numpy as np

from atmos_studio.core.topology import ANIONS, BondRules
from atmos_studio.elements import ALKALI_ALKALINE_METALS, METAL_ELEMENTS

# ---------------------------------------------------------------------------
# Cell and index helpers
# ---------------------------------------------------------------------------

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def cell_matrix(cell: Any) -> np.ndarray:
    """Validated ``(3, 3)`` float64 lattice matrix (rows ``a, b, c``); raises ``ValueError`` if singular."""
    try:
        arr = np.asarray(cell, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cell must be a 3x3 numeric matrix, got {cell!r}") from exc
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        raise ValueError(f"cell must be a finite 3x3 matrix (rows a, b, c), got shape {arr.shape}")
    vol = float(abs(np.linalg.det(arr)))
    lengths = np.linalg.norm(arr, axis=1)
    if vol <= 1e-9 or vol <= 1e-8 * float(np.prod(lengths)):
        raise ValueError(f"cell is singular or degenerate (|det| = {vol:.3g} A^3)")
    return arr


def reciprocal_cell(cell: Any) -> np.ndarray:
    """Rows ``a*, b*, c*`` of ``B = (A^-1)^T`` in 1/Angstrom, without the 2*pi factor."""
    return np.linalg.inv(cell_matrix(cell)).T


def miller_indices(hkl: Any, *, name: str = "hkl") -> np.ndarray:
    """Validated integer index triple (not all zero) as an ``int64`` array."""
    if isinstance(hkl, (str, bytes)) or any(isinstance(x, bool) for x in np.ravel(np.asarray(hkl, dtype=object))):
        raise ValueError(f"{name} must be three integers, got {hkl!r}")
    try:
        arr = np.asarray(hkl, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be three integers, got {hkl!r}") from exc
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be three finite integers, got {hkl!r}")
    rounded = np.rint(arr)
    if float(np.max(np.abs(arr - rounded))) > 1e-9:
        raise ValueError(f"{name} must be integers, got {hkl!r}")
    if not np.any(rounded):
        raise ValueError(f"{name} = (0, 0, 0) does not define a lattice plane or direction")
    return rounded.astype(np.int64)


def _real_triplet(values: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be three numbers, got {values!r}") from exc
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be three finite numbers, got {values!r}")
    if float(np.linalg.norm(arr)) <= 1e-12:
        raise ValueError(f"{name} must be non-zero, got {values!r}")
    return arr


def format_miller(indices: Sequence[int], brackets: str = "()") -> str:
    """``(1-10)`` for single-digit indices, ``(1 -10 2)`` otherwise; ``brackets="[]"`` for directions."""
    vals = [int(v) for v in indices]
    open_b, close_b = (brackets[0], brackets[1]) if len(brackets) == 2 else ("(", ")")
    if all(abs(v) <= 9 for v in vals):
        body = "".join(str(v) for v in vals)
    else:
        body = " ".join(str(v) for v in vals)
    return f"{open_b}{body}{close_b}"


# ---------------------------------------------------------------------------
# Lattice planes (hkl) and d-spacing
# ---------------------------------------------------------------------------


def d_spacing(cell: Any, hkl: Any) -> float:
    """Interplanar spacing ``d_hkl = 1 / |h a* + k b* + l c*|`` in Angstrom.

    ``(nh, nk, nl)`` gives ``d_hkl / n`` (higher-order reflection), as in diffraction.
    """
    g = miller_indices(hkl).astype(np.float64) @ reciprocal_cell(cell)
    return float(1.0 / np.linalg.norm(g))


def plane_normal_cart(cell: Any, hkl: Any) -> np.ndarray:
    """Unit Cartesian normal of the ``(hkl)`` planes, along ``h a* + k b* + l c*``."""
    g = miller_indices(hkl).astype(np.float64) @ reciprocal_cell(cell)
    return g / float(np.linalg.norm(g))


def direction_vector_cart(cell: Any, uvw: Any) -> np.ndarray:
    """Unit Cartesian vector of the real-space direction ``[uvw] = u a + v b + w c``.

    Non-integer indices are accepted (e.g. ``[0.5, 0.5, 1]``); only the direction matters.
    """
    v = _real_triplet(uvw, "uvw") @ cell_matrix(cell)
    return v / float(np.linalg.norm(v))


def _boundary_pairs(boundary: Sequence[float] | None) -> tuple[np.ndarray, np.ndarray]:
    raw = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0) if boundary is None else tuple(boundary)
    if len(raw) != 6:
        raise ValueError(f"boundary must be (u_min, u_max, v_min, v_max, w_min, w_max), got {boundary!r}")
    vals = [float(x) for x in raw]
    lo = np.asarray(vals[0::2], dtype=np.float64)
    hi = np.asarray(vals[1::2], dtype=np.float64)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(hi <= lo):
        raise ValueError(f"boundary needs finite min < max on every axis, got {boundary!r}")
    return lo, hi


def lattice_plane_polygon(
    cell: Any,
    hkl: Any,
    offset: float = 0.0,
    *,
    boundary: tuple[float, float, float, float, float, float] | None = None,
    origin: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Cartesian vertices ``(K, 3)`` of the plane ``(hkl)`` clipped to a fractional box.

    The plane is ``h*u + k*v + l*w = offset`` in fractional coordinates ``(u, v, w)``.
    ``offset`` is therefore measured in units of ``d_hkl`` along the plane normal: the plane
    lies at a distance ``offset * d_hkl`` from the cell origin, which is VESTA's convention
    for the "distance from origin" of a lattice plane. ``offset=1`` with ``(111)`` passes
    through the three cell corners ``a``, ``b`` and ``c``.

    ``boundary = (u_min, u_max, v_min, v_max, w_min, w_max)`` (default the unit cell
    ``(0, 1, 0, 1, 0, 1)``) is the fractional box the plane is clipped against; ``origin`` is
    added to the Cartesian output (the cell origin). Vertices are ordered counter-clockwise
    seen from the ``+n_hkl`` side. Returns an empty ``(0, 3)`` array when the plane misses the
    box or only touches it along an edge or corner.
    """
    a_mat = cell_matrix(cell)
    h = miller_indices(hkl).astype(np.float64)
    off = float(offset)
    if not math.isfinite(off):
        raise ValueError(f"offset must be finite, got {offset!r}")
    org = np.asarray(origin, dtype=np.float64).reshape(3)
    lo, hi = _boundary_pairs(boundary)
    tol = 1e-9 * max(1.0, float(np.sum(np.abs(h) * np.maximum(np.abs(lo), np.abs(hi)))))

    frac_pts: list[np.ndarray] = []
    for ax in range(3):
        o1, o2 = (ax + 1) % 3, (ax + 2) % 3
        for s1 in (lo[o1], hi[o1]):
            for s2 in (lo[o2], hi[o2]):
                p0 = np.empty(3, dtype=np.float64)
                p0[ax], p0[o1], p0[o2] = lo[ax], s1, s2
                p1 = p0.copy()
                p1[ax] = hi[ax]
                e0 = float(h @ p0) - off
                e1 = float(h @ p1) - off
                if abs(e0) <= tol:
                    frac_pts.append(p0)
                if abs(e1) <= tol:
                    frac_pts.append(p1)
                if (e0 < -tol and e1 > tol) or (e0 > tol and e1 < -tol):
                    s = e0 / (e0 - e1)
                    frac_pts.append(p0 + s * (p1 - p0))
    if len(frac_pts) < 3:
        return np.zeros((0, 3), dtype=np.float64)

    cart = np.asarray(frac_pts, dtype=np.float64) @ a_mat
    uniq: list[np.ndarray] = []
    for p in cart:
        if all(float(np.linalg.norm(p - q)) > 1e-6 for q in uniq):
            uniq.append(p)
    if len(uniq) < 3:
        return np.zeros((0, 3), dtype=np.float64)
    pts = np.asarray(uniq, dtype=np.float64)
    normal = plane_normal_cart(a_mat, h)
    centroid = pts.mean(axis=0)
    rel = pts - centroid
    far = int(np.argmax(np.linalg.norm(rel, axis=1)))
    e1 = rel[far] / float(np.linalg.norm(rel[far]))
    e2 = np.cross(normal, e1)
    ang = np.arctan2(rel @ e2, rel @ e1)
    ordered = pts[np.argsort(ang, kind="stable")]
    # Collinear hits (plane grazing an edge) enclose no area
    area_vec = np.zeros(3, dtype=np.float64)
    for i in range(len(ordered)):
        area_vec += np.cross(ordered[i] - centroid, ordered[(i + 1) % len(ordered)] - centroid)
    if float(np.linalg.norm(area_vec)) <= 1e-10:
        return np.zeros((0, 3), dtype=np.float64)
    return ordered + org


# Muted academic palette: teal, slate blue, burgundy, amber (no orange + navy pairing)
LATTICE_PLANE_PALETTE: tuple[str, ...] = ("#2B8C9E", "#5E7891", "#8E3B52", "#B8873A")
DEFAULT_LATTICE_PLANE_ALPHA: float = 0.45
DEFAULT_LATTICE_PLANE_OFFSET: float = 1.0
LATTICE_PLANE_KEYS: frozenset[str] = frozenset({"hkl", "offset", "color", "alpha", "visible", "label"})


def normalize_lattice_planes(raw: Any) -> list[dict[str, Any]]:
    """Validate lattice-plane specs into JSON-safe dicts (the ``style.lattice_planes`` format).

    Each item: ``{"hkl": [h, k, l], "offset": float, "color": "#RRGGBB", "alpha": 0..1,
    "visible": bool, "label": str}``. Only ``hkl`` is required; ``offset`` defaults to ``1.0``
    (in units of ``d_hkl``, see :func:`lattice_plane_polygon`), ``color`` cycles
    :data:`LATTICE_PLANE_PALETTE`, ``label`` defaults to the Miller symbol, e.g. ``"(1-10)"``.
    ``None`` gives ``[]``; callers omit the style key when the list is empty.
    Raises ``ValueError`` on unknown keys or invalid values.
    """
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"lattice_planes must be a list, got {type(raw).__name__}")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        where = f"lattice_planes[{idx}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{where} must be an object, got {type(item).__name__}")
        unknown = sorted(str(k) for k in item if k not in LATTICE_PLANE_KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown key(s) {', '.join(unknown)}")
        if "hkl" not in item:
            raise ValueError(f"{where}: missing 'hkl'")
        hkl_raw = item["hkl"]
        if not isinstance(hkl_raw, (list, tuple)) or len(hkl_raw) != 3:
            raise ValueError(f"{where}.hkl must be a list of three integers, got {hkl_raw!r}")
        hkl = [int(v) for v in miller_indices(hkl_raw, name=f"{where}.hkl")]
        off_raw = item.get("offset", DEFAULT_LATTICE_PLANE_OFFSET)
        if isinstance(off_raw, bool) or not isinstance(off_raw, (int, float, np.integer, np.floating)):
            raise ValueError(f"{where}.offset must be a number, got {off_raw!r}")
        offset = float(off_raw)
        if not math.isfinite(offset):
            raise ValueError(f"{where}.offset must be finite, got {off_raw!r}")
        color_raw = item.get("color")
        if color_raw is None:
            color = LATTICE_PLANE_PALETTE[idx % len(LATTICE_PLANE_PALETTE)]
        elif isinstance(color_raw, str) and _HEX_RE.match(color_raw.strip()):
            color = color_raw.strip().upper()
        else:
            raise ValueError(f"{where}.color must be '#RRGGBB', got {color_raw!r}")
        alpha_raw = item.get("alpha", DEFAULT_LATTICE_PLANE_ALPHA)
        if isinstance(alpha_raw, bool) or not isinstance(alpha_raw, (int, float, np.integer, np.floating)):
            raise ValueError(f"{where}.alpha must be a number in [0, 1], got {alpha_raw!r}")
        alpha = float(alpha_raw)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"{where}.alpha must be in [0, 1], got {alpha_raw!r}")
        visible = item.get("visible", True)
        if not isinstance(visible, bool):
            raise ValueError(f"{where}.visible must be true or false, got {visible!r}")
        label_raw = item.get("label")
        if label_raw is not None and not isinstance(label_raw, str):
            raise ValueError(f"{where}.label must be a string, got {label_raw!r}")
        label = (label_raw or "").strip() or format_miller(hkl)
        out.append({"hkl": hkl, "offset": offset, "color": color, "alpha": alpha, "visible": visible, "label": label})
    return out


LATTICE_PLANE_ARG_RE = re.compile(r"^\s*[+-]?\d+\s*,\s*[+-]?\d+\s*,\s*[+-]?\d+\s*(:.*)?$")
"""Shape of a ``--plane`` value (``h,k,l[:...]``); lets callers tell ``-1,1,0`` apart from an option."""


def parse_lattice_plane_arg(text: str) -> dict[str, Any]:
    """Parse ``h,k,l[:offset[:color[:alpha]]]`` (e.g. ``-1,1,0:0.5:#2B8C9E:0.4``) into a plane spec.

    Returns only the given keys (``hkl`` plus ``offset`` / ``color`` / ``alpha``), so
    :func:`normalize_lattice_planes` can still cycle default colors across a list of planes.
    Empty fields keep their defaults (``1,1,1::#2B8C9E``). Raises ``ValueError`` on a malformed
    value or an invalid plane such as ``(000)``.
    """
    raw = str(text).strip()
    fields = raw.split(":")
    if not LATTICE_PLANE_ARG_RE.match(raw) or len(fields) > 4:
        raise ValueError(f"plane {raw!r} must be h,k,l[:offset[:color[:alpha]]] with integer h, k, l")
    spec: dict[str, Any] = {"hkl": [int(v) for v in fields[0].split(",")]}
    for key, value in zip(("offset", "color", "alpha"), (f.strip() for f in fields[1:])):
        if not value:
            continue
        if key == "color":
            spec[key] = value
            continue
        try:
            spec[key] = float(value)
        except ValueError as exc:
            raise ValueError(f"plane {raw!r}: {key} must be a number, got {value!r}") from exc
    try:
        normalize_lattice_planes([spec])
    except ValueError as exc:
        raise ValueError(f"plane {raw!r}: {str(exc).replace('lattice_planes[0]', 'plane')}") from exc
    return spec


# ---------------------------------------------------------------------------
# Crystallographic view directions
# ---------------------------------------------------------------------------

Quat = tuple[float, float, float, float]


def _quat_normalize(q: Sequence[float]) -> Quat:
    arr = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    arr = arr / norm
    return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


def _axes_to_quat(right: np.ndarray, up: np.ndarray, back: np.ndarray) -> Quat:
    """Same algorithm as ``viewport3d.axes_to_quat`` (kept here so core stays viewport-free)."""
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
    return _quat_normalize((w, x, y, z))


def camera_quat_for_direction(
    view_dir: Sequence[float],
    cell: Any = None,
    *,
    up_hint: Sequence[float] | None = None,
) -> Quat:
    """Camera ``(w, x, y, z)`` quaternion whose ``back`` axis is ``+view_dir`` (Cartesian).

    The camera sits on the ``+view_dir`` side of the target and looks along ``-view_dir``,
    exactly like the ``a``/``b``/``c`` presets of ``viewport3d.preset_to_quat`` (which look down
    ``-a`` etc.), so the result can go straight into ``view.json`` ``rotation_quaternion``.

    Up vector: ``up_hint`` if given; otherwise the cell ``c`` axis, or ``view_dir x a`` when the
    view is (anti)parallel to ``c`` (the ``c`` preset rule); without a cell, world ``+z``.
    """
    vd = _real_triplet(view_dir, "view_dir")
    vd = vd / float(np.linalg.norm(vd))
    if up_hint is not None:
        up = _real_triplet(up_hint, "up_hint")
    elif cell is not None:
        a_mat = cell_matrix(cell)
        c_hat = a_mat[2] / float(np.linalg.norm(a_mat[2]))
        up = np.cross(vd, a_mat[0]) if abs(float(vd @ c_hat)) > 0.999 else a_mat[2].copy()
    else:
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    forward = -vd
    up_n = float(np.linalg.norm(up))
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64) if up_n < 1e-12 else up / up_n
    if abs(float(np.dot(forward, up))) > 0.999:
        up = np.array([0.0, 1.0, 0.0] if abs(forward[2]) > 0.9 else [0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, up)
    right /= max(1e-12, float(np.linalg.norm(right)))
    cam_up = np.cross(right, forward)
    cam_up /= max(1e-12, float(np.linalg.norm(cam_up)))
    return _axes_to_quat(right, cam_up, -forward)


def camera_quat_for_axis(
    cell: Any,
    indices: Sequence[float],
    *,
    kind: str = "uvw",
    up_hint: Sequence[float] | None = None,
) -> Quat:
    """Camera quaternion looking down the real-space direction ``[uvw]`` or the normal of ``(hkl)``.

    ``kind="uvw"`` views along ``u a + v b + w c``; ``kind="hkl"`` views along the plane normal
    ``h a* + k b* + l c*``, so the ``(hkl)`` planes face the camera. ``[100]``, ``[010]``,
    ``[001]``, ``(100)``, ``(010)`` and ``(001)`` reproduce the ``a``, ``b``, ``c``, ``a*``, ``b*`` and
    ``c*`` presets of ``viewport3d.preset_to_quat``.
    """
    k = str(kind).strip().lower()
    a_mat = cell_matrix(cell)
    if k in ("uvw", "direction", "real"):
        vd = direction_vector_cart(a_mat, indices)
        return camera_quat_for_direction(vd, a_mat, up_hint=up_hint)
    if k in ("hkl", "normal", "plane", "reciprocal"):
        hkl = miller_indices(indices)
        vd = plane_normal_cart(a_mat, hkl)
        if up_hint is None and hkl[0] == 0 and hkl[1] == 0:
            up_hint = np.cross(vd, a_mat[0])  # c* preset: up = c* x a
        return camera_quat_for_direction(vd, a_mat, up_hint=up_hint)
    raise ValueError(f"kind must be 'uvw' or 'hkl', got {kind!r}")


# ---------------------------------------------------------------------------
# Periodic unit extraction
# ---------------------------------------------------------------------------


def _main_count(structure: Mapping[str, Any], n: int) -> int:
    ghost = structure.get("ghost_start_index")
    if isinstance(ghost, (int, np.integer)) and not isinstance(ghost, bool) and 0 <= int(ghost) < n:
        return int(ghost)
    return n


def _uids(structure: Mapping[str, Any], n: int) -> list[int]:
    raw = structure.get("uids")
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) >= n:
        try:
            return [int(u) for u in list(raw)[:n]]
        except (TypeError, ValueError):
            pass
    return list(range(n))


def _pbc_flags(structure: Mapping[str, Any]) -> list[bool]:
    raw = structure.get("pbc", True)
    if raw is None:
        return [False, False, False]
    if isinstance(raw, (bool, np.bool_)):
        return [bool(raw)] * 3
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise ValueError(f"pbc must be a bool or 3 flags, got {raw!r}")
    items = list(raw)
    if len(items) != 3:
        raise ValueError(f"pbc must have three flags, got {raw!r}")
    return [bool(x) for x in items]


@dataclass
class _Unit:
    cell: np.ndarray
    frac: np.ndarray
    cart: np.ndarray
    symbols: list[str]
    uids: list[int]
    pbc: list[bool]
    has_cell: bool


def _unit_from_structure(structure: Mapping[str, Any], *, require_periodic: bool) -> _Unit:
    if not isinstance(structure, Mapping):
        raise ValueError(f"structure must be a neutral structure dict, got {type(structure).__name__}")
    symbols_all = [str(s) for s in (structure.get("symbols") or [])]
    n = _main_count(structure, len(symbols_all))
    if n == 0:
        raise ValueError("structure has no atoms")
    pos_raw = structure.get("positions")
    if pos_raw is None:
        raise ValueError("structure has no positions")
    pos = np.asarray(pos_raw, dtype=np.float64).reshape(-1, 3)
    if len(pos) < n:
        raise ValueError(f"structure has {len(symbols_all)} symbols but {len(pos)} positions")
    pos = pos[:n]
    if not np.all(np.isfinite(pos)):
        raise ValueError("structure positions contain NaN or Inf")
    pbc = _pbc_flags(structure)
    cell_raw = structure.get("cell")
    has_cell = bool(structure.get("has_cell", cell_raw is not None)) and cell_raw is not None
    if has_cell:
        try:
            a_mat = cell_matrix(cell_raw)
        except ValueError:
            if require_periodic:
                raise
            has_cell = False
    if require_periodic:
        if not has_cell:
            raise ValueError("symmetry analysis needs a periodic structure with a 3D cell (has_cell is false)")
        if not any(pbc):
            raise ValueError("symmetry analysis needs a periodic structure; this one has pbc = [F, F, F]")
    raw_origin = structure.get("origin")
    origin = np.zeros(3, dtype=np.float64)
    if isinstance(raw_origin, (list, tuple, np.ndarray)) and len(raw_origin) == 3:
        o_arr = np.asarray(raw_origin, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(o_arr)):
            origin = o_arr
    if has_cell:
        frac = (pos - origin) @ np.linalg.inv(a_mat)
    else:
        a_mat = np.eye(3, dtype=np.float64)
        frac = pos.copy()
    return _Unit(
        cell=a_mat,
        frac=frac,
        cart=pos,
        symbols=symbols_all[:n],
        uids=_uids(structure, n),
        pbc=pbc,
        has_cell=has_cell,
    )


def _wrap01(frac: np.ndarray) -> np.ndarray:
    out = np.mod(frac, 1.0)
    out[out >= 1.0] = 0.0  # np.mod(-1e-17, 1.0) == 1.0
    return out


# ---------------------------------------------------------------------------
# Space group and Wyckoff analysis (spglib, lazy)
# ---------------------------------------------------------------------------

CRYSTAL_SYSTEMS: tuple[str, ...] = (
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
)


def crystal_system_from_number(number: int) -> str:
    """Crystal system of space group ``number`` (1..230)."""
    n = int(number)
    if not 1 <= n <= 230:
        raise ValueError(f"space group number must be in 1..230, got {number!r}")
    for upper, name in ((2, "triclinic"), (15, "monoclinic"), (74, "orthorhombic"), (142, "tetragonal"), (167, "trigonal"), (194, "hexagonal")):
        if n <= upper:
            return name
    return "cubic"


@dataclass
class WyckoffOrbit:
    """One crystallographic orbit: symmetry-equivalent atoms of one element on one Wyckoff position."""

    label: str
    element: str
    wyckoff: str
    letter: str
    multiplicity: int
    site_symmetry: str
    count: int
    representative_index: int
    representative_uid: int
    representative_frac: tuple[float, float, float]
    member_indices: list[int] = field(default_factory=list)
    member_uids: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "element": self.element,
            "wyckoff": self.wyckoff,
            "letter": self.letter,
            "multiplicity": int(self.multiplicity),
            "site_symmetry": self.site_symmetry,
            "count": int(self.count),
            "representative_index": int(self.representative_index),
            "representative_uid": int(self.representative_uid),
            "representative_frac": [float(x) for x in self.representative_frac],
            "member_indices": [int(i) for i in self.member_indices],
            "member_uids": [int(u) for u in self.member_uids],
        }


@dataclass
class SymmetryInfo:
    """Space group, point group and per-atom Wyckoff sites of a periodic structure."""

    number: int
    international: str
    hall: str
    hall_number: int
    pointgroup: str
    crystal_system: str
    choice: str
    symprec: float
    angle_tolerance: float
    n_operations: int
    wyckoff_letters: list[str]
    equivalent_atoms: list[int]
    site_labels: list[str]
    site_symmetry_symbols: list[str]
    uids: list[int]
    orbits: list[WyckoffOrbit]
    warnings: list[str] = field(default_factory=list)

    @property
    def symbol(self) -> str:
        """``"C2/m (12)"`` style display string."""
        return f"{self.international} ({self.number})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": int(self.number),
            "international": self.international,
            "hall": self.hall,
            "hall_number": int(self.hall_number),
            "pointgroup": self.pointgroup,
            "crystal_system": self.crystal_system,
            "choice": self.choice,
            "symprec": float(self.symprec),
            "angle_tolerance": float(self.angle_tolerance),
            "n_operations": int(self.n_operations),
            "wyckoff_letters": list(self.wyckoff_letters),
            "equivalent_atoms": [int(i) for i in self.equivalent_atoms],
            "site_labels": list(self.site_labels),
            "site_symmetry_symbols": list(self.site_symmetry_symbols),
            "uids": [int(u) for u in self.uids],
            "orbits": [o.to_dict() for o in self.orbits],
            "warnings": list(self.warnings),
        }


def _import_spglib() -> Any:
    try:
        import spglib
    except ImportError as exc:  # pragma: no cover - spglib is a declared dependency
        raise ImportError("Symmetry analysis needs spglib>=2.0 (pip install spglib)") from exc
    return spglib


def _ds_get(dataset: Any, key: str) -> Any:
    """Read a dataset field from ``SpglibDataset`` (spglib >= 2.5) or a plain dict (older 2.x)."""
    if hasattr(dataset, key):
        return getattr(dataset, key)
    return dataset[key]


def _check_tolerances(symprec: float, angle_tolerance: float) -> tuple[float, float]:
    sp = float(symprec)
    at = float(angle_tolerance)
    if not math.isfinite(sp) or sp <= 0.0:
        raise ValueError(f"symprec must be a finite positive length in Angstrom, got {symprec!r}")
    if not math.isfinite(at):
        raise ValueError(f"angle_tolerance must be finite (-1 for spglib's default), got {angle_tolerance!r}")
    return sp, at


def _spglib_cell(unit: _Unit) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], list[str]]:
    type_symbols = list(dict.fromkeys(unit.symbols))
    numbers = np.asarray([type_symbols.index(s) + 1 for s in unit.symbols], dtype=np.intc)
    return (np.ascontiguousarray(unit.cell), np.ascontiguousarray(_wrap01(unit.frac)), numbers), type_symbols


def _spglib_dataset(spg_cell: tuple[np.ndarray, np.ndarray, np.ndarray], symprec: float, angle_tolerance: float) -> Any:
    spglib = _import_spglib()
    spglib_error = getattr(spglib, "SpglibError", ())
    with _warnings.catch_warnings():
        # spglib 2.x warns about its legacy error handling on every call
        _warnings.simplefilter("ignore", DeprecationWarning)
        try:
            ds = spglib.get_symmetry_dataset(spg_cell, symprec=symprec, angle_tolerance=angle_tolerance)
        except spglib_error as exc:
            raise ValueError(f"spglib could not determine the space group at symprec={symprec:g} A: {exc}") from exc
    if ds is None:
        raise ValueError(
            f"spglib could not determine the space group at symprec={symprec:g} A "
            "(atoms closer than symprec, or a tolerance too tight for this structure)"
        )
    return ds


def analyze_symmetry(
    structure: Mapping[str, Any],
    *,
    symprec: float = 1e-2,
    angle_tolerance: float = -1.0,
) -> SymmetryInfo:
    """Space group, point group and Wyckoff sites of a periodic neutral structure dict.

    Raises ``ValueError`` for structures without a non-singular 3D cell, without periodic axes,
    without atoms, or when spglib finds no symmetry dataset. Partially periodic structures
    (slabs) are analysed as 3D cells including their vacuum, with a note in ``warnings``.
    Ghost atoms (``ghost_start_index``) are ignored.

    ``wyckoff_letters`` combine the multiplicity of the orbit in the *conventional* cell with
    spglib's Wyckoff letter (``"4g"``). The multiplicity is ``n_in_cell * V_conv / V_cell``,
    which holds for primitive cells, conventional cells and supercells alike. Letters refer to
    spglib's standard setting (default Hall number); for space groups whose Euclidean
    normalizer contains origin shifts the letters of equivalent descriptions can be permuted
    (e.g. ``2b/2c`` <-> ``2a/2d`` in C2/m), exactly as in the ITA.
    """
    sp, at = _check_tolerances(symprec, angle_tolerance)
    unit = _unit_from_structure(structure, require_periodic=True)
    notes: list[str] = []
    if not all(unit.pbc):
        flags = "".join("T" if p else "F" for p in unit.pbc)
        notes.append(f"Partially periodic structure (pbc {flags}): reported the 3D space group of the cell including vacuum.")
    spg_cell, _types = _spglib_cell(unit)
    ds = _spglib_dataset(spg_cell, sp, at)

    number = int(_ds_get(ds, "number"))
    wyckoffs = [str(w) for w in _ds_get(ds, "wyckoffs")]
    cryst_orbits_raw = _ds_get(ds, "crystallographic_orbits")
    equivalent = [int(i) for i in (cryst_orbits_raw if cryst_orbits_raw is not None else _ds_get(ds, "equivalent_atoms"))]
    site_syms_raw = _ds_get(ds, "site_symmetry_symbols")
    site_syms = [str(s).strip() for s in site_syms_raw] if site_syms_raw is not None else [""] * len(wyckoffs)
    std_lattice = np.asarray(_ds_get(ds, "std_lattice"), dtype=np.float64).reshape(3, 3)
    vol_ratio = abs(float(np.linalg.det(std_lattice))) / abs(float(np.linalg.det(unit.cell)))
    map_to_prim = _ds_get(ds, "mapping_to_primitive")
    std_map_to_prim = _ds_get(ds, "std_mapping_to_primitive")

    n = len(unit.symbols)
    reps = list(dict.fromkeys(equivalent))  # orbit representatives in order of first appearance
    members_of: dict[int, list[int]] = {r: [] for r in reps}
    for i, r in enumerate(equivalent):
        members_of[r].append(i)

    multiplicity: dict[int, int] = {}
    if map_to_prim is not None and std_map_to_prim is not None:
        m_prim = [int(x) for x in map_to_prim]
        std_m_prim = [int(x) for x in std_map_to_prim]
        for r in reps:
            prim_set = {m_prim[i] for i in members_of[r]}
            mult = sum(1 for p in std_m_prim if p in prim_set)
            multiplicity[r] = mult if mult >= 1 else max(1, int(round(len(members_of[r]) * vol_ratio)))
    else:
        for r in reps:
            multiplicity[r] = max(1, int(round(len(members_of[r]) * vol_ratio)))
    wy_label = {r: f"{multiplicity[r]}{wyckoffs[r]}" for r in reps}

    # Distinct orbits sharing element + Wyckoff label get _1, _2, ... suffixes
    groups: dict[tuple[str, str], list[int]] = {}
    for r in reps:
        groups.setdefault((unit.symbols[r], wy_label[r]), []).append(r)
    orbit_label: dict[int, str] = {}
    for (elem, wl), group in groups.items():
        for k, r in enumerate(group, start=1):
            orbit_label[r] = f"{elem}_{wl}" if len(group) == 1 else f"{elem}_{wl}_{k}"

    frac_wrapped = _wrap01(unit.frac)
    orbits: list[WyckoffOrbit] = []
    for r in reps:
        mem = members_of[r]
        orbits.append(
            WyckoffOrbit(
                label=orbit_label[r],
                element=unit.symbols[r],
                wyckoff=wy_label[r],
                letter=wyckoffs[r],
                multiplicity=multiplicity[r],
                site_symmetry=site_syms[r] if r < len(site_syms) else "",
                count=len(mem),
                representative_index=r,
                representative_uid=unit.uids[r],
                representative_frac=tuple(float(round(x, 6)) for x in frac_wrapped[r]),
                member_indices=list(mem),
                member_uids=[unit.uids[i] for i in mem],
            )
        )

    return SymmetryInfo(
        number=number,
        international=str(_ds_get(ds, "international")).strip(),
        hall=str(_ds_get(ds, "hall")).strip(),
        hall_number=int(_ds_get(ds, "hall_number")),
        pointgroup=str(_ds_get(ds, "pointgroup")).strip(),
        crystal_system=crystal_system_from_number(number),
        choice=str(_ds_get(ds, "choice") or "").strip(),
        symprec=sp,
        angle_tolerance=at,
        n_operations=int(len(_ds_get(ds, "rotations"))),
        wyckoff_letters=[wy_label[equivalent[i]] for i in range(n)],
        equivalent_atoms=equivalent,
        site_labels=[orbit_label[equivalent[i]] for i in range(n)],
        site_symmetry_symbols=[site_syms[equivalent[i]] if equivalent[i] < len(site_syms) else "" for i in range(n)],
        uids=list(unit.uids),
        orbits=orbits,
        warnings=notes,
    )


def standardize_structure(
    unit: Mapping[str, Any],
    *,
    to_primitive: bool = False,
    symprec: float = 1e-2,
    angle_tolerance: float = -1.0,
    no_idealize: bool = False,
) -> dict[str, Any]:
    """spglib-standardized conventional (or primitive) cell as a fresh neutral structure dict.

    The result has ``uids = 0..N-1``, ``next_uid = N``, zero ``image_shifts`` and fractional
    coordinates wrapped into ``[0, 1)``. Per-atom extras of the input (scalars, vectors, labels)
    are not carried over, because standardization does not map atoms one-to-one.
    """
    sp, at = _check_tolerances(symprec, angle_tolerance)
    src = _unit_from_structure(unit, require_periodic=True)
    spg_cell, type_symbols = _spglib_cell(src)
    spglib = _import_spglib()
    spglib_error = getattr(spglib, "SpglibError", ())
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", DeprecationWarning)
        try:
            res = spglib.standardize_cell(
                spg_cell,
                to_primitive=bool(to_primitive),
                no_idealize=bool(no_idealize),
                symprec=sp,
                angle_tolerance=at,
            )
        except spglib_error as exc:
            raise ValueError(f"spglib could not standardize the cell at symprec={sp:g} A: {exc}") from exc
    if res is None:
        raise ValueError(f"spglib could not standardize the cell at symprec={sp:g} A")
    lattice, frac, numbers = res
    lat = np.asarray(lattice, dtype=np.float64).reshape(3, 3)
    frac_w = _wrap01(np.asarray(frac, dtype=np.float64).reshape(-1, 3))
    symbols = [type_symbols[int(t) - 1] for t in numbers]
    cart = frac_w @ lat
    n = len(symbols)
    return {
        "schema_version": 1,
        "source": str(unit.get("source", "") or ""),
        "symbols": symbols,
        "positions": [[float(x), float(y), float(z)] for x, y, z in cart],
        "cell": [[float(x) for x in row] for row in lat],
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(n)),
        "image_shifts": [[0, 0, 0] for _ in range(n)],
        "next_uid": n,
    }


# ---------------------------------------------------------------------------
# Coordination polyhedra and distortion metrics
# ---------------------------------------------------------------------------

DEFAULT_POLYHEDRA_LIGANDS: frozenset[str] = frozenset({"O", "F", "N", "Cl", "S", "Br", "I"})
DEFAULT_POLYHEDRA_CENTERS: frozenset[str] = frozenset(
    (METAL_ELEMENTS - ALKALI_ALKALINE_METALS) | {"Si", "B", "P", "Ge", "As", "Sb"}
)
DEFAULT_POLYHEDRA_CUTOFF: float = 2.55
IDEAL_TETRAHEDRAL_ANGLE: float = math.degrees(math.acos(-1.0 / 3.0))  # 109.4712...
_TETRA_VOLUME_FACTOR = 8.0 / (9.0 * math.sqrt(3.0))  # V = factor * l0^3, regular tetrahedron
_OCTA_VOLUME_FACTOR = 4.0 / 3.0  # V = factor * l0^3, regular octahedron
_MIN_BOND = 0.4


@dataclass
class PolyhedronMetrics:
    """Geometry and distortion of one coordination polyhedron (lengths in A, angles in deg)."""

    center_uid: int
    center_index: int
    center_symbol: str
    ligand_symbols: list[str]
    ligand_uids: list[int]
    ligand_indices: list[int]
    ligand_image_shifts: list[tuple[int, int, int]]
    ligand_vectors: list[tuple[float, float, float]]
    bond_lengths: list[float]
    cn: int
    shape_label: str
    mean_bond_length: float
    min_bond_length: float
    max_bond_length: float
    distortion_index: float
    volume: float
    quadratic_elongation: float | None
    bond_angle_variance: float | None
    econ: float
    weighted_mean_bond_length: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "center_uid": int(self.center_uid),
            "center_index": int(self.center_index),
            "center_symbol": self.center_symbol,
            "ligand_symbols": list(self.ligand_symbols),
            "ligand_uids": [int(u) for u in self.ligand_uids],
            "ligand_indices": [int(i) for i in self.ligand_indices],
            "ligand_image_shifts": [[int(s) for s in sh] for sh in self.ligand_image_shifts],
            "ligand_vectors": [[float(x) for x in v] for v in self.ligand_vectors],
            "bond_lengths": [float(x) for x in self.bond_lengths],
            "cn": int(self.cn),
            "shape_label": self.shape_label,
            "mean_bond_length": float(self.mean_bond_length),
            "min_bond_length": float(self.min_bond_length),
            "max_bond_length": float(self.max_bond_length),
            "distortion_index": float(self.distortion_index),
            "volume": float(self.volume),
            "quadratic_elongation": None if self.quadratic_elongation is None else float(self.quadratic_elongation),
            "bond_angle_variance": None if self.bond_angle_variance is None else float(self.bond_angle_variance),
            "econ": float(self.econ),
            "weighted_mean_bond_length": float(self.weighted_mean_bond_length),
        }


def _convex_hull_2d_area(xs: np.ndarray, ys: np.ndarray) -> float:
    """Area of the 2D convex hull of ``(xs, ys)`` via Andrew's monotone chain."""
    pts = sorted({(float(x), float(y)) for x, y in zip(xs.tolist(), ys.tolist())})
    if len(pts) < 3:
        return 0.0

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        return 0.0
    hx = np.asarray([p[0] for p in hull], dtype=np.float64)
    hy = np.asarray([p[1] for p in hull], dtype=np.float64)
    return 0.5 * abs(float(np.dot(hx, np.roll(hy, -1)) - np.dot(hy, np.roll(hx, -1))))


def _polygon_area_3d(points: np.ndarray, normal: np.ndarray) -> float:
    c = points.mean(axis=0)
    rel = points - c
    far = int(np.argmax(np.linalg.norm(rel, axis=1)))
    e1 = rel[far] / max(1e-15, float(np.linalg.norm(rel[far])))
    e2 = np.cross(normal, e1)
    return _convex_hull_2d_area(rel @ e1, rel @ e2)


def _hull_volume_numpy(points: np.ndarray) -> float:
    """Exact convex-hull volume by supporting-plane enumeration (pure NumPy; fine for CN <= ~16)."""
    pts = np.asarray(points, dtype=np.float64)
    n = len(pts)
    if n < 4:
        return 0.0
    center = pts.mean(axis=0)
    scale = max(float(np.max(np.linalg.norm(pts - center, axis=1))), 1e-12)
    tol = 1e-7 * scale
    # Cluster coplanar supporting planes by (outward normal, offset) to avoid near-coplanar double counting
    clusters: list[tuple[np.ndarray, float, set[int]]] = []
    for i, j, k in combinations(range(n), 3):
        nrm = np.cross(pts[j] - pts[i], pts[k] - pts[i])
        nn = float(np.linalg.norm(nrm))
        if nn <= 1e-12 * scale * scale:
            continue
        nrm = nrm / nn
        off = float(nrm @ pts[i])
        dist = pts @ nrm - off
        if np.all(dist <= tol):
            pass
        elif np.all(dist >= -tol):
            nrm, off, dist = -nrm, -off, -dist
        else:
            continue
        on_face = set(np.flatnonzero(np.abs(dist) <= tol).tolist())
        merged = False
        for idx, (cn, coff, cverts) in enumerate(clusters):
            if float(nrm @ cn) > 1.0 - 1e-6 and abs(off - coff) <= 5.0 * tol:
                cverts |= on_face
                merged = True
                break
        if not merged:
            clusters.append((nrm, off, on_face))
    vol = 0.0
    for nrm, off, verts in clusters:
        area = _polygon_area_3d(pts[sorted(verts)], nrm)
        vol += area * (off - float(nrm @ center)) / 3.0
    return float(vol)


def polyhedron_volume(vertices: Any) -> float:
    """Convex-hull volume (A^3) of polyhedron vertices; ``0.0`` for fewer than 4 or coplanar points.

    Uses ``scipy.spatial.ConvexHull`` when SciPy is installed, otherwise an exact NumPy hull.
    """
    pts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 4:
        return 0.0
    centered = pts - pts.mean(axis=0)
    sv = np.linalg.svd(centered, compute_uv=False)
    if float(sv[2]) <= 1e-6 * max(float(sv[0]), 1e-12):
        return 0.0
    try:
        from scipy.spatial import ConvexHull
    except ImportError:
        return _hull_volume_numpy(pts)
    try:
        return float(ConvexHull(pts).volume)
    except RuntimeError:  # QhullError subclasses RuntimeError; precision failure on a near-flat set
        return _hull_volume_numpy(pts)


def effective_coordination_number(lengths: Sequence[float], *, max_iter: int = 200, tol: float = 1e-12) -> tuple[float, float]:
    """Hoppe (1979) ECoN and its self-consistent weighted mean bond length ``l_av``.

    ``w_i = exp[1 - (l_i / l_av)^6]``, ``l_av = sum(l_i w_i) / sum(w_i)`` iterated from
    ``l_av = l_min``, ``ECoN = sum(w_i)``. A regular polyhedron gives ``ECoN = CN``.
    """
    l = np.asarray(lengths, dtype=np.float64).reshape(-1)
    if l.size == 0:
        return 0.0, 0.0
    if np.any(l <= 0.0) or not np.all(np.isfinite(l)):
        raise ValueError("bond lengths must be finite and positive")
    l_av = float(np.min(l))
    for _ in range(int(max_iter)):
        w = np.exp(1.0 - (l / l_av) ** 6)
        nxt = float(np.sum(l * w) / np.sum(w))
        done = abs(nxt - l_av) <= tol * nxt
        l_av = nxt
        if done:
            break
    w = np.exp(1.0 - (l / l_av) ** 6)
    return float(np.sum(w)), l_av


def _angles_deg(vectors: np.ndarray) -> np.ndarray:
    unit = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    out = []
    for i, j in combinations(range(len(unit)), 2):
        out.append(math.degrees(math.acos(max(-1.0, min(1.0, float(unit[i] @ unit[j]))))))
    return np.asarray(out, dtype=np.float64)


def _octahedral_cis_angles_deg(vectors: np.ndarray) -> np.ndarray:
    """12 cis angles of a 6-coordinated polyhedron, excluding the 3 disjoint trans pairs maximizing sum(theta)."""
    unit = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    ang_map: dict[tuple[int, int], float] = {}
    for i, j in combinations(range(6), 2):
        ang_map[(i, j)] = math.degrees(math.acos(max(-1.0, min(1.0, float(unit[i] @ unit[j])))))
    best_sum = -1.0
    best_trans: set[tuple[int, int]] = set()
    for j1 in range(1, 6):
        rem = [k for k in range(1, 6) if k != j1]
        a0 = rem[0]
        for idx in range(1, 4):
            b0 = rem[idx]
            c, d = [rem[k] for k in range(1, 4) if k != idx]
            pairs = ((0, j1), (min(a0, b0), max(a0, b0)), (min(c, d), max(c, d)))
            total = sum(ang_map[p] for p in pairs)
            if total > best_sum:
                best_sum = total
                best_trans = set(pairs)
    return np.asarray([val for pair, val in ang_map.items() if pair not in best_trans], dtype=np.float64)


def polyhedron_metrics_from_vectors(vectors: Any) -> dict[str, Any]:
    """Distortion metrics of center-to-ligand vectors ``(n, 3)`` in A.

    - ``distortion_index``: Baur (1974) ``D = (1/n) sum |l_i - <l>| / <l>``.
    - ``volume``: convex-hull volume of the ligand vertices.
    - ``quadratic_elongation`` (CN 4 or 6): Robinson et al. (1971) ``<lambda> = (1/n) sum (l_i/l_0)^2``,
      ``l_0`` = center-to-vertex distance of the regular tetrahedron (``V = 8/(9 sqrt 3) l_0^3``) or
      octahedron (``V = 4/3 l_0^3``) of equal volume.
    - ``bond_angle_variance`` (CN 4 or 6): Robinson et al. (1971) ``sigma^2 = sum (theta_i - theta_0)^2 / (m - 1)``
      over the 6 tetrahedral angles (``theta_0 = 109.47``) or the 12 cis octahedral angles (``theta_0 = 90``,
      the 3 trans angles - the largest - excluded).
    - ``econ``: Hoppe (1979) effective coordination number.
    """
    v = np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
    n = len(v)
    if n == 0:
        raise ValueError("a polyhedron needs at least one ligand vector")
    l = np.linalg.norm(v, axis=1)
    if np.any(l <= 1e-9):
        raise ValueError("ligand vectors must be non-zero")
    mean_l = float(np.mean(l))
    dist_idx = float(np.mean(np.abs(l - mean_l)) / mean_l)
    vol = polyhedron_volume(v) if n >= 4 else 0.0
    square_planar = n == 4 and vol <= 0.05 * mean_l**3
    if n == 4:
        shape = "Square planar" if square_planar else "Tetrahedron"
    elif n == 5:
        shape = "Trigonal bipyramid / Sq. pyramid"
    elif n == 6:
        shape = "Octahedron"
    else:
        shape = f"Polyhedron (CN={n})"

    quad: float | None = None
    bav: float | None = None
    if n in (4, 6) and not square_planar and vol > 1e-9:
        factor = _TETRA_VOLUME_FACTOR if n == 4 else _OCTA_VOLUME_FACTOR
        l0 = (vol / factor) ** (1.0 / 3.0)
        quad = float(np.mean((l / l0) ** 2))
    if n == 4 and not square_planar:
        ang = _angles_deg(v)
        bav = float(np.sum((ang - IDEAL_TETRAHEDRAL_ANGLE) ** 2) / (len(ang) - 1))
    elif n == 6 and vol > 1e-9:
        ang = _octahedral_cis_angles_deg(v)
        bav = float(np.sum((ang - 90.0) ** 2) / (len(ang) - 1))
    econ, l_w = effective_coordination_number(l)
    return {
        "bond_lengths": [float(x) for x in l],
        "cn": n,
        "shape_label": shape,
        "mean_bond_length": mean_l,
        "min_bond_length": float(np.min(l)),
        "max_bond_length": float(np.max(l)),
        "distortion_index": dist_idx,
        "volume": float(vol),
        "quadratic_elongation": quad,
        "bond_angle_variance": bav,
        "econ": econ,
        "weighted_mean_bond_length": l_w,
    }


def _image_ranges(unit: _Unit, max_cut: float) -> list[tuple[int, ...]]:
    if not unit.has_cell:
        return [(0,), (0,), (0,)]
    vol = abs(float(np.linalg.det(unit.cell)))
    ranges: list[tuple[int, ...]] = []
    for ax in range(3):
        if not unit.pbc[ax]:
            ranges.append((0,))
            continue
        face = float(np.linalg.norm(np.cross(unit.cell[(ax + 1) % 3], unit.cell[(ax + 2) % 3])))
        height = vol / max(face, 1e-12)
        n_img = min(6, max(1, int(math.ceil(max_cut / max(height, 1e-6) + 0.5))))
        ranges.append(tuple(range(-n_img, n_img + 1)))
    return ranges


def analyze_polyhedra(
    structure: Mapping[str, Any],
    *,
    bond_rules: BondRules | None = None,
    center_elements: Sequence[str] | None = None,
    ligand_elements: Sequence[str] | None = None,
    polyhedra_cfg: Mapping[str, Any] | None = None,
) -> list[PolyhedronMetrics]:
    """Coordination polyhedra (CN >= ``min_vertices``, default 4) with distortion metrics.

    Center and ligand selection follow the ATMOS polyhedra defaults (``viewport3d``): centers are
    metals except alkali / alkaline-earth plus Si, B, P, Ge, As, Sb; ligands are O, F, N, Cl, S,
    Br, I. ``polyhedra_cfg`` takes the ``style["polyhedra"]`` keys ``centers``, ``ligands``,
    ``cutoff`` (default 2.55 A), ``min_vertices`` and ``max_vertices`` (default 4 and 12);
    ``center_elements`` / ``ligand_elements`` override the configured sets. A unified
    ``bond_rules`` replaces the single cutoff by its per-pair ``(min, max)`` window.

    Bond vectors are taken on the *unit* structure with periodic images (never on a
    boundary-clipped display), so a polyhedron spanning the cell boundary is complete;
    ``ligand_image_shifts`` give the lattice translation applied to each ligand's stored position.
    Ghost atoms are ignored.
    """
    if not isinstance(structure, Mapping):
        raise ValueError(f"structure must be a neutral structure dict, got {type(structure).__name__}")
    raw_syms = structure.get("symbols") or []
    if not raw_syms or _main_count(structure, len(raw_syms)) == 0:
        return []
    unit = _unit_from_structure(structure, require_periodic=False)
    if bond_rules is None and isinstance(structure.get("bond_rules"), Mapping):
        bond_rules = BondRules.from_dict(structure["bond_rules"])
    cfg = dict(polyhedra_cfg or {})
    if center_elements is not None:
        centers = {str(s) for s in center_elements}
    elif isinstance(cfg.get("centers"), (list, tuple, set, frozenset)):
        centers = {str(s) for s in cfg["centers"]}
    else:
        centers = set(DEFAULT_POLYHEDRA_CENTERS)
    if ligand_elements is not None:
        ligands = {str(s) for s in ligand_elements}
    elif isinstance(cfg.get("ligands"), (list, tuple, set, frozenset)):
        ligands = {str(s) for s in cfg["ligands"]}
    else:
        ligands = set(DEFAULT_POLYHEDRA_LIGANDS)
    cutoff = float(cfg.get("cutoff", DEFAULT_POLYHEDRA_CUTOFF))
    min_v = max(4, int(cfg.get("min_vertices", 4)))
    max_v = max(min_v, int(cfg.get("max_vertices", 12)))
    if not math.isfinite(cutoff) or cutoff <= _MIN_BOND:
        raise ValueError(f"polyhedra cutoff must be > {_MIN_BOND} A, got {cutoff!r}")

    center_idx = [i for i, s in enumerate(unit.symbols) if s in centers]
    lig_idx = np.asarray([i for i, s in enumerate(unit.symbols) if s in ligands], dtype=np.int64)
    if not center_idx or lig_idx.size == 0:
        return []
    lig_syms = [unit.symbols[int(j)] for j in lig_idx]
    unified = bond_rules is not None and bond_rules.is_customized
    has_anions = any(str(el) in ANIONS for el in unit.symbols)

    def window(c_sym: str) -> tuple[np.ndarray, np.ndarray]:
        if unified:
            rng = [bond_rules.pair_range(c_sym, ls, has_anions=has_anions) for ls in lig_syms]  # type: ignore[union-attr]
            lo = np.maximum(_MIN_BOND, np.asarray([r[0] for r in rng], dtype=np.float64))
            hi = np.asarray([r[1] for r in rng], dtype=np.float64)
            return lo, hi
        return np.full(len(lig_syms), _MIN_BOND), np.full(len(lig_syms), cutoff)

    windows = {s: window(s) for s in sorted({unit.symbols[i] for i in center_idx})}
    max_cut = max(float(np.max(w[1])) for w in windows.values())
    ranges = _image_ranges(unit, max_cut)
    shifts = np.asarray([(a, b, c) for a in ranges[0] for b in ranges[1] for c in ranges[2]], dtype=np.int64)
    periodic_axes = np.asarray([unit.has_cell and p for p in unit.pbc], dtype=bool)

    out: list[PolyhedronMetrics] = []
    lig_tree = None
    lig_tree_orig = None
    lig_tree_tot_base = None
    use_kdtree = unit.has_cell and (len(lig_idx) * len(shifts) > 512)
    if use_kdtree:
        try:
            from scipy.spatial import cKDTree

            lig_frac_all = unit.frac[lig_idx]
            lig_wrap = np.where(periodic_axes[None, :], -np.floor(lig_frac_all), 0.0).astype(np.int64)
            lig_frac_w = lig_frac_all + lig_wrap
            ext_ranges = tuple(
                range(-max(abs(r[0]), abs(r[-1])) - 1, max(abs(r[0]), abs(r[-1])) + 2) if periodic_axes[ax] else (0,)
                for ax, r in enumerate(ranges)
            )
            ext_shifts = np.asarray(
                [(a, b, c) for a in ext_ranges[0] for b in ext_ranges[1] for c in ext_ranges[2]],
                dtype=np.int64,
            )
            # Prune each periodic image shift to the cutoff shell [-m, 1+m] before building the KD-tree
            vol = abs(float(np.linalg.det(unit.cell)))
            margins = np.zeros(3, dtype=np.float64)
            for ax in range(3):
                if periodic_axes[ax]:
                    face_area = float(np.linalg.norm(np.cross(unit.cell[(ax + 1) % 3], unit.cell[(ax + 2) % 3])))
                    height = vol / max(face_area, 1e-9)
                    margins[ax] = max_cut / max(height, 1e-6) + 1e-6
            cart_chunks: list[np.ndarray] = []
            orig_chunks: list[np.ndarray] = []
            tot_chunks: list[np.ndarray] = []
            base_lig_ids = np.arange(len(lig_idx), dtype=np.int64)
            for sh in ext_shifts:
                img_frac = lig_frac_w + sh[None, :]
                keep = np.ones(len(lig_idx), dtype=bool)
                for ax in range(3):
                    if periodic_axes[ax]:
                        keep &= (img_frac[:, ax] >= -margins[ax]) & (img_frac[:, ax] <= 1.0 + margins[ax])
                if not np.any(keep):
                    continue
                cart_chunks.append(img_frac[keep] @ unit.cell)
                orig_chunks.append(base_lig_ids[keep])
                tot_chunks.append(lig_wrap[keep] + sh[None, :])
            if cart_chunks:
                lig_tree = cKDTree(np.concatenate(cart_chunks, axis=0))
                lig_tree_orig = np.concatenate(orig_chunks)
                lig_tree_tot_base = np.concatenate(tot_chunks, axis=0)
        except ImportError:
            lig_tree = None

    for ci in center_idx:
        c_sym = unit.symbols[ci]
        lo, hi = windows[c_sym]
        if lig_tree is not None and lig_tree_orig is not None and lig_tree_tot_base is not None:
            c_frac = unit.frac[ci]
            c_wrap = np.where(periodic_axes, -np.floor(c_frac), 0.0).astype(np.int64)
            c_cart_w = (c_frac + c_wrap) @ unit.cell
            cands = lig_tree.query_ball_point(c_cart_w, r=float(np.max(hi)) + 1e-6)
            if not cands:
                continue
            cand_arr = np.asarray(cands, dtype=np.int64)
            cand_li = lig_tree_orig[cand_arr]
            cand_tot = lig_tree_tot_base[cand_arr] - c_wrap[None, :]
            d_frac_c = unit.frac[lig_idx[cand_li]] - c_frac
            cand_vec = (d_frac_c + cand_tot) @ unit.cell
            cand_dist = np.linalg.norm(cand_vec, axis=1)
            ok = (cand_dist >= lo[cand_li]) & (cand_dist <= hi[cand_li] + 1e-9)
            if not np.any(ok):
                continue
            sel_li = cand_li[ok]
            sel_tot = cand_tot[ok]
            sel_vec = cand_vec[ok]
            sel_dist = cand_dist[ok]
            # Deduplicate identical (ligand, image shift) pairs if any
            order = np.lexsort((sel_tot[:, 2], sel_tot[:, 1], sel_tot[:, 0], sel_li, sel_dist))
            sel_li, sel_tot, sel_vec = sel_li[order], sel_tot[order], sel_vec[order]
            if sel_li.size < min_v:
                continue
            sel_li, sel_tot, sel_vec = sel_li[:max_v], sel_tot[:max_v], sel_vec[:max_v]
            if sel_li.size < min_v:
                continue
            li, vecs, tot_pairs = sel_li, sel_vec, sel_tot
        else:
            if unit.has_cell:
                chunk_sz = max(1, 200_000 // max(1, len(shifts)))
                match_li: list[np.ndarray] = []
                match_tot: list[np.ndarray] = []
                match_vec: list[np.ndarray] = []
                match_dist: list[np.ndarray] = []
                for start in range(0, len(lig_idx), chunk_sz):
                    sub_idx = lig_idx[start : start + chunk_sz]
                    d_frac = unit.frac[sub_idx] - unit.frac[ci]
                    base = np.where(periodic_axes[None, :], -np.round(d_frac), 0.0).astype(np.int64)
                    tot_c = base[:, None, :] + shifts[None, :, :]
                    vec_c = (d_frac[:, None, :] + tot_c) @ unit.cell
                    dist_c = np.linalg.norm(vec_c, axis=2)
                    lo_c = lo[start : start + chunk_sz, None]
                    hi_c = hi[start : start + chunk_sz, None]
                    ok_c = (dist_c >= lo_c) & (dist_c <= hi_c + 1e-9)
                    li_c, si_c = np.nonzero(ok_c)
                    if li_c.size:
                        match_li.append(li_c + start)
                        match_tot.append(tot_c[li_c, si_c])
                        match_vec.append(vec_c[li_c, si_c])
                        match_dist.append(dist_c[li_c, si_c])
                if not match_li:
                    continue
                sel_li = np.concatenate(match_li)
                sel_tot = np.concatenate(match_tot, axis=0)
                sel_vec = np.concatenate(match_vec, axis=0)
                sel_dist = np.concatenate(match_dist)
            else:
                vec_raw = unit.cart[lig_idx] - unit.cart[ci]
                dist_raw = np.linalg.norm(vec_raw, axis=1)
                ok = (dist_raw >= lo) & (dist_raw <= hi + 1e-9)
                sel_li = np.nonzero(ok)[0]
                if sel_li.size < min_v:
                    continue
                sel_tot = np.zeros((sel_li.size, 3), dtype=np.int64)
                sel_vec = vec_raw[sel_li]
                sel_dist = dist_raw[sel_li]
            if sel_li.size < min_v:
                continue
            order = np.lexsort((sel_tot[:, 2], sel_tot[:, 1], sel_tot[:, 0], sel_li, sel_dist))
            li = sel_li[order][:max_v]
            tot_pairs = sel_tot[order][:max_v]
            vecs = sel_vec[order][:max_v]
            if li.size < min_v:
                continue
        m = polyhedron_metrics_from_vectors(vecs)
        lig_atoms = [int(lig_idx[k]) for k in li]
        out.append(
            PolyhedronMetrics(
                center_uid=unit.uids[ci],
                center_index=ci,
                center_symbol=c_sym,
                ligand_symbols=[unit.symbols[j] for j in lig_atoms],
                ligand_uids=[unit.uids[j] for j in lig_atoms],
                ligand_indices=lig_atoms,
                ligand_image_shifts=[tuple(int(x) for x in row) for row in tot_pairs],
                ligand_vectors=[tuple(float(x) for x in row) for row in vecs],
                bond_lengths=m["bond_lengths"],
                cn=m["cn"],
                shape_label=m["shape_label"],
                mean_bond_length=m["mean_bond_length"],
                min_bond_length=m["min_bond_length"],
                max_bond_length=m["max_bond_length"],
                distortion_index=m["distortion_index"],
                volume=m["volume"],
                quadratic_elongation=m["quadratic_elongation"],
                bond_angle_variance=m["bond_angle_variance"],
                econ=m["econ"],
                weighted_mean_bond_length=m["weighted_mean_bond_length"],
            )
        )
    return out


POLYHEDRA_CSV_COLUMNS: tuple[str, ...] = (
    "center_uid",
    "center_symbol",
    "shape",
    "cn",
    "ligands",
    "mean_bond_length_A",
    "min_bond_length_A",
    "max_bond_length_A",
    "distortion_index",
    "volume_A3",
    "quadratic_elongation",
    "bond_angle_variance_deg2",
    "econ",
)


def _ligand_formula(symbols: Sequence[str]) -> str:
    counts = Counter(symbols)
    return "".join(f"{el}{counts[el] if counts[el] > 1 else ''}" for el in sorted(counts))


def polyhedra_to_csv_rows(results: Sequence[PolyhedronMetrics]) -> list[dict[str, Any]]:
    """One row per polyhedron keyed by :data:`POLYHEDRA_CSV_COLUMNS` (``""`` for undefined metrics)."""
    rows: list[dict[str, Any]] = []
    for p in results:
        rows.append(
            {
                "center_uid": int(p.center_uid),
                "center_symbol": p.center_symbol,
                "shape": p.shape_label,
                "cn": int(p.cn),
                "ligands": _ligand_formula(p.ligand_symbols),
                "mean_bond_length_A": round(float(p.mean_bond_length), 6),
                "min_bond_length_A": round(float(p.min_bond_length), 6),
                "max_bond_length_A": round(float(p.max_bond_length), 6),
                "distortion_index": round(float(p.distortion_index), 6),
                "volume_A3": round(float(p.volume), 6),
                "quadratic_elongation": "" if p.quadratic_elongation is None else round(float(p.quadratic_elongation), 6),
                "bond_angle_variance_deg2": "" if p.bond_angle_variance is None else round(float(p.bond_angle_variance), 4),
                "econ": round(float(p.econ), 6),
            }
        )
    return rows


def polyhedra_to_csv(results: Sequence[PolyhedronMetrics]) -> str:
    """CSV text (header + rows) of :func:`polyhedra_to_csv_rows`."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(POLYHEDRA_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(polyhedra_to_csv_rows(results))
    return buf.getvalue()


def reduce_miller(hkl: Any) -> tuple[np.ndarray, int]:
    """``(hkl / gcd, gcd)`` for an integer index triple, e.g. ``(2, 2, 0) -> ((1, 1, 0), 2)``."""
    idx = miller_indices(hkl)
    g = int(reduce(math.gcd, (abs(int(x)) for x in idx)))
    return (idx // g).astype(np.int64), g
