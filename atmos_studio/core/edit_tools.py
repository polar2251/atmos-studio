"""Geometry and bookkeeping behind the viewport edit tools (``G`` Move, ``B`` Build).

Maps displayed (possibly replicated) atoms to unit-structure uids, lays out the translate gizmo,
turns pointer drags into translations, places new atoms, and unprojects screen points onto the
view plane. Every function is pure NumPy so the GUI and the tests share the same arithmetic.

This module imports neither Qt, OpenGL nor Blender.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from atmos_studio.convert import structure_image_shifts, structure_uids
from atmos_studio.core.edit_journal import fixed_uids
from atmos_studio.core.pbc import mic as _pbc_mic

EDIT_TOOLS: tuple[str, ...] = ("move", "build")
GIZMO_MODES: tuple[str, ...] = ("cartesian", "lattice")
BUILD_ACTIONS: tuple[str, ...] = ("add", "substitute", "fix", "delete")
QUICK_ELEMENTS: tuple[str, ...] = ("H", "C", "N", "O", "S", "Pt")
ROTATE_AXES: dict[str, tuple[float, float, float]] = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
}
CARTESIAN_LABELS: tuple[str, str, str] = ("X", "Y", "Z")
LATTICE_LABELS: tuple[str, str, str] = ("a", "b", "c")
DRAG_EPSILON_A = 1e-3  # Å; drags shorter than this commit nothing
NEIGHBOR_SCALE = 1.25  # neighbours of a build target: d < NEIGHBOR_SCALE * (r_i + r_j)


# ---- elements ----


def normalize_element(text: Any) -> str | None:
    """Canonical element symbol for ``text`` (``"pt"`` -> ``"Pt"``), or ``None`` when unknown."""
    from ase.data import atomic_numbers

    raw = str(text or "").strip()
    sym = raw[:1].upper() + raw[1:].lower()
    if not sym or sym not in atomic_numbers or atomic_numbers[sym] == 0:
        return None
    return sym


def covalent_radius(symbol: str) -> float:
    from ase.data import atomic_numbers, covalent_radii

    sym = normalize_element(symbol)
    if sym is None:
        raise ValueError(f"Unknown element {symbol!r}")
    return float(covalent_radii[atomic_numbers[sym]])


# ---- display <-> unit identity ----


def unit_uids_for_display(
    display: Mapping[str, Any] | None,
    indices: Sequence[int],
    unit: Mapping[str, Any] | None = None,
) -> list[int]:
    """Unique unit uids behind displayed atom ``indices`` (order kept, periodic copies collapsed).

    With ``unit`` given, uids the unit structure lacks (ghost or derived atoms) are dropped.
    """
    if not isinstance(display, Mapping):
        return []
    uids = structure_uids(dict(display))
    alive = set(structure_uids(dict(unit))) if isinstance(unit, Mapping) else None
    out: list[int] = []
    seen: set[int] = set()
    for raw in indices:
        i = int(raw)
        if not 0 <= i < len(uids):
            continue
        uid = int(uids[i])
        if uid in seen or (alive is not None and uid not in alive):
            continue
        seen.add(uid)
        out.append(uid)
    return out


def display_indices_for_uids(
    display: Mapping[str, Any] | None,
    uids: Sequence[int],
    *,
    home_only: bool = False,
) -> list[int]:
    """Displayed atoms carrying any of ``uids``.

    ``home_only`` keeps one atom per uid: the ``(0, 0, 0)`` copy when shown, else the first copy.
    """
    if not isinstance(display, Mapping):
        return []
    wanted = {int(u) for u in uids}
    all_uids = structure_uids(dict(display))
    if not home_only:
        return [i for i, u in enumerate(all_uids) if u in wanted]
    shifts = structure_image_shifts(dict(display))
    first: dict[int, int] = {}
    home: dict[int, int] = {}
    for i, (u, sh) in enumerate(zip(all_uids, shifts)):
        if u not in wanted:
            continue
        first.setdefault(u, i)
        if sh == (0, 0, 0):
            home.setdefault(u, i)
    return sorted(home.get(u, first[u]) for u in first)


def fixed_display_indices(display: Mapping[str, Any] | None, unit: Mapping[str, Any] | None) -> list[int]:
    """Displayed atoms (all periodic copies) whose unit atom has at least one frozen axis."""
    if not isinstance(display, Mapping) or not isinstance(unit, Mapping):
        return []
    frozen = fixed_uids(unit)
    return display_indices_for_uids(display, frozen) if frozen else []


def unit_point_from_display(
    point: Sequence[float],
    display: Mapping[str, Any],
    unit: Mapping[str, Any],
    ref_index: int,
) -> np.ndarray:
    """Express a displayed-space point in unit coordinates through a reference atom.

    Display positions can carry periodic shifts or a wrap translation; the offset from a displayed
    atom to the point is the same in both frames, so ``unit_pos(ref) + (point - display_pos(ref))``.
    """
    d_pos = np.asarray(display.get("positions", []), dtype=np.float64).reshape(-1, 3)
    if not 0 <= int(ref_index) < len(d_pos):
        raise ValueError(f"Reference atom {ref_index} is outside the displayed structure")
    uid = int(structure_uids(dict(display))[int(ref_index)])
    u_uids = structure_uids(dict(unit))
    if uid not in u_uids:
        raise ValueError(f"Reference atom uid {uid} is not in the unit structure")
    u_pos = np.asarray(unit.get("positions", []), dtype=np.float64).reshape(-1, 3)
    return u_pos[u_uids.index(uid)] + (np.asarray(point, dtype=np.float64).reshape(3) - d_pos[int(ref_index)])


def nearest_atom_index(positions: Any, point: Sequence[float]) -> int | None:
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if not len(pos):
        return None
    d = pos - np.asarray(point, dtype=np.float64).reshape(3)
    return int(np.argmin((d * d).sum(axis=1)))


# ---- move gizmo ----


def structure_cell(structure: Mapping[str, Any] | None) -> np.ndarray | None:
    """Non-singular 3x3 cell of ``structure``, else ``None``."""
    if not isinstance(structure, Mapping) or not structure.get("has_cell") or structure.get("cell") is None:
        return None
    try:
        cell = np.asarray(structure["cell"], dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) <= 1e-9:
        return None
    return cell


def selection_centroid(positions: Any, indices: Sequence[int]) -> np.ndarray | None:
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    idx = [int(i) for i in indices if 0 <= int(i) < len(pos)]
    if not idx:
        return None
    return pos[idx].mean(axis=0)


def gizmo_axes(mode: str, cell: Any = None) -> tuple[np.ndarray, tuple[str, str, str], str]:
    """``(unit axis rows, labels, effective mode)``; lattice mode falls back to Cartesian without a cell."""
    if mode == "lattice" and cell is not None:
        c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        norms = np.linalg.norm(c, axis=1)
        if np.all(norms > 1e-9):
            return c / norms[:, None], LATTICE_LABELS, "lattice"
    return np.eye(3), CARTESIAN_LABELS, "cartesian"


def axis_drag_distance(mouse_delta_px: Sequence[float], screen_vector: Sequence[float]) -> float:
    """Å moved along an axis whose screen image is ``screen_vector`` (px per Å) for a pointer delta.

    Only the pointer component along the projected axis counts; an axis pointing at the camera
    (screen image shorter than ~1e-3 px/Å) yields 0.
    """
    sv = np.asarray(screen_vector, dtype=np.float64).reshape(2)
    l2 = float(np.dot(sv, sv))
    if l2 < 1e-6:
        return 0.0
    return float(np.dot(np.asarray(mouse_delta_px, dtype=np.float64).reshape(2), sv)) / l2


def point_segment_distance(p: Sequence[float], a: Sequence[float], b: Sequence[float]) -> float:
    p_, a_, b_ = (np.asarray(v, dtype=np.float64).reshape(2) for v in (p, a, b))
    ab = b_ - a_
    l2 = float(np.dot(ab, ab))
    t = 0.0 if l2 < 1e-12 else min(1.0, max(0.0, float(np.dot(p_ - a_, ab)) / l2))
    return float(np.linalg.norm(p_ - (a_ + t * ab)))


def hit_test_gizmo(
    point: Sequence[float],
    origin_px: Sequence[float],
    tips_px: Sequence[Sequence[float]],
    tolerance_px: float = 7.0,
    *,
    min_length_px: float = 4.0,
) -> int | None:
    """Index of the gizmo axis nearest ``point`` within ``tolerance_px``; axes shorter than
    ``min_length_px`` on screen (pointing at the camera) are not grabbable."""
    best: tuple[float, int] | None = None
    o = np.asarray(origin_px, dtype=np.float64).reshape(2)
    for k, tip in enumerate(tips_px):
        t = np.asarray(tip, dtype=np.float64).reshape(2)
        if float(np.linalg.norm(t - o)) < min_length_px:
            continue
        d = point_segment_distance(point, o, t)
        if d <= tolerance_px and (best is None or d < best[0]):
            best = (d, k)
    return None if best is None else best[1]


def translate_edit_params(
    uids: Sequence[int],
    values: Sequence[float],
    *,
    lattice: bool = False,
    cell: Any = None,
) -> dict[str, Any]:
    """``translate_atoms`` params; lattice values are fractional and need a cell."""
    vec = [float(v) for v in values]
    if len(vec) != 3:
        raise ValueError(f"Translation needs 3 components, got {len(vec)}")
    if lattice:
        if cell is None:
            raise ValueError("Lattice translation needs a cell")
        return {"uids": [int(u) for u in uids], "delta": vec, "fractional": True}
    return {"uids": [int(u) for u in uids], "delta": vec, "fractional": False}


def rotate_edit_params(uids: Sequence[int], axis: str, angle_deg: float) -> dict[str, Any]:
    """``rotate_atoms`` params about a Cartesian axis through the selection centroid."""
    key = str(axis).upper()
    if key not in ROTATE_AXES:
        raise ValueError(f"Rotation axis must be one of {', '.join(ROTATE_AXES)}, got {axis!r}")
    return {"uids": [int(u) for u in uids], "axis": list(ROTATE_AXES[key]), "angle_deg": float(angle_deg)}


def format_delta_readout(distance: float, label: str, *, lattice_length: float | None = None) -> str:
    """Compact drag readout: ``ΔX +0.42 Å`` or ``Δa +0.42 Å (+0.105)`` for a lattice axis."""
    text = f"Δ{label} {distance:+.2f} Å"
    if lattice_length is not None and lattice_length > 1e-9:
        text += f" ({distance / lattice_length:+.3f})"
    return text


# ---- build placement ----


def minimum_image(
    vectors: Any,
    cell: Any,
    pbc: Sequence[bool] = (True, True, True),
) -> np.ndarray:
    """Shortest periodic images of displacement ``vectors`` (rows) in a cell with rows a, b, c."""
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(c)):
        raise ValueError("cell must be a finite (3, 3) matrix")
    pbc_t = tuple(bool(flag) for flag in pbc)
    if len(pbc_t) != 3:
        raise ValueError(f"pbc must have 3 elements, got {len(pbc_t)}")
    if all(pbc_t):
        np.linalg.inv(c)
    elif any(pbc_t):
        basis = c[np.asarray(pbc_t, dtype=bool)]
        np.linalg.inv(basis @ basis.T)
    vec = np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
    return _pbc_mic(vec, c, pbc_t).reshape(-1, 3)


def outward_direction(
    positions: Any,
    symbols: Sequence[str],
    target: int,
    fallback: Sequence[float],
    *,
    cell: Any = None,
) -> np.ndarray:
    """Unit vector pointing away from the bonded neighbours of atom ``target``.

    Neighbours are atoms closer than ``NEIGHBOR_SCALE * (r_cov_i + r_cov_j)``; with a periodic
    ``cell`` their minimum images count, so pass unit-cell atoms (not replicated copies). When there
    are none, or they surround the atom symmetrically (bulk site), ``fallback`` (typically the
    camera's back vector, pointing at the viewer) is used.
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    fb = np.asarray(fallback, dtype=np.float64).reshape(3)
    fb = fb / max(float(np.linalg.norm(fb)), 1e-12)
    if not 0 <= int(target) < len(pos):
        raise ValueError(f"Atom {target} is outside the structure")
    p0 = pos[int(target)]
    r0 = covalent_radius(symbols[int(target)])
    rel = pos - p0
    if cell is not None:
        rel = minimum_image(rel, cell)
    dist = np.linalg.norm(rel, axis=1)
    # Unknown symbols (dummies, labels) count with a carbon-like radius
    lut = {s: (covalent_radius(s) if normalize_element(s) else 0.77) for s in set(map(str, symbols))}
    radii = np.fromiter((lut[str(s)] for s in symbols), dtype=np.float64, count=len(symbols))
    mask = (dist > 1e-6) & (dist < NEIGHBOR_SCALE * (radii + r0))
    if not np.any(mask):
        return fb
    pull = -(rel[mask] / dist[mask][:, None]).sum(axis=0)
    norm = float(np.linalg.norm(pull))
    # Symmetric shells cancel; below ~0.3 of one bond direction treat the site as buried
    if norm < 0.3:
        return fb
    out = pull / norm
    # Prefer the side facing the viewer when the outward normal points away from it
    if float(np.dot(out, fb)) < -0.2:
        return fb
    return out


def placement_on_atom(
    positions: Any,
    symbols: Sequence[str],
    target: int,
    new_symbol: str,
    fallback: Sequence[float],
    *,
    cell: Any = None,
) -> np.ndarray:
    """Position for a new ``new_symbol`` atom bonded to ``target`` at ``r_cov(target) + r_cov(new)``."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    direction = outward_direction(pos, symbols, target, fallback, cell=cell)
    bond = covalent_radius(symbols[int(target)]) + covalent_radius(new_symbol)
    return pos[int(target)] + direction * bond


def unproject_ortho(
    sx: float,
    sy: float,
    fw: float,
    fh: float,
    *,
    target: Sequence[float],
    right: Sequence[float],
    up: Sequence[float],
    back: Sequence[float],
    px_per_a: float,
    plane_point: Sequence[float],
) -> np.ndarray:
    """World point under frame pixel ``(sx, sy)`` on the view-parallel plane through ``plane_point``."""
    t = np.asarray(target, dtype=np.float64)
    r, u, b = (np.asarray(v, dtype=np.float64) for v in (right, up, back))
    ppa = max(float(px_per_a), 1e-9)
    depth = float(np.dot(np.asarray(plane_point, dtype=np.float64) - t, b))
    return t + r * ((sx - fw * 0.5) / ppa) + u * ((fh * 0.5 - sy) / ppa) + b * depth


def unproject_persp(
    sx: float,
    sy: float,
    fw: float,
    fh: float,
    *,
    cam_pos: Sequence[float],
    right: Sequence[float],
    up: Sequence[float],
    back: Sequence[float],
    focal_px: float,
    plane_point: Sequence[float],
) -> np.ndarray | None:
    """Perspective counterpart of :func:`unproject_ortho`; ``None`` if the plane is behind the camera."""
    c = np.asarray(cam_pos, dtype=np.float64)
    r, u, b = (np.asarray(v, dtype=np.float64) for v in (right, up, back))
    ray = -b * float(focal_px) + r * (sx - fw * 0.5) + u * (fh * 0.5 - sy)
    denom = float(np.dot(ray, b))
    if abs(denom) < 1e-12:
        return None
    t = float(np.dot(np.asarray(plane_point, dtype=np.float64) - c, b)) / denom
    if t <= 0:
        return None
    return c + ray * t


def editing_chip_text(tool: str, n_ops: int) -> str:
    """Label of the editing chip: op count once edits exist, else the active edit tool."""
    if n_ops > 0:
        return f"EDITING · {n_ops} op" + ("" if n_ops == 1 else "s")
    return {"move": "EDITING · Move", "build": "EDITING · Build"}.get(tool, "EDITING")
