"""L1 structure edits: an ordered journal of destructive operations with stable ``uid`` lineage.

Layer order: L0 source frame -> **L1 edit journal** -> L2a analysis -> Boundary/Wrap/Unwrap expansion
-> L2b slices -> L3 presentation. L1 edits change the unit structure itself (atoms, elements,
positions, cell, constraints); everything downstream is re-evaluated from the edited structure.

Conventions
-----------
``uid``
    Stable atom id. Edits never renumber surviving atoms. New atoms take ids from a monotonic
    allocator whose high-water mark is stored as ``next_uid`` on the structure dict, so a deleted
    uid is never handed out again. The uid an edit allocates is written back into the recorded
    op's params (``uid`` / ``first_uid``), which makes replay and ``.atmos.json`` deterministic.
``fixed_axes``
    Per-atom ``[fa, fb, fc]``; ``True`` freezes the coordinate along lattice vector a/b/c (VASP
    ``Selective dynamics`` ``F`` flag, ASE ``FixScaled`` mask); ``[True, True, True]`` is ``FixAtoms``.
    Without a cell the flags refer to x/y/z. The key is absent when no atom is fixed.
Lineage kinds
    ``1:1`` same atoms, ``1:0`` atoms removed, ``0:1`` atoms added, ``0:k`` a batch of atoms added
    (``add_fragment``, ``cap_hydrogens``), ``1:k`` atoms copied into new atoms (``make_supercell``,
    ``cleave_surface``), ``k:1`` atoms merged (reserved).
Builder ops
    ``add_fragment``, ``cap_hydrogens`` and ``set_positions`` store explicit Cartesian coordinates
    planned by :mod:`atmos_studio.core.molecular_builder`, so replay and undo never re-run a planner.

Structure dicts are never modified in place: every edit returns a new dict that shares unchanged
rows with its input, so callers must treat structure dicts and their rows as read-only.

The geometry kernels in this module only use NumPy; :func:`export_journal_as_ase_script` copies
them verbatim into the exported script, so the script and the GUI run the same arithmetic.

This module imports neither Qt nor Blender.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np

from atmos_studio.convert import (
    _NEUTRAL_NON_VECTOR_TOP_KEYS,
    _looks_like_top_level_vector_field,
    _remap_named_selections,
    ase_atom_uids,
    fixed_axes_constraints,
    fixed_axes_from_atoms,
    structure_image_shifts,
    structure_uids,
)
from atmos_studio.core.energy_labels import (
    drop_labels,
    has_labels,
    label_kind,
    repeats_periodic_axes_only,
    scale_total_energy,
)
from atmos_studio.core.pbc import complete_open_axes
from atmos_studio.core.surface_cut import cut_surface, surface_basis

EDIT_LINEAGE: dict[str, str] = {
    "delete_atoms": "1:0",
    "substitute_element": "1:1",
    "add_atom": "0:1",
    "translate_atoms": "1:1",
    "rotate_atoms": "1:1",
    "set_fixed_atoms": "1:1",
    "add_vacuum": "1:1",
    "make_supercell": "1:k",
    "cleave_surface": "1:k",
    "transform_cell": "1:1",
    "add_fragment": "0:k",
    "cap_hydrogens": "0:k",
    "set_positions": "1:1",
}
EDIT_KINDS: tuple[str, ...] = tuple(EDIT_LINEAGE)
TRANSFORM_CELL_MODES: tuple[str, ...] = ("center", "wrap", "niggli", "scale", "set_cell", "standardize")
FIXED_MODES: tuple[str, ...] = ("set", "clear")

CLASH_FACTOR = 0.55  # a pair clashes when d < CLASH_FACTOR * (r_cov_i + r_cov_j)
MIN_DISTANCE_SEARCH = 2.2  # Å; neighbour-list search radius for min distance on large structures
UNDO_DEPTH = 50
_MAX_LAYER_A = 1.5  # Å; thicker groups of atoms are several atomic layers
_MIN_LAYER_TOL_A = 0.05  # Å; planes closer than this always share a layer
WRAP_EPS = 1e-7

# Display-derived caches rebuilt downstream of L1; an edit drops them
_DERIVED_KEYS: tuple[str, ...] = (
    "color_by_colors",
    "color_by",
    "atom_colors",
    "atom_materials",
    "atom_styles",
    "light_sources",
    "dashed_bonds",
    "polyhedra",
    "dof",
    "show_cell_vectors",
)
# Data tied to the old cell; edits that change the cell drop it
_CELL_BOUND_KEYS: tuple[str, ...] = ("isosurfaces", "volumetric")
# Per-atom top-level rows recognised even when the shape heuristic would not pick them up
_ROW_KEYS: frozenset[str] = frozenset(
    {
        "symbols",
        "positions",
        "uids",
        "image_shifts",
        "fixed_axes",
        "site_labels",
        "colors",
        "alphas",
        "radius_scales",
        "forces",
        "magmoms",
        "momenta",
        "displacement",
        "initial_magmoms",
    }
)
_CARTESIAN_VECTOR_KEYS: tuple[str, ...] = ("forces", "momenta", "displacement", "velocities")


def _drop_frame_bound_vectors(out: dict[str, Any]) -> None:
    """Drop Cartesian frame-bound vector arrays (including 3D vector magmoms)."""
    for key in ("vectors", *_CARTESIAN_VECTOR_KEYS):
        out.pop(key, None)
    for mag_key in ("magmoms", "initial_magmoms"):
        val = out.get(mag_key)
        if isinstance(val, (list, tuple)) and val and isinstance(val[0], (list, tuple, np.ndarray)):
            out.pop(mag_key, None)
_CONTAINERS: tuple[str, ...] = ("scalars", "vectors")
_MISSING: Any = type("_Missing", (), {"__repr__": lambda self: "<missing>"})()
_DIRECT_SCAN_LIMIT = 4_000_000  # touched x total atom pairs scanned directly before using a neighbour list

FieldPath = tuple[str, ...]


# ---- Geometry kernels (NumPy only; copied verbatim into exported scripts) ----


def rotation_matrix(axis, angle_deg):
    """Rodrigues rotation matrix for ``angle_deg`` degrees about ``axis`` (right-handed)."""
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    t = np.radians(float(angle_deg))
    c, s = np.cos(t), np.sin(t)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return c * np.eye(3) + s * kx + (1.0 - c) * np.outer(k, k)


def contiguous_points(points, cell, pbc, anchor=None):
    """Shift ``points`` by lattice vectors so each is the periodic image closest to ``anchor`` (or the first point)."""
    pts = np.array(points, dtype=float)
    if cell is None or len(pts) == 0 or (anchor is None and len(pts) < 2):
        return pts
    cell = np.asarray(cell, dtype=float)
    ref = pts[0] if anchor is None else np.asarray(anchor, dtype=float)
    frac = np.linalg.solve(cell.T, (pts - ref).T).T
    shift = np.zeros_like(frac)
    for ax in range(3):
        if pbc[ax]:
            shift[:, ax] = np.round(frac[:, ax])
    return pts - shift @ cell


def rotate_points(points, cell, pbc, axis, angle_deg, center=None):
    """Rotate a group of atoms rigidly; a group split across the cell boundary is made whole first.

    ``center=None`` rotates about the centroid of the (whole) group; when an explicit ``center`` is
    given under PBC, each atom is unwrapped to its periodic image closest to ``center``.
    """
    pts = contiguous_points(points, cell, pbc, anchor=center)
    c = pts.mean(axis=0) if center is None else np.asarray(center, dtype=float)
    return (pts - c) @ rotation_matrix(axis, angle_deg).T + c


def slab_contiguous_shifts(frac_axis):
    """Integer lattice shifts along one axis that put the largest empty gap at the cell edge.

    Returns zeros when the atoms are already contiguous along the axis.
    """
    f = np.asarray(frac_axis, dtype=float)
    if len(f) < 2:
        return np.zeros(len(f), dtype=int)
    wrapped = f - np.floor(f)
    order = np.sort(wrapped)
    gaps = np.diff(np.concatenate([order, [order[0] + 1.0]]))
    k = int(np.argmax(gaps))
    if f.max() - f.min() <= 1.0 - gaps[k] + 1e-9:
        return np.zeros(len(f), dtype=int)
    start = order[(k + 1) % len(order)]
    target = wrapped + (wrapped < start)
    return np.round(target - f).astype(int)


def vacuum_cell(cell, axis, vacuum):
    """``cell`` with lattice vector ``axis`` stretched so its height grows by ``vacuum`` Å."""
    cell = np.array(cell, dtype=float)
    i, j = [k for k in range(3) if k != axis]
    normal = np.cross(cell[i], cell[j])
    normal = normal / np.linalg.norm(normal)
    height = abs(float(np.dot(cell[axis], normal)))
    cell[axis] = cell[axis] * ((height + vacuum) / height)
    return cell


def add_vacuum_positions(positions, cell, pbc, axis, vacuum, center=True):
    """Add ``vacuum`` Å along lattice vector ``axis``; returns ``(positions, new_cell)``.

    Along a periodic axis a slab split by the cell boundary is first made contiguous (lattice
    translations only); ``center=True`` then centres the atoms along that axis.
    """
    pos = np.array(positions, dtype=float)
    cell = np.asarray(cell, dtype=float)
    if pbc[axis] and len(pos):
        frac = np.linalg.solve(cell.T, pos.T).T
        shifts = slab_contiguous_shifts(frac[:, axis])
        if shifts.any():
            pos = pos + shifts[:, None] * cell[axis]
    new_cell = vacuum_cell(cell, axis, vacuum)
    if center and len(pos):
        f = np.linalg.solve(new_cell.T, pos.T).T[:, axis]
        pos = pos + (0.5 - 0.5 * (f.min() + f.max())) * new_cell[axis]
    return pos, new_cell


def supercell_translations(matrix):
    """Lattice translations (integer rows, old-cell units) filling one supercell ``matrix @ cell``.

    A translation ``t`` belongs to the supercell when ``t @ inv(matrix)`` lies in ``[0, 1)``; the
    test uses exact integer adjugate arithmetic. The zero translation comes first.
    """
    p = np.asarray(matrix, dtype=np.int64).reshape(3, 3)
    adj = np.array(
        [
            [
                p[(j + 1) % 3, (i + 1) % 3] * p[(j + 2) % 3, (i + 2) % 3]
                - p[(j + 1) % 3, (i + 2) % 3] * p[(j + 2) % 3, (i + 1) % 3]
                for j in range(3)
            ]
            for i in range(3)
        ],
        dtype=np.int64,
    )
    det = int(p[0] @ adj[:, 0])
    if det <= 0:
        raise ValueError(f"Supercell matrix must have a positive determinant, got {det}")
    corners = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], dtype=np.int64) @ p
    lo, hi = corners.min(axis=0), corners.max(axis=0)
    grid = np.array(
        np.meshgrid(*[np.arange(lo[k], hi[k] + 1) for k in range(3)], indexing="ij"), dtype=np.int64
    ).reshape(3, -1).T
    u = grid @ adj
    keep = np.all((u >= 0) & (u < det), axis=1)
    t = grid[keep]
    t = t[np.argsort(np.any(t != 0, axis=1), kind="stable")]
    if len(t) != det:
        raise ValueError(f"Supercell enumeration found {len(t)} translations, expected {det}")
    return t


def center_positions(positions, cell):
    """Translate atoms so their extent is centred in the cell along all three lattice vectors."""
    pos = np.array(positions, dtype=float)
    if not len(pos):
        return pos
    cell = np.asarray(cell, dtype=float)
    frac = np.linalg.solve(cell.T, pos.T).T
    return pos + (0.5 - 0.5 * (frac.min(axis=0) + frac.max(axis=0))) @ cell


def wrap_positions(positions, cell, pbc, eps=1e-7):
    """Move atoms into the cell along periodic axes by whole lattice vectors (atoms inside stay bit-identical)."""
    pos = np.array(positions, dtype=float)
    if not len(pos):
        return pos
    cell = np.asarray(cell, dtype=float)
    frac = np.linalg.solve(cell.T, pos.T).T
    shift = np.zeros_like(frac)
    for ax in range(3):
        if pbc[ax]:
            shift[:, ax] = np.floor(frac[:, ax] + eps)
    if not shift.any():
        return pos
    moved = np.any(shift != 0, axis=1)
    pos[moved] = pos[moved] - shift[moved] @ cell
    return pos


def rescale_positions(positions, old_cell, new_cell):
    """Cartesian positions with the same fractional coordinates in ``new_cell``."""
    pos = np.array(positions, dtype=float)
    if not len(pos):
        return pos
    return np.linalg.solve(np.asarray(old_cell, dtype=float).T, pos.T).T @ np.asarray(new_cell, dtype=float)


# ---- Parameter validation ----


def _fail(where: str, message: str) -> ValueError:
    return ValueError(f"{where}: {message}")


def _int(value: Any, where: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer, float, np.floating)):
        raise _fail(where, f"must be an integer, got {value!r}")
    if isinstance(value, (float, np.floating)) and (not math.isfinite(float(value)) or float(value) != round(float(value))):
        raise _fail(where, f"must be an integer, got {value!r}")
    return int(value)


def _float(value: Any, where: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise _fail(where, f"must be a number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise _fail(where, f"must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise _fail(where, f"must be finite, got {value!r}")
    return out


def _vec3(value: Any, where: str) -> list[float]:
    if not isinstance(value, (list, tuple, np.ndarray)) or np.ndim(value) != 1 or len(value) != 3:
        raise _fail(where, f"must be a list of 3 numbers, got {value!r}")
    return [_float(v, f"{where}[{k}]") for k, v in enumerate(value)]


def _mask3(value: Any, where: str) -> list[bool]:
    if isinstance(value, (bool, np.bool_)):
        return [bool(value)] * 3
    if isinstance(value, (list, tuple, np.ndarray)) and np.ndim(value) == 1 and len(value) == 3:
        items = value.tolist() if isinstance(value, np.ndarray) else value
        if all(isinstance(v, (bool, np.bool_)) for v in items):
            return [bool(v) for v in items]
    raise _fail(where, f"must be true/false or a list of 3 booleans [a, b, c], got {value!r}")


def _uid_list(value: Any, where: str, *, allow_empty: bool = False) -> list[int]:
    if value is None:
        value = []
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        value = [value]
    if not isinstance(value, (list, tuple, np.ndarray)) or (isinstance(value, np.ndarray) and value.ndim != 1):
        raise _fail(where, f"must be a list of atom uids, got {value!r}")
    out: list[int] = []
    seen: set[int] = set()
    for k, v in enumerate(value):
        uid = _int(v, f"{where}[{k}]")
        if uid not in seen:
            seen.add(uid)
            out.append(uid)
    if not out and not allow_empty:
        raise _fail(where, "needs at least one atom uid")
    return out


def _element(value: Any, where: str) -> str:
    from ase.data import atomic_numbers

    text = str(value or "").strip()
    sym = text[:1].upper() + text[1:].lower()
    if sym not in atomic_numbers or atomic_numbers[sym] == 0:
        raise _fail(where, f"unknown element {value!r}")
    return sym


def _uids_hash(uids: Sequence[int]) -> str:
    """Short deterministic digest of an ordered atom-uid sequence (for exact 1:k stale-lineage checks)."""
    raw = ",".join(str(int(u)) for u in uids).encode("ascii")
    return hashlib.sha256(raw).hexdigest()[:16]


def _optional_nonneg_int(value: Any, where: str) -> int | None:
    if value is None:
        return None
    n = _int(value, where)
    if n < 0:
        raise _fail(where, f"must be >= 0, got {n}")
    return n


def _optional_str(value: Any, where: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise _fail(where, f"must be a non-empty string or null, got {value!r}")
    return value.strip()


def _optional_uid(value: Any, where: str) -> int | None:
    if value is None:
        return None
    uid = _int(value, where)
    if uid < 0:
        raise _fail(where, f"must be >= 0, got {uid}")
    return uid


def _axis(value: Any, where: str) -> int:
    if isinstance(value, str) and value.strip().lower() in ("a", "b", "c"):
        return "abc".index(value.strip().lower())
    axis = _int(value, where)
    if axis not in (0, 1, 2):
        raise _fail(where, f"must be 0, 1 or 2 (a, b, c), got {value!r}")
    return axis


def _int_matrix(value: Any, where: str) -> list[list[int]]:
    rows = value
    if isinstance(rows, (list, tuple)) and len(rows) == 3 and all(not isinstance(r, (list, tuple, np.ndarray)) for r in rows):
        reps = [_int(v, f"{where}[{k}]") for k, v in enumerate(rows)]
        rows = [[reps[0], 0, 0], [0, reps[1], 0], [0, 0, reps[2]]]
    if not isinstance(rows, (list, tuple, np.ndarray)) or len(rows) != 3:
        raise _fail(where, f"must be a 3x3 integer matrix or [na, nb, nc], got {value!r}")
    out: list[list[int]] = []
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != 3:
            raise _fail(where, f"row {i} must have 3 integers, got {row!r}")
        out.append([_int(v, f"{where}[{i}][{j}]") for j, v in enumerate(row)])
    det = round(float(np.linalg.det(np.asarray(out, dtype=float))))
    if det <= 0:
        raise _fail(where, f"must have a positive determinant, got {det}")
    return out


def _cell_matrix(value: Any, where: str) -> list[list[float]]:
    if not isinstance(value, (list, tuple, np.ndarray)) or len(value) != 3:
        raise _fail(where, f"must be a 3x3 matrix, got {value!r}")
    out = [_vec3(row, f"{where}[{i}]") for i, row in enumerate(value)]
    if abs(float(np.linalg.det(np.asarray(out)))) <= 1e-9:
        raise _fail(where, "must be non-singular")
    return out


def _vec3_list(value: Any, where: str) -> list[list[float]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, np.ndarray)) or len(value) == 0:
        raise _fail(where, f"must be a non-empty list of [x, y, z] positions, got {value!r}")
    return [_vec3(v, f"{where}[{k}]") for k, v in enumerate(value)]


def _element_list(value: Any, where: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple, np.ndarray)) or len(value) == 0:
        raise _fail(where, f"must be a non-empty list of element symbols, got {value!r}")
    return [_element(v, f"{where}[{k}]") for k, v in enumerate(value)]


def _line(value: Any, where: str) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise _fail(where, "must be a single line")
    return text or None


def _metadata(value: Any, where: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise _fail(where, f"must be an object, got {value!r}")
    out = _json_copy(value)
    try:
        json.dumps(out, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise _fail(where, f"must hold JSON values only ({exc})") from exc
    return out


def _known(params: Mapping[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise _fail(where, f"unknown parameter(s) {', '.join(map(repr, unknown))}; allowed: {', '.join(sorted(allowed))}")


def normalize_edit_params(kind: str, params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validated, JSON-safe params for ``kind`` with defaults filled in; raises ``ValueError``."""
    p = dict(params or {})
    w = kind
    if kind == "delete_atoms":
        _known(p, {"uids"}, w)
        return {"uids": _uid_list(p.get("uids"), f"{w}.uids")}
    if kind == "substitute_element":
        _known(p, {"uids", "element"}, w)
        return {"uids": _uid_list(p.get("uids"), f"{w}.uids"), "element": _element(p.get("element"), f"{w}.element")}
    if kind == "add_atom":
        _known(p, {"element", "position", "fractional", "fixed", "uid"}, w)
        return {
            "element": _element(p.get("element"), f"{w}.element"),
            "position": _vec3(p.get("position"), f"{w}.position"),
            "fractional": bool(p.get("fractional", False)),
            "fixed": _mask3(p.get("fixed", False), f"{w}.fixed"),
            "uid": _optional_uid(p.get("uid"), f"{w}.uid"),
        }
    if kind == "translate_atoms":
        _known(p, {"uids", "delta", "fractional"}, w)
        return {
            "uids": _uid_list(p.get("uids"), f"{w}.uids"),
            "delta": _vec3(p.get("delta"), f"{w}.delta"),
            "fractional": bool(p.get("fractional", False)),
        }
    if kind == "rotate_atoms":
        _known(p, {"uids", "axis", "angle_deg", "center"}, w)
        axis = _vec3(p.get("axis"), f"{w}.axis")
        if float(np.linalg.norm(axis)) <= 1e-12:
            raise _fail(f"{w}.axis", "must not be the zero vector")
        center = p.get("center")
        return {
            "uids": _uid_list(p.get("uids"), f"{w}.uids"),
            "axis": axis,
            "angle_deg": _float(p.get("angle_deg"), f"{w}.angle_deg"),
            "center": None if center is None else _vec3(center, f"{w}.center"),
        }
    if kind == "set_fixed_atoms":
        _known(p, {"uids", "fixed", "mode"}, w)
        mode = str(p.get("mode", "set")).strip().lower()
        if mode not in FIXED_MODES:
            raise _fail(f"{w}.mode", f"must be one of {', '.join(FIXED_MODES)}, got {p.get('mode')!r}")
        return {
            "uids": _uid_list(p.get("uids"), f"{w}.uids", allow_empty=mode == "clear"),
            "fixed": _mask3(p.get("fixed", True), f"{w}.fixed"),
            "mode": mode,
        }
    if kind == "add_vacuum":
        _known(p, {"axis", "vacuum", "center"}, w)
        vacuum = _float(p.get("vacuum"), f"{w}.vacuum")
        if vacuum <= 0.0:
            raise _fail(f"{w}.vacuum", f"must be > 0 Å, got {vacuum}")
        return {"axis": _axis(p.get("axis", 2), f"{w}.axis"), "vacuum": vacuum, "center": bool(p.get("center", True))}
    if kind == "make_supercell":
        _known(p, {"matrix", "reps", "first_uid", "parent_uids_hash", "allocated_uids"}, w)
        if ("matrix" in p) == ("reps" in p):
            raise _fail(w, "needs exactly one of 'matrix' (3x3 integers) or 'reps' ([na, nb, nc])")
        raw = p["matrix"] if "matrix" in p else p["reps"]
        out_sc: dict[str, Any] = {
            "matrix": _int_matrix(raw, f"{w}.matrix"),
            "first_uid": _optional_uid(p.get("first_uid"), f"{w}.first_uid"),
        }
        ph = _optional_str(p.get("parent_uids_hash"), f"{w}.parent_uids_hash")
        if ph is not None:
            out_sc["parent_uids_hash"] = ph
        au = _optional_nonneg_int(p.get("allocated_uids"), f"{w}.allocated_uids")
        if au is not None:
            out_sc["allocated_uids"] = au
        return out_sc
    if kind == "cleave_surface":
        _known(p, {"hkl", "layers", "vacuum", "periodic", "tol", "first_uid", "parent_uids_hash", "allocated_uids", "basis"}, w)
        hkl_raw = p.get("hkl")
        if not isinstance(hkl_raw, (list, tuple, np.ndarray)) or np.ndim(hkl_raw) != 1 or len(hkl_raw) != 3:
            raise _fail(f"{w}.hkl", f"must be 3 Miller indices, got {hkl_raw!r}")
        hkl = [_int(v, f"{w}.hkl[{k}]") for k, v in enumerate(hkl_raw)]
        if not any(hkl):
            raise _fail(f"{w}.hkl", "must not be (0, 0, 0)")
        layers = _int(p.get("layers"), f"{w}.layers")
        if layers < 1:
            raise _fail(f"{w}.layers", f"must be >= 1, got {layers}")
        vacuum = _float(p.get("vacuum", 10.0), f"{w}.vacuum")
        if vacuum < 0.0:
            raise _fail(f"{w}.vacuum", f"must be >= 0 Å, got {vacuum}")
        tol = _float(p.get("tol", 1e-10), f"{w}.tol")
        if tol <= 0.0:
            raise _fail(f"{w}.tol", f"must be > 0, got {tol}")
        out_cl: dict[str, Any] = {
            "hkl": hkl,
            "layers": layers,
            "vacuum": vacuum,
            "periodic": bool(p.get("periodic", True)),
            "tol": tol,
            "first_uid": _optional_uid(p.get("first_uid"), f"{w}.first_uid"),
        }
        if p.get("basis") is not None:
            raw = p["basis"]
            if not isinstance(raw, (list, tuple)) or [len(r) if isinstance(r, (list, tuple)) else 0 for r in raw] != [3, 3, 3]:
                raise _fail(f"{w}.basis", f"must be a 3x3 integer matrix, got {raw!r}")
            basis = [[_int(v, f"{w}.basis") for v in row] for row in raw]
            (a, b, c), (d, e, f), (g, h, i) = basis
            det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
            along = [sum(x * y for x, y in zip(row, hkl)) for row in basis]
            if abs(det) != 1 or along[:2] != [0, 0] or along[2] <= 0:
                raise _fail(f"{w}.basis", f"does not describe the ({hkl[0]} {hkl[1]} {hkl[2]}) surface: {basis}")
            out_cl["basis"] = basis
        ph = _optional_str(p.get("parent_uids_hash"), f"{w}.parent_uids_hash")
        if ph is not None:
            out_cl["parent_uids_hash"] = ph
        au = _optional_nonneg_int(p.get("allocated_uids"), f"{w}.allocated_uids")
        if au is not None:
            out_cl["allocated_uids"] = au
        return out_cl
    if kind == "transform_cell":
        mode = str(p.get("mode", "")).strip().lower()
        if mode not in TRANSFORM_CELL_MODES:
            raise _fail(f"{w}.mode", f"must be one of {', '.join(TRANSFORM_CELL_MODES)}, got {p.get('mode')!r}")
        if mode == "standardize":
            _known(
                p,
                {
                    "mode",
                    "to_primitive",
                    "symprec",
                    "angle_tolerance",
                    "no_idealize",
                    "first_uid",
                    "parent_uids_hash",
                    "allocated_uids",
                },
                w,
            )
            symprec = _float(p.get("symprec", 1e-2), f"{w}.symprec")
            if symprec <= 0.0:
                raise _fail(f"{w}.symprec", f"must be > 0, got {symprec}")
            angle_tol = _float(p.get("angle_tolerance", -1.0), f"{w}.angle_tolerance")
            out_std: dict[str, Any] = {
                "mode": "standardize",
                "to_primitive": bool(p.get("to_primitive", False)),
                "symprec": symprec,
                "angle_tolerance": angle_tol,
                "no_idealize": bool(p.get("no_idealize", False)),
                "first_uid": _optional_uid(p.get("first_uid"), f"{w}.first_uid"),
            }
            ph = _optional_str(p.get("parent_uids_hash"), f"{w}.parent_uids_hash")
            if ph is not None:
                out_std["parent_uids_hash"] = ph
            au = _optional_nonneg_int(p.get("allocated_uids"), f"{w}.allocated_uids")
            if au is not None:
                out_std["allocated_uids"] = au
            return out_std
        _known(p, {"mode", "scale", "cell", "scale_atoms"}, w)
        out: dict[str, Any] = {"mode": mode, "scale": None, "cell": None, "scale_atoms": bool(p.get("scale_atoms", True))}
        if mode == "scale":
            raw_scale = p.get("scale")
            if isinstance(raw_scale, np.ndarray) and raw_scale.ndim == 0:
                raw_scale = raw_scale.item()
            factors = (
                [_float(raw_scale, f"{w}.scale")] * 3
                if not isinstance(raw_scale, (list, tuple, np.ndarray))
                else _vec3(raw_scale, f"{w}.scale")
            )
            if any(f <= 0.0 for f in factors):
                raise _fail(f"{w}.scale", f"factors must be > 0, got {raw_scale!r}")
            out["scale"] = factors
        elif mode == "set_cell":
            out["cell"] = _cell_matrix(p.get("cell"), f"{w}.cell")
        return out
    if kind == "add_fragment":
        _known(p, {"symbols", "positions", "replace_uid", "formal_charge", "spin_multiplicity", "fragment_key", "label", "first_uid"}, w)
        symbols = _element_list(p.get("symbols"), f"{w}.symbols")
        positions = _vec3_list(p.get("positions"), f"{w}.positions")
        if len(positions) != len(symbols):
            raise _fail(w, f"has {len(symbols)} symbols but {len(positions)} positions")
        spin = _int(p.get("spin_multiplicity", 1), f"{w}.spin_multiplicity")
        if spin < 1:
            raise _fail(f"{w}.spin_multiplicity", f"must be >= 1, got {spin}")
        return {
            "symbols": symbols,
            "positions": positions,
            "replace_uid": _optional_uid(p.get("replace_uid"), f"{w}.replace_uid"),
            "formal_charge": _int(p.get("formal_charge", 0), f"{w}.formal_charge"),
            "spin_multiplicity": spin,
            "fragment_key": _line(p.get("fragment_key"), f"{w}.fragment_key"),
            "label": _line(p.get("label"), f"{w}.label"),
            "first_uid": _optional_uid(p.get("first_uid"), f"{w}.first_uid"),
        }
    if kind == "cap_hydrogens":
        _known(p, {"positions", "parent_uids", "first_uid"}, w)
        positions = _vec3_list(p.get("positions"), f"{w}.positions")
        parents = p.get("parent_uids")
        if isinstance(parents, (str, bytes)) or not isinstance(parents, (list, tuple, np.ndarray)) or len(parents) != len(positions):
            raise _fail(f"{w}.parent_uids", f"must list one parent uid per hydrogen ({len(positions)}), got {parents!r}")
        p_uids = []
        for k, v in enumerate(parents):
            uid = _int(v, f"{w}.parent_uids[{k}]")
            if uid < 0:
                raise _fail(f"{w}.parent_uids[{k}]", f"uid must be >= 0, got {uid}")
            p_uids.append(uid)
        return {
            "positions": positions,
            "parent_uids": p_uids,
            "first_uid": _optional_uid(p.get("first_uid"), f"{w}.first_uid"),
        }
    if kind == "set_positions":
        _known(p, {"uids", "positions", "source", "metadata"}, w)
        raw_pos = p.get("positions")
        raw_uids = p.get("uids")
        if isinstance(raw_pos, Mapping):
            if raw_uids is not None:
                raise _fail(w, "give either {uid: [x, y, z]} positions or uids + positions, not both")
            try:
                raw_uids = [int(k) if isinstance(k, str) else k for k in raw_pos]
            except ValueError as exc:
                raise _fail(f"{w}.positions", f"keys must be atom uids, got {list(raw_pos)!r}") from exc
            raw_pos = list(raw_pos.values())
        uids = _uid_list(raw_uids, f"{w}.uids")
        positions = _vec3_list(raw_pos, f"{w}.positions")
        if len(positions) != len(uids) or (isinstance(raw_uids, (list, tuple, np.ndarray)) and len(raw_uids) != len(uids)):
            raise _fail(w, f"needs one position per distinct uid, got {len(positions)} position(s) for uids {raw_uids!r}")
        return {
            "uids": uids,
            "positions": positions,
            "source": _line(p.get("source"), f"{w}.source") or "manual",
            "metadata": _metadata(p.get("metadata"), f"{w}.metadata"),
        }
    raise ValueError(f"Unknown edit kind {kind!r}; expected one of {', '.join(EDIT_KINDS)}")


# ---- Data types ----


DEFAULT_LAYER_ID = "layer_1"


@dataclass
class EditOp:
    """One recorded L1 edit (JSON form: ``{"id", "kind", "params"}``, optional ``"enabled"``, ``"layer"``)."""

    id: str
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    layer: str = DEFAULT_LAYER_ID

    def __post_init__(self) -> None:
        self.id = str(self.id or "").strip()
        if not self.id or any(ord(ch) < 32 or ord(ch) == 127 for ch in self.id):
            raise ValueError("Edit op id must be a non-empty single-line string")
        self.kind = str(self.kind or "").strip().lower()
        if self.kind not in EDIT_LINEAGE:
            raise ValueError(f"Unknown edit kind {self.kind!r}; expected one of {', '.join(EDIT_KINDS)}")
        self.params = normalize_edit_params(self.kind, self.params)
        self.enabled = bool(self.enabled)
        self.layer = str(self.layer or DEFAULT_LAYER_ID).strip() or DEFAULT_LAYER_ID

    @property
    def lineage(self) -> str:
        return EDIT_LINEAGE[self.kind]

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "kind": self.kind, "params": _json_copy(self.params)}
        if not self.enabled:
            out["enabled"] = False
        if self.layer != DEFAULT_LAYER_ID:
            out["layer"] = self.layer
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EditOp":
        if not isinstance(data, Mapping):
            raise ValueError(f"Edit op must be a mapping, got {type(data).__name__}")
        params = data.get("params")
        if params is not None and not isinstance(params, Mapping):
            raise ValueError(f"Edit op {data.get('id')!r}: params must be a mapping")
        raw_enabled = data.get("enabled", True)
        if not isinstance(raw_enabled, bool):
            raise ValueError(f"Edit op {data.get('id')!r}: enabled must be a boolean, got {raw_enabled!r}")
        raw_layer = data.get("layer", DEFAULT_LAYER_ID)
        if not isinstance(raw_layer, str) or not raw_layer.strip():
            raise ValueError(f"Edit op {data.get('id')!r}: layer must be a non-empty string, got {raw_layer!r}")
        return cls(
            id=str(data.get("id") or ""),
            kind=str(data.get("kind") or ""),
            params=dict(params or {}),
            enabled=raw_enabled,
            layer=raw_layer.strip(),
        )


def _json_copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_copy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_copy(v) for v in value]
    return value


def edit_ops_to_dicts(ops: Sequence[EditOp]) -> list[dict[str, Any]]:
    return [op.to_dict() for op in ops]


def edit_ops_from_dicts(data: Any) -> list[EditOp]:
    """Rebuild a journal; raises ``ValueError`` naming the first malformed or duplicate-id entry."""
    if data is None:
        return []
    if not isinstance(data, (list, tuple)):
        raise ValueError("edit_journal must be a list of edit ops")
    ops: list[EditOp] = []
    seen: set[str] = set()
    for k, item in enumerate(data):
        try:
            op = item if isinstance(item, EditOp) else EditOp.from_dict(item)
        except ValueError as exc:
            raise ValueError(f"edit_journal[{k}]: {exc}") from exc
        if op.id in seen:
            raise ValueError(f"edit_journal[{k}]: duplicate op id {op.id!r}")
        seen.add(op.id)
        ops.append(op)
    return ops


@dataclass
class EditDiagnostics:
    """Sanity checks of one edit; ``clash_pairs`` hold ``(uid_i, uid_j, distance)``."""

    clash_pairs: list[tuple[int, int, float]] = field(default_factory=list)
    min_distance: float | None = None
    formula_before: str = ""
    formula_after: str = ""
    fixed_before: int = 0
    fixed_after: int = 0
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "clash_pairs": [[int(a), int(b), float(d)] for a, b, d in self.clash_pairs],
            "min_distance": self.min_distance,
            "formula_before": self.formula_before,
            "formula_after": self.formula_after,
            "fixed_before": self.fixed_before,
            "fixed_after": self.fixed_after,
            "summary": self.summary,
        }


@dataclass
class EditResult:
    """Outcome of :func:`apply_edit_op`.

    ``lineage`` holds ``kind``; ``mapping`` as ``(old_uid, new_uid)`` pairs for the atoms the edit
    touched (every other uid maps to itself); ``deleted_uids``; ``added_uids``; and ``origin_map``
    ``{new_uid: (parent_uid, (i, j, k))}`` for copied atoms. ``op`` is the edit as recorded, with any
    allocated uids filled in. ``command`` is set when an undoable result was requested.
    """

    structure: dict[str, Any]
    lineage: dict[str, Any]
    diagnostics: EditDiagnostics | None
    op: EditOp
    command: "EditCommand | None" = None


def require_single_frame(n_frames: int) -> None:
    """Raise when destructive edits are attempted on a multi-frame trajectory."""
    if int(n_frames) > 1:
        raise ValueError(
            f"Structure edits need a single structure, but this document holds {int(n_frames)} frames; "
            "extract the frame as a snapshot first"
        )


# ---- Structure helpers ----


def _n_atoms(s: Mapping[str, Any]) -> int:
    return len(s.get("symbols", []) or [])


def _as_list(value: Any) -> list[Any]:
    return value.tolist() if isinstance(value, np.ndarray) else list(value)


def _is_rows(value: Any, n: int) -> bool:
    return isinstance(value, (list, tuple, np.ndarray)) and len(value) == n


def _field_map(s: Mapping[str, Any]) -> dict[FieldPath, list[Any]]:
    """Every per-atom column of ``s`` keyed by path: ``("positions",)``, ``("scalars", "charge")``, ..."""
    n = _n_atoms(s)
    out: dict[FieldPath, list[Any]] = {}
    for key, value in s.items():
        if key in _CONTAINERS:
            continue
        if key in _ROW_KEYS:
            if _is_rows(value, n):
                out[(key,)] = _as_list(value)
        elif key not in _NEUTRAL_NON_VECTOR_TOP_KEYS and _looks_like_top_level_vector_field(value, n):
            out[(key,)] = _as_list(value)
    for container in _CONTAINERS:
        raw = s.get(container)
        if isinstance(raw, Mapping):
            for name, col in raw.items():
                if _is_rows(col, n):
                    out[(container, str(name))] = _as_list(col)
    return out


def _get_path(s: Mapping[str, Any], path: FieldPath) -> Any:
    if len(path) == 1:
        return s.get(path[0], _MISSING)
    cont = s.get(path[0])
    return cont.get(path[1], _MISSING) if isinstance(cont, Mapping) else _MISSING


def _set_path(out: dict[str, Any], path: FieldPath, value: Any) -> None:
    """Set (or remove, for ``_MISSING``) a field on a dict the caller owns; containers are copied on write."""
    if len(path) == 1:
        if value is _MISSING:
            out.pop(path[0], None)
        else:
            out[path[0]] = value
        return
    cont = dict(out.get(path[0]) or {})
    if value is _MISSING:
        cont.pop(path[1], None)
    else:
        cont[path[1]] = value
    out[path[0]] = cont


def _same(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _positions(s: Mapping[str, Any]) -> np.ndarray:
    n = _n_atoms(s)
    pos = np.asarray(s.get("positions", []) or [], dtype=np.float64).reshape(-1, 3)
    if len(pos) != n:
        raise ValueError(f"Structure has {n} symbols but {len(pos)} positions")
    return pos


def _rows3(arr: np.ndarray) -> list[list[float]]:
    return [[float(x), float(y), float(z)] for x, y, z in np.asarray(arr, dtype=np.float64).reshape(-1, 3)]


def _cell(s: Mapping[str, Any]) -> np.ndarray | None:
    """The 3x3 cell when the structure has a non-singular one, else ``None``."""
    if not s.get("has_cell") or s.get("cell") is None:
        return None
    try:
        cell = np.asarray(s["cell"], dtype=np.float64).reshape(3, 3)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) <= 1e-12:
        return None
    return cell


def _pbc(s: Mapping[str, Any]) -> list[bool]:
    has_cell = _cell(s) is not None
    raw = s.get("pbc", [has_cell] * 3)
    flags = [bool(raw[k]) if isinstance(raw, (list, tuple, np.ndarray)) and k < len(raw) else has_cell for k in range(3)]
    return flags if has_cell else [False, False, False]


def _origin(s: Mapping[str, Any]) -> np.ndarray:
    try:
        return np.asarray(s.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
    except (TypeError, ValueError):
        return np.zeros(3)


def _require_cell(s: Mapping[str, Any], what: str) -> np.ndarray:
    cell = _cell(s)
    if cell is None:
        raise ValueError(f"{what} needs a structure with a 3D periodic cell")
    return cell


def next_uid(structure: Mapping[str, Any]) -> int:
    """First uid the allocator would hand out: above every live uid and the recorded ``next_uid``."""
    uids = structure_uids(dict(structure))
    try:
        mark = int(structure.get("next_uid") or 0)
    except (TypeError, ValueError):
        mark = 0
    return max(mark, max(uids, default=-1) + 1)


def _index_of(s: Mapping[str, Any], uids: Sequence[int], where: str) -> list[int]:
    lookup = {u: i for i, u in enumerate(s["uids"])}
    missing = [u for u in uids if u not in lookup]
    if missing:
        raise ValueError(f"{where}: unknown atom uid(s) {', '.join(map(str, missing[:8]))}")
    return [lookup[u] for u in uids]


def _prepare(structure: Mapping[str, Any]) -> dict[str, Any]:
    """Shallow copy of an editable unit structure with explicit ``uids``."""
    if not isinstance(structure, Mapping):
        raise ValueError(f"Edits need a structure dict, got {type(structure).__name__}")
    s = dict(structure)
    n = _n_atoms(s)
    _positions(s)
    ghost = s.get("ghost_start_index")
    if ghost is not None and 0 < int(ghost) < n:
        raise ValueError("Structure edits need the unit structure, not one with ghost overlay atoms")
    if any(sh != (0, 0, 0) for sh in structure_image_shifts(s)):
        raise ValueError(
            "Structure edits need the unit structure; this one holds periodic copies from Boundary/Supercell display"
        )
    uids = structure_uids(s)
    if len(set(uids)) != len(uids):
        raise ValueError("Structure edits need unique atom uids")
    if not isinstance(s.get("uids"), list) or s["uids"] != uids:
        s["uids"] = uids
    return s


def _finish(out: dict[str, Any], *, cell_changed: bool = False, keep_labels: bool = False) -> dict[str, Any]:
    """Drop what the edit invalidated; ``keep_labels`` is for edits that leave energy and forces correct."""
    for key in _DERIVED_KEYS:
        out.pop(key, None)
    if not keep_labels:
        drop_labels(out)
    if cell_changed:
        for key in _CELL_BOUND_KEYS:
            out.pop(key, None)
    return out


def _default_row(path: FieldPath, column: Sequence[Any]) -> Any:
    key = path[-1] if len(path) == 1 else ""
    if key == "site_labels":
        return ""
    if key in ("alphas", "radius_scales"):
        return 1.0
    if key == "fixed_axes":
        return [False, False, False]
    first = next((v for v in column if v is not None), None)
    if isinstance(first, (list, tuple)):
        return [None] * len(first)
    return None


def _gather(s: Mapping[str, Any], src: Sequence[int]) -> dict[str, Any]:
    """New structure whose atom ``j`` copies every per-atom column of atom ``src[j]``."""
    out = dict(s)
    for path, col in _field_map(s).items():
        _set_path(out, path, [col[i] for i in src])
    groups = _remap_named_selections(s.get("named_selections"), _n_atoms(s), src)
    if groups is not None:
        out["named_selections"] = groups
    else:
        out.pop("named_selections", None)
    return out


def _fixed_count(s: Mapping[str, Any]) -> int:
    rows = s.get("fixed_axes")
    if not _is_rows(rows, _n_atoms(s)):
        return 0
    return sum(1 for r in rows if isinstance(r, (list, tuple)) and any(bool(v) for v in r))


def fixed_uids(structure: Mapping[str, Any]) -> list[int]:
    """Uids of atoms with at least one frozen axis."""
    rows = structure.get("fixed_axes")
    uids = structure_uids(dict(structure))
    if not _is_rows(rows, len(uids)):
        return []
    return [u for u, r in zip(uids, rows) if isinstance(r, (list, tuple)) and any(bool(v) for v in r)]


def _has_c_vacuum(rel: np.ndarray, cell: np.ndarray, pbc: Sequence[bool]) -> bool:
    from atmos_studio.core.diagnostics import _compute_axis_vacuum_gaps

    heights = 1.0 / np.linalg.norm(np.linalg.inv(cell), axis=0)
    return bool(_compute_axis_vacuum_gaps(rel, cell, True, heights, pbc=pbc)[2]["is_vacuum"])


def _split_layers(sorted_heights: np.ndarray, tol: float) -> list[np.ndarray]:
    """Index groups of ``sorted_heights`` separated by gaps > ``tol``; over-thick groups are split into planes."""
    groups = np.split(np.arange(len(sorted_heights)), np.flatnonzero(np.diff(sorted_heights) > tol) + 1)
    out: list[np.ndarray] = []
    for group in groups:
        h = sorted_heights[group]
        finer = tol
        parts = [np.arange(len(h))]
        while h[-1] - h[0] > _MAX_LAYER_A and finer > _MIN_LAYER_TOL_A:
            finer *= 0.5
            cut = np.split(np.arange(len(h)), np.flatnonzero(np.diff(h) > finer) + 1)
            sizes = [len(part) for part in cut]
            steps = np.diff([float(np.mean(h[part])) for part in cut])
            # Real planes hold similar numbers of atoms (the topmost may be adsorbates) at similar distances;
            # stray atoms of a disordered or amorphous layer do not
            similar = min(sizes[:-1] or sizes) >= 0.25 * max(sizes) and (len(cut) > 3 or sizes[-1] >= 0.25 * max(sizes))
            if len(cut) > 1 and similar and steps.max() <= 4.0 * steps.min():
                parts = [part[sub] for part in cut for sub in _split_layers(h[part], finer)]
                break
        out.extend(group[part] for part in parts)
    return out


def bottom_layer_uids(structure: Mapping[str, Any], n_layers: int, *, tol: float = 0.5) -> list[int]:
    """Uids of the atoms in the lowest ``n_layers`` atomic layers along the surface normal.

    Heights are measured along the normal of the a-b plane (``z`` without a cell), upward from the vacuum
    when the slab crosses the cell face along c. Atoms whose heights differ by less than ``tol`` Å share a
    layer, unless that chains closely spaced planes into one layer thicker than ``_MAX_LAYER_A``: such a
    layer is split at smaller gaps if these separate planes of similar size and spacing. Feed the result to ``set_fixed_atoms``.
    """
    n_layers = int(n_layers)
    if n_layers < 1:
        raise ValueError(f"n_layers must be >= 1, got {n_layers}")
    pos = _positions(structure)
    if not len(pos):
        return []
    cell = _cell(structure)
    normal = np.array([0.0, 0.0, 1.0])
    if cell is not None:
        normal = np.cross(cell[0], cell[1])
        normal = normal / np.linalg.norm(normal)
        if float(np.dot(normal, cell[2])) < 0.0:
            normal = -normal
    heights = pos @ normal
    if cell is not None and _pbc(structure)[2] and _has_c_vacuum(pos - _origin(structure), cell, _pbc(structure)):
        frac_c = ((pos - _origin(structure)) @ np.linalg.inv(cell))[:, 2]
        heights = heights + slab_contiguous_shifts(frac_c) * float(np.dot(cell[2], normal))
    order = np.argsort(heights, kind="stable")
    bottom = [i for layer in _split_layers(heights[order], tol)[:n_layers] for i in order[layer].tolist()]
    uids = structure_uids(dict(structure))
    return [uids[i] for i in sorted(bottom)]


def compact_formula(symbols: Sequence[str]) -> str:
    """Hill formula with counts of 1 omitted (``CO2Pt36``); ``""`` for no atoms."""
    counts = Counter(str(s) for s in symbols)
    if not counts:
        return ""
    if "C" in counts:
        order = ["C"] + (["H"] if "H" in counts else []) + sorted(k for k in counts if k not in ("C", "H"))
    else:
        order = sorted(counts)
    return "".join(f"{el}{counts[el] if counts[el] != 1 else ''}" for el in order)


def _uid_text(uids: Sequence[int], limit: int = 5) -> str:
    shown = ", ".join(str(u) for u in uids[:limit])
    extra = len(uids) - limit
    return f"uid {shown}" + (f", … (+{extra})" if extra > 0 else "")


def _fmt(v: float) -> str:
    return f"{v:g}"


# ---- Edit handlers ----


class _Outcome(NamedTuple):
    structure: dict[str, Any]
    lineage: dict[str, Any]
    params: dict[str, Any]
    head: str
    delta_mode: str  # "patch" | "delete" | "insert" | "checkpoint"
    touched_before: list[int] | None  # patch rows (None = compare all rows)
    removed: list[int]  # delete rows (indices in the input)
    scan: list[int] | None  # atoms (output indices) for the contact scan; None = all atoms


def _lineage(kind: str, *, mapping=(), deleted=(), added=(), origin=None) -> dict[str, Any]:
    return {
        "kind": kind,
        "mapping": [tuple(m) for m in mapping],
        "deleted_uids": list(deleted),
        "added_uids": list(added),
        "origin_map": dict(origin or {}),
    }


def _edit_delete(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    idx = _index_of(s, p["uids"], "delete_atoms")
    drop = set(idx)
    out = _finish(_gather(s, [i for i in range(_n_atoms(s)) if i not in drop]))
    if "fixed_axes" in out and _fixed_count(out) == 0:
        out.pop("fixed_axes", None)
    out["next_uid"] = next_uid(s)
    removed = sorted(idx)
    uids = [s["uids"][i] for i in removed]
    symbols = Counter(str(s["symbols"][i]) for i in removed)
    what = " ".join(f"{el}{c if c != 1 else ''}" for el, c in sorted(symbols.items()))
    head = f"-{what} ({_uid_text(uids)})"
    return _Outcome(out, _lineage("1:0", mapping=[(u, None) for u in uids], deleted=uids), p, head, "delete", None, removed, [])


def _edit_substitute(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    idx = _index_of(s, p["uids"], "substitute_element")
    el = p["element"]
    out = dict(s)
    old = Counter(str(s["symbols"][i]) for i in idx)
    symbols = list(s["symbols"])
    for i in idx:
        symbols[i] = el
    out["symbols"] = symbols
    # Per-atom data that describes the old element no longer applies
    for path, blank in ((("colors",), None), (("site_labels",), ""), (("scalars", "mass"), None)):
        col = _get_path(s, path)
        if _is_rows(col, len(symbols)):
            new_col = _as_list(col)
            for i in idx:
                new_col[i] = blank
            _set_path(out, path, new_col)
    out = _finish(out)
    uids = [s["uids"][i] for i in idx]
    src = "/".join(sorted(old))
    head = f"{src}→{el} ×{len(idx)} ({_uid_text(uids)})"
    return _Outcome(out, _lineage("1:1", mapping=[(u, u) for u in uids]), p, head, "patch", idx, [], idx)


def _first_free_uid(s: Mapping[str, Any], requested: int | None, where: str) -> int:
    free = next_uid(s)
    if requested is None:
        return free
    if requested < free:
        raise ValueError(f"{where} {requested} would reuse uids (next free uid is {free})")
    return int(requested)


def _append_atoms(
    s: dict[str, Any],
    symbols: Sequence[str],
    positions: Any,
    uids: Sequence[int],
    fixed: Sequence[Sequence[bool]] | None = None,
) -> dict[str, Any]:
    """``s`` with atoms appended; per-atom columns the caller does not set get their default rows."""
    n, k = _n_atoms(s), len(symbols)
    masks = [list(m) for m in fixed] if fixed is not None else [[False, False, False] for _ in range(k)]
    explicit: dict[FieldPath, list[Any]] = {
        ("symbols",): list(symbols),
        ("positions",): _rows3(positions),
        ("uids",): [int(u) for u in uids],
        ("image_shifts",): [[0, 0, 0] for _ in range(k)],
        ("fixed_axes",): masks,
    }
    fields = _field_map(s)
    out = dict(s)
    for path, col in fields.items():
        rows = explicit[path] if path in explicit else [_default_row(path, col) for _ in range(k)]
        _set_path(out, path, col + rows)
    if ("fixed_axes",) not in fields and any(any(m) for m in masks):
        out["fixed_axes"] = [[False, False, False] for _ in range(n)] + masks
    out["next_uid"] = max(next_uid(s), max(int(u) for u in uids) + 1)
    return out


def _edit_add(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    n = _n_atoms(s)
    pos = np.asarray(p["position"], dtype=np.float64)
    if p["fractional"]:
        cell = _require_cell(s, "add_atom with fractional coordinates")
        pos = _origin(s) + pos @ cell
    uid = _first_free_uid(s, p["uid"], "add_atom: uid")
    params = {**p, "uid": uid}
    out = _finish(_append_atoms(s, [p["element"]], [pos], [uid], [p["fixed"]]))
    head = f"+{p['element']} (uid {uid})"
    return _Outcome(out, _lineage("0:1", mapping=[(None, uid)], added=[uid]), params, head, "insert", None, [], [n])


def _edit_translate(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    idx = _index_of(s, p["uids"], "translate_atoms")
    delta = np.asarray(p["delta"], dtype=np.float64)
    if p["fractional"]:
        delta = delta @ _require_cell(s, "translate_atoms with a fractional delta")
    pos = _positions(s)
    moved = pos[idx] + delta
    rows = _as_list(s["positions"])
    for k, i in enumerate(idx):
        rows[i] = [float(moved[k, 0]), float(moved[k, 1]), float(moved[k, 2])]
    out = _finish({**s, "positions": rows})
    uids = [s["uids"][i] for i in idx]
    head = f"moved {len(idx)} atom(s) by {float(np.linalg.norm(delta)):.2f} Å ({_uid_text(uids)})"
    return _Outcome(out, _lineage("1:1", mapping=[(u, u) for u in uids]), p, head, "patch", idx, [], idx)


def _edit_rotate(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    idx = _index_of(s, p["uids"], "rotate_atoms")
    pos = _positions(s)
    new = rotate_points(pos[idx], _cell(s), _pbc(s), p["axis"], p["angle_deg"], p["center"])
    rows = _as_list(s["positions"])
    for k, i in enumerate(idx):
        rows[i] = [float(new[k, 0]), float(new[k, 1]), float(new[k, 2])]
    out = _finish({**s, "positions": rows})
    uids = [s["uids"][i] for i in idx]
    axis = ", ".join(_fmt(v) for v in p["axis"])
    head = f"rotated {len(idx)} atom(s) {p['angle_deg']:.1f}° about [{axis}] ({_uid_text(uids)})"
    return _Outcome(out, _lineage("1:1", mapping=[(u, u) for u in uids]), p, head, "patch", idx, [], idx)


def _edit_set_fixed(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    n = _n_atoms(s)
    current = s.get("fixed_axes")
    rows = _as_list(current) if _is_rows(current, n) else [[False, False, False] for _ in range(n)]
    if p["mode"] == "clear" and not p["uids"]:
        idx = list(range(n))
    else:
        idx = _index_of(s, p["uids"], "set_fixed_atoms")
    value = list(p["fixed"]) if p["mode"] == "set" else [False, False, False]
    for i in idx:
        rows[i] = list(value)
    out = dict(s)
    if any(any(bool(v) for v in r) for r in rows):
        out["fixed_axes"] = rows
    else:
        out.pop("fixed_axes", None)
    out = _finish(out, keep_labels=True)
    uids = [s["uids"][i] for i in idx]
    if p["mode"] == "set":
        axes = "all axes" if all(value) else "axes " + "".join(a for a, f in zip("abc", value) if f) if any(value) else "no axes"
        head = f"fixed {len(idx)} atom(s) on {axes}"
    else:
        head = f"unfixed {len(idx)} atom(s)"
    touched = idx if p["mode"] == "set" or p["uids"] else None
    return _Outcome(out, _lineage("1:1", mapping=[(u, u) for u in uids]), p, head, "patch", touched, [], [])


def _edit_add_vacuum(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    cell = _require_cell(s, "add_vacuum")
    origin = _origin(s)
    rel, new_cell = add_vacuum_positions(_positions(s) - origin, cell, _pbc(s), p["axis"], p["vacuum"], p["center"])
    out = _finish({**s, "positions": _rows3(rel + origin), "cell": _rows3(new_cell)}, cell_changed=True)
    head = f"+{p['vacuum']:.1f} Å vacuum along {'abc'[p['axis']]}"
    return _Outcome(out, _lineage("1:1", mapping=[(u, u) for u in s["uids"]]), p, head, "patch", None, [], None)


def _edit_supercell(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    cell = _require_cell(s, "make_supercell")
    matrix = np.asarray(p["matrix"], dtype=np.int64)
    shifts = supercell_translations(matrix)
    n = _n_atoms(s)
    pos = _positions(s)
    first = p["first_uid"]
    if first is None:
        first = next_uid(s)
    elif first < next_uid(s):
        raise ValueError(f"make_supercell: first_uid {first} would reuse uids (next free uid is {next_uid(s)})")
    new_uids = list(range(int(first), int(first) + n * (len(shifts) - 1)))
    params = {
        **p,
        "first_uid": int(first),
        "parent_uids_hash": p.get("parent_uids_hash") or _uids_hash(s["uids"]),
        "allocated_uids": max(int(p.get("allocated_uids") or 0), len(new_uids)),
    }
    out = _gather(s, list(range(n)) * len(shifts))
    blocks = [pos] + [pos + t @ cell for t in shifts[1:]]
    out["positions"] = _as_list(s["positions"]) + (_rows3(np.vstack(blocks[1:])) if len(blocks) > 1 and n else [])
    out["uids"] = list(s["uids"]) + new_uids
    out["cell"] = _rows3(matrix.astype(np.float64) @ cell)
    out["next_uid"] = max(next_uid(s), int(first) + len(new_uids))
    extensive = repeats_periodic_axes_only(matrix, _pbc(s))
    if extensive:
        scale_total_energy(out, len(shifts))
    out = _finish(out, cell_changed=True, keep_labels=extensive)
    origin_map: dict[int, tuple[int, tuple[int, int, int]]] = {}
    mapping: list[tuple[int | None, int | None]] = [(u, u) for u in s["uids"]]
    k = 0
    for t in shifts[1:]:
        shift = (int(t[0]), int(t[1]), int(t[2]))
        for parent in s["uids"]:
            origin_map[new_uids[k]] = (parent, shift)
            mapping.append((parent, new_uids[k]))
            k += 1
    diag = np.diag(matrix)
    label = "×".join(str(int(v)) for v in diag) if np.count_nonzero(matrix - np.diag(diag)) == 0 else f"det {len(shifts)}"
    head = f"supercell {label} ({n}→{n * len(shifts)} atoms)"
    lineage = _lineage("1:k", mapping=mapping, added=new_uids, origin=origin_map)
    return _Outcome(out, lineage, params, head, "checkpoint", None, [], None)


def _edit_cleave(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    from ase import Atoms
    from ase.build import surface

    cell = _require_cell(s, "cleave_surface")
    n = _n_atoms(s)
    if p["first_uid"] is None:
        # New edits only: a replayed edit keeps the indices and orientation it was recorded with
        divisor = math.gcd(*(abs(v) for v in p["hkl"]))
        p = {**{k: v for k, v in p.items() if k != "basis"}, "hkl": [v // divisor for v in p["hkl"]]}
        basis, changed = surface_basis(cell, p["hkl"], tol=p["tol"])
        if changed:
            p["basis"] = basis.tolist()
    bulk = Atoms(symbols=list(s["symbols"]), positions=_positions(s) - _origin(s), cell=cell, pbc=True)
    bulk.arrays["atmos_parent"] = np.arange(n, dtype=np.int64)
    vacuum = p["vacuum"] if p["vacuum"] > 0.0 else None
    if p.get("basis"):
        slab = cut_surface(bulk, p["basis"], p["layers"], vacuum=vacuum, tol=p["tol"], periodic=p["periodic"])
    else:
        slab = surface(bulk, tuple(p["hkl"]), p["layers"], vacuum=vacuum, tol=p["tol"], periodic=p["periodic"])
    src = [int(i) for i in slab.arrays["atmos_parent"]]
    first = p["first_uid"]
    if first is None:
        first = next_uid(s)
    elif first < next_uid(s):
        raise ValueError(f"cleave_surface: first_uid {first} would reuse uids (next free uid is {next_uid(s)})")
    params = {
        **p,
        "first_uid": int(first),
        "parent_uids_hash": p.get("parent_uids_hash") or _uids_hash(s["uids"]),
        "allocated_uids": max(int(p.get("allocated_uids") or 0), len(src)),
    }
    out = _gather(s, src)
    # The slab lives in a new Cartesian frame: frame-bound vectors and per-axis constraints do not carry over
    out.pop("fixed_axes", None)
    _drop_frame_bound_vectors(out)
    new_uids = list(range(int(first), int(first) + len(src)))
    out.update(
        positions=_rows3(slab.positions),
        cell=_rows3(slab.cell.array),
        pbc=[bool(v) for v in slab.pbc],
        has_cell=bool(slab.cell.rank == 3),
        origin=[0.0, 0.0, 0.0],
        uids=new_uids,
        next_uid=max(next_uid(s), int(first) + len(src)),
    )
    if "image_shifts" in out:
        out["image_shifts"] = [[0, 0, 0] for _ in src]
    out = _finish(out, cell_changed=True)
    parents = s["uids"]
    origin_map = {u: (parents[i], (0, 0, j // max(n, 1))) for j, (u, i) in enumerate(zip(new_uids, src))}
    mapping = [(parents[i], u) for u, i in zip(new_uids, src)]
    hkl = "".join(str(v) if v >= 0 else f"-{-v}" for v in p["hkl"])
    head = f"({hkl}) slab, {p['layers']} layers, {p['vacuum']:.1f} Å vacuum on each side ({n}→{len(src)} atoms)"
    lineage = _lineage("1:k", mapping=mapping, deleted=list(parents), added=new_uids, origin=origin_map)
    return _Outcome(out, lineage, params, head, "checkpoint", None, [], None)


def _edit_standardize_structure(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    from atmos_studio.core.crystallography import standardize_structure

    _require_cell(s, "standardize_structure")
    std = standardize_structure(
        s,
        to_primitive=bool(p["to_primitive"]),
        symprec=float(p["symprec"]),
        angle_tolerance=float(p["angle_tolerance"]),
        no_idealize=bool(p["no_idealize"]),
    )
    n_out = len(std.get("symbols") or [])
    first = p["first_uid"]
    if first is None:
        first = next_uid(s)
    elif first < next_uid(s):
        raise ValueError(f"standardize_structure: first_uid {first} would reuse uids (next free uid is {next_uid(s)})")
    new_uids = list(range(int(first), int(first) + n_out))
    params = {
        **p,
        "first_uid": int(first),
        "parent_uids_hash": p.get("parent_uids_hash") or _uids_hash(s["uids"]),
        "allocated_uids": max(int(p.get("allocated_uids") or 0), n_out),
    }
    # Build a clean standardized unit structure: drop stale per-atom scalars/vectors/labels/origin
    out = dict(std)
    for meta_k in ("source", "name", "metadata"):
        if meta_k in s and s[meta_k] is not None and not out.get(meta_k):
            out[meta_k] = _json_copy(s[meta_k])
    out["uids"] = new_uids
    out["next_uid"] = max(next_uid(s), int(first) + n_out)
    out["origin"] = [0.0, 0.0, 0.0]
    out = _finish(out, cell_changed=True)
    parents = list(s["uids"])
    kind_label = "primitive" if p["to_primitive"] else "conventional"
    head = f"standardized to {kind_label} cell ({len(parents)}→{n_out} atoms)"
    lineage = _lineage("1:k", mapping=[], deleted=parents, added=new_uids)
    return _Outcome(out, lineage, params, head, "checkpoint", None, [], None)


def _edit_transform_cell(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    mode = p["mode"]
    if mode == "standardize":
        return _edit_standardize_structure(s, p)
    cell = _cell(s)
    if mode != "set_cell" or p["scale_atoms"]:
        cell = _require_cell(s, f"transform_cell ({mode})")
    origin = _origin(s)
    rel = _positions(s) - origin
    new_cell = cell
    added_cell = False
    drop_cartesian_vectors = False
    clear_partial_fixed = False
    if mode == "center":
        assert cell is not None
        rel = center_positions(rel, cell)
        head = "centred atoms in the cell"
    elif mode == "wrap":
        assert cell is not None
        rel = wrap_positions(rel, cell, _pbc(s), WRAP_EPS)
        head = "wrapped atoms into the cell"
    elif mode == "niggli":
        from ase import Atoms
        from ase.build import niggli_reduce

        assert cell is not None
        if not all(_pbc(s)):
            raise ValueError("transform_cell (niggli) needs periodic boundaries along a, b and c")
        atoms = Atoms(symbols=list(s["symbols"]), positions=rel, cell=cell, pbc=True)
        niggli_reduce(atoms)
        rel, new_cell = atoms.positions, atoms.cell.array.copy()
        drop_cartesian_vectors = True
        clear_partial_fixed = True
        head = "Niggli-reduced cell"
    else:
        if mode == "scale":
            assert cell is not None
            new_cell = cell * np.asarray(p["scale"], dtype=np.float64)[:, None]
            head = "scaled cell by " + "×".join(_fmt(v) for v in p["scale"])
        else:
            new_cell = np.asarray(p["cell"], dtype=np.float64)
            added_cell = cell is None
            head = "set cell"
        if p["scale_atoms"]:
            assert cell is not None
            rel = rescale_positions(rel, cell, new_cell)
        head += "" if p["scale_atoms"] else " (atoms kept in place)"
    out = {**s, "positions": _rows3(rel + origin)}
    if drop_cartesian_vectors:
        _drop_frame_bound_vectors(out)
    if clear_partial_fixed and "fixed_axes" in out and _is_rows(out["fixed_axes"], _n_atoms(s)):
        kept_fixed = [
            [True, True, True] if (isinstance(r, (list, tuple)) and all(bool(v) for v in r)) else [False, False, False]
            for r in out["fixed_axes"]
        ]
        if any(any(r) for r in kept_fixed):
            out["fixed_axes"] = kept_fixed
        else:
            out.pop("fixed_axes", None)
    cell_changed = added_cell or (cell is not None and new_cell is not None and not np.array_equal(new_cell, cell))
    if cell_changed and new_cell is not None:
        out["cell"] = _rows3(new_cell)
        if added_cell:
            out["has_cell"] = True
            out["pbc"] = [True, True, True]
    # Centring, wrapping and Niggli reduction describe the same structure, so its energy still holds
    out = _finish(out, cell_changed=cell_changed, keep_labels=not cell_changed or mode == "niggli")
    return _Outcome(out, _lineage("1:1", mapping=[(u, u) for u in s["uids"]]), p, head, "patch", None, [], None)


def _edit_add_fragment(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    k = len(p["symbols"])
    first = _first_free_uid(s, p["first_uid"], "add_fragment: first_uid")
    params = {**p, "first_uid": first}
    uids = list(range(first, first + k))
    base, replaced = s, p["replace_uid"]
    if replaced is not None:
        (row,) = _index_of(s, [replaced], "add_fragment.replace_uid")
        base = _gather(s, [i for i in range(_n_atoms(s)) if i != row])
        if "fixed_axes" in base and _fixed_count(base) == 0:
            base.pop("fixed_axes", None)
    out = _finish(_append_atoms(base, p["symbols"], np.asarray(p["positions"], dtype=np.float64), uids))
    n_out = _n_atoms(out)
    head = f"+{p['label'] or p['fragment_key'] or compact_formula(p['symbols'])} ({_uid_text(uids)})"
    if replaced is not None:
        head += f" replacing uid {replaced}"
    if p["formal_charge"]:
        head += f", charge {p['formal_charge']:+d}"
    mapping: list[tuple[int | None, int | None]] = [(None, u) for u in uids]
    if replaced is None:
        lineage = _lineage("0:k", mapping=mapping, added=uids)
        return _Outcome(out, lineage, params, head, "insert", None, [], list(range(n_out - k, n_out)))
    lineage = _lineage("0:k", mapping=[(replaced, None), *mapping], deleted=[replaced], added=uids)
    return _Outcome(out, lineage, params, head, "checkpoint", None, [], list(range(n_out - k, n_out)))


def _edit_cap_hydrogens(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    _index_of(s, p["parent_uids"], "cap_hydrogens.parent_uids")
    k = len(p["positions"])
    first = _first_free_uid(s, p["first_uid"], "cap_hydrogens: first_uid")
    params = {**p, "first_uid": first}
    uids = list(range(first, first + k))
    n = _n_atoms(s)
    out = _finish(_append_atoms(s, ["H"] * k, np.asarray(p["positions"], dtype=np.float64), uids))
    parents = list(dict.fromkeys(p["parent_uids"]))
    head = f"+{k}H on {len(parents)} atom(s) ({_uid_text(parents)})"
    lineage = _lineage("0:k", mapping=[(None, u) for u in uids], added=uids)
    return _Outcome(out, lineage, params, head, "insert", None, [], list(range(n, n + k)))


def _edit_set_positions(s: dict[str, Any], p: dict[str, Any]) -> _Outcome:
    idx = _index_of(s, p["uids"], "set_positions")
    rows = _as_list(s["positions"])
    for i, xyz in zip(idx, p["positions"]):
        rows[i] = [float(v) for v in xyz]
    out = _finish({**s, "positions": rows})
    head = f"{p['source'].replace('_', ' ')}: moved {len(idx)} atom(s) ({_uid_text(p['uids'])})"
    return _Outcome(out, _lineage("1:1", mapping=[(u, u) for u in p["uids"]]), p, head, "patch", idx, [], idx)


_HANDLERS: dict[str, Callable[[dict[str, Any], dict[str, Any]], _Outcome]] = {
    "delete_atoms": _edit_delete,
    "substitute_element": _edit_substitute,
    "add_atom": _edit_add,
    "translate_atoms": _edit_translate,
    "rotate_atoms": _edit_rotate,
    "set_fixed_atoms": _edit_set_fixed,
    "add_vacuum": _edit_add_vacuum,
    "make_supercell": _edit_supercell,
    "cleave_surface": _edit_cleave,
    "transform_cell": _edit_transform_cell,
    "add_fragment": _edit_add_fragment,
    "cap_hydrogens": _edit_cap_hydrogens,
    "set_positions": _edit_set_positions,
}


# ---- Diagnostics ----


def _contacts(s: Mapping[str, Any], subset: Sequence[int] | None) -> tuple[list[tuple[int, int, float]], float | None, float]:
    """Clashing pairs ``(i, j, d)`` (display indices) and the shortest distance involving ``subset``.

    Periodic distances use exact minimum-image distances (handling arbitrarily skewed triclinic cells
    and periodic self-image clashes). Returns the search radius used for the shortest distance
    (``inf`` on the direct path, which finds it exactly).
    """
    from ase import Atoms
    from ase.data import atomic_numbers, covalent_radii
    from ase.geometry import find_mic
    from ase.neighborlist import neighbor_list

    pos = _positions(s)
    n = len(pos)
    cell = _cell(s)
    pbc = _pbc(s)
    has_pbc = cell is not None and any(pbc)
    if n == 0 or (n < 2 and not has_pbc) or (subset is not None and not len(subset)):
        return [], None, math.inf
    numbers = np.array([atomic_numbers.get(str(sym), 0) for sym in s["symbols"]], dtype=np.int64)
    radii = covalent_radii[numbers]
    pairs: dict[tuple[int, int], float] = {}
    if subset is not None and len(subset) * n <= _DIRECT_SCAN_LIMIT:
        sub = np.asarray(subset, dtype=np.int64)
        d = pos[None, :, :] - pos[sub][:, None, :]
        if has_pbc:
            assert cell is not None
            _, flat_dist = find_mic(d.reshape(-1, 3), cell, pbc=pbc)
            dist = flat_dist.reshape(len(sub), n)
        else:
            dist = np.linalg.norm(d, axis=-1)
        dist[np.arange(len(sub)), sub] = np.inf
        min_d = float(dist.min()) if dist.size and np.isfinite(dist.min()) else None
        rows, cols = np.nonzero(dist < CLASH_FACTOR * (radii[sub][:, None] + radii[None, :]))
        for r, c in zip(rows.tolist(), cols.tolist()):
            i, j = sorted((int(sub[r]), int(c)))
            pairs[(i, j)] = min(pairs.get((i, j), math.inf), float(dist[r, c]))
        if has_pbc:
            assert cell is not None
            self_cut = max(MIN_DISTANCE_SEARCH, 2.0 * CLASH_FACTOR * float(radii[sub].max()))
            dd_self = neighbor_list("d", Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=cell, pbc=pbc), self_cut)
            if len(dd_self):
                d_self = float(dd_self.min())
                if min_d is None or d_self < min_d:
                    min_d = d_self
                for idx_i in sub.tolist():
                    if d_self < 2.0 * CLASH_FACTOR * float(radii[idx_i]):
                        pairs[(idx_i, idx_i)] = min(pairs.get((idx_i, idx_i), math.inf), d_self)
        search = math.inf
    else:
        search = max(MIN_DISTANCE_SEARCH, 2.0 * CLASH_FACTOR * float(radii.max()))
        atoms = Atoms(numbers=numbers, positions=pos, cell=cell if cell is not None else np.zeros((3, 3)), pbc=pbc)
        ii, jj, dd = neighbor_list("ijd", atoms, search)
        keep = ii <= jj
        if subset is not None:
            member = np.zeros(n, dtype=bool)
            member[np.asarray(subset, dtype=np.int64)] = True
            keep &= member[ii] | member[jj]
        ii, jj, dd = ii[keep], jj[keep], dd[keep]
        min_d = float(dd.min()) if len(dd) else None
        clash = dd < CLASH_FACTOR * (radii[ii] + radii[jj])
        for i, j, dist_ij in zip(ii[clash].tolist(), jj[clash].tolist(), dd[clash].tolist()):
            pairs[(i, j)] = min(pairs.get((i, j), math.inf), float(dist_ij))
    return [(i, j, d) for (i, j), d in sorted(pairs.items())], min_d, search


def diagnose_edit(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    *,
    scan: Sequence[int] | None = None,
    head: str = "",
) -> EditDiagnostics:
    """Clash check of ``after`` around the ``scan`` atoms (``None`` = every atom) and a one-line summary."""
    pairs, min_d, search = _contacts(after, scan)
    uids = structure_uids(dict(after))
    clash = [(uids[i], uids[j], round(d, 4)) for i, j, d in pairs]
    diag = EditDiagnostics(
        clash_pairs=clash,
        min_distance=None if min_d is None else round(min_d, 4),
        formula_before=compact_formula(before.get("symbols", []) or []),
        formula_after=compact_formula(after.get("symbols", []) or []),
        fixed_before=_fixed_count(before),
        fixed_after=_fixed_count(after),
    )
    parts = [head] if head else []
    if min_d is not None:
        parts.append(f"min dist {min_d:.2f} Å")
    elif (scan is None or len(scan)) and math.isfinite(search) and _n_atoms(after) > 1:
        parts.append(f"min dist > {search:.2f} Å")
    parts.append(f"CLASH {len(clash)}")
    parts.append(f"fixed {diag.fixed_before}→{diag.fixed_after}")
    if has_labels(before) and not has_labels(after):
        parts.append("energy/forces cleared")
    if diag.formula_before == diag.formula_after:
        parts.append(diag.formula_after or "(empty)")
    else:
        parts.append(f"{diag.formula_before or '(empty)'} → {diag.formula_after or '(empty)'}")
    diag.summary = " · ".join(parts)
    return diag


# ---- Applying edits ----


def apply_edit_op(
    structure: Mapping[str, Any],
    op: EditOp | Mapping[str, Any],
    *,
    diagnose: bool = True,
    undoable: bool = False,
) -> EditResult:
    """Apply one edit to a unit structure and return the new structure; the input is not modified.

    ``diagnose=False`` skips the clash scan (journal replay); ``undoable=True`` also builds the
    :class:`EditCommand` that reverts the edit.
    """
    edit = op if isinstance(op, EditOp) else EditOp.from_dict(op)
    before = _prepare(structure)
    outcome = _HANDLERS[edit.kind](before, dict(edit.params))
    recorded = EditOp(id=edit.id, kind=edit.kind, params=outcome.params, enabled=edit.enabled, layer=edit.layer)
    diagnostics = diagnose_edit(before, outcome.structure, scan=outcome.scan, head=outcome.head) if diagnose else None
    command = None
    if undoable:
        if outcome.delta_mode == "checkpoint":
            command = EditCommand(recorded, before=before, after=outcome.structure)
        else:
            delta = compute_delta(
                before, outcome.structure, outcome.delta_mode, touched=outcome.touched_before, removed=outcome.removed
            )
            command = EditCommand(recorded, delta=delta)
    return EditResult(
        structure=outcome.structure,
        lineage=outcome.lineage,
        diagnostics=diagnostics,
        op=recorded,
        command=command,
    )


def _reserved_uid_high_water(op: EditOp, current: Mapping[str, Any] | None = None) -> int | None:
    """Return the exclusive upper bound of uids reserved by ``op`` (if already allocated)."""
    p = op.params
    if op.kind == "add_atom" and p.get("uid") is not None:
        return int(p["uid"]) + 1
    if op.kind == "add_fragment" and p.get("first_uid") is not None:
        return int(p["first_uid"]) + len(p.get("symbols") or [])
    if op.kind == "cap_hydrogens" and p.get("first_uid") is not None:
        return int(p["first_uid"]) + len(p.get("positions") or [])
    is_std = op.kind == "transform_cell" and p.get("mode") == "standardize"
    if (op.kind in ("make_supercell", "cleave_surface") or is_std) and p.get("first_uid") is not None:
        if p.get("allocated_uids") is not None:
            return int(p["first_uid"]) + max(1, int(p["allocated_uids"]))
        n_cur = max(1, len((current or {}).get("symbols") or []))
        if op.kind == "make_supercell":
            det = 1
            if "matrix" in p and p["matrix"] is not None:
                try:
                    det = max(1, abs(int(round(float(np.linalg.det(np.asarray(p["matrix"], dtype=float)))))))
                except (TypeError, ValueError):
                    det = 1
            return int(p["first_uid"]) + max(1, (det - 1) * n_cur)
        if is_std:
            return int(p["first_uid"]) + n_cur
        layers = max(1, int(p.get("layers", 1) or 1))
        return int(p["first_uid"]) + max(1, n_cur * layers)
    return None


def _referenced_uids(op: EditOp) -> list[int]:
    """Return all existing atom uids referenced by ``op``."""
    p = op.params
    if op.kind in ("delete_atoms", "substitute_element", "translate_atoms", "rotate_atoms", "set_fixed_atoms", "set_positions"):
        return [int(u) for u in (p.get("uids") or [])]
    if op.kind == "add_fragment" and p.get("replace_uid") is not None:
        return [int(p["replace_uid"])]
    if op.kind == "cap_hydrogens":
        return [int(u) for u in (p.get("parent_uids") or [])]
    return []


def replay_edit_journal_with_diagnostics(
    structure: Mapping[str, Any],
    ops: Sequence[EditOp | Mapping[str, Any]],
    *,
    strict: bool = False,
    disabled_layers: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> tuple[dict[str, Any], list[EditOp], dict[str, str]]:
    """Replay ``ops`` in order, skipping disabled layers/ops and capturing per-op diagnostics.

    Reserves uid ranges of disabled layers so new edits never collide on re-enable, and flags
    downstream ops targeting shifted supercell/cleave copy uids as ``stale lineage`` errors.
    """
    current: dict[str, Any] = _prepare(structure)
    recorded: list[EditOp] = []
    diagnostics: dict[str, str] = {}
    off_layers = set(disabled_layers or ())
    upstream_count_changed = False
    drifted_uids: set[int] = set()

    def _reserve_uid(cur: dict[str, Any], target_op: EditOp) -> dict[str, Any]:
        hw = _reserved_uid_high_water(target_op, cur)
        if hw is not None and hw > int(cur.get("next_uid", 0)):
            nxt = dict(cur)
            nxt["next_uid"] = hw
            return nxt
        return cur

    for op in edit_ops_from_dicts(list(ops)):
        if not op.enabled or op.layer in off_layers:
            recorded.append(op)
            diagnostics[op.id] = "disabled" if not op.enabled else "layer off"
            if op.lineage != "1:1":
                upstream_count_changed = True
            current = _reserve_uid(current, op)
            continue

        ref_uids = _referenced_uids(op)
        if drifted_uids and any(u in drifted_uids for u in ref_uids):
            msg = "stale lineage (upstream layer changed supercell/cleave atom numbering)"
            if strict:
                raise ValueError(f"edit {op.id} ({op.kind}): {msg}")
            recorded.append(op)
            diagnostics[op.id] = f"error: {msg}"
            if op.lineage != "1:1":
                upstream_count_changed = True
            current = _reserve_uid(current, op)
            continue

        is_std_op = op.kind == "transform_cell" and op.params.get("mode") == "standardize"
        pre_parent_hash = (
            _uids_hash(current["uids"])
            if (op.kind in ("make_supercell", "cleave_surface") or is_std_op)
            else None
        )
        try:
            res = apply_edit_op(current, op, diagnose=False)
        except ValueError as exc:
            if strict:
                raise ValueError(f"edit {op.id} ({op.kind}): {exc}") from exc
            recorded.append(op)
            diagnostics[op.id] = f"error: {exc}"
            if op.lineage != "1:1" or is_std_op:
                upstream_count_changed = True
            current = _reserve_uid(current, op)
            continue

        if (op.kind in ("make_supercell", "cleave_surface") or is_std_op) and op.params.get("first_uid") is not None:
            expected_hash = op.params.get("parent_uids_hash")
            parent_drifted = (
                (expected_hash != pre_parent_hash)
                if expected_hash is not None
                else upstream_count_changed
            )
            if parent_drifted:
                first_u = int(op.params["first_uid"])
                alloc_end = first_u + int(op.params.get("allocated_uids") or 0)
                end_u = max(alloc_end, int(res.structure.get("next_uid", first_u)))
                drifted_uids.update(range(first_u, max(first_u, end_u)))
        current = res.structure
        recorded.append(res.op)
        diagnostics[op.id] = "ok"
    return current, recorded, diagnostics


def replay_edit_journal(
    structure: Mapping[str, Any],
    ops: Sequence[EditOp | Mapping[str, Any]],
) -> tuple[dict[str, Any], list[EditOp]]:
    """Apply enabled ``ops`` in order without diagnostics; returns the edited structure and recorded ops."""
    current, recorded, _diags = replay_edit_journal_with_diagnostics(structure, ops, strict=True)
    return current, recorded


# ---- Compact undo ----


@dataclass
class StructureDelta:
    """Reversible difference between two structures related by one 1:1, 1:0, 0:1 or 0:k edit.

    ``mode="patch"`` stores only changed rows (``rows[path] = (indices, before, after)``);
    ``mode="delete"`` stores the removed rows (``rows[path]`` aligned with ``indices``);
    ``mode="insert"`` stores the appended rows. ``whole`` holds columns that appear or disappear,
    ``globals`` the non-per-atom keys that changed (``_MISSING`` marks an absent key).
    """

    mode: str
    n_before: int
    n_after: int
    indices: list[int] = field(default_factory=list)
    rows: dict[FieldPath, Any] = field(default_factory=dict)
    whole: dict[FieldPath, tuple[Any, Any]] = field(default_factory=dict)
    globals: dict[str, tuple[Any, Any]] = field(default_factory=dict)

    @property
    def stored_rows(self) -> int:
        """Number of per-atom row values held by this delta (memory proxy)."""
        total = 0
        for value in self.rows.values():
            if self.mode == "patch":
                total += 2 * len(value[0])
            else:
                total += len(value)
        for b, a in self.whole.values():
            total += sum(len(v) for v in (b, a) if isinstance(v, (list, tuple)))
        return total


def _global_map(s: Mapping[str, Any], exclude: set[str]) -> dict[str, Any]:
    out = {k: v for k, v in s.items() if k not in exclude and k not in _CONTAINERS}
    for container in _CONTAINERS:
        if container in s:
            out[container] = True  # presence only; columns are tracked per atom
    return out


def compute_delta(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    mode: str,
    *,
    touched: Sequence[int] | None = None,
    removed: Sequence[int] = (),
) -> StructureDelta:
    """Delta from ``before`` to ``after``; ``touched`` limits the patch comparison to those rows."""
    if mode not in ("patch", "delete", "insert"):
        raise ValueError(f"Unknown delta mode {mode!r}")
    fb, fa = _field_map(before), _field_map(after)
    nb, na = _n_atoms(before), _n_atoms(after)
    delta = StructureDelta(mode=mode, n_before=nb, n_after=na)
    if mode == "delete":
        delta.indices = sorted(int(i) for i in removed)
    for path in sorted(set(fb) | set(fa)):
        lb, la = fb.get(path), fa.get(path)
        if lb is None or la is None:
            delta.whole[path] = (_get_path(before, path), _get_path(after, path))
            continue
        if mode == "patch":
            check = range(nb) if touched is None else sorted(set(int(i) for i in touched))
            idx = [i for i in check if not _same(lb[i], la[i])]
            if idx:
                delta.rows[path] = (idx, [lb[i] for i in idx], [la[i] for i in idx])
        elif mode == "delete":
            delta.rows[path] = [lb[i] for i in delta.indices]
        else:
            delta.rows[path] = la[nb:]
    top_paths = {p[0] for p in (*fb, *fa) if len(p) == 1}
    gb, ga = _global_map(before, top_paths), _global_map(after, top_paths)
    for key in sorted(set(gb) | set(ga)):
        b, a = gb.get(key, _MISSING), ga.get(key, _MISSING)
        if b is _MISSING or a is _MISSING or not _same(b, a):
            delta.globals[key] = (b, a)
    return delta


def apply_delta(structure: Mapping[str, Any], delta: StructureDelta, *, forward: bool) -> dict[str, Any]:
    """Replay ``delta`` on ``structure`` (``forward=False`` reverts it); returns a new dict."""
    out = dict(structure)
    for path, (b, a) in delta.whole.items():
        _set_path(out, path, a if forward else b)
    for path, payload in delta.rows.items():
        col = _get_path(out, path)
        col = [] if col is _MISSING else _as_list(col)
        if delta.mode == "patch":
            idx, b_vals, a_vals = payload
            for i, v in zip(idx, a_vals if forward else b_vals):
                col[i] = v
        elif delta.mode == "delete":
            if forward:
                drop = set(delta.indices)
                col = [v for i, v in enumerate(col) if i not in drop]
            else:
                restored = dict(zip(delta.indices, payload))
                survivors = iter(col)
                col = [restored[i] if i in restored else next(survivors) for i in range(delta.n_before)]
        else:
            col = col + list(payload) if forward else col[: delta.n_before]
        _set_path(out, path, col)
    for key, (b, a) in delta.globals.items():
        value = a if forward else b
        if value is _MISSING:
            out.pop(key, None)
        elif key in _CONTAINERS:
            out.setdefault(key, {})
        else:
            out[key] = value
    return out


@dataclass
class EditCommand:
    """Undo record of one edit: a compact :class:`StructureDelta` or a ``before``/``after`` checkpoint (1:k)."""

    op: EditOp
    delta: StructureDelta | None = None
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None

    @property
    def is_checkpoint(self) -> bool:
        return self.delta is None

    @property
    def stored_rows(self) -> int:
        if self.delta is not None:
            return self.delta.stored_rows
        return _n_atoms(self.before or {}) + _n_atoms(self.after or {})

    def undo(self, current: Mapping[str, Any]) -> dict[str, Any]:
        if self.delta is None:
            assert self.before is not None
            return self.before
        return apply_delta(current, self.delta, forward=False)

    def redo(self, current: Mapping[str, Any]) -> dict[str, Any]:
        if self.delta is None:
            assert self.after is not None
            return self.after
        return apply_delta(current, self.delta, forward=True)


class CommandUndoStack:
    """Bounded undo/redo stack of :class:`EditCommand` records."""

    def __init__(self, max_depth: int = UNDO_DEPTH) -> None:
        self.max_depth = max(1, int(max_depth))
        self._done: list[EditCommand] = []
        self._undone: list[EditCommand] = []

    def __len__(self) -> int:
        return len(self._done)

    @property
    def can_undo(self) -> bool:
        return bool(self._done)

    @property
    def can_redo(self) -> bool:
        return bool(self._undone)

    def clear(self) -> None:
        self._done.clear()
        self._undone.clear()

    def push(self, command: EditCommand) -> None:
        """Record a new edit; this discards the redo branch and the oldest record beyond ``max_depth``."""
        self._done.append(command)
        self._undone.clear()
        del self._done[: max(0, len(self._done) - self.max_depth)]

    def undo(self, current: Mapping[str, Any]) -> tuple[dict[str, Any], EditCommand] | None:
        if not self._done:
            return None
        command = self._done.pop()
        self._undone.append(command)
        return command.undo(current), command

    def redo(self, current: Mapping[str, Any]) -> tuple[dict[str, Any], EditCommand] | None:
        if not self._undone:
            return None
        command = self._undone.pop()
        self._done.append(command)
        return command.redo(current), command


# ---- ASE script export ----

_SCRIPT_KERNELS: dict[str, tuple[Callable[..., Any], ...]] = {
    "rotate_atoms": (rotation_matrix, contiguous_points, rotate_points),
    "add_vacuum": (slab_contiguous_shifts, vacuum_cell, add_vacuum_positions),
    "cleave_surface": (cut_surface,),
    "make_supercell": (supercell_translations,),
    "transform_cell": (center_positions, wrap_positions, rescale_positions),
}

_SCRIPT_HELPERS = '''
def load(path):
    """Read the source frame; atom uids and constraints travel as arrays through every edit."""
    atoms = read(path)
    fixed = fixed_axes_from_atoms(atoms)
    atoms.set_constraint()
    cell = complete_open_axes(atoms.cell.array, atoms.pbc, atoms.positions)
    if cell is not None:
        atoms.pbc = [bool(p) and bool(np.any(v)) for p, v in zip(atoms.pbc, atoms.cell.array)]
        atoms.set_cell(cell)
    # Energies and forces of the source are left out: in general they do not describe the edited structure
    for labels in (atoms.info, atoms.arrays):
        for key in [k for k in labels if label_kind(k)]:
            del labels[key]
    atoms.arrays["atmos_uid"] = np.array(ase_atom_uids(atoms), dtype=np.int64)
    atoms.arrays["atmos_fixed"] = np.array(fixed if fixed is not None else np.zeros((len(atoms), 3)), dtype=bool)
    return atoms


def index_of(atoms, uids):
    lookup = {int(u): i for i, u in enumerate(atoms.arrays["atmos_uid"])}
    return [lookup[int(u)] for u in uids]


def has_cell(atoms):
    return atoms.cell.rank == 3


def save(atoms, path):
    atoms = atoms.copy()
    fixed = atoms.arrays.pop("atmos_fixed")
    atoms.arrays.pop("atmos_uid")
    if fixed.any():
        atoms.set_constraint(fixed_axes_constraints(fixed, cell=atoms.cell if has_cell(atoms) else None))
    write(path, atoms)
'''


def _py(value: Any) -> str:
    """Python literal for JSON-like params (floats keep full precision via ``repr``)."""
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_py(v) for v in value) + "]"
    return repr(value)


def _script_lines(op: EditOp) -> list[str]:
    p = op.params
    safe_id = op.id.replace("\r", " ").replace("\n", " ")
    lines = [f"# {safe_id}: {op.kind}"]
    if op.kind == "delete_atoms":
        lines.append(f"del atoms[index_of(atoms, {_py(p['uids'])})]")
    elif op.kind == "substitute_element":
        lines.append(f"atoms.symbols[index_of(atoms, {_py(p['uids'])})] = {p['element']!r}")
    elif op.kind == "add_atom":
        uid = "next_uid" if p["uid"] is None else str(p["uid"])
        pos = _py(p["position"])
        lines.append(f"position = np.array({pos}) @ atoms.cell.array" if p["fractional"] else f"position = np.array({pos})")
        lines += [
            f"atoms += Atoms({p['element']!r}, positions=[position])",
            f"atoms.arrays[\"atmos_uid\"][-1] = {uid}",
            f"atoms.arrays[\"atmos_fixed\"][-1] = {_py(p['fixed'])}",
            f"next_uid = max(next_uid, {uid} + 1)",
        ]
    elif op.kind == "translate_atoms":
        delta = f"np.array({_py(p['delta'])})" + (" @ atoms.cell.array" if p["fractional"] else "")
        lines.append(f"atoms.positions[index_of(atoms, {_py(p['uids'])})] += {delta}")
    elif op.kind == "rotate_atoms":
        center = "None" if p["center"] is None else _py(p["center"])
        lines += [
            f"idx = index_of(atoms, {_py(p['uids'])})",
            "cell = atoms.cell.array if has_cell(atoms) else None",
            "pbc = atoms.pbc if has_cell(atoms) else [False, False, False]",
            f"atoms.positions[idx] = rotate_points(atoms.positions[idx], cell, pbc, {_py(p['axis'])}, {p['angle_deg']!r}, {center})",
        ]
    elif op.kind == "set_fixed_atoms":
        if p["mode"] == "clear" and not p["uids"]:
            lines.append('atoms.arrays["atmos_fixed"][:] = False')
        else:
            value = _py(p["fixed"] if p["mode"] == "set" else [False, False, False])
            lines.append(f"atoms.arrays[\"atmos_fixed\"][index_of(atoms, {_py(p['uids'])})] = {value}")
    elif op.kind == "add_vacuum":
        lines += [
            f"positions, cell = add_vacuum_positions(atoms.positions, atoms.cell.array, atoms.pbc, {p['axis']}, {p['vacuum']!r}, {p['center']!r})",
            "atoms.set_cell(cell, scale_atoms=False)",
            "atoms.positions = positions",
        ]
    elif op.kind == "make_supercell":
        first = "next_uid" if p["first_uid"] is None else str(p["first_uid"])
        lines += [
            f"matrix = np.array({_py(p['matrix'])})",
            "home, n = atoms.copy(), len(atoms)",
            f"uid = {first}",
            "for t in supercell_translations(matrix)[1:]:",
            "    block = home.copy()",
            "    block.positions += t @ home.cell.array",
            "    block.arrays[\"atmos_uid\"] = np.arange(uid, uid + n, dtype=np.int64)",
            "    atoms += block",
            "    uid += n",
            "atoms.set_cell(matrix @ home.cell.array, scale_atoms=False)",
            "next_uid = max(next_uid, uid)",
        ]
    elif op.kind == "cleave_surface":
        first = "next_uid" if p["first_uid"] is None else str(p["first_uid"])
        vacuum = repr(p["vacuum"]) if p["vacuum"] > 0.0 else "None"
        lines += [
            "atoms.pbc = True",
            f"atoms = cut_surface(atoms, {p['basis']!r}, {p['layers']}, vacuum={vacuum}, tol={p['tol']!r}, periodic={p['periodic']!r})"
            if p.get("basis")
            else f"atoms = surface(atoms, {tuple(p['hkl'])!r}, {p['layers']}, vacuum={vacuum}, tol={p['tol']!r}, periodic={p['periodic']!r})",
            f"atoms.arrays[\"atmos_uid\"] = np.arange({first}, {first} + len(atoms), dtype=np.int64)",
            "atoms.arrays[\"atmos_fixed\"][:] = False",
            f"next_uid = max(next_uid, {first} + len(atoms))",
        ]
    elif op.kind == "transform_cell" and p["mode"] == "standardize":
        first = "next_uid" if p["first_uid"] is None else str(p["first_uid"])
        lines += [
            "uniq_syms = list(dict.fromkeys(atoms.get_chemical_symbols()))",
            "spg_cell = (atoms.cell.array, atoms.get_scaled_positions(wrap=True), [uniq_syms.index(s) + 1 for s in atoms.get_chemical_symbols()])",
            f"lat, frac, nums = spglib.standardize_cell(spg_cell, to_primitive={p['to_primitive']!r}, no_idealize={p['no_idealize']!r}, symprec={p['symprec']!r}, angle_tolerance={p['angle_tolerance']!r})",
            "atoms = Atoms(symbols=[uniq_syms[int(t) - 1] for t in nums], scaled_positions=np.mod(frac, 1.0), cell=lat, pbc=True)",
            f"atoms.arrays[\"atmos_uid\"] = np.arange({first}, {first} + len(atoms), dtype=np.int64)",
            "atoms.arrays[\"atmos_fixed\"] = np.zeros((len(atoms), 3), dtype=bool)",
            f"next_uid = max(next_uid, {first} + len(atoms))",
        ]
    elif op.kind == "transform_cell":
        mode = p["mode"]
        if mode == "center":
            lines.append("atoms.positions = center_positions(atoms.positions, atoms.cell.array)")
        elif mode == "wrap":
            lines.append(f"atoms.positions = wrap_positions(atoms.positions, atoms.cell.array, atoms.pbc, {WRAP_EPS!r})")
        elif mode == "niggli":
            lines += [
                "niggli_reduce(atoms)",
                'fixed_mask = atoms.arrays["atmos_fixed"]',
                "fixed_mask[fixed_mask.any(axis=1) & ~fixed_mask.all(axis=1)] = False",
            ]
        else:
            new_cell = (
                f"atoms.cell.array * np.array({_py(p['scale'])})[:, None]" if mode == "scale" else f"np.array({_py(p['cell'])})"
            )
            lines.append(f"new_cell = {new_cell}")
            if p["scale_atoms"]:
                lines.append("positions = rescale_positions(atoms.positions, atoms.cell.array, new_cell)")
                lines.append("atoms.set_cell(new_cell, scale_atoms=False)")
                lines.append("atoms.positions = positions")
            else:
                lines.append("had_cell = has_cell(atoms)")
                lines.append("atoms.set_cell(new_cell, scale_atoms=False)")
                lines.append("if not had_cell:")
                lines.append("    atoms.pbc = True")
    elif op.kind in ("add_fragment", "cap_hydrogens"):
        symbols = p["symbols"] if op.kind == "add_fragment" else ["H"] * len(p["positions"])
        if op.kind == "add_fragment" and p["replace_uid"] is not None:
            lines.append(f"del atoms[index_of(atoms, [{p['replace_uid']}])]")
        first = "next_uid" if p["first_uid"] is None else str(p["first_uid"])
        k = len(symbols)
        lines += [
            f"atoms += Atoms({_py(symbols)}, positions={_py(p['positions'])})",
            f"atoms.arrays[\"atmos_uid\"][-{k}:] = np.arange({first}, {first} + {k})",
            f"next_uid = max(next_uid, {first} + {k})",
        ]
    elif op.kind == "set_positions":
        lines.append(f"atoms.positions[index_of(atoms, {_py(p['uids'])})] = np.array({_py(p['positions'])})")
    return lines


def export_journal_as_ase_script(
    ops: Sequence[EditOp | Mapping[str, Any]],
    *,
    source_path: str = "input.vasp",
    output_path: str = "prepared.vasp",
    diagnostics: Mapping[str, str] | None = None,
    disabled_layers: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> str:
    """Standalone Python (ASE + NumPy) that rebuilds the edited structure from ``source_path``.

    Skips disabled layers, muted layer tabs, and any layer marked with an ``"error:"`` replay diagnostic
    so the exported script reproduces the active GUI structure cleanly.
    """
    diags = diagnostics or {}
    off_layers = set(disabled_layers or ())
    journal = [
        op
        for op in edit_ops_from_dicts(list(ops))
        if op.enabled and op.layer not in off_layers and not str(diags.get(op.id, "")).startswith("error:")
    ]
    kinds = {op.kind for op in journal}
    imports = [
        "from __future__ import annotations",
        "",
        "import numpy as np",
        "from ase import Atoms",
    ]
    builders = [name for name, used in (("niggli_reduce", any(op.kind == "transform_cell" and op.params["mode"] == "niggli" for op in journal)), ("surface", "cleave_surface" in kinds)) if used]
    if builders:
        imports.append(f"from ase.build import {', '.join(sorted(builders))}")
    if any(op.kind == "transform_cell" and op.params.get("mode") == "standardize" for op in journal):
        imports.append("import spglib")
    imports.append("from ase.io import read, write")

    kernels: list[Callable[..., Any]] = [ase_atom_uids, fixed_axes_from_atoms, fixed_axes_constraints, complete_open_axes, label_kind]
    for kind in EDIT_KINDS:
        if kind in kinds:
            kernels.extend(k for k in _SCRIPT_KERNELS.get(kind, ()) if k not in kernels)
    kernel_src = "\n\n".join(inspect.getsource(k).rstrip() for k in kernels)

    body = [
        f"SOURCE = {source_path!r}",
        f"OUTPUT = {output_path!r}",
        "",
        "atoms = load(SOURCE)",
        'next_uid = int(atoms.arrays["atmos_uid"].max()) + 1 if len(atoms) else 0',
    ]
    for op in journal:
        body.append("")
        body.extend(_script_lines(op))
    body += ["", "save(atoms, OUTPUT)", 'print(f"wrote {OUTPUT}: {len(atoms)} atoms, {atoms.get_chemical_formula()}")']

    header = repr(f"Rebuild {output_path} from {source_path} by replaying {len(journal)} ATMOS structure edit(s).")
    return "\n".join([header, "", *imports, "", "", kernel_src, "", _SCRIPT_HELPERS.strip("\n"), "", "", *body]) + "\n"
