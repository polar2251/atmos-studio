"""Molecular builder: fragment placement and grafting, surface adsorption sites, internal-coordinate
edits, hydrogen capping and clash relief (pure NumPy, Qt-free).

The ``plan_*`` functions never modify the structure. Each returns a plan whose ``op_params`` are the
params of one L1 journal op, so the edit is recorded, undone, replayed and exported like any other:

* :class:`FragmentPlan` → ``add_fragment``
* :class:`CapHPlan` → ``cap_hydrogens``
* :class:`GeometryEditPlan` → ``set_positions``

Bonds follow :class:`~atmos_studio.core.topology.BondRules` (unified preset, covalent radii × 1.2,
unless other rules are passed) and every distance honours periodic boundary conditions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import itertools
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from atmos_studio.convert import structure_uids
from atmos_studio.core.edit_journal import (
    CLASH_FACTOR,
    _cell,
    _float,
    _int,
    _pbc,
    _vec3,
    rotation_matrix,
    slab_contiguous_shifts,
)
from atmos_studio.core.fragments import Fragment, align_rotation, fragment_charge_warning, get_fragment, perpendicular
from atmos_studio.core.topology import DEFAULT_COVALENT_RADIUS, UNIFIED, BondRules, compute_neighbor_lists
from atmos_studio.elements import COVALENT_RADII, METAL_ELEMENTS

SITE_KINDS: tuple[str, ...] = ("top", "bridge", "fcc_hollow", "hcp_hollow", "hollow")
BUILDER_ACTIONS: tuple[str, ...] = (
    "place_fragment",
    "graft_fragment",
    "adsorb_fragment",
    "set_distance",
    "set_angle",
    "set_dihedral",
    "declash",
)

_SCAN_DEG = tuple(range(0, 360, 30))  # spin / torsion / azimuth scan
_REACH = 4.0  # Å around new atoms searched for neighbours (beyond any clash or scoring distance)
_SITE_MERGE = 0.25  # Å; sites of one kind closer than this are the same site
_TETRAHEDRAL = math.degrees(math.acos(-1.0 / 3.0))

_VALENCE = {"C": 4, "Si": 4, "N": 3, "P": 3, "B": 3, "O": 2, "S": 2}
_LONE_PAIRS = {"N": 1, "P": 1, "O": 2, "S": 2}
_XH_LENGTH = {"C": 1.09, "Si": 1.48, "N": 1.01, "P": 1.42, "B": 1.19, "O": 0.96, "S": 1.34}
_HXH_ANGLE = {"N": 106.7, "P": 93.5, "O": 104.5, "S": 92.1, "B": 120.0}  # bare hydrides
_SP3_CONE = {"O": 108.5, "S": 96.5}  # Y-X-H angle at a two-coordinate sp3 O / S
_SINGLE_ONLY = frozenset({"H", "F", "Cl", "Br", "I"})


# ---- Plans ----


def _rows(points: Any) -> list[list[float]]:
    return [[float(v) for v in row] for row in np.asarray(points, dtype=float).reshape(-1, 3)]


@dataclass(frozen=True, eq=False)
class FragmentPlan:
    """Where a library fragment would go; ``op_params`` feed the ``add_fragment`` journal op."""

    fragment: Fragment
    positions: np.ndarray
    replace_uid: int | None
    spin_deg: float  # rotation about the bond / surface normal chosen by the scan (or given)
    clash_count: int
    min_distance: float  # Å to the nearest existing atom (``inf`` when there is none nearby)
    warning: str | None
    summary: str

    @property
    def symbols(self) -> list[str]:
        return list(self.fragment.symbols)

    @property
    def op_params(self) -> dict[str, Any]:
        f = self.fragment
        params: dict[str, Any] = {
            "symbols": list(f.symbols),
            "positions": _rows(self.positions),
            "fragment_key": f.key,
            "formal_charge": f.formal_charge,
            "spin_multiplicity": f.spin_multiplicity,
        }
        if self.replace_uid is not None:
            params["replace_uid"] = self.replace_uid
        return params


@dataclass(frozen=True)
class SurfaceSite:
    """An adsorption site; ``position`` lies in the plane of the host atoms, ``normal`` points out."""

    kind: str
    position: tuple[float, float, float]
    normal: tuple[float, float, float]
    host_indices: tuple[int, ...]
    label: str


@dataclass(frozen=True, eq=False)
class GeometryEditPlan:
    """New positions for a group of atoms; ``op_params`` feed the ``set_positions`` journal op."""

    uid_positions: dict[int, tuple[float, float, float]]
    moved_indices: tuple[int, ...]
    before_value: float
    after_value: float
    clash_count: int
    summary: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def op_params(self) -> dict[str, Any]:
        uids = list(self.uid_positions)
        return {
            "uids": uids,
            "positions": [list(self.uid_positions[u]) for u in uids],
            "source": self.source,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, eq=False)
class CapHPlan:
    """Hydrogens that would saturate open valences; ``op_params`` feed the ``cap_hydrogens`` op."""

    added_symbols: tuple[str, ...]
    added_positions: np.ndarray
    parent_uids: tuple[int, ...]
    parent_indices: tuple[int, ...]
    skipped: dict[int, str]  # atom index -> reason
    clash_count: int
    summary: str

    @property
    def op_params(self) -> dict[str, Any]:
        return {"positions": _rows(self.added_positions), "parent_uids": list(self.parent_uids)}


# ---- Structure access and periodic geometry ----


@dataclass(frozen=True, eq=False)
class _Frame:
    symbols: list[str]
    positions: np.ndarray
    cell: np.ndarray | None
    pbc: tuple[bool, bool, bool]
    uids: list[int]
    fixed: np.ndarray

    @property
    def n(self) -> int:
        return len(self.symbols)


def _frame(structure: Mapping[str, Any], fixed_mask: Any = None) -> _Frame:
    """Arrays of a neutral dict; ``fixed_mask`` (one bool per atom) replaces its ``fixed_axes``."""
    raw_symbols = structure.get("symbols")
    symbols = [] if raw_symbols is None else [str(s) for s in raw_symbols]
    raw_pos = structure.get("positions")
    pos = np.zeros((0, 3)) if raw_pos is None else np.array(raw_pos, dtype=float).reshape(-1, 3)
    n = len(symbols)
    if len(pos) != n:
        raise ValueError(f"Structure has {n} symbols but {len(pos)} positions")
    if fixed_mask is not None:
        fixed = np.asarray(fixed_mask, dtype=bool).reshape(-1)
        if len(fixed) != n:
            raise ValueError(f"fixed_mask has {len(fixed)} entries for {n} atoms")
    else:
        rows = structure.get("fixed_axes")
        fixed = np.zeros(n, dtype=bool)
        if isinstance(rows, (list, tuple, np.ndarray)) and len(rows) == n:
            fixed = np.array([r is not None and bool(np.any(r)) for r in rows], dtype=bool)
    pbc = _pbc(structure)
    return _Frame(symbols, pos, _cell(structure), (pbc[0], pbc[1], pbc[2]), structure_uids(dict(structure)), fixed)


def _reduce_basis(vecs: np.ndarray) -> np.ndarray:
    """Pairwise Lagrange-Gauss size reduction of 1–3 lattice vectors for sheared-cell PBC."""
    b = np.array(vecs, dtype=float, copy=True)
    m = len(b)
    if m <= 1:
        return b
    for _ in range(32):
        changed = False
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                denom = float(np.dot(b[j], b[j]))
                if denom <= 1e-18:
                    continue
                mu = round(float(np.dot(b[i], b[j]) / denom))
                if mu != 0:
                    b[i] = b[i] - mu * b[j]
                    changed = True
        if not changed:
            break
    return b


def _image_shifts(cell: np.ndarray | None, pbc: Sequence[bool], *, radius: float | None = None) -> np.ndarray:
    """Cartesian lattice translations covering ``radius`` (or ``-1..1``) on the reduced periodic basis."""
    if cell is None or not any(pbc):
        return np.zeros((1, 3))
    periodic = np.array(pbc, dtype=bool)
    basis = _reduce_basis(cell[periodic])
    if radius is None:
        ranges = [(-1, 0, 1)] * len(basis)
    else:
        gram = basis @ basis.T
        try:
            ginv = np.linalg.inv(gram)
            spacings = [1.0 / max(math.sqrt(max(float(ginv[k, k]), 1e-18)), 1e-9) for k in range(len(basis))]
        except np.linalg.LinAlgError:
            spacings = [max(float(np.linalg.norm(basis[k])), 1e-6) for k in range(len(basis))]
        ranges = []
        for sp in spacings:
            n_max = max(1, min(6, int(math.ceil(float(radius) / sp))))
            ranges.append(tuple(range(-n_max, n_max + 1)))
    return np.array(list(itertools.product(*ranges)), dtype=float) @ basis


def _mic(vectors: Any, cell: np.ndarray | None, pbc: Sequence[bool]) -> np.ndarray:
    """Minimum-image form of displacement ``vectors`` (shape ``(3,)`` or ``(..., 3)``)."""
    v = np.array(vectors, dtype=float)
    if cell is None or not any(pbc):
        return v
    flat = v.reshape(-1, 3)
    periodic = np.array(pbc, dtype=bool)
    basis = _reduce_basis(cell[periodic])
    # Project strictly onto the periodic subspace so tilted non-periodic cell vectors never leak lateral shifts
    gram = basis @ basis.T
    coords = flat @ basis.T @ np.linalg.inv(gram)
    rem = flat - np.round(coords) @ basis
    shifts = _image_shifts(cell, pbc)
    cand = rem[:, None, :] + shifts[None, :, :]
    best = np.argmin(np.einsum("ijk,ijk->ij", cand, cand), axis=1)
    return cand[np.arange(len(flat)), best].reshape(v.shape)


def _environment(
    frame: _Frame, center: np.ndarray, radius: float, keep: Sequence[int] | np.ndarray | None = None
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Atoms (every periodic image) within ``radius`` of ``center``: offsets from it, symbols, indices."""
    idx = np.arange(frame.n) if keep is None else np.asarray(keep, dtype=int)
    if not len(idx):
        return np.zeros((0, 3)), [], np.zeros(0, dtype=int)
    rel = _mic(frame.positions[idx] - center, frame.cell, frame.pbc)
    shifts = _image_shifts(frame.cell, frame.pbc, radius=radius)
    cand = (rel[:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    owner = np.repeat(idx, len(shifts))
    near = np.einsum("ij,ij->i", cand, cand) <= radius * radius
    owner = owner[near]
    return cand[near], [frame.symbols[i] for i in owner], owner


def _radius(symbol: str) -> float:
    return float(COVALENT_RADII.get(symbol, DEFAULT_COVALENT_RADIUS))


def _radii(symbols: Sequence[str]) -> np.ndarray:
    return np.array([_radius(s) for s in symbols], dtype=float)


def _pairs(points: np.ndarray, symbols: Sequence[str], env: np.ndarray, env_symbols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Distances and distance / (sum of covalent radii) between ``points`` and ``env``."""
    if not len(points) or not len(env):
        return np.zeros(0), np.zeros(0)
    d = np.linalg.norm(np.asarray(points)[:, None, :] - env[None, :, :], axis=2)
    return d, d / (_radii(symbols)[:, None] + _radii(env_symbols)[None, :])


def _room(points: np.ndarray, symbols: Sequence[str], env: np.ndarray, env_symbols: Sequence[str]) -> float:
    """Smallest normalised distance from ``points`` to ``env`` (``inf`` when either is empty)."""
    ratio = _pairs(points, symbols, env, env_symbols)[1]
    return float(ratio.min()) if ratio.size else math.inf


def _extent(points: np.ndarray) -> float:
    return float(np.linalg.norm(points, axis=1).max()) if len(points) else 0.0


def _unit(v: Any) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    c = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """IUPAC dihedral p0-p1-p2-p3 in degrees, (-180, 180]."""
    axis = _unit(p2 - p1)
    v = (p0 - p1) - np.dot(p0 - p1, axis) * axis
    w = (p3 - p2) - np.dot(p3 - p2, axis) * axis
    if np.linalg.norm(v) < 1e-6 or np.linalg.norm(w) < 1e-6:
        raise ValueError("Dihedral is undefined: three of its atoms are collinear")
    return math.degrees(math.atan2(float(np.dot(np.cross(axis, v), w)), float(np.dot(v, w))))


# ---- Parameter checks ----


def _positive(value: Any, name: str) -> float:
    out = _float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name}: must be > 0, got {value!r}")
    return out


def _point(value: Any, name: str) -> np.ndarray:
    return np.array(_vec3(value, name))


def _direction(value: Any, name: str) -> np.ndarray:
    v = _point(value, name)
    if np.linalg.norm(v) <= 1e-12:
        raise ValueError(f"{name}: must not be the zero vector")
    return _unit(v)


def _atom_index(frame: _Frame, value: Any, name: str) -> int:
    i = _int(value, name)
    if not 0 <= i < frame.n:
        raise ValueError(f"{name}: atom index {i} is out of range for {frame.n} atoms")
    return i


def _atom_indices(frame: _Frame, values: Any, name: str) -> list[int]:
    """Distinct atom indices in the given order; at least one."""
    if isinstance(values, (int, np.integer)) and not isinstance(values, bool):
        values = [values]
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise ValueError(f"{name}: must be a list of atom indices, got {values!r}")
    out = list(dict.fromkeys(_atom_index(frame, v, f"{name}[{k}]") for k, v in enumerate(values)))
    if not out:
        raise ValueError(f"{name}: needs at least one atom index")
    return out


# ---- Bonds ----


def _bond_graph(frame: _Frame, rules: BondRules) -> list[set[int]]:
    lists = compute_neighbor_lists(frame.symbols, frame.positions, cell=frame.cell, pbc=frame.pbc, rules=rules)
    return [set(nb) - {i} for i, nb in enumerate(lists)]


def _bonded(frame: _Frame, graph: list[set[int]], rules: BondRules, i: int) -> list[tuple[int, np.ndarray]]:
    """Bonded neighbours of atom ``i`` and the vectors to them (one entry per bonded periodic image)."""
    out: list[tuple[int, np.ndarray]] = []
    shifts = _image_shifts(frame.cell, frame.pbc)
    for j in sorted(graph[i]):
        cutoff = rules.pair_range(frame.symbols[i], frame.symbols[j])[1]
        base = _mic(frame.positions[j] - frame.positions[i], frame.cell, frame.pbc)
        images = base + shifts
        lengths = np.linalg.norm(images, axis=1)
        hits = images[(lengths > 1e-6) & (lengths <= cutoff + 1e-6)]
        out.extend((j, v) for v in (hits if len(hits) else base[None, :]))
    return out


def _bond_order(a: str, b: str, d: float) -> float:
    """Bond order guessed from the length relative to single-bond covalent radii."""
    if a in _SINGLE_ONLY or b in _SINGLE_ONLY:
        return 1.0
    ratio = d / (_radius(a) + _radius(b))
    if a in ("O", "S") or b in ("O", "S"):
        return 2.0 if ratio < 0.90 else 1.0
    if ratio < 0.84:
        return 3.0
    if ratio < 0.90:
        return 2.0
    if ratio < 0.955:
        return 1.5
    return 1.0


def _open_direction(vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Unit vector pointing away from the existing bonds (``+z`` for an isolated atom)."""
    if not vectors:
        return np.array([0.0, 0.0, 1.0])
    units = [_unit(v) for v in vectors]
    away = -np.sum(units, axis=0)
    if np.linalg.norm(away) > 0.2:
        return _unit(away)
    if len(units) >= 2:
        normal = np.cross(units[0], units[1])
        if np.linalg.norm(normal) > 1e-6:
            return _unit(normal)
    return perpendicular(units[0])


# ---- Fragment placement ----


def _self_image_shifts(frame: _Frame, local: np.ndarray) -> np.ndarray:
    """Nonzero periodic shifts that could bring periodic images of ``local`` within clash reach."""
    if frame.cell is None or not any(frame.pbc):
        return np.zeros((0, 3))
    shifts = _image_shifts(frame.cell, frame.pbc, radius=2.0 * _extent(local) + _REACH)
    return shifts[np.einsum("ij,ij->i", shifts, shifts) > 1e-9]


def _best_spin(
    local: np.ndarray,
    symbols: Sequence[str],
    anchor_index: int,
    axis: np.ndarray,
    env: np.ndarray,
    env_symbols: Sequence[str],
    *,
    self_shifts: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Spin ``local`` (offsets from the anchor) about ``axis`` in 30° steps; the most open pose wins."""
    body = np.arange(len(local)) != anchor_index
    body_symbols = [s for s, keep in zip(symbols, body) if keep]
    has_self = self_shifts is not None and len(self_shifts) > 0
    best_room, best_deg, best = -math.inf, 0.0, local
    for deg in _SCAN_DEG:
        pts = local @ rotation_matrix(axis, deg).T
        room = _room(pts[body], body_symbols, env, env_symbols)
        if has_self:
            img_pts = (pts[:, None, :] + self_shifts[None, :, :]).reshape(-1, 3)
            img_syms = list(symbols) * len(self_shifts)
            room = min(room, _room(pts, symbols, img_pts, img_syms))
        if room > best_room + 1e-9:
            best_room, best_deg, best = room, float(deg), pts
    return best_deg, best


def _fragment_plan(
    frame: _Frame,
    frag: Fragment,
    anchor: np.ndarray,
    local: np.ndarray,
    spin_deg: float,
    replace_uid: int | None,
    keep: Sequence[int] | None,
    where: str,
    note: str | None = None,
    skip_anchor_host: int | None = None,
) -> FragmentPlan:
    env, env_symbols, env_owners = _environment(frame, anchor, _extent(local) + _REACH, keep)
    d, ratio = _pairs(local, frag.symbols, env, env_symbols)
    if skip_anchor_host is not None and ratio.size:
        # Ignore only the intentional new bond between frag.anchor_index and its host parent atom;
        # still report clashes if other body atoms fold back onto parent.
        parent_cols = env_owners == skip_anchor_host
        if np.any(parent_cols):
            d[frag.anchor_index, parent_cols] = math.inf
            ratio[frag.anchor_index, parent_cols] = math.inf
    clashes = int(np.count_nonzero(ratio < CLASH_FACTOR))
    nearest = float(d.min()) if d.size else math.inf
    self_shifts = _self_image_shifts(frame, local)
    if len(self_shifts):
        img_pts = (local[:, None, :] + self_shifts[None, :, :]).reshape(-1, 3)
        img_syms = list(frag.symbols) * len(self_shifts)
        sd, sratio = _pairs(local, frag.symbols, img_pts, img_syms)
        if sratio.size:
            # Each undirected periodic self-image pair appears twice (shift +s and -s); halve for unique pair count
            clashes += (int(np.count_nonzero(sratio < CLASH_FACTOR)) + 1) // 2
            nearest = min(nearest, float(sd.min()))
    summary = f"{frag.key} ({frag.formula}) {where}"
    if clashes:
        summary += f"; {clashes} clash(es), closest {nearest:.2f} Å"
    warning = "; ".join(w for w in (note, fragment_charge_warning(frag)) if w) or None
    return FragmentPlan(frag, anchor + local, replace_uid, spin_deg, clashes, nearest, warning, summary)


def plan_place_fragment(
    structure: Mapping[str, Any],
    fragment: str | Fragment,
    position: Any,
    *,
    rotation_deg: Any = (0.0, 0.0, 0.0),
    align_axis: Any = None,
    optimize_torsion: bool = True,
) -> FragmentPlan:
    """Put ``fragment``'s anchor atom at ``position`` (Å, Cartesian).

    ``rotation_deg`` are rotations about x, y and z (applied in that order) of the library pose, whose
    body points along +z; ``align_axis`` then turns the body direction onto that axis. With
    ``optimize_torsion`` the fragment is finally spun about its body axis to the least crowded of
    12 poses (30° steps).
    """
    frag = get_fragment(fragment)
    frame = _frame(structure)
    anchor = _point(position, "position")
    rx, ry, rz = _point(rotation_deg, "rotation_deg")
    rot = rotation_matrix((0, 0, 1), rz) @ rotation_matrix((0, 1, 0), ry) @ rotation_matrix((1, 0, 0), rx)
    if align_axis is not None:
        rot = align_rotation(rot @ frag.attach_dir, -_direction(align_axis, "align_axis")) @ rot
    local = frag.coords @ rot.T
    spin = 0.0
    if optimize_torsion:
        env, env_symbols, _ = _environment(frame, anchor, _extent(local) + _REACH)
        spin, local = _best_spin(
            local,
            frag.symbols,
            frag.anchor_index,
            -(rot @ frag.attach_dir),
            env,
            env_symbols,
            self_shifts=_self_image_shifts(frame, local),
        )
    x, y, z = anchor
    return _fragment_plan(frame, frag, anchor, local, spin, None, None, f"at ({x:.2f}, {y:.2f}, {z:.2f})")


def plan_graft_fragment(
    structure: Mapping[str, Any],
    target_index: int,
    fragment: str | Fragment,
    *,
    replace_target: bool | None = None,
    bond_length: float | None = None,
    bond_rules: BondRules | None = None,
) -> FragmentPlan:
    """Bond ``fragment``'s anchor atom to atom ``target_index``.

    A terminal H target is replaced (unless ``replace_target=False``): the fragment bonds to the H's
    parent along the parent→H direction. Any other target keeps its neighbours and the fragment goes
    along its most open direction. ``bond_length`` defaults to the sum of covalent radii. The
    fragment is spun about the new bond (12 × 30°) to the pose farthest from other atoms.
    """
    frag = get_fragment(fragment)
    frame = _frame(structure)
    t = _atom_index(frame, target_index, "target_index")
    rules = bond_rules or BondRules(preset=UNIFIED)
    graph = _bond_graph(frame, rules)
    terminal_h = frame.symbols[t] == "H" and len(graph[t]) == 1
    replace = terminal_h if replace_target is None else bool(replace_target)
    if replace and not terminal_h:
        raise ValueError(f"Atom {t} ({frame.symbols[t]}) is not a terminal H, so it cannot be replaced")
    note = None
    if replace:
        (parent,) = graph[t]
        direction = _unit(_mic(frame.positions[t] - frame.positions[parent], frame.cell, frame.pbc))
        excluded = {t}
        where = f"replacing H{t} on {frame.symbols[parent]}{parent}"
    else:
        parent = t
        bonds = _bonded(frame, graph, rules, t)
        direction = _open_direction([v for _, v in bonds])
        excluded = set()
        where = f"on {frame.symbols[t]}{t}"
        valence = _VALENCE.get(frame.symbols[t])
        total = sum(_bond_order(frame.symbols[t], frame.symbols[j], float(np.linalg.norm(v))) for j, v in bonds)
        if valence is not None and total >= valence:
            note = f"{frame.symbols[t]}{t} already has a full valence; graft onto one of its H atoms instead"
    if bond_length is None:
        length = _radius(frame.symbols[parent]) + _radius(frag.symbols[frag.anchor_index])
    else:
        length = _positive(bond_length, "bond_length")
    anchor = frame.positions[parent] + length * direction
    local = frag.coords @ align_rotation(frag.attach_dir, -direction).T
    keep = [i for i in range(frame.n) if i not in excluded]
    env, env_symbols, _ = _environment(frame, anchor, _extent(local) + _REACH, keep)
    spin, local = _best_spin(
        local,
        frag.symbols,
        frag.anchor_index,
        direction,
        env,
        env_symbols,
        self_shifts=_self_image_shifts(frame, local),
    )
    replace_uid = frame.uids[t] if replace else None
    return _fragment_plan(frame, frag, anchor, local, spin, replace_uid, keep, where, note, skip_anchor_host=parent)


# ---- Surface sites and adsorption ----


def _layers(heights: np.ndarray, tol: float) -> list[np.ndarray]:
    """Atom indices grouped into layers, outermost (highest) first."""
    order = np.argsort(-heights, kind="stable")
    groups, current = [], [int(order[0])]
    for prev, idx in zip(order[:-1], order[1:]):
        if heights[prev] - heights[idx] > tol:
            groups.append(np.array(current))
            current = []
        current.append(int(idx))
    groups.append(np.array(current))
    return groups


def detect_surface_sites(
    structure: Mapping[str, Any],
    *,
    side: str = "top",
    layer_tol: float = 0.65,
    bond_rules: BondRules | None = None,
) -> list[SurfaceSite]:
    """Top, bridge and three-fold hollow sites of a slab's outermost substrate layer.

    The surface normal is a × b, pointing along c for ``side="top"`` and against it for
    ``"bottom"``. Atoms are grouped into layers by height (a gap above ``layer_tol`` Å starts a new
    layer); layers with fewer than half the atoms of the most populated one (adsorbates) are not
    substrate. Host atoms pair up when bonded under ``bond_rules``. A hollow is ``hcp_hollow`` when
    an atom of the next substrate layer sits beneath it, ``fcc_hollow`` otherwise, and plain
    ``hollow`` on a single-layer slab; four-fold hollows of square facets are not reported. Sites
    are ordered by kind, then by fractional a and b, and labelled ``"fcc_hollow 1"`` and so on.
    """
    frame = _frame(structure)
    if frame.cell is None:
        raise ValueError("Surface site detection needs a structure with a 3D cell")
    if side not in ("top", "bottom"):
        raise ValueError(f"side must be 'top' or 'bottom', got {side!r}")
    if frame.n == 0:
        raise ValueError("Surface site detection needs at least one atom")
    layer_tol = _positive(layer_tol, "layer_tol")
    rules = bond_rules or BondRules(preset=UNIFIED)
    cell = frame.cell
    normal = _unit(np.cross(cell[0], cell[1]))
    if np.dot(normal, cell[2]) < 0.0:
        normal = -normal
    if side == "bottom":
        normal = -normal
    pos = frame.positions.copy()
    if frame.pbc[2]:
        pos += slab_contiguous_shifts((pos @ np.linalg.inv(cell))[:, 2])[:, None] * cell[2]
    layers = _layers(pos @ normal, layer_tol)
    biggest = max(len(layer) for layer in layers)
    has_metal_layer = any(any(frame.symbols[i] in METAL_ELEMENTS for i in layer) for layer in layers)
    substrate = [
        layer
        for layer in layers
        if len(layer) > 0.5 * biggest and (not has_metal_layer or any(frame.symbols[i] in METAL_ELEMENTS for i in layer))
    ]
    if not substrate:
        substrate = [layer for layer in layers if len(layer) >= 0.5 * biggest]
    top = substrate[0]
    below = pos[substrate[1]] if len(substrate) > 1 else np.zeros((0, 3))

    plane = (frame.pbc[0], frame.pbc[1], False)
    elements = sorted({frame.symbols[i] for i in top})
    _, hi = rules.cutoff_matrices(elements)
    shifts = _image_shifts(cell, plane, radius=float(hi.max()) + 0.5 if hi.size else None)
    home = int(np.flatnonzero(~shifts.any(axis=1))[0])
    pts = (pos[top][:, None, :] + shifts[None, :, :]).reshape(-1, 3)
    owner = np.repeat(top, len(shifts))
    kind_of = np.array([elements.index(frame.symbols[i]) for i in owner])

    def neighbours(p: int) -> np.ndarray:
        d = np.linalg.norm(pts - pts[p], axis=1)
        return np.flatnonzero((d > 1e-6) & (d <= hi[kind_of[p], kind_of] + 1e-6))

    def hollow_kind(center: np.ndarray, edge: float) -> str:
        if not len(below):
            return "hollow"
        lateral = _mic(below - center, cell, plane)
        lateral -= np.outer(lateral @ normal, normal)
        return "hcp_hollow" if float(np.linalg.norm(lateral, axis=1).min()) < 0.35 * edge else "fcc_hollow"

    found: list[tuple[str, np.ndarray, tuple[int, ...]]] = []
    for h in range(home, len(pts), len(shifts)):
        found.append(("top", pts[h], (int(owner[h]),)))
        nbrs = [int(q) for q in neighbours(h)]
        linked = {q: set(neighbours(q).tolist()) for q in nbrs}
        for q in nbrs:
            found.append(("bridge", (pts[h] + pts[q]) / 2.0, (int(owner[h]), int(owner[q]))))
        for q, r in itertools.combinations(nbrs, 2):
            if r in linked[q]:
                tri = pts[[h, q, r]]
                edge = float(np.mean([np.linalg.norm(tri[a] - tri[b]) for a, b in ((0, 1), (1, 2), (0, 2))]))
                found.append((hollow_kind(tri.mean(axis=0), edge), tri.mean(axis=0), tuple(int(owner[x]) for x in (h, q, r))))

    inv = np.linalg.inv(cell)
    kept: dict[str, list[np.ndarray]] = {}
    sites: list[tuple[str, np.ndarray, np.ndarray, tuple[int, ...]]] = []
    for kind, p, hosts in found:
        frac = p @ inv
        for ax in (0, 1):
            if frame.pbc[ax]:
                frac[ax] -= math.floor(frac[ax])
                if frac[ax] > 1.0 - 1e-9:
                    frac[ax] = 0.0
        q = frac @ cell
        same = kept.setdefault(kind, [])
        if same and float(np.linalg.norm(_mic(np.array(same) - q, cell, plane), axis=1).min()) < _SITE_MERGE:
            continue
        same.append(q)
        sites.append((kind, q, frac, tuple(sorted(set(hosts)))))
    sites.sort(key=lambda s: (SITE_KINDS.index(s[0]), round(float(s[2][0]), 4), round(float(s[2][1]), 4)))
    counts: dict[str, int] = {}
    out = []
    for kind, q, _, hosts in sites:
        counts[kind] = counts.get(kind, 0) + 1
        out.append(SurfaceSite(kind, tuple(map(float, q)), tuple(map(float, normal)), hosts, f"{kind} {counts[kind]}"))
    return out


def plan_adsorbate_placement(
    structure: Mapping[str, Any],
    fragment: str | Fragment,
    site: SurfaceSite,
    *,
    height: float = 2.0,
    azimuth_deg: float | None = None,
    optimize_azimuth: bool = True,
) -> FragmentPlan:
    """Put ``fragment``'s anchor ``height`` Å above ``site``, binding direction along the surface normal.

    An explicit ``azimuth_deg`` turns the fragment about the normal by that angle; otherwise, with
    ``optimize_azimuth``, the least crowded of 12 azimuths (30° steps) is used.
    """
    frag = get_fragment(fragment)
    frame = _frame(structure)
    height = _positive(height, "height")
    normal = _direction(site.normal, "site.normal")
    anchor = _point(site.position, "site.position") + height * normal
    local = frag.coords @ align_rotation(frag.attach_dir, -normal).T
    spin = 0.0
    if azimuth_deg is not None:
        spin = _float(azimuth_deg, "azimuth_deg")
        local = local @ rotation_matrix(normal, spin).T
    elif optimize_azimuth:
        env, env_symbols, _ = _environment(frame, anchor, _extent(local) + _REACH)
        spin, local = _best_spin(
            local,
            frag.symbols,
            frag.anchor_index,
            normal,
            env,
            env_symbols,
            self_shifts=_self_image_shifts(frame, local),
        )
    return _fragment_plan(frame, frag, anchor, local, spin, None, None, f"on {site.label}, {height:g} Å above")


# ---- Internal coordinates ----


def _reachable(graph: list[set[int]], start: int, blocked: set[int]) -> set[int]:
    """Atoms connected to ``start`` through bonds that avoid ``blocked``."""
    seen, queue = {start}, deque([start])
    while queue:
        for b in graph[queue.popleft()]:
            if b not in seen and b not in blocked:
                seen.add(b)
                queue.append(b)
    return seen


def _choose_side(
    frame: _Frame,
    sides: Sequence[tuple[set[int] | None, float]],
    static: set[int],
    what: str,
    *,
    invalid_reason: str | None = None,
) -> tuple[set[int], float]:
    """The smallest side that may move: ``sides`` are ``(atoms or None if invalid, sign)``."""
    valid = [(atoms, sign) for atoms, sign in sides if atoms is not None]
    if not valid:
        reason = invalid_reason or "the atoms are part of a ring (joined on both sides), so no side can move alone"
        raise ValueError(f"Cannot {what}: {reason}")
    free = [(atoms, sign) for atoms, sign in valid if not any(frame.fixed[i] for i in atoms - static)]
    if not free:
        raise ValueError(f"Cannot {what}: every side that could move contains fixed atoms")
    return min(free, key=lambda side: len(side[0]))


def _move_rigid(
    frame: _Frame, graph: list[set[int]], atoms: set[int], start: int, start_pos: np.ndarray, transform: Callable[[np.ndarray], np.ndarray]
) -> tuple[list[int], np.ndarray]:
    """Apply ``transform`` to the bonded group ``atoms`` made whole by walking bonds from ``start``."""
    whole = {start: np.asarray(start_pos, dtype=float)}
    queue = deque([start])
    while queue:
        a = queue.popleft()
        for b in graph[a]:
            if b in atoms and b not in whole:
                whole[b] = whole[a] + _mic(frame.positions[b] - frame.positions[a], frame.cell, frame.pbc)
                queue.append(b)
    idx = sorted(atoms)
    old = np.array([whole[i] for i in idx])
    return idx, frame.positions[idx] + (transform(old) - old)


def _clash_count(frame: _Frame, moved: Sequence[int], new: np.ndarray) -> int:
    """Clashing pairs between ``new`` positions of ``moved`` atoms and every other atom."""
    if not len(moved):
        return 0
    center = new.mean(axis=0)
    rel = new - center
    others = np.setdiff1d(np.arange(frame.n), moved)
    env, env_symbols, _ = _environment(frame, center, _extent(rel) + _REACH, others)
    ratio = _pairs(rel, [frame.symbols[i] for i in moved], env, env_symbols)[1]
    return int(np.count_nonzero(ratio < CLASH_FACTOR))


def _geometry_plan(
    frame: _Frame, idx: list[int], new: np.ndarray, before: float, after: float, source: str, refs: Sequence[int], target: float, summary: str
) -> GeometryEditPlan:
    uid_positions = {frame.uids[i]: (float(p[0]), float(p[1]), float(p[2])) for i, p in zip(idx, new)}
    metadata = {"uids": [frame.uids[i] for i in refs], "target": target, "before": round(before, 6)}
    moved = tuple(i for i, p in zip(idx, new) if np.linalg.norm(p - frame.positions[i]) > 1e-9)
    return GeometryEditPlan(uid_positions, moved, before, after, _clash_count(frame, idx, new), summary, source, metadata)


def _name(frame: _Frame, *idx: int) -> str:
    return "-".join(f"{frame.symbols[i]}{i}" for i in idx)


def _edit_setup(
    structure: Mapping[str, Any], atoms: Sequence[Any], what: str, bond_rules: BondRules | None, fixed_mask: Any
) -> tuple[_Frame, list[int], list[set[int]]]:
    frame = _frame(structure, fixed_mask)
    idx = [_atom_index(frame, a, f"{what} atom {k + 1}") for k, a in enumerate(atoms)]
    if len(set(idx)) != len(idx):
        raise ValueError(f"{what}: the atoms must be distinct, got {idx}")
    return frame, idx, _bond_graph(frame, bond_rules or BondRules(preset=UNIFIED))


def plan_set_distance(
    structure: Mapping[str, Any],
    i: int,
    j: int,
    target: float,
    *,
    bond_rules: BondRules | None = None,
    fixed_mask: Any = None,
) -> GeometryEditPlan:
    """Make the i-j distance ``target`` Å by sliding one side rigidly along the i→j line.

    The two sides are what stays bonded to i and to j once the i-j link is cut (a separate molecule
    counts as a side). The smaller side moves; a side holding a fixed atom never does. Raises
    ``ValueError`` when i and j are also joined another way (a ring) or both sides are fixed.
    """
    frame, (i, j), graph = _edit_setup(structure, (i, j), "set_distance", bond_rules, fixed_mask)
    target = _positive(target, "target")
    pi = frame.positions[i]
    vec = _mic(frame.positions[j] - pi, frame.cell, frame.pbc)
    before = float(np.linalg.norm(vec))
    if before < 1e-9:
        raise ValueError(f"set_distance: atoms {i} and {j} coincide, so the direction is undefined")
    side_j, side_i = _reachable(graph, j, {i}), _reachable(graph, i, {j})
    split = not side_i & side_j
    label = _name(frame, i, j)
    reason = None if j in graph[i] else "the atoms are connected through an intermediate path (not a cuttable bond), so neither side can move alone"
    atoms, sign = _choose_side(
        frame,
        [(side_j if split else None, 1.0), (side_i if split else None, -1.0)],
        set(),
        f"set the {label} distance",
        invalid_reason=reason,
    )
    shift = sign * (target - before) * vec / before
    idx = sorted(atoms)
    new = frame.positions[idx] + shift
    after = float(np.linalg.norm(vec + (shift if sign > 0 else -shift)))
    summary = f"d({label}) {before:.3f} → {after:.3f} Å, moved {len(idx)} atom(s)"
    return _geometry_plan(frame, idx, new, before, after, "set_distance", (i, j), target, summary)


def plan_set_angle(
    structure: Mapping[str, Any],
    i: int,
    j: int,
    k: int,
    target_deg: float,
    *,
    bond_rules: BondRules | None = None,
    fixed_mask: Any = None,
) -> GeometryEditPlan:
    """Make the i-j-k angle ``target_deg`` by rotating the k side (or the i side) about j.

    The rotation axis is normal to the i-j-k plane; side selection, rings and fixed atoms behave as
    in :func:`plan_set_distance`.
    """
    frame, (i, j, k), graph = _edit_setup(structure, (i, j, k), "set_angle", bond_rules, fixed_mask)
    target = _float(target_deg, "target_deg")
    if not 0.0 <= target <= 180.0:
        raise ValueError(f"target_deg: must be within [0, 180], got {target_deg!r}")
    pj = frame.positions[j]
    a = _mic(frame.positions[i] - pj, frame.cell, frame.pbc)
    c = _mic(frame.positions[k] - pj, frame.cell, frame.pbc)
    if min(np.linalg.norm(a), np.linalg.norm(c)) < 1e-9:
        raise ValueError("set_angle: an end atom coincides with the vertex atom")
    before = _angle(a, c)
    axis = np.cross(a, c)
    if np.linalg.norm(axis) < 1e-8:
        axis = perpendicular(a)
    side_k, side_i = _reachable(graph, k, {j}), _reachable(graph, i, {j})
    label = _name(frame, i, j, k)
    atoms, sign = _choose_side(
        frame, [(side_k if i not in side_k else None, 1.0), (side_i if k not in side_i else None, -1.0)], set(), f"set the {label} angle"
    )
    rot = rotation_matrix(axis, sign * (target - before))
    start, start_pos = (k, pj + c) if sign > 0 else (i, pj + a)
    idx, new = _move_rigid(frame, graph, atoms, start, start_pos, lambda p: (p - pj) @ rot.T + pj)
    after = _angle(a, rot @ c) if sign > 0 else _angle(rot @ a, c)
    summary = f"angle({label}) {before:.2f} → {after:.2f}°, moved {len(idx)} atom(s)"
    return _geometry_plan(frame, idx, new, before, after, "set_angle", (i, j, k), target, summary)


def plan_set_dihedral(
    structure: Mapping[str, Any],
    i: int,
    j: int,
    k: int,
    l: int,
    target_deg: float,
    *,
    bond_rules: BondRules | None = None,
    fixed_mask: Any = None,
) -> GeometryEditPlan:
    """Make the i-j-k-l dihedral ``target_deg`` (IUPAC sign) by rotating about the j-k bond.

    The k side (holding l) or the j side (holding i) turns rigidly; j and k lie on the axis and do
    not count as moving for the fixed-atom check. Rings and fixed sides behave as in
    :func:`plan_set_distance`.
    """
    frame, (i, j, k, l), graph = _edit_setup(structure, (i, j, k, l), "set_dihedral", bond_rules, fixed_mask)
    target = _float(target_deg, "target_deg")
    pj = frame.positions[j]
    pi = pj + _mic(frame.positions[i] - pj, frame.cell, frame.pbc)
    pk = pj + _mic(frame.positions[k] - pj, frame.cell, frame.pbc)
    pl = pk + _mic(frame.positions[l] - frame.positions[k], frame.cell, frame.pbc)
    if np.linalg.norm(pk - pj) < 1e-9:
        raise ValueError("set_dihedral: the axis atoms coincide")
    before = _dihedral(pi, pj, pk, pl)
    delta = (target - before + 180.0) % 360.0 - 180.0
    if delta <= -180.0:
        delta += 360.0
    side_k, side_j = _reachable(graph, k, {j}), _reachable(graph, j, {k})
    label = _name(frame, i, j, k, l)
    disconnected = l not in side_k and i not in side_j
    reason = "the end atoms are not bonded to the central j-k axis, so no side can rotate rigidly" if disconnected else None
    atoms, sign = _choose_side(
        frame,
        [
            (side_k if l in side_k and i not in side_k else None, 1.0),
            (side_j if i in side_j and l not in side_j else None, -1.0),
        ],
        {j, k},
        f"set the {label} dihedral",
        invalid_reason=reason,
    )
    rot = rotation_matrix(pk - pj, sign * delta)
    start, start_pos = (k, pk) if sign > 0 else (j, pj)
    idx, new = _move_rigid(frame, graph, atoms, start, start_pos, lambda p: (p - pj) @ rot.T + pj)
    # Exclude stationary axis atoms (j, k) from uid_positions / clash count / moved count
    moving_mask = [a not in (j, k) for a in idx]
    idx = [a for a, m in zip(idx, moving_mask) if m]
    new = new[moving_mask]
    if sign > 0:
        after = _dihedral(pi, pj, pk, (pl - pj) @ rot.T + pj)
    else:
        after = _dihedral((pi - pj) @ rot.T + pj, pj, pk, pl)
    summary = f"dihedral({label}) {before:.2f} → {after:.2f}°, moved {len(idx)} atom(s)"
    return _geometry_plan(frame, idx, new, before, after, "set_dihedral", (i, j, k, l), target, summary)


# ---- Hydrogen capping ----


def _bare_hydride(symbol: str, n_h: int) -> list[np.ndarray]:
    """H directions for an atom with no neighbours (CH4, NH3, H2O, BH3, ...)."""
    if n_h >= 4:
        return [_unit(d) for d in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))]
    if n_h == 3:
        cos_hxh = math.cos(math.radians(_HXH_ANGLE.get(symbol, _TETRAHEDRAL)))
        theta = math.acos(math.sqrt(max(0.0, (2.0 * cos_hxh + 1.0) / 3.0)))
        return [
            np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), -math.cos(theta)])
            for phi in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
        ]
    if n_h == 2:
        half = math.radians(_HXH_ANGLE.get(symbol, _TETRAHEDRAL) / 2.0)
        return [np.array([s * math.sin(half), 0.0, -math.cos(half)]) for s in (1.0, -1.0)]
    return [np.array([0.0, 0.0, 1.0])]


def _h_options(symbol: str, units: list[np.ndarray], n_h: int, steric: int, ref: np.ndarray | None) -> list[list[np.ndarray]]:
    """Candidate sets of ``n_h`` H directions around an atom bonded along ``units``."""
    nb = len(units)
    u0 = units[0]
    ref_perp = None
    if ref is not None and nb == 1:
        r = ref - np.dot(ref, u0) * u0
        ref_perp = _unit(r) if np.linalg.norm(r) > 1e-6 else None
    if steric == 2 and nb == 1:
        return [[-u0]]
    if steric == 3:
        if nb == 2:
            b = -(units[0] + units[1])
            return [[_unit(b) if np.linalg.norm(b) > 1e-6 else perpendicular(u0)]]
        if nb == 1:
            p = _unit(np.cross(u0, ref_perp)) if ref_perp is not None else perpendicular(u0)
            slots = [rotation_matrix(p, s * 120.0) @ u0 for s in (1.0, -1.0)]
            return [list(c) for c in itertools.combinations(slots, n_h)]
    if steric == 4:
        if nb == 3:
            s = -(units[0] + units[1] + units[2])
            if np.linalg.norm(s) > 0.1:
                return [[_unit(s)]]
            normal = _unit(np.cross(units[1] - units[0], units[2] - units[0]))
            return [[normal], [-normal]]
        if nb == 2:
            b = -(units[0] + units[1])
            b = _unit(b) if np.linalg.norm(b) > 1e-6 else perpendicular(u0)
            p = np.cross(units[0], units[1])
            p = _unit(p) if np.linalg.norm(p) > 1e-6 else _unit(np.cross(b, u0))
            half = math.radians(_TETRAHEDRAL / 2.0)
            slots = [math.cos(half) * b + s * math.sin(half) * p for s in (1.0, -1.0)]
            return [list(c) for c in itertools.combinations(slots, n_h)]
        if nb == 1:
            cone = math.radians(_SP3_CONE.get(symbol, _TETRAHEDRAL))
            e1 = -ref_perp if ref_perp is not None else perpendicular(u0)
            e2 = np.cross(u0, e1)
            options = []
            for offset in (0.0, 30.0, 60.0, 90.0):
                slots = [
                    math.cos(cone) * u0 + math.sin(cone) * (math.cos(phi) * e1 + math.sin(phi) * e2)
                    for phi in (math.radians(offset + 120.0 * m) for m in range(3))
                ]
                options += [list(c) for c in itertools.combinations(slots, n_h)]
            return options
    return []


def plan_cap_hydrogens(structure: Mapping[str, Any], indices: Any, *, bond_rules: BondRules | None = None) -> CapHPlan:
    """Saturate the open valences of the atoms at ``indices`` with H (C, N, O, S, P, B, Si).

    Bond orders are guessed from bond lengths (aromatic C-C counts 1.5), so a bare C6 ring gets one
    in-plane H per C and an alkane skeleton gets tetrahedral, staggered CH3 / CH2 / CH. Metal atoms
    and atoms bonded to a metal (adsorbates) are skipped with a reason, as are atoms whose valence is
    already satisfied. Atoms are capped in the given order and earlier H count as neighbours.
    """
    frame = _frame(structure)
    order = _atom_indices(frame, indices, "indices")
    rules = bond_rules or BondRules(preset=UNIFIED)
    graph = _bond_graph(frame, rules)
    planned: list[tuple[int, np.ndarray]] = []  # (parent index, H position)
    skipped: dict[int, str] = {}
    for x in order:
        symbol = frame.symbols[x]
        if symbol in METAL_ELEMENTS:
            skipped[x] = "metal atom"
            continue
        bonds = _bonded(frame, graph, rules, x)
        metal = next((frame.symbols[j] for j, _ in bonds if frame.symbols[j] in METAL_ELEMENTS), None)
        if metal is not None:
            skipped[x] = f"bonded to metal {metal}"
            continue
        if symbol not in _VALENCE:
            skipped[x] = f"no capping rule for {symbol}"
            continue
        orders = [_bond_order(symbol, frame.symbols[j], float(np.linalg.norm(v))) for j, v in bonds]
        n_h = max(0, math.floor(_VALENCE[symbol] - sum(orders) + 0.5))
        if n_h == 0:
            skipped[x] = "valence already satisfied"
            continue
        center = frame.positions[x]
        if bonds:
            lone = 0 if 1.5 in orders else _LONE_PAIRS.get(symbol, 0)
            ref = None
            if len(bonds) == 1:
                y = bonds[0][0]
                ref = next((v for j, v in _bonded(frame, graph, rules, y) if j != x), None)
                if ref is None:
                    ref = next((_mic(p - frame.positions[y], frame.cell, frame.pbc) for parent, p in planned if parent == y), None)
            options = _h_options(symbol, [_unit(v) for _, v in bonds], n_h, len(bonds) + n_h + lone, ref)
        else:
            options = [_bare_hydride(symbol, n_h)]
        if not options:
            skipped[x] = f"unsupported geometry ({len(bonds)} neighbours + {n_h} H)"
            continue
        length = _XH_LENGTH[symbol]
        env, env_symbols, _ = _environment(frame, center, length + _REACH, [i for i in range(frame.n) if i != x])
        if planned:
            env = np.vstack([env, _mic(np.array([p for _, p in planned]) - center, frame.cell, frame.pbc)])
            env_symbols = env_symbols + ["H"] * len(planned)
        best = max(options, key=lambda dirs: round(_room(length * np.array(dirs), ["H"] * n_h, env, env_symbols), 9))
        planned += [(x, center + length * d) for d in best]

    positions = np.array([p for _, p in planned]).reshape(-1, 3)
    parents = tuple(x for x, _ in planned)
    clashes = 0
    if len(positions):
        center = positions.mean(axis=0)
        rel = positions - center
        env, env_symbols, _ = _environment(frame, center, _extent(rel) + _REACH)
        clashes = int(np.count_nonzero(_pairs(rel, ["H"] * len(rel), env, env_symbols)[1] < CLASH_FACTOR))
        hh = np.linalg.norm(_mic(positions[:, None, :] - positions[None, :, :], frame.cell, frame.pbc), axis=2)
        clashes += int(np.count_nonzero(np.triu(hh < CLASH_FACTOR * 2.0 * _radius("H"), k=1)))
    n_parents = len(dict.fromkeys(parents))
    summary = f"+{len(parents)} H on {n_parents} atom(s)" if parents else "no H added"
    if skipped:
        reasons = ", ".join(f"{frame.symbols[i]}{i}: {why}" for i, why in list(skipped.items())[:4])
        more = f", … (+{len(skipped) - 4})" if len(skipped) > 4 else ""
        summary += f"; skipped {reasons}{more}"
    if clashes:
        summary += f"; {clashes} clash(es)"
    return CapHPlan(
        ("H",) * len(parents),
        positions,
        tuple(frame.uids[x] for x in parents),
        parents,
        skipped,
        clashes,
        summary,
    )


# ---- Clash relief ----


def plan_declash(
    structure: Mapping[str, Any],
    *,
    indices: Any = None,
    min_ratio: float = 0.78,
    max_steps: int = 40,
    max_disp: float = 0.8,
    fixed_mask: Any = None,
) -> GeometryEditPlan:
    """Push apart atoms closer than ``min_ratio`` × (sum of covalent radii) by soft-sphere repulsion.

    Only selected (``indices``, default all) atoms that are not fixed move; an overlap with an atom
    that stays put is resolved by the mover alone, one between two movers is shared equally. No
    atom ends up more than ``max_disp`` Å from its start. ``before_value`` / ``after_value`` are the
    shortest distances (Å) over the pairs involving a mover.
    """
    frame = _frame(structure, fixed_mask)
    min_ratio = _positive(min_ratio, "min_ratio")
    max_disp = _positive(max_disp, "max_disp")
    steps = _int(max_steps, "max_steps")
    if steps < 1:
        raise ValueError(f"max_steps: must be >= 1, got {max_steps!r}")
    selected = np.zeros(frame.n, dtype=bool)
    selected[np.arange(frame.n) if indices is None else _atom_indices(frame, indices, "indices")] = True
    mobile = selected & ~frame.fixed
    if not mobile.any():
        raise ValueError("Nothing to declash: every selected atom is fixed")
    radii = _radii(frame.symbols)
    pos0 = frame.positions
    reach = min_ratio * 2.0 * float(radii.max()) + 2.0 * max_disp
    first, second, lattice = [], [], []
    for a in np.flatnonzero(mobile):
        rel, _, owner = _environment(frame, pos0[a], reach)
        keep = (owner != a) & (~mobile[owner] | (owner > a))
        first.append(np.full(int(keep.sum()), a))
        second.append(owner[keep])
        lattice.append(rel[keep] - (pos0[owner[keep]] - pos0[a]))
    A, B, L = np.concatenate(first), np.concatenate(second), np.concatenate(lattice).reshape(-1, 3)
    limit = min_ratio * (radii[A] + radii[B])
    share_b = np.where(mobile[B], 0.5, 0.0)
    share_a = 1.0 - share_b

    def gaps(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vec = p[B] + L - p[A]
        return vec, np.linalg.norm(vec, axis=1)

    pos = pos0.copy()
    vec, d = gaps(pos)
    before = float(d.min()) if len(d) else math.inf
    used = 0
    for used in range(1, steps + 1):
        over = d < limit - 1e-6
        if not over.any():
            used -= 1
            break
        dirs = np.where(d[:, None] > 1e-8, vec / np.maximum(d, 1e-8)[:, None], np.array([0.0, 0.0, 1.0]))
        push = ((limit - d) * over)[:, None] * dirs
        delta = np.zeros_like(pos)
        np.add.at(delta, A, -share_a[:, None] * push)
        np.add.at(delta, B, share_b[:, None] * push)
        pos = pos + delta
        disp = pos - pos0
        norms = np.linalg.norm(disp, axis=1)
        far = norms > max_disp
        pos[far] = pos0[far] + disp[far] * (max_disp / norms[far])[:, None]
        vec, d = gaps(pos)
    after = float(d.min()) if len(d) else math.inf
    left = int(np.count_nonzero(d < limit - 1e-6))
    moved = [int(i) for i in np.flatnonzero(np.linalg.norm(pos - pos0, axis=1) > 1e-9)]
    uid_positions = {frame.uids[i]: (float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2])) for i in moved}
    clashes = int(np.count_nonzero(d < CLASH_FACTOR * (radii[A] + radii[B])))
    if moved:
        summary = f"declash: moved {len(moved)} atom(s), shortest distance {before:.2f} → {after:.2f} Å"
    else:
        summary = f"declash: no atoms closer than {min_ratio:g} × the covalent radius sum"
    if left:
        summary += f"; {left} overlap(s) left after {used} step(s)"
    metadata: dict[str, Any] = {"min_ratio": min_ratio, "steps": used, "overlaps_left": left}
    if math.isfinite(before):
        metadata.update(before=round(before, 6), after=round(after, 6))
    return GeometryEditPlan(uid_positions, tuple(moved), before, after, clashes, summary, "declash", metadata)


# ---- Shorthand actions ----


def _allow(params: Mapping[str, Any], allowed: set[str], action: str) -> None:
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"{action}: unknown parameter(s) {', '.join(map(repr, unknown))}; allowed: {', '.join(sorted(allowed))}")


def _need(params: Mapping[str, Any], key: str, action: str) -> Any:
    if params.get(key) is None:
        raise ValueError(f"{action}: missing '{key}'")
    return params[key]


def _refs(structure: Mapping[str, Any], params: Mapping[str, Any], action: str, count: int | None = None) -> list[int]:
    """Atom indices named by ``indices`` (0-based) or ``uids``."""
    if ("indices" in params) == ("uids" in params):
        raise ValueError(f"{action}: give exactly one of 'indices' or 'uids'")
    key = "indices" if "indices" in params else "uids"
    raw = params[key]
    values = list(raw) if isinstance(raw, (list, tuple, np.ndarray)) else [raw]
    if key == "uids":
        row = {u: i for i, u in enumerate(structure_uids(dict(structure)))}
        missing = [v for v in values if _int(v, f"{action}.uids") not in row]
        if missing:
            raise ValueError(f"{action}: unknown atom uid(s) {', '.join(map(str, missing))}")
        values = [row[int(v)] for v in values]
    if count is not None and len(values) != count:
        raise ValueError(f"{action}: needs exactly {count} atom(s), got {len(values)}")
    return [_int(v, f"{action}.{key}") for v in values]


def _pick_site(sites: list[SurfaceSite], params: Mapping[str, Any], frame: _Frame) -> SurfaceSite:
    kind = str(params.get("site", "top")).strip().lower()
    matches = [s for s in sites if s.kind == kind]
    if not matches:
        present = ", ".join(dict.fromkeys(s.kind for s in sites)) or "none"
        raise ValueError(f"adsorb_fragment: no {kind} sites on this surface (found: {present})")
    if params.get("near") is not None:
        near = _point(params["near"], "adsorb_fragment.near")
        normal = np.array(matches[0].normal)
        lateral = _mic(np.array([s.position for s in matches]) - near, frame.cell, (frame.pbc[0], frame.pbc[1], False))
        lateral -= np.outer(lateral @ normal, normal)
        return matches[int(np.argmin(np.linalg.norm(lateral, axis=1)))]
    if "site_index" in params and params.get("site_index") is not None:
        k = _int(params["site_index"], "adsorb_fragment.site_index")
        if not 0 <= k < len(matches):
            raise ValueError(f"adsorb_fragment: site_index {k} is out of range (0..{len(matches) - 1} {kind} sites)")
        return matches[k]
    # When neither site_index nor near is specified, prefer the most open / unoccupied site
    # (tie-breaking deterministically by site order so bare slabs still pick site 0).
    height = _positive(params.get("height", 2.0), "adsorb_fragment.height")
    best_site = matches[0]
    best_clear = -1.0
    for s in matches:
        probe = np.array(s.position, dtype=float) + height * np.array(s.normal, dtype=float)
        env, _, _ = _environment(frame, probe, _REACH)
        clearance = float(np.linalg.norm(env, axis=1).min()) if len(env) else math.inf
        if clearance > best_clear + 1e-3:
            best_clear = clearance
            best_site = s
    return best_site


def expand_builder_op(
    structure: Mapping[str, Any],
    action: str,
    params: Mapping[str, Any] | None = None,
    *,
    bond_rules: BondRules | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve a builder shorthand into the journal op that records it: ``(kind, params)``.

    Shorthands are :data:`BUILDER_ACTIONS` plus ``cap_hydrogens`` without ``positions``. Atoms are
    named by ``indices`` (0-based) or ``uids``; other keys follow the matching ``plan_*`` keyword
    arguments, e.g. ``{"fragment": "-OH", "indices": [5]}`` (``graft_fragment``),
    ``{"fragment": "CO", "site": "fcc_hollow", "site_index": 0, "height": 1.3}``
    (``adsorb_fragment``, or ``"near": [x, y, z]`` instead of ``site_index``) and
    ``{"indices": [0, 1], "target": 1.2}`` (``set_distance``). Raises ``ValueError``.
    """
    p = dict(params or {})
    action = str(action or "").strip().lower()
    if action in ("place_fragment", "graft_fragment", "adsorb_fragment"):
        label = p.pop("label", None)
        if action == "place_fragment":
            _allow(p, {"fragment", "position", "rotation_deg", "align_axis", "optimize_torsion"}, action)
            plan = plan_place_fragment(
                structure,
                _need(p, "fragment", action),
                _need(p, "position", action),
                rotation_deg=p.get("rotation_deg", (0.0, 0.0, 0.0)),
                align_axis=p.get("align_axis"),
                optimize_torsion=bool(p.get("optimize_torsion", True)),
            )
        elif action == "graft_fragment":
            _allow(p, {"fragment", "indices", "uids", "replace_target", "bond_length"}, action)
            (target,) = _refs(structure, p, action, 1)
            plan = plan_graft_fragment(
                structure,
                target,
                _need(p, "fragment", action),
                replace_target=p.get("replace_target"),
                bond_length=p.get("bond_length"),
                bond_rules=bond_rules,
            )
        else:
            _allow(p, {"fragment", "site", "site_index", "near", "side", "height", "azimuth_deg"}, action)
            sites = detect_surface_sites(structure, side=str(p.get("side", "top")), bond_rules=bond_rules)
            site = _pick_site(sites, p, _frame(structure))
            plan = plan_adsorbate_placement(
                structure, _need(p, "fragment", action), site, height=p.get("height", 2.0), azimuth_deg=p.get("azimuth_deg")
            )
        out = plan.op_params
        if label is not None:
            out["label"] = label
        return "add_fragment", out
    if action in ("set_distance", "set_angle", "set_dihedral"):
        _allow(p, {"indices", "uids", "target"}, action)
        count = {"set_distance": 2, "set_angle": 3, "set_dihedral": 4}[action]
        planner = {"set_distance": plan_set_distance, "set_angle": plan_set_angle, "set_dihedral": plan_set_dihedral}[action]
        geo = planner(structure, *_refs(structure, p, action, count), _need(p, "target", action), bond_rules=bond_rules)
        return "set_positions", geo.op_params
    if action == "declash":
        _allow(p, {"indices", "uids", "min_ratio", "max_steps", "max_disp"}, action)
        indices = _refs(structure, p, action) if ("indices" in p or "uids" in p) else None
        options = {k: p[k] for k in ("min_ratio", "max_steps", "max_disp") if k in p}
        geo = plan_declash(structure, indices=indices, **options)
        if not geo.uid_positions:
            raise ValueError(geo.summary)
        return "set_positions", geo.op_params
    if action == "cap_hydrogens":
        _allow(p, {"indices", "uids"}, action)
        cap = plan_cap_hydrogens(structure, _refs(structure, p, action), bond_rules=bond_rules)
        if not cap.parent_uids:
            raise ValueError(f"cap_hydrogens: {cap.summary}")
        return "cap_hydrogens", cap.op_params
    raise ValueError(f"Unknown builder action {action!r}; expected one of {', '.join(BUILDER_ACTIONS)} or cap_hydrogens")
