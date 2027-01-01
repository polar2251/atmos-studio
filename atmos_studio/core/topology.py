"""Shared bond / neighbor rules for viewport bonds, coordination numbers and polyhedra.

``BondRules(preset="unified")`` (the default) honors each style's bond/polyhedra cutoffs and
historical coordination-number cutoffs while tolerance stays at the default ``1.20`` with no
``max_cutoff`` or ``pair_cutoffs``. Once customized (or under ``preset="chemical_v2"``), the
shared per-pair ``(min, max)`` distance window from :meth:`BondRules.pair_range` drives viewport
bonds, coordination numbers, and polyhedra identically.

``preset="chemical_v2"`` suppresses metal-metal bonds when anions are present and caps cation-anion
cutoffs at 2.85 A (other pairs at 3.20 A). ``preset="legacy_v1"`` stays available as an opt-in
compatibility mode preserving each consumer's historical constants.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from atmos_studio.elements import COVALENT_RADII, METAL_ELEMENTS

LEGACY_V1 = "legacy_v1"
UNIFIED = "unified"
CHEMICAL_V2 = "chemical_v2"
BOND_PRESETS: tuple[str, ...] = (UNIFIED, CHEMICAL_V2, LEGACY_V1)
ANIONS: frozenset[str] = frozenset({"O", "S", "Se", "N", "F", "Cl", "Br", "I"})
DEFAULT_COVALENT_RADIUS = 0.75


def _pair_key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _parse_pair(key: Any) -> tuple[str, str]:
    if isinstance(key, (tuple, list)) and len(key) == 2:
        parts = [str(key[0]).strip(), str(key[1]).strip()]
    else:
        parts = [p.strip() for p in str(key).replace("_", "-").split("-") if p.strip()]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"Bond pair must name two elements like 'Mn-O', got {key!r}")
    return _pair_key(parts[0].capitalize(), parts[1].capitalize())


def _parse_range(val: Any, pair: tuple[str, str]) -> tuple[float, float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        lo, hi = 0.0, float(val)
    elif isinstance(val, (list, tuple)) and len(val) == 2:
        lo, hi = float(val[0]), float(val[1])
    else:
        raise ValueError(f"Cutoff for {pair[0]}-{pair[1]} must be a max distance or [min, max], got {val!r}")
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi <= lo:
        raise ValueError(f"Cutoff for {pair[0]}-{pair[1]} needs 0 <= min < max, got ({lo}, {hi})")
    return (lo, hi)


@dataclass
class BondRules:
    """Bond / neighbor distance rules shared by bonds, CN queries and polyhedra."""

    preset: str = UNIFIED
    tolerance: float = 1.2
    max_cutoff: float | None = None
    pair_cutoffs: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.preset = str(self.preset).strip().lower()
        if self.preset not in BOND_PRESETS:
            raise ValueError(f"Unknown bond rules preset {self.preset!r}; expected one of {BOND_PRESETS}")
        self.tolerance = float(self.tolerance)
        if not math.isfinite(self.tolerance) or self.tolerance <= 0.0:
            raise ValueError(f"Bond tolerance must be finite and > 0, got {self.tolerance}")
        if self.max_cutoff is not None:
            self.max_cutoff = float(self.max_cutoff)
            if not math.isfinite(self.max_cutoff) or self.max_cutoff <= 0.0:
                raise ValueError(f"max_cutoff must be finite and > 0, got {self.max_cutoff}")
        parsed: dict[tuple[str, str], tuple[float, float]] = {}
        for k, v in dict(self.pair_cutoffs or {}).items():
            pk = _parse_pair(k)
            parsed[pk] = _parse_range(v, pk)
        self.pair_cutoffs = parsed

    @property
    def is_unified(self) -> bool:
        """True when rules use the unified / chemical_v2 preset or explicit pair overrides."""
        return self.preset in (UNIFIED, CHEMICAL_V2) or bool(self.pair_cutoffs)

    @property
    def is_customized(self) -> bool:
        """True when rules actively override style/legacy defaults (implies :attr:`is_unified`)."""
        return (
            self.preset == CHEMICAL_V2
            or bool(self.pair_cutoffs)
            or (
                self.preset == UNIFIED
                and (self.max_cutoff is not None or abs(float(self.tolerance) - 1.2) > 1e-9)
            )
        )

    def pair_range(self, a: str, b: str, *, has_anions: bool = False) -> tuple[float, float]:
        """Return the ``(min, max)`` bonded distance window in Angstrom for elements ``a`` and ``b``."""
        sa, sb = str(a), str(b)
        explicit = self.pair_cutoffs.get(_pair_key(sa, sb))
        if explicit is not None:
            return explicit
        if self.preset == CHEMICAL_V2 and has_anions and sa in METAL_ELEMENTS and sb in METAL_ELEMENTS:
            return (0.0, 0.0)
        ra = float(COVALENT_RADII.get(sa, DEFAULT_COVALENT_RADIUS))
        rb = float(COVALENT_RADII.get(sb, DEFAULT_COVALENT_RADIUS))
        hi = (ra + rb) * self.tolerance
        if self.preset == CHEMICAL_V2:
            hi = min(hi, 2.85 if ((sa in ANIONS) != (sb in ANIONS)) else 3.2)
        if self.max_cutoff is not None:
            hi = min(hi, self.max_cutoff)
        return (0.0, float(hi))

    def cutoff_matrices(self, elements: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return symmetric ``(min, max)`` cutoff matrices indexed like ``elements``."""
        m = len(elements)
        has_anions = any(str(el) in ANIONS for el in elements)
        lo = np.zeros((m, m), dtype=np.float64)
        hi = np.zeros((m, m), dtype=np.float64)
        for i in range(m):
            for j in range(i, m):
                l_ij, h_ij = self.pair_range(elements[i], elements[j], has_anions=has_anions)
                lo[i, j] = lo[j, i] = l_ij
                hi[i, j] = hi[j, i] = h_ij
        return lo, hi

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "tolerance": self.tolerance,
            "max_cutoff": self.max_cutoff,
            "pair_cutoffs": {f"{a}-{b}": [lo, hi] for (a, b), (lo, hi) in sorted(self.pair_cutoffs.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "BondRules":
        d = dict(data or {})
        return cls(
            preset=str(d.get("preset", UNIFIED)),
            tolerance=float(d.get("tolerance", 1.2)),
            max_cutoff=d.get("max_cutoff"),
            pair_cutoffs=dict(d.get("pair_cutoffs") or {}),
        )


def connected_components(n: int, i_idx: Any, j_idx: Any) -> list[np.ndarray]:
    """Connected components of ``n`` nodes joined by edges ``(i_idx[k], j_idx[k])``, each a sorted index array."""
    parent = list(range(n))

    def _root(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, j in zip(np.asarray(i_idx).tolist(), np.asarray(j_idx).tolist()):
        ri, rj = _root(i), _root(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    members: dict[int, list[int]] = {}
    for k in range(n):
        members.setdefault(_root(k), []).append(k)
    return [np.asarray(m, dtype=np.int64) for m in members.values()]


def legacy_cn_cutoff_matrix(
    elements: Sequence[str],
    *,
    mode: str = "auto",
    tol: float = 1.18,
    max_cutoff: float = 2.85,
) -> np.ndarray:
    """Historical coordination-number cutoffs (``mode="metal_anion"`` keeps only cation-anion pairs)."""
    m = len(elements)
    cut = np.zeros((m, m), dtype=np.float64)
    for i, ei in enumerate(elements):
        ri = float(COVALENT_RADII.get(ei, DEFAULT_COVALENT_RADIUS))
        for j in range(i, m):
            ej = elements[j]
            rj = float(COVALENT_RADII.get(ej, DEFAULT_COVALENT_RADIUS))
            if mode == "metal_anion":
                if (ei in ANIONS) != (ej in ANIONS):
                    c = min(max_cutoff, (ri + rj) * tol)
                elif ei not in METAL_ELEMENTS and ej not in METAL_ELEMENTS and ei not in ANIONS and ej not in ANIONS:
                    c = min(2.0, (ri + rj) * 1.18)
                else:
                    c = 0.0
            else:
                c = min(max_cutoff, (ri + rj) * tol)
            cut[i, j] = c
            cut[j, i] = c
    return cut


def _neighbor_lists_from_matrices(
    symbols: list[str],
    positions: np.ndarray,
    elements: list[str],
    lo_mat: np.ndarray,
    hi_mat: np.ndarray,
    *,
    cell: np.ndarray | None,
    pbc: Sequence[bool] | None,
) -> list[list[int]]:
    """PBC-aware neighbor lists: ``j`` (any periodic image) is a neighbor of ``i`` if ``lo <= d <= hi``."""
    n = len(symbols)
    neighbors: list[list[int]] = [[] for _ in range(n)]
    has_pbc = cell is not None and pbc is not None and any(bool(x) for x in pbc)
    if n == 0 or (n == 1 and not has_pbc):
        return neighbors
    max_cut = float(np.max(hi_mat)) if hi_mat.size else 0.0
    if max_cut <= 0.0:
        return neighbors

    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    e_id = {el: i for i, el in enumerate(elements)}
    e_arr = np.asarray([e_id[s] for s in symbols], dtype=np.int32)
    lo_sq = lo_mat * lo_mat
    work_pos = pos
    shift_tuples: list[tuple[int, int, int]] = [(0, 0, 0)]
    shifts: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
    if has_pbc and cell is not None and pbc is not None:
        c_arr = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        det = float(np.linalg.det(c_arr))
        if abs(det) > 1e-9:
            frac = pos @ np.linalg.inv(c_arr)
            for ax in range(3):
                if bool(pbc[ax]):
                    frac[:, ax] = np.mod(frac[:, ax], 1.0)
            work_pos = frac @ c_arr
            vol = abs(det)
            ranges: list[tuple[int, ...]] = []
            for ax in range(3):
                if not bool(pbc[ax]):
                    ranges.append((0,))
                else:
                    face_area = float(np.linalg.norm(np.cross(c_arr[(ax + 1) % 3], c_arr[(ax + 2) % 3])))
                    height = vol / max(face_area, 1e-9)
                    raw_n_img = max(1, int(math.ceil((max_cut + 1e-6) / max(height, 1e-6))))
                    if raw_n_img > 6:
                        warnings.warn(
                            f"Periodic bond image count clamped from {raw_n_img} to 6 along axis {ax} (cell height {height:.3f} Å, cutoff {max_cut:.3f} Å).",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    n_img = min(6, raw_n_img)
                    ranges.append(tuple(range(-n_img, n_img + 1)))
            shift_tuples = [(sx, sy, sz) for sx in ranges[0] for sy in ranges[1] for sz in ranges[2]]
            shifts = [sx * c_arr[0] + sy * c_arr[1] + sz * c_arr[2] for sx, sy, sz in shift_tuples]

    if len(shifts) > 1:
        all_pos = np.vstack([work_pos + sh for sh in shifts])
        all_orig = np.tile(np.arange(n, dtype=np.int32), len(shifts))
        all_e = np.tile(e_arr, len(shifts))
        all_shift_idx = np.repeat(np.arange(len(shifts), dtype=np.int32), n)
    else:
        all_pos = work_pos
        all_orig = np.arange(n, dtype=np.int32)
        all_e = e_arr
        all_shift_idx = np.zeros(n, dtype=np.int32)

    if n >= 200:
        try:
            from scipy.spatial import cKDTree

            tree_all = cKDTree(all_pos)
            tree_src = cKDTree(work_pos)
            cand_lists = tree_src.query_ball_tree(tree_all, r=max_cut + 1e-6)
            for i, cands in enumerate(cand_lists):
                ei_idx = int(e_arr[i])
                pi = work_pos[i]
                seen_img: set[tuple[int, int]] = set()
                for c_idx in cands:
                    j_orig = int(all_orig[c_idx])
                    sh_i = int(all_shift_idx[c_idx])
                    if j_orig == i and shift_tuples[sh_i] == (0, 0, 0):
                        continue
                    ej_idx = int(all_e[c_idx])
                    c_lim = float(hi_mat[ei_idx, ej_idx])
                    if c_lim <= 0.0:
                        continue
                    d_sq = float(np.sum((all_pos[c_idx] - pi) ** 2))
                    if (
                        1e-6 < d_sq <= c_lim * c_lim
                        and d_sq >= float(lo_sq[ei_idx, ej_idx])
                        and (j_orig, sh_i) not in seen_img
                    ):
                        seen_img.add((j_orig, sh_i))
                        neighbors[i].append(j_orig)
            return neighbors
        except ImportError:
            pass

    lim_mat = hi_mat[e_arr[:, None], e_arr[None, :]]
    lo_pair = lo_sq[e_arr[:, None], e_arr[None, :]]
    for sh_tup, sh in zip(shift_tuples, shifts):
        diff = (work_pos[None, :, :] + sh[None, None, :]) - work_pos[:, None, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        mask = (dist_sq > 1e-6) & (dist_sq <= lim_mat * lim_mat) & (dist_sq >= lo_pair)
        if sh_tup == (0, 0, 0):
            np.fill_diagonal(mask, False)
        ii, jj = np.where(mask)
        for a, b in zip(ii.tolist(), jj.tolist()):
            neighbors[a].append(b)
    return neighbors


def compute_neighbor_lists(
    symbols: Sequence[str],
    positions: Any,
    *,
    cell: Any = None,
    pbc: Sequence[bool] | None = None,
    rules: BondRules | None = None,
    honor_default_unified: bool = False,
    legacy_mode: str = "auto",
    legacy_tol: float = 1.18,
    legacy_max_cutoff: float = 2.85,
) -> list[list[int]]:
    """Neighbor index lists under customized ``rules`` or historical CN cutoffs for uncustomized defaults."""
    syms = [str(s) for s in symbols]
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    elements = sorted(set(syms))
    if rules is not None and (rules.is_customized or (honor_default_unified and rules.is_unified)):
        lo_mat, hi_mat = rules.cutoff_matrices(elements)
    else:
        hi_mat = legacy_cn_cutoff_matrix(elements, mode=legacy_mode, tol=legacy_tol, max_cutoff=legacy_max_cutoff)
        lo_mat = np.zeros_like(hi_mat)
    cell_arr = None if cell is None else np.asarray(cell, dtype=np.float64).reshape(3, 3)
    return _neighbor_lists_from_matrices(syms, pos, elements, lo_mat, hi_mat, cell=cell_arr, pbc=pbc)


def compute_coordination_numbers_from_rules(
    symbols: Sequence[str],
    positions: Any,
    *,
    cell: Any = None,
    pbc: Sequence[bool] | None = None,
    rules: BondRules | None = None,
) -> list[int]:
    """Per-atom coordination numbers (count of bonded neighbors including periodic images)."""
    return [len(nb) for nb in compute_neighbor_lists(symbols, positions, cell=cell, pbc=pbc, rules=rules)]
