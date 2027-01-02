"""Deterministic, PBC-aware physical diagnostics and system classification for atomistic structures.

Designed to run headlessly in milliseconds (pure NumPy + optional SciPy) and emit
a compact (~100-150 token) structured JSON report suitable for lightweight LLM agents
and automated 2x2 contact-sheet overlays.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math
from typing import Any

import numpy as np

from atmos_studio.core.measurements import summarize_structure_geometry
from atmos_studio.elements import COVALENT_RADII, METAL_ELEMENTS, TRANSITION_METALS


def _get_ckdtree() -> Any:
    try:
        from scipy.spatial import cKDTree

        return cKDTree
    except ImportError:  # pragma: no cover - optional acceleration
        return None


_DEFAULT_COVALENT_RADIUS = 1.50
_VACUUM_MIN_GAP_A = 4.5
_VACUUM_MIN_FRAC = 0.25
_VACUUM_ABS_GAP_A = 5.5
_COMPACT_GEOMETRY_KEYS = (
    "z_range",
    "adsorbate_indices",
    "adsorbate_count",
    "adsorbate_formula",
    "adsorbate_indices_truncated",
    "adsorbate_index_ranges",
    "substrate_top_z",
    "motif",
    "bottom_slab_z_range",
    "top_slab_z_range",
    "confined_z_range",
    "inter_slab_gap_A",
)
_HH_WARN_A = 1.5
_HH_ERROR_A = 1.0
_OVERCOORD_BOND_SCALE = 1.15
# Atoms this close to the cell face count as lying on it, so coordinates like z = -1e-6 are not a wrap.
_WRAP_TOL_A = 0.1


def _overcoordinated_nonmetals(
    symbols: Sequence[str],
    pi: np.ndarray,
    pj: np.ndarray,
    pd: np.ndarray,
    r_cov: np.ndarray,
) -> list[tuple[int, int, int]]:
    """Detect hypervalent organic carbons (deg > 4) or carbon-bonded hydrogens (deg > 1) among pure non-metals.

    Atoms bonded to any metal are excluded (carbides, hydrides, organometallics). Catches non-bonded heavy-atom
    overlaps (e.g. C···C ~ 1.6 Å from ring piercing) that sit above the raw CLASH cutoff.
    Returns ``[(excess_deg, atom_idx, max_valence), ...]`` sorted by descending degree.
    """
    if len(pi) == 0:
        return []
    n = len(symbols)
    bonded = (pi != pj) & (pd <= _OVERCOORD_BOND_SCALE * (r_cov[pi] + r_cov[pj]))
    if not np.any(bonded):
        return []
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in zip(pi[bonded].tolist(), pj[bonded].tolist()):
        nbrs[a].append(b)
        nbrs[b].append(a)
    hits: list[tuple[int, int, int]] = []
    for idx in range(n):
        sym = symbols[idx]
        if sym not in ("C", "H"):
            continue
        nb_list = nbrs[idx]
        deg = len(nb_list)
        if sym == "C" and deg > 4:
            if any(symbols[nb] in METAL_ELEMENTS for nb in nb_list):
                continue
            hits.append((deg, idx, 4))
        elif sym == "H" and deg > 1:
            if any(symbols[nb] in METAL_ELEMENTS for nb in nb_list):
                continue
            if any(symbols[nb] == "C" for nb in nb_list):
                hits.append((deg, idx, 1))
    hits.sort(key=lambda t: (-t[0], t[1]))
    return hits


def _short_hh_contacts(
    symbols: Sequence[str], pi: np.ndarray, pj: np.ndarray, pd: np.ndarray, r_cov: np.ndarray
) -> list[tuple[float, int, int]]:
    """Too-short contacts between H atoms of nonmetal groups that are neither bonded nor on the same atom.

    Below 1.0 A every pair counts. From 1.0 to 1.5 A one H must be on carbon: hydrogen-bonded -OH and water
    reach 1.4 A in ordinary MD snapshots, whereas for hydrocarbons that distance means a bad conformer.
    """
    is_h = np.array([s == "H" for s in symbols], dtype=bool)
    close = is_h[pi] & is_h[pj] & (pi != pj) & (pd < _HH_WARN_A)
    if not close.any():
        return []
    # Only heavy atoms count as hosts: two overlapping H atoms are not a bond unless both lack one (H2).
    bonded = (pd <= 1.25 * (r_cov[pi] + r_cov[pj])) & (is_h[pi] != is_h[pj])
    hosts: dict[int, set[int]] = {int(k): set() for k in np.unique(np.concatenate([pi[close], pj[close]]))}
    for a, b in zip(pi[bonded].tolist(), pj[bonded].tolist()):
        if a in hosts:
            hosts[a].add(b)
        if b in hosts:
            hosts[b].add(a)
    out: list[tuple[float, int, int]] = []
    for a, b, d in zip(pi[close].tolist(), pj[close].tolist(), pd[close].tolist()):
        if hosts[a] & hosts[b]:
            continue
        if d >= _HH_ERROR_A and not any(symbols[k] == "C" for k in hosts[a] | hosts[b]):
            continue
        if all(any(symbols[k] not in METAL_ELEMENTS for k in hosts[h]) for h in (a, b)):
            out.append((float(d), a, b))
    return sorted(out)


def _vacuum_center(gap: dict[str, Any], cell: np.ndarray, origin: Any) -> tuple[float, bool]:
    """Fractional center of the vacuum relative to the box origin, and whether the slab crosses the cell face."""
    axis, height = int(gap["axis"]), float(gap["height_A"])
    o = np.asarray(origin if origin is not None else (0.0, 0.0, 0.0), dtype=np.float64).reshape(3)
    shift = float((o @ np.linalg.inv(cell))[axis])
    lo, hi = gap["gap_frac_bounds"]
    center = (lo + 0.5 * ((hi - lo) % 1.0 or 1.0) - shift) % 1.0
    slab_top, slab_bottom = (lo - shift) % 1.0, (hi - shift) % 1.0
    wraps = slab_bottom > slab_top and min(slab_top, 1.0 - slab_bottom) * height > _WRAP_TOL_A
    return center, wraps


def _covalent_radii_array(symbols: list[str]) -> np.ndarray:
    return np.array(
        [float(COVALENT_RADII.get(str(s), _DEFAULT_COVALENT_RADIUS)) for s in symbols],
        dtype=np.float64,
    )


def _cell_info(
    neutral: dict[str, Any],
) -> tuple[np.ndarray | None, np.ndarray, bool, float, np.ndarray]:
    """Return ``(cell_3x3_or_None, pbc_bool3, has_valid_cell, det_abs, heights_3)``."""
    has_cell = bool(neutral.get("has_cell", False))
    raw_pbc = neutral.get("pbc", [False, False, False])
    try:
        pbc_flat = np.asarray(raw_pbc, dtype=bool).ravel()
    except (ValueError, TypeError):
        pbc_flat = np.zeros(0, dtype=bool)
    pbc = np.array([bool(pbc_flat[k]) if k < len(pbc_flat) else False for k in range(3)], dtype=bool)
    raw_cell = neutral.get("cell")
    if not has_cell or raw_cell is None:
        return None, pbc, False, 0.0, np.zeros(3, dtype=np.float64)

    try:
        cell = np.asarray(raw_cell, dtype=np.float64)
    except (ValueError, TypeError):
        return None, pbc, False, 0.0, np.zeros(3, dtype=np.float64)
    if cell.shape != (3, 3) or not np.all(np.isfinite(cell)):
        return cell if cell.shape == (3, 3) else None, pbc, False, 0.0, np.zeros(3, dtype=np.float64)

    det_abs = abs(float(np.linalg.det(cell)))
    if det_abs < 1e-6:
        return cell, pbc, False, det_abs, np.zeros(3, dtype=np.float64)

    heights = np.zeros(3, dtype=np.float64)
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        area = float(np.linalg.norm(np.cross(cell[i], cell[j])))
        heights[k] = det_abs / area if area > 1e-9 else 0.0
    return cell, pbc, True, det_abs, heights


def _compute_axis_vacuum_gaps(
    pos: np.ndarray,
    cell: np.ndarray | None,
    has_valid_cell: bool,
    heights: np.ndarray,
    pbc: Sequence[bool] | None = None,
) -> list[dict[str, Any]]:
    """Compute periodic gap along periodic lattice axes (open-boundary span when non-periodic)."""
    if not has_valid_cell or cell is None or len(pos) == 0:
        return []
    pbc_t = tuple(bool(pbc[ax]) if (pbc is not None and ax < len(pbc)) else True for ax in range(3))
    inv_cell = np.linalg.inv(cell)
    frac_raw = pos @ inv_cell
    out: list[dict[str, Any]] = []
    for axis in range(3):
        h_k = float(heights[axis])
        if h_k <= 1e-6:
            out.append({"axis": axis, "height_A": 0.0, "gap_A": 0.0, "gap_frac": 0.0, "periodic": pbc_t[axis], "is_vacuum": False})
            continue
        if not pbc_t[axis]:
            # Non-periodic axis has no periodic wrap-around vacuum gap; report internal slab status without wrapping
            out.append(
                {
                    "axis": axis,
                    "height_A": round(h_k, 3),
                    "gap_A": 0.0,
                    "gap_frac": 0.0,
                    "periodic": False,
                    "is_vacuum": False,
                }
            )
            continue
        f_sorted = np.sort(np.mod(frac_raw[:, axis], 1.0))
        if len(f_sorted) == 1:
            max_df = 1.0
            second_df = 0.0
            gap_lo = float(f_sorted[0])
            gap_hi = float(f_sorted[0])
        else:
            diffs = np.empty(len(f_sorted), dtype=np.float64)
            diffs[:-1] = f_sorted[1:] - f_sorted[:-1]
            diffs[-1] = 1.0 - f_sorted[-1] + f_sorted[0]
            idx_max = int(np.argmax(diffs))
            max_df = float(diffs[idx_max])
            gap_lo = float(f_sorted[idx_max])
            gap_hi = float(f_sorted[(idx_max + 1) % len(f_sorted)])
            second_df = float(np.partition(diffs, -2)[-2])
        gap_a = max_df * h_k
        second_gap_a = second_df * h_k
        has_dominant_abs_gap = (
            gap_a >= (_VACUUM_ABS_GAP_A - 1e-6)
            and (second_gap_a <= 0.0 or gap_a >= 1.5 * second_gap_a)
        )
        is_vac = (gap_a >= (_VACUUM_MIN_GAP_A - 1e-6) and max_df >= _VACUUM_MIN_FRAC) or has_dominant_abs_gap
        out.append(
            {
                "axis": axis,
                "height_A": round(h_k, 3),
                "gap_A": round(gap_a, 3),
                "gap_frac": round(max_df, 4),
                "gap_frac_bounds": [round(gap_lo, 4), round(gap_hi, 4)],
                "periodic": True,
                "is_vacuum": bool(is_vac),
            }
        )
    return out


def classify_system(
    neutral: dict[str, Any],
    *,
    _axis_gaps: list[dict[str, Any]] | None = None,
) -> str:
    """Classify an atomistic structure into a coarse domain category for auto-styling and checks.

    Returns one of: ``"volumetric"``, ``"slab_adsorbate"``, ``"slab"``,
    ``"oxide_crystal"``, ``"bulk_crystal"``, ``"molecule"``.
    """
    if isinstance(neutral.get("volumetric"), dict):
        return "volumetric"

    symbols = [str(s) for s in neutral.get("symbols", [])]
    try:
        raw_pos = np.asarray(neutral.get("positions", []), dtype=np.float64)
    except (ValueError, TypeError):
        return "molecule"
    if raw_pos.size == 0 or raw_pos.ndim != 2 or raw_pos.shape[1] != 3:
        return "molecule"
    pos = raw_pos
    n = min(len(symbols), len(pos))
    if n == 0:
        return "molecule"

    cell, pbc, has_valid_cell, _det_abs, heights = _cell_info(neutral)
    metals = [i for i in range(n) if symbols[i] in METAL_ELEMENTS]
    nonmetals = [i for i in range(n) if symbols[i] not in METAL_ELEMENTS]
    has_tm = any(s in TRANSITION_METALS for s in symbols[:n])
    has_o_or_s = any(s in ("O", "S", "Se", "F", "Cl") for s in symbols[:n])

    if not has_valid_cell or not bool(np.any(pbc)):
        if has_tm and has_o_or_s and len(metals) >= 2:
            return "oxide_crystal"
        return "molecule"

    gaps = _axis_gaps if _axis_gaps is not None else _compute_axis_vacuum_gaps(pos[:n], cell, has_valid_cell, heights, pbc=pbc)
    open_axes = [
        ax
        for ax in range(3)
        if any(g.get("axis") == ax and g.get("is_vacuum") for g in gaps) or not bool(pbc[ax])
    ]

    if len(open_axes) == 3:
        return "molecule"

    if len(open_axes) == 1:
        # 2D slab or 2D sheet (e.g., Pt(111)+CO, Cu(111), MoS2 monolayer, CoN4-graphene)
        if metals and nonmetals and len(metals) >= 8 and len(nonmetals) < len(metals) * 0.5:
            return "slab_adsorbate"
        return "slab"

    # Bulk 3D periodic crystal or periodic molecular liquid/box (0 or 2 vacuum axes)
    if not metals and "H" in symbols[:n] and all(s in {"H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I"} for s in symbols[:n]):
        return "molecule"
    if has_tm and has_o_or_s:
        return "oxide_crystal"
    return "bulk_crystal"


def _find_periodic_pairs(
    pos: np.ndarray,
    cell: np.ndarray | None,
    pbc: np.ndarray,
    has_valid_cell: bool,
    heights: np.ndarray,
    cutoff: float,
    *,
    unique: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(i_idx, j_idx, dists, across_pbc)`` for all unique atom pairs within ``cutoff``.

    ``unique=False`` skips the per-pair deduplication and returns every ordered pair and periodic image,
    which is faster when the caller only needs connectivity.

    Handles arbitrary triclinic cells and periodic boundary conditions in O(N log N)
    via ``scipy.spatial.cKDTree`` (with a pure-NumPy grid fallback if SciPy is absent).
    Also detects self-image contacts (``i == j`` across nonzero periodic shift).
    """
    n = len(pos)
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    empty_b = np.empty(0, dtype=bool)
    if n == 0 or cutoff <= 0.0:
        return empty_i, empty_i, empty_f, empty_b

    use_pbc = has_valid_cell and cell is not None and bool(np.any(pbc))
    if use_pbc:
        assert cell is not None
        inv_cell = np.linalg.inv(cell)
        frac = pos @ inv_cell
        frac_wrapped = frac.copy()
        for k in range(3):
            if pbc[k]:
                frac_wrapped[:, k] = np.mod(frac_wrapped[:, k], 1.0)
        base_pos = frac_wrapped @ cell
        rep_ranges: list[range] = []
        for k in range(3):
            if pbc[k] and heights[k] > 1e-6:
                n_img = min(3, max(1, int(math.ceil(cutoff / heights[k]))))
                rep_ranges.append(range(-n_img, n_img + 1))
            else:
                rep_ranges.append(range(0, 1))
    else:
        base_pos = pos
        frac_wrapped = np.zeros((n, 3), dtype=np.float64)
        rep_ranges = [range(0, 1), range(0, 1), range(0, 1)]

    # Build augmented neighbor coordinate list (only boundary-near atoms for nonzero shifts)
    aug_pos_chunks: list[np.ndarray] = [base_pos]
    aug_orig_chunks: list[np.ndarray] = [np.arange(n, dtype=np.int64)]
    aug_shift_chunks: list[np.ndarray] = [np.zeros((n, 3), dtype=np.int8)]

    if use_pbc and cell is not None:
        margins = np.array(
            [min(1.0, (cutoff + 1e-6) / max(float(heights[k]), 1e-6)) if pbc[k] else 0.0 for k in range(3)],
            dtype=np.float64,
        )
        for sx in rep_ranges[0]:
            for sy in rep_ranges[1]:
                for sz in rep_ranges[2]:
                    if sx == 0 and sy == 0 and sz == 0:
                        continue
                    mask = np.ones(n, dtype=bool)
                    for k, sk in enumerate((sx, sy, sz)):
                        if sk == 1 and margins[k] < 1.0:
                            mask &= frac_wrapped[:, k] <= margins[k]
                        elif sk == -1 and margins[k] < 1.0:
                            mask &= frac_wrapped[:, k] >= (1.0 - margins[k])
                    if not np.any(mask):
                        continue
                    sel = np.flatnonzero(mask)
                    shift_vec = sx * cell[0] + sy * cell[1] + sz * cell[2]
                    aug_pos_chunks.append(base_pos[sel] + shift_vec)
                    aug_orig_chunks.append(sel.astype(np.int64))
                    s_arr = np.empty((len(sel), 3), dtype=np.int8)
                    s_arr[:, 0] = sx
                    s_arr[:, 1] = sy
                    s_arr[:, 2] = sz
                    aug_shift_chunks.append(s_arr)

    aug_pos = np.vstack(aug_pos_chunks)
    aug_orig = np.concatenate(aug_orig_chunks)
    aug_shift = np.vstack(aug_shift_chunks)

    ckdtree_cls = _get_ckdtree()
    if ckdtree_cls is not None:
        tree_base = ckdtree_cls(base_pos)
        tree_aug = ckdtree_cls(aug_pos)
        sparse = tree_base.sparse_distance_matrix(tree_aug, max_distance=cutoff, output_type="coo_matrix")
        rows = sparse.row.astype(np.int64)
        cols = sparse.col.astype(np.int64)
        dists = sparse.data.astype(np.float64)
    else:  # pragma: no cover - fallback when SciPy is unavailable
        # Spatial voxel hash fallback
        cell_size = max(cutoff, 1e-3)
        origin = np.min(aug_pos, axis=0)
        v_base = np.floor((base_pos - origin) / cell_size).astype(np.int64)
        v_aug = np.floor((aug_pos - origin) / cell_size).astype(np.int64)
        buckets: dict[tuple[int, int, int], list[int]] = {}
        for idx_a, key in enumerate(map(tuple, v_aug.tolist())):
            buckets.setdefault(key, []).append(idx_a)
        row_l: list[int] = []
        col_l: list[int] = []
        dist_l: list[float] = []
        cut2 = cutoff * cutoff
        for i_b in range(n):
            bx, by, bz = int(v_base[i_b, 0]), int(v_base[i_b, 1]), int(v_base[i_b, 2])
            p_b = base_pos[i_b]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        cand = buckets.get((bx + dx, by + dy, bz + dz))
                        if not cand:
                            continue
                        c_arr = np.asarray(cand, dtype=np.int64)
                        diff = aug_pos[c_arr] - p_b
                        d2 = np.einsum("ij,ij->i", diff, diff)
                        hit = np.flatnonzero(d2 <= cut2)
                        for h in hit:
                            row_l.append(i_b)
                            col_l.append(int(c_arr[h]))
                            dist_l.append(math.sqrt(float(d2[h])))
        rows = np.asarray(row_l, dtype=np.int64)
        cols = np.asarray(col_l, dtype=np.int64)
        dists = np.asarray(dist_l, dtype=np.float64)

    if len(rows) == 0:
        return empty_i, empty_i, empty_f, empty_b

    j_orig = aug_orig[cols]
    shifts = aug_shift[cols]
    nonzero_shift = np.any(shifts != 0, axis=1)

    # Filter out self-zero (i == j with shift == 0); deduplicate unordered pairs symmetrically below
    keep = (rows != j_orig) | nonzero_shift
    rows = rows[keep]
    j_orig = j_orig[keep]
    dists = dists[keep]
    nonzero_shift = nonzero_shift[keep]

    if len(rows) == 0:
        return empty_i, empty_i, empty_f, empty_b

    if not unique:
        return rows, j_orig, dists, nonzero_shift

    # Deduplicate (i, j) keeping shortest periodic image distance
    best: dict[tuple[int, int], tuple[float, bool]] = {}
    for i_v, j_v, d_v, pbc_v in zip(rows.tolist(), j_orig.tolist(), dists.tolist(), nonzero_shift.tolist()):
        key = (i_v, j_v) if i_v <= j_v else (j_v, i_v)
        prev = best.get(key)
        if prev is None or d_v < prev[0]:
            best[key] = (d_v, bool(pbc_v))

    out_i = np.array([k[0] for k in best.keys()], dtype=np.int64)
    out_j = np.array([k[1] for k in best.keys()], dtype=np.int64)
    out_d = np.array([v[0] for v in best.values()], dtype=np.float64)
    out_pbc = np.array([v[1] for v in best.values()], dtype=bool)
    return out_i, out_j, out_d, out_pbc


def diagnose_structure(
    neutral: dict[str, Any],
    *,
    clash_ratio: float = 0.65,
    min_vacuum_a: float = 10.0,
    floating_cutoff_a: float = 3.5,
    force_spike_ev_a: float = 5.0,
    max_issues: int = 8,
) -> dict[str, Any]:
    """Run deterministic PBC-aware physical diagnostics on a neutral structure dict.

    Returns a compact, JSON-serializable summary (~100-150 tokens for typical structures)
    with ``status`` (``"ok" | "warn" | "error"``), ``system_class``, ``issues``, and
    compact geometry context.
    """
    from atmos_studio.viewport3d import atom_label, compute_cell_parameters

    symbols = [str(s) for s in neutral.get("symbols", [])]
    try:
        raw_pos = np.asarray(neutral.get("positions", []), dtype=np.float64)
    except (ValueError, TypeError):
        raw_pos = np.empty((0, 3), dtype=np.float64)
    if raw_pos.size == 0:
        pos = np.zeros((0, 3), dtype=np.float64)
    elif raw_pos.ndim == 2 and raw_pos.shape[1] == 3:
        pos = raw_pos
    else:
        return {
            "status": "error",
            "system_class": "molecule",
            "n_atoms": 0,
            "formula": "",
            "counts": {"error": 1, "warn": 0},
            "issues": [
                {
                    "code": "NON_FINITE_COORD",
                    "severity": "error",
                    "atoms": [],
                    "labels": [],
                    "fix_hint": f"Malformed positions array shape {tuple(raw_pos.shape)}; expected (N, 3).",
                }
            ],
            "geometry": {},
        }
    n = min(len(symbols), len(pos))
    symbols = symbols[:n]
    pos = pos[:n]

    counts_el = dict(Counter(symbols))
    formula = "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in counts_el.items())

    issues: list[dict[str, Any]] = []

    def _add_issue(
        code: str,
        severity: str,
        atoms: list[int],
        value: float | None,
        unit: str,
        threshold: float | None,
        fix_hint: str,
        **extra: Any,
    ) -> None:
        item: dict[str, Any] = {
            "code": code,
            "severity": severity,
            "atoms": [int(a) for a in atoms],
            "labels": [atom_label(int(a), symbols[int(a)]) for a in atoms if 0 <= int(a) < n],
            "fix_hint": fix_hint,
        }
        if value is not None:
            item["value"] = round(float(value), 3)
        if unit:
            item["unit"] = unit
        if threshold is not None:
            item["threshold"] = round(float(threshold), 3)
        item.update(extra)
        issues.append(item)

    # 1. Non-finite coordinates / cell
    non_finite_atoms = [int(i) for i in range(n) if not np.all(np.isfinite(pos[i]))] if n > 0 else []
    if non_finite_atoms:
        _add_issue(
            "NON_FINITE_COORD",
            "error",
            non_finite_atoms[:4],
            float(len(non_finite_atoms)),
            "atoms",
            0.0,
            f"Replace NaN/Inf coordinates on {len(non_finite_atoms)} atom(s).",
        )

    # 2. Cell validity & skew
    cell, pbc, has_valid_cell, det_abs, heights = _cell_info(neutral)
    if bool(neutral.get("has_cell", False)):
        if not has_valid_cell or det_abs < 1e-3:
            _add_issue(
                "CELL_DEGENERATE",
                "error",
                [],
                det_abs,
                "A^3",
                1e-3,
                "Unit cell volume is zero or non-finite; provide valid 3x3 lattice vectors.",
            )
        elif cell is not None:
            _la, _lb, _lc, al, be, ga = compute_cell_parameters(cell)
            min_ang = min(al, be, ga)
            max_ang = max(al, be, ga)
            if min_ang < 30.0 or max_ang > 150.0:
                _add_issue(
                    "CELL_DISTORTED",
                    "warn",
                    [],
                    min_ang if min_ang < 30.0 else max_ang,
                    "deg",
                    30.0 if min_ang < 30.0 else 150.0,
                    f"Extreme cell angle ({al:.1f}, {be:.1f}, {ga:.1f} deg); verify lattice vectors.",
                )

    # Bail early on coordinate-based checks if coordinates are empty or non-finite
    if n == 0 or non_finite_atoms:
        status = "error" if any(it["severity"] == "error" for it in issues) else "ok"
        return {
            "status": status,
            "system_class": "molecule",
            "n_atoms": n,
            "formula": formula,
            "counts": {
                "error": sum(1 for it in issues if it["severity"] == "error"),
                "warn": sum(1 for it in issues if it["severity"] == "warn"),
            },
            "issues": issues[:max_issues],
            "geometry": {},
        }

    axis_gaps = _compute_axis_vacuum_gaps(pos, cell, has_valid_cell, heights, pbc=pbc)
    sys_class = classify_system(neutral, _axis_gaps=axis_gaps)
    vac_axes = [g["axis"] for g in axis_gaps if g.get("is_vacuum")]

    # 3. Vacuum thickness check (strictly for 2D periodic slabs with PBC enabled on the vacuum axis)
    vacuum_info: dict[str, Any] | None = None
    slab_wraps_z: bool | None = None
    if len(vac_axes) == 1:
        vac_ax0 = vac_axes[0]
        g_vac = axis_gaps[vac_ax0]
        axis_name = ("a", "b", "c")[vac_ax0]
        if bool(pbc[vac_ax0]):
            vacuum_info = {
                "axis": axis_name,
                "gap_A": g_vac["gap_A"],
                "height_A": g_vac["height_A"],
                "periodic": True,
            }
            center, wraps = _vacuum_center(g_vac, cell, neutral.get("origin"))
            slab_center = (center + 0.5) % 1.0
            vacuum_info["center_frac"] = round(center, 4)
            vacuum_info["slab_center_frac"] = round(slab_center, 4)
            slab_wraps_z = wraps if vac_ax0 == 2 else None
            if wraps and vac_ax0 == 2:
                _add_issue(
                    "SLAB_WRAPS_PBC",
                    "warn",
                    [],
                    center,
                    "frac",
                    None,
                    f"Slab crosses the cell face along c, so mean(z) is not its center. The vacuum is centered at "
                    f"{center:.3f} and the slab at {slab_center:.3f} (use the slab value for VASP DIPOL), or recenter.",
                )
            if float(g_vac["gap_A"]) < float(min_vacuum_a):
                _add_issue(
                    "VACUUM_THIN",
                    "warn",
                    [],
                    float(g_vac["gap_A"]),
                    "A",
                    float(min_vacuum_a),
                    f"Increase {axis_name}-axis vacuum from {g_vac['gap_A']:.2f} A to >= {min_vacuum_a:.1f} A.",
                    axis=axis_name,
                )

    # 4. Pairwise PBC checks: CLASH, FLOATING_ATOM, WRAP_SPLIT
    r_cov = _covalent_radii_array(symbols)
    max_clash_cut = float(clash_ratio) * (2.0 * float(np.max(r_cov)))
    max_bond_cut = 1.25 * (2.0 * float(np.max(r_cov)))
    search_cut = max(float(floating_cutoff_a), max_clash_cut, max_bond_cut)

    pi, pj, pd, ppbc = _find_periodic_pairs(pos, cell, pbc, has_valid_cell, heights, search_cut)

    # 4a. Clashes (sorted by severity = d / threshold ascending)
    clash_cands: list[tuple[float, int, int, float, float, bool]] = []
    if len(pi) > 0:
        thresh_arr = float(clash_ratio) * (r_cov[pi] + r_cov[pj])
        clash_mask = pd < thresh_arr
        for idx_hit in np.flatnonzero(clash_mask):
            i_v = int(pi[idx_hit])
            j_v = int(pj[idx_hit])
            d_v = float(pd[idx_hit])
            th_v = float(thresh_arr[idx_hit])
            is_pbc = bool(ppbc[idx_hit])
            clash_cands.append((d_v / max(th_v, 1e-6), i_v, j_v, d_v, th_v, is_pbc))
    clash_cands.sort(key=lambda t: t[0])
    for _ratio, i_v, j_v, d_v, th_v, is_pbc in clash_cands[:4]:
        lbl_i = atom_label(i_v, symbols[i_v])
        lbl_j = atom_label(j_v, symbols[j_v])
        scope = " across PBC" if is_pbc else ""
        _add_issue(
            "CLASH",
            "error",
            [i_v, j_v] if i_v != j_v else [i_v],
            d_v,
            "A",
            th_v,
            f"Separate {lbl_i}-{lbl_j}{scope} (d={d_v:.2f} A < {th_v:.2f} A).",
            across_pbc=is_pbc,
        )

    # 4a'. Non-bonded H-H contacts shorter than physical; pairs already reported as CLASH are left out
    h_contacts = [c for c in _short_hh_contacts(symbols, pi, pj, pd, r_cov) if c[0] >= float(clash_ratio) * 2.0 * float(r_cov[c[1]])]
    if h_contacts:
        d_hh, i_v, j_v = h_contacts[0]
        limit = _HH_ERROR_A if d_hh < _HH_ERROR_A else _HH_WARN_A
        _add_issue(
            "HH_CONTACT",
            "error" if d_hh < _HH_ERROR_A else "warn",
            [i_v, j_v],
            d_hh,
            "A",
            limit,
            f"Non-bonded H-H contact {atom_label(i_v, 'H')}-{atom_label(j_v, 'H')} is {d_hh:.2f} A (< {limit:.1f} A); "
            f"relax or repack ({len(h_contacts)} such pair(s)).",
            pair_count=len(h_contacts),
        )

    # 4a''. Over-coordinated non-metal atoms (deg(C) > 4 or carbon-bonded deg(H) > 1, e.g. ring piercing)
    overcoord = _overcoordinated_nonmetals(symbols, pi, pj, pd, r_cov)
    if overcoord:
        deg0, i0, lim0 = overcoord[0]
        top_atoms = [it[1] for it in overcoord[:4]]
        _add_issue(
            "OVERCOORDINATION",
            "error",
            top_atoms,
            float(deg0),
            "bonds",
            float(lim0),
            f"Over-coordinated non-metal {atom_label(i0, symbols[i0])} has {deg0} covalent neighbors (max {lim0}); "
            f"likely non-bonded overlap or ring piercing ({len(overcoord)} atom(s)).",
            atom_count=len(overcoord),
        )

    # 4b. Floating / isolated atoms (nearest neighbor > floating_cutoff_a)
    if n >= 2:
        nn_dist = np.full(n, np.inf, dtype=np.float64)
        for i_v, j_v, d_v in zip(pi.tolist(), pj.tolist(), pd.tolist()):
            if i_v == j_v:
                continue
            if d_v < nn_dist[i_v]:
                nn_dist[i_v] = d_v
            if d_v < nn_dist[j_v]:
                nn_dist[j_v] = d_v
        floating = [int(i) for i in range(n) if nn_dist[i] > float(floating_cutoff_a)]
        if floating:
            # Exact nearest periodic image distance for worst floating atom (triclinic-safe)
            worst_i = floating[0]
            min_d = float("inf")
            if has_valid_cell and cell is not None and bool(np.any(pbc)):
                inv_c = np.linalg.inv(cell)
                frac_w = pos @ inv_c
                for k in range(3):
                    if pbc[k]:
                        frac_w[:, k] = np.mod(frac_w[:, k], 1.0)
                w_pos = frac_w @ cell
                others = np.delete(w_pos, worst_i, axis=0)
                p0 = w_pos[worst_i]
                ranges = [range(-1, 2) if pbc[k] else range(0, 1) for k in range(3)]
                for sx in ranges[0]:
                    for sy in ranges[1]:
                        for sz in ranges[2]:
                            shift = sx * cell[0] + sy * cell[1] + sz * cell[2]
                            ds = np.linalg.norm((others + shift) - p0, axis=1)
                            d_cur = float(np.min(ds))
                            if d_cur < min_d:
                                min_d = d_cur
            else:
                diffs = pos - pos[worst_i]
                ds = np.linalg.norm(diffs, axis=1)
                ds[worst_i] = np.inf
                min_d = float(np.min(ds))
            lbls = ", ".join(atom_label(i, symbols[i]) for i in floating[:3])
            _add_issue(
                "FLOATING_ATOM",
                "warn",
                floating[:4],
                min_d if math.isfinite(min_d) else None,
                "A",
                float(floating_cutoff_a),
                f"Check isolated atom(s) {lbls} (nearest neighbor {min_d:.2f} A > {floating_cutoff_a:.1f} A).",
            )

    # 4c. Wrap-split molecules across periodic boundary
    # Fires only when a non-metal covalent bond crosses a periodic seam with raw_dist > 0.5*L
    # AND either crosses a vacuum axis or occurs in a discrete molecule/slab-adsorbate system.
    if has_valid_cell and cell is not None and bool(np.any(pbc)) and len(pi) > 0:
        min_pbc_h = min((float(heights[k]) for k in range(3) if pbc[k] and heights[k] > 1e-6), default=0.0)
        inv_cell = np.linalg.inv(cell)
        frac_raw = pos @ inv_cell
        split_pairs: list[tuple[int, int, float, float]] = []
        for i_v, j_v, d_v in zip(pi.tolist(), pj.tolist(), pd.tolist()):
            if i_v == j_v:
                continue
            if symbols[i_v] in METAL_ELEMENTS or symbols[j_v] in METAL_ELEMENTS:
                continue
            bond_lim = 1.25 * (float(r_cov[i_v]) + float(r_cov[j_v]))
            if d_v > bond_lim or d_v > 2.2:
                continue
            raw_d = float(np.linalg.norm(pos[j_v] - pos[i_v]))
            if raw_d <= max(d_v + 1.5, 0.5 * min_pbc_h):
                continue
            # Determine which periodic axes were crossed
            df = np.abs(frac_raw[j_v] - frac_raw[i_v])
            crossed_axes = [k for k in range(3) if pbc[k] and df[k] > 0.5]
            crosses_vac = any(k in vac_axes for k in crossed_axes)
            if crosses_vac or sys_class in ("molecule", "slab_adsorbate"):
                split_pairs.append((i_v, j_v, raw_d, d_v))
        if split_pairs:
            i0, j0, raw_d0, mic_d0 = split_pairs[0]
            lbl_pair = f"{atom_label(i0, symbols[i0])}-{atom_label(j0, symbols[j0])}"
            _add_issue(
                "WRAP_SPLIT",
                "warn",
                [i0, j0],
                raw_d0,
                "A",
                mic_d0,
                f"Molecule bond {lbl_pair} is split across PBC (raw={raw_d0:.2f} A, MIC={mic_d0:.2f} A); unwrap or recenter.",
                mic_distance_A=round(mic_d0, 3),
                pair_count=len(split_pairs),
            )

    # 5. Buried adsorbate check (strictly for metal slabs with a small non-metal adsorbate)
    geom = summarize_structure_geometry(symbols, pos, cell if has_valid_cell else None, pbc=pbc, pairs=(pi, pj, pd))
    if sys_class == "slab_adsorbate":
        metal_idx = [i for i in range(n) if symbols[i] in METAL_ELEMENTS]
        nonmetal_idx = [i for i in range(n) if symbols[i] not in METAL_ELEMENTS]
        non_pbc_axes = [ax for ax in range(3) if has_valid_cell and not bool(pbc[ax])]
        vac_ax = vac_axes[0] if vac_axes else (non_pbc_axes[0] if len(non_pbc_axes) == 1 else 2)
        if has_valid_cell and cell is not None:
            normal = np.cross(cell[(vac_ax + 1) % 3], cell[(vac_ax + 2) % 3])
            n_norm = float(np.linalg.norm(normal))
            normal = (normal / n_norm) if n_norm > 1e-9 else np.array([0.0, 0.0, 1.0])
            if normal[vac_ax] < 0:
                normal = -normal
            proj = pos @ normal
        else:
            proj = pos[:, 2]
        m_proj = proj[metal_idx]
        m_min, m_max = float(np.min(m_proj)), float(np.max(m_proj))
        if (m_max - m_min) > 1.5:
            buried = [int(i) for i in nonmetal_idx if (m_min + 0.3) <= float(proj[i]) <= (m_max - 0.5)]
            if buried:
                depth = m_max - float(np.min(proj[buried]))
                lbls = ", ".join(atom_label(i, symbols[i]) for i in buried[:3])
                _add_issue(
                    "ADSORBATE_BURIED",
                    "warn",
                    buried[:4],
                    depth,
                    "A",
                    0.5,
                    f"Non-metal atom(s) {lbls} lie {depth:.2f} A below top metal surface; verify subsurface vs adsorbate placement.",
                )

    # 6. Force spike check (if force vectors are present)
    raw_forces = None
    vecs = neutral.get("vectors")
    if isinstance(vecs, dict) and vecs.get("forces") is not None:
        raw_forces = vecs.get("forces")
    elif neutral.get("forces") is not None:
        raw_forces = neutral.get("forces")
    if raw_forces is not None:
        f_arr = np.asarray(raw_forces, dtype=np.float64)
        if f_arr.ndim == 2 and f_arr.shape[1] == 3 and len(f_arr) >= n:
            f_arr = f_arr[:n]
            if np.all(np.isfinite(f_arr)):
                f_mag = np.linalg.norm(f_arr, axis=1)
                spike_idx = np.flatnonzero(f_mag > float(force_spike_ev_a))
                if len(spike_idx) > 0:
                    order = spike_idx[np.argsort(-f_mag[spike_idx])]
                    top_atoms = [int(i) for i in order[:4]]
                    max_f = float(f_mag[top_atoms[0]])
                    _add_issue(
                        "FORCE_SPIKE",
                        "warn",
                        top_atoms,
                        max_f,
                        "eV/A",
                        float(force_spike_ev_a),
                        f"Max atomic force {max_f:.2f} eV/A on {atom_label(top_atoms[0], symbols[top_atoms[0]])} exceeds {force_spike_ev_a:.1f} eV/A.",
                        spike_count=int(len(spike_idx)),
                    )

    # Sort issues: errors first, then warnings
    sev_rank = {"error": 0, "warn": 1}
    issues.sort(key=lambda it: sev_rank.get(str(it.get("severity")), 2))

    n_err = sum(1 for it in issues if it.get("severity") == "error")
    n_warn = sum(1 for it in issues if it.get("severity") == "warn")
    status = "error" if n_err > 0 else ("warn" if n_warn > 0 else "ok")

    # Compact geometry subset (keep token footprint tight)
    compact_geom: dict[str, Any] = {key: geom[key] for key in _COMPACT_GEOMETRY_KEYS if key in geom}
    if vacuum_info is not None:
        compact_geom["vacuum"] = vacuum_info
    if slab_wraps_z is not None:
        compact_geom["slab_wraps_pbc_z"] = slab_wraps_z

    return {
        "status": status,
        "system_class": sys_class,
        "n_atoms": n,
        "formula": formula,
        "counts": {"error": n_err, "warn": n_warn},
        "issues": issues[:max_issues],
        "geometry": compact_geom,
    }
