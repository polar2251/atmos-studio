"""UI-agnostic selection math, focus/alpha computations, and geometry measurements."""

from __future__ import annotations

import math
import sys
from typing import Any, Sequence

import numpy as np

from atmos_studio.elements import METAL_ELEMENTS


def compute_atom_alphas(
    n_atoms: int,
    selected: set[int],
    opacity: float,
    invert: bool,
) -> list[float]:
    """Compute per-atom alpha values from selection set, opacity slider, and invert flag."""
    if n_atoms <= 0:
        return []
    if not selected:
        return [1.0] * n_atoms
    op = max(0.0, min(1.0, float(opacity)))
    if invert:
        return [1.0 if i in selected else op for i in range(n_atoms)]
    return [op if i in selected else 1.0 for i in range(n_atoms)]


def compute_atom_radius_scales(
    n_atoms: int,
    selected: set[int],
    sel_scale: float = 1.0,
    unsel_scale: float = 1.0,
) -> list[float]:
    """Compute per-atom radius multipliers distinguishing focal and background atoms."""
    if n_atoms <= 0:
        return []
    if not selected:
        return [1.0] * n_atoms
    return [float(sel_scale) if i in selected else float(unsel_scale) for i in range(n_atoms)]


def find_neighbor_atoms(
    positions: Any,
    seed_indices: set[int],
    cutoff_a: float = 3.0,
) -> set[int]:
    """Return all atom indices within ``cutoff_a`` Angstroms of any seed atom (inclusive)."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = len(pos)
    valid_seeds = sorted(i for i in seed_indices if 0 <= i < n)
    if not valid_seeds or n == 0:
        return set(valid_seeds)
    cutoff = max(0.1, float(cutoff_a))
    r_cut = cutoff + 1e-6
    seed_pts = pos[valid_seeds]
    hits: set[int] = set(valid_seeds)
    if n * len(valid_seeds) <= 250_000:
        diff = pos[:, None, :] - seed_pts[None, :, :]
        dists = np.linalg.norm(diff, axis=2)
        within = np.any(dists <= r_cut, axis=1)
        hits.update(np.flatnonzero(within).tolist())
        return hits
    try:
        from scipy.spatial import cKDTree

        tree = cKDTree(pos)
        for idxs in tree.query_ball_point(seed_pts, r=r_cut):
            hits.update(int(j) for j in idxs)
        return hits
    except ImportError:
        for start in range(0, len(seed_pts), 64):
            chunk = seed_pts[start : start + 64]
            diff = pos[:, None, :] - chunk[None, :, :]
            dists = np.linalg.norm(diff, axis=2)
            within = np.any(dists <= r_cut, axis=1)
            hits.update(np.flatnonzero(within).tolist())
        return hits


def auto_detect_adsorbate_indices(symbols: list[str], positions: Any) -> set[int]:
    """Heuristically identify surface/adsorbate atoms (non-metals above metal slab, or top 22% Z)."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = min(len(symbols), len(pos))
    if n == 0:
        return set()
    metal_idx = [i for i in range(n) if symbols[i] in METAL_ELEMENTS]
    nonmetal_idx = [i for i in range(n) if symbols[i] not in METAL_ELEMENTS]
    if metal_idx and nonmetal_idx:
        z_med_metal = float(np.median(pos[metal_idx, 2]))
        above = {i for i in nonmetal_idx if float(pos[i, 2]) >= z_med_metal - 0.5}
        return above if above else set(nonmetal_idx)
    zs = pos[:n, 2]
    z_min, z_max = float(np.min(zs)), float(np.max(zs))
    if z_max - z_min < 1e-3:
        return {0}
    thresh = z_max - 0.22 * (z_max - z_min)
    top = {i for i in range(n) if float(zs[i]) >= thresh - 1e-6}
    return top if top else {int(np.argmax(zs))}


def compute_adsorbate_spotlight_alphas(
    symbols: list[str],
    positions: Any,
    focal_indices: set[int] | None = None,
    shell_cutoff_a: float = 3.2,
) -> tuple[set[int], list[float]]:
    """Compute focal spotlight + first coordination shell + Z-faded substrate alphas."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = min(len(symbols), len(pos))
    if n == 0:
        return set(), []
    focal = (
        {i for i in focal_indices if 0 <= i < n}
        if focal_indices
        else auto_detect_adsorbate_indices(symbols, pos)
    )
    if not focal:
        return set(), [1.0] * n
    shell = find_neighbor_atoms(pos[:n], focal, shell_cutoff_a) - focal
    zs = pos[:n, 2]
    z_min, z_max = float(np.min(zs)), float(np.max(zs))
    z_span = max(1e-3, z_max - z_min)

    alphas: list[float] = []
    for i in range(n):
        if i in focal:
            alphas.append(1.0)
        elif i in shell:
            alphas.append(0.85)
        else:
            z_norm = max(0.0, min(1.0, (float(zs[i]) - z_min) / z_span))
            alphas.append(round(0.15 + 0.28 * z_norm, 3))
    return focal, alphas


def compute_depth_fade_alphas(
    positions: Any,
    min_alpha: float = 0.18,
    max_alpha: float = 1.0,
) -> list[float]:
    """Compute smooth bottom-to-top Z-height opacity gradient across all atoms."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = len(pos)
    if n == 0:
        return []
    zs = pos[:, 2]
    z_min, z_max = float(np.min(zs)), float(np.max(zs))
    span = z_max - z_min
    if span < 1e-6:
        return [float(max_alpha)] * n
    return [
        round(min_alpha + (max_alpha - min_alpha) * max(0.0, min(1.0, (float(z) - z_min) / span)), 3)
        for z in zs
    ]


def compute_selection_measurement(
    symbols: list[str],
    positions: Any,
    selected_order: list[int],
    reference_positions: Any = None,
    cell_vecs: Any = None,
    pbc: Any = None,
) -> str:
    """Compute live coordinates, bond distance, angle, dihedral, or Δr from reference (PBC-aware)."""
    n = min(len(symbols), len(positions))
    order: list[int] = []
    seen: set[int] = set()
    for idx in selected_order:
        if 0 <= idx < n and idx not in seen:
            seen.add(idx)
            order.append(idx)

    count = len(order)
    if count == 0:
        return "Click 1–4 atoms for coords / distance / angle / dihedral"

    from atmos_studio.viewport3d import atom_label, minimum_image_vector

    pos = np.asarray(positions, dtype=np.float64)
    labels = [atom_label(i, symbols[i]) for i in order]

    if count == 1:
        x, y, z = pos[order[0]]
        txt = f"{labels[0]}: ({x:.3f}, {y:.3f}, {z:.3f}) Å"
        if reference_positions is not None and order[0] < len(reference_positions):
            ref_p = np.asarray(reference_positions[order[0]], dtype=np.float64)
            delta = minimum_image_vector(ref_p, pos[order[0]], cell_vecs, pbc)
            dr = float(np.linalg.norm(delta))
            txt += f"  |  Δr {dr:.3f} Å (Δz {delta[2]:+.3f})"
        return txt

    if count == 2:
        delta = minimum_image_vector(pos[order[0]], pos[order[1]], cell_vecs, pbc)
        dist = float(np.linalg.norm(delta))
        dz = abs(float(delta[2]))
        return f"Dist {labels[0]}–{labels[1]}: {dist:.3f} Å  (Δz {dz:.3f} Å)"

    if count == 3:
        v1 = minimum_image_vector(pos[order[1]], pos[order[0]], cell_vecs, pbc)
        v2 = minimum_image_vector(pos[order[1]], pos[order[2]], cell_vecs, pbc)
        d1 = float(np.linalg.norm(v1))
        d2 = float(np.linalg.norm(v2))
        if d1 < 1e-9 or d2 < 1e-9:
            return f"Angle {labels[0]}–{labels[1]}–{labels[2]}: undefined (coincident atoms)"
        cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (d1 * d2))))
        ang = math.degrees(math.acos(cos_a))
        return f"Angle {labels[0]}–{labels[1]}–{labels[2]}: {ang:.2f}°  ({d1:.3f}, {d2:.3f} Å)"

    if count == 4:
        p0, p1, p2, p3 = pos[order[0]], pos[order[1]], pos[order[2]], pos[order[3]]
        b0 = minimum_image_vector(p1, p0, cell_vecs, pbc)
        b1 = minimum_image_vector(p1, p2, cell_vecs, pbc)
        b2 = minimum_image_vector(p2, p3, cell_vecs, pbc)
        b1_norm = float(np.linalg.norm(b1))
        if b1_norm < 1e-9:
            return f"Dihedral {labels[0]}–{labels[1]}–{labels[2]}–{labels[3]}: undefined"
        b1_u = b1 / b1_norm
        v = b0 - np.dot(b0, b1_u) * b1_u
        w = b2 - np.dot(b2, b1_u) * b1_u
        if float(np.linalg.norm(v)) < 1e-9 or float(np.linalg.norm(w)) < 1e-9:
            return f"Dihedral {labels[0]}–{labels[1]}–{labels[2]}–{labels[3]}: collinear"
        x_val = float(np.dot(v, w))
        y_val = float(np.dot(np.cross(b1_u, v), w))
        dih = math.degrees(math.atan2(y_val, x_val))
        return f"Dihedral {labels[0]}–{labels[1]}–{labels[2]}–{labels[3]}: {dih:.2f}°"

    return f"{count} atoms selected (select 1–4 atoms to measure geometry)"


def _build_pbc_query_context(cell: Any, r_max: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Precompute reduced cell basis, inverse basis, and periodic lattice shifts once."""
    if cell is None:
        return None
    cv = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(cv)) or abs(float(np.linalg.det(cv))) <= 1e-6:
        return None
    from atmos_studio.core.pbc import reduce_basis

    basis = reduce_basis(cv)
    try:
        inv_basis = np.linalg.inv(basis)
        gram = basis @ basis.T
        ginv = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        return None
    spacings = [1.0 / max(math.sqrt(max(float(ginv[k, k]), 1e-18)), 1e-9) for k in range(3)]
    ranges: list[tuple[int, ...]] = []
    for sp in spacings:
        n_max = max(1, min(6, int(math.ceil(float(r_max) / sp)) + (1 if float(r_max) > 0.5 * sp else 0)))
        ranges.append(tuple(range(-n_max, n_max + 1)))
    import itertools

    shifts = np.array(list(itertools.product(*ranges)), dtype=np.float64) @ basis
    return cv, basis, inv_basis, shifts


def _nearest_substrate_distances(
    ads_pos: np.ndarray,
    sub_pos: np.ndarray,
    sub_orig_idx: np.ndarray,
    pbc_ctx: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    r_cut: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(best_dist, best_sub_orig_idx)`` within ``r_cut`` for each row of ``ads_pos``."""
    m_ads = len(ads_pos)
    best_d = np.full(m_ads, np.inf, dtype=np.float64)
    best_si = np.full(m_ads, -1, dtype=np.int64)
    if m_ads == 0 or len(sub_pos) == 0:
        return best_d, best_si

    pad = float(r_cut) + 1e-6
    if pbc_ctx is not None:
        _cv, basis, inv_basis, shifts = pbc_ctx
        ads_w = ((ads_pos @ inv_basis) % 1.0) @ basis
        sub_w = ((sub_pos @ inv_basis) % 1.0) @ basis
        lo = np.min(ads_w, axis=0) - pad
        hi = np.max(ads_w, axis=0) + pad
        pts_parts: list[np.ndarray] = []
        idx_parts: list[np.ndarray] = []
        for s in shifts:
            cand = sub_w + s
            mask = np.all((cand >= lo) & (cand <= hi), axis=1)
            if np.any(mask):
                pts_parts.append(cand[mask])
                idx_parts.append(sub_orig_idx[mask])
        if not pts_parts:
            return best_d, best_si
        sub_pts = np.vstack(pts_parts) if len(pts_parts) > 1 else pts_parts[0]
        sub_map = np.concatenate(idx_parts) if len(idx_parts) > 1 else idx_parts[0]
    else:
        ads_w = ads_pos
        sub_pts = sub_pos
        sub_map = sub_orig_idx

    use_kdtree = ("scipy.spatial" in sys.modules) or (m_ads * len(sub_pts) > 1_000_000)
    if use_kdtree:
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(sub_pts)
            dists, nn = tree.query(ads_w, k=1, distance_upper_bound=pad)
            valid = np.isfinite(dists) & (dists <= float(r_cut) + 1e-9) & (nn < len(sub_map))
            best_d[valid] = dists[valid]
            best_si[valid] = sub_map[nn[valid]]
            return best_d, best_si
        except ImportError:
            pass

    r_cut_sq = pad * pad
    for start in range(0, m_ads, 64):
        chunk = ads_w[start : start + 64]
        diff = chunk[:, None, :] - sub_pts[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        j_min = np.argmin(d2, axis=1)
        d2_min = d2[np.arange(len(chunk)), j_min]
        ok = d2_min <= r_cut_sq
        if np.any(ok):
            d_ok = np.sqrt(d2_min[ok])
            within = d_ok <= float(r_cut) + 1e-9
            if np.any(within):
                rows = np.flatnonzero(ok)[within] + start
                best_d[rows] = d_ok[within]
                best_si[rows] = sub_map[j_min[ok][within]]
    return best_d, best_si


def _find_intra_bonds(
    ads_pos: np.ndarray,
    pbc_ctx: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    r_min: float = 0.2,
    r_max: float = 2.1,
) -> dict[tuple[int, int], float]:
    """Find shortest periodic bond distances ``{(i, j): d}`` (``i < j``) within ``[r_min, r_max]``."""
    m = len(ads_pos)
    pairs: dict[tuple[int, int], float] = {}
    if m < 2:
        return pairs

    pad = float(r_max) + 1e-6
    if pbc_ctx is not None:
        _cv, basis, inv_basis, shifts = pbc_ctx
        pts = ((ads_pos @ inv_basis) % 1.0) @ basis
    else:
        pts = ads_pos
        shifts = np.zeros((1, 3), dtype=np.float64)

    lo = np.min(pts, axis=0) - pad
    hi = np.max(pts, axis=0) + pad

    use_kdtree = ("scipy.spatial" in sys.modules) or (m * m > 1_000_000)
    if use_kdtree:
        try:
            from scipy.spatial import cKDTree

            tree0 = cKDTree(pts)
            # Zero-shift intra-cell pairs
            for i, j in tree0.query_pairs(r=pad):
                d = float(np.linalg.norm(pts[j] - pts[i]))
                if r_min <= d <= r_max:
                    key = (i, j) if i < j else (j, i)
                    prev = pairs.get(key)
                    if prev is None or d < prev:
                        pairs[key] = d
            if pbc_ctx is not None:
                for s in shifts:
                    if float(np.dot(s, s)) < 1e-12:
                        continue
                    # Keep one half of +/-s symmetry by lexicographic sign of s
                    nz = next((c for c in s if abs(c) > 1e-9), 0.0)
                    if nz <= 0.0:
                        continue
                    shifted = pts + s
                    mask = np.all((shifted >= lo) & (shifted <= hi), axis=1)
                    if not np.any(mask):
                        continue
                    loc_map = np.flatnonzero(mask)
                    tree_s = cKDTree(shifted[mask])
                    hits = tree0.query_ball_tree(tree_s, r=pad)
                    for i, js in enumerate(hits):
                        if not js:
                            continue
                        pi = pts[i]
                        for jl in js:
                            j = int(loc_map[jl])
                            if i == j:
                                continue
                            d = float(np.linalg.norm((pts[j] + s) - pi))
                            if r_min <= d <= r_max:
                                key = (i, j) if i < j else (j, i)
                                prev = pairs.get(key)
                                if prev is None or d < prev:
                                    pairs[key] = d
            return pairs
        except ImportError:
            pass

    r2_min = r_min * r_min
    r2_max = r_max * r_max
    for s in shifts:
        is_zero = float(np.dot(s, s)) < 1e-12
        if not is_zero:
            nz = next((c for c in s if abs(c) > 1e-9), 0.0)
            if nz <= 0.0:
                continue
        shifted = pts if is_zero else (pts + s)
        mask = np.all((shifted >= lo) & (shifted <= hi), axis=1)
        if not np.any(mask):
            continue
        loc_map = np.flatnonzero(mask)
        s_pts = shifted[mask]
        for start in range(0, m, 64):
            chunk = pts[start : start + 64]
            diff = chunk[:, None, :] - s_pts[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            ii, jj = np.nonzero((d2 >= r2_min) & (d2 <= r2_max))
            for r_i, c_j in zip(ii.tolist(), jj.tolist()):
                i = start + r_i
                j = int(loc_map[c_j])
                if i == j:
                    continue
                d = float(math.sqrt(float(d2[r_i, c_j])))
                key = (i, j) if i < j else (j, i)
                prev = pairs.get(key)
                if prev is None or d < prev:
                    pairs[key] = d
    return pairs


def summarize_structure_geometry(
    symbols: list[str],
    positions: Any,
    cell: Any = None,
    *,
    pbc: Sequence[bool] = (True, True, True),
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute compact adsorbate/substrate distances and bond tilt geometry for AI context.

    ``pairs`` optionally reuses ``(i, j, distance)`` contacts that already cover covalent bond lengths.
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = min(len(symbols), len(pos))
    if n == 0:
        return {}
    zs = pos[:n, 2]
    out: dict[str, Any] = {
        "z_range": [round(float(np.min(zs)), 3), round(float(np.max(zs)), 3)],
    }

    metal_idx = [i for i in range(n) if str(symbols[i]) in METAL_ELEMENTS]
    nonmetal_idx = [i for i in range(n) if str(symbols[i]) not in METAL_ELEMENTS]
    if not (metal_idx and nonmetal_idx) or not np.all(np.isfinite(pos[:n])):
        return out

    from atmos_studio.core.adsorbates import (
        adsorbate_index_fields,
        detect_confined_sandwich,
        extended_slabs,
        partition_adsorbates,
        surface_top_z,
    )

    syms = [str(s) for s in symbols[:n]]
    part = partition_adsorbates(syms, pos[:n], cell=cell, pbc=pbc, pairs=pairs)
    assert part is not None  # both metals and nonmetals are present
    sandwich = detect_confined_sandwich(part, pos[:n], cell, pbc)
    # On a bare metal slab every nonmetal is foreign, so height and surface contact pick out the adsorbate.
    by_height = part.metallic and sandwich is None
    ads_cand = auto_detect_adsorbate_indices(syms, pos[:n]) if by_height else set(part.adsorbates.tolist())
    if len(ads_cand) < n:
        from atmos_studio.viewport3d import atom_label

        ads_cand_sorted = sorted(ads_cand)
        sub_sorted = np.array([i for i in range(n) if i not in ads_cand], dtype=np.int64)
        if sandwich is not None:
            out.update(sandwich)
            out["substrate_top_z"] = sandwich["bottom_slab_z_range"][1]
        else:
            walls = [] if by_height else extended_slabs(part, pos[:n], cell)
            surface = np.concatenate(walls) if walls else sub_sorted
            out["substrate_top_z"] = round(surface_top_z(pos[:n], surface, cell, pbc), 3)

        pbc_ctx = _build_pbc_query_context(cell, r_max=3.5)
        ads_pos = pos[ads_cand_sorted]
        sub_pos = pos[sub_sorted]

        best_d, best_si = _nearest_substrate_distances(ads_pos, sub_pos, sub_sorted, pbc_ctx, r_cut=3.5)
        intra_pairs = _find_intra_bonds(ads_pos, pbc_ctx, r_min=0.2, r_max=2.1)

        m_cand = len(ads_cand_sorted)
        adj: list[list[int]] = [[] for _ in range(m_cand)]
        for i_loc, j_loc in intra_pairs:
            adj[i_loc].append(j_loc)
            adj[j_loc].append(i_loc)

        # Restrict adsorbate set to surface-connected components so bulk solvent is excluded.
        proximal_local = [k for k in range(m_cand) if best_d[k] <= 3.5 and best_si[k] >= 0]
        keep_set_loc: set[int]
        if not by_height:
            keep_set_loc = set(range(m_cand))
        elif proximal_local:
            keep_set_loc = set(proximal_local)
            stack = list(proximal_local)
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in keep_set_loc:
                        keep_set_loc.add(nxt)
                        stack.append(nxt)
        elif m_cand <= 32:
            keep_set_loc = set(range(m_cand))
        else:
            # No contact within 3.5 A on a large system: keep lowest-Z connected component(s) near surface.
            seed = int(np.argmin(ads_pos[:, 2]))
            keep_set_loc = {seed}
            stack = [seed]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in keep_set_loc:
                        keep_set_loc.add(nxt)
                        stack.append(nxt)

        keep_loc_sorted = sorted(keep_set_loc)
        ads_sorted = [ads_cand_sorted[k] for k in keep_loc_sorted]
        out.update(adsorbate_index_fields(ads_sorted, syms))
        out["adsorbate_elements"] = sorted({str(symbols[i]) for i in ads_sorted})

        contact_cands = [
            (float(best_d[k]), int(ads_cand_sorted[k]), int(best_si[k]))
            for k in keep_loc_sorted
            if best_d[k] <= 3.5 and best_si[k] >= 0
        ]
        contact_cands.sort(key=lambda t: t[0])
        out["nearest_adsorbate_substrate_contacts"] = [
            {
                "adsorbate": atom_label(ai, symbols[ai]),
                "adsorbate_idx": ai,
                "substrate": atom_label(si, symbols[si]),
                "substrate_idx": si,
                "distance_A": round(d_val, 3),
            }
            for d_val, ai, si in contact_cands[:4]
        ]

        # Intra-adsorbate bonds sorted by shortest distance; compute MIC tilt only for the top 6
        raw_intra: list[tuple[float, int, int]] = []
        for (i_loc, j_loc), dist_ab in intra_pairs.items():
            if i_loc in keep_set_loc and j_loc in keep_set_loc:
                ia = ads_cand_sorted[i_loc]
                ib = ads_cand_sorted[j_loc]
                low_i, high_i = (ia, ib) if pos[ib, 2] >= pos[ia, 2] else (ib, ia)
                raw_intra.append((dist_ab, low_i, high_i))
        raw_intra.sort(key=lambda t: t[0])
        top_intra = raw_intra[:6]
        if top_intra:
            dvs = np.array([pos[hi] - pos[lo] for _d, lo, hi in top_intra], dtype=np.float64)
            if pbc_ctx is not None:
                from atmos_studio.core.pbc import mic

                dvs = mic(dvs, pbc_ctx[0], (True, True, True))
            out["adsorbate_internal_bonds"] = [
                {
                    "pair": f"{atom_label(i0, symbols[i0])}-{atom_label(i1, symbols[i1])}",
                    "indices": [int(i0), int(i1)],
                    "distance_A": round(d_ab, 3),
                    "tilt_from_z_deg": round(
                        float(math.degrees(math.acos(max(-1.0, min(1.0, float(dvs[idx, 2] / d_ab)))))),
                        2,
                    ),
                }
                for idx, (d_ab, i0, i1) in enumerate(top_intra)
            ]
        else:
            out["adsorbate_internal_bonds"] = []
    return out


def parse_cli_annotation_specs(
    measure_specs: Sequence[str] | None = None,
    tilt_specs: Sequence[str] | None = None,
    caption_specs: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Parse ``--measure``, ``--tilt``, and ``--caption`` CLI specs into annotation dicts.

    Formats:
    - ``--measure i,j[=label]`` (2 indices = distance, 3 = angle, 4 = dihedral)
    - ``--tilt i,j[:axis][=label]`` (2 indices relative to x/y/z axis, default z)
    - ``--caption i[,j,...]=Caption text[@pos][#RRGGBB]`` (text callout pinned to atom/centroid)
    """
    specs: list[dict[str, Any]] = []
    kind_by_len = {2: "distance", 3: "angle", 4: "dihedral"}

    for raw in measure_specs or ():
        txt = str(raw or "").strip()
        if not txt:
            continue
        label = ""
        if "=" in txt:
            txt, label = txt.split("=", 1)
            txt = txt.strip()
            label = label.strip()
        try:
            indices = [int(tok.strip()) for tok in txt.split(",") if tok.strip()]
        except ValueError:
            continue
        kind = kind_by_len.get(len(indices))
        if not kind:
            continue
        entry: dict[str, Any] = {"type": kind, "indices": indices}
        if label:
            entry["label"] = label
        specs.append(entry)

    for raw in tilt_specs or ():
        txt = str(raw or "").strip()
        if not txt:
            continue
        label = ""
        if "=" in txt:
            txt, label = txt.split("=", 1)
            txt = txt.strip()
            label = label.strip()
        axis = "z"
        if ":" in txt:
            txt, axis_raw = txt.split(":", 1)
            axis_cand = axis_raw.strip().lower()
            if axis_cand in ("x", "y", "z"):
                axis = axis_cand
        try:
            indices = [int(tok.strip()) for tok in txt.strip().split(",") if tok.strip()]
        except ValueError:
            continue
        if len(indices) != 2:
            continue
        entry = {"type": "tilt", "indices": indices, "axis": axis}
        if label:
            entry["label"] = label
        specs.append(entry)

    _pos_opts = {"auto", "top-right", "top-left", "bottom-right", "bottom-left", "top", "bottom"}
    for raw in caption_specs or ():
        txt = str(raw or "").strip()
        if not txt or "=" not in txt:
            continue
        left, body = txt.split("=", 1)
        try:
            indices = [int(tok.strip()) for tok in left.split(",") if tok.strip()]
        except ValueError:
            continue
        if not indices:
            continue
        cap_text = body.strip()
        color_val = ""
        if len(cap_text) >= 7 and cap_text[-7] == "#":
            cand_hex = cap_text[-7:]
            if all(ch in "0123456789abcdefABCDEF" for ch in cand_hex[1:]):
                color_val = cand_hex
                cap_text = cap_text[:-7].strip()
        pos_val = "auto"
        for opt in sorted(_pos_opts, key=len, reverse=True):
            tag = f"@{opt}"
            if cap_text.lower().endswith(tag):
                pos_val = opt
                cap_text = cap_text[: -len(tag)].strip()
                break
        cap_text = cap_text.replace("\\n", "\n").strip()
        if not cap_text:
            continue
        entry = {"type": "caption", "indices": indices, "text": cap_text}
        if pos_val != "auto":
            entry["pos"] = pos_val
        if color_val:
            entry["color"] = color_val
        specs.append(entry)

    return specs
