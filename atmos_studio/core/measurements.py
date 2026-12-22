"""UI-agnostic selection math, focus/alpha computations, and geometry measurements."""

from __future__ import annotations

import math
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


def summarize_structure_geometry(
    symbols: list[str],
    positions: Any,
    cell: Any = None,
) -> dict[str, Any]:
    """Compute compact adsorbate/substrate distances and bond tilt geometry for AI context."""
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
    ads_set = auto_detect_adsorbate_indices(symbols[:n], pos) if (metal_idx and nonmetal_idx) else set()
    if 0 < len(ads_set) < n:
        from atmos_studio.viewport3d import atom_label, minimum_image_vector

        ads_sorted = sorted(ads_set)
        sub_sorted = [i for i in range(n) if i not in ads_set]
        out["adsorbate_indices"] = ads_sorted[:24]
        out["adsorbate_elements"] = sorted({str(symbols[i]) for i in ads_sorted})
        out["substrate_top_z"] = round(float(np.max(pos[sub_sorted, 2])), 3)

        # Nearest adsorbate-substrate contacts (up to 4 within 3.5 A, PBC minimum-image)
        contact_cands: list[tuple[float, int, int]] = []
        for ai in ads_sorted:
            best_d = 1e9
            best_si = -1
            for si in sub_sorted:
                d_val = float(np.linalg.norm(minimum_image_vector(pos[si], pos[ai], cell)))
                if d_val < best_d:
                    best_d = d_val
                    best_si = si
            if best_si >= 0 and best_d <= 3.5:
                contact_cands.append((best_d, int(ai), int(best_si)))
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

        # Intra-adsorbate bonds and tilt angles relative to +z surface normal (up to 6 within 2.1 A)
        intra_cands: list[tuple[float, int, int, float]] = []
        m_ads = len(ads_sorted)
        for p_i in range(m_ads):
            ia = ads_sorted[p_i]
            for p_j in range(p_i + 1, m_ads):
                ib = ads_sorted[p_j]
                vec = minimum_image_vector(pos[ia], pos[ib], cell)
                dist_ab = float(np.linalg.norm(vec))
                if 0.2 <= dist_ab <= 2.1:
                    low_i, high_i = (ia, ib) if pos[ib, 2] >= pos[ia, 2] else (ib, ia)
                    v_up = minimum_image_vector(pos[low_i], pos[high_i], cell)
                    cos_z = max(-1.0, min(1.0, float(v_up[2] / dist_ab)))
                    tilt_deg = float(math.degrees(math.acos(cos_z)))
                    intra_cands.append((dist_ab, low_i, high_i, tilt_deg))
        intra_cands.sort(key=lambda t: t[0])
        out["adsorbate_internal_bonds"] = [
            {
                "pair": f"{atom_label(i0, symbols[i0])}-{atom_label(i1, symbols[i1])}",
                "indices": [int(i0), int(i1)],
                "distance_A": round(d_ab, 3),
                "tilt_from_z_deg": round(t_deg, 2),
            }
            for d_ab, i0, i1, t_deg in intra_cands[:6]
        ]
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
