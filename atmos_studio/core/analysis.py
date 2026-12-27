"""Pure-NumPy/SciPy OVITO-style scientific analysis engine for ATMOS Studio.

All spatial analyses (RDF, CN histogram, adaptive CNA, displacement, MSD, NEB profile, and
2-document quantitative comparison) operate strictly on **pre-expansion unit-cell coordinates** with
exact periodic boundary conditions so display supercell cropping never introduces boundary defects.

Zero Qt or Blender dependencies; SciPy ``cKDTree`` is imported lazily on first spatial query.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from atmos_studio.core.edit_journal import compact_formula
from atmos_studio.core.edit_tools import structure_cell
from atmos_studio.core.frame_store import FrameStore, _extract_energy, unwrap_trajectory_positions
from atmos_studio.core.pbc import mic as _mic
from atmos_studio.core.semantic_query import compute_coordination_numbers
from atmos_studio.core.topology import BondRules, compute_neighbor_lists
from atmos_studio.elements import ATOMIC_MASSES

ACNA_LABELS: dict[int, str] = {
    0: "Other",
    1: "FCC",
    2: "HCP",
    3: "BCC",
    4: "ICO",
}
_SQRT2 = math.sqrt(2.0)
_SQRT3 = math.sqrt(3.0)
_FCC_CUT_FACTOR = 0.5 * (1.0 + _SQRT2)  # Stukowski (2012) Eq. (5)
_BCC_CUT_FACTOR = 0.5 * (1.0 + _SQRT2)  # Stukowski (2012) Eq. (6)
_ACNA_BATCH = 4096
_MSD_CHUNK = 4096


def _positions_array(structure: Mapping[str, Any]) -> np.ndarray:
    raw = structure.get("positions")
    if raw is None:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(raw, dtype=np.float64).reshape(-1, 3)


def _pbc_flags(structure: Mapping[str, Any], cell: np.ndarray | None) -> tuple[bool, bool, bool]:
    if cell is None:
        return (False, False, False)
    raw = structure.get("pbc")
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) == 3:
        return (bool(raw[0]), bool(raw[1]), bool(raw[2]))
    return (True, True, True)


def _cell_heights(cell: np.ndarray) -> np.ndarray:
    vol = abs(float(np.linalg.det(cell)))
    if vol <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    h = np.empty(3, dtype=np.float64)
    for k in range(3):
        a, b = cell[(k + 1) % 3], cell[(k + 2) % 3]
        area = float(np.linalg.norm(np.cross(a, b)))
        h[k] = vol / area if area > 1e-12 else 0.0
    return h


def _wrap_into_cell(pos: np.ndarray, cell: np.ndarray, pbc: tuple[bool, bool, bool]) -> tuple[np.ndarray, np.ndarray]:
    """Fold periodic axes into ``[0, 1)`` fractional coordinates; return ``(wrapped_cart, frac)``."""
    frac = np.linalg.solve(cell.T, pos.T).T
    for ax in range(3):
        if pbc[ax]:
            frac[:, ax] -= np.floor(frac[:, ax])
    return frac @ cell, frac


def _build_periodic_images(
    pos: np.ndarray,
    cell: np.ndarray | None,
    pbc: tuple[bool, bool, bool],
    r_cut: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build wrapped base positions + periodic image cloud needed for queries within ``r_cut``.

    Returns ``(base_pos, cloud_pos, cloud_orig_idx)`` where ``cloud_pos[:N] == base_pos``.
    """
    n = len(pos)
    if n == 0 or cell is None or not any(pbc) or r_cut <= 0.0:
        return pos, pos, np.arange(n, dtype=np.int64)

    heights = _cell_heights(cell)
    if any(pbc[k] and heights[k] <= 1e-9 for k in range(3)):
        return pos, pos, np.arange(n, dtype=np.int64)

    base_pos, frac = _wrap_into_cell(pos, cell, pbc)
    n_rep = [int(math.ceil(r_cut / heights[k])) if pbc[k] else 0 for k in range(3)]
    pad_frac = [r_cut / heights[k] if pbc[k] else 0.0 for k in range(3)]

    chunks_pos: list[np.ndarray] = [base_pos]
    chunks_idx: list[np.ndarray] = [np.arange(n, dtype=np.int64)]

    for ix in range(-n_rep[0], n_rep[0] + 1):
        for iy in range(-n_rep[1], n_rep[1] + 1):
            for iz in range(-n_rep[2], n_rep[2] + 1):
                if ix == 0 and iy == 0 and iz == 0:
                    continue
                mask = np.ones(n, dtype=bool)
                for ax, sh in enumerate((ix, iy, iz)):
                    if not pbc[ax]:
                        continue
                    pf = pad_frac[ax]
                    if sh > 0:
                        mask &= frac[:, ax] <= (1.0 + pf - sh)
                    elif sh < 0:
                        mask &= frac[:, ax] >= (-pf - sh)
                if not mask.any():
                    continue
                idx = np.flatnonzero(mask)
                shift_vec = ix * cell[0] + iy * cell[1] + iz * cell[2]
                chunks_pos.append(base_pos[idx] + shift_vec)
                chunks_idx.append(idx)

    return base_pos, np.vstack(chunks_pos), np.concatenate(chunks_idx)


def _ckdtree():
    from scipy.spatial import cKDTree

    return cKDTree


def _formula_from_symbols(symbols: Sequence[str]) -> str:
    counts = Counter(str(s) for s in symbols)
    if not counts:
        return "Empty"
    order: list[str] = []
    if "C" in counts:
        order.append("C")
        if "H" in counts:
            order.append("H")
    order.extend(sorted(k for k in counts if k not in order))
    return "".join(f"{el}{counts[el] if counts[el] > 1 else ''}" for el in order)


_DEFAULT_ATOMIC_MASS = 12.0


def _atomic_mass_weights(symbols: Sequence[str]) -> np.ndarray:
    """Return normalized mass weights ``w`` (sum=1) for mass-weighted COM drift removal."""
    masses = np.asarray([float(ATOMIC_MASSES.get(str(s), _DEFAULT_ATOMIC_MASS)) for s in symbols], dtype=np.float64)
    total = float(masses.sum())
    if total <= 0.0 or not math.isfinite(total):
        return np.full(len(symbols), 1.0 / max(len(symbols), 1), dtype=np.float64)
    return masses / total


_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def _canonical_formula_key(formula: str) -> str:
    """Normalize arbitrary element order (e.g. ``'PF6'`` -> ``'F6P'``) into Hill-ordered key."""
    raw = str(formula or "").strip()
    if not raw:
        return ""
    tokens = _FORMULA_TOKEN_RE.findall(raw)
    if not tokens or "".join(f"{el}{cnt}" for el, cnt in tokens) != raw:
        return raw
    expanded: list[str] = []
    for el, cnt in tokens:
        n_el = int(cnt) if cnt else 1
        expanded.extend([el] * min(n_el, 10000))
    return compact_formula(expanded)


# ---- 1. Radial Distribution Function (RDF) ----


@dataclass(frozen=True)
class RdfResult:
    r: np.ndarray  # bin centers (Å)
    g_r: np.ndarray  # normalized g(r) (or pair counts density if non-periodic)
    coord_r: np.ndarray  # cumulative running coordination integral N(r)
    pair: tuple[str, str] | None
    r_max: float
    n_bins: int
    n_frames: int
    periodic: bool
    summary: str


def _parse_pair(pair: str | tuple[str, str] | None) -> tuple[str, str] | None:
    if pair is None:
        return None
    if isinstance(pair, str):
        text = pair.strip()
        if not text or text.lower() in ("all", "total", "all-all"):
            return None
        for sep in ("-", ":", ",", " "):
            if sep in text:
                a, b = [p.strip() for p in text.split(sep, 1)]
                if a and b:
                    return (a, b)
        raise ValueError(f"Invalid RDF pair {pair!r}; expected e.g. 'Li-S' or None")
    if len(pair) == 2:
        a, b = str(pair[0]).strip(), str(pair[1]).strip()
        return (a, b) if (a and b) else None
    raise ValueError(f"Invalid RDF pair {pair!r}")


def compute_rdf(
    structure: Mapping[str, Any] | None = None,
    *,
    frames: Sequence[Mapping[str, Any]] | FrameStore | None = None,
    r_max: float = 6.0,
    n_bins: int = 120,
    pair: str | tuple[str, str] | None = None,
) -> RdfResult:
    """Compute total or partial radial distribution function ``g(r)`` and running ``N(r)``.

    Uses ``cKDTree.count_neighbors(..., cumulative=False)`` so pairwise distances are histogrammed
    directly in C without materializing an ``O(pairs)`` sparse distance matrix.
    """
    r_max_f = float(r_max)
    n_bins_i = int(n_bins)
    if not math.isfinite(r_max_f) or r_max_f <= 0.0:
        raise ValueError(f"r_max must be positive, got {r_max!r}")
    if n_bins_i < 2 or n_bins_i > 10000:
        raise ValueError(f"n_bins must be in [2, 10000], got {n_bins!r}")

    pair_norm = _parse_pair(pair)
    frame_list: Sequence[Mapping[str, Any]] | FrameStore
    if frames is not None:
        frame_list = frames
    elif structure is not None:
        frame_list = (structure,)
    else:
        raise ValueError("Provide either 'structure' or 'frames' to compute_rdf.")

    n_frames = len(frame_list)
    if n_frames == 0:
        raise ValueError("Cannot compute RDF on an empty trajectory.")

    edges = np.linspace(0.0, r_max_f, n_bins_i + 1, dtype=np.float64)
    # Use a tiny positive lower floor for self-pair exclusion in count_neighbors
    edges_same = edges.copy()
    edges_same[0] = min(1e-9, 0.5 * edges[1])
    centers = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    cKDTree = _ckdtree()

    g_accum = np.zeros(n_bins_i, dtype=np.float64)
    coord_accum = np.zeros(n_bins_i, dtype=np.float64)
    used_frames = 0
    periodic_any = False

    for fi in range(n_frames):
        fr = frame_list[fi]
        syms = [str(s) for s in (fr.get("symbols") or ())]
        pos = _positions_array(fr)
        n = len(syms)
        if n == 0:
            continue
        cell = structure_cell(fr)
        pbc = _pbc_flags(fr, cell)
        is_per_3d = cell is not None and all(pbc)
        vol = abs(float(np.linalg.det(cell))) if is_per_3d else 0.0
        if is_per_3d and vol > 1e-12:
            periodic_any = True

        if pair_norm is None:
            idx_a = np.arange(n, dtype=np.int64)
            idx_b = idx_a
            same_group = True
        else:
            ea, eb = pair_norm
            idx_a = np.asarray([i for i, s in enumerate(syms) if s == ea], dtype=np.int64)
            idx_b = np.asarray([i for i, s in enumerate(syms) if s == eb], dtype=np.int64)
            same_group = ea == eb

        if len(idx_a) == 0 or len(idx_b) == 0:
            continue

        base_pos, cloud_pos, cloud_orig = _build_periodic_images(pos, cell, pbc, r_max_f)
        pos_a = base_pos[idx_a]
        if pair_norm is None:
            pos_b_cloud = cloud_pos
        else:
            is_b = np.zeros(n, dtype=bool)
            is_b[idx_b] = True
            pos_b_cloud = cloud_pos[is_b[cloud_orig]]

        if len(pos_b_cloud) == 0:
            continue

        tree_a = cKDTree(pos_a)
        tree_b = cKDTree(pos_b_cloud)
        q_edges = edges_same if same_group else edges
        counts_f = np.asarray(
            tree_a.count_neighbors(tree_b, q_edges, cumulative=False)[1:],
            dtype=np.float64,
        )
        n_a = float(len(idx_a))
        n_b = float(len(idx_b))

        coord_accum += np.cumsum(counts_f) / n_a
        if is_per_3d and vol > 1e-12:
            # In a periodic crystal, self (r=0) is already excluded by edges_same[0] > 0;
            # all periodic images form a lattice of density N_B / V independent of supercell size.
            rho_b = n_b / vol
            ideal = n_a * rho_b * shell_vol
            g_accum += np.divide(counts_f, ideal, out=np.zeros_like(counts_f), where=ideal > 0.0)
        else:
            # Normalize 2D slab / 0D cluster by spherical shell volume over occupied slab/box volume
            eff_vol = 0.0
            if cell is not None and any(pbc):
                per_axes = [ax for ax in range(3) if pbc[ax]]
                non_per = [ax for ax in range(3) if not pbc[ax]]
                if len(per_axes) == 2 and len(non_per) == 1:
                    area = float(np.linalg.norm(np.cross(cell[per_axes[0]], cell[per_axes[1]])))
                    n_hat = np.cross(cell[per_axes[0]], cell[per_axes[1]])
                    n_norm = float(np.linalg.norm(n_hat))
                    if n_norm > 1e-9:
                        proj = pos @ (n_hat / n_norm)
                        span = max(float(np.max(proj) - np.min(proj)) + 2.0, 3.0)
                        eff_vol = area * span
            if eff_vol <= 1e-12 and len(pos) > 0:
                spans = np.maximum(np.ptp(pos, axis=0) + 2.0, 3.0)
                eff_vol = float(spans[0] * spans[1] * spans[2])
            if eff_vol > 1e-12:
                eff_n_b = (n_b - 1.0) if (same_group and n_b > 1.0 and not any(pbc)) else n_b
                rho_b = eff_n_b / eff_vol
                ideal = n_a * rho_b * shell_vol
                g_accum += np.divide(counts_f, ideal, out=np.zeros_like(counts_f), where=ideal > 0.0)
            else:
                g_accum += counts_f / n_a
        used_frames += 1

    if used_frames > 0:
        g_accum /= used_frames
        coord_accum /= used_frames

    pair_lbl = f"{pair_norm[0]}–{pair_norm[1]}" if pair_norm else "All–All"
    peak_idx = int(np.argmax(g_accum)) if g_accum.size and g_accum.max() > 0 else -1
    peak_txt = f", peak at {centers[peak_idx]:.2f} Å (g={g_accum[peak_idx]:.2f})" if peak_idx >= 0 else ""
    summary = f"RDF ({pair_lbl}, {used_frames} frame{'s' if used_frames != 1 else ''}, r_max={r_max_f:.1f} Å){peak_txt}"
    return RdfResult(
        r=centers,
        g_r=g_accum,
        coord_r=coord_accum,
        pair=pair_norm,
        r_max=r_max_f,
        n_bins=n_bins_i,
        n_frames=used_frames,
        periodic=periodic_any,
        summary=summary,
    )


# ---- 2. Coordination Number (CN) Histogram ----


@dataclass(frozen=True)
class CnHistogramResult:
    bins: tuple[int, ...]
    counts: tuple[int, ...]
    bin_atoms: dict[int, tuple[int, ...]]
    per_atom_cn: np.ndarray
    mean_cn: float
    element: str | None
    summary: str


def compute_cn_histogram(
    structure: Mapping[str, Any],
    *,
    bond_rules: BondRules | None = None,
    element: str | None = None,
) -> CnHistogramResult:
    """Compute coordination-number histogram using ATMOS's unified ``BondRules``."""
    syms = [str(s) for s in (structure.get("symbols") or ())]
    cn_info = compute_coordination_numbers(structure, bond_rules=bond_rules)
    cn = np.asarray(cn_info.get("cn", []) if isinstance(cn_info, Mapping) else cn_info, dtype=np.int64).reshape(-1)
    elem_clean = str(element or "").strip()
    if elem_clean.lower() in ("", "all"):
        elem_clean = ""

    bin_map: dict[int, list[int]] = {}
    selected_vals: list[int] = []
    for i, val in enumerate(cn.tolist()):
        if elem_clean and (i >= len(syms) or syms[i] != elem_clean):
            continue
        bin_map.setdefault(int(val), []).append(i)
        selected_vals.append(int(val))

    if not bin_map:
        return CnHistogramResult(
            bins=(),
            counts=(),
            bin_atoms={},
            per_atom_cn=cn,
            mean_cn=0.0,
            element=elem_clean or None,
            summary=f"CN Histogram ({elem_clean or 'All'}): no matching atoms",
        )

    lo, hi = min(bin_map), max(bin_map)
    bins = tuple(range(lo, hi + 1))
    counts = tuple(len(bin_map.get(b, ())) for b in bins)
    bin_atoms = {b: tuple(bin_map.get(b, ())) for b in bins}
    mean_cn = float(np.mean(selected_vals))
    lbl = elem_clean or "All"
    summary = f"CN Histogram ({lbl}, N={len(selected_vals)}): mean CN = {mean_cn:.2f} (range {lo}..{hi})"
    return CnHistogramResult(
        bins=bins,
        counts=counts,
        bin_atoms=bin_atoms,
        per_atom_cn=cn,
        mean_cn=mean_cn,
        element=elem_clean or None,
        summary=summary,
    )


# ---- 3. Adaptive Common Neighbor Analysis (a-CNA, Stukowski 2012) ----


@dataclass(frozen=True)
class AcnaResult:
    types: np.ndarray  # int array [N]: 0=Other, 1=FCC, 2=HCP, 3=BCC, 4=ICO
    labels: Mapping[int, str]
    counts: dict[int, int]
    type_atoms: dict[int, tuple[int, ...]]
    fractions: dict[int, float]
    summary: str


def _classify_acna_batch(
    base_batch: np.ndarray,
    cloud_pos: np.ndarray,
    d_nb: np.ndarray,
    i_nb: np.ndarray,
    valid_12: np.ndarray,
    valid_14: np.ndarray,
) -> np.ndarray:
    """Vectorized Stukowski (2012) a-CNA classifier for one batch of atoms.

    Takes the 12 (or 14) nearest neighbors directly and applies the adaptive cutoff ``r_cut`` only
    to bonds among those neighbors (matching OVITO / Stukowski 2012 Eq. 5 & Eq. 6):
      - FCC: 12 × (4, 2, 1)  [two disjoint edges => max degree 1 in common-neighbor subgraph]
      - HCP:  6 × (4, 2, 1) + 6 × (4, 2, 2)  [2-edge path => max degree 2]
      - ICO: 12 × (5, 5, 5)  [5-cycle C_5 => all 5 common neighbors have degree 2]
      - BCC:  8 × (6, 6, 6) + 6 × (4, 4, 4)  [C_6 (triangle-free 2-regular) & C_4 (2-regular)]
    """
    b = len(base_batch)
    out = np.zeros(b, dtype=np.int32)

    # ---- Pass 1: 12-neighbor close-packed / icosahedral test ----
    idx12_atoms = np.flatnonzero(valid_12)
    if idx12_atoms.size:
        d12 = d_nb[idx12_atoms, :12]
        r_cut12 = _FCC_CUT_FACTOR * np.mean(d12, axis=1)  # (M,)
        rel12 = cloud_pos[i_nb[idx12_atoms, :12]] - base_batch[idx12_atoms, None, :]  # (M, 12, 3)
        diff12 = rel12[:, :, None, :] - rel12[:, None, :, :]
        dist2_12 = np.einsum("mijk,mijk->mij", diff12, diff12)
        eye12 = np.eye(12, dtype=bool)[None, :, :]
        adj12 = (dist2_12 <= (r_cut12[:, None, None] ** 2)) & (~eye12)  # (M, 12, 12)

        a12 = adj12.astype(np.int32)
        # deg[m, j, u] is the degree of vertex u inside the common-neighbor subgraph of (m, j)
        deg12 = a12 * np.matmul(a12, a12)  # (M, 12, 12)
        n_cn12 = a12.sum(axis=2)  # (M, 12)
        n_b12 = deg12.sum(axis=2) // 2  # (M, 12)
        max_d12 = deg12.max(axis=2)  # (M, 12)
        deg2_12 = (deg12 == 2).sum(axis=2)  # (M, 12)

        c421 = ((n_cn12 == 4) & (n_b12 == 2) & (max_d12 == 1)).sum(axis=1)
        c422 = ((n_cn12 == 4) & (n_b12 == 2) & (max_d12 == 2)).sum(axis=1)
        c555 = ((n_cn12 == 5) & (n_b12 == 5) & (deg2_12 == 5)).sum(axis=1)

        cls12 = np.zeros(idx12_atoms.size, dtype=np.int32)
        cls12[c421 == 12] = 1  # FCC
        cls12[(c421 == 6) & (c422 == 6)] = 2  # HCP
        cls12[c555 == 12] = 4  # ICO
        out[idx12_atoms] = cls12

    # ---- Pass 2: 14-neighbor BCC test on remaining unclassified atoms ----
    rem = np.flatnonzero((out == 0) & valid_14)
    if rem.size and i_nb.shape[1] >= 14:
        d14 = d_nb[rem, :14]
        # Stukowski (2012) Eq. (6): exact 8/14 and 6/14 shell weighting
        a_bcc = ((2.0 / _SQRT3) * d14[:, :8].sum(axis=1) + d14[:, 8:14].sum(axis=1)) / 14.0
        r_cut14 = _BCC_CUT_FACTOR * a_bcc  # (R,)
        rel14 = cloud_pos[i_nb[rem, :14]] - base_batch[rem, None, :]  # (R, 14, 3)
        diff14 = rel14[:, :, None, :] - rel14[:, None, :, :]
        dist2_14 = np.einsum("rijk,rijk->rij", diff14, diff14)
        eye14 = np.eye(14, dtype=bool)[None, :, :]
        adj14 = (dist2_14 <= (r_cut14[:, None, None] ** 2)) & (~eye14)  # (R, 14, 14)

        a14 = adj14.astype(np.int32)
        deg14 = a14 * np.matmul(a14, a14)  # (R, 14, 14)
        n_cn14 = a14.sum(axis=2)  # (R, 14)
        n_b14 = deg14.sum(axis=2) // 2  # (R, 14)
        deg2_14 = (deg14 == 2).sum(axis=2)  # (R, 14)

        is_66_reg = (n_cn14 == 6) & (n_b14 == 6) & (deg2_14 == 6)  # C_6 or C_3 + C_3
        is_44_c4 = (n_cn14 == 4) & (n_b14 == 4) & (deg2_14 == 4)  # exact C_4
        cand_local = np.flatnonzero((is_66_reg.sum(axis=1) == 8) & (is_44_c4.sum(axis=1) == 6))

        if cand_local.size:
            # Verify each of the 8 (6,6,2-reg) subgraphs is a single 6-cycle C_6 (triangle-free), not C_3+C_3
            m_cand = cand_local.size
            j8_idx = (np.flatnonzero(is_66_reg[cand_local]) % 14).reshape(m_cand, 8)
            cn_rows = adj14[cand_local[:, None], j8_idx]  # (M, 8, 14) bool, exactly 6 Trues each
            cn_idx = (np.flatnonzero(cn_rows) % 14).reshape(m_cand, 8, 6)
            sub = adj14[cand_local[:, None, None, None], cn_idx[:, :, :, None], cn_idx[:, :, None, :]]
            sub_i = sub.astype(np.int32)
            has_tri = np.any((np.matmul(sub_i, sub_i) > 0) & sub, axis=(1, 2, 3))
            confirmed = cand_local[~has_tri]
            if confirmed.size:
                out[rem[confirmed]] = 3  # BCC

    return out


def compute_acna(structure: Mapping[str, Any]) -> AcnaResult:
    """Classify local crystal structure per atom via vectorized Adaptive CNA (Other/FCC/HCP/BCC/ICO)."""
    pos = _positions_array(structure)
    n = len(pos)
    types = np.zeros(n, dtype=np.int32)
    if n == 0:
        return AcnaResult(
            types=types,
            labels=ACNA_LABELS,
            counts={k: 0 for k in ACNA_LABELS},
            type_atoms={k: () for k in ACNA_LABELS},
            fractions={k: 0.0 for k in ACNA_LABELS},
            summary="a-CNA: empty structure",
        )

    cell = structure_cell(structure)
    pbc = _pbc_flags(structure, cell)
    if cell is not None and any(pbc):
        vol = abs(float(np.linalg.det(cell)))
        r_est = max(5.5, 2.8 * ((vol / max(n, 1)) ** (1.0 / 3.0)))
    else:
        r_est = 0.0

    base_pos, cloud_pos, _cloud_orig = _build_periodic_images(pos, cell, pbc, r_est)
    cKDTree = _ckdtree()
    tree = cKDTree(cloud_pos)

    k_query = min(len(cloud_pos), 19)
    if k_query < 13:
        counts = {k: (n if k == 0 else 0) for k in ACNA_LABELS}
        return AcnaResult(
            types=types,
            labels=ACNA_LABELS,
            counts=counts,
            type_atoms={k: (tuple(range(n)) if k == 0 else ()) for k in ACNA_LABELS},
            fractions={k: (1.0 if k == 0 else 0.0) for k in ACNA_LABELS},
            summary=f"a-CNA (N={n}): Other 100.0% (need >= 13 atoms/images)",
        )

    n_slots = min(14, k_query - 1)
    for start in range(0, n, _ACNA_BATCH):
        end = min(n, start + _ACNA_BATCH)
        b = end - start
        dists, idxs = tree.query(base_pos[start:end], k=k_query)
        if dists.ndim == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        # Fast path: column 0 is self (d==0) and column 1..n_slots are strictly positive neighbors
        d_nb = dists[:, 1 : 1 + n_slots].copy()
        i_nb = idxs[:, 1 : 1 + n_slots].copy()
        valid_12 = np.ones(b, dtype=bool)
        valid_14 = np.full(b, n_slots >= 14, dtype=bool)

        slow_rows = np.flatnonzero(~((dists[:, 0] <= 1e-9) & (dists[:, 1] > 1e-9)))
        for r in slow_rows.tolist():
            nz = np.flatnonzero(dists[r] > 1e-9)
            cnt = min(len(nz), n_slots)
            if cnt < 12:
                valid_12[r] = False
                valid_14[r] = False
            else:
                d_nb[r, :cnt] = dists[r, nz[:cnt]]
                i_nb[r, :cnt] = idxs[r, nz[:cnt]]
                if cnt < 14:
                    valid_14[r] = False

        types[start:end] = _classify_acna_batch(
            base_pos[start:end], cloud_pos, d_nb, i_nb, valid_12, valid_14
        )

    type_atoms: dict[int, tuple[int, ...]] = {
        k: tuple(np.flatnonzero(types == k).tolist()) for k in ACNA_LABELS
    }
    counts = {k: len(v) for k, v in type_atoms.items()}
    fractions = {k: counts[k] / n for k in ACNA_LABELS}
    parts = [f"{ACNA_LABELS[k]} {100.0 * fractions[k]:.1f}%" for k in (1, 2, 3, 4, 0) if counts[k] > 0]
    summary = f"a-CNA (N={n}): " + ", ".join(parts)
    return AcnaResult(
        types=types,
        labels=ACNA_LABELS,
        counts=counts,
        type_atoms=type_atoms,
        fractions=fractions,
        summary=summary,
    )


# ---- 4. Displacement Vectors ----


@dataclass(frozen=True)
class DisplacementResult:
    vectors: np.ndarray  # [N, 3] Å
    magnitudes: np.ndarray  # [N] Å
    rmsd: float
    max_disp: float
    mean_disp: float
    summary: str


def _align_ref_positions(
    structure: Mapping[str, Any],
    ref_structure: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[int] | None]:
    """Return ``(pos, aligned_ref_pos, ref_order_or_None)`` aligning by ``uids`` when unique."""
    pos = _positions_array(structure)
    ref_pos = _positions_array(ref_structure)
    if len(pos) != len(ref_pos):
        raise ValueError(f"Atom count mismatch between structure ({len(pos)}) and reference ({len(ref_pos)}).")
    uids = structure.get("uids")
    ref_uids = ref_structure.get("uids")
    order: list[int] | None = None
    if (
        isinstance(uids, (list, tuple, np.ndarray))
        and isinstance(ref_uids, (list, tuple, np.ndarray))
        and len(uids) == len(pos)
        and len(ref_uids) == len(ref_pos)
        and not ((structure.get("info") or {}).get("has_explicit_ids") is False)
        and not ((ref_structure.get("info") or {}).get("has_explicit_ids") is False)
    ):
        u_list = [int(u) for u in uids]
        ru_list = [int(u) for u in ref_uids]
        if len(set(u_list)) == len(u_list) and set(u_list) == set(ru_list) and u_list != ru_list:
            ref_map = {u: i for i, u in enumerate(ru_list)}
            order = [ref_map[u] for u in u_list]
            ref_pos = ref_pos[order]
    return pos, ref_pos, order


def _periodic_displacement(
    pos: np.ndarray,
    ref_pos: np.ndarray,
    cell: np.ndarray | None,
    pbc: tuple[bool, bool, bool],
    cell_ref: np.ndarray | None,
    pbc_ref: tuple[bool, bool, bool],
    *,
    mic: bool,
    both_unwrapped: bool,
) -> np.ndarray:
    """Compute ``pos - ref_pos`` honoring unwrapped flags, MIC, and NPT midpoint cell shifts."""
    if cell is not None and any(pbc):
        cells_differ = cell_ref is not None and not np.allclose(cell, cell_ref, atol=1e-9)
        if cells_differ and cell_ref is not None:
            f = np.linalg.solve(cell.T, pos.T).T
            f_ref = np.linalg.solve(cell_ref.T, ref_pos.T).T
            df = f - f_ref
            if mic and not both_unwrapped:
                for ax in range(3):
                    if pbc[ax] and pbc_ref[ax]:
                        df[:, ax] -= np.round(df[:, ax])
            return df @ (0.5 * (cell + cell_ref))
        diff = pos - ref_pos
        if mic and not both_unwrapped:
            return _mic(diff, cell, list(pbc))
        return diff
    return pos - ref_pos


def compute_displacement(
    structure: Mapping[str, Any],
    ref_structure: Mapping[str, Any],
    *,
    mic: bool = True,
    remove_com: bool = False,
) -> DisplacementResult:
    """Compute per-atom displacement vectors ``r - r_ref`` with PBC MIC, unwrapped & NPT support."""
    pos, ref_pos, _order = _align_ref_positions(structure, ref_structure)
    if len(pos) == 0:
        empty_v = np.zeros((0, 3), dtype=np.float64)
        empty_m = np.zeros((0,), dtype=np.float64)
        return DisplacementResult(empty_v, empty_m, 0.0, 0.0, 0.0, "Displacement: empty structure")

    cell = structure_cell(structure)
    pbc = _pbc_flags(structure, cell)
    cell_ref = structure_cell(ref_structure)
    pbc_ref = _pbc_flags(ref_structure, cell_ref)
    both_unwrapped = bool(
        (structure.get("info") or {}).get("unwrapped")
        and (ref_structure.get("info") or {}).get("unwrapped")
    )
    diff = _periodic_displacement(
        pos, ref_pos, cell, pbc, cell_ref, pbc_ref, mic=mic, both_unwrapped=both_unwrapped
    )
    if remove_com:
        syms = [str(s) for s in (structure.get("symbols") or ())]
        if len(syms) == len(diff):
            w = _atomic_mass_weights(syms)
            diff = diff - np.einsum("nk,n->k", diff, w)[None, :]
        else:
            diff = diff - np.mean(diff, axis=0, keepdims=True)
    mags = np.linalg.norm(diff, axis=1)
    rmsd = float(math.sqrt(float(np.mean(mags * mags))))
    max_d = float(np.max(mags))
    mean_d = float(np.mean(mags))
    summary = f"Displacement (N={len(pos)}): RMSD = {rmsd:.3f} Å, max |Δr| = {max_d:.3f} Å"
    return DisplacementResult(
        vectors=diff,
        magnitudes=mags,
        rmsd=rmsd,
        max_disp=max_d,
        mean_disp=mean_d,
        summary=summary,
    )


# ---- 5. Mean Squared Displacement (MSD) & Diffusion Coefficient ----


@dataclass(frozen=True)
class MsdResult:
    lags: np.ndarray  # frame lags [0..max_lag]
    time_ps: np.ndarray  # lag time in ps
    total_msd: np.ndarray  # Å²
    by_element: dict[str, np.ndarray]  # symbol -> Å²
    diffusion_a2_per_ps: dict[str, float]  # "Total" + each element
    diffusion_cm2_per_s: dict[str, float]  # 1 Å²/ps = 1e-4 cm²/s
    dt_fs: float
    summary: str
    dim: int = 3


def _fit_diffusion_slope(time_ps: np.ndarray, msd: np.ndarray, *, dim: int = 3) -> float:
    """Linear least-squares slope over the [20%, 80%] diffusive window; returns D = slope / (2*dim)."""
    m = len(time_ps)
    if m < 3:
        return 0.0
    lo = max(1, int(round(0.2 * (m - 1))))
    hi = max(lo + 1, int(round(0.8 * (m - 1))))
    t_win = time_ps[lo : hi + 1]
    y_win = msd[lo : hi + 1]
    if len(t_win) < 2 or float(t_win[-1] - t_win[0]) <= 1e-12:
        t_win, y_win = time_ps[1:], msd[1:]
    slope, _intercept = np.polyfit(t_win, y_win, 1)
    d_val = float(slope) / (2.0 * float(dim))
    return d_val if math.isfinite(d_val) else 0.0


def _msd_fft_chunk(r: np.ndarray, lag_cap: int) -> np.ndarray:
    """Exact Calandrini / nMoldyn O(F log F) MSD summed over atoms in ``r`` (shape ``(F, C, 3)``).

    Returns shape ``(lag_cap + 1,)`` containing the sum of per-atom time-averaged MSDs over the
    ``C`` atoms in the chunk.
    """
    n_frames = r.shape[0]
    if r.shape[1] == 0:
        return np.zeros(lag_cap + 1, dtype=np.float64)

    # Zero-pad to >= 2*F for non-circular linear autocorrelation
    n_fft = 1 << (2 * n_frames - 1).bit_length()
    fr = np.fft.rfft(r, n=n_fft, axis=0)
    # Sum power spectrum across atoms & xyz BEFORE inverse FFT => single 1D irfft per chunk!
    power_sum = np.sum(fr.real * fr.real + fr.imag * fr.imag, axis=(1, 2))
    s1 = np.fft.irfft(power_sum, n=n_fft)[: lag_cap + 1]

    # S2(m) = 2 * sum_{t=0}^{F-1} |r_t|^2 - sum_{k=0}^{m-1} (|r_k|^2 + |r_{F-1-k}|^2)
    d_t = np.sum(r * r, axis=(1, 2))  # (F,) summed over atoms & xyz
    total_d = float(np.sum(d_t))
    s2 = np.empty(lag_cap + 1, dtype=np.float64)
    s2[0] = 2.0 * total_d
    if lag_cap > 0:
        edges_drop = d_t[:lag_cap] + d_t[n_frames - 1 : n_frames - 1 - lag_cap : -1]
        s2[1:] = 2.0 * total_d - np.cumsum(edges_drop)

    denom = np.arange(n_frames, n_frames - lag_cap - 1, -1, dtype=np.float64)
    out = np.maximum(0.0, s2 - 2.0 * s1) / denom
    out[0] = 0.0
    return out


def _msd_strided_chunk(r: np.ndarray, lag_cap: int, stride: int) -> np.ndarray:
    """Memory-bounded strided MSD summed over atoms in ``r`` (shape ``(F, C, 3)``)."""
    n_frames = r.shape[0]
    out = np.zeros(lag_cap + 1, dtype=np.float64)
    if r.shape[1] == 0:
        return out
    for lag in range(1, lag_cap + 1):
        disp = r[lag:n_frames:stride] - r[0 : n_frames - lag : stride]
        if disp.shape[0] > 0:
            out[lag] = float(np.sum(disp * disp)) / float(disp.shape[0])
    return out


@dataclass(frozen=True)
class MoleculeGroup:
    """One identified molecule (from LAMMPS ``mol_id`` or bond-graph connected component)."""

    mol_id: int
    atom_indices: tuple[int, ...]
    formula: str


def _extract_mol_ids(structure: Mapping[str, Any], n_atoms: int) -> list[int] | None:
    """Return integer ``mol_id`` per atom when valid LAMMPS molecule identifiers exist, else ``None``."""
    scalars = structure.get("scalars")
    if not isinstance(scalars, Mapping):
        return None
    raw = scalars.get("mol_id")
    if raw is None:
        raw = scalars.get("mol")
    if raw is None:
        raw = scalars.get("mol-id")
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != n_atoms:
        return None
    out: list[int] = []
    for v in raw:
        if v is None:
            return None
        try:
            fv = float(v)
            if not math.isfinite(fv):
                return None
            out.append(int(round(fv)))
        except (TypeError, ValueError):
            return None
    # Treat all-zero dummy mol_id column as unset (common in atomic-style LAMMPS files)
    if all(m == 0 for m in out):
        return None
    return out


def identify_molecules(
    structure: Mapping[str, Any],
    *,
    bond_rules: BondRules | None = None,
) -> tuple[list[MoleculeGroup], str]:
    """Partition atoms into molecules using LAMMPS ``mol_id`` first, else PBC bond-graph components.

    Returns ``(molecules, source)`` where ``source`` is ``"lammps_mol"`` or ``"bonds"``.
    """
    syms = [str(s) for s in (structure.get("symbols") or ())]
    n = len(syms)
    if n == 0:
        return [], "bonds"

    mol_ids = _extract_mol_ids(structure, n)
    if mol_ids is not None:
        buckets: dict[int, list[int]] = {}
        singles: list[MoleculeGroup] = []
        for idx, mid in enumerate(mol_ids):
            if mid == 0:
                # LAMMPS full-style unbonded ions commonly share mol=0; treat each as an independent 1-atom species
                singles.append(MoleculeGroup(mol_id=0, atom_indices=(idx,), formula=compact_formula([syms[idx]])))
            else:
                buckets.setdefault(mid, []).append(idx)
        groups = [
            MoleculeGroup(
                mol_id=mid,
                atom_indices=tuple(idxs),
                formula=compact_formula([syms[i] for i in idxs]),
            )
            for mid, idxs in sorted(buckets.items())
        ]
        groups.extend(singles)
        return groups, "lammps_mol"

    pos = _positions_array(structure)
    cell = structure_cell(structure)
    pbc = _pbc_flags(structure, cell)
    nbrs = compute_neighbor_lists(syms, pos, cell=cell, pbc=pbc, rules=bond_rules)
    visited = [False] * n
    groups = []
    next_id = 1
    for i in range(n):
        if visited[i]:
            continue
        comp: list[int] = []
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in nbrs[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        comp.sort()
        groups.append(
            MoleculeGroup(
                mol_id=next_id,
                atom_indices=tuple(comp),
                formula=compact_formula([syms[k] for k in comp]),
            )
        )
        next_id += 1
    return groups, "bonds"


def summarize_molecule_species(
    structure: Mapping[str, Any],
    *,
    bond_rules: BondRules | None = None,
) -> tuple[list[tuple[str, int]], str]:
    """Return ``([(formula, count), ...], source)`` sorted by descending count then formula."""
    groups, source = identify_molecules(structure, bond_rules=bond_rules)
    counts = Counter(g.formula for g in groups)
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return ordered, source


def compute_msd(
    frames: Sequence[Mapping[str, Any]] | FrameStore,
    *,
    elements: Sequence[str] | None = None,
    atom_indices: Sequence[int] | None = None,
    group_by: str = "element",
    molecule_formulas: Sequence[str] | None = None,
    mol_ids: Sequence[int] | None = None,
    bond_rules: BondRules | None = None,
    dt_fs: float = 1.0,
    max_lag: int | None = None,
    remove_com: bool = True,
    origin_stride: int = 1,
    dim: int = 3,
) -> MsdResult:
    """Compute time-averaged Mean Squared Displacement (Å²) and Einstein diffusion ``D = slope/(2*dim)``.

    Uses NPT-safe fractional unwrapping, mass-weighted COM drift removal, and O(F log F) FFT
    autocorrelation processed in 4096-atom chunks so large trajectories stay memory-bounded.
    Supports filtering by ``elements``, ``atom_indices`` (selected atoms), or ``group_by="molecule"``
    (mass-weighted molecular COM MSD using LAMMPS ``mol_id`` when present, else bond connectivity,
    optionally filtered by ``molecule_formulas``, ``mol_ids``, or overlapping ``atom_indices``).
    Set ``dim=2`` for 2D slab/surface diffusion (divisor 4 instead of 6).
    """
    n_frames = len(frames)
    if n_frames < 2:
        raise ValueError("MSD requires at least 2 trajectory frames.")
    dt_f = float(dt_fs)
    if not math.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt_fs must be positive, got {dt_fs!r}")
    dim_i = int(dim)
    if dim_i not in (1, 2, 3):
        raise ValueError(f"dim must be 1, 2, or 3, got {dim!r}")
    if max_lag is not None and int(max_lag) < 1:
        raise ValueError(f"max_lag must be >= 1, got {max_lag!r}")
    mode = str(group_by or "element").strip().lower()
    if mode not in ("element", "molecule"):
        raise ValueError(f"group_by must be 'element' or 'molecule', got {group_by!r}")

    unwrapped, syms = unwrap_trajectory_positions(frames)
    n_atoms = unwrapped.shape[1]
    if remove_com and n_atoms > 0:
        w = _atomic_mass_weights(syms)
        com = np.einsum("fnk,n->fk", unwrapped, w)[:, None, :]
        unwrapped = unwrapped - (com - com[0:1])

    lag_cap = min(n_frames - 1, int(max_lag)) if max_lag is not None else max(1, (n_frames - 1) // 2 if n_frames > 6 else n_frames - 1)
    stride = max(1, int(origin_stride))
    lags = np.arange(0, lag_cap + 1, dtype=np.int64)
    time_ps = lags.astype(np.float64) * (dt_f * 1e-3)

    sel_set: set[int] | None = None
    if atom_indices is not None:
        sel_set = {int(i) for i in atom_indices if 0 <= int(i) < n_atoms}
        if not sel_set:
            raise ValueError("No valid atom indices in selection for MSD.")

    by_series: dict[str, np.ndarray] = {}
    total_sum = np.zeros(lag_cap + 1, dtype=np.float64)
    total_n = 0

    if mode == "molecule":
        mols, mol_src = identify_molecules(frames[0], bond_rules=bond_rules)
        if not mols:
            raise ValueError("No molecules found for molecular COM MSD.")
        if mol_ids is not None:
            want_mids = {int(m) for m in mol_ids}
            mols = [m for m in mols if m.mol_id in want_mids]
        if molecule_formulas:
            want_forms = {_canonical_formula_key(f) for f in molecule_formulas if str(f).strip()}
            mols = [m for m in mols if _canonical_formula_key(m.formula) in want_forms]
        if sel_set is not None:
            mols = [m for m in mols if any(i in sel_set for i in m.atom_indices)]
        if not mols:
            raise ValueError("No molecules matched the requested filter/selection for MSD.")

        # Compute exact mass-weighted molecular COM trajectories (constant initial PBC shifts cancel in MSD)
        masses = np.asarray([float(ATOMIC_MASSES.get(s, _DEFAULT_ATOMIC_MASS)) for s in syms], dtype=np.float64)
        com_traj = np.empty((n_frames, len(mols), 3), dtype=np.float64)
        for m_idx, mg in enumerate(mols):
            idx_arr = np.asarray(mg.atom_indices, dtype=np.int64)
            mw = masses[idx_arr]
            mw_sum = float(mw.sum())
            w_m = (mw / mw_sum) if mw_sum > 0.0 else np.full(len(idx_arr), 1.0 / len(idx_arr))
            com_traj[:, m_idx, :] = np.einsum("fmk,m->fk", unwrapped[:, idx_arr, :], w_m)

        # Group molecules by formula (or by individual mol_id when explicit mol_ids <= 6)
        use_per_id = mol_ids is not None and len(mols) <= 6 and len({m.formula for m in mols}) == 1 and len(mols) > 1
        series_map: dict[str, list[int]] = {}
        for m_idx, mg in enumerate(mols):
            lbl = f"mol {mg.mol_id} ({mg.formula})" if use_per_id else mg.formula
            series_map.setdefault(lbl, []).append(m_idx)

        wanted = sorted(series_map.keys())
        for lbl in wanted:
            m_idxs = np.asarray(series_map[lbl], dtype=np.int64)
            s_sum = np.zeros(lag_cap + 1, dtype=np.float64)
            for s_i in range(0, len(m_idxs), _MSD_CHUNK):
                chunk = com_traj[:, m_idxs[s_i : s_i + _MSD_CHUNK], :]
                s_sum += _msd_fft_chunk(chunk, lag_cap) if stride == 1 else _msd_strided_chunk(chunk, lag_cap, stride)
            total_sum += s_sum
            total_n += len(m_idxs)
            by_series[lbl] = s_sum / float(len(m_idxs))

        src_note = "LAMMPS mol" if mol_src == "lammps_mol" else "bonded"
        mode_tag = f"COM, {src_note}, {len(mols)} mols"
    else:
        pool_indices = sorted(sel_set) if sel_set is not None else list(range(n_atoms))
        present = sorted({syms[i] for i in pool_indices})
        if elements:
            wanted = [str(e).strip() for e in elements if str(e).strip() in present]
            if not wanted:
                raise ValueError(f"None of the requested elements {list(elements)!r} exist in this selection/trajectory.")
        else:
            wanted = present

        elem_indices: dict[str, np.ndarray] = {
            el: np.asarray([i for i in pool_indices if syms[i] == el], dtype=np.int64) for el in wanted
        }

        for el, idx in elem_indices.items():
            el_sum = np.zeros(lag_cap + 1, dtype=np.float64)
            for s_i in range(0, len(idx), _MSD_CHUNK):
                sub_idx = idx[s_i : s_i + _MSD_CHUNK]
                chunk = unwrapped[:, sub_idx, :]
                el_sum += _msd_fft_chunk(chunk, lag_cap) if stride == 1 else _msd_strided_chunk(chunk, lag_cap, stride)
            total_sum += el_sum
            total_n += len(idx)
            by_series[el] = el_sum / float(len(idx)) if len(idx) > 0 else np.zeros(lag_cap + 1, dtype=np.float64)

        mode_tag = f"Selected N={total_n}" if sel_set is not None else f"{dim_i}D"

    total_msd = total_sum / float(total_n) if total_n > 0 else np.zeros(lag_cap + 1, dtype=np.float64)

    d_a2_ps: dict[str, float] = {"Total": _fit_diffusion_slope(time_ps, total_msd, dim=dim_i)}
    for lbl in wanted:
        d_a2_ps[lbl] = _fit_diffusion_slope(time_ps, by_series[lbl], dim=dim_i)
    d_cm2_s = {k: v * 1e-4 for k, v in d_a2_ps.items()}

    top_lbl = max(wanted, key=lambda e: d_a2_ps[e]) if wanted else "Total"
    summary = (
        f"MSD ({n_frames} frames, dt={dt_f:g} fs, {mode_tag}): "
        f"D({top_lbl}) = {d_cm2_s[top_lbl]:.2e} cm²/s ({d_a2_ps[top_lbl]:.4f} Å²/ps)"
    )
    return MsdResult(
        lags=lags,
        time_ps=time_ps,
        total_msd=total_msd,
        by_element=by_series,
        diffusion_a2_per_ps=d_a2_ps,
        diffusion_cm2_per_s=d_cm2_s,
        dt_fs=dt_f,
        summary=summary,
        dim=dim_i,
    )


# ---- 6. NEB Reaction Coordinate & Energy Barrier ----


@dataclass(frozen=True)
class NebProfileResult:
    frame_indices: np.ndarray  # [M]
    s_angstrom: np.ndarray  # cumulative reaction coordinate (Å)
    s_norm: np.ndarray  # normalized [0..1]
    energies: np.ndarray  # raw energies (eV)
    rel_energies: np.ndarray  # E - E[0] (eV)
    curve_s: np.ndarray  # dense interpolated s (Å)
    curve_e: np.ndarray  # dense interpolated relative energy (eV)
    forward_barrier: float  # eV (from interpolated maximum)
    reverse_barrier: float  # eV
    reaction_energy: float  # E[-1] - E[0] (eV)
    saddle_s: float  # Å
    has_force_tangents: bool
    summary: str


def _cubic_hermite_eval(s: np.ndarray, y: np.ndarray, dyds: np.ndarray, n_per_seg: int = 24) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for k in range(len(s) - 1):
        ds = float(s[k + 1] - s[k])
        if ds <= 1e-12:
            continue
        t = np.linspace(0.0, 1.0, n_per_seg, endpoint=(k == len(s) - 2))
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        xs.append(s[k] + t * ds)
        ys.append(h00 * y[k] + h10 * ds * dyds[k] + h01 * y[k + 1] + h11 * ds * dyds[k + 1])
    if not xs:
        return s.copy(), y.copy()
    return np.concatenate(xs), np.concatenate(ys)


def compute_neb_profile(frames: Sequence[Mapping[str, Any]] | FrameStore) -> NebProfileResult:
    """Compute NEB reaction coordinate, Hermite/cubic energy curve, and forward/reverse barriers."""
    n_frames = len(frames)
    if n_frames < 2:
        raise ValueError("NEB profile requires at least 2 images.")

    raw_e = [_extract_energy(frames[i]) for i in range(n_frames)]
    if any(e is None for e in raw_e):
        missing = [i for i, e in enumerate(raw_e) if e is None]
        raise ValueError(f"NEB profile requires per-frame energy; missing on frame(s): {missing[:5]}")

    energies = np.asarray(raw_e, dtype=np.float64)
    rel_e = energies - energies[0]
    unwrapped, _ = unwrap_trajectory_positions(frames)

    s = np.zeros(n_frames, dtype=np.float64)
    tangents = np.zeros_like(unwrapped)
    for k in range(1, n_frames):
        step = unwrapped[k] - unwrapped[k - 1]
        s[k] = s[k - 1] + float(np.linalg.norm(step))
    total_s = float(s[-1])
    s_norm = s / total_s if total_s > 1e-12 else np.linspace(0.0, 1.0, n_frames)

    for k in range(n_frames):
        if k == 0:
            t_vec = unwrapped[1] - unwrapped[0]
        elif k == n_frames - 1:
            t_vec = unwrapped[-1] - unwrapped[-2]
        else:
            t_plus = unwrapped[k + 1] - unwrapped[k]
            t_minus = unwrapped[k] - unwrapped[k - 1]
            t_vec = 0.5 * (t_plus + t_minus)
        tn = float(np.linalg.norm(t_vec))
        if tn > 1e-12:
            tangents[k] = t_vec / tn

    dyds = np.zeros(n_frames, dtype=np.float64)
    has_forces = True
    f0 = frames[0]
    raw_uids0 = f0.get("uids")
    n_at0 = len(f0.get("symbols") or [])
    f0_info = f0.get("info") if isinstance(f0.get("info"), Mapping) else {}
    tracked_uids = (
        [int(u) for u in raw_uids0]
        if (
            isinstance(raw_uids0, (list, tuple, np.ndarray))
            and len(raw_uids0) == n_at0
            and len(set(raw_uids0)) == n_at0
            and f0_info.get("has_explicit_ids") is not False
        )
        else None
    )
    for k in range(n_frames):
        fr = frames[k]
        raw_f = fr.get("forces")
        if raw_f is None and isinstance(fr.get("vectors"), Mapping):
            raw_f = fr["vectors"].get("forces")
        if raw_f is None:
            has_forces = False
            break
        f_arr = np.asarray(raw_f, dtype=np.float64).reshape(-1, 3)
        if f_arr.shape != unwrapped[k].shape or not np.all(np.isfinite(f_arr)):
            has_forces = False
            break
        if tracked_uids is not None:
            fr_uids = fr.get("uids")
            fr_info = fr.get("info") if isinstance(fr.get("info"), Mapping) else {}
            if (
                isinstance(fr_uids, (list, tuple, np.ndarray))
                and len(fr_uids) == len(f_arr)
                and fr_info.get("has_explicit_ids") is not False
            ):
                uid_to_row = {int(u): r for r, u in enumerate(fr_uids)}
                if len(uid_to_row) == len(f_arr) and all(u in uid_to_row for u in tracked_uids):
                    f_arr = f_arr[[uid_to_row[u] for u in tracked_uids]]
        dyds[k] = -float(np.sum(f_arr * tangents[k]))

    if not has_forces:
        # Compute finite-difference slopes strictly on distinct reaction coordinates (handles coincident images)
        uniq = np.r_[True, np.diff(s) > 1e-9]
        if int(np.count_nonzero(uniq)) >= 2:
            uniq_dyds = np.gradient(rel_e[uniq], s[uniq])
            uniq_dyds[0] = 0.0
            uniq_dyds[-1] = 0.0
            dyds[uniq] = uniq_dyds
            # Propagate slope to coincident duplicates so Hermite stays finite
            for k in range(1, n_frames):
                if not uniq[k]:
                    dyds[k] = dyds[k - 1]

    curve_s, curve_e = _cubic_hermite_eval(s, rel_e, dyds)
    if not np.all(np.isfinite(curve_e)):
        raise ValueError("NEB interpolation produced non-finite energies; check image coordinates and energies.")

    peak_i = int(np.argmax(curve_e))
    e_max = float(curve_e[peak_i])
    saddle_s = float(curve_s[peak_i])
    ea_fwd = max(0.0, e_max - float(rel_e[0]))
    ea_rev = max(0.0, e_max - float(rel_e[-1]))
    rxn_e = float(rel_e[-1] - rel_e[0])
    summary = (
        f"NEB ({n_frames} images): Ea(fwd) = {ea_fwd:.3f} eV, "
        f"Ea(rev) = {ea_rev:.3f} eV, ΔE = {rxn_e:+.3f} eV"
    )
    return NebProfileResult(
        frame_indices=np.arange(n_frames, dtype=np.int64),
        s_angstrom=s,
        s_norm=s_norm,
        energies=energies,
        rel_energies=rel_e,
        curve_s=curve_s,
        curve_e=curve_e,
        forward_barrier=ea_fwd,
        reverse_barrier=ea_rev,
        reaction_energy=rxn_e,
        saddle_s=saddle_s,
        has_force_tangents=has_forces,
        summary=summary,
    )


# ---- 7. 2-Document Quantitative Comparison ----


@dataclass(frozen=True)
class StructureCompareResult:
    vectors: np.ndarray  # [N, 3] B - A displacement (Å)
    magnitudes: np.ndarray  # [N] Å
    rmsd: float
    max_disp: float
    mean_disp: float
    formula_a: str
    formula_b: str
    lattice_delta: tuple[float, float, float] | None  # (Δa, Δb, Δc) Å
    volume_delta_pct: float | None  # (V_B - V_A) / V_A * 100
    aligned_b_positions: np.ndarray  # [N, 3]
    kabsch_used: bool
    summary: str


def _kabsch_align(pos_a: np.ndarray, pos_b: np.ndarray) -> np.ndarray:
    """Optimally rotate and translate ``pos_b`` onto ``pos_a`` (proper rotation det=+1)."""
    ca = np.mean(pos_a, axis=0)
    cb = np.mean(pos_b, axis=0)
    pa = pos_a - ca
    pb = pos_b - cb
    h = pb.T @ pa
    u, _s, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    return pb @ r.T + ca


def compare_structures(
    struct_a: Mapping[str, Any],
    struct_b: Mapping[str, Any],
    *,
    kabsch: bool = False,
    mic: bool = True,
) -> StructureCompareResult:
    """Compare two structures (e.g. before/after relax or two documents) quantitatively."""
    syms_a = [str(s) for s in (struct_a.get("symbols") or ())]
    syms_b = [str(s) for s in (struct_b.get("symbols") or ())]
    fa, fb = _formula_from_symbols(syms_a), _formula_from_symbols(syms_b)

    pos_a, pos_b, order = _align_ref_positions(struct_a, struct_b)
    if len(pos_a) == 0:
        raise ValueError("Cannot compare empty structures.")
    syms_b_aligned = [syms_b[i] for i in order] if order is not None else syms_b
    if syms_a != syms_b_aligned:
        raise ValueError(
            f"Species ordering mismatch between structures ({fa} vs {fb}); "
            "atoms must match by index or UID."
        )

    cell_a = structure_cell(struct_a)
    cell_b = structure_cell(struct_b)
    pbc_a = _pbc_flags(struct_a, cell_a)
    pbc_b = _pbc_flags(struct_b, cell_b)

    lat_delta: tuple[float, float, float] | None = None
    vol_pct: float | None = None
    if cell_a is not None and cell_b is not None:
        la = np.linalg.norm(cell_a, axis=1)
        lb = np.linalg.norm(cell_b, axis=1)
        lat_delta = (float(lb[0] - la[0]), float(lb[1] - la[1]), float(lb[2] - la[2]))
        va = abs(float(np.linalg.det(cell_a)))
        vb = abs(float(np.linalg.det(cell_b)))
        if va > 1e-12:
            vol_pct = 100.0 * (vb - va) / va

    both_unwrapped = bool(
        (struct_a.get("info") or {}).get("unwrapped")
        and (struct_b.get("info") or {}).get("unwrapped")
    )
    use_kabsch = bool(kabsch) and not (cell_a is not None and any(pbc_a))
    if use_kabsch:
        aligned_b = _kabsch_align(pos_a, pos_b)
        diff = aligned_b - pos_a
    else:
        diff = _periodic_displacement(
            pos_b, pos_a, cell_b if cell_b is not None else cell_a, pbc_b if cell_b is not None else pbc_a,
            cell_a, pbc_a, mic=mic, both_unwrapped=both_unwrapped,
        )
        aligned_b = pos_a + diff

    mags = np.linalg.norm(diff, axis=1)
    rmsd = float(math.sqrt(float(np.mean(mags * mags))))
    max_d = float(np.max(mags))
    mean_d = float(np.mean(mags))
    vol_txt = f", ΔV = {vol_pct:+.2f}%" if vol_pct is not None else ""
    summary = f"Compare ({fa}): RMSD = {rmsd:.3f} Å, max |Δr| = {max_d:.3f} Å{vol_txt}"
    return StructureCompareResult(
        vectors=diff,
        magnitudes=mags,
        rmsd=rmsd,
        max_disp=max_d,
        mean_disp=mean_d,
        formula_a=fa,
        formula_b=fb,
        lattice_delta=lat_delta,
        volume_delta_pct=vol_pct,
        aligned_b_positions=aligned_b,
        kabsch_used=use_kabsch,
        summary=summary,
    )
