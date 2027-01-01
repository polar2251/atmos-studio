"""Pure-core chemical & geometric semantic analyzer and query engine (Qt/OpenGL/Blender-free).

Provides:
- Fast PBC-aware coordination number (CN) calculation (cKDTree for N >= 400)
- Composable declarative atom query language:
  ``elem=Mn & cn<6``, ``within(elem=Mn & cn<6, 2.5) & elem=O``, ``top_layers=2``,
  ``adsorbate``, ``force>0.2``, ``site=Li_4h``, ``within(sel, 3.0)``
- Proactive scientific "Findings" & instant Grill-Me guided decision cards
"""

from __future__ import annotations

from collections import Counter
import logging
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from atmos_studio.core.diagnostics import classify_system
from atmos_studio.core.dimers import detect_dimers
from atmos_studio.core.adsorbates import detect_adsorbate_indices
from atmos_studio.core.profile import summarize_learned_preferences
from atmos_studio.core.topology import ANIONS as _ANIONS
from atmos_studio.core.topology import BondRules, compute_neighbor_lists
from atmos_studio.elements import ALKALI_ALKALINE_METALS, METAL_ELEMENTS

_LOG = logging.getLogger(__name__)


def _pbc_within_radius(
    positions: np.ndarray,
    seed_indices: set[int],
    radius: float,
    *,
    cell: np.ndarray | None = None,
    pbc: Sequence[bool] | None = None,
) -> set[int]:
    """Return all atom indices within ``radius`` Angstroms of any atom in ``seed_indices``."""
    n = len(positions)
    if n == 0 or not seed_indices or not math.isfinite(float(radius)) or float(radius) <= 0.0:
        return set()
    seeds = sorted(i for i in seed_indices if 0 <= i < n)
    if not seeds:
        return set()

    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    work_pos = pos
    r_sq = float(radius) * float(radius)

    has_pbc = cell is not None and pbc is not None and any(bool(x) for x in pbc)
    shifts: list[np.ndarray] = [np.zeros(3, dtype=np.float64)]
    if has_pbc and cell is not None and pbc is not None:
        c_arr = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        det = float(np.linalg.det(c_arr))
        if abs(det) > 1e-9:
            inv_c = np.linalg.inv(c_arr)
            frac = pos @ inv_c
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
                    n_img = min(3, max(1, int(math.ceil((float(radius) + 1e-6) / max(height, 1e-6)))))
                    ranges.append(tuple(range(-n_img, n_img + 1)))
            shifts = [
                sx * c_arr[0] + sy * c_arr[1] + sz * c_arr[2]
                for sx in ranges[0]
                for sy in ranges[1]
                for sz in ranges[2]
            ]
    seed_pos = work_pos[seeds]

    if n >= 200 and np.all(np.isfinite(work_pos)):
        try:
            from scipy.spatial import cKDTree

            img_pos = np.vstack([work_pos + sh for sh in shifts]) if len(shifts) > 1 else work_pos
            img_orig = np.tile(np.arange(n, dtype=np.int32), len(shifts)) if len(shifts) > 1 else np.arange(n, dtype=np.int32)
            tree_img = cKDTree(img_pos)
            tree_seed = cKDTree(seed_pos)
            hits = tree_seed.query_ball_tree(tree_img, r=float(radius) + 1e-6)
            out: set[int] = set()
            for h_list in hits:
                for idx_img in h_list:
                    out.add(int(img_orig[idx_img]))
            return out
        except ImportError:
            pass

    out_np: set[int] = set()
    for sh in shifts:
        diff = (work_pos[None, :, :] + sh[None, None, :]) - seed_pos[:, None, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        _, jj = np.where(dist_sq <= r_sq + 1e-6)
        out_np.update(int(j) for j in jj.tolist())
    return out_np


def _infer_effective_pbc(
    positions: np.ndarray,
    cell: np.ndarray | None,
    pbc: Sequence[bool] | None,
) -> tuple[bool, bool, bool] | None:
    """Return effective PBC flags, inferring lateral periodicity for periodic .cube slabs."""
    if cell is None:
        return None
    if pbc is not None and any(bool(x) for x in pbc):
        flags = [bool(x) for x in list(pbc)[:3]]
        while len(flags) < 3:
            flags.append(False)
        return (flags[0], flags[1], flags[2])
    # Volumetric formats like Gaussian/VASP .cube often store a periodic cell with pbc=[False, False, False]
    if len(positions) < 8:
        return (False, False, False)
    try:
        c_arr = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        det = float(np.linalg.det(c_arr))
        if abs(det) <= 1e-9:
            return (False, False, False)
        frac = positions @ np.linalg.inv(c_arr)
        spans = np.ptp(frac, axis=0)
        if float(spans[0]) >= 0.55 and float(spans[1]) >= 0.55:
            return (True, True, bool(float(spans[2]) >= 0.65))
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return (False, False, False)
    return (False, False, False)


def compute_coordination_numbers(
    neutral: dict[str, Any],
    *,
    tol: float = 1.18,
    max_cutoff: float = 2.85,
    bond_rules: BondRules | None = None,
) -> dict[str, Any]:
    """Compute per-atom coordination numbers and modal CN per element.

    ``bond_rules`` in unified mode replaces the historical ``tol``/``max_cutoff`` cutoffs so CN
    agrees with viewport bonds and polyhedra built from the same rules.
    """
    syms = [str(s) for s in neutral.get("symbols", [])]
    pos = np.asarray(neutral.get("positions", []), dtype=np.float64).reshape(-1, 3) if syms else np.zeros((0, 3))
    n = min(len(syms), len(pos))
    syms = syms[:n]
    pos = pos[:n]
    if n == 0:
        return {"cn": [], "neighbors": [], "by_element_cn": {}, "mode_cn": {}, "defect_indices": []}

    sys_class = classify_system(neutral)
    cell = np.asarray(neutral["cell"], dtype=np.float64).reshape(3, 3) if neutral.get("has_cell") and neutral.get("cell") is not None else None
    pbc = _infer_effective_pbc(pos, cell, neutral.get("pbc")) if cell is not None else None
    if bond_rules is None and isinstance(neutral.get("bond_rules"), dict):
        bond_rules = BondRules.from_dict(neutral["bond_rules"])
    nb_mode = "metal_anion" if sys_class == "oxide_crystal" else "auto"
    neighbors = compute_neighbor_lists(
        syms,
        pos,
        cell=cell,
        pbc=pbc,
        rules=bond_rules,
        legacy_mode=nb_mode,
        legacy_tol=tol,
        legacy_max_cutoff=max_cutoff,
    )
    cn = [len(nb) for nb in neighbors]

    by_el: dict[str, Counter[int]] = {}
    for s, c in zip(syms, cn):
        by_el.setdefault(s, Counter())[c] += 1

    by_element_cn = {el: dict(sorted(cnt.items())) for el, cnt in sorted(by_el.items())}
    mode_cn = {el: max(cnt.items(), key=lambda kv: (kv[1], kv[0]))[0] for el, cnt in by_el.items() if cnt}

    # On periodic slabs with vacuum along c, flat top/bottom surface layers naturally have lower CN than bulk
    # (e.g. CN=9 vs bulk CN=12 on fcc(111)). Compare surface atoms against their own surface-layer modal CN so
    # pristine flat slabs do not report dozens of false-positive "undercoordinated defects".
    surface_expected_cn: dict[int, int] = {}
    if cell is not None and n >= 12 and pbc is not None and pbc[0] and pbc[1]:
        try:
            c_arr = np.asarray(cell, dtype=np.float64).reshape(3, 3)
            c_len = float(np.linalg.norm(c_arr[2]))
            z_span = float(np.ptp(pos[:, 2])) if n else 0.0
            if c_len > 1e-6 and z_span < 0.78 * c_len:
                metal_idxs = [i for i, s in enumerate(syms) if s in METAL_ELEMENTS]
                if len(metal_idxs) >= 12:
                    m_layers = _cluster_z_layers(pos[metal_idxs, 2])
                    real_m_layers = [[metal_idxs[k] for k in lay] for lay in m_layers if len(lay) >= 3]
                    if len(real_m_layers) >= 3:
                        for surf_layer in (real_m_layers[0], real_m_layers[-1]):
                            surf_by_el: dict[str, Counter[int]] = {}
                            for idx in surf_layer:
                                surf_by_el.setdefault(syms[idx], Counter())[cn[idx]] += 1
                            surf_mode = {
                                el: max(cnt.items(), key=lambda kv: (kv[1], kv[0]))[0]
                                for el, cnt in surf_by_el.items()
                                if cnt
                            }
                            for idx in surf_layer:
                                surface_expected_cn[idx] = surf_mode.get(syms[idx], mode_cn.get(syms[idx], 0))
        except (ValueError, TypeError, np.linalg.LinAlgError):
            surface_expected_cn = {}

    # Undercoordinated defect sites: cations/metals with CN strictly below their expected (bulk or surface) modal CN.
    # Exclude mobile alkali/alkaline-earth ions (Li, Na, K...) and finite-molecule perimeter C/N/O atoms; also suppress
    # noisy bulk-wide flags (>25% and >8 atoms of an element) typical of disordered/amorphous MD snapshots.
    is_periodic = bool(cell is not None and pbc is not None and any(bool(x) for x in pbc))
    raw_defects_by_el: dict[str, list[int]] = {}
    el_totals = Counter(syms)
    for i, (s, c) in enumerate(zip(syms, cn)):
        mc = surface_expected_cn.get(i, mode_cn.get(s, 0))
        if mc >= 3 and 0 < c < mc:
            if s in ALKALI_ALKALINE_METALS:
                continue
            if sys_class == "oxide_crystal":
                if s not in _ANIONS:
                    raw_defects_by_el.setdefault(s, []).append(i)
            elif s in METAL_ELEMENTS:
                raw_defects_by_el.setdefault(s, []).append(i)
            elif is_periodic and s not in {"H"}:
                raw_defects_by_el.setdefault(s, []).append(i)

    defect_indices: list[int] = []
    for el_k, idx_list in raw_defects_by_el.items():
        tot_el = max(1, el_totals.get(el_k, len(idx_list)))
        if len(idx_list) > 8 and (len(idx_list) / float(tot_el)) > 0.25:
            continue
        defect_indices.extend(idx_list)
    defect_indices.sort()

    return {
        "cn": cn,
        "neighbors": neighbors,
        "by_element_cn": by_element_cn,
        "mode_cn": mode_cn,
        "defect_indices": defect_indices,
    }


def _cluster_z_layers(z_vals: np.ndarray, bin_tol: float = 0.75) -> list[list[int]]:
    """Group atom indices into horizontal z-layers sorted from bottom (low z) to top (high z)."""
    if len(z_vals) == 0:
        return []
    order = np.argsort(z_vals)
    layers: list[list[int]] = []
    cur_layer: list[int] = [int(order[0])]
    cur_mean = float(z_vals[order[0]])
    for raw_idx in order[1:]:
        idx = int(raw_idx)
        zv = float(z_vals[idx])
        if abs(zv - cur_mean) <= bin_tol:
            cur_layer.append(idx)
            cur_mean = (cur_mean * (len(cur_layer) - 1) + zv) / len(cur_layer)
        else:
            layers.append(cur_layer)
            cur_layer = [idx]
            cur_mean = zv
    if cur_layer:
        layers.append(cur_layer)
    return layers


def _split_top_level(expr: str, sep: str) -> list[str]:
    """Split ``expr`` on ``sep`` only at parenthesis depth 0."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    n = len(expr)
    k = len(sep)
    while i < n:
        ch = expr[i]
        if ch == "(":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0 and expr[i : i + k] == sep:
            parts.append("".join(buf).strip())
            buf = []
            i += k
        else:
            buf.append(ch)
            i += 1
    parts.append("".join(buf).strip())
    return [p for p in parts if p]


def _cmp_float(val: float, op: str, rhs: float) -> bool:
    if op == "<":
        return val < rhs
    if op == "<=":
        return val <= rhs
    if op == ">":
        return val > rhs
    if op == ">=":
        return val >= rhs
    if op in ("==", "="):
        return abs(val - rhs) <= 1e-6
    if op == "!=":
        return abs(val - rhs) > 1e-6
    return False


def _adsorbates(neutral: dict[str, Any], syms: list[str], pos: np.ndarray) -> set[int]:
    cell = neutral.get("cell") if neutral.get("has_cell") else None
    return detect_adsorbate_indices(syms, pos, cell=cell, pbc=neutral.get("pbc") or (True, True, True))


def query_atoms(
    neutral: dict[str, Any] | None,
    query: str,
    *,
    selected: Sequence[int] | None = None,
    cn_data: dict[str, Any] | None = None,
    bond_rules: BondRules | None = None,
    named_selections: Mapping[str, Sequence[int]] | None = None,
) -> list[int]:
    """Evaluate a declarative chemical/geometric query and return sorted matching atom indices.

    Examples:
        - ``elem=Mn & cn<6``
        - ``within(elem=Mn & cn<6, 2.5) & elem=O``
        - ``top_layers=2 | adsorbate``
        - ``force>0.2`` / ``fnorm>0.2`` (force magnitude, eV/A)
        - ``site=Li_4h & z>6.0``
        - ``fc>0.5`` / ``frac_z>0.5`` (fractional coordinates along a, b, c)
        - ``uid=12``, ``type=2``, ``charge<-0.5`` / ``q<-0.5``, ``energy>-3.2``, ``mz<0`` (signed moment)
        - any numeric column of ``neutral["scalars"]`` by name
        - ``@surface & cn<9``, ``within(@adsorbate, 3.0)``, ``not @bulk`` (named atom groups)

    ``magmom`` compares the moment magnitude ``|m|``. Atoms whose scalar value is missing never match.
    A key naming a property this structure does not carry raises ``ValueError``.

    ``@name`` resolves against ``neutral["named_selections"]`` updated by ``named_selections``;
    ``@sel`` always means the current selection. An unknown ``@name`` raises ``ValueError``.
    """
    if not isinstance(neutral, dict):
        return []
    syms = [str(s) for s in neutral.get("symbols", [])]
    pos = np.asarray(neutral.get("positions", []), dtype=np.float64).reshape(-1, 3) if syms else np.zeros((0, 3))
    n = min(len(syms), len(pos))
    if n == 0:
        return []
    syms = syms[:n]
    pos = pos[:n]
    all_idx = set(range(n))
    sel_set = {int(i) for i in (selected or ()) if 0 <= int(i) < n}
    groups: dict[str, set[int]] = {}
    for src in (neutral.get("named_selections"), named_selections):
        if isinstance(src, Mapping):
            for g_name, g_idx in src.items():
                if isinstance(g_idx, (list, tuple, set, frozenset, np.ndarray)):
                    groups[str(g_name)] = {int(i) for i in g_idx if 0 <= int(i) < n}
    site_labels = neutral.get("site_labels")
    sl_list = [str(x or "").strip() for x in site_labels] if isinstance(site_labels, list) and len(site_labels) >= n else None
    cell = np.asarray(neutral["cell"], dtype=np.float64).reshape(3, 3) if neutral.get("has_cell") and neutral.get("cell") is not None else None
    pbc = _infer_effective_pbc(pos, cell, neutral.get("pbc")) if cell is not None else None

    raw_vectors = neutral.get("vectors") if isinstance(neutral.get("vectors"), dict) else {}
    raw_forces = neutral.get("forces")
    if raw_forces is None:
        raw_forces = raw_vectors.get("forces")
    force_norms: np.ndarray | None = None
    if raw_forces is not None:
        try:
            f_arr = np.asarray(raw_forces, dtype=np.float64).reshape(-1, 3)
            if len(f_arr) >= n:
                force_norms = np.linalg.norm(f_arr[:n], axis=1)
        except (ValueError, TypeError):
            force_norms = None

    raw_mags = neutral.get("magmoms")
    if raw_mags is None:
        raw_mags = raw_vectors.get("magmoms")
    mag_arr: np.ndarray | None = None
    mz_arr: np.ndarray | None = None
    if raw_mags is not None:
        try:
            m_arr = np.asarray(raw_mags, dtype=np.float64)
            # (N,) collinear scalars -> |m|; (N, 3) vectors (incl. promoted [0, 0, m]) -> ||m||.
            # Never flatten (N, 3) into (3N,): that would read components instead of atoms.
            if m_arr.ndim == 1 and len(m_arr) >= n:
                mag_arr = np.abs(m_arr[:n])
                mz_arr = m_arr[:n]
            elif m_arr.ndim == 2 and m_arr.shape[1] == 3 and len(m_arr) >= n:
                mag_arr = np.linalg.norm(m_arr[:n], axis=1)
                mz_arr = m_arr[:n, 2]
        except (ValueError, TypeError):
            mag_arr = None
            mz_arr = None

    # Per-atom scalar columns (``None`` entries become NaN and never match a comparison)
    raw_scalars = neutral.get("scalars") if isinstance(neutral.get("scalars"), dict) else {}
    scalar_cols: dict[str, Any] = {
        str(k): v for k, v in raw_scalars.items() if isinstance(v, (list, tuple, np.ndarray)) and len(v) >= n
    }

    def _scalar_array(name: str) -> np.ndarray:
        vals = list(scalar_cols[name])[:n]
        return np.asarray([np.nan if v is None else float(v) for v in vals], dtype=np.float64)

    def _find_scalar(*names: str) -> str | None:
        for nm in names:
            if nm in scalar_cols:
                return nm
        low_map = {k.lower(): k for k in scalar_cols}
        for nm in names:
            if nm.lower() in low_map:
                return low_map[nm.lower()]
        return None

    def _missing(prop: str) -> ValueError:
        return ValueError(f"Property {prop!r} is not present in this structure")

    def _select_by(values: np.ndarray, op: str, rhs: float) -> set[int]:
        return {i for i in range(n) if math.isfinite(float(values[i])) and _cmp_float(float(values[i]), op, rhs)}

    cn_cache: dict[str, Any] | None = cn_data
    layers_cache: list[list[int]] | None = None

    def _get_cn() -> dict[str, Any]:
        nonlocal cn_cache
        if cn_cache is None:
            cn_cache = compute_coordination_numbers(neutral, bond_rules=bond_rules)
        return cn_cache

    def _get_layers() -> list[list[int]]:
        nonlocal layers_cache
        if layers_cache is None:
            layers_cache = _cluster_z_layers(pos[:, 2])
        return layers_cache

    def _eval(expr_raw: str, depth_lvl: int = 0) -> set[int]:
        if depth_lvl > 32:
            raise ValueError("Semantic query exceeds maximum nesting depth (32).")
        s = expr_raw.strip()
        if len(s) > 512:
            raise ValueError("Semantic query exceeds maximum length (512 chars).")
        if not s:
            raise ValueError("Empty operand in semantic query.")

        # Strip wrapping parens if balanced around the full expression
        while s.startswith("(") and s.endswith(")"):
            depth = 0
            balanced = True
            for k_i, ch in enumerate(s):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and k_i < len(s) - 1:
                        balanced = False
                        break
            if balanced and depth == 0:
                s = s[1:-1].strip()
            else:
                break

        # Split helper preserving empty operands to reject malformed 'elem=Mn |'
        def _split_strict(txt: str, sep: str) -> list[str]:
            parts_s: list[str] = []
            buf_s: list[str] = []
            dp = 0
            for ch in txt:
                if ch == "(":
                    dp += 1
                    buf_s.append(ch)
                elif ch == ")":
                    dp = max(0, dp - 1)
                    buf_s.append(ch)
                elif ch == sep and dp == 0:
                    parts_s.append("".join(buf_s).strip())
                    buf_s = []
                else:
                    buf_s.append(ch)
            parts_s.append("".join(buf_s).strip())
            return parts_s

        # OR (lowest precedence)
        or_parts = _split_strict(s, "|")
        if len(or_parts) > 1:
            if any(not p for p in or_parts):
                raise ValueError(f"Missing operand around '|' in query: {s!r}")
            out: set[int] = set()
            for p in or_parts:
                out |= _eval(p, depth_lvl + 1)
            return out

        # AND
        and_parts = _split_strict(s, "&")
        if len(and_parts) > 1:
            if any(not p for p in and_parts):
                raise ValueError(f"Missing operand around '&' in query: {s!r}")
            out_a = set(all_idx)
            for p in and_parts:
                out_a &= _eval(p, depth_lvl + 1)
            return out_a

        # NOT
        if s.startswith("!") or s.lower().startswith("not "):
            sub = s[1:].strip() if s.startswith("!") else s[4:].strip()
            return all_idx - _eval(sub, depth_lvl + 1)

        low = s.lower()

        # within(<subquery>, <radius>) — split on the LAST top-level comma so 'within(elem=Mn,O, 2.5)' works
        if low.startswith("within(") and s.endswith(")"):
            inner = s[7:-1].strip()
            dp = 0
            last_comma = -1
            for k_i, ch in enumerate(inner):
                if ch == "(":
                    dp += 1
                elif ch == ")":
                    dp = max(0, dp - 1)
                elif ch == "," and dp == 0:
                    last_comma = k_i
            if last_comma > 0:
                sub_q = inner[:last_comma].strip()
                rad_str = inner[last_comma + 1 :].strip()
                try:
                    rad = float(rad_str.rstrip("aAÅ"))
                except ValueError as exc:
                    raise ValueError(f"Invalid radius in within(): {rad_str!r}") from exc
                if not math.isfinite(rad) or rad <= 0.0:
                    raise ValueError(f"Radius in within() must be finite and > 0, got {rad_str!r}")
                seeds = _eval(sub_q, depth_lvl + 1)
                return _pbc_within_radius(pos, seeds, rad, cell=cell, pbc=pbc)
            raise ValueError(f"within() expects 2 arguments (subquery, radius_A), got: {s!r}")

        # dimer / dimer(EL) / dimer(EL, CUTOFF) / dimer(EL, MIN, CUTOFF)
        ghost_start_q = neutral.get("ghost_start_index")
        ghost_idx_q = int(ghost_start_q) if ghost_start_q is not None else None
        if low in ("dimer", "dimers"):
            d_hits = detect_dimers(
                syms,
                pos,
                element="O",
                min_dist=0.85,
                cutoff=1.65,
                cell=cell,
                pbc=pbc,
                ghost_start_index=ghost_idx_q,
                include_pbc=True,
            )
            out_d: set[int] = set()
            for item in d_hits:
                out_d.add(int(item["i"]))
                out_d.add(int(item["j"]))
            return out_d
        if low.startswith("dimer(") and s.endswith(")"):
            inner_d = s[6:-1].strip()
            d_parts = [p.strip() for p in inner_d.split(",") if p.strip()]
            if not (1 <= len(d_parts) <= 3):
                raise ValueError(f"dimer() expects 1 to 3 arguments (element[, min_dist], cutoff), got: {s!r}")
            d_el = d_parts[0]
            try:
                if len(d_parts) == 1:
                    d_min, d_cut = 0.85, 1.65
                elif len(d_parts) == 2:
                    d_cut = float(d_parts[1].rstrip("aAÅ"))
                    d_min = min(0.85, max(0.05, d_cut * 0.5))
                else:
                    d_min = float(d_parts[1].rstrip("aAÅ"))
                    d_cut = float(d_parts[2].rstrip("aAÅ"))
            except ValueError as exc:
                raise ValueError(f"Invalid numeric argument in dimer(): {s!r}") from exc
            if not (math.isfinite(d_min) and math.isfinite(d_cut)) or d_min <= 0.0 or d_min >= d_cut or d_cut > 4.0:
                raise ValueError(f"Invalid dimer() distance range [{d_min}, {d_cut}] in {s!r}")
            d_hits = detect_dimers(
                syms,
                pos,
                element=d_el,
                min_dist=d_min,
                cutoff=d_cut,
                cell=cell,
                pbc=pbc,
                ghost_start_index=ghost_idx_q,
                include_pbc=True,
            )
            out_d2: set[int] = set()
            for item in d_hits:
                out_d2.add(int(item["i"]))
                out_d2.add(int(item["j"]))
            return out_d2

        # Keyword atoms
        if low in ("all", "*"):
            return set(all_idx)
        if low in ("sel", "@sel", "selected"):
            return set(sel_set)
        if s.startswith("@"):
            g_key = s[1:].strip()
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", g_key):
                raise ValueError(f"Invalid named selection token {s!r}")
            if g_key not in groups:
                avail_g = ", ".join(f"@{g}" for g in sorted(groups)) or "none"
                raise ValueError(f"Unknown named selection {s!r} (defined: {avail_g})")
            return set(groups[g_key])
        if low in ("adsorbate", "adsorbates", "ads"):
            try:
                return _adsorbates(neutral, syms, pos)
            except (ValueError, TypeError):
                return set()
        if low in ("defect", "defects", "undercoordinated"):
            return set(_get_cn().get("defect_indices", []))
        if low in ("metal", "metals"):
            return {i for i, sym in enumerate(syms) if sym in METAL_ELEMENTS}
        if low in ("anion", "anions"):
            return {i for i, sym in enumerate(syms) if sym in _ANIONS}

        # Comparison predicates: key op val
        m_cmp = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*(==|!=|<=|>=|=|<|>)\s*(.+)$", s)
        if not m_cmp:
            raise ValueError(f"Unsupported semantic query token: {s!r}")
        key_raw = m_cmp.group(1).strip()
        key = key_raw.lower()
        op = m_cmp.group(2).strip()
        val_raw = m_cmp.group(3).strip()

        if key in ("elem", "element", "symbol", "el"):
            wanted = {t.strip() for t in val_raw.split(",") if t.strip()}
            if op == "!=":
                return {i for i, sym in enumerate(syms) if sym not in wanted}
            return {i for i, sym in enumerate(syms) if sym in wanted}

        if key in ("site", "site_label"):
            if sl_list is None:
                raise _missing("site_labels")
            wanted_s = {t.strip() for t in val_raw.split(",") if t.strip()}
            if op == "!=":
                return {i for i in range(n) if sl_list[i] not in wanted_s}
            return {i for i in range(n) if sl_list[i] in wanted_s}

        if key in ("idx", "index", "indices"):
            chosen: set[int] = set()
            for part in val_raw.split(","):
                pt = part.strip()
                if ".." in pt:
                    a_s, b_s = pt.split("..", 1)
                    lo, hi = int(a_s.strip()), int(b_s.strip())
                    chosen.update(i for i in range(max(0, lo), min(n, hi + 1)))
                elif pt:
                    iv = int(pt)
                    if 0 <= iv < n:
                        chosen.add(iv)
            return (all_idx - chosen) if op == "!=" else chosen

        if key == "cn":
            rhs_cn = float(val_raw)
            cn_vals = _get_cn()["cn"]
            return {i for i, c in enumerate(cn_vals) if _cmp_float(float(c), op, rhs_cn)}

        if key in ("x", "y", "z"):
            axis = {"x": 0, "y": 1, "z": 2}[key]
            rhs_c = float(val_raw.rstrip("aAÅ"))
            return {i for i in range(n) if _cmp_float(float(pos[i, axis]), op, rhs_c)}

        if key in ("top_layers", "top_layer"):
            k_lay = max(1, int(val_raw))
            layers = _get_layers()
            out_l: set[int] = set()
            for lay in layers[-k_lay:]:
                out_l.update(lay)
            return out_l

        if key in ("bottom_layers", "bottom_layer"):
            k_lay = max(1, int(val_raw))
            layers = _get_layers()
            out_l2: set[int] = set()
            for lay in layers[:k_lay]:
                out_l2.update(lay)
            return out_l2

        if key in ("force", "forces", "fnorm"):
            if raw_forces is None:
                raise _missing("forces")
            if force_norms is None:
                return set()
            return _select_by(force_norms, op, float(val_raw))

        if key in ("magmom", "magmoms", "mag"):
            if raw_mags is None:
                sc_mag_abs = _find_scalar("magmom")
                if sc_mag_abs is not None:
                    return _select_by(np.abs(_scalar_array(sc_mag_abs)), op, float(val_raw))
                raise _missing("magmoms")
            if mag_arr is None:
                return set()
            return _select_by(mag_arr, op, float(val_raw))

        if key == "mz":
            sc_mag = _find_scalar("magmom")
            if sc_mag is not None:
                return _select_by(_scalar_array(sc_mag), op, float(val_raw))
            if raw_mags is None:
                raise _missing("magmoms")
            if mz_arr is None:
                return set()
            return _select_by(mz_arr, op, float(val_raw))

        if key == "uid":
            raw_uids = neutral.get("uids")
            uid_vals = (
                np.asarray(raw_uids[:n], dtype=np.float64)
                if isinstance(raw_uids, (list, tuple, np.ndarray)) and len(raw_uids) >= n
                else np.arange(n, dtype=np.float64)
            )
            return _select_by(uid_vals, op, float(val_raw))

        frac_axis = {"frac_x": 0, "frac_y": 1, "frac_z": 2, "fa": 0, "fb": 1, "fc": 2}.get(key)
        if frac_axis is not None:
            if cell is None or abs(float(np.linalg.det(cell))) <= 1e-9:
                raise _missing("cell")
            raw_origin = neutral.get("origin")
            origin = np.zeros(3, dtype=np.float64) if raw_origin is None else np.asarray(raw_origin, dtype=np.float64).reshape(3)
            frac = (pos - origin) @ np.linalg.inv(cell)
            return _select_by(frac[:, frac_axis], op, float(val_raw))

        scalar_aliases: dict[str, tuple[str, ...]] = {
            "q": ("charge",),
            "charge": ("charge",),
            "charges": ("charge",),
            "energy": ("energy",),
            "energies": ("energy",),
            "pe": ("energy",),
            "type": ("type",),
            "mol_id": ("mol_id",),
            "molid": ("mol_id",),
            "tag": ("tags",),
            "tags": ("tags",),
            "mass": ("mass",),
            "masses": ("mass",),
        }
        sc_name = _find_scalar(*scalar_aliases.get(key, (key_raw,)))
        if sc_name is not None:
            return _select_by(_scalar_array(sc_name), op, float(val_raw))
        if key in scalar_aliases:
            raise _missing(scalar_aliases[key][0])
        avail = ", ".join(sorted(scalar_cols)) or "none"
        raise ValueError(f"Unknown query key {key_raw!r} (per-atom scalar columns: {avail})")

    # Normalize textual boolean words outside identifiers
    norm_q = re.sub(r"\s+and\s+", " & ", str(query or "").strip(), flags=re.IGNORECASE)
    norm_q = re.sub(r"\s+or\s+", " | ", norm_q, flags=re.IGNORECASE)
    return sorted(_eval(norm_q))


def analyze_structure_semantics(
    neutral: dict[str, Any] | None,
    *,
    selected: Sequence[int] | None = None,
    language: str = "auto",
    bond_rules: BondRules | None = None,
) -> dict[str, Any]:
    """Inspect an atomic structure and generate compact stats + proactive Findings proposals."""
    is_ko = str(language or "auto").strip().lower() == "ko"
    if not isinstance(neutral, dict) or not neutral.get("symbols"):
        return {
            "sys_class": "other",
            "atom_count": 0,
            "by_element_cn": {},
            "mode_cn": {},
            "n_layers": 0,
            "findings": [],
            "summary_tokens": {},
        }

    syms = [str(s) for s in neutral.get("symbols", [])]
    pos = np.asarray(neutral.get("positions", []), dtype=np.float64).reshape(-1, 3)
    n = min(len(syms), len(pos))
    syms = syms[:n]
    pos = pos[:n]
    sys_class = classify_system(neutral)
    cn_data = compute_coordination_numbers(neutral, bond_rules=bond_rules)
    layers = _cluster_z_layers(pos[:, 2])

    findings: list[dict[str, Any]] = []
    has_volumetric = isinstance(neutral.get("volumetric"), dict) and bool(neutral.get("volumetric"))

    # Finding A: Adsorbate / active surface species (also checked on volumetric slab cubes like CO/Pt(111))
    ads: list[int] = []
    if sys_class in ("slab_adsorbate", "slab", "oxide_crystal", "volumetric"):
        try:
            ads = sorted(_adsorbates(neutral, syms, pos))
        except (ValueError, TypeError):
            ads = []
    ads_finding: dict[str, Any] | None = None
    if ads and len(ads) <= max(12, n // 4):
        ads_formula = "".join(f"{el}{c if c > 1 else ''}" for el, c in sorted(Counter(syms[i] for i in ads).items()))
        ads_shell_q = "within(adsorbate, 2.8)"
        ads_shell = query_atoms(neutral, ads_shell_q, cn_data=cn_data)
        acts: list[dict[str, Any]] = [
            {"action": "set_display", "atom_style": "Ball and Stick"},
            {"action": "select_atoms", "mode": "indices", "indices": ads_shell},
            {"action": "set_opacity", "opacity": 0.35, "fade_unselected": True, "show_selection_outline": False},
        ]
        if len(ads) == 2:
            acts.append({"action": "set_annotations", "items": [{"kind": "distance", "indices": [ads[0], ads[1]]}]})
        if is_ko:
            title_ads = (
                f"흡착물 {ads_formula} + 등치면 ({len(ads)}원자)"
                if has_volumetric
                else f"표면 흡착물 {ads_formula} ({len(ads)}원자)"
            )
            detail_ads = "흡착물과 결합 인접 원자를 Ball-and-Stick으로 강조하고 하부 슬랩을 부드럽게 페이드합니다."
        else:
            title_ads = (
                f"Adsorbate {ads_formula} + isosurface ({len(ads)} atoms)"
                if has_volumetric
                else f"Surface adsorbate {ads_formula} ({len(ads)} atoms)"
            )
            detail_ads = "Spotlight adsorbate & binding neighbors in Ball-and-Stick, fade subsurface slab gently."
        ads_finding = {
            "id": "adsorbate_active_site",
            "title": title_ads,
            "detail": detail_ads,
            "query": ads_shell_q,
            "indices": ads_shell,
            "core_indices": ads,
            "recommended": False,
            "actions": acts,
        }

    # Finding B: Undercoordinated / defect sites (clean academic highlight, no neon light halo)
    defects = list(cn_data.get("defect_indices", []))
    defect_finding: dict[str, Any] | None = None
    if defects:
        d_syms = Counter(syms[i] for i in defects)
        top_el, top_cnt = d_syms.most_common(1)[0]
        mode_c = cn_data["mode_cn"].get(top_el, 6)
        shell_q = f"within(elem={top_el} & cn<{mode_c}, 2.6)"
        shell_idxs = query_atoms(neutral, shell_q, cn_data=cn_data)
        defect_acts: list[dict[str, Any]] = [
            {"action": "set_display", "atom_style": "Ball and Stick"},
            {"action": "select_atoms", "mode": "indices", "indices": shell_idxs},
            {"action": "set_opacity", "opacity": 0.25, "fade_unselected": True, "show_selection_outline": False},
        ]
        if len(defects) <= 12:
            defect_acts.append({"action": "set_element_colors", "indices": defects, "color": "#2B8C9E"})
        defect_finding = {
            "id": "undercoordinated_defects",
            "title": (
                f"저배위 {top_el} 결함 사이트 {len(defects)}개 (CN < {mode_c})"
                if is_ko
                else f"{len(defects)} undercoordinated {top_el} site(s) (CN < {mode_c})"
            ),
            "detail": (
                f"저배위 {top_el} {top_cnt}개와 2.6 Å 배위 껍질을 강조하고 벌크를 25%로 페이드합니다."
                if is_ko
                else f"Highlight {top_cnt} undercoordinated {top_el} + 2.6 A coordination shell, fade bulk to 25%."
            ),
            "query": shell_q,
            "indices": shell_idxs,
            "core_indices": defects,
            "recommended": False,
            "actions": defect_acts,
        }

    # Finding 0: Single-Atom Catalyst / Isolated Active Metal Center (e.g. CoN4-graphene, FeN4, metal complex)
    active_metal_finding: dict[str, Any] | None = None
    active_metals = [i for i, s in enumerate(syms) if s in METAL_ELEMENTS and s not in ALKALI_ALKALINE_METALS]
    if sys_class != "oxide_crystal" and 1 <= len(active_metals) <= 4 and n >= 12 and len(active_metals) * 10 <= n:
        nb_lists = cn_data.get("neighbors") or []
        coord_set: set[int] = set()
        for mi in active_metals:
            if 0 <= mi < len(nb_lists):
                coord_set.update(int(j) for j in nb_lists[mi] if 0 <= int(j) < n)
        coord_ligands = sorted(j for j in coord_set if j not in active_metals)
        if coord_ligands:
            m_counts = Counter(syms[i] for i in active_metals)
            l_counts = Counter(syms[i] for i in coord_ligands)
            m_formula = "".join(f"{el}{c if c > 1 else ''}" for el, c in sorted(m_counts.items()))
            l_formula = "".join(f"{el}{c if c > 1 else ''}" for el, c in sorted(l_counts.items()))
            motif = f"{m_formula}{l_formula}"
            core_shell = sorted(set(active_metals) | set(coord_ligands))
            m_elems_csv = ",".join(sorted(m_counts.keys()))
            active_metal_finding = {
                "id": "active_metal_center",
                "title": (
                    f"활성 금속 중심 {motif} (금속 {len(active_metals)} + 배위 {len(coord_ligands)}원자)"
                    if is_ko
                    else f"Active metal center {motif} ({len(active_metals)} metal + {len(coord_ligands)} ligands)"
                ),
                "detail": (
                    f"{motif} 배위 활성점을 Ball-and-Stick으로 강조하고 지지체를 35%로 부드럽게 페이드합니다."
                    if is_ko
                    else f"Spotlight {motif} coordination site in Ball-and-Stick and gently fade support to 35%."
                ),
                "query": f"within(elem={m_elems_csv}, 2.4)",
                "indices": core_shell,
                "core_indices": active_metals,
                "recommended": False,
                "actions": [
                    {"action": "set_display", "atom_style": "Ball and Stick"},
                    {"action": "select_atoms", "mode": "indices", "indices": core_shell},
                    {"action": "set_opacity", "opacity": 0.35, "fade_unselected": True, "show_selection_outline": False},
                ],
            }

    # Prioritize active metal center (SAC), adsorbate + isosurface, then defects
    if active_metal_finding is not None and not has_volumetric:
        findings.append(active_metal_finding)
    if ads_finding is not None and (has_volumetric or defect_finding is None):
        findings.append(ads_finding)
        if active_metal_finding is not None and active_metal_finding not in findings:
            findings.append(active_metal_finding)
        if defect_finding is not None:
            findings.append(defect_finding)
    else:
        if defect_finding is not None:
            findings.append(defect_finding)
        if ads_finding is not None:
            findings.append(ads_finding)
        if active_metal_finding is not None and active_metal_finding not in findings:
            findings.append(active_metal_finding)
    if findings:
        findings[0]["recommended"] = True

    # Finding 3: Force spikes (if forces are present)
    raw_f = neutral.get("forces")
    if raw_f is not None:
        try:
            f_arr = np.asarray(raw_f, dtype=np.float64).reshape(-1, 3)[:n]
            f_norm = np.linalg.norm(f_arr, axis=1)
            f_max = float(np.max(f_norm)) if len(f_norm) else 0.0
            f_med = float(np.median(f_norm)) if len(f_norm) else 0.0
            thresh = max(0.15, f_med * 2.5)
            hot = [int(i) for i in np.where(f_norm >= thresh)[0].tolist()]
            if hot and f_max >= 0.15:
                findings.append(
                    {
                        "id": "force_spikes",
                        "title": (
                            f"고힘(Force) 원자 {len(hot)}개 (최대 {f_max:.2f} eV/Å)"
                            if is_ko
                            else f"{len(hot)} high-force atom(s) (max {f_max:.2f} eV/A)"
                        ),
                        "detail": (
                            "힘 벡터 화살표를 크기별 색상으로 켜고 큰 힘이 걸린 원자를 강조합니다."
                            if is_ko
                            else "Enable force vector arrows colored by magnitude and highlight high-force sites."
                        ),
                        "query": f"force>={thresh:.2f}",
                        "indices": hot,
                        "core_indices": hot,
                        "recommended": not bool(findings),
                        "actions": [
                            {"action": "set_display", "vectors": "forces", "vector_colormap": "teal_burgundy"},
                            {"action": "select_atoms", "mode": "indices", "indices": hot},
                            {"action": "set_opacity", "opacity": 0.30, "fade_unselected": True, "show_selection_outline": False},
                        ],
                    }
                )
        except (ValueError, TypeError, ZeroDivisionError):
            pass

    # Finding 4: Multi-site Wyckoff labels (e.g. Li_2b / Li_2c / Li_4h in Li2MnO3) or Top Surface Layers
    sl_raw = neutral.get("site_labels")
    uniq_sites = sorted({str(x).strip() for x in sl_raw if str(x or "").strip()}) if isinstance(sl_raw, list) else []
    if len(uniq_sites) >= 3 and sys_class == "oxide_crystal":
        findings.append(
            {
                "id": "oxide_polyhedra_sites",
                "title": (
                    f"산화물 다면체 + Wyckoff 사이트 {len(uniq_sites)}종"
                    if is_ko
                    else f"Oxide polyhedra + {len(uniq_sites)} Wyckoff site classes"
                ),
                "detail": (
                    "배위 다면체를 켜고 논문용 흰 배경과 스케일 바를 적용합니다."
                    if is_ko
                    else "Show coordination polyhedra with journal white backdrop and scale bar."
                ),
                "query": "all",
                "indices": list(range(n)),
                "core_indices": [],
                "recommended": not bool(findings),
                "actions": [
                    {"action": "set_polyhedra", "enabled": True, "alpha": 0.42},
                    {"action": "set_display", "backdrop": "White", "show_scale_bar": True, "show_legend": True},
                ],
            }
        )
    elif len(layers) >= 4:
        # Only propose top surface layers for actual layered slabs with vacuum along c (never disordered 3D MD boxes!)
        is_layered_slab = False
        if bool(neutral.get("has_cell", False)) and neutral.get("cell") is not None:
            try:
                c_arr = np.asarray(neutral["cell"], dtype=np.float64).reshape(3, 3)
                c_len = float(np.linalg.norm(c_arr[2]))
                z_span = float(np.ptp(pos[:, 2])) if n else 0.0
                if c_len > 1e-6 and z_span < 0.78 * c_len:
                    is_layered_slab = True
            except (ValueError, TypeError):
                is_layered_slab = False
        elif sys_class in ("slab", "slab_adsorbate"):
            is_layered_slab = True

        ads_set = set(ads)
        slab_pool = [i for i in range(n) if i not in ads_set]
        slab_layers = (
            [[slab_pool[k] for k in lay] for lay in _cluster_z_layers(pos[slab_pool, 2])]
            if len(slab_pool) >= 4
            else layers
        )
        top2 = sorted(set(i for lay in slab_layers[-2:] for i in lay) | ads_set)
        if is_layered_slab and 4 <= len(slab_layers) <= 12 and len(top2) >= max(4, int(n * 0.10)):
            findings.append(
                {
                    "id": "surface_top_layers",
                    "title": (
                        f"상단 표면 2층 ({len(top2)}/{n}원자, 총 {len(slab_layers)}층)"
                        if is_ko
                        else f"Top 2 surface layers ({len(top2)}/{n} atoms across {len(slab_layers)} layers)"
                    ),
                    "detail": (
                        "상단 2개 표면층(흡착물 포함)을 강조하고 하부 벌크를 25%로 페이드합니다."
                        if is_ko
                        else "Isolate top 2 surface layers (plus any adsorbate) and fade subsurface bulk to 25%."
                    ),
                    "query": "top_layers=2",
                    "indices": top2,
                    "core_indices": top2,
                    "recommended": not bool(findings),
                    "actions": [
                        {"action": "select_atoms", "mode": "indices", "indices": top2},
                        {"action": "set_opacity", "opacity": 0.25, "fade_unselected": True, "show_selection_outline": False},
                    ],
                }
            )

    # Finding 5: Homonuclear O-O dimers (peroxide / superoxide / trapped O2)
    o_dimers: list[dict[str, Any]] = []
    if sum(1 for sym in syms if sym == "O") >= 2:
        raw_cell_d = neutral.get("cell") if bool(neutral.get("has_cell", False)) else None
        cell_d = None
        if raw_cell_d is not None:
            try:
                c_tmp = np.asarray(raw_cell_d, dtype=np.float64).reshape(3, 3)
                if abs(float(np.linalg.det(c_tmp))) > 1e-9:
                    cell_d = c_tmp
            except (ValueError, TypeError, np.linalg.LinAlgError):
                cell_d = None
        pbc_d = _infer_effective_pbc(pos, cell_d, neutral.get("pbc"))
        try:
            raw_ghost_d = neutral.get("ghost_start_index")
            o_dimers = detect_dimers(
                syms,
                pos,
                element="O",
                min_dist=0.85,
                cutoff=1.65,
                cell=cell_d,
                pbc=pbc_d,
                ghost_start_index=int(raw_ghost_d) if raw_ghost_d is not None else None,
                include_pbc=True,
            )
        except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
            _LOG.debug("Semantic O-O dimer detection skipped: %s", exc)
            o_dimers = []
        if o_dimers:
            d_counts = Counter(str(d["species"]) for d in o_dimers)
            d_parts_txt = ", ".join(f"{cnt} {sp}" for sp, cnt in sorted(d_counts.items()))
            d_lo = float(o_dimers[0]["distance_A"])
            d_hi = float(o_dimers[-1]["distance_A"])
            d_span = f"{d_lo:.2f}" if abs(d_hi - d_lo) < 0.01 else f"{d_lo:.2f}–{d_hi:.2f}"
            d_core = sorted({int(d["i"]) for d in o_dimers} | {int(d["j"]) for d in o_dimers})
            d_shell_q = "within(dimer(O, 1.65), 2.6)"
            d_shell = query_atoms(neutral, d_shell_q, cn_data=cn_data)
            for prev_f in findings:
                prev_f["recommended"] = False
            findings.insert(
                0,
                {
                    "id": "o_o_dimers",
                    "title": (
                        f"산소 다이머 {len(o_dimers)}쌍 감지 ({d_parts_txt}; {d_span} Å)"
                        if is_ko
                        else f"{len(o_dimers)} O-O dimer(s) detected ({d_parts_txt}; {d_span} A)"
                    ),
                    "detail": (
                        "다중결합 실린더와 반투명 캡슐 외피, 거리 라벨로 O–O 다이머를 강조합니다."
                        if is_ko
                        else "Highlight O-O dimers with multi-order bond cylinders, translucent capsules, and distance labels."
                    ),
                    "query": "dimer(O, 1.65)",
                    "indices": d_shell,
                    "core_indices": d_core,
                    "recommended": True,
                    "actions": [
                        {
                            "action": "set_dimers",
                            "enabled": True,
                            "element": "O",
                            "cutoff": 1.65,
                            "bond_order": "auto",
                            "envelope": True,
                            "show_distance": True,
                        }
                    ],
                },
            )

    summary_tokens = {
        "sys_class": sys_class,
        "mode_cn": cn_data["mode_cn"],
        "undercoordinated_count": len(defects),
        "adsorbate_count": len(ads),
        "o_o_dimer_count": len(o_dimers),
        "z_layers": len(layers),
        "top_finding": findings[0]["title"] if findings else "",
    }
    return {
        "sys_class": sys_class,
        "language": "ko" if is_ko else "en",
        "atom_count": n,
        "by_element_cn": cn_data["by_element_cn"],
        "mode_cn": cn_data["mode_cn"],
        "n_layers": len(layers),
        "dimers": [
            {
                "i": int(d["i"]),
                "j": int(d["j"]),
                "element": str(d["element"]),
                "distance_A": float(d["distance_A"]),
                "species": str(d["species"]),
                "order_auto": int(d["order_auto"]),
                "is_pbc": bool(d["is_pbc"]),
            }
            for d in o_dimers[:32]
        ],
        "findings": findings[:4],
        "summary_tokens": summary_tokens,
    }


def build_guided_proposals(
    neutral: dict[str, Any] | None,
    *,
    profile: dict[str, Any] | None = None,
    selected: Sequence[int] | None = None,
    semantics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build 2-3 instant Grill-Me multiple-choice decision cards tailored to structure + Research Profile."""
    prof = profile if isinstance(profile, dict) else {}
    target_journal = str(prof.get("target_journal") or "").strip()
    lang = str(prof.get("language") or "auto").strip().lower()
    is_korean = lang == "ko"
    if isinstance(semantics, dict) and (not is_korean or semantics.get("language") == "ko"):
        sem = semantics
    else:
        sem = analyze_structure_semantics(neutral, selected=selected, language=lang)

    # Step 1: Scientific Focus
    focus_opts: list[dict[str, Any]] = []
    for f in sem.get("findings", [])[:3]:
        focus_opts.append(
            {
                "id": f["id"],
                "label": f["title"],
                "detail": f["detail"],
                "recommended": bool(f.get("recommended", False)),
                "actions": list(f.get("actions", [])),
                "prompt_hint": (
                    f"{f['title']} 강조 ({f['detail']})"
                    if is_korean
                    else f"Focus on {f['title']}: {f['detail']}"
                ),
            }
        )
    if selected:
        focus_opts.insert(
            0,
            {
                "id": "focus_selected",
                "label": (
                    f"현재 선택한 원자 {len(selected)}개 강조"
                    if is_korean
                    else f"Spotlight currently selected {len(selected)} atom(s)"
                ),
                "detail": (
                    "선택한 원자를 선명하게 유지하고 나머지 원자를 25%로 페이드합니다."
                    if is_korean
                    else "Keep selected atoms vivid and fade remaining atoms to 25%."
                ),
                "recommended": True,
                "actions": [
                    {"action": "set_opacity", "opacity": 0.25, "fade_unselected": True, "show_selection_outline": False},
                ],
                "prompt_hint": (
                    "현재 선택한 원자들을 강조하고 나머지를 부드럽게 페이드해줘."
                    if is_korean
                    else "Spotlight the currently selected atoms and fade unselected bulk."
                ),
            },
        )
        for o in focus_opts[1:]:
            o["recommended"] = False
    if not focus_opts:
        focus_opts.append(
            {
                "id": "full_clean",
                "label": "전체 구조 깔끔하게 보기" if is_korean else "Full structure overview (clean framing)",
                "detail": (
                    "구조 전체가 잘리지 않도록 균형 잡힌 구도로 맞춥니다."
                    if is_korean
                    else "Show complete structure with balanced scale and clean camera framing."
                ),
                "recommended": True,
                "actions": [{"action": "set_camera", "fit": True}],
                "prompt_hint": (
                    "전체 구조가 깔끔하게 보이는 대표 그림으로 정리해줘."
                    if is_korean
                    else "Create a clean full-structure overview figure."
                ),
            }
        )

    # Step 2: Style & Journal Tone (respecting explicit Research Profile + auto-learned habits!)
    learned_pref = summarize_learned_preferences(prof).get("preferred", {})
    explicit_bd = str(prof.get("preferred_backdrop") or "Auto").strip().lower()
    explicit_pal = str(prof.get("preferred_palette") or "Auto").strip().lower()
    learned_bd = str(learned_pref.get("backdrop") or "").strip().lower()
    learned_style_id = str(learned_pref.get("proposal_style") or "").strip().lower()
    prefer_dark = (
        explicit_bd == "dark"
        or (
            explicit_bd == "auto"
            and (
                learned_style_id == "studio_dark"
                or learned_bd == "dark"
                or "slide" in target_journal.lower()
                or "ppt" in target_journal.lower()
                or "dark" in str(prof.get("preferred_style_notes") or "").lower()
            )
        )
    )
    journal_tag = target_journal or "ACS / Nature Journal"
    journal_act: dict[str, Any] = {
        "action": "set_display",
        "backdrop": "White",
        "show_scale_bar": True,
        "show_axes": True,
        "depth_fog": False,
    }
    if explicit_pal in ("jmol", "okabe_ito", "tol_muted"):
        journal_act["palette"] = explicit_pal
    elif str(learned_pref.get("palette") or "").lower() in ("okabe_ito", "tol_muted"):
        journal_act["palette"] = str(learned_pref["palette"]).lower()
    style_opts: list[dict[str, Any]] = [
        {
            "id": "journal_white",
            "label": (
                f"{journal_tag} 논문용 흰 배경"
                if is_korean
                else f"{journal_tag} White (publication)"
            ),
            "detail": (
                "깔끔한 흰 배경, 차분한 학술 대비, 스케일 바 및 좌표축 표시."
                if is_korean
                else "Clean white backdrop, calm academic contrast, scale bar & axes."
            ),
            "recommended": not prefer_dark,
            "actions": [journal_act],
            "prompt_hint": (
                f"{journal_tag} 논문용 깔끔한 흰 배경과 스케일 바로 정리해줘."
                if is_korean
                else f"Format for {journal_tag} publication on a clean white background with scale bar."
            ),
        },
        {
            "id": "studio_dark",
            "label": "다크 스튜디오 (발표 / 슬라이드)" if is_korean else "Dark Studio (presentation / slides)",
            "detail": (
                "어두운 스튜디오 배경, 선명한 메탈/스튜디오 질감, 은은한 깊이 안개."
                if is_korean
                else "Dark studio backdrop, crisp metallic/studio shading, subtle depth fog."
            ),
            "recommended": prefer_dark,
            "actions": [
                {"action": "set_display", "backdrop": "Dark", "texture": "Studio", "depth_fog": True, "show_scale_bar": True},
            ],
            "prompt_hint": (
                "발표 슬라이드용 다크 스튜디오 스타일로 선명한 조명과 깊이감을 살려줘."
                if is_korean
                else "Format for a dark studio presentation slide with crisp lighting and depth cues."
            ),
        },
        {
            "id": "clone_reference",
            "label": (
                "레퍼런스 피규어 스타일 복제 (이미지 첨부/붙여넣기)"
                if is_korean
                else "Clone a Reference Figure (attach / paste image)"
            ),
            "detail": (
                "논문 피규어 스크린샷을 첨부하면 Auto-Director가 색상·질감·구도를 복제합니다."
                if is_korean
                else "Attach a paper screenshot and let Auto-Director reverse-engineer its exact look."
            ),
            "recommended": False,
            "actions": [],
            "requires_ref_image": True,
            "send_to_ai": True,
            "prompt_hint": (
                "첨부한 레퍼런스 피규어의 색상, 재질, 조명, 배경 스타일에 맞춰 복제해줘."
                if is_korean
                else "Match the attached reference figure's exact colors, material finish, lighting, and backdrop."
            ),
        },
    ]

    # Step 3: Output Format (respecting learned output preference when dominant)
    learned_out = str(learned_pref.get("proposal_output") or "").strip().lower()
    output_opts: list[dict[str, Any]] = [
        {
            "id": "single_view",
            "label": (
                "단일 고품질 뷰 (Auto-Director 시각 검수)"
                if is_korean
                else "Single polished view (Auto-Director visual check)"
            ),
            "detail": (
                "최대 3라운드 시각 자가검수로 구도·가림·대비를 자동 보정합니다."
                if is_korean
                else "Refine framing, occlusion, and contrast automatically in up to 3 visual rounds."
            ),
            "recommended": learned_out not in ("top_side_dual", "multipanel_folder"),
            "actions": [],
            "send_to_ai": True,
            "prompt_hint": (
                "구도와 가림을 시각적으로 점검해 논문 수준의 단일 뷰로 다듬어줘."
                if is_korean
                else "Verify framing and occlusion visually and refine into one publication-ready view."
            ),
        },
        {
            "id": "top_side_dual",
            "label": "Top + Side 2패널 (a, b)" if is_korean else "Top + Side dual view (a, b)",
            "detail": (
                "동일 스타일의 상면(c축)과 측면 뷰를 (a), (b) 2패널로 자동 합성합니다."
                if is_korean
                else "Compose synchronized top (c) and side oblique panels with shared style."
            ),
            "recommended": learned_out == "top_side_dual",
            "actions": [],
            "compose_mode": "top_side",
            "prompt_hint": (
                "동일 스타일의 (a) Top + (b) Side 2패널 피규어로 합성해줘."
                if is_korean
                else "Compose a synchronized 2-panel (a) Top + (b) Side figure."
            ),
        },
        {
            "id": "multipanel_folder",
            "label": (
                "폴더 / 궤적 멀티패널 (a–d)"
                if is_korean
                else "Folder / Trajectory multi-panel (a–d)"
            ),
            "detail": (
                "이상 구조를 걸러내고 핵심 프레임을 고정 카메라 멀티패널로 합성합니다."
                if is_korean
                else "Filter broken structures, select key frames, and stitch locked-camera panels."
            ),
            "recommended": learned_out == "multipanel_folder",
            "actions": [],
            "compose_mode": "multipanel",
            "prompt_hint": (
                "폴더 또는 궤적에서 핵심 프레임을 뽑아 고정 카메라 (a-d) 멀티패널로 합성해줘."
                if is_korean
                else "Compose a locked-camera multi-panel (a-d) figure from folder or trajectory."
            ),
        },
    ]

    q1 = "1. 무엇을 강조할까요?" if is_korean else "1. What should the figure emphasize?"
    q2 = "2. 용도와 스타일 톤은?" if is_korean else "2. Which target style / tone?"
    q3 = "3. 최종 출력 형태는?" if is_korean else "3. Output layout?"

    return [
        {"id": "focus", "question": q1, "options": focus_opts},
        {"id": "style", "question": q2, "options": style_opts},
        {"id": "output", "question": q3, "options": output_opts},
    ]
