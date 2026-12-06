"""Unified pure-NumPy 3D atomic vector field resolution, normalization, and arrow geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np

DEFAULT_VECTOR_COLOR = "#2B8C9E"
DEFAULT_MAGMOM_COLOR = "#356996"
VECTOR_COLORMAPS: tuple[str, ...] = ("none", "viridis", "coolwarm", "plasma", "cividis", "teal_burgundy")
VECTOR_NORMALIZATIONS: tuple[str, ...] = ("none", "raw", "unit", "log", "sqrt", "median", "max", "percentile")
VECTOR_ANCHORS: tuple[str, ...] = ("tail", "center")
_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

_COLORMAP_STOPS: dict[str, list[tuple[int, int, int]]] = {
    "viridis": [
        (68, 1, 84),
        (59, 82, 139),
        (33, 145, 140),
        (94, 201, 98),
        (253, 231, 37),
    ],
    "coolwarm": [
        (59, 76, 192),
        (124, 159, 249),
        (221, 221, 221),
        (244, 154, 123),
        (180, 4, 38),
    ],
    "plasma": [
        (13, 8, 135),
        (126, 3, 168),
        (204, 71, 120),
        (248, 149, 64),
        (240, 249, 33),
    ],
    "cividis": [
        (0, 34, 78),
        (67, 78, 108),
        (125, 124, 120),
        (188, 174, 108),
        (254, 232, 56),
    ],
    "teal_burgundy": [
        (33, 104, 105),
        (131, 180, 173),
        (240, 239, 235),
        (193, 138, 153),
        (119, 54, 77),
    ],
}


def sample_colormap_hex(cmap_name: str, t: float) -> str:
    """Sample a 5-stop scientific colormap at normalized ``t`` in ``[0, 1]`` as ``#RRGGBB``."""
    stops = _COLORMAP_STOPS.get(str(cmap_name).lower(), _COLORMAP_STOPS["viridis"])
    tt = max(0.0, min(1.0, float(t)))
    scaled = tt * (len(stops) - 1)
    idx = min(len(stops) - 2, int(math.floor(scaled)))
    frac = scaled - idx
    c0, c1 = stops[idx], stops[idx + 1]
    r = int(round(c0[0] + (c1[0] - c0[0]) * frac))
    g = int(round(c0[1] + (c1[1] - c0[1]) * frac))
    b = int(round(c0[2] + (c1[2] - c0[2]) * frac))
    return f"#{r:02X}{g:02X}{b:02X}"


def _hex_to_rgb01_tuple(hex_color: str) -> tuple[float, float, float]:
    h = str(hex_color).strip().lstrip("#")
    if len(h) != 6:
        return (0.16862745, 0.5490196, 0.61960787)
    try:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
    except ValueError:
        return (0.16862745, 0.5490196, 0.61960787)


def normalize_hex_color(raw: Any, fallback: str = DEFAULT_VECTOR_COLOR) -> str:
    txt = str(raw or "").strip()
    if _HEX_RE.match(txt):
        return txt.upper()
    return fallback


def coerce_vector_array_f64(raw_v: Any, n_atoms: int, key_name: str = "vectors") -> np.ndarray:
    """Convert raw list/array of 3-vectors or 1D scalars to ``(n_atoms, 3)`` float64.

    Supports JSON ``[null, null, null]`` / ``null`` entries mapped to ``NaN`` and
    promotes 1D ``(n_atoms,)`` scalars along ``+Z`` as ``[0, 0, m]``.
    Raises ``ValueError`` on malformed shapes, mismatched atom counts, or invalid types.
    """
    if n_atoms == 0:
        return np.empty((0, 3), dtype=np.float64)
    if isinstance(raw_v, np.ndarray):
        if raw_v.dtype == np.bool_ or np.issubdtype(raw_v.dtype, np.complexfloating) or raw_v.dtype.kind in ("U", "S"):
            raise ValueError(f"Vector field {key_name!r} must have numeric dtype, got {raw_v.dtype}.")
        if raw_v.dtype == object:
            raw_list = raw_v.tolist()
        else:
            arr = raw_v.astype(np.float64, copy=False)
            if arr.ndim == 1 and len(arr) == n_atoms:
                out = np.zeros((n_atoms, 3), dtype=np.float64)
                out[:, 2] = arr
                return out
            if arr.ndim == 2 and arr.shape == (n_atoms, 3):
                return arr.copy()
            raise ValueError(
                f"Vector field {key_name!r} expected shape ({n_atoms}, 3) or ({n_atoms},), got {arr.shape}."
            )
    elif isinstance(raw_v, (list, tuple)):
        raw_list = list(raw_v)
    else:
        raise ValueError(f"Vector field {key_name!r} must be a list or ndarray, got {type(raw_v).__name__}.")

    if len(raw_list) != n_atoms:
        raise ValueError(f"Vector field {key_name!r} length {len(raw_list)} != atom count {n_atoms}.")

    first_non_none = next((x for x in raw_list if x is not None), None)
    if isinstance(first_non_none, (list, tuple, np.ndarray)):
        out = np.empty((n_atoms, 3), dtype=np.float64)
        for idx, row in enumerate(raw_list):
            if row is None:
                out[idx] = np.nan
                continue
            if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != 3:
                raise ValueError(
                    f"Vector field {key_name!r} row {idx} expected length 3, got {row!r}."
                )
            for c in range(3):
                v = row[c]
                if v is None:
                    out[idx, c] = np.nan
                elif isinstance(v, (bool, str, bytes)):
                    raise ValueError(f"Vector field {key_name!r} row {idx} contains non-numeric {v!r}.")
                else:
                    try:
                        out[idx, c] = float(v)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise ValueError(f"Vector field {key_name!r} row {idx} contains non-numeric {v!r}.") from exc
        return out

    out = np.zeros((n_atoms, 3), dtype=np.float64)
    for idx, val in enumerate(raw_list):
        if val is None:
            out[idx, :] = np.nan
        elif isinstance(val, (list, tuple, np.ndarray)):
            raise ValueError(f"Vector field {key_name!r} mixes scalar and sequence rows at index {idx}.")
        elif isinstance(val, (bool, str, bytes)):
            raise ValueError(f"Vector field {key_name!r} contains non-numeric {val!r} at index {idx}.")
        else:
            try:
                out[idx, 2] = float(val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Vector field {key_name!r} contains non-numeric {val!r} at index {idx}.") from exc
    return out


def resolve_vector_field_from_structure(
    structure: dict[str, Any],
    vec_cfg: dict[str, Any] | None,
    n_atoms: int | None = None,
) -> tuple[np.ndarray | None, str]:
    """Resolve active ``(N, 3)`` float64 vector array and canonical key from ``structure`` + ``vec_cfg``."""
    cfg = vec_cfg if isinstance(vec_cfg, dict) else {}
    n = int(n_atoms) if n_atoms is not None else len(structure.get("symbols", []))
    mode = str(cfg.get("mode", structure.get("vector_mode", structure.get("vectors_mode", "none"))) or "none").strip().lower()
    enabled_raw = cfg.get("enabled")
    if enabled_raw is False:
        return None, ""
    if enabled_raw is None and mode == "none":
        return None, ""

    raw_source = str(cfg.get("source") or "").strip()
    if raw_source:
        src_key = raw_source
    elif mode in ("forces", "momenta", "magmoms", "displacement"):
        src_key = mode
    elif mode == "custom":
        nested_v = structure.get("vectors")
        if isinstance(nested_v, dict) and nested_v:
            src_key = str(next(iter(nested_v.keys())))
        else:
            return None, ""
    else:
        return None, ""

    raw_v: Any = None
    nested = structure.get("vectors")
    if isinstance(nested, dict):
        if src_key in nested:
            raw_v = nested[src_key]
        else:
            low_target = src_key.lower()
            for k, v in nested.items():
                if str(k).lower() == low_target:
                    src_key = str(k)
                    raw_v = v
                    break
    if raw_v is None and src_key in structure:
        raw_v = structure[src_key]
    elif raw_v is None and src_key.lower() in structure:
        raw_v = structure[src_key.lower()]

    if raw_v is None:
        return None, src_key
    return coerce_vector_array_f64(raw_v, n, key_name=src_key), src_key


@dataclass
class VectorArrowSpec:
    """Unified mathematical specification for 3D vector arrows (OpenGL 3.3 + Cycles)."""

    atom_indices: np.ndarray
    raw_norms: np.ndarray
    dirs: np.ndarray
    starts: np.ndarray
    bases: np.ndarray
    tips: np.ndarray
    shaft_lens: np.ndarray
    head_lens: np.ndarray
    total_lens: np.ndarray
    shaft_radii: np.ndarray
    head_radii: np.ndarray
    rgb_f32: np.ndarray
    hex_colors: list[str]


def _empty_arrow_spec() -> VectorArrowSpec:
    return VectorArrowSpec(
        atom_indices=np.empty((0,), dtype=np.int64),
        raw_norms=np.empty((0,), dtype=np.float64),
        dirs=np.empty((0, 3), dtype=np.float64),
        starts=np.empty((0, 3), dtype=np.float64),
        bases=np.empty((0, 3), dtype=np.float64),
        tips=np.empty((0, 3), dtype=np.float64),
        shaft_lens=np.empty((0,), dtype=np.float64),
        head_lens=np.empty((0,), dtype=np.float64),
        total_lens=np.empty((0,), dtype=np.float64),
        shaft_radii=np.empty((0,), dtype=np.float64),
        head_radii=np.empty((0,), dtype=np.float64),
        rgb_f32=np.empty((0, 3), dtype=np.float32),
        hex_colors=[],
    )


def _safe_norms_f64(vec: np.ndarray) -> np.ndarray:
    n = len(vec)
    norms = np.zeros((n,), dtype=np.float64)
    if n == 0:
        return norms
    finite_rows = np.all(np.isfinite(vec), axis=1)
    max_abs = np.max(np.abs(vec), axis=1)
    nz = finite_rows & (max_abs > 0.0)
    if np.any(nz):
        fmax = float(np.finfo(np.float64).max)
        nz_max = max_abs[nz]
        scaled = vec[nz] / nz_max[:, None]
        unit_norms = np.sqrt(np.einsum("ij,ij->i", scaled, scaled))
        over = nz_max > (fmax / np.maximum(unit_norms, 1.0))
        nz_norms = np.empty_like(nz_max)
        if np.any(over):
            nz_norms[over] = fmax
        if np.any(~over):
            nz_norms[~over] = nz_max[~over] * unit_norms[~over]
        norms[nz] = nz_norms
    if not np.all(finite_rows):
        norms[~finite_rows] = np.nan
    return norms


def _safe_median_f64(arr: np.ndarray) -> float:
    s = np.sort(arr)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2 == 1:
        return float(s[m // 2])
    return 0.5 * float(s[m // 2 - 1]) + 0.5 * float(s[m // 2])


def _validate_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"vectors.{name} must be numeric, got bool.")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"vectors.{name} must be numeric, got {val!r}.") from exc
    if not math.isfinite(out):
        raise ValueError(f"vectors.{name} must be finite, got {val!r}.")
    return out


def _scale_normalized_lengths(n_k: np.ndarray, ref: float, scale: float, max_len: float) -> np.ndarray:
    """Compute ``np.clip((n_k / ref) * scale, 0.0, max_len)`` without division/product overflow warnings."""
    log_n = np.log(n_k)
    log_target = log_n - math.log(ref) + math.log(scale)
    log_max = math.log(max_len)
    over = log_target >= log_max
    out = np.empty_like(n_k)
    if np.any(over):
        out[over] = max_len
    if np.any(~over):
        sub_n = n_k[~over]
        fmax = float(np.finfo(np.float64).max)
        safe_div = (ref >= 1.0) | (sub_n <= fmax * ref)
        res = np.empty_like(sub_n)
        with np.errstate(over="ignore", under="ignore"):
            if np.any(safe_div):
                res[safe_div] = (sub_n[safe_div] / ref) * scale
            if np.any(~safe_div):
                res[~safe_div] = (sub_n[~safe_div] * scale) / ref
        out[~over] = np.clip(res, 0.0, max_len)
    return out


def compute_vector_arrows_spec(
    positions: Any,
    vectors: Any,
    radii: Any = None,
    *,
    cfg: dict[str, Any] | None = None,
    alphas: Any = None,
    bond_radius: float = 0.14,
) -> VectorArrowSpec:
    """Compute exact 3D shaft/head arrow geometry and colors shared by OpenGL & Cycles."""
    if vectors is None or positions is None:
        return _empty_arrow_spec()
    pos_raw = np.asarray(positions, dtype=np.float64)
    if pos_raw.size == 0:
        return _empty_arrow_spec()
    if pos_raw.ndim != 2 or pos_raw.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {pos_raw.shape}.")
    n = int(pos_raw.shape[0])

    vec_raw = np.asarray(vectors, dtype=np.float64)
    if vec_raw.ndim == 1 and vec_raw.shape[0] == n:
        vec = np.zeros((n, 3), dtype=np.float64)
        vec[:, 2] = vec_raw
    elif vec_raw.ndim == 2 and vec_raw.shape == (n, 3):
        vec = vec_raw
    else:
        raise ValueError(f"vectors must have shape ({n}, 3) or ({n},), got {vec_raw.shape}.")

    if radii is None:
        rad_arr = np.zeros((n,), dtype=np.float64)
    else:
        r_tmp = np.asarray(radii, dtype=np.float64)
        if r_tmp.ndim == 0:
            rad_arr = np.full((n,), float(r_tmp), dtype=np.float64)
        elif r_tmp.shape == (n,):
            rad_arr = r_tmp
        else:
            raise ValueError(f"radii must have shape ({n},), got {r_tmp.shape}.")

    if alphas is None:
        alpha_arr = np.ones((n,), dtype=np.float64)
    else:
        a_tmp = np.asarray(alphas, dtype=np.float64)
        if a_tmp.ndim == 0:
            alpha_arr = np.full((n,), float(a_tmp), dtype=np.float64)
        elif a_tmp.shape == (n,):
            alpha_arr = a_tmp
        else:
            raise ValueError(f"alphas must have shape ({n},), got {a_tmp.shape}.")

    c = cfg if isinstance(cfg, dict) else {}
    if c.get("enabled") is False:
        return _empty_arrow_spec()

    scale = _validate_finite_float(c.get("scale", 1.0), "scale")
    if scale <= 0.0:
        raise ValueError(f"vectors.scale must be > 0, got {scale}.")
    min_norm = _validate_finite_float(c.get("min_norm", 1e-3), "min_norm")
    if min_norm < 0.0:
        raise ValueError(f"vectors.min_norm must be >= 0, got {min_norm}.")
    max_len = _validate_finite_float(c.get("max_len", 3.5), "max_len")
    if max_len <= 0.0:
        raise ValueError(f"vectors.max_len must be > 0, got {max_len}.")

    norm_mode = str(c.get("normalization", "median") or "median").strip().lower()
    if norm_mode not in VECTOR_NORMALIZATIONS:
        raise ValueError(f"Unsupported vectors.normalization: {norm_mode!r}.")
    anchor = str(c.get("anchor", "tail") or "tail").strip().lower()
    if anchor not in VECTOR_ANCHORS:
        raise ValueError(f"Unsupported vectors.anchor: {anchor!r}.")

    def_shaft_r = max(0.045, float(bond_radius) * 0.68)
    shaft_r = _validate_finite_float(c.get("shaft_radius", def_shaft_r), "shaft_radius")
    if shaft_r <= 0.0:
        raise ValueError(f"vectors.shaft_radius must be > 0, got {shaft_r}.")
    def_head_r = max(0.095, shaft_r * 2.15)
    head_r = _validate_finite_float(c.get("head_radius", def_head_r), "head_radius")
    if head_r <= 0.0:
        raise ValueError(f"vectors.head_radius must be > 0, got {head_r}.")
    head_fraction = _validate_finite_float(c.get("head_fraction", 0.28), "head_fraction")
    if not (0.0 < head_fraction < 1.0):
        raise ValueError(f"vectors.head_fraction must be in (0, 1), got {head_fraction}.")

    cmap_name = str(c.get("colormap", "none") or "none").strip().lower()
    if cmap_name not in VECTOR_COLORMAPS:
        raise ValueError(f"Unsupported vectors.colormap: {cmap_name!r}.")
    vmin_raw = c.get("vmin")
    vmax_raw = c.get("vmax")
    vmin_val = _validate_finite_float(vmin_raw, "vmin") if vmin_raw is not None else None
    vmax_val = _validate_finite_float(vmax_raw, "vmax") if vmax_raw is not None else None
    if vmin_val is not None and vmax_val is not None and vmax_val < vmin_val:
        raise ValueError(f"vectors.vmax ({vmax_val}) must be >= vectors.vmin ({vmin_val}).")

    # Overflow-safe norm: max-abs rescaled Euclidean norm
    norms = _safe_norms_f64(vec)
    eff_min_norm = max(min_norm, 1e-9)
    keep = (
        np.all(np.isfinite(pos_raw), axis=1)
        & np.all(np.isfinite(vec), axis=1)
        & np.isfinite(norms)
        & np.isfinite(alpha_arr)
        & np.isfinite(rad_arr)
        & (rad_arr >= 0.0)
        & (alpha_arr > 0.005)
        & (norms > eff_min_norm)
    )
    if not np.any(keep):
        return _empty_arrow_spec()

    idx_k = np.nonzero(keep)[0].astype(np.int64)
    p_k = pos_raw[idx_k]
    v_k = vec[idx_k]
    n_k = norms[idx_k]
    r_k = rad_arr[idx_k]
    v_max_k = np.max(np.abs(v_k), axis=1, keepdims=True)
    v_scaled_k = v_k / v_max_k
    dirs = v_scaled_k / np.sqrt(np.einsum("ij,ij->i", v_scaled_k, v_scaled_k))[:, None]

    # Length normalization
    if norm_mode in ("none", "raw"):
        log_target = np.log(n_k) + math.log(scale)
        over = log_target >= math.log(max_len)
        mapped = np.empty_like(n_k)
        if np.any(over):
            mapped[over] = max_len
        if np.any(~over):
            with np.errstate(over="ignore", under="ignore"):
                mapped[~over] = np.clip(n_k[~over] * scale, 0.0, max_len)
    elif norm_mode == "unit":
        mapped = np.full_like(n_k, scale)
    elif norm_mode == "log":
        mapped = np.log1p(n_k) * scale
    elif norm_mode == "sqrt":
        mapped = np.sqrt(n_k) * scale
    elif norm_mode == "median":
        ref = _safe_median_f64(n_k)
        mapped = _scale_normalized_lengths(n_k, ref, scale, max_len)
    elif norm_mode == "max":
        ref = float(np.max(n_k))
        mapped = _scale_normalized_lengths(n_k, ref, scale, max_len)
    else:  # "percentile" (nearest-rank Q95 invariant under uniform cell replication)
        sorted_n = np.sort(n_k)
        q_idx = min(len(sorted_n) - 1, max(0, int(math.ceil(0.95 * len(sorted_n))) - 1))
        ref = float(sorted_n[q_idx])
        mapped = _scale_normalized_lengths(n_k, ref, scale, max_len)

    total_lens = np.clip(mapped, 0.0, max_len)
    head_lens = np.minimum(0.85 * total_lens, np.clip(total_lens * head_fraction, 0.04, 0.48))
    shaft_lens = total_lens - head_lens

    repr_mask = (
        np.isfinite(total_lens)
        & np.isfinite(shaft_lens)
        & np.isfinite(head_lens)
        & (total_lens > 1e-4)
        & (shaft_lens > 1e-5)
        & (head_lens > 1e-5)
    )
    if not np.any(repr_mask):
        return _empty_arrow_spec()

    idx_k = idx_k[repr_mask]
    p_k = p_k[repr_mask]
    n_k = n_k[repr_mask]
    r_k = r_k[repr_mask]
    dirs = dirs[repr_mask]
    total_lens = total_lens[repr_mask]
    head_lens = head_lens[repr_mask]
    shaft_lens = shaft_lens[repr_mask]

    with np.errstate(over="ignore", invalid="ignore"):
        if anchor == "tail":
            starts = p_k + dirs * (r_k + 0.02)[:, None]
        else:  # "center"
            starts = p_k - dirs * (0.5 * total_lens)[:, None]
        bases = starts + dirs * shaft_lens[:, None]
        tips = starts + dirs * total_lens[:, None]
    geom_ok = (
        np.all(np.isfinite(starts), axis=1)
        & np.all(np.isfinite(bases), axis=1)
        & np.all(np.isfinite(tips), axis=1)
    )
    if not np.all(geom_ok):
        if not np.any(geom_ok):
            return _empty_arrow_spec()
        idx_k = idx_k[geom_ok]
        p_k = p_k[geom_ok]
        n_k = n_k[geom_ok]
        r_k = r_k[geom_ok]
        dirs = dirs[geom_ok]
        starts = starts[geom_ok]
        bases = bases[geom_ok]
        tips = tips[geom_ok]
        shaft_lens = shaft_lens[geom_ok]
        head_lens = head_lens[geom_ok]
        total_lens = total_lens[geom_ok]

    # Color mapping (encodes raw magnitudes)
    mode_low = str(c.get("mode", "") or "").strip().lower()
    src_low = str(c.get("source", "") or "").strip().lower()
    is_magmom_field = mode_low == "magmoms" or src_low in ("magmoms", "initial_magmoms")
    default_hex = DEFAULT_MAGMOM_COLOR if is_magmom_field else DEFAULT_VECTOR_COLOR
    m_cnt = len(idx_k)
    if cmap_name == "none":
        fixed_hex = normalize_hex_color(c.get("color"), fallback=default_hex)
        hex_colors = [fixed_hex] * m_cnt
        rgb_tuple = _hex_to_rgb01_tuple(fixed_hex)
        rgb_f32 = np.broadcast_to(np.asarray(rgb_tuple, dtype=np.float32), (m_cnt, 3)).copy()
    else:
        s_min = float(np.min(n_k))
        s_max = float(np.max(n_k))
        if vmin_val is not None and vmax_val is not None:
            lo, hi = vmin_val, vmax_val
        elif vmin_val is not None:
            lo = vmin_val
            hi = max(lo, s_max)
        elif vmax_val is not None:
            hi = vmax_val
            lo = min(hi, s_min)
        else:
            lo, hi = s_min, s_max

        half_diff = 0.5 * hi - 0.5 * lo
        if abs(half_diff) <= 0.5e-12:
            t_arr = np.where(n_k < lo - 1e-12, 0.0, np.where(n_k > hi + 1e-12, 1.0, 0.5))
        else:
            t_arr = np.clip((0.5 * n_k - 0.5 * lo) / half_diff, 0.0, 1.0)

        hex_colors = [sample_colormap_hex(cmap_name, float(tv)) for tv in t_arr]
        lut_cache: dict[str, tuple[float, float, float]] = {}
        rgb_f32 = np.empty((m_cnt, 3), dtype=np.float32)
        for ii, hx in enumerate(hex_colors):
            rgb_t = lut_cache.get(hx)
            if rgb_t is None:
                rgb_t = _hex_to_rgb01_tuple(hx)
                lut_cache[hx] = rgb_t
            rgb_f32[ii] = rgb_t

    shaft_radii = np.full((m_cnt,), shaft_r, dtype=np.float64)
    head_radii = np.full((m_cnt,), head_r, dtype=np.float64)

    return VectorArrowSpec(
        atom_indices=idx_k,
        raw_norms=n_k,
        dirs=dirs,
        starts=starts,
        bases=bases,
        tips=tips,
        shaft_lens=shaft_lens,
        head_lens=head_lens,
        total_lens=total_lens,
        shaft_radii=shaft_radii,
        head_radii=head_radii,
        rgb_f32=rgb_f32,
        hex_colors=hex_colors,
    )


def compute_vector_arrows(
    positions: Any,
    vectors: Any,
    scale: float = 1.0,
    min_norm: float = 1e-3,
    max_len: float = 3.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 3D ``(starts, ends, head_bases)`` arrays for non-zero per-atom vector arrows."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    vec = np.asarray(vectors, dtype=np.float64).reshape(-1, 3)
    n = min(len(pos), len(vec))
    if n == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, empty
    norms = _safe_norms_f64(vec[:n])
    keep = np.all(np.isfinite(pos[:n]), axis=1) & np.all(np.isfinite(vec[:n]), axis=1) & np.isfinite(norms) & (norms > max(float(min_norm), 1e-9))
    if not np.any(keep):
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, empty
    v_k = vec[:n][keep]
    p_k = pos[:n][keep]
    n_k = norms[keep]
    med = _safe_median_f64(n_k)
    norm_scale = float(scale) * (1.25 / max(1e-6, med)) if med > 1e-6 else float(scale)
    lengths = np.clip(n_k * norm_scale, 0.25, float(max_len))
    v_max_k = np.max(np.abs(v_k), axis=1, keepdims=True)
    v_scaled_k = v_k / v_max_k
    dirs = v_scaled_k / np.sqrt(np.einsum("ij,ij->i", v_scaled_k, v_scaled_k))[:, None]
    ends = p_k + dirs * lengths[:, None]
    head_lens = np.minimum(lengths * 0.35, 0.42)
    head_bases = ends - dirs * head_lens[:, None]
    return p_k, ends, head_bases
