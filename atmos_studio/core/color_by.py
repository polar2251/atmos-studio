"""Continuous per-atom property coloring (``color_by``) for the viewport, Cycles, and headless renders.

Maps one numeric per-atom column (``z``, ``cn``, ``fnorm``, ``magmom`` or any ``structure["scalars"]``
column) through a scientific colormap. The result is an N-length list stored as
``structure["color_by_colors"]``: a hex color for every atom inside ``scope``, the neutral
:data:`NA_COLOR` for in-scope atoms whose value is missing/NaN, and ``None`` for atoms outside
``scope`` (ghost overlays included) so they fall through to the base palette
(``site_colors`` > file ``colors`` > element). See ``elements.resolve_atom_color_source``.

Qt/OpenGL/Blender-free; Blender only consumes the precomputed colors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from atmos_studio.core.vectors import _COLORMAP_STOPS, coerce_vector_array_f64

# First entry is the default sequential map (colorblind-safe cividis)
COLOR_BY_COLORMAPS: tuple[str, ...] = ("cividis", "viridis", "plasma", "coolwarm", "teal_burgundy")
DIVERGING_COLORMAPS: frozenset[str] = frozenset({"coolwarm", "teal_burgundy"})
COLOR_BY_SCOPES: tuple[str, ...] = ("all", "selected", "unselected")
NA_COLOR = "#7A8594"
_NA_RGB_U8 = (122, 133, 148)

# Built-in columns: key -> (colorbar label, unit, signed)
_BUILTIN_COLUMNS: dict[str, tuple[str, str, bool]] = {
    "z": ("Z", "Å", False),
    "cn": ("CN", "", False),
    "fnorm": ("|F|", "eV/Å", False),
    "magmom": ("magmom", "μB", True),
}
_SCALAR_UNITS: dict[str, str] = {"charge": "e", "energy": "eV", "mass": "amu"}
# Scalar columns that are signed by nature (0-centered diverging range by default)
_SIGNED_SCALARS: frozenset[str] = frozenset({"charge", "magmom", "mz", "q", "spin"})
# Standard scalar columns that are never treated as signed, even when they cross zero
_UNSIGNED_SCALARS: frozenset[str] = frozenset({"id", "type", "mol_id", "tags", "mass", "energy"})


@dataclass(frozen=True)
class ColorByColumn:
    """One selectable ``color_by`` column."""

    key: str
    label: str
    unit: str = ""
    signed: bool = False

    @property
    def title(self) -> str:
        """Colorbar title, e.g. ``|F| (eV/Å)``."""
        return f"{self.label} ({self.unit})" if self.unit else self.label


@dataclass
class ColorByResult:
    """Output of :func:`compute_property_colors`."""

    colors: list[str | None]
    lo: float
    hi: float
    column: ColorByColumn
    cmap: str
    rgb_u8: np.ndarray | None = field(default=None, repr=False, compare=False)
    in_scope: np.ndarray | None = field(default=None, repr=False, compare=False)

    def to_rgb_u8(
        self,
        *,
        fallback_rgb_u8: np.ndarray | None = None,
        default_rgb: tuple[int, int, int] = (191, 199, 209),
    ) -> np.ndarray:
        """Return contiguous ``(N, 3) uint8`` RGB array, filling out-of-scope atoms from ``fallback_rgb_u8``."""
        if self.rgb_u8 is not None and self.in_scope is not None:
            out = (
                np.array(fallback_rgb_u8, dtype=np.uint8, copy=True)
                if fallback_rgb_u8 is not None and len(fallback_rgb_u8) == len(self.rgb_u8)
                else np.broadcast_to(np.asarray(default_rgb, dtype=np.uint8), self.rgb_u8.shape).copy()
            )
            mask = np.asarray(self.in_scope, dtype=bool)
            out[mask] = self.rgb_u8[mask]
            return np.ascontiguousarray(out, dtype=np.uint8)
        return hex_colors_to_rgb_u8(self.colors, fallback_rgb_u8=fallback_rgb_u8, default_rgb=default_rgb)

    def meta(self) -> dict[str, Any]:
        """JSON-safe description stored next to ``color_by_colors`` (drives headless colorbars)."""
        return {
            "column": self.column.key,
            "cmap": self.cmap,
            "lo": float(self.lo),
            "hi": float(self.hi),
            "title": self.column.title,
        }


def normalize_scope(scope: Any) -> str:
    """Lower-case built-in scopes; ``@<named_selection>`` keeps the (case-sensitive) group name."""
    text = str(scope or "all").strip()
    return text if text.startswith("@") else text.lower()


def _optional_float(value: Any) -> float | None:
    """Parse an optional bound (``None``/blank/non-finite -> ``None``)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


@dataclass
class ColorByConfig:
    """Color-by-Property settings (``column="none"`` disables property coloring)."""

    column: str = "none"
    cmap: str = "cividis"
    scope: str = "all"
    global_range: bool = True
    vmin: float | None = None
    vmax: float | None = None

    @property
    def active(self) -> bool:
        return str(self.column or "none").strip().lower() != "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "cmap": self.cmap,
            "scope": self.scope,
            "global_range": self.global_range,
            "vmin": self.vmin,
            "vmax": self.vmax,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "ColorByConfig":
        """Build from a settings dict; blank or invalid ``vmin``/``vmax`` text becomes ``None``."""
        d = dict(data or {})
        return cls(
            column=str(d.get("column") or "none"),
            cmap=str(d.get("cmap") or "cividis").strip().lower(),
            scope=normalize_scope(d.get("scope")),
            global_range=bool(d.get("global_range", True)),
            vmin=_optional_float(d.get("vmin")),
            vmax=_optional_float(d.get("vmax")),
        )


def _n_atoms(structure: dict[str, Any]) -> int:
    return len(structure.get("symbols", []) or [])


def _main_count(structure: dict[str, Any], n: int) -> int:
    """Number of real atoms (ghost reference overlays start at ``ghost_start_index``)."""
    gs = structure.get("ghost_start_index")
    try:
        gs_i = int(gs) if gs is not None else n
    except (TypeError, ValueError):
        gs_i = n
    return gs_i if 0 < gs_i <= n else n


def _numeric_scalar_columns(structure: dict[str, Any], n: int) -> dict[str, list[Any]]:
    raw = structure.get("scalars")
    if not isinstance(raw, dict):
        return {}
    out: dict[str, list[Any]] = {}
    for k, col in raw.items():
        if not isinstance(col, (list, tuple)) or len(col) != n:
            continue
        has_value = False
        ok = True
        for v in col:
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                ok = False
                break
            has_value = True
        if ok and has_value:
            out[str(k)] = list(col)
    return out


def _vector_rows(structure: dict[str, Any], key: str, n: int) -> np.ndarray | None:
    raw = structure.get(key)
    if raw is None and isinstance(structure.get("vectors"), dict):
        raw = structure["vectors"].get(key)
    if raw is None:
        return None
    try:
        return coerce_vector_array_f64(raw, n, key_name=key)
    except ValueError:
        return None


def available_color_by_columns(structure: dict[str, Any] | None) -> list[ColorByColumn]:
    """Columns that can color ``structure``: ``z`` and ``cn`` always, then ``fnorm``/``magmom``/scalars when present."""
    if not isinstance(structure, dict):
        return []
    n = _n_atoms(structure)
    if n == 0:
        return []
    cols = [_builtin_column("z"), _builtin_column("cn")]
    if _vector_rows(structure, "forces", n) is not None:
        cols.append(_builtin_column("fnorm"))
    scalars = _numeric_scalar_columns(structure, n)
    low_scalars = {k.lower(): k for k in scalars}
    if "magmom" in low_scalars or _vector_rows(structure, "magmoms", n) is not None:
        cols.append(_builtin_column("magmom"))
    for name in sorted(scalars):
        if name.lower() in _BUILTIN_COLUMNS:
            continue
        cols.append(_scalar_column(name, scalars[name]))
    return cols


def _builtin_column(key: str) -> ColorByColumn:
    label, unit, signed = _BUILTIN_COLUMNS[key]
    return ColorByColumn(key=key, label=label, unit=unit, signed=signed)


def _scalar_column(name: str, values: Sequence[Any] | None = None) -> ColorByColumn:
    low = name.lower()
    signed = low in _SIGNED_SCALARS
    if not signed and low not in _UNSIGNED_SCALARS and values is not None:
        finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
        signed = bool(finite) and min(finite) < 0.0 < max(finite)
    return ColorByColumn(key=name, label=name, unit=_SCALAR_UNITS.get(low, ""), signed=signed)


def resolve_color_by_column(structure: dict[str, Any], column: str) -> ColorByColumn:
    """Describe ``column`` for ``structure``; raises ``ValueError`` for an unknown or absent column."""
    key = str(column or "").strip()
    low = key.lower()
    if low in _BUILTIN_COLUMNS:
        return _builtin_column(low)
    n = _n_atoms(structure)
    scalars = _numeric_scalar_columns(structure, n)
    if key in scalars:
        return _scalar_column(key, scalars[key])
    low_map = {k.lower(): k for k in scalars}
    if low in low_map:
        real = low_map[low]
        return _scalar_column(real, scalars[real])
    avail = ", ".join(c.key for c in available_color_by_columns(structure)) or "none"
    raise ValueError(f"Unknown color_by column {column!r} (available: {avail})")


def color_by_values(
    structure: dict[str, Any],
    column: str,
    *,
    bond_rules: Any = None,
    cn_values: Sequence[float] | None = None,
) -> np.ndarray:
    """Per-atom float64 values of ``column`` (NaN where missing). ``cn_values`` reuses a cached CN list."""
    n = _n_atoms(structure)
    col = resolve_color_by_column(structure, column)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    key = col.key
    if key == "z":
        pos = np.asarray(structure.get("positions", []), dtype=np.float64).reshape(-1, 3)
        if len(pos) != n:
            raise ValueError("positions length does not match symbols")
        return pos[:, 2].copy()
    if key == "cn":
        if cn_values is None:
            from atmos_studio.core.semantic_query import compute_coordination_numbers

            m = _main_count(structure, n)
            real = structure if m == n else {
                **structure,
                "symbols": list(structure["symbols"])[:m],
                "positions": list(structure["positions"])[:m],
            }
            # Ghost reference overlays are excluded so they never count as neighbors (they stay NaN).
            cn_values = compute_coordination_numbers(real, bond_rules=bond_rules)["cn"]
        out_cn = np.full(n, np.nan, dtype=np.float64)
        vals = np.asarray(list(cn_values)[:n], dtype=np.float64)
        out_cn[: len(vals)] = vals
        return out_cn
    if key == "fnorm":
        rows = _vector_rows(structure, "forces", n)
        if rows is None:
            raise ValueError("Property 'forces' is not present in this structure")
        return np.linalg.norm(rows, axis=1)
    if key == "magmom":
        scalars = _numeric_scalar_columns(structure, n)
        mag_key = next((k for k in scalars if k.lower() == "magmom"), None)
        if mag_key is not None:
            return np.asarray([np.nan if v is None else float(v) for v in scalars[mag_key]], dtype=np.float64)
        rows = _vector_rows(structure, "magmoms", n)
        if rows is None:
            raise ValueError("Property 'magmoms' is not present in this structure")
        # Collinear moments are promoted to [0, 0, m]; non-collinear use the signed z-component.
        return rows[:, 2].copy()
    scalars = _numeric_scalar_columns(structure, n)
    return np.asarray([np.nan if v is None else float(v) for v in scalars[key]], dtype=np.float64)


def color_by_range(
    values: np.ndarray,
    *,
    signed: bool,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[float, float]:
    """Auto ``[lo, hi]`` over finite ``values`` (0-centered ``[-M, +M]`` when ``signed``); explicit bounds win."""
    finite = values[np.isfinite(values)] if len(values) else values
    if len(finite) == 0:
        lo_a, hi_a = 0.0, 1.0
    elif signed:
        m = float(np.max(np.abs(finite)))
        lo_a, hi_a = (-m, m) if m > 0.0 else (-1.0, 1.0)
    else:
        lo_a, hi_a = float(np.min(finite)), float(np.max(finite))
    has_vmin = vmin is not None and math.isfinite(float(vmin))
    has_vmax = vmax is not None and math.isfinite(float(vmax))
    lo = float(vmin) if has_vmin else lo_a
    hi = float(vmax) if has_vmax else hi_a
    if hi < lo:
        if has_vmin:
            hi = lo
        else:
            lo = hi
    return lo, hi


def colormap_rgb_u8(cmap: str, t: np.ndarray) -> np.ndarray:
    """Vectorized linear interpolation of scientific colormaps returning contiguous ``(N, 3) uint8``."""
    stops = np.asarray(_COLORMAP_STOPS.get(str(cmap).lower(), _COLORMAP_STOPS["viridis"]), dtype=np.float64)
    tt = np.clip(np.asarray(t, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if tt.size == 0:
        return np.empty((0, 3), dtype=np.uint8)
    scaled = tt * (len(stops) - 1)
    idx = np.minimum(len(stops) - 2, np.floor(scaled).astype(np.intp))
    frac = (scaled - idx)[:, None]
    rgb = np.clip(np.rint(stops[idx] + (stops[idx + 1] - stops[idx]) * frac), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def colormap_hex_array(cmap: str, t: np.ndarray) -> list[str]:
    """Vectorized linear interpolation of the 5-stop scientific colormaps at ``t`` in ``[0, 1]``."""
    rgb = colormap_rgb_u8(cmap, t)
    return [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in rgb.tolist()]


def _parse_hex_rgb_u8(hex_col: Any, default_rgb: tuple[int, int, int] = (191, 199, 209)) -> tuple[int, int, int]:
    s = str(hex_col or "").strip().lstrip("#")
    if len(s) != 6:
        return default_rgb
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return default_rgb


def hex_colors_to_rgb_u8(
    colors: Sequence[str | None],
    *,
    fallback_rgb_u8: np.ndarray | None = None,
    default_rgb: tuple[int, int, int] = (191, 199, 209),
) -> np.ndarray:
    """Fast LUT-based conversion of an N-length hex/None sequence into contiguous ``(N, 3) uint8``."""
    n = len(colors)
    if n == 0:
        return np.empty((0, 3), dtype=np.uint8)
    if fallback_rgb_u8 is not None and len(fallback_rgb_u8) == n:
        out = np.array(fallback_rgb_u8, dtype=np.uint8, copy=True)
    else:
        out = np.empty((n, 3), dtype=np.uint8)
        out[:] = default_rgb
    unique_cols = [c for c in dict.fromkeys(colors) if c is not None]
    if not unique_cols:
        return np.ascontiguousarray(out, dtype=np.uint8)
    if len(unique_cols) == 1 and all(c is not None for c in colors):
        out[:] = _parse_hex_rgb_u8(unique_cols[0], default_rgb)
        return np.ascontiguousarray(out, dtype=np.uint8)
    lut: dict[str, tuple[int, int, int]] = {c: _parse_hex_rgb_u8(c, default_rgb) for c in unique_cols}
    for i, c in enumerate(colors):
        if c is not None:
            out[i] = lut[c]
    return np.ascontiguousarray(out, dtype=np.uint8)


def scope_mask(
    n: int,
    scope: str,
    selected: Iterable[int] = (),
    *,
    named_selections: Mapping[str, Sequence[int]] | None = None,
) -> np.ndarray:
    """Boolean mask of atoms inside ``scope``: ``all`` / ``selected`` / ``unselected`` or ``@<group>``.

    ``@<group>`` resolves against ``named_selections``; an unknown group raises ``ValueError``.
    """
    sc = normalize_scope(scope)
    if sc.startswith("@"):
        groups = named_selections if isinstance(named_selections, Mapping) else {}
        name = sc[1:]
        if name not in groups:
            avail = ", ".join(f"@{g}" for g in sorted(groups)) or "none"
            raise ValueError(f"Unknown color_by scope {scope!r} (named selections: {avail})")
        mask = np.zeros(n, dtype=bool)
        g_idx = [int(i) for i in groups[name] if 0 <= int(i) < n]
        if g_idx:
            mask[g_idx] = True
        return mask
    if sc not in COLOR_BY_SCOPES:
        raise ValueError(
            f"Unknown color_by scope {scope!r} (expected one of {', '.join(COLOR_BY_SCOPES)} or @<named selection>)"
        )
    sel = np.zeros(n, dtype=bool)
    idx = [int(i) for i in selected if 0 <= int(i) < n]
    if idx:
        sel[idx] = True
    if sc == "selected":
        return sel
    if sc == "unselected":
        return ~sel
    return np.ones(n, dtype=bool)


def compute_property_colors(
    structure: dict[str, Any],
    column: str,
    cmap: str | None = None,
    *,
    scope: str = "all",
    selected: Iterable[int] = (),
    vmin: float | None = None,
    vmax: float | None = None,
    value_range: tuple[float, float] | None = None,
    bond_rules: Any = None,
    values: np.ndarray | None = None,
    named_selections: Mapping[str, Sequence[int]] | None = None,
) -> ColorByResult:
    """Color atoms of ``structure`` by ``column``.

    ``cmap=None`` picks ``teal_burgundy`` for signed columns and ``cividis`` otherwise.
    The auto range covers in-scope real atoms; ``value_range`` (e.g. a trajectory-global range)
    replaces it, and explicit ``vmin``/``vmax`` override either bound. Ghost overlay atoms are
    always outside the scope. A ``scope`` of ``@<group>`` colors only that named selection
    (``structure["named_selections"]`` updated by ``named_selections``).
    """
    col = resolve_color_by_column(structure, column)
    cm = str(cmap or ("teal_burgundy" if col.signed else "cividis")).strip().lower()
    if cm not in COLOR_BY_COLORMAPS:
        raise ValueError(f"Unknown colormap {cmap!r} (expected one of {', '.join(COLOR_BY_COLORMAPS)})")
    n = _n_atoms(structure)
    vals = values if values is not None else color_by_values(structure, col.key, bond_rules=bond_rules)
    vals = np.asarray(vals, dtype=np.float64).reshape(-1)
    if len(vals) != n:
        raise ValueError(f"color_by values length {len(vals)} != atom count {n}")
    groups: dict[str, Sequence[int]] = {}
    for src in (structure.get("named_selections"), named_selections):
        if isinstance(src, Mapping):
            groups.update({str(k): v for k, v in src.items() if isinstance(v, (list, tuple, np.ndarray))})
    in_scope = scope_mask(n, scope, selected, named_selections=groups)
    in_scope[_main_count(structure, n):] = False

    if value_range is not None:
        lo, hi = float(value_range[0]), float(value_range[1])
        has_vmin = vmin is not None and math.isfinite(float(vmin))
        has_vmax = vmax is not None and math.isfinite(float(vmax))
        lo = float(vmin) if has_vmin else lo
        hi = float(vmax) if has_vmax else hi
        if hi < lo:
            if has_vmin:
                hi = lo
            else:
                lo = hi
    else:
        lo, hi = color_by_range(vals[in_scope], signed=col.signed, vmin=vmin, vmax=vmax)

    span = hi - lo
    finite = np.isfinite(vals)
    t = np.full(n, 0.5, dtype=np.float64)
    if span > 1e-12:
        t[finite] = (vals[finite] - lo) / span
    rgb_u8 = colormap_rgb_u8(cm, t)
    if n > 0:
        if not np.all(finite):
            rgb_u8[~finite] = _NA_RGB_U8
        if not np.all(in_scope):
            rgb_u8[~in_scope] = (0, 0, 0)
    mapped = [f"#{r:02X}{g:02X}{b:02X}" for r, g, b in rgb_u8.tolist()]
    colors: list[str | None] = [
        (mapped[i] if finite[i] else NA_COLOR) if in_scope[i] else None for i in range(n)
    ]
    return ColorByResult(
        colors=colors,
        lo=lo,
        hi=hi,
        column=col,
        cmap=cm,
        rgb_u8=rgb_u8,
        in_scope=np.ascontiguousarray(in_scope, dtype=bool),
    )


def global_color_by_range(
    frames: Sequence[dict[str, Any]],
    column: str,
    *,
    bond_rules: Any = None,
    max_cn_frames: int = 64,
) -> tuple[float, float] | None:
    """Range of ``column`` over the real atoms of every trajectory frame (``None`` if no finite value).

    CN needs a neighbor search per frame, so at most ``max_cn_frames`` evenly spaced frames are
    sampled for it; every frame is scanned for the other columns.
    """
    if not frames:
        return None
    col: ColorByColumn | None = None
    for fr in frames:
        try:
            col = resolve_color_by_column(fr, column)
            break
        except ValueError:
            continue
    if col is None:
        return None
    picked: Sequence[dict[str, Any]] = frames
    if col.key == "cn" and len(frames) > max_cn_frames > 0:
        idx = np.unique(np.linspace(0, len(frames) - 1, max_cn_frames).round().astype(int))
        picked = [frames[int(i)] for i in idx]
    lo_all = math.inf
    hi_all = -math.inf
    abs_max = 0.0
    for fr in picked:
        n = _n_atoms(fr)
        if n == 0:
            continue
        try:
            vals = color_by_values(fr, col.key, bond_rules=bond_rules)
        except ValueError:
            continue
        vals = vals[: _main_count(fr, n)]
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        lo_all = min(lo_all, float(np.min(vals)))
        hi_all = max(hi_all, float(np.max(vals)))
        abs_max = max(abs_max, float(np.max(np.abs(vals))))
    if not math.isfinite(lo_all):
        return None
    low_k = col.key.lower()
    is_signed = col.signed or (
        low_k not in _BUILTIN_COLUMNS and low_k not in _UNSIGNED_SCALARS and lo_all < 0.0 < hi_all
    )
    if is_signed:
        return (-abs_max, abs_max) if abs_max > 0.0 else (-1.0, 1.0)
    return lo_all, hi_all


def format_colorbar_tick(value: float, lo: float, hi: float) -> str:
    """Compact tick label whose precision follows the colorbar span."""
    span = abs(hi - lo)
    if span >= 100.0 or (span >= 3.0 and float(value).is_integer()):
        return f"{value:.0f}"
    if span >= 1.0:
        return f"{value:.1f}"
    return f"{value:.3g}"
