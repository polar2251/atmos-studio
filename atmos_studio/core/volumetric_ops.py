"""Pure-NumPy volumetric analysis on :class:`~atmos_studio.core.isosurface.VolumetricGrid`.

- 2D cross sections (axis-aligned or arbitrary ``(hkl)``) by periodic trilinear interpolation,
  rendered with the ATMOS scientific colormaps.
- 1D planar averages, Baldereschi macroscopic averages and work functions from ``LOCPOT``.
- Grid arithmetic (``rho_AB - rho_A - rho_B``) and ``.cube`` / VASP writers that round-trip
  through :func:`~atmos_studio.core.isosurface.load_volumetric_grid`.

Grid sample ``(i, j, k)`` sits at fractional coordinate ``(i/nx, j/ny, k/nz)`` of ``grid.cell``
relative to ``grid.origin``; interpolation treats the grid as periodic. No Qt, OpenGL or Blender.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from atmos_studio.core.color_by import COLOR_BY_COLORMAPS
from atmos_studio.core.crystallography import (
    cell_matrix,
    d_spacing,
    format_miller,
    miller_indices,
    reciprocal_cell,
    reduce_miller,
)
from atmos_studio.core.isosurface import (
    _ATOMIC_SYMBOLS,
    BOHR_TO_ANGSTROM,
    VolumetricGrid,
    infer_volumetric_format,
)
from atmos_studio.core.vectors import _COLORMAP_STOPS

_AXIS_NAMES = "abc"


def _axis_index(axis: int | str) -> int:
    if isinstance(axis, bool):
        raise ValueError(f"axis must be 0, 1, 2 or 'a', 'b', 'c', got {axis!r}")
    if isinstance(axis, (int, np.integer)) and int(axis) in (0, 1, 2):
        return int(axis)
    if isinstance(axis, str):
        key = axis.strip().lower()
        lookup = {"a": 0, "b": 1, "c": 2, "x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}
        if key in lookup:
            return lookup[key]
    raise ValueError(f"axis must be 0, 1, 2 or 'a', 'b', 'c', got {axis!r}")


def _grid_values(grid: VolumetricGrid, channel: str | None, normalize_volume: bool | None) -> np.ndarray:
    data = np.asarray(grid.get_data(channel, normalize_volume=normalize_volume), dtype=np.float64)
    if data.ndim != 3 or min(data.shape) < 1:
        raise ValueError(f"volumetric data must be a non-empty 3D array, got shape {data.shape}")
    return data


def _grid_unit(grid: VolumetricGrid, normalize_volume: bool | None) -> str:
    """Same unit rule as ``VolumetricGrid.to_summary_dict`` without scanning the data."""
    eff = bool(grid.volume_normalized) if normalize_volume is None else bool(normalize_volume)
    if grid.format in ("chgcar", "chg", "aeccar", "parchg"):
        return "e/A^3" if eff else "e"
    if grid.format == "vasp":
        return "e/A^3" if eff else "a.u."
    if grid.format == "cube":
        raw_u = str(grid.units or "")
        if eff != bool(grid.volume_normalized) or not raw_u or raw_u in ("a.u.", "e/A^3"):
            return "e/A^3" if eff else "a.u."
        return raw_u
    return str(grid.units)


def trilinear_periodic(data: np.ndarray, frac: np.ndarray) -> np.ndarray:
    """Periodic trilinear interpolation of ``data (nx, ny, nz)`` at fractional coords ``(..., 3)``."""
    arr = np.asarray(data, dtype=np.float64)
    f = np.asarray(frac, dtype=np.float64)
    n = np.asarray(arr.shape, dtype=np.int64)
    g = f * n
    g0 = np.floor(g)
    t = g - g0
    i0 = np.mod(g0.astype(np.int64), n)
    i1 = np.mod(i0 + 1, n)
    out = np.zeros(f.shape[:-1], dtype=np.float64)
    for dx in (0, 1):
        ix = i1[..., 0] if dx else i0[..., 0]
        wx = t[..., 0] if dx else 1.0 - t[..., 0]
        for dy in (0, 1):
            iy = i1[..., 1] if dy else i0[..., 1]
            wy = t[..., 1] if dy else 1.0 - t[..., 1]
            for dz in (0, 1):
                iz = i1[..., 2] if dz else i0[..., 2]
                wz = t[..., 2] if dz else 1.0 - t[..., 2]
                out += wx * wy * wz * arr[ix, iy, iz]
    return out


# ---------------------------------------------------------------------------
# 2D cross sections
# ---------------------------------------------------------------------------


@dataclass
class VolumetricSlice2D:
    """A 2D cross section sampled on the parallelogram ``origin + s*basis_u + t*basis_v``.

    ``values[r, c]`` is the sample at ``s = c / W``, ``t = r / H`` (row index grows along
    ``basis_v``, i.e. matplotlib ``origin="lower"``); :func:`render_slice_rgba` flips rows so the
    image shows ``basis_v`` pointing up. The section is one periodic tile of the plane: tiling it
    by ``basis_u`` and ``basis_v`` covers the whole plane. ``gamma_deg`` is the angle between the
    two in-plane axes (90 for rectangular tiles).
    """

    values: np.ndarray
    width_a: float
    height_a: float
    vmin: float
    vmax: float
    plane_label: str
    axis_labels: tuple[str, str]
    d_spacing: float | None
    unit: str
    hkl: tuple[int, int, int]
    offset: float
    gamma_deg: float
    origin_cart: np.ndarray
    basis_u_cart: np.ndarray
    basis_v_cart: np.ndarray
    frac_origin: np.ndarray
    frac_u: np.ndarray
    frac_v: np.ndarray
    channel: str = ""

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.values.shape[0]), int(self.values.shape[1]))

    def sample_frac(self) -> np.ndarray:
        """Fractional coordinates ``(H, W, 3)`` of every sample (unwrapped)."""
        h, w = self.shape
        s = np.arange(w, dtype=np.float64) / w
        t = np.arange(h, dtype=np.float64) / h
        return self.frac_origin[None, None, :] + s[None, :, None] * self.frac_u[None, None, :] + t[:, None, None] * self.frac_v[None, None, :]

    def to_dict(self, *, include_values: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "shape": list(self.shape),
            "width_a": float(self.width_a),
            "height_a": float(self.height_a),
            "vmin": float(self.vmin),
            "vmax": float(self.vmax),
            "plane_label": self.plane_label,
            "axis_labels": list(self.axis_labels),
            "d_spacing": None if self.d_spacing is None else float(self.d_spacing),
            "unit": self.unit,
            "hkl": [int(x) for x in self.hkl],
            "offset": float(self.offset),
            "gamma_deg": float(self.gamma_deg),
            "origin_cart": [float(x) for x in self.origin_cart],
            "basis_u_cart": [float(x) for x in self.basis_u_cart],
            "basis_v_cart": [float(x) for x in self.basis_v_cart],
            "channel": self.channel,
        }
        if include_values:
            out["values"] = [[float(x) for x in row] for row in self.values]
        return out


def _resolution_pair(resolution: int | Sequence[int] | None, default: tuple[int, int]) -> tuple[int, int]:
    if resolution is None:
        w, h = default
    elif isinstance(resolution, (int, np.integer)) and not isinstance(resolution, bool):
        w = h = int(resolution)
    else:
        vals = list(resolution)
        if len(vals) != 2:
            raise ValueError(f"resolution must be an int or (width, height), got {resolution!r}")
        w, h = int(vals[0]), int(vals[1])
    if w < 2 or h < 2 or w > 8192 or h > 8192:
        raise ValueError(f"slice resolution must be within 2..8192 samples per side, got {(w, h)}")
    return w, h


def _extended_gcd(a: int, b: int) -> tuple[int, int, int]:
    """Return ``(g, x, y)`` with ``g = gcd(a, b) >= 0`` and ``a*x + b*y == g``."""
    old_r, r = int(a), int(b)
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def _prefer_sign(v: np.ndarray) -> np.ndarray:
    """Canonicalize sign of a non-zero integer vector: fewer negative entries, then positive leading entry."""
    pos, neg = v, -v
    key_p = (int(np.sum(pos < 0)), -int(pos[0]), -int(pos[1]), -int(pos[2]))
    key_n = (int(np.sum(neg < 0)), -int(neg[0]), -int(neg[1]), -int(neg[2]))
    return pos if key_p <= key_n else neg


def plane_lattice_basis(cell: Any, hkl: Any) -> tuple[np.ndarray, np.ndarray]:
    """Shortest primitive integer basis ``(t1, t2)`` of the lattice vectors lying in ``(hkl)``.

    Constructs an exact primitive Z-basis of ``{t in Z^3 : t . red == 0}`` in ``O(log m)`` via
    extended GCD, then runs 2D Lagrange-Gauss reduction in the Cartesian metric so ``t1`` is the
    shortest in-plane lattice vector and ``t2`` is the shortest independent one, oriented with
    ``(t1 x t2) . n_hkl > 0``.
    """
    a_mat = cell_matrix(cell)
    red, _g = reduce_miller(hkl)
    h, k, l = int(red[0]), int(red[1]), int(red[2])
    if h == 0 and k == 0:
        v1 = np.array([1, 0, 0], dtype=np.int64)
        v2 = np.array([0, 1, 0], dtype=np.int64)
    else:
        g, x, y = _extended_gcd(h, k)
        v1 = np.array([-k // g, h // g, 0], dtype=np.int64)
        v2 = np.array([-l * x, -l * y, g], dtype=np.int64)

    c1 = v1.astype(np.float64) @ a_mat
    c2 = v2.astype(np.float64) @ a_mat
    for _ in range(256):
        if float(c2 @ c2) < float(c1 @ c1) - 1e-12:
            v1, v2 = v2, v1
            c1, c2 = c2, c1
        denom = float(c1 @ c1)
        if denom <= 1e-30:
            break
        mu = int(round(float(c1 @ c2) / denom))
        if mu == 0:
            break
        v2 = v2 - mu * v1
        c2 = v2.astype(np.float64) @ a_mat

    # Break equal-length ties cleanly and canonicalize signs
    if abs(float(c1 @ c1) - float(c2 @ c2)) <= 1e-9 * max(float(c1 @ c1), 1.0):
        cands = [_prefer_sign(v1), _prefer_sign(v2)]
        cands.sort(key=lambda v: (int(np.sum(v < 0)), -int(v[0]), -int(v[1]), -int(v[2])))
        v1, v2 = cands[0], cands[1]
    else:
        v1 = _prefer_sign(v1)
    g_vec = red.astype(np.float64) @ reciprocal_cell(a_mat)
    if float(np.cross(v1.astype(np.float64) @ a_mat, v2.astype(np.float64) @ a_mat) @ g_vec) < 0.0:
        v2 = -v2
    return v1.astype(np.int64), v2.astype(np.int64)


def _angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    cos_v = float(u @ v) / max(1e-15, float(np.linalg.norm(u) * np.linalg.norm(v)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_v))))


def slice_volumetric_2d(
    grid: VolumetricGrid,
    *,
    axis: int | str | None = None,
    hkl: Sequence[int] | None = None,
    offset: float = 0.0,
    channel: str | None = None,
    normalize_volume: bool | None = None,
    resolution: int | Sequence[int] | None = None,
) -> VolumetricSlice2D:
    """2D cross section of a volumetric grid.

    Axis-aligned (``axis`` = 0/1/2 or ``"a"``/``"b"``/``"c"``): the lattice plane spanned by the
    two other axes at fractional ``offset`` along ``axis`` (wrapped into ``[0, 1)``). In-plane
    axes are cyclic (``c`` -> ``a, b``; ``a`` -> ``b, c``; ``b`` -> ``c, a``). The default resolution
    is the native grid, so a slice at ``offset = k / n`` reproduces the stored grid plane.

    Miller (``hkl``): the plane ``h*u + k*v + l*w = offset`` (``offset`` in units of ``d_hkl``,
    as in :func:`~atmos_studio.core.crystallography.lattice_plane_polygon`), sampled over one
    primitive tile of the in-plane lattice (:func:`plane_lattice_basis`), starting at the foot
    of the perpendicular from the cell origin. The default resolution matches the finest voxel
    spacing (8..1024 samples per side).

    ``resolution`` is an int (square) or ``(width, height)`` in samples. With neither ``axis``
    nor ``hkl`` the ``c`` axis is used.
    """
    if axis is not None and hkl is not None:
        raise ValueError("give either axis or hkl, not both")
    off = float(offset)
    if not math.isfinite(off):
        raise ValueError(f"offset must be finite, got {offset!r}")
    data = _grid_values(grid, channel, normalize_volume)
    a_mat = cell_matrix(grid.cell)
    origin = np.asarray(grid.origin, dtype=np.float64).reshape(3)
    n = data.shape
    ch = (str(channel).strip() if channel else "") or grid.default_channel

    if hkl is None:
        ax = _axis_index(2 if axis is None else axis)
        j, k = (ax + 1) % 3, (ax + 2) % 3
        off = off % 1.0
        w, h = _resolution_pair(resolution, (n[j], n[k]))
        e = np.zeros(3, dtype=np.int64)
        e[ax] = 1
        frac_o = np.zeros(3, dtype=np.float64)
        frac_o[ax] = off
        frac_u = np.zeros(3, dtype=np.float64)
        frac_u[j] = 1.0
        frac_v = np.zeros(3, dtype=np.float64)
        frac_v[k] = 1.0
        hkl_t = (int(e[0]), int(e[1]), int(e[2]))
        label = f"{format_miller(hkl_t)} at {_AXIS_NAMES[ax]} = {off:.3f}"
        axis_labels = (_AXIS_NAMES[j], _AXIS_NAMES[k])
    else:
        idx = miller_indices(hkl)
        t1, t2 = plane_lattice_basis(a_mat, idx)
        g_vec = idx.astype(np.float64) @ reciprocal_cell(a_mat)
        r0 = off * g_vec / float(g_vec @ g_vec)  # foot of the perpendicular, |r0| = offset * d_hkl
        frac_o = r0 @ np.linalg.inv(a_mat)
        frac_u = t1.astype(np.float64)
        frac_v = t2.astype(np.float64)
        steps = np.linalg.norm(a_mat, axis=1) / np.asarray(n, dtype=np.float64)
        step = max(1e-6, float(np.min(steps)))
        len_u = float(np.linalg.norm(frac_u @ a_mat))
        len_v = float(np.linalg.norm(frac_v @ a_mat))
        default = (
            int(min(1024, max(8, math.ceil(len_u / step)))),
            int(min(1024, max(8, math.ceil(len_v / step)))),
        )
        w, h = _resolution_pair(resolution, default)
        hkl_t = (int(idx[0]), int(idx[1]), int(idx[2]))
        label = f"{format_miller(hkl_t)} at {off:g} d"
        axis_labels = (format_miller(t1, "[]"), format_miller(t2, "[]"))

    s = np.arange(w, dtype=np.float64) / w
    t = np.arange(h, dtype=np.float64) / h
    frac = frac_o[None, None, :] + s[None, :, None] * frac_u[None, None, :] + t[:, None, None] * frac_v[None, None, :]
    values = trilinear_periodic(data, frac)
    u_cart = frac_u @ a_mat
    v_cart = frac_v @ a_mat
    finite = values[np.isfinite(values)]
    return VolumetricSlice2D(
        values=values,
        width_a=float(np.linalg.norm(u_cart)),
        height_a=float(np.linalg.norm(v_cart)),
        vmin=float(np.min(finite)) if finite.size else 0.0,
        vmax=float(np.max(finite)) if finite.size else 0.0,
        plane_label=label,
        axis_labels=axis_labels,
        d_spacing=d_spacing(a_mat, hkl_t),
        unit=_grid_unit(grid, normalize_volume),
        hkl=hkl_t,
        offset=off,
        gamma_deg=_angle_deg(u_cart, v_cart),
        origin_cart=origin + frac_o @ a_mat,
        basis_u_cart=u_cart,
        basis_v_cart=v_cart,
        frac_origin=frac_o,
        frac_u=frac_u,
        frac_v=frac_v,
        channel=ch,
    )


def _colormap_rgb_u8(cmap: str, t: np.ndarray) -> np.ndarray:
    """``(N, 3)`` uint8 colors of the 5-stop colormaps (same interpolation as ``color_by``)."""
    stops = np.asarray(_COLORMAP_STOPS[cmap], dtype=np.float64)
    tt = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    scaled = tt * (len(stops) - 1)
    idx = np.minimum(len(stops) - 2, np.floor(scaled).astype(np.intp))
    frac = (scaled - idx)[..., None]
    return np.rint(stops[idx] + (stops[idx + 1] - stops[idx]) * frac).astype(np.uint8)


def render_slice_rgba(
    slice_2d: VolumetricSlice2D,
    *,
    colormap: str = "cividis",
    vmin: float | None = None,
    vmax: float | None = None,
    symmetric: bool = False,
) -> np.ndarray:
    """``(H, W, 4)`` uint8 RGBA image of a slice, ``basis_v`` pointing up (row 0 = top).

    ``colormap`` is one of ``color_by.COLOR_BY_COLORMAPS`` (``cividis``, ``viridis``, ``plasma``,
    ``coolwarm``, ``teal_burgundy``); rainbow maps such as ``jet`` are not offered.
    ``symmetric=True`` centers the range on zero (``[-m, m]``, ``m = max(|vmin|, |vmax|)``) for
    signed fields such as charge-density differences. Non-finite samples are transparent.
    """
    cmap = str(colormap).strip().lower()
    if cmap not in COLOR_BY_COLORMAPS:
        raise ValueError(f"Unknown colormap {colormap!r}; expected one of {list(COLOR_BY_COLORMAPS)}")
    vals = np.asarray(slice_2d.values, dtype=np.float64)
    lo = float(slice_2d.vmin if vmin is None else vmin)
    hi = float(slice_2d.vmax if vmax is None else vmax)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"vmin/vmax must be finite, got {(lo, hi)}")
    if hi < lo:
        raise ValueError(f"vmax ({hi}) must be >= vmin ({lo})")
    if symmetric:
        m = max(abs(lo), abs(hi))
        lo, hi = -m, m
    finite = np.isfinite(vals)
    span = hi - lo
    t = np.full(vals.shape, 0.5, dtype=np.float64)
    if span > 0.0:
        t[finite] = (vals[finite] - lo) / span
    rgba = np.zeros(vals.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = _colormap_rgb_u8(cmap, t)
    rgba[..., 3] = np.where(finite, 255, 0).astype(np.uint8)
    rgba[~finite, :3] = 0
    return np.ascontiguousarray(rgba[::-1])


# ---------------------------------------------------------------------------
# Planar average, macroscopic average and work function
# ---------------------------------------------------------------------------


@dataclass
class PlanarAverageResult:
    """Plane-averaged profile along one lattice axis.

    ``z_angstrom[i] = i * height_a / N`` is the height along the normal to the two averaged axes
    (``height_a = V / |a_j x a_k|``, equal to ``|c|`` for ``axis=2`` in an orthogonal cell).
    """

    axis: int
    z_angstrom: np.ndarray
    values: np.ndarray
    macro_values: np.ndarray | None
    macro_window_a: float | None
    height_a: float
    unit: str
    channel: str
    cell: np.ndarray
    origin: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": int(self.axis),
            "z_angstrom": [float(x) for x in self.z_angstrom],
            "values": [float(x) for x in self.values],
            "macro_values": None if self.macro_values is None else [float(x) for x in self.macro_values],
            "macro_window_a": None if self.macro_window_a is None else float(self.macro_window_a),
            "height_a": float(self.height_a),
            "unit": self.unit,
            "channel": self.channel,
        }


def periodic_boxcar(values: np.ndarray, width_pts: float) -> np.ndarray:
    """Centered periodic running mean over ``width_pts`` samples (fractional widths allowed).

    Weights are the overlap of a box of width ``width_pts`` with each sample cell, so the window
    stays centered for even and fractional widths; a window spanning one period of an oscillation
    removes it exactly (the Baldereschi macroscopic average).
    """
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    n = v.size
    w = float(width_pts)
    if not math.isfinite(w) or w <= 0.0:
        raise ValueError(f"window width must be > 0 samples, got {width_pts!r}")
    if n == 0:
        return v.copy()
    if w >= n:
        return np.full(n, float(np.mean(v)))
    half = 0.5 * w
    k_max = int(math.ceil(half + 0.5))
    offs = np.arange(-k_max, k_max + 1)
    weights = np.clip(half + 0.5 - np.abs(offs), 0.0, 1.0)
    weights /= float(np.sum(weights))
    out = np.zeros(n, dtype=np.float64)
    for o, wt in zip(offs.tolist(), weights.tolist()):
        if wt > 0.0:
            out += wt * np.roll(v, -o)
    return out


def planar_average(
    grid: VolumetricGrid,
    *,
    axis: int | str = 2,
    macro_window_a: float | None = None,
    channel: str | None = None,
    normalize_volume: bool | None = None,
) -> PlanarAverageResult:
    """Average the grid over the two axes perpendicular to ``axis`` (default ``c``).

    ``macro_window_a`` (A) adds a periodic boxcar macroscopic average along ``axis``; set it to
    the interlayer spacing to remove atomic-plane oscillations at interfaces and slabs.
    """
    ax = _axis_index(axis)
    data = _grid_values(grid, channel, normalize_volume)
    a_mat = cell_matrix(grid.cell)
    others = tuple(i for i in range(3) if i != ax)
    vals = data.mean(axis=others)
    vol = abs(float(np.linalg.det(a_mat)))
    area = float(np.linalg.norm(np.cross(a_mat[others[0]], a_mat[others[1]])))
    height = vol / area
    n = vals.size
    z = np.arange(n, dtype=np.float64) * (height / n)
    macro = None
    win: float | None = None
    if macro_window_a is not None:
        win = float(macro_window_a)
        if not math.isfinite(win) or win <= 0.0:
            raise ValueError(f"macro_window_a must be > 0 A, got {macro_window_a!r}")
        macro = periodic_boxcar(vals, win / (height / n))
    ch = (str(channel).strip() if channel else "") or grid.default_channel
    return PlanarAverageResult(
        axis=ax,
        z_angstrom=z,
        values=vals,
        macro_values=macro,
        macro_window_a=win,
        height_a=height,
        unit=_grid_unit(grid, normalize_volume),
        channel=ch,
        cell=a_mat.copy(),
        origin=np.asarray(grid.origin, dtype=np.float64).reshape(3).copy(),
    )


def planar_average_to_csv(profile: PlanarAverageResult) -> str:
    """CSV text with ``z_angstrom``, ``planar_average`` and (if computed) ``macroscopic_average``."""
    buf = io.StringIO()
    cols = ["z_angstrom", "planar_average"]
    if profile.macro_values is not None:
        cols.append("macroscopic_average")
    buf.write(",".join(cols) + "\n")
    for i in range(len(profile.z_angstrom)):
        row = [f"{float(profile.z_angstrom[i]):.6f}", f"{float(profile.values[i]):.10g}"]
        if profile.macro_values is not None:
            row.append(f"{float(profile.macro_values[i]):.10g}")
        buf.write(",".join(row) + "\n")
    return buf.getvalue()


@dataclass
class WorkFunctionResult:
    """Vacuum level and work function from a planar-averaged electrostatic potential."""

    vacuum_level_ev: float
    vacuum_std_ev: float
    vacuum_slope_ev_per_a: float
    fermi_ev: float | None
    work_function_ev: float | None
    vacuum_region_a: tuple[float, float]
    vacuum_gap_a: float
    method: str
    n_points: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vacuum_level_ev": float(self.vacuum_level_ev),
            "vacuum_std_ev": float(self.vacuum_std_ev),
            "vacuum_slope_ev_per_a": float(self.vacuum_slope_ev_per_a),
            "fermi_ev": None if self.fermi_ev is None else float(self.fermi_ev),
            "work_function_ev": None if self.work_function_ev is None else float(self.work_function_ev),
            "vacuum_region_a": [float(self.vacuum_region_a[0]), float(self.vacuum_region_a[1])],
            "vacuum_gap_a": float(self.vacuum_gap_a),
            "method": self.method,
            "n_points": int(self.n_points),
            "warnings": list(self.warnings),
        }


def _circular_window_mean(arr: np.ndarray, w: int) -> np.ndarray:
    """Mean of ``arr[i : i + w]`` (wrapping) for every start ``i``."""
    n = arr.size
    ext = np.concatenate([arr, arr[: w - 1]]) if w > 1 else arr
    cs = np.concatenate([[0.0], np.cumsum(ext)])
    return (cs[w : w + n] - cs[:n]) / w


def _structure_axis_fractions(structure: Mapping[str, Any], profile: PlanarAverageResult) -> np.ndarray:
    symbols = list(structure.get("symbols") or [])
    ghost = structure.get("ghost_start_index")
    n = int(ghost) if isinstance(ghost, (int, np.integer)) and not isinstance(ghost, bool) and 0 <= int(ghost) < len(symbols) else len(symbols)
    if n == 0:
        raise ValueError("structure has no atoms to locate the vacuum gap")
    if structure.get("has_cell") and structure.get("cell") is not None:
        diff = float(np.max(np.abs(np.asarray(structure["cell"], dtype=np.float64) - np.asarray(profile.cell, dtype=np.float64))))
        if diff > 1e-2:
            raise ValueError(f"structure cell differs from the volumetric profile cell by {diff:.4g} A")
    pos_raw = structure.get("positions")
    if pos_raw is None:
        raise ValueError("structure has no positions to locate the vacuum gap")
    pos = np.asarray(pos_raw, dtype=np.float64).reshape(-1, 3)
    if len(pos) < n:
        raise ValueError(f"structure has {n} symbols but only {len(pos)} positions")
    pos = pos[:n]
    frac = (pos - profile.origin) @ np.linalg.inv(profile.cell)
    return np.mod(frac[:, profile.axis], 1.0)


def compute_work_function(
    profile: PlanarAverageResult,
    *,
    fermi_ev: float | None = None,
    structure: Mapping[str, Any] | None = None,
    flatness_tol_ev: float = 0.05,
    plateau_window_a: float | None = None,
) -> WorkFunctionResult:
    """Vacuum level (mean over the middle 40 % of the vacuum) and ``phi = V_vac - E_F``.

    Vacuum location:

    - with ``structure`` (atoms in the same cell as the grid): the largest periodic gap between
      atomic planes along ``profile.axis`` (``method="structure_gap"``);
    - otherwise the flattest window (lowest mean ``|dV/dz|``, width ``plateau_window_a``, default
      10 % of the period) among windows whose mean lies in the upper half of the profile range -
      the vacuum is the potential maximum for electrons - grown while the profile stays within
      ``flatness_tol_ev`` of the window mean (``method="plateau"``).

    ``vacuum_std_ev`` above ``flatness_tol_ev`` adds a warning: the vacuum is not flat (dipole
    correction needed, or vacuum too thin). ``work_function_ev`` is ``None`` without ``fermi_ev``.
    The raw planar average is used, not the macroscopic average.
    """
    v = np.asarray(profile.values, dtype=np.float64)
    n = v.size
    if n < 4:
        raise ValueError(f"profile needs at least 4 points, got {n}")
    tol = float(flatness_tol_ev)
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError(f"flatness_tol_ev must be > 0, got {flatness_tol_ev!r}")
    height = float(profile.height_a)
    dz = height / n
    notes: list[str] = []
    if str(profile.unit) != "eV":
        notes.append(f"Profile unit is {profile.unit!r}, not 'eV'; load a LOCPOT for a work function.")

    if structure is not None:
        fr = np.sort(_structure_axis_fractions(structure, profile))
        gaps = np.diff(np.concatenate([fr, [fr[0] + 1.0]]))
        gi = int(np.argmax(gaps))
        start, gap = float(fr[gi]), float(gaps[gi])
        method = "structure_gap"
    else:
        w = int(round(plateau_window_a / dz)) if plateau_window_a is not None else int(round(0.1 * n))
        w = max(3, min(n - 1, w))
        grad = np.abs((np.roll(v, -1) - np.roll(v, 1)) / (2.0 * dz))
        g_mean = _circular_window_mean(grad, w)
        v_mean = _circular_window_mean(v, w)
        v_lo, v_hi = float(np.min(v)), float(np.max(v))
        cand = np.flatnonzero(v_mean >= v_lo + 0.5 * (v_hi - v_lo))
        if cand.size == 0:
            cand = np.arange(n)
        best = int(cand[int(np.argmin(g_mean[cand]))])
        level = float(v_mean[best])
        lo_i, hi_i = best, best + w - 1  # inclusive, unwrapped indices
        while hi_i - lo_i + 1 < n and abs(v[(lo_i - 1) % n] - level) <= tol:
            lo_i -= 1
        while hi_i - lo_i + 1 < n and abs(v[(hi_i + 1) % n] - level) <= tol:
            hi_i += 1
        start, gap = lo_i / n, (hi_i - lo_i) / n
        method = "plateau"

    gap_a = gap * height
    if gap_a < 5.0:
        notes.append(f"Vacuum region is only {gap_a:.2f} A wide; the vacuum level may not be converged.")
    region_lo = (start + 0.3 * gap) % 1.0
    region_len = 0.4 * gap
    fz = np.arange(n, dtype=np.float64) / n
    rel = np.mod(fz - region_lo, 1.0)
    mask = rel <= region_len + 1e-12
    if not np.any(mask):
        mask[int(round((region_lo + 0.5 * region_len) * n)) % n] = True
    sel = v[mask]
    z_unwrapped = (region_lo + rel[mask]) * height
    vac = float(np.mean(sel))
    std = float(np.std(sel))
    slope = float(np.polyfit(z_unwrapped, sel, 1)[0]) if sel.size >= 2 else 0.0
    if sel.size < 3:
        notes.append(f"Only {sel.size} grid point(s) inside the vacuum averaging window; refine the grid.")
    if std > tol:
        notes.append(
            f"Vacuum potential is not flat (std {std:.3f} eV, slope {slope:.4f} eV/A over the averaging window): "
            "use a dipole correction (LDIPOL/IDIPOL) or a thicker vacuum."
        )
    fermi = None if fermi_ev is None else float(fermi_ev)
    if fermi is not None and not math.isfinite(fermi):
        raise ValueError(f"fermi_ev must be finite, got {fermi_ev!r}")
    return WorkFunctionResult(
        vacuum_level_ev=vac,
        vacuum_std_ev=std,
        vacuum_slope_ev_per_a=slope,
        fermi_ev=fermi,
        work_function_ev=None if fermi is None else vac - fermi,
        vacuum_region_a=(region_lo * height, (region_lo + region_len) * height),
        vacuum_gap_a=gap_a,
        method=method,
        n_points=int(sel.size),
        warnings=notes,
    )


# ---------------------------------------------------------------------------
# Grid arithmetic and writers
# ---------------------------------------------------------------------------


def combine_volumetric_grids(
    grids: Sequence[VolumetricGrid],
    weights: Sequence[float],
    *,
    cell_tol: float = 1e-3,
    channel: str | None = None,
) -> VolumetricGrid:
    """``sum(w_i * grid_i)`` on identical grids, e.g. ``[1, -1, -1]`` for ``rho_AB - rho_A - rho_B``.

    All grids must share the grid shape and cell (max component difference <= ``cell_tol`` A).
    Values are combined in grid 1's normalization (``volume_normalized``); other grids are
    converted to it. Atoms, cell, origin, units and format come from grid 1 (the combined system
    in a charge-density difference). The result has the single channel ``"total"``.
    """
    gs = list(grids)
    ws = [float(w) for w in weights]
    if not gs:
        raise ValueError("combine_volumetric_grids needs at least one grid")
    if len(ws) != len(gs):
        raise ValueError(f"got {len(gs)} grids but {len(ws)} weights")
    if not all(math.isfinite(w) for w in ws):
        raise ValueError(f"weights must be finite, got {ws}")
    ref = gs[0]
    norm0 = bool(ref.volume_normalized)
    ref_scaling = ref.unit_scaling()
    base = np.asarray(ref.get_data(channel, normalize_volume=norm0), dtype=np.float64)
    ref_cell = np.asarray(ref.cell, dtype=np.float64)
    ref_origin = np.asarray(ref.origin, dtype=np.float64).reshape(3)
    total = ws[0] * base
    for i, g in enumerate(gs[1:], start=2):
        g_scaling = g.unit_scaling()
        if ref_scaling != g_scaling and "potential_or_scalar" not in (ref_scaling, g_scaling):
            # Convert both physical charge densities through e/A^3 so CHGCAR <-> Gaussian .cube arithmetic stays exact
            arr_ang = np.asarray(g.get_data(channel, normalize_volume=True), dtype=np.float64)
            if ref_scaling == "bohr_density":
                arr = arr_ang if norm0 else (arr_ang * (BOHR_TO_ANGSTROM ** 3))
            else:
                arr = arr_ang if norm0 else (arr_ang * float(g.cell_volume))
        else:
            arr = np.asarray(g.get_data(channel, normalize_volume=norm0), dtype=np.float64)
        if arr.shape != base.shape:
            raise ValueError(f"Grid {i} shape {tuple(arr.shape)} does not match Grid 1 {tuple(base.shape)}")
        diff = float(np.max(np.abs(np.asarray(g.cell, dtype=np.float64) - ref_cell)))
        if diff > float(cell_tol):
            raise ValueError(f"Grid {i} cell differs from Grid 1 by {diff:.4g} A (cell_tol = {cell_tol:g} A)")
        orig_diff = float(np.max(np.abs(np.asarray(g.origin, dtype=np.float64).reshape(3) - ref_origin)))
        if orig_diff > float(cell_tol):
            raise ValueError(f"Grid {i} origin differs from Grid 1 by {orig_diff:.4g} A (cell_tol = {cell_tol:g} A)")
        total = total + ws[i - 1] * arr
    return VolumetricGrid(
        symbols=list(ref.symbols),
        positions=np.array(ref.positions, dtype=np.float64, copy=True),
        cell=ref_cell.copy(),
        pbc=tuple(ref.pbc),
        origin=np.array(ref.origin, dtype=np.float64, copy=True),
        step_vecs=np.array(ref.step_vecs, dtype=np.float64, copy=True),
        data_blocks={"total": total},
        default_channel="total",
        format=ref.format,
        pbc_grid=tuple(ref.pbc_grid),
        units=ref.units,
        volume_normalized=norm0,
        cell_volume=float(ref.cell_volume),
        source_path="",
        metadata={
            "combined_from": [str(g.source_path) for g in gs],
            "weights": ws,
            "channel": (str(channel).strip() if channel else "") or ref.default_channel,
            "unit_scaling": ref_scaling,
            "atmos_meta": bool(ref.metadata.get("atmos_meta", ref.format != "cube")),
        },
    )


_VASP_FORMATS = ("chgcar", "aeccar", "locpot", "elfcar", "vasp")


def _atoms_for_writing(grid: VolumetricGrid, structure: Mapping[str, Any] | None) -> tuple[list[str], np.ndarray]:
    if structure is None:
        return list(grid.symbols), np.asarray(grid.positions, dtype=np.float64).reshape(-1, 3)
    symbols = [str(s) for s in (structure.get("symbols") or [])]
    ghost = structure.get("ghost_start_index")
    if isinstance(ghost, (int, np.integer)) and not isinstance(ghost, bool) and 0 <= int(ghost) < len(symbols):
        symbols = symbols[: int(ghost)]
    pos_raw = structure.get("positions")
    pos = np.asarray(pos_raw if pos_raw is not None else np.zeros((0, 3)), dtype=np.float64).reshape(-1, 3)[: len(symbols)]
    if len(pos) != len(symbols):
        raise ValueError(f"structure has {len(symbols)} symbols but {len(pos)} positions")
    if structure.get("has_cell") and structure.get("cell") is not None:
        diff = float(np.max(np.abs(np.asarray(structure["cell"], dtype=np.float64) - np.asarray(grid.cell, dtype=np.float64))))
        if diff > 1e-3:
            raise ValueError(f"structure cell differs from the grid cell by {diff:.4g} A")
    return symbols, pos


def _z_number(symbol: str) -> int:
    try:
        return _ATOMIC_SYMBOLS.index(symbol)
    except ValueError:
        return 0


def _format_block(values: np.ndarray, per_line: int, fmt: str) -> str:
    """``per_line`` values per line, each formatted with ``fmt`` (e.g. ``" %.11E"``), no trailing newline."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    n_full = flat.size // per_line
    buf = io.StringIO()
    if n_full:
        np.savetxt(buf, flat[: n_full * per_line].reshape(n_full, per_line), fmt=fmt, delimiter="")
    rest = flat[n_full * per_line :]
    if rest.size:
        buf.write("".join(fmt % float(x) for x in rest) + "\n")
    return buf.getvalue().rstrip("\n")


def write_volumetric_grid(
    path: str | Path,
    grid: VolumetricGrid,
    structure: Mapping[str, Any] | None = None,
    *,
    fmt: str | None = None,
    channel: str | None = None,
) -> Path:
    """Write one channel of ``grid`` as Gaussian ``.cube`` or VASP ``CHGCAR``/``AECCAR``/``LOCPOT``/``ELFCAR``.

    The format comes from ``fmt`` or the file name (as in ``load_volumetric_grid``). ``structure``
    (neutral dict, same cell) replaces the grid's atoms in the header.

    - ``.cube``: lengths in Bohr (positive voxel counts), Z numbers from symbols, values written
      verbatim as stored, so ``load_volumetric_grid`` returns them unchanged.
    - ``CHGCAR`` / ``AECCAR``: VASP stores ``rho * V_cell``; the writer emits
      ``grid.get_data(normalize_volume=False)``, so a volume-normalized grid (e/A^3) is multiplied
      by ``V_cell`` and ``load_volumetric_grid`` (which divides by ``V_cell``) restores it.
    - ``LOCPOT`` / ``ELFCAR`` / generic VASP: values written verbatim. VASP has no grid origin, so
      atoms are written as fractional coordinates relative to ``grid.origin``.

    Only one data block is written (no spin blocks, no PAW augmentation occupancies).
    """
    out = Path(path).expanduser()
    norm_fmt = infer_volumetric_format(out, fmt=fmt or "auto")
    symbols, positions = _atoms_for_writing(grid, structure)
    a_mat = cell_matrix(grid.cell)
    origin = np.asarray(grid.origin, dtype=np.float64).reshape(3)
    ch = (str(channel).strip() if channel else "") or grid.default_channel

    if norm_fmt == "cube":
        data = np.asarray(grid.get_data(ch), dtype=np.float64)
        if not np.all(np.isfinite(data)):
            raise ValueError("Cannot write volumetric grid containing NaN or Inf values")
        nx, ny, nz = data.shape
        steps = np.asarray(grid.step_vecs, dtype=np.float64).reshape(3, 3)
        b = 1.0 / BOHR_TO_ANGSTROM
        pbc_bits = "".join("1" if bool(p) else "0" for p in tuple(grid.pbc_grid)[:3]).ljust(3, "0")
        lines = [
            "ATMOS volumetric grid",
            f"channel {ch} units {grid.units or 'a.u.'} volume_normalized {bool(grid.volume_normalized)} pbc {pbc_bits}",
            f"{len(symbols):5d} {origin[0] * b:18.12f} {origin[1] * b:18.12f} {origin[2] * b:18.12f}",
        ]
        for n_i, vec in zip((nx, ny, nz), steps):
            lines.append(f"{n_i:5d} {vec[0] * b:18.12f} {vec[1] * b:18.12f} {vec[2] * b:18.12f}")
        for sym, p in zip(symbols, positions):
            z = _z_number(sym)
            lines.append(f"{z:5d} {float(z):12.6f} {p[0] * b:18.12f} {p[1] * b:18.12f} {p[2] * b:18.12f}")
        # Gaussian layout: z fastest, a new line after every (x, y) row of nz values
        if nz % 6 == 0:
            body = _format_block(data.reshape(-1), 6, " %.10E")
        else:
            rows_2d = data.reshape(nx * ny, nz)
            n_full6 = nz // 6
            buf_full = io.StringIO()
            if n_full6:
                np.savetxt(buf_full, rows_2d[:, : n_full6 * 6].reshape(nx * ny * n_full6, 6), fmt=" %.10E", delimiter="")
            full_lines = buf_full.getvalue().splitlines()
            buf_rem = io.StringIO()
            np.savetxt(buf_rem, rows_2d[:, n_full6 * 6 :], fmt=" %.10E", delimiter="")
            rem_lines = buf_rem.getvalue().splitlines()
            if n_full6:
                interleaved: list[str] = []
                for r_i in range(nx * ny):
                    base_i = r_i * n_full6
                    interleaved.extend(full_lines[base_i : base_i + n_full6])
                    interleaved.append(rem_lines[r_i])
                body = "\n".join(interleaved)
            else:
                body = "\n".join(rem_lines)
        out.write_text("\n".join(lines) + "\n" + body + "\n", encoding="utf-8")
        return out

    if norm_fmt not in _VASP_FORMATS:  # pragma: no cover - infer_volumetric_format is exhaustive
        raise ValueError(f"Unsupported output format {norm_fmt!r}")
    if not symbols:
        raise ValueError("VASP volumetric files need at least one atom (POSCAR species line)")
    if norm_fmt in ("chgcar", "aeccar"):
        g_scaling = grid.unit_scaling()
        if g_scaling == "bohr_density":
            if grid.cell_volume <= 1e-12:
                raise ValueError(f"Cannot convert density grid to {norm_fmt.upper()} with singular cell volume {grid.cell_volume}.")
            data = np.asarray(grid.get_data(ch, normalize_volume=True), dtype=np.float64) * float(grid.cell_volume)
        else:
            data = np.asarray(grid.get_data(ch, normalize_volume=False), dtype=np.float64)
    else:
        data = np.asarray(grid.get_data(ch), dtype=np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError("Cannot write volumetric grid containing NaN or Inf values")
    nx, ny, nz = data.shape
    species: list[str] = []
    counts: list[int] = []
    for sym in symbols:  # consecutive runs; repeated species tokens are valid VASP5
        if species and species[-1] == sym:
            counts[-1] += 1
        else:
            species.append(sym)
            counts.append(1)
    frac = (positions - origin) @ np.linalg.inv(a_mat)
    lines = [f"ATMOS {norm_fmt.upper()} channel {ch}", "   1.00000000000000"]
    for row in a_mat:
        lines.append(f"  {row[0]:20.12f}{row[1]:20.12f}{row[2]:20.12f}")
    lines.append("   " + "   ".join(species))
    lines.append("   " + "   ".join(str(c) for c in counts))
    lines.append("Direct")
    for f in frac:
        lines.append(f"  {f[0]:.12f}  {f[1]:.12f}  {f[2]:.12f}")
    lines.append("")
    lines.append(f" {nx:5d} {ny:5d} {nz:5d}")
    body = _format_block(data.reshape(-1, order="F"), 5, " %.11E")
    out.write_text("\n".join(lines) + "\n" + body + "\n", encoding="utf-8")
    return out
