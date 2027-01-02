"""Lightweight NumPy/Pillow 3D orthographic camera and shaded viewport renderer.

Matches Blender's camera quaternion and orthographic framing math so views
rotated interactively in the desktop GUI reproduce 1:1 in Blender Cycles.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import combinations
import logging
import math
from typing import Any

import numpy as np

_LOG = logging.getLogger(__name__)

from atmos_studio.core.dimers import (
    build_dimer_render_data,
    expand_multi_order_bond_segments,
)
from atmos_studio.core.isosurface import (
    apply_iso_spec_overrides,
    decode_isosurface_mesh_payload,
    extract_isosurfaces_from_grid,
    load_volumetric_grid,
    select_style_iso_specs,
)
from atmos_studio.core.schema import (
    SCHEMA_VERSION,
    validate_style_dict,
    validate_view_dict,
)
from atmos_studio.core.topology import ANIONS, BondRules
from atmos_studio.core.vectors import (
    DEFAULT_MAGMOM_COLOR,
    DEFAULT_VECTOR_COLOR,
    VECTOR_ANCHORS,
    VECTOR_COLORMAPS,
    VECTOR_NORMALIZATIONS,
    coerce_vector_array_f64,
    compute_vector_arrows_spec,  # noqa: F401
    normalize_hex_color,
    resolve_vector_field_from_structure,
    sample_colormap_hex,  # noqa: F401
)
from atmos_studio.elements import (
    ALKALI_ALKALINE_METALS,
    COVALENT_RADII,
    METAL_ELEMENTS,
    normalize_atom_style_name,
    resolve_atom_material_kwargs,
    resolve_atom_radius_for_style,
    resolve_element_color,
    resolve_atom_color_source,
    resolve_per_atom_override,
    resolve_style_light_sources,
    structure_color_by_colors,
    structure_colors_override_site,
)
from atmos_studio.finishes import shader_mode_id
from atmos_studio.core.camera import (  # noqa: F401
    Quat,
    axes_to_quat,
    compute_cell_parameters,
    direction_to_quat,
    is_tilted_cell,
    minimum_image_vector,
    normalize_overlay_pos,
    orbit_quat,
    preset_to_quat,
    quat_from_axis_angle,
    quat_mul,
    quat_normalize,
    quat_to_axes,
)
from atmos_studio.render.fast_pillow import (  # noqa: F401
    Image,
    _HAS_PIL,
    _apply_thin_outline,
    _blit_rgba,
    _draw_dashed_segment,
    _hex_to_rgb,
    _hex_to_rgb01,
    _interactive_lod_scale,
    _load_overlay_font,
    _make_legend_orb_patch,
    _needs_dark_rim_outline,
    _needs_light_outline,
    _overlay_scale,
    _parse_offset_frac,
    _shade_hex,
    _shade_rgba_tuple,
    atom_label,
    build_sphere_sprite,
    choose_scale_bar_angstrom,
    collect_legend_entries,
    colormap_info_from_meta,
    compose_dual_view_panel,
    compose_multi_panel_strip,
    compute_annotation_arc_points,
    compute_annotation_visual,
    compute_z_colormap_colors,
    normalize_annotations_list,
    render_annotations_overlay,
    render_atom_labels_and_selection_overlay,
    render_colorbar_overlay,
    render_emitter_glow_underlay,
    render_legend_overlay,
    render_measurement_callout_overlay,
    render_reference_axes_overlay,
    render_scale_bar_overlay,
    render_viewport_scene_image,
)


# Finish scalars the GL sphere shader reads per instance (``iFinish``), in column order; the shader
# mode id (``iShaderMode``) follows them.
SPHERE_FINISH_KEYS: tuple[str, str, str, str] = ("coat_weight", "coat_roughness", "subsurface_weight", "ao_factor")
SPHERE_FINISH_COLS = len(SPHERE_FINISH_KEYS) + 1


def _sphere_finish_row(kw: dict[str, Any]) -> tuple[float, ...]:
    """``iFinish`` + ``iShaderMode`` instance values from ``resolve_atom_material_kwargs`` output."""
    return (*(float(kw[k]) for k in SPHERE_FINISH_KEYS), float(shader_mode_id(kw.get("shader_mode"))))


def pack_hex_colors_u8(colors: list[str]) -> np.ndarray:
    """Pack a list of ``#RRGGBB`` strings into a contiguous ``(N, 3) uint8`` RGB array."""
    n = len(colors)
    if n == 0:
        return np.empty((0, 3), dtype=np.uint8)
    u_cols = list(dict.fromkeys(colors))
    if len(u_cols) == 1:
        rgb01 = _hex_to_rgb01(u_cols[0])
        rgb_u8 = tuple(max(0, min(255, int(round(c * 255.0)))) for c in rgb01)
        return np.broadcast_to(np.asarray(rgb_u8, dtype=np.uint8), (n, 3)).copy()
    col_to_id = {c: idx for idx, c in enumerate(u_cols)}
    lut = np.asarray(
        [[max(0, min(255, int(round(ch * 255.0)))) for ch in _hex_to_rgb01(c)] for c in u_cols],
        dtype=np.uint8,
    )
    idx_arr = np.fromiter((col_to_id[c] for c in colors), dtype=np.intp, count=n)
    return lut[idx_arr]


def _pack_hex_colors_f32(colors: list[str]) -> np.ndarray:
    n = len(colors)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    u_cols = list(dict.fromkeys(colors))
    if len(u_cols) == 1:
        return np.broadcast_to(np.asarray(_hex_to_rgb01(u_cols[0]), dtype=np.float32), (n, 3)).copy()
    col_to_id = {c: idx for idx, c in enumerate(u_cols)}
    lut = np.asarray([_hex_to_rgb01(c) for c in u_cols], dtype=np.float32)
    idx_arr = np.fromiter((col_to_id[c] for c in colors), dtype=np.intp, count=n)
    return lut[idx_arr]


def _find_bonds_numpy(
    elem_ids: np.ndarray,
    pos_f64: np.ndarray,
    cut_sq_mat: np.ndarray,
    max_cut: float,
    ghost_start_index: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy sparse ``searchsorted`` cell-list bond finder (zero SciPy dependency)."""
    n = len(pos_f64)
    if n < 2 or max_cut <= 0.0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    cell_size = max(float(max_cut), 0.5)
    g = np.floor(pos_f64 / cell_size).astype(np.int64)
    g = g - np.min(g, axis=0) + 1  # Strictly >= 1 along every axis so -1 neighbor offsets stay >= 0
    span_y = int(np.max(g[:, 1])) + 3
    span_z = int(np.max(g[:, 2])) + 3
    stride_x = span_y * span_z
    keys = g[:, 0] * stride_x + g[:, 1] * span_z + g[:, 2]

    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    u_keys, starts, counts = np.unique(sorted_keys, return_index=True, return_counts=True)
    ends = starts + counts

    bi_parts: list[np.ndarray] = []
    bj_parts: list[np.ndarray] = []
    has_ghost = ghost_start_index is not None and 0 < ghost_start_index < n

    # 1. Same-cell pairs (cells with >= 2 atoms)
    multi = np.flatnonzero(counts >= 2)
    triu_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for cid in multi:
        c = int(counts[cid])
        idx_c = order[int(starts[cid]) : int(ends[cid])]
        if c not in triu_cache:
            triu_cache[c] = np.triu_indices(c, k=1)
        iu, ju = triu_cache[c]
        ia = idx_c[iu]
        ib = idx_c[ju]
        if has_ghost:
            keep_g = (ia < ghost_start_index) == (ib < ghost_start_index)
            if not np.any(keep_g):
                continue
            ia = ia[keep_g]
            ib = ib[keep_g]
        csq = cut_sq_mat[elem_ids[ia], elem_ids[ib]]
        valid_e = csq > 0.0
        if not np.any(valid_e):
            continue
        ia = ia[valid_e]
        ib = ib[valid_e]
        csq = csq[valid_e]
        d2 = np.sum((pos_f64[ib] - pos_f64[ia]) ** 2, axis=1)
        hit = d2 <= csq + 1e-12
        if np.any(hit):
            p_a = ia[hit]
            p_b = ib[hit]
            bi_parts.append(np.minimum(p_a, p_b))
            bj_parts.append(np.maximum(p_a, p_b))

    # 2. 13 strictly positive forward neighbor cell deltas (each unordered adjacent cell pair checked once)
    forward_deltas = (
        [dx * stride_x + dy * span_z + dz for dx in (1,) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
        + [dy * span_z + dz for dy in (1,) for dz in (-1, 0, 1)]
        + [1]
    )
    n_cells = len(u_keys)
    max_cid = n_cells - 1
    for dk in forward_deltas:
        targets = u_keys + dk
        pos_b = np.searchsorted(u_keys, targets)
        pos_c = np.minimum(pos_b, max_cid)
        matches = (pos_b < n_cells) & (u_keys[pos_c] == targets)
        if not np.any(matches):
            continue
        ca_arr = np.flatnonzero(matches)
        cb_arr = pos_b[ca_arr]
        for ca, cb in zip(ca_arr.tolist(), cb_arr.tolist()):
            ia_grp = order[int(starts[ca]) : int(ends[ca])]
            ib_grp = order[int(starts[cb]) : int(ends[cb])]
            csq_mat_blk = cut_sq_mat[elem_ids[ia_grp][:, None], elem_ids[ib_grp][None, :]]
            if not np.any(csq_mat_blk > 0.0):
                continue
            diff = pos_f64[ia_grp][:, None, :] - pos_f64[ib_grp][None, :, :]
            d2_blk = np.sum(diff * diff, axis=2)
            mask = (csq_mat_blk > 0.0) & (d2_blk <= csq_mat_blk + 1e-12)
            if has_ghost:
                mask &= (ia_grp[:, None] < ghost_start_index) == (ib_grp[None, :] < ghost_start_index)
            if not np.any(mask):
                continue
            rr, cc = np.nonzero(mask)
            p_a = ia_grp[rr]
            p_b = ib_grp[cc]
            bi_parts.append(np.minimum(p_a, p_b))
            bj_parts.append(np.maximum(p_a, p_b))

    if not bi_parts:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    bi = np.concatenate(bi_parts).astype(np.int32)
    bj = np.concatenate(bj_parts).astype(np.int32)
    lex = np.lexsort((bj, bi))
    return bi[lex], bj[lex]


def _find_bonds(
    symbols: list[str],
    positions: Any,
    bond_cfg: dict[str, Any],
    ghost_start_index: int | None = None,
    bond_rules: BondRules | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized spatial bond finder using optional SciPy ``cKDTree`` or pure-NumPy cell list.

    Unified ``bond_rules`` replace the style ``cutoffs`` / ``covalent_tolerance`` table with the shared
    per-pair ``(min, max)`` window; ``bond_cfg`` still decides whether bonds are shown at all.
    """
    mode = str(bond_cfg.get("mode", "table"))
    pos_f64 = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = min(len(symbols), len(pos_f64))
    if mode == "none" or not bond_cfg.get("enabled", True) or n < 2:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    pos_f64 = pos_f64[:n]

    unique_elems = sorted(set(symbols[:n]))
    e_to_id = {el: idx for idx, el in enumerate(unique_elems)}
    n_el = len(unique_elems)
    lo_mat: np.ndarray | None = None
    use_bond_rules = bond_rules is not None and bond_rules.is_customized
    if use_bond_rules:
        lo_mat, cut_mat = bond_rules.cutoff_matrices(unique_elems)  # type: ignore[union-attr]
    else:
        table: dict[tuple[str, str], float] = {}
        for key, val in bond_cfg.get("cutoffs", {}).items():
            parts = [p.strip() for p in str(key).replace("_", "-").split("-") if p.strip()]
            if len(parts) == 2:
                c = float(val)
                table[(parts[0], parts[1])] = c
                table[(parts[1], parts[0])] = c

        tol = float(bond_cfg.get("covalent_tolerance", 1.2))
        cut_mat = np.zeros((n_el, n_el), dtype=np.float64)
        for ii, ei in enumerate(unique_elems):
            for jj in range(ii, n_el):
                ej = unique_elems[jj]
                if mode == "table":
                    c = table.get((ei, ej), 0.0)
                elif mode == "auto":
                    ri = COVALENT_RADII.get(ei, 0.75)
                    rj = COVALENT_RADII.get(ej, 0.75)
                    c = table.get((ei, ej), (ri + rj) * tol)
                else:
                    c = table.get((ei, ej), 0.0)
                if c > 0.0:
                    cut_mat[ii, jj] = c
                    cut_mat[jj, ii] = c

    max_cut = float(np.max(cut_mat))
    if max_cut <= 0.0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

    elem_ids = np.asarray([e_to_id[s] for s in symbols[:n]], dtype=np.int32)
    cut_sq_mat = cut_mat * cut_mat

    def _drop_short(bi: np.ndarray, bj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if lo_mat is None or len(bi) == 0 or not np.any(lo_mat > 0.0):
            return bi, bj
        lo_sq = (lo_mat * lo_mat)[elem_ids[bi], elem_ids[bj]]
        dv = pos_f64[bj] - pos_f64[bi]
        keep = np.einsum("ij,ij->i", dv, dv) >= lo_sq
        return bi[keep], bj[keep]

    if n >= 400:
        try:
            from scipy.spatial import cKDTree

            pairs = cKDTree(pos_f64).query_pairs(r=max_cut + 1e-6, output_type="ndarray")
            if len(pairs) == 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
            pa = pairs[:, 0].astype(np.int32)
            pb = pairs[:, 1].astype(np.int32)
            ia = np.minimum(pa, pb)
            ib = np.maximum(pa, pb)
            if ghost_start_index is not None and 0 < ghost_start_index < n:
                keep_g = (ia < ghost_start_index) == (ib < ghost_start_index)
                if not np.any(keep_g):
                    return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
                ia = ia[keep_g]
                ib = ib[keep_g]
            csq = cut_sq_mat[elem_ids[ia], elem_ids[ib]]
            if n_el > 1 or float(cut_sq_mat[0, 0]) <= 0.0:
                valid_e = csq > 0.0
                if not np.any(valid_e):
                    return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
                ia = ia[valid_e]
                ib = ib[valid_e]
                csq = csq[valid_e]
            dv_b = pos_f64[ib] - pos_f64[ia]
            d2 = np.einsum("ij,ij->i", dv_b, dv_b)
            hit = d2 <= csq + 1e-12
            if not np.any(hit):
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
            ia = ia[hit]
            ib = ib[hit]
            lex = np.lexsort((ib, ia))
            return _drop_short(ia[lex], ib[lex])
        except ImportError as exc:
            _LOG.debug("SciPy cKDTree unavailable, using NumPy bond finder: %s", exc)

    return _drop_short(*_find_bonds_numpy(elem_ids, pos_f64, cut_sq_mat, max_cut, ghost_start_index=ghost_start_index))


def build_lattice_plane_meshes(
    planes: Any,
    cell: Any,
    *,
    origin: Any = (0.0, 0.0, 0.0),
    boundary: tuple[float, float, float, float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """World-space polygons for ``style.lattice_planes`` specs (JSON-safe, renderer-neutral).

    ``cell`` is the lattice the Miller indices refer to (the unit cell, not a displayed
    supercell); ``boundary`` is the displayed fractional box in that cell's coordinates
    (default ``(0, 1, 0, 1, 0, 1)``); ``origin`` is the Cartesian cell origin. Each item is the
    normalized spec plus ``d_spacing`` (Angstrom) and ``vertices`` (``K`` ordered ``[x, y, z]``,
    empty when the plane misses the box). Raises ``ValueError`` on invalid specs or a singular cell.
    """
    from atmos_studio.core.crystallography import d_spacing, lattice_plane_polygon, normalize_lattice_planes

    specs = normalize_lattice_planes(planes)
    out: list[dict[str, Any]] = []
    for spec in specs:
        verts = lattice_plane_polygon(cell, spec["hkl"], spec["offset"], boundary=boundary, origin=origin)
        item = dict(spec)
        item["d_spacing"] = float(d_spacing(cell, spec["hkl"]))
        item["vertices"] = [[float(v[0]), float(v[1]), float(v[2])] for v in verts]
        out.append(item)
    return out


def coerce_lattice_plane_meshes(raw: Any) -> list[dict[str, Any]]:
    """Sanitize precomputed ``structure["lattice_planes"]`` meshes (drop malformed vertex lists)."""
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        verts = np.asarray(item.get("vertices", []), dtype=np.float64)
        if verts.size == 0:
            verts = np.zeros((0, 3), dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 3 or not np.all(np.isfinite(verts)):
            continue
        plane = dict(item)
        plane["vertices"] = verts.tolist()
        plane["color"] = str(item.get("color") or "#2B8C9E")
        plane["alpha"] = max(0.0, min(1.0, float(item.get("alpha", 0.45))))
        plane["visible"] = bool(item.get("visible", True))
        out.append(plane)
    return out


def _resolve_lattice_plane_meshes(
    structure: dict[str, Any],
    style: dict[str, Any],
    *,
    has_cell: bool,
    cell_vecs: np.ndarray,
    origin: np.ndarray,
) -> list[dict[str, Any]]:
    """Precomputed GUI meshes win (they carry the unit-cell + boundary basis); else clip the
    style specs against the displayed cell box."""
    if isinstance(structure.get("lattice_planes"), list):
        return coerce_lattice_plane_meshes(structure["lattice_planes"])
    specs = style.get("lattice_planes")
    if not specs or not has_cell:
        return []
    try:
        return build_lattice_plane_meshes(specs, cell_vecs, origin=origin)
    except ValueError:
        # Singular / placeholder cell (e.g. molecule with has_cell set): nothing to clip against
        return []


@dataclass
class ViewportScene:
    """In-memory 3D representation and camera state shared with Blender Cycles."""

    symbols: list[str]
    positions: np.ndarray  # (N, 3)
    radii: np.ndarray  # (N,)
    colors: list[str]
    outline_colors: list[str]
    highlight_colors: list[str]
    bond_i: np.ndarray
    bond_j: np.ndarray
    bond_color_mode: str
    single_bond_color: str
    bond_radius: float
    cell_edges: np.ndarray  # (E, 2, 3)
    cell_color: str
    has_cell: bool
    origin: np.ndarray  # (3,)
    cell_vecs: np.ndarray  # (3, 3)
    cell_radius: float = 0.06
    pbc: tuple[bool, bool, bool] = (True, True, True)
    quat: Quat = (1.0, 0.0, 0.0, 0.0)
    target: np.ndarray = None  # type: ignore[assignment]
    ortho_scale: float = 20.0
    margin: float = 1.08
    _base_sprites: dict[tuple[str, int], Any] = field(default_factory=dict)
    _resized_sprites: dict[tuple[str, int, int, bool], Any] = field(default_factory=dict)
    _outline_symbols: set[str] = field(default_factory=set)
    _dark_outline_symbols: set[str] = field(default_factory=set)
    show_atoms: bool = True
    show_labels: bool = False
    show_axes: bool = True
    axes_labels: bool = True
    axes_pos: tuple[float, float] = (0.12, 0.86)
    legend_pos: tuple[float, float] = (0.03, 0.03)
    # Normalized top-left corner of the color_by colorbar card; ``None`` = default right-middle anchor
    colorbar_pos: tuple[float, float] | None = None
    dark_backdrop: bool = True
    atom_alphas: np.ndarray = None  # type: ignore[assignment]
    selected_atoms: set[int] = field(default_factory=set)
    show_selection_highlight: bool = True
    show_scale_bar: bool = False
    show_measure_overlay: bool = True
    selection_order: list[int] = field(default_factory=list)
    annotations: list[dict[str, Any]] = field(default_factory=list)
    dashed_pairs: list[tuple[int, int]] = field(default_factory=list)
    dashed_color: str = "#38BDF8"
    # ``(cmap, lo, hi)`` or ``(cmap, lo, hi, title)`` for the colorbar overlay
    colormap_info: tuple[Any, ...] | None = None
    source_positions: np.ndarray | None = None  # exact frame while playback draws in-between positions
    polyhedra: list[dict[str, Any]] = field(default_factory=list)
    isosurfaces: list[dict[str, Any]] = field(default_factory=list)
    # World-space (hkl) plane polygons: normalized spec + ``d_spacing`` + ``vertices`` (K x [x, y, z])
    lattice_planes: list[dict[str, Any]] = field(default_factory=list)
    show_cell_vectors: bool = False
    show_output_mask: bool = False
    show_legend: bool = False
    depth_fog: bool = False
    vector_enabled: bool = False
    vector_mode: str = "none"
    vector_source: str = ""
    vector_scale: float = 1.0
    vector_min_norm: float = 1e-3
    vector_max_len: float = 3.5
    vector_normalization: str = "median"
    vector_anchor: str = "tail"
    vector_color: str = DEFAULT_VECTOR_COLOR
    vector_colormap: str = "none"
    vector_vmin: float | None = None
    vector_vmax: float | None = None
    vector_shaft_radius: float | None = None
    vector_head_radius: float | None = None
    vector_head_fraction: float = 0.28
    vectors: np.ndarray | None = None
    light_sources: list[dict[str, Any]] = field(default_factory=list)
    dof_enabled: bool = False
    dof_focus_offset: float = 0.0
    dof_aperture: float = 0.072
    dof_focus_point: tuple[float, float, float] | None = None
    site_labels: list[str] = field(default_factory=list)
    legend_labels: list[str] = field(default_factory=list)
    bicolor_split: str = "center"
    pair_radii: dict[tuple[str, str], float] = field(default_factory=dict)
    pair_orders: dict[tuple[str, str], int] = field(default_factory=dict)
    dimer_bonds: tuple[tuple[int, int, int, float, str], ...] = ()
    single_color_pairs: set[tuple[str, str]] = field(default_factory=set)
    single_pair_colors: dict[tuple[str, str], str] = field(default_factory=dict)
    atom_metallics: np.ndarray = None  # type: ignore[assignment]
    atom_roughnesses: np.ndarray = None  # type: ignore[assignment]
    # (n, 5) float32: coat_weight, coat_roughness, subsurface_weight, ao_factor, shader mode id
    # (GL instance cols 12-16; ids from ``finishes.SHADER_MODES``).
    atom_finish_params: np.ndarray = None  # type: ignore[assignment]
    camera_type: str = "ORTHO"
    camera_location: np.ndarray | None = None
    camera_lens: float = 50.0
    camera_sensor_fit: str = "AUTO"
    camera_sensor_width: float = 36.0
    camera_sensor_height: float = 24.0
    camera_clip_start: float = 0.5
    dof_fstop: float | None = None
    key_light_azimuth: float | None = None
    key_light_elevation: float | None = None
    _sprite_keys: list[str] = field(default_factory=list)
    _sprite_specs: dict[str, tuple[str, float, float, float, float, float, float, bool]] = field(default_factory=dict, repr=False)
    _unified_bond_cache_key: Any = field(default=None, repr=False)
    _unified_bond_cache_data: Any = field(default=None, repr=False)
    _unified_bond_core_cache: Any = field(default=None, repr=False)
    _unified_bond_dimer_hex_cache: tuple[Any, list[str], list[str]] | None = field(default=None, repr=False)
    atom_rgb_f32: np.ndarray | None = field(default=None, repr=False)
    _atom_rgb_u8_cache: tuple[int, np.ndarray] | None = field(default=None, repr=False)
    _colors_ver: int = field(default=0, repr=False)
    _radii_ver: int = field(default=0, repr=False)
    _pos_ver: int = field(default=0, repr=False)
    _bonds_ver: int = field(default=0, repr=False)
    _symbols_ver: int = field(default=0, repr=False)
    _isos_ver: int = field(default=0, repr=False)
    _elem_lut_cache: Any = field(default=None, repr=False)
    _bond_cfg: dict[str, Any] | None = field(default=None, repr=False)
    _bond_rules: BondRules | None = field(default=None, repr=False)
    _ghost_start_index: int | None = field(default=None, repr=False)
    _show_cell_box: bool = field(default=False, repr=False)
    _vdw_mask: np.ndarray | None = field(default=None, repr=False)
    warnings: list[str] = field(default_factory=list, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.target is None:
            self.target = np.zeros(3, dtype=np.float64)
        if self.atom_alphas is None or len(self.atom_alphas) != len(self.positions):
            self.atom_alphas = np.ones(len(self.positions), dtype=np.float64)
        if self.atom_rgb_f32 is None or len(self.atom_rgb_f32) != len(self.colors):
            self.atom_rgb_f32 = _pack_hex_colors_f32(self.colors)
        else:
            self.atom_rgb_f32 = np.ascontiguousarray(self.atom_rgb_f32, dtype=np.float32)
        object.__setattr__(self, "_initialized", True)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if not self.__dict__.get("_initialized", False):
            return
        if name == "radii":
            object.__setattr__(self, "_radii_ver", int(self.__dict__.get("_radii_ver", 0)) + 1)
            object.__setattr__(self, "_unified_bond_cache_key", None)
        elif name == "colors":
            cols = list(value) if value is not None else []
            if cols is not value:
                object.__setattr__(self, "colors", cols)
            object.__setattr__(self, "atom_rgb_f32", _pack_hex_colors_f32(cols))
            object.__setattr__(self, "_colors_ver", int(self.__dict__.get("_colors_ver", 0)) + 1)
            object.__setattr__(self, "_unified_bond_cache_key", None)
        elif name == "positions":
            object.__setattr__(self, "_pos_ver", int(self.__dict__.get("_pos_ver", 0)) + 1)
            object.__setattr__(self, "_unified_bond_cache_key", None)
        elif name in ("bond_i", "bond_j"):
            object.__setattr__(self, "_bonds_ver", int(self.__dict__.get("_bonds_ver", 0)) + 1)
            object.__setattr__(self, "_unified_bond_cache_key", None)
        elif name == "isosurfaces":
            object.__setattr__(self, "_isos_ver", int(self.__dict__.get("_isos_ver", 0)) + 1)
        elif name == "symbols":
            object.__setattr__(self, "_symbols_ver", int(self.__dict__.get("_symbols_ver", 0)) + 1)
            object.__setattr__(self, "_elem_lut_cache", None)
            object.__setattr__(self, "_unified_bond_cache_key", None)
            object.__setattr__(self, "_unified_bond_core_cache", None)
        elif name == "_unified_bond_cache_key" and value is None:
            object.__setattr__(self, "_unified_bond_core_cache", None)

    def bump_radii_ver(self) -> None:
        self._radii_ver += 1
        self._unified_bond_cache_key = None
        self._unified_bond_core_cache = None

    def set_radii(self, radii: Any) -> None:
        self.radii = np.asarray(radii, dtype=np.float64)

    def set_colors(self, colors: list[str]) -> None:
        self.colors = list(colors)

    def pack_atom_rgb_u8(self) -> np.ndarray:
        """Return contiguous ``(N, 3) uint8`` RGB colors cached by color version."""
        ver = int(getattr(self, "_colors_ver", 0))
        cached = getattr(self, "_atom_rgb_u8_cache", None)
        n = len(self.positions)
        if cached is not None and cached[0] == ver and cached[1].shape == (n, 3):
            return cached[1]
        rgb_f32 = getattr(self, "atom_rgb_f32", None)
        if isinstance(rgb_f32, np.ndarray) and rgb_f32.shape == (n, 3):
            arr = np.ascontiguousarray(np.clip(np.rint(rgb_f32 * 255.0), 0.0, 255.0), dtype=np.uint8)
        else:
            arr = pack_hex_colors_u8(self.colors)
        object.__setattr__(self, "_atom_rgb_u8_cache", (ver, arr))
        return arr

    @property
    def atom_rgb_u8(self) -> np.ndarray:
        return self.pack_atom_rgb_u8()

    def vector_cfg(self) -> dict[str, Any]:
        """Build the unified ``vectors`` configuration dict for ``compute_vector_arrows_spec``."""
        cfg: dict[str, Any] = {
            "enabled": bool(self.vector_enabled),
            "mode": str(self.vector_mode or "none").strip().lower(),
            "scale": float(self.vector_scale),
            "min_norm": float(self.vector_min_norm),
            "max_len": float(self.vector_max_len),
            "normalization": str(self.vector_normalization or "median").strip().lower(),
            "anchor": str(self.vector_anchor or "tail").strip().lower(),
            "color": str(self.vector_color or DEFAULT_VECTOR_COLOR),
            "colormap": str(self.vector_colormap or "none").strip().lower(),
            "vmin": self.vector_vmin,
            "vmax": self.vector_vmax,
            "head_fraction": float(self.vector_head_fraction),
        }
        if str(self.vector_source or "").strip():
            cfg["source"] = str(self.vector_source).strip()
        if self.vector_shaft_radius is not None:
            cfg["shaft_radius"] = float(self.vector_shaft_radius)
        if self.vector_head_radius is not None:
            cfg["head_radius"] = float(self.vector_head_radius)
        return cfg

    def update_frame_positions(
        self,
        new_pos: Any,
        new_cell: Any = None,
        rebond: bool = False,
        *,
        bond_cfg: dict[str, Any] | None = None,
        new_vectors: Any = None,
        new_polyhedra: list[dict[str, Any]] | None = None,
    ) -> None:
        """Update positions (and optionally cell/bonds) in place without rebuilding atom LUTs."""
        n_atoms = len(self.positions)
        pos_arr = np.asarray(new_pos, dtype=np.float64)
        if pos_arr.ndim == 1 and pos_arr.size == n_atoms * 3:
            pos_arr = pos_arr.reshape(n_atoms, 3)
        elif pos_arr.ndim != 2 or pos_arr.shape != (n_atoms, 3):
            raise ValueError(
                f"update_frame_positions atom count/shape mismatch: expected ({n_atoms}, 3), got {pos_arr.shape}"
            )
        cell_arr: np.ndarray | None = None
        new_cell_edges: np.ndarray | None = None
        if new_cell is not None:
            cell_arr = np.asarray(new_cell, dtype=np.float64)
            if cell_arr.ndim == 1 and cell_arr.size == 9:
                cell_arr = cell_arr.reshape(3, 3)
            elif cell_arr.ndim != 2 or cell_arr.shape != (3, 3):
                raise ValueError(
                    f"update_frame_positions cell shape mismatch: expected (3, 3), got {cell_arr.shape}"
                )
            if self.has_cell and (self._show_cell_box or len(self.cell_edges) > 0):
                a, b, c = cell_arr[0], cell_arr[1], cell_arr[2]
                o = self.origin
                corners = np.array(
                    [o, o + a, o + a + b, o + b, o + c, o + a + c, o + a + b + c, o + b + c],
                    dtype=np.float64,
                )
                edge_idx = (
                    (0, 1), (1, 2), (2, 3), (3, 0),
                    (4, 5), (5, 6), (6, 7), (7, 4),
                    (0, 4), (1, 5), (2, 6), (3, 7),
                )
                new_cell_edges = np.array([[corners[i], corners[j]] for i, j in edge_idx], dtype=np.float64)

        coerced_vectors: np.ndarray | None = None
        if new_vectors is not None:
            coerced_vectors = coerce_vector_array_f64(new_vectors, n_atoms, key_name="vectors")

        new_bonds: tuple[np.ndarray, np.ndarray] | None = None
        if rebond:
            eff_cfg = (
                bond_cfg
                if bond_cfg is not None
                else (self._bond_cfg if self._bond_cfg is not None else {"enabled": True, "mode": "auto"})
            )
            bi, bj = _find_bonds(
                self.symbols,
                pos_arr,
                eff_cfg,
                ghost_start_index=self._ghost_start_index,
                bond_rules=self._bond_rules,
            )
            if self._vdw_mask is not None and len(bi) > 0 and len(self._vdw_mask) == n_atoms:
                keep_mask = ~(self._vdw_mask[bi] & self._vdw_mask[bj])
                bi = bi[keep_mask]
                bj = bj[keep_mask]
            new_bonds = (bi, bj)

        coerced_polyhedra = list(new_polyhedra) if new_polyhedra is not None else None

        # Commit validated frame updates atomically
        self.positions = pos_arr
        if cell_arr is not None:
            self.cell_vecs = cell_arr
            if new_cell_edges is not None:
                self.cell_edges = new_cell_edges
        if new_bonds is not None:
            self.bond_i, self.bond_j = new_bonds
        if coerced_vectors is not None:
            self.vectors = coerced_vectors
        if coerced_polyhedra is not None:
            self.polyhedra = coerced_polyhedra
        self._unified_bond_cache_key = None

    @classmethod
    def from_neutral_dict(
        cls,
        structure: dict[str, Any],
        style: dict[str, Any],
        radius_scale: float = 1.0,
        bonds_mode: str | None = None,
        bond_color: str | None = None,
        show_cell: bool = True,
        show_atoms: bool = True,
        show_labels: bool = False,
        show_axes: bool = True,
        axes_labels: bool = True,
        axes_pos: tuple[float, float] = (0.12, 0.86),
        legend_pos: tuple[float, float] = (0.03, 0.03),
        colorbar_pos: tuple[float, float] | None = None,
        dark_backdrop: bool = True,
        atom_alphas: Any = None,
        selected_atoms: set[int] | None = None,
        show_selection_highlight: bool = True,
        show_scale_bar: bool = False,
        show_measure_overlay: bool = True,
        selection_order: list[int] | None = None,
        colormap_info: tuple[Any, ...] | None = None,
        show_cell_vectors: bool = False,
        show_output_mask: bool = False,
        show_legend: bool | None = None,
        depth_fog: bool | None = None,
        precomputed_bonds: tuple[np.ndarray, np.ndarray] | None = None,
        bond_rules: BondRules | None = None,
    ) -> ViewportScene:
        symbols = list(structure["symbols"])
        positions = np.asarray(structure["positions"], dtype=np.float64).reshape(-1, 3)
        n_atoms = len(symbols)
        if bond_rules is None and isinstance(structure.get("bond_rules"), dict):
            bond_rules = BondRules.from_dict(structure["bond_rules"])
        style = validate_style_dict(style if style else {"schema_version": SCHEMA_VERSION})
        raw_sl = structure.get("site_labels")
        has_site_labels = isinstance(raw_sl, list) and len(raw_sl) == n_atoms and any(raw_sl)
        site_labels = [str(x) for x in raw_sl] if (isinstance(raw_sl, list) and len(raw_sl) == n_atoms) else [""] * n_atoms
        raw_alphas = atom_alphas if atom_alphas is not None else structure.get("alphas")
        if raw_alphas is not None and len(raw_alphas) == n_atoms:
            alphas_arr = np.clip(np.asarray(raw_alphas, dtype=np.float64), 0.0, 1.0)
        else:
            alphas_arr = np.ones(n_atoms, dtype=np.float64)
        has_cell = bool(structure.get("has_cell", True))
        origin = np.asarray(structure.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
        cell_vecs = np.asarray(structure.get("cell", [[0, 0, 0], [0, 0, 0], [0, 0, 0]]), dtype=np.float64)

        elem_cfg = style.get("elements", {})
        eff_scale = float(elem_cfg.get("radius_scale", 1.0)) * float(radius_scale)
        site_colors_cfg = elem_cfg.get("site_colors", {})
        if not isinstance(site_colors_cfg, dict):
            site_colors_cfg = {}
        has_rim = isinstance(style.get("lighting", {}).get("rim"), dict)

        raw_colors = structure.get("colors")
        use_custom_cols = isinstance(raw_colors, list) and len(raw_colors) == n_atoms
        color_by_cols = structure_color_by_colors(structure)
        if colormap_info is None and color_by_cols is not None:
            colormap_info = colormap_info_from_meta(structure.get("color_by"))
        raw_atom_cols = structure.get("atom_colors")
        raw_atom_mats = structure.get("atom_materials")
        raw_atom_styles = structure.get("atom_styles")
        has_raw_atom_cols = (
            (isinstance(raw_atom_cols, list) and len(raw_atom_cols) == n_atoms)
            or (isinstance(raw_atom_cols, dict) and len(raw_atom_cols) > 0)
        )
        has_raw_atom_mats = (
            (isinstance(raw_atom_mats, list) and len(raw_atom_mats) == n_atoms)
            or (isinstance(raw_atom_mats, dict) and len(raw_atom_mats) > 0)
        )
        has_raw_atom_styles = (
            (isinstance(raw_atom_styles, list) and len(raw_atom_styles) == n_atoms)
            or (isinstance(raw_atom_styles, dict) and len(raw_atom_styles) > 0)
        )

        base_sprites: dict[tuple[str, int], Any] = {}
        sprite_specs: dict[str, tuple[str, float, float, float, float, float, float, bool]] = {}
        outline_syms: set[str] = set()
        dark_outline_syms: set[str] = set()
        built_keys: set[str] = set()

        def _register_sprite_key(s_key: str, sym_val: str, c_val: str, kw_val: dict[str, float]) -> None:
            if s_key in built_keys:
                return
            built_keys.add(s_key)
            if _needs_light_outline(sym_val, c_val):
                outline_syms.add(s_key)
            elif _needs_dark_rim_outline(c_val):
                dark_outline_syms.add(s_key)
            if _HAS_PIL:
                sprite_specs[s_key] = (
                    c_val,
                    float(kw_val["roughness"]),
                    float(kw_val["specular"]),
                    float(kw_val["metallic"]),
                    float(kw_val["subsurface_weight"]),
                    float(kw_val["coat_weight"]),
                    float(kw_val["ao_factor"]),
                    has_rim,
                )

        if (
            not has_raw_atom_cols
            and not has_raw_atom_mats
            and not has_raw_atom_styles
            and not use_custom_cols
            and color_by_cols is None
            and not has_site_labels
        ):
            u_syms = list(dict.fromkeys(symbols))
            n_u = len(u_syms)
            if n_u == 1 and n_atoms > 0:
                sym0 = u_syms[0]
                c0 = resolve_element_color(sym0, style)
                kw0 = resolve_atom_material_kwargs(sym0, style)
                rad0 = resolve_atom_radius_for_style(sym0, style) * eff_scale
                out0 = _shade_hex(c0, 0.62)
                hi0 = _shade_hex(c0, 1.0, mix_white=0.42)
                rgb0 = _hex_to_rgb01(c0)
                _register_sprite_key(sym0, sym0, c0, kw0)
                colors = [c0] * n_atoms
                outline_colors = [out0] * n_atoms
                highlight_colors = [hi0] * n_atoms
                sprite_keys = [sym0] * n_atoms
                atom_style_overrides = [""] * n_atoms
                radii = np.full(n_atoms, rad0, dtype=np.float64)
                atom_metallics = np.full(n_atoms, float(kw0["metallic"]), dtype=np.float64)
                atom_roughnesses = np.full(n_atoms, float(kw0["roughness"]), dtype=np.float64)
                atom_finish_params = np.tile(np.asarray(_sphere_finish_row(kw0), dtype=np.float32), (n_atoms, 1))
                atom_rgb_f32 = np.broadcast_to(np.asarray(rgb0, dtype=np.float32), (n_atoms, 3)).copy()
            elif n_u > 0:
                sym_to_gid: dict[str, int] = {}
                sym_c: dict[str, str] = {}
                sym_out: dict[str, str] = {}
                sym_hi: dict[str, str] = {}
                rad_lut = np.empty(n_u, dtype=np.float64)
                met_lut = np.empty(n_u, dtype=np.float64)
                rgh_lut = np.empty(n_u, dtype=np.float64)
                fin_lut = np.empty((n_u, SPHERE_FINISH_COLS), dtype=np.float32)
                rgb_lut = np.empty((n_u, 3), dtype=np.float32)
                for gid, sym in enumerate(u_syms):
                    sym_to_gid[sym] = gid
                    c = resolve_element_color(sym, style)
                    kw = resolve_atom_material_kwargs(sym, style)
                    rad = resolve_atom_radius_for_style(sym, style) * eff_scale
                    sym_c[sym] = c
                    sym_out[sym] = _shade_hex(c, 0.62)
                    sym_hi[sym] = _shade_hex(c, 1.0, mix_white=0.42)
                    rad_lut[gid] = rad
                    met_lut[gid] = float(kw["metallic"])
                    rgh_lut[gid] = float(kw["roughness"])
                    fin_lut[gid] = _sphere_finish_row(kw)
                    rgb_lut[gid] = _hex_to_rgb01(c)
                    _register_sprite_key(sym, sym, c, kw)
                gids = np.fromiter((sym_to_gid[s] for s in symbols), dtype=np.intp, count=n_atoms)
                radii = rad_lut[gids]
                atom_metallics = met_lut[gids]
                atom_roughnesses = rgh_lut[gids]
                atom_finish_params = fin_lut[gids]
                atom_rgb_f32 = rgb_lut[gids]
                colors = [sym_c[s] for s in symbols]
                outline_colors = [sym_out[s] for s in symbols]
                highlight_colors = [sym_hi[s] for s in symbols]
                sprite_keys = list(symbols)
                atom_style_overrides = [""] * n_atoms
            else:
                colors = []
                outline_colors = []
                highlight_colors = []
                sprite_keys = []
                atom_style_overrides = []
                radii = np.empty(0, dtype=np.float64)
                atom_metallics = np.empty(0, dtype=np.float64)
                atom_roughnesses = np.empty(0, dtype=np.float64)
                atom_finish_params = np.empty((0, SPHERE_FINISH_COLS), dtype=np.float32)
                atom_rgb_f32 = np.empty((0, 3), dtype=np.float32)
        else:
            base_elem_colors: dict[str, str] = {}
            atom_lut: dict[tuple[Any, ...], int] = {}
            lut_c: list[str] = []
            lut_out: list[str] = []
            lut_hi: list[str] = []
            lut_skey: list[str] = []
            lut_stov: list[str] = []
            lut_rad: list[float] = []
            lut_met: list[float] = []
            lut_rgh: list[float] = []
            lut_fin: list[tuple[float, ...]] = []
            lut_rgb: list[tuple[float, float, float]] = []
            gids_list: list[int] = []
            analysis_cols = use_custom_cols and structure_colors_override_site(structure)

            for i, sym in enumerate(symbols):
                sl = site_labels[i]
                col_src = resolve_atom_color_source(
                    i,
                    sl,
                    atom_colors=raw_atom_cols if has_raw_atom_cols else None,
                    colors=raw_colors if use_custom_cols else None,
                    site_colors=site_colors_cfg,
                    analysis_colors=analysis_cols,
                    n_atoms=n_atoms,
                    color_by_colors=color_by_cols,
                )
                mat_ov = resolve_per_atom_override(raw_atom_mats, i, n_atoms) if has_raw_atom_mats else None
                if isinstance(mat_ov, dict):
                    mat_key: Any = tuple(
                        sorted(
                            (str(k), v if isinstance(v, (int, float, str, bool, type(None))) else repr(v))
                            for k, v in mat_ov.items()
                        )
                    )
                else:
                    mat_key = mat_ov
                raw_st_ov = resolve_per_atom_override(raw_atom_styles, i, n_atoms) if has_raw_atom_styles else None
                st_ov = normalize_atom_style_name(raw_st_ov) if raw_st_ov else ""
                lut_key = (sym, sl, col_src, mat_key, st_ov)
                gid = atom_lut.get(lut_key)
                if gid is None:
                    gid = len(lut_c)
                    atom_lut[lut_key] = gid
                    c = col_src if col_src is not None else resolve_element_color(sym, style, sl or None)
                    base_c = base_elem_colors.get(sym)
                    if base_c is None:
                        base_c = resolve_element_color(sym, style)
                        base_elem_colors[sym] = base_c
                    kw = resolve_atom_material_kwargs(sym, style, site_label=sl or None, atom_override=mat_ov or None)
                    is_default_col = (not use_custom_cols) and (not mat_ov) and (c == base_c)
                    mat_tag = (
                        f"@{int(round(kw['roughness'] * 100))}_{int(round(kw['metallic'] * 100))}{kw['shader_mode']}"
                        if mat_ov
                        else ""
                    )
                    s_key = sym if is_default_col else f"{sym}:{c}{mat_tag}"
                    _register_sprite_key(s_key, sym, c, kw)
                    lut_c.append(c)
                    lut_out.append(_shade_hex(c, 0.62))
                    lut_hi.append(_shade_hex(c, 1.0, mix_white=0.42))
                    lut_skey.append(s_key)
                    lut_stov.append(st_ov)
                    lut_rad.append(resolve_atom_radius_for_style(sym, style, st_ov or None, sl or None) * eff_scale)
                    lut_met.append(float(kw["metallic"]))
                    lut_rgh.append(float(kw["roughness"]))
                    lut_fin.append(_sphere_finish_row(kw))
                    lut_rgb.append(_hex_to_rgb01(c))
                gids_list.append(gid)

            if n_atoms > 0:
                gids = np.asarray(gids_list, dtype=np.intp)
                radii = np.asarray(lut_rad, dtype=np.float64)[gids]
                atom_metallics = np.asarray(lut_met, dtype=np.float64)[gids]
                atom_roughnesses = np.asarray(lut_rgh, dtype=np.float64)[gids]
                atom_finish_params = np.asarray(lut_fin, dtype=np.float32)[gids]
                atom_rgb_f32 = np.asarray(lut_rgb, dtype=np.float32)[gids]
                colors = [lut_c[g] for g in gids_list]
                outline_colors = [lut_out[g] for g in gids_list]
                highlight_colors = [lut_hi[g] for g in gids_list]
                sprite_keys = [lut_skey[g] for g in gids_list]
                atom_style_overrides = [lut_stov[g] for g in gids_list]
            else:
                colors = []
                outline_colors = []
                highlight_colors = []
                sprite_keys = []
                atom_style_overrides = []
                radii = np.empty(0, dtype=np.float64)
                atom_metallics = np.empty(0, dtype=np.float64)
                atom_roughnesses = np.empty(0, dtype=np.float64)
                atom_finish_params = np.empty((0, SPHERE_FINISH_COLS), dtype=np.float32)
                atom_rgb_f32 = np.empty((0, 3), dtype=np.float32)

        raw_r_scales = structure.get("radius_scales")
        if isinstance(raw_r_scales, list) and len(raw_r_scales) == n_atoms:
            r_mult = np.clip(np.asarray(raw_r_scales, dtype=np.float64), 0.15, 3.0)
            radii = radii * r_mult

        global_atom_style = "vdw" if str(elem_cfg.get("radius_mode", "") or "").strip().lower() == "vdw" else "ball_stick"
        has_any_style_override = has_raw_atom_styles and any(atom_style_overrides)
        has_non_vdw_override = has_any_style_override and any(ov in ("ball_stick", "licorice") for ov in atom_style_overrides)
        vdw_mask: np.ndarray | None = None
        if has_any_style_override:
            eff_st_bool = np.fromiter(
                ((ov or global_atom_style) == "vdw" for ov in atom_style_overrides),
                dtype=bool,
                count=n_atoms,
            )
            if np.any(eff_st_bool):
                vdw_mask = eff_st_bool
        elif global_atom_style == "vdw" and n_atoms > 0:
            # Pure VdW suppresses implicit bonds unless the user/style explicitly enabled auto/table bonds
            raw_b_mode = str(
                (style.get("bonds") or {}).get("mode", "none")
                if bonds_mode in (None, "", "style")
                else bonds_mode
            ).strip().lower()
            raw_b_enabled = bool((style.get("bonds") or {}).get("enabled", True))
            explicit_vdw_bonds = (
                (bonds_mode is not None and bonds_mode not in ("", "style", "none"))
                or (bonds_mode in (None, "", "style") and raw_b_enabled and raw_b_mode in ("auto", "table"))
            )
            if not explicit_vdw_bonds:
                vdw_mask = np.ones(n_atoms, dtype=bool)

        bond_cfg = dict(style.get("bonds", {}))
        if bonds_mode and bonds_mode != "style":
            bond_cfg["mode"] = bonds_mode
            bond_cfg["enabled"] = bonds_mode != "none"
        if (not bond_cfg.get("enabled", True) or str(bond_cfg.get("mode", "")).strip().lower() == "none") and has_non_vdw_override:
            bond_cfg["enabled"] = True
            bond_cfg["mode"] = "auto"
        raw_pbc = structure.get("pbc", [True, True, True])
        pbc_tuple = (
            bool(raw_pbc[0]) if len(raw_pbc) > 0 else True,
            bool(raw_pbc[1]) if len(raw_pbc) > 1 else True,
            bool(raw_pbc[2]) if len(raw_pbc) > 2 else True,
        )
        ghost_start = structure.get("ghost_start_index")
        ghost_start_idx = int(ghost_start) if ghost_start is not None else None
        dimer_data = build_dimer_render_data(
            symbols,
            positions,
            radii,
            style.get("dimers"),
            cell=cell_vecs if has_cell else None,
            pbc=pbc_tuple,
            ghost_start_index=ghost_start_idx,
        )
        dimer_pair_set: set[tuple[int, int]] = dimer_data["pair_set"] if dimer_data["enabled"] else set()
        dimer_bonds_tuple: tuple[tuple[int, int, int, float, str], ...] = (
            tuple(dimer_data["bond_specs"]) if dimer_data["enabled"] else ()
        )
        if dimer_data["enabled"] and dimer_data["atom_color"] and dimer_data["atom_indices"]:
            d_atom_hex = str(dimer_data["atom_color"])
            d_out_hex = _shade_hex(d_atom_hex, 0.62)
            d_hi_hex = _shade_hex(d_atom_hex, 1.0, mix_white=0.42)
            d_rgb = np.asarray(_hex_to_rgb01(d_atom_hex), dtype=np.float32)
            # Copy per-atom arrays/lists safely so cached/source dicts are never mutated.
            colors = list(colors)
            outline_colors = list(outline_colors)
            highlight_colors = list(highlight_colors)
            sprite_keys = list(sprite_keys)
            atom_rgb_f32 = atom_rgb_f32.copy()
            for d_idx in dimer_data["atom_indices"]:
                if 0 <= d_idx < n_atoms:
                    d_sym = symbols[d_idx]
                    d_mat_ov = resolve_per_atom_override(raw_atom_mats, d_idx, n_atoms) if has_raw_atom_mats else None
                    d_kw = resolve_atom_material_kwargs(
                        d_sym,
                        style,
                        site_label=site_labels[d_idx] or None,
                        atom_override=d_mat_ov or None,
                    )
                    d_mtag = (
                        f"@{int(round(d_kw['roughness'] * 100))}_{int(round(d_kw['metallic'] * 100))}{d_kw['shader_mode']}"
                    )
                    d_skey = f"{d_sym}:dimer:{d_atom_hex}{d_mtag}"
                    _register_sprite_key(d_skey, d_sym, d_atom_hex, d_kw)
                    colors[d_idx] = d_atom_hex
                    outline_colors[d_idx] = d_out_hex
                    highlight_colors[d_idx] = d_hi_hex
                    sprite_keys[d_idx] = d_skey
                    atom_rgb_f32[d_idx] = d_rgb

        if precomputed_bonds is not None and not has_any_style_override:
            bond_i, bond_j = precomputed_bonds
        else:
            bond_i, bond_j = _find_bonds(
                symbols,
                positions,
                bond_cfg,
                ghost_start_index=ghost_start_idx,
                bond_rules=bond_rules,
            )
            if len(bond_i) > 0 and vdw_mask is not None:
                keep_mask = ~(vdw_mask[bond_i] & vdw_mask[bond_j])
                if np.all(keep_mask):
                    pass
                elif np.any(keep_mask):
                    bond_i = bond_i[keep_mask]
                    bond_j = bond_j[keep_mask]
                else:
                    bond_i = np.empty(0, dtype=np.int64)
                    bond_j = np.empty(0, dtype=np.int64)
        if dimer_pair_set and len(bond_i) > 0:
            keep_d = np.fromiter(
                ((min(int(ia), int(ib)), max(int(ia), int(ib))) not in dimer_pair_set for ia, ib in zip(bond_i.tolist(), bond_j.tolist())),
                dtype=bool,
                count=len(bond_i),
            )
            if not np.all(keep_d):
                bond_i = bond_i[keep_d]
                bond_j = bond_j[keep_d]
        raw_dashed = structure.get("dashed_bonds", [])
        dashed_pairs = [
            (int(pair[0]), int(pair[1]))
            for pair in raw_dashed
            if isinstance(pair, (list, tuple))
            and len(pair) == 2
            and 0 <= int(pair[0]) < n_atoms
            and 0 <= int(pair[1]) < n_atoms
        ]

        b_color_mode = (
            bond_color if bond_color and bond_color != "style" else str(bond_cfg.get("color_mode", "single"))
        )
        single_bond_color = str(bond_cfg.get("color", "#9CA3AF"))
        bond_radius = float(bond_cfg.get("radius", 0.12))
        bicolor_split = str(bond_cfg.get("bicolor_split", "center")).strip().lower()
        pair_radii: dict[tuple[str, str], float] = {}
        raw_pr = bond_cfg.get("pair_radii", {})
        if isinstance(raw_pr, dict):
            for k, v in raw_pr.items():
                parts = [p.strip() for p in str(k).replace("_", "-").split("-") if p.strip()]
                if len(parts) == 2:
                    pair_radii[(parts[0], parts[1])] = float(v)
                    pair_radii[(parts[1], parts[0])] = float(v)
        pair_orders: dict[tuple[str, str], int] = {}
        raw_po = bond_cfg.get("pair_orders", {})
        if isinstance(raw_po, dict):
            for k, v in raw_po.items():
                parts = [p.strip() for p in str(k).replace("_", "-").split("-") if p.strip()]
                if len(parts) == 2:
                    try:
                        ov = max(1, min(3, int(v)))
                    except (TypeError, ValueError):
                        continue
                    pair_orders[(parts[0], parts[1])] = ov
                    pair_orders[(parts[1], parts[0])] = ov
        single_color_pairs: set[tuple[str, str]] = set()
        single_pair_colors: dict[tuple[str, str], str] = {}
        raw_scp = bond_cfg.get("single_color_pairs", [])
        if isinstance(raw_scp, dict):
            for k, v in raw_scp.items():
                parts = [p.strip() for p in str(k).replace("_", "-").split("-") if p.strip()]
                if len(parts) == 2:
                    single_color_pairs.add((parts[0], parts[1]))
                    single_color_pairs.add((parts[1], parts[0]))
                    if v:
                        single_pair_colors[(parts[0], parts[1])] = str(v)
                        single_pair_colors[(parts[1], parts[0])] = str(v)
        elif isinstance(raw_scp, (list, tuple, set)):
            for k in raw_scp:
                parts = [p.strip() for p in str(k).replace("_", "-").split("-") if p.strip()]
                if len(parts) == 2:
                    single_color_pairs.add((parts[0], parts[1]))
                    single_color_pairs.add((parts[1], parts[0]))

        cell_cfg = style.get("cell", {})
        cell_enabled = show_cell and bool(cell_cfg.get("enabled", True))
        if has_cell and cell_enabled:
            a, b, c = cell_vecs[0], cell_vecs[1], cell_vecs[2]
            corners = np.array([
                origin,
                origin + a,
                origin + a + b,
                origin + b,
                origin + c,
                origin + a + c,
                origin + a + b + c,
                origin + b + c,
            ], dtype=np.float64)
            edge_idx = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
            cell_edges = np.array([[corners[i], corners[j]] for i, j in edge_idx], dtype=np.float64)
        else:
            cell_edges = np.empty((0, 2, 3), dtype=np.float64)

        norm_lights = resolve_style_light_sources(
            symbols=symbols,
            style=style,
            existing_lights=structure.get("light_sources"),
            site_labels=site_labels,
            atom_colors=colors,
        )

        dof_cfg = structure.get("dof") if isinstance(structure.get("dof"), dict) else {}
        if not dof_cfg and isinstance((style.get("camera", {}) or {}).get("dof"), dict):
            dof_cfg = style["camera"]["dof"]
        dof_enabled = bool(dof_cfg.get("enabled", False))
        dof_focus_offset = float(dof_cfg.get("focus_offset", 0.0))
        raw_fp = dof_cfg.get("focus_point")
        dof_focus_point: tuple[float, float, float] | None = None
        if (
            isinstance(raw_fp, (list, tuple))
            and len(raw_fp) == 3
            and "focus_offset" not in dof_cfg
        ):
            dof_focus_point = (float(raw_fp[0]), float(raw_fp[1]), float(raw_fp[2]))
        dof_aperture = max(0.0, float(dof_cfg.get("aperture", 0.072)))
        raw_fstop = dof_cfg.get("fstop", dof_cfg.get("aperture_fstop"))
        dof_fstop = float(raw_fstop) if raw_fstop is not None else None

        raw_anns = []
        if isinstance(style.get("annotations"), list):
            raw_anns.extend(style["annotations"])
        if isinstance(structure.get("annotations"), list):
            raw_anns.extend(structure["annotations"])
        if dimer_data["enabled"] and dimer_data["annotations"]:
            seen_dist = {
                (min(int(a["indices"][0]), int(a["indices"][1])), max(int(a["indices"][0]), int(a["indices"][1])))
                for a in raw_anns
                if isinstance(a, dict) and a.get("kind") == "distance" and isinstance(a.get("indices"), (list, tuple)) and len(a["indices"]) == 2
            }
            for d_ann in dimer_data["annotations"]:
                dk = (min(int(d_ann["indices"][0]), int(d_ann["indices"][1])), max(int(d_ann["indices"][0]), int(d_ann["indices"][1])))
                if dk not in seen_dist:
                    raw_anns.append(d_ann)
                    seen_dist.add(dk)
        annotations_norm = normalize_annotations_list(raw_anns, n_atoms)

        cam_cfg = style.get("camera", {})
        ov_cfg = style.get("overlays", {}) if isinstance(style.get("overlays"), dict) else {}
        ren_cfg = style.get("render", {}) if isinstance(style.get("render"), dict) else {}
        eff_legend = bool(show_legend) if show_legend is not None else bool(ov_cfg.get("legend", False))
        eff_depth_fog = (
            bool(depth_fog)
            if depth_fog is not None
            else bool(ov_cfg.get("depth_fog", ren_cfg.get("depth_fog", False)))
        )
        vec_cfg = style.get("vectors", {}) if isinstance(style.get("vectors"), dict) else {}
        eff_vec_mode = str(vec_cfg.get("mode", structure.get("vector_mode", structure.get("vectors_mode", "none"))) or "none").strip().lower()
        eff_vec_source = str(vec_cfg.get("source") or "").strip()
        if eff_vec_mode not in ("none", "forces", "momenta", "magmoms", "displacement", "custom"):
            nested_vs = structure.get("vectors")
            if (isinstance(nested_vs, dict) and eff_vec_mode in nested_vs) or eff_vec_mode in structure:
                if not eff_vec_source:
                    eff_vec_source = eff_vec_mode
                eff_vec_mode = "custom"
            else:
                eff_vec_mode = "none"
        eff_vec_enabled = bool(vec_cfg["enabled"]) if "enabled" in vec_cfg else (eff_vec_mode != "none")
        eff_vec_scale = max(1e-12, float(vec_cfg.get("scale", 1.0)))
        eff_vec_min_norm = max(0.0, float(vec_cfg.get("min_norm", 1e-3)))
        eff_vec_max_len = max(1e-12, float(vec_cfg.get("max_len", 3.5)))
        eff_vec_norm = str(vec_cfg.get("normalization", "median") or "median").strip().lower()
        if eff_vec_norm not in VECTOR_NORMALIZATIONS:
            eff_vec_norm = "median"
        eff_vec_anchor = str(vec_cfg.get("anchor", "tail") or "tail").strip().lower()
        if eff_vec_anchor not in VECTOR_ANCHORS:
            eff_vec_anchor = "tail"
        is_magmom_field = eff_vec_mode == "magmoms" or eff_vec_source.lower() in ("magmoms", "initial_magmoms")
        default_vcol = DEFAULT_MAGMOM_COLOR if is_magmom_field else DEFAULT_VECTOR_COLOR
        eff_vec_col = normalize_hex_color(vec_cfg.get("color"), fallback=default_vcol)
        eff_vec_cmap = str(vec_cfg.get("colormap", "none") or "none").strip().lower()
        if eff_vec_cmap not in VECTOR_COLORMAPS:
            eff_vec_cmap = "none"
        eff_vec_vmin = float(vec_cfg["vmin"]) if vec_cfg.get("vmin") is not None else None
        eff_vec_vmax = float(vec_cfg["vmax"]) if vec_cfg.get("vmax") is not None else None
        eff_vec_shaft_r = float(vec_cfg["shaft_radius"]) if vec_cfg.get("shaft_radius") is not None else None
        eff_vec_head_r = float(vec_cfg["head_radius"]) if vec_cfg.get("head_radius") is not None else None
        eff_vec_head_frac = max(1e-9, min(1.0 - 1e-9, float(vec_cfg.get("head_fraction", 0.28))))
        eff_vec_cfg: dict[str, Any] = {
            "enabled": eff_vec_enabled,
            "mode": eff_vec_mode,
            "scale": eff_vec_scale,
            "min_norm": eff_vec_min_norm,
            "max_len": eff_vec_max_len,
            "normalization": eff_vec_norm,
            "anchor": eff_vec_anchor,
            "color": eff_vec_col,
            "colormap": eff_vec_cmap,
            "vmin": eff_vec_vmin,
            "vmax": eff_vec_vmax,
            "head_fraction": eff_vec_head_frac,
        }
        if eff_vec_source:
            eff_vec_cfg["source"] = eff_vec_source
        eff_vectors, _resolved_vec_key = resolve_vector_field_from_structure(structure, eff_vec_cfg, n_atoms)

        decoded_isos: list[dict[str, Any]] = []
        scene_warnings: list[str] = []
        raw_iso_list = structure.get("isosurfaces")
        style_iso_enabled, style_iso_specs, enabled_iso_specs = select_style_iso_specs(style.get("isosurfaces"))
        if isinstance(raw_iso_list, list) and raw_iso_list:
            if style_iso_enabled:
                for raw_im in raw_iso_list:
                    if not isinstance(raw_im, dict):
                        continue
                    try:
                        dec_im = decode_isosurface_mesh_payload(raw_im)
                    except (ValueError, TypeError, KeyError) as exc:
                        msg = f"Failed to decode embedded isosurface mesh: {exc}"
                        _LOG.warning("%s", msg)
                        scene_warnings.append(msg)
                        continue
                    if dec_im["vertices"].shape[0] == 0 or dec_im["faces"].shape[0] == 0:
                        continue
                    if enabled_iso_specs:
                        apply_iso_spec_overrides(dec_im, style_iso_specs, enabled_iso_specs, include_rim=True)
                    decoded_isos.append(dec_im)
        elif style_iso_specs:
            grid_cache: dict[tuple[str, str, bool | None], Any] = {}
            for sp in style_iso_specs:
                if not bool(sp.get("enabled", True)):
                    continue
                sp_file = str(sp.get("file") or "").strip()
                if not sp_file:
                    continue
                sp_fmt = str(sp.get("format") or "auto").strip().lower()
                sp_norm = sp.get("normalize_volume")
                ck = (sp_file, sp_fmt, sp_norm if sp_norm is None else bool(sp_norm))
                grid = grid_cache.get(ck)
                if grid is None and ck not in grid_cache:
                    try:
                        grid = load_volumetric_grid(sp_file, fmt=sp_fmt, normalize_volume=sp_norm)
                    except (OSError, ValueError, TypeError, RuntimeError) as exc:
                        msg = f"Isosurface load failed for '{sp_file}': {exc}"
                        _LOG.warning("%s", msg)
                        scene_warnings.append(msg)
                        grid = None
                    grid_cache[ck] = grid
                if grid is None:
                    continue
                try:
                    extracted = extract_isosurfaces_from_grid(grid, sp)
                except (ValueError, TypeError, RuntimeError) as exc:
                    msg = f"Isosurface extraction failed for '{sp_file}': {exc}"
                    _LOG.warning("%s", msg)
                    scene_warnings.append(msg)
                    continue
                for dec_im in extracted:
                    if dec_im["vertices"].shape[0] == 0 or dec_im["faces"].shape[0] == 0:
                        continue
                    apply_iso_spec_overrides(dec_im, [sp], [sp], include_rim=True)
                    decoded_isos.append(dec_im)

        # Dimer capsule envelopes sit outside volumetric style_iso_enabled so disabling
        # volumetric isosurfaces never hides requested O-O dimer capsules.
        if dimer_data["enabled"] and dimer_data["capsules"]:
            decoded_isos.extend(dimer_data["capsules"])

        poly_cfg = style.get("polyhedra", {}) if isinstance(style.get("polyhedra"), dict) else {}
        norm_polys: list[dict[str, Any]] = []
        for raw_p in structure.get("polyhedra", []):
            if not isinstance(raw_p, dict):
                continue
            p_copy = dict(raw_p)
            for pk in (
                "color",
                "alpha",
                "roughness",
                "coat_weight",
                "coat_roughness",
                "ior",
                "specular",
                "metallic",
                "edge_radius",
                "edge_color",
                "edge_metallic",
                "edge_roughness",
                "show_center_bonds",
                "center_bond_radius",
                "bevel_width",
                "inset_scale",
            ):
                if pk not in p_copy and pk in poly_cfg:
                    p_copy[pk] = poly_cfg[pk]
            norm_polys.append(p_copy)
        lattice_plane_meshes = _resolve_lattice_plane_meshes(
            structure, style, has_cell=has_cell, cell_vecs=cell_vecs, origin=origin
        )
        return cls(
            symbols=symbols,
            positions=positions,
            radii=radii,
            colors=colors,
            outline_colors=outline_colors,
            highlight_colors=highlight_colors,
            bond_i=bond_i,
            bond_j=bond_j,
            bond_color_mode=b_color_mode,
            single_bond_color=single_bond_color,
            bond_radius=bond_radius,
            cell_edges=cell_edges,
            cell_color=str(cell_cfg.get("color", "#111111")),
            cell_radius=float(cell_cfg.get("radius", 0.06)),
            has_cell=has_cell,
            origin=origin,
            cell_vecs=cell_vecs,
            pbc=pbc_tuple,
            margin=float(cam_cfg.get("margin", 1.08)),
            _base_sprites=base_sprites,
            _outline_symbols=outline_syms,
            _dark_outline_symbols=dark_outline_syms,
            show_atoms=show_atoms,
            show_labels=show_labels,
            show_axes=show_axes,
            axes_labels=axes_labels,
            axes_pos=axes_pos,
            legend_pos=legend_pos,
            colorbar_pos=normalize_overlay_pos(colorbar_pos),
            dark_backdrop=dark_backdrop,
            atom_alphas=alphas_arr,
            selected_atoms=set(selected_atoms or ()),
            show_selection_highlight=show_selection_highlight,
            show_scale_bar=show_scale_bar,
            show_measure_overlay=show_measure_overlay,
            selection_order=list(selection_order or ()),
            annotations=annotations_norm,
            dashed_pairs=dashed_pairs,
            dashed_color=str(structure.get("dashed_color", "#38BDF8")),
            colormap_info=colormap_info,
            polyhedra=norm_polys,
            isosurfaces=decoded_isos,
            lattice_planes=lattice_plane_meshes,
            show_cell_vectors=show_cell_vectors,
            show_output_mask=show_output_mask,
            show_legend=eff_legend,
            depth_fog=eff_depth_fog,
            vector_enabled=eff_vec_enabled,
            vector_mode=eff_vec_mode,
            vector_source=eff_vec_source,
            vector_scale=eff_vec_scale,
            vector_min_norm=eff_vec_min_norm,
            vector_max_len=eff_vec_max_len,
            vector_normalization=eff_vec_norm,
            vector_anchor=eff_vec_anchor,
            vector_color=eff_vec_col,
            vector_colormap=eff_vec_cmap,
            vector_vmin=eff_vec_vmin,
            vector_vmax=eff_vec_vmax,
            vector_shaft_radius=eff_vec_shaft_r,
            vector_head_radius=eff_vec_head_r,
            vector_head_fraction=eff_vec_head_frac,
            vectors=eff_vectors,
            light_sources=norm_lights,
            dof_enabled=dof_enabled,
            dof_focus_offset=dof_focus_offset,
            dof_aperture=dof_aperture,
            dof_focus_point=dof_focus_point,
            site_labels=site_labels,
            legend_labels=list(structure.get("legend_labels") or []),
            bicolor_split=bicolor_split,
            pair_radii=pair_radii,
            pair_orders=pair_orders,
            dimer_bonds=dimer_bonds_tuple,
            single_color_pairs=single_color_pairs,
            single_pair_colors=single_pair_colors,
            atom_metallics=atom_metallics,
            atom_roughnesses=atom_roughnesses,
            atom_finish_params=atom_finish_params,
            camera_type=str(cam_cfg.get("type", "ORTHO")).upper(),
            camera_lens=max(1.0, float(cam_cfg.get("lens", 50.0))),
            camera_sensor_fit=str(cam_cfg.get("sensor_fit", "AUTO")).upper(),
            camera_sensor_width=max(1.0, float(cam_cfg.get("sensor_width", 36.0))),
            camera_sensor_height=max(1.0, float(cam_cfg.get("sensor_height", 24.0))),
            camera_clip_start=max(0.05, float(cam_cfg.get("clip_start", 0.5))),
            dof_fstop=dof_fstop,
            key_light_azimuth=(
                float(style.get("lighting", {}).get("sun", {})["key_light_azimuth"])
                if isinstance(style.get("lighting"), dict)
                and isinstance(style.get("lighting", {}).get("sun"), dict)
                and style.get("lighting", {}).get("sun", {}).get("key_light_azimuth") is not None
                else None
            ),
            key_light_elevation=(
                float(style.get("lighting", {}).get("sun", {})["key_light_elevation"])
                if isinstance(style.get("lighting"), dict)
                and isinstance(style.get("lighting", {}).get("sun"), dict)
                and style.get("lighting", {}).get("sun", {}).get("key_light_elevation") is not None
                else None
            ),
            _sprite_keys=sprite_keys,
            _sprite_specs=sprite_specs,
            atom_rgb_f32=atom_rgb_f32,
            _bond_cfg=dict(bond_cfg),
            _bond_rules=bond_rules,
            _ghost_start_index=ghost_start_idx,
            _show_cell_box=bool(has_cell and cell_enabled),
            _vdw_mask=vdw_mask,
            warnings=scene_warnings,
        )

    def _get_sprite(
        self,
        symbol: str,
        diameter_px: int,
        bucket: int = 0,
        interactive: bool = False,
    ) -> Any:
        diameter_px = max(2, min(int(diameter_px), 4096))
        key = (symbol, diameter_px, int(interactive), self.dark_backdrop)
        cached = self._resized_sprites.get(key)
        if cached is not None:
            return cached
        base = self._base_sprites.get((symbol, 0))
        if base is None:
            base = self._base_sprites.get((symbol, bucket))
        if base is None and _HAS_PIL:
            spec = self._sprite_specs.get(symbol)
            if spec is not None:
                c, roughness, specular, metallic, sss, coat, ao_factor, has_rim = spec
                base = build_sphere_sprite(
                    hex_color=c,
                    roughness=roughness,
                    specular=specular,
                    metallic=metallic,
                    subsurface_weight=sss,
                    coat_weight=coat,
                    ao_factor=ao_factor,
                    has_rim=has_rim,
                    depth_shade=1.0,
                    size=88,
                )
                self._base_sprites[(symbol, 0)] = base
        if base is None:
            return None
        if len(self._resized_sprites) > 200:
            self._resized_sprites.clear()
        resample = Image.Resampling.BILINEAR if interactive else Image.Resampling.BICUBIC
        resized = base.resize((diameter_px, diameter_px), resample)
        if symbol in self._outline_symbols:
            resized = _apply_thin_outline(resized)
        elif self.dark_backdrop and symbol in self._dark_outline_symbols:
            resized = _apply_thin_outline(resized, outline_rgb=(156, 163, 175), strength=0.45)
        self._resized_sprites[key] = resized
        return resized

    def _is_vertical_sensor_fit(self, aspect_or_w: float, h: float | None = None) -> bool:
        sfit = str(self.camera_sensor_fit or "AUTO").upper()
        if sfit == "VERTICAL":
            return True
        if sfit == "HORIZONTAL":
            return False
        aspect = (float(aspect_or_w) / max(1.0, float(h))) if h is not None else float(aspect_or_w)
        return aspect < 1.0

    def ortho_px_per_a(self, fw: float, fh: float, res_w: int, res_h: int) -> float:
        if str(self.camera_type or "ORTHO").upper() == "PERSP":
            proj = self.project_point_px(self.target, float(fw), float(fh), int(res_w), int(res_h))
            if proj is not None:
                return float(proj[2])
        is_vert = self._is_vertical_sensor_fit(float(max(1, int(res_w))), float(max(1, int(res_h))))
        span = float(fh) if is_vert else float(fw)
        return span / max(1e-3, self.ortho_scale)

    def _extra_framing_vertices(self) -> np.ndarray | None:
        chunks: list[np.ndarray] = []
        for poly in self.polyhedra:
            if not isinstance(poly, dict):
                continue
            verts = poly.get("vertices")
            if verts is not None and len(verts) > 0:
                v_arr = np.asarray(verts, dtype=np.float64)
                if v_arr.ndim == 2 and v_arr.shape[1] >= 3:
                    chunks.append(v_arr[:, :3])
        for iso_m in self.isosurfaces:
            if not isinstance(iso_m, dict):
                continue
            verts = iso_m.get("vertices")
            if verts is not None and len(verts) > 0:
                v_arr = np.asarray(verts, dtype=np.float64)
                if v_arr.ndim == 2 and v_arr.shape[1] >= 3:
                    chunks.append(v_arr[:, :3])
        if not chunks:
            return None
        return np.vstack(chunks) if len(chunks) > 1 else chunks[0]

    def _framing_points(self, crop_z: tuple[float, float] | None) -> tuple[np.ndarray, np.ndarray]:
        if self.has_cell:
            a, b, c = self.cell_vecs[0], self.cell_vecs[1], self.cell_vecs[2]
            if crop_z is not None and self.show_atoms and len(self.positions) > 0:
                pad_bot, pad_top = crop_z
                zs = self.positions[:, 2]
                zmin = float(np.min(zs) - pad_bot)
                zmax = float(np.max(zs) + pad_top)
                base = [self.origin, self.origin + a, self.origin + a + b, self.origin + b]
                if abs(float(c[2])) > 1e-6:
                    t_min = (zmin - float(self.origin[2])) / float(c[2])
                    t_max = (zmax - float(self.origin[2])) / float(c[2])
                    pts = np.array([p + c * t_min for p in base] + [p + c * t_max for p in base], dtype=np.float64)
                else:
                    pts = np.array(
                        [[p[0], p[1], zmin] for p in base] + [[p[0], p[1], zmax] for p in base],
                        dtype=np.float64,
                    )
                return np.mean(pts, axis=0), pts

            corners = np.array([
                self.origin,
                self.origin + a,
                self.origin + a + b,
                self.origin + b,
                self.origin + c,
                self.origin + a + c,
                self.origin + a + b + c,
                self.origin + b + c,
            ], dtype=np.float64)
            return self.origin + 0.5 * (a + b + c), corners

        min_parts: list[np.ndarray] = []
        max_parts: list[np.ndarray] = []
        if self.show_atoms and len(self.positions) > 0:
            a_mins = np.min(self.positions - self.radii[:, None], axis=0)
            a_maxs = np.max(self.positions + self.radii[:, None], axis=0)
            if crop_z is not None:
                a_mins[2] = float(np.min(self.positions[:, 2]) - crop_z[0])
                a_maxs[2] = float(np.max(self.positions[:, 2]) + crop_z[1])
            min_parts.append(a_mins)
            max_parts.append(a_maxs)
        extra_v = self._extra_framing_vertices()
        if extra_v is not None and len(extra_v) > 0:
            min_parts.append(np.min(extra_v, axis=0))
            max_parts.append(np.max(extra_v, axis=0))

        if not min_parts:
            return np.zeros(3, dtype=np.float64), np.zeros((1, 3), dtype=np.float64)

        mins = np.min(np.vstack(min_parts), axis=0)
        maxs = np.max(np.vstack(max_parts), axis=0)
        target = 0.5 * (mins + maxs)
        pts = np.array(
            [[x, y, z] for x in (mins[0], maxs[0]) for y in (mins[1], maxs[1]) for z in (mins[2], maxs[2])],
            dtype=np.float64,
        )
        return target, pts

    def fit_camera(
        self,
        quat: Quat | None = None,
        aspect: float = 1.0,
        crop_z: tuple[float, float] | None = None,
        target: np.ndarray | None = None,
    ) -> None:
        """Compute exact target and ``ortho_scale`` (and ``camera_location`` for PERSP) matching Blender's framing.

        An explicit ``target`` replaces the centered one; the scale then grows until everything still fits.
        """
        if quat is not None:
            self.quat = quat_normalize(quat)
        centered, pts = self._framing_points(crop_z)
        target = centered if target is None else np.asarray(target, dtype=np.float64)
        self.target = target
        right, up, back = quat_to_axes(self.quat)
        rel = pts - target
        xs_c = float(np.max(np.abs(rel @ right))) if len(pts) else 1.0
        ys_c = float(np.max(np.abs(rel @ up))) if len(pts) else 1.0
        z_front = float(np.max(rel @ back)) if len(pts) else 0.0
        if self.show_atoms and len(self.positions) > 0 and crop_z is None:
            atom_rel = self.positions - target
            xs_c = max(xs_c, float(np.max(np.abs(atom_rel @ right) + self.radii)))
            ys_c = max(ys_c, float(np.max(np.abs(atom_rel @ up) + self.radii)))
            z_front = max(z_front, float(np.max(atom_rel @ back + self.radii)))
        if self.has_cell:
            extra_v = self._extra_framing_vertices()
            if extra_v is not None and len(extra_v) > 0:
                ex_rel = extra_v - target
                xs_c = max(xs_c, float(np.max(np.abs(ex_rel @ right))))
                ys_c = max(ys_c, float(np.max(np.abs(ex_rel @ up))))
                z_front = max(z_front, float(np.max(ex_rel @ back)))
        self._apply_framing_extent(xs_c, ys_c, z_front, aspect)

    def frame_atoms(self, indices: Iterable[int], aspect: float = 1.0) -> bool:
        """Re-center and zoom the camera on a subset of atoms, keeping the current view rotation.

        Returns ``False`` (camera untouched) when no index is valid.
        """
        n = len(self.positions)
        idx = np.asarray(sorted({int(i) for i in indices if 0 <= int(i) < n}), dtype=np.int64)
        if len(idx) == 0:
            return False
        pts = self.positions[idx]
        rad = self.radii[idx]
        self.target = 0.5 * (np.min(pts - rad[:, None], axis=0) + np.max(pts + rad[:, None], axis=0))
        right, up, back = quat_to_axes(self.quat)
        rel = pts - self.target
        xs_c = float(np.max(np.abs(rel @ right) + rad))
        ys_c = float(np.max(np.abs(rel @ up) + rad))
        z_front = float(np.max(rel @ back + rad))
        self._apply_framing_extent(xs_c, ys_c, z_front, aspect)
        return True

    def _apply_framing_extent(self, xs_c: float, ys_c: float, z_front: float, aspect: float) -> None:
        """Set ``ortho_scale`` (and PERSP ``camera_location``) so view half-extents ``xs_c``/``ys_c`` fit the frame."""
        _, _, back = quat_to_axes(self.quat)
        half_w = max(xs_c, 0.5) * self.margin
        half_h = max(ys_c, 0.5) * self.margin
        eff_aspect = max(0.05, float(aspect))
        is_vert = self._is_vertical_sensor_fit(eff_aspect)
        if is_vert:
            self.ortho_scale = max(2.0 * half_h, 2.0 * half_w / eff_aspect)
        else:
            self.ortho_scale = max(2.0 * half_w, 2.0 * half_h * eff_aspect)

        if str(self.camera_type or "ORTHO").upper() == "PERSP":
            lens = max(1.0, float(self.camera_lens))
            sw = max(1.0, float(self.camera_sensor_width))
            sh = max(1.0, float(self.camera_sensor_height))
            sfit = str(self.camera_sensor_fit or "AUTO").upper()
            sensor = sh if sfit == "VERTICAL" else sw
            if is_vert:
                dist_h = half_h * (2.0 * lens / sensor)
                dist_w = half_w * (2.0 * lens / (sensor * eff_aspect))
            else:
                dist_w = half_w * (2.0 * lens / sensor)
                dist_h = half_h * (2.0 * lens * eff_aspect / sensor)
            dist = max(0.5, max(half_w, half_h, dist_w, dist_h) + z_front * 0.5)
            self.camera_location = self.target + back * dist
        else:
            self.camera_location = None
        if self.dof_focus_point is not None:
            self.dof_focus_offset = float(
                np.dot(np.asarray(self.dof_focus_point, dtype=np.float64) - self.target, back)
            )

    def _sync_camera_location_after_view_change(self, prev_dist: float | None) -> None:
        if self.camera_location is not None and prev_dist is not None:
            _, _, back = quat_to_axes(self.quat)
            self.camera_location = self.target + back * max(0.5, prev_dist)

    def orbit(self, d_yaw_rad: float, d_pitch_rad: float) -> None:
        prev_dist = None
        if self.camera_location is not None:
            _, _, old_back = quat_to_axes(self.quat)
            prev_dist = max(0.5, float(np.dot(self.camera_location - self.target, old_back)))
        self.quat = orbit_quat(self.quat, d_yaw_rad, d_pitch_rad)
        self._sync_camera_location_after_view_change(prev_dist)

    def roll(self, d_roll_rad: float) -> None:
        prev_dist = None
        if self.camera_location is not None:
            _, _, old_back = quat_to_axes(self.quat)
            prev_dist = max(0.5, float(np.dot(self.camera_location - self.target, old_back)))
        _, _, back = quat_to_axes(self.quat)
        q_roll = quat_from_axis_angle(back, -d_roll_rad)
        self.quat = quat_mul(q_roll, self.quat)
        self._sync_camera_location_after_view_change(prev_dist)

    def pan(self, dx_angstrom: float, dy_angstrom: float) -> None:
        right, up, back = quat_to_axes(self.quat)
        prev_dist = (
            max(0.5, float(np.dot(self.camera_location - self.target, back)))
            if self.camera_location is not None
            else None
        )
        self.target = self.target - right * dx_angstrom + up * dy_angstrom
        if prev_dist is not None:
            self.camera_location = self.target + back * prev_dist

    def zoom(self, factor: float) -> None:
        prev_scale = float(self.ortho_scale)
        self.ortho_scale = max(0.5, min(2000.0, prev_scale * factor))
        if self.camera_type == "PERSP" and self.camera_location is not None and prev_scale > 1e-8:
            _, _, back = quat_to_axes(self.quat)
            cur_dist = max(0.5, float(np.dot(self.camera_location - self.target, back)))
            new_dist = max(0.5, min(4000.0, cur_dist * (self.ortho_scale / prev_scale)))
            self.camera_location = self.target + back * new_dist

    def pick_atom_at(
        self,
        u_norm: float,
        v_norm: float,
        res_w: int,
        res_h: int,
        frame_w_px: float = 600.0,
        frame_h_px: float = 600.0,
    ) -> int | None:
        """Return index of the front-most atom hit at normalized frame coordinates ``(u_norm, v_norm)``."""
        if not self.show_atoms or len(self.positions) == 0:
            return None
        fw = max(4.0, float(frame_w_px))
        fh = max(4.0, float(frame_h_px))
        ax, ay, az, valid_mask, px_per_a = self._project_atoms_px(fw, fh, res_w, res_h)
        r_px = np.maximum(7.0, self.radii * px_per_a)

        px = float(u_norm) * fw
        py = float(v_norm) * fh
        dx = px - ax
        dy = py - ay
        hit_indices = np.flatnonzero(valid_mask & (dx * dx + dy * dy <= r_px * r_px))
        if len(self.atom_alphas) == len(self.positions) and len(hit_indices) > 0:
            hit_indices = hit_indices[self.atom_alphas[hit_indices] > 0.01]
        if len(hit_indices) == 0:
            return None
        return int(hit_indices[np.argmax(az[hit_indices])])

    def _project_atoms_px(
        self, fw: float, fh: float, res_w: int, res_h: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | float]:
        """Project all atom centers into frame pixels.

        Returns ``(x_px, y_px, depth_toward_camera, in_front_mask, px_per_angstrom)``; the last item is a
        per-atom array for PERSP and a scalar for ORTHO.
        """
        cx0 = fw * 0.5
        cy0 = fh * 0.5
        right, up, back = quat_to_axes(self.quat)
        if self.camera_type == "PERSP":
            cam_pos, focal_px = self.get_persp_camera_params(fw, fh, res_w, res_h)
            rel_cam = self.positions - cam_pos
            z_depth = -(rel_cam @ back)
            valid_mask = z_depth > 1e-4
            safe_z = np.where(valid_mask, z_depth, 1.0)
            px_per_a_arr = focal_px / safe_z
            ax = cx0 + (rel_cam @ right) * px_per_a_arr
            ay = cy0 - (rel_cam @ up) * px_per_a_arr
            return ax, ay, -z_depth, valid_mask, px_per_a_arr
        px_per_a = self.ortho_px_per_a(fw, fh, res_w, res_h)
        rel = self.positions - self.target
        ax = cx0 + (rel @ right) * px_per_a
        ay = cy0 - (rel @ up) * px_per_a
        return ax, ay, rel @ back, np.ones(len(self.positions), dtype=bool), px_per_a

    def atoms_in_frame_box(
        self,
        u0: float,
        v0: float,
        u1: float,
        v1: float,
        res_w: int,
        res_h: int,
        frame_w_px: float = 600.0,
        frame_h_px: float = 600.0,
    ) -> list[int]:
        """Return visible atoms whose projected centers fall inside the normalized frame box ``(u0,v0)-(u1,v1)``."""
        if not self.show_atoms or len(self.positions) == 0:
            return []
        fw = max(4.0, float(frame_w_px))
        fh = max(4.0, float(frame_h_px))
        ax, ay, _az, valid_mask, _ppa = self._project_atoms_px(fw, fh, res_w, res_h)
        x_lo, x_hi = sorted((float(u0) * fw, float(u1) * fw))
        y_lo, y_hi = sorted((float(v0) * fh, float(v1) * fh))
        inside = valid_mask & (ax >= x_lo) & (ax <= x_hi) & (ay >= y_lo) & (ay <= y_hi)
        if len(self.atom_alphas) == len(self.positions):
            inside &= self.atom_alphas > 0.01
        return [int(i) for i in np.flatnonzero(inside)]

    def bonded_fragment(self, seed: int, *, visible_only: bool = False) -> set[int]:
        """Return the atoms connected to ``seed`` through the current bond list (``{seed}`` if unbonded)."""
        n = len(self.positions)
        seed = int(seed)
        if not (0 <= seed < n):
            return set()
        alphas = self.atom_alphas if (visible_only and len(self.atom_alphas) == n) else None
        if alphas is not None and float(alphas[seed]) <= 0.01:
            return set()
        bi = np.asarray(self.bond_i, dtype=np.int64)
        bj = np.asarray(self.bond_j, dtype=np.int64)
        if len(bi) == 0 or len(bi) != len(bj):
            return {seed}
        adjacency: dict[int, list[int]] = defaultdict(list)
        for a, b in zip(bi.tolist(), bj.tolist()):
            if 0 <= a < n and 0 <= b < n:
                if alphas is not None and (float(alphas[a]) <= 0.01 or float(alphas[b]) <= 0.01):
                    continue
                adjacency[a].append(b)
                adjacency[b].append(a)
        seen = {seed}
        stack = [seed]
        while stack:
            cur = stack.pop()
            for nxt in adjacency.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return seen

    def _get_elem_ids(self) -> tuple[dict[str, int], np.ndarray]:
        cached = self._elem_lut_cache
        if cached is not None and cached[0] == self._symbols_ver and len(cached[2]) == len(self.symbols):
            return cached[1], cached[2]
        u_syms = list(dict.fromkeys(self.symbols))
        e_to_id = {sym: idx for idx, sym in enumerate(u_syms)}
        elem_ids = np.fromiter((e_to_id[s] for s in self.symbols), dtype=np.int32, count=len(self.symbols))
        self._elem_lut_cache = (self._symbols_ver, e_to_id, elem_ids)
        return e_to_id, elem_ids

    def _get_bond_instances_f32(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return vectorized GL bond instances with ``(n_k, 3) float32`` endpoint RGB arrays."""
        return self._get_bond_instances(as_rgb=True)  # type: ignore[return-value]

    def _get_bond_instances(
        self,
        *,
        as_rgb: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, Any, np.ndarray]:
        """Return one GL instance per bond with bicolor split fraction ``split_t``."""
        pr_sig = tuple(sorted(self.pair_radii.items())) if self.pair_radii else ()
        po_sig = tuple(sorted(self.pair_orders.items())) if self.pair_orders else ()
        scp_sig = tuple(sorted(self.single_color_pairs)) if self.single_color_pairs else ()
        spc_sig = tuple(sorted(self.single_pair_colors.items())) if self.single_pair_colors else ()
        base_key = (
            len(self.positions),
            len(self.bond_i),
            self._pos_ver,
            self._bonds_ver,
            self._radii_ver,
            self._colors_ver,
            self.bond_color_mode,
            self.single_bond_color,
            self.bicolor_split,
            self.bond_radius,
            pr_sig,
            po_sig,
            self.dimer_bonds,
            scp_sig,
            spc_sig,
        )
        if as_rgb:
            if self._unified_bond_core_cache is not None and self._unified_bond_core_cache[0] == base_key:
                return self._unified_bond_core_cache[1]
        elif self._unified_bond_cache_key == base_key and self._unified_bond_cache_data is not None:
            return self._unified_bond_cache_data

        core_cached = self._unified_bond_core_cache
        if core_cached is not None and core_cached[0] == base_key:
            core = core_cached[1]
        else:
            if len(self.bond_i) == 0 or len(self.positions) == 0:
                empty3 = np.empty((0, 3), dtype=np.float64)
                empty1i = np.empty(0, dtype=np.int32)
                empty1f = np.empty(0, dtype=np.float32)
                empty3f = np.empty((0, 3), dtype=np.float32)
                core = (empty3, empty3, empty1i, empty1i, empty1f, empty3f, empty3f, empty1f)
            else:
                bi = self.bond_i
                bj = self.bond_j
                pi3 = self.positions[bi]
                pj3 = self.positions[bj]
                dv = pj3 - pi3
                dist3 = np.sqrt(np.einsum("ij,ij->i", dv, dv))
                ra = self.radii[bi]
                rb = self.radii[bj]
                ti = np.minimum(0.55 * ra, dist3 * 0.45)
                tj = np.minimum(0.55 * rb, dist3 * 0.45)
                keep = (dist3 >= 1e-6) & ((dist3 - ti - tj) > 0.02)
                if not np.any(keep):
                    empty3 = np.empty((0, 3), dtype=np.float64)
                    empty1i = np.empty(0, dtype=np.int32)
                    empty1f = np.empty(0, dtype=np.float32)
                    empty3f = np.empty((0, 3), dtype=np.float32)
                    core = (empty3, empty3, empty1i, empty1i, empty1f, empty3f, empty3f, empty1f)
                else:
                    if bool(np.all(keep)):
                        bi_k = np.ascontiguousarray(bi, dtype=np.int32)
                        bj_k = np.ascontiguousarray(bj, dtype=np.int32)
                        pi_k = pi3
                        pj_k = pj3
                        dv_k = dv
                        d_k = dist3
                        ti_k = ti
                        tj_k = tj
                        ra_k = ra
                        rb_k = rb
                    else:
                        bi_k = np.ascontiguousarray(bi[keep], dtype=np.int32)
                        bj_k = np.ascontiguousarray(bj[keep], dtype=np.int32)
                        pi_k = pi3[keep]
                        pj_k = pj3[keep]
                        dv_k = dv[keep]
                        d_k = dist3[keep]
                        ti_k = ti[keep]
                        tj_k = tj[keep]
                        ra_k = ra[keep]
                        rb_k = rb[keep]
                    inv_d = 1.0 / np.maximum(1e-6, d_k)
                    d_hat = dv_k * inv_d[:, None]
                    p_start = pi_k + d_hat * ti_k[:, None]
                    p_end = pj_k - d_hat * tj_k[:, None]
                    seg_len = np.maximum(1e-6, d_k - ti_k - tj_k)
                    n_k = len(bi_k)

                    need_elem_ids = bool(self.pair_radii) or (
                        self.bond_color_mode == "bicolor" and bool(self.single_color_pairs)
                    )
                    if need_elem_ids:
                        e_to_id, elem_ids = self._get_elem_ids()
                        n_el = len(e_to_id)
                        ea_id = elem_ids[bi_k]
                        eb_id = elem_ids[bj_k]
                    else:
                        e_to_id = {}
                        n_el = 0
                        ea_id = np.empty(0, dtype=np.int32)
                        eb_id = np.empty(0, dtype=np.int32)

                    if self.pair_radii and n_el > 0:
                        pr_lut = np.full((n_el, n_el), float(self.bond_radius), dtype=np.float32)
                        for (ea_s, eb_s), r_val in self.pair_radii.items():
                            ia_e = e_to_id.get(ea_s)
                            ib_e = e_to_id.get(eb_s)
                            if ia_e is not None and ib_e is not None:
                                pr_lut[ia_e, ib_e] = float(r_val)
                        rads = pr_lut[ea_id, eb_id]
                    else:
                        rads = np.full(n_k, self.bond_radius, dtype=np.float32)

                    if self.bond_color_mode == "bicolor":
                        atom_rgb = self.atom_rgb_f32
                        if atom_rgb is None or len(atom_rgb) != len(self.colors):
                            atom_rgb = _pack_hex_colors_f32(self.colors)
                            object.__setattr__(self, "atom_rgb_f32", atom_rgb)
                        rgb_a = atom_rgb[bi_k]
                        rgb_b = atom_rgb[bj_k]
                        if self.bicolor_split == "surface":
                            t_atom = np.clip((d_k + ra_k - rb_k) * (0.5 * inv_d), 0.22, 0.78)
                        else:
                            t_atom = 0.5
                        split_ts = np.clip((d_k * t_atom - ti_k) / seg_len, 0.05, 0.95).astype(np.float32)

                        if self.single_color_pairs and n_el > 0:
                            scp_lut = np.zeros((n_el, n_el), dtype=bool)
                            has_spc_lut = np.zeros((n_el, n_el), dtype=bool)
                            spc_rgb_lut = np.zeros((n_el, n_el, 3), dtype=np.float32)
                            for ea_s, eb_s in self.single_color_pairs:
                                ia_e = e_to_id.get(ea_s)
                                ib_e = e_to_id.get(eb_s)
                                if ia_e is not None and ib_e is not None:
                                    scp_lut[ia_e, ib_e] = True
                                    scol = self.single_pair_colors.get((ea_s, eb_s))
                                    if scol:
                                        has_spc_lut[ia_e, ib_e] = True
                                        spc_rgb_lut[ia_e, ib_e] = _hex_to_rgb01(scol)
                            is_scp = scp_lut[ea_id, eb_id]
                            if np.any(is_scp):
                                split_ts[is_scp] = 0.5
                                scp_idx = np.flatnonzero(is_scp)
                                has_spc = has_spc_lut[ea_id[scp_idx], eb_id[scp_idx]]
                                if np.any(has_spc):
                                    m_spc = scp_idx[has_spc]
                                    c_spc = spc_rgb_lut[ea_id[m_spc], eb_id[m_spc]]
                                    rgb_a[m_spc] = c_spc
                                    rgb_b[m_spc] = c_spc
                                if np.any(~has_spc):
                                    m_no = scp_idx[~has_spc]
                                    same_elem = ea_id[m_no] == eb_id[m_no]
                                    same_rgb = np.all(rgb_a[m_no] == rgb_b[m_no], axis=1)
                                    fallback_mask = ~(same_elem & same_rgb)
                                    if np.any(fallback_mask):
                                        m_fb = m_no[fallback_mask]
                                        single_rgb = np.asarray(_hex_to_rgb01(self.single_bond_color), dtype=np.float32)
                                        rgb_a[m_fb] = single_rgb
                                        rgb_b[m_fb] = single_rgb
                    else:
                        s_rgb = np.asarray(_hex_to_rgb01(self.single_bond_color), dtype=np.float32)
                        rgb_a = np.broadcast_to(s_rgb, (n_k, 3)).copy()
                        rgb_b = rgb_a.copy()
                        split_ts = np.full(n_k, 0.5, dtype=np.float32)

                    core = (p_start, p_end, bi_k, bj_k, rads, rgb_a, rgb_b, split_ts)

            # Expand multi-order regular bonds (bonds.pair_orders) and append independent dimer bonds.
            has_multi_po = any(v > 1 for v in self.pair_orders.values()) if self.pair_orders else False
            dimer_hex_a: list[str] = []
            dimer_hex_b: list[str] = []
            if (has_multi_po and len(core[0]) > 0) or self.dimer_bonds:
                p0_base, p1_base, bi_base, bj_base, r_base, ra_base, rb_base, st_base = core
                exp_p0: list[np.ndarray] = []
                exp_p1: list[np.ndarray] = []
                exp_bi: list[int] = []
                exp_bj: list[int] = []
                exp_r: list[float] = []
                exp_ra: list[np.ndarray] = []
                exp_rb: list[np.ndarray] = []
                exp_st: list[float] = []
                if len(p0_base) > 0:
                    syms_cur = self.symbols
                    for k_b in range(len(p0_base)):
                        ia_b = int(bi_base[k_b])
                        ib_b = int(bj_base[k_b])
                        ord_b = self.pair_orders.get((syms_cur[ia_b], syms_cur[ib_b]), 1) if has_multi_po else 1
                        if ord_b <= 1:
                            exp_p0.append(p0_base[k_b])
                            exp_p1.append(p1_base[k_b])
                            exp_bi.append(ia_b)
                            exp_bj.append(ib_b)
                            exp_r.append(float(r_base[k_b]))
                            exp_ra.append(ra_base[k_b])
                            exp_rb.append(rb_base[k_b])
                            exp_st.append(float(st_base[k_b]))
                        else:
                            for sp0, sp1, srad in expand_multi_order_bond_segments(
                                p0_base[k_b], p1_base[k_b], float(r_base[k_b]), ord_b
                            ):
                                exp_p0.append(sp0)
                                exp_p1.append(sp1)
                                exp_bi.append(ia_b)
                                exp_bj.append(ib_b)
                                exp_r.append(float(srad))
                                exp_ra.append(ra_base[k_b])
                                exp_rb.append(rb_base[k_b])
                                exp_st.append(float(st_base[k_b]))
                n_regular_exp = len(exp_p0)
                if self.dimer_bonds and len(self.positions) > 0:
                    atom_rgb_d = self.atom_rgb_f32
                    if atom_rgb_d is None or len(atom_rgb_d) != len(self.colors):
                        atom_rgb_d = _pack_hex_colors_f32(self.colors)
                        object.__setattr__(self, "atom_rgb_f32", atom_rgb_d)
                    n_pos_d = len(self.positions)
                    for ia_d, ib_d, ord_d, rad_d, hex_d in self.dimer_bonds:
                        if not (0 <= ia_d < n_pos_d and 0 <= ib_d < n_pos_d):
                            continue
                        pi_d = self.positions[ia_d]
                        pj_d = self.positions[ib_d]
                        dv_d = pj_d - pi_d
                        dist_d = float(np.linalg.norm(dv_d))
                        if dist_d < 1e-6:
                            continue
                        ti_d = min(0.55 * float(self.radii[ia_d]), dist_d * 0.45)
                        tj_d = min(0.55 * float(self.radii[ib_d]), dist_d * 0.45)
                        if dist_d - ti_d - tj_d <= 0.02:
                            continue
                        d_hat_d = dv_d / dist_d
                        ps_d = pi_d + d_hat_d * ti_d
                        pe_d = pj_d - d_hat_d * tj_d
                        if hex_d:
                            rgb_d = np.asarray(_hex_to_rgb01(hex_d), dtype=np.float32)
                            rgb_da, rgb_db = rgb_d, rgb_d
                            hx_a, hx_b = hex_d, hex_d
                        else:
                            rgb_da, rgb_db = atom_rgb_d[ia_d], atom_rgb_d[ib_d]
                            hx_a, hx_b = self.colors[ia_d], self.colors[ib_d]
                        for sp0, sp1, srad in expand_multi_order_bond_segments(ps_d, pe_d, float(rad_d), int(ord_d)):
                            exp_p0.append(sp0)
                            exp_p1.append(sp1)
                            exp_bi.append(int(ia_d))
                            exp_bj.append(int(ib_d))
                            exp_r.append(float(srad))
                            exp_ra.append(rgb_da)
                            exp_rb.append(rgb_db)
                            exp_st.append(0.5)
                            dimer_hex_a.append(hx_a)
                            dimer_hex_b.append(hx_b)
                if exp_p0:
                    core = (
                        np.asarray(exp_p0, dtype=np.float64),
                        np.asarray(exp_p1, dtype=np.float64),
                        np.asarray(exp_bi, dtype=np.int32),
                        np.asarray(exp_bj, dtype=np.int32),
                        np.asarray(exp_r, dtype=np.float32),
                        np.asarray(exp_ra, dtype=np.float32),
                        np.asarray(exp_rb, dtype=np.float32),
                        np.asarray(exp_st, dtype=np.float32),
                    )
                else:
                    empty3 = np.empty((0, 3), dtype=np.float64)
                    empty1i = np.empty(0, dtype=np.int32)
                    empty1f = np.empty(0, dtype=np.float32)
                    empty3f = np.empty((0, 3), dtype=np.float32)
                    core = (empty3, empty3, empty1i, empty1i, empty1f, empty3f, empty3f, empty1f)
                self._unified_bond_dimer_hex_cache = (base_key, [str(n_regular_exp)] + dimer_hex_a, dimer_hex_b)
            else:
                self._unified_bond_dimer_hex_cache = None

            self._unified_bond_core_cache = (base_key, core)

        if as_rgb:
            return core

        p_start, p_end, bi_k, bj_k, rads, _rgb_a, _rgb_b, split_ts = core
        n_k = len(bi_k)
        if n_k == 0:
            data_str: tuple[Any, ...] = (p_start, p_end, bi_k, bj_k, rads, [], [], split_ts)
        else:
            if self.bond_color_mode != "bicolor":
                sc = self.single_bond_color
                cols_a = [sc] * n_k
                cols_b = [sc] * n_k
            else:
                colors_list = self.colors
                cols_a = [colors_list[i] for i in bi_k.tolist()]
                cols_b = [colors_list[j] for j in bj_k.tolist()]
                if self.single_color_pairs:
                    e_to_id, elem_ids = self._get_elem_ids()
                    n_el = len(e_to_id)
                    if n_el > 0:
                        scp_lut = np.zeros((n_el, n_el), dtype=bool)
                        for ea_s, eb_s in self.single_color_pairs:
                            ia_e = e_to_id.get(ea_s)
                            ib_e = e_to_id.get(eb_s)
                            if ia_e is not None and ib_e is not None:
                                scp_lut[ia_e, ib_e] = True
                        is_scp = scp_lut[elem_ids[bi_k], elem_ids[bj_k]]
                        if np.any(is_scp):
                            bi_list = bi_k.tolist()
                            bj_list = bj_k.tolist()
                            syms = self.symbols
                            spc = self.single_pair_colors
                            s_def = self.single_bond_color
                            for m in np.flatnonzero(is_scp).tolist():
                                ia = bi_list[m]
                                ib = bj_list[m]
                                ea, eb = syms[ia], syms[ib]
                                scol = spc.get((ea, eb))
                                if not scol:
                                    scol = (
                                        colors_list[ia]
                                        if (ea == eb and colors_list[ia].strip().upper() == colors_list[ib].strip().upper())
                                        else s_def
                                    )
                                cols_a[m] = scol
                                cols_b[m] = scol
            d_hex_cache = self._unified_bond_dimer_hex_cache
            if d_hex_cache is not None and d_hex_cache[0] == base_key and d_hex_cache[2]:
                n_reg = int(d_hex_cache[1][0])
                dh_a = d_hex_cache[1][1:]
                dh_b = d_hex_cache[2]
                for off_i in range(len(dh_b)):
                    idx_t = n_reg + off_i
                    if idx_t < n_k:
                        cols_a[idx_t] = dh_a[off_i]
                        cols_b[idx_t] = dh_b[off_i]
            data_str = (p_start, p_end, bi_k, bj_k, rads, cols_a, cols_b, split_ts)

        self._unified_bond_cache_key = base_key
        self._unified_bond_cache_data = data_str
        return data_str

    def render_image(
        self,
        canvas_w: int,
        canvas_h: int,
        res_w: int,
        res_h: int,
        interactive: bool = False,
        include_overlays: bool = True,
    ) -> Any:
        """Render an anti-aliased shaded 3D view into an RGBA ``PIL.Image``."""
        return render_viewport_scene_image(
            self,
            canvas_w,
            canvas_h,
            res_w,
            res_h,
            interactive=interactive,
            include_overlays=include_overlays,
        )

    def apply_view_dict(
        self,
        vd: dict[str, Any],
        aspect: float = 1.0,
        crop_z: tuple[float, float] | None = None,
        fit_override: bool = False,
    ) -> None:
        """Apply an ORTHO or PERSP ``view.json`` dictionary onto this ``ViewportScene``."""
        vd = validate_view_dict(vd)
        cam_type = str(vd.get("camera_type", self.camera_type or "ORTHO")).upper()
        self.camera_type = cam_type
        if "lens" in vd:
            self.camera_lens = max(1.0, float(vd["lens"]))
        if "sensor_fit" in vd:
            self.camera_sensor_fit = str(vd["sensor_fit"]).upper()
        if "sensor_width" in vd:
            self.camera_sensor_width = max(1.0, float(vd["sensor_width"]))
        if "sensor_height" in vd:
            self.camera_sensor_height = max(1.0, float(vd["sensor_height"]))
        if "clip_start" in vd:
            self.camera_clip_start = max(0.05, float(vd["clip_start"]))
        elif cam_type == "PERSP":
            self.camera_clip_start = 0.5
        if "dof_fstop" in vd:
            self.dof_fstop = float(vd["dof_fstop"])

        if "rotation_quaternion" in vd:
            q_raw = vd["rotation_quaternion"]
            q = quat_normalize((float(q_raw[0]), float(q_raw[1]), float(q_raw[2]), float(q_raw[3])))
        elif "preset" in vd:
            q = preset_to_quat(str(vd["preset"]), self.cell_vecs if self.has_cell else None)
        else:
            q = self.quat

        fit_flag = bool(fit_override or vd.get("fit_to_scene", False))
        dof_active_in_vd = bool(vd.get("dof_enabled", False))
        if fit_flag or "location" not in vd:
            self.camera_location = None
            self.fit_camera(quat=q, aspect=aspect, crop_z=crop_z)
        else:
            self.quat = q
            loc = np.asarray(vd["location"], dtype=np.float64).reshape((3,))
            self.camera_location = loc
            _, _, back = quat_to_axes(self.quat)
            center_pts, _ = self._framing_points(crop_z)
            if cam_type == "PERSP":
                # Focus plane (only when DOF enabled) or structure center defines visual target and effective ortho_scale
                if dof_active_in_vd and "dof_focus_distance" in vd:
                    cam_dist = float(vd["dof_focus_distance"]) + float(vd.get("dof_focus_offset", 0.0))
                else:
                    cam_dist = float(np.dot(loc - center_pts, back))
                if cam_dist < 0.5:
                    cam_dist = max(5.0, float(np.dot(loc - center_pts, back)))
                self.target = loc - back * cam_dist
                sw = max(1e-3, self.camera_sensor_width)
                sh = max(1e-3, self.camera_sensor_height)
                sensor = sh if str(self.camera_sensor_fit or "AUTO").upper() == "VERTICAL" else sw
                self.ortho_scale = cam_dist * (sensor / max(1e-3, self.camera_lens))
                if "ortho_scale" in vd:
                    self.ortho_scale = float(vd["ortho_scale"])
            else:
                self.ortho_scale = float(vd.get("ortho_scale", self.ortho_scale))
                if dof_active_in_vd and "dof_focus_distance" in vd and "dof_focus_offset" in vd:
                    cam_dist = float(vd["dof_focus_distance"]) + float(vd["dof_focus_offset"])
                else:
                    proj_dist = float(np.dot(loc - center_pts, back))
                    if proj_dist >= 0.5 and (
                        len(self.positions) > 0
                        or len(self.polyhedra) > 0
                        or len(self.isosurfaces) > 0
                        or self.has_cell
                    ):
                        cam_dist = proj_dist
                    elif len(self.positions) > 0:
                        max_ext = max(float(np.max(np.linalg.norm(self.positions, axis=1))), self.ortho_scale * 0.6)
                        cam_dist = max(200.0, max_ext * 4.0)
                    else:
                        cam_dist = max(10.0, float(vd.get("clip_end", 1000.0)) * 0.25)
                self.target = loc - back * cam_dist

        if "dof_enabled" in vd:
            self.dof_enabled = bool(vd["dof_enabled"])
        if "dof_focus_offset" in vd:
            self.dof_focus_offset = float(vd["dof_focus_offset"])
            self.dof_focus_point = None
        elif (
            not fit_flag
            and dof_active_in_vd
            and "dof_focus_distance" in vd
            and "location" in vd
        ):
            _, _, back_v = quat_to_axes(self.quat)
            cur_dist = float(np.dot(np.asarray(vd["location"], dtype=np.float64).reshape((3,)) - self.target, back_v))
            self.dof_focus_offset = float(cur_dist - float(vd["dof_focus_distance"]))
            self.dof_focus_point = None
        elif self.dof_focus_point is not None:
            _, _, back_v = quat_to_axes(self.quat)
            self.dof_focus_offset = float(
                np.dot(np.asarray(self.dof_focus_point, dtype=np.float64) - self.target, back_v)
            )
        if "dof_aperture" in vd:
            self.dof_aperture = max(0.0, float(vd["dof_aperture"]))
        elif "dof_fstop" in vd and float(vd["dof_fstop"]) > 0.0:
            _, _, back_v = quat_to_axes(self.quat)
            if self.camera_location is not None:
                cur_dist = max(0.5, float(np.dot(self.camera_location - self.target, back_v)))
            else:
                sw = max(1e-3, self.camera_sensor_width)
                sh = max(1e-3, self.camera_sensor_height)
                sensor = sh if str(self.camera_sensor_fit or "AUTO").upper() == "VERTICAL" else sw
                cur_dist = max(0.5, self.ortho_scale * max(1e-3, self.camera_lens) / sensor)
            d_focus = max(0.5, cur_dist - float(self.dof_focus_offset))
            self.dof_aperture = 0.5 * (self.camera_lens * 1e-3) / (float(vd["dof_fstop"]) * d_focus)

    def get_persp_camera_params(self, fw: float, fh: float, res_w: int, res_h: int) -> tuple[np.ndarray, float]:
        """Return ``(camera_location, focal_px)`` matching Blender Cycles PERSP framing."""
        _, _, back = quat_to_axes(self.quat)
        sfit = str(self.camera_sensor_fit or "AUTO").upper()
        sensor_span = self.camera_sensor_height if sfit == "VERTICAL" else self.camera_sensor_width
        if self.camera_location is not None:
            cam_pos = np.asarray(self.camera_location, dtype=np.float64)
        else:
            dist = max(0.5, self.ortho_scale * max(1e-3, self.camera_lens) / max(1e-3, sensor_span))
            cam_pos = self.target + back * dist
        px_span = float(fh) if self._is_vertical_sensor_fit(float(res_w), float(res_h)) else float(fw)
        focal_px = (self.camera_lens / max(1e-3, sensor_span)) * px_span
        return cam_pos, focal_px

    def project_point_px(
        self,
        pt3: np.ndarray,
        fw: float,
        fh: float,
        res_w: int,
        res_h: int,
    ) -> tuple[float, float, float, float] | None:
        """Project 3D point into 2D frame pixels ``(sx, sy, px_per_a, depth_from_focus)`` matching Blender."""
        right, up, back = quat_to_axes(self.quat)
        if self.camera_type == "PERSP":
            cam_pos, focal_px = self.get_persp_camera_params(fw, fh, res_w, res_h)
            rel_cam = np.asarray(pt3, dtype=np.float64) - cam_pos
            z_depth = float(-np.dot(rel_cam, back))
            if z_depth <= 1e-4:
                return None
            x_cam = float(np.dot(rel_cam, right))
            y_cam = float(np.dot(rel_cam, up))
            px_per_a = focal_px / z_depth
            sx = fw * 0.5 + x_cam * px_per_a
            sy = fh * 0.5 - y_cam * px_per_a
            dz_focus = float(np.dot(np.asarray(pt3, dtype=np.float64) - self.target, back)) - float(self.dof_focus_offset)
            return sx, sy, px_per_a, dz_focus

        px_per_a = self.ortho_px_per_a(fw, fh, res_w, res_h)
        rel = np.asarray(pt3, dtype=np.float64) - self.target
        sx = fw * 0.5 + float(np.dot(rel, right)) * px_per_a
        sy = fh * 0.5 - float(np.dot(rel, up)) * px_per_a
        dz_focus = float(np.dot(rel, back)) - float(self.dof_focus_offset)
        return sx, sy, px_per_a, dz_focus

    def to_view_dict(
        self,
        res_x: int,
        res_y: int,
        base_distance: float = 200.0,
        base_clip_end: float = 1000.0,
    ) -> dict[str, Any]:
        """Export current viewport camera in ``view.json`` format for Cycles (ORTHO or PERSP)."""
        _, _, back = quat_to_axes(self.quat)
        if self.camera_type == "PERSP":
            if self.camera_location is not None:
                loc = self.camera_location
                dist = max(0.5, float(np.dot(loc - self.target, back)))
            else:
                sw = max(1e-3, self.camera_sensor_width)
                sh = max(1e-3, self.camera_sensor_height)
                sensor = sh if str(self.camera_sensor_fit or "AUTO").upper() == "VERTICAL" else sw
                dist = max(0.5, self.ortho_scale * max(1e-3, self.camera_lens) / sensor)
                loc = self.target + back * dist
            focus_dist = max(0.5, float(dist - self.dof_focus_offset))
            out: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "camera_type": "PERSP",
                "location": [float(loc[0]), float(loc[1]), float(loc[2])],
                "rotation_quaternion": [float(v) for v in self.quat],
                "lens": float(self.camera_lens),
                "sensor_fit": str(self.camera_sensor_fit),
                "sensor_width": float(self.camera_sensor_width),
                "sensor_height": float(self.camera_sensor_height),
                "clip_start": float(max(0.05, self.camera_clip_start)),
                "clip_end": float(max(base_clip_end, dist * 4.0)),
                "resolution": [int(res_x), int(res_y)],
                "fit_to_scene": False,
                "dof_enabled": bool(self.dof_enabled),
                "dof_focus_distance": focus_dist,
                "dof_focus_offset": float(self.dof_focus_offset),
                "dof_aperture": float(self.dof_aperture),
            }
            if self.dof_fstop is not None:
                out["dof_fstop"] = float(self.dof_fstop)
            return out

        if len(self.positions) > 0:
            max_ext = float(np.max(np.linalg.norm(self.positions - self.target, axis=1)))
        else:
            max_ext = 10.0
        max_ext = max(max_ext, self.ortho_scale * 0.6)
        dist = max(base_distance, max_ext * 4.0)
        loc = self.target + back * dist
        focus_dist = max(0.5, float(dist - self.dof_focus_offset))
        out = {
            "schema_version": SCHEMA_VERSION,
            "camera_type": "ORTHO",
            "location": [float(loc[0]), float(loc[1]), float(loc[2])],
            "rotation_quaternion": [float(v) for v in self.quat],
            "ortho_scale": float(self.ortho_scale),
            "lens": float(self.camera_lens),
            "sensor_fit": str(self.camera_sensor_fit),
            "clip_start": 1.0,
            "clip_end": float(max(base_clip_end, dist + max_ext * 4.0)),
            "resolution": [int(res_x), int(res_y)],
            "fit_to_scene": False,
            "dof_enabled": bool(self.dof_enabled and (self.dof_aperture > 1e-5 or (self.dof_fstop or 0) > 0)),
            "dof_focus_distance": focus_dist,
            "dof_focus_offset": float(self.dof_focus_offset),
            "dof_aperture": float(self.dof_aperture),
        }
        if self.dof_fstop is not None:
            out["dof_fstop"] = float(self.dof_fstop)
        return out


_HBOND_DH_MAX_BY_ELEM: dict[str, float] = {
    "O": 1.25,
    "N": 1.25,
    "F": 1.20,
    "S": 1.50,
    "Cl": 1.45,
}
_HBOND_ELECTRONEGATIVE = frozenset(_HBOND_DH_MAX_BY_ELEM)
_HBOND_DH_MAX_A = max(_HBOND_DH_MAX_BY_ELEM.values())


def _periodic_cell_or_none(cell: Any, pbc: Any) -> tuple[np.ndarray, tuple[bool, bool, bool]] | None:
    """Return ``(cell, pbc_flags)`` for a non-degenerate 3x3 lattice with >= 1 periodic axis, else ``None``."""
    if cell is None:
        return None
    try:
        cv = np.asarray(cell, dtype=np.float64).reshape(3, 3)
        if pbc is None:
            flags = [True, True, True]
        else:
            flags = [bool(x) for x in np.asarray(pbc, dtype=bool).reshape(-1)]
    except (TypeError, ValueError):
        return None
    if len(flags) == 1:
        flags = flags * 3
    if len(flags) != 3 or not any(flags) or not np.all(np.isfinite(cv)) or abs(float(np.linalg.det(cv))) <= 1e-6:
        return None
    return cv, (flags[0], flags[1], flags[2])


def _neighbor_vectors(
    pos: np.ndarray,
    src: list[int],
    dst: list[int],
    r_max: float,
    periodic: tuple[np.ndarray, tuple[bool, bool, bool]] | None = None,
) -> dict[int, list[tuple[int, np.ndarray]]]:
    """Map each ``src`` atom to ``(dst atom, displacement dst - src)`` for every partner within ``r_max``.

    Without ``periodic`` only direct (as-stored) displacements are returned. With ``periodic`` the
    atoms are wrapped along periodic axes and every lattice image within reach is searched (shift range
    derived from the plane spacings, so triclinic cells are safe), giving true minimum-image vectors.
    """
    out: dict[int, list[tuple[int, np.ndarray]]] = {i: [] for i in src}
    if not src or not dst or r_max <= 0.0:
        return out
    base = pos
    shifts = np.zeros((1, 3), dtype=np.float64)
    if periodic is not None:
        cv, flags = periodic
        inv = np.linalg.inv(cv)
        frac = pos @ inv
        axes = [k for k in range(3) if flags[k]]
        frac[:, axes] -= np.floor(frac[:, axes])
        base = frac @ cv
        spacing = 1.0 / np.linalg.norm(inv, axis=0)
        reach = [int(math.floor(r_max / spacing[k])) + 1 if flags[k] else 0 for k in range(3)]
        n_grid = np.stack(
            np.meshgrid(*[np.arange(-m, m + 1) for m in reach], indexing="ij"), axis=-1
        ).reshape(-1, 3)
        shifts = n_grid.astype(np.float64) @ cv

    src_arr = np.asarray(src, dtype=np.int64)
    dst_arr = np.asarray(dst, dtype=np.int64)
    src_pos = base[src_arr]
    box_lo = src_pos.min(axis=0) - r_max
    box_hi = src_pos.max(axis=0) + r_max
    idx_parts: list[np.ndarray] = []
    pos_parts: list[np.ndarray] = []
    for s in shifts:
        img = base[dst_arr] + s
        keep = np.all((img >= box_lo) & (img <= box_hi), axis=1)
        if np.any(keep):
            idx_parts.append(dst_arr[keep])
            pos_parts.append(img[keep])
    if not idx_parts:
        return out
    img_idx = np.concatenate(idx_parts)
    img_pos = np.concatenate(pos_parts)

    cs = max(float(r_max), 0.5)
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for row, key in enumerate(np.floor(img_pos / cs).astype(np.int64).tolist()):
        buckets[(key[0], key[1], key[2])].append(row)
    r2 = r_max * r_max + 1e-9
    for i, p_i in zip(src, src_pos):
        kx, ky, kz = (math.floor(float(c) / cs) for c in p_i)
        rows = [
            row
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
            for row in buckets.get((kx + dx, ky + dy, kz + dz), ())
        ]
        if not rows:
            continue
        rows_a = np.asarray(rows, dtype=np.int64)
        dv = img_pos[rows_a] - p_i
        d2 = np.einsum("ij,ij->i", dv, dv)
        hit = (d2 <= r2) & (d2 > 1e-12)
        out[i].extend((int(img_idx[row]), vec) for row, vec in zip(rows_a[hit].tolist(), dv[hit]))
    return out


def _find_hbond_contacts(
    symbols: list[str],
    pos: np.ndarray,
    cov_set: set[tuple[int, int]],
    lo: float,
    hi: float,
    ghost_start_index: int | None,
    periodic: tuple[np.ndarray, tuple[bool, bool, bool]] | None,
    min_angle_deg: float,
) -> list[tuple[int, int]]:
    """D-H...A hydrogen bonds; see :func:`find_dashed_contacts`."""
    n = len(pos)
    h_idx = [i for i in range(n) if symbols[i] == "H"]
    en_idx = [i for i in range(n) if symbols[i] in _HBOND_ELECTRONEGATIVE]
    if not h_idx or not en_idx:
        return []
    has_ghost = ghost_start_index is not None and 0 < ghost_start_index < n

    def _same_layer(a: int, b: int) -> bool:
        return not has_ghost or ((a < ghost_start_index) == (b < ghost_start_index))  # type: ignore[operator]

    cov_adj: dict[int, set[int]] = defaultdict(set)
    for a, b in cov_set:
        if a != b and 0 <= a < n and 0 <= b < n:
            cov_adj[a].add(b)
            cov_adj[b].add(a)

    dh_near = _neighbor_vectors(pos, h_idx, en_idx, _HBOND_DH_MAX_A, periodic)
    ha_near = _neighbor_vectors(pos, h_idx, en_idx, hi, None)
    cos_max = math.cos(math.radians(float(min_angle_deg))) + 1e-9
    pairs: set[tuple[int, int]] = set()
    for h in h_idx:
        cands = [(a, v) for a, v in ha_near[h] if _same_layer(h, a)]
        if not cands:
            continue
        donors = [
            (d, v)
            for d, v in dh_near[h]
            if _same_layer(h, d)
            and float(np.dot(v, v)) <= (_HBOND_DH_MAX_BY_ELEM.get(symbols[d], 1.25) ** 2 + 1e-9)
        ]
        near_d = {d for d, _ in donors}
        for d in cov_adj.get(h, ()):
            if d not in near_d and symbols[d] in _HBOND_ELECTRONEGATIVE and _same_layer(h, d):
                dv = (
                    minimum_image_vector(pos[h], pos[d], periodic[0], periodic[1])
                    if periodic is not None
                    else (pos[d] - pos[h])
                )
                if float(np.linalg.norm(dv)) > 1e-6:
                    donors.append((d, dv))
        if not donors:
            continue
        # 1,2 / 1,3 exclusion: A may not be a covalent parent of H nor bonded to one.
        parents = {d for d, _ in donors} | cov_adj.get(h, set())
        excluded = set(parents)
        for p in parents:
            excluded |= cov_adj.get(p, set())
        cands = [(a, v) for a, v in cands if a not in excluded]
        if not cands:
            continue
        v_ha = np.asarray([v for _, v in cands], dtype=np.float64)
        d_ha = np.linalg.norm(v_ha, axis=1)
        in_rng = (d_ha >= lo - 1e-6) & (d_ha <= hi + 1e-6)
        if not np.any(in_rng):
            continue
        v_hd = np.asarray([v for _, v in donors], dtype=np.float64)
        d_hd = np.linalg.norm(v_hd, axis=1)
        valid_hd = d_hd > 1e-6
        if not np.any(valid_hd):
            continue
        u_hd = v_hd[valid_hd] / d_hd[valid_hd][:, None]
        cos_dha = (v_ha[in_rng] / d_ha[in_rng][:, None]) @ u_hd.T  # cos(angle D-H...A) per (A, D)
        ok = np.min(cos_dha, axis=1) <= cos_max
        for a in np.asarray([a for a, _ in cands])[in_rng][ok].tolist():
            pairs.add((min(h, a), max(h, a)))
    return sorted(pairs)


def find_dashed_contacts(
    symbols: list[str],
    positions: Any,
    bond_i: Any = None,
    bond_j: Any = None,
    mode: str = "hbond",
    d_min: float = 1.55,
    d_max: float = 2.55,
    focal_indices: set[int] | None = None,
    ghost_start_index: int | None = None,
    *,
    cell: Any = None,
    pbc: Any = None,
    min_angle_deg: float = 120.0,
) -> list[tuple[int, int]]:
    """Detect H-bonds, interface contacts, or distance-ranged pairs using an O(N) spatial hash grid.

    ``mode="hbond"`` returns ``(i, j)`` H...A pairs (A in O/N/F/S/Cl) with ``d_min <= |H-A| <= d_max``
    that satisfy all of:

    * H has an electronegative donor D (O/N/F/S/Cl) within 1.25 A or covalently bonded via
      ``bond_i``/``bond_j``; with a periodic ``cell``/``pbc`` the D-H search uses minimum images, so
      molecules split across a cell face still count as donors.
    * A is not a covalent parent of H nor bonded to one (no 1,2 / 1,3 contacts such as the
      intramolecular C-H...O in methanol).
    * angle D-H...A >= ``min_angle_deg`` for at least one donor.

    Dashed pairs are drawn as the direct segment ``positions[i] -> positions[j]`` by every renderer,
    so the H...A distance is always measured on the stored (non-image) positions: an H-bond reached
    only through a lattice translation is not returned, which keeps cell-spanning lines out of the view.
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = min(len(symbols), len(pos))
    if n < 2:
        return []
    lo = max(0.2, min(float(d_min), float(d_max)))
    hi = max(lo, max(float(d_min), float(d_max)))
    cov_set: set[tuple[int, int]] = set()
    if bond_i is not None and bond_j is not None:
        for a, b in zip(bond_i, bond_j):
            ia, ib = int(a), int(b)
            cov_set.add((min(ia, ib), max(ia, ib)))

    if mode == "hbond":
        return _find_hbond_contacts(
            [str(s) for s in symbols[:n]],
            pos[:n],
            cov_set,
            lo,
            hi,
            ghost_start_index,
            _periodic_cell_or_none(cell, pbc),
            min_angle_deg,
        )

    focal = set(focal_indices or ())
    if mode == "interface" and not focal:
        return []

    cell_size = max(hi, 0.5)
    grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for idx in range(n):
        px, py, pz = float(pos[idx, 0]), float(pos[idx, 1]), float(pos[idx, 2])
        key = (
            math.floor(px / cell_size),
            math.floor(py / cell_size),
            math.floor(pz / cell_size),
        )
        grid[key].append(idx)

    pairs: list[tuple[int, int]] = []
    for (gx, gy, gz), bucket in grid.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    nbr = grid.get((gx + dx, gy + dy, gz + dz))
                    if not nbr:
                        continue
                    for i in bucket:
                        pi = pos[i]
                        for j in nbr:
                            if j <= i:
                                continue
                            if (i, j) in cov_set:
                                continue
                            if ghost_start_index is not None and 0 < ghost_start_index < n:
                                if (i < ghost_start_index) != (j < ghost_start_index):
                                    continue
                            if mode == "interface":
                                if (i in focal) == (j in focal):
                                    continue
                            dist = float(np.linalg.norm(pos[j] - pi))
                            if lo - 1e-6 <= dist <= hi + 1e-6:
                                pairs.append((i, j))
    pairs.sort()
    return pairs


def merge_ghost_structure(
    main_struct: dict[str, Any],
    ghost_struct: dict[str, Any],
    ghost_alpha: float = 0.24,
    ghost_scale: float = 0.72,
    ghost_tint: str = "#38BDF8",
    disp_threshold_a: float = 0.20,
) -> dict[str, Any]:
    """Overlay a ghost reference structure onto ``main_struct`` with displacement vectors."""
    main_syms = list(main_struct["symbols"])
    ghost_syms = list(ghost_struct["symbols"])
    main_pos = [list(map(float, p)) for p in main_struct["positions"]]
    ghost_pos = [list(map(float, p)) for p in ghost_struct["positions"]]
    n_main = len(main_syms)
    n_ghost = len(ghost_syms)

    raw_a = main_struct.get("alphas")
    main_alphas = [float(a) for a in raw_a] if isinstance(raw_a, list) and len(raw_a) == n_main else [1.0] * n_main
    raw_rs = main_struct.get("radius_scales")
    main_rs = [float(s) for s in raw_rs] if isinstance(raw_rs, list) and len(raw_rs) == n_main else [1.0] * n_main

    merged = dict(main_struct)
    merged["symbols"] = main_syms + ghost_syms
    merged["positions"] = main_pos + ghost_pos
    merged["alphas"] = main_alphas + [float(ghost_alpha)] * n_ghost
    merged["radius_scales"] = main_rs + [float(ghost_scale)] * n_ghost
    merged["ghost_start_index"] = n_main
    merged["ghost_tint"] = ghost_tint

    raw_cols = main_struct.get("colors")
    if isinstance(raw_cols, list) and len(raw_cols) == n_main:
        merged["colors"] = list(raw_cols) + [ghost_tint] * n_ghost
    raw_cb_cols = main_struct.get("color_by_colors")
    if isinstance(raw_cb_cols, list) and len(raw_cb_cols) == n_main:
        merged["color_by_colors"] = list(raw_cb_cols) + [None] * n_ghost
    raw_sls = main_struct.get("site_labels")
    if isinstance(raw_sls, list) and len(raw_sls) == n_main:
        merged["site_labels"] = [str(x) for x in raw_sls] + [""] * n_ghost
    raw_uids = main_struct.get("uids")
    if isinstance(raw_uids, list) and len(raw_uids) == n_main:
        base_uids = [int(u) for u in raw_uids]
        next_u = (max(base_uids) + 1) if base_uids else 0
        merged["uids"] = base_uids + list(range(next_u, next_u + n_ghost))
    raw_shifts = main_struct.get("image_shifts")
    if isinstance(raw_shifts, list) and len(raw_shifts) == n_main:
        merged["image_shifts"] = [list(s) for s in raw_shifts] + [[0, 0, 0] for _ in range(n_ghost)]
    raw_scalars = main_struct.get("scalars")
    if isinstance(raw_scalars, dict):
        padded_scalars: dict[str, list[Any]] = {}
        for sk, scol in raw_scalars.items():
            if isinstance(scol, list) and len(scol) == n_main:
                padded_scalars[str(sk)] = list(scol) + [None] * n_ghost
        if padded_scalars:
            merged["scalars"] = padded_scalars
    def _pad_ghost_vec_rows(raw_rows: Any, key_name: str) -> list[list[float | None]]:
        arr = coerce_vector_array_f64(raw_rows, n_main, key_name=key_name)
        out_rows: list[list[float | None]] = [
            [float(r[0]), float(r[1]), float(r[2])] if np.all(np.isfinite(r)) else [None, None, None]
            for r in arr
        ]
        out_rows.extend([0.0, 0.0, 0.0] for _ in range(n_ghost))
        return out_rows

    for top_vk in ("forces", "magmoms", "momenta", "displacement", "initial_magmoms"):
        raw_vk = main_struct.get(top_vk)
        if isinstance(raw_vk, list) and len(raw_vk) == n_main:
            merged[top_vk] = _pad_ghost_vec_rows(raw_vk, top_vk)
    raw_vecs = main_struct.get("vectors")
    if isinstance(raw_vecs, dict):
        merged_vecs: dict[str, Any] = {}
        for vk, v_list in raw_vecs.items():
            if isinstance(v_list, list) and len(v_list) == n_main:
                merged_vecs[vk] = _pad_ghost_vec_rows(v_list, str(vk))
        merged["vectors"] = merged_vecs

    disp_pairs: list[list[int]] = []
    if n_main == n_ghost and n_main > 0:
        mp = np.asarray(main_pos, dtype=np.float64)
        gp = np.asarray(ghost_pos, dtype=np.float64)
        for i in range(n_main):
            if float(np.linalg.norm(mp[i] - gp[i])) >= float(disp_threshold_a):
                disp_pairs.append([i, n_main + i])
    merged["dashed_bonds"] = disp_pairs
    return merged


_TRI_COMB_CACHE: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _convex_hull_3d_triangles(pts: np.ndarray) -> tuple[list[list[int]], list[list[int]]]:
    """Compute outward-oriented triangles and perimeter edges via batched NumPy plane checks."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    k = len(pts)
    if k < 4:
        return [], []
    center = np.mean(pts, axis=0)
    coplanar_groups: dict[frozenset[int], tuple[np.ndarray, list[int]]] = {}

    if k <= 24:
        cached = _TRI_COMB_CACHE.get(k)
        if cached is None:
            tri_arr = np.asarray(list(combinations(range(k), 3)), dtype=np.int32)
            cached = (tri_arr[:, 0], tri_arr[:, 1], tri_arr[:, 2])
            _TRI_COMB_CACHE[k] = cached
        ia, ib, ic = cached
        pa = pts[ia]
        normals = np.cross(pts[ib] - pa, pts[ic] - pa)
        norms = np.linalg.norm(normals, axis=1)
        valid_mask = norms >= 1e-6
        if np.any(valid_mask):
            u = normals[valid_mask] / norms[valid_mask, None]
            pa_v = pa[valid_mask]
            flip = np.einsum("ij,ij->i", u, pa_v - center) < 0.0
            u[flip] *= -1.0
            offsets = np.einsum("ij,ij->i", u, pa_v)
            dots = (u @ pts.T) - offsets[:, None]
            hull_idx = np.flatnonzero(np.all(dots <= 1e-3, axis=1))
            for hi in hull_idx:
                d_row = dots[hi]
                on_plane = np.flatnonzero(np.abs(d_row) <= 2e-3).tolist()
                if len(on_plane) >= 3:
                    coplanar_groups.setdefault(frozenset(on_plane), (u[hi], on_plane))
    else:
        for a in range(k):
            for b in range(a + 1, k):
                for c in range(b + 1, k):
                    n = np.cross(pts[b] - pts[a], pts[c] - pts[a])
                    nn = float(np.linalg.norm(n))
                    if nn < 1e-6:
                        continue
                    u_v = n / nn
                    if float(np.dot(u_v, pts[a] - center)) < 0.0:
                        u_v = -u_v
                    dots = (pts - pts[a]) @ u_v
                    if not bool(np.all(dots <= 1e-3)):
                        continue
                    on_plane = sorted(i for i in range(k) if abs(float(dots[i])) <= 2e-3)
                    if len(on_plane) >= 3:
                        coplanar_groups.setdefault(frozenset(on_plane), (u_v, on_plane))

    faces: list[list[int]] = []
    edges_set: set[tuple[int, int]] = set()
    for u, verts_idx in coplanar_groups.values():
        p_c = np.mean(pts[verts_idx], axis=0)
        ref = pts[verts_idx[0]] - p_c
        ref_n = float(np.linalg.norm(ref))
        if ref_n < 1e-6:
            continue
        e1 = ref / ref_n
        e2 = np.cross(u, e1)
        ordered = sorted(
            verts_idx,
            key=lambda vi: math.atan2(float(np.dot(pts[vi] - p_c, e2)), float(np.dot(pts[vi] - p_c, e1))),
        )
        for m in range(1, len(ordered) - 1):
            faces.append([int(ordered[0]), int(ordered[m]), int(ordered[m + 1])])
        for m in range(len(ordered)):
            u_e, v_e = int(ordered[m]), int(ordered[(m + 1) % len(ordered)])
            edges_set.add((min(u_e, v_e), max(u_e, v_e)))
    return faces, [[a, b] for a, b in sorted(edges_set)]


def find_coordination_polyhedra(
    symbols: list[str],
    positions: Any,
    style: dict[str, Any] | None = None,
    cutoff_a: float | None = None,
    alpha: float | None = None,
    cell_vecs: Any = None,
    pbc: Any = None,
    bond_rules: BondRules | None = None,
) -> list[dict[str, Any]]:
    """Build coordination polyhedra for non-Group-1/2 cations and style-configured centers.

    Unified ``bond_rules`` replace the single center-ligand ``cutoff`` with the shared per-pair window.
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = min(len(symbols), len(pos))
    if n < 5:
        return []
    style_dict = style or {}
    poly_cfg = style_dict.get("polyhedra", {})
    if not isinstance(poly_cfg, dict):
        poly_cfg = {}

    default_centers = (METAL_ELEMENTS - ALKALI_ALKALINE_METALS) | {"Si", "B", "P", "Ge", "As", "Sb"}
    raw_centers = poly_cfg.get("centers")
    poly_centers = {str(x) for x in raw_centers} if isinstance(raw_centers, (list, tuple, set)) else default_centers
    default_ligands = {"O", "F", "N", "Cl", "S", "Br", "I"}
    raw_ligands = poly_cfg.get("ligands")
    anions = {str(x) for x in raw_ligands} if isinstance(raw_ligands, (list, tuple, set)) else default_ligands

    eff_cutoff = float(cutoff_a) if cutoff_a is not None else float(poly_cfg.get("cutoff", 2.55))
    eff_alpha = float(alpha) if alpha is not None else float(poly_cfg.get("alpha", 0.36))
    min_verts = max(4, int(poly_cfg.get("min_vertices", 4)))
    max_verts = max(min_verts, int(poly_cfg.get("max_vertices", 12)))

    lig_idx = [i for i in range(n) if symbols[i] in anions]
    if not lig_idx:
        return []

    shifts = [np.zeros(3, dtype=np.float64)]
    if cell_vecs is not None:
        cv = np.asarray(cell_vecs, dtype=np.float64).reshape(3, 3)
        if abs(float(np.linalg.det(cv))) > 1e-6:
            pbc_flags = [True, True, True] if pbc is None else [bool(p) for p in pbc]
            ranges = [(-1, 0, 1) if flag else (0,) for flag in pbc_flags[:3]]
            shifts = [
                da * cv[0] + db * cv[1] + dc * cv[2]
                for da in ranges[0]
                for db in ranges[1]
                for dc in ranges[2]
            ]

    lig_pos = pos[lig_idx]
    all_lig_pts = np.vstack([lig_pos + s for s in shifts])
    if len(all_lig_pts) < min_verts:
        return []

    center_indices = [i for i in range(n) if symbols[i] in poly_centers]
    if not center_indices:
        return []

    # Customized rules: per (center, ligand) element window instead of one global cutoff
    pair_windows: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if bond_rules is not None and bond_rules.is_customized:
        all_lig_syms = [str(symbols[k]) for k in lig_idx] * len(shifts)
        lig_elems = sorted(set(all_lig_syms))
        lig_el_id = np.asarray([lig_elems.index(s) for s in all_lig_syms], dtype=np.int32)
        has_anions = any(str(el) in ANIONS for el in symbols)
        pair_windows = {}
        for c_sym in sorted({str(symbols[i]) for i in center_indices}):
            rng = [bond_rules.pair_range(c_sym, le, has_anions=has_anions) for le in lig_elems]
            lo_e = np.asarray([r[0] for r in rng], dtype=np.float64)
            hi_e = np.asarray([r[1] for r in rng], dtype=np.float64)
            pair_windows[c_sym] = (lo_e[lig_el_id], hi_e[lig_el_id])
        eff_cutoff = max(float(np.max(w[1])) for w in pair_windows.values())

    cell_size = max(eff_cutoff, 0.5)

    tree_lists: list[list[int]] | None = None
    if np.all(np.isfinite(all_lig_pts)) and np.all(np.isfinite(pos[center_indices])):
        try:
            from scipy.spatial import cKDTree

            tree_lists = cKDTree(all_lig_pts).query_ball_point(pos[center_indices], r=eff_cutoff + 1e-6)
        except ImportError:
            tree_lists = None

    lig_grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    if tree_lists is None:
        for li, pt in enumerate(all_lig_pts):
            gkey = (
                math.floor(float(pt[0]) / cell_size),
                math.floor(float(pt[1]) / cell_size),
                math.floor(float(pt[2]) / cell_size),
            )
            lig_grid[gkey].append(li)

    poly_col_map = poly_cfg.get("colors", {}) if isinstance(poly_cfg.get("colors"), dict) else {}
    out: list[dict[str, Any]] = []
    for c_pos_idx, i in enumerate(center_indices):
        sym = symbols[i]
        pi = pos[i]
        if tree_lists is not None:
            nbr_indices = tree_lists[c_pos_idx]
        else:
            gx = math.floor(float(pi[0]) / cell_size)
            gy = math.floor(float(pi[1]) / cell_size)
            gz = math.floor(float(pi[2]) / cell_size)
            nbr_indices = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        bucket = lig_grid.get((gx + dx, gy + dy, gz + dz))
                        if bucket:
                            nbr_indices.extend(bucket)
        if len(nbr_indices) < min_verts:
            continue
        nbr_arr = np.asarray(nbr_indices, dtype=np.int32)
        nbr_pts = all_lig_pts[nbr_arr]
        dists = np.linalg.norm(nbr_pts - pi, axis=1)
        if pair_windows is not None:
            lo_c, hi_c = pair_windows[sym]
            cand_mask = np.flatnonzero((dists >= np.maximum(0.4, lo_c[nbr_arr])) & (dists <= hi_c[nbr_arr]))
        else:
            cand_mask = np.flatnonzero((dists >= 0.4) & (dists <= eff_cutoff))
        if len(cand_mask) < min_verts:
            continue
        order = cand_mask[np.argsort(dists[cand_mask])]
        uniq_pts: list[np.ndarray] = []
        seen_keys: set[tuple[int, int, int]] = set()
        for ci in order:
            pt = nbr_pts[ci]
            k = (int(round(float(pt[0]) * 1000)), int(round(float(pt[1]) * 1000)), int(round(float(pt[2]) * 1000)))
            if k not in seen_keys:
                seen_keys.add(k)
                uniq_pts.append(pt)
                if len(uniq_pts) >= max_verts:
                    break
        if not (min_verts <= len(uniq_pts) <= max_verts):
            continue
        v_pts = np.asarray(uniq_pts, dtype=np.float64)
        faces, edges = _convex_hull_3d_triangles(v_pts)
        if not faces:
            continue
        p_color = str(
            poly_col_map.get(sym)
            or poly_cfg.get("color")
            or resolve_element_color(sym, style_dict)
        )
        entry: dict[str, Any] = {
            "center": i,
            "center_pos": [float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2])],
            "symbol": sym,
            "color": p_color,
            "alpha": float(eff_alpha),
            "vertices": [[float(x), float(y), float(z)] for x, y, z in v_pts],
            "faces": faces,
            "edges": edges,
        }
        for k_opt in (
            "roughness",
            "coat_weight",
            "coat_roughness",
            "ior",
            "specular",
            "metallic",
            "edge_radius",
            "edge_color",
            "edge_metallic",
            "edge_roughness",
            "show_center_bonds",
            "center_bond_radius",
            "bevel_width",
            "inset_scale",
        ):
            if k_opt in poly_cfg:
                entry[k_opt] = poly_cfg[k_opt]
        out.append(entry)
    return out


def compute_slice_mask(
    positions: Any,
    mode: str = "none",
    depth_fraction: float = 0.5,
    quat: Quat = (1.0, 0.0, 0.0, 0.0),
    cell_vecs: Any = None,
    origin: Any = None,
) -> list[bool]:
    """Compute per-atom visibility mask for cross-section / cutaway planes (fractional on tilted cells)."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = len(pos)
    if n == 0 or mode == "none":
        return [True] * n
    frac = max(0.05, min(1.0, float(depth_fraction)))
    if frac >= 0.999:
        return [True] * n
    axis_map = {"x": 0, "a": 0, "y": 1, "b": 1, "z": 2, "c": 2}
    if mode in axis_map:
        axis_idx = axis_map[mode]
        used_frac = False
        if cell_vecs is not None:
            cv = np.asarray(cell_vecs, dtype=np.float64).reshape(3, 3)
            if abs(float(np.linalg.det(cv))) > 1e-6:
                orig = np.zeros(3, dtype=np.float64) if origin is None else np.asarray(origin, dtype=np.float64)
                vals = ((pos - orig) @ np.linalg.inv(cv))[:, axis_idx]
                used_frac = True
        if not used_frac:
            vals = pos[:, axis_idx]
    elif mode == "camera":
        _, _, back = quat_to_axes(quat)
        vals = (pos - np.mean(pos, axis=0)) @ back
    else:
        return [True] * n

    s_min, s_max = float(np.min(vals)), float(np.max(vals))
    if s_max - s_min < 1e-6:
        return [True] * n
    thr = s_min + frac * (s_max - s_min)
    return [bool(v <= thr + 1e-6) for v in vals]
