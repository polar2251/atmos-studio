"""Hardware-accelerated OpenGL 3.3 instanced 3D viewport with Qt HUD & Blender preview overlay."""

from __future__ import annotations

from collections import deque
import ctypes
import math
import os
import sys
import time
from typing import Any
import weakref

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFont,
    QFontMetrics,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QSurfaceFormat,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QWidget

from atmos_studio.core.edit_tools import DRAG_EPSILON_A, axis_drag_distance, format_delta_readout, hit_test_gizmo
from atmos_studio.core.isosurface import (
    DEFAULT_ISO_ALPHA,
    DEFAULT_ISO_NEG_COLOR,
    DEFAULT_ISO_POS_COLOR,
    compute_two_sided_layer_alpha,
)
from atmos_studio.core.vectors import compute_vector_arrows_spec
from atmos_studio.finishes import DEFAULT_FINISH, normalize_finish_key, resolve_finish_spec, shader_mode_id
from atmos_studio.viewport3d import (
    SPHERE_FINISH_COLS,
    SPHERE_FINISH_KEYS,
    ViewportScene,
    atom_label,
    choose_scale_bar_angstrom,
    collect_legend_entries,
    compute_annotation_arc_points,
    compute_annotation_visual,
    is_tilted_cell,
    normalize_overlay_pos,
    quat_to_axes,
)

from .theme import PALETTE

try:
    import OpenGL

    OpenGL.ERROR_CHECKING = False
    OpenGL.CONTEXT_CHECKING = False
    from OpenGL import GL as gl
    from OpenGL.error import Error as _GLError

    _HAS_PYOPENGL = True
    _GL_TEARDOWN_ERRORS: tuple[type[BaseException], ...] = (RuntimeError, _GLError)
except (ImportError, OSError, RuntimeError):
    gl = None  # type: ignore[assignment]
    _HAS_PYOPENGL = False
    _GL_TEARDOWN_ERRORS = (RuntimeError,)


def is_headless_qpa() -> bool:
    """Return True when Qt runs under an offscreen, minimal, or headless QPA plugin."""
    app = QGuiApplication.instance()
    plat = str(QGuiApplication.platformName() or "").strip().lower() if app is not None else ""
    if not plat:
        plat = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    return plat in ("offscreen", "minimal", "headless")


def _hex_to_rgb01(hex_col: str) -> tuple[float, float, float]:
    s = str(hex_col).strip().lstrip("#")
    if len(s) != 6:
        return (0.75, 0.78, 0.82)
    try:
        return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
    except ValueError:
        return (0.75, 0.78, 0.82)


def _scene_atom_rgb_f32(scene: ViewportScene) -> np.ndarray:
    n = len(scene.positions)
    rgb_cached = getattr(scene, "atom_rgb_f32", None)
    if isinstance(rgb_cached, np.ndarray) and rgb_cached.shape == (n, 3):
        if rgb_cached.dtype == np.float32:
            return rgb_cached
        return np.asarray(rgb_cached, dtype=np.float32)
    cols = getattr(scene, "colors", ())
    if n == 0 or len(cols) != n:
        return np.empty((0, 3), dtype=np.float32)
    u_cols = list(dict.fromkeys(cols))
    if len(u_cols) == 1:
        return np.broadcast_to(np.asarray(_hex_to_rgb01(u_cols[0]), dtype=np.float32), (n, 3)).copy()
    lut_rgb = {hx: _hex_to_rgb01(hx) for hx in u_cols}
    return np.asarray([lut_rgb[hx] for hx in cols], dtype=np.float32)


def pack_sphere_instances(scene: ViewportScene, material_finish: str = DEFAULT_FINISH) -> np.ndarray:
    """Per-atom sphere instance rows, ``(n, SPHERE_INSTANCE_FLOATS)`` float32.

    Columns: center 0-2, radius 3, rgb 4-6, alpha 7, metallic 8, roughness 9, selected 10,
    outline 11, coat_weight 12, coat_roughness 13, subsurface_weight 14, ao_factor 15, shader mode
    id 16. Missing per-atom material arrays fall back to ``material_finish`` (a pairing finish then
    uses its non-metal half).
    """
    n = len(scene.positions)
    fin_spec = resolve_finish_spec(normalize_finish_key(material_finish) or DEFAULT_FINISH, is_metal=False)
    fin = fin_spec.params
    arr = np.zeros((n, SPHERE_INSTANCE_FLOATS), dtype=np.float32)
    arr[:, 0:3] = scene.positions.astype(np.float32)
    arr[:, 3] = scene.radii.astype(np.float32)
    arr[:, 4:7] = _scene_atom_rgb_f32(scene)
    arr[:, 7] = (
        np.asarray(scene.atom_alphas, dtype=np.float32) if len(scene.atom_alphas) == n else np.ones(n, dtype=np.float32)
    )
    if scene.atom_metallics is not None and len(scene.atom_metallics) == n:
        arr[:, 8] = np.asarray(scene.atom_metallics, dtype=np.float32)
    else:
        arr[:, 8] = fin["metallic"]
    if scene.atom_roughnesses is not None and len(scene.atom_roughnesses) == n:
        arr[:, 9] = np.asarray(scene.atom_roughnesses, dtype=np.float32)
    else:
        arr[:, 9] = fin["roughness"]
    if scene.atom_finish_params is not None and np.shape(scene.atom_finish_params) == (n, SPHERE_FINISH_COLS):
        arr[:, 12:17] = np.asarray(scene.atom_finish_params, dtype=np.float32)
    else:
        arr[:, 12:17] = [*(fin[k] for k in SPHERE_FINISH_KEYS), float(shader_mode_id(fin_spec.shader_mode))]
    if scene.show_selection_highlight and scene.selected_atoms:
        sel_idx = [i for i in scene.selected_atoms if 0 <= i < n]
        if sel_idx:
            arr[sel_idx, 10] = 1.0
    out_keys = scene._outline_symbols
    dark_keys = scene._dark_outline_symbols if scene.dark_backdrop else set()
    if out_keys or dark_keys:
        skeys = scene._sprite_keys if len(scene._sprite_keys) == n else scene.symbols
        arr[:, 11] = np.fromiter(((k in out_keys or k in dark_keys) for k in skeys), dtype=np.float32, count=n)
    return arr


def _append_cone_tris(
    poly_verts: list[list[float]],
    base_pt: np.ndarray,
    tip_pt: np.ndarray,
    radius: float,
    rgb: tuple[float, float, float],
    alpha: float = 1.0,
    sides: int = 8,
) -> None:
    """Append faceted 3D cone triangles from ``base_pt`` to ``tip_pt`` into ``poly_verts``."""
    axis = np.asarray(tip_pt, dtype=np.float64) - np.asarray(base_pt, dtype=np.float64)
    length = float(np.linalg.norm(axis))
    if length < 1e-6 or radius <= 1e-6:
        return
    d = axis / length
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(d[0]) < 0.8 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(d, ref)
    u /= max(1e-8, float(np.linalg.norm(u)))
    v = np.cross(d, u)
    rr, gg, bb = float(rgb[0]), float(rgb[1]), float(rgb[2])
    aa = float(alpha)
    bx, by, bz = float(base_pt[0]), float(base_pt[1]), float(base_pt[2])
    tx, ty, tz = float(tip_pt[0]), float(tip_pt[1]), float(tip_pt[2])
    ring: list[tuple[float, float, float]] = []
    for k in range(sides):
        ang = 2.0 * math.pi * k / sides
        ca, sa = math.cos(ang), math.sin(ang)
        pt = base_pt + radius * (ca * u + sa * v)
        ring.append((float(pt[0]), float(pt[1]), float(pt[2])))
    tip = (tx, ty, tz)
    for k in range(sides):
        p0 = ring[k]
        p1 = ring[(k + 1) % sides]
        e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
        e2x, e2y, e2z = tip[0] - p0[0], tip[1] - p0[1], tip[2] - p0[2]
        nx = e1y * e2z - e1z * e2y
        ny = e1z * e2x - e1x * e2z
        nz = e1x * e2y - e1y * e2x
        n_len = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
        nx, ny, nz = nx / n_len, ny / n_len, nz / n_len
        for vx, vy, vz in (p0, p1, tip):
            poly_verts.append([vx, vy, vz, nx, ny, nz, rr, gg, bb, aa])
    # Base cap
    bnx, bny, bnz = -float(d[0]), -float(d[1]), -float(d[2])
    base_c = (bx, by, bz)
    for k in range(sides):
        p0 = ring[(k + 1) % sides]
        p1 = ring[k]
        for vx, vy, vz in (base_c, p0, p1):
            poly_verts.append([vx, vy, vz, bnx, bny, bnz, rr, gg, bb, aa])


# Left-button pointer tools (switched from the left ToolRail or V / M / G / B keys).
VIEWPORT_TOOLS: tuple[str, ...] = ("select", "measure", "move", "build")
# Pointer press shorter than this (in px) counts as a click rather than a drag.
CLICK_DRAG_THRESHOLD_PX = 4.0
# Move gizmo: on-screen arm length, grab tolerance, and muted axis colors (crimson, sage, slate blue).
GIZMO_ARM_PX = 62.0
GIZMO_HIT_TOLERANCE_PX = 7.0
GIZMO_AXIS_COLORS: tuple[str, str, str] = ("#C46A6E", "#86AD7C", "#6F8FC4")
# Fixed-atom markers are skipped above this many displayed atoms to keep the HUD cheap.
FIXED_MARKER_LIMIT = 4000
# Sphere instance layout: center(3) radius(1) rgba(4) metallic/roughness/selected/outline(4) iFinish(4)
# iShaderMode(1).
SPHERE_INSTANCE_FLOATS = 17


VIEWPORT_QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "Low": {
        "mesh_segments": 8,
        "enable_multisample": False,
        "enable_dof": False,
        "dof_scale": 0.5,
        "drag_lod_atom_threshold": 2000,
        "drag_lod_bond_threshold": 5000,
        "sort_dot_idle": 0.996,
        "sort_dot_drag": 0.960,
        "iso_defer_tri_threshold": 30000,
        "preview_long_edge": 720,
        "preview_samples": 8,
        "preview_dof_samples": 8,
        "preview_max_bounces": 2,
        "preview_diffuse_bounces": 1,
        "preview_glossy_bounces": 1,
        "preview_transmission_bounces": 1,
        "preview_transparent_bounces": 4,
        "preview_translucent_bounces": 8,
        "preview_adaptive_threshold": 0.12,
        "preview_denoising_prefilter": "NONE",
        "use_two_stage": False,
        "stage1_long_edge": 480,
        "stage1_samples": 8,
    },
    "Medium": {
        "mesh_segments": 16,
        "enable_multisample": True,
        "enable_dof": True,
        "dof_scale": 0.75,
        "drag_lod_atom_threshold": 10000,
        "drag_lod_bond_threshold": 25000,
        "sort_dot_idle": 0.999,
        "sort_dot_drag": 0.985,
        "iso_defer_tri_threshold": 100000,
        "preview_long_edge": 800,
        "preview_samples": 8,
        "preview_dof_samples": 10,
        "preview_max_bounces": 2,
        "preview_diffuse_bounces": 1,
        "preview_glossy_bounces": 1,
        "preview_transmission_bounces": 2,
        "preview_transparent_bounces": 6,
        "preview_translucent_bounces": 12,
        "preview_adaptive_threshold": 0.06,
        "preview_denoising_prefilter": "FAST",
        "use_two_stage": False,
        "stage1_long_edge": 512,
        "stage1_samples": 8,
    },
    "High": {
        "mesh_segments": 32,
        "enable_multisample": True,
        "enable_dof": True,
        "dof_scale": 1.0,
        "drag_lod_atom_threshold": 20000,
        "drag_lod_bond_threshold": 50000,
        "sort_dot_idle": 0.9998,
        "sort_dot_drag": 0.990,
        "iso_defer_tri_threshold": 150000,
        "preview_long_edge": 1024,
        "preview_samples": 12,
        "preview_dof_samples": 20,
        "preview_max_bounces": 4,
        "preview_diffuse_bounces": 2,
        "preview_glossy_bounces": 2,
        "preview_transmission_bounces": 4,
        "preview_transparent_bounces": 8,
        "preview_translucent_bounces": 16,
        "preview_adaptive_threshold": 0.03,
        "preview_denoising_prefilter": "FAST",
        "use_two_stage": False,
        "stage1_long_edge": 640,
        "stage1_samples": 8,
    },
}


def normalize_viewport_quality(quality: Any) -> str:
    """Normalize viewport quality preset name to ``'Low'``, ``'Medium'``, or ``'High'``."""
    raw = str(quality or "").strip().lower()
    if raw.startswith("low"):
        return "Low"
    if raw.startswith("high"):
        return "High"
    return "Medium"


def _build_unit_cylinder_mesh_f32(segments: int = 16) -> np.ndarray:
    """Build capped unit cylinder along Z in [-0.5, +0.5], radius 1.0, layout (x,y,z,nx,ny,nz)."""
    verts: list[list[float]] = []
    for k in range(segments):
        a0 = 2.0 * math.pi * k / segments
        a1 = 2.0 * math.pi * ((k + 1) % segments) / segments
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        b0 = (c0, s0, -0.5)
        b1 = (c1, s1, -0.5)
        t0 = (c0, s0, 0.5)
        t1 = (c1, s1, 0.5)
        n0 = (c0, s0, 0.0)
        n1 = (c1, s1, 0.0)
        for p, n in ((b0, n0), (b1, n1), (t1, n1), (b0, n0), (t1, n1), (t0, n0)):
            verts.append([p[0], p[1], p[2], n[0], n[1], n[2]])
        # Top cap (+Z)
        for p in ((0.0, 0.0, 0.5), t0, t1):
            verts.append([p[0], p[1], p[2], 0.0, 0.0, 1.0])
        # Bottom cap (-Z)
        for p in ((0.0, 0.0, -0.5), b1, b0):
            verts.append([p[0], p[1], p[2], 0.0, 0.0, -1.0])
    return np.asarray(verts, dtype=np.float32)


def _build_unit_cone_mesh_f32(segments: int = 16) -> np.ndarray:
    """Build capped unit cone along Z in [-0.5, +0.5], base r=1 at -0.5, tip at +0.5."""
    inv_rt2 = 1.0 / math.sqrt(2.0)
    verts: list[list[float]] = []
    tip = (0.0, 0.0, 0.5)
    for k in range(segments):
        a0 = 2.0 * math.pi * k / segments
        a1 = 2.0 * math.pi * ((k + 1) % segments) / segments
        am = 2.0 * math.pi * (k + 0.5) / segments
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        cm, sm = math.cos(am), math.sin(am)
        p0 = (c0, s0, -0.5)
        p1 = (c1, s1, -0.5)
        n0 = (c0 * inv_rt2, s0 * inv_rt2, inv_rt2)
        n1 = (c1 * inv_rt2, s1 * inv_rt2, inv_rt2)
        nm = (cm * inv_rt2, sm * inv_rt2, inv_rt2)
        for p, n in ((p0, n0), (p1, n1), (tip, nm)):
            verts.append([p[0], p[1], p[2], n[0], n[1], n[2]])
        # Base cap (-Z)
        for p in ((0.0, 0.0, -0.5), p1, p0):
            verts.append([p[0], p[1], p[2], 0.0, 0.0, -1.0])
    return np.asarray(verts, dtype=np.float32)


def pil_to_qpixmap(pil_img: Any) -> QPixmap:
    """Convert an RGBA/RGB ``PIL.Image`` into a ``QPixmap`` without copying temp files."""
    if pil_img is None:
        return QPixmap()
    rgba = pil_img if getattr(pil_img, "mode", None) == "RGBA" else pil_img.convert("RGBA")
    data = rgba.tobytes("raw", "RGBA")
    qimg = QImage(data, rgba.width, rgba.height, rgba.width * 4, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg)


def _depth_sort_indices(centers: np.ndarray, target: np.ndarray, back: np.ndarray) -> np.ndarray:
    z_order = (np.asarray(centers, dtype=np.float64) - np.asarray(target, dtype=np.float64)) @ np.asarray(back, dtype=np.float64)
    return np.argsort(z_order)


def sort_translucent_by_depth(
    arr: np.ndarray,
    centers: np.ndarray,
    target: np.ndarray,
    back: np.ndarray,
) -> np.ndarray:
    """Sort translucent instance/primitive rows back-to-front along view vector ``back``."""
    if len(arr) <= 1:
        return np.ascontiguousarray(arr, dtype=np.float32)
    return np.ascontiguousarray(arr[_depth_sort_indices(centers, target, back)], dtype=np.float32)


def _compute_sphere_bent_ao(
    positions: np.ndarray,
    radii: np.ndarray,
    max_atoms: int = 4000,
) -> np.ndarray:
    """Fast analytical neighbor bent-normal & sky-visibility AO, shape ``(N, 4)`` float32.

    Columns 0-2 hold the unit open-sky direction in world space (zero when isotropic); column 3
    holds sky visibility in ``[0.36, 1.0]``. Single/isolated atoms and clouds above ``max_atoms``
    return ``(0, 0, 0, 1)``.
    """
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n = len(pos)
    out = np.zeros((n, 4), dtype=np.float32)
    out[:, 3] = 1.0
    if n <= 1 or n > max_atoms:
        return out
    rad = np.asarray(radii, dtype=np.float64).reshape(-1)
    if len(rad) != n:
        rad = np.full(n, 1.0, dtype=np.float64)
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(rad))):
        return out
    med_r = float(np.median(rad)) if n > 0 else 1.0
    cutoff = float(np.clip(3.2 * med_r, 2.8, 5.5))
    inv_cut = 1.0 / cutoff

    i_idx: np.ndarray
    j_idx: np.ndarray
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        cKDTree = None
    if cKDTree is not None:
        pairs = cKDTree(pos).query_pairs(r=cutoff, output_type="ndarray")
        if len(pairs) == 0:
            return out
        i_idx = np.concatenate((pairs[:, 0], pairs[:, 1]))
        j_idx = np.concatenate((pairs[:, 1], pairs[:, 0]))
    else:
        # Spatial cell-hash fallback (no scipy dependency required)
        p_min = np.min(pos, axis=0)
        cell_coords = np.floor((pos - p_min) * inv_cut).astype(np.int64)
        buckets: dict[tuple[int, int, int], list[int]] = {}
        for k in range(n):
            key = (int(cell_coords[k, 0]), int(cell_coords[k, 1]), int(cell_coords[k, 2]))
            buckets.setdefault(key, []).append(k)
        ii_list: list[int] = []
        jj_list: list[int] = []
        cut2 = cutoff * cutoff
        for (gx, gy, gz), bucket in buckets.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nbr = buckets.get((gx + dx, gy + dy, gz + dz))
                        if not nbr:
                            continue
                        for a in bucket:
                            pa = pos[a]
                            for b in nbr:
                                if b == a:
                                    continue
                                dvec = pos[b] - pa
                                if float(dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]) <= cut2:
                                    ii_list.append(a)
                                    jj_list.append(b)
        if not ii_list:
            return out
        i_idx = np.asarray(ii_list, dtype=np.int64)
        j_idx = np.asarray(jj_list, dtype=np.int64)

    diff = pos[j_idx] - pos[i_idx]
    dist = np.linalg.norm(diff, axis=1)
    valid = dist > 1e-4
    if not np.any(valid):
        return out
    i_idx = i_idx[valid]
    j_idx = j_idx[valid]
    diff = diff[valid]
    dist = dist[valid]

    t = np.clip(dist * inv_cut, 0.0, 1.0)
    falloff = (1.0 - t) * (1.0 - t)
    rj = rad[j_idx]
    w_ij = np.clip((rj / dist) ** 2 * 0.45, 0.0, 0.55) * falloff
    dir_ij = diff / dist[:, None]

    occ = np.zeros(n, dtype=np.float64)
    block = np.zeros((n, 3), dtype=np.float64)
    np.add.at(occ, i_idx, w_ij)
    np.add.at(block, i_idx, dir_ij * w_ij[:, None])

    sky_vis = np.clip(np.exp(-0.55 * occ), 0.36, 1.0)
    open_dir = -block
    open_len = np.linalg.norm(open_dir, axis=1)
    nz_mask = open_len > 1e-4
    bent = np.zeros((n, 3), dtype=np.float64)
    bent[nz_mask] = open_dir[nz_mask] / open_len[nz_mask, None]

    out[:, 0:3] = bent.astype(np.float32)
    out[:, 3] = sky_vis.astype(np.float32)
    return out


_SPHERE_VERT = """
#version 330 core
layout(location = 0) in vec3 iCenter;
layout(location = 1) in float iRadius;
layout(location = 2) in vec4 iColorAlpha;
layout(location = 3) in vec4 iMatParams; // x=metallic, y=roughness, z=selected, w=outlineHint
layout(location = 4) in vec4 iFinish;    // x=coat_weight, y=coat_roughness, z=subsurface_weight, w=ao_factor
layout(location = 5) in float iShaderMode; // finishes.SHADER_MODES id (0 = standard)
layout(location = 6) in vec4 iBentAo;    // xyz=unit open-sky dir (world), w=sky_vis [0.36..1.0]

uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uPxPerA;
uniform vec2 uHalfCanvasPx;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform vec3 uCamPos;
uniform float uPerspFocalPx;
uniform float uPerspNear;

out vec2 vQuad;
out vec2 vRayXY;
out vec4 vColorAlpha;
out vec4 vMatParams;
out vec4 vFinish;
flat out int vShaderMode;
out vec4 vBentAo;
out float vNdcZCenter;
out float vNdcZRadius;
out float vDiamPx;
out vec3 vWorldCenter;
out float vWorldRadius;
flat out vec3 vCamCenter;
flat out float vZcCenter;

vec4 _sphereProjBounds(vec3 C, float R) {
    float R2 = R * R;
    float z2 = C.z * C.z;
    float denom = max(1e-6, z2 - R2);
    float dx = R * sqrt(max(0.0, C.x * C.x + denom));
    float dy = R * sqrt(max(0.0, C.y * C.y + denom));
    float cxz = C.x * C.z;
    float cyz = C.y * C.z;
    return vec4((cxz - dx) / denom, (cxz + dx) / denom, (cyz - dy) / denom, (cyz + dy) / denom);
}

void main() {
    vec2 corners[4] = vec2[4](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );
    vShaderMode = int(iShaderMode + 0.5);
    vec2 corner = corners[gl_VertexID] * 1.10;
    vec3 rel = iCenter - uTarget;
    float zc = dot(rel, uCamBack);
    float ndcZ = clamp(-zc / max(1.0, uZHalfRange), -0.92, 0.92);
    float ndcZRad = clamp(iRadius / max(1.0, uZHalfRange), 0.0002, 0.25);

    if (uIsPersp > 0.5) {
        vec3 relCam = iCenter - uCamPos;
        vec3 camC = vec3(dot(relCam, uCamRight), dot(relCam, uCamUp), -dot(relCam, uCamBack));
        float rBound = (iMatParams.z > 0.5) ? (iRadius * 1.12) : iRadius;
        if (camC.z + rBound <= uPerspNear) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            vQuad = vec2(2.0);
            vRayXY = vec2(0.0);
            vColorAlpha = iColorAlpha;
            vMatParams = iMatParams;
            vFinish = iFinish;
            vBentAo = iBentAo;
            vNdcZCenter = 1.0;
            vNdcZRadius = 0.0;
            vDiamPx = 0.0;
            vWorldCenter = iCenter;
            vWorldRadius = iRadius;
            vCamCenter = camC;
            vZcCenter = zc;
            return;
        }
        vec2 u01 = corners[gl_VertexID] * 0.5 + 0.5;
        float maxPxX = uHalfCanvasPx.x * 1.05;
        float maxPxY = uHalfCanvasPx.y * 1.05;
        float sx;
        float sy;
        if (camC.z > rBound * 1.001) {
            vec4 b = _sphereProjBounds(camC, rBound);
            float pxMin = clamp(b.x * uPerspFocalPx - 2.0, -maxPxX, maxPxX);
            float pxMax = clamp(b.y * uPerspFocalPx + 2.0, -maxPxX, maxPxX);
            float pyMin = clamp(b.z * uPerspFocalPx - 2.0, -maxPxY, maxPxY);
            float pyMax = clamp(b.w * uPerspFocalPx + 2.0, -maxPxY, maxPxY);
            sx = mix(pxMin, pxMax, u01.x);
            sy = mix(pyMin, pyMax, u01.y);
            vDiamPx = max(pxMax - pxMin, pyMax - pyMin);
        } else {
            sx = corners[gl_VertexID].x * maxPxX;
            sy = corners[gl_VertexID].y * maxPxY;
            vDiamPx = 2.0 * max(maxPxX, maxPxY);
        }
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ, 1.0);
        vQuad = corner;
        vRayXY = vec2(sx / max(1.0, uPerspFocalPx), sy / max(1.0, uPerspFocalPx));
        vColorAlpha = iColorAlpha;
        vMatParams = iMatParams;
        vFinish = iFinish;
        vBentAo = iBentAo;
        vNdcZCenter = ndcZ;
        vNdcZRadius = ndcZRad;
        vWorldCenter = iCenter;
        vWorldRadius = iRadius;
        vCamCenter = camC;
        vZcCenter = zc;
        return;
    }

    float sx = dot(rel, uCamRight) * uPxPerA;
    float sy = dot(rel, uCamUp) * uPxPerA;
    float rPx = max(0.5, iRadius * uPxPerA);

    vec2 ndcCenter = vec2(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y);
    vec2 ndcRad = vec2(rPx / uHalfCanvasPx.x, rPx / uHalfCanvasPx.y);

    gl_Position = vec4(ndcCenter + corner * ndcRad, ndcZ, 1.0);
    vQuad = corner;
    vRayXY = vec2(0.0);
    vColorAlpha = iColorAlpha;
    vMatParams = iMatParams;
    vFinish = iFinish;
    vBentAo = iBentAo;
    vNdcZCenter = ndcZ;
    vNdcZRadius = ndcZRad;
    vDiamPx = 2.0 * rPx;
    vWorldCenter = iCenter;
    vWorldRadius = iRadius;
    vCamCenter = vec3(0.0);
    vZcCenter = zc;
}
"""

_SPHERE_FRAG = """
#version 330 core
in vec2 vQuad;
in vec2 vRayXY;
in vec4 vColorAlpha;
in vec4 vMatParams;
in vec4 vFinish;
flat in int vShaderMode;
in vec4 vBentAo;
in float vNdcZCenter;
in float vNdcZRadius;
in float vDiamPx;
in vec3 vWorldCenter;
in float vWorldRadius;
flat in vec3 vCamCenter;
flat in float vZcCenter;

uniform float uDarkBackdrop;
uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform vec3 uCamPos;
uniform float uPerspNear;
uniform float uFogStrength;
uniform vec3 uFogColor;
uniform float uFogRadius;
uniform int uNumLights;
uniform vec4 uLightPosInt[16];
uniform vec3 uLightCol[16];
uniform vec3 uKeyLightDir;
uniform int uWboitPass;

layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 FragReveal;

void _emitWboit(vec3 col, float alpha, float fragD) {
    if (uWboitPass == 0) {
        FragColor = vec4(col, alpha);
        FragReveal = vec4(0.0);
        return;
    }
    float depthW = clamp(1.0 - fragD, 0.05, 1.0);
    float w = clamp(alpha * max(1e-2, 300.0 * depthW * depthW * depthW), 1e-2, 1e3);
    vec4 accum = vec4(col * (alpha * w), alpha * w);
    if (uWboitPass == 1) {
        FragColor = accum;
        FragReveal = vec4(alpha);
    } else if (uWboitPass == 2) {
        FragColor = accum;
        FragReveal = vec4(0.0);
    } else {
        FragColor = vec4(alpha);
        FragReveal = vec4(0.0);
    }
}

// Procedural noise for the Clay / Brushed finishes (finishes._hash13 / _value_noise mirror these).
float _hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.zyx + 31.32);
    return fract((p.x + p.y) * p.z);
}

float _vnoise(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float x00 = mix(_hash13(i), _hash13(i + vec3(1.0, 0.0, 0.0)), u.x);
    float x10 = mix(_hash13(i + vec3(0.0, 1.0, 0.0)), _hash13(i + vec3(1.0, 1.0, 0.0)), u.x);
    float x01 = mix(_hash13(i + vec3(0.0, 0.0, 1.0)), _hash13(i + vec3(1.0, 0.0, 1.0)), u.x);
    float x11 = mix(_hash13(i + vec3(0.0, 1.0, 1.0)), _hash13(i + vec3(1.0, 1.0, 1.0)), u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

void main() {
    float selected = vMatParams.z;
    float r;
    float r_aa;
    float nz;
    vec3 N;
    vec3 V;
    float zcHit;
    vec3 worldP;

    if (uIsPersp > 0.5) {
        vec3 D = normalize(vec3(vRayXY.x, vRayXY.y, 1.0));
        float R = max(1e-6, vWorldRadius);
        float R2 = R * R;
        float b = dot(vCamCenter, D);
        vec3 Cperp = vCamCenter - b * D;
        float d2 = dot(Cperp, Cperp);
        r = sqrt(max(0.0, d2)) / R;
        r_aa = max(0.002, fwidth(r));
        float rim_outer = min(1.06, 1.0 + max(0.028, 1.6 * r_aa));
        float rim_inner = max(0.92, 1.0 - max(0.014, 0.7 * r_aa));
        float rim_edge = max(0.004, 0.8 * r_aa);
        if (selected > 0.5 && r > rim_inner && r <= rim_outer) {
            if (b * D.z <= uPerspNear) {
                discard;
            }
            float rimAlpha = (1.0 - smoothstep(rim_outer - rim_edge, rim_outer, r)) * smoothstep(rim_inner, rim_inner + rim_edge, r);
            float zcRim = vZcCenter + (vCamCenter.z - b * D.z) + 0.15 * R;
            float zNdcRim = clamp(-zcRim / max(1.0, uZHalfRange), -0.999, 0.999);
            float rimD = 0.5 * zNdcRim + 0.5;
            gl_FragDepth = rimD;
            _emitWboit(vec3(0.84, 0.90, 0.96), 0.90 * rimAlpha, rimD);
            return;
        }
        if (r > 1.0 + 0.5 * r_aa) {
            discard;
        }
        float halfChord = sqrt(max(0.0, R2 - min(d2, R2)));
        float tHit = b - halfChord;
        float tNear = uPerspNear / max(1e-5, D.z);
        bool flipped = false;
        if (tHit < tNear) {
            tHit = b + halfChord;
            if (tHit < tNear) {
                discard;
            }
            flipped = true;
        }
        vec3 Pcam = tHit * D;
        vec3 Nraw = normalize(Pcam - vCamCenter);
        if (flipped) {
            Nraw = -Nraw;
        }
        N = normalize(vec3(Nraw.x, Nraw.y, -Nraw.z));
        V = normalize(vec3(-D.x, -D.y, D.z));
        nz = max(0.0, dot(N, V));
        zcHit = vZcCenter + (vCamCenter.z - Pcam.z);
        worldP = uCamPos + uCamRight * Pcam.x + uCamUp * Pcam.y - uCamBack * Pcam.z;
    } else {
        float r2 = dot(vQuad, vQuad);
        r = sqrt(max(r2, 0.0));
        r_aa = max(0.002, fwidth(r));
        float rim_outer = min(1.06, 1.0 + max(0.028, 1.6 * r_aa));
        float rim_inner = max(0.92, 1.0 - max(0.014, 0.7 * r_aa));
        float rim_edge = max(0.004, 0.8 * r_aa);
        if (selected > 0.5 && r > rim_inner && r <= rim_outer) {
            float rimAlpha = (1.0 - smoothstep(rim_outer - rim_edge, rim_outer, r)) * smoothstep(rim_inner, rim_inner + rim_edge, r);
            float zNdc = clamp(vNdcZCenter - 0.15 * vNdcZRadius, -0.999, 0.999);
            float rimD = 0.5 * zNdc + 0.5;
            gl_FragDepth = rimD;
            _emitWboit(vec3(0.84, 0.90, 0.96), 0.90 * rimAlpha, rimD);
            return;
        }
        if (r > 1.0 + 0.5 * r_aa) {
            discard;
        }
        nz = sqrt(max(0.0, 1.0 - min(1.0, r2)));
        N = normalize(vec3(vQuad.x, vQuad.y, nz));
        V = vec3(0.0, 0.0, 1.0);
        zcHit = 0.0;
        worldP = vWorldCenter + (uCamRight * N.x + uCamUp * N.y + uCamBack * N.z) * vWorldRadius;
    }

    vec3 L_key = (length(uKeyLightDir) > 0.01) ? normalize(uKeyLightDir) : normalize(vec3(-0.46, 0.64, 0.61));
    vec3 L_fill = (length(uKeyLightDir) > 0.01)
        ? normalize(vec3(-L_key.x * 0.85, -L_key.y * 0.45, max(0.35, L_key.z)))
        : normalize(vec3(0.68, -0.24, 0.69));
    // Finish shading; atmos_studio.finishes.shade_finish_numpy mirrors this for the Finish Gallery.
    vec3 baseCol = vColorAlpha.rgb;
    float metallic = clamp(vMatParams.x, 0.0, 1.0);
    float rough = clamp(vMatParams.y, 0.06, 1.0);
    float coatW = clamp(vFinish.x, 0.0, 1.0);
    float coatR = clamp(vFinish.y, 0.03, 1.0);
    float sssW = clamp(vFinish.z, 0.0, 1.0);
    float aoF = clamp(vFinish.w, 0.0, 1.0);
    float flatMask = smoothstep(0.95, 1.0, rough);

    // Wrap diffuse: subsurface lets light bleed past the terminator.
    float wrapK = 0.5 * sssW;
    float ndlKey = dot(N, L_key);
    float ndlFill = dot(N, L_fill);
    float diffKey = clamp((ndlKey + wrapK) / (1.0 + wrapK), 0.0, 1.0);
    float diffFill = clamp((ndlFill + wrapK) / (1.0 + wrapK), 0.0, 1.0);
    float specPow = mix(96.0, 12.0, rough * rough);
    float specScale = (1.0 - flatMask) * mix(0.68, 0.05, smoothstep(0.06, 0.88, rough));

    vec3 H_key = normalize(L_key + V);
    vec3 H_fill = normalize(L_fill + V);
    float nhKey = max(dot(N, H_key), 0.0);
    float nhFill = max(dot(N, H_fill), 0.0);
    float specKey = pow(nhKey, specPow) * specScale;
    float specFill = pow(nhFill, specPow * 0.45) * 0.24 * specScale;

    // Clear coat: Schlick Fresnel (F0 = 0.04) with a normalized Blinn-Phong lobe.
    float edge = 1.0 - clamp(nz, 0.0, 1.0);
    float edge5 = edge * edge * edge * edge * edge;
    float fCoat = 0.04 + 0.96 * mix(edge5, edge * edge, coatR);
    float coatPow = clamp(2.0 / (coatR * coatR) - 2.0, 2.0, 1024.0);
    float coatNorm = (coatPow + 8.0) / 25.132741;
    float coatSpec = coatW * 0.04 * coatNorm
        * (pow(nhKey, coatPow) * max(ndlKey, 0.0) + 0.24 * pow(nhFill, coatPow) * max(ndlFill, 0.0));

    float hemiAo = mix(0.72, 1.0, smoothstep(-0.3, 0.95, nz));
    float contactAo = 1.0 - aoF * 0.6 * (1.0 - smoothstep(0.0, 0.8, nz));

    float diffScale = mix(1.0, 0.44, metallic * 0.85);
    vec3 shadedDiff = baseCol * (0.28 * contactAo + 0.64 * diffKey + 0.22 * diffFill) * hemiAo * diffScale;
    vec3 flatDiff = baseCol * (0.76 + 0.24 * diffKey);
    vec3 diffWeight = mix(shadedDiff, flatDiff, flatMask);
    vec3 specTint = mix(vec3(1.0), baseCol, metallic * 0.78);
    vec3 lit = (diffWeight + specTint * (specKey + specFill)) * (1.0 - coatW * fCoat) + vec3(coatSpec);

    // Rim: base Fresnel for polished surfaces plus a coat haze (Frosted/Glossy edge; Flat/Chalk stay clean).
    vec3 envCol = mix(vec3(0.16, 0.20, 0.26), baseCol * 0.45, uDarkBackdrop);
    float baseRim = edge * edge * edge * 0.35 * (1.0 - flatMask)
        * (1.0 - 0.8 * smoothstep(0.5, 0.9, rough))
        * (1.0 + 0.45 * (1.0 - smoothstep(0.06, 0.15, rough)));
    float coatHaze = coatW * (fCoat - 0.04) * 0.9;
    lit += envCol * baseRim + vec3(0.70, 0.74, 0.80) * coatHaze;

    vec3 Nw = normalize(uCamRight * N.x + uCamUp * N.y + uCamBack * N.z);
    float bentLen = length(vBentAo.xyz);
    float dirOpen = (bentLen > 0.01) ? (0.76 + 0.24 * clamp(dot(Nw, vBentAo.xyz / bentLen), -0.6, 1.0)) : 1.0;
    float neighAo = mix(1.0, clamp(vBentAo.w * dirOpen, 0.34, 1.0), 0.78);
    // Soft camera-space studio rim light for crisp metallic/dielectric edge separation
    vec3 L_rim = normalize(vec3(0.45, 0.55, -0.65));
    float rimDot = max(dot(N, L_rim), 0.0);
    float fresnelRim = edge * edge * edge * (0.28 + 0.42 * metallic) * (1.0 - flatMask);
    lit += mix(vec3(0.92, 0.95, 1.0), baseCol, metallic * 0.55) * (fresnelRim * (0.35 + 0.65 * rimDot));

    // Procedural finish modes (finishes.SHADER_MODES); Nw keeps grain fixed to the sphere.
    int shaderMode = vShaderMode;
    float facing = clamp(nz, 1e-4, 1.0);
    if (shaderMode == 1) {
        // Clay: value-noise speckle on albedo and diffuse, deep crevice occlusion.
        float g = _vnoise(Nw * 9.0) * 0.65 + _vnoise(Nw * 23.0) * 0.35;
        vec3 albedo = baseCol * (0.84 + 0.24 * g);
        float crevice = 1.0 - aoF * 0.95 * (1.0 - smoothstep(0.0, 0.85, nz));
        float dKey = clamp(diffKey + (g - 0.5) * 0.10, 0.0, 1.0);
        lit = albedo * ((0.26 * crevice + 0.66 * dKey + 0.18 * diffFill) * hemiAo * crevice) + vec3(specKey * 0.35);
    } else if (shaderMode == 2) {
        // Frosted: lifted translucent core, deeper colored rim, back-light glow, glassy coat highlight.
        float fac = 1.0 - pow(facing, 0.70);
        vec3 core = min(baseCol * 1.18 + 0.08, vec3(1.0));
        vec3 body = mix(core, baseCol * 0.62, fac);
        float glow = (1.0 - fac) * (0.30 + 0.25 * smoothstep(-0.4, 0.6, -ndlKey));
        lit = body * (0.50 + 0.30 * diffKey + 0.12 * diffFill) + core * (glow * 0.35)
            + vec3(coatSpec * 1.4 + specKey * 0.6) + vec3(0.70, 0.74, 0.80) * coatHaze;
    } else if (shaderMode == 3) {
        // Haze: velvety core with a luminous atmospheric Fresnel rim.
        float fac = pow(max(1.0 - pow(facing, 0.88), 1e-5), 2.2);
        vec3 rimCol = baseCol * 0.35 + 0.65;
        vec3 albedo = mix(baseCol * 0.82, rimCol, fac) * contactAo;
        lit = albedo * ((0.30 + 0.60 * diffKey + 0.20 * diffFill) * hemiAo) + rimCol * (fac * 0.42);
    } else if (shaderMode == 4) {
        // Ink: soft editorial matte with a crisp dark contour.
        vec3 albedo = min(baseCol * 1.10 + 0.06, vec3(1.0));
        float fac = 1.0 - pow(facing, 0.88);
        vec3 matte = albedo * (0.42 * contactAo + 0.52 * diffKey + 0.14 * diffFill);
        lit = mix(matte, vec3(0.051, 0.071, 0.110), smoothstep(0.56, 0.66, fac));
    } else if (shaderMode == 5) {
        // Brushed: anisotropic streak highlight, fine brushed grain, anodized grazing shift.
        float fac = 1.0 - pow(facing, 0.60);
        float grain = _vnoise(Nw * vec3(4.5, 48.0, 4.5));
        vec3 tint = mix(baseCol, baseCol * 0.65 + 0.35, fac) * (0.94 + 0.10 * grain);
        vec3 T = normalize(cross(vec3(0.0, 1.0, 0.0), N) + vec3(1e-4, 0.0, 0.0));
        vec3 B = cross(N, T);
        float hn = max(dot(N, H_key), 0.05);
        float ht = dot(T, H_key) / 0.42;
        float hb = dot(B, H_key) / 0.09;
        float aniso = exp(-(ht * ht + hb * hb) / (hn * hn)) * max(ndlKey, 0.0);
        lit = tint * ((0.18 * contactAo + 0.30 * diffKey + 0.10 * diffFill) * hemiAo)
            + mix(vec3(1.0), tint, 0.78) * (aniso * 0.95 + specFill) + vec3(coatSpec) + envCol * baseRim;
    }
    // Apply analytical neighbor AO across standard and procedural finishes (isolated atoms -> neighAo = 1.0)
    float aoStrength = (shaderMode == 4) ? 0.55 : (1.0 - flatMask * 0.85);
    lit *= mix(1.0, neighAo, aoStrength);

    if (uNumLights > 0) {
        vec3 worldN = Nw;
        vec3 Vw = (uIsPersp > 0.5) ? normalize(uCamPos - worldP) : normalize(uCamBack);
        for (int li = 0; li < uNumLights; ++li) {
            vec3 lPos = uLightPosInt[li].xyz;
            float lPow = uLightPosInt[li].w;
            vec3 lCol = uLightCol[li];
            if (distance(vWorldCenter, lPos) < 0.05) {
                lit += mix(baseCol, lCol, 0.5) * (0.38 * lPow);
            } else {
                vec3 toL = lPos - worldP;
                float d = length(toL);
                vec3 L_pt = toL / max(0.001, d);
                float att = lPow / (1.0 + 0.14 * d * d);
                float ndl = max(dot(worldN, L_pt), 0.0);
                vec3 Hw = normalize(L_pt + Vw);
                float pSpec = pow(max(dot(worldN, Hw), 0.0), specPow) * 0.45;
                lit += lCol * ((baseCol * ndl * 0.95 + vec3(pSpec)) * att);
            }
        }
    }

    if (vMatParams.w > 0.5 && shaderMode != 4 && r > 0.91) {
        float ringMix = smoothstep(0.91, 0.99, r) * 0.45;
        vec3 outlineCol = (uDarkBackdrop > 0.5) ? vec3(0.62, 0.66, 0.72) : vec3(0.32, 0.36, 0.42);
        lit = mix(lit, outlineCol, ringMix);
    }

    float edgeAA = 1.0 - smoothstep(1.0 - 0.5 * r_aa, 1.0 + 0.5 * r_aa, r);
    float alpha = vColorAlpha.a * edgeAA;
    if (alpha < 0.01) {
        discard;
    }

    float zNdc = (uIsPersp > 0.5)
        ? clamp(-zcHit / max(1.0, uZHalfRange), -0.999, 0.999)
        : clamp(vNdcZCenter - nz * vNdcZRadius, -0.999, 0.999);
    float fragD = 0.5 * zNdc + 0.5;
    gl_FragDepth = fragD;
    vec3 finalCol = clamp(lit / (1.0 + max(vec3(0.0), lit - 0.85) * 0.45), 0.0, 1.0);
    if (uFogStrength > 0.001) {
        float zCamFog = (uIsPersp > 0.5) ? zcHit : dot(vWorldCenter - uTarget, uCamBack);
        float fogT = clamp((-zCamFog + uFogRadius) / max(1.0, 2.0 * uFogRadius), 0.0, 1.0) * uFogStrength;
        finalCol = mix(finalCol, uFogColor, fogT);
    }
    _emitWboit(finalCol, alpha, fragD);
}
"""

_BOND_VERT = """
#version 330 core
layout(location = 0) in vec3 iStart;
layout(location = 1) in vec3 iEnd;
layout(location = 2) in vec2 iRadSplit;
layout(location = 3) in vec4 iColorA;
layout(location = 4) in vec3 iColorB;

uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uPxPerA;
uniform vec2 uHalfCanvasPx;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform vec3 uCamPos;
uniform float uPerspFocalPx;
uniform float uPerspNear;

out vec2 vAlongAcross;
out vec2 vRayXY;
out vec4 vColorA;
out vec3 vColorB;
out float vSplitT;
out float vZStart;
out float vZEnd;
out float vRadiusNdcZ;
out vec3 vWorldStart;
out vec3 vWorldEnd;
out float vEyeDepth;
flat out vec3 vCamA;
flat out vec3 vCamB;
flat out float vBondRad;
flat out vec3 vPerp3;
flat out vec3 vFront3;

vec4 _capSphereBounds(vec3 C, float R) {
    float R2 = R * R;
    float z2 = C.z * C.z;
    float denom = max(1e-6, z2 - R2);
    float dx = R * sqrt(max(0.0, C.x * C.x + denom));
    float dy = R * sqrt(max(0.0, C.y * C.y + denom));
    float cxz = C.x * C.z;
    float cyz = C.y * C.z;
    return vec4((cxz - dx) / denom, (cxz + dx) / denom, (cyz - dy) / denom, (cyz + dy) / denom);
}

void main() {
    vec2 quad[4] = vec2[4](
        vec2(0.0, -1.0),
        vec2(0.0,  1.0),
        vec2(1.0, -1.0),
        vec2(1.0,  1.0)
    );
    vec2 q = quad[gl_VertexID];

    vec3 r0 = iStart - uTarget;
    vec3 r1 = iEnd - uTarget;
    float iRadius = iRadSplit.x;
    float z0 = dot(r0, uCamBack);
    float z1 = dot(r1, uCamBack);

    if (uIsPersp > 0.5) {
        vec3 rc0 = iStart - uCamPos;
        vec3 rc1 = iEnd - uCamPos;
        vec3 camA = vec3(dot(rc0, uCamRight), dot(rc0, uCamUp), -dot(rc0, uCamBack));
        vec3 camB = vec3(dot(rc1, uCamRight), dot(rc1, uCamUp), -dot(rc1, uCamBack));
        if (camA.z + iRadius <= uPerspNear && camB.z + iRadius <= uPerspNear) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            vAlongAcross = q;
            vRayXY = vec2(0.0);
            vColorA = iColorA;
            vColorB = iColorB;
            vSplitT = iRadSplit.y;
            vZStart = z0;
            vZEnd = z1;
            vRadiusNdcZ = 0.0;
            vWorldStart = iStart;
            vWorldEnd = iEnd;
            vEyeDepth = -1.0;
            vCamA = camA;
            vCamB = camB;
            vBondRad = iRadius;
            vPerp3 = vec3(0.0, 1.0, 0.0);
            vFront3 = vec3(0.0, 0.0, 1.0);
            return;
        }
        vec2 corners[4] = vec2[4](
            vec2(-1.0, -1.0),
            vec2( 1.0, -1.0),
            vec2(-1.0,  1.0),
            vec2( 1.0,  1.0)
        );
        float maxPxX = uHalfCanvasPx.x * 1.05;
        float maxPxY = uHalfCanvasPx.y * 1.05;
        float sx;
        float sy;
        if (camA.z > iRadius * 1.001 && camB.z > iRadius * 1.001) {
            vec4 bA = _capSphereBounds(camA, iRadius);
            vec4 bB = _capSphereBounds(camB, iRadius);
            float pxMin = clamp(min(bA.x, bB.x) * uPerspFocalPx - 2.0, -maxPxX, maxPxX);
            float pxMax = clamp(max(bA.y, bB.y) * uPerspFocalPx + 2.0, -maxPxX, maxPxX);
            float pyMin = clamp(min(bA.z, bB.z) * uPerspFocalPx - 2.0, -maxPxY, maxPxY);
            float pyMax = clamp(max(bA.w, bB.w) * uPerspFocalPx + 2.0, -maxPxY, maxPxY);
            vec2 u01 = corners[gl_VertexID] * 0.5 + 0.5;
            sx = mix(pxMin, pxMax, u01.x);
            sy = mix(pyMin, pyMax, u01.y);
        } else {
            sx = corners[gl_VertexID].x * maxPxX;
            sy = corners[gl_VertexID].y * maxPxY;
        }
        float zMid = 0.5 * (z0 + z1);
        float ndcZ = clamp(-zMid / max(1.0, uZHalfRange), -0.92, 0.92);
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ, 1.0);
        vAlongAcross = q;
        vRayXY = vec2(sx / max(1.0, uPerspFocalPx), sy / max(1.0, uPerspFocalPx));
        vColorA = iColorA;
        vColorB = iColorB;
        vSplitT = iRadSplit.y;
        vZStart = z0;
        vZEnd = z1;
        vRadiusNdcZ = clamp(iRadius / max(1.0, uZHalfRange), 0.0001, 0.2);
        vWorldStart = iStart;
        vWorldEnd = iEnd;
        vEyeDepth = max(camA.z, camB.z);
        vCamA = camA;
        vCamB = camB;
        vBondRad = iRadius;
        vPerp3 = vec3(0.0, 1.0, 0.0);
        vFront3 = vec3(0.0, 0.0, 1.0);
        return;
    }

    vec2 p0 = vec2(dot(r0, uCamRight), dot(r0, uCamUp)) * uPxPerA;
    vec2 p1 = vec2(dot(r1, uCamRight), dot(r1, uCamUp)) * uPxPerA;
    float radPx = max(0.5, iRadius * uPxPerA);

    vec2 dir = p1 - p0;
    float lenPx = length(dir);
    vec2 axis = (lenPx > 0.001) ? (dir / lenPx) : vec2(1.0, 0.0);
    vec2 perp = vec2(-axis.y, axis.x);
    vec3 perp3 = vec3(perp.x, perp.y, 0.0);
    vec3 front3 = vec3(0.0, 0.0, 1.0);
    if (lenPx > 0.001) {
        vec3 bCam = vec3(dot(r1 - r0, uCamRight), dot(r1 - r0, uCamUp), dot(r1 - r0, uCamBack));
        float bLen = length(bCam);
        if (bLen > 1e-6) {
            bCam /= bLen;
            vec3 fCand = cross(bCam, perp3);
            float fLen = length(fCand);
            if (fLen > 1e-5) {
                front3 = fCand / fLen;
            }
        }
    }

    vec2 pxPos = mix(p0, p1, q.x) + perp * (q.y * radPx);
    float zA = mix(z0, z1, q.x);
    float ndcZ = clamp(-zA / max(1.0, uZHalfRange), -0.999, 0.999);

    gl_Position = vec4(pxPos.x / uHalfCanvasPx.x, pxPos.y / uHalfCanvasPx.y, ndcZ, 1.0);
    vAlongAcross = q;
    vRayXY = vec2(0.0);
    vColorA = iColorA;
    vColorB = iColorB;
    vSplitT = iRadSplit.y;
    vZStart = z0;
    vZEnd = z1;
    vRadiusNdcZ = clamp(iRadius / max(1.0, uZHalfRange), 0.0001, 0.2);
    vWorldStart = iStart;
    vWorldEnd = iEnd;
    vEyeDepth = 1.0;
    vCamA = vec3(0.0);
    vCamB = vec3(0.0);
    vBondRad = iRadius;
    vPerp3 = perp3;
    vFront3 = front3;
}
"""

_BOND_FRAG = """
#version 330 core
in vec2 vAlongAcross;
in vec2 vRayXY;
in vec4 vColorA;
in vec3 vColorB;
in float vSplitT;
in float vZStart;
in float vZEnd;
in float vRadiusNdcZ;
in vec3 vWorldStart;
in vec3 vWorldEnd;
in float vEyeDepth;
flat in vec3 vCamA;
flat in vec3 vCamB;
flat in float vBondRad;
flat in vec3 vPerp3;
flat in vec3 vFront3;

uniform float uZHalfRange;
uniform float uIsPersp;
uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform vec3 uCamPos;
uniform float uPerspNear;
uniform float uFogStrength;
uniform vec3 uFogColor;
uniform float uFogRadius;
uniform int uNumLights;
uniform vec4 uLightPosInt[16];
uniform vec3 uLightCol[16];
uniform vec3 uKeyLightDir;
uniform int uWboitPass;

layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 FragReveal;

void _emitWboit(vec3 col, float alpha, float fragD) {
    if (uWboitPass == 0) {
        FragColor = vec4(col, alpha);
        FragReveal = vec4(0.0);
        return;
    }
    float depthW = clamp(1.0 - fragD, 0.05, 1.0);
    float w = clamp(alpha * max(1e-2, 300.0 * depthW * depthW * depthW), 1e-2, 1e3);
    vec4 accum = vec4(col * (alpha * w), alpha * w);
    if (uWboitPass == 1) {
        FragColor = accum;
        FragReveal = vec4(alpha);
    } else if (uWboitPass == 2) {
        FragColor = accum;
        FragReveal = vec4(0.0);
    } else {
        FragColor = vec4(alpha);
        FragReveal = vec4(0.0);
    }
}

float _rayCapCyl(vec3 D, vec3 A, vec3 B, float ra, float tMin, out vec3 outN, out float outS) {
    vec3 ba = B - A;
    vec3 oc = -A;
    float baba = dot(ba, ba);
    if (baba <= 1e-10) {
        return -1.0;
    }
    float bard = dot(ba, D);
    float baoc = dot(ba, oc);
    float tBest = 1e30;
    outN = vec3(0.0, 0.0, 1.0);
    outS = 0.0;
    float k2 = baba - bard * bard;
    if (k2 > 1e-7 * baba) {
        float k1 = baba * dot(oc, D) - baoc * bard;
        float k0 = baba * dot(oc, oc) - baoc * baoc - ra * ra * baba;
        float h = k1 * k1 - k2 * k0;
        if (h >= 0.0) {
            h = sqrt(h);
            for (int i = 0; i < 2; ++i) {
                float t = (-k1 + ((i == 0) ? -h : h)) / k2;
                float y = baoc + t * bard;
                if (t >= tMin && t < tBest && y > 0.0 && y < baba) {
                    tBest = t;
                    outS = y / baba;
                    outN = (oc + t * D - ba * outS) / max(1e-6, ra);
                }
            }
        }
    }
    if (abs(bard) > 1e-7) {
        vec3 baDir = ba * inversesqrt(baba);
        for (int i = 0; i < 2; ++i) {
            float yc = (i == 0) ? 0.0 : baba;
            float t = (yc - baoc) / bard;
            vec3 q = oc + t * D - ba * (yc / baba);
            if (t >= tMin && t < tBest && dot(q, q) < ra * ra) {
                tBest = t;
                outS = yc / baba;
                outN = (i == 0) ? -baDir : baDir;
            }
        }
    }
    return (tBest < 1e29) ? tBest : -1.0;
}

void main() {
    vec3 L_key = (length(uKeyLightDir) > 0.01) ? normalize(uKeyLightDir) : normalize(vec3(-0.46, 0.64, 0.61));
    if (uIsPersp > 0.5) {
        vec3 D = normalize(vec3(vRayXY.x, vRayXY.y, 1.0));
        float tMin = uPerspNear / max(1e-5, D.z);
        vec3 nRaw;
        float sAlong;
        float tHit = _rayCapCyl(D, vCamA, vCamB, max(1e-5, vBondRad), tMin, nRaw, sAlong);
        if (tHit < 0.0) {
            discard;
        }
        if (dot(nRaw, D) > 0.0) {
            nRaw = -nRaw;
        }
        vec3 N = normalize(vec3(nRaw.x, nRaw.y, -nRaw.z));
        vec3 V = normalize(vec3(-D.x, -D.y, D.z));
        float nv = max(0.0, dot(N, V));
        float shade = 0.42 + 0.58 * max(0.0, dot(N, L_key));
        vec3 H_key = normalize(L_key + V);
        float spec = pow(max(0.0, dot(N, H_key)), 24.0) * 0.38;
        vec3 baseCol = (sAlong < vSplitT) ? vColorA.rgb : vColorB;
        float bEdge = 1.0 - nv;
        vec3 col = baseCol * shade + vec3(spec) + vec3(0.88, 0.93, 1.0) * (bEdge * bEdge * bEdge * 0.14);

        vec3 Pcam = tHit * D;
        if (uNumLights > 0) {
            vec3 worldP = uCamPos + uCamRight * Pcam.x + uCamUp * Pcam.y - uCamBack * Pcam.z;
            for (int li = 0; li < uNumLights; ++li) {
                vec3 toL = uLightPosInt[li].xyz - worldP;
                float d = length(toL);
                float att = uLightPosInt[li].w / (1.0 + 0.16 * d * d);
                col += uLightCol[li] * (baseCol * att * 0.85 * (0.45 + 0.55 * nv));
            }
        }
        col = clamp(col / (1.0 + max(vec3(0.0), col - 0.85) * 0.45), 0.0, 1.0);

        float zcHit = dot(uCamPos - uTarget, uCamBack) - Pcam.z;
        float zNdc = clamp(-zcHit / max(1.0, uZHalfRange), -0.999, 0.999);
        float fragD = 0.5 * zNdc + 0.5;
        gl_FragDepth = fragD;
        if (uFogStrength > 0.001) {
            float fogT = clamp((-zcHit + uFogRadius) / max(1.0, 2.0 * uFogRadius), 0.0, 1.0) * uFogStrength;
            col = mix(col, uFogColor, fogT);
        }
        _emitWboit(col, vColorA.a, fragD);
        return;
    }

    float across = clamp(vAlongAcross.y, -1.0, 1.0);
    float nz = sqrt(max(0.0, 1.0 - across * across));
    vec3 N_ortho = normalize(vPerp3 * across + vFront3 * nz);
    float shade = 0.42 + 0.58 * max(0.0, dot(N_ortho, L_key));
    vec3 H_key = normalize(L_key + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(0.0, dot(N_ortho, H_key)), 24.0) * 0.38;
    float a_aa = max(0.002, fwidth(across));
    float aa = 1.0 - smoothstep(1.0 - a_aa, 1.0, abs(across));
    vec3 baseCol = (vAlongAcross.x < vSplitT) ? vColorA.rgb : vColorB;
    float bEdgeO = 1.0 - nz;
    vec3 col = baseCol * shade + vec3(spec) + vec3(0.88, 0.93, 1.0) * (bEdgeO * bEdgeO * bEdgeO * 0.14);

    if (uNumLights > 0) {
        vec3 worldP = mix(vWorldStart, vWorldEnd, vAlongAcross.x);
        for (int li = 0; li < uNumLights; ++li) {
            vec3 toL = uLightPosInt[li].xyz - worldP;
            float d = length(toL);
            float att = uLightPosInt[li].w / (1.0 + 0.16 * d * d);
            col += uLightCol[li] * (baseCol * att * 0.85 * (0.45 + 0.55 * nz));
        }
    }
    col = clamp(col / (1.0 + max(vec3(0.0), col - 0.85) * 0.45), 0.0, 1.0);

    float zA = mix(vZStart, vZEnd, vAlongAcross.x);
    float zNdc = clamp(-zA / max(1.0, uZHalfRange) - nz * vRadiusNdcZ, -0.999, 0.999);
    float fragD = 0.5 * zNdc + 0.5;
    gl_FragDepth = fragD;
    if (uFogStrength > 0.001) {
        float fogT = clamp((-zA + uFogRadius) / max(1.0, 2.0 * uFogRadius), 0.0, 1.0) * uFogStrength;
        col = mix(col, uFogColor, fogT);
    }
    _emitWboit(col, vColorA.a * aa, fragD);
}
"""

_GLOW_VERT = """
#version 330 core
layout(location = 0) in vec3 iCenter;
layout(location = 1) in vec2 iRadAtomHalo;
layout(location = 2) in vec4 iColorAlpha;

uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uPxPerA;
uniform vec2 uHalfCanvasPx;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform vec3 uCamPos;
uniform float uPerspFocalPx;
uniform float uPerspNear;

out vec2 vQuad;
out vec4 vColorAlpha;
out float vInnerFrac;

void main() {
    vec2 corners[4] = vec2[4](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );
    vec2 corner = corners[gl_VertexID];
    vec3 rel = iCenter - uTarget;
    float sx;
    float sy;
    float rOuterPx;
    if (uIsPersp > 0.5) {
        vec3 relCam = iCenter - uCamPos;
        float rawDepth = -dot(relCam, uCamBack);
        if (rawDepth + iRadAtomHalo.y <= uPerspNear) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            vQuad = vec2(2.0);
            vColorAlpha = iColorAlpha;
            vInnerFrac = 0.0;
            return;
        }
        float depth = max(uPerspNear, rawDepth);
        float pScale = uPerspFocalPx / depth;
        sx = dot(relCam, uCamRight) * pScale;
        sy = dot(relCam, uCamUp) * pScale;
        rOuterPx = max(6.0, iRadAtomHalo.y * pScale);
    } else {
        sx = dot(rel, uCamRight) * uPxPerA;
        sy = dot(rel, uCamUp) * uPxPerA;
        rOuterPx = max(6.0, iRadAtomHalo.y * uPxPerA);
    }
    float zc = dot(rel, uCamBack);
    vec2 ndcCenter = vec2(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y);
    vec2 ndcRad = vec2(rOuterPx / uHalfCanvasPx.x, rOuterPx / uHalfCanvasPx.y);
    float ndcZ = clamp(-(zc - 0.85 * iRadAtomHalo.x) / max(1.0, uZHalfRange), -0.95, 0.95);
    gl_Position = vec4(ndcCenter + corner * ndcRad, ndcZ, 1.0);
    vQuad = corner;
    vColorAlpha = iColorAlpha;
    vInnerFrac = clamp((iRadAtomHalo.x * 0.45) / max(0.01, iRadAtomHalo.y), 0.0, 0.85);
}
"""

_GLOW_FRAG = """
#version 330 core
in vec2 vQuad;
in vec4 vColorAlpha;
in float vInnerFrac;

out vec4 FragColor;

void main() {
    float r = length(vQuad);
    if (r > 1.0) {
        discard;
    }
    float t = clamp((r - vInnerFrac) / max(0.01, 1.0 - vInnerFrac), 0.0, 1.0);
    float a = vColorAlpha.a * exp(-3.2 * t * t) * (1.0 - t * t);
    if (a < 0.004) {
        discard;
    }
    FragColor = vec4(vColorAlpha.rgb, a);
}
"""

_FLAT_VERT = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;

uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uPxPerA;
uniform vec2 uHalfCanvasPx;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform vec3 uCamPos;
uniform float uPerspFocalPx;

out vec4 vColor;
out float vEyeDepth;

void main() {
    vec3 rel = aPos - uTarget;
    float zc = dot(rel, uCamBack);
    float ndcZ = clamp(-zc / max(1.0, uZHalfRange), -0.999, 0.999);
    if (uIsPersp > 0.5) {
        vec3 relCam = aPos - uCamPos;
        float eyeDepth = -dot(relCam, uCamBack);
        float sx = dot(relCam, uCamRight) * uPerspFocalPx;
        float sy = dot(relCam, uCamUp) * uPerspFocalPx;
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ * eyeDepth, eyeDepth);
        vEyeDepth = eyeDepth;
    } else {
        float sx = dot(rel, uCamRight) * uPxPerA;
        float sy = dot(rel, uCamUp) * uPxPerA;
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ, 1.0);
        vEyeDepth = 1.0;
    }
    vColor = aColor;
}
"""

_FLAT_FRAG = """
#version 330 core
in vec4 vColor;
in float vEyeDepth;
uniform float uIsPersp;
uniform float uPerspNear;
out vec4 FragColor;

void main() {
    if (uIsPersp > 0.5 && vEyeDepth <= uPerspNear) {
        discard;
    }
    if (vColor.a < 0.01) {
        discard;
    }
    FragColor = vColor;
}
"""

_POLY_VERT = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aColor;

uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uPxPerA;
uniform vec2 uHalfCanvasPx;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform vec3 uCamPos;
uniform float uPerspFocalPx;

out vec3 vNormal;
out vec4 vColor;
out float vCamZ;
out float vEyeDepth;

void main() {
    vec3 rel = aPos - uTarget;
    float zc = dot(rel, uCamBack);
    float ndcZ = clamp(-zc / max(1.0, uZHalfRange), -0.999, 0.999);
    if (uIsPersp > 0.5) {
        vec3 relCam = aPos - uCamPos;
        float eyeDepth = -dot(relCam, uCamBack);
        float sx = dot(relCam, uCamRight) * uPerspFocalPx;
        float sy = dot(relCam, uCamUp) * uPerspFocalPx;
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ * eyeDepth, eyeDepth);
        vEyeDepth = eyeDepth;
    } else {
        float sx = dot(rel, uCamRight) * uPxPerA;
        float sy = dot(rel, uCamUp) * uPxPerA;
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ, 1.0);
        vEyeDepth = 1.0;
    }
    vNormal = aNormal;
    vColor = aColor;
    vCamZ = zc;
}
"""

_POLY_FRAG = """
#version 330 core
in vec3 vNormal;
in vec4 vColor;
in float vCamZ;
in float vEyeDepth;

uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform vec3 uKeyLightDir;
uniform float uIsPersp;
uniform float uPerspNear;
uniform float uFogStrength;
uniform vec3 uFogColor;
uniform float uFogRadius;
uniform int uWboitPass;

layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 FragReveal;

void main() {
    if (uIsPersp > 0.5 && vEyeDepth <= uPerspNear) {
        discard;
    }
    if (vColor.a < 0.01) {
        discard;
    }
    vec3 nWorld = normalize(vNormal + vec3(1e-6));
    vec3 nCam = normalize(vec3(dot(nWorld, uCamRight), dot(nWorld, uCamUp), dot(nWorld, uCamBack)));
    vec3 L_key = (length(uKeyLightDir) > 0.01) ? normalize(uKeyLightDir) : normalize(vec3(-0.46, 0.64, 0.61));
    vec3 L_fill = (length(uKeyLightDir) > 0.01)
        ? normalize(vec3(-L_key.x * 0.85, -L_key.y * 0.45, max(0.35, L_key.z)))
        : normalize(vec3(0.68, -0.24, 0.69));
    float diffKey = abs(dot(nCam, L_key));
    float diffFill = abs(dot(nCam, L_fill));
    float fresnel = pow(1.0 - clamp(abs(nCam.z), 0.0, 1.0), 2.2);
    vec3 lit = clamp(vColor.rgb * (0.42 + 0.50 * diffKey + 0.20 * diffFill) + vec3(0.24) * fresnel, 0.0, 1.0);
    if (uFogStrength > 0.001) {
        float fogT = clamp((-vCamZ + uFogRadius) / max(1.0, 2.0 * uFogRadius), 0.0, 1.0) * uFogStrength;
        lit = mix(lit, uFogColor, fogT);
    }
    float outAlpha = min(0.95, vColor.a + 0.14 * fresnel);
    if (uWboitPass == 0) {
        FragColor = vec4(lit, outAlpha);
        FragReveal = vec4(0.0);
        return;
    }
    float depthW = clamp(1.0 - gl_FragCoord.z, 0.05, 1.0);
    float w = clamp(outAlpha * max(1e-2, 300.0 * depthW * depthW * depthW), 1e-2, 1e3);
    vec4 accum = vec4(lit * (outAlpha * w), outAlpha * w);
    if (uWboitPass == 1) {
        FragColor = accum;
        FragReveal = vec4(outAlpha);
    } else if (uWboitPass == 2) {
        FragColor = accum;
        FragReveal = vec4(0.0);
    } else {
        FragColor = vec4(outAlpha);
        FragReveal = vec4(0.0);
    }
}
"""

_VEC_MESH_VERT = """
#version 330 core
layout(location = 0) in vec3 aLocalPos;
layout(location = 1) in vec3 aLocalNorm;
layout(location = 2) in vec3 iStart;
layout(location = 3) in vec3 iEnd;
layout(location = 4) in float iRadius;
layout(location = 5) in vec3 iColor;

uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uPxPerA;
uniform vec2 uHalfCanvasPx;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform vec3 uCamPos;
uniform float uPerspFocalPx;

out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec3 vColor;
out float vEyeDepth;

void main() {
    vec3 axis = iEnd - iStart;
    float len = max(1e-6, length(axis));
    vec3 d = axis / len;
    vec3 absD = abs(d);
    vec3 ref = (absD.x <= absD.y && absD.x <= absD.z)
        ? vec3(1.0, 0.0, 0.0)
        : ((absD.y <= absD.z) ? vec3(0.0, 1.0, 0.0) : vec3(0.0, 0.0, 1.0));
    vec3 u = normalize(cross(ref, d));
    vec3 v = cross(d, u);
    vec3 center = 0.5 * (iStart + iEnd);
    float r = max(1e-6, iRadius);

    vec3 worldPos = center + r * (u * aLocalPos.x + v * aLocalPos.y) + axis * aLocalPos.z;
    vec3 worldNorm = normalize(u * (aLocalNorm.x / r) + v * (aLocalNorm.y / r) + d * (aLocalNorm.z / len));

    if (uIsPersp > 0.5) {
        vec3 relCam = worldPos - uCamPos;
        float eyeDepth = -dot(relCam, uCamBack);
        float sx = dot(relCam, uCamRight) * uPerspFocalPx;
        float sy = dot(relCam, uCamUp) * uPerspFocalPx;
        float zc = dot(worldPos - uTarget, uCamBack);
        float ndcZ = clamp(-zc / max(1.0, uZHalfRange), -0.999, 0.999);
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ * eyeDepth, eyeDepth);
        vEyeDepth = eyeDepth;
    } else {
        vec3 rel = worldPos - uTarget;
        float sx = dot(rel, uCamRight) * uPxPerA;
        float sy = dot(rel, uCamUp) * uPxPerA;
        float zc = dot(rel, uCamBack);
        float ndcZ = clamp(-zc / max(1.0, uZHalfRange), -0.999, 0.999);
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ, 1.0);
        vEyeDepth = 1.0;
    }
    vWorldPos = worldPos;
    vWorldNorm = worldNorm;
    vColor = iColor;
}
"""

_VEC_MESH_FRAG = """
#version 330 core
in vec3 vWorldPos;
in vec3 vWorldNorm;
in vec3 vColor;
in float vEyeDepth;

uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform float uPerspNear;
uniform float uFogStrength;
uniform vec3 uFogColor;
uniform float uFogRadius;
uniform int uNumLights;
uniform vec4 uLightPosInt[16];
uniform vec3 uLightCol[16];
uniform vec3 uKeyLightDir;

out vec4 FragColor;

void main() {
    if (uIsPersp > 0.5 && vEyeDepth <= uPerspNear) {
        discard;
    }
    vec3 nWorld = normalize(vWorldNorm + vec3(1e-6));
    vec3 nCam = normalize(vec3(dot(nWorld, uCamRight), dot(nWorld, uCamUp), dot(nWorld, uCamBack)));
    vec3 L_key = (length(uKeyLightDir) > 0.01) ? normalize(uKeyLightDir) : normalize(vec3(-0.46, 0.64, 0.61));
    vec3 L_fill = (length(uKeyLightDir) > 0.01)
        ? normalize(vec3(-L_key.x * 0.85, -L_key.y * 0.45, max(0.35, L_key.z)))
        : normalize(vec3(0.68, -0.24, 0.69));
    float diffKey = max(0.0, dot(nCam, L_key));
    float diffFill = max(0.0, dot(nCam, L_fill));
    vec3 H_key = normalize(L_key + vec3(0.0, 0.0, 1.0));
    float spec = pow(max(0.0, dot(nCam, H_key)), 28.0) * 0.34;
    vec3 col = vColor * (0.34 + 0.62 * diffKey + 0.16 * diffFill) + vec3(spec);

    if (uNumLights > 0) {
        for (int li = 0; li < uNumLights; ++li) {
            vec3 toL = uLightPosInt[li].xyz - vWorldPos;
            float d = length(toL);
            vec3 lDir = (d > 1e-4) ? (toL / d) : vec3(0.0, 0.0, 1.0);
            float ndl = max(0.0, dot(nWorld, lDir));
            float att = uLightPosInt[li].w / (1.0 + 0.16 * d * d);
            col += uLightCol[li] * (vColor * att * 0.85 * (0.30 + 0.70 * ndl));
        }
    }
    col = clamp(col, 0.0, 1.0);

    float zc = dot(vWorldPos - uTarget, uCamBack);
    float zNdc = clamp(-zc / max(1.0, uZHalfRange), -0.999, 0.999);
    gl_FragDepth = 0.5 * zNdc + 0.5;

    if (uFogStrength > 0.001) {
        float fogT = clamp((-zc + uFogRadius) / max(1.0, 2.0 * uFogRadius), 0.0, 1.0) * uFogStrength;
        col = mix(col, uFogColor, fogT);
    }
    FragColor = vec4(col, 1.0);
}
"""

_ISO_VERT = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aColor;
layout(location = 3) in vec4 aParams;
layout(location = 4) in float aTwoSided;

uniform vec3 uTarget;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uPxPerA;
uniform vec2 uHalfCanvasPx;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform vec3 uCamPos;
uniform float uPerspFocalPx;

out vec3 vWorldPos;
out vec3 vWorldNorm;
out vec4 vColor;
out vec4 vParams;
out float vTwoSided;
out float vEyeDepth;

void main() {
    if (uIsPersp > 0.5) {
        vec3 relCam = aPos - uCamPos;
        float eyeDepth = -dot(relCam, uCamBack);
        float sx = dot(relCam, uCamRight) * uPerspFocalPx;
        float sy = dot(relCam, uCamUp) * uPerspFocalPx;
        float zc = dot(aPos - uTarget, uCamBack);
        float ndcZ = clamp(-zc / max(1.0, uZHalfRange), -0.999, 0.999);
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ * eyeDepth, eyeDepth);
        vEyeDepth = eyeDepth;
    } else {
        vec3 rel = aPos - uTarget;
        float sx = dot(rel, uCamRight) * uPxPerA;
        float sy = dot(rel, uCamUp) * uPxPerA;
        float zc = dot(rel, uCamBack);
        float ndcZ = clamp(-zc / max(1.0, uZHalfRange), -0.999, 0.999);
        gl_Position = vec4(sx / uHalfCanvasPx.x, sy / uHalfCanvasPx.y, ndcZ, 1.0);
        vEyeDepth = 1.0;
    }
    vWorldPos = aPos;
    vWorldNorm = aNormal;
    vColor = aColor;
    vParams = aParams;
    vTwoSided = aTwoSided;
}
"""

_ISO_FRAG = """
#version 330 core
in vec3 vWorldPos;
in vec3 vWorldNorm;
in vec4 vColor;
in vec4 vParams;
in float vTwoSided;
in float vEyeDepth;

uniform vec3 uTarget;
uniform vec3 uCamPos;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamBack;
uniform float uZHalfRange;
uniform float uIsPersp;
uniform float uPerspNear;
uniform float uFogStrength;
uniform vec3 uFogColor;
uniform float uFogRadius;
uniform int uNumLights;
uniform vec4 uLightPosInt[16];
uniform vec3 uLightCol[16];
uniform vec3 uKeyLightDir;
uniform int uWboitPass;

layout(location = 0) out vec4 FragColor;
layout(location = 1) out vec4 FragReveal;

void main() {
    if (uIsPersp > 0.5 && vEyeDepth <= uPerspNear) {
        discard;
    }
    if (vColor.a < 0.005) {
        discard;
    }
    if (vTwoSided < 0.5 && !gl_FrontFacing) {
        discard;
    }
    vec3 nWorld = normalize(vWorldNorm + vec3(1e-6));
    if (!gl_FrontFacing) {
        nWorld = -nWorld;
    }
    vec3 nCam = normalize(vec3(dot(nWorld, uCamRight), dot(nWorld, uCamUp), dot(nWorld, uCamBack)));
    vec3 vCam = vec3(0.0, 0.0, 1.0);
    if (uIsPersp > 0.5) {
        vec3 toCam = normalize(uCamPos - vWorldPos + vec3(1e-6));
        vCam = normalize(vec3(dot(toCam, uCamRight), dot(toCam, uCamUp), dot(toCam, uCamBack)));
    }
    float ndotv = clamp(abs(dot(nCam, vCam)), 0.0, 1.0);
    float fresnel = pow(1.0 - ndotv, 3.2);
    float rimK = vParams.x;
    float specPow = max(2.0, vParams.y);
    float specStr = vParams.z;
    float isFlat = vParams.w;

    vec3 col;
    if (isFlat > 0.5) {
        col = clamp(vColor.rgb + vec3(0.22 * rimK) * fresnel, 0.0, 1.0);
    } else {
        vec3 L_key = (length(uKeyLightDir) > 0.01) ? normalize(uKeyLightDir) : normalize(vec3(-0.46, 0.64, 0.61));
        vec3 L_fill = (length(uKeyLightDir) > 0.01)
            ? normalize(vec3(-L_key.x * 0.85, -L_key.y * 0.45, max(0.35, L_key.z)))
            : normalize(vec3(0.68, -0.24, 0.69));
        float diffKey = max(0.0, dot(nCam, L_key));
        float diffFill = max(0.0, dot(nCam, L_fill));
        vec3 H_key = normalize(L_key + vCam);
        float spec = pow(max(0.0, dot(nCam, H_key)), specPow) * specStr;
        col = vColor.rgb * (0.38 + 0.54 * diffKey + 0.18 * diffFill) + vec3(spec) + vec3(0.24 * rimK) * fresnel;
        if (uNumLights > 0) {
            for (int li = 0; li < uNumLights; ++li) {
                vec3 toL = uLightPosInt[li].xyz - vWorldPos;
                float d = length(toL);
                vec3 lDir = (d > 1e-4) ? (toL / d) : vec3(0.0, 0.0, 1.0);
                float ndl = max(0.0, dot(nWorld, lDir));
                float att = uLightPosInt[li].w / (1.0 + 0.16 * d * d);
                col += uLightCol[li] * (vColor.rgb * att * 0.72 * (0.25 + 0.75 * ndl));
            }
        }
        col = clamp(col, 0.0, 1.0);
    }

    float zc = dot(vWorldPos - uTarget, uCamBack);
    float zNdc = clamp(-zc / max(1.0, uZHalfRange), -0.999, 0.999);
    float fragD = 0.5 * zNdc + 0.5;
    gl_FragDepth = fragD;

    if (uFogStrength > 0.001) {
        float fogT = clamp((-zc + uFogRadius) / max(1.0, 2.0 * uFogRadius), 0.0, 1.0) * uFogStrength;
        col = mix(col, uFogColor, fogT);
    }
    float outAlpha = (vColor.a >= 0.995) ? 1.0 : clamp(vColor.a + (1.0 - vColor.a) * rimK * fresnel, 0.0, 0.97);
    if (uWboitPass == 0) {
        FragColor = vec4(col, outAlpha);
        FragReveal = vec4(0.0);
        return;
    }
    float depthW = clamp(1.0 - fragD, 0.05, 1.0);
    float w = clamp(outAlpha * max(1e-2, 300.0 * depthW * depthW * depthW), 1e-2, 1e3);
    vec4 accum = vec4(col * (outAlpha * w), outAlpha * w);
    if (uWboitPass == 1) {
        FragColor = accum;
        FragReveal = vec4(outAlpha);
    } else if (uWboitPass == 2) {
        FragColor = accum;
        FragReveal = vec4(0.0);
    } else {
        FragColor = vec4(outAlpha);
        FragReveal = vec4(0.0);
    }
}
"""

_WBOIT_COMP_FRAG = """
#version 330 core
in vec2 vUV;
uniform sampler2D uAccumTex;
uniform sampler2D uRevealTex;
uniform sampler2D uOpaqueTex;
uniform float uHasOpaqueTex;

out vec4 FragColor;

void main() {
    vec4 accum = texture(uAccumTex, vUV);
    float reveal = clamp(texture(uRevealTex, vUV).r, 0.0, 1.0);
    vec3 avgCol = accum.rgb / max(accum.a, 1e-5);
    float transAlpha = clamp(1.0 - reveal, 0.0, 1.0);
    if (uHasOpaqueTex > 0.5) {
        vec4 opq = texture(uOpaqueTex, vUV);
        vec3 blended = (accum.a <= 1e-5 && reveal >= 0.9999)
            ? opq.rgb
            : mix(opq.rgb, avgCol, transAlpha);
        FragColor = vec4(blended, opq.a);
    } else {
        if (reveal >= 0.9999 && accum.a <= 1e-5) {
            discard;
        }
        FragColor = vec4(avgCol, transAlpha);
    }
}
"""

_CHECKER_VERT = """
#version 330 core
void main() {
    vec2 quad[4] = vec2[4](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );
    gl_Position = vec4(quad[gl_VertexID], 0.999, 1.0);
}
"""

_CHECKER_FRAG = """
#version 330 core
uniform float uTilePx;
out vec4 FragColor;

void main() {
    ivec2 cell = ivec2(floor(gl_FragCoord.xy / max(4.0, uTilePx)));
    float odd = float((cell.x + cell.y) & 1);
    vec3 c0 = vec3(0.784, 0.812, 0.847); // #C8CFD8
    vec3 c1 = vec3(0.925, 0.937, 0.957); // #ECEFF4
    FragColor = vec4(mix(c0, c1, odd), 1.0);
}
"""

_BG_IMG_VERT = """
#version 330 core
out vec2 vUV;
void main() {
    vec2 quad[4] = vec2[4](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );
    vec2 p = quad[gl_VertexID];
    vUV = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    gl_Position = vec4(p, 0.999, 1.0);
}
"""

_BG_IMG_FRAG = """
#version 330 core
in vec2 vUV;
uniform sampler2D uBgTex;
uniform float uViewAspect;
uniform float uImgAspect;
out vec4 FragColor;

void main() {
    vec2 uv = vUV;
    if (uImgAspect > 0.0 && uViewAspect > 0.0) {
        if (uViewAspect > uImgAspect) {
            float scaleY = uImgAspect / uViewAspect;
            uv.y = (uv.y - 0.5) * scaleY + 0.5;
        } else {
            float scaleX = uViewAspect / uImgAspect;
            uv.x = (uv.x - 0.5) * scaleX + 0.5;
        }
    }
    FragColor = vec4(texture(uBgTex, clamp(uv, 0.0, 1.0)).rgb, 1.0);
}
"""

_DOF_VERT = """
#version 330 core
out vec2 vUV;
void main() {
    vec2 quad[4] = vec2[4](
        vec2(-1.0, -1.0),
        vec2( 1.0, -1.0),
        vec2(-1.0,  1.0),
        vec2( 1.0,  1.0)
    );
    vec2 p = quad[gl_VertexID];
    vUV = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

_COC_TILE_FRAG = """
#version 330 core
in vec2 vUV;
uniform sampler2D uDepthTex;
uniform vec2 uFullTexelSize;
uniform float uZHalfRange;
uniform float uFocusOffset;
uniform float uDofAperture;
uniform float uPxPerADpr;
uniform float uMaxCoCPx;

out vec4 FragColor;

float calcCoC(float depth) {
    if (depth > 0.9995) {
        return 0.0;
    }
    float zNdc = 2.0 * depth - 1.0;
    float zCam = -zNdc * uZHalfRange;
    return clamp(abs(zCam - uFocusOffset) * uDofAperture * uPxPerADpr, 0.0, uMaxCoCPx);
}

void main() {
    float maxCoC = 0.0;
    float minD = 1.0;
    for (int dy = -1; dy <= 2; ++dy) {
        for (int dx = -1; dx <= 2; ++dx) {
            vec2 uv = clamp(vUV + vec2(float(dx) - 0.5, float(dy) - 0.5) * uFullTexelSize, vec2(0.001), vec2(0.999));
            float d = texture(uDepthTex, uv).r;
            minD = min(minD, d);
            maxCoC = max(maxCoC, calcCoC(d));
        }
    }
    FragColor = vec4(clamp(maxCoC / max(1.0, uMaxCoCPx), 0.0, 1.0), clamp(minD, 0.0, 1.0), 0.0, 1.0);
}
"""

_DOF_FRAG = """
#version 330 core
in vec2 vUV;
uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
uniform sampler2D uCocTileTex;
uniform vec2 uTexelSize;
uniform vec2 uCocTileTexel;
uniform float uHasCocTile;
uniform float uZHalfRange;
uniform float uFocusOffset;
uniform float uDofAperture;
uniform float uPxPerADpr;
uniform float uMaxCoCPx;
uniform float uSceneMaxCoCPx;

out vec4 FragColor;

float calcCoC(float depth) {
    if (depth > 0.9995) {
        return 0.0;
    }
    float zNdc = 2.0 * depth - 1.0;
    float zCam = -zNdc * uZHalfRange;
    return clamp(abs(zCam - uFocusOffset) * uDofAperture * uPxPerADpr, 0.0, uMaxCoCPx);
}

void main() {
    vec4 centerCol = texture(uColorTex, vUV);
    float dCenter = texture(uDepthTex, vUV).r;
    float cocCenter = calcCoC(dCenter);
    float effRadius = cocCenter;

    float ign = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
    float rotAng = ign * 6.2831853;
    if (uHasCocTile > 0.5) {
        float tileMaxCoC = 0.0;
        float tileMinD = 1.0;
        for (int ty = -1; ty <= 1; ++ty) {
            for (int tx = -1; tx <= 1; ++tx) {
                vec2 tuv = clamp(vUV + vec2(float(tx), float(ty)) * uCocTileTexel, vec2(0.001), vec2(0.999));
                vec2 td = texture(uCocTileTex, tuv).rg;
                tileMaxCoC = max(tileMaxCoC, td.x * uMaxCoCPx);
                tileMinD = min(tileMinD, td.y);
            }
        }
        if (max(cocCenter, tileMaxCoC) < 0.55) {
            FragColor = centerCol;
            return;
        }
        if (tileMinD < dCenter - 0.0015) {
            effRadius = max(effRadius, tileMaxCoC);
        }
    } else {
        float searchR = min(uMaxCoCPx, max(1.5, uSceneMaxCoCPx));
        for (int k = 0; k < 12; ++k) {
            float ang = float(k) * 0.52359878 + rotAng * 0.15;
            vec2 dir = vec2(cos(ang), sin(ang));
            for (int ring = 1; ring <= 3; ++ring) {
                float radPx = searchR * (float(ring) / 3.0);
                vec2 uvTap = clamp(vUV + dir * radPx * uTexelSize, vec2(0.001), vec2(0.999));
                float dTap = texture(uDepthTex, uvTap).r;
                if (dTap < dCenter - 0.0015) {
                    float cTap = calcCoC(dTap);
                    if (radPx <= cTap + 1.5) {
                        effRadius = max(effRadius, cTap);
                    }
                }
            }
        }
    }

    if (effRadius < 0.55) {
        FragColor = centerCol;
        return;
    }

    vec4 acc = vec4(0.0);
    const int N_TAPS = 28;
    for (int i = 0; i < N_TAPS; ++i) {
        float rNorm = sqrt((float(i) + 0.5) / float(N_TAPS));
        float theta = (float(i) + 0.5) * 2.39996323 + rotAng;
        float distPx = rNorm * effRadius;
        vec2 off = vec2(cos(theta), sin(theta)) * distPx * uTexelSize;
        vec2 uvTap = clamp(vUV + off, vec2(0.001), vec2(0.999));
        vec4 sCol = texture(uColorTex, uvTap);
        float dTap = texture(uDepthTex, uvTap).r;
        float cocTap = calcCoC(dTap);
        float tapCoC = (dTap < dCenter - 0.0015) ? cocTap : cocCenter;
        float w = smoothstep(distPx - 1.0, distPx + 1.0, tapCoC);
        acc += mix(centerCol, sCol, w);
    }
    FragColor = acc / float(N_TAPS);
}
"""


def colorbar_card_origin(
    colorbar_pos: Any,
    fx0: float,
    fy0: float,
    fw: float,
    fh: float,
    box_w: float,
    box_h: float,
    sc: float,
) -> tuple[float, float]:
    """Top-left corner of the colorbar card inside the render frame ``(fx0, fy0, fw, fh)``.

    ``colorbar_pos=None`` keeps the default right-middle anchor; a normalized ``(u, v)`` places the
    card at ``fx0 + u * fw, fy0 + v * fh`` clamped so the whole card stays inside the frame.
    """
    uv = normalize_overlay_pos(colorbar_pos)
    if uv is None:
        return fx0 + fw - box_w - 14.0 * sc, fy0 + max(48.0 * sc, (fh - box_h) * 0.5)
    margin = 4.0 * sc
    x_hi = max(fx0 + margin, fx0 + fw - box_w - margin)
    y_hi = max(fy0 + margin, fy0 + fh - box_h - margin)
    return (
        max(fx0 + margin, min(x_hi, fx0 + uv[0] * fw)),
        max(fy0 + margin, min(y_hi, fy0 + uv[1] * fh)),
    )


def draw_checkerboard(painter: QPainter, rect: QRectF, tile_px: int = 12) -> None:
    """Paint an alternating transparency checkerboard mosaic inside ``rect``."""
    step = max(4, int(tile_px))
    painter.save()
    painter.setClipRect(rect)
    painter.fillRect(rect, QColor("#ECEFF4"))
    dark_sq = QColor("#C8CFD8")
    x0 = int(math.floor(rect.left()))
    y0 = int(math.floor(rect.top()))
    x1 = int(math.ceil(rect.right()))
    y1 = int(math.ceil(rect.bottom()))
    row_start = 0
    for y in range(y0, y1, step):
        col_odd = row_start & 1
        for x in range(x0 + (col_odd * step), x1, step * 2):
            painter.fillRect(QRectF(x, y, step, step), dark_sq)
        row_start += 1
    painter.restore()


def draw_cover_pixmap(painter: QPainter, target: QRectF, pixmap: QPixmap) -> None:
    """Paint ``pixmap`` scaled cleanly with centered cover-crop to fill ``target``."""
    if pixmap.isNull() or target.width() <= 0.0 or target.height() <= 0.0:
        return
    pw = float(pixmap.width())
    ph = float(pixmap.height())
    if pw <= 0.0 or ph <= 0.0:
        return
    view_aspect = float(target.width()) / float(target.height())
    img_aspect = pw / ph
    if view_aspect > img_aspect:
        src_w = pw
        src_h = pw / view_aspect
        sx = 0.0
        sy = (ph - src_h) * 0.5
    else:
        src_h = ph
        src_w = ph * view_aspect
        sx = (pw - src_w) * 0.5
        sy = 0.0
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    painter.drawPixmap(target, pixmap, QRectF(sx, sy, src_w, src_h))
    painter.restore()


def _compile_program(vert_src: str, frag_src: str) -> int:
    vs = gl.glCreateShader(gl.GL_VERTEX_SHADER)
    gl.glShaderSource(vs, vert_src)
    gl.glCompileShader(vs)
    if gl.glGetShaderiv(vs, gl.GL_COMPILE_STATUS) != gl.GL_TRUE:
        err = gl.glGetShaderInfoLog(vs).decode("utf-8", errors="replace")
        gl.glDeleteShader(vs)
        raise RuntimeError(f"Vertex shader compile failed: {err}")

    fs = gl.glCreateShader(gl.GL_FRAGMENT_SHADER)
    gl.glShaderSource(fs, frag_src)
    gl.glCompileShader(fs)
    if gl.glGetShaderiv(fs, gl.GL_COMPILE_STATUS) != gl.GL_TRUE:
        err = gl.glGetShaderInfoLog(fs).decode("utf-8", errors="replace")
        gl.glDeleteShader(vs)
        gl.glDeleteShader(fs)
        raise RuntimeError(f"Fragment shader compile failed: {err}")

    prog = gl.glCreateProgram()
    gl.glAttachShader(prog, vs)
    gl.glAttachShader(prog, fs)
    gl.glLinkProgram(prog)
    gl.glDeleteShader(vs)
    gl.glDeleteShader(fs)
    if gl.glGetProgramiv(prog, gl.GL_LINK_STATUS) != gl.GL_TRUE:
        err = gl.glGetProgramInfoLog(prog).decode("utf-8", errors="replace")
        gl.glDeleteProgram(prog)
        raise RuntimeError(f"Shader program link failed: {err}")
    return int(prog)


class _ViewportOverlay(QWidget):
    """Transparent HiDPI overlay drawing Blender preview, HUD pill, axes gizmo, scale bar & labels."""

    def __init__(self, viewport: AtomicGLViewport) -> None:
        super().__init__(viewport)
        self._vp_ref = weakref.ref(viewport)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)

    @property
    def _vp(self) -> AtomicGLViewport | None:
        return self._vp_ref()

    def paintEvent(self, _event: Any) -> None:
        cw = max(1, self.width())
        ch = max(1, self.height())
        painter = QPainter(self)
        self.paint_onto(painter, cw, ch, include_active_pixmap=True)

    def paint_onto(
        self,
        painter: QPainter,
        cw: int,
        ch: int,
        *,
        include_active_pixmap: bool = True,
        for_export: bool = False,
        scene_override: ViewportScene | None = None,
        dark_bg_override: bool | None = None,
        export_full_frame: bool = False,
    ) -> None:
        vp = self._vp
        if vp is None:
            return
        scene = scene_override if scene_override is not None else vp.scene
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = (0.0, 0.0, float(cw), float(ch)) if export_full_frame else vp.frame_rect()
        dark_bg = (
            bool(dark_bg_override)
            if dark_bg_override is not None
            else (scene.dark_backdrop if scene is not None else vp.dark_backdrop)
        )
        hud_dark_bg = (
            bool(dark_bg_override)
            if dark_bg_override is not None
            else bool(dark_bg and vp.backdrop_mode != "transparent")
        )
        sc = (
            max(0.75, min(float(cw), float(ch)) / 720.0)
            if export_full_frame
            else max(0.85, min(1.25, float(getattr(vp, "ui_scale", 1.0))))
        )
        eff_res_w = max(1, int(cw)) if export_full_frame else vp.res_w
        eff_res_h = max(1, int(ch)) if export_full_frame else vp.res_h

        # 1. Fallback image or settled Blender Cycles Auto-Preview inside camera frame
        active_pm = vp.active_overlay_pixmap() if include_active_pixmap else None
        if active_pm is not None and not active_pm.isNull() and rect is not None:
            fx0, fy0, fw, fh = rect
            frame_qrect = QRectF(fx0, fy0, fw, fh)
            if vp.backdrop_mode == "dark":
                painter.fillRect(frame_qrect, QColor("#0E1216"))
            elif vp.backdrop_mode == "white":
                painter.fillRect(frame_qrect, QColor("#FFFFFF"))
            elif vp.backdrop_mode == "image" and vp._custom_bg_pixmap is not None and not vp._custom_bg_pixmap.isNull():
                draw_cover_pixmap(painter, frame_qrect, vp._custom_bg_pixmap)
            else:
                draw_checkerboard(painter, frame_qrect)
            painter.drawPixmap(frame_qrect, active_pm, QRectF(0, 0, active_pm.width(), active_pm.height()))

        if vp.emblem_mode:
            return

        # 2. Studio render-frame passepartout & viewfinder border (strictly outside frame_rect; never exported)
        if not for_export:
            vp._render_frame_pill_rect = None
        if (
            rect is not None
            and not for_export
            and (bool(getattr(vp, "show_render_frame", True)) or (scene is not None and scene.show_output_mask))
        ):
            self._paint_render_frame_guide(painter, vp, rect, cw, ch, dark_bg, sc)

        if not for_export:
            vp._hover_ring_rect = None
            vp._hover_chip_rect = None
            vp._fps_badge_rect = None
            vp._measurement_hud_rect = None

        if scene is None or (not export_full_frame and vp.has_blender_preview() and vp._preview_has_baked_overlays):
            if not for_export:
                vp._ann_hit_rects = []
                vp._legend_hit_rect = None
                vp._colorbar_hit_rect = None
                vp._axes_hit_rect = None
                vp._scale_bar_hit_rect = None
                self._paint_edit_layer(painter, vp, cw, ch, sc)
            return

        # 3. Atom labels + selection rings + measurement callout when showing live GL scene (or labels)
        if not for_export:
            vp._ann_hit_rects = []
            vp._legend_hit_rect = None
            vp._colorbar_hit_rect = None
            vp._axes_hit_rect = None
            vp._scale_bar_hit_rect = None
        if rect is not None:
            fx0, fy0, fw, fh = rect
            cx0 = fx0 + fw * 0.5
            cy0 = fy0 + fh * 0.5
            px_per_a = scene.ortho_px_per_a(fw, fh, eff_res_w, eff_res_h)
            right, up, back = quat_to_axes(scene.quat)
            show_sel_ring = bool(scene.show_selection_highlight and scene.selected_atoms)
            draw_sel_rings = bool(export_full_frame or vp.has_blender_preview()) and show_sel_ring
            if scene.show_atoms and len(scene.positions) > 0 and (scene.show_labels or draw_sel_rings):
                rel = scene.positions - scene.target
                az = rel @ back
                use_persp_ov = str(getattr(scene, "camera_type", "ORTHO")).upper() == "PERSP"
                if not use_persp_ov:
                    ax = cx0 + (rel @ right) * px_per_a
                    ay = cy0 - (rel @ up) * px_per_a
                alphas_ov = getattr(scene, "atom_alphas", None)
                has_alphas_ov = alphas_ov is not None and len(alphas_ov) == len(scene.positions)
                rgb_ov = _scene_atom_rgb_f32(scene) if (scene.show_labels and (for_export or not vp.is_interacting)) else None
                for idx in sorted(range(len(scene.positions)), key=lambda i: float(az[i])):
                    if has_alphas_ov and float(alphas_ov[idx]) <= 0.005:
                        continue
                    if use_persp_ov:
                        proj = scene.project_point_px(scene.positions[idx], fw, fh, eff_res_w, eff_res_h)
                        if proj is None:
                            continue
                        sx = fx0 + proj[0]
                        sy = fy0 + proj[1]
                        eff_ppa = proj[2]
                    else:
                        sx, sy = float(ax[idx]), float(ay[idx])
                        eff_ppa = px_per_a
                    diam_px = max(2.0, 2.0 * float(scene.radii[idx]) * eff_ppa)
                    if draw_sel_rings and idx in scene.selected_atoms and diam_px >= 6.0:
                        r_ring = diam_px * 0.5 + 1.0
                        painter.setPen(QPen(QColor(214, 226, 240, 215), max(1.1, min(1.8, diam_px * 0.025))))
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.drawEllipse(QPointF(sx, sy), r_ring, r_ring)
                    if scene.show_labels and diam_px >= 10.0 and (for_export or not vp.is_interacting):
                        lbl = atom_label(idx, scene.symbols[idx])
                        px_sz = max(10, min(18 if export_full_frame else 16, int(round(diam_px * 0.30 * sc))))
                        font = QFont("Segoe UI")
                        font.setPixelSize(px_sz)
                        font.setBold(True)
                        painter.setFont(font)
                        if rgb_ov is not None and idx < len(rgb_ov):
                            r_c, g_c, b_c = float(rgb_ov[idx, 0]), float(rgb_ov[idx, 1]), float(rgb_ov[idx, 2])
                        else:
                            r_c, g_c, b_c = _hex_to_rgb01(scene.colors[idx])
                        alum = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
                        fg_col = QColor(17, 24, 39, 245) if alum > 0.61 else QColor(248, 250, 252, 245)
                        painter.setPen(fg_col)
                        painter.drawText(QRectF(sx - 30.0 * sc, sy - 11.0 * sc, 60.0 * sc, 22.0 * sc), Qt.AlignmentFlag.AlignCenter, lbl)

            if scene.show_measure_overlay and len(scene.selection_order) in (2, 3, 4):
                self._paint_measurement_callout(
                    painter,
                    scene,
                    cx0,
                    cy0,
                    px_per_a,
                    right,
                    up,
                    fx0,
                    fy0,
                    fw,
                    fh,
                    hud_dark_bg,
                    sc,
                    res_w=eff_res_w,
                    res_h=eff_res_h,
                )

            if getattr(scene, "annotations", None):
                self._paint_annotations(
                    painter,
                    scene,
                    cx0,
                    cy0,
                    px_per_a,
                    right,
                    up,
                    fx0,
                    fy0,
                    fw,
                    fh,
                    hud_dark_bg,
                    sc,
                    res_w=eff_res_w,
                    res_h=eff_res_h,
                    record_hits=not for_export,
                )

            hud_bounds = (0.0, 0.0, float(cw), float(ch)) if export_full_frame else vp._hud_bounds()
            if scene.show_axes:
                hx0, hy0, hw, hh = hud_bounds
                a_rect = self._paint_axes_gizmo(painter, scene, hx0, hy0, hw, hh, hud_dark_bg, sc)
                if not for_export:
                    vp._axes_hit_rect = a_rect

            if getattr(scene, "show_legend", False):
                hx0, hy0, hw, hh = hud_bounds
                l_rect = self._paint_legend(
                    painter,
                    scene,
                    hx0,
                    hy0,
                    hw,
                    hh,
                    hud_dark_bg,
                    sc,
                    force_uv_pos=bool(export_full_frame),
                )
                if not for_export:
                    vp._legend_hit_rect = l_rect

            if getattr(scene, "colormap_info", None) is not None:
                cb_rect = self._paint_colorbar(
                    painter,
                    scene,
                    fx0,
                    fy0,
                    fw,
                    fh,
                    hud_dark_bg,
                    sc,
                    highlight=bool(not for_export and vp._dragging and vp._drag_mode == "colorbar"),
                )
                if not for_export:
                    vp._colorbar_hit_rect = cb_rect

            if scene.show_scale_bar:
                sb_rect = self._paint_scale_bar(
                    painter,
                    scene,
                    fx0,
                    fy0,
                    fw,
                    fh,
                    px_per_a,
                    hud_dark_bg,
                    sc,
                    cw=cw,
                    ch=ch,
                    res_w=eff_res_w,
                    res_h=eff_res_h,
                    export_full_frame=export_full_frame,
                )
                if not for_export:
                    vp._scale_bar_hit_rect = sb_rect

            if include_active_pixmap and not for_export and vp._hovered_atom_idx is not None and not vp._interacting and not vp._dragging and scene.show_atoms:
                self._paint_hover_highlight_and_chip(painter, scene, fx0, fy0, fw, fh, cw, ch, hud_dark_bg, sc)

            if include_active_pixmap and not for_export and vp.show_fps_overlay and vp._fps_text:
                self._paint_fps_badge(painter, scene, fx0, fy0, fw, fh, cw, ch, hud_dark_bg, sc)

            if include_active_pixmap and not for_export and vp._measurement_hud_text:
                self._paint_measurement_hud(painter, vp, cw, ch, hud_dark_bg, sc)

        if not for_export:
            self._paint_edit_layer(painter, vp, cw, ch, sc)

        if not for_export and vp.box_select_rect is not None:
            self._paint_box_select(painter, vp.box_select_rect)

        if not for_export:
            def _rsig(r: QRectF | None) -> tuple[int, int, int, int] | None:
                if r is None or r.isNull():
                    return None
                return (round(r.x() / 2.0), round(r.y() / 2.0), round(r.width() / 2.0), round(r.height() / 2.0))

            cur_sig = (_rsig(vp._axes_hit_rect), _rsig(vp._scale_bar_hit_rect))
            if cur_sig != getattr(vp, "_last_hud_bounds_sig", None):
                vp._last_hud_bounds_sig = cur_sig
                QTimer.singleShot(0, vp, vp.hud_bounds_changed.emit)

    def _paint_edit_layer(self, painter: QPainter, vp: AtomicGLViewport, cw: int, ch: int, sc: float) -> None:
        """Editing chrome: 1px seafoam frame, fixed-atom markers, and the Move gizmo with its Δ readout."""
        scene = vp.scene
        if vp.edit_frame_visible:
            painter.save()
            painter.setPen(QPen(QColor("#3E4F61"), 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(QRectF(0.5, 0.5, max(1.0, cw - 1.0), max(1.0, ch - 1.0)))
            painter.restore()
        if scene is None:
            return
        rect = vp.frame_rect()
        if rect is None:
            return
        fx0, fy0, fw, fh = rect
        n = len(scene.positions)
        fixed = [i for i in vp.fixed_atom_indices if 0 <= i < n]
        if fixed and vp.show_fixed_markers and scene.show_atoms and len(fixed) <= FIXED_MARKER_LIMIT:
            self._paint_fixed_markers(painter, vp, scene, fixed, fx0, fy0, fw, fh, sc)
        if vp.active_tool == "move" and vp.edit_gizmo is not None:
            self._paint_move_gizmo(painter, vp, cw, ch, sc)
        if vp.ghost_preview is not None:
            self._paint_ghost_preview(painter, vp, scene, fx0, fy0, fw, fh, sc)

    @staticmethod
    def _paint_ghost_preview(
        painter: QPainter,
        vp: AtomicGLViewport,
        scene: ViewportScene,
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        sc: float,
    ) -> None:
        """Staged agent edit: dashed rings for added atoms, crosses for deleted ones, arrows for moves."""
        ghost = vp.ghost_preview
        n = len(scene.positions)
        accent = QColor(PALETTE["accent"])
        danger = QColor(PALETTE["danger"])

        def project(pt: Any) -> tuple[float, float, float] | None:
            proj = scene.project_point_px(np.asarray(pt, dtype=np.float64), fw, fh, vp.res_w, vp.res_h)
            if proj is None:
                return None
            return fx0 + proj[0], fy0 + proj[1], float(proj[2])

        painter.save()
        font = QFont("Segoe UI")
        font.setPixelSize(max(9, round(10 * sc)))
        font.setBold(True)
        painter.setFont(font)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # Deleted: red cross over the atom
        painter.setPen(QPen(danger, max(1.4, 1.8 * sc), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for i in ghost.deleted:
            if not 0 <= i < n:
                continue
            p = project(scene.positions[i])
            if p is None:
                continue
            half = max(3.0, min(9.0 * sc, float(scene.radii[i]) * p[2] * 0.6))
            painter.drawLine(QPointF(p[0] - half, p[1] - half), QPointF(p[0] + half, p[1] + half))
            painter.drawLine(QPointF(p[0] - half, p[1] + half), QPointF(p[0] + half, p[1] - half))
        # Substituted: dashed ring with the new element
        painter.setPen(QPen(accent, max(1.2, 1.5 * sc), Qt.PenStyle.DashLine))
        for i, sym in ghost.swapped:
            if not 0 <= i < n:
                continue
            p = project(scene.positions[i])
            if p is None:
                continue
            r = max(5.0, float(scene.radii[i]) * p[2] + 2.0)
            painter.drawEllipse(QPointF(p[0], p[1]), r, r)
            painter.drawText(QRectF(p[0] + r * 0.7, p[1] - r - 12.0 * sc, 32.0 * sc, 14.0 * sc), Qt.AlignmentFlag.AlignLeft, sym)
        # Moved: arrow from the current to the proposed position, dashed ring at the target
        for start, end in ghost.moved:
            a, b = project(start), project(end)
            if a is None or b is None:
                continue
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = float(np.hypot(dx, dy))
            painter.setPen(QPen(accent, max(1.2, 1.5 * sc), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            if length >= 3.0:
                ux, uy = dx / length, dy / length
                head = min(8.0 * sc, length * 0.4)
                painter.drawLine(QPointF(a[0], a[1]), QPointF(b[0], b[1]))
                painter.drawLine(QPointF(b[0], b[1]), QPointF(b[0] - ux * head - uy * head * 0.5, b[1] - uy * head + ux * head * 0.5))
                painter.drawLine(QPointF(b[0], b[1]), QPointF(b[0] - ux * head + uy * head * 0.5, b[1] - uy * head - ux * head * 0.5))
            painter.setPen(QPen(accent, max(1.0, 1.2 * sc), Qt.PenStyle.DashLine))
            painter.drawEllipse(QPointF(b[0], b[1]), max(4.0, 0.7 * b[2]), max(4.0, 0.7 * b[2]))
        # Added: dashed seafoam ring sized like the element, labelled
        painter.setPen(QPen(accent, max(1.4, 1.8 * sc), Qt.PenStyle.DashLine))
        radii = vp.ghost_added_radii
        for k, (pos, sym) in enumerate(ghost.added):
            p = project(pos)
            if p is None:
                continue
            r = max(5.0, (radii[k] if k < len(radii) else 0.5) * p[2])
            painter.drawEllipse(QPointF(p[0], p[1]), r, r)
            painter.drawText(QRectF(p[0] - 16.0 * sc, p[1] - 7.0 * sc, 32.0 * sc, 14.0 * sc), Qt.AlignmentFlag.AlignCenter, sym)
        painter.restore()

    @staticmethod
    def _paint_fixed_markers(
        painter: QPainter,
        vp: AtomicGLViewport,
        scene: ViewportScene,
        indices: list[int],
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        sc: float,
    ) -> None:
        """Draw padlock (F F F) or axis-mask pill (F F T, etc.) badges on fixed atoms."""
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        body_fill = QColor("#D9A85E")
        outline = QColor("#11161C")
        partial_border = QColor("#5CD2C8")
        shackle_pen = QPen(outline, max(1.6, 1.8 * sc), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        shackle_hi = QPen(body_fill, max(1.0, 1.15 * sc), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        body_pen = QPen(outline, max(0.9, 1.0 * sc))
        axes_map = getattr(vp, "fixed_atom_axes", {}) or {}
        badge_font = QFont("Consolas")
        badge_font.setPixelSize(max(7, round(8.5 * sc)))
        badge_font.setBold(True)
        bfm = QFontMetrics(badge_font)
        alphas = getattr(scene, "atom_alphas", None)
        has_alphas = alphas is not None and len(alphas) == len(scene.positions)
        for i in indices:
            if has_alphas and float(alphas[i]) <= 0.005:
                continue
            proj = scene.project_point_px(scene.positions[i], fw, fh, vp.res_w, vp.res_h)
            if proj is None:
                continue
            r_px = float(scene.radii[i]) * float(proj[2])
            if r_px < 4.0:  # atoms smaller than a few px get no marker
                continue
            sx, sy = fx0 + proj[0], fy0 + proj[1]
            mask = axes_map.get(i, (True, True, True))
            if not all(mask):
                tag = "".join("F" if f else "T" for f in mask)
                tw = float(bfm.horizontalAdvance(tag)) + 6.0 * sc
                th = float(bfm.height()) + 2.0 * sc
                pill = QRectF(sx - tw * 0.5, sy + max(1.0, r_px * 0.25) - th * 0.35, tw, th)
                painter.setPen(QPen(partial_border, max(1.0, 1.1 * sc)))
                painter.setBrush(outline)
                painter.drawRoundedRect(pill, 2.5 * sc, 2.5 * sc)
                painter.setFont(badge_font)
                painter.setPen(body_fill)
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag)
                continue
            # Scale padlock gently with atom radius, capped so dense slabs remain legible
            bw = min(9.0 * sc, max(5.2, r_px * 0.44))
            bh = bw * 0.78
            sh_r = bw * 0.28
            cx = sx
            by = sy + r_px * 0.28 - bh * 0.35
            # Shackle arch above lock body
            sh_rect = QRectF(cx - sh_r, by - sh_r * 1.45, sh_r * 2.0, sh_r * 2.2)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(shackle_pen)
            painter.drawArc(sh_rect, 0, 180 * 16)
            painter.setPen(shackle_hi)
            painter.drawArc(sh_rect, 0, 180 * 16)
            # Rounded lock body
            body_rect = QRectF(cx - bw * 0.5, by, bw, bh)
            painter.setPen(body_pen)
            painter.setBrush(body_fill)
            painter.drawRoundedRect(body_rect, 1.4 * sc, 1.4 * sc)
            # Tiny keyhole dot for instant recognition
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(outline)
            kr = max(0.9, bw * 0.12)
            painter.drawEllipse(QPointF(cx, by + bh * 0.50), kr, kr)
        painter.restore()

    @staticmethod
    def _paint_move_gizmo(painter: QPainter, vp: AtomicGLViewport, cw: int, ch: int, sc: float) -> None:
        geo = vp.gizmo_screen_geometry()
        gz = vp.edit_gizmo
        if geo is None or gz is None:
            return
        origin, tips, _vecs = geo
        active = vp._gizmo_drag_axis if vp._gizmo_drag_axis is not None else vp._gizmo_hover_axis
        painter.save()
        o = QPointF(float(origin[0]), float(origin[1]))
        # Back-to-front by screen length so foreshortened axes do not cover the long ones
        order = sorted(range(3), key=lambda k: float(np.linalg.norm(tips[k] - origin)))
        font = QFont("Segoe UI")
        font.setPixelSize(max(10, round(11 * sc)))
        font.setBold(True)
        painter.setFont(font)
        for k in order:
            tip = QPointF(float(tips[k][0]), float(tips[k][1]))
            vec = tips[k] - origin
            length = float(np.linalg.norm(vec))
            if length < 4.0:
                continue
            col = QColor(GIZMO_AXIS_COLORS[k])
            hot = active == k
            if hot:
                col = col.lighter(135)
            elif active is not None:
                col.setAlpha(150)
            width = (3.0 if hot else 2.2) * sc
            painter.setPen(QPen(col, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            ux, uy = vec[0] / length, vec[1] / length
            head = min(11.0 * sc, length * 0.35)
            base = QPointF(tip.x() - ux * head, tip.y() - uy * head)
            painter.drawLine(o, base)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(col)
            half_w = head * 0.42
            painter.drawPolygon(
                QPolygonF(
                    [
                        tip,
                        QPointF(base.x() - uy * half_w, base.y() + ux * half_w),
                        QPointF(base.x() + uy * half_w, base.y() - ux * half_w),
                    ]
                )
            )
            painter.setPen(col)
            lx, ly = tip.x() + ux * 9.0 * sc, tip.y() + uy * 9.0 * sc
            painter.drawText(QRectF(lx - 10.0 * sc, ly - 8.0 * sc, 20.0 * sc, 16.0 * sc), Qt.AlignmentFlag.AlignCenter, gz["labels"][k])
        painter.setPen(QPen(QColor(PALETTE["text"]), 1.2 * sc))
        painter.setBrush(QColor(PALETTE["panel"]))
        painter.drawEllipse(o, 3.4 * sc, 3.4 * sc)

        if vp.edit_readout:
            fm = QFontMetricsF(font)
            text_w = fm.horizontalAdvance(vp.edit_readout)
            pad_x, h = 8.0 * sc, 20.0 * sc
            chip_w = text_w + 2 * pad_x
            cx = max(4.0, min(max(4.0, cw - chip_w - 4.0), o.x() + 12.0 * sc))
            cy = max(4.0, min(max(4.0, ch - h - 4.0), o.y() + 12.0 * sc))
            chip = QRectF(cx, cy, chip_w, h)
            bg = QColor(PALETTE["card"])
            bg.setAlpha(236)
            painter.setPen(QPen(QColor(PALETTE["border_strong"]), 1.0))
            painter.setBrush(bg)
            painter.drawRoundedRect(chip, 6.0 * sc, 6.0 * sc)
            painter.setPen(QColor(PALETTE["text"]))
            painter.drawText(chip, Qt.AlignmentFlag.AlignCenter, vp.edit_readout)
        painter.restore()

    @staticmethod
    def _paint_colorbar(
        painter: QPainter,
        scene: ViewportScene,
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        dark_bg: bool,
        sc: float,
        *,
        highlight: bool = False,
    ) -> QRectF | None:
        """Paint the ``color_by`` colorbar card and return its rect (the drag hit area)."""
        info = getattr(scene, "colormap_info", None)
        if not info or len(info) < 3:
            return None
        from PySide6.QtGui import QLinearGradient
        from atmos_studio.core.color_by import colormap_hex_array, format_colorbar_tick

        cmap_name = str(info[0])
        lo_v = float(info[1])
        hi_v = float(info[2])
        title = str(info[3]) if len(info) >= 4 and info[3] else "Z (Å)"

        bar_w = max(10.0, 13.0 * sc)
        bar_h = max(84.0, min(180.0 * sc, fh * 0.34))
        pad = 10.0 * sc
        lbl_font = QFont()
        lbl_font.setPixelSize(max(10, int(round(11.0 * sc))))
        title_font = QFont(lbl_font)
        title_font.setWeight(QFont.Weight.DemiBold)
        fm = QFontMetricsF(lbl_font)
        fm_t = QFontMetricsF(title_font)

        mid_v = 0.5 * (lo_v + hi_v)
        t_hi = format_colorbar_tick(hi_v, lo_v, hi_v)
        t_mid = format_colorbar_tick(mid_v, lo_v, hi_v)
        t_lo = format_colorbar_tick(lo_v, lo_v, hi_v)
        tick_w = max(fm.horizontalAdvance(t_hi), fm.horizontalAdvance(t_mid), fm.horizontalAdvance(t_lo))
        title_w = fm_t.horizontalAdvance(title)
        title_h = fm_t.height()

        box_w = max(title_w, bar_w + 8.0 * sc + tick_w) + 2.0 * pad
        box_h = title_h + 6.0 * sc + bar_h + 2.0 * pad
        bx0, by0 = colorbar_card_origin(getattr(scene, "colorbar_pos", None), fx0, fy0, fw, fh, box_w, box_h, sc)

        painter.save()
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            bg_col = QColor(18, 24, 30, 206) if dark_bg else QColor(248, 250, 252, 224)
            bd_col = QColor(51, 65, 79, 230) if dark_bg else QColor(100, 116, 139, 180)
            if highlight:
                bd_col = QColor(82, 155, 151, 235)
            fg_col = QColor(235, 242, 246, 240) if dark_bg else QColor(17, 24, 39, 255)
            painter.setBrush(bg_col)
            painter.setPen(QPen(bd_col, 1.0))
            painter.drawRoundedRect(QRectF(bx0, by0, box_w, box_h), 7.0 * sc, 7.0 * sc)

            painter.setFont(title_font)
            painter.setPen(fg_col)
            painter.drawText(QRectF(bx0 + pad, by0 + pad * 0.75, box_w - 2.0 * pad, title_h + 2.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)

            gx0 = bx0 + pad
            gy0 = by0 + pad * 0.75 + title_h + 6.0 * sc
            grad = QLinearGradient(gx0, gy0 + bar_h, gx0, gy0)
            stops = colormap_hex_array(cmap_name, np.linspace(0.0, 1.0, 9))
            for k, hx in enumerate(stops):
                grad.setColorAt(k / float(len(stops) - 1), QColor(hx))
            painter.setBrush(grad)
            painter.setPen(QPen(bd_col, 0.8))
            painter.drawRoundedRect(QRectF(gx0, gy0, bar_w, bar_h), 3.0 * sc, 3.0 * sc)

            painter.setFont(lbl_font)
            painter.setPen(fg_col)
            tx = gx0 + bar_w + 7.0 * sc
            lbl_h = fm.height() + 2.0
            tick_specs = (
                (gy0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, t_hi),
                (gy0 + 0.5 * bar_h - 0.5 * lbl_h, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, t_mid),
                (gy0 + bar_h - lbl_h, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, t_lo),
            )
            for ty, align, lbl in tick_specs:
                painter.drawText(QRectF(tx, ty, tick_w + 4.0, lbl_h), align, lbl)
        finally:
            painter.restore()
        return QRectF(bx0, by0, box_w, box_h)

    @staticmethod
    def _paint_box_select(painter: QPainter, box: QRectF) -> None:
        painter.save()
        try:
            edge = QColor(PALETTE["accent_ring"])
            fill = QColor(PALETTE["accent_ring"])
            fill.setAlpha(36)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            painter.setPen(QPen(edge, 1.0))
            painter.setBrush(fill)
            painter.drawRect(box.adjusted(0.5, 0.5, -0.5, -0.5))
        finally:
            painter.restore()

    def _paint_render_frame_guide(
        self,
        painter: QPainter,
        vp: AtomicGLViewport,
        rect: tuple[float, float, float, float],
        cw: int,
        ch: int,
        dark_bg: bool,
        sc: float,
    ) -> None:
        fx0, fy0, fw, fh = rect
        cw_f = float(cw)
        ch_f = float(ch)
        painter.save()
        try:
            # 1. Subtle outer passepartout matte strictly outside frame_rect (zero distracting hatch)
            is_dark = bool(dark_bg and vp.backdrop_mode == "dark")
            mask_col = QColor(4, 6, 9, 68) if is_dark else QColor(15, 20, 28, 34)
            strips = (
                QRectF(0.0, 0.0, cw_f, max(0.0, fy0)),
                QRectF(0.0, fy0 + fh, cw_f, max(0.0, ch_f - (fy0 + fh))),
                QRectF(0.0, fy0, max(0.0, fx0), fh),
                QRectF(fx0 + fw, fy0, max(0.0, cw_f - (fx0 + fw)), fh),
            )
            for strip in strips:
                if strip.width() > 0.5 and strip.height() > 0.5:
                    painter.fillRect(strip, mask_col)

            # 2. Calm neutral viewfinder hairline + subtle L-corner crop marks strictly outside frame_rect
            outer_rect = QRectF(fx0 - 0.5, fy0 - 0.5, fw + 1.0, fh + 1.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            border_col = QColor(186, 202, 214, 64) if is_dark else QColor(51, 65, 85, 64)
            painter.setPen(QPen(border_col, 1.0))
            painter.drawRect(outer_rect)

            tick = max(8.0, min(10.0, min(fw, fh) * 0.032)) * max(0.85, min(1.25, sc))
            tick_col = QColor(124, 198, 192, 135) if is_dark else QColor(45, 114, 111, 135)
            painter.setPen(QPen(tick_col, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap))
            x0, y0 = outer_rect.left(), outer_rect.top()
            x1, y1 = outer_rect.right(), outer_rect.bottom()
            # Top-left, top-right, bottom-left, bottom-right L-ticks
            painter.drawLine(QPointF(x0, y0), QPointF(x0 + tick, y0))
            painter.drawLine(QPointF(x0, y0), QPointF(x0, y0 + tick))
            painter.drawLine(QPointF(x1, y0), QPointF(x1 - tick, y0))
            painter.drawLine(QPointF(x1, y0), QPointF(x1, y0 + tick))
            painter.drawLine(QPointF(x0, y1), QPointF(x0 + tick, y1))
            painter.drawLine(QPointF(x0, y1), QPointF(x0, y1 - tick))
            painter.drawLine(QPointF(x1, y1), QPointF(x1 - tick, y1))
            painter.drawLine(QPointF(x1, y1), QPointF(x1, y1 - tick))
            vp._render_frame_pill_rect = None
        finally:
            painter.restore()

    def _paint_hover_highlight_and_chip(
        self,
        painter: QPainter,
        scene: ViewportScene,
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        cw: int,
        ch: int,
        dark_bg: bool,
        sc: float,
    ) -> None:
        vp = self._vp
        if vp is None:
            return
        idx = vp._hovered_atom_idx
        if idx is None or not (0 <= idx < len(scene.positions)):
            return
        alphas_ov = getattr(scene, "atom_alphas", None)
        if alphas_ov is not None and idx < len(alphas_ov) and float(alphas_ov[idx]) <= 0.005:
            return
        proj = scene.project_point_px(scene.positions[idx], fw, fh, vp.res_w, vp.res_h)
        if proj is None:
            return
        lx, ly, px_per_a, _dz = proj
        sx = fx0 + lx
        sy = fy0 + ly
        r_px = max(7.0, float(scene.radii[idx]) * px_per_a)
        ring_r = r_px + 3.0 * sc
        vp._hover_ring_rect = QRectF(sx - ring_r, sy - ring_r, ring_r * 2.0, ring_r * 2.0)

        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(214, 226, 240, 195) if dark_bg else QColor(42, 68, 96, 210), 1.3 * sc))
        painter.drawEllipse(QPointF(sx, sy), r_px + 2.0 * sc, r_px + 2.0 * sc)

        sym = str(scene.symbols[idx])
        lbl = atom_label(idx, sym)
        # During playback the drawn position may lie between frames; report the source frame's value.
        exact = scene.positions if scene.source_positions is None else scene.source_positions
        x_a, y_a, z_a = (float(v) for v in exact[idx])
        line1 = f"{lbl} · #{idx}"
        line2 = f"({x_a:.2f}, {y_a:.2f}, {z_a:.2f}) Å"
        vp._last_hover_chip_text = f"{line1}\n{line2}"

        f1 = QFont("Segoe UI")
        f1.setPixelSize(max(10, round(12.0 * sc)))
        f1.setWeight(QFont.Weight.DemiBold)
        f1.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        f2 = QFont("Segoe UI")
        f2.setPixelSize(max(10, round(10.5 * sc)))
        f2.setWeight(QFont.Weight.Normal)
        f2.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)

        fm1 = QFontMetrics(f1)
        fm2 = QFontMetrics(f2)
        pad_x = 10.0 * sc
        pad_y = 6.0 * sc
        gap_y = 2.0 * sc
        chip_w = max(fm1.horizontalAdvance(line1), fm2.horizontalAdvance(line2)) + pad_x * 2.0
        chip_h = fm1.height() + gap_y + fm2.height() + pad_y * 2.0

        pref_x = sx + r_px + 12.0 * sc
        if pref_x + chip_w > cw - 10.0 * sc:
            pref_x = sx - r_px - 12.0 * sc - chip_w
        bx = max(8.0 * sc, min(float(cw) - chip_w - 8.0 * sc, pref_x))
        by = max(8.0 * sc, min(float(ch) - chip_h - 8.0 * sc, sy - chip_h * 0.5))
        chip_rect = QRectF(bx, by, chip_w, chip_h)
        vp._hover_chip_rect = chip_rect

        bg = QColor(16, 22, 29, 176) if dark_bg else QColor(248, 250, 252, 188)
        edge = QColor(255, 255, 255, 36) if dark_bg else QColor(15, 23, 42, 48)
        fg1 = QColor("#F1F5F9" if dark_bg else "#0F172A")
        fg2 = QColor("#9AA8B4" if dark_bg else "#334155")

        painter.setPen(QPen(edge, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(chip_rect, 8.0 * sc, 8.0 * sc)

        painter.setFont(f1)
        painter.setPen(fg1)
        painter.drawText(
            QRectF(bx + pad_x, by + pad_y, chip_w - pad_x * 2.0, fm1.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            line1,
        )
        painter.setFont(f2)
        painter.setPen(fg2)
        painter.drawText(
            QRectF(bx + pad_x, by + pad_y + fm1.height() + gap_y, chip_w - pad_x * 2.0, fm2.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            line2,
        )
        painter.restore()

    def _paint_fps_badge(
        self,
        painter: QPainter,
        scene: ViewportScene,
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        cw: int,
        ch: int,
        dark_bg: bool,
        sc: float,
    ) -> None:
        vp = self._vp
        if vp is None:
            return
        txt = vp._fps_text
        if not txt:
            return
        painter.save()
        font = QFont("Segoe UI")
        font.setPixelSize(max(10, round(11.0 * sc)))
        font.setWeight(QFont.Weight.DemiBold)
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        painter.setFont(font)
        fm = painter.fontMetrics()
        bw = fm.horizontalAdvance(txt) + 4.0 * sc
        bh = fm.height() + 2.0 * sc
        pad_x = 20.0 * sc
        top_pad = 14.0 * sc
        right_edge = (fx0 + fw - pad_x) if scene.show_output_mask else (float(cw) - pad_x)
        top_anchor = fy0 if scene.show_output_mask else 0.0
        bx = max(8.0 * sc, right_edge - bw)
        by = max(8.0 * sc, top_anchor + top_pad)
        rect = QRectF(bx, by, bw, bh)
        if vp._legend_hit_rect is not None and vp._legend_hit_rect.intersects(rect):
            rect = QRectF(bx, vp._legend_hit_rect.bottom() + 6.0 * sc, bw, bh)
        vp._fps_badge_rect = rect
        painter.setPen(QColor(0, 0, 0, 150) if dark_bg else QColor(255, 255, 255, 190))
        painter.drawText(rect.translated(1.0, 1.0), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, txt)
        painter.setPen(QColor("#CBD5E1" if dark_bg else "#0F172A"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, txt)
        painter.restore()

    def _paint_axes_gizmo(
        self,
        painter: QPainter,
        scene: ViewportScene,
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        dark_bg: bool,
        sc: float = 1.0,
    ) -> QRectF:
        arm_len = max(24.0 * sc, min(36.0 * sc, min(fw, fh) * 0.072 * sc))
        margin_r = arm_len * 1.45
        cx = max(fx0 + margin_r, min(fx0 + fw - margin_r, fx0 + scene.axes_pos[0] * fw))
        cy = max(fy0 + margin_r, min(fy0 + fh - margin_r, fy0 + scene.axes_pos[1] * fh))

        right, up, back = quat_to_axes(scene.quat)
        if not dark_bg:
            painter.save()
            disc_r = arm_len * 1.32
            painter.setPen(QPen(QColor(100, 116, 139, 165), 1.0))
            painter.setBrush(QColor(248, 250, 252, 220))
            painter.drawEllipse(QPointF(cx, cy), disc_r, disc_r)
            painter.restore()
        if scene.has_cell and is_tilted_cell(scene.cell_vecs):
            cv = np.asarray(scene.cell_vecs, dtype=np.float64).reshape(3, 3)
            if dark_bg:
                basis = (
                    ("a", cv[0] / max(1e-8, float(np.linalg.norm(cv[0]))), QColor(214, 96, 96), QColor(228, 160, 160)),
                    ("b", cv[1] / max(1e-8, float(np.linalg.norm(cv[1]))), QColor(88, 178, 134), QColor(156, 214, 184)),
                    ("c", cv[2] / max(1e-8, float(np.linalg.norm(cv[2]))), QColor(96, 152, 214), QColor(168, 198, 232)),
                )
            else:
                basis = (
                    ("a", cv[0] / max(1e-8, float(np.linalg.norm(cv[0]))), QColor(184, 59, 59), QColor(150, 38, 38)),
                    ("b", cv[1] / max(1e-8, float(np.linalg.norm(cv[1]))), QColor(20, 110, 74), QColor(17, 24, 39)),
                    ("c", cv[2] / max(1e-8, float(np.linalg.norm(cv[2]))), QColor(36, 84, 138), QColor(17, 24, 39)),
                )
        else:
            col_xyz = QColor(168, 182, 196) if dark_bg else QColor(17, 24, 39)
            tcol_xyz = QColor(186, 198, 210) if dark_bg else QColor(17, 24, 39)
            basis = (
                ("x", np.array([1.0, 0.0, 0.0]), col_xyz, tcol_xyz),
                ("y", np.array([0.0, 1.0, 0.0]), col_xyz, tcol_xyz),
                ("z", np.array([0.0, 0.0, 1.0]), col_xyz, tcol_xyz),
            )
        projected = []
        for lbl, vec, col, tcol in basis:
            dx = float(np.dot(vec, right))
            dy = -float(np.dot(vec, up))
            dz = float(np.dot(vec, back))
            projected.append((dz, lbl, dx, dy, col, tcol))
        projected.sort(key=lambda item: item[0])

        font = QFont()
        font.setPixelSize(max(10, round(13 * sc)))
        font.setWeight(QFont.Weight.DemiBold if not dark_bg else QFont.Weight.Medium)
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        painter.setFont(font)
        shaft_w = max(1.5, arm_len * 0.065)
        head_w = max(3.0, arm_len * 0.115)
        lbl_box = 22.0 * sc
        for _dz, lbl, dx, dy, col, tcol in projected:
            plen = math.hypot(dx, dy)
            tx = cx + dx * arm_len
            ty = cy + dy * arm_len
            painter.setPen(QPen(col, shaft_w, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            if plen > 0.08:
                ux, uy = dx / plen, dy / plen
                px_u, py_u = -uy, ux
                painter.drawLine(QPointF(cx, cy), QPointF(cx + dx * arm_len * 0.80, cy + dy * arm_len * 0.80))
                bx, by = cx + dx * arm_len * 0.74, cy + dy * arm_len * 0.74
                poly = QPolygonF([
                    QPointF(tx, ty),
                    QPointF(bx + px_u * head_w, by + py_u * head_w),
                    QPointF(bx - px_u * head_w, by - py_u * head_w),
                ])
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(col)
                painter.drawPolygon(poly)
                lx = cx + dx * (arm_len + arm_len * 0.28)
                ly = cy + dy * (arm_len + arm_len * 0.28)
            else:
                painter.setBrush(col)
                painter.drawEllipse(QPointF(tx, ty), shaft_w, shaft_w)
                lx = cx + arm_len * 0.26
                ly = cy - arm_len * 0.26
            if scene.axes_labels:
                painter.setPen(tcol)
                painter.drawText(QRectF(lx - lbl_box * 0.5, ly - lbl_box * 0.5, lbl_box, lbl_box), Qt.AlignmentFlag.AlignCenter, lbl)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(210, 222, 232, 220) if dark_bg else QColor(17, 24, 39, 235))
        painter.drawEllipse(QPointF(cx, cy), 2.2 * sc, 2.2 * sc)
        return QRectF(cx - margin_r, cy - margin_r, margin_r * 2.0, margin_r * 2.0)

    def _paint_scale_bar(
        self,
        painter: QPainter,
        scene: ViewportScene,
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        px_per_a: float,
        dark_bg: bool,
        sc: float = 1.0,
        *,
        cw: int | None = None,
        ch: int | None = None,
        res_w: int | None = None,
        res_h: int | None = None,
        export_full_frame: bool = False,
    ) -> QRectF:
        vp = self._vp
        rw = int(res_w if res_w is not None else (vp.res_w if vp is not None else max(1, int(round(fw)))))
        rh = int(res_h if res_h is not None else (vp.res_h if vp is not None else max(1, int(round(fh)))))
        eff_ppa = float(px_per_a)
        if str(getattr(scene, "camera_type", "ORTHO")).upper() == "PERSP":
            proj_t = scene.project_point_px(scene.target, fw, fh, rw, rh)
            if proj_t is not None and proj_t[2] > 1e-6:
                eff_ppa = float(proj_t[2])
        else:
            eff_ppa = scene.ortho_px_per_a(fw, fh, rw, rh)
        is_vert = (
            scene._is_vertical_sensor_fit(float(max(1, rw)), float(max(1, rh)))
            if hasattr(scene, "_is_vertical_sensor_fit")
            else (rw < rh)
        )
        eff_span_a = (float(fh) if is_vert else float(fw)) / max(1e-6, eff_ppa)
        max_bar_a = (fw * 0.45) / max(1e-6, eff_ppa)
        bar_a = choose_scale_bar_angstrom(eff_span_a, max_angstrom=max_bar_a)
        bar_px = max(24.0, bar_a * eff_ppa)
        label = f"{bar_a:g} Å"
        font = QFont()
        font.setPixelSize(max(10, round(13 * sc)))
        font.setWeight(QFont.Weight.DemiBold if not dark_bg else QFont.Weight.Medium)
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(label)
        span_w = max(bar_px, tw + 8.0 * sc)
        pad_x = 24.0 * sc
        pad_y = 22.0 * sc
        if export_full_frame or scene.show_output_mask:
            anchor_x = fx0 + fw
            anchor_y = fy0 + fh
        else:
            anchor_x = float(cw if cw is not None else self.width())
            anchor_y = float(ch if ch is not None else self.height())

        if not dark_bg:
            box_pad_x = 10.0 * sc
            box_pad_y = 7.0 * sc
            box_w = max(bar_px + 2.0 * box_pad_x, tw + 2.0 * box_pad_x)
            box_h = fm.height() + 2.0 * box_pad_y + 6.0 * sc
            bx1 = anchor_x - pad_x + box_pad_x
            by1 = anchor_y - pad_y + box_pad_y
            bx0 = bx1 - box_w
            by0 = by1 - box_h
            painter.save()
            painter.setPen(QPen(QColor(100, 116, 139, 180), max(1.0, 1.0 * sc)))
            painter.setBrush(QColor(248, 250, 252, 224))
            painter.drawRoundedRect(QRectF(bx0, by0, box_w, box_h), 6.0 * sc, 6.0 * sc)
            painter.restore()
            cx_bar = 0.5 * (bx0 + bx1)
            lx0 = cx_bar - bar_px * 0.5
            lx1 = cx_bar + bar_px * 0.5
            ly = anchor_y - pad_y
            fg = QColor(17, 24, 39, 255)
        else:
            lx1 = anchor_x - pad_x
            ly = anchor_y - pad_y
            lx0 = lx1 - bar_px
            cx_bar = 0.5 * (lx0 + lx1)
            fg = QColor(220, 230, 238, 225)

        painter.setPen(QPen(fg, 1.5 * sc, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        painter.drawLine(QPointF(lx0, ly), QPointF(lx1, ly))
        painter.drawLine(QPointF(lx0, ly - 3.5 * sc), QPointF(lx0, ly + 1.5 * sc))
        painter.drawLine(QPointF(lx1, ly - 3.5 * sc), QPointF(lx1, ly + 1.5 * sc))
        painter.drawText(
            QRectF(cx_bar - span_w * 0.5, ly - fm.height() - 6.0 * sc, span_w, fm.height() + 2.0 * sc),
            Qt.AlignmentFlag.AlignCenter,
            label,
        )
        sb_left = min(lx0, cx_bar - span_w * 0.5) - (10.0 * sc if not dark_bg else 4.0 * sc)
        sb_right = max(lx1, cx_bar + span_w * 0.5) + (10.0 * sc if not dark_bg else 4.0 * sc)
        sb_top = ly - fm.height() - (13.0 * sc if not dark_bg else 8.0 * sc)
        sb_bottom = ly + (8.0 * sc if not dark_bg else 4.0 * sc)
        return QRectF(sb_left, sb_top, max(1.0, sb_right - sb_left), max(1.0, sb_bottom - sb_top))

    def _paint_measurement_callout(
        self,
        painter: QPainter,
        scene: ViewportScene,
        cx0: float,
        cy0: float,
        px_per_a: float,
        right: np.ndarray,
        up: np.ndarray,
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        dark_bg: bool,
        sc: float = 1.0,
        *,
        res_w: int | None = None,
        res_h: int | None = None,
    ) -> None:
        order = [i for i in scene.selection_order if 0 <= i < len(scene.positions)]
        if len(order) not in (2, 3, 4):
            return
        vp = self._vp
        eff_rw = int(res_w if res_w is not None else (vp.res_w if vp is not None else max(1, int(round(fw)))))
        eff_rh = int(res_h if res_h is not None else (vp.res_h if vp is not None else max(1, int(round(fh)))))
        pts: list[QPointF] = []
        r_pxs: list[float] = []
        nums: list[int] = []
        for num_i, idx in enumerate(order, start=1):
            proj = scene.project_point_px(scene.positions[idx], fw, fh, eff_rw, eff_rh)
            if proj is not None:
                lx, ly, loc_px_per_a, _dz = proj
                pts.append(QPointF(fx0 + lx, fy0 + ly))
                r_pxs.append(max(8.0, float(scene.radii[idx]) * loc_px_per_a))
                nums.append(num_i)
            elif scene.camera_type != "PERSP":
                rel = scene.positions[idx] - scene.target
                pts.append(QPointF(cx0 + float(np.dot(rel, right)) * px_per_a, cy0 - float(np.dot(rel, up)) * px_per_a))
                r_pxs.append(max(8.0, float(scene.radii[idx]) * px_per_a))
                nums.append(num_i)
        if not pts:
            return

        painter.save()
        try:
            line_col = QColor(214, 226, 240, 185) if dark_bg else QColor(32, 50, 70, 205)
            pen = QPen(line_col, 1.2 * sc, Qt.PenStyle.DashLine)
            pen.setDashPattern([4.0, 3.0])
            painter.setPen(pen)
            dot_r = 2.6 * sc
            for k in range(len(pts) - 1):
                if nums[k + 1] != nums[k] + 1:
                    continue
                dx = float(pts[k + 1].x() - pts[k].x())
                dy = float(pts[k + 1].y() - pts[k].y())
                if math.hypot(dx, dy) >= 22.0 * sc:
                    painter.drawLine(pts[k], pts[k + 1])
                    painter.save()
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(line_col)
                    painter.drawEllipse(pts[k], dot_r, dot_r)
                    painter.drawEllipse(pts[k + 1], dot_r, dot_r)
                    painter.restore()

            # Sleek dark-glass numbered micro-badges (1, 2, 3, 4) clamped inside frame & de-overlapped
            num_font = QFont("Segoe UI")
            num_font.setPixelSize(max(9, round(10.5 * sc)))
            num_font.setWeight(QFont.Weight.DemiBold)
            num_font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
            painter.setFont(num_font)
            badge_fill = QColor(20, 27, 35, 232) if dark_bg else QColor(246, 249, 252, 238)
            badge_fg = QColor(242, 246, 250, 255) if dark_bg else QColor(20, 28, 38, 255)
            badge_edge = QColor(124, 156, 186, 220) if dark_bg else QColor(72, 98, 124, 220)
            badge_r = 8.2 * sc
            min_bx = fx0 + badge_r + 2.0
            max_bx = max(min_bx, fx0 + fw - badge_r - 2.0)
            min_by = fy0 + badge_r + 2.0
            max_by = max(min_by, fy0 + fh - badge_r - 2.0)
            placed: list[tuple[float, float]] = []
            for num_i, pt, r_px in zip(nums, pts, r_pxs):
                off = min(30.0 * sc, r_px * 0.78 + 7.0 * sc)
                bx_n = max(min_bx, min(max_bx, float(pt.x()) + off))
                by_n = max(min_by, min(max_by, float(pt.y()) - off))
                for _attempt in range(4):
                    if all(math.hypot(bx_n - px0, by_n - py0) >= 2.0 * badge_r for px0, py0 in placed):
                        break
                    by_n = max(min_by, min(max_by, by_n + 2.15 * badge_r))
                placed.append((bx_n, by_n))
                painter.setPen(QPen(badge_edge, 1.0))
                painter.setBrush(badge_fill)
                painter.drawEllipse(QPointF(bx_n, by_n), badge_r, badge_r)
                painter.setPen(badge_fg)
                painter.drawText(
                    QRectF(bx_n - badge_r, by_n - badge_r, badge_r * 2.0, badge_r * 2.0),
                    Qt.AlignmentFlag.AlignCenter,
                    str(num_i),
                )
        finally:
            painter.restore()

    def _paint_measurement_hud(
        self,
        painter: QPainter,
        vp: AtomicGLViewport,
        cw: int,
        ch: int,
        dark_bg: bool,
        sc: float = 1.0,
    ) -> None:
        text = str(vp._measurement_hud_text or "").strip()
        if not text:
            vp._measurement_hud_rect = None
            return
        painter.save()
        try:
            font = QFont("Segoe UI")
            font.setPixelSize(max(13, round(15.0 * sc)))
            font.setWeight(QFont.Weight.DemiBold)
            font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
            painter.setFont(font)
            fm = painter.fontMetrics()
            max_w = max(180.0, float(cw) * 0.62)
            elided = fm.elidedText(text, Qt.TextElideMode.ElideRight, int(max_w))
            tw = float(fm.horizontalAdvance(elided))
            th = float(fm.height())
            margin = 16.0 * sc
            top_y = margin
            if vp.show_fps_overlay and vp._fps_badge_rect is not None:
                top_y = max(top_y, float(vp._fps_badge_rect.bottom()) + 6.0 * sc)
            rect = QRectF(max(margin, float(cw) - tw - margin), top_y, tw + 2.0, th + 2.0)
            vp._measurement_hud_rect = rect.adjusted(-6.0, -4.0, 6.0, 4.0)
            halo_col = QColor(6, 10, 14, 215) if dark_bg else QColor(255, 255, 255, 235)
            fg_col = QColor("#F5F8FB") if dark_bg else QColor("#101720")
            painter.setPen(halo_col)
            for ox, oy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0), (1.0, 1.0)):
                painter.drawText(rect.translated(ox, oy), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, elided)
            painter.setPen(fg_col)
            painter.drawText(rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, elided)
        finally:
            painter.restore()

    def _paint_annotations(
        self,
        painter: QPainter,
        scene: ViewportScene,
        cx0: float,
        cy0: float,
        px_per_a: float,
        right: np.ndarray,
        up: np.ndarray,
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        dark_bg: bool,
        sc: float = 1.0,
        *,
        res_w: int | None = None,
        res_h: int | None = None,
        record_hits: bool = True,
    ) -> None:
        vp = self._vp
        if vp is None:
            return
        font = QFont("Segoe UI")
        font.setPixelSize(max(10, round(11 * sc)))
        font.setBold(True)
        font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        painter.setFont(font)
        fm = painter.fontMetrics()
        bg_col = QColor(15, 23, 42, 225) if dark_bg else QColor(248, 250, 252, 232)
        fg_col = QColor(248, 250, 252, 255) if dark_bg else QColor(17, 24, 39, 255)
        vp_rw = int(res_w if res_w is not None else vp.res_w)
        vp_rh = int(res_h if res_h is not None else vp.res_h)
        for ann_idx, ann in enumerate(getattr(scene, "annotations", [])):
            vis = compute_annotation_visual(
                ann,
                scene,
                cx0,
                cy0,
                px_per_a,
                right,
                up,
                fw=float(fw),
                fh=float(fh),
                res_w=vp_rw,
                res_h=vp_rh,
            )
            if vis is None:
                continue
            segs, anchor, badge, color_hex = vis
            accent = QColor(color_hex)
            if not accent.isValid():
                accent = QColor(45, 212, 191, 240) if dark_bg else QColor(15, 118, 110, 245)
            else:
                accent.setAlpha(242)
            arc_pts = compute_annotation_arc_points(
                ann,
                scene,
                cx0,
                cy0,
                px_per_a,
                right,
                up,
                fw=float(fw),
                fh=float(fh),
                res_w=vp_rw,
                res_h=vp_rh,
            )
            if len(arc_pts) >= 2:
                arc_path = QPainterPath(QPointF(arc_pts[0][0], arc_pts[0][1]))
                for pt in arc_pts[1:]:
                    arc_path.lineTo(QPointF(pt[0], pt[1]))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(accent, 1.8 * sc, Qt.PenStyle.SolidLine))
                painter.drawPath(arc_path)
            painter.setPen(QPen(accent, 2.0 * sc, Qt.PenStyle.DashLine))
            for p_a, p_b in segs:
                painter.drawLine(QPointF(p_a[0], p_a[1]), QPointF(p_b[0], p_b[1]))
            if str(ann.get("kind") or "").strip().lower() == "caption" and segs:
                painter.setPen(QPen(bg_col, 1))
                painter.setBrush(accent)
                painter.drawEllipse(QPointF(segs[0][0][0], segs[0][0][1]), 3.5 * sc, 3.5 * sc)
            lines = badge.splitlines() or [badge]
            bw = max((fm.horizontalAdvance(ln) for ln in lines), default=20) + 14.0 * sc
            bh = fm.lineSpacing() * len(lines) + 8.0 * sc
            bx = max(fx0 + 6.0 * sc, min(fx0 + fw - bw - 6.0 * sc, anchor[0] - bw * 0.5))
            by = max(fy0 + 6.0 * sc, min(fy0 + fh - bh - 6.0 * sc, anchor[1] - bh * 0.5))
            rect = QRectF(bx, by, bw, bh)
            if record_hits:
                vp._ann_hit_rects.append((ann_idx, rect))
            painter.setPen(QPen(accent, 1))
            painter.setBrush(bg_col)
            painter.drawRoundedRect(rect, 5.0 * sc, 5.0 * sc)
            painter.setPen(fg_col)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, badge)

    def _paint_legend(
        self,
        painter: QPainter,
        scene: ViewportScene,
        fx0: float,
        fy0: float,
        fw: float,
        fh: float,
        dark_bg: bool,
        sc: float = 1.0,
        *,
        force_uv_pos: bool = False,
    ) -> QRectF | None:
        vp = self._vp
        if vp is None:
            return None
        items = [(lbl, col_hex) for lbl, col_hex, _cnt in collect_legend_entries(scene, max_items=10)]
        if not items:
            return None
        painter.save()
        font_sym = QFont()
        font_sym.setPixelSize(max(10, round(14 * sc)))
        font_sym.setWeight(QFont.Weight.DemiBold)
        font_sym.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
        painter.setFont(font_sym)
        fm_sym = painter.fontMetrics()

        dot_d = 11.5 * sc
        gap_x = 12.0 * sc
        pad_x = 16.0 * sc
        pad_y = 12.0 * sc
        row_h = 25.0 * sc
        row_gap = 3.5 * sc
        max_lbl_w = max((float(fm_sym.horizontalAdvance(lbl)) for lbl, _ in items), default=18.0 * sc)
        card_w = max(68.0 * sc, pad_x * 2.0 + dot_d + gap_x + max_lbl_w + 2.0 * sc)
        card_h = pad_y * 2.0 + len(items) * row_h + max(0, len(items) - 1) * row_gap

        pos_uv = getattr(scene, "legend_pos", (0.03, 0.03))
        lu = max(0.0, min(1.0, float(pos_uv[0]))) if isinstance(pos_uv, (tuple, list)) and len(pos_uv) == 2 else 0.03
        lv = max(0.0, min(1.0, float(pos_uv[1]))) if isinstance(pos_uv, (tuple, list)) and len(pos_uv) == 2 else 0.03
        if (
            not force_uv_pos
            and lu <= 0.05
            and lv <= 0.05
            and not vp.has_blender_preview()
            and not scene.show_output_mask
        ):
            x0 = fx0 + 18.0 * sc
            y0 = fy0 + 16.0 * sc
        else:
            x0 = max(fx0 + 10.0 * sc, min(max(fx0 + 10.0 * sc, fx0 + fw - card_w - 10.0 * sc), fx0 + lu * fw))
            y0 = max(fy0 + 10.0 * sc, min(max(fy0 + 10.0 * sc, fy0 + fh - card_h - 10.0 * sc), fy0 + lv * fh))
        card_rect = QRectF(x0, y0, card_w, card_h)

        # Soft ambient drop shadow
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 56 if dark_bg else 28))
        painter.drawRoundedRect(QRectF(x0 + 1.0, y0 + 2.5, card_w, card_h), 11.0 * sc, 11.0 * sc)

        bg = QColor(22, 29, 37, 220) if dark_bg else QColor(248, 250, 252, 226)
        if not force_uv_pos and vp._dragging and vp._drag_mode == "legend":
            edge = QColor(82, 155, 151, 225)
        else:
            edge = QColor(255, 255, 255, 22) if dark_bg else QColor(100, 116, 139, 165)
        fg = QColor("#E8EEF4" if dark_bg else "#111827")
        painter.setPen(QPen(edge, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(card_rect, 11.0 * sc, 11.0 * sc)

        cy = y0 + pad_y
        for lbl, col_hex in items:
            oy = cy + (row_h - dot_d) * 0.5
            painter.setBrush(QColor(col_hex))
            painter.setPen(QPen(QColor(255, 255, 255, 34) if dark_bg else QColor(15, 23, 42, 40), 0.8))
            painter.drawEllipse(QRectF(x0 + pad_x, oy, dot_d, dot_d))

            tx = x0 + pad_x + dot_d + gap_x
            painter.setPen(fg)
            painter.drawText(
                QRectF(tx, cy, max_lbl_w + 4.0 * sc, row_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                lbl,
            )
            cy += row_h + row_gap
        painter.restore()
        return card_rect


class AtomicGLViewport(QOpenGLWidget):
    """60fps GPU-instanced OpenGL 3.3 viewport synchronized 1:1 with ``ViewportScene`` and Blender Cycles."""

    camera_changed = Signal()
    camera_settled = Signal()
    axes_moved = Signal()
    legend_moved = Signal()
    colorbar_moved = Signal()
    annotation_moved = Signal()
    # (atom index, mode) where mode is "replace" | "add" | "toggle" | "measure"
    atom_clicked = Signal(int, str)
    atom_double_clicked = Signal(int)
    empty_clicked = Signal()
    box_selected = Signal(list)
    interaction_started = Signal()
    # Move tool: Cartesian translation (np.ndarray, Å) of a finished gizmo drag
    gizmo_drag_finished = Signal(object)
    # Gizmo drag began (camera untouched) / ended without a commit (cancelled or below epsilon)
    gizmo_drag_started = Signal()
    gizmo_drag_aborted = Signal()
    # Build tool: (atom index or -1 for empty space, widget x, widget y) of a single click
    build_clicked = Signal(int, float, float)
    build_double_clicked = Signal(int)
    measurement_hud_clicked = Signal(str)
    hud_bounds_changed = Signal()

    def __init__(self, parent: QWidget | None = None, emblem_mode: bool = False) -> None:
        super().__init__(parent)
        self.emblem_mode: bool = bool(emblem_mode)
        headless_qpa = is_headless_qpa()
        if not self.emblem_mode and not headless_qpa:
            fmt = QSurfaceFormat(self.format())
            changed = False
            if fmt.renderableType() != QSurfaceFormat.RenderableType.OpenGL:
                fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
                changed = True
            target_ver = (4, 1) if sys.platform == "darwin" else (3, 3)
            if (fmt.majorVersion(), fmt.minorVersion()) < target_ver:
                fmt.setVersion(*target_ver)
                changed = True
            if sys.platform == "darwin" and fmt.stencilBufferSize() < 8:
                fmt.setStencilBufferSize(8)
                changed = True
            if fmt.profile() != QSurfaceFormat.OpenGLContextProfile.CoreProfile:
                fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
                changed = True
            if fmt.depthBufferSize() < 24:
                fmt.setDepthBufferSize(24)
                changed = True
            if fmt.samples() < 4:
                fmt.setSamples(4)
                changed = True
            if changed:
                self.setFormat(fmt)
        if not self.emblem_mode and sys.platform == "win32" and not headless_qpa:
            # Isolate GL inside a child HWND so QMainWindow keeps RasterSurface and never recreates its HWND.
            self.setAttribute(Qt.WidgetAttribute.WA_DontCreateNativeAncestors, True)
            self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.scene: ViewportScene | None = None
        self.res_w: int = 1400
        self.res_h: int = 1400
        self.backdrop_mode: str = "dark"
        self.dark_backdrop: bool = True
        self.structure_summary: str = ""
        self.material_finish: str = "studio"

        self._blender_pixmap: QPixmap | None = None
        self._blender_pil: Any = None
        self._preview_has_baked_overlays: bool = False
        self._fallback_pixmap: QPixmap | None = None
        self._legend_hit_rect: QRectF | None = None
        self._axes_hit_rect: QRectF | None = None
        self._scale_bar_hit_rect: QRectF | None = None
        self._last_hud_bounds_sig: Any = None
        self._drag_legend_offset: tuple[float, float] = (0.0, 0.0)
        # Painted color_by colorbar card (drag hit area) and the grab offset inside it
        self._colorbar_hit_rect: QRectF | None = None
        self._drag_colorbar_offset: tuple[float, float] = (0.0, 0.0)
        self._colorbar_hover: bool = False
        self._custom_bg_pixmap: QPixmap | None = None
        self._custom_bg_pil: Any = None
        self._custom_bg_is_dark: bool = True
        self._custom_bg_dirty: bool = False
        self._tex_custom_bg: int = 0

        self._gl_ready: bool = False
        self._gl_failed: bool = not _HAS_PYOPENGL
        self._about_to_destroy_connected: bool = False
        self._geom_dirty: bool = True
        self._dirty_atoms: bool = True
        self._dirty_bonds: bool = True
        self._dirty_lines: bool = True
        self._dirty_poly: bool = True
        self._dirty_glows: bool = True
        self._dirty_isos: bool = True

        self._prog_sphere: int = 0
        self._prog_bond: int = 0
        self._prog_flat: int = 0
        self._prog_poly: int = 0
        self._prog_vec_mesh: int = 0
        self._prog_iso: int = 0
        self._prog_bg: int = 0
        self._prog_bg_img: int = 0
        self._prog_glow: int = 0
        self._prog_coc: int = 0
        self._prog_dof: int = 0
        self._prog_wboit_comp: int = 0
        self._wboit_supported: bool = False
        self._wboit_mrt: bool = False
        self._fbo_wboit_mrt: int = 0
        self._fbo_wboit_accum: int = 0
        self._fbo_wboit_reveal: int = 0
        self._fbo_wboit_opaque: int = 0
        self._tex_wboit_accum: int = 0
        self._tex_wboit_reveal: int = 0
        self._tex_wboit_opaque_color: int = 0
        self._tex_wboit_depth: int = 0
        self._wboit_size: tuple[int, int] = (0, 0)
        self._wboit_attached_depth: int = 0
        self._wboit_opaque_size: tuple[int, int] = (0, 0)
        self._vao_sphere: int = 0
        self._vbo_sphere: int = 0
        self._vbo_sphere_cap: int = 0
        self._vbo_sphere_ao: int = 0
        self._vbo_sphere_ao_cap: int = 0
        self._vao_sphere_trans: int = 0
        self._vbo_sphere_trans: int = 0
        self._vbo_sphere_trans_cap: int = 0
        self._vbo_sphere_trans_ao: int = 0
        self._vbo_sphere_trans_ao_cap: int = 0
        self._sphere_ao_cache_key: bytes | None = None
        self._sphere_ao_cache_arr: np.ndarray | None = None
        self._trans_sphere_ao_arr: np.ndarray | None = None
        self._vao_bond: int = 0
        self._vbo_bond: int = 0
        self._vbo_bond_cap: int = 0
        self._vao_bond_trans: int = 0
        self._vbo_bond_trans: int = 0
        self._vbo_bond_trans_cap: int = 0
        self._vbo_unit_cyl: int = 0
        self._n_unit_cyl_verts: int = 0
        self._vbo_unit_cone: int = 0
        self._n_unit_cone_verts: int = 0
        self._vao_vec_shaft: int = 0
        self._vbo_vec_shaft: int = 0
        self._vbo_vec_shaft_cap: int = 0
        self._vao_vec_cone: int = 0
        self._vbo_vec_cone: int = 0
        self._vbo_vec_cone_cap: int = 0
        self._vao_poly_cyl: int = 0
        self._vbo_poly_cyl: int = 0
        self._vbo_poly_cyl_cap: int = 0
        self._vao_cell_cyl: int = 0
        self._vbo_cell_cyl: int = 0
        self._vbo_cell_cyl_cap: int = 0
        self._vao_lines: int = 0
        self._vbo_lines: int = 0
        self._vbo_lines_cap: int = 0
        self._vao_poly: int = 0
        self._vbo_poly: int = 0
        self._vbo_poly_cap: int = 0
        self._vao_iso: int = 0
        self._vbo_iso: int = 0
        self._ebo_iso: int = 0
        self._vbo_iso_cap: int = 0
        self._ebo_iso_cap: int = 0
        self._vao_bg: int = 0
        self._vao_glow: int = 0
        self._vbo_glow: int = 0
        self._vbo_glow_cap: int = 0
        self._fbo_dof: int = 0
        self._tex_dof_color: int = 0
        self._tex_dof_depth: int = 0
        self._dof_fbo_size: tuple[int, int] = (0, 0)
        self._fbo_coc: int = 0
        self._tex_coc_tile: int = 0
        self._coc_fbo_size: tuple[int, int] = (0, 0)
        self._uniform_locs: dict[tuple[int, str], int] = {}

        self._n_atoms: int = 0
        self._n_atoms_trans: int = 0
        self._n_bonds: int = 0
        self._n_bonds_trans: int = 0
        self._n_vec_shafts: int = 0
        self._n_vec_cones: int = 0
        self._n_poly_cyls: int = 0
        self._n_cell_cyls: int = 0
        self._n_line_verts: int = 0
        self._n_poly_verts: int = 0
        self._n_iso_indices: int = 0
        self._n_glows: int = 0
        self._light_pos_int: np.ndarray = np.zeros((16, 4), dtype=np.float32)
        self._light_pos_int_f64: np.ndarray = np.zeros((16, 4), dtype=np.float64)
        self._light_col: np.ndarray = np.zeros((16, 3), dtype=np.float32)
        self._vec_origin_f64: np.ndarray = np.zeros(3, dtype=np.float64)
        self._poly_cyl_origin_f64: np.ndarray = np.zeros(3, dtype=np.float64)
        self._cell_cyl_origin_f64: np.ndarray = np.zeros(3, dtype=np.float64)
        self._iso_origin_f64: np.ndarray = np.zeros(3, dtype=np.float64)
        self._n_lights: int = 0
        self._z_half_range: float = 50.0
        self._scene_bound_r: float = 10.0
        self._last_sort_back: np.ndarray | None = None
        self._trans_sphere_arr: np.ndarray | None = None
        self._trans_bond_arr: np.ndarray | None = None
        self._trans_bond_mids: np.ndarray | None = None
        self._trans_bonds_need_resort: bool = False
        self._poly_tri_arr: np.ndarray | None = None
        self._poly_tri_centroids: np.ndarray | None = None
        self._iso_faces_u32: np.ndarray | None = None
        self._iso_centroids_f32: np.ndarray | None = None
        self._iso_last_sort_back: np.ndarray | None = None
        self._iso_needs_resort: bool = False
        self._iso_all_opaque: bool = False
        self.adaptive_drag_lod: bool = True
        self.viewport_quality: str = "Medium"
        self._unit_mesh_segments: int = int(VIEWPORT_QUALITY_PRESETS["Medium"]["mesh_segments"])
        self._unit_meshes_dirty: bool = False

        self._dragging: bool = False
        self._drag_mode: str | None = None
        self._cam_drag_started: bool = False
        self._press_pos = QPointF()
        self._last_pos = QPointF()
        self._total_drag_px: float = 0.0
        self._interacting: bool = False
        self._ann_hit_rects: list[tuple[int, QRectF]] = []
        self._drag_ann_idx: int = -1
        self._drag_ann_start_off: tuple[float, float] = (0.0, 0.0)

        self.ui_scale: float = 1.0
        self.active_tool: str = "select"
        self.box_select_rect: QRectF | None = None
        self._suppress_context_menu: bool = False
        self.show_render_frame: bool = True
        self._render_frame_pill_rect: QRectF | None = None
        self.show_fps_overlay: bool = False
        self._fps_timestamps: deque[float] = deque(maxlen=30)
        self._fps_text: str = ""
        self._fps_badge_rect: QRectF | None = None
        self._measurement_hud_text: str = ""
        self._measurement_hud_rect: QRectF | None = None

        # Editing layer (G Move / B Build): seafoam frame, fixed-atom markers, translate gizmo
        self.edit_frame_visible: bool = False
        self.fixed_atom_indices: list[int] = []
        self.fixed_atom_axes: dict[int, tuple[bool, bool, bool]] = {}
        self.show_fixed_markers: bool = True
        self.edit_gizmo: dict[str, Any] | None = None
        self.edit_preview_indices: list[int] = []
        self.edit_readout: str = ""
        self._gizmo_hover_axis: int | None = None
        self._gizmo_drag_axis: int | None = None
        self._gizmo_screen_vec: np.ndarray = np.zeros(2)
        self._gizmo_drag_delta: np.ndarray = np.zeros(3)
        self._gizmo_base_positions: np.ndarray | None = None
        self._pending_build_click: tuple[int, float, float] | None = None
        self._build_click_timer = QTimer(self)
        self._build_click_timer.setSingleShot(True)
        self._build_click_timer.timeout.connect(self._flush_pending_build_click)
        # Staged agent edit (core.edit_proposal.GhostGeometry) drawn until Accept/Reject
        self.ghost_preview: Any = None
        self.ghost_added_radii: list[float] = []

        self._hovered_atom_idx: int | None = None
        self._hover_pending_pos: QPointF | None = None
        self._last_hover_chip_text: str = ""
        self._hover_ring_rect: QRectF | None = None
        self._hover_chip_rect: QRectF | None = None
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(35)
        self._hover_timer.timeout.connect(self._on_hover_timer)

        self._wheel_settle_timer = QTimer(self)
        self._wheel_settle_timer.setSingleShot(True)
        self._wheel_settle_timer.setInterval(250)
        self._wheel_settle_timer.timeout.connect(self._on_wheel_settled)

        self._overlay = _ViewportOverlay(self)
        self._overlay.setGeometry(self.rect())
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_ui_scale(self, scale: float) -> None:
        try:
            s = float(scale)
        except (TypeError, ValueError):
            s = 1.0
        self.ui_scale = round(max(0.85, min(1.25, s)), 2)
        self._overlay.update()

    def set_ghost_preview(self, ghost: Any, added_radii: list[float] | None = None) -> None:
        """Draw a staged edit (``GhostGeometry``) over the scene; ``added_radii`` in Å per added atom."""
        self.ghost_preview = ghost
        self.ghost_added_radii = [float(r) for r in (added_radii or [])]
        self._overlay.update()

    def clear_ghost_preview(self) -> None:
        if self.ghost_preview is None:
            return
        self.ghost_preview = None
        self.ghost_added_radii = []
        self._overlay.update()

    def cancel_box_select(self) -> bool:
        """Abort any active Shift+drag box selection and clear its marquee rectangle."""
        was_active = self._drag_mode == "box" or self.box_select_rect is not None
        if not was_active:
            return False
        if self._drag_mode == "box":
            self._dragging = False
            self._drag_mode = None
            self._interacting = False
        self.box_select_rect = None
        self._overlay.update()
        return True

    def set_active_tool(self, tool: str) -> None:
        """Switch the left-button pointer tool (one of ``VIEWPORT_TOOLS``); independent of inspector tabs."""
        norm = str(tool or "").strip().lower()
        if norm not in VIEWPORT_TOOLS:
            norm = "select"
        if norm != self.active_tool:
            self.cancel_gizmo_drag()
            self.cancel_pending_build_click()
        self.active_tool = norm
        self._colorbar_hover = False
        self._gizmo_hover_axis = None
        self.setCursor(self._tool_cursor())
        self.cancel_box_select()
        self._overlay.update()

    def _tool_cursor(self) -> Qt.CursorShape:
        if self.active_tool in ("measure", "build"):
            return Qt.CursorShape.CrossCursor
        if self.active_tool == "move" and self._gizmo_hover_axis is not None:
            return Qt.CursorShape.SizeAllCursor
        return Qt.CursorShape.ArrowCursor

    # ---- editing layer (G Move / B Build) ----

    def set_edit_layer(
        self,
        *,
        frame_visible: bool,
        fixed_indices: list[int] | None = None,
        fixed_axes_map: dict[int, tuple[bool, bool, bool]] | None = None,
    ) -> None:
        """Seafoam editing frame and the displayed atoms drawn with a fixed-constraint marker."""
        fixed = list(fixed_indices or [])
        axes_map = {int(k): tuple(bool(v) for v in val[:3]) for k, val in (fixed_axes_map or {}).items()}
        if (
            frame_visible == self.edit_frame_visible
            and fixed == self.fixed_atom_indices
            and axes_map == self.fixed_atom_axes
        ):
            return
        self.edit_frame_visible = bool(frame_visible)
        self.fixed_atom_indices = fixed
        self.fixed_atom_axes = axes_map
        self._overlay.update()

    def _fixed_atom_badges(self) -> dict[int, str]:
        """Return ``{display_index: "F F T" | "F F F" | ...}`` for all currently fixed atoms."""
        return {
            int(idx): " ".join("F" if f else "T" for f in self.fixed_atom_axes.get(int(idx), (True, True, True)))
            for idx in self.fixed_atom_indices
        }

    def set_show_fixed_markers(self, visible: bool) -> None:
        want = bool(visible)
        if want == self.show_fixed_markers:
            return
        self.show_fixed_markers = want
        self._overlay.update()

    def set_edit_gizmo(
        self,
        center: Any,
        axes: Any,
        labels: tuple[str, str, str],
        *,
        preview_indices: list[int] | None = None,
        lattice_lengths: Any = None,
    ) -> None:
        """Show the translate gizmo at ``center`` with unit ``axes`` rows (ignored during a drag)."""
        if self._gizmo_drag_axis is not None:
            return
        self.edit_gizmo = {
            "center": np.asarray(center, dtype=np.float64).reshape(3),
            "axes": np.asarray(axes, dtype=np.float64).reshape(3, 3),
            "labels": tuple(labels),
            "lattice_lengths": None if lattice_lengths is None else [float(v) for v in lattice_lengths],
        }
        self.edit_preview_indices = list(preview_indices or [])
        self._overlay.update()

    def clear_edit_gizmo(self) -> None:
        if self._gizmo_drag_axis is not None:
            self.cancel_gizmo_drag()
        if self.edit_gizmo is None and self._gizmo_hover_axis is None:
            return
        self.edit_gizmo = None
        self.edit_preview_indices = []
        self._gizmo_hover_axis = None
        self.setCursor(self._tool_cursor())
        self._overlay.update()

    @property
    def gizmo_dragging(self) -> bool:
        return self._gizmo_drag_axis is not None

    def gizmo_screen_geometry(self) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]] | None:
        """``(origin_px, tips_px, px_per_Å vectors)`` of the gizmo in widget coordinates, or ``None``."""
        gz = self.edit_gizmo
        if gz is None or self.scene is None:
            return None
        rect = self.frame_rect()
        if rect is None:
            return None
        fx0, fy0, fw, fh = rect
        center = gz["center"] + self._gizmo_drag_delta
        proj = self.scene.project_point_px(center, fw, fh, self.res_w, self.res_h)
        if proj is None or proj[2] <= 1e-9:
            return None
        sc = max(0.85, min(1.25, float(self.ui_scale)))
        length_a = GIZMO_ARM_PX * sc / float(proj[2])
        origin = np.array([fx0 + proj[0], fy0 + proj[1]])
        tips: list[np.ndarray] = []
        vecs: list[np.ndarray] = []
        for axis in gz["axes"]:
            tp = self.scene.project_point_px(center + axis * length_a, fw, fh, self.res_w, self.res_h)
            tip = origin.copy() if tp is None else np.array([fx0 + tp[0], fy0 + tp[1]])
            tips.append(tip)
            vecs.append((tip - origin) / max(length_a, 1e-9))
        return origin, tips, vecs

    def gizmo_axis_at(self, x: float, y: float) -> int | None:
        geo = self.gizmo_screen_geometry()
        if geo is None:
            return None
        origin, tips, _vecs = geo
        sc = max(0.85, min(1.25, float(self.ui_scale)))
        return hit_test_gizmo((x, y), origin, tips, GIZMO_HIT_TOLERANCE_PX * sc)

    def _set_gizmo_hover(self, axis: int | None) -> None:
        if axis == self._gizmo_hover_axis:
            return
        self._gizmo_hover_axis = axis
        self.setCursor(self._tool_cursor())
        self._overlay.update()

    def _begin_gizmo_drag(self, axis: int, pos: QPointF) -> bool:
        geo = self.gizmo_screen_geometry()
        if geo is None or self.scene is None:
            return False
        self._clear_hover()
        self.clear_blender_preview()
        self._gizmo_drag_axis = int(axis)
        self._gizmo_screen_vec = np.asarray(geo[2][axis], dtype=np.float64)
        self._gizmo_drag_delta = np.zeros(3)
        self._gizmo_base_positions = np.array(self.scene.positions, dtype=np.float64, copy=True)
        self._dragging = True
        self._drag_mode = "gizmo"
        self._cam_drag_started = False
        self._press_pos = pos
        self._last_pos = pos
        self._total_drag_px = 0.0
        self._interacting = True
        self.edit_readout = ""
        # Not interaction_started: that handler re-derives a PERSP camera location, which would move
        # the projection the cached screen vector was measured in.
        self.gizmo_drag_started.emit()
        return True

    def _update_gizmo_drag(self, pos: QPointF, mods: Any) -> None:
        gz = self.edit_gizmo
        axis = self._gizmo_drag_axis
        base = self._gizmo_base_positions
        if gz is None or axis is None or base is None or self.scene is None:
            return
        dist = axis_drag_distance((pos.x() - self._press_pos.x(), pos.y() - self._press_pos.y()), self._gizmo_screen_vec)
        if mods & Qt.KeyboardModifier.ControlModifier:
            dist = round(dist * 10.0) / 10.0  # Ctrl snaps to 0.1 Å
        self._gizmo_drag_delta = gz["axes"][axis] * dist
        idx = [i for i in self.edit_preview_indices if 0 <= i < len(base)]
        if len(base) == len(self.scene.positions) and idx:
            moved = base.copy()
            moved[idx] += self._gizmo_drag_delta
            self.scene.update_frame_positions(moved)
            self.mark_dirty(atoms=True, bonds=True)
        lengths = gz.get("lattice_lengths")
        self.edit_readout = format_delta_readout(
            dist, gz["labels"][axis], lattice_length=None if lengths is None else lengths[axis]
        )
        self.update()
        self._overlay.update()

    def _restore_gizmo_preview(self) -> None:
        base = self._gizmo_base_positions
        if base is not None and self.scene is not None and len(base) == len(self.scene.positions):
            self.scene.update_frame_positions(base)
            self.mark_dirty(atoms=True, bonds=True)
        self._gizmo_base_positions = None
        self._gizmo_drag_axis = None
        self._gizmo_drag_delta = np.zeros(3)
        self.edit_readout = ""

    def cancel_gizmo_drag(self) -> bool:
        """Abort a gizmo drag and put the previewed atoms back; True when a drag was active."""
        if self._gizmo_drag_axis is None:
            return False
        self._restore_gizmo_preview()
        if self._drag_mode == "gizmo":
            self._dragging = False
            self._drag_mode = None
        self._interacting = False
        self.update()
        self._overlay.update()
        self.gizmo_drag_aborted.emit()
        return True

    def _finish_gizmo_drag(self) -> None:
        delta = np.array(self._gizmo_drag_delta, dtype=np.float64)
        self._restore_gizmo_preview()
        self.update()
        self._overlay.update()
        if float(np.linalg.norm(delta)) > DRAG_EPSILON_A:
            self.gizmo_drag_finished.emit(delta)
        else:
            self.gizmo_drag_aborted.emit()

    def _queue_build_click(self, idx: int | None, x: float, y: float) -> None:
        """Hold a Build click for one double-click interval so a double-click can substitute instead."""
        new_idx = -1 if idx is None else int(idx)
        prev = self._pending_build_click
        if prev is not None:
            prev_idx, px, py = prev
            drag_d = max(4.0, float(QApplication.startDragDistance()))
            if prev_idx != new_idx or math.hypot(float(x) - px, float(y) - py) > drag_d:
                self._flush_pending_build_click()
        self._pending_build_click = (new_idx, float(x), float(y))
        self._build_click_timer.start(max(120, int(QApplication.doubleClickInterval())))

    def cancel_pending_build_click(self) -> bool:
        self._build_click_timer.stop()
        had = self._pending_build_click is not None
        self._pending_build_click = None
        return had

    def _flush_pending_build_click(self) -> bool:
        """Emit the held Build click now (timer timeout; tests call it directly)."""
        self._build_click_timer.stop()
        pending = self._pending_build_click
        self._pending_build_click = None
        if pending is None:
            return False
        self.build_clicked.emit(*pending)
        return True

    def _colorbar_hit(self, pos: QPointF) -> bool:
        """True when ``pos`` lies on the painted ``color_by`` colorbar card."""
        rect = self._colorbar_hit_rect
        return bool(
            rect is not None
            and self.scene is not None
            and getattr(self.scene, "colormap_info", None) is not None
            and rect.contains(pos)
        )

    def _set_colorbar_hover(self, hovering: bool) -> None:
        """Open-hand cursor while the pointer rests on the draggable colorbar."""
        if bool(hovering) == self._colorbar_hover:
            return
        self._colorbar_hover = bool(hovering)
        self.setCursor(Qt.CursorShape.OpenHandCursor if hovering else self._tool_cursor())

    def set_measurement_hud_text(self, text: str) -> None:
        """Set or clear the top-right viewport measurement HUD readout (non-exported)."""
        clean = str(text or "").strip()
        if clean != self._measurement_hud_text:
            self._measurement_hud_text = clean
            if not clean:
                self._measurement_hud_rect = None
            self._overlay.update()

    def set_show_render_frame(self, enabled: bool) -> None:
        self.show_render_frame = bool(enabled)
        if not self.show_render_frame:
            self._render_frame_pill_rect = None
        self._overlay.update()

    def set_show_fps_overlay(self, enabled: bool) -> None:
        self.show_fps_overlay = bool(enabled)
        if not self.show_fps_overlay:
            self._fps_timestamps.clear()
            self._fps_text = ""
            self._fps_badge_rect = None
        self._overlay.update()

    def _clear_hover(self) -> None:
        self._hover_timer.stop()
        self._hover_pending_pos = None
        if self._hovered_atom_idx is not None or self._hover_ring_rect is not None or self._hover_chip_rect is not None:
            self._hovered_atom_idx = None
            self._last_hover_chip_text = ""
            self._hover_ring_rect = None
            self._hover_chip_rect = None
            self._overlay.update()

    def _on_hover_timer(self) -> None:
        if (
            self._interacting
            or self._dragging
            or self.emblem_mode
            or self.scene is None
            or not self.scene.show_atoms
            or self._preview_has_baked_overlays
            or self._hover_pending_pos is None
        ):
            self._clear_hover()
            return
        idx = self.pick_atom(self._hover_pending_pos.x(), self._hover_pending_pos.y())
        if idx != self._hovered_atom_idx:
            self._hovered_atom_idx = idx
            if idx is None:
                self._last_hover_chip_text = ""
                self._hover_ring_rect = None
                self._hover_chip_rect = None
            self._overlay.update()

    @property
    def gl_active(self) -> bool:
        return bool(self._gl_ready and not self._gl_failed)

    @property
    def is_interacting(self) -> bool:
        return bool(self._interacting)

    def has_blender_preview(self) -> bool:
        return self._blender_pixmap is not None and not self._blender_pixmap.isNull()

    def _use_software_fallback(self) -> bool:
        return bool(self._gl_failed or (is_headless_qpa() and not self._gl_ready))

    def active_overlay_pixmap(self) -> QPixmap | None:
        if self._blender_pixmap is not None and not self._blender_pixmap.isNull():
            return self._blender_pixmap
        if self._use_software_fallback() and self._fallback_pixmap is not None and not self._fallback_pixmap.isNull():
            return self._fallback_pixmap
        return None

    def set_scene(
        self,
        scene: ViewportScene | None,
        res_w: int = 1400,
        res_h: int = 1400,
        dark_backdrop: bool = True,
        structure_summary: str = "",
        material_finish: str = "studio",
        backdrop_mode: str | None = None,
    ) -> None:
        self.cancel_pending_build_click()
        self.scene = scene
        self.res_w = max(16, int(res_w))
        self.res_h = max(16, int(res_h))
        if backdrop_mode is not None:
            norm = str(backdrop_mode).strip().lower()
            self.backdrop_mode = norm if norm in ("dark", "white", "transparent", "image") else "dark"
            self.dark_backdrop = self._custom_bg_is_dark if self.backdrop_mode == "image" else (self.backdrop_mode != "white")
        else:
            self.dark_backdrop = bool(dark_backdrop)
            if self.backdrop_mode not in ("dark", "white", "transparent", "image"):
                self.backdrop_mode = "dark" if self.dark_backdrop else "white"
        self.structure_summary = structure_summary
        self.material_finish = material_finish
        if scene is None or self._hovered_atom_idx is None or self._hovered_atom_idx >= len(scene.positions):
            self._hovered_atom_idx = None
            self._last_hover_chip_text = ""
            self._hover_ring_rect = None
            self._hover_chip_rect = None
        self.mark_geometry_dirty()
        self.update()
        self._overlay.update()

    def set_backdrop_mode(self, mode: str) -> None:
        norm = str(mode).strip().lower()
        if norm not in ("dark", "white", "transparent", "image"):
            norm = "dark"
        self.backdrop_mode = norm
        self.dark_backdrop = self._custom_bg_is_dark if norm == "image" else (norm != "white")
        if self.scene is not None:
            self.scene.dark_backdrop = self.dark_backdrop
        self.mark_geometry_dirty()
        self.update()
        self._overlay.update()

    def set_custom_bg_image(self, pil_img: Any) -> None:
        """Load a custom background ``PIL.Image`` for viewport GL & overlay rendering."""
        if pil_img is None:
            self._custom_bg_pil = None
            self._custom_bg_pixmap = None
            self._custom_bg_is_dark = True
            self._custom_bg_dirty = True
            self.update()
            self._overlay.update()
            return
        from PIL import Image

        rgba = pil_img.convert("RGBA")
        if max(rgba.size) > 2560:
            rgba = rgba.copy()
            rgba.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
        # Estimate perceptual luminance quickly on downsampled copy
        thumb = np.asarray(rgba.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
        lum = float(np.mean(0.299 * thumb[:, :, 0] + 0.587 * thumb[:, :, 1] + 0.114 * thumb[:, :, 2]))
        self._custom_bg_pil = rgba
        self._custom_bg_pixmap = pil_to_qpixmap(rgba)
        self._custom_bg_is_dark = lum < 150.0
        self._custom_bg_dirty = True
        if self.backdrop_mode == "image":
            self.dark_backdrop = self._custom_bg_is_dark
            if self.scene is not None:
                self.scene.dark_backdrop = self.dark_backdrop
            self.mark_geometry_dirty()
        self.update()
        self._overlay.update()

    def set_adaptive_drag_lod(self, enabled: bool) -> None:
        self.adaptive_drag_lod = bool(enabled)
        self.update()

    def set_viewport_quality(self, quality: str) -> str:
        """Apply viewport GPU rendering quality preset ('Low', 'Medium', 'High')."""
        norm = normalize_viewport_quality(quality)
        self.viewport_quality = norm
        target_seg = int(VIEWPORT_QUALITY_PRESETS[norm]["mesh_segments"])
        if target_seg != self._unit_mesh_segments:
            self._unit_mesh_segments = target_seg
            self._unit_meshes_dirty = True
        self.update()
        return norm

    def _quality_preset(self) -> dict[str, Any]:
        return VIEWPORT_QUALITY_PRESETS.get(self.viewport_quality, VIEWPORT_QUALITY_PRESETS["Medium"])

    def _upload_unit_meshes(self) -> None:
        if not self._vbo_unit_cyl or not self._vbo_unit_cone:
            return
        seg = max(6, int(self._unit_mesh_segments))
        cyl_mesh = _build_unit_cylinder_mesh_f32(seg)
        self._n_unit_cyl_verts = int(cyl_mesh.shape[0])
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_unit_cyl)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, cyl_mesh.nbytes, cyl_mesh, gl.GL_STATIC_DRAW)

        cone_mesh = _build_unit_cone_mesh_f32(seg)
        self._n_unit_cone_verts = int(cone_mesh.shape[0])
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_unit_cone)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, cone_mesh.nbytes, cone_mesh, gl.GL_STATIC_DRAW)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        self._unit_meshes_dirty = False

    def _is_drag_lod_active(self) -> bool:
        qp = self._quality_preset()
        return bool(
            self.adaptive_drag_lod
            and self._interacting
            and (self._n_atoms + self._n_atoms_trans) > int(qp["drag_lod_atom_threshold"])
            and (self._n_bonds + self._n_bonds_trans) > int(qp["drag_lod_bond_threshold"])
        )

    def mark_dirty(
        self,
        atoms: bool = False,
        bonds: bool = False,
        lines: bool = False,
        poly: bool = False,
        glows: bool = False,
        isos: bool = False,
    ) -> None:
        """Mark specific GPU buffer groups dirty for partial scene uploads."""
        if not (atoms or bonds or lines or poly or glows or isos):
            return
        if atoms:
            self._dirty_atoms = True
        if bonds:
            self._dirty_bonds = True
        if lines:
            self._dirty_lines = True
        if poly:
            self._dirty_poly = True
        if glows:
            self._dirty_glows = True
        if isos:
            self._dirty_isos = True
        self._geom_dirty = True
        if self._use_software_fallback():
            self._refresh_fallback_pixmap()

    def mark_geometry_dirty(self) -> None:
        self._dirty_isos = True
        try:
            self.mark_dirty(atoms=True, bonds=True, lines=True, poly=True, glows=True, isos=True)
        except TypeError:
            self.mark_dirty(atoms=True, bonds=True, lines=True, poly=True, glows=True)

    def mark_atoms_dirty(self) -> None:
        """Mark only atom instance buffers dirty so selection/opacity updates skip bond/line rebuilds."""
        self.mark_dirty(atoms=True)

    def set_blender_preview(self, pil_img_or_pixmap: Any, *, baked_overlays: bool = False) -> None:
        if pil_img_or_pixmap is None:
            self.clear_blender_preview()
            return
        self._preview_has_baked_overlays = bool(baked_overlays)
        if isinstance(pil_img_or_pixmap, QPixmap):
            self._blender_pixmap = pil_img_or_pixmap
            self._blender_pil = None
        else:
            self._blender_pil = pil_img_or_pixmap
            self._blender_pixmap = pil_to_qpixmap(pil_img_or_pixmap)
        self._overlay.update()

    def clear_blender_preview(self) -> None:
        self._preview_has_baked_overlays = False
        if self._blender_pixmap is not None or self._blender_pil is not None:
            self._blender_pixmap = None
            self._blender_pil = None
            self._overlay.update()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self._axes_hit_rect = None
        self._scale_bar_hit_rect = None
        self._last_hud_bounds_sig = None
        self._overlay.setGeometry(self.rect())
        if self._use_software_fallback():
            self._refresh_fallback_pixmap()

    def resizeGL(self, w: int, h: int) -> None:
        if not self._gl_ready or self._gl_failed:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        fb_w = max(1, int(w * dpr + 0.5))
        fb_h = max(1, int(h * dpr + 0.5))
        if self._wboit_size != (0, 0) and self._wboit_size != (fb_w, fb_h):
            self._wboit_size = (0, 0)
            self._wboit_attached_depth = 0
        if self._wboit_opaque_size != (0, 0) and self._wboit_opaque_size != (fb_w, fb_h):
            self._wboit_opaque_size = (0, 0)

    def paintEvent(self, event: Any) -> None:
        if self._use_software_fallback() and self.scene is not None and (self._fallback_pixmap is None or self._fallback_pixmap.isNull()):
            self._refresh_fallback_pixmap()
        super().paintEvent(event)

    def grabFramebuffer(self) -> QImage:
        if self.gl_active:
            img = super().grabFramebuffer()
            if not img.isNull():
                return img
        cw = max(1, int(self.width()))
        ch = max(1, int(self.height()))
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pw = max(1, int(round(cw * dpr)))
        ph = max(1, int(round(ch * dpr)))
        qimg = QImage(pw, ph, QImage.Format.Format_RGBA8888)
        qimg.setDevicePixelRatio(dpr)
        if self.backdrop_mode == "dark":
            qimg.fill(QColor(14, 18, 22, 255))
        elif self.backdrop_mode == "white":
            qimg.fill(QColor(255, 255, 255, 255))
        else:
            qimg.fill(QColor(0, 0, 0, 0))
        if self.scene is not None and (self._fallback_pixmap is None or self._fallback_pixmap.isNull()):
            self._refresh_fallback_pixmap()
        painter = QPainter(qimg)
        self._overlay.paint_onto(painter, cw, ch, include_active_pixmap=True, for_export=False)
        painter.end()
        return qimg

    def frame_rect(self) -> tuple[float, float, float, float] | None:
        cw = max(1.0, float(self.width()))
        ch = max(1.0, float(self.height()))
        if self._blender_pixmap is not None and not self._blender_pixmap.isNull():
            iw = max(1.0, float(self._blender_pixmap.width()))
            ih = max(1.0, float(self._blender_pixmap.height()))
            pad = min(14.0, min(cw, ch) * 0.12)
            scale = max(1e-4, min((cw - pad) / iw, (ch - pad) / ih))
            fw, fh = iw * scale, ih * scale
            return ((cw - fw) * 0.5, (ch - fh) * 0.5, fw, fh)
        if self.scene is None:
            return None
        pad = min(14.0, min(cw, ch) * 0.12)
        scale = max(1e-4, min((cw - pad) / self.res_w, (ch - pad) / self.res_h))
        fw = self.res_w * scale
        fh = self.res_h * scale
        return ((cw - fw) * 0.5, (ch - fh) * 0.5, fw, fh)

    def _px_per_angstrom_for_frame(self, fw: float, fh: float) -> float:
        if self.scene is not None and hasattr(self.scene, "ortho_px_per_a"):
            return self.scene.ortho_px_per_a(fw, fh, self.res_w, self.res_h)
        ortho = self.scene.ortho_scale if self.scene is not None else 20.0
        return (fw / max(1e-3, ortho)) if self.res_w >= self.res_h else (fh / max(1e-3, ortho))

    def _px_per_angstrom(self) -> float:
        rect = self.frame_rect()
        if rect is None:
            return 20.0
        return self._px_per_angstrom_for_frame(rect[2], rect[3])

    def pick_atom(self, x: float, y: float) -> int | None:
        """Pick the front-most atom at widget coordinates ``(x, y)``."""
        if self.scene is None:
            return None
        rect = self.frame_rect()
        if rect is None:
            return None
        fx0, fy0, fw, fh = rect
        u = (float(x) - fx0) / max(1.0, fw)
        v = (float(y) - fy0) / max(1.0, fh)
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        return self.scene.pick_atom_at(u, v, self.res_w, self.res_h, frame_w_px=fw, frame_h_px=fh)

    def _hud_bounds(self) -> tuple[float, float, float, float]:
        """Return active bounds for corner HUD overlays (frame_rect in previews/cropped exports, full widget in live 3D)."""
        if self.has_blender_preview() or (self.scene is not None and self.scene.show_output_mask):
            rect = self.frame_rect()
            if rect is not None:
                return rect
        return (0.0, 0.0, max(1.0, float(self.width())), max(1.0, float(self.height())))

    def _axes_center(self) -> tuple[float, float, float] | None:
        if self.scene is None or not self.scene.show_axes:
            return None
        fx0, fy0, fw, hh = self._hud_bounds()
        sc = max(0.85, min(1.25, float(getattr(self, "ui_scale", 1.0))))
        arm_len = max(24.0 * sc, min(36.0 * sc, min(fw, hh) * 0.072 * sc))
        margin_r = arm_len * 1.45
        cx = max(fx0 + margin_r, min(fx0 + fw - margin_r, fx0 + self.scene.axes_pos[0] * fw))
        cy = max(fy0 + margin_r, min(fy0 + hh - margin_r, fy0 + self.scene.axes_pos[1] * hh))
        return (cx, cy, max(36.0 * sc, arm_len * 1.25))

    def _refresh_fallback_pixmap(self) -> None:
        if self.scene is None:
            self._fallback_pixmap = None
            return
        prev_mask = bool(getattr(self.scene, "show_output_mask", False))
        try:
            self.scene.show_output_mask = False
            cw = max(64, int(self.width()))
            ch = max(64, int(self.height()))
            img = self.scene.render_image(
                cw,
                ch,
                self.res_w,
                self.res_h,
                interactive=self._interacting,
                include_overlays=False,
            )
            iw, ih = max(1, img.width), max(1, img.height)
            pad = min(14.0, min(iw, ih) * 0.12)
            scale = max(1e-4, min((iw - pad) / max(1, self.res_w), (ih - pad) / max(1, self.res_h)))
            fw_i = max(4, int(round(self.res_w * scale)))
            fh_i = max(4, int(round(self.res_h * scale)))
            fx0 = max(0, int(round((iw - fw_i) * 0.5)))
            fy0 = max(0, int(round((ih - fh_i) * 0.5)))
            if iw >= fx0 + fw_i and ih >= fy0 + fh_i:
                img = img.crop((fx0, fy0, fx0 + fw_i, fy0 + fh_i))
            self._fallback_pixmap = pil_to_qpixmap(img)
        except (OSError, RuntimeError, ValueError, TypeError):
            self._fallback_pixmap = None
        finally:
            self.scene.show_output_mask = prev_mask

    def _uloc(self, prog: int, name: str) -> int:
        key = (int(prog), name)
        loc = self._uniform_locs.get(key)
        if loc is None:
            loc = int(gl.glGetUniformLocation(prog, name))
            self._uniform_locs[key] = loc
        return loc

    def initializeGL(self) -> None:
        if _HAS_PYOPENGL is False:
            self._gl_failed = True
            return
        self._uniform_locs.clear()
        try:
            self._prog_sphere = _compile_program(_SPHERE_VERT, _SPHERE_FRAG)
            self._prog_bond = _compile_program(_BOND_VERT, _BOND_FRAG)
            self._prog_flat = _compile_program(_FLAT_VERT, _FLAT_FRAG)
            try:
                self._prog_poly = _compile_program(_POLY_VERT, _POLY_FRAG)
            except _GL_TEARDOWN_ERRORS:
                self._prog_poly = 0
            try:
                self._prog_vec_mesh = _compile_program(_VEC_MESH_VERT, _VEC_MESH_FRAG)
            except _GL_TEARDOWN_ERRORS:
                self._prog_vec_mesh = 0
            try:
                self._prog_iso = _compile_program(_ISO_VERT, _ISO_FRAG)
            except _GL_TEARDOWN_ERRORS:
                self._prog_iso = 0
            self._prog_bg = _compile_program(_CHECKER_VERT, _CHECKER_FRAG)
            try:
                self._prog_bg_img = _compile_program(_BG_IMG_VERT, _BG_IMG_FRAG)
            except _GL_TEARDOWN_ERRORS:
                self._prog_bg_img = 0
            try:
                self._prog_glow = _compile_program(_GLOW_VERT, _GLOW_FRAG)
            except _GL_TEARDOWN_ERRORS:
                self._prog_glow = 0
            try:
                self._prog_coc = _compile_program(_DOF_VERT, _COC_TILE_FRAG)
            except _GL_TEARDOWN_ERRORS:
                self._prog_coc = 0
            try:
                self._prog_dof = _compile_program(_DOF_VERT, _DOF_FRAG)
            except _GL_TEARDOWN_ERRORS:
                self._prog_dof = 0
            try:
                self._prog_wboit_comp = _compile_program(_DOF_VERT, _WBOIT_COMP_FRAG)
            except _GL_TEARDOWN_ERRORS:
                self._prog_wboit_comp = 0
            self._probe_wboit_support()
            self._vao_bg = int(gl.glGenVertexArrays(1))

            self._vao_glow = int(gl.glGenVertexArrays(1))
            self._vbo_glow = int(gl.glGenBuffers(1))
            gl.glBindVertexArray(self._vao_glow)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_glow)
            stride_g = 9 * 4
            for loc, cnt, off in ((0, 3, 0), (1, 2, 3 * 4), (2, 4, 5 * 4)):
                gl.glEnableVertexAttribArray(loc)
                gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_g, ctypes.c_void_p(off))
                gl.glVertexAttribDivisor(loc, 1)

            stride_s = SPHERE_INSTANCE_FLOATS * 4
            sphere_attribs = ((0, 3, 0), (1, 1, 3 * 4), (2, 4, 4 * 4), (3, 4, 8 * 4), (4, 4, 12 * 4), (5, 1, 16 * 4))
            self._vao_sphere = int(gl.glGenVertexArrays(1))
            self._vbo_sphere = int(gl.glGenBuffers(1))
            self._vbo_sphere_ao = int(gl.glGenBuffers(1))
            gl.glBindVertexArray(self._vao_sphere)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_sphere)
            for loc, cnt, off in sphere_attribs:
                gl.glEnableVertexAttribArray(loc)
                gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_s, ctypes.c_void_p(off))
                gl.glVertexAttribDivisor(loc, 1)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_sphere_ao)
            gl.glEnableVertexAttribArray(6)
            gl.glVertexAttribPointer(6, 4, gl.GL_FLOAT, gl.GL_FALSE, 4 * 4, ctypes.c_void_p(0))
            gl.glVertexAttribDivisor(6, 1)

            self._vao_sphere_trans = int(gl.glGenVertexArrays(1))
            self._vbo_sphere_trans = int(gl.glGenBuffers(1))
            self._vbo_sphere_trans_ao = int(gl.glGenBuffers(1))
            gl.glBindVertexArray(self._vao_sphere_trans)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_sphere_trans)
            for loc, cnt, off in sphere_attribs:
                gl.glEnableVertexAttribArray(loc)
                gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_s, ctypes.c_void_p(off))
                gl.glVertexAttribDivisor(loc, 1)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_sphere_trans_ao)
            gl.glEnableVertexAttribArray(6)
            gl.glVertexAttribPointer(6, 4, gl.GL_FLOAT, gl.GL_FALSE, 4 * 4, ctypes.c_void_p(0))
            gl.glVertexAttribDivisor(6, 1)

            stride_b = 15 * 4
            self._vao_bond = int(gl.glGenVertexArrays(1))
            self._vbo_bond = int(gl.glGenBuffers(1))
            gl.glBindVertexArray(self._vao_bond)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_bond)
            for loc, cnt, off in ((0, 3, 0), (1, 3, 3 * 4), (2, 2, 6 * 4), (3, 4, 8 * 4), (4, 3, 12 * 4)):
                gl.glEnableVertexAttribArray(loc)
                gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_b, ctypes.c_void_p(off))
                gl.glVertexAttribDivisor(loc, 1)

            self._vao_bond_trans = int(gl.glGenVertexArrays(1))
            self._vbo_bond_trans = int(gl.glGenBuffers(1))
            gl.glBindVertexArray(self._vao_bond_trans)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_bond_trans)
            for loc, cnt, off in ((0, 3, 0), (1, 3, 3 * 4), (2, 2, 6 * 4), (3, 4, 8 * 4), (4, 3, 12 * 4)):
                gl.glEnableVertexAttribArray(loc)
                gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_b, ctypes.c_void_p(off))
                gl.glVertexAttribDivisor(loc, 1)

            self._vao_lines = int(gl.glGenVertexArrays(1))
            self._vbo_lines = int(gl.glGenBuffers(1))
            gl.glBindVertexArray(self._vao_lines)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_lines)
            stride_f = 7 * 4
            for loc, cnt, off in ((0, 3, 0), (1, 4, 3 * 4)):
                gl.glEnableVertexAttribArray(loc)
                gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_f, ctypes.c_void_p(off))

            self._vao_poly = int(gl.glGenVertexArrays(1))
            self._vbo_poly = int(gl.glGenBuffers(1))
            gl.glBindVertexArray(self._vao_poly)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_poly)
            stride_p = 10 * 4
            for loc, cnt, off in ((0, 3, 0), (1, 3, 3 * 4), (2, 4, 6 * 4)):
                gl.glEnableVertexAttribArray(loc)
                gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_p, ctypes.c_void_p(off))

            self._vao_iso = int(gl.glGenVertexArrays(1))
            self._vbo_iso = int(gl.glGenBuffers(1))
            self._ebo_iso = int(gl.glGenBuffers(1))
            gl.glBindVertexArray(self._vao_iso)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_iso)
            stride_iso = 15 * 4
            for loc, cnt, off in ((0, 3, 0), (1, 3, 3 * 4), (2, 4, 6 * 4), (3, 4, 10 * 4), (4, 1, 14 * 4)):
                gl.glEnableVertexAttribArray(loc)
                gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_iso, ctypes.c_void_p(off))
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self._ebo_iso)

            # Static unit meshes & instanced VAOs for opaque 3D vector shafts and cones
            init_seg = max(6, int(self._unit_mesh_segments))
            cyl_mesh = _build_unit_cylinder_mesh_f32(init_seg)
            self._n_unit_cyl_verts = int(cyl_mesh.shape[0])
            self._vbo_unit_cyl = int(gl.glGenBuffers(1))
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_unit_cyl)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, cyl_mesh.nbytes, cyl_mesh, gl.GL_STATIC_DRAW)

            cone_mesh = _build_unit_cone_mesh_f32(init_seg)
            self._n_unit_cone_verts = int(cone_mesh.shape[0])
            self._vbo_unit_cone = int(gl.glGenBuffers(1))
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_unit_cone)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, cone_mesh.nbytes, cone_mesh, gl.GL_STATIC_DRAW)
            self._unit_meshes_dirty = False

            stride_mesh = 6 * 4
            stride_vec_inst = 10 * 4
            for vao_attr, mesh_vbo, inst_vbo_attr in (
                ("_vao_vec_shaft", self._vbo_unit_cyl, "_vbo_vec_shaft"),
                ("_vao_vec_cone", self._vbo_unit_cone, "_vbo_vec_cone"),
                ("_vao_poly_cyl", self._vbo_unit_cyl, "_vbo_poly_cyl"),
                ("_vao_cell_cyl", self._vbo_unit_cyl, "_vbo_cell_cyl"),
            ):
                vao_id = int(gl.glGenVertexArrays(1))
                inst_vbo_id = int(gl.glGenBuffers(1))
                setattr(self, vao_attr, vao_id)
                setattr(self, inst_vbo_attr, inst_vbo_id)
                gl.glBindVertexArray(vao_id)
                gl.glBindBuffer(gl.GL_ARRAY_BUFFER, mesh_vbo)
                for loc, cnt, off in ((0, 3, 0), (1, 3, 3 * 4)):
                    gl.glEnableVertexAttribArray(loc)
                    gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_mesh, ctypes.c_void_p(off))
                    gl.glVertexAttribDivisor(loc, 0)
                gl.glBindBuffer(gl.GL_ARRAY_BUFFER, inst_vbo_id)
                for loc, cnt, off in ((2, 3, 0), (3, 3, 3 * 4), (4, 1, 6 * 4), (5, 3, 7 * 4)):
                    gl.glEnableVertexAttribArray(loc)
                    gl.glVertexAttribPointer(loc, cnt, gl.GL_FLOAT, gl.GL_FALSE, stride_vec_inst, ctypes.c_void_p(off))
                    gl.glVertexAttribDivisor(loc, 1)

            gl.glBindVertexArray(0)
            gl.glEnable(gl.GL_DEPTH_TEST)
            gl.glDepthFunc(gl.GL_LEQUAL)
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            ctx = self.context()
            if ctx is not None and not self._about_to_destroy_connected:
                try:
                    ctx.aboutToBeDestroyed.connect(self.cleanup_gl)
                    self._about_to_destroy_connected = True
                except (RuntimeError, AttributeError):
                    pass
            self._gl_ready = True
            self._geom_dirty = True
            self._dirty_atoms = True
            self._dirty_bonds = True
            self._dirty_lines = True
            self._dirty_poly = True
            self._dirty_glows = True
            self._dirty_isos = True
        except (*_GL_TEARDOWN_ERRORS, ValueError, TypeError, AttributeError):
            self.cleanup_gl()
            self._gl_failed = True
            self._gl_ready = False
            self._refresh_fallback_pixmap()

    def _upload_vbo(
        self,
        vbo_id: int,
        cap_attr: str,
        arr: np.ndarray | None,
        usage: int | None = None,
    ) -> int:
        if not vbo_id or arr is None or arr.size == 0:
            return 0
        arr_c = np.ascontiguousarray(arr, dtype=np.float32)
        nbytes = int(arr_c.nbytes)
        if nbytes == 0:
            return 0
        eff_usage = int(gl.GL_DYNAMIC_DRAW if usage is None else usage)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo_id)
        cap = int(getattr(self, cap_attr, 0))
        if nbytes <= cap:
            gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, nbytes, arr_c)
        else:
            new_cap = max(nbytes, int(nbytes * 1.25))
            gl.glBufferData(gl.GL_ARRAY_BUFFER, new_cap, None, eff_usage)
            gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, nbytes, arr_c)
            setattr(self, cap_attr, new_cap)
        return int(arr_c.shape[0])

    def _upload_ebo(
        self,
        ebo_id: int,
        cap_attr: str,
        arr: np.ndarray | None,
        usage: int | None = None,
    ) -> int:
        if not ebo_id or arr is None or arr.size == 0:
            return 0
        arr_c = np.ascontiguousarray(arr, dtype=np.uint32)
        nbytes = int(arr_c.nbytes)
        if nbytes == 0:
            return 0
        eff_usage = int(gl.GL_DYNAMIC_DRAW if usage is None else usage)
        gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, ebo_id)
        cap = int(getattr(self, cap_attr, 0))
        if nbytes <= cap:
            gl.glBufferSubData(gl.GL_ELEMENT_ARRAY_BUFFER, 0, nbytes, arr_c)
        else:
            new_cap = max(nbytes, int(nbytes * 1.25))
            gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, new_cap, None, eff_usage)
            gl.glBufferSubData(gl.GL_ELEMENT_ARRAY_BUFFER, 0, nbytes, arr_c)
            setattr(self, cap_attr, new_cap)
        return int(arr_c.size)

    def _upload_scene_buffers(self) -> None:
        self._geom_dirty = False
        dirty_atoms = self._dirty_atoms
        dirty_bonds = self._dirty_bonds
        dirty_lines = self._dirty_lines
        dirty_poly = self._dirty_poly
        dirty_glows = self._dirty_glows
        dirty_isos = self._dirty_isos
        self._dirty_atoms = False
        self._dirty_bonds = False
        self._dirty_lines = False
        self._dirty_poly = False
        self._dirty_glows = False
        self._dirty_isos = False

        if not self._gl_ready or self.scene is None:
            self._n_atoms = 0
            self._n_atoms_trans = 0
            self._n_bonds = 0
            self._n_bonds_trans = 0
            self._n_vec_shafts = 0
            self._n_vec_cones = 0
            self._n_poly_cyls = 0
            self._n_cell_cyls = 0
            self._n_line_verts = 0
            self._n_poly_verts = 0
            self._n_iso_indices = 0
            self._n_glows = 0
            self._n_lights = 0
            self._vbo_sphere_cap = 0
            self._vbo_sphere_ao_cap = 0
            self._vbo_sphere_trans_cap = 0
            self._vbo_sphere_trans_ao_cap = 0
            self._vbo_bond_cap = 0
            self._vbo_bond_trans_cap = 0
            self._vbo_vec_shaft_cap = 0
            self._vbo_vec_cone_cap = 0
            self._vbo_poly_cyl_cap = 0
            self._vbo_cell_cyl_cap = 0
            self._vbo_lines_cap = 0
            self._vbo_poly_cap = 0
            self._vbo_iso_cap = 0
            self._ebo_iso_cap = 0
            self._vbo_glow_cap = 0
            self._trans_bonds_need_resort = False
            self._iso_faces_u32 = None
            self._iso_centroids_f32 = None
            self._iso_last_sort_back = None
            self._iso_needs_resort = False
            self._iso_all_opaque = False
            return

        scene = self.scene
        vec_active_mode = str(getattr(scene, "vector_mode", "none") or "none").strip().lower()
        vec_active_src = str(getattr(scene, "vector_source", "") or "").strip()
        has_vecs = bool(
            scene.show_atoms
            and bool(getattr(scene, "vector_enabled", False))
            and getattr(scene, "vectors", None) is not None
            and len(scene.positions) > 0
            and (vec_active_mode != "none" or bool(vec_active_src))
        )
        max_span = 0.0
        max_bound_r = 0.0
        if len(scene.positions) > 0:
            rel_pos = scene.positions - scene.target
            norms_rel = np.linalg.norm(rel_pos, axis=1)
            max_span = max(max_span, float(np.max(norms_rel)))
            vec_pad = float(getattr(scene, "vector_max_len", 3.5)) if has_vecs else 0.0
            max_bound_r = max(max_bound_r, float(np.max(norms_rel + scene.radii)) + vec_pad)
        for coll in (
            getattr(scene, "polyhedra", None) or (),
            getattr(scene, "isosurfaces", None) or (),
            getattr(scene, "lattice_planes", None) or (),
        ):
            for item in coll:
                if not isinstance(item, dict):
                    continue
                verts = item.get("vertices")
                if verts is not None and len(verts) > 0:
                    v_arr = np.asarray(verts, dtype=np.float64)
                    if v_arr.ndim == 2 and v_arr.shape[1] >= 3:
                        v_norms = np.linalg.norm(v_arr[:, :3] - scene.target, axis=1)
                        v_max = float(np.max(v_norms))
                        max_span = max(max_span, v_max)
                        max_bound_r = max(max_bound_r, v_max)
        if len(scene.cell_edges) > 0:
            ce_pts = np.asarray(scene.cell_edges, dtype=np.float64).reshape(-1, 3)
            c_norms = np.linalg.norm(ce_pts - scene.target, axis=1)
            c_max = float(np.max(c_norms))
            max_span = max(max_span, c_max)
            max_bound_r = max(max_bound_r, c_max)
        if max_bound_r > 0.0:
            self._scene_bound_r = max_bound_r
            self._z_half_range = max(25.0, max_span * 2.5, scene.ortho_scale * 1.5)
        else:
            self._scene_bound_r = 10.0
            self._z_half_range = max(50.0, scene.ortho_scale * 1.5)
        _, _, back = quat_to_axes(scene.quat)

        # 1. Atom instances (partitioned into opaque + depth-sorted translucent)
        if dirty_atoms:
            self._trans_sphere_arr = None
            self._trans_sphere_ao_arr = None
            if scene.show_atoms and len(scene.positions) > 0:
                arr = pack_sphere_instances(scene, self.material_finish)
                import hashlib

                pos_arr = np.ascontiguousarray(scene.positions, dtype=np.float64)
                rad_arr = np.ascontiguousarray(scene.radii, dtype=np.float64)
                ao_h = hashlib.blake2b(digest_size=12)
                ao_h.update(pos_arr.tobytes())
                ao_h.update(rad_arr.tobytes())
                ao_key = ao_h.digest()
                if self._sphere_ao_cache_key != ao_key or self._sphere_ao_cache_arr is None:
                    self._sphere_ao_cache_arr = _compute_sphere_bent_ao(pos_arr, rad_arr)
                    self._sphere_ao_cache_key = ao_key
                ao_all = self._sphere_ao_cache_arr
                vis_mask = arr[:, 7] > 0.005
                arr = arr[vis_mask]
                ao_vis = ao_all[vis_mask]
                trans_mask = arr[:, 7] < 0.99
                opaque_arr = arr[~trans_mask]
                opaque_ao = np.ascontiguousarray(ao_vis[~trans_mask], dtype=np.float32)
                self._n_atoms = self._upload_vbo(self._vbo_sphere, "_vbo_sphere_cap", opaque_arr, gl.GL_DYNAMIC_DRAW)
                if len(opaque_ao) > 0:
                    self._upload_vbo(self._vbo_sphere_ao, "_vbo_sphere_ao_cap", opaque_ao, gl.GL_DYNAMIC_DRAW)

                trans_arr = arr[trans_mask]
                trans_ao = np.ascontiguousarray(ao_vis[trans_mask], dtype=np.float32)
                if len(trans_arr) > 0:
                    self._trans_sphere_arr = np.ascontiguousarray(trans_arr, dtype=np.float32)
                    self._trans_sphere_ao_arr = trans_ao
                    if self._wboit_supported:
                        trans_upload = self._trans_sphere_arr
                        trans_ao_upload = self._trans_sphere_ao_arr
                    else:
                        z_ord = _depth_sort_indices(self._trans_sphere_arr[:, 0:3], scene.target, back)
                        trans_upload = np.ascontiguousarray(self._trans_sphere_arr[z_ord], dtype=np.float32)
                        trans_ao_upload = np.ascontiguousarray(self._trans_sphere_ao_arr[z_ord], dtype=np.float32)
                    self._n_atoms_trans = self._upload_vbo(
                        self._vbo_sphere_trans,
                        "_vbo_sphere_trans_cap",
                        trans_upload,
                        gl.GL_DYNAMIC_DRAW,
                    )
                    self._upload_vbo(
                        self._vbo_sphere_trans_ao,
                        "_vbo_sphere_trans_ao_cap",
                        trans_ao_upload,
                        gl.GL_DYNAMIC_DRAW,
                    )
                else:
                    self._n_atoms_trans = 0
            else:
                self._n_atoms = 0
                self._n_atoms_trans = 0

        if dirty_bonds or dirty_poly or (dirty_atoms and (has_vecs or self._n_vec_shafts > 0)):
            if has_vecs:
                v_cfg = scene.vector_cfg() if hasattr(scene, "vector_cfg") else {
                    "enabled": True,
                    "mode": vec_active_mode,
                    "scale": float(getattr(scene, "vector_scale", 1.0)),
                    "color": str(getattr(scene, "vector_color", "#2B8C9E")),
                }
                if vec_active_mode == "none" and not vec_active_src:
                    v_cfg["enabled"] = False
                vec_spec = compute_vector_arrows_spec(
                    scene.positions,
                    scene.vectors,
                    scene.radii,
                    cfg=v_cfg,
                    alphas=scene.atom_alphas,
                    bond_radius=float(getattr(scene, "bond_radius", 0.14)),
                )
                nv = len(vec_spec.starts)
                if nv > 0:
                    vec_origin = np.mean(scene.positions, axis=0, dtype=np.float64)
                    self._vec_origin_f64 = vec_origin
                    shaft_inst = np.empty((nv, 10), dtype=np.float32)
                    shaft_inst[:, 0:3] = (vec_spec.starts - vec_origin).astype(np.float32)
                    shaft_inst[:, 3:6] = (vec_spec.bases - vec_origin).astype(np.float32)
                    shaft_inst[:, 6] = vec_spec.shaft_radii.astype(np.float32)
                    shaft_inst[:, 7:10] = vec_spec.rgb_f32
                    self._n_vec_shafts = self._upload_vbo(
                        self._vbo_vec_shaft, "_vbo_vec_shaft_cap", shaft_inst, gl.GL_DYNAMIC_DRAW
                    )
                    cone_inst = np.empty((nv, 10), dtype=np.float32)
                    cone_inst[:, 0:3] = (vec_spec.bases - vec_origin).astype(np.float32)
                    cone_inst[:, 3:6] = (vec_spec.tips - vec_origin).astype(np.float32)
                    cone_inst[:, 6] = vec_spec.head_radii.astype(np.float32)
                    cone_inst[:, 7:10] = vec_spec.rgb_f32
                    self._n_vec_cones = self._upload_vbo(
                        self._vbo_vec_cone, "_vbo_vec_cone_cap", cone_inst, gl.GL_DYNAMIC_DRAW
                    )
                else:
                    self._n_vec_shafts = 0
                    self._n_vec_cones = 0
            else:
                self._n_vec_shafts = 0
                self._n_vec_cones = 0

        # 2. Single-instance 2-color bond instances (partitioned into opaque + back-to-front translucent)
        if dirty_bonds:
            self._trans_bond_arr = None
            self._trans_bond_mids = None
            self._trans_bonds_need_resort = False
            barr_parts: list[np.ndarray] = []
            if scene.show_atoms and (len(scene.bond_i) > 0 or len(getattr(scene, "dimer_bonds", ())) > 0):
                if hasattr(scene, "_get_bond_instances_f32"):
                    seg_p0, seg_p1, seg_a, seg_b, seg_rads, seg_ca_f32, seg_cb_f32, seg_split = (
                        scene._get_bond_instances_f32()
                    )
                else:
                    seg_p0, seg_p1, seg_a, seg_b, seg_rads, seg_ca, seg_cb, seg_split = (
                        scene._get_bond_instances()
                    )
                    if len(seg_p0) > 0:
                        lut_b = {hx: _hex_to_rgb01(hx) for hx in (set(seg_ca) | set(seg_cb))}
                        seg_ca_f32 = np.asarray([lut_b[hx] for hx in seg_ca], dtype=np.float32)
                        seg_cb_f32 = np.asarray([lut_b[hx] for hx in seg_cb], dtype=np.float32)
                    else:
                        seg_ca_f32 = np.empty((0, 3), dtype=np.float32)
                        seg_cb_f32 = np.empty((0, 3), dtype=np.float32)
                nb = len(seg_p0)
                if nb > 0:
                    barr_bonds = np.empty((nb, 15), dtype=np.float32)
                    barr_bonds[:, 0:3] = seg_p0
                    barr_bonds[:, 3:6] = seg_p1
                    barr_bonds[:, 6] = seg_rads
                    barr_bonds[:, 7] = seg_split
                    barr_bonds[:, 8:11] = seg_ca_f32
                    if len(scene.atom_alphas) == len(scene.positions):
                        aa = np.asarray(scene.atom_alphas, dtype=np.float32)
                        barr_bonds[:, 11] = np.minimum(aa[seg_a], aa[seg_b])
                    else:
                        barr_bonds[:, 11] = 1.0
                    barr_bonds[:, 12:15] = seg_cb_f32
                    barr_parts.append(barr_bonds)

            if barr_parts:
                barr = np.vstack(barr_parts) if len(barr_parts) > 1 else barr_parts[0]
                barr = barr[barr[:, 11] > 0.005]
                b_trans_mask = barr[:, 11] < 0.99
                b_opaque = barr[~b_trans_mask]
                self._n_bonds = self._upload_vbo(self._vbo_bond, "_vbo_bond_cap", b_opaque, gl.GL_STATIC_DRAW)

                b_trans = barr[b_trans_mask]
                if len(b_trans) > 0:
                    self._trans_bond_arr = np.ascontiguousarray(b_trans, dtype=np.float32)
                    self._trans_bond_mids = np.ascontiguousarray(
                        0.5 * (b_trans[:, 0:3] + b_trans[:, 3:6]), dtype=np.float32
                    )
                    if self._wboit_supported:
                        b_upload = self._trans_bond_arr
                    else:
                        b_upload = sort_translucent_by_depth(
                            self._trans_bond_arr,
                            self._trans_bond_mids,
                            scene.target,
                            back,
                        )
                    self._n_bonds_trans = self._upload_vbo(
                        self._vbo_bond_trans,
                        "_vbo_bond_trans_cap",
                        b_upload,
                        gl.GL_DYNAMIC_DRAW,
                    )
                else:
                    self._n_bonds_trans = 0
            else:
                self._n_bonds = 0
                self._n_bonds_trans = 0

        # 3. Line segments & coordination polyhedra + 3D arrowheads
        if dirty_lines or dirty_poly:
            line_chunks: list[np.ndarray] = []
            poly_chunks: list[np.ndarray] = []
            line_verts: list[list[float]] = []
            poly_verts: list[list[float]] = []

            if dirty_lines and len(scene.cell_edges) > 0:
                cr, cg, cb = _hex_to_rgb01(scene.cell_color)
                lum = 0.299 * cr + 0.587 * cg + 0.114 * cb
                if scene.dark_backdrop and lum < 0.25:
                    cr, cg, cb = (0.79, 0.84, 0.88)
                ce_edges = np.asarray(scene.cell_edges, dtype=np.float64).reshape(-1, 2, 3)
                c_rad = float(getattr(scene, "cell_radius", 0.06))
                if c_rad > 0.0 and len(ce_edges) > 0 and self._vbo_cell_cyl:
                    c_org = np.mean(ce_edges.reshape(-1, 3), axis=0, dtype=np.float64)
                    self._cell_cyl_origin_f64 = c_org
                    ccyl_inst = np.empty((len(ce_edges), 10), dtype=np.float32)
                    ccyl_inst[:, 0:3] = (ce_edges[:, 0, :] - c_org).astype(np.float32)
                    ccyl_inst[:, 3:6] = (ce_edges[:, 1, :] - c_org).astype(np.float32)
                    ccyl_inst[:, 6] = c_rad
                    ccyl_inst[:, 7] = cr
                    ccyl_inst[:, 8] = cg
                    ccyl_inst[:, 9] = cb
                    self._n_cell_cyls = self._upload_vbo(
                        self._vbo_cell_cyl, "_vbo_cell_cyl_cap", ccyl_inst, gl.GL_STATIC_DRAW
                    )
                else:
                    self._n_cell_cyls = 0
                    ce_pts = ce_edges.reshape(-1, 3).astype(np.float32)
                    ce_arr = np.empty((len(ce_pts), 7), dtype=np.float32)
                    ce_arr[:, 0:3] = ce_pts
                    ce_arr[:, 3] = cr
                    ce_arr[:, 4] = cg
                    ce_arr[:, 5] = cb
                    ce_arr[:, 6] = 0.90
                    line_chunks.append(ce_arr)
            elif dirty_lines:
                self._n_cell_cyls = 0

            if scene.has_cell and scene.show_cell_vectors and len(scene.cell_edges) > 0:
                vec_defs = (
                    (scene.cell_vecs[0], (0.94, 0.27, 0.27)),
                    (scene.cell_vecs[1], (0.13, 0.77, 0.37)),
                    (scene.cell_vecs[2], (0.23, 0.51, 0.96)),
                )
                for vec, (vr, vg, vb) in vec_defs:
                    vlen = float(np.linalg.norm(vec))
                    if vlen < 1e-6:
                        continue
                    tip = scene.origin + vec * min(0.45, 2.8 / max(1e-3, vlen))
                    shaft_tip = scene.origin + (tip - scene.origin) * 0.78
                    if dirty_lines:
                        line_verts.append([float(scene.origin[0]), float(scene.origin[1]), float(scene.origin[2]), vr, vg, vb, 0.95])
                        line_verts.append([float(shaft_tip[0]), float(shaft_tip[1]), float(shaft_tip[2]), vr, vg, vb, 0.95])
                    if dirty_poly:
                        _append_cone_tris(poly_verts, shaft_tip, tip, 0.14, (vr, vg, vb), alpha=0.98, sides=8)

            if dirty_lines and scene.show_atoms and scene.dashed_pairs and len(scene.positions) > 0:
                dr, dg, db = _hex_to_rgb01(scene.dashed_color)
                for ia, ib in scene.dashed_pairs:
                    if 0 <= ia < len(scene.positions) and 0 <= ib < len(scene.positions):
                        p0, p1 = scene.positions[ia], scene.positions[ib]
                        n_dash = 7
                        for d in range(0, n_dash, 2):
                            t0 = d / n_dash
                            t1 = min(1.0, (d + 0.65) / n_dash)
                            q0 = p0 * (1.0 - t0) + p1 * t0
                            q1 = p0 * (1.0 - t1) + p1 * t1
                            line_verts.append([float(q0[0]), float(q0[1]), float(q0[2]), dr, dg, db, 0.90])
                            line_verts.append([float(q1[0]), float(q1[1]), float(q1[2]), dr, dg, db, 0.90])

            if scene.polyhedra:
                hex_lut: dict[str, tuple[float, float, float]] = {}
                tri_pts_list: list[np.ndarray] = []
                tri_rgba_list: list[tuple[int, float, float, float, float]] = []
                cyl_s_parts: list[np.ndarray] = []
                cyl_e_parts: list[np.ndarray] = []
                cyl_r_parts: list[np.ndarray] = []
                cyl_c_parts: list[np.ndarray] = []
                need_poly_cyls = bool(dirty_poly or dirty_lines)
                for poly in scene.polyhedra:
                    verts = poly.get("vertices", [])
                    if verts is None or len(verts) == 0:
                        continue
                    v_arr = np.asarray(verts, dtype=np.float64)
                    if v_arr.ndim != 2 or v_arr.shape[0] == 0 or v_arr.shape[1] < 3:
                        continue
                    v_xyz = v_arr[:, :3]
                    p_hex = str(poly.get("color", "#38BDF8"))
                    p_rgb = hex_lut.get(p_hex)
                    if p_rgb is None:
                        p_rgb = _hex_to_rgb01(p_hex)
                        hex_lut[p_hex] = p_rgb
                    pr, pg, pb = p_rgb

                    if dirty_poly:
                        faces = poly.get("faces", [])
                        if faces is not None and len(faces) > 0:
                            f_arr = faces if isinstance(faces, np.ndarray) else None
                            if f_arr is None:
                                try:
                                    f_arr = np.asarray(faces, dtype=np.intp)
                                except ValueError:
                                    f_tri = [f for f in faces if len(f) == 3]
                                    f_arr = np.asarray(f_tri, dtype=np.intp) if f_tri else np.empty((0, 3), dtype=np.intp)
                            elif f_arr.dtype != np.intp:
                                f_arr = f_arr.astype(np.intp, copy=False)
                            if f_arr.ndim == 2 and f_arr.shape[1] == 3 and f_arr.shape[0] > 0:
                                pa = float(poly.get("alpha", 0.36))
                                inset = float(poly.get("inset_scale", 0.997))
                                if abs(inset - 1.0) > 1e-5:
                                    centroid = np.mean(v_xyz, axis=0, keepdims=True)
                                    f_verts = centroid + (v_xyz - centroid) * inset
                                else:
                                    f_verts = v_xyz
                                tri_pts_list.append(f_verts[f_arr])
                                tri_rgba_list.append((int(f_arr.shape[0]), pr, pg, pb, pa))

                    if need_poly_cyls:
                        edge_rad = float(poly.get("edge_radius", 0.035))
                        show_c_bonds = bool(poly.get("show_center_bonds", False))
                        edges = poly.get("edges", [])
                        has_edges = bool(edges is not None and len(edges) > 0 and edge_rad > 0.0)
                        cb_rad = float(poly.get("center_bond_radius", edge_rad if edge_rad > 0.0 else 0.035))
                        has_cb = bool(show_c_bonds and cb_rad > 0.0)
                        if has_edges or has_cb:
                            e_hex = str(poly.get("edge_color", "") or "").strip()
                            if e_hex.startswith("#") and len(e_hex) == 7:
                                e_rgb = hex_lut.get(e_hex)
                                if e_rgb is None:
                                    e_rgb = _hex_to_rgb01(e_hex)
                                    hex_lut[e_hex] = e_rgb
                                er, eg, eb = e_rgb
                            else:
                                er, eg, eb = pr * 0.45, pg * 0.45, pb * 0.45
                            if has_edges:
                                e_arr = edges if isinstance(edges, np.ndarray) else None
                                if e_arr is None:
                                    try:
                                        e_arr = np.asarray(edges, dtype=np.intp)
                                    except ValueError:
                                        e_pairs = [e for e in edges if len(e) == 2]
                                        e_arr = np.asarray(e_pairs, dtype=np.intp) if e_pairs else np.empty((0, 2), dtype=np.intp)
                                elif e_arr.dtype != np.intp:
                                    e_arr = e_arr.astype(np.intp, copy=False)
                                if e_arr.ndim == 2 and e_arr.shape[1] == 2 and e_arr.shape[0] > 0:
                                    valid_e = (e_arr[:, 0] >= 0) & (e_arr[:, 0] < len(v_xyz)) & (e_arr[:, 1] >= 0) & (e_arr[:, 1] < len(v_xyz))
                                    e_arr = e_arr[valid_e]
                                    if len(e_arr) > 0:
                                        cyl_s_parts.append(v_xyz[e_arr[:, 0]])
                                        cyl_e_parts.append(v_xyz[e_arr[:, 1]])
                                        cyl_r_parts.append(np.full(len(e_arr), edge_rad, dtype=np.float64))
                                        cyl_c_parts.append(np.broadcast_to(np.array([er, eg, eb], dtype=np.float32), (len(e_arr), 3)).copy())
                            if has_cb:
                                raw_cp = poly.get("center_pos")
                                if isinstance(raw_cp, (list, tuple, np.ndarray)) and len(raw_cp) == 3:
                                    c_pos = np.asarray([float(raw_cp[0]), float(raw_cp[1]), float(raw_cp[2])], dtype=np.float64)
                                elif isinstance(poly.get("center"), int) and 0 <= int(poly["center"]) < len(scene.positions):
                                    c_pos = np.asarray(scene.positions[int(poly["center"])], dtype=np.float64)
                                else:
                                    c_pos = np.mean(v_xyz, axis=0)
                                nv_p = len(v_xyz)
                                cyl_s_parts.append(np.broadcast_to(c_pos, (nv_p, 3)).copy())
                                cyl_e_parts.append(v_xyz)
                                cyl_r_parts.append(np.full(nv_p, cb_rad, dtype=np.float64))
                                cyl_c_parts.append(np.broadcast_to(np.array([er, eg, eb], dtype=np.float32), (nv_p, 3)).copy())

                if dirty_poly and tri_pts_list:
                    all_tris = np.concatenate(tri_pts_list, axis=0)
                    norms = np.cross(all_tris[:, 1] - all_tris[:, 0], all_tris[:, 2] - all_tris[:, 0])
                    n_len = np.maximum(1e-6, np.linalg.norm(norms, axis=1, keepdims=True))
                    norms = norms / n_len
                    block = np.empty((all_tris.shape[0], 3, 10), dtype=np.float32)
                    block[:, :, 0:3] = all_tris
                    block[:, :, 3:6] = norms[:, None, :]
                    if len(tri_rgba_list) == 1:
                        _, pr, pg, pb, pa = tri_rgba_list[0]
                        block[:, :, 6] = pr
                        block[:, :, 7] = pg
                        block[:, :, 8] = pb
                        block[:, :, 9] = pa
                    else:
                        rgba_arr = np.empty((all_tris.shape[0], 4), dtype=np.float32)
                        pos_t = 0
                        for cnt_t, pr, pg, pb, pa in tri_rgba_list:
                            rgba_arr[pos_t : pos_t + cnt_t] = (pr, pg, pb, pa)
                            pos_t += cnt_t
                        block[:, :, 6:10] = rgba_arr[:, None, :]
                    poly_chunks.append(block.reshape((-1, 10)))

                if need_poly_cyls:
                    if cyl_s_parts:
                        cs = np.vstack(cyl_s_parts)
                        ce = np.vstack(cyl_e_parts)
                        cr_arr = np.concatenate(cyl_r_parts)
                        cc_arr = np.vstack(cyl_c_parts)
                        lens_c = np.linalg.norm(ce - cs, axis=1)
                        keep_c = lens_c > 1e-4
                        if np.any(keep_c):
                            cs = cs[keep_c]
                            ce = ce[keep_c]
                            cr_arr = cr_arr[keep_c]
                            cc_arr = cc_arr[keep_c]
                            poly_org = np.mean(cs, axis=0, dtype=np.float64)
                            self._poly_cyl_origin_f64 = poly_org
                            pcyl_inst = np.empty((len(cs), 10), dtype=np.float32)
                            pcyl_inst[:, 0:3] = (cs - poly_org).astype(np.float32)
                            pcyl_inst[:, 3:6] = (ce - poly_org).astype(np.float32)
                            pcyl_inst[:, 6] = cr_arr.astype(np.float32)
                            pcyl_inst[:, 7:10] = cc_arr
                            self._n_poly_cyls = self._upload_vbo(
                                self._vbo_poly_cyl, "_vbo_poly_cyl_cap", pcyl_inst, gl.GL_DYNAMIC_DRAW
                            )
                        else:
                            self._n_poly_cyls = 0
                    else:
                        self._n_poly_cyls = 0
            elif dirty_poly or dirty_lines:
                self._n_poly_cyls = 0

            # (hkl) lattice planes: fan-triangulated translucent faces share the depth-sorted
            # polyhedra face pass (two-sided shading, depth write off); crisp border as GL lines.
            for plane in getattr(scene, "lattice_planes", None) or ():
                if not plane.get("visible", True):
                    continue
                pl_v = np.asarray(plane.get("vertices", []), dtype=np.float64).reshape(-1, 3)
                n_pv = len(pl_v)
                if n_pv < 3:
                    continue
                lr, lg, lb = _hex_to_rgb01(str(plane.get("color", "#2B8C9E")))
                la = max(0.0, min(1.0, float(plane.get("alpha", 0.45))))
                if la < 0.005:
                    continue
                if dirty_poly:
                    nxt = np.roll(pl_v, -1, axis=0)
                    pl_n = np.sum(np.cross(pl_v, nxt), axis=0)  # Newell normal of the ordered polygon
                    pl_n_len = float(np.linalg.norm(pl_n))
                    if pl_n_len > 1e-9:
                        pl_n = pl_n / pl_n_len
                        fan = np.arange(1, n_pv - 1)
                        tris = np.empty((len(fan), 3, 3), dtype=np.float64)
                        tris[:, 0, :] = pl_v[0]
                        tris[:, 1, :] = pl_v[fan]
                        tris[:, 2, :] = pl_v[fan + 1]
                        pl_block = np.empty((len(fan), 3, 10), dtype=np.float32)
                        pl_block[:, :, 0:3] = tris
                        pl_block[:, :, 3:6] = pl_n
                        pl_block[:, :, 6:10] = (lr, lg, lb, la)
                        poly_chunks.append(pl_block.reshape((-1, 10)))
                if dirty_lines:
                    er, eg, eb = lr * 0.62, lg * 0.62, lb * 0.62
                    e_alpha = 0.55 + 0.4 * la
                    for i in range(n_pv):
                        p0 = pl_v[i]
                        p1 = pl_v[(i + 1) % n_pv]
                        line_verts.append([float(p0[0]), float(p0[1]), float(p0[2]), er, eg, eb, e_alpha])
                        line_verts.append([float(p1[0]), float(p1[1]), float(p1[2]), er, eg, eb, e_alpha])

            if dirty_lines:
                if line_verts:
                    line_chunks.append(np.asarray(line_verts, dtype=np.float32))
                if line_chunks:
                    larr = np.vstack(line_chunks) if len(line_chunks) > 1 else line_chunks[0]
                    self._n_line_verts = self._upload_vbo(self._vbo_lines, "_vbo_lines_cap", larr, gl.GL_STATIC_DRAW)
                else:
                    self._n_line_verts = 0

            if dirty_poly:
                self._poly_tri_arr = None
                self._poly_tri_centroids = None
                if poly_verts:
                    poly_chunks.append(np.asarray(poly_verts, dtype=np.float32))
                if poly_chunks:
                    p_all = np.vstack(poly_chunks) if len(poly_chunks) > 1 else poly_chunks[0]
                    poly_tris = p_all.reshape((-1, 3, 10))
                    poly_centroids = np.mean(poly_tris[:, :, 0:3], axis=1)
                    self._poly_tri_arr = np.ascontiguousarray(poly_tris, dtype=np.float32)
                    self._poly_tri_centroids = np.ascontiguousarray(poly_centroids, dtype=np.float32)
                    if self._wboit_supported:
                        poly_upload = self._poly_tri_arr.reshape((-1, 10))
                    else:
                        poly_upload = sort_translucent_by_depth(
                            self._poly_tri_arr,
                            self._poly_tri_centroids,
                            scene.target,
                            back,
                        ).reshape((-1, 10))
                    self._n_poly_verts = self._upload_vbo(self._vbo_poly, "_vbo_poly_cap", poly_upload, gl.GL_DYNAMIC_DRAW)
                else:
                    self._n_poly_verts = 0

        # 4. Point lights & soft radial halo billboards for emitter atoms
        if dirty_glows:
            self._light_pos_int.fill(0.0)
            self._light_pos_int_f64.fill(0.0)
            self._light_col.fill(0.0)
            glow_rows: list[list[float]] = []
            n_lights = 0
            if scene.show_atoms and scene.light_sources and len(scene.positions) > 0:
                for lcfg in scene.light_sources:
                    li = int(lcfg.get("index", -1))
                    if not (0 <= li < len(scene.positions)):
                        continue
                    pos3 = scene.positions[li]
                    rad = float(scene.radii[li])
                    l_int = max(0.05, float(lcfg.get("intensity", 1.0)))
                    halo_mult = max(0.0, float(lcfg.get("halo", 1.0)))
                    rc, gc, bc = _hex_to_rgb01(str(lcfg.get("color", "#38BDF8")))
                    if n_lights < 16:
                        self._light_pos_int[n_lights] = (float(pos3[0]), float(pos3[1]), float(pos3[2]), float(l_int))
                        self._light_pos_int_f64[n_lights] = (float(pos3[0]), float(pos3[1]), float(pos3[2]), float(l_int))
                        self._light_col[n_lights] = (rc, gc, bc)
                        n_lights += 1
                    if halo_mult > 0.01:
                        r_halo = max(rad + 0.15, rad * (1.0 + 2.6 * halo_mult))
                        peak_a = min(0.78, 0.44 * l_int * min(1.4, halo_mult))
                        glow_rows.append([float(pos3[0]), float(pos3[1]), float(pos3[2]), rad, r_halo, rc, gc, bc, peak_a])
            self._n_lights = n_lights
            if glow_rows:
                garr = np.asarray(glow_rows, dtype=np.float32)
                self._n_glows = self._upload_vbo(self._vbo_glow, "_vbo_glow_cap", garr, gl.GL_STATIC_DRAW)
            else:
                self._n_glows = 0

        # 4b. Volumetric isosurface indexed VBO + depth-sorted uint32 EBO
        if dirty_isos:
            self._iso_faces_u32 = None
            self._iso_centroids_f32 = None
            self._iso_last_sort_back = None
            self._iso_needs_resort = False
            self._iso_all_opaque = False
            raw_isos = getattr(scene, "isosurfaces", None) or []
            iso_v_blocks: list[np.ndarray] = []
            iso_f_blocks: list[np.ndarray] = []
            iso_cent_blocks: list[np.ndarray] = []
            vert_offset = 0
            all_verts_f64: list[np.ndarray] = []
            min_layer_a = 1.0
            for iso_m in raw_isos:
                if not isinstance(iso_m, dict):
                    continue
                v_raw = np.asarray(iso_m.get("vertices", []), dtype=np.float64)
                n_raw = np.asarray(iso_m.get("normals", []), dtype=np.float32)
                f_raw = np.asarray(iso_m.get("faces", []), dtype=np.uint32)
                if v_raw.ndim != 2 or v_raw.shape[0] < 3 or f_raw.ndim != 2 or f_raw.shape[0] == 0:
                    continue
                if n_raw.shape != v_raw.shape:
                    continue
                all_verts_f64.append(v_raw)

            if all_verts_f64:
                merged_v64 = np.vstack(all_verts_f64) if len(all_verts_f64) > 1 else all_verts_f64[0]
                iso_org = np.mean(merged_v64, axis=0, dtype=np.float64)
                self._iso_origin_f64 = iso_org
                style_spec_map = {
                    "translucent": (0.35, 32.0, 0.25, 0.0),
                    "glass": (0.60, 96.0, 0.60, 0.0),
                    "matte": (0.10, 8.0, 0.04, 0.0),
                    "glossy": (0.25, 64.0, 0.45, 0.0),
                    "flat": (0.20, 8.0, 0.0, 1.0),
                    "studio": (0.30, 32.0, 0.30, 0.0),
                }
                for iso_m in raw_isos:
                    if not isinstance(iso_m, dict):
                        continue
                    v_raw = np.asarray(iso_m.get("vertices", []), dtype=np.float64)
                    n_raw = np.asarray(iso_m.get("normals", []), dtype=np.float32)
                    f_raw = np.asarray(iso_m.get("faces", []), dtype=np.uint32)
                    if v_raw.ndim != 2 or v_raw.shape[0] < 3 or f_raw.ndim != 2 or f_raw.shape[0] == 0:
                        continue
                    if n_raw.shape != v_raw.shape:
                        continue
                    nv_m = int(v_raw.shape[0])
                    iso_sign = int(iso_m.get("sign", 1))
                    def_hex = DEFAULT_ISO_POS_COLOR if iso_sign >= 0 else DEFAULT_ISO_NEG_COLOR
                    ir, ig, ib = _hex_to_rgb01(str(iso_m.get("color", def_hex)))
                    vis_a = max(0.0, min(1.0, float(iso_m.get("alpha", DEFAULT_ISO_ALPHA))))
                    if vis_a < 0.005:
                        continue
                    two_sided = bool(iso_m.get("two_sided", True))
                    a_scale = float(iso_m.get("alpha_scale", 1.0))
                    a_layer = compute_two_sided_layer_alpha(vis_a * a_scale, two_sided=two_sided)
                    min_layer_a = min(min_layer_a, a_layer)
                    st_name = str(iso_m.get("style", "translucent")).strip().lower()
                    rim_def, spow_def, sstr_def, flat_def = style_spec_map.get(st_name, style_spec_map["translucent"])
                    rim_k = float(iso_m.get("rim_strength", rim_def))
                    rough_v = float(iso_m.get("roughness", 0.35))
                    spec_v = float(iso_m.get("specular", 0.40))
                    if st_name == "flat":
                        spec_pow, spec_str, is_flat = spow_def, sstr_def, 1.0
                    else:
                        spec_pow = max(4.0, min(128.0, 4.0 + (1.0 - max(0.0, min(1.0, rough_v))) * 96.0))
                        spec_str = max(0.0, min(1.0, spec_v * 1.1)) if "specular" in iso_m else sstr_def
                        is_flat = flat_def

                    v_rel = (v_raw - iso_org).astype(np.float32)
                    v_blk = np.empty((nv_m, 15), dtype=np.float32)
                    v_blk[:, 0:3] = v_rel
                    v_blk[:, 3:6] = n_raw
                    v_blk[:, 6] = ir
                    v_blk[:, 7] = ig
                    v_blk[:, 8] = ib
                    v_blk[:, 9] = a_layer
                    v_blk[:, 10] = rim_k
                    v_blk[:, 11] = spec_pow
                    v_blk[:, 12] = spec_str
                    v_blk[:, 13] = is_flat
                    v_blk[:, 14] = 1.0 if two_sided else 0.0
                    iso_v_blocks.append(v_blk)

                    f_shifted = f_raw + np.uint32(vert_offset)
                    iso_f_blocks.append(f_shifted)
                    iso_cent_blocks.append(np.mean(v_rel[f_raw], axis=1, dtype=np.float32))
                    vert_offset += nv_m

            if iso_v_blocks and iso_f_blocks:
                all_iso_v = np.vstack(iso_v_blocks) if len(iso_v_blocks) > 1 else iso_v_blocks[0]
                all_iso_f = np.vstack(iso_f_blocks) if len(iso_f_blocks) > 1 else iso_f_blocks[0]
                all_iso_c = np.vstack(iso_cent_blocks) if len(iso_cent_blocks) > 1 else iso_cent_blocks[0]
                self._upload_vbo(self._vbo_iso, "_vbo_iso_cap", all_iso_v, gl.GL_STATIC_DRAW)
                self._iso_faces_u32 = np.ascontiguousarray(all_iso_f, dtype=np.uint32)
                self._iso_centroids_f32 = np.ascontiguousarray(all_iso_c, dtype=np.float32)
                self._iso_all_opaque = bool(min_layer_a >= 0.995)
                rel_tgt_iso = np.asarray(scene.target, dtype=np.float64) - self._iso_origin_f64
                if self._iso_all_opaque or self._wboit_supported:
                    sorted_f = self._iso_faces_u32
                else:
                    sorted_f = sort_translucent_by_depth(
                        self._iso_faces_u32,
                        self._iso_centroids_f32,
                        rel_tgt_iso,
                        back,
                    )
                self._n_iso_indices = self._upload_ebo(self._ebo_iso, "_ebo_iso_cap", sorted_f, gl.GL_DYNAMIC_DRAW)
                self._iso_last_sort_back = back.copy()
                gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, 0)
            else:
                self._iso_origin_f64 = np.zeros(3, dtype=np.float64)
                self._n_iso_indices = 0

        has_trans_atoms = self._n_atoms_trans > 1
        has_trans_bonds = self._n_bonds_trans > 1
        has_trans_poly = (self._n_poly_verts // 3) > 1
        all_trans_current = (
            (dirty_atoms or not has_trans_atoms)
            and (dirty_bonds or not has_trans_bonds)
            and (dirty_poly or not has_trans_poly)
        )
        if self._last_sort_back is None or all_trans_current:
            self._last_sort_back = back.copy()

        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def _resort_translucent_if_needed(self, back: np.ndarray) -> None:
        if self.scene is None or self._wboit_supported:
            self._trans_bonds_need_resort = False
            self._iso_needs_resort = False
            return
        drag_lod = self._is_drag_lod_active()
        has_atoms_t = self._n_atoms_trans > 1 and self._trans_sphere_arr is not None
        has_bonds_t = self._n_bonds_trans > 1 and self._trans_bond_arr is not None and self._trans_bond_mids is not None
        has_poly_t = (self._n_poly_verts // 3) > 1 and self._poly_tri_arr is not None and self._poly_tri_centroids is not None
        has_iso_t = (
            not self._iso_all_opaque
            and (self._n_iso_indices // 3) > 1
            and self._iso_faces_u32 is not None
            and self._iso_centroids_f32 is not None
        )
        if not (has_atoms_t or has_bonds_t or has_poly_t):
            self._trans_bonds_need_resort = False
        if not has_iso_t:
            self._iso_needs_resort = False
        if not (has_atoms_t or has_bonds_t or has_poly_t or has_iso_t):
            return
        target = self.scene.target
        bound_vbo = False
        qp = self._quality_preset()
        if has_atoms_t or has_bonds_t or has_poly_t:
            dot_thresh = float(qp["sort_dot_drag"]) if self._interacting else float(qp["sort_dot_idle"])
            cam_unchanged = (
                self._last_sort_back is not None
                and float(np.dot(back, self._last_sort_back)) >= dot_thresh
            )
            if not cam_unchanged:
                if has_atoms_t:
                    z_ord = _depth_sort_indices(self._trans_sphere_arr[:, 0:3], target, back)
                    s_sorted = np.ascontiguousarray(self._trans_sphere_arr[z_ord], dtype=np.float32)
                    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_sphere_trans)
                    gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, s_sorted.nbytes, s_sorted)
                    if self._trans_sphere_ao_arr is not None and len(self._trans_sphere_ao_arr) == len(self._trans_sphere_arr):
                        ao_sorted = np.ascontiguousarray(self._trans_sphere_ao_arr[z_ord], dtype=np.float32)
                        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_sphere_trans_ao)
                        gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, ao_sorted.nbytes, ao_sorted)
                    bound_vbo = True
                if has_poly_t:
                    p_sorted = np.ascontiguousarray(
                        sort_translucent_by_depth(self._poly_tri_arr, self._poly_tri_centroids, target, back).reshape((-1, 10)),
                        dtype=np.float32,
                    )
                    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_poly)
                    gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, p_sorted.nbytes, p_sorted)
                    bound_vbo = True
                if has_bonds_t:
                    if drag_lod:
                        self._trans_bonds_need_resort = True
                    else:
                        b_sorted = sort_translucent_by_depth(self._trans_bond_arr, self._trans_bond_mids, target, back)
                        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_bond_trans)
                        gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, b_sorted.nbytes, b_sorted)
                        bound_vbo = True
                        self._trans_bonds_need_resort = False
                self._last_sort_back = back.copy()
            elif not drag_lod and self._trans_bonds_need_resort:
                if has_bonds_t:
                    b_sorted = sort_translucent_by_depth(self._trans_bond_arr, self._trans_bond_mids, target, back)
                    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_bond_trans)
                    gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, b_sorted.nbytes, b_sorted)
                    bound_vbo = True
                self._trans_bonds_need_resort = False
        if bound_vbo:
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

        # Independent depth-sort pass for volumetric isosurface triangles (uint32 EBO)
        if has_iso_t:
            n_iso_tri = int(self._iso_faces_u32.shape[0])
            defer_huge = bool(self._interacting and n_iso_tri > int(qp["iso_defer_tri_threshold"]))
            iso_thresh = float(qp["sort_dot_drag"]) if self._interacting else float(qp["sort_dot_idle"])
            iso_cam_unchanged = (
                self._iso_last_sort_back is not None
                and float(np.dot(back, self._iso_last_sort_back)) >= iso_thresh
            )
            if (not iso_cam_unchanged and not defer_huge) or (not self._interacting and self._iso_needs_resort):
                rel_tgt_iso = np.asarray(target, dtype=np.float64) - self._iso_origin_f64
                f_sorted = np.ascontiguousarray(
                    sort_translucent_by_depth(
                        self._iso_faces_u32,
                        self._iso_centroids_f32,
                        rel_tgt_iso,
                        back,
                    ),
                    dtype=np.uint32,
                )
                gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self._ebo_iso)
                gl.glBufferSubData(gl.GL_ELEMENT_ARRAY_BUFFER, 0, f_sorted.nbytes, f_sorted)
                gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, 0)
                self._iso_last_sort_back = back.copy()
                self._iso_needs_resort = False
            elif not iso_cam_unchanged and defer_huge:
                self._iso_needs_resort = True

    def _set_common_uniforms(self, prog: int, px_per_a: float) -> None:
        assert self.scene is not None
        right, up, back = quat_to_axes(self.scene.quat)
        tgt = self.scene.target
        cw = max(1.0, float(self.width()))
        ch = max(1.0, float(self.height()))
        gl.glUniform3f(self._uloc(prog, "uTarget"), float(tgt[0]), float(tgt[1]), float(tgt[2]))
        gl.glUniform3f(self._uloc(prog, "uCamRight"), float(right[0]), float(right[1]), float(right[2]))
        gl.glUniform3f(self._uloc(prog, "uCamUp"), float(up[0]), float(up[1]), float(up[2]))
        gl.glUniform3f(self._uloc(prog, "uCamBack"), float(back[0]), float(back[1]), float(back[2]))
        gl.glUniform1f(self._uloc(prog, "uPxPerA"), float(px_per_a))
        gl.glUniform2f(self._uloc(prog, "uHalfCanvasPx"), float(cw * 0.5), float(ch * 0.5))
        gl.glUniform1f(self._uloc(prog, "uZHalfRange"), float(self._z_half_range))
        loc_p = self._uloc(prog, "uIsPersp")
        if loc_p >= 0:
            if self.scene.camera_type == "PERSP":
                rect = self.frame_rect()
                fw = rect[2] if rect is not None else cw
                fh = rect[3] if rect is not None else ch
                cam_pos, focal_px = self.scene.get_persp_camera_params(fw, fh, self.res_w, self.res_h)
                gl.glUniform1f(loc_p, 1.0)
                gl.glUniform3f(self._uloc(prog, "uCamPos"), float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
                gl.glUniform1f(self._uloc(prog, "uPerspFocalPx"), float(focal_px))
            else:
                gl.glUniform1f(loc_p, 0.0)
                gl.glUniform3f(self._uloc(prog, "uCamPos"), 0.0, 0.0, 0.0)
                gl.glUniform1f(self._uloc(prog, "uPerspFocalPx"), 1.0)
        loc_near = self._uloc(prog, "uPerspNear")
        if loc_near >= 0:
            gl.glUniform1f(loc_near, max(0.05, float(getattr(self.scene, "camera_clip_start", 0.5))))
        loc_fog = self._uloc(prog, "uFogStrength")
        if loc_fog >= 0:
            fog_on = bool(getattr(self.scene, "depth_fog", False))
            gl.glUniform1f(loc_fog, 0.55 if fog_on else 0.0)
            gl.glUniform1f(self._uloc(prog, "uFogRadius"), max(1.0, float(self._scene_bound_r)))
            if self.backdrop_mode == "dark":
                fc = (0.055, 0.071, 0.086)
            elif self.backdrop_mode == "white":
                fc = (1.0, 1.0, 1.0)
            else:
                fc = (0.86, 0.88, 0.91)
            gl.glUniform3f(self._uloc(prog, "uFogColor"), fc[0], fc[1], fc[2])

    def _set_light_uniforms(self, prog: int) -> None:
        loc_key = self._uloc(prog, "uKeyLightDir")
        if loc_key >= 0:
            sc = self.scene
            az = getattr(sc, "key_light_azimuth", None) if sc is not None else None
            el = getattr(sc, "key_light_elevation", None) if sc is not None else None
            if az is not None and el is not None:
                from .widgets import key_light_direction_cam

                kx, ky, kz = key_light_direction_cam(float(az), float(el))
                gl.glUniform3f(loc_key, float(kx), float(ky), float(kz))
            else:
                gl.glUniform3f(loc_key, 0.0, 0.0, 0.0)
        loc_n = self._uloc(prog, "uNumLights")
        if loc_n >= 0:
            gl.glUniform1i(loc_n, int(self._n_lights))
        if self._n_lights > 0:
            loc_p = self._uloc(prog, "uLightPosInt")
            loc_c = self._uloc(prog, "uLightCol")
            if loc_p >= 0:
                gl.glUniform4fv(loc_p, self._n_lights, self._light_pos_int[: self._n_lights])
            if loc_c >= 0:
                gl.glUniform3fv(loc_c, self._n_lights, self._light_col[: self._n_lights])

    def _set_wboit_pass_uniform(self, prog: int, wboit_pass: int) -> None:
        loc = self._uloc(prog, "uWboitPass")
        if loc >= 0:
            gl.glUniform1i(loc, int(wboit_pass))

    def _probe_wboit_support(self) -> None:
        self._wboit_supported = False
        self._wboit_mrt = False
        if not self._prog_wboit_comp or is_headless_qpa():
            return
        try:
            major = int(gl.glGetIntegerv(gl.GL_MAJOR_VERSION))
            minor = int(gl.glGetIntegerv(gl.GL_MINOR_VERSION))
        except (*_GL_TEARDOWN_ERRORS, ValueError, TypeError):
            ver_s = str(gl.glGetString(gl.GL_VERSION) or b"").lstrip("b'\"")
            major, minor = 3, 3
            try:
                parts = ver_s.split()[0].split(".")
                major, minor = int(parts[0]), int(parts[1])
            except (ValueError, IndexError):
                pass
        if (major, minor) < (3, 3):
            return
        mrt_ok = bool(
            (major, minor) >= (4, 0)
            and hasattr(gl, "glBlendFunci")
            and hasattr(gl, "glDrawBuffers")
            and hasattr(gl, "glClearBufferfv")
        )
        default_fbo = int(self.defaultFramebufferObject())
        probe_fbo = 0
        probe_accum = 0
        probe_reveal = 0
        try:
            probe_fbo = int(gl.glGenFramebuffers(1))
            probe_accum = int(gl.glGenTextures(1))
            probe_reveal = int(gl.glGenTextures(1))
            gl.glBindTexture(gl.GL_TEXTURE_2D, probe_accum)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA16F, 16, 16, 0, gl.GL_RGBA, gl.GL_FLOAT, None)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
            gl.glBindTexture(gl.GL_TEXTURE_2D, probe_reveal)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, 16, 16, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, probe_fbo)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, probe_accum, 0)
            accum_ok = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) == gl.GL_FRAMEBUFFER_COMPLETE
            if accum_ok and mrt_ok:
                gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT1, gl.GL_TEXTURE_2D, probe_reveal, 0)
                gl.glDrawBuffers(2, [gl.GL_COLOR_ATTACHMENT0, gl.GL_COLOR_ATTACHMENT1])
                mrt_ok = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) == gl.GL_FRAMEBUFFER_COMPLETE
            self._wboit_supported = bool(accum_ok)
            self._wboit_mrt = bool(accum_ok and mrt_ok)
        except (*_GL_TEARDOWN_ERRORS, ValueError, TypeError, AttributeError):
            self._wboit_supported = False
            self._wboit_mrt = False
        finally:
            try:
                gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, default_fbo)
                if probe_fbo:
                    gl.glDeleteFramebuffers(1, [probe_fbo])
                texs = [t for t in (probe_accum, probe_reveal) if t]
                if texs:
                    gl.glDeleteTextures(len(texs), texs)
            except _GL_TEARDOWN_ERRORS:
                pass

    def _ensure_wboit_opaque_fbo(self, fb_w: int, fb_h: int, default_fbo: int) -> bool:
        if self._fbo_wboit_opaque and self._wboit_opaque_size == (fb_w, fb_h):
            return True
        try:
            if not self._fbo_wboit_opaque:
                self._fbo_wboit_opaque = int(gl.glGenFramebuffers(1))
            if not self._tex_wboit_opaque_color:
                self._tex_wboit_opaque_color = int(gl.glGenTextures(1))
            if not self._tex_wboit_depth:
                self._tex_wboit_depth = int(gl.glGenTextures(1))

            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_wboit_opaque_color)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, fb_w, fb_h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)

            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_wboit_depth)
            gl.glTexImage2D(
                gl.GL_TEXTURE_2D, 0, gl.GL_DEPTH_COMPONENT24, fb_w, fb_h, 0, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, None
            )
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)

            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_wboit_opaque)
            gl.glFramebufferTexture2D(
                gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self._tex_wboit_opaque_color, 0
            )
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, self._tex_wboit_depth, 0)
            ok = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) == gl.GL_FRAMEBUFFER_COMPLETE
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, default_fbo)
            if ok:
                self._wboit_opaque_size = (fb_w, fb_h)
            return bool(ok)
        except (*_GL_TEARDOWN_ERRORS, ValueError, TypeError):
            try:
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, default_fbo)
            except _GL_TEARDOWN_ERRORS:
                pass
            return False

    def _ensure_wboit_fbos(self, fb_w: int, fb_h: int, depth_tex: int, default_fbo: int) -> bool:
        if not self._wboit_supported or not depth_tex:
            return False
        need_alloc = self._wboit_size != (fb_w, fb_h)
        need_depth = need_alloc or (self._wboit_attached_depth != int(depth_tex))
        if not need_alloc and not need_depth:
            return True
        try:
            if not self._tex_wboit_accum:
                self._tex_wboit_accum = int(gl.glGenTextures(1))
            if not self._tex_wboit_reveal:
                self._tex_wboit_reveal = int(gl.glGenTextures(1))
            if need_alloc:
                gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_wboit_accum)
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA16F, fb_w, fb_h, 0, gl.GL_RGBA, gl.GL_FLOAT, None)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)

                gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_wboit_reveal)
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, fb_w, fb_h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)

            ok = True
            if self._wboit_mrt:
                if not self._fbo_wboit_mrt:
                    self._fbo_wboit_mrt = int(gl.glGenFramebuffers(1))
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_wboit_mrt)
                gl.glFramebufferTexture2D(
                    gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self._tex_wboit_accum, 0
                )
                gl.glFramebufferTexture2D(
                    gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT1, gl.GL_TEXTURE_2D, self._tex_wboit_reveal, 0
                )
                gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, int(depth_tex), 0)
                gl.glDrawBuffers(2, [gl.GL_COLOR_ATTACHMENT0, gl.GL_COLOR_ATTACHMENT1])
                ok = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) == gl.GL_FRAMEBUFFER_COMPLETE
            else:
                if not self._fbo_wboit_accum:
                    self._fbo_wboit_accum = int(gl.glGenFramebuffers(1))
                if not self._fbo_wboit_reveal:
                    self._fbo_wboit_reveal = int(gl.glGenFramebuffers(1))
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_wboit_accum)
                gl.glFramebufferTexture2D(
                    gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self._tex_wboit_accum, 0
                )
                gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, int(depth_tex), 0)
                ok = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) == gl.GL_FRAMEBUFFER_COMPLETE
                if ok:
                    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_wboit_reveal)
                    gl.glFramebufferTexture2D(
                        gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self._tex_wboit_reveal, 0
                    )
                    gl.glFramebufferTexture2D(
                        gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, int(depth_tex), 0
                    )
                    ok = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) == gl.GL_FRAMEBUFFER_COMPLETE

            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, default_fbo)
            if ok:
                self._wboit_size = (fb_w, fb_h)
                self._wboit_attached_depth = int(depth_tex)
            return bool(ok)
        except (*_GL_TEARDOWN_ERRORS, ValueError, TypeError):
            try:
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, default_fbo)
            except _GL_TEARDOWN_ERRORS:
                pass
            return False

    def _sort_all_translucent_fallback(self, back: np.ndarray) -> None:
        if self.scene is None:
            return
        target = self.scene.target
        if self._n_atoms_trans > 1 and self._trans_sphere_arr is not None:
            z_ord = _depth_sort_indices(self._trans_sphere_arr[:, 0:3], target, back)
            s_sorted = np.ascontiguousarray(self._trans_sphere_arr[z_ord], dtype=np.float32)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_sphere_trans)
            gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, s_sorted.nbytes, s_sorted)
            if self._trans_sphere_ao_arr is not None and len(self._trans_sphere_ao_arr) == len(self._trans_sphere_arr):
                ao_sorted = np.ascontiguousarray(self._trans_sphere_ao_arr[z_ord], dtype=np.float32)
                gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_sphere_trans_ao)
                gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, ao_sorted.nbytes, ao_sorted)
        if self._n_bonds_trans > 1 and self._trans_bond_arr is not None and self._trans_bond_mids is not None:
            b_sorted = sort_translucent_by_depth(self._trans_bond_arr, self._trans_bond_mids, target, back)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_bond_trans)
            gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, b_sorted.nbytes, b_sorted)
        if (self._n_poly_verts // 3) > 1 and self._poly_tri_arr is not None and self._poly_tri_centroids is not None:
            p_sorted = np.ascontiguousarray(
                sort_translucent_by_depth(self._poly_tri_arr, self._poly_tri_centroids, target, back).reshape((-1, 10)),
                dtype=np.float32,
            )
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo_poly)
            gl.glBufferSubData(gl.GL_ARRAY_BUFFER, 0, p_sorted.nbytes, p_sorted)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        if (
            not self._iso_all_opaque
            and (self._n_iso_indices // 3) > 1
            and self._iso_faces_u32 is not None
            and self._iso_centroids_f32 is not None
        ):
            rel_tgt_iso = np.asarray(target, dtype=np.float64) - self._iso_origin_f64
            f_sorted = np.ascontiguousarray(
                sort_translucent_by_depth(self._iso_faces_u32, self._iso_centroids_f32, rel_tgt_iso, back),
                dtype=np.uint32,
            )
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self._ebo_iso)
            gl.glBufferSubData(gl.GL_ELEMENT_ARRAY_BUFFER, 0, f_sorted.nbytes, f_sorted)
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, 0)
        self._last_sort_back = back.copy()
        self._iso_last_sort_back = back.copy()

    def _draw_translucent_passes(self, px_per_a: float, dark_bg: bool, drag_lod: bool, wboit_pass: int = 0) -> None:
        gl.glDepthMask(gl.GL_FALSE)
        if self._n_bonds_trans > 0 and not drag_lod:
            gl.glUseProgram(self._prog_bond)
            self._set_common_uniforms(self._prog_bond, px_per_a)
            self._set_light_uniforms(self._prog_bond)
            self._set_wboit_pass_uniform(self._prog_bond, wboit_pass)
            gl.glBindVertexArray(self._vao_bond_trans)
            gl.glDrawArraysInstanced(gl.GL_TRIANGLE_STRIP, 0, 4, self._n_bonds_trans)

        if self._n_atoms_trans > 0:
            gl.glUseProgram(self._prog_sphere)
            self._set_common_uniforms(self._prog_sphere, px_per_a)
            self._set_light_uniforms(self._prog_sphere)
            self._set_wboit_pass_uniform(self._prog_sphere, wboit_pass)
            gl.glUniform1f(self._uloc(self._prog_sphere, "uDarkBackdrop"), 1.0 if dark_bg else 0.0)
            gl.glBindVertexArray(self._vao_sphere_trans)
            gl.glDrawArraysInstanced(gl.GL_TRIANGLE_STRIP, 0, 4, self._n_atoms_trans)

        if self._n_poly_verts > 0:
            poly_prog = self._prog_poly or self._prog_flat
            gl.glUseProgram(poly_prog)
            self._set_common_uniforms(poly_prog, px_per_a)
            self._set_light_uniforms(poly_prog)
            self._set_wboit_pass_uniform(poly_prog, wboit_pass)
            gl.glBindVertexArray(self._vao_poly)
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, self._n_poly_verts)

        if self._n_iso_indices > 0 and self._prog_iso and not self._iso_all_opaque:
            self._draw_iso_pass(px_per_a, wboit_pass=wboit_pass)
        gl.glDepthMask(gl.GL_TRUE)

    def _ensure_dof_fbo(self, fb_w: int, fb_h: int, default_fbo: int) -> bool:
        if self._fbo_dof and self._dof_fbo_size == (fb_w, fb_h):
            return True
        try:
            if not self._fbo_dof:
                self._fbo_dof = int(gl.glGenFramebuffers(1))
            if not self._tex_dof_color:
                self._tex_dof_color = int(gl.glGenTextures(1))
            if not self._tex_dof_depth:
                self._tex_dof_depth = int(gl.glGenTextures(1))

            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_dof_color)
            gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, fb_w, fb_h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)

            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_dof_depth)
            gl.glTexImage2D(
                gl.GL_TEXTURE_2D, 0, gl.GL_DEPTH_COMPONENT24, fb_w, fb_h, 0, gl.GL_DEPTH_COMPONENT, gl.GL_FLOAT, None
            )
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_NEAREST)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)

            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_dof)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self._tex_dof_color, 0)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_DEPTH_ATTACHMENT, gl.GL_TEXTURE_2D, self._tex_dof_depth, 0)
            ok = gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) == gl.GL_FRAMEBUFFER_COMPLETE
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, default_fbo)
            if ok:
                self._dof_fbo_size = (fb_w, fb_h)
            coc_w = max(16, fb_w // 4)
            coc_h = max(16, fb_h // 4)
            if ok and self._prog_coc and self._coc_fbo_size != (coc_w, coc_h):
                if not self._fbo_coc:
                    self._fbo_coc = int(gl.glGenFramebuffers(1))
                if not self._tex_coc_tile:
                    self._tex_coc_tile = int(gl.glGenTextures(1))
                gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_coc_tile)
                gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGBA8, coc_w, coc_h, 0, gl.GL_RGBA, gl.GL_UNSIGNED_BYTE, None)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_coc)
                gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, self._tex_coc_tile, 0)
                if gl.glCheckFramebufferStatus(gl.GL_FRAMEBUFFER) == gl.GL_FRAMEBUFFER_COMPLETE:
                    self._coc_fbo_size = (coc_w, coc_h)
                else:
                    self._coc_fbo_size = (0, 0)
                gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, default_fbo)
            return bool(ok)
        except (*_GL_TEARDOWN_ERRORS, ValueError, TypeError):
            try:
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, default_fbo)
            except _GL_TEARDOWN_ERRORS:
                pass
            return False

    def _draw_iso_pass(self, px_per_a: float, wboit_pass: int = 0) -> None:
        assert self.scene is not None
        gl.glDepthMask(gl.GL_TRUE if self._iso_all_opaque else gl.GL_FALSE)
        gl.glUseProgram(self._prog_iso)
        self._set_common_uniforms(self._prog_iso, px_per_a)
        self._set_light_uniforms(self._prog_iso)
        self._set_wboit_pass_uniform(self._prog_iso, wboit_pass)
        iso_org = self._iso_origin_f64
        rel_tgt_i = np.asarray(self.scene.target, dtype=np.float64) - iso_org
        gl.glUniform3f(
            self._uloc(self._prog_iso, "uTarget"),
            float(rel_tgt_i[0]),
            float(rel_tgt_i[1]),
            float(rel_tgt_i[2]),
        )
        if self.scene.camera_type == "PERSP":
            rect = self.frame_rect()
            cw_i = max(1.0, float(self.width()))
            ch_i = max(1.0, float(self.height()))
            fw_i = rect[2] if rect is not None else cw_i
            fh_i = rect[3] if rect is not None else ch_i
            cam_pos_i, _ = self.scene.get_persp_camera_params(fw_i, fh_i, self.res_w, self.res_h)
            rel_cam_i = np.asarray(cam_pos_i, dtype=np.float64) - iso_org
            gl.glUniform3f(
                self._uloc(self._prog_iso, "uCamPos"),
                float(rel_cam_i[0]),
                float(rel_cam_i[1]),
                float(rel_cam_i[2]),
            )
        if self._n_lights > 0:
            loc_pi = self._uloc(self._prog_iso, "uLightPosInt")
            if loc_pi >= 0:
                rel_lights_i = self._light_pos_int_f64[: self._n_lights].copy()
                rel_lights_i[:, 0:3] -= iso_org
                gl.glUniform4fv(loc_pi, self._n_lights, rel_lights_i.astype(np.float32))
        gl.glBindVertexArray(self._vao_iso)
        if wboit_pass == 0 and self._iso_needs_resort and self._interacting and not self._iso_all_opaque:
            gl.glEnable(gl.GL_CULL_FACE)
            gl.glCullFace(gl.GL_FRONT)
            gl.glDrawElements(gl.GL_TRIANGLES, self._n_iso_indices, gl.GL_UNSIGNED_INT, None)
            gl.glCullFace(gl.GL_BACK)
            gl.glDrawElements(gl.GL_TRIANGLES, self._n_iso_indices, gl.GL_UNSIGNED_INT, None)
            gl.glDisable(gl.GL_CULL_FACE)
        else:
            gl.glDisable(gl.GL_CULL_FACE)
            gl.glDrawElements(gl.GL_TRIANGLES, self._n_iso_indices, gl.GL_UNSIGNED_INT, None)
        gl.glBindVertexArray(0)
        gl.glDepthMask(gl.GL_TRUE)

    def _effective_dof_aperture(self) -> float:
        if self.scene is None:
            return 0.0
        fstop = getattr(self.scene, "dof_fstop", None)
        if fstop is not None and float(fstop) > 0.0:
            if self.scene.camera_type == "PERSP":
                rect = self.frame_rect()
                cw = max(1.0, float(self.width()))
                ch = max(1.0, float(self.height()))
                fw = rect[2] if rect is not None else cw
                fh = rect[3] if rect is not None else ch
                cam_pos, _ = self.scene.get_persp_camera_params(fw, fh, self.res_w, self.res_h)
                _, _, back = quat_to_axes(self.scene.quat)
                cam_dist = max(0.5, float(np.dot(cam_pos - self.scene.target, back)))
            else:
                sw = max(1e-3, float(getattr(self.scene, "camera_sensor_width", 36.0)))
                sh = max(1e-3, float(getattr(self.scene, "camera_sensor_height", 24.0)))
                sfit = str(getattr(self.scene, "camera_sensor_fit", "AUTO") or "AUTO").upper()
                sensor = sh if sfit == "VERTICAL" else sw
                cam_dist = max(0.5, float(self.scene.ortho_scale) * max(1.0, float(self.scene.camera_lens)) / sensor)
            d_focus = max(0.5, cam_dist - float(self.scene.dof_focus_offset))
            lens_bu = max(1.0, float(getattr(self.scene, "camera_lens", 50.0))) * 1e-3
            return 0.5 * lens_bu / (float(fstop) * d_focus)
        return max(0.0, float(self.scene.dof_aperture))

    def paintGL(self) -> None:
        if not self._gl_ready or self._gl_failed:
            return
        t_gl_start = time.perf_counter() if self.show_fps_overlay else 0.0
        dpr_vp = max(1.0, float(self.devicePixelRatioF()))
        full_fb_w = max(1, int(self.width() * dpr_vp + 0.5))
        full_fb_h = max(1, int(self.height() * dpr_vp + 0.5))
        if callable(getattr(gl, "glViewport", None)):
            gl.glViewport(0, 0, full_fb_w, full_fb_h)
        mode = self.backdrop_mode
        dark_bg = (mode != "white") and (self.scene.dark_backdrop if self.scene is not None else self.dark_backdrop)
        if mode == "white":
            gl.glClearColor(1.0, 1.0, 1.0, 1.0)
        elif mode == "transparent":
            gl.glClearColor(0.86, 0.88, 0.91, 1.0)
        else:
            gl.glClearColor(0.055, 0.071, 0.086, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)

        if self.has_blender_preview():
            return
        if self.scene is None:
            return

        if self._unit_meshes_dirty:
            self._upload_unit_meshes()
        if self._geom_dirty:
            self._upload_scene_buffers()
        _, _, back_cam = quat_to_axes(self.scene.quat)
        self._resort_translucent_if_needed(back_cam)

        qp = self._quality_preset()
        ms_flag = getattr(gl, "GL_MULTISAMPLE", None)
        if ms_flag is not None:
            try:
                if bool(qp["enable_multisample"]):
                    gl.glEnable(ms_flag)
                else:
                    gl.glDisable(ms_flag)
            except _GL_TEARDOWN_ERRORS:
                pass

        px_per_a = self._px_per_angstrom()
        if self.scene.camera_type == "PERSP":
            rect_d = self.frame_rect()
            cw_d = max(1.0, float(self.width()))
            ch_d = max(1.0, float(self.height()))
            fw_d = rect_d[2] if rect_d is not None else cw_d
            fh_d = rect_d[3] if rect_d is not None else ch_d
            cam_pos_d, focal_px_d = self.scene.get_persp_camera_params(fw_d, fh_d, self.res_w, self.res_h)
            cam_dist_d = max(0.5, float(np.dot(cam_pos_d - self.scene.target, back_cam)))
            dof_px_per_a = focal_px_d / cam_dist_d
        else:
            dof_px_per_a = px_per_a
        eff_dof_aperture = self._effective_dof_aperture()
        dof_candidate = bool(
            qp["enable_dof"]
            and self.scene.dof_enabled
            and eff_dof_aperture > 1e-5
            and self._prog_dof
            and not self._interacting
        )
        vp_rect = gl.glGetIntegerv(gl.GL_VIEWPORT) if dof_candidate else None
        dof_scale = float(qp["dof_scale"])
        orig_fb_w = max(16, int(vp_rect[2])) if vp_rect is not None else max(16, int(self.width()))
        orig_fb_h = max(16, int(vp_rect[3])) if vp_rect is not None else max(16, int(self.height()))
        fb_w = max(16, int(round(orig_fb_w * dof_scale))) if dof_candidate else orig_fb_w
        fb_h = max(16, int(round(orig_fb_h * dof_scale))) if dof_candidate else orig_fb_h
        dpr_eff = fb_w / max(1.0, float(self.width()))
        dof_px_per_a_dpr = dof_px_per_a * dpr_eff
        max_coc_px = 28.0 * dpr_eff
        max_dz = float(self._scene_bound_r) + abs(float(self.scene.dof_focus_offset))
        scene_max_coc_px = min(max_coc_px, max_dz * eff_dof_aperture * dof_px_per_a_dpr)
        use_dof = bool(dof_candidate and scene_max_coc_px >= 0.55)
        real_default_fbo = int(self.defaultFramebufferObject())
        default_fbo = real_default_fbo if use_dof else 0
        fbo_bound = False
        if use_dof and self._ensure_dof_fbo(fb_w, fb_h, real_default_fbo):
            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_dof)
            gl.glViewport(0, 0, fb_w, fb_h)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            fbo_bound = True

        px_per_a = self._px_per_angstrom()
        drag_lod = self._is_drag_lod_active()
        has_translucent = bool(
            (self._n_bonds_trans > 0 and not drag_lod)
            or self._n_atoms_trans > 0
            or self._n_poly_verts > 0
            or (self._n_iso_indices > 0 and self._prog_iso and not self._iso_all_opaque)
        )
        use_wboit = bool(has_translucent and self._wboit_supported and self._prog_wboit_comp)
        wboit_opaque_bound = False
        wboit_w = fb_w if fbo_bound else full_fb_w
        wboit_h = fb_h if fbo_bound else full_fb_h
        if use_wboit:
            if fbo_bound:
                depth_tex = self._tex_dof_depth
                opaque_target_fbo = self._fbo_dof
            else:
                if self._ensure_wboit_opaque_fbo(full_fb_w, full_fb_h, real_default_fbo):
                    depth_tex = self._tex_wboit_depth
                    opaque_target_fbo = self._fbo_wboit_opaque
                    wboit_opaque_bound = True
                    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_wboit_opaque)
                    gl.glViewport(0, 0, full_fb_w, full_fb_h)
                    gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
                else:
                    use_wboit = False
                    self._wboit_supported = False
                    self._sort_all_translucent_fallback(back_cam)
            if use_wboit and not self._ensure_wboit_fbos(wboit_w, wboit_h, depth_tex, opaque_target_fbo):
                use_wboit = False
                self._wboit_supported = False
                if wboit_opaque_bound:
                    wboit_opaque_bound = False
                    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, real_default_fbo)
                    gl.glViewport(0, 0, full_fb_w, full_fb_h)
                    gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
                self._sort_all_translucent_fallback(back_cam)

        if mode == "transparent" and self._prog_bg:
            gl.glDisable(gl.GL_DEPTH_TEST)
            gl.glDepthMask(gl.GL_FALSE)
            gl.glUseProgram(self._prog_bg)
            dpr = max(1.0, float(self.devicePixelRatioF()))
            gl.glUniform1f(self._uloc(self._prog_bg, "uTilePx"), float(12.0 * (dpr_eff if fbo_bound else dpr)))
            gl.glBindVertexArray(self._vao_bg)
            gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
            gl.glBindVertexArray(0)
            gl.glUseProgram(0)
            gl.glDepthMask(gl.GL_TRUE)
        elif mode == "image" and self._prog_bg_img and self._custom_bg_pil is not None:
            if self._custom_bg_dirty or not self._tex_custom_bg:
                if not self._tex_custom_bg:
                    self._tex_custom_bg = int(gl.glGenTextures(1))
                gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_custom_bg)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
                gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
                gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
                raw_bg = self._custom_bg_pil.tobytes("raw", "RGBA")
                gl.glTexImage2D(
                    gl.GL_TEXTURE_2D,
                    0,
                    gl.GL_RGBA8,
                    int(self._custom_bg_pil.width),
                    int(self._custom_bg_pil.height),
                    0,
                    gl.GL_RGBA,
                    gl.GL_UNSIGNED_BYTE,
                    raw_bg,
                )
                gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
                self._custom_bg_dirty = False
            if self._tex_custom_bg:
                gl.glDisable(gl.GL_DEPTH_TEST)
                gl.glDepthMask(gl.GL_FALSE)
                gl.glUseProgram(self._prog_bg_img)
                gl.glActiveTexture(gl.GL_TEXTURE0)
                gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_custom_bg)
                gl.glUniform1i(self._uloc(self._prog_bg_img, "uBgTex"), 0)
                gl.glUniform1f(self._uloc(self._prog_bg_img, "uViewAspect"), float(max(1, self.width())) / float(max(1, self.height())))
                gl.glUniform1f(
                    self._uloc(self._prog_bg_img, "uImgAspect"),
                    float(max(1, self._custom_bg_pil.width)) / float(max(1, self._custom_bg_pil.height)),
                )
                gl.glBindVertexArray(self._vao_bg)
                gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
                gl.glBindVertexArray(0)
                gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
                gl.glUseProgram(0)
                gl.glDepthMask(gl.GL_TRUE)

        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthFunc(gl.GL_LEQUAL)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

        # 1. Cell / lines (opaque geometry pass)
        if self._n_line_verts > 0:
            gl.glUseProgram(self._prog_flat)
            self._set_common_uniforms(self._prog_flat, px_per_a)
            gl.glBindVertexArray(self._vao_lines)
            gl.glDrawArrays(gl.GL_LINES, 0, self._n_line_verts)

        # 1b. 3D periodic cell wireframe cylinders
        if self._n_cell_cyls > 0 and self._prog_vec_mesh and self._n_unit_cyl_verts > 0:
            gl.glDepthMask(gl.GL_TRUE)
            gl.glUseProgram(self._prog_vec_mesh)
            self._set_common_uniforms(self._prog_vec_mesh, px_per_a)
            self._set_light_uniforms(self._prog_vec_mesh)
            c_org = self._cell_cyl_origin_f64
            rel_tgt_c = np.asarray(self.scene.target, dtype=np.float64) - c_org
            gl.glUniform3f(
                self._uloc(self._prog_vec_mesh, "uTarget"),
                float(rel_tgt_c[0]),
                float(rel_tgt_c[1]),
                float(rel_tgt_c[2]),
            )
            if self.scene.camera_type == "PERSP":
                rect = self.frame_rect()
                cw_c = max(1.0, float(self.width()))
                ch_c = max(1.0, float(self.height()))
                fw_c = rect[2] if rect is not None else cw_c
                fh_c = rect[3] if rect is not None else ch_c
                cam_pos_c, _ = self.scene.get_persp_camera_params(fw_c, fh_c, self.res_w, self.res_h)
                rel_cam_c = np.asarray(cam_pos_c, dtype=np.float64) - c_org
                gl.glUniform3f(
                    self._uloc(self._prog_vec_mesh, "uCamPos"),
                    float(rel_cam_c[0]),
                    float(rel_cam_c[1]),
                    float(rel_cam_c[2]),
                )
            if self._n_lights > 0:
                loc_pc = self._uloc(self._prog_vec_mesh, "uLightPosInt")
                if loc_pc >= 0:
                    rel_lights_c = self._light_pos_int_f64[: self._n_lights].copy()
                    rel_lights_c[:, 0:3] -= c_org
                    gl.glUniform4fv(loc_pc, self._n_lights, rel_lights_c.astype(np.float32))
            gl.glBindVertexArray(self._vao_cell_cyl)
            gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, self._n_unit_cyl_verts, self._n_cell_cyls)

        # 2. Opaque bonds
        if self._n_bonds > 0 and not drag_lod:
            gl.glUseProgram(self._prog_bond)
            self._set_common_uniforms(self._prog_bond, px_per_a)
            self._set_light_uniforms(self._prog_bond)
            self._set_wboit_pass_uniform(self._prog_bond, 0)
            gl.glBindVertexArray(self._vao_bond)
            gl.glDrawArraysInstanced(gl.GL_TRIANGLE_STRIP, 0, 4, self._n_bonds)

        # 3. Opaque atoms
        if self._n_atoms > 0:
            gl.glUseProgram(self._prog_sphere)
            self._set_common_uniforms(self._prog_sphere, px_per_a)
            self._set_light_uniforms(self._prog_sphere)
            self._set_wboit_pass_uniform(self._prog_sphere, 0)
            gl.glUniform1f(self._uloc(self._prog_sphere, "uDarkBackdrop"), 1.0 if dark_bg else 0.0)
            gl.glBindVertexArray(self._vao_sphere)
            gl.glDrawArraysInstanced(gl.GL_TRIANGLE_STRIP, 0, 4, self._n_atoms)

        # 3b. Opaque instanced 3D vector shafts & cone heads (depth-written before glow/translucent passes)
        if (self._n_vec_shafts > 0 or self._n_vec_cones > 0) and self._prog_vec_mesh and not drag_lod:
            gl.glDepthMask(gl.GL_TRUE)
            gl.glUseProgram(self._prog_vec_mesh)
            self._set_common_uniforms(self._prog_vec_mesh, px_per_a)
            self._set_light_uniforms(self._prog_vec_mesh)
            v_org = self._vec_origin_f64
            rel_tgt = np.asarray(self.scene.target, dtype=np.float64) - v_org
            gl.glUniform3f(
                self._uloc(self._prog_vec_mesh, "uTarget"),
                float(rel_tgt[0]),
                float(rel_tgt[1]),
                float(rel_tgt[2]),
            )
            if self.scene.camera_type == "PERSP":
                rect = self.frame_rect()
                cw_v = max(1.0, float(self.width()))
                ch_v = max(1.0, float(self.height()))
                fw_v = rect[2] if rect is not None else cw_v
                fh_v = rect[3] if rect is not None else ch_v
                cam_pos_v, _ = self.scene.get_persp_camera_params(fw_v, fh_v, self.res_w, self.res_h)
                rel_cam = np.asarray(cam_pos_v, dtype=np.float64) - v_org
                gl.glUniform3f(
                    self._uloc(self._prog_vec_mesh, "uCamPos"),
                    float(rel_cam[0]),
                    float(rel_cam[1]),
                    float(rel_cam[2]),
                )
            if self._n_lights > 0:
                loc_p = self._uloc(self._prog_vec_mesh, "uLightPosInt")
                if loc_p >= 0:
                    rel_lights = self._light_pos_int_f64[: self._n_lights].copy()
                    rel_lights[:, 0:3] -= v_org
                    gl.glUniform4fv(loc_p, self._n_lights, rel_lights.astype(np.float32))
            if self._n_vec_shafts > 0 and self._n_unit_cyl_verts > 0:
                gl.glBindVertexArray(self._vao_vec_shaft)
                gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, self._n_unit_cyl_verts, self._n_vec_shafts)
            if self._n_vec_cones > 0 and self._n_unit_cone_verts > 0:
                gl.glBindVertexArray(self._vao_vec_cone)
                gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, self._n_unit_cone_verts, self._n_vec_cones)

        # 3b2. Opaque instanced 3D polyhedra edge & center-bond cylinders
        if self._n_poly_cyls > 0 and self._prog_vec_mesh and self._n_unit_cyl_verts > 0:
            gl.glDepthMask(gl.GL_TRUE)
            gl.glUseProgram(self._prog_vec_mesh)
            self._set_common_uniforms(self._prog_vec_mesh, px_per_a)
            self._set_light_uniforms(self._prog_vec_mesh)
            p_org = self._poly_cyl_origin_f64
            rel_tgt_p = np.asarray(self.scene.target, dtype=np.float64) - p_org
            gl.glUniform3f(
                self._uloc(self._prog_vec_mesh, "uTarget"),
                float(rel_tgt_p[0]),
                float(rel_tgt_p[1]),
                float(rel_tgt_p[2]),
            )
            if self.scene.camera_type == "PERSP":
                rect = self.frame_rect()
                cw_p = max(1.0, float(self.width()))
                ch_p = max(1.0, float(self.height()))
                fw_p = rect[2] if rect is not None else cw_p
                fh_p = rect[3] if rect is not None else ch_p
                cam_pos_p, _ = self.scene.get_persp_camera_params(fw_p, fh_p, self.res_w, self.res_h)
                rel_cam_p = np.asarray(cam_pos_p, dtype=np.float64) - p_org
                gl.glUniform3f(
                    self._uloc(self._prog_vec_mesh, "uCamPos"),
                    float(rel_cam_p[0]),
                    float(rel_cam_p[1]),
                    float(rel_cam_p[2]),
                )
            if self._n_lights > 0:
                loc_pp = self._uloc(self._prog_vec_mesh, "uLightPosInt")
                if loc_pp >= 0:
                    rel_lights_p = self._light_pos_int_f64[: self._n_lights].copy()
                    rel_lights_p[:, 0:3] -= p_org
                    gl.glUniform4fv(loc_pp, self._n_lights, rel_lights_p.astype(np.float32))
            gl.glBindVertexArray(self._vao_poly_cyl)
            gl.glDrawArraysInstanced(gl.GL_TRIANGLES, 0, self._n_unit_cyl_verts, self._n_poly_cyls)

        # 3c. Opaque volumetric isosurfaces (when alpha >= 0.999)
        if self._n_iso_indices > 0 and self._prog_iso and self._iso_all_opaque:
            self._draw_iso_pass(px_per_a)

        # 4. Depth-tested radial glow billboards (depth write off; emitter center sits ahead of glow plane)
        if self._n_glows > 0 and self._prog_glow:
            gl.glDepthMask(gl.GL_FALSE)
            gl.glUseProgram(self._prog_glow)
            self._set_common_uniforms(self._prog_glow, px_per_a)
            gl.glBindVertexArray(self._vao_glow)
            gl.glDrawArraysInstanced(gl.GL_TRIANGLE_STRIP, 0, 4, self._n_glows)
            gl.glDepthMask(gl.GL_TRUE)

        # 5-6b. Translucent passes (WBOIT when supported, else depth-sorted alpha-blend fallback)
        if has_translucent:
            if use_wboit:
                gl.glViewport(0, 0, wboit_w, wboit_h)
                gl.glEnable(gl.GL_DEPTH_TEST)
                gl.glDepthFunc(gl.GL_LEQUAL)
                gl.glEnable(gl.GL_BLEND)
                if self._wboit_mrt:
                    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_wboit_mrt)
                    gl.glDrawBuffers(2, [gl.GL_COLOR_ATTACHMENT0, gl.GL_COLOR_ATTACHMENT1])
                    zero4 = (ctypes.c_float * 4)(0.0, 0.0, 0.0, 0.0)
                    one4 = (ctypes.c_float * 4)(1.0, 1.0, 1.0, 1.0)
                    gl.glClearBufferfv(gl.GL_COLOR, 0, zero4)
                    gl.glClearBufferfv(gl.GL_COLOR, 1, one4)
                    gl.glBlendFunci(0, gl.GL_ONE, gl.GL_ONE)
                    gl.glBlendFunci(1, gl.GL_ZERO, gl.GL_ONE_MINUS_SRC_COLOR)
                    self._draw_translucent_passes(px_per_a, dark_bg, drag_lod, wboit_pass=1)
                    gl.glDrawBuffers(1, [gl.GL_COLOR_ATTACHMENT0])
                else:
                    # OpenGL 3.3 Core 2-subpass WBOIT (no glBlendFunci dependency)
                    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_wboit_accum)
                    gl.glClearColor(0.0, 0.0, 0.0, 0.0)
                    gl.glClear(gl.GL_COLOR_BUFFER_BIT)
                    gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE)
                    self._draw_translucent_passes(px_per_a, dark_bg, drag_lod, wboit_pass=2)

                    gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_wboit_reveal)
                    gl.glClearColor(1.0, 1.0, 1.0, 1.0)
                    gl.glClear(gl.GL_COLOR_BUFFER_BIT)
                    gl.glBlendFunc(gl.GL_ZERO, gl.GL_ONE_MINUS_SRC_COLOR)
                    self._draw_translucent_passes(px_per_a, dark_bg, drag_lod, wboit_pass=3)

                # Composite WBOIT result onto _fbo_dof (if DoF active) or defaultFramebufferObject
                dest_fbo = self._fbo_dof if fbo_bound else real_default_fbo
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, dest_fbo)
                gl.glViewport(0, 0, wboit_w, wboit_h)
                gl.glDisable(gl.GL_DEPTH_TEST)
                gl.glDepthMask(gl.GL_FALSE)
                gl.glUseProgram(self._prog_wboit_comp)
                gl.glActiveTexture(gl.GL_TEXTURE0)
                gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_wboit_accum)
                gl.glUniform1i(self._uloc(self._prog_wboit_comp, "uAccumTex"), 0)
                gl.glActiveTexture(gl.GL_TEXTURE1)
                gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_wboit_reveal)
                gl.glUniform1i(self._uloc(self._prog_wboit_comp, "uRevealTex"), 1)
                if wboit_opaque_bound:
                    gl.glDisable(gl.GL_BLEND)
                    gl.glActiveTexture(gl.GL_TEXTURE2)
                    gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_wboit_opaque_color)
                    gl.glUniform1i(self._uloc(self._prog_wboit_comp, "uOpaqueTex"), 2)
                    gl.glUniform1f(self._uloc(self._prog_wboit_comp, "uHasOpaqueTex"), 1.0)
                else:
                    gl.glEnable(gl.GL_BLEND)
                    gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
                    gl.glUniform1f(self._uloc(self._prog_wboit_comp, "uHasOpaqueTex"), 0.0)
                gl.glBindVertexArray(self._vao_bg)
                gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
                if wboit_opaque_bound:
                    gl.glActiveTexture(gl.GL_TEXTURE2)
                    gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
                gl.glActiveTexture(gl.GL_TEXTURE1)
                gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
                gl.glActiveTexture(gl.GL_TEXTURE0)
                gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
                gl.glDepthMask(gl.GL_TRUE)
                gl.glEnable(gl.GL_DEPTH_TEST)
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
            else:
                self._draw_translucent_passes(px_per_a, dark_bg, drag_lod, wboit_pass=0)

        # 7. Depth-of-Field (Bokeh) 1/4-res max-CoC tile prepass + fullscreen gather
        if fbo_bound and vp_rect is not None:
            px_per_a_dpr = dof_px_per_a_dpr
            scene_max_coc_px = max(1.0, scene_max_coc_px)

            coc_w, coc_h = self._coc_fbo_size
            has_coc_tile = bool(self._prog_coc and self._fbo_coc and self._tex_coc_tile and coc_w > 0 and coc_h > 0)
            gl.glDisable(gl.GL_DEPTH_TEST)
            gl.glDisable(gl.GL_BLEND)
            if has_coc_tile:
                gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self._fbo_coc)
                gl.glViewport(0, 0, coc_w, coc_h)
                gl.glUseProgram(self._prog_coc)
                gl.glActiveTexture(gl.GL_TEXTURE1)
                gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_dof_depth)
                gl.glUniform1i(self._uloc(self._prog_coc, "uDepthTex"), 1)
                gl.glUniform2f(self._uloc(self._prog_coc, "uFullTexelSize"), 1.0 / fb_w, 1.0 / fb_h)
                gl.glUniform1f(self._uloc(self._prog_coc, "uZHalfRange"), float(self._z_half_range))
                gl.glUniform1f(self._uloc(self._prog_coc, "uFocusOffset"), float(self.scene.dof_focus_offset))
                gl.glUniform1f(self._uloc(self._prog_coc, "uDofAperture"), float(eff_dof_aperture))
                gl.glUniform1f(self._uloc(self._prog_coc, "uPxPerADpr"), float(px_per_a_dpr))
                gl.glUniform1f(self._uloc(self._prog_coc, "uMaxCoCPx"), float(max_coc_px))
                gl.glBindVertexArray(self._vao_bg)
                gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)

            gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, default_fbo)
            gl.glViewport(int(vp_rect[0]), int(vp_rect[1]), orig_fb_w, orig_fb_h)
            gl.glUseProgram(self._prog_dof)

            gl.glActiveTexture(gl.GL_TEXTURE0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_dof_color)
            gl.glUniform1i(self._uloc(self._prog_dof, "uColorTex"), 0)
            gl.glActiveTexture(gl.GL_TEXTURE1)
            gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_dof_depth)
            gl.glUniform1i(self._uloc(self._prog_dof, "uDepthTex"), 1)
            gl.glUniform2f(self._uloc(self._prog_dof, "uTexelSize"), 1.0 / fb_w, 1.0 / fb_h)
            gl.glUniform1f(self._uloc(self._prog_dof, "uHasCocTile"), 1.0 if has_coc_tile else 0.0)
            if has_coc_tile:
                gl.glActiveTexture(gl.GL_TEXTURE2)
                gl.glBindTexture(gl.GL_TEXTURE_2D, self._tex_coc_tile)
                gl.glUniform1i(self._uloc(self._prog_dof, "uCocTileTex"), 2)
                gl.glUniform2f(self._uloc(self._prog_dof, "uCocTileTexel"), 1.0 / coc_w, 1.0 / coc_h)
            gl.glUniform1f(self._uloc(self._prog_dof, "uZHalfRange"), float(self._z_half_range))
            gl.glUniform1f(self._uloc(self._prog_dof, "uFocusOffset"), float(self.scene.dof_focus_offset))
            gl.glUniform1f(self._uloc(self._prog_dof, "uDofAperture"), float(eff_dof_aperture))
            gl.glUniform1f(self._uloc(self._prog_dof, "uPxPerADpr"), float(px_per_a_dpr))
            gl.glUniform1f(self._uloc(self._prog_dof, "uMaxCoCPx"), float(max_coc_px))
            gl.glUniform1f(self._uloc(self._prog_dof, "uSceneMaxCoCPx"), float(scene_max_coc_px))

            gl.glBindVertexArray(self._vao_bg)
            gl.glDrawArrays(gl.GL_TRIANGLE_STRIP, 0, 4)
            if has_coc_tile:
                gl.glActiveTexture(gl.GL_TEXTURE2)
                gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
            gl.glActiveTexture(gl.GL_TEXTURE1)
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
            gl.glActiveTexture(gl.GL_TEXTURE0)
            gl.glBindTexture(gl.GL_TEXTURE_2D, 0)

        gl.glBindVertexArray(0)
        gl.glUseProgram(0)

        if self.show_fps_overlay:
            t_now = time.perf_counter()
            self._fps_timestamps.append(t_now)
            while len(self._fps_timestamps) > 2 and (t_now - self._fps_timestamps[0]) > 1.0:
                self._fps_timestamps.popleft()
            if len(self._fps_timestamps) >= 2:
                span = max(1e-4, self._fps_timestamps[-1] - self._fps_timestamps[0])
                fps = (len(self._fps_timestamps) - 1) / span
            else:
                dt = max(1e-4, t_now - t_gl_start)
                fps = min(240.0, 1.0 / dt)
            new_txt = f"{fps:.0f} FPS"
            if new_txt != self._fps_text:
                self._fps_text = new_txt
                self._overlay.update()

    def render_snapshot_pil(self) -> Any:
        """Return a PIL RGBA image of the current Blender preview or live OpenGL / fallback viewport with HUD."""
        from PIL import Image
        from atmos_studio.core import composite_rgba_background

        if self._blender_pil is not None:
            out = self._blender_pil.copy().convert("RGBA")
            if self._preview_has_baked_overlays or self.scene is None:
                return out
            sc = self.scene
            pw, ph = out.size
            hud_dark = (
                bool(self._custom_bg_is_dark)
                if self.backdrop_mode == "image"
                else (self.backdrop_mode == "dark" and sc.dark_backdrop)
            )
            raw_bytes = out.tobytes("raw", "RGBA")
            qimg = QImage(raw_bytes, pw, ph, pw * 4, QImage.Format.Format_RGBA8888).copy()
            painter = QPainter(qimg)
            try:
                self._overlay.paint_onto(
                    painter,
                    pw,
                    ph,
                    include_active_pixmap=False,
                    for_export=True,
                    scene_override=sc,
                    dark_bg_override=hud_dark,
                    export_full_frame=True,
                )
            finally:
                painter.end()
            out = Image.frombytes("RGBA", (qimg.width(), qimg.height()), bytes(qimg.constBits()), "raw", "RGBA")
            if self.backdrop_mode == "dark":
                out = composite_rgba_background(out, (14, 18, 22, 255))
            elif self.backdrop_mode == "white":
                out = composite_rgba_background(out, (255, 255, 255, 255))
            elif self.backdrop_mode == "image" and self._custom_bg_pil is not None:
                bg_fit = self._custom_bg_pil.resize((pw, ph), Image.Resampling.LANCZOS)
                out = Image.alpha_composite(bg_fit.convert("RGBA"), out)
            return out

        cw = max(128, self.width())
        ch = max(128, self.height())
        if self.gl_active:
            qimg = self.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
            dpr = max(1.0, float(qimg.width()) / max(1.0, float(self.width())))
            qimg.setDevicePixelRatio(dpr)
            painter = QPainter(qimg)
            self._overlay.paint_onto(
                painter,
                max(1, self.width()),
                max(1, self.height()),
                include_active_pixmap=False,
                for_export=True,
            )
            painter.end()
            bits = bytes(qimg.constBits())
            return Image.frombytes("RGBA", (qimg.width(), qimg.height()), bits, "raw", "RGBA")

        if self.scene is not None:
            if self._fallback_pixmap is None or self._fallback_pixmap.isNull():
                self._refresh_fallback_pixmap()
            qimg = QImage(cw, ch, QImage.Format.Format_RGBA8888)
            qimg.fill(QColor(14, 18, 22, 255) if self.backdrop_mode == "dark" else (QColor(255, 255, 255, 255) if self.backdrop_mode == "white" else QColor(0, 0, 0, 0)))
            painter = QPainter(qimg)
            self._overlay.paint_onto(painter, cw, ch, include_active_pixmap=True, for_export=True)
            painter.end()
            bits = bytes(qimg.constBits())
            return Image.frombytes("RGBA", (qimg.width(), qimg.height()), bits, "raw", "RGBA")
        return None

    def render_gl_frame_pil(
        self,
        *,
        size: tuple[int, int] | None = None,
        include_overlays: bool = True,
    ) -> Any:
        """Capture the live OpenGL / software-fallback viewport directly to an in-memory PIL RGBA image."""
        from PIL import Image

        if self.scene is None:
            return None
        cw = max(128, int(self.width()))
        ch = max(128, int(self.height()))
        if self.gl_active:
            qimg = self.grabFramebuffer().convertToFormat(QImage.Format.Format_RGBA8888)
            if include_overlays:
                dpr = max(1.0, float(qimg.width()) / max(1.0, float(max(1, self.width()))))
                qimg.setDevicePixelRatio(dpr)
                painter = QPainter(qimg)
                try:
                    self._overlay.paint_onto(
                        painter,
                        max(1, self.width()),
                        max(1, self.height()),
                        include_active_pixmap=False,
                        for_export=True,
                    )
                finally:
                    painter.end()
            out = Image.frombytes("RGBA", (qimg.width(), qimg.height()), bytes(qimg.constBits()), "raw", "RGBA")
        else:
            self._refresh_fallback_pixmap()
            qimg = QImage(cw, ch, QImage.Format.Format_RGBA8888)
            if self.backdrop_mode == "dark":
                qimg.fill(QColor(14, 18, 22, 255))
            elif self.backdrop_mode == "white":
                qimg.fill(QColor(255, 255, 255, 255))
            else:
                qimg.fill(QColor(0, 0, 0, 0))
            painter = QPainter(qimg)
            try:
                if include_overlays:
                    self._overlay.paint_onto(painter, cw, ch, include_active_pixmap=True, for_export=True)
                elif self._fallback_pixmap is not None and not self._fallback_pixmap.isNull():
                    rect = self.frame_rect()
                    if rect is not None:
                        fx0, fy0, fw, fh = rect
                        painter.drawPixmap(
                            QRectF(fx0, fy0, fw, fh),
                            self._fallback_pixmap,
                            QRectF(0, 0, self._fallback_pixmap.width(), self._fallback_pixmap.height()),
                        )
                    else:
                        painter.drawPixmap(0, 0, self._fallback_pixmap)
            finally:
                painter.end()
            out = Image.frombytes("RGBA", (qimg.width(), qimg.height()), bytes(qimg.constBits()), "raw", "RGBA")
        if size is not None:
            tw, th = max(2, int(size[0])), max(2, int(size[1]))
            if out.size != (tw, th):
                out = out.resize((tw, th), Image.Resampling.LANCZOS)
        return out

    def mousePressEvent(self, event: Any) -> None:
        self._clear_hover()
        if self.emblem_mode or self.scene is None:
            return
        pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
        btn = event.button()
        if self._gizmo_drag_axis is not None:
            if btn == Qt.MouseButton.RightButton:
                self._suppress_context_menu = True
                self.cancel_gizmo_drag()
            event.accept()  # a gizmo drag owns the pointer until released or cancelled
            return
        if btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self.cancel_pending_build_click()
        if btn == Qt.MouseButton.RightButton:
            self._suppress_context_menu = False

        # Check measurement HUD click-to-copy, annotation pill hit & Reference Axes gizmo hit on left press
        if btn == Qt.MouseButton.LeftButton:
            if (
                self._measurement_hud_rect is not None
                and self._measurement_hud_text
                and self._measurement_hud_rect.contains(pos)
            ):
                cb = QApplication.clipboard()
                if cb is not None:
                    cb.setText(self._measurement_hud_text)
                self.measurement_hud_clicked.emit(self._measurement_hud_text)
                event.accept()
                return
            for ann_idx, arect in reversed(self._ann_hit_rects):
                if arect.contains(pos) and 0 <= ann_idx < len(getattr(self.scene, "annotations", [])):
                    off = self.scene.annotations[ann_idx].get("offset_frac", [0.0, 0.0])
                    if isinstance(off, (list, tuple)) and len(off) == 2:
                        sx_off, sy_off = float(off[0]), float(off[1])
                    else:
                        sx_off, sy_off = 0.0, 0.0
                    self._dragging = True
                    self._drag_mode = "annotation"
                    self._cam_drag_started = False
                    self._drag_ann_idx = ann_idx
                    self._drag_ann_start_off = (sx_off, sy_off)
                    self._press_pos = pos
                    self._last_pos = pos
                    self._total_drag_px = 0.0
                    return
            if (
                self._legend_hit_rect is not None
                and getattr(self.scene, "show_legend", False)
                and self._legend_hit_rect.contains(pos)
            ):
                self._dragging = True
                self._drag_mode = "legend"
                self._cam_drag_started = False
                self._drag_legend_offset = (pos.x() - self._legend_hit_rect.left(), pos.y() - self._legend_hit_rect.top())
                self._press_pos = pos
                self._last_pos = pos
                self._total_drag_px = 0.0
                self._overlay.update()
                return
            if self._colorbar_hit(pos):
                cb_rect = self._colorbar_hit_rect
                assert cb_rect is not None
                self._dragging = True
                self._drag_mode = "colorbar"
                self._cam_drag_started = False
                self._drag_colorbar_offset = (pos.x() - cb_rect.left(), pos.y() - cb_rect.top())
                self._press_pos = pos
                self._last_pos = pos
                self._total_drag_px = 0.0
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                self._overlay.update()
                return
            ax_hit = self._axes_center()
            if ax_hit is not None:
                ax_cx, ax_cy, hit_r = ax_hit
                if (pos.x() - ax_cx) ** 2 + (pos.y() - ax_cy) ** 2 <= hit_r ** 2:
                    self._dragging = True
                    self._drag_mode = "axes"
                    self._cam_drag_started = False
                    self._press_pos = pos
                    self._last_pos = pos
                    self._total_drag_px = 0.0
                    return
            if (
                self.active_tool == "move"
                and not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
            ):
                gz_axis = self.gizmo_axis_at(pos.x(), pos.y())
                if gz_axis is not None and self._begin_gizmo_drag(gz_axis, pos):
                    return

        # Defer clearing Blender review preview until drag exceeds click threshold (4px),
        # so atom picking and right-click context menus preserve the active review state.
        if self._drag_mode == "box" or self.box_select_rect is not None:
            self.box_select_rect = None
            self._overlay.update()
        self._dragging = True
        self._cam_drag_started = False
        self._press_pos = pos
        self._last_pos = pos
        self._total_drag_px = 0.0

        is_shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if btn == Qt.MouseButton.LeftButton and is_shift and self.active_tool == "select":
            self._drag_mode = "box"
        elif btn in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton) or is_shift:
            self._drag_mode = "pan"
        else:
            self._drag_mode = "orbit"

    def mouseMoveEvent(self, event: Any) -> None:
        if not self._dragging or self.scene is None:
            if not self.emblem_mode and self.scene is not None:
                hover_pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
                self._set_colorbar_hover(self._colorbar_hit(hover_pos))
                if self.active_tool == "move" and self.edit_gizmo is not None:
                    self._set_gizmo_hover(self.gizmo_axis_at(hover_pos.x(), hover_pos.y()))
            if (
                self._interacting
                or self.emblem_mode
                or self.scene is None
                or not self.scene.show_atoms
                or self._preview_has_baked_overlays
            ):
                self._clear_hover()
                return
            pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
            self._hover_pending_pos = pos
            self._hover_timer.start(90 if len(self.scene.positions) > 20000 else 35)
            return
        pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos
        self._total_drag_px += math.hypot(dx, dy)
        if dx == 0.0 and dy == 0.0:
            return

        if self._drag_mode == "gizmo":
            self._update_gizmo_drag(pos, event.modifiers())
            return

        if self._drag_mode == "annotation":
            rect = self.frame_rect()
            anns = getattr(self.scene, "annotations", [])
            if rect is not None and 0 <= self._drag_ann_idx < len(anns):
                _, _, fw, fh = rect
                dx_tot = pos.x() - self._press_pos.x()
                dy_tot = pos.y() - self._press_pos.y()
                ox = max(-0.48, min(0.48, self._drag_ann_start_off[0] + dx_tot / max(1.0, fw)))
                oy = max(-0.48, min(0.48, self._drag_ann_start_off[1] + dy_tot / max(1.0, fh)))
                anns[self._drag_ann_idx]["offset_frac"] = [round(ox, 4), round(oy, 4)]
                self._overlay.update()
            return

        if self._drag_mode == "legend":
            fx0, fy0, fw, fh = self._hud_bounds()
            lrect = self._legend_hit_rect
            cw = lrect.width() if lrect is not None else 0.0
            ch = lrect.height() if lrect is not None else 0.0
            new_x0 = pos.x() - self._drag_legend_offset[0]
            new_y0 = pos.y() - self._drag_legend_offset[1]
            new_x0 = max(fx0 + 10.0, min(max(fx0 + 10.0, fx0 + fw - cw - 10.0), new_x0))
            new_y0 = max(fy0 + 10.0, min(max(fy0 + 10.0, fy0 + fh - ch - 10.0), new_y0))
            u = max(0.0, min(1.0, (new_x0 - fx0) / max(1.0, fw)))
            v = max(0.0, min(1.0, (new_y0 - fy0) / max(1.0, fh)))
            self.scene.legend_pos = (u, v)
            self._overlay.update()
            return

        if self._drag_mode == "colorbar":
            if self._total_drag_px < CLICK_DRAG_THRESHOLD_PX:
                return
            frame = self.frame_rect()
            if frame is not None:
                fx0, fy0, fw, fh = frame
                cb_rect = self._colorbar_hit_rect
                cw = cb_rect.width() if cb_rect is not None else 0.0
                ch = cb_rect.height() if cb_rect is not None else 0.0
                x_hi = max(fx0, fx0 + fw - cw)
                y_hi = max(fy0, fy0 + fh - ch)
                new_x0 = max(fx0, min(x_hi, pos.x() - self._drag_colorbar_offset[0]))
                new_y0 = max(fy0, min(y_hi, pos.y() - self._drag_colorbar_offset[1]))
                u = max(0.0, min(1.0, (new_x0 - fx0) / max(1.0, fw)))
                v = max(0.0, min(1.0, (new_y0 - fy0) / max(1.0, fh)))
                self.scene.colorbar_pos = (round(u, 4), round(v, 4))
                self._overlay.update()
            return

        if self._drag_mode == "axes":
            fx0, fy0, fw, fh = self._hud_bounds()
            u = max(0.06, min(0.94, (pos.x() - fx0) / max(1.0, fw)))
            v = max(0.06, min(0.94, (pos.y() - fy0) / max(1.0, fh)))
            self.scene.axes_pos = (u, v)
            self._overlay.update()
            return

        if self._drag_mode == "box":
            if self._total_drag_px >= CLICK_DRAG_THRESHOLD_PX or self.box_select_rect is not None:
                self.box_select_rect = QRectF(self._press_pos, pos).normalized()
                self._overlay.update()
            return

        if not self._cam_drag_started:
            if self._total_drag_px < CLICK_DRAG_THRESHOLD_PX:
                return
            self.cancel_pending_build_click()
            self._cam_drag_started = True
            self._clear_hover()
            self.clear_blender_preview()
            self._interacting = True
            self.interaction_started.emit()
            dx = pos.x() - self._press_pos.x()
            dy = pos.y() - self._press_pos.y()

        if self._drag_mode == "orbit":
            self.scene.orbit(dx * 0.0085, dy * 0.0085)
        elif self._drag_mode == "pan":
            px_per_a = self._px_per_angstrom()
            self.scene.pan(dx / max(1e-3, px_per_a), dy / max(1e-3, px_per_a))

        if self._use_software_fallback():
            self._refresh_fallback_pixmap()
        self.update()
        self._overlay.update()
        self.camera_changed.emit()

    def mouseReleaseEvent(self, event: Any) -> None:
        if not self._dragging:
            return
        pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
        if self._drag_mode == "gizmo":
            if event.button() != Qt.MouseButton.LeftButton:
                return  # another button let go mid-drag; the left button still owns the gizmo
            self._dragging = False
            self._drag_mode = None
            self._interacting = False
            self._finish_gizmo_drag()
            return
        was_axes = self._drag_mode == "axes"
        was_legend = self._drag_mode == "legend"
        was_colorbar = self._drag_mode == "colorbar"
        was_ann = self._drag_mode == "annotation"
        was_box = self._drag_mode == "box"
        was_cam_drag = self._cam_drag_started
        moved = self._total_drag_px >= CLICK_DRAG_THRESHOLD_PX
        was_click = (
            not was_cam_drag
            and not moved
            and event.button() == Qt.MouseButton.LeftButton
            and not was_axes
            and not was_legend
            and not was_colorbar
            and not was_ann
        )
        # Windows delivers the context-menu event after right-button release: a right-drag pan must not pop it up.
        if event.button() == Qt.MouseButton.RightButton:
            self._suppress_context_menu = moved
        box_rect = self.box_select_rect

        self._dragging = False
        self._drag_mode = None
        self._cam_drag_started = False
        self._drag_ann_idx = -1
        self._interacting = False
        self.box_select_rect = None
        if box_rect is not None and not was_box:
            self._overlay.update()

        if was_box:
            if box_rect is not None and moved:
                self._overlay.update()
                self.box_selected.emit(self.atoms_in_widget_rect(box_rect))
                return
            if event.button() == Qt.MouseButton.LeftButton:
                idx = self.pick_atom(pos.x(), pos.y())
                if idx is not None:
                    self.atom_clicked.emit(idx, "add")
            return

        if was_legend:
            self._overlay.update()
            self.legend_moved.emit()
            return

        if was_colorbar:
            self._colorbar_hover = self._colorbar_hit(pos)
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._colorbar_hover else self._tool_cursor())
            self._overlay.update()
            if moved:
                self.colorbar_moved.emit()
            return

        if was_axes:
            self._overlay.update()
            self.axes_moved.emit()
            return

        if was_ann:
            self._overlay.update()
            self.annotation_moved.emit()
            return

        if was_click:
            mods = event.modifiers()
            idx = self.pick_atom(pos.x(), pos.y())
            if self.active_tool == "build" and not (
                mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
            ):
                self._queue_build_click(idx, pos.x(), pos.y())
                return
            if idx is None:
                if not (mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)):
                    self.empty_clicked.emit()
                return
            self.atom_clicked.emit(idx, self._click_mode(mods))
            return

        if not was_cam_drag:
            return

        if self._use_software_fallback():
            self._refresh_fallback_pixmap()
        self.update()
        self._overlay.update()
        self.camera_settled.emit()

    def _click_mode(self, mods: Any) -> str:
        if self.active_tool == "measure":
            return "measure"
        if mods & Qt.KeyboardModifier.ControlModifier:
            return "toggle"
        if mods & Qt.KeyboardModifier.ShiftModifier:
            return "add"
        return "replace"

    def atoms_in_widget_rect(self, rect: QRectF) -> list[int]:
        """Return visible atoms whose projected centers lie inside widget-space ``rect``."""
        if self.scene is None:
            return []
        frame = self.frame_rect()
        if frame is None:
            return []
        fx0, fy0, fw, fh = frame
        r = rect.normalized()
        return self.scene.atoms_in_frame_box(
            (r.left() - fx0) / max(1.0, fw),
            (r.top() - fy0) / max(1.0, fh),
            (r.right() - fx0) / max(1.0, fw),
            (r.bottom() - fy0) / max(1.0, fh),
            self.res_w,
            self.res_h,
            frame_w_px=fw,
            frame_h_px=fh,
        )

    def mouseDoubleClickEvent(self, event: Any) -> None:
        """Select-tool double-click on an atom selects its bonded fragment; Build-tool double-click on an
        atom substitutes it; otherwise behaves like a press."""
        if (
            not self.emblem_mode
            and self.scene is not None
            and event.button() == Qt.MouseButton.LeftButton
            and self.active_tool == "build"
            and not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        ):
            # The first click of the pair is still held; a double-click replaces it
            self.cancel_pending_build_click()
            pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
            idx = self.pick_atom(pos.x(), pos.y())
            if idx is not None:
                self._clear_hover()
                self._dragging = False
                self._drag_mode = None
                self.build_double_clicked.emit(idx)
                event.accept()
                return
        if (
            not self.emblem_mode
            and self.scene is not None
            and event.button() == Qt.MouseButton.LeftButton
            and self.active_tool == "select"
            and not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        ):
            pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
            idx = self.pick_atom(pos.x(), pos.y())
            if idx is not None:
                self._clear_hover()
                # Swallow the trailing release so it does not re-emit a single-atom click.
                self._dragging = False
                self._drag_mode = None
                self.atom_double_clicked.emit(idx)
                event.accept()
                return
        self.mousePressEvent(event)

    def event(self, ev: Any) -> bool:
        if (
            ev.type() == QEvent.Type.ContextMenu
            and self._suppress_context_menu
            and isinstance(ev, QContextMenuEvent)
            and ev.reason() == QContextMenuEvent.Reason.Mouse
        ):
            self._suppress_context_menu = False
            ev.accept()
            return True
        return super().event(ev)

    def leaveEvent(self, event: Any) -> None:
        self._clear_hover()
        if not self._dragging:
            self._set_colorbar_hover(False)
            self._set_gizmo_hover(None)
        super().leaveEvent(event)

    def wheelEvent(self, event: Any) -> None:
        if self.emblem_mode or self.scene is None:
            return
        if self._gizmo_drag_axis is not None:
            event.accept()
            return
        self.cancel_pending_build_click()
        delta = event.angleDelta().y() if hasattr(event, "angleDelta") else 0
        if delta == 0:
            return
        self._clear_hover()
        self.clear_blender_preview()
        self._interacting = True
        self.interaction_started.emit()
        factor = 0.9 if delta > 0 else 1.111
        self.scene.zoom(factor)
        if self._use_software_fallback():
            self._refresh_fallback_pixmap()
        self.update()
        self._overlay.update()
        self.camera_changed.emit()
        self._wheel_settle_timer.start()

    def _on_wheel_settled(self) -> None:
        self._interacting = False
        if self._use_software_fallback():
            self._refresh_fallback_pixmap()
        self.update()
        self._overlay.update()
        self.camera_settled.emit()

    def cleanup_gl(self) -> None:
        if (
            not self._gl_ready
            and not self._uniform_locs
            and not any((
                self._vao_sphere, self._vao_sphere_trans, self._vao_bond, self._vao_bond_trans,
                self._vao_vec_shaft, self._vao_vec_cone, self._vao_poly_cyl, self._vao_cell_cyl,
                self._vao_lines, self._vao_poly, self._vao_iso, self._vao_bg, self._vao_glow,
                self._vbo_sphere, self._vbo_sphere_ao, self._vbo_sphere_trans, self._vbo_sphere_trans_ao, self._vbo_bond, self._vbo_bond_trans,
                self._vbo_unit_cyl, self._vbo_unit_cone, self._vbo_vec_shaft, self._vbo_vec_cone, self._vbo_poly_cyl, self._vbo_cell_cyl,
                self._vbo_lines, self._vbo_poly, self._vbo_iso, self._ebo_iso, self._vbo_glow,
                self._vbo_sphere_cap, self._vbo_sphere_ao_cap, self._vbo_sphere_trans_cap, self._vbo_sphere_trans_ao_cap,
                self._vbo_bond_cap, self._vbo_bond_trans_cap,
                self._vbo_vec_shaft_cap, self._vbo_vec_cone_cap, self._vbo_poly_cyl_cap, self._vbo_cell_cyl_cap,
                self._vbo_lines_cap, self._vbo_poly_cap, self._vbo_iso_cap, self._ebo_iso_cap, self._vbo_glow_cap,
                self._fbo_dof, self._tex_dof_color, self._tex_dof_depth,
                self._fbo_coc, self._tex_coc_tile, self._tex_custom_bg,
                self._fbo_wboit_mrt, self._fbo_wboit_accum, self._fbo_wboit_reveal, self._fbo_wboit_opaque,
                self._tex_wboit_accum, self._tex_wboit_reveal, self._tex_wboit_opaque_color, self._tex_wboit_depth,
                self._prog_sphere, self._prog_bond, self._prog_flat, self._prog_poly, self._prog_vec_mesh, self._prog_iso, self._prog_bg,
                self._prog_bg_img, self._prog_glow, self._prog_coc, self._prog_dof, self._prog_wboit_comp,
            ))
        ):
            return
        made_current = False
        try:
            vaos = [
                v for v in (
                    self._vao_sphere, self._vao_sphere_trans, self._vao_bond, self._vao_bond_trans,
                    self._vao_vec_shaft, self._vao_vec_cone, self._vao_poly_cyl, self._vao_cell_cyl,
                    self._vao_lines, self._vao_poly, self._vao_iso, self._vao_bg, self._vao_glow,
                ) if v
            ]
            vbos = [
                v for v in (
                    self._vbo_sphere, self._vbo_sphere_ao, self._vbo_sphere_trans, self._vbo_sphere_trans_ao, self._vbo_bond, self._vbo_bond_trans,
                    self._vbo_unit_cyl, self._vbo_unit_cone, self._vbo_vec_shaft, self._vbo_vec_cone, self._vbo_poly_cyl, self._vbo_cell_cyl,
                    self._vbo_lines, self._vbo_poly, self._vbo_iso, self._ebo_iso, self._vbo_glow,
                ) if v
            ]
            fbos = [
                f for f in (
                    self._fbo_dof,
                    self._fbo_coc,
                    self._fbo_wboit_mrt,
                    self._fbo_wboit_accum,
                    self._fbo_wboit_reveal,
                    self._fbo_wboit_opaque,
                ) if f
            ]
            texs = [
                t for t in (
                    self._tex_dof_color,
                    self._tex_dof_depth,
                    self._tex_coc_tile,
                    self._tex_custom_bg,
                    self._tex_wboit_accum,
                    self._tex_wboit_reveal,
                    self._tex_wboit_opaque_color,
                    self._tex_wboit_depth,
                ) if t
            ]
            progs = [
                p for p in (
                    self._prog_sphere, self._prog_bond, self._prog_flat, self._prog_poly, self._prog_vec_mesh, self._prog_iso,
                    self._prog_bg, self._prog_bg_img, self._prog_glow, self._prog_coc, self._prog_dof, self._prog_wboit_comp,
                ) if p
            ]
            has_gl_handles = bool(vaos or vbos or fbos or texs or progs)
            if has_gl_handles and gl is not None:
                try:
                    has_valid_ctx = self.context() is not None and self.isValid()
                except RuntimeError:
                    has_valid_ctx = False
                if has_valid_ctx:
                    try:
                        self.makeCurrent()
                        made_current = True
                        if fbos:
                            gl.glDeleteFramebuffers(len(fbos), fbos)
                        if texs:
                            gl.glDeleteTextures(len(texs), texs)
                        if vaos:
                            gl.glDeleteVertexArrays(len(vaos), vaos)
                        if vbos:
                            gl.glDeleteBuffers(len(vbos), vbos)
                        for prog in progs:
                            gl.glDeleteProgram(prog)
                    except _GL_TEARDOWN_ERRORS:
                        pass
        finally:
            if made_current:
                try:
                    self.doneCurrent()
                except RuntimeError:
                    pass
            self._vao_sphere = self._vao_sphere_trans = self._vao_bond = self._vao_bond_trans = 0
            self._vao_vec_shaft = self._vao_vec_cone = self._vao_poly_cyl = self._vao_cell_cyl = 0
            self._vao_lines = self._vao_poly = self._vao_iso = self._vao_bg = self._vao_glow = 0
            self._vbo_sphere = self._vbo_sphere_ao = self._vbo_sphere_trans = self._vbo_sphere_trans_ao = self._vbo_bond = self._vbo_bond_trans = 0
            self._vbo_unit_cyl = self._vbo_unit_cone = self._vbo_vec_shaft = self._vbo_vec_cone = self._vbo_poly_cyl = self._vbo_cell_cyl = 0
            self._n_unit_cyl_verts = self._n_unit_cone_verts = 0
            self._n_vec_shafts = self._n_vec_cones = self._n_poly_cyls = self._n_cell_cyls = 0
            self._vbo_sphere_cap = self._vbo_sphere_ao_cap = self._vbo_sphere_trans_cap = self._vbo_sphere_trans_ao_cap = 0
            self._sphere_ao_cache_key = None
            self._sphere_ao_cache_arr = None
            self._trans_sphere_ao_arr = None
            self._vbo_bond_cap = self._vbo_bond_trans_cap = 0
            self._vbo_vec_shaft_cap = self._vbo_vec_cone_cap = self._vbo_poly_cyl_cap = self._vbo_cell_cyl_cap = 0
            self._vbo_lines = self._vbo_poly = self._vbo_iso = self._ebo_iso = self._vbo_glow = 0
            self._vbo_lines_cap = self._vbo_poly_cap = self._vbo_iso_cap = self._ebo_iso_cap = self._vbo_glow_cap = 0
            self._n_iso_indices = 0
            self._iso_faces_u32 = None
            self._iso_centroids_f32 = None
            self._iso_last_sort_back = None
            self._iso_needs_resort = False
            self._iso_all_opaque = False
            self._trans_bonds_need_resort = False
            self._fbo_dof = self._tex_dof_color = self._tex_dof_depth = self._tex_custom_bg = 0
            self._dof_fbo_size = (0, 0)
            self._fbo_coc = self._tex_coc_tile = 0
            self._coc_fbo_size = (0, 0)
            self._fbo_wboit_mrt = self._fbo_wboit_accum = self._fbo_wboit_reveal = self._fbo_wboit_opaque = 0
            self._tex_wboit_accum = self._tex_wboit_reveal = self._tex_wboit_opaque_color = self._tex_wboit_depth = 0
            self._wboit_size = (0, 0)
            self._wboit_attached_depth = 0
            self._wboit_opaque_size = (0, 0)
            self._wboit_supported = False
            self._wboit_mrt = False
            self._prog_sphere = self._prog_bond = self._prog_flat = self._prog_poly = self._prog_vec_mesh = self._prog_iso = 0
            self._prog_bg = self._prog_bg_img = self._prog_glow = self._prog_coc = self._prog_dof = self._prog_wboit_comp = 0
            self._uniform_locs.clear()
            self._gl_ready = False

    def closeEvent(self, event: Any) -> None:
        self._hover_pending_pos = None
        self._hovered_atom_idx = None
        for tmr, slot in (
            (getattr(self, "_hover_timer", None), self._on_hover_timer),
            (getattr(self, "_wheel_settle_timer", None), self._on_wheel_settled),
            (getattr(self, "_build_click_timer", None), getattr(self, "_flush_pending_build_click", None)),
        ):
            if tmr is None:
                continue
            try:
                tmr.stop()
            except RuntimeError:
                pass
            if slot is not None:
                try:
                    tmr.timeout.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        try:
            ctx = self.context()
        except RuntimeError:
            ctx = None
        self.cleanup_gl()
        if ctx is not None and self._about_to_destroy_connected:
            try:
                ctx.aboutToBeDestroyed.disconnect(self.cleanup_gl)
            except (RuntimeError, TypeError):
                pass
            self._about_to_destroy_connected = False
        super().closeEvent(event)
