"""Fast Pillow 2D shaded renderer and publication overlay painters for ATMOS.

Pure NumPy + Python stdlib + optional Pillow (guarded so Blender's embedded Python
can import ``atmos_studio.viewport3d`` without Pillow installed).
"""

from __future__ import annotations

from functools import lru_cache
import logging
import math
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from atmos_studio.core.camera import (
    Quat,
    is_tilted_cell,
    minimum_image_vector,
    normalize_overlay_pos,
    quat_to_axes,
)
from atmos_studio.core.color_by import format_colorbar_tick
from atmos_studio.core.isosurface import (
    DEFAULT_ISO_ALPHA,
    DEFAULT_ISO_NEG_COLOR,
    DEFAULT_ISO_POS_COLOR,
    compute_two_sided_layer_alpha,
)
from atmos_studio.core.vectors import (
    compute_vector_arrows_spec,
    sample_colormap_hex,
)
from atmos_studio.elements import METAL_ELEMENTS

if TYPE_CHECKING:
    from atmos_studio.viewport3d import ViewportScene

_LOG = logging.getLogger(__name__)

try:
    from PIL import Image, ImageDraw, ImageFont

    _HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    _HAS_PIL = False

def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _hex_to_rgb01(hex_col: str) -> tuple[float, float, float]:
    s = str(hex_col).strip().lstrip("#")
    if len(s) != 6:
        return (0.75, 0.78, 0.82)
    try:
        return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
    except ValueError:
        return (0.75, 0.78, 0.82)


def _shade_hex(hex_color: str, factor: float, mix_white: float = 0.0) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    if mix_white > 0.0:
        r = int(round(r + (255 - r) * mix_white))
        g = int(round(g + (255 - g) * mix_white))
        b = int(round(b + (255 - b) * mix_white))
    r = max(0, min(255, int(round(r * factor))))
    g = max(0, min(255, int(round(g * factor))))
    b = max(0, min(255, int(round(b * factor))))
    return f"#{r:02X}{g:02X}{b:02X}"


def _shade_rgba_tuple(hex_color: str, factor: float, mix_white: float = 0.0) -> tuple[int, int, int, int]:
    r, g, b = _hex_to_rgb(_shade_hex(hex_color, factor, mix_white))
    return (r, g, b, 255)


def build_sphere_sprite(
    hex_color: str,
    roughness: float = 0.35,
    specular: float = 0.4,
    metallic: float = 0.0,
    subsurface_weight: float = 0.0,
    coat_weight: float = 0.0,
    ao_factor: float = 0.0,
    has_rim: bool = False,
    depth_shade: float = 1.0,
    size: int = 88,
) -> Any:
    """Render an anti-aliased 3D PBR-shaded sphere sprite as a ``PIL.Image`` (RGBA)."""
    lin = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    u, v = np.meshgrid(lin, lin)
    r2 = u * u + v * v
    dist = np.sqrt(r2)
    nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
    nx, ny = u, -v

    # Anti-aliased sub-pixel alpha at the silhouette edge
    alpha = np.clip((1.0 - dist) * (size * 0.5) + 0.5, 0.0, 1.0)

    r_s, g_s, b_s = _hex_to_rgb(hex_color)
    base_rgb = np.array([r_s / 255.0, g_s / 255.0, b_s / 255.0], dtype=np.float32) ** 2.2

    # Key Sun light (top-left front), Fill light (lower-right), View (0, 0, 1)
    l1 = np.array([-0.42, 0.54, 0.73], dtype=np.float32)
    l1 /= float(np.linalg.norm(l1))
    l2 = np.array([0.62, -0.35, 0.70], dtype=np.float32)
    l2 /= float(np.linalg.norm(l2))

    ndotl1_raw = nx * l1[0] + ny * l1[1] + nz * l1[2]
    ndotl2 = np.maximum(0.0, nx * l2[0] + ny * l2[1] + nz * l2[2])

    # Wrap lighting simulates subtle subsurface scattering on non-metals
    sss = float(np.clip(subsurface_weight * 1.4, 0.0, 0.45))
    diff1 = np.maximum(0.0, (ndotl1_raw + sss) / (1.0 + sss))

    # Grazing edge darkening (AO / spherical curvature) + Fresnel rim light
    ao_rim = 1.0 - float(np.clip(ao_factor, 0.0, 0.8)) * 0.45 * ((1.0 - nz) ** 1.4)
    rim_boost = (0.28 if has_rim else 0.10) * ((1.0 - nz) ** 2.8)

    ambient = 0.30 * (1.0 - 0.30 * metallic)
    diffuse_weight = 1.0 - 0.45 * metallic
    lit_factor = (ambient + diffuse_weight * (0.72 * diff1 + 0.24 * ndotl2)) * ao_rim * depth_shade

    # Blinn-Phong specular highlight
    h_vec = l1 + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    h_vec /= float(np.linalg.norm(h_vec))
    ndoth = np.maximum(0.0, nx * h_vec[0] + ny * h_vec[1] + nz * h_vec[2])
    shininess = max(8.0, 220.0 * ((1.0 - float(np.clip(roughness, 0.05, 0.95))) ** 2))
    spec = (ndoth ** shininess) * float(specular) * (0.70 + 0.60 * metallic)

    if coat_weight > 0.0:
        spec = spec + (ndoth ** 95.0) * float(coat_weight) * 0.38

    spec_tint = (1.0 - metallic) * np.array([1.0, 1.0, 1.0], dtype=np.float32) + metallic * np.clip(
        base_rgb * 1.35, 0.0, 1.0
    )

    rgb_lin = (
        base_rgb[None, None, :] * lit_factor[:, :, None]
        + spec_tint[None, None, :] * spec[:, :, None]
        + (0.7 * base_rgb + 0.3)[None, None, :] * rim_boost[:, :, None] * depth_shade
    )
    rgb_lin = rgb_lin / (1.0 + 0.12 * rgb_lin)
    rgb_srgb = np.clip(np.power(np.clip(rgb_lin, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0.0, 255.0).astype(np.uint8)
    alpha_u8 = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
    rgba = np.dstack((rgb_srgb, alpha_u8))
    return Image.fromarray(rgba, mode="RGBA")


def _needs_light_outline(symbol: str, hex_color: str) -> bool:
    r, g, b = _hex_to_rgb(hex_color)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return symbol in ("H", "S") or luminance > 205.0


def _needs_dark_rim_outline(hex_color: str) -> bool:
    r, g, b = _hex_to_rgb(hex_color)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return luminance < 75.0


@lru_cache(maxsize=32)
def _load_overlay_font(px_size: int) -> Any:
    """Load a crisp sans-serif bold font for axes and atom labels."""
    if not _HAS_PIL:
        return None
    sz = max(8, int(px_size))
    for candidate in (
        "segoeuib.ttf",
        "arialbd.ttf",
        "DejaVuSans-Bold.ttf",
        "LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "segoeui.ttf",
        "arial.ttf",
        "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, sz)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=sz)
    except TypeError:
        return ImageFont.load_default()


def _overlay_scale(fw: int, fh: int) -> float:
    """Return proportional pixel scale relative to a 720p reference frame (uncapped above 1x)."""
    return max(0.75, min(fw, fh) / 720.0)


def render_reference_axes_overlay(
    target_img: Any,
    quat: Quat,
    axes_pos: tuple[float, float] = (0.12, 0.86),
    show_labels: bool = True,
    dark_backdrop: bool = True,
    arm_px: float | None = None,
    cell_vecs: Any = None,
    show_disc: bool = False,
) -> tuple[float, float, float]:
    """Draw a 3D depth-sorted Reference Axes (x,y,z or tilted a,b,c) gizmo onto ``target_img``."""
    tw, th = target_img.size
    u = max(0.05, min(0.95, float(axes_pos[0])))
    v = max(0.05, min(0.95, float(axes_pos[1])))

    arm_len = float(arm_px) if arm_px is not None else max(22.0, min(tw, th) * 0.060)
    if not _HAS_PIL:
        return u * tw, v * th, max(34.0, arm_len * 1.15)

    ss = 1
    box_half = int(math.ceil(arm_len * 1.48))
    cx = max(float(box_half), min(float(tw - box_half), u * tw)) if tw > box_half * 2 else (u * tw)
    cy = max(float(box_half), min(float(th - box_half), v * th)) if th > box_half * 2 else (v * th)
    size_ss = box_half * 2 * ss
    badge = Image.new("RGBA", (size_ss, size_ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge, "RGBA")
    oc = box_half * ss

    disc_r = arm_len * 1.22 * ss
    if dark_backdrop:
        disc_fill = (18, 22, 28, 155)
        disc_edge = (94, 108, 128, 165)
        hub_fill = (226, 232, 240, 245)
        stroke_col = (15, 18, 24, 235)
    else:
        disc_fill = (244, 246, 250, 175)
        disc_edge = (148, 163, 184, 185)
        hub_fill = (71, 85, 105, 245)
        stroke_col = (15, 23, 42, 220)

    if show_disc:
        draw.ellipse(
            (oc - disc_r, oc - disc_r, oc + disc_r, oc + disc_r),
            fill=disc_fill,
            outline=disc_edge,
            width=max(1, int(round(arm_len / 36.0))),
        )

    right, up, back = quat_to_axes(quat)
    if dark_backdrop:
        rgb_a, t_a = (239, 68, 68), (252, 165, 165)
        rgb_b, t_b = (34, 197, 94), (134, 239, 172)
        rgb_c, t_c = (59, 130, 246), (147, 197, 253)
        lbl_stroke_col = (15, 18, 24, 235)
    else:
        # High-contrast academic ink on light / transparent backdrops (>= 4.5:1)
        rgb_a, t_a = (185, 28, 28), (17, 24, 39)
        rgb_b, t_b = (21, 128, 61), (17, 24, 39)
        rgb_c, t_c = (29, 78, 216), (17, 24, 39)
        lbl_stroke_col = (248, 250, 252, 235)

    if cell_vecs is not None and is_tilted_cell(cell_vecs):
        cv = np.asarray(cell_vecs, dtype=np.float64).reshape(3, 3)
        basis_defs = (
            ("a", cv[0] / max(1e-8, float(np.linalg.norm(cv[0]))), rgb_a, t_a),
            ("b", cv[1] / max(1e-8, float(np.linalg.norm(cv[1]))), rgb_b, t_b),
            ("c", cv[2] / max(1e-8, float(np.linalg.norm(cv[2]))), rgb_c, t_c),
        )
    else:
        basis_defs = (
            ("x", np.array([1.0, 0.0, 0.0]), rgb_a, t_a),
            ("y", np.array([0.0, 1.0, 0.0]), rgb_b, t_b),
            ("z", np.array([0.0, 0.0, 1.0]), rgb_c, t_c),
        )
    projected = []
    for lbl, vec, rgb, text_rgb in basis_defs:
        dx = float(np.dot(vec, right))
        dy = -float(np.dot(vec, up))
        dz = float(np.dot(vec, back))
        projected.append((dz, lbl, dx, dy, rgb, text_rgb))
    projected.sort(key=lambda item: item[0])

    len_ss = arm_len * ss
    shaft_w = max(2, int(round(arm_len * 0.125 * ss)))
    head_half_w = max(3.5, arm_len * 0.145 * ss)
    label_font = _load_overlay_font(max(11, int(round(arm_len * 0.36 * ss)))) if show_labels else None

    for dz, lbl, dx, dy, rgb, text_rgb in projected:
        depth_bright = 0.72 + 0.28 * ((dz + 1.0) * 0.5)
        col = tuple(max(0, min(255, int(round(c * depth_bright)))) for c in rgb) + (245,)
        plen = math.hypot(dx, dy)
        tip_x = oc + dx * len_ss
        tip_y = oc + dy * len_ss

        if plen > 0.08:
            ux, uy = dx / plen, dy / plen
            px, py = -uy, ux
            shaft_frac = 0.74
            sx = oc + dx * len_ss * shaft_frac
            sy = oc + dy * len_ss * shaft_frac
            draw.line((oc, oc, sx, sy), fill=col, width=shaft_w)

            base_x = oc + dx * len_ss * 0.70
            base_y = oc + dy * len_ss * 0.70
            draw.polygon(
                [
                    (tip_x, tip_y),
                    (base_x + px * head_half_w, base_y + py * head_half_w),
                    (base_x - px * head_half_w, base_y - py * head_half_w),
                ],
                fill=col,
            )
            lbl_x = oc + dx * (len_ss + arm_len * 0.24 * ss)
            lbl_y = oc + dy * (len_ss + arm_len * 0.24 * ss)
        else:
            r_end = shaft_w * 0.85
            draw.ellipse((tip_x - r_end, tip_y - r_end, tip_x + r_end, tip_y + r_end), fill=col)
            lbl_x = oc + (arm_len * 0.24 * ss)
            lbl_y = oc - (arm_len * 0.24 * ss)

        if show_labels and label_font is not None:
            bbox = draw.textbbox((0, 0), lbl, font=label_font)
            tw_txt = bbox[2] - bbox[0]
            th_txt = bbox[3] - bbox[1]
            tx = lbl_x - tw_txt * 0.5 - bbox[0]
            ty = lbl_y - th_txt * 0.5 - bbox[1]
            if not dark_backdrop and not show_disc:
                pad_l = max(2.0, arm_len * 0.08)
                draw.rounded_rectangle(
                    (
                        lbl_x - tw_txt * 0.5 - pad_l,
                        lbl_y - th_txt * 0.5 - pad_l * 0.7,
                        lbl_x + tw_txt * 0.5 + pad_l,
                        lbl_y + th_txt * 0.5 + pad_l * 0.7,
                    ),
                    radius=max(3, int(round(pad_l * 1.1))),
                    fill=(248, 250, 252, 224),
                )
            draw.text(
                (tx, ty),
                lbl,
                font=label_font,
                fill=text_rgb + (255,),
                stroke_width=1,
                stroke_fill=lbl_stroke_col,
            )

    hub_r = max(2.5, arm_len * 0.11 * ss)
    draw.ellipse((oc - hub_r, oc - hub_r, oc + hub_r, oc + hub_r), fill=hub_fill, outline=stroke_col, width=1)

    _blit_rgba(target_img, badge, int(round(cx - box_half)), int(round(cy - box_half)))
    return cx, cy, max(36.0, arm_len * 1.25)


def _apply_thin_outline(
    sprite: Any,
    outline_rgb: tuple[int, int, int] = (115, 120, 130),
    strength: float = 0.65,
) -> Any:
    """Apply a very thin subtle outer outline so white/H spheres stay crisp on light backgrounds."""
    w, h = sprite.size
    if w < 6 or h < 6:
        return sprite
    arr = np.array(sprite, dtype=np.float32)
    coords = np.arange(w, dtype=np.float32) - (w - 1) * 0.5
    u, v = np.meshgrid(coords, coords)
    dist_px = np.sqrt(u * u + v * v)
    r_px = w * 0.5
    ring = np.clip(1.0 - np.abs(dist_px - (r_px - 0.9)) / 0.9, 0.0, 1.0)
    visible = arr[:, :, 3] > 20.0
    blend = (ring * strength * visible)[:, :, None]
    if not np.any(blend):
        return sprite
    target = np.array(outline_rgb, dtype=np.float32).reshape(1, 1, 3)
    arr[:, :, :3] = arr[:, :, :3] * (1.0 - blend) + target * blend
    return Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGBA")


def atom_label(idx: int, symbol: str) -> str:
    """Return 1-based indexed atom label shared between viewport and atom list."""
    return f"{symbol}{idx + 1}"


def _blit_rgba(canvas: Any, sprite: Any, x0: int, y0: int, alpha_scale: float = 1.0) -> None:
    """Composite ``sprite`` onto ``canvas`` at ``(x0, y0)`` clipping to canvas bounds."""
    cw, ch = canvas.size
    sw, sh = sprite.size
    if x0 >= cw or y0 >= ch or x0 + sw <= 0 or y0 + sh <= 0 or alpha_scale <= 0.01:
        return
    if alpha_scale < 0.995:
        s_copy = sprite.copy()
        a_band = s_copy.getchannel("A").point(lambda v, f=float(alpha_scale): int(round(v * f)))
        s_copy.putalpha(a_band)
        sprite = s_copy
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    sx1 = min(sw, cw - x0)
    sy1 = min(sh, ch - y0)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    if sx0 == 0 and sy0 == 0 and sx1 == sw and sy1 == sh:
        canvas.alpha_composite(sprite, dest=(dx0, dy0))
    else:
        canvas.alpha_composite(sprite.crop((sx0, sy0, sx1, sy1)), dest=(dx0, dy0))


def _interactive_lod_scale(n_atoms: int) -> float:
    """Return an adaptive viewport render scale during interactive drag/zoom."""
    if n_atoms >= 800:
        return 0.50
    if n_atoms >= 200:
        return 0.62
    return 0.75


def render_atom_labels_and_selection_overlay(
    target_img: Any,
    vp: ViewportScene,
    res_w: int,
    res_h: int,
    draw_labels: bool = True,
    draw_selection: bool = True,
) -> None:
    """Composite indexed atom labels (importance-decluttered) and selection rings onto a preview image."""
    if not _HAS_PIL or len(vp.positions) == 0 or (not draw_labels and not draw_selection):
        return
    fw, fh = target_img.size
    ax, ay, az, valid_mask, ppa_val = vp._project_atoms_px(float(fw), float(fh), int(res_w), int(res_h))
    ppa_arr = (
        np.full(len(vp.positions), float(ppa_val), dtype=np.float64)
        if np.ndim(ppa_val) == 0
        else np.asarray(ppa_val, dtype=np.float64)
    )

    draw = ImageDraw.Draw(target_img, "RGBA")
    alphas_vp = getattr(vp, "atom_alphas", None)
    has_alphas = alphas_vp is not None and len(alphas_vp) == len(vp.positions)
    if draw_selection and vp.selected_atoms:
        for idx in sorted(range(len(vp.positions)), key=lambda i: float(az[i])):
            if idx not in vp.selected_atoms or not bool(valid_mask[idx]):
                continue
            if has_alphas and float(alphas_vp[idx]) <= 0.01:
                continue
            sx = float(ax[idx])
            sy = float(ay[idx])
            diam_px = max(2, int(round(2.0 * float(vp.radii[idx]) * float(ppa_arr[idx]))))
            if diam_px >= 6:
                r_ring = diam_px * 0.5 + max(1.5, min(fw, fh) / 480.0)
                draw.ellipse(
                    (sx - r_ring, sy - r_ring, sx + r_ring, sy + r_ring),
                    outline=(45, 212, 191, 240),
                    width=max(2, int(round(diam_px * 0.08))),
                )

    if draw_labels:
        sl_list = getattr(vp, "site_labels", [])
        n_pos = len(vp.positions)
        s = _overlay_scale(fw, fh)
        pad_m = 2.0 * s
        # Prioritize selected atoms, non-metals / named sites, then foreground atoms
        priority_order = sorted(
            (i for i in range(n_pos) if bool(valid_mask[i]) and not (has_alphas and float(alphas_vp[i]) <= 0.01)),
            key=lambda i: (
                1 if i in vp.selected_atoms else 0,
                1 if ((i < len(sl_list) and bool(sl_list[i])) or str(vp.symbols[i]) not in METAL_ELEMENTS) else 0,
                float(az[i]),
            ),
            reverse=True,
        )
        placed_boxes: list[tuple[float, float, float, float]] = []
        for idx in priority_order:
            sx = float(ax[idx])
            sy = float(ay[idx])
            diam_px = max(2, int(round(2.0 * float(vp.radii[idx]) * float(ppa_arr[idx]))))
            if diam_px < 10:
                continue
            lbl = atom_label(idx, vp.symbols[idx])
            px_font = max(9, int(round(diam_px * (0.31 if len(lbl) >= 3 else 0.36))))
            lfont = _load_overlay_font(px_font)
            if lfont is None:
                continue
            bbox = draw.textbbox((0, 0), lbl, font=lfont)
            tw_l = bbox[2] - bbox[0]
            th_l = bbox[3] - bbox[1]
            x0_b = sx - tw_l * 0.5
            y0_b = sy - th_l * 0.5
            x1_b = x0_b + tw_l
            y1_b = y0_b + th_l
            if any(not (x1_b + pad_m < bx0 or x0_b - pad_m > bx1 or y1_b + pad_m < by0 or y0_b - pad_m > by1) for bx0, by0, bx1, by1 in placed_boxes):
                continue
            placed_boxes.append((x0_b, y0_b, x1_b, y1_b))
            ar, ag, ab = _hex_to_rgb(vp.colors[idx])
            alum = 0.299 * ar + 0.587 * ag + 0.114 * ab
            tfill = (15, 23, 42, 245) if alum > 155.0 else (248, 250, 252, 245)
            tstroke = (248, 250, 252, 210) if alum > 155.0 else (15, 23, 42, 225)
            sw_lbl = max(1, int(round(px_font / 14.0)))
            draw.text(
                (x0_b - bbox[0], y0_b - bbox[1]),
                lbl,
                font=lfont,
                fill=tfill,
                stroke_width=sw_lbl,
                stroke_fill=tstroke,
            )


def _make_legend_orb_patch(diameter_px: int, rgb: tuple[int, int, int], dark_backdrop: bool) -> Any:
    """Create a smooth anti-aliased matte/soft-satin circular ``PIL.Image`` swatch."""
    n = max(12, int(diameter_px))
    coords = np.linspace(-1.08, 1.08, n, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    inside = np.clip((1.0 - rr) * (n * 0.48) + 0.5, 0.0, 1.0)
    nz = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, rr) ** 2))
    # Subtle soft-satin upper-left illumination (no harsh glossy hotspot)
    lx, ly, lz = -0.35, -0.45, 0.822
    ndotl = np.maximum(0.0, xx * lx + yy * ly + nz * lz)
    diffuse = 0.86 + 0.16 * ndotl
    base = np.array(rgb, dtype=np.float32).reshape(1, 1, 3)
    shaded = np.clip(base * diffuse[:, :, None], 0.0, 255.0)
    rim = np.exp(-((rr - 0.95) ** 2) / 0.006) * (0.14 if dark_backdrop else 0.12)
    rim_target = 235.0 if dark_backdrop else 30.0
    shaded = np.clip(shaded * (1.0 - rim[:, :, None]) + rim_target * rim[:, :, None], 0.0, 255.0)
    rgba = np.zeros((n, n, 4), dtype=np.uint8)
    rgba[:, :, :3] = shaded.astype(np.uint8)
    rgba[:, :, 3] = np.clip(inside * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def collect_legend_entries(vp: ViewportScene, max_items: int = 10) -> list[tuple[str, str, int]]:
    """Return ``[(label, color_hex, count), ...]`` for visible atoms, collapsing sequential site IDs."""
    if not getattr(vp, "symbols", None):
        return []
    sl_list = getattr(vp, "site_labels", None)
    if sl_list is None:
        sl_list = []
    alphas = getattr(vp, "atom_alphas", None)
    if alphas is None:
        alphas = []
    colors = getattr(vp, "colors", None)
    if colors is None:
        colors = []
    visible_indices: list[int] = [
        i for i in range(len(vp.symbols)) if not (i < len(alphas) and float(alphas[i]) <= 0.01)
    ]
    if not visible_indices:
        return []

    elem_colors: dict[str, set[str]] = {}
    unique_sites: set[str] = set()
    for i in visible_indices:
        sym = str(vp.symbols[i])
        col = str(colors[i]) if i < len(colors) else "#94A3B8"
        elem_colors.setdefault(sym, set()).add(col.upper())
        if i < len(sl_list):
            sl = str(sl_list[i] or "").strip()
            if sl:
                unique_sites.add(sl)

    has_multi_color_element = any(len(cset) >= 2 for cset in elem_colors.values())
    use_sites = bool(unique_sites) and (
        has_multi_color_element or (len(unique_sites) <= 10 and len(unique_sites) < len(visible_indices))
    )

    named = getattr(vp, "legend_labels", None) or []
    entries: dict[str, tuple[str, int]] = {}
    for i in visible_indices:
        sym = str(vp.symbols[i])
        sl = str(sl_list[i] or "").strip() if (use_sites and i < len(sl_list)) else ""
        lbl = (named[i] if i < len(named) else "") or sl or sym
        col = str(colors[i]) if i < len(colors) else "#94A3B8"
        if lbl not in entries:
            entries[lbl] = (col, 1)
        else:
            entries[lbl] = (entries[lbl][0], entries[lbl][1] + 1)
    return [(lbl, col, cnt) for lbl, (col, cnt) in list(entries.items())[: max(1, int(max_items))]]


def render_legend_overlay(
    target_img: Any,
    vp: ViewportScene,
    res_w: int,
    res_h: int,
    dark_backdrop: bool = True,
    legend_pos: tuple[float, float] | None = None,
) -> None:
    """Composite a translucent frosted-glass legend with 3D sphere orbs onto ``target_img``."""
    if not _HAS_PIL or target_img is None or len(vp.symbols) == 0:
        return
    entries = [(lbl, col) for lbl, col, _cnt in collect_legend_entries(vp, max_items=10)]
    if not entries:
        return

    fw, fh = target_img.size
    s = _overlay_scale(fw, fh)
    font_px = max(11, int(round(min(fw, fh) * 0.023)))
    font = _load_overlay_font(font_px)
    if font is None:
        return

    overlay = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    swatch_d = max(12.0, font_px * 0.92)
    row_h = max(font_px + 6.0 * s, swatch_d + 5.0 * s)
    inner_x = 12.0 * s
    inner_y = 9.0 * s
    max_tw = max((draw.textbbox((0, 0), lbl, font=font)[2] for lbl, _ in entries), default=24)
    card_w = inner_x * 2.0 + swatch_d + 9.0 * s + max_tw
    card_h = inner_y * 2.0 + row_h * len(entries)
    pos_uv = legend_pos if legend_pos is not None else getattr(vp, "legend_pos", (0.03, 0.03))
    u = max(0.0, min(1.0, float(pos_uv[0]))) if isinstance(pos_uv, (tuple, list)) and len(pos_uv) == 2 else 0.03
    v = max(0.0, min(1.0, float(pos_uv[1]))) if isinstance(pos_uv, (tuple, list)) and len(pos_uv) == 2 else 0.03
    pad_min = max(6.0, min(fw, fh) * 0.015)
    bx0 = max(pad_min, min(max(pad_min, fw - card_w - pad_min), u * fw))
    by0 = max(pad_min, min(max(pad_min, fh - card_h - pad_min), v * fh))
    bx1, by1 = bx0 + card_w, by0 + card_h
    rad = max(8, int(round(9.0 * s)))

    # Soft ambient drop shadow beneath glass card
    sh_off = max(2, int(round(2.5 * s)))
    draw.rounded_rectangle(
        (bx0 + max(1.0, s * 0.8), by0 + sh_off, bx1 + max(1.0, s * 0.8), by1 + sh_off),
        radius=rad,
        fill=(0, 0, 0, 52 if dark_backdrop else 28),
    )

    # Translucent frosted-glass backdrop (>= 4.5:1 dark ink on light pill for light/transparent BG)
    bg_col = (15, 23, 42, 168) if dark_backdrop else (248, 250, 252, 224)
    fg_col = (248, 250, 252, 245) if dark_backdrop else (17, 24, 39, 255)
    border_col = (148, 163, 184, 84) if dark_backdrop else (100, 116, 139, 160)
    draw.rounded_rectangle(
        (bx0, by0, bx1, by1),
        radius=rad,
        fill=bg_col,
        outline=border_col,
        width=max(1, int(round(s))),
    )

    sw_px = max(12, int(round(swatch_d)))
    for k, (lbl, hex_c) in enumerate(entries):
        ry = by0 + inner_y + k * row_h + (row_h - sw_px) * 0.5
        sx0 = bx0 + inner_x
        orb = _make_legend_orb_patch(sw_px, _hex_to_rgb(hex_c), dark_backdrop=dark_backdrop)
        overlay.alpha_composite(orb, (int(round(sx0)), int(round(ry))))
        tb = draw.textbbox((0, 0), lbl, font=font)
        tx = sx0 + swatch_d + 9.0 * s - tb[0]
        ty = by0 + inner_y + k * row_h + (row_h - (tb[3] - tb[1])) * 0.5 - tb[1]
        draw.text((tx, ty), lbl, font=font, fill=fg_col)

    composed = Image.alpha_composite(target_img.convert("RGBA"), overlay)
    target_img.paste(composed if target_img.mode == "RGBA" else composed.convert(target_img.mode))


def choose_scale_bar_angstrom(
    ortho_scale: float,
    target_fraction: float = 0.20,
    max_angstrom: float | None = None,
) -> float:
    """Choose a clean physical length in Angstroms spanning roughly ``target_fraction`` of frame."""
    candidates = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
    if max_angstrom is not None:
        fitting = [c for c in candidates if c <= float(max_angstrom) + 1e-9]
        candidates = tuple(fitting) if fitting else (candidates[0],)
    desired = max(0.5, float(ortho_scale) * float(target_fraction))
    if max_angstrom is not None:
        desired = min(desired, float(max_angstrom))
    return min(candidates, key=lambda c: abs(c - desired))


def render_scale_bar_overlay(
    target_img: Any,
    ortho_scale: float | ViewportScene,
    res_w: int,
    res_h: int,
    dark_backdrop: bool = True,
    *,
    sensor_fit: str = "AUTO",
    vp: ViewportScene | None = None,
    px_per_a: float | None = None,
    transparent_bg: bool = False,
) -> float:
    """Composite a physical scale bar onto ``target_img`` in-place and return bar length (Å)."""
    if not isinstance(ortho_scale, (int, float)) and hasattr(ortho_scale, "ortho_scale"):
        if vp is None:
            vp = ortho_scale
        eff_ortho = float(vp.ortho_scale)
    else:
        eff_ortho = float(ortho_scale)
    if not _HAS_PIL or target_img is None:
        return choose_scale_bar_angstrom(eff_ortho)
    fw, fh = target_img.size
    if px_per_a is not None:
        eff_ppa = float(px_per_a)
        eff_span_a = float(fw) / max(1e-6, eff_ppa)
    elif vp is not None:
        eff_ppa = vp.ortho_px_per_a(float(fw), float(fh), int(res_w), int(res_h))
        is_vert = vp._is_vertical_sensor_fit(float(max(1, int(res_w))), float(max(1, int(res_h))))
        eff_span_a = (float(fh) if is_vert else float(fw)) / max(1e-6, eff_ppa)
    else:
        sfit = str(sensor_fit or "AUTO").upper()
        if sfit == "VERTICAL":
            is_vert = True
        elif sfit == "HORIZONTAL":
            is_vert = False
        else:
            is_vert = int(res_w) < int(res_h)
        span = float(fh) if is_vert else float(fw)
        eff_ppa = span / max(1e-3, eff_ortho)
        eff_span_a = eff_ortho
    max_bar_a = (fw * 0.45) / max(1e-6, eff_ppa)
    bar_a = choose_scale_bar_angstrom(eff_span_a, max_angstrom=max_bar_a)
    bar_px = max(8.0, bar_a * eff_ppa)

    s = _overlay_scale(fw, fh)
    draw = ImageDraw.Draw(target_img, "RGBA")
    pad_x = max(14, int(round(min(fw, fh) * 0.03)))
    pad_y = max(14, int(round(min(fw, fh) * 0.03)))
    font_px = max(11, int(round(min(fw, fh) * 0.025)))
    font = _load_overlay_font(font_px)
    label = f"{bar_a:g} Å"
    tw, th = (len(label) * font_px * 0.6, font_px)
    if font is not None:
        tb = draw.textbbox((0, 0), label, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]

    box_w = max(bar_px + 8.0 * s, tw + 8.0 * s)
    box_h = th + 12.0 * s
    bx1 = fw - pad_x
    by1 = fh - pad_y
    bx0 = bx1 - box_w
    by0 = by1 - box_h

    use_light_ink = (not dark_backdrop) or bool(transparent_bg)
    fg_col = (17, 24, 39, 255) if use_light_ink else (241, 245, 249, 245)
    halo_col = (248, 250, 252, 225) if use_light_ink else (15, 23, 42, 210)

    lx0 = 0.5 * (bx0 + bx1) - bar_px * 0.5
    lx1 = 0.5 * (bx0 + bx1) + bar_px * 0.5
    ly = by1 - 4.0 * s
    lw = max(1, int(round(1.6 * s)))
    tick_up = 4.0 * s
    tick_dn = 2.5 * s
    draw.line((lx0, ly, lx1, ly), fill=halo_col, width=lw + 2)
    draw.line((lx0, ly, lx1, ly), fill=fg_col, width=lw)
    draw.line((lx0, ly - tick_up, lx0, ly + tick_dn), fill=fg_col, width=lw)
    draw.line((lx1, ly - tick_up, lx1, ly + tick_dn), fill=fg_col, width=lw)

    if font is not None:
        tb = draw.textbbox((0, 0), label, font=font)
        tx = 0.5 * (bx0 + bx1) - (tb[2] - tb[0]) * 0.5 - tb[0]
        ty = by0 + 1.0 * s - tb[1]
        draw.text((tx, ty), label, font=font, fill=fg_col, stroke_width=1, stroke_fill=halo_col)
    return bar_a


def _draw_dashed_segment(
    draw: Any,
    p0: tuple[float, float],
    p1: tuple[float, float],
    fill: tuple[int, int, int, int],
    width: int = 2,
    dash_px: float = 7.0,
    gap_px: float = 5.0,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dx = x1 - x0
    dy = y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 2.0:
        return
    ux, uy = dx / dist, dy / dist
    cur = 0.0
    step = dash_px + gap_px
    while cur < dist:
        end = min(dist, cur + dash_px)
        draw.line(
            (x0 + ux * cur, y0 + uy * cur, x0 + ux * end, y0 + uy * end),
            fill=fill,
            width=width,
        )
        cur += step


def render_measurement_callout_overlay(
    target_img: Any,
    vp: ViewportScene,
    selected_order: list[int],
    res_w: int,
    res_h: int,
    dark_backdrop: bool = True,
) -> None:
    """Draw 2D dashed callout lines and a compact measurement badge for 2-4 ordered atoms."""
    if not _HAS_PIL or target_img is None or len(vp.positions) == 0:
        return
    n = len(vp.positions)
    order: list[int] = []
    seen: set[int] = set()
    for idx in selected_order:
        if 0 <= idx < n and idx not in seen:
            seen.add(idx)
            order.append(idx)
    if len(order) not in (2, 3, 4):
        return

    fw, fh = target_img.size
    pts2d: list[tuple[float, float]] = []

    pos = vp.positions
    cell_v = vp.cell_vecs if getattr(vp, "has_cell", False) else None
    pbc_v = getattr(vp, "pbc", None)
    if len(order) == 2:
        p0 = pos[order[0]]
        dv = minimum_image_vector(p0, pos[order[1]], cell_v, pbc_v)
        dist = float(np.linalg.norm(dv))
        badge = f"{dist:.2f} Å"
        pts3d = [p0, p0 + dv]
    elif len(order) == 3:
        p1 = pos[order[1]]
        v1 = minimum_image_vector(p1, pos[order[0]], cell_v, pbc_v)
        v2 = minimum_image_vector(p1, pos[order[2]], cell_v, pbc_v)
        d1, d2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if d1 < 1e-9 or d2 < 1e-9:
            return
        cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (d1 * d2))))
        badge = f"{math.degrees(math.acos(cos_a)):.1f}°"
        pts3d = [p1 + v1, p1, p1 + v2]
    else:
        p0, p1, p2, p3 = pos[order[0]], pos[order[1]], pos[order[2]], pos[order[3]]
        b0 = minimum_image_vector(p1, p0, cell_v, pbc_v)
        b1 = minimum_image_vector(p1, p2, cell_v, pbc_v)
        b2 = minimum_image_vector(p2, p3, cell_v, pbc_v)
        b1_n = float(np.linalg.norm(b1))
        if b1_n < 1e-9:
            return
        b1_u = b1 / b1_n
        v = b0 - np.dot(b0, b1_u) * b1_u
        w = b2 - np.dot(b2, b1_u) * b1_u
        if float(np.linalg.norm(v)) < 1e-9 or float(np.linalg.norm(w)) < 1e-9:
            return
        dih = math.degrees(math.atan2(float(np.dot(np.cross(b1_u, v), w)), float(np.dot(v, w))))
        badge = f"φ {dih:.1f}°"
        pts3d = [p1 + b0, p1, p1 + b1, p1 + b1 + b2]

    for pt3 in pts3d:
        proj = vp.project_point_px(pt3, float(fw), float(fh), int(res_w), int(res_h))
        if proj is None:
            return
        pts2d.append((float(proj[0]), float(proj[1])))

    if len(order) == 2:
        anchor = ((pts2d[0][0] + pts2d[1][0]) * 0.5, (pts2d[0][1] + pts2d[1][1]) * 0.5)
    elif len(order) == 3:
        mid_arms = ((pts2d[0][0] + pts2d[2][0]) * 0.5, (pts2d[0][1] + pts2d[2][1]) * 0.5)
        anchor = (pts2d[1][0] + (mid_arms[0] - pts2d[1][0]) * 0.35, pts2d[1][1] + (mid_arms[1] - pts2d[1][1]) * 0.35)
    else:
        anchor = ((pts2d[1][0] + pts2d[2][0]) * 0.5, (pts2d[1][1] + pts2d[2][1]) * 0.5)

    draw = ImageDraw.Draw(target_img, "RGBA")
    line_col = (45, 212, 191, 240) if dark_backdrop else (15, 118, 110, 245)
    for k in range(len(pts2d) - 1):
        _draw_dashed_segment(draw, pts2d[k], pts2d[k + 1], fill=line_col, width=2)

    font_px = max(11, min(16, int(round(min(fw, fh) * 0.024))))
    font = _load_overlay_font(font_px)
    if font is None:
        return
    tb = draw.textbbox((0, 0), badge, font=font)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    pad_x, pad_y = 7.0, 4.0
    bx0 = max(6.0, min(fw - tw - 2 * pad_x - 6.0, anchor[0] - (tw * 0.5 + pad_x)))
    by0 = max(6.0, min(fh - th - 2 * pad_y - 6.0, anchor[1] - (th * 0.5 + pad_y)))
    pill_fill = (15, 23, 42, 225) if dark_backdrop else (248, 250, 252, 232)
    pill_outline = (45, 212, 191, 245) if dark_backdrop else (15, 118, 110, 235)
    pill_fg = (248, 250, 252, 255) if dark_backdrop else (17, 24, 39, 255)
    draw.rounded_rectangle(
        (bx0, by0, bx0 + tw + 2 * pad_x, by0 + th + 2 * pad_y),
        radius=6,
        fill=pill_fill,
        outline=pill_outline,
        width=1,
    )
    draw.text((bx0 + pad_x - tb[0], by0 + pad_y - tb[1]), badge, font=font, fill=pill_fg)


def _parse_offset_frac(item: dict[str, Any]) -> list[float] | None:
    raw = item.get("offset_frac")
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        try:
            ox = max(-0.48, min(0.48, float(raw[0])))
            oy = max(-0.48, min(0.48, float(raw[1])))
            if abs(ox) > 1e-5 or abs(oy) > 1e-5:
                return [round(ox, 5), round(oy, 5)]
        except (TypeError, ValueError) as exc:
            _LOG.debug("Ignoring invalid offset_frac %r: %s", raw, exc)
    return None


def normalize_annotations_list(raw_list: Any, num_atoms: int) -> list[dict[str, Any]]:
    """Validate and normalize declarative geometry and caption annotation specifications."""
    if not isinstance(raw_list, list) or num_atoms <= 0:
        return []
    _caption_pos = {"auto", "top-right", "top-left", "bottom-right", "bottom-left", "top", "bottom"}
    out: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        raw_idx = item.get("indices")
        if not isinstance(raw_idx, (list, tuple)):
            continue
        indices: list[int] = []
        valid = True
        for x in raw_idx:
            try:
                ix = int(x)
            except (ValueError, TypeError):
                valid = False
                break
            if not (0 <= ix < num_atoms):
                valid = False
                break
            indices.append(ix)
        if not valid or not indices:
            continue
        kind = str(item.get("kind") or item.get("type") or "").strip().lower()
        if kind in ("note", "callout"):
            kind = "caption"
        has_text = bool(str(item.get("text") or item.get("label") or "").strip())
        if not kind:
            if len(indices) == 1 and has_text:
                kind = "caption"
            elif item.get("text") and has_text:
                kind = "caption"
            else:
                kind = {2: "distance", 3: "angle", 4: "dihedral"}.get(len(indices), "")
        off_frac = _parse_offset_frac(item)
        if kind == "caption":
            txt = str(item.get("text") or item.get("label") or "").strip()
            if not txt:
                continue
            pos_v = str(item.get("pos") or item.get("side") or "auto").strip().lower().replace("_", "-")
            clean = {
                "kind": "caption",
                "indices": indices,
                "text": txt,
                "label": txt,
                "pos": pos_v if pos_v in _caption_pos else "auto",
            }
            if str(item.get("color") or "").strip():
                clean["color"] = str(item["color"]).strip()
            if off_frac is not None:
                clean["offset_frac"] = off_frac
            out.append(clean)
            continue
        if kind in ("distance", "tilt") and len(indices) != 2:
            continue
        if kind == "angle" and len(indices) != 3:
            continue
        if kind == "dihedral" and len(indices) != 4:
            continue
        if kind not in ("distance", "angle", "tilt", "dihedral"):
            continue
        clean = {"kind": kind, "indices": indices}
        if kind == "tilt":
            axis_v = str(item.get("axis", "z") or "z").strip().lower()
            clean["axis"] = axis_v if axis_v in ("z", "-z", "x", "y", "c") else "z"
        if str(item.get("label") or "").strip():
            clean["label"] = str(item["label"]).strip()
        if str(item.get("color") or "").strip():
            clean["color"] = str(item["color"]).strip()
        if off_frac is not None:
            clean["offset_frac"] = off_frac
        out.append(clean)
    return out


def compute_annotation_visual(
    ann: dict[str, Any],
    vp: ViewportScene,
    cx0: float,
    cy0: float,
    px_per_a: float,
    right: np.ndarray,
    up: np.ndarray,
    px_scale: float = 1.0,
    fw: float | None = None,
    fh: float | None = None,
    res_w: int | None = None,
    res_h: int | None = None,
) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], tuple[float, float], str, str] | None:
    """Compute 2D screen-space dashed segments, pill anchor, badge text, and accent color for one annotation."""
    pos = vp.positions
    n = len(pos)
    if n == 0:
        return None
    indices = [int(i) for i in ann.get("indices", []) if 0 <= int(i) < n]
    kind = str(ann.get("kind") or "").strip().lower()
    if kind == "caption":
        if not indices:
            return None
    elif kind in ("distance", "tilt") and len(indices) != 2:
        return None
    elif kind == "angle" and len(indices) != 3:
        return None
    elif kind == "dihedral" and len(indices) != 4:
        return None

    has_explicit_frame = fw is not None and fh is not None
    eff_fw = float(fw) if fw is not None else max(1.0, cx0 * 2.0)
    eff_fh = float(fh) if fh is not None else max(1.0, cy0 * 2.0)
    eff_rw = int(res_w) if res_w is not None else max(1, int(round(eff_fw)))
    eff_rh = int(res_h) if res_h is not None else max(1, int(round(eff_fh)))
    ox = float(cx0) - eff_fw * 0.5
    oy = float(cy0) - eff_fh * 0.5

    def _proj(pt3: np.ndarray) -> tuple[float, float]:
        if has_explicit_frame:
            pr = vp.project_point_px(pt3, eff_fw, eff_fh, eff_rw, eff_rh)
            if pr is not None:
                return (float(ox + pr[0]), float(oy + pr[1]))
        rel = pt3 - vp.target
        return (float(cx0 + np.dot(rel, right) * px_per_a), float(cy0 - np.dot(rel, up) * px_per_a))

    cell_v = vp.cell_vecs if getattr(vp, "has_cell", False) else None
    pbc_v = getattr(vp, "pbc", (True, True, True))

    default_col = "#2DD4BF" if vp.dark_backdrop else "#0F766E"
    color_hex = str(ann.get("color") or "").strip() or default_col

    def _apply_offset(
        segs: list[tuple[tuple[float, float], tuple[float, float]]],
        anchor_pt: tuple[float, float],
        pivot_pt: tuple[float, float] | None = None,
        replace_last_end: bool = True,
    ) -> tuple[list[tuple[tuple[float, float], tuple[float, float]]], tuple[float, float], str, str]:
        off = _parse_offset_frac(ann)
        if off is not None:
            shifted = (anchor_pt[0] + off[0] * eff_fw, anchor_pt[1] + off[1] * eff_fh)
            if replace_last_end and segs:
                segs[-1] = (segs[-1][0], shifted)
            elif pivot_pt is not None and math.hypot(shifted[0] - anchor_pt[0], shifted[1] - anchor_pt[1]) > 6.0:
                segs.append((pivot_pt, shifted))
            anchor_pt = shifted
        return segs, anchor_pt, out_txt, color_hex

    if kind == "caption":
        out_txt = str(ann.get("text") or ann.get("label") or "").strip()
        if not out_txt:
            return None
        p_anchor = np.mean(pos[indices], axis=0)
        q0 = _proj(p_anchor)
        dir_map = {
            "top-right": (0.82, -0.57),
            "top-left": (-0.82, -0.57),
            "bottom-right": (0.82, 0.57),
            "bottom-left": (-0.82, 0.57),
            "top": (0.0, -1.0),
            "bottom": (0.0, 1.0),
        }
        pos_hint = str(ann.get("pos") or "auto").strip().lower()
        if pos_hint in dir_map:
            ux, uy = dir_map[pos_hint]
        else:
            dx_c, dy_c = q0[0] - cx0, q0[1] - cy0
            dn = math.hypot(dx_c, dy_c)
            if dn < 12.0:
                ux, uy = (0.78, -0.62)
            else:
                ux, uy = dx_c / dn, dy_c / dn
        max_line_len = max((len(ln) for ln in out_txt.splitlines()), default=1)
        lead_px = max(68.0, min(145.0, max_line_len * 4.0 + 44.0)) * px_scale
        anchor = (q0[0] + ux * lead_px, q0[1] + uy * lead_px)
        return _apply_offset([(q0, anchor)], anchor, replace_last_end=True)

    custom_label = str(ann.get("label") or "").strip()

    def _fmt_badge(val_str: str) -> str:
        if not custom_label:
            return val_str
        # Never let a bare numeric / unit-stripped AI label (e.g. "1.85" or "1.85 A") drop units or override true geometry
        if re.fullmatch(r"[\s=θφ≈~+-]*\d+(?:\.\d+)?\s*(?:Å|A|deg|°)?", custom_label, flags=re.IGNORECASE):
            return val_str
        if any(ch.isdigit() for ch in custom_label) and ("Å" in custom_label or "°" in custom_label):
            return custom_label
        clean_val = val_str.lstrip("θφ= ").strip()
        return f"{custom_label} = {clean_val}"

    if kind == "distance":
        p0, p1 = pos[indices[0]], pos[indices[1]]
        dv = minimum_image_vector(p0, p1, cell_v, pbc_v)
        dist = float(np.linalg.norm(dv))
        p1_img = p0 + dv
        q0, q1 = _proj(p0), _proj(p1_img)
        out_txt = _fmt_badge(f"{dist:.2f} Å")
        dx, dy = q1[0] - q0[0], q1[1] - q0[1]
        seg_len = max(1e-6, math.hypot(dx, dy))
        nx, ny = -dy / seg_len, dx / seg_len
        if nx < 0 or (abs(nx) < 0.2 and ny > 0):
            nx, ny = -nx, -ny
        mid_pt = ((q0[0] + q1[0]) * 0.5, (q0[1] + q1[1]) * 0.5)
        clearance = max(72.0, min(118.0, len(out_txt) * 4.2 + 26.0)) * px_scale
        # Place distance pill cleanly to the left (-nx) so tilt badges (+right) never collide on vertical adsorbates
        anchor = (mid_pt[0] - nx * clearance, mid_pt[1] - ny * clearance)
        return _apply_offset([(q0, q1), (mid_pt, anchor)], anchor, replace_last_end=True)

    if kind == "tilt":
        p0, p1 = pos[indices[0]], pos[indices[1]]
        vec = minimum_image_vector(p0, p1, cell_v, pbc_v)
        p1_img = p0 + vec
        v_norm = float(np.linalg.norm(vec))
        if v_norm < 1e-9:
            return None
        axis_name = str(ann.get("axis", "z") or "z").strip().lower()
        if axis_name == "c" and vp.has_cell:
            cv_z = np.asarray(vp.cell_vecs[2], dtype=np.float64)
            a_vec = cv_z / max(1e-9, float(np.linalg.norm(cv_z)))
        elif axis_name == "x":
            a_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        elif axis_name == "y":
            a_vec = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        elif axis_name == "-z":
            a_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            a_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        cos_t = max(-1.0, min(1.0, float(np.dot(vec, a_vec) / v_norm)))
        tilt_deg = math.degrees(math.acos(cos_t))
        out_txt = _fmt_badge(f"θ = {tilt_deg:.1f}°")
        ref_tip = p0 + a_vec * max(1.25, v_norm * 1.35)
        q0, q1, q_ref = _proj(p0), _proj(p1_img), _proj(ref_tip)
        q_tip = _proj(p0 + a_vec * v_norm)
        mid_pt = ((q1[0] + q_tip[0]) * 0.5, (q1[1] + q_tip[1]) * 0.5)
        clearance_x = max(76.0, min(122.0, len(out_txt) * 4.2 + 30.0)) * px_scale
        anchor = (mid_pt[0] + clearance_x, mid_pt[1] - 20.0 * px_scale)
        return _apply_offset([(q0, q_ref), (q0, q1), (mid_pt, anchor)], anchor, replace_last_end=True)

    if kind == "angle":
        p0, p1, p2 = pos[indices[0]], pos[indices[1]], pos[indices[2]]
        v1 = minimum_image_vector(p1, p0, cell_v, pbc_v)
        v2 = minimum_image_vector(p1, p2, cell_v, pbc_v)
        d1, d2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if d1 < 1e-9 or d2 < 1e-9:
            return None
        cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (d1 * d2))))
        ang = math.degrees(math.acos(cos_a))
        q0, q1, q2 = _proj(p1 + v1), _proj(p1), _proj(p1 + v2)
        mid_arms = ((q0[0] + q2[0]) * 0.5, (q0[1] + q2[1]) * 0.5)
        anchor = (q1[0] + (mid_arms[0] - q1[0]) * 0.42, q1[1] + (mid_arms[1] - q1[1]) * 0.42)
        out_txt = _fmt_badge(f"{ang:.1f}°")
        return _apply_offset([(q0, q1), (q1, q2)], anchor, pivot_pt=anchor, replace_last_end=False)

    p0, p1, p2, p3 = pos[indices[0]], pos[indices[1]], pos[indices[2]], pos[indices[3]]
    b0 = minimum_image_vector(p1, p0, cell_v, pbc_v)
    b1 = minimum_image_vector(p1, p2, cell_v, pbc_v)
    b2 = minimum_image_vector(p2, p3, cell_v, pbc_v)
    b1_n = float(np.linalg.norm(b1))
    if b1_n < 1e-9:
        return None
    b1_u = b1 / b1_n
    v_p = b0 - np.dot(b0, b1_u) * b1_u
    w_p = b2 - np.dot(b2, b1_u) * b1_u
    if float(np.linalg.norm(v_p)) < 1e-9 or float(np.linalg.norm(w_p)) < 1e-9:
        return None
    dih = math.degrees(math.atan2(float(np.dot(np.cross(b1_u, v_p), w_p)), float(np.dot(v_p, w_p))))
    p1_w = p1
    p0_w = p1_w + b0
    p2_w = p1_w + b1
    p3_w = p2_w + b2
    pts_d = [_proj(p0_w), _proj(p1_w), _proj(p2_w), _proj(p3_w)]
    anchor = ((pts_d[1][0] + pts_d[2][0]) * 0.5, (pts_d[1][1] + pts_d[2][1]) * 0.5)
    out_txt = _fmt_badge(f"φ {dih:.1f}°")
    return _apply_offset(
        [(pts_d[0], pts_d[1]), (pts_d[1], pts_d[2]), (pts_d[2], pts_d[3])],
        anchor,
        pivot_pt=anchor,
        replace_last_end=False,
    )


def compute_annotation_arc_points(
    ann: dict[str, Any],
    vp: ViewportScene,
    cx0: float,
    cy0: float,
    px_per_a: float,
    right: np.ndarray,
    up: np.ndarray,
    fw: float | None = None,
    fh: float | None = None,
    res_w: int | None = None,
    res_h: int | None = None,
    n_steps: int = 16,
) -> list[tuple[float, float]]:
    """Compute screen-space 3D spherical arc polyline points for ``angle`` and ``tilt`` annotations."""
    pos = vp.positions
    n = len(pos)
    if n == 0:
        return []
    kind = str(ann.get("kind") or "").strip().lower()
    indices = [int(i) for i in ann.get("indices", []) if 0 <= int(i) < n]
    cell_v = vp.cell_vecs if getattr(vp, "has_cell", False) else None
    pbc_v = getattr(vp, "pbc", (True, True, True))
    if kind == "angle" and len(indices) == 3:
        vertex = pos[indices[1]]
        v1 = minimum_image_vector(vertex, pos[indices[0]], cell_v, pbc_v)
        v2 = minimum_image_vector(vertex, pos[indices[2]], cell_v, pbc_v)
        d1, d2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if d1 < 1e-6 or d2 < 1e-6:
            return []
        u1, u2 = v1 / d1, v2 / d2
        arc_r = max(0.35, min(0.42 * min(d1, d2), 1.4))
    elif kind == "tilt" and len(indices) == 2:
        vertex = pos[indices[0]]
        v1 = minimum_image_vector(vertex, pos[indices[1]], cell_v, pbc_v)
        d1 = float(np.linalg.norm(v1))
        if d1 < 1e-6:
            return []
        u1 = v1 / d1
        axis_name = str(ann.get("axis", "z") or "z").strip().lower()
        if axis_name == "c" and vp.has_cell:
            cv_z = np.asarray(vp.cell_vecs[2], dtype=np.float64)
            u2 = cv_z / max(1e-9, float(np.linalg.norm(cv_z)))
        elif axis_name == "x":
            u2 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        elif axis_name == "y":
            u2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        elif axis_name == "-z":
            u2 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        else:
            u2 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        arc_r = max(0.35, min(0.45 * d1, 1.4))
    else:
        return []

    cos_theta = max(-1.0, min(1.0, float(np.dot(u1, u2))))
    if cos_theta > 0.9994:  # < ~2 deg
        return []
    has_explicit_frame = fw is not None and fh is not None
    eff_fw = float(fw) if fw is not None else max(1.0, cx0 * 2.0)
    eff_fh = float(fh) if fh is not None else max(1.0, cy0 * 2.0)
    eff_rw = int(res_w) if res_w is not None else max(1, int(round(eff_fw)))
    eff_rh = int(res_h) if res_h is not None else max(1, int(round(eff_fh)))
    ox = float(cx0) - eff_fw * 0.5
    oy = float(cy0) - eff_fh * 0.5

    pts_out: list[tuple[float, float]] = []
    steps = max(4, int(n_steps))
    for k in range(steps + 1):
        t = k / steps
        vec = (1.0 - t) * u1 + t * u2
        vn = float(np.linalg.norm(vec))
        if vn < 1e-8:
            perp = np.cross(u1, np.array([1.0, 0.0, 0.0]))
            if float(np.linalg.norm(perp)) < 1e-6:
                perp = np.cross(u1, np.array([0.0, 1.0, 0.0]))
            vec = perp
            vn = max(1e-8, float(np.linalg.norm(vec)))
        pt3 = vertex + (vec / vn) * arc_r
        if has_explicit_frame:
            pr = vp.project_point_px(pt3, eff_fw, eff_fh, eff_rw, eff_rh)
            if pr is not None:
                pts_out.append((float(ox + pr[0]), float(oy + pr[1])))
                continue
        rel = pt3 - vp.target
        pts_out.append((float(cx0 + np.dot(rel, right) * px_per_a), float(cy0 - np.dot(rel, up) * px_per_a)))
    return pts_out


def render_annotations_overlay(
    target_img: Any,
    vp: ViewportScene,
    res_w: int,
    res_h: int,
    dark_backdrop: bool = True,
) -> None:
    """Draw persistent scientific distance, angle, tilt, dihedral, and caption annotations onto ``target_img``."""
    if not _HAS_PIL or target_img is None or len(vp.positions) == 0 or not vp.annotations:
        return
    fw, fh = target_img.size
    cx0 = fw * 0.5
    cy0 = fh * 0.5
    px_per_a = vp.ortho_px_per_a(float(fw), float(fh), int(res_w), int(res_h))
    right, up, _back = quat_to_axes(vp.quat)

    s = _overlay_scale(fw, fh)
    draw = ImageDraw.Draw(target_img, "RGBA")
    font_px = max(12, int(round(min(fw, fh) * 0.024)))
    font = _load_overlay_font(font_px)
    bg_pill = (15, 23, 42, 230) if dark_backdrop else (248, 250, 252, 238)
    fg_text = (248, 250, 252, 255) if dark_backdrop else (17, 24, 39, 255)
    dash_w = max(2, int(round(2.0 * s)))
    dash_px = 7.0 * s
    gap_px = 5.0 * s
    pad_x, pad_y = 8.0 * s, 4.5 * s
    edge_pad = 6.0 * s
    pill_radius = max(6, int(round(6.0 * s)))
    pill_border_w = max(1, int(round(1.4 * s)))
    line_spacing = max(2, int(round(3.0 * s)))

    for ann in vp.annotations:
        vis = compute_annotation_visual(
            ann,
            vp,
            cx0,
            cy0,
            px_per_a,
            right,
            up,
            px_scale=s,
            fw=float(fw),
            fh=float(fh),
            res_w=int(res_w),
            res_h=int(res_h),
        )
        if vis is None:
            continue
        segs, anchor, badge, color_hex = vis
        ar, ag, ab = _hex_to_rgb(color_hex)
        line_col = (ar, ag, ab, 245)
        for p_a, p_b in segs:
            _draw_dashed_segment(
                draw,
                p_a,
                p_b,
                fill=line_col,
                width=dash_w,
                dash_px=dash_px,
                gap_px=gap_px,
            )
        arc_pts = compute_annotation_arc_points(
            ann,
            vp,
            cx0,
            cy0,
            px_per_a,
            right,
            up,
            fw=float(fw),
            fh=float(fh),
            res_w=int(res_w),
            res_h=int(res_h),
        )
        if len(arc_pts) >= 2:
            draw.line(arc_pts, fill=line_col, width=dash_w, joint="curve")
        if str(ann.get("kind") or "").strip().lower() == "caption" and segs:
            ax_pt = segs[0][0]
            r_dot = max(3.0, 3.2 * s)
            draw.ellipse(
                (ax_pt[0] - r_dot, ax_pt[1] - r_dot, ax_pt[0] + r_dot, ax_pt[1] + r_dot),
                fill=line_col,
                outline=bg_pill,
                width=max(1, int(round(s))),
            )
        if font is None:
            continue
        tb = draw.multiline_textbbox((0, 0), badge, font=font, spacing=line_spacing)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        bx0 = max(edge_pad, min(fw - tw - 2 * pad_x - edge_pad, anchor[0] - (tw * 0.5 + pad_x)))
        by0 = max(edge_pad, min(fh - th - 2 * pad_y - edge_pad, anchor[1] - (th * 0.5 + pad_y)))
        draw.rounded_rectangle(
            (bx0, by0, bx0 + tw + 2 * pad_x, by0 + th + 2 * pad_y),
            radius=pill_radius,
            fill=bg_pill,
            outline=line_col,
            width=pill_border_w,
        )
        draw.multiline_text(
            (bx0 + pad_x - tb[0], by0 + pad_y - tb[1]),
            badge,
            font=font,
            fill=fg_text,
            spacing=line_spacing,
        )


def compose_multi_panel_strip(
    images: list[Any],
    titles: list[str] | None = None,
    dark_backdrop: bool = True,
    transparent_bg: bool = False,
) -> Any:
    """Stitch 1 or more rendered images horizontally into one labeled figure strip."""
    if not _HAS_PIL:
        raise RuntimeError("Pillow is required to compose multi-panel figures.")
    if not images:
        raise ValueError("At least one image is required.")
    imgs = [im.convert("RGBA") for im in images]
    h = max(im.height for im in imgs)
    normed = []
    for im in imgs:
        if im.height != h:
            im = im.resize((max(1, int(round(im.width * (h / im.height)))), h), Image.Resampling.LANCZOS)
        normed.append(im)

    gap = max(12, int(round(h * 0.015)))
    header_h = max(36, int(round(h * 0.06)))
    margin = max(12, int(round(h * 0.015)))
    total_w = margin * 2 + sum(im.width for im in normed) + gap * max(0, len(normed) - 1)
    total_h = margin * 2 + header_h + h

    bg = (0, 0, 0, 0) if transparent_bg else ((21, 23, 28, 255) if dark_backdrop else (255, 255, 255, 255))
    use_light_ink = transparent_bg or (not dark_backdrop)
    fg = (17, 24, 39, 255) if use_light_ink else (248, 250, 252, 255)
    div_col = (148, 163, 184, 180) if transparent_bg else ((51, 65, 85, 255) if dark_backdrop else (203, 213, 225, 255))

    canvas = Image.new("RGBA", (total_w, total_h), bg)
    draw = ImageDraw.Draw(canvas, "RGBA")
    font_px = max(14, min(32, int(round(header_h * 0.56))))
    font = _load_overlay_font(font_px)

    x_cur = margin
    y_img = margin + header_h
    for idx, im in enumerate(normed):
        canvas.paste(im, (x_cur, y_img), im)
        if idx > 0:
            div_x = x_cur - gap * 0.5
            draw.line((div_x, margin, div_x, total_h - margin), fill=div_col, width=max(1, gap // 8))
        title = titles[idx] if (titles and idx < len(titles)) else f"({chr(97 + idx)})"
        if font is not None:
            tb = draw.textbbox((0, 0), title, font=font)
            tw_t = tb[2] - tb[0]
            th_t = tb[3] - tb[1]
            tx = x_cur + im.width * 0.5 - tw_t * 0.5 - tb[0]
            ty = margin + (header_h - th_t) * 0.5 - tb[1]
            if transparent_bg:
                pad_px_t = max(8, int(round(font_px * 0.45)))
                pad_py_t = max(3, int(round(font_px * 0.2)))
                bx0_t = x_cur + im.width * 0.5 - tw_t * 0.5 - pad_px_t
                by0_t = margin + (header_h - th_t) * 0.5 - pad_py_t
                draw.rounded_rectangle(
                    (bx0_t, by0_t, bx0_t + tw_t + 2 * pad_px_t, by0_t + th_t + 2 * pad_py_t),
                    radius=max(6, int(round(font_px * 0.35))),
                    fill=(248, 250, 252, 224),
                    outline=(148, 163, 184, 180),
                    width=1,
                )
            draw.text((tx, ty), title, font=font, fill=fg)
        x_cur += im.width + gap
    return canvas


def compose_dual_view_panel(
    top_img: Any,
    side_img: Any,
    dark_backdrop: bool = True,
    top_title: str = "(a) Top View",
    side_title: str = "(b) Side View",
    transparent_bg: bool = False,
) -> Any:
    """Stitch Top and Side rendered images horizontally into one labeled publication panel."""
    return compose_multi_panel_strip(
        [top_img, side_img],
        [top_title, side_title],
        dark_backdrop=dark_backdrop,
        transparent_bg=transparent_bg,
    )


def render_emitter_glow_underlay(
    target_img: Any,
    vp: ViewportScene,
    res_w: int,
    res_h: int,
) -> Any:
    """Composite smooth colored radial halos behind emitter atoms onto an RGBA ``PIL.Image`` (ORTHO & PERSP)."""
    if not _HAS_PIL or target_img is None or vp is None or not vp.light_sources or len(vp.positions) == 0:
        return target_img

    fg_img = target_img.convert("RGBA")
    fw, fh = fg_img.size

    underlay = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
    for lcfg in vp.light_sources:
        idx = int(lcfg.get("index", -1))
        if not (0 <= idx < len(vp.positions)):
            continue
        halo_mult = max(0.0, float(lcfg.get("halo", 1.0)))
        if halo_mult <= 0.01:
            continue
        proj = vp.project_point_px(vp.positions[idx], float(fw), float(fh), int(res_w), int(res_h))
        if proj is None:
            continue
        sx, sy, px_per_a, dz_focus = proj
        intensity = max(0.05, float(lcfg.get("intensity", 1.0)))
        r_c, g_c, b_c = _hex_to_rgb(str(lcfg.get("color", "#38BDF8")))

        r_px = max(3.0, float(vp.radii[idx]) * px_per_a)
        r_inner = r_px * 0.45
        r_out = max(int(math.ceil(r_px + 4.0)), min(max(fw, fh), int(math.ceil(r_px * (1.0 + 2.6 * halo_mult)))))
        if vp.dof_enabled and vp.dof_aperture > 1e-4:
            coc_px = abs(dz_focus) * float(vp.dof_aperture) * px_per_a
            r_out = min(max(fw, fh), int(math.ceil(math.hypot(float(r_out), coc_px))))

        peak_a = min(0.78, 0.44 * intensity * min(1.4, halo_mult))
        ix = int(round(sx))
        iy = int(round(sy))
        x0 = max(0, ix - r_out)
        x1 = min(fw, ix + r_out + 1)
        y0 = max(0, iy - r_out)
        y1 = min(fh, iy + r_out + 1)
        if x1 <= x0 or y1 <= y0:
            continue

        xs = np.arange(x0, x1, dtype=np.float32) - np.float32(sx)
        ys = np.arange(y0, y1, dtype=np.float32) - np.float32(sy)
        gx, gy = np.meshgrid(xs, ys)
        dist = np.sqrt(gx * gx + gy * gy)
        t = np.clip((dist - np.float32(r_inner)) / np.float32(max(1.0, r_out - r_inner)), 0.0, 1.0)
        alpha = peak_a * np.exp(-3.2 * (t * t)) * (1.0 - t * t)

        patch = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
        patch[:, :, 0] = r_c
        patch[:, :, 1] = g_c
        patch[:, :, 2] = b_c
        patch[:, :, 3] = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
        underlay.alpha_composite(Image.fromarray(patch, mode="RGBA"), dest=(x0, y0))

    underlay.alpha_composite(fg_img)
    if getattr(target_img, "mode", None) == "RGBA" and target_img.size == underlay.size:
        target_img.paste(underlay)
    return underlay


def compute_z_colormap_colors(
    positions: Any,
    cmap_name: str,
    n_bins: int = 24,
) -> tuple[list[str], float, float]:
    """Map Z coordinates into quantized colormap hex strings and return ``(colors, z_min, z_max)``."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if len(pos) == 0:
        return [], 0.0, 0.0
    zs = pos[:, 2]
    z_min, z_max = float(np.min(zs)), float(np.max(zs))
    span = z_max - z_min
    bins = max(2, int(n_bins))
    out: list[str] = []
    for z in zs:
        t = 0.5 if span < 1e-6 else max(0.0, min(1.0, (float(z) - z_min) / span))
        qt = round(t * (bins - 1)) / (bins - 1)
        out.append(sample_colormap_hex(cmap_name, qt))
    return out, z_min, z_max


def colormap_info_from_meta(meta: Any) -> tuple[str, float, float, str] | None:
    """Build ``(cmap, lo, hi, title)`` from a ``structure['color_by']`` description dict."""
    if not isinstance(meta, dict):
        return None
    try:
        lo = float(meta["lo"])
        hi = float(meta["hi"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return (str(meta.get("cmap") or "viridis"), lo, hi, str(meta.get("title") or meta.get("column") or ""))


def render_colorbar_overlay(
    target_img: Any,
    cmap_name: str,
    z_min: float,
    z_max: float,
    title: str = "Z (Å)",
    dark_backdrop: bool = True,
    colorbar_pos: tuple[float, float] | None = None,
) -> None:
    """Draw a compact vertical publication colorbar legend onto ``target_img``.

    ``colorbar_pos`` is the normalized ``(u, v)`` top-left corner of the card (clamped inside the
    image); ``None`` keeps the default right-middle anchor.
    """
    if not _HAS_PIL or target_img is None:
        return
    fw, fh = target_img.size
    s = _overlay_scale(fw, fh)
    draw = ImageDraw.Draw(target_img, "RGBA")
    bar_h = max(90, int(round(fh * 0.34)))
    bar_w = max(12, int(round(fw * 0.022)))
    font_px = max(10, int(round(min(fw, fh) * 0.022)))
    font = _load_overlay_font(font_px)

    ticks = [format_colorbar_tick(v, z_min, z_max) for v in (z_max, 0.5 * (z_min + z_max), z_min)]
    max_tw = font_px * 3.0
    title_h = font_px + 6 * s
    if font is not None:
        max_tw = max(draw.textbbox((0, 0), t, font=font)[2] for t in ticks + [title])
        tb_title = draw.textbbox((0, 0), title, font=font)
        title_h = (tb_title[3] - tb_title[1]) + 8 * s

    pad = max(8, int(round(8.0 * s)))
    box_w = bar_w + max_tw + pad * 3
    box_h = title_h + bar_h + pad * 2
    uv = normalize_overlay_pos(colorbar_pos)
    if uv is None:
        bx1 = fw - max(12, int(round(fw * 0.025)))
        bx0 = bx1 - box_w
        by0 = max(12, int(round((fh - box_h) * 0.45)))
    else:
        margin = max(4, int(round(4.0 * s)))
        bx0 = int(round(max(margin, min(max(margin, fw - box_w - margin), uv[0] * fw))))
        by0 = int(round(max(margin, min(max(margin, fh - box_h - margin), uv[1] * fh))))
        bx1 = bx0 + box_w
    by1 = by0 + box_h

    bg_col = (15, 23, 42, 195) if dark_backdrop else (248, 250, 252, 224)
    fg_col = (248, 250, 252, 245) if dark_backdrop else (17, 24, 39, 255)
    border_col = (51, 65, 85, 210) if dark_backdrop else (100, 116, 139, 180)
    border_w = max(1, int(round(s)))
    draw.rounded_rectangle(
        (bx0, by0, bx1, by1),
        radius=max(6, int(round(6.0 * s))),
        fill=bg_col,
        outline=border_col,
        width=border_w,
    )

    gx0 = bx0 + pad
    gx1 = gx0 + bar_w
    gy0 = by0 + title_h + pad - 2 * s
    n_steps = 32
    for step_idx in range(n_steps):
        frac_top = 1.0 - (step_idx + 0.5) / n_steps
        hx = sample_colormap_hex(cmap_name, frac_top)
        r, g, b = _hex_to_rgb(hx)
        sy0 = gy0 + (bar_h * step_idx) / n_steps
        sy1 = gy0 + (bar_h * (step_idx + 1)) / n_steps
        draw.rectangle((gx0, sy0, gx1, sy1 + 0.5), fill=(r, g, b, 245))
    draw.rectangle((gx0, gy0, gx1, gy0 + bar_h), outline=border_col, width=border_w)

    if font is not None:
        tb_t = draw.textbbox((0, 0), title, font=font)
        draw.text((bx0 + pad - tb_t[0], by0 + 5 * s - tb_t[1]), title, font=font, fill=fg_col)
        tx = gx1 + pad
        for label, frac_y in ((ticks[0], 0.0), (ticks[1], 0.5), (ticks[2], 1.0)):
            tb = draw.textbbox((0, 0), label, font=font)
            th = tb[3] - tb[1]
            ty = gy0 + frac_y * bar_h - th * 0.5 - tb[1]
            draw.text((tx - tb[0], ty), label, font=font, fill=fg_col)


def render_viewport_scene_image(
    self: ViewportScene,
    canvas_w: int,
    canvas_h: int,
    res_w: int,
    res_h: int,
    interactive: bool = False,
    include_overlays: bool = True,
) -> Any:
    """Render an anti-aliased shaded 3D view into an RGBA ``PIL.Image``."""
    if not _HAS_PIL:
        raise RuntimeError("Pillow is required for shaded image rendering.")

    cw = max(16, int(canvas_w))
    ch = max(16, int(canvas_h))
    lod = _interactive_lod_scale(len(self.positions)) if (interactive and cw >= 64 and ch >= 64) else 1.0
    ss = 1.0
    rw = max(16, int(round(cw * lod)))
    rh = max(16, int(round(ch * lod)))

    # Background canvas + clipped camera output frame
    outer_bg = (21, 23, 28, 255) if self.dark_backdrop else (232, 234, 237, 255)
    frame_bg = (36, 40, 48, 255) if self.dark_backdrop else (250, 251, 252, 255)
    border_col = (71, 85, 105, 255) if self.dark_backdrop else (148, 163, 184, 255)

    img = Image.new("RGBA", (rw, rh), frame_bg if self.show_output_mask else outer_bg)
    pad = min(14.0 * ss, min(rw, rh) * 0.12)
    scale = max(1e-4, min((rw - pad) / max(1, res_w), (rh - pad) / max(1, res_h)))
    fw = res_w * scale
    fh = res_h * scale
    fw_i = max(4, int(round(fw)))
    fh_i = max(4, int(round(fh)))
    frame = img if self.show_output_mask else Image.new("RGBA", (fw_i, fh_i), frame_bg)
    draw = ImageDraw.Draw(frame, "RGBA")
    cx0 = frame.width * 0.5
    cy0 = frame.height * 0.5

    px_per_a = self.ortho_px_per_a(fw, fh, res_w, res_h)
    right, up, back = quat_to_axes(self.quat)
    use_persp = str(self.camera_type or "ORTHO").upper() == "PERSP"
    if use_persp:
        cam_pos, focal_px = self.get_persp_camera_params(float(frame.width), float(frame.height), res_w, res_h)
    else:
        cam_pos = np.zeros(3, dtype=np.float64)
        focal_px = 1.0

    def _proj_pts(pts3: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts_arr = np.asarray(pts3, dtype=np.float64).reshape(-1, 3)
        if len(pts_arr) == 0:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty, empty, empty, np.empty(0, dtype=bool)
        if use_persp:
            rc = pts_arr - cam_pos
            zd = -(rc @ back)
            val = zd > 0.02
            sz_safe = np.where(val, zd, 1.0)
            ps = focal_px / sz_safe
            sx_o = cx0 + (rc @ right) * ps
            sy_o = cy0 - (rc @ up) * ps
            az_o = -zd
            return sx_o, sy_o, az_o, ps, val
        rel_o = pts_arr - self.target
        ps = np.full(len(pts_arr), px_per_a, dtype=np.float64)
        sx_o = cx0 + (rel_o @ right) * px_per_a
        sy_o = cy0 - (rel_o @ up) * px_per_a
        az_o = rel_o @ back
        return sx_o, sy_o, az_o, ps, np.ones(len(pts_arr), dtype=bool)

    draw_items: list[tuple[float, int, Any]] = []

    # 1. Cell wireframe edges
    if len(self.cell_edges) > 0:
        ce_x0, ce_y0, ce_z0, _ps0, ce_v0 = _proj_pts(self.cell_edges[:, 0, :])
        ce_x1, ce_y1, ce_z1, _ps1, ce_v1 = _proj_pts(self.cell_edges[:, 1, :])
        cell_w = max(1, min(4, int(round(0.11 * px_per_a))))
        cr, cg, cb = _hex_to_rgb(self.cell_color)
        cell_lum = 0.299 * cr + 0.587 * cg + 0.114 * cb
        eff_cell_hex = "#CBD5E1" if (self.dark_backdrop and cell_lum < 60.0) else self.cell_color
        c_rgba = _shade_rgba_tuple(eff_cell_hex, 1.0)
        for idx in range(len(self.cell_edges)):
            if not (ce_v0[idx] and ce_v1[idx]):
                continue
            z_mid = float(0.5 * (ce_z0[idx] + ce_z1[idx]))
            draw_items.append((
                z_mid,
                0,
                ("cell", float(ce_x0[idx]), float(ce_y0[idx]), float(ce_x1[idx]), float(ce_y1[idx]), cell_w, c_rgba),
            ))

    # 1b. Unit-cell origin a, b, c lattice vector arrows
    if self.has_cell and self.show_cell_vectors and len(self.cell_edges) > 0:
        vec_defs = (
            ("a", self.cell_vecs[0], (239, 68, 68, 245)),
            ("b", self.cell_vecs[1], (34, 197, 94, 245)),
            ("c", self.cell_vecs[2], (59, 130, 246, 245)),
        )
        ox_a, oy_a, oz_a, ops_a, ov_a = _proj_pts(self.origin.reshape(1, 3))
        if bool(ov_a[0]):
            ox, oy, oz = float(ox_a[0]), float(oy_a[0]), float(oz_a[0])
            arr_w = max(2, min(6, int(round(0.16 * float(ops_a[0])))))
            for v_lbl, vec, v_col in vec_defs:
                v_len = float(np.linalg.norm(vec))
                if v_len < 1e-6:
                    continue
                tip3 = self.origin + vec * min(0.45, 2.8 / max(1e-3, v_len))
                tx_a, ty_a, tz_a, _tps_a, tv_a = _proj_pts(tip3.reshape(1, 3))
                if not bool(tv_a[0]):
                    continue
                draw_items.append((0.5 * (oz + float(tz_a[0])), 3, ("cell_vec", ox, oy, float(tx_a[0]), float(ty_a[0]), arr_w, v_col, v_lbl)))

    # 1c. Translucent coordination polyhedra faces & edges
    if self.polyhedra:
        for poly in self.polyhedra:
            verts = np.asarray(poly.get("vertices", []), dtype=np.float64)
            faces = poly.get("faces", [])
            edges = poly.get("edges", [])
            if len(verts) < 3 or not faces:
                continue
            vx, vy, vz, _vps, v_valid = _proj_pts(verts)
            p_hex = str(poly.get("color", "#38BDF8"))
            p_alpha = float(poly.get("alpha", 0.36))
            pr, pg, pb = _hex_to_rgb(p_hex)
            for face in faces:
                if len(face) != 3:
                    continue
                i0, i1, i2 = int(face[0]), int(face[1]), int(face[2])
                if not (v_valid[i0] and v_valid[i1] and v_valid[i2]):
                    continue
                p0, p1, p2 = verts[i0], verts[i1], verts[i2]
                fn = np.cross(p1 - p0, p2 - p0)
                fn_len = float(np.linalg.norm(fn))
                if fn_len < 1e-6:
                    continue
                fu = fn / fn_len
                # Lambertian illumination factor from camera direction (+back) & key offset
                lambert = 0.48 + 0.52 * abs(float(np.dot(fu, back)))
                fr = min(255, int(round(pr * lambert)))
                fg = min(255, int(round(pg * lambert)))
                fb = min(255, int(round(pb * lambert)))
                fa = max(20, min(220, int(round(255.0 * p_alpha))))
                zf = float((vz[i0] + vz[i1] + vz[i2]) / 3.0)
                poly2d = [
                    (float(vx[i0]), float(vy[i0])),
                    (float(vx[i1]), float(vy[i1])),
                    (float(vx[i2]), float(vy[i2])),
                ]
                draw_items.append((zf, 1, ("poly_face", poly2d, (fr, fg, fb, fa))))
            edge_col = (min(255, pr + 45), min(255, pg + 45), min(255, pb + 45), 185)
            for edge in edges:
                if len(edge) != 2:
                    continue
                ea, eb = int(edge[0]), int(edge[1])
                if not (v_valid[ea] and v_valid[eb]):
                    continue
                ze = 0.5 * float(vz[ea] + vz[eb])
                draw_items.append((ze, 1, ("poly_edge", float(vx[ea]), float(vy[ea]), float(vx[eb]), float(vy[eb]), edge_col)))

    # 1c2. Translucent (hkl) lattice planes: one flat polygon + crisp border per plane
    for plane in self.lattice_planes or ():
        if not plane.get("visible", True):
            continue
        verts = np.asarray(plane.get("vertices", []), dtype=np.float64).reshape(-1, 3)
        if len(verts) < 3:
            continue
        vx, vy, vz, _vps, v_valid = _proj_pts(verts)
        if not bool(np.all(v_valid)):
            continue
        lr, lg, lb = _hex_to_rgb(str(plane.get("color", "#2B8C9E")))
        la = max(0.0, min(1.0, float(plane.get("alpha", 0.45))))
        if la < 0.005:
            continue
        poly2d = [(float(vx[i]), float(vy[i])) for i in range(len(verts))]
        draw_items.append((float(np.mean(vz)), 1, ("poly_face", poly2d, (lr, lg, lb, max(12, min(235, int(round(255.0 * la))))))))
        edge_rgba = (max(0, int(lr * 0.62)), max(0, int(lg * 0.62)), max(0, int(lb * 0.62)), 215)
        for i in range(len(verts)):
            j = (i + 1) % len(verts)
            ze = 0.5 * float(vz[i] + vz[j])
            draw_items.append((ze, 1, ("poly_edge", float(vx[i]), float(vy[i]), float(vx[j]), float(vy[j]), edge_rgba)))

    # 1d. Translucent volumetric isosurface triangles (two-sided depth-sorted CPU fallback)
    if self.isosurfaces:
        for iso_m in self.isosurfaces:
            verts = np.asarray(iso_m.get("vertices", []), dtype=np.float64)
            faces = np.asarray(iso_m.get("faces", []), dtype=np.int64)
            if verts.ndim != 2 or verts.shape[0] < 3 or faces.ndim != 2 or faces.shape[0] == 0:
                continue
            norms = np.asarray(iso_m.get("normals", []), dtype=np.float64)
            has_vn = norms.shape == verts.shape
            vx, vy, vz, _vps, v_valid = _proj_pts(verts)
            iso_sign = int(iso_m.get("sign", 1))
            def_hex = DEFAULT_ISO_POS_COLOR if iso_sign >= 0 else DEFAULT_ISO_NEG_COLOR
            i_hex = str(iso_m.get("color", def_hex))
            i_alpha_vis = max(0.0, min(1.0, float(iso_m.get("alpha", DEFAULT_ISO_ALPHA))))
            if i_alpha_vis < 0.01:
                continue
            i_two_sided = bool(iso_m.get("two_sided", True))
            a_scale = float(iso_m.get("alpha_scale", 1.0))
            a_layer = compute_two_sided_layer_alpha(i_alpha_vis * a_scale, two_sided=i_two_sided)
            ir, ig, ib = _hex_to_rgb(i_hex)
            f0 = faces[:, 0]
            f1 = faces[:, 1]
            f2 = faces[:, 2]
            valid_f = v_valid[f0] & v_valid[f1] & v_valid[f2]
            if not np.any(valid_f):
                continue
            vf0 = f0[valid_f]
            vf1 = f1[valid_f]
            vf2 = f2[valid_f]
            if has_vn:
                fn_arr = (norms[vf0] + norms[vf1] + norms[vf2]) / 3.0
            else:
                fn_arr = np.cross(verts[vf1] - verts[vf0], verts[vf2] - verts[vf0])
            fn_len = np.maximum(1e-8, np.linalg.norm(fn_arr, axis=1))
            ndotv = (fn_arr @ back) / fn_len
            if not i_two_sided:
                keep_front = ndotv >= 0.0
                if not np.any(keep_front):
                    continue
                vf0 = vf0[keep_front]
                vf1 = vf1[keep_front]
                vf2 = vf2[keep_front]
                ndotv = ndotv[keep_front]
            abs_nv = np.abs(ndotv)
            fresnel = np.power(np.clip(1.0 - abs_nv, 0.0, 1.0), 3.0)
            rim_k = float(iso_m.get("rim_strength", 0.35))
            if str(iso_m.get("style", "translucent")).lower() == "flat":
                shade = np.ones_like(abs_nv)
            else:
                shade = 0.42 + 0.56 * abs_nv
            r_arr = np.clip(np.rint(ir * shade + 60.0 * fresnel * rim_k), 0, 255).astype(np.int32)
            g_arr = np.clip(np.rint(ig * shade + 60.0 * fresnel * rim_k), 0, 255).astype(np.int32)
            b_arr = np.clip(np.rint(ib * shade + 60.0 * fresnel * rim_k), 0, 255).astype(np.int32)
            a_arr = np.clip(np.rint(255.0 * (a_layer + (1.0 - a_layer) * rim_k * fresnel)), 8, 245).astype(np.int32)
            zf_arr = (vz[vf0] + vz[vf1] + vz[vf2]) / 3.0
            vx0, vy0 = vx[vf0], vy[vf0]
            vx1, vy1 = vx[vf1], vy[vf1]
            vx2, vy2 = vx[vf2], vy[vf2]
            for ti in range(len(vf0)):
                poly2d = [
                    (float(vx0[ti]), float(vy0[ti])),
                    (float(vx1[ti]), float(vy1[ti])),
                    (float(vx2[ti]), float(vy2[ti])),
                ]
                draw_items.append((
                    float(zf_arr[ti]),
                    4,
                    ("iso_face", poly2d, (int(r_arr[ti]), int(g_arr[ti]), int(b_arr[ti]), int(a_arr[ti]))),
                ))

    # 2. Atoms & surface-trimmed, depth-subdivided shaded bonds
    if self.show_atoms and len(self.positions) > 0:
        ax, ay, az, a_ps, a_valid = _proj_pts(self.positions)
        valid_az = az[a_valid]
        if len(valid_az) > 0:
            z_min, z_max = float(np.min(valid_az)), float(np.max(valid_az))
            z_span = max(1e-3, z_max - z_min)
        else:
            z_min, z_span = 0.0, 1.0

        if len(self.bond_i) > 0 or len(self.dimer_bonds) > 0:
            p_start, p_end, bi_k, bj_k, rads, cols_a, cols_b, split_ts = self._get_bond_instances()
            if len(p_start) > 0:
                sx0, sy0, sz0, bps0, bv0 = _proj_pts(p_start)
                sx1, sy1, sz1, bps1, bv1 = _proj_pts(p_end)
                has_alphas = len(self.atom_alphas) == len(self.positions)
                if self.bond_color_mode == "bicolor":
                    p_mid = p_start + (p_end - p_start) * split_ts[:, None]
                    sxm, sym, szm, bpsm, bvm = _proj_pts(p_mid)
                    for k in range(len(p_start)):
                        ia = int(bi_k[k])
                        ib = int(bj_k[k])
                        aa = float(self.atom_alphas[ia]) if has_alphas else 1.0
                        ab = float(self.atom_alphas[ib]) if has_alphas else 1.0
                        if min(aa, ab) <= 0.01:  # as in Cycles, a hidden atom takes its whole bond with it
                            continue
                        r_b = float(rads[k])
                        ca, cb = cols_a[k], cols_b[k]
                        if ca == cb and abs(aa - ab) < 1e-6:
                            if bv0[k] and bv1[k]:
                                bond_w = max(3, min(26, int(round(2.7 * r_b * 0.5 * (float(bps0[k]) + float(bps1[k]))))))
                                draw_items.append((
                                    0.5 * (float(sz0[k]) + float(sz1[k])),
                                    1,
                                    ("bond", float(sx0[k]), float(sy0[k]), float(sx1[k]), float(sy1[k]), bond_w, ca, aa),
                                ))
                        else:
                            if bv0[k] and bvm[k]:
                                bond_w0 = max(3, min(26, int(round(2.7 * r_b * 0.5 * (float(bps0[k]) + float(bpsm[k]))))))
                                draw_items.append((
                                    0.5 * (float(sz0[k]) + float(szm[k])),
                                    1,
                                    ("bond", float(sx0[k]), float(sy0[k]), float(sxm[k]), float(sym[k]), bond_w0, ca, aa),
                                ))
                            if bvm[k] and bv1[k]:
                                bond_w1 = max(3, min(26, int(round(2.7 * r_b * 0.5 * (float(bpsm[k]) + float(bps1[k]))))))
                                draw_items.append((
                                    0.5 * (float(szm[k]) + float(sz1[k])),
                                    1,
                                    ("bond", float(sxm[k]), float(sym[k]), float(sx1[k]), float(sy1[k]), bond_w1, cb, ab),
                                ))
                else:
                    sz_mid = 0.5 * (sz0 + sz1)
                    seg_alphas = (
                        np.minimum(self.atom_alphas[bi_k], self.atom_alphas[bj_k])
                        if has_alphas
                        else np.ones(len(bi_k), dtype=np.float64)
                    )
                    for k in range(len(p_start)):
                        if not (bv0[k] and bv1[k]):
                            continue
                        bond_w = max(3, min(26, int(round(2.7 * float(rads[k]) * 0.5 * (float(bps0[k]) + float(bps1[k]))))))
                        draw_items.append((
                            float(sz_mid[k]),
                            1,
                            ("bond", float(sx0[k]), float(sy0[k]), float(sx1[k]), float(sy1[k]), bond_w, cols_a[k], float(seg_alphas[k])),
                        ))

        if len(self.dashed_pairs) > 0:
            dr, dg, db, _ = _shade_rgba_tuple(self.dashed_color, 1.0)
            for i_idx, j_idx in self.dashed_pairs:
                if not (0 <= i_idx < len(self.positions) and 0 <= j_idx < len(self.positions)):
                    continue
                pi3 = self.positions[i_idx]
                pj3 = self.positions[j_idx]
                dv = pj3 - pi3
                dist3 = float(np.linalg.norm(dv))
                if dist3 < 1e-6:
                    continue
                d_hat = dv / dist3
                trim_i = min(0.55 * float(self.radii[i_idx]), dist3 * 0.42)
                trim_j = min(0.55 * float(self.radii[j_idx]), dist3 * 0.42)
                if dist3 - trim_i - trim_j <= 0.02:
                    continue
                dp0 = pi3 + d_hat * trim_i
                dp1 = pj3 - d_hat * trim_j
                dx_a, dy_a, dz_a, dps_a, dv_a = _proj_pts(np.vstack([dp0, dp1]))
                if not (dv_a[0] and dv_a[1]):
                    continue
                db_w = max(2, min(10, int(round(1.5 * self.bond_radius * 0.5 * (float(dps_a[0]) + float(dps_a[1]))))))
                a_db = min(
                    float(self.atom_alphas[i_idx]) if i_idx < len(self.atom_alphas) else 1.0,
                    float(self.atom_alphas[j_idx]) if j_idx < len(self.atom_alphas) else 1.0,
                )
                draw_items.append((
                    0.5 * float(dz_a[0] + dz_a[1]),
                    1,
                    ("dashed_bond", float(dx_a[0]), float(dy_a[0]), float(dx_a[1]), float(dy_a[1]), db_w, (dr, dg, db, max(75, int(round(230 * a_db))))),
                ))

        max_diam_px = max(64, max(rw, rh) * 2)
        for idx in range(len(self.positions)):
            if not bool(a_valid[idx]):
                continue
            diam_px = max(2, min(max_diam_px, int(round(2.0 * float(self.radii[idx]) * float(a_ps[idx])))))
            if interactive:
                diam_px = max(2, (diam_px + 1) & ~1)
                bucket = 1
            else:
                z_norm = (float(az[idx]) - z_min) / z_span
                bucket = min(2, max(0, int(z_norm * 2.999)))
            draw_items.append((float(az[idx]), 2, ("atom", float(ax[idx]), float(ay[idx]), diam_px, idx, bucket)))

        if (
            bool(self.vector_enabled)
            and (self.vector_mode != "none" or bool(self.vector_source))
            and self.vectors is not None
            and len(self.vectors) == len(self.positions)
        ):
            vec_spec = compute_vector_arrows_spec(
                self.positions,
                self.vectors,
                self.radii,
                cfg=self.vector_cfg(),
                alphas=self.atom_alphas,
                bond_radius=self.bond_radius,
            )
            if len(vec_spec.starts) > 0:
                if len(self.atom_alphas) == len(self.positions):
                    opq_mask = (self.atom_alphas >= 0.99) & (self.radii > 0.0)
                else:
                    opq_mask = self.radii > 0.0
                opq_pos = self.positions[opq_mask]
                opq_rad = self.radii[opq_mask]
                opq_r2 = opq_rad * opq_rad
                opq_tree = None
                opq_max_rad = float(np.max(opq_rad)) if len(opq_rad) > 0 else 0.0
                if len(opq_pos) >= 64 and len(vec_spec.starts) >= 16:
                    try:
                        from scipy.spatial import cKDTree

                        opq_tree = cKDTree(opq_pos)
                    except ImportError:
                        opq_tree = None

                for vi in range(len(vec_spec.starts)):
                    s_pt = vec_spec.starts[vi]
                    d_vec = vec_spec.dirs[vi]
                    L_tot = float(vec_spec.total_lens[vi])
                    L_shaft = float(vec_spec.shaft_lens[vi])
                    visible_spans: list[tuple[float, float]] = [(0.0, L_tot)]
                    if len(opq_pos) > 0:
                        if opq_tree is not None:
                            mid = s_pt + d_vec * (0.5 * L_tot)
                            cand_idx = opq_tree.query_ball_point(mid, 0.5 * L_tot + opq_max_rad + 1e-6)
                            if not cand_idx:
                                hit_idx = np.empty(0, dtype=np.int64)
                            else:
                                cand_arr = np.asarray(cand_idx, dtype=np.int64)
                                diff = s_pt - opq_pos[cand_arr]
                                proj = diff @ d_vec
                                perp2 = np.sum(diff * diff, axis=1) - proj * proj
                                local_hits = np.flatnonzero(perp2 < opq_r2[cand_arr] - 1e-8)
                                hit_idx = cand_arr[local_hits]
                                hit_perp2 = perp2[local_hits]
                                hit_proj = proj[local_hits]
                        else:
                            diff = s_pt - opq_pos
                            proj = diff @ d_vec
                            perp2 = np.sum(diff * diff, axis=1) - proj * proj
                            hit_idx = np.flatnonzero(perp2 < opq_r2 - 1e-8)
                            hit_perp2 = perp2[hit_idx]
                            hit_proj = proj[hit_idx]
                        for h_pos, hi in enumerate(hit_idx.tolist()):
                            hc = math.sqrt(max(0.0, float(opq_r2[hi] - hit_perp2[h_pos])))
                            t_in = -float(hit_proj[h_pos]) - hc
                            t_out = -float(hit_proj[h_pos]) + hc
                            if t_out <= 0.0 or t_in >= L_tot:
                                continue
                            next_spans: list[tuple[float, float]] = []
                            for sa_t, sb_t in visible_spans:
                                if t_out <= sa_t or t_in >= sb_t:
                                    next_spans.append((sa_t, sb_t))
                                else:
                                    if sa_t < t_in - 1e-5:
                                        next_spans.append((sa_t, min(sb_t, t_in)))
                                    if t_out + 1e-5 < sb_t:
                                        next_spans.append((max(sa_t, t_out), sb_t))
                            visible_spans = next_spans
                            if not visible_spans:
                                break
                    if not visible_spans:
                        continue

                    vr, vg, vb = _hex_to_rgb(vec_spec.hex_colors[vi])
                    v_rgba = (vr, vg, vb, 255)
                    for sa_t, sb_t in visible_spans:
                        if sb_t - sa_t <= 1e-4:
                            continue
                        p_a3 = s_pt + d_vec * sa_t
                        p_b3 = s_pt + d_vec * sb_t
                        has_head = sb_t > L_shaft + 1e-4
                        head_start_t = max(sa_t, L_shaft) if has_head else sb_t
                        p_base3 = s_pt + d_vec * head_start_t
                        pts_v = np.vstack([p_a3, p_base3, p_b3])
                        vx_a, vy_a, vz_a, vps_a, vv_a = _proj_pts(pts_v)
                        if not (vv_a[0] and vv_a[1] and vv_a[2]):
                            continue
                        ps_mid = 0.5 * (float(vps_a[0]) + float(vps_a[2]))
                        has_shaft = (head_start_t - sa_t) > 1e-4
                        sw_px = max(2, int(round(2.0 * float(vec_spec.shaft_radii[vi]) * ps_mid))) if has_shaft else 0
                        if has_head:
                            head_len_tot = max(1e-6, L_tot - L_shaft)
                            head_r_full = float(vec_spec.head_radii[vi])
                            frac_start = max(0.0, min(1.0, (L_tot - head_start_t) / head_len_tot))
                            frac_tip = max(0.0, min(1.0, (L_tot - sb_t) / head_len_tot))
                            hr_base_px = max(2.0, head_r_full * frac_start * float(vps_a[1]))
                            hr_tip_px = max(0.0, head_r_full * frac_tip * float(vps_a[2]))
                        else:
                            hr_base_px = 0.0
                            hr_tip_px = 0.0
                        draw_items.append((
                            float(0.5 * (vz_a[0] + vz_a[2])),
                            3,
                            (
                                "vec_arrow",
                                float(vx_a[0]),
                                float(vy_a[0]),
                                float(vx_a[1]),
                                float(vy_a[1]),
                                float(vx_a[2]),
                                float(vy_a[2]),
                                sw_px,
                                hr_base_px,
                                hr_tip_px,
                                v_rgba,
                            ),
                        ))

    draw_items.sort(key=lambda item: (item[0], item[1]))

    # Two-phase render: draw vector segments onto `draw`, flushing before compositing sprites
    bond_col_cache: dict[tuple[str, int], tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = {}
    simple_drag_bonds = bool(interactive and len(self.bond_i) > 150)
    fast_drag_scene = bool(interactive and len(self.positions) > 250)
    for _z, _ord, payload in draw_items:
        tag = payload[0]
        if tag == "cell":
            _, px0, py0, px1, py1, w, c_rgba = payload
            draw.line((px0, py0, px1, py1), fill=c_rgba, width=w)
        elif tag == "bond":
            _, px0, py0, px1, py1, bw, b_hex, b_alpha = payload
            if float(b_alpha) <= 0.01:
                continue
            a_u8 = max(8, min(255, int(round(255.0 * b_alpha))))
            cached_cols = bond_col_cache.get((b_hex, a_u8))
            if cached_cols is None:
                br, bg_c, bb, _ = _shade_rgba_tuple(b_hex, 0.90)
                hr, hg, hb, _ = _shade_rgba_tuple(b_hex, 1.0, mix_white=0.45)
                cached_cols = ((br, bg_c, bb, a_u8), (hr, hg, hb, a_u8))
                bond_col_cache[(b_hex, a_u8)] = cached_cols
            body_col, hi_col = cached_cols
            draw.line((px0, py0, px1, py1), fill=body_col, width=bw)
            if not simple_drag_bonds:
                r_cap = bw * 0.45
                if r_cap >= 1.2:
                    draw.ellipse((px0 - r_cap, py0 - r_cap, px0 + r_cap, py0 + r_cap), fill=body_col)
                    draw.ellipse((px1 - r_cap, py1 - r_cap, px1 + r_cap, py1 + r_cap), fill=body_col)
                if bw >= 3:
                    off = max(0.8, bw * 0.16)
                    draw.line(
                        (px0 - off, py0 - off, px1 - off, py1 - off),
                        fill=hi_col,
                        width=max(1, int(round(bw * 0.28))),
                    )
        elif tag == "dashed_bond":
            _, px0, py0, px1, py1, bw, d_rgba = payload
            if fast_drag_scene:
                draw.line((px0, py0, px1, py1), fill=d_rgba, width=bw)
            else:
                _draw_dashed_segment(draw, (px0, py0), (px1, py1), fill=d_rgba, width=bw, dash_px=7.0, gap_px=5.0)
        elif tag == "poly_face" or tag == "iso_face":
            _, poly2d, f_rgba = payload
            if len(f_rgba) == 4 and f_rgba[3] < 255:
                if f_rgba[3] <= 0 or not poly2d:
                    continue
                xs = [pt[0] for pt in poly2d]
                ys = [pt[1] for pt in poly2d]
                x0 = max(0, int(math.floor(min(xs))) - 1)
                y0 = max(0, int(math.floor(min(ys))) - 1)
                x1 = min(frame.width, int(math.ceil(max(xs))) + 2)
                y1 = min(frame.height, int(math.ceil(max(ys))) + 2)
                if x1 > x0 and y1 > y0:
                    ov = Image.new("RGBA", (x1 - x0, y1 - y0), (0, 0, 0, 0))
                    ov_d = ImageDraw.Draw(ov, "RGBA")
                    ov_d.polygon([(px - x0, py - y0) for px, py in poly2d], fill=f_rgba)
                    frame.alpha_composite(ov, (x0, y0))
            else:
                draw.polygon(poly2d, fill=f_rgba)
        elif tag == "poly_edge":
            _, px0, py0, px1, py1, e_rgba = payload
            draw.line((px0, py0, px1, py1), fill=e_rgba, width=1)
        elif tag == "cell_vec":
            _, px0, py0, px1, py1, aw, v_rgba, v_lbl = payload
            draw.line((px0, py0, px1, py1), fill=v_rgba, width=aw)
            dv2 = math.hypot(px1 - px0, py1 - py0)
            if dv2 >= 8.0:
                ux, uy = (px1 - px0) / dv2, (py1 - py0) / dv2
                perp_x, perp_y = -uy, ux
                hl = max(6.0, aw * 2.6)
                hw = max(3.5, aw * 1.4)
                draw.polygon(
                    [
                        (px1 + ux * 2.0, py1 + uy * 2.0),
                        (px1 - ux * hl + perp_x * hw, py1 - uy * hl + perp_y * hw),
                        (px1 - ux * hl - perp_x * hw, py1 - uy * hl - perp_y * hw),
                    ],
                    fill=v_rgba,
                )
            vfont = _load_overlay_font(max(11, aw * 4))
            if vfont is not None:
                draw.text((px1 + 5.0, py1 - 8.0), v_lbl, font=vfont, fill=v_rgba)
        elif tag == "vec_arrow":
            _, px0, py0, bx0, by0, tx0, ty0, sw_px, hr_base_px, hr_tip_px, v_rgba = payload
            if sw_px > 0:
                draw.line((px0, py0, bx0, by0), fill=v_rgba, width=sw_px)
            if hr_base_px > 0.0:
                dv2 = math.hypot(tx0 - bx0, ty0 - by0)
                if dv2 >= 1.5:
                    ux, uy = (tx0 - bx0) / dv2, (ty0 - by0) / dv2
                    perp_x, perp_y = -uy, ux
                    if hr_tip_px > 0.25:
                        draw.polygon(
                            [
                                (bx0 + perp_x * hr_base_px, by0 + perp_y * hr_base_px),
                                (tx0 + perp_x * hr_tip_px, ty0 + perp_y * hr_tip_px),
                                (tx0 - perp_x * hr_tip_px, ty0 - perp_y * hr_tip_px),
                                (bx0 - perp_x * hr_base_px, by0 - perp_y * hr_base_px),
                            ],
                            fill=v_rgba,
                        )
                    else:
                        draw.polygon(
                            [
                                (tx0, ty0),
                                (bx0 + perp_x * hr_base_px, by0 + perp_y * hr_base_px),
                                (bx0 - perp_x * hr_base_px, by0 - perp_y * hr_base_px),
                            ],
                            fill=v_rgba,
                        )
                else:
                    r_end = max(hr_base_px, hr_tip_px)
                    cx_e = 0.5 * (bx0 + tx0) if hr_tip_px > 0.25 else tx0
                    cy_e = 0.5 * (by0 + ty0) if hr_tip_px > 0.25 else ty0
                    draw.ellipse((cx_e - r_end, cy_e - r_end, cx_e + r_end, cy_e + r_end), fill=v_rgba)
        else:
            _, sx, sy, diam_px, idx, bucket = payload
            s_key = self._sprite_keys[idx] if idx < len(self._sprite_keys) else self.symbols[idx]
            sprite = self._get_sprite(s_key, diam_px, bucket, interactive=interactive)
            if sprite is not None:
                a_scale = float(self.atom_alphas[idx]) if idx < len(self.atom_alphas) else 1.0
                _blit_rgba(
                    frame,
                    sprite,
                    int(round(sx - diam_px * 0.5)),
                    int(round(sy - diam_px * 0.5)),
                    alpha_scale=a_scale,
                )
                if self.show_selection_highlight and idx in self.selected_atoms and diam_px >= 6:
                    r_ring = diam_px * 0.5 + 1.5
                    draw.ellipse(
                        (sx - r_ring, sy - r_ring, sx + r_ring, sy + r_ring),
                        outline=(45, 212, 191, 240),
                        width=max(2, min(4, int(round(diam_px * 0.08)))),
                    )
                if self.show_labels and diam_px >= 10 and not fast_drag_scene:
                    lbl = atom_label(idx, self.symbols[idx])
                    px_font = max(9, min(15, int(round(diam_px * (0.31 if len(lbl) >= 3 else 0.36)))))
                    lfont = _load_overlay_font(px_font)
                    if lfont is not None:
                        bbox = draw.textbbox((0, 0), lbl, font=lfont)
                        tw_l = bbox[2] - bbox[0]
                        th_l = bbox[3] - bbox[1]
                        ar, ag, ab = _hex_to_rgb(self.colors[idx])
                        alum = 0.299 * ar + 0.587 * ag + 0.114 * ab
                        tfill = (15, 23, 42, 245) if alum > 155.0 else (248, 250, 252, 245)
                        tstroke = (248, 250, 252, 210) if alum > 155.0 else (15, 23, 42, 225)
                        draw.text(
                            (sx - tw_l * 0.5 - bbox[0], sy - th_l * 0.5 - bbox[1]),
                            lbl,
                            font=lfont,
                            fill=tfill,
                            stroke_width=1,
                            stroke_fill=tstroke,
                        )

    # Composite / align camera frame onto canvas and draw crisp border (+ dark margin mask if show_output_mask)
    fx0 = int(round((rw - fw_i) * 0.5))
    fy0 = int(round((rh - fh_i) * 0.5))
    if self.show_output_mask:
        sub_frame = img.crop((fx0, fy0, fx0 + fw_i, fy0 + fh_i))
    else:
        sub_frame = frame

    if include_overlays and self.show_measure_overlay and len(self.selection_order) in (2, 3, 4):
        render_measurement_callout_overlay(
            sub_frame,
            self,
            self.selection_order,
            res_w,
            res_h,
            dark_backdrop=self.dark_backdrop,
        )

    if include_overlays and self.annotations:
        render_annotations_overlay(
            sub_frame,
            self,
            res_w,
            res_h,
            dark_backdrop=self.dark_backdrop,
        )

    if include_overlays and self.show_scale_bar:
        render_scale_bar_overlay(
            sub_frame,
            self.ortho_scale,
            res_w,
            res_h,
            dark_backdrop=self.dark_backdrop,
            vp=self,
        )

    if include_overlays and self.colormap_info is not None:
        cmap_name, z_lo, z_hi = self.colormap_info[:3]
        cb_title = str(self.colormap_info[3]) if len(self.colormap_info) > 3 else "Z (Å)"
        render_colorbar_overlay(
            sub_frame,
            cmap_name,
            z_lo,
            z_hi,
            title=cb_title,
            dark_backdrop=self.dark_backdrop,
            colorbar_pos=self.colorbar_pos,
        )

    if include_overlays and self.show_legend:
        render_legend_overlay(
            sub_frame,
            self,
            res_w,
            res_h,
            dark_backdrop=self.dark_backdrop,
        )

    if include_overlays and self.show_axes:
        render_reference_axes_overlay(
            sub_frame,
            self.quat,
            axes_pos=self.axes_pos,
            show_labels=self.axes_labels,
            dark_backdrop=self.dark_backdrop,
            cell_vecs=self.cell_vecs if self.has_cell else None,
        )

    img.paste(sub_frame, (fx0, fy0))
    if self.show_output_mask:
        mask_ov = Image.new("RGBA", (rw, rh), (0, 0, 0, 0))
        m_draw = ImageDraw.Draw(mask_ov, "RGBA")
        m_col = (10, 12, 16, 155)
        fx1, fy1 = fx0 + fw_i, fy0 + fh_i
        if fy0 > 0:
            m_draw.rectangle((0, 0, rw, fy0), fill=m_col)
        if fy1 < rh:
            m_draw.rectangle((0, fy1, rw, rh), fill=m_col)
        if fx0 > 0:
            m_draw.rectangle((0, fy0, fx0, fy1), fill=m_col)
        if fx1 < rw:
            m_draw.rectangle((fx1, fy0, rw, fy1), fill=m_col)
        img.alpha_composite(mask_ov)
        outer_draw = ImageDraw.Draw(img, "RGBA")
        outer_draw.rectangle(
            (fx0, fy0, fx0 + fw_i - 1, fy0 + fh_i - 1),
            outline=(20, 184, 166, 235),
            width=2,
        )
    else:
        outer_draw = ImageDraw.Draw(img, "RGBA")
        outer_draw.rectangle(
            (fx0, fy0, fx0 + fw_i - 1, fy0 + fh_i - 1),
            outline=border_col,
            width=1,
        )
    if rw != cw or rh != ch:
        img = img.resize((cw, ch), Image.Resampling.BILINEAR)
    return img

__all__ = [
    "_HAS_PIL",
    "_apply_thin_outline",
    "_blit_rgba",
    "_draw_dashed_segment",
    "_hex_to_rgb",
    "_hex_to_rgb01",
    "_interactive_lod_scale",
    "_load_overlay_font",
    "_make_legend_orb_patch",
    "_needs_dark_rim_outline",
    "_needs_light_outline",
    "_overlay_scale",
    "_parse_offset_frac",
    "_shade_hex",
    "_shade_rgba_tuple",
    "atom_label",
    "build_sphere_sprite",
    "choose_scale_bar_angstrom",
    "collect_legend_entries",
    "colormap_info_from_meta",
    "compose_dual_view_panel",
    "compose_multi_panel_strip",
    "compute_annotation_arc_points",
    "compute_annotation_visual",
    "compute_z_colormap_colors",
    "normalize_annotations_list",
    "render_annotations_overlay",
    "render_atom_labels_and_selection_overlay",
    "render_colorbar_overlay",
    "render_emitter_glow_underlay",
    "render_legend_overlay",
    "render_measurement_callout_overlay",
    "render_reference_axes_overlay",
    "render_scale_bar_overlay",
    "render_viewport_scene_image",
]
