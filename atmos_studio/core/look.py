"""Headless semantic visual inspection (``atmos look``) with 2x2 physics-annotated contact sheets.

Renders a compact, low-vision-token 2x2 contact sheet (Top / Side / Iso / Focus Zoom)
headlessly using ``ViewportScene.render_image`` (zero display and zero Blender required),
overlays deterministic physics-diagnostic markers projected via ``project_point_px``,
and optionally writes schema-v1.0 ``.style.json`` / ``.view.json`` files for one-shot
Blender Cycles promotion with geometric parity (IoU >= 0.97).
"""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from atmos_studio.core.adsorbates import expand_adsorbate_indices
from atmos_studio.core.atom_display import (
    HIDDEN_ALPHA,
    UNITED_ATOM_CARBON_SCALE,
    AtomDisplay,
    apply_atom_display,
    parse_slice_z,
    top_slab_indices,
)
from atmos_studio.core.diagnostics import classify_system, diagnose_structure
from atmos_studio.core.framing import (
    SIDE_AXIS_CHOICES,
    auto_vacuum_crop,
    choose_side_axis,
    explicit_crop_margins,
    parse_crop_z,
)
from atmos_studio.core.render_cmd import build_render_argv, dimers_to_flag, format_command
from atmos_studio.core.schema import SCHEMA_VERSION, validate_style_dict, validate_view_dict

if TYPE_CHECKING:
    from PIL import Image, ImageDraw
    from atmos_studio.viewport3d import ViewportScene


def _load_builtin_style(name: str = "default") -> dict[str, Any]:
    """Load a bundled style JSON (PyInstaller-safe)."""
    import sys

    candidates = [
        Path(__file__).resolve().parent.parent / "styles" / f"{name}.json",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "atmos_studio" / "styles" / f"{name}.json")
    for p in candidates:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return {"schema_version": SCHEMA_VERSION, "name": name}


_COLOR_BG = (17, 21, 28, 255)
_COLOR_DIVIDER = (52, 62, 78, 255)
_COLOR_BANNER = (20, 25, 34, 255)
_COLOR_ERR = (224, 79, 95, 255)
_COLOR_WARN = (230, 159, 43, 255)
_COLOR_OK = (46, 158, 149, 255)
_COLOR_TEXT = (241, 245, 249, 255)
_COLOR_PILL_BG = (15, 20, 28, 215)


def live_sync_path() -> Path:
    """Return path to the lightweight CLI/MCP -> Desktop GUI live-sync trigger file."""
    return Path.home() / ".atmos" / "live_sync.json"


def write_live_sync_trigger(
    input_path: Path,
    *,
    style_path: Path | None = None,
    view_path: Path | None = None,
    target_path: Path | None = None,
) -> Path:
    """Atomically write a live-sync notification JSON for an open ATMOS Studio GUI window."""
    target = Path(target_path).expanduser().resolve() if target_path is not None else live_sync_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "pid": int(os.getpid()),
        "ts": float(time.time()),
        "input": str(Path(input_path).expanduser().resolve()),
        "style": str(Path(style_path).expanduser().resolve()) if style_path else None,
        "view": str(Path(view_path).expanduser().resolve()) if view_path else None,
    }
    fd, tmp_name = tempfile.mkstemp(prefix=".live_sync_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, separators=(",", ":"))
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def build_auto_style(
    neutral: dict[str, Any],
    sys_class: str,
    *,
    base_style_name: str = "default",
    source_path: Path | None = None,
) -> dict[str, Any]:
    """Build a schema-v1.0-valid style dictionary tailored to ``sys_class``."""
    style = copy.deepcopy(_load_builtin_style(base_style_name))
    style["schema_version"] = SCHEMA_VERSION
    elements = style.setdefault("elements", {})
    bonds = style.setdefault("bonds", {})
    cell_cfg = style.setdefault("cell", {})
    poly = style.setdefault("polyhedra", {})

    if sys_class == "slab_adsorbate":
        elements["radius_mode"] = "vdw"
        elements["radius_scale"] = 0.88
        bonds["enabled"] = True
        bonds["mode"] = "table"
        cell_cfg["enabled"] = True
    elif sys_class == "oxide_crystal":
        elements["radius_mode"] = "covalent"
        elements["radius_scale"] = 0.90
        bonds["enabled"] = True
        bonds["mode"] = "auto"
        poly["enabled"] = True
        poly.setdefault("alpha", 0.38)
        cell_cfg["enabled"] = bool(neutral.get("has_cell", False))
    elif sys_class == "volumetric":
        elements["radius_mode"] = "vdw"
        elements["radius_scale"] = 0.85
        bonds["enabled"] = True
        bonds["mode"] = "auto"
        vol = neutral.get("volumetric") or {}
        vmax = max(abs(float(vol.get("value_max", 0.05))), abs(float(vol.get("value_min", -0.05))))
        iso_val = round(max(1e-4, vmax * 0.12), 5)
        iso_entry: dict[str, Any] = {
            "enabled": True,
            "isovalue": iso_val,
            "dual": bool(float(vol.get("value_min", 0.0)) < -1e-6),
            "pos_color": "#2B8C9E",
            "neg_color": "#A63A50",
            "alpha": 0.48,
            "style": "translucent",
        }
        if source_path is not None:
            iso_entry["file"] = str(Path(source_path).expanduser().resolve())
        style["isosurfaces"] = [iso_entry]
    elif sys_class == "molecule":
        elements["radius_mode"] = "covalent"
        elements["radius_scale"] = 0.95
        bonds["enabled"] = True
        bonds["mode"] = "auto"
        cell_cfg["enabled"] = bool(neutral.get("has_cell", False))
    else:
        # slab or bulk_crystal
        elements["radius_mode"] = "covalent"
        elements["radius_scale"] = 0.92
        bonds["enabled"] = True
        bonds["mode"] = "auto"
        cell_cfg["enabled"] = bool(neutral.get("has_cell", False))

    return validate_style_dict(style)


def _select_focus_target(
    neutral: dict[str, Any],
    diag: dict[str, Any] | None,
    focus_atoms: list[int] | None,
) -> tuple[list[int], str]:
    """Select atom indices and label for the 4th (Focus Zoom) panel."""
    n = len(neutral.get("symbols", []))
    if n == 0:
        return [], "Focus"

    if focus_atoms:
        valid = [int(i) for i in focus_atoms if 0 <= int(i) < n]
        if valid:
            return valid, "Focus (Target)"

    if diag and diag.get("issues"):
        for issue in diag["issues"]:
            atoms = [int(i) for i in issue.get("atoms", []) if 0 <= int(i) < n]
            if atoms:
                return atoms, f"Focus ({issue.get('code', 'Issue')})"

    geom = (diag or {}).get("geometry") or {}
    ads = [i for i in expand_adsorbate_indices(geom) if 0 <= i < n]
    if ads:
        return ads, "Focus (Adsorbate)"

    return [], "Focus (Zoom)"


def _revealed_contact_atoms(
    scene: ViewportScene, diag: dict[str, Any] | None, focus_atoms: list[int] | None
) -> tuple[np.ndarray, np.ndarray]:
    """Hidden atoms the Focus panel has to draw, and the heavy atoms its revealed hydrogens are bonded to.

    Only atoms named by an issue or by the caller count. The fallback target, a whole adsorbate, does not, since
    revealing it would undo ``hide_h`` for the entire panel.
    """
    n = len(scene.positions)
    named = {int(i) for issue in (diag or {}).get("issues") or [] for i in issue.get("atoms", [])}
    named |= {int(i) for i in focus_atoms or []}
    revealed = np.array(sorted(i for i in named if 0 <= i < n and scene.atom_alphas[i] <= HIDDEN_ALPHA), dtype=np.int64)
    is_h = np.array([s == "H" for s in scene.symbols], dtype=bool)
    from_revealed_h = np.zeros(n, dtype=bool)
    from_revealed_h[revealed] = True
    from_revealed_h &= is_h
    bi, bj = scene.bond_i, scene.bond_j
    if from_revealed_h.any() and len(bi) == 0:
        from atmos_studio.core.adsorbates import bonded_pairs

        bi, bj = bonded_pairs(
            scene.symbols,
            scene.positions,
            cell=scene.cell_vecs if scene.has_cell else None,
            pbc=scene.pbc,
        )
    hosts = np.concatenate([bj[from_revealed_h[bi] & ~is_h[bj]], bi[from_revealed_h[bj] & ~is_h[bi]]])
    return revealed, np.unique(hosts).astype(np.int64)


def _render_borderless_tile(
    scene: ViewportScene,
    tile_w: int,
    tile_h: int,
) -> tuple[Any, int, int]:
    """Render ``scene`` into an exact ``tile_w x tile_h`` RGBA image matching ``project_point_px``."""
    from PIL import Image

    pad_req = 14
    cw = tile_w + pad_req
    ch = tile_h + pad_req
    prev_mask = scene.show_output_mask
    scene.show_output_mask = False
    try:
        full_img = scene.render_image(cw, ch, tile_w, tile_h, interactive=False)
    finally:
        scene.show_output_mask = prev_mask

    pad = min(14.0, min(cw, ch) * 0.12)
    scale = max(1e-4, min((cw - pad) / max(1, tile_w), (ch - pad) / max(1, tile_h)))
    fw_i = max(4, int(round(tile_w * scale)))
    fh_i = max(4, int(round(tile_h * scale)))
    fx0 = int(round((cw - fw_i) * 0.5))
    fy0 = int(round((ch - fh_i) * 0.5))
    tile = full_img.crop((fx0, fy0, fx0 + fw_i, fy0 + fh_i))
    if tile.size != (tile_w, tile_h):
        # Pad/center without rescaling so project_point_px stays exact within (fw_i, fh_i)
        canvas = Image.new("RGBA", (tile_w, tile_h), (36, 40, 48, 255))
        ox = (tile_w - fw_i) // 2
        oy = (tile_h - fh_i) // 2
        canvas.paste(tile, (ox, oy))
        return canvas, fw_i, fh_i
    return tile, fw_i, fh_i


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int, int],
    width: int = 2,
    dash_px: float = 6.0,
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    steps = max(1, int(dist / (dash_px * 1.8)))
    for k in range(steps):
        t0 = k / steps
        t1 = min(1.0, (k + 0.55) / steps)
        draw.line(
            (p0[0] + dx * t0, p0[1] + dy * t0, p0[0] + dx * t1, p0[1] + dy * t1),
            fill=color,
            width=width,
        )


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font: Any,
    *,
    bg: tuple[int, int, int, int] = _COLOR_PILL_BG,
    fg: tuple[int, int, int, int] = _COLOR_TEXT,
    border: tuple[int, int, int, int] | None = None,
    pad_x: int = 5,
    pad_y: int = 2,
    tile_w: int = 384,
    tile_h: int = 368,
    placed_rects: list[tuple[int, int, int, int]] | None = None,
) -> tuple[int, int, int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    rw = tw + pad_x * 2
    rh = th + pad_y * 2
    x0 = max(3, min(tile_w - rw - 3, int(round(x))))
    y0 = max(3, min(tile_h - rh - 3, int(round(y))))
    if placed_rects:
        for _attempt in range(8):
            overlap = any(
                not (x0 + rw + 2 <= rx0 or x0 >= rx1 + 2 or y0 + rh + 2 <= ry0 or y0 >= ry1 + 2)
                for (rx0, ry0, rx1, ry1) in placed_rects
            )
            if not overlap:
                break
            step = (rh + 4) if (_attempt % 2 == 0) else -(rh + 4) * ((_attempt // 2) + 1)
            y0 = max(3, min(tile_h - rh - 3, y0 + step))
    rect = (x0, y0, x0 + rw, y0 + rh)
    if placed_rects is not None:
        placed_rects.append(rect)
    draw.rounded_rectangle(
        rect,
        radius=4,
        fill=bg,
        outline=border,
        width=1 if border else 0,
    )
    draw.text((x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]), text, font=font, fill=fg)
    return rect


def _overlay_physics_markers(
    tile: Any,
    scene: ViewportScene,
    fw_i: int,
    fh_i: int,
    diag: dict[str, Any] | None,
    *,
    panel_title: str,
    is_side_panel: bool = False,
    show_labels: bool = False,
) -> Any:
    """Paint deterministic physics diagnostic rings, lines, brackets, and title pill on ``tile``."""
    from PIL import Image, ImageDraw
    from atmos_studio.viewport3d import _load_overlay_font, atom_label

    tw, th = tile.size
    ox = (tw - fw_i) * 0.5
    oy = (th - fh_i) * 0.5
    overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    font_sm = _load_overlay_font(max(10, int(round(min(tw, th) * 0.032))))
    font_title = _load_overlay_font(max(11, int(round(min(tw, th) * 0.036))))
    placed: list[tuple[int, int, int, int]] = []

    if diag and diag.get("issues") and len(scene.positions) > 0:
        annotated_atoms: set[int] = set()
        for issue in diag["issues"]:
            code = str(issue.get("code", ""))
            sev = str(issue.get("severity", "warn"))
            col = _COLOR_ERR if sev == "error" else _COLOR_WARN
            atoms = [int(a) for a in issue.get("atoms", []) if 0 <= int(a) < len(scene.positions)]
            proj_pts: list[tuple[int, float, float, float]] = []
            for a_idx in atoms:
                pr = scene.project_point_px(scene.positions[a_idx], float(fw_i), float(fh_i), tw, th)
                if pr is None:
                    continue
                sx = pr[0] + ox
                sy = pr[1] + oy
                rad_px = max(7.0, float(scene.radii[a_idx]) * pr[2]) if a_idx < len(scene.radii) else 9.0
                if -20 <= sx <= tw + 20 and -20 <= sy <= th + 20:
                    proj_pts.append((a_idx, sx, sy, rad_px))

            # Draw rings around every flagged atom
            ring_w = 3 if sev == "error" else 2
            for a_idx, sx, sy, rad_px in proj_pts:
                r_ring = min(max(10.0, rad_px + 4.0), min(tw, th) * 0.16)
                draw.ellipse(
                    (sx - r_ring, sy - r_ring, sx + r_ring, sy + r_ring),
                    outline=col,
                    width=ring_w,
                )
                if show_labels and a_idx not in annotated_atoms:
                    annotated_atoms.add(a_idx)
                    lbl = atom_label(a_idx, scene.symbols[a_idx])
                    _draw_pill(
                        draw,
                        sx + r_ring + 3,
                        sy - 9,
                        lbl,
                        font_sm,
                        bg=_COLOR_PILL_BG,
                        fg=col,
                        border=col,
                        tile_w=tw,
                        tile_h=th,
                        placed_rects=placed,
                    )

            # Clash-specific connector & distance readout
            if code in ("CLASH", "HH_CONTACT") and len(proj_pts) >= 2:
                _a0, x0, y0, _r0 = proj_pts[0]
                _a1, x1, y1, _r1 = proj_pts[1]
                val = issue.get("value")
                d_txt = f"{val:.2f} A" if isinstance(val, (int, float)) else code
                if issue.get("across_pbc"):
                    _draw_pill(
                        draw,
                        x0 - 24,
                        y0 - 26,
                        f"PBC {d_txt}",
                        font_sm,
                        bg=(140, 28, 38, 225),
                        fg=_COLOR_TEXT,
                        border=_COLOR_ERR,
                        tile_w=tw,
                        tile_h=th,
                        placed_rects=placed,
                    )
                else:
                    _draw_dashed_line(draw, (x0, y0), (x1, y1), _COLOR_ERR, width=2)
                    _draw_pill(
                        draw,
                        0.5 * (x0 + x1) - 20,
                        0.5 * (y0 + y1) - 18,
                        d_txt,
                        font_sm,
                        bg=(140, 28, 38, 225),
                        fg=_COLOR_TEXT,
                        border=_COLOR_ERR,
                        tile_w=tw,
                        tile_h=th,
                        placed_rects=placed,
                    )
            elif code == "VACUUM_THIN" and is_side_panel:
                # Project actual vacuum gap along c-axis onto the Side panel right margin
                val = issue.get("value", 0.0)
                thresh = issue.get("threshold", 10.0)
                bx = tw - 14
                by0 = int(th * 0.14)
                by1 = int(th * 0.42)
                if scene.has_cell and len(scene.positions) > 0:
                    try:
                        c_vec = np.asarray(scene.cell_vecs[2], dtype=np.float64)
                        c_len = float(np.linalg.norm(c_vec))
                        if c_len > 1e-6:
                            c_u = c_vec / c_len
                            rel_p = scene.positions - scene.origin
                            proj_c = rel_p @ c_u
                            z_lo, z_hi = float(np.min(proj_c)), float(np.max(proj_c))
                            gap_bot = max(0.0, z_lo)
                            gap_top = max(0.0, c_len - z_hi)
                            mid_xy = scene.origin + 0.5 * (scene.cell_vecs[0] + scene.cell_vecs[1])
                            if gap_bot >= gap_top:
                                p_a = mid_xy
                                p_b = mid_xy + c_u * z_lo
                            else:
                                p_a = mid_xy + c_u * z_hi
                                p_b = mid_xy + c_vec
                            pa = scene.project_point_px(p_a, float(fw_i), float(fh_i), tw, th)
                            pb = scene.project_point_px(p_b, float(fw_i), float(fh_i), tw, th)
                            if pa is not None and pb is not None:
                                y_a = int(round(max(24.0, min(th - 12.0, pa[1] + oy))))
                                y_b = int(round(max(24.0, min(th - 12.0, pb[1] + oy))))
                                if abs(y_b - y_a) >= 12:
                                    by0, by1 = min(y_a, y_b), max(y_a, y_b)
                    except (ValueError, TypeError, ZeroDivisionError):
                        pass
                _draw_dashed_line(draw, (bx, by0), (bx, by1), _COLOR_WARN, width=2)
                draw.line((bx - 6, by0, bx + 2, by0), fill=_COLOR_WARN, width=2)
                draw.line((bx - 6, by1, bx + 2, by1), fill=_COLOR_WARN, width=2)
                _draw_pill(
                    draw,
                    bx - 108,
                    int(0.5 * (by0 + by1)) - 10,
                    f"Vac {val:.1f}<{thresh:.0f} A",
                    font_sm,
                    bg=(120, 76, 16, 225),
                    fg=_COLOR_TEXT,
                    border=_COLOR_WARN,
                    tile_w=tw,
                    tile_h=th,
                    placed_rects=placed,
                )

    # Panel title pill (top-left)
    _draw_pill(draw, 6, 6, panel_title, font_title, bg=_COLOR_PILL_BG, fg=_COLOR_TEXT, tile_w=tw, tile_h=th)
    return Image.alpha_composite(tile.convert("RGBA"), overlay)


def _draw_type_key(tile: Any, types: dict[str, dict[str, Any]]) -> None:
    """Color key for LAMMPS types, e.g. a swatch followed by ``4 C``, stacked along the right edge of ``tile``."""
    from PIL import ImageDraw
    from atmos_studio.viewport3d import _load_overlay_font

    draw = ImageDraw.Draw(tile, "RGBA")
    row = max(12, int(round(min(tile.size) * 0.042)))
    fit = (tile.size[1] - 48) // row  # below the panel title
    rows = [(item["color"], f"{key} {item['element']}") for key, item in types.items()]
    if len(rows) > fit:
        rows = rows[: fit - 1] + [(None, f"+{len(rows) - fit + 1}")]
    font = _load_overlay_font(max(9, int(row * 0.72)))
    x = tile.size[0] - int(row * 3.6)
    y = tile.size[1] - row * len(rows) - 6
    draw.rounded_rectangle((x - 5, y - 4, tile.size[0] - 4, tile.size[1] - 4), radius=4, fill=(15, 20, 28, 215))
    for color, label in rows:
        if color:
            draw.rectangle((x, y + 2, x + row - 5, y + row - 3), fill=color)
        draw.text((x + row, y), label, fill=(236, 242, 248, 255), font=font)
        y += row


def _draw_status_banner(
    canvas: Any,
    diag: dict[str, Any] | None,
    formula: str,
    n_atoms: int,
    banner_h: int,
    note: str = "",
) -> None:
    from PIL import ImageDraw
    from atmos_studio.viewport3d import _load_overlay_font

    w, h = canvas.size
    y0 = h - banner_h
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle((0, y0, w, h), fill=_COLOR_BANNER)
    draw.line((0, y0, w, y0), fill=_COLOR_DIVIDER, width=1)

    font = _load_overlay_font(max(11, int(round(banner_h * 0.46))))
    status = str((diag or {}).get("status", "ok")).lower()
    if status == "error":
        badge_txt, badge_col = "ERR", _COLOR_ERR
    elif status == "warn":
        badge_txt, badge_col = "WARN", _COLOR_WARN
    else:
        badge_txt, badge_col = "OK", _COLOR_OK

    # Status badge pill
    b_bbox = draw.textbbox((0, 0), badge_txt, font=font)
    bw = (b_bbox[2] - b_bbox[0]) + 12
    bh = max(16, banner_h - 10)
    by = y0 + (banner_h - bh) // 2
    draw.rounded_rectangle((8, by, 8 + bw, by + bh), radius=4, fill=badge_col)
    draw.text(
        (8 + 6 - b_bbox[0], by + (bh - (b_bbox[3] - b_bbox[1])) // 2 - b_bbox[1]),
        badge_txt,
        font=font,
        fill=(15, 20, 28, 255),
    )

    # Compact summary text
    issues = (diag or {}).get("issues") or []
    if not issues:
        sys_cls = str((diag or {}).get("system_class", "")).replace("_", " ")
        summary = f"{formula} ({n_atoms} atoms) | {sys_cls} | 0 physics issues"
    else:
        parts: list[str] = []
        for it in issues[:3]:
            code = str(it.get("code", "ISSUE"))
            lbls = "-".join(it.get("labels", [])[:2])
            val = it.get("value")
            unit = str(it.get("unit", ""))
            seg = code
            if lbls:
                seg += f" {lbls}"
            if isinstance(val, (int, float)):
                seg += f" {val:.2f}{unit}"
            parts.append(seg)
        extra = f" (+{len(issues) - 3} more)" if len(issues) > 3 else ""
        summary = f"{formula} ({n_atoms}) | " + " ; ".join(parts) + extra
    if note:
        summary += f" | {note}"
    avail = w - (8 + bw + 10) - 6
    width = draw.textlength(summary, font=font)
    if width > avail:
        font = _load_overlay_font(max(8, int(font.size * avail / width)))

    tx = 8 + bw + 10
    t_bbox = draw.textbbox((0, 0), summary, font=font)
    ty = y0 + (banner_h - (t_bbox[3] - t_bbox[1])) // 2 - t_bbox[1]
    draw.text((tx, ty), summary, font=font, fill=_COLOR_TEXT)


def run_look(
    input_path: Path,
    *,
    out_png: Path | None = None,
    auto_style: bool = True,
    check: bool = True,
    layout: str = "2x2",
    size: int = 768,
    view: str = "iso",
    focus_atoms: list[int] | None = None,
    dimers: str | bool | dict[str, Any] | None = None,
    style_path: Path | None = None,
    save_style: Path | None = None,
    save_view: Path | None = None,
    replicate: tuple[float, float, float] = (1, 1, 1),
    boundary: tuple[float, float, float, float, float, float] | None = None,
    index: int | str = -1,
    type_map: str | None = None,
    fmt: str | None = None,
    lammps_style: str | None = None,
    no_wrap: bool = False,
    unwrap: bool = False,
    sync_gui: bool = False,
    crop_z: str = "auto",
    side_axis: str = "auto",
    display: AtomDisplay | None = None,
) -> dict[str, Any]:
    """Execute semantic visual inspection and return compact JSON metadata + image path.

    ``crop_z`` (``auto | none | BOT,TOP | ZMIN:ZMAX``) tightens the Side, Iso and single-view cameras around the
    atoms; ``auto`` does so only when c-axis vacuum exceeds 40% of the cell. ``side_axis="auto"`` looks at slabs
    along whichever of a and b shows the wider cross-section. ``display`` defaults to ``AtomDisplay(slice_z="auto")``,
    which hides a sandwich's top slab in the Top panel only; a ``ZMIN:ZMAX`` slice applies to every panel.
    """
    from PIL import Image, ImageDraw
    from atmos_studio.viewport3d import ViewportScene, preset_to_quat

    t_start = time.perf_counter()
    in_path = Path(input_path).expanduser().resolve()
    if not in_path.is_file():
        raise FileNotFoundError(f"Structure file not found: {in_path}")

    size_clamped = max(256, min(2048, int(size)))
    layout_norm = str(layout or "2x2").strip().lower()
    if layout_norm not in ("2x2", "single"):
        raise ValueError(f"Unsupported layout {layout!r}; expected '2x2' or 'single'.")
    crop_spec = parse_crop_z(crop_z)
    side_req = str(side_axis or "auto").strip().lower()
    if side_req not in SIDE_AXIS_CHOICES:
        raise ValueError(f"Unsupported side axis {side_axis!r}; expected one of {', '.join(SIDE_AXIS_CHOICES)}.")

    if (
        in_path.suffix.lower() == ".json"
        and all(abs(float(x) - 1.0) <= 1e-9 for x in replicate)
        and boundary is None
        and not no_wrap
        and not unwrap
        and not fmt
    ):
        loaded = json.loads(in_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            if not loaded:
                raise ValueError(f"Empty JSON trajectory list: {in_path}")
            idx_i = int(index) if isinstance(index, int) or (isinstance(index, str) and index.lstrip("-").isdigit()) else -1
            neutral = loaded[idx_i]
        elif isinstance(loaded, dict):
            neutral = loaded
        else:
            raise ValueError(f"Unexpected JSON root type in {in_path}: {type(loaded).__name__}")
    else:
        from atmos_studio.convert import convert_file

        with tempfile.TemporaryDirectory(prefix="atmos_look_") as td:
            idx_arg: int | str = int(index) if isinstance(index, str) and index.lstrip("-").isdigit() else index
            neutral = convert_file(
                input_path=in_path,
                output_json=Path(td) / "struct.json",
                fmt=fmt,
                type_map=type_map,
                lammps_style=lammps_style,
                replicate=tuple(replicate),
                wrap=(not no_wrap) and (not unwrap),
                index=idx_arg,
                boundary=boundary,
                unwrap=bool(unwrap),
            )

    diag = diagnose_structure(neutral) if check else None
    sys_class = str(diag["system_class"]) if diag else classify_system(neutral)

    if style_path is not None:
        style_dict = validate_style_dict(json.loads(Path(style_path).expanduser().read_text(encoding="utf-8")))
    elif auto_style:
        style_dict = build_auto_style(neutral, sys_class, source_path=in_path)
    else:
        style_dict = validate_style_dict(copy.deepcopy(_load_builtin_style("default")))

    if dimers is not None:
        from atmos_studio.core.dimers import merge_dimers_spec

        merged_d = merge_dimers_spec(style_dict.get("dimers"), dimers)
        if merged_d is not None:
            style_dict["dimers"] = merged_d
            style_dict = validate_style_dict(style_dict)

    display = display if display is not None else AtomDisplay(slice_z="auto")
    cut_top_slab = parse_slice_z(display.slice_z) == "auto"
    if cut_top_slab:
        display = replace(display, slice_z="none")
    neutral, display_info = apply_atom_display(neutral, display)

    # Build reusable ViewportScene once, then clone camera state per panel
    show_cell = bool(style_dict.get("cell", {}).get("enabled", True)) and bool(neutral.get("has_cell", False))
    scene = ViewportScene.from_neutral_dict(
        neutral,
        style=style_dict,
        show_cell=show_cell,
        show_axes=True,
        axes_labels=True,
        dark_backdrop=True,
        show_output_mask=False,
    )

    cell_vecs = scene.cell_vecs if scene.has_cell else None
    auto_margins, framing = auto_vacuum_crop(neutral)
    crop = auto_margins if crop_spec.mode == "auto" else explicit_crop_margins(crop_spec, scene.positions)
    if crop_spec.mode != "auto":
        framing.pop("skipped", None)
    framing["crop_z"] = [round(float(v), 3) for v in crop] if crop is not None else None
    banner_h = max(26, int(round(size_clamped * 0.042)))
    grid_h = size_clamped - banner_h
    iso_view_dict: dict[str, Any] | None = None
    full_alphas = scene.atom_alphas
    top_alphas = full_alphas
    hidden_note = ""
    # Without diagnostics there is no motif to read, so look for the sandwich directly.
    if cut_top_slab and (diag is None or diag["geometry"].get("motif") == "confined_sandwich"):
        top_slab = top_slab_indices(neutral)
        if len(top_slab) and (layout_norm != "single" or view == "c"):
            top_alphas = full_alphas.copy()
            top_alphas[top_slab] = 0.0
            hidden_note = " [top slab hidden]"
            display_info["top_panel_hidden_atoms"] = len(top_slab)
    type_key = (display_info.get("color_by") or {}).get("types")

    if layout_norm == "single":
        scene.atom_alphas = top_alphas
        tile_w, tile_h = size_clamped, grid_h
        q_v = preset_to_quat(view, cell_vecs)
        scene.fit_camera(q_v, aspect=tile_w / max(1, tile_h), crop_z=crop)
        iso_view_dict = validate_view_dict(scene.to_view_dict(1200, 1200))
        tile, fw_i, fh_i = _render_borderless_tile(scene, tile_w, tile_h)
        tile = _overlay_physics_markers(
            tile,
            scene,
            fw_i,
            fh_i,
            diag,
            panel_title=f"View ({view}){hidden_note}",
            is_side_panel=(view.lower() in ("a", "b", "side-oblique")),
            show_labels=True,
        )
        if type_key:
            _draw_type_key(tile, type_key)
        canvas = Image.new("RGBA", (size_clamped, size_clamped), _COLOR_BG)
        canvas.paste(tile, (0, 0))
    else:
        tile_w = size_clamped // 2
        tile_h = grid_h // 2
        aspect = tile_w / max(1, tile_h)
        focus_idx, focus_title = _select_focus_target(neutral, diag, focus_atoms)

        side = side_req
        if side == "auto":
            side = choose_side_axis(scene.positions, cell_vecs) if sys_class in ("slab", "slab_adsorbate") else "a"
        framing["side_axis"] = side
        panels: list[tuple[str, str, bool, bool]] = [
            ("c", f"Top (c){hidden_note}", False, False),
            (side, f"Side ({side})", True, False),
            ("iso", "Iso", False, False),
            ("focus", focus_title, False, True),
        ]
        rendered: list[Image.Image] = []
        orig_cell_edges = scene.cell_edges
        full_radii = scene.radii
        focus_alphas, focus_radii = full_alphas, full_radii
        revealed, hosts = _revealed_contact_atoms(scene, diag, focus_atoms)
        if len(revealed):
            focus_alphas = full_alphas.copy()
            focus_alphas[np.concatenate([revealed, hosts])] = 1.0
            if display.united_atom:
                # A CHx bead is wide enough to swallow its own C-H bonds, so draw these carbons at normal size.
                carbons = [i for i in hosts.tolist() if scene.symbols[i] == "C"]
                focus_radii = full_radii.copy()
                focus_radii[carbons] /= UNITED_ATOM_CARBON_SCALE
            display_info["focus_revealed_atoms"] = revealed.tolist()
        try:
            for preset_key, title, is_side, is_focus in panels:
                scene.show_axes = not is_focus
                scene.atom_alphas = focus_alphas if is_focus else top_alphas if preset_key == "c" else full_alphas
                if is_focus and focus_radii is not full_radii:
                    scene.radii = focus_radii
                scene.cell_edges = np.empty((0, 2, 3), dtype=np.float64) if is_focus else orig_cell_edges
                if not is_focus:
                    q_p = preset_to_quat(preset_key, cell_vecs)
                    scene.fit_camera(q_p, aspect=aspect, crop_z=None if preset_key == "c" else crop)
                    if preset_key == "iso":
                        iso_view_dict = validate_view_dict(scene.to_view_dict(1200, 1200))
                else:
                    base_preset = "side-oblique" if sys_class == "slab_adsorbate" else "iso"
                    q_f = preset_to_quat(base_preset, cell_vecs)
                    scene.fit_camera(q_f, aspect=aspect)
                    if focus_idx and len(scene.positions) > 0:
                        f_pts = scene.positions[focus_idx]
                        center = np.mean(f_pts, axis=0)
                        span = float(np.max(np.linalg.norm(f_pts - center, axis=1))) if len(f_pts) > 1 else 1.5
                        scene.target = center
                        scene.ortho_scale = max(5.5, min(scene.ortho_scale * 0.72, (span + 2.2) * 2.4))
                    else:
                        scene.zoom(1.65)
                t_img, fw_i, fh_i = _render_borderless_tile(scene, tile_w, tile_h)
                t_img = _overlay_physics_markers(
                    t_img,
                    scene,
                    fw_i,
                    fh_i,
                    diag,
                    panel_title=title,
                    is_side_panel=is_side,
                    show_labels=is_focus,
                )
                rendered.append(t_img)
        finally:
            scene.cell_edges = orig_cell_edges
            scene.atom_alphas = full_alphas
            scene.radii = full_radii

        if type_key:
            _draw_type_key(rendered[0], type_key)
        canvas = Image.new("RGBA", (size_clamped, size_clamped), _COLOR_BG)
        canvas.paste(rendered[0], (0, 0))
        canvas.paste(rendered[1], (tile_w, 0))
        canvas.paste(rendered[2], (0, tile_h))
        canvas.paste(rendered[3], (tile_w, tile_h))
        gdraw = ImageDraw.Draw(canvas, "RGBA")
        gdraw.line((tile_w, 0, tile_w, tile_h * 2), fill=_COLOR_DIVIDER, width=2)
        gdraw.line((0, tile_h, size_clamped, tile_h), fill=_COLOR_DIVIDER, width=2)

    syms = neutral.get("symbols", [])
    formula = str(diag["formula"]) if diag else f"{len(syms)} atoms"
    # A cropped panel no longer shows the vacuum, so state its true size in the caption.
    note = f"Lz {framing['cell_height_A']:.1f} A, vac {framing['gap_A']:.1f} A" if crop is not None and "gap_A" in framing else ""
    if display_info.get("hidden_h"):
        note = f"{note} | C-H hidden" if note else "C-H hidden"
    _draw_status_banner(canvas, diag, formula, len(syms), banner_h, note)

    if out_png is None:
        out_path = in_path.with_name(f"{in_path.stem}_look.png")
    else:
        out_path = Path(out_png).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG", optimize=True)

    saved_style_str: str | None = None
    saved_view_str: str | None = None
    if save_style is not None:
        sp = Path(save_style).expanduser().resolve()
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(style_dict, indent=2), encoding="utf-8")
        saved_style_str = str(sp)
    if save_view is not None and iso_view_dict is not None:
        vp = Path(save_view).expanduser().resolve()
        vp.parent.mkdir(parents=True, exist_ok=True)
        vp.write_text(json.dumps(iso_view_dict, indent=2), encoding="utf-8")
        saved_view_str = str(vp)

    if sync_gui:
        write_live_sync_trigger(
            in_path,
            style_path=Path(saved_style_str) if saved_style_str else style_path,
            view_path=Path(saved_view_str) if saved_view_str else None,
        )

    display_args: tuple[str, ...] = ()
    if not saved_style_str and style_path is None and auto_style:
        if sys_class == "slab_adsorbate":
            display_args = ("--atom-style", "vdw", "--bonds", "auto")
        elif sys_class == "oxide_crystal":
            display_args = ("--polyhedra", "auto")
    if hidden_note and layout_norm == "single":
        display = replace(display, slice_z="auto")
    display_args += tuple(display.to_args())
    # A saved style already contains the dimers, and a saved view already contains the cropped camera.
    dimers_flag = None if saved_style_str else dimers_to_flag(dimers)
    crop_flag: str | None = None
    if crop is not None and not saved_view_str:
        crop_flag = "auto" if crop_spec.mode == "auto" else str(crop_z)
    render_argv = build_render_argv(
        in_path,
        in_path.with_suffix(".png"),
        style=saved_style_str or (Path(style_path).expanduser().resolve() if style_path is not None else None),
        view=saved_view_str or (view if layout_norm == "single" else "iso"),
        display_args=display_args,
        dimers=dimers_flag,
        crop_z=crop_flag,
        fmt=fmt,
        type_map=type_map,
        lammps_style=lammps_style,
        replicate=replicate,
        boundary=boundary,
        index=index,
        no_wrap=no_wrap,
        unwrap=unwrap,
    )

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    result: dict[str, Any] = {
        "input": str(in_path),
        "image": str(out_path),
        "layout": layout_norm,
        "size": [size_clamped, size_clamped],
        "elapsed_ms": elapsed_ms,
        "system_class": sys_class,
        "pbc": [bool(x) for x in (neutral.get("pbc") or [False, False, False])[:3]],
        "recommended_render_cmd": format_command(render_argv),
        "recommended_render_argv": render_argv,
        "framing": framing,
    }
    if display_info:
        result["display"] = display_info
    if saved_style_str:
        result["saved_style"] = saved_style_str
    if saved_view_str:
        result["saved_view"] = saved_view_str
    scene_warnings = list(getattr(scene, "warnings", []) or [])
    if framing.get("skipped"):
        scene_warnings.append(f"Vacuum crop skipped: {framing['skipped']}; pass crop_z to set one")
    if type_key == {}:
        scene_warnings.append(
            "color_by lammps_type colored no visible atoms; a metal-containing substrate keeps its element colors"
        )
    if dimers is not None and dimers_flag is None and not saved_style_str:
        scene_warnings.append("recommended_render_cmd omits the dimers settings; use save_style to carry them over")
    if scene_warnings:
        result["warnings"] = scene_warnings
    if diag is not None:
        if scene_warnings:
            diag = dict(diag)
            diag["warnings"] = list(diag.get("warnings") or []) + scene_warnings
        result["diagnostics"] = diag
    return result
