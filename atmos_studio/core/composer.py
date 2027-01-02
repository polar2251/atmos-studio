"""Headless multi-panel journal figure composer (Qt/Blender-free).

Scans a folder of structure files or a multi-frame trajectory (NEB/MD), filters out
broken/clashing structures via ``diagnose_structure``, selects informative key frames,
locks a shared camera + style across all panels, and stitches publication-ready
``(a), (b), (c), (d)`` figures at 300 DPI.
"""

from __future__ import annotations

import copy
import logging
import math
from pathlib import Path
from typing import Any, Sequence

_LOG = logging.getLogger(__name__)

import numpy as np
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # Blender's embedded Python omits Pillow; image functions require host CPython.
    Image = ImageDraw = ImageFont = None  # type: ignore[assignment]

from atmos_studio.core.atom_display import AtomDisplay, apply_atom_display, drop_sliced_polyhedra, parse_slice_z
from atmos_studio.core.diagnostics import diagnose_structure
from atmos_studio.core.framing import CropSpec, explicit_crop_margins, parse_crop_z
from atmos_studio.core.schema import SCHEMA_VERSION, validate_style_dict

ALIGN_Z_CHOICES: tuple[str, ...] = ("none", "min", "center", "substrate")

_STRUCT_EXTS: frozenset[str] = frozenset(
    {".vasp", ".cif", ".xyz", ".extxyz", ".traj", ".json", ".data", ".lmp", ".pdb", ".poscar", ".contcar"}
)


def _load_font(size: int, bold: bool = False) -> Any:
    names = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    )
    for fn in names:
        try:
            return ImageFont.truetype(fn, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _is_structure_file(p: Path) -> bool:
    if not p.is_file() or p.name.startswith("."):
        return False
    low_name = p.name.lower()
    if low_name.endswith(".style.json") or low_name.endswith(".view.json") or low_name.endswith(".recipe.json"):
        return False
    if low_name.startswith(("poscar", "contcar")):
        return True
    return p.suffix.lower() in _STRUCT_EXTS


def _load_neutral_frames(
    path: Path, *, type_map: str | None = None, lammps_style: str | None = None, wrap: bool = True
) -> list[dict[str, Any]]:
    import json

    if path.suffix.lower() == ".json":
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            frames = [x for x in loaded if isinstance(x, dict) and "symbols" in x and "positions" in x]
            if not frames:
                raise ValueError(f"JSON list is not an ATMOS structure file: {path.name}")
            return frames
        if isinstance(loaded, dict) and "symbols" in loaded and "positions" in loaded:
            return [loaded]
        raise ValueError(f"JSON file is not an ATMOS structure file: {path.name}")
    from atmos_studio.convert import read_structure_frames

    return list(read_structure_frames(path, type_map=type_map, lammps_style=lammps_style, wrap=wrap))


def collect_panel_candidates(
    source: str | Path | Sequence[dict[str, Any] | str | Path],
    *,
    max_scan: int = 64,
    filter_ok: bool = True,
    type_map: str | None = None,
    lammps_style: str | None = None,
    unwrap: bool = False,
    no_wrap: bool = False,
) -> dict[str, Any]:
    """Load structure candidates from a folder, trajectory, or list and filter broken frames.

    A list of files contributes the last frame of each, like ``look`` and ``render``; a folder scan keeps the first.
    ``type_map`` and ``lammps_style`` apply to every LAMMPS file; other formats ignore them. ``unwrap`` joins
    molecules split across the cell boundary and ``no_wrap`` keeps the file's coordinates, as in ``look``.
    """

    def _load(path: Path) -> list[dict[str, Any]]:
        return _load_neutral_frames(path, type_map=type_map, lammps_style=lammps_style, wrap=not (no_wrap or unwrap))

    def _panel_frame(frame: dict[str, Any]) -> dict[str, Any]:
        # Each frame on its own, as look and render do. Following atoms from frame to frame instead would let a
        # diffusing chain drift out of the cell that the shared camera shows.
        if not unwrap:
            return frame
        from atmos_studio.convert import transform_neutral_dict

        return transform_neutral_dict(frame, wrap=False, unwrap=True)

    raw_items: list[dict[str, Any]] = []
    if isinstance(source, (str, Path)):
        src_p = Path(source).expanduser().resolve()
        if src_p.is_dir():
            files = sorted([p for p in src_p.iterdir() if _is_structure_file(p)], key=lambda x: x.name.lower())[:max_scan]
            for fp in files:
                try:
                    frames = _load(fp)
                    if frames:
                        raw_items.append(
                            {"neutral": _panel_frame(frames[0]), "label": fp.stem, "source": str(fp), "frame": 0}
                        )
                except Exception as exc:  # noqa: BLE001  # isolate per-file ASE/parser failures into skipped
                    raw_items.append({"error": str(exc), "label": fp.stem, "source": str(fp), "frame": 0})
        elif src_p.is_file():
            frames = _load(src_p)
            for idx, fr in enumerate(frames[:max_scan]):
                raw_items.append(
                    {"neutral": _panel_frame(fr), "label": f"Frame {idx}", "source": str(src_p), "frame": idx}
                )
        else:
            raise FileNotFoundError(f"Compose source not found: {src_p}")
    else:
        for idx, item in enumerate(list(source)[:max_scan]):
            if isinstance(item, dict):
                raw_items.append(
                    {
                        "neutral": _panel_frame(item),
                        "label": str(item.get("label") or item.get("name") or f"Panel {idx + 1}"),
                        "source": str(item.get("source") or f"mem:{idx}"),
                        "frame": idx,
                    }
                )
            else:
                fp = Path(item).expanduser().resolve()
                try:
                    frames = _load(fp)
                    if frames:
                        raw_items.append(
                            {
                                "neutral": _panel_frame(frames[-1]),
                                "label": fp.stem,
                                "source": str(fp),
                                "frame": len(frames) - 1,
                            }
                        )
                except Exception as exc:  # noqa: BLE001  # isolate per-file ASE/parser failures into skipped
                    raw_items.append({"error": str(exc), "label": fp.stem, "source": str(fp), "frame": 0})

    accepted: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for item in raw_items:
        if "error" in item:
            skipped.append({"label": item["label"], "source": item["source"], "reason": f"load_error: {item['error']}"})
            continue
        neutral = item["neutral"]
        diag = diagnose_structure(neutral)
        codes = [str(iss.get("code") or "") for iss in diag.get("issues", [])]
        is_broken = diag.get("status") == "error" or "CLASH" in codes
        if filter_ok and is_broken:
            skipped.append(
                {
                    "label": item["label"],
                    "source": item["source"],
                    "frame": item["frame"],
                    "reason": ",".join(codes) or "diagnostic_error",
                }
            )
            continue
        item_out = dict(item)
        item_out["diagnostics"] = diag
        accepted.append(item_out)

    return {"accepted": accepted, "skipped": skipped, "total_scanned": len(raw_items)}


def select_key_panels(
    candidates: Sequence[dict[str, Any]],
    *,
    n_panels: int = 4,
    frame_indices: Sequence[int] | None = None,
) -> list[dict[str, Any]]:
    """Select the ``n_panels`` most informative structures/frames (endpoints + max-change peaks)."""
    cands = list(candidates)
    total = len(cands)
    if total == 0:
        return []
    k = max(1, min(int(n_panels), total))
    if frame_indices:
        chosen_idx: list[int] = []
        seen: set[int] = set()
        for raw_i in frame_indices:
            iv = int(raw_i)
            if 0 <= iv < total and iv not in seen:
                seen.add(iv)
                chosen_idx.append(iv)
        if chosen_idx:
            return [cands[i] for i in chosen_idx[:k]]

    if total <= k:
        return cands

    if k == 1:
        return [cands[0]]
    if k == 2:
        return [cands[0], cands[-1]]

    # Always keep endpoints 0 and total - 1, then pick k - 2 informative interior frames
    # Score interior frames by displacement deviation from linear interpolation (NEB TS proxy) + max force
    p0 = np.asarray(cands[0]["neutral"].get("positions", []), dtype=np.float64).reshape(-1, 3)
    p_end = np.asarray(cands[-1]["neutral"].get("positions", []), dtype=np.float64).reshape(-1, 3)
    same_n = len(p0) > 0 and len(p0) == len(p_end)

    scores: dict[int, float] = {}
    for idx in range(1, total - 1):
        score = 0.0
        n_dict = cands[idx]["neutral"]
        pos = np.asarray(n_dict.get("positions", []), dtype=np.float64).reshape(-1, 3)
        if same_n and len(pos) == len(p0):
            frac = float(idx) / float(total - 1)
            interp = (1.0 - frac) * p0 + frac * p_end
            rmsd_dev = float(np.sqrt(np.mean(np.sum((pos - interp) ** 2, axis=1))))
            disp_start = float(np.sqrt(np.mean(np.sum((pos - p0) ** 2, axis=1))))
            score += rmsd_dev * 2.0 + disp_start * 0.4
        raw_f = n_dict.get("forces")
        if raw_f is not None:
            try:
                f_arr = np.asarray(raw_f, dtype=np.float64).reshape(-1, 3)
                if len(f_arr):
                    score += float(np.max(np.linalg.norm(f_arr, axis=1))) * 0.5
            except (ValueError, TypeError) as exc:
                _LOG.debug("Ignoring malformed forces in panel candidate %d: %s", idx, exc)
        scores[idx] = score

    # Pick highest-scoring interior frames with gentle spacing so adjacent duplicates are avoided
    picked: list[int] = [0, total - 1]
    min_gap = max(1, (total - 1) // (k * 2))
    ranked = sorted(scores.keys(), key=lambda i: (-scores[i], abs(i - total // 2)))
    for cand_i in ranked:
        if len(picked) >= k:
            break
        if all(abs(cand_i - ex) >= min_gap for ex in picked):
            picked.append(cand_i)
    # Fill any remaining slots evenly if min_gap was strict
    if len(picked) < k:
        for t in np.linspace(0, total - 1, k):
            iv = int(round(float(t)))
            if iv not in picked:
                picked.append(iv)
            if len(picked) >= k:
                break
    picked = sorted(picked[:k])
    return [cands[i] for i in picked]


def _resolve_grid(n_panels: int, grid: tuple[int, int] | str | None) -> tuple[int, int]:
    if grid is not None:
        if isinstance(grid, str):
            g_str = grid.strip().lower()
            if g_str and g_str != "auto":
                parts = g_str.split("x")
                if len(parts) != 2 or not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
                    raise ValueError(f"Invalid grid specification {grid!r}: expected 'RxC' (e.g. '2x2') or 'auto'.")
                r, c = int(parts[0].strip()), int(parts[1].strip())
                if r < 1 or c < 1 or r > 6 or c > 6 or r * c > 16:
                    raise ValueError(f"Grid {r}x{c} out of safe bounds (1<=R,C<=6, R*C<=16).")
                if r * c < n_panels:
                    raise ValueError(f"Grid {r}x{c} ({r * c} slots) cannot fit {n_panels} panels.")
                return (r, c)
        elif isinstance(grid, (tuple, list)) and len(grid) == 2:
            r, c = int(grid[0]), int(grid[1])
            if r < 1 or c < 1 or r > 6 or c > 6 or r * c > 16:
                raise ValueError(f"Grid {r}x{c} out of safe bounds (1<=R,C<=6, R*C<=16).")
            if r * c < n_panels:
                raise ValueError(f"Grid {r}x{c} ({r * c} slots) cannot fit {n_panels} panels.")
            return (r, c)
        else:
            raise ValueError(f"Invalid grid specification: {grid!r}")
    if n_panels <= 3:
        return (1, max(1, n_panels))
    if n_panels == 4:
        return (2, 2)
    cols = min(3, math.ceil(math.sqrt(n_panels)))
    rows = math.ceil(n_panels / cols)
    return (rows, cols)


def _auto_slab_crop_z(neutral: dict[str, Any], diag: dict[str, Any] | None = None) -> tuple[float, float] | None:
    """Return auto z-crop margin for slabs including volumetric .cube slabs with vacuum along c."""
    sys_cls = str((diag or {}).get("system_class", ""))
    if sys_cls in ("slab", "slab_adsorbate"):
        return (2.0, 4.0)
    if bool(neutral.get("has_cell", False)) and neutral.get("cell") is not None:
        try:
            pos = np.asarray(neutral.get("positions", []), dtype=np.float64).reshape(-1, 3)
            c_arr = np.asarray(neutral["cell"], dtype=np.float64).reshape(3, 3)
            c_len = float(np.linalg.norm(c_arr[2]))
            if len(pos) >= 8 and c_len > 1e-6:
                z_span = float(np.ptp(pos[:, 2]))
                if z_span < 0.72 * c_len:
                    return (2.0, 4.0)
        except (ValueError, TypeError):
            return None
    return None


def _panel_crop_margins(
    spec: CropSpec, neutral: dict[str, Any], diag: dict[str, Any] | None
) -> tuple[float, float] | None:
    if spec.mode == "auto":
        return _auto_slab_crop_z(neutral, diag)
    return explicit_crop_margins(spec, neutral.get("positions", []))


def _alignment_height(mode: str, item: dict[str, Any]) -> float:
    """z (Angstrom) of the feature that ``--align-z`` puts at the same screen height in every panel."""
    zs = np.asarray(item["neutral"].get("positions", []), dtype=np.float64).reshape(-1, 3)[:, 2]
    if mode == "min":
        return float(np.min(zs))
    if mode == "center":
        return 0.5 * float(np.min(zs) + np.max(zs))
    top = (item["diagnostics"].get("geometry") or {}).get("substrate_top_z")
    if top is None:
        raise ValueError(f"align_z='substrate' needs a substrate, but none was found in {item.get('label')!r}.")
    return float(top)


def _aligned_targets(
    scenes: Sequence[Any],
    crops: Sequence[tuple[float, float] | None],
    heights: Sequence[float],
    quat: tuple[float, float, float, float],
) -> list[np.ndarray]:
    """Camera targets, moved only along screen-up, that put every ``heights[i]`` on one horizontal line.

    The shared line is placed so the union of all panels stays centered.
    """
    from atmos_studio.viewport3d import quat_to_axes

    up = np.asarray(quat_to_axes(quat)[1], dtype=np.float64)
    if abs(float(up[2])) < 1e-3:
        raise ValueError("align_z needs a side or perspective view; z points at the viewer in this one.")
    centers: list[np.ndarray] = []
    anchors: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    for scene, crop, height in zip(scenes, crops, heights):
        center, pts = scene._framing_points(crop)
        anchor = (height - float(center[2])) * float(up[2])
        rel_up = (pts - center) @ up - anchor
        centers.append(center)
        anchors.append(anchor)
        lows.append(float(np.min(rel_up)))
        highs.append(float(np.max(rel_up)))
    line = -0.5 * (min(lows) + max(highs))
    return [center + up * (anchor - line) for center, anchor in zip(centers, anchors)]


def _merge_type_legends(display_infos: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """LAMMPS types colored and visible in any panel, as ``{type: {"elements": [...], "color": "#RRGGBB"}}``."""
    merged: dict[str, dict[str, Any]] = {}
    for info in display_infos:
        for key, item in ((info.get("color_by") or {}).get("types") or {}).items():
            entry = merged.setdefault(key, {"elements": [], "color": item["color"]})
            if item["element"] not in entry["elements"]:
                entry["elements"].append(item["element"])
    return {key: merged[key] for key in sorted(merged, key=int)}


_LEGEND_ROW_H = 22
_LEGEND_PAD = 8
_LEGEND_SWATCH = 13


def _type_legend_rows(
    types: dict[str, dict[str, Any]], font: Any, max_width: float
) -> list[list[tuple[str | None, str, float]]]:
    """Legend entries ``(color, label, width)`` broken into rows no wider than ``max_width``."""
    if not types:
        return []
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    entries: list[tuple[str | None, str]] = [(None, "LAMMPS type")]
    entries += [(item["color"], f"{key} {'/'.join(item['elements'])}") for key, item in types.items()]
    rows: list[list[tuple[str | None, str, float]]] = [[]]
    used = 0.0
    for color, label in entries:
        width = measure.textlength(label, font=font) + (_LEGEND_SWATCH + 6 if color else 0) + 16
        if rows[-1] and used + width > max_width:
            rows.append([])
            used = 0.0
        rows[-1].append((color, label, width))
        used += width
    return rows


def _type_legend_height(rows: Sequence[Any]) -> int:
    """Canvas height added below the panels by the legend card."""
    return len(rows) * _LEGEND_ROW_H + 2 * _LEGEND_PAD + 6 if rows else 0


def _draw_type_legend(
    draw: ImageDraw.ImageDraw,
    rows: Sequence[Sequence[tuple[str | None, str, float]]],
    *,
    canvas_size: tuple[int, int],
    bottom_margin: int,
    font: Any,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    text_fill: tuple[int, int, int],
) -> None:
    """Centered card below the panels with one swatch and label per LAMMPS type."""
    if not rows:
        return
    row_widths = [sum(width for _c, _l, width in row) - 16 for row in rows]
    card_w = max(row_widths) + 2 * _LEGEND_PAD + 8
    bottom = canvas_size[1] - bottom_margin
    top = bottom - len(rows) * _LEGEND_ROW_H - 2 * _LEGEND_PAD
    left = 0.5 * (canvas_size[0] - card_w)
    draw.rounded_rectangle((left, top, left + card_w, bottom), radius=6, fill=fill, outline=outline, width=1)
    for k, (row, row_width) in enumerate(zip(rows, row_widths)):
        x = 0.5 * (canvas_size[0] - row_width)
        mid = top + _LEGEND_PAD + (k + 0.5) * _LEGEND_ROW_H
        for color, label, width in row:
            text_x = x
            if color:
                half = 0.5 * _LEGEND_SWATCH
                draw.ellipse((x, mid - half, x + _LEGEND_SWATCH, mid + half), fill=color, outline=outline)
                text_x += _LEGEND_SWATCH + 6
            box = draw.textbbox((0, 0), label, font=font)
            draw.text((text_x, mid - 0.5 * (box[1] + box[3])), label, fill=text_fill, font=font)
            x += width


def _hides_top_slab(display: AtomDisplay | None, info: dict[str, Any]) -> bool:
    return display is not None and parse_slice_z(display.slice_z) == "auto" and bool(info.get("sliced_atoms"))


def _panel_caption(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: float, *, top_slab_hidden: bool) -> str:
    """Caption of at most 48 characters, shortened further if needed to fit the note about a hidden top slab."""
    text = text[:48]
    if not top_slab_hidden:
        return text
    note = " [top slab hidden]"
    if draw.textlength(text + note, font=font) > max_width:
        while text and draw.textlength(text + "..." + note, font=font) > max_width:
            text = text[:-1]
        text += "..."
    return text + note


def _load_compose_default_style(style: dict[str, Any] | None, fallback_name: str) -> dict[str, Any]:
    if isinstance(style, dict) and style:
        return validate_style_dict(copy.deepcopy(style))
    try:
        from atmos_studio.core.look import _load_builtin_style

        return validate_style_dict(copy.deepcopy(_load_builtin_style("default")))
    except (OSError, ValueError) as exc:
        import logging

        logging.getLogger(__name__).warning("Falling back to minimal compose style (%s): %s", fallback_name, exc)
        return validate_style_dict({"schema_version": SCHEMA_VERSION, "name": fallback_name})


def _panel_legend_pos(panel_size: tuple[int, int]) -> tuple[float, float]:
    """Top-left corner of the in-panel legend, just below the ``(a)`` badge, which ends 40 px down."""
    return 0.03, min(0.5, 48.0 / max(160, int(panel_size[1])))


def _render_locked_panel_cycles(
    neutral: dict[str, Any],
    style: dict[str, Any],
    *,
    worker: Any,
    blender_exe: str,
    seq: int,
    panel_idx: int,
    quat: tuple[float, float, float, float],
    ortho_scale: float,
    panel_size: tuple[int, int],
    dark_backdrop: bool,
    show_scale_bar: bool,
    show_axes: bool,
    crop_z: tuple[float, float] | None = None,
    target: np.ndarray | None = None,
    radius_scale: float = 1.0,
    show_legend: bool = False,
    samples: int = 32,
) -> Image.Image:
    import hashlib
    import json
    import tempfile
    from atmos_studio.viewport3d import (
        ViewportScene,
        find_coordination_polyhedra,
        quat_to_axes,
        render_legend_overlay,
        render_reference_axes_overlay,
        render_scale_bar_overlay,
    )

    v_neutral = copy.deepcopy(neutral)
    poly_cfg = style.get("polyhedra") if isinstance(style.get("polyhedra"), dict) else {}
    if bool(poly_cfg.get("enabled", False)):
        syms = [str(s) for s in v_neutral.get("symbols", [])]
        pos = v_neutral.get("positions", [])
        cell_v = v_neutral.get("cell") if bool(v_neutral.get("has_cell", False)) else None
        pbc_v = v_neutral.get("pbc") if cell_v is not None else None
        v_neutral["polyhedra"] = find_coordination_polyhedra(syms, pos, style=style, cell_vecs=cell_v, pbc=pbc_v)
        drop_sliced_polyhedra(v_neutral)
    else:
        v_neutral.pop("polyhedra", None)

    bnds = style.get("bonds") if isinstance(style.get("bonds"), dict) else {}
    b_mode = "none" if bnds.get("enabled") is False else str(bnds.get("mode") or "auto")
    show_cell_flag = bool((style.get("cell") or {}).get("enabled", True))
    sc = ViewportScene.from_neutral_dict(
        v_neutral,
        style=style,
        radius_scale=float(radius_scale),
        bonds_mode=b_mode,
        dark_backdrop=dark_backdrop,
        show_cell=show_cell_flag,
        show_axes=show_axes,
        show_scale_bar=show_scale_bar,
        show_legend=bool(show_legend),
        legend_pos=_panel_legend_pos(panel_size),
        show_measure_overlay=False,
    )
    pw, ph = max(160, int(panel_size[0])), max(160, int(panel_size[1]))
    sc.fit_camera(quat=quat, aspect=pw / float(ph), crop_z=crop_z, target=target)
    sc.quat = quat
    sc.ortho_scale = float(ortho_scale)
    _right, _up, back = quat_to_axes(quat)
    cam_loc = np.asarray(sc.target, dtype=np.float64) + np.asarray(back, dtype=np.float64) * 200.0
    view_dict = {
        "schema_version": SCHEMA_VERSION,
        "camera_type": "ORTHO",
        "rotation_quaternion": [float(v) for v in quat],
        "location": [float(v) for v in cam_loc],
        "ortho_scale": float(ortho_scale),
        "fit_to_scene": False,
        "resolution": [pw, ph],
        "clip_start": 1.0,
        "clip_end": 1000.0,
    }
    st_panel = copy.deepcopy(style)
    st_panel.setdefault("render", {})["film_transparent"] = True
    st_panel.setdefault("render", {})["samples"] = max(1, int(samples))

    with tempfile.TemporaryDirectory(prefix="atmos_compose_cyc_") as td_str:
        td = Path(td_str)
        struct_p = td / "s.json"
        style_p = td / "style.json"
        view_p = td / "view.json"
        out_p = td / "panel.png"
        struct_p.write_text(json.dumps(v_neutral), encoding="utf-8")
        style_p.write_text(json.dumps(st_panel), encoding="utf-8")
        view_p.write_text(json.dumps(view_dict), encoding="utf-8")

        struct_sig = hashlib.sha256(struct_p.read_bytes()).hexdigest()[:16]
        style_sig = hashlib.sha256(style_p.read_bytes()).hexdigest()[:16]
        crop_sig = f"{crop_z[0]:.3f},{crop_z[1]:.3f}" if crop_z is not None else "none"
        geom_key = (
            f"compose_{panel_idx}_{struct_sig}_{style_sig}_{b_mode}_"
            f"{radius_scale:.4f}_{int(show_cell_flag)}_{crop_sig}"
        )
        scene_key = f"{geom_key}_{samples}_{pw}x{ph}_{','.join(f'{v:.4f}' for v in quat)}_{ortho_scale:.4f}"
        scene_key += "_" + ",".join(f"{float(v):.4f}" for v in sc.target)
        panel_cmd = {
            "blender_exe": blender_exe,
            "seq": seq,
            "scene_key": scene_key,
            "geom_key": geom_key,
            "structure": str(struct_p),
            "style": str(style_p),
            "view": str(view_p),
            "out": str(out_p),
            "resolution": [pw, ph],
            "samples": max(1, int(samples)),
            "bonds": b_mode,
            "radius_scale": float(radius_scale),
            "no_cell": not show_cell_flag,
            "crop_z": list(crop_z) if crop_z is not None else None,
        }
        if hasattr(worker, "render_panel_command"):
            worker.render_panel_command(panel_cmd, out_p, context=f"Cycles compose panel {panel_idx}")
        else:
            from atmos_studio.render.service import (
                prepare_output_freshness,
                restore_output_mtime,
                verify_rendered_output,
            )

            logs: list[str] = []
            pre_fresh = prepare_output_freshness(out_p)
            try:
                rc = worker.render_final(panel_cmd, on_log=logs.append)
            except Exception:
                restore_output_mtime(out_p, pre_fresh)
                raise
            if rc != 0:
                restore_output_mtime(out_p, pre_fresh)
                tail = "\n".join(logs[-15:])
                raise RuntimeError(f"Cycles compose panel {panel_idx} failed (exit {rc})" + (f":\n{tail}" if tail else ""))
            verify_rendered_output(out_p, pre_fresh, f"Cycles compose panel {panel_idx}")
        fg = Image.open(out_p).convert("RGBA")

    bg_rgb = (18, 22, 28) if dark_backdrop else (255, 255, 255)
    canvas = Image.new("RGBA", fg.size, bg_rgb + (255,))
    canvas.alpha_composite(fg)
    if show_scale_bar:
        render_scale_bar_overlay(canvas, ortho_scale, pw, ph, dark_backdrop=dark_backdrop, vp=sc)
    if show_legend:
        render_legend_overlay(canvas, sc, pw, ph, dark_backdrop=dark_backdrop)
    if show_axes:
        render_reference_axes_overlay(
            canvas,
            quat,
            dark_backdrop=dark_backdrop,
            cell_vecs=sc.cell_vecs if sc.has_cell else None,
        )
    return canvas.convert("RGB")


def _open_compose_cycles_worker(engine: str) -> tuple[Any | None, str | None]:
    if str(engine or "fast").strip().lower() != "cycles":
        return None, None
    from atmos_studio.cli import find_blender_executable
    from atmos_studio.render.service import get_shared_cycles_service

    blender_exe = str(find_blender_executable())
    return get_shared_cycles_service(), blender_exe


def _render_locked_panel(
    neutral: dict[str, Any],
    style: dict[str, Any],
    *,
    quat: tuple[float, float, float, float],
    ortho_scale: float,
    panel_size: tuple[int, int],
    dark_backdrop: bool,
    show_scale_bar: bool,
    show_axes: bool,
    crop_z: tuple[float, float] | None = None,
    target: np.ndarray | None = None,
    radius_scale: float = 1.0,
    show_legend: bool = False,
) -> Image.Image:
    from atmos_studio.viewport3d import ViewportScene, find_coordination_polyhedra

    v_neutral = copy.deepcopy(neutral)
    poly_cfg = style.get("polyhedra") if isinstance(style.get("polyhedra"), dict) else {}
    if bool(poly_cfg.get("enabled", False)):
        syms = [str(s) for s in v_neutral.get("symbols", [])]
        pos = v_neutral.get("positions", [])
        cell_v = v_neutral.get("cell") if bool(v_neutral.get("has_cell", False)) else None
        pbc_v = v_neutral.get("pbc") if cell_v is not None else None
        v_neutral["polyhedra"] = find_coordination_polyhedra(syms, pos, style=style, cell_vecs=cell_v, pbc=pbc_v)
        drop_sliced_polyhedra(v_neutral)
    else:
        v_neutral.pop("polyhedra", None)

    bnds = style.get("bonds") if isinstance(style.get("bonds"), dict) else {}
    b_mode = "none" if bnds.get("enabled") is False else str(bnds.get("mode") or "auto")
    sc = ViewportScene.from_neutral_dict(
        v_neutral,
        style=style,
        radius_scale=float(radius_scale),
        bonds_mode=b_mode,
        dark_backdrop=dark_backdrop,
        show_cell=bool((style.get("cell") or {}).get("enabled", True)),
        show_axes=show_axes,
        show_scale_bar=show_scale_bar,
        show_legend=bool(show_legend),
        legend_pos=_panel_legend_pos(panel_size),
        show_measure_overlay=False,
    )
    sc.show_output_mask = False
    pw, ph = max(160, int(panel_size[0])), max(160, int(panel_size[1]))
    sc.fit_camera(quat=quat, aspect=pw / float(ph), crop_z=crop_z, target=target)
    sc.quat = quat
    sc.ortho_scale = float(ortho_scale)
    img = sc.render_image(pw, ph, pw, ph).convert("RGB")
    # Trim 1px outer frame border cleanly
    pad = min(14.0, min(pw, ph) * 0.12)
    scale = max(1e-4, min((pw - pad) / pw, (ph - pad) / ph))
    fw_i = max(16, int(round(pw * scale)))
    fh_i = max(16, int(round(ph * scale)))
    fx0 = int(round((pw - fw_i) * 0.5))
    fy0 = int(round((ph - fh_i) * 0.5))
    x0, y0 = max(0, fx0 + 2), max(0, fy0 + 2)
    x1, y1 = min(img.width, fx0 + fw_i - 2), min(img.height, fy0 + fh_i - 2)
    if x1 - x0 >= 16 and y1 - y0 >= 16:
        img = img.crop((x0, y0, x1, y1)).resize((pw, ph), Image.Resampling.LANCZOS)
    return img


def compose_multipanel_figure(
    source: str | Path | Sequence[dict[str, Any] | str | Path],
    out_path: str | Path,
    *,
    n_panels: int = 4,
    grid: tuple[int, int] | str | None = None,
    style: dict[str, Any] | None = None,
    view_preset: str = "iso",
    quat: tuple[float, float, float, float] | None = None,
    ortho_scale: float | None = None,
    panel_size: tuple[int, int] = (540, 540),
    dark_backdrop: bool = False,
    filter_ok: bool = True,
    labels: Sequence[str] | None = None,
    title: str | None = None,
    frame_indices: Sequence[int] | None = None,
    radius_scale: float = 1.0,
    show_scale_bar: bool = True,
    show_axes: bool = True,
    show_legend: bool | None = None,
    engine: str = "fast",
    samples: int = 32,
    type_map: str | None = None,
    lammps_style: str | None = None,
    crop_z: str = "auto",
    align_z: str = "none",
    display: AtomDisplay | None = None,
    unwrap: bool = False,
    no_wrap: bool = False,
) -> dict[str, Any]:
    """Compose a locked-camera, locked-style multi-panel ``(a)-(d)`` journal figure.

    ``align_z`` (``none | min | center | substrate``) shifts each panel's camera so the lowest atom, the
    mid-height or the substrate top sits on one horizontal line across panels; coordinates are never changed.
    Coloring by LAMMPS type adds one legend card for all panels unless ``show_legend`` is False. With any other
    coloring, ``show_legend=True`` draws the element or molecule legend inside panel (a).
    """
    crop_spec = parse_crop_z(crop_z)
    align = str(align_z or "none").strip().lower()
    if align not in ALIGN_Z_CHOICES:
        raise ValueError(f"Unsupported align_z {align_z!r}; expected one of {', '.join(ALIGN_Z_CHOICES)}.")
    eng = str(engine or "fast").strip().lower()
    if eng not in ("fast", "cycles"):
        raise ValueError(f"Unsupported compose engine {engine!r}; expected 'fast' or 'cycles'.")
    scanned = collect_panel_candidates(
        source, filter_ok=filter_ok, type_map=type_map, lammps_style=lammps_style, unwrap=unwrap, no_wrap=no_wrap
    )
    accepted = scanned["accepted"]
    if not accepted:
        reasons = "; ".join(f"{sk['label']}: {sk['reason']}" for sk in scanned["skipped"][:3])
        raise ValueError(
            f"No valid structures found for multi-panel composition (scanned={scanned['total_scanned']}, "
            f"skipped={len(scanned['skipped'])})" + (f": {reasons}" if reasons else ".")
        )

    selected = list(select_key_panels(accepted, n_panels=n_panels, frame_indices=frame_indices))
    st_clean = _load_compose_default_style(style, "compose_default")

    # Lock ONE shared camera quaternion & ONE shared ortho_scale across all panels
    from atmos_studio.viewport3d import ViewportScene, preset_to_quat

    display_infos: list[dict[str, Any]] = []
    for k, item in enumerate(selected):
        try:
            shown, disp_info = apply_atom_display(item["neutral"], display)
        except ValueError as exc:
            raise ValueError(f"{item.get('label')}: {exc}") from exc
        selected[k] = {**item, "neutral": shown}
        display_infos.append(disp_info)
    first_n = selected[0]["neutral"]
    panel_crops = [_panel_crop_margins(crop_spec, item["neutral"], item["diagnostics"]) for item in selected]
    cell_ref = first_n.get("cell") if bool(first_n.get("has_cell", False)) else None
    locked_quat = tuple(float(v) for v in quat) if quat is not None else preset_to_quat(view_preset, cell_vecs=cell_ref)
    pw, ph = max(160, int(panel_size[0])), max(160, int(panel_size[1]))
    show_cell_flag = bool((st_clean.get("cell") or {}).get("enabled", True))
    fixed_ortho = ortho_scale is not None and float(ortho_scale) > 0.0
    targets: list[np.ndarray] | None = None
    locked_ortho = float(ortho_scale) if fixed_ortho else 0.0
    if not fixed_ortho or align != "none":
        probe_scenes = [
            ViewportScene.from_neutral_dict(
                item["neutral"],
                style=st_clean,
                radius_scale=float(radius_scale),
                bonds_mode="none",
                show_cell=show_cell_flag,
            )
            for item in selected
        ]
        if align != "none":
            line_heights = [_alignment_height(align, item) for item in selected]
            targets = _aligned_targets(probe_scenes, panel_crops, line_heights, locked_quat)
        if not fixed_ortho:
            max_ortho = 0.0
            for i, tmp_sc in enumerate(probe_scenes):
                tmp_sc.fit_camera(
                    quat=locked_quat,
                    aspect=pw / float(ph),
                    crop_z=panel_crops[i],
                    target=targets[i] if targets is not None else None,
                )
                max_ortho = max(max_ortho, float(tmp_sc.ortho_scale))
            locked_ortho = max(4.0, max_ortho * 1.08)

    rows, cols = _resolve_grid(len(selected), grid)
    gutter = 18
    cap_h = 34
    title_h = 44 if title else 14
    canvas_w = cols * pw + (cols + 1) * gutter
    canvas_h = title_h + rows * (ph + cap_h) + (rows + 1) * gutter
    font_cap = _load_font(15, bold=False)
    type_legend = _merge_type_legends(display_infos) if show_legend is not False else {}
    compose_warnings: list[str] = []
    if any((info.get("color_by") or {}).get("mode") == "lammps_type" for info in display_infos) and not _merge_type_legends(
        display_infos
    ):
        compose_warnings.append(
            "color_by lammps_type colored no visible atoms; a metal-containing substrate keeps its element colors"
        )
    legend_rows = _type_legend_rows(type_legend, font_cap, canvas_w - 4 * gutter)
    canvas_h += _type_legend_height(legend_rows)
    panel_legend = bool(show_legend) and not legend_rows

    bg_rgb = (18, 22, 28) if dark_backdrop else (255, 255, 255)
    fg_rgb = (236, 242, 248) if dark_backdrop else (24, 32, 42)
    sub_rgb = (148, 163, 184) if dark_backdrop else (71, 85, 105)
    border_rgb = (51, 65, 85) if dark_backdrop else (203, 213, 225)
    badge_bg = (30, 41, 59) if dark_backdrop else (241, 245, 249)

    sheet = Image.new("RGB", (canvas_w, canvas_h), bg_rgb)
    draw = ImageDraw.Draw(sheet)
    font_title = _load_font(20, bold=True)
    font_badge = _load_font(18, bold=True)

    if title:
        draw.text((gutter, 14), str(title).strip(), fill=fg_rgb, font=font_title)
    _draw_type_legend(
        draw, legend_rows, canvas_size=(canvas_w, canvas_h), bottom_margin=gutter,
        font=font_cap, fill=badge_bg, outline=border_rgb, text_fill=fg_rgb,
    )  # fmt: skip

    panel_meta: list[dict[str, Any]] = []
    cyc_worker, blender_exe = _open_compose_cycles_worker(eng)
    try:
        for idx, item in enumerate(selected):
            r = idx // cols
            c = idx % cols
            px = gutter + c * (pw + gutter)
            py = title_h + gutter + r * (ph + cap_h + gutter)

            if cyc_worker is not None and blender_exe is not None:
                panel_img = _render_locked_panel_cycles(
                    item["neutral"],
                    st_clean,
                    worker=cyc_worker,
                    blender_exe=blender_exe,
                    seq=idx + 1,
                    panel_idx=idx,
                    quat=locked_quat,
                    ortho_scale=locked_ortho,
                    panel_size=(pw, ph),
                    dark_backdrop=dark_backdrop,
                    show_scale_bar=bool(show_scale_bar and idx == 0),
                    show_axes=bool(show_axes and idx == 0),
                    crop_z=panel_crops[idx],
                    target=targets[idx] if targets is not None else None,
                    radius_scale=float(radius_scale),
                    show_legend=panel_legend and idx == 0,
                    samples=samples,
                )
            else:
                panel_img = _render_locked_panel(
                    item["neutral"],
                    st_clean,
                    quat=locked_quat,
                    ortho_scale=locked_ortho,
                    panel_size=(pw, ph),
                    dark_backdrop=dark_backdrop,
                    show_scale_bar=bool(show_scale_bar and idx == 0),
                    show_axes=bool(show_axes and idx == 0),
                    crop_z=panel_crops[idx],
                    target=targets[idx] if targets is not None else None,
                    radius_scale=float(radius_scale),
                    show_legend=panel_legend and idx == 0,
                )
            sheet.paste(panel_img, (px, py))
            draw.rectangle((px, py, px + pw - 1, py + ph - 1), outline=border_rgb, width=1)

            letter = chr(ord("a") + idx) if idx < 26 else str(idx + 1)
            badge_txt = f"({letter})"
            draw.rounded_rectangle((px + 10, py + 10, px + 52, py + 40), radius=6, fill=badge_bg, outline=border_rgb, width=1)
            draw.text((px + 18, py + 14), badge_txt, fill=fg_rgb, font=font_badge)

            cap_txt = str(labels[idx]) if (labels and idx < len(labels)) else str(item.get("label") or f"Panel {idx + 1}")
            shown_cap = _panel_caption(
                draw, cap_txt, font_cap, pw - 8, top_slab_hidden=_hides_top_slab(display, display_infos[idx])
            )
            draw.text((px + 4, py + ph + 7), shown_cap, fill=sub_rgb, font=font_cap)
            crop_i = panel_crops[idx]
            panel_meta.append(
                {
                    "panel": badge_txt,
                    "label": cap_txt,
                    "source": item.get("source"),
                    "frame": item.get("frame", 0),
                    "crop_z": [round(float(v), 3) for v in crop_i] if crop_i is not None else None,
                    **({"display": display_infos[idx]} if display_infos[idx] else {}),
                }
            )
    finally:
        if cyc_worker is not None and not hasattr(cyc_worker, "render_panel_command"):
            cyc_worker.stop()

    dest = Path(out_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".pdf":
        sheet.save(dest, format="PDF", resolution=300.0)
    else:
        sheet.save(dest, format="PNG", dpi=(300, 300))

    return {
        "out_path": str(dest),
        "grid": f"{rows}x{cols}",
        "engine": eng,
        "panel_count": len(selected),
        "panels": panel_meta,
        "skipped": scanned["skipped"],
        "locked_ortho_scale": round(locked_ortho, 3),
        "locked_quat": [round(float(v), 4) for v in locked_quat],
        "align_z": align,
        "size": [canvas_w, canvas_h],
        **({"legend": type_legend} if type_legend else {}),
        **({"warnings": compose_warnings} if compose_warnings else {}),
    }


def compose_top_side_figure(
    neutral: dict[str, Any],
    out_path: str | Path,
    *,
    style: dict[str, Any] | None = None,
    panel_size: tuple[int, int] = (540, 540),
    dark_backdrop: bool = False,
    title: str | None = None,
    radius_scale: float = 1.0,
    show_scale_bar: bool = True,
    show_axes: bool = True,
    show_legend: bool | None = None,
    engine: str = "fast",
    samples: int = 32,
    crop_z: str = "auto",
    display: AtomDisplay | None = None,
) -> dict[str, Any]:
    """Compose a synchronized 2-panel ``(a) Top View`` + ``(b) Side View`` publication figure.

    ``show_legend`` works as in :func:`compose_multipanel_figure`.
    """
    from atmos_studio.viewport3d import ViewportScene, preset_to_quat

    eng = str(engine or "fast").strip().lower()
    if eng not in ("fast", "cycles"):
        raise ValueError(f"Unsupported compose engine {engine!r}; expected 'fast' or 'cycles'.")
    st_clean = _load_compose_default_style(style, "top_side_default")
    cell_ref = neutral.get("cell") if bool(neutral.get("has_cell", False)) else None
    diag0 = diagnose_structure(neutral)
    panel_crop = _panel_crop_margins(parse_crop_z(crop_z), neutral, diag0)
    neutral, display_info = apply_atom_display(neutral, display)
    q_top = preset_to_quat("c*" if cell_ref is not None else "c", cell_vecs=cell_ref)
    q_side = preset_to_quat("side-oblique", cell_vecs=cell_ref)

    pw, ph = max(160, int(panel_size[0])), max(160, int(panel_size[1]))
    aspect = pw / float(ph)
    show_cell_flag = bool((st_clean.get("cell") or {}).get("enabled", True))
    max_ortho = 4.0
    for q in (q_top, q_side):
        tmp_sc = ViewportScene.from_neutral_dict(
            neutral,
            style=st_clean,
            radius_scale=float(radius_scale),
            bonds_mode="none",
            show_cell=show_cell_flag,
        )
        tmp_sc.fit_camera(quat=q, aspect=aspect, crop_z=panel_crop)
        max_ortho = max(max_ortho, float(tmp_sc.ortho_scale))
    max_ortho *= 1.08

    gutter = 18
    cap_h = 34
    title_h = 44 if title else 14
    canvas_w = 2 * pw + 3 * gutter
    canvas_h = title_h + ph + cap_h + 2 * gutter
    font_cap = _load_font(15, bold=False)
    type_legend = _merge_type_legends([display_info]) if show_legend is not False else {}
    compose_warnings: list[str] = []
    if (display_info.get("color_by") or {}).get("mode") == "lammps_type" and not _merge_type_legends([display_info]):
        compose_warnings.append(
            "color_by lammps_type colored no visible atoms; a metal-containing substrate keeps its element colors"
        )
    legend_rows = _type_legend_rows(type_legend, font_cap, canvas_w - 4 * gutter)
    canvas_h += _type_legend_height(legend_rows)
    panel_legend = bool(show_legend) and not legend_rows

    bg_rgb = (18, 22, 28) if dark_backdrop else (255, 255, 255)
    fg_rgb = (236, 242, 248) if dark_backdrop else (24, 32, 42)
    sub_rgb = (148, 163, 184) if dark_backdrop else (71, 85, 105)
    border_rgb = (51, 65, 85) if dark_backdrop else (203, 213, 225)
    badge_bg = (30, 41, 59) if dark_backdrop else (241, 245, 249)

    sheet = Image.new("RGB", (canvas_w, canvas_h), bg_rgb)
    draw = ImageDraw.Draw(sheet)
    font_title = _load_font(20, bold=True)
    font_badge = _load_font(18, bold=True)

    if title:
        draw.text((gutter, 14), str(title).strip(), fill=fg_rgb, font=font_title)
    _draw_type_legend(
        draw, legend_rows, canvas_size=(canvas_w, canvas_h), bottom_margin=gutter,
        font=font_cap, fill=badge_bg, outline=border_rgb, text_fill=fg_rgb,
    )  # fmt: skip
    top_slab_hidden = _hides_top_slab(display, display_info)

    cyc_worker, blender_exe = _open_compose_cycles_worker(eng)
    try:
        for idx, (badge, cap, q) in enumerate((("(a)", "Top View (c-axis)", q_top), ("(b)", "Side View", q_side))):
            px = gutter + idx * (pw + gutter)
            py = title_h + gutter
            if cyc_worker is not None and blender_exe is not None:
                im = _render_locked_panel_cycles(
                    neutral,
                    st_clean,
                    worker=cyc_worker,
                    blender_exe=blender_exe,
                    seq=idx + 1,
                    panel_idx=0,
                    quat=q,
                    ortho_scale=max_ortho,
                    panel_size=(pw, ph),
                    dark_backdrop=dark_backdrop,
                    show_scale_bar=bool(show_scale_bar and idx == 0),
                    show_axes=bool(show_axes),
                    crop_z=panel_crop,
                    radius_scale=float(radius_scale),
                    show_legend=panel_legend and idx == 0,
                    samples=samples,
                )
            else:
                im = _render_locked_panel(
                    neutral,
                    st_clean,
                    quat=q,
                    ortho_scale=max_ortho,
                    panel_size=(pw, ph),
                    dark_backdrop=dark_backdrop,
                    show_scale_bar=bool(show_scale_bar and idx == 0),
                    show_axes=bool(show_axes),
                    crop_z=panel_crop,
                    radius_scale=float(radius_scale),
                    show_legend=panel_legend and idx == 0,
                )
            sheet.paste(im, (px, py))
            draw.rectangle((px, py, px + pw - 1, py + ph - 1), outline=border_rgb, width=1)
            draw.rounded_rectangle((px + 10, py + 10, px + 52, py + 40), radius=6, fill=badge_bg, outline=border_rgb, width=1)
            draw.text((px + 18, py + 14), badge, fill=fg_rgb, font=font_badge)
            shown_cap = _panel_caption(draw, cap, font_cap, pw - 8, top_slab_hidden=top_slab_hidden)
            draw.text((px + 4, py + ph + 7), shown_cap, fill=sub_rgb, font=font_cap)
    finally:
        if cyc_worker is not None and not hasattr(cyc_worker, "render_panel_command"):
            cyc_worker.stop()

    dest = Path(out_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.suffix.lower() == ".pdf":
        sheet.save(dest, format="PDF", resolution=300.0)
    else:
        sheet.save(dest, format="PNG", dpi=(300, 300))
    return {
        "out_path": str(dest),
        "grid": "1x2",
        "engine": eng,
        "panel_count": 2,
        "locked_ortho_scale": round(max_ortho, 3),
        **({"display": display_info} if display_info else {}),
        **({"legend": type_legend} if type_legend else {}),
        **({"warnings": compose_warnings} if compose_warnings else {}),
    }
