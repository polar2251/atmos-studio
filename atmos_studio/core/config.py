"""UI-agnostic configuration, presets, CLI argument building, and structure inspection."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote

import numpy as np

JOURNAL_PRESETS: dict[str, tuple[int, int, int]] = {
    "1400×1400": (1400, 1400, 300),
    "700×700": (700, 700, 300),
    "1400×1200": (1400, 1200, 300),
    "1920×1080": (1920, 1080, 300),
    "Nature 1-Col (300 DPI)": (1051, 1051, 300),
    "Nature 2-Col (300 DPI)": (2161, 1440, 300),
    "ACS 1-Col (600 DPI)": (1950, 1950, 600),
    "ACS 2-Col (600 DPI)": (4200, 2400, 600),
}


def composite_rgba_background(pil_rgba: Any, bg_mode: str = "transparent") -> Any:
    """Composite an RGBA ``PIL.Image`` onto ``transparent``, ``dark``, ``white``, or ``#RRGGBB``."""
    from PIL import Image

    img = pil_rgba.convert("RGBA")
    mode = str(bg_mode or "transparent").strip()
    low = mode.lower()
    if not low or low == "transparent":
        return img
    if low == "dark":
        rgb = (17, 20, 25)
    elif low == "white":
        rgb = (255, 255, 255)
    elif mode.startswith("#") and len(mode) == 7:
        try:
            rgb = (int(mode[1:3], 16), int(mode[3:5], 16), int(mode[5:7], 16))
        except ValueError:
            return img
    else:
        return img
    bg = Image.new("RGBA", img.size, (*rgb, 255))
    bg.alpha_composite(img)
    return bg


def _patch_png_phys_bytes(raw: bytes, dpi: int) -> bytes | None:
    """Fast pure-stdlib binary PNG ``pHYs`` chunk patch (returns updated bytes or None)."""
    import struct
    import zlib

    png_sig = b"\x89PNG\r\n\x1a\n"
    if len(raw) < 33 or not raw.startswith(png_sig):
        return None
    ppm = max(1, int(round(int(dpi) / 0.0254)))
    phys_data = struct.pack("!IIB", ppm, ppm, 1)
    phys_chunk = (
        struct.pack("!I", 9)
        + b"pHYs"
        + phys_data
        + struct.pack("!I", zlib.crc32(b"pHYs" + phys_data) & 0xFFFFFFFF)
    )

    out_parts: list[bytes] = [png_sig]
    pos = 8
    n = len(raw)
    inserted = False
    while pos + 12 <= n:
        chunk_len = struct.unpack("!I", raw[pos : pos + 4])[0]
        end = pos + 12 + chunk_len
        if end > n:
            return None
        ctype = raw[pos + 4 : pos + 8]
        if ctype != b"pHYs":
            out_parts.append(raw[pos:end])
        if ctype == b"IHDR" and not inserted:
            out_parts.append(phys_chunk)
            inserted = True
        pos = end
        if ctype == b"IEND":
            break
    if not inserted or pos != n:
        return None
    return b"".join(out_parts)


def embed_png_dpi(png_path: Path, dpi: int = 300) -> bool:
    """Embed physical ``dpi`` metadata into an exported PNG without full recompression when possible."""
    import os
    import tempfile

    p = Path(png_path)
    if not p.is_file():
        return False
    target_dpi = max(72, int(dpi))
    try:
        patched = _patch_png_phys_bytes(p.read_bytes(), target_dpi)
        if patched is not None:
            fd, tmp_name = tempfile.mkstemp(prefix=".phys_", suffix=".png", dir=str(p.parent))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(patched)
                os.replace(tmp_name, p)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except Exception:
                    pass
                raise
            return True
    except Exception:
        pass
    try:
        from PIL import Image

        with Image.open(p) as im:
            im.load()
            im.save(p, format="PNG", dpi=(target_dpi, target_dpi))
        return True
    except Exception:
        return False


MATERIAL_FINISH_PRESETS: dict[str, dict[str, float]] = {
    "studio": {},
    "chalk": {
        "roughness": 0.88,
        "specular": 0.12,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "ao_factor": 0.35,
    },
    "flat": {
        "roughness": 1.0,
        "specular": 0.0,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "ao_factor": 0.0,
    },
    "metallic": {
        "roughness": 0.18,
        "specular": 0.85,
        "metallic": 0.80,
        "coat_weight": 0.25,
        "ao_factor": 0.20,
    },
    "glossy": {
        "roughness": 0.08,
        "specular": 0.90,
        "metallic": 0.08,
        "coat_weight": 0.70,
        "coat_roughness": 0.05,
        "ao_factor": 0.10,
    },
}


def extract_input_path(raw_val: str) -> str:
    """Extract the filesystem path from either a raw path or ``filename (full_path)`` display string."""
    s = str(raw_val or "").strip()
    if s.endswith(")") and " (" in s:
        idx = s.rfind(" (")
        label = s[:idx].strip()
        candidate = s[idx + 2 : -1].strip()
        norm = candidate.replace("\\", "/").rstrip("/")
        cand_name = norm.rsplit("/", 1)[-1] if "/" in norm else Path(candidate).name
        if candidate and cand_name == label:
            return candidate
    return s


def format_input_display(path_or_str: str | Path) -> str:
    """Format a file path for the Input box as ``filename (full_path)`` when a parent path is present."""
    raw = extract_input_path(str(path_or_str))
    if not raw:
        return ""
    norm = raw.replace("\\", "/").rstrip("/")
    name = norm.rsplit("/", 1)[-1] if "/" in norm else Path(raw).name
    if name and name != raw:
        return f"{name} ({raw})"
    return raw


@dataclass
class GuiRenderConfig:
    """Typed render configuration edited by the desktop GUI."""

    input_path: str
    output_path: str = ""
    style: str = "default"
    view_mode: str = "preset"  # "preset" or "file"
    view_preset: str = "iso"
    view_file: str = ""
    fit_view: bool = False
    type_map: str = ""
    replicate: tuple[float, float, float] = (1, 1, 1)
    boundary: tuple[float, float, float, float, float, float] | None = None
    wrap: bool = True
    unwrap: bool = False
    crop_z_mode: str = "none"  # "none", "auto", "custom"
    crop_z_custom: str = "2.0,4.0"
    bonds: str = "style"  # "style", "table", "auto", "none"
    bond_color: str = "style"  # "style", "bicolor", "single"
    radius_scale: float = 1.0
    show_cell: bool = True
    resolution: tuple[int, int] = (1400, 1400)
    samples: int = 64
    blender_exe: str = ""
    save_blend: str = ""
    polyhedra: str = "style"  # "style", "auto", "none"
    background: str = ""  # "", "transparent", "white", "dark", or "#RRGGBB"


def validate_gui_config(cfg: GuiRenderConfig) -> Path:
    """Validate GUI fields before invoking the CLI renderer and return resolved input path."""
    raw_in = extract_input_path(cfg.input_path)
    if not raw_in:
        raise ValueError("Please select an input structure file.")
    in_path = Path(raw_in).expanduser()
    if not in_path.is_file():
        raise FileNotFoundError(f"Input structure file not found: {in_path}")

    if cfg.view_mode == "file":
        if not cfg.view_file.strip():
            raise ValueError("Please select a view.json file or switch to Preset mode.")
        vf = Path(cfg.view_file).expanduser()
        if not vf.is_file():
            raise FileNotFoundError(f"View JSON file not found: {vf}")

    if cfg.resolution[0] < 16 or cfg.resolution[1] < 16:
        raise ValueError("Resolution width and height must be at least 16 px.")
    if cfg.samples < 1:
        raise ValueError("Cycles samples must be >= 1.")
    if cfg.boundary is not None:
        if len(cfg.boundary) != 6 or any(
            float(cfg.boundary[2 * i + 1]) <= float(cfg.boundary[2 * i]) for i in range(3)
        ):
            raise ValueError("Boundary limits must satisfy min < max for all 3 axes.")
    elif any(float(n) <= 0.0 for n in cfg.replicate):
        raise ValueError("Replication counts must be > 0.")
    if cfg.radius_scale <= 0.0:
        raise ValueError("Atom scale must be > 0.")
    return in_path


def _fmt_rep_num(val: float) -> str:
    fv = float(val)
    return str(int(round(fv))) if abs(fv - round(fv)) <= 1e-6 else f"{fv:g}"


def build_render_cli_args(
    cfg: GuiRenderConfig,
    out_png: Path | None = None,
    save_blend: Path | None = None,
) -> list[str]:
    """Translate ``GuiRenderConfig`` into arguments for ``python -m atmos_studio.cli``."""
    view_arg = cfg.view_file.strip() if cfg.view_mode == "file" else cfg.view_preset
    args: list[str] = [
        "render",
        cfg.input_path.strip(),
        "--style",
        cfg.style.strip() or "default",
        "--view",
        view_arg,
        "--replicate",
        _fmt_rep_num(cfg.replicate[0]),
        _fmt_rep_num(cfg.replicate[1]),
        _fmt_rep_num(cfg.replicate[2]),
        "--resolution",
        str(cfg.resolution[0]),
        str(cfg.resolution[1]),
        "--samples",
        str(cfg.samples),
    ]
    if cfg.boundary is not None and len(cfg.boundary) == 6:
        b = tuple(float(x) for x in cfg.boundary)
        if any(abs(b[2 * i]) > 1e-6 or abs(b[2 * i + 1] - 1.0) > 1e-6 for i in range(3)):
            args.extend(["--boundary", *(_fmt_rep_num(x) for x in b)])

    if cfg.unwrap:
        args.append("--unwrap")
    elif not cfg.wrap:
        args.append("--no-wrap")
    if cfg.view_mode == "file" and cfg.fit_view:
        args.append("--fit-view")
    if cfg.type_map.strip():
        args.extend(["--type-map", cfg.type_map.strip()])
    if cfg.crop_z_mode == "auto":
        args.extend(["--crop-z", "auto"])
    elif cfg.crop_z_mode == "custom" and cfg.crop_z_custom.strip():
        args.extend(["--crop-z", cfg.crop_z_custom.strip()])
    if cfg.bonds in ("table", "auto", "none"):
        args.extend(["--bonds", cfg.bonds])
    if cfg.bond_color in ("single", "bicolor"):
        args.extend(["--bond-color", cfg.bond_color])
    if abs(cfg.radius_scale - 1.0) > 1e-6:
        args.extend(["--radius-scale", f"{cfg.radius_scale:.3f}"])
    if not cfg.show_cell:
        args.append("--no-cell")
    if cfg.polyhedra in ("auto", "none"):
        args.extend(["--polyhedra", cfg.polyhedra])
    if cfg.background.strip():
        args.extend(["--background", cfg.background.strip()])
    if cfg.blender_exe.strip():
        args.extend(["--blender", cfg.blender_exe.strip()])

    png_target = out_png if out_png is not None else (Path(cfg.output_path) if cfg.output_path.strip() else None)
    if png_target is not None:
        args.extend(["--out", str(png_target)])

    blend_target = save_blend if save_blend is not None else (Path(cfg.save_blend) if cfg.save_blend.strip() else None)
    if blend_target is not None:
        args.extend(["--save-blend", str(blend_target)])

    return args


def compute_preview_resolution(res_w: int, res_h: int, max_side: int = 400) -> tuple[int, int]:
    """Scale target output resolution down for fast interactive Blender previews."""
    rw = max(16, int(res_w))
    rh = max(16, int(res_h))
    longest = max(rw, rh)
    if longest <= max_side:
        return rw, rh
    scale = max_side / float(longest)
    return max(16, int(round(rw * scale))), max(16, int(round(rh * scale)))


def resolve_batch_output_paths(input_paths: list[Path], out_dir: Path) -> list[Path]:
    """Generate unique output PNG paths in ``out_dir`` even when inputs share identical stems."""
    paths = [Path(p) for p in input_paths]
    stem_counts: dict[str, int] = {}
    for p in paths:
        k = p.stem.lower()
        stem_counts[k] = stem_counts.get(k, 0) + 1
    used_lower: set[str] = set()
    resolved: list[Path] = []
    for p in paths:
        ext_tag = p.suffix.lstrip(".").lower()
        base_stem = f"{p.stem}_{ext_tag}" if stem_counts[p.stem.lower()] > 1 and ext_tag else p.stem
        cand = out_dir / f"{base_stem}.png"
        idx = 2
        while cand.name.lower() in used_lower:
            cand = out_dir / f"{base_stem}_{idx}.png"
            idx += 1
        used_lower.add(cand.name.lower())
        resolved.append(cand)
    return resolved


def select_path_strip_indices(
    total_frames: int,
    max_panels: int = 6,
    pinned_indices: set[int] | None = None,
) -> list[int]:
    """Select frame indices for a NEB/trajectory strip, always preserving first and final frames."""
    n = int(total_frames)
    limit = max(2, int(max_panels))
    if n <= 0:
        return []
    if n <= limit:
        return list(range(n))
    chosen: set[int] = {0, n - 1}
    if pinned_indices:
        for idx in sorted(pinned_indices):
            if 0 < idx < n - 1 and len(chosen) < limit:
                chosen.add(idx)
    if len(chosen) < limit:
        for cand in [int(round(x)) for x in np.linspace(0, n - 1, limit)]:
            if len(chosen) >= limit:
                break
            chosen.add(cand)
    if len(chosen) < limit:
        for cand in range(n):
            if len(chosen) >= limit:
                break
            chosen.add(cand)
    return sorted(chosen)[:limit]


def inspect_structure_summary(
    path: str,
    type_map: str = "",
    replicate: tuple[float, float, float] = (1, 1, 1),
) -> str:
    """Return a compact one-line structure summary via ASE for the GUI inspector banner."""
    p = Path(path).expanduser()
    if not p.is_file():
        return "No structure loaded"
    if p.suffix.lower() == ".json":
        loaded = json.loads(p.read_text(encoding="utf-8"))
        data = loaded[0] if isinstance(loaded, list) and loaded else (loaded if isinstance(loaded, dict) else {})
        syms = data.get("symbols", [])
        elems = ", ".join(sorted(set(syms)))
        eff_rep = tuple(float(r) for r in replicate) if data.get("has_cell", False) else (1.0, 1.0, 1.0)
        n_atoms = int(round(len(syms) * max(0.0, eff_rep[0]) * max(0.0, eff_rep[1]) * max(0.0, eff_rep[2])))
        if data.get("has_cell", False):
            from atmos_studio.viewport3d import compute_cell_parameters

            vecs = data.get("cell", [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
            la, lb, lc, alpha, beta, gamma = compute_cell_parameters(vecs)
            return (
                f"{p.name} | {n_atoms} atoms ({elems}) | "
                f"cell {la*eff_rep[0]:.2f}×{lb*eff_rep[1]:.2f}×{lc*eff_rep[2]:.2f} Å "
                f"({alpha:.1f}°, {beta:.1f}°, {gamma:.1f}°)"
            )
        return f"{p.name} | {n_atoms} atoms ({elems}) | no periodic cell"

    # Defer importing convert (and ASE) until reading non-JSON structure files.
    from atmos_studio.convert import atoms_to_neutral_dict, read_structure

    atoms = read_structure(p, type_map=type_map.strip() or None)
    rep_f = tuple(float(r) for r in replicate)
    if any(abs(r - 1.0) > 1e-6 for r in rep_f) and atoms.cell.rank == 3:
        neutral = atoms_to_neutral_dict(atoms, replicate=rep_f)
        syms = neutral.get("symbols", [])
        elems = ", ".join(sorted(set(syms)))
        la, lb, lc, alpha, beta, gamma = atoms.cell.cellpar()
        pbc_str = "".join("T" if f else "F" for f in neutral.get("pbc", [False, False, False]))
        return (
            f"{p.name} | {len(syms)} atoms ({elems}) | "
            f"{la:.2f}×{lb:.2f}×{lc:.2f} Å ({alpha:.1f}°, {beta:.1f}°, {gamma:.1f}°) | PBC={pbc_str}"
        )
    elems = ", ".join(sorted(set(atoms.get_chemical_symbols())))
    formula = atoms.get_chemical_formula()
    if atoms.cell.rank == 3:
        la, lb, lc, alpha, beta, gamma = atoms.cell.cellpar()
        pbc_str = "".join("T" if f else "F" for f in atoms.pbc)
        return (
            f"{formula} | {len(atoms)} atoms ({elems}) | "
            f"{la:.2f}×{lb:.2f}×{lc:.2f} Å ({alpha:.1f}°, {beta:.1f}°, {gamma:.1f}°) | PBC={pbc_str}"
        )
    return f"{formula} | {len(atoms)} atoms ({elems}) | no periodic cell"


REPORT_EMAIL = "yeol.research@gmail.com"
REPORT_GITHUB_ISSUES_URL = "https://github.com/polar2251/atmos-studio/issues/new"


def _sanitize_report_text(text: str) -> str:
    """Redact accidental API key tokens from user-submitted bug report content."""
    s = str(text or "")
    s = re.sub(r"AIza[0-9A-Za-z_\-]{16,}", "[REDACTED_KEY]", s)
    s = re.sub(r"sk-[0-9A-Za-z_\-]{16,}", "[REDACTED_KEY]", s)
    return s


def build_bug_report_payload(
    category: str = "Bug Report",
    summary: str = "",
    details: str = "",
    diagnostics: dict[str, Any] | None = None,
    include_diagnostics: bool = True,
    recipient_email: str = REPORT_EMAIL,
) -> dict[str, str]:
    """Build sanitized email (mailto & Gmail compose), GitHub Issue URLs, and full report text."""
    cat = str(category or "Bug Report").strip() or "Bug Report"
    clean_summary = _sanitize_report_text(summary).strip() or "Issue / Feedback"
    clean_details = _sanitize_report_text(details).strip() or "(No additional description provided)"
    recipient = str(recipient_email or REPORT_EMAIL).strip() or REPORT_EMAIL
    subject = f"[ATMOS {cat}] {clean_summary}"

    lines = [
        f"Category: {cat}",
        f"Summary: {clean_summary}",
        "",
        "Description:",
        clean_details,
    ]
    if include_diagnostics and isinstance(diagnostics, dict) and diagnostics:
        lines.extend(["", "--- Environment Diagnostics ---"])
        for k, v in diagnostics.items():
            val_txt = _sanitize_report_text(str(v or "")).strip()
            if not val_txt:
                continue
            if "\n" in val_txt:
                lines.append(f"{k}:")
                lines.append(val_txt)
            else:
                lines.append(f"{k}: {val_txt}")

    body = "\n".join(lines).strip()
    url_body = body
    max_url_chars = 1800
    if len(url_body) > max_url_chars:
        suffix = "\n\n[Truncated — use Copy Report for full log]"
        url_body = url_body[: max(200, max_url_chars - len(suffix))].rstrip() + suffix

    q_sub = quote(subject, safe="")
    q_to = quote(recipient, safe="")
    q_body = quote(url_body, safe="")

    return {
        "recipient": recipient,
        "subject": subject,
        "body": body,
        "mailto_url": f"mailto:{recipient}?subject={q_sub}&body={q_body}",
        "gmail_url": f"https://mail.google.com/mail/?view=cm&fs=1&to={q_to}&su={q_sub}&body={q_body}",
        "github_issue_url": f"{REPORT_GITHUB_ISSUES_URL}?title={q_sub}&body={q_body}",
    }


def gui_session_path() -> Path:
    """Return the default path for persisting Qt Studio UI preferences between sessions."""
    return Path.home() / ".atmos" / "gui_session.json"


def load_gui_session(path: Path | None = None) -> dict[str, Any]:
    """Load persisted Qt Studio session preferences, returning ``{}`` when absent or invalid."""
    cfg_path = Path(path) if path is not None else gui_session_path()
    try:
        if not cfg_path.is_file():
            return {}
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_gui_session(data: dict[str, Any], path: Path | None = None) -> bool:
    """Atomically persist Qt Studio session preferences via ``.tmp`` + ``os.replace``."""
    if not isinstance(data, dict):
        return False
    cfg_path = Path(path) if path is not None else gui_session_path()
    tmp_path = cfg_path.with_name(f".{cfg_path.name}.tmp")
    try:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, cfg_path)
        return True
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass
        return False


_CYCLES_SAMPLE_RE = re.compile(r"\bSample\s+(\d+)\s*/\s*(\d+)")


def parse_cycles_sample_progress(line: str) -> tuple[int, int] | None:
    """Extract ``(current, total)`` sample counts from a Blender Cycles stdout progress line."""
    m = _CYCLES_SAMPLE_RE.search(str(line or ""))
    if not m:
        return None
    cur, total = int(m.group(1)), int(m.group(2))
    if total <= 0 or cur < 0 or cur > total:
        return None
    return (cur, total)


_DIFF_STATE_KEYS: tuple[str, ...] = (
    "style",
    "texture",
    "atom_style",
    "palette",
    "bonds",
    "bond_color",
    "scale",
    "show_cell",
    "show_polyhedra",
    "show_hbonds",
    "show_labels",
    "backdrop",
    "save_bg",
    "dof_enabled",
    "z_depth_fade",
    "slice_mode",
    "z_colormap",
    "color_by",
    "resolution",
    "samples",
    "annotations",
    "selected_atoms",
    "light_atoms",
    "custom_element_colors",
    "custom_atom_colors",
)


def _format_diff_val(val: Any) -> str:
    if isinstance(val, dict) and "column" in val and "cmap" in val:  # Color-by-Property state
        col = str(val.get("column") or "none")
        return col if col == "none" else f"{col} ({val.get('cmap')})"
    if isinstance(val, (list, set, dict, tuple)):
        if isinstance(val, tuple):
            return "×".join(str(x) for x in val)
        return str(len(val))
    if isinstance(val, bool):
        return "on" if val else "off"
    return str(val)


def compute_state_diff_summary(before: dict[str, Any], after: dict[str, Any]) -> str:
    """Summarize changed Studio state keys between ``before`` and ``after`` snapshots."""
    diffs: list[str] = []
    for key in _DIFF_STATE_KEYS:
        v_old = before.get(key)
        v_new = after.get(key)
        if v_old != v_new:
            diffs.append(f"{key}: {_format_diff_val(v_old)}→{_format_diff_val(v_new)}")
            if len(diffs) >= 6:
                break
    return ", ".join(diffs) if diffs else "camera/view updated"
