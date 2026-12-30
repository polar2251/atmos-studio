"""Headless CLI for atmos."""

from __future__ import annotations

import argparse
import base64
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import zipfile
from pathlib import Path

from atmos_studio.finishes import DEFAULT_FINISH, FINISH_KEYS, apply_finish_to_material_dict, normalize_finish_key

BLENDER_DOWNLOAD_URL = "https://www.blender.org/download/"
_PYSIDE6_INSTALL_GUIDANCE = (
    "ATMOS Desktop GUI requires PySide6 and PyOpenGL. "
    'Install with: pip install "atmos-studio[gui]"  (or: pip install "atmos-studio[qt]" / pip install PySide6)'
)


def package_dir() -> Path:
    """Return the installed or PyInstaller-bundled ``atmos_studio`` package directory."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        bundled = Path(getattr(sys, "_MEIPASS")) / "atmos_studio"
        if bundled.is_dir():
            return bundled.resolve()
    return Path(__file__).resolve().parent


def package_root() -> Path:
    """Return parent directory of the ``atmos_studio`` package (repo root or site-packages)."""
    return package_dir().parent


def _subprocess_no_window_kwargs() -> dict[str, int]:
    """Hide console windows on Windows when invoked from a GUI process."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flags} if flags else {}


def _style_search_dirs() -> list[Path]:
    """Return candidate directories containing style JSON files (packaged first, then repo)."""
    candidates = [
        package_dir() / "styles",
        package_root() / "styles",
    ]
    seen: set[Path] = set()
    dirs: list[Path] = []
    for d in candidates:
        resolved = d.resolve()
        if resolved not in seen and d.is_dir():
            seen.add(resolved)
            dirs.append(d)
    return dirs


def _collect_style_files() -> dict[str, Path]:
    """Map style stem name -> path across packaged and repo style directories."""
    styles: dict[str, Path] = {}
    for d in _style_search_dirs():
        for p in sorted(d.glob("*.json")):
            styles.setdefault(p.stem, p.resolve())
    return styles


def resolve_style_path(style_arg: str) -> Path:
    """Resolve a style name (e.g. ``default``) or explicit ``.json`` path."""
    candidate = Path(style_arg)
    if candidate.is_file():
        return candidate.resolve()
    for d in _style_search_dirs():
        for path in (d / f"{style_arg}.json", d / style_arg):
            if path.is_file():
                return path.resolve()
    raise FileNotFoundError(f"Style not found: {style_arg!r}")


def _candidate_blender_paths() -> list[Path]:
    """Return OS-specific standard Blender installation paths (newest version first)."""
    candidates: list[Path] = []
    if sys.platform.startswith("win") or os.name == "nt":
        patterns = [
            r"C:\Program Files\Blender Foundation\Blender*\blender.exe",
        ]
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            patterns.append(os.path.join(local_app, "Programs", "Blender Foundation", "Blender*", "blender.exe"))
        for pat in patterns:
            for match in sorted(glob.glob(pat), reverse=True):
                candidates.append(Path(match))
    elif sys.platform == "darwin":
        for pat in (
            "/Applications/Blender*.app/Contents/MacOS/Blender",
            str(Path.home() / "Applications/Blender*.app/Contents/MacOS/Blender"),
        ):
            for match in sorted(glob.glob(pat), reverse=True):
                candidates.append(Path(match))
        candidates.extend([
            Path("/Applications/Blender.app/Contents/MacOS/Blender"),
            Path.home() / "Applications/Blender.app/Contents/MacOS/Blender",
            Path("/opt/homebrew/bin/blender"),
            Path("/usr/local/bin/blender"),
        ])
    else:
        candidates.extend([
            Path("/usr/bin/blender"),
            Path("/usr/local/bin/blender"),
            Path("/snap/bin/blender"),
        ])
        for match in sorted(glob.glob("/opt/blender*/blender"), reverse=True):
            candidates.append(Path(match))
    return candidates


def find_blender_executable(explicit: str | None = None) -> Path:
    """Locate the Blender executable from CLI flag, env var, PATH, or OS install paths."""
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        found = shutil.which(explicit)
        if found:
            return Path(found)
        raise FileNotFoundError(f"Blender executable not found: {explicit}")

    env_exe = os.environ.get("BLENDER_EXE", "").strip()
    if env_exe:
        p = Path(env_exe)
        if p.is_file():
            return p
        found = shutil.which(env_exe)
        if found:
            return Path(found)

    found = shutil.which("blender")
    if found:
        return Path(found)

    for candidate in _candidate_blender_paths():
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate Blender executable. "
        f"Install Blender from {BLENDER_DOWNLOAD_URL}, pass --blender <path>, add blender to PATH, or set BLENDER_EXE."
    )


def _find_addon_init() -> Path:
    """Locate the ``atmos_studio/__init__.py`` template from package or repo."""
    candidates = [
        package_dir() / "addon" / "atmos_studio" / "__init__.py",
        package_root() / "addon" / "atmos_studio" / "__init__.py",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError("Could not locate bundled atmos_studio/__init__.py.")


def _parse_crop_z_opt(val: str | tuple[float, float] | list[float] | None) -> tuple[float, float] | None:
    if val is None:
        return None
    if isinstance(val, (tuple, list)):
        if len(val) != 2:
            raise ValueError(f"Invalid --crop-z value: {val!r}")
        pair = (float(val[0]), float(val[1]))
        if not (math.isfinite(pair[0]) and math.isfinite(pair[1])):
            raise ValueError(f"Non-finite --crop-z value: {val!r}")
        return pair
    s = str(val).strip().lower()
    if not s or s == "none":
        return None
    if s == "auto":
        return (2.0, 4.0)
    parts = [float(x.strip()) for x in s.split(",")]
    if len(parts) == 1:
        pair = (parts[0], parts[0])
    elif len(parts) == 2:
        pair = (parts[0], parts[1])
    else:
        raise ValueError(f"Invalid --crop-z value: {val!r}")
    if not (math.isfinite(pair[0]) and math.isfinite(pair[1])):
        raise ValueError(f"Non-finite --crop-z value: {val!r}")
    return pair


CLI_RESOLUTION_PRESETS: dict[str, tuple[int, int, int]] = {
    "nature_1col": (1051, 1051, 300),
    "nature_2col": (2161, 1440, 300),
    "acs_1col": (1950, 1950, 600),
    "acs_2col": (4200, 2400, 600),
}


def _parse_cli_resolution(tokens: list[str] | tuple[str, ...] | None) -> tuple[tuple[int, int] | None, int | None]:
    """Parse ``--resolution`` as either two integers ``W H``, ``WxH``, or a named journal preset."""
    if not tokens:
        return None, None
    vals = [str(t).strip() for t in tokens if str(t).strip()]
    if not vals:
        return None, None
    if len(vals) == 1:
        raw = vals[0]
        key = raw.lower().replace("-", "_").replace(" ", "_")
        if key in CLI_RESOLUTION_PRESETS:
            w, h, dpi = CLI_RESOLUTION_PRESETS[key]
            return (w, h), dpi
        from atmos_studio.core.config import JOURNAL_PRESETS

        for pname, (pw, ph, pdpi) in JOURNAL_PRESETS.items():
            if pname.lower() == raw.lower():
                return (pw, ph), pdpi
        norm = raw.lower().replace("×", "x")
        if "x" in norm:
            parts = norm.split("x", 1)
            if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
                w, h = int(parts[0].strip()), int(parts[1].strip())
                if w >= 16 and h >= 16:
                    return (w, h), None
        raise ValueError(
            f"Invalid --resolution preset or size: {raw!r}. "
            "Use 'W H', 'WxH', or one of: nature_1col, nature_2col, acs_1col, acs_2col."
        )
    if len(vals) == 2:
        try:
            w, h = int(vals[0]), int(vals[1])
        except ValueError as exc:
            raise ValueError(f"Invalid --resolution dimensions: {vals!r}") from exc
        if w < 16 or h < 16:
            raise ValueError(f"Resolution must be >= 16x16, got {w}x{h}.")
        return (w, h), None
    raise ValueError(f"--resolution expects 1 preset/WxH token or 2 integers (W H), got {len(vals)} tokens.")


class _ResolutionAction(argparse.Action):
    """Parse ``--resolution`` into ``[W, H]`` ints and record inferred preset DPI."""

    def __call__(self, parser, namespace, values, option_string=None):
        try:
            res, inferred_dpi = _parse_cli_resolution(values)
        except ValueError as exc:
            parser.error(str(exc))
            return
        setattr(namespace, self.dest, [int(res[0]), int(res[1])] if res is not None else None)
        if inferred_dpi is not None:
            setattr(namespace, "_inferred_dpi", int(inferred_dpi))


def _plane_arg(text: str) -> dict[str, Any]:
    """argparse ``type`` for ``--plane h,k,l[:offset[:color[:alpha]]]``."""
    from atmos_studio.core.crystallography import parse_lattice_plane_arg

    try:
        return parse_lattice_plane_arg(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _attach_plane_values(argv: list[str]) -> list[str]:
    """Rewrite ``--plane -1,1,0`` as ``--plane=-1,1,0``: argparse otherwise reads a value with a
    leading minus as an unknown option."""
    if "--plane" not in argv:
        return list(argv)
    from atmos_studio.core.crystallography import LATTICE_PLANE_ARG_RE

    out: list[str] = []
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok == "--":
            out.extend(argv[idx:])
            break
        nxt = argv[idx + 1] if idx + 1 < len(argv) else None
        if tok == "--plane" and nxt is not None and nxt.startswith("-") and LATTICE_PLANE_ARG_RE.match(nxt):
            out.append(f"--plane={nxt}")
            idx += 2
            continue
        out.append(tok)
        idx += 1
    return out


def _plane_box_for_payload(
    payload: dict[str, Any],
    replicate: Any,
    boundary: tuple[float, ...] | None,
) -> tuple[Any, tuple[float, float, float, float, float, float]] | None:
    """Unit cell the Miller indices refer to and the displayed fractional box, matching
    ``convert``: an integer ``[0, n]`` box was tiled into a supercell cell (including under
    ``unwrap``), other boxes keep the unit cell. ``None`` without a non-singular 3D cell."""
    import numpy as np

    from atmos_studio.convert import is_integer_supercell_boundary, normalize_boundary_spec

    if not payload.get("has_cell") or not isinstance(payload.get("cell"), list):
        return None
    cell = np.asarray(payload["cell"], dtype=np.float64).reshape((3, 3))
    bounds = normalize_boundary_spec(replicate=tuple(replicate), boundary=boundary)
    int_rep = is_integer_supercell_boundary(bounds)
    if int_rep is not None:
        cell = cell / np.asarray(int_rep, dtype=np.float64)[:, None]
    if abs(float(np.linalg.det(cell))) <= 1e-9:
        return None
    box = (bounds[0][0], bounds[0][1], bounds[1][0], bounds[1][1], bounds[2][0], bounds[2][1])
    return cell, box


def _postprocess_rendered_png(
    out_png: Path,
    payload: dict[str, Any],
    style_dict: dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Apply emitter optical halos, annotations, background compositing, and DPI metadata."""
    if not out_png.is_file():
        return
    eff_bg = str(getattr(args, "background", None) or (style_dict.get("render", {}) or {}).get("background", "transparent") or "transparent").strip()
    target_dpi_raw = getattr(args, "dpi", None)
    target_dpi = max(72, int(target_dpi_raw)) if target_dpi_raw is not None else None

    raw_lights: list[Any] = []
    if isinstance(payload.get("light_sources"), list):
        raw_lights.extend(payload["light_sources"])
    if isinstance(style_dict, dict) and isinstance(style_dict.get("light_sources"), list):
        raw_lights.extend(style_dict["light_sources"])
    has_halos = any(isinstance(lc, dict) and float(lc.get("halo", 0.0)) > 0.01 for lc in raw_lights)
    dimers_ov = style_dict.get("dimers") if isinstance(style_dict, dict) else None
    has_annotations = (
        bool(payload.get("annotations"))
        or (isinstance(style_dict, dict) and bool(style_dict.get("annotations")))
        or (isinstance(dimers_ov, dict) and bool(dimers_ov.get("enabled")) and bool(dimers_ov.get("show_distance")))
    )
    ov_cfg = style_dict.get("overlays", {}) if isinstance(style_dict, dict) else {}
    has_legend = bool(getattr(args, "legend", False)) or (
        isinstance(ov_cfg, dict) and bool(ov_cfg.get("legend", False))
    )
    cb_colors = payload.get("color_by_colors")
    colorbar: tuple[str, float, float, str] | None = None
    if isinstance(cb_colors, list) and any(c for c in cb_colors):
        from atmos_studio.viewport3d import colormap_info_from_meta

        colorbar = colormap_info_from_meta(payload.get("color_by"))
    # Scale bar / reference axes / atom labels are drawn for project renders, mirroring the GUI export.
    project_overlays = getattr(args, "project_overlays", None) or {}
    want_scale_bar = bool(project_overlays.get("scale_bar"))
    want_axes = bool(project_overlays.get("axes"))
    want_labels = bool(project_overlays.get("labels"))
    has_scene_overlays = has_halos or has_annotations or has_legend or colorbar is not None or want_scale_bar or want_axes or want_labels

    if not has_scene_overlays and eff_bg.lower() == "transparent":
        if target_dpi is not None:
            from atmos_studio.core.config import embed_png_dpi

            embed_png_dpi(out_png, target_dpi)
        return

    from PIL import Image
    from atmos_studio.core.config import composite_rgba_background

    with Image.open(out_png) as im_in:
        dpi_meta = im_in.info.get("dpi")
        img = im_in.convert("RGBA")

    if has_scene_overlays:
        from atmos_studio.viewport3d import (
            ViewportScene,
            preset_to_quat,
            render_annotations_overlay,
            render_atom_labels_and_selection_overlay,
            render_colorbar_overlay,
            render_emitter_glow_underlay,
            render_legend_overlay,
            render_reference_axes_overlay,
            render_scale_bar_overlay,
        )

        vp = ViewportScene.from_neutral_dict(
            payload,
            style=style_dict,
            radius_scale=float(getattr(args, "radius_scale", 1.0)),
            bonds_mode="none",
            bond_color=getattr(args, "bond_color", None),
            show_cell=not bool(getattr(args, "no_cell", False)),
        )
        res_x, res_y = img.size
        aspect = res_x / max(1, res_y)
        crop_z = _parse_crop_z_opt(getattr(args, "crop_z", None))
        view_raw = str(getattr(args, "view", "iso"))
        vp_path = Path(view_raw)
        if vp_path.is_file():
            from atmos_studio.core.schema import upgrade_legacy_dict, validate_view_dict

            vd = validate_view_dict(upgrade_legacy_dict(json.loads(vp_path.read_text(encoding="utf-8")), kind="view"))
            vp.apply_view_dict(vd, aspect=aspect, crop_z=crop_z, fit_override=bool(getattr(args, "fit_view", False)))
        else:
            q = preset_to_quat(view_raw, vp.cell_vecs if vp.has_cell else None)
            vp.fit_camera(quat=q, aspect=aspect, crop_z=crop_z)
        overlay_dark = (
            eff_bg.lower() == "dark"
            if eff_bg.lower() in ("dark", "white") or "dark_backdrop" not in project_overlays
            else bool(project_overlays["dark_backdrop"])
        )
        if has_halos:
            img = render_emitter_glow_underlay(img, vp, res_x, res_y)
        if want_scale_bar:
            render_scale_bar_overlay(
                img,
                vp.ortho_scale,
                res_x,
                res_y,
                dark_backdrop=overlay_dark,
                vp=vp,
                transparent_bg=(eff_bg.lower() == "transparent"),
            )
        if want_axes:
            render_reference_axes_overlay(
                img,
                vp.quat,
                axes_pos=tuple(vp.axes_pos),
                show_labels=True,
                dark_backdrop=overlay_dark,
                cell_vecs=vp.cell_vecs if vp.has_cell else None,
                show_disc=False,
            )
        if want_labels:
            render_atom_labels_and_selection_overlay(img, vp, res_x, res_y, draw_labels=True, draw_selection=False)
        if has_annotations:
            render_annotations_overlay(
                img,
                vp,
                res_x,
                res_y,
                dark_backdrop=overlay_dark,
            )
        if has_legend:
            render_legend_overlay(
                img,
                vp,
                res_x,
                res_y,
                dark_backdrop=overlay_dark,
            )
        if colorbar is not None:
            render_colorbar_overlay(
                img,
                str(colorbar[0]),
                float(colorbar[1]),
                float(colorbar[2]),
                title=str(colorbar[3]) if len(colorbar) >= 4 and colorbar[3] else "Z (Å)",
                dark_backdrop=overlay_dark,
                colorbar_pos=project_overlays.get("colorbar_pos"),
            )

    if eff_bg.lower() != "transparent":
        img = composite_rgba_background(img, eff_bg)

    save_kwargs: dict[str, Any] = {"format": "PNG"}
    if target_dpi is not None:
        save_kwargs["dpi"] = (target_dpi, target_dpi)
    elif dpi_meta is not None:
        save_kwargs["dpi"] = dpi_meta
    img.save(out_png, **save_kwargs)


_PROJECT_FIXED_OPTIONS: tuple[tuple[str, Any], ...] = (
    ("replicate", [1.0, 1.0, 1.0]),
    ("boundary", None),
    ("unwrap", False),
    ("no_wrap", False),
    ("format", None),
    ("type_map", None),
    ("lammps_style", None),
    ("index", "-1"),
)


def _reject_project_expansion_flags(args: argparse.Namespace) -> bool:
    """Print an error and return True when a source/expansion flag is given together with a project."""
    for name, default in _PROJECT_FIXED_OPTIONS:
        val = getattr(args, name, default)
        if name == "replicate":
            if val is None or all(abs(float(x) - 1.0) <= 1e-9 for x in val):
                continue
        elif val == default:
            continue
        flag = "--" + name.replace("_", "-")
        print(f"ERROR: {flag} cannot be combined with a project; edit the project's source/expansion instead.", file=sys.stderr)
        return True
    return False


def _render_project(args: argparse.Namespace) -> int:
    """Render an ``.atmos.json`` project: evaluate it, then run the regular Cycles path on the result.

    Explicit CLI options (``--style``, ``--view``, ``--resolution``, ``--samples``, ``--bonds`` ...)
    override the project's presentation; expansion options are fixed by the project.
    """
    from atmos_studio.core.project import ProjectError, evaluate_project, project_stem, write_evaluated_inputs

    if _reject_project_expansion_flags(args):
        return 2
    strict = bool(getattr(args, "strict", False))
    try:
        evaluated = evaluate_project(args.input, verify_hash=strict, strict_style=strict)
    except (ProjectError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for msg in evaluated.warnings:
        print(f"WARNING: {msg}", file=sys.stderr)
    pres = evaluated.presentation
    display = pres["display"]
    if getattr(args, "style", None) is not None:
        # An explicit --style overrides (or clears) the project's saved lattice_planes
        evaluated.structure.pop("lattice_planes", None)
    with tempfile.TemporaryDirectory(prefix="atmos_project_") as tmpdir:
        paths = write_evaluated_inputs(evaluated, tmpdir)
        ns = argparse.Namespace(**vars(args))
        ns.input = paths["structure"]
        if ns.out is None and getattr(ns, "save_blend", None) is None:
            ns.out = evaluated.project_path.with_name(f"{project_stem(evaluated.project_path)}.png")
        if ns.style is None:
            ns.style = str(paths["style"])
        if ns.view is None:
            ns.view = str(paths["view"]) if "view" in paths else "iso"
        if ns.samples is None:
            ns.samples = pres["render"].get("samples")
        if ns.dpi is None and getattr(ns, "_inferred_dpi", None) is None:
            ns.dpi = pres["render"].get("dpi")
        if ns.radius_scale is None:
            ns.radius_scale = float(display["radius_scale"])
        if ns.bonds is None and display["bonds"] != "style":
            ns.bonds = display["bonds"]
        if ns.bond_color is None and display["bond_color"] != "style":
            ns.bond_color = display["bond_color"]
        if getattr(ns, "polyhedra", None) is None and not display["polyhedra"]:
            ns.polyhedra = "none"
        ns.no_cell = bool(ns.no_cell) or not display["show_cell"]
        save_bg = str(pres["save_bg"])
        if ns.background is None and save_bg != "image":
            ns.background = save_bg
        overlays = pres["overlays"]
        ns.project_overlays = {
            "scale_bar": overlays["scale_bar"],
            "axes": overlays["axes"],
            "labels": overlays["labels"],
            "dark_backdrop": pres["backdrop"] != "white",
            "colorbar_pos": overlays.get("colorbar_pos"),
        }
        exp = evaluated.project["expansion"]
        ns._project_plane_basis = _plane_box_for_payload(
            evaluated.structure,
            exp["replicate"],
            tuple(exp["boundary"]) if exp["boundary"] is not None else None,
        )
        return cmd_render(ns)


def _apply_cli_dimers_to_style(style_dict: dict[str, Any], args: argparse.Namespace) -> bool:
    """Merge ``--dimers`` / ``--dimer-*`` CLI flags into ``style_dict['dimers']``."""
    raw_spec = getattr(args, "dimers", None)
    ord_opt = getattr(args, "dimer_order", None)
    no_env = bool(getattr(args, "no_dimer_envelope", False))
    show_dist = bool(getattr(args, "dimer_distance", False))
    if raw_spec is None and ord_opt is None and not no_env and not show_dist:
        return False

    from atmos_studio.core.dimers import merge_dimers_spec, normalize_dimers_config

    cur = dict(style_dict.get("dimers")) if isinstance(style_dict.get("dimers"), dict) else {}
    if raw_spec is not None:
        merged = merge_dimers_spec(cur, raw_spec)
        if merged is not None:
            cur = merged
    elif ord_opt is not None or no_env or show_dist:
        cur.setdefault("enabled", True)
    if ord_opt is not None:
        cur["bond_order"] = "auto" if str(ord_opt).lower() == "auto" else int(ord_opt)
    if no_env:
        cur["envelope"] = False
    if show_dist:
        cur["show_distance"] = True
    style_dict["dimers"] = normalize_dimers_config(cur)
    return True


def cmd_render(args: argparse.Namespace) -> int:
    from atmos_studio.core.project import is_project_path

    if is_project_path(args.input):
        return _render_project(args)
    if getattr(args, "style", None) is None:
        args.style = "default"
    if getattr(args, "view", None) is None:
        args.view = "iso"
    if getattr(args, "radius_scale", None) is None:
        args.radius_scale = 1.0
    raw_res = getattr(args, "resolution", None)
    if isinstance(raw_res, (list, tuple)) and len(raw_res) == 2 and all(isinstance(v, int) for v in raw_res):
        resolved_res: tuple[int, int] | None = (int(raw_res[0]), int(raw_res[1]))
        inferred_dpi = getattr(args, "_inferred_dpi", None)
    else:
        resolved_res, inferred_dpi = _parse_cli_resolution(raw_res)
    explicit_dpi = getattr(args, "dpi", None)
    eff_dpi = int(explicit_dpi) if explicit_dpi is not None else inferred_dpi
    style_path = resolve_style_path(args.style)
    from atmos_studio.core.schema import SchemaValidationError, upgrade_legacy_dict, validate_style_dict, validate_view_dict
    from atmos_studio.elements import VIEW_PRESETS

    try:
        raw_style_json = json.loads(style_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(str(style_path), f"Invalid JSON syntax: {exc}") from exc
    style_dict = validate_style_dict(
        upgrade_legacy_dict(raw_style_json, kind="style")
    )

    raw_view_arg = str(getattr(args, "view", "iso") or "iso")
    pre_view_dict: dict[str, Any] | None = None
    if raw_view_arg.lower() not in VIEW_PRESETS:
        view_p_check = Path(raw_view_arg)
        if not view_p_check.is_file():
            raise FileNotFoundError(f"Unknown preset or missing view file: {raw_view_arg}")
        try:
            raw_view_json = json.loads(view_p_check.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(str(view_p_check), f"Invalid JSON syntax: {exc}") from exc
        pre_view_dict = validate_view_dict(upgrade_legacy_dict(raw_view_json, kind="view"))

    blender_exe = find_blender_executable(args.blender)
    scene_script = package_dir() / "scene_builder.py"

    with tempfile.TemporaryDirectory(prefix="atmos_studio_") as tmpdir:
        tmp_path = Path(tmpdir)
        raw_bnd = getattr(args, "boundary", None)
        eff_bnd = tuple(float(x) for x in raw_bnd) if raw_bnd is not None else None
        want_unwrap = bool(getattr(args, "unwrap", False))
        is_plain_json = (
            args.input.suffix.lower() == ".json"
            and all(abs(float(x) - 1.0) <= 1e-9 for x in args.replicate)
            and eff_bnd is None
            and not want_unwrap
            and not args.format
        )
        if is_plain_json:
            neutral_json = args.input.resolve()
            payload = dict(json.loads(neutral_json.read_text(encoding="utf-8")))
        else:
            from atmos_studio.convert import convert_file

            neutral_json = tmp_path / "structure.json"
            payload = dict(
                convert_file(
                    input_path=args.input,
                    output_json=neutral_json,
                    fmt=args.format,
                    type_map=args.type_map,
                    lammps_style=args.lammps_style,
                    replicate=tuple(args.replicate),
                    wrap=(not args.no_wrap) and (not want_unwrap),
                    index=int(args.index) if args.index.lstrip("-").isdigit() else args.index,
                    boundary=eff_bnd,
                    unwrap=want_unwrap,
                )
            )

        eff_style_path = style_path
        style_dirty = False
        eff_radius_scale = float(args.radius_scale)
        eff_bonds = args.bonds

        atom_style = getattr(args, "atom_style", None)
        if atom_style == "vdw":
            style_dict.setdefault("elements", {})["radius_mode"] = "vdw"
            style_dirty = True
            if eff_bonds is None:
                eff_bonds = "none"
        elif atom_style == "ball-and-stick":
            elems_cfg = style_dict.get("elements")
            if isinstance(elems_cfg, dict) and "radius_mode" in elems_cfg:
                elems_cfg.pop("radius_mode", None)
                style_dirty = True
            if eff_bonds is None:
                eff_bonds = "table"
        elif atom_style == "licorice":
            elems_cfg = style_dict.get("elements")
            if isinstance(elems_cfg, dict) and "radius_mode" in elems_cfg:
                elems_cfg.pop("radius_mode", None)
                style_dirty = True
            eff_radius_scale *= 0.45
            if eff_bonds is None:
                eff_bonds = "table"

        tex_name = getattr(args, "texture", None)
        if tex_name:
            fin_key = normalize_finish_key(tex_name)
            if fin_key and fin_key != DEFAULT_FINISH:
                style_dict["material"] = apply_finish_to_material_dict(style_dict.get("material"), fin_key)
                style_dirty = True

        palette_name = getattr(args, "palette", None)
        if palette_name:
            elems_cfg = style_dict.setdefault("elements", {})
            elems_cfg["color_palette"] = str(palette_name).strip().lower()
            elems_cfg.pop("colors", None)
            elems_cfg.pop("site_colors", None)
            style_dirty = True

        if getattr(args, "legend", False):
            ov_cfg = style_dict.setdefault("overlays", {})
            if isinstance(ov_cfg, dict):
                ov_cfg["legend"] = True
                style_dirty = True

        if getattr(args, "depth_fog", False):
            ov_cfg = style_dict.setdefault("overlays", {})
            if isinstance(ov_cfg, dict):
                ov_cfg["depth_fog"] = True
                style_dirty = True

        if _apply_cli_dimers_to_style(style_dict, args):
            style_dirty = True

        vec_mode_arg = getattr(args, "vectors", None)
        vec_source_arg = getattr(args, "vector_source", None)
        vec_scale_arg = getattr(args, "vector_scale", None)
        vec_color_arg = getattr(args, "vector_color", None)
        vec_cmap_arg = getattr(args, "vector_colormap", None)
        vec_anchor_arg = getattr(args, "vector_anchor", None)
        vec_norm_arg = getattr(args, "vector_normalization", None)
        vec_min_norm_arg = getattr(args, "vector_min_norm", None)
        vec_max_len_arg = getattr(args, "vector_max_len", None)
        vec_shaft_r_arg = getattr(args, "vector_shaft_radius", None)
        vec_head_r_arg = getattr(args, "vector_head_radius", None)
        vec_head_frac_arg = getattr(args, "vector_head_fraction", None)
        vec_vmin_arg = getattr(args, "vector_vmin", None)
        vec_vmax_arg = getattr(args, "vector_vmax", None)
        if any(
            v is not None
            for v in (
                vec_mode_arg,
                vec_source_arg,
                vec_scale_arg,
                vec_color_arg,
                vec_cmap_arg,
                vec_anchor_arg,
                vec_norm_arg,
                vec_min_norm_arg,
                vec_max_len_arg,
                vec_shaft_r_arg,
                vec_head_r_arg,
                vec_head_frac_arg,
                vec_vmin_arg,
                vec_vmax_arg,
            )
        ):
            vec_cfg = style_dict.setdefault("vectors", {})
            if not isinstance(vec_cfg, dict):
                vec_cfg = {}
                style_dict["vectors"] = vec_cfg
            if vec_mode_arg is not None:
                m_low = str(vec_mode_arg).strip().lower()
                vec_cfg["mode"] = m_low
                vec_cfg["enabled"] = m_low != "none"
                if m_low != "custom" and vec_source_arg is None:
                    vec_cfg.pop("source", None)
            if vec_source_arg is not None:
                vec_cfg["source"] = str(vec_source_arg).strip()
                if str(vec_cfg.get("mode", "none")).strip().lower() == "none":
                    vec_cfg["mode"] = "custom"
                if vec_mode_arg is None:
                    vec_cfg["enabled"] = True
            if vec_scale_arg is not None:
                vec_cfg["scale"] = float(vec_scale_arg)
            if vec_color_arg is not None:
                vec_cfg["color"] = str(vec_color_arg).strip()
            if vec_cmap_arg is not None:
                vec_cfg["colormap"] = str(vec_cmap_arg).strip().lower()
            if vec_anchor_arg is not None:
                vec_cfg["anchor"] = str(vec_anchor_arg).strip().lower()
            if vec_norm_arg is not None:
                vec_cfg["normalization"] = str(vec_norm_arg).strip().lower()
            if vec_min_norm_arg is not None:
                vec_cfg["min_norm"] = float(vec_min_norm_arg)
            if vec_max_len_arg is not None:
                vec_cfg["max_len"] = float(vec_max_len_arg)
            if vec_shaft_r_arg is not None:
                vec_cfg["shaft_radius"] = float(vec_shaft_r_arg)
            if vec_head_r_arg is not None:
                vec_cfg["head_radius"] = float(vec_head_r_arg)
            if vec_head_frac_arg is not None:
                vec_cfg["head_fraction"] = float(vec_head_frac_arg)
            if vec_vmin_arg is not None:
                vec_cfg["vmin"] = float(vec_vmin_arg)
            if vec_vmax_arg is not None:
                vec_cfg["vmax"] = float(vec_vmax_arg)
            style_dict = validate_style_dict(style_dict)
            style_dirty = True

        iso_path_arg = getattr(args, "isosurface", None)
        iso_val_arg = getattr(args, "isovalue", None)
        iso_dual_arg = getattr(args, "iso_dual", None)
        iso_alpha_arg = getattr(args, "iso_alpha", None)
        iso_pos_col_arg = getattr(args, "iso_pos_color", None)
        iso_neg_col_arg = getattr(args, "iso_neg_color", None)
        iso_style_arg = getattr(args, "iso_style", None)
        iso_source_arg = getattr(args, "iso_source", None)
        iso_format_arg = getattr(args, "iso_format", None)
        iso_stride_arg = getattr(args, "iso_stride", None)
        iso_norm_vol_arg = getattr(args, "iso_normalize_volume", None)
        has_iso_cli_override = any(
            v is not None
            for v in (
                iso_path_arg,
                iso_val_arg,
                iso_dual_arg,
                iso_alpha_arg,
                iso_pos_col_arg,
                iso_neg_col_arg,
                iso_style_arg,
                iso_source_arg,
                iso_format_arg,
                iso_stride_arg,
                iso_norm_vol_arg,
            )
        )
        if has_iso_cli_override:
            raw_iso_cfg = style_dict.get("isosurfaces")
            target_idx = 0
            if isinstance(raw_iso_cfg, list):
                enabled_idx = next(
                    (i for i, item in enumerate(raw_iso_cfg) if isinstance(item, dict) and bool(item.get("enabled", True))),
                    0,
                )
                target_idx = enabled_idx
                iso_cfg = (
                    dict(raw_iso_cfg[target_idx])
                    if (raw_iso_cfg and isinstance(raw_iso_cfg[target_idx], dict))
                    else {}
                )
            elif isinstance(raw_iso_cfg, dict):
                iso_cfg = dict(raw_iso_cfg)
            else:
                iso_cfg = {}

            if iso_path_arg is not None:
                raw_ip = str(iso_path_arg).strip()
                if raw_ip.lower() == "none":
                    iso_cfg["enabled"] = False
                else:
                    iso_cfg["enabled"] = True
                    iso_cfg["file"] = raw_ip
            elif "enabled" not in iso_cfg:
                iso_cfg["enabled"] = True

            if iso_val_arg is not None:
                iso_cfg["isovalue"] = float(iso_val_arg)
            if iso_dual_arg is not None:
                iso_cfg["dual"] = bool(iso_dual_arg)
            if iso_alpha_arg is not None:
                iso_cfg["alpha"] = float(iso_alpha_arg)
            if iso_pos_col_arg is not None:
                iso_cfg["pos_color"] = str(iso_pos_col_arg).strip()
            if iso_neg_col_arg is not None:
                iso_cfg["neg_color"] = str(iso_neg_col_arg).strip()
            if iso_style_arg is not None:
                iso_cfg["style"] = str(iso_style_arg).strip().lower()
            if iso_source_arg is not None:
                iso_cfg["source"] = str(iso_source_arg).strip()
            if iso_format_arg is not None:
                iso_cfg["format"] = str(iso_format_arg).strip().lower()
            if iso_stride_arg is not None:
                iso_cfg["stride"] = int(iso_stride_arg)
                iso_cfg.pop("step", None)
                iso_cfg.pop("downsample", None)
            if iso_norm_vol_arg is not None:
                iso_cfg["normalize_volume"] = bool(iso_norm_vol_arg)

            if isinstance(raw_iso_cfg, list) and raw_iso_cfg:
                new_list = list(raw_iso_cfg)
                new_list[target_idx] = iso_cfg
                style_dict["isosurfaces"] = new_list
            else:
                style_dict["isosurfaces"] = iso_cfg
            style_dict = validate_style_dict(style_dict)
            style_dirty = True

        payload_dirty = False
        iso_style_block = style_dict.get("isosurfaces")
        if iso_style_block is not None:
            from atmos_studio.convert import attach_volumetric_isosurface_to_payload
            from atmos_studio.core.isosurface import is_volumetric_file

            if isinstance(iso_style_block, list):
                iso_specs_list = [s for s in iso_style_block if isinstance(s, dict)]
                first_iso_sp = next(
                    (s for s in iso_specs_list if bool(s.get("enabled", True))),
                    iso_specs_list[0] if iso_specs_list else {},
                )
                has_any_iso_file = any(str(s.get("file") or "").strip() for s in iso_specs_list)
            elif isinstance(iso_style_block, dict):
                first_iso_sp = iso_style_block
                has_any_iso_file = bool(str(iso_style_block.get("file") or "").strip())
            else:
                first_iso_sp = {}
                has_any_iso_file = False

            eff_iso_file: Path | None = None
            if iso_path_arg is not None and str(iso_path_arg).strip().lower() != "none":
                eff_iso_file = Path(str(iso_path_arg).strip()).expanduser()
            elif not str(first_iso_sp.get("file") or "").strip() and (
                is_volumetric_file(args.input)
                or (args.format and str(args.format).strip().lower() in ("cube", "cub", "chgcar", "chg", "aeccar", "locpot", "elfcar", "parchg"))
            ):
                eff_iso_file = args.input

            has_prebaked_iso = (
                is_plain_json
                and iso_path_arg is None
                and isinstance(payload.get("isosurfaces"), list)
                and len(payload["isosurfaces"]) > 0
            )
            if not has_prebaked_iso and (eff_iso_file is not None or has_any_iso_file or payload.get("volumetric")):
                payload = attach_volumetric_isosurface_to_payload(
                    payload,
                    iso_path=eff_iso_file,
                    iso_spec=iso_style_block,
                    replicate=tuple(args.replicate),
                    boundary=eff_bnd,
                )
                payload_dirty = True
        atom_color_specs = getattr(args, "atom_color", None)
        atom_mat_specs = getattr(args, "atom_material", None)
        atom_style_specs = getattr(args, "atom_style_override", None)
        if atom_color_specs or atom_mat_specs or atom_style_specs:
            from atmos_studio.elements import (
                normalize_atom_style_name,
                parse_atom_spec_assignments,
            )

            syms = list(payload.get("symbols", []))
            n_at = len(syms)
            from atmos_studio.elements import resolve_per_atom_override

            def _expand_per_atom_list(raw_ov: Any) -> list[str]:
                return [str(resolve_per_atom_override(raw_ov, i, n_at) or "") for i in range(n_at)]

            if atom_color_specs:
                by_el, by_idx = parse_atom_spec_assignments(atom_color_specs, num_atoms=n_at)
                if by_el:
                    elem_cols = style_dict.setdefault("elements", {}).setdefault("colors", {})
                    elem_cols.update(by_el)
                    style_dirty = True
                if by_idx:
                    cur_ac = _expand_per_atom_list(payload.get("atom_colors"))
                    for idx_k, val_c in by_idx.items():
                        cur_ac[idx_k] = val_c
                    payload["atom_colors"] = cur_ac
                    payload_dirty = True
            if atom_mat_specs:
                from atmos_studio.elements import bake_material_finish_names

                by_el, by_idx = parse_atom_spec_assignments(atom_mat_specs, num_atoms=n_at)
                if by_el:
                    by_el_mat = style_dict.setdefault("material", {}).setdefault("by_element", {})
                    for el_k, val_m in by_el.items():
                        norm_m = normalize_finish_key(val_m)
                        if not norm_m:
                            raise ValueError(
                                f"Unknown --atom-material finish {val_m!r} for {el_k}; "
                                f"expected one of {', '.join(FINISH_KEYS)}"
                            )
                        by_el_mat[el_k] = norm_m
                    bake_material_finish_names(style_dict["material"])
                    style_dirty = True
                if by_idx:
                    cur_am = _expand_per_atom_list(payload.get("atom_materials"))
                    for idx_k, val_m in by_idx.items():
                        norm_m = normalize_finish_key(val_m)
                        if not norm_m:
                            raise ValueError(
                                f"Unknown --atom-material finish {val_m!r} for atom {idx_k}; "
                                f"expected one of {', '.join(FINISH_KEYS)}"
                            )
                        cur_am[idx_k] = norm_m
                    payload["atom_materials"] = cur_am
                    payload_dirty = True
            if atom_style_specs:
                by_el, by_idx = parse_atom_spec_assignments(atom_style_specs, num_atoms=n_at)
                cur_as = _expand_per_atom_list(payload.get("atom_styles"))
                for i_at, sym_at in enumerate(syms):
                    if sym_at in by_el:
                        cur_as[i_at] = normalize_atom_style_name(by_el[sym_at])
                for idx_k, val_s in by_idx.items():
                    cur_as[idx_k] = normalize_atom_style_name(val_s)
                payload["atom_styles"] = cur_as
                payload_dirty = True

        light_els = getattr(args, "light_element", None)
        if light_els:
            from atmos_studio.elements import resolve_style_light_sources

            style_dict.setdefault("light_sources", []).append(
                {
                    "element": list(light_els),
                    "color": getattr(args, "light_color", None) or "auto",
                    "intensity": float(args.light_power if getattr(args, "light_power", None) is not None else 1.0),
                    "halo": float(args.light_halo if getattr(args, "light_halo", None) is not None else 1.0),
                }
            )
            style_dict_lights = resolve_style_light_sources(
                payload.get("symbols", []),
                style_dict,
                payload.get("light_sources"),
                payload.get("site_labels"),
                payload.get("colors"),
            )
            payload["light_sources"] = style_dict_lights
            style_dirty = True
            payload_dirty = True

        measure_specs = getattr(args, "measure", None)
        tilt_specs = getattr(args, "tilt", None)
        caption_specs = getattr(args, "caption", None)
        if measure_specs or tilt_specs or caption_specs:
            from atmos_studio.core.measurements import parse_cli_annotation_specs

            parsed_ann = parse_cli_annotation_specs(measure_specs, tilt_specs, caption_specs)
            if parsed_ann:
                cur_anns = style_dict.get("annotations")
                if not isinstance(cur_anns, list):
                    cur_anns = []
                cur_anns.extend(parsed_ann)
                style_dict["annotations"] = cur_anns
                style_dirty = True

        cli_planes = getattr(args, "plane", None) or []
        style_planes = style_dict.get("lattice_planes") or []
        if cli_planes or (style_planes and not isinstance(payload.get("lattice_planes"), list)):
            from atmos_studio.core.crystallography import normalize_lattice_planes
            from atmos_studio.viewport3d import build_lattice_plane_meshes

            all_planes = normalize_lattice_planes([*style_planes, *cli_planes])
            if cli_planes:
                style_dict["lattice_planes"] = all_planes
                style_dirty = True
            plane_basis = getattr(args, "_project_plane_basis", None) or _plane_box_for_payload(
                payload, args.replicate, eff_bnd
            )
            if plane_basis is None and cli_planes:
                raise ValueError("--plane needs a structure with a periodic 3D cell")
            if plane_basis is not None:
                # Index against the unit cell and clip to the replicated box (GUI / OpenGL parity)
                payload["lattice_planes"] = build_lattice_plane_meshes(
                    all_planes,
                    plane_basis[0],
                    origin=payload.get("origin") or (0.0, 0.0, 0.0),
                    boundary=plane_basis[1],
                )
                payload_dirty = True

        z_cmap_name = str(getattr(args, "z_colormap", None) or "none").strip().lower()
        if z_cmap_name != "none" and payload.get("positions"):
            from atmos_studio.viewport3d import compute_z_colormap_colors

            payload["colors"] = compute_z_colormap_colors(payload["positions"], z_cmap_name)[0]
            payload["z_colormap"] = z_cmap_name
            payload_dirty = True

        slice_mode_arg = str(getattr(args, "slice", None) or "none").strip().lower()
        slice_depth_arg = getattr(args, "slice_depth", None)
        z_fade_flag = bool(getattr(args, "z_depth_fade", False))
        if z_fade_flag or slice_mode_arg != "none":
            from atmos_studio.core.measurements import compute_depth_fade_alphas
            from atmos_studio.viewport3d import compute_slice_mask

            pos_l = payload.get("positions", [])
            n_at_s = len(payload.get("symbols", []))
            if len(pos_l) == n_at_s and n_at_s > 0:
                raw_al = payload.get("alphas")
                cur_alphas = [float(a) for a in raw_al] if isinstance(raw_al, list) and len(raw_al) == n_at_s else [1.0] * n_at_s
                if z_fade_flag:
                    z_al = compute_depth_fade_alphas(pos_l, min_alpha=0.25, max_alpha=1.0)
                    cur_alphas = [round(a * za, 3) for a, za in zip(cur_alphas, z_al)]
                if slice_mode_arg != "none":
                    raw_d = 0.5 if slice_depth_arg is None else float(slice_depth_arg)
                    depth_frac = max(0.05, min(1.0, raw_d / 100.0 if raw_d > 1.0 else raw_d))
                    has_c = bool(payload.get("has_cell", False))
                    s_mask = compute_slice_mask(
                        pos_l,
                        mode=slice_mode_arg,
                        depth_fraction=depth_frac,
                        cell_vecs=payload.get("cell") if has_c else None,
                        origin=payload.get("origin") if has_c else None,
                    )
                    cur_alphas = [a if keep else 0.0 for a, keep in zip(cur_alphas, s_mask)]
                payload["alphas"] = cur_alphas
                payload_dirty = True

        poly_mode = str(getattr(args, "polyhedra", "style") or "style").lower()
        poly_cfg = style_dict.get("polyhedra", {})
        style_poly_enabled = isinstance(poly_cfg, dict) and bool(poly_cfg.get("enabled", False))
        need_poly_compute = (
            poly_mode == "auto"
            or (poly_mode == "style" and style_poly_enabled and "polyhedra" not in payload)
        )
        if poly_mode == "none" and "polyhedra" in payload:
            payload.pop("polyhedra", None)
            payload_dirty = True
        elif need_poly_compute:
            from atmos_studio.core.topology import BondRules
            from atmos_studio.viewport3d import find_coordination_polyhedra

            raw_br = payload.get("bond_rules")
            eff_br = BondRules.from_dict(raw_br) if isinstance(raw_br, dict) else None
            payload["polyhedra"] = find_coordination_polyhedra(
                payload.get("symbols", []),
                payload.get("positions", []),
                style=style_dict,
                cell_vecs=payload.get("cell") if payload.get("has_cell") else None,
                pbc=payload.get("pbc"),
                bond_rules=eff_br,
            )
            payload_dirty = True

        eff_view_arg = str(args.view)
        eff_fit_view = bool(args.fit_view)
        need_cam_override = any(
            v is not None
            for v in (
                getattr(args, "zoom", None),
                getattr(args, "orbit", None),
                getattr(args, "center_element", None),
                getattr(args, "focus_element", None),
                getattr(args, "dof_blur", None),
                getattr(args, "dof_fstop", None),
            )
        )
        if need_cam_override:
            import numpy as np
            from atmos_studio.viewport3d import ViewportScene, preset_to_quat, quat_to_axes

            def_res = (style_dict.get("camera", {}) or {}).get("default_resolution", [1400, 1400])
            res_w, res_h = resolved_res if resolved_res is not None else (int(def_res[0]), int(def_res[1]))
            aspect = res_w / max(1, res_h)
            crop_z = _parse_crop_z_opt(args.crop_z)
            vp = ViewportScene.from_neutral_dict(
                payload,
                style=style_dict,
                radius_scale=eff_radius_scale,
                bonds_mode=eff_bonds,
                bond_color=args.bond_color,
                show_cell=not args.no_cell,
            )
            if pre_view_dict is not None:
                vp.apply_view_dict(pre_view_dict, aspect=aspect, crop_z=crop_z, fit_override=eff_fit_view)
            else:
                q = preset_to_quat(eff_view_arg, vp.cell_vecs if vp.has_cell else None)
                vp.fit_camera(quat=q, aspect=aspect, crop_z=crop_z)

            center_els = getattr(args, "center_element", None)
            if center_els:
                el_set = {str(e).strip() for e in center_els}
                syms = payload.get("symbols", [])
                pos = payload.get("positions", [])
                pts = [pos[i] for i, sym in enumerate(syms) if str(sym) in el_set and i < len(pos)]
                if pts:
                    vp.target = np.mean(np.asarray(pts, dtype=np.float64), axis=0)

            orbit_deg = getattr(args, "orbit", None)
            if orbit_deg is not None and len(orbit_deg) == 2:
                vp.orbit(math.radians(float(orbit_deg[0])), math.radians(float(orbit_deg[1])))

            zoom_val = getattr(args, "zoom", None)
            if zoom_val is not None and float(zoom_val) > 0.0:
                vp.zoom(1.0 / float(zoom_val))

            focus_els = getattr(args, "focus_element", None)
            dof_blur = getattr(args, "dof_blur", None)
            dof_fstop = getattr(args, "dof_fstop", None)
            if focus_els or dof_blur is not None or dof_fstop is not None:
                fp: np.ndarray | None = None
                if focus_els:
                    f_set = {str(e).strip() for e in focus_els}
                    syms = payload.get("symbols", [])
                    pos = payload.get("positions", [])
                    pts_f = [pos[i] for i, sym in enumerate(syms) if str(sym) in f_set and i < len(pos)]
                    if pts_f:
                        fp = np.mean(np.asarray(pts_f, dtype=np.float64), axis=0)
                _, _, back = quat_to_axes(vp.quat)
                offset = float(np.dot(fp - vp.target, back)) if fp is not None else 0.0
                if dof_blur is not None:
                    blur_v = max(0.05, min(2.0, float(dof_blur)))
                elif dof_fstop is not None:
                    blur_v = max(0.15, min(2.0, 2.4 / max(0.5, float(dof_fstop))))
                else:
                    blur_v = 0.6
                aperture = round(0.12 * blur_v, 5)
                dof_dict: dict[str, Any] = {
                    "enabled": True,
                    "focus_offset": round(offset, 3),
                    "aperture": aperture,
                }
                if fp is not None:
                    dof_dict["focus_point"] = [round(float(v), 5) for v in fp]
                payload["dof"] = dof_dict
                payload_dirty = True
                vp.dof_enabled = True
                vp.dof_focus_offset = offset
                vp.dof_aperture = aperture
                if dof_fstop is not None:
                    vp.dof_fstop = float(dof_fstop)

            eff_view_path = tmp_path / "cli_view.json"
            eff_view_path.write_text(json.dumps(vp.to_view_dict(res_w, res_h), indent=2), encoding="utf-8")
            eff_view_arg = str(eff_view_path)
            eff_fit_view = False

        if style_dirty:
            style_dict = validate_style_dict(style_dict)
            eff_style_path = tmp_path / "cli_style.json"
            eff_style_path.write_text(json.dumps(style_dict, indent=2), encoding="utf-8")

        if payload_dirty:
            neutral_json = tmp_path / "structure.json"
            neutral_json.write_text(json.dumps(payload), encoding="utf-8")

        blender_args = [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(scene_script),
            "--",
            "--structure",
            str(neutral_json),
            "--style",
            str(eff_style_path),
            "--view",
            eff_view_arg,
        ]
        if args.out is not None:
            blender_args.extend(["--out", str(args.out.resolve())])
        if args.save_blend is not None:
            blender_args.extend(["--save-blend", str(args.save_blend.resolve())])
        if args.crop_z is not None:
            blender_args.extend(["--crop-z", args.crop_z])
        if resolved_res is not None:
            blender_args.extend(["--resolution", str(resolved_res[0]), str(resolved_res[1])])
        if args.samples is not None:
            blender_args.extend(["--samples", str(args.samples)])
        if eff_bonds is not None:
            blender_args.extend(["--bonds", eff_bonds])
        if args.bond_color is not None:
            blender_args.extend(["--bond-color", args.bond_color])
        if eff_radius_scale != 1.0:
            blender_args.extend(["--radius-scale", str(eff_radius_scale)])
        if args.no_cell:
            blender_args.append("--no-cell")
        if eff_fit_view:
            blender_args.append("--fit-view")

        # Ensure Blender Python can import atmos_studio.*
        env = os.environ.copy()
        root_str = str(package_root())
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str

        proc = subprocess.run(blender_args, env=env, **_subprocess_no_window_kwargs())
        if proc.returncode == 0 and args.out is not None and not getattr(args, "raw_rgba", False):
            post_args = argparse.Namespace(**vars(args))
            post_args.resolution = list(resolved_res) if resolved_res is not None else None
            post_args.dpi = eff_dpi
            post_args.view = eff_view_arg
            post_args.fit_view = eff_fit_view
            post_args.radius_scale = eff_radius_scale
            post_args.bonds = eff_bonds
            _postprocess_rendered_png(args.out.resolve(), payload, style_dict, post_args)
        return proc.returncode


def cmd_inspect(args: argparse.Namespace) -> int:
    """Inspect a structure file and output formula, elements, site_labels, cell, and companion files."""
    from collections import Counter

    from atmos_studio.core.project import ProjectError, evaluate_project, is_project_path

    in_path = args.input.expanduser().resolve()
    raw_bnd = getattr(args, "boundary", None)
    eff_bnd = tuple(float(x) for x in raw_bnd) if raw_bnd is not None else None
    want_unwrap = bool(getattr(args, "unwrap", False))
    project_info: dict[str, Any] | None = None
    if is_project_path(in_path):
        if _reject_project_expansion_flags(args):
            return 2
        try:
            evaluated = evaluate_project(in_path)
        except (ProjectError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        payload = evaluated.structure
        project_info = {
            "source": str(evaluated.source_path),
            "frame_index": evaluated.frame_index,
            "n_frames": evaluated.n_frames,
            "pipeline_steps": len(evaluated.project["pipeline"]),
            "pipeline_diagnostics": dict(evaluated.pipeline_diagnostics),
            "color_by": evaluated.structure.get("color_by"),
            "probes": len(evaluated.probes),
            "warnings": list(evaluated.warnings),
        }
    elif (
        in_path.suffix.lower() == ".json"
        and all(abs(float(x) - 1.0) <= 1e-9 for x in args.replicate)
        and eff_bnd is None
        and not args.no_wrap
        and not want_unwrap
        and not args.format
    ):
        payload = json.loads(in_path.read_text(encoding="utf-8"))
    else:
        from atmos_studio.convert import convert_file

        with tempfile.TemporaryDirectory(prefix="atomic_inspect_") as tmpdir:
            payload = convert_file(
                input_path=in_path,
                output_json=Path(tmpdir) / "inspect.json",
                fmt=args.format,
                type_map=args.type_map,
                lammps_style=args.lammps_style,
                replicate=tuple(args.replicate),
                wrap=(not args.no_wrap) and (not want_unwrap),
                index=int(args.index) if args.index.lstrip("-").isdigit() else args.index,
                boundary=eff_bnd,
                unwrap=want_unwrap,
            )

    syms = [str(s) for s in payload.get("symbols", [])]
    pos = payload.get("positions", [])
    counts = dict(Counter(syms))
    formula = "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in counts.items())
    site_labels = payload.get("site_labels") or []
    unique_sites = sorted({str(s) for s in site_labels if str(s or "").strip()})
    zs = [float(p[2]) for p in pos if len(p) >= 3]
    has_cell = bool(payload.get("has_cell", False))
    cell_lengths = None
    cell_angles = None
    if has_cell and payload.get("cell") is not None:
        from atmos_studio.viewport3d import compute_cell_parameters

        la, lb, lc, al, be, ga = compute_cell_parameters(payload["cell"])
        cell_lengths = [round(la, 4), round(lb, 4), round(lc, 4)]
        cell_angles = [round(al, 2), round(be, 2), round(ga, 2)]

    comp_style = in_path.with_suffix(".style.json")
    comp_view = in_path.with_suffix(".view.json")
    vec_fields: list[str] = []
    if isinstance(payload.get("vectors"), dict):
        vec_fields.extend(str(k) for k in payload["vectors"].keys())
    for legacy_vk in ("forces", "magmoms"):
        if payload.get(legacy_vk) is not None and legacy_vk not in vec_fields:
            vec_fields.append(legacy_vk)
    info = {
        "input": str(in_path),
        "formula": formula,
        "atom_count": len(syms),
        "element_counts": counts,
        "unique_site_labels": unique_sites,
        "vector_fields": vec_fields,
        "has_cell": has_cell,
        "pbc": list(payload.get("pbc", [False, False, False])),
        "cell_lengths": cell_lengths,
        "cell_angles": cell_angles,
        "z_min": round(min(zs), 4) if zs else 0.0,
        "z_max": round(max(zs), 4) if zs else 0.0,
        "volumetric": payload.get("volumetric"),
        "companion_style": str(comp_style) if project_info is None and comp_style.is_file() else None,
        "companion_view": str(comp_view) if project_info is None and comp_view.is_file() else None,
    }
    if project_info is not None:
        info["project"] = project_info
    if getattr(args, "check", False):
        from atmos_studio.core.diagnostics import diagnose_structure

        info["diagnostics"] = diagnose_structure(payload)
    if getattr(args, "json", False):
        print(json.dumps(info, indent=2))
    else:
        print(f"{in_path.name}: {formula} ({len(syms)} atoms) | pbc={info['pbc']} | z=[{info['z_min']}, {info['z_max']}] Å")
        if cell_lengths:
            print(f"  cell: a={cell_lengths[0]} b={cell_lengths[1]} c={cell_lengths[2]} Å | angles={cell_angles}°")
        if unique_sites:
            print(f"  site_labels: {', '.join(unique_sites)}")
        if vec_fields:
            print(f"  vectors: {', '.join(vec_fields)}")
        vol_meta = info.get("volumetric")
        if isinstance(vol_meta, dict):
            gshape = vol_meta.get("grid_shape") or []
            gstr = "x".join(str(v) for v in gshape) if gshape else "?"
            vmin_v = vol_meta.get("value_min", 0.0)
            vmax_v = vol_meta.get("value_max", 0.0)
            print(
                f"  volumetric: {vol_meta.get('format', '?')} | grid={gstr} | "
                f"units={vol_meta.get('units', '?')} | range=[{vmin_v:.4g}, {vmax_v:.4g}] | "
                f"spin_diff={bool(vol_meta.get('has_spin_diff', False))}"
            )
        if info["companion_style"] or info["companion_view"]:
            print(f"  companions: style={info['companion_style']} view={info['companion_view']}")
        if project_info is not None:
            print(
                f"  project: source={project_info['source']} frame={project_info['frame_index']}/{project_info['n_frames']} "
                f"pipeline={project_info['pipeline_steps']} step(s) probes={project_info['probes']}"
            )
            for msg in project_info["warnings"]:
                print(f"  WARNING: {msg}")
        diag = info.get("diagnostics")
        if isinstance(diag, dict):
            print(f"  diagnostics: status={diag['status']} class={diag['system_class']} issues={len(diag.get('issues', []))}")
            for it in diag.get("issues", []):
                print(f"    [{it['severity'].upper()}] {it['code']}: {it['fix_hint']}")
    return 0


def cmd_look(args: argparse.Namespace) -> int:
    """Headless semantic visual inspection with 2x2 physics-annotated contact sheet."""
    from atmos_studio.core.look import run_look

    focus_list: list[int] | None = None
    raw_focus = getattr(args, "focus", None)
    if raw_focus:
        focus_list = []
        for tok in str(raw_focus).replace(";", ",").split(","):
            tok_s = tok.strip()
            if not tok_s:
                continue
            if "-" in tok_s and tok_s.count("-") == 1:
                a_s, b_s = tok_s.split("-", 1)
                if a_s.strip().isdigit() and b_s.strip().isdigit():
                    lo, hi = int(a_s.strip()), int(b_s.strip())
                    focus_list.extend(range(min(lo, hi), max(lo, hi) + 1))
                    continue
            try:
                focus_list.append(int(tok_s))
            except ValueError:
                print(f"ERROR: invalid --focus atom index {tok_s!r} (expected integer or lo-hi range)", file=sys.stderr)
                return 2

    common = {
        "auto_style": not bool(getattr(args, "no_auto", False)),
        "check": not bool(getattr(args, "no_check", False)),
        "layout": str(getattr(args, "layout", "2x2")),
        "size": int(getattr(args, "size", 768)),
        "view": str(getattr(args, "view", "iso")),
        "focus_atoms": focus_list,
        "dimers": getattr(args, "dimers", None),
        "style_path": getattr(args, "style", None),
        "save_style": getattr(args, "save_style", None),
        "save_view": getattr(args, "save_view", None),
    }
    from atmos_studio.core.project import ProjectError, is_project_path, look_project

    if is_project_path(args.input):
        if _reject_project_expansion_flags(args):
            return 2
        if getattr(args, "sync_gui", False):
            print("ERROR: --sync-gui cannot be combined with a project; open the project in the GUI instead.", file=sys.stderr)
            return 2
        try:
            res = look_project(args.input, out_png=args.out, **common)
        except (ProjectError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        for msg in res["project"]["warnings"]:
            print(f"WARNING: {msg}", file=sys.stderr)
        return _print_look_result(res, as_json=bool(getattr(args, "json", False)))

    res = run_look(
        args.input,
        out_png=args.out,
        **common,
        replicate=tuple(getattr(args, "replicate", [1, 1, 1])),
        boundary=tuple(float(x) for x in args.boundary) if getattr(args, "boundary", None) is not None else None,
        index=getattr(args, "index", "-1"),
        type_map=getattr(args, "type_map", None),
        fmt=getattr(args, "format", None),
        lammps_style=getattr(args, "lammps_style", None),
        no_wrap=bool(getattr(args, "no_wrap", False)),
        unwrap=bool(getattr(args, "unwrap", False)),
        sync_gui=bool(getattr(args, "sync_gui", False)),
    )
    return _print_look_result(res, as_json=bool(getattr(args, "json", False)))


def _print_look_result(res: dict[str, Any], *, as_json: bool) -> int:
    if as_json:
        print(json.dumps(res, separators=(",", ":")))
    else:
        diag = res.get("diagnostics") or {}
        st = diag.get("status", "ok").upper()
        print(f"[{st}] {res['image']} ({res['size'][0]}x{res['size'][1]}, {res['elapsed_ms']} ms, class={res['system_class']})")
        for it in diag.get("issues", []):
            print(f"  [{it['severity'].upper()}] {it['code']}: {it['fix_hint']}")
        print(f"  next: {res['recommended_render_cmd']}")
    return 0


def cmd_convert(args: argparse.Namespace) -> int:
    from atmos_studio.convert import convert_file

    convert_file(
        input_path=args.input,
        output_json=args.out,
        fmt=args.format,
        type_map=args.type_map,
        lammps_style=args.lammps_style,
        replicate=tuple(args.replicate),
        wrap=(not args.no_wrap) and (not bool(getattr(args, "unwrap", False))),
        index=int(args.index) if args.index.lstrip("-").isdigit() else args.index,
        boundary=tuple(float(x) for x in args.boundary) if getattr(args, "boundary", None) is not None else None,
        unwrap=bool(getattr(args, "unwrap", False)),
    )
    print(f"Wrote neutral JSON -> {args.out}")
    return 0


def cmd_styles(_args: argparse.Namespace) -> int:
    styles = _collect_style_files()
    if not styles:
        print("No style JSON files found.")
        return 1
    for stem, path in sorted(styles.items()):
        print(f"{stem}: {path}")
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Validate one or more ``.style.json`` / ``.view.json`` files against v1.0 schemas."""
    from atmos_studio.core.schema import SchemaValidationError, validate_file

    if getattr(args, "upgrade", False) and getattr(args, "strict", False):
        print("ERROR: --upgrade and --strict cannot be used together.", file=sys.stderr)
        return 1

    eff_upgrade = bool(getattr(args, "upgrade", False)) and not bool(getattr(args, "strict", False))
    kind = str(getattr(args, "kind", "auto") or "auto")

    expanded_paths: list[Path] = []
    for raw in args.files:
        raw_str = str(raw)
        if any(ch in raw_str for ch in "*?["):
            matches = sorted(glob.glob(raw_str))
            if not matches:
                print(f"ERROR: No files matched pattern: {raw_str}", file=sys.stderr)
                return 1
            expanded_paths.extend(Path(m) for m in matches)
        else:
            expanded_paths.append(Path(raw_str))

    from atmos_studio.core.project import is_project_path

    failures = 0
    for file_path in expanded_paths:
        if kind == "project" or (kind == "auto" and is_project_path(file_path)):
            failures += 0 if _validate_project_file(file_path, strict=bool(getattr(args, "strict", False))) else 1
            continue
        try:
            validate_file(file_path, kind=kind, upgrade=eff_upgrade)
            print(f"OK: {file_path}")
        except (SchemaValidationError, OSError) as exc:
            print(f"ERROR: {file_path}: {exc}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


def _validate_project_file(path: Path, *, strict: bool) -> bool:
    """Check a project manifest, its source file (fingerprint, SHA-256) and its style; print the outcome."""
    from atmos_studio.core.project import check_project

    try:
        project, src_path, frames, warnings = check_project(path, strict=strict)
    except (ValueError, OSError) as exc:  # ProjectError is a ValueError; unreadable sources raise either
        print(f"ERROR: {path}: {exc}", file=sys.stderr)
        return False
    for msg in warnings:
        print(f"WARNING: {path}: {msg}", file=sys.stderr)
    fp = project["source"].get("fingerprint") or {}
    print(
        f"OK: {path} (project -> {src_path.name}, {len(frames)} frame(s), "
        f"{fp.get('n_atoms', '?')} atoms {fp.get('formula', '')}, {len(project['pipeline'])} pipeline step(s))"
    )
    return True


def _stage_addon_bundle(target_dir: Path) -> None:
    """Populate ``target_dir`` with a self-contained ``atmos_studio`` addon."""
    pkg = package_dir()
    root = package_root()
    target_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(_find_addon_init(), target_dir / "__init__.py")
    shutil.copy2(pkg / "elements.py", target_dir / "elements.py")
    shutil.copy2(pkg / "finishes.py", target_dir / "finishes.py")
    shutil.copy2(pkg / "scene_builder.py", target_dir / "scene_builder.py")
    schema_py = pkg / "core" / "schema.py"
    if schema_py.is_file():
        shutil.copy2(schema_py, target_dir / "schema.py")
    vectors_py = pkg / "core" / "vectors.py"
    if vectors_py.is_file():
        shutil.copy2(vectors_py, target_dir / "vectors.py")
    isosurface_py = pkg / "core" / "isosurface.py"
    if isosurface_py.is_file():
        shutil.copy2(isosurface_py, target_dir / "isosurface.py")
    dimers_py = pkg / "core" / "dimers.py"
    if dimers_py.is_file():
        shutil.copy2(dimers_py, target_dir / "dimers.py")
    schemas_src = pkg / "schemas"
    if schemas_src.is_dir():
        schemas_dst = target_dir / "schemas"
        schemas_dst.mkdir(exist_ok=True)
        for sp_schema in sorted(schemas_src.glob("*.json")):
            shutil.copy2(sp_schema, schemas_dst / sp_schema.name)
    for legal_name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        for base in (root, pkg, Path.cwd()):
            src = base / legal_name
            if src.is_file():
                shutil.copy2(src, target_dir / legal_name)
                break

    styles_target = target_dir / "styles"
    styles_target.mkdir(exist_ok=True)
    for stem, sp in _collect_style_files().items():
        shutil.copy2(sp, styles_target / f"{stem}.json")

    config_payload = {
        "python_exe": sys.executable,
        "repo_root": str(package_root()),
    }
    (target_dir / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")


def cmd_install_addon(args: argparse.Namespace) -> int:
    """Install self-contained ``atmos_studio`` addon into Blender or export a zip."""
    if args.zip is not None:
        zip_path = args.zip.resolve()
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="atomic_addon_zip_") as tmpdir:
            bundle_dir = Path(tmpdir) / "atmos_studio"
            _stage_addon_bundle(bundle_dir)
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for file_path in sorted(bundle_dir.rglob("*")):
                    if file_path.is_file():
                        arcname = Path("atmos_studio") / file_path.relative_to(bundle_dir)
                        zf.write(file_path, arcname.as_posix())
        print(f"Created addon zip -> {zip_path}")
        return 0

    blender_exe = find_blender_executable(args.blender)
    if args.addons_dir is not None:
        addons_dir = args.addons_dir
    else:
        probe = subprocess.run(
            [
                str(blender_exe),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python-expr",
                "import bpy; print('ADDONS_DIR=' + bpy.utils.user_resource('SCRIPTS', path='addons'))",
            ],
            capture_output=True,
            text=True,
            check=True,
            **_subprocess_no_window_kwargs(),
        )
        addons_dir = None
        for line in probe.stdout.splitlines():
            if line.startswith("ADDONS_DIR="):
                addons_dir = Path(line.split("=", 1)[1].strip())
                break
        if addons_dir is None:
            raise RuntimeError("Could not detect Blender user addons directory.")

    target_dir = addons_dir / "atmos_studio"
    _stage_addon_bundle(target_dir)

    if not args.no_enable:
        subprocess.run(
            [
                str(blender_exe),
                "--background",
                "--python-exit-code",
                "1",
                "--python-expr",
                "import bpy; bpy.ops.preferences.addon_enable(module='atmos_studio'); bpy.ops.wm.save_userpref()",
            ],
            check=True,
            **_subprocess_no_window_kwargs(),
        )
    print(f"Installed addon 'atmos_studio' -> {target_dir}")
    return 0


def render_app_logo_with_blender(
    png_out: Path | None = None,
    ico_out: Path | None = None,
    blender_exe: Path | None = None,
) -> tuple[Path, Path]:
    """Render a modern low-glare 3D molecule app icon (dark-glass squircle) in Blender Cycles."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    assets_dir = Path(__file__).resolve().parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    png_target = (png_out or (assets_dir / "logo.png")).resolve()
    ico_target = (ico_out or (assets_dir / "logo.ico")).resolve()
    blender = find_blender_executable(str(blender_exe) if blender_exe else None)
    scene_script = Path(__file__).resolve().parent / "scene_builder.py"

    # Place atoms in the iso camera frame (az=35 deg, el=20 deg) so all 3 bonds & 4 spheres read cleanly at 16-256 px
    logo_structure = {
        "schema_version": 1,
        "source": "logo",
        "symbols": ["Si", "O", "C", "N"],
        "positions": [
            [0.0, 0.0, 0.0],
            [-0.59, -0.42, 2.02],
            [1.35, -1.35, -0.92],
            [-1.36, 1.75, -1.16],
        ],
        "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        "pbc": [False, False, False],
        "has_cell": False,
        "origin": [0.0, 0.0, 0.0],
    }
    logo_style = {
        "name": "logo_modern_studio",
        "elements": {
            "colors": {
                "Si": "#14B8A6",
                "O": "#FB923C",
                "C": "#38BDF8",
                "N": "#F8FAFC",
            },
            "radii": {
                "Si": 0.88,
                "O": 0.72,
                "C": 0.72,
                "N": 0.74,
            },
            "radius_scale": 1.0,
        },
        "material": {
            "roughness": 0.48,
            "specular": 0.35,
            "metallic": 0.04,
            "coat_weight": 0.06,
            "subsurface_weight": 0.05,
            "ao_factor": 0.16,
            "metal": {"roughness": 0.44, "specular": 0.40, "metallic": 0.08, "coat_weight": 0.06},
            "nonmetal": {"roughness": 0.50, "specular": 0.32, "metallic": 0.02, "coat_weight": 0.05},
        },
        "atom_mesh": {"segments": 48, "ring_count": 24, "smooth": True},
        "bonds": {
            "enabled": True,
            "mode": "table",
            "color_mode": "bicolor",
            "radius": 0.22,
            "segments": 28,
            "smooth": True,
            "cutoffs": {"Si-O": 2.7, "Si-C": 2.7, "Si-N": 2.7},
        },
        "cell": {"enabled": False},
        "lighting": {
            "sun": {"energy": 1.75, "rotation_deg": [28.0, -18.0, 24.0]},
            "fill": {"energy": 210.0, "size": 22.0, "distance": 11.0, "elevation_deg": 24.0, "azimuth_deg": -48.0},
            "rim": {"energy": 95.0, "size": 14.0, "distance": 12.0, "elevation_deg": -15.0, "azimuth_deg": 195.0},
            "background_strength": 0.70,
            "background_color": [0.92, 0.94, 0.97],
        },
        "camera": {"margin": 1.05},
        "render": {"resolution": [640, 640], "samples": 48, "transparent": True},
    }

    with tempfile.TemporaryDirectory(prefix="atomic_logo_") as tmpdir:
        tmp_path = Path(tmpdir)
        s_json = tmp_path / "logo_struct.json"
        st_json = tmp_path / "logo_style.json"
        raw_png = tmp_path / "raw_mol.png"
        s_json.write_text(json.dumps(logo_structure, indent=2), encoding="utf-8")
        st_json.write_text(json.dumps(logo_style, indent=2), encoding="utf-8")

        env = os.environ.copy()
        root_str = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str

        subprocess.run(
            [
                str(blender),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(scene_script),
                "--",
                "--structure",
                str(s_json),
                "--style",
                str(st_json),
                "--view",
                "iso",
                "--out",
                str(raw_png),
            ],
            check=True,
            env=env,
            **_subprocess_no_window_kwargs(),
        )

        fg = Image.open(raw_png).convert("RGBA")
        ss_size = 1024
        size = 512

        # Sleek dark-slate vertical gradient squircle with soft teal core glow and glass rim
        t = np.linspace(0.0, 1.0, ss_size, dtype=np.float32)[:, None]
        grad_rgb = np.empty((ss_size, ss_size, 4), dtype=np.uint8)
        grad_rgb[:, :, 0] = np.round((1.0 - t) * 24 + t * 10).astype(np.uint8)
        grad_rgb[:, :, 1] = np.round((1.0 - t) * 32 + t * 14).astype(np.uint8)
        grad_rgb[:, :, 2] = np.round((1.0 - t) * 48 + t * 22).astype(np.uint8)
        grad_rgb[:, :, 3] = 255
        grad_img = Image.fromarray(grad_rgb, mode="RGBA")

        glow = Image.new("RGBA", (ss_size, ss_size), (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow, "RGBA")
        glow_draw.ellipse((212, 200, 812, 800), fill=(20, 184, 166, 56))
        glow_draw.ellipse((320, 140, 704, 460), fill=(56, 189, 248, 28))
        glow = glow.filter(ImageFilter.GaussianBlur(radius=120))
        grad_img.alpha_composite(glow)

        mask = Image.new("L", (ss_size, ss_size), 0)
        mask_draw = ImageDraw.Draw(mask)
        mask_draw.rounded_rectangle((24, 24, ss_size - 24, ss_size - 24), radius=232, fill=255)

        badge_ss = Image.new("RGBA", (ss_size, ss_size), (0, 0, 0, 0))
        badge_ss.paste(grad_img, (0, 0), mask)

        rim_draw = ImageDraw.Draw(badge_ss, "RGBA")
        rim_draw.rounded_rectangle(
            (28, 28, ss_size - 28, ss_size - 28),
            radius=228,
            fill=None,
            outline=(255, 255, 255, 34),
            width=4,
        )
        rim_draw.rounded_rectangle(
            (24, 24, ss_size - 24, ss_size - 24),
            radius=232,
            fill=None,
            outline=(45, 212, 191, 140),
            width=6,
        )

        bbox = fg.getbbox()
        if bbox is not None:
            fg = fg.crop(bbox)
        target_box = int(ss_size * 0.74)
        scale = target_box / max(1, max(fg.width, fg.height))
        nw = max(1, int(round(fg.width * scale)))
        nh = max(1, int(round(fg.height * scale)))
        fg_resized = fg.resize((nw, nh), Image.Resampling.LANCZOS)
        dx = (ss_size - nw) // 2
        dy = (ss_size - nh) // 2

        # Soft drop shadow under the 3D molecule inside the squircle
        alpha_ch = fg_resized.getchannel("A")
        shadow_layer = Image.new("RGBA", (ss_size, ss_size), (0, 0, 0, 0))
        shadow_tint = Image.new("RGBA", (nw, nh), (0, 0, 0, 115))
        shadow_layer.paste(shadow_tint, (dx, dy + 18), alpha_ch)
        shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=24))
        badge_ss.alpha_composite(shadow_layer)
        badge_ss.alpha_composite(fg_resized, dest=(dx, dy))

        badge = badge_ss.resize((size, size), Image.Resampling.LANCZOS)

        png_target.parent.mkdir(parents=True, exist_ok=True)
        badge.save(png_target, format="PNG")
        ico_target.parent.mkdir(parents=True, exist_ok=True)
        badge.save(
            ico_target,
            format="ICO",
            sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
        )
    return png_target, ico_target


def render_welcome_loop_with_blender(
    gif_out: Path | None = None,
    blender_exe: Path | None = None,
    n_frames: int = 72,
) -> Path:
    """Pre-render a seamlessly looping 360° style-switching 3D welcome animation via Blender Cycles."""
    import copy
    from PIL import Image

    if n_frames < 8 or n_frames % 4 != 0:
        raise ValueError("n_frames must be a positive multiple of 4 (at least 8).")

    assets_dir = Path(__file__).resolve().parent / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    gif_target = (gif_out or (assets_dir / "welcome_loop.gif")).resolve()
    blender = find_blender_executable(str(blender_exe) if blender_exe else None)
    scene_script = Path(__file__).resolve().parent / "scene_builder.py"

    logo_structure = {
        "schema_version": 1,
        "source": "welcome_loop",
        "symbols": ["Si", "O", "C", "N"],
        "positions": [
            [0.0, 0.0, 0.0],
            [-0.59, -0.42, 2.02],
            [1.35, -1.35, -0.92],
            [-1.36, 1.75, -1.16],
        ],
        "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        "pbc": [False, False, False],
        "has_cell": False,
        "origin": [0.0, 0.0, 0.0],
    }

    base_style: dict[str, Any] = {
        "elements": {
            "colors": {"Si": "#14B8A6", "O": "#FB923C", "C": "#38BDF8", "N": "#F1F5F9"},
            "radii": {"Si": 0.86, "O": 0.70, "C": 0.70, "N": 0.74},
            "radius_scale": 1.0,
        },
        "material": {
            "roughness": 0.28,
            "specular": 0.55,
            "metallic": 0.05,
            "coat_weight": 0.05,
            "subsurface_weight": 0.02,
            "ao_factor": 0.14,
            "metal": {"roughness": 0.26, "specular": 0.65, "metallic": 0.15, "coat_weight": 0.05},
            "nonmetal": {"roughness": 0.30, "specular": 0.50, "metallic": 0.0, "coat_weight": 0.05},
        },
        "atom_mesh": {"segments": 32, "ring_count": 16, "smooth": True},
        "bonds": {
            "enabled": True,
            "mode": "table",
            "color_mode": "bicolor",
            "radius": 0.19,
            "segments": 20,
            "smooth": True,
            "cutoffs": {"Si-O": 2.7, "Si-C": 2.7, "Si-N": 2.7},
        },
        "cell": {"enabled": False},
        "lighting": {
            "sun": {"energy": 2.4, "rotation_deg": [38.0, -22.0, 32.0]},
            "fill": {"energy": 160.0, "size": 16.0, "distance": 11.0, "elevation_deg": 24.0, "azimuth_deg": -52.0},
            "rim": {"energy": 85.0, "size": 12.0, "distance": 12.0, "elevation_deg": -12.0, "azimuth_deg": 195.0},
            "background_strength": 0.55,
            "background_color": [0.9, 0.92, 0.95],
        },
        "camera": {"margin": 1.06},
        "render": {"resolution": [360, 360], "samples": 16, "transparent": True},
    }

    style_studio = copy.deepcopy(base_style)
    style_studio["name"] = "welcome_studio"

    style_matte = copy.deepcopy(base_style)
    style_matte["name"] = "welcome_matte"
    style_matte["material"] = {
        "roughness": 0.92,
        "specular": 0.05,
        "metallic": 0.0,
        "coat_weight": 0.0,
        "subsurface_weight": 0.04,
        "ao_factor": 0.16,
        "metal": {"roughness": 0.92, "specular": 0.05, "metallic": 0.0, "coat_weight": 0.0},
        "nonmetal": {"roughness": 0.92, "specular": 0.05, "metallic": 0.0, "coat_weight": 0.0},
    }

    style_licorice = copy.deepcopy(base_style)
    style_licorice["name"] = "welcome_licorice"
    style_licorice["elements"]["radius_scale"] = 0.44
    style_licorice["bonds"]["radius"] = 0.27
    style_licorice["material"]["roughness"] = 0.34

    style_vdw = copy.deepcopy(base_style)
    style_vdw["name"] = "welcome_vdw"
    style_vdw["elements"]["radius_scale"] = 1.78
    style_vdw["bonds"]["enabled"] = False
    style_vdw["bonds"]["mode"] = "none"
    style_vdw["material"] = {
        "roughness": 0.24,
        "specular": 0.72,
        "metallic": 0.28,
        "coat_weight": 0.12,
        "subsurface_weight": 0.0,
        "ao_factor": 0.16,
        "metal": {"roughness": 0.22, "specular": 0.75, "metallic": 0.35, "coat_weight": 0.15},
        "nonmetal": {"roughness": 0.28, "specular": 0.65, "metallic": 0.20, "coat_weight": 0.10},
    }

    styles_list = [style_studio, style_matte, style_licorice, style_vdw]

    driver_code = """
import json, math, sys
from pathlib import Path
import bpy
from mathutils import Vector

script_dir = str(Path(sys.argv[sys.argv.index('--') + 1]))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
import scene_builder

cfg = json.loads(Path(sys.argv[sys.argv.index('--') + 2]).read_text(encoding='utf-8'))
structure = cfg['structure']
styles = cfg['styles']
out_dir = Path(cfg['out_dir'])
n_frames = int(cfg['n_frames'])
seg_len = n_frames // 4
target = Vector((-0.15, -0.005, -0.015))
el = math.radians(20.0)

def render_angle(scene, cam_obj, frame_idx, out_path):
    az = math.radians(35.0 + frame_idx * (360.0 / n_frames))
    view_dir = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    rot_quat = (-view_dir).to_track_quat('-Z', 'Y')
    cam_obj.location = target + view_dir * 200.0
    cam_obj.rotation_mode = 'QUATERNION'
    cam_obj.rotation_quaternion = rot_quat
    cam_obj.data.ortho_scale = 7.8
    scene.render.filepath = str(out_path.resolve())
    bpy.ops.render.render(write_still=True)

for s_idx, style in enumerate(styles):
    scene_builder.build_scene(
        structure=structure,
        style=style,
        view='iso',
        resolution=(360, 360),
        reset_factory=True,
    )
    scene = bpy.context.scene
    scene_builder._apply_fast_preview_cycles_settings(scene)
    cam_obj = scene.camera
    start_k = s_idx * seg_len
    for k in range(start_k, start_k + seg_len):
        render_angle(scene, cam_obj, k, out_dir / f'main_{k:02d}.png')
    for offset, tag in ((3, 'blend3'), (2, 'blend2'), (1, 'blend1')):
        pk = (start_k - offset) % n_frames
        render_angle(scene, cam_obj, pk, out_dir / f'{tag}_{pk:02d}.png')
"""

    with tempfile.TemporaryDirectory(prefix="atomic_welcome_") as tmpdir:
        tmp_path = Path(tmpdir)
        frames_dir = tmp_path / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        cfg_json = tmp_path / "welcome_cfg.json"
        driver_py = tmp_path / "render_welcome_driver.py"
        cfg_json.write_text(
            json.dumps(
                {
                    "structure": logo_structure,
                    "styles": styles_list,
                    "out_dir": str(frames_dir),
                    "n_frames": n_frames,
                }
            ),
            encoding="utf-8",
        )
        driver_py.write_text(driver_code, encoding="utf-8")

        env = os.environ.copy()
        root_str = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str

        subprocess.run(
            [
                str(blender),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(driver_py),
                "--",
                str(scene_script.parent),
                str(cfg_json),
            ],
            check=True,
            env=env,
            **_subprocess_no_window_kwargs(),
        )

        # Solid backdrop matching the GUI canvas (#0F1115) prevents 8-bit GIF glow banding
        backdrop = Image.new("RGBA", (360, 360), (15, 17, 21, 255))

        composited: list[Image.Image] = []
        for k in range(n_frames):
            fg = Image.open(frames_dir / f"main_{k:02d}.png").convert("RGBA")
            for tag, weight in (("blend3", 0.25), ("blend2", 0.50), ("blend1", 0.75)):
                bp = frames_dir / f"{tag}_{k:02d}.png"
                if bp.is_file():
                    fg = Image.blend(fg, Image.open(bp).convert("RGBA"), weight)
                    break
            frame = backdrop.copy()
            frame.alpha_composite(fg)
            composited.append(frame.convert("P", palette=Image.Palette.ADAPTIVE, colors=255))

        gif_target.parent.mkdir(parents=True, exist_ok=True)
        composited[0].save(
            gif_target,
            save_all=True,
            append_images=composited[1:],
            duration=95,
            loop=0,
            optimize=True,
        )
    return gif_target


def ensure_app_icon(target_path: Path | None = None) -> Path:
    """Return the multi-size Windows ``.ico`` studio app icon (using bundled Blender-rendered asset)."""
    bundled_ico = package_dir() / "assets" / "logo.ico"
    ico_path = (target_path or (Path.home() / ".atmos" / "atmos_studio.ico")).expanduser()
    ico_path.parent.mkdir(parents=True, exist_ok=True)

    if bundled_ico.is_file() and bundled_ico.stat().st_size > 0:
        if target_path is None:
            if not ico_path.is_file() or ico_path.read_bytes() != bundled_ico.read_bytes():
                shutil.copy2(bundled_ico, ico_path)
            return ico_path
        if not ico_path.is_file() or ico_path.stat().st_size == 0:
            shutil.copy2(bundled_ico, ico_path)
        return ico_path

    if ico_path.is_file() and ico_path.stat().st_size > 0:
        return ico_path

    from PIL import Image, ImageDraw
    from atmos_studio.viewport3d import build_sphere_sprite

    size = 256
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rounded_rectangle((10, 10, 246, 246), radius=54, fill=(15, 19, 28, 255), outline=(20, 184, 166, 220), width=5)

    draw.ellipse((46, 46, 210, 210), outline=(45, 212, 191, 55), width=3)

    centers = {"top": (128.0, 74.0), "left": (78.0, 166.0), "right": (178.0, 166.0)}
    for a, b in (("top", "left"), ("top", "right"), ("left", "right")):
        p0, p1 = centers[a], centers[b]
        draw.line((p0[0], p0[1], p1[0], p1[1]), fill=(148, 163, 184, 240), width=16)

    specs = (
        ("top", "#FB923C", 84, 0.90, 0.0),
        ("left", "#38BDF8", 78, 0.90, 0.0),
        ("right", "#14B8A6", 86, 0.90, 0.0),
    )
    for key, col, diam, rough, metal in specs:
        sp = build_sphere_sprite(hex_color=col, roughness=rough, specular=0.06, metallic=metal, coat_weight=0.0, size=diam)
        cx, cy = centers[key]
        canvas.alpha_composite(sp, dest=(int(round(cx - diam * 0.5)), int(round(cy - diam * 0.5))))

    canvas.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    return ico_path


def _resolve_gui_exe(target_exe: Path | None = None) -> Path:
    """Resolve the best GUI executable path (standalone dist .exe, frozen exe, or Scripts GUI launcher)."""
    if target_exe is not None:
        p = Path(target_exe).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Target executable not found: {p}")
        return p
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve()

    candidates = [
        Path.cwd() / "dist" / "AtmosStudio" / "AtmosStudio.exe",
        package_root() / "dist" / "AtmosStudio" / "AtmosStudio.exe",
        Path.home() / ".atmos" / "dist" / "AtmosStudio" / "AtmosStudio.exe",
        Path(sys.executable).parent / "Scripts" / "AtmosStudio.exe",
        Path(sys.executable).parent / "Scripts" / "atmos-gui.exe",
    ]
    for name in ("AtmosStudio", "atmos-gui", "atmos-studio"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate AtmosStudio.exe or atmos-gui.exe. "
        "Run 'atmos install-desktop --build-exe' or 'pip install .'."
    )


def _collect_bundled_example_entries(
    ex_dir: Path, sep: str = os.pathsep, *, include_debug_qa: bool = True
) -> list[str]:
    """Collect structure and companion files under ``examples/`` for PyInstaller ``--add-data``.

    ``examples/_debug_qa`` is untracked in git so clean/CI release builds exclude it automatically;
    pass ``include_debug_qa=False`` to strip it explicitly when packaging from a local dev tree.
    """
    allowed_exts = {".cif", ".vasp", ".xyz", ".extxyz", ".json", ".cube"}
    entries: list[str] = []
    if not ex_dir.is_dir():
        return entries
    for sp in sorted(ex_dir.rglob("*")):
        if not include_debug_qa and "_debug_qa" in sp.relative_to(ex_dir).parts:
            continue
        if sp.is_file() and (
            sp.suffix.lower() in allowed_exts
            or sp.name.upper().startswith(("LOCPOT", "POSCAR", "CONTCAR", "CHGCAR"))
        ):
            rel_parent = sp.relative_to(ex_dir).parent
            dest = "examples" if str(rel_parent) == "." else f"examples/{rel_parent.as_posix()}"
            entries.append(f"{sp}{sep}{dest}")
    return entries


def _standalone_add_data_entries(pkg: Path, root: Path, sep: str = os.pathsep) -> list[str]:
    """Return PyInstaller ``--add-data`` entries required by ``AtmosStudio.exe`` and its Blender workers."""
    add_data_entries = [
        f"{pkg / 'styles'}{sep}atmos_studio/styles",
        f"{pkg / 'addon' / 'atmos_studio' / '__init__.py'}{sep}atmos_studio/addon/atmos_studio",
        f"{pkg / 'scene_builder.py'}{sep}atmos_studio",
        f"{pkg / 'elements.py'}{sep}atmos_studio",
        f"{pkg / 'finishes.py'}{sep}atmos_studio",
        f"{pkg / '__init__.py'}{sep}atmos_studio",
    ]
    if (pkg / "core" / "schema.py").is_file():
        add_data_entries.append(f"{pkg / 'core' / 'schema.py'}{sep}atmos_studio/core")
    if (pkg / "core" / "vectors.py").is_file():
        add_data_entries.append(f"{pkg / 'core' / 'vectors.py'}{sep}atmos_studio/core")
    if (pkg / "core" / "isosurface.py").is_file():
        add_data_entries.append(f"{pkg / 'core' / 'isosurface.py'}{sep}atmos_studio/core")
    if (pkg / "core" / "dimers.py").is_file():
        add_data_entries.append(f"{pkg / 'core' / 'dimers.py'}{sep}atmos_studio/core")
    if (pkg / "core" / "relax_worker.py").is_file():  # run as a script by an external Python
        add_data_entries.append(f"{pkg / 'core' / 'relax_worker.py'}{sep}atmos_studio/core")
    for legal_name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        for base in (root, pkg, Path.cwd()):
            lp = base / legal_name
            if lp.is_file():
                add_data_entries.append(f"{lp}{sep}LICENSES")
                break
    if (pkg / "assets").is_dir():
        add_data_entries.append(f"{pkg / 'assets'}{sep}atmos_studio/assets")
    if (pkg / "schemas").is_dir():
        add_data_entries.append(f"{pkg / 'schemas'}{sep}atmos_studio/schemas")
    if (pkg / "skills").is_dir():
        add_data_entries.append(f"{pkg / 'skills'}{sep}atmos_studio/skills")
    for ex_dir in (pkg.parent / "examples", root / "examples", Path.cwd() / "examples"):
        if ex_dir.is_dir():
            add_data_entries.extend(_collect_bundled_example_entries(ex_dir, sep=sep))
            break
    return add_data_entries


def build_standalone_exe(output_dir: Path | None = None, install_shortcuts: bool = True) -> Path:
    """Build a standalone windowless Windows ``AtmosStudio.exe`` bundle via PyInstaller."""
    if output_dir is not None:
        dist_root = Path(output_dir).expanduser().resolve()
    elif (Path.cwd() / "pyproject.toml").is_file():
        dist_root = (Path.cwd() / "dist").resolve()
    else:
        dist_root = (Path.home() / ".atmos" / "dist").resolve()
    dist_root.mkdir(parents=True, exist_ok=True)

    ico_path = ensure_app_icon()
    pkg = package_dir()
    root = package_root()
    add_data_entries = _standalone_add_data_entries(pkg, root, sep=os.pathsep)

    with tempfile.TemporaryDirectory(prefix="atmos_pyinstaller_") as tmpdir:
        tmp_path = Path(tmpdir)
        entry_py = tmp_path / "launch_studio.py"
        entry_py.write_text(
            "import sys, traceback\n"
            "from pathlib import Path\n\n"
            "def _boot() -> int:\n"
            "    raw = sys.argv[1:]\n"
            "    if len(raw) >= 2 and raw[0] == '-m' and raw[1] == 'atmos_studio.cli':\n"
            "        from atmos_studio.cli import main as cli_main\n"
            "        return cli_main(raw[2:])\n"
            "    import argparse\n"
            "    p = argparse.ArgumentParser(add_help=False)\n"
            "    p.add_argument('input', nargs='?', default=None)\n"
            "    p.add_argument('--style', default=None)\n"
            "    p.add_argument('--view', default=None)\n"
            "    ns, _ = p.parse_known_args(raw)\n"
            "    try:\n"
            "        from atmos_studio.qt_gui import HAS_PYSIDE6, launch_qt_gui\n"
            "    except ImportError:\n"
            "        HAS_PYSIDE6 = False\n"
            "        launch_qt_gui = None\n"
            "    if not HAS_PYSIDE6 or launch_qt_gui is None:\n"
            f"        msg = {_PYSIDE6_INSTALL_GUIDANCE!r}\n"
            "        if sys.stderr is not None:\n"
            "            print(msg, file=sys.stderr)\n"
            "        raise RuntimeError(msg)\n"
            "    return launch_qt_gui(initial_input=ns.input, initial_style=ns.style, initial_view=ns.view)\n\n"
            "if __name__ == '__main__':\n"
            "    try:\n"
            "        raise SystemExit(_boot())\n"
            "    except SystemExit:\n"
            "        raise\n"
            "    except BaseException:\n"
            "        tb = traceback.format_exc()\n"
            "        try:\n"
            "            log_p = Path.home() / '.atmos' / 'startup_error.log'\n"
            "            log_p.parent.mkdir(parents=True, exist_ok=True)\n"
            "            log_p.write_text(tb, encoding='utf-8')\n"
            "            import ctypes\n"
            "            ctypes.windll.user32.MessageBoxW(0, tb[-1800:], 'ATMOS - Startup Error', 0x10)\n"
            "        except Exception:\n"
            "            pass\n"
            "        raise SystemExit(1)\n",
            encoding="utf-8",
        )
        runner_py = tmp_path / "run_pyinstaller.py"
        runner_py.write_text(
            "import ast\n"
            "import sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {str(pkg.parent)!r})\n"
            "from PyInstaller import __main__ as pyi_main\n"
            "from PyInstaller.lib.modulegraph import modulegraph as mg\n\n"
            "_orig_scan_bytecode = mg.ModuleGraph._scan_bytecode\n"
            "def _safe_scan_bytecode(self, module, co, is_scanning_imports=True, *args, **kwargs):\n"
            "    try:\n"
            "        return _orig_scan_bytecode(self, module, co, is_scanning_imports, *args, **kwargs)\n"
            "    except IndexError:\n"
            "        if is_scanning_imports:\n"
            "            fn = getattr(co, 'co_filename', None) or getattr(module, 'filename', None)\n"
            "            if fn and Path(fn).is_file():\n"
            "                self._scan_ast(module, ast.parse(Path(fn).read_text(encoding='utf-8'), filename=fn))\n"
            "        return None\n"
            "mg.ModuleGraph._scan_bytecode = _safe_scan_bytecode\n"
            "pyi_main.run(sys.argv[1:])\n",
            encoding="utf-8",
        )
        cmd = [
            sys.executable,
            str(runner_py),
            "--noconfirm",
            "--clean",
            "--onedir",
            "--noconsole",
            "--name",
            "AtmosStudio",
            "--paths",
            str(pkg.parent),
            "--icon",
            str(ico_path),
            "--distpath",
            str(tmp_path / "dist"),
            "--workpath",
            str(tmp_path / "build"),
            "--specpath",
            str(tmp_path),
            "--hidden-import",
            "atmos_studio",
            "--hidden-import",
            "atmos_studio.cli",
            "--hidden-import",
            "atmos_studio.convert",
            "--hidden-import",
            "atmos_studio.elements",
            "--hidden-import",
            "atmos_studio.viewport3d",
            "--hidden-import",
            "atmos_studio.core",
            "--hidden-import",
            "atmos_studio.core.agent_client",
            "--hidden-import",
            "atmos_studio.core.schema",
            "--hidden-import",
            "atmos_studio.core.vectors",
            "--hidden-import",
            "atmos_studio.core.isosurface",
            "--hidden-import",
            "atmos_studio.core.diagnostics",
            "--hidden-import",
            "atmos_studio.core.look",
            "--hidden-import",
            "atmos_studio.core.patch",
            "--hidden-import",
            "atmos_studio.core.spatial",
            "--hidden-import",
            "atmos_studio.core.semantic_query",
            "--hidden-import",
            "atmos_studio.core.profile",
            "--hidden-import",
            "atmos_studio.core.composer",
            "--hidden-import",
            "atmos_studio.core.director",
            "--collect-submodules",
            "atmos_studio.core",
            "--collect-all",
            "spglib",
            "--hidden-import",
            "atmos_studio.mcp_server",
            "--hidden-import",
            "atmos_studio.qt_gui",
            "--collect-submodules",
            "atmos_studio.qt_gui",
            "--hidden-import",
            "atmos_studio.qt_gui.window",
            "--hidden-import",
            "atmos_studio.qt_gui.ui_builders",
            "--hidden-import",
            "atmos_studio.qt_gui.scene_controller",
            "--hidden-import",
            "atmos_studio.qt_gui.render_controller",
            "--hidden-import",
            "atmos_studio.qt_gui.agent_controller",
            "--hidden-import",
            "atmos_studio.qt_gui.state_history",
            "--hidden-import",
            "atmos_studio.qt_gui.spatial_ux",
            "--hidden-import",
            "atmos_studio.qt_gui.gl_viewport",
            "--hidden-import",
            "atmos_studio.qt_gui.theme",
            "--hidden-import",
            "atmos_studio.qt_gui.widgets",
            "--hidden-import",
            "OpenGL.platform.win32",
            "--hidden-import",
            "OpenGL.arrays.numpymodule",
            "--hidden-import",
            "OpenGL.arrays.vbo",
            "--collect-submodules",
            "ase.io",
            "--collect-data",
            "ase",
            "--exclude-module",
            "PySide6.QtWebEngineCore",
            "--exclude-module",
            "PySide6.QtWebEngineWidgets",
            "--exclude-module",
            "PySide6.QtQuick",
            "--exclude-module",
            "PySide6.QtQml",
            "--exclude-module",
            "PySide6.QtMultimedia",
            "--exclude-module",
            "PySide6.QtCharts",
            "--exclude-module",
            "PySide6.Qt3DCore",
            "--exclude-module",
            "PySide6.QtDesigner",
            "--exclude-module",
            "PySide6.QtPdf",
            "--exclude-module",
            "PySide6.QtSql",
            "--exclude-module",
            "PySide6.QtNetwork",
            "--exclude-module",
            "matplotlib",
            "--exclude-module",
            "torch",
            "--exclude-module",
            "pandas",
            "--exclude-module",
            "sympy",
            "--exclude-module",
            "IPython",
            "--exclude-module",
            "pytest",
            "--exclude-module",
            "notebook",
        ]
        for entry in add_data_entries:
            cmd.extend(["--add-data", entry])
        cmd.append(str(entry_py))

        subprocess.run(cmd, check=True)
        built_dir = tmp_path / "dist" / "AtmosStudio"
        target_dir = dist_root / "AtmosStudio"
        target_dir.mkdir(parents=True, exist_ok=True)
        for child in list(target_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        shutil.copytree(built_dir, target_dir, dirs_exist_ok=True)

    exe_path = dist_root / "AtmosStudio" / "AtmosStudio.exe"
    if not exe_path.is_file():
        raise FileNotFoundError(f"PyInstaller build did not produce {exe_path}")
    if install_shortcuts:
        install_desktop_shortcut(target_exe=exe_path)
    return exe_path


def install_desktop_shortcut(
    desktop: bool = True,
    start_menu: bool = True,
    target_exe: Path | None = None,
    desktop_dir: Path | None = None,
    start_menu_dir: Path | None = None,
) -> list[Path]:
    """Create Desktop and Start Menu shortcuts (``.lnk`` on Windows) for ATMOS."""
    if not (sys.platform.startswith("win") or os.name == "nt"):
        raise RuntimeError("Desktop .exe shortcut creation is currently supported on Windows.")

    exe_path = _resolve_gui_exe(target_exe)
    ico_path = ensure_app_icon()

    ps_script = """
$ErrorActionPreference = 'Stop'
$WshShell = New-Object -ComObject WScript.Shell
$created = @()
if ($env:AB_DO_DESKTOP -eq '1') {
    $dir = if ($env:AB_DESKTOP_DIR) { $env:AB_DESKTOP_DIR } else { [Environment]::GetFolderPath('Desktop') }
    if (!(Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $oldLnk = Join-Path $dir 'ATMOS Studio.lnk'
    if (Test-Path $oldLnk) { Remove-Item -Force $oldLnk -ErrorAction SilentlyContinue }
    $lnkPath = Join-Path $dir 'ATMOS.lnk'
    $s = $WshShell.CreateShortcut($lnkPath)
    $s.TargetPath = $env:AB_TARGET_EXE
    $s.WorkingDirectory = $env:AB_WORK_DIR
    $s.IconLocation = "$($env:AB_ICON_PATH),0"
    $s.Description = 'ATMOS - Publication Atomic Structure Studio'
    $s.Save()
    $created += $lnkPath
}
if ($env:AB_DO_START -eq '1') {
    $dir = if ($env:AB_START_DIR) { $env:AB_START_DIR } else { [Environment]::GetFolderPath('Programs') }
    if (!(Test-Path $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $oldLnk = Join-Path $dir 'ATMOS Studio.lnk'
    if (Test-Path $oldLnk) { Remove-Item -Force $oldLnk -ErrorAction SilentlyContinue }
    $lnkPath = Join-Path $dir 'ATMOS.lnk'
    $s = $WshShell.CreateShortcut($lnkPath)
    $s.TargetPath = $env:AB_TARGET_EXE
    $s.WorkingDirectory = $env:AB_WORK_DIR
    $s.IconLocation = "$($env:AB_ICON_PATH),0"
    $s.Description = 'ATMOS - Publication Atomic Structure Studio'
    $s.Save()
    $created += $lnkPath
}
$created | ForEach-Object { Write-Output $_ }
"""
    env = os.environ.copy()
    env["AB_DO_DESKTOP"] = "1" if desktop else "0"
    env["AB_DO_START"] = "1" if start_menu else "0"
    env["AB_DESKTOP_DIR"] = str(desktop_dir) if desktop_dir is not None else ""
    env["AB_START_DIR"] = str(start_menu_dir) if start_menu_dir is not None else ""
    env["AB_TARGET_EXE"] = str(exe_path)
    env["AB_WORK_DIR"] = str(exe_path.parent)
    env["AB_ICON_PATH"] = str(ico_path)

    encoded_ps = base64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded_ps],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        env=env,
        **_subprocess_no_window_kwargs(),
    )
    return [Path(line.strip()) for line in res.stdout.splitlines() if line.strip()]


def _find_skill_source_dir() -> Path:
    """Locate the packaged or repo ``skills/atmos`` directory."""
    candidates = [
        package_dir() / "skills" / "atmos",
        package_root() / "skills" / "atmos",
        Path.cwd() / "skills" / "atmos",
    ]
    for cand in candidates:
        if (cand / "SKILL.md").is_file():
            return cand.resolve()
    raise FileNotFoundError("Could not locate atmos/SKILL.md.")


def install_agent_skills(
    target: str = "all",
    home_dir: Path | None = None,
    dest_dir: Path | None = None,
) -> list[Path]:
    """Install third-party agent skills/plugin for Antigravity, Claude Code, and OpenAI Codex."""
    src_skill_dir = _find_skill_source_dir()
    src_skill_md = src_skill_dir / "SKILL.md"
    src_ref_md = src_skill_dir / "REFERENCE.md"
    src_openai_yaml = src_skill_dir / "agents" / "openai.yaml"
    logo_src = package_dir() / "assets" / "logo.png"

    installed: list[Path] = []
    if dest_dir is not None:
        out_dir = Path(dest_dir).expanduser().resolve() / "atmos"
        out_dir.mkdir(parents=True, exist_ok=True)
        dst_md = out_dir / "SKILL.md"
        shutil.copy2(src_skill_md, dst_md)
        installed.append(dst_md)
        if src_ref_md.is_file():
            dst_ref = out_dir / "REFERENCE.md"
            shutil.copy2(src_ref_md, dst_ref)
            installed.append(dst_ref)
        if src_openai_yaml.is_file():
            (out_dir / "agents").mkdir(parents=True, exist_ok=True)
            dst_yaml = out_dir / "agents" / "openai.yaml"
            shutil.copy2(src_openai_yaml, dst_yaml)
            installed.append(dst_yaml)
        return installed

    base_home = Path(home_dir).expanduser().resolve() if home_dir is not None else Path.home()
    norm = str(target or "all").strip().lower()
    targets = ("antigravity", "claude", "codex") if norm == "all" else (norm,)

    for tgt in targets:
        if tgt == "antigravity":
            plug_dir = base_home / ".gemini" / "config" / "plugins" / "atmos-studio"
            (plug_dir / "skills" / "atmos").mkdir(parents=True, exist_ok=True)
            dst_md = plug_dir / "skills" / "atmos" / "SKILL.md"
            shutil.copy2(src_skill_md, dst_md)
            installed.append(dst_md)
            if src_ref_md.is_file():
                dst_ref = plug_dir / "skills" / "atmos" / "REFERENCE.md"
                shutil.copy2(src_ref_md, dst_ref)
                installed.append(dst_ref)

            root_manifest: dict[str, object] = {}
            for cand_manifest in (package_root() / "plugin.json", Path.cwd() / "plugin.json"):
                if cand_manifest.is_file():
                    try:
                        loaded = json.loads(cand_manifest.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            root_manifest = loaded
                            break
                    except Exception:
                        pass
            manifest = {
                "name": str(root_manifest.get("name") or "atmos-studio"),
                "displayName": str(root_manifest.get("displayName") or "ATMOS"),
                "version": str(root_manifest.get("version") or "1.0.0"),
                "description": str(
                    root_manifest.get("description")
                    or "ATMOS — Scriptable Blender Cycles and 60 Hz-targeted OpenGL atomic structure renderer for crystals, slabs, catalysts, and trajectories."
                ),
                "homepage": str(root_manifest.get("homepage") or "https://dilab-pnu.github.io/#software"),
                "repository": str(root_manifest.get("repository") or "https://github.com/polar2251/atmos-studio"),
                "suggestedPrompts": list(
                    root_manifest.get("suggestedPrompts")
                    or [
                        "Render this CIF/POSCAR crystal with beveled coordination polyhedra in high-res Cycles PNG",
                        "Create a companion style.json with glowing catalytic active sites and surface-split bicolor bonds",
                        "Render a side-oblique slab figure with automatic Z-crop and transparent background",
                    ]
                ),
            }
            if logo_src.is_file():
                (plug_dir / "assets").mkdir(parents=True, exist_ok=True)
                shutil.copy2(logo_src, plug_dir / "assets" / "logo.png")
                manifest["logo"] = "assets/logo.png"
                installed.append(plug_dir / "assets" / "logo.png")
            plug_json = plug_dir / "plugin.json"
            plug_json.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            installed.append(plug_json)
            plug_readme = plug_dir / "README.md"
            plug_readme.write_text(
                "# ATMOS (`atmos-studio`) Plugin\n\n"
                "Provides the `atmos` headless publication rendering skill for crystals, slabs, catalysts, and trajectories.\n",
                encoding="utf-8",
            )
            installed.append(plug_readme)
        elif tgt == "claude":
            c_dir = base_home / ".claude" / "skills" / "atmos"
            c_dir.mkdir(parents=True, exist_ok=True)
            dst_md = c_dir / "SKILL.md"
            shutil.copy2(src_skill_md, dst_md)
            installed.append(dst_md)
            if src_ref_md.is_file():
                dst_ref = c_dir / "REFERENCE.md"
                shutil.copy2(src_ref_md, dst_ref)
                installed.append(dst_ref)
        elif tgt == "codex":
            x_dir = base_home / ".codex" / "skills" / "atmos"
            x_dir.mkdir(parents=True, exist_ok=True)
            dst_md = x_dir / "SKILL.md"
            shutil.copy2(src_skill_md, dst_md)
            installed.append(dst_md)
            if src_ref_md.is_file():
                dst_ref = x_dir / "REFERENCE.md"
                shutil.copy2(src_ref_md, dst_ref)
                installed.append(dst_ref)
            if src_openai_yaml.is_file():
                (x_dir / "agents").mkdir(parents=True, exist_ok=True)
                dst_yaml = x_dir / "agents" / "openai.yaml"
                shutil.copy2(src_openai_yaml, dst_yaml)
                installed.append(dst_yaml)
        else:
            raise ValueError(f"Unsupported skill target: {target!r}")
    return installed


def cmd_mcp(args: argparse.Namespace) -> int:
    """Run the zero-dependency ATMOS MCP stdio server."""
    from atmos_studio.mcp_server import serve_stdio

    return int(serve_stdio())


def cmd_install_mcp(args: argparse.Namespace) -> int:
    """Print or install the ATMOS MCP client configuration snippet."""
    from atmos_studio.mcp_server import build_mcp_config_snippet

    command = str(getattr(args, "command_bin", None) or "atmos-mcp")
    snippet = build_mcp_config_snippet(command=command)
    target = str(getattr(args, "target", "print") or "print")
    if target == "print":
        print(json.dumps(snippet, indent=2))
        return 0

    home = Path.home()
    target_paths = {
        "claude": home / ".claude.json",
        "cursor": home / ".cursor" / "mcp.json",
        "antigravity": home / ".gemini" / "antigravity" / "mcp_config.json",
    }
    if target == "codex":
        print("Add the following to ~/.codex/config.toml:\n")
        print(f'[mcp_servers.atmos]\ncommand = "{command}"\nargs = []')
        return 0

    cfg_path = target_paths[target]
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception as exc:
            print(f"ERROR: Could not parse existing {cfg_path}: {exc}", file=sys.stderr)
            return 1
    servers = existing.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        servers = {}
        existing["mcpServers"] = servers
    servers["atmos"] = snippet["mcpServers"]["atmos"]
    cfg_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(f"Registered ATMOS MCP server -> {cfg_path}")
    return 0


def cmd_patch(args: argparse.Namespace) -> int:
    """Apply 1-line declarative style/view/atom/project patches with strict v1.0 validation."""
    from atmos_studio.core.look import write_live_sync_trigger
    from atmos_studio.core.patch import PatchError, apply_patch_expressions, atomic_write_json
    from atmos_studio.core.project import ProjectError, apply_project_patches, is_project_path
    from atmos_studio.core.schema import SCHEMA_VERSION

    target_path = Path(args.target).expanduser().resolve()
    kind_arg = str(getattr(args, "kind", "auto") or "auto").lower()
    if kind_arg == "auto":
        if is_project_path(target_path):
            kind = "project"
        else:
            name_low = target_path.name.lower()
            kind = "view" if (name_low == "view.json" or name_low.endswith(".view.json")) else "style"
    else:
        kind = kind_arg

    sel_list: list[int] | None = None
    raw_sel = getattr(args, "selection", None)
    if raw_sel:
        try:
            sel_list = [int(x.strip()) for x in str(raw_sel).split(",") if x.strip()]
        except ValueError:
            print(f"ERROR: Invalid --selection {raw_sel!r} (expected comma-separated indices).", file=sys.stderr)
            return 2

    if kind == "project":
        if not target_path.is_file():
            print(f"ERROR: Project file not found: {target_path}", file=sys.stderr)
            return 2
        out_opt = Path(args.out).expanduser().resolve() if getattr(args, "out", None) else None
        try:
            summary = apply_project_patches(
                target_path,
                list(args.expressions),
                selection=sel_list,
                out_path=out_opt,
                sync_gui=bool(getattr(args, "sync_gui", False)),
                strict=bool(getattr(args, "strict", False)),
            )
        except (PatchError, ProjectError, OSError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        warnings = list(summary.get("warnings") or ())
        if getattr(args, "json_out", False):
            print(json.dumps(summary, separators=(",", ":")))
        else:
            out_disp = summary.get("output") or str(target_path)
            print(f"Patched {out_disp} ({len(summary['changed'])} change(s): {', '.join(summary['changed'])})")
            for w in warnings:
                print(f"WARNING: {w}", file=sys.stderr)
        return 0

    style_dict: dict[str, Any] | None = None
    view_dict: dict[str, Any] | None = None
    if target_path.is_file():
        try:
            loaded = json.loads(target_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR: Could not read JSON target {target_path}: {exc}", file=sys.stderr)
            return 2
        if not isinstance(loaded, dict):
            print(f"ERROR: Target file must contain a JSON object: {target_path}", file=sys.stderr)
            return 2
        if kind == "view":
            view_dict = loaded
        else:
            style_dict = loaded
    else:
        if kind == "view":
            view_dict = {"schema_version": SCHEMA_VERSION}
        else:
            style_dict = {"schema_version": SCHEMA_VERSION}

    symbols: list[str] | None = None
    site_labels: list[str] | None = None
    in_p_opt: Path | None = None
    if getattr(args, "input_path", None):
        in_p_opt = Path(args.input_path).expanduser().resolve()
        if in_p_opt.is_file():
            from atmos_studio.mcp_server import _load_structure_labels

            symbols, site_labels = _load_structure_labels(in_p_opt)

    try:
        res = apply_patch_expressions(
            list(args.expressions),
            style=style_dict,
            view=view_dict,
            selection=sel_list,
            symbols=symbols,
            site_labels=site_labels,
            default_target=kind,
        )
    except PatchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # Fail fast on cross-target patches so changes are never silently discarded
    if kind == "style" and res["view_changed"]:
        print(
            f"ERROR: Target {target_path.name} is a style file, but expressions modified view keys ({res['changed']}). "
            "Patch a .view.json file (or pass --kind view) for view keys.",
            file=sys.stderr,
        )
        return 2
    if kind == "view" and res["style_changed"]:
        print(
            f"ERROR: Target {target_path.name} is a view file, but expressions modified style/atom keys ({res['changed']}). "
            "Patch a .style.json file (or pass --kind style) for style keys.",
            file=sys.stderr,
        )
        return 2

    out_path = Path(args.out).expanduser().resolve() if getattr(args, "out", None) else target_path
    written_obj = res["view"] if kind == "view" else res["style"]
    if written_obj is not None:
        atomic_write_json(out_path, written_obj)

    if getattr(args, "sync_gui", False) and in_p_opt is not None and in_p_opt.is_file():
        write_live_sync_trigger(
            in_p_opt,
            style_path=out_path if kind == "style" else None,
            view_path=out_path if kind == "view" else None,
        )

    warnings = [
        f"Runtime-only atom override '{ov['prop']}' for indices {ov['indices']} is not persisted in .style.json"
        for ov in res["atom_overrides"]
        if not ov.get("persisted_in_style", False)
    ]
    summary: dict[str, Any] = {
        "ok": True,
        "kind": kind,
        "output": str(out_path),
        "changed": res["changed"],
        "atom_overrides": res["atom_overrides"],
    }
    if warnings:
        summary["warnings"] = warnings
    if getattr(args, "json_out", False):
        print(json.dumps(summary, separators=(",", ":")))
    else:
        print(f"Patched {out_path} ({len(res['changed'])} change(s): {', '.join(res['changed'])})")
        for w in warnings:
            print(f"WARNING: {w}", file=sys.stderr)
    return 0


def cmd_compose(args: argparse.Namespace) -> int:
    """Compose a locked-camera multi-panel (or top+side) journal figure PNG/PDF headlessly."""
    from atmos_studio.core.composer import compose_multipanel_figure, compose_top_side_figure

    src_path = Path(args.source).expanduser().resolve()
    if not src_path.exists():
        print(f"ERROR: Source not found: {src_path}", file=sys.stderr)
        return 2
    out_raw = getattr(args, "out", None)
    if out_raw is not None:
        out_path = Path(out_raw).expanduser().resolve()
    else:
        stem = src_path.stem if src_path.is_file() else src_path.name
        suffix = "_top_side.png" if getattr(args, "top_side", False) else "_panels.png"
        out_path = (src_path.parent if src_path.is_file() else src_path) / f"{stem}{suffix}"

    style_dict: dict[str, Any] | None = None
    style_arg = getattr(args, "style", None)
    if style_arg:
        sp = Path(style_arg).expanduser().resolve()
        if sp.is_file():
            style_dict = json.loads(sp.read_text(encoding="utf-8"))
        else:
            print(f"ERROR: Style JSON not found: {sp}", file=sys.stderr)
            return 2

    try:
        if getattr(args, "top_side", False):
            from atmos_studio.core.composer import collect_panel_candidates

            scanned = collect_panel_candidates(src_path, filter_ok=False)
            if not scanned["accepted"]:
                raise ValueError(f"Could not load structure for top+side composition: {src_path}")
            res = compose_top_side_figure(
                scanned["accepted"][0]["neutral"],
                out_path=out_path,
                style=style_dict,
                dark_backdrop=bool(getattr(args, "dark", False)),
                title=str(getattr(args, "title", "") or "") or None,
            )
        else:
            raw_panels = getattr(args, "panels", 4)
            n_panels = int(raw_panels) if raw_panels is not None else 4
            if n_panels < 1 or n_panels > 12:
                raise ValueError(f"--panels must be in [1, 12], got {n_panels}.")
            grid_arg = str(getattr(args, "grid", "auto") or "auto").strip().lower()
            res = compose_multipanel_figure(
                src_path,
                out_path=out_path,
                n_panels=n_panels,
                grid=None if grid_arg == "auto" else grid_arg,
                style=style_dict,
                view_preset=str(getattr(args, "view", "iso") or "iso"),
                dark_backdrop=bool(getattr(args, "dark", False)),
                filter_ok=not bool(getattr(args, "no_filter", False)),
                title=str(getattr(args, "title", "") or "") or None,
            )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "json_out", False):
        print(json.dumps(res, separators=(",", ":")))
    else:
        n_kept = int(res.get("panel_count", len(res.get("panels", []))))
        n_skip = len(res.get("skipped", []))
        print(f"Composed {n_kept}-panel figure ({res.get('grid')}) -> {res['out_path']}")
        if n_skip:
            print(f"Filtered {n_skip} clashing/broken frame(s).")
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    """Inspect or update the persistent ATMOS Research Profile & learned visual preferences."""
    from atmos_studio.core.profile import (
        format_profile_prompt_block,
        load_research_profile,
        research_profile_path,
        reset_learned_preferences,
        save_research_profile,
        summarize_learned_preferences,
    )

    is_local = bool(getattr(args, "local", False))
    raw_proj = getattr(args, "project_dir", None)
    project_dir = Path(raw_proj).expanduser().resolve() if raw_proj else (Path.cwd().resolve() if is_local else None)
    target_path = (project_dir / ".atmos-profile.json") if (is_local and project_dir is not None) else research_profile_path()
    # When editing --local, load ONLY the target local file so global preferences do not leak into project repos
    prof = load_research_profile(
        global_path=target_path,
        project_dir=None if is_local else project_dir,
    )

    changed = False
    field_map = (
        ("topic", "research_topic"),
        ("journal", "target_journal"),
        ("backdrop", "preferred_backdrop"),
        ("palette", "preferred_palette"),
        ("notes", "preferred_style_notes"),
        ("lang", "language"),
        ("instructions", "custom_instructions"),
    )
    for arg_k, attr_k in field_map:
        val = getattr(args, arg_k, None)
        if val is not None:
            prof[attr_k] = str(val)
            changed = True

    if getattr(args, "reset_learned", False):
        if changed:
            prof["learned_stats"] = {}
        else:
            prof = reset_learned_preferences(target_path=target_path)

    if changed:
        save_research_profile(prof, target_path=target_path)
        prof = load_research_profile(
            global_path=target_path,
            project_dir=None if is_local else project_dir,
        )

    learned_info = summarize_learned_preferences(prof)
    summary = {
        "path": str(target_path),
        "profile": prof,
        "learned_summary": learned_info.get("summary_line", ""),
        "prompt_block": format_profile_prompt_block(prof),
    }
    if getattr(args, "json_out", False):
        print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
    else:
        print(f"Research Profile ({target_path}):")
        print(f"  Topic:        {prof.get('research_topic') or '(not set)'}")
        print(f"  Journal:      {prof.get('target_journal') or '(not set)'}")
        print(f"  Backdrop:     {prof.get('preferred_backdrop', 'Auto')}")
        print(f"  Palette:      {prof.get('preferred_palette', 'Auto')}")
        print(f"  Language:     {prof.get('language', 'auto')}")
        print(f"  Style notes:  {prof.get('preferred_style_notes') or '(not set)'}")
        print(f"  Instructions: {prof.get('custom_instructions') or '(not set)'}")
        print(f"  Learned:      {summary['learned_summary'] or '(none yet)'}")
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    """Watch a structure (and optional style/view) and push live sync updates to ATMOS GUI."""
    from datetime import datetime
    import time

    from atmos_studio.core.diagnostics import diagnose_structure
    from atmos_studio.core.look import write_live_sync_trigger

    in_path = Path(args.input).expanduser().resolve()
    if not in_path.is_file():
        print(f"ERROR: Structure file not found: {in_path}", file=sys.stderr)
        return 2
    style_path = Path(args.style).expanduser().resolve() if getattr(args, "style", None) else None
    view_path = Path(args.view).expanduser().resolve() if getattr(args, "view", None) else None
    sync_target = Path(args.sync_file).expanduser().resolve() if getattr(args, "sync_file", None) else None
    interval = max(0.1, float(getattr(args, "interval", 0.5) or 0.5))
    run_check = bool(getattr(args, "check", False))
    once = bool(getattr(args, "once", False))
    json_out = bool(getattr(args, "json_out", False))

    def _watched_sig() -> tuple[tuple[str, int, int], ...]:
        sig: list[tuple[str, int, int]] = []
        for p in (in_path, style_path, view_path):
            if p is None:
                continue
            try:
                st = p.stat()
                sig.append((str(p), int(st.st_mtime_ns), int(st.st_size)))
            except OSError:
                continue
        return tuple(sig)

    def _emit_sync() -> dict[str, Any]:
        written = write_live_sync_trigger(
            in_path,
            style_path=style_path if (style_path and style_path.is_file()) else None,
            view_path=view_path if (view_path and view_path.is_file()) else None,
            target_path=sync_target,
        )
        diag_summary: dict[str, Any] | None = None
        if run_check:
            try:
                if in_path.suffix.lower() == ".json":
                    loaded = json.loads(in_path.read_text(encoding="utf-8"))
                    neutral = loaded[-1] if isinstance(loaded, list) and loaded else loaded
                else:
                    from atmos_studio.convert import convert_file

                    with tempfile.TemporaryDirectory(prefix="atmos_watch_") as td:
                        neutral = convert_file(in_path, Path(td) / "s.json")
                if isinstance(neutral, dict):
                    diag_summary = diagnose_structure(neutral)
            except Exception as exc:
                diag_summary = {"status": "error", "error": str(exc)}
        ev = {
            "ts": datetime.now().strftime("%H:%M:%S"),
            "input": str(in_path),
            "style": str(style_path) if (style_path and style_path.is_file()) else None,
            "view": str(view_path) if (view_path and view_path.is_file()) else None,
            "sync_file": str(written),
            "diagnostics": diag_summary,
        }
        if json_out:
            print(json.dumps(ev, separators=(",", ":")), flush=True)
        else:
            if diag_summary is not None:
                cnt = diag_summary.get("counts") or {}
                st_lbl = str(diag_summary.get("status", "ok")).upper()
                print(
                    f"[{ev['ts']}] synced {in_path.name} -> {st_lbl} "
                    f"({cnt.get('error', 0)} errors, {cnt.get('warn', 0)} warns)",
                    flush=True,
                )
            else:
                print(f"[{ev['ts']}] synced {in_path.name} -> {written}", flush=True)
        return ev

    last_sig = _watched_sig()
    _emit_sync()
    if once:
        return 0
    try:
        while True:
            time.sleep(interval)
            if not in_path.is_file():
                continue
            cur_sig = _watched_sig()
            if cur_sig and cur_sig != last_sig:
                last_sig = cur_sig
                try:
                    _emit_sync()
                except OSError:
                    continue
    except KeyboardInterrupt:
        return 0


def cmd_install_skill(args: argparse.Namespace) -> int:
    """Install ATMOS external agent skills for Antigravity, Claude Code, and Codex."""
    paths = install_agent_skills(
        target=getattr(args, "target", "all"),
        dest_dir=getattr(args, "dest", None),
    )
    for p in paths:
        print(f"Installed -> {p}")
    return 0


def cmd_install_desktop(args: argparse.Namespace) -> int:
    """Build standalone .exe (optional) and create Desktop / Start Menu shortcuts."""
    target = args.target_exe
    if getattr(args, "build_exe", False):
        target = build_standalone_exe(install_shortcuts=False)
        print(f"Built standalone app -> {target}")
    created = install_desktop_shortcut(
        desktop=not args.no_desktop,
        start_menu=not args.no_start_menu,
        target_exe=target,
    )
    for p in created:
        print(f"Created shortcut -> {p}")
    return 0


def _launch_qt_desktop_gui(
    *,
    initial_input: str | None = None,
    initial_style: str | None = None,
    initial_view: str | None = None,
) -> int:
    try:
        from atmos_studio.qt_gui import HAS_PYSIDE6, launch_qt_gui
    except ImportError:
        HAS_PYSIDE6 = False
        launch_qt_gui = None  # type: ignore[assignment]
    if not HAS_PYSIDE6 or launch_qt_gui is None:
        if sys.stderr is not None:
            print(_PYSIDE6_INSTALL_GUIDANCE, file=sys.stderr)
        return 1
    return int(
        launch_qt_gui(
            initial_input=initial_input,
            initial_style=initial_style,
            initial_view=initial_view,
        )
    )


def cmd_gui(args: argparse.Namespace) -> int:
    """Launch the standalone desktop GUI client."""
    _ = getattr(args, "backend", "auto")
    initial = str(args.input) if args.input else None
    init_style = str(args.style) if getattr(args, "style", None) else None
    init_view = str(args.view) if getattr(args, "view", None) else None
    return _launch_qt_desktop_gui(
        initial_input=initial,
        initial_style=init_style,
        initial_view=init_view,
    )


def gui_main(argv: list[str] | None = None) -> int:
    """Entry point for GUI scripts (launches the PySide6 + OpenGL desktop Studio)."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if len(raw_argv) >= 2 and raw_argv[0] == "-m" and raw_argv[1] in ("atmos_studio.cli", "atmos_studio.cli"):
        return main(raw_argv[2:])
    parser = argparse.ArgumentParser(prog="atmos-gui", description="Launch ATMOS desktop GUI")
    parser.add_argument("input", nargs="?", default=None, help="Optional structure file to prefill")
    parser.add_argument("--style", default=None, help="Optional initial style name or style.json path")
    parser.add_argument("--view", default=None, help="Optional initial view.json path")
    args = parser.parse_args(raw_argv)
    return _launch_qt_desktop_gui(
        initial_input=args.input,
        initial_style=args.style,
        initial_view=args.view,
    )


def build_parser() -> argparse.ArgumentParser:
    from atmos_studio import __version__

    parser = argparse.ArgumentParser(prog="atmos", description="ATMOS — Publication atomic & crystal structure studio CLI")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ren = sub.add_parser("render", allow_abbrev=False, help="Convert structure and render headlessly in Blender")
    p_ren.add_argument("input", type=Path, help="Input structure file, neutral JSON or .atmos.json project")
    p_ren.add_argument(
        "--style",
        default=None,
        help="Style name (in styles/) or path to style JSON (default: 'default', or the project's style)",
    )
    p_ren.add_argument(
        "--view",
        default=None,
        help="View preset (iso, side-oblique, a, b, c) or view.json (default: 'iso', or the project's view)",
    )
    p_ren.add_argument(
        "--strict",
        action="store_true",
        help="Projects only: fail when the source file or referenced style changed since the project was saved",
    )
    p_ren.add_argument("--out", "-o", type=Path, default=None, help="Output PNG path")
    p_ren.add_argument("--save-blend", type=Path, default=None, help="Save Blender .blend scene")
    p_ren.add_argument("--replicate", nargs=3, type=float, default=[1.0, 1.0, 1.0], metavar=("NX", "NY", "NZ"), help="Supercell repeat along a, b, c (supports decimals, e.g. 1.5 1.5 1)")
    p_ren.add_argument("--boundary", nargs=6, type=float, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"), help="Fractional periodic boundary limits along a, b, c")
    p_ren.add_argument("--crop-z", default=None, help="auto or bot,top margin in Angstrom")
    p_ren.add_argument(
        "--resolution",
        nargs="+",
        action=_ResolutionAction,
        default=None,
        metavar="W [H]",
        help="Output pixel dimensions ('W H', 'WxH') or journal preset (nature_1col, nature_2col, acs_1col, acs_2col)",
    )
    p_ren.add_argument("--dpi", type=int, default=None, help="Output PNG DPI metadata (auto-set by journal presets)")
    p_ren.add_argument("--samples", type=int, default=None, help="Override Cycles samples")
    p_ren.add_argument("--bonds", choices=["table", "auto", "none"], default=None)
    p_ren.add_argument("--bond-color", choices=["style", "single", "bicolor"], default=None)
    p_ren.add_argument("--radius-scale", type=float, default=None, help="Scale factor for atom sphere radii (default: 1.0)")
    p_ren.add_argument("--no-cell", action="store_true", help="Hide periodic cell wireframe")
    p_ren.add_argument(
        "--polyhedra",
        choices=["style", "auto", "none"],
        default=None,
        help="Coordination polyhedra mode (style: follow style.json, auto: detect automatically, none: disable)",
    )
    p_ren.add_argument(
        "--background",
        default=None,
        help="Final PNG background compositing (transparent, white, dark, or #RRGGBB)",
    )
    p_ren.add_argument("--raw-rgba", action="store_true", help=argparse.SUPPRESS)
    p_ren.add_argument("--fit-view", action="store_true", help="Re-fit view.json camera orientation to structure")
    p_ren.add_argument("--format", default=None, help="Explicit ASE format override")
    p_ren.add_argument("--type-map", default=None, help="LAMMPS type map, e.g. '1:Al,2:C,3:H'")
    p_ren.add_argument("--lammps-style", default=None, help="LAMMPS atom_style override")
    p_ren.add_argument("--no-wrap", action="store_true", help="Disable periodic wrapping (keep raw file coordinates)")
    p_ren.add_argument("--unwrap", action="store_true", help="Unwrap PBC-split molecules, non-percolating slabs, and trajectories")
    p_ren.add_argument("--index", default="-1", help="ASE frame index (default: -1)")
    p_ren.add_argument("--blender", default=None, help="Path to blender executable")
    p_ren.add_argument(
        "--atom-style",
        type=str.lower,
        choices=["vdw", "ball-and-stick", "licorice"],
        default=None,
        help="Display radius preset: vdw (Bondi/ASE), ball-and-stick, or licorice",
    )
    p_ren.add_argument(
        "--texture",
        type=lambda v: normalize_finish_key(v) or str(v).lower(),
        choices=list(FINISH_KEYS),
        default=None,
        help="Surface material finish preset (atmos_signature = Brushed metal + Haze nonmetal)",
    )
    p_ren.add_argument(
        "--atom-color",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="Override colors per element or atom index, e.g. Pt=#D0D0E0 0,1=#FF5500",
    )
    p_ren.add_argument(
        "--atom-material",
        nargs="+",
        default=None,
        metavar="SPEC",
        help=(
            "Override material finish per element or atom index ("
            + "|".join(FINISH_KEYS)
            + "), e.g. Pt=atmos_brushed C=clay 0=atmos_ink"
        ),
    )
    p_ren.add_argument(
        "--atom-style-override",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="Override display style per element or atom index (vdw|ball-and-stick|licorice|default), e.g. 0,1=ball-and-stick",
    )
    p_ren.add_argument("--zoom", type=float, default=None, help="Camera zoom magnification (>1 zooms in, <1 zooms out)")
    p_ren.add_argument("--orbit", nargs=2, type=float, default=None, metavar=("YAW_DEG", "PITCH_DEG"), help="Relative camera orbit in degrees")
    p_ren.add_argument("--center-element", nargs="+", default=None, metavar="EL", help="Center camera target on specified element(s)")
    p_ren.add_argument("--focus-element", nargs="+", default=None, metavar="EL", help="Lock Bokeh DOF focal plane on specified element(s)")
    p_ren.add_argument("--dof-blur", type=float, default=None, help="Enable Bokeh DOF blur strength (0.05..2.0)")
    p_ren.add_argument("--dof-fstop", type=float, default=None, help="Enable Bokeh DOF aperture f-stop (e.g. 2.4)")
    p_ren.add_argument("--light-element", nargs="+", default=None, metavar="EL", help="Turn element atom(s) into point light sources with glow halo")
    p_ren.add_argument("--light-color", default=None, help="Emitter color (#RRGGBB or auto)")
    p_ren.add_argument("--light-power", type=float, default=None, help="Emitter intensity multiplier (0.2..3.0)")
    p_ren.add_argument("--light-halo", type=float, default=None, help="Optical radial halo strength (0.0..2.5)")
    p_ren.add_argument(
        "--measure",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="Pin distance (i,j), angle (i,j,k), or dihedral (i,j,k,l) annotation with optional =label",
    )
    p_ren.add_argument(
        "--tilt",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="Pin bond tilt-axis annotation (i,j[:x|y|z][=label], default z)",
    )
    p_ren.add_argument(
        "--caption",
        nargs="+",
        default=None,
        metavar="SPEC",
        help="Pin descriptive text caption onto atom(s): 'i[,j]=Caption text[@top-right][#RRGGBB]'",
    )
    p_ren.add_argument(
        "--plane",
        action="append",
        type=_plane_arg,
        default=None,
        metavar="SPEC",
        help="Draw a Miller lattice plane 'h,k,l[:offset[:#RRGGBB[:alpha]]]' clipped to the displayed cells "
        "(repeatable); offset in units of d_hkl (default 1), e.g. --plane 1,1,1 --plane -1,1,0:0.5:#2B8C9E:0.4",
    )
    p_ren.add_argument(
        "--palette",
        type=str.lower,
        choices=["jmol", "okabe_ito", "tol_muted"],
        default=None,
        help="Element color palette (jmol, okabe_ito, tol_muted)",
    )
    p_ren.add_argument(
        "--legend",
        action="store_true",
        help="Overlay element/site composition legend card on viewport & exported PNG",
    )
    p_ren.add_argument(
        "--depth-fog",
        action="store_true",
        help="Enable atmospheric depth fog fade in OpenGL viewport",
    )
    p_ren.add_argument(
        "--vectors",
        type=str.lower,
        choices=["none", "forces", "momenta", "magmoms", "displacement", "custom"],
        default=None,
        help="Render 3D arrows for atomic vector fields (forces, momenta, magmoms, displacement, custom)",
    )
    p_ren.add_argument(
        "--vector-source",
        type=str,
        default=None,
        help="Vector array key in structure.vectors (e.g. forces, momenta, magmoms, displacement, or custom key)",
    )
    p_ren.add_argument(
        "--vector-scale",
        type=float,
        default=None,
        help="Scale multiplier for 3D vector arrows",
    )
    p_ren.add_argument(
        "--vector-color",
        type=str,
        default=None,
        help="Hex color #RRGGBB for 3D vector arrows",
    )
    p_ren.add_argument(
        "--vector-colormap",
        type=str.lower,
        choices=["none", "viridis", "coolwarm", "plasma", "cividis", "teal_burgundy"],
        default=None,
        help="Magnitude colormap for 3D vector arrows",
    )
    p_ren.add_argument(
        "--vector-anchor",
        type=str.lower,
        choices=["tail", "center"],
        default=None,
        help="Arrow placement anchor (tail outside atom surface, or center piercing atom)",
    )
    p_ren.add_argument(
        "--vector-normalization",
        type=str.lower,
        choices=["none", "raw", "unit", "log", "sqrt", "median", "max", "percentile"],
        default=None,
        help="Length normalization mode for 3D vector arrows",
    )
    p_ren.add_argument(
        "--vector-min-norm",
        type=float,
        default=None,
        help="Minimum vector magnitude threshold (vectors <= min_norm are omitted)",
    )
    p_ren.add_argument(
        "--vector-max-len",
        type=float,
        default=None,
        help="Maximum rendered arrow length in Angstroms",
    )
    p_ren.add_argument(
        "--vector-shaft-radius",
        type=float,
        default=None,
        help="Arrow shaft radius in Angstroms",
    )
    p_ren.add_argument(
        "--vector-head-radius",
        type=float,
        default=None,
        help="Arrow cone head radius in Angstroms",
    )
    p_ren.add_argument(
        "--vector-head-fraction",
        type=float,
        default=None,
        help="Fraction of arrow length occupied by the cone head (0 < f < 1)",
    )
    p_ren.add_argument(
        "--vector-vmin",
        type=float,
        default=None,
        help="Lower magnitude bound for vector colormap",
    )
    p_ren.add_argument(
        "--vector-vmax",
        type=float,
        default=None,
        help="Upper magnitude bound for vector colormap",
    )
    p_ren.add_argument(
        "--slice",
        type=str.lower,
        choices=["none", "x", "y", "z", "camera"],
        default=None,
        help="Cutaway cross-section slice axis (none, x, y, z, camera)",
    )
    p_ren.add_argument(
        "--slice-depth",
        type=float,
        default=None,
        help="Cutaway slice depth fraction (0.05..1.0 or percent 5..100, default 0.5)",
    )
    p_ren.add_argument(
        "--z-depth-fade",
        action="store_true",
        help="Fade lower/deeper Z layers subtly relative to top atoms",
    )
    p_ren.add_argument(
        "--z-colormap",
        type=str.lower,
        choices=["none", "viridis", "coolwarm", "plasma"],
        default=None,
        help="Color atoms along Z height using a scientific colormap",
    )
    p_ren.add_argument(
        "--isosurface",
        type=str,
        default=None,
        help="Path to volumetric .cube or VASP CHGCAR/AECCAR*/LOCPOT/ELFCAR file (or 'none' to disable)",
    )
    p_ren.add_argument(
        "--isovalue",
        type=float,
        default=None,
        help="Volumetric isosurface contour level (must be non-zero)",
    )
    p_ren.add_argument(
        "--iso-dual",
        dest="iso_dual",
        action="store_true",
        default=None,
        help="Render both +isovalue and -isovalue volumetric lobes",
    )
    p_ren.add_argument(
        "--no-iso-dual",
        dest="iso_dual",
        action="store_false",
        help="Render only the single signed isovalue lobe",
    )
    p_ren.add_argument(
        "--iso-alpha",
        type=float,
        default=None,
        help="Volumetric isosurface opacity in [0.0, 1.0]",
    )
    p_ren.add_argument(
        "--iso-pos-color",
        type=str,
        default=None,
        help="Hex color #RRGGBB for positive isosurface lobe (default #2B8C9E)",
    )
    p_ren.add_argument(
        "--iso-neg-color",
        type=str,
        default=None,
        help="Hex color #RRGGBB for negative isosurface lobe (default #A63A50)",
    )
    p_ren.add_argument(
        "--iso-style",
        type=str.lower,
        choices=["translucent", "glass", "matte", "glossy", "flat", "studio"],
        default=None,
        help="Surface shader preset for volumetric isosurfaces",
    )
    p_ren.add_argument(
        "--iso-source",
        type=str,
        default=None,
        help="Volumetric scalar channel/component (e.g. total, spin, mag, diff, up, down, mx, my, mz, mo_1)",
    )
    p_ren.add_argument(
        "--iso-format",
        type=str.lower,
        choices=["auto", "cube", "chgcar", "vasp", "locpot", "elfcar", "aeccar"],
        default=None,
        help="Explicit volumetric grid format override",
    )
    p_ren.add_argument(
        "--iso-stride",
        "--iso-step",
        dest="iso_stride",
        type=int,
        default=None,
        help="Integer voxel downsample stride (>= 1) for marching cubes",
    )
    p_ren.add_argument(
        "--iso-normalize-volume",
        dest="iso_normalize_volume",
        action="store_true",
        default=None,
        help="Divide volumetric grid values by cell volume V_cell",
    )
    p_ren.add_argument(
        "--no-iso-normalize-volume",
        dest="iso_normalize_volume",
        action="store_false",
        help="Disable cell-volume division on volumetric grid values",
    )
    p_ren.add_argument(
        "--dimers",
        type=str,
        default=None,
        metavar="SPEC",
        help="Highlight homonuclear dimers (e.g. O, O:1.65, O:1.65:2, auto, none)",
    )
    p_ren.add_argument(
        "--dimer-order",
        choices=["auto", "1", "2", "3"],
        default=None,
        help="Override dimer bond order (auto, 1, 2, or 3 parallel cylinders)",
    )
    p_ren.add_argument(
        "--no-dimer-envelope",
        action="store_true",
        help="Disable translucent capsule envelope around dimers",
    )
    p_ren.add_argument(
        "--dimer-distance",
        action="store_true",
        help="Annotate detected dimer pairs with distance labels",
    )
    p_ren.set_defaults(func=cmd_render)

    p_insp = sub.add_parser("inspect", help="Inspect formula, elements, site labels, cell, and companion files")
    p_insp.add_argument("input", type=Path, help="Input structure file or neutral JSON")
    p_insp.add_argument("--format", default=None)
    p_insp.add_argument("--type-map", default=None)
    p_insp.add_argument("--lammps-style", default=None)
    p_insp.add_argument("--replicate", nargs=3, type=float, default=[1.0, 1.0, 1.0], metavar=("NX", "NY", "NZ"))
    p_insp.add_argument("--boundary", nargs=6, type=float, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"))
    p_insp.add_argument("--no-wrap", action="store_true")
    p_insp.add_argument("--unwrap", action="store_true")
    p_insp.add_argument("--index", default="-1")
    p_insp.add_argument("--check", action="store_true", help="Include deterministic PBC physics diagnostics")
    p_insp.add_argument("--json", action="store_true", help="Output structured JSON metadata")
    p_insp.set_defaults(func=cmd_inspect)

    p_look = sub.add_parser(
        "look",
        help="Render a fast headless 2x2 physics-annotated contact sheet + compact diagnostics",
    )
    p_look.add_argument("input", type=Path, help="Input structure file or neutral JSON")
    p_look.add_argument("-o", "--out", type=Path, default=None, help="Output PNG path (default: <stem>_look.png)")
    p_look.add_argument("--auto", action="store_true", default=True, help="Auto-select representation by system class (default)")
    p_look.add_argument("--no-auto", action="store_true", help="Use default style instead of auto-detected representation")
    p_look.add_argument("--check", action="store_true", default=True, help="Run PBC physics checks and paint markers (default)")
    p_look.add_argument("--no-check", action="store_true", help="Skip physics diagnostics overlay")
    p_look.add_argument("--layout", choices=["2x2", "single"], default="2x2", help="Contact sheet layout (default: 2x2)")
    p_look.add_argument("--size", type=int, default=768, help="Output image width/height in pixels (256..2048, default: 768)")
    p_look.add_argument("--view", default="iso", help="View preset when --layout single (default: iso)")
    p_look.add_argument("--focus", default=None, help="Comma-separated atom indices or ranges for Focus Zoom (e.g. 14,64 or 64-65)")
    p_look.add_argument(
        "--dimers",
        type=str,
        default=None,
        metavar="SPEC",
        help="Highlight homonuclear dimers (e.g. O, O:1.65, O:1.65:2, auto, none)",
    )
    p_look.add_argument("--style", type=Path, default=None, help="Explicit .style.json override")
    p_look.add_argument("--save-style", type=Path, default=None, help="Write schema-v1.0 .style.json used for rendering")
    p_look.add_argument("--save-view", type=Path, default=None, help="Write schema-v1.0 .view.json matching the Iso/Single camera")
    p_look.add_argument("--format", default=None)
    p_look.add_argument("--type-map", default=None)
    p_look.add_argument("--lammps-style", default=None)
    p_look.add_argument("--replicate", nargs=3, type=float, default=[1.0, 1.0, 1.0], metavar=("NX", "NY", "NZ"))
    p_look.add_argument("--boundary", nargs=6, type=float, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"))
    p_look.add_argument("--no-wrap", action="store_true")
    p_look.add_argument("--unwrap", action="store_true")
    p_look.add_argument("--index", default="-1")
    p_look.add_argument("--sync-gui", action="store_true", help="Notify an open ATMOS desktop window to reload this view")
    p_look.add_argument("--json", action="store_true", help="Emit compact single-line JSON summary")
    p_look.set_defaults(func=cmd_look)

    p_conv = sub.add_parser("convert", help="Convert structure file to neutral JSON via ASE")
    p_conv.add_argument("input", type=Path)
    p_conv.add_argument("-o", "--out", type=Path, required=True)
    p_conv.add_argument("--format", default=None)
    p_conv.add_argument("--type-map", default=None)
    p_conv.add_argument("--lammps-style", default=None)
    p_conv.add_argument("--replicate", nargs=3, type=float, default=[1.0, 1.0, 1.0], metavar=("NX", "NY", "NZ"))
    p_conv.add_argument("--boundary", nargs=6, type=float, default=None, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"))
    p_conv.add_argument("--no-wrap", action="store_true")
    p_conv.add_argument("--unwrap", action="store_true")
    p_conv.add_argument("--index", default="-1")
    p_conv.set_defaults(func=cmd_convert)

    p_sty = sub.add_parser("styles", help="List available built-in styles")
    p_sty.set_defaults(func=cmd_styles)

    p_val = sub.add_parser("validate", help="Validate style.json, view.json or .atmos.json project files")
    p_val.add_argument("files", nargs="+", help="Style/view/project JSON file paths (or glob patterns)")
    p_val.add_argument("--kind", choices=["auto", "style", "view", "project"], default="auto", help="Schema kind (default: auto)")
    p_val.add_argument("--upgrade", action="store_true", help="Upgrade legacy v0.1/v1/unversioned dicts in memory before validating")
    p_val.add_argument(
        "--strict",
        action="store_true",
        help="Require strict v1.0 schema_version and canonical keys (default); for projects, also fail on SHA-256 changes",
    )
    p_val.set_defaults(func=cmd_validate)

    p_inst = sub.add_parser("install-addon", help="Install the GUI N-panel addon into Blender")
    p_inst.add_argument("--blender", default=None, help="Path to blender executable")
    p_inst.add_argument("--addons-dir", type=Path, default=None, help="Override target addons directory")
    p_inst.add_argument("--zip", type=Path, default=None, help="Export a standalone addon .zip instead of installing")
    p_inst.add_argument("--no-enable", action="store_true", help="Copy files without enabling in Blender preferences")
    p_inst.set_defaults(func=cmd_install_addon)

    p_gui = sub.add_parser("gui", help="Launch the standalone desktop GUI client")
    p_gui.add_argument("input", nargs="?", type=Path, default=None, help="Optional structure file to prefill")
    p_gui.add_argument("--style", default=None, help="Optional initial style name or style.json path")
    p_gui.add_argument("--view", default=None, help="Optional initial view.json path")
    p_gui.add_argument(
        "--backend",
        choices=["auto", "qt"],
        default="auto",
        help="Desktop GUI toolkit backend (default: auto -> PySide6 + OpenGL)",
    )
    p_gui.set_defaults(func=cmd_gui)

    p_desk = sub.add_parser("install-desktop", help="Install Desktop and Start Menu shortcuts (and optional standalone .exe)")
    p_desk.add_argument("--build-exe", action="store_true", help="Build standalone AtmosStudio.exe bundle via PyInstaller")
    p_desk.add_argument("--target-exe", type=Path, default=None, help="Explicit executable path for shortcut target")
    p_desk.add_argument("--no-desktop", action="store_true", help="Skip creating the Desktop shortcut")
    p_desk.add_argument("--no-start-menu", action="store_true", help="Skip creating the Start Menu shortcut")
    p_desk.set_defaults(func=cmd_install_desktop)

    p_skill = sub.add_parser("install-skill", help="Install external agent skill for Antigravity, Claude Code, and Codex")
    p_skill.add_argument(
        "--target",
        choices=["all", "antigravity", "claude", "codex"],
        default="all",
        help="Target agent runtime (default: all)",
    )
    p_skill.add_argument("--dest", type=Path, default=None, help="Override destination directory (copies atmos skill folder)")
    p_skill.set_defaults(func=cmd_install_skill)

    p_mcp = sub.add_parser("mcp", help="Run the zero-dependency MCP stdio server (atmos_look/inspect/patch/compose/render/validate)")
    p_mcp.set_defaults(func=cmd_mcp)

    p_compose = sub.add_parser("compose", help="Compose a locked-camera multi-panel (or top+side) journal figure PNG/PDF")
    p_compose.add_argument("source", type=Path, help="Folder of structures, multi-frame trajectory, or single structure file")
    p_compose.add_argument("-o", "--out", type=Path, default=None, help="Output .png or .pdf path")
    p_compose.add_argument("--panels", type=int, default=4, help="Number of key panels to select (default: 4)")
    p_compose.add_argument("--grid", default="auto", help="Panel layout grid e.g. 'auto', '2x2', '1x4', '1x2' (default: auto)")
    p_compose.add_argument("--style", type=Path, default=None, help="Optional .style.json to apply to all panels")
    p_compose.add_argument("--view", default="iso", help="Locked camera preset e.g. iso, a, b, c, side-oblique (default: iso)")
    p_compose.add_argument("--dark", action="store_true", help="Use dark studio backdrop instead of publication white")
    p_compose.add_argument("--no-filter", action="store_true", help="Include structures even if PBC diagnostics detect clashes")
    p_compose.add_argument("--top-side", action="store_true", help="Compose a synchronized 2-panel (a) Top + (b) Side figure")
    p_compose.add_argument("--title", default="", help="Optional centered figure header title")
    p_compose.add_argument("--json", dest="json_out", action="store_true", help="Print compact JSON summary")
    p_compose.set_defaults(func=cmd_compose)

    p_prof = sub.add_parser("profile", help="Inspect or update persistent Research Profile & learned visual preferences")
    p_prof.add_argument("--topic", default=None, help="Research topic (<= 120 chars)")
    p_prof.add_argument("--journal", default=None, help="Target journal/venue (<= 80 chars)")
    p_prof.add_argument("--backdrop", choices=["auto", "White", "Dark", "Transparent"], default=None, help="Preferred backdrop")
    p_prof.add_argument("--palette", choices=["auto", "jmol", "okabe_ito", "tol_muted"], default=None, help="Preferred palette")
    p_prof.add_argument("--notes", default=None, help="Preferred visual style notes (<= 240 chars)")
    p_prof.add_argument("--lang", choices=["auto", "ko", "en"], default=None, help="Preferred Studio Agent language")
    p_prof.add_argument("--instructions", default=None, help="Standing AI instructions (<= 300 chars)")
    p_prof.add_argument("--reset-learned", action="store_true", help="Clear auto-learned preference counters")
    p_prof.add_argument("--project-dir", type=Path, default=None, help="Optional project directory for local .atmos-profile.json")
    p_prof.add_argument("--local", action="store_true", help="Write changes to project-local .atmos-profile.json")
    p_prof.add_argument("--json", dest="json_out", action="store_true", help="Print compact JSON summary")
    p_prof.set_defaults(func=cmd_profile)

    p_patch = sub.add_parser("patch", help="Apply 1-line declarative style/view/atom/project patches with v1.0 validation")
    p_patch.add_argument("target", type=Path, help="Target .style.json, .view.json, or .atmos.json path")
    p_patch.add_argument(
        "expressions",
        nargs="+",
        help="One or more patch expressions (e.g. 'bonds.radius=0.14' 'atom[Pt].color=#475569')",
    )
    p_patch.add_argument("-o", "--out", type=Path, default=None, help="Write patched JSON to a different output path")
    p_patch.add_argument("--kind", choices=["auto", "style", "view", "project"], default="auto", help="Schema kind (default: auto)")
    p_patch.add_argument("--strict", action="store_true", help="Projects only: fail when source or referenced style SHA-256 changed")
    p_patch.add_argument("--selection", default=None, help="Comma-separated atom indices for @sel patches")
    p_patch.add_argument("--input", dest="input_path", type=Path, default=None, help="Optional structure path for --sync-gui")
    p_patch.add_argument("--sync-gui", action="store_true", help="Notify open ATMOS Studio GUI via live_sync.json")
    p_patch.add_argument("--json", dest="json_out", action="store_true", help="Print compact JSON summary")
    p_patch.set_defaults(func=cmd_patch)

    p_watch = sub.add_parser("watch", help="Watch a structure/style/view and stream live updates to ATMOS Studio GUI")
    p_watch.add_argument("input", type=Path, help="Structure file to watch")
    p_watch.add_argument("--style", type=Path, default=None, help="Optional companion .style.json to watch")
    p_watch.add_argument("--view", type=Path, default=None, help="Optional companion .view.json to watch")
    p_watch.add_argument("--check", action="store_true", help="Run PBC physics diagnostics on every file change")
    p_watch.add_argument("--interval", type=float, default=0.5, help="Polling interval in seconds (default: 0.5)")
    p_watch.add_argument("--sync-file", type=Path, default=None, help="Override live_sync.json trigger path")
    p_watch.add_argument("--once", action="store_true", help="Emit a single live-sync event and exit")
    p_watch.add_argument("--json", dest="json_out", action="store_true", help="Emit compact JSON lines")
    p_watch.set_defaults(func=cmd_watch)

    p_imcp = sub.add_parser("install-mcp", help="Print or register ATMOS MCP server configuration")
    p_imcp.add_argument(
        "--target",
        choices=["print", "claude", "codex", "antigravity", "cursor"],
        default="print",
        help="Target client config (default: print JSON snippet)",
    )
    p_imcp.add_argument("--command", dest="command_bin", default="atmos-mcp", help="Executable name/path (default: atmos-mcp)")
    p_imcp.set_defaults(func=cmd_install_mcp)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_attach_plane_values(list(sys.argv[1:] if argv is None else argv)))
    if args.command == "render" and args.out is None and args.save_blend is None:
        from atmos_studio.core.project import is_project_path

        if not is_project_path(args.input):
            parser.error("render requires at least --out or --save-blend")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
