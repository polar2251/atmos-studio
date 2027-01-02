"""Headless CLI for atmos."""

from __future__ import annotations

import argparse
import base64
import glob
import hashlib
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from atmos_studio.finishes import FINISH_KEYS, normalize_finish_key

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


def _prepare_output_freshness(out_path: Path) -> tuple[int, int] | None:
    """Record pre-render mtime and shift an existing file's mtime back 2s to beat NTFS timer granularity."""
    from atmos_studio.render.service import prepare_output_freshness

    return prepare_output_freshness(out_path)


def _restore_output_mtime(out_path: Path, pre_fresh: tuple[int, int] | None) -> None:
    """Restore pre-render mtime if *out_path* was shifted by us and untouched since."""
    from atmos_studio.render.service import restore_output_mtime

    restore_output_mtime(out_path, pre_fresh)


def _verify_rendered_output(
    out_path: Path,
    pre_fresh: tuple[int, int] | None,
    context: str = "Blender render",
) -> None:
    """Verify ``out_path`` exists, is non-empty, and was freshly updated after ``pre_fresh``."""
    from atmos_studio.render.service import verify_rendered_output

    verify_rendered_output(out_path, pre_fresh, context)


def _parse_crop_z_opt(
    val: str | tuple[float, float] | list[float] | None, positions: Any = ()
) -> tuple[float, float] | None:
    """Resolve a ``--crop-z`` value to ``(bottom, top)`` margins; ``ZMIN:ZMAX`` windows need ``positions``."""
    from atmos_studio.core.framing import AUTO_CROP_MARGINS, explicit_crop_margins, parse_crop_z

    spec = parse_crop_z(val)
    return AUTO_CROP_MARGINS if spec.mode == "auto" else explicit_crop_margins(spec, positions)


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


_NEG_RANGE_RE = re.compile(r"^-[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?:[+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$")
_RANGE_VALUE_FLAGS = frozenset(("--x-range", "--y-range", "--z-range"))


def _attach_plane_values(argv: list[str]) -> list[str]:
    """Rewrite ``--plane -1,1,0`` or ``--x-range -5:5`` as ``FLAG=VAL``: argparse otherwise reads
    a value with a leading minus as an unknown option."""
    has_plane = "--plane" in argv
    has_range = any(flag in argv for flag in _RANGE_VALUE_FLAGS)
    if not has_plane and not has_range:
        return list(argv)
    plane_re = None
    if has_plane:
        from atmos_studio.core.crystallography import LATTICE_PLANE_ARG_RE

        plane_re = LATTICE_PLANE_ARG_RE

    out: list[str] = []
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok == "--":
            out.extend(argv[idx:])
            break
        nxt = argv[idx + 1] if idx + 1 < len(argv) else None
        if tok == "--plane" and nxt is not None and nxt.startswith("-") and plane_re is not None and plane_re.match(nxt):
            out.append(f"--plane={nxt}")
            idx += 2
            continue
        if tok in _RANGE_VALUE_FLAGS and nxt is not None and _NEG_RANGE_RE.match(nxt):
            out.append(f"{tok}={nxt}")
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
    """Compat wrapper delegating postprocessing to ``atmos_studio.render.postprocess``."""
    from atmos_studio.render.postprocess import postprocess_rendered_png
    from atmos_studio.render.resolve import ResolvedScene

    view_raw = str(getattr(args, "view", "iso") or "iso")
    view_val: str | dict[str, Any] = view_raw
    vp_path = Path(view_raw)
    if vp_path.is_file():
        from atmos_studio.core.schema import validate_view_dict

        view_val = validate_view_dict(json.loads(vp_path.read_text(encoding="utf-8")))
    crop_z = _parse_crop_z_opt(getattr(args, "crop_z", None), payload.get("positions", []))
    raw_res = getattr(args, "resolution", None)
    res_t = (
        (int(raw_res[0]), int(raw_res[1]))
        if isinstance(raw_res, (list, tuple)) and len(raw_res) == 2
        else (1400, 1400)
    )
    resolved = ResolvedScene(
        payload=payload,
        style=style_dict,
        view=view_val,
        crop_z=crop_z,
        resolution=res_t,
        dpi=getattr(args, "dpi", None),
        samples=int((style_dict.get("render", {}) or {}).get("samples", 64)),
        bonds=getattr(args, "bonds", None),
        bond_color=getattr(args, "bond_color", None),
        radius_scale=float(getattr(args, "radius_scale", 1.0)),
        no_cell=bool(getattr(args, "no_cell", False)),
        fit_view=bool(getattr(args, "fit_view", False)),
        background=getattr(args, "background", None),
        legend=bool(getattr(args, "legend", False)),
        raw_rgba=bool(getattr(args, "raw_rgba", False)),
        project_overlays=getattr(args, "project_overlays", None),
        payload_bytes=b"",
        payload_sha256="",
        geom_key="",
        scene_key="",
    )
    postprocess_rendered_png(out_png, resolved)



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
    """Render an ``.atmos.json`` project through the unified render resolver."""
    from atmos_studio.core.project import ProjectError, project_stem
    from atmos_studio.render.request import RenderRequest
    from atmos_studio.render.resolve import resolve_scene
    from atmos_studio.render.service import render_resolved_cold_cli

    if _reject_project_expansion_flags(args):
        return 2
    req = RenderRequest.from_cli_namespace(args)
    if req.out_path is None and req.save_blend is None:
        proj_p = req.input_path.expanduser().resolve()
        req.out_path = proj_p.with_name(f"{project_stem(proj_p)}.png")
    try:
        resolved = resolve_scene(req)
    except (ProjectError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for msg in resolved.project_warnings:
        print(f"WARNING: {msg}", file=sys.stderr)
    blender_exe = find_blender_executable(req.blender)
    return render_resolved_cold_cli(
        resolved,
        out_path=req.out_path,
        save_blend=req.save_blend,
        blender_exe=blender_exe,
        run_subprocess=subprocess.run,
    )


def cmd_render(args: argparse.Namespace) -> int:
    from atmos_studio.core.atom_display import AtomDisplayError

    try:
        return _render(args)
    except AtomDisplayError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


def _render(args: argparse.Namespace) -> int:
    from atmos_studio.core.project import is_project_path
    from atmos_studio.render.request import RenderRequest
    from atmos_studio.render.resolve import resolve_scene
    from atmos_studio.render.service import render_resolved_cold_cli

    if is_project_path(args.input):
        return _render_project(args)
    req = RenderRequest.from_cli_namespace(args)
    resolved = resolve_scene(req)
    blender_exe = find_blender_executable(req.blender)
    return render_resolved_cold_cli(
        resolved,
        out_path=req.out_path,
        save_blend=req.save_blend,
        blender_exe=blender_exe,
        run_subprocess=subprocess.run,
    )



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

    from atmos_studio.core.project import hill_formula

    syms = [str(s) for s in payload.get("symbols", [])]
    pos = payload.get("positions", [])
    counts = dict(Counter(syms))
    formula = hill_formula(syms)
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
    from atmos_studio.core.atom_display import AtomDisplayError

    try:
        return _look(args)
    except AtomDisplayError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


def _look(args: argparse.Namespace) -> int:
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

    from atmos_studio.core.atom_display import AtomDisplay, atom_display_kwargs
    from atmos_studio.core.framing import parse_crop_z

    try:
        display = AtomDisplay(**atom_display_kwargs(vars(args), slice_default="auto"))
        parse_crop_z(getattr(args, "crop_z", None))
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    common = {
        "display": display,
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
        "crop_z": str(getattr(args, "crop_z", None) or "auto"),
        "side_axis": str(getattr(args, "side_axis", None) or "auto"),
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
        for warn in res.get("warnings", []):
            print(f"  [WARNING] {warn}")
        types = ((res.get("display") or {}).get("color_by") or {}).get("types")
        if types:
            print("  types: " + ", ".join(f"{t}={v['element']} {v['color']}" for t, v in types.items()))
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
    """Validate one or more ``.style.json`` / ``.view.json`` / ``.atmos.json`` files against strict v1.0 schemas."""
    from atmos_studio.core.schema import SchemaValidationError, validate_file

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
            validate_file(file_path, kind=kind)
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


def ensure_app_icon_icns(target_path: Path | None = None) -> Path:
    """Return a multi-size macOS ``.icns`` app icon generated from bundled ``logo.png``."""
    bundled_icns = package_dir() / "assets" / "logo.icns"
    icns_path = (target_path or (Path.home() / ".atmos" / "atmos_studio.icns")).expanduser()
    icns_path.parent.mkdir(parents=True, exist_ok=True)

    if bundled_icns.is_file() and bundled_icns.stat().st_size > 0:
        if target_path is None:
            if not icns_path.is_file() or icns_path.read_bytes() != bundled_icns.read_bytes():
                shutil.copy2(bundled_icns, icns_path)
            return icns_path
        if not icns_path.is_file() or icns_path.stat().st_size == 0:
            shutil.copy2(bundled_icns, icns_path)
        return icns_path

    logo_png = package_dir() / "assets" / "logo.png"
    if not logo_png.is_file() or logo_png.stat().st_size == 0:
        raise FileNotFoundError(f"Bundled logo.png not found for .icns conversion: {logo_png}")

    png_digest = hashlib.sha256(logo_png.read_bytes()).hexdigest()
    digest_path = icns_path.with_name(icns_path.name + ".sha256")
    if (
        target_path is None
        and icns_path.is_file()
        and icns_path.stat().st_size > 0
        and digest_path.is_file()
        and digest_path.read_text(encoding="utf-8").strip() == png_digest
    ):
        return icns_path

    from PIL import Image

    resampling = getattr(Image, "Resampling", Image)
    iconutil = shutil.which("iconutil") if sys.platform == "darwin" else None

    tmp_icns: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=icns_path.parent, prefix=".atmos_", suffix=".icns", delete=False) as tf:
            tmp_icns = Path(tf.name)
        with Image.open(logo_png) as raw_im:
            base = raw_im.convert("RGBA")
            if iconutil:
                with tempfile.TemporaryDirectory(prefix="atmos_iconset_") as td:
                    iconset = Path(td) / "AtmosStudio.iconset"
                    iconset.mkdir()
                    for pt in (16, 32, 128, 256, 512):
                        base.resize((pt, pt), resampling.LANCZOS).save(iconset / f"icon_{pt}x{pt}.png", format="PNG")
                        px2 = pt * 2
                        base.resize((px2, px2), resampling.LANCZOS).save(
                            iconset / f"icon_{pt}x{pt}@2x.png", format="PNG"
                        )
                    subprocess.run(
                        [iconutil, "-c", "icns", str(iconset), "-o", str(tmp_icns)],
                        check=True,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
            else:
                base.save(
                    tmp_icns,
                    format="ICNS",
                    sizes=[(16, 16), (32, 32), (64, 64), (128, 128), (256, 256), (512, 512)],
                )
        os.replace(tmp_icns, icns_path)
        tmp_icns = None
        if target_path is None:
            digest_path.write_text(png_digest + "\n", encoding="utf-8")
    finally:
        if tmp_icns is not None and tmp_icns.exists():
            tmp_icns.unlink(missing_ok=True)
    return icns_path


def _is_gui_target(path: Path) -> bool:
    """Return True for a valid executable file or a macOS ``.app`` bundle directory."""
    if sys.platform == "darwin" and path.suffix.lower() == ".app" and path.is_dir():
        return True
    return path.is_file()


def _resolve_gui_exe(target_exe: Path | None = None) -> Path:
    """Resolve the best GUI target (standalone ``AtmosStudio.exe`` / ``AtmosStudio.app`` or launcher)."""
    if target_exe is not None:
        p = Path(target_exe).expanduser().resolve()
        if not _is_gui_target(p):
            raise FileNotFoundError(f"Target executable not found: {p}")
        return p
    if getattr(sys, "frozen", False):
        frozen_exe = Path(sys.executable).resolve()
        if (
            sys.platform == "darwin"
            and frozen_exe.parent.name == "MacOS"
            and frozen_exe.parent.parent.name == "Contents"
            and frozen_exe.parent.parent.parent.suffix.lower() == ".app"
        ):
            return frozen_exe.parent.parent.parent
        return frozen_exe

    candidates: list[Path] = []
    if sys.platform == "darwin":
        candidates.extend(
            [
                Path.cwd() / "dist" / "AtmosStudio.app",
                package_root() / "dist" / "AtmosStudio.app",
                Path.home() / ".atmos" / "dist" / "AtmosStudio.app",
                Path.home() / "Applications" / "AtmosStudio.app",
                Path("/Applications/AtmosStudio.app"),
            ]
        )
    else:
        candidates.extend(
            [
                Path.cwd() / "dist" / "AtmosStudio" / "AtmosStudio.exe",
                package_root() / "dist" / "AtmosStudio" / "AtmosStudio.exe",
                Path.home() / ".atmos" / "dist" / "AtmosStudio" / "AtmosStudio.exe",
                Path(sys.executable).parent / "Scripts" / "AtmosStudio.exe",
                Path(sys.executable).parent / "Scripts" / "atmos-gui.exe",
            ]
        )
    for name in ("AtmosStudio", "atmos-gui", "atmos-studio"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for cand in candidates:
        if _is_gui_target(cand):
            return cand.resolve()
    hint = "AtmosStudio.app" if sys.platform == "darwin" else "AtmosStudio.exe or atmos-gui.exe"
    raise FileNotFoundError(
        f"Could not locate {hint}. Run 'atmos install-desktop --build-app' or 'pip install .'."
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


def _standalone_add_data_entries(
    pkg: Path, root: Path, sep: str = os.pathsep, *, include_debug_qa: bool = True
) -> list[str]:
    """Return PyInstaller ``--add-data`` entries required by standalone ``AtmosStudio`` and its Blender workers."""
    add_data_entries = [
        f"{pkg / 'styles'}{sep}atmos_studio/styles",
        f"{pkg / 'scene_builder.py'}{sep}atmos_studio",
        f"{pkg / 'elements.py'}{sep}atmos_studio",
        f"{pkg / 'finishes.py'}{sep}atmos_studio",
        f"{pkg / 'viewport3d.py'}{sep}atmos_studio",
        f"{pkg / '__init__.py'}{sep}atmos_studio",
    ]
    for core_mod in (
        "__init__.py",
        "camera.py",
        "schema.py",
        "vectors.py",
        "isosurface.py",
        "dimers.py",
        "topology.py",
        "pbc.py",
        "crystallography.py",
        "color_by.py",
        "relax_worker.py",
    ):
        core_path = pkg / "core" / core_mod
        if core_path.is_file():
            add_data_entries.append(f"{core_path}{sep}atmos_studio/core")
    for render_mod in ("__init__.py", "fast_pillow.py"):
        render_path = pkg / "render" / render_mod
        if render_path.is_file():
            add_data_entries.append(f"{render_path}{sep}atmos_studio/render")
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
            add_data_entries.extend(
                _collect_bundled_example_entries(ex_dir, sep=sep, include_debug_qa=include_debug_qa)
            )
            break
    return add_data_entries


def _patch_macos_info_plist(app_path: Path, version: str) -> None:
    """Ensure ``AtmosStudio.app/Contents/Info.plist`` carries ATMOS display name, version, and Retina flag."""
    plist_path = app_path / "Contents" / "Info.plist"
    if not plist_path.is_file():
        raise FileNotFoundError(f"macOS app bundle Info.plist not found: {plist_path}")
    with plist_path.open("rb") as fh:
        plist_data = plistlib.load(fh)
    plist_data["CFBundleDisplayName"] = "ATMOS"
    plist_data["CFBundleName"] = "ATMOS"
    plist_data["CFBundleShortVersionString"] = version
    plist_data["CFBundleVersion"] = version
    plist_data["NSHighResolutionCapable"] = True
    with plist_path.open("wb") as fh:
        plistlib.dump(plist_data, fh)


def build_standalone_exe(
    output_dir: Path | None = None,
    install_shortcuts: bool = True,
    *,
    include_debug_qa: bool = True,
) -> Path:
    """Build a standalone windowless ``AtmosStudio`` bundle via PyInstaller (``.exe`` on Windows, ``.app`` on macOS)."""
    from atmos_studio import __version__

    is_macos = sys.platform == "darwin"
    is_windows = (not is_macos) and (sys.platform.startswith("win") or os.name == "nt")

    if output_dir is not None:
        dist_root = Path(output_dir).expanduser().resolve()
    elif (Path.cwd() / "pyproject.toml").is_file():
        dist_root = (Path.cwd() / "dist").resolve()
    else:
        dist_root = (Path.home() / ".atmos" / "dist").resolve()
    dist_root.mkdir(parents=True, exist_ok=True)

    icon_path = ensure_app_icon_icns() if is_macos else ensure_app_icon()
    pkg = package_dir()
    root = package_root()
    add_data_entries = _standalone_add_data_entries(pkg, root, sep=os.pathsep, include_debug_qa=include_debug_qa)

    if is_windows:
        gl_hidden = ["OpenGL.platform.win32"]
    elif is_macos:
        gl_hidden = ["OpenGL.platform.darwin", "OpenGL.platform.ctypesloader"]
    else:
        gl_hidden = ["OpenGL.platform.glx", "OpenGL.platform.ctypesloader"]

    with tempfile.TemporaryDirectory(prefix="atmos_pyinstaller_") as tmpdir:
        tmp_path = Path(tmpdir)
        entry_py = tmp_path / "launch_studio.py"
        entry_py.write_text(
            "import sys, traceback\n"
            "from pathlib import Path\n\n"
            "def _boot() -> int:\n"
            "    raw = [a for a in sys.argv[1:] if not a.startswith('-psn_')]\n"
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
            "            if sys.platform == 'win32':\n"
            "                import ctypes\n"
            "                ctypes.windll.user32.MessageBoxW(0, tb[-1800:], 'ATMOS - Startup Error', 0x10)\n"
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
            "--windowed" if is_macos else "--noconsole",
            "--name",
            "AtmosStudio",
            "--paths",
            str(pkg.parent),
            "--icon",
            str(icon_path),
            "--distpath",
            str(tmp_path / "dist"),
            "--workpath",
            str(tmp_path / "build"),
            "--specpath",
            str(tmp_path),
            *(["--osx-bundle-identifier", "kr.ac.pusan.dilab.atmos"] if is_macos else []),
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
            "--collect-submodules",
            "atmos_studio.core",
            "--collect-all",
            "spglib",
            "--collect-all",
            "imageio_ffmpeg",
            "--hidden-import",
            "atmos_studio.mcp_server",
            "--hidden-import",
            "atmos_studio.render",
            "--collect-submodules",
            "atmos_studio.render",
            "--hidden-import",
            "atmos_studio.qt_gui",
            "--collect-submodules",
            "atmos_studio.qt_gui",
            "--hidden-import",
            "atmos_studio.qt_gui.window",
            "--hidden-import",
            "atmos_studio.qt_gui.scene_state",
            "--hidden-import",
            "atmos_studio.qt_gui.controllers",
            "--hidden-import",
            "atmos_studio.qt_gui.ui_builders",
            "--hidden-import",
            "atmos_studio.qt_gui.scene_controller",
            "--hidden-import",
            "atmos_studio.qt_gui.render_controller",
            "--hidden-import",
            "atmos_studio.qt_gui.mcp_live",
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
            *[arg for mod in gl_hidden for arg in ("--hidden-import", mod)],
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
        if is_macos:
            built_app = tmp_path / "dist" / "AtmosStudio.app"
            if not built_app.is_dir():
                raise FileNotFoundError(f"PyInstaller build did not produce {built_app}")
            codesign = shutil.which("codesign") or ("/usr/bin/codesign" if Path("/usr/bin/codesign").is_file() else None)
            if not codesign:
                raise FileNotFoundError("macOS codesign executable not found on PATH or at /usr/bin/codesign.")
            target_app = dist_root / "AtmosStudio.app"
            staged_app = dist_root / f".AtmosStudio.{os.getpid()}.tmp.app"
            backup_app = dist_root / f".AtmosStudio.{os.getpid()}.bak.app"
            for stale in (staged_app, backup_app):
                if stale.is_symlink() or stale.is_file():
                    stale.unlink()
                elif stale.is_dir():
                    shutil.rmtree(stale)
            swapped = False
            try:
                shutil.copytree(built_app, staged_app, symlinks=True)
                _patch_macos_info_plist(staged_app, __version__)
                subprocess.run(
                    [codesign, "--force", "--deep", "--sign", "-", str(staged_app)],
                    check=True,
                )
                if target_app.exists() or target_app.is_symlink():
                    os.replace(target_app, backup_app)
                os.replace(staged_app, target_app)
                swapped = True
            except BaseException:
                if not swapped and (backup_app.exists() or backup_app.is_symlink()) and not (target_app.exists() or target_app.is_symlink()):
                    os.replace(backup_app, target_app)
                raise
            finally:
                if staged_app.is_symlink() or staged_app.is_file():
                    staged_app.unlink(missing_ok=True)
                elif staged_app.is_dir():
                    shutil.rmtree(staged_app, ignore_errors=True)
                if swapped:
                    if backup_app.is_symlink() or backup_app.is_file():
                        backup_app.unlink(missing_ok=True)
                    elif backup_app.is_dir():
                        shutil.rmtree(backup_app, ignore_errors=True)
            if install_shortcuts:
                install_desktop_shortcut(target_exe=target_app)
            return target_app

        built_dir = tmp_path / "dist" / "AtmosStudio"
        target_dir = dist_root / "AtmosStudio"
        target_dir.mkdir(parents=True, exist_ok=True)
        for child in list(target_dir.iterdir()):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        shutil.copytree(built_dir, target_dir, dirs_exist_ok=True, symlinks=True)

    exe_name = "AtmosStudio.exe" if is_windows else "AtmosStudio"
    exe_path = dist_root / "AtmosStudio" / exe_name
    if not exe_path.is_file():
        raise FileNotFoundError(f"PyInstaller build did not produce {exe_path}")
    if install_shortcuts and is_windows:
        install_desktop_shortcut(target_exe=exe_path)
    return exe_path


build_standalone_app = build_standalone_exe


def build_macos_dmg(
    app_path: Path,
    dmg_path: Path | None = None,
    *,
    volume_name: str = "ATMOS",
) -> Path:
    """Package a built ``AtmosStudio.app`` into a compressed drag-to-Applications ``.dmg`` on macOS."""
    if sys.platform != "darwin":
        raise RuntimeError("macOS .dmg packaging is only supported on macOS.")
    app = Path(app_path).expanduser().resolve()
    if not (app.is_dir() and app.suffix.lower() == ".app"):
        raise FileNotFoundError(f"macOS .app bundle not found: {app}")
    hdiutil = shutil.which("hdiutil")
    if not hdiutil:
        raise FileNotFoundError("macOS hdiutil executable not found on PATH.")

    from atmos_studio import __version__

    arch = (platform.machine() or "arm64").lower()
    out_dmg = (
        Path(dmg_path).expanduser().resolve()
        if dmg_path is not None
        else (app.parent / f"AtmosStudio-v{__version__}-macos-{arch}.dmg")
    )
    out_dmg.parent.mkdir(parents=True, exist_ok=True)

    tmp_dmg: Path | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="atmos_dmg_stage_") as td:
            stage = Path(td) / "stage"
            stage.mkdir()
            shutil.copytree(app, stage / app.name, symlinks=True)
            os.symlink("/Applications", stage / "Applications")
            tmp_dmg = out_dmg.parent / f".{out_dmg.stem}.{os.getpid()}.tmp.dmg"
            if tmp_dmg.exists():
                tmp_dmg.unlink()
            subprocess.run(
                [
                    hdiutil,
                    "create",
                    "-volname",
                    volume_name,
                    "-srcfolder",
                    str(stage),
                    "-ov",
                    "-format",
                    "UDZO",
                    str(tmp_dmg),
                ],
                check=True,
            )
            os.replace(tmp_dmg, out_dmg)
            tmp_dmg = None
    finally:
        if tmp_dmg is not None and tmp_dmg.exists():
            tmp_dmg.unlink(missing_ok=True)
    return out_dmg


def _install_macos_shortcuts(
    *,
    desktop: bool,
    start_menu: bool,
    target_exe: Path | None,
    desktop_dir: Path | None,
    start_menu_dir: Path | None,
) -> list[Path]:
    """Create Desktop and ``~/Applications`` symlinks to ``AtmosStudio.app`` on macOS."""
    target = _resolve_gui_exe(target_exe)
    if not (target.is_dir() and target.suffix.lower() == ".app"):
        raise FileNotFoundError(
            f"macOS shortcuts require a built .app bundle (got {target}). "
            "Run 'atmos install-desktop --build-app' first."
        )
    created: list[Path] = []
    pairs: list[tuple[bool, Path, str]] = [
        (desktop, Path(desktop_dir).expanduser() if desktop_dir is not None else Path.home() / "Desktop", "ATMOS.app"),
        (
            start_menu,
            Path(start_menu_dir).expanduser() if start_menu_dir is not None else Path.home() / "Applications",
            target.name,
        ),
    ]
    for enabled, parent_dir, link_name in pairs:
        if not enabled:
            continue
        parent_dir.mkdir(parents=True, exist_ok=True)
        link_path = parent_dir / link_name
        if link_path.exists() and not link_path.is_symlink():
            if link_path.resolve() == target.resolve():
                continue
            raise FileExistsError(f"Refusing to overwrite non-symlink path: {link_path}")
        if link_path.is_symlink():
            link_path.unlink()
        os.symlink(str(target), str(link_path))
        created.append(link_path)
    return created


def install_desktop_shortcut(
    desktop: bool = True,
    start_menu: bool = True,
    target_exe: Path | None = None,
    desktop_dir: Path | None = None,
    start_menu_dir: Path | None = None,
) -> list[Path]:
    """Create Desktop and launcher shortcuts (``.lnk`` on Windows, ``.app`` symlinks on macOS)."""
    if sys.platform == "darwin":
        return _install_macos_shortcuts(
            desktop=desktop,
            start_menu=start_menu,
            target_exe=target_exe,
            desktop_dir=desktop_dir,
            start_menu_dir=start_menu_dir,
        )
    if not (sys.platform.startswith("win") or os.name == "nt"):
        raise RuntimeError("Desktop app shortcut creation is currently supported on Windows and macOS.")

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


def _find_skill_source_dir(skill_name: str = "atmos") -> Path:
    """Locate the packaged or repo ``skills/<skill_name>`` directory."""
    candidates = [
        package_dir() / "skills" / skill_name,
        package_root() / "skills" / skill_name,
        Path.cwd() / "skills" / skill_name,
    ]
    for cand in candidates:
        if (cand / "SKILL.md").is_file():
            return cand.resolve()
    raise FileNotFoundError(f"Could not locate {skill_name}/SKILL.md.")


def _copy_skill_tree(src_dir: Path, dst_dir: Path, *, include_openai_yaml: bool) -> list[Path]:
    """Copy a skill folder (SKILL.md, optional REFERENCE.md, scripts/*.py, and optional agents/openai.yaml)."""
    copied: list[Path] = []
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_md = dst_dir / "SKILL.md"
    shutil.copy2(src_dir / "SKILL.md", dst_md)
    copied.append(dst_md)
    src_ref = src_dir / "REFERENCE.md"
    if src_ref.is_file():
        dst_ref = dst_dir / "REFERENCE.md"
        shutil.copy2(src_ref, dst_ref)
        copied.append(dst_ref)
    src_scripts = src_dir / "scripts"
    if src_scripts.is_dir():
        dst_scripts = dst_dir / "scripts"
        dst_scripts.mkdir(parents=True, exist_ok=True)
        for py_file in sorted(src_scripts.glob("*.py")):
            dst_py = dst_scripts / py_file.name
            shutil.copy2(py_file, dst_py)
            copied.append(dst_py)
    if include_openai_yaml:
        src_yaml = src_dir / "agents" / "openai.yaml"
        if src_yaml.is_file():
            (dst_dir / "agents").mkdir(parents=True, exist_ok=True)
            dst_yaml = dst_dir / "agents" / "openai.yaml"
            shutil.copy2(src_yaml, dst_yaml)
            copied.append(dst_yaml)
    return copied


def install_agent_skills(
    target: str = "all",
    home_dir: Path | None = None,
    dest_dir: Path | None = None,
    *,
    with_review: bool = False,
) -> list[Path]:
    """Install third-party agent skills/plugin for Antigravity, Claude Code, and OpenAI Codex."""
    src_skill_dir = _find_skill_source_dir("atmos")
    src_review_dir = _find_skill_source_dir("atmos-review") if with_review else None
    logo_src = package_dir() / "assets" / "logo.png"

    installed: list[Path] = []
    if dest_dir is not None:
        base_out = Path(dest_dir).expanduser().resolve()
        installed.extend(_copy_skill_tree(src_skill_dir, base_out / "atmos", include_openai_yaml=True))
        if src_review_dir is not None:
            installed.extend(_copy_skill_tree(src_review_dir, base_out / "atmos-review", include_openai_yaml=True))
        return installed

    base_home = Path(home_dir).expanduser().resolve() if home_dir is not None else Path.home()
    norm = str(target or "all").strip().lower()
    targets = ("antigravity", "claude", "codex") if norm == "all" else (norm,)

    for tgt in targets:
        if tgt == "antigravity":
            plug_dir = base_home / ".gemini" / "config" / "plugins" / "atmos-studio"
            installed.extend(_copy_skill_tree(src_skill_dir, plug_dir / "skills" / "atmos", include_openai_yaml=False))
            if src_review_dir is not None:
                installed.extend(
                    _copy_skill_tree(src_review_dir, plug_dir / "skills" / "atmos-review", include_openai_yaml=False)
                )

            root_manifest: dict[str, object] = {}
            for cand_manifest in (package_root() / "plugin.json", Path.cwd() / "plugin.json"):
                if cand_manifest.is_file():
                    try:
                        loaded = json.loads(cand_manifest.read_text(encoding="utf-8"))
                        if isinstance(loaded, dict):
                            root_manifest = loaded
                            break
                    except (OSError, ValueError):
                        continue
            from atmos_studio import __version__ as _pkg_version

            manifest = {
                "name": str(root_manifest.get("name") or "atmos-studio"),
                "displayName": str(root_manifest.get("displayName") or "ATMOS"),
                "version": str(root_manifest.get("version") or _pkg_version),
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
                "Provides the `atmos` headless publication rendering skill (and optional `atmos-review` dogfooding skill) for crystals, slabs, catalysts, and trajectories.\n",
                encoding="utf-8",
            )
            installed.append(plug_readme)
        elif tgt == "claude":
            installed.extend(
                _copy_skill_tree(src_skill_dir, base_home / ".claude" / "skills" / "atmos", include_openai_yaml=False)
            )
            if src_review_dir is not None:
                installed.extend(
                    _copy_skill_tree(
                        src_review_dir, base_home / ".claude" / "skills" / "atmos-review", include_openai_yaml=False
                    )
                )
        elif tgt == "codex":
            installed.extend(
                _copy_skill_tree(src_skill_dir, base_home / ".codex" / "skills" / "atmos", include_openai_yaml=True)
            )
            if src_review_dir is not None:
                installed.extend(
                    _copy_skill_tree(
                        src_review_dir, base_home / ".codex" / "skills" / "atmos-review", include_openai_yaml=True
                    )
                )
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
        except (OSError, ValueError) as exc:
            print(f"ERROR: Could not parse existing {cfg_path}: {exc}", file=sys.stderr)
            return 1
    servers = existing.setdefault("mcpServers", {})
    if not isinstance(servers, dict):
        servers = {}
        existing["mcpServers"] = servers
    from atmos_studio.core.patch import atomic_write_json

    servers["atmos"] = snippet["mcpServers"]["atmos"]
    atomic_write_json(cfg_path, existing)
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
            from atmos_studio.core.project import load_structure_labels

            symbols, site_labels = load_structure_labels(in_p_opt)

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

    raw_sources = args.source if isinstance(args.source, (list, tuple)) else [args.source]
    sources = [Path(s).expanduser().resolve() for s in raw_sources]
    for src in sources:
        if not src.exists():
            print(f"ERROR: Source not found: {src}", file=sys.stderr)
            return 2
        if len(sources) > 1 and not src.is_file():
            print(f"ERROR: Pass either one folder or several files, not a folder among files: {src}", file=sys.stderr)
            return 2
    src_path = sources[0]
    source_arg: Path | list[Path] = src_path if len(sources) == 1 else sources
    load_opts = {
        "type_map": getattr(args, "type_map", None),
        "lammps_style": getattr(args, "lammps_style", None),
        "unwrap": bool(getattr(args, "unwrap", False)),
        "no_wrap": bool(getattr(args, "no_wrap", False)),
    }
    show_legend = getattr(args, "legend", None)
    crop_z = str(getattr(args, "crop_z", None) or "auto")
    align_z = str(getattr(args, "align_z", None) or "none")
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
        from atmos_studio.render.resolve import resolve_style_spec

        try:
            style_dict, _sp, _mod = resolve_style_spec(str(style_arg))
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"ERROR: Could not resolve style {style_arg!r}: {exc}", file=sys.stderr)
            return 2

    from atmos_studio.core.atom_display import AtomDisplay, atom_display_kwargs

    engine = str(getattr(args, "engine", "fast") or "fast").strip().lower()
    raw_samples = getattr(args, "samples", None)
    default_samples = int((style_dict.get("render") or {}).get("samples", 32)) if isinstance(style_dict, dict) else 32
    samples = int(raw_samples) if raw_samples is not None else default_samples

    from atmos_studio.core.video import VIDEO_EXTS, compose_trajectory_video

    is_video = out_path.suffix.lower() in VIDEO_EXTS
    try:
        if samples < 1 or samples > 512:
            raise ValueError(f"--samples must be in [1, 512], got {samples}.")
        display = AtomDisplay(**atom_display_kwargs(vars(args)))
        if is_video:
            if getattr(args, "top_side", False):
                raise ValueError("--top-side writes a still figure; use a .png or .pdf output path.")
            if len(sources) > 1:
                raise ValueError("Video export takes a single trajectory file or directory.")
            res = compose_trajectory_video(
                src_path,
                out_path,
                fps=getattr(args, "fps", None),
                stride=int(getattr(args, "stride", 1)),
                type_map=getattr(args, "type_map", None),
                style=style_dict,
                view_preset=str(getattr(args, "view", "iso") or "iso"),
                dark_backdrop=bool(getattr(args, "dark", False)),
                title=str(getattr(args, "title", "") or "") or None,
                engine=engine,
                samples=samples,
            )
        elif getattr(args, "top_side", False):
            from atmos_studio.core.composer import collect_panel_candidates

            if len(sources) > 1 or align_z != "none":
                raise ValueError("--top-side takes a single source and no --align-z.")
            scanned = collect_panel_candidates(
                src_path, filter_ok=False, max_scan=1 if src_path.is_file() else 64, **load_opts
            )
            if not scanned["accepted"]:
                raise ValueError(f"Could not load structure for top+side composition: {src_path}")
            res = compose_top_side_figure(
                scanned["accepted"][0]["neutral"],
                out_path=out_path,
                style=style_dict,
                dark_backdrop=bool(getattr(args, "dark", False)),
                title=str(getattr(args, "title", "") or "") or None,
                engine=engine,
                samples=samples,
                crop_z=crop_z,
                display=display,
                show_legend=show_legend,
            )
        else:
            raw_panels = getattr(args, "panels", None)
            n_panels = int(raw_panels) if raw_panels is not None else (len(sources) if len(sources) > 1 else 4)
            if n_panels < 1 or n_panels > 12:
                raise ValueError(f"--panels must be in [1, 12], got {n_panels}.")
            grid_arg = str(getattr(args, "grid", "auto") or "auto").strip().lower()
            res = compose_multipanel_figure(
                source_arg,
                out_path=out_path,
                n_panels=n_panels,
                grid=None if grid_arg == "auto" else grid_arg,
                style=style_dict,
                view_preset=str(getattr(args, "view", "iso") or "iso"),
                dark_backdrop=bool(getattr(args, "dark", False)),
                filter_ok=not bool(getattr(args, "no_filter", False)),
                title=str(getattr(args, "title", "") or "") or None,
                engine=engine,
                samples=samples,
                crop_z=crop_z,
                align_z=align_z,
                display=display,
                show_legend=show_legend,
                **load_opts,
            )
    except Exception as exc:  # noqa: BLE001  # CLI top-level error boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if getattr(args, "json_out", False):
        print(json.dumps(res, separators=(",", ":")))
    elif is_video:
        print(f"Encoded {res['frames']} frames @ {res['fps']} fps ({res['duration_s']} s) -> {res['out_path']}")
    else:
        n_kept = int(res.get("panel_count", len(res.get("panels", []))))
        skipped = res.get("skipped", [])
        print(f"Composed {n_kept}-panel figure ({res.get('grid')}) -> {res['out_path']}")
        if skipped:
            print(f"Filtered {len(skipped)} clashing/broken frame(s):")
            for sk in skipped[:8]:
                print(f"  {sk['label']}: {sk['reason']}")
            if len(skipped) > 8:
                print(f"  ... and {len(skipped) - 8} more")
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    """Inspect or update the persistent ATMOS Research Profile & learned visual preferences."""
    from atmos_studio.core.profile import (
        effective_gui_mode,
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
        ("gui_mode", "gui_mode"),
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
        print(f"  GUI mode:     {prof.get('gui_mode', 'auto')} (effective: {effective_gui_mode(prof)})")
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
            except Exception as exc:  # noqa: BLE001  # watch loop reports per-event parse errors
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
    """Install ATMOS external agent skills for Antigravity, Claude Code, and Codex, or export a colleague bundle."""
    bundle_out = getattr(args, "export_bundle", None)
    default_db = getattr(args, "default_dropbox", None)
    default_ssh_remote = getattr(args, "default_ssh_remote", None)
    default_ssh_host_hint = getattr(args, "default_ssh_host_hint", None)
    if bundle_out is None and any(v is not None for v in (default_db, default_ssh_remote, default_ssh_host_hint)):
        print(
            "ERROR: --default-dropbox, --default-ssh-remote, and --default-ssh-host-hint can only be used together with --export-bundle.",
            file=sys.stderr,
        )
        return 2
    if bundle_out is not None:
        bad_flags: list[str] = []
        if getattr(args, "dest", None) is not None:
            bad_flags.append("--dest")
        if bool(getattr(args, "with_review", False)):
            bad_flags.append("--with-review")
        if getattr(args, "target", None) is not None:
            bad_flags.append("--target")
        if bad_flags:
            print(
                f"ERROR: --export-bundle cannot be combined with {', '.join(bad_flags)}.",
                file=sys.stderr,
            )
            return 2
        import importlib.util

        try:
            src_review_dir = _find_skill_source_dir("atmos-review")
            rb_path = src_review_dir / "scripts" / "review_bank.py"
            spec = importlib.util.spec_from_file_location("_atmos_review_bank_cli", rb_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Could not load {rb_path}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            try:
                spec.loader.exec_module(mod)
                res = mod.export_colleague_bundle(
                    Path(bundle_out),
                    skill_dir=src_review_dir,
                    default_dropbox=default_db,
                    default_ssh_remote=default_ssh_remote,
                    default_ssh_host_hint=default_ssh_host_hint,
                )
            finally:
                sys.modules.pop(spec.name, None)
        except Exception as exc:  # noqa: BLE001
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(f"Exported colleague skill bundle -> {res['bundle']} ({len(res['files'])} files, {res['bytes']} B)")
        return 0

    paths = install_agent_skills(
        target=getattr(args, "target", None) or "all",
        dest_dir=getattr(args, "dest", None),
        with_review=bool(getattr(args, "with_review", False)),
    )
    for p in paths:
        print(f"Installed -> {p}")
    return 0


def cmd_update(args: argparse.Namespace) -> int:
    """Check for a newer ATMOS release and upgrade package + installed agent skills."""
    import importlib.util

    from atmos_studio.core.update_checker import (
        check_for_update,
        detect_install_kind,
        detect_installed_agent_skills,
        format_update_notice,
    )

    info = check_for_update(force=True, explicit=True, timeout_s=4.0)
    install_kind = detect_install_kind(package_root())
    skills_state = detect_installed_agent_skills()
    json_out = bool(getattr(args, "json_out", False))

    if bool(getattr(args, "check", False)):
        payload = {
            **info,
            "install_kind": install_kind,
            "installed_skills": skills_state,
        }
        if json_out:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            if info.get("update_available"):
                print(format_update_notice(info))
            elif info.get("latest_version"):
                print(f"ATMOS is up to date (v{info['current_version']}).")
            else:
                err_msg = info.get("error") or "network unavailable"
                print(f"ATMOS v{info['current_version']} (could not reach release server: {err_msg}).")
            sk_txt = ", ".join(skills_state["targets"]) if skills_state["targets"] else "none"
            rev_txt = " (+ atmos-review)" if skills_state["with_review"] else ""
            print(f"Install mode: {install_kind} · Installed agent skills: {sk_txt}{rev_txt}")
        return 0

    pkg_action = "none"
    force_pip = bool(getattr(args, "pip", False))
    if install_kind == "frozen":
        pkg_action = "manual_installer"
        msg = (
            f"Standalone binary detected (v{info['current_version']}). "
            f"Download the latest installer at: {info['release_url']}"
        )
        if json_out:
            print(
                json.dumps(
                    {
                        "ok": True,
                        **info,
                        "install_kind": install_kind,
                        "package_action": pkg_action,
                        "skills_synced": [],
                        "message": msg,
                    },
                    ensure_ascii=False,
                )
            )
        else:
            print(msg)
        return 0

    if install_kind == "editable" and not force_pip:
        pkg_action = "skipped_editable"
        if not json_out:
            print(
                f"Editable git checkout detected at {package_root()}; skipping PyPI wheel overwrite "
                "(use 'git pull' or pass --pip to force PyPI upgrade)."
            )
    elif not info.get("update_available") and info.get("latest_version") and not force_pip:
        pkg_action = "already_latest"
        if not json_out:
            print(f"ATMOS package is already at the latest release (v{info['current_version']}).")
    else:
        if importlib.util.find_spec("pip") is not None:
            upg_cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "atmos-studio"]
        elif shutil.which("uv"):
            upg_cmd = ["uv", "pip", "install", "--python", sys.executable, "--upgrade", "atmos-studio"]
        else:
            err_txt = "ERROR: Neither 'pip' nor 'uv' was found to upgrade this Python environment."
            if json_out:
                print(json.dumps({"ok": False, "error": err_txt, "install_kind": install_kind}, ensure_ascii=False))
            else:
                print(err_txt, file=sys.stderr)
            return 2
        proc_upg = subprocess.run(
            upg_cmd,
            check=False,
            capture_output=json_out,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc_upg.returncode != 0:
            err_detail = (proc_upg.stderr or proc_upg.stdout or "").strip() if json_out else "package upgrade failed"
            if json_out:
                print(
                    json.dumps(
                        {"ok": False, "error": err_detail, "returncode": proc_upg.returncode},
                        ensure_ascii=False,
                    )
                )
            return int(proc_upg.returncode or 1)
        pkg_action = "upgraded"

    synced_targets: list[str] = []
    if not bool(getattr(args, "no_skills", False)):
        explicit_tgt = getattr(args, "target", None)
        explicit_rev = bool(getattr(args, "with_review", False))
        if explicit_tgt == "all":
            target_list = ["antigravity", "claude", "codex"]
        elif explicit_tgt:
            target_list = [str(explicit_tgt)]
        elif skills_state["targets"]:
            target_list = list(skills_state["targets"])
        elif explicit_rev:
            target_list = ["antigravity", "claude", "codex"]
        else:
            target_list = []
        rev_set = set(skills_state["review_targets"])
        for tgt in target_list:
            cmd_sk = [sys.executable, "-m", "atmos_studio.cli", "install-skill", "--target", tgt]
            if explicit_rev or tgt in rev_set:
                cmd_sk.append("--with-review")
            proc_sk = subprocess.run(
                cmd_sk,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc_sk.returncode != 0:
                err_sk = (proc_sk.stderr or proc_sk.stdout or "").strip()
                if json_out:
                    print(
                        json.dumps(
                            {"ok": False, "error": f"Skill sync failed for {tgt}: {err_sk}"},
                            ensure_ascii=False,
                        )
                    )
                else:
                    print(f"ERROR: Skill sync failed for {tgt}: {err_sk}", file=sys.stderr)
                return int(proc_sk.returncode or 1)
            synced_targets.append(tgt)
            if not json_out and proc_sk.stdout.strip():
                print(proc_sk.stdout.strip())

    # Query resulting installed version in a fresh interpreter after upgrade
    ver_proc = subprocess.run(
        [sys.executable, "-c", "import atmos_studio; print(atmos_studio.__version__)"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    active_ver = ver_proc.stdout.strip() if ver_proc.returncode == 0 and ver_proc.stdout.strip() else str(info["current_version"])

    out_payload = {
        "ok": True,
        "previous_version": info["current_version"],
        "active_version": active_ver,
        "latest_version": info.get("latest_version"),
        "install_kind": install_kind,
        "package_action": pkg_action,
        "skills_synced": synced_targets,
        "release_url": info["release_url"],
    }
    if json_out:
        print(json.dumps(out_payload, ensure_ascii=False))
    else:
        sk_msg = f" · skills synced: {', '.join(synced_targets)}" if synced_targets else ""
        print(f"ATMOS update complete (v{active_ver}, action={pkg_action}{sk_msg}).")
    return 0


def cmd_install_desktop(args: argparse.Namespace) -> int:
    """Build standalone app (optional) and create Desktop / launcher shortcuts (Windows .exe / macOS .app)."""
    target = args.target_exe
    want_build = bool(getattr(args, "build_exe", False))
    want_dmg = bool(getattr(args, "dmg", False))
    if want_dmg and sys.platform != "darwin":
        print("Error: --dmg is only supported on macOS.", file=sys.stderr)
        return 2
    if want_build:
        target = build_standalone_exe(
            output_dir=getattr(args, "output_dir", None),
            install_shortcuts=False,
            include_debug_qa=not bool(getattr(args, "no_debug_qa", False)),
        )
        print(f"Built standalone app -> {target}")
    if want_dmg:
        app_target = _resolve_gui_exe(target)
        dmg_out = build_macos_dmg(app_target)
        print(f"Built macOS disk image -> {dmg_out}")
    if not (args.no_desktop and args.no_start_menu):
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


def _parse_range_pair(raw: str | None, flag_name: str) -> tuple[float, float] | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    sep = ":" if ":" in text else ","
    parts = [p.strip() for p in text.split(sep)]
    if len(parts) != 2:
        raise ValueError(f"{flag_name} expects 'LO:HI' (or 'LO,HI') in Å, got {raw!r}")
    return (float(parts[0]), float(parts[1]))


def _parse_hkl_spec(raw: str) -> tuple[int, int, int]:
    text = str(raw or "").strip().strip("()")
    if "," in text:
        parts = [p.strip() for p in text.split(",") if p.strip()]
    elif " " in text:
        parts = text.split()
    elif len(text) == 3 and text.isdigit():
        parts = list(text)
    else:
        raise ValueError(f"--hkl expects 'h,k,l' (e.g. '1,1,1' or '0,0,-1'), got {raw!r}")
    if len(parts) != 3:
        raise ValueError(f"--hkl expects 3 integers, got {raw!r}")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _parse_box_spec(raw: str | None) -> tuple[float, float, float] | float:
    if raw is None:
        return (15.0, 15.0, 15.0)
    parts = [p.strip() for p in str(raw).replace("x", ",").replace("X", ",").split(",") if p.strip()]
    if len(parts) == 1:
        return float(parts[0])
    if len(parts) == 3:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    raise ValueError(f"--box expects 'L' or 'Lx,Ly,Lz' in Å, got {raw!r}")


def _parse_pack_components(raw_list: list[str] | None) -> list[tuple[str, int]]:
    if not raw_list:
        raise ValueError("Specify at least one --comp KEY:COUNT (e.g. --comp H2O:10)")
    comps: list[tuple[str, int]] = []
    for item in raw_list:
        sep = ":" if ":" in item else "="
        if sep not in item:
            raise ValueError(f"--comp expects 'KEY:COUNT', got {item!r}")
        key, cnt_raw = item.split(sep, 1)
        comps.append((key.strip(), int(cnt_raw.strip())))
    return comps


def _load_single_structure_for_build(path: Path) -> dict[str, Any]:
    from atmos_studio.core.project import load_structure_payload

    p = path.expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Input structure not found: {p}")
    return load_structure_payload(p)


def _parse_polymer_chains(raw_list: list[str] | None) -> list[tuple[str, int]]:
    if not raw_list:
        raise ValueError("Specify at least one --chain SPEC[:COUNT] (e.g. --chain PS3-b-PIB10-b-PS3:4)")
    out: list[tuple[str, int]] = []
    for item in raw_list:
        text = str(item).strip()
        if not text:
            raise ValueError("Empty --chain specification.")
        if ":" in text:
            spec, cnt_raw = text.rsplit(":", 1)
            out.append((spec.strip(), int(cnt_raw.strip())))
        else:
            out.append((text, 1))
    return out


def cmd_build(args: argparse.Namespace) -> int:
    """Headless structure builders: slab, hydroxylate, pack (subregion), sandwich, and polymer."""
    from atmos_studio.convert import export_structure_file
    from atmos_studio.core.packer import pack_into_structure, pack_new_box
    from atmos_studio.core.polymer_builder import build_polymer_box, list_monomers
    from atmos_studio.core.slab_builder import (
        assemble_sandwich,
        build_element_slab,
        cleave_custom_bulk_slab,
        hydroxylate_slab,
    )

    action = str(getattr(args, "build_action", "") or "").strip().lower()
    if action == "polymer" and getattr(args, "list_monomers", False):
        mons = list_monomers()
        if getattr(args, "json_out", False):
            print(
                json.dumps(
                    [
                        {
                            "key": m.key,
                            "name": m.name,
                            "repeat_formula": m.repeat_formula,
                            "cg_step_a": m.cg_step_a,
                            "cg_sigma_a": m.cg_sigma_a,
                            "default_cap": m.default_cap,
                        }
                        for m in mons
                    ],
                    separators=(",", ":"),
                )
            )
        else:
            for m in mons:
                print(f"{m.key:5s}  {m.repeat_formula:8s}  cap={m.default_cap}  {m.name}")
        return 0

    if getattr(args, "out", None) is None:
        print("ERROR: -o/--out is required.", file=sys.stderr)
        return 2
    out_path = Path(args.out).expanduser().resolve()
    payload: dict[str, Any] = {}
    try:
        from atmos_studio.core.project import is_project_path

        if is_project_path(out_path):
            raise ValueError(
                "atmos build outputs a structure file, not a .atmos.json project; use .extxyz/.vasp/.cif/.data/.json."
            )
        if action == "slab":
            hkl = _parse_hkl_spec(args.hkl)
            if args.element and args.bulk:
                raise ValueError("Specify either --element or --bulk, not both.")
            if args.element:
                struct, prev = build_element_slab(
                    args.element,
                    hkl=hkl,
                    a=args.a,
                    c=args.c,
                    nx=args.nx,
                    ny=args.ny,
                    min_size=args.min_size,
                    layers=args.layers,
                    vacuum=args.vacuum,
                    orthogonal=bool(args.orthogonal),
                    fix_bottom_layers=args.fix_bottom,
                    center=not bool(args.no_center),
                )
            elif args.bulk:
                bulk_s = _load_single_structure_for_build(args.bulk)
                struct, prev = cleave_custom_bulk_slab(
                    bulk_s,
                    hkl=hkl,
                    layers=args.layers,
                    nx=args.nx,
                    ny=args.ny,
                    min_size=args.min_size,
                    vacuum=args.vacuum,
                    termination_index=args.termination_index,
                    z_shift=args.z_shift,
                    fix_bottom_layers=args.fix_bottom,
                    center=not bool(args.no_center),
                )
            else:
                raise ValueError("atmos build slab requires --element SYM or --bulk FILE.")
            payload = {"action": "slab", "n_atoms": prev.n_atoms, "formula": prev.formula, "summary": prev.summary}
        elif action == "hydroxylate":
            slab_s = _load_single_structure_for_build(args.input)
            struct, res = hydroxylate_slab(
                slab_s,
                faces=args.faces,
                coverage=args.coverage,
                oh_bond=args.oh_bond,
                tilt_deg=args.tilt,
                strip_outer_metal=bool(args.strip_outer_metal),
                outer_layer_tol=args.outer_layer_tol,
                seed=args.seed,
            )
            payload = {
                "action": "hydroxylate",
                "n_atoms": len(struct["symbols"]),
                "n_h_added": res.n_h_added,
                "n_metals_stripped": res.n_metals_stripped,
                "min_dist_a": res.min_dist_a,
                "summary": res.summary,
                **({"warning": res.warning} if res.warning else {}),
            }
        elif action == "pack":
            comps = _parse_pack_components(args.comp)
            xr = _parse_range_pair(args.x_range, "--x-range")
            yr = _parse_range_pair(args.y_range, "--y-range")
            zr = _parse_range_pair(args.z_range, "--z-range")
            if args.input is not None:
                if args.box is not None or args.density is not None:
                    raise ValueError("--box and --density cannot be used when an input slab is given.")
                base_s = _load_single_structure_for_build(args.input)
                res = pack_into_structure(
                    base_s,
                    comps,
                    z_range=zr,
                    x_range=xr,
                    y_range=yr,
                    tolerance=args.tol,
                    seed=args.seed,
                    use_packmol=not bool(args.no_packmol),
                )
            else:
                res = pack_new_box(
                    comps,
                    box_size=_parse_box_spec(args.box),
                    density_g_cm3=args.density,
                    x_range=xr,
                    y_range=yr,
                    z_range=zr,
                    tolerance=args.tol,
                    seed=args.seed,
                    use_packmol=not bool(args.no_packmol),
                )
            struct = res.structure
            payload = {
                "action": "pack",
                "n_atoms": len(struct["symbols"]),
                "n_molecules_added": res.n_molecules_added,
                "backend": res.backend,
                "cell_lengths": list(res.cell_lengths),
                "summary": res.summary,
                **({"warning": res.warning} if res.warning else {}),
            }
        elif action == "sandwich":
            bot_s = _load_single_structure_for_build(args.bottom)
            film_s = _load_single_structure_for_build(args.film)
            top_s = _load_single_structure_for_build(args.top) if args.top is not None else None
            struct, res = assemble_sandwich(
                bot_s,
                film_s,
                top_slab=top_s,
                mirror_top=not bool(args.no_mirror_top),
                clearance=args.clearance,
                bottom_margin=args.bottom_margin,
                vacuum=args.vacuum,
                lateral_tol=args.lateral_tol,
                fix_outer_slab_layers=args.fix_outer_layers,
            )
            payload = {
                "action": "sandwich",
                "n_atoms": res.n_atoms,
                "n_bottom": res.n_bottom,
                "n_film": res.n_film,
                "n_top": res.n_top,
                "z_gap_bottom_a": res.z_gap_bottom_a,
                "z_gap_top_a": res.z_gap_top_a,
                "min_cross_dist_a": res.min_cross_dist_a,
                "summary": res.summary,
                **({"warning": res.warning} if res.warning else {}),
            }
        elif action == "polymer":
            chains = _parse_polymer_chains(args.chain)
            xr = _parse_range_pair(args.x_range, "--x-range")
            yr = _parse_range_pair(args.y_range, "--y-range")
            zr = _parse_range_pair(args.z_range, "--z-range")
            box_val = _parse_box_spec(args.box) if args.box is not None else None
            res = build_polymer_box(
                chains,
                box_size=box_val,
                density_g_cm3=args.density,
                x_range=xr,
                y_range=yr,
                z_range=zr,
                tacticity=args.tacticity,
                end_cap=args.end_cap,
                seed=args.seed,
            )
            struct = res.structure
            payload = {
                "action": "polymer",
                "n_atoms": res.n_atoms,
                "n_chains": res.n_chains,
                "formula": res.formula,
                "cell_lengths": list(res.cell_lengths),
                "density_g_cm3": res.density_g_cm3,
                "d_min_a": res.d_min_a,
                "min_hh_a": res.min_hh_a,
                "min_heavy_nb_a": res.min_heavy_nb_a,
                "max_bond_err_a": res.max_bond_err_a,
                "n_ring_piercings": res.n_ring_piercings,
                "optimizer": res.optimizer,
                "summary": res.summary,
                **({"warning": res.warning} if res.warning else {}),
            }
        else:
            raise ValueError(f"Unknown build action {action!r}; choose slab, hydroxylate, pack, sandwich, or polymer.")

        if out_path.suffix.lower() == ".json":
            from atmos_studio.core.patch import atomic_write_json

            out_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(out_path, struct)
        else:
            export_structure_file(out_path, struct)
    except Exception as exc:  # noqa: BLE001  # CLI top-level error boundary
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    payload["out_path"] = str(out_path)
    if getattr(args, "json_out", False):
        print(json.dumps(payload, separators=(",", ":")))
    else:
        print(payload["summary"])
        if payload.get("warning"):
            print(f"WARNING: {payload['warning']}", file=sys.stderr)
        print(f"Wrote: {out_path}")
    return 0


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


_CROP_Z_HELP = (
    "auto, none, BOT,TOP margins around the atoms, or a ZMIN:ZMAX window, in Angstrom "
    "(write --crop-z=-1,2 when the value starts with a minus sign)"
)


def _add_atom_display_args(parser: argparse.ArgumentParser, *, slice_help: str) -> None:
    parser.add_argument("--hide-h", action="store_true", help="Hide hydrogens bonded to carbon; -OH and water stay visible")
    parser.add_argument("--h-scale", type=float, default=None, metavar="F", help="Multiply hydrogen radii (0.15-3)")
    parser.add_argument(
        "--color-by",
        choices=("element", "lammps_type", "mol_id"),  # atom_display.COLOR_BY_MODES, without loading numpy for --help
        default=None,
        help="Color by LAMMPS atom type or by molecule; in both, a metal-containing substrate keeps its element colors",
    )
    parser.add_argument(
        "--united-atom",
        action="store_true",
        help="Draw CHx groups as single larger beads, colored by LAMMPS type or else by molecule",
    )
    parser.add_argument("--slice-z", default=None, metavar="auto|none|ZMIN:ZMAX", help=slice_help)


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
    _add_atom_display_args(
        p_ren, slice_help="Hide atoms outside ZMIN:ZMAX (Angstrom); auto hides the top slab of a sandwich (default: none)"
    )
    p_ren.add_argument("--crop-z", default=None, help=f"Camera crop along z: {_CROP_Z_HELP}")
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
    p_ren.add_argument("--unwrap", "--unwrap-molecules", action="store_true", help="Unwrap PBC-split molecules, non-percolating slabs, and trajectories")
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
    p_insp.add_argument("--unwrap", "--unwrap-molecules", action="store_true")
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
    p_look.add_argument(
        "--crop-z",
        default="auto",
        help=f"Camera crop for Side/Iso/single views: {_CROP_Z_HELP}; auto crops only when vacuum exceeds 40%% of c",
    )
    _add_atom_display_args(
        p_look,
        slice_help="Hide atoms outside ZMIN:ZMAX in every panel; auto (default) hides a sandwich's top slab in the Top panel",
    )
    p_look.add_argument(
        "--side-axis",
        choices=["auto", "a", "b"],
        default="auto",
        help="Viewing axis of the Side panel (default: auto, the wider cross-section for slabs)",
    )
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
    p_look.add_argument("--unwrap", "--unwrap-molecules", action="store_true")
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
    p_conv.add_argument("--unwrap", "--unwrap-molecules", action="store_true")
    p_conv.add_argument("--index", default="-1")
    p_conv.set_defaults(func=cmd_convert)

    p_sty = sub.add_parser("styles", help="List available built-in styles")
    p_sty.set_defaults(func=cmd_styles)

    p_val = sub.add_parser("validate", help="Validate style.json, view.json or .atmos.json project files")
    p_val.add_argument("files", nargs="+", help="Style/view/project JSON file paths (or glob patterns)")
    p_val.add_argument("--kind", choices=["auto", "style", "view", "project"], default="auto", help="Schema kind (default: auto)")
    p_val.add_argument(
        "--strict",
        action="store_true",
        help="Require strict v1.0 schema_version and canonical keys (default); for projects, also fail on SHA-256 changes",
    )
    p_val.set_defaults(func=cmd_validate)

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

    p_desk = sub.add_parser(
        "install-desktop",
        help="Install Desktop and launcher shortcuts (and optional standalone .exe / macOS .app / .dmg)",
    )
    p_desk.add_argument(
        "--build-exe",
        "--build-app",
        dest="build_exe",
        action="store_true",
        help="Build standalone AtmosStudio bundle via PyInstaller (.exe on Windows, .app on macOS)",
    )
    p_desk.add_argument("--dmg", action="store_true", help="Package the built macOS AtmosStudio.app into a .dmg")
    p_desk.add_argument("--output-dir", type=Path, default=None, help="Output directory for the built standalone app")
    p_desk.add_argument("--no-debug-qa", action="store_true", help="Exclude untracked examples/_debug_qa from the bundle")
    p_desk.add_argument("--target-exe", type=Path, default=None, help="Explicit executable or .app path for shortcut target")
    p_desk.add_argument("--no-desktop", action="store_true", help="Skip creating the Desktop shortcut")
    p_desk.add_argument("--no-start-menu", action="store_true", help="Skip creating the Start Menu / ~/Applications shortcut")
    p_desk.set_defaults(func=cmd_install_desktop)

    p_skill = sub.add_parser("install-skill", help="Install external agent skill for Antigravity, Claude Code, and Codex")
    p_skill.add_argument(
        "--target",
        choices=["all", "antigravity", "claude", "codex"],
        default=None,
        help="Target agent runtime (default: all)",
    )
    p_skill.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="Override destination directory (copies atmos, and atmos-review when --with-review is set)",
    )
    p_skill.add_argument(
        "--with-review",
        action="store_true",
        help="Also install the opt-in atmos-review dogfooding & shared review-bank skill",
    )
    p_skill.add_argument(
        "--export-bundle",
        type=Path,
        default=None,
        metavar="OUT.zip",
        help="Export a standalone colleague install bundle (.zip with atmos-review skill + install.py/.ps1/.sh)",
    )
    p_skill.add_argument(
        "--default-dropbox",
        default=None,
        help="Optional shared folder or ssh://... prefilled in --export-bundle installer",
    )
    p_skill.add_argument(
        "--default-ssh-remote",
        default=None,
        help="Optional remote POSIX path on a shared SSH server for auto-discovery in --export-bundle installer",
    )
    p_skill.add_argument(
        "--default-ssh-host-hint",
        default=None,
        help="Optional HostName/IP hint matched against ~/.ssh/config during --export-bundle SSH auto-discovery",
    )
    p_skill.set_defaults(func=cmd_install_skill)

    p_mcp = sub.add_parser("mcp", help="Run the zero-dependency MCP stdio server (atmos_look/inspect/patch/compose/render/validate)")
    p_mcp.set_defaults(func=cmd_mcp)

    p_compose = sub.add_parser("compose", help="Compose a locked-camera multi-panel (or top+side) journal figure PNG/PDF, or a trajectory MP4")
    p_compose.add_argument(
        "source",
        type=Path,
        nargs="+",
        help="Folder of structures, multi-frame trajectory, single structure file, or several files (one panel each)",
    )
    p_compose.add_argument("-o", "--out", type=Path, default=None, help="Output .png or .pdf figure, or .mp4 trajectory video")
    p_compose.add_argument("--fps", type=int, default=None, help="Video frames per second, 1-60 (default: chosen from length)")
    p_compose.add_argument("--stride", type=int, default=1, help="Use every Nth trajectory frame in a video (default: 1)")
    p_compose.add_argument(
        "--panels", type=int, default=None, help="Number of key panels to select (default: 4, or one per file given)"
    )
    p_compose.add_argument("--grid", default="auto", help="Panel layout grid e.g. 'auto', '2x2', '1x4', '1x2' (default: auto)")
    p_compose.add_argument("--style", type=str, default=None, help="Optional style preset, finish name, or .style.json path")
    p_compose.add_argument("--engine", choices=["fast", "cycles"], default="fast", help="Panel render engine: fast (Pillow) or cycles (Blender)")
    p_compose.add_argument("--samples", type=int, default=None, help="Cycles samples per panel when --engine cycles is used")
    p_compose.add_argument("--view", default="iso", help="Locked camera preset e.g. iso, a, b, c, side-oblique (default: iso)")
    p_compose.add_argument("--type-map", default=None, help="LAMMPS type map for every panel, e.g. '1:Al,2:C,3:H'")
    p_compose.add_argument("--lammps-style", default=None, help="LAMMPS atom_style override for every panel")
    p_compose.add_argument("--no-wrap", action="store_true", help="Keep the raw file coordinates of every panel")
    p_compose.add_argument(
        "--unwrap", "--unwrap-molecules", action="store_true", help="Join molecules split across the cell boundary"
    )
    p_compose.add_argument(
        "--legend",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Color legend: on by default when coloring by LAMMPS type; --legend also adds one for other colorings",
    )
    p_compose.add_argument("--crop-z", default="auto", help=f"Camera crop along z: {_CROP_Z_HELP} (default: auto for slabs)")
    _add_atom_display_args(
        p_compose, slice_help="Hide atoms outside ZMIN:ZMAX (Angstrom); auto hides the top slab of a sandwich (default: none)"
    )
    p_compose.add_argument(
        "--align-z",
        choices=["none", "min", "center", "substrate"],
        default="none",
        help="Put the lowest atom, mid-height or substrate top on one line across panels (default: none, centered)",
    )
    p_compose.add_argument(
        "--align-bottom", dest="align_z", action="store_const", const="min", help="Same as --align-z min"
    )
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
    p_prof.add_argument(
        "--gui-mode",
        choices=["auto", "headless", "on_request", "on_edit"],
        default=None,
        help="Preferred MCP GUI launch policy (auto resolves to headless)",
    )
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

    p_build = sub.add_parser("build", help="Headless structure builders (slab, hydroxylate, pack, sandwich, polymer)")
    b_sub = p_build.add_subparsers(dest="build_action", required=True)

    pb_slab = b_sub.add_parser("slab", help="Build an element slab or cleave a custom bulk crystal")
    pb_slab.add_argument("--element", default=None, help="Preset element symbol (e.g. Pt, Cu, Al, Si)")
    pb_slab.add_argument("--bulk", type=Path, default=None, help="Custom bulk crystal structure file (CIF/POSCAR/extxyz)")
    pb_slab.add_argument("--hkl", default="1,1,1", help="Miller indices e.g. '1,1,1' or '0,0,1' (default: 1,1,1)")
    pb_slab.add_argument("--layers", type=int, default=4, help="Number of slab layers (default: 4)")
    pb_slab.add_argument("--nx", type=int, default=None, help="Lateral repeat along a")
    pb_slab.add_argument("--ny", type=int, default=None, help="Lateral repeat along b")
    pb_slab.add_argument("--min-size", type=float, default=None, help="Auto-size lateral widths >= MIN_SIZE Å")
    pb_slab.add_argument("--vacuum", type=float, default=12.0, help="Total c-axis vacuum in Å (default: 12.0)")
    pb_slab.add_argument("--a", type=float, default=None, help="Override bulk lattice constant a (Å)")
    pb_slab.add_argument("--c", type=float, default=None, help="Override HCP bulk lattice constant c (Å)")
    pb_slab.add_argument("--orthogonal", action="store_true", help="Orthogonalize fcc(111)/hcp(0001)/bcc(110) cell")
    pb_slab.add_argument("--termination-index", type=int, default=0, help="Custom-bulk termination index (default: 0)")
    pb_slab.add_argument("--z-shift", type=float, default=None, help="Explicit fractional z-shift for custom-bulk cleavage")
    pb_slab.add_argument("--fix-bottom", type=int, default=0, help="Freeze bottom N layers (Selective Dynamics)")
    pb_slab.add_argument("--no-center", action="store_true", help="Place slab near z=1 Å instead of centering in cell")
    pb_slab.add_argument("-o", "--out", type=Path, required=True, help="Output structure path (.extxyz/.vasp/.cif/.json)")
    pb_slab.add_argument("--json", dest="json_out", action="store_true", help="Print compact JSON summary")
    pb_slab.set_defaults(func=cmd_build)

    pb_oh = b_sub.add_parser("hydroxylate", help="Cap exposed oxide surface oxygens with tilted -OH groups")
    pb_oh.add_argument("input", type=Path, help="Input oxide/inorganic slab file")
    pb_oh.add_argument("-o", "--out", type=Path, required=True, help="Output structure path")
    pb_oh.add_argument("--faces", choices=["top", "bottom", "both"], default="both", help="Face(s) to hydroxylate (default: both)")
    pb_oh.add_argument("--coverage", type=float, default=1.0, help="Fraction of surface O sites in (0, 1] (default: 1.0)")
    pb_oh.add_argument("--oh-bond", type=float, default=0.975, help="O-H bond length in Å (default: 0.975)")
    pb_oh.add_argument("--tilt", type=float, default=15.0, help="-OH tilt angle off surface normal in deg (default: 15.0)")
    pb_oh.add_argument("--strip-outer-metal", action="store_true", help="Strip outer under-coordinated metal layer before protonation (e.g. alpha-Al2O3(0001))")
    pb_oh.add_argument("--outer-layer-tol", type=float, default=0.45, help="Surface oxygen z-window in Å (default: 0.45)")
    pb_oh.add_argument("--seed", type=int, default=42, help="Random seed for partial-coverage site selection")
    pb_oh.add_argument("--json", dest="json_out", action="store_true", help="Print compact JSON summary")
    pb_oh.set_defaults(func=cmd_build)

    pb_pack = b_sub.add_parser("pack", help="Pack molecules into a periodic box or slab vacuum (optional xyz subregion)")
    pb_pack.add_argument("input", type=Path, nargs="?", default=None, help="Optional slab structure file (omit for standalone box)")
    pb_pack.add_argument("--comp", action="append", required=True, help="Fragment component 'KEY:COUNT' (repeatable, e.g. --comp H2O:10)")
    pb_pack.add_argument("--box", default=None, help="Standalone box size 'L' or 'Lx,Ly,Lz' in Å (default: 15,15,15)")
    pb_pack.add_argument("--density", type=float, default=None, help="Standalone cubic box target density in g/cm³")
    pb_pack.add_argument("--x-range", default=None, help="Cartesian x subregion 'LO:HI' in Å (ribbon/droplet)")
    pb_pack.add_argument("--y-range", default=None, help="Cartesian y subregion 'LO:HI' in Å")
    pb_pack.add_argument("--z-range", default=None, help="Cartesian z band 'LO:HI' in Å")
    pb_pack.add_argument("--tol", type=float, default=2.0, help="Minimum inter-molecular clearance in Å (default: 2.0)")
    pb_pack.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    pb_pack.add_argument("--no-packmol", action="store_true", help="Force built-in NumPy periodic packer")
    pb_pack.add_argument("-o", "--out", type=Path, required=True, help="Output structure path")
    pb_pack.add_argument("--json", dest="json_out", action="store_true", help="Print compact JSON summary")
    pb_pack.set_defaults(func=cmd_build)

    pb_sand = b_sub.add_parser("sandwich", help="Assemble a periodic bottom-slab + film + top-slab confined sandwich")
    pb_sand.add_argument("--bottom", type=Path, required=True, help="Bottom slab structure file")
    pb_sand.add_argument("--film", type=Path, required=True, help="Confined film / molecule structure file")
    pb_sand.add_argument("--top", type=Path, default=None, help="Optional top slab file (default: mirrored bottom slab)")
    pb_sand.add_argument("--no-mirror-top", action="store_true", help="When --top is omitted, stack bottom slab without mirroring z")
    pb_sand.add_argument("--clearance", type=float, default=3.0, help="z clearance between slabs and film in Å (default: 3.0)")
    pb_sand.add_argument("--bottom-margin", type=float, default=2.0, help="Bottom slab z offset in Å (default: 2.0)")
    pb_sand.add_argument("--vacuum", type=float, default=20.0, help="Vacuum above top slab in Å (default: 20.0)")
    pb_sand.add_argument("--lateral-tol", type=float, default=0.05, help="Max a/b cell mismatch tolerance in Å (default: 0.05)")
    pb_sand.add_argument("--fix-outer-layers", type=int, default=0, help="Freeze bottom N layers of lower slab and top N layers of upper slab")
    pb_sand.add_argument("-o", "--out", type=Path, required=True, help="Output structure path")
    pb_sand.add_argument("--json", dest="json_out", action="store_true", help="Print compact JSON summary")
    pb_sand.set_defaults(func=cmd_build)

    pb_poly = b_sub.add_parser("polymer", help="Build amorphous homopolymer, block-copolymer, or blend melts/ribbons via CG->AA")
    pb_poly.add_argument("--chain", action="append", default=None, help="Chain spec 'DSL[:COUNT]' (repeatable, e.g. --chain PS3-b-PIB10-b-PS3:4)")
    pb_poly.add_argument("--box", default=None, help="Orthorhombic cell 'L' or 'Lx,Ly,Lz' in Å (mutually exclusive with --density)")
    pb_poly.add_argument("--density", type=float, default=None, help="Target mass density in g/cm³ for cubic box auto-sizing (default: 0.75)")
    pb_poly.add_argument("--x-range", default=None, help="Cartesian x confinement 'LO:HI' in Å (nanoribbon/droplet)")
    pb_poly.add_argument("--y-range", default=None, help="Cartesian y confinement 'LO:HI' in Å")
    pb_poly.add_argument("--z-range", default=None, help="Cartesian z confinement 'LO:HI' in Å")
    pb_poly.add_argument("--tacticity", choices=["atactic", "isotactic", "syndiotactic"], default="atactic", help="Chiral vinyl tacticity (default: atactic)")
    pb_poly.add_argument("--end-cap", choices=["auto", "H", "F"], default="auto", help="Terminal cap mode (default: auto)")
    pb_poly.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    pb_poly.add_argument("--list-monomers", action="store_true", help="List built-in monomers (PE, PP, PIB, PS, PCHE, PTFE, PVDF, PEO, PAA) and exit")
    pb_poly.add_argument("-o", "--out", type=Path, default=None, help="Output structure path (.extxyz/.vasp/.cif/.data/.json)")
    pb_poly.add_argument("--json", dest="json_out", action="store_true", help="Print compact JSON summary")
    pb_poly.set_defaults(func=cmd_build)

    p_imcp = sub.add_parser("install-mcp", help="Print or register ATMOS MCP server configuration")
    p_imcp.add_argument(
        "--target",
        choices=["print", "claude", "codex", "antigravity", "cursor"],
        default="print",
        help="Target client config (default: print JSON snippet)",
    )
    p_imcp.add_argument("--command", dest="command_bin", default="atmos-mcp", help="Executable name/path (default: atmos-mcp)")
    p_imcp.set_defaults(func=cmd_install_mcp)

    p_upd = sub.add_parser("update", help="Check for new ATMOS releases and upgrade package + installed agent skills")
    p_upd.add_argument("--check", action="store_true", help="Only check whether a newer ATMOS release is available")
    p_upd.add_argument("--no-skills", action="store_true", help="Skip re-syncing installed agent skills after package upgrade")
    p_upd.add_argument("--pip", action="store_true", help="Force pip/uv package upgrade even on an editable git checkout")
    p_upd.add_argument(
        "--target",
        choices=["all", "antigravity", "claude", "codex"],
        default=None,
        help="Explicit skill target(s) to refresh (default: auto-detect already-installed targets)",
    )
    p_upd.add_argument("--with-review", action="store_true", help="Ensure atmos-review skill is also installed/refreshed")
    p_upd.add_argument("--json", dest="json_out", action="store_true", help="Emit compact JSON summary")
    p_upd.set_defaults(func=cmd_update)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_attach_plane_values(list(sys.argv[1:] if argv is None else argv)))
    if args.command == "render" and args.out is None and args.save_blend is None:
        from atmos_studio.core.project import is_project_path

        if not is_project_path(args.input):
            parser.error("render requires at least --out or --save-blend")
    eligible_notice = (
        args.command not in ("mcp", "gui", "update", "watch")
        and not bool(getattr(args, "json_out", False))
        and not bool(getattr(args, "json", False))
    )
    if eligible_notice:
        from atmos_studio.core.update_checker import warm_update_cache_async

        isatty_fn = getattr(sys.stderr, "isatty", None)
        if callable(isatty_fn) and isatty_fn():
            warm_update_cache_async()
    rc = int(args.func(args))
    if rc == 0 and eligible_notice:
        from atmos_studio.core.update_checker import maybe_emit_cli_update_notice

        maybe_emit_cli_update_notice()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
