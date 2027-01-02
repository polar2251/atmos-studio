"""Zero-dependency Model Context Protocol (MCP) stdio server for ATMOS Studio.

Exposes nine ultra-compact, declarative tools over JSON-RPC 2.0 stdio transport:
  1. ``atmos_look``     - 2x2 physics-annotated contact sheet PNG + ~120-token diagnostics JSON
  2. ``atmos_inspect``  - Fast structure metadata + PBC diagnostics, semantic CN/defect query & profile
  3. ``atmos_patch``    - 1-line declarative style/view/atom patch with v1.0 schema & fuzzy fix
  4. ``atmos_compose``  - Headless locked-camera multi-panel journal figure (PNG/PDF) composer
  5. ``atmos_render``   - Headless Blender Cycles render with OpenGL<->Cycles geometric parity
  6. ``atmos_validate`` - Strict v1.0 schema validator for .style.json / .view.json / .atmos.json files
  7. ``atmos_edit``     - Declarative L1/builder/pack/relax edits on structure files or .atmos.json
  8. ``atmos_analyze``  - Quantitative CN, RDF, a-CNA, MSD, displacement, NEB, geometry & Φ analysis
  9. ``atmos_gui``      - Open, focus, close, or inspect the ATMOS Desktop GUI window via bridge.v2

``atmos_look``, ``atmos_inspect``, ``atmos_patch``, ``atmos_render``, ``atmos_validate``, ``atmos_edit``
and ``atmos_analyze`` also accept ``.atmos.json`` projects. The GUI selection is read from the
per-document bridge (``~/.atmos/bridge/<doc_id>.json``) when the GUI published one for the target.

Designed with zero external dependencies (Python stdlib + atmos_studio core) so
``pip install atmos-studio`` works immediately with Antigravity, Claude Code,
Codex, Cursor, and headless HPC sessions.
"""

from __future__ import annotations

import base64
from collections import Counter
import contextlib
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, BinaryIO
import uuid

from atmos_studio import __version__ as ATMOS_VERSION
from atmos_studio.core.atom_display import AtomDisplay, atom_display_kwargs
from atmos_studio.core.composer import compose_multipanel_figure, compose_top_side_figure
from atmos_studio.core.diagnostics import diagnose_structure
from atmos_studio.core.look import run_look, write_live_sync_trigger
from atmos_studio.core.patch import (
    PatchError,
    apply_patch_expressions,
    atomic_write_json,
    format_fuzzy_hint,
)
from atmos_studio.core.profile import effective_gui_mode, load_research_profile, summarize_learned_preferences
from atmos_studio.core.schema import SCHEMA_VERSION, SchemaValidationError, validate_file
from atmos_studio.core.semantic_query import analyze_structure_semantics, query_atoms
from atmos_studio.core.update_checker import (
    format_update_notice,
    is_update_check_disabled,
    peek_cached_update,
    warm_update_cache_async,
)
from atmos_studio.core.video import VIDEO_EXTS, compose_trajectory_video


SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
_LOG = logging.getLogger(__name__)
_MCP_UPDATE_NOTIFIED = False


def _reset_mcp_update_notice_for_tests() -> None:
    global _MCP_UPDATE_NOTIFIED
    _MCP_UPDATE_NOTIFIED = False


def _maybe_attach_mcp_update_notice(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach a 1-time non-blocking `update_notice` to the first MCP tool call in a session when outdated."""
    global _MCP_UPDATE_NOTIFIED
    if _MCP_UPDATE_NOTIFIED or is_update_check_disabled(explicit=False):
        return content
    cached = peek_cached_update()
    if cached is None:
        warm_update_cache_async()
        return content
    if not cached.get("update_available"):
        return content
    _MCP_UPDATE_NOTIFIED = True
    notice = format_update_notice(cached)
    out: list[dict[str, Any]] = []
    injected = False
    for item in content:
        if not injected and isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
            try:
                parsed = json.loads(item["text"])
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and "update_notice" not in parsed:
                parsed["update_notice"] = notice
                patched = dict(item)
                patched["text"] = json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)
                out.append(patched)
                injected = True
                continue
        out.append(item)
    if not injected:
        out.append({"type": "text", "text": notice})
    return out

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "atmos_look",
        "description": (
            "Render a fast headless 2x2 contact sheet (Top, Side, Iso, Focus) without Blender "
            "and run heuristic PBC preflight checks (CLASH, VACUUM_THIN, WRAP_SPLIT, FLOATING_ATOM, "
            "ADSORBATE_BURIED, FORCE_SPIKE). Optionally save .style.json / .view.json."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Structure file (CIF, POSCAR/VASP, XYZ/EXTXYZ, LAMMPS, CUBE, CHGCAR) or .atmos.json."},
                "out": {"type": "string", "description": "Optional output PNG path (defaults to temporary PNG returned inline)."},
                "auto": {"type": "boolean", "default": True, "description": "Auto-select domain-appropriate bonds/polyhedra/backdrop style."},
                "check": {"type": "boolean", "default": True, "description": "Run heuristic PBC preflight diagnostics."},
                "layout": {"type": "string", "enum": ["2x2", "single"], "default": "2x2"},
                "size": {"type": "integer", "default": 768, "minimum": 256, "maximum": 2048},
                "view": {"type": "string", "default": "iso", "description": "Camera preset (iso, top, side, a, b, c) or .view.json path."},
                "focus": {"type": "array", "items": {"type": "integer"}, "description": "0-based atom indices for the zoomed Focus panel."},
                "dimers": {"type": "string", "description": "Homonuclear dimer spec ELEMENT[:CUTOFF[:auto|1|2|3]] (e.g. 'O:1.65:auto')."},
                "save_style": {"type": "string", "description": "Write resolved v1.0 .style.json to this path."},
                "save_view": {"type": "string", "description": "Write resolved v1.0 .view.json to this path."},
                "type_map": {"type": "string", "description": "LAMMPS type map, e.g. '1:Al,2:O,3:H'."},
                "lammps_style": {"type": "string", "description": "LAMMPS atom_style, e.g. 'atomic'."},
                "crop_z": {"type": "string", "default": "auto", "description": "Camera crop along z: auto, none, 'BOT,TOP' margins or 'ZMIN:ZMAX' window (A)."},
                "hide_h": {"type": "boolean", "description": "Hide C-bonded H (keeps -OH)."},
                "h_scale": {"type": "number", "description": "H radius factor."},
                "color_by": {"type": "string", "enum": ["element", "lammps_type", "mol_id"]},
                "united_atom": {"type": "boolean", "description": "Draw CHx as beads."},
                "slice_z": {"type": "string", "description": "Keep atoms in 'ZMIN:ZMAX' (A); auto hides a sandwich's top slab (default, Top panel only)."},
                "side_axis": {"type": "string", "enum": ["auto", "a", "b"], "default": "auto"},
                "sync_gui": {"type": "boolean", "default": False, "description": "Notify an already-open GUI window via live_sync.json (never auto-launches GUI)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "atmos_inspect",
        "description": (
            "Inspect chemical formula, lattice cell, PBC flags, available vectors/volumetric grids, "
            "heuristic preflight diagnostics, semantic CN/defect/dimer queries, and optional Research Profile."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Structure file or .atmos.json project path."},
                "check": {"type": "boolean", "default": True, "description": "Include heuristic PBC preflight diagnostics."},
                "replicate": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "description": "Supercell repeat [nx, ny, nz]."},
                "boundary": {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6, "description": "Fractional crop [xmin, xmax, ymin, ymax, zmin, zmax]."},
                "index": {"type": "integer", "default": -1, "description": "Trajectory frame index (-1 for last frame)."},
                "type_map": {"type": "string", "description": "LAMMPS type map, e.g. '1:Al,2:O,3:H'."},
                "lammps_style": {"type": "string", "description": "LAMMPS atom_style, e.g. 'atomic'."},
                "include_selection": {"type": "boolean", "default": False, "description": "Read active GUI @sel atom selection from bridge.v2 if matching."},
                "include_semantics": {"type": "boolean", "default": False, "description": "Include coordination-number, surface-site, and defect semantics."},
                "include_profile": {"type": "boolean", "default": False, "description": "Include user Research Profile and preferred gui_mode."},
                "query": {"type": "string", "description": "Semantic filter (e.g. 'elem=Mn & cn<6', 'dimer(O,1.65)', 'z>10')."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "atmos_patch",
        "description": (
            "Apply one or more 1-line declarative patch expressions to .style.json, .view.json, or .atmos.json "
            "(e.g. 'bonds.radius=0.14; polyhedra.enabled=true; atom[Pt].color=#475569; @sel.glow=true') with strict v1.0 schema validation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "patches": {
                    "description": "Semicolon-separated patch string or array of patch expressions.",
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    ],
                },
                "style_path": {"type": "string", "description": "Target .style.json or .atmos.json path."},
                "view_path": {"type": "string", "description": "Target .view.json path."},
                "out_style": {"type": "string", "description": "Optional output path for patched style/project JSON."},
                "out_view": {"type": "string", "description": "Optional output path for patched view JSON."},
                "input_path": {"type": "string", "description": "Associated structure file (used for @sel resolution and sync_gui)."},
                "selection": {"type": "array", "items": {"type": "integer"}, "description": "Explicit 0-based atom indices for @sel patches."},
                "strict": {"type": "boolean", "default": False, "description": "Fail on .atmos.json source/style SHA-256 mismatch."},
                "sync_gui": {"type": "boolean", "default": False, "description": "Push live update to an already-open GUI window."},
            },
            "required": ["patches"],
        },
    },
    {
        "name": "atmos_compose",
        "description": (
            "Compose publication multi-panel or Top+Side figures (PNG/PDF), or a trajectory video (out=*.mp4), with locked camera and framing "
            "using fast Pillow or the shared warm Blender Cycles service."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {
                    "description": "Structure, trajectory, directory, or file array.",
                    "oneOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}, "minItems": 1}],
                },
                "out": {"type": "string", "description": "Output .png/.pdf figure, or .mp4 trajectory video."},
                "fps": {"type": "integer", "minimum": 1, "maximum": 60, "description": "MP4 FPS."},
                "stride": {"type": "integer", "default": 1, "minimum": 1, "description": "MP4 frame stride."},
                "n_panels": {"type": "integer", "minimum": 1, "maximum": 12, "description": "Default 4, or one per file in array."},
                "type_map": {"type": "string", "description": "LAMMPS type map, e.g. '1:Al,2:O,3:H'."},
                "lammps_style": {"type": "string", "description": "LAMMPS atom_style, e.g. 'atomic'."},
                "crop_z": {"type": "string", "default": "auto", "description": "Camera z crop: auto, none, 'BOT,TOP' or 'ZMIN:ZMAX'."},
                "hide_h": {"type": "boolean", "description": "Hide C-bonded H."},
                "h_scale": {"type": "number", "description": "H radius factor."},
                "color_by": {"type": "string", "enum": ["element", "lammps_type", "mol_id"]},
                "united_atom": {"type": "boolean", "description": "Draw CHx as beads."},
                "slice_z": {"type": "string", "description": "Keep z in 'ZMIN:ZMAX'; auto hides top slab."},
                "unwrap": {"type": "boolean", "description": "Join PBC-split molecules."},
                "no_wrap": {"type": "boolean"},
                "legend": {"type": "boolean", "description": "Default: on for lammps_type."},
                "align_z": {"type": "string", "enum": ["none", "min", "center", "substrate"], "default": "none", "description": "Horizontal alignment across panels."},
                "grid": {"type": "string", "default": "auto", "description": "Panel grid (e.g. 'auto', '2x2', '1x4', '1x2')."},
                "view": {"type": "string", "default": "iso"},
                "style": {"type": "string", "description": "Style preset name or .style.json path."},
                "engine": {"type": "string", "enum": ["fast", "cycles"], "default": "fast"},
                "samples": {"type": "integer", "minimum": 1, "maximum": 512, "description": "Cycles SPP when engine='cycles'."},
                "dark": {"type": "boolean", "default": False},
                "filter_ok": {"type": "boolean", "default": True},
                "top_side": {"type": "boolean", "default": False, "description": "Compose a paired Top + Side figure for a single structure."},
                "title": {"type": "string"},
                "return_image": {"type": "boolean", "default": False},
            },
            "required": ["source", "out"],
        },
    },
    {
        "name": "atmos_render",
        "description": (
            "Compile a schema-validated Blender Cycles path-traced publication PNG headlessly "
            "(reusing a warm Cycles worker across calls) with full support for periodic inorganic materials "
            "(polyhedra, homonuclear dimers, CHGCAR/CUBE dual-sign isosurfaces, vector arrows, finishes, DOF)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Input structure file or .atmos.json project."},
                "out": {"type": "string", "description": "Output PNG file path."},
                "style": {"type": "string", "description": "Built-in style preset or .style.json path."},
                "view": {"type": "string", "description": "Camera preset (iso, side-oblique, a, b, c) or .view.json path."},
                "atom_style": {"type": "string", "enum": ["vdw", "ball-and-stick", "licorice"]},
                "finish": {"type": "string", "description": "Material finish (studio, clay, metallic, atmos_ink, atmos_signature, atmos_haze, atmos_frosted, glossy, chalk, flat, atmos_brushed)."},
                "palette": {"type": "string", "description": "Element color palette (jmol, okabe_ito, tol_muted)."},
                "bonds": {"type": "string", "enum": ["table", "auto", "none"]},
                "polyhedra": {"type": "string", "enum": ["style", "auto", "none"]},
                "dimers": {"type": "string", "description": "Dimer highlight spec ELEMENT[:CUTOFF[:auto|1|2|3]] (e.g. 'O:1.65:auto')."},
                "crop_z": {"type": "string", "description": "Camera crop along z: auto, none, 'BOT,TOP' margins or 'ZMIN:ZMAX' window (A)."},
                "type_map": {"type": "string", "description": "LAMMPS type map, e.g. '1:Al,2:O,3:H'."},
                "lammps_style": {"type": "string", "description": "LAMMPS atom_style, e.g. 'atomic'."},
                "hide_h": {"type": "boolean", "description": "Hide C-bonded H (keeps -OH)."},
                "h_scale": {"type": "number", "description": "H radius factor."},
                "color_by": {"type": "string", "enum": ["element", "lammps_type", "mol_id"]},
                "united_atom": {"type": "boolean", "description": "Draw CHx as beads."},
                "slice_z": {"type": "string", "description": "Keep atoms in 'ZMIN:ZMAX' (A); auto hides a sandwich's top slab."},
                "no_cell": {"type": "boolean", "description": "Hide unit-cell wireframe box."},
                "legend": {"type": "boolean", "description": "Draw element legend overlay."},
                "zoom": {"type": "number", "description": "Camera zoom multiplier (>1 zooms in)."},
                "orbit": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2, "description": "[yaw_deg, pitch_deg] camera orbit offset."},
                "vectors": {"type": "string", "description": "Vector field key (forces, magmoms, momenta, displacement)."},
                "isosurface": {"type": "string", "description": "Volumetric .cube or VASP CHGCAR/LOCPOT/ELFCAR file path."},
                "isovalue": {"type": "number", "description": "Isosurface cutoff level (e/A^3 or field units)."},
                "atom_color": {"type": "array", "items": {"type": "string"}, "description": "Per-element/index color overrides (e.g. ['O=#A63A50', '0,1=#2B8C9E'])."},
                "atom_material": {"type": "array", "items": {"type": "string"}, "description": "Per-element/index finish overrides (e.g. ['Pt=metallic'])."},
                "measure": {"type": "array", "items": {"type": "string"}, "description": "Distance/angle annotations 'i,j[=label]' or 'i,j,k[=label]'."},
                "tilt": {"type": "array", "items": {"type": "string"}, "description": "Axis tilt annotations 'i,j[:z][=label]'."},
                "dof_blur": {"type": "number", "description": "Depth-of-field blur strength (0..1)."},
                "focus_element": {"type": "array", "items": {"type": "string"}, "description": "Element symbol(s) to center/focus DOF on."},
                "slice_mode": {"type": "string", "enum": ["none", "x", "y", "z", "camera"]},
                "slice_depth": {"type": "number"},
                "background": {"type": "string", "description": "Output compositing background (transparent, white, dark, or #RRGGBB)."},
                "resolution": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2, "description": "[width_px, height_px]."},
                "samples": {"type": "integer", "minimum": 1, "maximum": 2048, "description": "Cycles path-tracing samples per pixel."},
                "return_image": {"type": "boolean", "default": False, "description": "Embed rendered PNG in tool response."},
            },
            "required": ["path", "out"],
        },
    },
    {
        "name": "atmos_validate",
        "description": "Validate .style.json, .view.json, or .atmos.json files against closed Draft 2020-12 Schema v1.0 contracts.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1, "description": "One or more JSON file paths or globs."},
                "kind": {"type": "string", "enum": ["auto", "style", "view", "project"], "default": "auto"},
                "strict": {"type": "boolean", "default": False, "description": "Also verify .atmos.json source/style SHA-256 integrity."},
            },
            "required": ["paths"],
        },
    },
    {
        "name": "atmos_edit",
        "description": (
            "Apply declarative edits or genesis builds and write output structure or .atmos.json. "
            "ops: [{'kind': name, 'params': {...}}] — genesis (build_slab, build_molecule, build_polymer, pack, assemble_sandwich), "
            "L1 (add_atom, delete_atoms, substitute_element, translate_atoms, rotate_atoms, set_fixed_atoms, "
            "add_vacuum, make_supercell, cleave_surface, transform_cell), builders (hydroxylate_slab, adsorb_fragment, "
            "place_fragment, graft_fragment, set_distance, set_angle, set_dihedral, declash, cap_hydrogens), relax. "
            "build_slab: vacuum is total gap; cleave_surface: vacuum per side."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Input structure or .atmos.json (omit for genesis ops)."},
                "out": {"type": "string", "description": "Output structure path (required when path omitted)."},
                "ops": {
                    "type": "array",
                    "minItems": 1,
                    "description": "Ordered {'kind': str, 'params': dict} operations.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string"},
                            "params": {"type": "object"},
                        },
                        "required": ["kind"],
                    },
                },
                "index": {"type": "integer", "default": -1},
                "strict": {"type": "boolean", "default": False},
                "sync_gui": {"type": "boolean", "default": False, "description": "Notify open GUI (never auto-launches)."},
                "wait_approval": {"type": "boolean", "default": False, "description": "Wait for Split Compare approval if GUI open."},
            },
            "required": ["ops"],
        },
    },
    {
        "name": "atmos_analyze",
        "description": "Run quantitative structure or trajectory analysis (CN, RDF, a-CNA, MSD, displacement, NEB, geometry, work function).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Structure, trajectory, LOCPOT, or .atmos.json path."},
                "kind": {
                    "type": "string",
                    "enum": ["cn", "rdf", "acna", "msd", "displacement", "neb", "geometry", "work_function"],
                    "default": "cn",
                },
                "pair": {"type": "string", "description": "Element pair filter for RDF/CN (e.g. 'Mn-O')."},
                "r_max": {"type": "number", "default": 6.0},
                "n_bins": {"type": "integer", "default": 120},
                "index": {"type": "integer", "default": -1},
                "axis": {"type": "string", "default": "c", "description": "Planar-average axis for work_function (a, b, c)."},
                "ref_path": {"type": "string", "description": "Reference structure path for displacement."},
                "dt_fs": {"type": "number", "description": "Timestep (fs) for MSD diffusion coefficient."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "atmos_gui",
        "description": (
            "Optional desktop GUI lifecycle control (open, focus, close, status) via bridge.v2. "
            "Headless by default; call action='open' only when requested or gui_mode permits. "
            "Closing refuses unsaved edits unless force=true."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["open", "close", "focus", "status"],
                    "default": "status",
                    "description": "Lifecycle action: status, open, focus, or close.",
                },
                "path": {"type": "string", "description": "Structure or .atmos.json path to open/focus."},
                "style": {"type": "string", "description": "Style preset or .style.json path."},
                "view": {"type": "string", "description": "View preset or .view.json path."},
                "force": {"type": "boolean", "default": False, "description": "Bypass unsaved-edit guard / verified PID stop."},
                "wait_s": {"type": "number", "default": 8.0, "minimum": 0.0, "maximum": 30.0, "description": "Max wait seconds for GUI ack/exit."},
            },
            "required": ["action"],
        },
    },
]


def _resolve_existing_file(raw: Any, field: str = "path") -> Path:
    s = str(raw or "").strip()
    if not s:
        raise ValueError(f"Missing required argument '{field}'.")
    p = Path(s).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"File not found for '{field}': {p}")
    return p


def _lammps_options(args: dict[str, Any], *, is_project: bool = False) -> dict[str, str | None]:
    """``type_map`` / ``lammps_style`` loader options; a project already fixes them in its source."""
    opts = {
        key: _reject_flag_token(str(args[key]), key) if str(args.get(key) or "").strip() else None
        for key in ("type_map", "lammps_style")
    }
    if is_project and any(opts.values()):
        raise ValueError("'type_map' and 'lammps_style' cannot be combined with a project; they are fixed by its source.")
    return opts


def _tool_atmos_look(args: dict[str, Any]) -> list[dict[str, Any]]:
    from atmos_studio.core.project import is_project_path, look_project, project_stem

    in_path = _resolve_existing_file(args.get("path"), "path")
    is_project = is_project_path(in_path)
    if is_project and bool(args.get("sync_gui", False)):
        raise ValueError("'sync_gui' cannot be combined with a project; open the .atmos.json in the GUI instead.")
    out_raw = args.get("out")
    tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    try:
        if out_raw:
            out_png = Path(str(out_raw)).expanduser().resolve()
        else:
            tmp_dir_obj = tempfile.TemporaryDirectory(prefix="atmos_mcp_look_")
            stem = project_stem(in_path) if is_project else in_path.stem
            out_png = Path(tmp_dir_obj.name) / f"{stem}_look.png"

        raw_focus = args.get("focus")
        focus_list = [int(x) for x in raw_focus] if isinstance(raw_focus, list) and raw_focus else None
        dimers_arg: str | None = None
        if args.get("dimers") is not None and str(args.get("dimers")).strip():
            from atmos_studio.core.dimers import parse_dimers_spec

            dimers_arg = _reject_flag_token(str(args["dimers"]), "dimers")
            parse_dimers_spec(dimers_arg)
        look_kwargs: dict[str, Any] = {
            "auto_style": bool(args.get("auto", True)),
            "check": bool(args.get("check", True)),
            "layout": str(args.get("layout", "2x2")),
            "size": int(args.get("size", 768)),
            "view": str(args.get("view", "iso")),
            "focus_atoms": focus_list,
            "dimers": dimers_arg,
            "save_style": Path(str(args["save_style"])) if args.get("save_style") else None,
            "save_view": Path(str(args["save_view"])) if args.get("save_view") else None,
            "crop_z": str(args.get("crop_z") or "auto"),
            "side_axis": str(args.get("side_axis") or "auto"),
            "display": AtomDisplay(**atom_display_kwargs(args, slice_default="auto")),
        }
        lammps_opts = _lammps_options(args, is_project=is_project)
        if is_project:
            res = look_project(in_path, out_png=out_png, **look_kwargs)
        else:
            res = run_look(in_path, out_png=out_png, sync_gui=bool(args.get("sync_gui", False)), **lammps_opts, **look_kwargs)
        png_bytes = Path(res["image"]).read_bytes()
        b64 = base64.b64encode(png_bytes).decode("ascii")
        if tmp_dir_obj is not None:
            res = dict(res)
            res["image"] = "(inline_png)"
        return [
            {"type": "image", "data": b64, "mimeType": "image/png"},
            {"type": "text", "text": json.dumps(res, separators=(",", ":"))},
        ]
    finally:
        if tmp_dir_obj is not None:
            tmp_dir_obj.cleanup()


def _norm_path_key(p: Any) -> str:
    return os.path.normcase(str(Path(str(p)).expanduser().resolve()))


def _load_bridge_selection(
    targets: list[Path],
    structure: dict[str, Any],
    *,
    expected_fingerprint: dict[str, Any] | None,
    expected_sha256: str | None = None,
    expected_sha256_fn: Any = None,
) -> tuple[bool, dict[str, Any] | None, list[int] | None, str | None]:
    """GUI selection from the per-document bridge (``~/.atmos/bridge``) mapped onto ``structure``."""
    from atmos_studio.core.project import AtomKeyMap, anchor_key
    from atmos_studio.core.spatial import load_bridge_v2_state

    state: dict[str, Any] | None = None
    for target in targets:
        state, err = load_bridge_v2_state(
            target,
            expected_fingerprint=expected_fingerprint,
            expected_sha256=expected_sha256,
            expected_sha256_fn=expected_sha256_fn,
        )
        if err:
            return True, None, None, err
        if state is not None:
            break
    if state is None:
        return False, None, None, None
    keymap = AtomKeyMap(structure)
    raw_uids = state.get("selected_uids") or []
    try:
        if raw_uids:
            keys = [anchor_key((int(uid), (int(shift[0]), int(shift[1]), int(shift[2])))) for uid, shift in raw_uids]
            indices, missing = keymap.indices_for(keys)
            if missing:
                return True, None, None, (
                    f"{len(missing)} selected atom(s) ({', '.join(missing[:5])}) of bridge state "
                    f"{state.get('doc_id')} are not in the evaluated structure"
                )
        else:
            indices = [int(i) for i in state.get("selected_indices") or []]
            if any(not 0 <= i < len(keymap) for i in indices):
                return True, None, None, f"bridge state {state.get('doc_id')} has selection indices outside the structure"
    except (TypeError, ValueError, IndexError):
        return True, None, None, f"bridge state {state.get('doc_id')} has a malformed selection"
    sel_data = {
        "source": "bridge",
        "doc_id": state.get("doc_id"),
        "indices": indices,
        "selected_uids": raw_uids,
        "frame_index": state.get("frame_index"),
        "probes": state.get("probes") or [],
        "pipeline_len": state.get("pipeline_len"),
        "measurement": str(state.get("measurement") or ""),
        "directive": str(state.get("directive") or ""),
        "updated_at": state.get("updated_at"),
    }
    return True, sel_data, indices, None


def _load_gui_selection(
    targets: list[Path],
    structure: dict[str, Any] | None,
    *,
    expected_fingerprint: dict[str, Any] | None,
    expected_sha256: str | None = None,
    expected_sha256_fn: Any = None,
) -> tuple[dict[str, Any] | None, list[int] | None, str | None]:
    """Per-document ``bridge.v2`` selection state published by the GUI."""
    if structure is None:
        return None, None, None
    _found, sel_data, indices, skip = _load_bridge_selection(
        targets,
        structure,
        expected_fingerprint=expected_fingerprint,
        expected_sha256=expected_sha256,
        expected_sha256_fn=expected_sha256_fn,
    )
    return sel_data, indices, skip


def _project_info(evaluated: Any) -> dict[str, Any]:
    return {
        "source": str(evaluated.source_path),
        "frame_index": evaluated.frame_index,
        "n_frames": evaluated.n_frames,
        "pipeline_steps": len(evaluated.project["pipeline"]),
        "pipeline_diagnostics": dict(evaluated.pipeline_diagnostics),
        "color_by": evaluated.structure.get("color_by"),
        "probes": len(evaluated.probes),
        "warnings": list(evaluated.warnings),
    }


def _tool_atmos_inspect(args: dict[str, Any]) -> list[dict[str, Any]]:
    from atmos_studio.convert import convert_file
    from atmos_studio.core.project import file_sha256, is_project_path, structure_fingerprint
    from atmos_studio.viewport3d import compute_cell_parameters

    in_path = _resolve_existing_file(args.get("path"), "path")
    rep_raw = args.get("replicate")
    replicate = (
        (float(rep_raw[0]), float(rep_raw[1]), float(rep_raw[2]))
        if isinstance(rep_raw, list) and len(rep_raw) == 3
        else (1.0, 1.0, 1.0)
    )
    bnd_raw = args.get("boundary")
    boundary = (
        tuple(float(x) for x in bnd_raw)
        if isinstance(bnd_raw, list) and len(bnd_raw) == 6
        else None
    )
    index = int(args.get("index", -1))
    expanded = not all(abs(x - 1.0) <= 1e-9 for x in replicate) or boundary is not None
    lammps_opts = _lammps_options(args, is_project=is_project_path(in_path))

    project_info: dict[str, Any] | None = None
    if is_project_path(in_path):
        if expanded or "index" in args:
            raise ValueError("'replicate', 'boundary' and 'index' cannot be combined with a project; they are fixed by its source/expansion.")
        from atmos_studio.core.project import evaluate_project

        evaluated = evaluate_project(in_path)
        payload = evaluated.structure
        project_info = _project_info(evaluated)
        source_path = evaluated.source_path
        bridge_targets = [in_path, source_path]
        expected_fp = evaluated.project["source"]["fingerprint"]
    elif in_path.suffix.lower() == ".json" and not expanded:
        loaded = json.loads(in_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            if not loaded:
                raise ValueError(f"Empty JSON trajectory list: {in_path}")
            payload = loaded[index]
        elif isinstance(loaded, dict):
            payload = loaded
        else:
            raise ValueError(f"Unsupported JSON root in {in_path}: {type(loaded).__name__}")
    else:
        with tempfile.TemporaryDirectory(prefix="atmos_mcp_insp_") as td:
            payload = convert_file(
                in_path, Path(td) / "s.json", replicate=replicate, index=index, boundary=boundary, **lammps_opts
            )
    if project_info is None:
        source_path = in_path
        bridge_targets = [in_path]
        # The GUI fingerprints the unexpanded frame; an expanded payload cannot be compared to it.
        expected_fp = None if expanded else structure_fingerprint(payload)

    from atmos_studio.core.project import hill_formula

    syms = [str(s) for s in payload.get("symbols", [])]
    counts = dict(Counter(syms))
    formula = hill_formula(syms)
    cell_lengths = None
    cell_angles = None
    if bool(payload.get("has_cell", False)) and payload.get("cell") is not None:
        la, lb, lc, al, be, ga = compute_cell_parameters(payload["cell"])
        cell_lengths = [round(la, 3), round(lb, 3), round(lc, 3)]
        cell_angles = [round(al, 2), round(be, 2), round(ga, 2)]

    out: dict[str, Any] = {
        "input": str(in_path),
        "formula": formula,
        "atom_count": len(syms),
        "element_counts": counts,
        "has_cell": bool(payload.get("has_cell", False)),
        "pbc": [bool(x) for x in payload.get("pbc", [False, False, False])],
        "cell_lengths": cell_lengths,
        "cell_angles": cell_angles,
    }
    if project_info is not None:
        out["project"] = project_info
    if bool(args.get("check", True)):
        out["diagnostics"] = diagnose_structure(payload)
    sel_indices: list[int] | None = None
    q_expr_raw = str(args.get("query") or "").strip()
    if bool(args.get("include_selection", False)) or q_expr_raw:
        sel_data, sel_indices, sel_skip = _load_gui_selection(
            bridge_targets,
            payload,
            expected_fingerprint=expected_fp,
            expected_sha256_fn=lambda: file_sha256(source_path),
        )
        q_uses_sel = bool(re.search(r"(?:^|[^A-Za-z0-9_])(?:@?sel|selected)(?:$|[^A-Za-z0-9_])", q_expr_raw, re.IGNORECASE))
        if bool(args.get("include_selection", False)):
            if sel_data is not None:
                out["selection"] = sel_data
            elif sel_skip:
                out["selection_skipped"] = sel_skip
        elif sel_skip and q_uses_sel:
            out["selection_skipped"] = sel_skip
    if bool(args.get("include_semantics", False)):
        sem = analyze_structure_semantics(payload)
        out["semantics"] = {
            "system_class": sem.get("sys_class", ""),
            "summary_tokens": sem.get("summary_tokens", {}),
            "findings": [
                {
                    "id": f.get("id", ""),
                    "title": f.get("title", ""),
                    "detail": f.get("detail", ""),
                    "query": f.get("query", ""),
                    "count": len(f.get("indices", [])),
                }
                for f in sem.get("findings", [])
            ],
        }
    q_expr = str(args.get("query") or "").strip()
    if q_expr:
        matched = query_atoms(payload, q_expr, selected=sel_indices)
        out["query"] = {
            "expr": q_expr,
            "count": len(matched),
            "indices": matched[:200],
            "truncated": len(matched) > 200,
        }
    if bool(args.get("include_profile", False)):
        prof = load_research_profile(project_dir=in_path.parent)
        out["profile"] = {
            "research_topic": prof.get("research_topic", ""),
            "target_journal": prof.get("target_journal", ""),
            "preferred_backdrop": prof.get("preferred_backdrop", "Auto"),
            "preferred_palette": prof.get("preferred_palette", "Auto"),
            "language": prof.get("language", "auto"),
            "gui_mode": effective_gui_mode(prof),
            "preferred_style_notes": prof.get("preferred_style_notes", ""),
            "custom_instructions": prof.get("custom_instructions", ""),
            "learned_summary": summarize_learned_preferences(prof).get("summary_line", ""),
        }
    return [{"type": "text", "text": json.dumps(out, separators=(",", ":"))}]


def _load_structure_payload(path: Path) -> dict[str, Any]:
    """Load last frame of *path* as a neutral dict (delegates to ``core.project``)."""
    from atmos_studio.core.project import load_structure_payload

    return load_structure_payload(path)


def _load_structure_labels(path: Path) -> tuple[list[str] | None, list[str] | None]:
    """Load ``(symbols, site_labels)`` from *path* (delegates to ``core.project``)."""
    from atmos_studio.core.project import load_structure_labels

    return load_structure_labels(path)


def _structure_labels(payload: dict[str, Any] | None) -> tuple[list[str] | None, list[str] | None]:
    """``(symbols, site_labels)`` of a neutral dict (delegates to ``core.project``)."""
    from atmos_studio.core.project import structure_labels

    return structure_labels(payload)


def _tool_atmos_patch(args: dict[str, Any]) -> list[dict[str, Any]]:
    raw_patches = args.get("patches")
    if raw_patches is None or (isinstance(raw_patches, str) and not raw_patches.strip()):
        raise PatchError("Missing required argument 'patches' (e.g. 'bonds.radius=0.14').")

    style_path_raw = args.get("style_path")
    view_path_raw = args.get("view_path")
    style_path = Path(str(style_path_raw)).expanduser().resolve() if style_path_raw else None
    view_path = Path(str(view_path_raw)).expanduser().resolve() if view_path_raw else None

    style_dict: dict[str, Any] | None = None
    view_dict: dict[str, Any] | None = None
    if style_path is not None:
        if style_path.is_file():
            style_dict = json.loads(style_path.read_text(encoding="utf-8"))
        else:
            style_dict = {"schema_version": SCHEMA_VERSION}
    if view_path is not None:
        if view_path.is_file():
            view_dict = json.loads(view_path.read_text(encoding="utf-8"))
        else:
            view_dict = {"schema_version": SCHEMA_VERSION}

    from atmos_studio.core.project import file_sha256, is_project_path, structure_fingerprint

    in_p_opt: Path | None = None
    if args.get("input_path"):
        in_p_opt = _resolve_existing_file(args.get("input_path"), "input_path")

    # The structure the selection indices refer to, and where the GUI may have published its state.
    payload: dict[str, Any] | None = None
    evaluated: Any = None
    bridge_targets: list[Path] = []
    expected_fp: dict[str, Any] | None = None
    sel_source = in_p_opt
    if in_p_opt is not None and is_project_path(in_p_opt):
        from atmos_studio.core.project import evaluate_project

        strict = bool(args.get("strict", False))
        evaluated = evaluate_project(in_p_opt, verify_hash=strict, strict_style=strict)
        payload = evaluated.structure
        sel_source = evaluated.source_path
        bridge_targets = [in_p_opt, sel_source]
        expected_fp = evaluated.project["source"]["fingerprint"]
    elif in_p_opt is not None:
        payload = _load_structure_payload(in_p_opt)
        bridge_targets = [in_p_opt]
        expected_fp = structure_fingerprint(payload) if payload is not None else None
    patch_project = evaluated is not None and style_path is None and view_path is None
    if patch_project:
        for key in ("out_style", "out_view"):
            if args.get(key):
                raise ValueError(f"'{key}' needs 'style_path'/'view_path'; without them the project's presentation is patched in place.")

    raw_sel = args.get("selection")
    selection = [int(x) for x in raw_sel] if isinstance(raw_sel, list) else None
    sel_skip: str | None = None
    if selection is None and sel_source is not None:
        _sel_data, selection, sel_skip = _load_gui_selection(
            bridge_targets,
            payload,
            expected_fingerprint=expected_fp,
            expected_sha256_fn=lambda: file_sha256(sel_source),
        )
        if sel_skip and "@sel" in str(raw_patches):
            raise PatchError(f"'@sel' cannot use the GUI selection: {sel_skip}. Pass 'selection' explicitly.")

    symbols, site_labels = _structure_labels(payload)

    if patch_project:
        return _patch_project(
            args,
            in_p_opt,
            evaluated,
            raw_patches,
            selection=selection,
            symbols=symbols,
            site_labels=site_labels,
            sel_skip=sel_skip,
        )

    default_target = "view" if (view_path is not None and style_path is None) else "style"
    res = apply_patch_expressions(
        raw_patches,
        style=style_dict,
        view=view_dict,
        selection=selection,
        symbols=symbols,
        site_labels=site_labels,
        default_target=default_target,
    )

    out_style_path: Path | None = None
    if res["style_changed"] and res["style"] is not None:
        target_s = args.get("out_style") or style_path_raw
        if target_s:
            out_style_path = Path(str(target_s)).expanduser().resolve()
            atomic_write_json(out_style_path, res["style"])

    out_view_path: Path | None = None
    if res["view_changed"] and res["view"] is not None:
        target_v = args.get("out_view") or view_path_raw
        if target_v:
            out_view_path = Path(str(target_v)).expanduser().resolve()
            atomic_write_json(out_view_path, res["view"])

    sync_written = False
    if bool(args.get("sync_gui", False)) and in_p_opt is not None:
        write_live_sync_trigger(
            in_p_opt,
            style_path=out_style_path or style_path,
            view_path=out_view_path or view_path,
        )
        sync_written = True

    warnings: list[str] = []
    if sel_skip:
        warnings.append(f"GUI selection ignored: {sel_skip}.")
    for ov in res["atom_overrides"]:
        if not ov.get("persisted_in_style", False):
            warnings.append(
                f"Runtime-only atom override '{ov['prop']}' for indices {ov['indices']} is not persisted in .style.json"
                + (" (pass 'input_path' with site_labels for site_colors/radii)." if ov["prop"] in ("color", "radius", "finish") else ".")
            )

    summary: dict[str, Any] = {
        "ok": True,
        "changed": res["changed"],
        "style_path": str(out_style_path) if out_style_path else None,
        "view_path": str(out_view_path) if out_view_path else None,
        "atom_overrides": res["atom_overrides"],
        "sync_gui": sync_written,
    }
    if warnings:
        summary["warnings"] = warnings
    if out_style_path is None and res["style_changed"]:
        summary["style"] = res["style"]
    if out_view_path is None and res["view_changed"]:
        summary["view"] = res["view"]
    return [{"type": "text", "text": json.dumps(summary, separators=(",", ":"))}]


def _patch_project(
    args: dict[str, Any],
    project_path: Path,
    evaluated: Any,
    raw_patches: Any,
    *,
    selection: list[int] | None,
    symbols: list[str] | None,
    site_labels: list[str] | None,
    sel_skip: str | None,
) -> list[dict[str, Any]]:
    """Patch a project's presentation in place and write the manifest back atomically."""
    from atmos_studio.core.project import apply_project_patches

    summary = apply_project_patches(
        project_path,
        raw_patches,
        evaluated=evaluated,
        selection=selection,
        symbols=symbols,
        site_labels=site_labels,
        sel_skip=sel_skip,
        sync_gui=bool(args.get("sync_gui", False)),
        strict=bool(args.get("strict", False)),
    )
    return [{"type": "text", "text": json.dumps(summary, separators=(",", ":"))}]


_RE_ELEMENT = re.compile(r"^[A-Z][a-z]?$")
_RE_INDEX_SPEC = re.compile(r"^\d+,\d+")
_MAX_RPC_BYTES = 32 * 1024 * 1024  # 32 MB safety cap


class _RpcFrameError(Exception):
    def __init__(self, code: int, message: str, framing: str) -> None:
        super().__init__(message)
        self.code = code
        self.framing = framing


def _reject_flag_token(val: str, field: str) -> str:
    s = val.strip()
    if not s or s.startswith("-"):
        raise ValueError(f"Invalid value for '{field}': cannot be empty or start with '-'.")
    return s


class _WarmMcpCyclesWorker:
    """Compat wrapper delegating MCP warm Cycles renders to ``WarmCyclesService``."""

    def __init__(self) -> None:
        from atmos_studio.render.service import WarmCyclesService

        self._svc = WarmCyclesService()
        self._worker = self._svc._worker

    def render_blocking(
        self,
        in_path: Path,
        out_path: Path,
        *,
        style: str | None = None,
        view: str | None = None,
        atom_style: str | None = None,
        finish: str | None = None,
        palette: str | None = None,
        bonds: str | None = None,
        polyhedra: str | None = None,
        dimers: str | None = None,
        crop_z: str | None = None,
        no_cell: bool = False,
        legend: bool = False,
        background: str | None = None,
        resolution: list[int] | tuple[int, int] | None = None,
        samples: int | None = None,
    ) -> dict[str, Any]:
        from atmos_studio.render.request import RenderRequest

        self._svc._worker = self._worker
        res_t = (int(resolution[0]), int(resolution[1])) if resolution is not None else None
        req = RenderRequest(
            input_path=Path(in_path).expanduser().resolve(),
            out_path=Path(out_path).expanduser().resolve(),
            style=style,
            view=view,
            atom_style=atom_style,
            finish=finish,
            palette=palette,
            bonds=bonds,
            polyhedra=polyhedra,
            dimers=dimers,
            crop_z=crop_z,
            no_cell=bool(no_cell),
            legend=bool(legend),
            background=background,
            resolution=res_t,
            samples=int(samples) if samples is not None else None,
        )
        return self._svc.render_request(req)

    def render_request(self, req: Any) -> dict[str, Any]:
        self._svc._worker = self._worker
        return self._svc.render_request(req)

    def shutdown(self) -> None:
        self._svc._worker = self._worker
        self._svc.shutdown()


def _shutdown_warm_render_worker() -> None:
    from atmos_studio.render.service import shutdown_shared_cycles_service

    shutdown_shared_cycles_service()


def _get_warm_render_worker() -> Any:
    from atmos_studio.render.service import get_shared_cycles_service

    return get_shared_cycles_service()


def _tool_atmos_render(args: dict[str, Any]) -> list[dict[str, Any]]:
    from atmos_studio.render.request import RenderRequest

    req = RenderRequest.from_mcp_args(args)
    assert req.out_path is not None
    req.out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    worker = _get_warm_render_worker()
    worker.render_request(req)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    summary = {"status": "ok", "output": str(req.out_path), "elapsed_ms": elapsed_ms}
    content: list[dict[str, Any]] = []
    if bool(args.get("return_image", False)) and req.out_path.is_file():
        b64 = base64.b64encode(req.out_path.read_bytes()).decode("ascii")
        content.append({"type": "image", "data": b64, "mimeType": "image/png"})
    content.append({"type": "text", "text": json.dumps(summary, separators=(",", ":"))})
    return content



def _tool_atmos_validate(args: dict[str, Any]) -> list[dict[str, Any]]:
    from atmos_studio.core.project import check_project, is_project_path

    raw_paths = args.get("paths")
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError("Missing required non-empty array argument 'paths'.")
    kind = str(args.get("kind", "auto") or "auto")
    strict = bool(args.get("strict", False))
    results: list[dict[str, Any]] = []
    all_ok = True
    for raw in raw_paths:
        p = Path(str(raw)).expanduser().resolve()
        if not p.is_file():
            all_ok = False
            results.append({"path": str(p), "ok": False, "error": "File not found"})
            continue
        if kind == "project" or (kind == "auto" and is_project_path(p)):
            try:
                _project, _src, _frames, warnings = check_project(p, strict=strict)
            except (ValueError, OSError) as exc:  # ProjectError is a ValueError
                all_ok = False
                results.append({"path": str(p), "ok": False, "error": str(exc)})
                continue
            entry: dict[str, Any] = {"path": str(p), "ok": True, "kind": "project"}
            if warnings:
                entry["warnings"] = warnings
            results.append(entry)
            continue
        try:
            validate_file(p, kind=kind)
            results.append({"path": str(p), "ok": True})
        except (SchemaValidationError, ValueError, json.JSONDecodeError) as exc:
            all_ok = False
            results.append({"path": str(p), "ok": False, "error": str(exc)})
    return [{"type": "text", "text": json.dumps({"ok": all_ok, "results": results}, separators=(",", ":"))}]


def _build_molecule_neutral(params: dict[str, Any]) -> dict[str, Any]:
    """Create a fresh neutral structure dict from a fragment key, SMILES string, or raw coords."""
    import numpy as np

    box_raw = params.get("box")
    frag_key = params.get("fragment") or params.get("key")
    smiles_raw = params.get("smiles")
    formal_charge = int(params.get("formal_charge", 0))
    spin_mult = int(params.get("spin_multiplicity", 1))
    source_tag = "molecule"

    if frag_key is not None and str(frag_key).strip():
        from atmos_studio.core.fragments import get_fragment

        frag = get_fragment(str(frag_key).strip())
        symbols = list(frag.symbols)
        pos_arr = np.asarray(frag.positions, dtype=np.float64).reshape(-1, 3)
        formal_charge = int(frag.formal_charge)
        spin_mult = int(frag.spin_multiplicity)
        source_tag = f"fragment:{frag.key}"
    elif smiles_raw is not None and str(smiles_raw).strip():
        from atmos_studio.core.relax_worker import build_smiles_3d

        opt = str(params.get("optimize") or params.get("optimizer") or "mmff94").strip().lower()
        res = build_smiles_3d(str(smiles_raw).strip(), optimize=opt)
        symbols = list(res.symbols)
        pos_arr = np.asarray(res.positions, dtype=np.float64).reshape(-1, 3)
        formal_charge = int(res.formal_charge)
        spin_mult = int(res.spin_multiplicity)
        source_tag = f"smiles:{res.canonical_smiles}"
    elif params.get("symbols") and params.get("positions"):
        symbols = [str(s) for s in params["symbols"]]
        pos_arr = np.asarray(params["positions"], dtype=np.float64).reshape(-1, 3)
        if len(symbols) != len(pos_arr):
            raise ValueError("build_molecule: 'symbols' and 'positions' must have the same length.")
    else:
        raise ValueError("build_molecule requires 'fragment' (or 'key'), 'smiles', or 'symbols'+'positions'.")

    if len(symbols) == 0:
        raise ValueError("build_molecule produced 0 atoms.")
    if not np.isfinite(pos_arr).all():
        raise ValueError("build_molecule: 'positions' must contain finite numbers.")

    # Center coordinates around origin (or center of requested orthorhombic box)
    centroid = np.mean(pos_arr, axis=0)
    pos_arr = pos_arr - centroid
    has_cell = False
    cell = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    pbc = [False, False, False]
    if box_raw is not None:
        if isinstance(box_raw, (int, float)) and not isinstance(box_raw, bool):
            bx = by = bz = float(box_raw)
        elif isinstance(box_raw, (list, tuple)) and len(box_raw) == 3:
            bx, by, bz = (float(box_raw[0]), float(box_raw[1]), float(box_raw[2]))
        else:
            raise ValueError(f"build_molecule 'box' must be a number or [a, b, c], got {box_raw!r}")
        if not (math.isfinite(bx) and math.isfinite(by) and math.isfinite(bz)) or min(bx, by, bz) <= 0.0:
            raise ValueError(f"build_molecule 'box' lengths must be positive finite numbers, got {box_raw!r}")
        has_cell = True
        cell = [[bx, 0.0, 0.0], [0.0, by, 0.0], [0.0, 0.0, bz]]
        pbc = [True, True, True]
        pos_arr = pos_arr + np.array([0.5 * bx, 0.5 * by, 0.5 * bz], dtype=np.float64)

    n_at = len(symbols)
    return {
        "schema_version": 1,
        "source": source_tag,
        "symbols": symbols,
        "positions": [[round(float(c), 6) for c in row] for row in pos_arr.tolist()],
        "uids": list(range(n_at)),
        "next_uid": n_at,
        "cell": cell,
        "pbc": pbc,
        "has_cell": has_cell,
        "origin": [0.0, 0.0, 0.0],
        "formal_charge": formal_charge,
        "spin_multiplicity": spin_mult,
    }


def _build_slab_neutral(params: dict[str, Any], cur: dict[str, Any] | None) -> tuple[dict[str, Any], str]:
    """Build an element slab or cleave a custom bulk crystal via ``core.slab_builder``."""
    from atmos_studio.core.slab_builder import build_element_slab, cleave_custom_bulk_slab

    element = params.get("element")
    bulk_path_raw = params.get("bulk_path")
    hkl = params.get("hkl", (1, 1, 1) if element else (1, 1, 0))
    layers = int(params.get("layers", 4))
    nx = int(params["nx"]) if params.get("nx") is not None else None
    ny = int(params["ny"]) if params.get("ny") is not None else None
    min_size = float(params["min_size"]) if params.get("min_size") is not None else None
    vacuum = float(params.get("vacuum", 12.0))
    fix_bottom = int(params.get("fix_bottom_layers", 0))
    center = bool(params.get("center", True))

    if element is not None and str(element).strip():
        neutral, preview = build_element_slab(
            str(element).strip(),
            hkl=hkl,
            layers=layers,
            nx=nx,
            ny=ny,
            min_size=min_size,
            vacuum=vacuum,
            a=float(params["a"]) if params.get("a") is not None else None,
            c=float(params["c"]) if params.get("c") is not None else None,
            orthogonal=bool(params.get("orthogonal", False)),
            fix_bottom_layers=fix_bottom,
            center=center,
        )
        return neutral, preview.summary

    if bulk_path_raw is not None and str(bulk_path_raw).strip():
        bulk_struct = _load_structure_payload(_resolve_existing_file(bulk_path_raw, "bulk_path"))
    elif cur is not None:
        bulk_struct = cur
    else:
        raise ValueError("build_slab requires 'element', 'bulk_path', or an input 'path' bulk crystal.")

    neutral, preview = cleave_custom_bulk_slab(
        bulk_struct,
        hkl=hkl,
        layers=layers,
        nx=nx,
        ny=ny,
        min_size=min_size,
        vacuum=vacuum,
        termination_index=int(params.get("termination_index", 0)),
        z_shift=float(params["z_shift"]) if params.get("z_shift") is not None else None,
        fix_bottom_layers=fix_bottom,
        center=center,
    )
    return neutral, preview.summary


_GENESIS_EDIT_KINDS = frozenset({"build_slab", "build_molecule", "build_polymer", "pack", "assemble_sandwich"})


def _tool_atmos_edit(args: dict[str, Any]) -> list[dict[str, Any]]:
    from atmos_studio.convert import export_structure_file, read_structure_frames
    from atmos_studio.core.edit_journal import (
        EditOp,
        apply_edit_op,
        edit_ops_to_dicts,
        replay_edit_journal_with_diagnostics,
    )
    from atmos_studio.core.edit_proposal import propose_edits
    from atmos_studio.core.energy_labels import has_labels
    from atmos_studio.core.packer import pack_into_structure, pack_new_box
    from atmos_studio.core.project import (
        evaluate_project,
        hill_formula,
        is_project_path,
        read_unit_frames,
        rebase_project,
        resolve_frame_index,
        save_project,
    )
    from atmos_studio.core.relax_worker import RelaxWorkerError, run_quick_relax
    from atmos_studio.core.spatial import (
        acknowledge_bridge_stop,
        bridge_dir,
        clear_approval_state,
        is_gui_alive,
        read_bridge_control,
        wait_for_approval,
        write_approval_request,
    )

    ops_raw = args.get("ops")
    if not isinstance(ops_raw, list) or not ops_raw:
        raise ValueError("Missing required non-empty array argument 'ops'.")

    raw_in = str(args.get("path") or "").strip()
    in_path: Path | None = _resolve_existing_file(raw_in, "path") if raw_in else None
    strict = bool(args.get("strict", False))
    index = int(args.get("index", -1))
    sync_gui = bool(args.get("sync_gui", False))
    wait_approval = bool(args.get("wait_approval", False))
    out_raw = args.get("out")
    out_path = Path(str(out_raw)).expanduser().resolve() if out_raw else None

    if in_path is None:
        first_op = ops_raw[0]
        first_kind = str(first_op.get("kind") or "").strip().lower() if isinstance(first_op, dict) else ""
        if first_kind not in _GENESIS_EDIT_KINDS:
            raise ValueError(
                f"'path' may be omitted only when ops[0].kind is a genesis op ({sorted(_GENESIS_EDIT_KINDS)}), "
                f"got {first_kind!r}."
            )
        if out_path is None:
            raise ValueError("Genesis 'atmos_edit' without 'path' requires an explicit 'out' path.")
        if is_project_path(out_path):
            raise ValueError("Genesis 'atmos_edit' without 'path' requires a structure 'out' path (not .atmos.json).")
    else:
        if not is_project_path(in_path) and out_path is None:
            raise ValueError("Non-project 'atmos_edit' requires an explicit 'out' path.")
        if out_path is not None and is_project_path(out_path) and not is_project_path(in_path):
            raise ValueError(
                f"Cannot write non-project edit output to project file {out_path}; "
                "pass a .atmos.json input or use a structure output path."
            )

    proj_obj: dict[str, Any] | None = None
    cur: dict[str, Any] | None = None
    if in_path is not None:
        if is_project_path(in_path):
            ev = evaluate_project(in_path, verify_hash=strict, strict_style=strict)
            proj_obj = dict(ev.project)
            unit_frames = read_unit_frames(ev.source_path, proj_obj["source"].get("type_map"))
            f_idx = resolve_frame_index(int(proj_obj["source"].get("frame_index", 0)), len(unit_frames))
            cur = dict(unit_frames[f_idx])
            if proj_obj.get("edit_journal"):
                off_layers = frozenset(proj_obj.get("disabled_layers") or ())
                has_disabled = bool(off_layers) or any(
                    isinstance(o, dict) and o.get("enabled") is False for o in proj_obj["edit_journal"]
                )
                cur, _, _ = replay_edit_journal_with_diagnostics(
                    cur,
                    proj_obj["edit_journal"],
                    strict=(not has_disabled),
                    disabled_layers=off_layers,
                )
        elif in_path.suffix.lower() == ".json":
            loaded = json.loads(in_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                if not loaded:
                    raise ValueError(f"Empty JSON trajectory list: {in_path}")
                cur = dict(loaded[index])
            else:
                cur = dict(loaded)
        else:
            frames = read_structure_frames(in_path)
            if not frames:
                raise ValueError(f"No structure frames in {in_path}")
            cur = dict(frames[index])

    existing_ids: set[str] = {
        str(op.get("id") or "")
        for op in ((proj_obj or {}).get("edit_journal") or ())
        if isinstance(op, dict) and str(op.get("id") or "").strip()
    }

    def _alloc_edit_id() -> str:
        n = 1
        while f"edit_{n}" in existing_ids:
            n += 1
        eid = f"edit_{n}"
        existing_ids.add(eid)
        return eid

    def _paused_reply(step_idx: int, ctrl: dict[str, Any], applied: list[str]) -> list[dict[str, Any]]:
        if ctrl.get("stop_requested"):
            acknowledge_bridge_stop()
        return [
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "ok": False,
                        "paused_by_user": True,
                        "stopped_at_op": step_idx,
                        "ops_applied": applied,
                        "user_note": str(ctrl.get("note") or ""),
                        "selected_atoms": list(ctrl.get("selected_atoms") or []),
                    },
                    separators=(",", ":"),
                ),
            }
        ]

    applied_kinds: list[str] = []
    new_journal_ops: list[dict[str, Any]] = []
    notes_out: list[str] = []
    had_labels = cur is not None and has_labels(cur)

    for k, raw_op in enumerate(ops_raw):
        ctrl = read_bridge_control()
        if ctrl["stop_requested"] or ctrl["paused"]:
            return _paused_reply(k, ctrl, applied_kinds)

        if not isinstance(raw_op, dict) or not str(raw_op.get("kind") or "").strip():
            raise ValueError(f"ops[{k}] must be an object with 'kind'.")
        kind = str(raw_op["kind"]).strip().lower()
        params = dict(raw_op.get("params") or {})

        if kind == "build_slab":
            if proj_obj is not None and (out_path is None or is_project_path(out_path)):
                raise ValueError(
                    "'build_slab' cannot target a .atmos.json project output; pass a structure 'out' path."
                )
            cur, slab_summary = _build_slab_neutral(params, cur)
            notes_out.append(slab_summary)
            applied_kinds.append("build_slab")
        elif kind == "build_molecule":
            if proj_obj is not None and (out_path is None or is_project_path(out_path)):
                raise ValueError(
                    "'build_molecule' cannot target a .atmos.json project output; pass a structure 'out' path."
                )
            cur = _build_molecule_neutral(params)
            applied_kinds.append("build_molecule")
        elif kind == "build_polymer":
            if proj_obj is not None and (out_path is None or is_project_path(out_path)):
                raise ValueError(
                    "'build_polymer' cannot target a .atmos.json project output; pass a structure 'out' path."
                )
            from atmos_studio.core.polymer_builder import build_polymer_box

            has_comps = params.get("components") is not None
            has_single = ("chain" in params) or ("count" in params)
            if has_comps and has_single:
                raise ValueError("build_polymer accepts either 'components' or 'chain'/'count', not both.")
            comps = params.pop("components", None)
            if comps is None:
                chain_single = params.pop("chain", None)
                if chain_single is None:
                    raise ValueError("build_polymer requires params.components or params.chain")
                cnt_single = params.pop("count", 1)
                comps = [{"chain": chain_single, "count": cnt_single}]
            poly_res = build_polymer_box(comps, **params)
            cur = poly_res.structure
            notes_out.append(poly_res.summary)
            if poly_res.warning:
                notes_out.append(poly_res.warning)
            applied_kinds.append("build_polymer")
        elif kind == "hydroxylate_slab":
            if proj_obj is not None and (out_path is None or is_project_path(out_path)):
                raise ValueError(
                    "'hydroxylate_slab' cannot target a .atmos.json project output; pass a structure 'out' path."
                )
            if cur is None:
                raise ValueError("'hydroxylate_slab' requires an existing structure or a prior build_slab op.")
            from atmos_studio.core.slab_builder import hydroxylate_slab

            cur, hyd_res = hydroxylate_slab(cur, **params)
            notes_out.append(hyd_res.summary)
            if hyd_res.warning:
                notes_out.append(hyd_res.warning)
            applied_kinds.append("hydroxylate_slab")
        elif kind == "assemble_sandwich":
            if proj_obj is not None and (out_path is None or is_project_path(out_path)):
                raise ValueError(
                    "'assemble_sandwich' cannot target a .atmos.json project output; pass a structure 'out' path."
                )
            from atmos_studio.core.slab_builder import assemble_sandwich

            bot_path_raw = params.pop("bottom_slab_path", None)
            film_path_raw = params.pop("film_path", None)
            top_path_raw = params.pop("top_slab_path", None)
            if bot_path_raw is not None and str(bot_path_raw).strip():
                bot_struct = _load_structure_payload(_resolve_existing_file(bot_path_raw, "bottom_slab_path"))
            elif cur is not None:
                bot_struct = cur
            else:
                raise ValueError("assemble_sandwich requires 'bottom_slab_path' or a current slab structure.")
            if film_path_raw is None or not str(film_path_raw).strip():
                raise ValueError("assemble_sandwich requires 'film_path'.")
            film_struct = _load_structure_payload(_resolve_existing_file(film_path_raw, "film_path"))
            top_struct = (
                _load_structure_payload(_resolve_existing_file(top_path_raw, "top_slab_path"))
                if (top_path_raw is not None and str(top_path_raw).strip())
                else None
            )
            cur, sand_res = assemble_sandwich(bot_struct, film_struct, top_slab=top_struct, **params)
            notes_out.append(sand_res.summary)
            if sand_res.warning:
                notes_out.append(sand_res.warning)
            applied_kinds.append("assemble_sandwich")
        elif kind == "pack":
            if proj_obj is not None and (out_path is None or is_project_path(out_path)):
                raise ValueError(
                    "'pack' on a .atmos.json project cannot target a .atmos.json output because packing creates "
                    "new molecules that cannot be stored as an L1 edit_journal op; pass a structure 'out' path."
                )
            comps = params.pop("components", None)
            if not comps:
                raise ValueError("pack requires params.components")
            if cur is not None and cur.get("has_cell") and "box_size" not in params and "density_g_cm3" not in params:
                pack_res = pack_into_structure(cur, comps, **params)
            else:
                if "z_min" in params or "z_max" in params:
                    if "z_range" in params:
                        raise ValueError("pack: specify either 'z_range' or 'z_min'/'z_max', not both.")
                    z_lo_p = params.pop("z_min", None)
                    z_hi_p = params.pop("z_max", None)
                    if z_lo_p is None or z_hi_p is None:
                        raise ValueError("pack into a new box requires both 'z_min' and 'z_max' (or 'z_range').")
                    params["z_range"] = (z_lo_p, z_hi_p)
                pack_res = pack_new_box(comps, **params)
            cur = pack_res.structure
            notes_out.append(pack_res.summary)
            if pack_res.warning:
                notes_out.append(pack_res.warning)
            applied_kinds.append("pack")
        elif kind == "relax":
            if cur is None:
                raise ValueError("'relax' requires an existing structure or a prior genesis op.")
            backend = str(params.pop("backend", "ase_emt"))
            cancel_ev = threading.Event()
            done_ev = threading.Event()
            stopped_by_ctrl: list[dict[str, Any]] = []

            def _watch_stop(
                done_flag: threading.Event,
                cancel_flag: threading.Event,
                out_list: list[dict[str, Any]],
            ) -> None:
                while not done_flag.wait(0.15):
                    c = read_bridge_control()
                    if c["stop_requested"] or c["paused"]:
                        out_list.append(c)
                        cancel_flag.set()
                        return

            watcher = threading.Thread(
                target=_watch_stop,
                args=(done_ev, cancel_ev, stopped_by_ctrl),
                daemon=True,
            )
            watcher.start()
            try:
                rel = run_quick_relax(cur, backend=backend, cancel_event=cancel_ev, **params)
            except RelaxWorkerError as exc:
                if exc.error_kind == "cancelled" and stopped_by_ctrl:
                    return _paused_reply(k, stopped_by_ctrl[-1], applied_kinds)
                raise
            finally:
                done_ev.set()
                watcher.join(timeout=1.0)
            if stopped_by_ctrl:
                return _paused_reply(k, stopped_by_ctrl[-1], applied_kinds)
            if rel.op_params is not None:
                op_params = dict(rel.op_params)
                if "uid_positions" in op_params and "uids" not in op_params and isinstance(op_params["uid_positions"], dict):
                    up = op_params.pop("uid_positions")
                    op_params["uids"] = [int(u) for u in up]
                    op_params["positions"] = [list(v) for v in up.values()]
                op_res = apply_edit_op(cur, EditOp(id=_alloc_edit_id(), kind="set_positions", params=op_params))
                cur = op_res.structure
                new_journal_ops.extend(edit_ops_to_dicts([op_res.op]))
            applied_kinds.append(f"relax:{backend}")
        else:
            if cur is None:
                raise ValueError(f"Edit op {kind!r} requires an existing structure or a prior genesis op.")
            prop = propose_edits(cur, [{"kind": kind, "params": params}])
            cur = prop.after
            rekeyed = [
                EditOp(id=_alloc_edit_id(), kind=op.kind, params=op.params, layer=op.layer, enabled=op.enabled)
                for op in prop.ops
            ]
            new_journal_ops.extend(edit_ops_to_dicts(rekeyed))
            applied_kinds.extend(op.kind for op in rekeyed)

    assert cur is not None
    if had_labels and not has_labels(cur):
        notes_out.append("Source energy/forces removed: they do not describe the edited structure")
    diag = diagnose_structure(cur)
    if strict and diag.get("status") == "error":
        raise ValueError(f"Strict edit validation failed: {diag.get('issues')}")

    syms = [str(s) for s in cur.get("symbols") or []]
    formula = hill_formula(syms)
    approval_status: str | None = None
    user_note = ""
    user_selected: list[int] = []

    if wait_approval:
        if not is_gui_alive():
            approval_status = "skipped_no_gui"
        else:
            req_id = uuid.uuid4().hex[:12]
            stage_path = bridge_dir() / f"pending_{req_id}.json"
            proposal_summary = f"{', '.join(applied_kinds)} -> {formula} ({len(syms)} atoms)"
            if notes_out:
                proposal_summary = f"{notes_out[-1]} ({', '.join(applied_kinds)})"
            try:
                stage_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(stage_path, cur)
                write_approval_request(
                    req_id,
                    summary=proposal_summary,
                    ops=applied_kinds,
                    before_path=in_path,
                    after_path=stage_path,
                    diagnostics=diag,
                )
                decision = wait_for_approval(req_id, timeout_s=120.0)
            finally:
                clear_approval_state(req_id=req_id)
                try:
                    stage_path.unlink(missing_ok=True)
                except OSError:
                    pass
            approval_status = str(decision.get("status") or "rejected")
            user_note = str(decision.get("note") or "")
            user_selected = list(decision.get("selected_atoms") or [])
            if approval_status != "approved":
                return [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "ok": False,
                                "approval": approval_status,
                                "ops_applied": applied_kinds,
                                "atom_count": len(syms),
                                "formula": formula,
                                "user_note": user_note,
                                "selected_atoms": user_selected,
                            },
                            separators=(",", ":"),
                        ),
                    }
                ]

    written_path: Path | None = None
    if out_path is not None and is_project_path(out_path):
        assert proj_obj is not None and in_path is not None
        journal = list(proj_obj.get("edit_journal") or [])
        journal.extend(new_journal_ops)
        proj_obj["edit_journal"] = journal
        if out_path != in_path:
            proj_obj = rebase_project(proj_obj, in_path, out_path)
        save_project(out_path, proj_obj)
        written_path = out_path
    elif out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.suffix.lower() == ".json":
            atomic_write_json(out_path, cur)
        else:
            export_structure_file(out_path, cur, scope="displayed")
        written_path = out_path
    elif proj_obj is not None and in_path is not None:
        journal = list(proj_obj.get("edit_journal") or [])
        journal.extend(new_journal_ops)
        proj_obj["edit_journal"] = journal
        save_project(in_path, proj_obj)
        written_path = in_path

    sync_written = False
    if sync_gui and written_path is not None:
        write_live_sync_trigger(written_path)
        sync_written = True

    summary: dict[str, Any] = {
        "ok": True,
        "input": str(in_path) if in_path is not None else None,
        "output": str(written_path) if written_path is not None else None,
        "ops_applied": applied_kinds,
        "atom_count": len(syms),
        "formula": formula,
        "diagnostics": diag,
    }
    if notes_out:
        summary["notes"] = notes_out
    if approval_status is not None:
        summary["approval"] = approval_status
        if user_note:
            summary["user_note"] = user_note
    if sync_written:
        summary["sync_gui"] = True
    return [{"type": "text", "text": json.dumps(summary, separators=(",", ":"))}]


def _tool_atmos_analyze(args: dict[str, Any]) -> list[dict[str, Any]]:
    from atmos_studio.convert import read_structure_frames
    from atmos_studio.core.analysis import (
        compute_acna,
        compute_cn_histogram,
        compute_displacement,
        compute_msd,
        compute_neb_profile,
        compute_rdf,
    )
    from atmos_studio.core.measurements import summarize_structure_geometry
    from atmos_studio.core.project import evaluate_project, is_project_path

    in_path = _resolve_existing_file(args.get("path"), "path")
    kind = str(args.get("kind") or "cn").strip().lower()
    index = int(args.get("index", -1))

    if kind == "work_function":
        from atmos_studio.core.isosurface import load_volumetric_grid
        from atmos_studio.core.volumetric_ops import compute_work_function, planar_average

        grid = load_volumetric_grid(in_path)
        prof = planar_average(grid, axis=str(args.get("axis") or "c"))
        frames = read_structure_frames(in_path)
        wf = compute_work_function(prof, structure=frames[index] if frames else None)
        wf_summary = (
            f"Φ={wf.work_function_ev:.3f} eV (E_vac={wf.vacuum_level_ev:.3f} eV, E_F={wf.fermi_ev:.3f} eV)"
            if wf.work_function_ev is not None and wf.fermi_ev is not None
            else f"E_vac={wf.vacuum_level_ev:.3f} eV"
        )
        out = {
            "ok": True,
            "kind": "work_function",
            "vacuum_ev": float(wf.vacuum_level_ev),
            "fermi_ev": float(wf.fermi_ev) if wf.fermi_ev is not None else None,
            "work_function_ev": float(wf.work_function_ev) if wf.work_function_ev is not None else None,
            "summary": wf_summary,
            **wf.to_dict(),
        }
        return [{"type": "text", "text": json.dumps(out, separators=(",", ":"))}]

    if is_project_path(in_path):
        ev = evaluate_project(in_path)
        frames = [ev.structure]
        payload = ev.structure
    elif in_path.suffix.lower() == ".json":
        loaded = json.loads(in_path.read_text(encoding="utf-8"))
        frames = [dict(x) for x in loaded] if isinstance(loaded, list) else [dict(loaded)]
        payload = frames[index]
    else:
        frames = read_structure_frames(in_path)
        if not frames:
            raise ValueError(f"No structure frames in {in_path}")
        for fr in frames:
            if "energy" not in fr and fr.get("energy_ev") is not None:
                fr["energy"] = fr["energy_ev"]
        payload = frames[index]

    if kind == "cn":
        res = compute_cn_histogram(payload)
        out = {
            "ok": True,
            "kind": "cn",
            "mean_cn": round(float(res.mean_cn), 4),
            "bins": list(res.bins),
            "counts": list(res.counts),
            "histogram": {str(b): int(c) for b, c in zip(res.bins, res.counts)},
            "cn": {str(b): int(c) for b, c in zip(res.bins, res.counts)},
            "summary": res.summary,
        }
    elif kind == "rdf":
        res = compute_rdf(
            payload if len(frames) == 1 else None,
            frames=frames if len(frames) > 1 else None,
            r_max=float(args.get("r_max", 6.0)),
            n_bins=int(args.get("n_bins", 120)),
            pair=args.get("pair"),
        )
        out = {
            "ok": True,
            "kind": "rdf",
            "periodic": bool(res.periodic),
            "n_frames": int(res.n_frames),
            "r": [round(float(x), 4) for x in res.r.tolist()],
            "g_r": [round(float(x), 4) for x in res.g_r.tolist()],
            "coord_r": [round(float(x), 4) for x in res.coord_r.tolist()],
            "summary": res.summary,
        }
    elif kind == "acna":
        res = compute_acna(payload)
        out = {
            "ok": True,
            "kind": "acna",
            "counts": {res.labels[k]: int(v) for k, v in res.counts.items()},
            "fractions": {res.labels[k]: round(float(v), 4) for k, v in res.fractions.items()},
            "summary": res.summary,
        }
    elif kind == "msd":
        raw_dt = args.get("dt_fs")
        dt_val = float(raw_dt) if raw_dt is not None else None
        if dt_val is not None:
            if not math.isfinite(dt_val) or dt_val <= 0.0:
                raise ValueError(f"'dt_fs' must be positive and finite, got {raw_dt!r}.")
            res = compute_msd(frames, dt_fs=dt_val)
            diff_map = {str(k): float(v) for k, v in res.diffusion_cm2_per_s.items()}
            out = {
                "ok": True,
                "kind": "msd",
                "dt_fs": dt_val,
                "diffusion_cm2_s": dict(diff_map),
                "diffusion_cm2_per_s": diff_map,
                "summary": res.summary,
            }
        else:
            res = compute_msd(frames)
            out = {
                "ok": True,
                "kind": "msd",
                "dt_fs": None,
                "diffusion_cm2_s": None,
                "diffusion_cm2_per_s": None,
                "note": "Pass dt_fs (fs/frame) to convert MSD slope into physical diffusion_cm2_per_s.",
                "summary": res.summary,
            }
    elif kind == "displacement":
        ref_raw = args.get("ref_path")
        ref = read_structure_frames(_resolve_existing_file(ref_raw, "ref_path"))[0] if ref_raw else frames[0]
        res = compute_displacement(ref, payload)
        out = {
            "ok": True,
            "kind": "displacement",
            "rmsd": round(float(res.rmsd), 5),
            "max_disp": round(float(res.max_disp), 5),
            "mean_disp": round(float(res.mean_disp), 5),
            "summary": res.summary,
        }
    elif kind == "neb":
        res = compute_neb_profile(frames)
        out = {
            "ok": True,
            "kind": "neb",
            "forward_barrier_ev": round(float(res.forward_barrier), 5),
            "reverse_barrier_ev": round(float(res.reverse_barrier), 5),
            "reaction_energy_ev": round(float(res.reaction_energy), 5),
            "summary": res.summary,
        }
    elif kind == "geometry":
        syms = [str(s) for s in payload.get("symbols") or []]
        pos = payload.get("positions") or []
        cell = payload.get("cell") if payload.get("has_cell") else None
        out = {
            "ok": True,
            "kind": "geometry",
            "geometry": summarize_structure_geometry(syms, pos, cell, pbc=payload.get("pbc") or (True, True, True)),
            "diagnostics": diagnose_structure(payload),
            "summary": f"{len(syms)} atoms",
        }
    else:
        raise ValueError(f"Unsupported analysis kind: {kind!r}")
    return [{"type": "text", "text": json.dumps(out, separators=(",", ":"))}]


def _resolve_mcp_style_dict(raw_style: Any) -> dict[str, Any] | None:
    if raw_style is None or not str(raw_style).strip():
        return None
    from atmos_studio.render.resolve import resolve_style_spec

    style_dict, _path, _mod = resolve_style_spec(str(raw_style).strip())
    return style_dict


def _tool_atmos_compose(args: dict[str, Any]) -> list[dict[str, Any]]:
    raw_source = args.get("source")
    src_list = [str(s).strip() for s in (raw_source if isinstance(raw_source, list) else [raw_source or ""])]
    if not src_list or not all(src_list):
        raise ValueError("Missing required argument 'source'.")
    sources = [Path(s).expanduser().resolve() for s in src_list]
    for src in sources:
        if not src.exists():
            raise FileNotFoundError(f"Source not found: {src}")
        if len(sources) > 1 and not src.is_file():
            raise ValueError(f"A 'source' array must list files only, got a directory: {src}")
    src_path = sources[0]
    load_opts = {**_lammps_options(args), "unwrap": bool(args.get("unwrap")), "no_wrap": bool(args.get("no_wrap"))}
    show_legend = bool(args["legend"]) if args.get("legend") is not None else None
    crop_z = str(args.get("crop_z") or "auto")
    align_z = str(args.get("align_z") or "none")
    display = AtomDisplay(**atom_display_kwargs(args))
    out_raw = str(args.get("out") or "").strip()
    if not out_raw:
        raise ValueError("Missing required argument 'out'.")
    out_path = Path(out_raw).expanduser().resolve()

    engine = str(args.get("engine") or "fast").strip().lower()
    if engine not in ("fast", "cycles"):
        raise ValueError(f"Invalid 'engine': {engine!r} (expected 'fast' or 'cycles').")
    style_dict = _resolve_mcp_style_dict(args.get("style"))
    default_samples = int((style_dict.get("render") or {}).get("samples", 32)) if isinstance(style_dict, dict) else 32
    samples = int(args["samples"]) if args.get("samples") is not None else default_samples
    if samples < 1 or samples > 512:
        raise ValueError("samples must be in [1, 512].")

    if out_path.suffix.lower() in VIDEO_EXTS:
        if bool(args.get("top_side", False)):
            raise ValueError("top_side writes a still figure; use a .png or .pdf 'out' path.")
        if len(sources) > 1:
            raise ValueError("Video export takes a single trajectory file or directory.")
        res = compose_trajectory_video(
            src_path,
            out_path,
            fps=int(args["fps"]) if args.get("fps") is not None else None,
            stride=int(args.get("stride", 1)),
            type_map=str(args.get("type_map") or "") or None,
            style=style_dict,
            view_preset=str(args.get("view") or "iso"),
            dark_backdrop=bool(args.get("dark", False)),
            title=str(args.get("title") or "") or None,
            engine=engine,
            samples=samples,
        )
    elif bool(args.get("top_side", False)):
        from atmos_studio.core.composer import collect_panel_candidates

        if len(sources) > 1 or align_z != "none":
            raise ValueError("top_side takes a single source and no align_z.")
        scanned = collect_panel_candidates(
            src_path, filter_ok=False, max_scan=1 if src_path.is_file() else 64, **load_opts
        )
        if not scanned["accepted"]:
            raise ValueError(f"Could not load structure for top+side composition: {src_path}")
        res = compose_top_side_figure(
            scanned["accepted"][0]["neutral"],
            out_path=out_path,
            style=style_dict,
            dark_backdrop=bool(args.get("dark", False)),
            title=str(args.get("title") or "") or None,
            engine=engine,
            samples=samples,
            crop_z=crop_z,
            display=display,
            show_legend=show_legend,
        )
    else:
        n_panels = int(args.get("n_panels") or (len(sources) if len(sources) > 1 else 4))
        if n_panels < 1 or n_panels > 12:
            raise ValueError("n_panels must be in [1, 12].")
        grid_arg = str(args.get("grid") or "auto").strip().lower()
        res = compose_multipanel_figure(
            src_path if len(sources) == 1 else sources,
            out_path=out_path,
            n_panels=n_panels,
            grid=None if grid_arg == "auto" else grid_arg,
            style=style_dict,
            view_preset=str(args.get("view") or "iso"),
            dark_backdrop=bool(args.get("dark", False)),
            filter_ok=bool(args.get("filter_ok", True)),
            title=str(args.get("title") or "") or None,
            engine=engine,
            samples=samples,
            crop_z=crop_z,
            align_z=align_z,
            display=display,
            show_legend=show_legend,
            **load_opts,
        )
    content: list[dict[str, Any]] = []
    if bool(args.get("return_image", False)) and out_path.is_file() and out_path.suffix.lower() == ".png":
        b64 = base64.b64encode(out_path.read_bytes()).decode("ascii")
        content.append({"type": "image", "data": b64, "mimeType": "image/png"})
    content.append({"type": "text", "text": json.dumps(res, separators=(",", ":"))})
    return content


def _has_gui_display() -> bool:
    """True when the current environment can host a Qt GUI window (or explicit Qt platform is configured)."""
    if sys.platform.startswith("win") or sys.platform == "darwin":
        return True
    qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if qpa in ("offscreen", "minimal", "vnc", "xcb", "wayland"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _resolve_gui_launch_command(
    *,
    path: Path | None = None,
    style: str | None = None,
    view: str | None = None,
) -> list[str]:
    """Build the argv list to launch the ATMOS Studio desktop GUI cleanly."""
    extra: list[str] = []
    if path is not None:
        extra.append(str(path))
    if style:
        extra.extend(["--style", style])
    if view:
        extra.extend(["--view", view])

    try:
        from atmos_studio.cli import _resolve_gui_exe

        exe = _resolve_gui_exe()
        if sys.platform == "darwin" and exe.suffix.lower() == ".app" and exe.is_dir():
            plist_path = exe / "Contents" / "Info.plist"
            bin_name = exe.stem
            if plist_path.is_file():
                import plistlib

                with plist_path.open("rb") as fh:
                    plist_data = plistlib.load(fh)
                raw_bin = str(plist_data.get("CFBundleExecutable") or "").strip()
                if raw_bin:
                    bin_name = raw_bin
            inner = exe / "Contents" / "MacOS" / bin_name
            if not inner.is_file():
                raise FileNotFoundError(f"macOS .app executable not found: {inner}")
            return [str(inner), *extra]
        if exe.stem.lower() in ("atmos-studio", "atmos"):
            return [str(exe), "gui", *extra]
        return [str(exe), *extra]
    except FileNotFoundError:
        pass

    if importlib.util.find_spec("PySide6") is None:
        raise RuntimeError(
            "PySide6 is not installed and no AtmosStudio executable was found. "
            "Install with 'pip install PySide6' or run 'atmos install-desktop --build-exe'."
        )
    py_exe = Path(sys.executable)
    if sys.platform.startswith("win"):
        pyw = py_exe.with_name("pythonw.exe")
        if pyw.is_file():
            py_exe = pyw
    return [str(py_exe), "-m", "atmos_studio.cli", "gui", *extra]


def _spawn_detached_gui(cmd: list[str]) -> subprocess.Popen[Any]:
    """Spawn the GUI detached from the MCP stdio pipes so JSON-RPC stdin/stdout stay isolated."""
    env = os.environ.copy()
    env["ATMOS_LAUNCHED_BY"] = "mcp"
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if sys.platform.startswith("win"):
        kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(cmd, **kwargs)


def _tool_atmos_gui(args: dict[str, Any]) -> list[dict[str, Any]]:
    from atmos_studio.core.spatial import (
        _pid_is_alive,
        _pid_looks_like_atmos_gui,
        _terminate_pid,
        acquire_gui_launch_lock,
        clear_gui_heartbeat,
        is_gui_alive,
        read_gui_heartbeat,
        release_gui_launch_lock,
        wait_for_gui_command_ack,
        write_gui_command,
    )

    raw_action = args.get("action")
    action = str(raw_action or "").strip().lower()
    if action not in ("open", "close", "focus", "status"):
        raise ValueError(f"Invalid 'action' {raw_action!r}; expected one of: open, close, focus, status.")

    raw_wait = args.get("wait_s", 8.0)
    if isinstance(raw_wait, bool):
        raise ValueError("'wait_s' must be a number in [0, 30].")
    try:
        wait_s = float(raw_wait)
    except (TypeError, ValueError) as exc:
        raise ValueError("'wait_s' must be a number in [0, 30].") from exc
    if not math.isfinite(wait_s) or wait_s < 0.0 or wait_s > 30.0:
        raise ValueError(f"'wait_s' must be finite and in [0, 30], got {raw_wait!r}.")

    force = bool(args.get("force", False))

    path_obj: Path | None = None
    if args.get("path") is not None and str(args.get("path")).strip():
        path_obj = _resolve_existing_file(args.get("path"), "path")

    style_val: str | None = None
    if args.get("style") is not None and str(args.get("style")).strip():
        s_raw = str(args.get("style")).strip()
        if s_raw.lower().endswith(".json"):
            style_val = str(_resolve_existing_file(s_raw, "style"))
        else:
            style_val = s_raw

    view_val: str | None = None
    if args.get("view") is not None and str(args.get("view")).strip():
        v_raw = str(args.get("view")).strip()
        if v_raw.lower().endswith(".json"):
            view_val = str(_resolve_existing_file(v_raw, "view"))
        else:
            view_val = v_raw

    def _reply(payload: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}]

    hb = read_gui_heartbeat()

    if action == "status":
        prof_dir = path_obj.parent if path_obj is not None else Path.cwd()
        prof_gui_mode = effective_gui_mode(load_research_profile(project_dir=prof_dir))
        if hb is None:
            return _reply(
                {
                    "action": "status",
                    "gui_alive": False,
                    "gui_mode": prof_gui_mode,
                    "pid": None,
                    "launched_by": None,
                    "active_path": None,
                    "open_documents": [],
                    "dirty_documents": [],
                    "has_unsaved_changes": False,
                }
            )
        return _reply(
            {
                "action": "status",
                "gui_alive": True,
                "gui_mode": prof_gui_mode,
                "pid": hb["pid"],
                "launched_by": hb.get("launched_by", "user"),
                "active_path": hb.get("active_path"),
                "open_documents": hb.get("open_documents", []),
                "dirty_documents": hb.get("dirty_documents", []),
                "has_unsaved_changes": bool(hb.get("has_unsaved_changes", False)),
            }
        )

    if action == "focus":
        if hb is None:
            return _reply({"action": "focus", "status": "not_running", "gui_alive": False, "pid": None})
        target_pid = int(hb["pid"])
        req_id = uuid.uuid4().hex
        write_gui_command(
            req_id,
            "focus",
            path=path_obj,
            style=style_val,
            view=view_val,
            force=force,
            target_pid=target_pid,
        )
        ack = (
            wait_for_gui_command_ack(req_id, timeout_s=wait_s, target_pid=target_pid)
            if wait_s > 0.0
            else {"status": "sent", "pid": target_pid}
        )
        return _reply(
            {
                "action": "focus",
                "status": str(ack.get("status") or "ok"),
                "gui_alive": is_gui_alive(),
                "pid": target_pid,
                "active_path": ack.get("active_path") or hb.get("active_path"),
                "dirty_documents": ack.get("dirty_documents", hb.get("dirty_documents", [])),
                "message": ack.get("message", ""),
            }
        )

    if action == "open":
        def _send_open_to_running(running_hb: dict[str, Any]) -> list[dict[str, Any]]:
            target_pid = int(running_hb["pid"])
            req_id = uuid.uuid4().hex
            write_gui_command(
                req_id,
                "open",
                path=path_obj,
                style=style_val,
                view=view_val,
                force=force,
                target_pid=target_pid,
            )
            if wait_s == 0.0:
                return _reply(
                    {
                        "action": "open",
                        "status": "sent",
                        "gui_alive": is_gui_alive(),
                        "pid": target_pid,
                        "launched": False,
                        "launched_by": running_hb.get("launched_by", "user"),
                        "active_path": str(path_obj) if path_obj else running_hb.get("active_path"),
                        "dirty_documents": running_hb.get("dirty_documents", []),
                        "message": "",
                    }
                )
            ack = wait_for_gui_command_ack(req_id, timeout_s=wait_s, target_pid=target_pid)
            ack_st = str(ack.get("status") or "ok")
            return _reply(
                {
                    "action": "open",
                    "status": "already_running" if ack_st == "ok" else ack_st,
                    "gui_alive": is_gui_alive(),
                    "pid": target_pid,
                    "launched": False,
                    "launched_by": running_hb.get("launched_by", "user"),
                    "active_path": ack.get("active_path") or (str(path_obj) if path_obj else running_hb.get("active_path")),
                    "dirty_documents": ack.get("dirty_documents", running_hb.get("dirty_documents", [])),
                    "message": ack.get("message", ""),
                }
            )

        if hb is not None:
            return _send_open_to_running(hb)

        if not _has_gui_display():
            raise RuntimeError(
                "No graphical display (DISPLAY/WAYLAND_DISPLAY) detected; cannot open desktop GUI in a headless session."
            )

        lock_p = acquire_gui_launch_lock()
        if lock_p is None:
            # Another concurrent open call is mid-launch; wait for its heartbeat instead of spawning a duplicate window
            if wait_s > 0.0:
                deadline = time.monotonic() + wait_s
                while time.monotonic() < deadline:
                    hb_now = read_gui_heartbeat()
                    if hb_now is not None:
                        if path_obj is not None or style_val or view_val:
                            return _send_open_to_running(hb_now)
                        return _reply(
                            {
                                "action": "open",
                                "status": "already_running",
                                "gui_alive": True,
                                "pid": hb_now["pid"],
                                "launched": False,
                                "launched_by": hb_now.get("launched_by", "mcp"),
                                "active_path": hb_now.get("active_path"),
                                "open_documents": hb_now.get("open_documents", []),
                            }
                        )
                    time.sleep(0.08)
            return _reply(
                {
                    "action": "open",
                    "status": "launching",
                    "gui_alive": False,
                    "pid": None,
                    "launched": False,
                    "launched_by": "mcp",
                    "active_path": str(path_obj) if path_obj else None,
                }
            )

        try:
            hb_recheck = read_gui_heartbeat()
            if hb_recheck is not None:
                return _send_open_to_running(hb_recheck)
            cmd = _resolve_gui_launch_command(path=path_obj, style=style_val, view=view_val)
            proc = _spawn_detached_gui(cmd)
            if wait_s > 0.0:
                deadline = time.monotonic() + wait_s
                while time.monotonic() < deadline:
                    hb_now = read_gui_heartbeat()
                    if hb_now is not None:
                        return _reply(
                            {
                                "action": "open",
                                "status": "opened",
                                "gui_alive": True,
                                "pid": hb_now["pid"],
                                "launched": True,
                                "launched_by": hb_now.get("launched_by", "mcp"),
                                "active_path": hb_now.get("active_path") or (str(path_obj) if path_obj else None),
                                "open_documents": hb_now.get("open_documents", []),
                            }
                        )
                    rc = proc.poll()
                    if rc is not None and rc != 0:
                        raise RuntimeError(f"ATMOS GUI exited immediately with code {rc}.")
                    time.sleep(0.08)
                hb_final = read_gui_heartbeat()
                if hb_final is not None:
                    return _reply(
                        {
                            "action": "open",
                            "status": "opened",
                            "gui_alive": True,
                            "pid": hb_final["pid"],
                            "launched": True,
                            "launched_by": hb_final.get("launched_by", "mcp"),
                            "active_path": hb_final.get("active_path") or (str(path_obj) if path_obj else None),
                            "open_documents": hb_final.get("open_documents", []),
                        }
                    )
            return _reply(
                {
                    "action": "open",
                    "status": "launching",
                    "gui_alive": False,
                    "pid": int(proc.pid),
                    "launched": True,
                    "launched_by": "mcp",
                    "active_path": str(path_obj) if path_obj else None,
                }
            )
        finally:
            release_gui_launch_lock(lock_p)

    # action == "close"
    if hb is None:
        return _reply(
            {
                "action": "close",
                "status": "not_running",
                "gui_alive": False,
                "closed": False,
                "pid": None,
                "forced": False,
            }
        )
    target_pid = int(hb["pid"])
    req_id = uuid.uuid4().hex
    write_gui_command(req_id, "close", force=force, target_pid=target_pid)
    if wait_s == 0.0:
        return _reply(
            {
                "action": "close",
                "status": "closing_requested",
                "gui_alive": _pid_is_alive(target_pid),
                "closed": False,
                "pid": target_pid,
                "forced": False,
            }
        )

    deadline = time.monotonic() + wait_s
    ack = wait_for_gui_command_ack(req_id, timeout_s=wait_s, target_pid=target_pid)
    ack_st = str(ack.get("status") or "")
    if ack_st in ("refused_unsaved", "refused_busy"):
        return _reply(
            {
                "action": "close",
                "status": ack_st,
                "gui_alive": _pid_is_alive(target_pid),
                "closed": False,
                "pid": target_pid,
                "forced": False,
                "dirty_documents": ack.get("dirty_documents", []),
                "message": ack.get("message", ""),
            }
        )
    if ack_st not in ("", "timeout", "closing", "gui_exited"):
        return _reply(
            {
                "action": "close",
                "status": ack_st,
                "gui_alive": _pid_is_alive(target_pid),
                "closed": False,
                "pid": target_pid,
                "forced": False,
                "dirty_documents": ack.get("dirty_documents", []),
                "message": ack.get("message", ""),
            }
        )
    if ack_st in ("closing", "gui_exited"):
        exit_deadline = max(deadline, time.monotonic() + 1.0)
        while time.monotonic() < exit_deadline and _pid_is_alive(target_pid):
            time.sleep(0.06)
        if not _pid_is_alive(target_pid):
            clear_gui_heartbeat(pid=target_pid)
            return _reply(
                {
                    "action": "close",
                    "status": "closed",
                    "gui_alive": False,
                    "closed": True,
                    "pid": target_pid,
                    "forced": False,
                }
            )

    if force:
        if _pid_looks_like_atmos_gui(target_pid, expected_start_token=hb.get("pid_start_token")) and _terminate_pid(
            target_pid
        ):
            kill_deadline = time.monotonic() + 2.0
            while time.monotonic() < kill_deadline and _pid_is_alive(target_pid):
                time.sleep(0.05)
            if not _pid_is_alive(target_pid):
                clear_gui_heartbeat(pid=target_pid)
                return _reply(
                    {
                        "action": "close",
                        "status": "force_closed",
                        "gui_alive": False,
                        "closed": True,
                        "pid": target_pid,
                        "forced": True,
                    }
                )
        return _reply(
            {
                "action": "close",
                "status": "force_failed",
                "gui_alive": _pid_is_alive(target_pid),
                "closed": False,
                "pid": target_pid,
                "forced": True,
                "message": "Could not verify or terminate the target GUI process.",
            }
        )

    return _reply(
        {
            "action": "close",
            "status": "timeout",
            "gui_alive": _pid_is_alive(target_pid),
            "closed": False,
            "pid": target_pid,
            "forced": False,
            "message": "GUI did not exit before timeout; pass force=true to force close.",
        }
    )


_TOOL_DISPATCH = {
    "atmos_look": _tool_atmos_look,
    "atmos_inspect": _tool_atmos_inspect,
    "atmos_patch": _tool_atmos_patch,
    "atmos_compose": _tool_atmos_compose,
    "atmos_render": _tool_atmos_render,
    "atmos_validate": _tool_atmos_validate,
    "atmos_edit": _tool_atmos_edit,
    "atmos_analyze": _tool_atmos_analyze,
    "atmos_gui": _tool_atmos_gui,
}
_TOOL_SCHEMAS = {str(t["name"]): t.get("inputSchema", {}) for t in MCP_TOOLS}


def _check_unknown_tool_args(tool_name: str, tool_args: dict[str, Any]) -> None:
    schema = _TOOL_SCHEMAS.get(tool_name, {})
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict):
        return
    valid_keys = sorted(props.keys())
    for k in tool_args.keys():
        if k not in props:
            hint = format_fuzzy_hint(str(k), valid_keys)
            raise ValueError(f"Unknown argument {k!r} for '{tool_name}'{hint}.")


def handle_rpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 MCP request dict and return a response dict (or None for notifications)."""
    if not isinstance(req, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}

    has_id = "id" in req
    raw_id = req.get("id")
    if has_id:
        valid_id = raw_id is None or (isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool))
        if not valid_id:
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request id"}}

    if req.get("jsonrpc") != "2.0" or not isinstance(req.get("method"), str) or not req.get("method"):
        if not has_id:
            return None
        return {"jsonrpc": "2.0", "id": raw_id, "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 Request"}}

    # Notifications have no 'id'
    if not has_id:
        return None

    req_id = raw_id
    method = str(req["method"])
    raw_params = req.get("params")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "params must be an object"}}

    if method == "initialize":
        client_ver = str(params.get("protocolVersion") or SUPPORTED_PROTOCOL_VERSIONS[0])
        proto_ver = client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else SUPPORTED_PROTOCOL_VERSIONS[0]
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto_ver,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "atmos-mcp", "version": str(ATMOS_VERSION)},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}

    if method == "tools/call":
        tool_name = str(params.get("name") or "")
        tool_args = params.get("arguments")
        if tool_args is None:
            tool_args = {}
        if not isinstance(tool_args, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": "Tool arguments must be a JSON object."}],
                },
            }
        fn = _TOOL_DISPATCH.get(tool_name)
        if fn is None:
            hint = format_fuzzy_hint(tool_name, sorted(_TOOL_DISPATCH.keys()))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Unknown tool: {tool_name}{hint}"},
            }
        try:
            _check_unknown_tool_args(tool_name, tool_args)
            with contextlib.redirect_stdout(sys.stderr):
                content = fn(tool_args)
            content = _maybe_attach_mcp_update_notice(content)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": content, "isError": False},
            }
        except Exception as exc:  # noqa: BLE001  # JSON-RPC tool dispatch boundary returns structured isError reply
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_rpc_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, str]:
    """Read one JSON-RPC message from ``stream`` (supports both newline JSON and Content-Length framing).

    Returns ``(parsed_dict_or_None_on_EOF, framing_mode)`` where ``framing_mode`` is
    ``"line"`` or ``"content-length"``.
    """
    while True:
        line = stream.readline()
        if not line:
            return None, "line"
        stripped = line.strip()
        if not stripped:
            continue

        # Newline-delimited JSON starts with '{' or '['
        if stripped[:1] in (b"{", b"["):
            try:
                return json.loads(stripped.decode("utf-8")), "line"
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _RpcFrameError(-32700, f"Parse error: {exc}", "line") from exc

        # Otherwise parse HTTP/LSP header block (case-insensitive, arbitrary header order)
        headers: dict[str, str] = {}
        cur = line
        while True:
            s_cur = cur.strip()
            if not s_cur:
                break
            if b":" not in s_cur:
                raise _RpcFrameError(-32600, f"Malformed header line: {s_cur!r}", "content-length")
            k_b, v_b = s_cur.split(b":", 1)
            k_low = k_b.strip().lower().decode("ascii", errors="replace")
            v_str = v_b.strip().decode("ascii", errors="replace")
            if k_low == "content-length" and k_low in headers:
                raise _RpcFrameError(-32600, "Duplicate Content-Length header", "content-length")
            headers[k_low] = v_str
            cur = stream.readline()
            if not cur:
                return None, "content-length"

        if "content-length" not in headers:
            raise _RpcFrameError(-32600, "Missing Content-Length header", "content-length")
        try:
            length = int(headers["content-length"])
        except ValueError as exc:
            raise _RpcFrameError(-32600, f"Invalid Content-Length: {headers['content-length']!r}", "content-length") from exc
        if length < 0 or length > _MAX_RPC_BYTES:
            raise _RpcFrameError(-32600, f"Content-Length out of bounds: {length}", "content-length")

        body = stream.read(length)
        if len(body) < length:
            return None, "content-length"
        try:
            return json.loads(body.decode("utf-8")), "content-length"
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _RpcFrameError(-32700, f"Parse error: {exc}", "content-length") from exc


def _write_rpc_message(stream: BinaryIO, payload: dict[str, Any], framing: str = "line") -> None:
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if framing == "content-length":
        header = f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii")
        stream.write(header + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def serve_stdio(in_stream: BinaryIO | None = None, out_stream: BinaryIO | None = None) -> int:
    """Run the blocking MCP JSON-RPC 2.0 stdio server loop."""
    warm_update_cache_async()
    inp = in_stream if in_stream is not None else sys.stdin.buffer
    out = out_stream if out_stream is not None else sys.stdout.buffer
    while True:
        try:
            msg, framing = _read_rpc_message(inp)
        except _RpcFrameError as exc:
            _write_rpc_message(
                out,
                {"jsonrpc": "2.0", "id": None, "error": {"code": exc.code, "message": str(exc)}},
                framing=exc.framing,
            )
            continue
        if msg is None:
            break
        resp = handle_rpc_request(msg)
        if resp is not None:
            _write_rpc_message(out, resp, framing=framing)
    return 0


def build_mcp_config_snippet(command: str = "atmos-mcp") -> dict[str, Any]:
    """Return standard MCP client configuration snippet for Claude Code, Codex, Cursor, and Antigravity."""
    return {
        "mcpServers": {
            "atmos": {
                "command": command,
                "args": [],
            }
        }
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``atmos-mcp`` and ``atmos mcp``."""
    args = list(argv) if argv is not None else sys.argv[1:]
    if any(a in ("-h", "--help") for a in args):
        sys.stderr.write(
            "atmos-mcp: Zero-dependency MCP stdio server for ATMOS Studio.\n"
            "Tools: atmos_look, atmos_inspect, atmos_patch, atmos_compose, atmos_render, atmos_validate, atmos_edit, atmos_analyze.\n"
            "Connect via MCP client config (run `atmos install-mcp --target print`).\n"
        )
        return 0
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
