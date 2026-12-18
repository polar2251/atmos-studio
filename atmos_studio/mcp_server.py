"""Zero-dependency Model Context Protocol (MCP) stdio server for ATMOS Studio.

Exposes six ultra-compact, declarative tools over JSON-RPC 2.0 stdio transport:
  1. ``atmos_look``     - 2x2 physics-annotated contact sheet PNG + ~120-token diagnostics JSON
  2. ``atmos_inspect``  - Fast structure metadata + PBC diagnostics, semantic CN/defect query & profile
  3. ``atmos_patch``    - 1-line declarative style/view/atom patch with v1.0 schema & fuzzy fix
  4. ``atmos_compose``  - Headless locked-camera multi-panel journal figure (PNG/PDF) composer
  5. ``atmos_render``   - Headless Blender Cycles render with OpenGL<->Cycles geometric parity
  6. ``atmos_validate`` - Strict v1.0 schema validator for .style.json / .view.json files

Designed with zero external dependencies (Python stdlib + atmos_studio core) so
``pip install atmos-studio`` works immediately with Antigravity, Claude Code,
Codex, Cursor, and headless HPC sessions.
"""

from __future__ import annotations

import base64
from collections import Counter
import contextlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, BinaryIO

from atmos_studio import __version__ as ATMOS_VERSION
from atmos_studio.core.composer import compose_multipanel_figure, compose_top_side_figure
from atmos_studio.core.diagnostics import diagnose_structure
from atmos_studio.core.look import run_look, write_live_sync_trigger
from atmos_studio.core.patch import (
    PatchError,
    apply_patch_expressions,
    atomic_write_json,
    format_fuzzy_hint,
)
from atmos_studio.core.profile import load_research_profile, summarize_learned_preferences
from atmos_studio.core.schema import SCHEMA_VERSION, SchemaValidationError, validate_file
from atmos_studio.core.semantic_query import analyze_structure_semantics, query_atoms


SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "atmos_look",
        "description": "2x2 physics-annotated contact sheet PNG + PBC diagnostics JSON.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "out": {"type": "string"},
                "auto": {"type": "boolean", "default": True},
                "check": {"type": "boolean", "default": True},
                "layout": {"type": "string", "enum": ["2x2", "single"], "default": "2x2"},
                "size": {"type": "integer", "default": 768, "minimum": 256, "maximum": 2048},
                "view": {"type": "string", "default": "iso"},
                "focus": {"type": "array", "items": {"type": "integer"}},
                "save_style": {"type": "string"},
                "save_view": {"type": "string"},
                "sync_gui": {"type": "boolean", "default": False},
            },
            "required": ["path"],
        },
    },
    {
        "name": "atmos_inspect",
        "description": "Structure formula, cell, PBC diagnostics, semantic CN/defect query & Research Profile JSON.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "check": {"type": "boolean", "default": True},
                "replicate": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "index": {"type": "integer", "default": -1},
                "include_selection": {"type": "boolean", "default": False},
                "include_semantics": {"type": "boolean", "default": False},
                "include_profile": {"type": "boolean", "default": False},
                "query": {"type": "string"},
            },
            "required": ["path"],
        },
    },
    {
        "name": "atmos_patch",
        "description": "1-line declarative style/view/atom patch with v1.0 validation & fuzzy hints.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "patches": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}, "minItems": 1},
                    ]
                },
                "style_path": {"type": "string"},
                "view_path": {"type": "string"},
                "out_style": {"type": "string"},
                "out_view": {"type": "string"},
                "input_path": {"type": "string"},
                "selection": {"type": "array", "items": {"type": "integer"}},
                "sync_gui": {"type": "boolean", "default": False},
            },
            "required": ["patches"],
        },
    },
    {
        "name": "atmos_compose",
        "description": "Locked-camera multi-panel or top+side journal figure PNG/PDF composer.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "out": {"type": "string"},
                "n_panels": {"type": "integer", "default": 4, "minimum": 1, "maximum": 12},
                "grid": {"type": "string", "default": "auto"},
                "view": {"type": "string", "default": "iso"},
                "dark": {"type": "boolean", "default": False},
                "filter_ok": {"type": "boolean", "default": True},
                "top_side": {"type": "boolean", "default": False},
                "title": {"type": "string"},
                "return_image": {"type": "boolean", "default": False},
            },
            "required": ["source", "out"],
        },
    },
    {
        "name": "atmos_render",
        "description": "Headless Blender Cycles PNG with OpenGL<->Cycles parity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "out": {"type": "string"},
                "style": {"type": "string"},
                "view": {"type": "string"},
                "atom_style": {"type": "string", "enum": ["vdw", "ball-and-stick", "licorice"]},
                "bonds": {"type": "string", "enum": ["table", "auto", "none"]},
                "polyhedra": {"type": "string", "enum": ["style", "auto", "none"]},
                "measure": {"type": "array", "items": {"type": "string"}},
                "tilt": {"type": "array", "items": {"type": "string"}},
                "dof_blur": {"type": "number"},
                "focus_element": {"type": "array", "items": {"type": "string"}},
                "slice_mode": {"type": "string", "enum": ["none", "x", "y", "z", "camera"]},
                "slice_depth": {"type": "number"},
                "background": {"type": "string"},
                "resolution": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                "samples": {"type": "integer", "minimum": 1, "maximum": 2048},
                "return_image": {"type": "boolean", "default": False},
            },
            "required": ["path", "out"],
        },
    },
    {
        "name": "atmos_validate",
        "description": "Validate .style.json or .view.json against v1.0 schemas.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "kind": {"type": "string", "enum": ["auto", "style", "view"], "default": "auto"},
            },
            "required": ["paths"],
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


def _tool_atmos_look(args: dict[str, Any]) -> list[dict[str, Any]]:
    in_path = _resolve_existing_file(args.get("path"), "path")
    out_raw = args.get("out")
    tmp_dir_obj: tempfile.TemporaryDirectory[str] | None = None
    try:
        if out_raw:
            out_png = Path(str(out_raw)).expanduser().resolve()
        else:
            tmp_dir_obj = tempfile.TemporaryDirectory(prefix="atmos_mcp_look_")
            out_png = Path(tmp_dir_obj.name) / f"{in_path.stem}_look.png"

        raw_focus = args.get("focus")
        focus_list = [int(x) for x in raw_focus] if isinstance(raw_focus, list) and raw_focus else None
        res = run_look(
            in_path,
            out_png=out_png,
            auto_style=bool(args.get("auto", True)),
            check=bool(args.get("check", True)),
            layout=str(args.get("layout", "2x2")),
            size=int(args.get("size", 768)),
            view=str(args.get("view", "iso")),
            focus_atoms=focus_list,
            save_style=Path(str(args["save_style"])) if args.get("save_style") else None,
            save_view=Path(str(args["save_view"])) if args.get("save_view") else None,
            sync_gui=bool(args.get("sync_gui", False)),
        )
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


def _load_matching_spatial_selection(
    target_path: Path | None,
) -> tuple[dict[str, Any] | None, list[int] | None, str | None]:
    """Load ``~/.atmos/spatial_selection.json`` only if it was recorded for ``target_path``.

    Returns ``(sel_data, indices, skip_reason)``. The GUI records the full source path in ``path``
    and its basename in ``file``; ``path`` is compared exactly (case-normalized on Windows), a bare
    ``file`` basename falls back to a basename comparison. When ``target_path`` is given, a selection
    for another file -- or one with no recorded source -- is never returned, so its indices cannot be
    applied to the wrong structure.
    """
    from atmos_studio.core.spatial import spatial_selection_path

    sel_file = spatial_selection_path()
    if not sel_file.is_file():
        return None, None, None
    try:
        sel_data = json.loads(sel_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None, "spatial_selection.json is unreadable"
    if not isinstance(sel_data, dict):
        return None, None, "spatial_selection.json is not a JSON object"

    if target_path is not None:
        rec_path = str(sel_data.get("path") or "").strip()
        rec_file = str(sel_data.get("file") or "").strip()
        try:
            if rec_path or (rec_file and Path(rec_file).name != rec_file):
                recorded = rec_path or rec_file
                matches = _norm_path_key(recorded) == _norm_path_key(target_path)
            elif rec_file:
                recorded = rec_file
                matches = os.path.normcase(rec_file) == os.path.normcase(Path(target_path).name)
            else:
                return None, None, f"selection has no recorded source file; not applied to {Path(target_path).name}"
        except (OSError, ValueError, RuntimeError):
            return None, None, "spatial_selection.json has an invalid source path"
        if not matches:
            rec_name = Path(recorded).name
            tgt_name = Path(target_path).name
            if os.path.normcase(rec_name) == os.path.normcase(tgt_name):
                return None, None, f"selection belongs to {recorded}, not {target_path}"
            return None, None, f"selection belongs to {rec_name}, not {tgt_name}"

    indices: list[int] | None = None
    if isinstance(sel_data.get("indices"), list):
        try:
            indices = [int(x) for x in sel_data["indices"]]
        except (TypeError, ValueError):
            return None, None, "spatial_selection.json has non-integer indices"
    return sel_data, indices, None


def _tool_atmos_inspect(args: dict[str, Any]) -> list[dict[str, Any]]:
    from atmos_studio.convert import convert_file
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

    if in_path.suffix.lower() == ".json" and all(abs(x - 1.0) <= 1e-9 for x in replicate) and boundary is None:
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
            payload = convert_file(in_path, Path(td) / "s.json", replicate=replicate, index=index, boundary=boundary)

    syms = [str(s) for s in payload.get("symbols", [])]
    counts = dict(Counter(syms))
    formula = "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in counts.items())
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
    if bool(args.get("check", True)):
        out["diagnostics"] = diagnose_structure(payload)
    sel_indices: list[int] | None = None
    q_expr_raw = str(args.get("query") or "").strip()
    if bool(args.get("include_selection", False)) or q_expr_raw:
        sel_data, sel_indices, sel_skip = _load_matching_spatial_selection(in_path)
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
            "preferred_style_notes": prof.get("preferred_style_notes", ""),
            "custom_instructions": prof.get("custom_instructions", ""),
            "learned_summary": summarize_learned_preferences(prof).get("summary_line", ""),
        }
    return [{"type": "text", "text": json.dumps(out, separators=(",", ":"))}]


def _load_structure_labels(path: Path) -> tuple[list[str] | None, list[str] | None]:
    """Load ``(symbols, site_labels)`` from *path* when available for index->site_label persistence."""
    try:
        if path.suffix.lower() == ".json":
            loaded = json.loads(path.read_text(encoding="utf-8"))
            payload = loaded[-1] if isinstance(loaded, list) and loaded else loaded
        else:
            from atmos_studio.convert import convert_file

            with tempfile.TemporaryDirectory(prefix="atmos_patch_lbl_") as td:
                payload = convert_file(path, Path(td) / "s.json")
        if isinstance(payload, dict):
            syms = [str(s) for s in payload.get("symbols", [])] or None
            raw_sl = payload.get("site_labels")
            slabels = [str(s) for s in raw_sl] if isinstance(raw_sl, list) and len(raw_sl) == len(syms or []) else None
            return syms, slabels
    except Exception:
        pass
    return None, None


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

    in_p_opt: Path | None = None
    if args.get("input_path"):
        in_p_opt = _resolve_existing_file(args.get("input_path"), "input_path")

    raw_sel = args.get("selection")
    selection = [int(x) for x in raw_sel] if isinstance(raw_sel, list) else None
    sel_skip: str | None = None
    if selection is None:
        _sel_data, selection, sel_skip = _load_matching_spatial_selection(in_p_opt)
        if sel_skip and "@sel" in str(raw_patches):
            raise PatchError(f"'@sel' cannot use the GUI selection: {sel_skip}. Pass 'selection' explicitly.")

    symbols: list[str] | None = None
    site_labels: list[str] | None = None
    if in_p_opt is not None:
        symbols, site_labels = _load_structure_labels(in_p_opt)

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


import re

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


def _tool_atmos_render(args: dict[str, Any]) -> list[dict[str, Any]]:
    in_path = _resolve_existing_file(args.get("path"), "path")
    out_raw = str(args.get("out") or "").strip()
    if not out_raw:
        raise ValueError("Missing required argument 'out'.")
    out_path = Path(out_raw).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, "-m", "atmos_studio.cli", "render", str(in_path), "-o", str(out_path)]
    enum_flags = (
        ("atom_style", "--atom-style", {"vdw", "ball-and-stick", "licorice"}),
        ("bonds", "--bonds", {"table", "auto", "none"}),
        ("polyhedra", "--polyhedra", {"style", "auto", "none"}),
        ("slice_mode", "--slice", {"none", "x", "y", "z", "camera"}),
    )
    for key, flag, allowed in enum_flags:
        val = args.get(key)
        if val is not None:
            s = str(val).strip()
            if s not in allowed:
                hint = format_fuzzy_hint(s, sorted(allowed))
                raise ValueError(f"Invalid '{key}': {s!r} (allowed: {sorted(allowed)}){hint}")
            cmd += [flag, s]

    for key, flag in (("style", "--style"), ("view", "--view"), ("background", "--background")):
        val = args.get(key)
        if val is not None and str(val).strip():
            cmd += [flag, _reject_flag_token(str(val), key)]

    if args.get("slice_depth") is not None:
        cmd += ["--slice-depth", str(float(args["slice_depth"]))]
    if args.get("dof_blur") is not None:
        cmd += ["--dof-blur", str(float(args["dof_blur"]))]
    if args.get("samples") is not None:
        smp = int(args["samples"])
        if smp < 1 or smp > 2048:
            raise ValueError("samples must be in [1, 2048].")
        cmd += ["--samples", str(smp)]
    if isinstance(args.get("resolution"), list) and len(args["resolution"]) == 2:
        rw, rh = int(args["resolution"][0]), int(args["resolution"][1])
        if rw < 64 or rh < 64 or rw > 8192 or rh > 8192:
            raise ValueError("resolution dimensions must be in [64, 8192].")
        cmd += ["--resolution", str(rw), str(rh)]

    for list_key, flag in (("measure", "--measure"), ("tilt", "--tilt")):
        vals = args.get(list_key)
        if vals is not None:
            if not isinstance(vals, list):
                raise ValueError(f"'{list_key}' must be a list of spec strings.")
            clean_specs: list[str] = []
            for v in vals:
                s = _reject_flag_token(str(v), list_key)
                if not _RE_INDEX_SPEC.match(s):
                    raise ValueError(f"Invalid '{list_key}' spec {s!r}: must start with 'i,j'.")
                clean_specs.append(s)
            if clean_specs:
                cmd += [flag] + clean_specs

    focus_els = args.get("focus_element")
    if focus_els is not None:
        if not isinstance(focus_els, list):
            raise ValueError("'focus_element' must be a list of element symbols.")
        clean_els: list[str] = []
        for el in focus_els:
            s = _reject_flag_token(str(el), "focus_element")
            if not _RE_ELEMENT.match(s):
                raise ValueError(f"Invalid element symbol in 'focus_element': {s!r}")
            clean_els.append(s)
        if clean_els:
            cmd += ["--focus-element"] + clean_els

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[-800:]
        raise RuntimeError(f"atmos render failed: {err}")

    summary = {"status": "ok", "output": str(out_path), "elapsed_ms": elapsed_ms}
    content: list[dict[str, Any]] = []
    if bool(args.get("return_image", False)) and out_path.is_file():
        b64 = base64.b64encode(out_path.read_bytes()).decode("ascii")
        content.append({"type": "image", "data": b64, "mimeType": "image/png"})
    content.append({"type": "text", "text": json.dumps(summary, separators=(",", ":"))})
    return content


def _tool_atmos_validate(args: dict[str, Any]) -> list[dict[str, Any]]:
    raw_paths = args.get("paths")
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError("Missing required non-empty array argument 'paths'.")
    kind = str(args.get("kind", "auto") or "auto")
    results: list[dict[str, Any]] = []
    all_ok = True
    for raw in raw_paths:
        p = Path(str(raw)).expanduser().resolve()
        if not p.is_file():
            all_ok = False
            results.append({"path": str(p), "ok": False, "error": "File not found"})
            continue
        try:
            validate_file(p, kind=kind, upgrade=False)
            results.append({"path": str(p), "ok": True})
        except (SchemaValidationError, ValueError, json.JSONDecodeError) as exc:
            all_ok = False
            results.append({"path": str(p), "ok": False, "error": str(exc)})
    return [{"type": "text", "text": json.dumps({"ok": all_ok, "results": results}, separators=(",", ":"))}]


def _tool_atmos_compose(args: dict[str, Any]) -> list[dict[str, Any]]:
    src_raw = str(args.get("source") or "").strip()
    if not src_raw:
        raise ValueError("Missing required argument 'source'.")
    src_path = Path(src_raw).expanduser().resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Source not found: {src_path}")
    out_raw = str(args.get("out") or "").strip()
    if not out_raw:
        raise ValueError("Missing required argument 'out'.")
    out_path = Path(out_raw).expanduser().resolve()
    if bool(args.get("top_side", False)):
        from atmos_studio.core.composer import collect_panel_candidates

        scanned = collect_panel_candidates(src_path, filter_ok=False)
        if not scanned["accepted"]:
            raise ValueError(f"Could not load structure for top+side composition: {src_path}")
        res = compose_top_side_figure(
            scanned["accepted"][0]["neutral"],
            out_path=out_path,
            dark_backdrop=bool(args.get("dark", False)),
            title=str(args.get("title") or "") or None,
        )
    else:
        n_panels = int(args.get("n_panels", 4))
        if n_panels < 1 or n_panels > 12:
            raise ValueError("n_panels must be in [1, 12].")
        grid_arg = str(args.get("grid") or "auto").strip().lower()
        res = compose_multipanel_figure(
            src_path,
            out_path=out_path,
            n_panels=n_panels,
            grid=None if grid_arg == "auto" else grid_arg,
            view_preset=str(args.get("view") or "iso"),
            dark_backdrop=bool(args.get("dark", False)),
            filter_ok=bool(args.get("filter_ok", True)),
            title=str(args.get("title") or "") or None,
        )
    content: list[dict[str, Any]] = []
    if bool(args.get("return_image", False)) and out_path.is_file() and out_path.suffix.lower() == ".png":
        b64 = base64.b64encode(out_path.read_bytes()).decode("ascii")
        content.append({"type": "image", "data": b64, "mimeType": "image/png"})
    content.append({"type": "text", "text": json.dumps(res, separators=(",", ":"))})
    return content


_TOOL_DISPATCH = {
    "atmos_look": _tool_atmos_look,
    "atmos_inspect": _tool_atmos_inspect,
    "atmos_patch": _tool_atmos_patch,
    "atmos_compose": _tool_atmos_compose,
    "atmos_render": _tool_atmos_render,
    "atmos_validate": _tool_atmos_validate,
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
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": content, "isError": False},
            }
        except Exception as exc:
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
            "Tools: atmos_look, atmos_inspect, atmos_patch, atmos_render, atmos_validate.\n"
            "Connect via MCP client config (run `atmos install-mcp --target print`).\n"
        )
        return 0
    return serve_stdio()


if __name__ == "__main__":
    raise SystemExit(main())
