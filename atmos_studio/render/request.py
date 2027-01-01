"""Canonical RenderRequest normalizing CLI argparse namespaces and MCP JSON arguments."""

from __future__ import annotations

from dataclasses import dataclass, field
import argparse
import math
import re
from pathlib import Path
from typing import Any

from atmos_studio.core.atom_display import AtomDisplay, atom_display_kwargs
from atmos_studio.core.patch import format_fuzzy_hint

_RE_ELEMENT = re.compile(r"^[A-Z][a-z]?$")
_RE_INDEX_SPEC = re.compile(r"^\d+,\d+")


def _reject_flag_token(val: str, field_name: str) -> str:
    s = str(val).strip()
    if not s or s.startswith("-"):
        raise ValueError(f"Invalid value for '{field_name}': {val!r} (leading '-' is not allowed).")
    return s


@dataclass
class RenderRequest:
    """Normalized, transport-agnostic request consumed by :func:`resolve_scene`."""

    input_path: Path
    out_path: Path | None = None
    save_blend: Path | None = None

    style: str | None = None
    view: str | None = None
    strict: bool = False

    resolution: tuple[int, int] | None = None
    dpi: int | None = None
    samples: int | None = None
    bonds: str | None = None
    bond_color: str | None = None
    radius_scale: float | None = None
    no_cell: bool = False
    polyhedra: str | None = None
    background: str | None = None
    fit_view: bool = False
    raw_rgba: bool = False

    # Input conversion / expansion
    fmt: str | None = None
    type_map: str | None = None
    lammps_style: str | None = None
    replicate: tuple[float, float, float] = (1.0, 1.0, 1.0)
    boundary: tuple[float, ...] | None = None
    no_wrap: bool = False
    unwrap: bool = False
    index: str = "-1"
    crop_z: str | None = None

    # Appearance & overlays
    atom_style: str | None = None
    finish: str | None = None
    palette: str | None = None
    legend: bool = False
    depth_fog: bool = False

    # Oxygen / custom dimers
    dimers: str | None = None
    dimer_order: str | None = None
    no_dimer_envelope: bool = False
    dimer_distance: bool = False

    # Vector arrows
    vectors: str | None = None
    vector_source: str | None = None
    vector_scale: float | None = None
    vector_color: str | None = None
    vector_colormap: str | None = None
    vector_anchor: str | None = None
    vector_normalization: str | None = None
    vector_min_norm: float | None = None
    vector_max_len: float | None = None
    vector_shaft_radius: float | None = None
    vector_head_radius: float | None = None
    vector_head_fraction: float | None = None
    vector_vmin: float | None = None
    vector_vmax: float | None = None

    # Isosurfaces
    isosurface: str | None = None
    isovalue: float | None = None
    iso_dual: bool | None = None
    iso_alpha: float | None = None
    iso_pos_color: str | None = None
    iso_neg_color: str | None = None
    iso_style: str | None = None
    iso_source: str | None = None
    iso_format: str | None = None
    iso_stride: int | None = None
    iso_normalize_volume: bool | None = None

    # Per-atom overrides, emitters, annotations, planes, slicing
    atom_color: list[str] | None = None
    atom_material: list[str] | None = None
    atom_style_override: list[str] | None = None
    light_element: list[str] | None = None
    light_color: str | None = None
    light_power: float | None = None
    light_halo: float | None = None
    measure: list[str] | None = None
    tilt: list[str] | None = None
    caption: list[str] | None = None
    plane: list[dict[str, Any]] = field(default_factory=list)
    z_colormap: str | None = None
    slice_mode: str | None = None
    slice_depth: float | None = None
    z_depth_fade: bool = False
    display: AtomDisplay | None = None

    # Camera overrides & DOF
    zoom: float | None = None
    orbit: tuple[float, float] | None = None
    center_element: list[str] | None = None
    focus_element: list[str] | None = None
    dof_blur: float | None = None
    dof_fstop: float | None = None

    # Runtime / project handoff metadata
    blender: str | None = None
    project_overlays: dict[str, Any] | None = None
    project_plane_basis: Any = None

    @classmethod
    def from_cli_namespace(cls, args: argparse.Namespace) -> RenderRequest:
        """Build a :class:`RenderRequest` from parsed ``atmos render`` CLI arguments."""
        from atmos_studio.cli import _parse_cli_resolution

        raw_res = getattr(args, "resolution", None)
        if isinstance(raw_res, (list, tuple)) and len(raw_res) == 2 and all(isinstance(v, int) for v in raw_res):
            resolved_res: tuple[int, int] | None = (int(raw_res[0]), int(raw_res[1]))
            inferred_dpi = getattr(args, "_inferred_dpi", None)
        else:
            resolved_res, inferred_dpi = _parse_cli_resolution(raw_res)

        explicit_dpi = getattr(args, "dpi", None)
        eff_dpi = int(explicit_dpi) if explicit_dpi is not None else (int(inferred_dpi) if inferred_dpi is not None else None)

        raw_rep = getattr(args, "replicate", [1.0, 1.0, 1.0]) or [1.0, 1.0, 1.0]
        rep_t = (float(raw_rep[0]), float(raw_rep[1]), float(raw_rep[2]))
        raw_bnd = getattr(args, "boundary", None)
        bnd_t = tuple(float(x) for x in raw_bnd) if raw_bnd is not None else None
        raw_orb = getattr(args, "orbit", None)
        orb_t = (float(raw_orb[0]), float(raw_orb[1])) if raw_orb is not None and len(raw_orb) == 2 else None

        in_p = Path(args.input).expanduser()
        out_raw = getattr(args, "out", None)
        out_p = Path(out_raw).expanduser().resolve() if out_raw is not None else None
        blend_raw = getattr(args, "save_blend", None)
        blend_p = Path(blend_raw).expanduser().resolve() if blend_raw is not None else None

        return cls(
            input_path=in_p,
            out_path=out_p,
            save_blend=blend_p,
            style=getattr(args, "style", None),
            view=getattr(args, "view", None),
            strict=bool(getattr(args, "strict", False)),
            resolution=resolved_res,
            dpi=eff_dpi,
            samples=int(args.samples) if getattr(args, "samples", None) is not None else None,
            bonds=getattr(args, "bonds", None),
            bond_color=getattr(args, "bond_color", None),
            radius_scale=float(args.radius_scale) if getattr(args, "radius_scale", None) is not None else None,
            no_cell=bool(getattr(args, "no_cell", False)),
            polyhedra=getattr(args, "polyhedra", None),
            background=getattr(args, "background", None),
            fit_view=bool(getattr(args, "fit_view", False)),
            raw_rgba=bool(getattr(args, "raw_rgba", False)),
            fmt=getattr(args, "format", None),
            type_map=getattr(args, "type_map", None),
            lammps_style=getattr(args, "lammps_style", None),
            replicate=rep_t,
            boundary=bnd_t,
            no_wrap=bool(getattr(args, "no_wrap", False)),
            unwrap=bool(getattr(args, "unwrap", False)),
            index=str(getattr(args, "index", "-1")),
            crop_z=getattr(args, "crop_z", None),
            atom_style=getattr(args, "atom_style", None),
            finish=getattr(args, "texture", None),
            palette=getattr(args, "palette", None),
            legend=bool(getattr(args, "legend", False)),
            depth_fog=bool(getattr(args, "depth_fog", False)),
            dimers=getattr(args, "dimers", None),
            dimer_order=getattr(args, "dimer_order", None),
            no_dimer_envelope=bool(getattr(args, "no_dimer_envelope", False)),
            dimer_distance=bool(getattr(args, "dimer_distance", False)),
            vectors=getattr(args, "vectors", None),
            vector_source=getattr(args, "vector_source", None),
            vector_scale=getattr(args, "vector_scale", None),
            vector_color=getattr(args, "vector_color", None),
            vector_colormap=getattr(args, "vector_colormap", None),
            vector_anchor=getattr(args, "vector_anchor", None),
            vector_normalization=getattr(args, "vector_normalization", None),
            vector_min_norm=getattr(args, "vector_min_norm", None),
            vector_max_len=getattr(args, "vector_max_len", None),
            vector_shaft_radius=getattr(args, "vector_shaft_radius", None),
            vector_head_radius=getattr(args, "vector_head_radius", None),
            vector_head_fraction=getattr(args, "vector_head_fraction", None),
            vector_vmin=getattr(args, "vector_vmin", None),
            vector_vmax=getattr(args, "vector_vmax", None),
            isosurface=getattr(args, "isosurface", None),
            isovalue=getattr(args, "isovalue", None),
            iso_dual=getattr(args, "iso_dual", None),
            iso_alpha=getattr(args, "iso_alpha", None),
            iso_pos_color=getattr(args, "iso_pos_color", None),
            iso_neg_color=getattr(args, "iso_neg_color", None),
            iso_style=getattr(args, "iso_style", None),
            iso_source=getattr(args, "iso_source", None),
            iso_format=getattr(args, "iso_format", None),
            iso_stride=getattr(args, "iso_stride", None),
            iso_normalize_volume=getattr(args, "iso_normalize_volume", None),
            atom_color=list(args.atom_color) if getattr(args, "atom_color", None) else None,
            atom_material=list(args.atom_material) if getattr(args, "atom_material", None) else None,
            atom_style_override=list(args.atom_style_override) if getattr(args, "atom_style_override", None) else None,
            light_element=list(args.light_element) if getattr(args, "light_element", None) else None,
            light_color=getattr(args, "light_color", None),
            light_power=getattr(args, "light_power", None),
            light_halo=getattr(args, "light_halo", None),
            measure=list(args.measure) if getattr(args, "measure", None) else None,
            tilt=list(args.tilt) if getattr(args, "tilt", None) else None,
            caption=list(args.caption) if getattr(args, "caption", None) else None,
            plane=list(getattr(args, "plane", None) or []),
            z_colormap=getattr(args, "z_colormap", None),
            slice_mode=getattr(args, "slice", None),
            slice_depth=getattr(args, "slice_depth", None),
            display=AtomDisplay(**atom_display_kwargs(vars(args))),
            z_depth_fade=bool(getattr(args, "z_depth_fade", False)),
            zoom=getattr(args, "zoom", None),
            orbit=orb_t,
            center_element=list(args.center_element) if getattr(args, "center_element", None) else None,
            focus_element=list(args.focus_element) if getattr(args, "focus_element", None) else None,
            dof_blur=getattr(args, "dof_blur", None),
            dof_fstop=getattr(args, "dof_fstop", None),
            blender=getattr(args, "blender", None),
            project_overlays=getattr(args, "project_overlays", None),
            project_plane_basis=getattr(args, "_project_plane_basis", None),
        )

    @classmethod
    def from_mcp_args(cls, args: dict[str, Any]) -> RenderRequest:
        """Validate and normalize MCP ``atmos_render`` arguments into a :class:`RenderRequest`."""
        from atmos_studio.finishes import FINISH_KEYS, normalize_finish_key

        raw_in = str(args.get("path") or "").strip()
        if not raw_in:
            raise ValueError("Missing required argument 'path'.")
        in_path = Path(raw_in).expanduser().resolve()
        if not in_path.is_file():
            raise FileNotFoundError(f"File not found for 'path': {in_path}")

        raw_out = str(args.get("out") or "").strip()
        if not raw_out:
            raise ValueError("Missing required argument 'out'.")
        out_path = Path(raw_out).expanduser().resolve()

        enum_checks: dict[str, set[str]] = {
            "atom_style": {"vdw", "ball-and-stick", "licorice"},
            "bonds": {"table", "auto", "none"},
            "polyhedra": {"style", "auto", "none"},
            "slice_mode": {"none", "x", "y", "z", "camera"},
        }
        enum_vals: dict[str, str | None] = {}
        for key, allowed in enum_checks.items():
            val = args.get(key)
            if val is not None:
                s = str(val).strip()
                if s not in allowed:
                    hint = format_fuzzy_hint(s, sorted(allowed))
                    raise ValueError(f"Invalid '{key}': {s!r} (allowed: {sorted(allowed)}){hint}")
                enum_vals[key] = s
            else:
                enum_vals[key] = None

        str_vals: dict[str, str | None] = {}
        for key in ("style", "view", "background", "vectors", "isosurface", "type_map", "lammps_style"):
            val = args.get(key)
            str_vals[key] = _reject_flag_token(str(val), key) if (val is not None and str(val).strip()) else None

        if str_vals["type_map"] or str_vals["lammps_style"]:
            from atmos_studio.core.project import is_project_path

            if is_project_path(in_path):
                raise ValueError("'type_map' and 'lammps_style' cannot be combined with a project; they are fixed by its source.")

        crop_z_val: str | None = None
        if args.get("crop_z") is not None and str(args["crop_z"]).strip():
            from atmos_studio.core.framing import parse_crop_z

            crop_z_val = str(args["crop_z"]).strip()
            parse_crop_z(crop_z_val)

        palette_val: str | None = None
        if args.get("palette") is not None and str(args["palette"]).strip():
            allowed_pal = ("jmol", "okabe_ito", "tol_muted")
            pal_s = _reject_flag_token(str(args["palette"]), "palette").lower()
            if pal_s not in allowed_pal:
                hint = format_fuzzy_hint(pal_s, list(allowed_pal))
                raise ValueError(f"Invalid 'palette': {pal_s!r} (allowed: {list(allowed_pal)}){hint}")
            palette_val = pal_s

        finish_val: str | None = None
        if args.get("finish") is not None and str(args["finish"]).strip():
            fin_s = _reject_flag_token(str(args["finish"]), "finish")
            fin_norm = normalize_finish_key(fin_s)
            if not fin_norm:
                hint = format_fuzzy_hint(fin_s, list(FINISH_KEYS))
                raise ValueError(f"Invalid 'finish': {fin_s!r} (allowed: {list(FINISH_KEYS)}){hint}")
            finish_val = fin_norm

        dimers_val: str | None = None
        if args.get("dimers") is not None and str(args["dimers"]).strip():
            from atmos_studio.core.dimers import parse_dimers_spec

            dimers_val = _reject_flag_token(str(args["dimers"]), "dimers")
            parse_dimers_spec(dimers_val)

        zoom_val: float | None = None
        if args.get("zoom") is not None:
            zf = float(args["zoom"])
            if not math.isfinite(zf) or zf <= 0.0:
                raise ValueError("zoom must be a finite positive number.")
            zoom_val = zf

        orbit_val: tuple[float, float] | None = None
        if args.get("orbit") is not None:
            orb = args["orbit"]
            if not isinstance(orb, (list, tuple)) or len(orb) != 2:
                raise ValueError("'orbit' must be a 2-element [yaw, pitch] array.")
            yw, pt = float(orb[0]), float(orb[1])
            if not (math.isfinite(yw) and math.isfinite(pt)):
                raise ValueError("'orbit' values must be finite numbers.")
            orbit_val = (yw, pt)

        isovalue_val: float | None = None
        if args.get("isovalue") is not None:
            iv = float(args["isovalue"])
            if not math.isfinite(iv):
                raise ValueError("'isovalue' must be a finite number.")
            isovalue_val = iv

        spec_lists: dict[str, list[str] | None] = {}
        for spec_key in ("atom_color", "atom_material"):
            svals = args.get(spec_key)
            if svals is not None:
                if not isinstance(svals, list):
                    raise ValueError(f"'{spec_key}' must be a list of 'TARGET=VALUE' spec strings.")
                clean_sp: list[str] = []
                for v in svals:
                    sp = _reject_flag_token(str(v), spec_key)
                    if "=" not in sp or sp.startswith("="):
                        raise ValueError(f"Invalid '{spec_key}' spec {sp!r}: expected 'TARGET=VALUE'.")
                    clean_sp.append(sp)
                spec_lists[spec_key] = clean_sp or None
            else:
                spec_lists[spec_key] = None

        slice_depth_val: float | None = None
        if args.get("slice_depth") is not None:
            sd = float(args["slice_depth"])
            if not math.isfinite(sd):
                raise ValueError("'slice_depth' must be a finite number.")
            slice_depth_val = sd
        dof_blur_val: float | None = None
        if args.get("dof_blur") is not None:
            db = float(args["dof_blur"])
            if not math.isfinite(db):
                raise ValueError("'dof_blur' must be a finite number.")
            dof_blur_val = db

        samples_val: int | None = None
        if args.get("samples") is not None:
            smp = int(args["samples"])
            if smp < 1 or smp > 2048:
                raise ValueError("samples must be in [1, 2048].")
            samples_val = smp

        res_val: tuple[int, int] | None = None
        raw_res = args.get("resolution")
        if raw_res is not None:
            if not isinstance(raw_res, (list, tuple)) or len(raw_res) != 2:
                raise ValueError("'resolution' must be a 2-element [width, height] integer array.")
            rw, rh = int(raw_res[0]), int(raw_res[1])
            if rw < 64 or rh < 64 or rw > 8192 or rh > 8192:
                raise ValueError("resolution dimensions must be in [64, 8192].")
            res_val = (rw, rh)

        ann_lists: dict[str, list[str] | None] = {}
        for list_key in ("measure", "tilt"):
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
                ann_lists[list_key] = clean_specs or None
            else:
                ann_lists[list_key] = None

        focus_els_val: list[str] | None = None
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
            focus_els_val = clean_els or None

        return cls(
            input_path=in_path,
            out_path=out_path,
            style=str_vals["style"],
            view=str_vals["view"],
            resolution=res_val,
            samples=samples_val,
            bonds=enum_vals["bonds"],
            no_cell=bool(args.get("no_cell", False)),
            polyhedra=enum_vals["polyhedra"],
            background=str_vals["background"],
            crop_z=crop_z_val,
            type_map=str_vals["type_map"],
            lammps_style=str_vals["lammps_style"],
            display=AtomDisplay(**atom_display_kwargs(args)),
            atom_style=enum_vals["atom_style"],
            finish=finish_val,
            palette=palette_val,
            legend=bool(args.get("legend", False)),
            dimers=dimers_val,
            vectors=str_vals["vectors"],
            isosurface=str_vals["isosurface"],
            isovalue=isovalue_val,
            atom_color=spec_lists["atom_color"],
            atom_material=spec_lists["atom_material"],
            measure=ann_lists["measure"],
            tilt=ann_lists["tilt"],
            slice_mode=enum_vals["slice_mode"],
            slice_depth=slice_depth_val,
            zoom=zoom_val,
            orbit=orbit_val,
            focus_element=focus_els_val,
            dof_blur=dof_blur_val,
        )
