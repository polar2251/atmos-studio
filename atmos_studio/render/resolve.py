"""Single-pass scene resolution (ResolvedScene IR) shared by CLI, MCP, and composer."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from typing import Any
import warnings

from atmos_studio.finishes import DEFAULT_FINISH, FINISH_KEYS, apply_finish_to_material_dict, normalize_finish_key
from atmos_studio.render.request import RenderRequest


def resolve_style_spec(raw_style: str | Path | None) -> tuple[dict[str, Any], Path, bool]:
    """Resolve a style preset name, finish name, or ``.style.json`` file into ``(style_dict, style_path, modified)``."""
    from atmos_studio.cli import resolve_style_path
    from atmos_studio.core.schema import SchemaValidationError, validate_style_dict

    key = str(raw_style).strip() if raw_style is not None and str(raw_style).strip() else "default"
    finish_fallback: str | None = None
    try:
        style_path = resolve_style_path(key)
    except FileNotFoundError:
        fin_key = normalize_finish_key(key)
        if not fin_key:
            raise
        style_path = resolve_style_path("default")
        finish_fallback = fin_key

    try:
        raw_json = json.loads(style_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(str(style_path), f"Invalid JSON syntax: {exc}") from exc

    style_dict = validate_style_dict(raw_json)
    modified = False
    if finish_fallback and finish_fallback != DEFAULT_FINISH:
        style_dict["material"] = apply_finish_to_material_dict(style_dict.get("material"), finish_fallback)
        modified = True
    return style_dict, style_path, modified


@dataclass(frozen=True)
class ResolvedScene:
    """Validated, ready-to-render scene IR with deterministic payload SHA-256 and cache keys."""

    payload: dict[str, Any]
    style: dict[str, Any]
    view: str | dict[str, Any]
    crop_z: tuple[float, float] | None
    resolution: tuple[int, int]
    dpi: int | None
    samples: int
    bonds: str | None
    bond_color: str | None
    radius_scale: float
    no_cell: bool
    fit_view: bool
    background: str | None
    legend: bool
    raw_rgba: bool
    project_overlays: dict[str, Any] | None
    payload_bytes: bytes
    payload_sha256: str
    geom_key: str
    scene_key: str
    style_path: Path | None = None
    style_dirty: bool = False
    payload_dirty: bool = True
    source_json_path: Path | None = None
    project_warnings: tuple[str, ...] = ()

    @property
    def crop_z_str(self) -> str | None:
        if self.crop_z is None:
            return None
        return f"{self.crop_z[0]},{self.crop_z[1]}"


def _apply_dimers_to_style(style_dict: dict[str, Any], req: RenderRequest) -> bool:
    if (
        req.dimers is None
        and req.dimer_order is None
        and not req.no_dimer_envelope
        and not req.dimer_distance
    ):
        return False
    from atmos_studio.core.dimers import merge_dimers_spec, normalize_dimers_config

    cur = dict(style_dict.get("dimers")) if isinstance(style_dict.get("dimers"), dict) else {}
    if req.dimers is not None:
        merged = merge_dimers_spec(cur, req.dimers)
        if merged is not None:
            cur = merged
    elif req.dimer_order is not None or req.no_dimer_envelope or req.dimer_distance:
        cur.setdefault("enabled", True)
    if req.dimer_order is not None:
        cur["bond_order"] = "auto" if str(req.dimer_order).lower() == "auto" else int(req.dimer_order)
    if req.no_dimer_envelope:
        cur["envelope"] = False
    if req.dimer_distance:
        cur["show_distance"] = True
    style_dict["dimers"] = normalize_dimers_config(cur)
    return True


def _resolve_project_request(req: RenderRequest) -> tuple[RenderRequest, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, tuple[str, ...]]:
    """Evaluate an ``.atmos.json`` project and overlay explicit request overrides."""
    from atmos_studio.cli import _plane_box_for_payload
    from atmos_studio.core.project import evaluate_project

    evaluated = evaluate_project(req.input_path, verify_hash=req.strict, strict_style=req.strict)
    pres = evaluated.presentation
    display = pres["display"]
    payload = dict(evaluated.structure)
    if req.style is not None:
        payload.pop("lattice_planes", None)

    overlays = pres["overlays"]
    proj_overlays = {
        "scale_bar": overlays["scale_bar"],
        "axes": overlays["axes"],
        "labels": overlays["labels"],
        "dark_backdrop": pres["backdrop"] != "white",
        "colorbar_pos": overlays.get("colorbar_pos"),
    }
    exp = evaluated.project["expansion"]
    plane_basis = _plane_box_for_payload(
        payload,
        exp["replicate"],
        tuple(exp["boundary"]) if exp["boundary"] is not None else None,
    )

    save_bg = str(pres["save_bg"])
    eff_req = replace(
        req,
        samples=req.samples if req.samples is not None else pres["render"].get("samples"),
        dpi=req.dpi if req.dpi is not None else pres["render"].get("dpi"),
        radius_scale=req.radius_scale if req.radius_scale is not None else float(display["radius_scale"]),
        bonds=req.bonds if req.bonds is not None else (display["bonds"] if display["bonds"] != "style" else None),
        bond_color=(
            req.bond_color
            if req.bond_color is not None
            else (display["bond_color"] if display["bond_color"] != "style" else None)
        ),
        polyhedra=(
            req.polyhedra
            if req.polyhedra is not None
            else ("none" if not display["polyhedra"] else None)
        ),
        no_cell=bool(req.no_cell) or not display["show_cell"],
        background=req.background if req.background is not None else (save_bg if save_bg != "image" else None),
        project_overlays=req.project_overlays if req.project_overlays is not None else proj_overlays,
        project_plane_basis=req.project_plane_basis if req.project_plane_basis is not None else plane_basis,
    )
    proj_style = dict(evaluated.style) if req.style is None else None
    proj_view = dict(evaluated.view) if (req.view is None and evaluated.view is not None) else None
    return eff_req, payload, proj_style, proj_view, tuple(evaluated.warnings)


def resolve_scene(req: RenderRequest) -> ResolvedScene:
    """Resolve *req* once into a strictly validated :class:`ResolvedScene` IR."""
    from atmos_studio.cli import _plane_box_for_payload
    from atmos_studio.core.framing import AUTO_CROP_MARGINS, explicit_crop_margins, parse_crop_z
    from atmos_studio.core.project import is_project_path
    from atmos_studio.core.schema import SchemaValidationError, validate_style_dict, validate_view_dict
    from atmos_studio.elements import VIEW_PRESETS

    in_path = req.input_path.expanduser()
    project_warnings: tuple[str, ...] = ()
    proj_payload: dict[str, Any] | None = None
    proj_style: dict[str, Any] | None = None
    proj_view: dict[str, Any] | None = None
    is_project = is_project_path(in_path)

    if is_project:
        req, proj_payload, proj_style, proj_view, project_warnings = _resolve_project_request(req)

    # 1. Style resolution & validation
    style_path: Path | None = None
    if proj_style is not None:
        style_dict = validate_style_dict(proj_style)
        style_dirty = True
    else:
        style_dict, style_path, style_dirty = resolve_style_spec(req.style)

    # 2. View pre-validation (fail fast before structure I/O)
    pre_view_dict: dict[str, Any] | None = None
    raw_view_arg = str(req.view or "iso")
    if proj_view is not None:
        pre_view_dict = validate_view_dict(proj_view)
    elif raw_view_arg.lower() not in VIEW_PRESETS:
        view_p_check = Path(raw_view_arg)
        if not view_p_check.is_file():
            raise FileNotFoundError(f"Unknown preset or missing view file: {raw_view_arg}")
        try:
            raw_view_json = json.loads(view_p_check.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SchemaValidationError(str(view_p_check), f"Invalid JSON syntax: {exc}") from exc
        pre_view_dict = validate_view_dict(raw_view_json)

    # 3. Structure payload loading
    payload_dirty = False
    source_json_path: Path | None = None
    is_plain_json = False
    if proj_payload is not None:
        payload = proj_payload
        payload_dirty = True
    else:
        is_plain_json = (
            in_path.suffix.lower() == ".json"
            and all(abs(float(x) - 1.0) <= 1e-9 for x in req.replicate)
            and req.boundary is None
            and not req.unwrap
            and not req.fmt
        )
        if is_plain_json:
            resolved_in = in_path.resolve()
            loaded_json = json.loads(resolved_in.read_text(encoding="utf-8"))
            if isinstance(loaded_json, list):
                if not loaded_json:
                    raise ValueError(f"Empty JSON trajectory list: {in_path}")
                idx_raw = str(req.index).strip()
                if not re.fullmatch(r"-?\d+", idx_raw):
                    raise ValueError(f"Invalid --index {idx_raw!r} for JSON trajectory (expected integer).")
                idx_i = int(idx_raw)
                if idx_i < -len(loaded_json) or idx_i >= len(loaded_json):
                    raise ValueError(
                        f"Frame index {idx_i} out of range for JSON trajectory with {len(loaded_json)} frame(s)."
                    )
                frame_obj = loaded_json[idx_i]
                if not isinstance(frame_obj, dict):
                    raise ValueError(
                        f"Unsupported JSON trajectory frame at index {idx_i} in {in_path}: "
                        f"expected object, got {type(frame_obj).__name__}"
                    )
                payload = dict(frame_obj)
                payload_dirty = True
            elif isinstance(loaded_json, dict):
                payload = dict(loaded_json)
                source_json_path = resolved_in
            else:
                raise ValueError(f"Unsupported JSON root in {in_path}: {type(loaded_json).__name__}")
        else:
            from atmos_studio.convert import convert_file

            with tempfile.TemporaryDirectory(prefix="atmos_resolve_") as td:
                idx_s = str(req.index)
                idx_val: int | str = int(idx_s) if re.fullmatch(r"-?\d+", idx_s.strip()) else idx_s
                payload = dict(
                    convert_file(
                        input_path=in_path,
                        output_json=Path(td) / "structure.json",
                        fmt=req.fmt,
                        type_map=req.type_map,
                        lammps_style=req.lammps_style,
                        replicate=tuple(req.replicate),
                        wrap=(not req.no_wrap) and (not req.unwrap),
                        index=idx_val,
                        boundary=req.boundary,
                        unwrap=req.unwrap,
                    )
                )
            payload_dirty = True

    # 4. Style & appearance overrides
    eff_radius_scale = float(req.radius_scale) if req.radius_scale is not None else 1.0
    eff_bonds = req.bonds

    if req.atom_style == "vdw":
        style_dict.setdefault("elements", {})["radius_mode"] = "vdw"
        style_dirty = True
        if eff_bonds is None:
            eff_bonds = "none"
    elif req.atom_style == "ball-and-stick":
        elems_cfg = style_dict.get("elements")
        if isinstance(elems_cfg, dict) and "radius_mode" in elems_cfg:
            elems_cfg.pop("radius_mode", None)
            style_dirty = True
        if eff_bonds is None:
            eff_bonds = "table"
    elif req.atom_style == "licorice":
        elems_cfg = style_dict.get("elements")
        if isinstance(elems_cfg, dict) and "radius_mode" in elems_cfg:
            elems_cfg.pop("radius_mode", None)
            style_dirty = True
        eff_radius_scale *= 0.45
        if eff_bonds is None:
            eff_bonds = "table"

    if req.finish:
        fin_key = normalize_finish_key(req.finish)
        if not fin_key:
            raise ValueError(f"Unknown finish {req.finish!r}; expected one of {', '.join(FINISH_KEYS)}")
        if fin_key != DEFAULT_FINISH:
            style_dict["material"] = apply_finish_to_material_dict(style_dict.get("material"), fin_key)
            style_dirty = True

    if req.palette:
        elems_cfg = style_dict.setdefault("elements", {})
        elems_cfg["color_palette"] = str(req.palette).strip().lower()
        elems_cfg.pop("colors", None)
        elems_cfg.pop("site_colors", None)
        style_dirty = True

    if req.legend:
        ov_cfg = style_dict.setdefault("overlays", {})
        if isinstance(ov_cfg, dict):
            ov_cfg["legend"] = True
            style_dirty = True

    if req.depth_fog:
        ov_cfg = style_dict.setdefault("overlays", {})
        if isinstance(ov_cfg, dict):
            ov_cfg["depth_fog"] = True
            style_dirty = True

    if _apply_dimers_to_style(style_dict, req):
        style_dirty = True

    # 5. Vectors
    if any(
        v is not None
        for v in (
            req.vectors,
            req.vector_source,
            req.vector_scale,
            req.vector_color,
            req.vector_colormap,
            req.vector_anchor,
            req.vector_normalization,
            req.vector_min_norm,
            req.vector_max_len,
            req.vector_shaft_radius,
            req.vector_head_radius,
            req.vector_head_fraction,
            req.vector_vmin,
            req.vector_vmax,
        )
    ):
        vec_cfg = style_dict.setdefault("vectors", {})
        if not isinstance(vec_cfg, dict):
            vec_cfg = {}
            style_dict["vectors"] = vec_cfg
        if req.vectors is not None:
            m_low = str(req.vectors).strip().lower()
            vec_cfg["mode"] = m_low
            vec_cfg["enabled"] = m_low != "none"
            if m_low != "custom" and req.vector_source is None:
                vec_cfg.pop("source", None)
        if req.vector_source is not None:
            vec_cfg["source"] = str(req.vector_source).strip()
            if str(vec_cfg.get("mode", "none")).strip().lower() == "none":
                vec_cfg["mode"] = "custom"
            if req.vectors is None:
                vec_cfg["enabled"] = True
        for attr, key, cast in (
            ("vector_scale", "scale", float),
            ("vector_color", "color", lambda s: str(s).strip()),
            ("vector_colormap", "colormap", lambda s: str(s).strip().lower()),
            ("vector_anchor", "anchor", lambda s: str(s).strip().lower()),
            ("vector_normalization", "normalization", lambda s: str(s).strip().lower()),
            ("vector_min_norm", "min_norm", float),
            ("vector_max_len", "max_len", float),
            ("vector_shaft_radius", "shaft_radius", float),
            ("vector_head_radius", "head_radius", float),
            ("vector_head_fraction", "head_fraction", float),
            ("vector_vmin", "vmin", float),
            ("vector_vmax", "vmax", float),
        ):
            val = getattr(req, attr)
            if val is not None:
                vec_cfg[key] = cast(val)
        style_dict = validate_style_dict(style_dict)
        style_dirty = True

    # 6. Isosurfaces
    has_iso_override = any(
        v is not None
        for v in (
            req.isosurface,
            req.isovalue,
            req.iso_dual,
            req.iso_alpha,
            req.iso_pos_color,
            req.iso_neg_color,
            req.iso_style,
            req.iso_source,
            req.iso_format,
            req.iso_stride,
            req.iso_normalize_volume,
        )
    )
    if has_iso_override:
        raw_iso_cfg = style_dict.get("isosurfaces")
        target_idx = 0
        if isinstance(raw_iso_cfg, list):
            target_idx = next(
                (i for i, item in enumerate(raw_iso_cfg) if isinstance(item, dict) and bool(item.get("enabled", True))),
                0,
            )
            iso_cfg = (
                dict(raw_iso_cfg[target_idx])
                if (raw_iso_cfg and isinstance(raw_iso_cfg[target_idx], dict))
                else {}
            )
        elif isinstance(raw_iso_cfg, dict):
            iso_cfg = dict(raw_iso_cfg)
        else:
            iso_cfg = {}

        if req.isosurface is not None:
            raw_ip = str(req.isosurface).strip()
            if raw_ip.lower() == "none":
                iso_cfg["enabled"] = False
            else:
                iso_cfg["enabled"] = True
                iso_cfg["file"] = raw_ip
        elif "enabled" not in iso_cfg:
            iso_cfg["enabled"] = True

        if req.isovalue is not None:
            iso_cfg["isovalue"] = float(req.isovalue)
        if req.iso_dual is not None:
            iso_cfg["dual"] = bool(req.iso_dual)
        if req.iso_alpha is not None:
            iso_cfg["alpha"] = float(req.iso_alpha)
        if req.iso_pos_color is not None:
            iso_cfg["pos_color"] = str(req.iso_pos_color).strip()
        if req.iso_neg_color is not None:
            iso_cfg["neg_color"] = str(req.iso_neg_color).strip()
        if req.iso_style is not None:
            iso_cfg["style"] = str(req.iso_style).strip().lower()
        if req.iso_source is not None:
            iso_cfg["source"] = str(req.iso_source).strip()
        if req.iso_format is not None:
            iso_cfg["format"] = str(req.iso_format).strip().lower()
        if req.iso_stride is not None:
            iso_cfg["stride"] = int(req.iso_stride)
            iso_cfg.pop("step", None)
            iso_cfg.pop("downsample", None)
        if req.iso_normalize_volume is not None:
            iso_cfg["normalize_volume"] = bool(req.iso_normalize_volume)

        if isinstance(raw_iso_cfg, list) and raw_iso_cfg:
            new_list = list(raw_iso_cfg)
            new_list[target_idx] = iso_cfg
            style_dict["isosurfaces"] = new_list
        else:
            style_dict["isosurfaces"] = iso_cfg
        style_dict = validate_style_dict(style_dict)
        style_dirty = True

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
        if req.isosurface is not None and str(req.isosurface).strip().lower() != "none":
            eff_iso_file = Path(str(req.isosurface).strip()).expanduser()
        elif not str(first_iso_sp.get("file") or "").strip() and (
            is_volumetric_file(in_path)
            or (
                req.fmt
                and str(req.fmt).strip().lower()
                in ("cube", "cub", "chgcar", "chg", "aeccar", "locpot", "elfcar", "parchg")
            )
        ):
            eff_iso_file = in_path

        has_prebaked_iso = (
            is_plain_json
            and req.isosurface is None
            and isinstance(payload.get("isosurfaces"), list)
            and len(payload["isosurfaces"]) > 0
        )
        if not has_prebaked_iso and (eff_iso_file is not None or has_any_iso_file or payload.get("volumetric")):
            payload = attach_volumetric_isosurface_to_payload(
                payload,
                iso_path=eff_iso_file,
                iso_spec=iso_style_block,
                replicate=tuple(req.replicate),
                boundary=req.boundary,
            )
            payload_dirty = True

    # 7. Per-atom overrides
    if req.atom_color or req.atom_material or req.atom_style_override:
        from atmos_studio.elements import (
            bake_material_finish_names,
            normalize_atom_style_name,
            parse_atom_spec_assignments,
            resolve_per_atom_override,
        )

        syms = list(payload.get("symbols", []))
        n_at = len(syms)

        def _expand_per_atom_list(raw_ov: Any) -> list[str]:
            return [str(resolve_per_atom_override(raw_ov, i, n_at) or "") for i in range(n_at)]

        if req.atom_color:
            by_el, by_idx = parse_atom_spec_assignments(req.atom_color, num_atoms=n_at)
            if by_el:
                style_dict.setdefault("elements", {}).setdefault("colors", {}).update(by_el)
                style_dirty = True
            if by_idx:
                cur_ac = _expand_per_atom_list(payload.get("atom_colors"))
                for idx_k, val_c in by_idx.items():
                    cur_ac[idx_k] = val_c
                payload["atom_colors"] = cur_ac
                payload_dirty = True
        if req.atom_material:
            by_el, by_idx = parse_atom_spec_assignments(req.atom_material, num_atoms=n_at)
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
        if req.atom_style_override:
            by_el, by_idx = parse_atom_spec_assignments(req.atom_style_override, num_atoms=n_at)
            cur_as = _expand_per_atom_list(payload.get("atom_styles"))
            for i_at, sym_at in enumerate(syms):
                if sym_at in by_el:
                    cur_as[i_at] = normalize_atom_style_name(by_el[sym_at])
            for idx_k, val_s in by_idx.items():
                cur_as[idx_k] = normalize_atom_style_name(val_s)
            payload["atom_styles"] = cur_as
            payload_dirty = True

    # 8. Emitters & annotations
    if req.light_element:
        from atmos_studio.elements import resolve_style_light_sources

        style_dict.setdefault("light_sources", []).append(
            {
                "element": list(req.light_element),
                "color": req.light_color or "auto",
                "intensity": float(req.light_power if req.light_power is not None else 1.0),
                "halo": float(req.light_halo if req.light_halo is not None else 1.0),
            }
        )
        payload["light_sources"] = resolve_style_light_sources(
            payload.get("symbols", []),
            style_dict,
            payload.get("light_sources"),
            payload.get("site_labels"),
            payload.get("colors"),
        )
        style_dirty = True
        payload_dirty = True

    if req.measure or req.tilt or req.caption:
        from atmos_studio.core.measurements import parse_cli_annotation_specs

        parsed_ann = parse_cli_annotation_specs(req.measure, req.tilt, req.caption)
        if parsed_ann:
            cur_anns = style_dict.get("annotations")
            if not isinstance(cur_anns, list):
                cur_anns = []
            cur_anns.extend(parsed_ann)
            style_dict["annotations"] = cur_anns
            style_dirty = True

    # 9. Lattice planes
    cli_planes = list(req.plane or [])
    style_planes = style_dict.get("lattice_planes") or []
    if cli_planes or (style_planes and not isinstance(payload.get("lattice_planes"), list)):
        from atmos_studio.core.crystallography import normalize_lattice_planes
        from atmos_studio.viewport3d import build_lattice_plane_meshes

        all_planes = normalize_lattice_planes([*style_planes, *cli_planes])
        if cli_planes:
            style_dict["lattice_planes"] = all_planes
            style_dirty = True
        plane_basis = req.project_plane_basis or _plane_box_for_payload(payload, req.replicate, req.boundary)
        if plane_basis is None and cli_planes:
            raise ValueError("--plane needs a structure with a periodic 3D cell")
        if plane_basis is not None:
            payload["lattice_planes"] = build_lattice_plane_meshes(
                all_planes,
                plane_basis[0],
                origin=payload.get("origin") or (0.0, 0.0, 0.0),
                boundary=plane_basis[1],
            )
            payload_dirty = True

    # 10. Z-colormap, slice, z-depth-fade
    z_cmap_name = str(req.z_colormap or "none").strip().lower()
    if z_cmap_name != "none" and payload.get("positions"):
        from atmos_studio.viewport3d import compute_z_colormap_colors

        payload["colors"] = compute_z_colormap_colors(payload["positions"], z_cmap_name)[0]
        payload["z_colormap"] = z_cmap_name
        payload_dirty = True

    slice_mode_arg = str(req.slice_mode or "none").strip().lower()
    if req.z_depth_fade or slice_mode_arg != "none":
        from atmos_studio.core.measurements import compute_depth_fade_alphas
        from atmos_studio.viewport3d import compute_slice_mask

        pos_l = payload.get("positions", [])
        n_at_s = len(payload.get("symbols", []))
        if len(pos_l) == n_at_s and n_at_s > 0:
            raw_al = payload.get("alphas")
            cur_alphas = [float(a) for a in raw_al] if isinstance(raw_al, list) and len(raw_al) == n_at_s else [1.0] * n_at_s
            if req.z_depth_fade:
                z_al = compute_depth_fade_alphas(pos_l, min_alpha=0.25, max_alpha=1.0)
                cur_alphas = [round(a * za, 3) for a, za in zip(cur_alphas, z_al, strict=True)]
            if slice_mode_arg != "none":
                raw_d = 0.5 if req.slice_depth is None else float(req.slice_depth)
                if not math.isfinite(raw_d):
                    raise ValueError(f"slice_depth must be finite, got {req.slice_depth!r}")
                depth_frac = max(0.05, min(1.0, raw_d / 100.0 if raw_d > 1.0 else raw_d))
                has_c = bool(payload.get("has_cell", False))
                s_mask = compute_slice_mask(
                    pos_l,
                    mode=slice_mode_arg,
                    depth_fraction=depth_frac,
                    cell_vecs=payload.get("cell") if has_c else None,
                    origin=payload.get("origin") if has_c else None,
                )
                cur_alphas = [a if keep else 0.0 for a, keep in zip(cur_alphas, s_mask, strict=True)]
            payload["alphas"] = cur_alphas
            payload_dirty = True

    from atmos_studio.core.atom_display import apply_atom_display, drop_sliced_polyhedra

    shown, display_info = apply_atom_display(payload, req.display)
    if shown is not payload:
        payload = shown
        payload_dirty = True
        if req.display is not None and req.display.slice_z == "auto" and not display_info.get("sliced_atoms"):
            warnings.warn("--slice-z auto found no slab/molecules/slab sandwich; nothing was hidden", UserWarning, stacklevel=2)

    # 11. Polyhedra (preserving pre-baked in style mode, forwarding BondRules)
    poly_mode = str(req.polyhedra or "style").lower()
    poly_cfg = style_dict.get("polyhedra", {})
    style_poly_enabled = isinstance(poly_cfg, dict) and bool(poly_cfg.get("enabled", False))
    need_poly_compute = poly_mode == "auto" or (
        poly_mode == "style" and style_poly_enabled and "polyhedra" not in payload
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
    drop_sliced_polyhedra(payload)

    # 12. Dynamic crop_z
    crop_spec = parse_crop_z(req.crop_z)
    if crop_spec.mode == "auto":
        from atmos_studio.core.composer import _auto_slab_crop_z

        eff_crop_z = _auto_slab_crop_z(payload) or AUTO_CROP_MARGINS
    else:
        eff_crop_z = explicit_crop_margins(crop_spec, payload.get("positions", []))

    # 13. Resolution, samples & camera/DOF overrides
    def_res = (style_dict.get("camera", {}) or {}).get("default_resolution", [1400, 1400])
    res_w, res_h = req.resolution if req.resolution is not None else (int(def_res[0]), int(def_res[1]))
    eff_samples = (
        int(req.samples)
        if req.samples is not None
        else int((style_dict.get("render", {}) or {}).get("samples", 64))
    )
    eff_dpi = req.dpi if req.dpi is not None else (style_dict.get("render", {}) or {}).get("dpi")
    eff_dpi_int = int(eff_dpi) if eff_dpi is not None else None

    eff_view: str | dict[str, Any] = pre_view_dict if pre_view_dict is not None else raw_view_arg
    eff_fit_view = bool(req.fit_view)
    need_cam_override = any(
        v is not None
        for v in (req.zoom, req.orbit, req.center_element, req.focus_element, req.dof_blur, req.dof_fstop)
    )
    if need_cam_override:
        import numpy as np
        from atmos_studio.viewport3d import ViewportScene, preset_to_quat, quat_to_axes

        aspect = res_w / max(1, res_h)
        vp = ViewportScene.from_neutral_dict(
            payload,
            style=style_dict,
            radius_scale=eff_radius_scale,
            bonds_mode=eff_bonds,
            bond_color=req.bond_color,
            show_cell=not req.no_cell,
        )
        if pre_view_dict is not None:
            vp.apply_view_dict(pre_view_dict, aspect=aspect, crop_z=eff_crop_z, fit_override=eff_fit_view)
        else:
            q = preset_to_quat(raw_view_arg, vp.cell_vecs if vp.has_cell else None)
            vp.fit_camera(quat=q, aspect=aspect, crop_z=eff_crop_z)

        if req.center_element:
            el_set = {str(e).strip() for e in req.center_element}
            syms = payload.get("symbols", [])
            pos = payload.get("positions", [])
            pts = [pos[i] for i, sym in enumerate(syms) if str(sym) in el_set and i < len(pos)]
            if pts:
                vp.target = np.mean(np.asarray(pts, dtype=np.float64), axis=0)

        if req.orbit is not None:
            vp.orbit(math.radians(float(req.orbit[0])), math.radians(float(req.orbit[1])))

        if req.zoom is not None and float(req.zoom) > 0.0:
            vp.zoom(1.0 / float(req.zoom))

        if req.focus_element or req.dof_blur is not None or req.dof_fstop is not None:
            fp: np.ndarray | None = None
            if req.focus_element:
                f_set = {str(e).strip() for e in req.focus_element}
                syms = payload.get("symbols", [])
                pos = payload.get("positions", [])
                pts_f = [pos[i] for i, sym in enumerate(syms) if str(sym) in f_set and i < len(pos)]
                if pts_f:
                    fp = np.mean(np.asarray(pts_f, dtype=np.float64), axis=0)
            _, _, back = quat_to_axes(vp.quat)
            offset = float(np.dot(fp - vp.target, back)) if fp is not None else 0.0
            if req.dof_blur is not None:
                db_f = float(req.dof_blur)
                if not math.isfinite(db_f):
                    raise ValueError(f"dof_blur must be finite, got {req.dof_blur!r}")
                blur_v = max(0.05, min(2.0, db_f))
            elif req.dof_fstop is not None:
                fs_f = float(req.dof_fstop)
                if not math.isfinite(fs_f):
                    raise ValueError(f"dof_fstop must be finite, got {req.dof_fstop!r}")
                blur_v = max(0.15, min(2.0, 2.4 / max(0.5, fs_f)))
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
            if req.dof_fstop is not None:
                vp.dof_fstop = float(req.dof_fstop)

        eff_view = validate_view_dict(vp.to_view_dict(res_w, res_h))
        eff_fit_view = False

    if style_dirty:
        style_dict = validate_style_dict(style_dict)

    # 14. Serialize payload ONCE and hash content for geom_key (Should-Fix #4)
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()

    mat_cfg = style_dict.get("material") if isinstance(style_dict.get("material"), dict) else {}
    style_geom = {k: v for k, v in style_dict.items() if k not in ("material", "world", "render", "overlays")}
    geom_meta = {
        "payload_sha256": payload_sha256,
        "bonds": eff_bonds,
        "bond_color": req.bond_color,
        "radius_scale": eff_radius_scale,
        "crop_z": list(eff_crop_z) if eff_crop_z is not None else None,
        "no_cell": bool(req.no_cell),
        "style_geom": style_geom,
        "material_structural": {
            "finish": mat_cfg.get("finish"),
            "preset": mat_cfg.get("preset"),
            "by_element": mat_cfg.get("by_element"),
            "by_site": mat_cfg.get("by_site"),
        },
    }
    geom_key = hashlib.sha256(json.dumps(geom_meta, sort_keys=True).encode("utf-8")).hexdigest()[:24]
    scene_meta = {
        "geom_key": geom_key,
        "style": style_dict,
        "samples": eff_samples,
        "background": req.background,
        "legend": bool(req.legend or (style_dict.get("overlays") or {}).get("legend", False)),
        "view": eff_view,
        "fit_view": eff_fit_view,
        "resolution": [res_w, res_h],
    }
    scene_key = hashlib.sha256(json.dumps(scene_meta, sort_keys=True).encode("utf-8")).hexdigest()[:24]

    return ResolvedScene(
        payload=payload,
        style=style_dict,
        view=eff_view,
        crop_z=eff_crop_z,
        resolution=(res_w, res_h),
        dpi=eff_dpi_int,
        samples=eff_samples,
        bonds=eff_bonds,
        bond_color=req.bond_color,
        radius_scale=eff_radius_scale,
        no_cell=bool(req.no_cell),
        fit_view=eff_fit_view,
        background=req.background,
        legend=bool(req.legend or (style_dict.get("overlays") or {}).get("legend", False)),
        raw_rgba=bool(req.raw_rgba),
        project_overlays=req.project_overlays,
        payload_bytes=payload_bytes,
        payload_sha256=payload_sha256,
        geom_key=geom_key,
        scene_key=scene_key,
        style_path=style_path,
        style_dirty=style_dirty,
        payload_dirty=payload_dirty,
        source_json_path=source_json_path,
        project_warnings=project_warnings,
    )
