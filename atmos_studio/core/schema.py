"""Zero-external-dependency declarative JSON Schema v1.0 validator for ATMOS Studio.

Uses Python standard library only so it runs identically in system Python,
``atmos_studio.core`` (Qt/ASE/Tk-free), PyInstaller bundles, and Blender's
embedded Python interpreter.
"""

from __future__ import annotations

import copy
import difflib
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

SCHEMA_VERSION: str = "1.0"

_VIEW_KEYS: frozenset[str] = frozenset({
    "camera_type",
    "location",
    "rotation_quaternion",
    "preset",
    "ortho_scale",
    "lens",
    "sensor_fit",
    "sensor_width",
    "sensor_height",
    "clip_start",
    "clip_end",
    "resolution",
    "fit_to_scene",
    "dof_enabled",
    "dof_focus_distance",
    "dof_focus_offset",
    "dof_aperture",
    "dof_fstop",
    "fstop",
    "dof_blades",
})

_STYLE_KEYS: frozenset[str] = frozenset({
    "name",
    "description",
    "elements",
    "material",
    "atom_mesh",
    "bonds",
    "cell",
    "polyhedra",
    "light_sources",
    "camera",
    "lighting",
    "world",
    "render",
    "overlays",
    "annotations",
    "vectors",
    "isosurfaces",
    "lattice_planes",
    "dimers",
})


class SchemaValidationError(ValueError):
    """Raised when an ATMOS style or view configuration fails v1.0 validation."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        self.message = message
        super().__init__(f"{path}: {message}" if path else message)


def _join_path(parent: str, key: str | int) -> str:
    if isinstance(key, int):
        base = "$" if parent in ("", "$") else parent
        return f"{base}[{key}]"
    if parent in ("", "$"):
        return key
    return f"{parent}.{key}"


def _schema_path(kind: str) -> Path:
    norm = str(kind or "").strip().lower()
    if norm not in ("style", "view"):
        raise SchemaValidationError("$", f"Unknown schema kind {kind!r}; expected 'style' or 'view'.")
    fname = f"{norm}.v1.schema.json"
    here = Path(__file__).resolve().parent
    candidates: list[Path] = [
        here.parent / "schemas" / fname,
        here / "schemas" / fname,
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "atmos_studio" / "schemas" / fname)
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Packaged schema file not found: {fname} (searched {candidates})")


@lru_cache(maxsize=4)
def _load_schema_cached(kind: str) -> dict[str, Any]:
    path = _schema_path(kind)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SchemaValidationError("$", f"Schema file {path} must contain a JSON object.")
    return data


def load_schema(kind: str) -> dict[str, Any]:
    """Load the packaged Draft 2020-12 JSON Schema for ``'style'`` or ``'view'``."""
    norm = str(kind or "").strip().lower()
    if norm not in ("style", "view"):
        raise SchemaValidationError("$", f"Unknown schema kind {kind!r}; expected 'style' or 'view'.")
    return copy.deepcopy(_load_schema_cached(norm))


def _resolve_ref(ref: str, root_schema: dict[str, Any], path: str) -> dict[str, Any]:
    if not ref.startswith("#/$defs/"):
        raise SchemaValidationError(path, f"Unsupported JSON Schema $ref {ref!r}.")
    def_name = ref[len("#/$defs/"):]
    defs = root_schema.get("$defs")
    if not isinstance(defs, dict) or def_name not in defs:
        raise SchemaValidationError(path, f"Unresolved JSON Schema $ref {ref!r}.")
    target = defs[def_name]
    if not isinstance(target, dict):
        raise SchemaValidationError(path, f"Invalid $defs entry for {ref!r}.")
    return target


def _matches_json_type(value: Any, expected_type: str, path: str) -> bool:
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        try:
            fval = float(value)
        except OverflowError as exc:
            raise SchemaValidationError(path, f"Numeric value overflows float64: {value!r}.") from exc
        if not math.isfinite(fval):
            raise SchemaValidationError(path, f"Numeric value must be finite (no NaN/Inf), got {value!r}.")
        return True
    if expected_type == "null":
        return value is None
    raise SchemaValidationError(path, f"Unsupported schema type {expected_type!r}.")


def _type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _validate_node(value: Any, schema: dict[str, Any], root_schema: dict[str, Any], path: str) -> None:
    if "$ref" in schema:
        resolved = _resolve_ref(str(schema["$ref"]), root_schema, path)
        if len(schema) == 1:
            _validate_node(value, resolved, root_schema, path)
            return
        merged = dict(resolved)
        for k, v in schema.items():
            if k != "$ref":
                merged[k] = v
        _validate_node(value, merged, root_schema, path)
        return

    if "oneOf" in schema:
        branches = schema["oneOf"]
        errors: list[SchemaValidationError] = []
        matched = 0
        for branch in branches:
            try:
                _validate_node(value, branch, root_schema, path)
                matched += 1
            except SchemaValidationError as exc:
                errors.append(exc)
        if matched == 1:
            return
        if matched > 1:
            raise SchemaValidationError(path, "Value ambiguously matched multiple schema alternatives.")
        for err in errors:
            if err.path != path:
                raise err
        detail = "; ".join(dict.fromkeys(e.message for e in errors))
        raise SchemaValidationError(path, f"Value did not match allowed schema: {detail}")

    if "const" in schema:
        const_val = schema["const"]
        if isinstance(value, bool) != isinstance(const_val, bool) or value != const_val:
            raise SchemaValidationError(path, f"Expected constant {const_val!r}, got {value!r}.")

    if "enum" in schema:
        enum_vals = schema["enum"]
        ok = False
        for candidate in enum_vals:
            if isinstance(value, bool) == isinstance(candidate, bool) and value == candidate:
                ok = True
                break
        if not ok:
            raise SchemaValidationError(path, f"Invalid value {value!r}; expected one of {enum_vals!r}.")

    if "type" in schema:
        raw_t = schema["type"]
        allowed_types = [raw_t] if isinstance(raw_t, str) else list(raw_t)
        if not any(_matches_json_type(value, t, path) for t in allowed_types):
            exp = " | ".join(allowed_types)
            raise SchemaValidationError(path, f"Expected {exp}, got {_type_name(value)} ({value!r}).")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            raise SchemaValidationError(path, f"String must have length >= {schema['minLength']}, got {value!r}.")
        if "pattern" in schema and re.fullmatch(str(schema["pattern"]), value) is None:
            raise SchemaValidationError(path, f"String {value!r} does not match required pattern {schema['pattern']!r}.")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            fval = float(value)
        except OverflowError as exc:
            raise SchemaValidationError(path, f"Numeric value overflows float64: {value!r}.") from exc
        if not math.isfinite(fval):
            raise SchemaValidationError(path, f"Numeric value must be finite (no NaN/Inf), got {value!r}.")
        if "minimum" in schema and fval < float(schema["minimum"]):
            raise SchemaValidationError(path, f"Value {value!r} must be >= {schema['minimum']}.")
        if "exclusiveMinimum" in schema and fval <= float(schema["exclusiveMinimum"]):
            raise SchemaValidationError(path, f"Value {value!r} must be > {schema['exclusiveMinimum']}.")
        if "maximum" in schema and fval > float(schema["maximum"]):
            raise SchemaValidationError(path, f"Value {value!r} must be <= {schema['maximum']}.")
        if "exclusiveMaximum" in schema and fval >= float(schema["exclusiveMaximum"]):
            raise SchemaValidationError(path, f"Value {value!r} must be < {schema['exclusiveMaximum']}.")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            raise SchemaValidationError(path, f"Array must have at least {schema['minItems']} items, got {len(value)}.")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            raise SchemaValidationError(path, f"Array must have at most {schema['maxItems']} items, got {len(value)}.")
        if "items" in schema and isinstance(schema["items"], dict):
            item_schema = schema["items"]
            for idx, item in enumerate(value):
                _validate_node(item, item_schema, root_schema, _join_path(path, idx))

    if isinstance(value, dict):
        props = schema.get("properties", {})
        if not isinstance(props, dict):
            props = {}
        for req_key in schema.get("required", []):
            if req_key not in value:
                raise SchemaValidationError(_join_path(path, str(req_key)), f"Missing required property {req_key!r}.")

        add_props = schema.get("additionalProperties", True)
        for key, sub_val in value.items():
            if not isinstance(key, str):
                raise SchemaValidationError(path, f"Object keys must be strings, got {type(key).__name__}.")
            sub_path = _join_path(path, key)
            if key in props:
                _validate_node(sub_val, props[key], root_schema, sub_path)
            elif add_props is False:
                close = difflib.get_close_matches(key, sorted(props.keys()), n=1, cutoff=0.6)
                hint = f" (did you mean {close[0]!r}?)" if close else ""
                raise SchemaValidationError(sub_path, f"Unknown property {key!r}{hint}.")
            elif isinstance(add_props, dict):
                _validate_node(sub_val, add_props, root_schema, sub_path)


def _infer_kind(data: dict[str, Any], path: Path | None = None) -> str:
    if path is not None:
        name_l = path.name.lower()
        if name_l.endswith(".view.json") or name_l == "view.json" or name_l.endswith("_view.json"):
            return "view"
        if name_l.endswith(".style.json") or name_l == "style.json" or name_l.endswith("_style.json"):
            return "style"

    has_view = any(k in data for k in _VIEW_KEYS)
    has_style = any(k in data for k in _STYLE_KEYS)
    if has_view and not has_style:
        return "view"
    if has_style and not has_view:
        return "style"
    if has_view and has_style:
        raise SchemaValidationError(
            "$",
            "Document contains both style and view top-level keys; specify kind='style' or kind='view'.",
        )

    if path is not None and "styles" in {p.lower() for p in path.parts}:
        return "style"

    unknown_keys = [k for k in data if k not in ("schema_version", "version") and isinstance(k, str)]
    for uk in unknown_keys:
        if difflib.get_close_matches(uk, sorted(_VIEW_KEYS), n=1, cutoff=0.6) and not difflib.get_close_matches(
            uk, sorted(_STYLE_KEYS), n=1, cutoff=0.6
        ):
            return "view"
    return "style"


def _parse_supported_version(raw_ver: Any, field: str = "schema_version") -> str:
    if isinstance(raw_ver, bool):
        raise SchemaValidationError(field, f"Unsupported {field}: {raw_ver!r}. Expected '1.0'.")
    if raw_ver is None:
        return SCHEMA_VERSION
    if isinstance(raw_ver, int) and raw_ver == 1:
        return SCHEMA_VERSION
    if isinstance(raw_ver, float):
        if not math.isfinite(raw_ver):
            raise SchemaValidationError(field, f"Unsupported {field}: {raw_ver!r}.")
        if math.isclose(raw_ver, 0.1, rel_tol=0.0, abs_tol=1e-9):
            return "0.1"
        if math.isclose(raw_ver, 1.0, rel_tol=0.0, abs_tol=1e-9):
            return SCHEMA_VERSION
        raise SchemaValidationError(field, f"Unsupported {field}: {raw_ver!r}. Expected '1.0'.")
    if isinstance(raw_ver, str):
        norm = raw_ver.strip()
        if norm == "0.1":
            return "0.1"
        if norm in ("1", "1.0"):
            return SCHEMA_VERSION
        raise SchemaValidationError(field, f"Unsupported {field}: {raw_ver!r}. Expected '1.0'.")
    raise SchemaValidationError(field, f"Unsupported {field} type: {type(raw_ver).__name__}.")


def _normalize_legacy_version(out: dict[str, Any]) -> None:
    if "schema_version" in out:
        raw_ver = out["schema_version"]
        parsed_sv = _parse_supported_version(raw_ver, "schema_version")
        if "version" in out:
            legacy_ver = out.pop("version")
            parsed_lv = _parse_supported_version(legacy_ver, "version")
            if parsed_lv != parsed_sv:
                raise SchemaValidationError(
                    "version",
                    f"Conflicting 'version' ({legacy_ver!r}) alongside 'schema_version' ({raw_ver!r}).",
                )
    elif "version" in out:
        raw_ver = out.pop("version")
        _parse_supported_version(raw_ver, "version")
    out["schema_version"] = SCHEMA_VERSION


def upgrade_legacy_dict(data: dict[str, Any], kind: str = "auto") -> dict[str, Any]:
    """Return a deep-copied v1.0 dictionary upgraded from legacy v0.1/v1/unversioned data.

    Never mutates ``data`` in-place. Rejects unsupported future versions and booleans.
    """
    if not isinstance(data, dict):
        raise SchemaValidationError("$", f"Expected JSON object (dict), got {type(data).__name__}.")

    norm_kind = str(kind or "auto").strip().lower()
    if norm_kind not in ("auto", "style", "view"):
        raise SchemaValidationError("$", f"Unknown kind {kind!r}; expected 'auto', 'style', or 'view'.")
    eff_kind = _infer_kind(data) if norm_kind == "auto" else norm_kind

    out = copy.deepcopy(data)
    _normalize_legacy_version(out)

    if eff_kind == "view":
        if "camera_type" in out and isinstance(out["camera_type"], str):
            out["camera_type"] = out["camera_type"].strip().upper()
        if "sensor_fit" in out and isinstance(out["sensor_fit"], str):
            out["sensor_fit"] = out["sensor_fit"].strip().upper()
        if "fstop" in out:
            fstop_val = out.pop("fstop")
            if "dof_fstop" not in out:
                out["dof_fstop"] = fstop_val
        return out

    # Style legacy alias normalization
    render = out.get("render")
    if isinstance(render, dict):
        if "transparent" in render:
            trans_val = render.pop("transparent")
            if "film_transparent" not in render:
                render["film_transparent"] = trans_val
        if "resolution" in render:
            res_val = render.pop("resolution")
            cam = out.get("camera")
            if cam is None:
                cam = {}
                out["camera"] = cam
            if isinstance(cam, dict) and "default_resolution" not in cam:
                cam["default_resolution"] = res_val

    lighting = out.get("lighting")
    if isinstance(lighting, dict):
        if "background_strength" in lighting:
            bg_str = lighting.pop("background_strength")
            world = out.get("world")
            if world is None:
                world = {}
                out["world"] = world
            if isinstance(world, dict) and "strength" not in world:
                world["strength"] = bg_str
        if "background_color" in lighting:
            bg_col = lighting.pop("background_color")
            if isinstance(bg_col, list) and len(bg_col) == 3:
                bg_col = list(bg_col) + [1.0]
            world = out.get("world")
            if world is None:
                world = {}
                out["world"] = world
            if isinstance(world, dict) and "color" not in world:
                world["color"] = bg_col

    camera = out.get("camera")
    if isinstance(camera, dict):
        if "type" in camera and isinstance(camera["type"], str):
            camera["type"] = camera["type"].strip().upper()
        if "sensor_fit" in camera and isinstance(camera["sensor_fit"], str):
            camera["sensor_fit"] = camera["sensor_fit"].strip().upper()
        dof = camera.get("dof")
        if isinstance(dof, dict) and "aperture_fstop" in dof:
            ap_fstop = dof.pop("aperture_fstop")
            if "fstop" not in dof:
                dof["fstop"] = ap_fstop

    material = out.get("material")
    if isinstance(material, dict):
        # Canonicalize legacy ATMOS finish aliases while leaving unknown typos for validate_style_dict to reject.
        _legacy_fin_aliases = {
            "atmos_porcelain": "clay",
            "porcelain": "clay",
            "atmos porcelain": "clay",
            "atmospheric porcelain": "clay",
            "atmos_mist": "atmos_haze",
            "mist": "atmos_haze",
            "atmos mist": "atmos_haze",
            "atmospheric mist": "atmos_haze",
            "atmos_satin": "atmos_brushed",
            "satin": "atmos_brushed",
            "atmos satin": "atmos_brushed",
            "atmospheric satin": "atmos_brushed",
        }

        def _canon_fin(val: Any) -> Any:
            if isinstance(val, str):
                k = val.strip().lower()
                return _legacy_fin_aliases.get(k, val)
            return val

        for name_k in ("finish", "preset"):
            if name_k in material:
                material[name_k] = _canon_fin(material[name_k])
        for sub_k in ("metal", "nonmetal"):
            sub = material.get(sub_k)
            if isinstance(sub, dict):
                for name_k in ("finish", "preset"):
                    if name_k in sub:
                        sub[name_k] = _canon_fin(sub[name_k])
        for map_k in ("by_element", "by_site"):
            entries = material.get(map_k)
            if isinstance(entries, dict):
                for target, spec in list(entries.items()):
                    if isinstance(spec, str):
                        entries[target] = _canon_fin(spec)
                    elif isinstance(spec, dict):
                        for name_k in ("finish", "preset"):
                            if name_k in spec:
                                spec[name_k] = _canon_fin(spec[name_k])

    overlays = out.get("overlays")
    if isinstance(overlays, dict):
        for old_k, new_k in (("show_axes", "axes"), ("show_scale_bar", "scale_bar"), ("show_labels", "labels")):
            if old_k in overlays:
                ov_val = overlays.pop(old_k)
                if new_k not in overlays:
                    overlays[new_k] = ov_val

    annotations = out.get("annotations")
    if isinstance(annotations, list):
        for ann in annotations:
            if not isinstance(ann, dict):
                continue
            if "type" in ann:
                t_val = ann.pop("type")
                if "kind" not in ann:
                    ann["kind"] = t_val
            if isinstance(ann.get("kind"), str) and ann["kind"].strip().lower() in ("note", "callout"):
                ann["kind"] = "caption"
            if "side" in ann:
                s_val = ann.pop("side")
                if "pos" not in ann:
                    ann["pos"] = s_val
            if isinstance(ann.get("pos"), str):
                ann["pos"] = ann["pos"].strip().lower().replace("_", "-")

    return out


def _validate_style_semantics(data: dict[str, Any]) -> None:
    cam = data.get("camera")
    if isinstance(cam, dict) and "clip_start" in cam and "clip_end" in cam:
        if float(cam["clip_end"]) <= float(cam["clip_start"]):
            raise SchemaValidationError(
                "camera.clip_end",
                f"clip_end ({cam['clip_end']!r}) must be > clip_start ({cam['clip_start']!r}).",
            )

    poly = data.get("polyhedra")
    if isinstance(poly, dict) and "min_vertices" in poly and "max_vertices" in poly:
        if int(poly["max_vertices"]) < int(poly["min_vertices"]):
            raise SchemaValidationError(
                "polyhedra.max_vertices",
                f"max_vertices ({poly['max_vertices']!r}) must be >= min_vertices ({poly['min_vertices']!r}).",
            )

    vecs = data.get("vectors")
    if isinstance(vecs, dict):
        vmin = vecs.get("vmin")
        vmax = vecs.get("vmax")
        if vmin is not None and vmax is not None and float(vmax) < float(vmin):
            raise SchemaValidationError(
                "vectors.vmax",
                f"vmax ({vmax!r}) must be >= vmin ({vmin!r}).",
            )

    isos = data.get("isosurfaces")
    if isinstance(isos, dict):
        if "isovalue" in isos and float(isos["isovalue"]) == 0.0:
            raise SchemaValidationError("isosurfaces.isovalue", "isovalue must be non-zero.")
    elif isinstance(isos, list):
        for idx, iso_item in enumerate(isos):
            if isinstance(iso_item, dict) and "isovalue" in iso_item and float(iso_item["isovalue"]) == 0.0:
                raise SchemaValidationError(f"isosurfaces[{idx}].isovalue", "isovalue must be non-zero.")

    planes = data.get("lattice_planes")
    if isinstance(planes, list):
        for idx, plane in enumerate(planes):
            hkl = plane.get("hkl") if isinstance(plane, dict) else None
            if isinstance(hkl, list) and len(hkl) == 3 and all(int(v) == 0 for v in hkl):
                raise SchemaValidationError(f"lattice_planes[{idx}].hkl", "(0 0 0) does not define a lattice plane.")

    dimers = data.get("dimers")
    if isinstance(dimers, dict):
        d_min = float(dimers.get("min_dist", 0.85))
        d_cut = float(dimers.get("cutoff", 1.65))
        if d_min >= d_cut:
            raise SchemaValidationError(
                "dimers.min_dist",
                f"min_dist ({d_min!r}) must be < cutoff ({d_cut!r}).",
            )


def _validate_view_semantics(data: dict[str, Any]) -> None:
    if "clip_start" in data and "clip_end" in data:
        if float(data["clip_end"]) <= float(data["clip_start"]):
            raise SchemaValidationError(
                "clip_end",
                f"clip_end ({data['clip_end']!r}) must be > clip_start ({data['clip_start']!r}).",
            )

    if "rotation_quaternion" in data:
        q = data["rotation_quaternion"]
        norm_sq = sum(float(v) * float(v) for v in q)
        if not math.isfinite(norm_sq) or norm_sq <= 1e-12:
            raise SchemaValidationError("rotation_quaternion", "rotation_quaternion must have non-zero norm.")


def validate_style_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate a v1.0 style dictionary (Fail-Fast; raises ``SchemaValidationError``)."""
    if not isinstance(data, dict):
        raise SchemaValidationError("$", f"Expected JSON object (dict), got {type(data).__name__}.")
    schema = _load_schema_cached("style")
    _validate_node(data, schema, schema, "$")
    _validate_style_semantics(data)
    return copy.deepcopy(data)


def validate_view_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Strictly validate a v1.0 view dictionary (Fail-Fast; raises ``SchemaValidationError``)."""
    if not isinstance(data, dict):
        raise SchemaValidationError("$", f"Expected JSON object (dict), got {type(data).__name__}.")
    schema = _load_schema_cached("view")
    _validate_node(data, schema, schema, "$")
    _validate_view_semantics(data)
    return copy.deepcopy(data)


def validate_dict(data: dict[str, Any], kind: str = "auto", *, upgrade: bool = False) -> dict[str, Any]:
    """Validate a style or view dictionary, optionally upgrading legacy formats first."""
    if not isinstance(data, dict):
        raise SchemaValidationError("$", f"Expected JSON object (dict), got {type(data).__name__}.")
    norm_kind = str(kind or "auto").strip().lower()
    if norm_kind not in ("auto", "style", "view"):
        raise SchemaValidationError("$", f"Unknown kind {kind!r}; expected 'auto', 'style', or 'view'.")
    eff_kind = _infer_kind(data) if norm_kind == "auto" else norm_kind
    payload = upgrade_legacy_dict(data, kind=eff_kind) if upgrade else data
    if eff_kind == "view":
        return validate_view_dict(payload)
    return validate_style_dict(payload)


def validate_file(path: Path | str, kind: str = "auto", *, upgrade: bool = False) -> dict[str, Any]:
    """Load and validate a ``.style.json`` or ``.view.json`` file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SchemaValidationError(str(p), f"Invalid JSON syntax: {exc}") from exc
    if not isinstance(raw, dict):
        raise SchemaValidationError(str(p), f"Expected top-level JSON object, got {type(raw).__name__}.")

    norm_kind = str(kind or "auto").strip().lower()
    if norm_kind not in ("auto", "style", "view"):
        raise SchemaValidationError("$", f"Unknown kind {kind!r}; expected 'auto', 'style', or 'view'.")
    eff_kind = _infer_kind(raw, path=p) if norm_kind == "auto" else norm_kind
    payload = upgrade_legacy_dict(raw, kind=eff_kind) if upgrade else raw
    if eff_kind == "view":
        return validate_view_dict(payload)
    return validate_style_dict(payload)
