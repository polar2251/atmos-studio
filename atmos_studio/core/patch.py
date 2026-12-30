"""Zero-dependency 1-line declarative patch engine with fuzzy error correction.

Supports compact style, view, and per-atom/element/selection patches shared by:
- ``atmos patch`` CLI subcommand
- ``atmos_patch`` MCP tool
- In-viewport ``Ctrl+K`` inline command bar (0 ms local execution)

Examples:
    ``bonds.radius=0.14; elements.radius_scale=0.88``
    ``atom[Pt].color=#475569; atom[0,1].glow=true``
    ``@sel.style=ball-and-stick; @sel.color=#1E7A56``
    ``view.preset=iso; view.ortho_scale=18.5; render.samples=128``
"""

from __future__ import annotations

import copy
import difflib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Sequence

from atmos_studio.elements import bake_material_finish_names
from atmos_studio.finishes import FINISH_KEYS, normalize_finish_key
from atmos_studio.core.schema import (
    SCHEMA_VERSION,
    SchemaValidationError,
    load_schema,
    upgrade_legacy_dict,
    validate_style_dict,
    validate_view_dict,
)

_RE_ATOM_SELECTOR = re.compile(r"^(?:atom\[([^\]]+)\]|(@sel))\.([A-Za-z_][A-Za-z0-9_]*)$")
_RE_ELEMENT_TOKEN = re.compile(r"^[A-Z][a-z]?$")
_RE_INDEX_RANGE = re.compile(r"^(\d+)-(\d+)$")
_RE_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")
_RE_RES_PAIR = re.compile(r"^(\d+)\s*[xX,]\s*(\d+)$")

_VALID_ATOM_STYLE_NAMES: tuple[str, ...] = ("vdw", "ball-and-stick", "licorice")
_ATOM_STYLE_ALIASES: dict[str, str] = {
    "vdw": "vdw",
    "van-der-waals": "vdw",
    "spacefill": "vdw",
    "ball-and-stick": "ball-and-stick",
    "ball_and_stick": "ball-and-stick",
    "ballstick": "ball-and-stick",
    "bas": "ball-and-stick",
    "licorice": "licorice",
    "stick": "licorice",
    "sticks": "licorice",
}
_VIEW_PRESET_ALIASES: dict[str, str] = {
    "top": "c",
    "side": "a",
    "front": "b",
}
_VALID_SELECTOR_PROPS: tuple[str, ...] = (
    "color",
    "radius",
    "scale",
    "alpha",
    "style",
    "finish",
    "glow",
    "hidden",
)
_VALID_FINISH_PRESETS: tuple[str, ...] = FINISH_KEYS

_STYLE_SHORTHANDS: dict[str, str] = {
    "background": "render.background",
    "samples": "render.samples",
    "depth_fog": "render.depth_fog",
    "palette": "elements.color_palette",
    "radius_scale": "elements.radius_scale",
    "radius_mode": "elements.radius_mode",
    "bond_radius": "bonds.radius",
    "bond_mode": "bonds.mode",
    "cell_enabled": "cell.enabled",
    "polyhedra_enabled": "polyhedra.enabled",
    "dimers_enabled": "dimers.enabled",
    "dimers_cutoff": "dimers.cutoff",
    "dimers_order": "dimers.bond_order",
    "dimers_envelope": "dimers.envelope",
    "legend": "overlays.legend",
    "axes": "overlays.axes",
    "scale_bar": "overlays.scale_bar",
}

_MAX_RANGE_SPAN = 100_000


class PatchError(ValueError):
    """Raised when a declarative 1-line patch expression is invalid."""

    def __init__(self, message: str, *, expr: str = "", suggestion: str | None = None) -> None:
        self.expr = expr
        self.suggestion = suggestion
        super().__init__(message)


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write *data* as formatted UTF-8 JSON to *path*."""
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".atmos_patch_", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        os.replace(tmp_name, out)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def fuzzy_suggest(
    token: str,
    candidates: Sequence[str],
    *,
    n: int = 1,
    cutoff: float = 0.55,
) -> str | None:
    """Return the closest candidate for *token* using ``difflib``, or ``None``."""
    tok = str(token or "").strip()
    if not tok or not candidates:
        return None
    unique = list(dict.fromkeys(str(c) for c in candidates if str(c)))
    low_map = {c.lower(): c for c in unique}
    if tok.lower() in low_map:
        return low_map[tok.lower()]
    matches = difflib.get_close_matches(tok.lower(), list(low_map.keys()), n=max(1, int(n)), cutoff=float(cutoff))
    if not matches:
        return None
    return low_map[matches[0]]


def format_fuzzy_hint(token: str, candidates: Sequence[str], *, cutoff: float = 0.55) -> str:
    """Return a concise 1-line fuzzy suggestion suffix such as `` (did you mean 'radius'?)``."""
    best = fuzzy_suggest(token, candidates, cutoff=cutoff)
    if best:
        return f" (did you mean {best!r}?)"
    return ""


def _split_expressions(raw: str | Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, Sequence):
        items = [str(x) for x in raw]
    else:
        raise PatchError(f"Patch expressions must be a string or list of strings, got {type(raw).__name__}.")

    out: list[str] = []
    for chunk in items:
        buf: list[str] = []
        in_quote: str | None = None
        bracket_depth = 0
        for ch in chunk:
            if in_quote is not None:
                buf.append(ch)
                if ch == in_quote:
                    in_quote = None
                continue
            if ch in ("'", '"'):
                in_quote = ch
                buf.append(ch)
            elif ch == "[":
                bracket_depth += 1
                buf.append(ch)
            elif ch == "]":
                bracket_depth = max(0, bracket_depth - 1)
                buf.append(ch)
            elif ch in (";", "\n") and bracket_depth == 0:
                seg = "".join(buf).strip()
                if seg:
                    out.append(seg)
                buf = []
            else:
                buf.append(ch)
        tail = "".join(buf).strip()
        if tail:
            out.append(tail)
    return out


def parse_patch_expressions(raw: str | Sequence[str]) -> list[tuple[str, str]]:
    """Parse 1-line or multi-line ``key=value`` patch expressions into ``[(lhs, rhs), ...]``."""
    parts = _split_expressions(raw)
    if not parts:
        raise PatchError("No patch expressions provided (expected syntax like 'bonds.radius=0.14').")
    parsed: list[tuple[str, str]] = []
    for expr in parts:
        if "=" not in expr:
            raise PatchError(
                f"Invalid patch {expr!r}: missing '=' (expected 'key=value', e.g. 'bonds.radius=0.14').",
                expr=expr,
            )
        lhs, rhs = expr.split("=", 1)
        lhs_s = lhs.strip()
        rhs_s = rhs.strip()
        if not lhs_s or not rhs_s:
            raise PatchError(
                f"Invalid patch {expr!r}: both key and value must be non-empty.",
                expr=expr,
            )
        if len(rhs_s) >= 2 and rhs_s[0] == rhs_s[-1] and rhs_s[0] in ("'", '"'):
            rhs_s = rhs_s[1:-1]
        parsed.append((lhs_s, rhs_s))
    return parsed


def looks_like_patch_command(text: str) -> bool:
    """Return True when *text* looks like one or more deterministic ``key=value`` patch commands."""
    s = str(text or "").strip()
    if not s or s.startswith(">") or s.startswith("/"):
        return False
    segs = _split_expressions(s)
    if not segs:
        return False
    lhs_pat = re.compile(r"^(?:(?:@sel|atom\[[^\]]+\])\.[A-Za-z_][A-Za-z0-9_]*|[A-Za-z_][A-Za-z0-9_.\-]*)$")
    for seg in segs:
        if "=" not in seg:
            return False
        lhs, rhs = seg.split("=", 1)
        if not lhs.strip() or not rhs.strip():
            return False
        if not lhs_pat.match(lhs.strip()):
            return False
    return True


def _resolve_schema_node(node: dict[str, Any], root_schema: dict[str, Any]) -> dict[str, Any]:
    cur = node
    seen: set[str] = set()
    while isinstance(cur, dict) and "$ref" in cur:
        ref = str(cur["$ref"])
        if ref in seen or not ref.startswith("#/"):
            break
        seen.add(ref)
        target: Any = root_schema
        for part in ref[2:].split("/"):
            target = target[part]
        cur = target
    return cur


def _parse_bool(raw: str, *, expr: str) -> bool:
    low = raw.strip().lower()
    if low in ("true", "yes", "on", "1"):
        return True
    if low in ("false", "no", "off", "0"):
        return False
    raise PatchError(
        f"Invalid boolean value {raw!r} in {expr!r} (expected true or false).",
        expr=expr,
    )


def _parse_number(raw: str, *, integer: bool, expr: str) -> int | float:
    s = raw.strip()
    try:
        if integer:
            if "." in s or "e" in s.lower():
                fval = float(s)
                if not math.isfinite(fval) or not fval.is_integer():
                    raise ValueError("not integer")
                return int(fval)
            return int(s)
        val = float(s)
        if not math.isfinite(val):
            raise ValueError("non-finite")
        return val
    except ValueError as exc:
        kind = "integer" if integer else "number"
        raise PatchError(f"Invalid {kind} value {raw!r} in {expr!r}.", expr=expr) from exc


def _coerce_value_for_schema(
    raw: str,
    schema_node: dict[str, Any],
    root_schema: dict[str, Any],
    *,
    expr: str,
    key_path: str,
) -> Any:
    node = _resolve_schema_node(schema_node, root_schema)

    if "oneOf" in node and isinstance(node["oneOf"], list):
        enum_choices: list[str] = []
        last_err: Exception | None = None
        for branch in node["oneOf"]:
            b_node = _resolve_schema_node(branch, root_schema)
            if "enum" in b_node and isinstance(b_node["enum"], list):
                enum_choices.extend(str(x) for x in b_node["enum"])
            try:
                return _coerce_value_for_schema(raw, b_node, root_schema, expr=expr, key_path=key_path)
            except PatchError as exc:
                last_err = exc
        hint = format_fuzzy_hint(raw, enum_choices) if enum_choices else ""
        if enum_choices:
            raise PatchError(
                f"Invalid value {raw!r} for '{key_path}'{hint}.",
                expr=expr,
                suggestion=fuzzy_suggest(raw, enum_choices),
            )
        raise last_err if isinstance(last_err, PatchError) else PatchError(
            f"Invalid value {raw!r} for '{key_path}'.", expr=expr
        )

    if "const" in node:
        if raw == str(node["const"]):
            return node["const"]
        raise PatchError(
            f"Invalid value {raw!r} for '{key_path}' (must be {node['const']!r}).",
            expr=expr,
            suggestion=str(node["const"]),
        )

    if "enum" in node and isinstance(node["enum"], list):
        s_raw = raw.strip()
        choices = [str(c) for c in node["enum"]]
        if (
            key_path.endswith("preset")
            and set(_VIEW_PRESET_ALIASES.values()).issubset(choices)
            and s_raw.lower() in _VIEW_PRESET_ALIASES
        ):
            return _VIEW_PRESET_ALIASES[s_raw.lower()]
        from atmos_studio.finishes import FINISH_KEYS, normalize_finish_key

        if set(FINISH_KEYS).issubset(choices):
            norm_fin = normalize_finish_key(s_raw)
            if norm_fin and norm_fin in choices:
                return norm_fin
        for c in node["enum"]:
            if s_raw == str(c):
                return c
            if isinstance(c, str) and s_raw.lower() == c.lower():
                return c
        hint = format_fuzzy_hint(s_raw, choices)
        raise PatchError(
            f"Invalid value {raw!r} for '{key_path}' (allowed: {choices}){hint}.",
            expr=expr,
            suggestion=fuzzy_suggest(s_raw, choices),
        )

    typ = node.get("type")
    if isinstance(typ, list):
        if "null" in typ and raw.strip().lower() in ("null", "none"):
            return None
        for sub_t in typ:
            if sub_t == "null":
                continue
            try:
                return _coerce_value_for_schema(raw, {**node, "type": sub_t}, root_schema, expr=expr, key_path=key_path)
            except PatchError:
                continue
        raise PatchError(f"Invalid value {raw!r} for '{key_path}'.", expr=expr)

    if typ == "boolean":
        return _parse_bool(raw, expr=expr)
    if typ == "integer":
        return _parse_number(raw, integer=True, expr=expr)
    if typ == "number":
        return _parse_number(raw, integer=False, expr=expr)
    if typ == "string":
        s = raw.strip()
        pat = node.get("pattern")
        if pat == "^#[0-9A-Fa-f]{6}$":
            if not _RE_HEX_COLOR.match(s):
                raise PatchError(
                    f"Invalid hex color {raw!r} for '{key_path}' (expected '#RRGGBB', e.g. '#1E7A56').",
                    expr=expr,
                )
            return s.upper()
        if pat and not re.match(str(pat), s):
            raise PatchError(f"Invalid string {raw!r} for '{key_path}'.", expr=expr)
        return s
    if typ == "array":
        s = raw.strip()
        if key_path.endswith("resolution"):
            m_res = _RE_RES_PAIR.match(s)
            if m_res:
                return [int(m_res.group(1)), int(m_res.group(2))]
        item_schema = _resolve_schema_node(node.get("items", {}), root_schema) if isinstance(node.get("items"), dict) else {}
        if s.startswith("[") and s.endswith("]"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    if item_schema:
                        coerced_list: list[Any] = []
                        for item in parsed:
                            if isinstance(item, str):
                                coerced_list.append(
                                    _coerce_value_for_schema(
                                        item, item_schema, root_schema, expr=expr, key_path=f"{key_path}[]"
                                    )
                                )
                            else:
                                coerced_list.append(item)
                        return coerced_list
                    return parsed
            except json.JSONDecodeError:
                s = s[1:-1]
        raw_items = [tok.strip() for tok in s.split(",") if tok.strip()]
        return [
            _coerce_value_for_schema(tok, item_schema, root_schema, expr=expr, key_path=f"{key_path}[]")
            for tok in raw_items
        ]
    if typ == "object":
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PatchError(f"Expected JSON object for '{key_path}', got {raw!r}.", expr=expr) from exc
        if not isinstance(obj, dict):
            raise PatchError(f"Expected JSON object for '{key_path}'.", expr=expr)
        return obj

    # Fallback untyped scalar
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _unwrap_object_branch(node: dict[str, Any], root_schema: dict[str, Any]) -> dict[str, Any]:
    """If *node* is a ``oneOf`` containing an object branch, return that object branch."""
    cur = _resolve_schema_node(node, root_schema)
    if isinstance(cur, dict) and "oneOf" in cur and isinstance(cur["oneOf"], list):
        for branch in cur["oneOf"]:
            b_node = _resolve_schema_node(branch, root_schema)
            if isinstance(b_node, dict) and (
                b_node.get("type") == "object"
                or isinstance(b_node.get("properties"), dict)
                or isinstance(b_node.get("additionalProperties"), dict)
            ):
                return b_node
    return cur


def _apply_dotted_schema_patch(
    target: dict[str, Any],
    parts: list[str],
    raw_val: str,
    root_schema: dict[str, Any],
    *,
    expr: str,
    prefix: str = "",
    is_style: bool = True,
) -> str:
    cur_obj = target
    cur_schema = _unwrap_object_branch(root_schema, root_schema)
    walked: list[str] = [prefix] if prefix else []

    for depth, key in enumerate(parts):
        is_last = depth == len(parts) - 1
        cur_schema = _unwrap_object_branch(cur_schema, root_schema)
        props = cur_schema.get("properties") if isinstance(cur_schema, dict) else None
        addl = cur_schema.get("additionalProperties") if isinstance(cur_schema, dict) else None

        next_schema: dict[str, Any] | None = None
        if isinstance(props, dict) and key in props:
            next_schema = _resolve_schema_node(props[key], root_schema)
        elif isinstance(addl, dict):
            next_schema = _resolve_schema_node(addl, root_schema)
        elif addl is True:
            next_schema = {}
        else:
            candidates = sorted(props.keys()) if isinstance(props, dict) else []
            if depth == 0 and not prefix and is_style:
                candidates = sorted(set(candidates) | set(_STYLE_SHORTHANDS.keys()) | {"atom_style", "view"})
            full_path = ".".join(walked + [key])
            sug = fuzzy_suggest(key, candidates)
            full_sug = ".".join(walked + [sug]) if sug else None
            hint = f" (did you mean {full_sug!r}?)" if full_sug else ""
            raise PatchError(
                f"Unknown key '{full_path}' in {expr!r}{hint}.",
                expr=expr,
                suggestion=full_sug,
            )

        walked.append(key)
        if is_last:
            coerced = _coerce_value_for_schema(
                raw_val,
                next_schema,
                root_schema,
                expr=expr,
                key_path=".".join(walked),
            )
            cur_obj[key] = coerced
            return ".".join(walked)

        next_obj_schema = _unwrap_object_branch(next_schema, root_schema)
        if (
            next_obj_schema.get("type") not in (None, "object")
            and "properties" not in next_obj_schema
            and not isinstance(next_obj_schema.get("additionalProperties"), dict)
        ):
            raise PatchError(
                f"Cannot traverse into non-object key '{'.'.join(walked)}' in {expr!r}.",
                expr=expr,
            )
        nxt_val = cur_obj.get(key)
        if not isinstance(nxt_val, dict):
            nxt_val = {}
            cur_obj[key] = nxt_val
        cur_obj = nxt_val
        cur_schema = next_obj_schema

    raise PatchError(f"Empty key path in {expr!r}.", expr=expr)


def _parse_atom_selector_targets(
    raw_sel: str,
    *,
    selection: Sequence[int] | None,
    expr: str,
) -> tuple[list[int], list[str]]:
    """Return ``(indices, elements)`` parsed from ``atom[...]`` or ``@sel``."""
    indices: list[int] = []
    elements: list[str] = []
    tokens = [tok.strip() for tok in raw_sel.split(",") if tok.strip()]
    if not tokens:
        raise PatchError(f"Empty atom selector in {expr!r}.", expr=expr)

    for tok in tokens:
        if tok == "@sel":
            if not selection:
                raise PatchError(
                    f"Selector '@sel' in {expr!r} requires at least one selected atom.",
                    expr=expr,
                )
            for idx in selection:
                iv = int(idx)
                if iv < 0:
                    raise PatchError(f"Negative atom index {iv} in selection.", expr=expr)
                indices.append(iv)
            continue
        m_range = _RE_INDEX_RANGE.match(tok)
        if m_range:
            lo, hi = int(m_range.group(1)), int(m_range.group(2))
            if hi < lo:
                raise PatchError(f"Invalid atom index range '{tok}' in {expr!r} (end < start).", expr=expr)
            if hi - lo > _MAX_RANGE_SPAN:
                raise PatchError(f"Atom index range '{tok}' exceeds safety limit ({_MAX_RANGE_SPAN}).", expr=expr)
            indices.extend(range(lo, hi + 1))
            continue
        if tok.isdigit():
            indices.append(int(tok))
            continue
        if _RE_ELEMENT_TOKEN.match(tok):
            elements.append(tok)
            continue
        raise PatchError(
            f"Invalid selector token {tok!r} in {expr!r} (expected integer index, 'a-b' range, element symbol, or '@sel').",
            expr=expr,
        )

    return list(dict.fromkeys(indices)), list(dict.fromkeys(elements))


def _update_light_sources(
    style: dict[str, Any],
    *,
    indices: list[int],
    elements: list[str],
    enabled: bool,
) -> None:
    lights = style.setdefault("light_sources", [])
    if not isinstance(lights, list):
        lights = []
        style["light_sources"] = lights

    if not enabled:
        idx_set = set(indices)
        el_set = set(elements)
        kept: list[dict[str, Any]] = []
        for entry in lights:
            if not isinstance(entry, dict):
                continue
            e_idx = entry.get("index")
            e_el = entry.get("element")
            if idx_set and e_idx is not None:
                cur_list = [int(x) for x in (e_idx if isinstance(e_idx, list) else [e_idx])]
                rem = [x for x in cur_list if x not in idx_set]
                if not rem:
                    continue
                new_entry = dict(entry)
                new_entry["index"] = rem
                kept.append(new_entry)
                continue
            if el_set and e_el is not None:
                cur_els = [str(x) for x in (e_el if isinstance(e_el, list) else [e_el])]
                rem_els = [x for x in cur_els if x not in el_set]
                if not rem_els:
                    continue
                new_entry = dict(entry)
                new_entry["element"] = rem_els if len(rem_els) > 1 else rem_els[0]
                kept.append(new_entry)
                continue
            kept.append(entry)
        style["light_sources"] = kept
        return

    # Idempotent update: strip any prior identical/overlapping entries before appending
    if indices:
        _update_light_sources(style, indices=indices, elements=[], enabled=False)
        style.setdefault("light_sources", []).append(
            {"index": list(indices), "color": "auto", "intensity": 3.5, "halo": 0.45}
        )
    if elements:
        _update_light_sources(style, indices=[], elements=elements, enabled=False)
        style.setdefault("light_sources", []).append(
            {
                "element": list(elements) if len(elements) > 1 else elements[0],
                "color": "auto",
                "intensity": 3.5,
                "halo": 0.45,
            }
        )


def _apply_atom_selector_patch(
    style: dict[str, Any],
    atom_overrides: list[dict[str, Any]],
    *,
    raw_sel: str,
    prop: str,
    raw_val: str,
    selection: Sequence[int] | None,
    symbols: Sequence[str] | None,
    site_labels: Sequence[str] | None,
    expr: str,
) -> str:
    prop_low = prop.strip().lower()
    if prop_low not in _VALID_SELECTOR_PROPS:
        hint = format_fuzzy_hint(prop_low, _VALID_SELECTOR_PROPS)
        raise PatchError(
            f"Unknown atom property '{prop}' in {expr!r} (allowed: {list(_VALID_SELECTOR_PROPS)}){hint}.",
            expr=expr,
            suggestion=fuzzy_suggest(prop_low, _VALID_SELECTOR_PROPS),
        )

    indices, elements = _parse_atom_selector_targets(raw_sel, selection=selection, expr=expr)

    # Validate & coerce value for the property
    val: Any
    if prop_low == "color":
        s = raw_val.strip()
        if not _RE_HEX_COLOR.match(s):
            raise PatchError(
                f"Invalid hex color {raw_val!r} in {expr!r} (expected '#RRGGBB', e.g. '#1E7A56').",
                expr=expr,
            )
        val = s.upper()
    elif prop_low == "radius":
        val = float(_parse_number(raw_val, integer=False, expr=expr))
        if val <= 0.0:
            raise PatchError(f"Atom radius must be > 0, got {val} in {expr!r}.", expr=expr)
    elif prop_low == "scale":
        val = float(_parse_number(raw_val, integer=False, expr=expr))
        if val <= 0.0:
            raise PatchError(f"Atom scale must be > 0, got {val} in {expr!r}.", expr=expr)
    elif prop_low == "alpha":
        val = float(_parse_number(raw_val, integer=False, expr=expr))
        if val < 0.0 or val > 1.0:
            raise PatchError(f"Atom alpha must be in [0.0, 1.0], got {val} in {expr!r}.", expr=expr)
    elif prop_low == "style":
        norm = _ATOM_STYLE_ALIASES.get(raw_val.strip().lower())
        if norm is None:
            hint = format_fuzzy_hint(raw_val, _VALID_ATOM_STYLE_NAMES)
            raise PatchError(
                f"Invalid atom style {raw_val!r} in {expr!r} (allowed: {list(_VALID_ATOM_STYLE_NAMES)}){hint}.",
                expr=expr,
                suggestion=fuzzy_suggest(raw_val, _VALID_ATOM_STYLE_NAMES),
            )
        val = norm
    elif prop_low == "finish":
        fin_key = normalize_finish_key(raw_val)
        if not fin_key:
            hint = format_fuzzy_hint(raw_val, _VALID_FINISH_PRESETS)
            raise PatchError(
                f"Invalid material finish {raw_val!r} in {expr!r} (allowed: {list(_VALID_FINISH_PRESETS)}){hint}.",
                expr=expr,
                suggestion=fuzzy_suggest(raw_val, _VALID_FINISH_PRESETS),
            )
        val = fin_key
    elif prop_low in ("glow", "hidden"):
        val = _parse_bool(raw_val, expr=expr)
    else:
        val = raw_val

    # Apply to schema-v1.0 style dict where expressible
    if elements:
        if prop_low == "color":
            ec = style.setdefault("elements", {}).setdefault("colors", {})
            for el in elements:
                ec[el] = val
        elif prop_low == "radius":
            er = style.setdefault("elements", {}).setdefault("radii", {})
            for el in elements:
                er[el] = val
        elif prop_low == "finish":
            bm = style.setdefault("material", {}).setdefault("by_element", {})
            for el in elements:
                bm[el] = val
        elif prop_low == "glow":
            _update_light_sources(style, indices=[], elements=elements, enabled=bool(val))

    if indices:
        if prop_low == "glow":
            _update_light_sources(style, indices=indices, elements=[], enabled=bool(val))
        elif site_labels is not None:
            n_labels = len(site_labels)
            matched_labels = [str(site_labels[i]) for i in indices if 0 <= i < n_labels]
            if matched_labels:
                if prop_low == "color":
                    sc = style.setdefault("elements", {}).setdefault("site_colors", {})
                    for sl in matched_labels:
                        sc[sl] = val
                elif prop_low == "radius":
                    sr = style.setdefault("elements", {}).setdefault("site_radii", {})
                    for sl in matched_labels:
                        sr[sl] = val
                elif prop_low == "finish":
                    bs = style.setdefault("material", {}).setdefault("by_site", {})
                    for sl in matched_labels:
                        bs[sl] = val
    if prop_low == "finish" and isinstance(style.get("material"), dict):
        site_el_map: dict[str, str] | None = None
        if site_labels is not None and symbols is not None:
            site_el_map = {
                str(sl): str(sym)
                for sl, sym in zip(site_labels, symbols)
                if str(sl)
            }
        bake_material_finish_names(style["material"], site_elements=site_el_map)

    # Expand element targets to indices when structure symbols are known for runtime GUI overrides
    expanded_indices = list(indices)
    if elements and symbols is not None:
        el_set = set(elements)
        for i, sym in enumerate(symbols):
            if str(sym) in el_set and i not in expanded_indices:
                expanded_indices.append(i)

    persisted_in_style = False
    if elements and prop_low in ("color", "radius", "finish", "glow"):
        persisted_in_style = True
    if indices:
        if prop_low == "glow":
            persisted_in_style = True
        elif site_labels is not None and prop_low in ("color", "radius", "finish"):
            n_labels = len(site_labels)
            if any(0 <= i < n_labels for i in indices):
                persisted_in_style = True

    atom_overrides.append(
        {
            "indices": expanded_indices,
            "elements": elements,
            "prop": prop_low,
            "value": val,
            "persisted_in_style": persisted_in_style,
        }
    )
    target_desc = ",".join([str(i) for i in indices] + elements)
    return f"atom[{target_desc}].{prop_low}"


def apply_patch_expressions(
    expressions: str | Sequence[str],
    *,
    style: dict[str, Any] | None = None,
    view: dict[str, Any] | None = None,
    selection: Sequence[int] | None = None,
    symbols: Sequence[str] | None = None,
    site_labels: Sequence[str] | None = None,
    default_target: str = "style",
) -> dict[str, Any]:
    """Apply declarative 1-line patches to ``style`` and/or ``view`` dicts with strict v1.0 validation.

    Returns a dictionary containing:
    - ``style``: validated copy of patched style dict (or ``None`` if not touched/provided)
    - ``view``: validated copy of patched view dict (or ``None`` if not touched/provided)
    - ``changed``: ordered list of changed key paths
    - ``atom_overrides``: list of per-atom/element override directives for desktop GUI application
    """
    pairs = parse_patch_expressions(expressions)
    style_schema = load_schema("style")
    view_schema = load_schema("view")

    try:
        new_style: dict[str, Any] | None = (
            upgrade_legacy_dict(copy.deepcopy(style), kind="style") if style is not None else None
        )
        new_view: dict[str, Any] | None = (
            upgrade_legacy_dict(copy.deepcopy(view), kind="view") if view is not None else None
        )
    except SchemaValidationError as exc:
        raise PatchError(f"Unsupported or invalid target config: {exc}") from exc
    style_touched = False
    view_touched = False
    changed: list[str] = []
    atom_overrides: list[dict[str, Any]] = []

    for lhs, rhs in pairs:
        expr = f"{lhs}={rhs}"

        # 1. Atom / element / @sel selector syntax
        m_sel = _RE_ATOM_SELECTOR.match(lhs)
        if m_sel:
            raw_sel = m_sel.group(1) if m_sel.group(1) is not None else str(m_sel.group(2))
            prop = str(m_sel.group(3))
            if new_style is None:
                new_style = {"schema_version": SCHEMA_VERSION}
            chg = _apply_atom_selector_patch(
                new_style,
                atom_overrides,
                raw_sel=raw_sel,
                prop=prop,
                raw_val=rhs,
                selection=selection,
                symbols=symbols,
                site_labels=site_labels,
                expr=expr,
            )
            style_touched = True
            changed.append(chg)
            continue

        # 2. Explicit view.<key> or default_target == "view"
        if lhs.startswith("view.") or (default_target == "view" and not lhs.startswith("style.")):
            v_key = lhs[5:] if lhs.startswith("view.") else lhs
            if new_view is None:
                new_view = {"schema_version": SCHEMA_VERSION}
            chg = _apply_dotted_schema_patch(
                new_view,
                v_key.split("."),
                rhs,
                view_schema,
                expr=expr,
                prefix="view" if lhs.startswith("view.") else "",
                is_style=False,
            )
            view_touched = True
            changed.append(chg)
            continue

        # 3. Style keys (strip optional 'style.' prefix)
        s_lhs = lhs[6:] if lhs.startswith("style.") else lhs
        if new_style is None:
            new_style = {"schema_version": SCHEMA_VERSION}

        if s_lhs == "atom_style":
            norm = _ATOM_STYLE_ALIASES.get(rhs.strip().lower())
            if norm is None:
                hint = format_fuzzy_hint(rhs, _VALID_ATOM_STYLE_NAMES)
                raise PatchError(
                    f"Invalid atom_style {rhs!r} in {expr!r} (allowed: {list(_VALID_ATOM_STYLE_NAMES)}){hint}.",
                    expr=expr,
                    suggestion=fuzzy_suggest(rhs, _VALID_ATOM_STYLE_NAMES),
                )
            els = new_style.setdefault("elements", {})
            bnds = new_style.setdefault("bonds", {})
            if norm == "vdw":
                els["radius_mode"] = "vdw"
                els["radius_scale"] = 0.88
            elif norm == "ball-and-stick":
                els["radius_mode"] = "covalent"
                els["radius_scale"] = 0.55
                bnds["enabled"] = True
            else:
                els["radius_mode"] = "covalent"
                els["radius_scale"] = 0.30
                bnds["enabled"] = True
            style_touched = True
            changed.append("atom_style")
            continue

        if s_lhs in _STYLE_SHORTHANDS:
            s_lhs = _STYLE_SHORTHANDS[s_lhs]

        if s_lhs in ("material.finish", "material.preset"):
            from atmos_studio.finishes import (
                DEFAULT_FINISH,
                FINISH_KEYS,
                apply_finish_to_material_dict,
                normalize_finish_key,
            )

            norm_fin = normalize_finish_key(rhs)
            if not norm_fin:
                hint = format_fuzzy_hint(rhs.strip(), list(FINISH_KEYS))
                raise PatchError(
                    f"Invalid value {rhs!r} for '{s_lhs}' (allowed: {list(FINISH_KEYS)}){hint}.",
                    expr=expr,
                    suggestion=fuzzy_suggest(rhs.strip(), list(FINISH_KEYS)),
                )
            new_style["material"] = apply_finish_to_material_dict(
                new_style.get("material"),
                norm_fin,
                force=(norm_fin == DEFAULT_FINISH),
            )
            style_touched = True
            changed.append(s_lhs)
            continue

        chg = _apply_dotted_schema_patch(
            new_style,
            s_lhs.split("."),
            rhs,
            style_schema,
            expr=expr,
            is_style=True,
        )
        style_touched = True
        changed.append(chg)

    if style_touched and new_style is not None:
        try:
            new_style = validate_style_dict(new_style)
        except SchemaValidationError as exc:
            raise PatchError(f"Patched style failed v1.0 validation: {exc}") from exc

    if view_touched and new_view is not None:
        try:
            new_view = validate_view_dict(new_view)
        except SchemaValidationError as exc:
            raise PatchError(f"Patched view failed v1.0 validation: {exc}") from exc

    return {
        "style": new_style,
        "view": new_view,
        "style_changed": style_touched,
        "view_changed": view_touched,
        "changed": list(dict.fromkeys(changed)),
        "atom_overrides": atom_overrides,
    }
