"""Portable ``.atmos.json`` project manifests shared by the GUI, the CLI and the MCP server.

A project records *how* a figure is made from one source structure file, never the structure itself:

``source``
    Path (relative to the manifest when possible), SHA-256 and a fingerprint (atom count and Hill
    formula of the chosen frame) of the input file, plus ``frame_index`` and the LAMMPS ``type_map``.
``edit_journal``
    Optional ordered L1 structure edits (:mod:`atmos_studio.core.edit_journal`) replayed on the source
    frame before anything else; ``[]`` (or absent) leaves the source structure untouched.
``expansion``
    Supercell ``replicate``, fractional ``boundary``, the PBC mode (``raw`` / ``wrap`` / ``unwrap``) and
    the bond rules shared by bonds, CN and polyhedra.
``pipeline`` / ``color_by`` / ``probes``
    The non-destructive analysis steps, the Color-by-Property settings and the anchored probes.
``presentation``
    An inline ``style.v1`` dict (or a ``style_ref`` plus RFC 7396 ``style_overrides``), a ``view.v1``
    dict, display and render settings, per-atom overrides keyed by atom anchor instead of display
    index, backdrop / export background, overlay toggles and an optional ``editor`` block holding
    GUI-only widget state.

:func:`evaluate_project` turns a manifest into the displayed structure, the effective style and view:
structure edits on the source frame, analysis steps on the unit cell, then Boundary/Wrap/Unwrap
expansion, then view slices, then per-atom overrides, pinned-probe annotations and property colors. The GUI, ``atmos render`` and the MCP tools
all go through it, so a saved project renders the same everywhere.

Per-atom data is keyed by atom anchor strings: ``"17"`` for the home copy of uid 17 and
``"17@1,0,-1"`` for its periodic image shifted by ``(1, 0, -1)``.

This module imports neither Qt nor Blender.
"""

from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeVar

import numpy as np

from atmos_studio.core.color_by import COLOR_BY_COLORMAPS, ColorByConfig, ColorByResult
from atmos_studio.core.document import (
    HOME_SHIFT,
    AnchorIndex,
    AtomAnchor,
    Probe,
    probe_annotation_spec,
    probes_to_dicts,
)
from atmos_studio.core.edit_journal import EditOp, edit_ops_from_dicts, edit_ops_to_dicts
from atmos_studio.core.pipeline import evaluate_pipeline_frames, pipeline_from_dicts, pipeline_to_dicts
from atmos_studio.core.schema import validate_style_dict, validate_view_dict
from atmos_studio.core.topology import BondRules

PROJECT_SCHEMA_VERSION = "atmos.project.v1"
PROJECT_SUFFIX = ".atmos.json"
PBC_MODES: tuple[str, ...] = ("raw", "wrap", "unwrap")
BOND_MODES: tuple[str, ...] = ("style", "table", "auto", "none")
BOND_COLOR_MODES: tuple[str, ...] = ("style", "single", "bicolor")
BACKDROPS: tuple[str, ...] = ("dark", "white", "transparent", "image")
OVERLAY_KEYS: tuple[str, ...] = ("scale_bar", "axes", "legend", "labels")
# Optional normalized ``[u, v]`` card positions (``null`` = the overlay's default anchor)
OVERLAY_POSITION_KEYS: tuple[str, ...] = ("colorbar_pos",)
ATOM_OVERRIDE_MAPS: tuple[str, ...] = ("colors", "materials", "styles")

DEFAULT_CUTAWAY: dict[str, Any] = {"enabled": False, "axis": "z", "depth": 1.0, "invert": False}
DEFAULT_Z_DEPTH_FADE: dict[str, Any] = {"enabled": False, "min_alpha": 0.25, "max_alpha": 1.0}
DEFAULT_DISPLAY: dict[str, Any] = {
    "radius_scale": 1.0,
    "bonds": "style",
    "bond_color": "style",
    "show_cell": True,
    "cell_vectors": False,
    "hbonds": False,
    "polyhedra": False,
    "cutaway": dict(DEFAULT_CUTAWAY),
    "z_depth_fade": dict(DEFAULT_Z_DEPTH_FADE),
}
DEFAULT_OVERLAYS: dict[str, bool] = {"scale_bar": True, "axes": True, "legend": False, "labels": False}

_TOP_LEVEL_KEYS = frozenset(
    {"schema_version", "source", "edit_journal", "disabled_layers", "expansion", "pipeline", "color_by", "probes", "presentation"}
)
_SOURCE_KEYS = frozenset({"path", "sha256", "fingerprint", "frame_index", "type_map"})
_EXPANSION_KEYS = frozenset({"replicate", "boundary", "pbc_mode", "bond_rules"})
_PRESENTATION_KEYS = frozenset(
    {
        "style",
        "style_ref",
        "style_ref_sha256",
        "style_overrides",
        "view",
        "display",
        "render",
        "atom_overrides",
        "backdrop",
        "save_bg",
        "overlays",
        "editor",
    }
)
_ATOM_OVERRIDE_KEYS = frozenset({*ATOM_OVERRIDE_MAPS, "alphas", "lights", "dof_focus"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_ANCHOR_KEY_RE = re.compile(r"^(-?\d+)(?:@(-?\d+),(-?\d+),(-?\d+))?$")
_HASH_CHUNK = 1 << 20

V = TypeVar("V")


# ---- Errors ----


class ProjectError(ValueError):
    """Invalid or unusable ``.atmos.json`` project."""


class ProjectSourceError(ProjectError, FileNotFoundError):
    """The project's source structure file is missing."""

    def __init__(self, message: str, expected_path: Path) -> None:
        super().__init__(message)
        self.expected_path = Path(expected_path)

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class ProjectFingerprintError(ProjectError):
    """The source file exists but is not the structure the project was saved with."""

    def __init__(self, message: str, expected: Mapping[str, Any] | None = None, actual: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.expected = dict(expected or {})
        self.actual = dict(actual or {})


# ---- Hashing and fingerprints ----


def file_sha256(path: str | Path) -> str:
    """Hex SHA-256 digest of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hill_formula(symbols: Iterable[str]) -> str:
    """Hill-order formula with explicit counts (``C1H1O2Pt36``); ``""`` for no atoms.

    Carbon first and hydrogen second when carbon is present, every other element alphabetically
    (all elements alphabetically when there is no carbon).
    """
    counts = Counter(str(s) for s in symbols)
    if not counts:
        return ""
    if "C" in counts:
        order = ["C"] + (["H"] if "H" in counts else []) + sorted(k for k in counts if k not in ("C", "H"))
    else:
        order = sorted(counts)
    return "".join(f"{el}{counts[el]}" for el in order)


def structure_fingerprint(structure: Mapping[str, Any]) -> dict[str, Any]:
    """``{"n_atoms", "formula"}`` of a neutral structure dict."""
    symbols = [str(s) for s in structure.get("symbols", []) or []]
    return {"n_atoms": len(symbols), "formula": hill_formula(symbols)}


def load_structure_payload(path: Path) -> dict[str, Any]:
    """Load the last frame of *path* as a neutral dict; raise ``OSError`` or ``ValueError`` on failure."""
    if path.suffix.lower() == ".json":
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in structure file {path}: {exc}") from exc
        if isinstance(loaded, list):
            if not loaded:
                raise ValueError(f"Empty JSON trajectory list: {path}")
            payload = loaded[-1]
        else:
            payload = loaded
    else:
        import tempfile
        from atmos_studio.convert import convert_file

        with tempfile.TemporaryDirectory(prefix="atmos_struct_lbl_") as td:
            try:
                payload = convert_file(path, Path(td) / "s.json")
            except (OSError, ValueError):
                raise
            except Exception as exc:
                raise ValueError(f"Failed to parse structure file {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported structure root in {path}: expected object, got {type(payload).__name__}")
    return payload


def structure_labels(payload: dict[str, Any] | None) -> tuple[list[str] | None, list[str] | None]:
    """Return ``(symbols, site_labels)`` from a neutral structure dict for site-label persistence."""
    if not isinstance(payload, dict):
        return None, None
    syms = [str(s) for s in payload.get("symbols", [])] or None
    raw_sl = payload.get("site_labels")
    slabels = [str(s) for s in raw_sl] if isinstance(raw_sl, list) and len(raw_sl) == len(syms or []) else None
    return syms, slabels


def load_structure_labels(path: Path) -> tuple[list[str] | None, list[str] | None]:
    """Load ``(symbols, site_labels)`` from *path*."""
    return structure_labels(load_structure_payload(path))


# ---- RFC 7396 JSON merge patch ----


def rfc7396_merge_patch(target: Any, patch: Any) -> Any:
    """Return ``target`` with the JSON merge ``patch`` applied (RFC 7396); inputs are not modified.

    A ``None`` member deletes the key; nested objects merge recursively; any non-object patch
    (including lists) replaces the target value.
    """
    if not isinstance(patch, Mapping):
        return copy.deepcopy(patch)
    result: dict[str, Any] = copy.deepcopy(dict(target)) if isinstance(target, Mapping) else {}
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        else:
            result[key] = rfc7396_merge_patch(result.get(key), value)
    return result


def rfc7396_diff(source: Any, target: Any) -> Any:
    """Smallest merge patch ``p`` with ``rfc7396_merge_patch(source, p) == target``.

    Merge patches cannot express a ``None`` *value*; a key whose target value is ``None`` is
    treated as deleted.
    """
    if not (isinstance(source, Mapping) and isinstance(target, Mapping)):
        return copy.deepcopy(target)
    patch: dict[str, Any] = {}
    for key in source:
        if key not in target or target[key] is None:
            patch[key] = None
    for key, value in target.items():
        if value is None:
            continue
        if key not in source:
            patch[key] = copy.deepcopy(value)
        elif source[key] != value:
            if isinstance(source[key], Mapping) and isinstance(value, Mapping):
                patch[key] = rfc7396_diff(source[key], value)
            else:
                patch[key] = copy.deepcopy(value)
    return patch


# ---- Atom anchor keys ----


def anchor_key(anchor: AtomAnchor) -> str:
    """``"17"`` for the home copy of uid 17, ``"17@1,0,-1"`` for a periodic image."""
    uid, shift = anchor
    if tuple(shift) == HOME_SHIFT:
        return str(int(uid))
    return f"{int(uid)}@{int(shift[0])},{int(shift[1])},{int(shift[2])}"


def parse_anchor_key(key: Any) -> AtomAnchor:
    """Inverse of :func:`anchor_key`; raises ``ValueError`` for malformed keys."""
    m = _ANCHOR_KEY_RE.match(str(key).strip())
    if m is None:
        raise ValueError(f"Invalid atom key {key!r}; expected 'uid' or 'uid@ix,iy,iz'")
    uid = int(m.group(1))
    if m.group(2) is None:
        return (uid, HOME_SHIFT)
    return (uid, (int(m.group(2)), int(m.group(3)), int(m.group(4))))


class AtomKeyMap:
    """Exact two-way mapping between display indices and anchor keys of one structure.

    Unlike :meth:`AnchorIndex.resolve` there is no fallback to another periodic copy: a per-atom
    override applies to exactly the atom it was set on, or to nothing.
    """

    def __init__(self, structure: Mapping[str, Any] | None) -> None:
        self._index = AnchorIndex(structure)
        self._by_key: dict[str, int] = {}
        for i in range(len(self._index)):
            self._by_key.setdefault(anchor_key(self._index.anchor(i)), i)

    def __len__(self) -> int:
        return len(self._index)

    def key(self, index: int) -> str:
        return anchor_key(self._index.anchor(int(index)))

    def index(self, key: str) -> int | None:
        try:
            return self._by_key.get(anchor_key(parse_anchor_key(key)))
        except ValueError:
            return None

    def keys_for(self, indices: Iterable[int]) -> list[str]:
        n = len(self)
        return [self.key(i) for i in indices if 0 <= int(i) < n]

    def indices_for(self, keys: Iterable[str]) -> tuple[list[int], list[str]]:
        """Display indices of ``keys`` (in order) and the keys absent from this structure."""
        found: list[int] = []
        missing: list[str] = []
        for k in keys:
            j = self.index(k)
            if j is None:
                missing.append(str(k))
            else:
                found.append(j)
        return found, missing

    def keyed(self, values: Mapping[int, V]) -> dict[str, V]:
        """Re-key an ``{index: value}`` map by anchor key (out-of-range indices are dropped)."""
        n = len(self)
        return {self.key(i): v for i, v in sorted(values.items()) if 0 <= int(i) < n}

    def indexed(self, values: Mapping[str, V]) -> tuple[dict[int, V], list[str]]:
        """Re-key an ``{anchor_key: value}`` map by display index; returns ``(mapped, missing_keys)``."""
        out: dict[int, V] = {}
        missing: list[str] = []
        for k, v in values.items():
            j = self.index(k)
            if j is None:
                missing.append(str(k))
            else:
                out[j] = v
        return out, missing


# ---- Paths ----


def is_project_path(path: str | Path) -> bool:
    """True for a ``*.atmos.json`` name (any case) or a JSON file whose ``schema_version`` is a project."""
    p = Path(str(path))
    if p.name.lower().endswith(PROJECT_SUFFIX):
        return True
    if p.suffix.lower() != ".json" or not p.is_file():
        return False
    try:
        if p.stat().st_size > 2 * 1024 * 1024:
            return False
        raw = p.read_bytes()
    except OSError:
        return False
    if PROJECT_SCHEMA_VERSION.encode() not in raw:
        return False
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get("schema_version") == PROJECT_SCHEMA_VERSION


def project_dir(project_path: str | Path) -> Path:
    return Path(project_path).expanduser().resolve().parent


def portable_path(target: str | Path, base_dir: str | Path) -> str:
    """``target`` relative to ``base_dir`` (POSIX separators) when on the same drive, else absolute."""
    tgt = Path(target).expanduser().resolve()
    base = Path(base_dir).expanduser().resolve()
    try:
        rel = os.path.relpath(tgt, base)
    except ValueError:  # different Windows drives
        return tgt.as_posix()
    return Path(rel).as_posix()


def resolve_relative(path_text: str, base_dir: str | Path) -> Path:
    p = Path(str(path_text)).expanduser()
    return (p if p.is_absolute() else Path(base_dir) / p).resolve()


def source_path_for(project: Mapping[str, Any], project_path: str | Path) -> Path:
    """Absolute path of the project's source file (it may not exist)."""
    return resolve_relative(str(project["source"]["path"]), project_dir(project_path))


# ---- Validation ----


def _fail(where: str, message: str) -> ProjectError:
    return ProjectError(f"{where}: {message}" if where else message)


def _require_mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(where, f"must be an object, got {type(value).__name__}")
    return dict(value)


def _reject_unknown(data: Mapping[str, Any], allowed: frozenset[str], where: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise _fail(where, f"unknown key(s) {', '.join(map(repr, unknown))}; allowed: {', '.join(sorted(allowed))}")


def _finite(value: Any, where: str) -> float:
    if isinstance(value, bool):
        raise _fail(where, f"must be a number, got {value!r}")
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise _fail(where, f"must be a number, got {value!r}") from exc
    if not math.isfinite(out):
        raise _fail(where, f"must be finite, got {value!r}")
    return out


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(where, f"must be true or false, got {value!r}")
    return value


def _choice(value: Any, choices: Sequence[str], where: str) -> str:
    text = str(value).strip().lower()
    if text not in choices:
        raise _fail(where, f"must be one of {', '.join(choices)}, got {value!r}")
    return text


def _anchor_keys(value: Any, where: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise _fail(where, "must be a list of atom keys")
    out: list[str] = []
    for k, item in enumerate(value):
        try:
            out.append(anchor_key(parse_anchor_key(item)))
        except ValueError as exc:
            raise _fail(f"{where}[{k}]", str(exc)) from exc
    return out


def _validate_source(raw: Any) -> dict[str, Any]:
    src = _require_mapping(raw, "source")
    _reject_unknown(src, _SOURCE_KEYS, "source")
    path = src.get("path")
    if not isinstance(path, str) or not path.strip():
        raise _fail("source.path", "must be a non-empty string")
    sha = src.get("sha256")
    if sha is not None:
        if not isinstance(sha, str) or not _SHA256_RE.match(sha.lower()):
            raise _fail("source.sha256", "must be a 64-character hex SHA-256 digest")
        sha = sha.lower()
    fp_raw = src.get("fingerprint")
    fingerprint: dict[str, Any] | None = None
    if fp_raw is not None:
        fp = _require_mapping(fp_raw, "source.fingerprint")
        _reject_unknown(fp, frozenset({"n_atoms", "formula"}), "source.fingerprint")
        n_atoms = fp.get("n_atoms")
        if isinstance(n_atoms, bool) or not isinstance(n_atoms, int) or n_atoms < 0:
            raise _fail("source.fingerprint.n_atoms", f"must be a non-negative integer, got {n_atoms!r}")
        formula = fp.get("formula")
        if not isinstance(formula, str):
            raise _fail("source.fingerprint.formula", f"must be a string, got {formula!r}")
        fingerprint = {"n_atoms": n_atoms, "formula": formula}
    frame_index = src.get("frame_index", 0)
    if isinstance(frame_index, bool) or not isinstance(frame_index, int):
        raise _fail("source.frame_index", f"must be an integer, got {frame_index!r}")
    type_map = src.get("type_map")
    if type_map is not None and not isinstance(type_map, str):
        raise _fail("source.type_map", f"must be a string like '1:Pt,2:O' or null, got {type_map!r}")
    return {
        "path": path.strip(),
        "sha256": sha,
        "fingerprint": fingerprint,
        "frame_index": int(frame_index),
        "type_map": (type_map.strip() or None) if isinstance(type_map, str) else None,
    }


def _validate_expansion(raw: Any) -> dict[str, Any]:
    exp = _require_mapping(raw if raw is not None else {}, "expansion")
    _reject_unknown(exp, _EXPANSION_KEYS, "expansion")
    rep_raw = exp.get("replicate", [1, 1, 1])
    if not isinstance(rep_raw, (list, tuple)) or len(rep_raw) != 3:
        raise _fail("expansion.replicate", "must be a list of 3 numbers")
    replicate = [_finite(v, f"expansion.replicate[{k}]") for k, v in enumerate(rep_raw)]
    if any(v <= 0.0 for v in replicate):
        raise _fail("expansion.replicate", f"entries must be > 0, got {replicate}")
    bnd_raw = exp.get("boundary")
    boundary: list[float] | None = None
    if bnd_raw is not None:
        if not isinstance(bnd_raw, (list, tuple)) or len(bnd_raw) != 6:
            raise _fail("expansion.boundary", "must be [xmin, xmax, ymin, ymax, zmin, zmax] or null")
        boundary = [_finite(v, f"expansion.boundary[{k}]") for k, v in enumerate(bnd_raw)]
        for axis in range(3):
            if boundary[2 * axis + 1] <= boundary[2 * axis]:
                raise _fail("expansion.boundary", f"axis {'abc'[axis]} max must exceed min, got {boundary}")
    pbc_mode = _choice(exp.get("pbc_mode", "wrap"), PBC_MODES, "expansion.pbc_mode")
    rules_raw = _require_mapping(exp.get("bond_rules") or {}, "expansion.bond_rules")
    try:
        rules = BondRules.from_dict(rules_raw)
    except (TypeError, ValueError) as exc:
        raise _fail("expansion.bond_rules", str(exc)) from exc
    return {"replicate": replicate, "boundary": boundary, "pbc_mode": pbc_mode, "bond_rules": rules.to_dict()}


def _validate_edit_journal(raw: Any) -> list[dict[str, Any]]:
    try:
        return edit_ops_to_dicts(edit_ops_from_dicts(raw))
    except ValueError as exc:
        raise ProjectError(str(exc)) from exc


def _validate_pipeline(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _fail("pipeline", "must be a list of steps")
    try:
        return pipeline_to_dicts(pipeline_from_dicts(raw, strict=True))
    except (TypeError, ValueError) as exc:
        raise _fail("pipeline", str(exc)) from exc


def _validate_color_by(raw: Any) -> dict[str, Any]:
    data = _require_mapping(raw if raw is not None else {}, "color_by")
    _reject_unknown(data, frozenset(ColorByConfig().to_dict()), "color_by")
    cfg = ColorByConfig.from_dict(data)
    if cfg.cmap not in COLOR_BY_COLORMAPS:
        raise _fail("color_by.cmap", f"must be one of {', '.join(COLOR_BY_COLORMAPS)}, got {cfg.cmap!r}")
    for key in ("vmin", "vmax"):
        if data.get(key) not in (None, "") and getattr(cfg, key) is None:
            raise _fail(f"color_by.{key}", f"must be a finite number or null, got {data.get(key)!r}")
    return cfg.to_dict()


def _validate_probes(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _fail("probes", "must be a list")
    probes: list[Probe] = []
    seen: set[str] = set()
    for k, item in enumerate(raw):
        try:
            probe = Probe.from_dict(item)
        except (TypeError, ValueError) as exc:
            raise _fail(f"probes[{k}]", str(exc)) from exc
        if probe.id in seen:
            raise _fail(f"probes[{k}]", f"duplicate probe id {probe.id!r}")
        seen.add(probe.id)
        probes.append(probe)
    return probes_to_dicts(probes)


def _validate_style(raw: Any, where: str) -> dict[str, Any]:
    data = _require_mapping(raw, where)
    try:
        return validate_style_dict(data)
    except (TypeError, ValueError) as exc:
        raise _fail(where, str(exc)) from exc


def _validate_view(raw: Any) -> dict[str, Any]:
    data = _require_mapping(raw, "presentation.view")
    try:
        return validate_view_dict(data)
    except (TypeError, ValueError) as exc:
        raise _fail("presentation.view", str(exc)) from exc


def _overlay_position(value: Any, where: str) -> list[float] | None:
    """``None`` or a normalized ``[u, v]`` pair with both components in ``[0, 1]``."""
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _fail(where, f"must be null or [u, v], got {value!r}")
    uv = [_finite(v, where) for v in value]
    if not all(0.0 <= v <= 1.0 for v in uv):
        raise _fail(where, f"components must lie in [0, 1], got {value!r}")
    return uv


def _validate_save_bg(value: Any) -> str:
    text = str(value).strip()
    if _HEX_COLOR_RE.match(text):
        return text.upper()
    return _choice(text, BACKDROPS, "presentation.save_bg")


def _validate_atom_overrides(raw: Any) -> dict[str, Any]:
    data = _require_mapping(raw if raw is not None else {}, "presentation.atom_overrides")
    _reject_unknown(data, _ATOM_OVERRIDE_KEYS, "presentation.atom_overrides")
    out: dict[str, Any] = {}
    for name in ATOM_OVERRIDE_MAPS:
        where = f"presentation.atom_overrides.{name}"
        mapping = _require_mapping(data.get(name) or {}, where)
        clean: dict[str, str] = {}
        for k, v in mapping.items():
            try:
                key = anchor_key(parse_anchor_key(k))
            except ValueError as exc:
                raise _fail(where, str(exc)) from exc
            if not isinstance(v, str) or not v.strip():
                raise _fail(f"{where}[{k!r}]", f"must be a non-empty string, got {v!r}")
            if name == "colors" and not _HEX_COLOR_RE.match(v.strip()):
                raise _fail(f"{where}[{k!r}]", f"must be a #RRGGBB color, got {v!r}")
            clean[key] = v.strip().upper() if name == "colors" else v.strip().lower()
        out[name] = clean
    alphas_raw = _require_mapping(data.get("alphas") or {}, "presentation.atom_overrides.alphas")
    clean_alphas: dict[str, float] = {}
    for k, v in alphas_raw.items():
        try:
            key = anchor_key(parse_anchor_key(k))
        except ValueError as exc:
            raise _fail("presentation.atom_overrides.alphas", str(exc)) from exc
        alpha_val = _finite(v, f"presentation.atom_overrides.alphas[{k!r}]")
        if not (0.0 <= alpha_val <= 1.0):
            raise _fail(f"presentation.atom_overrides.alphas[{k!r}]", f"must be in [0.0, 1.0], got {v!r}")
        clean_alphas[key] = float(alpha_val)
    out["alphas"] = clean_alphas
    lights_raw = data.get("lights") or []
    if not isinstance(lights_raw, list):
        raise _fail("presentation.atom_overrides.lights", "must be a list")
    lights: list[dict[str, Any]] = []
    for k, item in enumerate(lights_raw):
        where = f"presentation.atom_overrides.lights[{k}]"
        entry = _require_mapping(item, where)
        _reject_unknown(entry, frozenset({"atom", "color", "intensity", "halo"}), where)
        try:
            atom = anchor_key(parse_anchor_key(entry.get("atom")))
        except ValueError as exc:
            raise _fail(f"{where}.atom", str(exc)) from exc
        color = str(entry.get("color") or "").strip()
        if not _HEX_COLOR_RE.match(color):
            raise _fail(f"{where}.color", f"must be a #RRGGBB color, got {entry.get('color')!r}")
        lights.append(
            {
                "atom": atom,
                "color": color.upper(),
                "intensity": _finite(entry.get("intensity", 1.0), f"{where}.intensity"),
                "halo": _finite(entry.get("halo", 1.0), f"{where}.halo"),
            }
        )
    out["lights"] = lights
    out["dof_focus"] = _anchor_keys(data.get("dof_focus") or [], "presentation.atom_overrides.dof_focus")
    return out


def _validate_presentation(raw: Any) -> dict[str, Any]:
    pres = _require_mapping(raw if raw is not None else {}, "presentation")
    _reject_unknown(pres, _PRESENTATION_KEYS, "presentation")
    out: dict[str, Any] = {}
    style_ref = pres.get("style_ref")
    if style_ref is not None and (not isinstance(style_ref, str) or not style_ref.strip()):
        raise _fail("presentation.style_ref", "must be a style name, a path or null")
    out["style_ref"] = style_ref.strip() if isinstance(style_ref, str) else None
    ref_sha = pres.get("style_ref_sha256")
    if ref_sha is not None and (not isinstance(ref_sha, str) or not _SHA256_RE.match(ref_sha.lower())):
        raise _fail("presentation.style_ref_sha256", "must be a 64-character hex SHA-256 digest or null")
    out["style_ref_sha256"] = ref_sha.lower() if isinstance(ref_sha, str) else None
    out["style_overrides"] = _require_mapping(pres.get("style_overrides") or {}, "presentation.style_overrides")
    if pres.get("style") is not None:
        if out["style_ref"] is not None:
            raise _fail("presentation", "set either 'style' (inline) or 'style_ref', not both")
        out["style"] = _validate_style(pres["style"], "presentation.style")
    if out["style_overrides"] and out["style_ref"] is None:
        raise _fail("presentation.style_overrides", "needs a 'style_ref' to apply to")
    if pres.get("view") is not None:
        out["view"] = _validate_view(pres["view"])

    disp = _require_mapping(pres.get("display") or {}, "presentation.display")
    _reject_unknown(disp, frozenset(DEFAULT_DISPLAY), "presentation.display")
    display = copy.deepcopy(DEFAULT_DISPLAY)
    if "radius_scale" in disp:
        display["radius_scale"] = _finite(disp["radius_scale"], "presentation.display.radius_scale")
        if display["radius_scale"] <= 0.0:
            raise _fail("presentation.display.radius_scale", "must be > 0")
    if "bonds" in disp:
        display["bonds"] = _choice(disp["bonds"], BOND_MODES, "presentation.display.bonds")
    if "bond_color" in disp:
        display["bond_color"] = _choice(disp["bond_color"], BOND_COLOR_MODES, "presentation.display.bond_color")
    for key in ("show_cell", "cell_vectors", "hbonds", "polyhedra"):
        if key in disp:
            display[key] = _bool(disp[key], f"presentation.display.{key}")
    if "cutaway" in disp and disp["cutaway"] is not None:
        cut_raw = _require_mapping(disp["cutaway"], "presentation.display.cutaway")
        _reject_unknown(cut_raw, frozenset({"enabled", "axis", "depth", "invert"}), "presentation.display.cutaway")
        cut_enabled = _bool(cut_raw["enabled"], "presentation.display.cutaway.enabled") if "enabled" in cut_raw else False
        cut_axis = _choice(cut_raw.get("axis", "z"), ("x", "y", "z", "camera"), "presentation.display.cutaway.axis")
        cut_depth = _finite(cut_raw.get("depth", 1.0), "presentation.display.cutaway.depth")
        if not (0.0 <= cut_depth <= 100.0):
            raise _fail("presentation.display.cutaway.depth", f"must be in [0.0, 100.0], got {cut_depth!r}")
        cut_invert = _bool(cut_raw["invert"], "presentation.display.cutaway.invert") if "invert" in cut_raw else False
        display["cutaway"] = {
            "enabled": cut_enabled,
            "axis": cut_axis,
            "depth": cut_depth,
            "invert": cut_invert,
        }
    if "z_depth_fade" in disp and disp["z_depth_fade"] is not None:
        zf_raw = _require_mapping(disp["z_depth_fade"], "presentation.display.z_depth_fade")
        _reject_unknown(zf_raw, frozenset({"enabled", "min_alpha", "max_alpha"}), "presentation.display.z_depth_fade")
        zf_enabled = _bool(zf_raw["enabled"], "presentation.display.z_depth_fade.enabled") if "enabled" in zf_raw else False
        zf_min = _finite(zf_raw.get("min_alpha", 0.25), "presentation.display.z_depth_fade.min_alpha")
        zf_max = _finite(zf_raw.get("max_alpha", 1.0), "presentation.display.z_depth_fade.max_alpha")
        if not (0.0 <= zf_min <= 1.0):
            raise _fail("presentation.display.z_depth_fade.min_alpha", f"must be in [0.0, 1.0], got {zf_min!r}")
        if not (0.0 <= zf_max <= 1.0):
            raise _fail("presentation.display.z_depth_fade.max_alpha", f"must be in [0.0, 1.0], got {zf_max!r}")
        if zf_min > zf_max:
            raise _fail("presentation.display.z_depth_fade", f"min_alpha ({zf_min}) must not exceed max_alpha ({zf_max})")
        display["z_depth_fade"] = {"enabled": zf_enabled, "min_alpha": zf_min, "max_alpha": zf_max}
    out["display"] = display

    rend = _require_mapping(pres.get("render") or {}, "presentation.render")
    _reject_unknown(rend, frozenset({"samples", "dpi"}), "presentation.render")
    render: dict[str, Any] = {}
    for key, lo in (("samples", 1), ("dpi", 72)):
        val = rend.get(key)
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise _fail(f"presentation.render.{key}", f"must be an integer >= {lo}, got {val!r}")
        render[key] = val
    out["render"] = render

    out["atom_overrides"] = _validate_atom_overrides(pres.get("atom_overrides"))
    out["backdrop"] = _choice(pres.get("backdrop", "dark"), BACKDROPS, "presentation.backdrop")
    out["save_bg"] = _validate_save_bg(pres.get("save_bg", "transparent"))
    ov = _require_mapping(pres.get("overlays") or {}, "presentation.overlays")
    _reject_unknown(ov, frozenset({*OVERLAY_KEYS, *OVERLAY_POSITION_KEYS}), "presentation.overlays")
    out["overlays"] = {k: _bool(ov[k], f"presentation.overlays.{k}") if k in ov else DEFAULT_OVERLAYS[k] for k in OVERLAY_KEYS}
    for key in OVERLAY_POSITION_KEYS:
        out["overlays"][key] = _overlay_position(ov.get(key), f"presentation.overlays.{key}")
    if pres.get("editor") is not None:
        editor = copy.deepcopy(_require_mapping(pres["editor"], "presentation.editor"))
        if "layer_workspace" in editor and editor["layer_workspace"] is not None:
            lw = _require_mapping(editor["layer_workspace"], "presentation.editor.layer_workspace")
            layers = lw.get("layers")
            if layers is not None:
                if not isinstance(layers, list):
                    raise _fail("presentation.editor.layer_workspace.layers", "must be a list")
                for li, item in enumerate(layers):
                    lyr = _require_mapping(item, f"presentation.editor.layer_workspace.layers[{li}]")
                    if "id" in lyr and (not isinstance(lyr["id"], str) or not lyr["id"].strip()):
                        raise _fail(f"presentation.editor.layer_workspace.layers[{li}].id", "must be a non-empty string")
                    if "tools" in lyr and not isinstance(lyr["tools"], list):
                        raise _fail(f"presentation.editor.layer_workspace.layers[{li}].tools", "must be a list")
                    if "enabled" in lyr:
                        _bool(lyr["enabled"], f"presentation.editor.layer_workspace.layers[{li}].enabled")
        out["editor"] = editor
    return out


def _validate_disabled_layers(raw: Any) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise _fail("disabled_layers", "must be a list of layer ids")
    out: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise _fail(f"disabled_layers[{idx}]", f"must be a non-empty string, got {item!r}")
        lid = item.strip()
        if lid not in seen:
            seen.add(lid)
            out.append(lid)
    return out


def validate_project_dict(data: Any) -> dict[str, Any]:
    """Validate a project manifest and return a normalized deep copy with defaults filled in.

    Raises :class:`ProjectError` (a ``ValueError``) naming the offending field.
    """
    root = _require_mapping(data, "")
    version = root.get("schema_version")
    if version != PROJECT_SCHEMA_VERSION:
        raise _fail("schema_version", f"expected {PROJECT_SCHEMA_VERSION!r}, got {version!r}")
    _reject_unknown(root, _TOP_LEVEL_KEYS, "project")
    if "source" not in root:
        raise _fail("source", "is required")
    out: dict[str, Any] = {"schema_version": PROJECT_SCHEMA_VERSION, "source": _validate_source(root["source"])}
    journal = _validate_edit_journal(root.get("edit_journal"))
    if journal:
        # Omitted when empty so unedited projects stay byte-identical and readable by earlier versions
        out["edit_journal"] = journal
    disabled_layers = _validate_disabled_layers(root.get("disabled_layers"))
    if disabled_layers:
        out["disabled_layers"] = disabled_layers
    out.update(
        expansion=_validate_expansion(root.get("expansion")),
        pipeline=_validate_pipeline(root.get("pipeline")),
        color_by=_validate_color_by(root.get("color_by")),
        probes=_validate_probes(root.get("probes")),
        presentation=_validate_presentation(root.get("presentation")),
    )
    return out


# ---- Load / save ----


def load_project(path: str | Path) -> dict[str, Any]:
    """Read and validate a project manifest."""
    p = Path(path).expanduser()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProjectError(f"{p}: invalid JSON ({exc})") from exc
    try:
        return validate_project_dict(raw)
    except ProjectError as exc:
        raise ProjectError(f"{p.name}: {exc}") from exc


def save_project(path: str | Path, project: Mapping[str, Any]) -> Path:
    """Validate ``project`` and write it atomically to ``path``; returns the resolved path."""
    from atmos_studio.core.patch import atomic_write_json

    clean = validate_project_dict(project)
    out = Path(path).expanduser().resolve()
    atomic_write_json(out, clean)
    return out


def default_project_path(source_path: str | Path) -> Path:
    """``<dir>/<stem>.atmos.json`` next to a source structure file."""
    src = Path(source_path)
    return src.with_name(f"{src.stem}{PROJECT_SUFFIX}")


def rebase_project(project: Mapping[str, Any], old_project_path: str | Path, new_project_path: str | Path) -> dict[str, Any]:
    """Copy of ``project`` with relative ``source.path`` / ``style_ref`` rewritten for a new manifest location."""
    out = copy.deepcopy(dict(project))
    old_dir = project_dir(old_project_path)
    new_dir = project_dir(new_project_path)
    src = dict(out["source"])
    src["path"] = portable_path(resolve_relative(src["path"], old_dir), new_dir)
    out["source"] = src
    pres = dict(out.get("presentation") or {})
    ref = pres.get("style_ref")
    if isinstance(ref, str) and ref:
        cand = resolve_relative(ref, old_dir)
        if cand.is_file():
            pres["style_ref"] = portable_path(cand, new_dir)
    out["presentation"] = pres
    return out


def build_project_dict(
    *,
    project_path: str | Path,
    source_path: str | Path,
    unit_structure: Mapping[str, Any],
    frame_index: int = 0,
    type_map: str | None = None,
    replicate: Sequence[float] = (1.0, 1.0, 1.0),
    boundary: Sequence[float] | None = None,
    pbc_mode: str = "wrap",
    bond_rules: BondRules | Mapping[str, Any] | None = None,
    pipeline: Sequence[Mapping[str, Any]] = (),
    color_by: ColorByConfig | Mapping[str, Any] | None = None,
    probes: Sequence[Probe | Mapping[str, Any]] = (),
    presentation: Mapping[str, Any] | None = None,
    source_sha256: str | None = None,
    edit_journal: Sequence[EditOp | Mapping[str, Any]] = (),
    disabled_layers: Sequence[str] = (),
) -> dict[str, Any]:
    """Assemble and validate a manifest.

    ``unit_structure`` is the unexpanded source frame *before* ``edit_journal`` (it fingerprints the file).
    """
    src = Path(source_path).expanduser().resolve()
    rules = bond_rules if isinstance(bond_rules, BondRules) else BondRules.from_dict(bond_rules)
    cb = color_by if isinstance(color_by, ColorByConfig) else ColorByConfig.from_dict(dict(color_by or {}))
    probe_dicts = [p.to_dict() if isinstance(p, Probe) else dict(p) for p in probes]
    data = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "source": {
            "path": portable_path(src, project_dir(project_path)),
            "sha256": source_sha256 or file_sha256(src),
            "fingerprint": structure_fingerprint(unit_structure),
            "frame_index": int(frame_index),
            "type_map": type_map or None,
        },
        "edit_journal": [op.to_dict() if isinstance(op, EditOp) else dict(op) for op in edit_journal],
        "disabled_layers": [str(lid).strip() for lid in disabled_layers if str(lid or "").strip()],
        "expansion": {
            "replicate": [float(v) for v in replicate],
            "boundary": [float(v) for v in boundary] if boundary is not None else None,
            "pbc_mode": pbc_mode,
            "bond_rules": rules.to_dict(),
        },
        "pipeline": [dict(s) for s in pipeline],
        "color_by": cb.to_dict(),
        "probes": probe_dicts,
        "presentation": dict(presentation or {}),
    }
    return validate_project_dict(data)


# ---- Source verification ----


def read_unit_frames(source_path: Path, type_map: str | None = None) -> list[dict[str, Any]]:
    """Frames of ``source_path`` as read for the pipeline: unexpanded, unwrapped."""
    from atmos_studio.convert import read_structure_frames

    return read_structure_frames(source_path, type_map=type_map, replicate=(1, 1, 1), wrap=False, boundary=None, unwrap=False)


def resolve_frame_index(frame_index: int, n_frames: int) -> int:
    idx = int(frame_index) + (n_frames if frame_index < 0 else 0)
    if not 0 <= idx < n_frames:
        raise ProjectError(f"source.frame_index {frame_index} is out of range for {n_frames} frame(s)")
    return idx


def verify_source(
    project: Mapping[str, Any],
    project_path: str | Path,
    *,
    verify_hash: bool = False,
    frames: list[dict[str, Any]] | None = None,
) -> tuple[Path, list[dict[str, Any]], list[str]]:
    """Locate, read and check the source file; returns ``(path, unit_frames, warnings)``.

    Raises :class:`ProjectSourceError` when the file is missing and :class:`ProjectFingerprintError`
    when its atom count or formula differ from the manifest. A SHA-256 mismatch with a matching
    fingerprint (e.g. re-saved with different formatting) is a warning, or an error with
    ``verify_hash=True``.
    """
    src_meta = project["source"]
    path = source_path_for(project, project_path)
    if not path.is_file():
        raise ProjectSourceError(
            f"Project source not found: expected {path} (source.path {src_meta['path']!r} "
            f"relative to {project_dir(project_path)})",
            path,
        )
    warnings: list[str] = []
    unit_frames = frames if frames is not None else read_unit_frames(path, src_meta.get("type_map"))
    if not unit_frames:
        raise ProjectFingerprintError(f"Project source {path.name} contains no frames", src_meta.get("fingerprint"), {"n_frames": 0})
    idx = resolve_frame_index(int(src_meta.get("frame_index", 0)), len(unit_frames))
    expected = src_meta.get("fingerprint")
    if expected:
        actual = structure_fingerprint(unit_frames[idx])
        if actual != expected:
            raise ProjectFingerprintError(
                f"Project source {path.name} (frame {idx}) does not match the project: expected "
                f"{expected['n_atoms']} atoms {expected['formula'] or '(empty)'}, found "
                f"{actual['n_atoms']} atoms {actual['formula'] or '(empty)'}",
                expected,
                actual,
            )
    want_sha = src_meta.get("sha256")
    if want_sha:
        got_sha = file_sha256(path)
        if got_sha != want_sha:
            msg = (
                f"Project source {path.name} changed since the project was saved (SHA-256 "
                f"{want_sha[:12]}... -> {got_sha[:12]}...); atom count and formula still match"
            )
            if verify_hash:
                raise ProjectFingerprintError(msg, {"sha256": want_sha}, {"sha256": got_sha})
            warnings.append(msg)
    return path, unit_frames, warnings


# ---- Style ----


def _default_style_resolver(name: str) -> Path:
    from atmos_studio.cli import resolve_style_path

    return resolve_style_path(name)


def resolve_style_ref(ref: str, project_path: str | Path, style_resolver: Callable[[str], Path] | None = None) -> Path:
    """Path of ``style_ref``: relative to the manifest, absolute, or a built-in style name."""
    cand = resolve_relative(ref, project_dir(project_path))
    if cand.is_file():
        return cand
    try:
        return Path((style_resolver or _default_style_resolver)(ref)).resolve()
    except FileNotFoundError as exc:
        raise ProjectError(f"presentation.style_ref {ref!r} not found next to the project or as a built-in style") from exc


def project_style(
    project: Mapping[str, Any],
    project_path: str | Path,
    *,
    strict: bool = False,
    warnings: list[str] | None = None,
    style_resolver: Callable[[str], Path] | None = None,
) -> dict[str, Any]:
    """Effective ``style.v1`` dict: the inline style, or ``style_ref`` with ``style_overrides`` merged.

    A ``style_ref_sha256`` mismatch is appended to ``warnings`` (raised with ``strict=True``).
    Without either, the built-in ``default`` style is used.
    """
    pres = project.get("presentation") or {}
    if isinstance(pres.get("style"), Mapping):
        return copy.deepcopy(dict(pres["style"]))
    ref = pres.get("style_ref") or "default"
    ref_path = resolve_style_ref(str(ref), project_path, style_resolver)
    want_sha = pres.get("style_ref_sha256")
    if want_sha:
        got_sha = file_sha256(ref_path)
        if got_sha != want_sha:
            msg = f"Referenced style {ref_path.name} changed since the project was saved (SHA-256 {want_sha[:12]}... -> {got_sha[:12]}...)"
            if strict:
                raise ProjectError(msg)
            if warnings is not None:
                warnings.append(msg)
    try:
        base = json.loads(ref_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ProjectError(f"Referenced style {ref_path}: invalid JSON ({exc})") from exc
    merged = rfc7396_merge_patch(validate_style_dict(base), pres.get("style_overrides") or {})
    return _validate_style(merged, "presentation.style_overrides")


def referenced_base_style(project: Mapping[str, Any], project_path: str | Path, style_resolver: Callable[[str], Path] | None = None) -> dict[str, Any] | None:
    """The ``style_ref`` style without ``style_overrides`` (``None`` without a ``style_ref``)."""
    pres = project.get("presentation") or {}
    if isinstance(pres.get("style"), Mapping) or not pres.get("style_ref"):
        return None
    bare = {**dict(project), "presentation": {**dict(pres), "style_overrides": {}, "style_ref_sha256": None}}
    return project_style(bare, project_path, style_resolver=style_resolver)


def set_project_style(
    project: dict[str, Any],
    project_path: str | Path,
    style: Mapping[str, Any],
    style_resolver: Callable[[str], Path] | None = None,
) -> None:
    """Store ``style`` as the project's effective style, in place.

    A ``style_ref`` is kept and ``style_overrides`` becomes the RFC 7396 diff from the referenced
    style; otherwise the style is stored inline.
    """
    pres = project.setdefault("presentation", {})
    base = referenced_base_style(project, project_path, style_resolver)
    if base is None:
        pres["style"] = copy.deepcopy(dict(style))
        pres["style_ref"] = None
        pres["style_ref_sha256"] = None
        pres["style_overrides"] = {}
    else:
        ref_path = resolve_style_ref(str(pres["style_ref"]), project_path, style_resolver)
        pres["style_ref_sha256"] = file_sha256(ref_path)
        pres["style_overrides"] = rfc7396_diff(base, dict(style))


def check_project(project_path: str | Path, *, strict: bool = False) -> tuple[dict[str, Any], Path, list[dict[str, Any]], list[str]]:
    """Validate a manifest, its source (fingerprint, SHA-256) and its style without evaluating the pipeline.

    Returns ``(project, source_path, unit_frames, warnings)``; with ``strict=True`` SHA-256 changes of the
    source or the referenced style raise instead of warning.
    """
    project = load_project(project_path)
    source_path, frames, warnings = verify_source(project, project_path, verify_hash=strict)
    project_style(project, project_path, strict=strict, warnings=warnings)
    return project, source_path, frames, warnings


# ---- Evaluation ----


@dataclass
class EvaluatedProject:
    """Everything a renderer needs from a project, computed once."""

    project: dict[str, Any]
    project_path: Path
    source_path: Path
    structure: dict[str, Any]
    style: dict[str, Any]
    view: dict[str, Any] | None
    frame_index: int
    n_frames: int
    pipeline_diagnostics: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    probes: list[Probe] = field(default_factory=list)
    color_by_result: ColorByResult | None = None

    @property
    def presentation(self) -> dict[str, Any]:
        return self.project["presentation"]

    @property
    def colormap_info(self) -> tuple[str, float, float, str] | None:
        res = self.color_by_result
        if res is None or not any(res.colors):
            return None
        return (res.cmap, float(res.lo), float(res.hi), res.column.title)


def annotation_identity(item: Mapping[str, Any]) -> tuple[str, tuple[int, ...], str]:
    """Key under which two annotations measure the same thing (kind, atom indices, tilt axis)."""
    kind = str(item.get("kind") or item.get("type") or "").strip().lower()
    idx = [int(i) for i in item.get("indices", []) or []]
    if kind == "caption":
        return ("caption", tuple(sorted(idx)), "")
    return (kind, tuple(idx), str(item.get("axis", "")))


def merge_probe_annotations(
    annotations: Sequence[Mapping[str, Any]],
    probes: Iterable[Probe],
    structure: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Style annotations plus one annotation per pinned probe, without ``probe_id`` (style.v1 form).

    An existing annotation measuring the same atoms is kept as is (with its color/offset edits)
    instead of being duplicated.
    """
    out = [{k: v for k, v in dict(a).items() if k != "probe_id"} for a in annotations if isinstance(a, Mapping)]
    seen = {annotation_identity(a) for a in out}
    index = AnchorIndex(structure)
    for probe in probes:
        if not probe.pinned:
            continue
        spec = probe_annotation_spec(probe, structure, index=index)
        if spec is None:
            continue
        spec = {k: v for k, v in spec.items() if k != "probe_id"}
        key = annotation_identity(spec)
        if key in seen:
            continue
        seen.add(key)
        out.append(spec)
    return out


def _compute_color_by(
    structure: dict[str, Any],
    config: ColorByConfig,
    frames: Sequence[dict[str, Any]],
    *,
    bond_rules: BondRules | None = None,
) -> ColorByResult | None:
    """Property colors the way the GUI computes them (no selection; ``None`` when inapplicable)."""
    from atmos_studio.core.color_by import compute_property_colors, global_color_by_range, resolve_color_by_column

    if not config.active:
        return None
    try:
        col = resolve_color_by_column(structure, config.column)
    except ValueError:
        return None
    value_range = (
        global_color_by_range(list(frames), col.key, bond_rules=bond_rules)
        if config.global_range and len(frames) > 1
        else None
    )
    try:
        return compute_property_colors(
            structure,
            col.key,
            config.cmap,
            scope=config.scope,
            selected=(),
            vmin=config.vmin,
            vmax=config.vmax,
            value_range=value_range,
            bond_rules=bond_rules,
        )
    except ValueError:
        if config.scope.startswith("@"):
            return None  # scope names a selection this structure does not define
        raise


def _apply_atom_overrides(structure: dict[str, Any], overrides: Mapping[str, Any], warnings: list[str]) -> AtomKeyMap:
    keymap = AtomKeyMap(structure)
    for name, cache_key in (("colors", "atom_colors"), ("materials", "atom_materials"), ("styles", "atom_styles")):
        mapped, missing = keymap.indexed(overrides.get(name) or {})
        if missing:
            warnings.append(f"atom_overrides.{name}: {len(missing)} atom(s) not in the displayed structure ({', '.join(missing[:5])})")
        if mapped:
            structure[cache_key] = {str(i): v for i, v in sorted(mapped.items())}
        else:
            structure.pop(cache_key, None)
    mapped_alphas, missing_alphas = keymap.indexed(overrides.get("alphas") or {})
    if missing_alphas:
        warnings.append(
            f"atom_overrides.alphas: {len(missing_alphas)} atom(s) not in the displayed structure ({', '.join(missing_alphas[:5])})"
        )
    if mapped_alphas:
        structure["atom_alphas"] = {str(i): float(v) for i, v in sorted(mapped_alphas.items())}
    else:
        structure.pop("atom_alphas", None)
    lights: list[dict[str, Any]] = []
    for entry in overrides.get("lights") or []:
        j = keymap.index(entry["atom"])
        if j is None:
            warnings.append(f"atom_overrides.lights: atom {entry['atom']} is not in the displayed structure")
            continue
        lights.append({"index": int(j), "color": entry["color"], "intensity": entry["intensity"], "halo": entry["halo"]})
    if lights:
        structure["light_sources"] = sorted(lights, key=lambda e: e["index"])
    else:
        structure.pop("light_sources", None)
    return keymap


def _apply_dof(structure: dict[str, Any], view: Mapping[str, Any] | None, focus_keys: Sequence[str], keymap: AtomKeyMap) -> None:
    if not isinstance(view, Mapping) or not view.get("dof_enabled"):
        structure.pop("dof", None)
        return
    dof: dict[str, Any] = {
        "enabled": True,
        "focus_offset": round(float(view.get("dof_focus_offset", 0.0) or 0.0), 3),
        "aperture": float(view.get("dof_aperture", 0.072) or 0.072),
    }
    idx, _missing = keymap.indices_for(focus_keys)
    pos = structure.get("positions") or []
    pts = [pos[i] for i in idx if 0 <= i < len(pos)]
    if pts:
        dof["focus_point"] = [round(float(v), 5) for v in np.mean(np.asarray(pts, dtype=np.float64), axis=0)]
    structure["dof"] = dof


def _apply_display_geometry(
    structure: dict[str, Any],
    style: Mapping[str, Any],
    display: Mapping[str, Any],
    *,
    bond_rules: BondRules | None = None,
) -> None:
    """Hydrogen-bond contacts, coordination polyhedra and cell-vector flag, as the GUI adds them."""
    syms = structure.get("symbols", []) or []
    pos = structure.get("positions", []) or []
    n = len(syms)
    if display.get("hbonds") and n > 1 and len(pos) == n:
        from atmos_studio.viewport3d import _find_bonds, find_dashed_contacts

        bond_cfg = dict(style.get("bonds", {}) or {})
        if display.get("bonds", "style") != "style":
            bond_cfg["mode"] = display["bonds"]
            bond_cfg["enabled"] = display["bonds"] != "none"
        pos_arr = np.asarray(pos, dtype=np.float64)
        ghost = structure.get("ghost_start_index")
        bi, bj = _find_bonds(
            syms,
            pos_arr,
            bond_cfg,
            ghost_start_index=int(ghost) if ghost is not None else None,
            bond_rules=bond_rules,
        )
        has_cell = bool(structure.get("has_cell", False))
        structure["dashed_bonds"] = [
            [int(a), int(b)]
            for a, b in find_dashed_contacts(
                syms,
                pos_arr,
                bond_i=bi,
                bond_j=bj,
                mode="hbond",
                d_min=1.55,
                d_max=2.55,
                ghost_start_index=int(ghost) if ghost is not None else None,
                cell=structure.get("cell") if has_cell else None,
                pbc=structure.get("pbc") if has_cell else None,
            )
        ]
    if display.get("polyhedra") and n >= 5 and len(pos) == n:
        from atmos_studio.viewport3d import find_coordination_polyhedra

        structure["polyhedra"] = find_coordination_polyhedra(
            syms,
            pos,
            style=dict(style),
            cell_vecs=structure.get("cell") if structure.get("has_cell") else None,
            pbc=structure.get("pbc"),
            bond_rules=bond_rules,
        )
    if display.get("cell_vectors"):
        structure["show_cell_vectors"] = True


def _apply_display_alphas(
    structure: dict[str, Any],
    view: Mapping[str, Any] | None,
    display: Mapping[str, Any],
) -> None:
    """Compute per-atom ``alphas`` from ``z_depth_fade``, ``cutaway``, and anchor-mapped ``atom_alphas``."""
    pos = structure.get("positions") or []
    n = len(structure.get("symbols") or [])
    if n <= 0 or len(pos) != n:
        structure.pop("alphas", None)
        return

    alphas = [1.0] * n
    z_fade = display.get("z_depth_fade")
    if isinstance(z_fade, Mapping) and z_fade.get("enabled"):
        from atmos_studio.core.measurements import compute_depth_fade_alphas

        z_al = compute_depth_fade_alphas(
            pos,
            min_alpha=float(z_fade.get("min_alpha", 0.25)),
            max_alpha=float(z_fade.get("max_alpha", 1.0)),
        )
        alphas = [round(a * za, 3) for a, za in zip(alphas, z_al)]

    cut = display.get("cutaway")
    if isinstance(cut, Mapping) and cut.get("enabled"):
        from atmos_studio.viewport3d import compute_slice_mask, preset_to_quat, quat_normalize

        has_cell = bool(structure.get("has_cell", False))
        cell_vecs = structure.get("cell") if has_cell else None
        if isinstance(view, Mapping) and isinstance(view.get("rotation_quaternion"), (list, tuple)) and len(view["rotation_quaternion"]) == 4:
            q_raw = view["rotation_quaternion"]
            quat = quat_normalize((float(q_raw[0]), float(q_raw[1]), float(q_raw[2]), float(q_raw[3])))
        elif isinstance(view, Mapping) and view.get("preset"):
            quat = preset_to_quat(str(view["preset"]), cell_vecs)
        else:
            quat = preset_to_quat("iso", cell_vecs)
        raw_d = float(cut.get("depth", 1.0))
        depth_frac = max(0.05, min(1.0, raw_d / 100.0 if raw_d > 1.0 else raw_d))
        mask = compute_slice_mask(
            pos,
            mode=str(cut.get("axis", "z")),
            depth_fraction=depth_frac,
            quat=quat,
            cell_vecs=cell_vecs,
            origin=structure.get("origin") if has_cell else None,
        )
        if cut.get("invert"):
            mask = [not m for m in mask]
        alphas = [a if keep else 0.0 for a, keep in zip(alphas, mask)]

    atom_alphas = structure.get("atom_alphas")
    if isinstance(atom_alphas, Mapping):
        for k, v in atom_alphas.items():
            try:
                idx = int(k)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < n:
                alphas[idx] = max(0.0, min(1.0, float(v)))

    if any(abs(a - 1.0) > 1e-6 for a in alphas):
        structure["alphas"] = [round(max(0.0, min(1.0, float(a))), 4) for a in alphas]
    else:
        structure.pop("alphas", None)


def evaluate_project(
    project_path: str | Path,
    *,
    project: Mapping[str, Any] | None = None,
    verify_hash: bool = False,
    strict_style: bool = False,
    style_resolver: Callable[[str], Path] | None = None,
) -> EvaluatedProject:
    """Evaluate a project into its displayed structure, effective style and view.

    Order: structure edits on the source frame -> analysis steps on the unit cell -> Boundary /
    replicate / wrap / unwrap -> view slices -> anchor-keyed atom overrides, lights and DoF focus ->
    pinned probe annotations -> property colors (``color_by_colors`` + ``color_by`` meta for the colorbar).
    """
    ppath = Path(project_path).expanduser().resolve()
    proj = validate_project_dict(project) if project is not None else load_project(ppath)
    warnings: list[str] = []
    source_path, unit_frames, src_warnings = verify_source(proj, ppath, verify_hash=verify_hash)
    warnings.extend(src_warnings)
    n_frames = len(unit_frames)
    idx = resolve_frame_index(int(proj["source"]["frame_index"]), n_frames)

    exp = proj["expansion"]
    pbc_mode = exp["pbc_mode"]
    bond_rules = BondRules.from_dict(exp["bond_rules"])
    color_cfg = ColorByConfig.from_dict(proj["color_by"])
    source_frame, source_n_frames = idx, n_frames
    off_layers = frozenset(proj.get("disabled_layers") or ())
    journal = proj.get("edit_journal") or []
    if journal:
        # Edits turn the chosen frame into a single standalone structure (L1 before L2a)
        from atmos_studio.core.edit_journal import replay_edit_journal_with_diagnostics

        has_disabled = bool(off_layers) or any(isinstance(o, Mapping) and o.get("enabled") is False for o in journal)
        try:
            edited, _ops, edit_diags = replay_edit_journal_with_diagnostics(
                unit_frames[idx], journal, strict=(not has_disabled), disabled_layers=off_layers
            )
        except ValueError as exc:
            raise ProjectError(f"edit_journal: {exc}") from exc
        for oid, msg in edit_diags.items():
            if str(msg).startswith("error:"):
                warnings.append(f"edit layer {oid}: {msg}")
        if n_frames > 1:
            warnings.append(f"edit_journal applies to frame {idx} only; the other {n_frames - 1} frame(s) are not shown")
        unit_frames, n_frames, idx = [edited], 1, 0
    # Trajectory unwrapping and a trajectory-wide color range depend on every frame.
    need_all = n_frames > 1 and (pbc_mode == "unwrap" or (color_cfg.active and color_cfg.global_range))
    frames_in = unit_frames if need_all else [unit_frames[idx]]
    displayed, diagnostics = evaluate_pipeline_frames(
        frames_in,
        pipeline_from_dicts(proj["pipeline"], strict=True),
        replicate=tuple(exp["replicate"]),
        boundary=tuple(exp["boundary"]) if exp["boundary"] is not None else None,
        wrap=pbc_mode == "wrap",
        unwrap=pbc_mode == "unwrap",
        bond_rules=bond_rules,
        disabled_layers=off_layers,
    )
    structure = dict(displayed[idx if need_all else 0])
    for sid, msg in diagnostics.items():
        if msg.startswith("error:"):
            warnings.append(f"pipeline step {sid}: {msg}")

    pres = proj["presentation"]
    style = project_style(proj, ppath, strict=strict_style, warnings=warnings, style_resolver=style_resolver)
    view = copy.deepcopy(pres.get("view")) if pres.get("view") is not None else None

    keymap = _apply_atom_overrides(structure, pres["atom_overrides"], warnings)
    _apply_dof(structure, view, pres["atom_overrides"]["dof_focus"], keymap)
    _apply_display_geometry(structure, style, pres["display"], bond_rules=bond_rules)
    _apply_display_alphas(structure, view, pres["display"])
    if bond_rules.is_unified:
        structure["bond_rules"] = bond_rules.to_dict()
    else:
        structure.pop("bond_rules", None)

    probes = [Probe.from_dict(p) for p in proj["probes"]]
    annotations = merge_probe_annotations(style.get("annotations") or [], probes, structure)
    if annotations:
        style["annotations"] = annotations
    else:
        style.pop("annotations", None)
    if pres["overlays"].get("legend"):
        overlays = style.get("overlays") if isinstance(style.get("overlays"), dict) else {}
        style["overlays"] = {**overlays, "legend": True}
    elif isinstance(style.get("overlays"), dict) and style["overlays"].get("legend"):
        style["overlays"] = {**style["overlays"], "legend": False}
    if isinstance(style.get("lattice_planes"), list) and not style["lattice_planes"]:
        style.pop("lattice_planes")  # an empty plane list is the same as none; keep the effective style minimal
    style = validate_style_dict(style)

    if isinstance(style.get("lattice_planes"), list) and style["lattice_planes"]:
        from atmos_studio.core.crystallography import d_spacing, lattice_plane_polygon, normalize_lattice_planes

        unit_src = unit_frames[idx]
        if unit_src.get("has_cell") and isinstance(unit_src.get("cell"), list) and len(unit_src["cell"]) == 3:
            bnd = exp["boundary"]
            if bnd is not None:
                box = tuple(float(v) for v in bnd)
            else:
                rep_e = exp["replicate"]
                box = (0.0, float(rep_e[0]), 0.0, float(rep_e[1]), 0.0, float(rep_e[2]))
            origin = structure.get("origin") or (0.0, 0.0, 0.0)
            try:
                norm_planes = normalize_lattice_planes(style["lattice_planes"])
                meshes: list[dict[str, Any]] = []
                for spec in norm_planes:
                    verts = lattice_plane_polygon(
                        unit_src["cell"],
                        spec["hkl"],
                        spec["offset"],
                        boundary=box,
                        origin=origin,
                    )
                    meshes.append({
                        **spec,
                        "d_spacing": float(d_spacing(unit_src["cell"], spec["hkl"])),
                        "vertices": [[float(v[0]), float(v[1]), float(v[2])] for v in verts],
                    })
                structure["lattice_planes"] = meshes
            except ValueError:
                pass

    cb_res = _compute_color_by(structure, color_cfg, displayed if need_all else [structure], bond_rules=bond_rules)
    if cb_res is not None and any(cb_res.colors):
        structure["color_by_colors"] = cb_res.colors
        structure["color_by"] = cb_res.meta()
    else:
        structure.pop("color_by_colors", None)
        structure.pop("color_by", None)

    return EvaluatedProject(
        project=proj,
        project_path=ppath,
        source_path=source_path,
        structure=structure,
        style=style,
        view=view,
        frame_index=0 if journal else source_frame,
        n_frames=1 if journal else source_n_frames,
        pipeline_diagnostics=dict(diagnostics),
        warnings=warnings,
        probes=probes,
        color_by_result=cb_res,
    )


def project_stem(project_path: str | Path) -> str:
    """``01_pt111`` for ``01_pt111.atmos.json`` (plain stem for other names)."""
    name = Path(project_path).name
    return name[: -len(PROJECT_SUFFIX)] if name.lower().endswith(PROJECT_SUFFIX) else Path(name).stem


def _project_display_args(display: Any, *, single_view: bool) -> list[str]:
    from dataclasses import replace

    if display is None:
        return []
    # look applies "auto" to its Top panel only, which the recommended single-view render does not have.
    return (replace(display, slice_z="none") if display.slice_z == "auto" and not single_view else display).to_args()


def look_project(project_path: str | Path, *, out_png: str | Path | None = None, **look_kwargs: Any) -> dict[str, Any]:
    """:func:`atmos_studio.core.look.run_look` on the evaluated project (structure + effective style).

    ``look_kwargs`` are forwarded to ``run_look``; expansion and frame options are fixed by the project.
    The default image is ``<stem>_look.png`` next to the manifest.
    """
    import tempfile

    from atmos_studio.core.look import run_look
    from atmos_studio.core.render_cmd import build_render_argv, dimers_to_flag, format_command

    fixed = {"replicate", "boundary", "index", "type_map", "fmt", "lammps_style", "no_wrap", "unwrap", "sync_gui"}
    clash = sorted(k for k in fixed if k in look_kwargs)
    if clash:
        raise ProjectError(f"{', '.join(clash)} cannot be combined with a project; edit the project's source/expansion instead")
    evaluated = evaluate_project(project_path)
    ppath = evaluated.project_path
    stem = project_stem(ppath)
    out = Path(out_png).expanduser().resolve() if out_png is not None else ppath.with_name(f"{stem}_look.png")
    style_override = look_kwargs.get("style_path")
    with tempfile.TemporaryDirectory(prefix="atmos_project_look_") as td:
        paths = write_evaluated_inputs(evaluated, td)
        if look_kwargs.get("style_path") is None:
            # The project's own style is the look being inspected; an automatic style would replace it.
            look_kwargs["style_path"] = paths["style"]
            look_kwargs["auto_style"] = False
        res = run_look(paths["structure"], out_png=out, **look_kwargs)
    res["input"] = str(ppath)
    saved_style = res.get("saved_style")
    crop_z = str(look_kwargs.get("crop_z") or "auto")
    explicit_crop = crop_z not in ("auto", "none")
    view = res.get("saved_view")
    if view is None and str(look_kwargs.get("layout") or "2x2").strip().lower() == "single":
        view = str(look_kwargs.get("view") or "iso")
    elif view is None and explicit_crop:
        view = "iso"  # the project's saved camera would override the crop
    res["recommended_render_argv"] = build_render_argv(
        ppath,
        ppath.with_name(f"{stem}.png"),
        style=saved_style or (Path(style_override).expanduser().resolve() if style_override is not None else None),
        view=view,
        display_args=_project_display_args(
            look_kwargs.get("display"),
            single_view=res["layout"] == "single" and "top_panel_hidden_atoms" in (res.get("display") or {}),
        ),
        dimers=None if saved_style else dimers_to_flag(look_kwargs.get("dimers")),
        crop_z=crop_z if explicit_crop and not res.get("saved_view") else None,
    )
    res["recommended_render_cmd"] = format_command(res["recommended_render_argv"])
    res["project"] = {
        "source": str(evaluated.source_path),
        "frame_index": evaluated.frame_index,
        "pipeline_steps": len(evaluated.project["pipeline"]),
        "warnings": list(evaluated.warnings),
    }
    return res


def write_evaluated_inputs(evaluated: EvaluatedProject, out_dir: str | Path) -> dict[str, Path]:
    """Write ``structure.json``, ``style.json`` and (if any) ``view.json`` for the Cycles pipeline."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"structure": out / "structure.json", "style": out / "style.json"}
    paths["structure"].write_text(json.dumps(evaluated.structure), encoding="utf-8")
    paths["style"].write_text(json.dumps(evaluated.style, indent=2), encoding="utf-8")
    if evaluated.view is not None:
        paths["view"] = out / "view.json"
        paths["view"].write_text(json.dumps(evaluated.view, indent=2), encoding="utf-8")
    return paths


def apply_project_patches(
    project_path: str | Path,
    raw_patches: Any,
    *,
    evaluated: EvaluatedProject | None = None,
    selection: Sequence[int] | None = None,
    symbols: Sequence[str] | None = None,
    site_labels: Sequence[str] | None = None,
    sel_skip: str | None = None,
    out_path: str | Path | None = None,
    sync_gui: bool = False,
    strict: bool = False,
) -> dict[str, Any]:
    """Patch a ``.atmos.json`` project's presentation and anchor-keyed atom overrides atomically."""
    from atmos_studio.core.look import write_live_sync_trigger
    from atmos_studio.core.patch import apply_patch_expressions
    from atmos_studio.core.schema import SCHEMA_VERSION

    ppath = Path(project_path).expanduser().resolve()
    target_out = Path(out_path).expanduser().resolve() if out_path is not None else ppath
    ev = evaluated if evaluated is not None else evaluate_project(ppath, verify_hash=strict, strict_style=strict)
    project = copy.deepcopy(ev.project)
    pres = project["presentation"]
    style_dict = project_style(project, ppath, strict=strict)
    view_dict = dict(pres["view"]) if pres.get("view") is not None else {"schema_version": SCHEMA_VERSION}

    if symbols is None:
        syms_raw = ev.structure.get("symbols") or []
        symbols = [str(s) for s in syms_raw] or None
    if site_labels is None:
        raw_sl = ev.structure.get("site_labels")
        if isinstance(raw_sl, list) and len(raw_sl) == len(symbols or []):
            site_labels = [str(s) for s in raw_sl]

    res = apply_patch_expressions(
        raw_patches,
        style=style_dict,
        view=view_dict,
        selection=list(selection) if selection is not None else None,
        symbols=list(symbols) if symbols is not None else None,
        site_labels=list(site_labels) if site_labels is not None else None,
        default_target="style",
    )
    if res["style_changed"] and res["style"] is not None:
        st_new = res["style"]
        set_project_style(project, ppath, st_new)
        disp = pres.setdefault("display", {})
        ov_cfg = pres.setdefault("overlays", {})
        ren_cfg = pres.setdefault("render", {})
        changed_keys = set(res["changed"])
        if (
            ("cell.enabled" in changed_keys or "cell" in changed_keys)
            and isinstance(st_new.get("cell"), dict)
            and "enabled" in st_new["cell"]
        ):
            disp["show_cell"] = bool(st_new["cell"]["enabled"])
        if (
            ("polyhedra.enabled" in changed_keys or "polyhedra" in changed_keys)
            and isinstance(st_new.get("polyhedra"), dict)
            and "enabled" in st_new["polyhedra"]
        ):
            disp["polyhedra"] = bool(st_new["polyhedra"]["enabled"])
        if (
            any(k in changed_keys for k in ("bonds.enabled", "bonds.mode", "bonds", "atom_style"))
            and isinstance(st_new.get("bonds"), dict)
            and ("enabled" in st_new["bonds"] or "mode" in st_new["bonds"])
        ):
            disp["bonds"] = (
                "style"
                if bool(st_new["bonds"].get("enabled", True))
                and str(st_new["bonds"].get("mode", "auto")).lower() != "none"
                else "none"
            )
        if (
            ("overlays.legend" in changed_keys or "overlays" in changed_keys)
            and isinstance(st_new.get("overlays"), dict)
            and "legend" in st_new["overlays"]
        ):
            ov_cfg["legend"] = bool(st_new["overlays"]["legend"])
        if (
            ("render.samples" in changed_keys or "render" in changed_keys)
            and isinstance(st_new.get("render"), dict)
            and "samples" in st_new["render"]
        ):
            ren_cfg["samples"] = int(st_new["render"]["samples"])
        if any(k in changed_keys for k in ("background.mode", "background", "render.background", "render")):
            bg_raw = None
            if (
                ("render.background" in changed_keys or "render" in changed_keys)
                and isinstance(st_new.get("render"), dict)
                and "background" in st_new["render"]
            ):
                bg_raw = st_new["render"]["background"]
            elif (
                ("background.mode" in changed_keys or "background" in changed_keys)
                and isinstance(st_new.get("background"), dict)
                and "mode" in st_new["background"]
            ):
                bg_raw = st_new["background"]["mode"]
            if bg_raw is not None:
                bg_mode = str(bg_raw).strip().lower()
                if bg_mode in ("transparent", "dark", "white"):
                    pres["save_bg"] = bg_mode
    if res["view_changed"] and res["view"] is not None:
        pres["view"] = res["view"]

    keymap = AtomKeyMap(ev.structure)
    atom_ov = pres.setdefault("atom_overrides", {})
    colors = dict(atom_ov.get("colors") or {})
    materials = dict(atom_ov.get("materials") or {})
    styles = dict(atom_ov.get("styles") or {})
    alphas = dict(atom_ov.get("alphas") or {})
    warnings: list[str] = []
    if sel_skip:
        warnings.append(f"GUI selection ignored: {sel_skip}.")
    overrides_changed = False
    for ov in res["atom_overrides"]:
        if ov.get("persisted_in_style", False):
            continue
        prop = str(ov.get("prop") or "")
        if prop in ("color", "finish", "style", "alpha") and ov["indices"]:
            if prop == "alpha":
                a_val = float(ov["value"])
                for key in keymap.keys_for(ov["indices"]):
                    if alphas.get(key) != a_val:
                        alphas[key] = a_val
                        overrides_changed = True
            else:
                target = colors if prop == "color" else (materials if prop == "finish" else styles)
                for key in keymap.keys_for(ov["indices"]):
                    if target.get(key) != ov["value"]:
                        target[key] = ov["value"]
                        overrides_changed = True
            ov["persisted_in_project"] = True
            continue
        warnings.append(
            f"Atom override '{ov['prop']}' for indices {ov['indices']} cannot be stored in a project and was not applied."
        )
    atom_ov["colors"] = colors
    atom_ov["materials"] = materials
    atom_ov["styles"] = styles
    atom_ov["alphas"] = alphas

    changed = bool(res["style_changed"] or res["view_changed"] or overrides_changed)
    if target_out != ppath:
        project = rebase_project(project, ppath, target_out)
        save_project(target_out, project)
        project_written = True
    elif changed:
        save_project(ppath, project)
        project_written = True
    else:
        project_written = False

    sync_written = False
    if sync_gui:
        write_live_sync_trigger(target_out)
        sync_written = True

    summary: dict[str, Any] = {
        "ok": True,
        "kind": "project",
        "changed": res["changed"],
        "project_path": str(target_out),
        "output": str(target_out),
        "project_written": project_written,
        "atom_overrides": res["atom_overrides"],
        "sync_gui": sync_written,
    }
    if warnings:
        summary["warnings"] = warnings
    return summary
