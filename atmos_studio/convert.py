"""Convert ASE-supported atomic structure files into neutral JSON for Blender."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np


def parse_type_map(spec: str | list[str] | None) -> dict[int, int] | None:
    """Parse LAMMPS type-to-element mappings into ``{type_id: atomic_number}``.

    Accepts forms like ``"1:Al,2:C,3:H"``, ``"Al,C,H"``, or ``["1:Al", "2:C"]``.
    """
    if not spec:
        return None
    if isinstance(spec, str):
        tokens = [t.strip() for t in spec.replace(";", ",").split(",") if t.strip()]
    else:
        tokens = []
        for item in spec:
            tokens.extend(t.strip() for t in item.replace(";", ",").split(",") if t.strip())
    if not tokens:
        return None

    from ase.data import atomic_numbers

    z_map: dict[int, int] = {}
    for idx, tok in enumerate(tokens, start=1):
        if ":" in tok or "=" in tok:
            sep = ":" if ":" in tok else "="
            left, right = tok.split(sep, 1)
            type_id = int(left.strip())
            sym = right.strip()
        else:
            type_id = idx
            sym = tok
        if sym.isdigit():
            z_map[type_id] = int(sym)
        else:
            if sym not in atomic_numbers:
                raise ValueError(f"Unknown chemical symbol in type map: {sym!r}")
            z_map[type_id] = int(atomic_numbers[sym])
    return z_map


def _extract_site_labels_before_repeat(atoms) -> list[str] | None:
    """Extract per-atom site labels from extxyz/ASE arrays or CIF ``_atom_site_label`` tags."""
    n = len(atoms)
    if n <= 0:
        return None
    for key in ("site_label", "site_labels", "label"):
        arr = atoms.arrays.get(key)
        if arr is not None and len(arr) == n:
            return [str(x).strip() for x in arr]
    for key in ("site_labels", "site_label"):
        val = atoms.info.get(key)
        if isinstance(val, (list, tuple)) and len(val) == n:
            return [str(x).strip() for x in val]
    raw_cif_labels = atoms.info.get("_atom_site_label")
    if raw_cif_labels is not None:
        if isinstance(raw_cif_labels, (list, tuple, np.ndarray)):
            cif_labels = [str(x).strip() for x in raw_cif_labels]
        else:
            cif_labels = [str(raw_cif_labels).strip()]
        kinds = atoms.arrays.get("spacegroup_kinds")
        if kinds is not None and len(kinds) == n:
            if all(0 <= int(k) < len(cif_labels) for k in kinds):
                return [cif_labels[int(k)] for k in kinds]
        if len(cif_labels) == n:
            return cif_labels
    return None


def _extract_colors_before_repeat(atoms) -> list[str] | None:
    """Extract per-atom hex ``#RRGGBB`` colors from ASE arrays or info if present."""
    n = len(atoms)
    if n <= 0:
        return None
    for key in ("color", "colors"):
        arr = atoms.arrays.get(key)
        if arr is None or len(arr) != n:
            continue
        np_arr = np.asarray(arr)
        if np_arr.ndim == 1:
            return [str(c).strip() for c in np_arr.tolist()]
        if np_arr.ndim == 2 and np_arr.shape[1] >= 3:
            cols: list[str] = []
            max_v = float(np.max(np_arr[:, :3])) if len(np_arr) else 1.0
            scale = 255.0 if max_v <= 1.0 + 1e-6 else 1.0
            for row in np_arr[:, :3]:
                r = max(0, min(255, int(round(float(row[0]) * scale))))
                g = max(0, min(255, int(round(float(row[1]) * scale))))
                b = max(0, min(255, int(round(float(row[2]) * scale))))
                cols.append(f"#{r:02X}{g:02X}{b:02X}")
            return cols
    info_cols = atoms.info.get("colors")
    if isinstance(info_cols, (list, tuple)) and len(info_cols) == n:
        return [str(c).strip() for c in info_cols]
    return None


from atmos_studio.core.isosurface import (
    decode_isosurface_mesh_payload,
    encode_isosurface_mesh_payload,
    extract_isosurfaces_from_grid,
    infer_volumetric_format,
    is_volumetric_file,
    load_volumetric_grid,
    tile_isosurface_meshes,
)
from atmos_studio.core.vectors import coerce_vector_array_f64

_KNOWN_3VECTOR_KEYS: tuple[str, ...] = ("forces", "momenta", "displacement")
_KNOWN_MAGMOM_KEYS: tuple[str, ...] = ("magmoms", "initial_magmoms")
_NEUTRAL_NON_VECTOR_TOP_KEYS: frozenset[str] = frozenset({
    "schema_version",
    "source",
    "symbols",
    "positions",
    "cell",
    "pbc",
    "has_cell",
    "origin",
    "energy_ev",
    "ghost_start_index",
    "ghost_tint",
    "alphas",
    "radius_scales",
    "colors",
    "site_labels",
    "atom_colors",
    "atom_materials",
    "atom_styles",
    "dashed_bonds",
    "dashed_color",
    "polyhedra",
    "light_sources",
    "dof",
    "annotations",
    "vectors",
    "show_cell_vectors",
    "vector_mode",
    "isosurfaces",
    "volumetric",
})


def _looks_like_top_level_vector_field(val: Any, n_atoms: int) -> bool:
    """Return True if *val* is a top-level per-atom 3-vector or 1D scalar numeric list/array of length ``n_atoms``."""
    if n_atoms <= 0:
        return False
    if isinstance(val, np.ndarray):
        if val.dtype == np.bool_ or val.dtype.kind not in ("i", "u", "f"):
            return False
        return (val.ndim == 2 and val.shape == (n_atoms, 3)) or (val.ndim == 1 and val.shape == (n_atoms,))
    if not isinstance(val, (list, tuple)) or len(val) != n_atoms:
        return False
    first_non_none = next((x for x in val if x is not None), None)
    if first_non_none is None:
        return False
    if isinstance(first_non_none, (list, tuple, np.ndarray)):
        for row in val:
            if row is None:
                continue
            if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != 3:
                return False
            for c in row:
                if c is not None and (isinstance(c, bool) or not isinstance(c, (int, float, np.number))):
                    return False
        return True
    for item in val:
        if item is None:
            continue
        if isinstance(item, (bool, list, tuple, np.ndarray)) or not isinstance(item, (int, float, np.number)):
            return False
    return True
_RESERVED_ARRAY_KEYS: frozenset[str] = frozenset({
    "positions",
    "numbers",
    "color",
    "colors",
    "masses",
    "tags",
    "initial_charges",
    "spacegroup_kinds",
    "site_label",
    "site_labels",
    "label",
    "id",
    "atom_id",
    "type",
    "mol-id",
    "mol_id",
    "resid",
    "residuenumbers",
    "occupancies",
    "bfactors",
    "forces",
    "momenta",
    "displacement",
    "magmoms",
    "initial_magmoms",
})
_INFO_TENSOR_EXCLUSIONS: frozenset[str] = frozenset({
    "stress",
    "virial",
    "cell",
    "lattice",
    "dipole",
    "quadrupole",
    "rotation",
    "matrix",
    "vectors",
    "vector_keys",
    "site_labels",
    "site_label",
    "colors",
    "color",
    "_atom_site_label",
    "energy",
    "free_energy",
    "E",
    "dft_energy",
})
_INFO_TENSOR_EXCLUSIONS_LOW: frozenset[str] = frozenset(k.lower() for k in _INFO_TENSOR_EXCLUSIONS)
_INFO_TENSOR_EXCLUSION_SUBSTRINGS: tuple[str, ...] = (
    "stress",
    "virial",
    "dipole",
    "quadrupole",
    "polarizability",
)


def _is_excluded_info_key(key_name: str) -> bool:
    k_low = str(key_name).lower()
    return k_low in _INFO_TENSOR_EXCLUSIONS_LOW or any(sub in k_low for sub in _INFO_TENSOR_EXCLUSION_SUBSTRINGS)


def _is_valid_per_atom_info_vector(raw: Any, n_atoms: int, *, allow_scalar: bool) -> bool:
    """Return True if *raw* from ``atoms.info`` has a valid per-atom vector shape and numeric dtype."""
    if n_atoms <= 0 or not isinstance(raw, (list, tuple, np.ndarray)):
        return False
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating) or raw.dtype.kind not in ("i", "u", "f"):
            return False
        if raw.ndim == 2 and raw.shape == (n_atoms, 3):
            return True
        if allow_scalar and raw.ndim == 1 and raw.shape == (n_atoms,):
            return True
        return False
    if len(raw) != n_atoms:
        return False
    first_non_none = next((x for x in raw if x is not None), None)
    if first_non_none is None:
        return False
    if isinstance(first_non_none, (list, tuple, np.ndarray)):
        for row in raw:
            if row is None:
                continue
            if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != 3:
                return False
            for c in row:
                if c is not None and (isinstance(c, (bool, str, bytes)) or not isinstance(c, (int, float, np.number))):
                    return False
        return True
    if not allow_scalar:
        return False
    for val in raw:
        if val is None:
            continue
        if isinstance(val, (bool, str, bytes, list, tuple, np.ndarray)) or not isinstance(val, (int, float, np.number)):
            return False
    return True


def _serialize_vector_array(
    raw: Any,
    n_atoms: int,
    key_name: str,
    *,
    allow_scalar: bool = False,
) -> list[list[float | None]]:
    """Validate shape/dtype and serialize per-atom vectors, mapping non-finite rows to ``[None, None, None]``."""
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating) or raw.dtype.kind in ("U", "S"):
            raise ValueError(f"Vector field {key_name!r} must have numeric dtype, got {raw.dtype}.")
        if raw.ndim == 0 or raw.ndim > 2:
            raise ValueError(f"Vector field {key_name!r} has unsupported ndim={raw.ndim} (shape {raw.shape}).")
        if len(raw) != n_atoms:
            raise ValueError(f"Vector field {key_name!r} length {len(raw)} != atom count {n_atoms}.")
        if raw.ndim == 1 and not allow_scalar:
            raise ValueError(f"Vector field {key_name!r} must have shape ({n_atoms}, 3), got {raw.shape}.")
        if raw.ndim == 2 and raw.shape[1] != 3:
            raise ValueError(f"Vector field {key_name!r} must have shape ({n_atoms}, 3), got {raw.shape}.")

    if isinstance(raw, (list, tuple)) and len(raw) > 0:
        first_non_none = next((x for x in raw if x is not None), None)
        if not allow_scalar and not isinstance(first_non_none, (list, tuple, np.ndarray)):
            raise ValueError(f"Vector field {key_name!r} must contain 3-component rows for {n_atoms} atoms.")

    arr = coerce_vector_array_f64(raw, n_atoms, key_name=key_name)
    out: list[list[float | None]] = []
    for row in arr:
        if np.all(np.isfinite(row)):
            out.append([float(row[0]), float(row[1]), float(row[2])])
        else:
            out.append([None, None, None])
    return out


def _is_auto_discoverable_numeric_array(raw: Any, n_atoms: int, *, from_info: bool = False) -> tuple[bool, bool]:
    """Return ``(should_extract, allow_scalar)`` for auto-discovered custom array keys."""
    try:
        arr = np.asarray(raw)
    except Exception:
        return False, False
    if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.complexfloating):
        return False, False
    if arr.dtype.kind not in ("i", "u", "f"):
        return False, False
    if arr.ndim == 2 and arr.shape == (n_atoms, 3):
        return True, False
    if arr.ndim == 1 and arr.shape == (n_atoms,) and not from_info:
        return True, True
    if arr.ndim == 1 and arr.shape == (n_atoms,) and from_info and np.issubdtype(arr.dtype, np.floating):
        return True, True
    return False, False


def _extract_vectors_before_repeat(
    atoms,
    vector_sources: list[str] | tuple[str, ...] | None = None,
) -> dict[str, list[list[float | None]]]:
    """Extract all per-atom 3D vector fields (``forces``, ``momenta``, ``magmoms``, ``displacement``, custom)."""
    n = len(atoms)
    if n <= 0:
        return {}
    vectors: dict[str, list[list[float | None]]] = {}
    calc = getattr(atoms, "_calc", None)
    calc_results = getattr(calc, "results", {}) if calc is not None else {}
    if not isinstance(calc_results, dict):
        calc_results = {}

    requested = {str(s).strip() for s in (vector_sources or []) if str(s).strip()}
    info_vec_keys = atoms.info.get("vector_keys")
    if isinstance(info_vec_keys, (list, tuple, set)):
        requested.update(str(s).strip() for s in info_vec_keys if str(s).strip())

    # 1. Known 3-vector fields (arrays -> calc_results -> valid per-atom atoms.info)
    for key in _KNOWN_3VECTOR_KEYS:
        raw = atoms.arrays.get(key)
        if raw is None and key in calc_results:
            raw = calc_results.get(key)
        if raw is None:
            info_cand = atoms.info.get(key)
            if info_cand is not None and _is_valid_per_atom_info_vector(info_cand, n, allow_scalar=False):
                raw = info_cand
        if raw is not None:
            vectors[key] = _serialize_vector_array(raw, n, key, allow_scalar=False)

    # 2. Magnetic moments: final `magmoms` (arrays -> calc -> valid info) then `initial_magmoms` fallback
    raw_mag = atoms.arrays.get("magmoms")
    if raw_mag is None:
        raw_mag = calc_results.get("magmoms")
    info_mag_valid = False
    if raw_mag is None:
        info_mag = atoms.info.get("magmoms")
        if info_mag is not None and _is_valid_per_atom_info_vector(info_mag, n, allow_scalar=True):
            raw_mag = info_mag
            info_mag_valid = True
    if raw_mag is None:
        raw_mag = atoms.arrays.get("initial_magmoms")
    if raw_mag is None:
        info_imag = atoms.info.get("initial_magmoms")
        if info_imag is not None and _is_valid_per_atom_info_vector(info_imag, n, allow_scalar=True):
            raw_mag = info_imag
    if raw_mag is not None:
        vectors["magmoms"] = _serialize_vector_array(raw_mag, n, "magmoms", allow_scalar=True)

    # Validate & preserve explicit initial_magmoms if final magmoms came from arrays, calc, or valid info
    raw_init_mag = atoms.arrays.get("initial_magmoms")
    if raw_init_mag is None:
        info_imag = atoms.info.get("initial_magmoms")
        if info_imag is not None and _is_valid_per_atom_info_vector(info_imag, n, allow_scalar=True):
            raw_init_mag = info_imag
    if raw_init_mag is not None and (
        atoms.arrays.get("magmoms") is not None
        or calc_results.get("magmoms") is not None
        or info_mag_valid
    ):
        vectors["initial_magmoms"] = _serialize_vector_array(raw_init_mag, n, "initial_magmoms", allow_scalar=True)

    # 3. Explicit per-atom `atoms.info["vectors"]` mapping
    info_vecs = atoms.info.get("vectors")
    if isinstance(info_vecs, dict):
        for k_raw, raw_v in info_vecs.items():
            k = str(k_raw).strip()
            if not k:
                continue
            allow_sc = k in _KNOWN_MAGMOM_KEYS or k not in _KNOWN_3VECTOR_KEYS
            vectors[k] = _serialize_vector_array(raw_v, n, k, allow_scalar=allow_sc)

    # 4. Custom keys in `atoms.arrays`
    for k, raw_arr in atoms.arrays.items():
        if k.startswith("_") or k in _RESERVED_ARRAY_KEYS or k in vectors:
            continue
        if k in requested:
            vectors[k] = _serialize_vector_array(raw_arr, n, k, allow_scalar=True)
            continue
        ok, allow_sc = _is_auto_discoverable_numeric_array(raw_arr, n, from_info=False)
        if ok:
            vectors[k] = _serialize_vector_array(raw_arr, n, k, allow_scalar=allow_sc)

    # 5. Custom per-atom arrays in `atoms.info`
    for k, raw_info in atoms.info.items():
        k_str = str(k)
        if k_str.startswith("_") or k_str in _RESERVED_ARRAY_KEYS or k_str in vectors or k_str == "vectors":
            continue
        if k_str in requested:
            vectors[k_str] = _serialize_vector_array(raw_info, n, k_str, allow_scalar=True)
            continue
        if _is_excluded_info_key(k_str):
            continue
        if isinstance(raw_info, (list, tuple, np.ndarray)):
            ok, allow_sc = _is_auto_discoverable_numeric_array(raw_info, n, from_info=True)
            if ok:
                vectors[k_str] = _serialize_vector_array(raw_info, n, k_str, allow_scalar=allow_sc)

    # Ensure any remaining explicitly requested sources are validated if present in calc_results
    for req_k in sorted(requested):
        if req_k in vectors:
            continue
        if req_k in calc_results and calc_results[req_k] is not None:
            vectors[req_k] = _serialize_vector_array(calc_results[req_k], n, req_k, allow_scalar=True)

    return vectors


def _extract_forces_before_repeat(atoms) -> list[list[float | None]] | None:
    """Extract per-atom ``(N, 3)`` force vectors from ASE arrays or cached calculator results."""
    vecs = _extract_vectors_before_repeat(atoms)
    return vecs.get("forces")


def _extract_magmoms_before_repeat(atoms) -> list[list[float | None]] | None:
    """Extract per-atom ``(N, 3)`` spin/magnetic vectors (promoting scalar moments along +z)."""
    vecs = _extract_vectors_before_repeat(atoms)
    return vecs.get("magmoms")


def slice_neutral_dict(
    payload: dict[str, Any],
    mask: list[bool] | np.ndarray | None = None,
    *,
    crop_z: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Slice a neutral structure dict consistently across all per-atom arrays and ``vectors``."""
    out = dict(payload)
    symbols = list(out.get("symbols", []))
    pos = list(out.get("positions", []))
    n = len(symbols)
    if n == 0:
        return out
    if mask is not None:
        keep_mask = np.asarray(mask, dtype=bool)
        if keep_mask.shape != (n,):
            raise ValueError(f"Slice mask shape {keep_mask.shape} != ({n},).")
    elif crop_z is not None:
        z_lo, z_hi = float(crop_z[0]), float(crop_z[1])
        if z_hi < z_lo:
            z_lo, z_hi = z_hi, z_lo
        z_vals = np.asarray([float(p[2]) for p in pos], dtype=np.float64)
        keep_mask = (z_vals >= z_lo) & (z_vals <= z_hi)
    else:
        return out

    keep_indices = [int(i) for i in np.nonzero(keep_mask)[0]]
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}

    out["symbols"] = [symbols[i] for i in keep_indices]
    out["positions"] = [pos[i] for i in keep_indices]
    raw_vecs = out.get("vectors")
    slice_top_keys: list[str] = [
        "alphas",
        "radius_scales",
        "colors",
        "site_labels",
        "forces",
        "magmoms",
        "momenta",
        "displacement",
        "initial_magmoms",
    ]
    if isinstance(raw_vecs, dict):
        for vk in raw_vecs.keys():
            vk_s = str(vk)
            if vk_s not in slice_top_keys and vk_s not in _NEUTRAL_NON_VECTOR_TOP_KEYS:
                slice_top_keys.append(vk_s)
    for tk in list(out.keys()):
        if tk not in slice_top_keys and tk not in _NEUTRAL_NON_VECTOR_TOP_KEYS:
            if _looks_like_top_level_vector_field(out.get(tk), n):
                slice_top_keys.append(tk)

    for list_key in slice_top_keys:
        raw_list = out.get(list_key)
        if isinstance(raw_list, (list, tuple)) and len(raw_list) == n:
            out[list_key] = [raw_list[i] for i in keep_indices]
        elif isinstance(raw_list, np.ndarray) and len(raw_list) == n:
            out[list_key] = raw_list[keep_indices].tolist()

    if isinstance(raw_vecs, dict):
        new_vecs: dict[str, Any] = {}
        for vk, v_list in raw_vecs.items():
            if isinstance(v_list, (list, tuple)) and len(v_list) == n:
                new_vecs[vk] = [
                    list(v_list[i]) if isinstance(v_list[i], (list, tuple, np.ndarray)) else v_list[i]
                    for i in keep_indices
                ]
            elif isinstance(v_list, np.ndarray) and len(v_list) == n:
                new_vecs[vk] = v_list[keep_indices].tolist()
        out["vectors"] = new_vecs

    for map_key in ("atom_colors", "atom_materials", "atom_styles"):
        raw_map = out.get(map_key)
        if isinstance(raw_map, dict):
            remapped: dict[str, Any] = {}
            for k_idx, val in raw_map.items():
                try:
                    oi = int(k_idx)
                except (TypeError, ValueError):
                    continue
                if oi in old_to_new:
                    remapped[str(old_to_new[oi])] = val
            out[map_key] = remapped

    if isinstance(out.get("light_sources"), list):
        new_lights: list[Any] = []
        for entry in out["light_sources"]:
            if not isinstance(entry, dict):
                continue
            if "index" in entry and entry["index"] is not None:
                raw_idx = entry["index"]
                if isinstance(raw_idx, (list, tuple)):
                    kept_idx: list[int] = []
                    for sub_i in raw_idx:
                        try:
                            oi = int(sub_i)
                        except (TypeError, ValueError):
                            continue
                        if oi in old_to_new:
                            kept_idx.append(old_to_new[oi])
                    if kept_idx:
                        ent_copy = copy.deepcopy(entry)
                        ent_copy["index"] = kept_idx
                        new_lights.append(ent_copy)
                else:
                    try:
                        oi = int(raw_idx)
                    except (TypeError, ValueError):
                        continue
                    if oi in old_to_new:
                        ent_copy = copy.deepcopy(entry)
                        ent_copy["index"] = old_to_new[oi]
                        new_lights.append(ent_copy)
            else:
                new_lights.append(copy.deepcopy(entry))
        out["light_sources"] = new_lights

    if isinstance(out.get("dashed_bonds"), list):
        out["dashed_bonds"] = [
            [old_to_new[int(p[0])], old_to_new[int(p[1])]]
            for p in out["dashed_bonds"]
            if isinstance(p, (list, tuple)) and len(p) >= 2 and int(p[0]) in old_to_new and int(p[1]) in old_to_new
        ]
    if crop_z is not None and isinstance(out.get("isosurfaces"), list) and out["isosurfaces"]:
        z_lo_c, z_hi_c = float(crop_z[0]), float(crop_z[1])
        if z_hi_c < z_lo_c:
            z_lo_c, z_hi_c = z_hi_c, z_lo_c
        sliced_isos: list[dict[str, Any]] = []
        for raw_iso in out["isosurfaces"]:
            if not isinstance(raw_iso, dict):
                continue
            dec = decode_isosurface_mesh_payload(raw_iso)
            v_arr = dec["vertices"]
            n_arr = dec["normals"]
            f_arr = dec["faces"]
            if v_arr.shape[0] == 0 or f_arr.shape[0] == 0:
                continue
            tri_z = v_arr[f_arr, 2]
            keep_tri = (np.max(tri_z, axis=1) >= z_lo_c) & (np.min(tri_z, axis=1) <= z_hi_c)
            if np.all(keep_tri):
                sliced_isos.append(raw_iso)
                continue
            kept_f = f_arr[keep_tri]
            if kept_f.shape[0] == 0:
                continue
            used = np.unique(kept_f.ravel())
            remap = np.full(v_arr.shape[0], -1, dtype=np.int64)
            remap[used] = np.arange(used.size, dtype=np.int64)
            dec["vertices"] = np.ascontiguousarray(v_arr[used], dtype=np.float32)
            dec["normals"] = np.ascontiguousarray(n_arr[used], dtype=np.float32)
            dec["faces"] = np.ascontiguousarray(remap[kept_f], dtype=np.uint32)
            sliced_isos.append(encode_isosurface_mesh_payload(dec))
        out["isosurfaces"] = sliced_isos
    return out


def read_structure(
    input_path: Path,
    fmt: str | None = None,
    type_map: str | list[str] | None = None,
    lammps_style: str | None = None,
    index: int | str = -1,
):
    """Read an atomic structure file via ASE with optional LAMMPS type mapping."""
    import ase.io

    read_kwargs: dict[str, Any] = {"index": index}
    inferred_fmt = fmt
    is_cif = (inferred_fmt == "cif") or (inferred_fmt is None and input_path.suffix.lower() == ".cif")
    if inferred_fmt is None and input_path.suffix.lower() in {".data", ".lmp"}:
        inferred_fmt = "lammps-data"
    if inferred_fmt is not None:
        read_kwargs["format"] = inferred_fmt
    if is_cif:
        read_kwargs["store_tags"] = True

    z_map = parse_type_map(type_map)
    if inferred_fmt == "lammps-data" or (fmt is None and input_path.name.lower().startswith("data.")):
        if z_map:
            read_kwargs["Z_of_type"] = z_map
        if lammps_style:
            read_kwargs["atom_style"] = lammps_style

    try:
        atoms = ase.io.read(str(input_path), **read_kwargs)
    except TypeError:
        if "store_tags" in read_kwargs:
            read_kwargs.pop("store_tags", None)
            atoms = ase.io.read(str(input_path), **read_kwargs)
        else:
            raise
    if z_map and inferred_fmt != "lammps-data":
        # Allow remapping symbols even on generic formats if explicitly requested
        for item in (atoms if isinstance(atoms, list) else [atoms]):
            nums = item.get_atomic_numbers()
            item.set_atomic_numbers([z_map.get(int(z), int(z)) for z in nums])
    return atoms


def atoms_to_neutral_dict(
    atoms,
    source: str = "",
    replicate: tuple[int, int, int] = (1, 1, 1),
    wrap: bool = True,
    vector_sources: list[str] | tuple[str, ...] | None = None,
    crop_z: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Convert an ``ase.Atoms`` instance to a neutral JSON-serializable dictionary."""
    base_site_labels = _extract_site_labels_before_repeat(atoms)
    base_colors = _extract_colors_before_repeat(atoms)
    base_vectors = _extract_vectors_before_repeat(atoms, vector_sources=vector_sources)

    work = atoms.copy()
    rx, ry, rz = (int(replicate[0]), int(replicate[1]), int(replicate[2]))
    if rx < 1 or ry < 1 or rz < 1:
        raise ValueError(f"Replication counts must be >= 1, got {replicate}")

    has_cell = bool(work.cell.rank == 3)
    pbc_flags = [bool(p) for p in work.pbc]
    if wrap and has_cell and any(pbc_flags):
        work.wrap(pbc=pbc_flags)

    site_labels = list(base_site_labels) if base_site_labels is not None else None
    colors = list(base_colors) if base_colors is not None else None
    vectors = {k: [list(row) for row in rows] for k, rows in base_vectors.items()}
    if (rx, ry, rz) != (1, 1, 1):
        if not has_cell:
            raise ValueError("Cannot replicate a non-periodic structure without a 3D cell.")
        n_base = len(work)
        if n_base > 0 and (base_site_labels is not None or base_colors is not None or bool(base_vectors)):
            work.arrays["_ab_idx"] = np.arange(n_base, dtype=np.int64)
        work = work.repeat((rx, ry, rz))
        if wrap and any(pbc_flags):
            work.wrap(pbc=pbc_flags)
        idx_map = work.arrays.pop("_ab_idx", None)
        if idx_map is not None:
            if base_site_labels is not None:
                site_labels = [base_site_labels[int(k)] for k in idx_map]
            if base_colors is not None:
                colors = [base_colors[int(k)] for k in idx_map]
            if base_vectors:
                vectors = {
                    vk: [list(base_rows[int(k)]) for k in idx_map]
                    for vk, base_rows in base_vectors.items()
                }

    energy_ev: float | None = None
    for e_key in ("energy", "free_energy", "E", "dft_energy"):
        if e_key in atoms.info:
            try:
                energy_ev = float(atoms.info[e_key])
                break
            except Exception:
                pass
    if energy_ev is None and getattr(atoms, "_calc", None) is not None:
        try:
            res = getattr(atoms._calc, "results", {})
            if isinstance(res, dict) and "energy" in res:
                energy_ev = float(res["energy"])
        except Exception:
            pass

    n_out = len(work)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "source": source,
        "symbols": work.get_chemical_symbols(),
        "positions": [[float(x), float(y), float(z)] for x, y, z in work.get_positions()],
        "cell": [[float(x), float(y), float(z)] for x, y, z in work.cell.array],
        "pbc": pbc_flags,
        "has_cell": has_cell,
        "origin": [0.0, 0.0, 0.0],
    }
    if site_labels is not None and len(site_labels) == n_out:
        payload["site_labels"] = site_labels
    if colors is not None and len(colors) == n_out:
        payload["colors"] = colors
    if vectors:
        aligned_vectors = {vk: v_rows for vk, v_rows in vectors.items() if len(v_rows) == n_out}
        if aligned_vectors:
            payload["vectors"] = aligned_vectors
            if "forces" in aligned_vectors:
                payload["forces"] = [list(r) for r in aligned_vectors["forces"]]
            if "magmoms" in aligned_vectors:
                payload["magmoms"] = [list(r) for r in aligned_vectors["magmoms"]]
    if energy_ev is not None:
        payload["energy_ev"] = energy_ev
    if crop_z is not None:
        payload = slice_neutral_dict(payload, crop_z=crop_z)
    return payload


def transform_neutral_dict(
    payload: dict[str, Any],
    replicate: tuple[int, int, int] = (1, 1, 1),
    wrap: bool = True,
    strict_nonperiodic_replicate: bool = True,
    crop_z: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Apply axis-wise periodic wrapping and supercell replication directly to a neutral dict."""
    rx, ry, rz = (int(replicate[0]), int(replicate[1]), int(replicate[2]))
    if rx < 1 or ry < 1 or rz < 1:
        raise ValueError(f"Replication counts must be >= 1, got {replicate}")

    out = dict(payload)
    symbols = list(out.get("symbols", []))
    n_orig = len(symbols)
    pos_arr = np.asarray(out.get("positions", []), dtype=float).reshape((-1, 3))
    cell_mat = np.asarray(out.get("cell", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), dtype=float).reshape((3, 3))
    origin_arr = np.asarray(out.get("origin", [0.0, 0.0, 0.0]), dtype=float).reshape((3,))
    has_cell = bool(out.get("has_cell", False))
    raw_pbc = out.get("pbc", [has_cell, has_cell, has_cell])
    pbc_flags = [bool(raw_pbc[k]) if k < len(raw_pbc) else has_cell for k in range(3)]

    # Normalize & validate all incoming vector fields without mutating caller's nested dicts
    canon_vectors: dict[str, list[list[float | None]]] = {}
    raw_nested_vecs = out.get("vectors")
    if raw_nested_vecs is not None:
        if not isinstance(raw_nested_vecs, dict):
            raise ValueError(f"Payload 'vectors' must be a dict, got {type(raw_nested_vecs).__name__}.")
        for vk, v_raw in raw_nested_vecs.items():
            if v_raw is None:
                continue
            allow_sc = str(vk) in _KNOWN_MAGMOM_KEYS or str(vk) not in _KNOWN_3VECTOR_KEYS
            canon_vectors[str(vk)] = _serialize_vector_array(v_raw, n_orig, str(vk), allow_scalar=allow_sc)
    known_top_specs = (
        ("forces", False),
        ("momenta", False),
        ("displacement", False),
        ("magmoms", True),
        ("initial_magmoms", True),
    )
    known_top_names = {tk for tk, _ in known_top_specs}
    for top_k, allow_sc in known_top_specs:
        top_v = out.get(top_k)
        if top_v is not None:
            ser = _serialize_vector_array(top_v, n_orig, top_k, allow_scalar=allow_sc)
            out[top_k] = ser
            canon_vectors.setdefault(top_k, [list(r) for r in ser])
    for tk in list(out.keys()):
        if tk in _NEUTRAL_NON_VECTOR_TOP_KEYS or tk in known_top_names:
            continue
        top_v = out.get(tk)
        if top_v is None:
            continue
        if tk in canon_vectors or _looks_like_top_level_vector_field(top_v, n_orig):
            ser = _serialize_vector_array(top_v, n_orig, tk, allow_scalar=True)
            out[tk] = ser
            canon_vectors.setdefault(tk, [list(r) for r in ser])
    if canon_vectors:
        out["vectors"] = canon_vectors
        if "forces" in canon_vectors and out.get("forces") is None:
            out["forces"] = [list(r) for r in canon_vectors["forces"]]
        if "magmoms" in canon_vectors and out.get("magmoms") is None:
            out["magmoms"] = [list(r) for r in canon_vectors["magmoms"]]

    det = float(np.linalg.det(cell_mat)) if has_cell else 0.0
    if wrap and has_cell and any(pbc_flags) and abs(det) > 1e-12 and len(pos_arr) > 0:
        rel = pos_arr - origin_arr
        frac = np.linalg.solve(cell_mat.T, rel.T).T
        for axis in range(3):
            if pbc_flags[axis]:
                frac[:, axis] = np.mod(frac[:, axis], 1.0)
        pos_arr = origin_arr + frac @ cell_mat

    if (rx, ry, rz) != (1, 1, 1):
        if not has_cell or abs(det) <= 1e-12:
            if strict_nonperiodic_replicate:
                raise ValueError("Cannot replicate a non-periodic structure without a 3D cell.")
        else:
            orig_cell_mat = cell_mat.copy()
            shifts = [
                ix * cell_mat[0] + iy * cell_mat[1] + iz * cell_mat[2]
                for ix in range(rx)
                for iy in range(ry)
                for iz in range(rz)
            ]
            rep_symbols: list[str] = []
            rep_pos_blocks: list[np.ndarray] = []
            for sh in shifts:
                rep_symbols.extend(symbols)
                if len(pos_arr) > 0:
                    rep_pos_blocks.append(pos_arr + sh)
            symbols = rep_symbols
            pos_arr = np.vstack(rep_pos_blocks) if rep_pos_blocks else pos_arr
            cell_mat = np.array([cell_mat[0] * rx, cell_mat[1] * ry, cell_mat[2] * rz], dtype=float)
            rep_factor = rx * ry * rz
            rep_top_keys = [
                "alphas",
                "radius_scales",
                "colors",
                "site_labels",
                "forces",
                "magmoms",
                "momenta",
                "displacement",
                "initial_magmoms",
            ]
            for vk in canon_vectors.keys():
                if vk not in rep_top_keys and vk not in _NEUTRAL_NON_VECTOR_TOP_KEYS:
                    rep_top_keys.append(vk)
            for list_key in rep_top_keys:
                raw_list = out.get(list_key)
                if isinstance(raw_list, list) and len(raw_list) == n_orig:
                    out[list_key] = [list(x) if isinstance(x, list) else x for x in (raw_list * rep_factor)]
            for map_key in ("atom_colors", "atom_materials", "atom_styles"):
                raw_map = out.get(map_key)
                if isinstance(raw_map, (list, tuple)) and len(raw_map) == n_orig:
                    out[map_key] = [
                        copy.deepcopy(x) if isinstance(x, (list, dict)) else x
                        for x in (list(raw_map) * rep_factor)
                    ]
                elif isinstance(raw_map, dict):
                    remapped_map: dict[str, Any] = {}
                    for rep_i in range(rep_factor):
                        base_off = rep_i * n_orig
                        for k_idx, val in raw_map.items():
                            try:
                                oi = int(k_idx)
                            except (TypeError, ValueError):
                                continue
                            if 0 <= oi < n_orig:
                                remapped_map[str(base_off + oi)] = copy.deepcopy(val)
                    out[map_key] = remapped_map
            if canon_vectors:
                out["vectors"] = {
                    vk: [list(row) for row in (v_rows * rep_factor)]
                    for vk, v_rows in canon_vectors.items()
                }
                if "forces" in out["vectors"]:
                    out["forces"] = [list(r) for r in out["vectors"]["forces"]]
                if "magmoms" in out["vectors"]:
                    out["magmoms"] = [list(r) for r in out["vectors"]["magmoms"]]
            if isinstance(out.get("isosurfaces"), list) and out["isosurfaces"]:
                out["isosurfaces"] = tile_isosurface_meshes(out["isosurfaces"], orig_cell_mat, (rx, ry, rz))
            if isinstance(out.get("volumetric"), dict):
                vol_m = dict(out["volumetric"])
                vol_m["replicated"] = [rx, ry, rz]
                out["volumetric"] = vol_m

    out["symbols"] = symbols
    out["positions"] = [[float(x), float(y), float(z)] for x, y, z in pos_arr]
    out["cell"] = [[float(x), float(y), float(z)] for x, y, z in cell_mat]
    out["pbc"] = pbc_flags
    out["has_cell"] = has_cell
    out["origin"] = [float(origin_arr[0]), float(origin_arr[1]), float(origin_arr[2])]
    if crop_z is not None:
        out = slice_neutral_dict(out, crop_z=crop_z)
    return out


_VOLUMETRIC_EXPLICIT_FMTS = frozenset({"cube", "cub", "chgcar", "chg", "aeccar", "locpot", "elfcar", "parchg"})


def _is_volumetric_input(input_path: Path, fmt: str | None = None) -> bool:
    if fmt is not None and str(fmt).strip().lower() in _VOLUMETRIC_EXPLICIT_FMTS:
        return True
    if fmt is None or str(fmt).strip().lower() == "auto":
        return is_volumetric_file(input_path)
    return False


def volumetric_grid_to_neutral_dict(
    grid,
    *,
    source: str = "",
    replicate: tuple[int, int, int] = (1, 1, 1),
    wrap: bool = True,
    crop_z: tuple[float, float] | None = None,
    iso_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a ``VolumetricGrid`` into a neutral JSON v1.0 dict (without raw 3D grid data)."""
    has_cell = bool(abs(float(np.linalg.det(grid.cell))) > 1e-12)
    pbc_flags = [bool(p) for p in grid.pbc]
    channel = str(iso_spec.get("source") or "").strip() if isinstance(iso_spec, dict) else ""
    norm_vol = iso_spec.get("normalize_volume") if isinstance(iso_spec, dict) else None
    payload: dict[str, Any] = {
        "schema_version": 1,
        "source": source or grid.source_path,
        "symbols": list(grid.symbols),
        "positions": [[float(x), float(y), float(z)] for x, y, z in grid.positions],
        "cell": [[float(x), float(y), float(z)] for x, y, z in grid.cell],
        "pbc": pbc_flags,
        "has_cell": has_cell,
        "origin": [float(x) for x in grid.origin],
        "volumetric": grid.to_summary_dict(channel=channel or None, normalize_volume=norm_vol),
    }
    if isinstance(iso_spec, dict) and bool(iso_spec.get("enabled", True)):
        raw_meshes = extract_isosurfaces_from_grid(grid, iso_spec)
        payload["isosurfaces"] = [encode_isosurface_mesh_payload(m) for m in raw_meshes]
    return transform_neutral_dict(
        payload,
        replicate=replicate,
        wrap=wrap,
        strict_nonperiodic_replicate=True,
        crop_z=crop_z,
    )


def attach_volumetric_isosurface_to_payload(
    payload: dict[str, Any],
    *,
    grid=None,
    iso_path: Path | str | None = None,
    iso_spec: dict[str, Any] | list[dict[str, Any]] | None = None,
    replicate: tuple[int, int, int] = (1, 1, 1),
    crop_z: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Extract and attach compact isosurface meshes (and metadata) onto a neutral structure dict."""
    out = dict(payload)
    specs: list[dict[str, Any]]
    if isinstance(iso_spec, list):
        specs = [dict(s) for s in iso_spec if isinstance(s, dict)]
    elif isinstance(iso_spec, dict):
        specs = [dict(iso_spec)]
    else:
        specs = [{}]

    active_grid = grid
    encoded_meshes: list[dict[str, Any]] = []
    first_meta: dict[str, Any] | None = None
    grid_cache: dict[tuple[str, str, bool | None], Any] = {}

    for sp_idx, sp in enumerate(specs):
        if not bool(sp.get("enabled", True)):
            continue
        sp_file = str(sp.get("file") or "").strip()
        target_path = Path(iso_path).expanduser() if iso_path else (Path(sp_file).expanduser() if sp_file else None)
        sp_fmt = str(sp.get("format") or "auto").strip().lower()
        sp_norm = sp.get("normalize_volume")
        cur_grid = active_grid
        if target_path is not None:
            ck = (str(target_path), sp_fmt, sp_norm if sp_norm is None else bool(sp_norm))
            cur_grid = grid_cache.get(ck)
            if cur_grid is None:
                cur_grid = load_volumetric_grid(target_path, fmt=sp_fmt, normalize_volume=sp_norm)
                grid_cache[ck] = cur_grid
        if cur_grid is None:
            continue
        if first_meta is None:
            ch = str(sp.get("source") or "").strip() or None
            first_meta = cur_grid.to_summary_dict(channel=ch, normalize_volume=sp_norm)
        for m in extract_isosurfaces_from_grid(cur_grid, sp):
            m_tagged = dict(m)
            m_tagged["spec_index"] = sp_idx
            encoded_meshes.append(encode_isosurface_mesh_payload(m_tagged))

    if first_meta is not None:
        out["volumetric"] = first_meta
    if encoded_meshes:
        rx, ry, rz = (int(replicate[0]), int(replicate[1]), int(replicate[2]))
        if (rx, ry, rz) != (1, 1, 1) and bool(out.get("has_cell", False)):
            cell_mat = np.asarray(out.get("cell", [[0.0] * 3] * 3), dtype=np.float64).reshape((3, 3))
            base_cell = np.array([cell_mat[0] / rx, cell_mat[1] / ry, cell_mat[2] / rz], dtype=np.float64)
            encoded_meshes = tile_isosurface_meshes(encoded_meshes, base_cell, (rx, ry, rz))
        out["isosurfaces"] = encoded_meshes
        if crop_z is not None:
            out = slice_neutral_dict(out, crop_z=crop_z)
    elif iso_spec is not None and all(not bool(s.get("enabled", True)) for s in specs):
        out["isosurfaces"] = []
    return out


def read_structure_frames(
    input_path: Path,
    fmt: str | None = None,
    type_map: str | list[str] | None = None,
    lammps_style: str | None = None,
    replicate: tuple[int, int, int] = (1, 1, 1),
    wrap: bool = True,
) -> list[dict[str, Any]]:
    """Read single or multi-frame trajectory files into a list of neutral structure dicts."""
    if input_path.suffix.lower() == ".json" and fmt is None:
        data = json.loads(input_path.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [data]
        return [
            transform_neutral_dict(
                dict(item),
                replicate=replicate,
                wrap=wrap,
                strict_nonperiodic_replicate=False,
            )
            for item in items
        ]

    if _is_volumetric_input(input_path, fmt):
        vfmt = infer_volumetric_format(input_path, fmt=fmt)
        grid = load_volumetric_grid(input_path, fmt=vfmt)
        eff_rep = replicate if abs(float(np.linalg.det(grid.cell))) > 1e-12 else (1, 1, 1)
        return [volumetric_grid_to_neutral_dict(grid, source=str(input_path), replicate=eff_rep, wrap=wrap)]

    frames = read_structure(
        input_path=input_path,
        fmt=fmt,
        type_map=type_map,
        lammps_style=lammps_style,
        index=":",
    )
    atoms_list = frames if isinstance(frames, list) else [frames]
    out: list[dict[str, Any]] = []
    for atoms in atoms_list:
        eff_rep = replicate if atoms.cell.rank == 3 else (1, 1, 1)
        out.append(atoms_to_neutral_dict(atoms, source=str(input_path), replicate=eff_rep, wrap=wrap))
    return out


def convert_file(
    input_path: Path,
    output_json: Path,
    fmt: str | None = None,
    type_map: str | list[str] | None = None,
    lammps_style: str | None = None,
    replicate: tuple[int, int, int] = (1, 1, 1),
    wrap: bool = True,
    index: int | str = -1,
) -> dict[str, Any]:
    """Read structure file via ASE (or volumetric grid / neutral JSON) and write neutral JSON to ``output_json``."""
    if input_path.suffix.lower() == ".json" and fmt is None:
        data = json.loads(input_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            if not data:
                raise ValueError(f"Empty structure list in JSON file: {input_path}")
            idx_i = int(index) if isinstance(index, int) or str(index).lstrip("-").isdigit() else -1
            raw_frame = dict(data[idx_i])
        else:
            raw_frame = dict(data)
        payload = transform_neutral_dict(
            raw_frame,
            replicate=replicate,
            wrap=wrap,
            strict_nonperiodic_replicate=True,
        )
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    if _is_volumetric_input(input_path, fmt):
        vfmt = infer_volumetric_format(input_path, fmt=fmt)
        grid = load_volumetric_grid(input_path, fmt=vfmt)
        payload = volumetric_grid_to_neutral_dict(grid, source=str(input_path), replicate=replicate, wrap=wrap)
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    atoms = read_structure(
        input_path=input_path,
        fmt=fmt,
        type_map=type_map,
        lammps_style=lammps_style,
        index=index,
    )
    payload = atoms_to_neutral_dict(
        atoms,
        source=str(input_path),
        replicate=replicate,
        wrap=wrap,
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert atomic structure files to neutral JSON.")
    parser.add_argument("input", type=Path, help="Input structure file (POSCAR, CIF, XYZ, LAMMPS data, ...)")
    parser.add_argument("-o", "--out", type=Path, required=True, help="Output neutral JSON path")
    parser.add_argument("--format", dest="fmt", default=None, help="Explicit ASE format override")
    parser.add_argument("--type-map", default=None, help="LAMMPS type map, e.g. '1:Al,2:C,3:H' or 'Al,C,H'")
    parser.add_argument("--lammps-style", default=None, help="LAMMPS atom_style override (atomic, molecular, full)")
    parser.add_argument("--replicate", nargs=3, type=int, default=[1, 1, 1], metavar=("NX", "NY", "NZ"))
    parser.add_argument("--no-wrap", action="store_true", help="Disable wrapping atoms into the unit cell")
    parser.add_argument("--index", default="-1", help="ASE frame index (default: -1)")
    args = parser.parse_args(argv)

    idx: int | str = int(args.index) if args.index.lstrip("-").isdigit() else args.index
    convert_file(
        input_path=args.input,
        output_json=args.out,
        fmt=args.fmt,
        type_map=args.type_map,
        lammps_style=args.lammps_style,
        replicate=tuple(args.replicate),
        wrap=not args.no_wrap,
        index=idx,
    )


if __name__ == "__main__":
    main()
