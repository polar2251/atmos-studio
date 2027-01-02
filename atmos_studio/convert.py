"""Convert ASE-supported atomic structure files into neutral JSON for Blender."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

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
from atmos_studio.core.energy_labels import (
    DETACHED_KEY,
    detach_labels,
    drop_labels,
    repeats_periodic_axes_only,
    scale_total_energy,
)
from atmos_studio.core.pbc import complete_open_axes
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
    "uids",
    "image_shifts",
    "next_uid",
    "fixed_axes",
    "scalars",
    "named_selections",
    "color_by",
    "color_by_colors",
    "legend_labels",
    "sliced_atoms",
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
    "mol",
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
    except (ValueError, TypeError):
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


# ---- Atom identity (uids / image_shifts) and per-atom scalar columns ----

# Standard scalar columns: (name, candidate ``atoms.arrays`` keys, calculator result keys)
_STANDARD_SCALAR_SOURCES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("id", ("id",), ()),
    ("type", ("type",), ()),
    ("mol_id", ("mol", "mol-id", "mol_id"), ()),
    ("tags", ("tags",), ()),
    ("charge", ("charges", "charge", "q"), ("charges",)),
    ("energy", ("energies", "energy", "c_pe", "pe", "local_energy"), ("energies",)),
    ("mass", ("masses",), ()),
)
_SCALAR_SKIP_ARRAY_KEYS: frozenset[str] = frozenset({
    "numbers",
    "positions",
    "spacegroup_kinds",
    "color",
    "colors",
    "site_label",
    "site_labels",
    "label",
    "mmcharges",
    "initial_charges",
    "magmoms",
    "initial_magmoms",
})


def _numeric_column(raw: Any, n_atoms: int) -> list[int | float | None] | None:
    """Return a JSON-safe per-atom 1D numeric column (ints stay ints, non-finite -> ``None``) or ``None``."""
    if raw is None:
        return None
    try:
        arr = np.asarray(raw)
    except (ValueError, TypeError):
        return None
    if arr.shape != (n_atoms,) or arr.dtype == np.bool_ or arr.dtype.kind not in ("i", "u", "f"):
        return None
    if arr.dtype.kind in ("i", "u"):
        return [int(v) for v in arr.tolist()]
    return [float(v) if math.isfinite(v) else None for v in arr.astype(np.float64).tolist()]


def ase_atom_uids(atoms) -> list[int]:
    """Stable atom ids: unique positive integer ``atoms.arrays["id"]`` (LAMMPS) when valid, else ``0..N-1``."""
    n = len(atoms)
    raw = atoms.arrays.get("id")
    if raw is not None and n > 0:
        arr = np.asarray(raw)
        if arr.shape == (n,) and arr.dtype != np.bool_ and arr.dtype.kind in ("i", "u", "f"):
            vals = arr.astype(np.float64)
            if (
                np.all(np.isfinite(vals))
                and np.all(vals == np.round(vals))
                and np.all(vals > 0)
                and len(np.unique(vals)) == n
            ):
                return [int(v) for v in vals.tolist()]
    return list(range(n))


def fixed_axes_from_atoms(atoms) -> list[list[bool]] | None:
    """Per-atom ``[fa, fb, fc]`` constraint flags (``True`` = frozen) of ``atoms``; ``None`` when nothing is fixed.

    ``FixAtoms`` gives ``[True, True, True]``; ``FixScaled`` (how ASE reads partial VASP ``Selective
    dynamics`` flags, which refer to the lattice vectors a/b/c) and ``FixCartesian`` give their mask.
    A ``FixCartesian`` mask is taken as is, which matches the lattice axes only for axis-aligned cells.
    """
    from ase.constraints import FixAtoms, FixCartesian, FixScaled

    n = len(atoms)
    mask = np.zeros((n, 3), dtype=bool)
    for constraint in atoms.constraints:
        if not isinstance(constraint, (FixAtoms, FixScaled, FixCartesian)):
            continue
        raw = getattr(constraint, "index", None)
        if raw is None:
            raw = getattr(constraint, "a", None)  # FixScaled in ASE < 3.23
        if raw is None:
            continue
        idx = np.atleast_1d(np.asarray(raw))
        if idx.dtype == np.bool_:
            idx = np.flatnonzero(idx)
        idx = idx.astype(np.int64)
        if isinstance(constraint, FixAtoms):
            mask[idx] = True
        else:
            mask[idx] |= np.asarray(getattr(constraint, "mask", (True, True, True)), dtype=bool).reshape(3)
    if not mask.any():
        return None
    return [[bool(v) for v in row] for row in mask.tolist()]


def fixed_axes_constraints(fixed_axes, cell=None) -> list:
    """ASE constraints for per-atom ``[fa, fb, fc]`` flags (``True`` = frozen).

    Fully fixed atoms become one ``FixAtoms``; partial masks become ``FixScaled`` (lattice axes, the
    VASP ``Selective dynamics`` convention) grouped by mask, or ``FixCartesian`` when ``cell`` is ``None``.
    """
    from ase.constraints import FixAtoms, FixCartesian, FixScaled

    rows = np.asarray(fixed_axes, dtype=bool).reshape(-1, 3)
    constraints: list = []
    full = np.flatnonzero(rows.all(axis=1))
    if len(full):
        constraints.append(FixAtoms(indices=[int(i) for i in full]))
    groups: dict[tuple[bool, bool, bool], list[int]] = {}
    for i in np.flatnonzero(rows.any(axis=1) & ~rows.all(axis=1)):
        key = (bool(rows[i, 0]), bool(rows[i, 1]), bool(rows[i, 2]))
        groups.setdefault(key, []).append(int(i))
    for key, idx in groups.items():
        if cell is None:
            constraints.append(FixCartesian(idx, mask=list(key)))
        else:
            try:
                constraints.append(FixScaled(a=idx, mask=list(key), cell=cell))
            except (TypeError, ValueError):
                # ASE 3.22 accepts only scalar atom indices in FixScaled
                for i in idx:
                    constraints.append(FixScaled(a=int(i), mask=list(key), cell=cell))
    return constraints


def _fixed_axes_rows(raw: Any, n_atoms: int) -> list[list[bool]] | None:
    """Validated ``fixed_axes`` rows for the first ``n_atoms`` atoms (``None`` when absent or malformed)."""
    if not isinstance(raw, (list, tuple)) or len(raw) < n_atoms or n_atoms <= 0:
        return None
    rows: list[list[bool]] = []
    for row in list(raw)[:n_atoms]:
        if not isinstance(row, (list, tuple)) or len(row) != 3 or not all(isinstance(v, (bool, np.bool_)) for v in row):
            return None
        rows.append([bool(v) for v in row])
    return rows


def _extract_scalars_before_repeat(atoms) -> dict[str, list[int | float | None]]:
    """Collect per-atom scalar columns (``type``, ``mol_id``, ``charge``, ``energy``, signed 1D ``magmom``, ...)."""
    n = len(atoms)
    if n <= 0:
        return {}
    calc = getattr(atoms, "_calc", None)
    calc_results = getattr(calc, "results", {}) if calc is not None else {}
    if not isinstance(calc_results, dict):
        calc_results = {}

    scalars: dict[str, list[int | float | None]] = {}
    consumed: set[str] = set()
    for name, array_keys, calc_keys in _STANDARD_SCALAR_SOURCES:
        for ak in array_keys:
            if ak in atoms.arrays:
                consumed.add(ak)
                col = _numeric_column(atoms.arrays[ak], n)
                if col is not None and name not in scalars:
                    scalars[name] = col
        if name not in scalars:
            for ck in calc_keys:
                col = _numeric_column(calc_results.get(ck), n)
                if col is not None:
                    scalars[name] = col
                    break
    if "tags" in scalars and not any(v for v in scalars["tags"]):
        del scalars["tags"]
    if "charge" not in scalars:
        col_q = _numeric_column(atoms.arrays.get("initial_charges"), n)
        if col_q is not None and any(v for v in col_q):
            scalars["charge"] = col_q

    # Signed collinear magnetic moment (3D moments live only in ``vectors["magmoms"]``)
    for mag_src in (atoms.arrays.get("magmoms"), calc_results.get("magmoms"), atoms.arrays.get("initial_magmoms")):
        if mag_src is not None:
            col_m = _numeric_column(mag_src, n)
            if col_m is not None:
                scalars["magmom"] = col_m
            break

    for key, raw in atoms.arrays.items():
        k = str(key)
        if k.startswith("_") or k in consumed or k in _SCALAR_SKIP_ARRAY_KEYS or k in scalars:
            continue
        col_x = _numeric_column(raw, n)
        if col_x is not None:
            scalars[k] = col_x
    return scalars


def structure_uids(payload: dict[str, Any]) -> list[int]:
    """Per-atom stable ids of a neutral dict (``0..N-1`` when absent or malformed)."""
    n = len(payload.get("symbols", []) or [])
    raw = payload.get("uids")
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) == n:
        try:
            return [int(u) for u in raw]
        except (TypeError, ValueError):
            pass
    return list(range(n))


def structure_image_shifts(payload: dict[str, Any]) -> list[tuple[int, int, int]]:
    """Per-atom integer lattice shift of each periodic copy (``(0, 0, 0)`` for home atoms)."""
    n = len(payload.get("symbols", []) or [])
    raw = payload.get("image_shifts")
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) == n:
        try:
            return [(int(s[0]), int(s[1]), int(s[2])) for s in raw]
        except (TypeError, ValueError, IndexError):
            pass
    return [(0, 0, 0)] * n


def _structure_scalars(payload: dict[str, Any], n_atoms: int) -> dict[str, list[Any]]:
    raw = payload.get("scalars")
    if not isinstance(raw, dict):
        return {}
    return {
        str(k): list(v)
        for k, v in raw.items()
        if isinstance(v, (list, tuple, np.ndarray)) and len(v) == n_atoms
    }


def _remap_named_selections(raw: Any, n_old: int, source_index: Sequence[int]) -> dict[str, list[int]] | None:
    """Carry ``named_selections`` onto a new atom list where new atom ``j`` copies old atom ``source_index[j]``.

    Every periodic copy of a selected atom stays selected. Returns ``None`` when ``raw`` holds no groups.
    """
    if not isinstance(raw, dict) or not raw:
        return None
    out: dict[str, list[int]] = {}
    for name, idx in raw.items():
        if not isinstance(idx, (list, tuple, np.ndarray)):
            continue
        members = {int(i) for i in idx if 0 <= int(i) < n_old}
        out[str(name)] = [j for j, src in enumerate(source_index) if int(src) in members]
    return out or None


def _atom_keys(payload: dict[str, Any]) -> list[tuple[int, tuple[int, int, int]]]:
    return list(zip(structure_uids(payload), structure_image_shifts(payload)))


def uid_index_mapper(old_payload: dict[str, Any], new_payload: dict[str, Any]) -> Callable[[int], int | None]:
    """Return ``f(old_index) -> new_index | None`` matching atoms by ``(uid, image_shift)``.

    An old atom maps to the same periodic copy when it still exists, else to the home copy
    ``(uid, (0, 0, 0))``, else to the lowest-index copy of its uid; ``None`` if the uid is gone.
    """
    old_keys = _atom_keys(old_payload)
    new_index: dict[tuple[int, tuple[int, int, int]], int] = {}
    first_copy: dict[int, int] = {}
    for j, key in enumerate(_atom_keys(new_payload)):
        new_index.setdefault(key, j)
        first_copy.setdefault(key[0], j)

    def _map(old_i: int) -> int | None:
        i = int(old_i)
        if not (0 <= i < len(old_keys)):
            return None
        uid, shift = old_keys[i]
        j = new_index.get((uid, shift))
        if j is None:
            j = new_index.get((uid, (0, 0, 0)))
        if j is None:
            j = first_copy.get(uid)
        return j

    return _map


def remap_indices_by_uid(
    old_payload: dict[str, Any],
    new_payload: dict[str, Any],
    indices: Sequence[int],
) -> list[int]:
    """Map atom indices of ``old_payload`` onto ``new_payload`` (see :func:`uid_index_mapper`).

    Atoms whose uid is gone are dropped; order is kept and duplicates removed.
    """
    mapper = uid_index_mapper(old_payload, new_payload)
    out: list[int] = []
    seen: set[int] = set()
    for raw_i in indices:
        j = mapper(int(raw_i))
        if j is not None and j not in seen:
            seen.add(j)
            out.append(j)
    return out


def remap_atom_values_by_uid(
    old_payload: dict[str, Any],
    new_payload: dict[str, Any],
    values: dict[int, Any],
) -> dict[int, Any]:
    """Carry per-atom visual values (color, material, style, ...) onto every displayed copy.

    A new atom takes the value of the same periodic copy if that copy was displayed before;
    a newly created copy inherits from the old home copy, else from the lowest-index old copy.
    """
    old_keys = _atom_keys(old_payload)
    old_index: dict[tuple[int, tuple[int, int, int]], int] = {}
    home_or_first: dict[int, int] = {}
    for i, key in enumerate(old_keys):
        old_index.setdefault(key, i)
        if key[1] == (0, 0, 0):
            home_or_first.setdefault(key[0], i)
    for i, key in enumerate(old_keys):
        home_or_first.setdefault(key[0], i)
    out: dict[int, Any] = {}
    for j, key in enumerate(_atom_keys(new_payload)):
        src = old_index.get(key)
        if src is None:
            src = home_or_first.get(key[0])
        if src is not None and src in values:
            out[j] = copy.deepcopy(values[src])
    return out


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
    # If ghost overlays exist and slicing removed every real atom, drop ghost overlays too so they never become real atoms.
    gs_raw = out.get("ghost_start_index")
    gs_old: int | None = None
    if gs_raw is not None:
        try:
            gs_cand = int(gs_raw)
        except (TypeError, ValueError):
            gs_cand = n
        if 0 < gs_cand < n:
            gs_old = gs_cand
            if not any(i < gs_old for i in keep_indices):
                keep_indices = []
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep_indices)}

    n_real = n if gs_old is None else gs_old
    if sum(1 for i in keep_indices if i < n_real) < n_real:
        detach_labels(out)

    base_uids = structure_uids(out)
    base_shifts = structure_image_shifts(out)
    base_scalars = _structure_scalars(out, n)
    out["symbols"] = [symbols[i] for i in keep_indices]
    out["positions"] = [pos[i] for i in keep_indices]
    out["uids"] = [base_uids[i] for i in keep_indices]
    out["image_shifts"] = [list(base_shifts[i]) for i in keep_indices]
    if base_scalars:
        out["scalars"] = {k: [col[i] for i in keep_indices] for k, col in base_scalars.items()}
    else:
        out.pop("scalars", None)
    sliced_groups = _remap_named_selections(out.get("named_selections"), n, keep_indices)
    if sliced_groups is not None:
        out["named_selections"] = sliced_groups
    else:
        out.pop("named_selections", None)
    if gs_raw is not None:
        n_real_kept = sum(1 for i in keep_indices if gs_old is not None and i < gs_old)
        if gs_old is not None and 0 < n_real_kept < len(keep_indices):
            out["ghost_start_index"] = n_real_kept
        else:
            out.pop("ghost_start_index", None)
    out.pop("color_by_colors", None)
    out.pop("color_by", None)
    raw_vecs = out.get("vectors")
    slice_top_keys: list[str] = [
        "fixed_axes",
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
    if "fixed_axes" in out:
        rows = out.get("fixed_axes")
        if not isinstance(rows, (list, tuple)) or not any(
            isinstance(r, (list, tuple)) and any(bool(v) for v in r) for r in rows
        ):
            out.pop("fixed_axes", None)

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

    if "fixed_axes" in out:
        rows = out.get("fixed_axes")
        if not isinstance(rows, (list, tuple)) or not any(
            isinstance(r, (list, tuple)) and any(bool(v) for v in r) for r in rows
        ):
            out.pop("fixed_axes", None)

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


def _read_lammps_data_origin(input_path: Path) -> list[float] | None:
    """Read ``(xlo, ylo, zlo)`` box origin directly from a LAMMPS data header."""
    try:
        with input_path.open("r", encoding="utf-8", errors="replace") as fh:
            head_lines = list(itertools.islice(fh, 80))
    except OSError:
        return None
    bounds: dict[str, tuple[float, float]] = {}
    for ln in head_lines:
        s = ln.split("#", 1)[0].strip()
        if not s:
            continue
        toks = s.split()
        if len(toks) >= 4 and toks[2:4] in (["xlo", "xhi"], ["ylo", "yhi"], ["zlo", "zhi"]):
            try:
                bounds[toks[2]] = (float(toks[0]), float(toks[1]))
            except ValueError:
                return None
        elif toks[0].lower() in ("atoms", "masses", "bonds", "angles", "velocities"):
            break
    if not all(k in bounds for k in ("xlo", "ylo", "zlo")):
        return None
    xlo_eff, ylo_eff, zlo_eff = bounds["xlo"][0], bounds["ylo"][0], bounds["zlo"][0]
    if abs(xlo_eff) <= 1e-12 and abs(ylo_eff) <= 1e-12 and abs(zlo_eff) <= 1e-12:
        return None
    return [xlo_eff, ylo_eff, zlo_eff]


def _dump_has_elements(path: Path) -> bool:
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ITEM: ATOMS"):
                return "element" in line.split()
    return False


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
    _NON_LAMMPS_SUFFIXES = {".cif", ".xyz", ".extxyz", ".vasp", ".poscar", ".contcar", ".traj", ".pdb", ".cube", ".cub", ".json"}
    suf_low = input_path.suffix.lower()
    if inferred_fmt is None and (
        suf_low in {".data", ".lmp"}
        or (input_path.name.lower().startswith("data.") and suf_low not in _NON_LAMMPS_SUFFIXES)
    ):
        inferred_fmt = "lammps-data"
    if inferred_fmt is not None:
        read_kwargs["format"] = inferred_fmt
    if is_cif:
        read_kwargs["store_tags"] = True

    z_map = parse_type_map(type_map)
    if inferred_fmt == "lammps-data":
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
    if inferred_fmt == "lammps-data":
        lmp_orig = _read_lammps_data_origin(input_path)
        for item in (atoms if isinstance(atoms, list) else [atoms]):
            orig = lmp_orig
            if orig is None:
                try:
                    cd = np.asarray(item.get_celldisp(), dtype=np.float64).reshape(3)
                    if np.all(np.isfinite(cd)) and np.any(np.abs(cd) > 1e-12):
                        orig = [float(cd[0]), float(cd[1]), float(cd[2])]
                except (AttributeError, ValueError, TypeError):
                    orig = None
            if orig is not None:
                item.info["_atmos_origin"] = list(orig)
    if z_map and inferred_fmt != "lammps-data":
        from ase.io.formats import filetype

        # Dumps without an element column store the LAMMPS type as the atomic number. Anything else already holds
        # real elements, where a map such as 8:H would turn every oxygen (Z = 8) into hydrogen.
        real_fmt = inferred_fmt or filetype(str(input_path))
        if real_fmt.startswith("lammps") and not (real_fmt == "lammps-dump-text" and _dump_has_elements(input_path)):
            for item in (atoms if isinstance(atoms, list) else [atoms]):
                nums = item.get_atomic_numbers()
                item.set_atomic_numbers([z_map.get(int(z), int(z)) for z in nums])
        else:
            warnings.warn(f"Ignoring the LAMMPS type map: {input_path.name} already names its elements", UserWarning, stacklevel=2)
    return atoms


BoundaryRange3D = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


def normalize_boundary_spec(
    replicate: tuple[float, float, float] | Sequence[float] = (1, 1, 1),
    boundary: BoundaryRange3D | Sequence[float] | Sequence[Sequence[float]] | None = None,
) -> BoundaryRange3D:
    """Normalize ``replicate`` (int/float) or VESTA-style fractional ``boundary`` into ``((xmin, xmax), (ymin, ymax), (zmin, zmax))``."""
    if boundary is not None:
        raw = list(boundary)
        if len(raw) == 6 and not isinstance(raw[0], (list, tuple)):
            pairs = [
                (float(raw[0]), float(raw[1])),
                (float(raw[2]), float(raw[3])),
                (float(raw[4]), float(raw[5])),
            ]
        elif len(raw) == 3 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in raw):
            pairs = [(float(p[0]), float(p[1])) for p in raw]
        else:
            raise ValueError(f"Boundary must be 6 floats or 3 (min, max) pairs, got {boundary!r}")
        for ax, (lo, hi) in enumerate(pairs):
            if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
                raise ValueError(f"Boundary axis {ax} requires finite min < max, got ({lo}, {hi})")
        return (pairs[0], pairs[1], pairs[2])

    rep_vals = [float(x) for x in replicate]
    if len(rep_vals) != 3:
        raise ValueError(f"Replication counts must have 3 elements, got {replicate!r}")
    for rv in rep_vals:
        if not math.isfinite(rv) or rv <= 0.0:
            raise ValueError(f"Replication counts must be > 0, got {replicate!r}")
    return ((0.0, rep_vals[0]), (0.0, rep_vals[1]), (0.0, rep_vals[2]))


def is_identity_boundary(bounds: BoundaryRange3D) -> bool:
    """Return True when fractional boundary is the default unit cell ``[0, 1]^3``."""
    return all(abs(lo) <= 1e-9 and abs(hi - 1.0) <= 1e-9 for lo, hi in bounds)


def is_integer_supercell_boundary(bounds: BoundaryRange3D) -> tuple[int, int, int] | None:
    """Return ``(rx, ry, rz)`` if ``bounds`` is an exact ``[0, rx] x [0, ry] x [0, rz]`` integer supercell."""
    ints: list[int] = []
    for lo, hi in bounds:
        if abs(lo) > 1e-9 or hi < 1.0 - 1e-9 or abs(hi - round(hi)) > 1e-9:
            return None
        ints.append(int(round(hi)))
    return (ints[0], ints[1], ints[2])


def _wrap_fractional_coords(
    frac: np.ndarray,
    pbc_flags: Sequence[bool],
    eps: float = 1e-7,
) -> np.ndarray:
    """Wrap fractional coordinates into ``[0, 1)`` along periodic axes without IEEE-754 ``-1e-16 -> 1.0`` teleports."""
    out = np.array(frac, dtype=np.float64, copy=True)
    for axis in range(3):
        if axis < len(pbc_flags) and pbc_flags[axis]:
            col = np.mod(out[:, axis] + eps, 1.0) - eps
            col = np.where((col < 0.0) | (col >= 1.0 - eps), 0.0, col)
            out[:, axis] = col
    return out


def _unwrap_fractional_positions(
    symbols: Sequence[str],
    pos_arr: np.ndarray,
    cell_mat: np.ndarray,
    origin_arr: np.ndarray,
    pbc_flags: Sequence[bool],
    *,
    bond_scale: float = 1.22,
) -> np.ndarray:
    """Make PBC-split finite molecules and non-percolating slabs whole while keeping percolating crystal axes in ``[0, 1)``."""
    n = len(symbols)
    if n == 0 or len(pos_arr) == 0:
        return pos_arr
    det = float(np.linalg.det(cell_mat))
    if abs(det) <= 1e-12:
        return pos_arr

    active_pbc = [bool(pbc_flags[k]) if k < len(pbc_flags) else False for k in range(3)]
    if not any(active_pbc):
        # Volumetric/cube cells with 3D lattice but pbc=[F,F,F]: honor explicit unwrap along all 3 cell axes
        active_pbc = [True, True, True]

    from collections import deque
    from atmos_studio.elements import COVALENT_RADII

    rel = pos_arr - origin_arr
    frac_raw = np.linalg.solve(cell_mat.T, rel.T).T
    frac0 = _wrap_fractional_coords(frac_raw, active_pbc, eps=1e-7)
    pos0 = origin_arr + frac0 @ cell_mat

    r_cov = np.array([float(COVALENT_RADII.get(str(s), 1.45)) for s in symbols], dtype=np.float64)
    max_cut = min(3.4, float(bond_scale) * 2.0 * float(np.max(r_cov))) if n > 0 else 2.5

    # Build PBC covalent adjacency list: adj[u] = [(v, (sx, sy, sz)), ...] where pos0[v] + s @ cell is bonded to pos0[u]
    adj: list[list[tuple[int, tuple[int, int, int]]]] = [[] for _ in range(n)]
    axes_ranges = [(-1, 0, 1) if active_pbc[k] else (0,) for k in range(3)]
    half_shifts: list[tuple[int, int, int]] = []
    for sx in axes_ranges[0]:
        for sy in axes_ranges[1]:
            for sz in axes_ranges[2]:
                if (sx, sy, sz) > (0, 0, 0):
                    half_shifts.append((sx, sy, sz))

    used_kdtree = False
    if np.all(np.isfinite(pos0)):
        try:
            from scipy.spatial import cKDTree

            tree0 = cKDTree(pos0)
            # Intra-cell pairs (shift = (0, 0, 0))
            pairs0 = tree0.query_pairs(r=max_cut + 1e-6, output_type="ndarray")
            if len(pairs0) > 0:
                ia = pairs0[:, 0]
                ib = pairs0[:, 1]
                d_sq = np.sum((pos0[ib] - pos0[ia]) ** 2, axis=1)
                cut = bond_scale * (r_cov[ia] + r_cov[ib])
                ok = (d_sq > 0.0625) & (d_sq <= cut * cut)
                for u_i, v_i in zip(ia[ok].tolist(), ib[ok].tolist()):
                    adj[u_i].append((v_i, (0, 0, 0)))
                    adj[v_i].append((u_i, (0, 0, 0)))

            # Periodic image pairs across half-space shifts (exact for arbitrary triclinic cells)
            for sx, sy, sz in half_shifts:
                sh_vec = sx * cell_mat[0] + sy * cell_mat[1] + sz * cell_mat[2]
                tree_sh = cKDTree(pos0 + sh_vec)
                hits = tree0.query_ball_tree(tree_sh, r=max_cut + 1e-6)
                for u_i, nbrs in enumerate(hits):
                    if not nbrs:
                        continue
                    pu = pos0[u_i]
                    ru = r_cov[u_i]
                    for v_i in nbrs:
                        if v_i == u_i:
                            continue
                        dv = (pos0[v_i] + sh_vec) - pu
                        d2 = float(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2])
                        c_uv = bond_scale * (ru + r_cov[v_i])
                        if 0.0625 < d2 <= c_uv * c_uv:
                            adj[u_i].append((v_i, (sx, sy, sz)))
                            adj[v_i].append((u_i, (-sx, -sy, -sz)))
            used_kdtree = True
        except ImportError:
            used_kdtree = False

    if not used_kdtree and n <= 2000:
        for i in range(n):
            df = frac0[i + 1 :] - frac0[i]
            s_arr = np.zeros_like(df)
            for ax in range(3):
                if active_pbc[ax]:
                    s_arr[:, ax] = -np.round(df[:, ax])
            d_cart = (df + s_arr) @ cell_mat
            d2 = np.sum(d_cart * d_cart, axis=1)
            cut = bond_scale * (r_cov[i] + r_cov[i + 1 :])
            ok = np.where((d2 > 0.0625) & (d2 <= cut * cut))[0]
            for off in ok.tolist():
                j = i + 1 + off
                sh = (int(s_arr[off, 0]), int(s_arr[off, 1]), int(s_arr[off, 2]))
                adj[i].append((j, sh))
                adj[j].append((i, (-sh[0], -sh[1], -sh[2])))

    visited = np.zeros(n, dtype=bool)
    node_shift = np.zeros((n, 3), dtype=np.int64)
    frac_out = frac0.copy()

    for start in range(n):
        if visited[start]:
            continue
        comp: list[int] = [start]
        visited[start] = True
        q: deque[int] = deque([start])
        percolates = [False, False, False]
        while q:
            u = q.popleft()
            su0, su1, su2 = int(node_shift[u, 0]), int(node_shift[u, 1]), int(node_shift[u, 2])
            for v, (sx, sy, sz) in adj[u]:
                c0, c1, c2 = su0 + sx, su1 + sy, su2 + sz
                if not visited[v]:
                    visited[v] = True
                    node_shift[v, 0] = c0
                    node_shift[v, 1] = c1
                    node_shift[v, 2] = c2
                    comp.append(v)
                    q.append(v)
                else:
                    if c0 != int(node_shift[v, 0]):
                        percolates[0] = True
                    if c1 != int(node_shift[v, 1]):
                        percolates[1] = True
                    if c2 != int(node_shift[v, 2]):
                        percolates[2] = True

        if len(comp) > 1:
            comp_idx = np.asarray(comp, dtype=np.int64)
            for ax in range(3):
                if active_pbc[ax] and not percolates[ax]:
                    f_ax = frac0[comp_idx, ax] + node_shift[comp_idx, ax].astype(np.float64)
                    # Recenter component centroid back into primary cell [0, 1)
                    f_ax = f_ax - math.floor(float(np.mean(f_ax)))
                    frac_out[comp_idx, ax] = f_ax

    return origin_arr + frac_out @ cell_mat


def unwrap_trajectory_frames(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply frame-to-frame temporal PBC unwrapping so trajectory atoms never jump across box walls."""
    if len(frames) <= 1:
        return frames
    out: list[dict[str, Any]] = [dict(frames[0])]
    prev_pos = np.asarray(frames[0].get("positions", []), dtype=np.float64).reshape((-1, 3))
    prev_cell = np.asarray(frames[0].get("cell", [[0.0] * 3] * 3), dtype=np.float64).reshape((3, 3))
    prev_orig = np.asarray(frames[0].get("origin", [0.0, 0.0, 0.0]), dtype=np.float64).reshape((3,))
    prev_has_cell = bool(frames[0].get("has_cell", False)) and abs(float(np.linalg.det(prev_cell))) > 1e-12
    prev_frac = (
        np.linalg.solve(prev_cell.T, (prev_pos - prev_orig).T).T
        if (prev_has_cell and len(prev_pos) > 0)
        else None
    )

    for fr in frames[1:]:
        cur = dict(fr)
        cur_pos = np.asarray(cur.get("positions", []), dtype=np.float64).reshape((-1, 3))
        cur_cell = np.asarray(cur.get("cell", [[0.0] * 3] * 3), dtype=np.float64).reshape((3, 3))
        cur_orig = np.asarray(cur.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64).reshape((3,))
        cur_has_cell = bool(cur.get("has_cell", False)) and abs(float(np.linalg.det(cur_cell))) > 1e-12
        raw_pbc = cur.get("pbc", [cur_has_cell] * 3)
        pbc_flags = [bool(raw_pbc[k]) if k < len(raw_pbc) else cur_has_cell for k in range(3)]
        if cur_has_cell and not any(pbc_flags):
            pbc_flags = [True, True, True]

        if (
            prev_frac is not None
            and cur_has_cell
            and len(cur_pos) == len(prev_pos)
            and len(cur_pos) > 0
            and any(pbc_flags)
        ):
            cur_frac = np.linalg.solve(cur_cell.T, (cur_pos - cur_orig).T).T
            df = cur_frac - prev_frac
            for ax in range(3):
                if pbc_flags[ax]:
                    cur_frac[:, ax] -= np.round(df[:, ax])
            cur_pos = cur_orig + cur_frac @ cur_cell
            cur["positions"] = [[float(x), float(y), float(z)] for x, y, z in cur_pos]
            prev_frac = cur_frac
            prev_pos = cur_pos
        else:
            prev_pos = cur_pos
            prev_frac = (
                np.linalg.solve(cur_cell.T, (cur_pos - cur_orig).T).T
                if (cur_has_cell and len(cur_pos) > 0)
                else None
            )
        out.append(cur)
    return out


def _wrap_atoms_around_origin(
    atoms_obj: Any,
    pbc_flags: Sequence[bool],
    box_origin: np.ndarray,
    *,
    eps: float = 1e-7,
) -> None:
    if np.any(np.abs(box_origin) > 1e-12):
        atoms_obj.positions = atoms_obj.positions - box_origin
        atoms_obj.wrap(pbc=pbc_flags, eps=eps)
        atoms_obj.positions = atoms_obj.positions + box_origin
    else:
        atoms_obj.wrap(pbc=pbc_flags, eps=eps)


def atoms_to_neutral_dict(
    atoms,
    source: str = "",
    replicate: tuple[float, float, int | float] = (1, 1, 1),
    wrap: bool = True,
    vector_sources: list[str] | tuple[str, ...] | None = None,
    crop_z: tuple[float, float] | None = None,
    boundary: BoundaryRange3D | Sequence[float] | None = None,
    unwrap: bool = False,
) -> dict[str, Any]:
    """Convert an ``ase.Atoms`` instance to a neutral JSON-serializable dictionary."""
    bounds = normalize_boundary_spec(replicate=replicate, boundary=boundary)
    int_rep = is_integer_supercell_boundary(bounds)
    use_fractional_post = (int_rep is None) or bool(unwrap)

    base_site_labels = _extract_site_labels_before_repeat(atoms)
    base_colors = _extract_colors_before_repeat(atoms)
    base_vectors = _extract_vectors_before_repeat(atoms, vector_sources=vector_sources)
    base_uids = ase_atom_uids(atoms)
    base_scalars = _extract_scalars_before_repeat(atoms)
    base_fixed = fixed_axes_from_atoms(atoms)

    work = atoms.copy()
    work.set_constraint()  # constraints travel as ``fixed_axes``; replication and wrapping never see them
    full_cell = complete_open_axes(work.cell.array, work.pbc, work.positions)
    if full_cell is not None:
        work.set_cell(full_cell)
        missing = [ax for ax in range(3) if not np.any(atoms.cell.array[ax])]
        work.pbc = [bool(p) and ax not in missing for ax, p in enumerate(work.pbc)]
        warnings.warn(
            f"No {'/'.join('abc'[ax] for ax in missing)} lattice vector in the input: added an empty, non-periodic one "
            "so that the periodic axes are kept",
            UserWarning,
            stacklevel=2,
        )
    has_cell = bool(work.cell.rank == 3)
    pbc_flags = [bool(p) for p in work.pbc]
    raw_orig = atoms.info.get("_atmos_origin")
    if isinstance(raw_orig, (list, tuple, np.ndarray)) and len(raw_orig) == 3:
        box_origin = np.asarray(raw_orig, dtype=np.float64).reshape(3)
    else:
        box_origin = np.zeros(3, dtype=np.float64)
    if wrap and (not unwrap) and has_cell and any(pbc_flags):
        _wrap_atoms_around_origin(work, pbc_flags, box_origin)

    site_labels = list(base_site_labels) if base_site_labels is not None else None
    colors = list(base_colors) if base_colors is not None else None
    vectors = {k: [list(row) for row in rows] for k, rows in base_vectors.items()}
    uids = list(base_uids)
    image_shifts = [[0, 0, 0] for _ in range(len(base_uids))]
    scalars = {k: list(col) for k, col in base_scalars.items()}
    fixed = [list(row) for row in base_fixed] if base_fixed is not None else None
    if not use_fractional_post and int_rep is not None and int_rep != (1, 1, 1):
        rx, ry, rz = int_rep
        if not has_cell:
            raise ValueError("Cannot replicate a non-periodic structure without a 3D cell.")
        n_base = len(work)
        if n_base > 0:
            work.arrays["_ab_idx"] = np.arange(n_base, dtype=np.int64)
        work = work.repeat((rx, ry, rz))
        if wrap and any(pbc_flags):
            _wrap_atoms_around_origin(work, pbc_flags, box_origin)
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
            uids = [base_uids[int(k)] for k in idx_map]
            scalars = {sk: [col[int(k)] for k in idx_map] for sk, col in base_scalars.items()}
            if base_fixed is not None:
                fixed = [list(base_fixed[int(k)]) for k in idx_map]
            # ASE ``repeat`` stacks blocks in (ix, iy, iz) nested order, n_base atoms per block
            block_shifts = [[ix, iy, iz] for ix in range(rx) for iy in range(ry) for iz in range(rz)]
            image_shifts = [list(block_shifts[pos_i // n_base]) for pos_i in range(len(idx_map))]

    energy_ev: float | None = None
    for e_key in ("energy", "free_energy", "E", "dft_energy"):
        if e_key in atoms.info:
            try:
                energy_ev = float(atoms.info[e_key])
                break
            except (ValueError, TypeError):
                continue
    if energy_ev is None and getattr(atoms, "_calc", None) is not None:
        try:
            res = getattr(atoms._calc, "results", {})
            if isinstance(res, dict) and "energy" in res:
                energy_ev = float(res["energy"])
        except (AttributeError, ValueError, TypeError):
            energy_ev = None

    n_out = len(work)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "source": source,
        "symbols": work.get_chemical_symbols(),
        "positions": [[float(x), float(y), float(z)] for x, y, z in work.get_positions()],
        "cell": [[float(x), float(y), float(z)] for x, y, z in work.cell.array],
        "pbc": pbc_flags,
        "has_cell": has_cell,
        "origin": [float(box_origin[0]), float(box_origin[1]), float(box_origin[2])],
        "uids": uids,
        "image_shifts": image_shifts,
    }
    aligned_scalars = {sk: col for sk, col in scalars.items() if len(col) == n_out}
    if aligned_scalars:
        payload["scalars"] = aligned_scalars
    if fixed is not None and len(fixed) == n_out:
        payload["fixed_axes"] = fixed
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
    if int_rep is not None and not use_fractional_post:
        _label_replicas(payload, int_rep, pbc_flags)
    if use_fractional_post:
        payload = transform_neutral_dict(
            payload,
            boundary=bounds,
            wrap=False,
            unwrap=bool(unwrap),
            strict_nonperiodic_replicate=True,
            crop_z=crop_z,
        )
        return payload
    if crop_z is not None:
        payload = slice_neutral_dict(payload, crop_z=crop_z)
    return payload


def _label_replicas(payload: dict[str, Any], repeat: Sequence[int], pbc: Sequence[bool]) -> None:
    """Give a replicated structure the energy of its copies, or none when a non-periodic axis was repeated."""
    factor = int(repeat[0]) * int(repeat[1]) * int(repeat[2])
    if factor == 1:
        return
    if repeats_periodic_axes_only(np.diag([int(r) for r in repeat]), pbc):
        scale_total_energy(payload, factor)
    else:
        detach_labels(payload)


def transform_neutral_dict(
    payload: dict[str, Any],
    replicate: tuple[float, float, float] = (1, 1, 1),
    wrap: bool = True,
    strict_nonperiodic_replicate: bool = True,
    crop_z: tuple[float, float] | None = None,
    boundary: BoundaryRange3D | Sequence[float] | None = None,
    unwrap: bool = False,
) -> dict[str, Any]:
    """Apply axis-wise periodic wrapping and integer or VESTA-style fractional periodic replication."""
    bounds = normalize_boundary_spec(replicate=replicate, boundary=boundary)
    int_rep = is_integer_supercell_boundary(bounds)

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

    # Atom identity + scalar columns follow every replicated copy
    uids_out: list[int] = structure_uids(out)
    shifts_out: list[list[int]] = [list(s) for s in structure_image_shifts(out)]
    scalars_out: dict[str, list[Any]] = _structure_scalars(out, n_orig)

    det = float(np.linalg.det(cell_mat)) if has_cell else 0.0
    if unwrap and has_cell and abs(det) > 1e-12 and len(pos_arr) > 0:
        pos_arr = _unwrap_fractional_positions(symbols, pos_arr, cell_mat, origin_arr, pbc_flags)
    elif wrap and has_cell and any(pbc_flags) and abs(det) > 1e-12 and len(pos_arr) > 0:
        rel = pos_arr - origin_arr
        frac = np.linalg.solve(cell_mat.T, rel.T).T
        frac = _wrap_fractional_coords(frac, pbc_flags, eps=1e-7)
        pos_arr = origin_arr + frac @ cell_mat

    # source_index[j] = input atom copied into output atom j (None while the atom list is unchanged)
    source_index: list[int] | None = None
    if not is_identity_boundary(bounds):
        if not has_cell or abs(det) <= 1e-12:
            if strict_nonperiodic_replicate:
                raise ValueError("Cannot replicate a non-periodic structure without a 3D cell.")
        elif int_rep is not None:
            rx, ry, rz = int_rep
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
            _label_replicas(out, (rx, ry, rz), pbc_flags)
            if len(set(uids_out)) < len(uids_out):
                # Already-replicated input: rebase identity relative to incoming cell to avoid shift collisions
                uids_out = list(range(n_orig))
                shifts_out = [[0, 0, 0] for _ in range(n_orig)]
            base_shifts_t = [tuple(s) for s in shifts_out]
            uids_out = list(uids_out) * rep_factor
            shifts_out = [
                [ix + s[0], iy + s[1], iz + s[2]]
                for ix in range(rx)
                for iy in range(ry)
                for iz in range(rz)
                for s in base_shifts_t
            ]
            scalars_out = {sk: list(col) * rep_factor for sk, col in scalars_out.items()}
            source_index = list(range(n_orig)) * rep_factor
            rep_top_keys = [
                "fixed_axes",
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
        else:
            # VESTA-style fractional / shifted periodic boundary replication
            detach_labels(out)
            orig_cell_mat = cell_mat.copy()
            eps = 1e-6
            if len(pos_arr) > 0:
                frac0 = np.linalg.solve(orig_cell_mat.T, (pos_arr - origin_arr).T).T
                shift_axes: list[range] = []
                filter_axes: list[tuple[int, float, float] | None] = []
                for ax, (lo, hi) in enumerate(bounds):
                    is_ident = abs(lo) <= 1e-9 and abs(hi - 1.0) <= 1e-9
                    is_int_pos = abs(lo) <= 1e-9 and hi >= 1.0 - 1e-9 and abs(hi - round(hi)) <= 1e-9
                    if is_ident:
                        shift_axes.append(range(0, 1))
                        filter_axes.append(None)
                    elif is_int_pos:
                        shift_axes.append(range(0, int(round(hi))))
                        filter_axes.append(None)
                    else:
                        f_min = float(np.min(frac0[:, ax]))
                        f_max = float(np.max(frac0[:, ax]))
                        k_lo = int(math.floor(lo - eps - f_max))
                        k_hi = int(math.ceil(hi + eps - f_min))
                        shift_axes.append(range(k_lo, k_hi + 1))
                        filter_axes.append((ax, lo, hi))

                kept_idx_blocks: list[np.ndarray] = []
                kept_pos_blocks: list[np.ndarray] = []
                kept_block_shifts: list[tuple[int, int, int]] = []
                base_indices = np.arange(n_orig, dtype=np.int64)
                for ix in shift_axes[0]:
                    for iy in shift_axes[1]:
                        for iz in shift_axes[2]:
                            f_sh = frac0 + np.array([ix, iy, iz], dtype=float)
                            mask = np.ones(n_orig, dtype=bool)
                            for fspec in filter_axes:
                                if fspec is not None:
                                    ax, lo, hi = fspec
                                    mask &= (f_sh[:, ax] >= lo - eps) & (f_sh[:, ax] <= hi + eps)
                            if np.any(mask):
                                kept_idx_blocks.append(base_indices[mask])
                                kept_pos_blocks.append(origin_arr + f_sh[mask] @ orig_cell_mat)
                                kept_block_shifts.extend([(ix, iy, iz)] * int(np.count_nonzero(mask)))

                if kept_idx_blocks:
                    kept_idx = np.concatenate(kept_idx_blocks)
                    pos_arr = np.vstack(kept_pos_blocks)
                else:
                    kept_idx = np.zeros(0, dtype=np.int64)
                    pos_arr = np.zeros((0, 3), dtype=float)
                kept_list = [int(k) for k in kept_idx]
                symbols = [symbols[k] for k in kept_list]
            else:
                kept_list = []
                kept_block_shifts = []
            if len(set(uids_out)) < len(uids_out):
                uids_out = list(range(n_orig))
                shifts_out = [[0, 0, 0] for _ in range(n_orig)]
            uids_out = [uids_out[k] for k in kept_list]
            shifts_out = [
                [b[0] + shifts_out[k][0], b[1] + shifts_out[k][1], b[2] + shifts_out[k][2]]
                for k, b in zip(kept_list, kept_block_shifts)
            ]
            scalars_out = {sk: [col[k] for k in kept_list] for sk, col in scalars_out.items()}
            source_index = kept_list

            # VESTA convention: keep the unit cell wireframe unstretched, disable PBC on active axes
            # so distance measurements between periodic images stay true Euclidean distances.
            for ax, (lo, hi) in enumerate(bounds):
                if abs(lo) > 1e-9 or abs(hi - 1.0) > 1e-9:
                    pbc_flags[ax] = False

            rep_top_keys = [
                "fixed_axes",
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
                    out[list_key] = [
                        list(raw_list[k]) if isinstance(raw_list[k], list) else raw_list[k]
                        for k in kept_list
                    ]
            for map_key in ("atom_colors", "atom_materials", "atom_styles"):
                raw_map = out.get(map_key)
                if isinstance(raw_map, (list, tuple)) and len(raw_map) == n_orig:
                    out[map_key] = [
                        copy.deepcopy(raw_map[k]) if isinstance(raw_map[k], (list, dict)) else raw_map[k]
                        for k in kept_list
                    ]
                elif isinstance(raw_map, dict):
                    remapped_map = {}
                    norm_src: dict[int, Any] = {}
                    for k_idx, val in raw_map.items():
                        try:
                            oi = int(k_idx)
                        except (TypeError, ValueError):
                            continue
                        if 0 <= oi < n_orig:
                            norm_src[oi] = val
                    for new_i, oi in enumerate(kept_list):
                        if oi in norm_src:
                            remapped_map[str(new_i)] = copy.deepcopy(norm_src[oi])
                    out[map_key] = remapped_map
            if canon_vectors:
                out["vectors"] = {
                    vk: [list(v_rows[k]) for k in kept_list]
                    for vk, v_rows in canon_vectors.items()
                }
                if "forces" in out["vectors"]:
                    out["forces"] = [list(r) for r in out["vectors"]["forces"]]
                if "magmoms" in out["vectors"]:
                    out["magmoms"] = [list(r) for r in out["vectors"]["magmoms"]]
            if isinstance(out.get("isosurfaces"), list) and out["isosurfaces"]:
                out["isosurfaces"] = tile_isosurface_meshes(
                    out["isosurfaces"],
                    orig_cell_mat,
                    boundary=bounds,
                    origin=origin_arr,
                )
            if isinstance(out.get("volumetric"), dict):
                vol_m = dict(out["volumetric"])
                vol_m["boundary"] = [[lo, hi] for lo, hi in bounds]
                out["volumetric"] = vol_m

    out["symbols"] = symbols
    out["positions"] = [[float(x), float(y), float(z)] for x, y, z in pos_arr]
    out["cell"] = [[float(x), float(y), float(z)] for x, y, z in cell_mat]
    out["pbc"] = pbc_flags
    out["has_cell"] = has_cell
    out["origin"] = [float(origin_arr[0]), float(origin_arr[1]), float(origin_arr[2])]
    out["uids"] = uids_out
    out["image_shifts"] = shifts_out
    out.pop("color_by_colors", None)
    out.pop("color_by", None)
    if scalars_out:
        out["scalars"] = scalars_out
    else:
        out.pop("scalars", None)
    groups = _remap_named_selections(
        out.get("named_selections"), n_orig, source_index if source_index is not None else range(n_orig)
    )
    if groups is not None:
        out["named_selections"] = groups
    else:
        out.pop("named_selections", None)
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
    replicate: tuple[float, float, float] = (1, 1, 1),
    wrap: bool = True,
    crop_z: tuple[float, float] | None = None,
    iso_spec: dict[str, Any] | None = None,
    boundary: BoundaryRange3D | Sequence[float] | None = None,
    unwrap: bool = False,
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
        boundary=boundary,
        unwrap=unwrap,
    )


def attach_volumetric_isosurface_to_payload(
    payload: dict[str, Any],
    *,
    grid=None,
    iso_path: Path | str | None = None,
    iso_spec: dict[str, Any] | list[dict[str, Any]] | None = None,
    replicate: tuple[float, float, float] = (1, 1, 1),
    crop_z: tuple[float, float] | None = None,
    boundary: BoundaryRange3D | Sequence[float] | None = None,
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
        bounds = normalize_boundary_spec(replicate=replicate, boundary=boundary)
        if not is_identity_boundary(bounds) and bool(out.get("has_cell", False)):
            cell_mat = np.asarray(out.get("cell", [[0.0] * 3] * 3), dtype=np.float64).reshape((3, 3))
            int_rep = is_integer_supercell_boundary(bounds)
            if int_rep is not None:
                rx, ry, rz = int_rep
                base_cell = np.array([cell_mat[0] / rx, cell_mat[1] / ry, cell_mat[2] / rz], dtype=np.float64)
                encoded_meshes = tile_isosurface_meshes(encoded_meshes, base_cell, (rx, ry, rz))
            else:
                orig_vec = np.asarray(out.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64).reshape((3,))
                encoded_meshes = tile_isosurface_meshes(encoded_meshes, cell_mat, boundary=bounds, origin=orig_vec)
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
    replicate: tuple[float, float, float] = (1, 1, 1),
    wrap: bool = True,
    boundary: BoundaryRange3D | Sequence[float] | None = None,
    unwrap: bool = False,
) -> list[dict[str, Any]]:
    """Read single or multi-frame trajectory files into a list of neutral structure dicts."""
    if input_path.suffix.lower() == ".json" and fmt is None:
        data = json.loads(input_path.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else [data]
        res = [
            transform_neutral_dict(
                dict(item),
                replicate=replicate,
                wrap=wrap,
                strict_nonperiodic_replicate=False,
                boundary=boundary,
                unwrap=unwrap,
            )
            for item in items
        ]
        return unwrap_trajectory_frames(res) if unwrap and len(res) > 1 else res

    if _is_volumetric_input(input_path, fmt):
        vfmt = infer_volumetric_format(input_path, fmt=fmt)
        grid = load_volumetric_grid(input_path, fmt=vfmt)
        has_3d = abs(float(np.linalg.det(grid.cell))) > 1e-12
        eff_rep = replicate if has_3d else (1, 1, 1)
        eff_bnd = boundary if has_3d else None
        return [
            volumetric_grid_to_neutral_dict(
                grid,
                source=str(input_path),
                replicate=eff_rep,
                wrap=wrap,
                boundary=eff_bnd,
                unwrap=unwrap and has_3d,
            )
        ]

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
        has_3d = atoms.cell.rank == 3
        eff_rep = replicate if has_3d else (1, 1, 1)
        eff_bnd = boundary if has_3d else None
        out.append(
            atoms_to_neutral_dict(
                atoms,
                source=str(input_path),
                replicate=eff_rep,
                wrap=wrap,
                boundary=eff_bnd,
                unwrap=unwrap and has_3d,
            )
        )
    if unwrap and len(out) > 1:
        out = unwrap_trajectory_frames(out)
    return out


# ---- Structure export ----

# key -> (ASE writer format, default suffix, display label, requires a 3D cell)
STRUCTURE_EXPORT_FORMATS: dict[str, tuple[str, str, str, bool]] = {
    "poscar": ("vasp", ".vasp", "VASP POSCAR", True),
    "cif": ("cif", ".cif", "CIF", True),
    "extxyz": ("extxyz", ".extxyz", "Extended XYZ", False),
    "xyz": ("xyz", ".xyz", "XYZ", False),
    "lammps-data": ("lammps-data", ".data", "LAMMPS data", True),
}
EXPORT_SCOPES: tuple[str, ...] = ("source_frame", "unit", "displayed")


def infer_export_format(path: str | Path) -> str | None:
    """Infer a ``STRUCTURE_EXPORT_FORMATS`` key from an output filename (``None`` if unknown)."""
    p = Path(path)
    name = p.name.lower()
    suffix = p.suffix.lower()
    if suffix in (".vasp", ".poscar") or name.startswith(("poscar", "contcar")):
        return "poscar"
    if suffix == ".cif":
        return "cif"
    if suffix == ".extxyz":
        return "extxyz"
    if suffix == ".xyz":
        return "xyz"
    if suffix in (".data", ".lmp") or name.startswith("data."):
        return "lammps-data"
    return None


def default_lammps_specorder(atoms_or_symbols: Any) -> list[str]:
    """Deterministic LAMMPS type order: source ``type`` ids when present, else first appearance."""
    arrays = getattr(atoms_or_symbols, "arrays", None)
    if isinstance(arrays, dict) and "type" in arrays:
        by_type: dict[int, str] = {}
        for t, s in zip(arrays["type"], atoms_or_symbols.get_chemical_symbols()):
            by_type.setdefault(int(t), str(s))
        order = [by_type[t] for t in sorted(by_type)]
        if len(set(order)) == len(order):
            return order
    if hasattr(atoms_or_symbols, "get_chemical_symbols"):
        symbols = atoms_or_symbols.get_chemical_symbols()
    else:
        symbols = [str(s) for s in atoms_or_symbols]
    return list(dict.fromkeys(str(s) for s in symbols))


_ASE_RESERVED_ARRAYS: frozenset[str] = frozenset({
    "numbers",
    "positions",
    "momenta",
    "masses",
    "initial_magmoms",
    "initial_charges",
    "tags",
})


def neutral_dict_to_atoms(structure: dict[str, Any]):
    """Build ``ase.Atoms`` from a neutral structure dict (ghost overlay atoms are dropped).

    Carries ``forces`` / ``energy_ev`` as a single-point calculator (unless the structure is only part
    of the computed one, see ``core.energy_labels.DETACHED_KEY``), ``magmoms`` as initial
    magnetic moments (scalar when collinear along z, else 3-vectors) and ``fixed_axes`` as
    ``FixAtoms`` / ``FixScaled`` constraints (see :func:`fixed_axes_constraints`).
    """
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    if structure.get(DETACHED_KEY):
        structure = dict(structure)
        drop_labels(structure)
    symbols = [str(s) for s in structure.get("symbols", [])]
    n = len(symbols)
    gs_raw = structure.get("ghost_start_index")
    if gs_raw is not None and 0 < int(gs_raw) <= n:
        n = int(gs_raw)
    pos = np.asarray(structure.get("positions", []), dtype=np.float64).reshape(-1, 3)[:n]
    if pos.shape[0] != n:
        raise ValueError(f"Structure has {n} symbols but {pos.shape[0]} positions")
    has_cell = bool(structure.get("has_cell", True))
    cell = np.asarray(structure.get("cell", np.zeros((3, 3))), dtype=np.float64).reshape(3, 3)
    if has_cell and abs(float(np.linalg.det(cell))) > 1e-12:
        raw_pbc = structure.get("pbc", [True, True, True])
        pbc = [bool(p) for p in raw_pbc] if isinstance(raw_pbc, (list, tuple)) and len(raw_pbc) == 3 else [True] * 3
        atoms = Atoms(symbols=symbols[:n], positions=pos, cell=cell, pbc=pbc)
    else:
        atoms = Atoms(symbols=symbols[:n], positions=pos)
        open_pbc = structure.get("pbc")
        if isinstance(open_pbc, (list, tuple, np.ndarray)) and len(open_pbc) == 3:
            full_cell = complete_open_axes(cell, open_pbc, pos)
            if full_cell is not None:
                atoms.set_cell(full_cell)
                atoms.pbc = [bool(p) and bool(np.any(cell[ax])) for ax, p in enumerate(open_pbc)]

    raw_orig = structure.get("origin")
    if isinstance(raw_orig, (list, tuple, np.ndarray)) and len(raw_orig) == 3:
        try:
            orig_vec = [float(raw_orig[0]), float(raw_orig[1]), float(raw_orig[2])]
        except (TypeError, ValueError):
            orig_vec = None
        if orig_vec is not None and all(math.isfinite(v) for v in orig_vec) and any(abs(v) > 1e-12 for v in orig_vec):
            atoms.info["_atmos_origin"] = orig_vec

    def _rows3(key: str) -> np.ndarray | None:
        raw = structure.get(key)
        if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) < n or n == 0:
            return None
        rows: list[list[float]] = []
        for r in list(raw)[:n]:
            if r is None:
                rows.append([np.nan, np.nan, np.nan])
            elif isinstance(r, (list, tuple, np.ndarray)) and len(r) == 3:
                rows.append([np.nan if c is None else float(c) for c in r])
            else:
                return None
        return np.asarray(rows, dtype=np.float64)

    forces = _rows3("forces")
    if forces is not None and not np.all(np.isfinite(forces)):
        forces = None
    raw_mags = structure.get("magmoms")
    if isinstance(raw_mags, (list, tuple, np.ndarray)) and len(raw_mags) >= n and n > 0:
        mags3 = _rows3("magmoms")
        if mags3 is not None:
            mags3 = np.nan_to_num(mags3, nan=0.0)
            if np.allclose(mags3[:, :2], 0.0):
                atoms.set_initial_magnetic_moments(mags3[:, 2])
            else:
                atoms.set_initial_magnetic_moments(mags3)
        else:
            first_m = list(raw_mags)[:n]
            if all(m is None or isinstance(m, (int, float, np.number)) for m in first_m):
                mags1 = np.asarray([0.0 if m is None else float(m) for m in first_m], dtype=np.float64)
                atoms.set_initial_magnetic_moments(np.nan_to_num(mags1, nan=0.0))
    calc_kw: dict[str, Any] = {}
    full_n = len(structure.get("symbols", []) or [])
    for s_name, s_col in _structure_scalars(structure, full_n).items():
        col = s_col[:n]
        if n == 0:
            continue
        is_int_col = all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in col)
        vals = np.asarray([np.nan if v is None else float(v) for v in col], dtype=np.float64)
        if s_name == "magmom":
            if raw_mags is None:
                atoms.set_initial_magnetic_moments(np.nan_to_num(vals, nan=0.0))
            continue
        if s_name == "charge":
            atoms.set_initial_charges(np.nan_to_num(vals, nan=0.0))
        elif s_name == "mass":
            if np.all(np.isfinite(vals)) and np.all(vals > 0):
                atoms.set_masses(vals)
        elif s_name == "tags":
            if is_int_col:
                atoms.set_tags(vals.astype(np.int64))
        elif s_name == "energy":
            if np.all(np.isfinite(vals)):
                calc_kw["energies"] = vals
        elif s_name in ("id", "type", "mol_id"):
            if not is_int_col:
                continue
            ints = vals.astype(np.int64)
            if s_name == "id" and len(np.unique(ints)) != n:
                continue  # replicated copies share ids; never write duplicate atom ids
            atoms.arrays[s_name] = ints
        elif s_name not in atoms.arrays and s_name not in _ASE_RESERVED_ARRAYS:
            atoms.arrays[s_name] = vals.astype(np.int64) if is_int_col else vals

    fixed_rows = _fixed_axes_rows(structure.get("fixed_axes"), n)
    if fixed_rows is not None:
        constraints = fixed_axes_constraints(fixed_rows, cell=atoms.cell if atoms.cell.rank == 3 else None)
        if constraints:
            atoms.set_constraint(constraints)

    energy = structure.get("energy_ev")
    if forces is not None:
        calc_kw["forces"] = forces
    if isinstance(energy, (int, float)) and math.isfinite(float(energy)):
        calc_kw["energy"] = float(energy)
    if calc_kw:
        atoms.calc = SinglePointCalculator(atoms, **calc_kw)
    return atoms


def _source_supports_reread(source_path: Path | None, fmt: str | None = None) -> bool:
    if source_path is None or not source_path.is_file():
        return False
    if source_path.suffix.lower() == ".json" and fmt is None:
        return False
    return not _is_volumetric_input(source_path, fmt)


def export_structure_file(
    out_path: str | Path,
    structure: dict[str, Any] | None = None,
    *,
    source_path: str | Path | None = None,
    frame_index: int = -1,
    scope: str = "source_frame",
    fmt: str | None = None,
    direct: bool = True,
    specorder: Sequence[str] | None = None,
    type_map: str | list[str] | None = None,
    lammps_style: str | None = None,
) -> dict[str, Any]:
    """Write one structure frame to POSCAR / CIF / EXTXYZ / XYZ / LAMMPS data and return a compact summary.

    ``scope="source_frame"`` re-reads frame ``frame_index`` from ``source_path`` via ASE so constraints
    (``FixAtoms`` / Selective dynamics), forces, magmoms, ``info`` and full float precision survive; it
    falls back to ``structure`` when there is no re-readable source file (JSON, volumetric grid, in-memory).
    ``scope="unit"`` writes the unexpanded ``structure`` dict directly (never re-reading disk, so L1
    structure edits and ``fixed_axes`` are preserved).
    ``scope="displayed"`` writes ``structure`` as given (boundary/supercell and wrap/unwrap already applied).
    """
    import ase.io

    from atmos_studio.core.diagnostics import diagnose_structure

    out = Path(out_path).expanduser()
    fmt_key = str(fmt).strip().lower() if fmt else infer_export_format(out)
    if fmt_key in ("vasp", "contcar"):
        fmt_key = "poscar"
    if fmt_key in ("lammps", "lmp", "data"):
        fmt_key = "lammps-data"
    if fmt_key not in STRUCTURE_EXPORT_FORMATS:
        raise ValueError(
            f"Unsupported export format {fmt!r} for {out.name}; choose one of {', '.join(STRUCTURE_EXPORT_FORMATS)}"
        )
    ase_fmt, _suffix, label, needs_cell = STRUCTURE_EXPORT_FORMATS[fmt_key]
    scope_key = str(scope or "source_frame").strip().lower()
    if scope_key not in EXPORT_SCOPES:
        raise ValueError(f"Unknown export scope {scope!r}; expected one of {EXPORT_SCOPES}")

    src = Path(source_path).expanduser() if source_path else None
    if src is not None and src.exists() and out.exists():
        try:
            if out.resolve() == src.resolve():
                raise ValueError(f"Refusing to overwrite the source file {src.name}; choose another name")
        except OSError:
            pass
    notes: list[str] = []
    origin = "structure"
    atoms = None
    if scope_key == "source_frame" and _source_supports_reread(src):
        assert src is not None
        atoms = read_structure(src, type_map=type_map, lammps_style=lammps_style, index=int(frame_index))
        if isinstance(atoms, list):
            atoms = atoms[0]
        origin = "file"
    if atoms is None:
        if structure is None:
            raise ValueError("No structure to export: provide a source file or a loaded structure dict")
        if scope_key == "source_frame" and src is not None:
            notes.append("Source file not re-readable; exported the loaded structure instead")
        if structure.get(DETACHED_KEY):
            notes.append("Energy and forces left out: they belong to the full structure, not to the displayed part")
        atoms = neutral_dict_to_atoms(structure)

    n_atoms = len(atoms)
    if n_atoms == 0:
        raise ValueError("Refusing to export an empty structure")
    if needs_cell and atoms.cell.rank < 3:
        raise ValueError(f"{label} export requires a 3D periodic cell; use EXTXYZ or XYZ for molecules")

    write_kw: dict[str, Any] = {}
    spec_out: list[str] | None = None
    if fmt_key == "poscar":
        syms_pos = atoms.get_chemical_symbols()
        species_order = list(dict.fromkeys(syms_pos))
        grouped_idx = [i for sp in species_order for i, s in enumerate(syms_pos) if s == sp]
        if grouped_idx != list(range(n_atoms)):
            atoms = atoms[grouped_idx]
            notes.append(f"Grouped atoms by species ({', '.join(species_order)}) for VASP POTCAR compatibility")
        write_kw.update(direct=bool(direct), sort=False, vasp5=True)
    elif fmt_key == "lammps-data":
        present = list(dict.fromkeys(atoms.get_chemical_symbols()))
        if specorder:
            from ase.data import atomic_numbers

            spec_out = [str(s).strip() for s in specorder if str(s).strip()]
            bad = [s for s in spec_out if s not in atomic_numbers]
            if bad:
                raise ValueError(f"Unknown element(s) in LAMMPS specorder: {', '.join(bad)}")
            if len(set(spec_out)) != len(spec_out):
                raise ValueError(f"Duplicate element(s) in LAMMPS specorder: {spec_out}")
            missing = [s for s in present if s not in spec_out]
            if missing:
                raise ValueError(f"LAMMPS specorder is missing element(s) present in the structure: {', '.join(missing)}")
        else:
            spec_out = default_lammps_specorder(atoms)
        if "type" in atoms.arrays:
            # ASE writes arrays["type"] verbatim; keep it only when it is integral and agrees with species order
            raw_t = np.asarray(atoms.arrays["type"])
            keep_type = False
            if raw_t.dtype.kind in ("i", "u"):
                types_arr = raw_t.astype(np.int64)
                syms_l = atoms.get_chemical_symbols()
                keep_type = all(
                    1 <= t <= len(spec_out) and spec_out[t - 1] == s for t, s in zip(types_arr.tolist(), syms_l)
                )
            if not keep_type:
                del atoms.arrays["type"]
        if "mol_id" in atoms.arrays and "mol-id" not in atoms.arrays:
            atoms.arrays["mol-id"] = atoms.arrays.pop("mol_id")
        has_mol_id = "mol-id" in atoms.arrays and len(atoms.arrays["mol-id"]) == n_atoms
        raw_q = atoms.arrays.get("initial_charges")
        has_charge = raw_q is not None and len(raw_q) == n_atoms and bool(np.any(np.abs(np.asarray(raw_q, dtype=np.float64)) > 1e-12))
        if lammps_style in ("atomic", "charge", "full"):
            out_style = lammps_style
        elif has_mol_id:
            out_style = "full"
        elif has_charge:
            out_style = "charge"
        else:
            out_style = "atomic"
        write_kw.update(specorder=spec_out, masses=True, units="metal", atom_style=out_style)
        cell_arr = np.asarray(atoms.cell.array, dtype=np.float64)
        if abs(cell_arr[0, 1]) > 1e-8 or abs(cell_arr[0, 2]) > 1e-8 or abs(cell_arr[1, 2]) > 1e-8:
            notes.append("Cell is not lower-triangular; LAMMPS box and coordinates are rotated (a along x)")
        raw_lmp_orig = atoms.info.get("_atmos_origin")
        if isinstance(raw_lmp_orig, (list, tuple, np.ndarray)) and len(raw_lmp_orig) == 3:
            try:
                orig_shift = np.asarray(raw_lmp_orig, dtype=np.float64).reshape(3)
            except (TypeError, ValueError):
                orig_shift = np.zeros(3, dtype=np.float64)
            if np.all(np.isfinite(orig_shift)) and np.any(np.abs(orig_shift) > 1e-12):
                atoms = atoms.copy()
                atoms.positions = atoms.positions - orig_shift
                atoms.info.pop("_atmos_origin", None)
    elif fmt_key == "extxyz":
        if "mol-id" in atoms.arrays and "mol_id" not in atoms.arrays:
            atoms.arrays["mol_id"] = atoms.arrays.pop("mol-id")

    out.parent.mkdir(parents=True, exist_ok=True)
    ase.io.write(str(out), atoms, format=ase_fmt, **write_kw)

    diag_neutral = atoms_to_neutral_dict(atoms, source=str(out), wrap=False)
    if needs_cell:
        if not all(bool(p) for p in atoms.pbc):
            notes.append(f"{label} assumes 3D periodicity; diagnostics checked with full PBC")
        diag_neutral["pbc"] = [True, True, True]
    diag = diagnose_structure(diag_neutral)
    warnings_out = [
        {"code": str(it.get("code", "")), "severity": str(it.get("severity", "")), "fix_hint": str(it.get("fix_hint", ""))}
        for it in diag.get("issues", [])
        if str(it.get("severity", "")) in ("warn", "error")
    ]
    fixed_rows = fixed_axes_from_atoms(atoms)
    n_fixed = sum(1 for row in fixed_rows if any(row)) if fixed_rows else 0
    if n_fixed > 0 and fmt_key not in ("poscar", "extxyz"):
        notes.append(f"{n_fixed} constrained atom(s) not stored in {label} format")
    calc_res = getattr(getattr(atoms, "calc", None), "results", {}) or {}

    summary: dict[str, Any] = {
        "out_path": str(out),
        "format": fmt_key,
        "format_label": label,
        "scope": scope_key,
        "origin": origin,
        "frame_index": int(frame_index) if origin == "file" else None,
        "atom_count": n_atoms,
        "formula": atoms.get_chemical_formula(),
        "n_fixed": n_fixed,
        "has_forces": "forces" in calc_res or "forces" in atoms.arrays,
        "diagnostics": str(diag.get("status", "ok")),
        "warnings": warnings_out,
        "notes": notes,
    }
    if fmt_key == "poscar":
        summary["direct"] = bool(direct)
    if spec_out is not None:
        summary["specorder"] = list(spec_out)
    return summary


def convert_file(
    input_path: Path,
    output_json: Path,
    fmt: str | None = None,
    type_map: str | list[str] | None = None,
    lammps_style: str | None = None,
    replicate: tuple[float, float, float] = (1, 1, 1),
    wrap: bool = True,
    index: int | str = -1,
    boundary: BoundaryRange3D | Sequence[float] | None = None,
    unwrap: bool = False,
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
            boundary=boundary,
            unwrap=unwrap,
        )
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    if _is_volumetric_input(input_path, fmt):
        vfmt = infer_volumetric_format(input_path, fmt=fmt)
        grid = load_volumetric_grid(input_path, fmt=vfmt)
        payload = volumetric_grid_to_neutral_dict(
            grid,
            source=str(input_path),
            replicate=replicate,
            wrap=wrap,
            boundary=boundary,
            unwrap=unwrap,
        )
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
        boundary=boundary,
        unwrap=unwrap,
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
    parser.add_argument("--replicate", nargs=3, type=float, default=[1.0, 1.0, 1.0], metavar=("NX", "NY", "NZ"))
    parser.add_argument(
        "--boundary",
        nargs=6,
        type=float,
        default=None,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Fractional periodic boundary limits along a, b, c",
    )
    parser.add_argument("--no-wrap", action="store_true", help="Disable wrapping atoms into the unit cell")
    parser.add_argument("--unwrap", action="store_true", help="Unwrap PBC-split molecules and non-percolating slabs")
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
        wrap=(not args.no_wrap) and (not args.unwrap),
        index=idx,
        boundary=tuple(args.boundary) if args.boundary is not None else None,
        unwrap=bool(args.unwrap),
    )


if __name__ == "__main__":
    main()
