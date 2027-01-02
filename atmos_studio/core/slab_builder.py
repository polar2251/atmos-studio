"""Element & custom-bulk (oxide/crystal) surface slab builder and facet/termination analyzer.

Pure Python + NumPy at module level (zero Qt, zero Blender). ``ase`` and ``spglib`` are imported
lazily inside builder/analyzer functions so package startup stays fast.

Supports two complementary workflows:
1. **Element Slabs** (:func:`build_element_slab`): 30 catalysis/battery/semiconductor elements
   with customizable lattice constants ``a`` (and ``c`` for HCP), standard & arbitrary ``(hkl)``
   facets, automatic lateral sizing (``min_size`` Å) or manual ``nx × ny``, vacuum padding,
   optional orthogonalization, and automatic bottom-layer constraints (Selective Dynamics).
2. **Custom Bulk / Oxide Analysis & Cleaving** (:func:`analyze_bulk_facets`,
   :func:`analyze_surface_terminations`, :func:`cleave_custom_bulk_slab`): uses
   ``spglib`` to enumerate symmetry-distinct low-index Miller planes ranked by BFDH effective
   interplanar spacing ``d_eff``, inspects unique z-cut surface terminations with z-mirror
   symmetry detection, suggests supercell repeats for a target lateral size, and cleaves
   stoichiometric slabs with true ``a3`` stacking and optional bottom-layer constraints.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from atmos_studio.core.edit_journal import compact_formula
from atmos_studio.core.edit_tools import structure_cell
from atmos_studio.core.surface_cut import cut_surface, surface_basis

MAX_BULK_ANALYSIS_ATOMS = 2000
MAX_SLAB_ATOMS = 20000
ORTHOGONAL_FACETS: frozenset[tuple[str, tuple[int, int, int]]] = frozenset(
    {("fcc", (1, 1, 1)), ("hcp", (0, 0, 1)), ("bcc", (1, 1, 0))}
)


@dataclass(frozen=True)
class ElementBulkSpec:
    """Default bulk crystal specification for one element."""

    symbol: str
    crystal: str  # "fcc" | "bcc" | "hcp" | "diamond"
    a: float  # Å
    c: float | None = None  # Å (HCP only)
    default_facets: tuple[tuple[int, int, int], ...] = ((1, 1, 1), (1, 0, 0), (1, 1, 0))


# Curated experimental room-temperature lattice constants (Å) for 30 common surface/catalysis/battery elements.
# Users can override `a` (and `c` for HCP) to match any DFT functional (PBE, RPBE, r2SCAN, etc.).
_FCC_FACETS: tuple[tuple[int, int, int], ...] = ((1, 1, 1), (1, 0, 0), (1, 1, 0), (2, 1, 1))
_BCC_FACETS: tuple[tuple[int, int, int], ...] = ((1, 1, 0), (1, 0, 0), (1, 1, 1))
_HCP_FACETS: tuple[tuple[int, int, int], ...] = ((0, 0, 1), (1, 0, 0), (1, 1, 0), (1, 0, 1))
_DIA_FACETS: tuple[tuple[int, int, int], ...] = ((1, 0, 0), (1, 1, 1), (1, 1, 0))

ELEMENT_BULK_SPECS: dict[str, ElementBulkSpec] = {
    # FCC metals
    "Pt": ElementBulkSpec("Pt", "fcc", 3.924, None, _FCC_FACETS),
    "Pd": ElementBulkSpec("Pd", "fcc", 3.891, None, _FCC_FACETS),
    "Au": ElementBulkSpec("Au", "fcc", 4.078, None, _FCC_FACETS),
    "Ag": ElementBulkSpec("Ag", "fcc", 4.085, None, _FCC_FACETS),
    "Cu": ElementBulkSpec("Cu", "fcc", 3.615, None, _FCC_FACETS),
    "Ni": ElementBulkSpec("Ni", "fcc", 3.524, None, _FCC_FACETS),
    "Rh": ElementBulkSpec("Rh", "fcc", 3.803, None, _FCC_FACETS),
    "Ir": ElementBulkSpec("Ir", "fcc", 3.839, None, _FCC_FACETS),
    "Al": ElementBulkSpec("Al", "fcc", 4.050, None, _FCC_FACETS),
    "Pb": ElementBulkSpec("Pb", "fcc", 4.950, None, _FCC_FACETS),
    # BCC metals
    "Fe": ElementBulkSpec("Fe", "bcc", 2.866, None, _BCC_FACETS),
    "W": ElementBulkSpec("W", "bcc", 3.165, None, _BCC_FACETS),
    "Mo": ElementBulkSpec("Mo", "bcc", 3.147, None, _BCC_FACETS),
    "Cr": ElementBulkSpec("Cr", "bcc", 2.885, None, _BCC_FACETS),
    "V": ElementBulkSpec("V", "bcc", 3.024, None, _BCC_FACETS),
    "Nb": ElementBulkSpec("Nb", "bcc", 3.300, None, _BCC_FACETS),
    "Ta": ElementBulkSpec("Ta", "bcc", 3.303, None, _BCC_FACETS),
    "Li": ElementBulkSpec("Li", "bcc", 3.510, None, _BCC_FACETS),
    "Na": ElementBulkSpec("Na", "bcc", 4.291, None, _BCC_FACETS),
    # HCP metals
    "Ru": ElementBulkSpec("Ru", "hcp", 2.706, 4.282, _HCP_FACETS),
    "Co": ElementBulkSpec("Co", "hcp", 2.507, 4.070, _HCP_FACETS),
    "Ti": ElementBulkSpec("Ti", "hcp", 2.951, 4.684, _HCP_FACETS),
    "Zn": ElementBulkSpec("Zn", "hcp", 2.665, 4.947, _HCP_FACETS),
    "Mg": ElementBulkSpec("Mg", "hcp", 3.209, 5.211, _HCP_FACETS),
    "Os": ElementBulkSpec("Os", "hcp", 2.734, 4.317, _HCP_FACETS),
    "Re": ElementBulkSpec("Re", "hcp", 2.761, 4.458, _HCP_FACETS),
    "Zr": ElementBulkSpec("Zr", "hcp", 3.232, 5.147, _HCP_FACETS),
    # Diamond semiconductors
    "Si": ElementBulkSpec("Si", "diamond", 5.431, None, _DIA_FACETS),
    "Ge": ElementBulkSpec("Ge", "diamond", 5.658, None, _DIA_FACETS),
    "C": ElementBulkSpec("C", "diamond", 3.567, None, _DIA_FACETS),
}


@dataclass(frozen=True)
class TerminationInfo:
    """One unique surface cleavage plane (z-shift) inside a 1-repeat surface unit cell."""

    index: int
    z_shift: float  # fractional shift [0, 1) applied to 1-layer cell before stacking
    top_species: tuple[str, ...]
    bottom_species: tuple[str, ...]
    is_symmetric: bool
    polarity_label: str  # "Symmetric" | "Asymmetric"
    label: str  # compact human-readable label for dropdowns


@dataclass(frozen=True)
class FacetCandidate:
    """One symmetry-distinct Miller plane candidate for a bulk crystal."""

    hkl: tuple[int, int, int]
    label: str
    d_hkl: float  # interplanar spacing (Å)
    a_len: float  # 1x1 surface vector a (Å)
    b_len: float  # 1x1 surface vector b (Å)
    gamma_deg: float  # angle between a and b (°)
    area: float  # 1x1 surface area (Å²)
    suggested_nx: int
    suggested_ny: int
    n_atoms_1x1: int
    terminations: tuple[TerminationInfo, ...]


@dataclass(frozen=True)
class BulkAnalysisResult:
    """Symmetry & candidate cleavage-plane analysis of a user-provided bulk crystal."""

    formula: str
    spacegroup_symbol: str
    spacegroup_number: int
    crystal_system: str
    n_bulk_atoms: int
    facets: tuple[FacetCandidate, ...]


@dataclass(frozen=True)
class SlabPreview:
    """Summary metrics for a built or cleaved slab."""

    title: str
    formula: str
    hkl: tuple[int, int, int]
    n_atoms: int
    a_len: float
    b_len: float
    c_len: float
    gamma_deg: float
    thickness: float
    vacuum: float
    nx: int
    ny: int
    layers: int
    n_fixed: int
    termination_label: str
    is_symmetric: bool
    summary: str


# ---- Pure-NumPy helpers ----


def format_hkl_label(hkl: Sequence[int], *, crystal: str = "") -> str:
    """Format 3-index Miller ``(h, k, l)`` (using 4-index Bravais-Miller for HCP when appropriate)."""
    h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
    if crystal.lower() == "hcp":
        i = -(h + k)
        return f"({h}{k}{i}{l})"
    parts = [str(v) if v >= 0 else f"-{-v}" for v in (h, k, l)]
    sep = " " if any(abs(v) >= 10 or v < 0 for v in (h, k, l)) else ""
    return f"({sep.join(parts)})"


def _formula_from_symbols(symbols: Sequence[str], *, reduced: bool = False) -> str:
    if not symbols:
        return "Empty"
    if not reduced:
        return compact_formula(symbols)
    counts = Counter(str(s) for s in symbols)
    g = 0
    for v in counts.values():
        g = math.gcd(g, int(v))
    if g <= 1:
        return compact_formula(symbols)
    reduced_syms: list[str] = []
    for el, cnt in counts.items():
        reduced_syms.extend([el] * (cnt // g))
    return compact_formula(reduced_syms)


def _normalize_hkl(hkl: Sequence[int]) -> tuple[int, int, int]:
    if len(hkl) != 3:
        raise ValueError(f"Miller indices must have 3 integers, got {hkl!r}")
    h, k, l = int(hkl[0]), int(hkl[1]), int(hkl[2])
    if h == 0 and k == 0 and l == 0:
        raise ValueError("Miller indices cannot be (0, 0, 0).")
    g = math.gcd(math.gcd(abs(h), abs(k)), abs(l))
    return (h // g, k // g, l // g)


def _surface(bulk_atoms: Any, hkl: Sequence[int], layers: int, *, periodic: bool) -> Any:
    """Slab without vacuum whose top is the (h k l) side of the crystal (see ``core.surface_cut``)."""
    basis, _changed = surface_basis(bulk_atoms.cell.array, hkl)
    return cut_surface(bulk_atoms, basis, layers, periodic=periodic)


def _primitive_hkl(primitive_cell: np.ndarray, a: float, hkl: Sequence[int]) -> tuple[int, int, int]:
    """Indices, in the basis of ``primitive_cell``, of the plane ``hkl`` of a cubic cell with edge ``a``."""
    rows = np.rint(2.0 * np.asarray(primitive_cell, dtype=np.float64) / a).astype(np.int64)
    return _normalize_hkl((rows @ np.asarray(hkl, dtype=np.int64)).tolist())


def _compact_surface_cell(slab: Any) -> Any:
    """``slab`` on the shortest two in-plane lattice vectors, ``a`` along x; the surface itself is unchanged."""
    a, b = np.array(slab.cell.array[0]), np.array(slab.cell.array[1])
    for _ in range(64):
        if float(a @ a) > float(b @ b) * (1.0 + 1e-9):
            a, b = b, -a  # keeps a x b
        step = round(float(a @ b) / float(a @ a) - 1e-9)
        if step == 0:
            break
        b = b - step * a
    out = slab.copy()
    out.set_cell([a, b, slab.cell.array[2]])
    out.rotate(-math.degrees(math.atan2(float(a[1]), float(a[0]))), "z", rotate_cell=True)
    return out


def _surface_metrics(cell: np.ndarray) -> tuple[float, float, float, float]:
    """Return ``(a_len, b_len, gamma_deg, area)`` for the ab surface plane of ``cell[3, 3]``."""
    a_v = np.asarray(cell[0], dtype=np.float64)
    b_v = np.asarray(cell[1], dtype=np.float64)
    a_len = float(np.linalg.norm(a_v))
    b_len = float(np.linalg.norm(b_v))
    area = float(np.linalg.norm(np.cross(a_v, b_v)))
    if a_len > 1e-12 and b_len > 1e-12:
        cos_g = max(-1.0, min(1.0, float(np.dot(a_v, b_v) / (a_len * b_len))))
        gamma = math.degrees(math.acos(cos_g))
    else:
        gamma = 90.0
    return a_len, b_len, gamma, area


def suggest_lateral_repeats(
    cell: np.ndarray,
    min_size: float,
    *,
    max_repeat: int = 12,
) -> tuple[int, int]:
    """Return smallest ``(nx, ny)`` such that perpendicular periodic widths along ``a`` and ``b`` are ``>= min_size``."""
    target = float(min_size)
    if not math.isfinite(target) or target <= 0.0:
        return (1, 1)
    a_len, b_len, _gamma, area = _surface_metrics(cell)
    if area <= 1e-9 or a_len <= 1e-9 or b_len <= 1e-9:
        return (1, 1)
    # Perpendicular distance between adjacent periodic images along a is area / b_len; along b is area / a_len
    w_a = area / b_len
    w_b = area / a_len
    nx = max(1, min(int(max_repeat), int(math.ceil((target - 1e-9) / w_a))))
    ny = max(1, min(int(max_repeat), int(math.ceil((target - 1e-9) / w_b))))
    return (nx, ny)


def _cluster_z_layers(z_vals: np.ndarray, tol: float = 0.28) -> list[list[int]]:
    """Group atom indices into bottom-to-top z-layers separated by gaps > ``tol`` Å."""
    if len(z_vals) == 0:
        return []
    order = np.argsort(z_vals, kind="mergesort")
    layers: list[list[int]] = [[int(order[0])]]
    prev_z = float(z_vals[order[0]])
    for idx in order[1:]:
        zi = float(z_vals[idx])
        if zi - prev_z > tol:
            layers.append([int(idx)])
        else:
            layers[-1].append(int(idx))
        prev_z = zi
    return layers


def _apply_slab_vacuum_and_fix(
    atoms: Any,
    *,
    vacuum: float,
    center: bool,
    fix_bottom_layers: int,
    n_layers: int,
) -> tuple[dict[str, Any], float, float, int]:
    """Standardize slab c-axis vacuum, optional centering, and bottom-layer Selective Dynamics.

    The slab consists of ``n_layers`` equal repeat units; ``fix_bottom_layers`` counts the same units.

    Returns ``(neutral_dict, thickness_angstrom, actual_vacuum_angstrom, n_fixed_atoms)``.
    """
    pos = np.asarray(atoms.get_positions(), dtype=np.float64).copy()
    cell = np.asarray(atoms.cell.array, dtype=np.float64).copy()
    syms = list(atoms.get_chemical_symbols())
    n = len(syms)

    vac = max(0.0, float(vacuum))
    if n > 0:
        z_min = float(pos[:, 2].min())
        z_max = float(pos[:, 2].max())
        thickness = max(0.0, z_max - z_min)
        c_len = max(thickness + vac, 2.0)
        actual_vac = max(0.0, c_len - thickness)
        z_offset = (0.5 * actual_vac - z_min) if center else (min(1.0, 0.5 * actual_vac) - z_min)
        pos[:, 2] += z_offset
    else:
        thickness = 0.0
        c_len = max(vac, 2.0)
        actual_vac = c_len

    cell[2] = np.array([0.0, 0.0, c_len], dtype=np.float64)

    # Wrap lateral (a, b) into [0, 1) cleanly while keeping z unwrapped inside [0, c_len]
    inv_ab = np.linalg.inv(cell[:2, :2])
    frac_ab = pos[:, :2] @ inv_ab
    frac_ab -= np.floor(frac_ab + 1e-9)
    pos[:, :2] = frac_ab @ cell[:2, :2]

    out: dict[str, Any] = {
        "schema_version": 1,
        "symbols": syms,
        "positions": [[float(x), float(y), float(z)] for x, y, z in pos],
        "cell": [[float(x), float(y), float(z)] for x, y, z in cell],
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(n)),
        "image_shifts": [[0, 0, 0] for _ in range(n)],
    }

    n_fixed = 0
    k_fix = max(0, int(fix_bottom_layers))
    if k_fix > 0 and n > 0:
        n_bottom = (n // int(n_layers)) * min(k_fix, int(n_layers))
        fixed_idx = {int(i) for i in np.argsort(np.round(pos[:, 2], 6), kind="stable")[:n_bottom]}
        n_fixed = len(fixed_idx)
        if n_fixed > 0:
            out["fixed_axes"] = [[i in fixed_idx, i in fixed_idx, i in fixed_idx] for i in range(n)]
    return out, thickness, actual_vac, n_fixed


def _check_z_symmetry(symbols: Sequence[str], z_vals: np.ndarray, tol: float = 0.12) -> bool:
    """Return True if the slab has symmetric top/bottom element planes & inter-plane spacings."""
    if len(symbols) == 0:
        return True
    layers = _cluster_z_layers(z_vals, tol=0.18)
    if len(layers) <= 1:
        return True
    layer_z = [float(np.mean(z_vals[idxs])) for idxs in layers]
    layer_comp = [Counter(symbols[i] for i in idxs) for idxs in layers]
    m = len(layers)
    for k in range(m // 2):
        if layer_comp[k] != layer_comp[m - 1 - k]:
            return False
    spacings = [layer_z[k + 1] - layer_z[k] for k in range(m - 1)]
    for k in range(len(spacings) // 2):
        if abs(spacings[k] - spacings[len(spacings) - 1 - k]) > tol:
            return False
    return True


def _structure_to_ase_bulk(structure: Mapping[str, Any]):
    from ase import Atoms

    cell = structure_cell(structure)
    if cell is None:
        raise ValueError("Bulk structure must have a valid 3D periodic cell.")
    syms = [str(s) for s in (structure.get("symbols") or ())]
    if not syms:
        raise ValueError("Bulk structure has no atoms.")
    raw_pos = structure.get("positions")
    if raw_pos is None:
        raise ValueError("Bulk structure has no positions.")
    pos = np.asarray(raw_pos, dtype=np.float64).reshape(-1, 3)
    if len(pos) != len(syms):
        raise ValueError(f"Symbol count ({len(syms)}) does not match position count ({len(pos)}).")
    origin = np.asarray(structure.get("origin") or [0.0, 0.0, 0.0], dtype=np.float64).reshape(3)
    return Atoms(symbols=syms, positions=pos - origin, cell=cell, pbc=True)


# ---- 1. Built-in Element Slab Builder ----


def build_element_slab(
    element: str,
    *,
    hkl: Sequence[int] = (1, 1, 1),
    a: float | None = None,
    c: float | None = None,
    nx: int | None = None,
    ny: int | None = None,
    min_size: float | None = None,
    layers: int = 4,
    vacuum: float = 12.0,
    orthogonal: bool = False,
    fix_bottom_layers: int = 0,
    center: bool = True,
) -> tuple[dict[str, Any], SlabPreview]:
    """Build a surface slab for a standard element with customizable lattice constants and size."""
    from ase.build import (
        bcc100,
        bcc110,
        bcc111,
        bulk,
        diamond100,
        diamond111,
        fcc100,
        fcc110,
        fcc111,
        hcp0001,
        hcp10m10,
    )

    sym = str(element or "").strip()
    if sym not in ELEMENT_BULK_SPECS:
        raise ValueError(f"Unsupported preset element {element!r}; choose one of {sorted(ELEMENT_BULK_SPECS)}.")
    spec = ELEMENT_BULK_SPECS[sym]
    hkl_t = _normalize_hkl(hkl)
    layers_i = int(layers)
    if layers_i < 1 or layers_i > 40:
        raise ValueError(f"layers must be in [1, 40], got {layers!r}")
    vac_f = float(vacuum)
    if not math.isfinite(vac_f) or vac_f < 0.0 or vac_f > 100.0:
        raise ValueError(f"vacuum must be in [0, 100] Å, got {vacuum!r}")

    a_val = float(a) if a is not None else spec.a
    if not math.isfinite(a_val) or a_val <= 0.5 or a_val > 25.0:
        raise ValueError(f"Lattice constant a must be in (0.5, 25] Å, got {a_val!r}")
    c_val = float(c) if (c is not None and spec.crystal == "hcp") else spec.c
    if spec.crystal == "hcp" and (c_val is None or not math.isfinite(c_val) or c_val <= 0.5 or c_val > 40.0):
        raise ValueError(f"HCP lattice constant c must be in (0.5, 40] Å, got {c_val!r}")

    # Build a 1x1 unit slab first so we can auto-compute (nx, ny) if min_size is requested
    use_ortho = bool(orthogonal) and ((spec.crystal, hkl_t) in ORTHOGONAL_FACETS)
    even_ny = use_ortho or (spec.crystal == "hcp" and hkl_t == (1, 0, 0))  # ASE builds these with two rows per cell

    def _make_slab(sx: int, sy: int, n_lay: int):
        cry = spec.crystal
        if cry == "fcc" and hkl_t == (1, 1, 1):
            sy_eff = sy + (sy % 2) if use_ortho else sy
            return fcc111(sym, size=(sx, sy_eff, n_lay), a=a_val, orthogonal=use_ortho, periodic=True), sx, sy_eff
        if cry == "fcc" and hkl_t == (1, 0, 0):
            return fcc100(sym, size=(sx, sy, n_lay), a=a_val, periodic=True), sx, sy
        if cry == "fcc" and hkl_t == (1, 1, 0):
            return fcc110(sym, size=(sx, sy, n_lay), a=a_val, periodic=True), sx, sy
        if cry == "bcc" and hkl_t == (1, 0, 0):
            return bcc100(sym, size=(sx, sy, n_lay), a=a_val, periodic=True), sx, sy
        if cry == "bcc" and hkl_t == (1, 1, 0):
            sy_eff = sy + (sy % 2) if use_ortho else sy
            return bcc110(sym, size=(sx, sy_eff, n_lay), a=a_val, orthogonal=use_ortho, periodic=True), sx, sy_eff
        if cry == "bcc" and hkl_t == (1, 1, 1):
            return bcc111(sym, size=(sx, sy, n_lay), a=a_val, periodic=True), sx, sy
        if cry == "hcp" and hkl_t == (0, 0, 1):
            sy_eff = sy + (sy % 2) if use_ortho else sy
            return hcp0001(sym, size=(sx, sy_eff, n_lay), a=a_val, c=c_val, orthogonal=use_ortho, periodic=True), sx, sy_eff
        if cry == "hcp" and hkl_t == (1, 0, 0):
            sy_eff = sy + (sy % 2)
            return hcp10m10(sym, size=(sx, sy_eff, n_lay), a=a_val, c=c_val, periodic=True), sx, sy_eff
        if cry == "diamond" and hkl_t == (1, 0, 0):
            return diamond100(sym, size=(sx, sy, n_lay), a=a_val, periodic=True), sx, sy
        if cry == "diamond" and hkl_t == (1, 1, 1):
            return diamond111(sym, size=(sx, sy, n_lay), a=a_val, periodic=True), sx, sy

        # Any other (h, k, l): primitive bulk, so that one layer is one atomic plane (one primitive repeat for hcp
        # and diamond), and non-periodic surface() for true a3 stacking
        if cry == "hcp":
            b_atoms, hkl_b = bulk(sym, "hcp", a=a_val, c=c_val), hkl_t
        else:
            b_atoms = bulk(sym, cry, a=a_val, cubic=False)
            hkl_b = _primitive_hkl(b_atoms.cell.array, a_val, hkl_t)
        u_slab = _compact_surface_cell(_surface(b_atoms, hkl_b, n_lay, periodic=False))
        if sx > 1 or sy > 1:
            u_slab = u_slab.repeat((sx, sy, 1))
        return u_slab, sx, sy

    # Probe 1x1 (or 1x2 for orthogonal fcc111/hcp0001/bcc110 and hcp10m10) to determine auto (nx, ny) when requested
    probe_sy = 2 if even_ny else 1
    probe_atoms, _px, _py = _make_slab(1, probe_sy, 1)
    probe_cell = np.asarray(probe_atoms.cell.array, dtype=np.float64)
    if probe_sy == 2:
        # Divide b vector by 2 to get single-row width before scaling
        probe_cell[1] *= 0.5

    if min_size is not None and (nx is None or ny is None):
        auto_nx, auto_ny = suggest_lateral_repeats(probe_cell, float(min_size))
        eff_nx = int(nx) if nx is not None else auto_nx
        eff_ny = int(ny) if ny is not None else auto_ny
    else:
        eff_nx = max(1, int(nx if nx is not None else 3))
        eff_ny = max(1, int(ny if ny is not None else 3))

    eff_ny_check = eff_ny + (eff_ny % 2) if even_ny else eff_ny
    est_atoms = int(math.ceil(len(probe_atoms) / float(probe_sy))) * eff_nx * eff_ny_check * layers_i
    if est_atoms > MAX_SLAB_ATOMS:
        raise ValueError(f"Requested slab (~{est_atoms} atoms) exceeds the {MAX_SLAB_ATOMS}-atom safety limit.")

    slab_atoms, actual_nx, actual_ny = _make_slab(eff_nx, eff_ny, layers_i)
    neutral, thickness, actual_vac, n_fixed = _apply_slab_vacuum_and_fix(
        slab_atoms,
        vacuum=vac_f,
        center=center,
        fix_bottom_layers=fix_bottom_layers,
        n_layers=layers_i,
    )
    cell_out = np.asarray(neutral["cell"], dtype=np.float64)
    a_len, b_len, gamma, _area = _surface_metrics(cell_out)
    c_len = float(np.linalg.norm(cell_out[2]))
    z_arr = np.asarray(neutral["positions"], dtype=np.float64)[:, 2]
    is_sym = _check_z_symmetry(neutral["symbols"], z_arr)
    hkl_lbl = format_hkl_label(hkl_t, crystal=spec.crystal)
    title = f"{sym}{hkl_lbl} {actual_nx}×{actual_ny}×{layers_i}"
    fix_txt = f" · {n_fixed} fixed" if n_fixed > 0 else ""
    summary = (
        f"{title} · {a_len:.2f}×{b_len:.2f} Å (γ={gamma:.1f}°) · "
        f"t={thickness:.2f} Å · {len(neutral['symbols'])} atoms{fix_txt}"
    )
    preview = SlabPreview(
        title=title,
        formula=_formula_from_symbols(neutral["symbols"]),
        hkl=hkl_t,
        n_atoms=len(neutral["symbols"]),
        a_len=a_len,
        b_len=b_len,
        c_len=c_len,
        gamma_deg=gamma,
        thickness=thickness,
        vacuum=actual_vac,
        nx=actual_nx,
        ny=actual_ny,
        layers=layers_i,
        n_fixed=n_fixed,
        termination_label=f"{sym}-top",
        is_symmetric=is_sym,
        summary=summary,
    )
    return neutral, preview


# ---- 2. Custom Bulk / Oxide Facet & Termination Analyzer ----


def _crystal_system_from_sg(sg_num: int) -> str:
    if sg_num <= 2:
        return "Triclinic"
    if sg_num <= 15:
        return "Monoclinic"
    if sg_num <= 74:
        return "Orthorhombic"
    if sg_num <= 142:
        return "Tetragonal"
    if sg_num <= 167:
        return "Trigonal"
    if sg_num <= 194:
        return "Hexagonal"
    return "Cubic"


def _slice_stacked_slab(
    bulk_atoms: Any,
    hkl_t: tuple[int, int, int],
    layers: int,
    shift_frac: float,
) -> tuple[Any, float, np.ndarray]:
    """Build a properly stacked ``layers``-thick slab sliced at fractional shift ``shift_frac`` along z.

    Uses ``surface(..., layers=layers + 2, periodic=False)`` so ASE stacks every repeat along the
    true bulk stacking vector ``a3`` (preserving in-plane lateral offsets), then extracts the
    Cartesian window ``[z_ref + shift*d, z_ref + (shift + layers)*d)``.
    """
    u1_p = _surface(bulk_atoms, hkl_t, 1, periodic=True)
    u_cell = np.asarray(u1_p.cell.array, dtype=np.float64)
    d_layer = float(np.linalg.norm(u_cell[2]))
    if d_layer <= 1e-6:
        raise ValueError(f"Degenerate layer spacing for {hkl_t}")

    u_stack = _surface(bulk_atoms, hkl_t, layers + 2, periodic=False)
    z = np.asarray(u_stack.positions[:, 2], dtype=np.float64)
    z_ref = float(z.min())
    z0 = z_ref + (float(shift_frac) % 1.0) * d_layer
    eps = 1e-5
    mask = (z >= z0 - eps) & (z < z0 + float(layers) * d_layer - eps)
    slab = u_stack[mask]
    slab.set_cell(u_cell.copy())
    slab.set_pbc([True, True, False])
    return slab, d_layer, u_cell


def analyze_surface_terminations(
    structure: Mapping[str, Any],
    hkl: Sequence[int],
    *,
    z_cluster_tol: float = 0.15,
) -> list[TerminationInfo]:
    """Identify unique z-cut surface terminations for ``hkl`` on any bulk crystal (including oxides).

    Slices strictly at midpoints between distinct atomic z-planes inside a stacked multi-layer
    surface cell, deduplicates equivalent cuts, and sorts symmetric terminations first.
    """
    hkl_t = _normalize_hkl(hkl)
    bulk_atoms = _structure_to_ase_bulk(structure)
    if len(bulk_atoms) > MAX_BULK_ANALYSIS_ATOMS:
        raise ValueError(f"Bulk crystal has {len(bulk_atoms)} atoms (limit {MAX_BULK_ANALYSIS_ATOMS} for facet analysis).")

    u1_p = _surface(bulk_atoms, hkl_t, 1, periodic=True)
    c_len = float(np.linalg.norm(np.asarray(u1_p.cell.array, dtype=np.float64)[2]))
    if len(u1_p) == 0 or c_len <= 1e-6:
        return []

    u_stack = _surface(bulk_atoms, hkl_t, 4, periodic=False)
    z_all = np.asarray(u_stack.positions[:, 2], dtype=np.float64)
    syms_all = list(u_stack.get_chemical_symbols())
    z_ref = float(z_all.min())

    # Identify atomic planes inside one repeat [z_ref, z_ref + c_len)
    eps = 1e-5
    one_mask = (z_all >= z_ref - eps) & (z_all < z_ref + c_len - eps)
    z_one = z_all[one_mask]
    if len(z_one) == 0:
        return []
    fz = np.mod((z_one - z_ref) / c_len, 1.0)
    z_tol_frac = min(0.25, float(z_cluster_tol) / c_len)

    # Cluster atomic planes on the circle [0, 1)
    order = np.argsort(fz, kind="mergesort")
    clusters: list[list[int]] = [[int(order[0])]]
    for idx in order[1:]:
        if float(fz[idx] - fz[clusters[-1][-1]]) > z_tol_frac:
            clusters.append([int(idx)])
        else:
            clusters[-1].append(int(idx))
    # Merge wrap-around cluster if first & last lie within z_tol_frac across boundary 0/1
    if len(clusters) > 1 and (1.0 - float(fz[clusters[-1][-1]]) + float(fz[clusters[0][0]])) <= z_tol_frac:
        clusters[0] = clusters[-1] + clusters[0]
        clusters.pop()

    # Mean fractional z of each atomic plane (in [0, 1))
    plane_z: list[float] = []
    for cl in clusters:
        vals = fz[cl]
        ang = 2.0 * math.pi * vals
        mean_ang = math.atan2(float(np.mean(np.sin(ang))), float(np.mean(np.cos(ang))))
        plane_z.append((mean_ang / (2.0 * math.pi)) % 1.0)
    plane_z.sort()

    # Candidate cut midpoints between consecutive planes (including wrap gap)
    m = len(plane_z)
    cuts: list[float] = []
    if m == 1:
        cuts = [float((plane_z[0] + 0.5) % 1.0)]
    else:
        for k in range(m):
            z_lo = plane_z[k]
            z_hi = plane_z[(k + 1) % m]
            gap = (z_hi - z_lo) % 1.0
            if gap > 1e-5:
                cuts.append(float((z_lo + 0.5 * gap) % 1.0))

    seen_sigs: set[tuple[Any, ...]] = set()
    raw_terms: list[TerminationInfo] = []

    for z_cut in cuts:
        z0 = z_ref + z_cut * c_len
        sl_mask = (z_all >= z0 - eps) & (z_all < z0 + 2.0 * c_len - eps)
        z_cart = z_all[sl_mask] - z0
        sl_syms = [syms_all[i] for i in np.flatnonzero(sl_mask)]
        z_layers = _cluster_z_layers(z_cart, tol=max(0.18, z_cluster_tol))
        if not z_layers:
            continue
        # Canonical signature of this termination: ordered layer compositions + rounded inter-layer spacings
        comp_seq = tuple(tuple(sorted(Counter(sl_syms[i] for i in lay).items())) for lay in z_layers)
        lay_z = [float(np.mean(z_cart[lay])) for lay in z_layers]
        spacings = tuple(round(lay_z[k + 1] - lay_z[k], 2) for k in range(len(lay_z) - 1))
        sig = (comp_seq, spacings)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        top_sp = tuple(sorted({sl_syms[i] for i in z_layers[-1]}))
        bot_sp = tuple(sorted({sl_syms[i] for i in z_layers[0]}))
        is_sym = _check_z_symmetry(sl_syms, z_cart)
        pol_lbl = "Symmetric" if is_sym else "Asymmetric"
        top_txt = "/".join(top_sp)
        bot_txt = "/".join(bot_sp)
        if is_sym:
            desc = f"{top_txt}-top · Symmetric"
        else:
            desc = f"{top_txt}-top / {bot_txt}-bot · Asymmetric"
        raw_terms.append(
            TerminationInfo(
                index=0,
                z_shift=z_cut,
                top_species=top_sp,
                bottom_species=bot_sp,
                is_symmetric=is_sym,
                polarity_label=pol_lbl,
                label=desc,
            )
        )

    # Sort symmetric terminations first, then fewer distinct top species, then alphabetical
    raw_terms.sort(key=lambda t: (not t.is_symmetric, len(t.top_species), t.top_species))
    return [
        TerminationInfo(
            index=i,
            z_shift=t.z_shift,
            top_species=t.top_species,
            bottom_species=t.bottom_species,
            is_symmetric=t.is_symmetric,
            polarity_label=t.polarity_label,
            label=f"T{i}: {t.label}",
        )
        for i, t in enumerate(raw_terms)
    ]


def analyze_bulk_facets(
    structure: Mapping[str, Any],
    *,
    max_index: int = 1,
    min_size: float = 10.0,
    max_facets: int = 12,
    symprec: float = 1e-2,
) -> BulkAnalysisResult:
    """Analyze symmetry and enumerate symmetry-distinct low-index cleavage facets ranked by BFDH ``d_eff``."""
    from atmos_studio.core.crystallography import _ds_get, _spglib_dataset

    bulk_atoms = _structure_to_ase_bulk(structure)
    if len(bulk_atoms) > MAX_BULK_ANALYSIS_ATOMS:
        raise ValueError(f"Bulk crystal has {len(bulk_atoms)} atoms (limit {MAX_BULK_ANALYSIS_ATOMS} for facet analysis).")
    cell = np.asarray(bulk_atoms.cell.array, dtype=np.float64)
    frac = np.asarray(bulk_atoms.get_scaled_positions(wrap=True), dtype=np.float64)
    numbers = np.asarray(bulk_atoms.get_atomic_numbers(), dtype=np.intc)
    syms = list(bulk_atoms.get_chemical_symbols())

    try:
        ds = _spglib_dataset((np.ascontiguousarray(cell), np.ascontiguousarray(frac), numbers), float(symprec), -1.0)
        sg_sym = str(_ds_get(ds, "international"))
        sg_num = int(_ds_get(ds, "number"))
        rotations = np.asarray(_ds_get(ds, "rotations"), dtype=np.int64)
    except ValueError:
        sg_sym = "P1"
        sg_num = 1
        rotations = np.eye(3, dtype=np.int64)[None, :, :]
    cry_sys = _crystal_system_from_sg(sg_num)
    a_b, b_b, gamma_b, _area_b = _surface_metrics(cell)
    is_hex_120 = (
        cry_sys == "Hexagonal"
        and abs(a_b - b_b) <= 1e-2 * max(a_b, 1.0)
        and abs(gamma_b - 120.0) <= 1.0
    )

    # Deduplicate symmetry-equivalent Miller orbits using reciprocal transformation h' = ±(h @ R)
    mi = max(1, min(3, int(max_index)))
    raw_hkls: list[tuple[int, int, int]] = []
    for h in range(-mi, mi + 1):
        for k in range(-mi, mi + 1):
            for l in range(-mi, mi + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                if math.gcd(math.gcd(abs(h), abs(k)), abs(l)) != 1:
                    continue
                # Canonical hemisphere: first non-zero index > 0
                first_nz = h if h != 0 else (k if k != 0 else l)
                if first_nz < 0:
                    continue
                raw_hkls.append((h, k, l))

    def _orbit_key(hkl_v: tuple[int, int, int]) -> tuple[int, int, int]:
        hv = np.asarray(hkl_v, dtype=np.int64)
        equiv: list[tuple[int, int, int]] = []
        for rot in rotations:
            p = hv @ rot
            for sgn in (1, -1):
                t = (int(sgn * p[0]), int(sgn * p[1]), int(sgn * p[2]))
                equiv.append(t)
        # Prefer all-non-negative, smallest sum of |h|, lexicographically largest positive representative
        equiv.sort(key=lambda t: (any(v < 0 for v in t), sum(abs(v) for v in t), -t[0], -t[1], -t[2]))
        return equiv[0]

    unique_hkls = sorted({_orbit_key(hkl_v) for hkl_v in raw_hkls})

    # Reciprocal basis B = (A^{-1})^T (rows are b1, b2, b3 without 2*pi); d_hkl = 1 / |h @ B|
    # BFDH (Bravais-Friedel-Donnay-Harker) effective spacing divides d_hkl by the smallest allowed
    # harmonic n (1..6) whose kinematic structure factor |F(n*h)| is non-zero (handles centering/glide/screw extinctions).
    recip = np.linalg.inv(cell).T
    z_weights = numbers.astype(np.float64)
    z_sum = max(float(z_weights.sum()), 1.0)
    scored: list[tuple[float, float, tuple[int, int, int]]] = []
    for hkl_v in unique_hkls:
        hv = np.asarray(hkl_v, dtype=np.float64)
        g_vec = hv @ recip
        g_norm = float(np.linalg.norm(g_vec))
        if g_norm <= 1e-12:
            continue
        d_geom = 1.0 / g_norm
        phases = 2.0 * math.pi * (frac @ hv)
        eff_n = 1
        for mult in range(1, 7):
            f_re = float(np.dot(z_weights, np.cos(mult * phases)))
            f_im = float(np.dot(z_weights, np.sin(mult * phases)))
            if math.hypot(f_re, f_im) > 1e-3 * z_sum:
                eff_n = mult
                break
        d_eff = d_geom / float(eff_n)
        scored.append((d_eff, d_geom, hkl_v))
    scored.sort(key=lambda item: (-round(item[0], 6), sum(abs(v) for v in item[2]), item[2]))

    facets: list[FacetCandidate] = []
    for d_eff, _d_geom, hkl_v in scored[: max(1, int(max_facets))]:
        try:
            u1 = _surface(bulk_atoms, hkl_v, 1, periodic=True)
        except (ValueError, RuntimeError):
            continue
        u_cell = np.asarray(u1.cell.array, dtype=np.float64)
        a_len, b_len, gamma, area = _surface_metrics(u_cell)
        sx, sy = suggest_lateral_repeats(u_cell, float(min_size))
        terms = analyze_surface_terminations(structure, hkl_v)
        lbl = format_hkl_label(hkl_v, crystal="hcp" if is_hex_120 else "")
        facets.append(
            FacetCandidate(
                hkl=hkl_v,
                label=lbl,
                d_hkl=d_eff,
                a_len=a_len,
                b_len=b_len,
                gamma_deg=gamma,
                area=area,
                suggested_nx=sx,
                suggested_ny=sy,
                n_atoms_1x1=len(u1),
                terminations=tuple(terms),
            )
        )

    return BulkAnalysisResult(
        formula=_formula_from_symbols(syms, reduced=True),
        spacegroup_symbol=sg_sym,
        spacegroup_number=sg_num,
        crystal_system=cry_sys,
        n_bulk_atoms=len(syms),
        facets=tuple(facets),
    )


def cleave_custom_bulk_slab(
    structure: Mapping[str, Any],
    *,
    hkl: Sequence[int] = (1, 1, 0),
    layers: int = 4,
    nx: int | None = None,
    ny: int | None = None,
    min_size: float | None = None,
    vacuum: float = 12.0,
    termination_index: int = 0,
    z_shift: float | None = None,
    fix_bottom_layers: int = 0,
    center: bool = True,
) -> tuple[dict[str, Any], SlabPreview]:
    """Cleave a custom bulk crystal (oxide, perovskite, alloy, etc.) with chosen termination & size."""
    hkl_t = _normalize_hkl(hkl)
    layers_i = int(layers)
    if layers_i < 1 or layers_i > 30:
        raise ValueError(f"layers must be in [1, 30], got {layers!r}")
    vac_f = float(vacuum)
    if not math.isfinite(vac_f) or vac_f < 0.0 or vac_f > 100.0:
        raise ValueError(f"vacuum must be in [0, 100] Å, got {vacuum!r}")

    bulk_atoms = _structure_to_ase_bulk(structure)
    if len(bulk_atoms) > MAX_BULK_ANALYSIS_ATOMS:
        raise ValueError(f"Bulk crystal has {len(bulk_atoms)} atoms (limit {MAX_BULK_ANALYSIS_ATOMS} for cleaving).")
    u1 = _surface(bulk_atoms, hkl_t, 1, periodic=True)
    u_cell = np.asarray(u1.cell.array, dtype=np.float64)

    terms = analyze_surface_terminations(structure, hkl_t)
    chosen_term: TerminationInfo | None = None
    if z_shift is not None:
        shift_val = float(z_shift) % 1.0
        term_lbl = f"shift={shift_val:.3f}"
    elif terms:
        t_idx = max(0, min(int(termination_index), len(terms) - 1))
        chosen_term = terms[t_idx]
        shift_val = chosen_term.z_shift
        term_lbl = chosen_term.label
    else:
        shift_val = 0.0
        term_lbl = "default"

    if min_size is not None and (nx is None or ny is None):
        auto_nx, auto_ny = suggest_lateral_repeats(u_cell, float(min_size))
        eff_nx = int(nx) if nx is not None else auto_nx
        eff_ny = int(ny) if ny is not None else auto_ny
    else:
        eff_nx = max(1, int(nx if nx is not None else 1))
        eff_ny = max(1, int(ny if ny is not None else 1))

    est_atoms = len(u1) * eff_nx * eff_ny * layers_i
    if est_atoms > MAX_SLAB_ATOMS:
        raise ValueError(f"Requested slab (~{est_atoms} atoms) exceeds the {MAX_SLAB_ATOMS}-atom safety limit.")

    slab_1x1, _d_layer, _u_cell = _slice_stacked_slab(bulk_atoms, hkl_t, layers_i, shift_val)
    slab_atoms = slab_1x1.repeat((eff_nx, eff_ny, 1)) if (eff_nx > 1 or eff_ny > 1) else slab_1x1
    neutral, thickness, actual_vac, n_fixed = _apply_slab_vacuum_and_fix(
        slab_atoms,
        vacuum=vac_f,
        center=center,
        fix_bottom_layers=fix_bottom_layers,
        n_layers=layers_i,
    )
    cell_out = np.asarray(neutral["cell"], dtype=np.float64)
    a_len, b_len, gamma, _area = _surface_metrics(cell_out)
    c_len = float(np.linalg.norm(cell_out[2]))
    z_arr = np.asarray(neutral["positions"], dtype=np.float64)[:, 2]
    is_sym = _check_z_symmetry(neutral["symbols"], z_arr)
    formula = _formula_from_symbols(neutral["symbols"], reduced=True)
    hkl_lbl = format_hkl_label(hkl_t)
    title = f"{formula}{hkl_lbl} {eff_nx}×{eff_ny}×{layers_i}"
    sym_tag = "Symmetric" if is_sym else "Asymmetric"
    term_txt = term_lbl if ("Symmetric" in term_lbl or "Asymmetric" in term_lbl) else f"{term_lbl} · {sym_tag}"
    fix_txt = f" · {n_fixed} fixed" if n_fixed > 0 else ""
    summary = (
        f"{title} · {a_len:.2f}×{b_len:.2f} Å (γ={gamma:.1f}°) · "
        f"{term_txt} · {len(neutral['symbols'])} atoms{fix_txt}"
    )
    preview = SlabPreview(
        title=title,
        formula=formula,
        hkl=hkl_t,
        n_atoms=len(neutral["symbols"]),
        a_len=a_len,
        b_len=b_len,
        c_len=c_len,
        gamma_deg=gamma,
        thickness=thickness,
        vacuum=actual_vac,
        nx=eff_nx,
        ny=eff_ny,
        layers=layers_i,
        n_fixed=n_fixed,
        termination_label=term_lbl,
        is_symmetric=is_sym,
        summary=summary,
    )
    return neutral, preview
