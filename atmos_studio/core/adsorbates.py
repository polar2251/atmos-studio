"""Split a structure into substrate and adsorbate atoms by covalent connectivity, and find confined sandwiches.

Element-based rules fail on hydroxylated oxides, where surface -OH shares O and H with the molecule on top.
Here a molecule is whatever stays connected once bonds to metal atoms are ignored and is not part of the lattice.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from atmos_studio.core.topology import connected_components
from atmos_studio.elements import METAL_ELEMENTS

BOND_SCALE = 1.25
MAX_LISTED_INDICES = 128


@dataclass(frozen=True)
class SubstratePartition:
    """``adsorbates`` and the metal-containing substrate components, as sorted atom index arrays.

    ``metallic`` is True when most metal atoms touch no nonmetal (a metal slab rather than an oxide). Every
    nonmetal is then listed in ``adsorbates``, so callers still have to decide which ones sit on the surface.
    """

    adsorbates: np.ndarray
    slabs: list[np.ndarray]
    metallic: bool


def _is_chemisorbed_molecule(elements: list[str]) -> bool:
    """True for metal-bound fragments that read as a molecule: organics, H2O, NH3, NOx; not -OH or lattice O-O."""
    # shortcut: bound O2, H2S and SOx stay with the slab because sulfates, sulfides and peroxides look the same;
    # add them once lattice and adsorbed anions can be told apart by position.
    if len(elements) < 2:
        return False
    if "C" in elements:
        return True
    return set(elements) <= {"H", "N", "O"} and ("N" in elements or elements.count("H") > elements.count("O"))


@dataclass(frozen=True)
class Sandwich:
    """Slab atom indices of a confined sandwich and its JSON summary."""

    bottom: np.ndarray
    top: np.ndarray
    summary: dict[str, Any]


def bonded_pairs(
    symbols: Sequence[str],
    positions: np.ndarray,
    *,
    cell: np.ndarray | None,
    pbc: Sequence[bool],
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(i, j)`` index arrays of covalent contacts, periodic images included."""
    from atmos_studio.core.diagnostics import _cell_info, _covalent_radii_array, _find_periodic_pairs

    radii = _covalent_radii_array([str(s) for s in symbols])
    if pairs is None:
        cell_arr, pbc_arr, valid, _det, heights = _cell_info({"has_cell": cell is not None, "cell": cell, "pbc": pbc})
        cutoff = BOND_SCALE * 2.0 * float(np.max(radii))
        pi, pj, pd, _across = _find_periodic_pairs(positions, cell_arr, pbc_arr, valid, heights, cutoff, unique=False)
    else:
        pi, pj, pd = pairs
    bonded = (pd <= BOND_SCALE * (radii[pi] + radii[pj])) & (pi != pj)
    return pi[bonded], pj[bonded]


def partition_adsorbates(
    symbols: Sequence[str],
    positions: np.ndarray,
    *,
    cell: np.ndarray | None,
    pbc: Sequence[bool],
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> SubstratePartition | None:
    """Partition atoms, or return ``None`` unless both metals and nonmetals are present.

    ``pairs`` are precomputed ``(i, j, distance)`` contacts covering at least the longest covalent bond.
    """
    syms = [str(s) for s in symbols]
    n = len(syms)
    is_metal = np.array([s in METAL_ELEMENTS for s in syms], dtype=bool)
    if n == 0 or not is_metal.any() or is_metal.all():
        return None
    bi, bj = bonded_pairs(syms, positions, cell=cell, pbc=pbc, pairs=pairs)
    nonmetal_bond = ~is_metal[bi] & ~is_metal[bj]
    mixed_bond = is_metal[bi] != is_metal[bj]
    mixed_metal = np.where(is_metal[bi], bi, bj)[mixed_bond]
    mixed_nonmetal = np.where(is_metal[bi], bj, bi)[mixed_bond]

    adsorbed = np.zeros(n, dtype=bool)
    held = np.zeros(n, dtype=bool)  # molecules bonded to the surface through a metal atom
    touches_metal = np.zeros(n, dtype=bool)
    touches_metal[mixed_nonmetal] = True
    for frag in connected_components(n, bi[nonmetal_bond], bj[nonmetal_bond]):
        if is_metal[frag[0]]:
            continue
        if not touches_metal[frag].any():
            adsorbed[frag] = True
        elif _is_chemisorbed_molecule([syms[k] for k in frag]):
            held[frag] = True

    touches_nonmetal = np.zeros(n, dtype=bool)
    touches_nonmetal[mixed_metal] = True
    # A thin metal slab under a full monolayer has most metal atoms touching a molecule, but each only a few times;
    # a carbonate or M-N-C metal is surrounded by four or more.
    contacts = np.unique(mixed_metal * n + mixed_nonmetal) // n
    in_lattice = np.bincount(contacts, minlength=n) >= 4
    in_lattice[mixed_metal[~held[mixed_nonmetal]]] = True
    metallic = float(np.mean(in_lattice[is_metal])) <= 0.5
    if metallic:
        adsorbed = ~is_metal
    else:
        # Carbonates, MOFs and M-N-C sheets also have C-containing fragments on metals, but there the fragments
        # *are* the lattice: removing them strips most metal atoms of every nonmetal neighbor.
        still_coordinated = np.zeros(n, dtype=bool)
        still_coordinated[mixed_metal[~held[mixed_nonmetal]]] = True
        if 2 * int(still_coordinated.sum()) >= int(touches_nonmetal.sum()):
            adsorbed |= held

    keep = ~adsorbed[bi] & ~adsorbed[bj]
    slabs = [c for c in connected_components(n, bi[keep], bj[keep]) if is_metal[c].any()]
    return SubstratePartition(np.flatnonzero(adsorbed), slabs, metallic)


def _is_laterally_extended(frac: np.ndarray, heights: np.ndarray) -> bool:
    """True when atoms cover the cell along a and b with no hole wider than 5 A or 40% of the cell."""
    for axis in (0, 1):
        f = np.sort(np.mod(frac[:, axis], 1.0))
        hole = float(np.max(np.diff(f, append=f[0] + 1.0))) * float(heights[axis])
        if hole > max(5.0, 0.4 * float(heights[axis])):
            return False
    return True


def extended_slabs(part: SubstratePartition, positions: np.ndarray, cell: np.ndarray | None) -> list[np.ndarray]:
    """Substrate components that span the cell laterally, leaving out clusters, adatoms and loose ions."""
    from atmos_studio.core.diagnostics import _cell_info

    cell_arr, _pbc, valid, _det, heights = _cell_info({"has_cell": cell is not None, "cell": cell})
    if not valid or cell_arr is None:
        return []
    frac = positions @ np.linalg.inv(cell_arr)
    return [s for s in part.slabs if _is_laterally_extended(frac[s], heights)]


def detect_adsorbate_indices(
    symbols: Sequence[str], positions: Any, *, cell: Any = None, pbc: Sequence[bool] = (True, True, True)
) -> set[int]:
    """Adsorbate atoms by connectivity, or by height on a metal slab or when there is no metal/nonmetal contrast."""
    from atmos_studio.core.measurements import auto_detect_adsorbate_indices

    syms = [str(s) for s in symbols]
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    if len(pos) == len(syms) and np.all(np.isfinite(pos)):
        cell_arr = np.asarray(cell, dtype=np.float64) if cell is not None else None
        part = partition_adsorbates(syms, pos, cell=cell_arr, pbc=pbc)
        if part is not None and (not part.metallic or detect_confined_sandwich(part, pos, cell_arr, pbc) is not None):
            return set(part.adsorbates.tolist())
    return auto_detect_adsorbate_indices(syms, pos)


def _lift_above_vacuum(positions: np.ndarray, cell: np.ndarray, vacuum_end: float) -> np.ndarray:
    """z measured upward from the first atom above the c vacuum, continuous through the cell face."""
    frac_c = (positions @ np.linalg.inv(cell))[:, 2]
    rise = np.mod(frac_c - vacuum_end + 1e-3, 1.0)
    first = int(np.argmin(rise))
    return positions[:, 2] + np.round(rise - rise[first] + frac_c[first] - frac_c) * float(cell[2, 2])


def surface_top_z(positions: np.ndarray, atoms: np.ndarray, cell: np.ndarray | None, pbc: Sequence[bool]) -> float:
    """z, as drawn, of the uppermost of ``atoms``.

    When a slab crosses the cell face along c, its bottom layer has the largest raw z, so the order is taken
    upward from the vacuum instead.
    """
    from atmos_studio.core.diagnostics import _cell_info, _compute_axis_vacuum_gaps

    order = positions[:, 2]
    cell_arr, pbc_arr, valid, _det, heights = _cell_info({"has_cell": cell is not None, "cell": cell, "pbc": pbc})
    if valid and cell_arr is not None and pbc_arr[2]:
        gap = _compute_axis_vacuum_gaps(positions, cell_arr, valid, heights, pbc=pbc_arr)[2]
        if gap["is_vacuum"]:
            order = _lift_above_vacuum(positions, cell_arr, gap["gap_frac_bounds"][1])
    return float(positions[atoms[int(np.argmax(order[atoms]))], 2])


def detect_confined_sandwich(
    part: SubstratePartition, positions: np.ndarray, cell: np.ndarray | None, pbc: Sequence[bool]
) -> dict[str, Any] | None:
    """JSON summary of :func:`find_sandwich`, or ``None``."""
    found = find_sandwich(part, positions, cell, pbc)
    return found.summary if found is not None else None


def find_sandwich(
    part: SubstratePartition, positions: np.ndarray, cell: np.ndarray | None, pbc: Sequence[bool]
) -> Sandwich | None:
    """Describe two slabs facing each other across a filled gap, with a single vacuum along c; else ``None``.

    Heights are along z and continuous through the cell boundary, so a wrapped slab still reports one range.
    """
    # shortcut: exactly two connected slabs, so a stack of van der Waals layers is not recognized as one slab;
    # merge touching components first if layered-oxide or MoS2 walls are needed.
    if cell is None or len(part.adsorbates) == 0:
        return None
    from atmos_studio.core.diagnostics import _cell_info, _compute_axis_vacuum_gaps

    slabs = extended_slabs(part, positions, cell)
    if len(slabs) != 2:
        return None
    cell_arr, pbc_arr, valid, _det, heights = _cell_info({"has_cell": True, "cell": cell, "pbc": pbc})
    if cell_arr is None:
        return None
    gaps = _compute_axis_vacuum_gaps(positions, cell_arr, valid, heights, pbc=pbc_arr)
    # Nothing repeats across an open c boundary, so there the two slabs need no vacuum between images.
    if [g["axis"] for g in gaps if g["is_vacuum"]] != ([2] if pbc_arr[2] else []):
        return None

    z = np.array(positions[:, 2], dtype=np.float64)
    if pbc_arr[2]:
        z = _lift_above_vacuum(positions, cell_arr, gaps[2]["gap_frac_bounds"][1])

    bottom, top = sorted(slabs, key=lambda s: float(np.mean(z[s])))
    # Report heights in the cell image where the lower slab's top is actually drawn.
    surface_atom = bottom[int(np.argmax(z[bottom]))]
    z += float(positions[surface_atom, 2]) - z[surface_atom]
    z_ads = z[part.adsorbates]
    between = part.adsorbates[(z_ads > float(np.mean(z[bottom]))) & (z_ads < float(np.mean(z[top])))]
    inter_slab_gap = float(np.min(z[top]) - np.max(z[bottom]))
    if len(between) == 0 or inter_slab_gap <= 0.0:
        return None

    def _range(idx: np.ndarray) -> list[float]:
        return [round(float(np.min(z[idx])), 3), round(float(np.max(z[idx])), 3)]

    summary = {
        "motif": "confined_sandwich",
        "bottom_slab_z_range": _range(bottom),
        "top_slab_z_range": _range(top),
        "confined_z_range": _range(between),
        "inter_slab_gap_A": round(inter_slab_gap, 3),
    }
    return Sandwich(bottom, top, summary)


def adsorbate_index_fields(indices: Sequence[int], symbols: Sequence[str]) -> dict[str, Any]:
    """JSON fields for an adsorbate set: the full list up to 128 atoms, else a capped list plus lossless ranges."""
    from atmos_studio.core.project import hill_formula

    idx = sorted(int(i) for i in indices)
    truncated = len(idx) > MAX_LISTED_INDICES
    out: dict[str, Any] = {
        "adsorbate_indices": idx[:MAX_LISTED_INDICES],
        "adsorbate_count": len(idx),
        "adsorbate_formula": hill_formula(symbols[i] for i in idx),
        "adsorbate_indices_truncated": truncated,
    }
    if truncated:
        arr = np.asarray(idx, dtype=np.int64)
        runs = np.split(arr, np.flatnonzero(np.diff(arr) != 1) + 1)
        out["adsorbate_index_ranges"] = [[int(r[0]), int(r[-1])] for r in runs]
    return out


def expand_adsorbate_indices(geometry: dict[str, Any]) -> list[int]:
    """Full adsorbate index list from a diagnostics ``geometry`` block, whether or not it was truncated."""
    ranges = geometry.get("adsorbate_index_ranges")
    if ranges:
        return [i for lo, hi in ranges for i in range(int(lo), int(hi) + 1)]
    return [int(i) for i in geometry.get("adsorbate_indices", [])]
