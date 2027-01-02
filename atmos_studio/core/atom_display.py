"""Per-atom display options for large molecular systems, shared by ``look``, ``compose`` and ``render``.

Options become the neutral dict's ``alphas``, ``radius_scales`` and ``color_by_colors``, which the Pillow,
OpenGL and Cycles renderers already read. Atoms are never removed and coordinates never change, so indices,
diagnostics and measurements stay valid.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np

COLOR_BY_MODES: tuple[str, ...] = ("element", "lammps_type", "mol_id")
UNITED_ATOM_CARBON_SCALE = 1.6
HIDDEN_ALPHA = 0.01  # the renderers skip atoms at or below this opacity
# Paul Tol "muted" plus three spaced tones: colorblind-safe, and enough for typical force-field type counts.
CATEGORY_COLORS: tuple[str, ...] = (
    "#6699CC", "#CC6677", "#117733", "#DDCC77", "#332288", "#44AA99",
    "#882255", "#999933", "#AA4499", "#88CCEE", "#6B7280", "#994455",
)  # fmt: skip


class AtomDisplayError(ValueError):
    """A display option is invalid, or does not fit the structure."""


@dataclass(frozen=True)
class AtomDisplay:
    """Display options. ``slice_z`` is ``none``, ``auto`` (hide a sandwich's top slab) or ``ZMIN:ZMAX``."""

    hide_h: bool = False
    h_scale: float | None = None
    color_by: str | None = None
    united_atom: bool = False
    slice_z: str = "none"

    def __post_init__(self) -> None:
        if self.h_scale is not None and not (math.isfinite(self.h_scale) and 0.15 <= self.h_scale <= 3.0):
            raise AtomDisplayError(f"h_scale must be between 0.15 and 3, got {self.h_scale!r}")
        if self.color_by is not None and self.color_by not in COLOR_BY_MODES:
            raise AtomDisplayError(f"Unsupported color_by {self.color_by!r}; expected one of {', '.join(COLOR_BY_MODES)}")
        parse_slice_z(self.slice_z)

    def to_args(self) -> list[str]:
        """``atmos render`` flags that reproduce these options."""
        args: list[str] = []
        if self.united_atom:
            args.append("--united-atom")
        if self.hide_h:
            args.append("--hide-h")
        if self.h_scale is not None:
            args += ["--h-scale", f"{self.h_scale:g}"]
        if self.color_by is not None:
            args += ["--color-by", self.color_by]
        if self.slice_z != "none":
            args += [f"--slice-z={self.slice_z}"] if self.slice_z.startswith("-") else ["--slice-z", self.slice_z]
        return args


def atom_display_kwargs(args: Mapping[str, Any], *, slice_default: str = "none") -> dict[str, Any]:
    """``AtomDisplay`` keyword arguments from parsed CLI options or MCP arguments; missing ones get the default."""
    h_scale = args.get("h_scale")
    return {
        "hide_h": bool(args.get("hide_h")),
        "h_scale": float(h_scale) if h_scale is not None else None,
        "color_by": str(args["color_by"]).strip().lower() if args.get("color_by") else None,
        "united_atom": bool(args.get("united_atom")),
        "slice_z": str(args.get("slice_z") or slice_default).strip().lower(),
    }


def parse_slice_z(val: str) -> tuple[float, float] | str:
    """``"none"``, ``"auto"`` or the ``(zmin, zmax)`` window to keep, in Angstrom."""
    text = str(val).strip().lower()
    if text in ("none", "auto"):
        return text
    try:
        lo, hi = (float(tok) for tok in text.split(":"))
    except ValueError as exc:
        raise AtomDisplayError(f"Invalid --slice-z value: {val!r} (expected auto, none or ZMIN:ZMAX)") from exc
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise AtomDisplayError(f"Invalid --slice-z window {val!r}: ZMIN must be below ZMAX")
    return lo, hi


def _arrays(neutral: dict[str, Any]) -> tuple[list[str], np.ndarray, np.ndarray | None, Any]:
    """Symbols, positions, cell and PBC of the real atoms; a ghost reference overlay is left out."""
    n = neutral.get("ghost_start_index")
    syms = [str(s) for s in neutral.get("symbols", [])][:n]
    pos = np.asarray(neutral.get("positions", []), dtype=np.float64).reshape(-1, 3)[:n]
    cell = np.asarray(neutral["cell"], dtype=np.float64) if neutral.get("has_cell") else None
    return syms, pos, cell, neutral.get("pbc") or (True, True, True)


_UNSET = object()


def _partition_if_finite(syms: list[str], pos: np.ndarray, cell: Any, pbc: Any) -> Any:
    from atmos_studio.core.adsorbates import partition_adsorbates

    if len(pos) != len(syms) or not np.all(np.isfinite(pos)):
        return None
    return partition_adsorbates(syms, pos, cell=cell, pbc=pbc)


def top_slab_indices(neutral: dict[str, Any], *, _part: Any = _UNSET) -> np.ndarray:
    """Atoms of the upper slab of a confined sandwich; empty when the structure is not one."""
    from atmos_studio.core.adsorbates import find_sandwich

    syms, pos, cell, pbc = _arrays(neutral)
    part = _partition_if_finite(syms, pos, cell, pbc) if _part is _UNSET else _part
    found = find_sandwich(part, pos, cell, pbc) if part is not None else None
    return found.top if found is not None else np.empty(0, dtype=np.int64)


def _non_substrate_atoms(neutral: dict[str, Any], *, _part: Any = _UNSET) -> set[int]:
    """Atoms that get category colors: everything, or only the adsorbates when there is a metal-containing substrate."""
    from atmos_studio.core.adsorbates import detect_confined_sandwich, extended_slabs
    from atmos_studio.core.measurements import auto_detect_adsorbate_indices
    from atmos_studio.elements import METAL_ELEMENTS

    syms, pos, cell, pbc = _arrays(neutral)
    everything = set(range(len(syms)))
    is_metal = np.array([s in METAL_ELEMENTS for s in syms], dtype=bool)
    if not is_metal.any() or len(pos) != len(syms) or not np.all(np.isfinite(pos)):
        return everything
    part = _partition_if_finite(syms, pos, cell, pbc) if _part is _UNSET else _part
    # Dissolved ions such as Na+ are not a substrate; the height rule would color only the molecules above them.
    if part is not None and all(is_metal[s].sum() == 1 for s in part.slabs) and not extended_slabs(part, pos, cell):
        return everything
    if part is not None and (not part.metallic or detect_confined_sandwich(part, pos, cell, pbc) is not None):
        found = set(part.adsorbates.tolist())
    else:
        found = auto_detect_adsorbate_indices(syms, pos)
    # An all-metal slab has no adsorbate, but the height rule then still returns its top layers.
    return {i for i in found if syms[i] not in METAL_ELEMENTS}


def _color_by_type(
    neutral: dict[str, Any], syms: list[str], alphas: np.ndarray, *, _part: Any = _UNSET
) -> tuple[list[str | None], list[str], dict[str, Any]]:
    types = (neutral.get("scalars") or {}).get("type")
    types = (types or [])[: len(syms)]
    if len(types) < len(syms) or any(t is None for t in types):
        raise AtomDisplayError("color_by='lammps_type' needs LAMMPS atom types, which this file does not have")
    colors: list[str | None] = [None] * len(syms)
    labels = [""] * len(syms)
    legend: dict[int, dict[str, Any]] = {}
    for i in sorted(_non_substrate_atoms(neutral, _part=_part)):
        t = int(types[i])
        # Keyed on the type number itself, so a type keeps its color across files and panels.
        colors[i] = CATEGORY_COLORS[(t - 1) % len(CATEGORY_COLORS)]
        if alphas[i] > HIDDEN_ALPHA:
            labels[i] = f"{syms[i]} ({t})"
            entry = legend.setdefault(t, {"element": syms[i], "color": colors[i], "count": 0})
            entry["count"] += 1
    return colors, labels, {"mode": "lammps_type", "types": {str(t): legend[t] for t in sorted(legend)}}


def _color_by_molecule(
    neutral: dict[str, Any], syms: list[str], bonds: Any, *, _part: Any = _UNSET
) -> tuple[list[str | None], list[str], dict[str, Any]]:
    from atmos_studio.core.analysis import _extract_mol_ids
    from atmos_studio.core.topology import connected_components

    n = len(syms)
    members = _non_substrate_atoms(neutral, _part=_part)
    groups: list[list[int]] = []
    raw = neutral.get("scalars") or {}
    mol_ids = _extract_mol_ids({"scalars": {k: raw[k][:n] for k in ("mol_id", "mol", "mol-id") if raw.get(k)}}, n)
    if mol_ids is not None:
        by_id: dict[tuple[int, int], list[int]] = {}
        for i in sorted(members):
            # LAMMPS gives all unbonded ions mol 0, so each of those is its own molecule.
            by_id.setdefault((mol_ids[i], i if mol_ids[i] == 0 else -1), []).append(i)
        groups = [by_id[m] for m in sorted(by_id)]
    elif members:
        inside = np.zeros(n, dtype=bool)
        inside[list(members)] = True
        keep = inside[bonds[0]] & inside[bonds[1]]
        comps = connected_components(n, bonds[0][keep], bonds[1][keep])
        groups = [c.tolist() for c in comps if inside[c[0]]]
    colors: list[str | None] = [None] * n
    labels = [""] * n
    for k, group in enumerate(groups):
        for i in group:
            colors[i] = CATEGORY_COLORS[k % len(CATEGORY_COLORS)]
            labels[i] = f"Mol {k + 1}"
    return colors, labels, {
        "mode": "mol_id",
        "source": "lammps_mol" if mol_ids is not None else "bonds",
        "molecules": len(groups),
    }


def drop_sliced_polyhedra(neutral: dict[str, Any]) -> None:
    """Remove coordination polyhedra whose center atom was hidden by ``slice_z``."""
    if neutral.get("sliced_atoms") and neutral.get("polyhedra"):
        cut = set(neutral["sliced_atoms"])
        neutral["polyhedra"] = [p for p in neutral["polyhedra"] if p.get("center") not in cut]


def _hydrogens_on_carbon(syms: list[str], pos: np.ndarray, cell: Any, bonds: Any) -> np.ndarray:
    """Mask of H atoms bonded to carbon."""
    from atmos_studio.core.adsorbates import bonded_pairs

    sym = np.array(syms)
    h_mask = np.zeros(len(syms), dtype=bool)

    def _mark(a: np.ndarray, b: np.ndarray, only: np.ndarray) -> None:
        ch = (sym[a] == "H") & (sym[b] == "C") & only[a]
        h_mask[a[ch]] = True

    everyone = np.ones(len(syms), dtype=bool)
    _mark(*bonds, everyone)
    _mark(*bonds[::-1], everyone)
    lone = sym == "H"
    lone[np.concatenate(bonds)] = False
    if lone.any() and cell is not None:
        # --boundary cuts molecules and turns periodicity off, which leaves H atoms whose carbon is now drawn
        # one cell away. Look for it there.
        wrapped = bonded_pairs(syms, pos, cell=cell, pbc=(True, True, True))
        _mark(*wrapped, lone)
        _mark(*wrapped[::-1], lone)
    return h_mask


def apply_atom_display(neutral: dict[str, Any], opts: AtomDisplay | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a shallow copy of ``neutral`` carrying ``opts``, plus a JSON summary of what was changed."""
    if opts is None or opts == AtomDisplay() or not neutral.get("symbols"):
        return neutral, {}
    from atmos_studio.core.adsorbates import bonded_pairs

    syms, pos, cell, pbc = _arrays(neutral)
    n = len(syms)
    n_total = len(neutral["symbols"])
    ghosts = [None] * (n_total - n)
    out = dict(neutral)
    info: dict[str, Any] = {}

    def _per_atom(key: str) -> np.ndarray:
        raw = neutral.get(key)
        return np.array(raw, dtype=np.float64) if isinstance(raw, list) and len(raw) == n_total else np.ones(n_total)

    alphas, scales = _per_atom("alphas"), _per_atom("radius_scales")
    is_h = np.array([s == "H" for s in syms] + [False] * len(ghosts), dtype=bool)
    is_c = np.array([s == "C" for s in syms], dtype=bool)

    color_by = opts.color_by
    if opts.united_atom and color_by is None:
        types = (neutral.get("scalars") or {}).get("type")
        carbon_types = {t for t, c in zip(types, is_c) if c and t is not None} if types else set()
        color_by = "lammps_type" if len(carbon_types) > 1 else "mol_id"
    hide_h = opts.hide_h or opts.united_atom
    bonds = bonded_pairs(syms, pos, cell=cell, pbc=pbc) if hide_h or color_by == "mol_id" else None

    if hide_h:
        h_mask = _hydrogens_on_carbon(syms, pos, cell, bonds)
        alphas[:n][h_mask] = 0.0
        info["hidden_h"] = int(np.count_nonzero(h_mask))
        if opts.united_atom:
            scales[:n][is_c] *= UNITED_ATOM_CARBON_SCALE
    if opts.h_scale is not None:
        scales[is_h] *= opts.h_scale

    window = parse_slice_z(opts.slice_z)
    shared_part: Any = _UNSET
    if window == "auto" or color_by in ("lammps_type", "mol_id"):
        if window == "auto":
            shared_part = _partition_if_finite(syms, pos, cell, pbc)
    if window != "none":
        if window == "auto":
            cut = np.zeros(n, dtype=bool)
            cut[top_slab_indices(neutral, _part=shared_part)] = True
        else:
            cut = (pos[:, 2] < window[0]) | (pos[:, 2] > window[1])
        if cut.all():
            span = f"{pos[:, 2].min():.2f}:{pos[:, 2].max():.2f}"
            raise AtomDisplayError(f"--slice-z {opts.slice_z} hides every atom (z spans {span})")
        alphas[:n][cut] = 0.0
        info["sliced_atoms"] = int(np.count_nonzero(cut))
        out["sliced_atoms"] = np.flatnonzero(cut).tolist()
        drop_sliced_polyhedra(out)

    out["alphas"] = alphas.tolist()
    out["radius_scales"] = scales.tolist()
    if color_by in ("lammps_type", "mol_id"):
        colors, labels, info["color_by"] = (
            _color_by_type(neutral, syms, alphas, _part=shared_part)
            if color_by == "lammps_type"
            else _color_by_molecule(neutral, syms, bonds, _part=shared_part)
        )
        out["color_by_colors"] = colors + ghosts
        out["legend_labels"] = labels + [""] * len(ghosts)
        out.pop("color_by", None)  # a previous column's colorbar no longer describes these colors
    elif color_by == "element":
        out.pop("color_by_colors", None)
        out.pop("color_by", None)
    return out, info
