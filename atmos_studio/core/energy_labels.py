"""Energy and force labels of a structure dict: which edits invalidate them and how they scale.

A total energy, per-atom energies and forces describe one exact structure. Training data and
reports read them back from exported files, so they must be removed or rescaled whenever the atoms
or the cell change. This module imports NumPy only.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np



def label_kind(key: Any) -> str | None:
    """``"energy"`` (total), ``"atom"`` (per atom) or ``"tensor"`` for a label name, else ``None``.

    Training sets prefix their labels (``REF_energy``, ``dft_forces``); case and such prefixes are ignored.
    """
    if key == "E":
        return "energy"
    name = str(key).lower()
    for prefix in ("ref_", "dft_", "mace_"):
        name = name.removeprefix(prefix)
    if name in ("energy", "energy_ev", "free_energy", "potential_energy", "total_energy"):
        return "energy"
    if name in ("force", "forces", "energies", "local_energy", "pe", "c_pe"):
        return "atom"
    return "tensor" if name in ("stress", "virial", "virials") else None


# Set on a displayed structure whose atoms are only part of the computed one (cut, cropped, fractional boundary).
# Its forces stay available for display, but exports leave them out.
DETACHED_KEY = "labels_detached"


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _without_labels(container: Any) -> Any:
    if not isinstance(container, Mapping) or not any(label_kind(k) for k in container):
        return container
    return {k: v for k, v in container.items() if not label_kind(k)}


def has_labels(structure: Mapping[str, Any]) -> bool:
    """True when ``structure`` carries a total energy, per-atom energies or forces."""
    if structure.get("forces") is not None or any(label_kind(k) == "energy" and _is_number(v) for k, v in structure.items()):
        return True
    nested = (structure.get("vectors"), structure.get("scalars"))
    return any(isinstance(c, Mapping) and any(label_kind(k) for k in c) for c in nested)


def drop_total_energy(out: dict[str, Any]) -> None:
    """Remove the total energy and stress from ``out`` (nested ``info`` included); per-atom data stays."""
    for key in [k for k in out if label_kind(k) in ("energy", "tensor")]:
        del out[key]
    if "info" in out:
        out["info"] = _without_labels(out["info"])


def drop_labels(out: dict[str, Any]) -> None:
    """Remove energies, stress and forces from ``out``; nested dicts are copied, never changed in place."""
    drop_total_energy(out)
    out.pop(DETACHED_KEY, None)
    out.pop("forces", None)
    for container in ("vectors", "scalars"):
        if container in out:
            kept = _without_labels(out[container])
            if kept:
                out[container] = kept
            else:
                out.pop(container)


def _scaled(container: Mapping[str, Any], factor: int) -> dict[str, Any]:
    return {
        k: float(v) * factor if label_kind(k) == "energy" and _is_number(v) else v
        for k, v in container.items()
        if "virial" not in str(k).lower()
    }


def scale_total_energy(out: dict[str, Any], factor: int) -> None:
    """Multiply the total energy by ``factor`` for a supercell of ``factor`` periodic copies.

    Forces, per-atom energies and the stress of a periodic supercell equal those of its unit cell.
    """
    if factor == 1:
        return
    scaled = _scaled(out, factor)
    for key in [k for k in out if k not in scaled]:
        del out[key]
    out.update(scaled)
    if isinstance(out.get("info"), Mapping):
        out["info"] = _scaled(out["info"], factor)


def detach_labels(out: dict[str, Any]) -> None:
    """Mark ``out`` as a part of the computed structure: no total energy, forces for display only."""
    if has_labels(out):
        drop_total_energy(out)
        out[DETACHED_KEY] = True


def repeats_periodic_axes_only(matrix: Any, pbc: Sequence[bool]) -> bool:
    """True when the supercell ``matrix`` leaves every non-periodic axis as it is."""
    m = np.asarray(matrix, dtype=np.int64).reshape(3, 3)
    unit = np.eye(3, dtype=np.int64)
    return all(
        bool(pbc[k]) or (np.array_equal(m[k], unit[k]) and np.array_equal(m[:, k], unit[:, k])) for k in range(3)
    )
