"""Surface cuts that keep the crystal as it is: the requested side up, never a mirror image.

ASE ``surface()`` picks an integer basis for the slab and then maps it onto x, y and +z. For many
indices, and for left-handed input cells, that map is a reflection or puts (-h -k -l) on top. This
matters for chiral and polar crystals. ``surface_basis`` starts from the basis ASE would use and flips
single vectors only where needed, so every cut that was right stays exactly the same.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _ext_gcd(a: int, b: int) -> tuple[int, int]:
    if b == 0:
        return 1, 0
    if a % b == 0:
        return 0, 1
    x, y = _ext_gcd(b, a % b)
    return y, x - y * (a // b)


def _ase_basis(cell: np.ndarray, hkl: Sequence[int], tol: float) -> np.ndarray:
    """Integer basis (c1, c2 in the plane, c3 out of it) used by ``ase.build.surface``."""
    h, k, l = (int(v) for v in hkl)
    if [h, k, l].count(0) == 2:
        rows = {0: [(0, 1, 0), (0, 0, 1), (1, 0, 0)], 1: [(0, 0, 1), (1, 0, 0), (0, 1, 0)], 2: [(1, 0, 0), (0, 1, 0), (0, 0, 1)]}
        return np.array(rows[next(ax for ax, v in enumerate((h, k, l)) if v)])
    p, q = _ext_gcd(k, l)
    a1, a2, a3 = cell
    along = l * a2 - k * a3
    k1 = float(np.dot(p * (k * a1 - h * a2) + q * (l * a1 - h * a3), along))
    k2 = float(np.dot(l * (k * a1 - h * a2) - k * (l * a1 - h * a3), along))
    if abs(k2) > tol:
        i = -int(round(k1 / k2))
        p, q = p + i * l, q - i * k
    a, b = _ext_gcd(p * k + q * l, h)
    g = math.gcd(k, l)
    return np.array([(p * k + q * l, -p * h, -q * h), (0, l // g, -k // g), (b, a * p, a * q)])


def surface_basis(cell: Any, hkl: Sequence[int], *, tol: float = 1e-10) -> tuple[np.ndarray, bool]:
    """Slab basis for the coprime ``hkl`` and whether it differs from the one ASE would use."""
    cell = np.asarray(cell, dtype=np.float64)
    basis = _ase_basis(cell, hkl, tol)
    fixed = basis.copy()
    if int(fixed[2] @ np.asarray(hkl, dtype=np.int64)) < 0:
        fixed[2] = -fixed[2]  # stack towards (h k l), not away from it
    if float(np.linalg.det(fixed @ cell)) < 0.0:
        fixed[1] = -fixed[1]
    return fixed, not np.array_equal(fixed, basis)


def cut_surface(bulk: Any, basis: Any, layers: int, *, vacuum: float | None = None, tol: float = 1e-10, periodic: bool = False) -> Any:
    """``ase.build.surface`` for a given slab ``basis``; ``vacuum`` is added on each side."""
    from ase.build.general_surface import build

    slab = build(bulk, np.asarray(basis, dtype=np.int64), layers, tol, periodic)
    if vacuum is not None:
        slab.center(vacuum=vacuum, axis=2)
    return slab
