"""Lightweight periodic boundary condition helpers (pure Python + NumPy, zero heavy imports)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Sequence

import numpy as np


def reduce_basis(vecs: np.ndarray) -> np.ndarray:
    """Pairwise Lagrange-Gauss size reduction of 1–3 lattice vectors for sheared-cell PBC."""
    b = np.array(vecs, dtype=float, copy=True)
    m = len(b)
    if m <= 1:
        return b
    for _ in range(32):
        changed = False
        for i in range(m):
            for j in range(m):
                if i == j:
                    continue
                denom = float(np.dot(b[j], b[j]))
                if denom <= 1e-18:
                    continue
                mu = round(float(np.dot(b[i], b[j]) / denom))
                if mu != 0:
                    b[i] = b[i] - mu * b[j]
                    changed = True
        if not changed:
            break
    return b


def image_shifts(cell: np.ndarray | None, pbc: Sequence[bool], *, radius: float | None = None) -> np.ndarray:
    """Cartesian lattice translations covering ``radius`` (or ``-1..1``) on the reduced periodic basis."""
    if cell is None or not any(pbc):
        return np.zeros((1, 3))
    periodic = np.array(pbc, dtype=bool)
    basis = reduce_basis(cell[periodic])
    if radius is None:
        ranges = [(-1, 0, 1)] * len(basis)
    else:
        gram = basis @ basis.T
        try:
            ginv = np.linalg.inv(gram)
            spacings = [1.0 / max(math.sqrt(max(float(ginv[k, k]), 1e-18)), 1e-9) for k in range(len(basis))]
        except np.linalg.LinAlgError:
            spacings = [max(float(np.linalg.norm(basis[k])), 1e-6) for k in range(len(basis))]
        ranges = []
        for sp in spacings:
            n_max = max(1, min(6, int(math.ceil(float(radius) / sp))))
            ranges.append(tuple(range(-n_max, n_max + 1)))
    return np.array(list(itertools.product(*ranges)), dtype=float) @ basis


def mic(vectors: Any, cell: np.ndarray | None, pbc: Sequence[bool]) -> np.ndarray:
    """Minimum-image form of displacement ``vectors`` (shape ``(3,)`` or ``(..., 3)``)."""
    v = np.array(vectors, dtype=float)
    if cell is None or not any(pbc):
        return v
    flat = v.reshape(-1, 3)
    periodic = np.array(pbc, dtype=bool)
    basis = reduce_basis(cell[periodic])
    # Project strictly onto the periodic subspace so tilted non-periodic cell vectors never leak lateral shifts
    gram = basis @ basis.T
    try:
        ginv = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        return v
    coords = flat @ basis.T @ ginv
    rem = flat - np.round(coords) @ basis
    shifts = image_shifts(cell, pbc)
    cand = rem[:, None, :] + shifts[None, :, :]
    best = np.argmin(np.einsum("ijk,ijk->ij", cand, cand), axis=1)
    return cand[np.arange(len(flat)), best].reshape(v.shape)
