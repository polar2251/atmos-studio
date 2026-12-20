"""Quick relaxation and SMILES → 3D in a separate Python process.

RDKit and the torch-based MACE potential are never imported by ATMOS itself. :func:`run_relax_worker` starts this file as a script under a chosen
interpreter (the current one, or a conda/venv Python when ATMOS runs frozen), writes one JSON request
to its stdin and reads one JSON reply from its stdout; progress events arrive as JSON lines on stderr.

Only the standard library is imported at module level, so the worker also runs under a Python that
has no ``atmos_studio`` installed: ``python path/to/relax_worker.py`` and
``python -m atmos_studio.core.relax_worker`` behave the same.

Relax results carry ``op_params`` for the ``set_positions`` journal op. They hold explicit
coordinates, so a saved project replays on machines without RDKit or torch.
"""

from __future__ import annotations

import os
import sys


def _same_dir(a: str, b: str) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


if __name__ == "__main__" and sys.path and _same_dir(sys.path[0] or os.curdir, os.path.dirname(os.path.abspath(__file__))):
    # Started as a script: sibling modules (profile.py, config.py, ...) must not shadow stdlib or backend imports.
    del sys.path[0]

import ast
from collections import deque
from dataclasses import dataclass, field
import importlib
import importlib.util
import functools
import itertools
import json
import math
from pathlib import Path
import pickle
import queue
import shutil
import signal
import subprocess
import threading
import time
import traceback
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

RELAX_BACKENDS: Mapping[str, str] = MappingProxyType({
    "declash": "Declash (soft spheres)",
    "rdkit_mmff": "RDKit MMFF94",
    "rdkit_uff": "RDKit UFF",
    "ase_emt": "ASE EMT",
    "mace": "MACE",
})
MLIP_BACKENDS: tuple[str, ...] = ("mace",)
DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
OPTIMIZERS: tuple[str, ...] = ("bfgs", "lbfgs")
SMILES_OPTIMIZERS: tuple[str, ...] = ("mmff94", "uff", "none")
MACE_DTYPES: tuple[str, ...] = ("auto", "float64", "float32")
CUEQ_MODES: tuple[str, ...] = ("auto", "on", "off")
# (value of the ``model`` option, label); every name is known to mace-torch 0.3.15
MACE_FOUNDATION_MODELS: tuple[tuple[str, str], ...] = (
    ("mp:medium", "MACE-MP-0 medium"),
    ("mp:small", "MACE-MP-0 small"),
    ("mp:large", "MACE-MP-0 large"),
    ("mp:medium-mpa-0", "MACE-MPA-0"),
    ("mp:medium-omat-0", "MACE-OMAT-0"),
    ("mp:mace-matpes-r2scan-0", "MACE-MatPES-r2SCAN-0"),
    ("off:small", "MACE-OFF23 small (organic)"),
    ("off:medium", "MACE-OFF23 medium (organic)"),
)
DEFAULT_MACE_MODEL = "mp:medium"
MACE_MODEL_SUFFIXES: tuple[str, ...] = (".model", ".pt", ".pth")
_MACE_OFF_NAMES = ("small", "medium", "large")
EMT_ELEMENTS = frozenset({"H", "C", "N", "O", "Al", "Ni", "Cu", "Pd", "Ag", "Pt", "Au"})
ERROR_KINDS: tuple[str, ...] = ("missing_backend", "invalid_input", "cancelled", "timeout", "worker_failed", "bad_python")

_KCAL_MOL_TO_EV = 0.0433641043
_DECLASH_MIN_RATIO = 0.78  # same defaults as molecular_builder.plan_declash
_DECLASH_MAX_DISP = 0.8
_DEFAULT_COVALENT_RADIUS = 0.75
_MOVED_TOL = 1e-9  # Å
_RDKIT_CHUNK = 50  # force-field iterations between progress reports
_POLL_S = 0.05
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# Index = atomic number (0 is a placeholder), so the worker maps MACE atomic numbers without ase.
_SYMBOLS: tuple[str, ...] = tuple(
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
    "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg "
    "Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og".split()
)


class RelaxWorkerError(RuntimeError):
    """A failed worker request; ``error_kind`` is one of :data:`ERROR_KINDS`."""

    def __init__(self, message: str, *, error_kind: str = "worker_failed") -> None:
        super().__init__(message)
        self.error_kind = error_kind if error_kind in ERROR_KINDS else "worker_failed"


def _invalid(message: str) -> RelaxWorkerError:
    return RelaxWorkerError(message, error_kind="invalid_input")


@dataclass(frozen=True, eq=False)
class WorkerProbeResult:
    """What a Python interpreter offers: ``backends[name] = {"available", "version", "detail"}``."""

    python_executable: str
    python_version: str
    backends: dict[str, dict[str, Any]]
    smiles_to_3d: bool

    def available(self, backend: str) -> bool:
        key = "rdkit" if backend in ("rdkit_mmff", "rdkit_uff") else backend
        return bool(self.backends.get(key, {}).get("available"))


@dataclass(frozen=True, eq=False)
class Smiles3DResult:
    """A 3D molecule embedded from SMILES (all hydrogens explicit, centred on the origin)."""

    smiles: str
    canonical_smiles: str
    formula: str
    symbols: tuple[str, ...]
    positions: tuple[tuple[float, float, float], ...]  # Å
    formal_charge: int
    spin_multiplicity: int
    warning: str | None
    optimizer_used: str  # "mmff94", "uff" or "none"
    energy: float | None  # force-field energy in kcal/mol; None when not optimized


@dataclass(frozen=True, eq=False)
class RelaxResult:
    """Relaxed coordinates; ``op_params`` feed the ``set_positions`` journal op (``None`` if nothing moved)."""

    backend: str
    uids: tuple[int, ...]
    positions: tuple[tuple[float, float, float], ...]  # every atom, after relaxation
    uid_positions: dict[int, tuple[float, float, float]]  # moved atoms only
    moved_indices: tuple[int, ...]
    steps: int
    converged: bool
    energy_ev: float | None
    max_force_ev_a: float | None
    summary: str
    op_params: dict[str, Any] | None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class MaceModelInfo:
    """Metadata of a local MACE checkpoint, read on the CPU in the worker."""

    path: str
    heads: tuple[str, ...]
    default_head: str | None
    dtype: str  # "float32", "float64" or "" when unknown
    r_max: float | None  # Å
    elements: tuple[str, ...]
    mtime: float
    size: int


# ---- Request validation (shared by host and worker) ----


def _plain(value: Any) -> Any:
    """JSON-ready copy: NumPy arrays and scalars become Python values, non-finite floats ``None``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return _plain(value.tolist())
    return value


def _choice(value: Any, options: Sequence[str], name: str, default: str) -> str:
    text = default if value is None else str(value).strip().lower()
    if text not in options:
        raise _invalid(f"{name}: expected one of {', '.join(options)}, got {value!r}")
    return text


def _real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise _invalid(f"{name}: expected a finite number, got {value!r}")
    return float(value)


def _integer(value: Any, name: str, *, minimum: int | None = None, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not value.is_integer()):
        raise _invalid(f"{name}: expected an integer, got {value!r}")
    out = int(value)
    if minimum is not None and out < minimum:
        raise _invalid(f"{name}: must be >= {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise _invalid(f"{name}: must be <= {maximum}, got {out}")
    return out


def _line(value: Any, name: str, *, limit: int = 512) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or len(text) > limit or any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
        raise _invalid(f"{name}: expected a single line of at most {limit} characters, got {value!r}")
    return text


@dataclass(frozen=True)
class _RelaxOptions:
    backend: str
    fmax: float
    max_steps: int
    indices: tuple[int, ...] | None
    model: str | None  # canonical "mp:<name>", "off:<name>" or "file:<path>" for MACE, else None
    device: str
    optimizer: str
    charge: int
    head: str | None = None
    dtype: str = "auto"
    cueq: str = "auto"


def _mace_model_file(value: Any) -> Path:
    text = _line(value, "model")
    path = Path(os.path.expandvars(os.path.expanduser(text or "")))
    if not text or not path.is_file():
        raise _invalid(f"MACE model file not found: {text or '(empty path)'}")
    return path.resolve()


def _mace_model(value: Any) -> str:
    """Canonical MACE ``model`` option.

    ``None`` / ``""`` mean :data:`DEFAULT_MACE_MODEL`; ``mp:<name>`` and ``off:<name>`` pick a foundation
    model, ``file:<path>`` (or a bare path / ``*.model``, ``*.pt``, ``*.pth``) a local checkpoint, and a
    bare name such as ``medium`` means ``mp:medium``.
    """
    text = _line(value or None, "model")
    if text is None:
        return DEFAULT_MACE_MODEL
    prefix, sep, rest = text.partition(":")
    kind = prefix.lower()
    if not (sep and kind in ("mp", "off", "file")):
        looks_like_path = text.lower().endswith(MACE_MODEL_SUFFIXES) or "/" in text or "\\" in text
        kind, rest = ("file", text) if looks_like_path else ("mp", text)
    if kind == "file":
        return f"file:{_mace_model_file(rest.strip())}"
    name = rest.strip()
    if not name or not all(ch.isalnum() or ch in "._-" for ch in name):
        raise _invalid(f"model: invalid MACE foundation model name {rest!r}")
    if kind == "off" and name not in _MACE_OFF_NAMES:
        raise _invalid(f"Unknown MACE-OFF model {name!r}; available: {', '.join(_MACE_OFF_NAMES)}")
    return f"{kind}:{name}"


def _relax_options(request: Mapping[str, Any]) -> _RelaxOptions:
    fmax = _real(request.get("fmax", 0.05), "fmax")
    if fmax <= 0.0:
        raise _invalid(f"fmax: must be > 0, got {fmax!r}")
    raw = request.get("indices")
    indices: tuple[int, ...] | None = None
    if raw is not None:
        if not isinstance(raw, (list, tuple)) or not raw:
            raise _invalid(f"indices: expected a non-empty list of atom indices (or omit it for all atoms), got {raw!r}")
        indices = tuple(dict.fromkeys(_integer(v, f"indices[{k}]", minimum=0) for k, v in enumerate(raw)))
    backend = _choice(request.get("backend"), tuple(RELAX_BACKENDS), "backend", "declash")
    return _RelaxOptions(
        backend=backend,
        fmax=fmax,
        max_steps=_integer(request.get("max_steps", 80), "max_steps", minimum=1, maximum=100_000),
        indices=indices,
        model=_mace_model(request.get("model")) if backend == "mace" else None,
        device=_choice(request.get("device"), DEVICES, "device", "auto"),
        optimizer=_choice(request.get("optimizer"), OPTIMIZERS, "optimizer", "bfgs"),
        charge=_integer(request.get("charge", 0), "charge", minimum=-50, maximum=50),
        head=_line(request.get("head") or None, "head", limit=128),
        dtype=_choice(request.get("dtype"), MACE_DTYPES, "dtype", "auto"),
        cueq=_choice(request.get("cueq"), CUEQ_MODES, "cueq", "auto"),
    )


@dataclass(frozen=True, eq=False)
class _Frame:
    symbols: list[str]
    positions: Any  # (n, 3) float array
    cell: Any  # (3, 3) float array, or None without a usable cell
    pbc: tuple[bool, bool, bool]
    uids: list[int]
    fixed_axes: Any  # (n, 3) bool array, True = frozen along that lattice axis

    @property
    def n(self) -> int:
        return len(self.symbols)


def _has_cell(structure: Mapping[str, Any]) -> bool:
    return bool(structure.get("has_cell", structure.get("cell") is not None))


def _frame(structure: Any, np: Any) -> _Frame:
    """Validated arrays of a neutral structure dict (cell and pbc follow the edit-journal rules)."""
    if not isinstance(structure, Mapping):
        raise _invalid("structure: expected an object with symbols and positions")
    raw_symbols = structure.get("symbols")
    if not isinstance(raw_symbols, (list, tuple)) or not raw_symbols:
        raise _invalid("structure.symbols: expected a non-empty list of element symbols")
    symbols = [str(s).strip() for s in raw_symbols]
    if not all(s.isalpha() and len(s) <= 3 for s in symbols):
        raise _invalid(f"structure.symbols: invalid element symbol in {symbols[:8]!r}")
    n = len(symbols)
    try:
        positions = np.asarray(structure.get("positions"), dtype=float).reshape(n, 3)
    except (TypeError, ValueError) as exc:
        raise _invalid(f"structure.positions: expected {n} rows of [x, y, z]") from exc
    if not np.all(np.isfinite(positions)):
        raise _invalid("structure.positions: coordinates must be finite")
    cell = None
    if _has_cell(structure) and structure.get("cell") is not None:
        try:
            cell = np.asarray(structure["cell"], dtype=float).reshape(3, 3)
        except (TypeError, ValueError) as exc:
            raise _invalid("structure.cell: expected a 3x3 matrix") from exc
        if not np.all(np.isfinite(cell)) or abs(float(np.linalg.det(cell))) <= 1e-12:
            cell = None
    raw_pbc = structure.get("pbc", [cell is not None] * 3)
    if isinstance(raw_pbc, bool):
        raw_pbc = [raw_pbc] * 3
    flags = [bool(raw_pbc[k]) if isinstance(raw_pbc, (list, tuple)) and k < len(raw_pbc) else cell is not None for k in range(3)]
    pbc = (flags[0], flags[1], flags[2]) if cell is not None else (False, False, False)
    raw_uids = structure.get("uids")
    uids = list(range(n))
    if isinstance(raw_uids, (list, tuple)) and len(raw_uids) == n:
        uids = [_integer(u, f"structure.uids[{k}]") for k, u in enumerate(raw_uids)]
        if len(set(uids)) != n:
            raise _invalid("structure.uids: atom uids must be distinct")
    fixed = np.zeros((n, 3), dtype=bool)
    rows = structure.get("fixed_axes")
    if isinstance(rows, (list, tuple)) and len(rows) == n:
        for i, row in enumerate(rows):
            if isinstance(row, (list, tuple)) and len(row) == 3:
                fixed[i] = [bool(v) for v in row]
            elif isinstance(row, bool):
                fixed[i] = row
    return _Frame(symbols, positions, cell, pbc, uids, fixed)


def _selected(frame: _Frame, opts: _RelaxOptions, np: Any) -> Any:
    mask = np.ones(frame.n, dtype=bool)
    if opts.indices is not None:
        bad = [i for i in opts.indices if i >= frame.n]
        if bad:
            raise _invalid(f"indices: atom index {bad[0]} is out of range for {frame.n} atoms")
        mask[:] = False
        mask[list(opts.indices)] = True
    return mask


# ---- Replies ----


def _relax_reply(
    *,
    backend: str,
    uids: Sequence[int],
    final: Sequence[Sequence[float]],
    moved: Sequence[int],
    steps: int,
    converged: bool,
    energy_ev: float | None,
    max_force_ev_a: float | None,
    fmax: float | None,
    summary: str,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rows = [[float(v) for v in row] for row in final]
    moved = [int(i) for i in moved]
    uids = [int(u) for u in uids]
    metadata = _plain({
        "backend": backend,
        "steps": int(steps),
        "converged": bool(converged),
        "fmax": fmax,
        "energy_ev": energy_ev,
        "max_force_ev_a": max_force_ev_a,
        **dict(details or {}),
    })
    op_params = None
    if moved:
        op_params = {
            "uids": [uids[i] for i in moved],
            "positions": [rows[i] for i in moved],
            "source": "declash" if backend == "declash" else f"relax_{backend}",
            "metadata": metadata,
        }
    return {
        "backend": backend,
        "uids": uids,
        "positions": rows,
        "uid_positions": {str(uids[i]): rows[i] for i in moved},
        "moved_indices": moved,
        "steps": int(steps),
        "converged": bool(converged),
        "energy_ev": _plain(energy_ev),
        "max_force_ev_a": _plain(max_force_ev_a),
        "summary": summary,
        "op_params": op_params,
        "metadata": metadata,
    }


def _force_summary(label: str, moved: int, steps: int, converged: bool, energy: float | None, max_force: float | None, fmax: float) -> str:
    text = f"{label}: moved {moved} atom(s) in {steps} step(s)"
    if energy is not None and math.isfinite(energy):
        text += f", E = {energy:.4f} eV"
    if max_force is not None and math.isfinite(max_force):
        text += f", max |F| = {max_force:.3f} eV/Å"
    if not converged:
        text += f"; not converged to fmax {fmax:g} eV/Å"
    return text


def _emit(event: str, **fields: Any) -> None:
    """One progress line on stderr; stdout carries only the final reply."""
    sys.stderr.write(json.dumps({"atmos_event": event, **_plain(fields)}) + "\n")
    sys.stderr.flush()


def _require(module: str, pip_name: str, label: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise RelaxWorkerError(
            f"{label} is not available in {sys.executable} ({exc}). Install it into that environment "
            f"({sys.executable} -m pip install {pip_name}) or choose another Python interpreter.",
            error_kind="missing_backend",
        ) from exc


def _numpy() -> Any:
    return _require("numpy", "numpy", "NumPy")


# ---- Declash (standalone twin of molecular_builder.plan_declash) ----


def _covalent_radii() -> dict[str, float]:
    """``COVALENT_RADII`` read from the sibling ``atmos_studio/elements.py`` without importing the package."""
    path = Path(__file__).resolve().parents[1] / "elements.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise RelaxWorkerError(f"declash needs {path} next to the worker: {exc}", error_kind="worker_failed") from exc
    for node in tree.body:
        target = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign) else None)
        if isinstance(target, ast.Name) and target.id == "COVALENT_RADII" and node.value is not None:
            return {str(k): float(v) for k, v in ast.literal_eval(node.value).items()}
    raise RelaxWorkerError(f"COVALENT_RADII not found in {path}", error_kind="worker_failed")


def _reduce_basis(vecs: Any, np: Any) -> Any:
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


def _image_shifts(frame: _Frame, reach: float, np: Any) -> tuple[Any, Any]:
    """Reduced periodic basis and Cartesian lattice shifts covering ``reach`` (capped per axis)."""
    if frame.cell is None or not any(frame.pbc):
        return np.zeros((0, 3)), np.zeros((1, 3))
    periodic = np.array(frame.pbc, dtype=bool)
    basis = _reduce_basis(frame.cell[periodic], np)
    gram = basis @ basis.T
    try:
        ginv = np.linalg.inv(gram)
        spacings = [1.0 / max(math.sqrt(max(float(ginv[k, k]), 1e-18)), 1e-9) for k in range(len(basis))]
    except np.linalg.LinAlgError:
        spacings = [max(float(np.linalg.norm(basis[k])), 1e-6) for k in range(len(basis))]
    ranges = [range(-max(1, min(6, int(math.ceil(reach / sp)))), max(1, min(6, int(math.ceil(reach / sp)))) + 1) for sp in spacings]
    return basis, np.array(list(itertools.product(*ranges)), dtype=float) @ basis


def _declash_standalone(frame: _Frame, opts: _RelaxOptions, np: Any) -> dict[str, Any]:
    """Soft-sphere clash relief with the algorithm and defaults of ``plan_declash``."""
    table = _covalent_radii()
    radii = np.array([table.get(s, _DEFAULT_COVALENT_RADIUS) for s in frame.symbols], dtype=float)
    mobile = _selected(frame, opts, np) & ~frame.fixed_axes.any(axis=1)
    if not mobile.any():
        raise _invalid("Nothing to declash: every selected atom is fixed")
    min_ratio, max_disp = _DECLASH_MIN_RATIO, _DECLASH_MAX_DISP
    pos0 = frame.positions
    reach = min_ratio * 2.0 * float(radii.max()) + 2.0 * max_disp
    basis, shifts = _image_shifts(frame, reach, np)
    gram_inv = np.linalg.inv(basis @ basis.T) if len(basis) else None
    first, second, lattice = [], [], []
    for a in np.flatnonzero(mobile):
        rel = pos0 - pos0[a]
        wrap = np.zeros_like(rel)
        if gram_inv is not None:
            wrap = -np.round(rel @ basis.T @ gram_inv) @ basis
        images = (rel + wrap)[:, None, :] + shifts[None, :, :]
        owner, image = np.nonzero(np.einsum("ijk,ijk->ij", images, images) <= reach * reach)
        keep = (owner != a) & (~mobile[owner] | (owner > a))
        first.append(np.full(int(keep.sum()), a))
        second.append(owner[keep])
        lattice.append((wrap[owner] + shifts[image])[keep])
    A, B, L = np.concatenate(first), np.concatenate(second), np.concatenate(lattice).reshape(-1, 3)
    limit = min_ratio * (radii[A] + radii[B])
    share_b = np.where(mobile[B], 0.5, 0.0)
    share_a = 1.0 - share_b

    def gaps(p: Any) -> tuple[Any, Any]:
        vec = p[B] + L - p[A]
        return vec, np.linalg.norm(vec, axis=1)

    pos = pos0.copy()
    vec, d = gaps(pos)
    before = float(d.min()) if len(d) else math.inf
    used = 0
    for used in range(1, opts.max_steps + 1):
        over = d < limit - 1e-6
        if not over.any():
            used -= 1
            break
        dirs = np.where(d[:, None] > 1e-8, vec / np.maximum(d, 1e-8)[:, None], np.array([0.0, 0.0, 1.0]))
        push = ((limit - d) * over)[:, None] * dirs
        delta = np.zeros_like(pos)
        np.add.at(delta, A, -share_a[:, None] * push)
        np.add.at(delta, B, share_b[:, None] * push)
        pos = pos + delta
        disp = pos - pos0
        norms = np.linalg.norm(disp, axis=1)
        far = norms > max_disp
        pos[far] = pos0[far] + disp[far] * (max_disp / norms[far])[:, None]
        vec, d = gaps(pos)
    after = float(d.min()) if len(d) else math.inf
    left = int(np.count_nonzero(d < limit - 1e-6))
    moved = [int(i) for i in np.flatnonzero(np.linalg.norm(pos - pos0, axis=1) > _MOVED_TOL)]
    if moved:
        summary = f"declash: moved {len(moved)} atom(s), shortest distance {before:.2f} → {after:.2f} Å"
    else:
        summary = f"declash: no atoms closer than {min_ratio:g} × the covalent radius sum"
    if left:
        summary += f"; {left} overlap(s) left after {used} step(s)"
    details: dict[str, Any] = {"min_ratio": min_ratio, "steps": used, "overlaps_left": left}
    if math.isfinite(before):
        details.update(before=round(before, 6), after=round(after, 6))
    return _declash_reply(frame.uids, pos.tolist(), moved, summary, details)


def _declash_reply(uids: Sequence[int], final: Sequence[Sequence[float]], moved: Sequence[int], summary: str, details: Mapping[str, Any]) -> dict[str, Any]:
    left = int(details.get("overlaps_left", 0))
    return _relax_reply(
        backend="declash",
        uids=uids,
        final=final,
        moved=moved,
        steps=int(details.get("steps", 0)),
        converged=left == 0,
        energy_ev=None,
        max_force_ev_a=None,
        fmax=None,
        summary=summary,
        details=details,
    )


def _declash_in_process(structure: Mapping[str, Any], opts: _RelaxOptions) -> dict[str, Any]:
    """``plan_declash`` in the calling process (no subprocess, a few milliseconds)."""
    import numpy as np

    from atmos_studio.core.molecular_builder import plan_declash

    frame = _frame(structure, np)
    _selected(frame, opts, np)
    try:
        plan = plan_declash(structure, indices=None if opts.indices is None else list(opts.indices), max_steps=opts.max_steps)
    except ValueError as exc:
        raise _invalid(str(exc)) from exc
    final = frame.positions.tolist()
    for i in plan.moved_indices:
        final[i] = list(plan.uid_positions[frame.uids[i]])
    return _declash_reply(frame.uids, final, plan.moved_indices, plan.summary, plan.metadata)


# ---- RDKit force fields (isolated molecules) ----


def _relax_rdkit(frame: _Frame, opts: _RelaxOptions, np: Any) -> dict[str, Any]:
    if any(frame.pbc):
        raise _invalid(
            "RDKit force fields handle isolated molecules only and this structure is periodic; "
            "use 'declash', 'ase_emt' or 'mace' instead."
        )
    Chem = _require("rdkit.Chem", "rdkit", "RDKit")
    AllChem = _require("rdkit.Chem.AllChem", "rdkit", "RDKit")
    determine = _require("rdkit.Chem.rdDetermineBonds", "rdkit>=2022.09", "RDKit bond perception")
    frozen = frame.fixed_axes.any(axis=1) | ~_selected(frame, opts, np)
    if frozen.all():
        raise _invalid("Nothing to relax: every selected atom is fixed")
    xyz = f"{frame.n}\n\n" + "\n".join(f"{s} {x!r} {y!r} {z!r}" for s, (x, y, z) in zip(frame.symbols, frame.positions.tolist()))
    mol = Chem.MolFromXYZBlock(xyz)
    if mol is None:
        raise _invalid("RDKit could not read the coordinates")
    try:
        determine.DetermineBonds(mol, charge=opts.charge)
    except (ValueError, RuntimeError) as exc:
        raise _invalid(
            f"RDKit could not assign bonds for a total charge of {opts.charge:+d} ({exc}); "
            "check the charge, or use 'declash', 'ase_emt' or 'mace'."
        ) from exc
    if opts.backend == "rdkit_mmff":
        props = AllChem.MMFFGetMoleculeProperties(mol)
        if props is None:
            raise _invalid("MMFF94 has no parameters for this molecule; try rdkit_uff")
        ff = AllChem.MMFFGetMoleculeForceField(mol, props)
    else:
        if not AllChem.UFFHasAllMoleculeParams(mol):
            raise _invalid("UFF has no parameters for some atoms of this molecule")
        ff = AllChem.UFFGetMoleculeForceField(mol)
    if ff is None:
        raise _invalid(f"RDKit could not set up {RELAX_BACKENDS[opts.backend]} for this molecule")
    for i in np.flatnonzero(frozen):
        ff.AddFixedPoint(int(i))
    ff.Initialize()
    free = np.flatnonzero(~frozen)

    def max_force() -> float:
        grad = np.asarray(ff.CalcGrad(), dtype=float).reshape(-1, 3)[free]
        return float(np.linalg.norm(grad, axis=1).max()) * _KCAL_MOL_TO_EV

    steps, force = 0, max_force()
    while steps < opts.max_steps and force > opts.fmax:
        chunk = min(_RDKIT_CHUNK, opts.max_steps - steps)
        status = ff.Minimize(maxIts=chunk)
        steps += chunk
        force = max_force()
        _emit("step", backend=opts.backend, step=steps, max_steps=opts.max_steps, energy_ev=float(ff.CalcEnergy()) * _KCAL_MOL_TO_EV, max_force_ev_a=force)
        if status < 0:
            raise RelaxWorkerError(f"RDKit {RELAX_BACKENDS[opts.backend]} failed to minimize (status {status})", error_kind="worker_failed")
        if status == 0:  # RDKit's own convergence criteria are met; more iterations do not help
            break
    energy = float(ff.CalcEnergy()) * _KCAL_MOL_TO_EV
    final = np.asarray(ff.Positions(), dtype=float).reshape(-1, 3)
    if not np.all(np.isfinite(final)):
        raise RelaxWorkerError(f"{RELAX_BACKENDS[opts.backend]} diverged to non-finite coordinates", error_kind="worker_failed")
    final[frozen] = frame.positions[frozen]
    moved = np.flatnonzero(np.linalg.norm(final - frame.positions, axis=1) > _MOVED_TOL)
    converged = force <= opts.fmax
    summary = _force_summary(RELAX_BACKENDS[opts.backend], len(moved), steps, converged, energy, force, opts.fmax)
    partial = int(np.count_nonzero(frame.fixed_axes.any(axis=1) & ~frame.fixed_axes.all(axis=1)))
    if partial:
        summary += f"; {partial} partially fixed atom(s) held fully fixed"
    return _relax_reply(
        backend=opts.backend, uids=frame.uids, final=final.tolist(), moved=moved.tolist(), steps=steps, converged=converged,
        energy_ev=energy, max_force_ev_a=force, fmax=opts.fmax, summary=summary, details={"charge": opts.charge},
    )


# ---- ASE calculators (EMT and machine-learned potentials) ----


def _torch_device(requested: str) -> str:
    if requested != "auto":
        return requested
    torch = _require("torch", "torch", "PyTorch")
    return "cuda" if torch.cuda.is_available() else "cpu"


def _emt_calculator(opts: _RelaxOptions, atoms: Any) -> tuple[Any, dict[str, Any]]:
    emt = _require("ase.calculators.emt", "ase", "ASE")
    return emt.EMT(), {}


def mace_model_label(model: str | None) -> str:
    """``MACE-MP-0 medium`` for a curated foundation model, the file name for a checkpoint."""
    model = model or DEFAULT_MACE_MODEL
    labels = dict(MACE_FOUNDATION_MODELS)
    kind, _, rest = model.partition(":")
    return labels.get(model) or (Path(rest).name if kind == "file" else model)


def _backend_label(opts: _RelaxOptions) -> str:
    if opts.backend != "mace":
        return RELAX_BACKENDS[opts.backend]
    head = f", head {opts.head}" if opts.head else ""
    return f"MACE ({mace_model_label(opts.model)}{head})"


def _cueq_available() -> bool:
    try:
        return importlib.util.find_spec("cuequivariance_torch") is not None
    except (ImportError, ValueError):
        return False


def _cueq_wanted(mode: str, device: str) -> bool:
    if mode == "on":
        if not _cueq_available():
            raise RelaxWorkerError(
                f"cuEquivariance was requested but cuequivariance_torch is not installed in {sys.executable} "
                f"({sys.executable} -m pip install cuequivariance-torch cuequivariance-ops-torch-cu12), or set cuEq to auto/off.",
                error_kind="missing_backend",
            )
        return True
    return mode == "auto" and device == "cuda" and _cueq_available()


def _model_elements(model: Any) -> tuple[str, ...] | None:
    """Element symbols of ``model.atomic_numbers`` (``None`` when the model does not list them)."""
    numbers = getattr(model, "atomic_numbers", None)
    if numbers is None:
        return None
    values = numbers.tolist() if hasattr(numbers, "tolist") else list(numbers)
    return tuple(_SYMBOLS[int(z)] for z in values if 0 < int(z) < len(_SYMBOLS))


def _model_dtype(model: Any) -> str:
    try:
        return str(next(iter(model.parameters())).dtype).replace("torch.", "")
    except (AttributeError, StopIteration, TypeError):
        return ""


def _mace_calculator(opts: _RelaxOptions, atoms: Any) -> tuple[Any, dict[str, Any]]:
    mace = _require("mace.calculators", "mace-torch", "MACE")
    device = _torch_device(opts.device)
    model = opts.model or DEFAULT_MACE_MODEL
    kind, _, name = model.partition(":")
    if kind == "file":
        load = functools.partial(mace.MACECalculator, model_paths=name)
        dtype = "" if opts.dtype == "auto" else opts.dtype  # "": MACE keeps the checkpoint's trained dtype
    else:
        known = _MACE_OFF_NAMES if kind == "off" else getattr(getattr(mace, "foundations_models", None), "mace_mp_names", None)
        if isinstance(known, (list, tuple)) and name not in known:
            names = ", ".join(str(n) for n in known if n)
            raise _invalid(f"Unknown MACE foundation model {model!r}; mace-torch knows: {names}")
        load = functools.partial(mace.mace_mp if kind == "mp" else mace.mace_off, model=name)
        dtype = "float64" if opts.dtype == "auto" else opts.dtype
    kwargs: dict[str, Any] = {"device": device, "default_dtype": dtype}
    if opts.head:
        kwargs["head"] = opts.head
    calc, cueq = None, "off"
    if _cueq_wanted(opts.cueq, device):
        try:
            calc, cueq = load(**kwargs, enable_cueq=True), "on"
        except (RuntimeError, ValueError, ImportError, TypeError) as exc:
            if opts.cueq == "on":
                raise RelaxWorkerError(f"MACE could not enable cuEquivariance: {type(exc).__name__}: {exc}", error_kind="worker_failed") from exc
            cueq = f"off ({type(exc).__name__}: {exc})"
            _emit("status", backend="mace", message=f"cuEquivariance failed, using plain MACE kernels: {exc}")
    if calc is None:
        try:
            calc = load(**kwargs)
        except (FileNotFoundError, KeyError, ValueError, EOFError, AttributeError, pickle.UnpicklingError) as exc:
            raise _invalid(f"MACE could not load {model}: {type(exc).__name__}: {exc}") from exc
        except OSError as exc:
            hint = " (offline? pre-download foundation models to ~/.cache/mace)" if kind != "file" else ""
            raise _invalid(f"MACE could not load {model}{hint}: {type(exc).__name__}: {exc}") from exc
        except RuntimeError as exc:
            raise _invalid(f"MACE failed to load checkpoint {model}: {exc}") from exc
    first = (getattr(calc, "models", None) or [None])[0]
    supported = _model_elements(first)
    if supported is not None:
        missing = sorted(set(atoms.get_chemical_symbols()) - set(supported))
        if missing:
            raise _invalid(f"MACE model does not support element(s): {', '.join(missing)}")
    details: dict[str, Any] = {"model": model, "device": device, "dtype": dtype or _model_dtype(first), "cueq": cueq}
    heads = getattr(first, "heads", None) or ()
    head = opts.head or (getattr(calc, "head", None) if len(heads) > 1 else None)
    if head:
        details["head"] = str(head)
    return calc, details


# Backend key -> factory(opts, atoms) returning (ASE calculator, details for the reply metadata). Another
# ASE calculator plugs in here, plus an entry in RELAX_BACKENDS (and MLIP_BACKENDS / _PACKAGES for the probe).
_CALCULATORS: dict[str, Callable[[_RelaxOptions, Any], tuple[Any, dict[str, Any]]]] = {
    "ase_emt": _emt_calculator,
    "mace": _mace_calculator,
}


def _ase_constraints(constraints: Any, frozen: Any, cell: Any, np: Any) -> list[Any]:
    """``FixAtoms`` for fully frozen atoms; ``FixScaled`` (lattice axes) or ``FixCartesian`` for partial masks."""
    out: list[Any] = []
    full = np.flatnonzero(frozen.all(axis=1))
    if len(full):
        out.append(constraints.FixAtoms(indices=[int(i) for i in full]))
    for i in np.flatnonzero(frozen.any(axis=1) & ~frozen.all(axis=1)):
        mask = [bool(frozen[i, 0]), bool(frozen[i, 1]), bool(frozen[i, 2])]
        if cell is None:
            out.append(constraints.FixCartesian(int(i), mask=mask))
        else:
            out.append(constraints.FixScaled(a=int(i), mask=mask, cell=cell))
    return out


def _relax_ase(frame: _Frame, opts: _RelaxOptions, np: Any) -> dict[str, Any]:
    if opts.backend == "ase_emt":
        unsupported = sorted(set(frame.symbols) - EMT_ELEMENTS)
        if unsupported:
            raise _invalid(
                f"ASE EMT covers {', '.join(sorted(EMT_ELEMENTS))} only, not {', '.join(unsupported)}; "
                "use 'mace' or 'declash'."
            )
    frozen = frame.fixed_axes.copy()
    frozen[~_selected(frame, opts, np)] = True
    if frozen.all():
        raise _invalid("Nothing to relax: every selected atom is fixed")
    ase = _require("ase", "ase", "ASE")
    optimize = _require("ase.optimize", "ase", "ASE")
    constraints = _require("ase.constraints", "ase", "ASE")
    atoms = ase.Atoms(frame.symbols, positions=frame.positions, cell=frame.cell, pbc=frame.pbc)
    atoms.set_constraint(_ase_constraints(constraints, frozen, frame.cell, np))
    label = _backend_label(opts)
    _emit("status", backend=opts.backend, message=f"Loading {label}")
    atoms.calc, details = _CALCULATORS[opts.backend](opts, atoms)
    optimizer = (optimize.BFGS if opts.optimizer == "bfgs" else optimize.LBFGS)(atoms, logfile=None)

    def report() -> None:
        forces = atoms.get_forces()
        _emit(
            "step", backend=opts.backend, step=int(optimizer.nsteps), max_steps=opts.max_steps,
            energy_ev=float(atoms.get_potential_energy()), max_force_ev_a=float(np.linalg.norm(forces, axis=1).max()),
        )

    optimizer.attach(report, interval=1)
    optimizer.run(fmax=opts.fmax, steps=opts.max_steps)
    energy = float(atoms.get_potential_energy())
    force = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    final = np.asarray(atoms.get_positions(), dtype=float).reshape(-1, 3)
    if not np.all(np.isfinite(final)):
        raise RelaxWorkerError(f"{RELAX_BACKENDS[opts.backend]} diverged to non-finite coordinates", error_kind="worker_failed")
    moved = np.flatnonzero(np.linalg.norm(final - frame.positions, axis=1) > _MOVED_TOL)
    steps, converged = int(optimizer.nsteps), force <= opts.fmax
    return _relax_reply(
        backend=opts.backend, uids=frame.uids, final=final.tolist(), moved=moved.tolist(), steps=steps, converged=converged,
        energy_ev=energy, max_force_ev_a=force, fmax=opts.fmax,
        summary=_force_summary(label, len(moved), steps, converged, energy, force, opts.fmax),
        details={**details, "optimizer": opts.optimizer},
    )


# ---- Worker commands ----


_PACKAGES: dict[str, tuple[str, tuple[str, ...], str]] = {  # key: (module, distributions, pip name)
    "rdkit": ("rdkit", ("rdkit", "rdkit-pypi"), "rdkit"),
    "ase": ("ase", ("ase",), "ase"),
    "torch": ("torch", ("torch",), "torch"),
    "mace": ("mace", ("mace-torch",), "mace-torch"),
}


def _package(module: str, distributions: Sequence[str]) -> tuple[bool, str]:
    """Whether ``module`` is importable (found, not imported) and its installed version."""
    import importlib.metadata as metadata

    try:
        found = importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        found = False
    for dist in (distributions if found else ()):
        try:
            return True, metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return found, ""


def _cmd_probe(request: Mapping[str, Any]) -> dict[str, Any]:
    has_numpy, numpy_version = _package("numpy", ("numpy",))
    backends: dict[str, dict[str, Any]] = {
        "declash": {
            "available": has_numpy,
            "version": numpy_version,
            "detail": "soft-sphere declash (NumPy)" if has_numpy else f"needs NumPy: {sys.executable} -m pip install numpy",
        }
    }
    for key, (module, dists, pip_name) in _PACKAGES.items():
        found, version = _package(module, dists)
        detail = module if found else f"not installed: {sys.executable} -m pip install {pip_name}"
        backends[key] = {"available": found, "version": version, "detail": detail}
    backends["ase_emt"] = {
        **backends["ase"],
        "detail": f"EMT for {', '.join(sorted(EMT_ELEMENTS))}" if backends["ase"]["available"] else backends["ase"]["detail"],
    }
    for key in MLIP_BACKENDS:
        missing = [dep for dep in ("ase", "torch") if not backends[dep]["available"]]
        if backends[key]["available"] and missing:
            backends[key] = {**backends[key], "available": False, "detail": f"needs {' and '.join(missing)} as well"}
    return {
        "python_executable": sys.executable,
        "python_version": ".".join(str(v) for v in sys.version_info[:3]),
        "backends": backends,
        "smiles_to_3d": bool(backends["rdkit"]["available"] and has_numpy),
    }


def _hill(symbols: Sequence[str]) -> str:
    counts: dict[str, int] = {}
    for s in symbols:
        counts[s] = counts.get(s, 0) + 1
    if "C" in counts:
        order = ["C"] + (["H"] if "H" in counts else []) + sorted(k for k in counts if k not in ("C", "H"))
    else:
        order = sorted(counts)
    return "".join(f"{el}{counts[el] if counts[el] > 1 else ''}" for el in order)


def _charge_warning(name: str, charge: int, spin: int) -> str | None:
    """Same wording as ``fragments.fragment_charge_warning``."""
    parts = []
    if charge:
        parts.append(f"{name} carries a formal charge of {charge:+d}: set the total charge of the cell (e.g. VASP NELECT) or add a counter-ion")
    if spin > 1:
        parts.append(f"{name} is open-shell (spin multiplicity {spin}): run spin-polarized (e.g. VASP ISPIN = 2)")
    return "; ".join(parts) or None


def _optimize_conformer(AllChem: Any, mol: Any, optimize: str) -> tuple[str, float | None]:
    if optimize == "mmff94" and AllChem.MMFFHasAllMoleculeParams(mol):
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        props = AllChem.MMFFGetMoleculeProperties(mol)
        ff = AllChem.MMFFGetMoleculeForceField(mol, props) if props is not None else None
        return "mmff94", (float(ff.CalcEnergy()) if ff is not None else None)
    if optimize != "none" and AllChem.UFFHasAllMoleculeParams(mol):
        AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
        ff = AllChem.UFFGetMoleculeForceField(mol)
        return "uff", (float(ff.CalcEnergy()) if ff is not None else None)
    return "none", None


def _cmd_smiles_to_3d(request: Mapping[str, Any]) -> dict[str, Any]:
    smiles = _line(request.get("smiles"), "smiles", limit=2000)
    if smiles is None:
        raise _invalid("smiles: expected a SMILES string")
    optimize = _choice(request.get("optimize"), SMILES_OPTIMIZERS, "optimize", "mmff94")
    seed = _integer(request.get("seed", 42), "seed", minimum=0, maximum=2**31 - 1)
    np = _numpy()
    Chem = _require("rdkit.Chem", "rdkit", "RDKit")
    AllChem = _require("rdkit.Chem.AllChem", "rdkit", "RDKit")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise _invalid(f"RDKit could not parse SMILES {smiles!r}")
    canonical = Chem.MolToSmiles(mol)
    charge = int(Chem.GetFormalCharge(mol))
    spin = sum(int(atom.GetNumRadicalElectrons()) for atom in mol.GetAtoms()) + 1
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise _invalid(f"RDKit could not embed {canonical} in 3D")
    optimizer_used, energy = _optimize_conformer(AllChem, mol, optimize)
    positions = np.asarray(mol.GetConformer().GetPositions(), dtype=float).reshape(-1, 3)
    if not np.all(np.isfinite(positions)):
        raise RelaxWorkerError("RDKit produced non-finite 3D coordinates", error_kind="worker_failed")
    positions -= positions.mean(axis=0)
    symbols = [atom.GetSymbol() for atom in mol.GetAtoms()]
    return {
        "smiles": smiles,
        "canonical_smiles": canonical,
        "formula": _hill(symbols),
        "symbols": symbols,
        "positions": positions.tolist(),
        "formal_charge": charge,
        "spin_multiplicity": spin,
        "warning": _charge_warning(canonical, charge, spin),
        "optimizer_used": optimizer_used,
        "energy": energy,
    }


def _cmd_relax(request: Mapping[str, Any]) -> dict[str, Any]:
    opts = _relax_options(request)
    np = _numpy()
    frame = _frame(request.get("structure"), np)
    if opts.backend == "declash":
        return _declash_standalone(frame, opts, np)
    if opts.backend in ("rdkit_mmff", "rdkit_uff"):
        return _relax_rdkit(frame, opts, np)
    return _relax_ase(frame, opts, np)


def _default_head(heads: Sequence[str]) -> str | None:
    """The fine-tuned head of a multi-head model (skipping ``pt_head``), else the first one."""
    if len(heads) > 1:
        return next((h for h in heads if h.lower() != "pt_head"), heads[0])
    return heads[0] if heads else None


def _cmd_inspect_mace_model(request: Mapping[str, Any]) -> dict[str, Any]:
    """Checkpoint metadata, unpickled on the CPU only (no GPU memory, no cuEq conversion)."""
    path = _mace_model_file(request.get("path"))
    _require("mace", "mace-torch", "MACE")  # the pickled model references mace.modules
    torch = _require("torch", "torch", "PyTorch")
    try:
        model = torch.load(str(path), map_location="cpu", weights_only=False)
    except (OSError, EOFError, RuntimeError, ValueError, AttributeError, ImportError, pickle.UnpicklingError) as exc:
        raise _invalid(f"{path.name} is not a readable MACE model: {type(exc).__name__}: {exc}") from exc
    if not hasattr(model, "parameters"):
        raise _invalid(f"{path.name} holds a {type(model).__name__}, not a saved MACE model (export the .model file from training)")
    heads = tuple(str(h) for h in (getattr(model, "heads", None) or ()))
    r_max = getattr(model, "r_max", None)
    if r_max is not None:
        r_max = float(r_max.item() if hasattr(r_max, "item") else r_max)
    stat = path.stat()
    return {
        "path": str(path),
        "heads": list(heads),
        "default_head": _default_head(heads),
        "dtype": _model_dtype(model),
        "r_max": r_max,
        "elements": list(_model_elements(model) or ()),
        "mtime": stat.st_mtime,
        "size": stat.st_size,
    }


_COMMANDS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "probe": _cmd_probe,
    "smiles_to_3d": _cmd_smiles_to_3d,
    "relax": _cmd_relax,
    "inspect_mace_model": _cmd_inspect_mace_model,
}


def _handle(request: Any) -> dict[str, Any]:
    if not isinstance(request, Mapping):
        raise _invalid("request: expected a JSON object")
    command = _choice(request.get("command"), tuple(_COMMANDS), "command", "")
    return _COMMANDS[command](request)


def _serve() -> int:
    """Worker entry point: one JSON request on stdin, one JSON reply on stdout."""
    if sys.stdout is not None:
        sys.stdout.flush()
    reply_fd = os.dup(1)
    wrote = False
    try:
        os.dup2(2, 1)  # stray prints from backends (Python or C level) land on stderr, not in the reply
        sys.stdout = sys.stderr
        try:
            reply = {"ok": True, **_handle(json.loads(sys.stdin.buffer.read().decode("utf-8")))}
        except RelaxWorkerError as exc:
            reply = {"ok": False, "error": str(exc), "error_kind": exc.error_kind}
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            reply = {"ok": False, "error": f"request is not valid JSON: {exc}", "error_kind": "invalid_input"}
        except Exception as exc:  # the process boundary: the host shows this message instead of a bare exit code
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "error_kind": "worker_failed", "traceback": traceback.format_exc(limit=12)}
        with os.fdopen(reply_fd, "wb") as out:
            wrote = True
            out.write(json.dumps(_plain(reply), allow_nan=False).encode("utf-8") + b"\n")
    finally:
        if not wrote:
            try:
                os.close(reply_fd)
            except OSError:
                pass
    return 0


# ---- Host side ----


def _same_file(a: str, b: str) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _interpreter_at(path: Path) -> str | None:
    if path.is_file():
        return str(path)
    if path.is_dir():  # an environment folder
        for rel in ("python.exe", "Scripts/python.exe", "bin/python", "bin/python3"):
            if (path / rel).is_file():
                return str(path / rel)
    return None


def _is_windows_store_stub(path: str) -> bool:
    if os.name != "nt":
        return False
    norm = os.path.normcase(os.path.abspath(path))
    if "\\microsoft\\windowsapps\\" not in norm:
        return False
    try:
        return os.path.getsize(path) == 0
    except OSError:
        return True


def _reject_pythonw(found: str) -> None:
    if os.name == "nt" and Path(found).name.lower() == "pythonw.exe":
        raise RelaxWorkerError(f"{found} has no stdout/stdin pipes; choose python.exe instead of pythonw.exe", error_kind="bad_python")


def resolve_worker_python(python_exe: str | os.PathLike[str] | None = None) -> str:
    """The interpreter that runs the worker.

    An explicit ``python_exe`` (a file, an environment folder or a name on ``PATH``) must exist.
    Otherwise this is the current interpreter, or ``python`` / ``python3`` from ``PATH`` when ATMOS
    runs frozen (never the ATMOS executable itself or a Windows Store stub). Raises
    :class:`RelaxWorkerError` (``bad_python``).
    """
    frozen = bool(getattr(sys, "frozen", False))
    text = "" if python_exe is None else str(python_exe).strip().strip('"')
    if text:
        text = os.path.expandvars(os.path.expanduser(text))
        found = _interpreter_at(Path(text)) or shutil.which(text)
        if not found:
            raise RelaxWorkerError(f"Python interpreter not found: {text}", error_kind="bad_python")
        _reject_pythonw(found)
        if _is_windows_store_stub(found):
            raise RelaxWorkerError(f"{found} is a Windows Store alias, not a real Python interpreter", error_kind="bad_python")
        if frozen and _same_file(found, sys.executable):
            raise RelaxWorkerError(f"{found} is ATMOS itself; choose a Python interpreter (conda/venv python)", error_kind="bad_python")
        return found
    if not frozen:
        return sys.executable
    for name in ("python", "python3"):
        found = shutil.which(name)
        if found and not _same_file(found, sys.executable) and not _is_windows_store_stub(found):
            return found
    raise RelaxWorkerError(
        "No Python interpreter found on PATH; choose the python executable of a conda/venv environment "
        "that has the relaxation backend installed.",
        error_kind="bad_python",
    )


def _worker_script() -> Path:
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        bundled = Path(meipass) / "atmos_studio" / "core" / "relax_worker.py"
        if bundled.is_file():
            return bundled
    path = Path(__file__).resolve()
    if path.suffix.lower() != ".py":
        alt = path.with_suffix(".py")
        if alt.is_file():
            return alt
    if not path.is_file():
        raise RelaxWorkerError(f"Relax worker script not found at {path}; this build does not ship it", error_kind="worker_failed")
    return path


def _child_env(python_exe: str | None = None) -> dict[str, str]:
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    if getattr(sys, "frozen", False):
        for var in ("PYTHONHOME", "PYTHONPATH", "TCL_LIBRARY", "TK_LIBRARY", "QT_PLUGIN_PATH"):
            env.pop(var, None)
        for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):  # PyInstaller keeps the user's value in *_ORIG
            original = env.pop(f"{var}_ORIG", None)
            if original is None:
                env.pop(var, None)
            else:
                env[var] = original
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass and env.get("PATH"):
            norm_mei = os.path.normcase(os.path.abspath(meipass))
            kept = [
                part
                for part in env["PATH"].split(os.pathsep)
                if part and not os.path.normcase(os.path.abspath(part)).startswith(norm_mei)
            ]
            env["PATH"] = os.pathsep.join(kept)
    if os.name == "nt" and python_exe:
        py_dir = Path(python_exe).resolve().parent
        env_root = py_dir.parent if py_dir.name.lower() == "scripts" else py_dir
        if (env_root / "conda-meta").is_dir():
            extras = [str(p) for p in (env_root, env_root / "Library" / "bin", env_root / "DLLs", env_root / "Scripts") if p.is_dir()]
            if extras:
                cur_path = env.get("PATH", "")
                env["PATH"] = os.pathsep.join(extras + ([cur_path] if cur_path else []))
    return env


def _feed(stream: Any, data: bytes) -> None:
    try:
        stream.write(data)
    except OSError:
        pass  # the worker exited before reading; its exit status and stderr say why
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _drain(stream: Any, sink: list[bytes]) -> None:
    try:
        sink.append(stream.read())
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _progress_event(line: str) -> dict[str, Any] | None:
    if not line.startswith("{") or '"atmos_event"' not in line:
        return None
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) and "atmos_event" in event else None


def _watch_stderr(stream: Any, events: queue.Queue[dict[str, Any]], tail: deque[str]) -> None:
    try:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip()
            event = _progress_event(line)
            if event is not None:
                events.put(event)
            elif line:
                tail.append(line)
    except OSError:
        pass
    finally:
        try:
            stream.close()
        except OSError:
            pass


def _deliver(events: queue.Queue[dict[str, Any]], on_progress: Callable[[dict[str, Any]], None] | None) -> None:
    while True:
        try:
            event = events.get_nowait()
        except queue.Empty:
            return
        if on_progress is not None:
            on_progress(event)


def _reply_from(stdout: bytes) -> dict[str, Any] | None:
    for line in reversed(stdout.decode("utf-8", "replace").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            reply = json.loads(line)
        except ValueError:
            continue
        if isinstance(reply, dict) and "ok" in reply:
            return reply
    return None


def _stop(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        if os.name == "nt":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_NO_WINDOW,
                    timeout=5.0,
                    check=False,
                )
            except OSError:
                proc.kill()
        else:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass


def run_relax_worker(
    payload: Mapping[str, Any],
    *,
    python_exe: str | os.PathLike[str] | None = None,
    timeout_s: float | None = 120.0,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run one worker request in a subprocess and return its ``{"ok": True, ...}`` reply.

    ``on_progress`` receives the worker's events (``{"atmos_event": "step", ...}``) on the calling
    thread. Setting ``cancel_event`` or passing ``timeout_s`` kills the worker and raises
    :class:`RelaxWorkerError` (``cancelled`` / ``timeout``); a worker error is raised with its kind.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise RelaxWorkerError("Cancelled before the worker started", error_kind="cancelled")
    try:
        data = json.dumps(_plain(dict(payload))).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise _invalid(f"payload is not JSON-serializable: {exc}") from exc
    python = resolve_worker_python(python_exe)
    popen_kwargs: dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": _child_env(python),
        "creationflags": _NO_WINDOW,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen([python, str(_worker_script())], **popen_kwargs)
    except OSError as exc:
        raise RelaxWorkerError(f"Could not start {python}: {exc}", error_kind="bad_python") from exc
    events: queue.Queue[dict[str, Any]] = queue.Queue()
    stdout: list[bytes] = []
    tail: deque[str] = deque(maxlen=40)
    threads = [
        threading.Thread(target=_feed, args=(proc.stdin, data), daemon=True),
        threading.Thread(target=_drain, args=(proc.stdout, stdout), daemon=True),
        threading.Thread(target=_watch_stderr, args=(proc.stderr, events, tail), daemon=True),
    ]
    for thread in threads:
        thread.start()
    deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
    try:
        while True:
            _deliver(events, on_progress)
            try:
                proc.wait(timeout=_POLL_S)
                break
            except subprocess.TimeoutExpired:
                pass
            if cancel_event is not None and cancel_event.is_set():
                raise RelaxWorkerError("Cancelled", error_kind="cancelled")
            if deadline is not None and time.monotonic() > deadline:
                raise RelaxWorkerError(f"The worker did not finish within {float(timeout_s):g} s", error_kind="timeout")
    except BaseException:
        _stop(proc)
        raise
    finally:
        for thread in threads:
            thread.join(timeout=2.0)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
    _deliver(events, on_progress)
    reply = _reply_from(b"".join(stdout))
    if reply is None:
        detail = "\n".join(tail) or "no output"
        raise RelaxWorkerError(f"The worker ({python}) exited with code {proc.returncode} without a reply:\n{detail}", error_kind="worker_failed")
    if not reply.get("ok"):
        raise RelaxWorkerError(str(reply.get("error") or "worker error"), error_kind=str(reply.get("error_kind") or "worker_failed"))
    return reply


def probe_relax_backends(
    *, python_exe: str | os.PathLike[str] | None = None, timeout_s: float | None = 20.0, cancel_event: threading.Event | None = None
) -> WorkerProbeResult:
    """Which backends the worker interpreter can run (found by package lookup, nothing heavy is imported)."""
    reply = run_relax_worker({"command": "probe"}, python_exe=python_exe, timeout_s=timeout_s, cancel_event=cancel_event)
    return WorkerProbeResult(
        python_executable=str(reply.get("python_executable", "")),
        python_version=str(reply.get("python_version", "")),
        backends={str(k): dict(v) for k, v in dict(reply.get("backends") or {}).items()},
        smiles_to_3d=bool(reply.get("smiles_to_3d")),
    )


def build_smiles_3d(
    smiles: str,
    *,
    optimize: str = "mmff94",
    seed: int = 42,
    python_exe: str | os.PathLike[str] | None = None,
    timeout_s: float | None = 60.0,
    cancel_event: threading.Event | None = None,
) -> Smiles3DResult:
    """3D coordinates for ``smiles`` from RDKit (ETKDGv3, then MMFF94 / UFF unless ``optimize="none"``)."""
    clean_smiles = _line(smiles, "smiles", limit=2000)
    if clean_smiles is None:
        raise _invalid("smiles: expected a SMILES string")
    opt = _choice(optimize, SMILES_OPTIMIZERS, "optimize", "mmff94")
    seed_i = _integer(seed, "seed", minimum=0, maximum=2**31 - 1)
    request = {"command": "smiles_to_3d", "smiles": clean_smiles, "optimize": opt, "seed": seed_i}
    reply = run_relax_worker(request, python_exe=python_exe, timeout_s=timeout_s, cancel_event=cancel_event)
    energy = reply.get("energy")
    return Smiles3DResult(
        smiles=str(reply["smiles"]),
        canonical_smiles=str(reply["canonical_smiles"]),
        formula=str(reply["formula"]),
        symbols=tuple(str(s) for s in reply["symbols"]),
        positions=tuple((float(x), float(y), float(z)) for x, y, z in reply["positions"]),
        formal_charge=int(reply["formal_charge"]),
        spin_multiplicity=int(reply["spin_multiplicity"]),
        warning=reply.get("warning") or None,
        optimizer_used=str(reply["optimizer_used"]),
        energy=None if energy is None else float(energy),
    )


def inspect_mace_model(
    path: str | os.PathLike[str],
    *,
    python_exe: str | os.PathLike[str] | None = None,
    timeout_s: float | None = 60.0,
    cancel_event: threading.Event | None = None,
) -> MaceModelInfo:
    """Heads, dtype, cutoff and elements of a local MACE checkpoint (read on the CPU in the worker)."""
    file = _mace_model_file(os.fspath(path))
    reply = run_relax_worker({"command": "inspect_mace_model", "path": str(file)}, python_exe=python_exe, timeout_s=timeout_s, cancel_event=cancel_event)
    r_max = reply.get("r_max")
    default_head = reply.get("default_head")
    return MaceModelInfo(
        path=str(reply["path"]),
        heads=tuple(str(h) for h in reply.get("heads") or ()),
        default_head=None if default_head is None else str(default_head),
        dtype=str(reply.get("dtype") or ""),
        r_max=None if r_max is None else float(r_max),
        elements=tuple(str(e) for e in reply.get("elements") or ()),
        mtime=float(reply["mtime"]),
        size=int(reply["size"]),
    )


def _structure_payload(structure: Any) -> dict[str, Any]:
    if not isinstance(structure, Mapping):
        raise _invalid("structure: expected a neutral structure dict")
    out = {k: _plain(structure[k]) for k in ("symbols", "positions", "uids", "cell", "pbc", "fixed_axes") if structure.get(k) is not None}
    out["has_cell"] = _has_cell(structure)
    return out


def _xyz(row: Sequence[Any]) -> tuple[float, float, float]:
    return (float(row[0]), float(row[1]), float(row[2]))


def _relax_result(reply: Mapping[str, Any]) -> RelaxResult:
    energy, force = reply.get("energy_ev"), reply.get("max_force_ev_a")
    op_params = reply.get("op_params")
    return RelaxResult(
        backend=str(reply["backend"]),
        uids=tuple(int(u) for u in reply["uids"]),
        positions=tuple(_xyz(row) for row in reply["positions"]),
        uid_positions={int(k): _xyz(v) for k, v in dict(reply.get("uid_positions") or {}).items()},
        moved_indices=tuple(int(i) for i in reply.get("moved_indices") or ()),
        steps=int(reply.get("steps", 0)),
        converged=bool(reply.get("converged")),
        energy_ev=None if energy is None else float(energy),
        max_force_ev_a=None if force is None else float(force),
        summary=str(reply.get("summary", "")),
        op_params=dict(op_params) if op_params else None,
        metadata=dict(reply.get("metadata") or {}),
    )


def run_quick_relax(
    structure: Mapping[str, Any],
    *,
    backend: str = "declash",
    fmax: float = 0.05,
    max_steps: int = 80,
    indices: Sequence[int] | None = None,
    model: str | None = None,
    head: str | None = None,
    dtype: str = "auto",
    cueq: str = "auto",
    device: str = "auto",
    optimizer: str = "bfgs",
    charge: int = 0,
    python_exe: str | os.PathLike[str] | None = None,
    timeout_s: float | None = 180.0,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    in_process_declash: bool = True,
) -> RelaxResult:
    """Relax ``structure`` (a neutral dict) with one of :data:`RELAX_BACKENDS`.

    Atoms with ``fixed_axes`` stay fixed, and when ``indices`` is given every other atom does too.
    ``declash`` runs ``plan_declash`` in this process unless ``python_exe`` is given or
    ``in_process_declash`` is false; every other backend runs in a one-shot worker subprocess, so GPU
    memory is released when it exits. ``charge`` feeds RDKit bond perception. For MACE, ``model`` is
    ``mp:<name>`` / ``off:<name>`` (see :data:`MACE_FOUNDATION_MODELS`) or ``file:<path>`` of a local
    checkpoint, ``head`` picks a head of a multi-head model, ``dtype`` is ``auto`` (float64 for
    foundation models, the trained dtype for checkpoints), ``float64`` or ``float32``, and ``cueq``
    (``auto`` / ``on`` / ``off``) controls cuEquivariance acceleration (``auto``: CUDA only).
    """
    request = _plain({
        "command": "relax",
        "structure": _structure_payload(structure),
        "backend": backend,
        "fmax": fmax,
        "max_steps": max_steps,
        "indices": None if indices is None else list(indices),
        "model": model,
        "head": head,
        "dtype": dtype,
        "cueq": cueq,
        "device": device,
        "optimizer": optimizer,
        "charge": charge,
    })
    opts = _relax_options(request)
    request["model"] = opts.model  # canonical, with an absolute checkpoint path
    if cancel_event is not None and cancel_event.is_set():
        raise RelaxWorkerError("Cancelled before the relaxation started", error_kind="cancelled")
    if opts.backend == "declash" and in_process_declash and python_exe is None:
        return _relax_result(_declash_in_process(request["structure"], opts))
    reply = run_relax_worker(request, python_exe=python_exe, timeout_s=timeout_s, cancel_event=cancel_event, on_progress=on_progress)
    return _relax_result(reply)


__all__ = [
    "CUEQ_MODES",
    "DEFAULT_MACE_MODEL",
    "DEVICES",
    "ERROR_KINDS",
    "MACE_DTYPES",
    "MACE_FOUNDATION_MODELS",
    "MLIP_BACKENDS",
    "RELAX_BACKENDS",
    "MaceModelInfo",
    "RelaxResult",
    "RelaxWorkerError",
    "Smiles3DResult",
    "WorkerProbeResult",
    "build_smiles_3d",
    "inspect_mace_model",
    "mace_model_label",
    "probe_relax_backends",
    "resolve_worker_python",
    "run_quick_relax",
    "run_relax_worker",
]


if __name__ == "__main__":
    sys.exit(_serve())
