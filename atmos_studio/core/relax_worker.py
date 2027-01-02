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
import atexit
from collections import deque
from dataclasses import dataclass, field
import gc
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
import weakref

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
SCAN_KINDS: tuple[str, ...] = ("distance", "angle", "dihedral")
SCAN_ATOM_COUNTS: Mapping[str, int] = MappingProxyType({"distance": 2, "angle": 3, "dihedral": 4})
SCAN_UNITS: Mapping[str, str] = MappingProxyType({"distance": "Å", "angle": "°", "dihedral": "°"})
MAX_SCAN_STEPS = 50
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


@dataclass(frozen=True, eq=False)
class ScanResult:
    """Result of a constrained single-target relax (``n_steps=1``) or 1D relaxed PES scan."""

    backend: str
    constraint_kind: str  # "distance", "angle", or "dihedral"
    atom_indices: tuple[int, ...]
    atom_labels: tuple[str, ...]
    unit: str  # "Å" or "°"
    uids: tuple[int, ...]
    target_values: tuple[float, ...]
    actual_values: tuple[float, ...]
    energies_ev: tuple[float | None, ...]
    max_forces_ev_a: tuple[float | None, ...]
    converged: tuple[bool, ...]
    frames_positions: tuple[tuple[tuple[float, float, float], ...], ...]
    summary: str
    op_params: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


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
    flags = [bool(raw_pbc[k]) if isinstance(raw_pbc, (list, tuple, np.ndarray)) and k < len(raw_pbc) else cell is not None for k in range(3)]
    if cell is None and any(flags) and structure.get("cell") is not None and np.any(np.asarray(structure["cell"], dtype=float)):
        raise _invalid("structure.cell: periodic axes need three independent lattice vectors (add a vacuum vector)")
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


_DAEMON_EMIT_CB: Callable[[str, Mapping[str, Any]], None] | None = None
_DAEMON_CALC_GETTER: Callable[[_RelaxOptions, Any], tuple[Any, dict[str, Any]]] | None = None


def _emit(event: str, **fields: Any) -> None:
    """One progress line on stderr; stdout carries only the final reply (or JSON-lines in daemon mode)."""
    cb = _DAEMON_EMIT_CB
    if cb is not None:
        cb(event, fields)
        return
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


def _get_calculator(opts: _RelaxOptions, atoms: Any) -> tuple[Any, dict[str, Any]]:
    getter = _DAEMON_CALC_GETTER
    if getter is not None:
        return getter(opts, atoms)
    return _CALCULATORS[opts.backend](opts, atoms)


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
    atoms.calc, details = _get_calculator(opts, atoms)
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
    trust_checkpoint = bool(request.get("trust_checkpoint", False))
    _require("mace", "mace-torch", "MACE")  # the pickled model references mace.modules
    torch = _require("torch", "torch", "PyTorch")
    try:
        try:
            model = torch.load(str(path), map_location="cpu", weights_only=True)
        except (TypeError, RuntimeError, ValueError, pickle.UnpicklingError) as safe_exc:
            if not trust_checkpoint:
                raise _invalid(
                    f"{path.name} could not be loaded safely with weights_only=True ({type(safe_exc).__name__}); "
                    "explicit trust confirmation (trust_checkpoint=True) is required to unpickle local checkpoints."
                ) from safe_exc
            model = torch.load(str(path), map_location="cpu", weights_only=False)
    except RelaxWorkerError:
        raise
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


def _mic_vec(vec: Any, frame: _Frame, np: Any) -> Any:
    """Shortest periodic image of a single 3D vector under ``frame.cell`` / ``frame.pbc``."""
    v = np.asarray(vec, dtype=float).reshape(3)
    if frame.cell is None or not any(frame.pbc):
        return v
    periodic = np.array(frame.pbc, dtype=bool)
    basis = _reduce_basis(frame.cell[periodic], np)
    gram_inv = np.linalg.inv(basis @ basis.T)
    wrapped = v - np.round(v @ basis.T @ gram_inv) @ basis
    best = wrapped
    best_n2 = float(np.dot(best, best))
    for combo in itertools.product((-1, 0, 1), repeat=len(basis)):
        if not any(combo):
            continue
        cand = wrapped + np.asarray(combo, dtype=float) @ basis
        n2 = float(np.dot(cand, cand))
        if n2 < best_n2 - 1e-12:
            best, best_n2 = cand, n2
    return best


def _rodrigues(axis: Any, rad: float, np: Any) -> Any:
    u = np.asarray(axis, dtype=float).reshape(3)
    n = float(np.linalg.norm(u))
    if n <= 1e-12:
        return np.eye(3)
    u = u / n
    c, s = math.cos(rad), math.sin(rad)
    kx = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return c * np.eye(3) + s * kx + (1.0 - c) * np.outer(u, u)


def _measure_internal(pos: Any, frame: _Frame, kind: str, atom_indices: Sequence[int], np: Any) -> float:
    """Measure internal coordinate (distance in Å, angle or dihedral in degrees) with MIC."""
    if kind == "distance":
        i, j = atom_indices
        return float(np.linalg.norm(_mic_vec(pos[j] - pos[i], frame, np)))
    if kind == "angle":
        i, j, k = atom_indices
        v1 = _mic_vec(pos[i] - pos[j], frame, np)
        v2 = _mic_vec(pos[k] - pos[j], frame, np)
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 <= 1e-12 or n2 <= 1e-12:
            return 0.0
        cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
        return float(math.degrees(math.acos(cos_a)))
    i, j, k, l = atom_indices
    b0 = _mic_vec(pos[j] - pos[i], frame, np)
    b1 = _mic_vec(pos[k] - pos[j], frame, np)
    b2 = _mic_vec(pos[l] - pos[k], frame, np)
    b1_norm = float(np.linalg.norm(b1))
    if b1_norm <= 1e-12:
        return 0.0
    b1_u = b1 / b1_norm
    v = b0 - float(np.dot(b0, b1_u)) * b1_u
    w = b2 - float(np.dot(b2, b1_u)) * b1_u
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1_u, v), w))
    return float(math.degrees(math.atan2(y, x)))


def _moving_group(
    pos: Any,
    frame: _Frame,
    seed_atom: int,
    cut_atom: int,
    forbidden: set[int],
    frozen_any: Any,
    np: Any,
    *,
    radii: Any,
    basis: Any,
    b_pinv: Any,
    exclude_seed: bool = False,
    fallback: list[int] | None = None,
) -> list[int]:
    """Lazy vectorized BFS connected component of ``seed_atom`` with edge ``(seed_atom, cut_atom)`` cut.

    Computes vectorized minimum-image distances only for visited atoms (typically 1-20), avoiding
    any O(N^2) Python pair loop on large slabs (M3).
    """
    fb = list(fallback) if fallback is not None else [seed_atom]
    visited = {seed_atom}
    q = deque([seed_atom])
    has_pbc = len(basis) > 0
    while q:
        cur = q.popleft()
        rel = pos - pos[cur]
        if has_pbc:
            rel = rel - np.round(rel @ b_pinv) @ basis
        cutoffs = 1.25 * (float(radii[cur]) + radii)
        d2 = np.einsum("ij,ij->i", rel, rel)
        nbs = np.flatnonzero((d2 <= cutoffs * cutoffs) & (np.arange(frame.n) != cur))
        for nb_i in nbs.tolist():
            if (cur == seed_atom and nb_i == cut_atom) or (cur == cut_atom and nb_i == seed_atom):
                continue
            if nb_i in forbidden or bool(frozen_any[nb_i]):
                return fb
            if nb_i not in visited:
                visited.add(nb_i)
                q.append(nb_i)
    if exclude_seed:
        visited.discard(seed_atom)
    return sorted(visited) if visited else fb


def _prepare_bond_bfs_ctx(frame: _Frame, np: Any) -> tuple[Any, Any, Any]:
    table = _covalent_radii()
    radii = np.array([table.get(s, _DEFAULT_COVALENT_RADIUS) for s in frame.symbols], dtype=float)
    if frame.cell is not None and any(frame.pbc):
        periodic = np.array(frame.pbc, dtype=bool)
        basis = _reduce_basis(frame.cell[periodic], np)
        b_pinv = basis.T @ np.linalg.inv(basis @ basis.T)
    else:
        basis = np.zeros((0, 3), dtype=float)
        b_pinv = np.zeros((3, 0), dtype=float)
    return radii, basis, b_pinv


def _apply_internal_move(
    pos: Any,
    frame: _Frame,
    kind: str,
    atom_indices: Sequence[int],
    target: float,
    frozen: Any,
    np: Any,
    *,
    bfs_ctx: tuple[Any, Any, Any] | None = None,
    allow_partial_skip: bool = False,
) -> Any:
    """Move atom(s) so the internal coordinate matches ``target``, honoring ``frozen`` atoms."""
    out = np.array(pos, dtype=float, copy=True)
    frozen_any = frozen.any(axis=1)
    frozen_all = frozen.all(axis=1)
    radii, basis, b_pinv = bfs_ctx if bfs_ctx is not None else _prepare_bond_bfs_ctx(frame, np)
    if kind == "distance":
        i, j = atom_indices
        if bool(frozen_any[j]) and not bool(frozen_any[i]):
            anchor, mover = j, i
        elif not bool(frozen_any[j]):
            anchor, mover = i, j
        elif allow_partial_skip and (not bool(frozen_all[i]) or not bool(frozen_all[j])):
            # Both atoms partially fixed: move the free component along the bond or let FixInternals project
            mover = j if not bool(frozen_all[j]) else i
            anchor = i if mover == j else j
            vec = _mic_vec(out[mover] - out[anchor], frame, np)
            cur = float(np.linalg.norm(vec))
            direction = vec / cur if cur > 1e-8 else np.array([0.0, 0.0, 1.0])
            free_mask = ~frozen[mover]
            delta = (float(target) - cur) * direction
            delta[~free_mask] = 0.0
            out[mover] = out[mover] + delta
            return out
        else:
            raise _invalid("Cannot adjust distance: both selected atoms are fixed")
        vec = _mic_vec(out[mover] - out[anchor], frame, np)
        cur = float(np.linalg.norm(vec))
        direction = vec / cur if cur > 1e-8 else np.array([0.0, 0.0, 1.0])
        delta = (float(target) - cur) * direction
        group = _moving_group(out, frame, mover, anchor, {anchor}, frozen_any, np, radii=radii, basis=basis, b_pinv=b_pinv)
        for idx in group:
            out[idx] = out[idx] + delta
        return out
    if kind == "angle":
        i, j, k = atom_indices
        if bool(frozen_any[k]) and not bool(frozen_any[i]):
            other, pivot, mover = k, j, i
        elif not bool(frozen_any[k]):
            other, pivot, mover = i, j, k
        elif allow_partial_skip and (not bool(frozen_all[i]) or not bool(frozen_all[k])):
            return out
        else:
            raise _invalid("Cannot adjust angle: both outer atoms are fixed")
        v_o = _mic_vec(out[other] - out[pivot], frame, np)
        v_m = _mic_vec(out[mover] - out[pivot], frame, np)
        cur_deg = _measure_internal(out, frame, "angle", (other, pivot, mover), np)
        axis = np.cross(v_o, v_m)
        if float(np.linalg.norm(axis)) <= 1e-8:
            ref = np.array([1.0, 0.0, 0.0]) if abs(v_o[0]) < 0.9 * max(float(np.linalg.norm(v_o)), 1e-8) else np.array([0.0, 1.0, 0.0])
            axis = np.cross(v_o, ref)
        rot = _rodrigues(axis, math.radians(float(target) - cur_deg), np)
        group = _moving_group(out, frame, mover, pivot, {other, pivot}, frozen_any, np, radii=radii, basis=basis, b_pinv=b_pinv)
        origin = out[pivot].copy()
        for idx in group:
            rel = _mic_vec(out[idx] - origin, frame, np)
            out[idx] = origin + rot @ rel
        return out
    i, j, k, l = atom_indices
    if bool(frozen_any[l]) and not bool(frozen_any[i]):
        # Reverse dihedral i-j-k-l -> l-k-j-i preserves sign
        a0, a1, a2, mover = l, k, j, i
    elif not bool(frozen_any[l]):
        a0, a1, a2, mover = i, j, k, l
    elif allow_partial_skip and (not bool(frozen_all[i]) or not bool(frozen_all[l])):
        return out
    else:
        raise _invalid("Cannot adjust dihedral: both terminal atoms are fixed")
    cur_deg = _measure_internal(out, frame, "dihedral", (a0, a1, a2, mover), np)
    diff = ((float(target) - cur_deg + 180.0) % 360.0) - 180.0
    axis = _mic_vec(out[a2] - out[a1], frame, np)
    rot = _rodrigues(axis, math.radians(diff), np)
    # S3: Rotate the entire a2-side fragment (BFS from a2 cutting central bond a1-a2), so methyl/OH groups spin intact
    group = _moving_group(
        out,
        frame,
        a2,
        a1,
        {a0, a1},
        frozen_any,
        np,
        radii=radii,
        basis=basis,
        b_pinv=b_pinv,
        exclude_seed=True,
        fallback=[mover],
    )
    origin = out[a2].copy()
    for idx in group:
        rel = _mic_vec(out[idx] - origin, frame, np)
        out[idx] = origin + rot @ rel
    return out


@dataclass(frozen=True)
class _ScanOptions:
    relax: _RelaxOptions
    constraint_kind: str
    atom_indices: tuple[int, ...]
    start_value: float
    end_value: float
    n_steps: int


def _scan_options(request: Mapping[str, Any], n_atoms: int) -> _ScanOptions:
    relax = _relax_options(request)
    if relax.backend in ("rdkit_mmff", "rdkit_uff"):
        raise _invalid(
            "Constrained relax / 1D scan uses ASE internal constraints; choose 'mace', 'ase_emt', or 'declash'."
        )
    kind = _choice(request.get("constraint_kind"), SCAN_KINDS, "constraint_kind", "distance")
    need = SCAN_ATOM_COUNTS[kind]
    raw_idx = request.get("atom_indices")
    if not isinstance(raw_idx, (list, tuple)) or len(raw_idx) != need:
        raise _invalid(f"atom_indices: {kind} constraint requires {need} atom indices, got {raw_idx!r}")
    atom_indices = tuple(_integer(v, f"atom_indices[{k}]", minimum=0, maximum=n_atoms - 1) for k, v in enumerate(raw_idx))
    if len(set(atom_indices)) != need:
        raise _invalid(f"atom_indices: atoms must be distinct, got {atom_indices!r}")
    n_steps = _integer(request.get("n_steps", 1), "n_steps", minimum=1, maximum=MAX_SCAN_STEPS)
    start_val = _real(request.get("start_value"), "start_value")
    end_val = start_val if n_steps == 1 else _real(request.get("end_value"), "end_value")
    for label, v in (("start_value", start_val), ("end_value", end_val)):
        if kind == "distance" and not (0.3 <= v <= 100.0):
            raise _invalid(f"{label}: distance target must be in [0.3, 100.0] Å, got {v!r}")
        if kind == "angle" and not (5.0 <= v <= 175.0):
            raise _invalid(f"{label}: angle target must be in [5.0, 175.0]°, got {v!r}")
        if kind == "dihedral" and not (-360.0 <= v <= 360.0):
            raise _invalid(f"{label}: dihedral target must be in [-360.0, 360.0]°, got {v!r}")
    return _ScanOptions(relax, kind, atom_indices, start_val, end_val, n_steps)


class _AlternatingConstraint:
    """Alternating projection combining ASE ``FixInternals`` with fixed-atom constraints cleanly."""

    def __init__(self, internal: Any, others: Sequence[Any]) -> None:
        self._internal = internal
        self._others = list(others)

    def adjust_positions(self, atoms: Any, newpositions: Any) -> None:
        import numpy as np_m

        for _ in range(48):
            prev = newpositions.copy()
            self._internal.adjust_positions(atoms, newpositions)
            for c in self._others:
                c.adjust_positions(atoms, newpositions)
            if float(np_m.max(np_m.abs(newpositions - prev))) < 1e-10:
                break

    def adjust_forces(self, atoms: Any, forces: Any) -> None:
        import numpy as np_m

        for _ in range(48):
            prev = forces.copy()
            for c in self._others:
                c.adjust_forces(atoms, forces)
            self._internal.adjust_forces(atoms, forces)
            if float(np_m.max(np_m.abs(forces - prev))) < 1e-10:
                break
        for c in self._others:
            c.adjust_forces(atoms, forces)

    def get_removed_dof(self, atoms: Any) -> int:
        return sum(int(c.get_removed_dof(atoms)) for c in self._others) + int(self._internal.get_removed_dof(atoms))

    def todict(self) -> dict[str, Any]:
        return {}

    def copy(self) -> "_AlternatingConstraint":
        return _AlternatingConstraint(
            self._internal.copy() if hasattr(self._internal, "copy") else self._internal,
            [c.copy() if hasattr(c, "copy") else c for c in self._others],
        )


def _unwrap_actual(kind: str, actual: float, target: float) -> float:
    """Keep dihedral values continuous relative to ``target`` across ±180° (S4)."""
    if kind != "dihedral":
        return float(actual)
    return float(target) + (((float(actual) - float(target) + 180.0) % 360.0) - 180.0)


def _scan_reply(
    *,
    frame: _Frame,
    sopts: _ScanOptions,
    targets: Sequence[float],
    actuals: Sequence[float],
    energies: Sequence[float | None],
    forces: Sequence[float | None],
    converged: Sequence[bool],
    frames_pos: Sequence[Any],
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    labels = [f"{frame.symbols[i]}{i + 1}" for i in sopts.atom_indices]
    unit = SCAN_UNITS[sopts.constraint_kind]
    rows_all = [[[float(c) for c in row] for row in fp] for fp in frames_pos]
    op_params = None
    if sopts.n_steps == 1 and rows_all:
        final = rows_all[0]
        moved = [
            i for i in range(frame.n)
            if math.sqrt(sum((final[i][k] - float(frame.positions[i, k])) ** 2 for k in range(3))) > _MOVED_TOL
        ]
        if moved:
            op_params = {
                "uids": [int(frame.uids[i]) for i in moved],
                "positions": [final[i] for i in moved],
                "source": f"constrained_{sopts.relax.backend}",
                "metadata": _plain({
                    "backend": sopts.relax.backend,
                    "constraint_kind": sopts.constraint_kind,
                    "atom_indices": list(sopts.atom_indices),
                    "target_value": targets[0],
                    "actual_value": actuals[0],
                    "energy_ev": energies[0],
                    "max_force_ev_a": forces[0],
                    "converged": converged[0],
                    **dict(details or {}),
                }),
            }
    coord_text = "–".join(labels)
    lbl = _backend_label(sopts.relax)
    if sopts.n_steps == 1:
        summary = f"Constrained {sopts.constraint_kind} ({coord_text} = {actuals[0]:.3f} {unit}) · {lbl}"
        if energies[0] is not None:
            summary += f" · E = {energies[0]:.4f} eV"
        if not converged[0]:
            summary += " (not converged)"
    else:
        n_conv = sum(1 for c in converged if c)
        summary = (
            f"1D {sopts.constraint_kind} scan ({coord_text}: {targets[0]:.2f} → {targets[-1]:.2f} {unit}, "
            f"{sopts.n_steps} steps, {n_conv}/{sopts.n_steps} converged) · {lbl}"
        )
    return {
        "backend": sopts.relax.backend,
        "constraint_kind": sopts.constraint_kind,
        "atom_indices": list(sopts.atom_indices),
        "atom_labels": labels,
        "unit": unit,
        "uids": [int(u) for u in frame.uids],
        "target_values": [float(v) for v in targets],
        "actual_values": [float(v) for v in actuals],
        "energies_ev": _plain(list(energies)),
        "max_forces_ev_a": _plain(list(forces)),
        "converged": [bool(c) for c in converged],
        "frames_positions": rows_all,
        "summary": summary,
        "op_params": op_params,
        "metadata": _plain({"backend": sopts.relax.backend, **dict(details or {})}),
    }


def _scan_declash(
    frame: _Frame,
    sopts: _ScanOptions,
    np: Any,
    *,
    emit_cb: Callable[..., None] | None = _emit,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    opts = sopts.relax
    frozen = frame.fixed_axes.copy()
    frozen[~_selected(frame, opts, np)] = True
    if all(bool(frozen[i].any()) for i in sopts.atom_indices):
        raise _invalid("Cannot constrain internal coordinate: all selected constraint atoms are fixed")
    targets = [sopts.start_value] if sopts.n_steps == 1 else np.linspace(sopts.start_value, sopts.end_value, sopts.n_steps).tolist()
    pos = frame.positions.copy()
    bfs_ctx = _prepare_bond_bfs_ctx(frame, np)
    actuals: list[float] = []
    frames_pos: list[Any] = []
    conv_flags: list[bool] = []
    for k, tgt in enumerate(targets):
        if cancel_event is not None and cancel_event.is_set():
            raise RelaxWorkerError("Cancelled", error_kind="cancelled")
        pos = _apply_internal_move(pos, frame, sopts.constraint_kind, sopts.atom_indices, float(tgt), frozen, np, bfs_ctx=bfs_ctx)
        # Relieve clashes on non-constraint free atoms (S9: check .any(axis=1).all() to respect partial fixed_axes)
        sub_fixed = frozen.copy()
        for idx in sopts.atom_indices:
            sub_fixed[idx] = True
        if not sub_fixed.any(axis=1).all():
            sub_frame = _Frame(frame.symbols, pos, frame.cell, frame.pbc, frame.uids, sub_fixed)
            rep = _declash_standalone(sub_frame, opts, np)
            pos = np.asarray(rep["positions"], dtype=float).reshape(frame.n, 3)
            conv = bool(rep.get("converged", True))
        else:
            conv = True
        actual = _unwrap_actual(
            sopts.constraint_kind,
            _measure_internal(pos, frame, sopts.constraint_kind, sopts.atom_indices, np),
            float(tgt),
        )
        actuals.append(actual)
        frames_pos.append(pos.copy())
        conv_flags.append(conv)
        if emit_cb is not None:
            emit_cb(
                "scan_step",
                backend="declash",
                scan_index=k,
                n_steps=sopts.n_steps,
                target_value=float(tgt),
                actual_value=actual,
                energy_ev=None,
                max_force_ev_a=None,
                converged=conv,
            )
    return _scan_reply(
        frame=frame,
        sopts=sopts,
        targets=targets,
        actuals=actuals,
        energies=[None] * len(targets),
        forces=[None] * len(targets),
        converged=conv_flags,
        frames_pos=frames_pos,
        details={"steps_per_point": opts.max_steps},
    )


def _scan_ase(frame: _Frame, sopts: _ScanOptions, np: Any) -> dict[str, Any]:
    opts = sopts.relax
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
    if all(bool(frozen[i].all()) for i in sopts.atom_indices):
        raise _invalid("Cannot constrain internal coordinate: all selected constraint atoms are fixed")
    ase = _require("ase", "ase", "ASE")
    optimize = _require("ase.optimize", "ase", "ASE")
    constraints = _require("ase.constraints", "ase", "ASE")
    atoms = ase.Atoms(frame.symbols, positions=frame.positions, cell=frame.cell, pbc=frame.pbc)
    # S2: Give fully-frozen atoms large virtual mass so mass-weighted FixInternals shifts free atoms cleanly
    full_frozen = frozen.all(axis=1)
    if bool(full_frozen.any()):
        masses = np.asarray(atoms.get_masses(), dtype=float)
        masses[full_frozen] = 1e6
        atoms.set_masses(masses)
    label = _backend_label(opts)
    _emit("status", backend=opts.backend, message=f"Loading {label}")
    atoms.calc, details = _get_calculator(opts, atoms)
    fixed_constraints = _ase_constraints(constraints, frozen, frame.cell, np)

    targets = [sopts.start_value] if sopts.n_steps == 1 else np.linspace(sopts.start_value, sopts.end_value, sopts.n_steps).tolist()
    pos = frame.positions.copy()
    bfs_ctx = _prepare_bond_bfs_ctx(frame, np)
    use_mic = bool(frame.cell is not None and any(frame.pbc))

    actuals: list[float] = []
    energies: list[float | None] = []
    forces_out: list[float | None] = []
    conv_flags: list[bool] = []
    frames_pos: list[Any] = []

    for k, tgt in enumerate(targets):
        pos = _apply_internal_move(
            pos,
            frame,
            sopts.constraint_kind,
            sopts.atom_indices,
            float(tgt),
            frozen,
            np,
            bfs_ctx=bfs_ctx,
            allow_partial_skip=True,
        )
        atoms.set_constraint([])
        atoms.set_positions(pos)
        idx_list = list(sopts.atom_indices)
        try:
            if sopts.constraint_kind == "distance" and frame.n <= 2:
                # ASE FixInternals requires 3*N > 6 (fails on diatomics); FixBondLength handles 2-atom systems cleanly
                internal = constraints.FixBondLength(idx_list[0], idx_list[1])
            elif sopts.constraint_kind == "distance":
                internal = constraints.FixInternals(bonds=[[float(tgt), idx_list]], mic=use_mic)
            elif sopts.constraint_kind == "angle":
                internal = constraints.FixInternals(angles_deg=[[float(tgt), idx_list]], mic=use_mic)
            else:
                internal = constraints.FixInternals(dihedrals_deg=[[float(tgt), idx_list]], mic=use_mic)
        except TypeError as exc:
            raise RelaxWorkerError(
                f"Constrained internal scan requires ASE >= 3.22 in {sys.executable} ({exc})",
                error_kind="missing_backend",
            ) from exc
        if fixed_constraints:
            atoms.set_constraint([_AlternatingConstraint(internal, fixed_constraints)])
        else:
            atoms.set_constraint([internal])

        opt_cls = optimize.BFGS if opts.optimizer == "bfgs" else optimize.LBFGS
        optimizer = opt_cls(atoms, logfile=None)
        if sopts.n_steps == 1:
            def report(opt: Any = optimizer) -> None:
                f_arr = atoms.get_forces()
                _emit(
                    "step",
                    backend=opts.backend,
                    step=int(opt.nsteps),
                    max_steps=opts.max_steps,
                    energy_ev=float(atoms.get_potential_energy()),
                    max_force_ev_a=float(np.linalg.norm(f_arr, axis=1).max()),
                )

            optimizer.attach(report, interval=1)
        optimizer.run(fmax=opts.fmax, steps=opts.max_steps)

        energy = float(atoms.get_potential_energy())
        force = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
        final = np.asarray(atoms.get_positions(), dtype=float).reshape(frame.n, 3)
        if not np.all(np.isfinite(final)):
            raise RelaxWorkerError(
                f"{RELAX_BACKENDS[opts.backend]} diverged to non-finite coordinates at scan step {k + 1}",
                error_kind="worker_failed",
            )
        pos = final
        actual = _unwrap_actual(
            sopts.constraint_kind,
            _measure_internal(pos, frame, sopts.constraint_kind, sopts.atom_indices, np),
            float(tgt),
        )
        conv = bool(force <= opts.fmax)
        actuals.append(actual)
        energies.append(energy)
        forces_out.append(force)
        conv_flags.append(conv)
        frames_pos.append(pos.copy())
        _emit(
            "scan_step",
            backend=opts.backend,
            scan_index=k,
            n_steps=sopts.n_steps,
            target_value=float(tgt),
            actual_value=actual,
            energy_ev=energy,
            max_force_ev_a=force,
            converged=conv,
        )

    return _scan_reply(
        frame=frame,
        sopts=sopts,
        targets=targets,
        actuals=actuals,
        energies=energies,
        forces=forces_out,
        converged=conv_flags,
        frames_pos=frames_pos,
        details={**details, "optimizer": opts.optimizer, "fmax": opts.fmax},
    )


def _cmd_constrained_scan(request: Mapping[str, Any]) -> dict[str, Any]:
    np = _numpy()
    frame = _frame(request.get("structure"), np)
    sopts = _scan_options(request, frame.n)
    if sopts.relax.backend == "declash":
        return _scan_declash(frame, sopts, np)
    return _scan_ase(frame, sopts, np)


_COMMANDS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "probe": _cmd_probe,
    "smiles_to_3d": _cmd_smiles_to_3d,
    "relax": _cmd_relax,
    "constrained_scan": _cmd_constrained_scan,
    "inspect_mace_model": _cmd_inspect_mace_model,
}


def _handle(request: Any) -> dict[str, Any]:
    if not isinstance(request, Mapping):
        raise _invalid("request: expected a JSON object")
    command = _choice(request.get("command"), tuple(_COMMANDS), "command", "")
    return _COMMANDS[command](request)


def _checkpoint_stamp(model: str | None) -> tuple[int | None, int | None]:
    text = str(model or "")
    if not text.startswith("file:"):
        return None, None
    path = Path(text.removeprefix("file:"))
    try:
        st = path.stat()
        return int(st.st_mtime_ns), int(st.st_size)
    except OSError:
        return -1, -1


def _calc_cache_key(opts: _RelaxOptions) -> tuple[Any, ...]:
    if opts.backend == "ase_emt":
        return ("ase_emt", None, None, "", "", "", None, None)
    mtime_ns, size = _checkpoint_stamp(opts.model)
    return (
        opts.backend,
        opts.model,
        opts.head or "",
        opts.device,
        opts.dtype,
        opts.cueq,
        mtime_ns,
        size,
    )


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
        except Exception as exc:  # noqa: BLE001  # process boundary: host displays error instead of bare exit code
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


def _serve_daemon() -> int:
    """Persistent JSON-lines worker: keeps loaded MACE/EMT calculators warm across requests."""
    global _DAEMON_EMIT_CB, _DAEMON_CALC_GETTER
    if sys.stdout is not None:
        sys.stdout.flush()
    reply_fd = os.dup(1)
    out: Any = None
    prev_emit = _DAEMON_EMIT_CB
    prev_getter = _DAEMON_CALC_GETTER
    cache: dict[str, Any] = {"key": None, "calc": None, "details": None}
    write_lock = threading.Lock()
    active_id: list[Any] = [None]

    def _write_line(obj: Mapping[str, Any]) -> None:
        payload = json.dumps(_plain(obj), allow_nan=False).encode("utf-8") + b"\n"
        with write_lock:
            out.write(payload)
            out.flush()

    def _daemon_emit(event: str, fields: Mapping[str, Any]) -> None:
        _write_line({"type": "step_update", "id": active_id[0], "atmos_event": event, **dict(fields)})

    def _release_cache() -> None:
        had_calc = cache["calc"] is not None
        cache["key"] = None
        cache["calc"] = None
        cache["details"] = None
        if had_calc:
            gc.collect()
            torch_mod = sys.modules.get("torch")
            cuda = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
            if cuda is not None and getattr(cuda, "is_available", lambda: False)():
                try:
                    cuda.empty_cache()
                except (RuntimeError, AttributeError):
                    pass

    def _daemon_get_calc(opts: _RelaxOptions, atoms: Any) -> tuple[Any, dict[str, Any]]:
        key = _calc_cache_key(opts)
        if cache["calc"] is not None and cache["key"] == key:
            calc = cache["calc"]
            details = dict(cache["details"] or {})
            if opts.backend == "mace":
                first = (getattr(calc, "models", None) or [None])[0]
                supported = _model_elements(first)
                if supported is not None:
                    missing = sorted(set(atoms.get_chemical_symbols()) - set(supported))
                    if missing:
                        raise _invalid(f"MACE model does not support element(s): {', '.join(missing)}")
            if hasattr(calc, "reset"):
                try:
                    calc.reset()
                except (RuntimeError, AttributeError, ValueError):
                    pass
            return calc, details
        _release_cache()
        calc, details = _CALCULATORS[opts.backend](opts, atoms)
        cache["key"] = key
        cache["calc"] = calc
        cache["details"] = dict(details)
        return calc, details

    try:
        os.dup2(2, 1)  # stray prints from backends land on stderr, not in JSON-lines stdout
        sys.stdout = sys.stderr
        out = os.fdopen(reply_fd, "wb", buffering=0)
        _DAEMON_EMIT_CB = _daemon_emit
        _DAEMON_CALC_GETTER = _daemon_get_calc
        while True:
            raw = sys.stdin.buffer.readline()
            if not raw:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            req_id: Any = None
            try:
                req = json.loads(line)
                if not isinstance(req, Mapping):
                    raise _invalid("request: expected a JSON object")
                req_id = req.get("id")
                active_id[0] = req_id
                cmd = str(req.get("command") or "").strip().lower()
                if cmd in ("release", "unload"):
                    _release_cache()
                    reply: dict[str, Any] = {"ok": True, "id": req_id, "released": True}
                elif cmd in ("shutdown", "quit", "exit"):
                    _release_cache()
                    _write_line({"ok": True, "id": req_id, "shutdown": True})
                    break
                else:
                    reply = {"ok": True, "id": req_id, **_handle(req)}
            except RelaxWorkerError as exc:
                reply = {"ok": False, "id": req_id, "error": str(exc), "error_kind": exc.error_kind}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                reply = {"ok": False, "id": req_id, "error": f"request is not valid JSON: {exc}", "error_kind": "invalid_input"}
            except Exception as exc:  # noqa: BLE001  # daemon IPC boundary reports worker failures to host
                reply = {
                    "ok": False,
                    "id": req_id,
                    "error": f"{type(exc).__name__}: {exc}",
                    "error_kind": "worker_failed",
                    "traceback": traceback.format_exc(limit=12),
                }
            finally:
                active_id[0] = None
            _write_line(reply)
    finally:
        _DAEMON_EMIT_CB = prev_emit
        _DAEMON_CALC_GETTER = prev_getter
        _release_cache()
        if out is not None:
            try:
                out.close()
            except OSError:
                pass
        else:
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


_ACTIVE_DAEMONS: weakref.WeakSet["RelaxWorkerDaemon"] = weakref.WeakSet()
_ACTIVE_DAEMONS_LOCK = threading.Lock()


def _shutdown_all_daemons() -> None:
    with _ACTIVE_DAEMONS_LOCK:
        daemons = list(_ACTIVE_DAEMONS)
    for daemon in daemons:
        try:
            daemon.shutdown()
        except (OSError, RuntimeError, subprocess.SubprocessError):
            pass


atexit.register(_shutdown_all_daemons)


def _read_json_lines(stream: Any, sink: queue.Queue[dict[str, Any] | None]) -> None:
    try:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                sink.put(msg)
    except OSError:
        pass
    finally:
        sink.put(None)
        try:
            stream.close()
        except OSError:
            pass


class RelaxWorkerDaemon:
    """Managed ``--daemon`` worker client keeping loaded MACE/EMT calculators warm across requests.

    Thread-safe via ``_io_lock``. Cancelling or timing out kills the active subprocess immediately and
    respawns a fresh worker on the next request so stale stdout is never consumed. Registered with
    ``atexit`` so no orphan worker processes survive process exit.
    """

    def __init__(self) -> None:
        self._io_lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._stdout_queue: queue.Queue[dict[str, Any] | None] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._stderr_events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._reader_threads: list[threading.Thread] = []
        self._running_python: str = ""
        self._running_script: str = ""
        self._req_seq: int = 0
        with _ACTIVE_DAEMONS_LOCK:
            _ACTIVE_DAEMONS.add(self)

    def is_alive(self) -> bool:
        with self._proc_lock:
            return self._proc is not None and self._proc.poll() is None

    def _start_locked(self, python: str, script: Path) -> None:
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
            proc = subprocess.Popen([python, str(script), "--daemon"], **popen_kwargs)
        except OSError as exc:
            raise RelaxWorkerError(f"Could not start {python}: {exc}", error_kind="bad_python") from exc
        q: queue.Queue[dict[str, Any] | None] = queue.Queue()
        tail: deque[str] = deque(maxlen=40)
        events: queue.Queue[dict[str, Any]] = queue.Queue()
        threads = [
            threading.Thread(target=_read_json_lines, args=(proc.stdout, q), daemon=True),
            threading.Thread(target=_watch_stderr, args=(proc.stderr, events, tail), daemon=True),
        ]
        for t in threads:
            t.start()
        with self._proc_lock:
            self._proc = proc
        self._stdout_queue = q
        self._stderr_tail = tail
        self._stderr_events = events
        self._reader_threads = threads
        self._running_python = python
        self._running_script = str(script)

    def _stop_proc_locked(self) -> None:
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            _stop(proc)
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        for t in self._reader_threads:
            t.join(timeout=1.0)
        self._reader_threads = []
        self._stdout_queue = None
        self._running_python = ""
        self._running_script = ""

    def _send_and_wait_locked(
        self,
        payload: Mapping[str, Any],
        *,
        python: str,
        timeout_s: float | None,
        cancel_event: threading.Event | None,
        on_progress: Callable[[dict[str, Any]], None] | None,
    ) -> dict[str, Any]:
        self._req_seq += 1
        req_id = self._req_seq
        line = json.dumps({"id": req_id, **_plain(dict(payload))}, allow_nan=False).encode("utf-8") + b"\n"
        with self._proc_lock:
            proc = self._proc
        if proc is None or proc.stdin is None:
            raise RelaxWorkerError("Relax daemon is not running", error_kind="worker_failed")
        proc.stdin.write(line)
        proc.stdin.flush()
        q = self._stdout_queue
        if q is None:
            raise RelaxWorkerError("Relax daemon stdout queue missing", error_kind="worker_failed")
        deadline = None if timeout_s is None else time.monotonic() + float(timeout_s)
        while True:
            _deliver(self._stderr_events, on_progress)
            if cancel_event is not None and cancel_event.is_set():
                self._stop_proc_locked()
                raise RelaxWorkerError("Cancelled", error_kind="cancelled")
            if deadline is not None and time.monotonic() > deadline:
                self._stop_proc_locked()
                raise RelaxWorkerError(f"The worker did not finish within {float(timeout_s):g} s", error_kind="timeout")
            try:
                msg = q.get(timeout=_POLL_S)
            except queue.Empty:
                if proc.poll() is not None:
                    if self._reader_threads:
                        self._reader_threads[0].join(timeout=0.5)
                    if not q.empty():
                        continue
                    msg = None
                else:
                    continue
            if msg is None:
                _deliver(self._stderr_events, on_progress)
                rc = proc.returncode
                detail = "\n".join(self._stderr_tail) or "no output"
                self._stop_proc_locked()
                raise RelaxWorkerError(
                    f"The worker ({python}) exited with code {rc} without a reply:\n{detail}",
                    error_kind="worker_failed",
                )
            if msg.get("id") != req_id:
                continue
            if msg.get("type") == "step_update":
                if on_progress is not None:
                    on_progress(msg)
                continue
            if "ok" in msg:
                _deliver(self._stderr_events, on_progress)
                if not msg.get("ok"):
                    raise RelaxWorkerError(
                        str(msg.get("error") or "worker error"),
                        error_kind=str(msg.get("error_kind") or "worker_failed"),
                    )
                return msg

    def request(
        self,
        payload: Mapping[str, Any],
        *,
        python_exe: str | os.PathLike[str] | None = None,
        timeout_s: float | None = 120.0,
        cancel_event: threading.Event | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Send one JSON request over stdin/stdout to the warm daemon (spawning/respawning as needed)."""
        if cancel_event is not None and cancel_event.is_set():
            raise RelaxWorkerError("Cancelled before the worker started", error_kind="cancelled")
        try:
            json.dumps(_plain(dict(payload)), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise _invalid(f"payload is not JSON-serializable: {exc}") from exc
        python = resolve_worker_python(python_exe)
        script = _worker_script()
        with self._io_lock:
            if cancel_event is not None and cancel_event.is_set():
                raise RelaxWorkerError("Cancelled before the worker started", error_kind="cancelled")
            with self._proc_lock:
                cur_proc = self._proc
            if (
                cur_proc is None
                or cur_proc.poll() is not None
                or self._running_python != python
                or self._running_script != str(script)
            ):
                self._stop_proc_locked()
                self._start_locked(python, script)
            try:
                return self._send_and_wait_locked(
                    payload,
                    python=python,
                    timeout_s=timeout_s,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )
            except OSError:
                # Broken pipe if the idle worker exited right before write: respawn once cleanly.
                self._stop_proc_locked()
                self._start_locked(python, script)
                return self._send_and_wait_locked(
                    payload,
                    python=python,
                    timeout_s=timeout_s,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )

    def release(self, *, timeout_s: float = 5.0) -> bool:
        """Unload cached calculators inside the running daemon without killing it."""
        if not self.is_alive():
            return False
        if not self._io_lock.acquire(timeout=0.1):
            return False
        try:
            if not self.is_alive():
                return False
            try:
                self._send_and_wait_locked(
                    {"command": "release"},
                    python=self._running_python or sys.executable,
                    timeout_s=timeout_s,
                    cancel_event=None,
                    on_progress=None,
                )
                return True
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                self._stop_proc_locked()
                return False
        finally:
            self._io_lock.release()

    def shutdown(self, *, timeout_s: float = 1.0) -> None:
        """Gracefully shut down (or kill if busy) the daemon subprocess."""
        if self._io_lock.acquire(timeout=0.15):
            try:
                with self._proc_lock:
                    proc = self._proc
                if proc is not None and proc.poll() is None and proc.stdin is not None:
                    try:
                        self._req_seq += 1
                        msg = json.dumps({"id": self._req_seq, "command": "shutdown"}).encode("utf-8") + b"\n"
                        proc.stdin.write(msg)
                        proc.stdin.flush()
                        proc.wait(timeout=timeout_s)
                    except (OSError, subprocess.SubprocessError, ValueError):
                        pass
                self._stop_proc_locked()
            finally:
                self._io_lock.release()
            return
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            _stop(proc)


def probe_relax_backends(
    *,
    python_exe: str | os.PathLike[str] | None = None,
    timeout_s: float | None = 20.0,
    cancel_event: threading.Event | None = None,
    daemon: RelaxWorkerDaemon | None = None,
) -> WorkerProbeResult:
    """Which backends the worker interpreter can run (found by package lookup, nothing heavy is imported)."""
    dispatch = daemon.request if daemon is not None else run_relax_worker
    reply = dispatch({"command": "probe"}, python_exe=python_exe, timeout_s=timeout_s, cancel_event=cancel_event)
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
    daemon: RelaxWorkerDaemon | None = None,
) -> Smiles3DResult:
    """3D coordinates for ``smiles`` from RDKit (ETKDGv3, then MMFF94 / UFF unless ``optimize="none"``)."""
    clean_smiles = _line(smiles, "smiles", limit=2000)
    if clean_smiles is None:
        raise _invalid("smiles: expected a SMILES string")
    opt = _choice(optimize, SMILES_OPTIMIZERS, "optimize", "mmff94")
    seed_i = _integer(seed, "seed", minimum=0, maximum=2**31 - 1)
    request = {"command": "smiles_to_3d", "smiles": clean_smiles, "optimize": opt, "seed": seed_i}
    dispatch = daemon.request if daemon is not None else run_relax_worker
    reply = dispatch(request, python_exe=python_exe, timeout_s=timeout_s, cancel_event=cancel_event)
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
    trust_checkpoint: bool = False,
    daemon: RelaxWorkerDaemon | None = None,
) -> MaceModelInfo:
    """Heads, dtype, cutoff and elements of a local MACE checkpoint (read on the CPU in the worker)."""
    file = _mace_model_file(os.fspath(path))
    dispatch = daemon.request if daemon is not None else run_relax_worker
    reply = dispatch(
        {"command": "inspect_mace_model", "path": str(file), "trust_checkpoint": bool(trust_checkpoint)},
        python_exe=python_exe,
        timeout_s=timeout_s,
        cancel_event=cancel_event,
    )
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
    daemon: RelaxWorkerDaemon | None = None,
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
    dispatch = daemon.request if daemon is not None else run_relax_worker
    reply = dispatch(request, python_exe=python_exe, timeout_s=timeout_s, cancel_event=cancel_event, on_progress=on_progress)
    return _relax_result(reply)


def _scan_result(reply: Mapping[str, Any]) -> ScanResult:
    op_params = reply.get("op_params")
    return ScanResult(
        backend=str(reply["backend"]),
        constraint_kind=str(reply["constraint_kind"]),
        atom_indices=tuple(int(i) for i in reply["atom_indices"]),
        atom_labels=tuple(str(s) for s in reply["atom_labels"]),
        unit=str(reply["unit"]),
        uids=tuple(int(u) for u in reply["uids"]),
        target_values=tuple(float(v) for v in reply["target_values"]),
        actual_values=tuple(float(v) for v in reply["actual_values"]),
        energies_ev=tuple(None if v is None else float(v) for v in reply["energies_ev"]),
        max_forces_ev_a=tuple(None if v is None else float(v) for v in reply["max_forces_ev_a"]),
        converged=tuple(bool(c) for c in reply["converged"]),
        frames_positions=tuple(tuple(_xyz(row) for row in fr) for fr in reply["frames_positions"]),
        summary=str(reply.get("summary", "")),
        op_params=dict(op_params) if op_params else None,
        metadata=dict(reply.get("metadata") or {}),
    )


def run_constrained_scan(
    structure: Mapping[str, Any],
    *,
    constraint_kind: str,
    atom_indices: Sequence[int],
    start_value: float,
    end_value: float | None = None,
    n_steps: int = 1,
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
    python_exe: str | os.PathLike[str] | None = None,
    timeout_s: float | None = 600.0,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    in_process_declash: bool = True,
    daemon: RelaxWorkerDaemon | None = None,
) -> ScanResult:
    """Run a single-target constrained relax (``n_steps=1``) or 1D relaxed PES scan (``n_steps>=2``)."""
    payload_struct = _structure_payload(structure)
    n_atoms = len(payload_struct.get("symbols") or ())
    request = _plain({
        "command": "constrained_scan",
        "structure": payload_struct,
        "constraint_kind": constraint_kind,
        "atom_indices": [int(i) for i in atom_indices],
        "start_value": start_value,
        "end_value": start_value if end_value is None else end_value,
        "n_steps": n_steps,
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
    })
    sopts = _scan_options(request, n_atoms)
    request["model"] = sopts.relax.model
    if cancel_event is not None and cancel_event.is_set():
        raise RelaxWorkerError("Cancelled before constrained scan started", error_kind="cancelled")
    if sopts.relax.backend == "declash" and in_process_declash and python_exe is None:
        np = _numpy()
        frame = _frame(request["structure"], np)

        def _inproc_emit(event: str, **fields: Any) -> None:
            if on_progress is not None:
                on_progress({"atmos_event": event, **_plain(fields)})

        return _scan_result(_scan_declash(frame, sopts, np, emit_cb=_inproc_emit, cancel_event=cancel_event))
    dispatch = daemon.request if daemon is not None else run_relax_worker
    reply = dispatch(request, python_exe=python_exe, timeout_s=timeout_s, cancel_event=cancel_event, on_progress=on_progress)
    return _scan_result(reply)


__all__ = [
    "CUEQ_MODES",
    "DEFAULT_MACE_MODEL",
    "DEVICES",
    "ERROR_KINDS",
    "MACE_DTYPES",
    "MACE_FOUNDATION_MODELS",
    "MAX_SCAN_STEPS",
    "MLIP_BACKENDS",
    "RELAX_BACKENDS",
    "SCAN_ATOM_COUNTS",
    "SCAN_KINDS",
    "SCAN_UNITS",
    "MaceModelInfo",
    "RelaxResult",
    "RelaxWorkerDaemon",
    "RelaxWorkerError",
    "ScanResult",
    "Smiles3DResult",
    "WorkerProbeResult",
    "build_smiles_3d",
    "inspect_mace_model",
    "mace_model_label",
    "probe_relax_backends",
    "resolve_worker_python",
    "run_constrained_scan",
    "run_quick_relax",
    "run_relax_worker",
]


if __name__ == "__main__":
    if "--daemon" in sys.argv[1:]:
        sys.exit(_serve_daemon())
    sys.exit(_serve())
