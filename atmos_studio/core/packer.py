"""Solvent and electrolyte box packer for slabs and standalone periodic cells.

Supports two backends with one unified API:
- External ``packmol`` when installed on ``PATH`` (or passed explicitly via ``packmol_exe``), the
  target cell is orthorhombic, and the packing band lies within ``[0, h_c]``.
- Built-in NumPy periodic packer using Haar-uniform SO(3) rotations and exact reduced-basis
  minimum-image collision checking, which handles orthorhombic, triclinic / hexagonal slabs,
  centered slabs, and c-wrapped slabs with zero external dependencies.

Every newly packed molecule receives a unique positive integer ``scalars["mol_id"]`` so LAMMPS
export and molecular COM MSD analysis work out of the box.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from typing import Any, Mapping, Sequence

import numpy as np

from atmos_studio.core.edit_tools import structure_cell
from atmos_studio.core.fragments import Fragment, get_fragment
from atmos_studio.elements import ATOMIC_MASSES

AVOGADRO = 6.02214076e23
DEFAULT_ATOMIC_MASS = 12.0
MAX_PACK_ATOMS = 20_000
DEFAULT_TOLERANCE_A = 2.0
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_ORTHO_TOL = 1e-6


class PackCancelledError(RuntimeError):
    """Raised when a running pack is cancelled via ``cancel_event``."""

    error_kind = "cancelled"


@dataclass(frozen=True)
class PackComponent:
    """One species to pack: a fragment library key and molecule count."""

    fragment_key: str
    count: int


@dataclass(frozen=True, eq=False)
class PackResult:
    """Packed neutral structure dict and diagnostic summary."""

    structure: dict[str, Any]
    n_molecules_added: int
    n_atoms_added: int
    requested_molecules: int
    backend: str  # "packmol" or "builtin"
    cell_lengths: tuple[float, float, float]
    summary: str
    warning: str | None = None


def find_packmol_executable(explicit: str | os.PathLike[str] | None = None) -> str | None:
    """Return path to ``packmol`` executable if available, else ``None``."""
    if explicit is not None:
        text = str(explicit).strip().strip('"')
        if not text:
            return None
        p = Path(os.path.expandvars(os.path.expanduser(text)))
        if p.is_file():
            return str(p.resolve())
        return shutil.which(text)
    return shutil.which("packmol")


def _resolve_components(
    components: Sequence[PackComponent | tuple[str, int] | Mapping[str, Any]],
) -> list[tuple[Fragment, int]]:
    if not components:
        raise ValueError("Specify at least one species to pack.")
    merged: dict[str, tuple[Fragment, int]] = {}
    for item in components:
        if isinstance(item, PackComponent):
            key, cnt = item.fragment_key, item.count
        elif isinstance(item, Mapping):
            key = str(item.get("fragment_key") or item.get("key") or "").strip()
            cnt = item.get("count", 0)
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            key, cnt = str(item[0]).strip(), item[1]
        else:
            raise ValueError(f"Invalid pack component: {item!r}")
        if isinstance(cnt, bool) or not isinstance(cnt, (int, np.integer)) or int(cnt) < 1:
            raise ValueError(f"Molecule count for {key!r} must be an integer >= 1, got {cnt!r}")
        frag = get_fragment(key)
        prev = merged.get(frag.key)
        merged[frag.key] = (frag, (prev[1] if prev else 0) + int(cnt))
    total_atoms = sum(len(f.symbols) * n for f, n in merged.values())
    if total_atoms > MAX_PACK_ATOMS:
        raise ValueError(
            f"Requested {total_atoms} packed atoms exceeds the safety limit of {MAX_PACK_ATOMS}; reduce counts."
        )
    return list(merged.values())


def estimate_box_length_from_density(
    components: Sequence[PackComponent | tuple[str, int] | Mapping[str, Any]],
    density_g_cm3: float,
) -> float:
    """Cubic periodic box side length (Å) matching target mass density ``density_g_cm3``."""
    rho = float(density_g_cm3)
    if not math.isfinite(rho) or rho <= 0.0:
        raise ValueError(f"Target density must be a positive finite number (g/cm³), got {density_g_cm3!r}")
    resolved = _resolve_components(components)
    total_mass_g_mol = 0.0
    for frag, count in resolved:
        mol_mass = sum(float(ATOMIC_MASSES.get(s, DEFAULT_ATOMIC_MASS)) for s in frag.symbols)
        total_mass_g_mol += mol_mass * count
    # 1 cm^3 = 1e24 Å^3
    vol_a3 = (total_mass_g_mol / AVOGADRO) / rho * 1e24
    return float(vol_a3 ** (1.0 / 3.0))


def _is_orthorhombic(cell: np.ndarray) -> bool:
    off = cell - np.diag(np.diag(cell))
    return bool(np.max(np.abs(off)) <= _ORTHO_TOL and np.all(np.diag(cell) > _ORTHO_TOL))


def _reduce_basis(vecs: np.ndarray) -> np.ndarray:
    """Pairwise Lagrange-Gauss size reduction of 1-3 lattice vectors."""
    b = np.array(vecs, dtype=np.float64, copy=True)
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


def _random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Haar-uniform random 3x3 rotation matrix in SO(3) (Shoemake quaternion method)."""
    u1, u2, u3 = rng.random(3)
    s1 = math.sqrt(1.0 - u1)
    s2 = math.sqrt(u1)
    t1 = 2.0 * math.pi * u2
    t2 = 2.0 * math.pi * u3
    x = s1 * math.sin(t1)
    y = s1 * math.cos(t1)
    z = s2 * math.sin(t2)
    w = s2 * math.cos(t2)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _centered_fragment_coords(frag: Fragment) -> np.ndarray:
    coords = np.asarray(frag.positions, dtype=np.float64).reshape(-1, 3)
    return coords - coords.mean(axis=0, keepdims=True)


def _join_warnings(*items: str | None) -> str | None:
    parts = [s.strip() for s in items if s and s.strip()]
    return "; ".join(parts) or None


def _charge_summary_warning(resolved: Sequence[tuple[Fragment, int]]) -> str | None:
    net_charge = sum(int(f.formal_charge) * count for f, count in resolved)
    open_shell = [f.key for f, _ in resolved if int(f.spin_multiplicity) > 1]
    notes: list[str] = []
    if net_charge != 0:
        notes.append(f"Packed species carry net formal charge {net_charge:+d}; consider adding counter-ions")
    if open_shell:
        notes.append(f"Open-shell species included: {', '.join(open_shell)}")
    return _join_warnings(*notes)


def _write_xyz(path: Path, symbols: Sequence[str], positions: np.ndarray) -> None:
    lines = [str(len(symbols)), "ATMOS packer"]
    for sym, (x, y, z) in zip(symbols, positions.tolist()):
        lines.append(f"{sym} {x:.8f} {y:.8f} {z:.8f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError("Packmol output XYZ is empty.")
    n = int(lines[0].strip())
    symbols: list[str] = []
    pos: list[list[float]] = []
    for raw in lines[2 : 2 + n]:
        parts = raw.split()
        if len(parts) < 4:
            continue
        symbols.append(parts[0])
        pos.append([float(parts[1]), float(parts[2]), float(parts[3])])
    if len(symbols) != n:
        raise ValueError(f"Packmol output XYZ expected {n} atoms, parsed {len(symbols)}.")
    arr = np.asarray(pos, dtype=np.float64).reshape(n, 3)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Packmol output XYZ contains non-finite coordinates.")
    return symbols, arr


def _verify_packmol_clearance(
    *,
    cell: np.ndarray,
    pbc: tuple[bool, bool, bool],
    all_positions: np.ndarray,
    mol_ids: Sequence[int],
    n_base: int,
    tolerance: float,
) -> None:
    """Verify Packmol's output respects minimum inter-molecular clearance (rejecting silent overlaps)."""
    n_total = len(all_positions)
    if n_total <= n_base or n_total > 4000:
        return  # skip O(N^2) check only for very large Packmol outputs (>4k atoms)
    L = np.diag(cell)
    mids = np.asarray(mol_ids, dtype=np.int64)
    min_ok = 0.90 * float(tolerance)
    min_ok2 = min_ok * min_ok
    for i in range(n_base, n_total):
        diff = all_positions[:i] - all_positions[i]
        mask = mids[:i] != mids[i]
        if not np.any(mask):
            continue
        d = diff[mask]
        for ax in range(3):
            if pbc[ax]:
                d[:, ax] -= np.round(d[:, ax] / float(L[ax])) * float(L[ax])
        d2 = np.einsum("ij,ij->i", d, d)
        if float(d2.min()) < min_ok2:
            raise RuntimeError(
                f"packmol output has close inter-molecular contact ({math.sqrt(float(d2.min())):.2f} Å < {tolerance:.2f} Å)"
            )


def _parse_axis_range(
    raw: Any,
    name: str,
    *,
    lo_bound: float | None = None,
    hi_bound: float | None = None,
    min_span: float = 1.5,
) -> tuple[float, float] | None:
    """Validate an optional ``(lo, hi)`` Cartesian subregion interval in Å (relative to cell origin)."""
    if raw is None:
        return None
    if not isinstance(raw, (tuple, list, np.ndarray)) or len(raw) != 2:
        raise ValueError(f"{name} must be a 2-tuple (lo, hi) in Å, got {raw!r}")
    a, b = raw[0], raw[1]
    if isinstance(a, bool) or isinstance(b, bool):
        raise ValueError(f"{name} bounds must be numbers, got {raw!r}")
    lo, hi = float(a), float(b)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{name} bounds must be finite numbers, got {raw!r}")
    if hi - lo < float(min_span):
        raise ValueError(f"{name} span ({hi - lo:.2f} Å) must be at least {min_span:.2f} Å (got [{lo:.2f}, {hi:.2f}])")
    if lo_bound is not None and lo < float(lo_bound) - 1e-6:
        raise ValueError(f"{name} lower bound {lo:.2f} Å lies below cell span [{lo_bound:.2f}, {hi_bound:.2f}] Å")
    if hi_bound is not None and hi > float(hi_bound) + 1e-6:
        raise ValueError(f"{name} upper bound {hi:.2f} Å exceeds cell span [{lo_bound:.2f}, {hi_bound:.2f}] Å")
    if lo_bound is not None:
        lo = max(lo, float(lo_bound))
    if hi_bound is not None:
        hi = min(hi, float(hi_bound))
    return (lo, hi)


def _cell_xy_bounds(cell: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    """Cartesian x and y extent spanned by the ``(a, b)`` surface parallelogram relative to origin."""
    a_v = cell[0]
    b_v = cell[1]
    corners = np.array([[0.0, 0.0], a_v[:2], b_v[:2], (a_v + b_v)[:2]], dtype=np.float64)
    return (
        (float(corners[:, 0].min()), float(corners[:, 0].max())),
        (float(corners[:, 1].min()), float(corners[:, 1].max())),
    )


def _run_packmol_orthorhombic(
    *,
    exe: str,
    cell: np.ndarray,
    origin: np.ndarray,
    pbc: tuple[bool, bool, bool],
    resolved: Sequence[tuple[Fragment, int]],
    z_lo: float,
    z_hi: float,
    tolerance: float,
    seed: int,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    base_symbols: Sequence[str] = (),
    base_positions: np.ndarray | None = None,
    timeout_s: float = 120.0,
) -> tuple[list[str], np.ndarray, list[int]]:
    """Run external ``packmol`` for an orthorhombic box or slab vacuum (optional xy subregion)."""
    lx, ly = float(cell[0, 0]), float(cell[1, 1])
    ox, oy, oz = float(origin[0]), float(origin[1]), float(origin[2])
    pad_xy = 0.5 * tolerance
    x_lo = pad_xy if x_range is None else float(x_range[0])
    x_hi = lx - pad_xy if x_range is None else float(x_range[1])
    y_lo = pad_xy if y_range is None else float(y_range[0])
    y_hi = ly - pad_xy if y_range is None else float(y_range[1])
    if x_hi <= x_lo or y_hi <= y_lo or z_hi <= z_lo:
        raise ValueError("Packing region is too small for the requested clearance tolerance.")

    with tempfile.TemporaryDirectory(prefix="atmos_packmol_") as td:
        tdir = Path(td)
        out_xyz = tdir / "packed_out.xyz"
        inp_lines = [
            f"tolerance {tolerance:.4f}",
            "filetype xyz",
            f"output {out_xyz.name}",
            f"seed {max(1, int(seed) % 2_000_000_000) if int(seed) != 0 else 12345}",
            "",
        ]
        if base_positions is not None and len(base_symbols) > 0:
            base_xyz = tdir / "base_slab.xyz"
            _write_xyz(base_xyz, base_symbols, base_positions)
            inp_lines.extend([
                f"structure {base_xyz.name}",
                "  number 1",
                "  fixed 0. 0. 0. 0. 0. 0.",
                "end structure",
                "",
            ])

        added_mol_ids_template: list[tuple[int, int]] = []  # (count, n_atoms_per_mol)
        for idx, (frag, count) in enumerate(resolved):
            f_xyz = tdir / f"comp_{idx}.xyz"
            _write_xyz(f_xyz, frag.symbols, _centered_fragment_coords(frag))
            inp_lines.extend([
                f"structure {f_xyz.name}",
                f"  number {count}",
                (
                    f"  inside box {ox + x_lo:.6f} {oy + y_lo:.6f} {oz + z_lo:.6f} "
                    f"{ox + x_hi:.6f} {oy + y_hi:.6f} {oz + z_hi:.6f}"
                ),
                "end structure",
                "",
            ])
            added_mol_ids_template.append((count, len(frag.symbols)))

        inp_text = "\n".join(inp_lines)
        try:
            proc = subprocess.run(
                [exe],
                input=inp_text.encode("utf-8"),
                cwd=str(tdir),
                capture_output=True,
                timeout=float(timeout_s),
                creationflags=_NO_WINDOW,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"packmol failed to run: {exc}") from exc

        stdout = proc.stdout.decode("utf-8", "replace")
        stderr = proc.stderr.decode("utf-8", "replace")
        forced_files = list(tdir.glob("*_FORCED*"))
        if forced_files or "ENDED WITHOUT PERFECT PACKING" in stdout.upper() or "STOP" in stderr.upper():
            raise RuntimeError("packmol ended without satisfying the clearance tolerance (_FORCED / imperfect packing)")
        if proc.returncode != 0 or not out_xyz.is_file():
            detail = (stderr.strip() or stdout.strip())[-300:]
            raise RuntimeError(f"packmol exited with code {proc.returncode}: {detail}")

        syms, pos = _read_xyz(out_xyz)
        n_base = len(base_symbols)
        expected_added = sum(c * m for c, m in added_mol_ids_template)
        if len(syms) != n_base + expected_added:
            raise RuntimeError(f"packmol produced {len(syms)} atoms, expected {n_base + expected_added}.")

        new_syms = syms[n_base:]
        new_pos = pos[n_base:]
        rel_mol_ids: list[int] = []
        mol_counter = 1
        for count, n_per in added_mol_ids_template:
            for _ in range(count):
                rel_mol_ids.extend([mol_counter] * n_per)
                mol_counter += 1

        check_mids = [0] * n_base + rel_mol_ids
        _verify_packmol_clearance(
            cell=cell,
            pbc=pbc,
            all_positions=pos,
            mol_ids=check_mids,
            n_base=n_base,
            tolerance=tolerance,
        )
        return new_syms, new_pos, rel_mol_ids


def _largest_circular_vacuum_gap(z_proj: np.ndarray, h_c: float) -> tuple[float, float]:
    """Return ``(gap_start, gap_end)`` of the largest periodic vacuum gap along ``[0, h_c)``.

    Handles bottom-aligned slabs, centered slabs (e.g. ``ASE center()``), and slabs wrapped
    across the c-boundary cleanly. ``gap_end`` may exceed ``h_c`` when the largest vacuum
    wraps across ``0 / h_c``.
    """
    if len(z_proj) == 0:
        return 0.0, float(h_c)
    z_mod = np.sort(np.mod(z_proj, h_c))
    if len(z_mod) == 1:
        return float(z_mod[0]), float(z_mod[0] + h_c)
    gaps = np.diff(z_mod)
    wrap_gap = float((z_mod[0] + h_c) - z_mod[-1])
    best_i = int(np.argmax(gaps))
    best_gap = float(gaps[best_i])
    if wrap_gap >= best_gap:
        return float(z_mod[-1]), float(z_mod[0] + h_c)
    return float(z_mod[best_i]), float(z_mod[best_i + 1])


def _pack_builtin_pbc(
    *,
    cell: np.ndarray,
    origin: np.ndarray,
    pbc: tuple[bool, bool, bool],
    resolved: Sequence[tuple[Fragment, int]],
    z_lo: float,
    z_hi: float,
    n_hat: np.ndarray,
    h_c: float,
    tolerance: float,
    seed: int,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    base_positions: np.ndarray | None = None,
    slab_wall_clip: bool = False,
    max_attempts_per_mol: int = 1200,
    cancel_event: threading.Event | None = None,
    density_hint: float | None = None,
) -> tuple[list[str], np.ndarray, list[int]]:
    """Built-in periodic collision-avoiding random-rotation packer for orthorhombic and triclinic cells."""
    rng = np.random.default_rng(int(seed))
    tol = float(tolerance)
    tol2 = tol * tol
    periodic_mask = np.array(pbc, dtype=bool)
    ortho = _is_orthorhombic(cell)

    if any(pbc):
        basis = _reduce_basis(cell[periodic_mask])
        gram = basis @ basis.T
        gram_inv = np.linalg.inv(gram)
        b_pinv = basis.T @ gram_inv  # (3, p)
        # Interplanar spacings d_k = 1 / sqrt((gram^-1)_kk) for exact fractional boundary filtering (S5)
        spacings = np.array([1.0 / math.sqrt(max(float(gram_inv[k, k]), 1e-18)) for k in range(len(basis))], dtype=np.float64)
        boundary_thresh = np.maximum(0.0, 0.5 - tol / np.maximum(spacings, 1e-9))
        combos = [s for s in itertools.product((-1, 0, 1), repeat=len(basis)) if any(s)]
        self_shifts = np.asarray(combos, dtype=np.float64) @ basis
        extra_shifts = np.zeros((0, 3), dtype=np.float64) if ortho else self_shifts
    else:
        basis = np.zeros((0, 3), dtype=np.float64)
        b_pinv = np.zeros((3, 0), dtype=np.float64)
        boundary_thresh = np.zeros(0, dtype=np.float64)
        extra_shifts = np.zeros((0, 3), dtype=np.float64)
        self_shifts = np.zeros((0, 3), dtype=np.float64)

    # Sort species largest-first (atom count, then spatial radius) for higher packing efficiency
    tasks: list[tuple[Fragment, np.ndarray, float, int]] = []
    for frag, count in resolved:
        local = _centered_fragment_coords(frag)
        rad = float(np.linalg.norm(local, axis=1).max()) if len(local) else 0.0
        tasks.append((frag, local, rad, count))
    tasks.sort(key=lambda t: (len(t[0].symbols), t[2]), reverse=True)

    n_base = 0 if base_positions is None else int(len(base_positions))
    total_new_atoms = sum(len(t[0].symbols) * t[3] for t in tasks)
    buf = np.empty((n_base + total_new_atoms, 3), dtype=np.float64)
    if n_base > 0 and base_positions is not None:
        buf[:n_base] = base_positions
    filled = n_base

    a_vec, b_vec, c_vec = cell[0], cell[1], cell[2]
    orth_L = np.diag(cell) if ortho else None

    def _has_clash(cand: np.ndarray) -> bool:
        if len(self_shifts) > 0 and len(cand) > 0:
            for s in self_shifts:
                d_self = cand[:, None, :] - (cand[None, :, :] + s[None, None, :])
                if float(np.einsum("ijk,ijk->ij", d_self, d_self).min()) < tol2:
                    return True
        if filled == 0:
            return False
        existing = buf[:filled]
        diff = existing[:, None, :] - cand[None, :, :]
        if ortho and orth_L is not None:
            for ax in range(3):
                if pbc[ax]:
                    L_ax = float(orth_L[ax])
                    diff[..., ax] -= np.round(diff[..., ax] / L_ax) * L_ax
            return bool(float(np.einsum("ijk,ijk->ij", diff, diff).min()) < tol2)
        if len(basis) > 0:
            frac_b = np.einsum("ijk,kl->ijl", diff, b_pinv)
            shift_int = np.round(frac_b)
            f_wrap = frac_b - shift_int
            # Subtract only periodic lattice shifts so non-periodic perpendicular Δz stays intact
            cart_wrap = diff - np.einsum("ijl,lk->ijk", shift_int, basis)
            d2 = np.einsum("ijk,ijk->ij", cart_wrap, cart_wrap)
            if float(d2.min()) < tol2:
                return True
            if len(extra_shifts) > 0:
                # Only pairs near the fundamental parallelepiped boundary can have a closer shifted image
                near_b = np.any(np.abs(f_wrap) > boundary_thresh[None, None, :], axis=-1)
                close_i, close_j = np.nonzero(near_b)
                if len(close_i) > 0:
                    sub = cart_wrap[close_i, close_j]
                    shifted = sub[:, None, :] + extra_shifts[None, :, :]
                    if float(np.einsum("pkc,pkc->pk", shifted, shifted).min()) < tol2:
                        return True
            return False
        return bool(float(np.einsum("ijk,ijk->ij", diff, diff).min()) < tol2)

    new_syms: list[str] = []
    new_pos_chunks: list[np.ndarray] = []
    rel_mol_ids: list[int] = []
    mol_counter = 1
    total_requested = sum(t[3] for t in tasks)
    placed_mols = 0

    for frag, local, _rad, count in tasks:
        m = len(frag.symbols)
        for _ in range(count):
            if cancel_event is not None and cancel_event.is_set():
                raise PackCancelledError("Cancelled while packing molecules")
            placed = False
            for attempt in range(max_attempts_per_mol):
                if cancel_event is not None and (attempt & 31) == 0 and cancel_event.is_set():
                    raise PackCancelledError("Cancelled while packing molecules")
                rot = _random_rotation(rng)
                rot_local = local @ rot.T
                if slab_wall_clip:
                    proj = rot_local @ n_hat
                    z_c_lo = z_lo - float(proj.min())
                    z_c_hi = z_hi - float(proj.max())
                    if z_c_hi < z_c_lo:
                        continue
                    z_target = float(rng.uniform(z_c_lo, z_c_hi))
                    w = z_target / h_c
                else:
                    w = float(rng.uniform(z_lo / h_c, z_hi / h_c))
                u = float(rng.random())
                v = float(rng.random())
                c_rel = u * a_vec + v * b_vec + w * c_vec
                if x_range is not None:
                    x_c_lo = float(x_range[0]) - float(rot_local[:, 0].min())
                    x_c_hi = float(x_range[1]) - float(rot_local[:, 0].max())
                    if x_c_hi < x_c_lo:
                        continue
                    c_rel[0] = float(rng.uniform(x_c_lo, x_c_hi))
                if y_range is not None:
                    y_c_lo = float(y_range[0]) - float(rot_local[:, 1].min())
                    y_c_hi = float(y_range[1]) - float(rot_local[:, 1].max())
                    if y_c_hi < y_c_lo:
                        continue
                    c_rel[1] = float(rng.uniform(y_c_lo, y_c_hi))
                if any(pbc):
                    # Wrap molecule COM into primary cell along unconstrained periodic axes while keeping molecules whole
                    if ortho and orth_L is not None:
                        constrained = (x_range is not None, y_range is not None, False)
                        for ax in range(3):
                            if pbc[ax] and not constrained[ax] and float(orth_L[ax]) > 1e-12:
                                c_rel[ax] = math.fmod(float(c_rel[ax]), float(orth_L[ax]))
                                if c_rel[ax] < 0.0:
                                    c_rel[ax] += float(orth_L[ax])
                    elif x_range is None and y_range is None:
                        f_c = c_rel @ np.linalg.inv(cell)
                        for ax in range(3):
                            if pbc[ax]:
                                f_c[ax] -= math.floor(float(f_c[ax]))
                        c_rel = f_c @ cell
                    elif pbc[2] and abs(float(c_vec[0])) < 1e-6 and abs(float(c_vec[1])) < 1e-6 and h_c > 1e-12:
                        # Vertical c-axis on triclinic slab: wrap only z for c-wrapped vacuum gaps without shifting xy
                        c_rel[2] = math.fmod(float(c_rel[2]), h_c)
                        if c_rel[2] < 0.0:
                            c_rel[2] += h_c
                center = origin + c_rel
                cand = center[None, :] + rot_local
                if not _has_clash(cand):
                    buf[filled : filled + m] = cand
                    filled += m
                    new_syms.extend(frag.symbols)
                    new_pos_chunks.append(cand)
                    rel_mol_ids.extend([mol_counter] * m)
                    mol_counter += 1
                    placed_mols += 1
                    placed = True
                    break
            if not placed:
                hint = ""
                if density_hint is not None and density_hint >= 0.7:
                    hint = " At liquid density (>= 0.7 g/cm³), install packmol on PATH or pack at ~0.6 g/cm³ / lower tolerance before MD."
                raise ValueError(
                    f"Could only pack {placed_mols}/{total_requested} molecule(s) "
                    f"(failed on {frag.key} with minimum clearance {tol:.2f} Å). "
                    f"Increase box size / slab vacuum, reduce count, or lower tolerance.{hint}"
                )

    new_pos = np.vstack(new_pos_chunks) if new_pos_chunks else np.zeros((0, 3), dtype=np.float64)
    return new_syms, new_pos, rel_mol_ids


def _build_packed_structure(
    *,
    symbols: list[str],
    positions: np.ndarray,
    cell: np.ndarray,
    origin: np.ndarray,
    pbc: tuple[bool, bool, bool],
    mol_ids: list[int],
    fixed_axes: list[list[bool]] | None = None,
    uids: list[int] | None = None,
    extra_scalars: Mapping[str, list[Any]] | None = None,
    source_label: str = "packed",
) -> dict[str, Any]:
    n = len(symbols)
    scalars: dict[str, Any] = {"mol_id": [int(m) for m in mol_ids]}
    if extra_scalars:
        for k, vals in extra_scalars.items():
            if k != "mol_id" and len(vals) == n:
                scalars[k] = list(vals)
    out: dict[str, Any] = {
        "symbols": list(symbols),
        "positions": positions.tolist(),
        "cell": cell.tolist(),
        "origin": origin.tolist(),
        "pbc": [bool(p) for p in pbc],
        "has_cell": True,
        "uids": list(uids) if uids is not None else list(range(n)),
        "scalars": scalars,
        "source": source_label,
    }
    if fixed_axes is not None:
        out["fixed_axes"] = [list(row) for row in fixed_axes]
    return out


def pack_new_box(
    components: Sequence[PackComponent | tuple[str, int] | Mapping[str, Any]],
    *,
    box_size: tuple[float, float, float] | float = (15.0, 15.0, 15.0),
    density_g_cm3: float | None = None,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    z_range: tuple[float, float] | None = None,
    tolerance: float = DEFAULT_TOLERANCE_A,
    seed: int = 42,
    packmol_exe: str | os.PathLike[str] | None = None,
    use_packmol: bool = True,
    cancel_event: threading.Event | None = None,
) -> PackResult:
    """Pack multi-component molecules into a new orthorhombic periodic box (optional xyz subregion)."""
    resolved = _resolve_components(components)
    tol = float(tolerance)
    if not math.isfinite(tol) or tol < 0.8 or tol > 10.0:
        raise ValueError(f"Minimum clearance tolerance must be in [0.8, 10.0] Å, got {tolerance!r}")

    rho_val: float | None = None
    if density_g_cm3 is not None:
        rho_cand = float(density_g_cm3)
        if not math.isfinite(rho_cand) or rho_cand <= 0.0:
            raise ValueError(f"density_g_cm3 must be finite and > 0, got {density_g_cm3!r}")
        rho_val = rho_cand
    if rho_val is not None:
        side = estimate_box_length_from_density(components, rho_val)
        lx = ly = lz = side
    elif isinstance(box_size, (int, float)):
        lx = ly = lz = float(box_size)
    else:
        vals = [float(v) for v in box_size]
        if len(vals) != 3:
            raise ValueError(f"box_size must be a float or 3 lengths, got {box_size!r}")
        lx, ly, lz = vals
    if not all(math.isfinite(v) and v >= 3.0 for v in (lx, ly, lz)):
        raise ValueError(f"Box dimensions must be finite and >= 3.0 Å, got ({lx}, {ly}, {lz})")

    xr = _parse_axis_range(x_range, "x_range", lo_bound=0.0, hi_bound=lx)
    yr = _parse_axis_range(y_range, "y_range", lo_bound=0.0, hi_bound=ly)
    zr = _parse_axis_range(z_range, "z_range", lo_bound=0.0, hi_bound=lz)

    cell = np.diag([lx, ly, lz]).astype(np.float64)
    origin = np.zeros(3, dtype=np.float64)
    pbc = (True, True, True)
    n_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    pm_z_lo = 0.5 * tol if zr is None else zr[0]
    pm_z_hi = lz - 0.5 * tol if zr is None else zr[1]
    bi_z_lo = 0.0 if zr is None else zr[0]
    bi_z_hi = lz if zr is None else zr[1]
    wall_clip_z = zr is not None

    backend = "builtin"
    fallback_note: str | None = None
    exe = find_packmol_executable(packmol_exe) if use_packmol else None
    if exe is not None:
        try:
            new_syms, new_pos, mol_ids = _run_packmol_orthorhombic(
                exe=exe,
                cell=cell,
                origin=origin,
                pbc=pbc,
                resolved=resolved,
                z_lo=pm_z_lo,
                z_hi=pm_z_hi,
                x_range=xr,
                y_range=yr,
                tolerance=tol,
                seed=seed,
            )
            backend = "packmol"
        except (RuntimeError, ValueError) as exc:
            fallback_note = f"packmol fell back to built-in packer ({exc})"
            new_syms, new_pos, mol_ids = _pack_builtin_pbc(
                cell=cell,
                origin=origin,
                pbc=pbc,
                resolved=resolved,
                z_lo=bi_z_lo,
                z_hi=bi_z_hi,
                n_hat=n_hat,
                h_c=lz,
                x_range=xr,
                y_range=yr,
                tolerance=tol,
                seed=seed,
                slab_wall_clip=wall_clip_z,
                cancel_event=cancel_event,
                density_hint=rho_val,
            )
    else:
        new_syms, new_pos, mol_ids = _pack_builtin_pbc(
            cell=cell,
            origin=origin,
            pbc=pbc,
            resolved=resolved,
            z_lo=bi_z_lo,
            z_hi=bi_z_hi,
            n_hat=n_hat,
            h_c=lz,
            x_range=xr,
            y_range=yr,
            tolerance=tol,
            seed=seed,
            slab_wall_clip=wall_clip_z,
            cancel_event=cancel_event,
            density_hint=rho_val,
        )

    n_mols = sum(c for _, c in resolved)
    spec_desc = ", ".join(f"{c}×{f.key}" for f, c in resolved)
    struct = _build_packed_structure(
        symbols=new_syms,
        positions=new_pos,
        cell=cell,
        origin=origin,
        pbc=pbc,
        mol_ids=mol_ids,
        source_label=f"packed_box({spec_desc})",
    )
    sub_parts = [
        f"{ax}=[{rng_v[0]:.1f}, {rng_v[1]:.1f}]"
        for ax, rng_v in (("x", xr), ("y", yr), ("z", zr))
        if rng_v is not None
    ]
    sub_txt = f" ({', '.join(sub_parts)} Å)" if sub_parts else ""
    summary = (
        f"Packed {n_mols} molecule(s) ({len(new_syms)} atoms: {spec_desc}) into "
        f"{lx:.2f}×{ly:.2f}×{lz:.2f} Å box{sub_txt} [{backend}]"
    )
    return PackResult(
        structure=struct,
        n_molecules_added=n_mols,
        n_atoms_added=len(new_syms),
        requested_molecules=n_mols,
        backend=backend,
        cell_lengths=(lx, ly, lz),
        summary=summary,
        warning=_join_warnings(fallback_note, _charge_summary_warning(resolved)),
    )


def pack_into_structure(
    base_structure: Mapping[str, Any],
    components: Sequence[PackComponent | tuple[str, int] | Mapping[str, Any]],
    *,
    z_min: float | None = None,
    z_max: float | None = None,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    z_range: tuple[float, float] | None = None,
    tolerance: float = DEFAULT_TOLERANCE_A,
    seed: int = 42,
    packmol_exe: str | os.PathLike[str] | None = None,
    use_packmol: bool = True,
    cancel_event: threading.Event | None = None,
) -> PackResult:
    """Pack solvent / electrolyte molecules into the vacuum region (or xyz subregion) of a periodic slab."""
    resolved = _resolve_components(components)
    tol = float(tolerance)
    if not math.isfinite(tol) or tol < 0.8 or tol > 10.0:
        raise ValueError(f"Minimum clearance tolerance must be in [0.8, 10.0] Å, got {tolerance!r}")

    cell = structure_cell(base_structure)
    if cell is None:
        raise ValueError("Packing on a slab requires a 3D periodic cell; use New Periodic Box for non-periodic structures.")
    cell = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    base_syms = [str(s) for s in (base_structure.get("symbols") or ())]
    base_pos = np.asarray(base_structure.get("positions") or [], dtype=np.float64).reshape(-1, 3)
    if len(base_syms) != len(base_pos):
        raise ValueError("Base structure symbols and positions length mismatch.")
    if len(base_syms) + sum(len(f.symbols) * c for f, c in resolved) > MAX_PACK_ATOMS:
        raise ValueError(f"Total packed structure exceeds safety limit of {MAX_PACK_ATOMS} atoms.")

    raw_origin = base_structure.get("origin")
    origin = np.asarray(raw_origin, dtype=np.float64).reshape(3) if raw_origin is not None else np.zeros(3, dtype=np.float64)
    raw_pbc = base_structure.get("pbc")
    if isinstance(raw_pbc, (list, tuple, np.ndarray)) and len(raw_pbc) == 3:
        pbc = (bool(raw_pbc[0]), bool(raw_pbc[1]), bool(raw_pbc[2]))
    else:
        pbc = (True, True, True)

    cross_ab = np.cross(cell[0], cell[1])
    ab_area = float(np.linalg.norm(cross_ab))
    if ab_area <= 1e-12:
        raise ValueError("Degenerate a/b lattice vectors in base structure.")
    n_hat = cross_ab / ab_area
    if float(np.dot(cell[2], n_hat)) < 0.0:
        n_hat = -n_hat
    h_c = float(np.dot(cell[2], n_hat))
    if h_c <= 2.0:
        raise ValueError(f"Cell height along c ({h_c:.2f} Å) is too small to pack solvent.")

    if z_range is not None:
        if z_min is not None or z_max is not None:
            raise ValueError("Specify either z_range or z_min/z_max, not both.")
        zr_parsed = _parse_axis_range(z_range, "z_range")
        assert zr_parsed is not None
        z_min, z_max = zr_parsed

    # Circular periodic vacuum gap detection handles bottom, centered, and c-wrapped slabs (M2)
    z_proj = (base_pos - origin) @ n_hat if len(base_pos) > 0 else np.zeros(0, dtype=np.float64)
    gap_start, gap_end = _largest_circular_vacuum_gap(z_proj, h_c)
    clearance = max(tol, 2.0)
    z_lo = float(z_min) if z_min is not None else (gap_start + clearance)
    z_hi = float(z_max) if z_max is not None else (gap_end - clearance)

    if not (math.isfinite(z_lo) and math.isfinite(z_hi)) or z_hi - z_lo < 1.5:
        raise ValueError(
            f"Not enough vacuum space in slab ([{z_lo:.2f}, {z_hi:.2f}] Å in cell height {h_c:.2f} Å). "
            "Add vacuum (e.g. 12-20 Å) in Cell & Edit first, or adjust z min / z max."
        )

    if (x_range is not None or y_range is not None) and (abs(float(n_hat[0])) > 1e-6 or abs(float(n_hat[1])) > 1e-6):
        raise ValueError("x_range/y_range subregion packing requires the slab surface (a, b) plane to lie in Cartesian xy.")
    (x_lo_b, x_hi_b), (y_lo_b, y_hi_b) = _cell_xy_bounds(cell)
    xr = _parse_axis_range(x_range, "x_range", lo_bound=x_lo_b, hi_bound=x_hi_b)
    yr = _parse_axis_range(y_range, "y_range", lo_bound=y_lo_b, hi_bound=y_hi_b)

    backend = "builtin"
    fallback_note: str | None = None
    packmol_eligible = use_packmol and _is_orthorhombic(cell) and (0.0 <= z_lo < z_hi <= h_c + 1e-6)
    exe = find_packmol_executable(packmol_exe) if packmol_eligible else None
    if exe is not None:
        try:
            new_syms, new_pos, rel_mol_ids = _run_packmol_orthorhombic(
                exe=exe,
                cell=cell,
                origin=origin,
                pbc=pbc,
                resolved=resolved,
                z_lo=z_lo,
                z_hi=min(z_hi, h_c),
                x_range=xr,
                y_range=yr,
                tolerance=tol,
                seed=seed,
                base_symbols=base_syms,
                base_positions=base_pos,
            )
            backend = "packmol"
        except (RuntimeError, ValueError) as exc:
            fallback_note = f"packmol fell back to built-in packer ({exc})"
            new_syms, new_pos, rel_mol_ids = _pack_builtin_pbc(
                cell=cell,
                origin=origin,
                pbc=pbc,
                resolved=resolved,
                z_lo=z_lo,
                z_hi=z_hi,
                n_hat=n_hat,
                h_c=h_c,
                x_range=xr,
                y_range=yr,
                tolerance=tol,
                seed=seed,
                base_positions=base_pos,
                slab_wall_clip=True,
                cancel_event=cancel_event,
            )
    else:
        new_syms, new_pos, rel_mol_ids = _pack_builtin_pbc(
            cell=cell,
            origin=origin,
            pbc=pbc,
            resolved=resolved,
            z_lo=z_lo,
            z_hi=z_hi,
            n_hat=n_hat,
            h_c=h_c,
            x_range=xr,
            y_range=yr,
            tolerance=tol,
            seed=seed,
            base_positions=base_pos,
            slab_wall_clip=True,
            cancel_event=cancel_event,
        )

    # Preserve existing mol_ids (slab defaults to 0), fixed_axes, uids, and pad charge/magmom cleanly (S10)
    base_scalars = base_structure.get("scalars") if isinstance(base_structure.get("scalars"), Mapping) else {}
    raw_base_mids = base_scalars.get("mol_id")
    if isinstance(raw_base_mids, (list, tuple, np.ndarray)) and len(raw_base_mids) == len(base_syms):
        base_mids = [int(v) for v in raw_base_mids]
    else:
        base_mids = [0] * len(base_syms)
    mol_offset = max(base_mids, default=0)
    all_mol_ids = base_mids + [m + mol_offset for m in rel_mol_ids]

    extra_scalars: dict[str, list[Any]] = {}
    dropped_scalar_names: list[str] = []
    for k, col in base_scalars.items():
        if k == "mol_id":
            continue
        if isinstance(col, (list, tuple, np.ndarray)) and len(col) == len(base_syms):
            if k in ("charge", "magmom"):
                extra_scalars[k] = [None if v is None else float(v) for v in col] + [0.0] * len(new_syms)
            else:
                dropped_scalar_names.append(str(k))
    drop_note = (
        f"Base per-atom arrays not extended onto added solvent: {', '.join(dropped_scalar_names)}"
        if dropped_scalar_names
        else None
    )

    raw_fixed = base_structure.get("fixed_axes")
    fixed_axes: list[list[bool]] | None = None
    if isinstance(raw_fixed, (list, tuple, np.ndarray)) and len(raw_fixed) == len(base_syms):
        fixed_axes = [
            [bool(v) for v in row] if isinstance(row, (list, tuple, np.ndarray)) and len(row) == 3 else [bool(row)] * 3
            for row in raw_fixed
        ]
        fixed_axes.extend([[False, False, False] for _ in range(len(new_syms))])

    raw_uids = base_structure.get("uids")
    if isinstance(raw_uids, (list, tuple, np.ndarray)) and len(raw_uids) == len(base_syms):
        base_uids = [int(u) for u in raw_uids]
        uid_start = max(base_uids, default=-1) + 1
    else:
        base_uids = list(range(len(base_syms)))
        uid_start = len(base_syms)
    raw_next_uid = base_structure.get("next_uid")
    if raw_next_uid is not None:
        try:
            uid_start = max(uid_start, int(raw_next_uid))
        except (TypeError, ValueError):
            pass
    all_uids = base_uids + list(range(uid_start, uid_start + len(new_syms)))

    all_syms = base_syms + new_syms
    all_pos = np.vstack([base_pos, new_pos]) if len(base_pos) > 0 else new_pos
    n_mols = sum(c for _, c in resolved)
    spec_desc = ", ".join(f"{c}×{f.key}" for f, c in resolved)

    struct = _build_packed_structure(
        symbols=all_syms,
        positions=all_pos,
        cell=cell,
        origin=origin,
        pbc=pbc,
        mol_ids=all_mol_ids,
        fixed_axes=fixed_axes,
        uids=all_uids,
        extra_scalars=extra_scalars,
        source_label=f"packed_slab({spec_desc})",
    )
    lengths = tuple(float(np.linalg.norm(cell[k])) for k in range(3))
    xy_parts = [
        f"{ax}=[{rng_v[0]:.1f}, {rng_v[1]:.1f}]"
        for ax, rng_v in (("x", xr), ("y", yr))
        if rng_v is not None
    ]
    xy_txt = f", {', '.join(xy_parts)}" if xy_parts else ""
    summary = (
        f"Packed {n_mols} molecule(s) ({len(new_syms)} atoms: {spec_desc}) in slab vacuum "
        f"z=[{z_lo:.1f}, {z_hi:.1f}]{xy_txt} Å [{backend}]"
    )
    return PackResult(
        structure=struct,
        n_molecules_added=n_mols,
        n_atoms_added=len(new_syms),
        requested_molecules=n_mols,
        backend=backend,
        cell_lengths=(lengths[0], lengths[1], lengths[2]),
        summary=summary,
        warning=_join_warnings(fallback_note, drop_note, _charge_summary_warning(resolved)),
    )


__all__ = [
    "DEFAULT_TOLERANCE_A",
    "MAX_PACK_ATOMS",
    "PackCancelledError",
    "PackComponent",
    "PackResult",
    "estimate_box_length_from_density",
    "find_packmol_executable",
    "pack_into_structure",
    "pack_new_box",
]
