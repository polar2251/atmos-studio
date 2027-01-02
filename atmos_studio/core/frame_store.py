"""Lazy, random-access, ragged-capable trajectory storage (``FrameStore``).

Large trajectories (LAMMPS dump, Extended XYZ, VASP XDATCAR) are indexed by byte offset without
loading all frames into RAM. Header metadata (atom count, cell/volume, energy, timestep) is
recorded during indexing so ``all_frame_summaries()`` never parses atom rows. Individual frames
are parsed on demand into ATMOS's neutral structure dictionary format and held in an LRU cache
bounded by both frame count and total atom count.

Pure Python + NumPy at module level (zero Qt, zero Blender, lazy ASE fallback only when needed).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import math
import mmap
import os
from pathlib import Path
import re
import threading
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from atmos_studio.core.edit_tools import structure_cell
from atmos_studio.core.pbc import complete_open_axes

_EXTXYZ_KV_RE = re.compile(
    r'([A-Za-z_][A-Za-z0-9_.-]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s]+))'
)

# Atomic number -> element symbol for numeric LAMMPS type fallback when no type_map is given.
_ATOMIC_SYMBOLS: tuple[str, ...] = (
    "",
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)


@dataclass(frozen=True)
class FrameSummary:
    """Lightweight per-frame metadata for the Frames table, NEB curves, and trajectory plots."""

    index: int
    n_atoms: int
    energy: float | None = None
    fmax: float | None = None
    volume: float | None = None
    cell_lengths: tuple[float, float, float] | None = None
    timestep: int | None = None
    temperature: float | None = None


def _cell_metrics(cell: np.ndarray | None) -> tuple[float | None, tuple[float, float, float] | None]:
    if cell is None:
        return None, None
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    vol = abs(float(np.linalg.det(c)))
    if not math.isfinite(vol) or vol <= 1e-12:
        return None, None
    lengths = tuple(float(np.linalg.norm(c[k])) for k in range(3))
    return vol, (lengths[0], lengths[1], lengths[2])


def _extract_energy(frame: Mapping[str, Any]) -> float | None:
    for key in ("energy", "free_energy", "potential_energy"):
        val = frame.get(key)
        if val is not None and not isinstance(val, bool):
            try:
                f = float(val)
                if math.isfinite(f):
                    return f
            except (TypeError, ValueError):
                pass
    info = frame.get("info")
    if isinstance(info, Mapping):
        for key in ("energy", "free_energy", "Energy", "total_energy", "E"):
            val = info.get(key)
            if val is not None and not isinstance(val, bool):
                try:
                    f = float(val)
                    if math.isfinite(f):
                        return f
                except (TypeError, ValueError):
                    pass
    return None


def _extract_fmax(frame: Mapping[str, Any]) -> float | None:
    raw = frame.get("forces")
    if raw is None and isinstance(frame.get("vectors"), Mapping):
        raw = frame["vectors"].get("forces")
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
            return None
        norms = np.linalg.norm(arr, axis=1)
        finite = norms[np.isfinite(norms)]
        return float(finite.max()) if finite.size else None
    except (TypeError, ValueError):
        return None


def summarize_frame(frame: Mapping[str, Any], index: int) -> FrameSummary:
    """Build a :class:`FrameSummary` from a neutral structure dictionary."""
    syms = frame.get("symbols") or ()
    cell = structure_cell(frame)
    vol, lengths = _cell_metrics(cell)
    info = frame.get("info") if isinstance(frame.get("info"), Mapping) else {}
    ts_raw = frame.get("timestep", info.get("timestep"))
    ts = int(ts_raw) if isinstance(ts_raw, (int, float)) and not isinstance(ts_raw, bool) and math.isfinite(ts_raw) else None
    temp_raw = frame.get("temperature", info.get("temperature", info.get("Temp")))
    temp = float(temp_raw) if isinstance(temp_raw, (int, float)) and not isinstance(temp_raw, bool) and math.isfinite(temp_raw) else None
    return FrameSummary(
        index=int(index),
        n_atoms=len(syms),
        energy=_extract_energy(frame),
        fmax=_extract_fmax(frame),
        volume=vol,
        cell_lengths=lengths,
        timestep=ts,
        temperature=temp,
    )


# ---- Shared mmap line utilities ----


def _mm_readline(mm: mmap.mmap, pos: int, size: int) -> tuple[bytes, int]:
    """Read one line starting at ``pos`` from ``mm``, returning ``(line_bytes, next_pos)``."""
    if pos >= size:
        return b"", size
    nl = mm.find(b"\n", pos)
    if nl == -1:
        return mm[pos:size], size
    return mm[pos : nl + 1], nl + 1


def _mm_skip_lines(mm: mmap.mmap, pos: int, size: int, count: int) -> tuple[int, int]:
    """Skip ``count`` newline-terminated lines in ``mm``; returns ``(new_pos, lines_read)``."""
    read = 0
    cur = pos
    while read < count and cur < size:
        nl = mm.find(b"\n", cur)
        if nl == -1:
            # Final line without trailing newline counts as a line if non-empty
            if mm[cur:size].strip():
                read += 1
            cur = size
            break
        read += 1
        cur = nl + 1
    return cur, read


# ---- Native byte-offset indexers & single-frame parsers ----


def _parse_lammps_type_symbol(raw_type: int, type_map: Mapping[int, str] | None) -> str:
    if type_map and raw_type in type_map:
        return str(type_map[raw_type])
    if 1 <= raw_type < len(_ATOMIC_SYMBOLS):
        return _ATOMIC_SYMBOLS[raw_type]
    return "X"


def _parse_lammps_box_bounds(
    header_line: str,
    b0: list[float],
    b1: list[float],
    b2: list[float],
) -> tuple[np.ndarray, np.ndarray, list[bool], bool]:
    """Parse orthogonal, restricted triclinic (``xy xz yz``), or general triclinic (``abc origin``) box."""
    tokens = header_line.split()[3:]
    pbc = [True, True, True]
    if len(tokens) >= 2 and tokens[0].lower() == "abc" and tokens[1].lower() == "origin":
        bc_tokens = tokens[2:]
        if len(bc_tokens) >= 3:
            pbc = [tok.lower().startswith("p") for tok in bc_tokens[:3]]
        cell = np.array([b0[:3], b1[:3], b2[:3]], dtype=np.float64)
        origin = np.array([b0[3], b1[3], b2[3]], dtype=np.float64) if (len(b0) >= 4 and len(b1) >= 4 and len(b2) >= 4) else np.zeros(3, dtype=np.float64)
        has_cell = abs(float(np.linalg.det(cell))) > 1e-12
        return cell, origin, pbc, has_cell

    triclinic = len(tokens) >= 3 and tokens[0].lower() == "xy"
    bc_tokens = tokens[3:] if triclinic else tokens
    if len(bc_tokens) >= 3:
        pbc = [tok.lower().startswith("p") for tok in bc_tokens[:3]]
    xlo, xhi = b0[0], b0[1]
    ylo, yhi = b1[0], b1[1]
    zlo, zhi = b2[0], b2[1]
    xy = b0[2] if (triclinic and len(b0) >= 3) else 0.0
    xz = b1[2] if (triclinic and len(b1) >= 3) else 0.0
    yz = b2[2] if (triclinic and len(b2) >= 3) else 0.0
    if triclinic:
        xlo_t = xlo - min(0.0, xy, xz, xy + xz)
        xhi_t = xhi - max(0.0, xy, xz, xy + xz)
        ylo_t = ylo - min(0.0, yz)
        yhi_t = yhi - max(0.0, yz)
        lx, ly, lz = xhi_t - xlo_t, yhi_t - ylo_t, zhi - zlo
        origin = np.array([xlo_t, ylo_t, zlo], dtype=np.float64)
    else:
        lx, ly, lz = xhi - xlo, yhi - ylo, zhi - zlo
        origin = np.array([xlo, ylo, zlo], dtype=np.float64)
    cell = np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]], dtype=np.float64)
    has_cell = abs(float(np.linalg.det(cell))) > 1e-12
    return cell, origin, pbc, has_cell


def _index_lammps_dump(path: Path) -> tuple[list[int], dict[int, FrameSummary]]:
    """C-speed mmap indexer for LAMMPS dumps that also captures header-only FrameSummary metadata."""
    offsets: list[int] = []
    summaries: dict[int, FrameSummary] = {}
    size = path.stat().st_size
    if size == 0:
        return offsets, summaries
    needle = b"ITEM: TIMESTEP"
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        pos = 0
        while pos < size:
            found = mm.find(needle, pos)
            if found == -1:
                break
            # Require line-start match
            if found > 0 and mm[found - 1 : found] != b"\n":
                pos = found + len(needle)
                continue
            # Parse lightweight header block at `found`
            cur = found
            _hdr, cur = _mm_readline(mm, cur, size)
            ts_b, cur = _mm_readline(mm, cur, size)
            try:
                timestep = int(ts_b.decode("utf-8", errors="replace").strip().split()[0])
            except (ValueError, IndexError):
                pos = found + len(needle)
                continue

            n_atoms: int | None = None
            cell: np.ndarray | None = None
            has_atoms_hdr = False
            while cur < size:
                line_b, next_cur = _mm_readline(mm, cur, size)
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if line.startswith("ITEM: TIMESTEP"):
                    break
                cur = next_cur
                if line.startswith("ITEM: NUMBER OF ATOMS"):
                    na_b, cur = _mm_readline(mm, cur, size)
                    try:
                        n_atoms = int(na_b.decode("utf-8", errors="replace").strip().split()[0])
                    except (ValueError, IndexError):
                        n_atoms = None
                elif line.startswith("ITEM: BOX BOUNDS"):
                    r0, cur = _mm_readline(mm, cur, size)
                    r1, cur = _mm_readline(mm, cur, size)
                    r2, cur = _mm_readline(mm, cur, size)
                    try:
                        b0 = [float(x) for x in r0.decode("utf-8", errors="replace").split()]
                        b1 = [float(x) for x in r1.decode("utf-8", errors="replace").split()]
                        b2 = [float(x) for x in r2.decode("utf-8", errors="replace").split()]
                        c_arr, _orig, _pbc, has_c = _parse_lammps_box_bounds(line, b0, b1, b2)
                        cell = c_arr if has_c else None
                    except (ValueError, IndexError):
                        cell = None
                elif line.startswith("ITEM: ATOMS"):
                    has_atoms_hdr = True
                    break

            if not has_atoms_hdr or n_atoms is None:
                break

            idx = len(offsets)
            vol, lengths = _cell_metrics(cell)
            offsets.append(found)
            summaries[idx] = FrameSummary(
                index=idx,
                n_atoms=n_atoms,
                volume=vol,
                cell_lengths=lengths,
                timestep=timestep,
            )
            pos = cur
    return offsets, summaries


def _parse_lammps_frame(
    path: Path,
    offset: int,
    *,
    type_map: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    with path.open("rb") as fh:
        fh.seek(offset)
        hdr = fh.readline().decode("utf-8", errors="replace").strip()
        if not hdr.startswith("ITEM: TIMESTEP"):
            raise ValueError(f"Expected ITEM: TIMESTEP at byte {offset} in {path.name}")
        timestep = int(fh.readline().decode("utf-8", errors="replace").strip().split()[0])

        n_atoms = 0
        cell = np.zeros((3, 3), dtype=np.float64)
        origin = np.zeros(3, dtype=np.float64)
        pbc = [True, True, True]
        has_cell = False
        cols: list[str] = []

        while True:
            raw = fh.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("ITEM: NUMBER OF ATOMS"):
                n_atoms = int(fh.readline().decode("utf-8", errors="replace").strip().split()[0])
            elif line.startswith("ITEM: BOX BOUNDS"):
                b0 = [float(x) for x in fh.readline().decode("utf-8", errors="replace").split()]
                b1 = [float(x) for x in fh.readline().decode("utf-8", errors="replace").split()]
                b2 = [float(x) for x in fh.readline().decode("utf-8", errors="replace").split()]
                cell, origin, pbc, has_cell = _parse_lammps_box_bounds(line, b0, b1, b2)
            elif line.startswith("ITEM: ATOMS"):
                cols = line.split()[2:]
                break

        col_idx = {c: i for i, c in enumerate(cols)}
        coord_mode = "cart"
        if all(k in col_idx for k in ("xu", "yu", "zu")):
            cx, cy, cz = col_idx["xu"], col_idx["yu"], col_idx["zu"]
            coord_mode = "unwrapped"
        elif all(k in col_idx for k in ("x", "y", "z")):
            cx, cy, cz = col_idx["x"], col_idx["y"], col_idx["z"]
            coord_mode = "cart"
        elif all(k in col_idx for k in ("xsu", "ysu", "zsu")):
            cx, cy, cz = col_idx["xsu"], col_idx["ysu"], col_idx["zsu"]
            coord_mode = "scaled_unwrapped"
        elif all(k in col_idx for k in ("xs", "ys", "zs")):
            cx, cy, cz = col_idx["xs"], col_idx["ys"], col_idx["zs"]
            coord_mode = "scaled"
        else:
            raise ValueError(f"LAMMPS dump frame at byte {offset} missing x/y/z coordinate columns")

        ix_i, iy_i, iz_i = col_idx.get("ix"), col_idx.get("iy"), col_idx.get("iz")
        has_img = ix_i is not None and iy_i is not None and iz_i is not None
        id_i = col_idx.get("id")
        elem_i = col_idx.get("element")
        type_i = col_idx.get("type")
        mol_i = col_idx.get("mol")
        if mol_i is None:
            mol_i = col_idx.get("mol_id")
        if mol_i is None:
            mol_i = col_idx.get("mol-id")
        has_f = all(k in col_idx for k in ("fx", "fy", "fz"))
        has_v = all(k in col_idx for k in ("vx", "vy", "vz"))
        reserved = {
            "id", "type", "element", "mol", "mol_id", "mol-id",
            "x", "y", "z", "xu", "yu", "zu",
            "xs", "ys", "zs", "xsu", "ysu", "zsu", "ix", "iy", "iz",
            "fx", "fy", "fz", "vx", "vy", "vz",
        }
        extra_cols = [(c, i) for c, i in col_idx.items() if c not in reserved]

        raw_line_bytes: list[bytes] = []
        for _ in range(n_atoms):
            row_b = fh.readline()
            if not row_b:
                break
            if row_b.strip():
                raw_line_bytes.append(row_b)

    fx_i, fy_i, fz_i = (col_idx["fx"], col_idx["fy"], col_idx["fz"]) if has_f else (0, 0, 0)
    vx_i, vy_i, vz_i = (col_idx["vx"], col_idx["vy"], col_idx["vz"]) if has_v else (0, 0, 0)

    n_lines = len(raw_line_bytes)
    n_cols = len(cols)
    used_fast = False
    n = 0
    symbols: list[str] = []
    uids: list[int] = []
    pos = np.empty((0, 3), dtype=np.float64)
    img_shifts = np.zeros((0, 3), dtype=np.int64)
    forces: np.ndarray | None = None
    vel: np.ndarray | None = None
    scalars: dict[str, list[Any]] = {}

    if elem_i is None and n_cols > 0 and n_lines > 0:
        block_b = b"".join(raw_line_bytes)
        if not block_b.translate(None, b"0123456789.-+eE \t\r\n"):
            try:
                arr = np.fromstring(block_b.decode("ascii"), dtype=np.float64, sep=" ")
            except ValueError:
                arr = np.empty(0, dtype=np.float64)
        else:
            arr = np.empty(0, dtype=np.float64)
        if arr.size == n_lines * n_cols:
            arr = arr.reshape(n_lines, n_cols)
            type_ok = type_i is None or bool(np.all(np.isfinite(arr[:, type_i])))
            id_ok = id_i is None or bool(np.all(np.isfinite(arr[:, id_i])))
            img_ok = not has_img or bool(np.all(np.isfinite(arr[:, (ix_i, iy_i, iz_i)])))  # type: ignore[arg-type]
            if type_ok and id_ok and img_ok:
                if mol_i is not None:
                    mol_col = arr[:, mol_i]
                    bad_mol = ~(np.isfinite(mol_col) & (np.abs(mol_col - np.rint(mol_col)) <= 1e-6))
                    if np.any(bad_mol):
                        bad_val = float(mol_col[np.flatnonzero(bad_mol)[0]])
                        raise ValueError(f"Non-integer LAMMPS mol identifier {bad_val!r} in frame at byte {offset}")
                used_fast = True
                n = n_lines
                if id_i is not None and n > 1:
                    id_col = arr[:, id_i]
                    if bool(np.any(id_col[:-1] > id_col[1:])):
                        arr = arr[np.argsort(id_col, kind="mergesort")]
                pos = np.ascontiguousarray(arr[:, (cx, cy, cz)], dtype=np.float64)
                img_shifts = (
                    np.rint(arr[:, (ix_i, iy_i, iz_i)]).astype(np.int64)  # type: ignore[arg-type]
                    if has_img
                    else np.zeros((n, 3), dtype=np.int64)
                )
                forces = np.ascontiguousarray(arr[:, (fx_i, fy_i, fz_i)], dtype=np.float64) if has_f else None
                vel = np.ascontiguousarray(arr[:, (vx_i, vy_i, vz_i)], dtype=np.float64) if has_v else None
                if type_i is not None:
                    t_list = np.rint(arr[:, type_i]).astype(np.int64).tolist()
                    scalars["type"] = t_list
                    sym_lut = {t: _parse_lammps_type_symbol(t, type_map) for t in set(t_list)}
                    symbols = [sym_lut[t] for t in t_list]
                else:
                    symbols = ["X"] * n
                if id_i is not None:
                    uid_list = np.rint(arr[:, id_i]).astype(np.int64).tolist()
                    uids = uid_list
                    scalars["lammps_id"] = list(uid_list)
                else:
                    uids = list(range(n))
                if mol_i is not None:
                    scalars["mol_id"] = np.rint(arr[:, mol_i]).astype(np.int64).tolist()
                for c, ci in extra_cols:
                    scalars[c] = arr[:, ci].tolist()

    if not used_fast:
        raw_rows: list[list[str]] = []
        for row_b in raw_line_bytes:
            parts = row_b.decode("utf-8", errors="replace").split()
            if len(parts) >= n_cols:
                raw_rows.append(parts)

        n = len(raw_rows)
        if id_i is not None and n > 1:
            raw_rows.sort(key=lambda r: int(r[id_i]))

        symbols = []
        uids = []
        pos = np.empty((n, 3), dtype=np.float64)
        img_shifts = np.zeros((n, 3), dtype=np.int64)
        forces = np.empty((n, 3), dtype=np.float64) if has_f else None
        vel = np.empty((n, 3), dtype=np.float64) if has_v else None
        scalars = {}
        if type_i is not None:
            scalars["type"] = []
        if id_i is not None:
            scalars["lammps_id"] = []
        if mol_i is not None:
            scalars["mol_id"] = []
        for c, _ in extra_cols:
            scalars[c] = []

        for k, parts in enumerate(raw_rows):
            if type_i is not None:
                tok = parts[type_i]
                try:
                    t_val: int | str = int(tok)
                except ValueError:
                    t_val = tok
                scalars["type"].append(t_val)
            else:
                t_val = 0

            if elem_i is not None:
                symbols.append(parts[elem_i])
            elif type_i is not None:
                if isinstance(t_val, int):
                    symbols.append(_parse_lammps_type_symbol(t_val, type_map))
                else:
                    symbols.append(str(t_val))
            else:
                symbols.append("X")

            if id_i is not None:
                aid = int(parts[id_i])
                uids.append(aid)
                scalars["lammps_id"].append(aid)
            else:
                uids.append(k)
            if mol_i is not None:
                mtok = parts[mol_i]
                try:
                    scalars["mol_id"].append(int(mtok))
                except ValueError:
                    try:
                        fval = float(mtok)
                    except ValueError as exc:
                        raise ValueError(f"Invalid LAMMPS mol identifier {mtok!r} in frame at byte {offset}") from exc
                    if not math.isfinite(fval) or abs(fval - round(fval)) > 1e-6:
                        raise ValueError(f"Non-integer LAMMPS mol identifier {mtok!r} in frame at byte {offset}")
                    scalars["mol_id"].append(int(round(fval)))

            pos[k, 0] = float(parts[cx])
            pos[k, 1] = float(parts[cy])
            pos[k, 2] = float(parts[cz])
            if has_img:
                img_shifts[k, 0] = int(parts[ix_i])  # type: ignore[index]
                img_shifts[k, 1] = int(parts[iy_i])  # type: ignore[index]
                img_shifts[k, 2] = int(parts[iz_i])  # type: ignore[index]
            if forces is not None:
                forces[k, 0] = float(parts[fx_i])
                forces[k, 1] = float(parts[fy_i])
                forces[k, 2] = float(parts[fz_i])
            if vel is not None:
                vel[k, 0] = float(parts[vx_i])
                vel[k, 1] = float(parts[vy_i])
                vel[k, 2] = float(parts[vz_i])
            for c, ci in extra_cols:
                tok = parts[ci]
                try:
                    scalars[c].append(float(tok))
                except ValueError:
                    scalars[c].append(tok)

    was_unwrapped = coord_mode in ("unwrapped", "scaled_unwrapped")
    if coord_mode in ("scaled", "scaled_unwrapped") and has_cell:
        pos = origin + pos @ cell
    if coord_mode in ("cart", "scaled") and has_img and has_cell:
        pos = pos + img_shifts @ cell
        was_unwrapped = True
    if has_cell:
        # Shift coordinates into origin-zero frame matching ATMOS conventions
        pos = pos - origin
        origin = np.zeros(3, dtype=np.float64)

    info: dict[str, Any] = {"timestep": timestep}
    if was_unwrapped:
        info["unwrapped"] = True
    if id_i is None:
        info["has_explicit_ids"] = False

    out: dict[str, Any] = {
        "symbols": symbols,
        "positions": pos,
        "cell": cell.tolist(),
        "pbc": pbc if has_cell else [False, False, False],
        "has_cell": has_cell,
        "origin": origin.tolist(),
        "uids": uids,
        "image_shifts": np.zeros((n, 3), dtype=np.int16),
        "info": info,
    }
    if scalars:
        out["scalars"] = scalars
    vectors: dict[str, np.ndarray] = {}
    if forces is not None:
        out["forces"] = forces
        vectors["forces"] = forces
    if vel is not None:
        out["velocities"] = vel
        vectors["velocities"] = vel
    if vectors:
        out["vectors"] = vectors
    return out


def _parse_extxyz_comment(comment: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in _EXTXYZ_KV_RE.finditer(comment):
        key = m.group(1)
        val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else m.group(4))
        out[key] = val
    return out


def _extxyz_header_summary(index: int, n_atoms: int, comment: str) -> FrameSummary:
    meta = _parse_extxyz_comment(comment)
    cell: np.ndarray | None = None
    if "Lattice" in meta:
        try:
            vals = [float(x) for x in meta["Lattice"].split()]
            if len(vals) == 9:
                c = np.array(vals, dtype=np.float64).reshape(3, 3)
                if abs(float(np.linalg.det(c))) > 1e-12:
                    cell = c
        except ValueError:
            cell = None
    vol, lengths = _cell_metrics(cell)
    energy: float | None = None
    for key in ("energy", "free_energy", "Energy", "total_energy", "E"):
        if key in meta:
            try:
                f = float(meta[key])
                if math.isfinite(f):
                    energy = f
                    break
            except ValueError:
                pass
    ts: int | None = None
    for key in ("timestep", "step", "time_step"):
        if key in meta:
            try:
                ts = int(float(meta[key]))
                break
            except ValueError:
                pass
    temp: float | None = None
    for key in ("temperature", "Temp", "T"):
        if key in meta:
            try:
                f = float(meta[key])
                if math.isfinite(f):
                    temp = f
                    break
            except ValueError:
                pass
    return FrameSummary(
        index=index,
        n_atoms=n_atoms,
        energy=energy,
        volume=vol,
        cell_lengths=lengths,
        timestep=ts,
        temperature=temp,
    )


def _index_xyz(path: Path) -> tuple[list[int], dict[int, FrameSummary]]:
    """Fast mmap indexer for XYZ / Extended XYZ trajectories with header-only FrameSummary capture."""
    offsets: list[int] = []
    summaries: dict[int, FrameSummary] = {}
    size = path.stat().st_size
    if size == 0:
        return offsets, summaries
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        pos = 0
        while pos < size:
            frame_pos = pos
            first, pos = _mm_readline(mm, pos, size)
            if not first:
                break
            stripped = first.strip()
            if not stripped:
                continue
            try:
                n = int(stripped.split()[0])
            except ValueError:
                break
            if n < 0:
                break
            comment_b, pos = _mm_readline(mm, pos, size)
            if not comment_b and n > 0:
                break
            next_pos, read_lines = _mm_skip_lines(mm, pos, size, n)
            if read_lines < n:
                # Truncated final frame at EOF: stop cleanly
                break
            idx = len(offsets)
            offsets.append(frame_pos)
            comment = comment_b.decode("utf-8", errors="replace").strip()
            summaries[idx] = _extxyz_header_summary(idx, n, comment)
            pos = next_pos
    return offsets, summaries


def _parse_xyz_frame(path: Path, offset: int) -> dict[str, Any]:
    with path.open("rb") as fh:
        fh.seek(offset)
        n = int(fh.readline().decode("utf-8", errors="replace").strip().split()[0])
        comment = fh.readline().decode("utf-8", errors="replace").strip()
        lines = [fh.readline().decode("utf-8", errors="replace").split() for _ in range(n)]

    meta = _parse_extxyz_comment(comment)
    cell = np.zeros((3, 3), dtype=np.float64)
    has_cell = False
    pbc = [False, False, False]
    if "Lattice" in meta:
        vals = [float(x) for x in meta["Lattice"].split()]
        if len(vals) == 9:
            cell = np.array(vals, dtype=np.float64).reshape(3, 3)
            has_cell = abs(float(np.linalg.det(cell))) > 1e-12
            pbc = [True, True, True]
    if "pbc" in meta:
        toks = meta["pbc"].split()
        if len(toks) == 3:
            pbc = [t.lower() in ("t", "true", "1") for t in toks]

    props: list[tuple[str, str, int]] = []
    if "Properties" in meta:
        parts = meta["Properties"].split(":")
        for i in range(0, len(parts) - 2, 3):
            try:
                props.append((parts[i], parts[i + 1], int(parts[i + 2])))
            except ValueError:
                pass
    if not props:
        props = [("species", "S", 1), ("pos", "R", 3)]

    symbols: list[str] = []
    pos_rows: list[list[float]] = []
    vectors_raw: dict[str, list[list[float]]] = {}
    scalars: dict[str, list[Any]] = {}
    for pname, _ptype, pcount in props:
        if pname in ("species", "pos"):
            continue
        if pcount == 3:
            vectors_raw[pname] = []
        elif pcount == 1:
            scalars[pname] = []

    for parts in lines:
        if len(parts) < 4:
            continue
        col = 0
        for pname, ptype, pcount in props:
            if col + pcount > len(parts):
                col += pcount
                continue
            chunk = parts[col : col + pcount]
            col += pcount
            if pname == "species":
                symbols.append(chunk[0])
            elif pname == "pos" and pcount == 3:
                pos_rows.append([float(chunk[0]), float(chunk[1]), float(chunk[2])])
            elif pcount == 3 and pname in vectors_raw:
                vectors_raw[pname].append([float(chunk[0]), float(chunk[1]), float(chunk[2])])
            elif pcount == 1 and pname in scalars:
                tok = chunk[0]
                if ptype.upper() == "I":
                    scalars[pname].append(int(tok))
                elif ptype.upper() == "R":
                    scalars[pname].append(float(tok))
                else:
                    scalars[pname].append(tok)

    n_actual = len(symbols)
    pos_arr = np.asarray(pos_rows, dtype=np.float64).reshape(n_actual, 3) if n_actual else np.zeros((0, 3), dtype=np.float64)
    full_cell = None if has_cell else complete_open_axes(cell, pbc, pos_arr)
    if full_cell is not None:
        pbc = [bool(p) and bool(np.any(cell[ax])) for ax, p in enumerate(pbc)]
        cell, has_cell = full_cell, True
    info: dict[str, Any] = {}
    energy: float | None = None
    for k, v in meta.items():
        if k in ("Lattice", "pbc", "Properties"):
            continue
        try:
            fv = float(v)
            info[k] = fv
            if k.lower() in ("energy", "free_energy") and energy is None:
                energy = fv
        except ValueError:
            info[k] = v

    out: dict[str, Any] = {
        "symbols": symbols,
        "positions": pos_arr,
        "cell": cell.tolist(),
        "pbc": pbc if has_cell else [False, False, False],
        "has_cell": has_cell,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(n_actual)),
        "image_shifts": np.zeros((n_actual, 3), dtype=np.int16),
        "info": info,
    }
    if energy is not None:
        out["energy"] = energy
    if scalars:
        out["scalars"] = {k: v for k, v in scalars.items() if len(v) == n_actual}
    valid_vecs = {k: np.asarray(v, dtype=np.float64).reshape(n_actual, 3) for k, v in vectors_raw.items() if len(v) == n_actual}
    if valid_vecs:
        out["vectors"] = valid_vecs
        for alias in ("forces", "momenta", "velocities", "displacement", "magmoms"):
            if alias in valid_vecs:
                out[alias] = valid_vecs[alias]
    return out


@dataclass(frozen=True)
class _XdatcarIndex:
    symbols: tuple[str, ...]
    fixed_cell: np.ndarray | None
    frame_offsets: tuple[tuple[int, int | None], ...]  # (coord_offset, optional_header_offset_for_npt)


def _parse_xdatcar_header_lines(lines: Sequence[bytes]) -> tuple[np.ndarray, list[str]]:
    if len(lines) < 7:
        raise ValueError("Truncated XDATCAR header")
    scale = float(lines[1].decode("utf-8", errors="replace").strip().split()[0])
    c = np.zeros((3, 3), dtype=np.float64)
    for k in range(3):
        parts = lines[2 + k].decode("utf-8", errors="replace").split()
        if len(parts) < 3:
            raise ValueError("Truncated XDATCAR lattice row")
        c[k] = [float(parts[0]), float(parts[1]), float(parts[2])]
    if scale < 0:
        vol = abs(float(np.linalg.det(c)))
        scale = (-scale / max(vol, 1e-12)) ** (1.0 / 3.0)
    c = c * scale
    sp_line = lines[5].decode("utf-8", errors="replace").split()
    cnt_line = lines[6].decode("utf-8", errors="replace").split()
    if not sp_line or len(sp_line) != len(cnt_line):
        raise ValueError("Malformed XDATCAR species/count header")
    counts = [int(x) for x in cnt_line]
    symbols: list[str] = []
    for sym, cnt in zip(sp_line, counts):
        symbols.extend([sym] * cnt)
    return c, symbols


def _parse_xdatcar_header(fh: Any) -> tuple[np.ndarray, list[str]]:
    lines = [fh.readline() for _ in range(7)]
    if any(not ln for ln in lines):
        raise ValueError("Truncated XDATCAR header")
    return _parse_xdatcar_header_lines(lines)


def _mm_read_xdatcar_header(mm: mmap.mmap, pos: int, size: int) -> tuple[np.ndarray, list[str], int]:
    lines: list[bytes] = []
    cur = pos
    for _ in range(7):
        ln, cur = _mm_readline(mm, cur, size)
        if not ln:
            raise ValueError("Truncated XDATCAR header at EOF")
        lines.append(ln)
    cell, syms = _parse_xdatcar_header_lines(lines)
    return cell, syms, cur


def _index_xdatcar(path: Path) -> tuple[_XdatcarIndex, dict[int, FrameSummary]]:
    """Fast mmap XDATCAR indexer supporting NVT & NPT boxes and clean EOF truncation handling."""
    entries: list[tuple[int, int | None]] = []
    summaries: dict[int, FrameSummary] = {}
    size = path.stat().st_size
    if size == 0:
        return _XdatcarIndex(symbols=(), fixed_cell=None, frame_offsets=()), summaries

    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        first_cell, symbols, pos = _mm_read_xdatcar_header(mm, 0, size)
        n_atoms = len(symbols)
        is_variable_box = False
        cur_header_offset: int | None = 0
        cur_cell = first_cell
        cur_n = n_atoms

        while pos < size:
            line_pos = pos
            raw, next_pos = _mm_readline(mm, pos, size)
            if not raw:
                break
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                pos = next_pos
                continue
            if text.lower().startswith("direct configuration"):
                coord_off = next_pos
                after_coords, read_lines = _mm_skip_lines(mm, coord_off, size, cur_n)
                if read_lines < cur_n:
                    # Truncated final frame at EOF: stop cleanly without indexing incomplete frame
                    break
                idx = len(entries)
                entries.append((coord_off, cur_header_offset))
                vol, lengths = _cell_metrics(cur_cell)
                summaries[idx] = FrameSummary(
                    index=idx,
                    n_atoms=cur_n,
                    volume=vol,
                    cell_lengths=lengths,
                )
                cur_header_offset = None
                pos = after_coords
            else:
                # Variable-box (NPT) XDATCAR repeats the 7-line header before each configuration
                try:
                    cur_cell, cur_syms, after_hdr = _mm_read_xdatcar_header(mm, line_pos, size)
                except (ValueError, IndexError):
                    # Partial header at EOF: stop cleanly
                    break
                is_variable_box = True
                cur_header_offset = line_pos
                cur_n = len(cur_syms)
                pos = after_hdr

    final_entries = tuple((co, ho if is_variable_box else None) for co, ho in entries)
    xidx = _XdatcarIndex(
        symbols=tuple(symbols),
        fixed_cell=None if is_variable_box else first_cell,
        frame_offsets=final_entries,
    )
    return xidx, summaries


def _parse_xdatcar_frame(path: Path, xidx: _XdatcarIndex, frame_index: int) -> dict[str, Any]:
    coord_off, hdr_off = xidx.frame_offsets[frame_index]
    with path.open("rb") as fh:
        if hdr_off is not None:
            fh.seek(hdr_off)
            cell, syms = _parse_xdatcar_header(fh)
        else:
            cell = xidx.fixed_cell if xidx.fixed_cell is not None else np.eye(3, dtype=np.float64)
            syms = list(xidx.symbols)
        fh.seek(coord_off)
        n = len(syms)
        frac = np.empty((n, 3), dtype=np.float64)
        for k in range(n):
            parts = fh.readline().decode("utf-8", errors="replace").split()
            if len(parts) < 3:
                raise ValueError(f"Truncated coordinate line {k} in XDATCAR frame {frame_index}")
            frac[k, 0] = float(parts[0])
            frac[k, 1] = float(parts[1])
            frac[k, 2] = float(parts[2])
    pos = frac @ cell
    return {
        "symbols": syms,
        "positions": pos,
        "cell": cell.tolist(),
        "pbc": [True, True, True],
        "has_cell": True,
        "origin": [0.0, 0.0, 0.0],
        "uids": list(range(n)),
        "image_shifts": np.zeros((n, 3), dtype=np.int16),
        "info": {"configuration": frame_index + 1},
    }


def _detect_format(path: Path) -> str:
    name = path.name.lower()
    if "xdatcar" in name:
        return "xdatcar"
    try:
        with path.open("rb") as fh:
            first = fh.readline().decode("utf-8", errors="replace").strip()
    except OSError:
        return "ase"
    if first.startswith("ITEM:"):
        return "lammps_dump"
    if name.endswith((".xyz", ".extxyz")):
        return "xyz"
    try:
        int(first.split()[0])
        return "xyz"
    except (ValueError, IndexError):
        return "ase"


class FrameStore:
    """Lazy, random-access trajectory store with atom- and count-bounded LRU cache.

    Frames returned by ``store[i]`` are shallow copies sharing compact NumPy arrays; treat array
    buffers as read-only to avoid mutating cached frames.
    """

    def __init__(
        self,
        *,
        path: str | os.PathLike[str] | None = None,
        frames: Sequence[Mapping[str, Any]] | None = None,
        format_hint: str | None = None,
        type_map: Mapping[int, str] | None = None,
        cache_size: int = 32,
        max_cache_atoms: int = 2_000_000,
    ) -> None:
        self.path: Path | None = Path(path).resolve() if path is not None else None
        self.format: str = "memory"
        self.type_map: dict[int, str] = {int(k): str(v) for k, v in (type_map or {}).items()}
        self._cache_size = max(1, int(cache_size))
        self._max_cache_atoms = max(1, int(max_cache_atoms))
        self._cache: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._cache_atoms: int = 0
        self._lock = threading.Lock()
        self._summaries: dict[int, FrameSummary] = {}
        self._memory_frames: list[dict[str, Any]] | None = None
        self._offsets: list[int] = []
        self._xdatcar: _XdatcarIndex | None = None
        self._count = 0

        if frames is not None:
            self._memory_frames = [dict(f) for f in frames]
            self._count = len(self._memory_frames)
            return

        if self.path is None or not self.path.is_file():
            raise FileNotFoundError(f"Trajectory file not found: {path}")

        fmt = (format_hint or _detect_format(self.path)).lower()
        self.format = fmt
        if fmt == "lammps_dump":
            self._offsets, self._summaries = _index_lammps_dump(self.path)
            self._count = len(self._offsets)
        elif fmt == "xyz":
            self._offsets, self._summaries = _index_xyz(self.path)
            self._count = len(self._offsets)
        elif fmt == "xdatcar":
            self._xdatcar, self._summaries = _index_xdatcar(self.path)
            self._count = len(self._xdatcar.frame_offsets)
        else:
            # Lazy ASE fallback (OUTCAR, .traj, etc.)
            from ase.calculators.calculator import PropertyNotImplementedError
            from ase.io import iread
            from atmos_studio.convert import atoms_to_neutral_dict

            loaded: list[dict[str, Any]] = []
            for atoms in iread(str(self.path), index=":"):
                d = atoms_to_neutral_dict(atoms, source=str(self.path), wrap=False)
                if atoms.calc is not None:
                    try:
                        e = atoms.get_potential_energy()
                        if math.isfinite(float(e)):
                            d["energy"] = float(e)
                    except (RuntimeError, PropertyNotImplementedError, KeyError, ValueError):
                        pass
                loaded.append(d)
            self._memory_frames = loaded
            self._count = len(loaded)

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for idx in range(self._count):
            yield self[idx]

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self._count
        if not (0 <= index < self._count):
            raise IndexError(f"Frame index {index} out of range (0..{self._count - 1})")
        if self._memory_frames is not None:
            return dict(self._memory_frames[index])
        with self._lock:
            cached = self._cache.get(index)
            if cached is not None:
                self._cache.move_to_end(index)
                return dict(cached)
        frame = self._load_disk_frame(index)
        n_at = len(frame.get("symbols") or ())
        with self._lock:
            self._cache[index] = frame
            self._cache_atoms += n_at
            while len(self._cache) > 1 and (len(self._cache) > self._cache_size or self._cache_atoms > self._max_cache_atoms):
                _old_idx, old_frame = self._cache.popitem(last=False)
                self._cache_atoms -= len(old_frame.get("symbols") or ())
            if index not in self._summaries:
                self._summaries[index] = summarize_frame(frame, index)
            elif self._summaries[index].fmax is None:
                fmax = _extract_fmax(frame)
                if fmax is not None:
                    self._summaries[index] = replace(self._summaries[index], fmax=fmax)
        return dict(frame)

    def _load_disk_frame(self, index: int) -> dict[str, Any]:
        assert self.path is not None
        if self.format == "lammps_dump":
            return _parse_lammps_frame(self.path, self._offsets[index], type_map=self.type_map)
        if self.format == "xyz":
            return _parse_xyz_frame(self.path, self._offsets[index])
        if self.format == "xdatcar" and self._xdatcar is not None:
            return _parse_xdatcar_frame(self.path, self._xdatcar, index)
        raise RuntimeError(f"Unsupported FrameStore format {self.format!r}")

    def frame_summary(self, index: int) -> FrameSummary:
        if index < 0:
            index += self._count
        if index in self._summaries:
            return self._summaries[index]
        summary = summarize_frame(self[index], index)
        self._summaries[index] = summary
        return summary

    def all_frame_summaries(self) -> list[FrameSummary]:
        return [self.frame_summary(i) for i in range(self._count)]

    @property
    def cache_len(self) -> int:
        return len(self._cache)

    @property
    def cache_atoms(self) -> int:
        return self._cache_atoms

    def clear_cache(self) -> None:
        self._cache.clear()
        self._cache_atoms = 0


def _positions_array(frame: Mapping[str, Any]) -> np.ndarray:
    raw = frame.get("positions")
    if raw is None:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(raw, dtype=np.float64).reshape(-1, 3)


def unwrap_trajectory_positions(
    frames: Sequence[Mapping[str, Any]] | FrameStore,
    *,
    atom_indices: Sequence[int] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Return unwrapped Cartesian positions ``(F, N, 3)`` handling NPT variable cells ``cell[F, 3, 3]``.

    Aligns atoms across frames by ``uids`` when unique UIDs are present so processor-reordered
    LAMMPS dumps or permuted frames remain consistent. Accumulates fractional increments
    ``df = f[t] - f[t-1]``, folds ``df -= round(df)`` on periodic axes (skipping folding when
    frames are already flagged ``info["unwrapped"] == True``), and maps each increment via the
    midpoint cell ``0.5 * (cell[t-1] + cell[t])``. Raises ``ValueError`` on ragged trajectories
    when tracked atoms disappear or atom counts mismatch.
    """
    n_frames = len(frames)
    if n_frames == 0:
        raise ValueError("Cannot unwrap an empty trajectory.")
    f0 = frames[0]
    syms0 = list(f0.get("symbols") or [])
    pos0 = _positions_array(f0)
    if len(pos0) != len(syms0):
        raise ValueError(f"Frame 0 has {len(syms0)} symbols but {len(pos0)} positions.")

    raw_uids0 = f0.get("uids")
    has_uid0 = (
        isinstance(raw_uids0, (list, tuple, np.ndarray))
        and len(raw_uids0) == len(syms0)
        and len(set(raw_uids0)) == len(syms0)
        and not ((f0.get("info") or {}).get("has_explicit_ids") is False)
    )
    uids0_all = [int(u) for u in raw_uids0] if has_uid0 else None

    if atom_indices is not None:
        sel = np.asarray(list(atom_indices), dtype=np.int64)
        if sel.size and (int(sel.min()) < 0 or int(sel.max()) >= len(syms0)):
            raise ValueError("atom_indices out of range for frame 0.")
        syms_out = [syms0[int(i)] for i in sel]
        tracked_uids = [uids0_all[int(i)] for i in sel] if uids0_all is not None else None
    else:
        sel = None
        syms_out = syms0
        tracked_uids = uids0_all

    n_sel = len(syms_out)
    unwrapped = np.empty((n_frames, n_sel, 3), dtype=np.float64)
    if n_sel == 0:
        return unwrapped, syms_out

    def _frame_state(fr: Mapping[str, Any], frame_idx: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, bool]:
        p = _positions_array(fr)
        fr_uids = fr.get("uids")
        fr_info = fr.get("info") if isinstance(fr.get("info"), Mapping) else {}
        fr_unwrapped = bool(fr_info.get("unwrapped"))
        if tracked_uids is not None and isinstance(fr_uids, (list, tuple, np.ndarray)) and len(fr_uids) == len(p) and not (fr_info.get("has_explicit_ids") is False):
            if sel is None and len(p) != n_sel:
                raise ValueError(f"Ragged trajectory at frame {frame_idx}: atom count changed ({n_sel} -> {len(p)}).")
            uid_to_row = {int(u): r for r, u in enumerate(fr_uids)}
            if len(uid_to_row) != len(p):
                raise ValueError(f"Duplicate atom UIDs at frame {frame_idx}.")
            try:
                order = [uid_to_row[u] for u in tracked_uids]
            except KeyError as exc:
                raise ValueError(f"Ragged trajectory at frame {frame_idx}: tracked atom UID {exc.args[0]} missing.") from exc
            p = p[order]
        elif sel is not None:
            if len(p) <= int(sel.max()):
                raise ValueError(f"Ragged trajectory at frame {frame_idx}: atom index out of range.")
            p = p[sel]
        elif len(p) != n_sel:
            raise ValueError(f"Ragged trajectory at frame {frame_idx}: atom count changed ({n_sel} -> {len(p)}).")
        c = structure_cell(fr)
        raw_pbc = fr.get("pbc")
        pbc_arr = np.asarray(
            [bool(raw_pbc[k]) for k in range(3)] if isinstance(raw_pbc, (list, tuple, np.ndarray)) and len(raw_pbc) == 3 else [c is not None] * 3,
            dtype=bool,
        )
        return p, c, pbc_arr, fr_unwrapped

    prev_pos, prev_cell, prev_pbc, prev_unwrapped = _frame_state(f0, 0)
    unwrapped[0] = prev_pos
    prev_frac = np.linalg.solve(prev_cell.T, prev_pos.T).T if (prev_cell is not None and prev_pbc.any()) else None

    for t in range(1, n_frames):
        cur_pos, cur_cell, cur_pbc, cur_unwrapped = _frame_state(frames[t], t)
        if cur_cell is not None and prev_cell is not None and cur_pbc.any() and prev_frac is not None:
            cur_frac = np.linalg.solve(cur_cell.T, cur_pos.T).T
            df = cur_frac - prev_frac
            if not (cur_unwrapped and prev_unwrapped):
                for ax in range(3):
                    if cur_pbc[ax] and prev_pbc[ax]:
                        df[:, ax] -= np.round(df[:, ax])
            mid_cell = 0.5 * (prev_cell + cur_cell)
            dr = df @ mid_cell
            prev_frac = cur_frac
        else:
            dr = cur_pos - prev_pos
            prev_frac = np.linalg.solve(cur_cell.T, cur_pos.T).T if (cur_cell is not None and cur_pbc.any()) else None
        unwrapped[t] = unwrapped[t - 1] + dr
        prev_pos, prev_cell, prev_pbc, prev_unwrapped = cur_pos, cur_cell, cur_pbc, cur_unwrapped

    return unwrapped, syms_out
