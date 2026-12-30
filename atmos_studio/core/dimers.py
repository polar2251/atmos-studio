"""Homonuclear dimer detection (PBC-aware), multi-order parallel bonds, and capsule envelopes.

Pure Python + NumPy module (no Qt, bpy, or SciPy dependencies) so it can be imported directly
from ``atmos_studio.core``, Pillow/OpenGL viewports, and the standalone Blender addon bundle.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np

DEFAULT_DIMER_COLOR = "#CA8A04"  # Bright amber-gold: crisp contrast between red O atoms on light & dark backdrops
DEFAULT_DIMER_ENVELOPE_COLOR = "#D97706"  # Warm amber-gold (no orange+navy dual-primary clash)
DEFAULT_DIMER_ENVELOPE_ALPHA = 0.24
DEFAULT_DIMER_ENVELOPE_RADIUS = 0.78
DEFAULT_DIMER_BOND_RADIUS = 0.12
DEFAULT_DIMER_MIN_DIST = 0.85
DEFAULT_DIMER_CUTOFF = 1.65

DEFAULT_DIMER_CONFIG: dict[str, Any] = {
    "enabled": False,
    "element": "O",
    "min_dist": DEFAULT_DIMER_MIN_DIST,
    "cutoff": DEFAULT_DIMER_CUTOFF,
    "bond_order": "auto",
    "bond_radius": DEFAULT_DIMER_BOND_RADIUS,
    "bond_color": DEFAULT_DIMER_COLOR,
    "atom_color": "",
    "envelope": True,
    "envelope_radius": DEFAULT_DIMER_ENVELOPE_RADIUS,
    "envelope_color": DEFAULT_DIMER_ENVELOPE_COLOR,
    "envelope_alpha": DEFAULT_DIMER_ENVELOPE_ALPHA,
    "show_distance": False,
}

_RE_ELEMENT = re.compile(r"^[A-Z][a-z]?$")
_RE_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _normalize_element_symbol(raw: Any, fallback: str = "O") -> str:
    txt = str(raw or "").strip()
    if not txt:
        return fallback
    norm = txt[0].upper() + txt[1:].lower() if len(txt) <= 2 else txt
    if not _RE_ELEMENT.match(norm):
        raise ValueError(f"Invalid dimer element symbol {raw!r}; expected e.g. 'O', 'S', 'N'.")
    return norm


def _normalize_hex(raw: Any, *, allow_empty: bool = False, fallback: str = "") -> str:
    txt = str(raw or "").strip()
    if not txt:
        return "" if allow_empty else fallback
    if not txt.startswith("#"):
        txt = "#" + txt
    if not _RE_HEX_COLOR.match(txt):
        raise ValueError(f"Invalid hex color {raw!r}; expected '#RRGGBB'{ ' or empty' if allow_empty else '' }.")
    return txt.upper()


def _parse_bond_order(raw: Any) -> int | str:
    if raw is None:
        return "auto"
    if isinstance(raw, bool):
        raise ValueError(f"Invalid dimer bond_order {raw!r}; expected 1, 2, 3, or 'auto'.")
    if isinstance(raw, (int, np.integer)):
        iv = int(raw)
        if iv in (1, 2, 3):
            return iv
        raise ValueError(f"Invalid dimer bond_order {raw!r}; expected 1, 2, 3, or 'auto'.")
    s = str(raw).strip().lower()
    if s in ("", "auto"):
        return "auto"
    if s in ("1", "2", "3"):
        return int(s)
    raise ValueError(f"Invalid dimer bond_order {raw!r}; expected 1, 2, 3, or 'auto'.")


def normalize_dimers_config(raw: Any) -> dict[str, Any]:
    """Return a validated, canonical copy of a ``style.dimers`` dictionary."""
    cfg = dict(DEFAULT_DIMER_CONFIG)
    if not isinstance(raw, dict):
        if raw is True:
            cfg["enabled"] = True
        return cfg

    if "enabled" in raw:
        cfg["enabled"] = bool(raw["enabled"])
    if raw.get("element") is not None:
        cfg["element"] = _normalize_element_symbol(raw["element"], fallback="O")
    if raw.get("min_dist") is not None:
        md = float(raw["min_dist"])
        if not math.isfinite(md) or md <= 0.0 or md >= 4.0:
            raise ValueError(f"dimers.min_dist must be finite in (0, 4), got {raw['min_dist']!r}.")
        cfg["min_dist"] = md
    if raw.get("cutoff") is not None:
        co = float(raw["cutoff"])
        if not math.isfinite(co) or co < 0.2 or co > 4.0:
            raise ValueError(f"dimers.cutoff must be finite in [0.2, 4.0], got {raw['cutoff']!r}.")
        cfg["cutoff"] = co
    if cfg["min_dist"] >= cfg["cutoff"]:
        raise ValueError(f"dimers.min_dist ({cfg['min_dist']}) must be < dimers.cutoff ({cfg['cutoff']}).")
    if "bond_order" in raw:
        cfg["bond_order"] = _parse_bond_order(raw["bond_order"])
    if raw.get("bond_radius") is not None:
        br = float(raw["bond_radius"])
        if not math.isfinite(br) or br < 0.02 or br > 0.6:
            raise ValueError(f"dimers.bond_radius must be finite in [0.02, 0.6], got {raw['bond_radius']!r}.")
        cfg["bond_radius"] = br
    if raw.get("bond_color") is not None:
        cfg["bond_color"] = _normalize_hex(raw["bond_color"], allow_empty=True, fallback=DEFAULT_DIMER_COLOR)
    if raw.get("atom_color") is not None:
        cfg["atom_color"] = _normalize_hex(raw["atom_color"], allow_empty=True, fallback="")
    if "envelope" in raw:
        cfg["envelope"] = bool(raw["envelope"])
    if raw.get("envelope_radius") is not None:
        er = float(raw["envelope_radius"])
        if not math.isfinite(er) or er < 0.2 or er > 2.5:
            raise ValueError(f"dimers.envelope_radius must be finite in [0.2, 2.5], got {raw['envelope_radius']!r}.")
        cfg["envelope_radius"] = er
    if raw.get("envelope_color") is not None:
        cfg["envelope_color"] = _normalize_hex(
            raw["envelope_color"], allow_empty=False, fallback=DEFAULT_DIMER_ENVELOPE_COLOR
        )
    if raw.get("envelope_alpha") is not None:
        ea = float(raw["envelope_alpha"])
        if not math.isfinite(ea) or ea < 0.0 or ea > 1.0:
            raise ValueError(f"dimers.envelope_alpha must be finite in [0, 1], got {raw['envelope_alpha']!r}.")
        cfg["envelope_alpha"] = ea
    if "show_distance" in raw:
        cfg["show_distance"] = bool(raw["show_distance"])
    return cfg


def parse_dimers_spec(spec: str | bool | dict[str, Any] | None) -> dict[str, Any]:
    """Parse CLI/MCP dimer shorthand into a partial ``style.dimers`` dictionary.

    Accepted forms:
      - ``None`` -> ``{}`` (leave style unchanged)
      - ``False`` / ``"none"`` / ``"off"`` / ``"false"`` -> ``{"enabled": False}``
      - ``True`` / ``"auto"`` / ``"true"`` / ``"on"`` -> ``{"enabled": True, "element": "O"}``
      - ``"EL"``, ``"EL:CUTOFF"``, ``"EL:CUTOFF:ORDER"``,
        ``"EL:MIN..CUTOFF"``, ``"EL:MIN..CUTOFF:ORDER"``
    """
    if spec is None:
        return {}
    if isinstance(spec, bool):
        return {"enabled": spec, "element": "O"} if spec else {"enabled": False}
    if isinstance(spec, dict):
        return normalize_dimers_config(spec)

    raw_s = str(spec).strip()
    if not raw_s:
        return {"enabled": True, "element": "O"}
    low = raw_s.lower()
    if low in ("none", "off", "false", "0"):
        return {"enabled": False}
    if low in ("auto", "true", "on", "1"):
        return {"enabled": True, "element": "O"}

    parts = [p.strip() for p in raw_s.split(":")]
    if len(parts) > 3:
        raise ValueError(
            f"Invalid dimers spec {spec!r}; expected 'EL', 'EL:CUTOFF', 'EL:CUTOFF:ORDER', "
            "'EL:MIN..CUTOFF', or 'EL:MIN..CUTOFF:ORDER'."
        )
    out: dict[str, Any] = {"enabled": True, "element": _normalize_element_symbol(parts[0])}
    if len(parts) >= 2 and parts[1]:
        dist_tok = parts[1].rstrip("aAÅ")
        if ".." in dist_tok:
            lo_s, hi_s = dist_tok.split("..", 1)
            lo_v = float(lo_s.strip())
            hi_v = float(hi_s.strip())
            if not (math.isfinite(lo_v) and math.isfinite(hi_v)) or lo_v <= 0.0 or lo_v >= hi_v or hi_v > 4.0:
                raise ValueError(f"Invalid dimer distance range {parts[1]!r}; expected 0 < min < max <= 4.0.")
            out["min_dist"] = lo_v
            out["cutoff"] = hi_v
        else:
            hi_v = float(dist_tok)
            if not math.isfinite(hi_v) or hi_v < 0.2 or hi_v > 4.0:
                raise ValueError(f"Invalid dimer cutoff {parts[1]!r}; expected finite value in [0.2, 4.0].")
            if hi_v <= DEFAULT_DIMER_MIN_DIST:
                out["min_dist"] = max(0.05, hi_v * 0.5)
            out["cutoff"] = hi_v
    if len(parts) == 3 and parts[2]:
        out["bond_order"] = _parse_bond_order(parts[2])
    return out


def merge_dimers_spec(existing: Any, spec: str | bool | dict[str, Any] | None) -> dict[str, Any] | None:
    """Merge a CLI/MCP dimer shorthand into an existing ``style.dimers`` dict safely.

    Resets ``min_dist`` / ``cutoff`` when the element changes and the spec omits them, and
    lowers ``min_dist`` below ``cutoff`` when only a smaller ``cutoff`` is given. Returns
    ``None`` when ``spec`` is ``None`` (caller should leave existing config untouched).
    """
    if spec is None:
        return None
    patch = parse_dimers_spec(spec)
    if not patch:
        return None

    cur = dict(existing) if isinstance(existing, dict) else {}
    if patch.get("enabled") is False and len(patch) == 1:
        cur["enabled"] = False
        return normalize_dimers_config(cur)

    if "element" in patch and "element" in cur:
        try:
            old_el = _normalize_element_symbol(cur["element"])
            new_el = _normalize_element_symbol(patch["element"])
        except ValueError:
            old_el, new_el = "", ""
        if old_el and new_el and old_el != new_el:
            if "min_dist" not in patch:
                cur.pop("min_dist", None)
            if "cutoff" not in patch:
                cur.pop("cutoff", None)

    cur.update(patch)
    if "cutoff" in patch and "min_dist" not in patch:
        co = float(patch["cutoff"])
        cur_md = float(cur.get("min_dist", DEFAULT_DIMER_MIN_DIST))
        if cur_md >= co:
            cur["min_dist"] = round(max(0.05, co * 0.5), 3)
    return normalize_dimers_config(cur)


def classify_dimer_species(element: str, distance_a: float) -> tuple[str, int]:
    """Classify a homonuclear dimer bond length into ``(species_label, auto_bond_order)``."""
    el = str(element or "").strip()
    d = float(distance_a)
    if el == "O":
        if d <= 1.27:
            return ("trapped_O2", 2)
        if d <= 1.38:
            return ("superoxide", 2)
        return ("peroxide", 1)
    if el == "N":
        if d <= 1.15:
            return ("N2", 3)
        if d <= 1.28:
            return ("diazene", 2)
        return ("N-N_dimer", 1)
    return (f"{el}-{el}_dimer", 1)


def resolve_dimer_bond_order(cfg_order: Any, order_auto: int) -> int:
    """Resolve ``style.dimers.bond_order`` (``1|2|3|'auto'``) against an auto-detected order."""
    parsed = _parse_bond_order(cfg_order)
    if parsed == "auto":
        return max(1, min(3, int(order_auto)))
    return max(1, min(3, int(parsed)))


def _usable_cell(cell: Any, pbc: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if cell is None:
        return None
    try:
        c_arr = np.asarray(cell, dtype=np.float64)
        if c_arr.shape != (3, 3) or not np.all(np.isfinite(c_arr)):
            return None
        if abs(float(np.linalg.det(c_arr))) <= 1e-9:
            return None
        inv_c = np.linalg.inv(c_arr)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return None
    if pbc is None:
        pbc_mask = np.array([True, True, True], dtype=bool)
    else:
        pbc_list = list(pbc)
        pbc_mask = np.array([bool(pbc_list[k]) if k < len(pbc_list) else True for k in range(3)], dtype=bool)
    if not bool(np.any(pbc_mask)):
        return None
    return c_arr, inv_c, pbc_mask


def detect_dimers(
    symbols: Sequence[str],
    positions: Any,
    *,
    element: str = "O",
    min_dist: float = DEFAULT_DIMER_MIN_DIST,
    cutoff: float = DEFAULT_DIMER_CUTOFF,
    cell: Any = None,
    pbc: Any = None,
    ghost_start_index: int | None = None,
    include_pbc: bool = True,
) -> list[dict[str, Any]]:
    """Detect homonuclear dimer pairs with optional periodic minimum-image convention (MIC).

    Each returned dictionary contains:
      ``i``, ``j``, ``element``, ``distance_A``, ``raw_distance_A``,
      ``species``, ``order_auto``, ``is_pbc``, ``p0``, ``p1``.
    Sorted by ``(distance_A, i, j)``.
    """
    el = _normalize_element_symbol(element, fallback="O")
    md = float(min_dist)
    co = float(cutoff)
    if not (math.isfinite(md) and math.isfinite(co)) or md <= 0.0 or md >= co:
        raise ValueError(f"Invalid dimer distance window [{min_dist}, {cutoff}].")

    pos_arr = np.asarray(positions, dtype=np.float64)
    if pos_arr.size == 0:
        return []
    pos_arr = pos_arr.reshape(-1, 3)
    n = min(len(symbols), pos_arr.shape[0])
    if n < 2:
        return []

    ghost_idx = int(ghost_start_index) if ghost_start_index is not None else None
    el_indices = np.asarray(
        [
            k
            for k in range(n)
            if str(symbols[k]) == el and (ghost_idx is None or k < ghost_idx)
        ],
        dtype=np.int64,
    )
    m = int(el_indices.shape[0])
    if m < 2:
        return []

    sub_pos = pos_arr[el_indices]
    # Guard against huge O(M^2) allocations in pathological supercells by chunking rows.
    cell_info = _usable_cell(cell, pbc) if include_pbc else None
    shift_cart: np.ndarray | None = None
    if cell_info is not None:
        c_arr, inv_c, pbc_mask = cell_info
        ax_ranges = [(-1, 0, 1) if bool(pbc_mask[ax]) else (0,) for ax in range(3)]
        shifts = np.asarray(
            [(sx, sy, sz) for sx in ax_ranges[0] for sy in ax_ranges[1] for sz in ax_ranges[2]],
            dtype=np.float64,
        )
        shift_cart = shifts @ c_arr
    found: list[dict[str, Any]] = []

    chunk_sz = 512
    for row0 in range(0, m - 1, chunk_sz):
        row1 = min(m - 1, row0 + chunk_sz)
        for a_loc in range(row0, row1):
            b_start = a_loc + 1
            dv_raw = sub_pos[b_start:] - sub_pos[a_loc]
            if dv_raw.shape[0] == 0:
                continue
            raw_d = np.linalg.norm(dv_raw, axis=1)
            if cell_info is not None and shift_cart is not None:
                c_arr, inv_c, pbc_mask = cell_info
                df = dv_raw @ inv_c
                df[:, pbc_mask] -= np.round(df[:, pbc_mask])
                dv_base = df @ c_arr
                cand = dv_base[:, None, :] + shift_cart[None, :, :]
                mic_d = np.sqrt(np.min(np.einsum("ijk,ijk->ij", cand, cand), axis=1))
            else:
                mic_d = raw_d

            mask = (mic_d >= md) & (mic_d <= co) & np.isfinite(mic_d)
            if not np.any(mask):
                continue
            hits = np.flatnonzero(mask)
            ia = int(el_indices[a_loc])
            for h in hits.tolist():
                ib = int(el_indices[b_start + h])
                d_val = float(mic_d[h])
                raw_val = float(raw_d[h])
                is_pbc = bool(abs(raw_val - d_val) > 0.05)
                species, order_auto = classify_dimer_species(el, d_val)
                found.append(
                    {
                        "i": ia,
                        "j": ib,
                        "element": el,
                        "distance_A": round(d_val, 4),
                        "raw_distance_A": round(raw_val, 4),
                        "species": species,
                        "order_auto": order_auto,
                        "is_pbc": is_pbc,
                        "p0": sub_pos[a_loc].tolist(),
                        "p1": sub_pos[b_start + h].tolist(),
                    }
                )

    found.sort(key=lambda item: (item["distance_A"], item["i"], item["j"]))
    return found


def expand_multi_order_bond_segments(
    p0: Any,
    p1: Any,
    radius: float,
    order: int,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Expand a bond axis into 1, 2, or 3 parallel offset cylinder segments."""
    a = np.asarray(p0, dtype=np.float64).reshape(3)
    b = np.asarray(p1, dtype=np.float64).reshape(3)
    r = float(radius)
    ord_i = int(order)
    if ord_i <= 1:
        return [(a, b, r)]

    dv = b - a
    length = float(np.linalg.norm(dv))
    if length < 1e-8:
        return [(a, b, r)]
    d_hat = dv / length
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(d_hat[2])) < 0.90 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    perp = np.cross(d_hat, ref)
    p_norm = float(np.linalg.norm(perp))
    if p_norm < 1e-8:
        perp = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        perp = perp / p_norm

    if ord_i == 2:
        r_sub = 0.56 * r
        off = 1.18 * r * perp
        return [(a - off, b - off, r_sub), (a + off, b + off, r_sub)]

    r_sub = 0.45 * r
    off = 1.50 * r * perp
    return [(a - off, b - off, r_sub), (a.copy(), b.copy(), r_sub), (a + off, b + off, r_sub)]


def build_capsule_mesh(
    p0: Any,
    p1: Any,
    radius: float,
    *,
    color: str = DEFAULT_DIMER_ENVELOPE_COLOR,
    alpha: float = DEFAULT_DIMER_ENVELOPE_ALPHA,
    n_lon: int = 24,
    n_lat: int = 8,
) -> dict[str, Any]:
    """Build a closed smooth spherocylinder (capsule) mesh with outward CCW winding and exact normals."""
    a = np.asarray(p0, dtype=np.float64).reshape(3)
    b = np.asarray(p1, dtype=np.float64).reshape(3)
    r = max(1e-3, float(radius))
    dv = b - a
    length = float(np.linalg.norm(dv))
    if length < 1e-8:
        axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        a = a.copy()
        b = a.copy()
    else:
        axis = dv / length

    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(axis[2])) < 0.90 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    u = np.cross(axis, ref)
    u = u / max(1e-12, float(np.linalg.norm(u)))
    v = np.cross(axis, u)
    v = v / max(1e-12, float(np.linalg.norm(v)))

    lon_n = max(12, int(n_lon))
    lat_n = max(4, int(n_lat))
    thetas = np.linspace(0.0, 2.0 * math.pi, lon_n, endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    radial_dirs = cos_t[:, None] * u[None, :] + sin_t[:, None] * v[None, :]

    # Profile rings from bottom hemisphere (around a, phi in [-pi/2, 0]) to top hemisphere (around b, phi in [0, pi/2]).
    verts_list: list[np.ndarray] = []
    norms_list: list[np.ndarray] = []
    ring_indices: list[list[int]] = []

    def _add_pole(center: np.ndarray, normal: np.ndarray) -> int:
        idx = len(verts_list)
        verts_list.append(center + r * normal)
        norms_list.append(normal.copy())
        return idx

    bot_pole = _add_pole(a, -axis)

    # Bottom hemisphere rings (exclude pole, include equator at a)
    for k in range(1, lat_n + 1):
        phi = -0.5 * math.pi + (0.5 * math.pi * k / lat_n)
        cp = math.cos(phi)
        sp = math.sin(phi)
        n_ring = cp * radial_dirs + sp * axis[None, :]
        p_ring = a[None, :] + r * n_ring
        base = len(verts_list)
        verts_list.extend(p_ring)
        norms_list.extend(n_ring)
        ring_indices.append(list(range(base, base + lon_n)))

    # Top hemisphere rings (include equator at b, exclude pole)
    for k in range(lat_n):
        phi = 0.5 * math.pi * k / lat_n
        cp = math.cos(phi)
        sp = math.sin(phi)
        n_ring = cp * radial_dirs + sp * axis[None, :]
        p_ring = b[None, :] + r * n_ring
        base = len(verts_list)
        verts_list.extend(p_ring)
        norms_list.extend(n_ring)
        ring_indices.append(list(range(base, base + lon_n)))

    top_pole = _add_pole(b, axis)

    verts = np.asarray(verts_list, dtype=np.float64)
    norms = np.asarray(norms_list, dtype=np.float64)
    n_len = np.maximum(1e-12, np.linalg.norm(norms, axis=1))
    norms = norms / n_len[:, None]

    faces_raw: list[tuple[int, int, int]] = []
    first_ring = ring_indices[0]
    for s in range(lon_n):
        s_next = (s + 1) % lon_n
        faces_raw.append((bot_pole, first_ring[s_next], first_ring[s]))

    for r_i in range(len(ring_indices) - 1):
        r0 = ring_indices[r_i]
        r1 = ring_indices[r_i + 1]
        for s in range(lon_n):
            s_next = (s + 1) % lon_n
            faces_raw.append((r0[s], r0[s_next], r1[s_next]))
            faces_raw.append((r0[s], r1[s_next], r1[s]))

    last_ring = ring_indices[-1]
    for s in range(lon_n):
        s_next = (s + 1) % lon_n
        faces_raw.append((last_ring[s], last_ring[s_next], top_pole))

    faces = np.asarray(faces_raw, dtype=np.int32)
    # Guarantee outward CCW winding against the exact analytic vertex normals.
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    tri_n = np.cross(v1 - v0, v2 - v0)
    avg_n = norms[faces[:, 0]] + norms[faces[:, 1]] + norms[faces[:, 2]]
    flip = np.einsum("ij,ij->i", tri_n, avg_n) < 0.0
    if np.any(flip):
        faces[flip] = faces[flip][:, [0, 2, 1]]

    return {
        "vertices": verts,
        "faces": faces,
        "normals": norms,
        "color": _normalize_hex(color, fallback=DEFAULT_DIMER_ENVELOPE_COLOR),
        "alpha": max(0.0, min(1.0, float(alpha))),
        "style": "translucent",
        "roughness": 0.22,
        "specular": 0.55,
        "rim_strength": 0.45,
        "transparent_shadow": True,
        "two_sided": False,
        "alpha_scale": 1.0,
        "_kind": "dimer_capsule",
    }


def build_dimer_render_data(
    symbols: Sequence[str],
    positions: Any,
    radii: Any,
    raw_dimers_cfg: Any,
    *,
    cell: Any = None,
    pbc: Any = None,
    ghost_start_index: int | None = None,
) -> dict[str, Any]:
    """Compute detection + rendering primitives (bonds, capsules, annotations) for ``style.dimers``."""
    empty: dict[str, Any] = {
        "enabled": False,
        "config": dict(DEFAULT_DIMER_CONFIG),
        "pairs": [],
        "render_pairs": [],
        "pair_set": set(),
        "bond_specs": [],
        "capsules": [],
        "atom_indices": set(),
        "atom_color": "",
        "annotations": [],
    }
    if not isinstance(raw_dimers_cfg, dict) and raw_dimers_cfg is not True:
        return empty

    cfg = normalize_dimers_config(raw_dimers_cfg)
    if not bool(cfg.get("enabled", False)):
        empty["config"] = cfg
        return empty

    pos_arr = np.asarray(positions, dtype=np.float64)
    if pos_arr.size == 0:
        empty["enabled"] = True
        empty["config"] = cfg
        return empty
    pos_arr = pos_arr.reshape(-1, 3)
    rad_arr = np.asarray(radii, dtype=np.float64).reshape(-1)
    n = min(len(symbols), pos_arr.shape[0])

    all_pairs = detect_dimers(
        symbols[:n],
        pos_arr[:n],
        element=str(cfg["element"]),
        min_dist=float(cfg["min_dist"]),
        cutoff=float(cfg["cutoff"]),
        cell=cell,
        pbc=pbc,
        ghost_start_index=ghost_start_index,
        include_pbc=True,
    )
    # Never draw cell-spanning cylinders for wrapped pairs; boundary ghosts arrive with is_pbc=False.
    render_pairs = [d for d in all_pairs if not bool(d.get("is_pbc", False))]

    pair_set: set[tuple[int, int]] = set()
    bond_specs: list[tuple[int, int, int, float, str]] = []
    capsules: list[dict[str, Any]] = []
    atom_indices: set[int] = set()
    annotations: list[dict[str, Any]] = []

    cfg_order = cfg["bond_order"]
    b_rad = float(cfg["bond_radius"])
    b_col = str(cfg["bond_color"])
    want_env = bool(cfg["envelope"])
    env_r_base = float(cfg["envelope_radius"])
    env_col = str(cfg["envelope_color"])
    env_alpha = float(cfg["envelope_alpha"])
    want_dist = bool(cfg["show_distance"])

    for d in render_pairs:
        ia = int(d["i"])
        ib = int(d["j"])
        if not (0 <= ia < n and 0 <= ib < n):
            continue
        pair_key = (min(ia, ib), max(ia, ib))
        pair_set.add(pair_key)
        atom_indices.add(ia)
        atom_indices.add(ib)
        eff_order = resolve_dimer_bond_order(cfg_order, int(d["order_auto"]))
        bond_specs.append((ia, ib, eff_order, b_rad, b_col))
        if want_env and env_alpha >= 0.005:
            ri = float(rad_arr[ia]) if ia < len(rad_arr) else 0.66
            rj = float(rad_arr[ib]) if ib < len(rad_arr) else 0.66
            eff_env_r = max(env_r_base, max(ri, rj) + 0.12)
            capsules.append(
                build_capsule_mesh(
                    pos_arr[ia],
                    pos_arr[ib],
                    eff_env_r,
                    color=env_col,
                    alpha=env_alpha,
                )
            )
        if want_dist:
            annotations.append({"kind": "distance", "indices": [ia, ib]})

    return {
        "enabled": True,
        "config": cfg,
        "pairs": all_pairs,
        "render_pairs": render_pairs,
        "pair_set": pair_set,
        "bond_specs": bond_specs,
        "capsules": capsules,
        "atom_indices": atom_indices,
        "atom_color": str(cfg["atom_color"]),
        "annotations": annotations,
    }
