"""Curated 3D fragment library: small molecules, battery electrolytes, catalysis intermediates and
functional groups (stdlib + NumPy only).

Geometries are built from literature bond lengths, bond angles and torsions (gas-phase experimental
or high-level computed values) with a NeRF internal-coordinate builder; five- and six-membered
rings are planar cyclic polygons with the exact ring bond lengths. Nothing is built until the
library is first used.

Frame convention
----------------
Every fragment is stored in one frame: the anchor atom sits at the origin and ``attach_dir`` (the
open valence / binding direction, pointing from the anchor toward the parent atom or surface) is
``(0, 0, -1)``, so the fragment body extends toward ``+z``. Anchors are the atom that binds:
the carbonyl O of carbonates, the C of CO, the ipso C of phenyl, the O of ``*OH`` and so on. Flat
aromatics (benzene, ethylene) bind face-on: their ring plane is the xy-plane.

``spin_multiplicity`` is that of the isolated species (2 for radicals such as ``*OH``, 3 for
``O2`` and atomic ``*O``). Functional groups are substituents rather than standalone species and
are listed as closed-shell.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Sequence

import numpy as np

CATEGORIES: tuple[str, ...] = ("molecules", "electrolytes", "catalysis", "functional_groups")

_DOWN = (0.0, 0.0, -1.0)  # dummy point on the parent side of an anchor at the origin
_SIDE = (1.0, 0.0, -1.0)  # dummy dihedral reference: torsion 0 points along +x


@dataclass(frozen=True, eq=False)
class Fragment:
    """One library entry; ``positions`` (Å) are read-only, anchor at the origin."""

    key: str
    name: str
    category: str
    formula: str
    symbols: tuple[str, ...]
    positions: np.ndarray
    anchor_index: int
    attach_dir: np.ndarray
    formal_charge: int = 0
    spin_multiplicity: int = 1
    note: str = ""
    aliases: tuple[str, ...] = field(default_factory=tuple)

    @property
    def coords(self) -> np.ndarray:
        """Writable copy of ``positions``."""
        return np.array(self.positions, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "category": self.category,
            "formula": self.formula,
            "symbols": list(self.symbols),
            "positions": [[float(v) for v in row] for row in self.positions],
            "anchor_index": self.anchor_index,
            "attach_dir": [float(v) for v in self.attach_dir],
            "formal_charge": self.formal_charge,
            "spin_multiplicity": self.spin_multiplicity,
            "note": self.note,
        }


# ---- Geometry helpers ----


def _unit(v: Any) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def perpendicular(v: Any) -> np.ndarray:
    """A unit vector perpendicular to ``v`` (deterministic)."""
    u = _unit(v)
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return _unit(np.cross(u, ref))


def align_rotation(src: Any, dst: Any) -> np.ndarray:
    """Rotation matrix taking direction ``src`` onto direction ``dst`` (``R @ src ∥ dst``)."""
    u, v = _unit(src), _unit(dst)
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    axis = perpendicular(u) if c < -1.0 + 1e-12 else _unit(np.cross(u, v))
    t = math.acos(c)
    kx = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return math.cos(t) * np.eye(3) + math.sin(t) * kx + (1.0 - math.cos(t)) * np.outer(axis, axis)


def place_atom(a: Any, b: Any, c: Any, bond: float, angle: float, torsion: float) -> np.ndarray:
    """Point bonded to ``c`` at ``bond`` Å with angle b-c-new and dihedral a-b-c-new (degrees, NeRF)."""
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    bc = _unit(c - b)
    n = np.cross(b - a, bc)
    n = perpendicular(bc) if np.linalg.norm(n) < 1e-9 else _unit(n)
    m = np.cross(n, bc)
    th, ph = math.radians(angle), math.radians(torsion)
    return c - bond * math.cos(th) * bc + bond * math.sin(th) * (math.cos(ph) * m + math.sin(ph) * n)


def _zmat(rows: Sequence[tuple], symbols: Sequence[str] = (), positions: Sequence[Any] = ()) -> tuple[list[str], list[np.ndarray]]:
    """Append atoms from rows ``(symbol, xyz)`` or ``(symbol, c, bond, b, angle, a, torsion)``.

    ``c``, ``b`` and ``a`` are atom indices or explicit points (dummy atoms).
    """
    syms = list(symbols)
    pos = [np.asarray(p, dtype=float) for p in positions]

    def pt(ref: Any) -> np.ndarray:
        return pos[ref] if isinstance(ref, int) else np.asarray(ref, dtype=float)

    for row in rows:
        if len(row) == 2:
            pos.append(np.asarray(row[1], dtype=float))
        else:
            sym, c, bond, b, angle, a, torsion = row
            pos.append(place_atom(pt(a), pt(b), pt(c), bond, angle, torsion))
        syms.append(row[0])
    return syms, pos


def _ring(lengths: Sequence[float]) -> list[np.ndarray]:
    """Planar cyclic polygon (xy-plane, centred at the origin) whose sides have exactly ``lengths``."""
    lengths = [float(v) for v in lengths]

    def excess(radius: float) -> float:
        return sum(2.0 * math.asin(min(1.0, l / (2.0 * radius))) for l in lengths) - 2.0 * math.pi

    lo, hi = max(lengths) / 2.0, sum(lengths)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if excess(mid) > 0.0 else (lo, mid)
    radius = 0.5 * (lo + hi)
    out, theta = [], 0.0
    for l in lengths:
        out.append(np.array([radius * math.cos(theta), radius * math.sin(theta), 0.0]))
        theta += 2.0 * math.asin(l / (2.0 * radius))
    return out


def _exo(pos: Sequence[np.ndarray], center: int, n1: int, n2: int, bond: float) -> np.ndarray:
    """In-plane exocyclic atom on ``center`` along the outward bisector of its ring neighbours."""
    c = pos[center]
    return c + bond * _unit(2.0 * c - pos[n1] - pos[n2])


def _pair(pos: Sequence[np.ndarray], center: int, n1: int, n2: int, bond: float, spread: float = 109.5) -> list[np.ndarray]:
    """Two sp3 substituents on a ring atom of a planar ring (above and below the ring plane)."""
    c = pos[center]
    out = _unit(2.0 * c - pos[n1] - pos[n2])
    normal = _unit(np.cross(pos[n1] - c, pos[n2] - c))
    half = math.radians(spread / 2.0)
    return [c + bond * (math.cos(half) * out + s * math.sin(half) * normal) for s in (1.0, -1.0)]


def _tripod(bond_angle: float) -> float:
    """Angle (degrees) from the parent direction for three equivalent bonds spread by ``bond_angle``."""
    cos_beta = math.sqrt((2.0 * math.cos(math.radians(bond_angle)) + 1.0) / 3.0)
    return 180.0 - math.degrees(math.acos(cos_beta))


def _three(symbol: str, center: Any, bond: float, b: Any, angle: float, a: Any, start: float = 0.0) -> list[tuple]:
    """Three staggered substituents (torsions ``start``, ``start`` ± 120)."""
    return [(symbol, center, bond, b, angle, a, start + t) for t in (0.0, 120.0, -120.0)]


def _hill(symbols: Sequence[str]) -> str:
    counts = Counter(symbols)
    order = (["C"] + (["H"] if "H" in counts else []) + sorted(k for k in counts if k not in ("C", "H"))) if "C" in counts else sorted(counts)
    return "".join(f"{el}{counts[el] if counts[el] > 1 else ''}" for el in order)


# ---- Builders (each returns symbols, positions, anchor index, attach direction) ----

_Built = tuple[list[str], list[np.ndarray], int, Any]


def _canonical(anchor: str, *rows: tuple) -> _Built:
    """Atoms built directly in the library frame (``anchor`` = atom 0 at the origin)."""
    syms, pos = _zmat([(anchor, (0.0, 0.0, 0.0)), *rows])
    return syms, pos, 0, _DOWN


def _up(*chain: tuple[str, float]) -> _Built:
    """Linear species along +z: ``("C", 0), ("O", 1.128)`` gives anchor C and O 1.128 Å above."""
    z, syms, pos = 0.0, [], []
    for sym, gap in chain:
        z += gap
        syms.append(sym)
        pos.append(np.array([0.0, 0.0, z]))
    return syms, pos, 0, _DOWN


def _away(pos: Sequence[np.ndarray], anchor: int, ref: int | None = None) -> np.ndarray:
    """Binding direction pointing from ``ref`` (default: the centroid) through the anchor."""
    origin = np.mean(pos, axis=0) if ref is None else pos[ref]
    return pos[anchor] - origin


def _bisect_away(pos: Sequence[np.ndarray], anchor: int, n1: int, n2: int) -> np.ndarray:
    """Outward lone-pair bisector pointing away from two atoms bonded to ``anchor``."""
    return -(_unit(pos[n1] - pos[anchor]) + _unit(pos[n2] - pos[anchor]))


def _water() -> _Built:
    t = 180.0 - 104.52 / 2.0
    return _canonical("O", ("H", 0, 0.9572, _DOWN, t, _SIDE, 0.0), ("H", 0, 0.9572, _DOWN, t, _SIDE, 180.0))


def _methane() -> _Built:
    syms, pos = _zmat([("H", (0.0, 0.0, 0.0)), ("C", (0.0, 0.0, 1.087)), *_three("H", 1, 1.087, 0, 109.471, _SIDE)])
    return syms, pos, 0, _DOWN


def _ammonia() -> _Built:
    return _canonical("N", *_three("H", 0, 1.012, _DOWN, _tripod(106.7), _SIDE))


def _methanol() -> _Built:
    syms, pos = _zmat(
        [
            ("O", (0.0, 0.0, 0.0)),
            ("C", (0.0, 0.0, 1.427)),
            ("H", 0, 0.956, 1, 108.5, (1.0, 0.0, 0.0), 0.0),
            *_three("H", 1, 1.094, 0, 109.5, 2, 180.0),
        ]
    )
    return syms, pos, 0, _bisect_away(pos, 0, 1, 2)


def _ethanol() -> _Built:
    syms, pos = _zmat(
        [
            ("O", (0.0, 0.0, 0.0)),
            ("C", (0.0, 0.0, 1.431)),
            ("C", 1, 1.512, 0, 107.8, (1.0, 0.0, 0.0), 0.0),
            ("H", 0, 0.971, 1, 108.0, 2, 180.0),
            ("H", 1, 1.093, 0, 109.5, 2, 120.0),
            ("H", 1, 1.093, 0, 109.5, 2, -120.0),
            *_three("H", 2, 1.093, 1, 110.5, 0, 180.0),
        ]
    )
    return syms, pos, 0, _bisect_away(pos, 0, 1, 3)


def _benzene() -> _Built:
    syms, pos = [], []
    for sym, r in (("C", 1.397), ("H", 1.397 + 1.084)):
        for k in range(6):
            t = math.radians(60.0 * k)
            syms.append(sym)
            pos.append(np.array([r * math.cos(t), r * math.sin(t), 0.0]))
    return syms, pos, 0, _DOWN


def _ethylene() -> _Built:
    t = math.radians(121.2)
    h = 1.087
    pos = [np.zeros(3), np.array([1.339, 0.0, 0.0])]
    pos += [np.array([h * math.cos(t), s * h * math.sin(t), 0.0]) for s in (1.0, -1.0)]
    pos += [np.array([1.339 - h * math.cos(t), s * h * math.sin(t), 0.0]) for s in (1.0, -1.0)]
    return ["C", "C", "H", "H", "H", "H"], pos, 0, _DOWN


def _formic_acid() -> _Built:
    def ray(deg: float, r: float) -> tuple[float, float, float]:
        return (r * math.cos(math.radians(deg)), r * math.sin(math.radians(deg)), 0.0)

    syms, pos = _zmat(
        [
            ("C", (0.0, 0.0, 0.0)),
            ("O", (1.202, 0.0, 0.0)),
            ("O", ray(124.9, 1.343)),
            ("H", ray(-124.1, 1.097)),
            ("H", 2, 0.972, 0, 106.3, 1, 0.0),
        ]
    )
    return syms, pos, 1, _away(pos, 1, 0)


def _formaldehyde() -> _Built:
    t = math.radians(121.95)
    pos = [np.zeros(3), np.array([1.205, 0.0, 0.0])]
    pos += [np.array([1.111 * math.cos(t), s * 1.111 * math.sin(t), 0.0]) for s in (1.0, -1.0)]
    return ["C", "O", "H", "H"], pos, 1, _away(pos, 1, 0)


def _cyclic_carbonate(variant: str) -> _Built:
    """EC / PC / FEC (saturated ring) or VC (C=C ring); ring order C2, O3, C4, C5, O1."""
    if variant == "VC":
        pos = _ring([1.370, 1.390, 1.333, 1.390, 1.370])
    else:
        pos = _ring([1.333, 1.454, 1.529, 1.454, 1.333])
    syms = ["C", "O", "C", "C", "O"]
    syms.append("O")
    pos.append(_exo(pos, 0, 1, 4, 1.193))  # carbonyl O = index 5
    if variant == "VC":
        syms += ["H", "H"]
        pos += [_exo(pos, 2, 1, 3, 1.075), _exo(pos, 3, 2, 4, 1.075)]
        return syms, pos, 5, _away(pos, 5, 0)
    up4, down4 = _pair(pos, 2, 1, 3, 1.090)
    syms += ["H", "H"]
    pos += _pair(pos, 3, 2, 4, 1.090)
    if variant == "EC":
        syms += ["H", "H"]
        pos += [up4, down4]
    elif variant == "FEC":
        syms += ["F", "H"]
        pos += [_pair(pos, 2, 1, 3, 1.380)[0], down4]
    else:  # PC: methyl on C4
        syms += ["C", "H"]
        pos += [_pair(pos, 2, 1, 3, 1.510)[0], down4]
        syms, pos = _zmat(_three("H", len(pos) - 2, 1.090, 2, 110.0, 1, 180.0), syms, pos)
    return syms, pos, 5, _away(pos, 5, 0)


def _linear_carbonate(left: str, right: str) -> _Built:
    """Dialkyl carbonate (cis-cis): ``"Me"`` or ``"Et"`` on each ester O."""
    syms, pos = _zmat(
        [
            ("C", (0.0, 0.0, 0.0)),
            ("O", (1.205, 0.0, 0.0)),
            ("O", 0, 1.338, 1, 125.9, (1.205, 1.0, 0.0), 0.0),
            ("O", 0, 1.338, 1, 125.9, 2, 180.0),
            ("C", 2, 1.437, 0, 114.5, 1, 0.0),
            ("C", 3, 1.437, 0, 114.5, 1, 0.0),
        ]
    )
    for alkyl, (o, c) in ((left, (2, 4)), (right, (3, 5))):
        if alkyl == "Me":
            syms, pos = _zmat(_three("H", c, 1.090, o, 109.5, 0, 180.0), syms, pos)
        else:
            tail = len(pos)
            syms, pos = _zmat(
                [
                    ("C", c, 1.515, o, 107.5, 0, 180.0),
                    ("H", c, 1.090, o, 109.5, 0, 60.0),
                    ("H", c, 1.090, o, 109.5, 0, -60.0),
                    *_three("H", tail, 1.090, c, 110.5, o, 180.0),
                ],
                syms,
                pos,
            )
    return syms, pos, 1, _away(pos, 1, 0)


def _dme() -> _Built:
    syms, pos = _zmat(
        [
            ("C", (0.0, 0.0, 0.0)),
            ("O", (1.415, 0.0, 0.0)),
            ("C", 1, 1.415, 0, 112.0, (0.0, 1.0, 0.0), 180.0),
            ("C", 2, 1.520, 1, 109.5, 0, 180.0),
            ("O", 3, 1.415, 2, 109.5, 1, 180.0),
            ("C", 4, 1.415, 3, 112.0, 2, 180.0),
            *_three("H", 0, 1.090, 1, 109.5, 2, 180.0),
            ("H", 2, 1.090, 1, 109.5, 0, 60.0),
            ("H", 2, 1.090, 1, 109.5, 0, -60.0),
            ("H", 3, 1.090, 2, 109.5, 1, 60.0),
            ("H", 3, 1.090, 2, 109.5, 1, -60.0),
            *_three("H", 5, 1.090, 4, 109.5, 3, 180.0),
        ]
    )
    return syms, pos, 1, _bisect_away(pos, 1, 0, 2)


def _dioxolane() -> _Built:
    pos = _ring([1.410, 1.410, 1.430, 1.530, 1.430])  # O1, C2, O3, C4, C5
    syms = ["O", "C", "O", "C", "C"]
    for center, n1, n2 in ((1, 0, 2), (3, 2, 4), (4, 3, 0)):
        syms += ["H", "H"]
        pos += _pair(pos, center, n1, n2, 1.090)
    return syms, pos, 0, _away(pos, 0)


def _sulfonylimide(ligand: str) -> _Built:
    """TFSI- (``ligand="CF3"``) or FSI- (``"F"``), trans (C2) conformer."""
    rows: list[tuple] = [
        ("N", (0.0, 0.0, 0.0)),
        ("S", (1.570, 0.0, 0.0)),
        ("S", 0, 1.570, 1, 125.0, (1.570, 1.0, 0.0), 0.0),
    ]
    if ligand == "CF3":
        rows += [("C", 1, 1.830, 0, 103.0, 2, 90.0), ("C", 2, 1.830, 0, 103.0, 1, 90.0)]
    else:
        rows += [("F", 1, 1.580, 0, 102.0, 2, 90.0), ("F", 2, 1.580, 0, 102.0, 1, 90.0)]
    rows += [
        ("O", 1, 1.440, 0, 108.0, 2, -30.0),
        ("O", 1, 1.440, 0, 108.0, 2, -150.0),
        ("O", 2, 1.440, 0, 108.0, 1, -30.0),
        ("O", 2, 1.440, 0, 108.0, 1, -150.0),
    ]
    if ligand == "CF3":
        rows += _three("F", 3, 1.330, 1, 110.5, 0, 180.0) + _three("F", 4, 1.330, 2, 110.5, 0, 180.0)
    syms, pos = _zmat(rows)
    return syms, pos, 5, _away(pos, 5, 1)


def _pf6() -> _Built:
    r = 1.606
    dirs = [(0, 0, -1), (0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
    pos = [np.zeros(3)] + [r * np.asarray(d, dtype=float) for d in dirs]
    return ["P"] + ["F"] * 6, pos, 1, _away(pos, 1, 0)


def _bf4() -> _Built:
    dirs = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    pos = [np.zeros(3)] + [1.400 * _unit(d) for d in dirs]
    return ["B"] + ["F"] * 4, pos, 1, _away(pos, 1, 0)


def _carboxyl(c_o: float, c_oh: float, a_o: float, a_oh: float) -> _Built:
    return _canonical(
        "C",
        ("O", 0, c_o, _DOWN, a_o, _SIDE, 0.0),
        ("O", 0, c_oh, _DOWN, a_oh, _SIDE, 180.0),
        ("H", 2, 0.970, 0, 106.0, 1, 0.0),
    )


def _phenyl() -> _Built:
    center = np.array([0.0, 0.0, 1.397])
    syms, pos = [], []
    for sym, r, ks in (("C", 1.397, range(6)), ("H", 1.397 + 1.084, range(1, 6))):
        for k in ks:
            t = math.radians(60.0 * k)
            syms.append(sym)
            pos.append(center + r * np.array([math.sin(t), 0.0, -math.cos(t)]))
    return syms, pos, 0, _DOWN


# key, name, builder, charge, spin, note, aliases
_Spec = tuple[str, str, Callable[[], _Built], int, int, str, tuple[str, ...]]

_SPECS: dict[str, tuple[_Spec, ...]] = {
    "molecules": (
        ("H2O", "water", _water, 0, 1, "", ("water",)),
        ("CO", "carbon monoxide", lambda: _up(("C", 0.0), ("O", 1.128)), 0, 1, "", ("carbon monoxide",)),
        ("CO2", "carbon dioxide", lambda: _up(("O", 0.0), ("C", 1.160), ("O", 1.160)), 0, 1, "end-on", ("carbon dioxide",)),
        ("CH4", "methane", _methane, 0, 1, "binds through one H", ("methane",)),
        ("NH3", "ammonia", _ammonia, 0, 1, "", ("ammonia",)),
        ("H2", "hydrogen", lambda: _up(("H", 0.0), ("H", 0.741)), 0, 1, "", ("dihydrogen",)),
        ("O2", "oxygen", lambda: _up(("O", 0.0), ("O", 1.208)), 0, 3, "triplet ground state", ("dioxygen",)),
        ("N2", "nitrogen", lambda: _up(("N", 0.0), ("N", 1.098)), 0, 1, "", ("dinitrogen",)),
        ("CH3OH", "methanol", _methanol, 0, 1, "", ("methanol", "MeOH")),
        ("C2H5OH", "ethanol", _ethanol, 0, 1, "anti conformer", ("ethanol", "EtOH")),
        ("C6H6", "benzene", _benzene, 0, 1, "lies flat", ("benzene",)),
        ("C2H4", "ethylene", _ethylene, 0, 1, "lies flat", ("ethylene", "ethene")),
        ("HCOOH", "formic acid", _formic_acid, 0, 1, "Z (cis) conformer", ("formic acid",)),
        ("HCHO", "formaldehyde", _formaldehyde, 0, 1, "", ("formaldehyde", "CH2O")),
    ),
    "electrolytes": (
        ("EC", "ethylene carbonate", lambda: _cyclic_carbonate("EC"), 0, 1, "planar ring", ("ethylene carbonate",)),
        ("PC", "propylene carbonate", lambda: _cyclic_carbonate("PC"), 0, 1, "planar ring", ("propylene carbonate",)),
        ("DMC", "dimethyl carbonate", lambda: _linear_carbonate("Me", "Me"), 0, 1, "cis-cis", ("dimethyl carbonate",)),
        ("EMC", "ethyl methyl carbonate", lambda: _linear_carbonate("Me", "Et"), 0, 1, "cis-cis", ("ethyl methyl carbonate",)),
        ("DEC", "diethyl carbonate", lambda: _linear_carbonate("Et", "Et"), 0, 1, "cis-cis", ("diethyl carbonate",)),
        ("FEC", "fluoroethylene carbonate", lambda: _cyclic_carbonate("FEC"), 0, 1, "planar ring", ("fluoroethylene carbonate",)),
        ("VC", "vinylene carbonate", lambda: _cyclic_carbonate("VC"), 0, 1, "", ("vinylene carbonate",)),
        ("DME", "1,2-dimethoxyethane", _dme, 0, 1, "all-trans", ("dimethoxyethane", "glyme", "monoglyme")),
        ("DOL", "1,3-dioxolane", _dioxolane, 0, 1, "planar ring", ("dioxolane",)),
        ("TFSI-", "bis(trifluoromethanesulfonyl)imide", lambda: _sulfonylimide("CF3"), -1, 1, "trans (C2) conformer", ("TFSI", "NTf2", "bistriflimide")),
        ("FSI-", "bis(fluorosulfonyl)imide", lambda: _sulfonylimide("F"), -1, 1, "trans (C2) conformer", ("FSI",)),
        ("PF6-", "hexafluorophosphate", _pf6, -1, 1, "", ("hexafluorophosphate",)),
        ("BF4-", "tetrafluoroborate", _bf4, -1, 1, "", ("tetrafluoroborate",)),
    ),
    "catalysis": (
        ("*OH", "adsorbed hydroxyl", lambda: _up(("O", 0.0), ("H", 0.970)), 0, 2, "upright", ()),
        ("*O", "adsorbed oxygen", lambda: _up(("O", 0.0)), 0, 3, "atomic O is a triplet", ()),
        ("*H", "adsorbed hydrogen", lambda: _up(("H", 0.0)), 0, 2, "", ()),
        (
            "*OOH",
            "adsorbed hydroperoxyl",
            lambda: _canonical("O", ("O", 0, 1.450, _DOWN, 115.0, _SIDE, 0.0), ("H", 1, 0.980, 0, 102.0, _DOWN, 180.0)),
            0,
            2,
            "",
            (),
        ),
        ("*CO", "adsorbed carbon monoxide", lambda: _up(("C", 0.0), ("O", 1.150)), 0, 1, "C-bound, upright", ()),
        (
            "*CHO",
            "adsorbed formyl",
            lambda: _canonical("C", ("O", 0, 1.200, _DOWN, 120.0, _SIDE, 0.0), ("H", 0, 1.110, _DOWN, 120.0, _SIDE, 180.0)),
            0,
            2,
            "C-bound",
            (),
        ),
        (
            "*COH",
            "adsorbed hydroxymethylidyne",
            lambda: _canonical("C", ("O", 0, 1.330, _DOWN, 180.0, _SIDE, 0.0), ("H", 1, 0.980, 0, 110.0, _SIDE, 0.0)),
            0,
            2,
            "C-bound",
            (),
        ),
        (
            "*OCH3",
            "adsorbed methoxy",
            lambda: _canonical("O", ("C", 0, 1.420, _DOWN, 180.0, _SIDE, 0.0), *_three("H", 1, 1.090, 0, 109.5, _SIDE)),
            0,
            2,
            "O-bound, upright",
            (),
        ),
        ("*COOH", "adsorbed carboxyl", lambda: _carboxyl(1.210, 1.350, 120.0, 120.0), 0, 2, "C-bound", ()),
        ("*CH3", "adsorbed methyl", lambda: _canonical("C", *_three("H", 0, 1.090, _DOWN, 109.471, _SIDE)), 0, 2, "", ()),
        (
            "*NH2",
            "adsorbed amino",
            lambda: _canonical("N", ("H", 0, 1.020, _DOWN, 127.0, _SIDE, 0.0), ("H", 0, 1.020, _DOWN, 127.0, _SIDE, 180.0)),
            0,
            2,
            "",
            (),
        ),
        ("*NO", "adsorbed nitric oxide", lambda: _up(("N", 0.0), ("O", 1.170)), 0, 2, "N-bound, upright", ()),
    ),
    "functional_groups": (
        ("-CH3", "methyl group", lambda: _canonical("C", *_three("H", 0, 1.090, _DOWN, 109.471, _SIDE)), 0, 1, "", ("methyl",)),
        ("-OH", "hydroxyl group", lambda: _canonical("O", ("H", 0, 0.960, _DOWN, 108.5, _SIDE, 0.0)), 0, 1, "", ("hydroxyl", "hydroxy")),
        (
            "-NH2",
            "amino group",
            lambda: _canonical("N", ("H", 0, 1.010, _DOWN, 112.0, _SIDE, 60.0), ("H", 0, 1.010, _DOWN, 112.0, _SIDE, -60.0)),
            0,
            1,
            "",
            ("amino", "amine"),
        ),
        ("-COOH", "carboxyl group", lambda: _carboxyl(1.210, 1.360, 125.0, 112.0), 0, 1, "", ("carboxyl", "carboxylic acid")),
        ("-CF3", "trifluoromethyl group", lambda: _canonical("C", *_three("F", 0, 1.335, _DOWN, 111.0, _SIDE)), 0, 1, "", ("trifluoromethyl",)),
        ("-CN", "cyano group", lambda: _up(("C", 0.0), ("N", 1.157)), 0, 1, "", ("cyano", "nitrile")),
        ("-F", "fluoro", lambda: _up(("F", 0.0)), 0, 1, "", ("fluoro", "fluorine")),
        ("-Cl", "chloro", lambda: _up(("Cl", 0.0)), 0, 1, "", ("chloro", "chlorine")),
        (
            "-NO2",
            "nitro group",
            lambda: _canonical("N", ("O", 0, 1.220, _DOWN, 117.5, _SIDE, 0.0), ("O", 0, 1.220, _DOWN, 117.5, _SIDE, 180.0)),
            0,
            1,
            "",
            ("nitro",),
        ),
        ("-Ph", "phenyl group", _phenyl, 0, 1, "", ("phenyl", "C6H5")),
    ),
}

_LIBRARY: dict[str, Fragment] | None = None


def _make(category: str, spec: _Spec) -> Fragment:
    key, name, build, charge, spin, note, aliases = spec
    symbols, positions, anchor, attach = build()
    pos = np.asarray(positions, dtype=float)
    pos = (pos - pos[anchor]) @ align_rotation(attach, _DOWN).T
    pos[np.abs(pos) < 1e-12] = 0.0
    pos.flags.writeable = False
    down = np.array(_DOWN)
    down.flags.writeable = False
    return Fragment(
        key=key,
        name=name,
        category=category,
        formula=_hill(symbols),
        symbols=tuple(symbols),
        positions=pos,
        anchor_index=int(anchor),
        attach_dir=down,
        formal_charge=int(charge),
        spin_multiplicity=int(spin),
        note=note,
        aliases=tuple(aliases),
    )


def _library() -> dict[str, Fragment]:
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = {spec[0]: _make(cat, spec) for cat, specs in _SPECS.items() for spec in specs}
    return _LIBRARY


# ---- Lookup ----


def _squash(text: str) -> str:
    return "".join(ch for ch in str(text).lower() if ch.isalnum())


def list_fragments(category: str | None = None, query: str = "") -> list[Fragment]:
    """Library entries in display order, optionally filtered by category and a substring ``query``."""
    if category is not None and category not in CATEGORIES:
        raise ValueError(f"Unknown fragment category {category!r}; expected one of {', '.join(CATEGORIES)}")
    q = str(query or "").strip().lower()
    out = []
    for frag in _library().values():
        if category is not None and frag.category != category:
            continue
        haystack = " ".join((frag.key, frag.name, frag.formula, *frag.aliases)).lower()
        if q and q not in haystack:
            continue
        out.append(frag)
    return out


def get_fragment(key: str | Fragment) -> Fragment:
    """Look a fragment up by key, name, alias or formula (case-insensitive; ``"pf6"`` finds ``PF6-``).

    Raises ``ValueError`` for unknown or ambiguous names (``"OH"`` matches ``*OH`` and ``-OH``).
    """
    if isinstance(key, Fragment):
        return key
    text = str(key or "").strip()
    lib = _library()
    if text in lib:
        return lib[text]
    lower = text.lower()
    for stage in (
        lambda f: f.key.lower() == lower,
        lambda f: lower in (f.name.lower(), *(a.lower() for a in f.aliases)),
        lambda f: _squash(text) != "" and _squash(text) in (_squash(f.key), _squash(f.name), *(_squash(a) for a in f.aliases)),
        lambda f: f.formula.lower() == lower,
    ):
        hits = [f for f in lib.values() if stage(f)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(f"Fragment {text!r} is ambiguous: {', '.join(f.key for f in hits)}")
    raise ValueError(f"Unknown fragment {text!r}; try list_fragments() (e.g. {', '.join(list(lib)[:6])}, ...)")


def fragment_charge_warning(frag_or_charge: Fragment | str | int, spin_multiplicity: int = 1) -> str | None:
    """User-facing warning for a charged or open-shell fragment; ``None`` for a neutral singlet."""
    if isinstance(frag_or_charge, (Fragment, str)):
        frag = get_fragment(frag_or_charge)
        name, charge, spin = frag.key, frag.formal_charge, frag.spin_multiplicity
    else:
        name, charge, spin = "this fragment", int(frag_or_charge), int(spin_multiplicity)
    parts = []
    if charge:
        parts.append(
            f"{name} carries a formal charge of {charge:+d}: set the total charge of the cell "
            "(e.g. VASP NELECT) or add a counter-ion"
        )
    if spin > 1:
        parts.append(f"{name} is open-shell (spin multiplicity {spin}): run spin-polarized (e.g. VASP ISPIN = 2)")
    return "; ".join(parts) or None
