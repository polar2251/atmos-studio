"""Lightweight force-field-free CG -> AA backmapping polymer & block-copolymer builder for MLIP/DFT.

# INVARIANTS
# - Units: lengths in Angstrom (A), angles in degrees, masses in g/mol (IUPAC ATOMIC_MASSES),
#   mass density in g/cm^3 (1 cm^3 = 1e24 A^3).
# - Dependencies: pure NumPy at core; optional SciPy (`cKDTree`, `L-BFGS-B`) imported lazily with
#   pure-NumPy cell-list and L-BFGS fallbacks so headless zero-SciPy installs stay functional.
# - Topology & PBC: every chain stays unwrapped and covalently intact; molecule COMs are wrapped
#   only along unconstrained periodic axes; active x_range/y_range/z_range confinement bounds are
#   enforced on all atoms; scalars['mol_id'] is 1..N_chains and scalars['mol_type'] is 1..N_species.
# - Supported monomers (9): PE, PP, PIB, PS, PCHE, PTFE, PVDF, PEO, PAA.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from atmos_studio.core.edit_journal import compact_formula
from atmos_studio.core.packer import AVOGADRO, _parse_axis_range
from atmos_studio.elements import ATOMIC_MASSES

MAX_POLYMER_ATOMS = 30_000
MAX_CHAINS = 2_000
TACTICITIES: tuple[str, ...] = ("atactic", "isotactic", "syndiotactic")
END_CAP_MODES: tuple[str, ...] = ("auto", "H", "F")

# Standard covalent bond lengths (Angstrom)
_R_CC = 1.535
_R_CC_PEO = 1.525
_R_CC_AROM = 1.395
_R_CC_SP3_AROM = 1.510
_R_CC_CARB = 1.515
_R_CO_SINGLE = 1.425
_R_CO_CARB_OH = 1.355
_R_CO_DOUBLE = 1.210
_R_CH_SP3 = 1.090
_R_CH_AROM = 1.085
_R_OH = 0.968
_R_CF = 1.350

_TET_HALF_RAD = math.radians(109.471 / 2.0)
_TET_RAD = math.radians(109.471)
_BB_ANGLE_RAD = math.radians(112.0)


@dataclass(frozen=True)
class MonomerSpec:
    """Repeat-unit chemical and coarse-grained template for one polymer monomer."""

    key: str
    name: str
    repeat_formula: str
    backbone_elements: tuple[str, ...]
    backbone_bonds: tuple[float, ...]  # inter-atom bond lengths; last entry is bond to next monomer
    substituents: tuple[tuple[str, ...], ...]  # per backbone atom: 2 subs for C, 0 for O
    cg_step_a: float  # equilibrium CG bead-bead distance (A)
    cg_sigma_a: float  # excluded-volume soft-core bead diameter (A)
    default_cap: str  # "H" or "F"
    chiral_site: int | None = None  # backbone atom index with asymmetric substituents (for tacticity)


MONOMER_SPECS: dict[str, MonomerSpec] = {
    "PE": MonomerSpec(
        key="PE",
        name="Polyethylene (-CH2-CH2-)",
        repeat_formula="C2H4",
        backbone_elements=("C", "C"),
        backbone_bonds=(_R_CC, _R_CC),
        substituents=(("H", "H"), ("H", "H")),
        cg_step_a=2.54,
        cg_sigma_a=4.2,
        default_cap="H",
    ),
    "PP": MonomerSpec(
        key="PP",
        name="Polypropylene (-CH2-CH(CH3)-)",
        repeat_formula="C3H6",
        backbone_elements=("C", "C"),
        backbone_bonds=(_R_CC, _R_CC),
        substituents=(("H", "H"), ("CH3", "H")),
        cg_step_a=2.54,
        cg_sigma_a=4.8,
        default_cap="H",
        chiral_site=1,
    ),
    "PIB": MonomerSpec(
        key="PIB",
        name="Polyisobutylene (-CH2-C(CH3)2-)",
        repeat_formula="C4H8",
        backbone_elements=("C", "C"),
        backbone_bonds=(_R_CC, _R_CC),
        substituents=(("H", "H"), ("CH3", "CH3")),
        cg_step_a=2.54,
        cg_sigma_a=5.4,
        default_cap="H",
    ),
    "PS": MonomerSpec(
        key="PS",
        name="Polystyrene (-CH2-CH(C6H5)-)",
        repeat_formula="C8H8",
        backbone_elements=("C", "C"),
        backbone_bonds=(_R_CC, _R_CC),
        substituents=(("H", "H"), ("Ph", "H")),
        cg_step_a=2.54,
        cg_sigma_a=6.2,
        default_cap="H",
        chiral_site=1,
    ),
    "PCHE": MonomerSpec(
        key="PCHE",
        name="Poly(vinylcyclohexane) (-CH2-CH(C6H11)-)",
        repeat_formula="C8H14",
        backbone_elements=("C", "C"),
        backbone_bonds=(_R_CC, _R_CC),
        substituents=(("H", "H"), ("Cy", "H")),
        cg_step_a=2.54,
        cg_sigma_a=6.5,
        default_cap="H",
        chiral_site=1,
    ),
    "PTFE": MonomerSpec(
        key="PTFE",
        name="Polytetrafluoroethylene (-CF2-CF2-)",
        repeat_formula="C2F4",
        backbone_elements=("C", "C"),
        backbone_bonds=(1.540, 1.540),
        substituents=(("F", "F"), ("F", "F")),
        cg_step_a=2.56,
        cg_sigma_a=5.2,
        default_cap="F",
    ),
    "PVDF": MonomerSpec(
        key="PVDF",
        name="Poly(vinylidene fluoride) (-CH2-CF2-)",
        repeat_formula="C2H2F2",
        backbone_elements=("C", "C"),
        backbone_bonds=(_R_CC, _R_CC),
        substituents=(("H", "H"), ("F", "F")),
        cg_step_a=2.54,
        cg_sigma_a=4.7,
        default_cap="H",
    ),
    "PEO": MonomerSpec(
        key="PEO",
        name="Poly(ethylene oxide) (-CH2-CH2-O-)",
        repeat_formula="C2H4O",
        backbone_elements=("C", "C", "O"),
        backbone_bonds=(_R_CC_PEO, _R_CO_SINGLE, _R_CO_SINGLE),
        substituents=(("H", "H"), ("H", "H"), ()),
        cg_step_a=3.55,
        cg_sigma_a=4.6,
        default_cap="H",
    ),
    "PAA": MonomerSpec(
        key="PAA",
        name="Poly(acrylic acid) (-CH2-CH(COOH)-)",
        repeat_formula="C3H4O2",
        backbone_elements=("C", "C"),
        backbone_bonds=(_R_CC, _R_CC),
        substituents=(("H", "H"), ("COOH", "H")),
        cg_step_a=2.54,
        cg_sigma_a=5.4,
        default_cap="H",
        chiral_site=1,
    ),
}

_MONOMER_ALIASES: dict[str, str] = {k.upper(): k for k in MONOMER_SPECS}
_MONOMER_ALIASES.update({"PEG": "PEO", "POLYETHYLENE": "PE", "POLYSTYRENE": "PS", "TEFLON": "PTFE"})

_BLOCK_TOKEN_RE = re.compile(r"^([A-Za-z]+)[_*]?([0-9]+)$", re.ASCII)


@dataclass(frozen=True)
class PolymerComponent:
    """One polymer species (homopolymer or block copolymer) and chain count."""

    chain: str | Sequence[tuple[str, int]]
    count: int = 1
    tacticity: str = "atactic"
    end_cap: str = "auto"


@dataclass(frozen=True, eq=False)
class PolymerBuildResult:
    """Built polymer melt/film/ribbon neutral structure dict and physical QA diagnostics."""

    structure: dict[str, Any]
    n_atoms: int
    n_chains: int
    formula: str
    cell_lengths: tuple[float, float, float]
    density_g_cm3: float
    d_min_a: float
    min_hh_a: float | None
    optimizer: str  # "scipy_lbfgsb" or "numpy_lbfgs"
    summary: str
    warning: str | None = None
    min_heavy_nb_a: float | None = None
    max_bond_err_a: float = 0.0
    n_ring_piercings: int = 0


def list_monomers() -> list[MonomerSpec]:
    """Return the 9 supported monomer specifications in canonical order."""
    return list(MONOMER_SPECS.values())


def parse_chain_spec(spec: str | Sequence[tuple[str, int] | Mapping[str, Any]]) -> tuple[tuple[str, int], ...]:
    """Parse a block-copolymer DSL string (e.g. ``'PS3-b-PIB20-b-PS3'``) or block sequence.

    Returns canonical ``((monomer_key, repeat_count), ...)``.
    """
    blocks: list[tuple[str, int]] = []
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw:
            raise ValueError("Polymer chain specification cannot be empty.")
        # Split on '-b-' or '-' or '+' separators
        tokens = [t.strip() for t in re.split(r"(?i)-b-|[-\s+]+", raw) if t.strip()]
        if not tokens:
            raise ValueError(f"Could not parse polymer chain specification {spec!r}.")
        for tok in tokens:
            m = _BLOCK_TOKEN_RE.match(tok)
            if not m:
                raise ValueError(
                    f"Invalid polymer block token {tok!r} in {spec!r}; expected e.g. 'PE20' or 'PS3-b-PIB20-b-PS3'."
                )
            mon_raw, cnt_raw = m.group(1).upper(), int(m.group(2))
            if mon_raw not in _MONOMER_ALIASES:
                raise ValueError(f"Unknown monomer {m.group(1)!r}; supported: {', '.join(MONOMER_SPECS)}.")
            if cnt_raw < 1:
                raise ValueError(f"Repeat count for {mon_raw} must be >= 1, got {cnt_raw}.")
            blocks.append((_MONOMER_ALIASES[mon_raw], cnt_raw))
    elif isinstance(spec, Sequence):
        if not spec:
            raise ValueError("Polymer block list cannot be empty.")
        for item in spec:
            if isinstance(item, Mapping):
                mon_raw = str(item.get("monomer") or item.get("key") or "").strip().upper()
                cnt_val = item.get("count", item.get("n", 0))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                mon_raw = str(item[0]).strip().upper()
                cnt_val = item[1]
            else:
                raise ValueError(f"Invalid polymer block entry: {item!r}")
            if mon_raw not in _MONOMER_ALIASES:
                raise ValueError(f"Unknown monomer {mon_raw!r}; supported: {', '.join(MONOMER_SPECS)}.")
            if isinstance(cnt_val, bool) or not isinstance(cnt_val, (int, np.integer)) or int(cnt_val) < 1:
                raise ValueError(f"Repeat count for {mon_raw} must be an integer >= 1, got {cnt_val!r}.")
            blocks.append((_MONOMER_ALIASES[mon_raw], int(cnt_val)))
    else:
        raise ValueError(f"Unsupported chain spec type: {type(spec).__name__}")
    return tuple(blocks)


def _format_chain_spec(blocks: Sequence[tuple[str, int]]) -> str:
    return "-b-".join(f"{mon}{cnt}" for mon, cnt in blocks)


# ---- Pure-NumPy Geometry Helpers & Rigid Substituent Templates ----


def _unit(v: np.ndarray) -> np.ndarray:
    nrm = float(np.linalg.norm(v))
    if nrm < 1e-12:
        raise ValueError("Zero-length direction vector in polymer construction.")
    return v / nrm


def _ortho_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(u[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = _unit(ref - float(np.dot(ref, u)) * u)
    e2 = _unit(np.cross(u, e1))
    return e1, e2


def _make_phenyl_template() -> tuple[np.ndarray, tuple[str, ...], tuple[tuple[int, int, float], ...], tuple[tuple[int, int, float], ...]]:
    """Planar -C6H5 template with C_ipso at origin extending along +x in xy-plane."""
    pts: list[np.ndarray] = []
    syms: list[str] = []
    bonds: list[tuple[int, int, float]] = [(k, (k + 1) % 6, _R_CC_AROM) for k in range(6)]
    center = np.array([_R_CC_AROM, 0.0, 0.0], dtype=np.float64)
    for k in range(6):
        ang = math.radians(60.0 * k)
        rad = np.array([-math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
        pts.append(center + _R_CC_AROM * rad)
        syms.append("C")
    for k in range(1, 6):
        ang = math.radians(60.0 * k)
        rad = np.array([-math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
        h_idx = len(pts)
        pts.append(pts[k] + _R_CH_AROM * rad)
        syms.append("H")
        bonds.append((k, h_idx, _R_CH_AROM))
    coords = np.vstack(pts)
    # 1-4 cross-ring springs enforce planarity during Stage-3 relaxation
    extra_springs = tuple((k, k + 3, float(np.linalg.norm(coords[k] - coords[k + 3]))) for k in range(3))
    return coords, tuple(syms), tuple(bonds), extra_springs


def _make_chair_cyclohexyl_template() -> tuple[np.ndarray, tuple[str, ...], tuple[tuple[int, int, float], ...], tuple[tuple[int, int, float], ...]]:
    """Exact chair -C6H11 template with equatorial attachment at C0 (origin) extending along +x."""
    r_ring = (2.0 * _R_CC * math.sin(0.5 * _TET_RAD)) / math.sqrt(3.0)
    dz = 0.5 * math.sqrt(max(_R_CC**2 - r_ring**2, 1e-6))
    c_ring = np.zeros((6, 3), dtype=np.float64)
    for k in range(6):
        phi = math.radians(60.0 * k)
        c_ring[k] = [r_ring * math.cos(phi), r_ring * math.sin(phi), dz if (k % 2 == 0) else -dz]

    pts: list[np.ndarray] = [c_ring[k].copy() for k in range(6)]
    syms: list[str] = ["C"] * 6
    bonds: list[tuple[int, int, float]] = [(k, (k + 1) % 6, _R_CC) for k in range(6)]
    half = math.radians(107.5 / 2.0)
    d_eq_0: np.ndarray | None = None
    for k in range(6):
        u_prev = _unit(c_ring[(k - 1) % 6] - c_ring[k])
        u_next = _unit(c_ring[(k + 1) % 6] - c_ring[k])
        bis = _unit(-(u_prev + u_next))
        perp = _unit(np.cross(u_prev, u_next))
        d1 = math.cos(half) * bis + math.sin(half) * perp
        d2 = math.cos(half) * bis - math.sin(half) * perp
        d_ax, d_eq = (d1, d2) if abs(float(d1[2])) > abs(float(d2[2])) else (d2, d1)
        if k == 0:
            d_eq_0 = d_eq
            h_idx = len(pts)
            pts.append(c_ring[k] + _R_CH_SP3 * d_ax)
            syms.append("H")
            bonds.append((k, h_idx, _R_CH_SP3))
        else:
            for dv in (d_ax, d_eq):
                h_idx = len(pts)
                pts.append(c_ring[k] + _R_CH_SP3 * dv)
                syms.append("H")
                bonds.append((k, h_idx, _R_CH_SP3))
    assert d_eq_0 is not None
    coords = np.vstack(pts) - c_ring[0]
    ex = _unit(-d_eq_0)
    z_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ez = _unit(z_hint - float(np.dot(z_hint, ex)) * ex)
    ey = _unit(np.cross(ez, ex))
    rot = np.vstack([ex, ey, ez])
    aligned = coords @ rot.T
    # Preserve chair conformation via 1-4 trans-ring C-C distances
    extra_springs = tuple((k, k + 3, float(np.linalg.norm(aligned[k] - aligned[k + 3]))) for k in range(3))
    return aligned, tuple(syms), tuple(bonds), extra_springs


def _make_carboxyl_template() -> tuple[np.ndarray, tuple[str, ...], tuple[tuple[int, int, float], ...], tuple[tuple[int, int, float], ...]]:
    """Planar -C(=O)OH template with carboxyl C at origin extending along +x."""
    c_pt = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ang_o1 = math.radians(122.0)
    ang_o2 = math.radians(115.0)
    # Attachment bond enters along -x, so O= and -OH branch forward into +x
    o_dbl = np.array([-_R_CO_DOUBLE * math.cos(ang_o1), _R_CO_DOUBLE * math.sin(ang_o1), 0.0], dtype=np.float64)
    o_oh = np.array([-_R_CO_CARB_OH * math.cos(ang_o2), -_R_CO_CARB_OH * math.sin(ang_o2), 0.0], dtype=np.float64)
    u_co = _unit(c_pt - o_oh)
    # Place H cis to C=O (lowest-energy syn-carboxyl conformer, C-O-H = 108 deg)
    ang_coh = math.radians(108.0)
    perp_in_plane = np.array([-u_co[1], u_co[0], 0.0], dtype=np.float64)
    if float(np.dot(perp_in_plane, o_dbl - c_pt)) < 0.0:
        perp_in_plane = -perp_in_plane
    h_pt = o_oh + _R_OH * (math.cos(ang_coh) * u_co + math.sin(ang_coh) * _unit(perp_in_plane))
    coords = np.vstack([c_pt, o_dbl, o_oh, h_pt])
    syms = ("C", "O", "O", "H")
    bonds = ((0, 1, _R_CO_DOUBLE), (0, 2, _R_CO_CARB_OH), (2, 3, _R_OH))
    extra_springs = ((1, 3, float(np.linalg.norm(o_dbl - h_pt))),)
    return coords, syms, bonds, extra_springs


_PHENYL_TEMPLATE = _make_phenyl_template()
_CYCLOHEXYL_TEMPLATE = _make_chair_cyclohexyl_template()
_CARBOXYL_TEMPLATE = _make_carboxyl_template()


def _monomer_atom_counts(mon_key: str) -> dict[str, int]:
    """Element counts of one repeat unit (excluding terminal end-caps)."""
    spec = MONOMER_SPECS[mon_key]
    counts: dict[str, int] = {}
    for el in spec.backbone_elements:
        counts[el] = counts.get(el, 0) + 1
    for subs in spec.substituents:
        for s in subs:
            if s in ("H", "F"):
                counts[s] = counts.get(s, 0) + 1
            elif s == "CH3":
                counts["C"] = counts.get("C", 0) + 1
                counts["H"] = counts.get("H", 0) + 3
            elif s == "Ph":
                counts["C"] = counts.get("C", 0) + 6
                counts["H"] = counts.get("H", 0) + 5
            elif s == "Cy":
                counts["C"] = counts.get("C", 0) + 6
                counts["H"] = counts.get("H", 0) + 11
            elif s == "COOH":
                counts["C"] = counts.get("C", 0) + 1
                counts["O"] = counts.get("O", 0) + 2
                counts["H"] = counts.get("H", 0) + 1
    return counts


def _chain_end_caps(blocks: Sequence[tuple[str, int]], end_cap: str) -> tuple[str, str]:
    mode = str(end_cap or "auto").strip()
    if mode.lower() == "auto":
        first_spec = MONOMER_SPECS[blocks[0][0]]
        last_spec = MONOMER_SPECS[blocks[-1][0]]
        c_first = first_spec.default_cap if first_spec.backbone_elements[0] == "C" else "H"
        c_last = last_spec.default_cap if last_spec.backbone_elements[-1] == "C" else "H"
        return c_first, c_last
    cap = mode.upper()
    if cap not in ("H", "F"):
        raise ValueError(f"end_cap must be 'auto', 'H', or 'F', got {end_cap!r}")
    c_first = cap if MONOMER_SPECS[blocks[0][0]].backbone_elements[0] == "C" else "H"
    c_last = cap if MONOMER_SPECS[blocks[-1][0]].backbone_elements[-1] == "C" else "H"
    return c_first, c_last


def _chain_formula_and_mass(blocks: Sequence[tuple[str, int]], end_cap: str) -> tuple[dict[str, int], float]:
    counts: dict[str, int] = {}
    for mon, cnt in blocks:
        for el, n_el in _monomer_atom_counts(mon).items():
            counts[el] = counts.get(el, 0) + n_el * cnt
    c0, c1 = _chain_end_caps(blocks, end_cap)
    counts[c0] = counts.get(c0, 0) + 1
    counts[c1] = counts.get(c1, 0) + 1
    mass = sum(float(ATOMIC_MASSES[el]) * n_el for el, n_el in counts.items())
    return counts, mass


# ---- Pure-NumPy L-BFGS Fallback + SciPy L-BFGS-B Wrapper ----


def _build_wall_bounds(
    n: int,
    walls: tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return flat ``(lb, ub)`` coordinate bounds for active Cartesian confinement walls, or ``None``."""
    if all(w is None for w in walls) or n <= 0:
        return None
    lb = np.full((n, 3), -np.inf, dtype=np.float64)
    ub = np.full((n, 3), np.inf, dtype=np.float64)
    for ax, w in enumerate(walls):
        if w is not None:
            lb[:, ax] = float(w[0])
            ub[:, ax] = float(w[1])
    return lb.ravel(), ub.ravel()


def _minimize_numpy_lbfgs(
    fun_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    *,
    maxiter: int = 200,
    m_hist: int = 8,
    gtol: float = 1e-3,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Two-loop projected L-BFGS with backtracking Armijo line search (zero SciPy dependency)."""
    x = np.array(x0, dtype=np.float64, copy=True)
    if bounds is not None:
        lb, ub = bounds
        x = np.clip(x, lb, ub)
    else:
        lb = ub = None

    def _proj_grad(xv: np.ndarray, gv: np.ndarray) -> np.ndarray:
        if lb is None or ub is None:
            return gv
        return np.where(((xv <= lb + 1e-12) & (gv > 0.0)) | ((xv >= ub - 1e-12) & (gv < 0.0)), 0.0, gv)

    f, g = fun_grad(x)
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    for _ in range(max(1, int(maxiter))):
        g_eff = _proj_grad(x, g)
        gnorm = float(np.linalg.norm(g_eff, ord=np.inf))
        if not math.isfinite(gnorm) or gnorm <= gtol:
            break
        q = g_eff.copy()
        alphas: list[float] = []
        for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_k = rho_k * float(np.dot(s_k, q))
            alphas.append(a_k)
            q = q - a_k * y_k
        if y_hist:
            sy = float(np.dot(s_hist[-1], y_hist[-1]))
            yy = float(np.dot(y_hist[-1], y_hist[-1]))
            gamma = sy / yy if yy > 1e-20 else 1.0
            gamma = max(1e-6, min(gamma, 1e3))
        else:
            g2 = float(np.dot(g_eff, g_eff))
            gamma = min(1.0, 1.0 / math.sqrt(max(g2, 1.0)))
        r = gamma * q
        for s_k, y_k, rho_k, a_k in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            beta = rho_k * float(np.dot(y_k, r))
            r = r + s_k * (a_k - beta)
        p = -r
        if lb is not None and ub is not None:
            p = np.where(((x <= lb + 1e-12) & (p < 0.0)) | ((x >= ub - 1e-12) & (p > 0.0)), 0.0, p)
        dg = float(np.dot(g, p))
        used_sd = False
        if dg >= 0.0:
            p = -g_eff
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            used_sd = True

        accepted = False
        f_new, g_new, x_new = f, g, x
        for retry in range(2):
            p_max = float(np.max(np.abs(p)))
            if p_max <= 1e-15:
                break
            step = min(1.0, 0.35 / p_max) if p_max > 0.35 else 1.0
            for _ls in range(12):
                cand_x = x + step * p
                if lb is not None and ub is not None:
                    cand_x = np.clip(cand_x, lb, ub)
                dx = cand_x - x
                dg_eff = float(np.dot(g, dx))
                if dg_eff >= 0.0:
                    step *= 0.45
                    continue
                cand_f, cand_g = fun_grad(cand_x)
                if math.isfinite(cand_f) and cand_f <= f + 1e-4 * dg_eff:
                    x_new, f_new, g_new = cand_x, cand_f, cand_g
                    accepted = True
                    break
                step *= 0.45
            if accepted or used_sd or retry == 1:
                break
            # Reset L-BFGS curvature and retry one projected steepest-descent step
            p = -g_eff
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            used_sd = True

        if not accepted:
            break
        s = x_new - x
        y = g_new - g
        sy = float(np.dot(s, y))
        if sy > 1e-12:
            if len(s_hist) >= m_hist:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s)
            y_hist.append(y)
            rho_hist.append(1.0 / sy)
        x, f, g = x_new, f_new, g_new
    return x


def _minimize_lbfgs(
    fun_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    x0: np.ndarray,
    *,
    maxiter: int = 200,
    use_scipy: bool = True,
    bounds: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, str]:
    x_init = np.array(x0, dtype=np.float64, copy=True)
    if bounds is not None:
        x_init = np.clip(x_init, bounds[0], bounds[1])
    if use_scipy:
        try:
            from scipy.optimize import Bounds, minimize

            sc_bounds = Bounds(bounds[0], bounds[1]) if bounds is not None else None
            res = minimize(
                fun_grad,
                x_init,
                method="L-BFGS-B",
                jac=True,
                bounds=sc_bounds,
                options={"maxiter": int(maxiter)},
            )
            out = np.asarray(res.x, dtype=np.float64)
            if bounds is not None:
                out = np.clip(out, bounds[0], bounds[1])
            return out, "scipy_lbfgsb"
        except ImportError:
            pass
    return _minimize_numpy_lbfgs(fun_grad, x_init, maxiter=maxiter, bounds=bounds), "numpy_lbfgs"


# ---- Periodic Vectorized Neighbor Pair Finder (cKDTree + Pure-NumPy Cell-List Fallback) ----


def _wrap_for_kdtree(pos: np.ndarray, L: np.ndarray, pbc: tuple[bool, bool, bool]) -> np.ndarray:
    """Wrap periodic axes into strict ``[0, L)`` guarding IEEE-754 ``np.mod(-1e-17, L) == L``."""
    out = np.array(pos, dtype=np.float64, copy=True)
    for ax in range(3):
        if pbc[ax]:
            v = np.mod(out[:, ax], float(L[ax]))
            out[:, ax] = np.where(v >= float(L[ax]), 0.0, v)
    return out


def _mic_ortho(diff: np.ndarray, L: np.ndarray, pbc: tuple[bool, bool, bool]) -> np.ndarray:
    out = np.array(diff, dtype=np.float64, copy=True)
    for ax in range(3):
        if pbc[ax]:
            lax = float(L[ax])
            out[..., ax] -= np.round(out[..., ax] / lax) * lax
    return out


def _find_pairs_within(
    pos: np.ndarray,
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
    cutoff: float,
    *,
    use_scipy: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return all unique index pairs ``(i, j)`` with ``i < j`` within periodic distance ``<= cutoff``."""
    n = len(pos)
    if n <= 1:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty

    if use_scipy:
        try:
            from scipy.spatial import cKDTree

            pts = _wrap_for_kdtree(pos, L, pbc)
            # cKDTree requires boxsize[ax] == 0.0 for non-periodic axes and > 0 for periodic axes
            box_kd = np.array([float(L[ax]) if pbc[ax] else 0.0 for ax in range(3)], dtype=np.float64)
            can_use_kd = all((not pbc[ax]) or (float(L[ax]) > 2.0 * cutoff + 1e-6) for ax in range(3))
            if can_use_kd:
                tree = cKDTree(pts, boxsize=box_kd if any(pbc) else None)
                arr = tree.query_pairs(r=float(cutoff), output_type="ndarray")
                if len(arr) == 0:
                    empty = np.zeros(0, dtype=np.int64)
                    return empty, empty
                return arr[:, 0].astype(np.int64), arr[:, 1].astype(np.int64)
        except ImportError:
            pass

    # Pure-NumPy cell-list fallback (handles arbitrary cutoff & partial PBC cleanly)
    rc = max(float(cutoff), 0.5)
    pts = _wrap_for_kdtree(pos, L, pbc)
    if all(pbc):
        lo_b = np.zeros(3, dtype=np.float64)
        span = L.copy()
    else:
        lo_b = np.array([0.0 if pbc[ax] else float(pts[:, ax].min()) - 0.1 for ax in range(3)], dtype=np.float64)
        hi_b = np.array([float(L[ax]) if pbc[ax] else float(pts[:, ax].max()) + 0.1 for ax in range(3)], dtype=np.float64)
        span = np.maximum(hi_b - lo_b, rc)
    nc = np.maximum(np.floor(span / rc).astype(int), 1)
    cs = span / nc
    cell_idx = np.floor((pts - lo_b[None, :]) / cs[None, :]).astype(int)
    for ax in range(3):
        if pbc[ax]:
            cell_idx[:, ax] %= int(nc[ax])
        else:
            cell_idx[:, ax] = np.clip(cell_idx[:, ax], 0, int(nc[ax]) - 1)

    buckets: dict[tuple[int, int, int], list[int]] = {}
    for i in range(n):
        key = (int(cell_idx[i, 0]), int(cell_idx[i, 1]), int(cell_idx[i, 2]))
        buckets.setdefault(key, []).append(i)

    # Half-shell neighbor offsets to avoid duplicate inter-cell checks
    rc2 = float(cutoff) * float(cutoff)
    pi_chunks: list[np.ndarray] = []
    pj_chunks: list[np.ndarray] = []
    for key, idxs in buckets.items():
        arr_a = np.asarray(idxs, dtype=np.int64)
        pa = pts[arr_a]
        # Intra-cell pairs
        if len(arr_a) > 1:
            diff = _mic_ortho(pa[:, None, :] - pa[None, :, :], L, pbc)
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            iu = np.triu_indices(len(arr_a), 1)
            mask = d2[iu] <= rc2
            if np.any(mask):
                pi_chunks.append(arr_a[iu[0][mask]])
                pj_chunks.append(arr_a[iu[1][mask]])
        seen_nb: set[tuple[int, int, int]] = {key}
        for dx in (-1, 0, 1):
            nx = (key[0] + dx) % int(nc[0]) if pbc[0] else (key[0] + dx)
            if not (0 <= nx < int(nc[0])):
                continue
            for dy in (-1, 0, 1):
                ny = (key[1] + dy) % int(nc[1]) if pbc[1] else (key[1] + dy)
                if not (0 <= ny < int(nc[1])):
                    continue
                for dz in (-1, 0, 1):
                    nz = (key[2] + dz) % int(nc[2]) if pbc[2] else (key[2] + dz)
                    if not (0 <= nz < int(nc[2])):
                        continue
                    nb_key = (nx, ny, nz)
                    if nb_key <= key or nb_key in seen_nb:
                        continue
                    seen_nb.add(nb_key)
                    nb_idxs = buckets.get(nb_key)
                    if not nb_idxs:
                        continue
                    arr_b = np.asarray(nb_idxs, dtype=np.int64)
                    diff = _mic_ortho(pa[:, None, :] - pts[arr_b][None, :, :], L, pbc)
                    d2 = np.einsum("ijk,ijk->ij", diff, diff)
                    ii, jj = np.nonzero(d2 <= rc2)
                    if len(ii) > 0:
                        g_i = arr_a[ii]
                        g_j = arr_b[jj]
                        lo_p = np.minimum(g_i, g_j)
                        hi_p = np.maximum(g_i, g_j)
                        pi_chunks.append(lo_p)
                        pj_chunks.append(hi_p)
    if not pi_chunks:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    return np.concatenate(pi_chunks), np.concatenate(pj_chunks)


# ---- Stage 1: Coarse-Grained (CG) 1-Bead-Per-Monomer Packing & Soft-Core Relaxation ----


def _grow_cg_chains(
    chain_monomers: list[list[str]],
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
    walls: tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None],
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Generate initial unwrapped 1-bead-per-monomer CG chains inside the target box / walls."""
    n_beads = sum(len(ch) for ch in chain_monomers)
    pos = np.zeros((n_beads, 3), dtype=np.float64)
    ranges: list[tuple[int, int]] = []

    def _bounds_for(margin: float) -> tuple[np.ndarray, np.ndarray]:
        lo = np.zeros(3, dtype=np.float64)
        hi = L.copy()
        for ax in range(3):
            w = walls[ax]
            if w is not None:
                m_eff = min(margin, 0.25 * (w[1] - w[0]))
                lo[ax] = w[0] + m_eff
                hi[ax] = w[1] - m_eff
        return lo, hi

    def _in_walls(pt: np.ndarray, margin: float) -> bool:
        for ax in range(3):
            w = walls[ax]
            if w is not None:
                m_eff = min(margin, 0.25 * (w[1] - w[0]))
                if pt[ax] < w[0] + m_eff or pt[ax] > w[1] - m_eff:
                    return False
        return True

    cell_w = max(
        max((MONOMER_SPECS[k].cg_sigma_a for ch in chain_monomers for k in ch), default=5.0),
        5.0,
    )
    nc = np.maximum(np.floor(L / cell_w).astype(int), 1)
    cs = L / nc
    grid: dict[tuple[int, int, int], list[int]] = {}

    def _cell_key(pt: np.ndarray) -> tuple[int, int, int]:
        out_k = [0, 0, 0]
        for ax in range(3):
            v = math.floor(float(pt[ax]) / float(cs[ax]))
            n_ax = int(nc[ax])
            out_k[ax] = (v % n_ax) if pbc[ax] else max(0, min(n_ax - 1, v))
        return (out_k[0], out_k[1], out_k[2])

    def _min_d2_local(cand: np.ndarray, exclude_idx: int | None, cur_count: int) -> float:
        if cur_count <= 0:
            return cell_w * cell_w
        if cur_count <= 64:
            if exclude_idx is not None:
                ref = pos[:exclude_idx]
            else:
                ref = pos[:cur_count]
            if len(ref) == 0:
                return cell_w * cell_w
            diff = _mic_ortho(ref - cand[None, :], L, pbc)
            return float(np.einsum("ij,ij->i", diff, diff).min())

        ck = _cell_key(cand)
        cand_ids: list[int] = []
        seen_cells: set[tuple[int, int, int]] = set()
        for dx in (-1, 0, 1):
            nx = (ck[0] + dx) % int(nc[0]) if pbc[0] else (ck[0] + dx)
            if not (0 <= nx < int(nc[0])):
                continue
            for dy in (-1, 0, 1):
                ny = (ck[1] + dy) % int(nc[1]) if pbc[1] else (ck[1] + dy)
                if not (0 <= ny < int(nc[1])):
                    continue
                for dz in (-1, 0, 1):
                    nz = (ck[2] + dz) % int(nc[2]) if pbc[2] else (ck[2] + dz)
                    if not (0 <= nz < int(nc[2])):
                        continue
                    nbk = (nx, ny, nz)
                    if nbk in seen_cells:
                        continue
                    seen_cells.add(nbk)
                    bucket = grid.get(nbk)
                    if bucket:
                        cand_ids.extend(bucket)
        if exclude_idx is not None and cand_ids:
            cand_ids = [idx for idx in cand_ids if idx != exclude_idx]
        if not cand_ids:
            return cell_w * cell_w
        ref = pos[np.asarray(cand_ids, dtype=np.int64)]
        diff = _mic_ortho(ref - cand[None, :], L, pbc)
        return float(np.einsum("ij,ij->i", diff, diff).min())

    cursor = 0
    for ch in chain_monomers:
        m_len = len(ch)
        start_idx = cursor
        max_sig = max(MONOMER_SPECS[k].cg_sigma_a for k in ch)
        margin = max(1.2, 0.35 * max_sig)
        lo_s, hi_s = _bounds_for(margin)

        # Pick start bead furthest from already-placed beads out of 16 samples
        best_p0 = lo_s + rng.random(3) * (hi_s - lo_s)
        if cursor > 0:
            best_d2 = -1.0
            for _ in range(16):
                cand = lo_s + rng.random(3) * (hi_s - lo_s)
                d2 = _min_d2_local(cand, None, cursor)
                if d2 > best_d2:
                    best_d2 = d2
                    best_p0 = cand
        pos[cursor] = best_p0
        grid.setdefault(_cell_key(best_p0), []).append(cursor)
        cursor += 1

        prev_dir: np.ndarray | None = None
        for m in range(1, m_len):
            step_len = 0.5 * (MONOMER_SPECS[ch[m - 1]].cg_step_a + MONOMER_SPECS[ch[m]].cg_step_a)
            best_pt: np.ndarray | None = None
            best_score = -1e18
            for _trial in range(18):
                if prev_dir is None:
                    v = rng.normal(size=3)
                    nrm = float(np.linalg.norm(v))
                    d_vec = v / nrm if nrm > 1e-9 else np.array([1.0, 0.0, 0.0])
                else:
                    # Biased worm-like turning angle in [115, 165] deg (forward continuation, avoids hairpins)
                    cos_t = float(rng.uniform(math.cos(math.radians(65.0)), math.cos(math.radians(15.0))))
                    sin_t = math.sqrt(max(0.0, 1.0 - cos_t * cos_t))
                    phi = float(rng.uniform(0.0, 2.0 * math.pi))
                    e1, e2 = _ortho_basis(prev_dir)
                    d_vec = cos_t * prev_dir + sin_t * (math.cos(phi) * e1 + math.sin(phi) * e2)
                cand = pos[cursor - 1] + step_len * d_vec
                if not _in_walls(cand, margin):
                    # Gently steer back toward wall center
                    center_bias = 0.5 * (lo_s + hi_s) - pos[cursor - 1]
                    if float(np.linalg.norm(center_bias)) > 1e-6:
                        cand = pos[cursor - 1] + step_len * _unit(center_bias + 0.35 * rng.normal(size=3))
                    for ax in range(3):
                        w = walls[ax]
                        if w is not None:
                            m_eff = min(margin, 0.25 * (w[1] - w[0]))
                            cand[ax] = float(np.clip(cand[ax], w[0] + m_eff, w[1] - m_eff))
                # Score by minimum distance to earlier beads (excluding immediate parent)
                if cursor > 1:
                    score = _min_d2_local(cand, cursor - 1, cursor)
                else:
                    score = cell_w * cell_w
                if score > best_score:
                    best_score = score
                    best_pt = cand
            assert best_pt is not None
            prev_dir = _unit(best_pt - pos[cursor - 1])
            pos[cursor] = best_pt
            grid.setdefault(_cell_key(best_pt), []).append(cursor)
            cursor += 1
        ranges.append((start_idx, cursor))
    return pos, ranges


def _make_cg_energy_grad(
    n: int,
    b_i: np.ndarray,
    b_j: np.ndarray,
    b_r0: np.ndarray,
    a_i: np.ndarray,
    a_j: np.ndarray,
    a_rmin: np.ndarray,
    pi: np.ndarray,
    pj: np.ndarray,
    sig_ij: np.ndarray,
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
    walls: tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None],
    wall_pad: np.ndarray,
    *,
    kb: float = 120.0,
    ka: float = 40.0,
    knb: float = 22.0,
    kw: float = 100.0,
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    def _eg(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        X = x_flat.reshape(n, 3)
        g = np.zeros_like(X)
        energy = 0.0

        if len(b_i) > 0:
            d = X[b_i] - X[b_j]
            r = np.linalg.norm(d, axis=1) + 1e-12
            dr = r - b_r0
            energy += kb * float(np.dot(dr, dr))
            f = (2.0 * kb * dr / r)[:, None] * d
            np.add.at(g, b_i, f)
            np.add.at(g, b_j, -f)

        if len(a_i) > 0:
            d = X[a_i] - X[a_j]
            r = np.linalg.norm(d, axis=1) + 1e-12
            pen = a_rmin - r
            m = pen > 0.0
            if np.any(m):
                energy += ka * float(np.dot(pen[m], pen[m]))
                f = (-2.0 * ka * pen[m] / r[m])[:, None] * d[m]
                np.add.at(g, a_i[m], f)
                np.add.at(g, a_j[m], -f)

        if len(pi) > 0:
            d = _mic_ortho(X[pi] - X[pj], L, pbc)
            r = np.linalg.norm(d, axis=1) + 1e-12
            pen = sig_ij - r
            m = pen > 0.0
            if np.any(m):
                energy += knb * float(np.dot(pen[m], pen[m]))
                f = (-2.0 * knb * pen[m] / r[m])[:, None] * d[m]
                np.add.at(g, pi[m], f)
                np.add.at(g, pj[m], -f)

        for ax in range(3):
            w = walls[ax]
            if w is None:
                continue
            pad = np.minimum(wall_pad, 0.25 * (w[1] - w[0]))
            lo_pen = (w[0] + pad) - X[:, ax]
            ml = lo_pen > 0.0
            if np.any(ml):
                energy += kw * float(np.dot(lo_pen[ml], lo_pen[ml]))
                g[ml, ax] -= 2.0 * kw * lo_pen[ml]
            hi_pen = X[:, ax] - (w[1] - pad)
            mh = hi_pen > 0.0
            if np.any(mh):
                energy += kw * float(np.dot(hi_pen[mh], hi_pen[mh]))
                g[mh, ax] += 2.0 * kw * hi_pen[mh]

        return energy, g.ravel()

    return _eg


def _relax_cg_beads(
    pos0: np.ndarray,
    chain_monomers: list[list[str]],
    chain_ranges: list[tuple[int, int]],
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
    walls: tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None],
    *,
    use_scipy: bool = True,
) -> tuple[np.ndarray, str]:
    """2-stage ramped DPD-like soft-core CG relaxation to create clash-free monomer pockets."""
    n = len(pos0)
    if n <= 1:
        return pos0.copy(), "scipy_lbfgsb" if use_scipy else "numpy_lbfgs"

    sigmas = np.array([MONOMER_SPECS[k].cg_sigma_a for ch in chain_monomers for k in ch], dtype=np.float64)
    b_i_l: list[int] = []
    b_j_l: list[int] = []
    b_r0_l: list[float] = []
    a_i_l: list[int] = []
    a_j_l: list[int] = []
    a_rmin_l: list[float] = []
    excl: set[tuple[int, int]] = set()
    for ch, (s0, s1) in zip(chain_monomers, chain_ranges):
        for k in range(s0, s1 - 1):
            r0 = 0.5 * (MONOMER_SPECS[ch[k - s0]].cg_step_a + MONOMER_SPECS[ch[k + 1 - s0]].cg_step_a)
            b_i_l.append(k)
            b_j_l.append(k + 1)
            b_r0_l.append(r0)
            excl.add((k, k + 1))
        for k in range(s0, s1 - 2):
            r_ab = 0.5 * (MONOMER_SPECS[ch[k - s0]].cg_step_a + MONOMER_SPECS[ch[k + 1 - s0]].cg_step_a)
            r_bc = 0.5 * (MONOMER_SPECS[ch[k + 1 - s0]].cg_step_a + MONOMER_SPECS[ch[k + 2 - s0]].cg_step_a)
            r_min_13 = math.sqrt(r_ab * r_ab + r_bc * r_bc - 2.0 * r_ab * r_bc * math.cos(math.radians(118.0)))
            a_i_l.append(k)
            a_j_l.append(k + 2)
            a_rmin_l.append(r_min_13)
            excl.add((k, k + 2))

    b_i = np.asarray(b_i_l, dtype=np.int64)
    b_j = np.asarray(b_j_l, dtype=np.int64)
    b_r0 = np.asarray(b_r0_l, dtype=np.float64)
    a_i = np.asarray(a_i_l, dtype=np.int64)
    a_j = np.asarray(a_j_l, dtype=np.int64)
    a_rmin = np.asarray(a_rmin_l, dtype=np.float64)

    x_cur = pos0.copy()
    opt_used = "numpy_lbfgs"
    max_sig = float(sigmas.max())
    wall_pad = 0.35 * sigmas
    wall_bounds = _build_wall_bounds(n, walls)

    for scale, n_sub, sub_iters in ((0.72, 2, 40), (1.00, 3, 45)):
        cutoff = max_sig * scale + 2.5
        for _sub in range(n_sub):
            pi, pj = _find_pairs_within(x_cur, L, pbc, cutoff, use_scipy=use_scipy)
            if len(pi) > 0:
                keep = np.array([(int(i), int(j)) not in excl for i, j in zip(pi.tolist(), pj.tolist())], dtype=bool)
                pi = pi[keep]
                pj = pj[keep]
            sig_ij = 0.5 * (sigmas[pi] + sigmas[pj]) * scale if len(pi) > 0 else np.zeros(0, dtype=np.float64)
            eg_fn = _make_cg_energy_grad(
                n, b_i, b_j, b_r0, a_i, a_j, a_rmin, pi, pj, sig_ij, L, pbc, walls, wall_pad, kw=250.0
            )
            x_flat, opt_used = _minimize_lbfgs(
                eg_fn, x_cur.ravel(), maxiter=sub_iters, use_scipy=use_scipy, bounds=wall_bounds
            )
            x_next = x_flat.reshape(n, 3)
            max_disp = float(np.linalg.norm(x_next - x_cur, axis=1).max())
            x_cur = x_next
            if max_disp < 0.05:
                break

    return x_cur, opt_used


# ---- Stage 2: All-Atom Backmapping onto Relaxed CG Chains ----


def _rotor_dirs(va: np.ndarray, phi: float) -> list[np.ndarray]:
    """Three tetrahedral substituent directions around incoming bond direction ``va``."""
    e1, e2 = _ortho_basis(va)
    cos_t = math.cos(_TET_RAD)
    sin_t = math.sin(_TET_RAD)
    return [
        cos_t * va + sin_t * (math.cos(phi + j * 2.0 * math.pi / 3.0) * e1 + math.sin(phi + j * 2.0 * math.pi / 3.0) * e2)
        for j in range(3)
    ]


def _bisector_dirs(va: np.ndarray, vb: np.ndarray, sign: float) -> tuple[np.ndarray, np.ndarray]:
    """Two tetrahedral substituent directions given unit vectors ``va, vb`` toward backbone neighbors."""
    s = va + vb
    if float(np.linalg.norm(s)) < 1e-6:
        e1, e2 = _ortho_basis(va)
        return e1, e2
    u = -_unit(s)
    c = np.cross(va, vb)
    n = _ortho_basis(u)[0] if float(np.linalg.norm(c)) < 1e-6 else _unit(c)
    ca, sa = math.cos(_TET_HALF_RAD), math.sin(_TET_HALF_RAD)
    return _unit(ca * u + sign * sa * n), _unit(ca * u - sign * sa * n)


def _mic_vec3(
    dx: float,
    dy: float,
    dz: float,
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
) -> tuple[float, float, float]:
    if pbc[0]:
        lx = float(L[0])
        dx -= round(dx / lx) * lx
    if pbc[1]:
        ly = float(L[1])
        dy -= round(dy / ly) * ly
    if pbc[2]:
        lz = float(L[2])
        dz -= round(dz / lz) * lz
    return dx, dy, dz


def _segment_pierces_ring(
    p0: np.ndarray,
    p1: np.ndarray,
    rel_ring: np.ndarray,
    ring_c: np.ndarray,
    r_bound_sq: float,
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
) -> bool:
    """Return True if periodic segment ``p0 -> p1`` crosses the 6-triangle fan disk of a 6-membered ring."""
    ax, ay, az = _mic_vec3(
        float(p0[0] - ring_c[0]),
        float(p0[1] - ring_c[1]),
        float(p0[2] - ring_c[2]),
        L,
        pbc,
    )
    sx, sy, sz = _mic_vec3(
        float(p1[0] - p0[0]),
        float(p1[1] - p0[1]),
        float(p1[2] - p0[2]),
        L,
        pbc,
    )
    s2 = sx * sx + sy * sy + sz * sz
    if s2 < 1e-12:
        return False
    tc = -(ax * sx + ay * sy + az * sz) / s2
    if tc < 0.0:
        tc = 0.0
    elif tc > 1.0:
        tc = 1.0
    px, py, pz = ax + tc * sx, ay + tc * sy, az + tc * sz
    if px * px + py * py + pz * pz > r_bound_sq:
        return False

    # Möller-Trumbore intersection against the 6 fan triangles (0, rel_ring[k], rel_ring[(k+1)%6])
    for k in range(6):
        v1 = rel_ring[k]
        v2 = rel_ring[(k + 1) % 6]
        e1x, e1y, e1z = float(v1[0]), float(v1[1]), float(v1[2])
        e2x, e2y, e2z = float(v2[0]), float(v2[1]), float(v2[2])
        hx = sy * e2z - sz * e2y
        hy = sz * e2x - sx * e2z
        hz = sx * e2y - sy * e2x
        det = e1x * hx + e1y * hy + e1z * hz
        if -1e-10 < det < 1e-10:
            continue
        inv_det = 1.0 / det
        u = inv_det * (ax * hx + ay * hy + az * hz)
        if u < -1e-4 or u > 1.0 + 1e-4:
            continue
        qx = ay * e1z - az * e1y
        qy = az * e1x - ax * e1z
        qz = ax * e1y - ay * e1x
        v = inv_det * (sx * qx + sy * qy + sz * qz)
        if v < -1e-4 or (u + v) > 1.0 + 1e-4:
            continue
        t = inv_det * (e2x * qx + e2y * qy + e2z * qz)
        if -1e-4 <= t <= 1.0 + 1e-4:
            return True
    return False


def _grid_cell_key(
    pt: np.ndarray,
    cs: np.ndarray,
    nc: np.ndarray,
    pbc: tuple[bool, bool, bool],
) -> tuple[int, int, int]:
    out_k = [0, 0, 0]
    for ax in range(3):
        v = math.floor(float(pt[ax]) / float(cs[ax]))
        n_ax = int(nc[ax])
        out_k[ax] = (v % n_ax) if pbc[ax] else max(0, min(n_ax - 1, v))
    return (out_k[0], out_k[1], out_k[2])


def _grid_neighbor_cells(
    centers: set[tuple[int, int, int]],
    nc: np.ndarray,
    pbc: tuple[bool, bool, bool],
) -> set[tuple[int, int, int]]:
    cells: set[tuple[int, int, int]] = set()
    nc0, nc1, nc2 = int(nc[0]), int(nc[1]), int(nc[2])
    p0, p1, p2 = pbc
    for c0, c1, c2 in centers:
        for dx in (-1, 0, 1):
            nx = (c0 + dx) % nc0 if p0 else (c0 + dx)
            if not (0 <= nx < nc0):
                continue
            for dy in (-1, 0, 1):
                ny = (c1 + dy) % nc1 if p1 else (c1 + dy)
                if not (0 <= ny < nc1):
                    continue
                for dz in (-1, 0, 1):
                    nz = (c2 + dz) % nc2 if p2 else (c2 + dz)
                    if 0 <= nz < nc2:
                        cells.add((nx, ny, nz))
    return cells


class _AAAssembly:
    """Mutable all-atom graph collecting coordinates, covalent bonds, angle/ring springs, and mol metadata."""

    def __init__(
        self,
        L: np.ndarray,
        pbc: tuple[bool, bool, bool],
        walls: tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None] = (
            None,
            None,
            None,
        ),
    ) -> None:
        self.L = L
        self.pbc = pbc
        self.walls = walls
        self.symbols: list[str] = []
        self.positions: list[np.ndarray] = []
        self.mol_ids: list[int] = []
        self.mol_types: list[int] = []
        self.adj: list[list[int]] = []
        self.bonds: list[tuple[int, int, float]] = []
        self.extra_springs: list[tuple[int, int, float]] = []  # 1-4 ring/chair cross-springs
        self.ring_indices: list[tuple[int, int, int, int, int, int]] = []
        self.planar_quads: list[tuple[int, int, int, int]] = []  # improper volume V=0 planarity quads

        # Global O(1) periodic spatial hash grids for clash-free & ring-piercing-free Stage-2 placement
        self._cell_w = 3.8
        self._nc = np.maximum(np.floor(L / self._cell_w).astype(int), 1)
        self._cs = L / self._nc
        self._ring_cell_w = 5.5  # >= max(d_cc=5.5, stem+ring reach=4.38 A) so +-1 cell never misses a piercing
        self._ring_nc = np.maximum(np.floor(L / self._ring_cell_w).astype(int), 1)
        self._ring_cs = L / self._ring_nc
        self._atom_grid: dict[tuple[int, int, int], list[int]] = {}
        self._ring_grid: dict[tuple[int, int, int], list[int]] = {}
        self._ring_geom: list[tuple[np.ndarray, np.ndarray, float]] = []  # (center, rel_ring_6x3, r_bound_sq)

    def add_atom(self, sym: str, pos: np.ndarray, mol_id: int, mol_type: int, parent: int | None = None, r0: float | None = None) -> int:
        idx = len(self.symbols)
        p_arr = np.asarray(pos, dtype=np.float64).copy()
        self.symbols.append(sym)
        self.positions.append(p_arr)
        self.mol_ids.append(mol_id)
        self.mol_types.append(mol_type)
        self.adj.append([])
        self._atom_grid.setdefault(_grid_cell_key(p_arr, self._cs, self._nc, self.pbc), []).append(idx)
        if parent is not None:
            self.add_bond(parent, idx, r0 if r0 is not None else _R_CC)
        return idx

    def add_bond(self, a: int, b: int, r0: float) -> None:
        if b not in self.adj[a]:
            self.adj[a].append(b)
            self.adj[b].append(a)
            lo, hi = (a, b) if a < b else (b, a)
            self.bonds.append((lo, hi, float(r0)))

    def _register_ring(self, ring_ids: tuple[int, int, int, int, int, int], ring_pts: np.ndarray) -> None:
        r_idx = len(self.ring_indices)
        self.ring_indices.append(ring_ids)
        rc = ring_pts.mean(axis=0)
        rel = ring_pts - rc[None, :]
        r_max = float(np.linalg.norm(rel, axis=1).max())
        self._ring_geom.append((rc, rel, (r_max + 0.35) ** 2))
        self._ring_grid.setdefault(_grid_cell_key(rc, self._ring_cs, self._ring_nc, self.pbc), []).append(r_idx)

    def _nearby_atom_indices(self, pts: np.ndarray, ignore: set[int]) -> list[int]:
        base_cells = {_grid_cell_key(pt, self._cs, self._nc, self.pbc) for pt in pts}
        nb_cells = _grid_neighbor_cells(base_cells, self._nc, self.pbc)
        out: list[int] = []
        for ck in nb_cells:
            bucket = self._atom_grid.get(ck)
            if bucket:
                for idx in bucket:
                    if idx not in ignore:
                        out.append(idx)
        return out

    def _local_clearance(self, cand_pts: np.ndarray, ignore: set[int]) -> float:
        if len(self.positions) <= len(ignore):
            return self._cell_w
        keep_idx = self._nearby_atom_indices(cand_pts, ignore)
        if not keep_idx:
            return self._cell_w
        ref = np.array([self.positions[i] for i in keep_idx], dtype=np.float64)
        diff = _mic_ortho(ref[:, None, :] - cand_pts[None, :, :], self.L, self.pbc)
        return min(self._cell_w, math.sqrt(float(np.einsum("ijk,ijk->ij", diff, diff).min())))

    def _wall_overshoot(self, cand_pts: np.ndarray) -> float:
        pen = 0.0
        for ax, w in enumerate(self.walls):
            if w is None:
                continue
            lo_over = float(np.maximum(0.0, (w[0] + 0.25) - cand_pts[:, ax]).max())
            hi_over = float(np.maximum(0.0, cand_pts[:, ax] - (w[1] - 0.25)).max())
            pen += lo_over + hi_over
        return pen

    def _check_ring_candidate(
        self,
        cand_pts: np.ndarray,
        parent: int,
        t_bonds: tuple[tuple[int, int, float], ...],
    ) -> tuple[bool, float]:
        """Return ``(is_pierced, min_ring_center_dist)`` for a candidate 6-ring substituent."""
        ring_pts = cand_pts[:6]
        rc = ring_pts.mean(axis=0)
        rel = ring_pts - rc[None, :]
        r_max = float(np.linalg.norm(rel, axis=1).max())
        r_bound_sq = (r_max + 0.35) ** 2
        p_pos = self.positions[parent]

        # 1. Check candidate bonds (stem + ring C-C + ring C-H) against nearby existing 6-rings
        min_cc = 10.0
        if self._ring_geom:
            cand_segs: list[tuple[np.ndarray, np.ndarray]] = [(p_pos, cand_pts[0])]
            for a_loc, b_loc, _ in t_bonds:
                cand_segs.append((cand_pts[a_loc], cand_pts[b_loc]))
            nb_ring_cells = _grid_neighbor_cells(
                {_grid_cell_key(rc, self._ring_cs, self._ring_nc, self.pbc)}, self._ring_nc, self.pbc
            )
            for ck in nb_ring_cells:
                for r_idx in self._ring_grid.get(ck, ()):
                    ex_c, ex_rel, ex_rb2 = self._ring_geom[r_idx]
                    dx, dy, dz = _mic_vec3(
                        float(rc[0] - ex_c[0]),
                        float(rc[1] - ex_c[1]),
                        float(rc[2] - ex_c[2]),
                        self.L,
                        self.pbc,
                    )
                    d_cc = math.sqrt(dx * dx + dy * dy + dz * dz)
                    if d_cc < min_cc:
                        min_cc = d_cc
                    if d_cc > self._ring_cell_w:
                        continue
                    for seg_a, seg_b in cand_segs:
                        if _segment_pierces_ring(seg_a, seg_b, ex_rel, ex_c, ex_rb2, self.L, self.pbc):
                            return True, min_cc

        # 2. Check nearby existing covalent bonds against the candidate's new 6-ring disk
        near_atoms = self._nearby_atom_indices(ring_pts, set())
        seen_bonds: set[tuple[int, int]] = set()
        for a in near_atoms:
            for b in self.adj[a]:
                bk = (a, b) if a < b else (b, a)
                if bk in seen_bonds:
                    continue
                seen_bonds.add(bk)
                if _segment_pierces_ring(self.positions[a], self.positions[b], rel, rc, r_bound_sq, self.L, self.pbc):
                    return True, min_cc

        return False, min_cc

    def _segments_pierce_existing_rings(self, segs: list[tuple[np.ndarray, np.ndarray]], center_pt: np.ndarray) -> bool:
        if not self._ring_geom:
            return False
        nb_ring_cells = _grid_neighbor_cells(
            {_grid_cell_key(center_pt, self._ring_cs, self._ring_nc, self.pbc)}, self._ring_nc, self.pbc
        )
        for ck in nb_ring_cells:
            for r_idx in self._ring_grid.get(ck, ()):
                ex_c, ex_rel, ex_rb2 = self._ring_geom[r_idx]
                for seg_a, seg_b in segs:
                    if _segment_pierces_ring(seg_a, seg_b, ex_rel, ex_c, ex_rb2, self.L, self.pbc):
                        return True
        return False

    def attach_substituent(
        self,
        parent: int,
        direction: np.ndarray,
        kind: str,
        mol_id: int,
        mol_type: int,
        rng: np.random.Generator,
        *,
        chiral_guard: tuple[np.ndarray, np.ndarray, float] | None = None,
    ) -> None:
        u = _unit(direction)
        p_pos = self.positions[parent]
        p_sym = self.symbols[parent]
        if kind == "H":
            r0 = _R_OH if p_sym == "O" else _R_CH_SP3
            self.add_atom("H", p_pos + r0 * u, mol_id, mol_type, parent=parent, r0=r0)
            return
        if kind == "F":
            self.add_atom("F", p_pos + _R_CF * u, mol_id, mol_type, parent=parent, r0=_R_CF)
            return
        if kind == "CH3":
            c_idx = self.add_atom("C", p_pos + _R_CC * u, mol_id, mol_type, parent=parent, r0=_R_CC)
            va = -u
            best_phi = 0.0
            best_score = -1e18
            off = float(rng.uniform(0.0, 2.0 * math.pi / 3.0))
            ignore = {parent, c_idx}
            c_pos = self.positions[c_idx]
            for j in range(12):
                phi = off + j * (2.0 * math.pi / 3.0) / 12.0
                h_pts = np.array([c_pos + _R_CH_SP3 * d for d in _rotor_dirs(va, phi)], dtype=np.float64)
                d_min = self._local_clearance(h_pts, ignore)
                pierced = self._segments_pierce_existing_rings([(c_pos, h_pt) for h_pt in h_pts], c_pos)
                score = d_min - (100.0 if pierced else 0.0) - 0.3 * self._wall_overshoot(h_pts)
                if score > best_score:
                    best_score = score
                    best_phi = phi
            for d in _rotor_dirs(va, best_phi):
                self.add_atom("H", c_pos + _R_CH_SP3 * d, mol_id, mol_type, parent=c_idx, r0=_R_CH_SP3)
            return

        if kind in ("Ph", "Cy", "COOH"):
            if kind == "Ph":
                t_coords, t_syms, t_bonds, t_extra = _PHENYL_TEMPLATE
                r_attach = _R_CC_SP3_AROM
            elif kind == "Cy":
                t_coords, t_syms, t_bonds, t_extra = _CYCLOHEXYL_TEMPLATE
                r_attach = _R_CC
            else:
                t_coords, t_syms, t_bonds, t_extra = _CARBOXYL_TEMPLATE
                r_attach = _R_CC_CARB
            is_ring = kind in ("Ph", "Cy")
            ignore = {parent}
            best_pts: np.ndarray | None = None
            best_score = -1e18
            best_pierced = True
            best_d = -1.0

            def _eval_dir(u_cand: np.ndarray, n_phi: int, tilt_rad: float) -> None:
                nonlocal best_pts, best_score, best_pierced, best_d
                e1, e2 = _ortho_basis(u_cand)
                anchor = p_pos + r_attach * u_cand
                off = float(rng.uniform(0.0, 2.0 * math.pi / n_phi))
                for j in range(n_phi):
                    phi = off + j * (2.0 * math.pi / n_phi)
                    y_ax = math.cos(phi) * e1 + math.sin(phi) * e2
                    z_ax = -math.sin(phi) * e1 + math.cos(phi) * e2
                    rot = np.column_stack([u_cand, y_ax, z_ax])
                    pts = anchor[None, :] + t_coords @ rot.T
                    d_min = self._local_clearance(pts, ignore)
                    wall_pen = self._wall_overshoot(pts)
                    if is_ring:
                        pierced, min_cc = self._check_ring_candidate(pts, parent, t_bonds)
                        cc_pen = max(0.0, 3.0 - min_cc) * 0.6
                    else:
                        segs = [(p_pos, pts[0])] + [(pts[a], pts[b]) for a, b, _ in t_bonds]
                        pierced = self._segments_pierce_existing_rings(segs, pts.mean(axis=0))
                        cc_pen = 0.0
                    score = (-1000.0 if pierced else 0.0) + d_min - cc_pen - 0.5 * wall_pen - 0.15 * tilt_rad
                    if score > best_score:
                        best_score = score
                        best_pts = pts
                        best_pierced = pierced
                        best_d = d_min

            # Pass 1: 24 azimuthal spins around the ideal tetrahedral direction u
            _eval_dir(u, 24, 0.0)

            # Pass 2 (only on tight / pierced sites): chirality-preserving cone tilts around u
            if best_pierced or best_d < 1.25 or (best_pts is not None and self._wall_overshoot(best_pts) > 0.4):
                e1_u, e2_u = _ortho_basis(u)
                chiral_cross = np.cross(chiral_guard[0], chiral_guard[1]) if chiral_guard is not None else None
                chiral_sgn = chiral_guard[2] if chiral_guard is not None else 0.0
                for tilt_deg in (18.0, 34.0):
                    t_rad = math.radians(tilt_deg)
                    ct, st = math.cos(t_rad), math.sin(t_rad)
                    for az_i in range(8):
                        az = az_i * (2.0 * math.pi / 8.0)
                        u_cand = _unit(ct * u + st * (math.cos(az) * e1_u + math.sin(az) * e2_u))
                        if chiral_cross is not None and float(np.dot(chiral_cross, u_cand)) * chiral_sgn <= 0.15:
                            continue
                        _eval_dir(u_cand, 6, t_rad)

            assert best_pts is not None
            ids: list[int] = []
            for loc_i, (s_el, pt) in enumerate(zip(t_syms, best_pts)):
                gi = self.add_atom(
                    s_el,
                    pt,
                    mol_id,
                    mol_type,
                    parent=parent if loc_i == 0 else None,
                    r0=r_attach if loc_i == 0 else None,
                )
                ids.append(gi)
            for a_loc, b_loc, r0 in t_bonds:
                self.add_bond(ids[a_loc], ids[b_loc], r0)
            for a_loc, b_loc, r0 in t_extra:
                self.extra_springs.append((ids[a_loc], ids[b_loc], r0))
            if is_ring:
                self._register_ring((ids[0], ids[1], ids[2], ids[3], ids[4], ids[5]), best_pts[:6])
            if kind == "Ph":
                # First-order improper planarity quads (V = 0): 6 ring C + 5 aromatic H + C_ipso parent
                for k in range(6):
                    self.planar_quads.append((ids[k], ids[(k - 1) % 6], ids[(k + 1) % 6], ids[(k + 3) % 6]))
                for k in range(1, 6):
                    self.planar_quads.append((ids[k], ids[(k - 1) % 6], ids[(k + 1) % 6], ids[5 + k]))
                self.planar_quads.append((ids[0], ids[1], ids[5], parent))
            elif kind == "COOH":
                self.planar_quads.append((ids[0], ids[1], ids[2], parent))
                self.planar_quads.append((ids[2], ids[0], ids[1], ids[3]))
            return
        raise ValueError(f"Unknown substituent kind {kind!r}")

    def reorder_by_mol_id(self) -> None:
        """Stable-sort atoms by ``mol_id`` so each chain stays contiguous with backbone atoms first."""
        n = len(self.symbols)
        if n <= 1:
            return
        order = sorted(range(n), key=lambda i: (self.mol_ids[i], i))
        if order == list(range(n)):
            return
        inv = [0] * n
        for new_i, old_i in enumerate(order):
            inv[old_i] = new_i
        self.symbols = [self.symbols[i] for i in order]
        self.positions = [self.positions[i] for i in order]
        self.mol_ids = [self.mol_ids[i] for i in order]
        self.mol_types = [self.mol_types[i] for i in order]
        self.adj = [[inv[nb] for nb in self.adj[i]] for i in order]
        self.bonds = [(min(inv[a], inv[b]), max(inv[a], inv[b]), r0) for a, b, r0 in self.bonds]
        self.extra_springs = [(min(inv[a], inv[b]), max(inv[a], inv[b]), r0) for a, b, r0 in self.extra_springs]
        self.ring_indices = [
            (inv[r[0]], inv[r[1]], inv[r[2]], inv[r[3]], inv[r[4]], inv[r[5]]) for r in self.ring_indices
        ]
        self.planar_quads = [(inv[a], inv[b], inv[c], inv[d]) for a, b, c, d in self.planar_quads]
        # Clear Stage-2 spatial hashes so pre-reorder indices cannot be misread after finalization
        self._atom_grid.clear()
        self._ring_grid.clear()


def _backmap_chains_to_aa(
    cg_pos: np.ndarray,
    chain_monomers: list[list[str]],
    chain_ranges: list[tuple[int, int]],
    chain_meta: list[tuple[int, int, str, str]],  # (mol_id, mol_type, tacticity, end_cap)
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
    walls: tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None],
    rng: np.random.Generator,
) -> _AAAssembly:
    """Reconstruct exact all-atom backbones first, then place bulky rings & caps with global clash/piercing avoidance."""
    asm = _AAAssembly(L, pbc, walls)
    pending_subs: list[tuple[int, int, np.ndarray, str, int, int, tuple[np.ndarray, np.ndarray, float] | None]] = []
    # Priority: 0=bulky rings (Ph/Cy), 1=medium groups (CH3/COOH), 2=small caps (H/F)
    kind_prio = {"Ph": 0, "Cy": 0, "COOH": 1, "CH3": 1, "H": 2, "F": 2}

    # Pass 1: Place ALL chains' backbone atoms first so no ring can ever straddle another chain's backbone
    chain_backbones: list[tuple[list[int], list[tuple[str, ...]], list[float], list[str], int, int, str]] = []
    for ch, (s0, s1), (mol_id, mol_type, tacticity, end_cap) in zip(chain_monomers, chain_ranges, chain_meta):
        beads = cg_pos[s0:s1]
        m_len = len(ch)
        bb_ids: list[int] = []
        bb_subs: list[tuple[str, ...]] = []
        bb_signs: list[float] = []

        # Parallel-transported local normal frame along the CG chain
        prev_t: np.ndarray | None = None
        prev_n: np.ndarray | None = None
        chiral_count = 0

        for m in range(m_len):
            spec = MONOMER_SPECS[ch[m]]
            if m_len == 1:
                t_vec = _unit(rng.normal(size=3))
            elif m == 0:
                t_vec = _unit(beads[1] - beads[0])
            elif m == m_len - 1:
                t_vec = _unit(beads[-1] - beads[-2])
            else:
                v = beads[m + 1] - beads[m - 1]
                t_vec = _unit(v) if float(np.linalg.norm(v)) > 1e-6 else _unit(beads[m + 1] - beads[m])

            if prev_n is None or prev_t is None:
                n_vec, _ = _ortho_basis(t_vec)
                phi0 = float(rng.uniform(0.0, 2.0 * math.pi))
                e1, e2 = _ortho_basis(t_vec)
                n_vec = math.cos(phi0) * e1 + math.sin(phi0) * e2
            else:
                # Parallel transport prev_n orthogonal to new t_vec + slight random twist to stagger side groups
                proj = prev_n - float(np.dot(prev_n, t_vec)) * t_vec
                n_base = _ortho_basis(t_vec)[0] if float(np.linalg.norm(proj)) < 1e-6 else _unit(proj)
                b_base = _unit(np.cross(t_vec, n_base))
                twist = float(rng.uniform(-0.35, 0.35))
                n_vec = math.cos(twist) * n_base + math.sin(twist) * b_base
            prev_t, prev_n = t_vec, n_vec

            b_step = spec.cg_step_a
            n_bb = len(spec.backbone_elements)
            if n_bb == 2:
                r_bb = spec.backbone_bonds[0]
                half_dx = 0.25 * b_step
                h_amp = 0.5 * math.sqrt(max(r_bb * r_bb - (0.5 * b_step) ** 2, 0.16))
                pts_m = [
                    beads[m] - half_dx * t_vec - h_amp * n_vec,
                    beads[m] + half_dx * t_vec + h_amp * n_vec,
                ]
            else:
                # 3-atom PEO repeat (-CH2-CH2-O-) in planar trans-zigzag centered at bead
                r_cc = spec.backbone_bonds[0]
                r_co = spec.backbone_bonds[1]
                dx = b_step / 3.0
                h_amp = 0.45 * math.sqrt(max(r_cc * r_cc - dx * dx, 0.16))
                pts_m = [
                    beads[m] - dx * t_vec - h_amp * n_vec,
                    beads[m] + h_amp * n_vec,
                    beads[m] + dx * t_vec - 0.85 * h_amp * n_vec,
                ]
                _ = r_co

            for loc_k, (el, pt, subs) in enumerate(zip(spec.backbone_elements, pts_m, spec.substituents)):
                parent = bb_ids[-1] if bb_ids else None
                if parent is None:
                    r_link = None
                elif loc_k == 0:
                    r_link = MONOMER_SPECS[ch[m - 1]].backbone_bonds[-1]
                else:
                    r_link = spec.backbone_bonds[loc_k - 1]
                gi = asm.add_atom(el, pt, mol_id, mol_type, parent=parent, r0=r_link)
                bb_ids.append(gi)
                bb_subs.append(subs)
                if spec.chiral_site == loc_k:
                    if tacticity == "isotactic":
                        sgn = 1.0
                    elif tacticity == "syndiotactic":
                        sgn = 1.0 if (chiral_count % 2 == 0) else -1.0
                    else:
                        sgn = 1.0 if rng.random() < 0.5 else -1.0
                    chiral_count += 1
                else:
                    sgn = 1.0
                bb_signs.append(sgn)
        chain_backbones.append((bb_ids, bb_subs, bb_signs, ch, mol_id, mol_type, end_cap))

    # Collect substituent attachment tasks across all chains
    for bb_ids, bb_subs, bb_signs, ch, mol_id, mol_type, end_cap in chain_backbones:
        blocks_dummy = [(ch[0], 1), (ch[-1], 1)]
        cap_start, cap_end = _chain_end_caps(blocks_dummy, end_cap)
        n_bb_tot = len(bb_ids)
        for k in range(n_bb_tot):
            gi = bb_ids[k]
            subs = list(bb_subs[k])
            if n_bb_tot == 1:
                continue
            if k == 0:
                va = _unit(asm.positions[bb_ids[1]] - asm.positions[gi])
                all_subs = subs + [cap_start] if asm.symbols[gi] == "C" else [cap_start]
                dirs = _rotor_dirs(va, float(rng.uniform(0.0, 2.0 * math.pi)))
                for s_kind, d in zip(all_subs, dirs):
                    pending_subs.append((kind_prio.get(s_kind, 2), gi, d, s_kind, mol_id, mol_type, None))
            elif k == n_bb_tot - 1:
                va = _unit(asm.positions[bb_ids[k - 1]] - asm.positions[gi])
                if asm.symbols[gi] == "O":
                    e1, _ = _ortho_basis(va)
                    ang = math.radians(108.5)
                    d_oh = math.cos(ang) * va + math.sin(ang) * e1
                    pending_subs.append((2, gi, d_oh, "H", mol_id, mol_type, None))
                else:
                    all_subs = subs + [cap_end]
                    dirs = _rotor_dirs(va, float(rng.uniform(0.0, 2.0 * math.pi)))
                    for s_kind, d in zip(all_subs, dirs):
                        pending_subs.append((kind_prio.get(s_kind, 2), gi, d, s_kind, mol_id, mol_type, None))
            else:
                if not subs:
                    continue
                va = _unit(asm.positions[bb_ids[k - 1]] - asm.positions[gi])
                vb = _unit(asm.positions[bb_ids[k + 1]] - asm.positions[gi])
                d1, d2 = _bisector_dirs(va, vb, bb_signs[k])
                c_guard = (va, vb, bb_signs[k]) if subs[0] != subs[1] else None
                for s_idx, (s_kind, d) in enumerate(zip(subs, (d1, d2))):
                    pending_subs.append(
                        (kind_prio.get(s_kind, 2), gi, d, s_kind, mol_id, mol_type, c_guard if s_idx == 0 else None)
                    )

    # Pass 2: Place bulky rings first, then CH3/COOH, then H/F caps, then compact atom order per mol_id
    pending_subs.sort(key=lambda item: item[0])
    for _prio, gi, d, s_kind, mol_id, mol_type, c_guard in pending_subs:
        asm.attach_substituent(gi, d, s_kind, mol_id, mol_type, rng, chiral_guard=c_guard)
    asm.reorder_by_mol_id()
    return asm


# ---- Stage 3: Global All-Atom Bond + Angle + Soft-Steric Local Relaxation ----


def _ideal_angle_deg(center_sym: str, deg: int, s_a: str, s_b: str) -> float:
    """Ideal equilibrium 1-3 angle (degrees) for center atom and two bonded neighbors."""
    if center_sym == "O":
        return 108.5 if ("H" in (s_a, s_b)) else 112.0
    if center_sym == "C":
        if deg <= 3:
            # sp2 carbon (phenyl ring or carboxyl C)
            if "O" in (s_a, s_b):
                return 122.0 if (s_a == "O" and s_b == "O") else 118.5
            return 120.0
        if s_a != "H" and s_b != "H":
            return 112.0 if (s_a == "C" and s_b == "C") else 109.5
        if s_a == "H" and s_b == "H":
            return 107.5
        return 109.5
    return 109.5


def _build_topo_exclusions(n: int, adj: list[list[int]]) -> tuple[set[tuple[int, int]], set[tuple[int, int]]]:
    """Return ``(excl_12_13, pairs_14)`` as canonical ``(min, max)`` index tuples."""
    excl_12_13: set[tuple[int, int]] = set()
    pairs_14: set[tuple[int, int]] = set()
    for i in range(n):
        d1 = set(adj[i])
        d2: set[int] = set()
        for a in d1:
            if i < a:
                excl_12_13.add((i, a))
            for b in adj[a]:
                if b != i and b not in d1:
                    d2.add(b)
        for b in d2:
            if i < b:
                excl_12_13.add((i, b))
        for b in d2:
            for c in adj[b]:
                if c != i and c not in d1 and c not in d2 and i < c:
                    pairs_14.add((i, c))
    return excl_12_13, pairs_14


def _make_aa_energy_grad(
    n: int,
    bonds_arr: np.ndarray,
    r0_b: np.ndarray,
    ang_arr: np.ndarray,
    r0_a: np.ndarray,
    ring_arr: np.ndarray,
    r0_r: np.ndarray,
    planar_arr: np.ndarray,
    nb_i: np.ndarray,
    nb_j: np.ndarray,
    nb_thr: np.ndarray,
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
    walls: tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None],
    wall_inset: np.ndarray,
    *,
    kb: float,
    ka: float,
    k_ring: float,
    k_oop: float,
    k_rep: float,
    kw: float = 300.0,
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    def _eg(x_flat: np.ndarray) -> tuple[float, np.ndarray]:
        P = x_flat.reshape(n, 3)
        g = np.zeros_like(P)
        energy = 0.0

        if len(bonds_arr) > 0:
            d = P[bonds_arr[:, 0]] - P[bonds_arr[:, 1]]
            r = np.linalg.norm(d, axis=1) + 1e-12
            dr = r - r0_b
            energy += kb * float(np.dot(dr, dr))
            f = (2.0 * kb * dr / r)[:, None] * d
            np.add.at(g, bonds_arr[:, 0], f)
            np.add.at(g, bonds_arr[:, 1], -f)

        if len(ang_arr) > 0:
            d = P[ang_arr[:, 0]] - P[ang_arr[:, 1]]
            r = np.linalg.norm(d, axis=1) + 1e-12
            dr = r - r0_a
            energy += ka * float(np.dot(dr, dr))
            f = (2.0 * ka * dr / r)[:, None] * d
            np.add.at(g, ang_arr[:, 0], f)
            np.add.at(g, ang_arr[:, 1], -f)

        if len(ring_arr) > 0:
            d = P[ring_arr[:, 0]] - P[ring_arr[:, 1]]
            r = np.linalg.norm(d, axis=1) + 1e-12
            dr = r - r0_r
            energy += k_ring * float(np.dot(dr, dr))
            f = (2.0 * k_ring * dr / r)[:, None] * d
            np.add.at(g, ring_arr[:, 0], f)
            np.add.at(g, ring_arr[:, 1], -f)

        if len(planar_arr) > 0:
            i0, i1, i2, i3 = planar_arr[:, 0], planar_arr[:, 1], planar_arr[:, 2], planar_arr[:, 3]
            u = P[i1] - P[i0]
            v = P[i2] - P[i0]
            w = P[i3] - P[i0]
            uxv = np.cross(u, v)
            vol = np.einsum("ij,ij->i", uxv, w)
            energy += k_oop * float(np.dot(vol, vol))
            c = (2.0 * k_oop * vol)[:, None]
            g1 = c * np.cross(v, w)
            g2 = c * np.cross(w, u)
            g3 = c * uxv
            np.add.at(g, i1, g1)
            np.add.at(g, i2, g2)
            np.add.at(g, i3, g3)
            np.add.at(g, i0, -(g1 + g2 + g3))

        if len(nb_i) > 0:
            d = _mic_ortho(P[nb_i] - P[nb_j], L, pbc)
            r = np.linalg.norm(d, axis=1) + 1e-12
            pen = nb_thr - r
            m = pen > 0.0
            if np.any(m):
                energy += k_rep * float(np.dot(pen[m], pen[m]))
                f = (-2.0 * k_rep * pen[m] / r[m])[:, None] * d[m]
                np.add.at(g, nb_i[m], f)
                np.add.at(g, nb_j[m], -f)

        for ax in range(3):
            w = walls[ax]
            if w is None:
                continue
            inset = np.minimum(wall_inset, 0.15 * (w[1] - w[0]))
            lo_pen = (w[0] + inset) - P[:, ax]
            ml = lo_pen > 0.0
            if np.any(ml):
                energy += kw * float(np.dot(lo_pen[ml], lo_pen[ml]))
                g[ml, ax] -= 2.0 * kw * lo_pen[ml]
            hi_pen = P[:, ax] - (w[1] - inset)
            mh = hi_pen > 0.0
            if np.any(mh):
                energy += kw * float(np.dot(hi_pen[mh], hi_pen[mh]))
                g[mh, ax] += 2.0 * kw * hi_pen[mh]

        return energy, g.ravel()

    return _eg


def _relax_all_atom(
    asm: _AAAssembly,
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
    walls: tuple[tuple[float, float] | None, tuple[float, float] | None, tuple[float, float] | None],
    *,
    use_scipy: bool = True,
) -> tuple[np.ndarray, str]:
    """Multi-stage skin-refreshed L-BFGS bond/angle/ring/planarity + soft-steric push-off + hard wall bounds."""
    n = len(asm.symbols)
    X = np.vstack(asm.positions) if n > 0 else np.zeros((0, 3), dtype=np.float64)
    if n <= 1:
        return X, "scipy_lbfgsb" if use_scipy else "numpy_lbfgs"

    bonds_arr = np.array([(a, b) for a, b, _ in asm.bonds], dtype=np.int64).reshape(-1, 2)
    r0_b = np.array([r0 for _, _, r0 in asm.bonds], dtype=np.float64)
    bond_r_map: dict[tuple[int, int], float] = {(a, b): r0 for a, b, r0 in asm.bonds}

    ang_pairs: list[tuple[int, int]] = []
    ang_r0: list[float] = []
    seen_ang: set[tuple[int, int]] = set()
    for center, nbrs in enumerate(asm.adj):
        deg = len(nbrs)
        c_sym = asm.symbols[center]
        for u_i in range(deg):
            a = nbrs[u_i]
            r_ca = bond_r_map[(min(center, a), max(center, a))]
            for v_i in range(u_i + 1, deg):
                b = nbrs[v_i]
                key = (a, b) if a < b else (b, a)
                if key in seen_ang:
                    continue
                seen_ang.add(key)
                r_cb = bond_r_map[(min(center, b), max(center, b))]
                th = math.radians(_ideal_angle_deg(c_sym, deg, asm.symbols[a], asm.symbols[b]))
                r_13 = math.sqrt(max(r_ca * r_ca + r_cb * r_cb - 2.0 * r_ca * r_cb * math.cos(th), 0.25))
                ang_pairs.append(key)
                ang_r0.append(r_13)

    ring_pairs: list[tuple[int, int]] = []
    ring_r0: list[float] = []
    seen_ring: set[tuple[int, int]] = set()
    for a, b, r0 in asm.extra_springs:
        key = (a, b) if a < b else (b, a)
        if key not in seen_ang and key not in seen_ring:
            seen_ring.add(key)
            ring_pairs.append(key)
            ring_r0.append(r0)

    ang_arr = np.array(ang_pairs, dtype=np.int64).reshape(-1, 2) if ang_pairs else np.zeros((0, 2), dtype=np.int64)
    r0_a = np.array(ang_r0, dtype=np.float64)
    ring_arr = np.array(ring_pairs, dtype=np.int64).reshape(-1, 2) if ring_pairs else np.zeros((0, 2), dtype=np.int64)
    r0_r = np.array(ring_r0, dtype=np.float64)
    planar_arr = (
        np.array(asm.planar_quads, dtype=np.int64).reshape(-1, 4)
        if asm.planar_quads
        else np.zeros((0, 4), dtype=np.int64)
    )

    excl_12_13, pairs_14 = _build_topo_exclusions(n, asm.adj)
    is_h = np.array([s == "H" for s in asm.symbols], dtype=bool)
    is_f = np.array([s == "F" for s in asm.symbols], dtype=bool)

    opt_used = "numpy_lbfgs"
    wall_inset = np.where(is_h, 0.20, 0.35)
    wall_bounds = _build_wall_bounds(n, walls)

    def _build_nb_pairs(pos_cur: np.ndarray, cutoff_nb: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pi_raw, pj_raw = _find_pairs_within(pos_cur, L, pbc, cutoff_nb, use_scipy=use_scipy)
        nb_i_l: list[int] = []
        nb_j_l: list[int] = []
        nb_thr_l: list[float] = []
        for a, b in zip(pi_raw.tolist(), pj_raw.tolist()):
            pair = (a, b)
            if pair in excl_12_13:
                continue
            hi, hj = bool(is_h[a]), bool(is_h[b])
            if pair in pairs_14:
                if hi and hj:
                    thr = 1.72
                elif hi or hj:
                    thr = 1.88
                else:
                    thr = 2.38
            else:
                if hi and hj:
                    thr = 1.80
                elif hi or hj:
                    thr = 2.02
                elif bool(is_f[a]) or bool(is_f[b]):
                    thr = 2.55
                else:
                    thr = 2.52
            nb_i_l.append(a)
            nb_j_l.append(b)
            nb_thr_l.append(thr)
        return (
            np.asarray(nb_i_l, dtype=np.int64),
            np.asarray(nb_j_l, dtype=np.int64),
            np.asarray(nb_thr_l, dtype=np.float64),
        )

    def _run_subpass(
        pos_cur: np.ndarray,
        iters: int,
        kb: float,
        ka: float,
        k_ring: float,
        k_oop: float,
        k_rep: float,
        cutoff_nb: float,
    ) -> tuple[np.ndarray, float, str]:
        nb_i, nb_j, nb_thr = _build_nb_pairs(pos_cur, cutoff_nb)
        eg_fn = _make_aa_energy_grad(
            n,
            bonds_arr,
            r0_b,
            ang_arr,
            r0_a,
            ring_arr,
            r0_r,
            planar_arr,
            nb_i,
            nb_j,
            nb_thr,
            L,
            pbc,
            walls,
            wall_inset,
            kb=kb,
            ka=ka,
            k_ring=k_ring,
            k_oop=k_oop,
            k_rep=k_rep,
        )
        x_flat, used = _minimize_lbfgs(
            eg_fn, pos_cur.ravel(), maxiter=iters, use_scipy=use_scipy, bounds=wall_bounds
        )
        x_next = x_flat.reshape(n, 3)
        max_disp = float(np.linalg.norm(x_next - pos_cur, axis=1).max())
        return x_next, max_disp, used

    # Skin-refreshed sub-passes keep max displacement below Verlet skin so moving atoms never cross blindly
    stages = (
        (3, 45, 260.0, 36.0, 80.0, 90.0, 50.0, 4.2, 0.08),
        (4, 45, 260.0, 48.0, 110.0, 130.0, 100.0, 4.0, 0.05),
        (4, 45, 280.0, 52.0, 120.0, 160.0, 160.0, 3.8, 0.03),
    )
    for n_sub, sub_iters, kb, ka, k_ring, k_oop, k_rep, cutoff_nb, stop_disp in stages:
        for _sub in range(n_sub):
            X, max_disp, opt_used = _run_subpass(X, sub_iters, kb, ka, k_ring, k_oop, k_rep, cutoff_nb)
            if max_disp < stop_disp:
                break

    # Adaptive final clash-clearance guard for tightly compressed / wall-confined boxes
    for _extra in range(6):
        d_min_chk, min_hh_chk, min_hv_chk, max_berr_chk, _ = _compute_qa_metrics(
            X,
            asm.symbols,
            asm.adj,
            asm.bonds,
            (),
            L,
            pbc,
            use_scipy=use_scipy,
            excl_12_13=excl_12_13,
        )
        if (
            d_min_chk >= 0.92
            and (min_hh_chk is None or min_hh_chk >= 1.55)
            and (min_hv_chk is None or min_hv_chk >= 2.20)
            and max_berr_chk <= 0.10
        ):
            break
        kb_pol = 360.0 if max_berr_chk > 0.10 else 300.0
        X, max_disp, opt_used = _run_subpass(X, 50, kb_pol, 52.0, 130.0, 180.0, 220.0, 4.0)
        if max_disp < 0.015:
            break

    return X, opt_used


def _count_ring_piercings(
    pos: np.ndarray,
    bonds: Sequence[tuple[int, int, float]],
    ring_indices: Sequence[tuple[int, int, int, int, int, int]],
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
) -> int:
    """Count 6-membered rings pierced by any non-incident covalent bond under periodic MIC."""
    if not ring_indices or not bonds:
        return 0
    cell_w = 4.2
    nc = np.maximum(np.floor(L / cell_w).astype(int), 1)
    cs = L / nc

    bond_grid: dict[tuple[int, int, int], list[int]] = {}
    for b_idx, (a, b, _) in enumerate(bonds):
        mid = 0.5 * (pos[a] + pos[b])
        bond_grid.setdefault(_grid_cell_key(mid, cs, nc, pbc), []).append(b_idx)

    n_pierced = 0
    for r_ids in ring_indices:
        r_set = set(r_ids)
        r_pts = pos[np.asarray(r_ids, dtype=np.int64)]
        rc = r_pts.mean(axis=0)
        rel = r_pts - rc[None, :]
        r_bound_sq = (float(np.linalg.norm(rel, axis=1).max()) + 0.35) ** 2
        pierced_this = False
        for ck in _grid_neighbor_cells({_grid_cell_key(rc, cs, nc, pbc)}, nc, pbc):
            for b_idx in bond_grid.get(ck, ()):
                a, b, _ = bonds[b_idx]
                if a in r_set or b in r_set:
                    continue
                if _segment_pierces_ring(pos[a], pos[b], rel, rc, r_bound_sq, L, pbc):
                    pierced_this = True
                    break
            if pierced_this:
                break
        if pierced_this:
            n_pierced += 1
    return n_pierced


def _compute_qa_metrics(
    pos: np.ndarray,
    symbols: list[str],
    adj: list[list[int]],
    bonds: Sequence[tuple[int, int, float]],
    ring_indices: Sequence[tuple[int, int, int, int, int, int]],
    L: np.ndarray,
    pbc: tuple[bool, bool, bool],
    *,
    use_scipy: bool = True,
    excl_12_13: set[tuple[int, int]] | None = None,
) -> tuple[float, float | None, float | None, float, int]:
    """Compute ``(d_min_a, min_hh_a, min_heavy_nb_a, max_bond_err_a, n_ring_piercings)``."""
    n = len(symbols)
    if n <= 1:
        return float("inf"), None, None, 0.0, 0

    max_bond_err = 0.0
    if bonds:
        b_arr = np.array([(a, b) for a, b, _ in bonds], dtype=np.int64).reshape(-1, 2)
        r0_arr = np.array([r0 for _, _, r0 in bonds], dtype=np.float64)
        b_dists = np.linalg.norm(pos[b_arr[:, 0]] - pos[b_arr[:, 1]], axis=1)
        max_bond_err = float(np.max(np.abs(b_dists - r0_arr)))

    n_piercings = _count_ring_piercings(pos, bonds, ring_indices, L, pbc) if ring_indices else 0

    pi, pj = _find_pairs_within(pos, L, pbc, 2.8, use_scipy=use_scipy)
    if len(pi) == 0:
        return 2.8, None, None, max_bond_err, n_piercings
    diff = _mic_ortho(pos[pi] - pos[pj], L, pbc)
    dists = np.linalg.norm(diff, axis=1)
    d_min = float(dists.min())

    if excl_12_13 is None:
        excl_12_13, _ = _build_topo_exclusions(n, adj)
    is_h = np.array([s == "H" for s in symbols], dtype=bool)
    hh_mask = is_h[pi] & is_h[pj]
    min_hh: float | None = None
    if np.any(hh_mask):
        for a, b, dist in zip(pi[hh_mask].tolist(), pj[hh_mask].tolist(), dists[hh_mask].tolist()):
            if (a, b) not in excl_12_13:
                if min_hh is None or dist < min_hh:
                    min_hh = float(dist)

    hv_mask = (~is_h[pi]) & (~is_h[pj])
    min_heavy_nb: float | None = None
    if np.any(hv_mask):
        for a, b, dist in zip(pi[hv_mask].tolist(), pj[hv_mask].tolist(), dists[hv_mask].tolist()):
            if (a, b) not in excl_12_13:
                if min_heavy_nb is None or dist < min_heavy_nb:
                    min_heavy_nb = float(dist)

    return d_min, min_hh, min_heavy_nb, max_bond_err, n_piercings


# ---- Public Entrypoint ----


def _normalize_components(
    components: Sequence[PolymerComponent | tuple[str, int] | Mapping[str, Any]],
    *,
    default_tacticity: str,
    default_end_cap: str,
) -> list[tuple[tuple[tuple[str, int], ...], int, str, str]]:
    if not components:
        raise ValueError("Specify at least one polymer component.")
    out: list[tuple[tuple[tuple[str, int], ...], int, str, str]] = []
    for item in components:
        if isinstance(item, PolymerComponent):
            blocks = parse_chain_spec(item.chain)
            cnt = item.count
            tac = item.tacticity
            cap = item.end_cap
        elif isinstance(item, Mapping):
            raw_chain = item.get("chain") or item.get("spec") or item.get("blocks")
            if raw_chain is None:
                raise ValueError(f"Polymer component mapping requires 'chain', got {item!r}")
            blocks = parse_chain_spec(raw_chain)
            cnt = item.get("count", 1)
            tac = str(item.get("tacticity", default_tacticity))
            cap = str(item.get("end_cap", default_end_cap))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            blocks = parse_chain_spec(item[0])
            cnt = item[1]
            tac = default_tacticity
            cap = default_end_cap
        else:
            raise ValueError(f"Invalid polymer component: {item!r}")
        if isinstance(cnt, bool) or not isinstance(cnt, (int, np.integer)) or int(cnt) < 1:
            raise ValueError(f"Chain count must be an integer >= 1, got {cnt!r}")
        tac_norm = str(tac or "atactic").strip().lower()
        if tac_norm not in TACTICITIES:
            raise ValueError(f"tacticity must be one of {TACTICITIES}, got {tac!r}")
        cap_norm = str(cap or "auto").strip()
        if cap_norm.lower() not in ("auto", "h", "f"):
            raise ValueError(f"end_cap must be one of {END_CAP_MODES}, got {cap!r}")
        out.append((blocks, int(cnt), tac_norm, cap_norm))
    return out


def build_polymer_box(
    components: Sequence[PolymerComponent | tuple[str, int] | Mapping[str, Any]],
    *,
    box_size: tuple[float, float, float] | float | None = None,
    density_g_cm3: float | None = None,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    z_range: tuple[float, float] | None = None,
    tacticity: str = "atactic",
    end_cap: str = "auto",
    seed: int = 42,
    use_scipy: bool = True,
) -> PolymerBuildResult:
    """Build a dense amorphous homopolymer, block-copolymer, or blend melt/film/ribbon via CG -> AA backmapping.

    Parameters
    ----------
    components:
        One or more species as ``PolymerComponent``, ``("PS3-b-PIB20-b-PS3", 4)``, or
        ``{"chain": "PE20", "count": 8, "tacticity": "atactic"}``.
    box_size:
        Orthorhombic periodic cell ``(Lx, Ly, Lz)`` or cubic ``L`` in Å. Mutually exclusive with
        ``density_g_cm3``; if both are omitted, auto-sizes a cubic box at ``0.75 g/cm³``.
    density_g_cm3:
        Target mass density (g/cm³) for automatic cubic box sizing (typically ``0.5–0.95``).
    x_range, y_range, z_range:
        Optional Cartesian confinement windows ``(lo, hi)`` in Å for nanoribbons, droplets, or films.
    tacticity:
        Default tacticity for chiral vinyl monomers (``'atactic'``, ``'isotactic'``, ``'syndiotactic'``).
    end_cap:
        Terminal cap mode: ``'auto'`` (``F`` for PTFE carbons, ``H`` otherwise), ``'H'``, or ``'F'``.
    seed:
        Deterministic RNG seed.
    """
    resolved = _normalize_components(components, default_tacticity=tacticity, default_end_cap=end_cap)

    total_chains = sum(cnt for _, cnt, _, _ in resolved)
    if total_chains > MAX_CHAINS:
        raise ValueError(f"Requested {total_chains} chains exceeds limit of {MAX_CHAINS}.")

    total_atoms = 0
    total_mass_g_mol = 0.0
    for blocks, cnt, _tac, cap in resolved:
        el_counts, ch_mass = _chain_formula_and_mass(blocks, cap)
        total_atoms += sum(el_counts.values()) * cnt
        total_mass_g_mol += ch_mass * cnt
    if total_atoms > MAX_POLYMER_ATOMS:
        raise ValueError(
            f"Requested {total_atoms} polymer atoms exceeds the safety limit of {MAX_POLYMER_ATOMS}; reduce chain length or count."
        )

    if box_size is not None and density_g_cm3 is not None:
        raise ValueError("Specify either box_size or density_g_cm3, not both.")

    if box_size is not None:
        if isinstance(box_size, (bool, str, bytes)):
            raise ValueError(f"box_size must be a positive length or 3-tuple, got {box_size!r}")
        if isinstance(box_size, (int, float, np.number)):
            lx = ly = lz = float(box_size)
        else:
            try:
                raw_seq = list(box_size)
            except TypeError as exc:
                raise ValueError(f"box_size must be a float or 3 lengths, got {box_size!r}") from exc
            if len(raw_seq) != 3 or any(isinstance(v, (bool, str, bytes)) for v in raw_seq):
                raise ValueError(f"box_size must be a float or 3 lengths, got {box_size!r}")
            lx, ly, lz = (float(v) for v in raw_seq)
    else:
        if isinstance(density_g_cm3, bool):
            raise ValueError(f"density_g_cm3 must be a float in (0.05, 2.5] g/cm³, got {density_g_cm3!r}")
        rho_target = 0.75 if density_g_cm3 is None else float(density_g_cm3)
        if not math.isfinite(rho_target) or rho_target <= 0.05 or rho_target > 2.5:
            raise ValueError(f"density_g_cm3 must be in (0.05, 2.5] g/cm³, got {density_g_cm3!r}")
        vol_a3 = (total_mass_g_mol / AVOGADRO) / rho_target * 1e24
        side = max(8.0, float(vol_a3 ** (1.0 / 3.0)))
        lx = ly = lz = side

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    if not all(math.isfinite(v) and v >= 6.0 for v in (lx, ly, lz)):
        raise ValueError(f"Box dimensions must be finite and >= 6.0 Å, got ({lx}, {ly}, {lz})")

    xr = _parse_axis_range(x_range, "x_range", lo_bound=0.0, hi_bound=lx, min_span=4.0)
    yr = _parse_axis_range(y_range, "y_range", lo_bound=0.0, hi_bound=ly, min_span=4.0)
    zr = _parse_axis_range(z_range, "z_range", lo_bound=0.0, hi_bound=lz, min_span=4.0)
    walls = (xr, yr, zr)

    L = np.array([lx, ly, lz], dtype=np.float64)
    pbc = (True, True, True)
    rng = np.random.default_rng(int(seed))

    # Build ordered list of monomer sequences & metadata (longest chains first for better CG packing)
    expanded: list[tuple[list[str], int, str, str]] = []
    for sp_idx, (blocks, cnt, tac, cap) in enumerate(resolved, start=1):
        mon_seq = [mon for mon, n_rep in blocks for _ in range(n_rep)]
        for _ in range(cnt):
            expanded.append((mon_seq, sp_idx, tac, cap))
    expanded.sort(key=lambda item: len(item[0]), reverse=True)

    chain_monomers = [item[0] for item in expanded]
    chain_meta = [(mol_id, item[1], item[2], item[3]) for mol_id, item in enumerate(expanded, start=1)]

    # Stage 1: CG 1-bead-per-monomer packing & soft-core relaxation
    cg_init, cg_ranges = _grow_cg_chains(chain_monomers, L, pbc, walls, rng)
    cg_relaxed, _ = _relax_cg_beads(cg_init, chain_monomers, cg_ranges, L, pbc, walls, use_scipy=use_scipy)

    # Stage 2: Exact AA backmapping onto relaxed CG chains (global spatial hash + ring-piercing avoidance)
    asm = _backmap_chains_to_aa(cg_relaxed, chain_monomers, cg_ranges, chain_meta, L, pbc, walls, rng)

    # Stage 3: Global AA bond + angle + ring/planarity + soft-steric relaxation
    aa_pos, opt_used = _relax_all_atom(asm, L, pbc, walls, use_scipy=use_scipy)

    # Wrap each whole chain's COM into [0, L) along unconstrained periodic axes (keeps chains covalently intact!)
    mol_ids_arr = np.asarray(asm.mol_ids, dtype=np.int64)
    for mid in range(1, total_chains + 1):
        mask = mol_ids_arr == mid
        com = aa_pos[mask].mean(axis=0)
        shift = np.zeros(3, dtype=np.float64)
        for ax in range(3):
            if pbc[ax] and walls[ax] is None:
                shift[ax] = -math.floor(float(com[ax]) / float(L[ax])) * float(L[ax])
        if np.any(shift != 0.0):
            aa_pos[mask] += shift[None, :]

    d_min, min_hh, min_heavy_nb, max_bond_err, n_piercings = _compute_qa_metrics(
        aa_pos,
        asm.symbols,
        asm.adj,
        asm.bonds,
        asm.ring_indices,
        L,
        pbc,
        use_scipy=use_scipy,
    )

    eff_lx = (xr[1] - xr[0]) if xr is not None else lx
    eff_ly = (yr[1] - yr[0]) if yr is not None else ly
    eff_lz = (zr[1] - zr[0]) if zr is not None else lz
    eff_vol_a3 = eff_lx * eff_ly * eff_lz
    actual_density = float((total_mass_g_mol / AVOGADRO) / (eff_vol_a3 * 1e-24))

    warn_parts: list[str] = []
    if d_min < 0.85:
        warn_parts.append(f"Close interatomic contact d_min={d_min:.2f} Å (< 0.85 Å); reduce density or enlarge box")
    if min_hh is not None and min_hh < 1.50:
        warn_parts.append(f"Close non-geminal H...H contact {min_hh:.2f} Å (< 1.50 Å); consider lower density or quick relax")
    if min_heavy_nb is not None and min_heavy_nb < 2.15:
        warn_parts.append(
            f"Close non-bonded heavy-atom contact {min_heavy_nb:.2f} Å (< 2.15 Å); check for ring overlap or reduce density"
        )
    if max_bond_err > 0.12:
        warn_parts.append(
            f"Covalent bond deviation max|r-r0|={max_bond_err:.3f} Å (> 0.12 Å); inspect strain or lower density"
        )
    if n_piercings > 0:
        warn_parts.append(
            f"Detected {n_piercings} pierced 6-membered ring(s); regenerate with another seed or lower density"
        )
    warning = "; ".join(warn_parts) or None

    cell = np.diag(L)
    spec_desc = ", ".join(f"{cnt}×{_format_chain_spec(blocks)}" for blocks, cnt, _, _ in resolved)
    struct: dict[str, Any] = {
        "schema_version": 1,
        "symbols": list(asm.symbols),
        "positions": aa_pos.tolist(),
        "cell": cell.tolist(),
        "origin": [0.0, 0.0, 0.0],
        "pbc": [True, True, True],
        "has_cell": True,
        "uids": list(range(len(asm.symbols))),
        "image_shifts": [[0, 0, 0] for _ in range(len(asm.symbols))],
        "scalars": {
            "mol_id": list(asm.mol_ids),
            "mol_type": list(asm.mol_types),
        },
        "source": f"polymer_box({spec_desc})",
    }
    formula = compact_formula(asm.symbols)
    sub_parts = [
        f"{ax}=[{rng_v[0]:.1f}, {rng_v[1]:.1f}]"
        for ax, rng_v in (("x", xr), ("y", yr), ("z", zr))
        if rng_v is not None
    ]
    sub_txt = f" ({', '.join(sub_parts)} Å)" if sub_parts else ""
    summary = (
        f"Built polymer: {total_chains} chain(s) ({spec_desc}) · {len(asm.symbols)} atoms ({formula}) · "
        f"{lx:.2f}×{ly:.2f}×{lz:.2f} Å{sub_txt} · ρ={actual_density:.3f} g/cm³ · "
        f"d_min={d_min:.2f} Å [{opt_used}]"
    )
    return PolymerBuildResult(
        structure=struct,
        n_atoms=len(asm.symbols),
        n_chains=total_chains,
        formula=formula,
        cell_lengths=(lx, ly, lz),
        density_g_cm3=round(actual_density, 4),
        d_min_a=round(d_min, 4),
        min_hh_a=round(min_hh, 4) if min_hh is not None else None,
        optimizer=opt_used,
        summary=summary,
        warning=warning,
        min_heavy_nb_a=round(min_heavy_nb, 4) if min_heavy_nb is not None else None,
        max_bond_err_a=round(max_bond_err, 4),
        n_ring_piercings=int(n_piercings),
    )


__all__ = [
    "END_CAP_MODES",
    "MAX_CHAINS",
    "MAX_POLYMER_ATOMS",
    "MONOMER_SPECS",
    "MonomerSpec",
    "PolymerBuildResult",
    "PolymerComponent",
    "TACTICITIES",
    "build_polymer_box",
    "list_monomers",
    "parse_chain_spec",
]
