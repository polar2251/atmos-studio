"""Pure-Python element tables (Jmol CPK colors, covalent radii) and style resolvers.

Designed with zero external dependencies so it runs identically in both system
Python and Blender's embedded Python interpreter.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

try:
    from . import finishes as _finishes
except ImportError:
    # Blender runs ``scene_builder.py`` as a script and loads this file by path; load the sibling too.
    import importlib.util

    _finishes_path = Path(__file__).with_name("finishes.py").resolve()
    _finishes = sys.modules.get("_atmos_finishes")  # type: ignore[assignment]
    _cached_file = getattr(_finishes, "__file__", None) if _finishes is not None else None
    if _finishes is None or not _cached_file or Path(_cached_file).resolve() != _finishes_path:
        _fin_spec = importlib.util.spec_from_file_location("_atmos_finishes", str(_finishes_path))
        if _fin_spec is None or _fin_spec.loader is None:
            raise
        _finishes = importlib.util.module_from_spec(_fin_spec)
        sys.modules["_atmos_finishes"] = _finishes
        _fin_spec.loader.exec_module(_finishes)

VIEW_PRESETS: tuple[str, ...] = ("iso", "side-oblique", "a", "b", "c", "a*", "b*", "c*")

# Jmol CPK color palette (Z = 1..109; Hanson, J. Appl. Crystallogr. 2010, 43, 1250-1260)
JMOL_COLORS: dict[str, str] = {
    "H": "#FFFFFF", "He": "#D9FFFF", "Li": "#CC80FF", "Be": "#C2FF00",
    "B": "#FFB5B5", "C": "#909090", "N": "#3050F8", "O": "#FF0D0D",
    "F": "#90E050", "Ne": "#B3E3F5", "Na": "#AB5CF2", "Mg": "#8AFF00",
    "Al": "#BFA6A6", "Si": "#F0C8A0", "P": "#FF8000", "S": "#FFFF30",
    "Cl": "#1FF01F", "Ar": "#80D1E3", "K": "#8F40D4", "Ca": "#3DFF00",
    "Sc": "#E6E6E6", "Ti": "#BFC2C7", "V": "#A6A6AB", "Cr": "#8A99C7",
    "Mn": "#9C7AC7", "Fe": "#E06633", "Co": "#F090A0", "Ni": "#50D050",
    "Cu": "#C88033", "Zn": "#7D80B0", "Ga": "#C28F8F", "Ge": "#668F8F",
    "As": "#BD80E3", "Se": "#FFA100", "Br": "#A62929", "Kr": "#5CB8D1",
    "Rb": "#702EB0", "Sr": "#00FF00", "Y": "#94FFFF", "Zr": "#94E0E0",
    "Nb": "#73C2C9", "Mo": "#54B5B5", "Tc": "#3B9E9E", "Ru": "#248F8F",
    "Rh": "#0A7D8C", "Pd": "#006985", "Ag": "#C0C0C0", "Cd": "#FFD98F",
    "In": "#A67573", "Sn": "#668080", "Sb": "#9E63B5", "Te": "#D47A00",
    "I": "#940094", "Xe": "#429EB0", "Cs": "#57178F", "Ba": "#00C900",
    "La": "#70D4FF", "Ce": "#FFFFC7", "Pr": "#D9FFC7", "Nd": "#C7FFC7",
    "Pm": "#A3FFC7", "Sm": "#8FFFC7", "Eu": "#61FFC7", "Gd": "#45FFC7",
    "Tb": "#30FFC7", "Dy": "#1FFFC7", "Ho": "#00FF9C", "Er": "#00E675",
    "Tm": "#00D452", "Yb": "#00BF38", "Lu": "#00AB24", "Hf": "#4DC2FF",
    "Ta": "#4DA6FF", "W": "#2194D6", "Re": "#267DAB", "Os": "#266696",
    "Ir": "#175487", "Pt": "#D0D0E0", "Au": "#FFD123", "Hg": "#B8B8D0",
    "Tl": "#A6544D", "Pb": "#575961", "Bi": "#9E4FB5", "Po": "#AB5C00",
    "At": "#754F45", "Rn": "#428296", "Fr": "#420066", "Ra": "#007D00",
    "Ac": "#70ABFA", "Th": "#00BAFF", "Pa": "#00A1FF", "U": "#008FFF",
    "Np": "#0080FF", "Pu": "#006BFF", "Am": "#545CF2", "Cm": "#785CE3",
    "Bk": "#8A4FE3", "Cf": "#A136D4", "Es": "#B31FD4", "Fm": "#B31FBA",
    "Md": "#B30DA6", "No": "#BD0D87", "Lr": "#C70066", "Rf": "#CC0059",
    "Db": "#D1004F", "Sg": "#D90045", "Bh": "#E00038", "Hs": "#E6002E",
    "Mt": "#EB0026",
}

# Colorblind-safe & journal-muted element palettes (Okabe-Ito 2008 & Paul Tol Muted)
COLOR_PALETTES: dict[str, dict[str, str]] = {
    "okabe_ito": {
        "H": "#F5F5F5", "C": "#4A4E57", "N": "#0072B2", "O": "#D55E00",
        "S": "#F0E442", "P": "#E69F00", "F": "#56B4E9", "Cl": "#009E73",
        "Br": "#8C3B2B", "I": "#CC79A7", "Si": "#E6C79C", "Al": "#A6BDD7",
        "Pt": "#C9D0DC", "Pd": "#3B7A9E", "Au": "#E69F00", "Ag": "#D4DCE6",
        "Cu": "#D55E00", "Fe": "#B85A1B", "Co": "#0072B2", "Ni": "#009E73",
        "Mn": "#CC79A7", "Cr": "#56B4E9", "Ti": "#9CA3AF", "Zn": "#7D8FA3",
        "Li": "#CC79A7", "Na": "#9B72CF", "K": "#7E57C2", "Mg": "#009E73",
        "Ca": "#56B4E9", "Ru": "#26828E", "Rh": "#0072B2", "Ir": "#355C7D",
    },
    "tol_muted": {
        "H": "#F5F5F5", "C": "#44475A", "N": "#332288", "O": "#CC6677",
        "S": "#DDCC77", "P": "#999933", "F": "#88CCEE", "Cl": "#44AA99",
        "Br": "#882255", "I": "#AA4499", "Si": "#DECBA4", "Al": "#A3B8CC",
        "Pt": "#CBD2DF", "Pd": "#117733", "Au": "#DDCC77", "Ag": "#D5DBE3",
        "Cu": "#CC6677", "Fe": "#994F00", "Co": "#332288", "Ni": "#117733",
        "Mn": "#AA4499", "Cr": "#88CCEE", "Ti": "#94A3B8", "Zn": "#64748B",
        "Li": "#AA4499", "Na": "#882255", "K": "#661100", "Mg": "#44AA99",
        "Ca": "#88CCEE", "Ru": "#117733", "Rh": "#332288", "Ir": "#4B6A88",
    },
}

# Covalent radii in Angstroms (Z = 1..109; Cordero et al., Dalton Trans. 2008, 2832-2838)
COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39,
    "Mn": 1.39, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54,
    "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40,
    "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01,
    "Pm": 1.99, "Sm": 1.98, "Eu": 1.98, "Gd": 1.96, "Tb": 1.94, "Dy": 1.92,
    "Ho": 1.92, "Er": 1.89, "Tm": 1.90, "Yb": 1.87, "Lu": 1.87, "Hf": 1.75,
    "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36,
    "Au": 1.36, "Hg": 1.32, "Tl": 1.45, "Pb": 1.46, "Bi": 1.48, "Po": 1.40,
    "At": 1.50, "Rn": 1.50, "Fr": 2.60, "Ra": 2.21, "Ac": 2.15, "Th": 2.06,
    "Pa": 2.00, "U": 1.96, "Np": 1.90, "Pu": 1.87, "Am": 1.80, "Cm": 1.69,
    "Bk": 2.00, "Cf": 2.00, "Es": 2.00, "Fm": 2.00, "Md": 2.00, "No": 2.00,
    "Lr": 2.00, "Rf": 2.00, "Db": 2.00, "Sg": 2.00, "Bh": 2.00, "Hs": 2.00,
    "Mt": 2.00,
}

# Standard atomic weights in u (Da) (IUPAC 2021, Z = 1..118)
ATOMIC_MASSES: dict[str, float] = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011,
    "N": 14.007, "O": 15.999, "F": 18.998, "Ne": 20.180, "Na": 22.990, "Mg": 24.305,
    "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "Ar": 39.948,
    "K": 39.098, "Ca": 40.078, "Sc": 44.956, "Ti": 47.867, "V": 50.942, "Cr": 51.996,
    "Mn": 54.938, "Fe": 55.845, "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38,
    "Ga": 69.723, "Ge": 72.630, "As": 74.922, "Se": 78.971, "Br": 79.904, "Kr": 83.798,
    "Rb": 85.468, "Sr": 87.62, "Y": 88.906, "Zr": 91.224, "Nb": 92.906, "Mo": 95.95,
    "Tc": 98.0, "Ru": 101.07, "Rh": 102.91, "Pd": 106.42, "Ag": 107.87, "Cd": 112.41,
    "In": 114.82, "Sn": 118.71, "Sb": 121.76, "Te": 127.60, "I": 126.90, "Xe": 131.29,
    "Cs": 132.91, "Ba": 137.33, "La": 138.91, "Ce": 140.12, "Pr": 140.91, "Nd": 144.24,
    "Pm": 145.0, "Sm": 150.36, "Eu": 151.96, "Gd": 157.25, "Tb": 158.93, "Dy": 162.50,
    "Ho": 164.93, "Er": 167.26, "Tm": 168.93, "Yb": 173.05, "Lu": 174.97, "Hf": 178.49,
    "Ta": 180.95, "W": 183.84, "Re": 186.21, "Os": 190.23, "Ir": 192.22, "Pt": 195.08,
    "Au": 196.97, "Hg": 200.59, "Tl": 204.38, "Pb": 207.2, "Bi": 208.98, "Po": 209.0,
    "At": 210.0, "Rn": 222.0, "Fr": 223.0, "Ra": 226.0, "Ac": 227.0, "Th": 232.04,
    "Pa": 231.04, "U": 238.03, "Np": 237.0, "Pu": 244.0, "Am": 243.0, "Cm": 247.0,
    "Bk": 247.0, "Cf": 251.0, "Es": 252.0, "Fm": 257.0, "Md": 258.0, "No": 259.0,
    "Lr": 266.0, "Rf": 267.0, "Db": 268.0, "Sg": 269.0, "Bh": 270.0, "Hs": 277.0,
    "Mt": 278.0, "Ds": 281.0, "Rg": 282.0, "Cn": 285.0, "Nh": 286.0, "Fl": 289.0,
    "Mc": 290.0, "Lv": 293.0, "Ts": 294.0, "Og": 294.0,
}

# Van der Waals radii in Angstroms (Z = 1..109):
#   - Bondi (J. Phys. Chem. 1964, 68, 441) & Mantina et al. (J. Phys. Chem. A 2009, 113, 5806) where tabulated
#   - Alvarez (Dalton Trans. 2013, 42, 8617) for transition metals, lanthanides, and actinides
#   - r_cov + 0.80 A fallback only for short-lived elements lacking crystal data (Pm, Z = 100..109)
VDW_RADII: dict[str, float] = {
    "H": 1.20, "He": 1.40, "Li": 1.82, "Be": 1.53, "B": 1.92, "C": 1.70,
    "N": 1.55, "O": 1.52, "F": 1.47, "Ne": 1.54, "Na": 2.27, "Mg": 1.73,
    "Al": 1.84, "Si": 2.10, "P": 1.80, "S": 1.80, "Cl": 1.75, "Ar": 1.88,
    "K": 2.75, "Ca": 2.31, "Sc": 2.58, "Ti": 2.46, "V": 2.42, "Cr": 2.45,
    "Mn": 2.45, "Fe": 2.44, "Co": 2.40, "Ni": 1.63, "Cu": 1.40, "Zn": 1.39,
    "Ga": 1.87, "Ge": 2.11, "As": 1.85, "Se": 1.90, "Br": 1.85, "Kr": 2.02,
    "Rb": 3.03, "Sr": 2.49, "Y": 2.75, "Zr": 2.52, "Nb": 2.56, "Mo": 2.45,
    "Tc": 2.44, "Ru": 2.46, "Rh": 2.44, "Pd": 1.63, "Ag": 1.72, "Cd": 1.58,
    "In": 1.93, "Sn": 2.17, "Sb": 2.06, "Te": 2.06, "I": 1.98, "Xe": 2.16,
    "Cs": 3.43, "Ba": 2.49, "La": 2.98, "Ce": 2.88, "Pr": 2.92, "Nd": 2.95,
    "Pm": 2.79, "Sm": 2.90, "Eu": 2.87, "Gd": 2.83, "Tb": 2.79, "Dy": 2.87,
    "Ho": 2.81, "Er": 2.83, "Tm": 2.79, "Yb": 2.80, "Lu": 2.74, "Hf": 2.63,
    "Ta": 2.53, "W": 2.57, "Re": 2.49, "Os": 2.48, "Ir": 2.41, "Pt": 1.75,
    "Au": 1.66, "Hg": 1.55, "Tl": 1.96, "Pb": 2.02, "Bi": 2.07, "Po": 1.97,
    "At": 2.02, "Rn": 2.20, "Fr": 3.48, "Ra": 2.83, "Ac": 2.80, "Th": 2.93,
    "Pa": 2.88, "U": 1.86, "Np": 2.82, "Pu": 2.81, "Am": 2.83, "Cm": 3.05,
    "Bk": 3.40, "Cf": 3.05, "Es": 2.70, "Fm": 2.80, "Md": 2.80, "No": 2.80,
    "Lr": 2.80, "Rf": 2.80, "Db": 2.80, "Sg": 2.80, "Bh": 2.80, "Hs": 2.80,
    "Mt": 2.80,
}

TRANSITION_METALS: frozenset[str] = frozenset({
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "La", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Ac", "Rf", "Db", "Sg", "Bh", "Hs", "Mt",
})

ALKALI_ALKALINE_METALS: frozenset[str] = frozenset({
    "Li", "Na", "K", "Rb", "Cs", "Fr",
    "Be", "Mg", "Ca", "Sr", "Ba", "Ra",
})

METAL_ELEMENTS: frozenset[str] = TRANSITION_METALS | ALKALI_ALKALINE_METALS | frozenset({
    # Post-transition metals
    "Al", "Ga", "In", "Sn", "Tl", "Pb", "Bi", "Po",
    # Lanthanides & actinides
    "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
    "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
})


def resolve_element_color(symbol: str, style: dict[str, Any], site_label: str | None = None) -> str:
    """Return hex RGB color string with ``site_colors``, ``colors``, ``color_palette``, and Jmol priority."""
    elem_cfg = style.get("elements", {})
    if site_label:
        site_colors = elem_cfg.get("site_colors", {})
        if isinstance(site_colors, dict) and site_label in site_colors:
            return str(site_colors[site_label])
    colors = elem_cfg.get("colors", {})
    if symbol in colors:
        return str(colors[symbol])
    pal_name = str(elem_cfg.get("color_palette") or "").strip().lower()
    if pal_name and pal_name in COLOR_PALETTES and symbol in COLOR_PALETTES[pal_name]:
        return COLOR_PALETTES[pal_name][symbol]
    return JMOL_COLORS.get(symbol, "#CCCCCC")


def resolve_element_radius(symbol: str, style: dict[str, Any], site_label: str | None = None) -> float:
    """Return display sphere radius (Angstrom), supporting ``radius_mode='vdw'`` (Space-Filling) or Ball & Stick radii."""
    elem_cfg = style.get("elements", {})
    radius_mode = str(elem_cfg.get("radius_mode", "") or "").strip().lower()
    if radius_mode == "vdw":
        if site_label:
            site_vdw = elem_cfg.get("site_vdw_radii", {})
            if isinstance(site_vdw, dict) and site_label in site_vdw:
                return float(site_vdw[site_label])
        vdw_cfg = elem_cfg.get("vdw_radii", {})
        if isinstance(vdw_cfg, dict) and symbol in vdw_cfg:
            return float(vdw_cfg[symbol])
        # Space-Filling default: published Cordero et al. (Dalton Trans. 2008, 2832-2838) 1.0x close-packed atomic/covalent radii
        # (min 0.45 A for H/He; clean OVITO-like close-packed metals/oxides without Alvarez 2.4+ A bloat)
        cov = COVALENT_RADII.get(symbol)
        if cov is not None:
            return max(0.45, float(cov))
        if symbol in VDW_RADII:
            return float(VDW_RADII[symbol])
        fb = elem_cfg.get("radius_fallback", {})
        return float(fb.get("default", 1.25))

    if site_label:
        site_radii = elem_cfg.get("site_radii", {})
        if isinstance(site_radii, dict) and site_label in site_radii:
            return float(site_radii[site_label])
    radii = elem_cfg.get("radii", {})
    if symbol in radii:
        return float(radii[symbol])
    fb = elem_cfg.get("radius_fallback", {})
    if symbol in TRANSITION_METALS and "transition_metal" in fb:
        return float(fb["transition_metal"])
    cov = COVALENT_RADII.get(symbol)
    if cov is not None:
        scale = float(fb.get("covalent_scale", 0.75))
        return max(0.25, cov * scale)
    return float(fb.get("default", 0.80))


def resolve_style_light_sources(
    symbols: list[str],
    style: dict[str, Any],
    existing_lights: Any = None,
    site_labels: list[str] | None = None,
    atom_colors: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Expand ``style['light_sources']`` & ``structure['light_sources']`` rules into indexed emitter entries."""
    n = len(symbols)
    by_idx: dict[int, dict[str, Any]] = {}

    def _consume(raw_entries: Any) -> None:
        if not isinstance(raw_entries, list):
            return
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            targets: list[int] = []
            if "index" in entry and entry["index"] is not None:
                raw_i = entry["index"]
                cand_i = raw_i if isinstance(raw_i, (list, tuple)) else [raw_i]
                for v in cand_i:
                    try:
                        idx = int(v)
                        if 0 <= idx < n:
                            targets.append(idx)
                    except (ValueError, TypeError):
                        continue
            if not targets and entry.get("site_label") and site_labels and len(site_labels) == n:
                raw_sl = entry["site_label"]
                want_sl = {str(x) for x in raw_sl} if isinstance(raw_sl, (list, tuple, set)) else {str(raw_sl)}
                targets = [i for i, sl in enumerate(site_labels) if sl in want_sl]
            if not targets and entry.get("element"):
                raw_el = entry["element"]
                want_el = {str(x) for x in raw_el} if isinstance(raw_el, (list, tuple, set)) else {str(raw_el)}
                targets = [i for i, sym in enumerate(symbols) if sym in want_el]

            for idx in targets:
                sl = site_labels[idx] if (site_labels and idx < len(site_labels) and site_labels[idx]) else None
                col = str(entry.get("color") or "").strip()
                if not col or col.lower() == "auto":
                    if atom_colors and idx < len(atom_colors) and atom_colors[idx]:
                        col = str(atom_colors[idx])
                    else:
                        col = resolve_element_color(symbols[idx], style, sl)
                by_idx[idx] = {
                    "index": int(idx),
                    "color": col,
                    "intensity": max(0.05, float(entry.get("intensity", 1.0))),
                    "halo": max(0.0, float(entry.get("halo", 1.0))),
                }

    _consume(style.get("light_sources"))
    _consume(existing_lights)
    return [by_idx[k] for k in sorted(by_idx.keys())]


def classify_dropped_file(path: Path) -> str:
    """Classify a dropped file as ``'view'``, ``'style'``, ``'recipe'``, or ``'structure'``."""
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "structure"
        if isinstance(data, dict):
            if "recipe_version" in data:
                return "recipe"
            if "symbols" not in data and "positions" not in data:
                if any(k in data for k in ("rotation_quaternion", "ortho_scale", "camera_type")):
                    return "view"
                if any(k in data for k in ("elements", "material", "lighting", "render", "polyhedra", "bonds", "light_sources")):
                    return "style"
    return "structure"


# Per-atom / per-element finish values (all nine scalars), derived from ``finishes.FINISHES``.
# A pairing finish (``atmos_signature``) is resolved per element in ``resolve_atom_material_kwargs``.
ATOM_MATERIAL_PRESETS: dict[str, dict[str, float]] = {k: dict(s.params) for k, s in _finishes.FINISHES.items()}

_MATERIAL_KEYS = _finishes.MATERIAL_KEYS

_MATERIAL_DEFAULTS: dict[str, float] = {
    "roughness": 0.35,
    "specular": 0.4,
    "metallic": 0.0,
    "subsurface_weight": 0.0,
    "subsurface_scale": 0.1,
    "coat_weight": 0.0,
    "coat_roughness": 0.1,
    "ao_factor": 0.0,
    "ao_distance": 2.5,
}


def normalize_atom_style_name(value: Any) -> str:
    """Normalize per-atom display style token into ``''``, ``'vdw'``, ``'ball_stick'``, or ``'licorice'``."""
    raw = str(value or "").strip().lower().replace("-", "_").replace("&", " ")
    compact = "_".join(raw.split())
    if not compact or compact in ("default", "style", "auto"):
        return ""
    if compact in ("vdw", "van_der_waals", "vanderwaals", "spacefill", "space_filling"):
        return "vdw"
    if compact in ("ball_stick", "ball_and_stick", "ballstick", "bs"):
        return "ball_stick"
    if compact in ("licorice", "stick", "sticks"):
        return "licorice"
    return compact if compact in ("vdw", "ball_stick", "licorice") else ""


def resolve_atom_radius_for_style(
    symbol: str,
    style: dict[str, Any],
    atom_style: str | None = None,
    site_label: str | None = None,
) -> float:
    """Resolve sphere radius (Angstrom) honoring a per-atom style override when set."""
    norm = normalize_atom_style_name(atom_style)
    if not norm:
        return resolve_element_radius(symbol, style, site_label)
    if norm == "licorice":
        bond_cfg = style.get("bonds", {})
        if isinstance(bond_cfg, dict) and bond_cfg.get("radius") is not None:
            return max(0.06, float(bond_cfg["radius"]))
        return 0.14
    elem_cfg = dict(style.get("elements", {}) or {})
    for k_rad in ("radii", "site_radii", "vdw_radii", "site_vdw_radii"):
        elem_cfg.pop(k_rad, None)
    elem_cfg["radius_mode"] = "vdw" if norm == "vdw" else "covalent"
    tmp_style = dict(style)
    tmp_style["elements"] = elem_cfg
    return resolve_element_radius(symbol, tmp_style, site_label)


def resolve_atom_material_kwargs(
    elem: str,
    style: dict[str, Any],
    site_label: str | None = None,
    atom_override: Any = None,
) -> dict[str, Any]:
    """Resolve shader parameters supporting style, metal/nonmetal, element/site, and per-atom overrides.

    Returns the nine material scalars plus ``shader_mode`` (``""``, ``"clay"``, ``"frosted"``,
    ``"haze"``, ``"ink"`` or ``"brushed"``). Each layer (base material, metal/nonmetal profile,
    ``by_element``, ``by_site``, per-atom override) may name a finish, which sets the scalars and
    shader mode; explicit scalars in the same layer then refine them. Pairing finishes resolve by
    the element's metal class.
    """
    mat_cfg = style.get("material", {})
    if not isinstance(mat_cfg, dict):
        mat_cfg = {}
    merged: dict[str, Any] = {k: float(_MATERIAL_DEFAULTS[k]) for k in _MATERIAL_KEYS}
    merged["shader_mode"] = ""
    is_metal = elem in METAL_ELEMENTS

    def _apply_spec(spec: Any) -> None:
        if isinstance(spec, str):
            fin_key = _finishes.normalize_finish_key(spec)
            if fin_key:
                fin = _finishes.resolve_finish_spec(fin_key, is_metal=is_metal)
                merged.update(fin.params)
                merged["shader_mode"] = fin.shader_mode
        elif isinstance(spec, dict):
            preset_name = spec.get("finish") or spec.get("preset")
            if isinstance(preset_name, str):
                _apply_spec(preset_name)
            for k in _MATERIAL_KEYS:
                if k in spec and spec[k] is not None:
                    merged[k] = float(spec[k])

    _apply_spec(mat_cfg)
    _apply_spec(mat_cfg.get("metal" if is_metal else "nonmetal"))

    by_element = mat_cfg.get("by_element")
    if isinstance(by_element, dict) and elem in by_element:
        _apply_spec(by_element[elem])

    if site_label:
        by_site = mat_cfg.get("by_site")
        if isinstance(by_site, dict) and site_label in by_site:
            _apply_spec(by_site[site_label])

    if atom_override:
        _apply_spec(atom_override)

    return merged


def _canonical_profile_names(spec: dict[str, Any]) -> dict[str, Any]:
    out = dict(spec)
    for name_key in ("preset", "finish"):
        fin_key = _finishes.normalize_finish_key(out.get(name_key)) if name_key in out else ""
        if fin_key:
            out[name_key] = fin_key
    return out


def bake_material_finish_names(mat: Any, *, site_elements: dict[str, str] | None = None) -> Any:
    """Canonicalize finish names in a ``style['material']`` dict so it validates as ``style.v1``.

    Labels, titles and earlier names become registry keys (``"ATMOS Mist"`` -> ``"atmos_haze"``,
    ``"Chalk"`` -> ``"chalk"``) in top-level ``finish``/``preset``, ``metal``/``nonmetal`` profiles and
    ``by_element`` / ``by_site`` entries; unknown names are left for schema validation to report. A
    bare finish name given as a
    ``metal``/``nonmetal`` profile becomes a named profile carrying its scalars (a pairing finish
    resolves by that profile's metal class). Pairing names elsewhere stay named and resolve per atom
    at render time, so ``site_elements`` is accepted for API compatibility only. Mutates and
    returns ``mat``.
    """
    del site_elements
    if not isinstance(mat, dict):
        return mat
    canon = _canonical_profile_names(mat)
    mat.clear()
    mat.update(canon)
    for sub_key, is_metal in (("metal", True), ("nonmetal", False)):
        sub = mat.get(sub_key)
        if isinstance(sub, str):
            fin_key = _finishes.normalize_finish_key(sub)
            if fin_key:
                fin = _finishes.resolve_finish_spec(fin_key, is_metal=is_metal)
                mat[sub_key] = {**fin.params, "finish": fin.key}
        elif isinstance(sub, dict):
            mat[sub_key] = _canonical_profile_names(sub)
    for map_key in ("by_element", "by_site"):
        entries = mat.get(map_key)
        if not isinstance(entries, dict):
            continue
        for target, spec in list(entries.items()):
            if isinstance(spec, str):
                fin_key = _finishes.normalize_finish_key(spec)
                if fin_key:
                    entries[target] = fin_key
            elif isinstance(spec, dict):
                entries[target] = _canonical_profile_names(spec)
    return mat


def structure_colors_override_site(structure: Any) -> bool:
    """Return True when ``structure['colors']`` is an active analysis coloring that must beat ``site_colors``.

    Static per-atom file colors rank below style ``site_colors``; analysis colorings (Z-Colormap) set
    ``z_colormap`` (or an explicit ``colors_override_site`` flag) on the structure and rank above them.
    Explicit per-atom ``atom_colors`` overrides always rank first.
    """
    if not isinstance(structure, dict):
        return False
    if bool(structure.get("colors_override_site")):
        return True
    zc = structure.get("z_colormap")
    return isinstance(zc, str) and zc.strip().lower() not in ("", "none")


def structure_color_by_colors(structure: Any) -> list[Any] | None:
    """Return ``structure['color_by_colors']`` when it is a valid N-length list, else ``None``."""
    if not isinstance(structure, dict):
        return None
    raw = structure.get("color_by_colors")
    n = len(structure.get("symbols", []) or [])
    if isinstance(raw, list) and n > 0 and len(raw) == n and any(raw):
        return raw
    return None


def resolve_atom_color_source(
    index: int,
    site_label: str,
    *,
    atom_colors: Any,
    colors: list[Any] | None,
    site_colors: dict[str, Any],
    analysis_colors: bool,
    n_atoms: int,
    color_by_colors: list[Any] | None = None,
) -> str | None:
    """Explicit color for atom ``index`` (``None`` = use the element color).

    Precedence: per-atom ``atom_colors`` > ``color_by_colors`` (property coloring; ``None`` entries
    are outside its scope) > legacy analysis ``colors`` (when ``analysis_colors``) > style
    ``site_colors`` > static per-atom ``colors``. ``colors``/``color_by_colors`` must be N-length or ``None``.
    """
    ov = resolve_per_atom_override(atom_colors, index, n_atoms) if atom_colors else None
    if ov:
        return str(ov)
    cb = color_by_colors[index] if color_by_colors is not None else None
    if cb:
        return str(cb)
    raw = colors[index] if colors is not None else None
    if analysis_colors and raw:
        return str(raw)
    if site_label and site_label in site_colors:
        return str(site_colors[site_label])
    if raw:
        return str(raw)
    return None


def resolve_per_atom_override(raw: Any, index: int, total: int) -> Any:
    """Read an element from either an N-length list or an index-keyed mapping."""
    if isinstance(raw, list) and len(raw) == total:
        return raw[index]
    if isinstance(raw, dict):
        val = raw.get(str(index))
        return raw.get(index) if val is None else val
    return None


def parse_atom_spec_assignments(
    entries: list[str] | tuple[str, ...],
    num_atoms: int | None = None,
) -> tuple[dict[str, str], dict[int, str]]:
    """Parse ``TARGET=VALUE`` CLI tokens into ``(by_element, by_index)`` maps.

    Supports element symbols (``Pt=...``), single indices (``0=...``), comma lists (``0,1=...``),
    and inclusive integer ranges (``10-15=...``).
    """
    by_element: dict[str, str] = {}
    by_index: dict[int, str] = {}
    for raw in entries:
        item = str(raw or "").strip()
        if "=" not in item:
            continue
        target_part, val_part = item.split("=", 1)
        val = val_part.strip()
        if not val:
            continue
        for tok in target_part.split(","):
            t = tok.strip()
            if not t:
                continue
            if "-" in t and all(p.strip().isdigit() for p in t.split("-", 1)):
                lo_s, hi_s = t.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                if lo > hi:
                    lo, hi = hi, lo
                for i in range(lo, hi + 1):
                    if num_atoms is None or 0 <= i < num_atoms:
                        by_index[i] = val
            elif t.isdigit():
                i = int(t)
                if num_atoms is None or 0 <= i < num_atoms:
                    by_index[i] = val
            else:
                sym = t[0].upper() + t[1:].lower() if len(t) <= 3 else t
                by_element[sym] = val
    return by_element, by_index
