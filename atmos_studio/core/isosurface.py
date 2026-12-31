"""Pure-NumPy volumetric parsers (.cube, VASP CHGCAR/AECCAR*/LOCPOT/ELFCAR) and Lorensen-Cline Marching Cubes."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

BOHR_TO_ANGSTROM: float = 0.5291772105638411

DEFAULT_ISO_POS_COLOR: str = "#2B8C9E"
DEFAULT_ISO_NEG_COLOR: str = "#A63A50"
DEFAULT_ISO_ALPHA: float = 0.45

ISO_STYLE_PRESETS: dict[str, dict[str, float]] = {
    "translucent": {
        "roughness": 0.35,
        "metallic": 0.0,
        "specular": 0.40,
        "ior": 1.45,
        "transmission_weight": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.10,
        "rim_strength": 0.35,
        "alpha_scale": 1.0,
    },
    "glass": {
        "roughness": 0.05,
        "metallic": 0.0,
        "specular": 0.50,
        "ior": 1.45,
        "transmission_weight": 0.0,
        "coat_weight": 1.0,
        "coat_roughness": 0.03,
        "rim_strength": 0.60,
        "alpha_scale": 0.70,
    },
    "matte": {
        "roughness": 0.85,
        "metallic": 0.0,
        "specular": 0.10,
        "ior": 1.30,
        "transmission_weight": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.20,
        "rim_strength": 0.10,
        "alpha_scale": 1.0,
    },
    "glossy": {
        "roughness": 0.18,
        "metallic": 0.0,
        "specular": 0.60,
        "ior": 1.50,
        "transmission_weight": 0.0,
        "coat_weight": 0.30,
        "coat_roughness": 0.06,
        "rim_strength": 0.25,
        "alpha_scale": 1.0,
    },
    "flat": {
        "roughness": 1.0,
        "metallic": 0.0,
        "specular": 0.0,
        "ior": 1.0,
        "transmission_weight": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.0,
        "rim_strength": 0.20,
        "alpha_scale": 1.0,
    },
    "studio": {
        "roughness": 0.35,
        "metallic": 0.08,
        "specular": 0.45,
        "ior": 1.45,
        "transmission_weight": 0.0,
        "coat_weight": 0.0,
        "coat_roughness": 0.10,
        "rim_strength": 0.30,
        "alpha_scale": 1.0,
    },
}

ISO_STYLES: tuple[str, ...] = tuple(ISO_STYLE_PRESETS.keys())
ISO_FORMATS: tuple[str, ...] = ("auto", "cube", "chgcar", "vasp", "locpot", "elfcar", "aeccar")

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

_ATOMIC_SYMBOLS: tuple[str, ...] = (
    "X",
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

# Standard Lorensen-Cline (1987) / Paul Bourke 256-case edge bitmask table
_EDGE_TABLE = np.array(
    [
        0x0, 0x109, 0x203, 0x30A, 0x406, 0x50F, 0x605, 0x70C,
        0x80C, 0x905, 0xA0F, 0xB06, 0xC0A, 0xD03, 0xE09, 0xF00,
        0x190, 0x99, 0x393, 0x29A, 0x596, 0x49F, 0x795, 0x69C,
        0x99C, 0x895, 0xB9F, 0xA96, 0xD9A, 0xC93, 0xF99, 0xE90,
        0x230, 0x339, 0x33, 0x13A, 0x636, 0x73F, 0x435, 0x53C,
        0xA3C, 0xB35, 0x83F, 0x936, 0xE3A, 0xF33, 0xC39, 0xD30,
        0x3A0, 0x2A9, 0x1A3, 0xAA, 0x7A6, 0x6AF, 0x5A5, 0x4AC,
        0xBAC, 0xAA5, 0x9AF, 0x8A6, 0xFAA, 0xEA3, 0xDA9, 0xCA0,
        0x460, 0x569, 0x663, 0x76A, 0x66, 0x16F, 0x265, 0x36C,
        0xC6C, 0xD65, 0xE6F, 0xF66, 0x86A, 0x963, 0xA69, 0xB60,
        0x5F0, 0x4F9, 0x7F3, 0x6FA, 0x1F6, 0xFF, 0x3F5, 0x2FC,
        0xDFC, 0xCF5, 0xFFF, 0xEF6, 0x9FA, 0x8F3, 0xBF9, 0xAF0,
        0x650, 0x759, 0x453, 0x55A, 0x256, 0x35F, 0x55, 0x15C,
        0xE5C, 0xF55, 0xC5F, 0xD56, 0xA5A, 0xB53, 0x859, 0x950,
        0x7C0, 0x6C9, 0x5C3, 0x4CA, 0x3C6, 0x2CF, 0x1C5, 0xCC,
        0xFCC, 0xEC5, 0xDCF, 0xCC6, 0xBCA, 0xAC3, 0x9C9, 0x8C0,
        0x8C0, 0x9C9, 0xAC3, 0xBCA, 0xCC6, 0xDCF, 0xEC5, 0xFCC,
        0xCC, 0x1C5, 0x2CF, 0x3C6, 0x4CA, 0x5C3, 0x6C9, 0x7C0,
        0x950, 0x859, 0xB53, 0xA5A, 0xD56, 0xC5F, 0xF55, 0xE5C,
        0x15C, 0x55, 0x35F, 0x256, 0x55A, 0x453, 0x759, 0x650,
        0xAF0, 0xBF9, 0x8F3, 0x9FA, 0xEF6, 0xFFF, 0xCF5, 0xDFC,
        0x2FC, 0x3F5, 0xFF, 0x1F6, 0x6FA, 0x7F3, 0x4F9, 0x5F0,
        0xB60, 0xA69, 0x963, 0x86A, 0xF66, 0xE6F, 0xD65, 0xC6C,
        0x36C, 0x265, 0x16F, 0x66, 0x76A, 0x663, 0x569, 0x460,
        0xCA0, 0xDA9, 0xEA3, 0xFAA, 0x8A6, 0x9AF, 0xAA5, 0xBAC,
        0x4AC, 0x5A5, 0x6AF, 0x7A6, 0xAA, 0x1A3, 0x2A9, 0x3A0,
        0xD30, 0xC39, 0xF33, 0xE3A, 0x936, 0x83F, 0xB35, 0xA3C,
        0x53C, 0x435, 0x73F, 0x636, 0x13A, 0x33, 0x339, 0x230,
        0xE90, 0xF99, 0xC93, 0xD9A, 0xA96, 0xB9F, 0x895, 0x99C,
        0x69C, 0x795, 0x49F, 0x596, 0x29A, 0x393, 0x99, 0x190,
        0xF00, 0xE09, 0xD03, 0xC0A, 0xB06, 0xA0F, 0x905, 0x80C,
        0x70C, 0x605, 0x50F, 0x406, 0x30A, 0x203, 0x109, 0x0,
    ],
    dtype=np.uint16,
)

# Standard Lorensen-Cline (1987) / Paul Bourke 256x16 triangle lookup table
_TRI_TABLE = np.array(
    [
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 8, 3, 9, 8, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 2, 10, 0, 2, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 8, 3, 2, 10, 8, 10, 9, 8, -1, -1, -1, -1, -1, -1, -1],
        [3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 11, 2, 8, 11, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 9, 0, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 11, 2, 1, 9, 11, 9, 8, 11, -1, -1, -1, -1, -1, -1, -1],
        [3, 10, 1, 11, 10, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 10, 1, 0, 8, 10, 8, 11, 10, -1, -1, -1, -1, -1, -1, -1],
        [3, 9, 0, 3, 11, 9, 11, 10, 9, -1, -1, -1, -1, -1, -1, -1],
        [9, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 3, 0, 7, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 9, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 1, 9, 4, 7, 1, 7, 3, 1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 4, 7, 3, 0, 4, 1, 2, 10, -1, -1, -1, -1, -1, -1, -1],
        [9, 2, 10, 9, 0, 2, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
        [2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4, -1, -1, -1, -1],
        [8, 4, 7, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [11, 4, 7, 11, 2, 4, 2, 0, 4, -1, -1, -1, -1, -1, -1, -1],
        [9, 0, 1, 8, 4, 7, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
        [4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1, -1, -1, -1, -1],
        [3, 10, 1, 3, 11, 10, 7, 8, 4, -1, -1, -1, -1, -1, -1, -1],
        [1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4, -1, -1, -1, -1],
        [4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3, -1, -1, -1, -1],
        [4, 7, 11, 4, 11, 9, 9, 11, 10, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 4, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 5, 4, 1, 5, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [8, 5, 4, 8, 3, 5, 3, 1, 5, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 8, 1, 2, 10, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
        [5, 2, 10, 5, 4, 2, 4, 0, 2, -1, -1, -1, -1, -1, -1, -1],
        [2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8, -1, -1, -1, -1],
        [9, 5, 4, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 11, 2, 0, 8, 11, 4, 9, 5, -1, -1, -1, -1, -1, -1, -1],
        [0, 5, 4, 0, 1, 5, 2, 3, 11, -1, -1, -1, -1, -1, -1, -1],
        [2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5, -1, -1, -1, -1],
        [10, 3, 11, 10, 1, 3, 9, 5, 4, -1, -1, -1, -1, -1, -1, -1],
        [4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10, -1, -1, -1, -1],
        [5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3, -1, -1, -1, -1],
        [5, 4, 8, 5, 8, 10, 10, 8, 11, -1, -1, -1, -1, -1, -1, -1],
        [9, 7, 8, 5, 7, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 3, 0, 9, 5, 3, 5, 7, 3, -1, -1, -1, -1, -1, -1, -1],
        [0, 7, 8, 0, 1, 7, 1, 5, 7, -1, -1, -1, -1, -1, -1, -1],
        [1, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 7, 8, 9, 5, 7, 10, 1, 2, -1, -1, -1, -1, -1, -1, -1],
        [10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3, -1, -1, -1, -1],
        [8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2, -1, -1, -1, -1],
        [2, 10, 5, 2, 5, 3, 3, 5, 7, -1, -1, -1, -1, -1, -1, -1],
        [7, 9, 5, 7, 8, 9, 3, 11, 2, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11, -1, -1, -1, -1],
        [2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7, -1, -1, -1, -1],
        [11, 2, 1, 11, 1, 7, 7, 1, 5, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11, -1, -1, -1, -1],
        [5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0, -1],
        [11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0, -1],
        [11, 10, 5, 7, 11, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 0, 1, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 8, 3, 1, 9, 8, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
        [1, 6, 5, 2, 6, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 6, 5, 1, 2, 6, 3, 0, 8, -1, -1, -1, -1, -1, -1, -1],
        [9, 6, 5, 9, 0, 6, 0, 2, 6, -1, -1, -1, -1, -1, -1, -1],
        [5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8, -1, -1, -1, -1],
        [2, 3, 11, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [11, 0, 8, 11, 2, 0, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 9, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1, -1, -1, -1],
        [5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11, -1, -1, -1, -1],
        [6, 3, 11, 6, 5, 3, 5, 1, 3, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6, -1, -1, -1, -1],
        [3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9, -1, -1, -1, -1],
        [6, 5, 9, 6, 9, 11, 11, 9, 8, -1, -1, -1, -1, -1, -1, -1],
        [5, 10, 6, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 3, 0, 4, 7, 3, 6, 5, 10, -1, -1, -1, -1, -1, -1, -1],
        [1, 9, 0, 5, 10, 6, 8, 4, 7, -1, -1, -1, -1, -1, -1, -1],
        [10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4, -1, -1, -1, -1],
        [6, 1, 2, 6, 5, 1, 4, 7, 8, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7, -1, -1, -1, -1],
        [8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6, -1, -1, -1, -1],
        [7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9, -1],
        [3, 11, 2, 7, 8, 4, 10, 6, 5, -1, -1, -1, -1, -1, -1, -1],
        [5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11, -1, -1, -1, -1],
        [0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6, -1, -1, -1, -1],
        [9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6, -1],
        [8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6, -1, -1, -1, -1],
        [5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11, -1],
        [0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7, -1],
        [6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9, -1, -1, -1, -1],
        [10, 4, 9, 6, 4, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 10, 6, 4, 9, 10, 0, 8, 3, -1, -1, -1, -1, -1, -1, -1],
        [10, 0, 1, 10, 6, 0, 6, 4, 0, -1, -1, -1, -1, -1, -1, -1],
        [8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10, -1, -1, -1, -1],
        [1, 4, 9, 1, 2, 4, 2, 6, 4, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4, -1, -1, -1, -1],
        [0, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [8, 3, 2, 8, 2, 4, 4, 2, 6, -1, -1, -1, -1, -1, -1, -1],
        [10, 4, 9, 10, 6, 4, 11, 2, 3, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6, -1, -1, -1, -1],
        [3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10, -1, -1, -1, -1],
        [6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1, -1],
        [9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3, -1, -1, -1, -1],
        [8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1, -1],
        [3, 11, 6, 3, 6, 0, 0, 6, 4, -1, -1, -1, -1, -1, -1, -1],
        [6, 4, 8, 11, 6, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [7, 10, 6, 7, 8, 10, 8, 9, 10, -1, -1, -1, -1, -1, -1, -1],
        [0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10, -1, -1, -1, -1],
        [10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0, -1, -1, -1, -1],
        [10, 6, 7, 10, 7, 1, 1, 7, 3, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7, -1, -1, -1, -1],
        [2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9, -1],
        [7, 8, 0, 7, 0, 6, 6, 0, 2, -1, -1, -1, -1, -1, -1, -1],
        [7, 3, 2, 6, 7, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7, -1, -1, -1, -1],
        [2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7, -1],
        [1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11, -1],
        [11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1, -1, -1, -1, -1],
        [8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6, -1],
        [0, 9, 1, 11, 6, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0, -1, -1, -1, -1],
        [7, 11, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 8, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 9, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [8, 1, 9, 8, 3, 1, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
        [10, 1, 2, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 3, 0, 8, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
        [2, 9, 0, 2, 10, 9, 6, 11, 7, -1, -1, -1, -1, -1, -1, -1],
        [6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8, -1, -1, -1, -1],
        [7, 2, 3, 6, 2, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [7, 0, 8, 7, 6, 0, 6, 2, 0, -1, -1, -1, -1, -1, -1, -1],
        [2, 7, 6, 2, 3, 7, 0, 1, 9, -1, -1, -1, -1, -1, -1, -1],
        [1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6, -1, -1, -1, -1],
        [10, 7, 6, 10, 1, 7, 1, 3, 7, -1, -1, -1, -1, -1, -1, -1],
        [10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8, -1, -1, -1, -1],
        [0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7, -1, -1, -1, -1],
        [7, 6, 10, 7, 10, 8, 8, 10, 9, -1, -1, -1, -1, -1, -1, -1],
        [6, 8, 4, 11, 8, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 6, 11, 3, 0, 6, 0, 4, 6, -1, -1, -1, -1, -1, -1, -1],
        [8, 6, 11, 8, 4, 6, 9, 0, 1, -1, -1, -1, -1, -1, -1, -1],
        [9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6, -1, -1, -1, -1],
        [6, 8, 4, 6, 11, 8, 2, 10, 1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6, -1, -1, -1, -1],
        [4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9, -1, -1, -1, -1],
        [10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3, -1],
        [8, 2, 3, 8, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1],
        [0, 4, 2, 4, 6, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8, -1, -1, -1, -1],
        [1, 9, 4, 1, 4, 2, 2, 4, 6, -1, -1, -1, -1, -1, -1, -1],
        [8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1, -1, -1, -1, -1],
        [10, 1, 0, 10, 0, 6, 6, 0, 4, -1, -1, -1, -1, -1, -1, -1],
        [4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3, -1],
        [10, 9, 4, 6, 10, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 9, 5, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 4, 9, 5, 11, 7, 6, -1, -1, -1, -1, -1, -1, -1],
        [5, 0, 1, 5, 4, 0, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
        [11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5, -1, -1, -1, -1],
        [9, 5, 4, 10, 1, 2, 7, 6, 11, -1, -1, -1, -1, -1, -1, -1],
        [6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5, -1, -1, -1, -1],
        [7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2, -1, -1, -1, -1],
        [3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6, -1],
        [7, 2, 3, 7, 6, 2, 5, 4, 9, -1, -1, -1, -1, -1, -1, -1],
        [9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7, -1, -1, -1, -1],
        [3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0, -1, -1, -1, -1],
        [6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8, -1],
        [9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7, -1, -1, -1, -1],
        [1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4, -1],
        [4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10, -1],
        [7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10, -1, -1, -1, -1],
        [6, 9, 5, 6, 11, 9, 11, 8, 9, -1, -1, -1, -1, -1, -1, -1],
        [3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5, -1, -1, -1, -1],
        [0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11, -1, -1, -1, -1],
        [6, 11, 3, 6, 3, 5, 5, 3, 1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6, -1, -1, -1, -1],
        [0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10, -1],
        [11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5, -1],
        [6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3, -1, -1, -1, -1],
        [5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2, -1, -1, -1, -1],
        [9, 5, 6, 9, 6, 0, 0, 6, 2, -1, -1, -1, -1, -1, -1, -1],
        [1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8, -1],
        [1, 5, 6, 2, 1, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6, -1],
        [10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0, -1, -1, -1, -1],
        [0, 3, 8, 5, 6, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [10, 5, 6, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [11, 5, 10, 7, 5, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [11, 5, 10, 11, 7, 5, 8, 3, 0, -1, -1, -1, -1, -1, -1, -1],
        [5, 11, 7, 5, 10, 11, 1, 9, 0, -1, -1, -1, -1, -1, -1, -1],
        [10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1, -1, -1, -1, -1],
        [11, 1, 2, 11, 7, 1, 7, 5, 1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11, -1, -1, -1, -1],
        [9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7, -1, -1, -1, -1],
        [7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2, -1],
        [2, 5, 10, 2, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1],
        [8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5, -1, -1, -1, -1],
        [9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2, -1, -1, -1, -1],
        [9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2, -1],
        [1, 3, 5, 3, 7, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 7, 0, 7, 1, 1, 7, 5, -1, -1, -1, -1, -1, -1, -1],
        [9, 0, 3, 9, 3, 5, 5, 3, 7, -1, -1, -1, -1, -1, -1, -1],
        [9, 8, 7, 5, 9, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [5, 8, 4, 5, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1],
        [5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0, -1, -1, -1, -1],
        [0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5, -1, -1, -1, -1],
        [10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4, -1],
        [2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8, -1, -1, -1, -1],
        [0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11, -1],
        [0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5, -1],
        [9, 4, 5, 2, 11, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4, -1, -1, -1, -1],
        [5, 10, 2, 5, 2, 4, 4, 2, 0, -1, -1, -1, -1, -1, -1, -1],
        [3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9, -1],
        [5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2, -1, -1, -1, -1],
        [8, 4, 5, 8, 5, 3, 3, 5, 1, -1, -1, -1, -1, -1, -1, -1],
        [0, 4, 5, 1, 0, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5, -1, -1, -1, -1],
        [9, 4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 11, 7, 4, 9, 11, 9, 10, 11, -1, -1, -1, -1, -1, -1, -1],
        [0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11, -1, -1, -1, -1],
        [1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11, -1, -1, -1, -1],
        [3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4, -1],
        [4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2, -1, -1, -1, -1],
        [9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3, -1],
        [11, 7, 4, 11, 4, 2, 2, 4, 0, -1, -1, -1, -1, -1, -1, -1],
        [11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4, -1, -1, -1, -1],
        [2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9, -1, -1, -1, -1],
        [9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7, -1],
        [3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10, -1],
        [1, 10, 2, 8, 7, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 9, 1, 4, 1, 7, 7, 1, 3, -1, -1, -1, -1, -1, -1, -1],
        [4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1, -1, -1, -1, -1],
        [4, 0, 3, 7, 4, 3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [4, 8, 7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [9, 10, 8, 10, 11, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 9, 3, 9, 11, 11, 9, 10, -1, -1, -1, -1, -1, -1, -1],
        [0, 1, 10, 0, 10, 8, 8, 10, 11, -1, -1, -1, -1, -1, -1, -1],
        [3, 1, 10, 11, 3, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 2, 11, 1, 11, 9, 9, 11, 8, -1, -1, -1, -1, -1, -1, -1],
        [3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9, -1, -1, -1, -1],
        [0, 2, 11, 8, 0, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [3, 2, 11, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 3, 8, 2, 8, 10, 10, 8, 9, -1, -1, -1, -1, -1, -1, -1],
        [9, 10, 2, 0, 9, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8, -1, -1, -1, -1],
        [1, 10, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [1, 3, 8, 9, 1, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 9, 1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, 3, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    ],
    dtype=np.int8,
)

# Precomputed triangle slices (up to 5 triangles per cube case) & valid mask
_TRI_SLOTS = _TRI_TABLE[:, :15].reshape(256, 5, 3)  # (256, 5, 3)
_TRI_VALID = _TRI_SLOTS[:, :, 0] >= 0  # (256, 5)
_TRI_COUNTS = np.sum(_TRI_VALID, axis=1, dtype=np.int64)  # (256,)

# Per-edge grid offset (dx, dy, dz) and axis (0=x, 1=y, 2=z) for the 12 cube edges:
# Edge k connects corner0 -> corner1 along `axis` starting at `(ix+dx, iy+dy, iz+dz)`.
_EDGE_OFFSET_XYZ = np.array(
    [
        [0, 0, 0],  # 0: (0,0,0)-(1,0,0) x
        [1, 0, 0],  # 1: (1,0,0)-(1,1,0) y
        [0, 1, 0],  # 2: (1,1,0)-(0,1,0) x
        [0, 0, 0],  # 3: (0,1,0)-(0,0,0) y
        [0, 0, 1],  # 4: (0,0,1)-(1,0,1) x
        [1, 0, 1],  # 5: (1,0,1)-(1,1,1) y
        [0, 1, 1],  # 6: (1,1,1)-(0,1,1) x
        [0, 0, 1],  # 7: (0,1,1)-(0,0,1) y
        [0, 0, 0],  # 8: (0,0,0)-(0,0,1) z
        [1, 0, 0],  # 9: (1,0,0)-(1,0,1) z
        [1, 1, 0],  # 10: (1,1,0)-(1,1,1) z
        [0, 1, 0],  # 11: (0,1,0)-(0,1,1) z
    ],
    dtype=np.int64,
)
_EDGE_AXIS = np.array([0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2], dtype=np.int64)


@dataclass
class VolumetricGrid:
    """In-memory volumetric grid and associated atomic structure metadata."""

    symbols: list[str]
    positions: np.ndarray  # (N, 3) float64 in Angstroms
    cell: np.ndarray  # (3, 3) float64 in Angstroms
    pbc: tuple[bool, bool, bool]
    origin: np.ndarray  # (3,) float64 in Angstroms
    step_vecs: np.ndarray  # (3, 3) float64 voxel vectors in Angstroms
    data_blocks: dict[str, np.ndarray]  # channel -> (nx, ny, nz) float64
    default_channel: str
    format: str
    pbc_grid: tuple[bool, bool, bool]
    units: str
    volume_normalized: bool
    cell_volume: float
    source_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def channels(self) -> list[str]:
        return list(self.data_blocks.keys())

    def unit_scaling(self) -> str:
        """Return canonical unit scaling mode: ``'bohr_density'``, ``'vasp_charge_vol'``, or ``'potential_or_scalar'``."""
        explicit = str(self.metadata.get("unit_scaling") or "").strip()
        if explicit:
            return explicit
        if self.format in ("locpot", "elfcar") or self.units in ("eV", "dimensionless"):
            return "potential_or_scalar"
        if self.format == "cube" and not self.metadata.get("atmos_meta"):
            return "bohr_density"
        return "vasp_charge_vol"

    def get_data(self, channel: str | None = None, *, normalize_volume: bool | None = None) -> np.ndarray:
        """Return ``(nx, ny, nz)`` float64 scalar field for ``channel`` with optional volume scaling."""
        ch = (str(channel).strip() if channel else "") or self.default_channel
        if ch not in self.data_blocks:
            ch_low = ch.lower()
            matched = next((k for k in self.data_blocks if k.lower() == ch_low), None)
            if matched is None:
                raise ValueError(
                    f"Unknown volumetric channel {ch!r}. Available channels: {list(self.data_blocks.keys())}"
                )
            ch = matched
        arr = self.data_blocks[ch]
        if normalize_volume is None or bool(normalize_volume) == bool(self.volume_normalized):
            return arr
        unit_scaling = self.unit_scaling()
        if unit_scaling == "potential_or_scalar":
            return arr
        if unit_scaling == "bohr_density":
            bohr3 = BOHR_TO_ANGSTROM ** 3
            return (arr / bohr3) if bool(normalize_volume) else (arr * bohr3)
        if self.cell_volume <= 1e-12:
            raise ValueError(f"Cannot change volume normalization with singular cell volume {self.cell_volume}.")
        if bool(normalize_volume) and not self.volume_normalized:
            return arr / self.cell_volume
        return arr * self.cell_volume

    def to_summary_dict(self, channel: str | None = None, *, normalize_volume: bool | None = None) -> dict[str, Any]:
        """Return lightweight JSON-serializable metadata (never embeds raw 3D grid arrays)."""
        ch = (str(channel).strip() if channel else "") or self.default_channel
        arr = self.get_data(ch, normalize_volume=normalize_volume)
        vmin = float(np.min(arr)) if arr.size else 0.0
        vmax = float(np.max(arr)) if arr.size else 0.0
        abs_arr = np.abs(arr)
        p95 = float(np.percentile(abs_arr, 95)) if abs_arr.size else 0.01
        p995 = float(np.percentile(abs_arr, 99.5)) if abs_arr.size else 0.05
        max_abs = max(abs(vmin), abs(vmax))
        suggested = p95 if p95 > 1e-8 else (0.25 * max_abs if max_abs > 1e-8 else 0.01)
        eff_norm = self.volume_normalized if normalize_volume is None else bool(normalize_volume)
        units = self.units
        if self.format in ("chgcar", "chg", "aeccar", "parchg"):
            units = "e/A^3" if eff_norm else "e"
        elif self.format == "vasp":
            units = "e/A^3" if eff_norm else "a.u."
        elif self.format == "cube":
            if eff_norm != bool(self.volume_normalized) or not self.units or self.units in ("a.u.", "e/A^3"):
                units = "e/A^3" if eff_norm else "a.u."
        return {
            "source_path": self.source_path,
            "format": self.format,
            "channel": ch,
            "channels_available": list(self.data_blocks.keys()),
            "grid_shape": [int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])],
            "origin": [float(x) for x in self.origin],
            "step_vecs": [[float(x) for x in row] for row in self.step_vecs],
            "pbc_grid": [bool(x) for x in self.pbc_grid],
            "cell_volume": float(self.cell_volume),
            "volume_normalized": eff_norm,
            "units": units,
            "value_min": vmin,
            "value_max": vmax,
            "abs_percentiles": [
                float(np.percentile(abs_arr, 50)) if abs_arr.size else 0.0,
                p95,
                p995,
                max_abs,
            ],
            "suggested_isovalue": float(round(suggested, 6)) if suggested >= 1e-4 else float(f"{suggested:.4g}"),
            "has_spin_diff": any(k in self.data_blocks for k in ("spin", "diff", "mag", "mx")),
        }


def normalize_hex_color(raw: Any, fallback: str = DEFAULT_ISO_POS_COLOR) -> str:
    txt = str(raw or "").strip()
    if _HEX_RE.match(txt):
        return txt.upper()
    return fallback


def resolve_iso_style_params(spec: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve style/finish preset and explicit overrides from an ``isosurface_spec`` dict."""
    cfg = spec if isinstance(spec, dict) else {}
    style_name = str(cfg.get("style") or cfg.get("finish") or "translucent").strip().lower()
    if style_name not in ISO_STYLE_PRESETS:
        style_name = "translucent"
    base = dict(ISO_STYLE_PRESETS[style_name])
    base["style"] = style_name
    for key in ("roughness", "metallic", "specular", "ior", "transmission_weight"):
        if key in cfg and cfg[key] is not None:
            base[key] = float(cfg[key])
    alpha_raw = float(cfg.get("alpha", DEFAULT_ISO_ALPHA))
    alpha = max(0.0, min(1.0, alpha_raw))
    pos_color = normalize_hex_color(cfg.get("pos_color") or cfg.get("color_pos"), fallback=DEFAULT_ISO_POS_COLOR)
    neg_color = normalize_hex_color(cfg.get("neg_color") or cfg.get("color_neg"), fallback=DEFAULT_ISO_NEG_COLOR)
    dual = bool(cfg["dual"]) if "dual" in cfg else (bool(cfg["signed_lobes"]) if "signed_lobes" in cfg else False)
    transparent_shadow = bool(cfg.get("transparent_shadow", True))
    two_sided = bool(cfg.get("two_sided", True))
    step_raw = None
    for sk in ("stride", "step", "downsample"):
        if sk in cfg and cfg[sk] is not None:
            step_raw = cfg[sk]
            break
    step = max(1, int(step_raw if step_raw is not None else 1))
    return {
        **base,
        "alpha": alpha,
        "pos_color": pos_color,
        "neg_color": neg_color,
        "dual": dual,
        "transparent_shadow": transparent_shadow,
        "two_sided": two_sided,
        "step": step,
    }


def _symbol_from_z(z_num: int) -> str:
    if 1 <= z_num < len(_ATOMIC_SYMBOLS):
        return _ATOMIC_SYMBOLS[z_num]
    return "X"


def is_volumetric_file(path: str | Path) -> bool:
    """Return True if ``path`` looks like a Gaussian ``.cube`` or VASP volumetric file."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".cube", ".cub"):
        return True
    name_up = p.name.upper()
    if suf in (".json", ".png", ".jpg", ".jpeg", ".cif", ".xyz", ".extxyz", ".traj", ".vasp", ".data", ".lmp", ".blend"):
        return False
    for prefix in ("CHGCAR", "AECCAR0", "AECCAR1", "AECCAR2", "AECCAR", "LOCPOT", "ELFCAR", "PARCHG"):
        if name_up == prefix or name_up.startswith(prefix + ".") or name_up.startswith(prefix + "_"):
            return True
    if name_up == "CHG" or name_up.startswith("CHG.") or name_up.startswith("CHG_"):
        return True
    return False


def infer_volumetric_format(path: str | Path, fmt: str | None = None) -> str:
    """Infer normalized volumetric format (``cube``, ``chgcar``, ``aeccar``, ``locpot``, ``elfcar``, ``vasp``)."""
    raw = str(fmt or "auto").strip().lower()
    if raw and raw != "auto":
        if raw in ("cub", "cube"):
            return "cube"
        if raw in ("chgcar", "chg", "parchg"):
            return "chgcar"
        if raw in ("aeccar", "aeccar0", "aeccar1", "aeccar2"):
            return "aeccar"
        if raw == "locpot":
            return "locpot"
        if raw == "elfcar":
            return "elfcar"
        if raw == "vasp":
            name_up = Path(path).name.upper() if str(path or "").strip() else ""
            if name_up and name_up != "VASP":
                if "LOCPOT" in name_up:
                    return "locpot"
                if "ELFCAR" in name_up:
                    return "elfcar"
                if "AECCAR" in name_up:
                    return "aeccar"
                if (
                    "CHGCAR" in name_up
                    or "PARCHG" in name_up
                    or name_up == "CHG"
                    or name_up.startswith(("CHG.", "CHG_"))
                ):
                    return "chgcar"
            return "vasp"
        raise ValueError(f"Unsupported volumetric format {fmt!r}. Expected one of {ISO_FORMATS}.")
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".cube", ".cub"):
        return "cube"
    name_up = p.name.upper()
    if name_up.startswith("LOCPOT"):
        return "locpot"
    if name_up.startswith("ELFCAR"):
        return "elfcar"
    if name_up.startswith("AECCAR"):
        return "aeccar"
    if name_up.startswith("CHGCAR") or name_up == "CHG" or name_up.startswith("CHG.") or name_up.startswith("CHG_") or name_up.startswith("PARCHG"):
        return "chgcar"
    return "cube"


def _default_normalize_volume(fmt: str, normalize_volume: bool | None) -> bool:
    if normalize_volume is not None:
        return bool(normalize_volume)
    return fmt in ("chgcar", "aeccar")


def parse_cube_text(
    text: str,
    *,
    source_path: str = "",
    normalize_volume: bool | None = None,
) -> VolumetricGrid:
    """Parse Gaussian ``.cube`` volumetric text purely with Python stdlib + NumPy."""
    lines = text.splitlines()
    if len(lines) < 7:
        raise ValueError(f"Invalid .cube file {source_path or '<text>'}: fewer than 7 header lines.")

    comment1 = lines[0]
    comment2 = lines[1]
    castep_periodic = ("castep2cube" in comment2.lower()) or ("castep2cube" in comment1.lower())
    atmos_meta = comment1.strip() == "ATMOS volumetric grid"
    stored_norm = False
    stored_units: str | None = None
    stored_pbc: tuple[bool, bool, bool] | None = None
    if atmos_meta:
        m_norm = re.search(r"\bvolume_normalized\s+(True|False)\b", comment2)
        if m_norm:
            stored_norm = m_norm.group(1) == "True"
        m_units = re.search(r"\bunits\s+(\S+)", comment2)
        if m_units:
            stored_units = m_units.group(1)
        m_pbc = re.search(r"\bpbc\s+([01]{3})\b", comment2)
        if m_pbc:
            stored_pbc = (m_pbc.group(1)[0] == "1", m_pbc.group(1)[1] == "1", m_pbc.group(1)[2] == "1")

    axes_perm: list[int] = [0, 1, 2]
    m_loop = re.search(
        r"OUTER\s+LOOP\s*:\s*([XYZ]).*?MIDDLE\s+LOOP\s*:\s*([XYZ]).*?INNER\s+LOOP\s*:\s*([XYZ])",
        comment2,
        flags=re.IGNORECASE,
    )
    if m_loop:
        axes_perm = ["XYZ".index(m_loop.group(i).upper()) for i in (1, 2, 3)]
        if sorted(axes_perm) != [0, 1, 2]:
            axes_perm = [0, 1, 2]
    elif "OUTER LOOP" in comment2.upper():
        tokens_c2 = comment2.upper().split()
        parsed_axes: list[int] = []
        for tok in tokens_c2[2::3]:
            if tok and tok[0] in "XYZ":
                parsed_axes.append("XYZ".index(tok[0]))
        if len(parsed_axes) == 3 and sorted(parsed_axes) == [0, 1, 2]:
            axes_perm = parsed_axes

    hdr_toks = lines[2].split()
    if len(hdr_toks) < 4:
        raise ValueError(f"Invalid .cube header line 3: {lines[2]!r}")
    natoms_raw = int(hdr_toks[0])
    has_orbital_ids = natoms_raw < 0
    n_atoms = abs(natoms_raw)
    nval = int(hdr_toks[4]) if len(hdr_toks) >= 5 else 1
    if nval < 1:
        raise ValueError(f"Invalid .cube NVal={nval}; must be >= 1.")
    raw_origin = np.array([float(hdr_toks[1]), float(hdr_toks[2]), float(hdr_toks[3])], dtype=np.float64)

    raw_shape: list[int] = []
    step_vecs = np.zeros((3, 3), dtype=np.float64)
    cell = np.zeros((3, 3), dtype=np.float64)
    voxel_signs: list[int] = []

    for i in range(3):
        v_toks = lines[3 + i].split()
        if len(v_toks) < 4:
            raise ValueError(f"Invalid .cube voxel line {4 + i}: {lines[3 + i]!r}")
        n_raw = int(float(v_toks[0]))
        if n_raw == 0:
            raise ValueError(f"Invalid .cube voxel count 0 on axis {i}.")
        voxel_signs.append(1 if n_raw > 0 else -1)
        scale_i = BOHR_TO_ANGSTROM if n_raw > 0 else 1.0
        n_count = abs(n_raw)
        raw_shape.append(n_count)
        vec_i = np.array([float(v_toks[1]), float(v_toks[2]), float(v_toks[3])], dtype=np.float64) * scale_i
        step_vecs[i] = vec_i
        n_cell = (n_count - 1) if (castep_periodic and n_count > 1) else n_count
        cell[i] = n_cell * vec_i

    if len(set(voxel_signs)) > 1:
        raise ValueError(f"Mixed positive/negative voxel count signs in .cube header: {voxel_signs}.")
    coord_scale = BOHR_TO_ANGSTROM if voxel_signs[0] > 0 else 1.0
    origin = raw_origin * coord_scale

    idx = 6
    if len(lines) < idx + n_atoms:
        raise ValueError(f"Truncated .cube atom block: expected {n_atoms} atom lines.")

    symbols: list[str] = []
    positions = np.zeros((n_atoms, 3), dtype=np.float64)
    for ai in range(n_atoms):
        a_toks = lines[idx + ai].split()
        if len(a_toks) < 5:
            raise ValueError(f"Invalid .cube atom line {idx + ai + 1}: {lines[idx + ai]!r}")
        z_num = int(float(a_toks[0]))
        symbols.append(_symbol_from_z(z_num))
        positions[ai] = [float(a_toks[2]), float(a_toks[3]), float(a_toks[4])]
    positions *= coord_scale
    idx += n_atoms

    remainder_text = "\n".join(lines[idx:])
    orbital_ids: list[int] = []
    if has_orbital_ids:
        # Read NMO followed by NMO integer orbital identifiers before floating-point voxel data
        rem_toks = remainder_text.split()
        if not rem_toks:
            raise ValueError("Missing NMO orbital record in .cube file with negative NAtoms.")
        n_mo = int(float(rem_toks[0]))
        if n_mo < 0 or len(rem_toks) < 1 + n_mo:
            raise ValueError("Truncated orbital ID list in .cube file.")
        orbital_ids = [int(float(tok)) for tok in rem_toks[1 : 1 + n_mo]]
        data_tokens_text = " ".join(rem_toks[1 + n_mo :])
        raw_vals = np.fromstring(data_tokens_text, sep=" ", dtype=np.float64)
        if nval == 1 and n_mo > 1 and raw_vals.size == int(np.prod(raw_shape)) * n_mo:
            nval = n_mo
    else:
        raw_vals = np.fromstring(remainder_text, sep=" ", dtype=np.float64)

    expected_pts = int(raw_shape[0]) * int(raw_shape[1]) * int(raw_shape[2])
    expected_total = expected_pts * nval
    if raw_vals.size != expected_total:
        raise ValueError(
            f"Cube data length mismatch: expected {expected_total} values "
            f"({raw_shape[0]}x{raw_shape[1]}x{raw_shape[2]}x{nval}), got {raw_vals.size}."
        )
    if not np.all(np.isfinite(raw_vals)):
        raise ValueError("Cube volumetric data contains NaN or Inf values.")

    file_shape = (raw_shape[axes_perm[0]], raw_shape[axes_perm[1]], raw_shape[axes_perm[2]])
    inv_perm = tuple(int(k) for k in np.argsort(axes_perm))

    eff_norm = stored_norm if normalize_volume is None else bool(normalize_volume)
    v_cell = float(abs(np.linalg.det(cell)))
    if atmos_meta:
        if stored_units in ("e/A^3", "e"):
            unit_scaling = "vasp_charge_vol"
        elif stored_units in ("eV", "dimensionless"):
            unit_scaling = "potential_or_scalar"
        else:
            unit_scaling = "bohr_density"
    else:
        unit_scaling = "bohr_density"

    if eff_norm != stored_norm and unit_scaling == "vasp_charge_vol" and v_cell <= 1e-12:
        raise ValueError(f"Cannot normalize .cube volume with singular cell (|det|={v_cell}).")

    bohr3 = BOHR_TO_ANGSTROM ** 3
    data_blocks: dict[str, np.ndarray] = {}
    for val_i in range(nval):
        block = raw_vals[val_i::nval].reshape(file_shape)
        if axes_perm != [0, 1, 2]:
            block = np.transpose(block, inv_perm).copy()
        else:
            block = np.ascontiguousarray(block, dtype=np.float64)
        if castep_periodic:
            sx = slice(0, -1) if block.shape[0] > 1 else slice(None)
            sy = slice(0, -1) if block.shape[1] > 1 else slice(None)
            sz = slice(0, -1) if block.shape[2] > 1 else slice(None)
            block = np.ascontiguousarray(block[sx, sy, sz], dtype=np.float64)
        if eff_norm != stored_norm:
            if unit_scaling == "bohr_density":
                block = (block / bohr3) if eff_norm else (block * bohr3)
            elif unit_scaling == "vasp_charge_vol":
                block = (block / v_cell) if eff_norm else (block * v_cell)
        ch_name = f"mo_{orbital_ids[val_i]}" if val_i < len(orbital_ids) else ("total" if val_i == 0 else f"val_{val_i}")
        if val_i == 0 and ch_name != "total":
            data_blocks["total"] = block
        data_blocks[ch_name] = block

    pbc_grid = stored_pbc if stored_pbc is not None else ((True, True, True) if castep_periodic else (False, False, False))
    pbc_cell = pbc_grid
    if unit_scaling == "potential_or_scalar" and stored_units:
        units = stored_units
        eff_norm = stored_norm
    else:
        units = stored_units if (stored_units and eff_norm == stored_norm) else ("e/A^3" if eff_norm else "a.u.")
    return VolumetricGrid(
        symbols=symbols,
        positions=positions,
        cell=cell,
        pbc=pbc_cell,
        origin=origin,
        step_vecs=step_vecs,
        data_blocks=data_blocks,
        default_channel="total" if "total" in data_blocks else next(iter(data_blocks)),
        format="cube",
        pbc_grid=pbc_grid,
        units=units,
        volume_normalized=eff_norm,
        cell_volume=v_cell,
        source_path=source_path,
        metadata={
            "nval": nval,
            "orbital_ids": orbital_ids,
            "castep_periodic": castep_periodic,
            "atmos_meta": atmos_meta,
            "unit_scaling": unit_scaling,
        },
    )


_FORTRAN_3EXP_RE = re.compile(r"(\d)([+-]\d{3})")


def _read_vasp_float_block(lines: list[str], start_idx: int, n_vals: int) -> tuple[np.ndarray, int]:
    """Read exactly ``n_vals`` Fortran-ordered floats starting at ``start_idx`` using L2-resident chunks."""
    chunks: list[np.ndarray] = []
    collected = 0
    idx = start_idx
    n_lines = len(lines)
    chunk_lines = 2048

    def _parse_single_line(raw_line: str, line_no: int) -> np.ndarray:
        norm_line = _FORTRAN_3EXP_RE.sub(r"\1E\2", raw_line) if _FORTRAN_3EXP_RE.search(raw_line) else raw_line
        arr = np.fromstring(norm_line, sep=" ", dtype=np.float64)
        if arr.size == 0 or arr.size != len(norm_line.split()):
            raise ValueError(f"Invalid numeric token in VASP volumetric block at line {line_no}: {raw_line!r}")
        return arr

    def _fallback_parse_chunk(raw_slice: list[str], end_idx: int, aug_rel: int) -> None:
        nonlocal collected, idx
        for off, ln in enumerate(raw_slice):
            s_ln = ln.strip()
            if not s_ln:
                continue
            line_arr = _parse_single_line(s_ln, idx + off + 1)
            need = n_vals - collected
            if line_arr.size >= need:
                chunks.append(line_arr[:need])
                collected += need
                idx = idx + off + 1
                break
            chunks.append(line_arr)
            collected += line_arr.size
        if collected < n_vals and aug_rel >= 0:
            raise ValueError(f"Unexpected PAW augmentation header before {n_vals} grid floats completed.")
        if collected < n_vals:
            idx = end_idx

    while idx < n_lines and collected < n_vals:
        end_idx = min(n_lines, idx + chunk_lines)
        raw_slice = lines[idx:end_idx]
        joined = " ".join(raw_slice)
        # Fast SIMD guard before scanning lines for PAW augmentation header
        aug_rel = -1
        if "a" in joined or "A" in joined:
            for k, s_ln in enumerate(raw_slice):
                if ("a" in s_ln or "A" in s_ln) and "augmentation" in s_ln.lower():
                    aug_rel = k
                    break
            if aug_rel >= 0:
                raw_slice = raw_slice[:aug_rel]
                joined = " ".join(raw_slice)
        try:
            raw_bytes = joined.encode("ascii")
        except UnicodeEncodeError:
            _fallback_parse_chunk(raw_slice, end_idx, aug_rel)
            continue
        if len(raw_bytes) == 0:
            if aug_rel >= 0:
                raise ValueError(f"Unexpected PAW augmentation header before {n_vals} grid floats completed.")
            idx = end_idx
            continue
        b = np.frombuffer(raw_bytes, dtype=np.uint8)
        is_ws = (b == 32) | ((b >= 9) & (b <= 13))
        tok_count = int((~is_ws[0]) + np.count_nonzero(is_ws[:-1] & ~is_ws[1:]))
        if tok_count == 0:
            if aug_rel >= 0:
                raise ValueError(f"Unexpected PAW augmentation header before {n_vals} grid floats completed.")
            idx = end_idx
            continue
        is_digit = (b >= 48) & (b <= 57)
        is_sign = (b == 43) | (b == 45)
        has_fortran_3exp = bool(b.size >= 2 and np.any(is_digit[:-1] & is_sign[1:]))
        if has_fortran_3exp:
            norm_chunk, n_subs = _FORTRAN_3EXP_RE.subn(r"\1E\2", joined)
            if n_subs:
                b = np.frombuffer(norm_chunk.encode("ascii"), dtype=np.uint8)
                is_ws = (b == 32) | ((b >= 9) & (b <= 13))
                tok_count = int((~is_ws[0]) + np.count_nonzero(is_ws[:-1] & ~is_ws[1:]))
        else:
            norm_chunk = joined
        arr = np.fromstring(norm_chunk, sep=" ", dtype=np.float64)
        if arr.size != tok_count:
            _fallback_parse_chunk(raw_slice, end_idx, aug_rel)
            continue
        need = n_vals - collected
        if arr.size > need:
            # Advance idx precisely to the line containing the (need)-th float
            seen = 0
            new_idx = idx
            for off, ln in enumerate(raw_slice):
                c_ln = len(ln.split())
                seen += c_ln
                if seen >= need:
                    new_idx = idx + off + 1
                    break
            chunks.append(arr[:need])
            collected += need
            idx = new_idx
            break
        if aug_rel >= 0 and arr.size < need:
            raise ValueError(f"Unexpected PAW augmentation header before {n_vals} grid floats completed.")
        chunks.append(arr)
        collected += arr.size
        idx = (idx + aug_rel) if aug_rel >= 0 else end_idx
    if collected != n_vals:
        raise ValueError(f"Truncated VASP volumetric block: expected {n_vals} values, got {collected}.")
    flat = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    if not np.all(np.isfinite(flat)):
        raise ValueError("VASP volumetric block contains NaN or Inf values.")
    return flat, idx


def parse_vasp_grid_text(
    text: str,
    *,
    fmt: str = "chgcar",
    source_path: str = "",
    normalize_volume: bool | None = None,
) -> VolumetricGrid:
    """Parse VASP ``CHGCAR`` / ``CHG`` / ``AECCAR*`` / ``LOCPOT`` / ``ELFCAR`` / ``PARCHG`` text."""
    lines = text.splitlines()
    if len(lines) < 10:
        raise ValueError(f"Invalid VASP volumetric file {source_path or '<text>'}: too few lines.")

    scale_toks = lines[1].split()
    if not scale_toks:
        raise ValueError("Missing VASP POSCAR scale factor on line 2.")
    scale_vals = [float(t) for t in scale_toks[:3]]
    if any(not math.isfinite(sv) or sv == 0.0 for sv in scale_vals):
        raise ValueError(f"Invalid VASP POSCAR scale factor: {lines[1]!r}")

    cell_raw = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        toks = lines[2 + i].split()
        if len(toks) < 3:
            raise ValueError(f"Invalid VASP lattice line {3 + i}: {lines[2 + i]!r}")
        cell_raw[i] = [float(toks[0]), float(toks[1]), float(toks[2])]

    v_raw = float(abs(np.linalg.det(cell_raw)))
    if v_raw <= 1e-12 or not math.isfinite(v_raw):
        raise ValueError(f"Singular VASP lattice cell (|det|={v_raw}).")

    if len(scale_vals) == 3:
        if any(sv <= 0.0 for sv in scale_vals):
            raise ValueError(f"VASP 3-axis scale factors must be > 0, got {scale_vals!r}")
        scale_vec = np.asarray(scale_vals, dtype=np.float64)
        cell = cell_raw * scale_vec[None, :]
        cart_scale = scale_vec
    else:
        scale_raw = scale_vals[0]
        scale_eff = scale_raw if scale_raw > 0.0 else (abs(scale_raw) / v_raw) ** (1.0 / 3.0)
        cell = cell_raw * scale_eff
        cart_scale = scale_eff
    v_cell = float(abs(np.linalg.det(cell)))
    if v_cell <= 1e-12:
        raise ValueError(f"Singular scaled VASP lattice cell (|det|={v_cell}).")

    species_toks = lines[5].split()
    if not species_toks or all(tok.lstrip("+-").isdigit() for tok in species_toks):
        raise ValueError("VASP volumetric file requires VASP5 element symbol line on line 6.")
    count_toks = lines[6].split()
    if len(count_toks) != len(species_toks):
        raise ValueError(
            f"VASP species/count mismatch: {len(species_toks)} species vs {len(count_toks)} counts."
        )
    symbols: list[str] = []
    for sp, cnt_s in zip(species_toks, count_toks):
        cnt = int(cnt_s)
        if cnt < 0:
            raise ValueError(f"Negative atom count {cnt} for species {sp!r}.")
        sp_clean = sp.split("_", 1)[0].split("/", 1)[0]
        symbols.extend([sp_clean] * cnt)
    n_atoms = len(symbols)

    idx = 7
    if idx < len(lines) and lines[idx].strip().lower().startswith("s"):
        idx += 1  # Selective dynamics
    if idx >= len(lines):
        raise ValueError("Truncated VASP POSCAR coordinate mode line.")
    coord_mode = lines[idx].strip().lower()
    idx += 1
    is_cartesian = coord_mode.startswith("c") or coord_mode.startswith("k")
    is_direct = coord_mode.startswith("d")
    if not (is_cartesian or is_direct):
        raise ValueError(f"Unsupported VASP coordinate mode {coord_mode!r}; expected Direct or Cartesian.")

    if len(lines) < idx + n_atoms:
        raise ValueError(f"Truncated VASP atom coordinates: expected {n_atoms} lines.")
    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    for ai in range(n_atoms):
        c_toks = lines[idx + ai].split()
        if len(c_toks) < 3:
            raise ValueError(f"Invalid VASP coordinate line {idx + ai + 1}: {lines[idx + ai]!r}")
        coords[ai] = [float(c_toks[0]), float(c_toks[1]), float(c_toks[2])]
    idx += n_atoms
    positions = (coords * cart_scale) if is_cartesian else (coords @ cell)

    # Skip blank separator lines before NGX NGY NGZ
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    if idx >= len(lines):
        raise ValueError("Missing VASP FFT grid dimension line (NGX NGY NGZ).")
    dim_toks = lines[idx].split()
    if len(dim_toks) < 3:
        raise ValueError(f"Invalid VASP grid dimensions line: {lines[idx]!r}")
    ngx, ngy, ngz = int(dim_toks[0]), int(dim_toks[1]), int(dim_toks[2])
    if ngx < 1 or ngy < 1 or ngz < 1:
        raise ValueError(f"VASP grid dimensions must be >= 1, got {(ngx, ngy, ngz)}.")
    idx += 1

    n_grid = ngx * ngy * ngz
    blocks_raw: list[np.ndarray] = []
    flat0, idx = _read_vasp_float_block(lines, idx, n_grid)
    blocks_raw.append(np.ascontiguousarray(flat0.reshape((ngx, ngy, ngz), order="F"), dtype=np.float64))

    # Scan for spin / noncollinear blocks, skipping PAW augmentation occupancy blocks
    expected_dim_toks = [str(ngx), str(ngy), str(ngz)]
    n_lines = len(lines)
    in_aug = False
    while idx < n_lines and len(blocks_raw) < 4:
        s_line = lines[idx].strip()
        idx += 1
        if not s_line:
            continue
        if "augmentation" in s_line.lower():
            in_aug = True
            continue
        toks = s_line.split()
        if len(toks) == 3 and toks == expected_dim_toks:
            in_aug = False
            flat_k, idx = _read_vasp_float_block(lines, idx, n_grid)
            blocks_raw.append(np.ascontiguousarray(flat_k.reshape((ngx, ngy, ngz), order="F"), dtype=np.float64))
        elif in_aug:
            continue

    norm_fmt = infer_volumetric_format(source_path or fmt, fmt=fmt)
    eff_norm = _default_normalize_volume(norm_fmt, normalize_volume)
    scale_div = v_cell if eff_norm else 1.0
    blocks = [b / scale_div if eff_norm else b for b in blocks_raw]

    data_blocks: dict[str, np.ndarray] = {}
    if norm_fmt in ("locpot", "elfcar"):
        if len(blocks) == 1:
            data_blocks["total"] = blocks[0]
        elif len(blocks) == 2:
            data_blocks["up"] = blocks[0]
            data_blocks["down"] = blocks[1]
            data_blocks["diff"] = blocks[0] - blocks[1]
            data_blocks["total"] = blocks[0]
        else:
            data_blocks["total"] = blocks[0]
            for bi, blk in enumerate(blocks[1:], start=1):
                data_blocks[f"block_{bi}"] = blk
        units = "eV" if norm_fmt == "locpot" else "dimensionless"
    else:
        if len(blocks) == 1:
            data_blocks["total"] = blocks[0]
        elif len(blocks) == 2:
            data_blocks["total"] = blocks[0]
            data_blocks["spin"] = blocks[1]
            data_blocks["mag"] = blocks[1]
            data_blocks["diff"] = blocks[1]
            data_blocks["up"] = 0.5 * (blocks[0] + blocks[1])
            data_blocks["down"] = 0.5 * (blocks[0] - blocks[1])
        else:
            data_blocks["total"] = blocks[0]
            data_blocks["mx"] = blocks[1]
            data_blocks["my"] = blocks[2]
            data_blocks["mz"] = blocks[3]
        units = "e/A^3" if eff_norm else ("a.u." if norm_fmt == "vasp" else "e")

    step_vecs = np.vstack([
        cell[0] / float(ngx),
        cell[1] / float(ngy),
        cell[2] / float(ngz),
    ]).astype(np.float64)

    return VolumetricGrid(
        symbols=symbols,
        positions=positions,
        cell=cell,
        pbc=(True, True, True),
        origin=np.zeros(3, dtype=np.float64),
        step_vecs=step_vecs,
        data_blocks=data_blocks,
        default_channel="total",
        format=norm_fmt,
        pbc_grid=(True, True, True),
        units=units,
        volume_normalized=eff_norm,
        cell_volume=v_cell,
        source_path=source_path,
        metadata={
            "n_blocks": len(blocks),
            "has_spin_diff": len(blocks) >= 2,
            "unit_scaling": "potential_or_scalar" if norm_fmt in ("locpot", "elfcar") else "vasp_charge_vol",
        },
    )


def load_volumetric_grid(
    path: str | Path,
    *,
    fmt: str = "auto",
    normalize_volume: bool | None = None,
) -> VolumetricGrid:
    """Load a Gaussian ``.cube`` or VASP volumetric grid file into ``VolumetricGrid``."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Volumetric file not found: {p}")
    norm_fmt = infer_volumetric_format(p, fmt=fmt)
    text = p.read_text(encoding="utf-8", errors="replace")
    if norm_fmt == "cube":
        return parse_cube_text(text, source_path=str(p), normalize_volume=normalize_volume)
    return parse_vasp_grid_text(text, fmt=norm_fmt, source_path=str(p), normalize_volume=normalize_volume)


def _empty_mesh(sign: int) -> dict[str, Any]:
    return {
        "vertices": np.empty((0, 3), dtype=np.float32),
        "normals": np.empty((0, 3), dtype=np.float32),
        "faces": np.empty((0, 3), dtype=np.uint32),
        "sign": int(sign),
    }


def extract_isosurface_mesh(
    data: np.ndarray,
    isovalue: float,
    *,
    origin: np.ndarray | list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    step_vecs: np.ndarray | None = None,
    pbc_grid: tuple[bool, bool, bool] | list[bool] = (False, False, False),
    step: int | None = None,
    stride: int | None = None,
    downsample: int | None = None,
) -> dict[str, Any]:
    """Extract a single indexed triangle mesh via vectorized Lorensen-Cline Marching Cubes.

    Normals point strictly outward from the extracted lobe (toward ``data < isovalue``
    for positive levels and toward ``data > isovalue`` for negative levels).
    """
    iso = float(isovalue)
    if not math.isfinite(iso) or iso == 0.0:
        raise ValueError(f"Isovalue must be finite and non-zero, got {isovalue!r}.")

    eff_step = 1
    if downsample is not None:
        eff_step = int(downsample)
    if step is not None:
        eff_step = int(step)
    if stride is not None:
        eff_step = int(stride)
    if eff_step < 1:
        raise ValueError(f"Marching cubes stride/step must be >= 1, got {eff_step}.")

    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D volumetric grid, got shape {arr.shape}.")
    if arr.size == 0:
        return _empty_mesh(1 if iso > 0.0 else -1)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Volumetric grid contains NaN or Inf values.")

    orig_arr = np.asarray(origin, dtype=np.float64).reshape((3,))
    if step_vecs is None:
        sv_orig = np.eye(3, dtype=np.float64)
    else:
        sv_orig = np.asarray(step_vecs, dtype=np.float64).reshape((3, 3))
    sv = sv_orig * float(eff_step)

    orig_shape = arr.shape
    if eff_step > 1:
        arr = arr[::eff_step, ::eff_step, ::eff_step]
    sub_shape = arr.shape

    pbc_t = tuple(bool(pbc_grid[k]) if k < len(pbc_grid) else False for k in range(3))
    pad_spec = tuple((0, 1) if (pbc_t[k] and sub_shape[k] >= 2) else (0, 0) for k in range(3))
    if any(p[1] > 0 for p in pad_spec):
        arr = np.pad(arr, pad_spec, mode="wrap")

    nx, ny, nz = arr.shape
    if nx < 2 or ny < 2 or nz < 2:
        return _empty_mesh(1 if iso > 0.0 else -1)

    sign = 1 if iso > 0.0 else -1
    work = arr if sign > 0 else -arr
    level = abs(iso)

    field_min = float(np.min(work))
    field_max = float(np.max(work))
    if level <= field_min or level > field_max:
        # Check boundary equality strictly: below = work < level
        if not (field_min < level <= field_max) and not (field_min <= level < field_max):
            return _empty_mesh(sign)

    # Bit k set when corner k has work < level: Bourke's TRI_TABLE produces
    # (p1 - p0) x (p2 - p0) pointing toward `work < level` (outward from lobe).
    below_u8 = (work < level).view(np.uint8)
    cube_idx = below_u8[:-1, :-1, :-1].copy()
    tmp_u8 = np.empty_like(cube_idx)
    for bit_i, s_slice in enumerate(
        (
            below_u8[1:, :-1, :-1],
            below_u8[1:, 1:, :-1],
            below_u8[:-1, 1:, :-1],
            below_u8[:-1, :-1, 1:],
            below_u8[1:, :-1, 1:],
            below_u8[1:, 1:, 1:],
            below_u8[:-1, 1:, 1:],
        ),
        start=1,
    ):
        np.left_shift(s_slice, bit_i, out=tmp_u8)
        cube_idx |= tmp_u8

    _cx, cy, cz = nx - 1, ny - 1, nz - 1
    act_flat = np.flatnonzero((cube_idx != 0) & (cube_idx != 255))
    n_act = int(act_flat.size)
    if n_act == 0:
        return _empty_mesh(sign)

    act_codes = cube_idx.ravel()[act_flat]
    rem_c, az = np.divmod(act_flat.astype(np.int64, copy=False), cz)
    ax, ay = np.divmod(rem_c, cy)

    tri_slots = _TRI_SLOTS[act_codes]  # (n_act, 5, 3)
    tri_mask = _TRI_VALID[act_codes]  # (n_act, 5)
    tri_edges = tri_slots[tri_mask].astype(np.int64, copy=False)  # (n_tri, 3)
    n_tri = int(tri_edges.shape[0])
    if n_tri == 0:
        return _empty_mesh(sign)

    counts = _TRI_COUNTS[act_codes]
    tri_vox_idx = np.repeat(np.arange(n_act, dtype=np.int64), counts)

    vx = ax[tri_vox_idx][:, None]
    vy = ay[tri_vox_idx][:, None]
    vz = az[tri_vox_idx][:, None]

    off_xyz = _EDGE_OFFSET_XYZ[tri_edges]  # (n_tri, 3, 3)
    gx = vx + off_xyz[:, :, 0]
    gy = vy + off_xyz[:, :, 1]
    gz = vz + off_xyz[:, :, 2]
    e_axis = _EDGE_AXIS[tri_edges]  # (n_tri, 3)

    flat_keys = (((gx * ny + gy) * nz + gz) * 3 + e_axis).ravel()
    total_edge_slots = int(nx) * int(ny) * int(nz) * 3
    if total_edge_slots <= 32_000_000:
        mark = np.zeros(total_edge_slots, dtype=bool)
        mark[flat_keys] = True
        uniq_keys = np.flatnonzero(mark)
        lut = np.empty(total_edge_slots, dtype=np.int32)
        lut[uniq_keys] = np.arange(uniq_keys.size, dtype=np.int32)
        inv_idx = lut[flat_keys]
    else:
        uniq_keys, inv_idx = np.unique(flat_keys, return_inverse=True)
    n_verts = int(uniq_keys.size)

    u_rem, u_axis = np.divmod(uniq_keys, 3)
    u_rem2, u_gz = np.divmod(u_rem, nz)
    u_gx, u_gy = np.divmod(u_rem2, ny)

    u_gx2 = u_gx + (u_axis == 0).astype(np.int64)
    u_gy2 = u_gy + (u_axis == 1).astype(np.int64)
    u_gz2 = u_gz + (u_axis == 2).astype(np.int64)

    v0 = work[u_gx, u_gy, u_gz]
    v1 = work[u_gx2, u_gy2, u_gz2]
    dv = v1 - v0
    safe_dv = np.where(np.abs(dv) > 1e-15, dv, 1.0)
    t = np.where(np.abs(dv) > 1e-15, (level - v0) / safe_dv, 0.5)
    t = np.clip(t, 0.0, 1.0)

    p_grid = np.empty((n_verts, 3), dtype=np.float64)
    p_grid[:, 0] = u_gx + t * (u_axis == 0)
    p_grid[:, 1] = u_gy + t * (u_axis == 1)
    p_grid[:, 2] = u_gz + t * (u_axis == 2)

    if eff_step > 1:
        step_f = float(eff_step)
        for ax_k in range(3):
            if pad_spec[ax_k][1] > 0:
                last_sub = float(sub_shape[ax_k] - 1)
                last_orig = last_sub * step_f
                wrap_span = float(orig_shape[ax_k]) - last_orig
                c_k = p_grid[:, ax_k]
                p_grid[:, ax_k] = np.where(
                    c_k <= last_sub,
                    c_k * step_f,
                    last_orig + (c_k - last_sub) * wrap_span,
                )
            else:
                p_grid[:, ax_k] *= step_f

    p_cart = orig_arr + p_grid @ sv_orig
    faces = inv_idx.reshape((n_tri, 3)).astype(np.uint32, copy=False)

    det_m = float(np.linalg.det(sv))
    if det_m < 0.0:
        faces = faces[:, [0, 2, 1]]

    f0 = faces[:, 0]
    f1 = faces[:, 1]
    f2 = faces[:, 2]
    e1 = p_cart[f1] - p_cart[f0]
    e2 = p_cart[f2] - p_cart[f0]
    face_cross = np.cross(e1, e2)
    area2 = np.sum(face_cross * face_cross, axis=1)
    h2 = max(1e-24, float(np.mean(np.sum(sv * sv, axis=1))))
    area2_eps = (1e-12 * h2) ** 2
    valid_tri = area2 > area2_eps
    if not np.all(valid_tri):
        faces = faces[valid_tri]
        face_cross = face_cross[valid_tri]
        if faces.shape[0] == 0:
            return _empty_mesh(sign)

    # Compact unused vertices if degenerate triangles were dropped
    if faces.shape[0] != n_tri:
        used_mask = np.zeros(n_verts, dtype=bool)
        used_mask[faces.ravel()] = True
        if not np.all(used_mask):
            remap = np.full(n_verts, -1, dtype=np.int64)
            used_idx = np.flatnonzero(used_mask)
            remap[used_idx] = np.arange(used_idx.size, dtype=np.int64)
            p_cart = p_cart[used_idx]
            faces = remap[faces].astype(np.uint32, copy=False)
            n_verts = int(p_cart.shape[0])

    # Accumulate area-weighted Cartesian vertex normals via fast bincount
    v_norms = np.zeros((n_verts, 3), dtype=np.float64)
    f0 = faces[:, 0]
    f1 = faces[:, 1]
    f2 = faces[:, 2]
    for k in range(3):
        fc_k = face_cross[:, k]
        v_norms[:, k] = (
            np.bincount(f0, weights=fc_k, minlength=n_verts)
            + np.bincount(f1, weights=fc_k, minlength=n_verts)
            + np.bincount(f2, weights=fc_k, minlength=n_verts)
        )
    n_lens = np.linalg.norm(v_norms, axis=1, keepdims=True)
    v_norms = np.where(n_lens > 1e-12, v_norms / np.maximum(n_lens, 1e-12), np.array([0.0, 0.0, 1.0]))

    return {
        "vertices": np.ascontiguousarray(p_cart, dtype=np.float32),
        "normals": np.ascontiguousarray(v_norms, dtype=np.float32),
        "faces": np.ascontiguousarray(faces, dtype=np.uint32),
        "sign": int(sign),
    }


def resolve_effective_isovalue(
    grid: VolumetricGrid,
    spec: dict[str, Any] | None = None,
) -> float:
    """Resolve an explicit non-zero isovalue or derive a valid non-zero default from ``grid``."""
    cfg = spec if isinstance(spec, dict) else {}
    if cfg.get("isovalue") is not None:
        raw_iso = float(cfg["isovalue"])
        if not math.isfinite(raw_iso) or raw_iso == 0.0:
            raise ValueError(f"Isosurface 'isovalue' must be finite and non-zero, got {raw_iso!r}.")
        return raw_iso

    channel = str(cfg.get("source") or "").strip() or None
    norm_vol = cfg.get("normalize_volume")
    scalar_data = grid.get_data(channel=channel, normalize_volume=norm_vol)
    if scalar_data.size == 0:
        raise ValueError("Cannot derive default isovalue from an empty volumetric grid.")
    d_min = float(np.min(scalar_data))
    d_max = float(np.max(scalar_data))
    max_abs = max(abs(d_min), abs(d_max))
    if not (math.isfinite(d_min) and math.isfinite(d_max)) or max_abs <= 1e-15 or d_max <= d_min:
        raise ValueError(
            "Volumetric grid has zero or constant scalar signal; specify an explicit non-zero --isovalue."
        )
    summary = grid.to_summary_dict(channel=channel, normalize_volume=norm_vol)
    sug = abs(float(summary.get("suggested_isovalue", 0.0)))
    if not math.isfinite(sug) or sug <= 1e-15 or sug >= max_abs:
        sug = 0.5 * max_abs
    if d_max <= 0.0 and d_min < 0.0:
        return -sug
    return sug


def select_style_iso_specs(style_iso_raw: Any) -> tuple[bool, list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize ``style['isosurfaces']`` into ``(any_enabled, all_specs, enabled_specs)``."""
    if isinstance(style_iso_raw, list):
        all_specs = [s for s in style_iso_raw if isinstance(s, dict)]
    elif isinstance(style_iso_raw, dict):
        all_specs = [style_iso_raw]
    else:
        all_specs = []
    if not all_specs:
        return True, [], []
    enabled_specs = [s for s in all_specs if bool(s.get("enabled", True))]
    return bool(enabled_specs), all_specs, enabled_specs


def apply_iso_spec_overrides(
    dec_im: dict[str, Any],
    all_specs: list[dict[str, Any]],
    enabled_specs: list[dict[str, Any]],
    *,
    include_rim: bool = True,
) -> dict[str, Any]:
    """Apply matching style overrides onto a decoded isosurface mesh dict."""
    if not enabled_specs:
        return dec_im
    chosen: dict[str, Any] | None = None
    raw_si = dec_im.get("spec_index")
    if isinstance(raw_si, int) and 0 <= raw_si < len(all_specs) and bool(all_specs[raw_si].get("enabled", True)):
        chosen = all_specs[raw_si]
    if chosen is None:
        chosen = enabled_specs[0]
    resolved = resolve_iso_style_params(chosen)
    sign_i = int(dec_im.get("sign", 1))
    if "pos_color" in chosen or "color_pos" in chosen:
        if sign_i > 0:
            dec_im["color"] = resolved["pos_color"]
    if "neg_color" in chosen or "color_neg" in chosen:
        if sign_i < 0:
            dec_im["color"] = resolved["neg_color"]
    if "alpha" in chosen:
        dec_im["alpha"] = float(resolved["alpha"])
    if "style" in chosen or "finish" in chosen:
        keys_st = (
            "style",
            "roughness",
            "metallic",
            "specular",
            "ior",
            "transmission_weight",
            "coat_weight",
            "coat_roughness",
            "alpha_scale",
        )
        for k_st in keys_st:
            dec_im[k_st] = resolved[k_st]
        if include_rim:
            dec_im["rim_strength"] = resolved["rim_strength"]
    if "transparent_shadow" in chosen:
        dec_im["transparent_shadow"] = bool(resolved["transparent_shadow"])
    if "two_sided" in chosen:
        dec_im["two_sided"] = bool(resolved["two_sided"])
    return dec_im


def extract_isosurfaces_from_grid(
    grid: VolumetricGrid,
    spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Extract positive and/or negative isosurface mesh payloads from a ``VolumetricGrid``."""
    cfg = spec if isinstance(spec, dict) else {}
    if not bool(cfg.get("enabled", True)):
        return []
    raw_iso = resolve_effective_isovalue(grid, cfg)

    resolved = resolve_iso_style_params(cfg)
    channel = str(cfg.get("source") or "").strip() or None
    norm_vol = cfg.get("normalize_volume")
    scalar_data = grid.get_data(channel=channel, normalize_volume=norm_vol)

    levels = [abs(raw_iso), -abs(raw_iso)] if resolved["dual"] else [raw_iso]
    meshes: list[dict[str, Any]] = []
    for lvl in levels:
        raw_m = extract_isosurface_mesh(
            scalar_data,
            lvl,
            origin=grid.origin,
            step_vecs=grid.step_vecs,
            pbc_grid=grid.pbc_grid,
            step=resolved["step"],
        )
        if raw_m["faces"].shape[0] == 0:
            continue
        sign = int(raw_m["sign"])
        color = resolved["pos_color"] if sign > 0 else resolved["neg_color"]
        meshes.append({
            "vertices": raw_m["vertices"],
            "normals": raw_m["normals"],
            "faces": raw_m["faces"],
            "sign": sign,
            "isovalue": float(lvl),
            "color": color,
            "alpha": float(resolved["alpha"]),
            "style": str(resolved["style"]),
            "roughness": float(resolved["roughness"]),
            "metallic": float(resolved["metallic"]),
            "specular": float(resolved["specular"]),
            "ior": float(resolved["ior"]),
            "transmission_weight": float(resolved["transmission_weight"]),
            "coat_weight": float(resolved["coat_weight"]),
            "coat_roughness": float(resolved["coat_roughness"]),
            "rim_strength": float(resolved["rim_strength"]),
            "alpha_scale": float(resolved["alpha_scale"]),
            "transparent_shadow": bool(resolved["transparent_shadow"]),
            "two_sided": bool(resolved["two_sided"]),
            "channel": channel or grid.default_channel,
        })
    return meshes


def encode_isosurface_mesh_payload(
    mesh: dict[str, Any],
    *,
    b64_threshold_verts: int = 512,
) -> dict[str, Any]:
    """Encode an extracted isosurface mesh into a compact JSON-serializable dict."""
    verts = np.ascontiguousarray(mesh["vertices"], dtype=np.float32)
    norms = np.ascontiguousarray(mesh["normals"], dtype=np.float32)
    faces = np.ascontiguousarray(mesh["faces"], dtype=np.uint32)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"Invalid isosurface vertices shape {verts.shape}.")
    if norms.shape != verts.shape:
        raise ValueError(f"Isosurface normals shape {norms.shape} != vertices shape {verts.shape}.")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"Invalid isosurface faces shape {faces.shape}.")
    if faces.size > 0 and int(np.max(faces)) >= int(verts.shape[0]):
        raise ValueError("Isosurface face index exceeds vertex count.")

    out: dict[str, Any] = {
        "sign": int(mesh.get("sign", 1)),
        "isovalue": float(mesh.get("isovalue", 0.02)),
        "color": str(mesh.get("color", DEFAULT_ISO_POS_COLOR)),
        "alpha": float(mesh.get("alpha", DEFAULT_ISO_ALPHA)),
        "style": str(mesh.get("style", "translucent")),
        "roughness": float(mesh.get("roughness", 0.35)),
        "metallic": float(mesh.get("metallic", 0.0)),
        "specular": float(mesh.get("specular", 0.40)),
        "ior": float(mesh.get("ior", 1.45)),
        "transmission_weight": float(mesh.get("transmission_weight", 0.0)),
        "coat_weight": float(mesh.get("coat_weight", 0.0)),
        "coat_roughness": float(mesh.get("coat_roughness", 0.10)),
        "rim_strength": float(mesh.get("rim_strength", 0.35)),
        "alpha_scale": float(mesh.get("alpha_scale", 1.0)),
        "transparent_shadow": bool(mesh.get("transparent_shadow", True)),
        "two_sided": bool(mesh.get("two_sided", True)),
        "vertex_count": int(verts.shape[0]),
        "face_count": int(faces.shape[0]),
    }
    if "channel" in mesh and mesh["channel"]:
        out["channel"] = str(mesh["channel"])
    if "spec_index" in mesh and mesh["spec_index"] is not None:
        out["spec_index"] = int(mesh["spec_index"])

    if int(verts.shape[0]) > int(b64_threshold_verts):
        out["encoding"] = "b64_f32_u32"
        out["vertices_b64"] = base64.b64encode(verts.astype("<f4", copy=False).tobytes()).decode("ascii")
        out["normals_b64"] = base64.b64encode(norms.astype("<f4", copy=False).tobytes()).decode("ascii")
        out["faces_b64"] = base64.b64encode(faces.astype("<u4", copy=False).tobytes()).decode("ascii")
    else:
        out["vertices"] = verts.tolist()
        out["normals"] = norms.tolist()
        out["faces"] = faces.tolist()
    return out


def decode_isosurface_mesh_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Decode a compact JSON mesh payload (plain lists or ``b64_f32_u32``) into NumPy arrays."""
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict for isosurface mesh payload, got {type(payload).__name__}.")
    if payload.get("encoding") == "b64_f32_u32" or "vertices_b64" in payload:
        n_verts = int(payload["vertex_count"])
        n_faces = int(payload["face_count"])
        verts = np.frombuffer(base64.b64decode(payload["vertices_b64"]), dtype="<f4").reshape((n_verts, 3)).astype(np.float32, copy=True)
        norms = np.frombuffer(base64.b64decode(payload["normals_b64"]), dtype="<f4").reshape((n_verts, 3)).astype(np.float32, copy=True)
        faces = np.frombuffer(base64.b64decode(payload["faces_b64"]), dtype="<u4").reshape((n_faces, 3)).astype(np.uint32, copy=True)
    else:
        verts = np.asarray(payload.get("vertices", []), dtype=np.float32).reshape((-1, 3))
        faces = np.asarray(payload.get("faces", []), dtype=np.uint32).reshape((-1, 3))
        raw_norms = payload.get("normals")
        if raw_norms is not None and len(raw_norms) == len(verts):
            norms = np.asarray(raw_norms, dtype=np.float32).reshape((-1, 3))
        else:
            norms = _compute_vertex_normals_from_faces(verts, faces)

    if not np.all(np.isfinite(verts)) or not np.all(np.isfinite(norms)):
        raise ValueError("Decoded isosurface mesh contains non-finite vertices or normals.")
    if faces.size > 0 and int(np.max(faces)) >= int(verts.shape[0]):
        raise ValueError("Decoded isosurface face index exceeds vertex count.")

    out = dict(payload)
    out["vertices"] = np.ascontiguousarray(verts, dtype=np.float32)
    out["normals"] = np.ascontiguousarray(norms, dtype=np.float32)
    out["faces"] = np.ascontiguousarray(faces, dtype=np.uint32)
    return out


def _compute_vertex_normals_from_faces(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n_verts = int(verts.shape[0])
    if n_verts == 0 or faces.shape[0] == 0:
        return np.zeros((n_verts, 3), dtype=np.float32)
    v64 = verts.astype(np.float64, copy=False)
    f0 = faces[:, 0]
    f1 = faces[:, 1]
    f2 = faces[:, 2]
    cross = np.cross(v64[f1] - v64[f0], v64[f2] - v64[f0])
    v_norms = np.zeros((n_verts, 3), dtype=np.float64)
    for k in range(3):
        fc_k = cross[:, k]
        v_norms[:, k] = (
            np.bincount(f0, weights=fc_k, minlength=n_verts)
            + np.bincount(f1, weights=fc_k, minlength=n_verts)
            + np.bincount(f2, weights=fc_k, minlength=n_verts)
        )
    lens = np.linalg.norm(v_norms, axis=1, keepdims=True)
    v_norms = np.where(lens > 1e-12, v_norms / np.maximum(lens, 1e-12), np.array([0.0, 0.0, 1.0]))
    return np.ascontiguousarray(v_norms, dtype=np.float32)


def tile_isosurface_meshes(
    encoded_meshes: list[dict[str, Any]],
    cell: np.ndarray | list[list[float]],
    replicate: tuple[float, float, float] = (1, 1, 1),
    boundary: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | None = None,
    origin: np.ndarray | list[float] | tuple[float, float, float] | None = None,
) -> list[dict[str, Any]]:
    """Replicate compact isosurface meshes across an integer supercell or VESTA fractional boundary."""
    if not encoded_meshes:
        return []
    if boundary is not None:
        bounds = tuple((float(b[0]), float(b[1])) for b in boundary)
    else:
        bounds = (
            (0.0, float(replicate[0])),
            (0.0, float(replicate[1])),
            (0.0, float(replicate[2])),
        )
    if all(abs(lo) <= 1e-9 and abs(hi - 1.0) <= 1e-9 for lo, hi in bounds):
        return [dict(m) for m in encoded_meshes]

    int_axes = [
        (abs(lo) <= 1e-9 and hi >= 1.0 - 1e-9 and abs(hi - round(hi)) <= 1e-9)
        for lo, hi in bounds
    ]
    cell_mat = np.asarray(cell, dtype=np.float64).reshape((3, 3))
    orig_vec = (
        np.asarray(origin, dtype=np.float64).reshape((3,))
        if origin is not None
        else np.zeros(3, dtype=np.float64)
    )
    shift_ranges: list[range] = []
    for ax, (lo, hi) in enumerate(bounds):
        if int_axes[ax]:
            shift_ranges.append(range(int(round(hi))))
        else:
            k_min = int(math.floor(lo - 1e-6))
            k_max = int(math.ceil(hi + 1e-6)) - 1
            if k_max < k_min:
                k_max = k_min
            shift_ranges.append(range(k_min, k_max + 1))

    shifts = np.array(
        [
            ix * cell_mat[0] + iy * cell_mat[1] + iz * cell_mat[2]
            for ix in shift_ranges[0]
            for iy in shift_ranges[1]
            for iz in shift_ranges[2]
        ],
        dtype=np.float32,
    )
    if shifts.size == 0:
        return []
    n_rep = int(shifts.shape[0])
    need_clip = not all(int_axes)
    det = float(np.linalg.det(cell_mat)) if need_clip else 0.0
    inv_cell = np.linalg.inv(cell_mat) if (need_clip and abs(det) > 1e-12) else None

    out: list[dict[str, Any]] = []
    for raw_m in encoded_meshes:
        m = decode_isosurface_mesh_payload(raw_m)
        v0 = m["vertices"]
        n0 = m["normals"]
        f0 = m["faces"]
        nv = int(v0.shape[0])
        if nv == 0 or f0.shape[0] == 0:
            continue
        rep_v = (v0[None, :, :] + shifts[:, None, :]).reshape((-1, 3))
        rep_n = np.tile(n0, (n_rep, 1))
        offsets = (np.arange(n_rep, dtype=np.uint32) * np.uint32(nv))[:, None, None]
        rep_f = (f0[None, :, :] + offsets).reshape((-1, 3))
        if need_clip and inv_cell is not None and rep_f.shape[0] > 0:
            tri_c = (rep_v[rep_f[:, 0]] + rep_v[rep_f[:, 1]] + rep_v[rep_f[:, 2]]) * (1.0 / 3.0)
            frac_c = (tri_c.astype(np.float64) - orig_vec[None, :]) @ inv_cell
            mask = np.ones(rep_f.shape[0], dtype=bool)
            for ax, (lo, hi) in enumerate(bounds):
                if not int_axes[ax]:
                    mask &= (frac_c[:, ax] >= lo - 1e-4) & (frac_c[:, ax] <= hi + 1e-4)
            if not np.any(mask):
                continue
            if not np.all(mask):
                kept_f = rep_f[mask]
                used_v, inv_idx = np.unique(kept_f.reshape(-1), return_inverse=True)
                rep_v = rep_v[used_v]
                rep_n = rep_n[used_v]
                rep_f = inv_idx.astype(np.uint32).reshape((-1, 3))
        tiled = dict(m)
        tiled["vertices"] = np.ascontiguousarray(rep_v, dtype=np.float32)
        tiled["normals"] = np.ascontiguousarray(rep_n, dtype=np.float32)
        tiled["faces"] = np.ascontiguousarray(rep_f, dtype=np.uint32)
        out.append(encode_isosurface_mesh_payload(tiled))
    return out


def compute_two_sided_layer_alpha(alpha: float, two_sided: bool = True) -> float:
    """Convert visual blob opacity to per-layer alpha so two-sided shells don't over-darken."""
    a = max(0.0, min(1.0, float(alpha)))
    if not two_sided or a >= 0.999:
        return a
    return 1.0 - math.sqrt(max(0.0, 1.0 - a))
