"""Welcome-screen emblem: the 4-atom Ru-O-N-H showcase, its finish/representation cycle, and baked frames.

Uses ATMOS's default palette (``styles/default.json`` + Jmol fallback) with no custom color or
material overrides: central ``Ru`` (metal) with ``O``, ``N``, ``H`` (nonmetals) reproduces the
4-color emblem naturally and lets ``atmos_signature`` pair brushed metal with haze automatically,
while moderating the Ru:H radius ratio (0.90:0.52 = 1.73x) for a balanced emblem silhouette.
Frames are rendered once in Blender Cycles by ``tools/render_welcome_emblem.py`` and shipped in
``atmos_studio/assets/welcome/``, so the app never launches Blender at startup. When the baked
frames are missing, the GUI falls back to its software sprite renderer.

Pure stdlib + ``atmos_studio.finishes`` so both the Qt GUI and Blender's Python can import it.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

from atmos_studio.finishes import apply_finish_to_material_dict

# (finish key, representation); one segment per Finish Gallery finish, in gallery order
WELCOME_SEGMENTS: tuple[tuple[str, str], ...] = (
    ("studio", "ball_and_stick"),
    ("clay", "ball_and_stick"),
    ("metallic", "vdw"),
    ("glossy", "licorice"),
    ("atmos_frosted", "vdw"),
    ("atmos_haze", "licorice"),
    ("atmos_ink", "ball_and_stick"),
    ("atmos_signature", "vdw"),
)
FRAMES_PER_SEGMENT = 12
N_WELCOME_FRAMES = FRAMES_PER_SEGMENT * len(WELCOME_SEGMENTS)

# Camera shared by the Cycles bake and the software fallback
WELCOME_TARGET: tuple[float, float, float] = (0.0, 0.0, 0.25)
WELCOME_ORTHO_SCALE = 6.5
WELCOME_ELEVATION_DEG = 20.0
WELCOME_AZIMUTH0_DEG = 35.0
WELCOME_FRAME_PX = 320

ASSET_SUBDIR = "welcome"
FRAME_NAME = "emblem_{k:02d}.png"

# Balanced Ru > O > N > H radii (compressing raw 3.5x Ru:H ratio to 1.73x while preserving hierarchy)
_EMBLEM_BS_RADII: dict[str, float] = {"Ru": 0.90, "O": 0.68, "N": 0.66, "H": 0.52}
_EMBLEM_VDW_RADII: dict[str, float] = {el: round(r * 1.45, 3) for el, r in _EMBLEM_BS_RADII.items()}

# Ru-O (2.05 A), Ru-N (2.08 A), Ru-H (1.88 A) in the iconic 3-leg emblem pose
_STRUCTURE: dict[str, Any] = {
    "schema_version": 1,
    "source": "welcome_live",
    "symbols": ["Ru", "O", "N", "H"],
    "positions": [
        [0.0, 0.0, 0.0],
        [-0.564, -0.401, 1.930],
        [1.325, -1.325, -0.903],
        [-1.022, 1.315, -0.872],
    ],
    "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
    "pbc": [False, False, False],
    "has_cell": False,
    "origin": [0.0, 0.0, 0.0],
}

_BASE_STYLE: dict[str, Any] = {
    "schema_version": "1.0",
    "material": {
        "roughness": 0.28,
        "specular": 0.55,
        "metallic": 0.05,
        "coat_weight": 0.05,
        "subsurface_weight": 0.02,
        "ao_factor": 0.14,
    },
    "atom_mesh": {"segments": 28, "ring_count": 14, "smooth": True},
    "bonds": {
        "enabled": True,
        "mode": "table",
        "color_mode": "bicolor",
        "bicolor_split": "surface",
        "radius": 0.16,
        "segments": 16,
        "smooth": True,
        "cutoffs": {"Ru-O": 2.5, "Ru-N": 2.6, "Ru-H": 2.1},
    },
    "cell": {"enabled": False},
    "lighting": {
        "sun": {"energy": 2.4, "rotation_deg": [38.0, -22.0, 32.0]},
        "fill": {"energy": 160.0, "size": 16.0, "distance": 11.0, "elevation_deg": 24.0, "azimuth_deg": -52.0},
        "rim": {"energy": 85.0, "size": 12.0, "distance": 12.0, "elevation_deg": -12.0, "azimuth_deg": 195.0},
    },
    "world": {"strength": 0.55, "color": [0.9, 0.92, 0.95, 1.0]},
    "camera": {"margin": 1.06, "default_resolution": [260, 260]},
    "render": {"samples": 8, "film_transparent": True},
}


def _default_style_elements() -> dict[str, Any]:
    """Load the ``elements`` block from ATMOS's bundled ``styles/default.json``."""
    meipass = getattr(sys, "_MEIPASS", None)
    candidates: list[Path] = []
    if getattr(sys, "frozen", False) and meipass:
        candidates.append(Path(meipass) / "atmos_studio" / "styles" / "default.json")
    candidates.append(Path(__file__).resolve().parent / "styles" / "default.json")
    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            return copy.deepcopy(data["elements"])
    raise FileNotFoundError(f"Bundled default.json not found in {candidates}")


def welcome_structure() -> dict[str, Any]:
    """Neutral structure dict of the 4-atom Ru-O-N-H emblem."""
    return copy.deepcopy(_STRUCTURE)


def welcome_segment_structures() -> list[dict[str, Any]]:
    """Structure per segment; Ru is a true metal and O/N/H are nonmetals, so Signature needs no override."""
    return [welcome_structure() for _ in WELCOME_SEGMENTS]


def _apply_representation(style: dict[str, Any], representation: str) -> None:
    if representation == "licorice":
        style["elements"]["radii"] = dict.fromkeys(_STRUCTURE["symbols"], 0.24)
        style["elements"]["radius_scale"] = 1.0
        style["bonds"]["radius"] = 0.24
    elif representation == "vdw":
        style["elements"]["radius_mode"] = "vdw"
        style["elements"]["vdw_radii"] = dict(_EMBLEM_VDW_RADII)
        style["elements"]["radius_scale"] = 1.0
        style["bonds"]["enabled"] = False
        style["bonds"]["mode"] = "none"
    elif representation == "ball_and_stick":
        style["elements"]["radii"] = dict(_EMBLEM_BS_RADII)
        style["elements"]["radius_scale"] = 1.0
    else:
        raise ValueError(f"Unknown welcome representation {representation!r}")


def welcome_styles() -> list[dict[str, Any]]:
    """One ``style.v1`` dict per segment, using ATMOS default colors (with balanced emblem radii) and that segment's finish/rep."""
    default_elements = _default_style_elements()
    styles: list[dict[str, Any]] = []
    for finish_key, representation in WELCOME_SEGMENTS:
        style = copy.deepcopy(_BASE_STYLE)
        style["name"] = f"welcome_{finish_key}"
        style["elements"] = copy.deepcopy(default_elements)
        style["elements"]["radius_scale"] = 1.0
        style["material"] = apply_finish_to_material_dict(style["material"], finish_key, force=True)
        _apply_representation(style, representation)
        styles.append(style)
    return styles


def welcome_logo_spec() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """``(structure, styles)`` for the emblem; ``styles[i]`` belongs to ``WELCOME_SEGMENTS[i]``."""
    return welcome_structure(), welcome_styles()


def segment_of_frame(frame_idx: int) -> int:
    """Segment index shown at a frame of the loop."""
    return (int(frame_idx) % N_WELCOME_FRAMES) // FRAMES_PER_SEGMENT


def welcome_asset_dir() -> Path:
    """Directory holding the baked Cycles frames (inside the PyInstaller bundle when frozen)."""
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        frozen_dir = Path(meipass) / "atmos_studio" / "assets" / ASSET_SUBDIR
        if frozen_dir.is_dir():
            return frozen_dir
    return Path(__file__).resolve().parent / "assets" / ASSET_SUBDIR


def bundled_welcome_frames(asset_dir: Path | None = None) -> list[str]:
    """Paths of all baked frames in loop order, or ``[]`` when any frame is missing."""
    root = Path(asset_dir) if asset_dir is not None else welcome_asset_dir()
    paths = [root / FRAME_NAME.format(k=k) for k in range(N_WELCOME_FRAMES)]
    if all(p.is_file() and p.stat().st_size > 0 for p in paths):
        return [str(p) for p in paths]
    return []


__all__ = [
    "ASSET_SUBDIR",
    "FRAMES_PER_SEGMENT",
    "FRAME_NAME",
    "N_WELCOME_FRAMES",
    "WELCOME_AZIMUTH0_DEG",
    "WELCOME_ELEVATION_DEG",
    "WELCOME_FRAME_PX",
    "WELCOME_ORTHO_SCALE",
    "WELCOME_SEGMENTS",
    "WELCOME_TARGET",
    "bundled_welcome_frames",
    "segment_of_frame",
    "welcome_asset_dir",
    "welcome_logo_spec",
    "welcome_segment_structures",
    "welcome_structure",
    "welcome_styles",
]
