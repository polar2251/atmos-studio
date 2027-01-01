"""Welcome-screen emblem: the 4-atom Si-O-C-N showcase, its finish/representation cycle, and baked frames.

The emblem turns once per loop and shows the eight Finish Gallery finishes in order, each for one
eighth of a turn. Frames are rendered once in Blender Cycles by ``tools/render_welcome_emblem.py``
and shipped in ``atmos_studio/assets/welcome/``, so the app never launches Blender at startup.
When the baked frames are missing, the GUI falls back to its software sprite renderer.

Pure stdlib + ``atmos_studio.finishes`` so both the Qt GUI and Blender's Python can import it.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys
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
WELCOME_TARGET: tuple[float, float, float] = (-0.15, -0.005, -0.015)
WELCOME_ORTHO_SCALE = 7.8
WELCOME_ELEVATION_DEG = 20.0
WELCOME_AZIMUTH0_DEG = 35.0
WELCOME_FRAME_PX = 320

ASSET_SUBDIR = "welcome"
FRAME_NAME = "emblem_{k:02d}.png"

_STRUCTURE: dict[str, Any] = {
    "schema_version": 1,
    "source": "welcome_live",
    "symbols": ["Si", "O", "C", "N"],
    "positions": [
        [0.0, 0.0, 0.0],
        [-0.59, -0.42, 2.02],
        [1.35, -1.35, -0.92],
        [-1.36, 1.75, -1.16],
    ],
    "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
    "pbc": [False, False, False],
    "has_cell": False,
    "origin": [0.0, 0.0, 0.0],
}

_BASE_STYLE: dict[str, Any] = {
    "schema_version": "1.0",
    "elements": {
        "colors": {"Si": "#2A9D8F", "O": "#C4535B", "C": "#5B87B0", "N": "#EEF2F6"},
        "radii": {"Si": 0.86, "O": 0.70, "C": 0.70, "N": 0.74},
        "radius_scale": 1.0,
    },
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
        "radius": 0.19,
        "segments": 16,
        "smooth": True,
        "cutoffs": {"Si-O": 2.7, "Si-C": 2.7, "Si-N": 2.7},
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


def welcome_structure() -> dict[str, Any]:
    """Neutral structure dict of the 4-atom emblem."""
    return copy.deepcopy(_STRUCTURE)


def welcome_segment_structures() -> list[dict[str, Any]]:
    """Structure per segment. Signature pairs brushed metal with haze, so its central Si is drawn as metal."""
    out: list[dict[str, Any]] = []
    for finish_key, _rep in WELCOME_SEGMENTS:
        structure = welcome_structure()
        if finish_key == "atmos_signature":
            structure["atom_materials"] = {"0": "atmos_brushed"}
        out.append(structure)
    return out


def _apply_representation(style: dict[str, Any], representation: str) -> None:
    if representation == "licorice":
        style["elements"]["radius_scale"] = 0.44
        style["bonds"]["radius"] = 0.27
    elif representation == "vdw":
        style["elements"]["radius_scale"] = 1.78
        style["bonds"]["enabled"] = False
        style["bonds"]["mode"] = "none"
    elif representation != "ball_and_stick":
        raise ValueError(f"Unknown welcome representation {representation!r}")


def welcome_styles() -> list[dict[str, Any]]:
    """One ``style.v1`` dict per segment, with that segment's finish and representation applied."""
    styles: list[dict[str, Any]] = []
    for finish_key, representation in WELCOME_SEGMENTS:
        style = copy.deepcopy(_BASE_STYLE)
        style["name"] = f"welcome_{finish_key}"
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
    "FRAME_NAME",
    "FRAMES_PER_SEGMENT",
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
