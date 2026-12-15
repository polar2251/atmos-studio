"""Automated OpenGL 3.3 <-> Blender Cycles geometric, framing, and pixel parity tests."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos_studio.cli import find_blender_executable
from atmos_studio.convert import atoms_to_neutral_dict, read_structure, volumetric_grid_to_neutral_dict
from atmos_studio.core.agent_client import translate_cli_to_actions
from atmos_studio.core.isosurface import encode_isosurface_mesh_payload, extract_isosurface_mesh, load_volumetric_grid
from atmos_studio.viewport3d import ViewportScene, preset_to_quat, quat_to_axes

try:
    from PIL import Image

    HAS_PIL = True
except Exception:
    HAS_PIL = False

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication

    from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport

    HAS_PYSIDE6 = True
except Exception:
    HAS_PYSIDE6 = False


def _find_blender_or_none() -> Path | None:
    try:
        return find_blender_executable()
    except FileNotFoundError:
        return None


_BLENDER_EXE = _find_blender_or_none()


def _get_qapp():
    app = QApplication.instance()
    if app is None:
        fmt = QSurfaceFormat()
        fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
        if sys.platform == "darwin":
            fmt.setVersion(4, 1)
            fmt.setStencilBufferSize(8)
        else:
            fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            fmt.setSamples(4)
        QSurfaceFormat.setDefaultFormat(fmt)
        app = QApplication([])
    return app


def _apply_msaa_surface_format(vp: "AtomicGLViewport") -> None:
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return
    fmt = QSurfaceFormat(vp.format())
    fmt.setRenderableType(QSurfaceFormat.RenderableType.OpenGL)
    if sys.platform == "darwin":
        fmt.setVersion(4, 1)
        fmt.setStencilBufferSize(8)
    else:
        fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(max(24, fmt.depthBufferSize()))
    if fmt.samples() < 4:
        fmt.setSamples(4)
    vp.setFormat(fmt)


def _make_mno6_poly_dict(
    center: np.ndarray,
    d_lig: float = 2.0,
    *,
    edge_radius: float = 0.06,
    show_center_bonds: bool = True,
    center_bond_radius: float = 0.04,
) -> tuple[list[str], list[list[float]], list[dict]]:
    syms = ["Mn", "O", "O", "O", "O", "O", "O"]
    offs = np.array(
        [
            [0.0, 0.0, 0.0],
            [d_lig, 0.0, 0.0],
            [-d_lig, 0.0, 0.0],
            [0.0, d_lig, 0.0],
            [0.0, -d_lig, 0.0],
            [0.0, 0.0, d_lig],
            [0.0, 0.0, -d_lig],
        ],
        dtype=np.float64,
    )
    pts = (offs + center[None, :]).tolist()
    verts = pts[1:]
    # Outward-wound octahedral triangles around (0,0,0) for vertices [+x, -x, +y, -y, +z, -z]
    faces = [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ]
    edges = [
        [0, 2], [2, 1], [1, 3], [3, 0],
        [0, 4], [2, 4], [1, 4], [3, 4],
        [0, 5], [2, 5], [1, 5], [3, 5],
    ]
    poly = {
        "center": 0,
        "center_pos": pts[0],
        "symbol": "Mn",
        "color": "#2B8C9E",
        "alpha": 0.45,
        "vertices": verts,
        "faces": faces,
        "edges": edges,
        "edge_radius": float(edge_radius),
        "show_center_bonds": bool(show_center_bonds),
        "center_bond_radius": float(center_bond_radius),
        "inset_scale": 0.997,
    }
    return syms, pts, [poly]


def _make_dual_iso_meshes(center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[dict]:
    cx, cy, cz = center
    n = 28
    xs = np.linspace(-4.5, 4.5, n)
    gx, gy, gz = np.meshgrid(xs, xs, xs, indexing="ij")
    field = (
        np.exp(-((gx - 1.4) ** 2 + gy ** 2 + gz ** 2) / 1.1)
        - np.exp(-((gx + 1.4) ** 2 + gy ** 2 + gz ** 2) / 1.1)
    )
    step = float(xs[1] - xs[0])
    origin = np.array([cx - 4.5, cy - 4.5, cz - 4.5], dtype=np.float64)
    sv = np.diag([step, step, step])
    m_pos = extract_isosurface_mesh(field, 0.35, origin=origin, step_vecs=sv)
    m_neg = extract_isosurface_mesh(field, -0.35, origin=origin, step_vecs=sv)
    m_pos["color"] = "#2B8C9E"
    m_pos["alpha"] = 0.50
    m_pos["two_sided"] = True
    m_neg["color"] = "#A63A50"
    m_neg["alpha"] = 0.50
    m_neg["two_sided"] = True
    return [encode_isosurface_mesh_payload(m_pos), encode_isosurface_mesh_payload(m_neg)]


def _build_parity_cases() -> list[dict]:
    cases: list[dict] = []

    # 1. Atoms in tilted/sparse cell (ORTHO, has_cell=True)
    cases.append({
        "name": "atoms_ortho_cell",
        "res": (320, 320),
        "view": "iso",
        "show_atoms": True,
        "show_cell": True,
        "structure": {
            "symbols": ["Pt", "C", "O"],
            "positions": [[2.0, 2.0, 2.0], [5.5, 4.0, 5.0], [6.2, 4.6, 6.2]],
            "cell": [[10.0, 0.0, 0.0], [2.5, 9.0, 0.0], [0.0, 0.0, 10.0]],
            "pbc": [True, True, True],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": False, "mode": "none"},
            "cell": {"enabled": True, "radius": 0.06, "color": "#CBD5E1"},
            "camera": {"type": "ORTHO", "default_preset": "iso"},
        },
    })

    # 2. Atoms + bicolor surface-split bonds (ORTHO, has_cell=False)
    cases.append({
        "name": "atoms_bonds_nocell",
        "res": (320, 320),
        "view": "iso",
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["Pt", "C", "O", "H"],
            "positions": [[0.0, 0.0, 0.0], [1.9, 0.4, 0.5], [2.9, 0.8, 1.0], [-1.3, 1.1, -0.4]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "color_mode": "bicolor", "bicolor_split": "surface", "radius": 0.14},
            "cell": {"enabled": False},
            "camera": {"type": "ORTHO", "default_preset": "iso"},
        },
    })

    # 3. PERSP auto-fit (lens=35, iso)
    cases.append({
        "name": "atoms_persp_fit",
        "res": (320, 320),
        "view": "iso",
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["C", "O", "N", "Pt", "H"],
            "positions": [[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.2, 0.8], [0.0, -2.0, -1.0], [0.5, 0.3, 2.4]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "color_mode": "bicolor", "radius": 0.12},
            "cell": {"enabled": False},
            "camera": {"type": "PERSP", "lens": 35.0, "default_preset": "iso"},
        },
    })

    # 3b. PERSP portrait AUTO (240x400): Cycles uses sensor_width mapped onto fh
    cases.append({
        "name": "persp_portrait_auto",
        "res": (240, 400),
        "view": "side-oblique",
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["Pt", "C", "O", "H"],
            "positions": [[0.0, 0.0, -4.5], [0.0, 0.0, -1.0], [0.0, 0.0, 1.5], [0.0, 0.0, 4.5]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "radius": 0.12},
            "cell": {"enabled": False},
            "camera": {"type": "PERSP", "lens": 50.0, "sensor_fit": "AUTO"},
        },
    })

    # 4. ORTHO sensor_fit="VERTICAL" landscape (400x240)
    cases.append({
        "name": "ortho_vertical_landscape",
        "res": (400, 240),
        "view": {
            "schema_version": "1.0",
            "camera_type": "ORTHO",
            "sensor_fit": "VERTICAL",
            "preset": "iso",
            "fit_to_scene": True,
            "resolution": [400, 240],
        },
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["Pt", "C", "O", "Cu"],
            "positions": [[-3.5, 0.0, 0.0], [3.5, 0.0, 0.0], [0.0, 0.0, 2.5], [0.0, 2.5, -1.5]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "radius": 0.12},
            "cell": {"enabled": False},
            "camera": {"type": "ORTHO", "sensor_fit": "VERTICAL"},
        },
    })

    # 5. Portrait tall ORTHO (200x400, AUTO -> VERTICAL)
    cases.append({
        "name": "portrait_tall_ortho",
        "res": (200, 400),
        "view": "side-oblique",
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["C", "C", "C", "O"],
            "positions": [[0.0, 0.0, -5.5], [0.0, 0.0, -1.8], [0.0, 0.0, 1.8], [0.0, 0.0, 5.5]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "radius": 0.12},
            "cell": {"enabled": False},
            "camera": {"type": "ORTHO", "sensor_fit": "AUTO"},
        },
    })

    # 6 & 7. Coordination polyhedra (edge_radius=0.06, show_center_bonds=True), atoms ON and atoms OFF
    p_syms, p_pts, p_polys = _make_mno6_poly_dict(np.array([0.0, 0.0, 0.0]), edge_radius=0.06, show_center_bonds=True, center_bond_radius=0.05)
    for show_at in (True, False):
        cases.append({
            "name": "polyhedra_atoms_on" if show_at else "polyhedra_noatoms",
            "res": (320, 320),
            "view": "iso",
            "show_atoms": show_at,
            "show_cell": False,
            "structure": {
                "symbols": p_syms,
                "positions": p_pts,
                "cell": [[0.0] * 3] * 3,
                "pbc": [False, False, False],
                "has_cell": False,
                "origin": [0.0, 0.0, 0.0],
                "polyhedra": p_polys,
            },
            "style": {
                "schema_version": "1.0",
                "bonds": {"enabled": False, "mode": "none"},
                "cell": {"enabled": False},
                "polyhedra": {
                    "enabled": True,
                    "color": "#2B8C9E",
                    "alpha": 0.45,
                    "edge_radius": 0.06,
                    "show_center_bonds": True,
                    "center_bond_radius": 0.05,
                },
                "camera": {"type": "ORTHO", "default_preset": "iso"},
            },
        })

    # 8. 3D Vector field arrows (forces, tail & center anchor coverage via tail)
    cases.append({
        "name": "vectors_forces",
        "res": (320, 320),
        "view": "iso",
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["Pt", "C", "O"],
            "positions": [[-1.6, 0.0, 0.0], [0.4, 0.0, 0.0], [1.6, 0.0, 0.0]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
            "vectors": {
                "forces": [[0.5, 1.2, 0.6], [-0.9, -0.4, 1.3], [1.1, 0.8, -0.9]],
            },
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "radius": 0.10},
            "cell": {"enabled": False},
            "vectors": {
                "enabled": True,
                "mode": "forces",
                "source": "forces",
                "scale": 1.6,
                "normalization": "max",
                "anchor": "tail",
                "colormap": "viridis",
                "shaft_radius": 0.07,
                "head_radius": 0.16,
                "head_fraction": 0.30,
            },
            "camera": {"type": "ORTHO", "default_preset": "iso"},
        },
    })

    # 9. Volumetric isosurfaces (dual +/- lobes, show_atoms=False)
    cases.append({
        "name": "isosurfaces_noatoms",
        "res": (320, 320),
        "view": "iso",
        "show_atoms": False,
        "show_cell": False,
        "structure": {
            "symbols": ["C", "O"],
            "positions": [[-1.4, 0.0, 0.0], [1.4, 0.0, 0.0]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
            "isosurfaces": _make_dual_iso_meshes(),
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": False, "mode": "none"},
            "cell": {"enabled": False},
            "isosurfaces": {
                "enabled": True,
                "isovalue": 0.35,
                "dual": True,
                "pos_color": "#2B8C9E",
                "neg_color": "#A63A50",
                "alpha": 0.50,
                "style": "translucent",
                "two_sided": True,
                "transparent_shadow": True,
            },
            "camera": {"type": "ORTHO", "default_preset": "iso"},
        },
    })

    # 10. Composite CO/Pt(111): atoms + bicolor bonds + vectors + dual isosurfaces
    cases.append({
        "name": "co_pt111_composite",
        "res": (320, 320),
        "view": "side-oblique",
        "show_atoms": True,
        "show_cell": True,
        "structure": {
            "symbols": ["Pt", "Pt", "Pt", "Pt", "C", "O"],
            "positions": [
                [0.0, 0.0, 2.0], [2.77, 0.0, 2.0], [1.385, 2.40, 2.0], [4.155, 2.40, 2.0],
                [1.45, 0.78, 3.85], [1.68, 0.92, 5.05],
            ],
            "cell": [[5.54, 0.0, 0.0], [2.77, 4.80, 0.0], [0.0, 0.0, 9.5]],
            "pbc": [True, True, False],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
            "vectors": {
                "forces": [
                    [0.0, 0.0, -0.1], [0.2, -0.1, 0.35], [0.0, 0.25, 0.3], [0.0, 0.0, 0.0],
                    [-0.35, -0.18, -0.75], [0.45, 0.28, 0.62],
                ],
            },
            "isosurfaces": _make_dual_iso_meshes(center=(1.55, 0.85, 4.1)),
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "color_mode": "bicolor", "bicolor_split": "surface", "radius": 0.10},
            "cell": {"enabled": True, "radius": 0.04, "color": "#CBD5E1"},
            "vectors": {
                "enabled": True,
                "mode": "forces",
                "source": "forces",
                "scale": 1.3,
                "min_norm": 0.05,
                "normalization": "max",
                "anchor": "tail",
                "colormap": "teal_burgundy",
                "shaft_radius": 0.045,
                "head_radius": 0.11,
                "head_fraction": 0.28,
            },
            "isosurfaces": {
                "enabled": True,
                "isovalue": 0.35,
                "dual": True,
                "pos_color": "#2B8C9E",
                "neg_color": "#A63A50",
                "alpha": 0.48,
                "style": "translucent",
                "two_sided": True,
                "transparent_shadow": True,
            },
            "camera": {"type": "ORTHO", "default_preset": "side-oblique"},
        },
    })

    # 11. PERSP horizontal portrait (240x400, lens=35, HORIZONTAL) -> off-axis ellipse projection
    cases.append({
        "name": "persp_horizontal_portrait",
        "res": (240, 400),
        "view": {
            "schema_version": "1.0",
            "camera_type": "PERSP",
            "lens": 35.0,
            "sensor_fit": "HORIZONTAL",
            "preset": "side-oblique",
            "fit_to_scene": True,
            "resolution": [240, 400],
        },
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["Pt", "C", "O", "H"],
            "positions": [[0.0, 0.0, -4.5], [0.0, 0.0, -1.0], [0.0, 0.0, 1.5], [0.0, 0.0, 4.5]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "radius": 0.12},
            "cell": {"enabled": False},
            "camera": {"type": "PERSP", "lens": 35.0, "sensor_fit": "HORIZONTAL"},
        },
    })

    # 12. PERSP 24mm square wide-FOV off-axis spheres (320x320, lens=24, AUTO)
    cases.append({
        "name": "persp_24mm_square_offaxis",
        "res": (320, 320),
        "view": {
            "schema_version": "1.0",
            "camera_type": "PERSP",
            "lens": 24.0,
            "sensor_fit": "AUTO",
            "location": [0.0, 0.0, 5.5],
            "rotation_quaternion": [1.0, 0.0, 0.0, 0.0],
            "fit_to_scene": False,
            "resolution": [320, 320],
        },
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["Pt", "Pt", "Pt", "Pt"],
            "positions": [[-2.4, -2.4, 0.0], [2.4, -2.4, 0.0], [-2.4, 2.4, 0.0], [2.4, 2.4, 0.0]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": False, "mode": "none"},
            "cell": {"enabled": False},
            "camera": {"type": "PERSP", "lens": 24.0, "sensor_fit": "AUTO"},
        },
    })

    # 13. Bicolor foreshortened bond + close-range PERSP spheres (320x320, lens=35, cam_z=4.0)
    cases.append({
        "name": "bicolor_foreshortened_only",
        "res": (320, 320),
        "view": {
            "schema_version": "1.0",
            "camera_type": "PERSP",
            "lens": 35.0,
            "sensor_fit": "AUTO",
            "location": [0.0, 0.0, 4.0],
            "rotation_quaternion": [1.0, 0.0, 0.0, 0.0],
            "fit_to_scene": False,
            "resolution": [320, 320],
        },
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["Pt", "O"],
            "positions": [[0.2, 0.1, 0.6], [0.4, 0.25, 2.5]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "bonds": {"enabled": True, "mode": "auto", "color_mode": "bicolor", "bicolor_split": "surface", "radius": 0.22},
            "cell": {"enabled": False},
            "camera": {"type": "PERSP", "lens": 35.0, "sensor_fit": "AUTO"},
        },
    })

    # 14. PERSP near-plane clipping parity (atom at depth=0.30, r=0.1 < clip_start=0.5)
    cases.append({
        "name": "near_clip_03",
        "res": (200, 200),
        "view": {
            "schema_version": "1.0",
            "camera_type": "PERSP",
            "lens": 35.0,
            "location": [0.0, 0.0, 1.0],
            "rotation_quaternion": [1.0, 0.0, 0.0, 0.0],
            "clip_start": 0.5,
            "fit_to_scene": False,
            "resolution": [200, 200],
        },
        "show_atoms": True,
        "show_cell": False,
        "structure": {
            "symbols": ["H"],
            "positions": [[0.0, 0.0, 0.7]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        },
        "style": {
            "schema_version": "1.0",
            "elements": {"radii": {"H": 0.1}},
            "bonds": {"enabled": False, "mode": "none"},
            "cell": {"enabled": False},
            "camera": {"type": "PERSP", "lens": 35.0},
        },
    })

    # 15. Shipped specimen 04_co_pt111_chgdiff with shipped .style.json + .view.json (DOF enabled, f/4.0)
    spec04_dir = REPO_ROOT / "examples" / "dilab_specimens" / "04_co_pt111_chgdiff"
    spec04_style = json.loads((spec04_dir / "04_co_pt111_chgdiff.style.json").read_text(encoding="utf-8"))
    spec04_view = json.loads((spec04_dir / "04_co_pt111_chgdiff.view.json").read_text(encoding="utf-8"))
    spec04_view["resolution"] = [720, 720]
    spec04_grid = load_volumetric_grid(spec04_dir / "04_co_pt111_chgdiff.cube")
    spec04_struct = volumetric_grid_to_neutral_dict(spec04_grid, iso_spec=spec04_style.get("isosurfaces"))
    cases.append({
        "name": "specimen_04_chgdiff_shipped_dof_720",
        "res": (720, 720),
        "view": spec04_view,
        "show_atoms": True,
        "show_cell": bool((spec04_style.get("cell") or {}).get("enabled", True)),
        "backdrop": "white",
        "structure": spec04_struct,
        "style": spec04_style,
    })

    # 16. Shipped specimen 05_co_pt111_mlip_forces with shipped .style.json + .view.json (720x720)
    spec05_dir = REPO_ROOT / "examples" / "dilab_specimens" / "05_co_pt111_mlip_forces"
    spec05_style = json.loads((spec05_dir / "05_co_pt111_mlip_forces.style.json").read_text(encoding="utf-8"))
    spec05_view = json.loads((spec05_dir / "05_co_pt111_mlip_forces.view.json").read_text(encoding="utf-8"))
    spec05_view["resolution"] = [720, 720]
    spec05_atoms = read_structure(spec05_dir / "05_co_pt111_mlip_forces.extxyz")
    spec05_struct = atoms_to_neutral_dict(spec05_atoms)
    cases.append({
        "name": "specimen_05_mlip_forces_720",
        "res": (720, 720),
        "view": spec05_view,
        "show_atoms": True,
        "show_cell": bool((spec05_style.get("cell") or {}).get("enabled", True)),
        "backdrop": "white",
        "structure": spec05_struct,
        "style": spec05_style,
    })

    return cases


def _compute_mask_metrics(
    gl_rgba: np.ndarray,
    cy_rgba: np.ndarray,
    *,
    bg_rgb: tuple[int, int, int] = (14, 18, 22),
) -> tuple[float, float, int, int]:
    # GL backdrop clear color is (14, 18, 22) in dark mode or (255, 255, 255) in white mode
    bg = np.array(bg_rgb, dtype=np.int16)
    diff = np.max(np.abs(gl_rgba[:, :, :3].astype(np.int16) - bg[None, None, :]), axis=2)
    gl_mask = diff > 8
    cy_mask = cy_rgba[:, :, 3] > 12

    gl_cnt = int(np.sum(gl_mask))
    cy_cnt = int(np.sum(cy_mask))
    if gl_cnt == 0 and cy_cnt == 0:
        return 1.0, 0.0, 0, 0
    if gl_cnt == 0 or cy_cnt == 0:
        return 0.0, float("inf"), gl_cnt, cy_cnt

    inter = int(np.sum(gl_mask & cy_mask))
    union = int(np.sum(gl_mask | cy_mask))
    iou = float(inter) / float(max(1, union))

    gy, gx = np.nonzero(gl_mask)
    cy, cx = np.nonzero(cy_mask)
    c_gl = np.array([float(np.mean(gx)), float(np.mean(gy))], dtype=np.float64)
    c_cy = np.array([float(np.mean(cx)), float(np.mean(cy))], dtype=np.float64)
    cerr = float(np.linalg.norm(c_gl - c_cy))
    return iou, cerr, gl_cnt, cy_cnt


class TestViewportCyclesParity(unittest.TestCase):
    def test_ortho_sensor_fit_and_portrait_aspect_math(self) -> None:
        structure = {
            "symbols": ["C", "O"],
            "positions": [[0.0, 0.0, -5.0], [0.0, 0.0, 5.0]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        # 1. Portrait (200x400) AUTO -> vertical fit
        sc_port = ViewportScene.from_neutral_dict(
            structure,
            style={"schema_version": "1.0", "camera": {"type": "ORTHO", "sensor_fit": "AUTO"}},
        )
        sc_port.fit_camera(quat=preset_to_quat("side-oblique"), aspect=200.0 / 400.0)
        p_top = sc_port.project_point_px(np.array([0.0, 0.0, 5.0]), 200.0, 400.0, 200, 400)
        p_bot = sc_port.project_point_px(np.array([0.0, 0.0, -5.0]), 200.0, 400.0, 200, 400)
        assert p_top is not None and p_bot is not None
        self.assertGreater(p_top[1], 4.0)
        self.assertLess(p_bot[1], 396.0)

        # 2. Landscape (400x240) VERTICAL -> ortho_px_per_a uses fh / ortho_scale
        sc_vert = ViewportScene.from_neutral_dict(
            structure,
            style={"schema_version": "1.0", "camera": {"type": "ORTHO", "sensor_fit": "VERTICAL"}},
        )
        sc_vert.ortho_scale = 12.0
        self.assertAlmostEqual(sc_vert.ortho_px_per_a(400.0, 240.0, 400, 240), 20.0, places=6)

        # 3. Portrait (200x400) HORIZONTAL -> ortho_px_per_a uses fw / ortho_scale
        sc_horiz = ViewportScene.from_neutral_dict(
            structure,
            style={"schema_version": "1.0", "camera": {"type": "ORTHO", "sensor_fit": "HORIZONTAL"}},
        )
        sc_horiz.ortho_scale = 10.0
        self.assertAlmostEqual(sc_horiz.ortho_px_per_a(200.0, 400.0, 200, 400), 20.0, places=6)

    def test_on_demand_style_isosurface_file_loading(self) -> None:
        cube_path = REPO_ROOT / "examples" / "dilab_specimens" / "04_co_pt111_chgdiff" / "04_co_pt111_chgdiff.cube"
        self.assertTrue(cube_path.is_file())
        sc = ViewportScene.from_neutral_dict(
            {
                "symbols": ["C", "O"],
                "positions": [[1.45, 0.78, 18.44], [1.68, 0.92, 19.72]],
                "has_cell": False,
                "cell": [[0.0] * 3] * 3,
            },
            style={
                "schema_version": "1.0",
                "isosurfaces": {
                    "enabled": True,
                    "file": str(cube_path),
                    "isovalue": 0.015,
                    "dual": True,
                    "pos_color": "#2B8C9E",
                    "neg_color": "#A63A50",
                    "alpha": 0.48,
                },
            },
        )
        self.assertEqual(len(sc.isosurfaces), 2)
        self.assertEqual(sorted(int(m["sign"]) for m in sc.isosurfaces), [-1, 1])

    def test_apply_view_dict_dof_disabled_pivot_ignores_focus_distance(self) -> None:
        structure = {
            "symbols": ["C", "O"],
            "positions": [[0.0, 0.0, -0.6], [0.0, 0.0, 0.6]],
            "cell": [[0.0] * 3] * 3,
            "pbc": [False, False, False],
            "has_cell": False,
            "origin": [0.0, 0.0, 0.0],
        }
        # ORTHO with Blender-exported default dof_focus_distance=10.0 and dof_enabled=False
        sc_ortho = ViewportScene.from_neutral_dict(structure, style={"schema_version": "1.0"})
        expected_center, _ = sc_ortho._framing_points(None)
        sc_ortho.apply_view_dict({
            "schema_version": "1.0",
            "camera_type": "ORTHO",
            "location": [0.0, 0.0, 200.0],
            "rotation_quaternion": [1.0, 0.0, 0.0, 0.0],
            "ortho_scale": 12.0,
            "dof_enabled": False,
            "dof_focus_distance": 10.0,
            "dof_focus_offset": 0.0,
        })
        self.assertTrue(np.allclose(sc_ortho.target, expected_center, atol=1e-6))
        sc_ortho.orbit(math.radians(30.0), 0.0)
        proj = sc_ortho.project_point_px(np.array([0.0, 0.0, 0.0]), 400.0, 400.0, 400, 400)
        self.assertIsNotNone(proj)
        assert proj is not None
        self.assertLess(abs(proj[0] - 200.0), 2.0)

        # PERSP with dof_enabled=False and dof_focus_distance=10.0 must use structure center (not 10.0)
        sc_persp = ViewportScene.from_neutral_dict(structure, style={"schema_version": "1.0"})
        sc_persp.apply_view_dict({
            "schema_version": "1.0",
            "camera_type": "PERSP",
            "location": [0.0, 0.0, 100.0],
            "rotation_quaternion": [1.0, 0.0, 0.0, 0.0],
            "lens": 50.0,
            "sensor_width": 36.0,
            "dof_enabled": False,
            "dof_focus_distance": 10.0,
            "dof_focus_offset": 0.0,
        })
        self.assertTrue(np.allclose(sc_persp.target, expected_center, atol=1e-6))
        expected_dist = float(100.0 - expected_center[2])
        self.assertAlmostEqual(sc_persp.ortho_scale, expected_dist * (36.0 / 50.0), places=3)

        # When dof_enabled=True, dof_focus_distance + dof_focus_offset IS used
        sc_dof = ViewportScene.from_neutral_dict(structure, style={"schema_version": "1.0"})
        sc_dof.apply_view_dict({
            "schema_version": "1.0",
            "camera_type": "PERSP",
            "location": [0.0, 0.0, 100.0],
            "rotation_quaternion": [1.0, 0.0, 0.0, 0.0],
            "lens": 50.0,
            "sensor_width": 36.0,
            "dof_enabled": True,
            "dof_focus_distance": 95.0,
            "dof_focus_offset": 5.0,
        })
        self.assertTrue(np.allclose(sc_dof.target, [0.0, 0.0, 0.0], atol=1e-6))

    def test_specimen_04_dof_focus_point_alignment(self) -> None:
        spec04_dir = REPO_ROOT / "examples" / "dilab_specimens" / "04_co_pt111_chgdiff"
        style = json.loads((spec04_dir / "04_co_pt111_chgdiff.style.json").read_text(encoding="utf-8"))
        view = json.loads((spec04_dir / "04_co_pt111_chgdiff.view.json").read_text(encoding="utf-8"))
        atoms = read_structure(spec04_dir / "04_co_pt111_chgdiff.cube")
        struct = atoms_to_neutral_dict(atoms)
        sc = ViewportScene.from_neutral_dict(struct, style=style)
        sc.apply_view_dict(view, aspect=1.0)
        self.assertTrue(sc.dof_enabled)
        self.assertAlmostEqual(float(sc.dof_fstop or 0.0), 4.0, places=4)
        _, _, back = quat_to_axes(sc.quat)
        focus_pt = np.array(style["camera"]["dof"]["focus_point"], dtype=np.float64)
        expected_offset = float(np.dot(focus_pt - sc.target, back))
        self.assertAlmostEqual(sc.dof_focus_offset, expected_offset, places=5)
        self.assertGreater(abs(sc.dof_focus_offset), 0.5)

    def test_skill_md_specimen_recipe_sync_and_paths(self) -> None:
        root_skill = (REPO_ROOT / "skills" / "atmos" / "SKILL.md").read_text(encoding="utf-8")
        pkg_skill = (REPO_ROOT / "atmos_studio" / "skills" / "atmos" / "SKILL.md").read_text(encoding="utf-8")
        self.assertEqual(root_skill, pkg_skill)
        self.assertNotIn(" co_pt111_chgdiff.cube", root_skill)
        self.assertIn("04_co_pt111_chgdiff.cube", root_skill)
        recipe = (
            'atmos render 04_co_pt111_chgdiff.cube --isosurface 04_co_pt111_chgdiff.cube '
            '--isovalue 0.015 --iso-dual --iso-pos-color "#2B8C9E" --iso-neg-color "#A63A50" '
            '--iso-alpha 0.48 --iso-style translucent --focus-element C --dof-blur 0.45'
        )
        actions = translate_cli_to_actions(recipe)
        self.assertTrue(any(a.get("action") == "set_isosurface" for a in actions))
        self.assertTrue(
            (REPO_ROOT / "examples" / "dilab_specimens" / "04_co_pt111_chgdiff" / "04_co_pt111_chgdiff.cube").is_file()
        )
        if HAS_PYSIDE6:
            import time
            from PySide6.QtCore import QSettings
            from atmos_studio.qt_gui.window import AtomicStudioQtWindow

            app = _get_qapp()
            with tempfile.TemporaryDirectory(prefix="atmos_skill_qs_") as qs_dir:
                orig_fmt = QSettings.defaultFormat()
                QSettings.setDefaultFormat(QSettings.Format.IniFormat)
                QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, qs_dir)
                win = AtomicStudioQtWindow(prompt_missing_blender=False, enable_welcome_cycles=False)
                win._preview_worker.request = lambda _payload: None  # type: ignore[method-assign]
                try:
                    win.apply_ai_actions([
                        {"action": "load_sample", "sample": "co_pt111_chgdiff"},
                        {"action": "cli", "cmd": recipe},
                    ])
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        app.processEvents()
                        if win._structure_cache is not None and win._volumetric_grid is not None:
                            break
                        time.sleep(0.02)
                    self.assertIsNotNone(win._structure_cache)
                    self.assertIsNotNone(win._volumetric_grid)
                    self.assertTrue(win.chk_iso_enabled.isChecked())
                finally:
                    win.close()
                    win.deleteLater()
                    app.processEvents()
                    QSettings.setDefaultFormat(orig_fmt)

    @unittest.skipUnless(HAS_PYSIDE6, "PySide6 required for OpenGL buffer parity tests")
    def test_show_atoms_false_dirty_vectors_and_poly_shader(self) -> None:
        app = _get_qapp()
        p_syms, p_pts, p_polys = _make_mno6_poly_dict(np.array([0.0, 0.0, 0.0]), edge_radius=0.06, show_center_bonds=True)
        sc = ViewportScene.from_neutral_dict(
            {
                "symbols": p_syms,
                "positions": p_pts,
                "cell": [[0.0] * 3] * 3,
                "pbc": [False, False, False],
                "has_cell": False,
                "polyhedra": p_polys,
                "vectors": {"forces": [[0.0, 0.0, 1.0]] * len(p_syms)},
                "isosurfaces": _make_dual_iso_meshes(),
            },
            style={
                "schema_version": "1.0",
                "vectors": {"enabled": True, "mode": "forces", "scale": 1.2},
                "polyhedra": {"enabled": True, "edge_radius": 0.06, "show_center_bonds": True},
                "isosurfaces": {"enabled": True, "isovalue": 0.35, "dual": True},
            },
            show_atoms=False,
        )
        sc.fit_camera(aspect=1.0)
        # Framing without atoms must still frame polyhedra + isosurfaces
        self.assertGreater(sc.ortho_scale, 3.0)

        vp = AtomicGLViewport()
        _apply_msaa_surface_format(vp)
        vp.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        vp.resize(200, 200)
        try:
            vp.set_scene(sc, res_w=200, res_h=200, dark_backdrop=True, backdrop_mode="dark")
            vp.show()
            app.processEvents()
            if not vp.gl_active:
                self.skipTest("OpenGL context unavailable (offscreen platform)")
            vp.repaint()
            app.processEvents()

            self.assertEqual(vp._n_atoms, 0)
            self.assertEqual(vp._n_bonds, 0)
            self.assertEqual(vp._n_vec_shafts, 0)
            self.assertGreater(vp._n_poly_verts, 0)
            self.assertGreater(vp._n_poly_cyls, 0)
            self.assertGreater(vp._n_iso_indices, 0)
            self.assertGreater(vp._prog_poly, 0)

            # Turning show_atoms=True + mark_dirty(atoms=True) must also refresh vectors
            sc.show_atoms = True
            vp.mark_dirty(atoms=True)
            vp.repaint()
            app.processEvents()
            self.assertGreater(vp._n_atoms, 0)
            self.assertGreater(vp._n_vec_shafts, 0)
        finally:
            vp.close()
            vp.deleteLater()
            app.processEvents()

    @unittest.skipUnless(HAS_PYSIDE6 and HAS_PIL and _BLENDER_EXE is not None, "Requires PySide6, Pillow, and Blender")
    def test_opengl_cycles_pixel_parity_all_geometry_classes(self) -> None:
        if _BLENDER_EXE is None:
            self.skipTest("Blender executable not available")
        try:
            blender_exe = find_blender_executable()
        except FileNotFoundError as exc:
            self.skipTest(f"Blender executable not available: {exc}")
        app = _get_qapp()
        cases = _build_parity_cases()

        # Probe whether live OpenGL context is available (skips cleanly under QT_QPA_PLATFORM=offscreen)
        probe_vp = AtomicGLViewport()
        _apply_msaa_surface_format(probe_vp)
        probe_vp.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        probe_vp.resize(120, 120)
        try:
            probe_vp.show()
            app.processEvents()
            gl_ok = bool(probe_vp.gl_active)
        finally:
            probe_vp.close()
            probe_vp.deleteLater()
            app.processEvents()
        if not gl_ok:
            self.skipTest("Live OpenGL context unavailable (offscreen platform)")

        with tempfile.TemporaryDirectory(prefix="atmos_parity_") as tmp_dir:
            tmp_root = Path(tmp_dir)
            manifest: list[dict] = []
            for idx, c in enumerate(cases):
                rw, rh = c["res"]
                s_p = tmp_root / f"case_{idx:02d}_struct.json"
                st_p = tmp_root / f"case_{idx:02d}_style.json"
                out_p = tmp_root / f"case_{idx:02d}_cycles.png"
                st = dict(c["structure"])
                st["show_atoms"] = bool(c["show_atoms"])
                s_p.write_text(json.dumps(st), encoding="utf-8")
                st_p.write_text(json.dumps(c["style"]), encoding="utf-8")
                manifest.append({
                    "name": c["name"],
                    "structure": str(s_p),
                    "style": str(st_p),
                    "view": c["view"],
                    "res": [rw, rh],
                    "show_cell": bool(c["show_cell"]),
                    "out": str(out_p),
                })

            man_p = tmp_root / "manifest.json"
            man_p.write_text(json.dumps(manifest), encoding="utf-8")
            script_p = tmp_root / "render_batch.py"
            script_p.write_text(
                f"""import json, sys
sys.path.insert(0, {str(REPO_ROOT)!r})
import bpy
from atmos_studio.scene_builder import build_scene

with open({str(man_p)!r}, "r", encoding="utf-8") as fh:
    items = json.load(fh)

for item in items:
    with open(item["structure"], "r", encoding="utf-8") as fh:
        struct = json.load(fh)
    with open(item["style"], "r", encoding="utf-8") as fh:
        style = json.load(fh)
    rw, rh = int(item["res"][0]), int(item["res"][1])
    build_scene(
        struct,
        style,
        view=item["view"],
        resolution=(rw, rh),
        show_cell_override=bool(item["show_cell"]),
        reset_factory=True,
    )
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    sc.cycles.pixel_filter_type = "BOX"
    sc.cycles.filter_width = 1.0
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.filepath = item["out"]
    bpy.ops.render.render(write_still=True)
""",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    str(blender_exe),
                    "--background",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(script_p),
                ],
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Blender parity batch failed:\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}",
            )

            results: list[tuple[str, float, float, int, int]] = []
            for item, c in zip(manifest, cases):
                rw, rh = c["res"]
                use_white_bg = c.get("backdrop", "dark") == "white"
                st = dict(c["structure"])
                st["show_atoms"] = bool(c["show_atoms"])
                scene = ViewportScene.from_neutral_dict(
                    st,
                    style=c["style"],
                    show_cell=bool(c["show_cell"]),
                    show_atoms=bool(c["show_atoms"]),
                    show_axes=False,
                    show_scale_bar=False,
                    show_labels=False,
                    show_legend=False,
                    show_selection_highlight=False,
                    dark_backdrop=not use_white_bg,
                )
                if isinstance(c["view"], dict):
                    scene.apply_view_dict(c["view"], aspect=rw / max(1, rh))
                else:
                    scene.fit_camera(quat=preset_to_quat(str(c["view"]), scene.cell_vecs if scene.has_cell else None), aspect=rw / max(1, rh))

                vp = AtomicGLViewport()
                _apply_msaa_surface_format(vp)
                vp.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
                ss = 2 if float(vp.devicePixelRatioF()) < 1.5 else 1
                vp.resize(rw * ss + 14, rh * ss + 14)
                try:
                    vp.set_scene(
                        scene,
                        res_w=rw,
                        res_h=rh,
                        dark_backdrop=not use_white_bg,
                        backdrop_mode="white" if use_white_bg else "dark",
                    )
                    vp.show()
                    app.processEvents()
                    self.assertTrue(vp.gl_active, f"OpenGL failed to initialize for {c['name']}")
                    vp.repaint()
                    app.processEvents()
                    qimg = vp.grabFramebuffer().convertToFormat(vp.grabFramebuffer().Format.Format_RGBA8888)
                    full_arr = np.frombuffer(
                        qimg.constBits(),
                        dtype=np.uint8,
                        count=qimg.height() * qimg.width() * 4,
                    ).reshape((qimg.height(), qimg.width(), 4)).copy()
                    rect = vp.frame_rect()
                    assert rect is not None
                    fx0, fy0, fw, fh = rect
                    dpr_x = qimg.width() / max(1.0, float(vp.width()))
                    dpr_y = qimg.height() / max(1.0, float(vp.height()))
                    x0 = max(0, int(round(fx0 * dpr_x)))
                    y0 = max(0, int(round(fy0 * dpr_y)))
                    x1 = min(qimg.width(), int(round((fx0 + fw) * dpr_x)))
                    y1 = min(qimg.height(), int(round((fy0 + fh) * dpr_y)))
                    cropped = full_arr[y0:y1, x0:x1]
                    if cropped.shape[1] != rw or cropped.shape[0] != rh:
                        cropped = np.asarray(
                            Image.fromarray(cropped, mode="RGBA").resize((rw, rh), Image.Resampling.BOX),
                            dtype=np.uint8,
                        )
                finally:
                    vp.close()
                    vp.deleteLater()
                    app.processEvents()

                cy_rgba = np.asarray(Image.open(item["out"]).convert("RGBA"), dtype=np.uint8)
                self.assertEqual(cy_rgba.shape[:2], (rh, rw))
                bg_rgb = (255, 255, 255) if use_white_bg else (14, 18, 22)
                iou, cerr, gl_px, cy_px = _compute_mask_metrics(cropped, cy_rgba, bg_rgb=bg_rgb)
                results.append((c["name"], iou, cerr, gl_px, cy_px))

            summary_lines = [f"{nm}: IoU={iou:.4f}, cerr={cerr:.2f}px (gl={gp}, cy={cp})" for nm, iou, cerr, gp, cp in results]
            print("\n[Parity Summary]\n" + "\n".join(summary_lines))
            for nm, iou, cerr, gl_px, cy_px in results:
                self.assertGreaterEqual(iou, 0.97, f"{nm} IoU={iou:.4f} < 0.97 (gl={gl_px}, cy={cy_px})")
                self.assertLessEqual(cerr, 1.5, f"{nm} centroid error={cerr:.2f} px > 1.5 px")

    def test_persp_annotation_projection_respects_letterbox_offset_and_unit_labels(self) -> None:
        from atmos_studio.viewport3d import (
            ViewportScene,
            compute_annotation_arc_points,
            compute_annotation_visual,
            quat_to_axes,
        )

        struct = {
            "symbols": ["Pt", "C", "O"],
            "positions": [[5.0, 5.0, 8.85], [5.0, 5.0, 10.70], [5.0, 5.0, 11.85]],
            "cell": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 20.0]],
            "pbc": [True, True, False],
            "has_cell": True,
            "origin": [0.0, 0.0, 0.0],
        }
        vp = ViewportScene.from_neutral_dict(struct, style={}, show_cell=True, show_atoms=True)
        vp.camera_type = "PERSP"
        vp.dof_enabled = True
        fx0, fy0 = 135.0, 42.0
        fw, fh = 600.0, 600.0
        cx0 = fx0 + fw * 0.5
        cy0 = fy0 + fh * 0.5
        px_per_a = fw / max(1e-3, vp.ortho_scale)
        right, up, _back = quat_to_axes(vp.quat)

        # 1. Distance segment endpoints in PERSP must include (fx0, fy0) letterbox offset
        #    AND bare numeric label "1.85" must preserve computed "1.85 Å" unit
        ann_dist = {"kind": "distance", "indices": [0, 1], "label": "1.85"}
        vis = compute_annotation_visual(
            ann_dist, vp, cx0, cy0, px_per_a, right, up, fw=fw, fh=fh, res_w=1400, res_h=1400
        )
        self.assertIsNotNone(vis)
        segs, _anchor, badge, _col = vis
        p0_exp = vp.project_point_px(vp.positions[0], fw, fh, 1400, 1400)
        p1_exp = vp.project_point_px(vp.positions[1], fw, fh, 1400, 1400)
        self.assertIsNotNone(p0_exp)
        self.assertIsNotNone(p1_exp)
        self.assertAlmostEqual(segs[0][0][0], fx0 + p0_exp[0], places=3)
        self.assertAlmostEqual(segs[0][0][1], fy0 + p0_exp[1], places=3)
        self.assertAlmostEqual(segs[0][1][0], fx0 + p1_exp[0], places=3)
        self.assertAlmostEqual(segs[0][1][1], fy0 + p1_exp[1], places=3)
        self.assertEqual(badge, "1.85 Å")

        # 2. Angle arc points in PERSP must also include (fx0, fy0) letterbox offset
        ann_ang = {"kind": "angle", "indices": [0, 1, 2]}
        arc_pts = compute_annotation_arc_points(
            ann_ang, vp, cx0, cy0, px_per_a, right, up, fw=fw, fh=fh, res_w=1400, res_h=1400
        )
        self.assertGreaterEqual(len(arc_pts), 4)
        for ax, ay in arc_pts:
            self.assertGreaterEqual(ax, fx0)
            self.assertLessEqual(ax, fx0 + fw)
            self.assertGreaterEqual(ay, fy0)
            self.assertLessEqual(ay, fy0 + fh)


if __name__ == "__main__":
    unittest.main()
