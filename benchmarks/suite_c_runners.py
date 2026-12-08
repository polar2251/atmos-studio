"""Subprocess runners for Suite B/C external & cross-engine benchmarks.

This module intentionally imports only stdlib, NumPy, and Pillow at module scope
so it can execute inside either the base ATMOS Python environment or an isolated
OVITO ``uv`` virtual environment without cross-polluting dependencies.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
from pathlib import Path
import sys
import time
import tracemalloc
from typing import Any

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent


def get_process_memory_mb() -> tuple[float, float]:
    """Return ``(current_rss_mb, peak_rss_mb)`` using psutil and OS primitives."""
    cur_mb: float | None = None
    peak_mb: float | None = None
    try:
        import psutil  # type: ignore[import-not-found]

        mi = psutil.Process(os.getpid()).memory_info()
        cur_mb = float(mi.rss) / (1024.0 * 1024.0)
        peak_raw = getattr(mi, "peak_wset", None)
        if peak_raw is not None:
            peak_mb = float(peak_raw) / (1024.0 * 1024.0)
    except Exception:
        pass

    if sys.platform.startswith("win") and (cur_mb is None or peak_mb is None):
        try:
            import ctypes.wintypes as wt

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wt.DWORD),
                    ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            psapi = ctypes.WinDLL("psapi")
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = wt.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
            psapi.GetProcessMemoryInfo.restype = wt.BOOL
            hproc = k32.GetCurrentProcess()
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            if psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                if cur_mb is None:
                    cur_mb = float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
                if peak_mb is None:
                    peak_mb = float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            pass

    if not sys.platform.startswith("win") and peak_mb is None:
        try:
            import resource  # type: ignore[import-not-found]

            ru = resource.getrusage(resource.RUSAGE_SELF)
            rss = float(ru.ru_maxrss)
            ru_mb = rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
            peak_mb = ru_mb
            if cur_mb is None:
                cur_mb = ru_mb
        except Exception:
            pass

    c = float(cur_mb or 0.0)
    p = max(c, float(peak_mb or 0.0))
    return c, p


def verify_png_render(png_path: Path, expected_res: tuple[int, int]) -> dict[str, Any]:
    """Verify rendered PNG exists, matches resolution, has finite pixels, and is non-empty."""
    if not png_path.is_file():
        return {"ok": False, "error": f"Missing PNG: {png_path}"}
    with Image.open(png_path) as im:
        rgba = im.convert("RGBA")
        w, h = rgba.size
        arr = np.asarray(rgba, dtype=np.float32)
    if arr.size == 0 or not bool(np.all(np.isfinite(arr))):
        return {"ok": False, "error": f"Non-finite or empty image array: {png_path}"}
    exp_w, exp_h = int(expected_res[0]), int(expected_res[1])
    if (w, h) != (exp_w, exp_h):
        return {"ok": False, "error": f"Resolution mismatch {(w, h)} != {(exp_w, exp_h)}"}
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    bg = rgb[0, 0]
    diff = np.max(np.abs(rgb - bg[None, None, :]), axis=2)
    non_bg_mask = (diff > 3.0) | (alpha > 12.0 if bg.sum() < 10.0 and alpha[0, 0] < 12.0 else diff > 3.0)
    non_bg_frac = float(np.mean(non_bg_mask))
    std_rgb = float(np.std(rgb))
    ok = non_bg_frac > 0.001 and std_rgb > 0.5
    return {
        "ok": ok,
        "width": w,
        "height": h,
        "non_bg_frac": round(non_bg_frac, 4),
        "rgb_std": round(std_rgb, 3),
        "file_bytes": int(png_path.stat().st_size),
    }


def _configure_ovito_pipeline(cfg: dict[str, Any]) -> Any:
    from ovito.io import import_file
    from ovito.modifiers import (
        CoordinationPolyhedraModifier,
        CreateBondsModifier,
        CreateIsosurfaceModifier,
        SelectTypeModifier,
    )

    scene_id = str(cfg["scene_id"])
    struct_path = str(cfg["structure_path"])
    pipe = import_file(struct_path)

    if scene_id in ("cu_108", "cu_13500", "cu_108000"):
        pass
    elif scene_id == "batio3_2560":
        pipe.modifiers.append(CreateBondsModifier(cutoff=2.35))
        pipe.modifiers.append(SelectTypeModifier(operate_on="particles", property="Particle Type", types={"Ti"}))
        pipe.modifiers.append(CoordinationPolyhedraModifier())
    elif scene_id == "co_pt111_chgdiff":
        pipe.modifiers.append(CreateBondsModifier(cutoff=2.3))
        pipe.modifiers.append(CreateIsosurfaceModifier(operate_on="voxels:imported", property="Property", isolevel=0.015))
        pipe.modifiers.append(CreateIsosurfaceModifier(operate_on="voxels:imported", property="Property", isolevel=-0.015))

    pipe.add_to_scene()
    return pipe


def _make_ovito_renderer(engine: str) -> Any:
    from ovito.vis import OpenGLRenderer, TachyonRenderer

    if engine == "ovito_opengl":
        return OpenGLRenderer()
    if engine == "ovito_tachyon":
        return TachyonRenderer()
    raise ValueError(f"Unsupported OVITO engine: {engine}")


def run_ovito_cold(cfg: dict[str, Any]) -> dict[str, Any]:
    from ovito.vis import Viewport

    track_py = bool(cfg.get("measure_py_mem", False))
    if track_py:
        tracemalloc.start()
        if hasattr(tracemalloc, "reset_peak"):
            tracemalloc.reset_peak()
    res = (int(cfg["resolution"][0]), int(cfg["resolution"][1]))
    cam0 = cfg["orbit_cameras"][0]
    out_png = Path(cfg["out_png"])
    out_png.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pipe = _configure_ovito_pipeline(cfg)
    vp = Viewport(
        type=Viewport.Type.Perspective,
        camera_dir=tuple(float(x) for x in cam0["camera_dir"]),
        camera_up=tuple(float(x) for x in cam0["camera_up"]),
    )
    vp.zoom_all(size=res)
    renderer = _make_ovito_renderer(cfg["engine"])
    vp.render_image(filename=str(out_png), size=res, renderer=renderer)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    pipe.remove_from_scene()

    peak_py_bytes = tracemalloc.get_traced_memory()[1] if track_py else 0
    _, peak_rss_mb = get_process_memory_mb()
    check = verify_png_render(out_png, res)
    return {
        "elapsed_ms": round(elapsed_ms, 3),
        "peak_py_mb": round(peak_py_bytes / (1024.0 * 1024.0), 3) if track_py else None,
        "peak_rss_mb": round(peak_rss_mb, 3),
        "render_check": check,
    }


def run_ovito_warm_orbit(cfg: dict[str, Any]) -> dict[str, Any]:
    from ovito.vis import Viewport

    track_py = bool(cfg.get("measure_py_mem", False))
    if track_py:
        tracemalloc.start()
        if hasattr(tracemalloc, "reset_peak"):
            tracemalloc.reset_peak()
    res = (int(cfg["resolution"][0]), int(cfg["resolution"][1]))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = list(cfg["orbit_cameras"])

    t_setup0 = time.perf_counter()
    pipe = _configure_ovito_pipeline(cfg)
    vp = Viewport(
        type=Viewport.Type.Perspective,
        camera_dir=tuple(float(x) for x in cams[0]["camera_dir"]),
        camera_up=tuple(float(x) for x in cams[0]["camera_up"]),
    )
    renderer = _make_ovito_renderer(cfg["engine"])
    setup_ms = (time.perf_counter() - t_setup0) * 1000.0

    view_runs_ms: list[float] = []
    checks: list[dict[str, Any]] = []
    for idx, cam in enumerate(cams):
        out_png = out_dir / f"ovito_orbit_{idx:02d}.png"
        t0 = time.perf_counter()
        vp.camera_dir = tuple(float(x) for x in cam["camera_dir"])
        vp.camera_up = tuple(float(x) for x in cam["camera_up"])
        vp.zoom_all(size=res)
        vp.render_image(filename=str(out_png), size=res, renderer=renderer)
        view_runs_ms.append((time.perf_counter() - t0) * 1000.0)
        checks.append(verify_png_render(out_png, res))

    pipe.remove_from_scene()
    peak_py_bytes = tracemalloc.get_traced_memory()[1] if track_py else 0
    _, peak_rss_mb = get_process_memory_mb()
    return {
        "setup_ms": round(setup_ms, 3),
        "view_0_ms": round(view_runs_ms[0], 3),
        "orbit_1_to_9_runs_ms": [round(x, 3) for x in view_runs_ms[1:]],
        "all_10_views_runs_ms": [round(x, 3) for x in view_runs_ms],
        "total_10_views_ms": round(setup_ms + sum(view_runs_ms), 3),
        "peak_py_mb": round(peak_py_bytes / (1024.0 * 1024.0), 3) if track_py else None,
        "peak_rss_mb": round(peak_rss_mb, 3),
        "non_bg_frac_median": round(float(np.median([c.get("non_bg_frac", 0.0) for c in checks])), 4),
        "all_renders_ok": all(bool(c.get("ok")) for c in checks),
        "render_checks": checks,
    }


def _ase_rotation_from_camera(camera_dir: list[float], camera_up: list[float]) -> str:
    from scipy.spatial.transform import Rotation

    fwd = np.asarray(camera_dir, dtype=np.float64)
    fwd /= max(1e-12, float(np.linalg.norm(fwd)))
    up = np.asarray(camera_up, dtype=np.float64)
    up /= max(1e-12, float(np.linalg.norm(up)))
    back = -fwd
    right = np.cross(fwd, up)
    n_r = float(np.linalg.norm(right))
    if n_r < 1e-8:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= n_r
    cam_up = np.cross(right, fwd)
    cam_up /= max(1e-12, float(np.linalg.norm(cam_up)))
    rot_mat = np.vstack([right, cam_up, back])
    rx, ry, rz = Rotation.from_matrix(rot_mat).as_euler("xyz", degrees=True)
    return f"{rx:.3f}x,{ry:.3f}y,{rz:.3f}z"


def run_ase_cold(cfg: dict[str, Any]) -> dict[str, Any]:
    import ase.io
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ase.visualize.plot import plot_atoms

    track_py = bool(cfg.get("measure_py_mem", False))
    if track_py:
        tracemalloc.start()
        if hasattr(tracemalloc, "reset_peak"):
            tracemalloc.reset_peak()
    res = (int(cfg["resolution"][0]), int(cfg["resolution"][1]))
    cam0 = cfg["orbit_cameras"][0]
    out_png = Path(cfg["out_png"])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    rot_str = _ase_rotation_from_camera(cam0["camera_dir"], cam0["camera_up"])

    t0 = time.perf_counter()
    atoms = ase.io.read(str(cfg["structure_path"]))
    fig, ax = plt.subplots(figsize=(res[0] / 100.0, res[1] / 100.0), dpi=100)
    plot_atoms(atoms, ax, radii=0.5, rotation=rot_str)
    ax.set_axis_off()
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    fig.savefig(str(out_png), dpi=100)
    plt.close(fig)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    peak_py_bytes = tracemalloc.get_traced_memory()[1] if track_py else 0
    _, peak_rss_mb = get_process_memory_mb()
    check = verify_png_render(out_png, res)
    return {
        "elapsed_ms": round(elapsed_ms, 3),
        "peak_py_mb": round(peak_py_bytes / (1024.0 * 1024.0), 3) if track_py else None,
        "peak_rss_mb": round(peak_rss_mb, 3),
        "render_check": check,
    }


def run_ase_warm_orbit(cfg: dict[str, Any]) -> dict[str, Any]:
    import ase.io
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ase.visualize.plot import plot_atoms

    track_py = bool(cfg.get("measure_py_mem", False))
    if track_py:
        tracemalloc.start()
        if hasattr(tracemalloc, "reset_peak"):
            tracemalloc.reset_peak()
    res = (int(cfg["resolution"][0]), int(cfg["resolution"][1]))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = list(cfg["orbit_cameras"])

    t_setup0 = time.perf_counter()
    atoms = ase.io.read(str(cfg["structure_path"]))
    setup_ms = (time.perf_counter() - t_setup0) * 1000.0

    view_runs_ms: list[float] = []
    checks: list[dict[str, Any]] = []
    for idx, cam in enumerate(cams):
        out_png = out_dir / f"ase_orbit_{idx:02d}.png"
        rot_str = _ase_rotation_from_camera(cam["camera_dir"], cam["camera_up"])
        t0 = time.perf_counter()
        fig, ax = plt.subplots(figsize=(res[0] / 100.0, res[1] / 100.0), dpi=100)
        plot_atoms(atoms, ax, radii=0.5, rotation=rot_str)
        ax.set_axis_off()
        fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
        fig.savefig(str(out_png), dpi=100)
        plt.close(fig)
        view_runs_ms.append((time.perf_counter() - t0) * 1000.0)
        checks.append(verify_png_render(out_png, res))

    peak_py_bytes = tracemalloc.get_traced_memory()[1] if track_py else 0
    _, peak_rss_mb = get_process_memory_mb()
    return {
        "setup_ms": round(setup_ms, 3),
        "view_0_ms": round(view_runs_ms[0], 3),
        "orbit_1_to_9_runs_ms": [round(x, 3) for x in view_runs_ms[1:]],
        "all_10_views_runs_ms": [round(x, 3) for x in view_runs_ms],
        "total_10_views_ms": round(setup_ms + sum(view_runs_ms), 3),
        "peak_py_mb": round(peak_py_bytes / (1024.0 * 1024.0), 3) if track_py else None,
        "peak_rss_mb": round(peak_rss_mb, 3),
        "non_bg_frac_median": round(float(np.median([c.get("non_bg_frac", 0.0) for c in checks])), 4),
        "all_renders_ok": all(bool(c.get("ok")) for c in checks),
        "render_checks": checks,
    }


def _prepare_atmos_scene(cfg: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from atmos_studio.convert import attach_volumetric_isosurface_to_payload, atoms_to_neutral_dict, read_structure
    from atmos_studio.core.schema import upgrade_legacy_dict, validate_style_dict
    from atmos_studio.viewport3d import ViewportScene, find_coordination_polyhedra

    style = validate_style_dict(
        upgrade_legacy_dict(json.loads(Path(cfg["style_path"]).read_text(encoding="utf-8")), kind="style")
    )
    struct_path = Path(cfg["structure_path"])
    if struct_path.suffix.lower() == ".json":
        payload = json.loads(struct_path.read_text(encoding="utf-8"))
    else:
        payload = dict(atoms_to_neutral_dict(read_structure(struct_path), source=str(struct_path)))

    iso_cfg = style.get("isosurfaces")
    if iso_cfg and not payload.get("isosurfaces"):
        if payload.get("volumetric"):
            payload = attach_volumetric_isosurface_to_payload(payload, iso_spec=iso_cfg)
        elif struct_path.suffix.lower() in (".cube", ".cub"):
            payload = attach_volumetric_isosurface_to_payload(payload, iso_path=struct_path, iso_spec=iso_cfg)

    poly_cfg = style.get("polyhedra")
    if isinstance(poly_cfg, dict) and poly_cfg.get("enabled") and not payload.get("polyhedra"):
        payload["polyhedra"] = find_coordination_polyhedra(
            payload.get("symbols", []),
            payload.get("positions", []),
            style=style,
            cell_vecs=payload.get("cell") if payload.get("has_cell") else None,
            pbc=payload.get("pbc"),
        )

    scene = ViewportScene.from_neutral_dict(payload, style=style)
    return scene, style


def run_atmos_gl_cold(cfg: dict[str, Any]) -> dict[str, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication
    from OpenGL import GL as gl
    from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport

    track_py = bool(cfg.get("measure_py_mem", False))
    if track_py:
        tracemalloc.start()
        if hasattr(tracemalloc, "reset_peak"):
            tracemalloc.reset_peak()
    res = (int(cfg["resolution"][0]), int(cfg["resolution"][1]))
    out_png = Path(cfg["out_png"])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cam0 = cfg["orbit_cameras"][0]

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(0)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication.instance() or QApplication([])
    dpr = max(1.0, float(app.primaryScreen().devicePixelRatio())) if app.primaryScreen() else 1.0
    w_log = max(16, int(round(res[0] / dpr)))
    h_log = max(16, int(round(res[1] / dpr)))

    t0 = time.perf_counter()
    scene, _ = _prepare_atmos_scene(cfg)
    scene.apply_view_dict(cam0["view_dict"], aspect=res[0] / max(1, res[1]), fit_override=True)
    vp = AtomicGLViewport()
    vp.setFormat(fmt)
    vp.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    vp.resize(w_log, h_log)
    vp.show()
    app.processEvents()
    if not vp.gl_active:
        vp.close()
        return {"skipped": True, "reason": "OpenGL context unavailable"}
    vp.set_scene(scene, res_w=res[0], res_h=res[1], dark_backdrop=False, backdrop_mode="white")
    vp.repaint()
    vp.makeCurrent()
    gl.glFinish()
    vp.doneCurrent()
    qimg = vp.grabFramebuffer()
    if (qimg.width(), qimg.height()) != res:
        qimg = qimg.scaled(res[0], res[1])
    qimg.save(str(out_png), "PNG")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    vp.close()
    vp.deleteLater()
    app.processEvents()

    peak_py_bytes = tracemalloc.get_traced_memory()[1] if track_py else 0
    _, peak_rss_mb = get_process_memory_mb()
    check = verify_png_render(out_png, res)
    return {
        "elapsed_ms": round(elapsed_ms, 3),
        "peak_py_mb": round(peak_py_bytes / (1024.0 * 1024.0), 3) if track_py else None,
        "peak_rss_mb": round(peak_rss_mb, 3),
        "render_check": check,
    }


def run_atmos_gl_warm_orbit(cfg: dict[str, Any]) -> dict[str, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QSurfaceFormat
    from PySide6.QtWidgets import QApplication
    from OpenGL import GL as gl
    from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport

    track_py = bool(cfg.get("measure_py_mem", False))
    if track_py:
        tracemalloc.start()
        if hasattr(tracemalloc, "reset_peak"):
            tracemalloc.reset_peak()
    res = (int(cfg["resolution"][0]), int(cfg["resolution"][1]))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = list(cfg["orbit_cameras"])

    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(0)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication.instance() or QApplication([])
    dpr = max(1.0, float(app.primaryScreen().devicePixelRatio())) if app.primaryScreen() else 1.0
    w_log = max(16, int(round(res[0] / dpr)))
    h_log = max(16, int(round(res[1] / dpr)))

    t_setup0 = time.perf_counter()
    scene, _ = _prepare_atmos_scene(cfg)
    vp = AtomicGLViewport()
    vp.setFormat(fmt)
    vp.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    vp.resize(w_log, h_log)
    vp.show()
    app.processEvents()
    if not vp.gl_active:
        vp.close()
        return {"skipped": True, "reason": "OpenGL context unavailable"}
    vp.set_scene(scene, res_w=res[0], res_h=res[1], dark_backdrop=False, backdrop_mode="white")
    setup_ms = (time.perf_counter() - t_setup0) * 1000.0

    view_runs_ms: list[float] = []
    checks: list[dict[str, Any]] = []
    for idx, cam in enumerate(cams):
        out_png = out_dir / f"atmos_gl_orbit_{idx:02d}.png"
        t0 = time.perf_counter()
        scene.apply_view_dict(cam["view_dict"], aspect=res[0] / max(1, res[1]), fit_override=True)
        vp.repaint()
        vp.makeCurrent()
        gl.glFinish()
        vp.doneCurrent()
        qimg = vp.grabFramebuffer()
        if (qimg.width(), qimg.height()) != res:
            qimg = qimg.scaled(res[0], res[1])
        qimg.save(str(out_png), "PNG")
        view_runs_ms.append((time.perf_counter() - t0) * 1000.0)
        checks.append(verify_png_render(out_png, res))

    vp.close()
    vp.deleteLater()
    app.processEvents()

    peak_py_bytes = tracemalloc.get_traced_memory()[1] if track_py else 0
    _, peak_rss_mb = get_process_memory_mb()
    return {
        "setup_ms": round(setup_ms, 3),
        "view_0_ms": round(view_runs_ms[0], 3),
        "orbit_1_to_9_runs_ms": [round(x, 3) for x in view_runs_ms[1:]],
        "all_10_views_runs_ms": [round(x, 3) for x in view_runs_ms],
        "total_10_views_ms": round(setup_ms + sum(view_runs_ms), 3),
        "peak_py_mb": round(peak_py_bytes / (1024.0 * 1024.0), 3) if track_py else None,
        "peak_rss_mb": round(peak_rss_mb, 3),
        "non_bg_frac_median": round(float(np.median([c.get("non_bg_frac", 0.0) for c in checks])), 4),
        "all_renders_ok": all(bool(c.get("ok")) for c in checks),
        "render_checks": checks,
    }


def run_atmos_cycles_warm_orbit(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run symmetric end-to-end warm Cycles 10-orbit sequence from raw or prebuilt file."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import queue
    import subprocess
    import tempfile
    import threading
    from atmos_studio.cli import package_dir
    from atmos_studio.convert import attach_volumetric_isosurface_to_payload, atoms_to_neutral_dict, read_structure
    from atmos_studio.core.schema import upgrade_legacy_dict, validate_style_dict
    from atmos_studio.viewport3d import find_coordination_polyhedra

    track_py = bool(cfg.get("measure_py_mem", False))
    if track_py:
        tracemalloc.start()
        if hasattr(tracemalloc, "reset_peak"):
            tracemalloc.reset_peak()
    res = (int(cfg["resolution"][0]), int(cfg["resolution"][1]))
    samples = int(cfg["samples"])
    blender_exe = str(cfg["blender_exe"])
    style_path = Path(cfg["style_path"])
    struct_path = Path(cfg["structure_path"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = list(cfg["orbit_cameras"])
    daemon_timeout_s = float(cfg.get("daemon_timeout_s", 180.0))

    cycles_backend: str | None = None
    with tempfile.TemporaryDirectory(prefix="atmos_c_warm_cyc_") as td:
        td_p = Path(td)
        t_prep0 = time.perf_counter()
        style = validate_style_dict(
            upgrade_legacy_dict(json.loads(style_path.read_text(encoding="utf-8")), kind="style")
        )
        if struct_path.suffix.lower() == ".json":
            payload = json.loads(struct_path.read_text(encoding="utf-8"))
        else:
            payload = dict(atoms_to_neutral_dict(read_structure(struct_path), source=str(struct_path)))
        iso_cfg = style.get("isosurfaces")
        if iso_cfg and not payload.get("isosurfaces"):
            if payload.get("volumetric"):
                payload = attach_volumetric_isosurface_to_payload(payload, iso_spec=iso_cfg)
            elif struct_path.suffix.lower() in (".cube", ".cub"):
                payload = attach_volumetric_isosurface_to_payload(payload, iso_path=struct_path, iso_spec=iso_cfg)
        poly_cfg = style.get("polyhedra")
        if isinstance(poly_cfg, dict) and poly_cfg.get("enabled") and not payload.get("polyhedra"):
            payload["polyhedra"] = find_coordination_polyhedra(
                payload.get("symbols", []),
                payload.get("positions", []),
                style=style,
                cell_vecs=payload.get("cell") if payload.get("has_cell") else None,
                pbc=payload.get("pbc"),
            )
        neutral_json = td_p / "structure.json"
        neutral_json.write_text(json.dumps(payload), encoding="utf-8")
        view_files: list[Path] = []
        for idx, cam in enumerate(cams):
            vp = td_p / f"view_{idx:02d}.json"
            vp.write_text(json.dumps(cam["view_dict"]), encoding="utf-8")
            view_files.append(vp)
        preprocess_ms = (time.perf_counter() - t_prep0) * 1000.0

        env = os.environ.copy()
        env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
        scene_script = package_dir() / "scene_builder.py"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        t_boot0 = time.perf_counter()
        proc = subprocess.Popen(
            [
                blender_exe,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python",
                str(scene_script),
                "--",
                "--preview-server",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
            creationflags=creationflags,
        )
        view_runs_ms: list[float] = []
        checks: list[dict[str, Any]] = []
        try:
            assert proc.stdin is not None and proc.stdout is not None
            out_q: queue.Queue[str | None] = queue.Queue()

            def _drain() -> None:
                try:
                    assert proc.stdout is not None
                    for ln in proc.stdout:
                        out_q.put(ln)
                finally:
                    out_q.put(None)

            threading.Thread(target=_drain, daemon=True).start()

            def _wait_marker(timeout_s: float) -> str | None:
                nonlocal cycles_backend
                deadline = time.monotonic() + timeout_s
                while True:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise TimeoutError(f"Blender warm daemon timed out after {timeout_s:.1f}s")
                    try:
                        item = out_q.get(timeout=min(1.0, rem))
                    except queue.Empty:
                        continue
                    if item is None:
                        return None
                    sl = item.strip()
                    if cycles_backend is None and "Using Cycles backend:" in sl:
                        cycles_backend = sl.split("Using Cycles backend:", 1)[1].strip()
                    if sl == "PREVIEW_READY" or sl.startswith(("PREVIEW_DONE ", "PREVIEW_ERR ")):
                        return sl

            if _wait_marker(min(60.0, daemon_timeout_s)) != "PREVIEW_READY":
                raise RuntimeError("Blender warm daemon failed to start")
            startup_ms = (time.perf_counter() - t_boot0) * 1000.0

            for idx, vp in enumerate(view_files):
                out_png = out_dir / f"atmos_cycles_orbit_{idx:02d}.png"
                cmd_obj = {
                    "action": "render",
                    "mode": "final",
                    "seq": idx,
                    "scene_key": str(cfg["scene_id"]),
                    "geom_key": str(cfg["scene_id"]) + "_geom",
                    "structure": str(neutral_json),
                    "style": str(style_path),
                    "view": str(vp),
                    "resolution": [res[0], res[1]],
                    "samples": samples,
                    "out": str(out_png),
                }
                t0 = time.perf_counter()
                proc.stdin.write(json.dumps(cmd_obj) + "\n")
                proc.stdin.flush()
                marker = _wait_marker(daemon_timeout_s)
                if marker is None or not marker.startswith("PREVIEW_DONE "):
                    raise RuntimeError(f"Blender warm daemon failed at view {idx}: {marker}")
                view_runs_ms.append((time.perf_counter() - t0) * 1000.0)
                checks.append(verify_png_render(out_png, res))
            proc.stdin.write(json.dumps({"action": "quit"}) + "\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    peak_py_bytes = tracemalloc.get_traced_memory()[1] if track_py else 0
    _, peak_rss_mb = get_process_memory_mb()
    return {
        "cycles_backend": cycles_backend,
        "preprocess_ms": round(preprocess_ms, 3),
        "setup_ms": round(preprocess_ms + startup_ms, 3),
        "startup_ms": round(startup_ms, 3),
        "view_0_ms": round(view_runs_ms[0], 3),
        "orbit_1_to_9_runs_ms": [round(x, 3) for x in view_runs_ms[1:]],
        "all_10_views_runs_ms": [round(x, 3) for x in view_runs_ms],
        "total_10_views_ms": round(preprocess_ms + startup_ms + sum(view_runs_ms), 3),
        "peak_py_mb": round(peak_py_bytes / (1024.0 * 1024.0), 3) if track_py else None,
        "peak_rss_mb": round(peak_rss_mb, 3),
        "non_bg_frac_median": round(float(np.median([c.get("non_bg_frac", 0.0) for c in checks])), 4),
        "all_renders_ok": all(bool(c.get("ok")) for c in checks),
        "render_checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Suite B/C subprocess runner")
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "ovito_cold",
            "ovito_warm",
            "ase_cold",
            "ase_warm",
            "atmos_gl_cold",
            "atmos_gl_warm",
            "atmos_cycles_warm",
        ),
    )
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))

    gc.collect()
    if args.mode == "ovito_cold":
        res = run_ovito_cold(cfg)
    elif args.mode == "ovito_warm":
        res = run_ovito_warm_orbit(cfg)
    elif args.mode == "ase_cold":
        res = run_ase_cold(cfg)
    elif args.mode == "ase_warm":
        res = run_ase_warm_orbit(cfg)
    elif args.mode == "atmos_gl_cold":
        res = run_atmos_gl_cold(cfg)
    elif args.mode == "atmos_gl_warm":
        res = run_atmos_gl_warm_orbit(cfg)
    elif args.mode == "atmos_cycles_warm":
        res = run_atmos_cycles_warm_orbit(cfg)
    else:
        raise ValueError(args.mode)

    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
