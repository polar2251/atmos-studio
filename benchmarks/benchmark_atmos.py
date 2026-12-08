"""Reproducible falsification-driven benchmark suite for ATMOS Studio v1.0.

Implements three pre-registered benchmark suites (``benchmarks/protocol.json``):
  - Suite A: Internal scalability (FCC Cu 108..108,000 atoms, LiPS MD
    2,679..107,160 atoms, native Windows OpenGL 3.3 VBO upload & orbit drag
    with Adaptive Drag LOD ON/OFF, BaTiO3 coordination polyhedra, and
    120^3..240^3 pure-NumPy Marching Cubes + end-to-end .cube parsing).
  - Suite B: Warm Blender Cycles daemon (--preview-server, mode='final') vs
    Cold CLI (python -m atmos_studio.cli render) on a composite CO/Pt(111)
    publication scene (atoms + bonds + polyhedra + 3D vectors + +/- isosurfaces).
  - Suite C: Fair external comparison (ATMOS OpenGL/Cycles vs OVITO
    OpenGL/Tachyon vs ASE matplotlib, plus honest empirical omission records
    for batoms on Blender 5.2.3 LTS and absent ASE povray).

Preserves CI compatibility for:
  python benchmarks/benchmark_atmos.py --quick --no-blender
  tests/test_core_modules.py:test_benchmark_script_quick_mode
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Callable

import ase
from ase.build import bulk
import ase.io
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos_studio.cli import find_blender_executable, package_dir, resolve_style_path
from atmos_studio.convert import (
    attach_volumetric_isosurface_to_payload,
    atoms_to_neutral_dict,
    convert_file,
)
from atmos_studio.core.isosurface import (
    extract_isosurface_mesh,
    extract_isosurfaces_from_grid,
    load_volumetric_grid,
)
from atmos_studio.core.preview_worker import BlenderPreviewWorker
from atmos_studio.core.schema import upgrade_legacy_dict, validate_style_dict, validate_view_dict
from atmos_studio.viewport3d import (
    ViewportScene,
    _find_bonds,
    find_coordination_polyhedra,
    orbit_quat,
    preset_to_quat,
    quat_to_axes,
)
from benchmarks.suite_c_runners import get_process_memory_mb, verify_png_render


DEFAULT_PROTOCOL_PATH = Path(__file__).resolve().parent / "protocol.json"


# ---------------------------------------------------------------------------
# Statistical, Memory & Process-Tree Helpers
# ---------------------------------------------------------------------------


def compute_timing_stats(runs_ms: list[float]) -> dict[str, Any]:
    """Compute pre-registered timing statistics from raw millisecond samples."""
    if not runs_ms:
        return {
            "runs_ms": [],
            "median_ms": 0.0,
            "iqr_ms": 0.0,
            "q25_ms": 0.0,
            "q75_ms": 0.0,
            "mean_ms": 0.0,
            "std_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    arr = np.asarray(runs_ms, dtype=np.float64)
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    return {
        "runs_ms": [round(float(x), 3) for x in runs_ms],
        "median_ms": round(float(np.median(arr)), 3),
        "iqr_ms": round(float(q75 - q25), 3),
        "q25_ms": round(float(q25), 3),
        "q75_ms": round(float(q75), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "std_ms": round(float(statistics.stdev(runs_ms)) if len(runs_ms) > 1 else 0.0, 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _bootstrap_ratio_ci(
    num_samples: list[float],
    den_samples: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261208,
) -> list[float] | None:
    """Return 95% percentile bootstrap CI [lo, hi] for median(num) / median(den)."""
    if not num_samples or not den_samples:
        return None
    rng = np.random.default_rng(seed)
    num_arr = np.asarray(num_samples, dtype=np.float64)
    den_arr = np.asarray(den_samples, dtype=np.float64)
    num_idx = rng.integers(0, len(num_arr), size=(n_boot, len(num_arr)))
    den_idx = rng.integers(0, len(den_arr), size=(n_boot, len(den_arr)))
    num_med = np.median(num_arr[num_idx], axis=1)
    den_med = np.maximum(1e-6, np.median(den_arr[den_idx], axis=1))
    ratios = num_med / den_med
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def _measure_fn(
    fn: Callable[[], Any],
    *,
    repeats: int = 5,
    warmup: int = 1,
    reset_fn: Callable[[], None] | None = None,
) -> tuple[dict[str, Any], Any]:
    """Run warmup + timed repeats WITHOUT tracemalloc, then 1 separate pass for peak_py_mb."""
    last_val: Any = None
    for _ in range(max(0, warmup)):
        if reset_fn is not None:
            reset_fn()
        last_val = fn()

    runs_ms: list[float] = []
    for _ in range(max(1, repeats)):
        if reset_fn is not None:
            reset_fn()
        t0 = time.perf_counter()
        last_val = fn()
        runs_ms.append((time.perf_counter() - t0) * 1000.0)

    # Dedicated untimed pass for Python allocation peak (zero overhead on timed runs)
    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    if hasattr(tracemalloc, "reset_peak"):
        tracemalloc.reset_peak()
    cur_before_mb, _ = get_process_memory_mb()
    if reset_fn is not None:
        reset_fn()
    last_val = fn()
    _, peak_py_bytes = tracemalloc.get_traced_memory()
    if not was_tracing:
        tracemalloc.stop()
    cur_rss_mb, peak_rss_mb = get_process_memory_mb()

    stats = compute_timing_stats(runs_ms)
    stats["peak_py_mb"] = round(float(peak_py_bytes) / (1024.0 * 1024.0), 3)
    stats["rss_delta_mb"] = round(max(0.0, cur_rss_mb - cur_before_mb), 3)
    stats["peak_rss_mb"] = round(max(peak_rss_mb, cur_rss_mb), 3)
    return stats, last_val


def _win32_child_peak_rss_mb(proc: subprocess.Popen[Any]) -> float | None:
    """Read PeakWorkingSetSize from an exited Windows process handle."""
    if not sys.platform.startswith("win"):
        return None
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
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(int(proc._handle), ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0), 3)
    except Exception:
        pass
    return None


def _run_subprocess_job_timed(
    cmd: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run a subprocess in a kill-on-close JobObject, capturing wall time and memory."""
    job_handle = None
    if sys.platform.startswith("win"):
        try:
            import ctypes.wintypes as wt

            class _IO_COUNTERS_INIT(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOB_BASIC_INIT(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wt.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wt.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wt.DWORD),
                    ("SchedulingClass", wt.DWORD),
                ]

            class _JOB_EXTENDED_INIT(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOB_BASIC_INIT),
                    ("IoInfo", _IO_COUNTERS_INIT),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32")
            k32.CreateJobObjectW.argtypes = [wt.LPVOID, wt.LPCWSTR]
            k32.CreateJobObjectW.restype = wt.HANDLE
            k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
            k32.AssignProcessToJobObject.restype = wt.BOOL
            k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, wt.LPVOID, wt.DWORD]
            k32.SetInformationJobObject.restype = wt.BOOL
            job_handle = k32.CreateJobObjectW(None, None)
            if job_handle:
                ext_init = _JOB_EXTENDED_INIT()
                # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE == 0x2000
                ext_init.BasicLimitInformation.LimitFlags = 0x00002000
                k32.SetInformationJobObject(job_handle, 9, ctypes.byref(ext_init), ctypes.sizeof(ext_init))
        except Exception:
            job_handle = None

    t0 = time.perf_counter()
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=creationflags,
    )
    if job_handle is not None and sys.platform.startswith("win"):
        try:
            k32 = ctypes.WinDLL("kernel32")
            k32.AssignProcessToJobObject(job_handle, int(proc._handle))
        except Exception:
            pass

    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        if job_handle is not None and sys.platform.startswith("win"):
            try:
                k32 = ctypes.WinDLL("kernel32")
                k32.TerminateJobObject(job_handle, 1)
                k32.CloseHandle(job_handle)
            except Exception:
                pass
            job_handle = None
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "returncode": -1,
            "timed_out": True,
            "elapsed_ms": round(elapsed_ms, 3),
            "stdout": stdout or "",
            "stderr": stderr or "",
            "peak_rss_mb": None,
            "peak_job_commit_mb": None,
        }

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    peak_rss_mb = _win32_child_peak_rss_mb(proc)
    peak_job_commit_mb: float | None = None
    if job_handle is not None and sys.platform.startswith("win"):
        try:
            import ctypes.wintypes as wt

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOB_BASIC(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wt.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wt.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wt.DWORD),
                    ("SchedulingClass", wt.DWORD),
                ]

            class _JOB_EXTENDED(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOB_BASIC),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32")
            ext = _JOB_EXTENDED()
            ret_len = wt.DWORD(0)
            # JobObjectExtendedLimitInformation == 9
            ok = k32.QueryInformationJobObject(job_handle, 9, ctypes.byref(ext), ctypes.sizeof(ext), ctypes.byref(ret_len))
            if ok and ext.PeakJobMemoryUsed > 0:
                peak_job_commit_mb = round(float(ext.PeakJobMemoryUsed) / (1024.0 * 1024.0), 3)
            k32.CloseHandle(job_handle)
        except Exception:
            pass

    return {
        "returncode": int(proc.returncode),
        "timed_out": False,
        "elapsed_ms": round(elapsed_ms, 3),
        "stdout": stdout or "",
        "stderr": stderr or "",
        "peak_rss_mb": peak_rss_mb,
        "peak_job_commit_mb": peak_job_commit_mb,
    }


def _wait_daemon_marker(
    stdout_pipe: Any,
    timeout_s: float = 120.0,
    on_line: Callable[[str], None] | None = None,
) -> tuple[str | None, list[str]]:
    """Read lines from a Blender --preview-server pipe with timeout protection."""
    import queue
    import threading

    q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        try:
            for ln in stdout_pipe:
                q.put(ln)
        finally:
            q.put(None)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    lines: list[str] = []
    deadline = time.monotonic() + float(timeout_s)
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            raise TimeoutError(f"Blender daemon timed out after {timeout_s:.1f}s waiting for marker")
        try:
            item = q.get(timeout=min(1.0, rem))
        except queue.Empty:
            continue
        if item is None:
            return None, lines
        sline = item.strip()
        lines.append(sline)
        if on_line is not None:
            on_line(sline)
        if sline == "PREVIEW_READY" or sline.startswith(("PREVIEW_DONE ", "PREVIEW_ERR ")):
            return sline, lines


def _median_ms(fn: Any, repeats: int = 5, warmup: int = 1) -> tuple[float, Any]:
    stats, last_val = _measure_fn(fn, repeats=repeats, warmup=warmup)
    return float(stats["median_ms"]), last_val


def load_protocol(protocol_path: Path | None = None) -> tuple[dict[str, Any], str]:
    """Load pre-registered benchmark protocol JSON and return ``(data, sha256)``."""
    p = protocol_path or DEFAULT_PROTOCOL_PATH
    raw = p.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8")), digest


# ---------------------------------------------------------------------------
# Environment Capture & External Probes
# ---------------------------------------------------------------------------


def _probe_total_ram_gb() -> float | None:
    if sys.platform.startswith("win"):
        try:
            import ctypes.wintypes as wt

            class _MEMSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wt.DWORD),
                    ("dwMemoryLoad", wt.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("sullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            k32 = ctypes.WinDLL("kernel32")
            st = _MEMSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            if k32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return round(float(st.ullTotalPhys) / (1024.0 ** 3), 2)
        except Exception:
            return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        psize = os.sysconf("SC_PAGE_SIZE")
        return round(float(pages * psize) / (1024.0 ** 3), 2)
    except Exception:
        return None


def _probe_opengl_info() -> dict[str, Any]:
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return {"available": False, "reason": "QT_QPA_PLATFORM=offscreen"}
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QSurfaceFormat
        from PySide6.QtWidgets import QApplication
        from OpenGL import GL as gl
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport

        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setSwapInterval(0)
        QSurfaceFormat.setDefaultFormat(fmt)

        app = QApplication.instance() or QApplication([])
        vp = AtomicGLViewport()
        vp.setFormat(fmt)
        vp.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        vp.resize(128, 128)
        vp.show()
        app.processEvents()
        if not vp.gl_active:
            vp.close()
            return {"available": False, "reason": "AtomicGLViewport.gl_active is False"}
        vp.makeCurrent()
        vendor = gl.glGetString(gl.GL_VENDOR)
        renderer = gl.glGetString(gl.GL_RENDERER)
        version = gl.glGetString(gl.GL_VERSION)
        vp.doneCurrent()
        vp.close()
        vp.deleteLater()
        app.processEvents()
        return {
            "available": True,
            "vendor": vendor.decode("utf-8", "replace") if isinstance(vendor, (bytes, bytearray)) else str(vendor),
            "renderer": renderer.decode("utf-8", "replace") if isinstance(renderer, (bytes, bytearray)) else str(renderer),
            "version": version.decode("utf-8", "replace") if isinstance(version, (bytes, bytearray)) else str(version),
        }
    except Exception as exc:
        return {"available": False, "reason": str(exc)}


def _probe_ovito_version(ovito_python: str | None) -> str | None:
    if not ovito_python:
        return None
    py = Path(ovito_python)
    if not py.is_file():
        return None
    try:
        proc = subprocess.run(
            [str(py), "-c", "import ovito; print(ovito.version_string)"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[-1]
    except Exception:
        pass
    return None


def _collect_environment(
    blender_path: Path | None,
    *,
    probe_gl: bool = False,
    ovito_python: str | None = None,
) -> dict[str, Any]:
    blender_version = None
    if blender_path is not None and blender_path.is_file():
        try:
            proc = subprocess.run(
                [str(blender_path), "--version"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            first_line = (proc.stdout or "").strip().splitlines()
            if first_line:
                blender_version = first_line[0].strip()
        except Exception:
            blender_version = None

    cpu_model = platform.processor() or platform.machine()
    physical_cores: int | None = None
    gpus: list[str] = []
    if sys.platform.startswith("win"):
        try:
            ps_q = (
                "Get-CimInstance Win32_Processor | ForEach-Object { \"CPU:$($_.Name)|$($_.NumberOfCores)|$($_.NumberOfLogicalProcessors)\" }; "
                "Get-CimInstance Win32_VideoController | ForEach-Object { \"GPU:$($_.Name)\" }"
            )
            hw = subprocess.run(["powershell", "-NoProfile", "-Command", ps_q], capture_output=True, text=True, timeout=10, check=False)
            for ln in (hw.stdout or "").splitlines():
                ln = ln.strip()
                if ln.startswith("CPU:"):
                    parts = ln[4:].split("|")
                    if parts[0].strip():
                        cpu_model = parts[0].strip()
                    if len(parts) > 1 and parts[1].strip().isdigit():
                        physical_cores = int(parts[1].strip())
                elif ln.startswith("GPU:"):
                    gname = ln[4:].strip()
                    if gname and gname not in gpus:
                        gpus.append(gname)
        except Exception:
            pass

    pyside_ver = None
    try:
        import PySide6

        pyside_ver = getattr(PySide6, "__version__", None)
    except Exception:
        pass

    scipy_ver = None
    try:
        import scipy

        scipy_ver = getattr(scipy, "__version__", None)
    except Exception:
        pass

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": cpu_model,
        "physical_cores": physical_cores,
        "logical_threads": os.cpu_count(),
        "total_ram_gb": _probe_total_ram_gb(),
        "gpus": gpus,
        "opengl": _probe_opengl_info() if probe_gl else {"available": False, "reason": "not probed"},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy_ver,
        "pyside6": pyside_ver,
        "ase": ase.__version__,
        "blender_executable": str(blender_path) if blender_path else None,
        "blender_version": blender_version,
        "ovito_version": _probe_ovito_version(ovito_python),
        "povray_executable": shutil.which("povray") or shutil.which("pvengine"),
    }


# ---------------------------------------------------------------------------
# Camera Orbit & Deterministic Tiling Helpers
# ---------------------------------------------------------------------------


def build_orbit_cameras(
    protocol: dict[str, Any],
    cell_vecs: np.ndarray | None = None,
    *,
    camera_type: str = "PERSP",
    resolution: tuple[int, int] = (960, 720),
) -> list[dict[str, Any]]:
    """Build deterministic 10-orbit camera definitions matching protocol.json."""
    seq = list(protocol["orbit_sequence"])
    aspect = float(resolution[0]) / max(1.0, float(resolution[1]))
    out: list[dict[str, Any]] = []
    for item in seq:
        q = preset_to_quat(str(item["base_preset"]), cell_vecs)
        yaw_deg = float(item.get("yaw_deg", 0.0))
        pitch_deg = float(item.get("pitch_deg", 0.0))
        if yaw_deg != 0.0 or pitch_deg != 0.0:
            q = orbit_quat(q, math.radians(yaw_deg), math.radians(pitch_deg))
        _, up, back = quat_to_axes(q)
        cam_dir = (-back).tolist()
        cam_up = up.tolist()
        view_dict = validate_view_dict(
            {
                "schema_version": "1.0",
                "camera_type": camera_type,
                "rotation_quaternion": [round(float(v), 8) for v in q],
                "resolution": [int(resolution[0]), int(resolution[1])],
                "fit_to_scene": True,
                "lens": 50.0,
                "sensor_fit": "AUTO",
                "sensor_width": 36.0,
                "sensor_height": 24.0,
                "clip_start": 0.5,
                "clip_end": 500.0,
            }
        )
        out.append(
            {
                "name": str(item["name"]),
                "camera_dir": [round(float(x), 8) for x in cam_dir],
                "camera_up": [round(float(x), 8) for x in cam_up],
                "aspect": aspect,
                "view_dict": view_dict,
            }
        )
    return out


def _tile_nonperiodic_atoms_bbox(atoms: ase.Atoms, tiling: tuple[int, int, int], padding: float = 3.0) -> ase.Atoms:
    """Tile a non-periodic (cell.rank == 0) snapshot using deterministic bbox translation."""
    nx, ny, nz = int(tiling[0]), int(tiling[1]), int(tiling[2])
    if (nx, ny, nz) == (1, 1, 1):
        return atoms.copy()
    pos = np.asarray(atoms.get_positions(), dtype=np.float64)
    syms = list(atoms.get_chemical_symbols())
    site_labels = atoms.arrays.get("site_label")
    span = (pos.max(axis=0) - pos.min(axis=0)) + float(padding)

    all_pos: list[np.ndarray] = []
    all_syms: list[str] = []
    all_sites: list[np.ndarray] = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                shift = np.array([ix * span[0], iy * span[1], iz * span[2]], dtype=np.float64)
                all_pos.append(pos + shift[None, :])
                all_syms.extend(syms)
                if site_labels is not None:
                    all_sites.append(np.asarray(site_labels))

    tiled = ase.Atoms(symbols=all_syms, positions=np.vstack(all_pos), pbc=[False, False, False])
    if site_labels is not None and all_sites:
        tiled.new_array("site_label", np.concatenate(all_sites))
    return tiled


# ---------------------------------------------------------------------------
# Suite A — Internal Scalability
# ---------------------------------------------------------------------------


def _benchmark_atomistic_scaling(
    default_style: dict[str, Any],
    quick: bool,
    protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    repeats = 2 if quick else int(protocol["sampling"]["timed_repeats"])
    warmup = 0 if quick else int(protocol["sampling"]["warmup_runs"])

    bond_cfg = dict(default_style.get("bonds", {}))
    bond_cfg["mode"] = "auto"
    bond_cfg["enabled"] = True

    if quick:
        base_cu = bulk("Cu", "fcc", a=3.615, cubic=True)
        configs = [(f"{k}x{k}x{k}", (k, k, k)) for k in (2, 4)]
    else:
        cu_cif = REPO_ROOT / str(protocol["suite_a"]["cu_cif"])
        base_cu = ase.io.read(str(cu_cif))
        configs = [
            (f"{r[0]}x{r[1]}x{r[2]}", tuple(int(x) for x in r))
            for r in protocol["suite_a"]["cu_repeats"]
        ]

    rows: list[dict[str, Any]] = []
    for label, rep in configs:
        atoms = base_cu.repeat(rep)
        conv_stats, neutral = _measure_fn(
            lambda a=atoms: atoms_to_neutral_dict(a),
            repeats=repeats,
            warmup=warmup,
        )
        pos_arr = np.asarray(neutral["positions"], dtype=np.float64).reshape(-1, 3)
        syms = list(neutral["symbols"])

        bonds_stats, bond_pairs = _measure_fn(
            lambda s=syms, p=pos_arr, bc=bond_cfg: _find_bonds(s, p, bc),
            repeats=repeats,
            warmup=warmup,
        )
        n_bonds = int(len(bond_pairs[0]))

        vp_stats, vp_scene = _measure_fn(
            lambda nd=neutral, st=default_style: ViewportScene.from_neutral_dict(nd, st, bonds_mode="auto"),
            repeats=repeats,
            warmup=warmup,
        )

        def _reset_bond_cache(sc: ViewportScene = vp_scene) -> None:
            sc._unified_bond_core_cache = None

        pack_stats, _ = _measure_fn(
            lambda sc=vp_scene: sc._get_unified_bond_instances_f32(),
            repeats=repeats,
            warmup=warmup,
            reset_fn=_reset_bond_cache,
        )

        rows.append(
            {
                "supercell": label,
                "n_atoms": int(len(atoms)),
                "n_bonds": n_bonds,
                "convert_ms": conv_stats["median_ms"],
                "bonds_ms": bonds_stats["median_ms"],
                "viewport_scene_ms": vp_stats["median_ms"],
                "from_neutral_ms": vp_stats["median_ms"],
                "bond_pack_ms": pack_stats["median_ms"],
                "convert_stats": conv_stats,
                "bonds_stats": bonds_stats,
                "from_neutral_stats": vp_stats,
                "bond_pack_stats": pack_stats,
            }
        )
    return rows


def _benchmark_lips_scaling(
    quick: bool,
    protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    lips_path = REPO_ROOT / str(protocol["suite_a"]["lips_extxyz"])
    lips_style_path = REPO_ROOT / str(protocol["suite_a"]["lips_style"])
    lips_style = validate_style_dict(
        upgrade_legacy_dict(json.loads(lips_style_path.read_text(encoding="utf-8")), kind="style")
    )
    base_lips = ase.io.read(str(lips_path))
    bond_cfg = dict(lips_style.get("bonds", {}))

    tilings = [(1, 1, 1)] if quick else [tuple(int(x) for x in t) for t in protocol["suite_a"]["lips_tilings"]]
    repeats = 2 if quick else int(protocol["sampling"]["timed_repeats"])
    warmup = 0 if quick else int(protocol["sampling"]["warmup_runs"])

    rows: list[dict[str, Any]] = []
    for rep in tilings:
        atoms = _tile_nonperiodic_atoms_bbox(base_lips, rep, padding=3.0)
        conv_stats, neutral = _measure_fn(
            lambda a=atoms: atoms_to_neutral_dict(a),
            repeats=repeats,
            warmup=warmup,
        )
        pos_arr = np.asarray(neutral["positions"], dtype=np.float64).reshape(-1, 3)
        syms = list(neutral["symbols"])

        bonds_stats, bond_pairs = _measure_fn(
            lambda s=syms, p=pos_arr, bc=bond_cfg: _find_bonds(s, p, bc),
            repeats=repeats,
            warmup=warmup,
        )
        n_bonds = int(len(bond_pairs[0]))

        vp_stats, vp_scene = _measure_fn(
            lambda nd=neutral, st=lips_style: ViewportScene.from_neutral_dict(nd, st),
            repeats=repeats,
            warmup=warmup,
        )

        def _reset_bond_cache(sc: ViewportScene = vp_scene) -> None:
            sc._unified_bond_core_cache = None

        pack_stats, _ = _measure_fn(
            lambda sc=vp_scene: sc._get_unified_bond_instances_f32(),
            repeats=repeats,
            warmup=warmup,
            reset_fn=_reset_bond_cache,
        )

        rows.append(
            {
                "tiling": f"{rep[0]}x{rep[1]}x{rep[2]}",
                "tiling_method": "native" if rep == (1, 1, 1) else "bbox_periodic_copy_cell_rank_0",
                "n_atoms": int(len(atoms)),
                "n_bonds": n_bonds,
                "convert_ms": conv_stats["median_ms"],
                "bonds_ms": bonds_stats["median_ms"],
                "from_neutral_ms": vp_stats["median_ms"],
                "bond_pack_ms": pack_stats["median_ms"],
                "convert_stats": conv_stats,
                "bonds_stats": bonds_stats,
                "from_neutral_stats": vp_stats,
                "bond_pack_stats": pack_stats,
            }
        )
    return rows


def _benchmark_opengl_viewport_scaling(
    default_style: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return {"status": "skipped", "reason": "QT_QPA_PLATFORM=offscreen"}
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QSurfaceFormat
        from PySide6.QtWidgets import QApplication
        from OpenGL import GL as gl
        from atmos_studio.qt_gui.gl_viewport import AtomicGLViewport
    except Exception as exc:
        return {"status": "skipped", "reason": f"OpenGL/PySide6 unavailable: {exc}"}

    gl_res = tuple(int(x) for x in protocol["suite_a"]["gl_resolution"])
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setSwapInterval(0)
    QSurfaceFormat.setDefaultFormat(fmt)

    app = QApplication.instance() or QApplication([])
    vp = AtomicGLViewport()
    vp.setFormat(fmt)
    vp.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    vp.resize(gl_res[0], gl_res[1])
    vp.show()
    app.processEvents()
    if not vp.gl_active:
        vp.close()
        return {"status": "skipped", "reason": "Live OpenGL context unavailable"}

    def _measure_scene_gl(label: str, specimen: str, sc: ViewportScene) -> dict[str, Any]:
        vp.set_scene(sc, res_w=gl_res[0], res_h=gl_res[1])
        vp._interacting = False
        vp.set_adaptive_drag_lod(True)
        # First VBO upload + initial draw
        t0 = time.perf_counter()
        vp.repaint()
        vp.makeCurrent()
        gl.glFinish()
        vp.doneCurrent()
        upload_ms = (time.perf_counter() - t0) * 1000.0

        # Warmup orbit frame
        vp._interacting = True
        sc.orbit(0.05, 0.02)
        vp.repaint()
        vp.makeCurrent()
        gl.glFinish()
        vp.doneCurrent()

        # 10-orbit interactive drag with Adaptive Drag LOD ON
        vp.set_adaptive_drag_lod(True)
        lod_on_active = bool(vp._is_drag_lod_active())
        lod_on_runs: list[float] = []
        lod_on_gpu_ms: list[float] = []
        vp.makeCurrent()
        try:
            q_id = int(gl.glGenQueries(1)[0])
        except Exception:
            q_id = 0
        vp.doneCurrent()
        for _ in range(10):
            sc.orbit(0.06, 0.025)
            if q_id:
                vp.makeCurrent()
                gl.glBeginQuery(gl.GL_TIME_ELAPSED, q_id)
                vp.doneCurrent()
            t1 = time.perf_counter()
            vp.repaint()
            vp.makeCurrent()
            if q_id:
                gl.glEndQuery(gl.GL_TIME_ELAPSED)
            gl.glFinish()
            if q_id:
                try:
                    lod_on_gpu_ms.append(int(gl.glGetQueryObjectuiv(q_id, gl.GL_QUERY_RESULT)) / 1e6)
                except Exception:
                    pass
            vp.doneCurrent()
            lod_on_runs.append((time.perf_counter() - t1) * 1000.0)
        lod_on_stats = compute_timing_stats(lod_on_runs)
        lod_on_stats["median_fps"] = round(1000.0 / max(1e-4, lod_on_stats["median_ms"]), 2)
        lod_on_stats["drag_lod_active"] = lod_on_active
        if lod_on_gpu_ms:
            lod_on_stats["gpu_timer_median_ms"] = round(float(np.median(lod_on_gpu_ms)), 3)

        # 10-orbit interactive drag with Adaptive Drag LOD OFF
        vp.set_adaptive_drag_lod(False)
        lod_off_active = bool(vp._is_drag_lod_active())
        lod_off_runs: list[float] = []
        lod_off_gpu_ms: list[float] = []
        for _ in range(10):
            sc.orbit(0.06, 0.025)
            if q_id:
                vp.makeCurrent()
                gl.glBeginQuery(gl.GL_TIME_ELAPSED, q_id)
                vp.doneCurrent()
            t1 = time.perf_counter()
            vp.repaint()
            vp.makeCurrent()
            if q_id:
                gl.glEndQuery(gl.GL_TIME_ELAPSED)
            gl.glFinish()
            if q_id:
                try:
                    lod_off_gpu_ms.append(int(gl.glGetQueryObjectuiv(q_id, gl.GL_QUERY_RESULT)) / 1e6)
                except Exception:
                    pass
            vp.doneCurrent()
            lod_off_runs.append((time.perf_counter() - t1) * 1000.0)
        if q_id:
            vp.makeCurrent()
            gl.glDeleteQueries(1, [q_id])
            vp.doneCurrent()
        lod_off_stats = compute_timing_stats(lod_off_runs)
        lod_off_stats["median_fps"] = round(1000.0 / max(1e-4, lod_off_stats["median_ms"]), 2)
        lod_off_stats["drag_lod_active"] = lod_off_active
        if lod_off_gpu_ms:
            lod_off_stats["gpu_timer_median_ms"] = round(float(np.median(lod_off_gpu_ms)), 3)

        # Static draw (_interacting=False)
        vp._interacting = False
        vp.set_adaptive_drag_lod(True)
        static_runs: list[float] = []
        for _ in range(5):
            t1 = time.perf_counter()
            vp.repaint()
            vp.makeCurrent()
            gl.glFinish()
            vp.doneCurrent()
            static_runs.append((time.perf_counter() - t1) * 1000.0)
        static_stats = compute_timing_stats(static_runs)
        static_stats["median_fps"] = round(1000.0 / max(1e-4, static_stats["median_ms"]), 2)

        # Verify actual framebuffer rendering after drag loop
        fb = vp.grabFramebuffer()
        fb_ok = False
        if not fb.isNull() and fb.width() > 0 and fb.height() > 0:
            fb_rgba = fb.convertToFormat(fb.Format.Format_RGBA8888)
            fb_arr = np.frombuffer(fb_rgba.constBits(), dtype=np.uint8).reshape(fb_rgba.height(), fb_rgba.width(), 4)
            fb_ok = bool(float(np.std(fb_arr[:, :, :3])) > 0.5 and np.all(np.isfinite(fb_arr)))

        _, peak_rss_mb = get_process_memory_mb()
        return {
            "specimen": specimen,
            "label": label,
            "n_atoms": int(len(sc.positions)),
            "n_bonds": int(len(sc.bond_i)),
            "gl_upload_ms": round(upload_ms, 3),
            "drag_lod_on": lod_on_stats,
            "drag_lod_off": lod_off_stats,
            "static_draw": static_stats,
            "drag_render_verified": fb_ok,
            "peak_rss_mb": round(peak_rss_mb, 3),
        }

    rows: list[dict[str, Any]] = []
    try:
        cu_base = ase.io.read(str(REPO_ROOT / str(protocol["suite_a"]["cu_cif"])))
        for rep in protocol["suite_a"]["cu_repeats"]:
            r_t = tuple(int(x) for x in rep)
            atoms = cu_base.repeat(r_t)
            nd = atoms_to_neutral_dict(atoms)
            sc = ViewportScene.from_neutral_dict(nd, default_style, bonds_mode="auto")
            rows.append(_measure_scene_gl(f"{r_t[0]}x{r_t[1]}x{r_t[2]}", "Cu", sc))

        lips_path = REPO_ROOT / str(protocol["suite_a"]["lips_extxyz"])
        lips_style_path = REPO_ROOT / str(protocol["suite_a"]["lips_style"])
        lips_style = validate_style_dict(
            upgrade_legacy_dict(json.loads(lips_style_path.read_text(encoding="utf-8")), kind="style")
        )
        lips_base = ase.io.read(str(lips_path))
        for rep in protocol["suite_a"]["lips_tilings"]:
            r_t = tuple(int(x) for x in rep)
            atoms = _tile_nonperiodic_atoms_bbox(lips_base, r_t, padding=3.0)
            nd = atoms_to_neutral_dict(atoms)
            sc = ViewportScene.from_neutral_dict(nd, lips_style)
            rows.append(_measure_scene_gl(f"{r_t[0]}x{r_t[1]}x{r_t[2]}", "LiPS", sc))
    finally:
        vp.close()
        vp.deleteLater()
        app.processEvents()

    return {
        "status": "ok",
        "resolution": list(gl_res),
        "swap_interval_requested": 0,
        "synchronization": "glFinish",
        "rows": rows,
    }


def _benchmark_polyhedra_scaling(
    default_style: dict[str, Any],
    quick: bool,
    protocol: dict[str, Any],
) -> list[dict[str, Any]]:
    batio3_cif = REPO_ROOT / str(protocol["suite_a"]["polyhedra_cif"])
    base_atoms = ase.io.read(str(batio3_cif))
    reps = [(1, 1, 1)] if quick else [tuple(int(x) for x in r) for r in protocol["suite_a"]["polyhedra_repeats"]]
    repeats = 2 if quick else int(protocol["sampling"]["timed_repeats"])
    warmup = 0 if quick else int(protocol["sampling"]["warmup_runs"])

    rows: list[dict[str, Any]] = []
    for r in reps:
        atoms = base_atoms.repeat(r)
        syms = atoms.get_chemical_symbols()
        pos = atoms.get_positions()
        cell = atoms.get_cell().array
        pbc = list(atoms.get_pbc())

        poly_stats, polys = _measure_fn(
            lambda s=syms, p=pos, st=default_style, c=cell, pb=pbc: find_coordination_polyhedra(
                s, p, style=st, cell_vecs=c, pbc=pb
            ),
            repeats=repeats,
            warmup=warmup,
        )
        rows.append(
            {
                "repeat": f"{r[0]}x{r[1]}x{r[2]}",
                "n_atoms": int(len(atoms)),
                "n_polyhedra": int(len(polys)),
                "polyhedra_ms": poly_stats["median_ms"],
                "stats": poly_stats,
            }
        )
    return rows


def _make_mc_field(n: int, kind: str) -> np.ndarray:
    c = np.linspace(-math.pi, math.pi, n, dtype=np.float32)
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    if kind == "multi_lobe":
        field = (
            np.exp(-1.8 * ((X - 0.9) ** 2 + (Y - 0.5) ** 2 + Z ** 2))
            + np.exp(-1.8 * ((X + 0.9) ** 2 + (Y + 0.5) ** 2 + Z ** 2))
            - 0.9 * np.exp(-2.0 * (X ** 2 + (Y - 0.8) ** 2 + (Z - 0.7) ** 2))
            + 0.85 * np.exp(-2.0 * (X ** 2 + (Y + 0.8) ** 2 + (Z + 0.7) ** 2))
        )
        return np.ascontiguousarray(field, dtype=np.float32)
    if kind == "schwarz_p":
        return np.ascontiguousarray(np.cos(2.0 * X) + np.cos(2.0 * Y) + np.cos(2.0 * Z), dtype=np.float32)
    raise ValueError(f"Unknown MC field kind: {kind}")


def _benchmark_volumetric_mc_scaling(quick: bool, protocol: dict[str, Any]) -> dict[str, Any]:
    repeats = 2 if quick else int(protocol["sampling"]["timed_repeats"])
    warmup = 0 if quick else int(protocol["sampling"]["warmup_runs"])
    grids = [64] if quick else [int(n) for n in protocol["suite_a"]["mc_grids"]]
    fields = list(protocol["suite_a"]["mc_fields"])

    analytic_rows: list[dict[str, Any]] = []
    for n in grids:
        for fspec in fields:
            fname = str(fspec["name"])
            iso_val = float(fspec["isovalue"])
            grid = _make_mc_field(n, fname)
            stats, mesh = _measure_fn(
                lambda g=grid, iv=iso_val: extract_isosurface_mesh(g, iv),
                repeats=repeats,
                warmup=warmup,
            )
            analytic_rows.append(
                {
                    "grid_n": n,
                    "voxels": int(n ** 3),
                    "field": fname,
                    "isovalue": iso_val,
                    "n_vertices": int(len(mesh["vertices"])),
                    "n_faces": int(len(mesh["faces"])),
                    "extract_ms": stats["median_ms"],
                    "stats": stats,
                }
            )

    cube_rel = str(protocol["suite_a"]["cube_specimen"])
    cube_path = REPO_ROOT / cube_rel
    iso_level = float(protocol["suite_a"]["cube_isovalue"])
    iso_dual = bool(protocol["suite_a"]["cube_dual"])
    iso_spec = {"enabled": True, "isovalue": iso_level, "dual": iso_dual}

    parse_stats, loaded_grid = _measure_fn(
        lambda cp=cube_path: load_volumetric_grid(cp),
        repeats=repeats,
        warmup=warmup,
    )
    extract_stats, extracted_meshes = _measure_fn(
        lambda lg=loaded_grid, sp=iso_spec: extract_isosurfaces_from_grid(lg, sp),
        repeats=repeats,
        warmup=warmup,
    )
    e2e_stats, _ = _measure_fn(
        lambda cp=cube_path, sp=iso_spec: extract_isosurfaces_from_grid(load_volumetric_grid(cp), sp),
        repeats=repeats,
        warmup=warmup,
    )

    return {
        "analytic_grids": analytic_rows,
        "cube_end_to_end": {
            "specimen": cube_rel,
            "grid_shape": [int(x) for x in loaded_grid.get_data().shape],
            "isovalue": iso_level,
            "dual": iso_dual,
            "n_lobes": len(extracted_meshes),
            "total_vertices": sum(int(len(m["vertices"])) for m in extracted_meshes),
            "total_faces": sum(int(len(m["faces"])) for m in extracted_meshes),
            "parse_ms": parse_stats["median_ms"],
            "extract_dual_ms": extract_stats["median_ms"],
            "total_ms": e2e_stats["median_ms"],
            "parse_stats": parse_stats,
            "extract_dual_stats": extract_stats,
            "total_stats": e2e_stats,
        },
    }


# ---------------------------------------------------------------------------
# Suite B — Warm Cycles Daemon vs Cold CLI on Composite Scene
# ---------------------------------------------------------------------------


def _build_composite_co_pt111_assets(
    tmp_dir: Path,
    protocol: dict[str, Any],
    *,
    samples: int,
    resolution: tuple[int, int],
) -> dict[str, Any]:
    """Create strict v1.0 composite scene (atoms+bonds+polyhedra+vectors+dual isosurfaces)."""
    cube_path = REPO_ROOT / str(protocol["suite_b"]["cube_specimen"])
    forces_path = REPO_ROOT / str(protocol["suite_b"]["forces_specimen"])
    base_style_path = forces_path.with_suffix(".style.json")
    style = upgrade_legacy_dict(json.loads(base_style_path.read_text(encoding="utf-8")), kind="style")

    style["name"] = "bench_composite_co_pt111"
    style["polyhedra"] = {
        "enabled": True,
        "centers": ["Pt"],
        "ligands": ["Pt", "C"],
        "cutoff": 2.95,
        "min_vertices": 4,
        "max_vertices": 12,
        "color": "#356996",
        "alpha": 0.28,
        "roughness": 0.12,
        "metallic": 0.05,
        "edge_radius": 0.02,
        "edge_color": "#264B6B",
        "show_center_bonds": False,
    }
    style["isosurfaces"] = {
        "enabled": True,
        "isovalue": 0.015,
        "dual": True,
        "pos_color": "#2B8C9E",
        "neg_color": "#A63A50",
        "alpha": 0.5,
        "style": "translucent",
        "transparent_shadow": True,
        "two_sided": True,
    }
    style["camera"] = {
        "type": "PERSP",
        "lens": 50.0,
        "default_preset": "iso",
        "default_resolution": [int(resolution[0]), int(resolution[1])],
    }
    style.setdefault("render", {})["samples"] = int(samples)
    style["render"]["background"] = "white"
    style["render"]["film_transparent"] = True
    style = validate_style_dict(style)

    atoms = ase.io.read(str(forces_path))
    payload = dict(atoms_to_neutral_dict(atoms, source=str(forces_path)))
    payload = attach_volumetric_isosurface_to_payload(
        payload,
        iso_path=cube_path,
        iso_spec=style["isosurfaces"],
    )
    payload["polyhedra"] = find_coordination_polyhedra(
        payload.get("symbols", []),
        payload.get("positions", []),
        style=style,
        cell_vecs=payload.get("cell") if payload.get("has_cell") else None,
        pbc=payload.get("pbc"),
    )

    struct_json = tmp_dir / "composite_structure.json"
    style_json = tmp_dir / "composite_style.json"
    struct_json.write_text(json.dumps(payload), encoding="utf-8")
    style_json.write_text(json.dumps(style, indent=2) + "\n", encoding="utf-8")

    cell_vecs = np.asarray(payload["cell"], dtype=np.float64) if payload.get("has_cell") else None
    orbit_cams = build_orbit_cameras(protocol, cell_vecs, camera_type="PERSP", resolution=resolution)
    view_paths: list[Path] = []
    for idx, cam in enumerate(orbit_cams):
        vp = tmp_dir / f"composite_view_{idx:02d}_{cam['name']}.view.json"
        vp.write_text(json.dumps(cam["view_dict"], indent=2) + "\n", encoding="utf-8")
        view_paths.append(vp)

    return {
        "structure_path": struct_json,
        "style_path": style_json,
        "style": style,
        "payload": payload,
        "view_paths": view_paths,
        "orbit_cameras": orbit_cams,
        "n_atoms": len(payload["symbols"]),
        "n_polyhedra": len(payload.get("polyhedra", [])),
        "n_isosurfaces": len(payload.get("isosurfaces", [])),
        "has_vectors": bool(payload.get("vectors")),
    }


def _benchmark_suite_b_cycles(
    blender_exe: Path,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    res = tuple(int(x) for x in protocol["suite_b"]["resolution"])
    samples = int(protocol["suite_b"]["samples"])
    cold_repeats = int(protocol["suite_b"]["cold_cli_repeats"])
    warm_repeats = int(protocol["sampling"].get("suite_b_warm_repeats", 3))
    timeouts = protocol.get("suite_c", {}).get("timeouts_s", {})
    cold_timeout = float(timeouts.get("atmos_cycles_cold", 240.0))
    warm_timeout = float(timeouts.get("atmos_cycles_warm", 360.0))

    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
    )

    with tempfile.TemporaryDirectory(prefix="atmos_bench_suite_b_") as tmpdir:
        tmp = Path(tmpdir)
        comp = _build_composite_co_pt111_assets(tmp, protocol, samples=samples, resolution=res)
        struct_json = comp["structure_path"]
        style_json = comp["style_path"]
        view_paths = comp["view_paths"]
        orbit_cams = comp["orbit_cameras"]

        # 1. Cold CLI renders via python -m atmos_studio.cli render (1 untimed warmup + N=5 on view 0)
        cold_runs_ms: list[float] = []
        cold_rss_list: list[float] = []
        cold_job_list: list[float] = []
        cold_checks: list[dict[str, Any]] = []
        cycles_backend: str | None = None

        for idx in range(-1, cold_repeats):
            out_png = tmp / f"cold_cli_{idx}.png"
            cmd = [
                sys.executable,
                "-m",
                "atmos_studio.cli",
                "render",
                str(struct_json),
                "--style",
                str(style_json),
                "--view",
                str(view_paths[0]),
                "--resolution",
                str(res[0]),
                str(res[1]),
                "--samples",
                str(samples),
                "--out",
                str(out_png),
            ]
            run_res = _run_subprocess_job_timed(cmd, env=env, timeout=cold_timeout)
            if run_res["timed_out"]:
                return {"status": "error", "error": f"Cold CLI render timed out after {cold_timeout:.1f}s"}
            if run_res["returncode"] != 0:
                return {"status": "error", "error": f"Cold CLI render failed: {(run_res['stderr'] or run_res['stdout'])[-400:]}"}
            chk = verify_png_render(out_png, res)
            if not chk.get("ok"):
                return {"status": "invalid_render", "error": f"Cold CLI output check failed: {chk}"}
            if cycles_backend is None:
                for ln in (run_res["stdout"] or "").splitlines():
                    if "Using Cycles backend:" in ln:
                        cycles_backend = ln.split("Using Cycles backend:", 1)[1].strip()
                        break
            if idx < 0:
                continue  # global warmup
            cold_runs_ms.append(float(run_res["elapsed_ms"]))
            if run_res["peak_rss_mb"] is not None:
                cold_rss_list.append(float(run_res["peak_rss_mb"]))
            if run_res.get("peak_job_commit_mb") is not None:
                cold_job_list.append(float(run_res["peak_job_commit_mb"]))
            cold_checks.append(chk)

        cold_stats = compute_timing_stats(cold_runs_ms)
        cold_stats["peak_rss_mb"] = round(max(cold_rss_list), 3) if cold_rss_list else None
        cold_stats["peak_job_commit_mb"] = round(max(cold_job_list), 3) if cold_job_list else None
        cold_stats["non_bg_frac_median"] = (
            round(float(np.median([c.get("non_bg_frac", 0.0) for c in cold_checks])), 4) if cold_checks else None
        )

        # 2. Warm persistent daemon (--preview-server, mode='final', n=warm_repeats independent sessions)
        runner = Path(__file__).resolve().parent / "suite_c_runners.py"
        warm_payloads: list[dict[str, Any]] = []
        warm_outer_ms: list[float] = []
        warm_rss_list: list[float] = []
        warm_job_list: list[float] = []

        for w_idx in range(max(1, warm_repeats)):
            warm_dir = tmp / f"suite_b_warm_{w_idx}"
            cfg_w = tmp / f"suite_b_warm_{w_idx}.json"
            cfg_w.write_text(
                json.dumps(
                    {
                        "engine": "atmos_cycles",
                        "scene_id": "suite_b_composite",
                        "structure_path": str(struct_json),
                        "style_path": str(style_json),
                        "blender_exe": str(blender_exe),
                        "samples": samples,
                        "resolution": list(res),
                        "orbit_cameras": orbit_cams,
                        "out_dir": str(warm_dir),
                        "daemon_timeout_s": max(60.0, warm_timeout * 0.6),
                    }
                ),
                encoding="utf-8",
            )
            rw = _run_subprocess_job_timed(
                [sys.executable, str(runner), "--mode", "atmos_cycles_warm", "--config", str(cfg_w)],
                env=env,
                timeout=warm_timeout,
            )
            if rw["timed_out"]:
                return {"status": "error", "error": f"Warm Cycles daemon timed out after {warm_timeout:.1f}s"}
            if rw["returncode"] != 0:
                return {
                    "status": "error",
                    "error": f"Warm Cycles daemon failed (r{w_idx}): {(rw['stderr'] or rw['stdout'])[-400:]}",
                }
            w_payload = json.loads((rw["stdout"] or "").strip().splitlines()[-1])
            if not w_payload.get("all_renders_ok", False):
                return {"status": "invalid_render", "render_checks": w_payload.get("render_checks")}
            if cycles_backend is None and w_payload.get("cycles_backend"):
                cycles_backend = w_payload.get("cycles_backend")
            warm_payloads.append(w_payload)
            warm_outer_ms.append(float(rw["elapsed_ms"]))
            warm_rss_list.append(max(float(w_payload.get("peak_rss_mb") or 0.0), float(rw["peak_rss_mb"] or 0.0)))
            if rw.get("peak_job_commit_mb") is not None:
                warm_job_list.append(float(rw["peak_job_commit_mb"]))

    startup_stats = compute_timing_stats([float(w["startup_ms"]) for w in warm_payloads])
    view0_stats = compute_timing_stats([float(w["view_0_ms"]) for w in warm_payloads])
    orbit_all_ms = [float(x) for w in warm_payloads for x in w.get("orbit_1_to_9_runs_ms", [])]
    orbit_1_to_9_stats = compute_timing_stats(orbit_all_ms)
    total_10_warm_runs = [
        float(w["startup_ms"]) + sum(float(x) for x in w.get("all_10_views_runs_ms", []))
        for w in warm_payloads
    ]
    total_10_warm_stats = compute_timing_stats(total_10_warm_runs)
    total_10_outer_stats = compute_timing_stats(warm_outer_ms)

    startup_ms = float(startup_stats["median_ms"])
    view_0_ms = float(view0_stats["median_ms"])
    total_10_warm_ms = float(total_10_warm_stats["median_ms"])
    total_10_cold_est_ms = float(cold_stats["median_ms"]) * 10.0

    cold_med = float(cold_stats["median_ms"])
    orbit_med = float(orbit_1_to_9_stats["median_ms"])
    per_orbit_speedup = cold_med / max(1e-6, orbit_med)
    per_orbit_ci95 = _bootstrap_ratio_ci(cold_runs_ms, orbit_all_ms)
    total_10_speedup = total_10_cold_est_ms / max(1e-6, total_10_warm_ms)
    last_w = warm_payloads[-1]
    cov_list = [float(w["non_bg_frac_median"]) for w in warm_payloads if w.get("non_bg_frac_median") is not None]

    return {
        "status": "ok",
        "structure": "composite_co_pt111_slab_vectors_polyhedra_iso",
        "n_atoms": comp["n_atoms"],
        "n_polyhedra": comp["n_polyhedra"],
        "n_isosurfaces": comp["n_isosurfaces"],
        "has_vectors": comp["has_vectors"],
        "resolution": list(res),
        "samples": samples,
        "warm_mode": "final",
        "warm_repeats": len(warm_payloads),
        "cycles_backend": cycles_backend,
        "cold_cli": cold_stats,
        "warm_daemon": {
            "startup_ms": round(startup_ms, 3),
            "startup_stats": startup_stats,
            "view_0_build_bvh_render_ms": round(view_0_ms, 3),
            "view_0_stats": view0_stats,
            "views_1_to_9_orbit_stats": orbit_1_to_9_stats,
            "all_10_views_runs_ms_last_session": [round(float(x), 3) for x in last_w.get("all_10_views_runs_ms", [])],
            "total_10_views_warm_ms": round(total_10_warm_ms, 3),
            "total_10_views_warm_stats": total_10_warm_stats,
            "total_10_views_outer_stats": total_10_outer_stats,
            "total_10_views_cold_est_ms": round(total_10_cold_est_ms, 3),
            "cold_10x_extrapolated_ms": round(total_10_cold_est_ms, 3),
            "per_orbit_speedup_vs_cold": round(per_orbit_speedup, 2),
            "per_orbit_speedup_ci95": per_orbit_ci95,
            "total_10_views_speedup_vs_cold": round(total_10_speedup, 2),
            "peak_rss_mb": round(max(warm_rss_list), 3) if warm_rss_list else None,
            "peak_job_commit_mb": round(max(warm_job_list), 3) if warm_job_list else None,
            "non_bg_frac_median": round(float(np.median(cov_list)), 4) if cov_list else None,
            "all_renders_ok": all(bool(w.get("all_renders_ok")) for w in warm_payloads),
        },
        # Backward-compatible top-level summary fields
        "cold_cli_runs_ms": cold_stats["runs_ms"],
        "cold_cli_median_ms": cold_stats["median_ms"],
        "cold_cli_sd_ms": cold_stats["std_ms"],
        "warm_final_runs_ms": orbit_1_to_9_stats["runs_ms"],
        "warm_final_median_ms": orbit_1_to_9_stats["median_ms"],
        "warm_final_sd_ms": orbit_1_to_9_stats["std_ms"],
        "warm_final_speedup": round(per_orbit_speedup, 2),
        "warm_preview_first_build_ms": round(startup_ms + view_0_ms, 3),
        "warm_preview_orbit_runs_ms": orbit_1_to_9_stats["runs_ms"],
        "warm_preview_orbit_median_ms": orbit_1_to_9_stats["median_ms"],
        "warm_preview_orbit_sd_ms": orbit_1_to_9_stats["std_ms"],
        "warm_preview_orbit_speedup_vs_cold": round(per_orbit_speedup, 2),
    }


# ---------------------------------------------------------------------------
# Suite C — Fair External Package Comparison
# ---------------------------------------------------------------------------


def _count_non_blank_non_comment_lines(text: str, *, kind: str) -> int:
    if kind == "json":
        return sum(1 for ln in text.splitlines() if ln.strip())
    cnt = 0
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        cnt += 1
    return cnt


def _probe_batoms_incompatibility(blender_exe: Path | None) -> dict[str, Any]:
    """Check batoms availability in base Python and Blender Python without fabricating blockers."""
    import importlib.util

    base_spec = importlib.util.find_spec("batoms")
    blender_err: str | None = None
    blender_installed = False
    if blender_exe is not None and blender_exe.is_file():
        proc = subprocess.run(
            [
                str(blender_exe),
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "1",
                "--python-expr",
                "import batoms",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        blender_installed = proc.returncode == 0
        if not blender_installed:
            blender_err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-500:]
    return {
        "status": "installed" if blender_installed else "not_installed_in_blender",
        "base_python_installed": base_spec is not None,
        "blender_installed": blender_installed,
        "blender_import_error": blender_err,
        "separate_isolated_probe_note": (
            "In a separate isolated uv/Blender 5.2.3 probe of PyPI batoms==2.4.0.1, "
            "batoms/__init__.py invoked pip install into user site-packages and failed with "
            "ModuleNotFoundError: No module named 'batoms.base' in batoms/bspecies.py:3."
        ),
    }


def _benchmark_atmos_cycles_suite_c(
    blender_exe: Path,
    raw_struct_path: Path,
    style_path: Path,
    view_paths: list[Path],
    orbit_cameras: list[dict[str, Any]],
    res: tuple[int, int],
    samples: int,
    cold_repeats: int,
    warm_repeats: int,
    global_warmup: int,
    tmp_dir: Path,
    tag: str,
    cold_timeout: float = 240.0,
    warm_timeout: float = 360.0,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
    )

    cold_runs_ms: list[float] = []
    cold_rss: list[float] = []
    cold_job: list[float] = []
    cold_cov: list[float] = []
    for idx in range(-max(0, global_warmup), cold_repeats):
        out_png = tmp_dir / f"c_cycles_cold_{tag}_{idx}.png"
        cmd = [
            sys.executable,
            "-m",
            "atmos_studio.cli",
            "render",
            str(raw_struct_path),
            "--style",
            str(style_path),
            "--view",
            str(view_paths[0]),
            "--resolution",
            str(res[0]),
            str(res[1]),
            "--samples",
            str(samples),
            "--out",
            str(out_png),
        ]
        rr = _run_subprocess_job_timed(cmd, env=env, timeout=cold_timeout)
        if rr["timed_out"]:
            return {
                "status": f"timed_out_over_{int(cold_timeout)}s",
                "elapsed_ms": rr["elapsed_ms"],
                "peak_rss_mb": rr["peak_rss_mb"],
                "peak_job_commit_mb": rr.get("peak_job_commit_mb"),
            }
        if rr["returncode"] != 0:
            return {"status": "error", "error": (rr["stderr"] or rr["stdout"])[-400:]}
        chk = verify_png_render(out_png, res)
        if not chk.get("ok"):
            return {"status": "invalid_render", "render_check": chk}
        if idx < 0:
            continue
        cold_runs_ms.append(float(rr["elapsed_ms"]))
        if rr["peak_rss_mb"] is not None:
            cold_rss.append(float(rr["peak_rss_mb"]))
        if rr.get("peak_job_commit_mb") is not None:
            cold_job.append(float(rr["peak_job_commit_mb"]))
        if chk.get("non_bg_frac") is not None:
            cold_cov.append(float(chk["non_bg_frac"]))

    cold_stats = compute_timing_stats(cold_runs_ms)
    cold_stats["peak_rss_mb"] = round(max(cold_rss), 3) if cold_rss else None
    cold_stats["peak_job_commit_mb"] = round(max(cold_job), 3) if cold_job else None
    cold_stats["non_bg_frac_median"] = round(float(np.median(cold_cov)), 4) if cold_cov else None

    runner = Path(__file__).resolve().parent / "suite_c_runners.py"
    warm_totals_ms: list[float] = []
    warm_rss_list: list[float] = []
    warm_job_list: list[float] = []
    all_orbit_1_to_9: list[float] = []
    all_view0: list[float] = []
    all_setup: list[float] = []
    all_preprocess: list[float] = []
    all_startup: list[float] = []
    all_cov: list[float] = []
    for w_idx in range(max(1, warm_repeats)):
        warm_dir = tmp_dir / f"c_cycles_warm_{tag}_{w_idx}"
        cfg_w = tmp_dir / f"c_cycles_warm_{tag}_{w_idx}.json"
        cfg_w.write_text(
            json.dumps(
                {
                    "engine": "atmos_cycles",
                    "scene_id": tag,
                    "structure_path": str(raw_struct_path),
                    "style_path": str(style_path),
                    "blender_exe": str(blender_exe),
                    "samples": samples,
                    "resolution": list(res),
                    "orbit_cameras": orbit_cameras,
                    "out_dir": str(warm_dir),
                    "daemon_timeout_s": max(60.0, warm_timeout * 0.6),
                }
            ),
            encoding="utf-8",
        )
        rw = _run_subprocess_job_timed(
            [sys.executable, str(runner), "--mode", "atmos_cycles_warm", "--config", str(cfg_w)],
            env=env,
            timeout=warm_timeout,
        )
        if rw["timed_out"]:
            return {
                "status": "cold_ok_warm_timed_out",
                "cold_render": cold_stats,
                "warm_timeout_s": warm_timeout,
            }
        if rw["returncode"] != 0:
            return {"status": "error", "cold_render": cold_stats, "error": (rw["stderr"] or rw["stdout"])[-400:]}
        w_payload = json.loads((rw["stdout"] or "").strip().splitlines()[-1])
        if not w_payload.get("all_renders_ok", False):
            return {"status": "invalid_render", "cold_render": cold_stats, "render_checks": w_payload.get("render_checks")}
        warm_totals_ms.append(float(rw["elapsed_ms"]))
        warm_rss_list.append(max(float(w_payload.get("peak_rss_mb") or 0.0), float(rw["peak_rss_mb"] or 0.0)))
        if rw.get("peak_job_commit_mb") is not None:
            warm_job_list.append(float(rw["peak_job_commit_mb"]))
        all_orbit_1_to_9.extend(float(x) for x in w_payload.get("orbit_1_to_9_runs_ms", []))
        if w_payload.get("view_0_ms") is not None:
            all_view0.append(float(w_payload["view_0_ms"]))
        if w_payload.get("setup_ms") is not None:
            all_setup.append(float(w_payload["setup_ms"]))
        if w_payload.get("preprocess_ms") is not None:
            all_preprocess.append(float(w_payload["preprocess_ms"]))
        if w_payload.get("startup_ms") is not None:
            all_startup.append(float(w_payload["startup_ms"]))
        if w_payload.get("non_bg_frac_median") is not None:
            all_cov.append(float(w_payload["non_bg_frac_median"]))

    warm_total_stats = compute_timing_stats(warm_totals_ms)
    orbit_stats = compute_timing_stats(all_orbit_1_to_9)
    view0_stats = compute_timing_stats(all_view0)
    setup_stats = compute_timing_stats(all_setup)
    preprocess_stats = compute_timing_stats(all_preprocess)
    startup_stats = compute_timing_stats(all_startup)
    return {
        "status": "ok",
        "cold_render": cold_stats,
        "warm_10_orbit": {
            "total_10_views_ms": warm_total_stats["median_ms"],
            "total_10_views_stats": warm_total_stats,
            "preprocess_ms": preprocess_stats["median_ms"] if all_preprocess else None,
            "startup_ms": startup_stats["median_ms"] if all_startup else None,
            "setup_ms": setup_stats["median_ms"] if all_setup else None,
            "setup_stats": setup_stats if all_setup else None,
            "view_0_ms": view0_stats["median_ms"] if all_view0 else None,
            "view_0_stats": view0_stats if all_view0 else None,
            "views_1_to_9_stats": orbit_stats,
            "non_bg_frac_median": round(float(np.median(all_cov)), 4) if all_cov else None,
            "peak_rss_mb": round(max(warm_rss_list), 3) if warm_rss_list else None,
            "peak_job_commit_mb": round(max(warm_job_list), 3) if warm_job_list else None,
            "all_renders_ok": True,
        },
    }


def _benchmark_suite_c_runner_tool(
    python_exe: str,
    cold_mode: str,
    warm_mode: str,
    *,
    engine: str,
    scene_id: str,
    structure_path: Path,
    style_path: Path | None,
    orbit_cameras: list[dict[str, Any]],
    res: tuple[int, int],
    repeats: int,
    warm_repeats: int,
    global_warmup: int,
    tmp_dir: Path,
    cold_timeout: float = 120.0,
    warm_timeout: float = 360.0,
) -> dict[str, Any]:
    runner = Path(__file__).resolve().parent / "suite_c_runners.py"
    cold_runs: list[float] = []
    cold_py: list[float] = []
    cold_rss: list[float] = []
    cold_job: list[float] = []

    for idx in range(-max(0, global_warmup), repeats):
        out_png = tmp_dir / f"{engine}_{scene_id}_cold_{idx}.png"
        cfg_p = tmp_dir / f"{engine}_{scene_id}_cold_{idx}.json"
        cfg_p.write_text(
            json.dumps(
                {
                    "engine": engine,
                    "scene_id": scene_id,
                    "structure_path": str(structure_path),
                    "style_path": str(style_path) if style_path else None,
                    "resolution": list(res),
                    "orbit_cameras": orbit_cameras,
                    "out_png": str(out_png),
                }
            ),
            encoding="utf-8",
        )
        rr = _run_subprocess_job_timed([python_exe, str(runner), "--mode", cold_mode, "--config", str(cfg_p)], timeout=cold_timeout)
        if rr["timed_out"]:
            return {
                "status": f"timed_out_over_{int(cold_timeout)}s",
                "elapsed_ms": rr["elapsed_ms"],
                "peak_rss_mb": rr["peak_rss_mb"],
                "peak_job_commit_mb": rr.get("peak_job_commit_mb"),
            }
        if rr["returncode"] != 0:
            return {"status": "error", "error": (rr["stderr"] or rr["stdout"])[-400:]}
        payload = json.loads((rr["stdout"] or "").strip().splitlines()[-1])
        if payload.get("skipped"):
            return {"status": "skipped", "reason": payload.get("reason")}
        if not payload.get("render_check", {}).get("ok"):
            return {"status": "invalid_render", "render_check": payload.get("render_check")}
        if idx < 0:
            continue  # global warmup
        cold_runs.append(float(rr["elapsed_ms"]))
        if payload.get("peak_py_mb") is not None:
            cold_py.append(float(payload["peak_py_mb"]))
        rss_val = max(float(payload.get("peak_rss_mb") or 0.0), float(rr["peak_rss_mb"] or 0.0))
        cold_rss.append(rss_val)
        if rr.get("peak_job_commit_mb") is not None:
            cold_job.append(float(rr["peak_job_commit_mb"]))

    cold_stats = compute_timing_stats(cold_runs)
    cold_stats["peak_py_mb"] = round(max(cold_py), 3) if cold_py else None
    cold_stats["peak_rss_mb"] = round(max(cold_rss), 3) if cold_rss else None
    cold_stats["peak_job_commit_mb"] = round(max(cold_job), 3) if cold_job else None

    # Warm 10-orbit sequence (outer subprocess wall-clock across warm_repeats independent runs)
    warm_totals_ms: list[float] = []
    warm_py_list: list[float] = []
    warm_rss_list: list[float] = []
    warm_job_list: list[float] = []
    all_orbit_1_to_9: list[float] = []
    all_view0: list[float] = []
    all_setup: list[float] = []
    all_cov: list[float] = []

    for w_idx in range(max(1, warm_repeats)):
        warm_dir = tmp_dir / f"{engine}_{scene_id}_warm_{w_idx}"
        cfg_w = tmp_dir / f"{engine}_{scene_id}_warm_{w_idx}.json"
        cfg_w.write_text(
            json.dumps(
                {
                    "engine": engine,
                    "scene_id": scene_id,
                    "structure_path": str(structure_path),
                    "style_path": str(style_path) if style_path else None,
                    "resolution": list(res),
                    "orbit_cameras": orbit_cameras,
                    "out_dir": str(warm_dir),
                }
            ),
            encoding="utf-8",
        )
        rw = _run_subprocess_job_timed([python_exe, str(runner), "--mode", warm_mode, "--config", str(cfg_w)], timeout=warm_timeout)
        if rw["timed_out"]:
            return {
                "status": "cold_ok_warm_timed_out",
                "cold_render": cold_stats,
                "warm_timeout_s": warm_timeout,
            }
        if rw["returncode"] != 0:
            return {"status": "error", "cold_render": cold_stats, "error": (rw["stderr"] or rw["stdout"])[-400:]}
        w_payload = json.loads((rw["stdout"] or "").strip().splitlines()[-1])
        if w_payload.get("skipped"):
            return {"status": "skipped", "reason": w_payload.get("reason")}
        if not w_payload.get("all_renders_ok", False):
            return {"status": "invalid_render", "cold_render": cold_stats, "render_checks": w_payload.get("render_checks")}
        warm_totals_ms.append(float(rw["elapsed_ms"]))
        if w_payload.get("peak_py_mb") is not None:
            warm_py_list.append(float(w_payload["peak_py_mb"]))
        warm_rss_list.append(max(float(w_payload.get("peak_rss_mb") or 0.0), float(rw["peak_rss_mb"] or 0.0)))
        if rw.get("peak_job_commit_mb") is not None:
            warm_job_list.append(float(rw["peak_job_commit_mb"]))
        all_orbit_1_to_9.extend(float(x) for x in w_payload.get("orbit_1_to_9_runs_ms", []))
        if w_payload.get("view_0_ms") is not None:
            all_view0.append(float(w_payload["view_0_ms"]))
        if w_payload.get("setup_ms") is not None:
            all_setup.append(float(w_payload["setup_ms"]))
        if w_payload.get("non_bg_frac_median") is not None:
            all_cov.append(float(w_payload["non_bg_frac_median"]))

    warm_total_stats = compute_timing_stats(warm_totals_ms)
    orbit_stats = compute_timing_stats(all_orbit_1_to_9)
    view0_stats = compute_timing_stats(all_view0)
    setup_stats = compute_timing_stats(all_setup)
    return {
        "status": "ok",
        "metric_scope": "outer_subprocess_wall_clock_render_to_file",
        "cold_render": cold_stats,
        "warm_10_orbit": {
            "total_10_views_ms": warm_total_stats["median_ms"],
            "total_10_views_stats": warm_total_stats,
            "setup_ms": setup_stats["median_ms"] if all_setup else None,
            "setup_stats": setup_stats if all_setup else None,
            "view_0_ms": view0_stats["median_ms"] if all_view0 else None,
            "view_0_stats": view0_stats if all_view0 else None,
            "views_1_to_9_stats": orbit_stats,
            "non_bg_frac_median": round(float(np.median(all_cov)), 4) if all_cov else None,
            "peak_py_mb": round(max(warm_py_list), 3) if warm_py_list else None,
            "peak_rss_mb": round(max(warm_rss_list), 3) if warm_rss_list else None,
            "peak_job_commit_mb": round(max(warm_job_list), 3) if warm_job_list else None,
            "all_renders_ok": True,
        },
    }


def _benchmark_suite_c_external(
    protocol: dict[str, Any],
    *,
    blender_exe: Path | None,
    ovito_python: str | None,
    include_gl: bool,
) -> dict[str, Any]:
    res = tuple(int(x) for x in protocol["suite_c"]["resolution"])
    samples = int(protocol["suite_c"]["cycles_samples"])
    repeats = int(protocol["sampling"]["timed_repeats"])
    warm_repeats = int(protocol["sampling"].get("suite_c_warm_repeats", 3))
    global_warmup = int(protocol["sampling"].get("suite_c_global_warmup", 1))
    timeouts = protocol["suite_c"].get("timeouts_s", {})
    has_ovito = bool(ovito_python and Path(ovito_python).is_file())

    default_style_path = resolve_style_path("default")
    default_style = validate_style_dict(
        upgrade_legacy_dict(json.loads(default_style_path.read_text(encoding="utf-8")), kind="style")
    )
    default_style["render"]["samples"] = samples
    default_style["render"]["background"] = "white"
    default_style["camera"]["type"] = "PERSP"
    default_style["camera"]["default_resolution"] = [res[0], res[1]]

    batio3_style = json.loads(json.dumps(default_style))
    batio3_style["bonds"] = {
        "enabled": True,
        "mode": "table",
        "color": "#9CA3AF",
        "radius": 0.10,
        "cutoffs": {"Ti-O": 2.35},
    }
    batio3_style["polyhedra"] = {
        "enabled": True,
        "centers": ["Ti"],
        "ligands": ["O"],
        "cutoff": 2.35,
        "min_vertices": 6,
        "max_vertices": 6,
        "color": "#356996",
        "alpha": 0.45,
        "edge_radius": 0.025,
        "edge_color": "#264B6B",
        "show_center_bonds": True,
    }
    batio3_style = validate_style_dict(batio3_style)

    cube_style_path = (
        REPO_ROOT
        / "examples"
        / "dilab_specimens"
        / "04_co_pt111_chgdiff"
        / "04_co_pt111_chgdiff.style.json"
    )
    cube_style = upgrade_legacy_dict(json.loads(cube_style_path.read_text(encoding="utf-8")), kind="style")
    cube_style["render"]["samples"] = samples
    cube_style["camera"]["default_resolution"] = [res[0], res[1]]
    cube_style = validate_style_dict(cube_style)

    scene_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="atmos_bench_suite_c_") as tmpdir:
        tmp = Path(tmpdir)
        st_default_p = tmp / "style_default.json"
        st_batio3_p = tmp / "style_batio3.json"
        st_cube_p = tmp / "style_cube.json"
        st_default_p.write_text(json.dumps(default_style, indent=2), encoding="utf-8")
        st_batio3_p.write_text(json.dumps(batio3_style, indent=2), encoding="utf-8")
        st_cube_p.write_text(json.dumps(cube_style, indent=2), encoding="utf-8")

        for item in protocol["suite_c"]["structures"]:
            sid = str(item["id"])
            src_path = REPO_ROOT / str(item["path"])
            rep = tuple(int(x) for x in item["repeat"])

            if sid.startswith("cu_"):
                atoms = ase.io.read(str(src_path)).repeat(rep)
                ext_struct_p = tmp / f"{sid}.xyz"
                ase.io.write(str(ext_struct_p), atoms)
                style_p = st_default_p
                cell_vecs = atoms.cell.array
                n_atoms = len(atoms)
            elif sid == "batio3_2560":
                atoms = ase.io.read(str(src_path)).repeat(rep)
                ext_struct_p = tmp / f"{sid}.xyz"
                ase.io.write(str(ext_struct_p), atoms)
                style_p = st_batio3_p
                cell_vecs = atoms.cell.array
                n_atoms = len(atoms)
            elif sid == "co_pt111_chgdiff":
                ext_struct_p = src_path
                nd = dict(convert_file(src_path, tmp / f"{sid}_meta.json"))
                style_p = st_cube_p
                cell_vecs = np.asarray(nd["cell"], dtype=np.float64)
                n_atoms = len(nd["symbols"])
            else:
                raise ValueError(f"Unknown Suite C structure id: {sid}")

            orbit_cams = build_orbit_cameras(protocol, cell_vecs, camera_type="PERSP", resolution=res)
            view_paths: list[Path] = []
            for vidx, cam in enumerate(orbit_cams):
                vp = tmp / f"{sid}_view_{vidx:02d}.json"
                vp.write_text(json.dumps(cam["view_dict"], indent=2), encoding="utf-8")
                view_paths.append(vp)

            tools_res: dict[str, Any] = {}
            if blender_exe is not None:
                tools_res["atmos_cycles"] = _benchmark_atmos_cycles_suite_c(
                    blender_exe,
                    ext_struct_p,
                    style_p,
                    view_paths,
                    orbit_cams,
                    res,
                    samples,
                    repeats,
                    warm_repeats,
                    global_warmup,
                    tmp,
                    sid,
                    cold_timeout=float(timeouts.get("atmos_cycles_cold", 240.0)),
                    warm_timeout=float(timeouts.get("atmos_cycles_warm", 360.0)),
                )
            else:
                tools_res["atmos_cycles"] = {"status": "skipped", "reason": "Blender unavailable"}

            if include_gl:
                tools_res["atmos_opengl"] = _benchmark_suite_c_runner_tool(
                    sys.executable,
                    "atmos_gl_cold",
                    "atmos_gl_warm",
                    engine="atmos_opengl",
                    scene_id=sid,
                    structure_path=ext_struct_p,
                    style_path=style_p,
                    orbit_cameras=orbit_cams,
                    res=res,
                    repeats=repeats,
                    warm_repeats=warm_repeats,
                    global_warmup=global_warmup,
                    tmp_dir=tmp,
                    cold_timeout=float(timeouts.get("cold_default", 120.0)),
                    warm_timeout=float(timeouts.get("warm_default", 360.0)),
                )
            else:
                tools_res["atmos_opengl"] = {"status": "skipped", "reason": "--no-gl or offscreen"}

            if has_ovito:
                assert ovito_python is not None
                tools_res["ovito_opengl"] = _benchmark_suite_c_runner_tool(
                    ovito_python,
                    "ovito_cold",
                    "ovito_warm",
                    engine="ovito_opengl",
                    scene_id=sid,
                    structure_path=ext_struct_p,
                    style_path=None,
                    orbit_cameras=orbit_cams,
                    res=res,
                    repeats=repeats,
                    warm_repeats=warm_repeats,
                    global_warmup=global_warmup,
                    tmp_dir=tmp,
                    cold_timeout=float(timeouts.get("cold_default", 120.0)),
                    warm_timeout=float(timeouts.get("warm_default", 360.0)),
                )
                tools_res["ovito_tachyon"] = _benchmark_suite_c_runner_tool(
                    ovito_python,
                    "ovito_cold",
                    "ovito_warm",
                    engine="ovito_tachyon",
                    scene_id=sid,
                    structure_path=ext_struct_p,
                    style_path=None,
                    orbit_cameras=orbit_cams,
                    res=res,
                    repeats=repeats,
                    warm_repeats=warm_repeats,
                    global_warmup=global_warmup,
                    tmp_dir=tmp,
                    cold_timeout=float(timeouts.get("ovito_tachyon_cold", 180.0)),
                    warm_timeout=float(timeouts.get("ovito_tachyon_warm", 600.0)),
                )
            else:
                tools_res["ovito_opengl"] = {"status": "skipped", "reason": "--ovito-python not supplied"}
                tools_res["ovito_tachyon"] = {"status": "skipped", "reason": "--ovito-python not supplied"}

            # ASE plot_atoms (2D matplotlib projection; no native 3D polyhedra or volumetric isosurfaces)
            ase_cold_repeats = int(timeouts.get("ase_cu_108k_cold_repeats", 1)) if sid == "cu_108000" else repeats
            ase_cold_to = float(timeouts.get("ase_cu_108k_cold", 45.0)) if sid == "cu_108000" else float(timeouts.get("cold_default", 120.0))
            ase_res = _benchmark_suite_c_runner_tool(
                sys.executable,
                "ase_cold",
                "ase_warm",
                engine="ase_matplotlib",
                scene_id=sid,
                structure_path=ext_struct_p,
                style_path=None,
                orbit_cameras=orbit_cams,
                res=res,
                repeats=ase_cold_repeats,
                warm_repeats=1 if sid in ("cu_13500", "cu_108000") else warm_repeats,
                global_warmup=0 if sid == "cu_108000" else global_warmup,
                tmp_dir=tmp,
                cold_timeout=ase_cold_to,
                warm_timeout=float(timeouts.get("ase_warm", 180.0)),
            )
            if sid in ("batio3_2560", "co_pt111_chgdiff"):
                ase_res["capability_note"] = (
                    "ASE plot_atoms renders 2D atomic projections only; no native 3D coordination polyhedra or volumetric isosurfaces."
                )
            tools_res["ase_matplotlib"] = ase_res

            scene_rows.append(
                {
                    "id": sid,
                    "label": item["label"],
                    "n_atoms": n_atoms,
                    "resolution": list(res),
                    "tools": tools_res,
                }
            )

    # Declarative reproducibility compactness (non-blank, non-comment lines)
    ovito_cube_script = """
from ovito.io import import_file
from ovito.modifiers import CreateBondsModifier, CreateIsosurfaceModifier
from ovito.vis import Viewport, TachyonRenderer
pipe = import_file("04_co_pt111_chgdiff.cube")
pipe.modifiers.append(CreateBondsModifier(cutoff=2.3))
pipe.modifiers.append(CreateIsosurfaceModifier(operate_on="voxels:imported", property="Property", isolevel=0.015))
pipe.modifiers.append(CreateIsosurfaceModifier(operate_on="voxels:imported", property="Property", isolevel=-0.015))
pipe.add_to_scene()
vp = Viewport(type=Viewport.Type.Perspective, camera_dir=(-0.77, -0.54, -0.34), camera_up=(-0.28, -0.20, 0.94))
vp.zoom_all(size=(960, 720))
vp.render_image(filename="out.png", size=(960, 720), renderer=TachyonRenderer())
""".strip()

    ase_cube_script = """
from ase.io.cube import read_cube_data
from ase.visualize.plot import plot_atoms
import matplotlib.pyplot as plt
_, atoms = read_cube_data("04_co_pt111_chgdiff.cube")
fig, ax = plt.subplots(figsize=(9.6, 7.2), dpi=100)
plot_atoms(atoms, ax, radii=0.5, rotation="20x,-35y,0z")
ax.set_axis_off()
fig.savefig("out.png", dpi=100)
""".strip()

    cube_view_path = (
        REPO_ROOT / "examples" / "dilab_specimens" / "04_co_pt111_chgdiff" / "04_co_pt111_chgdiff.view.json"
    )
    compactness = {
        "co_pt111_chgdiff": {
            "atmos_style_json_lines": _count_non_blank_non_comment_lines(cube_style_path.read_text(encoding="utf-8"), kind="json"),
            "atmos_view_json_lines": _count_non_blank_non_comment_lines(cube_view_path.read_text(encoding="utf-8"), kind="json"),
            "atmos_schema_validated": True,
            "ovito_python_loc": _count_non_blank_non_comment_lines(ovito_cube_script, kind="python"),
            "ase_python_loc": _count_non_blank_non_comment_lines(ase_cube_script, kind="python"),
            "note": (
                "ATMOS JSON lines include full PBR material, 3-point lighting, DoF, camera, and dual isosurface specs; "
                "OVITO script uses default lighting/materials; ASE plot_atoms renders 2D atoms only."
            ),
        }
    }

    return {
        "resolution": list(res),
        "cycles_samples": samples,
        "renderer_quality_spec": protocol["suite_c"].get("renderer_quality_spec", {}),
        "scenes": scene_rows,
        "declarative_compactness": compactness,
        "omitted_or_unavailable_tools": {
            "batoms": _probe_batoms_incompatibility(blender_exe),
            "ase_povray": {
                "status": "unavailable",
                "povray_executable": shutil.which("povray") or shutil.which("pvengine"),
                "reason": "POV-Ray executable (povray / pvengine) is not installed on PATH; ASE falls back to 2D matplotlib plot_atoms.",
            },
        },
    }


# ---------------------------------------------------------------------------
# Kill-Criteria Evaluation & Top-Level Orchestration
# ---------------------------------------------------------------------------


def evaluate_kill_criteria(results: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    """Evaluate all pre-locked Kill Criteria without goalpost moving."""
    kc = protocol["kill_criteria"]
    checks: dict[str, Any] = {}

    # 1. 150^3 Marching Cubes <= 500 ms (both multi_lobe and schwarz_p)
    mc = results.get("volumetric_mc_scaling", {})
    rows_150 = [r for r in mc.get("analytic_grids", []) if int(r.get("grid_n", 0)) == 150]
    if rows_150:
        max_150 = max(float(r["extract_ms"]) for r in rows_150)
        checks["mc_150_cubed_max_ms"] = {
            "threshold_ms": float(kc["mc_150_cubed_max_ms"]),
            "measured_max_ms": round(max_150, 3),
            "by_field_ms": {r["field"]: r["extract_ms"] for r in rows_150},
            "status": "PASS" if max_150 <= float(kc["mc_150_cubed_max_ms"]) else "FAIL",
        }

    # 2. Cu 23,328 from_neutral_dict <= 60 ms & bond_pack <= 25 ms
    cu_23k = next((r for r in results.get("atomistic_scaling", []) if int(r.get("n_atoms", 0)) == 23328), None)
    if cu_23k is not None:
        checks["cu_23328_from_neutral_max_ms"] = {
            "threshold_ms": float(kc["cu_23328_from_neutral_max_ms"]),
            "measured_ms": cu_23k["from_neutral_ms"],
            "status": "PASS" if float(cu_23k["from_neutral_ms"]) <= float(kc["cu_23328_from_neutral_max_ms"]) else "FAIL",
        }
        checks["cu_23328_bond_pack_max_ms"] = {
            "threshold_ms": float(kc["cu_23328_bond_pack_max_ms"]),
            "measured_ms": cu_23k["bond_pack_ms"],
            "status": "PASS" if float(cu_23k["bond_pack_ms"]) <= float(kc["cu_23328_bond_pack_max_ms"]) else "FAIL",
        }

    # 3. Cu 108,000 interactive orbit drag >= 30 FPS (Adaptive Drag LOD ON)
    render_failures: list[str] = []
    gl_sc = results.get("opengl_viewport_scaling", {})
    if gl_sc.get("status") == "ok":
        for gl_row in gl_sc.get("rows", []):
            if not gl_row.get("drag_render_verified", False):
                render_failures.append(f"suite_a.opengl.{gl_row.get('specimen', '?')}_{gl_row.get('n_atoms', '?')}")
        cu_108k_gl = next(
            (r for r in gl_sc.get("rows", []) if r.get("specimen") == "Cu" and int(r.get("n_atoms", 0)) == 108000),
            None,
        )
        if cu_108k_gl is not None:
            fps_on = float(cu_108k_gl["drag_lod_on"]["median_fps"])
            checks["cu_108k_viewport_drag_min_fps"] = {
                "threshold_fps": float(kc["cu_108k_viewport_drag_min_fps"]),
                "measured_fps_lod_on": fps_on,
                "measured_fps_lod_off": float(cu_108k_gl["drag_lod_off"]["median_fps"]),
                "status": "PASS" if fps_on >= float(kc["cu_108k_viewport_drag_min_fps"]) else "FAIL",
            }

    # 4. Warm Cycles daemon orbit speedup >= 2.0x vs Cold CLI
    cyc = results.get("blender_cycles")
    if isinstance(cyc, dict):
        if cyc.get("status") in ("error", "invalid_render"):
            render_failures.append(f"suite_b.{cyc.get('status')}")
            checks["warm_orbit_min_speedup_vs_cold"] = {
                "threshold_x": float(kc["warm_orbit_min_speedup_vs_cold"]),
                "measured_x": 0.0,
                "all_renders_ok": False,
                "error": cyc.get("error"),
                "status": "FAIL",
            }
        elif "warm_daemon" in cyc:
            sp = float(cyc["warm_daemon"]["per_orbit_speedup_vs_cold"])
            all_ok = bool(cyc["warm_daemon"].get("all_renders_ok", False))
            if not all_ok:
                render_failures.append("suite_b.warm_daemon")
            checks["warm_orbit_min_speedup_vs_cold"] = {
                "threshold_x": float(kc["warm_orbit_min_speedup_vs_cold"]),
                "measured_x": sp,
                "all_renders_ok": all_ok,
                "status": "PASS" if (sp >= float(kc["warm_orbit_min_speedup_vs_cold"]) and all_ok) else "FAIL",
            }

    # 5. Enforce zero_nan_renders & non_empty_renders & absence of unexpected errors across all executed renders
    ext = results.get("external_comparison")
    if isinstance(ext, dict):
        for sc in ext.get("scenes", []):
            sid = sc.get("id", "?")
            for tname, tres in sc.get("tools", {}).items():
                st = str(tres.get("status", ""))
                is_expected_ase_timeout = (
                    tname == "ase_matplotlib"
                    and sid in ("cu_13500", "cu_108000")
                    and "timed_out" in st
                )
                if st in ("invalid_render", "error") or (
                    st not in ("ok", "skipped") and not is_expected_ase_timeout
                ):
                    render_failures.append(f"suite_c.{sid}.{tname}:{st}")
                elif st == "ok" and "warm_10_orbit" in tres:
                    if not tres["warm_10_orbit"].get("all_renders_ok", False):
                        render_failures.append(f"suite_c.{sid}.{tname}.warm_10_orbit")

    if isinstance(cyc, dict) or isinstance(ext, dict) or gl_sc.get("status") == "ok":
        checks["zero_nan_and_non_empty_renders"] = {
            "failed_renders": render_failures,
            "status": "PASS" if not render_failures else "FAIL",
        }

    overall = "PASS" if checks and all(v.get("status") == "PASS" for v in checks.values()) else "PARTIAL"
    if any(v.get("status") == "FAIL" for v in checks.values()):
        overall = "FAIL"
    return {"overall_status": overall, "checks": checks}


def run_benchmarks(
    *,
    quick: bool = False,
    include_blender: bool = True,
    blender_override: str | None = None,
    include_gl: bool | None = None,
    include_external: bool | None = None,
    ovito_python: str | None = None,
    protocol_path: Path | None = None,
) -> dict[str, Any]:
    """Run ATMOS benchmark suites and return structured results."""
    protocol, protocol_sha256 = load_protocol(protocol_path)
    style_path = resolve_style_path("default")
    default_style = validate_style_dict(
        upgrade_legacy_dict(json.loads(style_path.read_text(encoding="utf-8")), kind="style")
    )

    eff_gl = (not quick) if include_gl is None else bool(include_gl)
    eff_ext = (not quick) if include_external is None else bool(include_external)

    blender_path: Path | None = None
    if include_blender:
        try:
            blender_path = find_blender_executable(blender_override)
        except FileNotFoundError:
            blender_path = None

    atomistic = _benchmark_atomistic_scaling(default_style, quick=quick, protocol=protocol)
    lips = _benchmark_lips_scaling(quick=quick, protocol=protocol)
    polyhedra = _benchmark_polyhedra_scaling(default_style, quick=quick, protocol=protocol)
    volumetric_mc = _benchmark_volumetric_mc_scaling(quick=quick, protocol=protocol)
    opengl_scaling = (
        _benchmark_opengl_viewport_scaling(default_style, protocol=protocol)
        if eff_gl
        else {"status": "skipped", "reason": "quick mode or --no-gl"}
    )

    cycles: dict[str, Any] | None = None
    if include_blender and blender_path is not None and not quick:
        cycles = _benchmark_suite_b_cycles(blender_path, protocol)

    external_cmp: dict[str, Any] | None = None
    if eff_ext:
        external_cmp = _benchmark_suite_c_external(
            protocol,
            blender_exe=blender_path if include_blender else None,
            ovito_python=ovito_python,
            include_gl=eff_gl,
        )

    from datetime import datetime, timezone

    git_commit = None
    git_dirty = None
    try:
        gc_p = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False)
        if gc_p.returncode == 0:
            git_commit = gc_p.stdout.strip()
        gs_p = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True, timeout=5, check=False)
        if gs_p.returncode == 0:
            git_dirty = bool(gs_p.stdout.strip())
    except Exception:
        pass

    results: dict[str, Any] = {
        "mode": "quick" if quick else "full",
        "run_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "protocol_version": protocol["schema_version"],
        "protocol_locked_utc": protocol["protocol_locked_utc"],
        "protocol_sha256": protocol_sha256,
        "environment": _collect_environment(
            blender_path,
            probe_gl=eff_gl,
            ovito_python=ovito_python,
        ),
        "atomistic_scaling": atomistic,
        "lips_scaling": lips,
        "opengl_viewport_scaling": opengl_scaling,
        "polyhedra_scaling": polyhedra,
        "volumetric_mc_scaling": volumetric_mc,
        "blender_cycles": cycles,
        "external_comparison": external_cmp,
    }
    results["kill_criteria_evaluation"] = evaluate_kill_criteria(results, protocol)
    return results


def _print_summary(results: dict[str, Any]) -> None:
    print("=== ATMOS Benchmark Summary ===")
    env = results["environment"]
    print(f"OS: {env['platform']} | Python {env['python']} | NumPy {env['numpy']} | ASE {env['ase']}")
    if env.get("blender_version"):
        print(f"Blender: {env['blender_version']}")
    if env.get("ovito_version"):
        print(f"OVITO: {env['ovito_version']}")

    print("\n[A1] Atomistic Pipeline Scaling (FCC Cu):")
    print("| Supercell | Atoms | Bonds | Convert (ms) | Bonds (ms) | from_neutral (ms) | Bond Pack (ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for row in results["atomistic_scaling"]:
        print(
            f"| {row['supercell']} | {row['n_atoms']} | {row['n_bonds']} | "
            f"{row['convert_ms']:.2f} | {row['bonds_ms']:.2f} | "
            f"{row['viewport_scene_ms']:.2f} | {row.get('bond_pack_ms', 0.0):.2f} |"
        )

    print("\n[A2] LiPS Synthesis MD Scaling:")
    for row in results.get("lips_scaling", []):
        print(
            f"  {row['tiling']} ({row['n_atoms']} atoms, {row['n_bonds']} bonds): "
            f"from_neutral={row['from_neutral_ms']:.2f} ms, bond_pack={row['bond_pack_ms']:.2f} ms"
        )

    gl = results.get("opengl_viewport_scaling", {})
    if gl.get("status") == "ok":
        print("\n[A3] Native OpenGL Viewport Drag (1280x800):")
        for row in gl.get("rows", []):
            print(
                f"  {row['specimen']} {row['label']} ({row['n_atoms']} atoms): "
                f"upload={row['gl_upload_ms']:.1f} ms | "
                f"LOD ON={row['drag_lod_on']['median_ms']:.2f} ms ({row['drag_lod_on']['median_fps']:.1f} FPS) | "
                f"LOD OFF={row['drag_lod_off']['median_ms']:.2f} ms ({row['drag_lod_off']['median_fps']:.1f} FPS)"
            )

    print("\n[A4] Coordination Polyhedra Scaling (BaTiO3):")
    for row in results["polyhedra_scaling"]:
        print(f"  {row['repeat']} ({row['n_atoms']} atoms, {row['n_polyhedra']} poly): {row['polyhedra_ms']:.2f} ms")

    mc = results.get("volumetric_mc_scaling", {})
    print("\n[A5] Volumetric Marching Cubes:")
    for row in mc.get("analytic_grids", []):
        print(f"  {row['grid_n']}^3 {row['field']}: {row['extract_ms']:.2f} ms ({row['n_faces']} tris)")

    cyc = results.get("blender_cycles")
    if isinstance(cyc, dict) and "warm_daemon" in cyc:
        wd = cyc["warm_daemon"]
        print(f"\n[B] Blender Cycles Composite Scene ({cyc.get('cycles_backend') or 'Cycles'}, {cyc['resolution'][0]}x{cyc['resolution'][1]}, {cyc['samples']} samples):")
        print(f"  Cold CLI median:           {cyc['cold_cli_median_ms']:.1f} ms (IQR {cyc['cold_cli']['iqr_ms']:.1f} ms)")
        print(f"  Warm daemon startup:       {wd['startup_ms']:.1f} ms")
        print(f"  Warm view 0 (build+BVH):   {wd['view_0_build_bvh_render_ms']:.1f} ms")
        print(f"  Warm orbit 1..9 median:    {wd['views_1_to_9_orbit_stats']['median_ms']:.1f} ms ({wd['per_orbit_speedup_vs_cold']:.2f}x faster)")
        print(f"  10-view total warm vs est: {wd['total_10_views_warm_ms']:.1f} ms vs {wd['total_10_views_cold_est_ms']:.1f} ms ({wd['total_10_views_speedup_vs_cold']:.2f}x)")

    kc = results.get("kill_criteria_evaluation", {})
    if kc:
        print(f"\n[Kill Criteria] Overall: {kc.get('overall_status')}")
        for k, v in kc.get("checks", {}).items():
            print(f"  {k}: {v['status']} ({v})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run reproducible ATMOS benchmarks.")
    parser.add_argument("--quick", action="store_true", help="Run reduced sizes suitable for CI smoke tests")
    parser.add_argument("--no-blender", action="store_true", help="Skip Blender Cycles subprocess benchmarks")
    parser.add_argument("--no-gl", action="store_true", help="Skip native OpenGL viewport benchmarks")
    parser.add_argument("--no-external", action="store_true", help="Skip Suite C external comparison")
    parser.add_argument("--blender", default=None, help="Explicit path to Blender executable")
    parser.add_argument("--ovito-python", default=None, help="Path to isolated Python executable with ovito installed")
    parser.add_argument("--protocol", type=Path, default=None, help="Path to benchmark protocol.json")
    parser.add_argument("--out", type=Path, default=None, help="Write JSON results to path")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional secondary summary JSON output path")
    args = parser.parse_args(argv)

    results = run_benchmarks(
        quick=args.quick,
        include_blender=not args.no_blender,
        blender_override=args.blender,
        include_gl=False if (args.quick or args.no_gl) else True,
        include_external=False if (args.quick or args.no_external) else True,
        ovito_python=args.ovito_python,
        protocol_path=args.protocol,
    )
    payload_txt = json.dumps(results, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload_txt, encoding="utf-8")
        print(f"Wrote benchmark results -> {args.out}")
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(payload_txt, encoding="utf-8")
        print(f"Wrote benchmark summary -> {args.summary_out}")
    _print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
