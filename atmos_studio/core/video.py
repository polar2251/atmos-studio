"""MP4 export: locate ffmpeg, encode H.264 frames, and render trajectories headlessly (Qt-free).

# INVARIANTS
# - A requested .mp4 is written as .mp4 or the call fails; no other format is substituted.
# - Exported frames keep a uniform stride through the source, so motion speed stays physical.
# - Camera rotation, target and ortho scale are constant over all frames of one video.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Iterator

import numpy as np

VIDEO_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".mkv"})
MAX_FRAMES: dict[str, int] = {"fast": 2400, "cycles": 600}
# Atoms may drift this far (fraction of the cell) past a periodic face before they are wrapped back.
_WRAP_SLACK = 0.1


def find_ffmpeg() -> str:
    """Return an ffmpeg executable: the ``imageio-ffmpeg`` copy (known to have libx264), then PATH."""
    try:
        import imageio_ffmpeg

        return str(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, RuntimeError) as exc:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        raise RuntimeError(
            "MP4 export needs ffmpeg, which was not found. Run 'pip install imageio-ffmpeg' "
            "or add ffmpeg to PATH, then export again."
        ) from exc


def h264_command(ffmpeg: str, size: tuple[int, int], fps: int, crf: int, out_path: Path) -> list[str]:
    """ffmpeg arguments that encode raw RGBA frames from stdin to widely playable H.264."""
    w, h = size
    if w % 2 or h % 2:
        raise ValueError(f"H.264 yuv420p needs even dimensions, got {w}x{h}.")
    return [
        str(ffmpeg), "-nostats", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgba",
        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-vf", "scale=out_color_matrix=bt709:out_range=tv",
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart",
        str(out_path),
    ]  # fmt: skip


def encode_video(frames: Iterator[Any], out_path: Path, *, fps: int, crf: int = 18) -> int:
    """Encode PIL frames to ``out_path``; the previous file is replaced only after success."""
    ffmpeg = find_ffmpeg()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.stem}.{uuid.uuid4().hex[:8]}.tmp{out_path.suffix}")
    proc: subprocess.Popen[bytes] | None = None
    count = 0
    with tempfile.TemporaryFile() as err:

        def _error(detail: str) -> RuntimeError:
            err.seek(0)
            tail = err.read().decode("utf-8", errors="replace").strip()[-600:]
            return RuntimeError(f"ffmpeg failed ({detail})" + (f": {tail}" if tail else ""))

        try:
            for img in frames:
                if proc is None:
                    proc = subprocess.Popen(
                        h264_command(ffmpeg, img.size, fps, crf, tmp),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=err,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                assert proc.stdin is not None
                try:
                    proc.stdin.write(img.convert("RGBA").tobytes())
                except OSError as exc:
                    proc.wait(timeout=10)
                    raise _error(f"stopped at frame {count}") from exc
                count += 1
            if proc is None:
                raise ValueError("No frames to encode.")
            assert proc.stdin is not None
            proc.stdin.close()
            rc = proc.wait()
            if rc != 0:
                raise _error(f"exit {rc}")
            try:
                os.replace(tmp, out_path)
            except OSError as exc:  # e.g. the old video is open in a player on Windows
                kept = out_path.with_name(f"{out_path.stem}_{uuid.uuid4().hex[:6]}{out_path.suffix}")
                os.replace(tmp, kept)
                raise RuntimeError(f"Could not replace {out_path.name} ({exc.strerror}); the new video is {kept}") from exc
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()
            tmp.unlink(missing_ok=True)
    return count


def _plain(value: Any) -> Any:
    """Copy of *value* with NumPy arrays and scalars replaced by JSON-ready Python values."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return value


class _ContinuousWrap:
    """Keep atoms on the same periodic image between frames so they do not flicker across a face."""

    def __init__(self) -> None:
        self._prev: np.ndarray | None = None

    def __call__(self, frame: dict[str, Any]) -> dict[str, Any]:
        pos = np.asarray(frame.get("positions", []), dtype=np.float64).reshape(-1, 3)
        cell_raw = frame.get("cell")
        if not frame.get("has_cell") or cell_raw is None or not len(pos):
            return frame
        cell = np.asarray(cell_raw, dtype=np.float64).reshape(3, 3)
        if abs(float(np.linalg.det(cell))) < 1e-9:
            return frame
        pbc_raw = frame.get("pbc")
        pbc = np.array([True] * 3 if pbc_raw is None else pbc_raw, dtype=bool)
        origin_raw = frame.get("origin")
        origin = np.zeros(3) if origin_raw is None else np.asarray(origin_raw, dtype=np.float64)
        frac = np.linalg.solve(cell.T, (pos - origin).T).T
        shift = np.zeros_like(frac)
        if self._prev is not None and self._prev.shape == frac.shape:
            shift = -np.round(frac - self._prev)
        shown = frac + shift
        outside = (shown < -_WRAP_SLACK) | (shown > 1.0 + _WRAP_SLACK)
        shift = np.where(outside, shift - np.floor(shown), shift)
        shift[:, ~pbc] = 0.0
        self._prev = frac + shift
        if not shift.any():
            return frame
        return {**frame, "positions": (pos + shift @ cell).tolist()}


def _natural_key(path: Path) -> list[Any]:
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"([0-9]+)", path.name.lower()) if t]


class _FolderFrames:
    """First structure of every file in a folder, in natural name order (``s_2`` before ``s_10``)."""

    def __init__(self, folder: Path) -> None:
        from atmos_studio.core.composer import _is_structure_file

        self._files = sorted((p for p in folder.iterdir() if _is_structure_file(p)), key=_natural_key)

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, index: int) -> dict[str, Any]:
        from atmos_studio.core.composer import _load_neutral_frames

        path = self._files[index]
        try:
            return _load_neutral_frames(path)[0]
        except Exception as exc:  # parsers raise many types; name the file that failed
            raise ValueError(f"Could not read {path.name}: {exc}") from exc


def _lammps_dump_has_elements(path: Path) -> bool:
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("ITEM: ATOMS"):
                return "element" in line.split()
    return False


def _open_frames(source: Path, type_map: str | None) -> Any:
    """Indexable frames of a trajectory file or of a folder with one structure per file."""
    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")
    if source.is_dir():
        return _FolderFrames(source)
    if source.suffix.lower() == ".json":
        from atmos_studio.core.composer import _load_neutral_frames

        return _load_neutral_frames(source)
    from ase.data import chemical_symbols

    from atmos_studio.convert import parse_type_map
    from atmos_studio.core.frame_store import FrameStore

    types = {t: chemical_symbols[z] for t, z in (parse_type_map(type_map) or {}).items()}
    store = FrameStore(path=source, type_map=types)
    if store.format == "lammps_dump" and not types and not _lammps_dump_has_elements(source):
        raise ValueError(
            f"{source.name} lists atom types without element names; pass type_map, e.g. '1=Li,2=O' "
            "(CLI: --type-map)."
        )
    return store


def _locked_framing(
    frames: Any,
    indices: list[int],
    style: dict[str, Any],
    quat: tuple[float, ...],
    aspect: float,
    crop_z: tuple[float, float] | None,
) -> tuple[np.ndarray, float]:
    """Camera target and ortho width that contain every atom (and the cell) of every exported frame."""
    from atmos_studio.viewport3d import ViewportScene, quat_to_axes

    axes = np.array(quat_to_axes(quat), dtype=np.float64)  # right, up, back
    show_cell = bool((style.get("cell") or {}).get("enabled", True))
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    z_lo, z_hi = np.inf, -np.inf
    corners: list[np.ndarray] = []
    symbols: Any = None
    radii = np.zeros(0)
    wrap = _ContinuousWrap()
    for idx in indices:
        frame = wrap(_plain(frames[idx]))
        if frame["symbols"] != symbols:
            symbols = frame["symbols"]
            scene = ViewportScene.from_neutral_dict(frame, style=style, bonds_mode="none", show_cell=show_cell)
            radii = np.asarray(scene.radii, dtype=np.float64)
        pos = np.asarray(frame["positions"], dtype=np.float64).reshape(-1, 3)
        view = pos @ axes.T
        lo = np.minimum(lo, (view - radii[:, None]).min(axis=0))
        hi = np.maximum(hi, (view + radii[:, None]).max(axis=0))
        z_lo, z_hi = min(z_lo, float(pos[:, 2].min())), max(z_hi, float(pos[:, 2].max()))
        if show_cell and frame.get("has_cell") and frame.get("cell") is not None:
            origin = frame.get("origin")
            ijk = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=np.float64)
            box = ijk @ np.asarray(frame["cell"], dtype=np.float64).reshape(3, 3)
            corners.append(box + (np.zeros(3) if origin is None else np.asarray(origin, dtype=np.float64)))
    if corners:
        box = np.concatenate(corners)
        if crop_z is not None:  # slab: leave most of the vacuum outside the picture
            box[:, 2] = np.clip(box[:, 2], z_lo - crop_z[0], z_hi + crop_z[1])
        view = box @ axes.T
        lo, hi = np.minimum(lo, view.min(axis=0)), np.maximum(hi, view.max(axis=0))
    width, height = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    return 0.5 * (lo + hi) @ axes, max(4.0, max(width, height * aspect) * 1.08)


def compose_trajectory_video(
    source: str | Path,
    out_path: str | Path,
    *,
    fps: int | None = None,
    stride: int = 1,
    type_map: str | None = None,
    style: dict[str, Any] | None = None,
    view_preset: str = "iso",
    dark_backdrop: bool = False,
    title: str | None = None,
    engine: str = "fast",
    samples: int = 32,
    size: tuple[int, int] = (1280, 960),
    crf: int = 18,
) -> dict[str, Any]:
    """Render a trajectory with one locked camera and encode it as H.264 video."""
    from PIL import ImageDraw

    from atmos_studio.core import composer
    from atmos_studio.core.diagnostics import diagnose_structure
    from atmos_studio.viewport3d import preset_to_quat

    eng = str(engine or "fast").strip().lower()
    if eng not in MAX_FRAMES:
        raise ValueError(f"Unsupported compose engine {engine!r}; expected 'fast' or 'cycles'.")
    dest = Path(out_path).expanduser().resolve()
    if dest.suffix.lower() not in VIDEO_EXTS:
        raise ValueError(f"Unsupported video format {dest.suffix!r}; expected one of {sorted(VIDEO_EXTS)}.")
    if int(stride) < 1:
        raise ValueError(f"stride must be >= 1, got {stride}.")
    if fps is not None and not 1 <= int(fps) <= 60:
        raise ValueError(f"fps must be in [1, 60], got {fps}.")
    find_ffmpeg()  # fail before rendering, not after

    frames = _open_frames(Path(source).expanduser().resolve(), type_map)
    total = len(frames)
    if total < 2:
        raise ValueError(f"Video export needs a trajectory with at least 2 frames; {Path(source).name} has {total}.")
    indices = list(range(0, total, int(stride)))
    limit = MAX_FRAMES[eng]
    if len(indices) > limit:
        raise ValueError(
            f"{len(indices)} frames exceed the {limit}-frame limit for engine '{eng}'; "
            f"use stride={-(-total // limit)} or larger."
        )
    # Short paths (e.g. NEB) play for about 5 s instead of flashing by.
    fps_i = int(fps) if fps is not None else max(4, min(24, round(len(indices) / 5)))

    st = composer._load_compose_default_style(style, "compose_default")
    first = _plain(frames[indices[0]])
    crop_z = composer._auto_slab_crop_z(first, diagnose_structure(first))
    quat = preset_to_quat(view_preset, cell_vecs=first.get("cell") if first.get("has_cell") else None)
    target, ortho = _locked_framing(frames, indices, st, quat, size[0] / size[1], crop_z)

    locked: dict[str, Any] = {
        "quat": quat,
        "ortho_scale": ortho,
        "target": target,
        "panel_size": size,
        "dark_backdrop": dark_backdrop,
        "show_scale_bar": True,
        "show_axes": True,
        "crop_z": crop_z,
    }
    font = composer._load_font(26, bold=True)
    worker, blender_exe = composer._open_compose_cycles_worker(eng)

    def _render() -> Iterator[Any]:
        keep = _ContinuousWrap()
        for k, idx in enumerate(indices):
            frame = keep(_plain(frames[idx]))
            if worker is not None and blender_exe is not None:
                img = composer._render_locked_panel_cycles(
                    frame, st, worker=worker, blender_exe=blender_exe, seq=k + 1, panel_idx=k, samples=samples, **locked
                )
            else:
                img = composer._render_locked_panel(frame, st, **locked)
            if title:
                fill = (236, 242, 248) if dark_backdrop else (24, 32, 42)
                ImageDraw.Draw(img).text((24, 18), str(title).strip(), fill=fill, font=font)
            yield img

    try:
        count = encode_video(_render(), dest, fps=fps_i, crf=crf)
    finally:
        if worker is not None and not hasattr(worker, "render_panel_command"):
            worker.stop()
    return {
        "out_path": str(dest),
        "engine": eng,
        "frames": count,
        "source_frames": total,
        "stride": int(stride),
        "fps": fps_i,
        "duration_s": round(count / fps_i, 2),
        "size": [int(size[0]), int(size[1])],
    }
