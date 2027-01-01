"""Bake the welcome-screen emblem frames with Blender Cycles into ``atmos_studio/assets/welcome/``.

# INVARIANTS
# - Frame k shows segment ``segment_of_frame(k)`` at azimuth WELCOME_AZIMUTH0_DEG + k * 360 / N, matching
#   the software fallback in ``qt_gui.ui_builders._WelcomeEmblemWidget`` frame for frame.
# - The last two frames of each segment cross-fade into the next segment (weights 0.35, 0.70) with a
#   premultiplied-alpha blend, so differing silhouettes never get dark fringes.
# - Cycles keeps the production bounce limits from ``build_scene``; only samples/denoise are set here.
# - Output is N_WELCOME_FRAMES transparent RGBA PNGs named FRAME_NAME; nothing else in assets/ is touched.
# - Run manually when the emblem spec or the finish shaders change; the app never calls Blender for this.

Usage:
    python tools/render_welcome_emblem.py [--blender PATH] [--samples 64] [--px 320]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos_studio.welcome_emblem import (
    FRAME_NAME,
    FRAMES_PER_SEGMENT,
    N_WELCOME_FRAMES,
    WELCOME_AZIMUTH0_DEG,
    WELCOME_ELEVATION_DEG,
    WELCOME_FRAME_PX,
    WELCOME_ORTHO_SCALE,
    WELCOME_SEGMENTS,
    WELCOME_TARGET,
    welcome_asset_dir,
    welcome_segment_structures,
    welcome_styles,
)

BLEND_WEIGHTS: tuple[tuple[int, float], ...] = ((2, 0.35), (1, 0.70))  # frames before a segment start

_DRIVER = r'''
import json, math, sys
from pathlib import Path

args = sys.argv[sys.argv.index("--") + 1:]
repo, cfg_path = args[0], args[1]
if repo not in sys.path:
    sys.path.insert(0, repo)
import bpy
from mathutils import Vector
from atmos_studio import scene_builder

cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
out_dir = Path(cfg["out_dir"])
n_frames = int(cfg["n_frames"])
seg_len = int(cfg["frames_per_segment"])
target = Vector(cfg["target"])
el = math.radians(float(cfg["elevation_deg"]))

def render_angle(scene, cam_obj, frame_idx, out_path):
    az = math.radians(float(cfg["azimuth0_deg"]) + frame_idx * (360.0 / n_frames))
    view_dir = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    cam_obj.location = target + view_dir * 200.0
    cam_obj.rotation_mode = "QUATERNION"
    cam_obj.rotation_quaternion = (-view_dir).to_track_quat("-Z", "Y")
    cam_obj.data.type = "ORTHO"
    cam_obj.data.ortho_scale = float(cfg["ortho_scale"])
    cam_obj.data.clip_end = 1000.0
    scene.render.filepath = str(out_path.resolve())
    bpy.ops.render.render(write_still=True)

for s_idx, (structure, style) in enumerate(zip(cfg["structures"], cfg["styles"])):
    scene_builder.build_scene(
        structure=structure, style=style, view="iso",
        resolution=(int(cfg["px"]), int(cfg["px"])), reset_factory=True,
    )
    scene = bpy.context.scene
    scene.render.use_persistent_data = True
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    if scene.render.engine == "CYCLES":
        c = scene.cycles
        c.samples = int(cfg["samples"])
        c.use_adaptive_sampling = True
        c.adaptive_threshold = 0.02
        c.use_denoising = True
        if hasattr(c, "denoising_prefilter"):
            try:
                c.denoising_prefilter = "ACCURATE"
            except (TypeError, ValueError):
                c.denoising_prefilter = "FAST"
    cam_obj = scene.camera
    start_k = s_idx * seg_len
    for k in range(start_k, start_k + seg_len):
        render_angle(scene, cam_obj, k, out_dir / f"main_{k:02d}.png")
    for offset in cfg["blend_offsets"]:
        pk = (start_k - int(offset)) % n_frames
        render_angle(scene, cam_obj, pk, out_dir / f"blend{int(offset)}_{pk:02d}.png")
    print(f"[welcome] segment {s_idx + 1}/{len(cfg['styles'])} done", flush=True)
'''


def premultiplied_blend(base: Any, over: Any, weight: float) -> Any:
    """Cross-fade two straight-alpha RGBA images in premultiplied space (no dark fringes on uncovered pixels)."""
    import numpy as np
    from PIL import Image

    a = np.asarray(base.convert("RGBA"), dtype=np.float64) / 255.0
    b = np.asarray(over.convert("RGBA"), dtype=np.float64) / 255.0
    w = float(weight)
    alpha = a[..., 3:] * (1.0 - w) + b[..., 3:] * w
    rgb_pm = a[..., :3] * a[..., 3:] * (1.0 - w) + b[..., :3] * b[..., 3:] * w
    rgb = np.where(alpha > 1e-6, rgb_pm / np.maximum(alpha, 1e-6), 0.0)
    out = np.concatenate([rgb, alpha], axis=-1)
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8), mode="RGBA")


def blend_plan() -> dict[int, tuple[int, float]]:
    """``{frame_k: (offset, weight)}`` for frames that fade into the following segment."""
    plan: dict[int, tuple[int, float]] = {}
    for s_idx in range(len(WELCOME_SEGMENTS)):
        start_k = s_idx * FRAMES_PER_SEGMENT
        for offset, weight in BLEND_WEIGHTS:
            plan[(start_k - offset) % N_WELCOME_FRAMES] = (offset, weight)
    return plan


def main(argv: list[str] | None = None) -> int:
    from PIL import Image

    from atmos_studio.cli import find_blender_executable

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blender", type=str, default="")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--px", type=int, default=WELCOME_FRAME_PX)
    parser.add_argument("--out-dir", type=Path, default=welcome_asset_dir())
    args = parser.parse_args(argv)

    try:
        blender = Path(find_blender_executable(args.blender or None))
    except FileNotFoundError as exc:
        print(f"Blender not found: {exc}", file=sys.stderr)
        return 2
    plan = blend_plan()
    with tempfile.TemporaryDirectory(prefix="atmos_welcome_bake_") as tmp:
        tmp_path = Path(tmp)
        raw_dir = tmp_path / "raw"
        raw_dir.mkdir()
        cfg_path = tmp_path / "cfg.json"
        driver_path = tmp_path / "driver.py"
        cfg_path.write_text(
            json.dumps(
                {
                    "structures": welcome_segment_structures(),
                    "styles": welcome_styles(),
                    "out_dir": str(raw_dir),
                    "n_frames": N_WELCOME_FRAMES,
                    "frames_per_segment": FRAMES_PER_SEGMENT,
                    "target": list(WELCOME_TARGET),
                    "elevation_deg": WELCOME_ELEVATION_DEG,
                    "azimuth0_deg": WELCOME_AZIMUTH0_DEG,
                    "ortho_scale": WELCOME_ORTHO_SCALE,
                    "px": int(args.px),
                    "samples": int(args.samples),
                    "blend_offsets": [off for off, _w in BLEND_WEIGHTS],
                }
            ),
            encoding="utf-8",
        )
        driver_path.write_text(_DRIVER, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [
            str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
            "--python", str(driver_path), "--", str(REPO_ROOT), str(cfg_path),
        ]
        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
        for line in proc.stdout.splitlines():
            if line.startswith("[welcome]"):
                print(line)
        if proc.returncode != 0:
            print(proc.stdout[-4000:], file=sys.stderr)
            print(proc.stderr[-4000:], file=sys.stderr)
            print(f"Blender exited with {proc.returncode}", file=sys.stderr)
            return 1

        expected = [raw_dir / f"main_{k:02d}.png" for k in range(N_WELCOME_FRAMES)]
        expected += [raw_dir / f"blend{off}_{k:02d}.png" for k, (off, _w) in plan.items()]
        missing = [p.name for p in expected if not p.is_file() or p.stat().st_size == 0]
        if missing:
            print(f"Missing rendered frames: {missing}", file=sys.stderr)
            return 1
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        total = 0
        for k in range(N_WELCOME_FRAMES):
            frame = Image.open(raw_dir / f"main_{k:02d}.png").convert("RGBA")
            if k in plan:
                offset, weight = plan[k]
                frame = premultiplied_blend(frame, Image.open(raw_dir / f"blend{offset}_{k:02d}.png"), weight)
            out_p = out_dir / FRAME_NAME.format(k=k)
            tmp_p = out_p.with_suffix(".tmp.png")
            frame.save(tmp_p, format="PNG", optimize=True)
            os.replace(tmp_p, out_p)
            total += out_p.stat().st_size
    print(f"Wrote {N_WELCOME_FRAMES} frames ({len(WELCOME_SEGMENTS)} finishes) to {out_dir} ({total / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
