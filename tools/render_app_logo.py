"""Render the ATMOS app icon (``logo.png`` + multi-size ``logo.ico``) from the Ru-O-N-H emblem in Cycles.

# INVARIANTS
# - Renders frame 0 (studio / ball_and_stick) of ``welcome_emblem`` with lifted hero lighting and high-subdiv
#   spheres in Blender Cycles, defaulting to CPU (``device_priority=["CPU"]``) so 1-frame icon generation
#   never contends with queued local GPU workloads.
# - Composites onto the Pure Studio White squircle (vertical (255,255,255)->(245,247,251), subtle cool hairline
#   (218,224,234,210), soft studio drop shadow) at 512x512 RGBA for ``logo.png`` and 16..256 multi-size ``logo.ico``.
# - Writes outputs atomically via ``.tmp`` + ``os.replace``; touches only ``logo.png`` and ``logo.ico``.

Usage:
    python tools/render_app_logo.py [--blender PATH] [--samples 96] [--px 1024] [--device cpu|auto]
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos_studio.welcome_emblem import (
    WELCOME_AZIMUTH0_DEG,
    WELCOME_ELEVATION_DEG,
    WELCOME_ORTHO_SCALE,
    WELCOME_TARGET,
    welcome_structure,
    welcome_styles,
)

LOGO_PNG_SIZE = 512
ICO_SIZES: tuple[tuple[int, int], ...] = (
    (16, 16),
    (24, 24),
    (32, 32),
    (48, 48),
    (64, 64),
    (128, 128),
    (256, 256),
)

_TILE_TOP = (255, 255, 255)
_TILE_BOTTOM = (245, 247, 251)
_RIM_RGBA = (218, 224, 234, 210)
_RIM_WIDTH_PX = 1.6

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
scene_builder.build_scene(
    structure=cfg["structure"],
    style=cfg["style"],
    view="iso",
    resolution=(int(cfg["px"]), int(cfg["px"])),
    reset_factory=True,
)
scene = bpy.context.scene
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
if scene.render.engine == "CYCLES":
    c = scene.cycles
    c.samples = int(cfg["samples"])
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.015
    c.use_denoising = True
    if hasattr(c, "denoising_prefilter"):
        try:
            c.denoising_prefilter = "ACCURATE"
        except (TypeError, ValueError):
            c.denoising_prefilter = "FAST"

target = Vector(cfg["target"])
el = math.radians(float(cfg["elevation_deg"]))
az = math.radians(float(cfg["azimuth0_deg"]))
view_dir = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
cam_obj = scene.camera
cam_obj.location = target + view_dir * 200.0
cam_obj.rotation_mode = "QUATERNION"
cam_obj.rotation_quaternion = (-view_dir).to_track_quat("-Z", "Y")
cam_obj.data.type = "ORTHO"
cam_obj.data.ortho_scale = float(cfg["ortho_scale"])
cam_obj.data.clip_end = 1000.0
scene.render.filepath = str(Path(cfg["out_png"]).resolve())
bpy.ops.render.render(write_still=True)
print("[logo] render done", flush=True)
'''


def hero_logo_style(device: str = "cpu") -> dict[str, Any]:
    """Return the studio segment-0 welcome style with lifted hero lighting and high mesh subdivision."""
    if device not in ("cpu", "auto"):
        raise ValueError(f"Unsupported device {device!r}; expected 'cpu' or 'auto'")
    style = copy.deepcopy(welcome_styles()[0])
    style["name"] = "atmos_app_logo"
    style["atom_mesh"] = {"segments": 64, "ring_count": 32, "smooth": True}
    style["bonds"]["segments"] = 32
    style["lighting"]["sun"]["energy"] = 3.0
    style["lighting"]["fill"]["energy"] = 230.0
    style["lighting"]["rim"]["energy"] = 130.0
    style["world"]["strength"] = 0.85
    if device == "cpu":
        style["render"]["device_priority"] = ["CPU"]
    return style


def composite_studio_white_icon(molecule_rgba: Any, size: int = LOGO_PNG_SIZE) -> Any:
    """Center *molecule_rgba* (~78% fill) onto the Pure Studio White squircle with drop shadow and subtle hairline."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    resampling = getattr(Image, "Resampling", Image)
    mol = molecule_rgba.convert("RGBA")
    arr = np.asarray(mol)
    ys, xs = np.nonzero(arr[..., 3] > 8)
    if len(xs) == 0:
        raise ValueError("Rendered logo molecule is completely transparent")

    cx = (float(xs.min()) + float(xs.max())) * 0.5
    cy = (float(ys.min()) + float(ys.max())) * 0.5
    half = max(float(xs.max() - xs.min()), float(ys.max() - ys.min())) * 0.5
    pad_r = max(1, round(half / 0.78))

    big = Image.new("RGBA", (mol.width * 3, mol.height * 3), (0, 0, 0, 0))
    big.paste(mol, (mol.width, mol.height))
    box = (
        round(cx - pad_r) + mol.width,
        round(cy - pad_r) + mol.height,
        round(cx + pad_r) + mol.width,
        round(cy + pad_r) + mol.height,
    )
    mol_fit = big.crop(box).resize((size, size), resampling.LANCZOS)

    scale = size / 512.0
    pad_px = round(16 * scale)
    rad_px = round(112 * scale)

    ss = size * 4
    p = pad_px * 4
    rect = (p, p, ss - 1 - p, ss - 1 - p)
    mask_hi = Image.new("L", (ss, ss), 0)
    ImageDraw.Draw(mask_hi).rounded_rectangle(rect, radius=rad_px * 4, fill=255)
    mask = mask_hi.resize((size, size), resampling.BOX)

    yy = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    c0 = np.array(_TILE_TOP, dtype=np.float32)
    c1 = np.array(_TILE_BOTTOM, dtype=np.float32)
    rgb = np.broadcast_to(np.clip(c0 * (1.0 - yy) + c1 * yy, 0, 255), (size, size, 3)).astype(np.uint8)
    alpha = np.full((size, size, 1), 255, dtype=np.uint8)
    icon = Image.fromarray(np.concatenate([rgb, alpha], axis=-1), mode="RGBA")

    sh_a = mol_fit.split()[3].point(lambda v: int(v * 68 / 255))
    shadow = Image.merge(
        "RGBA",
        (Image.new("L", (size, size), 28), Image.new("L", (size, size), 42), Image.new("L", (size, size), 62), sh_a),
    ).filter(ImageFilter.GaussianBlur(max(1.0, 15.0 * scale)))
    sh_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    sh_layer.paste(shadow, (0, round(12 * scale)))
    icon = Image.alpha_composite(icon, sh_layer)
    icon = Image.alpha_composite(icon, mol_fit)

    rim_hi = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    ImageDraw.Draw(rim_hi).rounded_rectangle(
        rect, radius=rad_px * 4, outline=_RIM_RGBA, width=max(1, round(_RIM_WIDTH_PX * scale * 4))
    )
    icon = Image.alpha_composite(icon, rim_hi.resize((size, size), resampling.BOX))
    icon.putalpha(mask)
    return icon


def main(argv: list[str] | None = None) -> int:
    from PIL import Image

    from atmos_studio.cli import find_blender_executable

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--blender", type=str, default="")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--px", type=int, default=1024)
    parser.add_argument("--device", choices=("cpu", "auto"), default="cpu")
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "atmos_studio" / "assets")
    args = parser.parse_args(argv)

    try:
        blender = Path(find_blender_executable(args.blender or None))
    except FileNotFoundError as exc:
        print(f"Blender not found: {exc}", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="atmos_logo_render_") as tmp:
        tmp_path = Path(tmp)
        raw_png = tmp_path / "hero.png"
        cfg_path = tmp_path / "cfg.json"
        driver_path = tmp_path / "driver.py"
        cfg_path.write_text(
            json.dumps(
                {
                    "structure": welcome_structure(),
                    "style": hero_logo_style(device=args.device),
                    "target": list(WELCOME_TARGET),
                    "elevation_deg": WELCOME_ELEVATION_DEG,
                    "azimuth0_deg": WELCOME_AZIMUTH0_DEG,
                    "ortho_scale": WELCOME_ORTHO_SCALE,
                    "px": int(args.px),
                    "samples": int(args.samples),
                    "out_png": str(raw_png),
                }
            ),
            encoding="utf-8",
        )
        driver_path.write_text(_DRIVER, encoding="utf-8")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        cmd = [
            str(blender),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(driver_path),
            "--",
            str(REPO_ROOT),
            str(cfg_path),
        ]
        proc = subprocess.run(
            cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False
        )
        for line in proc.stdout.splitlines():
            if line.startswith("[logo]"):
                print(line)
        if proc.returncode != 0 or not raw_png.is_file() or raw_png.stat().st_size == 0:
            print(proc.stdout[-4000:], file=sys.stderr)
            print(proc.stderr[-4000:], file=sys.stderr)
            print(f"Blender logo render failed (exit {proc.returncode})", file=sys.stderr)
            return 1

        with Image.open(raw_png) as raw_im:
            icon_512 = composite_studio_white_icon(raw_im, size=LOGO_PNG_SIZE)
        assets_dir = Path(args.assets_dir)
        assets_dir.mkdir(parents=True, exist_ok=True)

        png_out = assets_dir / "logo.png"
        ico_out = assets_dir / "logo.ico"
        staged: list[tuple[Path, Path]] = []
        try:
            with tempfile.NamedTemporaryFile(dir=assets_dir, prefix=".logo_", suffix=".png", delete=False) as tf_png:
                png_tmp = Path(tf_png.name)
            staged.append((png_tmp, png_out))
            icon_512.save(png_tmp, format="PNG", optimize=True)

            with tempfile.NamedTemporaryFile(dir=assets_dir, prefix=".logo_", suffix=".ico", delete=False) as tf_ico:
                ico_tmp = Path(tf_ico.name)
            staged.append((ico_tmp, ico_out))
            icon_512.save(ico_tmp, format="ICO", sizes=list(ICO_SIZES))

            for tmp_file, dest in staged:
                os.replace(tmp_file, dest)
        finally:
            for tmp_file, _dest in staged:
                if tmp_file.exists():
                    tmp_file.unlink(missing_ok=True)

    print(f"Wrote {png_out} ({png_out.stat().st_size:,} B) and {ico_out} ({ico_out.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
