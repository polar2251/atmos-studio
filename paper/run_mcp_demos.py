"""Run live end-to-end ``atmos mcp`` stdio demonstrations on Li2MnO3 and CO/Pt(111).

# INVARIANTS
# - Spawns unmodified ``python -m atmos_studio.cli mcp`` subprocesses over stdio JSON-RPC 2.0
#   inside an isolated temporary HOME/USERPROFILE so zero personal user state leaks.
# - Records every raw JSON-RPC request and response (with elapsed_ms; local checkout root redacted
#   to ``<REPO_ROOT>`` for public supplement portability) into LF JSONL transcripts.
# - Never touches GUI/Qt or fakes renderer/validator outputs; every PNG is rendered by Blender Cycles
#   through the live ``atmos_render`` MCP tool after strict ``atmos_validate`` gating.
# - Produces 600 DPI PNG + vector PDF (fonttype=42, DOUBLE=7.0 in, SHOW_TIMESTAMP=False).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from atmos_studio import __version__ as ATMOS_VERSION

SHOW_TIMESTAMP = False
DOUBLE = 7.0  # in (ACS double-column width)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 7,
        "axes.titlesize": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.linewidth": 0.6,
        "figure.dpi": 300,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

INK = "#1E242B"
MUTED_INK = "#4B5563"
BORDER_GRAY = "#CBD5E1"
ACCENT_BLUE = "#1D5B9B"


def _rel_display(path: Path) -> str:
    """Return POSIX path relative to ``REPO_ROOT`` when inside it, else absolute POSIX path."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _redact_repo_root(obj: Any, repo_root: Path) -> Any:
    """Replace machine-local repo checkout prefix with ``<REPO_ROOT>`` across nested JSON values."""
    raw_win = str(repo_root.resolve())
    raw_posix = repo_root.resolve().as_posix()
    raw_win_esc = raw_win.replace("\\", "\\\\")

    def _clean_str(s: str) -> str:
        out = s.replace(raw_win_esc, "<REPO_ROOT>")
        out = out.replace(raw_win, "<REPO_ROOT>")
        out = out.replace(raw_posix, "<REPO_ROOT>")
        return out

    if isinstance(obj, str):
        return _clean_str(obj)
    if isinstance(obj, list):
        return [_redact_repo_root(v, repo_root) for v in obj]
    if isinstance(obj, dict):
        return {k: _redact_repo_root(v, repo_root) for k, v in obj.items()}
    return obj


class LiveMcpSession:
    """Thin newline-delimited JSON-RPC 2.0 client over a real ``atmos mcp`` stdio subprocess."""

    def __init__(self, cwd: Path, transcript_path: Path, *, timeout_s: float = 180.0) -> None:
        self.cwd = cwd
        self.transcript_path = transcript_path
        self.timeout_s = float(timeout_s)
        self.records: list[dict[str, Any]] = []
        self._next_id = 1
        self._proc: subprocess.Popen[bytes] | None = None
        self._home_tmp: tempfile.TemporaryDirectory[str] | None = None
        self._stderr_fh: Any = None
        self._stderr_path: Path | None = None
        self._line_queue: queue.Queue[bytes | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None

    def __enter__(self) -> LiveMcpSession:
        self._home_tmp = tempfile.TemporaryDirectory(prefix="atmos_mcp_demo_home_")
        home_dir = Path(self._home_tmp.name)
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        env["USERPROFILE"] = str(home_dir)
        self._stderr_path = home_dir / "mcp_stderr.log"
        self._stderr_fh = self._stderr_path.open("w+", encoding="utf-8", errors="replace")
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "atmos_studio.cli", "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr_fh,
            cwd=str(self.cwd),
            env=env,
        )

        def _pump_stdout() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            try:
                for line in self._proc.stdout:
                    self._line_queue.put(line)
            finally:
                self._line_queue.put(None)

        self._reader_thread = threading.Thread(target=_pump_stdout, daemon=True)
        self._reader_thread.start()
        return self

    def _read_stderr_tail(self) -> str:
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.flush()
            except OSError:
                pass
        if self._stderr_path is not None and self._stderr_path.is_file():
            return self._stderr_path.read_text(encoding="utf-8", errors="replace").strip()
        return ""

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=10)
            if self._reader_thread is not None:
                self._reader_thread.join(timeout=5)
            stderr_txt = self._read_stderr_tail()
            if stderr_txt:
                self.records.append({"event": "server_stderr", "stderr": _redact_repo_root(stderr_txt, REPO_ROOT)})
        if self._stderr_fh is not None:
            try:
                self._stderr_fh.close()
            except OSError:
                pass
        if self._home_tmp is not None:
            self._home_tmp.cleanup()
        self.transcript_path.parent.mkdir(parents=True, exist_ok=True)
        with self.transcript_path.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in self.records:
                fh.write(json.dumps(_redact_repo_root(rec, REPO_ROOT), ensure_ascii=False) + "\n")

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        raw = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
        self._proc.stdin.write(raw)
        self._proc.stdin.flush()
        self.records.append({"step": len(self.records) + 1, "kind": "notification", "request": msg})

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None
        rid = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        raw = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
        t0 = time.perf_counter()
        self._proc.stdin.write(raw)
        self._proc.stdin.flush()
        try:
            line = self._line_queue.get(timeout=self.timeout_s)
        except queue.Empty as exc:
            self._proc.kill()
            stderr_tail = self._read_stderr_tail()
            raise TimeoutError(
                f"MCP request {method} (id={rid}) timed out after {self.timeout_s:.1f}s. stderr={stderr_tail}"
            ) from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if not line:
            stderr_tail = self._read_stderr_tail()
            raise RuntimeError(
                f"MCP server closed stdout unexpectedly during {method} (id={rid}). stderr={stderr_tail}"
            )
        resp = json.loads(line.decode("utf-8"))
        self.records.append(
            {
                "step": len(self.records) + 1,
                "kind": "rpc",
                "elapsed_ms": elapsed_ms,
                "request": msg,
                "response": resp,
            }
        )
        return resp

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        expect_error: bool = False,
    ) -> tuple[dict[str, Any], float]:
        resp = self.request("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            raise RuntimeError(f"JSON-RPC protocol error on {name}: {resp['error']}")
        result = resp["result"]
        is_err = bool(result.get("isError", False))
        elapsed_ms = float(self.records[-1]["elapsed_ms"])
        if is_err != expect_error:
            first_item = (result.get("content") or [{}])[0]
            txt = first_item.get("text", "") if isinstance(first_item, dict) else ""
            raise RuntimeError(
                f"Tool {name} isError={is_err} (expected {expect_error}): {txt}"
            )
        return result, elapsed_ms


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _trim_whitespace_pad(
    img: Image.Image,
    *,
    margin_frac: float = 0.045,
    aspect_w_over_h: float = 1.0,
) -> Image.Image:
    """Crop excessive pure-white border while keeping balanced framing at target aspect ratio."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    non_white = np.any(rgb < 250, axis=-1)
    if not np.any(non_white):
        return img.convert("RGB")
    ys, xs = np.nonzero(non_white)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    h, w = rgb.shape[:2]
    bw, bh = x1 - x0, y1 - y0
    pad_w = bw * (1.0 + 2.0 * margin_frac)
    pad_h = bh * (1.0 + 2.0 * margin_frac)
    if pad_w / max(1.0, pad_h) >= aspect_w_over_h:
        out_w = round(pad_w)
        out_h = round(out_w / aspect_w_over_h)
    else:
        out_h = round(pad_h)
        out_w = round(out_h * aspect_w_over_h)
    out_w = max(out_w, 64)
    out_h = max(out_h, 64)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    nx0 = round(cx - 0.5 * out_w)
    ny0 = round(cy - 0.5 * out_h)
    nx1 = nx0 + out_w
    ny1 = ny0 + out_h
    canvas = Image.new("RGB", (out_w, out_h), (255, 255, 255))
    src_x0 = max(0, nx0)
    src_y0 = max(0, ny0)
    src_x1 = min(w, nx1)
    src_y1 = min(h, ny1)
    dst_x0 = src_x0 - nx0
    dst_y0 = src_y0 - ny0
    crop = img.convert("RGB").crop((src_x0, src_y0, src_x1, src_y1))
    canvas.paste(crop, (dst_x0, dst_y0))
    return canvas


def run_li2mno3_session(
    out_dir: Path,
    *,
    samples_before: int = 48,
    samples_after: int = 96,
    resolution: int = 900,
) -> dict[str, Any]:
    """Session 1: Li2MnO3 (C2/m) cathode — inspect, baseline, typo reject, polyhedra+Wyckoff patch, validate, render."""
    art_dir = out_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    transcript = out_dir / "session_li2mno3.jsonl"

    struct_rel = "examples/dilab_specimens/01_li2mno3_c2m/01_li2mno3_c2m.extxyz"
    style_p = art_dir / "li2mno3_refined.style.json"
    view_p = art_dir / "li2mno3_refined.view.json"
    before_p = art_dir / "li2mno3_before.png"
    after_p = art_dir / "li2mno3_after.png"

    style_arg = _rel_display(style_p)
    view_arg = _rel_display(view_p)
    before_arg = _rel_display(before_p)
    after_arg = _rel_display(after_p)

    for p in (style_p, view_p, before_p, after_p):
        if p.exists():
            p.unlink()

    timings: dict[str, float] = {}
    with LiveMcpSession(REPO_ROOT, transcript) as mcp:
        init_resp = mcp.request("initialize", {"protocolVersion": "2025-03-26"})
        mcp.notify("notifications/initialized")
        tools_resp = mcp.request("tools/list")
        tool_count = len(tools_resp["result"]["tools"])

        gui_res, timings["gui_status_ms"] = mcp.call_tool("atmos_gui", {"action": "status", "path": struct_rel})
        gui_meta = json.loads(gui_res["content"][0]["text"])

        insp_res, timings["inspect_ms"] = mcp.call_tool(
            "atmos_inspect",
            {
                "path": struct_rel,
                "check": True,
                "include_semantics": True,
                "include_profile": True,
                "query": "elem=Mn",
            },
        )
        insp_data = json.loads(insp_res["content"][0]["text"])

        # Step 1: Baseline headless Cycles render using built-in default style
        _, timings["render_before_ms"] = mcp.call_tool(
            "atmos_render",
            {
                "path": struct_rel,
                "out": before_arg,
                "style": "default",
                "view": "iso",
                "samples": samples_before,
                "resolution": [resolution, resolution],
                "background": "white",
            },
        )

        # Step 2a: Fail-fast schema guard demonstration (agent typo rejected with fuzzy recovery hint)
        typo_res, timings["patch_reject_ms"] = mcp.call_tool(
            "atmos_patch",
            {
                "patches": "polyhedra.bevel_wdith=0.032",
                "style_path": style_arg,
            },
            expect_error=True,
        )
        typo_msg = typo_res["content"][0]["text"]

        # Step 2b: Valid declarative patch enabling beveled MnO6 octahedra + 5 Wyckoff site classes
        patch_exprs = [
            "bonds.enabled=false",
            "cell.enabled=false",
            "polyhedra.enabled=true",
            "polyhedra.centers=[Mn]",
            "polyhedra.ligands=[O]",
            "polyhedra.cutoff=2.35",
            "polyhedra.min_vertices=6",
            "polyhedra.max_vertices=6",
            "polyhedra.color=#AD1F9B",
            "polyhedra.alpha=0.46",
            "polyhedra.roughness=0.06",
            "polyhedra.coat_weight=0.78",
            "polyhedra.ior=1.64",
            "polyhedra.bevel_width=0.032",
            "polyhedra.bevel_segments=3",
            "polyhedra.edge_radius=0.04",
            "polyhedra.edge_color=#6F1065",
            "polyhedra.show_center_bonds=true",
            "elements.colors.Mn=#901681",
            "elements.colors.O=#EA555D",
            "elements.colors.Li=#4BA8EA",
            "elements.site_colors.Mn=#901681",
            "elements.site_colors.O=#EA555D",
            "elements.site_colors.Li_4h=#4BA8EA",
            "elements.site_colors.Li_2c=#F7AD45",
            "elements.site_colors.Li_2b=#55C57E",
            "elements.radii.Mn=0.41",
            "elements.radii.O=0.33",
            "elements.radii.Li=0.50",
            "elements.site_radii.Mn=0.41",
            "elements.site_radii.O=0.33",
            "elements.site_radii.Li_4h=0.50",
            "elements.site_radii.Li_2c=0.50",
            "elements.site_radii.Li_2b=0.50",
            "material.roughness=0.35",
            "material.coat_weight=0.085",
            f"render.samples={samples_after}",
            "render.background=white",
            "render.view_transform=AgX",
            "view.camera_type=PERSP",
            "view.preset=iso",
            "view.fit_to_scene=true",
            "view.lens=56",
            "view.dof_enabled=true",
            "view.dof_fstop=3.2",
        ]
        patch_res, timings["patch_apply_ms"] = mcp.call_tool(
            "atmos_patch",
            {
                "patches": patch_exprs,
                "style_path": style_arg,
                "view_path": view_arg,
            },
        )
        patch_data = json.loads(patch_res["content"][0]["text"])

        # Step 3: Strict Schema v1.0 gate before final Cycles compilation
        val_res, timings["validate_ms"] = mcp.call_tool(
            "atmos_validate", {"paths": [style_arg, view_arg], "strict": True}
        )
        val_data = json.loads(val_res["content"][0]["text"])
        if val_data.get("ok") is not True:
            raise RuntimeError(f"atmos_validate failed on Li2MnO3 artifacts: {val_data}")

        # Step 4: Refined Cycles compilation using validated style + view JSONs
        _, timings["render_after_ms"] = mcp.call_tool(
            "atmos_render",
            {
                "path": struct_rel,
                "out": after_arg,
                "style": style_arg,
                "view": view_arg,
                "samples": samples_after,
                "resolution": [resolution, resolution],
                "background": "white",
            },
        )

    return {
        "case": "li2mno3_c2m",
        "server_info": init_resp["result"].get("serverInfo", {}),
        "tool_count": tool_count,
        "gui_alive": gui_meta.get("gui_alive"),
        "gui_mode": gui_meta.get("gui_mode"),
        "formula": insp_data["formula"],
        "atom_count": insp_data["atom_count"],
        "diagnostics_status": insp_data["diagnostics"]["status"],
        "system_class": insp_data["diagnostics"]["system_class"],
        "semantics_summary": insp_data["semantics"]["summary_tokens"],
        "query_mn_count": insp_data["query"]["count"],
        "rejected_typo_error": typo_msg,
        "patched_field_count": len(patch_data.get("changed", [])),
        "style_sha256": _file_sha256(style_p),
        "view_sha256": _file_sha256(view_p),
        "before_png": before_arg,
        "after_png": after_arg,
        "transcript": _rel_display(transcript),
        "timings_ms": timings,
    }


def run_co_pt111_session(
    out_dir: Path,
    *,
    samples_before: int = 48,
    samples_after: int = 64,
    resolution: int = 900,
) -> dict[str, Any]:
    """Session 2: CO/Pt(111) slab + Delta-rho .cube — inspect, baseline, zero-iso reject, dual-lobe patch, validate, render."""
    art_dir = out_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    transcript = out_dir / "session_co_pt111.jsonl"

    struct_rel = "examples/dilab_specimens/04_co_pt111_chgdiff/04_co_pt111_chgdiff.cube"
    style_p = art_dir / "co_pt111_refined.style.json"
    view_p = art_dir / "co_pt111_refined.view.json"
    before_p = art_dir / "co_pt111_before.png"
    after_p = art_dir / "co_pt111_after.png"

    style_arg = _rel_display(style_p)
    view_arg = _rel_display(view_p)
    before_arg = _rel_display(before_p)
    after_arg = _rel_display(after_p)

    for p in (style_p, view_p, before_p, after_p):
        if p.exists():
            p.unlink()

    timings: dict[str, float] = {}
    with LiveMcpSession(REPO_ROOT, transcript) as mcp:
        init_resp = mcp.request("initialize", {"protocolVersion": "2025-03-26"})
        mcp.notify("notifications/initialized")
        tools_resp = mcp.request("tools/list")
        tool_count = len(tools_resp["result"]["tools"])

        gui_res, timings["gui_status_ms"] = mcp.call_tool("atmos_gui", {"action": "status", "path": struct_rel})
        gui_meta = json.loads(gui_res["content"][0]["text"])

        insp_res, timings["inspect_ms"] = mcp.call_tool(
            "atmos_inspect",
            {
                "path": struct_rel,
                "check": True,
                "include_semantics": True,
                "include_profile": True,
                "query": "adsorbate",
            },
        )
        insp_data = json.loads(insp_res["content"][0]["text"])

        # Step 1: Baseline headless Cycles render using built-in default style (no isosurface lobes)
        _, timings["render_before_ms"] = mcp.call_tool(
            "atmos_render",
            {
                "path": struct_rel,
                "out": before_arg,
                "style": "default",
                "view": "side-oblique",
                "samples": samples_before,
                "resolution": [resolution, resolution],
                "background": "white",
            },
        )

        # Step 2a: Fail-fast physical schema guard demonstration (zero isovalue rejected)
        zero_res, timings["patch_reject_ms"] = mcp.call_tool(
            "atmos_patch",
            {
                "patches": "isosurfaces.isovalue=0.0",
                "style_path": style_arg,
            },
            expect_error=True,
        )
        zero_msg = zero_res["content"][0]["text"]

        # Step 2b: Valid declarative patch enabling +/-0.015 e A^-3 dual Delta-rho lobes + space-filling Pt + DOF
        patch_exprs = [
            "elements.radius_mode=vdw",
            "elements.colors.Pt=#7A828A",
            "elements.colors.C=#3F3F46",
            "elements.colors.O=#A63A50",
            "elements.radii.Pt=1.38",
            "elements.radii.C=0.40",
            "elements.radii.O=0.38",
            "elements.vdw_radii.Pt=1.38",
            "elements.vdw_radii.C=0.40",
            "elements.vdw_radii.O=0.38",
            "material.metal.metallic=0.38",
            "material.metal.roughness=0.24",
            "material.nonmetal.metallic=0.02",
            "material.nonmetal.roughness=0.26",
            "bonds.enabled=true",
            "bonds.mode=table",
            "bonds.color_mode=bicolor",
            "bonds.bicolor_split=surface",
            "bonds.radius=0.13",
            "bonds.cutoffs.Pt-C=2.3",
            "bonds.cutoffs.C-O=1.5",
            "cell.enabled=true",
            "cell.color=#5B6470",
            "cell.radius=0.035",
            "isosurfaces.enabled=true",
            "isosurfaces.isovalue=0.015",
            "isosurfaces.dual=true",
            "isosurfaces.pos_color=#2B8C9E",
            "isosurfaces.neg_color=#A63A50",
            "isosurfaces.alpha=0.50",
            "isosurfaces.style=translucent",
            "isosurfaces.transparent_shadow=true",
            "isosurfaces.two_sided=true",
            f"render.samples={samples_after}",
            "render.background=white",
            "render.view_transform=AgX",
            "view.camera_type=PERSP",
            "view.preset=side-oblique",
            "view.fit_to_scene=true",
            "view.lens=50",
            "view.dof_enabled=true",
            "view.dof_fstop=4.0",
        ]
        patch_res, timings["patch_apply_ms"] = mcp.call_tool(
            "atmos_patch",
            {
                "patches": patch_exprs,
                "style_path": style_arg,
                "view_path": view_arg,
            },
        )
        patch_data = json.loads(patch_res["content"][0]["text"])

        # Step 3: Strict Schema v1.0 gate before final Cycles compilation
        val_res, timings["validate_ms"] = mcp.call_tool(
            "atmos_validate", {"paths": [style_arg, view_arg], "strict": True}
        )
        val_data = json.loads(val_res["content"][0]["text"])
        if val_data.get("ok") is not True:
            raise RuntimeError(f"atmos_validate failed on CO/Pt(111) artifacts: {val_data}")

        # Step 4: Refined Cycles compilation using validated style + view JSONs
        _, timings["render_after_ms"] = mcp.call_tool(
            "atmos_render",
            {
                "path": struct_rel,
                "out": after_arg,
                "style": style_arg,
                "view": view_arg,
                "samples": samples_after,
                "resolution": [resolution, resolution],
                "background": "white",
            },
        )

    return {
        "case": "co_pt111_chgdiff",
        "server_info": init_resp["result"].get("serverInfo", {}),
        "tool_count": tool_count,
        "gui_alive": gui_meta.get("gui_alive"),
        "gui_mode": gui_meta.get("gui_mode"),
        "formula": insp_data["formula"],
        "atom_count": insp_data["atom_count"],
        "diagnostics_status": insp_data["diagnostics"]["status"],
        "system_class": insp_data["diagnostics"]["system_class"],
        "semantics_summary": insp_data["semantics"]["summary_tokens"],
        "query_adsorbate_count": insp_data["query"]["count"],
        "adsorbate_indices": insp_data["query"]["indices"],
        "rejected_isovalue_error": zero_msg,
        "patched_field_count": len(patch_data.get("changed", [])),
        "style_sha256": _file_sha256(style_p),
        "view_sha256": _file_sha256(view_p),
        "before_png": before_arg,
        "after_png": after_arg,
        "transcript": _rel_display(transcript),
        "timings_ms": timings,
    }


def _resolve_artifact_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def compose_mcp_demo_figure(
    li_summary: dict[str, Any],
    co_summary: dict[str, Any],
    out_dir: Path,
) -> tuple[Path, Path]:
    """Compose 2x2 publication figure comparing baseline vs schema-patched Cycles MCP compiles."""
    if li_summary["tool_count"] != co_summary["tool_count"]:
        raise RuntimeError(
            f"Inconsistent MCP tool counts across sessions: {li_summary['tool_count']} vs {co_summary['tool_count']}"
        )
    if li_summary["gui_alive"] is not False or co_summary["gui_alive"] is not False:
        raise RuntimeError(
            f"Expected headless demo sessions (gui_alive=False), got {li_summary['gui_alive']} / {co_summary['gui_alive']}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    img_paths = [
        _resolve_artifact_path(li_summary["before_png"]),
        _resolve_artifact_path(li_summary["after_png"]),
        _resolve_artifact_path(co_summary["before_png"]),
        _resolve_artifact_path(co_summary["after_png"]),
    ]
    missing = [str(p) for p in img_paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing rendered MCP demo PNG(s) required for figure composition; run without --compose-only first: "
            + ", ".join(missing)
        )

    im_li_before = _trim_whitespace_pad(Image.open(img_paths[0]), margin_frac=0.04, aspect_w_over_h=1.42)
    im_li_after = _trim_whitespace_pad(Image.open(img_paths[1]), margin_frac=0.04, aspect_w_over_h=1.42)
    im_co_before = _trim_whitespace_pad(Image.open(img_paths[2]), margin_frac=0.04, aspect_w_over_h=1.0)
    im_co_after = _trim_whitespace_pad(Image.open(img_paths[3]), margin_frac=0.04, aspect_w_over_h=1.0)

    fig = plt.figure(figsize=(DOUBLE, 5.85))
    gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[0.71, 1.0],
        left=0.025,
        right=0.975,
        top=0.925,
        bottom=0.065,
        hspace=0.23,
        wspace=0.11,
    )

    panels = [
        (
            0,
            0,
            "(a)",
            r"$\mathrm{Li_2MnO_3}$ ($C2/m$): Baseline MCP Render",
            "default style, iso camera (no polyhedra or site colors)",
            im_li_before,
            f"render: {li_summary['timings_ms']['render_before_ms'] / 1000.0:.2f} s",
        ),
        (
            0,
            1,
            "(b)",
            r"$\mathrm{Li_2MnO_3}$ ($C2/m$): Patched & Validated Compile",
            r"atmos_patch: beveled $\mathrm{MnO_6}$ octahedra, 5 Wyckoff sites, $f/3.2$",
            im_li_after,
            (
                f"patch+validate: {(li_summary['timings_ms']['patch_apply_ms'] + li_summary['timings_ms']['validate_ms']):.0f} ms"
                f"  |  render: {li_summary['timings_ms']['render_after_ms'] / 1000.0:.2f} s"
            ),
        ),
        (
            1,
            0,
            "(c)",
            r"$\mathrm{CO/Pt(111)}$ Slab (.cube): Baseline MCP Render",
            "default style, side-oblique camera (no volumetric lobes)",
            im_co_before,
            f"render: {co_summary['timings_ms']['render_before_ms'] / 1000.0:.2f} s",
        ),
        (
            1,
            1,
            "(d)",
            r"$\mathrm{CO/Pt(111)}$ Slab (.cube): Patched & Validated Compile",
            r"atmos_patch: $\pm 0.015\ e\ \mathrm{\AA}^{-3}$ $\Delta\rho$, Transparent Shadow, $f/4.0$",
            im_co_after,
            (
                f"patch+validate: {(co_summary['timings_ms']['patch_apply_ms'] + co_summary['timings_ms']['validate_ms']):.0f} ms"
                f"  |  render: {co_summary['timings_ms']['render_after_ms'] / 1000.0:.2f} s"
            ),
        ),
    ]

    for r_i, c_i, tag, title, subtitle, pil_img, foot in panels:
        ax = fig.add_subplot(gs[r_i, c_i])
        ax.imshow(np.asarray(pil_img))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(INK if c_i == 1 else BORDER_GRAY)
            sp.set_linewidth(0.85 if c_i == 1 else 0.65)
        ax.set_title(f"{title}\n{subtitle}", fontsize=6.4, fontweight="bold", color=INK, pad=4.0, linespacing=1.28)
        ax.text(
            0.025,
            0.975,
            tag,
            transform=ax.transAxes,
            fontsize=8.5,
            fontweight="bold",
            color=INK,
            va="top",
            ha="left",
            bbox={"boxstyle": "square,pad=0.16", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.88},
        )
        ax.text(
            0.50,
            -0.025,
            foot,
            transform=ax.transAxes,
            fontsize=5.6,
            color=MUTED_INK,
            va="top",
            ha="center",
        )

    # Row transition arrows between baseline (left) and refined (right) columns
    for y_mid, label in [
        (0.760, "atmos_patch\n+ validate"),
        (0.285, "atmos_patch\n+ validate"),
    ]:
        fig.text(
            0.50,
            y_mid + 0.025,
            label,
            fontsize=5.5,
            fontweight="bold",
            color=ACCENT_BLUE,
            ha="center",
            va="bottom",
        )
        fig.text(
            0.50,
            y_mid,
            "\u2192",
            fontsize=12.0,
            fontweight="bold",
            color=ACCENT_BLUE,
            ha="center",
            va="center",
        )

    n_tools = int(li_summary["tool_count"])
    gui_flag = "true" if li_summary["gui_alive"] else "false"
    li_ver = str((li_summary.get("server_info") or {}).get("version") or ATMOS_VERSION)
    co_ver = str((co_summary.get("server_info") or {}).get("version") or li_ver)
    if li_ver != co_ver:
        raise ValueError(f"Mismatched recorded serverInfo.version across sessions: {li_ver!r} vs {co_ver!r}")
    fig.text(
        0.50,
        0.012,
        (
            f"Live headless stdio atmos mcp (v{li_ver}, {n_tools} tools, gui_alive={gui_flag})  |  "
            "Schema v1.0 rejected typo (bevel_wdith) & degenerate isovalue=0.0 before Cycles compile"
        ),
        fontsize=5.8,
        color=INK,
        ha="center",
        va="bottom",
    )

    if SHOW_TIMESTAMP:
        fig.text(
            0.99,
            0.005,
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            ha="right",
            va="bottom",
            fontsize=6.0,
            color="#7A828A",
        )

    pdf_path = out_dir / "fig5_mcp_demo.pdf"
    png_path = out_dir / "fig5_mcp_demo.png"
    fig.savefig(pdf_path, bbox_inches=fig.bbox_inches)
    fig.savefig(png_path, dpi=600, bbox_inches=fig.bbox_inches)
    plt.close(fig)
    return pdf_path, png_path


TRANSCRIPT_FILES: tuple[str, ...] = ("session_li2mno3.jsonl", "session_co_pt111.jsonl")
ARTIFACT_FILES: tuple[str, ...] = (
    "li2mno3_before.png",
    "li2mno3_after.png",
    "li2mno3_refined.style.json",
    "li2mno3_refined.view.json",
    "co_pt111_before.png",
    "co_pt111_after.png",
    "co_pt111_refined.style.json",
    "co_pt111_refined.view.json",
)


def _probe_gpu_state() -> dict[str, Any]:
    """Query local NVIDIA GPU utilization/VRAM via ``nvidia-smi`` when available."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "smi_found": False}
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "smi_found": True, "error": f"{type(exc).__name__}: {exc}"}
    if proc.returncode != 0 or not proc.stdout.strip():
        return {
            "available": False,
            "smi_found": True,
            "error": f"nvidia-smi rc={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}",
        }
    best: dict[str, Any] | None = None
    best_util = -1.0
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            return {"available": False, "smi_found": True, "error": f"malformed nvidia-smi line: {line!r}"}
        try:
            util = float(parts[1])
            used = float(parts[2])
            total = float(parts[3])
        except (ValueError, OverflowError) as exc:
            return {"available": False, "smi_found": True, "error": f"non-numeric nvidia-smi value: {exc} ({line!r})"}
        if not (math.isfinite(util) and math.isfinite(used) and math.isfinite(total)):
            return {"available": False, "smi_found": True, "error": f"non-finite nvidia-smi value: {line!r}"}
        util_pct = round(util, 2)
        entry = {
            "available": True,
            "smi_found": True,
            "name": parts[0],
            "gpu_util_pct": util_pct,
            "vram_used_mib": round(used),
            "vram_total_mib": round(total),
        }
        if best is None or util_pct > best_util:
            best = entry
            best_util = util_pct
    return best or {"available": False, "smi_found": True, "error": "empty nvidia-smi output"}


def _snapshot_run_outputs(out_dir: Path, dst_dir: Path) -> None:
    """Copy the exact required transcripts and 8 artifacts from *out_dir* into *dst_dir*."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in TRANSCRIPT_FILES:
        src = out_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Expected transcript missing after repeat: {src}")
        shutil.copy2(src, dst_dir / fname)
    art_dst = dst_dir / "artifacts"
    art_dst.mkdir(parents=True, exist_ok=True)
    for fname in ARTIFACT_FILES:
        src = out_dir / "artifacts" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Expected artifact missing after repeat: {src}")
        shutil.copy2(src, art_dst / fname)


def _restore_run_outputs(src_dir: Path, out_dir: Path) -> None:
    """Atomically restore the selected repeat's exact transcripts and 8 artifacts into *out_dir*."""
    for fname in TRANSCRIPT_FILES:
        src = src_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Snapshot transcript missing: {src}")
    for fname in ARTIFACT_FILES:
        src = src_dir / "artifacts" / fname
        if not src.is_file():
            raise FileNotFoundError(f"Snapshot artifact missing: {src}")

    for fname in TRANSCRIPT_FILES:
        tmp_f = out_dir / f".{fname}.{os.getpid()}.tmp"
        try:
            shutil.copy2(src_dir / fname, tmp_f)
            os.replace(tmp_f, out_dir / fname)
        finally:
            if tmp_f.exists():
                tmp_f.unlink(missing_ok=True)

    art_dst = out_dir / "artifacts"
    staged = out_dir / f".artifacts.{os.getpid()}.tmp"
    backup = out_dir / f".artifacts.{os.getpid()}.bak"
    for stale in (staged, backup):
        if stale.is_dir():
            shutil.rmtree(stale)
    swapped = False
    try:
        staged.mkdir(parents=True, exist_ok=True)
        for fname in ARTIFACT_FILES:
            shutil.copy2(src_dir / "artifacts" / fname, staged / fname)
        if art_dst.exists():
            os.replace(art_dst, backup)
        os.replace(staged, art_dst)
        swapped = True
    except BaseException:
        if not swapped and backup.exists() and not art_dst.exists():
            os.replace(backup, art_dst)
        raise
    finally:
        if staged.is_dir():
            shutil.rmtree(staged, ignore_errors=True)
        if swapped and backup.is_dir():
            shutil.rmtree(backup, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute live headless atmos mcp demos and build Figure 5.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "paper" / "mcp_demo_transcripts")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "paper" / "figures")
    parser.add_argument("--samples-before", type=int, default=48)
    parser.add_argument("--samples-li-after", type=int, default=96)
    parser.add_argument("--samples-co-after", type=int, default=64)
    parser.add_argument("--resolution", type=int, default=900)
    parser.add_argument("--repeats", type=int, default=3, help="Number of clean back-to-back runs; median run is selected.")
    parser.add_argument(
        "--max-gpu-util",
        type=int,
        default=15,
        help="Abort if nvidia-smi reports GPU utilization above this percent before starting (-1 disables, 0..100).",
    )
    parser.add_argument("--compose-only", action="store_true", help="Re-compose Figure 5 from existing demo_summary.json.")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.compose_only:
        summary_path = args.out_dir / "demo_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing {summary_path}; run without --compose-only first.")
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        li_sum, co_sum = existing["sessions"][0], existing["sessions"][1]
        pdf_p, png_p = compose_mcp_demo_figure(li_sum, co_sum, args.fig_dir)
        print(f"Re-composed Figure 5 -> {pdf_p}, {png_p}")
        return 0

    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1 (got {args.repeats})")
    if args.max_gpu_util != -1 and not (0 <= args.max_gpu_util <= 100):
        raise ValueError(f"--max-gpu-util must be -1 or in 0..100 (got {args.max_gpu_util})")

    gpu_state = _probe_gpu_state()
    if args.max_gpu_util >= 0:
        if gpu_state.get("smi_found") and not gpu_state.get("available"):
            raise RuntimeError(f"GPU preflight probe failed: {gpu_state.get('error', 'unknown error')}")
        if gpu_state.get("available") and float(gpu_state["gpu_util_pct"]) > float(args.max_gpu_util):
            raise RuntimeError(
                f"GPU busy before demo recording: {gpu_state['gpu_util_pct']}% util "
                f"({gpu_state['vram_used_mib']}/{gpu_state['vram_total_mib']} MiB); "
                f"threshold --max-gpu-util={args.max_gpu_util}%."
            )

    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="atmos_mcp_demo_repeats_") as snap_root:
        snap_base = Path(snap_root)
        orig_snap = snap_base / "orig"
        had_orig = all((args.out_dir / f).is_file() for f in TRANSCRIPT_FILES) and all(
            (args.out_dir / "artifacts" / f).is_file() for f in ARTIFACT_FILES
        )
        if had_orig:
            _snapshot_run_outputs(args.out_dir, orig_snap)
        try:
            for rep_idx in range(1, args.repeats + 1):
                li_sum = run_li2mno3_session(
                    args.out_dir,
                    samples_before=args.samples_before,
                    samples_after=args.samples_li_after,
                    resolution=args.resolution,
                )
                co_sum = run_co_pt111_session(
                    args.out_dir,
                    samples_before=args.samples_before,
                    samples_after=args.samples_co_after,
                    resolution=args.resolution,
                )
                refined_total = float(li_sum["timings_ms"]["render_after_ms"]) + float(
                    co_sum["timings_ms"]["render_after_ms"]
                )
                snap_dir = snap_base / f"run_{rep_idx}"
                _snapshot_run_outputs(args.out_dir, snap_dir)
                runs.append(
                    {
                        "repeat": rep_idx,
                        "refined_total_ms": round(refined_total, 2),
                        "li2mno3": li_sum,
                        "co_pt111": co_sum,
                        "_snap_dir": snap_dir,
                    }
                )
                print(
                    f"[mcp-demo] repeat {rep_idx}/{args.repeats}: "
                    f"Li2MnO3 warm={li_sum['timings_ms']['render_after_ms']:.2f} ms, "
                    f"CO/Pt(111) warm={co_sum['timings_ms']['render_after_ms']:.2f} ms "
                    f"(sum={refined_total:.2f} ms)",
                    flush=True,
                )

            ranked = sorted(runs, key=lambda r: (r["refined_total_ms"], r["repeat"]))
            chosen = ranked[len(ranked) // 2]
            _restore_run_outputs(chosen["_snap_dir"], args.out_dir)
        except BaseException:
            if had_orig:
                _restore_run_outputs(orig_snap, args.out_dir)
            raise

    li_sum = chosen["li2mno3"]
    co_sum = chosen["co_pt111"]
    pdf_p, png_p = compose_mcp_demo_figure(li_sum, co_sum, args.fig_dir)

    repeat_runs_meta = [
        {
            "repeat": r["repeat"],
            "refined_total_ms": r["refined_total_ms"],
            "li2mno3_timings_ms": r["li2mno3"]["timings_ms"],
            "co_pt111_timings_ms": r["co_pt111"]["timings_ms"],
        }
        for r in runs
    ]

    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "atmos_version": ATMOS_VERSION,
        "isolated_home": True,
        "gpu_preflight": gpu_state,
        "repeats_count": args.repeats,
        "selected_repeat": chosen["repeat"],
        "selection_metric": "median(li2mno3.render_after_ms + co_pt111.render_after_ms); upper-median on even N",
        "path_redaction": "<REPO_ROOT> replaces local checkout path in JSONL transcripts; tool payloads are otherwise verbatim.",
        "figure_pdf": _rel_display(pdf_p),
        "figure_png": _rel_display(png_p),
        "sessions": [li_sum, co_sum],
        "repeat_runs": repeat_runs_meta,
    }
    summary_path = args.out_dir / "demo_summary.json"
    summary_tmp = args.out_dir / f".demo_summary.{os.getpid()}.tmp.json"
    try:
        with summary_tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        os.replace(summary_tmp, summary_path)
    finally:
        if summary_tmp.exists():
            summary_tmp.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
