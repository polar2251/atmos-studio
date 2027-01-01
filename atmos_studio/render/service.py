"""Shared Blender Cycles execution service (warm worker + cold CLI) and output freshness checks."""

from __future__ import annotations

import atexit
from collections.abc import Callable
import inspect
import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import threading
from typing import Any

from atmos_studio.render.postprocess import postprocess_rendered_png
from atmos_studio.render.request import RenderRequest
from atmos_studio.render.resolve import ResolvedScene, resolve_scene

_LOG = logging.getLogger(__name__)
_SHARED_SERVICE: WarmCyclesService | None = None
_SHARED_LOCK = threading.Lock()


def prepare_output_freshness(out_path: Path) -> tuple[int, int] | None:
    """Record pre-render mtime and shift an existing file's mtime back 2s to beat NTFS timer granularity."""
    try:
        st = out_path.stat()
    except OSError:
        return None
    orig_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
    shifted_ns = max(0, orig_ns - 2_000_000_000)
    try:
        os.utime(out_path, ns=(int(getattr(st, "st_atime_ns", orig_ns)), shifted_ns))
        after_ns = int(getattr(out_path.stat(), "st_mtime_ns", shifted_ns))
        return (orig_ns, after_ns)
    except OSError:
        return (orig_ns, orig_ns)


def restore_output_mtime(out_path: Path, pre_fresh: tuple[int, int] | None) -> None:
    """Restore pre-render mtime if *out_path* was shifted by us and untouched since."""
    if pre_fresh is None or not out_path.is_file():
        return
    try:
        st_cur = out_path.stat()
        cur_ns = int(getattr(st_cur, "st_mtime_ns", int(st_cur.st_mtime * 1e9)))
        if cur_ns == pre_fresh[1]:
            os.utime(out_path, ns=(int(getattr(st_cur, "st_atime_ns", pre_fresh[0])), pre_fresh[0]))
    except OSError:
        pass


def verify_rendered_output(
    out_path: Path,
    pre_fresh: tuple[int, int] | None,
    context: str = "Blender render",
) -> None:
    """Verify ``out_path`` exists, is non-empty, and was freshly updated after ``pre_fresh``."""
    if not out_path.is_file():
        raise RuntimeError(f"{context} exited 0 without creating output file: {out_path}")
    st = out_path.stat()
    if st.st_size <= 0:
        restore_output_mtime(out_path, pre_fresh)
        raise RuntimeError(f"{context} produced an empty output file (0 bytes): {out_path}")
    if pre_fresh is not None:
        cur_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9)))
        if cur_ns <= pre_fresh[1]:
            restore_output_mtime(out_path, pre_fresh)
            raise RuntimeError(f"{context} exited 0 without updating pre-existing output file: {out_path}")


class WarmCyclesService:
    """Thread-safe warm headless Blender Cycles worker shared by MCP ``atmos_render`` and ``compose``."""

    def __init__(self, worker: Any | None = None) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        if worker is not None:
            self._worker = worker
        else:
            from atmos_studio.core.preview_worker import BlenderPreviewWorker

            self._worker = BlenderPreviewWorker(
                on_done=lambda _seq, _out: None,
                on_error=lambda _seq, _msg: None,
                on_status=None,
            )

    def render_resolved(
        self,
        resolved: ResolvedScene,
        out_path: Path,
        *,
        blender: str | None = None,
        timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        """Render a :class:`ResolvedScene` into *out_path* via the warm Cycles worker and postprocess it."""
        from atmos_studio.cli import find_blender_executable

        blender_exe = find_blender_executable(blender)
        out_resolved = out_path.expanduser().resolve()
        out_resolved.parent.mkdir(parents=True, exist_ok=True)

        with self._lock, tempfile.TemporaryDirectory(prefix="atmos_warm_svc_") as td_str:
            td = Path(td_str)
            self._seq += 1
            seq = self._seq

            struct_json = td / "structure.json"
            struct_json.write_bytes(resolved.payload_bytes)
            style_json = td / "style.json"
            style_json.write_text(json.dumps(resolved.style, indent=2), encoding="utf-8")

            if isinstance(resolved.view, dict):
                view_json = td / "view.json"
                view_json.write_text(json.dumps(resolved.view, indent=2), encoding="utf-8")
                view_arg = str(view_json)
            else:
                view_arg = str(resolved.view)

            render_payload: dict[str, Any] = {
                "blender_exe": str(blender_exe),
                "seq": seq,
                "scene_key": resolved.scene_key,
                "geom_key": resolved.geom_key,
                "structure": str(struct_json),
                "style": str(style_json),
                "view": view_arg,
                "out": str(out_resolved),
                "resolution": [resolved.resolution[0], resolved.resolution[1]],
                "samples": int(resolved.samples),
                "bonds": resolved.bonds,
                "bond_color": resolved.bond_color,
                "radius_scale": float(resolved.radius_scale),
                "no_cell": bool(resolved.no_cell),
                "fit_view": bool(resolved.fit_view),
                "crop_z": list(resolved.crop_z) if resolved.crop_z is not None else None,
                "caller_checked_freshness": True,
            }

            log_lines: list[str] = []
            cancel_cb = getattr(self._worker, "cancel_active", None) or getattr(self._worker, "stop", None)
            timer = threading.Timer(timeout_s, cancel_cb) if callable(cancel_cb) else None
            if timer is not None:
                timer.daemon = True
                timer.start()

            pre_fresh = prepare_output_freshness(out_resolved)
            try:
                rf_sig = inspect.signature(self._worker.render_final)
                accepts_on_log = "on_log" in rf_sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in rf_sig.parameters.values()
                )
                if accepts_on_log:
                    rc = self._worker.render_final(render_payload, on_log=log_lines.append)
                else:
                    rc = self._worker.render_final(render_payload)
            except Exception:
                restore_output_mtime(out_resolved, pre_fresh)
                raise
            finally:
                if timer is not None:
                    timer.cancel()

            if rc != 0:
                restore_output_mtime(out_resolved, pre_fresh)
                tail = "\n".join(log_lines[-20:])
                detail = f":\n{tail}" if tail else ""
                raise RuntimeError(f"Warm Cycles worker failed (exit code {rc}){detail}")
            verify_rendered_output(out_resolved, pre_fresh, "Warm Cycles worker")
            postprocess_rendered_png(out_resolved, resolved)

        return {"status": "ok", "image": str(out_resolved)}

    def render_request(self, req: RenderRequest) -> dict[str, Any]:
        """Resolve *req* and render it into ``req.out_path`` via the warm Cycles worker."""
        if req.out_path is None:
            raise ValueError("WarmCyclesService.render_request requires an output path.")
        resolved = resolve_scene(req)
        return self.render_resolved(resolved, req.out_path, blender=req.blender)

    def render_panel_command(
        self,
        payload_cmd: dict[str, Any],
        out_path: Path,
        *,
        context: str = "Cycles compose panel",
    ) -> None:
        """Execute a low-level panel render command under the shared warm lock with freshness checks."""
        with self._lock:
            self._seq += 1
            req_cmd = dict(payload_cmd)
            req_cmd["seq"] = self._seq
            req_cmd["caller_checked_freshness"] = True
            logs: list[str] = []
            pre_fresh = prepare_output_freshness(out_path)
            try:
                rc = self._worker.render_final(req_cmd, on_log=logs.append)
            except Exception:
                restore_output_mtime(out_path, pre_fresh)
                raise
            if rc != 0:
                restore_output_mtime(out_path, pre_fresh)
                tail = "\n".join(logs[-15:])
                raise RuntimeError(f"{context} failed (exit {rc})" + (f":\n{tail}" if tail else ""))
            verify_rendered_output(out_path, pre_fresh, context)

    def shutdown(self) -> None:
        with self._lock:
            self._worker.stop()


def shutdown_shared_cycles_service() -> None:
    """Stop and clear the process-wide warm Cycles service."""
    global _SHARED_SERVICE
    with _SHARED_LOCK:
        svc = _SHARED_SERVICE
        _SHARED_SERVICE = None
    if svc is not None:
        try:
            svc.shutdown()
        except (OSError, RuntimeError) as exc:
            _LOG.debug("Shared Cycles service shutdown failed: %s", exc)


def get_shared_cycles_service() -> WarmCyclesService:
    """Return the lazily created process-wide :class:`WarmCyclesService` singleton."""
    global _SHARED_SERVICE
    with _SHARED_LOCK:
        if _SHARED_SERVICE is None:
            _SHARED_SERVICE = WarmCyclesService()
            atexit.register(shutdown_shared_cycles_service)
        return _SHARED_SERVICE


def render_resolved_cold_cli(
    resolved: ResolvedScene,
    *,
    out_path: Path | None = None,
    save_blend: Path | None = None,
    blender_exe: str | Path,
    run_subprocess: Callable[..., Any] | None = None,
) -> int:
    """Render *resolved* via one-shot headless Blender subprocess (used by CLI & ``--save-blend``)."""
    from atmos_studio.cli import _subprocess_no_window_kwargs, package_dir, package_root

    runner = run_subprocess or subprocess.run
    scene_script = package_dir() / "scene_builder.py"

    with tempfile.TemporaryDirectory(prefix="atmos_studio_") as tmpdir:
        tmp_path = Path(tmpdir)
        if not resolved.payload_dirty and resolved.source_json_path is not None and resolved.source_json_path.is_file():
            neutral_json = resolved.source_json_path
        else:
            neutral_json = tmp_path / "structure.json"
            neutral_json.write_bytes(resolved.payload_bytes)

        if not resolved.style_dirty and resolved.style_path is not None and resolved.style_path.is_file():
            eff_style_path = resolved.style_path
        else:
            eff_style_path = tmp_path / "cli_style.json"
            eff_style_path.write_text(json.dumps(resolved.style, indent=2), encoding="utf-8")

        if isinstance(resolved.view, dict):
            eff_view_path = tmp_path / "cli_view.json"
            eff_view_path.write_text(json.dumps(resolved.view, indent=2), encoding="utf-8")
            eff_view_arg = str(eff_view_path)
        else:
            eff_view_arg = str(resolved.view)

        blender_args = [
            str(blender_exe),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(scene_script),
            "--",
            "--structure",
            str(neutral_json),
            "--style",
            str(eff_style_path),
            "--view",
            eff_view_arg,
        ]
        out_resolved = out_path.expanduser().resolve() if out_path is not None else None
        if out_resolved is not None:
            blender_args.extend(["--out", str(out_resolved)])
        if save_blend is not None:
            blender_args.extend(["--save-blend", str(save_blend.expanduser().resolve())])
        if resolved.crop_z_str is not None:
            # A negative margin must be glued to the flag or argparse reads it as another option.
            crop_s = resolved.crop_z_str
            blender_args.extend([f"--crop-z={crop_s}"] if crop_s.startswith("-") else ["--crop-z", crop_s])
        blender_args.extend(["--resolution", str(resolved.resolution[0]), str(resolved.resolution[1])])
        blender_args.extend(["--samples", str(resolved.samples)])
        if resolved.bonds is not None:
            blender_args.extend(["--bonds", resolved.bonds])
        if resolved.bond_color is not None:
            blender_args.extend(["--bond-color", resolved.bond_color])
        if resolved.radius_scale != 1.0:
            blender_args.extend(["--radius-scale", str(resolved.radius_scale)])
        if resolved.no_cell:
            blender_args.append("--no-cell")
        if resolved.fit_view:
            blender_args.append("--fit-view")

        env = os.environ.copy()
        root_str = str(package_root())
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{root_str}{os.pathsep}{existing_pp}" if existing_pp else root_str

        caller_checked = os.environ.get("ATMOS_CALLER_CHECKED_FRESHNESS") == "1"
        pre_fresh = (
            prepare_output_freshness(out_resolved)
            if (out_resolved is not None and not caller_checked)
            else None
        )
        try:
            proc = runner(blender_args, env=env, **_subprocess_no_window_kwargs())
        except Exception:
            if out_resolved is not None:
                restore_output_mtime(out_resolved, pre_fresh)
            raise
        if proc.returncode != 0:
            if out_resolved is not None:
                restore_output_mtime(out_resolved, pre_fresh)
            return int(proc.returncode)
        if out_resolved is not None:
            if not caller_checked:
                verify_rendered_output(out_resolved, pre_fresh, "Blender render")
            else:
                if not out_resolved.is_file() or out_resolved.stat().st_size <= 0:
                    raise RuntimeError(f"Blender render exited 0 without creating output file: {out_resolved}")
                caller_shifted_raw = os.environ.get("ATMOS_CALLER_SHIFTED_MTIME_NS")
                if caller_shifted_raw is not None:
                    st_out = out_resolved.stat()
                    cur_ns = int(getattr(st_out, "st_mtime_ns", int(st_out.st_mtime * 1e9)))
                    if cur_ns <= int(caller_shifted_raw):
                        raise RuntimeError(
                            f"Blender render exited 0 without updating pre-existing output file: {out_resolved}"
                        )
            postprocess_rendered_png(out_resolved, resolved)
        return int(proc.returncode)
