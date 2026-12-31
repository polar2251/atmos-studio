"""Background Blender Cycles preview server manager."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

_LOG = logging.getLogger(__name__)

MIN_PREVIEW_SAMPLES = 8
_DEVICE_PROBE_LOCK = threading.Lock()
_DEVICE_PROBE_CACHE: dict[str, list[dict[str, str]]] = {}


def clamp_preview_samples(samples: Any, *, minimum: int = MIN_PREVIEW_SAMPLES) -> int:
    """Enforce the minimum Cycles preview sample floor (``>= 8 spp``)."""
    floor = max(1, int(minimum))
    try:
        return max(floor, int(samples))
    except (TypeError, ValueError):
        return floor


def detect_blender_devices(
    blender_exe: str | Path | None = None,
    *,
    timeout: float = 12.0,
) -> list[dict[str, str]]:
    """Probe Cycles GPU compute devices available to ``blender_exe`` (cached, deterministic).

    Returns a list of ``{"type": <BACKEND>, "name": <DEVICE_NAME>}`` dicts for non-CPU
    devices, or ``[]`` when only CPU rendering is available or Blender cannot be probed.
    """
    exe_str = str(blender_exe).strip() if blender_exe is not None else ""
    if not exe_str:
        try:
            from atmos_studio.cli import find_blender_executable

            exe_str = str(find_blender_executable())
        except (FileNotFoundError, OSError, ImportError) as exc:
            _LOG.debug("Blender executable not found during device probe: %s", exc)
            return []
    exe_path = Path(exe_str).expanduser()
    if not exe_path.is_file():
        return []
    cache_key = str(exe_path.resolve())
    with _DEVICE_PROBE_LOCK:
        cached = _DEVICE_PROBE_CACHE.get(cache_key)
        if cached is not None:
            return [dict(item) for item in cached]

    probe_code = (
        "import json, sys, bpy\n"
        "prefs = bpy.context.preferences.addons['cycles'].preferences\n"
        "prio = ['METAL', 'OPTIX', 'CUDA', 'HIP', 'ONEAPI'] if sys.platform == 'darwin' "
        "else ['OPTIX', 'CUDA', 'METAL', 'HIP', 'ONEAPI']\n"
        "found = []\n"
        "for backend in prio:\n"
        "    try:\n"
        "        prefs.compute_device_type = backend\n"
        "        if hasattr(prefs, 'refresh_devices'):\n"
        "            prefs.refresh_devices()\n"
        "        else:\n"
        "            prefs.get_devices()\n"
        "        devs = [d for d in prefs.devices if getattr(d, 'type', '') == backend]\n"
        "        if devs:\n"
        "            found = [{'type': backend, 'name': str(getattr(d, 'name', backend))} for d in devs]\n"
        "            break\n"
        "    except Exception:\n"
        "        continue\n"
        "print('ATMOS_DEVICES:' + json.dumps(found), flush=True)\n"
    )
    kwargs: dict[str, Any] = {}
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if creationflags:
        kwargs["creationflags"] = creationflags
    found: list[dict[str, str]] = []
    try:
        proc = subprocess.run(
            [str(exe_path), "--background", "--factory-startup", "--python-expr", probe_code],
            capture_output=True,
            text=True,
            timeout=float(timeout),
            check=False,
            **kwargs,
        )
        for line in (proc.stdout or "").splitlines():
            if line.startswith("ATMOS_DEVICES:"):
                raw = json.loads(line[len("ATMOS_DEVICES:") :].strip())
                if isinstance(raw, list):
                    found = [
                        {"type": str(d.get("type", "")), "name": str(d.get("name", ""))}
                        for d in raw
                        if isinstance(d, dict) and str(d.get("type", "")).upper() not in ("", "CPU")
                    ]
                break
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        _LOG.debug("Blender Cycles device probe failed for %s: %s", exe_path, exc)
        found = []

    with _DEVICE_PROBE_LOCK:
        _DEVICE_PROBE_CACHE[cache_key] = [dict(item) for item in found]
    return [dict(item) for item in found]


def has_gpu_cycles_device(blender_exe: str | Path | None = None) -> bool:
    """Return True when Blender reports at least one GPU Cycles compute device."""
    cli_mod = sys.modules.get("atmos_studio.cli")
    cli_fn = getattr(cli_mod, "detect_blender_devices", None) if cli_mod is not None else None
    devices = cli_fn(blender_exe) if callable(cli_fn) else detect_blender_devices(blender_exe)
    if not devices:
        return False
    for dev in devices:
        dev_type = str(dev.get("type", "") if isinstance(dev, dict) else dev).strip().upper()
        if dev_type and dev_type != "CPU":
            return True
    return False


class BlenderPreviewWorker:
    """Coalescing persistent Blender subprocess for fast low-res camera previews."""

    _STRIP_WIRE_KEYS = ("blender_exe", "structure_snapshot", "structure_token", "structure_keep_count")

    def __init__(self, on_done: Any, on_error: Any, on_status: Any = None) -> None:
        self._on_done = on_done
        self._on_error = on_error
        self._on_status = on_status
        self._cond = threading.Condition()
        self._io_lock = threading.Lock()
        self._pending: dict[str, Any] | None = None
        self._written_tokens: dict[str, Any] = {}
        self._in_flight_struct: tuple[str, Any] | None = None
        self._stopped = False
        self._cancel_flag = False
        self._cancel_gen = 0
        self._proc: subprocess.Popen[str] | None = None
        self._starting_proc: subprocess.Popen[str] | None = None
        self._active_blender: str | None = None
        self._thread: threading.Thread | None = None

    def request(self, payload: dict[str, Any]) -> None:
        """Queue the latest preview request, superseding any unstarted prior request."""
        with self._cond:
            if self._stopped:
                return
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, daemon=True)
                self._thread.start()
            new_cmd = dict(payload)
            if str(new_cmd.get("mode", "preview")).lower() != "final" and "samples" in new_cmd:
                new_cmd["samples"] = clamp_preview_samples(new_cmd.get("samples"))
            prev = self._pending
            if (
                prev is not None
                and "structure_snapshot" in prev
                and "structure_snapshot" not in new_cmd
                and prev.get("structure") == new_cmd.get("structure")
            ):
                new_cmd["structure_snapshot"] = prev["structure_snapshot"]
                if "structure_token" in prev:
                    new_cmd["structure_token"] = prev["structure_token"]
                if "structure_keep_count" in prev:
                    new_cmd["structure_keep_count"] = prev["structure_keep_count"]
            self._pending = new_cmd
            self._cond.notify_all()

    def has_structure_token(self, struct_path: str, token: Any) -> bool:
        """Return True iff ``struct_path`` with ``token`` is written on disk, queued, or in-flight."""
        if token is None or not struct_path:
            return False
        key = str(Path(struct_path))
        with self._cond:
            if self._written_tokens.get(key) == token and Path(key).is_file():
                return True
            pending = self._pending
            if (
                pending is not None
                and pending.get("structure") is not None
                and str(Path(str(pending.get("structure")))) == key
                and pending.get("structure_token") == token
                and "structure_snapshot" in pending
            ):
                return True
            if self._in_flight_struct == (key, token):
                return True
            return False

    @staticmethod
    def _cleanup_popen(proc: subprocess.Popen[str]) -> None:
        """Terminate ``proc`` if still alive, reap it, and close all stdio pipes cleanly."""
        if getattr(proc, "stdin", None) is not None:
            try:
                proc.stdin.close()  # type: ignore[union-attr]
            except OSError as exc:
                _LOG.debug("Failed to close preview stdin pipe: %s", exc)
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=1.5)
        except (OSError, subprocess.SubprocessError) as exc:
            _LOG.debug("Failed to reap preview process: %s", exc)
        for pipe in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError as exc:
                    _LOG.debug("Failed to close preview stdio pipe: %s", exc)

    def _close_proc(self) -> None:
        with self._cond:
            proc = self._proc
            self._proc = None
            starting = self._starting_proc
            self._starting_proc = None
            self._active_blender = None
        if starting is not None and starting is not proc:
            self._cleanup_popen(starting)
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"action": "quit"}) + "\n")
                proc.stdin.flush()
                proc.stdin.close()
                proc.wait(timeout=1.5)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            _LOG.debug("Graceful quit of preview process failed: %s", exc)
        finally:
            self._cleanup_popen(proc)

    def _ensure_proc(self, blender_exe: str) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None and self._active_blender == blender_exe:
            return self._proc
        self._close_proc()
        with self._cond:
            start_gen = self._cancel_gen
        from atmos_studio.cli import package_dir

        pkg_dir = package_dir()
        scene_script = pkg_dir / "scene_builder.py"
        env = os.environ.copy()
        pkg_parent = str(pkg_dir.parent)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else pkg_parent
        kwargs: dict[str, Any] = {}
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if creationflags:
            kwargs["creationflags"] = creationflags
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
            **kwargs,
        )
        with self._cond:
            if self._stopped or self._cancel_gen != start_gen:
                self._cleanup_popen(proc)
                raise RuntimeError("Blender preview server cancelled before startup.")
            self._starting_proc = proc
        assert proc.stdout is not None
        ready = False
        try:
            for line in proc.stdout:
                if self._stopped or self._cancel_gen != start_gen:
                    break
                if line.strip() == "PREVIEW_READY":
                    ready = True
                    break
            if ready:
                with self._cond:
                    if self._stopped or self._cancel_gen != start_gen:
                        ready = False
                    else:
                        self._proc = proc
                        self._active_blender = blender_exe
                        self._starting_proc = None
            if not ready:
                self._cleanup_popen(proc)
                raise RuntimeError("Blender preview server exited before becoming ready.")
        finally:
            with self._cond:
                if self._starting_proc is proc:
                    self._starting_proc = None
        return proc

    def _prepare_structure_file(self, cmd: dict[str, Any]) -> None:
        snap = cmd.get("structure_snapshot")
        struct_raw = cmd.get("structure")
        if snap is None or not struct_raw:
            return
        struct_path = Path(str(struct_raw))
        key = str(struct_path)
        token = cmd.get("structure_token")
        with self._cond:
            if token is not None and self._written_tokens.get(key) == token and struct_path.is_file():
                return
            self._in_flight_struct = (key, token)
        try:
            struct_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = struct_path.with_name(f".tmp_{struct_path.name}.{os.getpid()}.{threading.get_ident()}")
            try:
                payload_txt = json.dumps(snap, separators=(",", ":"))
                tmp_path.write_text(payload_txt, encoding="utf-8")
                os.replace(tmp_path, struct_path)
            except Exception:
                with self._cond:
                    self._written_tokens.pop(key, None)
                raise
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
            with self._cond:
                if token is not None:
                    self._written_tokens[key] = token
        finally:
            with self._cond:
                if self._in_flight_struct == (key, token):
                    self._in_flight_struct = None
        keep_count = max(1, int(cmd.get("structure_keep_count", 4)))
        old_structs = sorted(
            (p for p in struct_path.parent.glob("preview_structure_v*.json") if p != struct_path),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in old_structs[max(0, keep_count - 1) :]:
            try:
                stale.unlink()
            except OSError:
                pass

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._stopped and self._pending is None:
                    self._cond.wait()
                if self._stopped:
                    break
                cmd = self._pending
                self._pending = None
                in_flight_key = (
                    (str(Path(str(cmd["structure"]))), cmd.get("structure_token"))
                    if (cmd is not None and "structure_snapshot" in cmd and cmd.get("structure"))
                    else None
                )
                if in_flight_key is not None:
                    self._in_flight_struct = in_flight_key
            assert cmd is not None
            seq = int(cmd.get("seq", -1))
            try:
                try:
                    seq = int(cmd["seq"])
                    self._prepare_structure_file(cmd)
                finally:
                    if in_flight_key is not None:
                        with self._cond:
                            if self._in_flight_struct == in_flight_key:
                                self._in_flight_struct = None
                with self._cond:
                    if self._stopped:
                        break
                    if self._pending is not None:
                        continue
                if self._on_status is not None:
                    self._on_status(seq, "Rendering Blender preview...")
                with self._io_lock:
                    proc = self._ensure_proc(str(cmd["blender_exe"]))
                    assert proc.stdin is not None and proc.stdout is not None
                    wire_cmd = {k: v for k, v in cmd.items() if k not in self._STRIP_WIRE_KEYS}
                    proc.stdin.write(json.dumps(wire_cmd) + "\n")
                    proc.stdin.flush()

                    finished = False
                    for raw_line in proc.stdout:
                        line = raw_line.strip()
                        if line.startswith("PREVIEW_DONE "):
                            parts = line.split(" ", 2)
                            try:
                                done_seq = int(parts[1])
                            except (IndexError, ValueError):
                                continue
                            if done_seq != seq:
                                _LOG.debug("Discarding stale preview PREVIEW_DONE seq=%s (expected %s)", done_seq, seq)
                                continue
                            out_path = Path(parts[2]) if len(parts) > 2 else Path()
                            self._on_done(done_seq, out_path)
                            finished = True
                            break
                        if line.startswith("PREVIEW_ERR "):
                            parts = line.split(" ", 2)
                            try:
                                err_seq = int(parts[1])
                            except (IndexError, ValueError):
                                continue
                            if err_seq != seq:
                                _LOG.debug("Discarding stale preview PREVIEW_ERR seq=%s (expected %s)", err_seq, seq)
                                continue
                            msg = parts[2] if len(parts) > 2 else "Unknown error"
                            self._on_error(err_seq, msg)
                            finished = True
                            break
                    if not finished:
                        self._close_proc()
                        self._on_error(seq, "Blender preview server terminated unexpectedly.")
            except Exception as exc:  # noqa: BLE001  # background worker thread boundary
                self._close_proc()
                self._on_error(seq, str(exc))
        self._close_proc()

    def render_final(self, payload: dict[str, Any], on_log: Any = None) -> int:
        """Render a full-quality image through the warm persistent Blender process (returns 0 on success)."""
        with self._cond:
            if self._stopped:
                return 1
            self._pending = None
            self._cancel_flag = False
        seq = int(payload.get("seq", -1))
        try:
            with self._io_lock:
                if self._stopped or self._cancel_flag:
                    return 1
                proc = self._ensure_proc(str(payload["blender_exe"]))
                assert proc.stdin is not None and proc.stdout is not None
                wire_cmd = {k: v for k, v in payload.items() if k not in self._STRIP_WIRE_KEYS}
                wire_cmd["action"] = "render"
                wire_cmd["mode"] = "final"
                wire_cmd["seq"] = seq
                wire_cmd["scene_key"] = str(payload.get("scene_key") or "final")
                wire_cmd["geom_key"] = str(payload.get("geom_key") or wire_cmd["scene_key"])
                proc.stdin.write(json.dumps(wire_cmd) + "\n")
                proc.stdin.flush()

                for raw_line in proc.stdout:
                    if self._cancel_flag or self._stopped:
                        self._close_proc()
                        return 1
                    line = raw_line.strip()
                    if line.startswith("PREVIEW_DONE "):
                        parts = line.split(" ", 2)
                        try:
                            done_seq = int(parts[1])
                        except (IndexError, ValueError):
                            continue
                        if done_seq != seq:
                            _LOG.debug("Discarding stale final PREVIEW_DONE seq=%s (expected %s)", done_seq, seq)
                            continue
                        return 0
                    if line.startswith("PREVIEW_ERR "):
                        parts = line.split(" ", 2)
                        try:
                            err_seq = int(parts[1])
                        except (IndexError, ValueError):
                            continue
                        if err_seq != seq:
                            _LOG.debug("Discarding stale final PREVIEW_ERR seq=%s (expected %s)", err_seq, seq)
                            continue
                        msg = parts[2] if len(parts) > 2 else "Unknown error"
                        if on_log is not None:
                            on_log(f"Render error: {msg}")
                        return 1
                    if on_log is not None and line:
                        on_log(raw_line.rstrip())
                self._close_proc()
                return 1
        except Exception as exc:  # noqa: BLE001  # warm render worker boundary
            self._close_proc()
            if on_log is not None:
                on_log(f"Warm render error: {exc}")
            return 1

    def cancel_active(self) -> None:
        """Abort any active warm render immediately and drop queued preview requests."""
        with self._cond:
            self._cancel_flag = True
            self._cancel_gen += 1
            self._pending = None
            self._cond.notify_all()
        self._close_proc()

    def stop(self) -> None:
        """Terminate the background Blender preview subprocess cleanly."""
        with self._cond:
            self._stopped = True
            self._cancel_flag = True
            self._pending = None
            self._cond.notify_all()
        self._close_proc()
