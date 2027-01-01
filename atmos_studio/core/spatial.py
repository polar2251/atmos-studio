"""Pure-core spatial UX helpers (Qt/OpenGL/PIL-free) for ATMOS Studio.

Provides:
- Compact ~30-token ``@sel`` selection anchors for inline ``Ctrl+K`` commands
- Compact ~40-token reverse spatial feedback unified into ``~/.atmos/bridge/<doc_id>.json``
- Real-time ``MCP Live`` steering control, GUI heartbeat, and Split Compare approval handshake
- Per-document bridge state (``~/.atmos/bridge/<doc_id>.json``, ``atmos.bridge.v2``)
- Three schema-v1.0-valid visual variant presets (A: Studio, B: Publication, C: Spotlight)
- Scene diff atom-index detector for 3D Ghost Diff overlays
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import copy
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any, Sequence

import numpy as np

from atmos_studio.core.diagnostics import classify_system
from atmos_studio.core.adsorbates import detect_adsorbate_indices
from atmos_studio.core.measurements import auto_detect_adsorbate_indices, compute_selection_measurement
from atmos_studio.core.patch import atomic_write_json
from atmos_studio.core.schema import SCHEMA_VERSION, validate_style_dict
from atmos_studio.elements import ALKALI_ALKALINE_METALS, COVALENT_RADII, METAL_ELEMENTS


_BRIDGE_SYSTEM_FILES: frozenset[str] = frozenset(
    {"control.json", "approval.json", "gui_alive.json", "gui_cmd.json", "gui_cmd_ack.json", "gui_launch.lock"}
)
_GUI_CMD_ACTIONS: frozenset[str] = frozenset({"open", "focus", "close"})
_ATMOS_DIRECT_IMAGE_NAMES: frozenset[str] = frozenset({"atmosstudio.exe", "atmos-gui.exe", "atmos.exe"})
_ATMOS_PYTHON_IMAGE_NAMES: frozenset[str] = frozenset({"python.exe", "pythonw.exe"})


def _atom_label_simple(idx: int, sym: str, site_labels: Sequence[str] | None = None) -> str:
    if site_labels is not None and 0 <= idx < len(site_labels) and str(site_labels[idx]).strip():
        return str(site_labels[idx]).strip()
    return f"{sym}{idx + 1}"


def _format_compact_measurement(meas: Any) -> str:
    txt = str(meas or "").strip()
    if not txt:
        return ""
    # Normalize unicode symbols to compact ASCII for token-efficient agent directives
    txt = txt.replace("–", "-").replace("−", "-").replace(" Å", "A").replace("Å", "A").replace("°", "deg")
    txt = txt.replace(" = ", "=").replace("  ", " ")
    # Keep first clause if multi-part
    if " · " in txt:
        txt = txt.split(" · ", 1)[0].strip()
    return txt


def build_selection_anchor(
    neutral: dict[str, Any] | None,
    selected_indices: Sequence[int],
    *,
    source_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a compact (~30-token) ``@sel`` anchor dictionary for selected atoms."""
    if not isinstance(neutral, dict) or not selected_indices:
        return {
            "count": 0,
            "indices": [],
            "labels": [],
            "elements": {},
            "centroid": None,
            "z_range": None,
            "measurement": "",
            "pill_text": "",
            "prompt_snippet": "",
        }

    syms = [str(s) for s in neutral.get("symbols", [])]
    raw_pos = neutral.get("positions", [])
    n = min(len(syms), len(raw_pos))
    site_labels = neutral.get("site_labels")
    sl_seq = site_labels if isinstance(site_labels, list) and len(site_labels) == len(syms) else None

    valid: list[int] = []
    seen: set[int] = set()
    for raw_i in selected_indices:
        iv = int(raw_i)
        if 0 <= iv < n and iv not in seen:
            seen.add(iv)
            valid.append(iv)

    if not valid:
        return {
            "count": 0,
            "indices": [],
            "labels": [],
            "elements": {},
            "centroid": None,
            "z_range": None,
            "measurement": "",
            "pill_text": "",
            "prompt_snippet": "",
        }

    pos_arr = np.asarray([raw_pos[i] for i in valid], dtype=np.float64)
    centroid = [round(float(v), 2) for v in np.mean(pos_arr, axis=0)]
    z_range = [round(float(np.min(pos_arr[:, 2])), 2), round(float(np.max(pos_arr[:, 2])), 2)]
    labels = [_atom_label_simple(i, syms[i], sl_seq) for i in valid]
    elem_counts = dict(Counter(syms[i] for i in valid))

    meas_str = ""
    if 2 <= len(valid) <= 4:
        try:
            all_pos = np.asarray(raw_pos, dtype=np.float64)
            cell = neutral.get("cell") if bool(neutral.get("has_cell", False)) else None
            pbc = neutral.get("pbc") if cell is not None else None
            meas = compute_selection_measurement(syms, all_pos, valid, cell_vecs=cell, pbc=pbc)
            meas_str = _format_compact_measurement(meas)
        except (ValueError, TypeError):
            meas_str = ""

    # Short UI pill text
    if len(valid) <= 3:
        lbl_part = ",".join(labels)
    else:
        lbl_part = f"{','.join(labels[:2])}+{len(valid) - 2}"
    if meas_str:
        pill_text = f"@sel · {lbl_part} ({meas_str})"
    elif len(valid) == 1:
        pill_text = f"@sel · {labels[0]} (z={centroid[2]:.2f} Å)"
    else:
        pill_text = f"@sel · {len(valid)} atoms ({lbl_part})"

    # Compact ~30-token prompt snippet
    idx_disp = ",".join(str(i) for i in valid[:8]) + (f",+{len(valid) - 8}" if len(valid) > 8 else "")
    lbl_disp = ",".join(labels[:6]) + (f",+{len(labels) - 6}" if len(labels) > 6 else "")
    parts = [f"idx={idx_disp}", f"labels={lbl_disp}"]
    if meas_str:
        parts.append(meas_str)
    else:
        parts.append(f"z={centroid[2]:.2f}A")
    parts.append(f"ctr=({centroid[0]:.2f},{centroid[1]:.2f},{centroid[2]:.2f})")
    if source_path:
        parts.append(f"file={Path(str(source_path)).name}")
    prompt_snippet = f"@sel[{' '.join(parts)}]"

    return {
        "count": len(valid),
        "indices": valid,
        "labels": labels[:12],
        "elements": elem_counts,
        "centroid": centroid,
        "z_range": z_range,
        "measurement": meas_str,
        "pill_text": pill_text,
        "prompt_snippet": prompt_snippet,
    }


def build_spatial_feedback(
    neutral: dict[str, Any] | None,
    selected_indices: Sequence[int],
    *,
    source_path: str | Path | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Build a ~40-token structured reverse spatial feedback payload (GUI -> external agent)."""
    anchor = build_selection_anchor(neutral, selected_indices, source_path=source_path)
    src_p = Path(str(source_path)).expanduser().resolve() if source_path else None
    fname = src_p.name if src_p is not None else ""

    if anchor["count"] == 0:
        directive = ""
    else:
        n_sel = int(anchor["count"])
        if n_sel <= 3:
            lbl_str = ",".join(anchor["labels"][:3])
        else:
            lbl_str = f"{n_sel} atoms: {','.join(anchor['labels'][:2])}+{n_sel - 2}"
        if anchor["measurement"]:
            directive = f"@sel({lbl_str} · {anchor['measurement']})"
        else:
            directive = f"@sel({lbl_str})"
        if note.strip():
            directive = f"{directive} {note.strip()[:80]}"

    return {
        "schema_version": SCHEMA_VERSION,
        "ts": round(float(time.time()), 3),
        "file": fname,
        "path": str(src_p) if src_p is not None else None,
        "count": anchor["count"],
        "indices": anchor["indices"],
        "labels": anchor["labels"],
        "centroid": anchor["centroid"],
        "measurement": anchor["measurement"],
        "directive": directive.strip(),
    }


# ---- Per-document bridge (v2): ~/.atmos/bridge/<doc_id>.json ----

BRIDGE_SCHEMA_VERSION = "atmos.bridge.v2"
_PROJECT_SUFFIX = ".atmos.json"


def bridge_dir() -> Path:
    """Directory holding one GUI -> agent bridge file per open document."""
    return Path.home() / ".atmos" / "bridge"


def _normalized_path_text(path: str | Path) -> str:
    return os.path.normcase(str(Path(path).expanduser().resolve()))


def doc_id_for_path(path: str | Path) -> str:
    """Stable, filesystem-safe document id: sanitized stem + 8 hex digits of the absolute path hash.

    ``C:/runs/01_Pt111.atmos.json`` -> ``01_pt111_1a2b3c4d``.
    """
    p = Path(path).expanduser()
    name = p.name
    stem = name[: -len(_PROJECT_SUFFIX)] if name.lower().endswith(_PROJECT_SUFFIX) else Path(name).stem
    slug = re.sub(r"[^a-z0-9_-]+", "_", stem.lower()).strip("_-")[:48] or "structure"
    digest = hashlib.sha256(_normalized_path_text(p).encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def bridge_file_path(doc_id: str, *, root: Path | None = None) -> Path:
    """``~/.atmos/bridge/<doc_id>.json`` (``doc_id`` must come from :func:`doc_id_for_path`)."""
    if not re.fullmatch(r"[a-z0-9_-]{1,64}", str(doc_id)):
        raise ValueError(f"Invalid bridge doc_id {doc_id!r}")
    return (Path(root) if root is not None else bridge_dir()) / f"{doc_id}.json"


def write_bridge_v2_state(
    *,
    source_path: str | Path,
    manifest_path: str | Path | None = None,
    sha256: str | None = None,
    fingerprint: dict[str, Any] | None = None,
    frame_index: int = 0,
    selected_indices: Sequence[int] = (),
    selected_uids: Sequence[Any] = (),
    probes: Sequence[dict[str, Any]] = (),
    pipeline_len: int = 0,
    measurement: str = "",
    directive: str = "",
    root: Path | None = None,
) -> Path:
    """Atomically publish the GUI state of one document for agents (CLI / MCP) to read.

    The document is identified by its project manifest when one is open, else by its source file.
    """
    src = Path(source_path).expanduser().resolve()
    manifest = Path(manifest_path).expanduser().resolve() if manifest_path else None
    doc_id = doc_id_for_path(manifest if manifest is not None else src)
    payload: dict[str, Any] = {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "doc_id": doc_id,
        "manifest_path": str(manifest) if manifest is not None else None,
        "source_path": str(src),
        "sha256": sha256,
        "fingerprint": dict(fingerprint) if fingerprint else None,
        "frame_index": int(frame_index),
        "selected_indices": [int(i) for i in selected_indices],
        "selected_uids": [[int(u), [int(s) for s in shift]] for u, shift in selected_uids],
        "probes": [dict(p) for p in probes],
        "pipeline_len": int(pipeline_len),
        "measurement": str(measurement or ""),
        "directive": str(directive or ""),
        "updated_at": time.time(),
    }
    target = bridge_file_path(doc_id, root=root)
    atomic_write_json(target, payload)
    return target


def _read_bridge_file(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("schema_version") != BRIDGE_SCHEMA_VERSION:
        return None
    return data


def load_bridge_v2_state(
    target_path: str | Path,
    *,
    expected_fingerprint: dict[str, Any] | None = None,
    expected_sha256: str | None = None,
    expected_sha256_fn: Callable[[], str | None] | None = None,
    root: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Bridge state for ``target_path`` (a project manifest or a source file) as ``(state, error)``.

    Looks up ``<doc_id>.json`` for the path itself, then any bridge file whose ``manifest_path`` or
    ``source_path`` is that path (newest first). Returns ``(None, None)`` when no bridge file exists;
    ``(None, message)`` when one exists but was written for a different structure (fingerprint or
    SHA-256 mismatch), so callers never silently use another structure's selection.
    ``expected_sha256_fn`` is evaluated lazily only when a matching bridge file exists and carries
    a non-empty ``sha256`` field, avoiding unnecessary hashing of large files when no bridge exists.
    """
    want = _normalized_path_text(target_path)
    base = Path(root) if root is not None else bridge_dir()
    candidates: list[dict[str, Any]] = []
    direct = _read_bridge_file(bridge_file_path(doc_id_for_path(target_path), root=root))
    if direct is not None:
        candidates.append(direct)
    elif base.is_dir():
        for fp in base.glob("*.json"):
            if fp.name in _BRIDGE_SYSTEM_FILES or fp.name.startswith("pending_"):
                continue
            data = _read_bridge_file(fp)
            if data is None:
                continue
            paths = [data.get("manifest_path"), data.get("source_path")]
            if any(p and _normalized_path_text(p) == want for p in paths):
                candidates.append(data)
        candidates.sort(key=lambda d: float(d.get("updated_at") or 0.0), reverse=True)
    if not candidates:
        return None, None
    state = candidates[0]
    if expected_fingerprint:
        have = state.get("fingerprint")
        if have and dict(have) != dict(expected_fingerprint):
            return None, (
                f"Bridge state {state.get('doc_id')} is for a different structure: expected "
                f"{expected_fingerprint.get('n_atoms')} atoms {expected_fingerprint.get('formula')}, bridge has "
                f"{have.get('n_atoms')} atoms {have.get('formula')}"
            )
    if state.get("sha256"):
        eff_sha = expected_sha256
        if eff_sha is None and expected_sha256_fn is not None:
            eff_sha = expected_sha256_fn()
        if eff_sha and str(state["sha256"]).lower() != str(eff_sha).lower():
            return None, (
                f"Bridge state {state.get('doc_id')} was written for another version of the source file "
                f"(SHA-256 {str(state['sha256'])[:12]}... != {str(eff_sha)[:12]}...)"
            )
    return state, None


# ---- MCP Live real-time control, heartbeat & approval handshake ----


def gui_heartbeat_path(*, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else bridge_dir()) / "gui_alive.json"


def bridge_control_path(*, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else bridge_dir()) / "control.json"


def bridge_approval_path(*, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else bridge_dir()) / "approval.json"


def bridge_gui_cmd_path(*, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else bridge_dir()) / "gui_cmd.json"


def bridge_gui_cmd_ack_path(*, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else bridge_dir()) / "gui_cmd_ack.json"


def bridge_gui_launch_lock_path(*, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else bridge_dir()) / "gui_launch.lock"


def acquire_gui_launch_lock(*, stale_s: float = 15.0, root: Path | None = None) -> Path | None:
    """Atomically claim ``gui_launch.lock`` to serialize concurrent cold GUI launches.

    Returns the lock path when acquired, or ``None`` if another live launcher holds it.
    """
    lock_p = bridge_gui_launch_lock_path(root=root)
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    stale_lim = max(1.0, float(stale_s)) if math.isfinite(float(stale_s)) else 15.0
    for _attempt in range(2):
        try:
            fd = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                payload = json.dumps({"pid": int(os.getpid()), "ts": float(time.time())})
                os.write(fd, payload.encode("utf-8"))
            finally:
                os.close(fd)
            return lock_p
        except FileExistsError:
            try:
                raw = json.loads(lock_p.read_text(encoding="utf-8"))
                owner_pid = int(raw.get("pid") or -1) if isinstance(raw, dict) else -1
                ts = float(raw.get("ts") or 0.0) if isinstance(raw, dict) else 0.0
            except (OSError, ValueError, TypeError):
                owner_pid = -1
                ts = 0.0
            age = (time.time() - ts) if math.isfinite(ts) else float("inf")
            if age > stale_lim or age < -60.0 or not _pid_is_alive(owner_pid):
                try:
                    lock_p.unlink(missing_ok=True)
                except OSError:
                    return None
                continue
            return None
        except OSError:
            return None
    return None


def release_gui_launch_lock(lock_path: Path | None) -> None:
    """Release ``gui_launch.lock`` if owned by the current process."""
    if lock_path is None or not lock_path.is_file():
        return
    try:
        raw = json.loads(lock_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and int(raw.get("pid", -1)) != int(os.getpid()):
            return
    except (OSError, ValueError, TypeError):
        pass
    try:
        lock_path.unlink(missing_ok=True)
    except OSError:
        pass


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform.startswith("win"):
        try:
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_proc = kernel32.OpenProcess
            open_proc.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            open_proc.restype = wintypes.HANDLE
            get_exit = kernel32.GetExitCodeProcess
            get_exit.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            get_exit.restype = wintypes.BOOL
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [wintypes.HANDLE]
            close_handle.restype = wintypes.BOOL

            handle = open_proc(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = wintypes.DWORD(0)
                if get_exit(handle, ctypes.byref(exit_code)):
                    return int(exit_code.value) == STILL_ACTIVE
                return True
            finally:
                close_handle(handle)
        except (AttributeError, OSError):
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _pid_create_time(pid: int) -> str | None:
    """Return an OS process-creation token for *pid* to defeat PID reuse, or ``None`` if unavailable."""
    if pid <= 0:
        return None
    if sys.platform.startswith("win"):
        try:
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_proc = kernel32.OpenProcess
            open_proc.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            open_proc.restype = wintypes.HANDLE
            get_times = kernel32.GetProcessTimes
            get_times.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
                ctypes.POINTER(wintypes.FILETIME),
            ]
            get_times.restype = wintypes.BOOL
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [wintypes.HANDLE]
            close_handle.restype = wintypes.BOOL

            handle = open_proc(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return None
            try:
                ct, et, kt, ut = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
                if not get_times(handle, ctypes.byref(ct), ctypes.byref(et), ctypes.byref(kt), ctypes.byref(ut)):
                    return None
                val = (int(ct.dwHighDateTime) << 32) | int(ct.dwLowDateTime)
                return str(val) if val > 0 else None
            finally:
                close_handle(handle)
        except (AttributeError, OSError):
            return None
    if sys.platform.startswith("linux"):
        try:
            stat_txt = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8", errors="replace")
            rp = stat_txt.rfind(")")
            if rp < 0:
                return None
            fields = stat_txt[rp + 2 :].split()
            # Field 22 (1-based) is starttime -> index 19 after field 2 (comm)
            return fields[19] if len(fields) > 19 else None
        except OSError:
            return None
    try:
        res = subprocess.run(
            ["ps", "-p", str(int(pid)), "-o", "lstart="],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2.0,
            check=False,
        )
        tok = " ".join(res.stdout.strip().split())
        return tok or None
    except (OSError, subprocess.SubprocessError):
        return None


def _cmdline_is_atmos_gui(cmd_txt: str) -> bool:
    low = str(cmd_txt or "").lower()
    return ("atmos_studio" in low) or ("atmos-gui" in low) or ("atmosstudio" in low)


def _pid_looks_like_atmos_gui(pid: int, *, expected_start_token: str | None = None) -> bool:
    """Verify *pid* is the expected ATMOS Studio GUI process (checking start token & image/cmdline)."""
    if pid <= 0 or pid == os.getpid() or not _pid_is_alive(pid):
        return False
    exp_tok = str(expected_start_token).strip() if expected_start_token else ""
    if exp_tok:
        actual_tok = _pid_create_time(pid)
        if not actual_tok or actual_tok != exp_tok:
            return False
    if sys.platform.startswith("win"):
        try:
            from ctypes import wintypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_proc = kernel32.OpenProcess
            open_proc.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            open_proc.restype = wintypes.HANDLE
            query_name = kernel32.QueryFullProcessImageNameW
            query_name.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
            query_name.restype = wintypes.BOOL
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [wintypes.HANDLE]
            close_handle.restype = wintypes.BOOL

            handle = open_proc(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                buf_len = wintypes.DWORD(1024)
                buf = ctypes.create_unicode_buffer(1024)
                if not query_name(handle, 0, buf, ctypes.byref(buf_len)):
                    return False
                img_name = Path(buf.value).name.lower()
                if img_name in _ATMOS_DIRECT_IMAGE_NAMES:
                    return True
                # Generic python.exe / pythonw.exe requires a verified heartbeat creation-time token
                return img_name in _ATMOS_PYTHON_IMAGE_NAMES and bool(exp_tok)
            finally:
                close_handle(handle)
        except (AttributeError, OSError):
            return False
    if sys.platform.startswith("linux"):
        try:
            raw = Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", errors="replace")
            return _cmdline_is_atmos_gui(raw)
        except OSError:
            return False
    try:
        res = subprocess.run(
            ["ps", "-p", str(int(pid)), "-o", "command="],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2.0,
            check=False,
        )
        return _cmdline_is_atmos_gui(res.stdout)
    except (OSError, subprocess.SubprocessError):
        return False


def _terminate_pid(pid: int) -> bool:
    """Terminate *pid* safely (never terminates current process); returns True if signal/termination succeeded."""
    if pid <= 0 or pid == os.getpid():
        return False
    if sys.platform.startswith("win"):
        try:
            from ctypes import wintypes

            PROCESS_TERMINATE = 0x0001
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            open_proc = kernel32.OpenProcess
            open_proc.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            open_proc.restype = wintypes.HANDLE
            term_proc = kernel32.TerminateProcess
            term_proc.argtypes = [wintypes.HANDLE, wintypes.UINT]
            term_proc.restype = wintypes.BOOL
            close_handle = kernel32.CloseHandle
            close_handle.argtypes = [wintypes.HANDLE]
            close_handle.restype = wintypes.BOOL

            handle = open_proc(PROCESS_TERMINATE, False, int(pid))
            if not handle:
                return not _pid_is_alive(pid)
            try:
                return bool(term_proc(handle, 1))
            finally:
                close_handle(handle)
        except (AttributeError, OSError):
            return False
    try:
        os.kill(int(pid), signal.SIGTERM)
        return True
    except ProcessLookupError:
        return True
    except OSError:
        return False


def write_gui_heartbeat(
    *,
    pid: int | None = None,
    active_path: str | Path | None = None,
    launched_by: str | None = None,
    open_documents: Sequence[str] | None = None,
    dirty_documents: Sequence[str] | None = None,
    pid_start_token: str | None = None,
    root: Path | None = None,
) -> Path:
    """Atomically refresh the GUI liveness heartbeat for MCP detection and status inspection."""
    target = gui_heartbeat_path(root=root)
    if launched_by is None:
        env_origin = os.environ.get("ATMOS_LAUNCHED_BY", "").strip().lower()
        origin = "mcp" if env_origin == "mcp" else "user"
    else:
        origin = str(launched_by).strip().lower() or "user"
    eff_pid = int(os.getpid() if pid is None else pid)
    start_tok = pid_start_token if pid_start_token is not None else _pid_create_time(eff_pid)
    open_list = [str(x) for x in (open_documents or ()) if str(x).strip()]
    dirty_list = [str(x) for x in (dirty_documents or ()) if str(x).strip()]
    payload = {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "pid": eff_pid,
        "pid_start_token": start_tok,
        "active_path": str(Path(active_path).expanduser().resolve()) if active_path else None,
        "launched_by": origin,
        "open_documents": open_list,
        "dirty_documents": dirty_list,
        "has_unsaved_changes": bool(dirty_list),
        "ts": float(time.time()),
    }
    atomic_write_json(target, payload)
    return target


def read_gui_heartbeat(*, max_age_s: float = 15.0, root: Path | None = None) -> dict[str, Any] | None:
    """Return the active GUI heartbeat dict when recent and its PID is running; otherwise ``None``."""
    target = gui_heartbeat_path(root=root)
    if not target.is_file():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return None
        ts = float(data.get("ts") or 0.0)
        pid = int(data.get("pid") or -1)
        max_age = float(max_age_s)
    except (OSError, ValueError, TypeError):
        return None
    if not math.isfinite(ts) or not math.isfinite(max_age) or ts <= 0.0:
        return None
    age = time.time() - ts
    if age > max_age or age < -60.0:
        return None
    if not _pid_is_alive(pid):
        return None
    raw_open = data.get("open_documents")
    raw_dirty = data.get("dirty_documents")
    open_docs = [str(x) for x in raw_open if str(x).strip()] if isinstance(raw_open, list) else []
    dirty_docs = [str(x) for x in raw_dirty if str(x).strip()] if isinstance(raw_dirty, list) else []
    tok_raw = data.get("pid_start_token")
    return {
        "schema_version": str(data.get("schema_version") or BRIDGE_SCHEMA_VERSION),
        "pid": pid,
        "pid_start_token": str(tok_raw).strip() if tok_raw else None,
        "active_path": data.get("active_path"),
        "launched_by": str(data.get("launched_by") or "user"),
        "open_documents": open_docs,
        "dirty_documents": dirty_docs,
        "has_unsaved_changes": bool(data.get("has_unsaved_changes", bool(dirty_docs))),
        "ts": ts,
    }


def clear_gui_heartbeat(*, pid: int | None = None, root: Path | None = None) -> None:
    """Remove ``gui_alive.json`` on clean GUI shutdown (only if owned by *pid* when given)."""
    target = gui_heartbeat_path(root=root)
    if not target.is_file():
        return
    if pid is not None:
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or int(data.get("pid", -1)) != int(pid):
                return
        except (OSError, ValueError, TypeError):
            return
    try:
        target.unlink(missing_ok=True)
    except OSError:
        pass


def is_gui_alive(*, max_age_s: float = 15.0, root: Path | None = None) -> bool:
    """True only when a live ATMOS Desktop GUI heartbeat is recent and its PID is running."""
    return read_gui_heartbeat(max_age_s=max_age_s, root=root) is not None


def write_gui_command(
    req_id: str,
    action: str,
    *,
    path: str | Path | None = None,
    style: str | None = None,
    view: str | None = None,
    force: bool = False,
    target_pid: int | None = None,
    root: Path | None = None,
) -> Path:
    """Atomically publish a GUI lifecycle command (``open``, ``focus``, or ``close``) to ``gui_cmd.json``."""
    act = str(action or "").strip().lower()
    if act not in _GUI_CMD_ACTIONS:
        raise ValueError(f"Unsupported GUI command action {action!r}; expected one of {sorted(_GUI_CMD_ACTIONS)}.")
    target = bridge_gui_cmd_path(root=root)
    payload = {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "req_id": str(req_id),
        "action": act,
        "path": str(Path(path).expanduser().resolve()) if path else None,
        "style": str(style).strip() if style and str(style).strip() else None,
        "view": str(view).strip() if view and str(view).strip() else None,
        "force": bool(force),
        "target_pid": int(target_pid) if target_pid is not None else None,
        "ts": float(time.time()),
    }
    atomic_write_json(target, payload)
    return target


def read_gui_command(*, root: Path | None = None) -> dict[str, Any] | None:
    """Read pending ``gui_cmd.json`` if present and valid."""
    target = bridge_gui_cmd_path(root=root)
    if not target.is_file():
        return None
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError):
        return None


def clear_gui_command(*, req_id: str | None = None, root: Path | None = None) -> None:
    """Remove ``gui_cmd.json`` once handled (optionally scoped to *req_id*)."""
    target = bridge_gui_cmd_path(root=root)
    if not target.is_file():
        return
    if req_id is not None:
        cur = read_gui_command(root=root)
        if isinstance(cur, dict) and str(cur.get("req_id") or "") != str(req_id):
            return
    try:
        target.unlink(missing_ok=True)
    except OSError:
        pass


def write_gui_command_ack(
    req_id: str,
    *,
    status: str,
    pid: int | None = None,
    message: str = "",
    active_path: str | Path | None = None,
    dirty_documents: Sequence[str] = (),
    root: Path | None = None,
) -> Path:
    """Atomically write GUI command acknowledgement to ``gui_cmd_ack.json``."""
    target = bridge_gui_cmd_ack_path(root=root)
    payload = {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "req_id": str(req_id),
        "status": str(status or "ok"),
        "pid": int(os.getpid() if pid is None else pid),
        "message": str(message or "").strip()[:400],
        "active_path": str(Path(active_path).expanduser().resolve()) if active_path else None,
        "dirty_documents": [str(x) for x in dirty_documents if str(x).strip()],
        "ts": float(time.time()),
    }
    atomic_write_json(target, payload)
    return target


def read_gui_command_ack(*, root: Path | None = None) -> dict[str, Any] | None:
    """Read latest ``gui_cmd_ack.json`` if present and valid."""
    target = bridge_gui_cmd_ack_path(root=root)
    if not target.is_file():
        return None
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError):
        return None


def wait_for_gui_command_ack(
    req_id: str,
    *,
    timeout_s: float = 5.0,
    poll_s: float = 0.06,
    target_pid: int | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Poll until the GUI acknowledges *req_id*, *target_pid* exits, or *timeout_s* elapses."""
    t_val = float(timeout_s)
    p_val = float(poll_s)
    if not math.isfinite(t_val) or t_val < 0.0:
        raise ValueError(f"timeout_s must be finite and >= 0, got {timeout_s!r}")
    if not math.isfinite(p_val) or p_val <= 0.0:
        raise ValueError(f"poll_s must be finite and > 0, got {poll_s!r}")
    deadline = time.monotonic() + t_val
    step = max(0.02, p_val)
    while True:
        ack = read_gui_command_ack(root=root)
        if isinstance(ack, dict) and str(ack.get("req_id") or "") == str(req_id):
            return ack
        if target_pid is not None and not _pid_is_alive(int(target_pid)):
            return {"req_id": str(req_id), "status": "gui_exited", "pid": int(target_pid), "message": ""}
        if time.monotonic() >= deadline:
            return {"req_id": str(req_id), "status": "timeout", "pid": target_pid, "message": ""}
        time.sleep(step)


def write_bridge_control(
    *,
    paused: bool = False,
    stop_requested: bool = False,
    note: str = "",
    selected_atoms: Sequence[int] = (),
    source_path: str | Path | None = None,
    root: Path | None = None,
) -> Path:
    """Atomically write user Pause/Stop/Note/@sel steering state to ``~/.atmos/bridge/control.json``."""
    target = bridge_control_path(root=root)
    payload = {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "paused": bool(paused),
        "stop_requested": bool(stop_requested),
        "note": str(note or "").strip()[:400],
        "selected_atoms": [int(i) for i in selected_atoms],
        "source_path": str(Path(source_path).expanduser().resolve()) if source_path else None,
        "ts": float(time.time()),
    }
    atomic_write_json(target, payload)
    return target


def read_bridge_control(*, root: Path | None = None) -> dict[str, Any]:
    """Read current GUI steering control state (safe non-blocking defaults when absent)."""
    default = {
        "paused": False,
        "stop_requested": False,
        "note": "",
        "selected_atoms": [],
        "source_path": None,
        "ts": 0.0,
    }
    target = bridge_control_path(root=root)
    if not target.is_file():
        return default
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            return default
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return default
    raw_sel = loaded.get("selected_atoms")
    sel_clean: list[int] = []
    if isinstance(raw_sel, list):
        for item in raw_sel:
            try:
                if not isinstance(item, bool):
                    sel_clean.append(int(item))
            except (ValueError, TypeError):
                continue
    try:
        ts_val = float(loaded.get("ts") or 0.0)
    except (ValueError, TypeError):
        ts_val = 0.0
    return {
        "paused": bool(loaded.get("paused", False)),
        "stop_requested": bool(loaded.get("stop_requested", False)),
        "note": str(loaded.get("note") or ""),
        "selected_atoms": sel_clean,
        "source_path": loaded.get("source_path"),
        "ts": ts_val,
    }


def acknowledge_bridge_stop(*, root: Path | None = None) -> None:
    """Clear one-shot ``stop_requested`` after MCP handles it, preserving explicit ``paused`` state."""
    target = bridge_control_path(root=root)
    if not target.is_file():
        return
    cur = read_bridge_control(root=root)
    if not cur["stop_requested"]:
        return
    write_bridge_control(
        paused=cur["paused"],
        stop_requested=False,
        note=cur["note"],
        selected_atoms=cur["selected_atoms"],
        source_path=cur["source_path"],
        root=root,
    )


def write_approval_request(
    req_id: str,
    *,
    summary: str,
    ops: Sequence[str],
    after_path: str | Path,
    before_path: str | Path | None = None,
    diagnostics: dict[str, Any] | None = None,
    root: Path | None = None,
) -> Path:
    """Publish a pending MCP edit proposal for GUI Split Compare approval."""
    target = bridge_approval_path(root=root)
    payload = {
        "schema_version": BRIDGE_SCHEMA_VERSION,
        "req_id": str(req_id),
        "status": "pending",
        "summary": str(summary or ""),
        "ops": [str(op) for op in ops],
        "before_path": str(Path(before_path).expanduser().resolve()) if before_path else None,
        "after_path": str(Path(after_path).expanduser().resolve()),
        "diagnostics": dict(diagnostics) if isinstance(diagnostics, dict) else None,
        "note": "",
        "ts": float(time.time()),
    }
    atomic_write_json(target, payload)
    return target


def read_approval_state(*, root: Path | None = None) -> dict[str, Any] | None:
    """Read current ``~/.atmos/bridge/approval.json`` state if valid."""
    target = bridge_approval_path(root=root)
    if not target.is_file():
        return None
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, ValueError):
        return None


def resolve_approval_request(
    req_id: str,
    *,
    approved: bool,
    note: str = "",
    selected_atoms: Sequence[int] = (),
    root: Path | None = None,
) -> Path | None:
    """Write GUI Approve/Reject decision back into ``approval.json`` if *req_id* is still pending.

    Returns the written path, or ``None`` (without writing) if the request already expired,
    was resolved, or was superseded by another ``req_id``.
    """
    cur = read_approval_state(root=root)
    if (
        not isinstance(cur, dict)
        or str(cur.get("req_id") or "") != str(req_id)
        or str(cur.get("status") or "").lower() != "pending"
    ):
        return None
    payload = dict(cur)
    payload["schema_version"] = BRIDGE_SCHEMA_VERSION
    payload["req_id"] = str(req_id)
    payload["status"] = "approved" if approved else "rejected"
    payload["note"] = str(note or "").strip()[:400]
    payload["selected_atoms"] = [int(i) for i in selected_atoms]
    payload["resolved_at"] = float(time.time())
    target = bridge_approval_path(root=root)
    atomic_write_json(target, payload)
    return target


def clear_approval_state(*, req_id: str | None = None, root: Path | None = None) -> None:
    """Remove ``approval.json`` once consumed (optionally scoped to *req_id*)."""
    target = bridge_approval_path(root=root)
    if not target.is_file():
        return
    if req_id is not None:
        cur = read_approval_state(root=root)
        if isinstance(cur, dict) and str(cur.get("req_id") or "") != str(req_id):
            return
    try:
        target.unlink(missing_ok=True)
    except OSError:
        pass


def wait_for_approval(
    req_id: str,
    *,
    timeout_s: float = 120.0,
    poll_s: float = 0.15,
    root: Path | None = None,
) -> dict[str, Any]:
    """Block until the GUI approves/rejects *req_id*, requests Stop, closes, or times out."""
    deadline = time.monotonic() + max(0.05, float(timeout_s))
    step = max(0.02, float(poll_s))
    while True:
        ctrl = read_bridge_control(root=root)
        if ctrl["stop_requested"]:
            acknowledge_bridge_stop(root=root)
            return {
                "status": "stopped",
                "note": ctrl["note"],
                "selected_atoms": ctrl["selected_atoms"],
            }
        st = read_approval_state(root=root)
        if isinstance(st, dict) and str(st.get("req_id") or "") == str(req_id):
            status = str(st.get("status") or "pending").lower()
            if status in ("approved", "rejected"):
                return {
                    "status": status,
                    "note": str(st.get("note") or ctrl["note"]),
                    "selected_atoms": list(st.get("selected_atoms") or ctrl["selected_atoms"]),
                }
        if not is_gui_alive(root=root):
            return {
                "status": "gui_closed",
                "note": ctrl["note"],
                "selected_atoms": ctrl["selected_atoms"],
            }
        if time.monotonic() >= deadline:
            return {
                "status": "timeout",
                "note": ctrl["note"],
                "selected_atoms": ctrl["selected_atoms"],
            }
        time.sleep(step)


_OXIDE_ANIONS: frozenset[str] = frozenset({"O", "S", "Se", "N", "F", "Cl"})
_DEFAULT_COV_PAIRS: dict[str, float] = {
    "C-H": 1.25,
    "O-H": 1.20,
    "C-C": 1.75,
    "C-O": 1.50,
    "N-H": 1.20,
    "C-N": 1.60,
}


def _build_variant_bonds(syms: Sequence[str], sys_class: str, *, radius: float) -> dict[str, Any]:
    """Return chemically clean bond config avoiding cation-cation / metal-metal spiderwebs."""
    uniq = sorted({str(s) for s in syms if str(s)})
    if sys_class == "oxide_crystal":
        cutoffs = dict(_DEFAULT_COV_PAIRS)
        cations = [e for e in uniq if e not in _OXIDE_ANIONS and e not in ALKALI_ALKALINE_METALS and e != "H"]
        anions = [e for e in uniq if e in _OXIDE_ANIONS]
        for c in cations:
            rc = float(COVALENT_RADII.get(c, 1.25))
            for a in anions:
                ra = float(COVALENT_RADII.get(a, 0.66))
                cutoffs[f"{c}-{a}"] = round(min(2.55, (rc + ra) * 1.15), 2)
        return {
            "enabled": True,
            "mode": "table",
            "radius": float(radius),
            "color_mode": "bicolor",
            "cutoffs": cutoffs,
        }
    if sys_class in ("slab_adsorbate", "bulk_metal"):
        nonmetals = [e for e in uniq if e not in METAL_ELEMENTS]
        metals = [e for e in uniq if e in METAL_ELEMENTS]
        if not nonmetals:
            return {"enabled": False, "mode": "none", "radius": float(radius), "color_mode": "bicolor"}
        cutoffs = dict(_DEFAULT_COV_PAIRS)
        for i, ei in enumerate(nonmetals):
            ri = float(COVALENT_RADII.get(ei, 0.75))
            for ej in nonmetals[i:]:
                rj = float(COVALENT_RADII.get(ej, 0.75))
                cutoffs[f"{ei}-{ej}"] = round((ri + rj) * 1.20, 2)
            for m in metals:
                rm = float(COVALENT_RADII.get(m, 1.35))
                cutoffs[f"{m}-{ei}"] = round(min(2.50, (rm + ri) * 1.15), 2)
        return {
            "enabled": True,
            "mode": "table",
            "radius": float(radius),
            "color_mode": "bicolor",
            "cutoffs": cutoffs,
        }
    return {"enabled": True, "mode": "auto", "radius": float(radius), "color_mode": "bicolor"}


def build_variant_presets(
    neutral: dict[str, Any],
    base_style: dict[str, Any] | None = None,
    *,
    sys_class: str | None = None,
) -> list[dict[str, Any]]:
    """Return 3 distinct schema-v1.0 style variants (A: Studio, B: Publication, C: Spotlight).

    Uses calm academic palettes only (forest green, slate blue, burgundy, teal, cool gray).
    """
    sc = str(sys_class or classify_system(neutral))
    base = (
        validate_style_dict(base_style)
        if isinstance(base_style, dict) and base_style
        else {"schema_version": SCHEMA_VERSION, "name": "base"}
    )
    has_cell = bool(neutral.get("has_cell", False))
    syms = [str(s) for s in neutral.get("symbols", [])]

    # Detect small specimen-tuned polyhedral radii (e.g. O=0.33 A in Li2MnO3) so Ball & Stick
    # keeps crisp sphere-to-bond proportions instead of looking like chunky Licorice sticks.
    base_els = base.get("elements") if isinstance(base.get("elements"), dict) else {}
    raw_r_vals: list[float] = []
    for r_key in ("radii", "site_radii"):
        rmap = base_els.get(r_key)
        if isinstance(rmap, dict):
            for el_k, rv in rmap.items():
                if str(el_k) != "H":
                    try:
                        fv = float(rv)
                        if fv > 0.0:
                            raw_r_vals.append(fv)
                    except (TypeError, ValueError):
                        pass
    min_heavy_r = min(raw_r_vals) if raw_r_vals else 0.55
    small_specimen_radii = min_heavy_r < 0.45

    # Variant A: Studio Clean (balanced ball-and-stick without cation/metal spiderwebs)
    st_a = copy.deepcopy(base)
    st_a["name"] = "variant_studio"
    st_a.pop("light_sources", None)
    a_scale = 1.30 if small_specimen_radii else (0.82 if sc in ("oxide_crystal", "slab_adsorbate", "bulk_metal") else 0.76)
    a_bond_r = 0.055 if small_specimen_radii else (0.09 if sc == "oxide_crystal" else 0.10)
    st_a.setdefault("elements", {}).update({"radius_mode": "covalent", "radius_scale": a_scale, "color_palette": "jmol"})
    st_a["bonds"] = _build_variant_bonds(syms, sc, radius=a_bond_r)
    st_a.setdefault("cell", {}).update({"enabled": has_cell})
    st_a.setdefault("polyhedra", {}).update({"enabled": False})
    st_a.setdefault("render", {}).update({"background": "dark", "depth_fog": False})
    if isinstance(st_a.get("overlays"), dict):
        st_a["overlays"]["depth_fog"] = False
    st_a = validate_style_dict(st_a)

    # Variant B: Publication Journal (white backdrop, tol_muted palette, polyhedra for oxides/bulk)
    st_b = copy.deepcopy(base)
    st_b["name"] = "variant_publication"
    st_b.pop("light_sources", None)
    use_poly = sc == "oxide_crystal"
    st_b_els = st_b.setdefault("elements", {})
    st_b_els.pop("colors", None)
    st_b_els.pop("site_colors", None)
    b_scale = 1.0 if small_specimen_radii else (0.80 if use_poly else 0.74)
    st_b_els.update(
        {
            "radius_mode": "covalent",
            "radius_scale": b_scale,
            "color_palette": "tol_muted",
        }
    )
    if use_poly:
        st_b["bonds"] = {"enabled": False, "mode": "none", "radius": 0.08}
        st_b.setdefault("polyhedra", {}).update(
            {"enabled": True, "alpha": 0.38, "color": "#6F4C7A", "edge_color": "#442C4D"}
        )
    else:
        st_b["bonds"] = _build_variant_bonds(syms, sc, radius=0.09)
        st_b.setdefault("polyhedra", {}).update({"enabled": False, "alpha": 0.36})
    st_b.setdefault("cell", {}).update({"enabled": has_cell, "color": "#475569"})
    st_b.setdefault("render", {}).update({"background": "#FFFFFF", "depth_fog": False})
    st_b.setdefault("overlays", {}).update({"scale_bar": True, "axes": True, "depth_fog": False})
    st_b = validate_style_dict(st_b)

    # Variant C: Active-Site Spotlight (VdW / slab contrast + teal focal emitter)
    st_c = copy.deepcopy(base)
    st_c["name"] = "variant_spotlight"
    st_c.pop("light_sources", None)
    st_c.setdefault("elements", {}).update({"radius_mode": "vdw", "radius_scale": 0.85, "color_palette": "jmol"})
    st_c["bonds"] = {"enabled": False, "mode": "none", "radius": 0.10}
    st_c.setdefault("cell", {}).update({"enabled": has_cell})
    st_c.setdefault("polyhedra", {}).update({"enabled": False})
    st_c.setdefault("render", {}).update({"background": "dark", "depth_fog": True})
    pos = neutral.get("positions", [])
    focal: list[int] = []
    if syms and len(pos) == len(syms):
        try:
            cell = neutral.get("cell") if neutral.get("has_cell") else None
            found = detect_adsorbate_indices(syms, pos, cell=cell, pbc=neutral.get("pbc") or (True, True, True))
            # A clean oxide has no adsorbate; light its topmost atoms instead.
            focal = sorted(int(i) for i in (found or auto_detect_adsorbate_indices(syms, pos)))[:8]
        except (ValueError, TypeError):
            focal = []
    if focal:
        st_c["light_sources"] = [{"index": focal, "color": "#2B8C9E", "intensity": 3.2, "halo": 0.42}]
    st_c = validate_style_dict(st_c)

    return [
        {"key": "A", "label": "Studio", "subtitle": "Ball & Stick · Dark", "style": st_a, "dark_backdrop": True, "focal_indices": []},
        {"key": "B", "label": "Publication", "subtitle": "Polyhedra · White" if use_poly else "Journal · White", "style": st_b, "dark_backdrop": False, "focal_indices": []},
        {"key": "C", "label": "Spotlight", "subtitle": "Active-Site · VdW", "style": st_c, "dark_backdrop": True, "focal_indices": focal},
    ]


def compute_changed_atom_indices(before_scene: Any, after_scene: Any) -> set[int]:
    """Compare two ``ViewportScene``-like objects and return indices of visually modified atoms."""
    if before_scene is None or after_scene is None:
        return set()
    pos_a = getattr(before_scene, "positions", None)
    pos_b = getattr(after_scene, "positions", None)
    if pos_a is None or pos_b is None:
        return set()
    na = len(pos_a)
    nb = len(pos_b)
    if na != nb or na == 0:
        return set(range(nb))

    changed: set[int] = set()
    try:
        pa = np.asarray(pos_a, dtype=np.float64)
        pb = np.asarray(pos_b, dtype=np.float64)
        moved = np.where(np.linalg.norm(pb - pa, axis=1) > 1e-4)[0]
        changed.update(int(i) for i in moved)
    except (ValueError, TypeError):
        pass

    ra = getattr(before_scene, "radii", None)
    rb = getattr(after_scene, "radii", None)
    if ra is not None and rb is not None and len(ra) == na and len(rb) == nb:
        try:
            rdiff = np.where(np.abs(np.asarray(rb, dtype=np.float64) - np.asarray(ra, dtype=np.float64)) > 1e-3)[0]
            changed.update(int(i) for i in rdiff)
        except (ValueError, TypeError):
            pass

    ca = getattr(before_scene, "colors", None)
    cb = getattr(after_scene, "colors", None)
    if ca is not None and cb is not None and len(ca) == na and len(cb) == nb:
        for i, (x, y) in enumerate(zip(ca, cb)):
            if str(x).upper() != str(y).upper():
                changed.add(i)

    aa = getattr(before_scene, "atom_alphas", None)
    ab = getattr(after_scene, "atom_alphas", None)
    if aa is not None and ab is not None and len(aa) == na and len(ab) == nb:
        try:
            adiff = np.where(np.abs(np.asarray(ab, dtype=np.float64) - np.asarray(aa, dtype=np.float64)) > 1e-3)[0]
            changed.update(int(i) for i in adiff)
        except (ValueError, TypeError):
            pass

    def _light_set(sc_obj: Any) -> set[int]:
        out: set[int] = set()
        for entry in getattr(sc_obj, "light_sources", ()) or ():
            if isinstance(entry, dict) and "index" in entry:
                raw_i = entry["index"]
                if isinstance(raw_i, list):
                    out.update(int(k) for k in raw_i)
                else:
                    out.add(int(raw_i))
        return out

    changed.update(_light_set(before_scene) ^ _light_set(after_scene))
    return {i for i in changed if 0 <= i < nb}
