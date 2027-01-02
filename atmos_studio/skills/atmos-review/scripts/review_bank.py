#!/usr/bin/env python3
"""Deterministic, zero-dependency CLI for the ATMOS Review Bank (`ATMOS_INDEX.md` / `review-bank.md`).

# INVARIANTS
# - Dependencies: Python 3.10+ standard library only (portable across Antigravity, Claude Code, Codex).
# - Storage: UTF-8 Markdown ledger written atomically under a token-verified lockfile (same-dir temp + os.replace).
# - Resolution order for paths: explicit CLI flag > env var (`ATMOS_REVIEW_BANK` / `ATMOS_REVIEW_DROPBOX` /
#   `ATMOS_REVIEWER`) > `~/.atmos/review_config.json` > default `~/.atmos/review-bank.md`.
# - Concurrency & idempotency: drop-box writes require an explicit reviewer handle and target only
#   `<dropbox>/reviews/<handle>.md`; sessions carry stable UIDs so `sync` and `export --to-dropbox`
#   deduplicate strictly by UID across filenames and cloud conflict copies.
# - Privacy: `export --anonymize` and `--also-dropbox` redact local Windows/UNC/POSIX paths, emails,
#   and the local OS login name (remapping login-authored rows to the explicit handle or `anonymous`).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
from datetime import date, datetime
import getpass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator
import urllib.parse
import urllib.request
import uuid
import zipfile

BUNDLE_VERSION = "0.1.1"
_GITHUB_LATEST_RELEASE_API = "https://api.github.com/repos/polar2251/atmos-studio/releases/latest"
_GITHUB_RELEASES_URL = "https://github.com/polar2251/atmos-studio/releases/latest"
_ALLOWED_RELEASE_PREFIX = "https://github.com/polar2251/atmos-studio/"
_SEMVER_RE = re.compile(r"^[vV]?(\d+)\.(\d+)\.(\d+)$")
_BUNDLE_VER_LINE_RE = re.compile(r'^BUNDLE_VERSION\s*=\s*"(\d+\.\d+\.\d+)"', flags=re.MULTILINE)

# Canonical ATMOS feature catalog for automated unused-feature tracking (§3)
CANONICAL_FEATURES: tuple[tuple[str, str], ...] = (
    ("build slab", "CLI:Build"),
    ("build hydroxylate", "CLI:Build"),
    ("build pack", "CLI:Build"),
    ("build sandwich", "CLI:Build"),
    ("build polymer", "CLI:Build"),
    ("look", "CLI:Visual"),
    ("inspect", "CLI:Visual"),
    ("compose", "CLI:Visual"),
    ("render", "CLI:Visual"),
    ("patch", "CLI:Scene"),
    ("validate", "CLI:Scene"),
    ("watch", "CLI:Scene"),
    ("profile", "CLI:Scene"),
    ("convert", "CLI:IO"),
    ("styles", "CLI:Scene"),
    ("gui", "GUI"),
    ("mcp:atmos_look", "MCP"),
    ("mcp:atmos_inspect", "MCP"),
    ("mcp:atmos_patch", "MCP"),
    ("mcp:atmos_compose", "MCP"),
    ("mcp:atmos_render", "MCP"),
    ("mcp:atmos_validate", "MCP"),
    ("mcp:atmos_edit", "MCP"),
    ("mcp:atmos_analyze", "MCP"),
    ("mcp:atmos_gui", "MCP"),
)
_CANONICAL_CAT_MAP: dict[str, str] = dict(CANONICAL_FEATURES)
_BARE_BUILD_ALIASES: dict[str, str] = {
    "slab": "build slab",
    "hydroxylate": "build hydroxylate",
    "pack": "build pack",
    "sandwich": "build sandwich",
    "polymer": "build polymer",
}

VALID_AXES: tuple[str, ...] = ("Bug", "Missing", "Improve", "Unused")
VALID_PRIORITIES: tuple[str, ...] = ("Must", "Should", "Nice")
VALID_AF_STATUSES: tuple[str, ...] = ("Open", "Fixed", "Prune-Candidate", "Wontfix")
PRUNE_MIN_SESSIONS = 10
PRUNE_IDLE_DAYS = 90
PRUNE_IDLE_MIN_SESSIONS = 5

_WIN_RESERVED_NAMES: frozenset[str] = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)

_DEFAULT_OPENAI_YAML = (
    "interface:\n"
    '  display_name: "ATMOS Review"\n'
    '  short_description: "Dogfood ATMOS builds/visuals/renders and maintain a shared 4-axis review bank"\n'
    '  default_prompt: "Use $atmos-review to audit this ATMOS workflow and log findings into the ATMOS review bank."\n'
)

# Path anonymizers (run BEFORE email redaction so CloudStorage GoogleDrive-user@gmail.com paths redact whole!)
_SEG_ATOM = r"(?:[^\s/\\`\"'|<>:,;()\[\]]|\([^\s/\\`\"'|<>:,;()]+\)|\[[^\s/\\`\"'|<>:,;\[\]]+\])+"
_SP_STOP = r"(?!and\b|or\b|[0-9]+(?:\.[0-9]+)?\b|[A-Za-z]:[\\/]|\\\\|/)"
_DIR_MULTI = (
    rf"(?:(?!\S+\.[A-Za-z][A-Za-z0-9]{{1,7}}(?:\s|$)){_SEG_ATOM} {_SP_STOP}){{0,3}}{_SEG_ATOM}"
)
_LEAF_PAT = (
    rf"(?:(?:(?!\S+\.[A-Za-z][A-Za-z0-9]{{1,7}}\s){_SEG_ATOM} {_SP_STOP}){{0,2}}"
    rf"{_SEG_ATOM}\.(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{{1,8}}(?=$|[\s,;)/\\`\"'|<>\]])"
    rf"|{_SEG_ATOM})"
)
# 1. Windows drive paths (C:\..., C:/..., mixed C:\a/b, C:\\...) and UNC paths (\\server\share[\...])
_WIN_PATH_RE = re.compile(
    rf"(?i)(?<![A-Za-z0-9_])"
    rf"(?:[A-Za-z]:(?:\\{{1,2}}|/)(?:{_DIR_MULTI}(?:\\{{1,2}}|/))*{_LEAF_PAT}?"
    rf"|\\\\[A-Za-z0-9._-]+\\{{1,2}}[A-Za-z0-9._$-]+"
    rf"(?:(?:\\{{1,2}}|/)(?:{_DIR_MULTI}(?:\\{{1,2}}|/))*{_LEAF_PAT}?)?)"
)
# 2. POSIX / HPC absolute paths and home-tilde paths (~/..., /Users/..., /home*..., /scratch/..., /lustre/..., /work/..., /project/..., /root/...)
_POSIX_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9_])"
    rf"(?:~/|/(?:Users|home[0-9A-Za-z_-]*|scratch|data|gpfs|lustre|work|project|root|tmp|mnt|Volumes|[a-z]/Users)/)"
    rf"(?:{_DIR_MULTI}/)*{_LEAF_PAT}"
)
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])")
_RES_DATE_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2})\]\s*")


def _parse_semver(raw: str | None) -> tuple[int, int, int] | None:
    m = _SEMVER_RE.match((raw or "").strip())
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _check_bundle_and_release_update(dropbox_spec: str | None = None) -> str | None:
    """Non-blocking check for a newer shared-folder bundle (0 ms) or GitHub release (24h cached)."""
    force_chk = os.environ.get("ATMOS_FORCE_UPDATE_CHECK", "").strip().lower() in ("1", "true", "yes", "on")
    if not force_chk:
        if os.environ.get("ATMOS_NO_UPDATE_CHECK", "").strip().lower() in ("1", "true", "yes", "on"):
            return None
        if os.environ.get("CI", "").strip().lower() in ("1", "true", "yes", "on"):
            return None
        if "unittest" in sys.modules or "pytest" in sys.modules:
            return None

    cur_t = _parse_semver(BUNDLE_VERSION)
    if cur_t is None:
        return None

    # 1. Instant local/SMB shared drop-box `bundle/` version check (zero network/SSH latency)
    try:
        eff_db = resolve_dropbox_spec(dropbox_spec)
    except (OSError, RuntimeError, ValueError):
        eff_db = None
    if eff_db and _parse_ssh_dropbox(eff_db) is None:
        try:
            b_root = Path(eff_db) / "bundle" / "atmos-review"
            ver_file = b_root / "BUNDLE_VERSION"
            shared_ver: str | None = None
            if ver_file.is_file():
                shared_ver = ver_file.read_text(encoding="utf-8-sig", errors="ignore").strip()
            else:
                rb_peer = b_root / "scripts" / "review_bank.py"
                if rb_peer.is_file():
                    m_v = _BUNDLE_VER_LINE_RE.search(rb_peer.read_text(encoding="utf-8-sig", errors="ignore")[:4096])
                    if m_v:
                        shared_ver = m_v.group(1)
            sh_t = _parse_semver(shared_ver)
            if sh_t is not None and sh_t > cur_t:
                norm_sh = f"{sh_t[0]}.{sh_t[1]}.{sh_t[2]}"
                return (
                    f"Newer atmos-review skill bundle v{norm_sh} is available in {Path(eff_db) / 'bundle'} "
                    f"(installed: v{BUNDLE_VERSION}); re-run install.ps1 / install.sh to update."
                )
        except OSError:
            pass

    # 2. 24-hour cached GitHub Releases check (shares `~/.atmos/update_check.json` with ATMOS)
    cache_override = os.environ.get("ATMOS_UPDATE_CACHE", "").strip()
    try:
        cache_p = Path(cache_override).expanduser() if cache_override else (Path.home() / ".atmos" / "update_check.json")
    except (OSError, RuntimeError):
        return None
    now = time.time()
    cache: dict[str, Any] = {}
    try:
        if cache_p.is_file():
            loaded = json.loads(cache_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cache = loaded
    except (OSError, RuntimeError, ValueError):
        cache = {}

    try:
        checked_at = float(cache.get("checked_at") or 0.0)
        if not math.isfinite(checked_at) or checked_at < 0.0:
            checked_at = 0.0
    except (TypeError, ValueError):
        checked_at = 0.0
    age = (now - checked_at) if (checked_at > 0.0 and now >= checked_at) else 1e12
    need_fetch = True
    if not cache.get("error") and age < 86400.0 and _parse_semver(str(cache.get("latest_version") or "")) is not None:
        need_fetch = False
    elif cache.get("error") and age < 3600.0:
        need_fetch = False

    if need_fetch:
        try:
            req = urllib.request.Request(
                _GITHUB_LATEST_RELEASE_API,
                headers={"Accept": "application/vnd.github+json", "User-Agent": f"atmos-review/{BUNDLE_VERSION}"},
            )
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if not (isinstance(data, dict) and not data.get("draft") and not data.get("prerelease")):
                raise ValueError("GitHub latest release is draft or prerelease.")
            rel_t = _parse_semver(str(data.get("tag_name") or ""))
            if rel_t is None:
                raise ValueError("GitHub latest release did not return a stable SemVer tag.")
            raw_u = data.get("html_url")
            rel_u = raw_u.strip() if isinstance(raw_u, str) and raw_u.startswith(_ALLOWED_RELEASE_PREFIX) else _GITHUB_RELEASES_URL
            cache = {
                **cache,
                "latest_version": f"{rel_t[0]}.{rel_t[1]}.{rel_t[2]}",
                "release_url": rel_u,
                "checked_at": now,
                "error": False,
                "error_message": "",
            }
            _atomic_write_text(cache_p, json.dumps(cache, indent=2, ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            cache = {**cache, "checked_at": now, "error": True, "error_message": str(exc)}
            try:
                _atomic_write_text(
                    cache_p,
                    json.dumps(cache, indent=2, ensure_ascii=False) + "\n",
                )
            except (OSError, RuntimeError):
                pass

    if cache.get("error"):
        return None
    lat_t = _parse_semver(str(cache.get("latest_version") or ""))
    if lat_t is not None and lat_t > cur_t:
        lat_s = f"{lat_t[0]}.{lat_t[1]}.{lat_t[2]}"
        raw_u = cache.get("release_url")
        rel_u = raw_u.strip() if isinstance(raw_u, str) and raw_u.startswith(_ALLOWED_RELEASE_PREFIX) else _GITHUB_RELEASES_URL
        return (
            f"ATMOS v{lat_s} is available (current skill: v{BUNDLE_VERSION}). "
            f"Run 'atmos update' or re-run the shared bundle installer ({rel_u})."
        )
    return None


def _today_str() -> str:
    return date.today().isoformat()


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _new_session_uid() -> str:
    return f"s_{uuid.uuid4().hex[:10]}"


def _fallback_session_uid(reviewer: str, date_str: str, workflow: str, context: str, summary: str) -> str:
    raw = f"{reviewer}|{date_str}|{workflow}|{context}|{summary}".encode("utf-8")
    return f"h_{hashlib.sha256(raw).hexdigest()[:10]}"


def _current_os_user() -> tuple[str, str]:
    """Return ``(raw_login, sanitized_slug)`` for the current OS user, or ``('', '')`` on lookup failure."""
    try:
        raw = getpass.getuser().strip()
    except (KeyError, OSError):
        return "", ""
    if not raw:
        return "", ""
    slug = re.sub(r"[^\w-]+", "-", raw.lower(), flags=re.UNICODE).strip("-_")
    return raw, slug


def _sanitize_reviewer(raw: str | None, *, explicit: bool = False) -> str:
    text = (raw or "").strip()
    if not text:
        if explicit:
            raise ValueError("--reviewer cannot be empty.")
        raw_u, _ = _current_os_user()
        text = raw_u or "user"
    slug = re.sub(r"[^\w-]+", "-", text.lower(), flags=re.UNICODE).strip("-_")
    if not slug or slug in _WIN_RESERVED_NAMES:
        if explicit:
            raise ValueError(f"Invalid reviewer handle {raw!r}; use letters, digits, hyphens, or underscores.")
        return "user"
    return slug


def _escape_cell(value: Any) -> str:
    # Normalize all Unicode line separators (\r, \n, \v, \f, \x85, \u2028, \u2029) so splitlines() never splits a row
    s = " ".join(str(value if value is not None else "").splitlines()).strip()
    return s.replace("\\", "\\\\").replace("|", "\\|")


def _split_escaped_pipes(text: str, *, unescape_backslash: bool = True) -> list[str]:
    """Split *text* on unescaped ``|``. When *unescape_backslash* is False (CLI specs), only ``\\|`` is unescaped."""
    parts: list[str] = []
    cur: list[str] = []
    escaped = False
    for ch in text:
        if escaped:
            if ch == "|" or (unescape_backslash and ch == "\\"):
                cur.append(ch)
            else:
                cur.append("\\")
                cur.append(ch)
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "|":
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if escaped:
        cur.append("\\")
    parts.append("".join(cur).strip())
    return parts


def _safe_snippet(text: str, max_len: int = 60) -> str:
    """Truncate *text* for auto-summaries without slicing an email token in half."""
    s = text.strip()
    if len(s) <= max_len:
        return s
    cut = s[:max_len]
    # If truncation cut inside a token containing '@', finish that token (or step back before it)
    tail_ws = s.find(" ", max_len)
    last_ws = cut.rfind(" ")
    tok_start = last_ws + 1 if last_ws >= 0 else 0
    full_tok = s[tok_start : (tail_ws if tail_ws >= 0 else len(s))]
    if "@" in full_tok:
        if len(s[: (tail_ws if tail_ws >= 0 else len(s))]) <= max_len + 48:
            return s[: (tail_ws if tail_ws >= 0 else len(s))]
        if last_ws > 0:
            return s[:last_ws]
    return cut


def _split_md_row(line: str) -> list[str]:
    """Split a Markdown table row into unescaped cell strings."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        bs = 0
        idx = len(s) - 2
        while idx >= 0 and s[idx] == "\\":
            bs += 1
            idx -= 1
        if bs % 2 == 0:
            s = s[:-1]
    return _split_escaped_pipes(s)


def anonymize_text(text: str, *, redact_usernames: tuple[str, ...] = ()) -> str:
    """Redact local Windows/UNC/POSIX paths first, then emails, then OS login usernames (ASCII-boundary safe for Korean particles)."""
    out = _WIN_PATH_RE.sub("<LOCAL_PATH>", text)
    out = _POSIX_PATH_RE.sub("<LOCAL_PATH>", out)
    out = _EMAIL_RE.sub("<EMAIL>", out)
    for uname in redact_usernames:
        u = uname.strip()
        if len(u) >= 2:
            out = re.sub(rf"(?i)(?<![A-Za-z0-9_]){re.escape(u)}(?![A-Za-z0-9_])", "<USER>", out)
    return out


def _apply_posix_mode(tmp_path: Path, target_path: Path) -> None:
    """Preserve existing file mode or apply umask-derived 0666 mode on POSIX (mkstemp defaults to 0600)."""
    if os.name == "nt":
        return
    try:
        if target_path.exists():
            mode = target_path.stat().st_mode & 0o777
        else:
            cur_umask = os.umask(0o022)
            os.umask(cur_umask)
            mode = 0o666 & ~cur_umask
        os.chmod(str(tmp_path), mode)
    except OSError:
        pass


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(content)
        _apply_posix_mode(tmp_path, path)
        os.replace(str(tmp_path), str(path))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@contextmanager
def _bank_lock(path: Path, *, timeout_s: float = 5.0, stale_s: float = 60.0) -> Iterator[None]:
    """Token-verified exclusive per-bank lockfile preventing lost updates across concurrent sessions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.parent / f".{path.name}.lock"
    my_token = f"{os.getpid()}:{uuid.uuid4().hex}:{time.time():.6f}\n"
    deadline = time.monotonic() + timeout_s
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, my_token.encode("ascii"))
            os.close(fd)
            fd = None
            break
        except FileExistsError:
            reaped = False
            try:
                now_t = time.time()
                st = lock_path.stat()
                if (now_t - st.st_mtime) > stale_s:
                    stale_tok = lock_path.read_text(encoding="ascii", errors="ignore").strip()
                    parts = stale_tok.split(":")
                    tok_stale = True
                    if len(parts) >= 3:
                        try:
                            tok_stale = (now_t - float(parts[2])) > stale_s
                        except ValueError:
                            tok_stale = True
                    st2 = lock_path.stat()
                    if (
                        tok_stale
                        and st2.st_mtime == st.st_mtime
                        and lock_path.read_text(encoding="ascii", errors="ignore").strip() == stale_tok
                    ):
                        lock_path.unlink(missing_ok=True)
                        reaped = True
            except OSError:
                reaped = False
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Could not acquire lock {lock_path} within {timeout_s:.1f}s")
            if not reaped:
                time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if lock_path.is_file() and lock_path.read_text(encoding="ascii", errors="ignore") == my_token:
                lock_path.unlink(missing_ok=True)
        except OSError:
            pass


def _config_path() -> Path:
    override = os.environ.get("ATMOS_REVIEW_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".atmos" / "review_config.json"


def load_config() -> dict[str, str]:
    cfg_p = _config_path()
    if not cfg_p.is_file():
        return {}
    try:
        data = json.loads(cfg_p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unreadable ATMOS review config at {cfg_p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid ATMOS review config at {cfg_p}: expected JSON object.")
    return {str(k): str(v) for k, v in data.items() if isinstance(v, str) and v.strip()}


def _normalize_posix_remote_path(raw_path: str, label: str) -> str:
    """Validate and normalize an absolute POSIX path without creating ``////`` on double leading slashes."""
    if any(ord(c) < 32 or ord(c) == 127 for c in raw_path):
        raise ValueError(f"{label} cannot contain control characters: {raw_path!r}")
    if not raw_path.startswith("/"):
        raise ValueError(f"{label} must be an absolute POSIX path starting with '/': {raw_path!r}")
    parts = PurePosixPath(raw_path).parts
    if ".." in parts:
        raise ValueError(f"{label} cannot contain '..': {raw_path!r}")
    segs = [p for p in parts if p.strip("/")]
    return "/" + "/".join(segs)


def _parse_ssh_dropbox(raw: str | None) -> tuple[str, int | None, str, str] | None:
    """Parse ``ssh://[user@]host[:port]/abs/remote/path`` into ``(host_spec, port, remote_dir, canonical_url)``."""
    text = (raw or "").strip()
    if not text.lower().startswith("ssh://"):
        return None
    if any(ord(c) < 32 or ord(c) == 127 for c in text):
        raise ValueError(f"SSH drop-box URL cannot contain control characters: {raw!r}")
    if "?" in text or "#" in text:
        raise ValueError(f"SSH drop-box URL cannot include unencoded '?' or '#': {raw!r}")
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme.lower() != "ssh":
        raise ValueError(f"Invalid SSH drop-box URL: {raw!r}")
    if parsed.query or parsed.fragment or parsed.params:
        raise ValueError(f"SSH drop-box URL cannot include query/fragment: {raw!r}")
    if parsed.password is not None:
        raise ValueError("SSH drop-box URL cannot include an inline password; use SSH keys/agent.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Invalid port in SSH drop-box URL {raw!r}: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"Port out of range in SSH drop-box URL: {raw!r}")
    hostname = (parsed.hostname or "").strip()
    username = (parsed.username or "").strip() if parsed.username is not None else ""
    if not hostname or hostname.startswith("-") or not re.fullmatch(r"[A-Za-z0-9._-]+", hostname):
        raise ValueError(f"Invalid SSH host in drop-box URL: {raw!r}")
    if username and (username.startswith("-") or not re.fullmatch(r"[A-Za-z0-9._-]+", username)):
        raise ValueError(f"Invalid SSH username in drop-box URL: {raw!r}")
    remote_path = urllib.parse.unquote(parsed.path or "")
    norm_remote = _normalize_posix_remote_path(remote_path, "SSH drop-box remote path")
    host_spec = f"{username}@{hostname}" if username else hostname
    port_part = f":{port}" if port is not None else ""
    encoded_remote = urllib.parse.quote(norm_remote, safe="/")
    canonical = f"ssh://{host_spec}{port_part}{encoded_remote}"
    return host_spec, port, norm_remote, canonical


def _ssh_exec(
    host_spec: str,
    port: int | None,
    remote_cmd: str,
    *,
    stdin_bytes: bytes | None = None,
    timeout_s: int = 20,
) -> subprocess.CompletedProcess[bytes]:
    ssh_bin = os.environ.get("ATMOS_REVIEW_SSH_BIN", "").strip() or "ssh"
    # Wrap in `/bin/sh -c` so macOS default zsh (NOMATCH) and fish/csh/tcsh never break POSIX globs or traps
    wrapped = f"/bin/sh -c {shlex.quote(remote_cmd)}"
    ssh_prefix = [sys.executable, ssh_bin] if ssh_bin.lower().endswith(".py") else [ssh_bin]
    cmd = [*ssh_prefix, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]
    if port is not None:
        cmd.extend(["-p", str(port)])
    cmd.extend(["--", host_spec, wrapped])
    try:
        return subprocess.run(
            cmd,
            input=stdin_bytes,
            check=False,
            capture_output=True,
            timeout=timeout_s,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"SSH client '{ssh_bin}' not found on PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"SSH command to '{host_spec}' timed out after {timeout_s}s.") from exc


def _ssh_ensure_dir(host_spec: str, port: int | None, remote_dir: str, *, create_marker: bool = False) -> None:
    q_dir = shlex.quote(remote_dir)
    if create_marker:
        script = (
            f'set -eu; db={q_dir}; [ -d "$db" ] || exit 44; rev="$db/reviews"; has_root_md=0; '
            'for f in "$db"/*.md; do if [ -f "$f" ]; then has_root_md=1; break; fi; done; '
            'if [ -d "$rev" ] || [ "$has_root_md" -eq 0 ]; then '
            'mkdir -p "$rev" 2>/dev/null || true; '
            'if [ -d "$rev" ] && [ ! -f "$rev/.atmos-review-dropbox" ]; then '
            'printf "%s\\n" "atmos-review-dropbox" > "$rev/.atmos-review-dropbox" 2>/dev/null || true; fi; fi'
        )
    else:
        script = f"[ -d {q_dir} ] || exit 44"
    proc = _ssh_exec(host_spec, port, script)
    if proc.returncode == 44:
        raise FileNotFoundError(f"Remote shared drop-box directory does not exist on {host_spec}: {remote_dir}")
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"SSH connection to {host_spec} failed (exit {proc.returncode}): {err or 'check SSH key auth / BatchMode'}")


def _ssh_read_file_with_hash(host_spec: str, port: int | None, remote_file: str) -> tuple[str | None, str | None]:
    """Read *remote_file* via SSH and return ``(utf8_text, raw_sha256)`` or ``(None, None)`` if absent."""
    q_file = shlex.quote(remote_file)
    script = (
        f"if [ -d {q_file} ]; then exit 45; "
        f"elif [ -f {q_file} ]; then cat {q_file}; "
        "else exit 44; fi"
    )
    proc = _ssh_exec(host_spec, port, script)
    if proc.returncode == 44:
        return None, None
    if proc.returncode == 45:
        raise IsADirectoryError(f"Remote path is a directory, not a file: {host_spec}:{remote_file}")
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to read {host_spec}:{remote_file} (exit {proc.returncode}): {err}")
    raw = proc.stdout
    return raw.decode("utf-8-sig"), hashlib.sha256(raw).hexdigest()


def _ssh_read_file(host_spec: str, port: int | None, remote_file: str) -> str | None:
    text, _ = _ssh_read_file_with_hash(host_spec, port, remote_file)
    return text


def _ssh_write_file(
    host_spec: str,
    port: int | None,
    remote_file: str,
    content: str,
    *,
    expected_sha256: str | None = None,
    expect_absent: bool = False,
) -> None:
    remote_parent = str(PurePosixPath(remote_file).parent)
    q_parent = shlex.quote(remote_parent)
    q_file = shlex.quote(remote_file)
    if expect_absent:
        cas_check = 'if [ -e "$dst" ]; then exit 46; fi; '
    elif expected_sha256 is not None:
        q_sha = shlex.quote(expected_sha256)
        cas_check = (
            'if [ ! -f "$dst" ]; then exit 46; fi; '
            'cur_sha="$( (shasum -a 256 "$dst" 2>/dev/null || sha256sum "$dst") | awk "{print \\$1}" )"; '
            f'if [ "$cur_sha" != {q_sha} ]; then exit 46; fi; '
        )
    else:
        cas_check = ""
    script = (
        f'set -eu; dir={q_parent}; dst={q_file}; '
        '[ ! -d "$dst" ] || exit 45; mkdir -p "$dir"; '
        'lck="$dir/.$(basename "$dst").lockd"; i=0; '
        'while ! mkdir "$lck" 2>/dev/null; do i=$((i+1)); if [ "$i" -ge 25 ]; then exit 47; fi; sleep 0.2; done; '
        'tmp=""; cleanup() { [ -n "$tmp" ] && rm -f "$tmp"; rmdir "$lck" 2>/dev/null || true; }; '
        'trap cleanup EXIT; '
        f"{cas_check}"
        'tmp="$(mktemp "$dir/.atmos_rb.XXXXXX")"; '
        'cat > "$tmp"; '
        'if [ -e "$dst" ]; then '
        'mode="$(stat -f "%Lp" "$dst" 2>/dev/null || stat -c "%a" "$dst" 2>/dev/null || echo 644)"; '
        'chmod "$mode" "$tmp" 2>/dev/null || true; '
        'else chmod 0644 "$tmp" 2>/dev/null || true; fi; '
        'mv -f "$tmp" "$dst"; tmp=""; rmdir "$lck" 2>/dev/null || true; trap - EXIT'
    )
    proc = _ssh_exec(host_spec, port, script, stdin_bytes=content.encode("utf-8"))
    if proc.returncode == 45:
        raise IsADirectoryError(f"Remote target is a directory: {host_spec}:{remote_file}")
    if proc.returncode == 46:
        raise RuntimeError(
            f"Concurrent modification detected on {host_spec}:{remote_file}; retry `review_bank.py export --to-dropbox` (UID-safe)."
        )
    if proc.returncode == 47:
        raise TimeoutError(f"Could not acquire remote lock for {host_spec}:{remote_file}.")
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to write {host_spec}:{remote_file} (exit {proc.returncode}): {err}")


def _ssh_list_md_files(host_spec: str, port: int | None, remote_dir: str) -> list[str]:
    q_dir = shlex.quote(remote_dir)
    script = (
        f'set -eu; db={q_dir}; [ -d "$db" ] || exit 44; rev="$db/reviews"; use_rev=0; '
        'if [ -d "$rev" ]; then '
        'if [ -f "$rev/.atmos-review-dropbox" ]; then use_rev=1; else '
        'has_rev_md=0; for f in "$rev"/*.md; do if [ -f "$f" ]; then has_rev_md=1; break; fi; done; '
        'has_root_md=0; for f in "$db"/*.md; do if [ -f "$f" ]; then has_root_md=1; break; fi; done; '
        'if [ "$has_rev_md" -eq 1 ] || [ "$has_root_md" -eq 0 ]; then use_rev=1; fi; fi; fi; '
        'if [ "$use_rev" -eq 1 ]; then target="$rev"; else target="$db"; fi; '
        'for f in "$target"/*.md; do if [ -f "$f" ]; then printf "%s\\n" "$f"; fi; done'
    )
    proc = _ssh_exec(host_spec, port, script)
    if proc.returncode == 44:
        raise FileNotFoundError(f"Remote shared drop-box directory not found on {host_spec}: {remote_dir}")
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to list remote drop-box {host_spec}:{remote_dir} (exit {proc.returncode}): {err}")
    prefix = remote_dir.rstrip("/") + "/"
    files: list[str] = []
    for line in proc.stdout.decode("utf-8", errors="strict").splitlines():
        item = line.rstrip("\r\n")
        if item and item.startswith(prefix) and item.endswith(".md"):
            files.append(item)
    return sorted(files)


def _ensure_dropbox_marker(db_dir: Path) -> None:
    """Best-effort create ``<db_dir>/reviews/.atmos-review-dropbox`` unless *db_dir* is already a flat ``*.md`` drop-box."""
    try:
        rev_dir = db_dir / "reviews"
        if not rev_dir.is_dir() and any(db_dir.glob("*.md")):
            return
        rev_dir.mkdir(parents=True, exist_ok=True)
        marker = rev_dir / ".atmos-review-dropbox"
        if not marker.is_file():
            marker.write_text("atmos-review-dropbox\n", encoding="utf-8")
    except OSError:
        pass


def save_config(updates: dict[str, str | None]) -> dict[str, str]:
    cfg = load_config()
    for k, v in updates.items():
        if v is None:
            continue
        if v == "":
            cfg.pop(k, None)
        elif k == "dropbox":
            ssh_spec = _parse_ssh_dropbox(v)
            if ssh_spec is not None:
                host_spec, port, remote_dir, canonical = ssh_spec
                _ssh_ensure_dir(host_spec, port, remote_dir, create_marker=True)
                cfg[k] = canonical
            else:
                abs_p = Path(v).expanduser().resolve()
                if not abs_p.is_dir():
                    raise FileNotFoundError(f"Shared drop-box directory does not exist: {abs_p}")
                _ensure_dropbox_marker(abs_p)
                cfg[k] = str(abs_p)
        elif k == "bank":
            cfg[k] = str(Path(v).expanduser().resolve())
        else:
            cfg[k] = v
    _atomic_write_text(_config_path(), json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
    return cfg


def resolve_bank_path(cli_bank: str | None = None) -> Path:
    if cli_bank and cli_bank.strip():
        return Path(cli_bank).expanduser().resolve()
    env_bank = os.environ.get("ATMOS_REVIEW_BANK", "").strip()
    if env_bank:
        return Path(env_bank).expanduser().resolve()
    cfg_bank = load_config().get("bank", "").strip()
    if cfg_bank:
        return Path(cfg_bank).expanduser().resolve()
    return (Path.home() / ".atmos" / "review-bank.md").resolve()


def resolve_dropbox_spec(cli_dropbox: str | None = None) -> str | None:
    """Resolve drop-box as either a canonical ``ssh://...`` URL or an absolute local path string."""
    raw = (cli_dropbox or "").strip() or os.environ.get("ATMOS_REVIEW_DROPBOX", "").strip() or load_config().get("dropbox", "").strip()
    if not raw:
        return None
    ssh_spec = _parse_ssh_dropbox(raw)
    if ssh_spec is not None:
        return ssh_spec[3]
    return str(Path(raw).expanduser().resolve())


def resolve_dropbox_dir(cli_dropbox: str | None = None) -> Path | None:
    spec = resolve_dropbox_spec(cli_dropbox)
    if spec is None or _parse_ssh_dropbox(spec) is not None:
        return None
    return Path(spec)


def resolve_reviewer(cli_reviewer: str | None = None, *, anonymize_fallback: bool = False) -> tuple[str, bool]:
    """Return ``(reviewer_slug, is_explicit)`` where ``is_explicit=False`` means OS login fallback."""
    if cli_reviewer is not None and cli_reviewer.strip():
        return _sanitize_reviewer(cli_reviewer, explicit=True), True
    env_rev = os.environ.get("ATMOS_REVIEWER", "").strip()
    if env_rev:
        return _sanitize_reviewer(env_rev, explicit=True), True
    cfg_rev = load_config().get("reviewer", "").strip()
    if cfg_rev:
        return _sanitize_reviewer(cfg_rev, explicit=True), True
    if anonymize_fallback:
        return "anonymous", False
    return _sanitize_reviewer(None, explicit=False), False


def normalize_feature_name(raw: str) -> str:
    """Normalize CLI/MCP feature strings (strip flags, prefix `atmos`, alias bare build subcommands)."""
    tok = re.sub(r"\s+", " ", str(raw or "").strip())
    if not tok:
        return ""
    low = tok.lower()
    if low.startswith("atmos "):
        low = low[6:].strip()
    parts = low.split()
    kept: list[str] = []
    for p in parts:
        if p.startswith("-"):
            break
        kept.append(p)
    if not kept:
        return ""
    if kept[0] == "build" and len(kept) >= 2:
        cand = f"build {kept[1]}"
    else:
        cand = kept[0]
    if cand in _BARE_BUILD_ALIASES:
        return _BARE_BUILD_ALIASES[cand]
    if cand.startswith("atmos_"):
        return "mcp:" + cand
    if cand.startswith("mcp:atmos_"):
        return cand
    return cand


@dataclass
class SessionRow:
    ab_id: str
    uid: str
    date_str: str
    reviewer: str
    context: str
    workflow: str
    features: list[str]
    summary: str
    status: str = "Reviewed"


@dataclass
class FindingRow:
    af_id: str
    axis: str
    priority: str
    status: str
    count: int
    component: str
    summary: str
    sources: list[str]
    resolution: str = ""


@dataclass
class FeatureRow:
    feature: str
    category: str
    uses: int = 0
    reviewers: list[str] = field(default_factory=list)
    last_used: str = "-"
    status: str = "Unused"
    note: str = ""


@dataclass
class SyncRow:
    source_key: str
    reviewer: str
    remote_id: str
    uid: str
    local_id: str
    synced_at: str


@dataclass
class ReviewBank:
    sessions: list[SessionRow] = field(default_factory=list)
    findings: list[FindingRow] = field(default_factory=list)
    features: dict[str, FeatureRow] = field(default_factory=dict)
    synced: list[SyncRow] = field(default_factory=list)

    def ensure_canonical_features(self) -> None:
        for feat, cat in CANONICAL_FEATURES:
            if feat not in self.features:
                self.features[feat] = FeatureRow(feature=feat, category=cat)

    def recompute_feature_statuses(self, *, ref_date: date | None = None) -> None:
        self.ensure_canonical_features()
        today = ref_date or date.today()
        total_sessions = len(self.sessions)
        for row in self.features.values():
            if row.uses <= 0:
                row.status = "Prune-Candidate" if total_sessions >= PRUNE_MIN_SESSIONS else "Unused"
                continue
            idle_days: int | None = None
            if row.last_used and row.last_used != "-":
                try:
                    idle_days = (today - date.fromisoformat(row.last_used[:10])).days
                except ValueError:
                    idle_days = None
            if idle_days is not None and idle_days > PRUNE_IDLE_DAYS and total_sessions >= PRUNE_IDLE_MIN_SESSIONS:
                row.status = "Prune-Candidate"
            elif row.uses >= 2:
                row.status = "Active"
            else:
                row.status = "Low-Use"

    def next_ab_id(self) -> str:
        max_n = 0
        for s in self.sessions:
            m = re.match(r"^AB-(\d+)$", s.ab_id.strip())
            if m:
                max_n = max(max_n, int(m.group(1)))
        return f"AB-{max_n + 1:02d}"

    def next_af_id(self) -> str:
        max_n = 0
        for f in self.findings:
            m = re.match(r"^AF-(\d+)$", f.af_id.strip())
            if m:
                max_n = max(max_n, int(m.group(1)))
        return f"AF-{max_n + 1:02d}"

    def record_feature_use(self, feat_raw: str, reviewer: str, date_str: str) -> str:
        feat = normalize_feature_name(feat_raw)
        if not feat:
            return ""
        row = self.features.get(feat)
        if row is None:
            cat = _CANONICAL_CAT_MAP.get(feat, "MCP" if feat.startswith("mcp:") else "Custom")
            row = FeatureRow(feature=feat, category=cat)
            self.features[feat] = row
        row.uses += 1
        if reviewer and reviewer not in row.reviewers:
            row.reviewers.append(reviewer)
        if row.last_used == "-" or date_str > row.last_used:
            row.last_used = date_str
        return feat

    def upsert_finding(
        self,
        *,
        axis: str,
        priority: str,
        component: str,
        summary: str,
        source_ab: str,
        status: str = "Open",
        resolution: str = "",
        session_date: str = "",
        from_sync: bool = False,
    ) -> FindingRow:
        axis_norm = _norm_choice(axis, VALID_AXES, "axis")
        prio_norm = _norm_choice(priority, VALID_PRIORITIES, "priority")
        status_norm = _norm_choice(status, VALID_AF_STATUSES, "status")
        comp_clean = component.strip() or "general"
        sum_clean = summary.strip()
        if not sum_clean:
            raise ValueError("Finding summary cannot be empty.")

        res_clean = resolution.strip()
        if status_norm == "Fixed":
            body = _RES_DATE_RE.sub("", res_clean).strip()
            res_clean = f"[{session_date or _today_str()}] {body}".strip()

        key_new = (axis_norm.lower(), comp_clean.lower(), re.sub(r"\s+", " ", sum_clean).lower())
        prio_rank = {"Must": 0, "Should": 1, "Nice": 2}
        for existing in self.findings:
            key_old = (
                existing.axis.lower(),
                existing.component.lower(),
                re.sub(r"\s+", " ", existing.summary).lower(),
            )
            if key_old == key_new:
                if source_ab and source_ab not in existing.sources:
                    existing.sources.append(source_ab)
                    existing.count = max(existing.count + 1, len(existing.sources))
                if prio_rank[prio_norm] < prio_rank.get(existing.priority, 2):
                    existing.priority = prio_norm
                if from_sync:
                    # Remote colleague files never close or overwrite hub triage; they may only reopen if strictly newer than fix date
                    if status_norm == "Open" and existing.status == "Fixed":
                        m_res = _RES_DATE_RE.match(existing.resolution.strip())
                        fixed_date = m_res.group(1) if m_res else ""
                        if fixed_date and session_date and session_date > fixed_date:
                            existing.status = "Open"
                    if res_clean and not existing.resolution:
                        existing.resolution = res_clean
                else:
                    if status_norm != "Open":
                        existing.status = status_norm
                        if res_clean:
                            existing.resolution = res_clean
                    elif existing.status == "Fixed":
                        m_res = _RES_DATE_RE.match(existing.resolution.strip())
                        fixed_date = m_res.group(1) if m_res else ""
                        if not fixed_date or (session_date and session_date > fixed_date):
                            existing.status = "Open"
                    elif res_clean and not existing.resolution:
                        existing.resolution = res_clean
                return existing

        row = FindingRow(
            af_id=self.next_af_id(),
            axis=axis_norm,
            priority=prio_norm,
            status=status_norm,
            count=1,
            component=comp_clean,
            summary=sum_clean,
            sources=[source_ab] if source_ab else [],
            resolution=res_clean,
        )
        self.findings.append(row)
        return row


def _norm_choice(raw: str, allowed: tuple[str, ...], label: str) -> str:
    low = str(raw or "").strip().lower()
    for item in allowed:
        if item.lower() == low:
            return item
    raise ValueError(f"Invalid {label} {raw!r}; expected one of {', '.join(allowed)}.")


def parse_finding_spec(raw: str) -> dict[str, str]:
    """Parse ``'Axis|Priority|Component|Summary[|Status[|Resolution]]'`` honoring ``\\|`` escapes while preserving ``\\``."""
    parts = _split_escaped_pipes(raw, unescape_backslash=False)
    if len(parts) < 4:
        raise ValueError(
            f"Invalid --finding {raw!r}; expected 'Axis|Priority|Component|Summary[|Status[|Resolution]]' "
            f"(Axis in {VALID_AXES}, Priority in {VALID_PRIORITIES}; escape literal pipes with \\|)."
        )
    return {
        "axis": _norm_choice(parts[0], VALID_AXES, "axis"),
        "priority": _norm_choice(parts[1], VALID_PRIORITIES, "priority"),
        "component": parts[2] or "general",
        "summary": parts[3],
        "status": _norm_choice(parts[4], VALID_AF_STATUSES, "status") if len(parts) >= 5 and parts[4] else "Open",
        "resolution": "|".join(parts[5:]).strip() if len(parts) >= 6 else "",
    }


def _strip_ticks(s: str) -> str:
    t = s.strip()
    if len(t) >= 2 and t[0] == "`" and t[-1] == "`":
        return t[1:-1].strip()
    return t


def parse_bank_markdown(text: str, *, strict_headings: bool = True) -> ReviewBank:
    bank = ReviewBank()
    seen_sections: set[int] = set()
    section = 0
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if line.startswith("## 1."):
            section = 1
            seen_sections.add(1)
            continue
        if line.startswith("## 2."):
            section = 2
            seen_sections.add(2)
            continue
        if line.startswith("## 3."):
            section = 3
            seen_sections.add(3)
            continue
        if line.startswith("## 4."):
            section = 4
            seen_sections.add(4)
            continue
        if not line.startswith("|") or section == 0:
            continue
        cells = _split_md_row(line)
        if not cells or all(set(c) <= set(":- ") for c in cells):
            continue
        first_clean = _strip_ticks(cells[0])
        if first_clean in ("ID", "기능", "Source Key"):
            continue

        if section == 1:
            if not first_clean.startswith("AB-") or len(cells) not in (8, 9):
                raise ValueError(f"Malformed §1 session row at line {lineno}: expected 8 or 9 columns, got {len(cells)}.")
            if len(cells) == 9:
                uid_v = _strip_ticks(cells[1])
                d_str, rev, ctx, wf, f_cell, summ, st = (
                    cells[2],
                    _strip_ticks(cells[3]),
                    cells[4],
                    _strip_ticks(cells[5]),
                    cells[6],
                    cells[7],
                    cells[8] or "Reviewed",
                )
            else:
                d_str, rev, ctx, wf, f_cell, summ, st = (
                    cells[1],
                    _strip_ticks(cells[2]),
                    cells[3],
                    _strip_ticks(cells[4]),
                    cells[5],
                    cells[6],
                    cells[7] or "Reviewed",
                )
                uid_v = _fallback_session_uid(rev, d_str, wf, ctx, summ)
            feats = [
                normalize_feature_name(_strip_ticks(x))
                for x in f_cell.split(",")
                if _strip_ticks(x) and _strip_ticks(x) != "-"
            ]
            bank.sessions.append(
                SessionRow(
                    ab_id=first_clean,
                    uid=uid_v,
                    date_str=d_str,
                    reviewer=rev,
                    context=ctx,
                    workflow=wf,
                    features=[f for f in feats if f],
                    summary=summ,
                    status=st,
                )
            )
        elif section == 2:
            if not first_clean.startswith("AF-") or len(cells) != 9:
                raise ValueError(f"Malformed §2 finding row at line {lineno}: expected 9 columns, got {len(cells)}.")
            cnt_raw = re.sub(r"[^0-9]", "", cells[4])
            cnt = int(cnt_raw) if cnt_raw else 1
            srcs = [_strip_ticks(x) for x in cells[7].split(",") if _strip_ticks(x) and _strip_ticks(x) != "-"]
            bank.findings.append(
                FindingRow(
                    af_id=first_clean,
                    axis=_norm_choice(_strip_ticks(cells[1]), VALID_AXES, f"line {lineno} axis"),
                    priority=_norm_choice(_strip_ticks(cells[2]), VALID_PRIORITIES, f"line {lineno} priority"),
                    status=_norm_choice(_strip_ticks(cells[3]), VALID_AF_STATUSES, f"line {lineno} status"),
                    count=max(1, cnt),
                    component=_strip_ticks(cells[5]),
                    summary=cells[6],
                    sources=srcs,
                    resolution=cells[8],
                )
            )
        elif section == 3:
            if len(cells) != 7:
                raise ValueError(f"Malformed §3 feature row at line {lineno}: expected 7 columns, got {len(cells)}.")
            feat = normalize_feature_name(first_clean)
            if not feat:
                raise ValueError(f"Empty feature name at line {lineno}.")
            uses_raw = re.sub(r"[^0-9]", "", cells[2])
            uses = int(uses_raw) if uses_raw else 0
            revs = [_strip_ticks(x) for x in cells[3].split(",") if _strip_ticks(x) and _strip_ticks(x) != "-"]
            bank.features[feat] = FeatureRow(
                feature=feat,
                category=cells[1] or _CANONICAL_CAT_MAP.get(feat, "Custom"),
                uses=max(0, uses),
                reviewers=revs,
                last_used=cells[4] or "-",
                status=_strip_ticks(cells[5]) or "Unused",
                note=cells[6],
            )
        elif section == 4:
            if len(cells) not in (5, 6):
                raise ValueError(f"Malformed §4 sync row at line {lineno}: expected 5 or 6 columns, got {len(cells)}.")
            if len(cells) == 6:
                bank.synced.append(
                    SyncRow(
                        source_key=first_clean,
                        reviewer=_strip_ticks(cells[1]),
                        remote_id=_strip_ticks(cells[2]),
                        uid=_strip_ticks(cells[3]),
                        local_id=_strip_ticks(cells[4]),
                        synced_at=cells[5],
                    )
                )
            else:
                bank.synced.append(
                    SyncRow(
                        source_key=first_clean,
                        reviewer=_strip_ticks(cells[1]),
                        remote_id=_strip_ticks(cells[2]),
                        uid=f"legacy:{first_clean}:{_strip_ticks(cells[2])}",
                        local_id=_strip_ticks(cells[3]),
                        synced_at=cells[4],
                    )
                )

    if strict_headings and text.strip() and seen_sections != {1, 2, 3, 4}:
        missing = sorted({1, 2, 3, 4} - seen_sections)
        raise ValueError(
            f"Not a valid ATMOS review bank (missing required section headings ## {missing}); refusing to overwrite."
        )
    bank.ensure_canonical_features()
    return bank


def render_bank_markdown(bank: ReviewBank, *, title: str = "ATMOS Review Bank (`ATMOS_INDEX.md`)") -> str:
    bank.recompute_feature_statuses()
    lines: list[str] = [
        f"# {title}",
        "",
        "ATMOS 실전 dogfooding 원장: 구조 생성·시각화·렌더링 중 발견한 **오류(`Bug`) · 필요 기능(`Missing`) · 개선점(`Improve`) · 미사용 기능(`Unused`)**과 기능별 사용 횟수를 누적 관리합니다.",
        "",
        "- **공유 규칙 (OneDrive / Google Drive 충돌 방지)**: 동료 리뷰어는 공유 폴더 내 개인 파일 `reviews/<name>.md`에만 기록(`--also-dropbox` 또는 `export --to-dropbox`)하고, 중앙 허브에서 `review_bank.py sync`로 UID 기준 중복 없이 병합합니다.",
        f"- **미사용 후보 기준**: 총 세션 `≥ {PRUNE_MIN_SESSIONS}`회 기준 `uses == 0` 또는 `{PRUNE_IDLE_DAYS}`일 이상 미사용(`≥ {PRUNE_IDLE_MIN_SESSIONS}`세션) 시 자동 `Prune-Candidate` 표기.",
        "",
        "---",
        "",
        "## 1. 세션 / 실전 리뷰 원장 (`AB-*`)",
        "",
        "| ID | UID | 날짜 | 리뷰어 | 컨텍스트 | 워크플로 | 사용 기능 | 발견 요약 | 상태 |",
        "| :-: | :-: | :-: | :-: | :--- | :-: | :--- | :--- | :-: |",
    ]
    for s in bank.sessions:
        feat_str = ", ".join(f"`{_escape_cell(f)}`" for f in s.features) if s.features else "-"
        lines.append(
            f"| `{_escape_cell(s.ab_id)}` | `{_escape_cell(s.uid)}` | {_escape_cell(s.date_str)} "
            f"| `{_escape_cell(s.reviewer)}` | {_escape_cell(s.context)} | `{_escape_cell(s.workflow)}` "
            f"| {feat_str} | {_escape_cell(s.summary)} | {_escape_cell(s.status)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. 4축 누적 백로그 (`AF-*`: `Bug` / `Missing` / `Improve` / `Unused`)",
            "",
            "| ID | 축 | 우선순위 | 상태 | 누적 | 구성요소 | 요약 | 출처 | 해결 / 비고 |",
            "| :-: | :-: | :-: | :-: | :-: | :--- | :--- | :--- | :--- |",
        ]
    )
    for f in bank.findings:
        src_str = ", ".join(f"`{_escape_cell(x)}`" for x in f.sources) if f.sources else "-"
        lines.append(
            f"| `{_escape_cell(f.af_id)}` | `{_escape_cell(f.axis)}` | `{_escape_cell(f.priority)}` "
            f"| `{_escape_cell(f.status)}` | {f.count} | `{_escape_cell(f.component)}` "
            f"| {_escape_cell(f.summary)} | {src_str} | {_escape_cell(f.resolution)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. ATMOS 기능별 사용 카운트표 (`Unused Feature Tracker`)",
            "",
            "| 기능 | 분류 | 사용 | 리뷰어 | 최근 사용 | 상태 | 비고 |",
            "| :--- | :-: | :-: | :--- | :-: | :-: | :--- |",
        ]
    )
    canonical_order = {feat: idx for idx, (feat, _) in enumerate(CANONICAL_FEATURES)}
    sorted_feats = sorted(
        bank.features.values(),
        key=lambda r: (canonical_order.get(r.feature, 9999), r.feature),
    )
    for r in sorted_feats:
        revs_str = ", ".join(f"`{_escape_cell(u)}`" for u in r.reviewers) if r.reviewers else "-"
        lines.append(
            f"| `{_escape_cell(r.feature)}` | {_escape_cell(r.category)} | {r.uses} "
            f"| {revs_str} | {_escape_cell(r.last_used)} | `{_escape_cell(r.status)}` | {_escape_cell(r.note)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. 동기화 이력 (`Synced Sources`)",
            "",
            "| Source Key | 리뷰어 | 원본 ID | UID | 반영 ID | 동기화 일시 |",
            "| :--- | :-: | :-: | :-: | :-: | :-: |",
        ]
    )
    for sy in bank.synced:
        lines.append(
            f"| `{_escape_cell(sy.source_key)}` | `{_escape_cell(sy.reviewer)}` | `{_escape_cell(sy.remote_id)}` "
            f"| `{_escape_cell(sy.uid)}` | `{_escape_cell(sy.local_id)}` | {_escape_cell(sy.synced_at)} |"
        )
    lines.append("")
    return "\n".join(lines)


def load_or_init_bank(path: Path) -> ReviewBank:
    if path.is_file():
        text = path.read_text(encoding="utf-8-sig")
        if text.strip():
            return parse_bank_markdown(text, strict_headings=True)
    bank = ReviewBank()
    bank.ensure_canonical_features()
    return bank


def save_bank(path: Path, bank: ReviewBank, *, title: str | None = None) -> None:
    effective_title = title or f"ATMOS Review Bank (`{path.name}`)"
    _atomic_write_text(path, render_bank_markdown(bank, title=effective_title))


def anonymize_bank(bank: ReviewBank, *, explicit_reviewer: str | None = None) -> ReviewBank:
    """Anonymize paths, emails, and the local OS login across all rows and free text."""
    os_raw, os_slug = _current_os_user()
    target_rev = explicit_reviewer if explicit_reviewer else "anonymous"
    redact_names_l: list[str] = []
    for candidate in (os_raw, os_slug):
        if candidate and candidate.lower() != target_rev.lower() and candidate not in redact_names_l:
            redact_names_l.append(candidate)
    redact_names = tuple(redact_names_l)

    def _clean(t: str) -> str:
        return anonymize_text(t, redact_usernames=redact_names)

    def _map_rev(rev: str) -> str:
        if not explicit_reviewer:
            return "anonymous"
        if os_slug and rev.lower() == os_slug.lower():
            return explicit_reviewer
        return rev

    out = ReviewBank()
    for s in bank.sessions:
        out.sessions.append(
            SessionRow(
                ab_id=s.ab_id,
                uid=s.uid,
                date_str=s.date_str,
                reviewer=_map_rev(s.reviewer),
                context=_clean(s.context),
                workflow=_clean(s.workflow),
                features=[_clean(f) for f in s.features],
                summary=_clean(s.summary),
                status=_clean(s.status),
            )
        )
    for f in bank.findings:
        out.findings.append(
            FindingRow(
                af_id=f.af_id,
                axis=f.axis,
                priority=f.priority,
                status=f.status,
                count=f.count,
                component=_clean(f.component),
                summary=_clean(f.summary),
                sources=list(f.sources),
                resolution=_clean(f.resolution),
            )
        )
    for _feat, r in bank.features.items():
        clean_feat = _clean(r.feature)
        mapped_revs = list(dict.fromkeys(_map_rev(u) for u in r.reviewers))
        existing_r = out.features.get(clean_feat)
        if existing_r is not None:
            existing_r.uses += r.uses
            existing_r.reviewers = list(dict.fromkeys([*existing_r.reviewers, *mapped_revs]))
            if r.last_used != "-" and (existing_r.last_used == "-" or r.last_used > existing_r.last_used):
                existing_r.last_used = r.last_used
        else:
            out.features[clean_feat] = FeatureRow(
                feature=clean_feat,
                category=r.category,
                uses=r.uses,
                reviewers=mapped_revs,
                last_used=r.last_used,
                status=r.status,
                note=_clean(r.note),
            )
    out.ensure_canonical_features()
    return out


def merge_remote_bank(
    hub: ReviewBank,
    remote: ReviewBank,
    *,
    source_key: str,
) -> dict[str, Any]:
    """Idempotently merge sessions, findings, and feature uses from *remote* into *hub* keyed by session UID."""
    known_uids: dict[str, str] = {s.uid: s.ab_id for s in hub.sessions}
    for sy in hub.synced:
        if sy.uid:
            known_uids.setdefault(sy.uid, sy.local_id)

    id_map: dict[str, str] = {}
    remote_date_by_ab: dict[str, str] = {rs.ab_id: rs.date_str for rs in remote.sessions}
    newly_added_remote_ids: set[str] = set()
    new_sessions = 0
    skipped_sessions = 0
    new_or_bumped_findings = 0
    now_str = _now_iso()

    for rs in remote.sessions:
        if rs.uid in known_uids:
            id_map[rs.ab_id] = known_uids[rs.uid]
            skipped_sessions += 1
            continue
        local_ab = hub.next_ab_id()
        id_map[rs.ab_id] = local_ab
        known_uids[rs.uid] = local_ab
        newly_added_remote_ids.add(rs.ab_id)
        clean_feats = [anonymize_text(f) for f in rs.features]
        hub.sessions.append(
            SessionRow(
                ab_id=local_ab,
                uid=rs.uid,
                date_str=rs.date_str,
                reviewer=rs.reviewer,
                context=anonymize_text(rs.context),
                workflow=anonymize_text(rs.workflow),
                features=clean_feats,
                summary=anonymize_text(rs.summary),
                status=anonymize_text(rs.status),
            )
        )
        for feat in dict.fromkeys(clean_feats):
            hub.record_feature_use(feat, rs.reviewer, rs.date_str)
        hub.synced.append(
            SyncRow(
                source_key=source_key,
                reviewer=rs.reviewer,
                remote_id=rs.ab_id,
                uid=rs.uid,
                local_id=local_ab,
                synced_at=now_str,
            )
        )
        new_sessions += 1

    for rf in remote.findings:
        mapped_sources = [id_map[src] for src in rf.sources if src in id_map]
        if rf.sources and not mapped_sources:
            continue
        if mapped_sources:
            for src in rf.sources:
                if src not in newly_added_remote_ids:
                    continue
                hub.upsert_finding(
                    axis=rf.axis,
                    priority=rf.priority,
                    component=anonymize_text(rf.component),
                    summary=anonymize_text(rf.summary),
                    source_ab=id_map[src],
                    status=rf.status,
                    resolution=anonymize_text(rf.resolution),
                    session_date=remote_date_by_ab.get(src, ""),
                    from_sync=True,
                )
                new_or_bumped_findings += 1
        else:
            af_uid = f"af_{hashlib.sha256(f'{rf.axis}|{rf.component}|{rf.summary}'.encode('utf-8')).hexdigest()[:10]}"
            if af_uid in known_uids:
                continue
            row = hub.upsert_finding(
                axis=rf.axis,
                priority=rf.priority,
                component=anonymize_text(rf.component),
                summary=anonymize_text(rf.summary),
                source_ab="",
                status=rf.status,
                resolution=anonymize_text(rf.resolution),
                from_sync=True,
            )
            hub.synced.append(
                SyncRow(
                    source_key=source_key,
                    reviewer="remote",
                    remote_id=rf.af_id,
                    uid=af_uid,
                    local_id=row.af_id,
                    synced_at=now_str,
                )
            )
            known_uids[af_uid] = row.af_id
            new_or_bumped_findings += 1

    hub.recompute_feature_statuses()
    return {
        "source_key": source_key,
        "new_sessions": new_sessions,
        "skipped_sessions": skipped_sessions,
        "findings_merged": new_or_bumped_findings,
    }


def _portable_dropbox_hint(raw_dropbox: str | None) -> str:
    """Convert a maintainer's home-rooted drop-box path into portable ``~/...`` form."""
    if not raw_dropbox or not raw_dropbox.strip():
        return ""
    text = raw_dropbox.strip()
    if text.startswith("~"):
        return text
    try:
        p = Path(text).expanduser().resolve()
        home = Path.home().resolve()
        rel = p.relative_to(home)
        return "~/" + rel.as_posix()
    except ValueError:
        return text


def export_colleague_bundle(
    out_zip: Path,
    *,
    skill_dir: Path | None = None,
    default_dropbox: str | None = None,
    default_ssh_remote: str | None = None,
    default_ssh_host_hint: str | None = None,
) -> dict[str, Any]:
    """Create a standalone, zero-dependency colleague install bundle ``.zip`` for `atmos-review`."""
    src_dir = (skill_dir or Path(__file__).resolve().parents[1]).resolve()
    skill_md = src_dir / "SKILL.md"
    script_py = src_dir / "scripts" / "review_bank.py"
    openai_yaml = src_dir / "agents" / "openai.yaml"
    if not skill_md.is_file() or not script_py.is_file():
        raise FileNotFoundError(f"Could not locate atmos-review skill files under {src_dir}")

    ssh_remote_clean = ""
    if default_ssh_remote is not None and default_ssh_remote != "":
        ssh_remote_clean = _normalize_posix_remote_path(default_ssh_remote, "--default-ssh-remote")
    ssh_host_hint_clean = (default_ssh_host_hint or "").strip()
    if ssh_host_hint_clean and (
        ssh_host_hint_clean.startswith("-") or not re.fullmatch(r"[A-Za-z0-9._-]+", ssh_host_hint_clean)
    ):
        raise ValueError(f"Invalid --default-ssh-host-hint {default_ssh_host_hint!r}")
    if ssh_host_hint_clean and not ssh_remote_clean:
        raise ValueError("--default-ssh-host-hint requires --default-ssh-remote.")

    out_path = out_zip.expanduser().resolve()
    if out_path.suffix.lower() != ".zip":
        out_path = out_path.with_suffix(".zip")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if default_dropbox and default_dropbox.strip().lower().startswith("ssh://"):
        ssh_def = _parse_ssh_dropbox(default_dropbox)
        assert ssh_def is not None
        portable_db = ssh_def[3]
    else:
        portable_db = _portable_dropbox_hint(default_dropbox)
    dropbox_default_lit = json.dumps(portable_db)
    ssh_remote_lit = json.dumps(ssh_remote_clean)
    ssh_host_hint_lit = json.dumps(ssh_host_hint_clean)

    installer_py = f'''#!/usr/bin/env python3
"""One-click installer for the standalone `atmos-review` colleague skill bundle (stdlib only)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import urllib.parse

DEFAULT_DROPBOX = {dropbox_default_lit}
DEFAULT_SSH_REMOTE = {ssh_remote_lit}
DEFAULT_SSH_HOST_HINT = {ssh_host_hint_lit}
_SAFE_MAC_ALIAS_RE = re.compile(r"(?i)^(mac|macstudio|mac[-_]?studio|lab[-_]?mac)([0-9]*)$")


def _copy_review_skill(src: Path, dst: Path, *, include_yaml: bool) -> list[Path]:
    out: list[Path] = []
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "SKILL.md", dst / "SKILL.md")
    out.append(dst / "SKILL.md")
    (dst / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / "scripts" / "review_bank.py", dst / "scripts" / "review_bank.py")
    out.append(dst / "scripts" / "review_bank.py")
    if include_yaml and (src / "agents" / "openai.yaml").is_file():
        (dst / "agents").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "agents" / "openai.yaml", dst / "agents" / "openai.yaml")
        out.append(dst / "agents" / "openai.yaml")
    return out


def _ensure_antigravity_manifest(plug_dir: Path) -> Path | None:
    manifest_p = plug_dir / "plugin.json"
    if manifest_p.is_file():
        return None
    manifest = {{
        "name": "atmos-studio",
        "displayName": "ATMOS",
        "version": "{BUNDLE_VERSION}",
        "description": "ATMOS review & dogfooding skill bundle.",
        "repository": "https://github.com/polar2251/atmos-studio",
    }}
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")
    return manifest_p


def _parse_ssh_config_aliases(ssh_cfg: Path) -> list[tuple[str, str]]:
    """Read only non-wildcard Host aliases and their HostName from ~/.ssh/config (never touches keys)."""
    if not ssh_cfg.is_file():
        return []
    try:
        lines = ssh_cfg.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    entries: list[tuple[str, str]] = []
    cur_aliases: list[str] = []
    cur_hostname = ""

    def _flush() -> None:
        for al in cur_aliases:
            entries.append((al, cur_hostname))

    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) < 2:
            continue
        key, val = parts[0].lower(), parts[1].strip()
        if key == "host":
            _flush()
            cur_aliases = [
                tok
                for tok in val.split()
                if tok and not any(ch in tok for ch in "*?!") and not tok.startswith("-") and re.fullmatch(r"[A-Za-z0-9._-]+", tok)
            ]
            cur_hostname = ""
        elif key == "match":
            _flush()
            cur_aliases = []
            cur_hostname = ""
        elif key == "hostname" and cur_aliases and not cur_hostname:
            cur_hostname = val.strip('"').strip("'")
    _flush()
    return entries


def _discover_ssh_dropbox(home: Path, remote_dir: str, host_hint: str) -> str | None:
    if not remote_dir:
        return None
    if os.name != "nt":
        try:
            if Path(remote_dir).is_dir():
                return remote_dir
        except OSError:
            pass
    ssh_bin = os.environ.get("ATMOS_REVIEW_SSH_BIN", "").strip() or shutil.which("ssh")
    if not ssh_bin:
        return None
    aliases = _parse_ssh_config_aliases(home / ".ssh" / "config")
    tier1: list[str] = []
    tier2: list[str] = []
    seen: set[str] = set()
    for alias, hname in aliases:
        if alias in seen:
            continue
        if host_hint and hname.lower() == host_hint.lower():
            tier1.append(alias)
            seen.add(alias)
        elif _SAFE_MAC_ALIAS_RE.match(alias):
            tier2.append(alias)
            seen.add(alias)
    candidates = [*tier1, *tier2[:5]]
    wrapped_probe = f"/bin/sh -c {{shlex.quote(f'test -d {{shlex.quote(remote_dir)}}')}}"
    encoded_remote = urllib.parse.quote(remote_dir, safe="/")
    ssh_prefix = [sys.executable, ssh_bin] if ssh_bin.lower().endswith(".py") else [ssh_bin]
    for alias in candidates:
        try:
            proc = subprocess.run(
                [*ssh_prefix, "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "--", alias, wrapped_probe],
                check=False,
                capture_output=True,
                timeout=8,
            )
            if proc.returncode == 0:
                return f"ssh://{{alias}}{{encoded_remote}}"
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    p = argparse.ArgumentParser(description="Install the ATMOS Review Bank skill for Antigravity, Claude Code, and Codex")
    p.add_argument("--target", choices=["all", "antigravity", "claude", "codex"], default="all")
    p.add_argument("--home", type=Path, default=None, help="Override home directory (for testing)")
    p.add_argument("--dropbox", default=None, help="Shared local/SMB/OneDrive folder or ssh://host/abs/path")
    p.add_argument("--ssh-host", default=None, help="Your SSH host alias or user@host for the shared Mac/server")
    p.add_argument("--reviewer", default=None, help="Your short handle (e.g. minsu, jiyeon)")
    args = p.parse_args(argv)

    if args.dropbox is None and args.ssh_host is not None and not DEFAULT_SSH_REMOTE:
        print("ERROR: --ssh-host requires a bundle with DEFAULT_SSH_REMOTE (or pass --dropbox ssh://host/abs/path).", file=sys.stderr)
        return 2

    bundle_dir = Path(__file__).resolve().parent
    src = bundle_dir / "atmos-review"
    home = args.home.expanduser().resolve() if args.home else Path.home()
    targets = ("antigravity", "claude", "codex") if args.target == "all" else (args.target,)

    installed: list[Path] = []
    for tgt in targets:
        if tgt == "antigravity":
            plug_dir = home / ".gemini" / "config" / "plugins" / "atmos-studio"
            installed.extend(_copy_review_skill(src, plug_dir / "skills" / "atmos-review", include_yaml=False))
            mf = _ensure_antigravity_manifest(plug_dir)
            if mf is not None:
                installed.append(mf)
        elif tgt == "claude":
            installed.extend(_copy_review_skill(src, home / ".claude" / "skills" / "atmos-review", include_yaml=False))
        elif tgt == "codex":
            installed.extend(_copy_review_skill(src, home / ".codex" / "skills" / "atmos-review", include_yaml=True))

    for fp in installed:
        print(f"Installed -> {{fp}}")

    rb_script = str(src / "scripts" / "review_bank.py")
    if args.reviewer:
        res_r = subprocess.run([sys.executable, rb_script, "config", "--reviewer", str(args.reviewer)], check=False)
        if res_r.returncode != 0:
            return res_r.returncode

    explicit_db = args.dropbox is not None or args.ssh_host is not None
    dropbox_cand = args.dropbox
    if dropbox_cand is None and args.ssh_host is not None:
        dropbox_cand = f"ssh://{{args.ssh_host.strip()}}{{urllib.parse.quote(DEFAULT_SSH_REMOTE, safe='/')}}"
    if dropbox_cand is None:
        try:
            has_marker = (bundle_dir.parent / "reviews" / ".atmos-review-dropbox").is_file()
        except OSError:
            has_marker = False
        if has_marker:
            dropbox_cand = str(bundle_dir.parent)
        elif DEFAULT_DROPBOX:
            if DEFAULT_DROPBOX.lower().startswith("ssh://"):
                dropbox_cand = DEFAULT_DROPBOX
            else:
                try:
                    if Path(DEFAULT_DROPBOX).expanduser().is_dir():
                        dropbox_cand = DEFAULT_DROPBOX
                except OSError:
                    pass
        if dropbox_cand is None and DEFAULT_SSH_REMOTE:
            discovered = _discover_ssh_dropbox(home, DEFAULT_SSH_REMOTE, DEFAULT_SSH_HOST_HINT)
            if discovered:
                dropbox_cand = discovered
                print(f"Auto-detected shared drop-box -> {{dropbox_cand}}")
        if dropbox_cand is None and DEFAULT_DROPBOX:
            dropbox_cand = DEFAULT_DROPBOX

    if dropbox_cand:
        if dropbox_cand.lower().startswith("ssh://"):
            res_d = subprocess.run([sys.executable, rb_script, "config", "--dropbox", dropbox_cand], check=False)
            if res_d.returncode != 0:
                if explicit_db:
                    return res_d.returncode
                remote_hint = DEFAULT_SSH_REMOTE or "/abs/remote/path"
                print(
                    f"NOTE: Could not reach default SSH drop-box '{{dropbox_cand}}'. "
                    f"Set it once with: review_bank.py config --dropbox ssh://<your-ssh-host>{{remote_hint}}",
                    file=sys.stderr,
                )
        else:
            db_path = Path(dropbox_cand).expanduser()
            try:
                is_dir = db_path.is_dir()
            except OSError:
                is_dir = False
            if is_dir:
                res_d = subprocess.run([sys.executable, rb_script, "config", "--dropbox", str(db_path)], check=False)
                if res_d.returncode != 0:
                    return res_d.returncode
            elif explicit_db:
                print(f"ERROR: Shared drop-box directory does not exist: {{db_path}}", file=sys.stderr)
                return 2
            else:
                ssh_tip = (
                    f" or via SSH: review_bank.py config --dropbox ssh://<your-ssh-host>{{DEFAULT_SSH_REMOTE}}"
                    if DEFAULT_SSH_REMOTE
                    else ""
                )
                print(
                    f"NOTE: Default drop-box '{{dropbox_cand}}' was not found on this machine. "
                    f"Set your local shared folder once with: review_bank.py config --dropbox <your-shared-folder>{{ssh_tip}}",
                    file=sys.stderr,
                )

    print("Done. Start a new agent session and log ATMOS runs with --also-dropbox (or ask for 'atmos review').")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

    install_ps1 = (
        'param([string]$Dropbox = "", [string]$SshHost = "", [string]$Reviewer = "", [string]$Target = "all", [string]$HomeDir = "")\n'
        '$scriptPath = Join-Path $PSScriptRoot "install.py"\n'
        '$argsList = @($scriptPath, "--target", $Target)\n'
        'if ($Dropbox) { $argsList += @("--dropbox", $Dropbox) }\n'
        'if ($SshHost) { $argsList += @("--ssh-host", $SshHost) }\n'
        'if ($Reviewer) { $argsList += @("--reviewer", $Reviewer) }\n'
        'if ($HomeDir) { $argsList += @("--home", $HomeDir) }\n'
        'if (Get-Command python -ErrorAction SilentlyContinue) {\n'
        '    & python @argsList\n'
        '    exit $LASTEXITCODE\n'
        '} elseif (Get-Command py -ErrorAction SilentlyContinue) {\n'
        '    & py -3 @argsList\n'
        '    exit $LASTEXITCODE\n'
        '} else {\n'
        '    Write-Error "Python 3 not found on PATH (tried \'python\' and \'py -3\'). Install Python 3.10+ and re-run."\n'
        '    exit 1\n'
        '}\n'
    )
    install_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'PATH_PY="$(command -v python3 || true)"\n'
        'if [ -n "$PATH_PY" ] && [ "$PATH_PY" != "/usr/bin/python3" ]; then\n'
        '    PYTHON_BIN="$PATH_PY"\n'
        'elif [ -x /opt/homebrew/bin/python3 ]; then\n'
        '    PYTHON_BIN="/opt/homebrew/bin/python3"\n'
        'elif [ -x /usr/local/bin/python3 ]; then\n'
        '    PYTHON_BIN="/usr/local/bin/python3"\n'
        'elif [ -n "$PATH_PY" ]; then\n'
        '    PYTHON_BIN="$PATH_PY"\n'
        'else\n'
        '    echo "ERROR: python3 not found (checked PATH, /opt/homebrew/bin/python3, /usr/local/bin/python3)." >&2\n'
        '    exit 1\n'
        'fi\n'
        '"$PYTHON_BIN" "$SCRIPT_DIR/install.py" "$@"\n'
    )
    dropbox_hint = f' --dropbox "{portable_db}"' if portable_db else ' --dropbox "<your-shared-folder>"'
    readme_md = (
        "# ATMOS Review Skill (`atmos-review`) — Colleague Bundle\n\n"
        "Standalone skill bundle for logging ATMOS dogfooding feedback (bugs, missing features, improvements, unused features) "
        "into a shared OneDrive / Google Drive / SMB drop-box without editing anyone else's file.\n\n"
        "## Quick Install (Windows / macOS / Linux)\n\n"
        "1. Unzip this archive anywhere (or run directly from `<shared-folder>/bundle/` if your lab placed it next to `reviews/.atmos-review-dropbox`—in that layout `--dropbox` is auto-detected).\n"
        "2. Run one command (works for Antigravity, Claude Code, and Codex; no ATMOS upgrade required):\n\n"
        "```bash\n"
        f'# Windows (PowerShell):  powershell -ExecutionPolicy Bypass -File install.ps1 -Reviewer "<your-name>" -Dropbox "<shared-folder>"\n'
        f'# macOS / Linux:         bash install.sh --reviewer "<your-name>"{dropbox_hint}\n'
        f'# Direct Python:         python3 install.py --reviewer "<your-name>"{dropbox_hint}\n'
        "```\n\n"
        "3. Start a new agent session and use ATMOS normally, or ask for `atmos 리뷰`.\n"
        "   - Local logs stay in `~/.atmos/review-bank.md`; pass `--also-dropbox` (or run `export --to-dropbox`) to share an anonymized copy into `<shared>/reviews/<your-name>.md`.\n"
        "   - Never edit another colleague's file or the central `ATMOS_INDEX.md` directly.\n"
    )

    def _writestr_exec(zf: zipfile.ZipFile, arcname: str, data: str, *, executable: bool = False) -> None:
        zi = zipfile.ZipInfo(arcname)
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = (0o755 if executable else 0o644) << 16
        zf.writestr(zi, data.encode("utf-8"))

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    os.close(fd)
    tmp_zip = Path(tmp_name)
    files_written: list[str] = []
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(skill_md, "atmos-review/SKILL.md")
            files_written.append("atmos-review/SKILL.md")
            zf.write(script_py, "atmos-review/scripts/review_bank.py")
            files_written.append("atmos-review/scripts/review_bank.py")
            if openai_yaml.is_file():
                zf.write(openai_yaml, "atmos-review/agents/openai.yaml")
            else:
                _writestr_exec(zf, "atmos-review/agents/openai.yaml", _DEFAULT_OPENAI_YAML)
            files_written.append("atmos-review/agents/openai.yaml")
            _writestr_exec(zf, "atmos-review/BUNDLE_VERSION", f"{BUNDLE_VERSION}\n")
            files_written.append("atmos-review/BUNDLE_VERSION")
            _writestr_exec(zf, "install.py", installer_py, executable=True)
            files_written.append("install.py")
            _writestr_exec(zf, "install.ps1", install_ps1)
            files_written.append("install.ps1")
            _writestr_exec(zf, "install.sh", install_sh, executable=True)
            files_written.append("install.sh")
            _writestr_exec(zf, "README.md", readme_md)
            files_written.append("README.md")
        _apply_posix_mode(tmp_zip, out_path)
        os.replace(str(tmp_zip), str(out_path))
    except Exception:
        try:
            tmp_zip.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return {"ok": True, "bundle": str(out_path), "files": files_written, "bytes": out_path.stat().st_size}


def _cmd_init(args: argparse.Namespace) -> int:
    bank_path = resolve_bank_path(args.bank)
    with _bank_lock(bank_path):
        bank = load_or_init_bank(bank_path)
        save_bank(bank_path, bank)
    out = {"ok": True, "bank": str(bank_path), "sessions": len(bank.sessions), "features": len(bank.features)}
    if args.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(f"Initialized ATMOS review bank -> {bank_path} ({len(bank.features)} canonical features)")
    return 0


def _cmd_config(args: argparse.Namespace) -> int:
    if args.bank is not None or args.dropbox is not None or args.reviewer is not None:
        rev_val: str | None = None
        if args.reviewer is not None:
            rev_val = "" if args.reviewer == "" else _sanitize_reviewer(args.reviewer, explicit=True)
        updates: dict[str, str | None] = {
            "bank": args.bank,
            "dropbox": args.dropbox,
            "reviewer": rev_val,
        }
        save_config(updates)
    rev, rev_exp = resolve_reviewer(None)
    db_spec = resolve_dropbox_spec(None)
    payload = {
        "config_path": str(_config_path()),
        "bank": str(resolve_bank_path(None)),
        "dropbox": db_spec,
        "reviewer": rev if rev_exp else None,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")
    return 0


def _cmd_log(args: argparse.Namespace) -> int:
    bank_path = resolve_bank_path(args.bank)
    reviewer, rev_explicit = resolve_reviewer(args.reviewer)
    cfg_dropbox = resolve_dropbox_spec(None)
    raw_date = (args.date or _today_str()).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_date):
        raise ValueError(f"--date must be ISO YYYY-MM-DD, got {raw_date!r}")
    try:
        date_str = date.fromisoformat(raw_date).isoformat()
    except ValueError as exc:
        raise ValueError(f"--date must be ISO YYYY-MM-DD, got {raw_date!r}") from exc

    feats_raw = [f.strip() for chunk in (args.features or []) for f in chunk.split(",") if f.strip()]
    norm_feats: list[str] = []
    unknown_feats: list[str] = []
    for f in feats_raw:
        nf = normalize_feature_name(f)
        if nf and nf not in norm_feats:
            norm_feats.append(nf)
            if nf not in _CANONICAL_CAT_MAP:
                unknown_feats.append(nf)

    parsed_findings = [parse_finding_spec(raw) for raw in (args.finding or [])]

    # Validate drop-box (local or ssh://) & explicit reviewer BEFORE writing locally
    dropbox_file: Path | None = None
    ssh_dropbox_target: tuple[str, int | None, str, str, ReviewBank, str | None] | None = None
    if args.also_dropbox:
        if not rev_explicit:
            raise ValueError(
                "--also-dropbox requires an explicit reviewer handle (pass --reviewer <name> or run `review_bank.py config --reviewer <name>`)."
            )
        db_spec = resolve_dropbox_spec(args.dropbox)
        if db_spec is None:
            raise ValueError("--also-dropbox requires --dropbox DIR|ssh://..., ATMOS_REVIEW_DROPBOX, or config 'dropbox'.")
        ssh_parsed = _parse_ssh_dropbox(db_spec)
        if ssh_parsed is not None:
            host_spec, port, remote_dir, canonical = ssh_parsed
            _ssh_ensure_dir(host_spec, port, remote_dir, create_marker=False)
            remote_file = f"{remote_dir.rstrip('/')}/reviews/{reviewer}.md"
            existing_remote, existing_sha = _ssh_read_file_with_hash(host_spec, port, remote_file)
            if existing_remote is not None and existing_remote.strip():
                remote_bank = parse_bank_markdown(existing_remote, strict_headings=True)
            else:
                remote_bank = ReviewBank()
                remote_bank.ensure_canonical_features()
            ssh_dropbox_target = (
                host_spec,
                port,
                remote_file,
                f"{canonical.rstrip('/')}/reviews/{reviewer}.md",
                remote_bank,
                existing_sha,
            )
        else:
            db_dir = Path(db_spec)
            if not db_dir.is_dir():
                raise FileNotFoundError(f"Shared drop-box directory does not exist: {db_dir}")
            dropbox_file = (db_dir / "reviews" / f"{reviewer}.md").resolve()
            if dropbox_file == bank_path.resolve():
                raise ValueError("Refusing to write dropbox file onto the same path as --bank.")
            if dropbox_file.is_file():
                load_or_init_bank(dropbox_file)

    summary_text = (args.summary or "").strip()
    if not summary_text:
        if parsed_findings:
            summary_text = "; ".join(
                f"{pf['axis']}:{pf['component']}({_safe_snippet(pf['summary'])})" for pf in parsed_findings[:3]
            )
        else:
            summary_text = "Clean run (0 issues)"

    session_uid = _new_session_uid()
    with _bank_lock(bank_path):
        bank = load_or_init_bank(bank_path)
        ab_id = bank.next_ab_id()
        for nf in norm_feats:
            bank.record_feature_use(nf, reviewer, date_str)
        bank.sessions.append(
            SessionRow(
                ab_id=ab_id,
                uid=session_uid,
                date_str=date_str,
                reviewer=reviewer,
                context=(args.context or "general").strip(),
                workflow=args.workflow.strip().lower(),
                features=norm_feats,
                summary=summary_text,
                status=(args.status or "Reviewed").strip(),
            )
        )
        af_ids: list[str] = []
        for pf in parsed_findings:
            row = bank.upsert_finding(
                axis=pf["axis"],
                priority=pf["priority"],
                component=pf["component"],
                summary=pf["summary"],
                source_ab=ab_id,
                status=pf["status"],
                resolution=pf["resolution"],
                session_date=date_str,
            )
            af_ids.append(row.af_id)
        save_bank(bank_path, bank)

    dropbox_error: str | None = None
    dropbox_display: str | None = None
    if dropbox_file is not None or ssh_dropbox_target is not None:
        os_raw, os_slug = _current_os_user()
        redact_names = tuple(
            dict.fromkeys(c for c in (os_raw, os_slug) if c and c.lower() != reviewer.lower())
        )
        anon_ctx = anonymize_text((args.context or "general").strip(), redact_usernames=redact_names)
        anon_wf = anonymize_text(args.workflow.strip().lower(), redact_usernames=redact_names)
        anon_st = anonymize_text((args.status or "Reviewed").strip(), redact_usernames=redact_names)
        anon_feats = [anonymize_text(nf, redact_usernames=redact_names) for nf in norm_feats]
        if (args.summary or "").strip():
            anon_sum = anonymize_text(summary_text, redact_usernames=redact_names)
        elif parsed_findings:
            anon_sum = "; ".join(
                f"{pf['axis']}:{anonymize_text(pf['component'], redact_usernames=redact_names)}({_safe_snippet(anonymize_text(pf['summary'], redact_usernames=redact_names))})"
                for pf in parsed_findings[:3]
            )
        else:
            anon_sum = "Clean run (0 issues)"

        def _append_anon_entry(db_bank: ReviewBank) -> None:
            db_ab = db_bank.next_ab_id()
            for nf in dict.fromkeys(anon_feats):
                db_bank.record_feature_use(nf, reviewer, date_str)
            db_bank.sessions.append(
                SessionRow(
                    ab_id=db_ab,
                    uid=session_uid,
                    date_str=date_str,
                    reviewer=reviewer,
                    context=anon_ctx,
                    workflow=anon_wf,
                    features=anon_feats,
                    summary=anon_sum,
                    status=anon_st,
                )
            )
            for pf in parsed_findings:
                db_bank.upsert_finding(
                    axis=pf["axis"],
                    priority=pf["priority"],
                    component=anonymize_text(pf["component"], redact_usernames=redact_names),
                    summary=anonymize_text(pf["summary"], redact_usernames=redact_names),
                    source_ab=db_ab,
                    status=pf["status"],
                    resolution=anonymize_text(pf["resolution"], redact_usernames=redact_names),
                    session_date=date_str,
                )

        try:
            if dropbox_file is not None:
                with _bank_lock(dropbox_file):
                    db_bank = load_or_init_bank(dropbox_file)
                    _append_anon_entry(db_bank)
                    save_bank(dropbox_file, db_bank, title=f"ATMOS Reviewer Log (`{reviewer}.md`)")
                dropbox_display = str(dropbox_file)
            elif ssh_dropbox_target is not None:
                host_spec, port, remote_file, display_url, db_bank, orig_sha = ssh_dropbox_target
                _append_anon_entry(db_bank)
                _ssh_write_file(
                    host_spec,
                    port,
                    remote_file,
                    render_bank_markdown(db_bank, title=f"ATMOS Reviewer Log (`{reviewer}.md`)"),
                    expected_sha256=orig_sha,
                    expect_absent=(orig_sha is None),
                )
                dropbox_display = display_url
        except Exception as exc:  # noqa: BLE001
            dropbox_error = str(exc)

    try:
        is_default_home_bank = bank_path == (Path.home() / ".atmos" / "review-bank.md").resolve()
    except (OSError, RuntimeError):
        is_default_home_bank = False
    unshared_hint = (not args.also_dropbox) and (cfg_dropbox is not None) and is_default_home_bank
    upd_notice = _check_bundle_and_release_update(args.dropbox)
    payload = {
        "ok": dropbox_error is None,
        "bank": str(bank_path),
        "ab_id": ab_id,
        "uid": session_uid,
        "af_ids": af_ids,
        "features_logged": norm_feats,
        **({"unknown_features": unknown_feats} if unknown_feats else {}),
        **({"dropbox_file": dropbox_display} if dropbox_display and not dropbox_error else {}),
        **({"dropbox_error": dropbox_error, "recovery": "Session already saved locally; run `review_bank.py export --to-dropbox` to share without duplicating."} if dropbox_error else {}),
        **({"hint": "Shared drop-box is configured; pass --also-dropbox (or run `export --to-dropbox`) to share with the hub."} if unshared_hint else {}),
        **({"update_notice": upd_notice} if upd_notice else {}),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        af_txt = f" · findings={','.join(af_ids)}" if af_ids else ""
        db_txt = f" · synced->{PurePosixPath(dropbox_display).name if ssh_dropbox_target else Path(dropbox_display).name}" if (dropbox_display and not dropbox_error) else ""
        print(f"Logged {ab_id} [{session_uid}] ({reviewer}, {args.workflow}){af_txt}{db_txt} -> {bank_path}")
        if unknown_feats:
            print(f"WARNING: non-canonical feature name(s): {', '.join(unknown_feats)}", file=sys.stderr)
        if unshared_hint:
            print("NOTE: Shared drop-box is configured; pass --also-dropbox (or run `export --to-dropbox`) to share.", file=sys.stderr)
        if upd_notice:
            print(f"NOTE: {upd_notice}", file=sys.stderr)
        if dropbox_error:
            print(
                f"ERROR: Saved locally as {ab_id} [{session_uid}], but drop-box write failed ({dropbox_error}). "
                "Do NOT re-run `log`; run `review_bank.py export --to-dropbox` to sync by UID.",
                file=sys.stderr,
            )
    return 1 if dropbox_error else 0


def _cmd_resolve(args: argparse.Namespace) -> int:
    bank_path = resolve_bank_path(args.bank)
    if not bank_path.is_file():
        raise FileNotFoundError(f"Review bank not found: {bank_path}")
    new_status = _norm_choice(args.status, VALID_AF_STATUSES, "status")
    target = args.af_id.strip().upper()
    with _bank_lock(bank_path):
        bank = load_or_init_bank(bank_path)
        matched: FindingRow | None = None
        for f in bank.findings:
            if f.af_id.upper() == target:
                f.status = new_status
                raw_note = args.note.strip() if args.note is not None else f.resolution.strip()
                if new_status == "Fixed":
                    body = _RES_DATE_RE.sub("", raw_note).strip()
                    f.resolution = f"[{_today_str()}] {body}".strip()
                elif args.note is not None:
                    f.resolution = raw_note
                matched = f
                break
        if matched is None:
            raise ValueError(f"Finding {target!r} not found in {bank_path}")
        save_bank(bank_path, bank)
    payload = {"ok": True, "af_id": matched.af_id, "status": matched.status, "resolution": matched.resolution}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(f"Updated {matched.af_id} -> {matched.status} ({matched.resolution})")
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    bank_path = resolve_bank_path(args.bank)
    sources: list[tuple[str, str, Path | tuple[str, int | None, str]]] = []

    db_spec = resolve_dropbox_spec(args.dropbox)
    if db_spec is not None:
        ssh_parsed = _parse_ssh_dropbox(db_spec)
        if ssh_parsed is not None:
            host_spec, port, remote_dir, canonical = ssh_parsed
            for rfile in _ssh_list_md_files(host_spec, port, remote_dir):
                rname = PurePosixPath(rfile).name
                rel_r = PurePosixPath(rfile).relative_to(PurePosixPath(remote_dir))
                sources.append((f"dropbox:{rname}", f"{canonical.rstrip('/')}/{rel_r}", (host_spec, port, rfile)))
        else:
            db_dir = Path(db_spec)
            if not db_dir.is_dir():
                raise FileNotFoundError(f"Shared drop-box directory not found: {db_dir}")
            cand_rev = db_dir / "reviews"
            if cand_rev.is_dir() and (
                any(cand_rev.glob("*.md"))
                or (cand_rev / ".atmos-review-dropbox").is_file()
                or not any(db_dir.glob("*.md"))
            ):
                rev_dir = cand_rev
            else:
                rev_dir = db_dir
            for md in sorted(rev_dir.glob("*.md")):
                if md.resolve() == bank_path.resolve():
                    continue
                sources.append((f"dropbox:{md.name}", str(md), md))

    for raw_f in args.file or []:
        p = Path(raw_f).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Review file not found: {p}")
        if p == bank_path.resolve():
            continue
        sources.append((f"file:{p.name}", str(p), p))

    if db_spec is None and not (args.file or []):
        raise ValueError("No review files to sync. Pass --dropbox DIR|ssh://..., --file PATH, or configure 'dropbox'.")

    if not sources:
        payload = {
            "ok": True,
            "bank": str(bank_path),
            "sources_scanned": 0,
            "new_sessions": 0,
            "skipped_sessions": 0,
            "findings_merged": 0,
            "details": [],
            "errors": [],
        }
        if args.json:
            print(json.dumps(payload, ensure_ascii=False))
        else:
            print(f"No colleague review files found to sync into {bank_path}")
        return 0

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    with _bank_lock(bank_path):
        hub = load_or_init_bank(bank_path)
        for skey, sdisplay, src_ref in sources:
            try:
                if isinstance(src_ref, Path):
                    raw_text = src_ref.read_text(encoding="utf-8-sig")
                else:
                    h_spec, h_port, r_path = src_ref
                    fetched = _ssh_read_file(h_spec, h_port, r_path)
                    if fetched is None:
                        raise FileNotFoundError(f"Remote file disappeared during sync: {sdisplay}")
                    raw_text = fetched
                remote = parse_bank_markdown(raw_text, strict_headings=True)
                # Merge transactionally into a deep copy so a mid-file failure never leaks partial UIDs into hub
                cand = copy.deepcopy(hub)
                stats = merge_remote_bank(cand, remote, source_key=skey)
                hub = cand
                results.append(stats)
            except Exception as exc:  # noqa: BLE001
                errors.append({"file": sdisplay, "source_key": skey, "error": str(exc)})
        if results:
            save_bank(bank_path, hub)

    tot_new = sum(r["new_sessions"] for r in results)
    tot_skip = sum(r["skipped_sessions"] for r in results)
    tot_af = sum(r["findings_merged"] for r in results)
    payload = {
        "ok": len(errors) == 0,
        "bank": str(bank_path),
        "sources_scanned": len(sources),
        "new_sessions": tot_new,
        "skipped_sessions": tot_skip,
        "findings_merged": tot_af,
        "details": results,
        "errors": errors,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(
            f"Synced {len(results)}/{len(sources)} source(s) -> {bank_path}: "
            f"+{tot_new} session(s), {tot_skip} skipped, {tot_af} finding(s) merged"
        )
        for err in errors:
            print(f"ERROR [{err['file']}]: {err['error']}", file=sys.stderr)
    return 1 if errors else 0


def _cmd_report(args: argparse.Namespace) -> int:
    bank_path = resolve_bank_path(args.bank)
    if not bank_path.is_file():
        raise FileNotFoundError(f"Review bank not found: {bank_path} (run 'init' or 'log' first).")
    bank = load_or_init_bank(bank_path)
    bank.recompute_feature_statuses()
    prio_rank = {"Must": 0, "Should": 1, "Nice": 2}
    active_findings = sorted(
        [f for f in bank.findings if f.status in ("Open", "Prune-Candidate")],
        key=lambda f: (prio_rank.get(f.priority, 9), -f.count, f.af_id),
    )

    def _fdict(f: FindingRow) -> dict[str, Any]:
        return {
            "af_id": f.af_id,
            "axis": f.axis,
            "priority": f.priority,
            "status": f.status,
            "count": f.count,
            "component": f.component,
            "summary": f.summary,
            "sources": f.sources,
            "resolution": f.resolution,
        }

    open_backlog = [_fdict(f) for f in active_findings if f.axis != "Unused" and f.status == "Open"]
    unused_findings = [_fdict(f) for f in active_findings if f.axis == "Unused" or f.status == "Prune-Candidate"]
    prune_cands = [r.feature for r in bank.features.values() if r.status == "Prune-Candidate"]
    zero_use = [r.feature for r in bank.features.values() if r.uses == 0]
    reviewers = sorted({s.reviewer for s in bank.sessions})
    upd_notice = _check_bundle_and_release_update(None)
    payload = {
        "bank": str(bank_path),
        "total_sessions": len(bank.sessions),
        "reviewers": reviewers,
        "open_findings": open_backlog,
        "unused_findings": unused_findings,
        "fixed_count": sum(1 for f in bank.findings if f.status == "Fixed"),
        "prune_candidates": sorted(prune_cands),
        "zero_use_features": sorted(zero_use),
        **({"update_notice": upd_notice} if upd_notice else {}),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(
            f"ATMOS Review Bank: {len(bank.sessions)} session(s), {len(reviewers)} reviewer(s) "
            f"({', '.join(reviewers) or 'none'}) · Open={len(open_backlog)}, Unused/Prune={len(unused_findings)}, Fixed={payload['fixed_count']}"
        )
        if open_backlog:
            print("Open Backlog:")
            for f in open_backlog:
                res_txt = f" | {f['resolution']}" if f["resolution"] else ""
                print(f"  - [{f['priority']}/{f['axis']} x{f['count']}] {f['af_id']} ({f['component']}): {f['summary']}{res_txt}")
        else:
            print("Open Backlog: none")
        if unused_findings:
            print("Unused / Prune Findings:")
            for f in unused_findings:
                print(f"  - [{f['status']}/{f['axis']} x{f['count']}] {f['af_id']} ({f['component']}): {f['summary']}")
        if prune_cands:
            print(f"Prune-Candidate Features ({len(prune_cands)}): {', '.join(sorted(prune_cands))}")
        else:
            print(
                f"Zero-Use Features ({len(zero_use)}/{len(bank.features)}; "
                f"Prune-Candidate triggers at >= {PRUNE_MIN_SESSIONS} sessions): {', '.join(sorted(zero_use)[:10])}"
                + (" ..." if len(zero_use) > 10 else "")
            )
        if upd_notice:
            print(f"NOTE: {upd_notice}", file=sys.stderr)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    bank_path = resolve_bank_path(args.bank)
    if not bank_path.is_file():
        raise FileNotFoundError(f"Review bank not found: {bank_path} (run 'init' or 'log' first).")
    bank = load_or_init_bank(bank_path)
    reviewer, rev_explicit = resolve_reviewer(args.reviewer, anonymize_fallback=bool(args.anonymize))
    out_bank = anonymize_bank(bank, explicit_reviewer=(reviewer if rev_explicit else None)) if args.anonymize else bank

    if args.to_dropbox:
        if not rev_explicit:
            raise ValueError(
                "--to-dropbox requires an explicit reviewer handle (pass --reviewer <name> or run `review_bank.py config --reviewer <name>`)."
            )
        db_spec = resolve_dropbox_spec(args.dropbox)
        if db_spec is None:
            raise ValueError("--to-dropbox requires --dropbox DIR|ssh://..., ATMOS_REVIEW_DROPBOX, or config 'dropbox'.")
        ssh_parsed = _parse_ssh_dropbox(db_spec)
        if ssh_parsed is not None:
            host_spec, port, remote_dir, canonical = ssh_parsed
            _ssh_ensure_dir(host_spec, port, remote_dir, create_marker=False)
            remote_file = f"{remote_dir.rstrip('/')}/reviews/{reviewer}.md"
            raw_remote, orig_sha = _ssh_read_file_with_hash(host_spec, port, remote_file)
            db_bank = (
                parse_bank_markdown(raw_remote, strict_headings=True)
                if (raw_remote is not None and raw_remote.strip())
                else ReviewBank()
            )
            db_bank.ensure_canonical_features()
            stats = merge_remote_bank(db_bank, out_bank, source_key=f"export:{reviewer}")
            _ssh_write_file(
                host_spec,
                port,
                remote_file,
                render_bank_markdown(db_bank, title=f"ATMOS Reviewer Log (`{reviewer}.md`)"),
                expected_sha256=orig_sha,
                expect_absent=(orig_sha is None),
            )
            out_display = f"{canonical.rstrip('/')}/reviews/{reviewer}.md"
        else:
            db_dir = Path(db_spec)
            if not db_dir.is_dir():
                raise FileNotFoundError(f"Shared drop-box directory does not exist: {db_dir}")
            out_path = (db_dir / "reviews" / f"{reviewer}.md").resolve()
            if out_path == bank_path.resolve():
                raise ValueError("Refusing to overwrite source --bank with --to-dropbox output.")
            with _bank_lock(out_path):
                db_bank = load_or_init_bank(out_path)
                stats = merge_remote_bank(db_bank, out_bank, source_key=f"export:{reviewer}")
                save_bank(out_path, db_bank, title=f"ATMOS Reviewer Log (`{reviewer}.md`)")
            out_display = str(out_path)
        if args.json:
            print(
                json.dumps(
                    {"ok": True, "out": out_display, "anonymized": bool(args.anonymize), **stats},
                    ensure_ascii=False,
                )
            )
        else:
            print(
                f"Exported review log -> {out_display} (+{stats['new_sessions']} new, {stats['skipped_sessions']} existing, "
                f"anonymized={bool(args.anonymize)})"
            )
        return 0

    title = f"ATMOS Reviewer Export (`{reviewer}.md`)"
    md = render_bank_markdown(out_bank, title=title)
    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        if out_path == bank_path.resolve():
            raise ValueError("Refusing to overwrite source --bank with --out.")
        _atomic_write_text(out_path, md)
        if args.json:
            print(json.dumps({"ok": True, "out": str(out_path), "anonymized": bool(args.anonymize)}, ensure_ascii=False))
        else:
            print(f"Exported review log -> {out_path} (anonymized={bool(args.anonymize)})")
    else:
        print(md)
    return 0


def _cmd_export_bundle(args: argparse.Namespace) -> int:
    res = export_colleague_bundle(
        Path(args.out),
        default_dropbox=args.default_dropbox,
        default_ssh_remote=args.default_ssh_remote,
        default_ssh_host_hint=args.default_ssh_host_hint,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(f"Exported colleague skill bundle -> {res['bundle']} ({len(res['files'])} files, {res['bytes']} B)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="review_bank.py", description="ATMOS Review Bank CLI (zero-dependency stdlib)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize an ATMOS review bank Markdown file")
    p_init.add_argument("--bank", default=None, help="Review bank .md path")
    p_init.add_argument("--json", action="store_true")
    p_init.set_defaults(func=_cmd_init)

    p_cfg = sub.add_parser("config", help="Show or update ~/.atmos/review_config.json")
    p_cfg.add_argument("--bank", default=None, help="Default review bank path (pass --bank= to clear)")
    p_cfg.add_argument("--dropbox", default=None, help="Existing shared OneDrive/Google Drive drop-box dir (pass --dropbox= to clear)")
    p_cfg.add_argument("--reviewer", default=None, help="Reviewer handle (Unicode letters/digits/-/_; pass --reviewer= to clear)")
    p_cfg.add_argument("--json", action="store_true")
    p_cfg.set_defaults(func=_cmd_config)

    p_log = sub.add_parser("log", help="Log an ATMOS dogfooding session, feature uses, and 4-axis findings")
    p_log.add_argument("--bank", default=None)
    p_log.add_argument("--dropbox", default=None)
    p_log.add_argument("--reviewer", default=None)
    p_log.add_argument("--date", default=None, help="YYYY-MM-DD (default: today)")
    p_log.add_argument("--context", default="general", help="Project/system context label")
    p_log.add_argument("--workflow", required=True, help="Workflow area (build|look|compose|render|inspect|mcp|gui|audit)")
    p_log.add_argument("--features", action="append", default=[], help="Comma-separated ATMOS features used (repeatable)")
    p_log.add_argument("--summary", default="", help="1-line session outcome summary")
    p_log.add_argument("--status", default="Reviewed", help="Session status (Reviewed|Fixed|Blocked)")
    p_log.add_argument(
        "--finding",
        action="append",
        default=[],
        help="Finding 'Axis|Priority|Component|Summary[|Status[|Resolution]]' (escape literal pipes as \\|)",
    )
    p_log.add_argument("--also-dropbox", action="store_true", help="Also append anonymized entry to <dropbox>/reviews/<reviewer>.md")
    p_log.add_argument("--json", action="store_true")
    p_log.set_defaults(func=_cmd_log)

    p_res = sub.add_parser("resolve", help="Update status/resolution of an existing AF-* finding")
    p_res.add_argument("--bank", default=None)
    p_res.add_argument("--af-id", required=True, help="Finding ID (e.g. AF-01)")
    p_res.add_argument("--status", required=True, choices=VALID_AF_STATUSES)
    p_res.add_argument("--note", default=None, help="Resolution note (e.g. PR #191)")
    p_res.add_argument("--json", action="store_true")
    p_res.set_defaults(func=_cmd_resolve)

    p_sync = sub.add_parser("sync", help="Idempotently merge colleague reviews/*.md files into the central hub by session UID")
    p_sync.add_argument("--bank", default=None)
    p_sync.add_argument("--dropbox", default=None, help="Shared folder containing reviews/*.md (or *.md directly)")
    p_sync.add_argument("--file", action="append", default=[], help="Explicit colleague review .md file (repeatable)")
    p_sync.add_argument("--json", action="store_true")
    p_sync.set_defaults(func=_cmd_sync)

    p_rep = sub.add_parser("report", help="Print prioritized Open backlog and Unused / Prune-Candidate features")
    p_rep.add_argument("--bank", default=None)
    p_rep.add_argument("--json", action="store_true")
    p_rep.set_defaults(func=_cmd_report)

    p_exp = sub.add_parser("export", help="Export review bank (anonymized by default) to stdout, file, or shared dropbox")
    p_exp.add_argument("--bank", default=None)
    p_exp.add_argument("--dropbox", default=None)
    p_exp.add_argument("--reviewer", default=None)
    p_exp.add_argument("--out", default=None, help="Output .md path")
    p_exp.add_argument("--to-dropbox", action="store_true", help="Merge anonymized sessions by UID into <dropbox>/reviews/<reviewer>.md")
    p_exp.add_argument("--anonymize", dest="anonymize", action="store_true", default=True)
    p_exp.add_argument("--no-anonymize", dest="anonymize", action="store_false")
    p_exp.add_argument("--json", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    p_bun = sub.add_parser("export-bundle", help="Export a standalone colleague install bundle (.zip + install.py/.ps1/.sh)")
    p_bun.add_argument("-o", "--out", default="atmos-review-bundle.zip", help="Output .zip path (default: atmos-review-bundle.zip)")
    p_bun.add_argument("--default-dropbox", default=None, help="Optional shared folder or ssh://... prefilled in install.py (home paths collapse to ~/...)")
    p_bun.add_argument("--default-ssh-remote", default=None, help="Optional remote POSIX path on a shared SSH server for auto-discovery when local/SMB mount is absent")
    p_bun.add_argument("--default-ssh-host-hint", default=None, help="Optional HostName/IP hint matched against ~/.ssh/config during bundle install SSH auto-discovery")
    p_bun.add_argument("--json", action="store_true")
    p_bun.set_defaults(func=_cmd_export_bundle)

    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
