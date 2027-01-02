"""Non-blocking release update checker and skill-sync helpers for ATMOS Studio.

# INVARIANTS
# - Dependencies: Python 3.10+ standard library only (zero third-party imports; safe for CLI, MCP, GUI).
# - Non-intrusive & offline-safe: network checks use a short timeout (<= 2.0s by default), cache results
#   for 24 hours in `~/.atmos/update_check.json` (1-hour negative backoff when offline), and fail closed/silent
#   on network or filesystem errors so headless HPC/container runs never hang or crash.
# - Stream hygiene: never writes to `stdout` (preserving `--json` CLI pipelines and MCP JSON-RPC framing).
# - Test & CI isolation: automatic checks are disabled under `CI`, `ATMOS_NO_UPDATE_CHECK=1`, `unittest`,
#   and `pytest` unless `explicit=True` or `ATMOS_FORCE_UPDATE_CHECK=1`.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request

from atmos_studio import __version__ as ATMOS_VERSION

GITHUB_LATEST_RELEASE_API = "https://api.github.com/repos/polar2251/atmos-studio/releases/latest"
PYPI_JSON_API = "https://pypi.org/pypi/atmos-studio/json"
GITHUB_RELEASES_URL = "https://github.com/polar2251/atmos-studio/releases/latest"
ALLOWED_RELEASE_URL_PREFIX = "https://github.com/polar2251/atmos-studio/"

CACHE_TTL_SECONDS = 86400.0
ERROR_BACKOFF_SECONDS = 3600.0

_SEMVER_STRICT_RE = re.compile(r"^[vV]?(\d+)\.(\d+)\.(\d+)$")
_LOG = logging.getLogger(__name__)
_WARM_LOCK = threading.Lock()
_WARM_IN_FLIGHT = False


def parse_semver(raw: str | None) -> tuple[int, int, int] | None:
    """Parse a stable ``X.Y.Z`` (or ``vX.Y.Z``) version into a 3-int tuple; reject pre-releases."""
    text = (raw or "").strip()
    m = _SEMVER_STRICT_RE.match(text)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def normalize_version_str(raw: str | None) -> str | None:
    tup = parse_semver(raw)
    if tup is None:
        return None
    return f"{tup[0]}.{tup[1]}.{tup[2]}"


def is_newer_version(candidate: str | None, current: str | None) -> bool:
    cand_t = parse_semver(candidate)
    curr_t = parse_semver(current)
    if cand_t is None or curr_t is None:
        return False
    return cand_t > curr_t


def is_frozen_binary() -> bool:
    """Return True when running inside a PyInstaller standalone `.exe` / `.app` bundle."""
    return bool(getattr(sys, "frozen", False))


def detect_install_kind(pkg_root: Path | None = None) -> str:
    """Classify runtime installation as ``'frozen'``, ``'editable'`` (git checkout), or ``'pip'``."""
    if is_frozen_binary():
        return "frozen"
    root = pkg_root if pkg_root is not None else Path(__file__).resolve().parents[2]
    try:
        if (root / ".git").exists():
            return "editable"
    except OSError:
        pass
    return "pip"


def detect_installed_agent_skills(home_dir: Path | None = None) -> dict[str, Any]:
    """Inspect which agent skill targets (`antigravity`, `claude`, `codex`) and `atmos-review` exist."""
    try:
        base_home = Path(home_dir).expanduser().resolve() if home_dir is not None else Path.home()
    except (OSError, RuntimeError):
        return {"targets": [], "review_targets": [], "with_review": False, "any_installed": False}
    layout = (
        ("antigravity", base_home / ".gemini" / "config" / "plugins" / "atmos-studio" / "skills"),
        ("claude", base_home / ".claude" / "skills"),
        ("codex", base_home / ".codex" / "skills"),
    )
    targets: list[str] = []
    review_targets: list[str] = []
    for name, skills_root in layout:
        try:
            has_atmos = (skills_root / "atmos" / "SKILL.md").is_file()
        except OSError:
            has_atmos = False
        try:
            has_review = (skills_root / "atmos-review" / "SKILL.md").is_file()
        except OSError:
            has_review = False
        if has_atmos or has_review:
            targets.append(name)
        if has_review:
            review_targets.append(name)
    return {
        "targets": targets,
        "review_targets": review_targets,
        "with_review": bool(review_targets),
        "any_installed": bool(targets),
    }


def update_cache_path() -> Path | None:
    override = os.environ.get("ATMOS_UPDATE_CACHE", "").strip()
    try:
        if override:
            return Path(override).expanduser()
        return Path.home() / ".atmos" / "update_check.json"
    except (OSError, RuntimeError):
        return None


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def is_update_check_disabled(*, explicit: bool = False) -> bool:
    if explicit:
        return False
    if _truthy_env("ATMOS_FORCE_UPDATE_CHECK"):
        return False
    if _truthy_env("ATMOS_NO_UPDATE_CHECK") or _truthy_env("CI"):
        return True
    return "unittest" in sys.modules or "pytest" in sys.modules


def _finite_ts(raw: Any) -> float:
    try:
        val = float(raw or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return val if math.isfinite(val) and val > 0.0 else 0.0


def load_update_cache() -> dict[str, Any]:
    path = update_cache_path()
    if path is None:
        return {}
    try:
        if not path.is_file():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, RuntimeError, ValueError):
        return {}


def save_update_cache(payload: dict[str, Any]) -> None:
    path = update_cache_path()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        tmp_p = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            os.replace(str(tmp_p), str(path))
        except Exception:
            try:
                tmp_p.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    except (OSError, RuntimeError):
        pass


def _sanitize_release_url(raw_url: Any) -> str:
    if isinstance(raw_url, str) and raw_url.startswith(ALLOWED_RELEASE_URL_PREFIX):
        return raw_url.strip()
    return GITHUB_RELEASES_URL


def _fetch_latest_release(current_version: str, *, timeout_s: float = 1.8) -> dict[str, Any]:
    deadline = time.monotonic() + max(0.2, float(timeout_s))
    headers_gh = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"atmos-studio/{current_version}",
    }
    gh_err: Exception | None = None
    try:
        gh_timeout = max(0.2, deadline - time.monotonic())
        req = urllib.request.Request(GITHUB_LATEST_RELEASE_API, headers=headers_gh)
        with urllib.request.urlopen(req, timeout=gh_timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, dict) and not data.get("draft") and not data.get("prerelease"):
            ver = normalize_version_str(str(data.get("tag_name") or ""))
            if ver is not None:
                return {
                    "latest_version": ver,
                    "release_url": _sanitize_release_url(data.get("html_url")),
                    "published_at": str(data.get("published_at") or ""),
                    "source": "github",
                }
        raise ValueError("GitHub latest release did not return a stable SemVer tag.")
    except Exception as exc:  # noqa: BLE001
        gh_err = exc

    # Fallback to PyPI JSON metadata within remaining wall-time budget
    pypi_err: Exception | None = None
    rem = deadline - time.monotonic()
    if rem >= 0.15:
        try:
            req_pypi = urllib.request.Request(
                PYPI_JSON_API,
                headers={"Accept": "application/json", "User-Agent": f"atmos-studio/{current_version}"},
            )
            with urllib.request.urlopen(req_pypi, timeout=rem) as resp:
                pdata = json.loads(resp.read().decode("utf-8"))
            info = pdata.get("info") if isinstance(pdata, dict) else None
            ver = normalize_version_str(str(info.get("version") or "")) if isinstance(info, dict) else None
            if ver is not None:
                return {
                    "latest_version": ver,
                    "release_url": GITHUB_RELEASES_URL,
                    "published_at": "",
                    "source": "pypi",
                }
            raise ValueError("PyPI JSON metadata did not contain a stable SemVer version.")
        except Exception as exc_p:  # noqa: BLE001
            pypi_err = exc_p
            _LOG.debug("PyPI release fallback failed: %s", exc_p)
    else:
        pypi_err = TimeoutError("Wall-time budget exhausted after GitHub check.")

    raise RuntimeError(f"Could not query latest ATMOS release (github: {gh_err}; pypi: {pypi_err})") from (pypi_err or gh_err)


def _build_status_dict(cache: dict[str, Any], current_version: str, *, checked: bool) -> dict[str, Any]:
    is_err = bool(cache.get("error"))
    latest = None if is_err else normalize_version_str(str(cache.get("latest_version") or ""))
    rel_url = _sanitize_release_url(cache.get("release_url"))
    return {
        "checked": checked,
        "disabled": False,
        "current_version": current_version,
        "latest_version": latest,
        "update_available": False if is_err else is_newer_version(latest, current_version),
        "release_url": rel_url,
        "published_at": "" if is_err else str(cache.get("published_at") or ""),
        "source": "" if is_err else str(cache.get("source") or ""),
        **({"error": str(cache["error_message"])} if is_err and cache.get("error_message") else {}),
    }


def peek_cached_update(*, current_version: str | None = None, now_ts: float | None = None) -> dict[str, Any] | None:
    """Read fresh cached update status from disk without performing any network I/O (0 ms for MCP/CLI)."""
    cur_ver = current_version or str(ATMOS_VERSION)
    if is_update_check_disabled(explicit=False):
        return None
    cache = load_update_cache()
    if not cache:
        return None
    checked_at = _finite_ts(cache.get("checked_at"))
    if checked_at <= 0.0:
        return None
    now = now_ts if now_ts is not None else time.time()
    age = now - checked_at
    ttl = ERROR_BACKOFF_SECONDS if cache.get("error") else CACHE_TTL_SECONDS
    if age < 0.0 or age >= ttl:
        return None
    if cache.get("error"):
        return _build_status_dict(cache, cur_ver, checked=False)
    latest = normalize_version_str(str(cache.get("latest_version") or ""))
    if latest is None:
        return None
    return _build_status_dict(cache, cur_ver, checked=False)


def check_for_update(
    *,
    current_version: str | None = None,
    force: bool = False,
    explicit: bool = False,
    timeout_s: float = 1.8,
) -> dict[str, Any]:
    """Query latest stable ATMOS release using the 24-hour local cache (1-hour offline backoff)."""
    cur_ver = current_version or str(ATMOS_VERSION)
    if is_update_check_disabled(explicit=explicit):
        return {
            "checked": False,
            "disabled": True,
            "current_version": cur_ver,
            "latest_version": None,
            "update_available": False,
            "release_url": GITHUB_RELEASES_URL,
            "published_at": "",
            "source": "",
        }

    now = time.time()
    cache = load_update_cache()
    checked_at = _finite_ts(cache.get("checked_at"))

    if not force and checked_at > 0.0:
        age = now - checked_at
        if 0.0 <= age < CACHE_TTL_SECONDS and not cache.get("error") and normalize_version_str(str(cache.get("latest_version") or "")):
            return _build_status_dict(cache, cur_ver, checked=False)
        if 0.0 <= age < ERROR_BACKOFF_SECONDS and cache.get("error"):
            return _build_status_dict(cache, cur_ver, checked=False)

    try:
        fetched = _fetch_latest_release(cur_ver, timeout_s=timeout_s)
        updated_cache: dict[str, Any] = {
            **cache,
            **fetched,
            "checked_at": now,
            "error": False,
            "error_message": "",
        }
        save_update_cache(updated_cache)
        return _build_status_dict(updated_cache, cur_ver, checked=True)
    except Exception as exc:  # noqa: BLE001
        err_cache: dict[str, Any] = {
            **cache,
            "checked_at": now,
            "error": True,
            "error_message": str(exc),
        }
        save_update_cache(err_cache)
        return _build_status_dict(err_cache, cur_ver, checked=False)


def format_update_notice(info: dict[str, Any]) -> str:
    """Format a concise 1-line update notification tailored to frozen vs pip/uv installs."""
    latest = info.get("latest_version") or ""
    current = info.get("current_version") or str(ATMOS_VERSION)
    rel_url = _sanitize_release_url(info.get("release_url"))
    if is_frozen_binary():
        return f"ATMOS v{latest} is available (current: v{current}). Download the latest installer: {rel_url}"
    return f"ATMOS v{latest} is available (current: v{current}). Run 'atmos update' to upgrade package & agent skills ({rel_url})."


def warm_update_cache_async(*, timeout_s: float = 1.8) -> None:
    """Refresh `~/.atmos/update_check.json` on a single background daemon thread when stale."""
    global _WARM_IN_FLIGHT
    if is_update_check_disabled(explicit=False):
        return
    if peek_cached_update() is not None:
        return
    with _WARM_LOCK:
        if _WARM_IN_FLIGHT:
            return
        _WARM_IN_FLIGHT = True

    def _worker() -> None:
        global _WARM_IN_FLIGHT
        try:
            check_for_update(force=False, explicit=False, timeout_s=timeout_s)
        except Exception as exc:  # noqa: BLE001
            _LOG.debug("Background update check skipped: %s", exc)
        finally:
            with _WARM_LOCK:
                _WARM_IN_FLIGHT = False

    threading.Thread(target=_worker, name="atmos-update-check", daemon=True).start()


def maybe_emit_cli_update_notice(*, stream: Any = None, now_ts: float | None = None) -> str | None:
    """Emit at most one 1-line `stderr` update notice per 24 hours on interactive TTY CLI runs (0 ms non-blocking)."""
    if is_update_check_disabled(explicit=False):
        return None
    out = stream if stream is not None else sys.stderr
    isatty_fn = getattr(out, "isatty", None)
    if not callable(isatty_fn) or not isatty_fn():
        return None

    now = now_ts if now_ts is not None else time.time()
    info = peek_cached_update(now_ts=now)
    if info is None or not info.get("update_available"):
        return None
    latest = str(info.get("latest_version") or "")
    if not latest:
        return None

    cache = load_update_cache()
    notified_at = _finite_ts(cache.get("notified_cli_at"))
    if cache.get("notified_cli_version") == latest and notified_at > 0.0 and 0.0 <= (now - notified_at) < CACHE_TTL_SECONDS:
        return None

    cache["notified_cli_version"] = latest
    cache["notified_cli_at"] = now
    save_update_cache(cache)

    notice = format_update_notice(info)
    try:
        out.write(f"\n[ATMOS] {notice}\n")
        out.flush()
    except OSError:
        pass
    return notice
