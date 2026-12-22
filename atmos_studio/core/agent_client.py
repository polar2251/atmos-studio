"""Studio Agent backend engine (Google Gemini, ChatGPT Codex CLI, Claude Code CLI)."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
try:
    import tomllib  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]
from typing import Any
import urllib.error
import urllib.request

from atmos_studio.core.agent_context import build_compact_studio_prompt
from atmos_studio.elements import normalize_atom_style_name, parse_atom_spec_assignments


_SKILL_CACHE: str | None = None

_GEMINI_FREE_DEFAULTS: list[str] = [
    "gemini-flash-latest",
    "gemini-4-hydrogen",
]
_GEMINI_FREE_EXTRA_DEFAULTS: list[str] = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-flash-lite-latest",
]
_GEMINI_KEY_FREE_TIER_CACHE: dict[str, bool] = {}


def clear_gemini_tier_cache() -> None:
    """Clear cached Gemini API key tier detection results."""
    _GEMINI_KEY_FREE_TIER_CACHE.clear()


@dataclass
class AiProviderInfo:
    """Discovered Studio Agent backend (Google Gemini, ChatGPT Codex CLI, or Claude Code CLI)."""

    id: str  # "gemini" | "codex" | "claude"
    label: str
    executable: str = ""
    installed: bool = False
    supports_image: bool = False
    login_cmd: list[str] = field(default_factory=list)
    install_hint: str = ""
    default_model: str = ""
    authenticated: bool = False
    auth_detail: str = ""
    free_tier: bool = True
    auth_kind: str = "cli"  # "cli" | "hybrid"
    key_url: str = ""
    available_models: list[str] = field(default_factory=list)
    extra_models: list[str] = field(default_factory=list)
    quota_hint: str = ""


def _ai_keys_file() -> Path:
    return Path.home() / ".atmos" / "ai_keys.json"


def load_saved_ai_keys() -> dict[str, str]:
    """Load user-saved free-tier API keys from ``~/.atmos/ai_keys.json``."""
    kf = _ai_keys_file()
    if not kf.is_file():
        return {}
    try:
        raw = json.loads(kf.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k).strip(): str(v).strip() for k, v in raw.items() if str(v or "").strip()}
    except Exception:
        pass
    return {}


def save_ai_key(provider_id: str, api_key: str) -> None:
    """Persist (or remove when blank) a provider's free API key locally under ``~/.atmos``."""
    pid = str(provider_id or "").strip().lower()
    if not pid:
        return
    keys = load_saved_ai_keys()
    val = str(api_key or "").strip()
    if val:
        keys[pid] = val
    else:
        keys.pop(pid, None)
    kf = _ai_keys_file()
    kf.parent.mkdir(parents=True, exist_ok=True)
    kf.write_text(json.dumps(keys, indent=2), encoding="utf-8")
    try:
        os.chmod(kf, 0o600)
    except OSError:
        pass
    if pid == "gemini":
        clear_gemini_tier_cache()


def _resolve_provider_api_key(provider_id: str) -> str:
    pid = str(provider_id or "").strip().lower()
    if pid == "gemini":
        env_key = os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
        return env_key or load_saved_ai_keys().get("gemini", "")
    return load_saved_ai_keys().get(pid, "")


def _subprocess_no_window_kwargs() -> dict[str, int]:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return {"creationflags": flags} if flags else {}


def _latest_glob_match(patterns: list[str]) -> str:
    matches: list[Path] = []
    for pat in patterns:
        for raw in glob.glob(pat):
            p = Path(raw)
            if p.is_file():
                matches.append(p)
    if not matches:
        return ""
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(matches[0])


def _dedup_models(items: list[str], ensure_auto: bool = True) -> list[str]:
    out: list[str] = ["auto"] if ensure_auto else []
    seen: set[str] = {"auto"} if ensure_auto else set()
    for raw in items:
        s = str(raw or "").strip()
        if not s or s.lower() in ("none", "null") or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _discover_codex_model_groups() -> tuple[list[str], list[str]]:
    """Return ``(primary_models, extra_models)`` for Codex CLI (2 latest primary + hidden extras)."""
    found: list[str] = []
    codex_dir = Path.home() / ".codex"
    cfg_path = codex_dir / "config.toml"
    cfg_model = ""
    if cfg_path.is_file():
        try:
            raw_txt = cfg_path.read_text(encoding="utf-8", errors="ignore")
            if tomllib is not None:
                parsed = tomllib.loads(raw_txt)
                if isinstance(parsed, dict) and parsed.get("model"):
                    cfg_model = str(parsed["model"]).strip()
            else:
                m = re.search(r'(?m)^\s*model\s*=\s*["\']([^"\']+)["\']', raw_txt)
                if m:
                    cfg_model = m.group(1).strip()
        except Exception:
            pass
    weak_tokens = ("codex-mini", "4o-mini", "3.5", "o1-mini", "o3-mini")
    legacy_prefixes = ("gpt-5.", "gpt-6.0", "gpt-6.1-sol", "gpt-6-astra", "gpt-6-sol")

    def _is_current_codex_model(slug: str, desc: str = "") -> bool:
        low = slug.lower()
        dlow = desc.strip().lower()
        if any(w in low for w in weak_tokens):
            return False
        if dlow.startswith(("legacy", "previous generation")):
            return False
        if low.startswith(legacy_prefixes):
            return False
        return True

    if cfg_model and _is_current_codex_model(cfg_model):
        found.append(cfg_model)

    cache_path = codex_dir / "models_cache.json"
    if cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8", errors="replace"))
            raw_list = data.get("models", []) if isinstance(data, dict) else []
            entries: list[tuple[int, str]] = []
            for idx, item in enumerate(raw_list):
                if not isinstance(item, dict):
                    continue
                slug = str(item.get("slug") or item.get("id") or "").strip()
                if not slug:
                    continue
                vis = str(item.get("visibility") or "list").strip().lower()
                if vis == "hide" and slug != cfg_model:
                    continue
                desc = str(item.get("description") or "")
                if slug != cfg_model and not _is_current_codex_model(slug, desc):
                    continue
                if slug == cfg_model and not _is_current_codex_model(slug, ""):
                    continue
                prio = item.get("priority")
                sort_key = int(prio) if isinstance(prio, int) else (1000 + idx)
                entries.append((sort_key, slug))
            entries.sort(key=lambda pair: pair[0])
            found.extend(slug for _, slug in entries)
        except Exception:
            pass

    clean = _dedup_models(found, ensure_auto=False)
    primary: list[str] = []
    for preferred in ("gpt-6.2-sol", "gpt-6.2-astra"):
        if preferred in clean and preferred not in primary:
            primary.append(preferred)
    for m in clean:
        if len(primary) >= 2:
            break
        if m not in primary:
            primary.append(m)
    for fallback in ("gpt-6.2-sol", "gpt-6.2-astra"):
        if len(primary) >= 2:
            break
        if fallback not in primary:
            primary.append(fallback)
    extras = _dedup_models([m for m in clean if m not in primary] + ["auto"], ensure_auto=False)
    return primary[:2], extras


def _discover_codex_models() -> list[str]:
    """Return the primary Codex CLI models shown in the main selector."""
    return _discover_codex_model_groups()[0]


def _discover_claude_model_groups() -> tuple[list[str], list[str]]:
    """Return ``(primary_models, extra_models)`` for Claude Code CLI."""
    primary = ["sonnet", "opus"]
    extras_raw: list[str] = []
    skip_tokens = ("haiku", "claude-2", "claude-3")
    cfg_path = Path.home() / ".claude" / "settings.json"
    if cfg_path.is_file():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(data, dict):
                candidates: list[str] = []
                if isinstance(data.get("model"), str) and data["model"].strip():
                    candidates.append(data["model"].strip())
                ms = data.get("modelSettings")
                if isinstance(ms, dict):
                    candidates.extend(str(k).strip() for k in ms.keys() if str(k).strip())
                for cand in candidates:
                    low = cand.lower()
                    if low in ("sonnet", "opus", "auto") or any(tok in low for tok in skip_tokens):
                        continue
                    extras_raw.append(cand)
        except Exception:
            pass
    extras_raw.append("auto")
    return primary, _dedup_models(extras_raw, ensure_auto=False)


def _discover_claude_models() -> list[str]:
    """Return the primary Claude Code CLI models shown in the main selector."""
    return _discover_claude_model_groups()[0]


_GEMINI_SKIP_TOKENS = (
    "embedding",
    "aqa",
    "imagen",
    "veo",
    "tts",
    "audio",
    "robotics",
    "-8b",
    "gemma",
    "learnlm",
    "lyria",
    "-image",
    "nano-banana",
    "transcribe",
    "computer-use",
    "customtools",
    "omni",
    "gemini-1.",
    "gemini-2.0",
    "gemini-2.5",
    "gemini-3-flash",
    "gemini-3.0",
    "gemini-3.1-",
    "gemini-3.5-",
    "gemini-3.6-",
)
_GEMINI_PAID_ONLY_TOKENS = (
    "-pro",
    "pro-",
    "ultra",
    "-argon",
    "-carbon",
    "-neon",
    "deep-research",
)
_GEMINI_FREE_PRIORITY = [
    "gemini-flash-latest",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-flash-lite-latest",
]
_GEMINI_PAID_PRIORITY = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-argon",
    "gemini-3.8-flash",
    "gemini-pro-latest",
    "gemini-3.7-flash",
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
]
_GEMINI_FREE_PRIMARY_SLOTS = (
    ("gemini-flash-latest", "gemini-3.8-flash", "gemini-3.7-flash"),
    ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-flash-lite-latest"),
)
_GEMINI_PAID_PRIMARY_SLOTS = (
    ("gemini-4-hydrogen", "gemini-3.8-flash", "gemini-flash-latest"),
    ("gemini-4-neon", "gemini-4-carbon", "gemini-4-argon", "gemini-pro-latest"),
)


def _is_chat_gemini_model(name: str) -> bool:
    """Return True for active general-purpose Gemini chat/text-multimodal model IDs."""
    low = str(name or "").strip().lower()
    return "gemini" in low and not any(tok in low for tok in _GEMINI_SKIP_TOKENS)


def _is_gemini_free_tier_model(name: str) -> bool:
    """Return True when ``name`` belongs to Gemini free-tier eligible model families."""
    if not _is_chat_gemini_model(name):
        return False
    low = str(name or "").strip().lower()
    if any(tok in low for tok in _GEMINI_PAID_ONLY_TOKENS):
        return False
    return ("flash" in low) or low == "gemini-4-hydrogen" or low.startswith("gemini-4-hydrogen-")


def _is_free_tier_zero_quota_error(err_text: str) -> bool:
    """Return True when Gemini API returns a Free Tier ``limit: 0`` quota error."""
    low = str(err_text or "").lower()
    return ("free_tier" in low or "free tier" in low) and "limit: 0" in low


def _detect_gemini_api_is_free_tier(
    api_key: str,
    paid_candidates: list[str] | None = None,
    timeout_s: float = 2.5,
) -> bool:
    """Check whether a Google AI Studio key is Free Tier (cached per key hash)."""
    if not api_key:
        return True
    key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cached = _GEMINI_KEY_FREE_TIER_CACHE.get(key_hash)
    if cached is not None:
        return cached

    cands = [str(m).strip() for m in (paid_candidates or []) if str(m).strip()]
    sentinel = ""
    for preferred in ("gemini-4-argon", "gemini-3.1-pro-preview", "gemini-pro-latest"):
        if preferred in cands:
            sentinel = preferred
            break
    if not sentinel:
        sentinel = cands[0] if cands else "gemini-4-argon"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{sentinel}:generateContent"
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": "."}]}],
            "generationConfig": {"maxOutputTokens": 1},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) == 200:
                _GEMINI_KEY_FREE_TIER_CACHE[key_hash] = False
                return False
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        if exc.code == 429 and _is_free_tier_zero_quota_error(err_body):
            _GEMINI_KEY_FREE_TIER_CACHE[key_hash] = True
            return True
        return True
    except Exception:
        return True
    return True


def _sort_gemini_models(models: list[str], *, free_only: bool) -> list[str]:
    """Deduplicate stable/preview pairs and order models with recommended choices first."""
    deduped = _dedup_models(models, ensure_auto=False)
    model_set = set(deduped)
    filtered = [
        m for m in deduped
        if not (m.endswith("-preview") and m.removesuffix("-preview") in model_set)
    ]
    prio = _GEMINI_FREE_PRIORITY if free_only else _GEMINI_PAID_PRIORITY
    prio_rank = {name: idx for idx, name in enumerate(prio)}
    head = [m for m in prio if m in filtered]
    tail = sorted(
        (m for m in filtered if m not in prio_rank),
        key=lambda m: (m.endswith("-preview"), not m.endswith("-latest"), m),
        reverse=False,
    )
    return head + tail


def _split_gemini_models(models: list[str], *, free_only: bool) -> tuple[list[str], list[str]]:
    """Split sorted Gemini models into 2 primary (Fast + Accurate) and hidden extra choices."""
    ordered = _sort_gemini_models(models, free_only=free_only)
    if not ordered:
        return [], []
    slots = _GEMINI_FREE_PRIMARY_SLOTS if free_only else _GEMINI_PAID_PRIMARY_SLOTS
    primary: list[str] = []
    for candidates in slots:
        chosen = next((c for c in candidates if c in ordered and c not in primary), "")
        if chosen:
            primary.append(chosen)
    for m in ordered:
        if len(primary) >= 2:
            break
        if m not in primary:
            primary.append(m)
    extra = [m for m in ordered if m not in primary]
    return primary[:2], extra


def _probe_gemini_api_model_groups(
    api_key: str,
    timeout_s: float = 2.5,
    free_only: bool | None = None,
) -> tuple[list[str], list[str]]:
    defaults = list(_GEMINI_FREE_DEFAULTS)
    extra_defaults = list(_GEMINI_FREE_EXTRA_DEFAULTS)
    if not api_key:
        return defaults, extra_defaults
    try:
        req = urllib.request.Request(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) != 200:
                return defaults, extra_defaults
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        clean: list[str] = []
        for entry in payload.get("models", []):
            if not isinstance(entry, dict):
                continue
            methods = entry.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            name = str(entry.get("name") or "").removeprefix("models/").strip()
            if _is_chat_gemini_model(name):
                clean.append(name)
        if not clean:
            return defaults, extra_defaults

        if free_only is not None:
            is_free = bool(free_only)
        else:
            paid_cands = [m for m in clean if not _is_gemini_free_tier_model(m)]
            is_free = _detect_gemini_api_is_free_tier(api_key, paid_cands, timeout_s=min(2.5, timeout_s))

        selected = [m for m in clean if _is_gemini_free_tier_model(m)] if is_free else clean
        primary, extra = _split_gemini_models(selected, free_only=is_free)
        if not primary:
            return defaults, extra_defaults
        return primary, extra
    except Exception:
        return defaults, extra_defaults


def _probe_gemini_api_models(
    api_key: str,
    timeout_s: float = 2.5,
    free_only: bool | None = None,
) -> list[str]:
    return _probe_gemini_api_model_groups(api_key, timeout_s=timeout_s, free_only=free_only)[0]


def check_provider_auth(provider: AiProviderInfo, timeout_s: float = 4.0) -> tuple[bool, str]:
    """Check whether a CLI subscription or Google Gemini key/CLI is ready."""
    if not provider.installed:
        return False, ""

    pid = provider.id
    exe = provider.executable
    try:
        if pid == "codex":
            codex_primary, codex_extra = _discover_codex_model_groups()
            provider.available_models = codex_primary
            provider.extra_models = codex_extra
            if codex_primary:
                provider.default_model = codex_primary[0]
            if exe:
                proc = subprocess.run(
                    [exe, "login", "status"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                    **_subprocess_no_window_kwargs(),
                )
                out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                if proc.returncode == 0 and "not logged in" not in out.lower():
                    detail = out.splitlines()[0].strip() if out else "Signed in (ChatGPT)"
                    return True, detail
            auth_file = Path.home() / ".codex" / "auth.json"
            if auth_file.is_file() and auth_file.stat().st_size > 20:
                return True, "Signed in (ChatGPT)"
            return False, "Not signed in"

        if pid == "claude":
            claude_primary, claude_extra = _discover_claude_model_groups()
            provider.available_models = claude_primary
            provider.extra_models = claude_extra
            if claude_primary:
                provider.default_model = claude_primary[0]
            if exe:
                proc = subprocess.run(
                    [exe, "auth", "status"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout_s,
                    **_subprocess_no_window_kwargs(),
                )
                raw = (proc.stdout or "").strip()
                if raw:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and bool(obj.get("loggedIn")):
                        method = str(obj.get("authMethod") or "Claude").strip()
                        return True, f"Signed in ({method})"
            return False, "Not signed in"

        if pid == "gemini":
            gem_key = _resolve_provider_api_key("gemini")
            if gem_key:
                mods, extra_mods = _probe_gemini_api_model_groups(gem_key, timeout_s=min(2.5, timeout_s))
                key_hash = hashlib.sha256(gem_key.encode("utf-8")).hexdigest()
                is_free = _GEMINI_KEY_FREE_TIER_CACHE.get(key_hash, True)
                provider.free_tier = is_free
                provider.available_models = mods
                provider.extra_models = extra_mods
                provider.default_model = mods[0] if mods else _GEMINI_FREE_DEFAULTS[0]
                return True, (
                    "AI Studio Key active (Free tier)"
                    if is_free
                    else "AI Studio Key active (Paid tier)"
                )
            if exe:
                for fname in ("oauth_creds.json", "google_accounts.json"):
                    fp = Path.home() / ".gemini" / fname
                    if fp.is_file() and fp.stat().st_size > 20:
                        provider.free_tier = True
                        provider.available_models = list(_GEMINI_FREE_DEFAULTS)
                        provider.extra_models = list(_GEMINI_FREE_EXTRA_DEFAULTS)
                        provider.default_model = _GEMINI_FREE_DEFAULTS[0]
                        return True, "Signed in (Google CLI · Free)"
            provider.free_tier = True
            provider.available_models = list(_GEMINI_FREE_DEFAULTS)
            provider.extra_models = list(_GEMINI_FREE_EXTRA_DEFAULTS)
            provider.default_model = _GEMINI_FREE_DEFAULTS[0]
            return False, "Recommended Free ($0) — click 'Free Key' or Sign In"
    except Exception:
        return False, "Status unavailable"

    return False, ""


def probe_providers_auth(providers: list[AiProviderInfo], timeout_s: float = 4.0) -> dict[str, tuple[bool, str]]:
    """Probe authentication state across all installed providers in parallel."""
    installed_list = [p for p in providers if p.installed]
    if not installed_list:
        return {}
    out: dict[str, tuple[bool, str]] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(installed_list))) as pool:
        futs = {pool.submit(check_provider_auth, p, timeout_s): p.id for p in installed_list}
        for fut, pid in futs.items():
            try:
                out[pid] = fut.result()
            except Exception:
                out[pid] = (False, "")
    return out


def discover_ai_providers(probe_auth: bool = False, **_kwargs: Any) -> list[AiProviderInfo]:
    """Detect Google Gemini (recommended free), ChatGPT Codex CLI, and Claude Code CLI backends."""
    local_app = os.environ.get("LOCALAPPDATA", "")
    app_data = os.environ.get("APPDATA", "")
    home = str(Path.home())

    codex_exe = shutil.which("codex") or _latest_glob_match([
        os.path.join(local_app, "OpenAI", "Codex", "bin", "*", "codex.exe") if local_app else "",
        os.path.join(app_data, "npm", "codex.cmd") if app_data else "",
        os.path.join(home, ".local", "bin", "codex*"),
    ])
    claude_exe = shutil.which("claude") or _latest_glob_match([
        os.path.join(local_app, "Claude-Data", "*", "claude-code", "*", "*", "claude.exe") if local_app else "",
        os.path.join(local_app, "Programs", "claude", "claude.exe") if local_app else "",
        os.path.join(home, ".local", "bin", "claude*"),
        os.path.join(app_data, "npm", "claude.cmd") if app_data else "",
    ])
    gemini_exe = shutil.which("gemini") or _latest_glob_match([
        os.path.join(app_data, "npm", "gemini.cmd") if app_data else "",
        os.path.join(home, ".local", "bin", "gemini*"),
    ])

    codex_primary, codex_extra = _discover_codex_model_groups()
    claude_primary, claude_extra = _discover_claude_model_groups()

    providers = [
        AiProviderInfo(
            id="gemini",
            label="Google Gemini · Free / Pro / Ultra",
            executable=gemini_exe,
            installed=True,
            supports_image=True,
            login_cmd=[gemini_exe] if gemini_exe else [],
            install_hint="Free / Pro / Ultra: create a Google AI Studio key (free tier available) or install @google/gemini-cli.",
            default_model=_GEMINI_FREE_DEFAULTS[0],
            free_tier=True,
            auth_kind="hybrid",
            key_url="https://aistudio.google.com/apikey",
            available_models=list(_GEMINI_FREE_DEFAULTS),
            extra_models=list(_GEMINI_FREE_EXTRA_DEFAULTS),
            quota_hint="Free / Pro / Ultra: AI Studio Key ~250–500/day (Free) or Paid/CLI tiers",
        ),
        AiProviderInfo(
            id="codex",
            label="ChatGPT Codex CLI · Plus / Pro",
            executable=codex_exe,
            installed=bool(codex_exe),
            supports_image=True,
            login_cmd=[codex_exe or "codex", "login"],
            install_hint="Install ChatGPT Codex CLI (npm i -g @openai/codex) and sign in with ChatGPT Plus / Pro.",
            default_model=codex_primary[0] if codex_primary else "gpt-6.2-sol",
            free_tier=False,
            auth_kind="cli",
            available_models=codex_primary,
            extra_models=codex_extra,
            quota_hint="Paid subscription required: ChatGPT Plus / Pro / Team (Free tier not supported in CLI)",
        ),
        AiProviderInfo(
            id="claude",
            label="Claude Code CLI · Pro / Max",
            executable=claude_exe,
            installed=bool(claude_exe),
            supports_image=False,
            login_cmd=[claude_exe or "claude", "auth", "login"],
            install_hint="Install Claude Code CLI and run 'claude auth login' with a Claude Pro / Max account.",
            default_model=claude_primary[0] if claude_primary else "sonnet",
            free_tier=False,
            auth_kind="cli",
            available_models=claude_primary,
            extra_models=claude_extra,
            quota_hint="Paid subscription required: Claude Pro / Max (5-hour rolling window)",
        ),
    ]
    if probe_auth:
        statuses = probe_providers_auth(providers)
        for p in providers:
            if p.id in statuses:
                p.authenticated, p.auth_detail = statuses[p.id]
    return providers


def launch_provider_login(provider: AiProviderInfo) -> bool:
    """Open an interactive visible terminal window so the user can sign in via official OAuth."""
    if not provider.installed or not provider.login_cmd:
        return False
    cmd_parts = provider.login_cmd
    home_dir = str(Path.home())
    if sys.platform.startswith("win") or os.name == "nt":
        env = os.environ.copy()
        env["ATMOS_LOGIN_EXE"] = str(cmd_parts[0])
        env["ATMOS_LOGIN_ARGS"] = json.dumps([str(a) for a in cmd_parts[1:]])
        ps_script = (
            "$argsArr = ConvertFrom-Json $env:ATMOS_LOGIN_ARGS; "
            "& $env:ATMOS_LOGIN_EXE @argsArr; "
            "if ($LASTEXITCODE -ne 0) { Read-Host 'Press Enter to close' }"
        )
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-Command", ps_script],
            cwd=home_dir,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
        return True
    subprocess.Popen(cmd_parts, cwd=home_dir)
    return True


_FALLBACK_SKILL_TEXT = """You are the Studio Agent built inside ATMOS (Atomic Modeling Studio).
Respond ONLY with a single JSON object (no extra text outside the JSON):
{"reply": "<concise helpful explanation in the user's language>", "cli": [<optional "atmos render ..." or "atmos validate ..." commands>], "style": {<optional strict v1.0 partial style.json with "schema_version": "1.0">}, "view": {<optional strict v1.0 partial view.json>}, "actions": [<0 or more action objects>]}

Allowed action objects:
1. {"action": "set_display", "atom_style": "Van der Waals"|"Ball and Stick"|"Licorice"|"Default", "indices": [0], "elements": ["C"], "sites": ["Site"], "use_selected": bool, "texture": "Studio"|"Clay"|"Metallic"|"Glossy"|"ATMOS Frosted"|"ATMOS Haze"|"ATMOS Ink"|"ATMOS Signature"|"ATMOS Brushed"|"Chalk"|"Flat", "scale": 0.3..2.0, "bonds": "none"|"style"|"table"|"auto", "bond_color": "style"|"bicolor"|"single", "palette": "jmol"|"okabe_ito"|"tol_muted", "z_depth_fade": bool, "slice_mode": "none"|"x"|"y"|"z"|"camera", "slice_depth": 0.05..1.0, "z_colormap": "none"|"viridis"|"coolwarm"|"plasma", "poly_alpha": 0.1..0.9, "show_atoms": bool, "show_cell": bool, "show_axes": bool, "show_cell_vectors": bool, "show_polyhedra": bool, "show_scale_bar": bool, "show_hbonds": bool, "show_labels": bool, "show_legend": bool, "depth_fog": bool, "vectors": "none"|"forces"|"momenta"|"magmoms"|"displacement"|"custom", "vector_source": str, "vector_scale": float, "vector_color": "#RRGGBB", "vector_colormap": "none"|"viridis"|"coolwarm"|"plasma"|"cividis"|"teal_burgundy", "vector_anchor": "tail"|"center", "vector_normalization": "none"|"raw"|"unit"|"log"|"sqrt"|"median"|"max"|"percentile", "vector_min_norm": float, "vector_max_len": float, "vector_shaft_radius": float, "vector_head_radius": float, "vector_head_fraction": float, "vector_vmin": float, "vector_vmax": float, "backdrop": "Dark"|"White"|"Transparent", "save_bg": "Transparent"|"Dark"|"White"|"#RRGGBB", "reset_atom_styles": bool}
2. {"action": "set_element_colors", "colors": {"El": "#RRGGBB"}, "atom_colors": {"0": "#RRGGBB"}, "indices": [0], "color": "#RRGGBB", "use_selected": bool, "site_colors": {"SiteLabel": "#RRGGBB"}, "radii": {"El": float}, "site_radii": {"SiteLabel": float}, "reset": bool}  (IMPORTANT: To recolor currently selected atoms such as "make selected atoms white", ALWAYS set "use_selected": true and "color": "#FFFFFF" — do NOT use "colors": {"El": ...} unless the user asked to recolor an entire element globally.)
3. {"action": "set_polyhedra", "enabled": bool, "centers": ["Mn"], "ligands": ["O"], "cutoff": float, "min_vertices": int, "max_vertices": int, "color": "#RRGGBB", "alpha": 0.05..0.95, "roughness": float, "coat_weight": float, "coat_roughness": float, "ior": float, "edge_radius": float, "edge_color": "#RRGGBB", "show_center_bonds": bool, "center_bond_radius": float, "bevel_width": float, "inset_scale": float}
4. {"action": "set_bonds_style", "mode": "table"|"auto"|"none"|"style", "color_mode": "bicolor"|"single"|"style", "color": "#RRGGBB", "radius": float, "bicolor_split": "center"|"surface", "pair_radii": {"A-B": float}, "single_color_pairs": ["C-C"], "cutoffs": {"A-B": float}}
5. {"action": "select_atoms", "mode": "all"|"clear"|"invert"|"spotlight"|"expand_shell"|"elements"|"sites"|"indices"|"z_range"|"query", "query": "<semantic query e.g. 'elem=Mn & cn<6', 'within(adsorbate, 2.8)', 'top_layers=2', 'force>0.2'>", "elements": ["Co"], "sites": ["Li_4h"], "indices": [0], "cutoff": float, "z_min": float, "z_max": float, "additive": bool}
6. {"action": "set_opacity", "opacity": 0.0..1.0, "fade_selected": bool, "fade_unselected": bool, "show_selection_outline": bool}
7. {"action": "set_light_source", "clear": bool, "elements": ["Co"], "sites": ["Co_1"], "indices": [0], "use_selected": bool, "color": "#RRGGBB"|"auto", "power": 0.2..3.0, "halo": 0.0..2.5}
8. {"action": "set_dof", "enabled": bool, "focus_selected": bool, "focus_elements": ["Co"], "focus_offset": -30.0..30.0, "blur": 0.05..2.0}
9. {"action": "set_camera", "preset": "iso"|"side-oblique"|"a"|"b"|"c"|"a*"|"b*"|"c*", "orbit_deg": [yaw, pitch], "pan": [dx, dy], "zoom": float_factor, "fit": bool, "wrap": bool, "unwrap": bool, "replicate": [nx, ny, nz], "boundary": [xmin, xmax, ymin, ymax, zmin, zmax], "crop_z": "none"|"auto"|"bot,top", "save_bookmark": 1|2|3, "recall_bookmark": 1|2|3}
10. {"action": "set_material", "finish": "studio"|"clay"|"metallic"|"glossy"|"atmos_frosted"|"atmos_haze"|"atmos_ink"|"atmos_signature"|"atmos_brushed"|"chalk"|"flat" (atmos_signature = Brushed metal + Haze nonmetal), "by_element": {"El": "glossy"}, "atom_materials": {"0": "chalk"}, "indices": [0], "elements": ["C"], "use_selected": bool, "roughness": float, "metallic": float, "specular": float, "coat_weight": float, "subsurface_weight": float, "ao_factor": float, "reset_atom_materials": bool}
11. {"action": "set_lighting", "sun_energy": float, "fill_energy": float, "rim_energy": float, "background_strength": float, "background_color": [r,g,b], "extra_lights": list}
12. {"action": "set_render_settings", "style": "default"|"studio"|"matte"|"ball_and_stick", "resolution": "nature_1col"|"nature_2col"|"acs_1col"|"acs_2col"|"1400x1400"|"1920x1080", "samples": int, "view_transform": "AgX"|"Filmic", "look": str, "exposure": float}
13. {"action": "step_trajectory", "frame": "first"|"last"|"next"|"prev"|int}
14. {"action": "set_annotations", "clear": bool, "items": [{"kind": "distance"|"angle"|"tilt"|"dihedral"|"caption", "indices": [0, 1], "axis": "z", "label": "optional", "text": "caption", "pos": "auto|top-right|top-left|bottom-right|bottom-left"}]}
15. {"action": "load_sample", "sample": "li2mno3_specimen"|"co_pt111_chgdiff"|"co_pt111_mlip_forces"|"con4_sac"|"neb_diffusion"|"cu_bulk"}
16. {"action": "set_isosurface", "enabled": bool, "file": str, "source": str, "format": "auto"|"cube"|"chgcar"|"vasp"|"locpot"|"elfcar"|"aeccar", "isovalue": float, "dual": bool, "alpha": 0.0..1.0, "pos_color": "#RRGGBB", "neg_color": "#RRGGBB", "style": "translucent"|"glass"|"matte"|"glossy"|"flat"|"studio", "stride": int, "normalize_volume": bool, "two_sided": bool, "transparent_shadow": bool}
17. {"action": "compose_panels", "source": "current_top_side"|"<folder_or_traj_path>", "n_panels": 4, "grid": "2x2"|"1x4"|"1x2"|"2x1", "out": "<optional_path>", "title": "<optional_title>", "dark": bool}
18. {"action": "propose_choices", "question": "<short guiding question>", "options": [{"label": "<option title>", "detail": "<why>", "recommended": bool, "prompt": "<follow-up goal>", "actions": [<optional immediate actions>]}]}
19. {"action": "update_profile", "research_topic": str, "target_journal": str, "preferred_backdrop": "auto"|"White"|"Dark"|"Transparent", "preferred_palette": "auto"|"jmol"|"okabe_ito"|"tol_muted", "preferred_style_notes": str, "language": "auto"|"ko"|"en", "custom_instructions": str}
20. {"action": "director_done", "summary": "<1-line verification summary when visual goal is satisfied>"}
21. {"action": "undo"} / {"action": "redo"} / {"action": "copy_image"} / {"action": "render_high_res"} / {"action": "render_top_side"}
22. {"action": "edit_structure", "ops": [{"kind": "delete_atoms"|"substitute_element"|"add_atom"|"translate_atoms"|"rotate_atoms"|"set_fixed_atoms"|"add_vacuum"|"make_supercell"|"cleave_surface"|"transform_cell", "params": {...}}]}  Destructive unit-cell edits. They are NEVER applied directly: ATMOS shows a ghost preview with a diff (composition, min distance, clashes, fixed count) and the user must Accept. Params: delete_atoms {"uids"|"indices": [int]}; substitute_element {"uids"|"indices", "element": "O"}; add_atom {"element", "position": [x,y,z] Å, "fractional": bool}; translate_atoms {"uids"|"indices", "delta": [dx,dy,dz], "fractional": bool}; rotate_atoms {"uids"|"indices", "axis": [x,y,z], "angle_deg": float, "center": [x,y,z]|null}; set_fixed_atoms {"uids"|"indices", "fixed": bool|[bx,by,bz], "mode": "set"|"clear"}; add_vacuum {"axis": 0|1|2|"a"|"b"|"c", "vacuum": Å>0, "center": bool}; make_supercell {"reps": [na,nb,nc]} or {"matrix": 3x3 int}; cleave_surface {"hkl": [h,k,l], "layers": int>=1, "vacuum": Å}; transform_cell {"mode": "center"|"wrap"|"niggli"|"scale", "scale": float, "scale_atoms": bool}. "indices" are 0-based unit-cell atom indices. Single-frame structures only; put every edit of one request in a single edit_structure action.
23. {"action": "set_lattice_planes", "planes": [{"hkl": [h,k,l], "offset": float (units of d_hkl, default 1.0), "color": "#RRGGBB", "alpha": 0..1, "visible": bool, "label": str}], "replace": bool (default true; false appends), "clear": bool}  Miller planes clipped to the unit cell (periodic structures only; (000) is invalid).
24. {"action": "align_view", "uvw": [u,v,w]} or {"action": "align_view", "hkl": [h,k,l]}  Look down the [uvw] lattice direction or the (hkl) plane normal and fit the view (applied after other camera actions in the same batch)."""


def load_studio_agent_skill() -> str:
    """Load the bundled unified ATMOS SKILL.md manual (cached after first read)."""
    global _SKILL_CACHE
    if _SKILL_CACHE is not None:
        return _SKILL_CACHE
    candidates = [
        Path(__file__).resolve().parent.parent / "skills" / "atmos" / "SKILL.md",
        Path(__file__).resolve().parent.parent.parent / "skills" / "atmos" / "SKILL.md",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.insert(0, Path(meipass) / "atmos_studio" / "skills" / "atmos" / "SKILL.md")
    for p in candidates:
        if p.is_file():
            try:
                txt = p.read_text(encoding="utf-8").strip()
                if txt:
                    _SKILL_CACHE = txt
                    return txt
            except Exception:
                pass
    _SKILL_CACHE = _FALLBACK_SKILL_TEXT
    return _SKILL_CACHE


def _strip_cli_prefix(tokens: list[str]) -> list[str]:
    if not tokens:
        return []
    first = Path(tokens[0]).name.lower()
    if first in (
        "atmos",
        "atmos.exe",
        "atmos-studio",
        "atmos-studio.exe",
        "atmos-gui",
        "atmos-gui.exe",
        "atmosstudio",
        "atmosstudio.exe",
    ):
        return tokens[1:]
    if (
        len(tokens) >= 3
        and first.startswith("python")
        and tokens[1] == "-m"
        and tokens[2].startswith("atmos_studio")
    ):
        return tokens[3:]
    return tokens


def translate_cli_to_actions(cmd: str | list[str]) -> list[dict[str, Any]]:
    """Translate an ``atmos ...`` CLI command into Studio GUI action dicts."""
    if isinstance(cmd, (list, tuple)):
        tokens = [str(t) for t in cmd if str(t).strip()]
    else:
        raw_cmd = str(cmd or "").strip()
        if not raw_cmd:
            return []
        try:
            tokens = shlex.split(raw_cmd)
        except ValueError:
            tokens = raw_cmd.split()
    argv = _strip_cli_prefix(tokens)
    if not argv:
        return []

    sub = argv[0].lower()
    rest = argv[1:]
    if sub not in ("render", "gui"):
        if sub in ("inspect", "validate"):
            return [{"action": "run_cli_raw", "argv": argv}]
        return []

    single_opts = {
        "--style", "--atom-style", "--texture", "--palette", "--radius-scale", "--bonds", "--bond-color",
        "--polyhedra", "--background", "--view", "--crop-z", "--zoom", "--samples",
        "--out", "-o", "--save-blend", "--light-color", "--light-power", "--light-halo",
        "--dof-blur", "--dof-fstop", "--vectors", "--vector-source", "--vector-scale",
        "--vector-color", "--vector-colormap", "--vector-anchor", "--vector-normalization",
        "--vector-min-norm", "--vector-max-len", "--vector-shaft-radius", "--vector-head-radius",
        "--vector-head-fraction", "--vector-vmin", "--vector-vmax", "--slice", "--slice-depth",
        "--z-colormap", "--format", "--type-map", "--lammps-style", "--index", "--blender", "--backend",
        "--isosurface", "--isovalue", "--iso-alpha", "--iso-pos-color", "--iso-neg-color",
        "--iso-style", "--iso-source", "--iso-format", "--iso-stride", "--iso-step",
    }
    multi_opts = {
        "--center-element", "--focus-element", "--light-element",
        "--atom-color", "--atom-material", "--atom-style-override",
        "--measure", "--tilt", "--caption",
    }
    flag_opts = {
        "--no-cell", "--fit-view", "--no-wrap", "--unwrap", "--raw-rgba", "--legend", "--depth-fog", "--z-depth-fade",
        "--iso-dual", "--no-iso-dual", "--iso-normalize-volume", "--no-iso-normalize-volume",
    }

    pos_args: list[str] = []
    parsed_single: dict[str, str] = {}
    parsed_multi: dict[str, list[str]] = {}
    flags: set[str] = set()

    idx = 0
    n_tok = len(rest)
    while idx < n_tok:
        tok = rest[idx]
        if "=" in tok and tok.startswith("--"):
            opt, val = tok.split("=", 1)
            opt_l = opt.lower()
            if opt_l in multi_opts or opt_l == "--plane":
                parsed_multi.setdefault(opt_l, []).append(val)
            else:
                parsed_single[opt_l] = val
            idx += 1
            continue
        tok_l = tok.lower()
        if tok_l in flag_opts:
            flags.add(tok_l)
            idx += 1
        elif tok_l in single_opts and idx + 1 < n_tok:
            parsed_single[tok_l] = rest[idx + 1]
            idx += 2
        elif tok_l in ("--orbit",) and idx + 2 < n_tok:
            parsed_multi["--orbit"] = [rest[idx + 1], rest[idx + 2]]
            idx += 3
        elif tok_l == "--plane" and idx + 1 < n_tok:
            # One value per flag; it may start with '-' (e.g. -1,1,0)
            parsed_multi.setdefault("--plane", []).append(rest[idx + 1])
            idx += 2
        elif tok_l in ("--replicate",) and idx + 3 < n_tok:
            parsed_multi["--replicate"] = [rest[idx + 1], rest[idx + 2], rest[idx + 3]]
            idx += 4
        elif tok_l in ("--boundary",) and idx + 6 < n_tok:
            parsed_multi["--boundary"] = [rest[idx + 1 + k] for k in range(6)]
            idx += 7
        elif tok_l in ("--resolution",):
            vals_r: list[str] = []
            while idx + 1 + len(vals_r) < n_tok and len(vals_r) < 2 and not rest[idx + 1 + len(vals_r)].startswith("-"):
                vals_r.append(rest[idx + 1 + len(vals_r)])
            if vals_r:
                parsed_multi["--resolution"] = vals_r
                idx += 1 + len(vals_r)
            else:
                idx += 1
        elif tok_l in multi_opts:
            vals_m: list[str] = []
            while idx + 1 + len(vals_m) < n_tok and not rest[idx + 1 + len(vals_m)].startswith("-"):
                vals_m.append(rest[idx + 1 + len(vals_m)])
            if vals_m:
                parsed_multi.setdefault(tok_l, []).extend(vals_m)
                idx += 1 + len(vals_m)
            else:
                idx += 1
        elif not tok.startswith("-"):
            pos_args.append(tok)
            idx += 1
        else:
            idx += 1

    actions: list[dict[str, Any]] = []
    if pos_args:
        open_act: dict[str, Any] = {"action": "open_path", "path": pos_args[0]}
        if "--style" in parsed_single and Path(parsed_single["--style"]).suffix.lower() == ".json":
            open_act["style"] = parsed_single["--style"]
        if "--view" in parsed_single and parsed_single["--view"].lower().endswith(".json"):
            open_act["view"] = parsed_single["--view"]
        actions.append(open_act)

    ren_act: dict[str, Any] = {"action": "set_render_settings"}
    if "--style" in parsed_single:
        ren_act["style"] = parsed_single["--style"]
    if "--resolution" in parsed_multi:
        rv = parsed_multi["--resolution"]
        ren_act["resolution"] = f"{rv[0]}x{rv[1]}" if len(rv) == 2 else rv[0]
    if "--samples" in parsed_single:
        try:
            ren_act["samples"] = int(parsed_single["--samples"])
        except ValueError:
            pass
    out_file = parsed_single.get("--out") or parsed_single.get("-o")
    if out_file:
        ren_act["output_path"] = out_file
    if len(ren_act) > 1:
        actions.append(ren_act)

    disp_act: dict[str, Any] = {"action": "set_display"}
    if "--atom-style" in parsed_single:
        as_map = {"vdw": "Van der Waals", "ball-and-stick": "Ball and Stick", "licorice": "Licorice"}
        as_norm = as_map.get(parsed_single["--atom-style"].strip().lower())
        if as_norm:
            disp_act["atom_style"] = as_norm
    if "--texture" in parsed_single:
        disp_act["texture"] = parsed_single["--texture"].strip().capitalize()
    if "--radius-scale" in parsed_single:
        disp_act["scale"] = _parse_cli_finite_float(parsed_single["--radius-scale"], "--radius-scale")
    if "--bonds" in parsed_single:
        disp_act["bonds"] = parsed_single["--bonds"].strip().lower()
    if "--bond-color" in parsed_single:
        disp_act["bond_color"] = parsed_single["--bond-color"].strip().lower()
    if "--no-cell" in flags:
        disp_act["show_cell"] = False
    if "--background" in parsed_single:
        bg_v = parsed_single["--background"].strip()
        disp_act["save_bg"] = bg_v.capitalize() if bg_v.lower() in ("transparent", "dark", "white") else bg_v
        if bg_v.lower() in ("transparent", "dark", "white"):
            disp_act["backdrop"] = bg_v.capitalize()

    poly_mode = parsed_single.get("--polyhedra", "").strip().lower()
    if poly_mode in ("auto", "style", "none"):
        disp_act["show_polyhedra"] = poly_mode != "none"
    if len(disp_act) > 1:
        actions.append(disp_act)
    if poly_mode in ("auto", "none"):
        actions.append({"action": "set_polyhedra", "enabled": poly_mode != "none"})

    cam_act: dict[str, Any] = {"action": "set_camera"}
    view_val = parsed_single.get("--view", "").strip()
    if view_val:
        if view_val.lower() in ("iso", "side-oblique", "a", "b", "c", "a*", "b*", "c*"):
            cam_act["preset"] = view_val.lower()
        elif view_val.lower().endswith(".json"):
            cam_act["view_file"] = view_val
    if "--crop-z" in parsed_single:
        cam_act["crop_z"] = _validate_crop_z_spec(parsed_single["--crop-z"], "--crop-z")
    if "--zoom" in parsed_single:
        cam_act["zoom"] = _parse_cli_finite_float(parsed_single["--zoom"], "--zoom")
    if "--orbit" in parsed_multi:
        cam_act["orbit_deg"] = [
            _parse_cli_finite_float(parsed_multi["--orbit"][0], "--orbit"),
            _parse_cli_finite_float(parsed_multi["--orbit"][1], "--orbit"),
        ]
    if "--replicate" in parsed_multi:
        try:
            cam_act["replicate"] = [float(x) for x in parsed_multi["--replicate"][:3]]
        except ValueError:
            pass
    if "--boundary" in parsed_multi:
        try:
            cam_act["boundary"] = [float(x) for x in parsed_multi["--boundary"][:6]]
        except ValueError:
            pass
    if "--center-element" in parsed_multi:
        cam_act["center_elements"] = parsed_multi["--center-element"]
    if "--unwrap" in flags:
        cam_act["unwrap"] = True
        cam_act["wrap"] = False
    elif "--no-wrap" in flags:
        cam_act["wrap"] = False
        cam_act["unwrap"] = False
    if len(cam_act) > 1:
        actions.append(cam_act)

    if "--plane" in parsed_multi:
        from atmos_studio.core.crystallography import parse_lattice_plane_arg

        # Like the headless renderer, --plane adds to the planes already shown
        actions.append({
            "action": "set_lattice_planes",
            "planes": [parse_lattice_plane_arg(spec) for spec in parsed_multi["--plane"]],
            "replace": False,
        })

    if "--atom-color" in parsed_multi:
        by_el, by_idx = parse_atom_spec_assignments(parsed_multi["--atom-color"])
        col_act: dict[str, Any] = {"action": "set_element_colors"}
        if by_el:
            col_act["colors"] = by_el
        if by_idx:
            col_act["atom_colors"] = {str(k): v for k, v in sorted(by_idx.items())}
        if by_el or by_idx:
            actions.append(col_act)

    if "--atom-material" in parsed_multi:
        by_el, by_idx = parse_atom_spec_assignments(parsed_multi["--atom-material"])
        mat_act: dict[str, Any] = {"action": "set_material"}
        if by_el:
            mat_act["by_element"] = {el: val.lower() for el, val in by_el.items()}
        if by_idx:
            mat_act["atom_materials"] = {str(k): val.lower() for k, val in sorted(by_idx.items())}
        if by_el or by_idx:
            actions.append(mat_act)

    if "--atom-style-override" in parsed_multi:
        by_el, by_idx = parse_atom_spec_assignments(parsed_multi["--atom-style-override"])
        style_label_map = {"vdw": "Van der Waals", "ball_stick": "Ball and Stick", "licorice": "Licorice", "": "Default"}
        for el, raw_s in by_el.items():
            norm_s = normalize_atom_style_name(raw_s)
            actions.append({
                "action": "set_display",
                "atom_style": style_label_map.get(norm_s, "Default"),
                "elements": [el],
            })
        grouped_idx: dict[str, list[int]] = {}
        for i_k, raw_s in sorted(by_idx.items()):
            norm_s = normalize_atom_style_name(raw_s)
            grouped_idx.setdefault(norm_s, []).append(i_k)
        for norm_s, idxs in grouped_idx.items():
            actions.append({
                "action": "set_display",
                "atom_style": style_label_map.get(norm_s, "Default"),
                "indices": idxs,
            })

    if "--light-element" in parsed_multi or "--light-halo" in parsed_single or "--light-power" in parsed_single or "--light-color" in parsed_single:
        lt_act: dict[str, Any] = {"action": "set_light_source"}
        if "--light-element" in parsed_multi:
            lt_act["elements"] = parsed_multi["--light-element"]
        if "--light-color" in parsed_single:
            lt_act["color"] = parsed_single["--light-color"]
        if "--light-power" in parsed_single:
            lt_act["power"] = _parse_cli_finite_float(parsed_single["--light-power"], "--light-power")
        if "--light-halo" in parsed_single:
            lt_act["halo"] = _parse_cli_finite_float(parsed_single["--light-halo"], "--light-halo")
        actions.append(lt_act)

    if "--focus-element" in parsed_multi or "--dof-blur" in parsed_single or "--dof-fstop" in parsed_single:
        dof_act: dict[str, Any] = {"action": "set_dof", "enabled": True}
        if "--focus-element" in parsed_multi:
            dof_act["focus_elements"] = parsed_multi["--focus-element"]
        if "--dof-blur" in parsed_single:
            dof_act["blur"] = _parse_cli_finite_float(parsed_single["--dof-blur"], "--dof-blur")
        elif "--dof-fstop" in parsed_single:
            fstop = _parse_cli_finite_float(parsed_single["--dof-fstop"], "--dof-fstop")
            dof_act["blur"] = round(max(0.15, min(2.0, 2.4 / max(0.5, fstop))), 3)
        actions.append(dof_act)

    if "--palette" in parsed_single:
        pal_v = parsed_single["--palette"].strip().lower()
        if pal_v in ("jmol", "okabe_ito", "tol_muted"):
            actions.append({"action": "apply_style_json", "style": {"elements": {"color_palette": pal_v}}})
            actions.append({"action": "set_display", "palette": pal_v})

    if "--legend" in flags:
        actions.append({"action": "set_display", "show_legend": True})
    if "--depth-fog" in flags:
        actions.append({"action": "set_display", "depth_fog": True})
    if "--z-depth-fade" in flags:
        actions.append({"action": "set_display", "z_depth_fade": True})
    if "--z-colormap" in parsed_single:
        zm = parsed_single["--z-colormap"].strip().lower()
        if zm in ("none", "viridis", "coolwarm", "plasma"):
            actions.append({"action": "set_display", "z_colormap": zm})
    if "--slice" in parsed_single or "--slice-depth" in parsed_single:
        sl_act: dict[str, Any] = {"action": "set_display"}
        if "--slice" in parsed_single:
            sm = parsed_single["--slice"].strip().lower()
            if sm in ("none", "x", "y", "z", "camera"):
                sl_act["slice_mode"] = sm
        if "--slice-depth" in parsed_single:
            sl_act["slice_depth"] = _parse_cli_finite_float(parsed_single["--slice-depth"], "--slice-depth")
        if len(sl_act) > 1:
            actions.append(sl_act)
    vec_cli_keys = (
        "--vectors", "--vector-source", "--vector-scale", "--vector-color", "--vector-colormap",
        "--vector-anchor", "--vector-normalization", "--vector-min-norm", "--vector-max-len",
        "--vector-shaft-radius", "--vector-head-radius", "--vector-head-fraction",
        "--vector-vmin", "--vector-vmax",
    )
    if any(k in parsed_single for k in vec_cli_keys):
        vec_act: dict[str, Any] = {"action": "set_display"}
        if "--vectors" in parsed_single:
            v_mode = parsed_single["--vectors"].strip()
            if v_mode:
                vec_act["vectors"] = v_mode.lower() if v_mode.lower() in ("none", "forces", "momenta", "magmoms", "displacement", "custom") else v_mode
        if "--vector-source" in parsed_single:
            v_src = parsed_single["--vector-source"].strip()
            if v_src:
                vec_act["vector_source"] = v_src
        if "--vector-color" in parsed_single:
            vec_act["vector_color"] = parsed_single["--vector-color"].strip()
        if "--vector-colormap" in parsed_single:
            vec_act["vector_colormap"] = parsed_single["--vector-colormap"].strip().lower()
        if "--vector-anchor" in parsed_single:
            vec_act["vector_anchor"] = parsed_single["--vector-anchor"].strip().lower()
        if "--vector-normalization" in parsed_single:
            vec_act["vector_normalization"] = parsed_single["--vector-normalization"].strip().lower()
        for cli_k, act_k in (
            ("--vector-scale", "vector_scale"),
            ("--vector-min-norm", "vector_min_norm"),
            ("--vector-max-len", "vector_max_len"),
            ("--vector-shaft-radius", "vector_shaft_radius"),
            ("--vector-head-radius", "vector_head_radius"),
            ("--vector-head-fraction", "vector_head_fraction"),
            ("--vector-vmin", "vector_vmin"),
            ("--vector-vmax", "vector_vmax"),
        ):
            if cli_k in parsed_single:
                vec_act[act_k] = _parse_cli_finite_float(parsed_single[cli_k], cli_k)
        if len(vec_act) > 1:
            actions.append(vec_act)

    iso_cli_keys = (
        "--isosurface", "--isovalue", "--iso-alpha", "--iso-pos-color", "--iso-neg-color",
        "--iso-style", "--iso-source", "--iso-format", "--iso-stride", "--iso-step",
    )
    iso_flag_keys = ("--iso-dual", "--no-iso-dual", "--iso-normalize-volume", "--no-iso-normalize-volume")
    if any(k in parsed_single for k in iso_cli_keys) or any(k in flags for k in iso_flag_keys):
        iso_act: dict[str, Any] = {"action": "set_isosurface"}
        if "--isosurface" in parsed_single:
            raw_ip = parsed_single["--isosurface"].strip()
            if raw_ip.lower() == "none":
                iso_act["enabled"] = False
            else:
                iso_act["enabled"] = True
                iso_act["file"] = raw_ip
        else:
            iso_act["enabled"] = True
        if "--isovalue" in parsed_single:
            iso_act["isovalue"] = _parse_cli_finite_float(parsed_single["--isovalue"], "--isovalue")
        if "--iso-alpha" in parsed_single:
            iso_act["alpha"] = _parse_cli_finite_float(parsed_single["--iso-alpha"], "--iso-alpha")
        if "--iso-pos-color" in parsed_single:
            iso_act["pos_color"] = parsed_single["--iso-pos-color"].strip()
        if "--iso-neg-color" in parsed_single:
            iso_act["neg_color"] = parsed_single["--iso-neg-color"].strip()
        if "--iso-style" in parsed_single:
            iso_act["style"] = parsed_single["--iso-style"].strip().lower()
        if "--iso-source" in parsed_single:
            iso_act["source"] = parsed_single["--iso-source"].strip()
        if "--iso-format" in parsed_single:
            iso_act["format"] = parsed_single["--iso-format"].strip().lower()
        for sk in ("--iso-stride", "--iso-step"):
            if sk in parsed_single:
                iso_act["stride"] = int(round(_parse_cli_finite_float(parsed_single[sk], sk)))
        if "--iso-dual" in flags:
            iso_act["dual"] = True
        elif "--no-iso-dual" in flags:
            iso_act["dual"] = False
        if "--iso-normalize-volume" in flags:
            iso_act["normalize_volume"] = True
        elif "--no-iso-normalize-volume" in flags:
            iso_act["normalize_volume"] = False
        actions.append(iso_act)

    if "--measure" in parsed_multi or "--tilt" in parsed_multi or "--caption" in parsed_multi:
        from atmos_studio.core.measurements import parse_cli_annotation_specs

        ann_items = parse_cli_annotation_specs(
            parsed_multi.get("--measure"),
            parsed_multi.get("--tilt"),
            parsed_multi.get("--caption"),
        )
        if ann_items:
            actions.append({"action": "set_annotations", "clear": False, "items": ann_items})

    if sub == "render":
        if "--save-blend" in parsed_single and pos_args:
            actions.append({"action": "run_cli_raw", "argv": argv})
        elif out_file:
            actions.append({"action": "render_high_res"})
    return actions


def build_ai_prompt(
    user_message: str,
    scene_context: dict[str, Any],
    history: list[tuple[str, str]] | None = None,
    profile_block: str = "",
    *,
    compact: bool = True,
) -> str:
    """Assemble the Studio Agent prompt.

    ``compact=True`` (default) uses the Studio Agent 2.0 low-token prompt: cache-stable static
    prefix + diff-only scene state. ``compact=False`` embeds the full SKILL.md and raw state.
    """
    if compact:
        return build_compact_studio_prompt(user_message, scene_context, history, profile_block)
    skill_body = re.sub(r"\A---\r?\n[\s\S]*?\r?\n---\r?\n*", "", load_studio_agent_skill()).strip()
    ctx_clean = dict(scene_context or {})
    ctx_profile = ctx_clean.pop("research_profile_block", "")
    inline_profile = str(profile_block or ctx_profile or "").strip()
    parts: list[str] = [skill_body]
    if inline_profile:
        parts.extend(["", inline_profile])
    parts.extend(["", "CURRENT STUDIO STATE (JSON):", json.dumps(ctx_clean, ensure_ascii=False)])
    if history:
        parts.append("")
        parts.append("RECENT CONVERSATION:")
        for role, msg in history[-6:]:
            parts.append(f"{role.upper()}: {msg}")
    parts.append("")
    parts.append(f"USER REQUEST: {user_message}")
    parts.append('Return valid JSON {"reply": ..., "cli": ["atmos ..."], "actions": [...]} only:')
    return "\n".join(parts)


def _reject_nonfinite_json_constant(const: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {const!r} is not allowed.")


def _assert_finite_json_tree(val: Any, path: str = "$") -> None:
    if isinstance(val, bool) or val is None or isinstance(val, str):
        return
    if isinstance(val, (int, float)):
        try:
            fval = float(val)
        except OverflowError as exc:
            raise ValueError(f"Numeric value overflows float64 at {path}: {val!r}.") from exc
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite numeric value at {path}: {val!r}.")
        return
    if isinstance(val, (list, tuple)):
        for i, item in enumerate(val):
            _assert_finite_json_tree(item, f"{path}[{i}]")
        return
    if isinstance(val, dict):
        for k, v in val.items():
            _assert_finite_json_tree(v, f"{path}.{k}")


def _parse_cli_finite_float(raw: Any, flag_name: str) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"CLI flag {flag_name} requires a finite number, got bool.")
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"CLI flag {flag_name} requires a finite number, got {raw!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"CLI flag {flag_name} must be finite, got {raw!r}.")
    return val


_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
_SAFE_ACTION_FLOAT_ABS_MAX = 1e100


def _is_auto_or_none(val: Any) -> bool:
    return val is None or (isinstance(val, str) and val.strip().lower() == "auto")


def _validate_crop_z_spec(raw: Any, field_name: str = "--crop-z") -> str:
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"{field_name} must be 'none', 'auto', or 'bot,top', got {raw!r}.")
    txt = str(raw).strip()
    low = txt.lower()
    if low in ("none", "auto"):
        return low
    raw_parts = [p.strip() for p in txt.split(",")]
    if len(raw_parts) not in (1, 2) or any(p == "" for p in raw_parts):
        raise ValueError(f"{field_name} must be 'none', 'auto', 'margin', or 'bot,top', got {raw!r}.")
    for part in raw_parts:
        _parse_cli_finite_float(part, field_name)
    return txt


def _parse_finite_action_float(val: Any, field_name: str) -> float:
    if isinstance(val, bool):
        raise ValueError(f"Action field {field_name!r} must be numeric, got bool.")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Action field {field_name!r} must be numeric, got {val!r}.") from exc
    if not math.isfinite(out):
        raise ValueError(f"Action field {field_name!r} must be finite, got {val!r}.")
    return out


def _parse_action_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Action field {field_name!r} must be integer, got bool.")
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f"Action field {field_name!r} must be finite integer, got {val!r}.")
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Action field {field_name!r} must be integer, got {val!r}.") from exc


_ALLOWED_RAW_CLI_SUBCOMMANDS = frozenset({"render", "validate", "inspect", "look", "styles", "compose"})


def _validate_raw_cli_argv(raw_argv: Any) -> list[str]:
    if not isinstance(raw_argv, (list, tuple)) or not raw_argv:
        raise ValueError("Action 'run_cli_raw' requires a non-empty 'argv' list.")
    argv = [str(x) for x in raw_argv if str(x).strip()]
    if not argv:
        raise ValueError("Action 'run_cli_raw' requires a non-empty 'argv' list.")
    sub = argv[0].strip().lower()
    if sub not in _ALLOWED_RAW_CLI_SUBCOMMANDS:
        raise ValueError(f"Disallowed CLI subcommand in run_cli_raw: {argv[0]!r}.")
    for tok in argv[1:]:
        tl = tok.strip().lower()
        flag_name = tl.split("=", 1)[0]
        if flag_name.startswith(("--bl", "--py")):
            raise ValueError(f"Disallowed CLI flag in run_cli_raw: {tok!r}.")
    return argv


def validate_ai_actions_payload(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate all AI action payloads, numeric finiteness, and types before mutating UI state."""
    validated: list[dict[str, Any]] = []
    for idx, act in enumerate(actions):
        if not isinstance(act, dict):
            continue
        _assert_finite_json_tree(act, f"actions[{idx}]")
        kind = str(act.get("action") or act.get("type") or act.get("op") or "").strip().lower()
        if not kind:
            continue
        if kind == "run_cli_raw":
            clean_act = dict(act)
            clean_act["argv"] = _validate_raw_cli_argv(act.get("argv"))
            validated.append(clean_act)
            continue
        if kind == "set_display":
            for nk in (
                "scale",
                "slice_depth",
                "poly_alpha",
                "vector_scale",
                "vector_min_norm",
                "vector_max_len",
                "vector_shaft_radius",
                "vector_head_radius",
                "vector_head_fraction",
                "vector_vmin",
                "vector_vmax",
            ):
                if nk not in act:
                    continue
                if nk in ("vector_shaft_radius", "vector_head_radius", "vector_vmin", "vector_vmax") and _is_auto_or_none(act[nk]):
                    continue
                fv = _parse_finite_action_float(act[nk], f"set_display.{nk}")
                if nk in (
                    "scale",
                    "vector_scale",
                    "vector_min_norm",
                    "vector_max_len",
                    "vector_shaft_radius",
                    "vector_head_radius",
                    "vector_vmin",
                    "vector_vmax",
                ) and abs(fv) > _SAFE_ACTION_FLOAT_ABS_MAX:
                    raise ValueError(f"Action field 'set_display.{nk}' exceeds safe float bounds (<= 1e100), got {fv}.")
                if nk in ("scale", "vector_scale", "vector_max_len", "vector_shaft_radius", "vector_head_radius") and fv <= 0.0:
                    raise ValueError(f"Action field 'set_display.{nk}' must be > 0, got {fv}.")
                if nk == "vector_min_norm" and fv < 0.0:
                    raise ValueError(f"Action field 'set_display.vector_min_norm' must be >= 0, got {fv}.")
                if nk == "vector_head_fraction" and not (0.0 < fv < 1.0):
                    raise ValueError(f"Action field 'set_display.vector_head_fraction' must be in (0, 1), got {fv}.")
            if "vector_color" in act:
                vc_raw = act["vector_color"]
                if vc_raw is not None:
                    if not isinstance(vc_raw, str):
                        raise ValueError(f"Action field 'set_display.vector_color' must be a #RRGGBB string or 'auto', got {vc_raw!r}.")
                    vc_s = vc_raw.strip()
                    if vc_s and vc_s.lower() != "auto" and not _HEX_COLOR_RE.fullmatch(vc_s):
                        raise ValueError(f"Action field 'set_display.vector_color' must match ^#[0-9A-Fa-f]{{6}}$ or 'auto', got {vc_raw!r}.")
            vmin_v = act.get("vector_vmin")
            vmax_v = act.get("vector_vmax")
            if not _is_auto_or_none(vmin_v) and not _is_auto_or_none(vmax_v):
                if _parse_finite_action_float(vmax_v, "set_display.vector_vmax") < _parse_finite_action_float(vmin_v, "set_display.vector_vmin"):
                    raise ValueError("Action field 'set_display.vector_vmax' must be >= 'set_display.vector_vmin'.")
        elif kind == "set_polyhedra":
            if "alpha" in act:
                _parse_finite_action_float(act["alpha"], "set_polyhedra.alpha")
        elif kind == "select_atoms":
            for nk in ("cutoff", "z_min", "z_max"):
                if nk in act:
                    _parse_finite_action_float(act[nk], f"select_atoms.{nk}")
            if "indices" in act and act["indices"] is not None:
                if not isinstance(act["indices"], (list, tuple)):
                    raise ValueError("Action field 'select_atoms.indices' must be a list.")
                for i, elem in enumerate(act["indices"]):
                    _parse_action_int(elem, f"select_atoms.indices[{i}]")
            if "query" in act and act["query"] is not None and not isinstance(act["query"], str):
                raise ValueError("Action field 'select_atoms.query' must be a string.")
        elif kind == "compose_panels":
            if "n_panels" in act and act["n_panels"] is not None:
                np_v = _parse_action_int(act["n_panels"], "compose_panels.n_panels")
                if np_v < 1 or np_v > 12:
                    raise ValueError(f"Action field 'compose_panels.n_panels' must be in [1, 12], got {np_v}.")
        elif kind == "propose_choices":
            if "options" in act and act["options"] is not None and not isinstance(act["options"], list):
                raise ValueError("Action field 'propose_choices.options' must be a list.")
        elif kind == "set_opacity":
            if "opacity" in act:
                _parse_finite_action_float(act["opacity"], "set_opacity.opacity")
        elif kind == "set_light_source":
            for nk in ("power", "halo"):
                if nk in act:
                    _parse_finite_action_float(act[nk], f"set_light_source.{nk}")
        elif kind == "set_dof":
            for nk in ("focus_offset", "blur"):
                if nk in act:
                    _parse_finite_action_float(act[nk], f"set_dof.{nk}")
        elif kind == "set_camera":
            for pk in ("orbit_deg", "pan"):
                if pk in act and act[pk] is not None:
                    pair = act[pk]
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        raise ValueError(f"Action field 'set_camera.{pk}' must be a 2-element sequence.")
                    _parse_finite_action_float(pair[0], f"set_camera.{pk}[0]")
                    _parse_finite_action_float(pair[1], f"set_camera.{pk}[1]")
            if "zoom" in act:
                _parse_finite_action_float(act["zoom"], "set_camera.zoom")
            if "crop_z" in act and act["crop_z"] is not None:
                _validate_crop_z_spec(act["crop_z"], "set_camera.crop_z")
            if "replicate" in act and act["replicate"] is not None:
                rep = act["replicate"]
                if not isinstance(rep, (list, tuple)) or len(rep) != 3:
                    raise ValueError("Action field 'set_camera.replicate' must be a 3-element sequence.")
                for ri, rv in enumerate(rep):
                    val = _parse_finite_action_float(rv, f"set_camera.replicate[{ri}]")
                    if val <= 0.0:
                        raise ValueError(f"Action field 'set_camera.replicate[{ri}]' must be > 0, got {rv!r}.")
            if "boundary" in act and act["boundary"] is not None:
                bnd = act["boundary"]
                if not isinstance(bnd, (list, tuple)) or len(bnd) != 6:
                    raise ValueError("Action field 'set_camera.boundary' must be a 6-element sequence.")
                bvals = [_parse_finite_action_float(bv, f"set_camera.boundary[{bi}]") for bi, bv in enumerate(bnd)]
                for ax in range(3):
                    if bvals[2 * ax + 1] <= bvals[2 * ax]:
                        raise ValueError(f"Action field 'set_camera.boundary' axis {ax} requires min < max.")
        elif kind == "set_lattice_planes":
            for bk in ("replace", "clear"):
                if bk in act and not isinstance(act[bk], bool):
                    raise ValueError(f"Action field 'set_lattice_planes.{bk}' must be true or false.")
            if not act.get("clear"):
                if not isinstance(act.get("planes"), list):
                    raise ValueError("Action 'set_lattice_planes' needs a 'planes' list or \"clear\": true.")
                from atmos_studio.core.crystallography import normalize_lattice_planes

                try:
                    normalize_lattice_planes(act["planes"])
                except ValueError as exc:
                    raise ValueError(f"Action 'set_lattice_planes': {exc}") from exc
        elif kind == "align_view":
            given = [k for k in ("uvw", "hkl") if act.get(k) is not None]
            if len(given) != 1:
                raise ValueError("Action 'align_view' needs exactly one of 'uvw' or 'hkl'.")
            axis_key = given[0]
            vec = act[axis_key]
            if not isinstance(vec, (list, tuple)) or len(vec) != 3:
                raise ValueError(f"Action field 'align_view.{axis_key}' must be a 3-element sequence.")
            comps = [_parse_finite_action_float(v, f"align_view.{axis_key}[{i}]") for i, v in enumerate(vec)]
            if axis_key == "hkl" and any(not c.is_integer() for c in comps):
                raise ValueError(f"Action field 'align_view.hkl' must hold integers, got {vec!r}.")
            if all(c == 0.0 for c in comps):
                raise ValueError(f"Action field 'align_view.{axis_key}' must not be all zero.")
        elif kind == "set_lighting":
            for lk in ("sun_energy", "fill_energy", "rim_energy"):
                if lk in act:
                    _parse_finite_action_float(act[lk], f"set_lighting.{lk}")
        elif kind == "set_render_settings":
            if "samples" in act:
                _parse_action_int(act["samples"], "set_render_settings.samples")
        elif kind == "step_trajectory":
            if "frame" in act:
                rf = act["frame"]
                if str(rf).lower() not in ("first", "last", "next", "prev"):
                    _parse_action_int(rf, "step_trajectory.frame")
        elif kind == "set_isosurface":
            if "isovalue" in act and act["isovalue"] is not None:
                iso_v = _parse_finite_action_float(act["isovalue"], "set_isosurface.isovalue")
                if iso_v == 0.0:
                    raise ValueError("Action field 'set_isosurface.isovalue' must be non-zero.")
            if "alpha" in act and act["alpha"] is not None:
                av = _parse_finite_action_float(act["alpha"], "set_isosurface.alpha")
                if not (0.0 <= av <= 1.0):
                    raise ValueError(f"Action field 'set_isosurface.alpha' must be in [0, 1], got {av}.")
            for ck in ("pos_color", "color_pos", "neg_color", "color_neg"):
                if ck in act and act[ck] is not None:
                    cs = str(act[ck]).strip()
                    if not _HEX_COLOR_RE.fullmatch(cs):
                        raise ValueError(f"Action field 'set_isosurface.{ck}' must be #RRGGBB, got {act[ck]!r}.")
            for sk in ("step", "stride", "downsample"):
                if sk in act and act[sk] is not None:
                    sv = _parse_action_int(act[sk], f"set_isosurface.{sk}")
                    if sv < 1:
                        raise ValueError(f"Action field 'set_isosurface.{sk}' must be >= 1, got {sv}.")
            for st_k in ("style", "finish"):
                if st_k in act and act[st_k] is not None:
                    st_val = str(act[st_k]).strip().lower()
                    if st_val not in ("translucent", "glass", "matte", "glossy", "flat", "studio"):
                        raise ValueError(f"Unsupported isosurface style {act[st_k]!r}.")
            if "format" in act and act["format"] is not None:
                fmt_val = str(act["format"]).strip().lower()
                if fmt_val not in ("auto", "cube", "chgcar", "vasp", "locpot", "elfcar", "aeccar"):
                    raise ValueError(f"Unsupported volumetric format {act['format']!r}.")
        validated.append(act)
    return validated


def _expand_cli_actions_list(raw_cli: Any) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    items = [raw_cli] if isinstance(raw_cli, str) else (list(raw_cli) if isinstance(raw_cli, (list, tuple)) else [])
    for entry in items:
        if isinstance(entry, (str, list, tuple)):
            expanded.extend(translate_cli_to_actions(entry))
    return expanded


def parse_ai_response(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract ``(reply, validated_actions)`` from JSON (including ``cli``/``style``/``view``) or fenced CLI output."""
    text = str(raw_text or "").strip()
    if not text:
        return "No response received from AI provider.", []

    # Strip <think>...</think> blocks emitted by reasoning models
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    if not cleaned:
        cleaned = text

    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE):
        candidates.append(m.group(1).strip())

    # Balanced brace scan across all top-level JSON objects in cleaned text
    balanced: list[str] = []
    idx = 0
    n_len = len(cleaned)
    while idx < n_len:
        start_idx = cleaned.find("{", idx)
        if start_idx < 0:
            break
        depth = 0
        in_str = False
        esc = False
        found_end = -1
        for i in range(start_idx, n_len):
            ch = cleaned[i]
            if esc:
                esc = False
                continue
            if ch == "\\" and in_str:
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        found_end = i
                        break
        if found_end >= 0:
            balanced.append(cleaned[start_idx : found_end + 1])
            idx = found_end + 1
        else:
            break

    # Prefer fenced matches first, then later balanced objects before earlier prose-braces
    all_cands = candidates + list(reversed(balanced))
    parsed_fallback: tuple[str, list[dict[str, Any]]] | None = None
    for cand in all_cands:
        obj: Any = None
        for attempt in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                obj = json.loads(attempt, parse_constant=_reject_nonfinite_json_constant)
                break
            except Exception:
                obj = None
        if not isinstance(obj, dict):
            continue
        try:
            _assert_finite_json_tree(obj, "$")
        except ValueError:
            continue
        reply = str(obj.get("reply") or obj.get("message") or "").strip()
        actions: list[dict[str, Any]] = []
        try:
            if "cli" in obj:
                actions.extend(_expand_cli_actions_list(obj.get("cli")))
            if isinstance(obj.get("style"), dict) and obj["style"]:
                actions.append({"action": "apply_style_json", "style": obj["style"]})
            if isinstance(obj.get("view"), dict) and obj["view"]:
                actions.append({"action": "apply_view_json", "view": obj["view"]})
            raw_actions = obj.get("actions", [])
            if isinstance(raw_actions, list):
                for item in raw_actions:
                    if not isinstance(item, dict):
                        continue
                    act_name = str(item.get("action") or item.get("type") or item.get("op") or "").strip()
                    if not act_name:
                        continue
                    if act_name.lower() == "cli":
                        actions.extend(translate_cli_to_actions(item.get("cmd") or item.get("args") or ""))
                        continue
                    if act_name.lower() == "run_cli_raw":
                        raise ValueError("Untrusted JSON response may not invoke run_cli_raw directly.")
                    clean = dict(item)
                    clean["action"] = act_name
                    actions.append(clean)
            actions = validate_ai_actions_payload(actions)
        except ValueError:
            continue
        if not reply and actions:
            reply = f"Applied {len(actions)} action(s)."
        if any(k in obj for k in ("reply", "actions", "cli", "style", "view", "message")):
            return reply or cleaned, actions
        if parsed_fallback is None:
            parsed_fallback = (reply or cleaned, actions)

    if parsed_fallback is not None:
        return parsed_fallback

    # Fallback: extract atmos / atmos CLI commands from markdown bash blocks or bare lines
    cli_cmds: list[str] = []
    prefixes = ("atmos ", "atmos.exe ", "atmos-studio ")
    for m in re.finditer(r"```(?:bash|sh|shell|powershell)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE):
        blk = m.group(1).replace("\\\n", " ").replace("\\\r\n", " ")
        for line in blk.splitlines():
            s = line.strip()
            if s.startswith(prefixes):
                cli_cmds.append(s)
    if not cli_cmds:
        for line in cleaned.splitlines():
            s = line.strip()
            if s.startswith(prefixes):
                cli_cmds.append(s)
    if cli_cmds:
        try:
            expanded_cli = validate_ai_actions_payload(_expand_cli_actions_list(cli_cmds))
        except ValueError:
            return cleaned, []
        return cleaned, expanded_cli
    return cleaned, []


def _looks_like_auth_error(text: str) -> bool:
    low = str(text or "").lower()
    markers = (
        "not logged in",
        "please run /login",
        "/login",
        "codex login",
        "claude login",
        "authentication required",
        "not authenticated",
        "unauthorized",
        "login required",
    )
    return any(m in low for m in markers)


def _gemini_suggested_alternatives(requested_model: str, *, is_free: bool) -> list[str]:
    """Return suggested same-tier Gemini alternatives when ``requested_model`` is unavailable."""
    pool = (
        ("gemini-flash-latest", "gemini-flash-lite-latest", "gemini-4-hydrogen", "gemini-3.8-flash")
        if is_free
        else ("gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon", "gemini-flash-latest")
    )
    return [m for m in pool if m != requested_model][:3]


_REC_ALT_MODEL_RE = re.compile(r"\(recommended:\s*([^,\)]+)", re.IGNORECASE)


def extract_recommended_alt_model(err_text: str) -> str | None:
    """Extract the first recommended fallback model slug from an Agent error message."""
    m = _REC_ALT_MODEL_RE.search(str(err_text or ""))
    if not m:
        return None
    candidate = m.group(1).strip()
    return candidate or None


def _run_cancellable_subprocess(
    cmd: list[str],
    *,
    prompt: str,
    cwd: str | None,
    timeout_s: float,
    env: dict[str, str],
    cancel_event: threading.Event | None,
) -> tuple[subprocess.CompletedProcess[str], bool]:
    """Run subprocess supporting cooperative cancellation when ``cancel_event`` is supplied."""
    extra_kw = _subprocess_no_window_kwargs()
    if cancel_event is None:
        res = subprocess.run(
            cmd,
            input=prompt,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=env,
            **extra_kw,
        )
        return res, False

    if cancel_event.is_set():
        return subprocess.CompletedProcess(cmd, 1, "", "Cancelled by user."), True

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        **extra_kw,
    )
    out_buf: list[str] = [""]
    err_buf: list[str] = [""]

    def _pump() -> None:
        try:
            o, e = proc.communicate(input=prompt)
            out_buf[0] = o or ""
            err_buf[0] = e or ""
        except Exception:
            pass

    pump_thread = threading.Thread(target=_pump, daemon=True)
    pump_thread.start()
    deadline = time.monotonic() + float(timeout_s)
    cancelled = False
    timed_out = False
    while pump_thread.is_alive():
        if cancel_event.is_set():
            cancelled = True
            try:
                proc.kill()
            except Exception:
                pass
            break
        if time.monotonic() > deadline:
            timed_out = True
            try:
                proc.kill()
            except Exception:
                pass
            break
        pump_thread.join(timeout=0.05)

    pump_thread.join(timeout=1.0)
    if timed_out and not cancelled:
        raise subprocess.TimeoutExpired(cmd, timeout_s, output=out_buf[0], stderr=err_buf[0])
    rc = proc.returncode if proc.returncode is not None else 1
    return subprocess.CompletedProcess(cmd, int(rc), out_buf[0], err_buf[0]), cancelled


def _redact_err(msg: str) -> str:
    from atmos_studio.core.config import _sanitize_report_text

    return _sanitize_report_text(msg)


def run_agent_turn(
    provider: AiProviderInfo,
    prompt: str,
    image_path: str | None = None,
    timeout_s: float = 90.0,
    cwd: str | None = None,
    model: str | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[str, list[dict[str, Any]], str]:
    """Execute one non-interactive AI turn via Google Gemini, ChatGPT Codex CLI, or Claude Code CLI.

    Returns ``(reply_text, actions_list, error_message)``.
    """
    if cancel_event is not None and cancel_event.is_set():
        return "", [], "Cancelled by user."
    if not provider.installed:
        return "", [], provider.install_hint or f"{provider.label} is not installed."

    eff_model = str(model or provider.default_model or "").strip()
    work_dir = cwd if (cwd and Path(cwd).is_dir()) else str(Path.home())
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")

    try:
        if provider.id == "gemini":
            api_key = _resolve_provider_api_key("gemini")
            if api_key:
                requested_model = eff_model or ("gemini-flash-latest" if provider.free_tier else "gemini-4-hydrogen")
                key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
                is_free = _GEMINI_KEY_FREE_TIER_CACHE.get(key_hash, provider.free_tier)
                alts_str = ", ".join(_gemini_suggested_alternatives(requested_model, is_free=is_free))
                parts: list[dict[str, Any]] = [{"text": prompt}]
                if image_path and Path(image_path).is_file():
                    b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
                    parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
                body = json.dumps(
                    {
                        "contents": [{"parts": parts}],
                        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
                    }
                ).encode("utf-8")
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{requested_model}:generateContent"
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                        data = json.loads(resp.read().decode("utf-8", errors="replace"))
                except urllib.error.HTTPError as exc:
                    err_txt = exc.read().decode("utf-8", errors="replace")[:300]
                    if exc.code == 429 and _is_free_tier_zero_quota_error(err_txt):
                        return (
                            "",
                            [],
                            f"Model '{requested_model}' is not available on the Gemini Free Tier (limit: 0). "
                            f"Please switch to a free model in the Model dropdown (recommended: {alts_str}).",
                        )
                    if exc.code in (400, 401, 403) and "api key" in err_txt.lower():
                        return "", [], "Invalid Google AI Studio key. Click 'Key' to update your free Gemini key."
                    if exc.code == 503:
                        return (
                            "",
                            [],
                            f"Model '{requested_model}' is currently unavailable due to high server demand (HTTP 503). "
                            f"Please switch to another model in the Model dropdown (recommended: {alts_str}, "
                            "or add more via 'Extra models...').",
                        )
                    if exc.code == 429:
                        return (
                            "",
                            [],
                            f"Model '{requested_model}' hit a rate or quota limit (HTTP 429). "
                            f"Please wait briefly or switch to another model in the Model dropdown "
                            f"(recommended: {alts_str}, or add more via 'Extra models...').",
                        )
                    if exc.code == 404:
                        return (
                            "",
                            [],
                            f"Model '{requested_model}' is unavailable (HTTP 404). "
                            f"Please switch to another model in the Model dropdown (recommended: {alts_str}).",
                        )
                    return (
                        "",
                        [],
                        _redact_err(
                            f"Gemini HTTP {exc.code} on '{requested_model}': {err_txt} "
                            "(Try switching models in the Model dropdown.)"
                        ),
                    )
                except (TimeoutError, urllib.error.URLError) as exc:
                    if isinstance(exc, TimeoutError) or isinstance(
                        getattr(exc, "reason", None), TimeoutError
                    ) or "timed out" in str(exc).lower():
                        return (
                            "",
                            [],
                            f"Model '{requested_model}' timed out while waiting for a response. "
                            f"Please switch to another model in the Model dropdown (recommended: {alts_str}, "
                            "or add more via 'Extra models...').",
                        )
                    raise
                assert isinstance(data, dict)
                if cancel_event is not None and cancel_event.is_set():
                    return "", [], "Cancelled by user."
                cands = data.get("candidates") or []
                c_parts = (((cands[0] if cands else {}).get("content")) or {}).get("parts") or []
                raw_reply = "".join(str(pt.get("text", "")) for pt in c_parts if isinstance(pt, dict))
                reply, actions = parse_ai_response(raw_reply)
                return reply, actions, ""

            exe = provider.executable
            if not exe:
                return "", [], "Click 'Free Key' to paste a free Google AI Studio key (aistudio.google.com/apikey)."
            proc, was_cancelled = _run_cancellable_subprocess(
                [exe],
                prompt=prompt,
                cwd=work_dir,
                timeout_s=timeout_s,
                env=env,
                cancel_event=cancel_event,
            )
            if was_cancelled or (cancel_event is not None and cancel_event.is_set()):
                return "", [], "Cancelled by user."
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            if _looks_like_auth_error(combined):
                return "", [], "Not signed in to Gemini CLI. Click 'Free Key' or Sign In with Google."
            if proc.returncode != 0 and not (proc.stdout or "").strip():
                return "", [], _redact_err(combined) or f"Gemini exited with status {proc.returncode}"
            reply, actions = parse_ai_response(proc.stdout or combined)
            return reply, actions, ""

        exe = provider.executable
        if not exe:
            return "", [], provider.install_hint

        if provider.id == "codex":
            with tempfile.NamedTemporaryFile(prefix="atomic_codex_", suffix=".txt", delete=False) as tf:
                out_file = tf.name
            try:
                def _run_codex(model_override: str) -> tuple[subprocess.CompletedProcess[str], str, bool]:
                    cmd = [
                        exe,
                        "exec",
                        "--skip-git-repo-check",
                        "--ephemeral",
                        "-s",
                        "read-only",
                        "-C",
                        work_dir,
                        "-o",
                        out_file,
                    ]
                    if model_override and model_override != "auto":
                        cmd.extend(["-c", f'model="{model_override}"'])
                    if image_path and Path(image_path).is_file():
                        cmd.extend(["-i", str(Path(image_path).resolve())])
                    cmd.append("-")
                    p_res, was_canc = _run_cancellable_subprocess(
                        cmd,
                        prompt=prompt,
                        cwd=None,
                        timeout_s=timeout_s,
                        env=env,
                        cancel_event=cancel_event,
                    )
                    m_txt = ""
                    if not was_canc and Path(out_file).is_file():
                        m_txt = Path(out_file).read_text(encoding="utf-8", errors="replace").strip()
                    return p_res, m_txt, was_canc

                proc, msg, was_cancelled = _run_codex(eff_model)
                if was_cancelled or (cancel_event is not None and cancel_event.is_set()):
                    return "", [], "Cancelled by user."
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                low_comb = combined.lower()
                if (
                    proc.returncode != 0
                    and not msg
                    and eff_model in ("", "auto")
                    and any(tok in low_comb for tok in ("not supported", "does not have access", "model"))
                    and not _looks_like_auth_error(combined)
                ):
                    proc, msg, was_cancelled = _run_codex("gpt-5-codex-mini")
                    if was_cancelled or (cancel_event is not None and cancel_event.is_set()):
                        return "", [], "Cancelled by user."
                    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                if proc.returncode != 0 and not msg:
                    if _looks_like_auth_error(combined):
                        return "", [], "Not signed in to Codex CLI. Click 'Sign In' to log in with your ChatGPT account."
                    return "", [], _redact_err(combined.strip()) or f"Codex exited with status {proc.returncode}"
                if not msg:
                    msg = proc.stdout.strip() or combined.strip()
                if _looks_like_auth_error(msg) and not msg.lstrip().startswith("{"):
                    return "", [], "Not signed in to Codex CLI. Click 'Sign In' to log in with your ChatGPT account."
                reply, actions = parse_ai_response(msg)
                return reply, actions, ""
            finally:
                try:
                    Path(out_file).unlink(missing_ok=True)
                except Exception:
                    pass

        if provider.id == "claude":
            cmd = [exe, "-p"]
            if eff_model and eff_model != "auto":
                cmd.extend(["--model", eff_model])
            proc, was_cancelled = _run_cancellable_subprocess(
                cmd,
                prompt=prompt,
                cwd=work_dir,
                timeout_s=timeout_s,
                env=env,
                cancel_event=cancel_event,
            )
            if was_cancelled or (cancel_event is not None and cancel_event.is_set()):
                return "", [], "Cancelled by user."
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            low_comb = combined.lower()
            if _looks_like_auth_error(combined):
                return "", [], "Not signed in to Claude CLI. Click 'Sign In' to run 'claude auth login' with your Claude Pro subscription."
            if ("hit your" in low_comb and "limit" in low_comb) or "out of usage credits" in low_comb:
                return "", [], _redact_err(combined)
            if proc.returncode != 0 and not (proc.stdout or "").strip():
                return "", [], _redact_err(combined) or f"Claude exited with status {proc.returncode}"
            reply, actions = parse_ai_response(proc.stdout or combined)
            return reply, actions, ""

        return "", [], f"Unsupported AI provider: {provider.id}"
    except subprocess.TimeoutExpired:
        return "", [], f"{provider.label} timed out after {int(timeout_s)}s."
    except Exception as exc:
        return "", [], _redact_err(str(exc))
