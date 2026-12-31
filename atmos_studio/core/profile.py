"""Persistent Research Profile, standing memory instructions, and local preference learning.

Stores global user preferences and learned usage habits in ``~/.atmos/research_profile.json``
and supports optional project-local overrides in ``.atmos-profile.json``.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

from atmos_studio.core.patch import atomic_write_json
from atmos_studio.core.schema import SCHEMA_VERSION

logger = logging.getLogger(__name__)

DEFAULT_RESEARCH_PROFILE: dict[str, Any] = {
    "schema_version": SCHEMA_VERSION,
    "research_topic": "",
    "target_journal": "",
    "preferred_backdrop": "Auto",
    "preferred_palette": "Auto",
    "preferred_style_notes": "",
    "language": "auto",
    "gui_mode": "auto",
    "custom_instructions": "",
    "learned_stats": {
        "backdrop": {},
        "palette": {},
        "texture": {},
        "atom_style": {},
        "proposal_focus": {},
        "proposal_style": {},
        "proposal_output": {},
        "polyhedra_used": 0,
        "polyhedra_off": 0,
        "director_kept": 0,
        "director_undone": 0,
    },
}

_TEXT_FIELDS: tuple[str, ...] = (
    "research_topic",
    "target_journal",
    "preferred_backdrop",
    "preferred_palette",
    "preferred_style_notes",
    "language",
    "gui_mode",
    "custom_instructions",
)

_GUI_MODES: tuple[str, ...] = ("auto", "headless", "on_request", "on_edit")

_COUNT_BUCKETS: tuple[str, ...] = (
    "backdrop",
    "palette",
    "texture",
    "atom_style",
    "proposal_focus",
    "proposal_style",
    "proposal_output",
)


_FIELD_MAX_CHARS: dict[str, int] = {
    "research_topic": 120,
    "target_journal": 80,
    "preferred_style_notes": 240,
    "custom_instructions": 300,
}
MAX_PROFILE_PROMPT_CHARS: int = 650


def research_profile_path() -> Path:
    """Return global path ``~/.atmos/research_profile.json``."""
    return Path.home() / ".atmos" / "research_profile.json"


def _normalize_learned(raw: Any) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULT_RESEARCH_PROFILE["learned_stats"])
    if not isinstance(raw, dict):
        return out
    for b in _COUNT_BUCKETS:
        src = raw.get(b)
        if isinstance(src, dict):
            clean: dict[str, int] = {}
            for k, v in src.items():
                ks = str(k or "").strip()[:48]
                if ks:
                    try:
                        iv = int(v)
                        if iv > 0:
                            clean[ks] = min(100000, iv)
                    except (TypeError, ValueError):
                        pass
            # Cap bucket size to top 16 entries so JSON stays compact
            if len(clean) > 16:
                clean = dict(sorted(clean.items(), key=lambda kv: (-kv[1], kv[0]))[:16])
            out[b] = clean
    for sc_k in ("polyhedra_used", "polyhedra_off", "director_kept", "director_undone"):
        try:
            out[sc_k] = max(0, min(100000, int(raw.get(sc_k, 0))))
        except (TypeError, ValueError):
            out[sc_k] = 0
    return out


def _normalize_profile(raw: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(DEFAULT_RESEARCH_PROFILE)
    if not isinstance(raw, dict):
        return out
    for k in _TEXT_FIELDS:
        if k in raw and raw[k] is not None:
            v = str(raw[k]).strip()
            if k == "language":
                v = v.lower() if v.lower() in ("auto", "ko", "en") else "auto"
            elif k == "gui_mode":
                v = v.lower() if v.lower() in _GUI_MODES else "auto"
            elif k == "preferred_backdrop":
                low = v.lower()
                v = {"white": "White", "dark": "Dark", "transparent": "Transparent", "auto": "Auto"}.get(low, "Auto")
            elif k == "preferred_palette":
                low = v.lower()
                v = {"jmol": "jmol", "okabe_ito": "okabe_ito", "tol_muted": "tol_muted", "auto": "Auto"}.get(low, "Auto")
            max_len = _FIELD_MAX_CHARS.get(k, 80)
            out[k] = v[:max_len]
    out["learned_stats"] = _normalize_learned(raw.get("learned_stats"))
    out["schema_version"] = SCHEMA_VERSION
    return out


def load_research_profile(
    *,
    global_path: Path | None = None,
    project_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load global Research Profile merged with optional project-local ``.atmos-profile.json``."""
    gp = Path(global_path).expanduser().resolve() if global_path is not None else research_profile_path()
    base = copy.deepcopy(DEFAULT_RESEARCH_PROFILE)
    if gp.is_file():
        try:
            loaded = json.loads(gp.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base = _normalize_profile(loaded)
        except (OSError, ValueError):
            pass

    if project_dir is not None:
        pd = Path(project_dir).expanduser()
        if pd.is_file():
            pd = pd.parent
        local_p = pd / ".atmos-profile.json"
        if local_p.is_file():
            try:
                loc = json.loads(local_p.read_text(encoding="utf-8"))
                if isinstance(loc, dict):
                    raw_local_gui = loc.get("gui_mode")
                    raw_local_gui_s = str(raw_local_gui).strip().lower() if raw_local_gui is not None else ""
                    norm_loc = _normalize_profile(loc)
                    for k in _TEXT_FIELDS:
                        val = norm_loc[k]
                        if val and not (
                            k in ("language", "gui_mode", "preferred_backdrop", "preferred_palette")
                            and val.lower() == "auto"
                        ):
                            base[k] = val
                    if raw_local_gui_s and raw_local_gui_s not in _GUI_MODES:
                        logger.warning(
                            "Invalid local gui_mode %r in %s; failing closed to 'headless'.",
                            raw_local_gui,
                            local_p,
                        )
                        base["gui_mode"] = "headless"
            except (OSError, ValueError):
                pass
    return base


def save_research_profile(
    profile: dict[str, Any],
    *,
    target_path: Path | None = None,
) -> Path:
    """Atomically save normalized Research Profile JSON."""
    dest = Path(target_path).expanduser().resolve() if target_path is not None else research_profile_path()
    norm = _normalize_profile(profile)
    atomic_write_json(dest, norm)
    return dest


def record_preference_event(
    event_data: dict[str, Any],
    *,
    target_path: Path | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Increment local preference statistics from user actions (proposal picks, exports, director keep/undo)."""
    prof = load_research_profile(global_path=target_path)
    stats = prof.setdefault("learned_stats", _normalize_learned(None))

    for b in _COUNT_BUCKETS:
        raw_val = event_data.get(b)
        if raw_val is None and b == "texture":
            raw_val = event_data.get("finish")
        if raw_val is not None and str(raw_val).strip():
            key = str(raw_val).strip()[:48]
            bucket = stats.setdefault(b, {})
            bucket[key] = int(bucket.get(key, 0)) + 1

    if "polyhedra" in event_data:
        if bool(event_data["polyhedra"]):
            stats["polyhedra_used"] = int(stats.get("polyhedra_used", 0)) + 1
        else:
            stats["polyhedra_off"] = int(stats.get("polyhedra_off", 0)) + 1

    if "director_outcome" in event_data:
        out_str = str(event_data["director_outcome"]).strip().lower()
        if out_str == "kept":
            stats["director_kept"] = int(stats.get("director_kept", 0)) + 1
        elif out_str == "undone":
            stats["director_undone"] = int(stats.get("director_undone", 0)) + 1

    if persist:
        save_research_profile(prof, target_path=target_path)
    return prof


def reset_learned_preferences(*, target_path: Path | None = None, persist: bool = True) -> dict[str, Any]:
    """Reset auto-learned preference counters while preserving explicit user profile settings."""
    prof = load_research_profile(global_path=target_path)
    prof["learned_stats"] = _normalize_learned(None)
    if persist:
        save_research_profile(prof, target_path=target_path)
    return prof


def _top_bucket_choice(bucket: dict[str, int], *, min_total: int = 2) -> tuple[str, float, int] | None:
    if not isinstance(bucket, dict) or not bucket:
        return None
    total = sum(int(v) for v in bucket.values() if int(v) > 0)
    if total < min_total:
        return None
    best_k, best_v = max(bucket.items(), key=lambda kv: (int(kv[1]), kv[0]))
    return (str(best_k), float(best_v) / float(total), total)


def summarize_learned_preferences(profile: dict[str, Any] | None) -> dict[str, Any]:
    """Extract statistically dominant learned habits for smarter proposals and AI prompts."""
    if not isinstance(profile, dict):
        return {"has_data": False, "summary_line": "", "preferred": {}}
    stats = _normalize_learned(profile.get("learned_stats"))
    preferred: dict[str, str] = {}
    bits: list[str] = []

    for bucket_key, label in (
        ("backdrop", "backdrop"),
        ("palette", "palette"),
        ("texture", "finish"),
        ("atom_style", "atom_style"),
        ("proposal_style", "guided_style"),
        ("proposal_focus", "guided_focus"),
        ("proposal_output", "guided_output"),
    ):
        top = _top_bucket_choice(stats.get(bucket_key, {}), min_total=2)
        if top is not None:
            k_best, ratio, tot = top
            if ratio >= 0.55:
                preferred[bucket_key] = k_best
                bits.append(f"{label}={k_best} ({int(round(ratio * 100))}% of {tot})")

    p_on = int(stats.get("polyhedra_used", 0))
    p_off = int(stats.get("polyhedra_off", 0))
    if p_on + p_off >= 3 and p_on / float(p_on + p_off) >= 0.65:
        preferred["polyhedra"] = "on"
        bits.append(f"polyhedra=on ({int(round(100.0 * p_on / (p_on + p_off)))}%)")

    kept = int(stats.get("director_kept", 0))
    undone = int(stats.get("director_undone", 0))
    if kept + undone >= 2:
        bits.append(f"director_accept={kept}/{kept + undone}")

    return {
        "has_data": bool(bits),
        "summary_line": ", ".join(bits),
        "preferred": preferred,
    }


def effective_gui_mode(profile: dict[str, Any] | None) -> str:
    """Resolve effective MCP GUI launch policy (``auto`` resolves to ``headless`` by default)."""
    if not isinstance(profile, dict):
        return "headless"
    raw = str(profile.get("gui_mode") or "auto").strip().lower()
    if raw in ("on_request", "on_edit"):
        return raw
    return "headless"


def has_research_profile_content(profile: dict[str, Any] | None) -> bool:
    if not isinstance(profile, dict):
        return False
    if any(
        bool(str(profile.get(k) or "").strip())
        for k in ("research_topic", "target_journal", "preferred_style_notes", "custom_instructions")
    ):
        return True
    for k in ("language", "gui_mode", "preferred_backdrop", "preferred_palette"):
        v = str(profile.get(k) or "auto").strip().lower()
        if v and v != "auto":
            return True
    return bool(summarize_learned_preferences(profile).get("has_data", False))


def format_profile_prompt_block(profile: dict[str, Any] | None) -> str:
    """Return compact (~60-110 token) standing instruction + learned habit block for AI & MCP."""
    if not has_research_profile_content(profile):
        return ""
    assert profile is not None
    lines: list[str] = ["USER RESEARCH PROFILE & MEMORY (honor unless overridden by current prompt):"]
    if str(profile.get("research_topic") or "").strip():
        lines.append(f"- Research topic: {str(profile['research_topic']).strip()}")
    if str(profile.get("target_journal") or "").strip():
        lines.append(f"- Target venue/journal: {str(profile['target_journal']).strip()}")
    bd = str(profile.get("preferred_backdrop") or "Auto").strip()
    if bd.lower() != "auto":
        lines.append(f"- Preferred backdrop: {bd}")
    pal = str(profile.get("preferred_palette") or "Auto").strip()
    if pal.lower() != "auto":
        lines.append(f"- Preferred palette: {pal}")
    if str(profile.get("preferred_style_notes") or "").strip():
        lines.append(f"- Preferred visual style: {str(profile['preferred_style_notes']).strip()}")
    lang = str(profile.get("language") or "auto").strip().lower()
    if lang == "ko":
        lines.append("- Preferred response language: Korean (always reply & write proposals in Korean)")
    elif lang == "en":
        lines.append("- Preferred response language: English (always reply & write proposals in English)")
    gm = str(profile.get("gui_mode") or "auto").strip().lower()
    if gm in ("headless", "on_request", "on_edit"):
        lines.append(f"- Preferred GUI launch mode: {gm}")
    if str(profile.get("custom_instructions") or "").strip():
        lines.append(f"- Standing instructions: {str(profile['custom_instructions']).strip()}")
    learned = summarize_learned_preferences(profile)
    if learned["has_data"]:
        lines.append(f"- Learned habits: {learned['summary_line'][:140]}")
    block = "\n".join(lines)
    if len(block) > MAX_PROFILE_PROMPT_CHARS:
        block = block[: MAX_PROFILE_PROMPT_CHARS - 3].rstrip() + "..."
    return block
