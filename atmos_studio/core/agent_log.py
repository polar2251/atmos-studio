"""Persistent daily JSONL logger for Studio Agent prompts, responses, actions & errors (Qt-free).

Writes UTF-8 JSONL files to ``~/.atmos/logs/agent_YYYYMMDD.jsonl`` so users and
developers can inspect exactly why the Studio Agent, Guide Me, Auto-Director, or
Findings chips modified a scene.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
from typing import Any, Sequence

from atmos_studio.core.config import _sanitize_report_text

_MAX_STR_LEN = 4000
_MAX_LIST_ITEMS = 60
_RETENTION_DAYS = 30


def agent_log_dir(base_dir: Path | None = None) -> Path:
    """Return the directory where daily Studio Agent JSONL logs are stored."""
    if base_dir is not None:
        return Path(base_dir).expanduser().resolve()
    return (Path.home() / ".atmos" / "logs").resolve()


def current_agent_log_path(*, log_dir: Path | None = None, now: datetime | None = None) -> Path:
    """Return today's Studio Agent JSONL log file path."""
    dt = now or datetime.now().astimezone()
    return agent_log_dir(log_dir) / f"agent_{dt.strftime('%Y%m%d')}.jsonl"


def _sanitize_value(val: Any, *, depth: int = 0) -> Any:
    if depth > 6:
        return _sanitize_report_text(str(val)[:200])
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        clean = _sanitize_report_text(val)
        if len(clean) > _MAX_STR_LEN:
            return clean[:_MAX_STR_LEN] + f"... [+{len(clean) - _MAX_STR_LEN} chars]"
        return clean
    if isinstance(val, Path):
        return _sanitize_report_text(str(val))
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for idx, (k, v) in enumerate(val.items()):
            if idx >= _MAX_LIST_ITEMS:
                out["_truncated_keys"] = len(val) - _MAX_LIST_ITEMS
                break
            out[_sanitize_report_text(str(k))] = _sanitize_value(v, depth=depth + 1)
        return out
    if isinstance(val, (list, tuple, set)):
        seq = list(val)
        clipped = [_sanitize_value(x, depth=depth + 1) for x in seq[:_MAX_LIST_ITEMS]]
        if len(seq) > _MAX_LIST_ITEMS:
            clipped.append(f"... [+{len(seq) - _MAX_LIST_ITEMS} items]")
        return clipped
    return _sanitize_report_text(str(val)[:500])


def _prune_old_logs(directory: Path, *, now: datetime, keep_days: int = _RETENTION_DAYS) -> None:
    try:
        cutoff = (now - timedelta(days=max(1, int(keep_days)))).date()
        for p in directory.glob("agent_*.jsonl"):
            stem = p.stem
            if len(stem) != len("agent_YYYYMMDD"):
                continue
            try:
                fdate = datetime.strptime(stem[6:], "%Y%m%d").date()
            except ValueError:
                continue
            if fdate < cutoff:
                p.unlink(missing_ok=True)
    except Exception:
        pass


def append_agent_log(
    event_type: str,
    payload: dict[str, Any] | None = None,
    *,
    log_dir: Path | None = None,
    now: datetime | None = None,
) -> Path | None:
    """Append one structured JSONL record to today's Studio Agent log file."""
    try:
        dt = now or datetime.now().astimezone()
        dest = current_agent_log_path(log_dir=log_dir, now=dt)
        dest.parent.mkdir(parents=True, exist_ok=True)
        is_new_file = not dest.exists()
        record: dict[str, Any] = {
            "ts": dt.isoformat(timespec="seconds"),
            "event": _sanitize_report_text(str(event_type or "event").strip()),
        }
        if isinstance(payload, dict):
            for k, v in payload.items():
                record[_sanitize_report_text(str(k))] = _sanitize_value(v)
        line = json.dumps(record, ensure_ascii=False)
        with dest.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if is_new_file:
            if os.name != "nt":
                try:
                    os.chmod(dest, 0o600)
                except OSError:
                    pass
            _prune_old_logs(dest.parent, now=dt)
        return dest
    except Exception:
        return None


def read_recent_agent_logs(
    limit: int = 80,
    *,
    log_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Read up to ``limit`` most recent Studio Agent JSONL records in chronological order."""
    directory = agent_log_dir(log_dir)
    if not directory.is_dir():
        return []
    files = sorted(directory.glob("agent_*.jsonl"), reverse=True)
    collected: list[dict[str, Any]] = []
    cap = max(1, int(limit))
    for path in files:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        for raw in reversed(lines):
            raw_s = raw.strip()
            if not raw_s:
                continue
            try:
                obj = json.loads(raw_s)
                if isinstance(obj, dict):
                    collected.append(obj)
            except Exception:
                continue
            if len(collected) >= cap:
                break
        if len(collected) >= cap:
            break
    collected.reverse()
    return collected


def format_agent_log_text(entries: Sequence[dict[str, Any]]) -> str:
    """Format JSONL log entries into readable multi-line diagnostic text."""
    if not entries:
        return "No Studio Agent activity has been logged yet."
    blocks: list[str] = []
    for rec in entries:
        ts = str(rec.get("ts") or "")
        ev = str(rec.get("event") or "event")
        parts: list[str] = [f"[{ts}] {ev}"]
        for key in (
            "file",
            "provider",
            "model",
            "round",
            "source",
            "step",
            "option",
            "prompt",
            "reply",
            "diff",
            "applied",
            "out_path",
            "outcome",
            "error",
        ):
            val = rec.get(key)
            if val not in (None, "", [], {}):
                s = str(val)
                if len(s) > 260:
                    s = s[:257] + "..."
                parts.append(f"  {key}: {s}")
        acts = rec.get("actions")
        if isinstance(acts, list) and acts:
            parts.append(f"  actions ({len(acts)}): {json.dumps(acts, ensure_ascii=False)[:420]}")
        blocks.append("\n".join(parts))
    return "\n\n".join(blocks)
