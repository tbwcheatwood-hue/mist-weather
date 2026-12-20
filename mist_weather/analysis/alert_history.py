"""Persistent alert history and short-window trend summaries (no Qt, no network)."""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..util import iso_utc, parse_time, utcnow

HISTORY_KEYS = ("id", "event", "severity", "lifecycle", "timestamp", "headline", "expires")


def _as_time(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return parse_time(str(value))


def _normalise_entry(entry: Any) -> dict[str, Any] | None:
    if not isinstance(entry, dict):
        return None
    alert_id = str(entry.get("id") or "").strip()
    if not alert_id:
        return None
    event = str(entry.get("event") or "Alert").strip() or "Alert"
    lifecycle = str(entry.get("lifecycle") or "new").strip().lower()
    if lifecycle not in {"new", "upgraded", "cancelled"}:
        lifecycle = "new"
    timestamp = entry.get("timestamp")
    ts_text = iso_utc(_as_time(timestamp)) or iso_utc(utcnow())
    expires = entry.get("expires")
    exp_text = iso_utc(_as_time(expires)) if expires else ""
    return {
        "id": alert_id,
        "event": event,
        "severity": str(entry.get("severity") or "Unknown").strip() or "Unknown",
        "lifecycle": lifecycle,
        "timestamp": ts_text or "",
        "headline": str(entry.get("headline") or "").strip(),
        "expires": exp_text or "",
    }


def load_history(path: str | Path | None) -> list[dict[str, Any]]:
    """Load history from disk. Missing or corrupt files return an empty list."""
    if path is None:
        return []
    target = Path(path).expanduser()
    try:
        if not target.exists():
            return []
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    if isinstance(raw, dict):
        raw = raw.get("events")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        norm = _normalise_entry(item)
        if norm is not None:
            out.append(norm)
    return out


def save_history(path: str | Path | None, events: list[dict[str, Any]]) -> Path | None:
    """Atomically write history JSON. Failures are swallowed by callers."""
    if path is None:
        return None
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"events": list(events or [])}, ensure_ascii=False, indent=2) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


def _entry_from_alert(alert: Any, change_kind: str, now: datetime) -> dict[str, Any] | None:
    if isinstance(alert, dict):
        get = alert.get
    else:
        get = lambda key, default=None: getattr(alert, key, default)  # noqa: E731
    aid = str(get("id", "") or "").strip()
    if not aid:
        return None
    kind = str(change_kind or "new").strip().lower()
    if kind in {"upgraded", "upgrade", "updated"}:
        kind = "upgraded"
    elif kind in {"cancelled", "canceled", "cancel"}:
        kind = "cancelled"
    else:
        kind = "new"
    expires = get("expires", None)
    exp_dt = _as_time(expires)
    return {
        "id": aid,
        "event": str(get("event", "Alert") or "Alert"),
        "severity": str(get("severity", "Unknown") or "Unknown"),
        "lifecycle": kind,
        "timestamp": iso_utc(now) or "",
        "headline": str(get("headline", "") or ""),
        "expires": iso_utc(exp_dt) if exp_dt else "",
    }


def append_events(events: list[dict[str, Any]], history: list[dict[str, Any]] | None,
                  new_entries: Any, *, now: datetime | None = None,
                  max_entries: int = 500) -> list[dict[str, Any]]:
    """Return a new history list with events added and trimmed.

    ``new_entries`` accepts a list of dicts, a list of ``(alert, change_kind)``
    pairs, or ``(OfficialAlert, change_kind)`` tuples. Duplicate id+lifecycle
    entries inside the same 60-second window are ignored.
    """
    stamp = _as_time(now) or utcnow()
    out = [n for n in (_normalise_entry(x) for x in (history or [])) if n is not None]
    items = list(new_entries or [])
    pending: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            norm = _normalise_entry(item)
            if norm is not None:
                pending.append(norm)
            continue
        if isinstance(item, (tuple, list)) and len(item) == 2:
            entry = _entry_from_alert(item[0], str(item[1]), stamp)
            if entry is not None:
                pending.append(entry)
    existing = {(e["id"], e["lifecycle"], e["timestamp"][:16]) for e in out}
    for entry in pending:
        key = (entry["id"], entry["lifecycle"], entry["timestamp"][:16])
        if key in existing:
            continue
        existing.add(key)
        out.append(entry)
    out.sort(key=lambda e: str(e.get("timestamp") or ""))
    limit = max(1, int(max_entries))
    if len(out) > limit:
        out = out[-limit:]
    return out


def events_from_changes(changes: Any, *, now: datetime | None = None) -> list[dict[str, Any]]:
    """Convert ``(alert, change_kind)`` pairs into history entries."""
    stamp = _as_time(now) or utcnow()
    out: list[dict[str, Any]] = []
    for item in list(changes or []):
        if isinstance(item, dict):
            norm = _normalise_entry(item)
            if norm:
                out.append(norm)
            continue
        if isinstance(item, (tuple, list)) and len(item) == 2:
            entry = _entry_from_alert(item[0], str(item[1]), stamp)
            if entry:
                out.append(entry)
    return out


def summarize_history(history: list[dict[str, Any]] | None, *, now: datetime | None = None,
                      hours: float = 24) -> dict[str, Any]:
    """Summarize events in the last ``hours`` hours."""
    current = _as_time(now) or utcnow()
    window = max(1.0, float(hours or 24))
    cutoff = current - timedelta(hours=window)
    entries = [n for n in (_normalise_entry(x) for x in (history or [])) if n is not None]
    recent: list[dict[str, Any]] = []
    for entry in entries:
        ts = _as_time(entry.get("timestamp"))
        if ts is not None and cutoff <= ts <= current + timedelta(minutes=5):
            recent.append(entry)
    summary = {
        "total": len(recent),
        "new": 0,
        "upgraded": 0,
        "cancelled": 0,
        "active": 0,
        "by_event": {},
        "by_severity": {},
        "items": [],
        "window_hours": window,
        "has_data": bool(entries),
    }
    seen_status: dict[str, str] = {}
    for entry in recent:
        lifecycle = entry["lifecycle"]
        if lifecycle in {"new", "upgraded", "cancelled"}:
            summary[lifecycle] += 1
        event = entry["event"] or "Alert"
        summary["by_event"][event] = int(summary["by_event"].get(event, 0)) + 1
        severity = entry["severity"] or "Unknown"
        summary["by_severity"][severity] = int(summary["by_severity"].get(severity, 0)) + 1
        seen_status[entry["id"]] = lifecycle
    summary["active"] = sum(1 for value in seen_status.values() if value != "cancelled")
    recent.sort(key=lambda e: str(e.get("timestamp") or ""), reverse=True)
    summary["items"] = recent[:20]
    return summary


__all__ = [
    "HISTORY_KEYS",
    "append_events",
    "events_from_changes",
    "load_history",
    "save_history",
    "summarize_history",
]
