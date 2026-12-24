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


# ---------------------------------------------------------------------------
# Outbound alert dispatch: dedup + cooldown, payload builders, non-blocking send
# ---------------------------------------------------------------------------
import threading
from urllib.parse import urlparse

import requests

DEFAULT_DISPATCH_COOLDOWN = 900.0
DEFAULT_DISPATCH_TIMEOUT = 5.0


def _alert_get(alert: Any, key: str, default: Any = None) -> Any:
    if isinstance(alert, dict):
        return alert.get(key, default)
    return getattr(alert, key, default)


def alert_change_key(alert: Any, change_kind: str) -> str:
    """Stable dedup key for one alert lifecycle change."""
    aid = str(_alert_get(alert, "id", "") or "").strip()
    kind = str(change_kind or "new").strip().lower()
    event = str(_alert_get(alert, "event", "") or "").strip()
    tag = getattr(alert, "warning_tags", None) if not isinstance(alert, dict) else None
    rank = int(getattr(tag, "severity_rank", 0) or 0)
    return f"{aid}|{kind}|{event}|{rank}"


def validate_dispatch_url(url: str, *, allow_http: bool = True) -> tuple[bool, str]:
    """Allow only absolute http(s) URLs without embedded credentials."""
    text = str(url or "").strip()
    if not text:
        return False, "empty URL"
    try:
        parsed = urlparse(text)
    except ValueError:
        return False, "invalid URL"
    if parsed.scheme not in ({"http", "https"} if allow_http else {"https"}):
        return False, "URL must use https (or http)"
    if any(ch.isspace() or ord(ch) < 32 for ch in text):
        return False, "URL contains whitespace or control characters"
    if not parsed.netloc or "@" in parsed.netloc or not parsed.hostname:
        return False, "URL host missing or contains credentials"
    return True, ""


class DispatchDeduper:
    """Tracks dispatched alert changes with a cooldown window.

    State is kept in memory and optionally persisted atomically to ``path``.
    """

    def __init__(self, path: str | Path | None = None, *, cooldown_seconds: float = DEFAULT_DISPATCH_COOLDOWN,
                 now_fn: Any = None):
        self.path = Path(path).expanduser() if path is not None else None
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.now_fn = now_fn or utcnow
        self._lock = threading.Lock()
        self._sent: dict[str, datetime] = {}
        self._inflight: set[str] = set()
        self._load()

    def _load(self) -> None:
        if self.path is None:
            return
        try:
            if not self.path.exists():
                return
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        entries = raw.get("sent") if isinstance(raw, dict) else None
        if not isinstance(entries, dict):
            return
        for key, ts in entries.items():
            parsed = _as_time(ts)
            if parsed is not None:
                self._sent[str(key)] = parsed

    def _save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"sent": {k: iso_utc(v) for k, v in self._sent.items()}}
            fd, tmp = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=str(self.path.parent))
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, self.path)
            except Exception:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        except OSError:
            pass

    def should_send(self, key: str, *, now: datetime | None = None) -> bool:
        stamp = _as_time(now) or _as_time(self.now_fn()) or utcnow()
        with self._lock:
            last = self._sent.get(str(key))
            if last is None:
                return True
            return (stamp - last).total_seconds() >= self.cooldown_seconds

    def try_begin(self, key: str, *, now: datetime | None = None) -> bool:
        """Reserve a key for one dispatch; guards against concurrent duplicates."""
        text = str(key)
        stamp = _as_time(now) or _as_time(self.now_fn()) or utcnow()
        with self._lock:
            if text in self._inflight:
                return False
            last = self._sent.get(text)
            if last is not None and (stamp - last).total_seconds() < self.cooldown_seconds:
                return False
            self._inflight.add(text)
            return True

    def release(self, key: str) -> None:
        """Release an in-flight reservation after a failed send."""
        with self._lock:
            self._inflight.discard(str(key))

    def mark_sent(self, key: str, *, now: datetime | None = None) -> None:
        stamp = _as_time(now) or _as_time(self.now_fn()) or utcnow()
        with self._lock:
            self._sent[str(key)] = stamp
            self._inflight.discard(str(key))
            self._prune_locked(stamp)
            self._save()

    def _prune_locked(self, now: datetime, *, max_entries: int = 500) -> None:
        if len(self._sent) <= max_entries:
            return
        keep = sorted(self._sent.items(), key=lambda kv: kv[1])[-max_entries:]
        self._sent = dict(keep)

    def clear(self) -> None:
        with self._lock:
            self._sent.clear()
            self._save()

    def snapshot(self) -> dict[str, str]:
        with self._lock:
            return {k: iso_utc(v) or "" for k, v in self._sent.items()}


def _place_fields(place: Any) -> dict[str, Any]:
    if place is None:
        return {}
    if isinstance(place, dict):
        return {"id": place.get("id", ""), "name": place.get("name", place.get("label", "")),
                "lat": place.get("lat"), "lon": place.get("lon")}
    return {"id": getattr(place, "id", ""),
            "name": getattr(place, "label", None) or getattr(place, "name", ""),
            "lat": getattr(place, "lat", None), "lon": getattr(place, "lon", None)}


def build_alert_event(alert: Any, change_kind: str, *, place: Any = None,
                      now: datetime | None = None) -> dict[str, Any]:
    """Normalize one alert change into a JSON-safe event dictionary."""
    stamp = _as_time(now) or utcnow()
    tag = None
    try:
        from .alerts import parse_warning_tags
        tag = parse_warning_tags(alert)
    except Exception:
        tag = None
    expires = _as_time(_alert_get(alert, "expires")) or _as_time(_alert_get(alert, "ends"))
    return {
        "id": str(_alert_get(alert, "id", "") or ""),
        "kind": str(change_kind or "new"),
        "event": str(_alert_get(alert, "event", "Weather alert") or "Weather alert"),
        "headline": str(_alert_get(alert, "headline", "") or ""),
        "severity": str(_alert_get(alert, "severity", "Unknown") or "Unknown"),
        "urgency": str(_alert_get(alert, "urgency", "Unknown") or "Unknown"),
        "certainty": str(_alert_get(alert, "certainty", "Unknown") or "Unknown"),
        "area": str(_alert_get(alert, "area_desc", "") or ""),
        "issued": iso_utc(_as_time(_alert_get(alert, "issued"))),
        "expires": iso_utc(expires) if expires else "",
        "url": str(_alert_get(alert, "url", "") or ""),
        "source_id": str(_alert_get(alert, "source_id", "") or ""),
        "escalation": {
            "rank": int(getattr(tag, "severity_rank", 0) or 0) if tag else 0,
            "label": str(getattr(tag, "label", "") or "") if tag else "",
            "tornado": str(getattr(tag, "tornado", "") or "") if tag else "",
            "hail_inches": getattr(tag, "hail_inches", None) if tag else None,
            "wind_mph": getattr(tag, "wind_mph", None) if tag else None,
            "pds": bool(getattr(tag, "pds", False)) if tag else False,
            "tornado_emergency": bool(getattr(tag, "tornado_emergency", False)) if tag else False,
            "flash_flood_emergency": bool(getattr(tag, "flash_flood_emergency", False)) if tag else False,
            "destructive": bool(getattr(tag, "destructive", False)) if tag else False,
        },
        "place": _place_fields(place),
        "timestamp": iso_utc(stamp) or "",
        "source": "MIST weather workstation",
    }


def build_webhook_payload(alert: Any, change_kind: str, *, place: Any = None,
                          now: datetime | None = None) -> dict[str, Any]:
    event = build_alert_event(alert, change_kind, place=place, now=now)
    text = f"{event['event']} ({event['kind']})"
    if event["area"]:
        text += f" — {event['area']}"
    if event["escalation"]["label"]:
        text += f" [{event['escalation']['label']}]"
    event["text"] = text
    return event


def build_ntfy_payload(alert: Any, change_kind: str, *, place: Any = None,
                       now: datetime | None = None) -> dict[str, Any]:
    event = build_alert_event(alert, change_kind, place=place, now=now)
    rank = int(event["escalation"]["rank"] or 0)
    priority = 5 if rank >= 150 else 4 if rank >= 55 else 3
    title = f"{event['event']} — {event['kind'].upper()}"
    body_lines = [event["headline"] or event["event"]]
    if event["area"]:
        body_lines.append(f"Area: {event['area']}")
    if event["escalation"]["label"]:
        body_lines.append(f"Tags: {event['escalation']['label']}")
    if event["expires"]:
        body_lines.append(f"Expires: {event['expires']}")
    if event["url"]:
        body_lines.append(event["url"])
    return {
        "title": title,
        "message": "\n".join(body_lines),
        "priority": priority,
        "tags": ["warning", "rotating_light"] if rank >= 100 else ["warning"],
        "click": event["url"],
        "event": event,
    }


def build_hermes_payload(alert: Any, change_kind: str, *, place: Any = None,
                         now: datetime | None = None) -> dict[str, Any]:
    event = build_alert_event(alert, change_kind, place=place, now=now)
    text = f"{event['event']} ({event['kind']})"
    if event["area"]:
        text += f" — {event['area']}"
    if event["escalation"]["label"]:
        text += f" [{event['escalation']['label']}]"
    return {
        "gateway": "hermes",
        "type": "weather_alert",
        "version": 1,
        "text": text,
        "alert": event,
        "source": "mist-weather",
        "timestamp": event["timestamp"],
    }


def dispatch_outbound(
    alert: Any, change_kind: str, config: Any, deduper: DispatchDeduper | None = None,
    *, place: Any = None, session: Any = None, now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Send one alert change to configured webhook / ntfy / Hermes endpoints.

    Disabled or unconfigured channels are skipped. Each send has a short
    timeout and errors are returned, never raised. Call from a worker thread
    (or use ``dispatch_outbound_async``) so the UI never blocks.
    """
    results: list[dict[str, Any]] = []
    if config is None or not bool(getattr(config, "enabled", False)):
        return results
    dedup_key = None
    if deduper is not None:
        dedup_key = alert_change_key(alert, change_kind)
        if not deduper.try_begin(dedup_key, now=now):
            return [{"channel": "dedup", "ok": False, "skipped": True, "detail": "cooldown"}]
    sess = session if session is not None else requests
    timeout = float(getattr(config, "timeout", DEFAULT_DISPATCH_TIMEOUT) or DEFAULT_DISPATCH_TIMEOUT)
    headers_base = {"User-Agent": "MIST-weather/0.3 (local weather workstation)"}

    webhook = str(getattr(config, "webhook_url", "") or "").strip()
    if webhook:
        ok, why = validate_dispatch_url(webhook)
        if not ok:
            results.append({"channel": "webhook", "ok": False, "detail": why})
        else:
            try:
                payload = build_webhook_payload(alert, change_kind, place=place, now=now)
                resp = sess.post(webhook, json=payload, timeout=timeout,
                                 headers={**headers_base, "Content-Type": "application/json"})
                code = int(getattr(resp, "status_code", 0))
                results.append({"channel": "webhook", "ok": 200 <= code < 300, "status": code})
            except Exception as exc:  # noqa: BLE001
                results.append({"channel": "webhook", "ok": False, "detail": str(exc)})

    topic = str(getattr(config, "ntfy_topic", "") or "").strip()
    if topic:
        server = str(getattr(config, "ntfy_server", "") or "https://ntfy.sh").strip().rstrip("/")
        url = f"{server}/{topic.strip('/')}"
        ok, why = validate_dispatch_url(url)
        if not ok:
            results.append({"channel": "ntfy", "ok": False, "detail": why})
        else:
            try:
                payload = build_ntfy_payload(alert, change_kind, place=place, now=now)
                headers = {
                    **headers_base,
                    "Title": payload["title"],
                    "Priority": str(payload["priority"]),
                    "Tags": ",".join(payload["tags"]),
                    "Content-Type": "text/plain; charset=utf-8",
                }
                if payload.get("click"):
                    headers["Click"] = str(payload["click"])
                data = payload["message"].encode("utf-8")
                resp = sess.post(url, data=data, timeout=timeout, headers=headers)
                code = int(getattr(resp, "status_code", 0))
                results.append({"channel": "ntfy", "ok": 200 <= code < 300, "status": code})
            except Exception as exc:  # noqa: BLE001
                results.append({"channel": "ntfy", "ok": False, "detail": str(exc)})

    hermes = str(getattr(config, "hermes_url", "") or "").strip()
    if hermes:
        ok, why = validate_dispatch_url(hermes)
        if not ok:
            results.append({"channel": "hermes", "ok": False, "detail": why})
        else:
            try:
                payload = build_hermes_payload(alert, change_kind, place=place, now=now)
                resp = sess.post(hermes, json=payload, timeout=timeout,
                                 headers={**headers_base, "Content-Type": "application/json"})
                code = int(getattr(resp, "status_code", 0))
                results.append({"channel": "hermes", "ok": 200 <= code < 300, "status": code})
            except Exception as exc:  # noqa: BLE001
                results.append({"channel": "hermes", "ok": False, "detail": str(exc)})

    if deduper is not None and dedup_key is not None:
        if any(r.get("ok") for r in results):
            deduper.mark_sent(dedup_key, now=now)
        else:
            deduper.release(dedup_key)
    return results


def dispatch_outbound_async(
    alert: Any, change_kind: str, config: Any, deduper: DispatchDeduper | None = None,
    *, place: Any = None, now: datetime | None = None, callback: Any = None,
) -> threading.Thread | None:
    """Run :func:`dispatch_outbound` on a daemon thread; returns the thread."""
    if config is None or not bool(getattr(config, "enabled", False)):
        return None
    if not any(str(getattr(config, name, "") or "").strip()
               for name in ("webhook_url", "ntfy_topic", "hermes_url")):
        return None
    if deduper is not None:
        key = alert_change_key(alert, change_kind)
        if not deduper.should_send(key, now=now):
            return None

    def work() -> None:
        results = dispatch_outbound(alert, change_kind, config, deduper, place=place, now=now)
        if callable(callback):
            try:
                callback(results)
            except Exception:
                pass

    thread = threading.Thread(target=work, name="mist-alert-dispatch", daemon=True)
    thread.start()
    return thread


__all__ = [
    "DEFAULT_DISPATCH_COOLDOWN",
    "DEFAULT_DISPATCH_TIMEOUT",
    "DispatchDeduper",
    "HISTORY_KEYS",
    "alert_change_key",
    "append_events",
    "build_alert_event",
    "build_hermes_payload",
    "build_ntfy_payload",
    "build_webhook_payload",
    "dispatch_outbound",
    "dispatch_outbound_async",
    "events_from_changes",
    "load_history",
    "save_history",
    "summarize_history",
    "validate_dispatch_url",
]
