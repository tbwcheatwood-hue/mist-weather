"""Deterministic weekly severe-weather summary.

Pure functions over alert history, SPC outlook polygons and tracked storm
cells. The summary never invents events and reports missing data honestly.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from ..util import utcnow

PERIOD_DAYS = 7


def _pick(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_ts(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _history_records(alert_history: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in list(alert_history or []):
        if isinstance(item, dict):
            ts = _parse_ts(item.get("timestamp") or item.get("ts") or item.get("time")
                           or item.get("recorded_at"))
            event = str(item.get("event") or item.get("title") or "").strip()
            severity = str(item.get("severity") or "Unknown").strip() or "Unknown"
            lifecycle = str(item.get("lifecycle") or item.get("change") or "active").strip().lower()
            aid = str(item.get("id") or item.get("alert_id") or "").strip()
        else:
            ts = _parse_ts(_pick(item, "timestamp") or _pick(item, "ts") or _pick(item, "time")
                           or _pick(item, "recorded_at"))
            event = str(_pick(item, "event", "") or _pick(item, "title", "") or "").strip()
            severity = str(_pick(item, "severity", "Unknown") or "Unknown").strip() or "Unknown"
            lifecycle = str(_pick(item, "lifecycle", "active") or "active").strip().lower()
            aid = str(_pick(item, "id", "") or _pick(item, "alert_id", "") or "").strip()
        out.append({
            "timestamp": ts, "event": event, "severity": severity,
            "lifecycle": lifecycle, "id": aid,
        })
    return out


def _category(event: str) -> str:
    low = event.lower()
    if "warning" in low:
        return "warning"
    if "watch" in low:
        return "watch"
    if "advisory" in low:
        return "advisory"
    return "other"


def _spc_flags(spc_polygons: Any) -> tuple[list[str], dict[str, str]]:
    """Return unique 'Day N: LABEL' flags and day1/day2 labels from polygons."""
    flags: list[str] = []
    seen: set[str] = set()
    day_labels: dict[str, str] = {}
    for poly in list(spc_polygons or []):
        day = _pick(poly, "day", None)
        label = str(_pick(poly, "label", "") or "").strip().upper()
        if not label:
            continue
        try:
            day_i = int(day) if day is not None else 0
        except (TypeError, ValueError):
            day_i = 0
        if day_i not in (1, 2):
            continue
        key = f"day{day_i}"
        if key not in day_labels:
            day_labels[key] = label
        flag = f"Day {day_i}: {label}"
        if flag not in seen:
            seen.add(flag)
            flags.append(flag)
    flags.sort()
    return flags, day_labels


def build_weekly_summary(
    alert_history: Any = None,
    spc_polygons: Any = None,
    storm_cells: Any = None,
    location_label: str = "",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build a factual 7-day severe-weather summary from local state."""
    now_utc = _parse_ts(now) or utcnow()
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    cutoff = now_utc - timedelta(days=PERIOD_DAYS)

    records = _history_records(alert_history)
    in_window = [
        r for r in records
        if r["timestamp"] is None or (cutoff <= r["timestamp"] <= now_utc)
    ]

    event_counts = Counter(r["event"] or "Unknown event" for r in in_window)
    severity_counts = Counter(r["severity"] for r in in_window)
    warnings = sum(1 for r in in_window if _category(r["event"]) == "warning")
    watches = sum(1 for r in in_window if _category(r["event"]) == "watch")
    advisories = sum(1 for r in in_window if _category(r["event"]) == "advisory")
    others = sum(1 for r in in_window if _category(r["event"]) == "other")
    lifecycle_counts = Counter(r["lifecycle"] for r in in_window)
    unique_alerts = {r["id"] for r in in_window if r["id"]}

    flags, day_labels = _spc_flags(spc_polygons)

    cells = list(storm_cells or [])
    cell_count = len(cells)
    peak_dbz = None
    for cell in cells:
        val = _pick(cell, "peak_dbz", None)
        try:
            f = float(val)
        except (TypeError, ValueError):
            continue
        if peak_dbz is None or f > peak_dbz:
            peak_dbz = f

    location = (location_label or "").strip()
    place_name = location or "the active location"
    narrative: list[str] = []
    has_history = bool(in_window)
    if has_history:
        days = sorted({
            r["timestamp"].strftime("%Y-%m-%d") for r in in_window if r["timestamp"] is not None
        })
        day_text = ""
        if days:
            day_text = f" Recorded on {', '.join(days[:4])}{'…' if len(days) > 4 else ''}."
        parts = [
            f"In the last {PERIOD_DAYS} days, MIST recorded {len(in_window)} alert event(s) for {place_name}"
            f" ({len(unique_alerts)} unique alert(s)): {warnings} warning(s), {watches} watch(es),"
            f" {advisories} advisory(ies)"
        ]
        if others:
            parts.append(f", {others} other event(s)")
        narrative.append("".join(parts) + "." + day_text)
    else:
        narrative.append(
            f"No alert history was recorded for {place_name} in the last {PERIOD_DAYS} days. "
            "This is not a guarantee that no severe weather occurred."
        )

    if flags:
        narrative.append("SPC outlook polygons flagged for this location: " + "; ".join(flags) + ".")
    else:
        narrative.append("No SPC Day 1 or Day 2 risk polygon is currently flagged for this location.")
    if cell_count:
        peak_note = f", peak {peak_dbz:.0f} dBZ" if peak_dbz is not None else ""
        narrative.append(f"Tracked storm cells in the latest volume: {cell_count}{peak_note}.")
    else:
        narrative.append("No tracked storm cells are available from the latest volume.")

    sources: list[str] = []
    if has_history:
        sources.append("MIST alert history (NOAA NWS alerts)")
    if flags:
        sources.append("NOAA SPC convective outlook (spc.noaa.gov)")
    if cell_count:
        sources.append("MIST storm-cell tracker (NEXRAD reflectivity)")
    if not sources:
        sources.append("MIST alert history (no records stored)")

    has_data = has_history or bool(flags) or cell_count > 0
    return {
        "location": location,
        "period_days": PERIOD_DAYS,
        "generated_at": now_utc.isoformat(),
        "alert_events": dict(sorted(event_counts.items())),
        "severity_counts": dict(sorted(severity_counts.items())),
        "event_count": len(in_window),
        "unique_alerts": len(unique_alerts),
        "warnings_count": warnings,
        "watches_count": watches,
        "advisories_count": advisories,
        "other_count": others,
        "lifecycle_counts": dict(sorted(lifecycle_counts.items())),
        "spc_days_flagged": flags,
        "spc_day1_label": day_labels.get("day1"),
        "spc_day2_label": day_labels.get("day2"),
        "storm_cells_tracked": cell_count,
        "peak_cell_dbz": peak_dbz,
        "narrative": " ".join(narrative),
        "has_data": has_data,
        "sources": sources,
    }
