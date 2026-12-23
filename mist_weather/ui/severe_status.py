"""Compact severe-status badge helpers shared by the top bar and Today view.

Pure formatting helpers read the shared AppState and return short badge texts
(SPC risk, nearest tracked cell ETA, radar feed latency). Missing data is
reported as an em dash, never as calm or zero risk.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from ..contracts import SpcLocationRisk, StormCellTrack

SEVERE_DEFAULT_TEXT = "SPC — · CELL — · RADAR —"


def _risk_of(state: Any) -> SpcLocationRisk | None:
    risk = getattr(state, "spc_location_risk", None) or getattr(state, "spc_risk", None)
    return risk if isinstance(risk, SpcLocationRisk) else None


def spc_badge_text(risk: SpcLocationRisk | None) -> str:
    if not isinstance(risk, SpcLocationRisk):
        return "SPC —"
    label = (risk.day1_label or "").strip().upper()
    if not label:
        return "SPC D1 —"
    return f"SPC D1 {label}"


def spc_badge_tone(risk: SpcLocationRisk | None) -> str:
    if not isinstance(risk, SpcLocationRisk):
        return "muted"
    rank = int(risk.day1_rank or 0)
    if rank >= 5:
        return "red"
    if rank >= 4:
        return "amber"
    if rank >= 3:
        return "amber"
    if rank >= 1:
        return "muted"
    return "muted"


def nearest_cell_summary(state: Any) -> tuple[StormCellTrack | None, float | None, float | None]:
    """Return (cell, eta_minutes, distance_nm) for the nearest incoming cell.

    Uses the active place when configured. A cell's ETA comes from its motion
    vector toward the place; if the place is not set, the cell's own reported
    ETA is used. No motion and no ETA gives None.
    """
    cells = [c for c in (getattr(state, "storm_cells", None) or []) if isinstance(c, StormCellTrack)]
    if not cells:
        return None, None, None
    place = getattr(state, "place", None)
    lat = getattr(place, "lat", None) if place is not None else None
    lon = getattr(place, "lon", None) if place is not None else None
    configured = bool(getattr(state, "location_configured", False))
    from ..analysis.notify_rules import cell_eta_to_point
    best: tuple[float, StormCellTrack, float, float] | None = None
    for cell in cells:
        eta_min: float | None = None
        approach_nm: float | None = None
        if configured and lat is not None and lon is not None and not getattr(place, "sample", False):
            eta = cell_eta_to_point(cell, float(lat), float(lon))
            eta_min = eta.get("eta_minutes")
            approach_nm = eta.get("closest_approach_nm")
        elif getattr(cell, "eta_minutes", None) is not None:
            eta_min = float(cell.eta_minutes)
            approach_nm = getattr(cell, "closest_approach_nm", None)
        if eta_min is None or eta_min < 0:
            continue
        key = float(eta_min)
        if best is None or key < best[0]:
            best = (key, cell, float(eta_min), float(approach_nm) if approach_nm is not None else float("nan"))
    if best is None:
        # Cells exist but none have a usable ETA: show the strongest peak instead.
        strongest = max(cells, key=lambda c: float(getattr(c, "peak_dbz", 0.0) or 0.0))
        return strongest, None, None
    return best[1], best[2], best[3]


def cell_badge_text(state: Any) -> str:
    cell, eta_min, _approach = nearest_cell_summary(state)
    if cell is None:
        return "CELL —"
    if eta_min is None:
        peak = float(getattr(cell, "peak_dbz", 0.0) or 0.0)
        return f"CELL {peak:.0f} dBZ"
    return f"CELL ETA {eta_min:.0f} min"


def radar_latency_text(state: Any, *, now: datetime | None = None) -> str:
    """Short radar feed latency/status text from live volume or status fields."""
    volume = getattr(state, "live_volume", None)
    scan_time = getattr(volume, "scan_time", None) if volume is not None else None
    if scan_time is None:
        volume_obj = getattr(volume, "volume", None) if volume is not None else None
        scan = getattr(volume_obj, "scan", None) if volume_obj is not None else None
        scan_time = getattr(scan, "scan_time", None) if scan is not None else None
    if isinstance(scan_time, datetime):
        now_utc = now or datetime.now(timezone.utc)
        if scan_time.tzinfo is None:
            scan_time = scan_time.replace(tzinfo=timezone.utc)
        age_min = max(0.0, (now_utc - scan_time.astimezone(timezone.utc)).total_seconds() / 60.0)
        if age_min <= 15:
            return f"RADAR {age_min:.0f} min"
        if age_min <= 90:
            return f"RADAR STALE {age_min:.0f} min"
        return "RADAR STALE"
    status = str(getattr(state, "live_volume_status", "") or "").strip()
    if not status or status.lower().startswith("not fetched"):
        return "RADAR —"
    low = status.lower()
    if "offline" in low or "unavailable" in low or "error" in low or "failed" in low:
        return "RADAR OFFLINE"
    return "RADAR —"


def severe_status_text(state: Any, *, now: datetime | None = None) -> str:
    risk = _risk_of(state)
    return " · ".join((spc_badge_text(risk), cell_badge_text(state), radar_latency_text(state, now=now)))


def severe_status_badges(state: Any, *, now: datetime | None = None) -> list[dict[str, str]]:
    risk = _risk_of(state)
    return [
        {"id": "spc", "text": spc_badge_text(risk), "tone": spc_badge_tone(risk)},
        {"id": "cell", "text": cell_badge_text(state), "tone": "amber" if cell_badge_text(state) != "CELL —" else "muted"},
        {"id": "radar", "text": radar_latency_text(state, now=now),
         "tone": "amber" if "STALE" in radar_latency_text(state, now=now) else "muted"},
    ]


__all__ = [
    "SEVERE_DEFAULT_TEXT",
    "cell_badge_text",
    "nearest_cell_summary",
    "radar_latency_text",
    "severe_status_badges",
    "severe_status_text",
    "spc_badge_text",
    "spc_badge_tone",
]
