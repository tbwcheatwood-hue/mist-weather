"""Compact, structured weather snapshot for the local AI guide.

The snapshot carries context only. Calculations and alert wording come from
the deterministic layer, not from the model.
"""
from __future__ import annotations

import json
from datetime import datetime

from ..contracts import AlertFeed, OfficialAlert, TimelineCursor, WeatherSnapshot
from ..util import age_seconds, format_local, format_utc, get_zone, iso_utc, to_local, to_utc, utcnow


def _freshness(status, now: datetime) -> dict:
    if status is None:
        return {"state": "unavailable", "fetched_at": None, "age_seconds": None, "detail": "No feed status.", "url": ""}
    return {
        "state": getattr(status, "state", "unavailable"),
        "fetched_at": iso_utc(getattr(status, "fetched_at", None)),
        "age_seconds": age_seconds(getattr(status, "fetched_at", None), now),
        "detail": getattr(status, "detail", ""),
        "url": getattr(status, "url", ""),
    }


def _alert_dict(alert: OfficialAlert) -> dict:
    return {
        "id": alert.id,
        "event": alert.event,
        "status": alert.status,
        "message_type": alert.message_type,
        "severity": alert.severity,
        "certainty": alert.certainty,
        "urgency": alert.urgency,
        "headline": alert.headline,
        "instruction": alert.instruction,
        "description": (alert.description or "")[:800],
        "sender_name": alert.sender_name,
        "area_desc": alert.area_desc,
        "issued": iso_utc(alert.issued),
        "effective": iso_utc(alert.effective),
        "expires": iso_utc(alert.expires),
        "ends": iso_utc(alert.ends),
        "has_geometry": alert.geometry is not None,
        "lifecycle": alert.lifecycle,
        "source_id": alert.source_id,
        "url": alert.url,
    }


def _supplemental_dict(supplemental) -> dict | None:
    if supplemental is None:
        return None
    from dataclasses import asdict, is_dataclass
    sup = asdict(supplemental) if is_dataclass(supplemental) else dict(vars(supplemental))
    sup["fetched_at"] = iso_utc(sup.get("fetched_at"))
    return sup


def build_snapshot(
    snapshot: WeatherSnapshot | None,
    alerts: AlertFeed | None = None,
    cursor: TimelineCursor | None = None,
    selection: dict | None = None,
    pack=None,
    now: datetime | None = None,
    *,
    max_hourly: int = 24,
    max_daily: int = 5,
    supplemental=None,
    app_mode=None,
    saved_locations=None,
    offline: bool | None = None,
    radar_summary: dict | None = None,
) -> dict:
    """Return a JSON-serialisable context snapshot for the AI guide."""
    now = to_utc(now) or utcnow()
    data: dict = {
        "schema": "mist.weather_snapshot.v1",
        "generated_at": iso_utc(now),
        "location": None,
        "timezone": "UTC",
        "units": "imperial",
        "mode": "unavailable",
        "app_mode": "replay" if str(getattr(app_mode, "value", app_mode) or "").lower() == "replay" else "live",
        "offline": bool(offline) if offline is not None else False,
        "stale": False,
        "local_time": None,
        "supplemental": None,
        "saved_locations": [],
        "preset": None,
        "data_freshness": {
            "forecast": {"state": "unavailable", "fetched_at": None, "age_seconds": None, "detail": "No forecast loaded.", "url": ""},
            "observation": {"state": "unavailable", "fetched_at": None, "age_seconds": None, "detail": "No observation loaded.", "url": ""},
            "alerts": {"state": "unavailable", "fetched_at": None, "age_seconds": None, "detail": "No alert feed loaded.", "url": ""},
        },
        "current": None,
        "active_forecast_periods": [],
        "daily": [],
        "alerts": {"state": "unavailable", "detail": "Alert feed unavailable.", "count": 0, "items": []},
        "radar": None,
        "provenance": [],
        "source_ids": [],
    }

    if snapshot is not None:
        loc = snapshot.location
        tz = snapshot.timezone or loc.timezone or "UTC"
        data["location"] = {
            "id": loc.id,
            "name": loc.name,
            "region": loc.region,
            "label": loc.label,
            "lat": loc.lat,
            "lon": loc.lon,
            "sample": bool(loc.sample or loc.kind == "sample"),
        }
        data["timezone"] = tz
        data["units"] = snapshot.units
        data["mode"] = snapshot.mode
        if str(getattr(app_mode, "value", app_mode) or "").lower() == "replay":
            data["app_mode"] = "replay"
        elif snapshot.mode == "sample":
            data["app_mode"] = "replay"
        data["offline"] = bool(offline) if offline is not None else False
        data["stale"] = bool(
            snapshot.mode == "cached"
            or snapshot.forecast_status.state == "stale"
            or snapshot.observation_status.state == "stale"
        )
        data["local_time"] = format_local(now, tz, "%a %b %d, %Y %I:%M %p %Z").replace(" 0", " ")
        sup = supplemental if supplemental is not None else getattr(snapshot, "supplemental", None)
        data["supplemental"] = _supplemental_dict(sup)
        if alerts is not None and alerts.state in {"stale"}:
            data["stale"] = True
        data["data_freshness"]["forecast"] = _freshness(snapshot.forecast_status, now)
        data["data_freshness"]["observation"] = _freshness(snapshot.observation_status, now)

        obs = snapshot.current
        if obs is not None:
            data["current"] = {
                "station_id": obs.station_id,
                "station_name": obs.station_name,
                "timestamp": iso_utc(obs.timestamp),
                "timestamp_local": format_local(obs.timestamp, tz, "%a %b %d, %I:%M %p %Z").replace(" 0", " "),
                "text_description": obs.text_description,
                "temperature_f": obs.temperature_f,
                "temperature_unit": "°F",
                "wind_speed_mph": obs.wind_speed_mph,
                "wind_gust_mph": obs.wind_gust_mph,
                "dewpoint_f": obs.dewpoint_f,
                "humidity_percent": obs.humidity_percent,
                "pressure_inhg": obs.pressure_inhg,
                "visibility_mi": obs.visibility_mi,
                "feels_like_f": obs.feels_like_f,
                "feels_like_basis": obs.feels_like_basis,
                "source_id": obs.source_id,
                "represents": f"Observation at station {obs.station_id}" + (f" ({obs.station_name})" if obs.station_name else ""),
            }

        hourly = sorted(snapshot.hourly, key=lambda p: p.start)
        start = 0
        for i, p in enumerate(hourly):
            if p.end > now:
                start = i
                break
        else:
            start = 0
        for p in hourly[start:start + max_hourly]:
            data["active_forecast_periods"].append({
                "start": iso_utc(p.start),
                "start_local": format_local(p.start, tz, "%a %b %d, %I:%M %p %Z").replace(" 0", " "),
                "end": iso_utc(p.end),
                "end_local": format_local(p.end, tz, "%I:%M %p %Z"),
                "temperature_f": p.temperature_f,
                "temperature_unit": p.temperature_unit,
                "pop_percent": p.pop_percent,
                "wind_speed_mph": p.wind_speed_mph,
                "wind_speed_text": p.wind_speed_text,
                "wind_gust_mph": p.wind_gust_mph,
                "dewpoint_f": p.dewpoint_f,
                "humidity_percent": p.humidity_percent,
                "feels_like_f": p.feels_like_f,
                "feels_like_basis": p.feels_like_basis,
                "short_forecast": p.short_forecast,
                "is_daytime": p.is_daytime,
                "source_id": p.source_id,
            })
        for d in snapshot.daily[:max_daily]:
            data["daily"].append({
                "name": d.name,
                "start": iso_utc(d.start),
                "end": iso_utc(d.end),
                "temperature_f": d.temperature_f,
                "temperature_unit": d.temperature_unit,
                "pop_percent": d.pop_percent,
                "wind_speed_mph": d.wind_speed_mph,
                "wind_gust_mph": d.wind_gust_mph,
                "short_forecast": d.short_forecast,
                "is_daytime": d.is_daytime,
                "source_id": d.source_id,
            })
        data["provenance"] = [
            {
                "source_id": p.source_id,
                "source": p.source,
                "product": p.product,
                "coverage": p.coverage,
                "units": p.units,
                "valid_time": iso_utc(p.valid_time),
                "fetch_time": iso_utc(p.fetch_time),
                "issue_time": iso_utc(p.issue_time),
                "mode": p.mode,
                "url": p.url,
                "attribution": p.attribution,
                "notes": p.notes,
            }
            for p in snapshot.provenance
        ]

    # Alerts are always reported by state, never inferred as "clear".
    if alerts is not None:
        tz = data["timezone"]
        fresh = {
            "state": alerts.state,
            "fetched_at": iso_utc(alerts.fetched_at),
            "age_seconds": age_seconds(alerts.fetched_at, now),
            "detail": alerts.detail,
            "url": alerts.url,
            "valid_at": iso_utc(alerts.valid_at),
        }
        data["data_freshness"]["alerts"] = fresh
        current = alerts.current_alerts()
        data["alerts"] = {
            "state": alerts.state,
            "detail": alerts.detail,
            "fetched_at": iso_utc(alerts.fetched_at),
            "fetched_at_local": format_local(alerts.fetched_at, tz, "%a %b %d, %I:%M %p %Z").replace(" 0", " "),
            "mode": alerts.provenance.mode if alerts.provenance else "live",
            "count": len(current),
            "items": [_alert_dict(a) for a in current],
            "historical_items": [_alert_dict(a) for a in alerts.alerts if a not in current],
            "url": alerts.url,
        }
    elif snapshot is not None:
        data["alerts"] = {"state": "unavailable", "detail": "Alert feed unavailable. This is not an all-clear.", "count": 0, "items": []}

    if cursor is not None:
        cur = cursor.current()
        radar_info: dict = {
            "mode": cursor.mode,
            "layer": "reflectivity",
            "units": "dBZ",
            "slice": "vertical, east-west plane at fixed latitude; height in km MSL",
            "cursor_index": cursor.index,
            "cursor_frame_id": cur.frame_id if cur else None,
            "cursor_label": cur.label if cur else None,
            "cursor_time": iso_utc(cur.time) if cur else None,
            "cursor_missing": bool(cur.missing) if cur else False,
            "cursor_reason": cur.reason if cur else "",
            "frames": [
                {
                    "frame_id": f.frame_id,
                    "label": f.label,
                    "time": iso_utc(f.time),
                    "missing": f.missing,
                    "source_id": f.source_id,
                    "reason": f.reason,
                }
                for f in cursor.frames
            ],
            "selection": None,
        }
        if pack is not None:
            radar_info["event"] = pack.event
            radar_info["station"] = pack.radar.get("station")
            radar_info["attribution"] = pack.attribution
            radar_info["pack_bytes"] = pack.pack_bytes
            radar_info["pack_version"] = getattr(pack, "pack_version", 1)
        if selection:
            clean = {}
            for key, value in selection.items():
                clean[key] = value.isoformat() if isinstance(value, datetime) else value
            radar_info["selection"] = clean
        data["radar"] = radar_info

    # Supplemental enrichment / mode metadata not tied to a snapshot object.
    if supplemental is not None and data["supplemental"] is None:
        data["supplemental"] = _supplemental_dict(supplemental)
    if saved_locations is not None:
        locs = []
        for loc in saved_locations:
            if loc is None:
                continue
            loc_id = getattr(loc, "id", "")
            locs.append({
                "id": loc_id,
                "label": getattr(loc, "label", None) or getattr(loc, "name", ""),
                "name": getattr(loc, "name", ""),
                "region": getattr(loc, "region", ""),
                "lat": getattr(loc, "lat", None),
                "lon": getattr(loc, "lon", None),
                "timezone": getattr(loc, "timezone", ""),
                "active": bool(data["location"] and data["location"].get("id") == loc_id),
            })
        data["saved_locations"] = locs
    if radar_summary is not None:
        data["radar_summary"] = radar_summary
    elif data.get("radar") is not None:
        data["radar_summary"] = None
    if snapshot is not None:
        data["stale"] = bool(
            data["stale"]
            or (data["supplemental"] and data["supplemental"].get("stale"))
            or snapshot.forecast_status.state == "stale"
            or snapshot.observation_status.state == "stale"
        )

    # Stable list of source IDs the guide may cite.
    ids: list[str] = []

    def add_id(value: str | None) -> None:
        if value and value not in ids:
            ids.append(value)

    add_id("nws_hourly_forecast")
    add_id("nws_alerts")
    if snapshot is not None:
        for p in snapshot.provenance:
            add_id(p.source_id)
        for h in snapshot.hourly:
            add_id(h.source_id)
        if snapshot.current is not None:
            add_id(snapshot.current.source_id)
    if alerts is not None:
        for a in alerts.alerts:
            add_id(a.source_id or a.id)
    if cursor is not None:
        for f in cursor.frames:
            add_id(f.source_id)
    if data.get("supplemental"):
        add_id(str(data["supplemental"].get("source_tag") or "open_meteo"))
    data["source_ids"] = ids
    return data


def format_snapshot_text(data: dict) -> str:
    """Compact JSON for a model prompt (no pretty-print bloat)."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=str)


def local_hour_label(dt: datetime | None, tz_name: str) -> str:
    local = to_local(dt, tz_name)
    if local is None:
        return "—"
    return local.strftime("%I %p").lstrip("0")


def local_zone(name: str | None):
    return get_zone(name)


# Friendly aliases for callers that prefer the explicit name.
build_weather_snapshot = build_snapshot
weather_snapshot_to_dict = build_snapshot
