"""Typed, read-only tools the Weather Desk may use.

There is deliberately no shell, browser, filesystem or write tool here. Every
method only reads the snapshot, alert feed, timeline cursor and offline pack
objects that the application already owns.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from ..analysis.dry_window import find_driest_two_hour_window
from ..contracts import AlertFeed, TimelineCursor, WeatherSnapshot
from ..radar.pack import sample_volume
from ..util import format_local, iso_utc, utcnow


class ToolError(RuntimeError):
    """A tool was called with an unknown name or invalid arguments."""


_SPECS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_forecast_periods",
            "description": "Read upcoming hourly forecast periods for the loaded location. Read-only.",
            "parameters": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 48, "default": 12}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_driest_two_hour_window",
            "description": (
                "Compare complete two-hour afternoon periods by lowest maximum hourly precipitation "
                "probability, then lowest mean, then earliest local start. Read-only deterministic calculation."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_radar_selection",
            "description": "Read the radar value, height, scan time and quality at the selected point or a given point.",
            "parameters": {
                "type": "object",
                "properties": {
                    "frame_id": {"type": "string"},
                    "lat": {"type": "number"},
                    "lon": {"type": "number"},
                    "z_km": {"type": "number"},
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explain_radar_gap",
            "description": "Read why the current slot or selected point has no radar value. Distinguishes missing frames from outside coverage.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_official_alerts",
            "description": "Read the official alert feed state and the issuing authority's original instructions. Never alters alerts.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


class WeatherTools:
    """Read-only registry bound to one request context."""

    ALLOWED = {
        "get_forecast_periods",
        "find_driest_two_hour_window",
        "inspect_radar_selection",
        "explain_radar_gap",
        "get_official_alerts",
    }

    def __init__(
        self,
        snapshot: WeatherSnapshot | None = None,
        alerts: AlertFeed | None = None,
        cursor: TimelineCursor | None = None,
        pack=None,
        selection: dict | None = None,
        now: datetime | None = None,
    ):
        self.snapshot = snapshot
        self.alerts = alerts
        self.cursor = cursor
        self.pack = pack
        self.selection = selection or None
        self.now = now or utcnow()

    def specs(self) -> list[dict]:
        return [dict(s) for s in _SPECS]

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict:
        """Dispatch one allow-listed tool with a small, typed argument check."""
        if name not in self.ALLOWED:
            raise ToolError(f"Unknown or disallowed tool: {name!r}. Tools are read-only.")
        args = dict(arguments or {})
        try:
            if name == "get_forecast_periods":
                limit = int(args.get("limit", 12))
                if not 1 <= limit <= 48:
                    raise ToolError("limit must be between 1 and 48")
                periods = self.get_forecast_periods(limit=limit)
                return {"available": self.snapshot is not None, "count": len(periods), "periods": periods}
            if name == "find_driest_two_hour_window":
                return self.dry_window().to_dict()
            if name == "inspect_radar_selection":
                return self.inspect_radar_selection(**args)
            if name == "explain_radar_gap":
                return self.explain_radar_gap()
            if name == "get_official_alerts":
                return self.get_official_alerts()
        except TypeError as exc:
            raise ToolError(f"Invalid arguments for {name}: {exc}") from exc
        raise ToolError(f"Unknown tool: {name!r}")

    # ---- typed read-only implementations ------------------------------
    def get_forecast_periods(self, limit: int = 12) -> list[dict]:
        if self.snapshot is None:
            return []
        tz = self.snapshot.timezone or "UTC"
        periods = sorted(self.snapshot.hourly, key=lambda p: p.start)
        start = 0
        for i, p in enumerate(periods):
            if p.end > self.now:
                start = i
                break
        out: list[dict] = []
        for p in periods[start:start + max(1, int(limit))]:
            out.append({
                "start": iso_utc(p.start),
                "start_local": format_local(p.start, tz, "%a %b %d, %I:%M %p %Z").replace(" 0", " "),
                "end": iso_utc(p.end),
                "temperature_f": p.temperature_f,
                "temperature_unit": p.temperature_unit,
                "pop_percent": p.pop_percent,
                "wind_speed_mph": p.wind_speed_mph,
                "wind_gust_mph": p.wind_gust_mph,
                "dewpoint_f": p.dewpoint_f,
                "short_forecast": p.short_forecast,
                "source_id": p.source_id,
            })
        return out

    def dry_window(self):
        if self.snapshot is None:
            raise ToolError("No forecast snapshot is loaded.")
        snap = self.snapshot
        return find_driest_two_hour_window(
            snap.hourly,
            snap.location.label,
            snap.timezone or snap.location.timezone or "UTC",
            now=self.now,
            source_url=(snap.forecast_status.url or ""),
            source_id="nws_hourly_forecast",
        )

    def _frame_ref(self, frame_id: str | None):
        if self.cursor is None:
            return None
        if frame_id:
            return next((f for f in self.cursor.frames if f.frame_id == frame_id), None)
        return self.cursor.current()

    def inspect_radar_selection(
        self,
        frame_id: str | None = None,
        lat: float | None = None,
        lon: float | None = None,
        z_km: float | None = None,
    ) -> dict:
        sel = self.selection or {}
        frame_id = frame_id or sel.get("frame_id") or (self.cursor.current().frame_id if self.cursor and self.cursor.current() else None)
        if lat is None:
            lat = sel.get("lat")
        if lon is None:
            lon = sel.get("lon")
        if z_km is None:
            z_km = sel.get("z_km")
        base: dict[str, Any] = {"available": False, "frame_id": frame_id}
        if self.cursor is None or self.pack is None:
            base["reason"] = "No radar replay is loaded."
            return base
        ref = self._frame_ref(frame_id)
        if ref is None:
            base["reason"] = "That frame ID is not part of the loaded replay sequence."
            return base
        base.update({"frame_label": ref.label, "scan_time": iso_utc(ref.time), "source_id": ref.source_id})
        if ref.missing:
            base.update({"missing_frame": True, "reason": ref.reason or "This frame is not available in the offline pack."})
            return base
        if lat is None or lon is None or z_km is None:
            base["reason"] = "No point is selected. Pick a point on the vertical slice first."
            return base
        try:
            lat_f, lon_f, z_f = float(lat), float(lon), float(z_km)
        except (TypeError, ValueError):
            base["reason"] = "Selection coordinates must be numbers."
            return base
        vol = self.pack.load_frame(ref.frame_id)
        if vol is None:
            base["reason"] = "Frame could not be loaded from the offline pack."
            return base
        sample = sample_volume(vol, lat_f, lon_f, z_f)
        base.update({
            "available": True,
            "missing_frame": False,
            "station": vol.scan.station,
            "lat": round(lat_f, 6),
            "lon": round(lon_f, 6),
            "z_km": round(z_f, 3),
            "height_datum": "km above mean sea level",
            "dbz": None if sample.dbz is None else round(float(sample.dbz), 2),
            "units": "dBZ",
            "quality": sample.quality,
            "quality_label": sample.quality_label,
            "derivation": sample.derivation,
            "sweep_index": sample.sweep_index,
            "elevation_deg": sample.elevation_deg,
            "azimuth_deg": None if sample.azimuth_deg is None else round(float(sample.azimuth_deg), 2),
            "range_km": None if sample.range_km is None else round(float(sample.range_km), 3),
            "gate_width_km": sample.gate_width_km,
            "in_grid": sample.in_grid,
            "contributing_scan": sample.contributing_scan or vol.frame_id,
            "volume_id": vol.scan.volume_id,
            "source_id": sample.source_id,
        })
        return base

    def explain_radar_gap(self) -> dict:
        if self.cursor is None or self.pack is None:
            return {"available": False, "reason": "No radar replay is loaded."}
        cur = self.cursor.current()
        out: dict[str, Any] = {
            "available": True,
            "mode": self.cursor.mode,
            "current_frame": None,
            "missing_frames": [],
            "selection": None,
        }
        if cur is not None:
            out["current_frame"] = {
                "frame_id": cur.frame_id,
                "label": cur.label,
                "time": iso_utc(cur.time),
                "missing": cur.missing,
                "reason": cur.reason,
                "source_id": cur.source_id,
            }
        for f in self.cursor.frames:
            if f.missing:
                out["missing_frames"].append({
                    "frame_id": f.frame_id,
                    "label": f.label,
                    "reason": f.reason,
                    "source_id": f.source_id,
                })
        sel = self.selection
        if sel and sel.get("lat") is not None and sel.get("lon") is not None and sel.get("z_km") is not None:
            frame_id = sel.get("frame_id") or (cur.frame_id if cur and not cur.missing else None)
            if frame_id:
                info = self.inspect_radar_selection(frame_id=frame_id, lat=sel.get("lat"), lon=sel.get("lon"), z_km=sel.get("z_km"))
                out["selection"] = info
        out["event"] = self.pack.event
        return out

    def get_official_alerts(self) -> dict:
        feed = self.alerts
        if feed is None:
            return {
                "available": False,
                "state": "unavailable",
                "detail": "Alert feed unavailable. This is not an all-clear.",
                "count": 0,
                "alerts": [],
                "url": "https://www.weather.gov/",
            }
        current = feed.current_alerts()
        return {
            "available": True,
            "state": feed.state,
            "detail": feed.detail,
            "fetched_at": iso_utc(feed.fetched_at),
            "valid_at": iso_utc(feed.valid_at),
            "url": feed.url,
            "is_replay": feed.state == "replay",
            "count": len(current),
            "alerts": [
                {
                    "id": a.id,
                    "event": a.event,
                    "status": a.status,
                    "message_type": a.message_type,
                    "lifecycle": a.lifecycle,
                    "severity": a.severity,
                    "certainty": a.certainty,
                    "urgency": a.urgency,
                    "headline": a.headline,
                    "description": a.description,
                    "instruction": a.instruction,
                    "sender_name": a.sender_name,
                    "area_desc": a.area_desc,
                    "issued": iso_utc(a.issued),
                    "effective": iso_utc(a.effective),
                    "onset": iso_utc(a.onset),
                    "expires": iso_utc(a.expires),
                    "ends": iso_utc(a.ends),
                    "has_geometry": a.geometry is not None,
                    "source_id": a.source_id,
                    "url": a.url,
                }
                for a in current
            ],
            "lifecycle_alerts": [
                {
                    "id": a.id,
                    "event": a.event,
                    "lifecycle": a.lifecycle,
                    "message_type": a.message_type,
                    "expires": iso_utc(a.expires),
                }
                for a in feed.alerts if a not in current
            ],
        }
