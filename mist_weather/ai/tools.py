"""Typed, read-only tools the Weather Desk may use.

There is deliberately no shell, browser, filesystem or write tool here. Every
method only reads the snapshot, alert feed, supplemental metrics, saved-city
snapshots, radar summary, timeline cursor and offline pack objects that the
application already owns.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict
from datetime import datetime
from typing import Any

from ..contracts import (
    AlertFeed,
    DryWindowPreset,
    SupplementalMetrics,
    TimelineCursor,
    WeatherSnapshot,
)
from ..radar.pack import sample_volume
from ..util import format_local, iso_utc, utcnow


class ToolError(RuntimeError):
    """A tool was called with an unknown name or invalid arguments."""


def _dry_solver():
    """Late import so tests can patch the solver and the UI can evolve it."""
    from ..analysis import dry_window as solver

    return solver.find_driest_two_hour_window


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
            "name": "find_dry_window_preset",
            "description": (
                "Find the best outdoor window for the active or custom preset: max precipitation probability, "
                "max wind speed, temperature range and minimum duration. Read-only deterministic calculation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "preset_name": {"type": "string", "maxLength": 80},
                    "max_precip_prob": {"type": "number", "minimum": 0, "maximum": 100},
                    "max_wind_mph": {"type": "number", "minimum": 0, "maximum": 250},
                    "min_temp_f": {"type": "number", "minimum": -150, "maximum": 200},
                    "max_temp_f": {"type": "number", "minimum": -150, "maximum": 200},
                    "min_duration_hours": {"type": "integer", "minimum": 1, "maximum": 8},
                },
                "additionalProperties": False,
            },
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
                    "frame_id": {"type": "string", "maxLength": 128},
                    "lat": {"type": "number", "minimum": -90, "maximum": 90},
                    "lon": {"type": "number", "minimum": -180, "maximum": 180},
                    "z_km": {"type": "number", "minimum": -2, "maximum": 100},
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
    {
        "type": "function",
        "function": {
            "name": "get_current_conditions",
            "description": "Read the current observation with station, time, dew point, wind, pressure and freshness/disclosure. Read-only.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_daily_forecast",
            "description": "Read the multi-day daily forecast (up to seven days) for the loaded location. Read-only.",
            "parameters": {
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 14, "default": 7}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_supplemental_metrics",
            "description": "Read AQI, PM2.5, ozone, UV index, sunrise/sunset, daylight and precipitation totals when available.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_saved_locations",
            "description": "Compare weather across saved-city snapshots. Missing snapshots are reported as missing, never guessed.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_live_radar",
            "description": "Read the live radar summary around the active location if available; says unavailable rather than inventing radar.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_tracked_storm_cells",
            "description": (
                "Read tracked storm cells from the reflectivity tracker: cell ID, peak dBZ, echo top, "
                "motion vector, ETA and closest approach, plus recent lightning count. Never invents cells."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_spc_outlook",
            "description": (
                "Read the official NOAA SPC Day 1/Day 2 convective outlook risk labels and probabilities "
                "for the active location when available. Read-only."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weekly_severe_summary",
            "description": (
                "Read a deterministic 7-day severe-weather summary: alert history counts, SPC outlook "
                "flags and tracked storm-cell totals. Reports missing history honestly. Read-only."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_watchlist_impacts",
            "description": (
                "Read storm-cell ETA and closest-approach impacts for saved watch-list places. "
                "Read-only; reports unavailable when no tracker data exists."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_spc_severe_overlays",
            "description": (
                "Read SPC Day 1-3 outlook polygons, Mesoscale Discussions, watches and Local Storm "
                "Reports when loaded. Read-only; never invents polygons or reports."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_afd_excerpt",
            "description": "Read a bounded excerpt of the nearest WFO Area Forecast Discussion when cached. Read-only.",
            "parameters": {
                "type": "object",
                "properties": {"max_chars": {"type": "integer", "minimum": 100, "maximum": 4000, "default": 1200}},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_radar_feed_status",
            "description": "Read radar feed freshness, station, scan time and offline/stale status. Never invents feed health.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_spc_and_afd_summary",
            "description": "Read a combined summary of SPC outlooks, discussions, storm reports and the latest AFD excerpt. Read-only.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
]


def _mode_note(snapshot: WeatherSnapshot | None, app_mode: str = "live") -> str:
    """Explicit data-mode disclosure for tool output and answers."""
    if str(app_mode).lower() in {"replay", "demo"}:
        return "Historical replay mode: data is archived and is not current live weather."
    if snapshot is None:
        return "No snapshot is loaded."
    loc_sample = bool(getattr(snapshot.location, "sample", False))
    mode = (snapshot.mode or "").lower()
    forecast_state = snapshot.forecast_status.state
    if loc_sample or mode == "sample":
        return "Sample data, not live weather."
    if forecast_state == "stale":
        return "Cached forecast data (stale)."
    if mode == "cached":
        return "Cached forecast data."
    if forecast_state == "unavailable":
        return "Forecast data unavailable."
    return ""


class WeatherTools:
    """Read-only registry bound to one request context."""

    ALLOWED = {
        "get_forecast_periods",
        "find_driest_two_hour_window",
        "find_dry_window_preset",
        "inspect_radar_selection",
        "explain_radar_gap",
        "get_official_alerts",
        "get_current_conditions",
        "get_daily_forecast",
        "get_supplemental_metrics",
        "compare_saved_locations",
        "summarize_live_radar",
        "get_tracked_storm_cells",
        "get_spc_outlook",
        "get_weekly_severe_summary",
        "get_watchlist_impacts",
        "get_spc_severe_overlays",
        "get_afd_excerpt",
        "get_radar_feed_status",
        "get_spc_and_afd_summary",
    }

    def __init__(
        self,
        snapshot: WeatherSnapshot | None = None,
        alerts: AlertFeed | None = None,
        cursor: TimelineCursor | None = None,
        pack=None,
        selection: dict | None = None,
        now: datetime | None = None,
        *,
        supplemental: SupplementalMetrics | None = None,
        saved_snapshots: list[Any] | None = None,
        radar_summary: dict | None = None,
        storm_cells: list[Any] | None = None,
        spc_risk: Any = None,
        spc_polygons: list[Any] | None = None,
        alert_history: list[Any] | None = None,
        weekly_summary: dict | None = None,
        lightning_count: int = 0,
        preset: DryWindowPreset | None = None,
        app_mode: str = "live",
        watch_impacts: list[Any] | None = None,
        spc_outlooks: list[Any] | None = None,
        spc_mds: list[Any] | None = None,
        spc_watches: list[Any] | None = None,
        spc_lsrs: list[Any] | None = None,
        afd: Any = None,
        radar_status: dict | None = None,
        feed_status: dict | None = None,
    ):
        self.snapshot = snapshot
        self.alerts = alerts
        self.cursor = cursor
        self.pack = pack
        self.selection = selection or None
        self.now = now or utcnow()
        self.supplemental = supplemental if supplemental is not None else (
            snapshot.supplemental if snapshot is not None else None
        )
        self.saved_snapshots = list(saved_snapshots or [])
        self.radar_summary = dict(radar_summary) if isinstance(radar_summary, dict) else radar_summary
        self.storm_cells = list(storm_cells or [])
        self.spc_risk = spc_risk
        self.spc_polygons = list(spc_polygons or [])
        self.alert_history = list(alert_history or [])
        self.weekly_summary = weekly_summary
        self.lightning_count = int(lightning_count or 0)
        self.preset = preset
        self.app_mode = str(app_mode or "live")
        self.watch_impacts = list(watch_impacts or [])
        self.spc_outlooks = list(spc_outlooks or [])
        self.spc_mds = list(spc_mds or [])
        self.spc_watches = list(spc_watches or [])
        self.spc_lsrs = list(spc_lsrs or [])
        self.afd = afd
        self.radar_status = dict(radar_status) if isinstance(radar_status, dict) else None
        self.feed_status = dict(feed_status) if isinstance(feed_status, dict) else None
        self.extra_specs: list[dict] = []

    def specs(self) -> list[dict]:
        items = [copy.deepcopy(s) for s in _SPECS]
        items.extend(copy.deepcopy(s) for s in self.extra_specs)
        return items

    def _validate_arguments(self, name: str, args: dict[str, Any]) -> None:
        """Strictly validate tool arguments against the declared JSON schema."""
        spec = next((s for s in self.specs() if s.get("function", {}).get("name") == name), None)
        schema = spec.get("function", {}).get("parameters") if spec else None
        if not isinstance(schema, dict):
            return
        properties = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(args) - set(properties))
            if unknown:
                raise ToolError(f"Unknown arguments for {name}: {', '.join(unknown)}")
        for key, value in args.items():
            prop = properties.get(key)
            if not isinstance(prop, dict):
                continue
            expected = prop.get("type")
            if expected == "integer":
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ToolError(f"{key} must be an integer.")
                lo, hi = prop.get("minimum"), prop.get("maximum")
                if lo is not None and value < lo:
                    raise ToolError(f"{key} must be at least {lo}.")
                if hi is not None and value > hi:
                    raise ToolError(f"{key} must be at most {hi}.")
            elif expected == "number":
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ToolError(f"{key} must be a finite number.")
                number = float(value)
                if not math.isfinite(number):
                    raise ToolError(f"{key} must be a finite number.")
                lo, hi = prop.get("minimum"), prop.get("maximum")
                if lo is not None and number < lo:
                    raise ToolError(f"{key} must be at least {lo}.")
                if hi is not None and number > hi:
                    raise ToolError(f"{key} must be at most {hi}.")
            elif expected == "string":
                if not isinstance(value, str):
                    raise ToolError(f"{key} must be a string.")
                max_len = prop.get("maxLength")
                if max_len is not None and len(value) > max_len:
                    raise ToolError(f"{key} must be at most {max_len} characters.")

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict:
        """Dispatch one allow-listed tool with a strict, typed argument check."""
        if name not in self.ALLOWED:
            raise ToolError(f"Unknown or disallowed tool: {name!r}. Tools are read-only.")
        if arguments is None:
            args: dict[str, Any] = {}
        elif isinstance(arguments, dict):
            args = dict(arguments)
        else:
            raise ToolError("Tool arguments must be a JSON object.")
        self._validate_arguments(name, args)
        try:
            if name == "get_forecast_periods":
                limit = int(args.get("limit", 12))
                if not 1 <= limit <= 48:
                    raise ToolError("limit must be between 1 and 48")
                periods = self.get_forecast_periods(limit=limit)
                return {"available": self.snapshot is not None, "count": len(periods), "periods": periods,
                        "disclosure": _mode_note(self.snapshot, self.app_mode)}
            if name == "find_driest_two_hour_window":
                return self.dry_window()
            if name == "find_dry_window_preset":
                return self.dry_window_preset(**args)
            if name == "inspect_radar_selection":
                return self.inspect_radar_selection(**args)
            if name == "explain_radar_gap":
                return self.explain_radar_gap()
            if name == "get_official_alerts":
                return self.get_official_alerts()
            if name == "get_current_conditions":
                return self.get_current_conditions()
            if name == "get_daily_forecast":
                limit = int(args.get("limit", 7))
                if not 1 <= limit <= 14:
                    raise ToolError("limit must be between 1 and 14")
                return self.get_daily_forecast(limit=limit)
            if name == "get_supplemental_metrics":
                return self.get_supplemental_metrics()
            if name == "compare_saved_locations":
                return self.compare_saved_locations()
            if name == "summarize_live_radar":
                return self.summarize_live_radar()
            if name == "get_tracked_storm_cells":
                return self.get_tracked_storm_cells()
            if name == "get_spc_outlook":
                return self.get_spc_outlook()
            if name == "get_weekly_severe_summary":
                return self.get_weekly_severe_summary()
            if name == "get_watchlist_impacts":
                return self.get_watchlist_impacts()
            if name == "get_spc_severe_overlays":
                return self.get_spc_severe_overlays()
            if name == "get_afd_excerpt":
                return self.get_afd_excerpt(**args)
            if name == "get_radar_feed_status":
                return self.get_radar_feed_status()
            if name == "get_spc_and_afd_summary":
                return self.get_spc_and_afd_summary()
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
                "wind_speed_text": p.wind_speed_text,
                "wind_gust_mph": p.wind_gust_mph,
                "dewpoint_f": p.dewpoint_f,
                "humidity_percent": p.humidity_percent,
                "feels_like_f": p.feels_like_f,
                "short_forecast": p.short_forecast,
                "source_id": p.source_id,
            })
        return out

    def get_daily_forecast(self, limit: int = 7) -> dict:
        snap = self.snapshot
        disclosure = _mode_note(snap, self.app_mode)
        if snap is None:
            return {"available": False, "reason": "No forecast snapshot is loaded.", "disclosure": disclosure,
                    "count": 0, "days": []}
        days = []
        for d in sorted(snap.daily, key=lambda x: x.start)[:max(1, int(limit))]:
            days.append({
                "name": d.name,
                "start": iso_utc(d.start),
                "end": iso_utc(d.end),
                "temperature_f": d.temperature_f,
                "temperature_unit": d.temperature_unit,
                "pop_percent": d.pop_percent,
                "wind_speed_mph": d.wind_speed_mph,
                "wind_gust_mph": d.wind_gust_mph,
                "short_forecast": d.short_forecast,
                "detailed_forecast": d.detailed_forecast,
                "is_daytime": d.is_daytime,
                "source_id": d.source_id,
            })
        return {"available": True, "count": len(days), "days": days, "disclosure": disclosure}

    def get_current_conditions(self) -> dict:
        snap = self.snapshot
        disclosure = _mode_note(snap, self.app_mode)
        if snap is None:
            return {"available": False, "reason": "No weather snapshot is loaded.", "disclosure": disclosure}
        obs = snap.current
        base: dict[str, Any] = {
            "available": obs is not None,
            "location": snap.location.label,
            "timezone": snap.timezone,
            "mode": snap.mode,
            "disclosure": disclosure,
            "observation_state": snap.observation_status.state,
            "observation_detail": snap.observation_status.detail,
            "forecast_state": snap.forecast_status.state,
            "forecast_fetched_at": iso_utc(snap.forecast_status.fetched_at),
        }
        if obs is None:
            base["reason"] = "No current observation is available; values are not guessed."
            return base
        base.update({
            "station_id": obs.station_id,
            "station_name": obs.station_name,
            "timestamp": iso_utc(obs.timestamp),
            "timestamp_local": format_local(obs.timestamp, snap.timezone or "UTC", "%a %b %d, %I:%M %p %Z").replace(" 0", " "),
            "text_description": obs.text_description,
            "temperature_f": obs.temperature_f,
            "feels_like_f": obs.feels_like_f,
            "feels_like_basis": obs.feels_like_basis,
            "dewpoint_f": obs.dewpoint_f,
            "humidity_percent": obs.humidity_percent,
            "wind_speed_mph": obs.wind_speed_mph,
            "wind_gust_mph": obs.wind_gust_mph,
            "pressure_inhg": obs.pressure_inhg,
            "visibility_mi": obs.visibility_mi,
            "source_id": obs.source_id,
        })
        return base

    def get_supplemental_metrics(self) -> dict:
        metrics = self.supplemental
        snap = self.snapshot
        if metrics is None and snap is not None:
            metrics = snap.supplemental
        disclosure = _mode_note(snap, self.app_mode)
        if metrics is None:
            return {
                "available": False,
                "reason": "Supplemental air-quality, UV and daylight metrics are not loaded.",
                "disclosure": disclosure,
            }
        return {
            "available": True,
            "disclosure": disclosure,
            "us_aqi": metrics.us_aqi,
            "pm25": metrics.pm25,
            "ozone": metrics.ozone,
            "uv_index": metrics.uv_index,
            "sunrise": metrics.sunrise,
            "sunset": metrics.sunset,
            "daylight_duration": metrics.daylight_duration,
            "precip_24h_in": metrics.precip_24h_in,
            "precip_48h_in": metrics.precip_48h_in,
            "source_tag": metrics.source_tag,
            "source_url": metrics.source_url,
            "valid_date": metrics.valid_date,
            "fetched_at": iso_utc(metrics.fetched_at),
            "stale": bool(metrics.stale),
            "detail": metrics.detail,
        }

    def compare_saved_locations(self) -> dict:
        entries: list[dict] = []
        for item in self.saved_snapshots:
            if isinstance(item, dict):
                snap = item.get("snapshot")
                label = item.get("label") or (snap.location.label if snap is not None else "Saved location")
                if snap is None or not isinstance(snap, WeatherSnapshot):
                    entries.append({"label": label, "available": False,
                                    "reason": item.get("detail") or "No snapshot is loaded for this saved location."})
                    continue
            elif isinstance(item, WeatherSnapshot):
                snap = item
                label = snap.location.label
            else:
                continue
            obs = snap.current
            next_period = next((p for p in sorted(snap.hourly, key=lambda p: p.start) if p.end > self.now), None)
            entries.append({
                "label": label,
                "available": True,
                "mode": snap.mode,
                "disclosure": _mode_note(snap, self.app_mode),
                "forecast_state": snap.forecast_status.state,
                "observation_state": snap.observation_status.state,
                "temperature_f": obs.temperature_f if obs is not None else None,
                "feels_like_f": obs.feels_like_f if obs is not None else None,
                "short_forecast": obs.text_description if obs is not None else "",
                "observed_at": iso_utc(obs.timestamp) if obs is not None else None,
                "next_period_start": iso_utc(next_period.start) if next_period else None,
                "next_pop_percent": next_period.pop_percent if next_period else None,
                "next_high_f": next((p.temperature_f for p in snap.hourly if p.temperature_f is not None), None),
                "forecast_url": snap.forecast_status.url,
                "sample": bool(getattr(snap.location, "sample", False)),
            })
        return {
            "available": bool(entries),
            "count": len(entries),
            "entries": entries,
            "disclosure": _mode_note(self.snapshot, self.app_mode) if self.snapshot is not None else "",
        }

    def summarize_live_radar(self) -> dict:
        disclosure = _mode_note(self.snapshot, self.app_mode)
        summary = self.radar_summary
        if not isinstance(summary, dict) or not summary:
            return {
                "available": False,
                "reason": "Live radar summary is not available. MIST does not fabricate radar cells or dBZ values.",
                "disclosure": disclosure,
            }
        if not summary.get("available", True):
            return {
                "available": False,
                "reason": summary.get("reason") or "Live radar is unavailable.",
                "disclosure": disclosure,
                "stale": bool(summary.get("stale", False)),
            }
        out = {
            "available": True,
            "disclosure": disclosure,
            "stale": bool(summary.get("stale", False)),
            "station": summary.get("station"),
            "scan_time": summary.get("scan_time"),
            "mode": summary.get("mode", self.app_mode),
            "max_dbz": summary.get("max_dbz"),
            "cell_count": summary.get("cell_count"),
            "cells": summary.get("cells") or [],
            "nearest_cell": summary.get("nearest_cell"),
            "source": summary.get("source", "NOAA NEXRAD / IEM"),
            "note": summary.get("note", ""),
        }
        tracked = self.get_tracked_storm_cells()
        if tracked.get("available"):
            out["tracked_cells"] = tracked["cells"]
        return out

    @staticmethod
    def _obj_to_dict(obj: Any) -> dict:
        if isinstance(obj, dict):
            return dict(obj)
        if hasattr(obj, "__dataclass_fields__"):
            try:
                return asdict(obj)
            except Exception:  # noqa: BLE001 - defensive conversion
                pass
        out: dict[str, Any] = {}
        for key in dir(obj):
            if key.startswith("_"):
                continue
            try:
                value = getattr(obj, key)
            except Exception:  # noqa: BLE001
                continue
            if not callable(value):
                out[key] = value
        return out

    def _radar_grounded(self) -> bool:
        """True only when live radar data is present, fresh and not replay/offline."""
        if str(self.app_mode).lower() in {"replay", "demo"}:
            return False
        summary = self.radar_summary
        if isinstance(summary, dict) and summary:
            return bool(summary.get("available", True)) and not bool(summary.get("stale", False))
        if isinstance(self.radar_status, dict):
            state = str(self.radar_status.get("state") or "").lower()
            return state in {"fresh", "active", "ok"}
        return False

    def get_tracked_storm_cells(self) -> dict:
        """Tracked convective cells with motion, dual-pol metrics, cones and ETA."""
        out: list[dict] = []
        for cell in self.storm_cells:
            def pick(attr, default=None):
                if isinstance(cell, dict):
                    return cell.get(attr, default)
                return getattr(cell, attr, default)
            cid = str(pick("cell_id", "") or "")
            if not cid:
                continue
            eta = pick("eta_minutes")
            approach = pick("closest_approach_nm")
            cones = []
            for cone in (pick("impact_cones", None) or []):
                if isinstance(cone, dict):
                    cones.append({
                        "lead_minutes": cone.get("lead_minutes"),
                        "centroid_lat": cone.get("centroid_lat"),
                        "centroid_lon": cone.get("centroid_lon"),
                        "radius_km": cone.get("radius_km"),
                        "polygon": [list(p) for p in (cone.get("polygon") or [])],
                    })
                elif hasattr(cone, "lead_minutes"):
                    cones.append({
                        "lead_minutes": getattr(cone, "lead_minutes", None),
                        "centroid_lat": getattr(cone, "centroid_lat", None),
                        "centroid_lon": getattr(cone, "centroid_lon", None),
                        "radius_km": getattr(cone, "radius_km", None),
                        "polygon": [list(p) for p in (getattr(cone, "polygon", None) or [])],
                    })
            impacts = []
            for imp in (pick("watch_impacts", None) or []):
                impacts.append(self._obj_to_dict(imp))
            out.append({
                "cell_id": cid,
                "centroid_lat": pick("centroid_lat"),
                "centroid_lon": pick("centroid_lon"),
                "peak_dbz": pick("peak_dbz"),
                "echo_top_km": pick("echo_top_km"),
                "speed_mph": pick("speed_mph"),
                "heading_deg": pick("heading_deg"),
                "eta_minutes": float(eta) if isinstance(eta, (int, float)) else None,
                "closest_approach_nm": float(approach) if isinstance(approach, (int, float)) else None,
                "motion_u_kt": pick("motion_u_kt", 0.0),
                "motion_v_kt": pick("motion_v_kt", 0.0),
                "vil": pick("vil", 0.0),
                "mesh_in": pick("mesh_in"),
                "gate_to_gate_shear_kt": pick("gate_to_gate_shear_kt"),
                "cc_drop": bool(pick("cc_drop", False)),
                "min_cc": pick("min_cc"),
                "lightning_jump_rate": pick("lightning_jump_rate", 0.0),
                "lightning_jump_flag": bool(pick("lightning_jump_flag", False)),
                "impact_cones": cones,
                "watch_impacts": impacts,
                "product_values": dict(pick("product_values", None) or {}),
            })
        disclosure = _mode_note(self.snapshot, self.app_mode)
        grounded = self._radar_grounded()
        return {
            "available": bool(out),
            "count": len(out),
            "cells": out,
            "lightning_count": self.lightning_count,
            "grounded": grounded,
            "stale": not grounded,
            "reason": "" if out else "No tracked storm cells are available for the active radar volume.",
            "source": "MIST storm-cell tracker (NEXRAD reflectivity)",
            "disclosure": disclosure,
        }

    def get_watchlist_impacts(self) -> dict:
        """ETA and closest-approach impacts for saved watch-list places."""
        disclosure = _mode_note(self.snapshot, self.app_mode)
        impacts: list[dict] = []
        seen: set[tuple[str, str]] = set()

        def add(item: Any) -> None:
            data = self._obj_to_dict(item)
            cid = str(data.get("cell_id") or "")
            loc = str(data.get("location_id") or data.get("location_name") or "")
            if not cid and not loc:
                return
            key = (cid, loc)
            if key in seen:
                return
            seen.add(key)
            eta = data.get("eta_minutes")
            approach = data.get("closest_approach_km")
            impacts.append({
                "cell_id": cid,
                "location_id": str(data.get("location_id") or ""),
                "location_name": str(data.get("location_name") or loc),
                "eta_minutes": float(eta) if isinstance(eta, (int, float)) else None,
                "closest_approach_km": float(approach) if isinstance(approach, (int, float)) else None,
                "bearing_deg": data.get("bearing_deg", 0.0),
            })

        for item in self.watch_impacts:
            add(item)
        for cell in self.storm_cells:
            for imp in (getattr(cell, "watch_impacts", None) or []):
                add(imp)
        impacts.sort(key=lambda i: (i["eta_minutes"] is None, i["eta_minutes"] if i["eta_minutes"] is not None else 1e9))
        grounded = self._radar_grounded()
        return {
            "available": bool(impacts),
            "count": len(impacts),
            "impacts": impacts,
            "grounded": grounded,
            "stale": not grounded,
            "reason": "" if impacts else "No storm-cell watch-list impacts are computed for the active radar volume.",
            "source": "MIST storm-cell tracker (ETA to saved places)",
            "disclosure": disclosure,
        }

    def get_spc_severe_overlays(self) -> dict:
        """SPC outlooks, MDs, watches and local storm reports currently loaded."""
        disclosure = _mode_note(self.snapshot, self.app_mode)
        days: list[dict] = []
        for day in self.spc_outlooks:
            data = self._obj_to_dict(day)
            cats = []
            for poly in (data.get("categories") or []):
                pd = self._obj_to_dict(poly)
                cats.append({
                    "day": pd.get("day"), "product": pd.get("product"),
                    "label": pd.get("label"), "risk_rank": pd.get("risk_rank"),
                    "valid_utc": pd.get("valid_utc"), "expire_utc": pd.get("expire_utc"),
                    "ring_count": len(pd.get("rings") or []),
                })
            probs = []
            for poly in (data.get("probabilistic") or []):
                pd = self._obj_to_dict(poly)
                probs.append({
                    "day": pd.get("day"), "product": pd.get("product"),
                    "label": pd.get("label"), "risk_rank": pd.get("risk_rank"),
                })
            days.append({
                "day": data.get("day"), "state": data.get("state"),
                "valid_utc": data.get("valid_utc"),
                "categories": cats, "probabilistic": probs,
            })
        mds = [self._obj_to_dict(m) for m in self.spc_mds]
        watches = [self._obj_to_dict(w) for w in self.spc_watches]
        lsrs = [self._obj_to_dict(r) for r in self.spc_lsrs]
        # Do not leak large coordinate rings in the AI summary; keep counts and IDs.
        for item in mds + watches:
            item["ring_count"] = len(item.pop("rings", None) or [])
        outlook = self.get_spc_outlook()
        available = bool(days or mds or watches or lsrs or outlook.get("available"))
        return {
            "available": available,
            "location_risk": outlook,
            "outlook_days": days,
            "mesoscale_discussions": mds,
            "watches": watches,
            "local_storm_reports": lsrs,
            "counts": {
                "outlook_days": len(days), "mesoscale_discussions": len(mds),
                "watches": len(watches), "local_storm_reports": len(lsrs),
            },
            "reason": "" if available else "No SPC outlook, discussion, watch or storm report data is loaded.",
            "source": "NOAA SPC / NWS (spc.noaa.gov)",
            "disclosure": disclosure,
        }

    def get_afd_excerpt(self, max_chars: int = 1200) -> dict:
        """Bounded excerpt of the nearest WFO Area Forecast Discussion when cached."""
        disclosure = _mode_note(self.snapshot, self.app_mode)
        limit = max(100, min(4000, int(max_chars)))
        afd = self.afd
        if isinstance(afd, str):
            text = afd
            meta: dict[str, Any] = {}
        elif isinstance(afd, dict):
            meta = dict(afd)
            text = str(meta.get("text") or meta.get("excerpt") or "")
        elif afd is not None:
            meta = self._obj_to_dict(afd)
            text = str(meta.get("text") or meta.get("excerpt") or "")
        else:
            meta, text = {}, ""
        if not text.strip():
            return {
                "available": False,
                "reason": "No Area Forecast Discussion is loaded for the nearest WFO.",
                "source": "NWS Area Forecast Discussion",
                "disclosure": disclosure,
            }
        excerpt = text.strip()[:limit]
        return {
            "available": True,
            "wfo": meta.get("wfo") or meta.get("office") or "",
            "office_name": meta.get("office_name") or meta.get("office") or "",
            "issued": meta.get("issued") or meta.get("issued_utc") or "",
            "product": meta.get("product") or "AFD",
            "url": meta.get("url") or "",
            "fetched_at": meta.get("fetched_at") or "",
            "excerpt": excerpt,
            "truncated": len(text.strip()) > len(excerpt),
            "full_length": len(text.strip()),
            "source": "NWS Area Forecast Discussion",
            "disclosure": disclosure,
        }

    def get_radar_feed_status(self) -> dict:
        """Radar feed health and staleness (never invents feed health)."""
        disclosure = _mode_note(self.snapshot, self.app_mode)
        summary = self.radar_summary if isinstance(self.radar_summary, dict) else {}
        status = self.radar_status if isinstance(self.radar_status, dict) else {}
        merged: dict[str, Any] = {**status, **summary}
        available = bool(merged.get("available", False)) and str(merged.get("state", "fresh")).lower() not in {
            "unavailable", "error", "offline",
        }
        stale = bool(merged.get("stale", False)) or str(merged.get("state", "")).lower() in {
            "stale", "offline", "unavailable",
        }
        state_l = str(merged.get("state") or "").lower()
        offline = (str(self.app_mode).lower() in {"replay", "demo"}
                   or bool(merged.get("offline", False)) or state_l in {"offline", "unavailable"})
        return {
            "available": bool(merged) and available,
            "state": merged.get("state") or ("fresh" if available and not stale else "unavailable"),
            "stale": stale,
            "offline": offline,
            "station": merged.get("station") or merged.get("station_id") or "",
            "scan_time": merged.get("scan_time") or "",
            "age_seconds": merged.get("age_seconds"),
            "source": merged.get("source") or "NOAA NEXRAD / IEM",
            "detail": merged.get("detail") or merged.get("reason") or "",
            "grounded": self._radar_grounded(),
            "disclosure": disclosure,
        }

    def get_spc_and_afd_summary(self) -> dict:
        """Combined SPC overlays, location risk and latest AFD excerpt."""
        overlays = self.get_spc_severe_overlays()
        afd = self.get_afd_excerpt()
        outlook = self.get_spc_outlook()
        return {
            "available": bool(overlays.get("available") or afd.get("available") or outlook.get("available")),
            "outlook": outlook,
            "overlays": {
                "counts": overlays.get("counts"),
                "outlook_days": overlays.get("outlook_days"),
                "mesoscale_discussions": overlays.get("mesoscale_discussions"),
                "watches": overlays.get("watches"),
                "local_storm_reports": overlays.get("local_storm_reports"),
            },
            "afd": afd,
            "reason": "" if (overlays.get("available") or afd.get("available") or outlook.get("available"))
            else "No SPC or AFD data is loaded.",
            "source": "NOAA SPC / NWS",
            "disclosure": _mode_note(self.snapshot, self.app_mode),
        }

    def get_spc_outlook(self) -> dict:
        """Official NOAA SPC convective outlook risk summary for the active location."""
        risk = self.spc_risk
        disclosure = _mode_note(self.snapshot, self.app_mode)
        if risk is None:
            return {
                "available": False,
                "reason": "No SPC outlook risk is loaded for this location (offline, replay or unavailable).",
                "source": "NOAA SPC convective outlook",
                "disclosure": disclosure,
            }
        def pick(name, default=None):
            if isinstance(risk, dict):
                return risk.get(name, default)
            return getattr(risk, name, default)
        day1 = pick("day1_label")
        day2 = pick("day2_label")
        tags = list(pick("active_prob_tags", None) or [])
        available = bool(day1 or day2 or tags)
        return {
            "available": available,
            "day1_label": day1,
            "day1_rank": int(pick("day1_rank", 0) or 0),
            "day2_label": day2,
            "active_prob_tags": tags,
            "reason": "" if available else "SPC outlook has no active risk polygon for this location.",
            "source": "NOAA SPC convective outlook (spc.noaa.gov)",
            "disclosure": disclosure,
        }

    def get_weekly_severe_summary(self) -> dict:
        """Deterministic 7-day severe-weather summary (read-only)."""
        from ..analysis.weekly_summary import build_weekly_summary

        location = self.snapshot.location.label if self.snapshot is not None else ""
        summary = build_weekly_summary(
            alert_history=self.alert_history,
            spc_polygons=self.spc_polygons,
            storm_cells=self.storm_cells,
            location_label=location,
            now=self.now,
        )
        disclosure = _mode_note(self.snapshot, self.app_mode)
        out = {"available": True, **summary, "disclosure": disclosure}
        if not summary.get("has_data"):
            out["reason"] = "No alert history, SPC flags or tracked storm cells are stored for the last 7 days."
        return out

    def dry_window(self, preset: DryWindowPreset | None = None):
        if self.snapshot is None:
            raise ToolError("No forecast snapshot is loaded.")
        snap = self.snapshot
        active_preset = preset if preset is not None else self.preset

        def solve():
            fn = _dry_solver()
            if active_preset is not None:
                return fn(
                    snap.hourly,
                    snap.location.label,
                    snap.timezone or snap.location.timezone or "UTC",
                    now=self.now,
                    source_url=(snap.forecast_status.url or ""),
                    source_id="nws_hourly_forecast",
                    preset=active_preset,
                )
            return fn(
                snap.hourly,
                snap.location.label,
                snap.timezone or snap.location.timezone or "UTC",
                now=self.now,
                source_url=(snap.forecast_status.url or ""),
                source_id="nws_hourly_forecast",
            )

        return solve()

    def dry_window_preset(self, **args) -> dict:
        if self.snapshot is None:
            return {"available": False, "reason": "No forecast snapshot is loaded."}
        base = self.preset or DryWindowPreset(name="Custom")
        allowed_keys = {"preset_name", "max_precip_prob", "max_wind_mph", "min_temp_f", "max_temp_f", "min_duration_hours"}
        unknown = set(args) - allowed_keys
        if unknown:
            raise ToolError(f"Unknown preset arguments: {', '.join(sorted(unknown))}")

        def with_default(key: str, default):
            if key not in args:
                return default
            value = args[key]
            return None if value is None else float(value)

        try:
            preset = DryWindowPreset(
                name=str(args.get("preset_name") or base.name or "Custom"),
                max_precip_prob=float(args["max_precip_prob"]) if args.get("max_precip_prob") is not None else base.max_precip_prob,
                max_wind_mph=with_default("max_wind_mph", base.max_wind_mph),
                min_temp_f=with_default("min_temp_f", base.min_temp_f),
                max_temp_f=with_default("max_temp_f", base.max_temp_f),
                min_duration_hours=int(args.get("min_duration_hours") or base.min_duration_hours or 2),
            )
        except (TypeError, ValueError) as exc:
            raise ToolError(f"Invalid preset values: {exc}") from exc
        if preset.min_temp_f is not None and preset.max_temp_f is not None and preset.min_temp_f > preset.max_temp_f:
            raise ToolError("min_temp_f must not exceed max_temp_f.")
        try:
            result = self.dry_window(preset)
        except TypeError as exc:
            return {
                "available": False,
                "status": "preset_solver_unavailable",
                "reason": f"This build's dry-window solver does not accept presets yet ({exc}).",
                "preset": asdict(preset),
            }
        if hasattr(result, "to_dict"):
            data = result.to_dict()
        elif isinstance(result, dict):
            data = dict(result)
        else:
            data = {"result": result}
        data["preset"] = asdict(preset)
        data["available"] = True
        return data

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
        disclosure = _mode_note(self.snapshot, self.app_mode)
        if feed is None:
            return {
                "available": False,
                "state": "unavailable",
                "detail": "Alert feed unavailable. This is not an all-clear.",
                "count": 0,
                "alerts": [],
                "url": "https://www.weather.gov/",
                "disclosure": disclosure,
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
            "disclosure": "Historical replay: archived alerts are never current." if feed.state == "replay" else disclosure,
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
