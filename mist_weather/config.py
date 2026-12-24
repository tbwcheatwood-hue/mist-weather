"""Persistent user configuration for MIST (XDG config.json, atomic writes)."""
from __future__ import annotations

import ipaddress
import json
import math
import os
import tempfile
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .contracts import (
    AppConfig,
    DEFAULT_DRY_WINDOW_PRESETS,
    DryWindowPreset,
    RadarSite,
    SavedLocation,
    default_dry_window_presets,
)

CONFIG_VERSION = 2
APP_DIR_NAME = "mist-weather"
CONFIG_FILENAME = "config.json"

_STR_FIELDS = {
    "home_location_id", "active_location_id", "units", "temperature_unit", "wind_unit",
    "pressure_unit", "distance_unit", "precip_unit", "ai_provider", "ai_base_url", "ai_model",
    "active_dry_window_preset", "window_geometry", "last_place_id", "theme",
    "radar_product", "split_left_product", "split_right_product", "satellite_layer",
    "dispatch_webhook_url", "dispatch_ntfy_topic", "dispatch_ntfy_server",
    "dispatch_hermes_url", "mcp_transport", "mcp_host",
}
_INT_FIELDS = {
    "version", "poll_alerts_seconds", "poll_radar_seconds", "poll_forecast_seconds",
    "window_width", "window_height", "window_x", "window_y",
    "dispatch_cooldown_seconds", "mcp_port",
}
_FLOAT_FIELDS = {"ai_timeout", "notify_radius_miles", "radar_loop_speed"}
_BOOL_FIELDS = {
    "offline", "ai_enabled", "tray_enabled", "minimize_to_tray", "close_to_tray",
    "notify_watch", "notify_warning", "notify_advisories", "window_maximized",
    "auto_locate", "notify_forecast", "notify_forecast_rain", "notify_forecast_wind",
    "notify_forecast_temp", "notify_forecast_storm",
    "split_pane_enabled", "mrms_enabled", "overlay_spc_outlook", "overlay_spc_md",
    "overlay_spc_watch", "overlay_spc_lsr", "notify_lightning", "dispatch_enabled",
    "dispatch_desktop", "mcp_enabled",
}


def default_config_path() -> Path:
    override = os.environ.get("MIST_CONFIG_PATH")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base).expanduser() if base else Path.home() / ".config"
    return root / APP_DIR_NAME / CONFIG_FILENAME


def _finite_float(value: Any, default: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _coords_ok(lat: float, lon: float) -> bool:
    return (math.isfinite(lat) and math.isfinite(lon)
            and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0)


def _clean_http_url(value: Any) -> str:
    """Return a cleaned http(s) URL without credentials, or '' when invalid."""
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        parsed = urlparse(text)
    except ValueError:
        return ""
    if parsed.scheme not in {"http", "https"}:
        return ""
    if not parsed.netloc or "@" in parsed.netloc:
        return ""
    try:
        port = parsed.port
    except ValueError:
        return ""
    if port is not None and not 1 <= port <= 65535:
        return ""
    return text.rstrip("/") if parsed.path in {"", "/"} else text


def _is_loopback_host(host: str) -> bool:
    text = (host or "").strip().lower()
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def _json_safe(value: Any) -> Any:
    """Replace non-finite floats so config JSON is always strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _seeded_config() -> AppConfig:
    """First-run configuration: one real saved home location (no fixtures)."""
    from .providers.places import nearest_radar_sites

    radars = nearest_radar_sites(39.7392, -104.9903, limit=3)
    denver = SavedLocation(
        id="denver-co", name="Denver", region="CO", lat=39.7392, lon=-104.9903,
        timezone="America/Denver", nearest_radars=radars, is_home=True, order=0,
    )
    cfg = AppConfig(
        saved_locations=[denver], home_location_id="denver-co", active_location_id="denver-co",
        last_place_id="denver-co",
    )
    return cfg


def default_config() -> AppConfig:
    return _seeded_config()


def _coerce_radar(raw: Any, distance_km: float | None = None) -> RadarSite | None:
    if isinstance(raw, RadarSite):
        return raw
    if not isinstance(raw, dict):
        return None
    sid = str(raw.get("station_id") or raw.get("id") or "").strip().upper()
    if not sid:
        return None
    try:
        lat = float(raw.get("lat", raw.get("latitude", 0.0)))
        lon = float(raw.get("lon", raw.get("longitude", 0.0)))
        elev = float(raw.get("elevation_m", raw.get("elevation", 0.0)) or 0.0)
    except (TypeError, ValueError):
        return None
    if not _coords_ok(lat, lon) or not math.isfinite(elev):
        return None

    def _opt_float(v):
        try:
            return None if v is None else float(v)
        except (TypeError, ValueError):
            return None

    return RadarSite(
        station_id=sid,
        name=str(raw.get("name") or sid),
        lat=lat,
        lon=lon,
        elevation_m=elev,
        state=str(raw.get("state") or ""),
        distance_km=_opt_float(raw.get("distance_km", distance_km)),
        bearing_deg=_opt_float(raw.get("bearing_deg")),
    )


def _coerce_saved_location(raw: Any) -> SavedLocation | None:
    if isinstance(raw, SavedLocation):
        return raw
    if not isinstance(raw, dict):
        return None
    loc_id = str(raw.get("id") or raw.get("place_id") or "").strip()
    name = str(raw.get("name") or "").strip()
    if not loc_id and name:
        region = str(raw.get("region") or raw.get("state") or "").strip().lower()
        loc_id = "-".join(p for p in (name.lower().replace(" ", "-"), region) if p)
    if not loc_id or not name:
        return None
    try:
        lat = float(raw.get("lat", raw.get("latitude", 0.0)))
        lon = float(raw.get("lon", raw.get("longitude", 0.0)))
        order = int(raw.get("order", 0) or 0)
    except (TypeError, ValueError):
        return None
    if not _coords_ok(lat, lon):
        return None
    timezone_name = str(raw.get("timezone") or "").strip()
    radars = [r for r in (_coerce_radar(x) for x in (raw.get("nearest_radars") or [])) if r]
    if not radars:
        try:
            from .providers.places import nearest_radar_sites
            radars = nearest_radar_sites(lat, lon, limit=3)
        except Exception:
            radars = []
    return SavedLocation(
        id=loc_id, name=name, region=str(raw.get("region") or raw.get("state") or "").strip(),
        lat=lat, lon=lon, timezone=timezone_name, nearest_radars=radars,
        is_home=bool(raw.get("is_home", False)), is_sample=bool(raw.get("is_sample", False)),
        zip_code=str(raw.get("zip_code") or ""), pinned=bool(raw.get("pinned", True)), order=order,
    )


def _coerce_preset(raw: Any) -> DryWindowPreset | None:
    if isinstance(raw, DryWindowPreset):
        return raw
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    if not name:
        return None

    def _num(key: str, default: float | None) -> float | None:
        value = raw.get(key, default)
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    try:
        duration = max(1, int(raw.get("min_duration_hours", 2)))
    except (TypeError, ValueError):
        duration = 2
    return DryWindowPreset(
        name=name,
        max_precip_prob=float(_num("max_precip_prob", 30.0) if _num("max_precip_prob", 30.0) is not None else 30.0),
        max_wind_mph=_num("max_wind_mph", None),
        min_temp_f=_num("min_temp_f", None),
        max_temp_f=_num("max_temp_f", None),
        min_duration_hours=duration,
    )


def config_to_dict(config: AppConfig) -> dict[str, Any]:
    data = asdict(config)
    data["version"] = CONFIG_VERSION
    # Ensure JSON-safe plain structures even if callers attached custom objects.
    data = _json_safe(data)
    return json.loads(json.dumps(data, ensure_ascii=False, allow_nan=False))


def _base_config() -> AppConfig:
    cfg = AppConfig(saved_locations=[], dry_window_presets=default_dry_window_presets())
    cfg.home_location_id = ""
    cfg.active_location_id = ""
    cfg.last_place_id = ""
    return cfg


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off", ""}:
            return False
    return bool(value)


def config_from_dict(data: Any) -> AppConfig:
    """Build an AppConfig from possibly-old or partial JSON. Never raises on bad keys."""
    cfg = _base_config()
    if not isinstance(data, dict):
        return cfg
    legacy_locations = None
    for key in ("locations", "places", "favorites"):
        if key in data and "saved_locations" not in data:
            legacy_locations = data.get(key)
            break
    raw_locations = data["saved_locations"] if "saved_locations" in data else legacy_locations
    if raw_locations is not None and isinstance(raw_locations, list):
        seen: set[str] = set()
        locations: list[SavedLocation] = []
        for idx, raw in enumerate(raw_locations):
            loc = _coerce_saved_location(raw)
            if loc is None or loc.id in seen or loc.is_sample:
                continue
            loc.order = int(getattr(loc, "order", idx) or 0)
            seen.add(loc.id)
            locations.append(loc)
        locations.sort(key=lambda loc: (not loc.pinned, loc.order))
        for i, loc in enumerate(locations):
            loc.order = i
        cfg.saved_locations = locations
    elif "saved_locations" not in data and legacy_locations is None:
        # Brand-new config or v1 file with no location list: seed the real Denver default.
        seeded = _seeded_config()
        cfg.saved_locations = seeded.saved_locations
        cfg.home_location_id = seeded.home_location_id
        cfg.active_location_id = seeded.active_location_id
        cfg.last_place_id = seeded.last_place_id

    for f in fields(AppConfig):
        name = f.name
        if name in {"saved_locations", "dry_window_presets"} or name not in data:
            continue
        value = data[name]
        if name in _STR_FIELDS:
            cfg.__dict__[name] = str(value) if value is not None else ""
        elif name in _INT_FIELDS:
            try:
                cfg.__dict__[name] = int(value)
            except (TypeError, ValueError):
                pass
        elif name in _FLOAT_FIELDS:
            try:
                cfg.__dict__[name] = float(value)
            except (TypeError, ValueError):
                pass
        elif name in _BOOL_FIELDS:
            cfg.__dict__[name] = _as_bool(value)

    raw_presets = data.get("dry_window_presets")
    if isinstance(raw_presets, list):
        presets = [p for p in (_coerce_preset(x) for x in raw_presets) if p is not None]
        if presets:
            cfg.dry_window_presets = presets
    if not cfg.dry_window_presets:
        cfg.dry_window_presets = list(DEFAULT_DRY_WINDOW_PRESETS)

    # Legacy last_place_id -> active_location_id, and validate IDs against saved locations.
    saved_ids = [loc.id for loc in cfg.saved_locations]
    if not cfg.active_location_id and data.get("last_place_id"):
        cfg.active_location_id = str(data.get("last_place_id") or "")
    if cfg.active_location_id and cfg.active_location_id not in saved_ids:
        cfg.active_location_id = saved_ids[0] if saved_ids else ""
    if not cfg.active_location_id and saved_ids:
        cfg.active_location_id = saved_ids[0]
    if cfg.home_location_id and cfg.home_location_id not in saved_ids:
        cfg.home_location_id = ""
    if not cfg.home_location_id and saved_ids:
        home = next((loc for loc in cfg.saved_locations if loc.is_home), None)
        cfg.home_location_id = home.id if home else saved_ids[0]
    for loc in cfg.saved_locations:
        loc.is_home = loc.id == cfg.home_location_id
    if cfg.active_location_id and not cfg.last_place_id:
        cfg.last_place_id = cfg.active_location_id

    preset_names = {p.name for p in cfg.dry_window_presets}
    if cfg.active_dry_window_preset not in preset_names:
        cfg.active_dry_window_preset = cfg.dry_window_presets[0].name

    # Sanitize polling intervals, numeric settings and URL fields.
    cfg.poll_alerts_seconds = min(86400, max(30, int(cfg.poll_alerts_seconds)))
    cfg.poll_radar_seconds = min(86400, max(60, int(cfg.poll_radar_seconds)))
    cfg.poll_forecast_seconds = min(86400, max(60, int(cfg.poll_forecast_seconds)))
    cfg.dispatch_cooldown_seconds = min(604800, max(0, int(cfg.dispatch_cooldown_seconds)))
    cfg.ai_timeout = min(600.0, max(1.0, _finite_float(cfg.ai_timeout, 30.0)))
    cfg.notify_radius_miles = min(500.0, max(0.5, _finite_float(cfg.notify_radius_miles, 25.0)))
    cfg.radar_loop_speed = min(10.0, max(0.1, _finite_float(cfg.radar_loop_speed, 1.0)))
    cfg.ai_base_url = _clean_http_url(cfg.ai_base_url)
    cfg.dispatch_webhook_url = _clean_http_url(cfg.dispatch_webhook_url)
    cfg.dispatch_hermes_url = _clean_http_url(cfg.dispatch_hermes_url)
    cfg.dispatch_ntfy_server = _clean_http_url(cfg.dispatch_ntfy_server) or "https://ntfy.sh"
    try:
        port = int(cfg.mcp_port)
    except (TypeError, ValueError):
        port = 8765
    cfg.mcp_port = port if 1 <= port <= 65535 else 8765
    cfg.mcp_host = (cfg.mcp_host or "127.0.0.1").strip() or "127.0.0.1"
    if not _is_loopback_host(cfg.mcp_host):
        cfg.mcp_host = "127.0.0.1"
    if cfg.mcp_transport not in {"stdio", "http"}:
        cfg.mcp_transport = "stdio"
    cfg.version = CONFIG_VERSION
    return cfg


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load config safely. Corrupt files are backed up and replaced with defaults."""
    target = Path(path).expanduser() if path is not None else default_config_path()
    if not target.exists():
        cfg = _seeded_config()
        try:
            save_config(cfg, target)
        except OSError:
            pass
        return cfg
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("config root is not a JSON object")
        cfg = config_from_dict(raw)
    except Exception:
        backup = target.with_name(target.name + ".corrupt")
        try:
            if target.exists():
                os.replace(target, backup)
        except OSError:
            pass
        cfg = _seeded_config()
        try:
            save_config(cfg, target)
        except OSError:
            pass
        return cfg
    return cfg


def save_config(config: AppConfig, path: str | Path | None = None) -> Path:
    """Atomically write config JSON (temp file in the same directory + os.replace)."""
    target = Path(path).expanduser() if path is not None else default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config_to_dict(config), ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


__all__ = [
    "CONFIG_VERSION",
    "config_from_dict",
    "config_to_dict",
    "default_config",
    "default_config_path",
    "load_config",
    "save_config",
]
