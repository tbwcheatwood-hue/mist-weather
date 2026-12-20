"""Keyless IP geolocation for the app's current-location feature.

Uses ipwho.is first and ipapi.co as a fallback. Network calls have a short
timeout. ``MIST_DISABLE_GEOLOCATE=1`` disables detection completely.
"""
from __future__ import annotations

import os
import re
from typing import Any

import requests

from ..contracts import SavedLocation
from .places import _state_abbr, _timezone_for_region, nearest_radar_sites

PRIMARY_URL = "https://ipwho.is/"
FALLBACK_URL = "https://ipapi.co/json/"
CACHE_KEY = "auto_location"
DEFAULT_USER_AGENT = "MIST-weather/0.2 (desktop weather workstation; local user)"


class GeoLocateError(RuntimeError):
    """Current-location lookup failed or is disabled."""


def _disabled() -> bool:
    return os.environ.get("MIST_DISABLE_GEOLOCATE", "").strip().lower() in {"1", "true", "yes", "on"}


def _slug(text: str) -> str:
    out = re.sub(r"[^a-zA-Z0-9]+", "-", str(text or "")).strip("-").lower()
    return out or "location"


def _from_payload(data: Any, fallback_name: str = "") -> SavedLocation:
    if not isinstance(data, dict):
        raise GeoLocateError("geolocation response is not an object")
    if data.get("success") is False:
        raise GeoLocateError(str(data.get("message") or "geolocation failed"))
    if data.get("error") is True or data.get("error"):
        raise GeoLocateError(str(data.get("reason") or data.get("error") or "geolocation failed"))
    try:
        lat = float(data.get("latitude"))
        lon = float(data.get("longitude"))
    except (TypeError, ValueError) as exc:
        raise GeoLocateError("geolocation response has no coordinates") from exc
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise GeoLocateError("geolocation coordinates are out of range")
    country = str(data.get("country_code") or data.get("country") or "").upper()
    if country in {"US", "USA", "UNITED STATES"}:
        country = "US"
    elif len(country) != 2:
        country = country[:2] if country else ""
    raw_region = data.get("region") or data.get("region_code") or data.get("regionName") or ""
    region = _state_abbr(str(raw_region)) if country == "US" else str(raw_region)
    if country == "US" and len(region) != 2:
        region = _state_abbr(str(data.get("region_code") or data.get("region") or ""))
    name = str(data.get("city") or data.get("regionName") or fallback_name or "").strip()
    if not name:
        name = "Current location"
    tz = str(data.get("timezone") or "").strip()
    if not tz and isinstance(data.get("timezone"), dict):
        tz = str(data["timezone"].get("id") or "").strip()
    if not tz:
        tz = _timezone_for_region(region, country or "US")
    loc_id = f"auto-{_slug(name)}-{_slug(region)}" if region else f"auto-{_slug(name)}"
    return SavedLocation(
        id=loc_id, name=name, region=region, lat=lat, lon=lon, timezone=tz,
        nearest_radars=nearest_radar_sites(lat, lon, limit=3),
    )


def _cached(cache: Any) -> SavedLocation | None:
    if cache is None:
        return None
    try:
        raw = cache.get_setting(CACHE_KEY, None)
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    try:
        lat, lon = float(raw["lat"]), float(raw["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    name = str(raw.get("name") or "Current location")
    region = str(raw.get("region") or "")
    return SavedLocation(
        id=str(raw.get("id") or f"auto-{_slug(name)}"),
        name=name, region=region, lat=lat, lon=lon,
        timezone=str(raw.get("timezone") or _timezone_for_region(region, "US")),
        nearest_radars=nearest_radar_sites(lat, lon, limit=3),
    )


def _store_cache(cache: Any, loc: SavedLocation) -> None:
    if cache is None:
        return
    try:
        cache.set_setting(CACHE_KEY, {
            "id": loc.id, "name": loc.name, "region": loc.region,
            "lat": loc.lat, "lon": loc.lon, "timezone": loc.timezone,
        })
    except Exception:
        pass


def detect_current_location(*, session: Any = None, timeout: float = 5.0,
                            cache: Any = None, use_cache: bool = True) -> SavedLocation:
    """Detect the current city from the public IP address.

    Falls back to the last cached detection on network failure. Raises
    ``GeoLocateError`` when disabled and no cached location exists.
    """
    if _disabled():
        cached = _cached(cache) if use_cache else None
        if cached is not None:
            return cached
        raise GeoLocateError("current-location detection is disabled")
    sess = session or requests.Session()
    headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": "application/json"}
    errors: list[str] = []
    for url in (PRIMARY_URL, FALLBACK_URL):
        try:
            response = sess.get(url, headers=headers, timeout=float(timeout or 5.0))
            status = int(getattr(response, "status_code", 200))
            if status >= 400:
                errors.append(f"HTTP {status}")
                continue
            loc = _from_payload(response.json())
        except GeoLocateError as exc:
            errors.append(str(exc))
            continue
        except Exception as exc:  # noqa: BLE001 - network and JSON errors
            errors.append(f"{type(exc).__name__}: {exc}")
            continue
        _store_cache(cache, loc)
        return loc
    cached = _cached(cache) if use_cache else None
    if cached is not None:
        return cached
    raise GeoLocateError("; ".join(errors) or "geolocation failed")


__all__ = ["GeoLocateError", "detect_current_location", "PRIMARY_URL", "FALLBACK_URL"]
