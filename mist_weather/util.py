"""Small, dependency-light helpers shared by every MIST component."""
from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

UTC = timezone.utc


def utcnow() -> datetime:
    return datetime.now(UTC)


def to_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_time(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp from a feed and normalise it to UTC."""
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return to_utc(dt)


def iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return to_utc(dt).isoformat().replace("+00:00", "Z")


def get_zone(name: str | None) -> ZoneInfo:
    try:
        return ZoneInfo(name or "UTC")
    except (ZoneInfoNotFoundError, ValueError, TypeError):
        return ZoneInfo("UTC")


def to_local(dt: datetime | None, tz_name: str | None) -> datetime | None:
    if dt is None:
        return None
    return to_utc(dt).astimezone(get_zone(tz_name))


def format_local(dt: datetime | None, tz_name: str | None, fmt: str = "%a %b %d, %I:%M %p %Z") -> str:
    local = to_local(dt, tz_name)
    if local is None:
        return "—"
    text = local.strftime(fmt)
    return text.replace(" 0", " ") if "%d" in fmt else text


def format_utc(dt: datetime | None, fmt: str = "%Y-%m-%d %H:%M:%S UTC") -> str:
    if dt is None:
        return "—"
    return to_utc(dt).strftime(fmt)


def format_age(dt: datetime | None, now: datetime | None = None) -> str:
    if dt is None:
        return "unknown age"
    seconds = max(0, int(((now or utcnow()) - to_utc(dt)).total_seconds()))
    if seconds < 60:
        return f"{seconds} s ago"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min ago"
    hours = minutes / 60
    if hours < 48:
        return f"{hours:.1f} hr ago"
    return f"{hours / 24:.1f} days ago"


def stable_id(prefix: str, *parts: object) -> str:
    raw = "|".join(str(p) for p in parts)
    return f"{prefix}_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:12]}"


def c_to_f(c: float | None) -> float | None:
    return None if c is None else c * 9.0 / 5.0 + 32.0


def kmh_to_mph(v: float | None) -> float | None:
    return None if v is None else v * 0.621371192


def m_to_mi(v: float | None) -> float | None:
    return None if v is None else v / 1609.344


def pa_to_inhg(v: float | None) -> float | None:
    return None if v is None else v / 3386.389


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def parse_speed_mph(value: object) -> float | None:
    """Parse NWS wind text such as ``"8 mph"`` or ``"10 to 15 mph"``.

    A range resolves to its upper bound; the original text stays available for
    display so the range is not hidden.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    nums = [float(n) for n in _NUM.findall(str(value))]
    return max(nums) if nums else None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def wind_chill_f(temp_f: float, wind_mph: float) -> float | None:
    if temp_f > 50 or wind_mph < 3:
        return None
    v = wind_mph ** 0.16
    return 35.74 + 0.6215 * temp_f - 35.75 * v + 0.4275 * temp_f * v


def heat_index_f(temp_f: float, humidity: float) -> float | None:
    if temp_f < 80 or humidity < 40:
        return None
    t, r = temp_f, humidity
    hi = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * r
        - 0.22475541 * t * r
        - 0.00683783 * t * t
        - 0.05481717 * r * r
        + 0.00122874 * t * t * r
        + 0.00085282 * t * r * r
        - 0.00000199 * t * t * r * r
    )
    if humidity < 13 and 80 <= t <= 112:
        hi -= ((13 - humidity) / 4) * math.sqrt((17 - abs(t - 95)) / 17)
    elif humidity > 85 and 80 <= t <= 87:
        hi += ((humidity - 85) / 10) * ((87 - t) / 5)
    return hi


def derived_feels_like(temp_f: float | None, wind_mph: float | None, humidity: float | None) -> tuple[float | None, str]:
    """Return (feels-like, basis). Show only when the calculation is legitimate."""
    if temp_f is None:
        return None, ""
    wc = wind_chill_f(temp_f, wind_mph) if wind_mph is not None else None
    if wc is not None:
        return wc, "Wind chill"
    if humidity is not None:
        hi = heat_index_f(temp_f, humidity)
        if hi is not None:
            return hi, "Heat index"
    return None, ""


def age_seconds(dt: datetime | None, now: datetime | None = None) -> float | None:
    if dt is None:
        return None
    return max(0.0, ((now or utcnow()) - to_utc(dt)).total_seconds())


def human_duration(seconds: float) -> str:
    seconds = abs(int(seconds))
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min"
    return f"{seconds // 3600} hr {seconds % 3600 // 60} min"
