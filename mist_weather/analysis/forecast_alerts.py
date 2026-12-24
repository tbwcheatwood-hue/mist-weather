"""Deterministic forecast notices for saved places (not official warnings).

MIST already has official NWS alerts. This module turns the *forecast* MIST
already fetches into early heads-up notices: rain starting later, a stronger
wind, a sharp temperature drop or freeze, or a thunderstorm mention. Every
notice is derived from a forecast period that has a real value. Missing values
are never treated as 0% rain or as calm wind, and sample/replay/cached archive
data never produces a current notice.

These notices are not official warnings. Each detail text says so plainly.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from ..contracts import ForecastNotice, HourlyPeriod, WeatherSnapshot

# ---- Thresholds (documented so users can reason about them) ----------------
RAIN_POP_THRESHOLD = 40.0        # percent rain chance that counts as "rain possible"
RAIN_HORIZON_HOURS = 12          # only look this far ahead for rain onset
WIND_GUST_STRONG_MPH = 25.0      # a gust at or above this is worth a heads-up
WIND_INCREASE_MPH = 10.0         # or a sustained speed rise of this much...
WIND_INCREASE_MIN_MPH = 15.0     # ...to at least this sustained speed
WIND_HORIZON_HOURS = 12
TEMP_DROP_F = 15.0               # sharp temperature drop
TEMP_DROP_WINDOW_HOURS = 12
FREEZE_F = 32.0                  # freezing threshold
FREEZE_HORIZON_HOURS = 24
STORM_POP_PERCENT = 60.0         # rain chance + gust combo that hints at storms
STORM_GUST_MPH = 30.0
STORM_HORIZON_HOURS = 12
MAX_NOTICES = 3                  # cap per refresh so notifications stay useful
NOT_OFFICIAL = "Forecast notice, not an official warning."
TRACKER_TTL_HOURS = 6            # a notified key stays quiet for this long
TRACKER_MAX_KEYS = 200
_CURRENT_HOUR_GRACE = timedelta(minutes=30)  # keep the period that contains "now"
_THUNDER_WORDS = ("thunder", "t-storm", "tstorm", "storm")


@dataclass
class _Window:
    period: HourlyPeriod
    start_local: datetime
    start_utc: datetime


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _resolve_tz(snapshot: WeatherSnapshot) -> ZoneInfo:
    for name in (getattr(snapshot, "timezone", ""), getattr(getattr(snapshot, "location", None), "timezone", "")):
        if name:
            try:
                return ZoneInfo(str(name))
            except Exception:
                pass
    return ZoneInfo("UTC")


def _fmt_time(dt_local: datetime) -> str:
    hour = dt_local.hour % 12 or 12
    suffix = "AM" if dt_local.hour < 12 else "PM"
    if dt_local.minute:
        return f"{hour}:{dt_local.minute:02d} {suffix}"
    return f"{hour} {suffix}"


def _flag(config: Any, name: str, default: bool = True) -> bool:
    if config is None:
        return default
    value = config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)
    if value is None:
        return default
    return bool(value)


def _source_label(snapshot: WeatherSnapshot) -> str:
    for prov in getattr(snapshot, "provenance", None) or []:
        source = getattr(prov, "source", "") or ""
        if source and "alert" not in source.lower():
            return source
    return "Forecast provider"


def _relevant_windows(snapshot: WeatherSnapshot, now: datetime, tz: ZoneInfo) -> list[_Window]:
    windows: list[_Window] = []
    for period in getattr(snapshot, "hourly", None) or []:
        start_utc = _as_utc(getattr(period, "start", None))
        if start_utc is None:
            continue
        end_utc = _as_utc(getattr(period, "end", None))
        if end_utc is not None and end_utc <= now:
            continue
        if end_utc is None and start_utc + timedelta(hours=1) <= now:
            continue
        if start_utc + timedelta(hours=1) < now - _CURRENT_HOUR_GRACE:
            continue
        try:
            start_local = start_utc.astimezone(tz)
        except Exception:
            start_local = start_utc
        windows.append(_Window(period=period, start_local=start_local, start_utc=start_utc))
    windows.sort(key=lambda w: w.start_utc)
    return windows


def _within(window: _Window, now: datetime, hours: int) -> bool:
    return timedelta(0) <= window.start_utc - now <= timedelta(hours=hours)


def _finite(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _baseline(snapshot: WeatherSnapshot, windows: list[_Window], attr: str) -> float | None:
    current = getattr(snapshot, "current", None)
    if current is not None:
        value = _finite(getattr(current, attr, None))
        if value is not None:
            return value
    if windows:
        return _finite(getattr(windows[0].period, attr, None))
    return None


def _notice(
    snapshot: WeatherSnapshot,
    *,
    kind: str,
    key_suffix: str,
    headline: str,
    detail: str,
    severity: str,
    valid_time: datetime | None,
    source: str,
) -> ForecastNotice:
    location = snapshot.location
    place_id = str(getattr(location, "id", "") or "")
    place_name = str(getattr(location, "label", None) or getattr(location, "name", "") or "")
    valid_utc = _as_utc(valid_time)
    hour_tag = valid_utc.astimezone(timezone.utc).strftime("%Y%m%dT%H") if valid_utc else "now"
    key = f"{place_id}:{kind}:{key_suffix}:{hour_tag}"
    if NOT_OFFICIAL not in detail:
        detail = f"{detail.rstrip()} {NOT_OFFICIAL}"
    return ForecastNotice(
        key=key,
        kind=kind,
        headline=headline,
        detail=detail,
        severity=severity,
        place_id=place_id,
        place_name=place_name,
        valid_time=valid_utc,
        fetched_at=_as_utc(getattr(snapshot, "fetched_at", None)),
        source=source,
        mode=str(getattr(snapshot, "mode", "") or "live"),
    )


# ---------------------------------------------------------------------------
# Individual notice rules
# ---------------------------------------------------------------------------
def _rain_notice(snapshot: WeatherSnapshot, windows: list[_Window], now: datetime,
                 place_name: str, source: str, tz: ZoneInfo) -> ForecastNotice | None:
    if not windows:
        return None
    first = windows[0]
    first_pop = _finite(first.period.pop_percent)
    if first_pop is None:
        # Without a current rain chance we cannot say whether it is dry now.
        return None
    if first_pop >= RAIN_POP_THRESHOLD:
        # Already raining/rainy now: onset does not apply.
        return None
    for window in windows[1:]:
        if not _within(window, now, RAIN_HORIZON_HOURS):
            continue
        pop = _finite(window.period.pop_percent)
        if pop is None:
            continue
        if pop >= RAIN_POP_THRESHOLD:
            when = _fmt_time(window.start_local)
            headline = f"Rain possible around {when} in {place_name}"
            detail = (
                f"Forecast rain chance rises to {pop:.0f}% at {when} "
                f"(now {first_pop:.0f}%). Hourly values are a forecast chance, not a guarantee."
            )
            return _notice(snapshot, kind="rain_onset", key_suffix="onset", headline=headline,
                           detail=detail, severity="caution", valid_time=window.start_utc,
                           source=window.period.source_id or source)
    return None


def _wind_notice(snapshot: WeatherSnapshot, windows: list[_Window], now: datetime,
                 place_name: str, source: str) -> ForecastNotice | None:
    base_speed = _baseline(snapshot, windows, "wind_speed_mph")
    for window in windows:
        if not _within(window, now, WIND_HORIZON_HOURS):
            continue
        speed = _finite(window.period.wind_speed_mph)
        gust = _finite(window.period.wind_gust_mph)
        strong_gust = gust is not None and gust >= WIND_GUST_STRONG_MPH
        rising = (
            speed is not None and base_speed is not None
            and speed >= WIND_INCREASE_MIN_MPH and speed - base_speed >= WIND_INCREASE_MPH
        )
        if not (strong_gust or rising):
            continue
        when = _fmt_time(window.start_local)
        if strong_gust and rising:
            headline = f"Stronger wind with gusts around {when} in {place_name}"
            detail = (f"Wind rises from {base_speed:.0f} mph to {speed:.0f} mph with gusts to "
                      f"{gust:.0f} mph around {when}." if base_speed is not None else
                      f"Wind reaches {speed:.0f} mph with gusts to {gust:.0f} mph around {when}.")
        elif strong_gust:
            headline = f"Strong gusts expected around {when} in {place_name}"
            speed_part = f"wind {speed:.0f} mph, " if speed is not None else ""
            detail = f"Gusts reach {gust:.0f} mph around {when} ({speed_part}forecast)."
        else:
            headline = f"Wind picking up around {when} in {place_name}"
            detail = (f"Wind increases from {base_speed:.0f} mph to {speed:.0f} mph around {when}."
                      if base_speed is not None else
                      f"Wind reaches {speed:.0f} mph around {when}.")
        return _notice(snapshot, kind="wind_shift", key_suffix="wind", headline=headline,
                       detail=detail, severity="caution", valid_time=window.start_utc,
                       source=window.period.source_id or source)
    return None


def _temperature_notices(snapshot: WeatherSnapshot, windows: list[_Window], now: datetime,
                         place_name: str, source: str) -> list[ForecastNotice]:
    out: list[ForecastNotice] = []
    base_temp = _baseline(snapshot, windows, "temperature_f")
    drop_done = False
    for window in windows:
        temp = _finite(window.period.temperature_f)
        if temp is None:
            continue
        when = _fmt_time(window.start_local)
        if (not drop_done and base_temp is not None and _within(window, now, TEMP_DROP_WINDOW_HOURS)
                and temp <= base_temp - TEMP_DROP_F):
            drop_done = True
            out.append(_notice(
                snapshot, kind="temperature_drop", key_suffix="drop",
                headline=f"Temperatures dropping to {temp:.0f}°F around {when} in {place_name}",
                detail=f"Forecast temperature falls from {base_temp:.0f}°F to {temp:.0f}°F by {when}.",
                severity="info", valid_time=window.start_utc,
                source=window.period.source_id or source,
            ))
        if (_within(window, now, FREEZE_HORIZON_HOURS) and temp <= FREEZE_F
                and (base_temp is None or base_temp > FREEZE_F)):
            out.append(_notice(
                snapshot, kind="temperature_drop", key_suffix="freeze",
                headline=f"At or below freezing around {when} in {place_name}",
                detail=f"Forecast temperature reaches {temp:.0f}°F around {when}."
                       + (f" It is {base_temp:.0f}°F now." if base_temp is not None else ""),
                severity="caution", valid_time=window.start_utc,
                source=window.period.source_id or source,
            ))
            break
    return out


def _storm_notice(snapshot: WeatherSnapshot, windows: list[_Window], now: datetime,
                  place_name: str, source: str) -> ForecastNotice | None:
    for window in windows:
        if not _within(window, now, STORM_HORIZON_HOURS):
            continue
        text = str(getattr(window.period, "short_forecast", "") or "").lower()
        pop = _finite(window.period.pop_percent)
        gust = _finite(window.period.wind_gust_mph)
        thunder = any(word in text for word in _THUNDER_WORDS)
        combo = (pop is not None and pop >= STORM_POP_PERCENT
                 and gust is not None and gust >= STORM_GUST_MPH)
        if not (thunder or combo):
            continue
        when = _fmt_time(window.start_local)
        if thunder:
            headline = f"Thunderstorms mentioned in the forecast around {when} in {place_name}"
            detail = f"Forecast text says \"{window.period.short_forecast.strip()}\" for {when}."
        else:
            headline = f"Stormy conditions possible around {when} in {place_name}"
            detail = (f"Forecast shows a {pop:.0f}% rain chance with gusts to {gust:.0f} mph "
                      f"around {when}.")
        return _notice(snapshot, kind="storm_risk", key_suffix="storm", headline=headline,
                       detail=detail, severity="caution", valid_time=window.start_utc,
                       source=window.period.source_id or source)
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def forecast_notices(
    snapshot: WeatherSnapshot | None,
    *,
    now: datetime | None = None,
    config: Any = None,
) -> list[ForecastNotice]:
    """Build forecast notices for one snapshot, newest first by valid time.

    Returns an empty list for missing snapshots, sample/replay data and any
    malformed input. Never raises on bad periods.
    """
    try:
        if snapshot is None:
            return []
        mode = str(getattr(snapshot, "mode", "") or "").strip().lower()
        location = getattr(snapshot, "location", None)
        if mode in {"sample", "replay", "archive"} or bool(getattr(location, "sample", False)):
            return []
        if mode not in {"live", "cached"}:
            return []
        if not _flag(config, "notify_forecast", True):
            return []
        for prov in getattr(snapshot, "provenance", None) or []:
            if str(getattr(prov, "mode", "") or "").lower() in {"sample", "replay"}:
                return []
        now_utc = _as_utc(now) or _utcnow()
        tz = _resolve_tz(snapshot)
        windows = _relevant_windows(snapshot, now_utc, tz)
        if not windows:
            return []
        place_name = str(
            getattr(location, "label", None)
            or getattr(location, "name", "")
            or "your place"
        )
        source = _source_label(snapshot)
        notices: list[ForecastNotice] = []
        if _flag(config, "notify_forecast_rain", True):
            notice = _rain_notice(snapshot, windows, now_utc, place_name, source, tz)
            if notice is not None:
                notices.append(notice)
            storm = _storm_notice(snapshot, windows, now_utc, place_name, source)
            if storm is not None and _flag(config, "notify_forecast_storm", True):
                notices.append(storm)
        if _flag(config, "notify_forecast_wind", True):
            notice = _wind_notice(snapshot, windows, now_utc, place_name, source)
            if notice is not None:
                notices.append(notice)
        if _flag(config, "notify_forecast_temp", True):
            notices.extend(_temperature_notices(snapshot, windows, now_utc, place_name, source))
        notices.sort(key=lambda n: (n.valid_time is None, n.valid_time or now_utc, n.key))
        return notices[:MAX_NOTICES]
    except Exception:
        # A malformed snapshot must never break weather refresh or notifications.
        return []


def new_notices(
    previous_keys: Iterable[str] | None,
    notices: Iterable[ForecastNotice] | None,
) -> list[ForecastNotice]:
    """Pure dedupe helper: notices whose key is not in ``previous_keys``."""
    seen = set(previous_keys or ())
    out: list[ForecastNotice] = []
    for notice in notices or ():
        if notice is None or notice.key in seen:
            continue
        seen.add(notice.key)
        out.append(notice)
    return out


class ForecastNoticeTracker:
    """Quiet repeat notices across refreshes; keys expire after a window.

    Keys include the place id, so switching places cannot silence or mix
    another place's notices. The tracker keeps no Qt state and is safe to use
    from any thread that owns the state object.
    """

    def __init__(self, *, ttl_hours: float = TRACKER_TTL_HOURS, max_keys: int = TRACKER_MAX_KEYS):
        self.ttl = timedelta(hours=float(ttl_hours))
        self.max_keys = max(1, int(max_keys))
        self._seen: dict[str, datetime] = {}

    def _prune(self, now: datetime) -> None:
        cutoff = now - self.ttl
        for key in [k for k, when in self._seen.items() if when < cutoff]:
            del self._seen[key]

    def new_notices(
        self,
        notices: Iterable[ForecastNotice] | None,
        *,
        now: datetime | None = None,
    ) -> list[ForecastNotice]:
        now_utc = _as_utc(now) or _utcnow()
        self._prune(now_utc)
        fresh: list[ForecastNotice] = []
        for notice in notices or ():
            if notice is None or not notice.key:
                continue
            valid = _as_utc(notice.valid_time)
            # A notice is relevant through its forecast hour; older ones are stale.
            if valid is not None and now_utc > valid + timedelta(hours=1):
                continue
            if notice.key in self._seen:
                continue
            fresh.append(notice)
        for notice in fresh:
            self._seen[notice.key] = now_utc
            # Keep the newest keys when the cap is reached.
            while len(self._seen) > self.max_keys:
                oldest = min(self._seen, key=lambda k: self._seen[k])
                del self._seen[oldest]
        return fresh

    def reset(self) -> None:
        self._seen.clear()

    def forget_place(self, place_id: str) -> None:
        prefix = f"{place_id}:"
        for key in [k for k in self._seen if k.startswith(prefix)]:
            del self._seen[key]

    def seen_count(self) -> int:
        return len(self._seen)


__all__ = [
    "FREEZE_F",
    "MAX_NOTICES",
    "NOT_OFFICIAL",
    "RAIN_POP_THRESHOLD",
    "TEMP_DROP_F",
    "WIND_GUST_STRONG_MPH",
    "ForecastNoticeTracker",
    "forecast_notices",
    "new_notices",
]
