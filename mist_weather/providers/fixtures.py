"""Explicit sample data for the fictional Cedar Valley place.

REPLAY / DEMO ONLY. Every record here is a fixture. The live application must
never call this module for a real place or in AppMode.LIVE; fixtures are used
only for SAMPLE_PLACE or an explicit AppMode.REPLAY session. Every status and
provenance object says ``sample``/``replay`` so sample data cannot look live.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from ..contracts import (
    AlertFeed,
    DailyPeriod,
    DataProvenance,
    FeedStatus,
    HourlyPeriod,
    Observation,
    WeatherSnapshot,
)
from ..util import format_local, get_zone, iso_utc, to_utc, utcnow
from .places import SAMPLE_PLACE

REPLAY_ONLY = True
SAMPLE_SOURCE = "MIST sample fixture"
SAMPLE_ATTRIBUTION = "Fictional fixture data for layout and demo use. Not real weather and not an official alert source."

# Local hour -> (temperature F, rain chance %, wind mph, forecast)
_AFTERNOON_PROFILE: list[tuple[int, float, float | None, float, str]] = [
    (10, 68, 5, 8, "Partly cloudy"),
    (11, 70, 5, 9, "Partly cloudy"),
    (12, 72, 15, 10, "Mostly sunny"),
    # 1 PM is 11% (not 10%) so the 2-4 PM window (5%, 10%) is the unique winner
    # under the deterministic ranking: lowest max, then lowest mean, then earliest.
    (13, 73, 11, 11, "Mostly sunny"),
    (14, 74, 5, 12, "Partly cloudy"),
    (15, 73, 10, 12, "Partly cloudy"),
    (16, 70, None, 14, "Clouds increase"),   # deliberate gap: missing, not 0%
    (17, 67, 40, 15, "Isolated showers"),
    (18, 65, 35, 13, "Light showers"),
    (19, 64, 20, 11, "Mostly cloudy"),
    (20, 63, 15, 10, "Mostly cloudy"),
]
_DEWPOINT_F = {10: 48, 11: 48, 12: 49, 13: 49, 14: 50, 15: 50, 16: None, 17: 52, 18: 52, 19: 51, 20: 50}


def _source_id(kind: str, start: datetime) -> str:
    return f"sample:{kind}:{iso_utc(start)}"


def _periods_for_day(local_day, hours: list[int]) -> list[HourlyPeriod]:
    tz = get_zone(SAMPLE_PLACE.timezone)
    out: list[HourlyPeriod] = []
    for hour, temp_f, pop, wind, forecast in _AFTERNOON_PROFILE:
        if hour not in hours:
            continue
        start_local = datetime(local_day.year, local_day.month, local_day.day, hour, tzinfo=tz)
        end_local = start_local + timedelta(hours=1)
        start = to_utc(start_local)
        end = to_utc(end_local)
        humidity = 50.0 + (hour - 14) * 2.0
        out.append(
            HourlyPeriod(
                start=start,
                end=end,
                temperature_f=temp_f,
                temperature_unit="°F",
                pop_percent=pop,
                wind_speed_mph=wind,
                wind_speed_text=f"{wind:g} mph",
                wind_gust_mph=None,
                dewpoint_f=_DEWPOINT_F.get(hour),
                humidity_percent=humidity,
                feels_like_f=None,   # no legitimate wind-chill or heat-index range here
                feels_like_basis="",
                short_forecast=forecast,
                is_daytime=hour < 20,
                source_id=_source_id("hour", start),
            )
        )
    return out


def sample_hourly(now: datetime | None = None) -> list[HourlyPeriod]:
    """Hourly fixture for local today (10 AM-8 PM) and tomorrow afternoon.

    The second day's 12 PM-6 PM block keeps the dry-window demo meaningful when
    it is already evening in the sample city's timezone. Both days carry the
    same deliberate 4 PM gap.
    """
    tz = ZoneInfo(SAMPLE_PLACE.timezone)
    local_now = to_utc(now or utcnow()).astimezone(tz)
    today = local_now.date()
    tomorrow = today + timedelta(days=1)
    periods = _periods_for_day(today, list(range(10, 21)))
    # Tomorrow: complete afternoon 12-7 PM, with 4 PM missing.
    for hour, temp_f, pop, wind, forecast in _AFTERNOON_PROFILE:
        if hour < 12 or hour > 19:
            continue
        start_local = datetime(tomorrow.year, tomorrow.month, tomorrow.day, hour, tzinfo=tz)
        end_local = start_local + timedelta(hours=1)
        start, end = to_utc(start_local), to_utc(end_local)
        periods.append(
            HourlyPeriod(
                start=start, end=end, temperature_f=temp_f, pop_percent=pop,
                wind_speed_mph=wind, wind_speed_text=f"{wind:g} mph", wind_gust_mph=None,
                dewpoint_f=_DEWPOINT_F.get(hour), humidity_percent=50.0 + (hour - 14) * 2.0,
                short_forecast=forecast, is_daytime=hour < 20, source_id=_source_id("hour", start),
            )
        )
    periods.sort(key=lambda p: p.start)
    return periods


def sample_daily(now: datetime | None = None) -> list[DailyPeriod]:
    tz = ZoneInfo(SAMPLE_PLACE.timezone)
    local_now = to_utc(now or utcnow()).astimezone(tz)
    today = local_now.date()
    rows = [
        ("Today", 75, 68, 15, 12, "Partly cloudy", "Partly cloudy with isolated evening showers."),
        ("Tomorrow", 77, 66, 20, 13, "Mostly sunny", "Mostly sunny with a small chance of afternoon showers."),
        ("Day 3", 74, 64, 10, 10, "Sunny", "Sunny and mild."),
        ("Day 4", 71, 62, 5, 9, "Mostly sunny", "Mostly sunny and cooler."),
    ]
    out: list[DailyPeriod] = []
    for offset, (name, hi, lo, pop, wind, short, detailed) in enumerate(rows):
        day = today + timedelta(days=offset)
        day_start = to_utc(datetime(day.year, day.month, day.day, 6, tzinfo=tz))
        day_end = day_start + timedelta(hours=12)
        night_start, night_end = day_end, day_end + timedelta(hours=12)
        sid = _source_id("day", day_start)
        out.append(DailyPeriod(
            name=name, start=day_start, end=day_end, temperature_f=hi, pop_percent=pop,
            wind_speed_mph=wind, wind_speed_text=f"{wind:g} mph", short_forecast=short,
            detailed_forecast=detailed, is_daytime=True, source_id=sid + ":day",
        ))
        out.append(DailyPeriod(
            name=name + " Night", start=night_start, end=night_end, temperature_f=lo,
            pop_percent=max(0, (pop or 0) - 5) if pop is not None else None,
            wind_speed_mph=max(0, wind - 2), wind_speed_text=f"{max(0, wind - 2):g} mph",
            short_forecast="Partly cloudy", detailed_forecast="Partly cloudy overnight.",
            is_daytime=False, source_id=sid + ":night",
        ))
    return out


def sample_weather_bundle(now: datetime | None = None, *, mode: str = "replay"):
    """Return a complete sample WeatherBundle-like object (snapshot + alerts).

    ``mode`` must be replay/sample; passing "live" is rejected so fixture data
    can never be labelled or requested as live weather.
    """
    if str(mode).lower() == "live":
        raise ValueError("sample_weather_bundle is replay/demo only and cannot be used as live data")
    from .nws import WeatherBundle  # local import avoids a module cycle

    stamp = to_utc(now or utcnow())
    tz_name = SAMPLE_PLACE.timezone or "America/Denver"
    hourly = sample_hourly(stamp)
    daily = sample_daily(stamp)
    try:
        local_label = format_local(stamp, tz_name, "%a %b %d, %I:%M %p %Z")
    except Exception:
        local_label = stamp.strftime("%a %b %d, %H:%M UTC")
    current = Observation(
        station_id="KCVD",
        station_name="Cedar Valley Sample Station",
        timestamp=stamp,
        text_description="Partly cloudy",
        temperature_f=68.0,
        wind_speed_mph=8.0,
        wind_gust_mph=None,
        dewpoint_f=48.0,
        humidity_percent=52.0,
        pressure_inhg=29.97,
        visibility_mi=10.0,
        feels_like_f=None,
        feels_like_basis="",
        lat=SAMPLE_PLACE.lat,
        lon=SAMPLE_PLACE.lon,
        source_id=f"sample:obs:{iso_utc(stamp)}",
    )
    provenance = [
        DataProvenance(
            source_id="sample:hourly", source=SAMPLE_SOURCE, product="sample hourly forecast",
            coverage=SAMPLE_PLACE.label, units="imperial (F, mph, %, inHg, mi)",
            valid_time=hourly[0].start if hourly else stamp, fetch_time=stamp, mode="sample",
            url="", attribution=SAMPLE_ATTRIBUTION,
            notes="Fictional fixture. Deliberate missing 4 PM rain chance; not treated as zero.",
        ),
        DataProvenance(
            source_id="sample:daily", source=SAMPLE_SOURCE, product="sample multi-day forecast",
            coverage=SAMPLE_PLACE.label, units="imperial (F, mph, %, inHg, mi)",
            valid_time=daily[0].start if daily else stamp, fetch_time=stamp, mode="sample",
            url="", attribution=SAMPLE_ATTRIBUTION, notes="Fictional fixture.",
        ),
        DataProvenance(
            source_id=current.source_id, source=SAMPLE_SOURCE, product="sample observation",
            coverage=f"KCVD sample station · {SAMPLE_PLACE.label}",
            units="imperial (F, mph, %, inHg, mi)", valid_time=stamp, fetch_time=stamp,
            mode="sample", url="", attribution=SAMPLE_ATTRIBUTION, notes="Fictional station.",
        ),
    ]
    snapshot = WeatherSnapshot(
        location=SAMPLE_PLACE,
        timezone=tz_name,
        units="imperial",
        mode="sample",
        hourly=hourly,
        daily=daily,
        current=current,
        forecast_status=FeedStatus(
            state="sample", fetched_at=stamp, valid_at=stamp,
            detail=f"Sample fixture data · not live weather · local reference {local_label}",
            url="",
        ),
        observation_status=FeedStatus(
            state="sample", fetched_at=stamp, valid_at=stamp,
            detail="Sample station KCVD (fictional) · not a real observation", url="",
        ),
        provenance=provenance,
        fetched_at=stamp,
    )
    alerts = sample_alert_feed(stamp)
    return WeatherBundle(snapshot=snapshot, alerts=alerts, requested_place_id=SAMPLE_PLACE.id)


def sample_alert_feed(now: datetime | None = None) -> AlertFeed:
    stamp = to_utc(now or utcnow())
    prov = DataProvenance(
        source_id="sample:alerts", source=SAMPLE_SOURCE, product="sample alert state",
        coverage=SAMPLE_PLACE.label, units="text", valid_time=stamp, fetch_time=stamp,
        mode="sample", url="", attribution=SAMPLE_ATTRIBUTION,
        notes="No live alert check is made for the sample city.",
    )
    return AlertFeed(
        state="sample",
        alerts=[],
        fetched_at=stamp,
        valid_at=stamp,
        detail="Sample mode: Cedar Valley is not a real place. Official alerts are not checked here; this is not an all-clear for any real location.",
        url="",
        provenance=prov,
    )
