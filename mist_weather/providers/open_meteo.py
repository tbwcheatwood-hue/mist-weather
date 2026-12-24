"""Keyless Open-Meteo provider: enrichment (AQI, UV, sun, precip) and forecast fallback."""
from __future__ import annotations

import math
import os
from datetime import datetime, timedelta
from typing import Any, Callable

from ..contracts import (
    AlertFeed,
    DailyPeriod,
    DataProvenance,
    FeedStatus,
    HourlyPeriod,
    Observation,
    Place,
    SupplementalMetrics,
    WeatherSnapshot,
)
from ..util import (
    derived_feels_like,
    format_age,
    get_zone,
    iso_utc,
    parse_time,
    pa_to_inhg,
    to_utc,
    utcnow,
)
from .cache import MistCache

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OPEN_METEO_ATTRIBUTION = "Open-Meteo (open-meteo.com) — free, keyless weather and air-quality API. CC BY 4.0 attribution."
DEFAULT_USER_AGENT = "MIST-weather/0.2 (desktop weather workstation; local user)"

WMO_CODES: dict[int, str] = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle", 53: "Drizzle",
    55: "Dense drizzle", 56: "Light freezing drizzle", 57: "Freezing drizzle",
    61: "Slight rain", 63: "Rain", 65: "Heavy rain", 66: "Light freezing rain",
    67: "Freezing rain", 71: "Slight snow", 73: "Snow", 75: "Heavy snow",
    77: "Snow grains", 80: "Slight rain showers", 81: "Rain showers",
    82: "Violent rain showers", 85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


class OpenMeteoError(Exception):
    """Open-Meteo request or payload failure."""


def weather_code_text(code: Any) -> str:
    try:
        return WMO_CODES.get(int(code), f"Weather code {int(code)}")
    except (TypeError, ValueError):
        return ""


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _first_num(values: Any, index: int = 0) -> float | None:
    if isinstance(values, list) and 0 <= index < len(values):
        return _num(values[index])
    return None


def _localize(ts: Any, tz_name: str) -> datetime | None:
    if not ts:
        return None
    text = str(ts).strip()
    if text.endswith("Z") or "+" in text[10:] or (len(text) > 19 and "-" in text[19:]):
        parsed = parse_time(text)
        if parsed is not None:
            return parsed
    try:
        naive = datetime.fromisoformat(text)
    except ValueError:
        return None
    if naive.tzinfo is not None:
        return to_utc(naive)
    return to_utc(naive.replace(tzinfo=get_zone(tz_name)))


def _headers(user_agent: str | None = None) -> dict[str, str]:
    return {
        "User-Agent": user_agent or os.environ.get("MIST_WEATHER_USER_AGENT") or DEFAULT_USER_AGENT,
        "Accept": "application/json",
    }


def _sum_precip(values: list[Any], start: int, count: int) -> float | None:
    nums = [_num(v) for v in values[start:start + count]]
    nums = [n for n in nums if n is not None]
    return float(sum(nums)) if nums else None


def _today_index(daily: dict[str, Any], now: datetime, tz_name: str) -> int:
    times = daily.get("time")
    if isinstance(times, list) and times:
        local_date = to_utc(now).astimezone(get_zone(tz_name)).date().isoformat()
        for i, day in enumerate(times):
            if str(day) == local_date:
                return i
        # If forecasts use a different day labelling, prefer the second entry
        # when past days are present, otherwise the first.
        if len(times) >= 4:
            return 2
    return 0


class OpenMeteoProvider:
    """Fetch Open-Meteo enrichment and forecast data using the persistent cache."""

    def __init__(
        self,
        cache: MistCache | None = None,
        *,
        session: Any = None,
        offline: bool = False,
        timeout: float = 10.0,
        user_agent: str | None = None,
        now_fn: Callable[[], datetime] = utcnow,
    ):
        self.cache = cache or MistCache()
        self.session = session
        self.offline = bool(offline)
        self.timeout = float(timeout)
        self.user_agent = user_agent or os.environ.get("MIST_WEATHER_USER_AGENT") or DEFAULT_USER_AGENT
        self.now_fn = now_fn

    def _get_json(self, key: str, url: str, params: dict[str, Any], ttl: float, offline: bool):
        now = to_utc(self.now_fn())
        return self.cache.cached_get(
            key, url, ttl=ttl, session=self.session, offline=offline,
            headers=_headers(self.user_agent), allow_stale=True, now=now,
            timeout=self.timeout, params=params,
        )

    # ---- forecast payload parsing -------------------------------------
    def _forecast_payload(self, place: Place, offline: bool):
        key = f"open-meteo:forecast:{place.lat:.3f},{place.lon:.3f}"
        params = {
            "latitude": f"{place.lat:.4f}", "longitude": f"{place.lon:.4f}",
            "current": ",".join([
                "temperature_2m", "relative_humidity_2m", "apparent_temperature",
                "dew_point_2m", "precipitation", "weather_code", "wind_speed_10m",
                "wind_gusts_10m", "wind_direction_10m", "pressure_msl", "visibility",
            ]),
            "hourly": ",".join([
                "temperature_2m", "precipitation_probability", "wind_speed_10m",
                "wind_gusts_10m", "dew_point_2m", "relative_humidity_2m",
                "apparent_temperature", "weather_code", "is_day",
            ]),
            "daily": ",".join([
                "uv_index_max", "sunrise", "sunset", "daylight_duration",
                "precipitation_sum", "temperature_2m_max", "temperature_2m_min",
                "precipitation_probability_max", "wind_speed_10m_max", "wind_gusts_10m_max",
                "weather_code",
            ]),
            "timezone": "auto", "forecast_days": 4, "past_days": 2,
            "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
            "precipitation_unit": "inch",
        }
        return self._get_json(key, FORECAST_URL, params, 900.0, offline)

    def _air_payload(self, place: Place, offline: bool):
        key = f"open-meteo:air:{place.lat:.3f},{place.lon:.3f}"
        params = {
            "latitude": f"{place.lat:.4f}", "longitude": f"{place.lon:.4f}",
            "current": "us_aqi,pm2_5,ozone", "hourly": "us_aqi,pm2_5,ozone",
            "timezone": "auto", "forecast_days": 1, "past_days": 1,
        }
        return self._get_json(key, AIR_QUALITY_URL, params, 1800.0, offline)

    # ---- enrichment ----------------------------------------------------
    def fetch_supplemental(self, place: Place, *, offline: bool | None = None,
                           session: Any = None, cache: MistCache | None = None) -> SupplementalMetrics:
        """Fetch AQI, UV, sunrise/sunset and precipitation totals. Never raises."""
        if place.sample:
            return SupplementalMetrics(source_tag="none", detail="Sample place: no live enrichment.")
        if cache is not None:
            self.cache = cache
        if session is not None:
            self.session = session
        off = self.offline if offline is None else bool(offline)
        now = to_utc(self.now_fn())
        metrics = SupplementalMetrics(source_tag="open-meteo", fetched_at=now)
        details: list[str] = []
        stale_any = False
        fetched_times: list[datetime] = []

        try:
            air = self._air_payload(place, off)
            if air.ok:
                try:
                    apayload = air.json()
                    current = apayload.get("current") if isinstance(apayload, dict) else None
                    hourly = apayload.get("hourly") if isinstance(apayload, dict) else None
                    def pick(name: str, raw_name: str | None = None):
                        raw_name = raw_name or name
                        if isinstance(current, dict) and current.get(name) is not None:
                            return _num(current.get(name))
                        if isinstance(hourly, dict):
                            vals = hourly.get(raw_name)
                            if isinstance(vals, list):
                                for v in reversed(vals):
                                    if v is not None:
                                        return _num(v)
                        return None
                    aqi = pick("us_aqi")
                    if aqi is not None:
                        metrics.us_aqi = int(round(aqi))
                    metrics.pm25 = pick("pm2_5")
                    metrics.ozone = pick("ozone")
                except Exception as exc:  # noqa: BLE001
                    details.append(f"air-quality parse: {exc}")
                if air.fetched_at:
                    fetched_times.append(air.fetched_at)
                stale_any = stale_any or air.stale
                if air.stale and air.error:
                    details.append(f"air quality cached ({air.error})")
            else:
                details.append(f"air quality unavailable: {air.error}")
        except Exception as exc:  # noqa: BLE001
            details.append(f"air quality error: {exc}")

        try:
            fc = self._forecast_payload(place, off)
            if fc.ok:
                try:
                    fpayload = fc.json()
                    tz_name = str(fpayload.get("timezone") or place.timezone or "UTC")
                    daily = fpayload.get("daily") if isinstance(fpayload.get("daily"), dict) else {}
                    idx = _today_index(daily, now, tz_name)
                    uv = _num((daily.get("uv_index_max") or [None])[idx]) if isinstance(daily.get("uv_index_max"), list) else None
                    metrics.uv_index = uv
                    sunrise = daily.get("sunrise") if isinstance(daily.get("sunrise"), list) else []
                    sunset = daily.get("sunset") if isinstance(daily.get("sunset"), list) else []
                    daylight = daily.get("daylight_duration") if isinstance(daily.get("daylight_duration"), list) else []
                    if idx < len(sunrise) and sunrise[idx]:
                        metrics.sunrise = str(sunrise[idx])
                    if idx < len(sunset) and sunset[idx]:
                        metrics.sunset = str(sunset[idx])
                    if idx < len(daylight) and daylight[idx] is not None:
                        try:
                            metrics.daylight_duration = int(float(daylight[idx]))
                        except (TypeError, ValueError):
                            pass
                    precip = daily.get("precipitation_sum") if isinstance(daily.get("precipitation_sum"), list) else []
                    if precip:
                        metrics.precip_24h_in = _sum_precip(precip, idx, 1)
                        metrics.precip_48h_in = _sum_precip(precip, idx, 2)
                    dates = daily.get("time") if isinstance(daily.get("time"), list) else []
                    if idx < len(dates):
                        metrics.valid_date = str(dates[idx])
                except Exception as exc:  # noqa: BLE001
                    details.append(f"forecast parse: {exc}")
                if fc.fetched_at:
                    fetched_times.append(fc.fetched_at)
                stale_any = stale_any or fc.stale
                if fc.stale and fc.error:
                    details.append(f"forecast cached ({fc.error})")
            else:
                details.append(f"forecast unavailable: {fc.error}")
        except Exception as exc:  # noqa: BLE001
            details.append(f"forecast error: {exc}")

        metrics.stale = stale_any or off
        if fetched_times:
            metrics.fetched_at = min(fetched_times)
        metrics.detail = "; ".join(details)
        return metrics

    # ---- forecast fallback / non-US -----------------------------------
    def fetch_weather(self, place: Place, offline: bool | None = None) -> Any:
        """Build a WeatherBundle from Open-Meteo. Alerts are explicitly unavailable."""
        from .nws import WeatherBundle  # lazy import avoids a module cycle

        now = to_utc(self.now_fn())
        off = self.offline if offline is None else bool(offline)
        fc = self._forecast_payload(place, off)
        tz_name = place.timezone or "UTC"
        alerts = AlertFeed(
            state="unavailable", fetched_at=now, valid_at=now,
            detail=(
                "Alert feed unavailable: Open-Meteo does not provide official alerts. "
                "This is not an all-clear; check NOAA/NWS for official warnings."
            ),
            url="https://www.weather.gov/",
        )
        if not fc.ok:
            detail = fc.error or "Open-Meteo forecast unavailable"
            snapshot = WeatherSnapshot(
                location=place, timezone=tz_name, units="imperial",
                mode="cached" if off else "live", hourly=[], daily=[], current=None,
                forecast_status=FeedStatus(
                    state="unavailable", fetched_at=now,
                    detail=f"Forecast unavailable: Open-Meteo fallback failed ({detail}).",
                    url=FORECAST_URL,
                ),
                observation_status=FeedStatus(
                    state="unavailable", fetched_at=now,
                    detail=f"Observation unavailable: Open-Meteo fallback failed ({detail}).",
                    url=FORECAST_URL,
                ),
                provenance=[], fetched_at=now,
            )
            return WeatherBundle(snapshot=snapshot, alerts=alerts, requested_place_id=place.id)

        try:
            payload = fc.json()
            if not isinstance(payload, dict):
                raise OpenMeteoError("response root is not a JSON object")
        except Exception as exc:  # noqa: BLE001
            return WeatherBundle(
                snapshot=WeatherSnapshot(
                    location=place, timezone=tz_name, units="imperial",
                    mode="cached" if off else "live", hourly=[], daily=[], current=None,
                    forecast_status=FeedStatus(state="unavailable", fetched_at=now,
                                               detail=f"Forecast unavailable: Open-Meteo payload could not be parsed ({exc}).",
                                               url=FORECAST_URL),
                    observation_status=FeedStatus(state="unavailable", fetched_at=now,
                                                  detail=f"Observation unavailable: Open-Meteo payload could not be parsed ({exc}).",
                                                  url=FORECAST_URL),
                    provenance=[], fetched_at=now,
                ),
                alerts=alerts, requested_place_id=place.id,
            )

        tz_name = str(payload.get("timezone") or tz_name or "UTC")
        hourly_raw = payload.get("hourly") if isinstance(payload.get("hourly"), dict) else {}
        daily_raw = payload.get("daily") if isinstance(payload.get("daily"), dict) else {}
        current_raw = payload.get("current") if isinstance(payload.get("current"), dict) else {}
        times = hourly_raw.get("time") if isinstance(hourly_raw.get("time"), list) else []
        hourly: list[HourlyPeriod] = []

        def hval(key: str, i: int) -> float | None:
            vals = hourly_raw.get(key)
            if isinstance(vals, list) and i < len(vals):
                return _num(vals[i])
            return None

        for i, t in enumerate(times):
            start = _localize(t, tz_name)
            if start is None:
                continue
            end = start + timedelta(hours=1)
            temp_f = hval("temperature_2m", i)
            wind = hval("wind_speed_10m", i)
            gust = hval("wind_gusts_10m", i)
            humidity = hval("relative_humidity_2m", i)
            dewpoint = hval("dew_point_2m", i)
            apparent = hval("apparent_temperature", i)
            pop_raw = hval("precipitation_probability", i)
            pop = None if pop_raw is None else max(0.0, min(100.0, pop_raw))
            code = hval("weather_code", i)
            feels: float | None = None
            basis = ""
            if apparent is not None:
                feels, basis = apparent, "Apparent temperature (Open-Meteo model)"
            else:
                derived, dbasis = derived_feels_like(temp_f, wind, humidity)
                if derived is not None:
                    feels, basis = derived, dbasis + " (derived)"
            hourly.append(HourlyPeriod(
                start=start, end=end, temperature_f=temp_f, temperature_unit="°F",
                pop_percent=pop, wind_speed_mph=wind,
                wind_speed_text=f"{wind:.0f} mph" if wind is not None else "",
                wind_gust_mph=gust, dewpoint_f=dewpoint, humidity_percent=humidity,
                feels_like_f=feels, feels_like_basis=basis,
                short_forecast=weather_code_text(code),
                is_daytime=bool(hval("is_day", i) != 0.0) if hval("is_day", i) is not None else True,
                source_id=f"open-meteo:hourly:{iso_utc(start)}",
            ))

        daily: list[DailyPeriod] = []
        dtimes = daily_raw.get("time") if isinstance(daily_raw.get("time"), list) else []
        for i, d in enumerate(dtimes):
            def dval(key: str) -> float | None:
                vals = daily_raw.get(key)
                if isinstance(vals, list) and i < len(vals):
                    return _num(vals[i])
                return None
            day_start_naive = None
            try:
                day_start_naive = datetime.fromisoformat(str(d)).replace(tzinfo=get_zone(tz_name))
            except ValueError:
                day_start_naive = None
            if day_start_naive is None:
                continue
            start = to_utc(day_start_naive)
            end = start + timedelta(hours=24)
            high = dval("temperature_2m_max")
            low = dval("temperature_2m_min")
            pop = dval("precipitation_probability_max")
            wind = dval("wind_speed_10m_max")
            gust = dval("wind_gusts_10m_max")
            short = weather_code_text(dval("weather_code"))
            try:
                today_local = now.astimezone(get_zone(tz_name)).date()
                offset = (day_start_naive.date() - today_local).days
                name = "Today" if offset == 0 else ("Tomorrow" if offset == 1 else day_start_naive.strftime("%a"))
            except Exception:
                name = day_start_naive.strftime("%a")
            daily.append(DailyPeriod(
                name=name, start=start, end=end,
                temperature_f=high if high is not None else low, temperature_unit="°F",
                pop_percent=pop, wind_speed_mph=wind,
                wind_speed_text=f"{wind:.0f} mph" if wind is not None else "",
                wind_gust_mph=gust, short_forecast=short,
                detailed_forecast=(f"{short}. High {high:.0f}°F, low {low:.0f}°F."
                                   if high is not None and low is not None else short),
                is_daytime=True, source_id=f"open-meteo:daily:{d}",
            ))

        obs: Observation | None = None
        current_time = _localize(current_raw.get("time"), tz_name) or now
        if current_raw:
            cur_temp = _num(current_raw.get("temperature_2m"))
            cur_wind = _num(current_raw.get("wind_speed_10m"))
            cur_gust = _num(current_raw.get("wind_gusts_10m"))
            cur_hum = _num(current_raw.get("relative_humidity_2m"))
            cur_dew = _num(current_raw.get("dew_point_2m"))
            cur_press = _num(current_raw.get("pressure_msl"))
            cur_vis = _num(current_raw.get("visibility"))
            cur_app = _num(current_raw.get("apparent_temperature"))
            if cur_app is not None:
                feels, basis = cur_app, "Apparent temperature (Open-Meteo model)"
            else:
                feels, basis = derived_feels_like(cur_temp, cur_wind, cur_hum)
                if feels is not None:
                    basis = basis + " (derived)"
            obs = Observation(
                station_id="OPENMETEO", station_name="Open-Meteo (model-based current conditions)",
                timestamp=current_time, text_description=weather_code_text(current_raw.get("weather_code")),
                temperature_f=cur_temp, wind_speed_mph=cur_wind, wind_gust_mph=cur_gust,
                dewpoint_f=cur_dew, humidity_percent=cur_hum,
                pressure_inhg=pa_to_inhg(cur_press * 100.0) if cur_press is not None else None,
                visibility_mi=(cur_vis / 1609.344) if cur_vis is not None else None,
                feels_like_f=feels, feels_like_basis=basis,
                lat=place.lat, lon=place.lon, source_id=f"open-meteo:current:{iso_utc(current_time)}",
            )

        supplemental = self._supplemental_from_forecast(payload, place, now, tz_name, fc.stale or off)
        stale = bool(fc.stale or off)
        fetched_at = fc.fetched_at or now
        mode = "cached" if stale else "live"
        if not hourly and not daily and obs is None:
            forecast_state = FeedStatus(
                state="unavailable", fetched_at=fetched_at,
                detail="Forecast unavailable: Open-Meteo returned no usable periods.",
                url=FORECAST_URL,
            )
        else:
            detail = "Open-Meteo fallback forecast"
            if stale:
                detail += f" (cached, {format_age(fetched_at, now)})"
                if fc.error:
                    detail += f"; refresh error: {fc.error}"
            forecast_state = FeedStatus(
                state="stale" if stale else "fresh", fetched_at=fetched_at,
                valid_at=hourly[0].start if hourly else (daily[0].start if daily else None),
                detail=detail + ".", url=FORECAST_URL,
            )
        obs_state = FeedStatus(
            state=("stale" if stale else "fresh") if obs is not None else "unavailable",
            fetched_at=fetched_at if obs is not None else now,
            valid_at=obs.timestamp if obs is not None else None,
            detail=("Open-Meteo model current conditions" + (" (cached)" if stale else "") + ".")
            if obs is not None else "Observation unavailable: Open-Meteo returned no current conditions.",
            url=FORECAST_URL,
        )
        provenance = [
            DataProvenance(
                source_id="open-meteo-forecast", source="Open-Meteo", product="Open-Meteo forecast fallback",
                coverage=place.label, units="imperial (F, mph, %, inHg, mi)",
                valid_time=hourly[0].start if hourly else now, fetch_time=fetched_at, mode=mode,
                url=FORECAST_URL, attribution=OPEN_METEO_ATTRIBUTION,
                notes=("Cached stale copy; refresh error: " + (fc.error or "")) if fc.stale else "",
            )
        ]
        if obs is not None:
            provenance.append(DataProvenance(
                source_id=obs.source_id, source="Open-Meteo", product="Open-Meteo model current conditions",
                coverage=place.label, units="imperial (F, mph, %, inHg, mi)",
                valid_time=obs.timestamp, fetch_time=fetched_at, mode=mode, url=FORECAST_URL,
                attribution=OPEN_METEO_ATTRIBUTION,
                notes="Model-based current conditions, not a physical station observation.",
            ))
        snapshot = WeatherSnapshot(
            location=place, timezone=tz_name, units="imperial", mode=mode,
            hourly=hourly, daily=daily, current=obs,
            forecast_status=forecast_state, observation_status=obs_state,
            provenance=provenance, fetched_at=now,
            supplemental=supplemental if _usable_supplemental(supplemental) else None,
        )
        return WeatherBundle(snapshot=snapshot, alerts=alerts, requested_place_id=place.id)

    def _supplemental_from_forecast(self, payload: dict[str, Any], place: Place, now: datetime,
                                    tz_name: str, stale: bool) -> SupplementalMetrics:
        metrics = SupplementalMetrics(source_tag="open-meteo", fetched_at=now, stale=stale)
        daily = payload.get("daily") if isinstance(payload.get("daily"), dict) else {}
        idx = _today_index(daily, now, tz_name)
        try:
            uv = daily.get("uv_index_max") if isinstance(daily.get("uv_index_max"), list) else []
            if idx < len(uv):
                metrics.uv_index = _num(uv[idx])
            sunrise = daily.get("sunrise") if isinstance(daily.get("sunrise"), list) else []
            sunset = daily.get("sunset") if isinstance(daily.get("sunset"), list) else []
            daylight = daily.get("daylight_duration") if isinstance(daily.get("daylight_duration"), list) else []
            if idx < len(sunrise) and sunrise[idx]:
                metrics.sunrise = str(sunrise[idx])
            if idx < len(sunset) and sunset[idx]:
                metrics.sunset = str(sunset[idx])
            if idx < len(daylight) and daylight[idx] is not None:
                try:
                    metrics.daylight_duration = int(float(daylight[idx]))
                except (TypeError, ValueError):
                    pass
            precip = daily.get("precipitation_sum") if isinstance(daily.get("precipitation_sum"), list) else []
            if precip:
                metrics.precip_24h_in = _sum_precip(precip, idx, 1)
                metrics.precip_48h_in = _sum_precip(precip, idx, 2)
            dates = daily.get("time") if isinstance(daily.get("time"), list) else []
            if idx < len(dates):
                metrics.valid_date = str(dates[idx])
        except Exception as exc:  # noqa: BLE001
            metrics.detail = f"supplemental parse: {exc}"
        return metrics


def _usable_supplemental(metrics: SupplementalMetrics | None) -> bool:
    if metrics is None:
        return False
    return any(v is not None for v in (
        metrics.us_aqi, metrics.pm25, metrics.ozone, metrics.uv_index,
        metrics.sunrise, metrics.sunset, metrics.daylight_duration,
        metrics.precip_24h_in, metrics.precip_48h_in,
    ))


def merge_supplemental(snapshot: WeatherSnapshot, supplemental: SupplementalMetrics | None, *,
                       add_provenance: bool = True) -> WeatherSnapshot:
    """Attach supplemental metrics and provenance to a WeatherSnapshot."""
    if supplemental is None or not _usable_supplemental(supplemental):
        return snapshot
    snapshot.supplemental = supplemental
    if add_provenance and not any(p.source_id == "open-meteo-supplemental" for p in snapshot.provenance):
        snapshot.provenance.append(DataProvenance(
            source_id="open-meteo-supplemental", source="Open-Meteo",
            product="Open-Meteo enrichment (AQI, PM2.5, ozone, UV, sunrise/sunset, precipitation)",
            coverage=snapshot.location.label, units="US AQI; µg/m³; UV index; ISO time; inches",
            valid_time=snapshot.fetched_at, fetch_time=supplemental.fetched_at,
            mode="cached" if supplemental.stale else "live",
            url=supplemental.source_url, attribution=OPEN_METEO_ATTRIBUTION,
            notes=supplemental.detail or "",
        ))
    return snapshot


__all__ = [
    "AIR_QUALITY_URL",
    "DEFAULT_USER_AGENT",
    "FORECAST_URL",
    "OPEN_METEO_ATTRIBUTION",
    "OpenMeteoError",
    "OpenMeteoProvider",
    "WMO_CODES",
    "merge_supplemental",
    "weather_code_text",
]
