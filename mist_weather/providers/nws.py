"""National Weather Service provider for MIST.

Live sources (api.weather.gov):
  * /points/{lat},{lon}                    grid, timezone and forecast URLs
  * /gridpoints/{wfo}/{x},{y}/forecast/hourly
  * /gridpoints/{wfo}/{x},{y}/forecast
  * /gridpoints/{wfo}/{x},{y}/stations     candidate observation stations
  * /stations/{id}/observations/latest
  * /alerts/active?point={lat},{lon}

Forecast, observations and alerts fail independently. On a network failure a
cached copy is returned and marked stale; without a cached copy the feed state
is unavailable. The provider never falls back to sample data for a real place.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable

import requests

from ..analysis.alerts import (
    NWS_ALERTS_URL,
    NWS_ALERT_ATTRIBUTION,
    build_alert_feed,
    unavailable_alert_feed,
)
from ..contracts import (
    AlertFeed,
    DailyPeriod,
    DataProvenance,
    FeedStatus,
    HourlyPeriod,
    Observation,
    Place,
    WeatherSnapshot,
)
from ..util import (
    c_to_f,
    derived_feels_like,
    format_age,
    format_local,
    haversine_km,
    iso_utc,
    kmh_to_mph,
    m_to_mi,
    pa_to_inhg,
    parse_speed_mph,
    parse_time,
    to_utc,
    utcnow,
)
from .cache import CacheEntry, MistCache
from .fixtures import sample_alert_feed, sample_weather_bundle
from .open_meteo import OpenMeteoProvider, merge_supplemental

NWS_API = "https://api.weather.gov"
DEFAULT_USER_AGENT = "(mist-weather, local development; contact: local user)"
NWS_ATTRIBUTION = "NOAA National Weather Service (weather.gov). Data are U.S. Government works."

# Freshness budgets in seconds. They are used when reading a cached record and
# are reported in status details. Online requests always try the network first.
TTL = {
    "points": 7 * 24 * 3600,
    "forecast": 30 * 60,
    "obs": 10 * 60,
    "stations": 24 * 3600,
    "alerts": 2 * 60,
    "afd_list": 15 * 60,
    "afd": 30 * 60,
}
MAX_CACHE_PER_KIND = 96
MAX_RETRY_AFTER_SECONDS = 2.0


class FeedError(Exception):
    """A feed request failed or returned data MIST cannot use."""


@dataclass
class WeatherBundle:
    snapshot: WeatherSnapshot
    alerts: AlertFeed
    requested_place_id: str


@dataclass
class _Fetched:
    payload: Any
    entry: CacheEntry
    fresh: bool
    stale: bool
    error: str | None
    url: str


# ---- small parsing helpers ------------------------------------------------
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
    if isinstance(value, dict):
        return _num(value.get("value"))
    return None


def _parse_feed_time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    return parse_time(value)


def _payload_update_time(payload: Any) -> datetime | None:
    if not isinstance(payload, dict):
        return None
    raw = payload.get("updateTime")
    if raw is None:
        props = payload.get("properties")
        if isinstance(props, dict):
            raw = props.get("updateTime")
    return _parse_feed_time(raw)


def _temperature_f(value: Any, unit: Any = "F") -> float | None:
    v = _num(value)
    if v is None:
        return None
    u = str(unit or "F").upper().replace("°", "").replace("WMOUNIT:", "")
    if "DEGC" in u or u in {"C", "CELSIUS"}:
        return c_to_f(v)
    if u in {"K", "KELVIN"} or "DEGK" in u:
        return c_to_f(v - 273.15)
    return v


def _pop_percent(value: Any) -> float | None:
    if isinstance(value, dict):
        value = value.get("value")
    v = _num(value)
    if v is None:
        return None
    return max(0.0, min(100.0, v))


def _dewpoint_f(value: Any) -> float | None:
    if isinstance(value, dict):
        unit = value.get("unitCode", "wmoUnit:degC")
        return _temperature_f(value.get("value"), unit)
    return None


def _wind_from_forecast(raw: Any) -> tuple[float | None, str]:
    """Return (mph, display text) from an NWS forecast wind value."""
    if raw is None:
        return None, ""
    if isinstance(raw, str):
        text = raw.strip()
        return parse_speed_mph(text), text
    if isinstance(raw, dict):
        v = _num(raw.get("value"))
        if v is None:
            return None, ""
        unit = str(raw.get("unitCode", "")).lower()
        if "km" in unit:
            mph = kmh_to_mph(v)
        elif "m_s" in unit or "m/s" in unit:
            mph = v * 2.236936
        elif "kt" in unit or "knot" in unit:
            mph = v * 1.150779
        else:
            mph = v
        return mph, f"{mph:.0f} mph"
    if isinstance(raw, (int, float)):
        return float(raw), f"{raw:g} mph"
    return None, ""


def _obs_temp(props: dict[str, Any], key: str) -> float | None:
    raw = props.get(key)
    if not isinstance(raw, dict):
        return None
    return _temperature_f(raw.get("value"), raw.get("unitCode", "wmoUnit:degC"))


def _obs_speed_mph(props: dict[str, Any], key: str) -> float | None:
    raw = props.get(key)
    if not isinstance(raw, dict):
        return None
    v = _num(raw.get("value"))
    if v is None:
        return None
    unit = str(raw.get("unitCode", "")).lower()
    if "km" in unit:
        return kmh_to_mph(v)
    if "m_s" in unit or "m/s" in unit:
        return v * 2.236936
    if "kt" in unit or "knot" in unit:
        return v * 1.150779
    return v


def _obs_pressure_inhg(props: dict[str, Any]) -> float | None:
    raw = props.get("barometricPressure")
    if not isinstance(raw, dict):
        return None
    v = _num(raw.get("value"))
    if v is None:
        return None
    unit = str(raw.get("unitCode", "")).lower()
    if "pa" in unit and "hpa" not in unit:
        return pa_to_inhg(v)
    if "hpa" in unit or "hectopascal" in unit:
        return v * 0.0295299830714
    return v


def _obs_visibility_mi(props: dict[str, Any]) -> float | None:
    raw = props.get("visibility")
    if not isinstance(raw, dict):
        return None
    v = _num(raw.get("value"))
    if v is None:
        return None
    unit = str(raw.get("unitCode", "")).lower()
    if "km" in unit:
        return v * 0.621371192
    if "mi" in unit:
        return v
    return m_to_mi(v)


def parse_hourly(data: dict[str, Any]) -> list[HourlyPeriod]:
    if not isinstance(data, dict):
        data = {}
    props = data.get("properties")
    periods = props.get("periods") if isinstance(props, dict) else None
    if not isinstance(periods, list):
        raise FeedError("hourly forecast response has no periods list")
    out: list[HourlyPeriod] = []
    for item in periods:
        if not isinstance(item, dict):
            continue
        start = _parse_feed_time(item.get("startTime"))
        if start is None:
            continue
        end = _parse_feed_time(item.get("endTime")) or (start + timedelta(hours=1))
        temp_f = _temperature_f(item.get("temperature"), item.get("temperatureUnit", "F"))
        pop = _pop_percent(item.get("probabilityOfPrecipitation"))
        wind_mph, wind_text = _wind_from_forecast(item.get("windSpeed"))
        gust_mph, _ = _wind_from_forecast(item.get("windGust"))
        dew_f = _dewpoint_f(item.get("dewpoint"))
        humidity = _num((item.get("relativeHumidity") or {}).get("value")) if isinstance(item.get("relativeHumidity"), dict) else None
        feels, basis = derived_feels_like(temp_f, wind_mph, humidity)
        out.append(
            HourlyPeriod(
                start=start,
                end=end,
                temperature_f=temp_f,
                temperature_unit="°F",
                pop_percent=pop,
                wind_speed_mph=wind_mph,
                wind_speed_text=wind_text,
                wind_gust_mph=gust_mph,
                dewpoint_f=dew_f,
                humidity_percent=humidity,
                feels_like_f=feels,
                feels_like_basis=(basis + " (derived)") if basis else "",
                short_forecast=str(item.get("shortForecast") or ""),
                is_daytime=bool(item.get("isDaytime", True)),
                source_id=f"nws-hourly:{iso_utc(start)}",
            )
        )
    return out


def parse_daily(data: dict[str, Any]) -> list[DailyPeriod]:
    if not isinstance(data, dict):
        data = {}
    props = data.get("properties")
    periods = props.get("periods") if isinstance(props, dict) else None
    if not isinstance(periods, list):
        raise FeedError("daily forecast response has no periods list")
    out: list[DailyPeriod] = []
    for item in periods:
        if not isinstance(item, dict):
            continue
        start = _parse_feed_time(item.get("startTime"))
        if start is None:
            continue
        end = _parse_feed_time(item.get("endTime")) or (start + timedelta(hours=12))
        wind_mph, wind_text = _wind_from_forecast(item.get("windSpeed"))
        gust_mph, _ = _wind_from_forecast(item.get("windGust"))
        out.append(
            DailyPeriod(
                name=str(item.get("name") or ""),
                start=start,
                end=end,
                temperature_f=_temperature_f(item.get("temperature"), item.get("temperatureUnit", "F")),
                temperature_unit="°F",
                pop_percent=_pop_percent(item.get("probabilityOfPrecipitation")),
                wind_speed_mph=wind_mph,
                wind_speed_text=wind_text,
                wind_gust_mph=gust_mph,
                short_forecast=str(item.get("shortForecast") or ""),
                detailed_forecast=str(item.get("detailedForecast") or ""),
                is_daytime=bool(item.get("isDaytime", True)),
                source_id=f"nws-daily:{iso_utc(start)}:{'day' if item.get('isDaytime', True) else 'night'}",
            )
        )
    return out


def parse_observation(
    data: dict[str, Any],
    station_id: str,
    station_name: str,
    lat: float | None = None,
    lon: float | None = None,
) -> Observation:
    if not isinstance(data, dict):
        data = {}
    props = data.get("properties")
    if not isinstance(props, dict):
        props = {}
    stamp = _parse_feed_time(props.get("timestamp"))
    if stamp is None:
        raise FeedError(f"station {station_id} observation has no usable timestamp")
    temp_f = _obs_temp(props, "temperature")
    wind_mph = _obs_speed_mph(props, "windSpeed")
    gust_mph = _obs_speed_mph(props, "windGust")
    dew_f = _obs_temp(props, "dewpoint")
    humidity = _num((props.get("relativeHumidity") or {}).get("value")) if isinstance(props.get("relativeHumidity"), dict) else None
    feels_f: float | None = None
    basis = ""
    heat = _obs_temp(props, "heatIndex")
    chill = _obs_temp(props, "windChill")
    if heat is not None:
        feels_f, basis = heat, "Heat index (station reported)"
    elif chill is not None:
        feels_f, basis = chill, "Wind chill (station reported)"
    else:
        derived, derived_basis = derived_feels_like(temp_f, wind_mph, humidity)
        if derived is not None:
            feels_f, basis = derived, derived_basis + " (derived)"
    return Observation(
        station_id=station_id,
        station_name=station_name or station_id,
        timestamp=stamp,
        text_description=str(props.get("textDescription") or ""),
        temperature_f=temp_f,
        wind_speed_mph=wind_mph,
        wind_gust_mph=gust_mph,
        dewpoint_f=dew_f,
        humidity_percent=humidity,
        pressure_inhg=_obs_pressure_inhg(props),
        visibility_mi=_obs_visibility_mi(props),
        feels_like_f=feels_f,
        feels_like_basis=basis,
        lat=lat,
        lon=lon,
        source_id=f"nws-obs:{station_id}:{iso_utc(stamp)}",
    )


# ---- validators ------------------------------------------------------------
def _validate_points(data: Any) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("properties"), dict):
        raise FeedError("NWS points response has no properties")
    if not data["properties"].get("forecastHourly"):
        raise FeedError("NWS points response has no hourly forecast URL")


def _validate_periods(data: Any) -> None:
    props = data.get("properties") if isinstance(data, dict) else None
    if not isinstance(props, dict) or not isinstance(props.get("periods"), list):
        raise FeedError("forecast response has no periods list")
    if len(props["periods"]) == 0:
        raise FeedError("forecast response returned no periods")


def parse_afd_payload(payload: Any, *, office: str = "") -> dict[str, Any]:
    """Normalize an NWS product payload for one Area Forecast Discussion."""
    if not isinstance(payload, dict):
        return {"office": office, "state": "unavailable", "detail": "Invalid AFD payload", "text": ""}
    text = str(payload.get("productText") or "").strip()
    if not text:
        return {"office": office, "state": "unavailable", "detail": "AFD has no product text", "text": ""}
    return {
        "office": str(payload.get("issuingOffice") or office or "").strip().upper(),
        "product_id": str(payload.get("id") or ""),
        "title": str(payload.get("productName") or "Area Forecast Discussion"),
        "issued": str(payload.get("issuanceTime") or payload.get("issueTime") or ""),
        "text": text,
        "url": f"{NWS_API}/products/{payload.get('id')}" if payload.get("id") else "",
        "state": "fresh",
        "detail": "",
        "fetched_at": None,
        "stale": False,
    }


def _validate_alerts(data: Any) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("features"), list):
        raise FeedError("alert response has no features list")


class NWSProvider:
    """Fetch and cache NWS forecasts, observations and official alerts."""

    def __init__(
        self,
        cache: MistCache | None = None,
        *,
        session: Any = None,
        user_agent: str | None = None,
        timeout: float = 8.0,
        offline: bool = False,
        now_fn: Callable[[], datetime] = utcnow,
        max_retries: int = 1,
        retry_delay: float = 0.25,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.cache = cache or MistCache()
        self.session = session or requests.Session()
        self.user_agent = user_agent or os.environ.get("MIST_WEATHER_USER_AGENT") or DEFAULT_USER_AGENT
        self.timeout = float(timeout)
        self.offline = bool(offline)
        self.now_fn = now_fn
        self.max_retries = max(0, int(max_retries))
        self.retry_delay = float(retry_delay)
        self.sleep_fn = sleep_fn

    @property
    def headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.user_agent,
            "Accept": "application/geo+json, application/json",
        }

    # ---- transport -----------------------------------------------------
    @staticmethod
    def _close_response(response: Any) -> None:
        close = getattr(response, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def _request_json(self, url: str, *, params: dict[str, Any] | None = None) -> Any:
        last_error = "request failed"
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            response = None
            try:
                response = self.session.get(url, headers=self.headers, timeout=self.timeout, params=params)
                status = int(getattr(response, "status_code", 200))
                if status in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                    last_error = f"HTTP {status} from {url}"
                    delay = self.retry_delay
                    if status == 429:
                        try:
                            retry_after = float((getattr(response, "headers", {}) or {}).get("Retry-After", ""))
                            delay = max(delay, min(retry_after, MAX_RETRY_AFTER_SECONDS))
                        except (TypeError, ValueError, AttributeError):
                            pass
                    self._close_response(response)
                    response = None
                    self.sleep_fn(delay)
                    continue
                if status >= 400:
                    raise FeedError(f"HTTP {status} from {url}")
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise FeedError(f"invalid JSON from {url}") from exc
                if not isinstance(payload, (dict, list)):
                    raise FeedError(f"unexpected JSON type from {url}")
                return payload
            except FeedError:
                raise
            except (requests.RequestException, TimeoutError, OSError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < attempts - 1:
                    self.sleep_fn(self.retry_delay)
                    continue
                raise FeedError(last_error) from exc
            finally:
                if response is not None:
                    self._close_response(response)
        raise FeedError(last_error)

    def _cached_json(
        self,
        url: str,
        key: str,
        kind: str,
        ttl_seconds: int,
        now: datetime,
        offline: bool,
        *,
        validate: Callable[[Any], None] | None = None,
        params: dict[str, Any] | None = None,
    ) -> _Fetched:
        """Fetch JSON, or return an explicit stale cache copy when allowed."""
        entry = self.cache.get_cache(key)

        def check(payload: Any) -> None:
            if validate is not None:
                validate(payload)

        age = None
        if entry is not None:
            age = max(0.0, (to_utc(now) - to_utc(entry.fetched_at)).total_seconds())

        if offline:
            if entry is None:
                raise FeedError("Offline mode and no cached copy is available")
            check(entry.payload)
            return _Fetched(entry.payload, entry, fresh=False, stale=True, error="Offline mode", url=entry.url or url)

        try:
            payload = self._request_json(url, params=params)
            check(payload)
            self.cache.put_cache(key, kind, payload, fetched_at=to_utc(now), url=url)
            self.cache.prune_cache(kind, keep=MAX_CACHE_PER_KIND)
            fresh_entry = CacheEntry(key=key, kind=kind, fetched_at=to_utc(now), payload=payload, url=url)
            return _Fetched(payload, fresh_entry, fresh=True, stale=False, error=None, url=url)
        except FeedError as exc:
            if entry is None:
                if age is not None:
                    raise FeedError(f"{exc} (cached copy unusable)") from exc
                raise
            try:
                check(entry.payload)
            except FeedError as cached_exc:
                raise FeedError(f"{exc}; cached copy unusable: {cached_exc}") from exc
            return _Fetched(entry.payload, entry, fresh=False, stale=True, error=str(exc), url=entry.url or url)

    # ---- points and stations -------------------------------------------
    def _resolve_points(self, place: Place, now: datetime, offline: bool) -> _Fetched:
        url = f"{NWS_API}/points/{place.lat:.4f},{place.lon:.4f}"
        key = f"nws:points:{place.lat:.4f},{place.lon:.4f}"
        return self._cached_json(url, key, "points", TTL["points"], now, offline, validate=_validate_points)

    def _parse_station_payload(
        self, payload: Any, place: Place
    ) -> list[tuple[float, str, str, float | None, float | None]]:
        payload = payload if isinstance(payload, dict) else {}
        features = payload.get("features") if isinstance(payload.get("features"), list) else []
        candidates: list[tuple[float, str, str, float | None, float | None]] = []
        seen: set[str] = set()
        for feat in features:
            if not isinstance(feat, dict):
                continue
            props = feat.get("properties") or {}
            sid = str(props.get("stationIdentifier") or "").strip()
            if not sid or sid in seen:
                continue
            seen.add(sid)
            name = str(props.get("name") or sid)
            geom = feat.get("geometry") or {}
            coords = geom.get("coordinates") if isinstance(geom, dict) else None
            lat = lon = None
            if isinstance(coords, (list, tuple)) and len(coords) >= 2:
                try:
                    lon, lat = float(coords[0]), float(coords[1])
                except (TypeError, ValueError):
                    lat = lon = None
            dist = haversine_km(place.lat, place.lon, lat, lon) if lat is not None and lon is not None else 99999.0
            candidates.append((dist, sid, name, lat, lon))
        candidates.sort(key=lambda row: (row[0], row[1]))
        return candidates

    def _station_candidates(
        self, points: dict[str, Any], place: Place, now: datetime, offline: bool
    ) -> list[tuple[float, str, str, float | None, float | None]]:
        urls: list[str] = []
        base = str(points.get("forecastGridData") or "")
        if not base:
            hourly = str(points.get("forecastHourly") or "")
            if "/forecast/hourly" in hourly:
                base = hourly.split("/forecast/hourly", 1)[0]
        if base:
            urls.append(base.rstrip("/") + "/stations")
        obs_stations = str(points.get("observationStations") or "")
        if obs_stations and obs_stations not in urls:
            urls.append(obs_stations)
        candidates: list[tuple[float, str, str, float | None, float | None]] = []
        for url in urls:
            try:
                fetched = self._cached_json(url, f"nws:stations:{url}", "stations", TTL["stations"], now, offline)
            except FeedError:
                continue
            candidates.extend(self._parse_station_payload(fetched.payload, place))
            if candidates:
                break
        # Deduplicate by station ID after combining fallback endpoints.
        dedup: dict[str, tuple[float, str, str, float | None, float | None]] = {}
        for row in candidates:
            sid = row[1]
            if sid not in dedup or row[0] < dedup[sid][0]:
                dedup[sid] = row
        ordered = sorted(dedup.values(), key=lambda row: (row[0], row[1]))
        return ordered[:4]

    def _fetch_observation(
        self, place: Place, points: dict[str, Any], now: datetime, offline: bool
    ) -> tuple[Observation, _Fetched]:
        candidates = self._station_candidates(points, place, now, offline)
        if not candidates:
            raise FeedError("no observation stations were returned for this forecast grid")
        errors: list[str] = []
        cached: tuple[Observation, _Fetched] | None = None
        for _dist, sid, name, lat, lon in candidates:
            url = f"{NWS_API}/stations/{sid}/observations/latest"
            key = f"nws:obs:{sid}"
            try:
                fetched = self._cached_json(url, key, "obs", TTL["obs"], now, offline)
                obs = parse_observation(fetched.payload, sid, name, lat, lon)
            except FeedError as exc:
                errors.append(f"{sid}: {exc}")
                continue
            if fetched.stale:
                if cached is None:
                    cached = (obs, fetched)
                continue
            return obs, fetched
        if cached is not None:
            return cached
        raise FeedError("; ".join(errors[-2:]) or "no station returned a usable observation")

    # ---- forecasts -----------------------------------------------------
    def _fetch_forecasts(
        self, place: Place, points: dict[str, Any], now: datetime, offline: bool
    ) -> tuple[list[HourlyPeriod], _Fetched | None, str | None, list[DailyPeriod], _Fetched | None, str | None]:
        hourly_url = str(points.get("forecastHourly") or "")
        daily_url = str(points.get("forecast") or "")
        hourly: list[HourlyPeriod] = []
        daily: list[DailyPeriod] = []
        hourly_got: _Fetched | None = None
        daily_got: _Fetched | None = None
        hourly_err: str | None = None
        daily_err: str | None = None

        if hourly_url:
            try:
                hourly_got = self._cached_json(
                    hourly_url, f"nws:hourly:{hourly_url}", "forecast", TTL["forecast"], now, offline,
                    validate=_validate_periods,
                )
                hourly = parse_hourly(hourly_got.payload)
                if not hourly:
                    raise FeedError("hourly forecast had no parseable periods")
            except FeedError as exc:
                hourly_err = str(exc)
                hourly_got = None
                hourly = []
        else:
            hourly_err = "NWS points response has no hourly forecast URL"

        if daily_url:
            try:
                daily_got = self._cached_json(
                    daily_url, f"nws:daily:{daily_url}", "forecast", TTL["forecast"], now, offline,
                    validate=_validate_periods,
                )
                daily = parse_daily(daily_got.payload)
                if not daily:
                    raise FeedError("daily forecast had no parseable periods")
            except FeedError as exc:
                daily_err = str(exc)
                daily_got = None
                daily = []
        else:
            daily_err = "NWS points response has no daily forecast URL"

        return hourly, hourly_got, hourly_err, daily, daily_got, daily_err

    # ---- alerts --------------------------------------------------------
    def _fetch_alerts(self, place: Place, now: datetime, offline: bool) -> AlertFeed:
        point = f"{place.lat:.4f},{place.lon:.4f}"
        url = f"{NWS_ALERTS_URL}?point={point}"
        key = f"nws:alerts:{point}"
        coverage = f"{place.label} (point {point})"
        try:
            fetched = self._cached_json(
                url, key, "alerts", TTL["alerts"], now, offline, validate=_validate_alerts
            )
            features = fetched.payload.get("features", []) if isinstance(fetched.payload, dict) else []
            feed = build_alert_feed(
                features,
                fetched_at=fetched.entry.fetched_at,
                now=now,
                mode="cached" if fetched.stale else "live",
                cached=fetched.stale,
                url=url,
                coverage=coverage,
                attribution=NWS_ALERT_ATTRIBUTION,
            )
            if fetched.stale and fetched.error:
                age = format_age(fetched.entry.fetched_at, now)
                feed.detail += f" Last refresh failed ({fetched.error}); cached copy is {age}."
                if not feed.detail.startswith("Cached alert feed"):
                    feed.detail = f"Cached alert feed (stale, {age}). " + feed.detail
            return feed
        except FeedError as exc:
            return unavailable_alert_feed(str(exc), fetched_at=now, url=url, coverage=coverage)

    # ---- nearest-WFO Area Forecast Discussion --------------------------
    def _forecast_office(self, place: Place, now: datetime, offline: bool) -> str:
        """Resolve the NWS Weather Forecast Office (CWA) for a place."""
        points = self._resolve_points(place, now, offline).payload
        if isinstance(points, dict):
            for key in ("forecastOffice", "cwa", "gridId"):
                value = str(points.get(key) or "").strip().upper()
                if value:
                    return value
            grid_url = str(points.get("forecastGridData") or points.get("forecastHourly") or "")
            parts = [p for p in grid_url.split("/") if p]
            if "gridpoints" in parts:
                idx = parts.index("gridpoints")
                if idx + 1 < len(parts):
                    return parts[idx + 1].upper()
        raise FeedError("NWS points response has no forecast office")

    def fetch_afd(
        self,
        place: Place,
        *,
        office: str | None = None,
        offline: bool | None = None,
    ) -> dict[str, Any]:
        """Fetch and cache the latest Area Forecast Discussion for the nearest WFO.

        Returns a plain dict with keys office, product_id, title, issued, text,
        url, state (fresh|stale|unavailable), detail, fetched_at. Failures are
        explicit and never fabricate discussion text.
        """
        now = to_utc(self.now_fn())
        off = self.offline if offline is None else bool(offline)
        if place.sample:
            return {"office": "", "product_id": "", "title": "Area Forecast Discussion", "issued": "",
                    "text": "", "url": "", "state": "unavailable", "stale": False,
                    "detail": "Sample place has no NWS forecast office", "fetched_at": None}
        try:
            cwa = (office or self._forecast_office(place, now, off)).strip().upper()
        except FeedError as exc:
            return {"office": "", "product_id": "", "title": "Area Forecast Discussion", "issued": "",
                    "text": "", "url": "", "state": "unavailable", "stale": False,
                    "detail": str(exc), "fetched_at": None}
        list_url = f"{NWS_API}/products/types/AFD/locations/{cwa}"
        list_key = f"nws:afd-list:{cwa}"
        try:
            listed = self._cached_json(list_url, list_key, "afd_list", TTL["afd_list"], now, off,
                                       validate=None)
        except FeedError as exc:
            return {"office": cwa, "product_id": "", "title": "Area Forecast Discussion", "issued": "",
                    "text": "", "url": "", "state": "unavailable", "stale": False,
                    "detail": str(exc), "fetched_at": None}
        graph = []
        if isinstance(listed.payload, dict):
            graph = listed.payload.get("@graph") or listed.payload.get("products") or listed.payload.get("graph") or []
        latest: dict[str, Any] | None = None
        if isinstance(graph, list):
            candidates = [g for g in graph if isinstance(g, dict) and g.get("id")]
            candidates.sort(key=lambda g: str(g.get("issuanceTime") or g.get("issued") or ""), reverse=True)
            latest = candidates[0] if candidates else None
        if latest is None:
            return {"office": cwa, "product_id": "", "title": "Area Forecast Discussion", "issued": "",
                    "text": "", "url": "", "state": "unavailable", "stale": bool(listed.stale),
                    "detail": "No AFD products listed for this office",
                    "fetched_at": listed.entry.fetched_at if listed.entry else None}
        product_id = str(latest.get("id") or "")
        detail_url = f"{NWS_API}/products/{product_id}"
        try:
            detail = self._cached_json(detail_url, f"nws:afd:{product_id}", "afd", TTL["afd"], now, off)
        except FeedError as exc:
            return {"office": cwa, "product_id": product_id, "title": "Area Forecast Discussion",
                    "issued": str(latest.get("issuanceTime") or latest.get("issued") or ""),
                    "text": "", "url": detail_url, "state": "unavailable", "stale": False,
                    "detail": str(exc), "fetched_at": None}
        result = parse_afd_payload(detail.payload, office=cwa)
        if not result.get("issued"):
            result["issued"] = str(latest.get("issuanceTime") or latest.get("issued") or "")
        if detail.stale or listed.stale:
            result["state"] = "stale"
            result["stale"] = True
            result["detail"] = detail.error or listed.error or "cached AFD"
        result["fetched_at"] = detail.entry.fetched_at if detail.entry else None
        if not result.get("url"):
            result["url"] = detail_url
        return result

    # ---- public API ----------------------------------------------------
    def fetch_alerts(self, place: Place, offline: bool | None = None) -> AlertFeed:
        """Fetch only official alerts. Sample places never claim a live check."""
        now = to_utc(self.now_fn())
        if place.sample:
            return sample_alert_feed(now)
        off = self.offline if offline is None else bool(offline)
        return self._fetch_alerts(place, now, off)

    def _open_meteo(self, off: bool) -> OpenMeteoProvider:
        return OpenMeteoProvider(
            self.cache, session=self.session, offline=off, timeout=self.timeout,
            user_agent=self.user_agent, now_fn=self.now_fn,
        )

    def _enrich_with_open_meteo(self, snapshot: WeatherSnapshot, place: Place, off: bool) -> None:
        if place.sample:
            return
        try:
            supplemental = self._open_meteo(off).fetch_supplemental(place, offline=off)
            merge_supplemental(snapshot, supplemental, add_provenance=True)
        except Exception:
            # Enrichment is optional and must never break a working NWS snapshot.
            pass

    def _open_meteo_fallback(self, place: Place, off: bool):
        """Return an Open-Meteo WeatherBundle if it has usable data, else None."""
        try:
            bundle = self._open_meteo(off).fetch_weather(place, offline=off)
        except Exception:
            return None
        snap = bundle.snapshot
        if snap.forecast_status.is_available or snap.current is not None or snap.hourly or snap.daily:
            return bundle
        return None

    def fetch_weather(self, place: Place, offline: bool | None = None) -> WeatherBundle:
        """Fetch a complete bundle for ``place``. Never raises for feed failures."""
        now = to_utc(self.now_fn())
        if place.sample:
            # Sample data is only ever returned for a place explicitly marked sample.
            return sample_weather_bundle(now)

        off = self.offline if offline is None else bool(offline)
        points_url = f"{NWS_API}/points/{place.lat:.4f},{place.lon:.4f}"
        alerts = self._fetch_alerts(place, now, off)

        try:
            pts = self._resolve_points(place, now, off)
        except FeedError as exc:
            fallback = self._open_meteo_fallback(place, off)
            if fallback is not None:
                fb_snap = fallback.snapshot
                fb_snap.forecast_status.detail = (
                    f"NWS grid unavailable: could not resolve the NWS grid ({exc}). "
                    f"Open-Meteo fallback: {fb_snap.forecast_status.detail}"
                ).strip()
                if not fb_snap.observation_status.is_available:
                    fb_snap.observation_status.detail = (
                        f"NWS grid unavailable ({exc}); " + fb_snap.observation_status.detail
                    )
                # Official NWS alerts are still the alert source for US points.
                return WeatherBundle(snapshot=fb_snap, alerts=alerts, requested_place_id=place.id)
            status = FeedStatus(
                state="unavailable", fetched_at=now,
                detail=f"Forecast unavailable: could not resolve the NWS grid ({exc}).",
                url=points_url,
            )
            obs_status = FeedStatus(
                state="unavailable", fetched_at=now,
                detail=f"Observation unavailable: could not resolve the NWS grid ({exc}).",
                url="",
            )
            snapshot = WeatherSnapshot(
                location=place,
                timezone=place.timezone or "UTC",
                units="imperial",
                mode="cached" if off else "live",
                hourly=[], daily=[], current=None,
                forecast_status=status, observation_status=obs_status,
                provenance=[], fetched_at=now,
            )
            return WeatherBundle(snapshot=snapshot, alerts=alerts, requested_place_id=place.id)

        points = pts.payload.get("properties") or {}
        tz_name = str(points.get("timeZone") or place.timezone or "UTC")
        grid_id = str(points.get("gridId") or "")
        grid_x, grid_y = points.get("gridX"), points.get("gridY")
        grid_label = f"grid {grid_id}/{grid_x},{grid_y}" if grid_id else "NWS forecast grid"
        coverage = f"{place.label} · {grid_label}"

        hourly, hourly_got, hourly_err, daily, daily_got, daily_err = self._fetch_forecasts(
            place, points, now, off
        )

        # If NWS has neither hourly nor daily data, try the keyless Open-Meteo fallback.
        if not hourly and not daily:
            fallback = self._open_meteo_fallback(place, off)
            if fallback is not None:
                fb_snap = fallback.snapshot
                fb_snap.forecast_status.detail = (
                    f"NWS forecast unavailable (hourly: {hourly_err}; daily: {daily_err}). "
                    f"Open-Meteo fallback: {fb_snap.forecast_status.detail}"
                ).strip()
                if fb_snap.timezone == "UTC" and place.timezone:
                    fb_snap.timezone = place.timezone
                return WeatherBundle(snapshot=fb_snap, alerts=alerts, requested_place_id=place.id)

        # --- observation ---
        observation: Observation | None = None
        obs_got: _Fetched | None = None
        obs_err: str | None = None
        try:
            observation, obs_got = self._fetch_observation(place, points, now, off)
        except FeedError as exc:
            obs_err = str(exc)

        provenance: list[DataProvenance] = []
        foreground_notes: list[str] = []
        provenance.append(DataProvenance(
            source_id="nws-points",
            source="NOAA National Weather Service",
            product="NWS point metadata (grid, timezone, forecast URLs)",
            coverage=place.label,
            units="text",
            valid_time=now,
            fetch_time=pts.entry.fetched_at,
            mode="cached" if pts.stale else "live",
            url=pts.url or points_url,
            attribution=NWS_ATTRIBUTION,
            notes="Cached copy used because refresh failed: " + (pts.error or "") if pts.stale else "",
        ))

        # --- forecast status + provenance ---
        forecast_stale = any(g is not None and g.stale for g in (hourly_got, daily_got))
        forecast_available = hourly_got is not None or daily_got is not None
        if hourly_got is not None and not hourly_got.stale:
            foreground_notes.append(f"Hourly forecast fresh ({len(hourly)} periods).")
        elif hourly_got is not None:
            foreground_notes.append(
                f"Hourly forecast from cache (stale, {format_age(hourly_got.entry.fetched_at, now)})."
            )
        else:
            foreground_notes.append(f"Hourly forecast unavailable: {hourly_err}.")
        if daily_got is not None and not daily_got.stale:
            foreground_notes.append(f"Daily forecast fresh ({len(daily)} periods).")
        elif daily_got is not None:
            foreground_notes.append(
                f"Daily forecast from cache (stale, {format_age(daily_got.entry.fetched_at, now)})."
            )
        elif daily_err:
            foreground_notes.append(f"Daily forecast unavailable: {daily_err}.")
        if hourly_got is not None and hourly_got.stale and hourly_got.error:
            foreground_notes.append(f"Hourly refresh error: {hourly_got.error}.")
        if daily_got is not None and daily_got.stale and daily_got.error:
            foreground_notes.append(f"Daily refresh error: {daily_got.error}.")

        if not forecast_available:
            forecast_status = FeedStatus(
                state="unavailable", fetched_at=now,
                detail="Forecast unavailable. " + " ".join(foreground_notes),
                url=hourly_url_of(points),
            )
        else:
            forecast_status = FeedStatus(
                state="stale" if forecast_stale else "fresh",
                fetched_at=(hourly_got or daily_got).entry.fetched_at if (hourly_got or daily_got) else now,
                valid_at=hourly[0].start if hourly else (daily[0].start if daily else None),
                detail=" ".join(foreground_notes),
                url=hourly_url_of(points),
            )

        if hourly_got is not None:
            payload_update = hourly_got.payload if isinstance(hourly_got.payload, dict) else {}
            provenance.append(DataProvenance(
                source_id="nws-hourly-forecast",
                source="NOAA National Weather Service",
                product="NWS hourly forecast (graphical forecast)",
                coverage=coverage,
                units="imperial (F, mph, %, inHg, mi)",
                valid_time=hourly[0].start if hourly else hourly_got.entry.fetched_at,
                fetch_time=hourly_got.entry.fetched_at,
                issue_time=_payload_update_time(payload_update),
                mode="cached" if hourly_got.stale else "live",
                url=hourly_got.url,
                attribution=NWS_ATTRIBUTION,
                notes=("Cached stale copy; refresh error: " + (hourly_got.error or "")) if hourly_got.stale else "",
            ))
        if daily_got is not None:
            payload_update = daily_got.payload if isinstance(daily_got.payload, dict) else {}
            provenance.append(DataProvenance(
                source_id="nws-daily-forecast",
                source="NOAA National Weather Service",
                product="NWS multi-day forecast (graphical forecast)",
                coverage=coverage,
                units="imperial (F, mph, %, inHg, mi)",
                valid_time=daily[0].start if daily else daily_got.entry.fetched_at,
                fetch_time=daily_got.entry.fetched_at,
                issue_time=_payload_update_time(payload_update),
                mode="cached" if daily_got.stale else "live",
                url=daily_got.url,
                attribution=NWS_ATTRIBUTION,
                notes=("Cached stale copy; refresh error: " + (daily_got.error or "")) if daily_got.stale else "",
            ))

        # --- observation status + provenance ---
        if observation is not None and obs_got is not None:
            obs_stale = obs_got.stale
            local_obs = format_local(observation.timestamp, tz_name, "%I:%M %p %Z")
            obs_detail = (
                f"{observation.station_id} · {observation.station_name} observation at {local_obs} "
                f"(local time)."
            )
            if obs_stale:
                obs_detail += (
                    f" Cached observation (stale, {format_age(obs_got.entry.fetched_at, now)})."
                )
                if obs_got.error:
                    obs_detail += f" Refresh error: {obs_got.error}."
            observation_status = FeedStatus(
                state="stale" if obs_stale else "fresh",
                fetched_at=obs_got.entry.fetched_at,
                valid_at=observation.timestamp,
                detail=obs_detail,
                url=obs_got.url,
            )
            provenance.append(DataProvenance(
                source_id=observation.source_id,
                source="NOAA National Weather Service",
                product="NWS latest station observation",
                coverage=f"{observation.station_id} · {observation.station_name}",
                units="imperial (F, mph, %, inHg, mi)",
                valid_time=observation.timestamp,
                fetch_time=obs_got.entry.fetched_at,
                mode="cached" if obs_stale else "live",
                url=obs_got.url,
                attribution=NWS_ATTRIBUTION,
                notes=("Cached stale copy; refresh error: " + (obs_got.error or "")) if obs_stale else "",
            ))
        else:
            observation_status = FeedStatus(
                state="unavailable", fetched_at=now,
                detail=f"Observation unavailable: {obs_err or 'no station data'}.",
                url="",
            )

        any_cached = forecast_stale or (obs_got is not None and obs_got.stale) or pts.stale
        any_available = forecast_available or observation is not None
        mode = "cached" if (off or (any_cached and any_available)) else "live"

        snapshot = WeatherSnapshot(
            location=place,
            timezone=tz_name,
            units="imperial",
            mode=mode,
            hourly=hourly,
            daily=daily,
            current=observation,
            forecast_status=forecast_status,
            observation_status=observation_status,
            provenance=provenance,
            fetched_at=now,
        )
        self._enrich_with_open_meteo(snapshot, place, off)
        return WeatherBundle(snapshot=snapshot, alerts=alerts, requested_place_id=place.id)


def hourly_url_of(points: dict[str, Any]) -> str:
    return str(points.get("forecastHourly") or f"{NWS_API}/points")


__all__ = [
    "DEFAULT_USER_AGENT",
    "FeedError",
    "NWSProvider",
    "TTL",
    "WeatherBundle",
    "MAX_RETRY_AFTER_SECONDS",
    "parse_daily",
    "parse_hourly",
    "parse_observation",
]
