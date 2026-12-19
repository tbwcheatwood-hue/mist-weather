"""Provider, cache and sample-fixture tests. No live network access."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import requests

from mist_weather.analysis.dry_window import find_driest_two_hour_window
from mist_weather.contracts import Place
from mist_weather.providers import (
    ALL_PLACES,
    PLACES,
    SAMPLE_PLACE,
    FeedError,
    MistCache,
    NWSProvider,
    add_favorite,
    get_place,
    list_places,
    remove_favorite,
)
from mist_weather.util import c_to_f, iso_utc, parse_time, to_utc

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "mist_weather" / "data" / "fixtures"
NOW = datetime(2026, 12, 19, 5, 30, tzinfo=timezone.utc)
DENVER = get_place("denver-co")
MOORE = get_place("moore-ok")

POINTS_URL = "https://api.weather.gov/points/39.7392,-104.9903"
GRID_BASE = "https://api.weather.gov/gridpoints/BOU/63,62"
HOURLY_URL = f"{GRID_BASE}/forecast/hourly"
DAILY_URL = f"{GRID_BASE}/forecast"
STATIONS_URL = f"{GRID_BASE}/stations"
OBS_URL = "https://api.weather.gov/stations/KDEN/observations/latest"
ALERTS_URL = "https://api.weather.gov/alerts/active?point=39.7392,-104.9903"


class FakeResponse:
    def __init__(self, status_code: int = 200, payload=None, *, bad_json: bool = False):
        self.status_code = status_code
        self._payload = payload
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return self._payload


class FakeSession:
    """URL -> FakeResponse, Exception, list of those, or callable."""

    def __init__(self, responses: dict | None = None):
        self.responses = dict(responses or {})
        self.calls: list[dict] = []

    def get(self, url, *, headers=None, timeout=None, params=None):
        self.calls.append({"url": url, "headers": headers, "timeout": timeout, "params": params})
        if url not in self.responses:
            raise requests.ConnectionError(f"no fake response for {url}")
        value = self.responses[url]
        if callable(value):
            value = value(url)
        if isinstance(value, list):
            value = value.pop(0) if value else requests.ConnectionError(f"fake list exhausted for {url}")
        if isinstance(value, BaseException):
            raise value
        return value


def alerts_active_payload() -> dict:
    data = json.loads((FIXTURES / "alerts_active.json").read_text(encoding="utf-8"))
    # The provider tests run in December; shift the June fixture's times so the
    # alert is current at NOW (the alert lifecycle tests keep the June times).
    props = data["features"][0]["properties"]
    props["sent"] = "2026-12-19T04:45:00+00:00"
    props["effective"] = "2026-12-19T04:45:00+00:00"
    props["onset"] = "2026-12-19T04:45:00+00:00"
    props["expires"] = "2026-12-19T10:00:00+00:00"
    return data


def points_payload() -> dict:
    return {
        "properties": {
            "forecastHourly": HOURLY_URL,
            "forecast": DAILY_URL,
            "forecastGridData": GRID_BASE,
            "timeZone": "America/Denver",
            "gridId": "BOU",
            "gridX": 63,
            "gridY": 62,
        }
    }


def hourly_payload() -> dict:
    return {
        "updateTime": "2026-12-19T04:41:00+00:00",
        "properties": {
            "units": "us",
            "periods": [
                {
                    "startTime": "2026-12-18T21:00:00-07:00",
                    "endTime": "2026-12-18T22:00:00-07:00",
                    "temperature": 45,
                    "temperatureUnit": "F",
                    "probabilityOfPrecipitation": {"unitCode": "wmoUnit:percent", "value": 10},
                    "windSpeed": "8 mph",
                    "windGust": None,
                    "dewpoint": {"unitCode": "wmoUnit:degC", "value": -5},
                    "relativeHumidity": {"unitCode": "wmoUnit:percent", "value": 50},
                    "shortForecast": "Mostly clear",
                    "isDaytime": False,
                },
                {
                    "startTime": "2026-12-18T22:00:00-07:00",
                    "endTime": "2026-12-18T23:00:00-07:00",
                    "temperature": 44,
                    "temperatureUnit": "F",
                    "probabilityOfPrecipitation": {"unitCode": "wmoUnit:percent", "value": None},
                    "windSpeed": "8 to 12 mph",
                    "windGust": "20 mph",
                    "dewpoint": {"unitCode": "wmoUnit:degC", "value": None},
                    "relativeHumidity": {"unitCode": "wmoUnit:percent", "value": 55},
                    "shortForecast": "Slight Chance Snow Showers",
                    "isDaytime": False,
                },
            ],
        },
    }


def daily_payload() -> dict:
    return {
        "updateTime": "2026-12-19T04:31:00+00:00",
        "properties": {
            "periods": [
                {
                    "name": "Today", "startTime": "2026-12-19T06:00:00-07:00",
                    "endTime": "2026-12-19T18:00:00-07:00", "isDaytime": True,
                    "temperature": 52, "temperatureUnit": "F",
                    "probabilityOfPrecipitation": {"unitCode": "wmoUnit:percent", "value": 20},
                    "windSpeed": "6 to 10 mph", "windGust": "18 mph",
                    "shortForecast": "Mostly Sunny", "detailedForecast": "Mostly sunny, with a high near 52.",
                },
                {
                    "name": "Tonight", "startTime": "2026-12-19T18:00:00-07:00",
                    "endTime": "2026-12-20T06:00:00-07:00", "isDaytime": False,
                    "temperature": 28, "temperatureUnit": "F",
                    "probabilityOfPrecipitation": {"unitCode": "wmoUnit:percent", "value": None},
                    "windSpeed": "5 mph", "windGust": None,
                    "shortForecast": "Partly Cloudy", "detailedForecast": "Partly cloudy, with a low around 28.",
                },
            ]
        },
    }


def stations_payload() -> dict:
    return {
        "features": [
            {
                "properties": {"stationIdentifier": "KAPA", "name": "Denver - Centennial Airport"},
                "geometry": {"type": "Point", "coordinates": [-104.848, 39.57]},
            },
            {
                "properties": {"stationIdentifier": "KDEN", "name": "Denver, Denver International Airport"},
                "geometry": {"type": "Point", "coordinates": [-104.752, 39.848]},
            },
        ]
    }


def observation_payload() -> dict:
    return {
        "properties": {
            "textDescription": "Clear and Windy",
            "timestamp": "2026-12-19T05:00:00+00:00",
            "temperature": {"unitCode": "wmoUnit:degC", "value": 9},
            "windSpeed": {"unitCode": "wmoUnit:km_h-1", "value": 37.044},
            "windGust": {"unitCode": "wmoUnit:km_h-1", "value": None},
            "dewpoint": {"unitCode": "wmoUnit:degC", "value": -3},
            "relativeHumidity": {"unitCode": "wmoUnit:percent", "value": 42.756875463816},
            "barometricPressure": {"unitCode": "wmoUnit:Pa", "value": 101300},
            "visibility": {"unitCode": "wmoUnit:m", "value": 16093.4},
            "heatIndex": {"unitCode": "wmoUnit:degC", "value": None},
            "windChill": {"unitCode": "wmoUnit:degC", "value": None},
        }
    }


def full_responses() -> dict:
    return {
        POINTS_URL: FakeResponse(200, points_payload()),
        HOURLY_URL: FakeResponse(200, hourly_payload()),
        DAILY_URL: FakeResponse(200, daily_payload()),
        STATIONS_URL: FakeResponse(200, stations_payload()),
        OBS_URL: FakeResponse(200, observation_payload()),
        ALERTS_URL: FakeResponse(200, alerts_active_payload()),
    }


def make_provider(tmp_path, responses: dict, *, now=NOW, offline=False, max_retries=0, session=None) -> tuple[NWSProvider, FakeSession, MistCache]:
    sess = session or FakeSession(responses)
    cache = MistCache(tmp_path / "mist.db")
    provider = NWSProvider(
        cache, session=sess, now_fn=lambda: now, offline=offline, max_retries=max_retries,
        retry_delay=0.0, sleep_fn=lambda _s: None,
    )
    return provider, sess, cache


# ---- cache, places and favorites -----------------------------------------
def test_cache_roundtrip_settings_and_stats(tmp_path):
    cache = MistCache(tmp_path / "mist.db")
    assert cache.get_cache("missing") is None
    cache.put_cache("k1", "forecast", {"a": [1, 2]}, fetched_at=NOW, url="https://example.test")
    entry = cache.get_cache("k1")
    assert entry is not None and entry.payload == {"a": [1, 2]}
    assert entry.fetched_at == NOW and entry.url == "https://example.test"
    assert cache.get_cache("k1", "other") is None
    cache.put_cache("k2", "alerts", {"features": []})
    stats = cache.cache_stats()
    assert stats["entries"] == 2 and stats["kinds"]["forecast"]["entries"] == 1
    cache.set_setting("units", "imperial")
    assert cache.get_setting("units") == "imperial"
    assert cache.get_setting("absent", "fallback") == "fallback"
    assert cache.all_settings() == {"units": "imperial"}
    cache.delete_cache("k1")
    assert cache.get_cache("k1") is None
    # Confirm the database is a real SQLite file with the documented tables.
    conn = sqlite3.connect(cache.path)
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()
    assert {"cache", "settings", "favorites"} <= tables


def test_cache_prune_keeps_newest(tmp_path):
    cache = MistCache(tmp_path / "mist.db")
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(5):
        cache.put_cache(f"k{i}", "forecast", {"i": i}, fetched_at=base + timedelta(minutes=i))
    assert cache.prune_cache("forecast", keep=2) == 3
    remaining = sorted(cache.get_cache(f"k{i}") is not None for i in range(5))
    assert remaining == [False, False, False, True, True]


def test_places_include_real_cities_and_clearly_marked_sample():
    ids = {p.id for p in PLACES}
    assert {"denver-co", "seattle-wa", "miami-fl", "new-york-ny", "moore-ok"} <= ids
    assert all(not p.sample and p.kind == "city" for p in PLACES)
    assert SAMPLE_PLACE.sample and SAMPLE_PLACE.kind == "sample"
    assert get_place("denver-co") == DENVER
    assert get_place("nope") is None
    assert len(ALL_PLACES) == len(PLACES) + 1


def test_favorites_are_local_and_sample_cannot_be_saved(tmp_path):
    cache = MistCache(tmp_path / "mist.db")
    custom = Place("boulder-co", "Boulder", "CO", 40.015, -105.2705, "America/Denver")
    add_favorite(cache, custom)
    assert [p.id for p in cache.list_favorites()] == ["boulder-co"]
    assert "boulder-co" in {p.id for p in list_places(cache)}
    with pytest.raises(ValueError):
        add_favorite(cache, SAMPLE_PLACE)
    remove_favorite(cache, "boulder-co")
    assert cache.list_favorites() == []


# ---- live parsing and normalization --------------------------------------
def test_live_fetch_full_bundle_normalizes_units_and_keeps_missing_none(tmp_path):
    provider, sess, cache = make_provider(tmp_path, full_responses())
    bundle = provider.fetch_weather(DENVER)

    snap, alerts = bundle.snapshot, bundle.alerts
    assert bundle.requested_place_id == "denver-co"
    assert snap.location == DENVER
    assert snap.timezone == "America/Denver"
    assert snap.mode == "live"
    assert snap.forecast_status.state == "fresh"
    assert snap.observation_status.state == "fresh"
    assert alerts.state == "active" and len(alerts.current_alerts()) == 1

    assert len(snap.hourly) == 2
    first, second = snap.hourly
    assert first.temperature_f == 45.0 and first.pop_percent == 10.0
    assert first.wind_speed_text == "8 mph" and first.wind_gust_mph is None
    assert first.dewpoint_f == pytest.approx(c_to_f(-5))
    assert first.humidity_percent == 50.0
    # No legitimate feels-like range for 45 F / 8 mph? Wind chill applies below 50 F.
    assert first.feels_like_f is not None and first.feels_like_basis.startswith("Wind chill (derived)")
    # Missing POP and dewpoint must stay None, never 0.
    assert second.pop_percent is None
    assert second.dewpoint_f is None
    assert second.wind_speed_mph == 12.0 and second.wind_speed_text == "8 to 12 mph"
    assert second.wind_gust_mph == 20.0
    assert first.start == datetime(2026, 12, 19, 4, 0, tzinfo=timezone.utc)
    assert first.source_id.startswith("nws-hourly:")

    assert len(snap.daily) == 2
    assert snap.daily[0].name == "Today" and snap.daily[0].temperature_f == 52.0
    assert snap.daily[0].pop_percent == 20.0 and snap.daily[0].wind_gust_mph == 18.0
    assert snap.daily[1].pop_percent is None  # missing stays None

    obs = snap.current
    assert obs is not None
    assert obs.station_id == "KDEN" and obs.station_name == "Denver, Denver International Airport"
    assert obs.timestamp == datetime(2026, 12, 19, 5, 0, tzinfo=timezone.utc)
    assert obs.temperature_f == pytest.approx(c_to_f(9))
    assert obs.wind_speed_mph == pytest.approx(37.044 * 0.621371192, abs=0.01)
    assert obs.wind_gust_mph is None  # missing gust is not zero
    assert obs.dewpoint_f == pytest.approx(c_to_f(-3))
    assert obs.humidity_percent == pytest.approx(42.756875463816)
    assert obs.pressure_inhg == pytest.approx(101300 / 3386.389, abs=0.01)
    assert obs.visibility_mi == pytest.approx(10.0, abs=0.01)
    assert obs.feels_like_f is not None and obs.feels_like_basis.startswith("Wind chill (derived)")
    assert "KDEN" in snap.observation_status.detail and "MST" in snap.observation_status.detail

    prov_products = {p.product for p in snap.provenance}
    assert "NWS hourly forecast (graphical forecast)" in prov_products
    assert "NWS multi-day forecast (graphical forecast)" in prov_products
    assert "NWS latest station observation" in prov_products
    hourly_prov = next(p for p in snap.provenance if p.source_id == "nws-hourly-forecast")
    assert hourly_prov.units.startswith("imperial") and hourly_prov.mode == "live"
    assert hourly_prov.issue_time == datetime(2026, 12, 19, 4, 41, tzinfo=timezone.utc)

    # Required identification header and timeout on every call.
    assert sess.calls and all("mist-weather" in c["headers"]["User-Agent"] for c in sess.calls)
    assert all(c["timeout"] == 8.0 for c in sess.calls)
    assert sum(1 for c in sess.calls if c["url"] == POINTS_URL) == 1
    assert any(c["url"] == ALERTS_URL for c in sess.calls)
    # Cache now contains the small JSON feeds, not raw files.
    assert cache.get_cache("nws:alerts:39.7392,-104.9903") is not None


def test_daily_failure_and_observation_failure_do_not_break_hourly_or_alerts(tmp_path):
    responses = full_responses()
    responses[DAILY_URL] = FakeResponse(500, {"error": "boom"})
    responses[OBS_URL] = FakeResponse(503, {"error": "down"})
    provider, _, _ = make_provider(tmp_path, responses)
    bundle = provider.fetch_weather(DENVER)
    snap = bundle.snapshot
    assert snap.forecast_status.is_available
    assert snap.forecast_status.state == "fresh"
    assert "Daily forecast unavailable" in snap.forecast_status.detail
    assert len(snap.hourly) == 2 and snap.daily == []
    assert snap.current is None
    assert snap.observation_status.state == "unavailable"
    assert "Observation unavailable" in snap.observation_status.detail
    assert bundle.alerts.state == "active"  # alerts survive other feed failures


def test_hourly_failure_keeps_daily_and_reports_unavailable_hourly(tmp_path):
    responses = full_responses()
    responses[HOURLY_URL] = FakeResponse(500, {"error": "boom"})
    provider, _, _ = make_provider(tmp_path, responses)
    bundle = provider.fetch_weather(DENVER)
    snap = bundle.snapshot
    assert snap.hourly == []
    assert len(snap.daily) == 2
    assert snap.forecast_status.is_available
    assert "Hourly forecast unavailable" in snap.forecast_status.detail
    assert "Daily forecast fresh" in snap.forecast_status.detail


def test_alert_feed_outage_is_unavailable_not_none(tmp_path):
    responses = full_responses()
    responses[ALERTS_URL] = FakeResponse(503, {"error": "down"})
    provider, _, _ = make_provider(tmp_path, responses)
    bundle = provider.fetch_weather(DENVER)
    assert bundle.alerts.state == "unavailable"
    assert bundle.alerts.current_alerts() == []
    assert "Alert feed unavailable" in bundle.alerts.detail
    assert "not an all-clear" in bundle.alerts.detail
    assert "No active alerts returned" not in bundle.alerts.detail
    # Forecast and observation still work.
    assert bundle.snapshot.forecast_status.state == "fresh"
    assert bundle.snapshot.observation_status.state == "fresh"


def test_empty_alert_feed_is_none_with_as_of_time(tmp_path):
    responses = full_responses()
    responses[ALERTS_URL] = FakeResponse(200, {"type": "FeatureCollection", "features": []})
    provider, _, _ = make_provider(tmp_path, responses)
    feed = provider.fetch_weather(DENVER).alerts
    assert feed.state == "none"
    assert feed.detail.startswith("No active alerts returned for this location as of")
    assert bundle_no_all_clear(feed.detail)


def bundle_no_all_clear(detail: str) -> bool:
    return "unavailable" not in detail.lower() and "not an all-clear" not in detail.lower()


def test_points_failure_still_checks_alerts_and_never_uses_sample(tmp_path):
    responses = full_responses()
    responses[POINTS_URL] = FakeResponse(500, {"error": "boom"})
    provider, _, _ = make_provider(tmp_path, responses)
    bundle = provider.fetch_weather(DENVER)
    snap = bundle.snapshot
    assert snap.location == DENVER and snap.mode == "live"
    assert snap.hourly == [] and snap.daily == [] and snap.current is None
    assert snap.forecast_status.state == "unavailable"
    assert snap.observation_status.state == "unavailable"
    assert "could not resolve the NWS grid" in snap.forecast_status.detail
    assert snap.provenance == []
    assert bundle.alerts.state == "active"  # alerts use lat/lon directly


def test_no_network_no_cache_is_unavailable_not_sample(tmp_path):
    provider, _, _ = make_provider(tmp_path, {})
    bundle = provider.fetch_weather(MOORE)
    snap = bundle.snapshot
    assert snap.location == MOORE and snap.mode == "live"
    assert snap.location.sample is False
    assert snap.forecast_status.state == "unavailable"
    assert snap.observation_status.state == "unavailable"
    assert bundle.alerts.state == "unavailable"
    assert snap.hourly == [] and snap.daily == [] and snap.current is None
    assert snap.forecast_status.fetched_at == NOW


# ---- cache fallback, offline and request behavior ------------------------
def test_stale_cache_fallback_marks_each_feed_independently(tmp_path):
    provider, _, cache = make_provider(tmp_path, full_responses(), now=NOW)
    fresh_bundle = provider.fetch_weather(DENVER)
    assert fresh_bundle.snapshot.mode == "live"

    later = NOW + timedelta(hours=2)
    failing = FakeSession({})  # every URL raises ConnectionError
    stale_provider, fail_sess, _ = make_provider(tmp_path, {}, now=later, session=failing)
    # Empty responses dict is irrelevant because the session raises for every URL.
    stale_provider.session = failing
    bundle = stale_provider.fetch_weather(DENVER)
    snap, alerts = bundle.snapshot, bundle.alerts
    assert snap.mode == "cached"
    assert snap.forecast_status.state == "stale"
    assert "from cache (stale, 2.0 hr ago)" in snap.forecast_status.detail
    assert "Daily forecast from cache" in snap.forecast_status.detail
    assert len(snap.hourly) == 2  # data still available
    assert snap.observation_status.state == "stale"
    assert "Cached observation (stale, 2.0 hr ago)" in snap.observation_status.detail
    assert snap.current is not None and snap.current.station_id == "KDEN"
    assert alerts.state == "active" and len(alerts.current_alerts()) == 1
    assert alerts.provenance.mode == "cached"
    assert alerts.detail.startswith("Cached alert feed (stale, 2.0 hr ago).")
    assert "Last refresh failed" in alerts.detail
    assert all(p.mode in {"cached", "live"} for p in snap.provenance)
    assert all(p.mode == "cached" for p in snap.provenance if p.source_id in {"nws-hourly-forecast", "nws-daily-forecast", "nws-points"} or p.product.startswith("NWS latest"))
    assert snap.location == DENVER
    assert fail_sess.calls  # it did try to refresh


def test_offline_mode_reads_cache_without_any_network_call(tmp_path):
    provider, _, cache = make_provider(tmp_path, full_responses(), now=NOW)
    provider.fetch_weather(DENVER)
    spy = FakeSession({})
    offline_provider = NWSProvider(
        cache, session=spy, now_fn=lambda: NOW + timedelta(minutes=30), offline=True, max_retries=0
    )
    bundle = offline_provider.fetch_weather(DENVER)
    assert spy.calls == []
    snap = bundle.snapshot
    assert snap.mode == "cached"
    assert snap.forecast_status.state == "stale"
    assert snap.observation_status.state == "stale"
    assert bundle.alerts.state in {"active", "none"}
    assert bundle.alerts.detail.startswith("Cached alert feed (stale, 30 min ago).")
    assert len(snap.hourly) == 2 and snap.current is not None
    # Explicit offline argument overrides the provider default.
    spy2 = FakeSession({})
    offline_provider.offline = False
    offline_provider.session = spy2
    offline_provider.fetch_weather(DENVER, offline=True)
    assert spy2.calls == []


def test_offline_without_cache_is_unavailable_everywhere(tmp_path):
    provider, sess, _ = make_provider(tmp_path, {}, offline=True)
    bundle = provider.fetch_weather(DENVER)
    assert sess.calls == []
    snap = bundle.snapshot
    assert snap.mode == "cached"
    assert snap.forecast_status.state == "unavailable"
    assert snap.observation_status.state == "unavailable"
    assert "Offline mode" in snap.forecast_status.detail
    assert bundle.alerts.state == "unavailable"
    assert "not an all-clear" in bundle.alerts.detail
    assert snap.current is None and snap.hourly == []


def test_retry_is_bounded_and_recovers_on_second_attempt(tmp_path):
    responses = full_responses()
    responses[POINTS_URL] = [
        FakeResponse(503, {"error": "try again"}),
        FakeResponse(200, points_payload()),
    ]
    provider, sess, _ = make_provider(tmp_path, responses, max_retries=1)
    bundle = provider.fetch_weather(DENVER)
    assert bundle.snapshot.forecast_status.state == "fresh"
    point_calls = [c for c in sess.calls if c["url"] == POINTS_URL]
    assert len(point_calls) == 2


def test_retry_is_bounded_on_persistent_failure(tmp_path):
    responses = full_responses()
    responses[POINTS_URL] = FakeResponse(503, {"error": "still down"})
    provider, sess, _ = make_provider(tmp_path, responses, max_retries=2)
    bundle = provider.fetch_weather(DENVER)
    assert bundle.snapshot.forecast_status.state == "unavailable"
    point_calls = [c for c in sess.calls if c["url"] == POINTS_URL]
    assert len(point_calls) == 3  # one attempt plus two retries, no more


def test_invalid_json_and_malformed_alert_payload_are_feed_errors(tmp_path):
    responses = full_responses()
    responses[HOURLY_URL] = FakeResponse(200, bad_json=True)
    responses[ALERTS_URL] = FakeResponse(200, {"unexpected": True})
    provider, _, _ = make_provider(tmp_path, responses)
    bundle = provider.fetch_weather(DENVER)
    assert bundle.snapshot.hourly == []
    assert "Hourly forecast unavailable" in bundle.snapshot.forecast_status.detail
    assert bundle.snapshot.daily  # unaffected daily feed
    assert bundle.alerts.state == "unavailable"
    assert "features list" in bundle.alerts.detail


def test_two_places_do_not_share_cache_or_snapshot(tmp_path):
    moore_urls = {
        "https://api.weather.gov/points/35.3395,-97.4867": FakeResponse(200, {
            "properties": {
                "forecastHourly": "https://api.weather.gov/gridpoints/OUN/1,2/forecast/hourly",
                "forecast": "https://api.weather.gov/gridpoints/OUN/1,2/forecast",
                "forecastGridData": "https://api.weather.gov/gridpoints/OUN/1,2",
                "timeZone": "America/Chicago", "gridId": "OUN", "gridX": 1, "gridY": 2,
            }
        }),
        "https://api.weather.gov/gridpoints/OUN/1,2/forecast/hourly": FakeResponse(200, hourly_payload()),
        "https://api.weather.gov/gridpoints/OUN/1,2/forecast": FakeResponse(200, daily_payload()),
        "https://api.weather.gov/gridpoints/OUN/1,2/stations": FakeResponse(200, {"features": []}),
        "https://api.weather.gov/alerts/active?point=35.3395,-97.4867": FakeResponse(200, {"features": []}),
    }
    responses = full_responses()
    responses.update(moore_urls)
    provider, _, cache = make_provider(tmp_path, responses)
    denver_bundle = provider.fetch_weather(DENVER)
    moore_bundle = provider.fetch_weather(MOORE)
    assert denver_bundle.snapshot.location == DENVER
    assert moore_bundle.snapshot.location == MOORE
    assert moore_bundle.snapshot.timezone == "America/Chicago"
    assert moore_bundle.snapshot.observation_status.state == "unavailable"  # no stations for Moore
    assert moore_bundle.alerts.state == "none"
    assert cache.get_cache("nws:points:39.7392,-104.9903") is not None
    assert cache.get_cache("nws:points:35.3395,-97.4867") is not None
    assert denver_bundle.snapshot is not moore_bundle.snapshot


# ---- sample place ---------------------------------------------------------
def test_sample_place_never_uses_network_and_is_explicitly_sample(tmp_path):
    spy = FakeSession({})
    cache = MistCache(tmp_path / "mist.db")
    fixed_now = datetime(2026, 6, 18, 16, 0, tzinfo=timezone.utc)  # 10 AM MDT
    provider = NWSProvider(cache, session=spy, now_fn=lambda: fixed_now, max_retries=0)
    bundle = provider.fetch_weather(SAMPLE_PLACE)
    assert spy.calls == []
    snap = bundle.snapshot
    assert snap.location == SAMPLE_PLACE and snap.location.sample
    assert snap.mode == "sample"
    assert snap.forecast_status.state == "sample"
    assert snap.observation_status.state == "sample"
    assert bundle.alerts.state == "sample"
    assert bundle.alerts.current_alerts() == []
    assert "not a real place" in bundle.alerts.detail.lower()
    assert snap.timezone == "America/Denver"
    assert snap.current is not None and snap.current.station_id == "KCVD"
    assert all("sample" in p.mode for p in snap.provenance)

    by_hour = {}
    for p in snap.hourly:
        local = p.start.astimezone(timezone(timedelta(hours=-6)))  # MDT
        if local.date() == fixed_now.astimezone(timezone(timedelta(hours=-6))).date():
            by_hour[local.hour] = p
    assert set(range(10, 21)) <= set(by_hour)
    assert by_hour[10].pop_percent == 5
    assert by_hour[12].pop_percent == 15 and by_hour[13].pop_percent == 11
    assert by_hour[14].pop_percent == 5 and by_hour[15].pop_percent == 10
    assert by_hour[16].pop_percent is None  # gap is missing, not zero
    assert by_hour[17].pop_percent == 40
    assert by_hour[16].dewpoint_f is None
    # Cache is not polluted by sample data.
    assert cache.cache_stats()["entries"] == 0


def test_sample_place_feeds_dry_window_demo_with_missing_hour(tmp_path):
    fixed_now = datetime(2026, 6, 18, 16, 0, tzinfo=timezone.utc)
    provider, _, _ = make_provider(tmp_path, {}, now=fixed_now)
    snap = provider.fetch_weather(SAMPLE_PLACE).snapshot
    result = find_driest_two_hour_window(
        snap.hourly, snap.location.label, snap.timezone, now=fixed_now,
        source_url="fixture://sample-hourly",
    )
    assert result.status == "best"
    assert result.best is not None
    assert (result.best.start_local.hour, result.best.end_local.hour) == (14, 16)
    assert (result.best.pop_first, result.best.pop_second) == (5.0, 10.0)
    assert result.best.max_pop == 10.0
    assert "lowest forecast rain chance" in result.headline.lower()
    assert "not a guarantee of dry" in result.explanation.lower()
    assert any("missing" in o.reason for o in result.omitted)
    assert "4 PM" in " ".join(o.label for o in result.omitted)
    assert len(result.used_period_keys) == 2


def test_sample_place_after_evening_still_has_next_afternoon_fixture(tmp_path):
    late = datetime(2026, 6, 19, 4, 30, tzinfo=timezone.utc)  # 10:30 PM MDT Jun 18
    provider, _, _ = make_provider(tmp_path, {}, now=late)
    snap = provider.fetch_weather(SAMPLE_PLACE).snapshot
    result = find_driest_two_hour_window(snap.hourly, snap.location.label, snap.timezone, now=late)
    assert result.status == "best" and result.used_next_afternoon
    assert result.afternoon_date is not None and result.afternoon_date.isoformat() == "2026-06-19"
    assert (result.best.start_local.hour, result.best.end_local.hour) == (14, 16)


# ---- parsing details ------------------------------------------------------
def test_parse_time_handles_offsets_and_z():
    assert parse_time("2026-12-19T04:41:00Z") == datetime(2026, 12, 19, 4, 41, tzinfo=timezone.utc)
    assert parse_time("2026-12-18T21:00:00-07:00") == datetime(2026, 12, 19, 4, 0, tzinfo=timezone.utc)
    assert parse_time("not a time") is None
    assert iso_utc(NOW) == "2026-12-19T05:30:00Z"
    assert to_utc(None) is None


def test_feed_error_is_a_plain_exception_type():
    assert issubclass(FeedError, Exception)


# ==========================================================================
# Live daily-driver upgrade tests: config, geocoding, radar table, Open-Meteo,
# persistent HTTP cache and AppState CRUD/mode/lifecycle. All HTTP is mocked.
# ==========================================================================
from mist_weather import config as config_mod  # noqa: E402
from mist_weather.contracts import (  # noqa: E402
    AIEndpointConfig,
    AlertFeed,
    AppConfig,
    AppMode,
    DataProvenance,
    DryWindowPreset,
    OfficialAlert,
    SavedLocation,
    SupplementalMetrics,
)
from mist_weather.providers import fixtures as fixtures_mod  # noqa: E402
from mist_weather.providers import open_meteo as om  # noqa: E402
from mist_weather.providers import places as places_mod  # noqa: E402
from mist_weather.state import AppState  # noqa: E402


class FakeHttpResponse:
    def __init__(self, status_code: int = 200, payload=None, *, content: bytes | None = None,
                 headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        if content is not None:
            self.content = content
        elif payload is not None:
            self.content = json.dumps(payload).encode("utf-8")
        else:
            self.content = b""
        self.text = self.content.decode("utf-8", errors="replace")

    def json(self):
        if self._payload is not None:
            return self._payload
        return json.loads(self.text)


class HttpFakeSession:
    """Map URL -> response, exception, list of responses, or callable."""

    def __init__(self, responses: dict | None = None):
        self.responses = dict(responses or {})
        self.calls: list[dict] = []

    def get(self, url, *, headers=None, timeout=None, params=None):
        self.calls.append({"url": url, "headers": dict(headers or {}), "timeout": timeout, "params": params})
        if url not in self.responses:
            raise requests.ConnectionError(f"no fake response for {url}")
        value = self.responses[url]
        if callable(value):
            value = value(url)
        if isinstance(value, list):
            value = value.pop(0) if value else requests.ConnectionError(f"exhausted for {url}")
        if isinstance(value, BaseException):
            raise value
        return value


# ---- config persistence ---------------------------------------------------
def test_config_path_xdg_and_override(tmp_path, monkeypatch):
    monkeypatch.delenv("MIST_CONFIG_PATH", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert config_mod.default_config_path() == tmp_path / "xdg" / "mist-weather" / "config.json"
    monkeypatch.setenv("MIST_CONFIG_PATH", str(tmp_path / "custom.json"))
    assert config_mod.default_config_path() == tmp_path / "custom.json"


def test_config_roundtrip_atomic_defaults_and_corrupt_backup(tmp_path):
    path = tmp_path / "cfg" / "config.json"
    assert not path.exists()
    cfg = config_mod.load_config(path)
    assert cfg.version == 2 and [loc.id for loc in cfg.saved_locations] == ["denver-co"]
    assert cfg.home_location_id == "denver-co" and cfg.active_location_id == "denver-co"
    assert cfg.saved_locations[0].nearest_radars[0].station_id == "KFTG"
    assert path.exists()

    cfg = AppConfig()
    sea = SavedLocation("seattle-wa", "Seattle", "WA", 47.6062, -122.3321, "America/Los_Angeles",
                        nearest_radars=places_mod.nearest_radar_sites(47.6062, -122.3321, 3), order=0)
    cfg.saved_locations = [sea]
    cfg.home_location_id = "seattle-wa"
    cfg.active_location_id = "seattle-wa"
    cfg.temperature_unit = "C"
    cfg.wind_unit = "km/h"
    cfg.poll_alerts_seconds = 90
    cfg.ai_enabled = True
    cfg.ai_provider = "lm_studio"
    cfg.ai_base_url = "http://192.168.1.50:1234/v1"
    cfg.ai_model = "local-model"
    cfg.minimize_to_tray = True
    cfg.notify_watch = False
    cfg.dry_window_presets = [DryWindowPreset("Custom", 12, 10, 40, 90, 3)]
    cfg.active_dry_window_preset = "Custom"
    cfg.window_geometry = "base64data"
    cfg.window_width = 1800
    saved_path = config_mod.save_config(cfg, path)
    assert saved_path == path
    assert not list(path.parent.glob("*.tmp"))
    raw = json.loads(path.read_text())
    assert raw["version"] == 2 and raw["saved_locations"][0]["id"] == "seattle-wa"

    loaded = config_mod.load_config(path)
    assert [loc.id for loc in loaded.saved_locations] == ["seattle-wa"]
    assert loaded.saved_locations[0].nearest_radars[0].station_id == "KATX"
    assert loaded.temperature_unit == "C" and loaded.wind_unit == "km/h"
    assert loaded.poll_alerts_seconds == 90 and loaded.ai_base_url == "http://192.168.1.50:1234/v1"
    assert loaded.ai_enabled and loaded.minimize_to_tray and not loaded.notify_watch
    assert loaded.dry_window_presets == [DryWindowPreset("Custom", 12, 10, 40, 90, 3)]
    assert loaded.active_dry_window_preset == "Custom"
    assert loaded.window_geometry == "base64data" and loaded.window_width == 1800

    # Corrupt file is backed up, not fatal, and replaced with seeded defaults.
    path.write_text("{broken json", encoding="utf-8")
    recovered = config_mod.load_config(path)
    assert [loc.id for loc in recovered.saved_locations] == ["denver-co"]
    assert (tmp_path / "cfg" / "config.json.corrupt").exists()
    assert json.loads(path.read_text())["version"] == 2

    # Empty saved_locations is a valid unconfigured state and is preserved.
    empty = AppConfig(saved_locations=[], home_location_id="", active_location_id="")
    config_mod.save_config(empty, path)
    loaded_empty = config_mod.load_config(path)
    assert loaded_empty.saved_locations == [] and loaded_empty.active_location_id == ""


def test_config_migrates_v1_locations_and_ignores_bad_fields():
    migrated = config_mod.config_from_dict({
        "version": 1,
        "last_place_id": "seattle-wa",
        "locations": [
            {"id": "seattle-wa", "name": "Seattle", "region": "WA", "lat": 47.6, "lon": -122.3,
             "timezone": "America/Los_Angeles"},
            {"id": "bad", "region": "WA"},
            "junk",
        ],
        "temperature_unit": "C",
        "poll_alerts_seconds": "45",
        "unknown_field": "ignored",
    })
    assert [loc.id for loc in migrated.saved_locations] == ["seattle-wa"]
    assert migrated.active_location_id == "seattle-wa" and migrated.last_place_id == "seattle-wa"
    assert migrated.home_location_id == "seattle-wa"
    assert migrated.temperature_unit == "C" and migrated.poll_alerts_seconds == 45
    assert migrated.saved_locations[0].nearest_radars[0].station_id == "KATX"


# ---- geocoding and NEXRAD site matching -----------------------------------
def test_radar_table_nearest_three_distance_and_bearing():
    assert len(places_mod.RADAR_SITES) >= 140
    denver = places_mod.nearest_radar_sites(39.7392, -104.9903, 3)
    assert len(denver) == 3
    assert denver[0].station_id == "KFTG" and 30 < denver[0].distance_km < 50
    assert 70 < denver[0].bearing_deg < 95  # KFTG is east-northeast of downtown Denver
    assert all(a.distance_km <= b.distance_km for a, b in zip(denver, denver[1:]))
    dallas_ga = places_mod.nearest_radar_sites(33.9243, -84.8408, 3)
    assert dallas_ga[0].station_id == "KFFC"
    moore = places_mod.nearest_radar_sites(35.3395, -97.4867, 3)
    assert moore[0].station_id == "KTLX"
    # Bearing formula: due north 0 deg, due east 90 deg.
    assert places_mod.bearing_deg(0.0, 0.0, 1.0, 0.0) == pytest.approx(0.0, abs=0.5)
    assert places_mod.bearing_deg(0.0, 0.0, 0.0, 1.0) == pytest.approx(90.0, abs=0.5)


def test_geocode_zip_city_state_latlon_and_nominatim_fallback(tmp_path):
    cache = MistCache(tmp_path / "mist.db")
    zip_payload = {"places": [{"place name": "Dallas", "state abbreviation": "GA",
                               "latitude": "33.9237", "longitude": "-84.8408"}]}
    session = HttpFakeSession({places_mod.ZIP_URL.format(zip="30132"): FakeHttpResponse(payload=zip_payload)})
    results = places_mod.search_places("30132", cache=cache, session=session)
    assert len(results) == 1
    loc = results[0]
    assert loc.zip_code == "30132" and loc.region == "GA" and loc.name == "Dallas"
    assert loc.timezone == "America/New_York"
    assert loc.nearest_radars[0].station_id == "KFFC"
    assert any(c["url"].startswith(places_mod.ZIP_URL.format(zip="30132")) for c in session.calls)
    assert session.calls[0]["headers"]["User-Agent"]

    # Cached ZIP does not touch the network again.
    spy = HttpFakeSession({})
    cached = places_mod.search_places("30132", cache=cache, session=spy)
    assert cached[0].id == loc.id and spy.calls == []

    geo_payload = {"results": [
        {"name": "Asheville", "latitude": 35.5951, "longitude": -82.5515,
         "country_code": "US", "admin1": "North Carolina", "timezone": "America/New_York"},
        {"name": "Asheville", "latitude": 41.0, "longitude": -75.0,
         "country_code": "US", "admin1": "Pennsylvania", "timezone": "America/New_York"},
    ]}
    geo_session = HttpFakeSession({places_mod.GEO_URL: FakeHttpResponse(payload=geo_payload)})
    city = places_mod.search_places("Asheville, NC", cache=None, session=geo_session)
    assert len(city) == 1 and city[0].region == "NC" and city[0].name == "Asheville"
    assert geo_session.calls[0]["params"]["name"] == "Asheville"
    assert geo_session.calls[0]["params"]["countryCode"] == "US"

    # Nominatim fallback when Open-Meteo geocoding fails.
    nom_payload = [{"lat": "40.0150", "lon": "-105.2705",
                    "display_name": "Boulder, Colorado, United States",
                    "address": {"city": "Boulder", "state": "Colorado",
                                "ISO3166-2-lvl4": "US-CO", "country_code": "us"}}]
    nom_session = HttpFakeSession({
        places_mod.GEO_URL: requests.ConnectionError("geo down"),
        places_mod.NOMINATIM_URL: FakeHttpResponse(payload=nom_payload),
    })
    boulder = places_mod.search_places("Boulder, CO", cache=None, session=nom_session)
    assert len(boulder) == 1 and boulder[0].name == "Boulder" and boulder[0].region == "CO"
    assert boulder[0].timezone == "America/Denver"
    assert boulder[0].nearest_radars[0].station_id == "KFTG"

    # Literal lat, lon needs no network and returns nearest radars.
    latlon = places_mod.search_places("35.3395, -97.4867", cache=None, session=HttpFakeSession({}))
    assert len(latlon) == 1 and latlon[0].lat == 35.3395 and latlon[0].lon == -97.4867
    assert latlon[0].nearest_radars[0].station_id == "KTLX"
    with pytest.raises(places_mod.GeocodeError):
        places_mod.search_places("999.0, -97.0", cache=None, session=HttpFakeSession({}))
    with pytest.raises(places_mod.GeocodeError):
        places_mod.search_places("Nowhere, ZZ", cache=None,
                                 session=HttpFakeSession({places_mod.GEO_URL: FakeHttpResponse(payload={"results": []}),
                                                          places_mod.NOMINATIM_URL: FakeHttpResponse(payload=[])}))
    assert places_mod.get_place("denver-co") == DENVER


# ---- Open-Meteo enrichment, fallback and merge ----------------------------
def om_forecast_payload() -> dict:
    hours = [f"2026-12-19T{h:02d}:00" for h in range(4)]
    return {
        "timezone": "America/New_York",
        "current": {
            "time": "2026-12-19T00:30", "temperature_2m": 45.0, "relative_humidity_2m": 60.0,
            "apparent_temperature": 40.0, "dew_point_2m": 32.0, "precipitation": 0.0,
            "weather_code": 1, "wind_speed_10m": 8.0, "wind_gusts_10m": 15.0,
            "wind_direction_10m": 270, "pressure_msl": 1015.0, "visibility": 16093.4,
        },
        "hourly": {
            "time": hours,
            "temperature_2m": [45.0, 46.0, 47.0, 48.0],
            "precipitation_probability": [10, 20, None, 40],
            "wind_speed_10m": [8.0, 9.0, 10.0, 11.0],
            "wind_gusts_10m": [15.0, None, 18.0, 20.0],
            "dew_point_2m": [32.0, 33.0, 34.0, 35.0],
            "relative_humidity_2m": [60.0, 58.0, 56.0, 54.0],
            "apparent_temperature": [40.0, 41.0, 42.0, 43.0],
            "weather_code": [1, 2, 3, 61],
            "is_day": [0, 0, 1, 1],
        },
        "daily": {
            "time": ["2026-12-19", "2026-12-20"],
            "uv_index_max": [3.5, 2.0],
            "sunrise": ["2026-12-19T07:15", "2026-12-20T07:16"],
            "sunset": ["2026-12-19T16:40", "2026-12-20T16:41"],
            "daylight_duration": [34200, 34500],
            "precipitation_sum": [0.1, 0.25],
            "temperature_2m_max": [52.0, 55.0],
            "temperature_2m_min": [30.0, 32.0],
            "precipitation_probability_max": [20, 30],
            "wind_speed_10m_max": [10.0, 12.0],
            "wind_gusts_10m_max": [18.0, 20.0],
            "weather_code": [1, 2],
        },
    }


def om_air_payload() -> dict:
    return {
        "current": {"us_aqi": 42, "pm2_5": 8.5, "ozone": 60.0},
        "hourly": {"time": ["2026-12-19T00:00"], "us_aqi": [42], "pm2_5": [8.5], "ozone": [60.0]},
    }


def om_session() -> HttpFakeSession:
    return HttpFakeSession({
        om.FORECAST_URL: FakeHttpResponse(payload=om_forecast_payload(),
                                          headers={"Content-Type": "application/json", "ETag": '"fc1"'}),
        om.AIR_QUALITY_URL: FakeHttpResponse(payload=om_air_payload(),
                                             headers={"Content-Type": "application/json"}),
    })


def test_open_meteo_supplemental_metrics(tmp_path):
    provider = om.OpenMeteoProvider(MistCache(tmp_path / "mist.db"), session=om_session(), now_fn=lambda: NOW)
    metrics = provider.fetch_supplemental(DENVER)
    assert metrics.us_aqi == 42 and metrics.pm25 == 8.5 and metrics.ozone == 60.0
    assert metrics.uv_index == 3.5
    assert metrics.sunrise == "2026-12-19T07:15" and metrics.sunset == "2026-12-19T16:40"
    assert metrics.daylight_duration == 34200
    assert metrics.precip_24h_in == pytest.approx(0.1)
    assert metrics.precip_48h_in == pytest.approx(0.35)
    assert metrics.source_tag == "open-meteo" and not metrics.stale
    assert metrics.valid_date == "2026-12-19"


def test_open_meteo_forecast_fallback_bundle(tmp_path):
    provider = om.OpenMeteoProvider(MistCache(tmp_path / "mist.db"), session=om_session(), now_fn=lambda: NOW)
    bundle = provider.fetch_weather(DENVER)
    snap = bundle.snapshot
    assert snap.mode == "live" and snap.forecast_status.state == "fresh"
    assert snap.timezone == "America/New_York"
    assert len(snap.hourly) == 4
    first = snap.hourly[0]
    assert first.start == datetime(2026, 12, 19, 5, 0, tzinfo=timezone.utc)  # 00:00 EST
    assert first.temperature_f == 45.0 and first.pop_percent == 10.0
    assert first.wind_speed_mph == 8.0 and first.wind_gust_mph == 15.0
    assert snap.hourly[2].pop_percent is None  # missing hourly value stays None
    assert snap.hourly[2].wind_gust_mph == 18.0
    assert snap.hourly[3].short_forecast == "Slight rain"
    assert len(snap.daily) == 2
    assert snap.daily[0].name == "Today" and snap.daily[0].temperature_f == 52.0
    assert snap.daily[0].pop_percent == 20.0 and snap.daily[0].wind_gust_mph == 18.0
    assert snap.daily[1].name == "Tomorrow" and snap.daily[1].temperature_f == 55.0
    assert snap.current is not None
    assert snap.current.station_id == "OPENMETEO" and snap.current.temperature_f == 45.0
    assert snap.current.pressure_inhg == pytest.approx(1015 * 100 / 3386.389, abs=0.01)
    assert snap.current.visibility_mi == pytest.approx(10.0, abs=0.01)
    assert snap.current.feels_like_f == 40.0 and "Apparent temperature" in snap.current.feels_like_basis
    assert snap.supplemental is not None and snap.supplemental.uv_index == 3.5
    assert any(p.source_id == "open-meteo-forecast" for p in snap.provenance)
    assert snap.forecast_status.detail.startswith("Open-Meteo fallback forecast")
    assert bundle.alerts.state == "unavailable"
    assert "not an all-clear" in bundle.alerts.detail


def test_open_meteo_offline_uses_disk_cache_and_marks_stale(tmp_path):
    cache = MistCache(tmp_path / "mist.db")
    first = om.OpenMeteoProvider(cache, session=om_session(), now_fn=lambda: NOW)
    bundle = first.fetch_weather(DENVER)
    assert bundle.snapshot.mode == "live"
    later = NOW + timedelta(hours=2)
    offline = om.OpenMeteoProvider(cache, session=HttpFakeSession({}), offline=True, now_fn=lambda: later)
    stale_bundle = offline.fetch_weather(DENVER)
    assert stale_bundle.snapshot.mode == "cached"
    assert stale_bundle.snapshot.forecast_status.state == "stale"
    assert "cached" in stale_bundle.snapshot.forecast_status.detail.lower()
    assert stale_bundle.snapshot.hourly and stale_bundle.snapshot.supplemental is not None
    assert stale_bundle.snapshot.supplemental.stale is True


def test_open_meteo_failure_is_explicit_and_never_sample(tmp_path):
    provider = om.OpenMeteoProvider(MistCache(tmp_path / "mist.db"), session=HttpFakeSession({}), now_fn=lambda: NOW)
    snap = provider.fetch_weather(MOORE).snapshot
    assert snap.location == MOORE and snap.mode == "live"
    assert snap.forecast_status.state == "unavailable"
    assert snap.hourly == [] and snap.daily == [] and snap.current is None
    assert snap.location.sample is False


def test_merge_supplemental_adds_metrics_and_provenance_once():
    from mist_weather.providers.fixtures import sample_weather_bundle
    snap = sample_weather_bundle(NOW).snapshot
    metrics = SupplementalMetrics(us_aqi=42, uv_index=3.5, fetched_at=NOW)
    om.merge_supplemental(snap, metrics)
    assert snap.supplemental is metrics
    count = sum(1 for p in snap.provenance if p.source_id == "open-meteo-supplemental")
    assert count == 1
    om.merge_supplemental(snap, metrics)
    assert sum(1 for p in snap.provenance if p.source_id == "open-meteo-supplemental") == 1
    # Empty metrics do not attach provenance.
    snap2 = sample_weather_bundle(NOW).snapshot
    om.merge_supplemental(snap2, SupplementalMetrics())
    assert snap2.supplemental is None and all(p.source_id != "open-meteo-supplemental" for p in snap2.provenance)


def test_nws_falls_back_to_open_meteo_when_grid_fails_and_keeps_alerts(tmp_path):
    responses = {
        POINTS_URL: FakeResponse(503, {"error": "grid down"}),
        ALERTS_URL: FakeResponse(200, {"type": "FeatureCollection", "features": []}),
        om.FORECAST_URL: FakeHttpResponse(payload=om_forecast_payload()),
        om.AIR_QUALITY_URL: FakeHttpResponse(payload=om_air_payload()),
    }
    provider, sess, _ = make_provider(tmp_path, responses)
    bundle = provider.fetch_weather(DENVER)
    snap, alerts = bundle.snapshot, bundle.alerts
    assert snap.location == DENVER
    assert snap.mode == "live" and snap.forecast_status.state == "fresh"
    assert "Open-Meteo fallback" in snap.forecast_status.detail
    assert "could not resolve the NWS grid" in snap.forecast_status.detail
    assert len(snap.hourly) == 4 and len(snap.daily) == 2
    assert any(p.source_id == "open-meteo-forecast" for p in snap.provenance)
    # Official NWS alerts still come from NWS, not from Open-Meteo.
    assert alerts.state == "none"
    assert "No active alerts returned" in alerts.detail
    assert all("mist-weather" in c["headers"]["User-Agent"] for c in sess.calls)
    assert all(c["timeout"] == 8.0 for c in sess.calls)


def test_nws_live_snapshot_merges_open_meteo_aqi_uv_and_sun(tmp_path):
    responses = full_responses()
    responses[om.FORECAST_URL] = FakeHttpResponse(payload=om_forecast_payload())
    responses[om.AIR_QUALITY_URL] = FakeHttpResponse(payload=om_air_payload())
    # NWS values keep their own timezone; enrichment dates are still matched by NOW.
    provider, _, _ = make_provider(tmp_path, responses, now=datetime(2026, 12, 19, 12, 30, tzinfo=timezone.utc))
    # Use a payload whose "today" matches 2026-12-19 UTC; shift current accordingly.
    bundle = provider.fetch_weather(DENVER)
    snap = bundle.snapshot
    assert snap.forecast_status.state == "fresh"
    assert snap.supplemental is not None
    assert snap.supplemental.us_aqi == 42 and snap.supplemental.uv_index == 3.5
    assert snap.supplemental.sunrise == "2026-12-19T07:15"
    assert snap.supplemental.precip_24h_in == pytest.approx(0.1)
    assert any(p.source_id == "open-meteo-supplemental" for p in snap.provenance)
    # NWS hourly still intact.
    assert snap.hourly and snap.hourly[0].source_id.startswith("nws-hourly:")


def test_nws_observation_falls_back_to_observation_stations_url(tmp_path):
    points = points_payload()
    points["properties"]["observationStations"] = "https://api.weather.gov/gridpoints/BOU/63,62/stations-alt"
    responses = full_responses()
    responses[POINTS_URL] = FakeResponse(200, points)
    responses[STATIONS_URL] = FakeResponse(200, {"features": []})
    responses["https://api.weather.gov/gridpoints/BOU/63,62/stations-alt"] = FakeResponse(200, stations_payload())
    provider, _, _ = make_provider(tmp_path, responses)
    snap = provider.fetch_weather(DENVER).snapshot
    assert snap.current is not None and snap.current.station_id == "KDEN"
    assert snap.observation_status.state == "fresh"


# ---- persistent disk HTTP cache -------------------------------------------
def test_disk_cache_etag_304_and_stale_offline_roundtrip(tmp_path):
    cache = MistCache(tmp_path / "mist.db")
    assert cache.cache_dir() == tmp_path / "cache"
    url = "https://example.test/data.json"
    sess = HttpFakeSession({url: FakeHttpResponse(payload={"v": 1},
                                                   headers={"ETag": '"abc123"', "Content-Type": "application/json"})})
    first = cache.cached_get("k1", url, ttl=60, session=sess, now=NOW, timeout=5.0)
    assert first.ok and first.status == 200 and not first.from_cache and not first.stale
    assert first.json() == {"v": 1} and first.fetched_at == NOW
    assert "If-None-Match" not in sess.calls[0]["headers"]
    body_files = list((tmp_path / "cache" / "http").glob("*.bin"))
    assert len(body_files) == 1 and body_files[0].read_bytes() == b'{"v": 1}'

    # Second request validates with ETag and receives 304 -> cache refreshed, same body.
    later = NOW + timedelta(minutes=10)
    sess2 = HttpFakeSession({url: FakeHttpResponse(304, content=b"")})
    second = cache.cached_get("k1", url, ttl=60, session=sess2, now=later, timeout=5.0)
    assert second.ok and second.status == 304 and second.from_cache and not second.stale
    assert second.json() == {"v": 1} and second.fetched_at == later
    assert sess2.calls[0]["headers"]["If-None-Match"] == '"abc123"'

    # Offline: no network, cached body returned with explicit stale flag and timestamp.
    offline_sess = HttpFakeSession({})
    offline = cache.cached_get("k1", url, ttl=60, session=offline_sess, offline=True,
                               now=later + timedelta(hours=1))
    assert offline.ok and offline.stale and offline.from_cache and offline.json() == {"v": 1}
    assert offline.fetched_at == later and "Offline" in offline.error
    assert offline_sess.calls == []

    # Network failure falls back to stale cache, or returns no body when stale disallowed.
    fail_sess = HttpFakeSession({url: requests.ConnectionError("network down")})
    failed = cache.cached_get("k1", url, ttl=60, session=fail_sess, now=later + timedelta(minutes=5))
    assert failed.ok and failed.stale and failed.from_cache and failed.fetched_at == later
    assert "network down" in failed.error
    no_stale = cache.cached_get("k1", url, ttl=60, session=fail_sess, allow_stale=False,
                                now=later + timedelta(minutes=5))
    assert no_stale.body is None and not no_stale.ok and no_stale.stale

    # Missing key offline is unavailable, not an empty success.
    missing = cache.cached_get("nope", url, ttl=60, session=offline_sess, offline=True)
    assert missing.body is None and not missing.ok
    # Clear removes both SQLite rows and disk bodies.
    cache.clear_cache()
    assert cache.http_cache_stats()["entries"] == 0
    assert not list((tmp_path / "cache" / "http").glob("*.bin"))
    assert cache.get_cache("k1") is None


# ---- AppState CRUD, mode switching, fixtures and alert lifecycle ----------
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def _sync_state(monkeypatch, tmp_path, **kwargs) -> AppState:
    state = AppState(home=tmp_path, **kwargs)
    started: list = []

    def run_sync(fn, on_done, on_error=None):
        started.append(fn)
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001 - mirrors _Worker.run
            if on_error is not None:
                on_error(str(exc))
            return
        on_done(result)

    state._run = run_sync  # type: ignore[method-assign]
    state._started_sync = started  # type: ignore[attr-defined]
    return state


def test_state_boots_live_with_persisted_real_home_not_fixture(qapp, tmp_path, monkeypatch):
    state = _sync_state(monkeypatch, tmp_path, offline=True)
    assert state.app_mode == AppMode.LIVE
    assert state.place.id == "denver-co" and not state.place.sample
    assert [loc.id for loc in state.saved_locations] == ["denver-co"]
    assert state.radar_sites[0].station_id == "KFTG"
    state.start()
    assert state.snapshot is not None and state.snapshot.mode != "sample"
    assert state.mode_label() != "SAMPLE DATA"
    # The explicit sample place is a REPLAY session and never enters config.
    replay = _sync_state(monkeypatch, tmp_path / "r", offline=True, place_id=SAMPLE_PLACE.id)
    assert replay.app_mode == AppMode.REPLAY and replay.place.sample
    replay.start()
    assert replay.snapshot is not None and replay.snapshot.mode == "sample"
    assert replay.mode_label() == "SAMPLE DATA"
    assert replay.config.active_location_id == "denver-co"
    with pytest.raises(ValueError):
        fixtures_mod.sample_weather_bundle(mode="live")


def test_state_mode_switch_and_location_crud(qapp, tmp_path, monkeypatch):
    state = _sync_state(monkeypatch, tmp_path, offline=True)
    state.start()
    assert state.app_mode == AppMode.LIVE
    state.set_app_mode(AppMode.REPLAY)
    assert state.app_mode == AppMode.REPLAY and state.place.sample
    assert state.snapshot is not None and state.snapshot.mode == "sample"
    assert state.mode_label() == "SAMPLE DATA"
    state.set_app_mode(AppMode.LIVE)
    assert state.app_mode == AppMode.LIVE and state.place.id == "denver-co"
    assert state.snapshot is not None and state.snapshot.mode != "sample"

    seattle = SavedLocation("seattle-wa", "Seattle", "WA", 47.6062, -122.3321, "America/Los_Angeles")
    saved = state.add_saved_location(seattle)
    assert saved.nearest_radars and saved.nearest_radars[0].station_id == "KATX"
    assert [loc.id for loc in state.saved_locations] == ["denver-co", "seattle-wa"]
    on_disk = config_mod.load_config(tmp_path / "config.json")
    assert [loc.id for loc in on_disk.saved_locations] == ["denver-co", "seattle-wa"]

    state.set_home_location("seattle-wa")
    assert state.config.home_location_id == "seattle-wa"
    assert next(loc for loc in state.saved_locations if loc.id == "seattle-wa").is_home
    state.switch_location("seattle-wa")
    assert state.place.id == "seattle-wa" and state.radar_sites[0].station_id == "KATX"
    assert state.config.active_location_id == "seattle-wa"

    moore = SavedLocation("moore-ok", "Moore", "OK", 35.3395, -97.4867, "America/Chicago")
    state.add_saved_location(moore)
    state.pin_location("moore-ok", True)
    state.pin_location("denver-co", False)
    pinned_ids = [loc.id for loc in state.saved_locations if loc.pinned]
    assert "moore-ok" in pinned_ids and "denver-co" not in pinned_ids
    state.reorder_locations(["moore-ok", "seattle-wa", "denver-co"])
    order = [loc.id for loc in state.saved_locations]
    assert order.index("moore-ok") < order.index("seattle-wa") < order.index("denver-co")

    # Removing a non-active location keeps the active place.
    state.switch_location("seattle-wa")
    state.remove_saved_location("denver-co")
    assert state.place.id == "seattle-wa"
    # Removing the active location falls back to a remaining saved location.
    state.remove_saved_location("seattle-wa")
    assert state.place.id in {"moore-ok"} and state.location_configured
    # Removing the last location leaves an explicit unconfigured state (no fixture).
    state.remove_saved_location("moore-ok")
    assert state.saved_locations == []
    assert state.place.id == "unconfigured" and state.location_configured is False
    assert state.snapshot is None and state.mode_label() != "SAMPLE DATA"
    state.start()
    assert state.snapshot is None


def test_state_search_places_async_callback(qapp, tmp_path, monkeypatch):
    state = _sync_state(monkeypatch, tmp_path, offline=True)
    fake_loc = SavedLocation("zip-30132", "Dallas", "GA", 33.9237, -84.8408, "America/New_York",
                             nearest_radars=places_mod.nearest_radar_sites(33.9237, -84.8408, 3), zip_code="30132")
    monkeypatch.setattr("mist_weather.state._geocode_search_places", lambda query, cache=None: [fake_loc])
    got: list = []
    state.search_places("30132", lambda results, err: got.append((results, err)))
    assert len(got) == 1 and got[0][1] == "" and got[0][0][0].zip_code == "30132"
    monkeypatch.setattr("mist_weather.state._geocode_search_places",
                        lambda query, cache=None: (_ for _ in ()).throw(places_mod.GeocodeError("none")))
    state.search_places("bad", lambda results, err: got.append((results, err)))
    assert got[-1][0] == [] and "none" in got[-1][1]


def test_state_ai_config_base_url_persists_without_forcing_enable(qapp, tmp_path, monkeypatch):
    state = _sync_state(monkeypatch, tmp_path, offline=True)
    assert state.ai_enabled is False
    state.set_ai_endpoint(AIEndpointConfig(provider="llama_server", base_url="http://192.168.1.9:8080/v1",
                                           model="llama3", timeout=12.5))
    assert state.ai_enabled is False
    assert state.ai_provider == "llama_server" and state.ai_base_url == "http://192.168.1.9:8080/v1"
    assert state.ai_timeout == 12.5
    state.set_ai_config(True, "lm_studio", "qwen", base_url="http://100.100.1.2:1234/v1")
    assert state.ai_base_url == "http://100.100.1.2:1234/v1"
    again = config_mod.load_config(tmp_path / "config.json")
    assert again.ai_enabled is True and again.ai_provider == "lm_studio"
    assert again.ai_base_url == "http://100.100.1.2:1234/v1" and again.ai_model == "qwen"


def test_state_alert_lifecycle_notifications_only_for_fresh_live(qapp, tmp_path, monkeypatch):
    state = _sync_state(monkeypatch, tmp_path, offline=False)
    state.app_mode = AppMode.LIVE
    events: list = []
    state.alertNotification.connect(lambda alert, kind: events.append((alert.id, kind)))
    live_prov = DataProvenance("nws", "NWS", "alerts", "here", "text", NOW, NOW, mode="live")
    cached_prov = DataProvenance("nws", "NWS", "alerts", "here", "text", NOW, NOW, mode="cached")
    a1 = OfficialAlert(id="a1", event="Severe Thunderstorm Warning", severity="Severe", instruction="Take shelter")
    state._process_alert_lifecycle(state.place, AlertFeed(state="active", alerts=[a1], provenance=live_prov))
    assert events == [("a1", "new")]
    # Same alert on the next poll does not notify again.
    state._process_alert_lifecycle(state.place, AlertFeed(state="active", alerts=[a1], provenance=live_prov))
    assert events == [("a1", "new")]
    # Severity upgrade notifies as upgraded.
    a1_up = OfficialAlert(id="a1", event="Tornado Warning", severity="Extreme", instruction="Take shelter now")
    state._process_alert_lifecycle(state.place, AlertFeed(state="active", alerts=[a1_up], provenance=live_prov))
    assert events[-1] == ("a1", "upgraded")
    # Cancellation notifies with the previous alert.
    state._process_alert_lifecycle(state.place, AlertFeed(state="active", alerts=[], provenance=live_prov))
    assert events[-1] == ("a1", "cancelled")
    count = len(events)
    # Cached/stale, unavailable, replay and sample feeds never notify.
    b1 = OfficialAlert(id="b1", event="Tornado Warning", severity="Extreme")
    state._process_alert_lifecycle(state.place, AlertFeed(state="active", alerts=[b1], provenance=cached_prov))
    state._process_alert_lifecycle(state.place, AlertFeed(state="unavailable", alerts=[b1]))
    state._process_alert_lifecycle(state.place, AlertFeed(state="sample", alerts=[b1]))
    sample_place = state.place  # verify sample place guard explicitly below
    from mist_weather.contracts import Place as _Place
    state._process_alert_lifecycle(_Place("sample-cedar-valley", "Cedar Valley", "CO", 0, 0, sample=True),
                                   AlertFeed(state="active", alerts=[b1], provenance=live_prov))
    assert len(events) == count
    assert sample_place.id == "denver-co"


def test_state_refresh_alerts_and_supplemental_roundtrip(qapp, tmp_path, monkeypatch):
    state = _sync_state(monkeypatch, tmp_path, offline=True)
    fake_feed = AlertFeed(state="unavailable", detail="Alert feed unavailable: test")
    monkeypatch.setattr(state.provider, "fetch_alerts", lambda place, offline=None: fake_feed)
    statuses: list = []
    state.pollingStatus.connect(statuses.append)
    state.refresh_alerts()
    assert state.alerts is fake_feed
    assert any("Alerts refreshed" in s for s in statuses)


# ---- Audit regressions: cache safety, retries, config bools, state races ----
def test_corrupt_cache_database_is_backed_up_and_rebuilt(tmp_path):
    path = tmp_path / "mist.db"
    path.write_bytes(b"this is not a sqlite database")
    cache = MistCache(path)
    cache.put_cache("ok", "test", {"v": 1}, fetched_at=NOW)
    assert cache.get_cache("ok").payload == {"v": 1}
    assert (tmp_path / "mist.db.corrupt").exists()


def test_http_cache_evicts_old_entries_and_keeps_stats_bounded(tmp_path):
    cache = MistCache(tmp_path / "mist.db", max_http_entries=2)
    rows = []
    for i in range(3):
        url = f"https://example.test/{i}"
        sess = HttpFakeSession({url: FakeHttpResponse(payload={"i": i})})
        result = cache.cached_get(f"k{i}", url, ttl=60, session=sess,
                                  now=NOW + timedelta(minutes=i), timeout=5.0)
        assert result.ok
        rows.append(url)
    stats = cache.http_cache_stats()
    assert stats["entries"] == 2
    assert cache._http_row("k0") is None
    assert cache._http_row("k1") is not None and cache._http_row("k2") is not None
    body_files = list((tmp_path / "cache" / "http").glob("*.bin"))
    assert len(body_files) == 2


def test_geocoding_retries_transient_503_then_succeeds(monkeypatch):
    payload = {"results": [{
        "name": "Dallas", "latitude": 33.9163, "longitude": -84.8278,
        "country_code": "US", "admin1": "Georgia", "timezone": "America/New_York",
    }]}
    sess = HttpFakeSession({places_mod.GEO_URL: [
        FakeHttpResponse(503, {"error": "busy"}),
        FakeHttpResponse(200, payload),
    ]})
    sleeps: list[float] = []
    locs = places_mod.search_places("Dallas, GA", cache=None, session=sess,
                                    use_cache=False, limit=2)
    assert len(locs) == 1 and locs[0].region == "GA"
    geo_calls = [c for c in sess.calls if c["url"] == places_mod.GEO_URL]
    assert len(geo_calls) == 2
    assert all(c["timeout"] == 8.0 for c in geo_calls)
    # Direct helper uses an injected sleeper and stays bounded on persistent 429.
    class _AlwaysBusy:
        calls = 0
        def get(self, url, **kwargs):
            type(self).calls += 1
            return FakeHttpResponse(429, headers={"Retry-After": "1"})
    with pytest.raises(places_mod.GeocodeError):
        places_mod._session_get_json(_AlwaysBusy(), "https://example.test",
                                     max_retries=1, retry_delay=0.01, sleep_fn=sleeps.append)
    assert _AlwaysBusy.calls == 2 and len(sleeps) == 1


def test_config_string_booleans_do_not_flip_truthiness():
    cfg = config_mod.config_from_dict({
        "saved_locations": [],
        "offline": "false", "notify_watch": "no", "notify_advisories": "1",
    })
    assert cfg.offline is False and cfg.notify_watch is False and cfg.notify_advisories is True


def test_sample_place_never_loads_in_live_mode(qapp, tmp_path, monkeypatch):
    state = _sync_state(monkeypatch, tmp_path, offline=True, mode="live",
                        place_id=SAMPLE_PLACE.id)
    assert state.place.sample is True
    assert state.app_mode == AppMode.REPLAY
    state.app_mode = AppMode.LIVE
    state.load_place(SAMPLE_PLACE)
    assert state.app_mode == AppMode.REPLAY
    assert state.mode_label() in {"SAMPLE DATA", "LOADING", "REPLAY MODE"}


def test_old_location_radar_results_are_discarded_after_switch(qapp, tmp_path, monkeypatch):
    state = _sync_state(monkeypatch, tmp_path, offline=False)
    pending: list = []
    state._run = lambda fn, on_done, on_error=None: pending.append((fn, on_done, on_error))
    monkeypatch.setattr("mist_weather.radar.live_tiles.fetch_live_radar_frames",
                        lambda cache=None, **kw: [{"frame": "old"}])
    monkeypatch.setattr("mist_weather.radar.live_nexrad.fetch_live_volume",
                        lambda site, cache_dir=None, **kw: {"old": "volume"})
    state.refresh_radar()
    radar_callbacks = [(done, err) for _fn, done, err in pending]
    pending.clear()
    state.load_place(MOORE)
    for done, err in radar_callbacks:
        done([{"frame": "stale"}])
        if err:
            err("stale error")
    assert state.live_radar_frames == []
    assert state.live_volume is None
    assert state.live_radar_status == "Not fetched"
    assert state.live_volume_status == "Not fetched"


def test_cancel_ai_suppresses_late_stream_chunks(qapp, tmp_path, monkeypatch):
    state = _sync_state(monkeypatch, tmp_path, offline=True)
    chunks: list = []
    state.aiStreamChunk.connect(chunks.append)
    captured: dict = {}

    class _FakeDesk:
        def cancel(self):
            captured["cancelled"] = True

        def answer_stream(self, request):
            captured["callback"] = request.stream_callback
            return object()

    monkeypatch.setattr("mist_weather.state.WeatherDesk", _FakeDesk)
    pending: list = []
    state._run = lambda fn, on_done, on_error=None: pending.append((fn, on_done, on_error))
    state.ask("What is the weather?")
    fn, _done, _err = pending[0]
    fn()
    callback = captured["callback"]
    callback("before")
    assert chunks == ["before"]
    state.cancel_ai()
    callback("late")
    assert chunks == ["before"]
    assert captured.get("cancelled") is True
