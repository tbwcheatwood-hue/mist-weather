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
    with sqlite3.connect(cache.path) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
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
