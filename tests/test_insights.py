"""Tests for alert history, notification rules, geolocation and watch list."""
from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from mist_weather.analysis.alert_history import (  # noqa: E402
    append_events,
    events_from_changes,
    load_history,
    save_history,
    summarize_history,
)
from mist_weather.analysis.notify_rules import alert_distance_miles, should_notify  # noqa: E402
from mist_weather.contracts import (  # noqa: E402
    AlertFeed,
    DataProvenance,
    OfficialAlert,
    SavedLocation,
    WeatherSnapshot,
)
from mist_weather.providers.cache import MistCache  # noqa: E402
from mist_weather.providers.geolocate import (  # noqa: E402
    GeoLocateError,
    detect_current_location,
)
from mist_weather.util import utcnow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from mist_weather.ui.theme import apply_theme
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    yield app


def _pump(ms: int = 60) -> None:
    end = time.monotonic() + ms / 1000.0
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)


def _alert(aid="a1", event="Tornado Warning", geometry=None, **kw):
    return OfficialAlert(
        id=aid, event=event, severity=kw.pop("severity", "Severe"),
        headline=kw.pop("headline", "Tornado warning"), geometry=geometry, **kw,
    )


def _square(lat=35.0, lon=-97.0, size=0.1):
    return {"type": "Polygon", "coordinates": [[
        [lon, lat], [lon + size, lat], [lon + size, lat + size], [lon, lat + size], [lon, lat],
    ]]}


# ---- alert history --------------------------------------------------------
def test_history_append_summarize_and_persist(tmp_path):
    now = datetime(2026, 6, 18, 20, 0, tzinfo=timezone.utc)
    events = append_events([], [], [(_alert("a1", "Tornado Warning", severity="Severe"), "new")], now=now)
    assert len(events) == 1 and events[0]["lifecycle"] == "new"
    assert events[0]["timestamp"].startswith("2026-06-18T20:00:00")
    # Duplicate within the same minute is ignored.
    events = append_events(events, events, [(_alert("a1", "Tornado Warning", severity="Severe"), "new")], now=now)
    assert len(events) == 1
    later = now + timedelta(minutes=30)
    events = append_events(events, events, [
        (_alert("a1", "Tornado Warning", severity="Severe"), "upgraded"),
        (_alert("a2", "Severe Thunderstorm Watch", severity="Moderate"), "new"),
    ], now=later)
    assert len(events) == 3
    # Cancelled ignored for summary active count.
    events = append_events(events, events, [(_alert("a3", "Flash Flood Warning", severity="Minor"), "cancelled")], now=now + timedelta(hours=1))
    summary = summarize_history(events, now=now + timedelta(hours=1), hours=24)
    assert summary["has_data"] is True
    assert summary["total"] == 4
    assert summary["new"] == 2 and summary["upgraded"] == 1 and summary["cancelled"] == 1
    assert summary["active"] == 2
    assert summary["by_event"]["Tornado Warning"] == 2
    assert summary["by_severity"]["Severe"] == 2
    path = tmp_path / "alert_history.json"
    save_history(path, events)
    loaded = load_history(path)
    assert len(loaded) == 4 and loaded[0]["id"] == "a1"
    # Old entries fall outside the 1-hour window.
    old_summary = summarize_history(events, now=now + timedelta(days=3), hours=24)
    assert old_summary["total"] == 0 and old_summary["has_data"] is True


def test_history_corrupt_and_empty_and_naive_times(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert load_history(bad) == []
    assert load_history(tmp_path / "missing.json") == []
    assert summarize_history([])["has_data"] is False
    events = append_events([], [], [
        {"id": "x", "event": "Heat Advisory", "lifecycle": "new", "timestamp": "2026-06-18T12:00:00",
         "severity": "Minor"},
    ])
    assert events[0]["timestamp"].endswith("Z")
    assert summarize_history(events, now=datetime(2026, 6, 18, 13, 0, tzinfo=timezone.utc))["total"] == 1
    # Convert change pairs helper.
    pairs = events_from_changes([(_alert("z", "Flood Warning"), "updated")],
                                now=datetime(2026, 6, 18, 12, 0, tzinfo=timezone.utc))
    assert pairs[0]["lifecycle"] == "upgraded"


# ---- notification rules ---------------------------------------------------
def test_notify_rules_categories_and_lifecycle():
    alert = _alert("a1", "Tornado Warning", geometry=_square(35.0, -97.0))
    assert should_notify(alert, "new") == (True, "notify")
    assert should_notify(alert, "upgraded")[0] is True
    ok, reason = should_notify(alert, "cancelled")
    assert ok is False and "cancel" in reason
    # Disabled category.
    assert should_notify(alert, "new", warning=False)[0] is False
    watch = _alert("w1", "Tornado Watch")
    assert should_notify(watch, "new", watch=False)[0] is False
    assert should_notify(watch, "new", watch=True)[0] is True
    advisory = _alert("ad1", "Heat Advisory")
    assert should_notify(advisory, "new")[0] is False
    assert should_notify(advisory, "new", advisories=True)[0] is True
    assert should_notify(_alert("s1", "Special Weather Statement"), "new", advisories=True)[0] is True
    assert should_notify(alert, "other")[0] is False


def test_notify_rules_radius_filter():
    alert = _alert("a1", "Tornado Warning", geometry=_square(35.0, -97.0, 0.2))
    assert alert_distance_miles(alert, 35.05, -96.95) is not None
    near, _ = should_notify(alert, "new", radius_miles=25, place_lat=35.05, place_lon=-96.95)
    far, reason = should_notify(alert, "new", radius_miles=25, place_lat=40.0, place_lon=-105.0)
    assert near is True and far is False and "radius" in reason
    # No geometry: radius filter cannot exclude.
    no_geom = _alert("a2", "Tornado Warning")
    assert alert_distance_miles(no_geom, 35.0, -97.0) is None
    assert should_notify(no_geom, "new", radius_miles=25, place_lat=40.0, place_lon=-105.0)[0] is True
    # Point geometry is parsed.
    point = _alert("p1", "Tornado Warning", geometry={"type": "Point", "coordinates": [-97.0, 35.0]})
    assert alert_distance_miles(point, 35.0, -97.0) == pytest.approx(0.0, abs=0.01)


# ---- geolocation ----------------------------------------------------------
class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.urls = []

    def get(self, url, **kwargs):
        self.urls.append((url, kwargs))
        item = self.responses.pop(0) if self.responses else Exception("no response")
        if isinstance(item, Exception):
            raise item
        return item


def test_geolocate_primary_cache_and_disabled(monkeypatch, tmp_path):
    monkeypatch.delenv("MIST_DISABLE_GEOLOCATE", raising=False)
    cache = MistCache(home=tmp_path)
    payload = {
        "success": True, "city": "Dallas", "region": "Georgia", "region_code": "GA",
        "country_code": "US", "latitude": 33.92, "longitude": -84.84, "timezone": "America/New_York",
    }
    session = _FakeSession([_FakeResponse(payload)])
    loc = detect_current_location(session=session, cache=cache, timeout=2.0)
    assert loc.name == "Dallas" and loc.region == "GA" and loc.id == "auto-dallas-ga"
    assert loc.nearest_radars and loc.nearest_radars[0].station_id == "KFFC"
    assert session.urls[0][0] == "https://ipwho.is/"
    assert session.urls[0][1]["timeout"] == 2.0
    # Cached fallback when network fails.
    failing = _FakeSession([OSError("offline"), OSError("offline")])
    cached = detect_current_location(session=failing, cache=cache)
    assert cached.id == loc.id
    # Disabled with cache returns cached, without cache raises.
    monkeypatch.setenv("MIST_DISABLE_GEOLOCATE", "1")
    assert detect_current_location(session=_FakeSession([]), cache=cache).id == loc.id
    with pytest.raises(GeoLocateError):
        detect_current_location(session=_FakeSession([]), cache=None)


def test_geolocate_fallback_and_invalid(monkeypatch):
    monkeypatch.delenv("MIST_DISABLE_GEOLOCATE", raising=False)
    primary_bad = _FakeSession([_FakeResponse({"success": False, "message": "bad"})])
    session = _FakeSession([
        _FakeResponse({"success": False, "message": "bad"}),
        _FakeResponse({"city": "Denver", "region_code": "CO", "country_code": "US",
                       "latitude": 39.74, "longitude": -104.99, "timezone": "America/Denver"}),
    ])
    loc = detect_current_location(session=session)
    assert loc.name == "Denver" and loc.region == "CO"
    assert session.urls[1][0] == "https://ipapi.co/json/"
    assert len(primary_bad.urls) == 0
    missing = _FakeSession([
        _FakeResponse({"success": True, "city": "Nowhere"}),
        _FakeResponse({"error": True, "reason": "bad"}, status=500),
    ])
    with pytest.raises(GeoLocateError):
        detect_current_location(session=missing)


# ---- watch list dialog ----------------------------------------------------
class _FakeProvider:
    def __init__(self, offline=False):
        self.offline = offline

    def fetch_weather(self, place, offline=False):
        now = utcnow()
        snap = WeatherSnapshot(
            location=place, timezone="America/New_York", mode="live",
            current=SimpleNamespace(temperature_f=70.0, text_description="Clear" if place.name == "Dallas" else "Rain"),
            fetched_at=now,
        )
        alerts = AlertFeed(state="active", alerts=[_alert("a1")] if place.name == "Dallas" else [])
        return SimpleNamespace(snapshot=snap, alerts=alerts)


def test_watch_list_dialog_shows_saved_locations_and_refreshes(qapp):
    from mist_weather.ui.watch_list import WatchListDialog

    dallas = SavedLocation("dallas-ga", "Dallas", "GA", 33.92, -84.84, "America/New_York")
    denver = SavedLocation("denver-co", "Denver", "CO", 39.74, -104.99, "America/Denver")
    sample = SavedLocation("sample-x", "Cedar Valley", "CO", 0, 0, is_sample=True)
    state = SimpleNamespace(
        saved_locations=[dallas, denver, sample],
        place=SimpleNamespace(id="dallas-ga"),
        snapshot=None, alerts=None, offline=False,
        provider=_FakeProvider(),
    )
    dlg = WatchListDialog(state)
    try:
        assert dlg.table.rowCount() == 2
        names = [dlg.table.item(r, 0).text() for r in range(2)]
        assert names == ["Dallas, GA", "Denver, CO"]
        dlg.refresh()
        end = time.monotonic() + 3.0
        while time.monotonic() < end and dlg._busy:
            QApplication.processEvents()
            time.sleep(0.01)
        assert dlg._busy is False
        assert dlg.table.item(0, 1).text() == "70°F"
        assert dlg.table.item(0, 2).text() == "Clear"
        assert dlg.table.item(0, 3).text() == "1"
        assert dlg.table.item(1, 1).text() == "70°F"
        assert "Most alerts: Dallas, GA (1)" in dlg.summary_label.text()
    finally:
        dlg.close()


def test_watch_list_empty_and_missing_provider(qapp):
    from mist_weather.ui.watch_list import WatchListDialog

    state = SimpleNamespace(saved_locations=[], place=None, snapshot=None, alerts=None, offline=True)
    dlg = WatchListDialog(state)
    try:
        assert dlg.table.rowCount() == 0
        dlg.refresh()
        assert "No saved locations" in dlg.summary_label.text()
    finally:
        dlg.close()
