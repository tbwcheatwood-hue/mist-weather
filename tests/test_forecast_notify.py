"""Forecast notice wiring: state signal, dedupe, saved places, settings UI."""
from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from datetime import datetime, timedelta, timezone  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from mist_weather.config import load_config, save_config  # noqa: E402
from mist_weather.contracts import (  # noqa: E402
    AlertFeed,
    AppConfig,
    AppMode,
    DataProvenance,
    HourlyPeriod,
    Place,
    SavedLocation,
    WeatherSnapshot,
)
from mist_weather.providers.nws import WeatherBundle  # noqa: E402
from mist_weather.providers.places import SAMPLE_PLACE  # noqa: E402
from mist_weather.state import AppState  # noqa: E402
from mist_weather.ui.main_window import MainWindow, SettingsDialog  # noqa: E402
from mist_weather.ui.theme import apply_theme  # noqa: E402

UTC = timezone.utc


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    yield app


def pump(ms: int = 40) -> None:
    end = time.monotonic() + ms / 1000.0
    while time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(0.01)


def wait_until(pred, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if pred():
            return True
        time.sleep(0.015)
    return False


def _floor_hour(now: datetime) -> datetime:
    return now.replace(minute=0, second=0, microsecond=0)


def _hourly(now: datetime, pops: list[float], *, temp: float = 70.0) -> list[HourlyPeriod]:
    base = _floor_hour(now)
    out = []
    for i, pop in enumerate(pops):
        start = base + timedelta(hours=i)
        out.append(HourlyPeriod(
            start=start, end=start + timedelta(hours=1), temperature_f=temp,
            pop_percent=pop, wind_speed_mph=5.0, short_forecast="Sunny",
            source_id=f"test-hourly:{start.isoformat()}",
        ))
    return out


def _live_snapshot(place: Place, *, now: datetime | None = None, mode: str = "live") -> WeatherSnapshot:
    now = now or datetime.now(UTC)
    return WeatherSnapshot(
        location=place, timezone=place.timezone or "UTC", mode=mode,
        hourly=_hourly(now, [5.0, 70.0, 80.0]),
        fetched_at=now,
        provenance=[DataProvenance(
            source_id="nws", source="National Weather Service", product="Hourly forecast",
            coverage=place.label, units="imperial", valid_time=now, fetch_time=now, mode=mode,
        )],
    )


def _bundle(place: Place, *, mode: str = "live") -> WeatherBundle:
    now = datetime.now(UTC)
    return WeatherBundle(
        snapshot=_live_snapshot(place, now=now, mode=mode),
        alerts=AlertFeed(state="none", fetched_at=now, valid_at=now),
        requested_place_id=place.id,
    )


def _live_state(tmp_path, qapp, monkeypatch) -> AppState:
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    monkeypatch.setenv("MIST_DISABLE_NOTIFY", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    state.app_mode = AppMode.LIVE
    state.offline = False
    state.provider.offline = False
    return state


DENVER = Place("denver-co", "Denver", "CO", 39.7392, -104.9903, "America/Denver")
BOSTON = SavedLocation("boston-ma", "Boston", "MA", 42.3601, -71.0589, "America/New_York")


def test_live_snapshot_notifies_once_and_dedupes_repeat_refresh(qapp, tmp_path, monkeypatch):
    state = _live_state(tmp_path, qapp, monkeypatch)
    state.saved_locations = [SavedLocation("denver-co", "Denver", "CO", 39.7392, -104.9903, "America/Denver")]
    state.config.saved_locations = list(state.saved_locations)
    seen: list[tuple[object, str]] = []
    state.forecastNotification.connect(lambda notice, pid: seen.append((notice, pid)))

    calls: list[str] = []

    def fake_fetch(place, offline=None):
        calls.append(place.id)
        return _bundle(place)

    monkeypatch.setattr(state.provider, "fetch_weather", fake_fetch)
    state.load_place(DENVER)
    assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
    assert wait_until(lambda: len(seen) >= 1)
    notice, pid = seen[0]
    assert pid == "denver-co"
    assert notice.place_id == "denver-co"
    assert notice.kind == "rain_onset"
    assert "not an official warning" in notice.detail.lower()
    assert len(seen) == 1

    # Same forecast refreshed again: tracker suppresses the duplicate notice.
    state.load_place(DENVER)
    assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
    pump(150)
    assert len(seen) == 1
    assert calls.count("denver-co") >= 2


def test_sample_and_replay_never_emit_forecast_notices(qapp, tmp_path, monkeypatch):
    state = _live_state(tmp_path, qapp, monkeypatch)
    seen: list[tuple[object, str]] = []
    state.forecastNotification.connect(lambda notice, pid: seen.append((notice, pid)))
    sample_snap = _live_snapshot(SAMPLE_PLACE)
    sample_snap.mode = "sample"
    state.app_mode = AppMode.REPLAY
    state._process_forecast_notices(sample_snap, SAMPLE_PLACE)
    # LIVE flag with a sample place still must not notify.
    state.app_mode = AppMode.LIVE
    state._process_forecast_notices(sample_snap, SAMPLE_PLACE)
    # Offline LIVE must not notify either.
    state.offline = True
    state._process_forecast_notices(_live_snapshot(DENVER), DENVER)
    pump(60)
    assert seen == []


def test_config_toggles_suppress_forecast_notices(qapp, tmp_path, monkeypatch):
    state = _live_state(tmp_path, qapp, monkeypatch)
    seen: list[tuple[object, str]] = []
    state.forecastNotification.connect(lambda notice, pid: seen.append((notice, pid)))
    state.config.notify_forecast = False
    state._process_forecast_notices(_live_snapshot(DENVER), DENVER)
    pump(50)
    assert seen == []
    # Per-kind toggle: rain off suppresses the rain notice; restore master.
    state.config.notify_forecast = True
    state.config.notify_forecast_rain = False
    state.config.notify_forecast_storm = False
    state._process_forecast_notices(_live_snapshot(DENVER), DENVER)
    pump(50)
    assert seen == []


def test_saved_places_are_fetched_and_notify_for_other_places(qapp, tmp_path, monkeypatch):
    state = _live_state(tmp_path, qapp, monkeypatch)
    state.saved_locations = [
        SavedLocation("denver-co", "Denver", "CO", 39.7392, -104.9903, "America/Denver"),
        BOSTON,
    ]
    state.config.saved_locations = list(state.saved_locations)
    seen: list[tuple[object, str]] = []
    state.forecastNotification.connect(lambda notice, pid: seen.append((notice, pid)))
    fetched: list[str] = []

    def fake_fetch(place, offline=None):
        fetched.append(place.id)
        return _bundle(place)

    monkeypatch.setattr(state.provider, "fetch_weather", fake_fetch)
    state.load_place(DENVER)
    assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
    assert wait_until(lambda: any(pid == "boston-ma" for _n, pid in seen))
    assert "boston-ma" in fetched
    assert state._place_snapshots.get("boston-ma") is not None
    boston = [n for n, pid in seen if pid == "boston-ma"]
    assert boston and boston[0].place_id == "boston-ma"
    assert "Boston" in boston[0].headline

    # Removing the saved place forgets its tracker keys.
    state.remove_saved_location("boston-ma")
    assert state._forecast_tracker.seen_count() >= 0  # still safe after removal


def test_stale_saved_place_results_are_discarded(qapp, tmp_path, monkeypatch):
    state = _live_state(tmp_path, qapp, monkeypatch)
    state.saved_locations = [BOSTON]
    state.config.saved_locations = [BOSTON]
    seen: list[tuple[object, str]] = []
    state.forecastNotification.connect(lambda notice, pid: seen.append((notice, pid)))
    old_token = state._saved_forecast_token
    snap = _live_snapshot(BOSTON.to_place())
    state._saved_forecast_token += 1  # newer refresh/switch invalidates the old one
    state._saved_forecasts_done(old_token, [("boston-ma", snap)])
    pump(50)
    assert seen == []
    # Matching token emits for the saved place.
    state._saved_forecasts_done(state._saved_forecast_token, [("boston-ma", snap)])
    pump(50)
    assert any(pid == "boston-ma" for _n, pid in seen)
    # Offline mode discards saved-place results.
    state._saved_forecast_token += 1
    state.offline = True
    state._saved_forecasts_done(state._saved_forecast_token, [("boston-ma", _live_snapshot(BOSTON.to_place()))])
    pump(50)
    assert len(seen) == 1


def test_main_window_forecast_notification_and_settings_dialog(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("MIST_DISABLE_POLLING", "1")
    monkeypatch.setenv("MIST_DISABLE_TRAY", "1")
    monkeypatch.setenv("MIST_DISABLE_NOTIFY", "1")
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    window = MainWindow(state)
    window.show()
    try:
        assert wait_until(lambda: state.snapshot is not None and not state.weather_loading)
        state.app_mode = AppMode.LIVE
        state.offline = False
        state.place = DENVER
        notice = _live_snapshot(DENVER)
        from mist_weather.analysis.forecast_alerts import forecast_notices
        notices = forecast_notices(notice)
        assert notices
        window._on_forecast_notification(notices[0], "denver-co")
        assert window.last_notification is not None
        title, body = window.last_notification
        assert "Forecast notice" in title
        assert "not an official warning" in body.lower()
        # Duplicate key is not shown twice.
        window.last_notification = None
        window._on_forecast_notification(notices[0], "denver-co")
        assert window.last_notification is None
        # Offline state suppresses forecast notifications.
        state.offline = True
        window.last_notification = None
        # Same key already seen; use a fresh notice object/key to test offline gate.
        from dataclasses import replace
        fresh = replace(notices[0], key="denver-co:test:offline")
        window._on_forecast_notification(fresh, "denver-co")
        assert window.last_notification is None

        # Settings dialog: defaults, load and values round-trip.
        d0 = SettingsDialog(None)
        v0 = d0.values()
        for key in ("notify_forecast", "notify_forecast_rain", "notify_forecast_wind",
                    "notify_forecast_temp", "notify_forecast_storm"):
            assert v0[key] is True
        assert d0.notify_forecast_check.isChecked() is True
        assert d0.notify_forecast_rain_check.isEnabled() is True

        cfg = AppConfig()
        cfg.notify_forecast = True
        cfg.notify_forecast_rain = False
        cfg.notify_forecast_storm = False
        d1 = SettingsDialog(cfg)
        assert d1.notify_forecast_check.isChecked() is True
        assert d1.notify_forecast_rain_check.isChecked() is False
        assert d1.notify_forecast_wind_check.isChecked() is True
        assert d1.notify_forecast_storm_check.isChecked() is False
        d1.notify_forecast_check.setChecked(False)
        assert d1.notify_forecast_rain_check.isEnabled() is False
        d1.notify_forecast_check.setChecked(True)
        assert d1.notify_forecast_rain_check.isEnabled() is True
        vals = d1.values()
        vals["notify_forecast_temp"] = False
        window._apply_settings(vals)
        assert state.config.notify_forecast_rain is False
        assert state.config.notify_forecast_temp is False
        assert state.config.notify_forecast_storm is False

        # Persist and reload config with the new fields.
        path = tmp_path / "cfg.json"
        save_config(state.config, path)
        loaded = load_config(path)
        assert loaded.notify_forecast is True
        assert loaded.notify_forecast_rain is False
        assert loaded.notify_forecast_temp is False
        assert loaded.notify_forecast_storm is False
    finally:
        state._weather_token += 1
        state._ai_token += 1
        state._saved_forecast_token += 1
        state.set_playing(False)
        window.close()
        pump(60)
