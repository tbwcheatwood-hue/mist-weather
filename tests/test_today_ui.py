"""Offscreen tests for the Today workspace.

Run with:
    cd mist-weather && QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_today_ui.py -q

Fixtures are the same fictional Cedar Valley sample bundle used by the app.
No network request is made: AppState is constructed offline and sample bundles
are injected directly.
"""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from datetime import datetime, timedelta, timezone  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QPushButton  # noqa: E402

from mist_weather.analysis.alerts import build_alert_feed  # noqa: E402
from mist_weather.contracts import (  # noqa: E402
    AlertFeed,
    DryWindowPreset,
    FeedStatus,
    HourlyPeriod,
    Observation,
    OfficialAlert,
    SupplementalMetrics,
)
from mist_weather.providers.fixtures import sample_weather_bundle  # noqa: E402
from mist_weather.providers.places import PLACES, SAMPLE_PLACE  # noqa: E402
from mist_weather.state import AppState  # noqa: E402
from mist_weather.ui.theme import apply_theme  # noqa: E402
from mist_weather.ui.today import TodayWorkspace, aqi_category, compute_next_shift  # noqa: E402
from mist_weather.ui.widgets import CompassWidget, Pill, SunProgressBar  # noqa: E402
from mist_weather.util import iso_utc, utcnow  # noqa: E402

TZ_DENVER = ZoneInfo("America/Denver")


@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    apply_theme(application)
    yield application


def flush(app, rounds: int = 3) -> None:
    for _ in range(rounds):
        app.processEvents()


def make_sample_state(tmp_path) -> AppState:
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    bundle = sample_weather_bundle()
    state.place = bundle.snapshot.location
    state.snapshot = bundle.snapshot
    state.alerts = bundle.alerts
    state.weather_loading = False
    state.weather_error = ""
    return state


def make_workspace(app, state) -> TodayWorkspace:
    workspace = TodayWorkspace(state)
    workspace.resize(1360, 900)
    workspace.show()
    flush(app)
    return workspace


def hourly_rows(workspace: TodayWorkspace) -> list[QPushButton]:
    rows = workspace.findChildren(QPushButton, "hourlyRow")
    # Creation order follows the layout order, but sort by period start key to
    # be independent of Qt child ordering.
    return sorted(rows, key=lambda b: str(b.property("periodKey")))


def local_hour_period(day: int, hour: int, *, pop, wind=6.0, gust=None) -> HourlyPeriod:
    start = datetime(2026, 6, day, hour, 0, tzinfo=TZ_DENVER)
    return HourlyPeriod(
        start=start,
        end=start + timedelta(hours=1),
        temperature_f=70.0,
        pop_percent=pop,
        wind_speed_mph=wind,
        wind_gust_mph=gust,
        short_forecast="Test",
        source_id=f"test:{day}-{hour}",
    )


# ---------------------------------------------------------------------------
# Sample city content
# ---------------------------------------------------------------------------
def test_sample_today_shows_conditions_alerts_and_honest_missing_values(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)

    assert workspace.mode_pill.text() == "SAMPLE DATA"
    assert workspace.findChild(QLabel, "currentTemp").text() == "68°"
    assert "Cedar Valley, CO" in workspace.findChild(QLabel, "currentLocation").text()
    assert workspace.findChild(QLabel, "currentCondition").text() == "Partly cloudy"
    station_line = workspace.findChild(QLabel, "stationLine").text()
    assert "KCVD" in station_line and "Cedar Valley Sample Station" in station_line
    assert "Observed" in workspace.findChild(QLabel, "observationLine").text()
    assert "Observed" in workspace.findChild(QLabel, "observationLine").text()

    banner = workspace.findChild(QLabel, "sampleBannerText").text().lower()
    assert "fictional" in banner and "not live weather" in banner
    pills = [p.text() for p in workspace.findChildren(Pill)]
    assert "SAMPLE DATA — FICTIONAL CITY" in pills
    assert any("SAMPLE DATA" in text for text in pills)

    # Sample place is clearly labeled in the location combo.
    combo_texts = [workspace.place_combo.itemText(i) for i in range(workspace.place_combo.count())]
    assert "Sample: Cedar Valley (fixture data)" in combo_texts
    assert "Denver, CO" in combo_texts
    assert workspace.place_combo.currentText() == "Sample: Cedar Valley (fixture data)"

    # Hourly rows include the afternoon windows, and missing rain chance is an
    # em dash, never 0%. The fixture has deliberate 5% at 2 PM and missing 4 PM.
    rows = hourly_rows(workspace)
    assert len(rows) >= 12
    assert any("2 PM" in r.text() and "5%" in r.text() for r in rows)
    missing = [r for r in rows if r.property("popPercent") is None]
    assert missing, "sample fixture should include the missing 4 PM rain chance"
    for row in missing:
        assert "—" in row.text()
        assert "0%" not in row.text()
        assert "missing" in row.toolTip().lower()

    # The sample alert state must not pretend alerts were checked.
    card = workspace.findChild(QFrame, "alertCard")
    assert card.property("alertState") == "sample"
    assert "Sample mode" in workspace.findChild(QLabel, "alertTitle").text()
    assert "not an all-clear" in workspace.findChild(QLabel, "alertDetail").text().lower()

    # Next shift is computed, not a static string.
    next_text = workspace.findChild(QLabel, "nextShiftText").text()
    assert "Forecast unavailable" not in next_text
    assert any(word in next_text for word in ("Rain chance", "Wind or gust", "No marked rain or wind shift"))


# ---------------------------------------------------------------------------
# Row selection and dry-window highlighting
# ---------------------------------------------------------------------------
def test_clicking_row_sets_selected_period_and_highlights_two_periods(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    rows = hourly_rows(workspace)

    # Pick two complete afternoon rows with reported rain chances.
    afternoon = [r for r in rows if r.property("popPercent") is not None and "PM" in r.text()]
    assert len(afternoon) >= 4
    first, second = afternoon[-4], afternoon[-3]
    first.click()
    flush(app)
    k1 = first.property("periodKey")
    assert state.selected_period_key == k1
    assert first.property("selected") is True
    assert sum(1 for r in rows if r.property("selected")) == 1
    assert first.property("highlight") is False

    second.click()
    flush(app)
    k2 = second.property("periodKey")
    assert state.selected_period_key == k2
    assert second.property("selected") is True
    assert first.property("selected") is False

    # The AI desk sets highlight_period_keys; a rebuild must show both amber rows.
    state.highlight_period_keys = {k1, k2}
    state.focus_period(k1)
    workspace.refresh()
    flush(app)
    rebuilt = hourly_rows(workspace)
    flags = {r.property("periodKey"): bool(r.property("highlight")) for r in rebuilt}
    assert flags[k1] is True and flags[k2] is True
    assert sum(1 for v in flags.values() if v) == 2
    assert workspace.findChild(Pill, "highlightPill") is not None
    selected = [r for r in rebuilt if r.property("selected")]
    assert len(selected) == 1 and selected[0].property("periodKey") == k1
    assert "not a guarantee" in workspace.findChild(QLabel, "hourlyHighlightNote").text().lower() or \
        "not a guarantee" in workspace.findChild(QLabel, "hourlyHighlightNote").text()


def test_ai_answer_signal_syncs_highlight_without_rebuild(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    rows = hourly_rows(workspace)
    afternoon = [r for r in rows if r.property("popPercent") is not None and "PM" in r.text()]
    keys = [r.property("periodKey") for r in afternoon[-4:-2]]

    # Simulate the state update that follows a dry-window desk answer.
    state.highlight_period_keys = set(keys)
    state.selected_period_key = keys[0]
    from mist_weather.ai.base import DeskAnswer

    state.aiAnswer.emit(DeskAnswer(headline="Lowest forecast rain chance", text="not a guarantee",
                                   highlight_period_keys=keys, kind="dry_window"))
    flush(app)
    flags = {r.property("periodKey"): bool(r.property("highlight")) for r in rows}
    assert flags[keys[0]] and flags[keys[1]]
    assert sum(1 for v in flags.values() if v) == 2
    assert sum(1 for r in rows if r.property("selected")) == 1


# ---------------------------------------------------------------------------
# Loading / switching places must never show the old place
# ---------------------------------------------------------------------------
def test_location_switch_clears_previous_place_before_loading(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    assert workspace.findChild(QLabel, "currentTemp") is not None
    assert "Cedar Valley" in workspace.findChild(QLabel, "currentLocation").text()

    # Replace the background runner so selecting a live city does not hit the
    # network; the synchronous loading transition is what this test checks.
    started = []
    state._run = lambda fn, on_done, on_error=None: started.append(fn)  # type: ignore[method-assign]

    target = PLACES[0]  # Denver, CO
    idx = workspace.place_combo.findData(target.id)
    assert idx >= 0
    workspace.place_combo.setCurrentIndex(idx)
    flush(app)

    assert state.place.id == target.id
    assert state.snapshot is None and state.weather_loading is True
    assert started, "load_place should schedule a background fetch"
    assert workspace.mode_pill.text() == "LOADING"
    assert workspace.refresh_btn.isEnabled() is False

    # No widget from the previous place may remain in the body.
    assert workspace.findChild(QLabel, "currentTemp") is None
    assert workspace.findChild(QLabel, "currentLocation") is None
    assert workspace.findChild(QLabel, "stationLine") is None
    assert hourly_rows(workspace) == []
    title = workspace.findChild(QLabel, "emptyStateTitle").text()
    assert "Loading Denver, CO" in title
    visible_texts = [w.text() for w in workspace.findChildren(QLabel) if w.isVisible()]
    assert not any("Cedar Valley" in t or "68°" in t or "Partly cloudy" in t for t in visible_texts)


def test_direct_load_place_also_clears_old_data_and_error_state(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    state._run = lambda fn, on_done, on_error=None: None  # type: ignore[method-assign]
    state.load_place(PLACES[1])
    flush(app)
    assert workspace.findChild(QLabel, "currentTemp") is None
    assert "Loading Seattle, WA" in workspace.findChild(QLabel, "emptyStateTitle").text()

    # An error state shows the failure and a labeled sample option, never data.
    state.weather_loading = False
    state.weather_error = "Forecast unavailable: HTTP 503 from api.weather.gov"
    state.snapshotChanged.emit()
    flush(app)
    assert workspace.mode_pill.text() == "ERROR"
    title = workspace.findChild(QLabel, "emptyStateTitle").text()
    detail = workspace.findChild(QLabel, "emptyStateDetail").text()
    assert "Could not load Seattle, WA" in title
    assert "HTTP 503" in detail
    buttons = [b.text() for b in workspace.findChildren(QPushButton)]
    assert any("Open sample: Cedar Valley" in text for text in buttons)
    assert workspace.findChild(QLabel, "currentTemp") is None


# ---------------------------------------------------------------------------
# Official alert states
# ---------------------------------------------------------------------------
def test_alert_states_unavailable_none_and_geometry_less_active(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    now = utcnow()

    # --- feed unavailable: never "no active alerts" ---
    state.alerts = AlertFeed(
        state="unavailable",
        alerts=[],
        fetched_at=now,
        detail="HTTP 503 from api.weather.gov/alerts/active. This is not an all-clear; MIST cannot confirm whether alerts are in effect.",
        url="https://api.weather.gov/alerts/active?point=35.0000,-97.0000",
    )
    state.alertsChanged.emit()
    flush(app)
    card = workspace.findChild(QFrame, "alertCard")
    assert card.property("alertState") == "unavailable"
    title = workspace.findChild(QLabel, "alertTitle").text()
    detail = workspace.findChild(QLabel, "alertDetail").text()
    combined = f"{title} {detail}".lower()
    assert "unavailable" in title.lower()
    assert "not an all-clear" in combined
    assert "no active alerts returned" not in combined
    assert "weather.gov" in combined

    # --- successful empty feed: explicit as-of time, no unsafe "all clear" wording ---
    feed_none = build_alert_feed(
        [], fetched_at=now, now=now, mode="live",
        url="https://api.weather.gov/alerts/active?point=35.0000,-97.0000",
        coverage="Test point",
    )
    state.alerts = feed_none
    state.alertsChanged.emit()
    flush(app)
    card = workspace.findChild(QFrame, "alertCard")
    assert card.property("alertState") == "none"
    title = workspace.findChild(QLabel, "alertTitle").text()
    detail = workspace.findChild(QLabel, "alertDetail").text()
    combined = f"{title} {detail}".lower()
    assert "no active alerts returned" in combined
    assert "as of" in combined
    assert "unavailable" not in combined
    assert "not an all-clear" not in combined
    assert "does not replace official warning channels" in combined

    # --- active update with no geometry: full official text is still shown ---
    alert = OfficialAlert(
        id="urn:oid:test-alert-2",
        event="Tornado Warning",
        status="Actual",
        message_type="Update",
        severity="Extreme",
        certainty="Observed",
        urgency="Immediate",
        headline="Tornado Warning for Cleveland County",
        description="A confirmed large and extremely dangerous tornado was located near Moore.",
        instruction="TAKE COVER NOW. Move to an interior room on the lowest floor of a sturdy building.",
        sender_name="NWS Norman OK",
        area_desc="Cleveland County, OK",
        issued=now - timedelta(minutes=5),
        effective=now - timedelta(minutes=5),
        expires=now + timedelta(minutes=25),
        references=[{"identifier": "urn:oid:test-alert-1"}],
        geometry=None,
        source_id="urn:oid:test-alert-2",
        url="https://api.weather.gov/alerts/urn:oid:test-alert-2",
        lifecycle="updated",
    )
    state.alerts = AlertFeed(
        state="active",
        alerts=[alert],
        fetched_at=now,
        valid_at=now,
        detail="1 active official alert(s) returned for this location.",
        url="https://api.weather.gov/alerts/active?point=35.0000,-97.0000",
    )
    state.alertsChanged.emit()
    flush(app)
    card = workspace.findChild(QFrame, "alertCard")
    assert card.property("alertState") == "active"
    assert "Tornado Warning" in workspace.findChild(QLabel, "alertTitle").text()
    labels = [w.text() for w in workspace.findChildren(QLabel)]
    joined = "\n".join(labels)
    assert "NWS Norman OK" in joined and "Cleveland County, OK" in joined
    assert "TAKE COVER NOW. Move to an interior room on the lowest floor of a sturdy building." in joined
    assert "Update" in joined and "reference to an earlier alert" in joined
    assert "Expires" in joined
    assert "ORIGINAL INSTRUCTION FROM THE ISSUING AUTHORITY" in joined
    action_buttons = [b.text() for b in workspace.findChildren(QPushButton) if b.objectName() != "hourlyRow"]
    assert any("Open official alert source" in text for text in action_buttons)


# ---------------------------------------------------------------------------
# Observation / forecast failures and missing values
# ---------------------------------------------------------------------------
def test_observation_unavailable_and_missing_metrics_are_not_zero(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    now = utcnow()

    # Observation feed failed: no temperature, no metric zeros, honest detail.
    state.snapshot.current = None
    state.snapshot.observation_status = FeedStatus(
        state="unavailable", fetched_at=now,
        detail="KDEN: HTTP 503 from api.weather.gov/stations/KDEN/observations/latest.",
    )
    state.snapshotChanged.emit()
    flush(app)
    assert workspace.findChild(QLabel, "currentTemp").text() == "—"
    assert "Observation unavailable" in workspace.findChild(QLabel, "currentCondition").text()
    note = workspace.findChild(QLabel, "observationUnavailable").text()
    assert "KDEN" in note and "HTTP 503" in note
    assert workspace.findChildren(QLabel, "metricValue") == []
    assert workspace.findChild(QLabel, "stationLine") is None

    # Partly missing observation: present values display, missing ones are em dashes.
    obs = Observation(
        station_id="KTST",
        station_name="Test Station",
        timestamp=now - timedelta(minutes=8),
        text_description="Clear",
        temperature_f=50.0,
        wind_speed_mph=None,
        wind_gust_mph=None,
        dewpoint_f=None,
        humidity_percent=None,
        pressure_inhg=None,
        visibility_mi=None,
        feels_like_f=None,
        feels_like_basis="",
        source_id="test:obs",
    )
    state.snapshot.current = obs
    state.snapshot.observation_status = FeedStatus(
        state="stale", fetched_at=now, valid_at=obs.timestamp,
        detail="KTST observation from cache (stale).",
    )
    state.snapshotChanged.emit()
    flush(app)
    assert workspace.findChild(QLabel, "currentTemp").text() == "50°"
    metrics = {w.property("metric"): w.text() for w in workspace.findChildren(QLabel, "metricValue")}
    assert metrics["wind"] == "—"
    assert metrics["humidity"] == "—"
    assert metrics["pressure"] == "—"
    assert metrics["visibility"] == "—"
    assert metrics["dew_point"] == "—"
    assert "feels_like" not in metrics  # omitted unless provided/derived
    assert "gusts" not in metrics
    assert all("0 mph" not in value and "0%" not in value for value in metrics.values())
    assert "cached, stale" in workspace.findChild(QLabel, "observationLine").text().lower()
    assert workspace.findChild(Pill, "freshnessPill_observation").text() == "STALE · CACHED"


def test_forecast_unavailable_keeps_alerts_visible_and_explains_no_shift(app, tmp_path):
    state = make_sample_state(tmp_path)
    now = utcnow()
    # Make an active alert so we can prove it survives a forecast outage.
    alert = OfficialAlert(
        id="urn:test-flood", event="Flash Flood Warning", status="Actual", message_type="Alert",
        severity="Severe", certainty="Likely", urgency="Immediate",
        headline="Flash Flood Warning", description="Heavy rain.", instruction="Move to higher ground.",
        sender_name="NWS Test Office", area_desc="Test County", issued=now - timedelta(minutes=2),
        expires=now + timedelta(hours=1), geometry=None, source_id="urn:test-flood",
        url="https://api.weather.gov/alerts/urn:test-flood",
    )
    state.alerts = AlertFeed(
        state="active", alerts=[alert], fetched_at=now, valid_at=now,
        detail="1 active official alert(s) returned for this location.",
        url="https://api.weather.gov/alerts/active?point=35.0000,-97.0000",
    )
    state.snapshot.hourly = []
    state.snapshot.forecast_status = FeedStatus(
        state="unavailable", fetched_at=now, detail="Hourly forecast unavailable: HTTP 503."
    )
    workspace = make_workspace(app, state)

    assert workspace.mode_pill.text() != "LIVE"  # state.mode_label is checked below
    card = workspace.findChild(QFrame, "alertCard")
    assert card.property("alertState") == "active"
    assert "Flash Flood Warning" in workspace.findChild(QLabel, "alertTitle").text()
    assert "Move to higher ground." in "\n".join(w.text() for w in workspace.findChildren(QLabel))
    assert "Forecast unavailable" in workspace.findChild(QLabel, "nextShiftText").text()
    assert "Hourly forecast unavailable" in workspace.findChild(QLabel, "hourlyUnavailable").text()
    assert hourly_rows(workspace) == []
    assert workspace.findChild(Pill, "freshnessPill_forecast").text() == "UNAVAILABLE"


# ---------------------------------------------------------------------------
# Next-shift rule tests
# ---------------------------------------------------------------------------
def test_compute_next_shift_rain_missing_wind_and_none():
    now = datetime(2026, 6, 18, 18, 0, tzinfo=timezone.utc)  # 12:00 PM in Denver

    # Rain rises from 12% at 2 PM to 35% at 3 PM. The later 4 PM rise is ignored.
    periods = [
        local_hour_period(18, 12, pop=5, wind=6),
        local_hour_period(18, 13, pop=10, wind=7),
        local_hour_period(18, 14, pop=12, wind=8),
        local_hour_period(18, 15, pop=35, wind=9),
        local_hour_period(18, 16, pop=60, wind=22),
    ]
    assert compute_next_shift(periods, "America/Denver", now) == (
        "Rain chance rises from 12% at 2 PM to 35% at 3 PM"
    )

    # A missing hour is skipped and named; it is never treated as 0%.
    periods = [
        local_hour_period(18, 12, pop=10, wind=6),
        local_hour_period(18, 13, pop=None, wind=6),
        local_hour_period(18, 14, pop=45, wind=6),
    ]
    assert compute_next_shift(periods, "America/Denver", now) == (
        "Rain chance rises from 10% at 12 PM to 45% at 2 PM (1 PM missing)"
    )

    # Wind/gust rise alone.
    periods = [
        local_hour_period(18, 12, pop=5, wind=6),
        local_hour_period(18, 13, pop=5, wind=7),
        local_hour_period(18, 14, pop=5, wind=8, gust=18),
    ]
    assert compute_next_shift(periods, "America/Denver", now) == (
        "Wind or gust increases from 7 mph at 1 PM to 18 mph at 2 PM"
    )

    # No qualifying rise, and no upcoming periods at all.
    flat = [local_hour_period(18, h, pop=10, wind=5) for h in (12, 13, 14)]
    assert compute_next_shift(flat, "America/Denver", now) is None
    assert compute_next_shift([], "America/Denver", now) is None
    past = [local_hour_period(17, 12, pop=10, wind=5)]
    assert compute_next_shift(past, "America/Denver", now) is None


# ---------------------------------------------------------------------------
# Daily-driver upgrades: supplemental metrics, compass, charts, presets
# ---------------------------------------------------------------------------
def test_supplemental_aqi_uv_sunrise_render_and_missing_values_are_dashes(app, tmp_path):
    state = make_sample_state(tmp_path)
    now = utcnow()
    state.snapshot.supplemental = SupplementalMetrics(
        us_aqi=42, pm25=8.2, ozone=71.0, uv_index=6.4,
        sunrise=iso_utc(now - timedelta(hours=2)), sunset=iso_utc(now + timedelta(hours=4)),
        daylight_duration=21600, precip_24h_in=0.12, precip_48h_in=0.30,
        source_tag="open-meteo", fetched_at=now,
    )
    workspace = make_workspace(app, state)
    assert "AQI 42 · Good" == workspace.findChild(Pill, "aqiPill").text()
    assert "8.2" in workspace.findChild(QLabel, "aqiPollutantLine").text()
    assert "Ozone 71" in workspace.findChild(QLabel, "aqiPollutantLine").text()
    assert "UV 6.4 · High" == workspace.findChild(QLabel, "uvLabel").text()
    assert "24h rain 0.12 in" in workspace.findChild(QLabel, "precipTotalsLine").text()
    sun_line = workspace.findChild(QLabel, "sunTimesLabel").text()
    assert "Sunrise" in sun_line and "Sunset" in sun_line and "—" not in sun_line
    bar = workspace.findChild(SunProgressBar, "sunProgress")
    assert bar is not None and bar.fraction is not None and bar.is_daytime is True
    assert "Open-Meteo" in workspace.findChild(QLabel, "supplementalSourceLine").text()

    # Missing enrichment must show em dashes, never zero.
    state.snapshot.supplemental = SupplementalMetrics()
    state.snapshotChanged.emit()
    flush(app)
    assert workspace.findChild(Pill, "aqiPill").text() == "AQI —"
    assert workspace.findChild(QLabel, "uvLabel").text() == "UV —"
    poll = workspace.findChild(QLabel, "aqiPollutantLine").text()
    assert "PM2.5 —" in poll and "Ozone —" in poll and "0" not in poll.replace("PM2.5", "")
    bar = workspace.findChild(SunProgressBar, "sunProgress")
    assert bar.fraction is None
    assert "—" in workspace.findChild(QLabel, "sunTimesLabel").text()
    # AQI category boundaries.
    assert aqi_category(0)[0] == "Good" and aqi_category(100)[0] == "Moderate"
    assert aqi_category(101)[0] == "Unhealthy for sensitive groups"
    assert aqi_category(151)[0] == "Unhealthy" and aqi_category(301)[0] == "Hazardous"
    assert aqi_category(None)[0] == "AQI —"


def test_compass_pressure_trend_charts_and_expandable_daily_cards(app, tmp_path):
    state = make_sample_state(tmp_path)
    obs = state.snapshot.current
    assert obs is not None
    obs.wind_direction_deg = 315.0
    workspace = make_workspace(app, state)
    compass = workspace.findChild(CompassWidget, "windCompass")
    assert compass is not None and compass.direction_deg == 315.0
    assert "From NW" in workspace.findChild(QLabel, "windDirectionValue").text()
    assert "needs another reading" in workspace.findChild(QLabel, "pressureTrend").text()

    # A real second reading with higher pressure produces a rising trend; no invented history.
    old_stamp = obs.timestamp
    old_pressure = obs.pressure_inhg if obs.pressure_inhg is not None else 29.90
    obs.pressure_inhg = old_pressure
    state.snapshotChanged.emit()
    flush(app)
    obs.timestamp = old_stamp + timedelta(hours=1)
    obs.pressure_inhg = old_pressure + 0.04
    state.snapshotChanged.emit()
    flush(app)
    trend = workspace.findChild(QLabel, "pressureTrend").text()
    assert "▲" in trend and "rising" in trend

    # Charts paint offscreen with real data and count missing values honestly.
    curve = workspace.forecast_chart
    wind = workspace.wind_chart
    assert curve is not None and wind is not None
    assert curve.period_count() > 0 and wind.periods
    assert not curve.grab().toImage().isNull() and not wind.grab().toImage().isNull()
    assert curve.missing_pop_count >= 1  # sample fixture has a deliberate missing 4 PM rain chance
    workspace.resize(1100, 800)
    flush(app)
    assert not curve.grab().toImage().isNull()

    # 7-day cards expand details on click.
    details = workspace.findChildren(QPushButton, "dailyDetailsButton")
    assert details
    detail = workspace.findChild(QLabel, "dailyDetail")
    assert detail is not None and detail.isHidden()
    details[0].click()
    flush(app)
    assert not detail.isHidden() and details[0].isChecked()
    assert "Hide details" in details[0].text()
    details[0].click()
    flush(app)
    assert detail.isHidden()


def test_dry_window_preset_controls_apply_highlight_and_save(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    assert workspace.dry_preset_combo is not None
    names = [workspace.dry_preset_combo.itemText(i) for i in range(workspace.dry_preset_combo.count())]
    for expected in ("Yard / Mowing", "Dog Walk", "Commute", "Outdoor Project / Grilling", "Custom"):
        assert expected in names
    assert workspace.findChild(QLabel, "dryWindowHeadline").text()

    # Select Custom with wide-open limits and a 1-hour minimum duration.
    workspace.dry_preset_combo.setCurrentText("Custom")
    flush(app)
    workspace._load_preset_controls(DryWindowPreset("Custom", 100.0, None, None, None, 1))
    workspace.findChild(QPushButton, "dryApplyButton").click()
    flush(app)
    result = workspace._dry_result
    assert result is not None and result.status == "best" and result.best is not None
    keys = list(result.used_period_keys)
    assert len(keys) == 1
    assert state.highlight_period_keys == set(keys)
    assert state.selected_period_key == keys[0]
    rows = hourly_rows(workspace)
    highlighted = [r for r in rows if r.property("highlight")]
    assert len(highlighted) == 1 and highlighted[0].property("periodKey") == keys[0]
    assert "not a guarantee" in workspace.findChild(QLabel, "dryWindowDetail").text().lower()

    # Saving persists the edited preset.
    workspace.findChild(QPushButton, "drySaveButton").click()
    flush(app)
    saved = state.cache.get_setting("dry_window_preset", {})
    assert saved.get("name") == "Custom" and saved.get("min_duration_hours") == 1
    assert saved.get("max_wind_mph") is None

    # A 0% rain-chance limit cannot match the fixture's non-zero periods; highlights clear honestly.
    workspace.dry_preset_combo.setCurrentText("Custom")
    flush(app)
    workspace._load_preset_controls(DryWindowPreset("Custom", 0.0, None, None, None, 2))
    workspace.dry_max_pop_spin.setValue(0.0)
    workspace.dry_duration_spin.setValue(2)
    workspace.findChild(QPushButton, "dryApplyButton").click()
    flush(app)
    result = workspace._dry_result
    assert result is not None
    if result.status == "no_matching_window":
        assert state.highlight_period_keys == set()
        assert "No 2-hour window meets Custom limits" in workspace.dry_result_headline.text()
    else:
        assert result.best is not None and result.best.max_pop == 0


def test_unconfigured_live_state_shows_setup_not_fixture(app, tmp_path):
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    state.snapshot = None
    state.alerts = None
    state.weather_loading = False
    state.weather_error = ""
    state.location_configured = False
    workspace = make_workspace(app, state)
    requested = []
    workspace.locationSearchRequested.connect(lambda: requested.append(True))
    assert workspace.mode_pill.text() == "SET LOCATION"
    assert workspace.findChild(QLabel, "emptyStateTitle").text() == "Set your home location"
    assert workspace.findChild(QLabel, "sampleBannerText") is None
    assert workspace.findChild(QLabel, "currentTemp") is None
    btn = workspace.findChild(QPushButton, "openLocationSearchButton")
    assert btn is not None
    btn.click()
    flush(app)
    assert requested == [True]


def test_today_selecting_unsaved_builtin_place_loads_it(app, tmp_path, monkeypatch):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    target = next(p for p in PLACES if p.id not in {getattr(x, "id", "") for x in state.saved_locations or []})
    switched = []
    loaded = []
    state.switch_location = lambda lid: switched.append(lid)
    state.load_place = lambda place: loaded.append(place)
    state.place = state.snapshot.location
    state.places = list(state.places or []) + ([target] if all(p.id != target.id for p in state.places or []) else [])
    workspace._populate_places()
    idx = workspace.place_combo.findData(target.id)
    assert idx >= 0
    workspace.place_combo.setCurrentIndex(idx)
    flush(app)
    assert switched == []
    assert loaded and loaded[0].id == target.id


def test_settings_unit_choices_change_today_displays(app, tmp_path):
    from PySide6.QtWidgets import QComboBox  # noqa: F401
    from mist_weather.ui.main_window import SettingsDialog

    state = make_sample_state(tmp_path)
    state.snapshot.supplemental = SupplementalMetrics(
        precip_24h_in=0.12, precip_48h_in=0.30, us_aqi=42, uv_index=4.0,
    )
    state.supplemental = None
    workspace = make_workspace(app, state)
    dialog = SettingsDialog(state.config)
    dialog.temperature_combo.setCurrentIndex(dialog.temperature_combo.findData("C"))
    dialog.wind_combo.setCurrentIndex(dialog.wind_combo.findData("kmh"))
    dialog.pressure_combo.setCurrentIndex(dialog.pressure_combo.findData("hPa"))
    dialog.distance_combo.setCurrentIndex(dialog.distance_combo.findData("km"))
    dialog.precip_combo.setCurrentIndex(dialog.precip_combo.findData("mm"))
    values = dialog.values()
    for key, value in values.items():
        setattr(state.config, key, value)
    state.configChanged.emit()
    flush(app)

    assert workspace.findChild(QLabel, "currentTemp").text() == "20°"
    metrics = {
        lbl.property("metric"): lbl.text()
        for lbl in workspace.findChildren(QLabel)
        if lbl.property("metric")
    }
    assert "km/h" in metrics["wind"]
    assert "hPa" in metrics["pressure"]
    assert "km" in metrics["visibility"]
    assert "°C" in metrics["dew_point"]
    assert "20°C" in workspace.findChild(QLabel, "heroFeelsLine").text() or "°C" in workspace.findChild(QLabel, "heroFeelsLine").text()
    assert "24h rain 3.048 mm" in workspace.findChild(QLabel, "precipTotalsLine").text()
    rows = hourly_rows(workspace)
    assert any("°C" in row.text() and "km/h" in row.text() for row in rows)
    assert workspace.findChild(QLabel, "hourlyHeader").text().startswith("DAY / HOUR")
    assert workspace.forecast_chart.temperature_unit == "C"
    assert workspace.wind_chart.wind_unit == "kmh"
    assert "°C, km/h, %, hPa, km, mm" in workspace.findChild(QLabel, "sourceLine").text()


def test_timeline_arrow_keys_ignore_empty_frame_list(app):
    from PySide6.QtCore import QEvent, QObject, Qt, Signal
    from PySide6.QtGui import QKeyEvent
    from mist_weather.ui.widgets import TimelineBar

    class Signals(QObject):
        cursorChanged = Signal()

    signals = Signals()
    state = type("FakeState", (), {})()
    state.cursor = type("Cursor", (), {"frames": [], "index": 0})()
    state.cursorChanged = signals.cursorChanged
    bar = TimelineBar(state)
    emitted = []
    bar.frameRequested.connect(emitted.append)
    bar.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Left, Qt.NoModifier))
    bar.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
    assert emitted == []


def test_custom_dry_preset_not_duplicated_in_combo(app, tmp_path):
    state = make_sample_state(tmp_path)
    custom = DryWindowPreset("Custom", 100.0, None, None, None, 1)
    state.config.dry_window_presets = list(state.config.dry_window_presets or []) + [custom]
    state.config.active_dry_window_preset = "Custom"
    workspace = make_workspace(app, state)
    names = [workspace.dry_preset_combo.itemText(i) for i in range(workspace.dry_preset_combo.count())]
    assert names.count("Custom") == 1


def test_sample_button_path_switches_replay_without_duplicate_load(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    modes, loads = [], []

    class FakeState:
        place = type("P", (), {"id": "some-other-place"})()

        def set_app_mode(self, mode):
            modes.append(mode)
            self.place = type("P", (), {"id": SAMPLE_PLACE.id})()

        def load_place(self, place):
            loads.append(place)

    workspace.state = FakeState()
    workspace._load_sample_place(SAMPLE_PLACE)
    assert modes and str(modes[0]).lower().endswith("replay")
    assert loads == []  # set_app_mode already loaded the sample


def test_rapid_refresh_scroll_timer_does_not_use_deleted_scrollbar(app, tmp_path):
    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    key = workspace.state.selected_period_key
    if not key:
        rows = hourly_rows(workspace)
        assert rows
        key = rows[0].property("periodKey")
        state.selected_period_key = key
    # Two rebuilds in the same event-loop turn must not fire against deleted widgets.
    workspace._scroll_to_selected()
    workspace.refresh()
    workspace._scroll_to_selected()
    workspace.refresh()
    flush(app)
    assert workspace._hourly_scroll is not None


# ---------------------------------------------------------------------------
# Obsidian/teal upgrade: custom widgets, tactical pills, compact rail mode
# ---------------------------------------------------------------------------
def test_custom_meteorological_widgets_paint_and_report_state(app):
    from mist_weather.contracts import SpcLocationRisk, StormCellTrack
    from mist_weather.ui.widgets import (
        AqiBadge,
        AlertMiniMap,
        DryWindowHeatbar,
        PressureTrendBadge,
        SevereAlertMiniMapCard,
        SpcRiskPill,
        SplineForecastChart,
        StormCellPill,
        TempRangeBar,
        UvBadge,
        alert_polygon_rings,
    )

    # GeoJSON polygon extraction that tolerates missing geometry.
    geometry = {"type": "Polygon", "coordinates": [[
        [-105.2, 39.6], [-104.8, 39.6], [-104.8, 39.9], [-105.2, 39.9], [-105.2, 39.6],
    ]]}
    rings = alert_polygon_rings(geometry)
    assert len(rings) == 1 and len(rings[0]) == 5
    assert alert_polygon_rings(None) == [] and alert_polygon_rings({"type": "Point", "coordinates": [0, 0]}) == []

    # Alert mini-map + severe card with countdown and fallback polygon.
    minimap = AlertMiniMap()
    minimap.resize(240, 100)
    minimap.set_geometry(geometry, (39.74, -104.99))
    assert minimap.has_geometry and not minimap.grab().toImage().isNull()
    minimap.set_geometry(None, (39.74, -104.99))
    assert not minimap.has_geometry and not minimap.grab().toImage().isNull()
    card = SevereAlertMiniMapCard()
    card.resize(260, 190)
    now = utcnow()
    alert = OfficialAlert(
        id="urn:test-watch", event="Severe Thunderstorm Watch", source_id="urn:test-watch",
        expires=now + timedelta(hours=2, minutes=15), geometry=geometry, area_desc="Test County",
    )
    card.set_alert(alert, now=now, tz="America/Denver", location=(39.74, -104.99))
    assert "SEVERE THUNDERSTORM WATCH" in card.title_label.text()
    assert not card.event_pill.isHidden()
    assert card.rings and len(card.rings[0]) == 5
    assert "2h" in card.countdown.text() and "remaining" in card.countdown.text()
    assert "EXP" in card.meta_label.text()
    assert not card.grab().toImage().isNull()
    card.set_alert(OfficialAlert(id="urn:x", event="Flash Flood Warning", expires=now - timedelta(minutes=1)),
                   now=now, tz="UTC")
    assert card.countdown.text() == "EXPIRED"
    card.set_alert(None)
    assert card.countdown.text() == "" and card.event_pill.isHidden()

    # SPC risk pill: hidden when no risk, official colors and label otherwise.
    spc = SpcRiskPill()
    assert spc.isHidden()
    spc.set_risk(SpcLocationRisk(day1_label="SLGT", day1_rank=3, day2_label=None, active_prob_tags=[]))
    assert not spc.isHidden() and spc.text() == "SPC DAY 1 · SLGT"
    assert spc.color == "#facc15"
    spc.set_risk("HIGH", day=2)
    assert spc.text() == "SPC DAY 2 · HIGH" and spc.color == "#e879f9"
    spc.set_risk(None)
    assert spc.isHidden()

    # Storm-cell ETA pill.
    cell_pill = StormCellPill()
    assert cell_pill.isHidden()
    cell = StormCellTrack(cell_id="KFTG-04", centroid_lat=39.5, centroid_lon=-104.5,
                          peak_dbz=64.0, echo_top_km=12.4, speed_mph=28.0, heading_deg=135.0,
                          eta_minutes=22.0, closest_approach_nm=14.0)
    cell_pill.set_cell(cell)
    assert not cell_pill.isHidden()
    assert cell_pill.text() == "CELL KFTG-04 · 64 dBZ · ETA 22m"
    cell_pill.set_cell(None)
    assert cell_pill.isHidden()

    # Metric badges.
    aqi = AqiBadge(); uv = UvBadge(); pressure = PressureTrendBadge()
    aqi.set_aqi(42)
    assert aqi.text() == "AQI 42 · Good"
    aqi.set_aqi(None)
    assert aqi.text() == "AQI —"
    uv.set_uv(6.4)
    assert "UV 6.4" in uv.text() and "High" in uv.text()
    pressure.set_trend(0.04, "inHg")
    assert pressure.arrow == "▲" and "rising" in pressure.text()
    pressure.set_trend(-0.03)
    assert pressure.arrow == "▼" and "falling" in pressure.text()
    pressure.set_trend(None)
    assert pressure.arrow == "→"

    # Temperature range bar.
    bar = TempRangeBar()
    bar.resize(120, 8)
    bar.set_range(55.0, 85.0, 72.0, "F")
    assert not bar.grab().toImage().isNull()
    bar.set_range(None, None, None)
    assert not bar.grab().toImage().isNull()


def test_dry_window_heatbar_scores_favorable_and_poor_hours(app):
    from mist_weather.ui.widgets import DryWindowHeatbar

    now = datetime(2026, 6, 18, 18, 0, tzinfo=timezone.utc)  # 12 PM Denver
    periods = [local_hour_period(18, h, pop=pop, wind=wind) for h, pop, wind in (
        (12, 5, 6), (13, 10, 7), (14, 45, 8), (15, 8, 9), (16, 60, 12), (17, 10, 8),
    )]
    heatbar = DryWindowHeatbar()
    heatbar.resize(280, 58)
    preset = DryWindowPreset("Test", max_precip_prob=20.0, max_wind_mph=15.0, min_duration_hours=2)
    heatbar.set_periods(periods, "America/Denver", preset=preset, now=now)
    assert len(heatbar.segments) == 6
    statuses = [seg["status"] for seg in heatbar.segments]
    assert statuses == ["good", "good", "poor", "good", "poor", "good"]
    assert heatbar.good_count == 4
    assert heatbar.score_percent == 67
    assert heatbar.headline_text == "67% FAVORABLE WINDOW"
    assert "–" in heatbar.window_text
    assert not heatbar.grab().toImage().isNull()

    # Empty and all-poor inputs stay crash-free and honest.
    heatbar.set_periods([], "UTC", preset=preset, now=now)
    assert heatbar.score_percent is None and heatbar.segments == []
    assert not heatbar.grab().toImage().isNull()
    poor = [local_hour_period(18, 12, pop=95, wind=30)]
    heatbar.set_periods(poor, "America/Denver", preset=preset, now=now)
    assert heatbar.headline_text == "NO FAVORABLE WINDOW" and heatbar.window_text == ""
    assert not heatbar.grab().toImage().isNull()


def test_compact_spline_chart_paints_with_hover_and_gaps(app):
    from mist_weather.ui.widgets import SplineForecastChart

    bundle = sample_weather_bundle()
    periods = sorted(bundle.snapshot.hourly, key=lambda p: p.start)[:48]
    chart = SplineForecastChart()
    chart.resize(290, 132)
    chart.set_periods(periods, "America/Denver", temperature_unit="F")
    assert chart.period_count() == len(periods)
    assert chart.missing_pop_count >= 1
    image = chart.grab().toImage()
    assert not image.isNull()
    # Hover crosshair path is exercised through the same index lookup used by mouseMoveEvent.
    idx = chart.index_at(chart.width() / 2.0)
    assert 0 <= idx < len(periods)
    chart.hover_index = idx
    chart.update()
    flush(app)
    assert not chart.grab().toImage().isNull()
    chart.leaveEvent(None)
    assert chart.hover_index == -1
    chart.set_periods([], "UTC")
    assert not chart.grab().toImage().isNull()


def test_today_compact_rail_mode_renders_and_accepts_tactical_feeds(app, tmp_path):
    from mist_weather.contracts import SpcLocationRisk, StormCellTrack
    from mist_weather.ui.widgets import DryWindowHeatbar, SpcRiskPill, SplineForecastChart, StormCellPill

    state = make_sample_state(tmp_path)
    workspace = TodayWorkspace(state, compact=True)
    workspace.resize(300, 900)
    workspace.show()
    flush(app)

    assert workspace.compact is True
    assert workspace.place_combo is not None
    assert workspace.findChild(QLabel, "currentTemp").text() == "68°"
    assert "Cedar Valley" in workspace.findChild(QLabel, "currentLocation").text()
    assert workspace.findChild(QLabel, "dryWindowHeadline").text()
    heatbar = workspace.findChild(DryWindowHeatbar, "dryWindowHeatbar")
    assert heatbar is not None and workspace.heatbar is heatbar
    assert heatbar.segments and workspace.findChild(QLabel, "dryWindowDetail").text()
    spline = workspace.findChild(SplineForecastChart, "compactSplineChart")
    assert spline is not None and workspace.spline_chart is spline
    assert spline.period_count() > 0
    assert not workspace.grab().toImage().isNull()

    # Tactical feeds before/after rebuild stay wired to the pills.
    spc_pill = workspace.findChild(SpcRiskPill, "spcRiskPill")
    cell_pill = workspace.findChild(StormCellPill, "stormCellPill")
    assert spc_pill is not None and spc_pill.isHidden()
    assert cell_pill is not None and cell_pill.isHidden()
    workspace.set_spc_risk(SpcLocationRisk(day1_label="ENH", day1_rank=4))
    cell = StormCellTrack(cell_id="KFTG-04", centroid_lat=39.5, centroid_lon=-104.5,
                          peak_dbz=64.0, echo_top_km=12.4, speed_mph=28.0, heading_deg=135.0,
                          eta_minutes=22.0, closest_approach_nm=14.0)
    workspace.set_approaching_cell(cell)
    assert not workspace.spc_pill.isHidden()
    assert workspace.spc_pill.text() == "SPC DAY 1 · ENH"
    assert not workspace.cell_pill.isHidden()
    assert workspace.cell_pill.text() == "CELL KFTG-04 · 64 dBZ · ETA 22m"

    # A rebuild (e.g. refresh) must reapply the stored tactical feeds.
    workspace.refresh()
    flush(app)
    assert workspace.spc_pill is not None and workspace.spc_pill.text() == "SPC DAY 1 · ENH"
    assert workspace.cell_pill is not None and not workspace.cell_pill.isHidden()
    assert workspace.heatbar is not None and workspace.heatbar.segments
    assert not workspace.grab().toImage().isNull()

    # Narrow width stress paint: never throws or collapses to a null image.
    workspace.resize(260, 700)
    flush(app)
    assert not workspace.grab().toImage().isNull()


def test_compact_rail_shows_active_alert_minimap_and_handles_no_snapshot(app, tmp_path):
    from mist_weather.ui.widgets import AlertMiniMap

    state = make_sample_state(tmp_path)
    now = utcnow()
    alert = OfficialAlert(
        id="urn:test-watch", event="Severe Thunderstorm Watch", source_id="urn:test-watch",
        expires=now + timedelta(hours=3, minutes=42),
        geometry={"type": "Polygon", "coordinates": [[
            [-105.2, 39.6], [-104.8, 39.6], [-104.8, 39.9], [-105.2, 39.9], [-105.2, 39.6],
        ]]},
        area_desc="Denver County",
    )
    state.alerts = AlertFeed(state="active", alerts=[alert], fetched_at=now, valid_at=now, detail="1 active alert")
    workspace = TodayWorkspace(state, compact=True)
    workspace.resize(300, 900)
    workspace.show()
    flush(app)
    minimap = workspace.findChild(AlertMiniMap, "alertMiniMap")
    assert minimap is not None and minimap.has_geometry and minimap.rings
    assert workspace.alert_minimap is minimap
    labels = [w.text() for w in workspace.findChildren(QLabel)]
    assert any("SEVERE THUNDERSTORM WATCH" in text for text in labels)
    assert any("remaining" in text for text in labels)
    assert not workspace.grab().toImage().isNull()

    # Compact mode with no snapshot keeps a clean placeholder, never stale data.
    empty_state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    empty_state.snapshot = None
    empty_state.alerts = None
    empty_state.weather_loading = False
    empty_state.weather_error = ""
    empty = TodayWorkspace(empty_state, compact=True)
    empty.resize(300, 700)
    empty.show()
    flush(app)
    assert empty.findChild(QLabel, "emptyStateTitle") is not None
    assert empty.findChild(QLabel, "currentTemp") is None
    assert not empty.grab().toImage().isNull()


def test_full_today_exposes_spc_and_cell_pills_and_daily_range_bars(app, tmp_path):
    from mist_weather.contracts import SpcLocationRisk, StormCellTrack
    from mist_weather.ui.widgets import SpcRiskPill, StormCellPill, TempRangeBar

    state = make_sample_state(tmp_path)
    workspace = make_workspace(app, state)
    assert workspace.findChild(SpcRiskPill, "spcRiskPill") is not None
    assert workspace.findChild(StormCellPill, "stormCellPill") is not None
    assert workspace.findChildren(TempRangeBar, "dailyTempRange")
    workspace.set_spc_risk(SpcLocationRisk(day1_label="MRGL", day1_rank=2))
    workspace.set_approaching_cell(StormCellTrack(cell_id="KFTG-01", peak_dbz=58.0, eta_minutes=40.0))
    assert workspace.spc_pill is not None and workspace.spc_pill.text() == "SPC DAY 1 · MRGL"
    assert workspace.cell_pill is not None and "ETA 40m" in workspace.cell_pill.text()
    workspace.set_spc_risk(None)
    workspace.set_approaching_cell(None)
    assert workspace.spc_pill.isHidden() and workspace.cell_pill.isHidden()
    assert not workspace.grab().toImage().isNull()
