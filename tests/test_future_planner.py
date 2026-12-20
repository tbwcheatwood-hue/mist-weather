"""Future-day outdoor planner: solver rules and Today UI day selector."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from datetime import date, datetime, timedelta  # noqa: E402
from zoneinfo import ZoneInfo  # noqa: E402

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox  # noqa: E402

from mist_weather.analysis.dry_window import (  # noqa: E402
    PLANNER_END_HOUR,
    PLANNER_START_HOUR,
    available_forecast_days,
    find_window_for_day,
)
from mist_weather.contracts import DryWindowPreset, HourlyPeriod  # noqa: E402
from mist_weather.providers.fixtures import sample_weather_bundle  # noqa: E402
from mist_weather.providers.places import SAMPLE_PLACE  # noqa: E402
from mist_weather.state import AppState  # noqa: E402
from mist_weather.ui.theme import apply_theme  # noqa: E402
from mist_weather.ui.today import TodayWorkspace  # noqa: E402
from mist_weather.ui.widgets import DryWindowHeatbar  # noqa: E402
from mist_weather.util import to_utc  # noqa: E402

TZ = ZoneInfo("America/Denver")
UTC = ZoneInfo("UTC")


def _now_local(y, m, d, hh, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=TZ).astimezone(UTC)


def _day_periods(
    day: date,
    specs: dict[int, dict],
    *,
    hours: range = range(PLANNER_START_HOUR, PLANNER_END_HOUR),
) -> list[HourlyPeriod]:
    out = []
    for h in hours:
        spec = specs.get(h, {})
        if spec.get("skip"):
            continue
        start_local = datetime(day.year, day.month, day.day, h, 0, tzinfo=TZ)
        out.append(HourlyPeriod(
            start=start_local.astimezone(UTC),
            end=(start_local + timedelta(hours=1)).astimezone(UTC),
            temperature_f=spec.get("temp", 70.0),
            pop_percent=spec.get("pop", 10.0),
            wind_speed_mph=spec.get("wind", 5.0),
            wind_gust_mph=spec.get("gust"),
            short_forecast="Test",
            source_id=f"test:{day.isoformat()}-{h}",
        ))
    return out


def _three_day_hourly(today: date, *, tomorrow_specs: dict[int, dict] | None = None) -> list[HourlyPeriod]:
    hourly: list[HourlyPeriod] = []
    # Today: wet all day so tomorrow should win whenever asked for.
    hourly += _day_periods(today, {h: {"pop": 80} for h in range(PLANNER_START_HOUR, PLANNER_END_HOUR)})
    specs = tomorrow_specs if tomorrow_specs is not None else {
        h: {"pop": 40} for h in range(PLANNER_START_HOUR, PLANNER_END_HOUR)
    }
    if tomorrow_specs is None:
        specs = dict(specs)
        specs[9] = {"pop": 5}
        specs[10] = {"pop": 5}
    hourly += _day_periods(today + timedelta(days=1), specs)
    day3 = today + timedelta(days=2)
    hourly += _day_periods(day3, {h: {"pop": 60} for h in range(PLANNER_START_HOUR, PLANNER_END_HOUR)})
    return hourly


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------
def test_planner_picks_best_window_on_tomorrow_and_says_which_day():
    today = date(2026, 6, 18)
    tomorrow = today + timedelta(days=1)
    hourly = _three_day_hourly(today)
    now = _now_local(2026, 6, 18, 11, 0)
    preset = DryWindowPreset("Yard / Mowing", max_precip_prob=20, max_wind_mph=15,
                             min_temp_f=50, max_temp_f=95, min_duration_hours=2)
    r = find_window_for_day(hourly, "Cedar Valley, CO", "America/Denver", now=now,
                            day_offset=1, preset=preset)
    assert r.status == "best" and r.best is not None
    assert r.forecast_covers_day is True
    assert r.day_offset == 1 and r.target_date == tomorrow
    assert r.relative_day_label == "Tomorrow"
    assert r.best.start_local.date() == tomorrow
    assert (r.best.start_local.hour, r.best.end_local.hour) == (9, 11)
    assert r.best.max_pop == 5
    assert "Forecast for" in r.headline and "Tomorrow" in r.headline
    assert "9:00 AM–11:00 AM" in r.headline
    assert "not a guarantee" in r.explanation.lower()
    assert len(r.used_period_keys) == 2
    assert "2026-06-19" in r.used_period_keys[0]


def test_planner_omits_missing_hours_on_future_day_and_never_uses_zero():
    today = date(2026, 6, 18)
    tomorrow = today + timedelta(days=1)
    specs: dict[int, dict] = {}
    for h in range(PLANNER_START_HOUR, PLANNER_END_HOUR):
        specs[h] = {"pop": 30}
    specs[10] = {"skip": True}  # 10 AM period missing entirely
    specs[9] = {"pop": 5}
    specs[11] = {"pop": 5}
    specs[12] = {"pop": 5}
    hourly = _three_day_hourly(today, tomorrow_specs=specs)
    now = _now_local(2026, 6, 18, 11, 0)
    r = find_window_for_day(hourly, "Cedar Valley, CO", "America/Denver", now=now, day_offset=1)
    assert r.status == "best" and r.best is not None
    # 9-11 needs the missing 10 AM; 11-1 (5,5) is the honest winner.
    assert r.best.start_local.date() == tomorrow
    assert (r.best.start_local.hour, r.best.end_local.hour) == (11, 13)
    reasons = " | ".join(f"{o.label} ({o.reason})" for o in r.omitted)
    assert "10 AM–11 AM (hourly period missing from the forecast feed)" in reasons
    assert "9 AM–10 AM (cannot compare: missing period for hour 10:00)" in reasons
    assert "not a guarantee" in r.explanation.lower()


def test_planner_out_of_range_day_reports_not_covered_without_inventing_window():
    today = date(2026, 6, 18)
    hourly = _three_day_hourly(today)
    now = _now_local(2026, 6, 18, 11, 0)
    r = find_window_for_day(hourly, "Cedar Valley, CO", "America/Denver", now=now, day_offset=5)
    assert r.status == "day_not_covered"
    assert r.best is None and r.candidates == []
    assert r.forecast_covers_day is False
    assert r.target_date == today + timedelta(days=5)
    assert "Forecast does not cover" in r.headline
    assert "does not include" in r.explanation and "does not invent" in r.explanation
    assert "through" in r.explanation


def test_planner_preset_limits_and_missing_wind_reject_on_future_day():
    today = date(2026, 6, 18)
    tomorrow = today + timedelta(days=1)
    specs: dict[int, dict] = {}
    for h in range(PLANNER_START_HOUR, PLANNER_END_HOUR):
        specs[h] = {"pop": 10, "wind": 5, "temp": 70}
    # 9-11: too cold; 11-13: calm; 13-15: wind gust over limit; 15-17: missing wind.
    specs[9] = {"pop": 5, "wind": 5, "temp": 40}
    specs[10] = {"pop": 5, "wind": 5, "temp": 40}
    specs[11] = {"pop": 8, "wind": 5, "temp": 70}
    specs[12] = {"pop": 8, "wind": 5, "temp": 70}
    specs[13] = {"pop": 5, "wind": 5, "temp": 70, "gust": 35}
    specs[14] = {"pop": 5, "wind": 5, "temp": 70, "gust": 35}
    specs[15] = {"pop": 5, "wind": None, "temp": 70}
    specs[16] = {"pop": 5, "wind": None, "temp": 70}
    hourly = _three_day_hourly(today, tomorrow_specs=specs)
    now = _now_local(2026, 6, 18, 11, 0)
    preset = DryWindowPreset("Custom", max_precip_prob=20, max_wind_mph=15,
                             min_temp_f=50, max_temp_f=95, min_duration_hours=2)
    r = find_window_for_day(hourly, "Cedar Valley, CO", "America/Denver", now=now,
                            day_offset=1, preset=preset)
    assert r.status == "best" and r.best is not None
    assert r.best.start_local.date() == tomorrow
    assert (r.best.start_local.hour, r.best.end_local.hour) == (11, 13)
    reasons = " | ".join(reason for c in r.candidates for reason in c.rejections)
    assert "below 50°F" in reasons
    assert "wind 35 mph exceeds 15 mph" in reasons
    assert "wind speed missing" in reasons
    assert "does not meet Custom limits" in " | ".join(o.reason for o in r.omitted)


def test_planner_no_matching_window_on_future_day_is_honest():
    today = date(2026, 6, 18)
    tomorrow = today + timedelta(days=1)
    hourly = _three_day_hourly(today, tomorrow_specs={
        h: {"pop": 55, "wind": 5, "temp": 70} for h in range(PLANNER_START_HOUR, PLANNER_END_HOUR)
    })
    now = _now_local(2026, 6, 18, 11, 0)
    preset = DryWindowPreset("Dry limits", max_precip_prob=10, min_duration_hours=2)
    r = find_window_for_day(hourly, "Cedar Valley, CO", "America/Denver", now=now,
                            day_offset=1, preset=preset)
    assert r.status == "no_matching_window"
    assert r.best is None and r.candidates and all(not c.eligible for c in r.candidates)
    assert "Forecast for" in r.headline and "Tomorrow" in r.headline
    assert "None met all limits" in r.explanation
    assert r.target_date == tomorrow
    assert "not a guarantee" in r.explanation.lower()


def test_available_forecast_days_lists_today_tomorrow_and_later_days():
    today = date(2026, 6, 18)
    hourly = _three_day_hourly(today)
    now = _now_local(2026, 6, 18, 11, 0)
    choices = available_forecast_days(hourly, "America/Denver", now=now)
    assert [off for off, _d, _l in choices] == [0, 1, 2]
    assert [label for _o, _d, label in choices][:2] == ["Today", "Tomorrow"]
    assert choices[2][1] == today + timedelta(days=2)
    assert choices[2][2].startswith("Sat")
    # A feed with only today has only Today.
    only_today = _day_periods(today, {h: {"pop": 10} for h in range(12, 18)}, hours=range(12, 18))
    assert available_forecast_days(only_today, "America/Denver", now=now) == [(0, today, "Today")]


# ---------------------------------------------------------------------------
# Today UI day selector
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def app():
    application = QApplication.instance() or QApplication([])
    apply_theme(application)
    yield application


def flush(app, rounds: int = 3) -> None:
    for _ in range(rounds):
        app.processEvents()


def _sample_workspace(app, tmp_path):
    state = AppState(home=tmp_path, offline=True, place_id=SAMPLE_PLACE.id)
    bundle = sample_weather_bundle()
    state.place = bundle.snapshot.location
    state.snapshot = bundle.snapshot
    state.alerts = bundle.alerts
    state.weather_loading = False
    state.weather_error = ""
    workspace = TodayWorkspace(state)
    workspace.resize(1360, 900)
    workspace.show()
    flush(app)
    return state, workspace


def test_today_card_day_selector_switches_to_tomorrow(app, tmp_path):
    state, workspace = _sample_workspace(app, tmp_path)
    combo = workspace.dry_day_combo
    assert isinstance(combo, QComboBox)
    labels = [combo.itemText(i) for i in range(combo.count())]
    assert labels[0] == "Today"
    assert "Tomorrow" in labels, f"sample fixture should cover tomorrow, got {labels}"

    today_headline = workspace.dry_result_headline.text()
    today_result = workspace._dry_result
    assert today_result is not None and today_result.day_offset == 0
    assert today_result.best is not None

    idx = combo.findData(1)
    assert idx >= 0
    combo.setCurrentIndex(idx)
    flush(app)
    result = workspace._dry_result
    assert result is not None
    assert result.day_offset == 1 and result.forecast_covers_day is True
    assert result.best is not None and result.relative_day_label == "Tomorrow"
    headline = workspace.dry_result_headline.text()
    assert "Forecast for" in headline and "Tomorrow" in headline
    assert headline != today_headline
    assert "not a guarantee" in workspace.dry_result_detail.text().lower()
    tz = ZoneInfo(state.snapshot.timezone or state.snapshot.location.timezone)
    local_today = datetime.now(tz).date()
    target = local_today + timedelta(days=1)

    # Compact rail card has the same day selector and its heatbar shows the
    # selected future day's hours, not today's.
    compact = TodayWorkspace(state, compact=True)
    compact.resize(300, 900)
    compact.show()
    flush(app)
    ccombo = compact.dry_day_combo
    assert isinstance(ccombo, QComboBox) and ccombo.findData(1) >= 0
    ccombo.setCurrentIndex(ccombo.findData(1))
    flush(app)
    assert compact._dry_result.day_offset == 1
    heatbar = compact.findChild(DryWindowHeatbar, "dryWindowHeatbar")
    assert heatbar is not None and heatbar.segments
    seg_dates = {to_utc(seg["period"].start).astimezone(tz).date() for seg in heatbar.segments}
    assert seg_dates == {target}
    assert "Tomorrow" in compact.dry_result_headline.text()
    compact.close()

    # Back to Today restores the original result and headline.
    combo.setCurrentIndex(combo.findData(0))
    flush(app)
    assert workspace._dry_result.day_offset == 0
    assert workspace.dry_result_headline.text() == today_headline

    # Changing the preset keeps the selected future day.
    combo.setCurrentIndex(combo.findData(1))
    flush(app)
    workspace.dry_preset_combo.setCurrentText("Dog Walk")
    flush(app)
    assert workspace._dry_result.day_offset == 1
    assert "Dog Walk" in workspace._dry_result.headline

    # A new snapshot that does not cover the chosen day falls back to Today.
    state.snapshot = _snapshot_without_tomorrow(state.snapshot, local_today, tz)
    workspace.refresh()
    flush(app)
    assert workspace._dry_day_offset == 0
    assert workspace._dry_result.day_offset == 0
    # The rebuilt selector only offers Today.
    combo = workspace.dry_day_combo
    assert [combo.itemText(i) for i in range(combo.count())] == ["Today"]
    workspace.close()


def _snapshot_without_tomorrow(snapshot, local_today: date, tz):
    """Copy the sample snapshot and drop every period after today."""
    from dataclasses import replace

    cutoff = local_today + timedelta(days=1)
    kept = [
        p for p in (snapshot.hourly or [])
        if to_utc(p.start).astimezone(tz).date() < cutoff
    ]
    return replace(snapshot, hourly=kept)
