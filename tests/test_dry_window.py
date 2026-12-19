"""Deterministic dry-window rules: gaps, ranking, ties, afternoon rollover."""
from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from mist_weather.analysis.dry_window import find_driest_two_hour_window
from mist_weather.contracts import HourlyPeriod
from mist_weather.util import iso_utc

TZ = ZoneInfo("America/Denver")


def _periods(day: date, pops: dict[int, float | None], *, hours: range = range(12, 18)) -> list[HourlyPeriod]:
    out = []
    for h in hours:
        start_local = datetime(day.year, day.month, day.day, h, 0, tzinfo=TZ)
        out.append(
            HourlyPeriod(
                start=start_local.astimezone(ZoneInfo("UTC")),
                end=(start_local + timedelta(hours=1)).astimezone(ZoneInfo("UTC")),
                temperature_f=72.0,
                pop_percent=pops.get(h, 0.0) if h in pops else pops.get(h),
                short_forecast=f"Hour {h}",
                source_id=f"test-hourly:{start_local.isoformat()}",
            )
        )
    return out


def _now_local(y, m, d, hh, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=TZ).astimezone(ZoneInfo("UTC"))


def test_best_window_ranking_and_caveat():
    day = date(2026, 6, 18)
    pops = {12: 20, 13: 25, 14: 10, 15: 5, 16: 40, 17: 35}
    hourly = _periods(day, pops)
    r = find_driest_two_hour_window(hourly, "Cedar Valley, CO", "America/Denver", now=_now_local(2026, 6, 18, 12, 5),
                                    source_url="https://api.weather.gov/example")
    assert r.status == "best"
    assert r.best is not None
    assert (r.best.start_local.hour, r.best.end_local.hour) == (14, 16)
    assert r.best.pop_first == 10 and r.best.pop_second == 5
    assert r.best.max_pop == 10 and r.best.mean_pop == 7.5
    assert len(r.candidates) == 5  # every complete 2-hour pair inside 12-6 PM
    assert "Lowest forecast rain chance" in r.headline
    assert "2:00 PM–4:00 PM" in r.headline
    assert "not a guarantee" in r.explanation.lower()
    # No invented two-hour probability: only the two hourly values appear as percentages.
    assert "10% at 2 PM" in r.explanation and "5% at 3 PM" in r.explanation
    assert len(r.used_period_keys) == 2
    assert r.source_url == "https://api.weather.gov/example"


def test_missing_hour_is_omitted_not_zero():
    day = date(2026, 6, 18)
    # 2 PM (14:00) has no rain-chance value. Windows touching it cannot be compared.
    pops = {12: 20, 13: 20, 14: None, 15: 5, 16: 10, 17: 50}
    hourly = _periods(day, pops)
    r = find_driest_two_hour_window(hourly, "Cedar Valley, CO", "America/Denver", now=_now_local(2026, 6, 18, 11, 0))
    assert r.status == "best"
    assert r.best is not None
    # If the missing 2 PM value were treated as 0%, 1-3 PM (20, 0) and 2-4 PM (0, 5)
    # would wrongly beat the real 3-5 PM window (5, 10). The correct winner is 3-5 PM.
    assert (r.best.start_local.hour, r.best.end_local.hour) == (15, 17)
    assert r.best.pop_first == 5 and r.best.pop_second == 10
    missing_labels = {o.label for o in r.omitted if "missing" in o.reason}
    # 2 PM is the missing period; 1 PM is also omitted because its only window needs 2 PM.
    assert {"1 PM–2 PM", "2 PM–3 PM"} <= missing_labels
    assert {c.start_local.hour for c in r.candidates} == {12, 15, 16}
    assert "missing" in r.explanation.lower()


def test_tie_on_max_and_mean_picks_earliest():
    day = date(2026, 6, 18)
    pops = {12: 10, 13: 10, 14: 20, 15: 20, 16: 40, 17: 40}
    hourly = _periods(day, pops)
    r = find_driest_two_hour_window(hourly, "Cedar Valley, CO", "America/Denver", now=_now_local(2026, 6, 18, 11, 0))
    assert r.best is not None
    assert r.best.start_local.hour == 12
    tied = [c for c in r.candidates if c.max_pop == 10 and c.mean_pop == 10]
    assert [c.start_local.hour for c in tied] == [12]
    # Make a real two-way tie: 12-2 and 1-3 both max 20, mean 10.
    pops2 = {12: 20, 13: 0, 14: 20, 15: 30, 16: 30, 17: 30}
    r2 = find_driest_two_hour_window(_periods(day, pops2), "Cedar Valley, CO", "America/Denver",
                                     now=_now_local(2026, 6, 18, 11, 0))
    assert r2.best is not None and r2.best.start_local.hour == 12
    assert "earliest local start wins" in r2.explanation


def test_mean_breaks_a_max_tie():
    day = date(2026, 6, 18)
    pops = {12: 30, 13: 0, 14: 20, 15: 10, 16: 60, 17: 60}
    # 12-2: max 30, mean 15. 1-3: max 20, mean 10. 2-4: max 20, mean 15.
    # Both 1-3 and 2-4 tie on max 20; the lower mean (1-3) wins even though it is earlier too.
    r = find_driest_two_hour_window(_periods(day, pops), "Cedar Valley, CO", "America/Denver",
                                    now=_now_local(2026, 6, 18, 11, 0))
    assert r.best is not None and r.best.start_local.hour == 13
    assert r.best.max_pop == 20 and r.best.mean_pop == 10


def test_no_complete_window_when_all_pairs_are_incomplete():
    day = date(2026, 6, 18)
    hourly = [_periods(day, {12: 20})[0], _periods(day, {14: 10}, hours=range(14, 15))[0],
              _periods(day, {16: 5}, hours=range(16, 17))[0]]
    r = find_driest_two_hour_window(hourly, "Cedar Valley, CO", "America/Denver", now=_now_local(2026, 6, 18, 11, 0))
    assert r.status == "no_complete_window"
    assert r.best is None and r.candidates == []
    assert "No complete two-hour window" in r.headline
    assert "not treated as 0%" in r.explanation
    assert len(r.omitted) >= 4


def test_after_afternoon_uses_next_afternoon_and_says_so():
    today, tomorrow = date(2026, 6, 18), date(2026, 6, 19)
    hourly = _periods(today, {12: 20, 13: 20, 14: 90, 15: 90, 16: 90, 17: 90})
    hourly += _periods(tomorrow, {12: 10, 13: 20, 14: 5, 15: 10, 16: 60, 17: 70})
    r = find_driest_two_hour_window(hourly, "Cedar Valley, CO", "America/Denver", now=_now_local(2026, 6, 18, 18, 30))
    assert r.used_next_afternoon is True
    assert r.afternoon_date == tomorrow
    assert r.best is not None and (r.best.start_local.date(), r.best.start_local.hour) == (tomorrow, 14)
    assert "has passed" in r.explanation and "next afternoon" in r.explanation.lower()
    assert "not a guarantee" in r.explanation.lower()


def test_during_afternoon_ignores_windows_that_already_started():
    day = date(2026, 6, 18)
    pops = {12: 0, 13: 0, 14: 50, 15: 50, 16: 10, 17: 10}
    hourly = _periods(day, pops)
    r = find_driest_two_hour_window(hourly, "Cedar Valley, CO", "America/Denver", now=_now_local(2026, 6, 18, 14, 30))
    assert r.used_next_afternoon is False
    assert r.best is not None and (r.best.start_local.hour, r.best.end_local.hour) == (16, 18)
    assert {c.start_local.hour for c in r.candidates} == {14, 15, 16}


def test_no_afternoon_data_after_rollover():
    day = date(2026, 6, 18)
    r = find_driest_two_hour_window(_periods(day, {12: 10}), "Cedar Valley, CO", "America/Denver",
                                    now=_now_local(2026, 6, 18, 19, 0))
    assert r.status == "no_afternoon_data"
    assert r.afternoon_date is None and r.best is None
    assert "has passed" in r.explanation


def test_missing_pop_value_is_not_zero():
    day = date(2026, 6, 18)
    pops = {12: None, 13: 5, 14: 5, 15: 10, 16: 70, 17: 70}
    r = find_driest_two_hour_window(_periods(day, pops), "Cedar Valley, CO", "America/Denver",
                                    now=_now_local(2026, 6, 18, 11, 0))
    # 12-2 cannot be compared; 1-3 PM (5, 10) wins over 2-4 PM (10, 70).
    assert r.best is not None and r.best.start_local.hour == 13
    assert any("rain chance missing" in o.reason for o in r.omitted)
    assert r.candidates[0].max_pop != 0


def test_used_period_keys_are_utc_iso():
    day = date(2026, 6, 18)
    r = find_driest_two_hour_window(_periods(day, {12: 20, 13: 20, 14: 5, 15: 10, 16: 60, 17: 70}),
                                    "Cedar Valley, CO", "America/Denver", now=_now_local(2026, 6, 18, 11, 0))
    assert r.used_period_keys == ["2026-06-18T20:00:00Z", "2026-06-18T21:00:00Z"]
