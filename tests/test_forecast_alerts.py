"""Forecast notice engine: deterministic rules, honesty, dedupe and config."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from mist_weather.analysis.forecast_alerts import (
    NOT_OFFICIAL,
    RAIN_POP_THRESHOLD,
    ForecastNoticeTracker,
    forecast_notices,
    new_notices,
)
from mist_weather.config import config_from_dict, config_to_dict
from mist_weather.contracts import (
    AppConfig,
    DataProvenance,
    ForecastNotice,
    HourlyPeriod,
    Observation,
    Place,
    WeatherSnapshot,
)

UTC = ZoneInfo("UTC")
NY = ZoneInfo("America/New_York")
PLACE = Place("denver-co", "Denver", "CO", 39.7392, -104.9903, "America/New_York")


def _period(start_utc: datetime, *, temp=70.0, pop=0.0, wind=5.0, gust=None, text="Sunny"):
    return HourlyPeriod(
        start=start_utc,
        end=start_utc + timedelta(hours=1),
        temperature_f=temp,
        pop_percent=pop,
        wind_speed_mph=wind,
        wind_gust_mph=gust,
        short_forecast=text,
        source_id=f"test-hourly:{start_utc.isoformat()}",
    )


def _snapshot(hourly, *, now_utc, mode="live", current=None, place=PLACE, tz="America/New_York"):
    return WeatherSnapshot(
        location=place,
        timezone=tz,
        mode=mode,
        hourly=list(hourly),
        current=current,
        fetched_at=now_utc,
        provenance=[
            DataProvenance(
                source_id="nws", source="National Weather Service", product="Hourly forecast",
                coverage="Test", units="imperial", valid_time=now_utc, fetch_time=now_utc,
                mode="live",
            )
        ],
    )


def _now():
    # 10:00 local (America/New_York) on 2026-06-18 = 14:00 UTC.
    return datetime(2026, 6, 18, 14, 0, tzinfo=UTC)


def _local_hour(now_utc, offset_hours):
    return (now_utc + timedelta(hours=offset_hours)).replace(minute=0, second=0, microsecond=0)


def test_rain_onset_dry_to_wet_uses_local_time_and_caveat():
    now = _now()
    hourly = [
        _period(_local_hour(now, 0), pop=10.0),
        _period(_local_hour(now, 1), pop=15.0),
        _period(_local_hour(now, 2), pop=55.0),
        _period(_local_hour(now, 3), pop=80.0),
    ]
    notices = forecast_notices(_snapshot(hourly, now_utc=now), now=now)
    rain = [n for n in notices if n.kind == "rain_onset"]
    assert len(rain) == 1
    n = rain[0]
    # 14:00 UTC + 2 h = 16:00 UTC = 12 PM in New York.
    assert "12 PM" in n.headline
    assert "Denver, CO" in n.headline
    assert "55%" in n.detail
    assert NOT_OFFICIAL in n.detail
    assert n.place_id == "denver-co"
    assert n.place_name == "Denver, CO"
    assert n.valid_time == _local_hour(now, 2)
    assert n.mode == "live"
    assert n.severity == "caution"
    assert n.key.startswith("denver-co:rain_onset:")
    assert n.source.startswith("test-hourly:")


def test_rain_already_falling_does_not_emit_onset():
    now = _now()
    hourly = [_period(_local_hour(now, h), pop=pop) for h, pop in enumerate([70.0, 80.0, 90.0])]
    notices = forecast_notices(_snapshot(hourly, now_utc=now), now=now)
    assert [n for n in notices if n.kind == "rain_onset"] == []


def test_missing_current_or_future_rain_chance_is_not_dry_or_zero():
    now = _now()
    # Missing current rain chance: cannot prove it is dry now.
    hourly = [_period(_local_hour(now, 0), pop=None), _period(_local_hour(now, 1), pop=80.0)]
    assert [n for n in forecast_notices(_snapshot(hourly, now_utc=now), now=now) if n.kind == "rain_onset"] == []
    # Dry current, a missing middle hour, then rain: the missing hour is skipped,
    # not treated as dry or as zero.
    hourly = [
        _period(_local_hour(now, 0), pop=5.0),
        _period(_local_hour(now, 1), pop=None),
        _period(_local_hour(now, 2), pop=75.0),
    ]
    rain = [n for n in forecast_notices(_snapshot(hourly, now_utc=now), now=now) if n.kind == "rain_onset"]
    assert len(rain) == 1 and rain[0].valid_time == _local_hour(now, 2)
    assert "75%" in rain[0].detail


def test_rain_threshold_boundary_and_horizon():
    now = _now()
    at_threshold = [
        _period(_local_hour(now, 0), pop=0.0),
        _period(_local_hour(now, 1), pop=RAIN_POP_THRESHOLD),
    ]
    assert any(n.kind == "rain_onset" for n in forecast_notices(_snapshot(at_threshold, now_utc=now), now=now))
    just_below = [
        _period(_local_hour(now, 0), pop=0.0),
        _period(_local_hour(now, 1), pop=RAIN_POP_THRESHOLD - 1.0),
    ]
    assert not any(n.kind == "rain_onset" for n in forecast_notices(_snapshot(just_below, now_utc=now), now=now))
    # Rain only 20 hours out is outside the 12-hour horizon.
    far = [_period(_local_hour(now, 0), pop=0.0), _period(_local_hour(now, 20), pop=95.0)]
    assert not any(n.kind == "rain_onset" for n in forecast_notices(_snapshot(far, now_utc=now), now=now))


def test_wind_shift_from_strong_gust_or_sustained_rise():
    now = _now()
    hourly = [
        _period(_local_hour(now, 0), wind=6.0, gust=10.0),
        _period(_local_hour(now, 1), wind=8.0, gust=12.0),
        _period(_local_hour(now, 2), wind=14.0, gust=28.0),
    ]
    wind = [n for n in forecast_notices(_snapshot(hourly, now_utc=now), now=now) if n.kind == "wind_shift"]
    assert len(wind) == 1
    n = wind[0]
    assert "12 PM" in n.headline and "gust" in n.headline.lower()
    assert "28 mph" in n.detail and "14 mph" in n.detail
    assert NOT_OFFICIAL in n.detail
    # A sustained rise without a 25 mph gust still counts (+10 mph to >= 15 mph).
    rise = [
        _period(_local_hour(now, 0), wind=5.0, gust=8.0),
        _period(_local_hour(now, 1), wind=17.0, gust=20.0),
    ]
    wind2 = [n for n in forecast_notices(_snapshot(rise, now_utc=now), now=now) if n.kind == "wind_shift"]
    assert len(wind2) == 1 and "17 mph" in wind2[0].detail
    # Calm forecast: no wind notice.
    calm = [_period(_local_hour(now, h), wind=4.0, gust=7.0) for h in range(4)]
    assert not any(n.kind == "wind_shift" for n in forecast_notices(_snapshot(calm, now_utc=now), now=now))


def test_temperature_drop_and_freeze_notices():
    now = _now()
    hourly = [
        _period(_local_hour(now, 0), temp=78.0),
        _period(_local_hour(now, 1), temp=74.0),
        _period(_local_hour(now, 3), temp=60.0),
        _period(_local_hour(now, 8), temp=30.0),
    ]
    temps = [n for n in forecast_notices(_snapshot(hourly, now_utc=now), now=now)
             if n.kind == "temperature_drop"]
    assert len(temps) == 2
    drop = next(n for n in temps if "dropping" in n.headline)
    freeze = next(n for n in temps if "freezing" in n.headline)
    assert "60°F" in drop.headline and "78°F" in drop.detail
    assert "freezing" in freeze.headline and "30°F" in freeze.detail
    assert freeze.severity == "caution" and drop.severity == "info"
    assert all(NOT_OFFICIAL in n.detail for n in temps)
    assert drop.key != freeze.key
    # A 10-degree change is not a notice.
    mild = [_period(_local_hour(now, 0), temp=70.0), _period(_local_hour(now, 3), temp=60.0)]
    assert not any(n.kind == "temperature_drop" for n in forecast_notices(_snapshot(mild, now_utc=now), now=now))


def test_storm_risk_from_text_or_combo_never_calls_it_a_warning():
    now = _now()
    text = [
        _period(_local_hour(now, 0), text="Sunny", pop=0.0, gust=5.0),
        _period(_local_hour(now, 2), text="Scattered thunder in the area", pop=20.0, gust=10.0),
    ]
    storms = [n for n in forecast_notices(_snapshot(text, now_utc=now), now=now) if n.kind == "storm_risk"]
    assert len(storms) == 1
    assert "Thunderstorms mentioned" in storms[0].headline
    assert "not an official warning" in storms[0].detail.lower()
    combo = [
        _period(_local_hour(now, 0), text="Sunny", pop=10.0, gust=5.0),
        _period(_local_hour(now, 2), text="Showers", pop=70.0, gust=35.0),
    ]
    storms2 = [n for n in forecast_notices(_snapshot(combo, now_utc=now), now=now) if n.kind == "storm_risk"]
    assert len(storms2) == 1 and "Stormy conditions" in storms2[0].headline
    # Rain and gust below the combo thresholds: no storm notice.
    quiet = [_period(_local_hour(now, 2), text="Showers", pop=50.0, gust=20.0)]
    assert not any(n.kind == "storm_risk" for n in forecast_notices(_snapshot(quiet, now_utc=now), now=now))


def test_sample_and_replay_data_never_produce_current_notices():
    now = _now()
    hourly = [_period(_local_hour(now, h), pop=pop) for h, pop in enumerate([5.0, 90.0, 90.0])]
    assert forecast_notices(_snapshot(hourly, now_utc=now, mode="sample"), now=now) == []
    assert forecast_notices(_snapshot(hourly, now_utc=now, mode="replay"), now=now) == []
    sample_place = Place("sample-cedar-valley", "Cedar Valley", "CO", 39.0, -105.0, "America/Denver", "sample", True)
    assert forecast_notices(_snapshot(hourly, now_utc=now, place=sample_place), now=now) == []
    # A provenance entry marked replay also blocks notices.
    snap = _snapshot(hourly, now_utc=now)
    snap.provenance = [DataProvenance("x", "Archive", "Forecast", "Test", "imperial", now, now, mode="replay")]
    assert forecast_notices(snap, now=now) == []
    # Cached live-location forecast may still notify (mode is explicit).
    cached = _snapshot(hourly, now_utc=now, mode="cached")
    assert any(n.kind == "rain_onset" for n in forecast_notices(cached, now=now))


def test_sorted_by_valid_time_and_capped():
    now = _now()
    hourly = [
        _period(_local_hour(now, 0), temp=80.0, pop=5.0, wind=5.0, gust=5.0, text="Sunny"),
        _period(_local_hour(now, 1), temp=70.0, pop=60.0, wind=20.0, gust=30.0, text="Thunder"),
        _period(_local_hour(now, 2), temp=55.0, pop=70.0, wind=20.0, gust=30.0, text="Showers"),
        _period(_local_hour(now, 5), temp=30.0, pop=70.0, wind=20.0, gust=30.0, text="Snow"),
    ]
    notices = forecast_notices(_snapshot(hourly, now_utc=now), now=now)
    assert len(notices) == 3
    times = [n.valid_time for n in notices]
    assert times == sorted(times)
    assert len({n.key for n in notices}) == 3


def test_config_toggles_and_plain_dict_config():
    now = _now()
    hourly = [
        _period(_local_hour(now, 0), temp=80.0, pop=5.0, wind=5.0, gust=5.0, text="Sunny"),
        _period(_local_hour(now, 1), temp=58.0, pop=80.0, wind=20.0, gust=30.0, text="Thunder"),
    ]
    snap = _snapshot(hourly, now_utc=now)
    # Four rules fire on this forecast but only MAX_NOTICES (3) are reported;
    # alphabetical key order inside the same valid hour keeps rain, storm, temp.
    kinds = {n.kind for n in forecast_notices(snap, now=now)}
    assert {"rain_onset", "temperature_drop", "storm_risk"} <= kinds
    assert forecast_notices(snap, now=now, config={"notify_forecast": False}) == []
    only_wind = forecast_notices(snap, now=now, config=SimpleNamespace(
        notify_forecast=True, notify_forecast_rain=False, notify_forecast_wind=True,
        notify_forecast_temp=False, notify_forecast_storm=False,
    ))
    assert [n.kind for n in only_wind] == ["wind_shift"]
    no_temp = forecast_notices(snap, now=now, config=AppConfig(
        notify_forecast_rain=False, notify_forecast_wind=False, notify_forecast_storm=False,
        notify_forecast_temp=False,
    ))
    assert no_temp == []


def test_malformed_input_does_not_crash():
    now = _now()
    assert forecast_notices(None, now=now) == []
    junk = SimpleNamespace(location=PLACE, timezone="Not/AZone", mode="live", hourly=[object(), None],
                           provenance=None, fetched_at=None, current=None)
    assert forecast_notices(junk, now=now) == []
    # Naive datetimes and non-numeric values are skipped, never guessed.
    naive = _snapshot([_period(datetime(2026, 6, 18, 15, 0), pop="bad")], now_utc=now)
    assert forecast_notices(naive, now=now) == []


def test_tracker_dedupes_expires_and_keeps_places_apart():
    now = _now()
    key = "denver-co:rain_onset:onset:20260618T16"
    notice = ForecastNotice(key=key, kind="rain_onset", headline="Rain", detail=NOT_OFFICIAL,
                            place_id="denver-co", valid_time=_local_hour(now, 2))
    tracker = ForecastNoticeTracker()
    assert tracker.new_notices([notice], now=now) == [notice]
    # Same refresh again: quiet.
    assert tracker.new_notices([notice], now=now + timedelta(minutes=10)) == []
    # A new forecast time is a new key: notify again.
    changed = ForecastNotice(key="denver-co:rain_onset:onset:20260618T17", kind="rain_onset",
                            headline="Rain later", detail=NOT_OFFICIAL, place_id="denver-co",
                            valid_time=_local_hour(now, 3))
    assert tracker.new_notices([changed], now=now) == [changed]
    # Another place is independent.
    other = ForecastNotice(key="seattle-wa:rain_onset:onset:20260618T18", kind="rain_onset",
                           headline="Rain", detail=NOT_OFFICIAL, place_id="seattle-wa",
                           valid_time=_local_hour(now, 4))
    assert tracker.new_notices([other], now=now) == [other]
    # After the TTL window, the same key may notify again.
    later = now + timedelta(hours=7)
    notice_late = ForecastNotice(key=key, kind="rain_onset", headline="Rain", detail=NOT_OFFICIAL,
                                 place_id="denver-co", valid_time=later + timedelta(hours=2))
    assert tracker.new_notices([notice_late], now=later) == [notice_late]
    # A notice whose forecast hour has passed is stale and skipped.
    stale = ForecastNotice(key="denver-co:rain_onset:old:1", kind="rain_onset", headline="Old",
                           detail=NOT_OFFICIAL, place_id="denver-co",
                           valid_time=now - timedelta(hours=3))
    assert tracker.new_notices([stale], now=now) == []
    # Forget one place leaves the rest.
    tracker.forget_place("denver-co")
    assert all(not k.startswith("denver-co:") for k in tracker._seen)
    tracker.reset()
    assert tracker.seen_count() == 0


def test_new_notices_pure_helper():
    a = ForecastNotice(key="a", kind="rain_onset", headline="A", detail="")
    b = ForecastNotice(key="b", kind="rain_onset", headline="B", detail="")
    assert new_notices({"a"}, [a, b]) == [b]
    assert new_notices(None, [a, a]) == [a]
    assert new_notices({"a", "b"}, None) == []


def test_config_round_trip_keeps_forecast_notice_fields():
    cfg = AppConfig(notify_forecast=False, notify_forecast_rain=False, notify_forecast_wind=True,
                    notify_forecast_temp=False, notify_forecast_storm=False)
    again = config_from_dict(config_to_dict(cfg))
    assert again.notify_forecast is False
    assert again.notify_forecast_rain is False
    assert again.notify_forecast_wind is True
    assert again.notify_forecast_temp is False
    assert again.notify_forecast_storm is False
    # Old config without the new keys defaults to on.
    old = config_from_dict({"version": 2, "saved_locations": []})
    assert old.notify_forecast is True
    assert old.notify_forecast_rain is True
    assert old.notify_forecast_wind is True
    assert old.notify_forecast_temp is True
    assert old.notify_forecast_storm is True
