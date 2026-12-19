"""Official alert lifecycle tests. All inputs are local fixtures; no network."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mist_weather.analysis.alerts import (
    build_alert_feed,
    classify_lifecycle,
    parse_alert_feature,
    unavailable_alert_feed,
)

FIXTURES = Path(__file__).resolve().parents[1] / "mist_weather" / "data" / "fixtures"
NOW = datetime(2026, 6, 19, 1, 0, tzinfo=timezone.utc)  # 8:00 PM CDT, 18 Jun 2026


def load(name: str) -> dict:
    return json.loads((FIXTURES / f"alerts_{name}.json").read_text(encoding="utf-8"))


def features(name: str) -> list[dict]:
    return load(name)["features"]


def feed(name: str, **kwargs):
    kwargs.setdefault("now", NOW)
    kwargs.setdefault("fetched_at", NOW)
    return build_alert_feed(features(name), **kwargs)


def test_active_alert_keeps_geometry_authority_and_instructions():
    f = feed("active", url="https://api.weather.gov/alerts/active?point=35.3395,-97.4867")
    assert f.state == "active"
    current = f.current_alerts()
    assert len(current) == 1
    a = current[0]
    assert a.event == "Tornado Warning"
    assert a.lifecycle == "active"
    assert a.sender_name == "NWS Norman OK"
    assert a.severity == "Extreme"
    assert a.area_desc == "Cleveland, OK; McClain, OK"
    assert "TAKE COVER NOW" in a.instruction
    assert a.geometry is not None and a.geometry["type"] == "Polygon"
    assert a.url.startswith("https://api.weather.gov/alerts/")
    assert f.provenance.mode == "live"
    assert "1 active official alert" in f.detail
    assert "not an all-clear" not in f.detail


def test_empty_feed_says_no_active_alerts_returned_as_of_time():
    f = feed("empty")
    assert f.state == "none"
    assert f.current_alerts() == []
    assert f.detail.startswith("No active alerts returned for this location as of")
    assert "2026-06-19 01:00 UTC" in f.detail
    assert "unavailable" not in f.detail.lower()


def test_update_replaces_earlier_alert_and_is_current():
    f = feed("updated")
    assert f.state == "active"
    a = f.current_alerts()[0]
    assert a.message_type == "Update"
    assert a.lifecycle == "updated"
    assert a.references and "fixture-active-001" in a.references[0]["identifier"]
    assert a.geometry is not None
    assert "replaces the earlier warning" in a.description


def test_cancelled_alert_is_not_current_even_when_expiry_is_in_future():
    f = feed("cancel")
    assert f.state == "none"
    assert f.current_alerts() == []
    assert len(f.alerts) == 1
    assert f.alerts[0].message_type == "Cancel"
    assert f.alerts[0].lifecycle == "cancelled"
    assert f.alerts[0].geometry is None
    assert f.detail.startswith("No active alerts returned for this location as of")
    assert "1 cancelled" in f.detail


def test_expired_alert_is_not_current():
    f = feed("expired")
    assert f.state == "none"
    assert f.current_alerts() == []
    assert f.alerts[0].lifecycle == "expired"
    assert "1 expired" in f.detail
    assert f.detail.startswith("No active alerts returned for this location as of")


def test_alert_without_geometry_still_parses_and_stays_current():
    f = feed("no_geometry")
    assert f.state == "active"
    a = f.current_alerts()[0]
    assert a.geometry is None
    assert a.event == "Flood Advisory"
    assert a.instruction.startswith("Turn around")
    assert a.lifecycle == "active"
    assert "No active alerts" not in f.detail


def test_mixed_feed_counts_updates_and_filters_old_records():
    mixed = features("active") + features("updated") + features("cancel") + features("expired")
    f = build_alert_feed(mixed, fetched_at=NOW, now=NOW)
    assert f.state == "active"
    labels = sorted(a.lifecycle for a in f.alerts)
    assert labels == ["active", "cancelled", "expired", "updated"]
    current_ids = {a.lifecycle for a in f.current_alerts()}
    assert current_ids == {"active", "updated"}
    assert "2 active official alert(s)" in f.detail
    assert "1 expired" in f.detail and "1 cancelled" in f.detail


def test_feed_unavailable_is_never_an_all_clear():
    f = unavailable_alert_feed("HTTP 503 from api.weather.gov", fetched_at=NOW)
    assert f.state == "unavailable"
    assert f.current_alerts() == []
    assert "Alert feed unavailable" in f.detail
    assert "not an all-clear" in f.detail
    assert "No active alerts returned" not in f.detail


def test_error_argument_also_gives_unavailable_not_none():
    f = build_alert_feed([], fetched_at=NOW, now=NOW, error="connection timeout")
    assert f.state == "unavailable"
    assert "connection timeout" in f.detail
    assert "No active alerts returned" not in f.detail


def test_replay_alerts_are_historical_and_never_current():
    f = feed("active", mode="replay")
    assert f.state == "replay"
    assert f.current_alerts() == []
    assert len(f.alerts) == 1
    assert f.alerts[0].lifecycle == "historical_replay"
    assert f.provenance.mode == "replay"
    assert "never" in f.detail.lower() and "current" in f.detail.lower()
    # A historical alert may carry a polygon, but it must not be treated as active.
    assert f.alerts[0].geometry is not None


def test_cached_stale_alert_feed_is_marked_and_keeps_lifecycle():
    f = feed("active", mode="cached", cached=True)
    assert f.state == "active"
    assert f.provenance.mode == "cached"
    assert f.detail.startswith("Cached alert feed (stale,")
    assert len(f.current_alerts()) == 1


def test_cached_stale_empty_feed_is_marked_but_still_says_no_active_as_of():
    f = feed("empty", mode="cached", cached=True)
    assert f.state == "none"
    assert f.provenance.mode == "cached"
    assert f.detail.startswith("Cached alert feed (stale,")
    assert "No active alerts returned for this location as of" in f.detail


def test_classify_precedence_cancel_then_expiry_then_update():
    base = parse_alert_feature(features("updated")[0], now=NOW)
    assert classify_lifecycle(base, NOW) == "updated"
    base.expires = datetime(2026, 6, 18, 19, 0, tzinfo=timezone.utc)
    assert classify_lifecycle(base, NOW) == "expired"
    base.message_type = "Cancel"
    assert classify_lifecycle(base, NOW) == "cancelled"


def test_alert_id_falls_back_when_missing():
    a = parse_alert_feature(
        {"type": "Feature", "geometry": None, "properties": {"event": "Dense Fog Advisory", "sent": "2026-06-18T20:00:00Z"}},
        now=NOW,
    )
    assert a.id.startswith("alert_")
    assert a.url.startswith("https://api.weather.gov/alerts/")
    assert a.lifecycle == "active"


@pytest.mark.parametrize("name,expected", [("active", "active"), ("updated", "updated"), ("cancel", "cancelled"), ("expired", "expired")])
def test_each_fixture_lifecycle(name, expected):
    a = parse_alert_feature(features(name)[0], now=NOW)
    assert a.lifecycle == expected
