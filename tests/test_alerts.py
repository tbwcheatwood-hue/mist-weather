"""Official alert lifecycle tests. All inputs are local fixtures; no network."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from mist_weather.contracts import AlertFeed, OfficialAlert
from mist_weather.analysis.alerts import (
    alert_category,
    alert_event_rank,
    build_alert_feed,
    classify_lifecycle,
    diff_alert_lifecycles,
    parse_alert_feature,
    should_notify,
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


# ---------------------------------------------------------------------------
# Lifecycle change tracking and notification policy
# ---------------------------------------------------------------------------
def _alert(ident: str, event: str, *, message_type: str = "Alert", references=None,
           description: str = "text", lifecycle: str = "active", area: str = "Test County") -> OfficialAlert:
    return OfficialAlert(
        id=ident, event=event, status="Actual", message_type=message_type,
        severity="Severe", certainty="Likely", urgency="Immediate",
        headline=event, description=description, instruction="Follow official guidance.",
        sender_name="NWS Test", area_desc=area, issued=NOW, expires=datetime(2026, 6, 19, 3, 0, tzinfo=timezone.utc),
        lifecycle=lifecycle, references=references or [],
    )


def test_diff_alert_lifecycles_new_updated_upgraded_cancelled():
    watch = _alert("w1", "Severe Thunderstorm Watch", message_type="Alert")
    warning_same = _alert("w1", "Severe Thunderstorm Warning", message_type="Update", description="new text")
    warning_ref = _alert(
        "w2", "Tornado Warning", message_type="Update",
        references=[{"identifier": "w1"}], description="Tornado warning replaces watch",
    )
    # New
    assert [(a.id, k) for a, k in diff_alert_lifecycles([], [watch], now=NOW)] == [("w1", "new")]
    # Same ID, rank upgrades Watch -> Warning = upgraded even with new text.
    assert [(a.id, k) for a, k in diff_alert_lifecycles([watch], [warning_same], now=NOW)] == [("w1", "upgraded")]
    # New ID referencing the previous alert with higher rank = upgraded.
    assert [(a.id, k) for a, k in diff_alert_lifecycles([watch], [warning_ref], now=NOW)] == [("w2", "upgraded")]
    # Update without an upgrade = updated.
    old_warn = _alert("x1", "Severe Thunderstorm Warning", description="old")
    new_warn = _alert("x1", "Severe Thunderstorm Warning", message_type="Update", description="new")
    assert [(a.id, k) for a, k in diff_alert_lifecycles([old_warn], [new_warn], now=NOW)] == [("x1", "updated")]
    # Identical alert produces no change rows.
    assert diff_alert_lifecycles([old_warn], [old_warn], now=NOW) == []
    # Explicit cancel record = cancelled.
    cancel = _alert("w1", "Severe Thunderstorm Warning", message_type="Cancel", lifecycle="cancelled")
    assert [(a.id, k) for a, k in diff_alert_lifecycles([watch], [cancel], now=NOW)] == [("w1", "cancelled")]


def test_diff_alert_lifecycles_removed_and_expired_and_noncurrent_feeds():
    a = _alert("a1", "Flash Flood Warning")
    b = _alert("a2", "Flood Advisory")
    # Disappearing from a successful feed counts as cancelled.
    assert [(x.id, k) for x, k in diff_alert_lifecycles([a, b], [a], now=NOW)] == [("a2", "cancelled")]
    # Expired in the current list is not a new/current change.
    expired = _alert("e1", "Tornado Warning")
    expired.expires = datetime(2026, 6, 18, 20, 0, tzinfo=timezone.utc)
    assert diff_alert_lifecycles([], [expired], now=NOW) == []
    # Non-current feeds never notify or diff.
    for state_name in ("replay", "sample", "unavailable"):
        cur = AlertFeed(state=state_name, alerts=[a], fetched_at=NOW)
        assert diff_alert_lifecycles([], cur, now=NOW) == []
    assert diff_alert_lifecycles([a], None, now=NOW) == []


def test_should_notify_only_new_or_upgraded_watches_and_warnings():
    class Cfg:
        notify_warning = True
        notify_watch = True
        notify_advisories = False

    warn = _alert("w", "Tornado Warning")
    watch = _alert("t", "Tornado Watch")
    adv = _alert("d", "Dense Fog Advisory")
    assert alert_category(warn) == "warning" and alert_event_rank(warn) == 3
    assert alert_category(watch) == "watch" and alert_event_rank(watch) == 2
    assert alert_category(adv) == "advisory" and alert_event_rank(adv) == 1
    assert should_notify(warn, "new", Cfg()) is True
    assert should_notify(warn, "upgraded", Cfg()) is True
    assert should_notify(watch, "new", Cfg()) is True
    assert should_notify(watch, "upgraded", Cfg()) is True
    assert should_notify(adv, "new", Cfg()) is False
    assert should_notify(warn, "updated", Cfg()) is False
    assert should_notify(warn, "cancelled", Cfg()) is False
    Cfg.notify_warning = False
    assert should_notify(warn, "new", Cfg()) is False
    Cfg.notify_warning = True
    Cfg.notify_advisories = True
    assert should_notify(adv, "new", Cfg()) is True
