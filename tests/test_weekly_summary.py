"""Weekly severe-weather summary tests. No network or model access."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from mist_weather.ai.base import DeskRequest
from mist_weather.ai.desk import WeatherDesk, classify_intent
from mist_weather.ai.tools import ToolError, WeatherTools
from mist_weather.analysis.weekly_summary import build_weekly_summary
from mist_weather.contracts import (
    FeedStatus,
    Place,
    SpcOutlookPolygon,
    StormCellTrack,
    WeatherSnapshot,
)

NOW = datetime(2026, 12, 19, 18, 0, tzinfo=timezone.utc)


def test_empty_summary_is_honest_and_never_invents_events():
    summary = build_weekly_summary(now=NOW, location_label="Dallas, GA")
    assert summary["period_days"] == 7
    assert summary["has_data"] is False
    assert summary["event_count"] == 0
    assert summary["warnings_count"] == 0
    assert summary["watches_count"] == 0
    assert summary["advisories_count"] == 0
    assert summary["spc_days_flagged"] == []
    assert summary["storm_cells_tracked"] == 0
    assert "No alert history was recorded" in summary["narrative"]
    assert "not a guarantee" in summary["narrative"]
    assert summary["sources"]


def test_history_filters_last_seven_days_and_counts_events():
    history = [
        {"timestamp": (NOW - timedelta(days=1)).isoformat(), "id": "a1", "event": "Severe Thunderstorm Warning", "severity": "Severe", "lifecycle": "new"},
        {"timestamp": (NOW - timedelta(days=2)).isoformat(), "id": "a2", "event": "Tornado Watch", "severity": "Moderate", "lifecycle": "new"},
        {"timestamp": (NOW - timedelta(days=3)).isoformat(), "id": "a3", "event": "Wind Advisory", "severity": "Minor", "lifecycle": "cancelled"},
        {"timestamp": (NOW - timedelta(days=3)).isoformat(), "id": "a1", "event": "Severe Thunderstorm Warning", "severity": "Severe", "lifecycle": "upgraded"},
        {"timestamp": (NOW - timedelta(days=10)).isoformat(), "id": "old", "event": "Flood Warning", "severity": "Severe", "lifecycle": "new"},
        {"timestamp": (NOW - timedelta(days=20)).isoformat(), "id": "old2", "event": "Winter Watch", "severity": "Minor", "lifecycle": "new"},
    ]
    summary = build_weekly_summary(alert_history=history, now=NOW, location_label="Dallas, GA")
    assert summary["has_data"] is True
    assert summary["event_count"] == 4
    assert summary["unique_alerts"] == 3
    assert summary["warnings_count"] == 2
    assert summary["watches_count"] == 1
    assert summary["advisories_count"] == 1
    assert summary["other_count"] == 0
    assert summary["alert_events"]["Severe Thunderstorm Warning"] == 2
    assert "Flood Warning" not in summary["alert_events"]
    assert summary["lifecycle_counts"]["upgraded"] == 1
    assert summary["lifecycle_counts"]["cancelled"] == 1
    assert "Dallas, GA" in summary["narrative"]
    assert "2026-12-18" in summary["narrative"]


def test_spc_and_storm_cells_are_summarized_without_alert_history():
    polys = [
        SpcOutlookPolygon(day=1, product="cat", label="SLGT"),
        SpcOutlookPolygon(day=1, product="torn", label="SLGT"),
        SpcOutlookPolygon(day=2, product="cat", label="MRGL"),
    ]
    cells = [
        StormCellTrack(cell_id="c1", peak_dbz=58.2),
        StormCellTrack(cell_id="c2", peak_dbz=44.0),
    ]
    summary = build_weekly_summary(spc_polygons=polys, storm_cells=cells, now=NOW, location_label="Dallas, GA")
    assert summary["has_data"] is True
    assert summary["spc_days_flagged"] == ["Day 1: SLGT", "Day 2: MRGL"]
    assert summary["spc_day1_label"] == "SLGT"
    assert summary["spc_day2_label"] == "MRGL"
    assert summary["storm_cells_tracked"] == 2
    assert summary["peak_cell_dbz"] == pytest.approx(58.2)
    assert "2" in summary["narrative"] and "SLGT" in summary["narrative"]
    assert any("SPC" in s for s in summary["sources"])
    assert any("storm-cell" in s for s in summary["sources"])


def test_weekly_summary_tool_is_allowlisted_and_validates_arguments():
    snap = WeatherSnapshot(
        location=Place("dallas-ga", "Dallas", "GA", 33.92, -84.84, "America/New_York"),
        timezone="America/New_York",
        forecast_status=FeedStatus(state="fresh"),
        observation_status=FeedStatus(state="fresh"),
    )
    tools = WeatherTools(
        snapshot=snap, now=NOW,
        alert_history=[
            {"timestamp": (NOW - timedelta(hours=6)).isoformat(), "id": "a1",
             "event": "Tornado Warning", "severity": "Extreme", "lifecycle": "new"},
        ],
        spc_polygons=[SpcOutlookPolygon(day=1, label="ENH")],
        storm_cells=[StormCellTrack(cell_id="c1", peak_dbz=52.0)],
    )
    names = {s["function"]["name"] for s in tools.specs()}
    assert "get_weekly_severe_summary" in names
    result = tools.call("get_weekly_severe_summary", {})
    assert result["available"] is True
    assert result["has_data"] is True
    assert result["location"] == "Dallas, GA"
    assert result["warnings_count"] == 1
    assert result["spc_days_flagged"] == ["Day 1: ENH"]
    assert result["storm_cells_tracked"] == 1
    with pytest.raises(ToolError):
        tools.call("get_weekly_severe_summary", {"bogus": 1})


@pytest.mark.parametrize("question", [
    "Give me the weekly severe-weather summary",
    "Weekly summary",
    "What happened this week's severe weather?",
    "Week in review",
    "Severe weather weekly recap",
])
def test_weekly_intent_is_recognized(question):
    assert classify_intent(question) == "weekly_summary"


def test_weekly_answer_is_deterministic_with_citation_and_honest_when_empty():
    snap = WeatherSnapshot(
        location=Place("dallas-ga", "Dallas", "GA", 33.92, -84.84, "America/New_York"),
        timezone="America/New_York",
        forecast_status=FeedStatus(state="fresh"),
        observation_status=FeedStatus(state="fresh"),
    )
    desk = WeatherDesk(now_fn=lambda: NOW)
    answer = desk.answer(DeskRequest(
        question="Give me the weekly severe-weather summary",
        snapshot=snap, now=NOW, provider="none",
        alert_history=[
            {"timestamp": (NOW - timedelta(days=1)).isoformat(), "id": "a1",
             "event": "Severe Thunderstorm Warning", "severity": "Severe", "lifecycle": "new"},
        ],
        spc_polygons=[SpcOutlookPolygon(day=1, label="SLGT")],
        storm_cells=[StormCellTrack(cell_id="c1", peak_dbz=55.0)],
    ))
    assert answer.kind == "weekly_summary"
    assert answer.answer_source == "deterministic"
    assert "get_weekly_severe_summary" in answer.tool_trace
    assert "Dallas, GA" in answer.headline
    assert "warning(s)" in answer.text.lower()
    assert "SLGT" in answer.text
    assert any(c.id == "spc_weekly_outlook" for c in answer.citations)
    assert any(c.id == "nws_weekly_alerts" for c in answer.citations)

    empty = desk.answer(DeskRequest(
        question="Weekly summary", snapshot=snap, now=NOW, provider="none",
    ))
    assert empty.kind == "weekly_summary"
    assert empty.answer_source == "deterministic"
    assert "No alert history was recorded" in empty.text
    assert "no recorded events" in empty.headline.lower()
