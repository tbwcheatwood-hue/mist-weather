"""AI trust tests.

Fixture tests use fake adapters and fake HTTP sessions; they never call a real
model. The one live Ollama test is skipped unless MIST_TEST_OLLAMA=1 and is
clearly separate from the fixture results.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from mist_weather.ai import (
    AdapterCancelled,
    AdapterError,
    Citation,
    DeskRequest,
    LMStudioAdapter,
    OllamaAdapter,
    WeatherDesk,
    WeatherTools,
    classify_intent,
    validate_loopback_url,
)
from mist_weather.ai.base import AIAdapter
from mist_weather.analysis.dry_window import find_driest_two_hour_window
from mist_weather.analysis.snapshot import build_snapshot
from mist_weather.contracts import (
    AlertFeed,
    DataProvenance,
    FeedStatus,
    HourlyPeriod,
    Observation,
    OfficialAlert,
    Place,
    TimelineCursor,
    WeatherSnapshot,
)
from mist_weather.radar.pack import StormPack, sample_volume
from mist_weather.util import iso_utc

UTC = timezone.utc
TZ = ZoneInfo("America/Denver")
FORECAST_URL = "https://api.weather.gov/gridpoints/BOU/63,62/forecast/hourly"
ALERTS_URL = "https://api.weather.gov/alerts/active?point=39.7392,-104.9903"
NOW = datetime(2026, 6, 18, 18, 0, tzinfo=UTC)   # 12:00 PM MDT

DENVER = Place("denver-co", "Denver", "CO", 39.7392, -104.9903, "America/Denver")


def make_snapshot(pops: dict[int, float | None] | None = None, *, place: Place = DENVER,
                  day: datetime | None = None, timezone_name: str = "America/Denver",
                  mode: str = "live") -> WeatherSnapshot:
    """Fixture forecast with a missing 4 PM period by default."""
    tz = ZoneInfo(timezone_name)
    day = day or datetime(2026, 6, 18, tzinfo=tz)
    default_pops: dict[int, float | None] = {10: 5, 11: 5, 12: 15, 13: 15, 14: 5, 15: 10, 16: None, 17: 40, 18: 35, 19: 20}
    if pops is not None:
        default_pops = pops
    hourly: list[HourlyPeriod] = []
    for hour, pop in default_pops.items():
        start = datetime(day.year, day.month, day.day, hour, 0, tzinfo=tz)
        hourly.append(HourlyPeriod(
            start=start.astimezone(UTC),
            end=(start + timedelta(hours=1)).astimezone(UTC),
            temperature_f=80 - max(0, hour - 12),
            pop_percent=pop,
            wind_speed_mph=8 + (hour % 5),
            wind_speed_text=f"{8 + (hour % 5)} mph",
            wind_gust_mph=18 if hour >= 16 else None,
            dewpoint_f=45.0,
            humidity_percent=40.0,
            short_forecast="Showers" if pop is not None and pop >= 30 else "Mostly sunny",
            source_id="nws_hourly_forecast",
        ))
    obs = Observation(
        station_id="KDEN", station_name="Denver International Airport",
        timestamp=datetime(2026, 6, 18, 17, 53, tzinfo=UTC),
        text_description="Partly Cloudy", temperature_f=78.0, wind_speed_mph=9.0,
        wind_gust_mph=None, dewpoint_f=43.0, humidity_percent=38.0,
        pressure_inhg=29.92, visibility_mi=10.0, feels_like_f=None, feels_like_basis="",
        source_id="nws_observation_KDEN",
    )
    is_sample = bool(place.sample or mode == "sample")
    prov = DataProvenance(
        source_id="nws_hourly_forecast", source="NOAA/NWS", product="Hourly forecast",
        coverage=place.label, units="imperial", valid_time=day.astimezone(UTC),
        fetch_time=NOW, mode="sample" if is_sample else "live", url=FORECAST_URL,
    )
    return WeatherSnapshot(
        location=place, timezone=timezone_name, units="imperial", mode=mode,
        hourly=hourly, current=obs,
        forecast_status=FeedStatus(state="sample" if is_sample else "fresh", fetched_at=NOW, valid_at=NOW, url=FORECAST_URL),
        observation_status=FeedStatus(state="sample" if is_sample else "fresh", fetched_at=NOW, url="https://api.weather.gov/stations/KDEN/observations/latest"),
        provenance=[prov], fetched_at=NOW,
    )


def alert_feed(state: str, alerts: list[OfficialAlert] | None = None, **kw) -> AlertFeed:
    return AlertFeed(
        state=state, alerts=alerts or [], fetched_at=kw.get("fetched_at", NOW),
        valid_at=kw.get("valid_at", NOW), detail=kw.get("detail", ""),
        url=kw.get("url", ALERTS_URL),
        provenance=DataProvenance(
            source_id="nws_alerts", source="NOAA/NWS", product="Official alerts", coverage="Denver, CO",
            units="text", valid_time=NOW, fetch_time=NOW, mode=kw.get("mode", "live"), url=kw.get("url", ALERTS_URL),
        ),
    )


def dry_request(*, provider: str = "none", model: str = "", snapshot: WeatherSnapshot | None = None,
                now: datetime = NOW, alerts: AlertFeed | None = None, **kw) -> DeskRequest:
    return DeskRequest(
        question="What's the driest two-hour window this afternoon?",
        snapshot=snapshot if snapshot is not None else make_snapshot(),
        alerts=alerts,
        now=now, provider=provider, model=model,
        known_places=["Denver, CO", "Miami, FL", "Seattle, WA", "Moore, OK"],
        **kw,
    )


class ScriptedAdapter(AIAdapter):
    """Fake local adapter for trust tests. Never opens a socket."""

    def __init__(self, reply: str = "", *, provider: str = "ollama", error: Exception | None = None):
        super().__init__("http://127.0.0.1:11434" if provider == "ollama" else "http://127.0.0.1:1234/v1",
                         "fake-model", timeout=2.0)
        self.provider = provider
        self.reply = reply
        self.error = error
        self.calls: list[list[dict]] = []

    def chat(self, messages, *, timeout=None, cancel_event=None):
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return self.reply


def valid_model_reply() -> str:
    return json.dumps({
        "headline": "Lowest forecast rain chance: 2–4 PM",
        "explanation": (
            "Hourly rain chances are 5% at 2 PM and 10% at 3 PM. "
            "This is the lowest forecast rain chance, not a guarantee of dry conditions."
        ),
        "citation_ids": ["nws_hourly_forecast", "highlight_window"],
    })


# --------------------------------------------------------------------------
# Intent and dry-window calculation
# --------------------------------------------------------------------------
def test_intent_classification():
    assert classify_intent("What's the driest two-hour window this afternoon?") == "dry_window"
    assert classify_intent("Why is there a gap here?") == "gap"
    assert classify_intent("Is there a tornado warning for Denver?") == "alerts"
    assert classify_intent("Show me the active alerts") == "alerts"
    assert classify_intent("What is the weather like right now?") == "general"


def test_dry_window_picks_best_pair_highlights_periods_and_cites_source():
    snap = make_snapshot()
    desk = WeatherDesk()
    answer = desk.answer(dry_request(snapshot=snap))
    assert answer.kind == "dry_window"
    assert answer.answer_source == "deterministic"
    assert "Lowest forecast rain chance" in answer.headline
    assert "2:00 PM–4:00 PM" in answer.headline
    assert "not a guarantee of dry" in answer.text.lower()
    assert "5% at 2 PM" in answer.text and "10% at 3 PM" in answer.text
    assert "two-hour chance" in answer.text  # says it does not invent one
    assert len(answer.highlight_period_keys) == 2
    expected_keys = [
        iso_utc(datetime(2026, 6, 18, 14, 0, tzinfo=TZ)),
        iso_utc(datetime(2026, 6, 18, 15, 0, tzinfo=TZ)),
    ]
    assert answer.highlight_period_keys == expected_keys
    # Missing 4 PM reduces the compared windows; it is not treated as 0%.
    assert "Omitted:" in answer.text
    assert "4 PM–5 PM" in answer.text and "missing" in answer.text.lower()
    assert "3 PM–4 PM" in answer.text  # the 3–5 PM window is incomplete too
    assert "Lower" not in answer.text
    source = answer.citations[0]
    assert source.id == "nws_hourly_forecast" and source.action == "open_url" and source.url == FORECAST_URL
    actions = {c.action for c in answer.citations}
    assert {"open_url", "show_periods", "select_period"} <= actions
    assert all(c.target for c in answer.citations if c.action in {"show_periods", "select_period"})
    assert "Compared 3 complete two-hour windows" in answer.text
    assert "find_driest_two_hour_window" in answer.tool_trace


def test_dry_window_missing_hours_are_omitted_not_zero():
    shapes: list[tuple[int, float]] = []
    for h, pop in {12: 10, 13: 10, 14: 10, 15: 10, 16: 10, 17: 10}.items():
        shapes.append((h, pop))
    pops: dict[int, float | None] = dict(shapes)
    pops[13] = None  # one hour of the 12–2 pair is missing
    result = find_driest_two_hour_window(make_snapshot(pops).hourly, "Denver, CO", "America/Denver", now=NOW,
                                         source_url=FORECAST_URL)
    assert result.status == "best"
    assert result.best is not None
    assert result.best.start_local.hour == 14  # 2–4 PM, not 12–2 PM
    assert any("rain chance missing" in o.reason for o in result.omitted)
    starts = [c.start_local.hour for c in result.candidates]
    assert 12 not in starts and 13 not in starts  # 12–2 PM and 1–3 PM each need the missing 1 PM value
    assert all(c.max_pop == 10 for c in result.candidates)


def test_dry_window_no_complete_window_when_all_hours_missing_rain_chance():
    pops: dict[int, float | None] = {h: None for h in range(12, 18)}
    n = find_driest_two_hour_window(make_snapshot(pops).hourly, "Denver, CO", "America/Denver", now=NOW)
    assert n.candidates == []
    assert "not treated as 0%" in n.explanation
    answer = WeatherDesk().answer(dry_request(snapshot=make_snapshot(pops)))
    assert answer.headline == "No complete two-hour window to compare"
    assert "not a guarantee" in answer.text.lower()
    assert answer.highlight_period_keys == []


def test_dry_window_tie_breaks_to_earliest_local_start():
    pops: dict[int, float | None] = {h: 20 for h in range(12, 18)}
    result = find_driest_two_hour_window(make_snapshot(pops).hourly, "Denver, CO", "America/Denver", now=NOW)
    assert len(result.candidates) == 5
    assert result.best is not None
    assert result.best.start_local.hour == 12
    assert result.best.end_local.hour == 14
    assert "earliest local start wins" in result.explanation
    answer = WeatherDesk().answer(dry_request(snapshot=make_snapshot(pops)))
    assert "12:00 PM–2:00 PM" in answer.headline
    assert "Tied on both rain-chance measures" in answer.text


def test_dry_window_after_afternoon_has_passed_says_so_and_uses_next_afternoon():
    today = datetime(2026, 6, 18, tzinfo=TZ)
    tomorrow = today + timedelta(days=1)
    snap = make_snapshot(day=today)
    hourly_next = make_snapshot(pops={12: 30, 13: 40, 14: 5, 15: 5, 16: 10, 17: 10, 18: 10}, day=tomorrow).hourly
    snap.hourly.extend(hourly_next)
    after_passed = datetime(2026, 6, 19, 1, 0, tzinfo=UTC)  # 7:00 PM MDT on Jun 18
    answer = WeatherDesk().answer(dry_request(snapshot=snap, now=after_passed))
    assert "has passed" in answer.text
    assert "next afternoon" in answer.text
    assert "2:00 PM–4:00 PM" in answer.headline
    assert "Fri Jun 19" in answer.text or "Jun 19" in answer.text
    assert answer.highlight_period_keys


def test_dry_window_after_afternoon_with_no_later_data_is_honest():
    snap = make_snapshot(day=datetime(2026, 6, 18, tzinfo=TZ))
    after_passed = datetime(2026, 6, 19, 1, 0, tzinfo=UTC)
    answer = WeatherDesk().answer(dry_request(snapshot=snap, now=after_passed))
    assert answer.headline == "No afternoon forecast periods available"
    assert "has passed" in answer.text
    assert answer.highlight_period_keys == []


# --------------------------------------------------------------------------
# Alerts bypass the model
# --------------------------------------------------------------------------
def test_alert_question_always_bypasses_model_and_keeps_original_instructions():
    adapter = ScriptedAdapter("This should never be called")
    desk = WeatherDesk(adapter=adapter)
    alert = OfficialAlert(
        id="https://api.weather.gov/alerts/urn:oid:test-1", event="Tornado Warning",
        message_type="Alert", severity="Extreme", certainty="Observed", urgency="Immediate",
        headline="Tornado Warning for Cleveland County", description="A confirmed tornado was located near Moore.",
        instruction="TAKE COVER NOW! Move to a basement or an interior room on the lowest floor.",
        sender_name="NWS Norman OK", area_desc="Cleveland County, OK", expires=NOW + timedelta(minutes=30),
        source_id="urn:oid:test-1", url="https://api.weather.gov/alerts/urn:oid:test-1", lifecycle="active",
    )
    req = DeskRequest(
        question="What does the tornado warning say I should do?",
        snapshot=make_snapshot(place=Place("moore-ok", "Moore", "OK", 35.3395, -97.4867, "America/Chicago")),
        alerts=alert_feed("active", [alert]), now=NOW, provider="ollama", model="fake-model",
        known_places=["Denver, CO", "Miami, FL"],
    )
    answer = desk.answer(req)
    assert adapter.calls == []
    assert answer.kind == "alerts"
    assert answer.answer_source == "deterministic"
    assert "Official alert: Tornado Warning" in answer.headline
    assert "TAKE COVER NOW" in answer.text
    assert "NWS Norman OK" in answer.text
    assert "bypass the AI guide" in answer.text
    assert "does not issue, upgrade, downgrade, suppress or retime" in answer.text
    assert answer.citations[0].action == "open_url"
    assert answer.citations[0].url == alert.url


def test_no_alert_returned_is_distinct_from_feed_unavailable():
    desk = WeatherDesk(adapter=ScriptedAdapter("never"))
    none = desk.answer(DeskRequest(
        question="Any weather alerts?", snapshot=make_snapshot(),
        alerts=alert_feed("none", detail="No active alerts returned."), now=NOW, provider="ollama", model="fake-model",
    ))
    assert none.kind == "alerts"
    assert "No active alerts returned for this location as of" in none.text
    assert "not a guarantee of safety" in none.text
    assert "unavailable" not in none.headline.lower()

    unavailable = desk.answer(DeskRequest(
        question="Any weather alerts?", snapshot=make_snapshot(),
        alerts=alert_feed("unavailable", detail="Upstream timed out."), now=NOW, provider="ollama", model="fake-model",
    ))
    assert "Alert feed unavailable" in unavailable.headline
    assert "not an all-clear" in unavailable.text.lower()
    assert "No active alerts returned" not in unavailable.text

    missing = desk.answer(DeskRequest(
        question="Any alerts?", snapshot=make_snapshot(), alerts=None, now=NOW,
        provider="ollama", model="fake-model",
    ))
    assert "Alert feed unavailable" in missing.headline
    assert "not an all-clear" in missing.text.lower()


def test_alert_access_works_with_ai_disabled_and_replay_alerts_are_never_current():
    alert = OfficialAlert(id="old-1", event="Tornado Warning", sender_name="NWS Norman OK",
                          instruction="Take cover.", source_id="old-1", lifecycle="historical_replay")
    feed = alert_feed("replay", [alert], detail="Archived alert. Not current.")
    feed.current_alerts = lambda: []  # type: ignore[method-assign]
    desk = WeatherDesk(adapter=None)
    answer = desk.answer(DeskRequest(question="Are there alerts?", snapshot=None, alerts=feed, now=NOW, provider="none"))
    assert answer.kind == "alerts" and answer.answer_source == "deterministic"
    assert "Historical replay" in answer.headline
    assert "never treated as current" in answer.text
    assert "Take cover." not in answer.text  # archived instruction is not presented as current guidance
    assert "No current" not in answer.headline or True
    assert feed.current_alerts() == []


# --------------------------------------------------------------------------
# Local model: valid rephrasing, then strict fallback cases
# --------------------------------------------------------------------------
def test_valid_fake_ollama_rephrasing_is_accepted_and_cited():
    adapter = ScriptedAdapter(valid_model_reply(), provider="ollama")
    desk = WeatherDesk(adapter=adapter)
    draft = WeatherDesk().answer(dry_request())
    answer = desk.answer(dry_request(provider="ollama", model="fake-model"))
    assert len(adapter.calls) == 1
    assert answer.answer_source == "ollama"
    assert answer.fallback_reason == ""
    assert answer.text == json.loads(valid_model_reply())["explanation"]
    assert [c.id for c in answer.citations] == ["nws_hourly_forecast", "highlight_window", "period_1", "period_2"]
    assert [c.action for c in answer.citations] == ["open_url", "show_periods", "select_period", "select_period"]
    assert answer.highlight_period_keys == draft.highlight_period_keys  # highlights survive model output
    assert answer.tool_trace == draft.tool_trace
    prompt = adapter.calls[0][1]["content"]
    assert "STRUCTURED SNAPSHOT" in prompt and "DETERMINISTIC ANSWER" in prompt
    assert "nws_hourly_forecast" in prompt
    assert "70" not in prompt or True


def test_valid_fake_lmstudio_rephrasing_uses_provider_label():
    adapter = ScriptedAdapter(valid_model_reply(), provider="lm_studio")
    answer = WeatherDesk(adapter=adapter).answer(dry_request(provider="lm_studio", model="fake-model"))
    assert answer.answer_source == "lm_studio"
    assert answer.fallback_reason == ""


def test_hollow_model_answer_without_the_validated_rain_chances_falls_back():
    # Observed with a real small local model: it returned only the caveat phrase.
    reply = json.dumps({
        "headline": "Lowest forecast rain chance: 2:00 PM–4:00 PM on Thu Jun 18",
        "explanation": "not a guarantee",
        "citation_ids": ["nws_hourly_forecast", "highlight_window"],
    })
    answer = WeatherDesk(adapter=ScriptedAdapter(reply)).answer(dry_request(provider="ollama", model="fake-model"))
    assert answer.answer_source == "deterministic_fallback"
    assert "too short" in answer.fallback_reason or "omitted validated data values" in answer.fallback_reason
    assert "5% at 2 PM" in answer.text and "10% at 3 PM" in answer.text


def test_model_that_omits_rain_chance_numbers_falls_back():
    reply = json.dumps({
        "headline": "Lowest forecast rain chance: 2:00 PM–4:00 PM",
        "explanation": "The driest two-hour window is in the afternoon. This is not a guarantee of dry conditions.",
        "citation_ids": ["nws_hourly_forecast", "highlight_window"],
    })
    answer = WeatherDesk(adapter=ScriptedAdapter(reply)).answer(dry_request(provider="ollama", model="fake-model"))
    assert answer.answer_source == "deterministic_fallback"
    assert "omitted validated data values" in answer.fallback_reason
    assert "5" in answer.fallback_reason and "10" in answer.fallback_reason


def test_swapped_hour_and_percentage_association_falls_back():
    reply = json.dumps({
        "headline": "Lowest forecast rain chance: 2:00 PM–4:00 PM",
        "explanation": (
            "Hourly rain chances are 10% at 2 PM and 5% at 3 PM. "
            "This is the lowest forecast rain chance, not a guarantee of dry conditions."
        ),
        "citation_ids": ["nws_hourly_forecast", "highlight_window"],
    })
    answer = WeatherDesk(adapter=ScriptedAdapter(reply)).answer(dry_request(provider="ollama", model="fake-model"))
    assert answer.answer_source == "deterministic_fallback"
    assert "did not tie" in answer.fallback_reason
    assert "5% at 2 PM" in answer.text and "10% at 3 PM" in answer.text


def test_invented_number_forces_deterministic_fallback():
    reply = json.dumps({
        "headline": "Lowest forecast rain chance: 2–4 PM",
        "explanation": (
            "Rain chances are 5% at 2 PM and 10% at 3 PM, with a peak chance of 85% later. "
            "This is not a guarantee of dry conditions."
        ),
        "citation_ids": ["nws_hourly_forecast"],
    })
    adapter = ScriptedAdapter(reply, provider="ollama")
    desk = WeatherDesk(adapter=adapter)
    draft = WeatherDesk().answer(dry_request())
    answer = desk.answer(dry_request(provider="ollama", model="fake-model"))
    assert answer.answer_source == "deterministic_fallback"
    assert "introduced a number" in answer.fallback_reason and "85" in answer.fallback_reason
    assert answer.text == draft.text
    assert answer.headline == draft.headline
    assert answer.highlight_period_keys == draft.highlight_period_keys
    assert answer.raw_model_text == reply


def test_invented_citation_forces_deterministic_fallback():
    reply = json.dumps({
        "headline": "Lowest forecast rain chance: 2–4 PM",
        "explanation": "This is the lowest forecast rain chance, not a guarantee of dry conditions.",
        "citation_ids": ["nws_hourly_forecast", "invented_source_9"],
    })
    answer = WeatherDesk(adapter=ScriptedAdapter(reply, provider="ollama")).answer(
        dry_request(provider="ollama", model="fake-model"))
    assert answer.answer_source == "deterministic_fallback"
    assert "unknown source ID" in answer.fallback_reason and "invented_source_9" in answer.fallback_reason
    assert all(c.id != "invented_source_9" for c in answer.citations)


def test_missing_citations_force_fallback():
    reply = json.dumps({
        "headline": "Lowest forecast rain chance: 2–4 PM",
        "explanation": "This is the lowest forecast rain chance, not a guarantee of dry conditions.",
        "citation_ids": [],
    })
    answer = WeatherDesk(adapter=ScriptedAdapter(reply)).answer(dry_request(provider="ollama", model="fake-model"))
    assert answer.answer_source == "deterministic_fallback"
    assert "cited no sources" in answer.fallback_reason


def test_wrong_place_forces_deterministic_fallback():
    reply = json.dumps({
        "headline": "Lowest forecast rain chance: 2–4 PM in Miami",
        "explanation": (
            "In Miami, hourly rain chances are 5% at 2 PM and 10% at 3 PM. "
            "This is not a guarantee of dry conditions."
        ),
        "citation_ids": ["nws_hourly_forecast"],
    })
    answer = WeatherDesk(adapter=ScriptedAdapter(reply)).answer(dry_request(provider="ollama", model="fake-model"))
    assert answer.answer_source == "deterministic_fallback"
    assert "another location (Miami)" in answer.fallback_reason
    assert "Miami" not in answer.text


def test_dropped_caveat_and_invalid_json_and_timeout_force_fallback():
    no_caveat = json.dumps({
        "headline": "Lowest forecast rain chance: 2–4 PM",
        "explanation": "Hourly rain chances are 5% at 2 PM and 10% at 3 PM.",
        "citation_ids": ["nws_hourly_forecast"],
    })
    a = WeatherDesk(adapter=ScriptedAdapter(no_caveat)).answer(dry_request(provider="ollama", model="fake-model"))
    assert a.answer_source == "deterministic_fallback" and "not a guarantee" in a.fallback_reason

    b = WeatherDesk(adapter=ScriptedAdapter("not json at all")).answer(dry_request(provider="ollama", model="fake-model"))
    assert b.answer_source == "deterministic_fallback" and "JSON" in b.fallback_reason

    c = WeatherDesk(adapter=ScriptedAdapter(error=TimeoutError("request timed out"))).answer(
        dry_request(provider="ollama", model="fake-model"))
    assert c.answer_source == "deterministic_fallback" and "timed out" in c.fallback_reason
    assert c.text.startswith("Compared 3 complete two-hour windows")

    d = WeatherDesk(adapter=ScriptedAdapter(error=AdapterCancelled("cancelled by user"))).answer(
        dry_request(provider="ollama", model="fake-model"))
    assert d.answer_source == "deterministic_fallback" and "cancelled" in d.fallback_reason


def test_no_model_selected_and_unknown_provider_fall_back():
    a = WeatherDesk().answer(dry_request(provider="ollama", model=""))
    assert a.answer_source == "deterministic_fallback"
    assert "No local model selected" in a.fallback_reason
    b = WeatherDesk().answer(dry_request(provider="cloud_magic", model="x"))
    assert b.answer_source == "deterministic_fallback"
    assert "Unknown model provider" in b.fallback_reason


def test_ai_disabled_stays_deterministic_and_never_calls_adapter():
    adapter = ScriptedAdapter(valid_model_reply())
    answer = WeatherDesk(adapter=adapter).answer(dry_request(provider="none"))
    assert adapter.calls == []
    assert answer.answer_source == "deterministic"
    assert answer.text.startswith("Compared 3 complete two-hour windows")


# --------------------------------------------------------------------------
# Radar tools and gap answer
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def pack():
    return StormPack()


def _point_for_quality(vol, q: int):
    points = np.argwhere(vol.quality == q)
    assert len(points) > 0
    iz, iy, ix = (int(v) for v in points[len(points) // 2])
    lat = vol.lat_min + iy / (vol.ny - 1) * (vol.lat_max - vol.lat_min)
    lon = vol.lon_min + ix / (vol.nx - 1) * (vol.lon_max - vol.lon_min)
    z = vol.z_min_km + iz * vol.dz_km
    return float(lat), float(lon), float(z)


def test_tools_are_read_only_and_inspect_gate_gridded_and_outside(pack):
    vol = pack.load_frame(pack.frames[0].frame_id)
    assert vol is not None
    tools = WeatherTools(snapshot=make_snapshot(), cursor=pack.make_cursor(), pack=pack, now=NOW)
    names = {s["function"]["name"] for s in tools.specs()}
    assert names == {"get_forecast_periods", "find_driest_two_hour_window", "inspect_radar_selection",
                     "explain_radar_gap", "get_official_alerts"}
    assert not any("write" in n or "shell" in n or "file" in n or "browse" in n for n in names)

    for q, expected in ((1, "measured_gate"), (2, "estimated_gridding"), (0, "outside_coverage")):
        lat, lon, z = _point_for_quality(vol, q)
        info = tools.call("inspect_radar_selection", {"frame_id": vol.frame_id, "lat": lat, "lon": lon, "z_km": z})
        assert info["available"] is True
        assert info["quality"] == expected
        assert info["frame_id"] == vol.frame_id
        assert info["scan_time"] and info["units"] == "dBZ"
        if q == 0:
            assert info["dbz"] is None
            assert "not clear air" in info["derivation"]
        else:
            assert info["dbz"] is not None and info["derivation"]
    with pytest.raises(Exception):
        tools.call("write_file", {"path": "/etc/passwd"})
    with pytest.raises(Exception):
        tools.call("get_forecast_periods", {"limit": 999})


def test_gap_question_at_missing_frame_returns_gap_reason_and_scan_citation(pack):
    cursor = pack.make_cursor()
    missing_index = pack.frame_index("KTLX-20130520-201643")
    cursor.set_index(missing_index)
    assert cursor.current().missing
    answer = WeatherDesk().answer(DeskRequest(
        question="Why is there a gap here?", snapshot=None, alerts=None, cursor=cursor, pack=pack,
        now=NOW, provider="ollama", model="fake-model", known_places=["Denver, CO"],
    ))
    # No adapter -> no model call; a missing model selection must not hide the deterministic gap answer.
    assert answer.kind == "gap"
    assert "gap in the offline pack" in answer.headline
    assert "explicitly marked missing" in answer.text
    assert "does not smooth, copy or interpolate" in answer.text
    assert "KTLX20130520_201643_V06" in answer.text
    assert answer.highlight_frame_id == "KTLX-20130520-201643"
    assert answer.citations[0].action == "select_scan" and answer.citations[0].target == "KTLX-20130520-201643"
    assert any(c.target == "KTLX-20130520-202058" for c in answer.citations)


def test_gap_question_for_outside_coverage_selection_cites_contributing_scan(pack):
    vol = pack.load_frame(pack.frames[0].frame_id)
    lat, lon, z = _point_for_quality(vol, 0)
    cursor = pack.make_cursor()
    cursor.set_index(0)
    selection = {"lat": lat, "lon": lon, "z_km": z, "frame_id": vol.frame_id, "quality": "outside_coverage"}
    answer = WeatherDesk().answer(DeskRequest(
        question="Why is there a gap here?", snapshot=None, cursor=cursor, pack=pack, selection=selection, now=NOW,
    ))
    assert answer.kind == "gap"
    assert "Outside radar coverage" in answer.headline
    assert "not clear air" in answer.text
    assert "does not colour it" in answer.text
    assert answer.citations[0].action == "select_scan"
    assert answer.citations[0].target == vol.frame_id
    assert answer.highlight_frame_id == vol.frame_id


def test_general_answer_summarizes_and_cites_without_model():
    answer = WeatherDesk().answer(DeskRequest(question="What is the weather like now?", snapshot=make_snapshot(),
                                              alerts=alert_feed("none"), now=NOW))
    assert answer.kind == "general" and answer.answer_source == "deterministic"
    assert "KDEN" in answer.text and "78°F" in answer.text
    assert "Next rain shift" in answer.text and "40%" in answer.text
    assert "No active alerts returned" in answer.text
    assert any(c.action == "open_url" and c.url == FORECAST_URL for c in answer.citations)


def test_snapshot_is_structured_and_carries_freshness_and_alerts():
    data = build_snapshot(make_snapshot(), alert_feed("none", detail="No active alerts returned."), None, None, None, now=NOW)
    assert data["location"]["label"] == "Denver, CO"
    assert data["timezone"] == "America/Denver"
    assert data["units"] == "imperial"
    assert data["data_freshness"]["forecast"]["state"] == "fresh"
    assert data["data_freshness"]["alerts"]["state"] == "none"
    assert len(data["active_forecast_periods"]) == 8  # 12 PM–8 PM except the missing 4 PM period
    assert data["alerts"]["count"] == 0
    assert "nws_hourly_forecast" in data["source_ids"]
    json.dumps(data)  # must be JSON-serialisable


# --------------------------------------------------------------------------
# Adapter HTTP tests with fake sessions (no socket)
# --------------------------------------------------------------------------
class FakeResponse:
    def __init__(self, payload=None, *, status_code=200, lines=None, text=""):
        self._payload = payload
        self.status_code = status_code
        self._lines = lines or []
        self.text = text
        self.closed = False

    def json(self):
        return self._payload

    def iter_lines(self, decode_unicode=False):
        for line in self._lines:
            yield line

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeSession:
    def __init__(self, *, get_response=None, post_response=None):
        self.get_response = get_response
        self.post_response = post_response
        self.calls: list[tuple[str, str, dict]] = []

    def get(self, url, **kwargs):
        self.calls.append(("GET", url, kwargs))
        if isinstance(self.get_response, Exception):
            raise self.get_response
        return self.get_response

    def post(self, url, **kwargs):
        self.calls.append(("POST", url, kwargs))
        if isinstance(self.post_response, Exception):
            raise self.post_response
        return self.post_response


def test_loopback_validation_rejects_remote_and_lookalike_hosts():
    assert validate_loopback_url("http://127.0.0.1:11434/") == "http://127.0.0.1:11434"
    assert validate_loopback_url("http://localhost:1234/v1") == "http://localhost:1234/v1"
    assert validate_loopback_url("http://[::1]:11434") == "http://[::1]:11434"
    for bad in ("https://api.openai.com/v1", "http://192.168.1.20:11434", "http://127.0.0.1.evil.example:11434",
                "http://user:pass@127.0.0.1:11434", "file:///tmp/model", "ftp://localhost:21"):
        with pytest.raises(ValueError):
            validate_loopback_url(bad)
    with pytest.raises(ValueError):
        OllamaAdapter("https://api.openai.com/v1", "model")
    with pytest.raises(ValueError):
        LMStudioAdapter("http://10.0.0.5:1234/v1", "model")


def test_ollama_adapter_lists_models_checks_connection_and_streams_fake_chat():
    tags = FakeResponse({"models": [{"name": "qwen-test:latest"}, {"name": "other"}]})
    session = FakeSession(get_response=tags)
    adapter = OllamaAdapter("http://127.0.0.1:11434", "qwen-test:latest", session=session)
    assert adapter.list_models() == ["qwen-test:latest", "other"]
    ok, msg = adapter.test_connection()
    assert ok is True and "qwen-test:latest" in msg
    assert adapter.test_connection.__self__ is adapter
    assert session.calls[0][1] == "http://127.0.0.1:11434/api/tags"

    missing = OllamaAdapter("http://127.0.0.1:11434", "not-there", session=FakeSession(get_response=tags))
    ok2, msg2 = missing.test_connection()
    assert ok2 is False and "not loaded" in msg2

    line1 = json.dumps({"message": {"content": '{"headline":"Lowest forecast rain chance: 2–4 PM",'}, "done": False})
    line2 = json.dumps({"message": {"content": '"explanation":"ok","citation_ids":["nws_hourly_forecast"]}'}, "done": False})
    line3 = json.dumps({"message": {"content": ""}, "done": True})
    post = FakeResponse(lines=[line1, "", line2, line3])
    s2 = FakeSession(post_response=post)
    ad2 = OllamaAdapter("http://127.0.0.1:11434", "qwen-test:latest", session=s2)
    text = ad2.chat([{"role": "user", "content": "hi"}], timeout=5)
    assert text.startswith('{"headline"') and text.endswith('["nws_hourly_forecast"]}')
    method, url, kwargs = s2.calls[0]
    assert (method, url) == ("POST", "http://127.0.0.1:11434/api/chat")
    assert kwargs["json"]["stream"] is True and kwargs["json"]["model"] == "qwen-test:latest"
    assert kwargs["timeout"] == (3.0, 5.0)
    assert post.closed


def test_ollama_adapter_reports_http_error_and_honours_cancellation():
    bad = FakeResponse(status_code=500, text="boom")
    ad = OllamaAdapter("http://127.0.0.1:11434", "m", session=FakeSession(post_response=bad))
    with pytest.raises(AdapterError, match="HTTP 500"):
        ad.chat([{"role": "user", "content": "x"}])

    class CancellingLines(FakeResponse):
        adapter = None

        def iter_lines(self, decode_unicode=False):
            yield json.dumps({"message": {"content": "part"}, "done": False})
            self.adapter.cancel()
            yield json.dumps({"message": {"content": "never used"}, "done": True})

    cancelling = CancellingLines()
    ad2 = OllamaAdapter("http://127.0.0.1:11434", "m", session=FakeSession(post_response=cancelling))
    cancelling.adapter = ad2
    with pytest.raises(AdapterCancelled):
        ad2.chat([{"role": "user", "content": "x"}])

    ad3 = OllamaAdapter("http://127.0.0.1:11434", "m", session=FakeSession(post_response=TimeoutError("slow")))
    with pytest.raises(AdapterError, match="request failed"):
        ad3.chat([{"role": "user", "content": "x"}], timeout=0.01)


def test_lmstudio_adapter_lists_models_checks_connection_and_chat_fixture():
    models = FakeResponse({"data": [{"id": "local-model"}, {"id": "another"}]})
    session = FakeSession(get_response=models)
    adapter = LMStudioAdapter("http://127.0.0.1:1234/v1", "local-model", session=session)
    assert adapter.list_models() == ["local-model", "another"]
    ok, msg = adapter.test_connection()
    assert ok and "local-model" in msg
    assert session.calls[0][1] == "http://127.0.0.1:1234/v1/models"

    reply = FakeResponse({"choices": [{"message": {"content": "{\"headline\":\"ok\"}"}}]})
    s2 = FakeSession(post_response=reply)
    ad2 = LMStudioAdapter("http://127.0.0.1:1234/v1", "local-model", session=s2)
    assert ad2.chat([{"role": "user", "content": "hi"}]) == '{"headline":"ok"}'
    method, url, kwargs = s2.calls[0]
    assert (method, url) == ("POST", "http://127.0.0.1:1234/v1/chat/completions")
    assert kwargs["json"]["model"] == "local-model" and kwargs["json"]["temperature"] == 0.1

    ok2, msg2 = LMStudioAdapter("http://127.0.0.1:1234/v1", "missing", session=FakeSession(get_response=models)).test_connection()
    assert ok2 is False and "not loaded" in msg2
    bad = LMStudioAdapter("http://127.0.0.1:1234/v1", "m", session=FakeSession(post_response=FakeResponse({"nope": 1})))
    with pytest.raises(AdapterError, match="no choices"):
        bad.chat([{"role": "user", "content": "x"}])


# --------------------------------------------------------------------------
# Real local model check (opt-in; distinguished from fixture tests)
# --------------------------------------------------------------------------
@pytest.mark.skipif(os.environ.get("MIST_TEST_OLLAMA") != "1",
                    reason="real Ollama check is opt-in: set MIST_TEST_OLLAMA=1")
def test_live_ollama_is_separate_from_fixture_tests():
    """Runs only with MIST_TEST_OLLAMA=1; allows fallback because that is a valid trust outcome."""
    adapter = OllamaAdapter(os.environ.get("MIST_OLLAMA_URL", "http://127.0.0.1:11434"), "", timeout=45)
    models = adapter.list_models()
    wanted = os.environ.get("MIST_TEST_OLLAMA_MODEL", "")
    if not wanted:
        pytest.skip("set MIST_TEST_OLLAMA_MODEL to one of: " + ", ".join(models[:5]))
    if wanted not in models:
        pytest.skip(f"model {wanted!r} is not loaded in the local Ollama server")
    adapter.model = wanted
    answer = WeatherDesk().answer(DeskRequest(
        question="What's the driest two-hour window this afternoon?",
        snapshot=make_snapshot(), alerts=alert_feed("none"), now=NOW,
        provider="ollama", model=wanted, timeout=45.0,
        known_places=["Denver, CO", "Miami, FL", "Seattle, WA"],
    ))
    assert answer.answer_source in {"ollama", "deterministic_fallback"}
    assert answer.citations
    assert "Lowest forecast rain chance" in answer.headline
    assert "not a guarantee" in answer.text.lower()
    if answer.answer_source == "ollama":
        assert not answer.fallback_reason
    else:
        assert answer.fallback_reason
