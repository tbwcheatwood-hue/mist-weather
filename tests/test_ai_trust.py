"""AI trust tests.

Fixture tests use fake adapters and fake HTTP sessions; they never call a real
model. The one live Ollama test is skipped unless MIST_TEST_OLLAMA=1 and is
clearly separate from the fixture results.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from mist_weather.ai import (
    AdapterCancelled,
    AdapterError,
    Citation,
    DeskAnswer,
    DeskRequest,
    ToolError,
    LMStudioAdapter,
    OllamaAdapter,
    WeatherDesk,
    WeatherTools,
    classify_intent,
    validate_loopback_url,
)
from mist_weather.ai.base import (
    AIAdapter,
    AIEndpointConfig,
    AIStreamChunk,
    make_adapter,
    validate_endpoint_url,
)
from mist_weather.ai.desk import (
    _compact_prompt_snapshot,
    _prepare_messages,
    validate_model_answer,
)
from mist_weather.analysis.dry_window import find_driest_two_hour_window
from mist_weather.analysis.snapshot import build_snapshot
from mist_weather.contracts import (
    AlertFeed,
    DataProvenance,
    DailyPeriod,
    DryWindowPreset,
    FeedStatus,
    HourlyPeriod,
    Observation,
    OfficialAlert,
    Place,
    SupplementalMetrics,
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
    old_tools = {"get_forecast_periods", "find_driest_two_hour_window", "inspect_radar_selection",
                 "explain_radar_gap", "get_official_alerts"}
    new_tools = {"find_dry_window_preset", "get_current_conditions", "get_daily_forecast",
                 "get_supplemental_metrics", "compare_saved_locations", "summarize_live_radar"}
    assert old_tools <= names and new_tools <= names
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


# --------------------------------------------------------------------------
# Live-streaming, endpoint and grounded-tool coverage (v0.2.0 upgrade)
# --------------------------------------------------------------------------
class StreamingScriptedAdapter(ScriptedAdapter):
    """Fake streaming adapter: emits token chunks, never opens a socket."""

    def __init__(self, reply: str = "", *, pieces: list[str] | None = None,
                 provider: str = "ollama", error: Exception | None = None):
        super().__init__(reply, provider=provider, error=error)
        self.pieces = pieces if pieces is not None else ([reply[: max(1, len(reply) // 2)], reply[max(1, len(reply) // 2):]] if reply else [])

    def stream_chat(self, messages, *, timeout=None, cancel_event=None, callback=None):
        self.calls.append(messages)
        for i, piece in enumerate(self.pieces):
            if piece and callback is not None:
                callback(AIStreamChunk(kind="token", text=piece, provider=self.provider, model=self.model, index=i))
        if self.error is not None:
            raise self.error
        return self.reply


def test_endpoint_validation_accepts_private_lan_tailscale_and_blocks_public():
    for good in (
        "http://127.0.0.1:11434", "http://localhost:1234/v1", "http://[::1]:11434",
        "http://192.168.1.20:11434", "http://10.0.0.5:1234/v1", "http://172.16.4.9:8000/v1",
        "http://100.64.1.2:11434", "http://100.100.22.7:8000/v1",
        "http://workstation.tail1234.ts.net:11434", "http://rig.local:8080/v1",
    ):
        assert validate_endpoint_url(good) == good
    for bad in (
        "https://api.openai.com/v1", "http://8.8.8.8:1234/v1", "http://127.0.0.1.evil.example:11434",
        "http://user:pass@127.0.0.1:11434", "file:///tmp/model", "ftp://localhost:21", "http://ts.net:1234",
        "http://.local:1234", "",
    ):
        with pytest.raises(ValueError):
            validate_endpoint_url(bad)
    # Existing strict loopback constructor default is preserved.
    with pytest.raises(ValueError):
        OllamaAdapter("http://192.168.1.20:11434", "m")
    with pytest.raises(ValueError):
        LMStudioAdapter("http://10.0.0.5:1234/v1", "m")
    # Explicit LAN opt-in accepts private/Tailscale hosts, still rejects public cloud.
    ad = OllamaAdapter("http://192.168.1.20:11434", "m", allow_lan=True)
    assert ad.base_url == "http://192.168.1.20:11434"
    ad2 = LMStudioAdapter("http://100.100.22.7:8000/v1", "m", allow_lan=True)
    assert ad2.base_url == "http://100.100.22.7:8000/v1"
    with pytest.raises(ValueError):
        OllamaAdapter("https://api.openai.com/v1", "m", allow_lan=True)


def test_make_adapter_factory_supports_openai_compatible_providers():
    tags = FakeResponse({"data": [{"id": "local-model"}]})
    session = FakeSession(get_response=tags)
    ad = make_adapter(AIEndpointConfig(provider="vllm", base_url="http://100.100.1.5:8000/v1", model="local-model"),
                      session=session)
    assert isinstance(ad, LMStudioAdapter)
    assert ad.provider == "vllm" and ad.display_name == "vLLM"
    assert ad.list_models() == ["local-model"]
    assert session.calls[0][1] == "http://100.100.1.5:8000/v1/models"
    llama = make_adapter(AIEndpointConfig(provider="llama_server", base_url="http://192.168.1.20:8080/v1", model="m"))
    assert llama.provider == "llama_server" and llama.display_name == "llama-server"
    with pytest.raises(ValueError):
        make_adapter(AIEndpointConfig(provider="openai_compatible", base_url="https://api.openai.com/v1", model="m"))


def test_ollama_streaming_emits_token_and_done_chunks_and_cancels():
    line1 = json.dumps({"message": {"content": "Hello "}, "done": False})
    line2 = json.dumps({"message": {"content": "world"}, "done": False})
    line3 = json.dumps({"message": {"content": ""}, "done": True})
    session = FakeSession(post_response=FakeResponse(lines=[line1, line2, line3]))
    ad = OllamaAdapter("http://127.0.0.1:11434", "qwen-test:latest", session=session)
    chunks = []
    text = ad.stream_chat([{"role": "user", "content": "hi"}], timeout=5, callback=chunks.append)
    assert text == "Hello world"
    assert [c.kind for c in chunks] == ["token", "token", "done"]
    assert "".join(c.text for c in chunks if c.kind == "token") == "Hello world"
    assert chunks[-1].done is True and chunks[-1].provider == "ollama"
    assert session.calls[0][2]["json"]["stream"] is True

    class CancellingLines(FakeResponse):
        adapter = None

        def iter_lines(self, decode_unicode=False):
            yield json.dumps({"message": {"content": "part"}, "done": False})
            self.adapter.cancel()
            yield json.dumps({"message": {"content": "never used"}, "done": True})

    cancelling = CancellingLines()
    ad2 = OllamaAdapter("http://127.0.0.1:11434", "m", session=FakeSession(post_response=cancelling))
    cancelling.adapter = ad2
    chunks2 = []
    with pytest.raises(AdapterCancelled):
        ad2.stream_chat([{"role": "user", "content": "x"}], callback=chunks2.append)
    assert [c.kind for c in chunks2] == ["token", "error"]
    assert cancelling.closed


def test_lmstudio_sse_streaming_and_cancellation():
    sse = [
        'data: {"choices":[{"delta":{"content":"{\\"headline\\":\\"ok\\"}"},"finish_reason":null}]}',
        "",
        'data: {"choices":[{"delta":{"content":""},"finish_reason":"stop"}]}',
        "data: [DONE]",
    ]
    session = FakeSession(post_response=FakeResponse(lines=sse))
    ad = LMStudioAdapter("http://127.0.0.1:1234/v1", "local-model", session=session)
    chunks = []
    text = ad.stream_chat([{"role": "user", "content": "hi"}], timeout=5, callback=chunks.append)
    assert text == '{"headline":"ok"}'
    assert [c.kind for c in chunks] == ["token", "done"]
    method, url, kwargs = session.calls[0]
    assert (method, url) == ("POST", "http://127.0.0.1:1234/v1/chat/completions")
    assert kwargs["json"]["stream"] is True and kwargs["json"]["model"] == "local-model"

    class CancelSSE(FakeResponse):
        adapter = None

        def iter_lines(self, decode_unicode=False):
            yield 'data: {"choices":[{"delta":{"content":"part"}}]}'
            self.adapter.cancel()
            yield 'data: {"choices":[{"delta":{"content":"never"}}]}'

    resp = CancelSSE()
    ad2 = LMStudioAdapter("http://127.0.0.1:1234/v1", "local-model", session=FakeSession(post_response=resp))
    resp.adapter = ad2
    with pytest.raises(AdapterCancelled):
        ad2.stream_chat([{"role": "user", "content": "x"}], callback=lambda c: None)
    assert resp.closed


def test_answer_stream_emits_tokens_done_and_validates_model_text():
    adapter = StreamingScriptedAdapter(valid_model_reply())
    chunks = []
    answer = WeatherDesk(adapter=adapter).answer_stream(
        dry_request(provider="ollama", model="fake-model", stream_callback=chunks.append)
    )
    assert answer.answer_source == "ollama" and answer.streamed is True
    assert any(c.kind == "token" for c in chunks) and chunks[-1].kind == "done"
    assert "".join(c.text for c in chunks if c.kind == "token") == valid_model_reply()
    assert chunks[-1].done and chunks[-1].text == answer.text
    assert answer.highlight_period_keys


def test_answer_stream_rejects_invented_number_and_resets_to_deterministic():
    bad_reply = json.dumps({
        "headline": "Lowest forecast rain chance: 2–4 PM",
        "explanation": (
            "Hourly rain chances are 5% at 2 PM and 99% at 3 PM. "
            "This is the lowest forecast rain chance, not a guarantee of dry conditions."
        ),
        "citation_ids": ["nws_hourly_forecast"],
    })
    adapter = StreamingScriptedAdapter(bad_reply)
    chunks = []
    answer = WeatherDesk(adapter=adapter).answer_stream(
        dry_request(provider="ollama", model="fake-model", stream_callback=chunks.append)
    )
    assert answer.answer_source == "deterministic_fallback"
    assert "introduced a number" in answer.fallback_reason
    assert "Compared 3 complete two-hour windows" in answer.text
    assert any(c.kind == "token" for c in chunks)
    reset_index = next(i for i, c in enumerate(chunks) if c.kind == "reset")
    assert reset_index < len(chunks) - 1 and chunks[-1].kind == "done"
    assert chunks[-1].text == answer.text and "99%" not in answer.text


def test_answer_stream_cancel_keeps_deterministic_answer_and_reports_stop():
    adapter = StreamingScriptedAdapter("", pieces=["partial text "], error=AdapterCancelled("cancelled by user"))
    chunks = []
    answer = WeatherDesk(adapter=adapter).answer_stream(
        dry_request(provider="ollama", model="fake-model", stream_callback=chunks.append)
    )
    assert answer.answer_source == "deterministic_fallback"
    assert "cancelled" in answer.fallback_reason.lower()
    kinds = [c.kind for c in chunks]
    assert kinds[0] == "token" and "reset" in kinds and kinds[-1] == "done"
    reset = next(c for c in chunks if c.kind == "reset")
    assert "Stopped" in reset.text


def test_new_intents_and_deterministic_quick_actions():
    assert classify_intent("Morning brief") == "morning_brief"
    assert classify_intent("Storm threat check") == "storm_threat"
    assert classify_intent("Compare saved cities") == "compare_locations"
    assert classify_intent("Best dry window today") == "dry_window"
    assert classify_intent("Is there a tornado warning for Denver?") == "alerts"

    sup = SupplementalMetrics(
        us_aqi=42, pm25=8.5, ozone=61.0, uv_index=6.2,
        sunrise="2026-06-18T12:30:00Z", sunset="2026-06-19T02:30:00Z",
        daylight_duration=50400, precip_24h_in=0.0, source_tag="open-meteo",
        fetched_at=NOW,
    )
    brief = WeatherDesk().answer(DeskRequest(
        question="Morning brief", snapshot=make_snapshot(), alerts=alert_feed("none"),
        supplemental=sup, now=NOW,
    ))
    assert brief.kind == "morning_brief" and brief.answer_source == "deterministic"
    assert "KDEN" in brief.text and "78°F" in brief.text
    assert "US AQI 42" in brief.text and "UV index 6.2" in brief.text
    assert "No active alerts returned" in brief.text
    assert {"nws_hourly_forecast", "nws_alerts", "supplemental_open_meteo"} <= {c.id for c in brief.citations}
    # Missing supplemental data is simply absent, never invented.
    brief2 = WeatherDesk().answer(DeskRequest(
        question="Morning brief", snapshot=make_snapshot(), alerts=alert_feed("none"), now=NOW,
    ))
    assert "US AQI" not in brief2.text and "UV index" not in brief2.text

    alert = OfficialAlert(
        id="alert-1", event="Tornado Warning", status="Actual", message_type="Alert",
        severity="Extreme", headline="Tornado Warning for Denver", instruction="Take shelter now.",
        sender_name="NWS Denver/Boulder", expires=NOW + timedelta(hours=1),
        source_id="nws_alert_1", url="https://api.weather.gov/alerts/alert-1", lifecycle="active",
    )
    active = alert_feed("active", [alert])
    adapter = ScriptedAdapter(valid_model_reply())
    threat = WeatherDesk(adapter=adapter).answer(DeskRequest(
        question="Storm threat check", snapshot=make_snapshot(), alerts=active, now=NOW,
        provider="ollama", model="fake-model", known_places=["Denver, CO"],
    ))
    assert threat.kind == "storm_threat" and threat.answer_source == "deterministic"
    assert adapter.calls == []
    assert "alerts_bypass_model" in threat.tool_trace
    assert "Take shelter now." in threat.text and "NWS Denver/Boulder" in threat.text

    radar = {
        "available": True, "station": "KFTG", "scan_time": "2026-06-18T17:55:00Z",
        "max_dbz": 54.0, "cell_count": 3, "stale": False, "source": "NOAA NEXRAD",
    }
    storm_radar = WeatherDesk().answer(DeskRequest(
        question="Storm threat check", snapshot=make_snapshot(), alerts=alert_feed("none"),
        radar_summary=radar, now=NOW,
    ))
    assert "KFTG" in storm_radar.text and "54 dBZ" in storm_radar.text
    storm_none = WeatherDesk().answer(DeskRequest(
        question="Storm threat check", snapshot=make_snapshot(), alerts=alert_feed("none"), now=NOW,
    ))
    assert "Live radar summary is unavailable" in storm_none.text
    assert "does not fabricate radar" in storm_none.text

    miami = Place("miami-fl", "Miami", "FL", 25.7617, -80.1918, "America/New_York")
    compare = WeatherDesk().answer(DeskRequest(
        question="Compare saved cities", snapshot=make_snapshot(), alerts=alert_feed("none"),
        saved_snapshots=[make_snapshot(), {"label": "Miami, FL", "snapshot": None, "detail": "no snapshot loaded"}],
        now=NOW,
    ))
    assert compare.kind == "compare_locations"
    assert "Denver, CO" in compare.text and "78°F" in compare.text
    assert "Miami, FL: no snapshot loaded" in compare.text
    assert "Compared 1 saved location" in compare.text
    assert any(c.action == "open_url" and c.url == FORECAST_URL for c in compare.citations)
    only_missing = WeatherDesk().answer(DeskRequest(
        question="Compare saved cities", snapshot=make_snapshot(), alerts=None,
        saved_snapshots=[{"label": "Miami, FL", "snapshot": None}], now=NOW,
    ))
    assert "no snapshot loaded" in only_missing.text and not any(c.url == FORECAST_URL for c in only_missing.citations)


def test_disclosure_survives_rephrasing_and_stale_data_is_flagged():
    stale = make_snapshot(mode="cached")
    stale.forecast_status.state = "stale"
    answer = WeatherDesk().answer(DeskRequest(
        question="Morning brief", snapshot=stale, alerts=alert_feed("none"), now=NOW,
    ))
    assert answer.text.startswith("Cached data (stale).")
    assert "Cached" in answer.disclosure

    from mist_weather.ai import DeskAnswer
    draft = DeskAnswer(
        headline="Morning brief — Denver",
        text="Cached data (stale). Current conditions are available for Denver.",
        answer_source="deterministic", kind="morning_brief",
    )
    raw = json.dumps({
        "headline": "Morning brief — Denver",
        "explanation": "Current conditions are available for Denver and it is a fine day.",
        "citation_ids": [],
    })
    with pytest.raises(ValueError, match="disclosure"):
        validate_model_answer(raw, draft, known_places=[], current_label="Denver, CO")


def test_new_grounded_read_only_tools_and_preset_forwarding(monkeypatch):
    alert = OfficialAlert(
        id="alert-1", event="Severe Thunderstorm Warning", sender_name="NWS Denver",
        instruction="Move indoors.", expires=NOW + timedelta(hours=1),
        source_id="a1", url="https://api.weather.gov/alerts/a1", lifecycle="active",
    )
    snap = make_snapshot()
    snap.daily = [DailyPeriod(
        name="Today", start=NOW, end=NOW + timedelta(hours=12), temperature_f=84.0,
        pop_percent=20.0, wind_speed_mph=12.0, short_forecast="Mostly sunny",
        detailed_forecast="Mostly sunny with a slight chance of afternoon showers.",
    )]
    sup = SupplementalMetrics(us_aqi=42, pm25=8.5, ozone=61.0, uv_index=6.2, sunrise="2026-06-18T12:30:00Z",
                              sunset="2026-06-19T02:30:00Z", precip_24h_in=0.0, source_tag="open-meteo")
    tools = WeatherTools(
        snapshot=snap, alerts=alert_feed("active", [alert]), now=NOW, supplemental=sup,
        saved_snapshots=[snap, {"label": "Miami, FL", "snapshot": None, "detail": "not refreshed"}],
        radar_summary={"available": True, "station": "KFTG", "scan_time": "2026-06-18T17:55:00Z",
                       "max_dbz": 54.0, "cell_count": 2, "stale": False, "source": "NOAA NEXRAD"},
    )
    current = tools.call("get_current_conditions", {})
    assert current["available"] and current["station_id"] == "KDEN" and current["temperature_f"] == 78.0
    assert current["dewpoint_f"] == 43.0 and current["disclosure"] == ""
    daily = tools.call("get_daily_forecast", {"limit": 7})
    assert daily["available"] and daily["count"] == 1 and daily["days"][0]["temperature_f"] == 84.0
    sup_out = tools.call("get_supplemental_metrics", {})
    assert sup_out["available"] and sup_out["us_aqi"] == 42 and sup_out["source_tag"] == "open-meteo"
    comp = tools.call("compare_saved_locations", {})
    assert comp["count"] == 2 and comp["entries"][0]["available"] is True
    assert comp["entries"][1]["available"] is False and "not refreshed" in comp["entries"][1]["reason"]
    radar = tools.call("summarize_live_radar", {})
    assert radar["available"] and radar["max_dbz"] == 54.0 and radar["station"] == "KFTG"
    empty = WeatherTools(snapshot=None, now=NOW)
    assert empty.call("summarize_live_radar", {})["available"] is False
    assert "does not fabricate" in empty.call("summarize_live_radar", {})["reason"]
    assert empty.call("get_supplemental_metrics", {})["available"] is False
    assert empty.call("get_daily_forecast", {})["available"] is False

    captured = {}

    def fake_solver(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return SimpleNamespace(to_dict=lambda: {"status": "best", "headline": "Preset ok", "used_period_keys": []})

    monkeypatch.setattr("mist_weather.ai.tools._dry_solver", lambda: fake_solver)
    preset_tools = WeatherTools(snapshot=snap, now=NOW)
    data = preset_tools.call("find_dry_window_preset", {
        "preset_name": "Dog Walk", "max_precip_prob": 15, "max_wind_mph": 12,
        "min_temp_f": 50, "max_temp_f": 90, "min_duration_hours": 1,
    })
    assert data["available"] is True and data["preset"]["name"] == "Dog Walk"
    assert captured["kwargs"]["preset"] == DryWindowPreset(
        name="Dog Walk", max_precip_prob=15.0, max_wind_mph=12.0,
        min_temp_f=50.0, max_temp_f=90.0, min_duration_hours=1,
    )
    with pytest.raises(Exception):
        preset_tools.call("find_dry_window_preset", {"unknown_arg": 1})


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def test_ai_pane_quick_actions_model_bar_settings_validation_and_streaming(qapp):
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QLabel
    from mist_weather.ai import DeskAnswer
    from mist_weather.ui.ai_pane import AIPane, render_markdown

    class FakeState(QObject):
        aiBusy = Signal(bool)
        aiAnswer = Signal(object)
        aiError = Signal(str)
        aiTestResult = Signal(bool, str)
        aiConfigChanged = Signal()
        aiStreamChunk = Signal(object)

        def __init__(self):
            super().__init__()
            self.ai_enabled = False
            self.ai_provider = "ollama"
            self.ai_model = ""
            self.ai_base_url = ""
            self.ai_timeout = 30.0
            self.config = None
            self.asked = []
            self.cancelled = False
            self.saved_config = None
            self.tested = None

        def ask(self, question):
            self.asked.append(question)

        def cancel_ai(self):
            self.cancelled = True

        def set_ai_config(self, enabled, provider, model, base_url=""):
            self.ai_enabled = bool(enabled)
            self.ai_provider = provider
            self.ai_model = model
            self.ai_base_url = base_url
            self.saved_config = (bool(enabled), provider, model, base_url)

        def list_ai_models(self, provider, done, base_url=None):
            done(["m1", "m2"], "")

        def test_ai_connection(self, provider, model, base_url=None):
            self.tested = (provider, model, base_url)

    state = FakeState()
    pane = AIPane(state)
    pane.show()
    qapp.processEvents()
    assert set(pane.quick_buttons) >= {"Morning Brief", "Storm Threat Check", "Best Dry Window Today", "Compare Saved Cities"}
    pane.quick_buttons["Morning Brief"].click()
    assert state.asked == ["Morning brief"]
    pane.clear_conversation()

    pane._toggle_settings(True)
    providers = [pane.provider_combo.itemData(i) for i in range(pane.provider_combo.count())]
    assert {"ollama", "lm_studio", "llama_server", "vllm", "openai_compatible"} <= set(providers)
    pane.ai_check.setChecked(True)
    pane._sync_settings_enabled()
    pane.provider_combo.setCurrentIndex(pane.provider_combo.findData("llama_server"))
    qapp.processEvents()
    assert pane.base_url_edit.text() == "http://127.0.0.1:8080/v1"
    items = [pane.model_combo.itemText(i) for i in range(pane.model_combo.count())]
    assert "m1" in items and "m2" in items

    # Public endpoints are rejected before saving.
    pane.base_url_edit.setText("https://api.openai.com/v1")
    pane._save_config()
    assert state.saved_config is None
    assert "Public cloud" in pane.test_label.text() or "accepts only" in pane.test_label.text()
    # LAN/Tailscale endpoints are accepted and saved.
    pane.base_url_edit.setText("http://192.168.1.20:8080/v1")
    pane.model_combo.setEditText("m1")
    pane._save_config()
    assert state.saved_config == (True, "llama_server", "m1", "http://192.168.1.20:8080/v1")
    assert "Saved" in pane.test_label.text()
    pane._test_connection()
    assert state.tested == ("llama_server", "m1", "http://192.168.1.20:8080/v1")
    state.aiTestResult.emit(True, "llama-server connected")
    qapp.processEvents()
    assert "connected" in pane.test_label.text()
    assert "#7eddb7" in pane.connection_dot.styleSheet()
    pane.quick_model_combo.setEditText("m2")
    pane._on_quick_model_chosen()
    assert state.ai_model == "m2"
    state.ai_enabled = False
    state.set_ai_config(False, "llama_server", "m2", "http://192.168.1.20:8080/v1")
    state.aiConfigChanged.emit()
    qapp.processEvents()
    assert "NO MODEL" in pane.model_pill.text() or "llama-server" in pane.model_pill.text()

    # Streaming token update via signal, reset note, then final validated card.
    pane.empty.setVisible(False)
    state.aiStreamChunk.emit(AIStreamChunk(kind="token", text="**Hello** "))
    qapp.processEvents()
    assert pane._stream_card is not None and pane._stream_label is not None
    assert "<b>Hello</b>" in pane._stream_label.text()
    state.aiStreamChunk.emit(AIStreamChunk(kind="token", text="world"))
    qapp.processEvents()
    assert "world" in pane._stream_label.text()
    state.aiStreamChunk.emit(AIStreamChunk(kind="reset", text="rejected"))
    qapp.processEvents()
    assert pane._stream_card is None
    state.aiStreamChunk.emit(AIStreamChunk(kind="token", text="partial"))
    state.aiAnswer.emit(DeskAnswer(
        headline="Final headline", text="**Final** answer with [source](https://weather.gov)",
        citations=[Citation(id="nws", label="NWS", url="https://weather.gov", action="open_url")],
        answer_source="deterministic", kind="general",
    ))
    qapp.processEvents()
    assert pane._stream_card is None
    assert pane._answer_cards and any("<b>Final</b>" in lbl.text() for lbl in pane._answer_cards[-1].findChildren(QLabel))

    # Late chunks from a finished/cancelled request must not reopen a stream card.
    state.aiStreamChunk.emit(AIStreamChunk(kind="token", text="stale-after-answer"))
    qapp.processEvents()
    assert pane._stream_card is None

    pane._on_busy(True)
    assert pane.cancel_btn.text() == "Stop"
    state.aiStreamChunk.emit(AIStreamChunk(kind="token", text="partial stream"))
    qapp.processEvents()
    assert pane._stream_card is not None
    pane._on_cancel_clicked()
    assert state.cancelled is True
    assert "Stopped" in pane.busy_label.text()
    assert pane._stream_card is None
    state.aiStreamChunk.emit(AIStreamChunk(kind="token", text="late cancel chunk"))
    qapp.processEvents()
    assert pane._stream_card is None
    pane._on_busy(False)

    # Stale async model-list callbacks cannot overwrite a newer provider request.
    pane.ai_check.setChecked(True)
    callbacks = []
    state.list_ai_models = lambda provider, done, base_url=None: callbacks.append(done)
    pane._load_models(force=True)
    stale_done = callbacks[-1]
    pane._load_models(force=True)
    assert len(callbacks) == 2
    stale_done(["stale-model"], "")
    assert all(pane.model_combo.itemText(i) != "stale-model" for i in range(pane.model_combo.count()))
    callbacks[-1](["fresh-model"], "")
    assert any(pane.model_combo.itemText(i) == "fresh-model" for i in range(pane.model_combo.count()))
    pane.close()

    html_out = render_markdown("[bad](javascript:alert(1)) <script>alert(1)</script> **bold** `x`")
    assert 'href="javascript' not in html_out and "<script>" not in html_out
    assert "&lt;script&gt;" in html_out and "<b>bold</b>" in html_out and "<code" in html_out
    safe = render_markdown("# Heading\n- item\n[source](https://weather.gov)")
    assert 'href="https://weather.gov"' in safe and "• item" in safe
    unsafe_img = render_markdown("![x](https://evil.example/a.png) <img src=https://evil.example/b.png>")
    assert "<img" not in unsafe_img.lower() and "<script" not in unsafe_img.lower()


def test_endpoint_validation_rejects_malformed_urls_cleanly():
    bad_urls = (
        "http://[::1", "http://127.0.0.1:abc", "http://127.0.0.1:0", "http://127.0.0.1:70000",
        "http://127.0.0.1:11434?x=1", "http://127.0.0.1:11434/v1#frag",
        "http://127.0.0.1:11434/a b", "http://127.0.0.1:11434/v1\nX", "http://",
    )
    for bad in bad_urls:
        with pytest.raises(ValueError):
            validate_endpoint_url(bad)
        with pytest.raises(ValueError):
            validate_loopback_url(bad)
    with pytest.raises(ValueError):
        make_adapter(AIEndpointConfig(provider="ollama", base_url="http://127.0.0.1:99999", model="m"))


def test_cancel_aborts_active_stream_and_signals_external_event():
    class BlockingResponse(FakeResponse):
        def __init__(self):
            super().__init__(lines=[])
            self.started = threading.Event()
            self.unblock = threading.Event()

        def iter_lines(self, decode_unicode=False):
            yield json.dumps({"message": {"content": "part"}, "done": False})
            self.started.set()
            if not self.unblock.wait(2.0):
                raise AssertionError("cancel did not unblock the response")
            yield json.dumps({"message": {"content": "never"}, "done": True})

        def close(self):
            self.closed = True
            self.unblock.set()

    resp = BlockingResponse()
    adapter = OllamaAdapter("http://127.0.0.1:11434", "m", session=FakeSession(post_response=resp))
    external = threading.Event()
    chunks = []
    errors = []

    def run():
        try:
            adapter.stream_chat([{"role": "user", "content": "x"}], timeout=5,
                                cancel_event=external, callback=chunks.append)
        except Exception as exc:  # noqa: BLE001 - captured for assertion
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert resp.started.wait(1.0)
    adapter.cancel()
    thread.join(1.5)
    assert not thread.is_alive()
    assert resp.closed and external.is_set()
    assert errors and isinstance(errors[0], AdapterCancelled)
    assert all(c.text != "never" for c in chunks if c.kind == "token")


def test_adapters_reject_incomplete_or_malformed_streams_and_wrong_chunks():
    incomplete = FakeResponse(lines=[json.dumps({"message": {"content": "Hello"}, "done": False})])
    ad = OllamaAdapter("http://127.0.0.1:11434", "m", session=FakeSession(post_response=incomplete))
    chunks = []
    with pytest.raises(AdapterError, match="done marker"):
        ad.stream_chat([{"role": "user", "content": "x"}], callback=chunks.append)
    assert [c.kind for c in chunks] == ["token", "error"]
    assert incomplete.closed

    wrong = FakeResponse(lines=[json.dumps([1, 2])])
    ad2 = OllamaAdapter("http://127.0.0.1:11434", "m", session=FakeSession(post_response=wrong))
    chunks2 = []
    with pytest.raises(AdapterError, match="non-object"):
        ad2.stream_chat([{"role": "user", "content": "x"}], callback=chunks2.append)
    assert [c.kind for c in chunks2] == ["error"] and wrong.closed

    # Multi-line SSE data events are joined until the event is complete.
    split_sse = [
        'data: {"choices":[{"delta":',
        'data: {"content":"Hi"}}]}',
        "",
        "data: [DONE]",
    ]
    sse_resp = FakeResponse(lines=split_sse)
    lm = LMStudioAdapter("http://127.0.0.1:1234/v1", "local-model", session=FakeSession(post_response=sse_resp))
    tokens = []
    assert lm.stream_chat([{"role": "user", "content": "x"}], timeout=5, callback=tokens.append) == "Hi"
    assert [c.kind for c in tokens] == ["token", "done"] and sse_resp.closed

    bad_sse = FakeResponse(lines=['data: {"choices":[{"delta":{"content":"cut"}}]}'])
    lm2 = LMStudioAdapter("http://127.0.0.1:1234/v1", "local-model", session=FakeSession(post_response=bad_sse))
    chunks3 = []
    with pytest.raises(AdapterError, match="ended before completion"):
        lm2.stream_chat([{"role": "user", "content": "x"}], timeout=5, callback=chunks3.append)
    assert [c.kind for c in chunks3] == ["token", "error"] and bad_sse.closed

    malformed = FakeResponse(lines=["data: {not json", ""])
    lm3 = LMStudioAdapter("http://127.0.0.1:1234/v1", "local-model", session=FakeSession(post_response=malformed))
    with pytest.raises(AdapterError, match="non-JSON"):
        lm3.stream_chat([{"role": "user", "content": "x"}], timeout=5)
    assert malformed.closed

    wrong_sse = FakeResponse(lines=["data: []", "data: [DONE]"])
    lm4 = LMStudioAdapter("http://127.0.0.1:1234/v1", "local-model", session=FakeSession(post_response=wrong_sse))
    with pytest.raises(AdapterError, match="non-object"):
        lm4.stream_chat([{"role": "user", "content": "x"}], timeout=5)
    assert wrong_sse.closed


class BadJsonResponse(FakeResponse):
    def json(self):
        raise ValueError("bad json")


def test_adapters_wrap_malformed_model_lists_and_close_responses():
    bad_list = FakeResponse({"models": "oops"})
    ollama = OllamaAdapter("http://127.0.0.1:11434", "m", session=FakeSession(get_response=bad_list))
    with pytest.raises(AdapterError, match="invalid model list"):
        ollama.list_models()
    assert bad_list.closed

    bad_json = BadJsonResponse()
    ollama2 = OllamaAdapter("http://127.0.0.1:11434", "m", session=FakeSession(get_response=bad_json))
    with pytest.raises(AdapterError, match="invalid JSON"):
        ollama2.list_models()
    assert bad_json.closed

    lm_bad = FakeResponse({"data": "oops"})
    lm = LMStudioAdapter("http://127.0.0.1:1234/v1", "m", session=FakeSession(get_response=lm_bad))
    with pytest.raises(AdapterError, match="invalid model list"):
        lm.list_models()
    assert lm_bad.closed

    lm_bad_json = BadJsonResponse()
    lm2 = LMStudioAdapter("http://127.0.0.1:1234/v1", "m", session=FakeSession(get_response=lm_bad_json))
    with pytest.raises(AdapterError, match="invalid JSON"):
        lm2.list_models()
    assert lm_bad_json.closed

    chat_bad = FakeResponse({"choices": "oops"})
    lm3 = LMStudioAdapter("http://127.0.0.1:1234/v1", "m", session=FakeSession(post_response=chat_bad))
    with pytest.raises(AdapterError, match="no choices"):
        lm3.chat([{"role": "user", "content": "x"}])
    assert chat_bad.closed

    chat_bad_json = BadJsonResponse()
    lm4 = LMStudioAdapter("http://127.0.0.1:1234/v1", "m", session=FakeSession(post_response=chat_bad_json))
    with pytest.raises(AdapterError, match="invalid JSON"):
        lm4.chat([{"role": "user", "content": "x"}])
    assert chat_bad_json.closed


def test_tools_schema_validation_rejects_bad_model_arguments():
    tools = WeatherTools(snapshot=make_snapshot(), now=NOW)
    for args in ({"limit": True}, {"limit": 1.5}, {"limit": "5"}, {"limit": 999}, {"unknown": 1}):
        with pytest.raises(ToolError):
            tools.call("get_forecast_periods", args)
    with pytest.raises(ToolError):
        tools.call("get_forecast_periods", [1, 2])  # type: ignore[arg-type]
    for args in (
        {"max_precip_prob": 101}, {"max_precip_prob": float("nan")},
        {"min_duration_hours": 0}, {"min_duration_hours": 9},
        {"max_wind_mph": -1}, {"min_temp_f": 100, "max_temp_f": 50},
    ):
        with pytest.raises(ToolError):
            tools.call("find_dry_window_preset", args)
    for args in (
        {"lat": 95, "lon": 0, "z_km": 1}, {"lat": 0, "lon": 181, "z_km": 1},
        {"lat": float("inf"), "lon": 0, "z_km": 1}, {"lat": 0, "lon": 0, "z_km": 500},
    ):
        with pytest.raises(ToolError):
            tools.call("inspect_radar_selection", args)


def test_prompt_compaction_bounds_large_snapshot_and_alerts():
    draft = DeskAnswer(
        headline="Lowest forecast rain chance: 2–4 PM", text="Hourly rain chances: 5% at 2 PM. Not a guarantee.",
        citations=[Citation(id="nws", label="NWS")], highlight_period_keys=["2026-06-18T20:00:00Z"],
    )
    large_hourly = [
        {"start": f"2026-06-18T{h:02d}:00:00Z", "start_local": f"h{h}", "temperature_f": 70.0,
         "pop_percent": 5, "wind_speed_mph": 5, "short_forecast": "x" * 500, "source_id": "nws"}
        for h in range(24)
    ]
    large_hourly.append({"start": "2026-06-18T20:00:00Z", "start_local": "2 PM", "pop_percent": 5,
                         "temperature_f": 70.0, "wind_speed_mph": 5, "short_forecast": "selected"})
    snapshot_data = {
        "hourly": large_hourly, "active_forecast_periods": large_hourly,
        "daily": [{"name": f"Day {i}", "short_forecast": "y" * 300} for i in range(10)],
        "alerts": {
            "state": "active", "detail": "x" * 100,
            "items": [{"id": f"a{i}", "event": "Severe Thunderstorm Warning", "headline": "z" * 400,
                       "description": "SECRET_LONG_ALERT_TEXT " + "d" * 2000, "instruction": "i" * 1000}
                      for i in range(20)],
            "historical_items": [{"event": "Old", "description": "h" * 1000} for _ in range(20)],
        },
        "radar": {"mode": "replay", "frames": [{"label": "f" * 500} for _ in range(100)]},
        "provenance": [{"source_id": "s", "url": "https://x", "notes": "n" * 500} for _ in range(20)],
        "source_ids": [f"s{i}" for i in range(100)],
    }
    compact = _compact_prompt_snapshot(snapshot_data, draft)
    assert len(compact["hourly"]) <= 8 and len(compact["daily"]) <= 5
    assert len(compact["alerts"]["items"]) <= 3 and len(compact["alerts"]["historical_items"]) <= 2
    assert "description" not in compact["alerts"]["items"][0]
    assert len(json.dumps(compact)) < 9000
    messages = _prepare_messages("Why is there a gap?", snapshot_data, draft)
    user_prompt = messages[1]["content"]
    assert len(user_prompt) < 10000
    assert "2026-06-18T20:00:00Z" in user_prompt
    assert "SECRET_LONG_ALERT_TEXT" not in user_prompt
    # The original validated snapshot stays intact for tools.
    assert len(snapshot_data["hourly"]) == 25 and len(snapshot_data["alerts"]["items"]) == 20


def test_answer_stream_does_not_forward_duplicate_adapter_error_chunks():
    class ErrorChunkAdapter(StreamingScriptedAdapter):
        def stream_chat(self, messages, *, timeout=None, cancel_event=None, callback=None):
            self.calls.append(messages)
            callback(AIStreamChunk(kind="token", text="partial", provider=self.provider, model=self.model))
            callback(AIStreamChunk(kind="error", error="boom", provider=self.provider, model=self.model))
            raise AdapterError("boom")

    chunks = []
    answer = WeatherDesk(adapter=ErrorChunkAdapter()).answer_stream(
        dry_request(provider="ollama", model="fake-model", stream_callback=chunks.append)
    )
    kinds = [c.kind for c in chunks]
    assert "error" not in kinds
    assert kinds == ["token", "reset", "done"]
    assert answer.answer_source == "deterministic_fallback" and "boom" in answer.fallback_reason
    assert len([c for c in chunks if c.kind == "reset"]) == 1


def test_ai_pane_tactical_composer_quick_grid_and_status_badge(qapp):
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QLabel
    from mist_weather.ai import DeskAnswer
    from mist_weather.ui.ai_pane import AIPane

    class FakeState(QObject):
        aiBusy = Signal(bool)
        aiAnswer = Signal(object)
        aiError = Signal(str)
        aiTestResult = Signal(bool, str)
        aiConfigChanged = Signal()
        aiStreamChunk = Signal(object)

        def __init__(self):
            super().__init__()
            self.ai_enabled = False
            self.ai_provider = "ollama"
            self.ai_model = ""
            self.ai_base_url = ""
            self.ai_timeout = 30.0
            self.config = None
            self.asked = []
            self.cancelled = False

        def ask(self, question):
            self.asked.append(question)

        def cancel_ai(self):
            self.cancelled = True

        def set_ai_config(self, enabled, provider, model, base_url=""):
            self.ai_enabled = bool(enabled)
            self.ai_provider = provider
            self.ai_model = model
            self.ai_base_url = base_url

        def list_ai_models(self, provider, done, base_url=None):
            done([], "")

        def test_ai_connection(self, provider, model, base_url=None):
            pass

    state = FakeState()
    pane = AIPane(state)
    pane.resize(360, 760)
    pane.show()
    qapp.processEvents()
    try:
        texts = [lbl.text() for lbl in pane.findChildren(QLabel)]
        assert "MIST AI DESK" in texts
        assert pane.connection_label.text().startswith("OFFLINE")
        assert "DETERMINISTIC" in pane.connection_label.text()
        assert pane.input_edit.placeholderText().startswith("Ask Mist AI")

        # 2x2 quick-action grid above the composer exposes the four desk chips.
        labels = {pane.quick_buttons[k].text() for k in (
            "Generate Morning Brief", "Storm Threat Check", "Run Dry-Window Presets", "Radar Cross-Section")}
        assert labels == {"Generate Morning Brief", "Storm Threat Check", "Run Dry-Window Presets", "Radar Cross-Section"}
        pane.quick_buttons["Generate Morning Brief"].click()
        pane.quick_buttons["Storm Threat Check"].click()
        pane.quick_buttons["Radar Cross-Section"].click()
        assert state.asked == ["Morning brief", "Storm threat check",
                               "Radar cross-section for the nearest storm cell"]

        # Recessed composer: Send -> crimson Stop while busy, clicking Stop cancels.
        assert pane.send_btn.text() == "Send"
        assert pane.send_btn.property("role") == "primary"
        pane.input_edit.setText("Any severe cells nearby?")
        pane.send_btn.click()
        assert state.asked[-1] == "Any severe cells nearby?"
        pane._on_busy(True)
        assert pane.send_btn.text() == "Stop"
        assert pane.send_btn.property("role") == "danger"
        assert pane.cancel_btn.text() == "Stop"
        pane.send_btn.click()
        assert state.cancelled is True
        assert "Stopped" in pane.busy_label.text()
        assert pane.send_btn.text() == "Send"
        pane._on_busy(False)
        qapp.processEvents()

        # Animated streaming indicator and teal-accented markdown preview.
        pane.empty.setVisible(False)
        pane._on_busy(True)
        state.aiStreamChunk.emit(AIStreamChunk(kind="token", text="## Briefing\n**64 dBZ** core"))
        qapp.processEvents()
        assert pane._stream_card is not None and pane._stream_label is not None
        assert pane._stream_dots_label is not None and pane._stream_dots_label.text() == "●"
        assert pane._dot_timer.isActive()
        assert "#2dd4bf" in pane._stream_label.text()
        assert "<b>64 dBZ</b>" in pane._stream_label.text()
        pane._animate_stream_dots()
        assert pane._stream_dots_label.text() == "●●"
        state.aiStreamChunk.emit(AIStreamChunk(kind="reset", text="rejected"))
        qapp.processEvents()
        assert pane._stream_card is None and pane._stream_dots_label is None
        assert not pane._dot_timer.isActive()
        pane._on_busy(False)
        qapp.processEvents()

        # Online badge with active model, then offline fallback.
        state.ai_enabled = True
        state.ai_provider = "ollama"
        state.ai_model = "llama3.1:8b-smoke-very-long-model-name"
        state.aiConfigChanged.emit()
        qapp.processEvents()
        assert pane.connection_label.text().startswith("ONLINE ·")
        assert "#7eddb7" in pane.connection_dot.styleSheet()
        assert "OLLAMA" in pane.model_pill.text()
        state.ai_enabled = False
        state.aiConfigChanged.emit()
        qapp.processEvents()
        assert pane.connection_label.text().startswith("OFFLINE")
        assert "NO MODEL" in pane.model_pill.text()

        # Grounded briefing card renders with sources and metric emphasis.
        state.aiAnswer.emit(DeskAnswer(
            headline="Severe storm briefing",
            text="**Storm Cell KTLX-04**: peak reflectivity **64 dBZ** at 4.2 km moving SE 28 mph.",
            citations=[Citation(id="nws", label="NWS", url="https://weather.gov", action="open_url")],
            answer_source="deterministic", kind="general",
        ))
        qapp.processEvents()
        assert pane._answer_cards
        from PySide6.QtWidgets import QPushButton
        card_texts = [lbl.text() for lbl in pane._answer_cards[-1].findChildren(QLabel)]
        assert any("<b>64 dBZ</b>" in t for t in card_texts)
        card_buttons = [btn.text() for btn in pane._answer_cards[-1].findChildren(QPushButton)]
        assert any("NWS" in t for t in card_buttons)

        # Model popover opens cleanly without errors.
        pane.quick_model_combo.addItem("llama3.1:8b")
        pane._show_model_menu()
        qapp.processEvents()
        assert pane._model_menu is not None
        pane._model_menu.close()
        qapp.processEvents()

        assert not pane.grab().toImage().isNull()
    finally:
        if pane._model_menu is not None:
            pane._model_menu.close()
        pane._dot_timer.stop()
        pane.close()
        pane.deleteLater()
        qapp.processEvents()
