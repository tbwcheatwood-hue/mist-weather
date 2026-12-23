"""Tests for the radar-grounded AI tools, stale-feed guardrails and opt-in MCP server."""
from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from mist_weather.ai import DeskRequest, ToolError, WeatherDesk, WeatherTools
from mist_weather.ai.base import AIAdapter
from mist_weather.ai.desk import validate_model_answer
from mist_weather.ai.mcp_server import (
    MCP_TOOL_NAMES,
    McpServer,
    call_mcp_tool,
    is_loopback_host,
    make_http_server,
)
from mist_weather.ai.tools import _SPECS
from mist_weather.config import load_config
from mist_weather.contracts import (
    AlertFeed,
    CellImpactCone,
    DataProvenance,
    FeedStatus,
    Observation,
    OfficialAlert,
    Place,
    SpcLsr,
    SpcMesoDiscussion,
    SpcOutlookDay,
    SpcOutlookPolygon,
    SpcWatch,
    StormCellTrack,
    WatchImpact,
    WeatherSnapshot,
)

UTC = timezone.utc
NOW = datetime(2026, 6, 18, 18, 0, tzinfo=UTC)
DENVER = Place("denver-co", "Denver", "CO", 39.7392, -104.9903, "America/Denver")


def make_snapshot() -> WeatherSnapshot:
    obs = Observation(
        station_id="KDEN", station_name="Denver", timestamp=NOW - timedelta(minutes=7),
        temperature_f=78.0, wind_speed_mph=9.0, source_id="obs1",
    )
    return WeatherSnapshot(
        location=DENVER, timezone="America/Denver", mode="live", current=obs,
        forecast_status=FeedStatus(state="fresh", fetched_at=NOW, valid_at=NOW, url="https://api.weather.gov/x"),
        observation_status=FeedStatus(state="fresh", fetched_at=NOW),
        provenance=[DataProvenance("nws", "NOAA/NWS", "forecast", "Denver, CO", "imperial", NOW, NOW, "live")],
        fetched_at=NOW,
    )


def make_cell(**overrides) -> StormCellTrack:
    base = dict(
        cell_id="CELL-1", centroid_lat=39.8, centroid_lon=-104.8, peak_dbz=61.0,
        echo_top_km=13.5, speed_mph=28.0, heading_deg=65.0, eta_minutes=22.0,
        closest_approach_nm=4.2, motion_u_kt=20.0, motion_v_kt=14.0, vil=58.0,
        mesh_in=1.75, gate_to_gate_shear_kt=92.0, cc_drop=True, min_cc=0.72,
        lightning_jump_rate=3.5, lightning_jump_flag=True,
        impact_cones=[CellImpactCone(lead_minutes=15, centroid_lat=39.83, centroid_lon=-104.74, polygon=[(39.8, -104.8), (39.9, -104.8), (39.9, -104.7)])],
        watch_impacts=[WatchImpact(cell_id="CELL-1", location_id="denver-co", location_name="Denver, CO", eta_minutes=22.0, closest_approach_km=7.8, bearing_deg=65.0)],
    )
    base.update(overrides)
    return StormCellTrack(**base)


def fresh_radar() -> dict:
    return {"available": True, "station": "KFTG", "scan_time": "2026-06-18T17:55:00Z",
            "max_dbz": 61.0, "cell_count": 1, "stale": False, "source": "NOAA NEXRAD"}


class StaticAdapter(AIAdapter):
    provider = "ollama"
    display_name = "Static"

    def __init__(self, reply: str):
        super().__init__("http://127.0.0.1:11434", "fake-model")
        self.reply = reply
        self.calls: list = []

    def list_models(self, timeout=None):
        return ["fake-model"]

    def chat(self, messages, *, timeout=None, cancel_event=None):
        self.calls.append(messages)
        return self.reply


# ---------------------------------------------------------------------------
# Grounded tools
# ---------------------------------------------------------------------------
def test_tracked_cells_expose_extended_metrics_and_cones():
    tools = WeatherTools(snapshot=make_snapshot(), now=NOW, radar_summary=fresh_radar(),
                         storm_cells=[make_cell()], lightning_count=12)
    out = tools.call("get_tracked_storm_cells", {})
    assert out["available"] and out["count"] == 1 and out["grounded"] is True
    cell = out["cells"][0]
    assert cell["vil"] == 58.0 and cell["mesh_in"] == 1.75
    assert cell["gate_to_gate_shear_kt"] == 92.0 and cell["cc_drop"] is True
    assert cell["lightning_jump_rate"] == 3.5 and cell["lightning_jump_flag"] is True
    assert cell["motion_u_kt"] == 20.0 and cell["motion_v_kt"] == 14.0
    assert cell["impact_cones"][0]["lead_minutes"] == 15
    assert cell["watch_impacts"][0]["eta_minutes"] == 22.0
    assert out["lightning_count"] == 12


def test_tracked_cells_mark_stale_or_replay_as_ungrounded():
    stale = WeatherTools(snapshot=make_snapshot(), now=NOW,
                         radar_summary={**fresh_radar(), "stale": True}, storm_cells=[make_cell()])
    assert stale.call("get_tracked_storm_cells", {})["grounded"] is False
    replay = WeatherTools(snapshot=make_snapshot(), now=NOW, app_mode="replay",
                          radar_summary=fresh_radar(), storm_cells=[make_cell()])
    assert replay.call("get_tracked_storm_cells", {})["grounded"] is False
    empty = WeatherTools(snapshot=None, now=NOW)
    missing = empty.call("get_tracked_storm_cells", {})
    assert missing["available"] is False and missing["grounded"] is False
    assert "No tracked storm cells" in missing["reason"]


def test_watchlist_impacts_dedupe_and_sort_by_eta():
    other = WatchImpact(cell_id="CELL-2", location_id="seattle-wa", location_name="Seattle, WA",
                        eta_minutes=8.0, closest_approach_km=12.0, bearing_deg=10.0)
    dup = WatchImpact(cell_id="CELL-1", location_id="denver-co", location_name="Denver, CO",
                      eta_minutes=99.0, closest_approach_km=50.0)
    tools = WeatherTools(snapshot=make_snapshot(), now=NOW, radar_summary=fresh_radar(),
                         storm_cells=[make_cell(watch_impacts=[dup])], watch_impacts=[other])
    out = tools.call("get_watchlist_impacts", {})
    assert out["available"] and out["count"] == 2
    assert [i["cell_id"] for i in out["impacts"]] == ["CELL-2", "CELL-1"]
    assert out["impacts"][1]["eta_minutes"] == 99.0  # explicit impact list wins over cell copy
    none = WeatherTools(snapshot=None, now=NOW).call("get_watchlist_impacts", {})
    assert none["available"] is False and "No storm-cell watch-list impacts" in none["reason"]


def test_spc_overlays_and_afd_excerpt_are_bounded_and_honest():
    poly = SpcOutlookPolygon(day=1, product="cat", label="SLGT", risk_rank=3,
                             rings=[[(39.0, -105.0), (40.0, -105.0), (40.0, -104.0)]], valid_utc="2026-06-18T16:00:00Z")
    md = SpcMesoDiscussion(md_id="MD 1234", title="Severe storms possible", concerning="Large hail",
                           rings=[[(39.0, -105.0), (40.0, -105.0), (40.0, -104.0)]])
    watch = SpcWatch(watch_id="WW 0001", event="Severe Thunderstorm Watch", kind="SVR",
                     rings=[[(39.0, -105.0), (40.0, -105.0), (40.0, -104.0)]])
    lsr = SpcLsr(lsr_id="LSR-1", time_utc="2026-06-18T17:40:00Z", kind="HAIL", magnitude="1.75",
                 city="Aurora", state="CO", lat=39.7, lon=-104.8)
    tools = WeatherTools(
        snapshot=make_snapshot(), now=NOW, radar_summary=fresh_radar(),
        spc_outlooks=[SpcOutlookDay(day=1, categories=[poly], valid_utc="2026-06-18T16:00:00Z", state="fresh")],
        spc_mds=[md], spc_watches=[watch], spc_lsrs=[lsr],
        afd={"wfo": "BOU", "issued": "2026-06-18T15:00:00Z", "url": "https://api.weather.gov/products/x",
             "text": "AFD BOU " + ("x" * 500)},
    )
    out = tools.call("get_spc_severe_overlays", {})
    assert out["available"] and out["counts"] == {
        "outlook_days": 1, "mesoscale_discussions": 1, "watches": 1, "local_storm_reports": 1,
    }
    assert out["outlook_days"][0]["categories"][0]["label"] == "SLGT"
    assert out["mesoscale_discussions"][0]["ring_count"] == 1
    assert "rings" not in out["mesoscale_discussions"][0]
    afd = tools.call("get_afd_excerpt", {"max_chars": 120})
    assert afd["available"] and afd["wfo"] == "BOU" and len(afd["excerpt"]) == 120 and afd["truncated"] is True
    combined = tools.call("get_spc_and_afd_summary", {})
    assert combined["available"] and combined["overlays"]["counts"]["watches"] == 1
    empty = WeatherTools(snapshot=None, now=NOW)
    assert empty.call("get_spc_severe_overlays", {})["available"] is False
    assert empty.call("get_afd_excerpt", {})["available"] is False
    with pytest.raises(ToolError):
        tools.call("get_afd_excerpt", {"max_chars": "big"})
    with pytest.raises(ToolError):
        tools.call("get_afd_excerpt", {"unknown": 1})


def test_radar_feed_status_reports_fresh_stale_offline_and_replay():
    fresh = WeatherTools(snapshot=make_snapshot(), now=NOW, radar_summary=fresh_radar())
    out = fresh.call("get_radar_feed_status", {})
    assert out["available"] and out["state"] == "fresh" and out["stale"] is False and out["grounded"] is True
    stale = WeatherTools(snapshot=make_snapshot(), now=NOW,
                         radar_summary={**fresh_radar(), "stale": True, "detail": "cached scan"})
    out2 = stale.call("get_radar_feed_status", {})
    assert out2["stale"] is True and out2["grounded"] is False and out2["detail"] == "cached scan"
    offline = WeatherTools(snapshot=make_snapshot(), now=NOW,
                           radar_status={"state": "offline", "available": False, "detail": "network down"})
    out3 = offline.call("get_radar_feed_status", {})
    assert out3["available"] is False and out3["offline"] is True
    replay = WeatherTools(snapshot=make_snapshot(), now=NOW, app_mode="replay", radar_summary=fresh_radar())
    assert replay.call("get_radar_feed_status", {})["offline"] is True


def test_new_tool_specs_are_read_only_and_schema_closed():
    names = {s["function"]["name"] for s in _SPECS}
    assert {"get_watchlist_impacts", "get_spc_severe_overlays", "get_afd_excerpt",
            "get_radar_feed_status", "get_spc_and_afd_summary"} <= names
    for spec in _SPECS:
        params = spec["function"]["parameters"]
        assert params.get("additionalProperties") is False
        assert spec["function"]["name"].startswith("get_") or spec["function"]["name"].startswith("find_") \
            or spec["function"]["name"].startswith("inspect_") or spec["function"]["name"].startswith("compare_") \
            or spec["function"]["name"].startswith("summarize_") or spec["function"]["name"].startswith("explain_")


# ---------------------------------------------------------------------------
# Stale/offline model-answer guardrails
# ---------------------------------------------------------------------------
def test_model_cannot_invent_warning_when_draft_is_calm():
    draft = SimpleNamespace(
        headline="Denver weather", text="Denver is calm with a light breeze.",
        citations=[], kind="general", highlight_period_keys=[],
    ) if False else None
    from mist_weather.ai.base import Citation, DeskAnswer

    draft = DeskAnswer(headline="Denver weather", text="Denver is calm with a light breeze.",
                       citations=[Citation(id="nws", label="NWS")], kind="general")
    raw = json.dumps({
        "headline": "Denver weather",
        "explanation": "Denver is calm with a light breeze. A tornado warning is in effect for the city.",
        "citation_ids": ["nws"],
    })
    with pytest.raises(ValueError, match="warning or hazard claim"):
        validate_model_answer(raw, draft, known_places=[], current_label="Denver, CO", radar_grounded=False)


def test_model_cannot_state_radar_metrics_when_radar_is_stale():
    from mist_weather.ai.base import Citation, DeskAnswer

    draft = DeskAnswer(headline="Denver weather", text="Cached data (stale). Denver is cool.",
                       citations=[Citation(id="nws", label="NWS")], kind="general")
    raw = json.dumps({
        "headline": "Denver weather",
        "explanation": "Cached data (stale). Denver is cool. Peak reflectivity is 64 dBZ.",
        "citation_ids": ["nws"],
    })
    with pytest.raises(ValueError, match="stale or offline"):
        validate_model_answer(raw, draft, known_places=[], current_label="Denver, CO", radar_grounded=False)
    # A radar metric claim is allowed when live radar is fresh and grounded.
    no_number = json.dumps({
        "headline": "Denver weather",
        "explanation": "Cached data (stale). Denver is cool. Radar shows elevated dBZ echoes.",
        "citation_ids": ["nws"],
    })
    ok = validate_model_answer(no_number, draft, known_places=[], current_label="Denver, CO", radar_grounded=True)
    assert ok[0] == "Denver weather"


def test_desk_falls_back_when_model_adds_radar_value_with_stale_feed():
    from mist_weather.ai.base import Citation, DeskAnswer

    reply = json.dumps({
        "headline": "Denver weather",
        "explanation": "Denver is calm today. Radar shows VIL of 42 kg/m2 near the city.",
        "citation_ids": ["nws_hourly_forecast"],
    })
    adapter = StaticAdapter(reply)
    request = DeskRequest(
        question="How does it look in Denver?", snapshot=make_snapshot(), alerts=AlertFeed(state="none"),
        now=NOW, provider="ollama", model="fake-model",
        radar_summary={**fresh_radar(), "stale": True},
    )
    answer = WeatherDesk(adapter=adapter).answer(request)
    assert answer.answer_source == "deterministic_fallback"
    assert "stale or offline" in answer.fallback_reason
    assert "42" not in answer.text
    assert adapter.calls  # model was tried before validation rejected its claim


def test_desk_passes_grounded_context_into_tools():
    tools = WeatherDesk()._tools_for(
        DeskRequest(
            question="x", snapshot=make_snapshot(), now=NOW,
            radar_summary=fresh_radar(), storm_cells=[make_cell()],
            watch_impacts=[WatchImpact(cell_id="CELL-1", location_id="denver-co",
                                       location_name="Denver, CO", eta_minutes=10.0)],
            spc_mds=[SpcMesoDiscussion(md_id="MD 1")],
            afd="AFD text",
        ),
        NOW,
    )
    assert tools.get_tracked_storm_cells()["cells"][0]["mesh_in"] == 1.75
    assert tools.get_watchlist_impacts()["count"] == 1
    assert tools.get_spc_severe_overlays()["counts"]["mesoscale_discussions"] == 1
    assert tools.get_afd_excerpt()["excerpt"] == "AFD text"


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------
def _context() -> dict:
    return {
        "snapshot": make_snapshot(),
        "alerts": AlertFeed(state="none", fetched_at=NOW),
        "storm_cells": [make_cell()],
        "radar_summary": fresh_radar(),
        "spc_mds": [SpcMesoDiscussion(md_id="MD 900")],
        "afd": {"wfo": "BOU", "text": "AFD BOU short discussion."},
    }


def test_mcp_initialize_list_and_all_tools():
    server = McpServer(_context)
    init = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                          "params": {"protocolVersion": "2024-11-05", "capabilities": {},
                                     "clientInfo": {"name": "pytest", "version": "1"}}})
    assert init["result"]["protocolVersion"] == "2024-11-05"
    assert init["result"]["serverInfo"]["name"] == "mist-weather"
    assert "tools" in init["result"]["capabilities"]
    listed = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = [t["name"] for t in listed["result"]["tools"]]
    assert names == list(MCP_TOOL_NAMES)
    for name in MCP_TOOL_NAMES:
        out = server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                             "params": {"name": name, "arguments": {}}})
        assert out["result"]["isError"] is False
        payload = json.loads(out["result"]["content"][0]["text"])
        assert isinstance(payload, dict) and payload.get("available") is True
    snap = call_mcp_tool("get_live_weather_snapshot", {}, _context())
    assert snap["current_conditions"]["station_id"] == "KDEN"
    cells = call_mcp_tool("get_tracked_storm_cells", {}, _context())
    assert cells["cells"][0]["vil"] == 58.0
    impacts = call_mcp_tool("get_watchlist_impacts", {}, _context())
    assert impacts["impacts"][0]["location_name"] == "Denver, CO"
    summary = call_mcp_tool("get_spc_and_afd_summary", {}, _context())
    assert summary["overlays"]["counts"]["mesoscale_discussions"] == 1
    assert "AFD BOU" in summary["afd"]["excerpt"]


def test_mcp_error_paths_notifications_and_ping():
    server = McpServer(lambda: {})
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle({"jsonrpc": "2.0", "method": "ping"}) is None
    assert server.handle({"jsonrpc": "2.0", "id": 9, "method": "ping"})["result"] == {}
    unknown = server.handle({"jsonrpc": "2.0", "id": 4, "method": "does/not/exist", "params": {}})
    assert unknown["error"]["code"] == -32601
    bad_tool = server.handle({"jsonrpc": "2.0", "id": 5, "method": "tools/call",
                              "params": {"name": "write_file", "arguments": {}}})
    assert bad_tool["error"]["code"] == -32602
    bad_args = server.handle({"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                              "params": {"name": "get_active_alerts", "arguments": {"path": "/etc/passwd"}}})
    assert bad_args["result"]["isError"] is True
    assert "Unknown arguments" in bad_args["result"]["content"][0]["text"]
    assert server.handle_json_line("not json") .startswith('{"jsonrpc": "2.0"')
    empty = call_mcp_tool("get_active_alerts", {}, None)
    assert empty["available"] is False and empty["state"] == "unavailable"
    assert call_mcp_tool("get_tracked_storm_cells", {}, None)["available"] is False
    with pytest.raises(ToolError):
        call_mcp_tool("get_live_weather_snapshot", {"x": 1}, None)
    with pytest.raises(ToolError):
        call_mcp_tool("shutdown", {}, None)


def test_mcp_stdio_roundtrip_and_loopback_only_http():
    server = McpServer(_context)
    lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                    "params": {"name": "get_watchlist_impacts", "arguments": {}}}),
        "",
    ])
    out = io.StringIO()
    assert server.serve_stdio(io.StringIO(lines), out) == 0
    replies = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert [r["id"] for r in replies] == [1, 2, 3]
    assert replies[2]["result"]["isError"] is False
    assert is_loopback_host("127.0.0.1") and is_loopback_host("localhost") and is_loopback_host("::1")
    assert not is_loopback_host("0.0.0.0") and not is_loopback_host("example.com")
    with pytest.raises(ValueError):
        make_http_server(server, "0.0.0.0", 8765)
    httpd = make_http_server(server, "127.0.0.1", 0)
    try:
        assert httpd.server_address[0] == "127.0.0.1"
    finally:
        httpd.server_close()


def test_mcp_config_defaults_off_and_cli_flag():
    from mist_weather.cli import build_parser

    parser = build_parser()
    args = parser.parse_args([])
    assert args.mcp is False and args.mcp_http is False
    assert parser.parse_args(["--mcp"]).mcp is True
    assert parser.parse_args(["--mcp-http"]).mcp_http is True
    # Defaults on the model itself are off, loopback-only and read-only.
    from mist_weather.contracts import AppConfig, McpConfig

    cfg = AppConfig()
    assert cfg.mcp_enabled is False
    mcp = cfg.mcp_config()
    assert isinstance(mcp, McpConfig) and mcp.host == "127.0.0.1" and mcp.read_only is True
    assert mcp.enabled is False
