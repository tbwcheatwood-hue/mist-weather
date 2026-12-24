"""Regression tests for audit fixes in config, AI adapters, MCP and util."""
from __future__ import annotations

import io
import json
import math

import pytest

from mist_weather.ai.base import AIAdapter
from mist_weather.ai.lmstudio import LMStudioAdapter
from mist_weather.ai.mcp_server import (
    MCP_TOOL_NAMES,
    PROTOCOL_VERSION,
    McpServer,
    make_http_server,
)
from mist_weather.ai.ollama import OllamaAdapter
from mist_weather.ai.tools import WeatherTools
from mist_weather.config import config_from_dict, config_to_dict
from mist_weather.util import get_zone, haversine_km, parse_time


# ---- config hygiene ------------------------------------------------------
def test_config_sanitizes_urls_numbers_coords_and_loopback_host():
    cfg = config_from_dict({
        "saved_locations": [
            {"id": "ok", "name": "Denver", "region": "CO", "lat": 39.7, "lon": -105.0},
            {"id": "bad-lat", "name": "NaN", "region": "XX", "lat": float("nan"), "lon": -105.0},
            {"id": "bad-range", "name": "Out", "region": "XX", "lat": 123.0, "lon": -105.0},
        ],
        "ai_timeout": float("nan"),
        "notify_radius_miles": -4,
        "radar_loop_speed": 99,
        "dispatch_webhook_url": "ftp://example.test/hook",
        "dispatch_hermes_url": "https://user:pass@example.test/hook",
        "dispatch_ntfy_server": "javascript:alert(1)",
        "dispatch_cooldown_seconds": 10**9,
        "ai_base_url": "file:///etc/passwd",
        "mcp_host": "0.0.0.0",
        "mcp_port": 70000,
        "poll_alerts_seconds": 1,
    })
    assert [loc.id for loc in cfg.saved_locations] == ["ok"]
    assert cfg.ai_timeout == 30.0
    assert cfg.notify_radius_miles == 0.5
    assert cfg.radar_loop_speed == 10.0
    assert cfg.dispatch_webhook_url == ""
    assert cfg.dispatch_hermes_url == ""
    assert cfg.dispatch_ntfy_server == "https://ntfy.sh"
    assert cfg.dispatch_cooldown_seconds == 604800
    assert cfg.ai_base_url == ""
    assert cfg.mcp_host == "127.0.0.1" and cfg.mcp_port == 8765
    assert cfg.poll_alerts_seconds == 30


def test_config_keeps_valid_urls_and_exports_strict_json():
    cfg = config_from_dict({
        "saved_locations": [],
        "ai_base_url": "http://127.0.0.1:1234/v1/",
        "dispatch_webhook_url": "https://example.test/hook",
        "dispatch_ntfy_server": "https://ntfy.sh/",
        "mcp_host": "localhost",
        "ai_timeout": 12.5,
    })
    assert cfg.dispatch_webhook_url == "https://example.test/hook"
    assert cfg.dispatch_ntfy_server == "https://ntfy.sh"
    assert cfg.mcp_host == "localhost"
    assert cfg.ai_timeout == 12.5
    cfg.radar_loop_speed = float("inf")
    data = config_to_dict(cfg)
    # Strict JSON: no NaN/Infinity tokens.
    json.dumps(data, allow_nan=False)


# ---- adapter timeout and tool loop safety --------------------------------
def test_adapter_timeout_is_finite_and_clamped():
    assert AIAdapter("http://127.0.0.1:1234/v1", timeout=float("nan")).timeout == 20.0
    assert AIAdapter("http://127.0.0.1:1234/v1", timeout=-5).timeout == 1.0
    assert AIAdapter("http://127.0.0.1:1234/v1", timeout=99999).timeout == 300.0
    assert AIAdapter("http://127.0.0.1:1234/v1", timeout="bad").timeout == 20.0


class _Resp:
    def __init__(self, payload, status=200):
        self.status_code = status
        self._payload = payload
        self.closed = False

    def json(self):
        return self._payload

    def close(self):
        self.closed = True


class _SequenceSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.posts = 0

    def post(self, *args, **kwargs):
        self.posts += 1
        return self.responses.pop(0)


def _lm_tool_payload(arguments):
    return {
        "choices": [{
            "message": {
                "content": "",
                "tool_calls": [{"id": "call1", "type": "function",
                                "function": {"name": "get_active_alerts", "arguments": arguments}}],
            },
            "finish_reason": "tool_calls",
        }]
    }


def test_lmstudio_tool_loop_rejects_malformed_json_arguments():
    calls = []
    session = _SequenceSession([
        _Resp(_lm_tool_payload("{not json")),
        _Resp({"choices": [{"message": {"content": "final answer"}, "finish_reason": "stop"}]}),
    ])
    adapter = LMStudioAdapter("http://127.0.0.1:1234/v1", "m", session=session)
    text = adapter.run_tool_loop(
        [{"role": "user", "content": "hi"}],
        [{"type": "function", "function": {"name": "get_active_alerts"}}],
        lambda name, args: calls.append((name, args)) or {"ok": True},
    )
    assert text == "final answer"
    assert calls == [], "malformed tool arguments must not execute the tool"
    assert session.posts == 2


def test_lmstudio_tool_loop_caps_tool_calls_and_truncates_results():
    many = [{"id": f"c{i}", "type": "function",
             "function": {"name": "get_active_alerts", "arguments": "{}"}} for i in range(25)]
    session = _SequenceSession([
        _Resp({"choices": [{"message": {"content": "", "tool_calls": many}, "finish_reason": "tool_calls"}]}),
        _Resp({"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}]}),
    ])
    adapter = LMStudioAdapter("http://127.0.0.1:1234/v1", "m", session=session)
    calls = []
    text = adapter.run_tool_loop(
        [{"role": "user", "content": "hi"}], [], lambda n, a: calls.append(n) or {"x": "y" * 50000},
    )
    assert text == "done"
    assert len(calls) == 16


def test_ollama_tool_loop_rejects_non_object_arguments():
    calls = []
    session = _SequenceSession([
        _Resp({"message": {"content": "", "tool_calls": [
            {"function": {"name": "get_active_alerts", "arguments": "[1, 2]"}}
        ]}}),
        _Resp({"message": {"content": "ollama done"}}),
    ])
    adapter = OllamaAdapter("http://127.0.0.1:11434", "m", session=session)
    text = adapter.run_tool_loop(
        [{"role": "user", "content": "hi"}], [],
        lambda n, a: calls.append((n, a)) or {"ok": True},
    )
    assert text == "ollama done"
    assert calls == []


def test_tool_loop_turns_malformed_json_response_into_adapter_error():
    from mist_weather.ai.base import AdapterError

    class _BadJsonResp(_Resp):
        def json(self):
            raise ValueError("no json")

    session = _SequenceSession([_BadJsonResp({})])
    adapter = LMStudioAdapter("http://127.0.0.1:1234/v1", "m", session=session)
    with pytest.raises(AdapterError):
        adapter.run_tool_loop([{"role": "user", "content": "hi"}], [], lambda n, a: {})


# ---- MCP hardening -------------------------------------------------------
def test_mcp_initialize_reports_supported_protocol_version():
    server = McpServer(lambda: {})
    out = server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                         "params": {"protocolVersion": "9999-01-01"}})
    assert out["result"]["protocolVersion"] == PROTOCOL_VERSION


def test_mcp_tools_list_is_a_copy():
    server = McpServer(lambda: {})
    first = server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    first["result"]["tools"].clear()
    second = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert [t["name"] for t in second["result"]["tools"]] == list(MCP_TOOL_NAMES)


def test_mcp_stdio_handles_oversized_line_and_broken_pipe():
    server = McpServer(lambda: {})
    out = io.StringIO()
    server.serve_stdio(io.StringIO("x" * 1_000_005 + "\n"), out)
    assert "Request too large" in out.getvalue()

    class _BrokenOut(io.StringIO):
        def write(self, _data):
            raise BrokenPipeError("closed")

    assert server.serve_stdio(io.StringIO('{"jsonrpc":"2.0","id":1,"method":"ping"}\n'),
                              _BrokenOut()) == 0


def test_mcp_http_server_is_loopback_and_daemon_threads():
    server = McpServer(lambda: {})
    with pytest.raises(ValueError):
        make_http_server(server, "0.0.0.0", 0)
    httpd = make_http_server(server, "127.0.0.1", 0)
    try:
        assert httpd.daemon_threads is True
    finally:
        httpd.server_close()


def test_tool_specs_deep_copy_does_not_leak_mutation():
    tools = WeatherTools()
    specs = tools.specs()
    specs[0]["function"]["name"] = "mutated"
    assert tools.specs()[0]["function"]["name"] != "mutated"


# ---- util resilience -----------------------------------------------------
def test_util_rejects_bad_inputs_without_crashing():
    assert parse_time(12345) is None
    assert parse_time(None) is None
    assert get_zone(123).key == "UTC"
    assert haversine_km(0.0, 0.0, 0.0, 0.0) == 0.0
    assert math.isfinite(haversine_km(39.7, -105.0, 40.0, -104.0))
