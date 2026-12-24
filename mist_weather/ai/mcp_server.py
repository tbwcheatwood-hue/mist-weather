"""Opt-in local read-only MCP server for MIST.

Exposes five read-only weather tools over the Model Context Protocol
(JSON-RPC 2.0). The server is disabled by default. Enable it with the CLI
flag ``mist-weather --mcp`` (stdio) or ``--mcp-http`` (loopback HTTP), or set
``mcp_enabled`` in config.

No tool writes, sends messages, browses or touches the filesystem. Tools read
the same grounded data objects the Weather Desk uses and report missing or
stale data explicitly instead of inventing values.
"""
from __future__ import annotations

import copy
import ipaddress
import json
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, TextIO

from ..contracts import RADAR_PRODUCT_META
from ..util import utcnow
from .tools import ToolError, WeatherTools

SERVER_NAME = "mist-weather"
SERVER_VERSION = "0.3.0"
PROTOCOL_VERSION = "2024-11-05"

MCP_TOOL_NAMES = (
    "get_live_weather_snapshot",
    "get_active_alerts",
    "get_tracked_storm_cells",
    "get_watchlist_impacts",
    "get_spc_and_afd_summary",
)

_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_live_weather_snapshot",
        "description": (
            "Read the current conditions, today's forecast summary and live radar status for the "
            "active location. Reports unavailable or stale data explicitly. Read-only."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_active_alerts",
        "description": (
            "Read the official NWS alert feed state and active severe warning tags. "
            "Never issues, changes or clears alerts. Read-only."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_tracked_storm_cells",
        "description": (
            "Read tracked storm cells: peak dBZ, echo top, VIL, MESH, gate-to-gate shear, "
            "CC drop and lightning-jump flags, motion vectors and ETA cones. Read-only."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_watchlist_impacts",
        "description": "Read storm-cell ETA and closest-approach impacts for saved watch-list places. Read-only.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_spc_and_afd_summary",
        "description": (
            "Read a summary of SPC Day 1-3 outlooks, Mesoscale Discussions, watches, Local Storm "
            "Reports and the nearest WFO Area Forecast Discussion excerpt. Read-only."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


def build_tools(context: dict[str, Any] | None, now: datetime | None = None) -> WeatherTools:
    """Build read-only tools from a plain context dict."""
    ctx = dict(context or {})
    return WeatherTools(
        snapshot=ctx.get("snapshot"),
        alerts=ctx.get("alerts"),
        cursor=ctx.get("cursor"),
        pack=ctx.get("pack"),
        selection=ctx.get("selection"),
        now=now or ctx.get("now"),
        supplemental=ctx.get("supplemental"),
        saved_snapshots=ctx.get("saved_snapshots") or [],
        radar_summary=ctx.get("radar_summary"),
        storm_cells=ctx.get("storm_cells") or [],
        spc_risk=ctx.get("spc_risk"),
        spc_polygons=ctx.get("spc_polygons") or [],
        alert_history=ctx.get("alert_history") or [],
        weekly_summary=ctx.get("weekly_summary"),
        lightning_count=int(ctx.get("lightning_count") or 0),
        preset=ctx.get("preset"),
        app_mode=str(ctx.get("app_mode") or "live"),
        watch_impacts=ctx.get("watch_impacts") or [],
        spc_outlooks=ctx.get("spc_outlooks") or [],
        spc_mds=ctx.get("spc_mds") or [],
        spc_watches=ctx.get("spc_watches") or [],
        spc_lsrs=ctx.get("spc_lsrs") or [],
        afd=ctx.get("afd"),
        radar_status=ctx.get("radar_status"),
        feed_status=ctx.get("feed_status"),
    )


def call_mcp_tool(name: str, arguments: dict[str, Any] | None, context: dict[str, Any] | None) -> dict:
    """Execute one read-only MCP tool against the given context."""
    if name not in MCP_TOOL_NAMES:
        raise ToolError(f"Unknown or disallowed MCP tool: {name!r}. Tools are read-only.")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ToolError("Tool arguments must be a JSON object.")
    if arguments:
        raise ToolError(f"Unknown arguments for {name}: {', '.join(sorted(arguments))}")
    tools = build_tools(context)
    if name == "get_live_weather_snapshot":
        current = tools.get_current_conditions()
        daily = tools.get_daily_forecast(limit=1)
        radar = tools.summarize_live_radar()
        feed = tools.get_radar_feed_status()
        return {
            "available": bool(current.get("available") or daily.get("available") or radar.get("available")),
            "current_conditions": current,
            "daily_summary": daily,
            "radar": radar,
            "radar_feed_status": feed,
            "disclosure": current.get("disclosure", ""),
        }
    if name == "get_active_alerts":
        return tools.get_official_alerts()
    if name == "get_tracked_storm_cells":
        return tools.get_tracked_storm_cells()
    if name == "get_watchlist_impacts":
        return tools.get_watchlist_impacts()
    if name == "get_spc_and_afd_summary":
        return tools.get_spc_and_afd_summary()
    raise ToolError(f"Unknown MCP tool: {name!r}")


def _error(msg_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def _result(msg_id: Any, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


class McpServer:
    """Small JSON-RPC 2.0 MCP server. Read-only by construction."""

    def __init__(
        self,
        context_provider: Callable[[], dict[str, Any]] | None = None,
        *,
        now_fn: Callable[[], datetime] = utcnow,
    ) -> None:
        self.context_provider = context_provider or (lambda: {})
        self.now_fn = now_fn
        self._lock = threading.Lock()

    def _context(self) -> dict[str, Any]:
        try:
            ctx = self.context_provider()
            return ctx if isinstance(ctx, dict) else {}
        except Exception as exc:  # noqa: BLE001 - keep the server alive and honest
            return {"_context_error": str(exc)}

    def handle(self, message: Any) -> dict[str, Any] | None:
        """Handle one JSON-RPC request/notification. Returns None for notifications."""
        if not isinstance(message, dict):
            return _error(None, -32600, "Invalid Request")
        msg_id = message.get("id")
        method = message.get("method")
        if not isinstance(method, str) or not method:
            return _error(msg_id, -32600, "Invalid Request")
        is_notification = "id" not in message
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return None if is_notification else _error(msg_id, -32602, "Invalid params")

        if method == "notifications/initialized" or method.startswith("notifications/"):
            return None
        if method == "initialize":
            # Only one protocol version is implemented; reply with what we support
            # instead of echoing an arbitrary client string.
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                "instructions": (
                    "Read-only local weather tools. Data may be stale or unavailable; "
                    "check disclosure/stale fields before making claims."
                ),
            }
            return None if is_notification else _result(msg_id, result)
        if method == "ping":
            return None if is_notification else _result(msg_id, {})
        if method == "resources/list":
            return None if is_notification else _result(msg_id, {"resources": []})
        if method == "prompts/list":
            return None if is_notification else _result(msg_id, {"prompts": []})
        if method == "tools/list":
            return None if is_notification else _result(msg_id, {"tools": copy.deepcopy(_MCP_TOOLS)})
        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments")
            if not isinstance(name, str) or not name:
                return None if is_notification else _error(msg_id, -32602, "Missing tool name")
            if name not in MCP_TOOL_NAMES:
                return None if is_notification else _error(msg_id, -32602, f"Unknown tool: {name}")
            try:
                with self._lock:
                    payload = call_mcp_tool(name, arguments if arguments is not None else {}, self._context())
                text = json.dumps(payload, ensure_ascii=False, default=str)
                result = {
                    "content": [{"type": "text", "text": text}],
                    "structuredContent": payload,
                    "isError": False,
                }
                return None if is_notification else _result(msg_id, result)
            except ToolError as exc:
                if is_notification:
                    return None
                return _result(msg_id, {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                })
            except Exception as exc:  # noqa: BLE001
                if is_notification:
                    return None
                return _error(msg_id, -32603, f"Internal error: {exc}")
        return None if is_notification else _error(msg_id, -32601, f"Method not found: {method}")

    def handle_json_line(self, line: str) -> str | None:
        text = (line or "").strip()
        if not text:
            return None
        try:
            message = json.loads(text)
        except json.JSONDecodeError:
            return json.dumps(_error(None, -32700, "Parse error"), ensure_ascii=False)
        response = self.handle(message)
        if response is None:
            return None
        return json.dumps(response, ensure_ascii=False, default=str)

    def serve_stdio(self, stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
        """Serve newline-delimited JSON-RPC on stdin/stdout until EOF."""
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        try:
            for raw in inp:
                if len(raw) > 1_000_000:
                    reply: str | None = json.dumps(_error(None, -32600, "Request too large"), ensure_ascii=False)
                else:
                    reply = self.handle_json_line(raw)
                if reply is None:
                    continue
                out.write(reply + "\n")
                out.flush()
        except (BrokenPipeError, OSError, KeyboardInterrupt):
            pass
        return 0


class _McpHttpHandler(BaseHTTPRequestHandler):
    server_version = "MIST-MCP/0.3"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return

    def _send(self, code: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib name
        self._send(405, {"error": "POST JSON-RPC requests only"})

    def do_POST(self) -> None:  # noqa: N802 - stdlib name
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0 or length > 1_000_000:
            self._send(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Invalid body"}})
            return
        try:
            message = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            return
        server: McpServer = self.server.mcp_server  # type: ignore[attr-defined]
        response = server.handle(message)
        if response is None:
            self._send(202, {})
            return
        self._send(200, response)


def is_loopback_host(host: str) -> bool:
    text = (host or "").strip().lower()
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False


def make_http_server(server: McpServer, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a loopback-only HTTP MCP server (does not serve yet)."""
    if not is_loopback_host(host):
        raise ValueError("The MIST MCP server binds to a loopback address only.")
    httpd = ThreadingHTTPServer((host, int(port)), _McpHttpHandler)
    httpd.daemon_threads = True
    httpd.mcp_server = server  # type: ignore[attr-defined]
    return httpd


class LiveContextProvider:
    """Best-effort read-only context for the standalone MCP server.

    Fetches NWS weather/alerts for the active saved location with timeouts and
    a short in-process cache. If offline or the fetch fails, returned context
    is empty and tools report unavailable explicitly.
    """

    def __init__(self, *, refresh_seconds: float = 60.0, offline: bool = False) -> None:
        try:
            refresh = float(refresh_seconds)
        except (TypeError, ValueError):
            refresh = 60.0
        self.refresh_seconds = refresh if refresh > 0 else 60.0
        self.offline = bool(offline)
        self._cached: dict[str, Any] = {}
        self._fetched_at = 0.0
        self._lock = threading.Lock()

    def _fetch(self) -> dict[str, Any]:
        from ..config import load_config

        cfg = load_config()
        if cfg.offline or self.offline:
            return {"app_mode": "live", "radar_status": {"state": "offline", "available": False,
                                                         "detail": "MIST is in offline mode."}}
        loc = next((x for x in cfg.saved_locations if x.id == cfg.active_location_id), None)
        if loc is None and cfg.saved_locations:
            loc = cfg.saved_locations[0]
        if loc is None:
            return {"app_mode": "live"}
        try:
            from ..providers.cache import MistCache
            from ..providers.nws import NWSProvider

            provider = NWSProvider(cache=MistCache(), timeout=6.0, max_retries=0)
            bundle = provider.fetch_weather(loc.to_place(), offline=False)
            return {
                "snapshot": bundle.snapshot,
                "alerts": bundle.alerts,
                "app_mode": "live",
                "radar_status": {
                    "state": "unavailable", "available": False,
                    "detail": "Live radar feed is owned by the desktop app; this headless server has no radar volume.",
                },
            }
        except Exception as exc:  # noqa: BLE001 - explicit unavailable, never invented data
            return {
                "app_mode": "live",
                "feed_status": {"state": "unavailable", "detail": str(exc)},
                "radar_status": {"state": "unavailable", "available": False, "detail": str(exc)},
            }

    def __call__(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if self._cached and (now - self._fetched_at) < self.refresh_seconds:
                return self._cached
            ctx = self._fetch()
            self._cached = ctx
            self._fetched_at = time.monotonic()
            return ctx


def run_stdio_from_config(*, offline: bool | None = None) -> int:
    """Run the stdio MCP server using the saved MIST config (read-only)."""
    from ..config import load_config

    cfg = load_config()
    provider = LiveContextProvider(offline=bool(cfg.offline if offline is None else offline))
    server = McpServer(provider)
    return server.serve_stdio()


def run_http_from_config(*, offline: bool | None = None) -> int:
    """Run the loopback HTTP MCP server using the saved MIST config."""
    from ..config import load_config

    cfg = load_config()
    if not is_loopback_host(cfg.mcp_host):
        print("MIST MCP server refuses a non-loopback host.", file=sys.stderr)
        return 2
    provider = LiveContextProvider(offline=bool(cfg.offline if offline is None else offline))
    httpd = make_http_server(McpServer(provider), cfg.mcp_host, int(cfg.mcp_port))
    print(f"MIST MCP server listening on http://{cfg.mcp_host}:{cfg.mcp_port} (read-only)", file=sys.stderr)
    try:
        httpd.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


__all__ = [
    "MCP_TOOL_NAMES",
    "LiveContextProvider",
    "McpServer",
    "PROTOCOL_VERSION",
    "call_mcp_tool",
    "is_loopback_host",
    "make_http_server",
    "run_http_from_config",
    "run_stdio_from_config",
]
