"""Local AI Weather Desk: adapters, read-only tools, deterministic calculations."""
from .base import (
    AdapterCancelled,
    AdapterError,
    AIAdapter,
    Citation,
    DeskAnswer,
    DeskRequest,
    validate_loopback_url,
)
from .desk import WeatherDesk, classify_intent
from .lmstudio import DEFAULT_LMSTUDIO_URL, LMStudioAdapter
from .mcp_server import MCP_TOOL_NAMES, McpServer, call_mcp_tool
from .ollama import DEFAULT_OLLAMA_URL, OllamaAdapter
from .tools import ToolError, WeatherTools

__all__ = [
    "AIAdapter",
    "AdapterCancelled",
    "AdapterError",
    "Citation",
    "DeskAnswer",
    "DeskRequest",
    "DEFAULT_LMSTUDIO_URL",
    "DEFAULT_OLLAMA_URL",
    "LMStudioAdapter",
    "MCP_TOOL_NAMES",
    "McpServer",
    "OllamaAdapter",
    "ToolError",
    "call_mcp_tool",
    "WeatherDesk",
    "WeatherTools",
    "classify_intent",
    "validate_loopback_url",
]
