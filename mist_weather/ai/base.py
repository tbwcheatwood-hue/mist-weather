"""AI adapter contracts and desk request/answer types.

MIST talks only to locally controlled model servers: literal loopback by
default, with an explicit opt-in for RFC1918 LAN, Tailscale (100.64.0.0/10 or
``*.ts.net``) and mDNS (``*.local``) hosts. Public internet endpoints are never
accepted, there is no cloud fallback and no automatic model download.
"""
from __future__ import annotations

import ipaddress
import math
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable
from urllib.parse import urlparse

from ..contracts import (
    AIEndpointConfig,
    AIStreamChunk,
    AppMode,
    DryWindowPreset,
    SupplementalMetrics,
    default_ai_base_url,
    normalize_ai_provider,
)

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_TAILSCALE_NET = ipaddress.ip_network("100.64.0.0/10")
_ALLOWED_AI_PROVIDERS = {"ollama", "lm_studio", "llama_server", "vllm", "openai_compatible"}


class AdapterError(RuntimeError):
    """A local model request failed, timed out or returned invalid data."""


class AdapterCancelled(AdapterError):
    """The caller cancelled the model request."""


def _clean_url(base_url: str) -> tuple[str, Any, str]:
    if not base_url or not isinstance(base_url, str):
        raise ValueError("A model base URL is required.")
    raw = base_url.strip()
    if not raw or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        raise ValueError("Model base URL contains whitespace or control characters.")
    try:
        parsed = urlparse(raw)
    except ValueError as exc:
        raise ValueError(f"Model base URL is malformed: {exc}") from exc
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Model base URL must use http or https.")
    if parsed.username or parsed.password:
        raise ValueError("Model base URL must not include credentials.")
    if parsed.query or parsed.fragment or parsed.params:
        raise ValueError("Model base URL must not include a query string, fragment or parameters.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"Model base URL has an invalid port: {exc}") from exc
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Model base URL port must be between 1 and 65535.")
    try:
        host = (parsed.hostname or "").lower()
    except ValueError as exc:
        raise ValueError(f"Model base URL has an invalid host: {exc}") from exc
    if not host:
        raise ValueError("Model base URL must include a host.")
    return raw.rstrip("/"), parsed, host


def validate_loopback_url(base_url: str) -> str:
    """Return a cleaned base URL or raise ValueError for a non-loopback host.

    Only literal loopback names are accepted. A hostname that merely starts
    with ``127.0.0.1`` (for example ``127.0.0.1.example.com``) is rejected.
    """
    cleaned, _parsed, host = _clean_url(base_url)
    if host not in LOOPBACK_HOSTS:
        raise ValueError(
            "MIST only connects to local model servers on literal loopback hosts "
            "(127.0.0.1, localhost, ::1). Cloud endpoints are not allowed."
        )
    return cleaned


def _is_private_ip(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    if isinstance(ip, ipaddress.IPv4Address):
        if ip in _TAILSCALE_NET:
            return True
    else:
        # IPv6 unique local (fc00::/7) and link-local (fe80::/10).
        if ip in ipaddress.ip_network("fc00::/7") or ip in ipaddress.ip_network("fe80::/10"):
            return True
    return bool(ip.is_private or ip.is_link_local) and not ip.is_unspecified


def validate_endpoint_url(base_url: str) -> str:
    """Return a cleaned AI endpoint URL for loopback, LAN, Tailscale or mDNS.

    Public internet hosts, lookalike hostnames, credentials and non-http
    schemes are rejected. Use this with ``allow_lan=True`` adapters or through
    ``make_adapter``.
    """
    cleaned, _parsed, host = _clean_url(base_url)
    if host in LOOPBACK_HOSTS:
        return cleaned
    if _is_private_ip(host):
        return cleaned
    # Hosted names: only explicit Tailscale tailnet and mDNS local names.
    if host.endswith(".ts.net") and len(host) > len(".ts.net") and ".." not in host:
        return cleaned
    if host.endswith(".local") and len(host) > len(".local") and ".." not in host:
        return cleaned
    raise ValueError(
        "MIST accepts only loopback, private LAN, Tailscale (100.64.0.0/10 or *.ts.net) "
        "or mDNS (*.local) model endpoints. Public cloud endpoints are not allowed."
    )


@dataclass
class Citation:
    id: str
    label: str
    url: str = ""
    action: str = "open_url"   # open_url | select_period | select_scan | show_periods
    target: str = ""


@dataclass
class DeskRequest:
    question: str
    snapshot: object | None = None          # WeatherSnapshot | None
    alerts: object | None = None            # AlertFeed | None
    cursor: object | None = None            # TimelineCursor | None
    pack: object | None = None              # StormPack | None
    selection: dict | None = None           # lat, lon, z_km, quality, frame_id (optional)
    now: datetime | None = None
    provider: str = "none"                  # none | ollama | lm_studio | llama_server | vllm | openai_compatible
    model: str = ""
    timeout: float = 20.0
    known_places: list[str] = field(default_factory=list)
    ollama_url: str | None = None
    lmstudio_url: str | None = None
    # Live/grounded context (all optional so existing callers keep working).
    supplemental: SupplementalMetrics | None = None
    saved_snapshots: list[Any] = field(default_factory=list)
    radar_summary: dict | None = None
    storm_cells: list[Any] = field(default_factory=list)
    spc_risk: Any = None
    spc_polygons: list[Any] = field(default_factory=list)
    alert_history: list[Any] = field(default_factory=list)
    weekly_summary: dict | None = None
    lightning_count: int = 0
    app_mode: str = AppMode.LIVE.value
    preset: DryWindowPreset | None = None
    watch_impacts: list[Any] = field(default_factory=list)
    spc_outlooks: list[Any] = field(default_factory=list)
    spc_mds: list[Any] = field(default_factory=list)
    spc_watches: list[Any] = field(default_factory=list)
    spc_lsrs: list[Any] = field(default_factory=list)
    afd: Any = None
    radar_status: dict | None = None
    feed_status: dict | None = None
    ai_base_url: str = ""
    ai_endpoint: AIEndpointConfig | None = None
    stream_callback: Callable[[AIStreamChunk], None] | None = None


@dataclass
class DeskAnswer:
    headline: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    highlight_period_keys: list[str] = field(default_factory=list)
    highlight_frame_id: str = ""
    answer_source: str = "deterministic"    # deterministic | ollama | lm_studio | deterministic_fallback | local provider
    fallback_reason: str = ""
    kind: str = ""                          # dry_window | alerts | gap | general | morning_brief | storm_threat | compare_locations | weekly_summary
    tool_trace: list[str] = field(default_factory=list)
    elapsed_ms: int = 0
    raw_model_text: str = ""
    streamed: bool = False
    disclosure: str = ""


class AIAdapter:
    """Base class for local/LAN model adapters."""

    provider = "base"
    display_name = "Local model"

    def __init__(
        self,
        base_url: str,
        model: str = "",
        *,
        timeout: float = 20.0,
        session=None,
        allow_lan: bool = False,
        api_key: str = "",
    ):
        self.allow_lan = bool(allow_lan)
        self.base_url = validate_endpoint_url(base_url) if self.allow_lan else validate_loopback_url(base_url)
        self.model = (model or "").strip()
        try:
            t = float(timeout)
        except (TypeError, ValueError):
            t = 20.0
        if not math.isfinite(t):
            t = 20.0
        self.timeout = min(300.0, max(1.0, t))
        self._session = session
        self.api_key = (api_key or "").strip()
        self._cancel_event = threading.Event()
        self._active_lock = threading.Lock()
        self._active_response = None

    @property
    def session(self):
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    def _begin(self, cancel_event: threading.Event | None) -> threading.Event:
        self._cancel_event = cancel_event if cancel_event is not None else threading.Event()
        return self._cancel_event

    def _set_active_response(self, response) -> None:
        with self._active_lock:
            self._active_response = response

    def _clear_active_response(self, response=None) -> None:
        with self._active_lock:
            if response is None or self._active_response is response:
                self._active_response = None

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._active_lock:
            response = self._active_response
        close = getattr(response, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - best-effort socket abort
                pass

    def list_models(self, timeout: float | None = None) -> list[str]:
        raise NotImplementedError

    def test_connection(self, timeout: float | None = None) -> tuple[bool, str]:
        try:
            models = self.list_models(timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - report a connection error to the UI
            return False, f"{self.display_name} not reachable at {self.base_url}: {exc}"
        if not models:
            return False, f"{self.display_name} is reachable at {self.base_url}, but it reports no models."
        if self.model and self.model not in models:
            return False, (
                f"{self.display_name} is reachable, but model '{self.model}' is not loaded. "
                f"Available: {', '.join(models[:4])}{'…' if len(models) > 4 else ''}"
            )
        if self.model:
            return True, f"{self.display_name} connected. Model '{self.model}' is available."
        return True, f"{self.display_name} connected. {len(models)} model(s) available; choose one."

    def chat(self, messages: list[dict], *, timeout: float | None = None,
             cancel_event: threading.Event | None = None) -> str:
        raise NotImplementedError

    def stream_chat(self, messages: list[dict], *, timeout: float | None = None,
                    cancel_event: threading.Event | None = None,
                    callback: Callable[[AIStreamChunk], None] | None = None) -> str:
        """Default streaming fallback: call ``chat`` and emit one token chunk."""
        text = self.chat(messages, timeout=timeout, cancel_event=cancel_event)
        if callback is not None:
            try:
                callback(AIStreamChunk(kind="token", text=text, provider=self.provider, model=self.model))
            except Exception:  # noqa: BLE001 - a UI callback must not break the answer
                pass
        return text


def _emit(callback: Callable[[AIStreamChunk], None] | None, chunk: AIStreamChunk) -> None:
    if callback is None:
        return
    try:
        callback(chunk)
    except Exception:  # noqa: BLE001 - UI callback errors must not break inference
        pass


def _provider_display(provider: str) -> str:
    return {
        "ollama": "Ollama",
        "lm_studio": "LM Studio",
        "llama_server": "llama-server",
        "vllm": "vLLM",
        "openai_compatible": "OpenAI-compatible server",
    }.get(provider, provider)


def make_adapter(
    endpoint: AIEndpointConfig | dict | None = None,
    *,
    provider: str = "ollama",
    base_url: str = "",
    model: str = "",
    timeout: float = 20.0,
    session=None,
    api_key: str = "",
    allow_lan: bool = True,
) -> AIAdapter:
    """Build an adapter from an ``AIEndpointConfig`` (or explicit fields).

    ``allow_lan`` defaults to True here because endpoint configuration has
    already opted into private/Tailscale URLs; public cloud URLs are still
    rejected by ``validate_endpoint_url``.
    """
    if isinstance(endpoint, AIEndpointConfig):
        provider = endpoint.provider
        base_url = endpoint.base_url
        model = endpoint.model
        timeout = endpoint.timeout
    elif isinstance(endpoint, dict):
        provider = str(endpoint.get("provider", provider))
        base_url = str(endpoint.get("base_url", base_url))
        model = str(endpoint.get("model", model))
        try:
            timeout = float(endpoint.get("timeout", timeout))
        except (TypeError, ValueError):
            timeout = 20.0
    raw_provider = str(provider or "ollama").strip().lower()
    normalized = normalize_ai_provider(raw_provider)
    if normalized not in _ALLOWED_AI_PROVIDERS:
        raise AdapterError(f"Unknown or unsupported model provider: {provider!r}")
    resolved = (base_url or "").strip().rstrip("/") or default_ai_base_url(normalized)
    if normalized == "ollama":
        from .ollama import OllamaAdapter

        return OllamaAdapter(resolved, model, timeout=timeout, session=session,
                             allow_lan=allow_lan, api_key=api_key)
    from .lmstudio import LMStudioAdapter

    adapter = LMStudioAdapter(resolved, model, timeout=timeout, session=session,
                              allow_lan=allow_lan, api_key=api_key, provider=normalized)
    return adapter


__all__ = [
    "AIAdapter",
    "AIEndpointConfig",
    "AIStreamChunk",
    "AdapterCancelled",
    "AdapterError",
    "Citation",
    "DeskAnswer",
    "DeskRequest",
    "LOOPBACK_HOSTS",
    "default_ai_base_url",
    "make_adapter",
    "normalize_ai_provider",
    "validate_endpoint_url",
    "validate_loopback_url",
]
