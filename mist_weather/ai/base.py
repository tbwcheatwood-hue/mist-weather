"""AI adapter contracts and desk request/answer types.

MIST talks only to local model servers on literal loopback addresses. There is
no cloud fallback and no automatic model download.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urlparse

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class AdapterError(RuntimeError):
    """A local model request failed, timed out or returned invalid data."""


class AdapterCancelled(AdapterError):
    """The caller cancelled the model request."""


def validate_loopback_url(base_url: str) -> str:
    """Return a cleaned base URL or raise ValueError for a non-loopback host.

    Only literal loopback names are accepted. A hostname that merely starts
    with ``127.0.0.1`` (for example ``127.0.0.1.example.com``) is rejected.
    """
    if not base_url or not isinstance(base_url, str):
        raise ValueError("A literal loopback base URL is required.")
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Model base URL must use http or https.")
    host = (parsed.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise ValueError(
            "MIST only connects to local model servers on literal loopback hosts "
            "(127.0.0.1, localhost, ::1). Cloud endpoints are not allowed."
        )
    if parsed.username or parsed.password:
        raise ValueError("Model base URL must not include credentials.")
    return base_url.strip().rstrip("/")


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
    provider: str = "none"                  # none | ollama | lm_studio
    model: str = ""
    timeout: float = 20.0
    known_places: list[str] = field(default_factory=list)
    ollama_url: str | None = None
    lmstudio_url: str | None = None


@dataclass
class DeskAnswer:
    headline: str
    text: str
    citations: list[Citation] = field(default_factory=list)
    highlight_period_keys: list[str] = field(default_factory=list)
    highlight_frame_id: str = ""
    answer_source: str = "deterministic"    # deterministic | ollama | lm_studio | deterministic_fallback
    fallback_reason: str = ""
    kind: str = ""                          # dry_window | alerts | gap | general
    tool_trace: list[str] = field(default_factory=list)
    elapsed_ms: int = 0
    raw_model_text: str = ""


class AIAdapter:
    """Base class for local model adapters."""

    provider = "base"
    display_name = "Local model"

    def __init__(self, base_url: str, model: str = "", *, timeout: float = 20.0, session=None):
        self.base_url = validate_loopback_url(base_url)
        self.model = (model or "").strip()
        self.timeout = float(timeout)
        self._session = session
        self._cancel_event = threading.Event()

    @property
    def session(self):
        if self._session is None:
            import requests

            self._session = requests.Session()
        return self._session

    def _begin(self, cancel_event: threading.Event | None) -> threading.Event:
        if cancel_event is not None:
            return cancel_event
        self._cancel_event = threading.Event()
        return self._cancel_event

    def cancel(self) -> None:
        self._cancel_event.set()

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
