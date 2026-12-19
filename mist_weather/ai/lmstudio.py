"""LM Studio adapter (OpenAI-compatible local server). Literal loopback only."""
from __future__ import annotations

import threading

from .base import AIAdapter, AdapterCancelled, AdapterError, validate_loopback_url

DEFAULT_LMSTUDIO_URL = "http://127.0.0.1:1234/v1"


class LMStudioAdapter(AIAdapter):
    provider = "lm_studio"
    display_name = "LM Studio"

    def __init__(self, base_url: str = DEFAULT_LMSTUDIO_URL, model: str = "", *, timeout: float = 20.0, session=None):
        super().__init__(validate_loopback_url(base_url), model, timeout=timeout, session=session)

    def list_models(self, timeout: float | None = None) -> list[str]:
        try:
            resp = self.session.get(f"{self.base_url}/models", timeout=timeout or min(self.timeout, 5.0))
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"Could not reach LM Studio: {exc}") from exc
        if getattr(resp, "status_code", 200) >= 400:
            raise AdapterError(f"LM Studio returned HTTP {resp.status_code}")
        data = resp.json()
        return [str(m.get("id", "")) for m in data.get("data", []) if m.get("id")]

    def chat(self, messages: list[dict], *, timeout: float | None = None,
             cancel_event: threading.Event | None = None) -> str:
        if not self.model:
            raise AdapterError("No LM Studio model selected.")
        event = self._begin(cancel_event)
        if event.is_set():
            raise AdapterCancelled("Model request cancelled before it started.")
        read_timeout = float(timeout if timeout is not None else self.timeout)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "stream": False,
        }
        try:
            resp = self.session.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                timeout=(min(3.0, read_timeout), read_timeout),
            )
        except Exception as exc:  # noqa: BLE001
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.") from exc
            raise AdapterError(f"LM Studio request failed: {exc}") from exc
        if event.is_set():
            raise AdapterCancelled("Model request cancelled.")
        if getattr(resp, "status_code", 200) >= 400:
            body = ""
            try:
                body = resp.text[:200]
            except Exception:  # noqa: BLE001
                pass
            raise AdapterError(f"LM Studio returned HTTP {resp.status_code}{': ' + body if body else ''}")
        try:
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise AdapterError("LM Studio returned invalid JSON.") from exc
        choices = data.get("choices") or []
        if not choices:
            raise AdapterError("LM Studio returned no choices.")
        message = choices[0].get("message") or {}
        text = str(message.get("content") or "").strip()
        if not text:
            raise AdapterError("LM Studio returned an empty answer.")
        return text
