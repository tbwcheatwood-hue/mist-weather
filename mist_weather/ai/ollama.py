"""Ollama adapter. Literal loopback only; streams so cancellation can stop work."""
from __future__ import annotations

import json
import threading
import time
from http.client import HTTPException

from .base import AIAdapter, AdapterCancelled, AdapterError, validate_loopback_url

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


class OllamaAdapter(AIAdapter):
    provider = "ollama"
    display_name = "Ollama"

    def __init__(self, base_url: str = DEFAULT_OLLAMA_URL, model: str = "", *, timeout: float = 20.0, session=None):
        super().__init__(validate_loopback_url(base_url), model, timeout=timeout, session=session)

    def list_models(self, timeout: float | None = None) -> list[str]:
        try:
            resp = self.session.get(f"{self.base_url}/api/tags", timeout=timeout or min(self.timeout, 5.0))
        except Exception as exc:  # requests.RequestException, HTTPException, OSError
            raise AdapterError(f"Could not reach Ollama: {exc}") from exc
        if getattr(resp, "status_code", 200) >= 400:
            raise AdapterError(f"Ollama returned HTTP {resp.status_code}")
        data = resp.json()
        return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]

    def chat(self, messages: list[dict], *, timeout: float | None = None,
             cancel_event: threading.Event | None = None) -> str:
        if not self.model:
            raise AdapterError("No Ollama model selected.")
        event = self._begin(cancel_event)
        if event.is_set():
            raise AdapterCancelled("Model request cancelled before it started.")
        read_timeout = float(timeout if timeout is not None else self.timeout)
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": {"temperature": 0.1},
            "keep_alive": "5m",
        }
        deadline = time.monotonic() + read_timeout
        saw_reasoning_only = False
        try:
            resp = self.session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=(min(3.0, read_timeout), read_timeout),
            )
        except Exception as exc:  # requests.Timeout, ConnectionError, ...
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.") from exc
            raise AdapterError(f"Ollama request failed: {exc}") from exc

        content: list[str] = []
        try:
            if getattr(resp, "status_code", 200) >= 400:
                body = ""
                try:
                    body = resp.text[:200]
                except Exception:  # noqa: BLE001
                    pass
                raise AdapterError(f"Ollama returned HTTP {resp.status_code}{': ' + body if body else ''}")
            try:
                lines = resp.iter_lines(decode_unicode=True)
            except TypeError:
                lines = resp.iter_lines()
            for line in lines:
                if event.is_set():
                    _close(resp)
                    raise AdapterCancelled("Model request cancelled.")
                if time.monotonic() > deadline:
                    _close(resp)
                    raise AdapterError(f"Ollama request timed out after {read_timeout:g} s.")
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="replace")
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AdapterError("Ollama returned a non-JSON stream chunk.") from exc
                if chunk.get("error"):
                    raise AdapterError(f"Ollama error: {chunk['error']}")
                message = chunk.get("message") or {}
                piece = message.get("content")
                if piece:
                    content.append(str(piece))
                elif message.get("thinking"):
                    saw_reasoning_only = True
                if chunk.get("done"):
                    break
        except AdapterError:
            raise
        except (HTTPException, OSError) as exc:
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.") from exc
            raise AdapterError(f"Ollama stream interrupted: {exc}") from exc
        finally:
            _close(resp)

        if event.is_set():
            raise AdapterCancelled("Model request cancelled.")
        text = "".join(content).strip()
        if not text:
            if saw_reasoning_only:
                raise AdapterError("Ollama returned reasoning but no final answer. Try a non-reasoning model.")
            raise AdapterError("Ollama returned an empty answer.")
        return text


def _close(resp) -> None:
    close = getattr(resp, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001
            pass
