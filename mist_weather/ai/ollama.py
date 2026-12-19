"""Ollama adapter. Loopback or explicitly allowed private/LAN hosts.

Streams NDJSON chunks so cancellation can stop work promptly.
"""
from __future__ import annotations

import json
import threading
import time
from http.client import HTTPException
from typing import Callable

from ..contracts import AIStreamChunk
from .base import (
    AIAdapter,
    AdapterCancelled,
    AdapterError,
    _emit,
    validate_endpoint_url,
    validate_loopback_url,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


class OllamaAdapter(AIAdapter):
    provider = "ollama"
    display_name = "Ollama"

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = "",
        *,
        timeout: float = 20.0,
        session=None,
        allow_lan: bool = False,
        api_key: str = "",
    ):
        super().__init__(
            base_url, model, timeout=timeout, session=session,
            allow_lan=allow_lan, api_key=api_key,
        )

    def list_models(self, timeout: float | None = None) -> list[str]:
        try:
            resp = self.session.get(f"{self.base_url}/api/tags", timeout=timeout or min(self.timeout, 5.0))
        except Exception as exc:  # requests.RequestException, HTTPException, OSError
            raise AdapterError(f"Could not reach Ollama: {exc}") from exc
        try:
            if getattr(resp, "status_code", 200) >= 400:
                raise AdapterError(f"Ollama returned HTTP {resp.status_code}")
            try:
                data = resp.json()
            except Exception as exc:  # noqa: BLE001 - malformed JSON from local server
                raise AdapterError(f"Ollama returned invalid JSON: {exc}") from exc
            models = data.get("models") if isinstance(data, dict) else None
            if not isinstance(models, list):
                raise AdapterError("Ollama returned an invalid model list.")
            return [
                str(m.get("name", "")) for m in models
                if isinstance(m, dict) and m.get("name")
            ]
        finally:
            _close(resp)

    def stream_chat(
        self,
        messages: list[dict],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        callback: Callable[[AIStreamChunk], None] | None = None,
    ) -> str:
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
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        try:
            resp = self.session.post(
                f"{self.base_url}/api/chat",
                json=payload,
                stream=True,
                timeout=(min(3.0, read_timeout), read_timeout),
                headers=headers or None,
            )
        except Exception as exc:  # requests.Timeout, ConnectionError, ...
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.") from exc
            err = AdapterError(f"Ollama request failed: {exc}")
            _emit(callback, AIStreamChunk(kind="error", error=str(err), provider=self.provider, model=self.model))
            raise err from exc

        self._set_active_response(resp)
        content: list[str] = []
        index = 0
        saw_done = False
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
                    raise AdapterCancelled("Model request cancelled.")
                if time.monotonic() > deadline:
                    raise AdapterError(f"Ollama request timed out after {read_timeout:g} s.")
                if not line:
                    continue
                if isinstance(line, bytes):
                    line = line.decode("utf-8", errors="replace")
                line = line.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AdapterError("Ollama returned a non-JSON stream chunk.") from exc
                if not isinstance(chunk, dict):
                    raise AdapterError("Ollama returned a non-object stream chunk.")
                if chunk.get("error"):
                    raise AdapterError(f"Ollama error: {chunk['error']}")
                message = chunk.get("message")
                if not isinstance(message, dict):
                    message = {}
                piece = message.get("content")
                if piece:
                    text_piece = str(piece)
                    content.append(text_piece)
                    _emit(callback, AIStreamChunk(
                        kind="token", text=text_piece, provider=self.provider,
                        model=self.model, index=index,
                    ))
                    index += 1
                elif message.get("thinking"):
                    saw_reasoning_only = True
                if chunk.get("done"):
                    saw_done = True
                    break
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.")
            if not saw_done:
                raise AdapterError("Ollama stream ended before the done marker.")
        except AdapterError as exc:
            _emit(callback, AIStreamChunk(kind="error", error=str(exc), provider=self.provider, model=self.model))
            raise
        except (HTTPException, OSError) as exc:
            if event.is_set():
                err = AdapterCancelled("Model request cancelled.")
            else:
                err = AdapterError(f"Ollama stream interrupted: {exc}")
            _emit(callback, AIStreamChunk(kind="error", error=str(err), provider=self.provider, model=self.model))
            raise err from exc
        finally:
            self._clear_active_response(resp)
            _close(resp)

        if event.is_set():
            err = AdapterCancelled("Model request cancelled.")
            _emit(callback, AIStreamChunk(kind="error", error=str(err), provider=self.provider, model=self.model))
            raise err
        text = "".join(content).strip()
        if not text:
            if saw_reasoning_only:
                err = AdapterError("Ollama returned reasoning but no final answer. Try a non-reasoning model.")
            else:
                err = AdapterError("Ollama returned an empty answer.")
            _emit(callback, AIStreamChunk(kind="error", error=str(err), provider=self.provider, model=self.model))
            raise err
        _emit(callback, AIStreamChunk(kind="done", text=text, done=True, provider=self.provider, model=self.model))
        return text

    def chat(self, messages: list[dict], *, timeout: float | None = None,
             cancel_event: threading.Event | None = None) -> str:
        return self.stream_chat(messages, timeout=timeout, cancel_event=cancel_event)


def _close(resp) -> None:
    close = getattr(resp, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001
            pass
