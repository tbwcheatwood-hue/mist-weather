"""OpenAI-compatible adapter (LM Studio, llama-server, vLLM).

Loopback or explicitly allowed private/LAN hosts. Supports SSE streaming for
the Weather Desk and a non-streaming ``chat`` path for compatibility.
"""
from __future__ import annotations

import json
import threading
import time
from http.client import HTTPException
from typing import Callable

from ..contracts import AIStreamChunk, normalize_ai_provider
from .base import (
    AIAdapter,
    AdapterCancelled,
    AdapterError,
    _emit,
    _provider_display,
)

DEFAULT_LMSTUDIO_URL = "http://127.0.0.1:1234/v1"


class LMStudioAdapter(AIAdapter):
    provider = "lm_studio"
    display_name = "LM Studio"

    def __init__(
        self,
        base_url: str = DEFAULT_LMSTUDIO_URL,
        model: str = "",
        *,
        timeout: float = 20.0,
        session=None,
        allow_lan: bool = False,
        api_key: str = "",
        provider: str | None = None,
    ):
        if provider:
            normalized = normalize_ai_provider(provider)
            if normalized != "ollama":
                self.provider = normalized
                self.display_name = _provider_display(normalized)
        super().__init__(
            base_url, model, timeout=timeout, session=session,
            allow_lan=allow_lan, api_key=api_key,
        )

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def list_models(self, timeout: float | None = None) -> list[str]:
        try:
            resp = self.session.get(
                f"{self.base_url}/models",
                timeout=timeout or min(self.timeout, 5.0),
                headers=self._headers() or None,
            )
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"Could not reach {self.display_name}: {exc}") from exc
        if getattr(resp, "status_code", 200) >= 400:
            raise AdapterError(f"{self.display_name} returned HTTP {resp.status_code}")
        data = resp.json()
        return [str(m.get("id", "")) for m in data.get("data", []) if m.get("id")]

    def stream_chat(
        self,
        messages: list[dict],
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        callback: Callable[[AIStreamChunk], None] | None = None,
    ) -> str:
        if not self.model:
            raise AdapterError(f"No {self.display_name} model selected.")
        event = self._begin(cancel_event)
        if event.is_set():
            raise AdapterCancelled("Model request cancelled before it started.")
        read_timeout = float(timeout if timeout is not None else self.timeout)
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "stream": True,
        }
        deadline = time.monotonic() + read_timeout
        try:
            resp = self.session.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                stream=True,
                timeout=(min(3.0, read_timeout), read_timeout),
                headers=self._headers() or None,
            )
        except Exception as exc:  # noqa: BLE001
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.") from exc
            err = AdapterError(f"{self.display_name} request failed: {exc}")
            _emit(callback, AIStreamChunk(kind="error", error=str(err), provider=self.provider, model=self.model))
            raise err from exc

        content: list[str] = []
        index = 0
        try:
            if getattr(resp, "status_code", 200) >= 400:
                body = ""
                try:
                    body = resp.text[:200]
                except Exception:  # noqa: BLE001
                    pass
                raise AdapterError(
                    f"{self.display_name} returned HTTP {resp.status_code}{': ' + body if body else ''}"
                )
            try:
                lines = resp.iter_lines(decode_unicode=True)
            except TypeError:
                lines = resp.iter_lines()
            for raw_line in lines:
                if event.is_set():
                    raise AdapterCancelled("Model request cancelled.")
                if time.monotonic() > deadline:
                    raise AdapterError(f"{self.display_name} request timed out after {read_timeout:g} s.")
                if not raw_line:
                    continue
                line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else str(raw_line)
                line = line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("event:") or line.startswith("id:") or line.startswith("retry:"):
                    continue
                if line.startswith("data:"):
                    line = line[5:].strip()
                if not line:
                    continue
                if line == "[DONE]":
                    break
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AdapterError(f"{self.display_name} returned a non-JSON stream chunk.") from exc
                if chunk.get("error"):
                    err_obj = chunk["error"]
                    msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                    raise AdapterError(f"{self.display_name} error: {msg}")
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0] or {}
                delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                piece = delta.get("content")
                if piece is None:
                    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
                    piece = message.get("content")
                if piece:
                    text_piece = str(piece)
                    content.append(text_piece)
                    _emit(callback, AIStreamChunk(
                        kind="token", text=text_piece, provider=self.provider,
                        model=self.model, index=index,
                    ))
                    index += 1
                if choice.get("finish_reason") == "stop":
                    break
        except AdapterError as exc:
            _emit(callback, AIStreamChunk(kind="error", error=str(exc), provider=self.provider, model=self.model))
            raise
        except (HTTPException, OSError) as exc:
            if event.is_set():
                err = AdapterCancelled("Model request cancelled.")
            else:
                err = AdapterError(f"{self.display_name} stream interrupted: {exc}")
            _emit(callback, AIStreamChunk(kind="error", error=str(err), provider=self.provider, model=self.model))
            raise err from exc
        finally:
            _close(resp)

        if event.is_set():
            err = AdapterCancelled("Model request cancelled.")
            _emit(callback, AIStreamChunk(kind="error", error=str(err), provider=self.provider, model=self.model))
            raise err
        text = "".join(content).strip()
        if not text:
            err = AdapterError(f"{self.display_name} returned an empty answer.")
            _emit(callback, AIStreamChunk(kind="error", error=str(err), provider=self.provider, model=self.model))
            raise err
        _emit(callback, AIStreamChunk(kind="done", text=text, done=True, provider=self.provider, model=self.model))
        return text

    def chat(self, messages: list[dict], *, timeout: float | None = None,
             cancel_event: threading.Event | None = None) -> str:
        if not self.model:
            raise AdapterError(f"No {self.display_name} model selected.")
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
                headers=self._headers() or None,
            )
        except Exception as exc:  # noqa: BLE001
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.") from exc
            raise AdapterError(f"{self.display_name} request failed: {exc}") from exc
        if event.is_set():
            raise AdapterCancelled("Model request cancelled.")
        if getattr(resp, "status_code", 200) >= 400:
            body = ""
            try:
                body = resp.text[:200]
            except Exception:  # noqa: BLE001
                pass
            raise AdapterError(
                f"{self.display_name} returned HTTP {resp.status_code}{': ' + body if body else ''}"
            )
        try:
            data = resp.json()
        except Exception as exc:  # noqa: BLE001
            raise AdapterError(f"{self.display_name} returned invalid JSON.") from exc
        choices = data.get("choices") or []
        if not choices:
            raise AdapterError(f"{self.display_name} returned no choices.")
        message = choices[0].get("message") or {}
        text = str(message.get("content") or "").strip()
        if not text:
            raise AdapterError(f"{self.display_name} returned an empty answer.")
        return text


def _close(resp) -> None:
    close = getattr(resp, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001
            pass
