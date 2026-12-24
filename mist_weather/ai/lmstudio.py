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
MAX_TOOL_CALLS_PER_ROUND = 16
MAX_TOOL_RESULT_CHARS = 32000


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
        try:
            if getattr(resp, "status_code", 200) >= 400:
                raise AdapterError(f"{self.display_name} returned HTTP {resp.status_code}")
            try:
                data = resp.json()
            except Exception as exc:  # noqa: BLE001 - malformed JSON from local server
                raise AdapterError(f"{self.display_name} returned invalid JSON: {exc}") from exc
            models = data.get("data") if isinstance(data, dict) else None
            if not isinstance(models, list):
                raise AdapterError(f"{self.display_name} returned an invalid model list.")
            return [
                str(m.get("id", "")) for m in models
                if isinstance(m, dict) and m.get("id")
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

        self._set_active_response(resp)
        content: list[str] = []
        index = 0
        saw_terminal = False
        data_lines: list[str] = []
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

            def process_chunk(chunk) -> bool:
                """Apply one SSE JSON object. Return True when the stream is terminal."""
                nonlocal index, saw_terminal
                if not isinstance(chunk, dict):
                    raise AdapterError(f"{self.display_name} returned a non-object stream chunk.")
                if chunk.get("error"):
                    err_obj = chunk["error"]
                    msg = err_obj.get("message") if isinstance(err_obj, dict) else str(err_obj)
                    raise AdapterError(f"{self.display_name} error: {msg}")
                choices = chunk.get("choices")
                if not isinstance(choices, list) or not choices:
                    return False
                choice = choices[0] if isinstance(choices[0], dict) else {}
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
                finish_reason = choice.get("finish_reason")
                if finish_reason == "length":
                    raise AdapterError(f"{self.display_name} response was truncated (finish_reason=length).")
                if finish_reason:
                    saw_terminal = True
                    if finish_reason == "stop":
                        return True
                return False

            def flush_data_lines() -> bool:
                nonlocal saw_terminal
                if not data_lines:
                    return False
                payload = "\n".join(data_lines)
                data_lines.clear()
                if payload.strip() == "[DONE]":
                    saw_terminal = True
                    return True
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise AdapterError(f"{self.display_name} returned a non-JSON stream chunk.") from exc
                return process_chunk(chunk)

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
                    if flush_data_lines():
                        break
                    continue
                line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else str(raw_line)
                line = line.strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("event:") or line.startswith("id:") or line.startswith("retry:"):
                    continue
                if line.startswith("data:"):
                    value = line[5:].strip()
                    if not value:
                        continue
                    if value == "[DONE]":
                        flush_data_lines()
                        saw_terminal = True
                        break
                    data_lines.append(value)
                    # Fast path: a complete single-line JSON event is applied now.
                    try:
                        chunk = json.loads("\n".join(data_lines))
                    except json.JSONDecodeError:
                        continue
                    data_lines.clear()
                    if process_chunk(chunk):
                        break
                    continue
                # A bare JSON line is tolerated for simple non-SSE OpenAI servers.
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AdapterError(f"{self.display_name} returned a non-JSON stream chunk.") from exc
                if process_chunk(chunk):
                    break
            if data_lines:
                flush_data_lines()
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.")
            if not saw_terminal:
                raise AdapterError(f"{self.display_name} stream ended before completion.")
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
            self._clear_active_response(resp)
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
        self._set_active_response(resp)
        try:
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
                if event.is_set():
                    raise AdapterCancelled("Model request cancelled.") from exc
                raise AdapterError(f"{self.display_name} returned invalid JSON.") from exc
            if not isinstance(data, dict):
                raise AdapterError(f"{self.display_name} returned invalid JSON.")
            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                raise AdapterError(f"{self.display_name} returned no choices.")
            choice = choices[0] if isinstance(choices[0], dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            text = str(message.get("content") or "").strip()
            if not text:
                raise AdapterError(f"{self.display_name} returned an empty answer.")
            return text
        except (HTTPException, OSError) as exc:
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.") from exc
            raise AdapterError(f"{self.display_name} request failed: {exc}") from exc
        finally:
            self._clear_active_response(resp)
            _close(resp)


    def run_tool_loop(
        self,
        messages: list[dict],
        tools: list[dict],
        execute_tool: Callable[[str, dict], dict],
        *,
        max_rounds: int = 4,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Bounded, cancellable tool-call loop.

        Every round obeys one overall deadline and checks cancellation. Tool
        execution is limited to ``max_rounds`` (capped at 8) and never happens
        if the deadline has passed. Read-only tools are expected; the loop has
        no write capability of its own.
        """
        if not self.model:
            raise AdapterError(f"No {self.display_name} model selected.")
        event = self._begin(cancel_event)
        read_timeout = float(timeout if timeout is not None else self.timeout)
        deadline = time.monotonic() + read_timeout
        convo = [dict(m) for m in messages]
        rounds = max(1, min(8, int(max_rounds)))
        for _round in range(rounds):
            if event.is_set():
                raise AdapterCancelled("Model request cancelled.")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AdapterError(f"{self.display_name} tool loop timed out after {read_timeout:g} s.")
            payload = {
                "model": self.model, "messages": convo, "temperature": 0.1, "stream": False,
            }
            if tools:
                payload["tools"] = tools
            try:
                resp = self.session.post(
                    f"{self.base_url}/chat/completions", json=payload,
                    timeout=(min(3.0, remaining), remaining), headers=self._headers() or None,
                )
            except Exception as exc:  # noqa: BLE001
                if event.is_set():
                    raise AdapterCancelled("Model request cancelled.") from exc
                raise AdapterError(f"{self.display_name} request failed: {exc}") from exc
            self._set_active_response(resp)
            try:
                if getattr(resp, "status_code", 200) >= 400:
                    raise AdapterError(f"{self.display_name} returned HTTP {resp.status_code}")
                try:
                    data = resp.json()
                except (HTTPException, OSError, ValueError) as exc:
                    if event.is_set():
                        raise AdapterCancelled("Model request cancelled.") from exc
                    raise AdapterError(f"{self.display_name} returned invalid JSON.") from exc
                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices:
                    raise AdapterError(f"{self.display_name} returned no choices.")
                message = choices[0].get("message") if isinstance(choices[0], dict) else {}
                tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
                if not tool_calls:
                    return str((message or {}).get("content") or "").strip()
                if not isinstance(tool_calls, list):
                    raise AdapterError(f"{self.display_name} returned malformed tool calls.")
                tool_calls = tool_calls[:MAX_TOOL_CALLS_PER_ROUND]
                convo.append({"role": "assistant", "content": message.get("content") or "",
                              "tool_calls": tool_calls})
                for call in tool_calls:
                    if event.is_set():
                        raise AdapterCancelled("Model request cancelled.")
                    if time.monotonic() > deadline:
                        raise AdapterError(f"{self.display_name} tool loop timed out after {read_timeout:g} s.")
                    fn = call.get("function") if isinstance(call, dict) else {}
                    name = str((fn or {}).get("name") or "")
                    raw_args = (fn or {}).get("arguments")
                    if raw_args is None:
                        raw_args = "{}"
                    args_ok = False
                    args: object = {}
                    if isinstance(raw_args, dict):
                        args = raw_args
                        args_ok = True
                    elif isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args)
                            args_ok = isinstance(args, dict)
                        except ValueError:
                            args_ok = False
                    if not args_ok:
                        content = json.dumps({"error": "Tool arguments must be a valid JSON object."})
                    else:
                        try:
                            result = execute_tool(name, args)
                            content = json.dumps(result, ensure_ascii=False, default=str)
                        except Exception as exc:  # noqa: BLE001 - report the tool error to the model
                            content = json.dumps({"error": str(exc)}, ensure_ascii=False)
                    if len(content) > MAX_TOOL_RESULT_CHARS:
                        content = content[:MAX_TOOL_RESULT_CHARS] + "…[truncated]"
                    convo.append({"role": "tool", "tool_call_id": call.get("id") or name, "content": content})
            finally:
                self._clear_active_response(resp)
                _close(resp)
        raise AdapterError(f"{self.display_name} exceeded the {rounds}-round tool limit.")


def _close(resp) -> None:
    close = getattr(resp, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001
            pass
